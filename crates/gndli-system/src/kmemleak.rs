//! Clean-room `KMEMLEAK` conservative pointer scanner, kernel symbol 4-byte magic detector,
//! attachable [`SysSanitizerSuite`] runtime observability, and [`crate::DomainSlotTable`] fast
//! domain-switching helpers on [`Chip`].
//!
//! Strictly `#![forbid(unsafe_code)]`, `wasm32`-clean, deterministic (`BTreeMap` at boundaries,
//! `FastSet` on internal scan worklists), and bounded against oversized scans.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use gndli_core::{Address, AddressSpaceId, Endianness, FastMap, FastSet, MmuMode, NB_MMU_MODES};
use gndli_emu::{CodeInjector, CpuState, SoftMmu};
use gndli_sleigh::DecodedInst;
use serde::{Deserialize, Serialize};

use crate::chip::Chip;
use crate::error::SysError;
use crate::smp::{DomainSlotKey, DomainSlotTable, DomainSwitchOutcome};
use crate::sys_sanitizers::{
    DEFAULT_MAX_SANITIZER_REPORTS, DataRaceReport, KasanConfig, KasanState, KasanViolation,
    KmsanState, KmsanViolation, KtsanState,
};
use crate::time::ChipId;

const DEFAULT_PTR_BYTES: u8 = 8;
const KTSAN_EVENT_MULTIPLIER: usize = 8;
const MIN_KTSAN_ACCESS_SIZE: u32 = 1;
const SCAN_PAGE_SIZE: u64 = 4096;
const SCAN_PAGE_MASK: u64 = SCAN_PAGE_SIZE - 1;

const fn default_endian() -> Endianness {
    Endianness::Little
}

fn decode_ptr(bytes: &[u8], step: usize, endian: Endianness) -> u64 {
    if step == 4 {
        let raw = [bytes[0], bytes[1], bytes[2], bytes[3]];
        match endian {
            Endianness::Little => u64::from(u32::from_le_bytes(raw)),
            Endianness::Big => u64::from(u32::from_be_bytes(raw)),
        }
    } else {
        let raw = [
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ];
        match endian {
            Endianness::Little => u64::from_le_bytes(raw),
            Endianness::Big => u64::from_be_bytes(raw),
        }
    }
}

/// Maximum total bytes scanned in a single [`KmemleakTracker::scan`] invocation (`64 MiB`).
pub const MAX_KMEMLEAK_SCAN_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum tracked live kernel allocations in [`KmemleakTracker`].
pub const MAX_KMEMLEAK_ALLOCS: usize = 262_144;

/// Single live kernel allocation tracked by [`KmemleakTracker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct KmemleakAlloc {
    /// Inclusive allocation base address.
    pub addr: u64,
    /// Allocation size in bytes.
    pub size: u64,
    /// Allocation site program counter.
    pub alloc_pc: u64,
    /// Monotonic allocation sequence number.
    pub seq: u64,
    /// Minimum distinct references required to avoid reporting as a leak (default `1`).
    pub min_count: u32,
}

/// Summary produced by [`KmemleakTracker::scan`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KmemleakReport {
    /// Total live allocations inspected.
    pub live_count: usize,
    /// Total reachable allocations found.
    pub reachable_count: usize,
    /// Total bytes scanned across roots and reachable objects.
    pub bytes_scanned: u64,
    /// `true` if [`MAX_KMEMLEAK_SCAN_BYTES`] was hit before exhausting the scan queue.
    pub truncated: bool,
    /// Unreferenced (or below `min_count`) allocations sorted by ascending `addr`.
    pub leaks: Vec<KmemleakAlloc>,
}

/// Conservative mark-and-sweep kernel memory-leak detector (`G29`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KmemleakTracker {
    next_seq: u64,
    ptr_bytes: u8,
    #[serde(default = "default_endian")]
    endian: Endianness,
    allocs: BTreeMap<u64, KmemleakAlloc>,
    roots: Vec<(u64, u64)>,
}

impl Default for KmemleakTracker {
    fn default() -> Self {
        Self::new(DEFAULT_PTR_BYTES)
    }
}

impl KmemleakTracker {
    /// Create a new little-endian tracker for `ptr_bytes` (`4` or `8`, clamped).
    #[must_use]
    pub fn new(ptr_bytes: u8) -> Self {
        Self::with_endian(ptr_bytes, Endianness::Little)
    }

    /// Create a new tracker with explicit `ptr_bytes` (`4` or `8`, clamped) and byte order.
    #[must_use]
    pub fn with_endian(ptr_bytes: u8, endian: Endianness) -> Self {
        Self {
            next_seq: 0,
            ptr_bytes: if ptr_bytes == 4 { 4 } else { DEFAULT_PTR_BYTES },
            endian,
            allocs: BTreeMap::new(),
            roots: Vec::new(),
        }
    }

    /// Return the pointer byte order used by [`Self::scan`].
    #[must_use]
    pub const fn endian(&self) -> Endianness {
        self.endian
    }

    /// Update the pointer byte order used by [`Self::scan`].
    pub const fn set_endian(&mut self, endian: Endianness) {
        self.endian = endian;
    }

    /// Record a live kernel allocation at `[addr, addr + size)` (`min_count` clamped to `>= 1`).
    pub fn alloc(&mut self, addr: u64, size: u64, alloc_pc: u64, min_count: u32) -> bool {
        if size == 0
            || addr.checked_add(size).is_none()
            || (self.allocs.len() >= MAX_KMEMLEAK_ALLOCS && !self.allocs.contains_key(&addr))
        {
            return false;
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        let _prev = self.allocs.insert(
            addr,
            KmemleakAlloc {
                addr,
                size,
                alloc_pc,
                seq,
                min_count: min_count.max(1),
            },
        );
        true
    }

    /// Remove a freed allocation rooted at `addr`.
    pub fn free(&mut self, addr: u64) -> bool {
        self.allocs.remove(&addr).is_some()
    }

    /// Register a static/root memory span `[start, start + len)` (e.g. `.data`, `.bss`, stacks).
    pub fn add_root(&mut self, start: u64, len: u64) {
        if len > 0 && start.checked_add(len).is_some() && self.roots.len() < MAX_KMEMLEAK_ALLOCS {
            self.roots.push((start, len));
        }
    }

    /// Return the number of currently live tracked allocations.
    #[must_use]
    pub fn live_count(&self) -> usize {
        self.allocs.len()
    }

    /// Find the allocation containing `ptr` (supports interior pointers).
    fn find_containing(&self, ptr: u64) -> Option<u64> {
        let (&base, alloc) = self.allocs.range(..=ptr).next_back()?;
        if ptr < base.saturating_add(alloc.size) {
            Some(base)
        } else {
            None
        }
    }

    /// Scan `roots`, optional `reg_roots`, and reachable live allocations in `mmu` to detect leaks.
    ///
    /// Reads **physical** memory directly via `read_phys_raw` (no VA-to-PA translation), interprets
    /// candidate pointers using [`Self::endian`], and clips each read to 4 KiB page boundaries so
    /// an unaligned root straddling an unmapped page still scans its mapped prefix. When scanning
    /// virtual-address kernel roots/allocations under paging, use [`Self::scan_with_va_translator`]
    /// or [`Self::scan_with_endian_and_translator`].
    pub fn scan(&self, mmu: &SoftMmu, space: AddressSpaceId, reg_roots: &[u64]) -> KmemleakReport {
        self.scan_with_endian_and_translator(mmu, space, self.endian, reg_roots, Some)
    }

    /// Scan physical memory like [`Self::scan`], overriding pointer byte order with `endian`.
    pub fn scan_with_endian(
        &self,
        mmu: &SoftMmu,
        space: AddressSpaceId,
        endian: Endianness,
        reg_roots: &[u64],
    ) -> KmemleakReport {
        self.scan_with_endian_and_translator(mmu, space, endian, reg_roots, Some)
    }

    /// Scan virtual-address roots and allocations using `translate` (`va -> Option<pa>`) and
    /// [`Self::endian`]. Pages where `translate` returns `None` are skipped without aborting.
    pub fn scan_with_va_translator<F>(
        &self,
        mmu: &SoftMmu,
        space: AddressSpaceId,
        reg_roots: &[u64],
        translate: F,
    ) -> KmemleakReport
    where
        F: FnMut(u64) -> Option<u64>,
    {
        self.scan_with_endian_and_translator(mmu, space, self.endian, reg_roots, translate)
    }

    /// Scan roots and allocations with explicit pointer `endian` and `translate` (`va -> Option<pa>`).
    pub fn scan_with_endian_and_translator<F>(
        &self,
        mmu: &SoftMmu,
        space: AddressSpaceId,
        endian: Endianness,
        reg_roots: &[u64],
        mut translate: F,
    ) -> KmemleakReport
    where
        F: FnMut(u64) -> Option<u64>,
    {
        let mut ref_counts: FastMap<u64, u32> = FastMap::default();
        let mut queued: FastSet<u64> = FastSet::default();
        let mut worklist: Vec<(u64, u64)> = self.roots.clone();
        let step = if self.ptr_bytes == 4 {
            4
        } else {
            usize::from(DEFAULT_PTR_BYTES)
        };

        for &ptr in reg_roots {
            if let Some(base) = self.find_containing(ptr) {
                let c = ref_counts.entry(base).or_insert(0);
                *c = c.saturating_add(1);
                if let Some(a) = self.allocs.get(&base)
                    && *c >= a.min_count
                    && queued.insert(base)
                {
                    worklist.push((a.addr, a.size));
                }
            }
        }

        let mut bytes_scanned = 0u64;
        let mut truncated = false;
        let mut buf = [0u8; SCAN_PAGE_SIZE as usize];

        while let Some((span_start, span_len)) = worklist.pop() {
            let mut off = 0u64;
            while off < span_len {
                if bytes_scanned >= MAX_KMEMLEAK_SCAN_BYTES {
                    truncated = true;
                    break;
                }
                let chunk_addr = span_start.saturating_add(off);
                let page_rem = SCAN_PAGE_SIZE - (chunk_addr & SCAN_PAGE_MASK);
                let take = (span_len - off)
                    .min(buf.len() as u64)
                    .min(page_rem)
                    .min(MAX_KMEMLEAK_SCAN_BYTES - bytes_scanned);
                let n = take as usize;
                if let Some(phys_addr) = translate(chunk_addr)
                    && mmu
                        .read_phys_raw(Address::new(space, phys_addr), &mut buf[..n])
                        .is_ok()
                {
                    let mut i = 0usize;
                    while i + step <= n {
                        let ptr = decode_ptr(&buf[i..], step, endian);
                        if let Some(base) = self.find_containing(ptr) {
                            let c = ref_counts.entry(base).or_insert(0);
                            *c = c.saturating_add(1);
                            if let Some(a) = self.allocs.get(&base)
                                && *c >= a.min_count
                                && queued.insert(base)
                            {
                                worklist.push((a.addr, a.size));
                            }
                        }
                        i += step;
                    }
                }
                bytes_scanned = bytes_scanned.saturating_add(take);
                off = off.saturating_add(take.max(1));
            }
            if truncated {
                break;
            }
        }

        let mut leaks = Vec::new();
        for (&base, &alloc) in &self.allocs {
            if !queued.contains(&base) {
                leaks.push(alloc);
            }
        }
        KmemleakReport {
            live_count: self.allocs.len(),
            reachable_count: queued.len(),
            bytes_scanned,
            truncated,
            leaks,
        }
    }
}

/// Detected kernel symbol-source container format (4-byte magic auto-detect for `--kernel-syms`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KernelSymsFormat {
    /// ELF binary (`vmlinux`, `\x7fELF`).
    Elf,
    /// Gzip-compressed symbol/kernel blob (`\x1f\x8b`).
    GzipCompressed,
    /// Zstd-compressed symbol/kernel blob (`\x28\xb5\x2f\xfd`).
    ZstdCompressed,
    /// BTF type info blob (`0xeb9f` LE/BE).
    Btf,
    /// ASCII `System.map` / `/proc/kallsyms` (`<hex> <type> <name>`).
    SystemMap,
    /// Unrecognized format.
    Unknown,
}

/// Auto-detect kernel symbol input format from leading 4-byte magic or ASCII `System.map` syntax.
#[must_use]
pub fn detect_kernel_syms_format(bytes: &[u8]) -> KernelSymsFormat {
    if bytes.len() >= 4 {
        match &bytes[0..4] {
            b"\x7fELF" => return KernelSymsFormat::Elf,
            [0x28, 0xb5, 0x2f, 0xfd] => return KernelSymsFormat::ZstdCompressed,
            _ => {}
        }
    }
    if bytes.len() >= 2 {
        match &bytes[0..2] {
            [0x1f, 0x8b] => return KernelSymsFormat::GzipCompressed,
            [0x9f, 0xeb] | [0xeb, 0x9f] => return KernelSymsFormat::Btf,
            _ => {}
        }
    }
    let head = &bytes[..bytes.len().min(512)];
    let start = head
        .iter()
        .position(|&b| !matches!(b, b' ' | b'\t' | b'\r' | b'\n'))
        .unwrap_or(head.len());
    let rest = &head[start..];
    let line_end = rest.iter().position(|&b| b == b'\n').unwrap_or(rest.len());
    if let Ok(first) = core::str::from_utf8(&rest[..line_end])
        && !first.trim().is_empty()
    {
        let mut parts = first.split_whitespace();
        if let (Some(addr), Some(kind), Some(_name)) = (parts.next(), parts.next(), parts.next())
            && (addr.len() == 8 || addr.len() == 16)
            && addr.bytes().all(|b| b.is_ascii_hexdigit())
            && kind.len() == 1
            && kind.bytes().all(|b| b.is_ascii_alphabetic())
        {
            return KernelSymsFormat::SystemMap;
        }
    }
    KernelSymsFormat::Unknown
}

/// Single parsed kernel symbol from `System.map` or `/proc/kallsyms`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct KernelSymbol {
    /// Virtual address of the symbol.
    pub addr: u64,
    /// Single-character `nm` symbol type (`T`, `t`, `D`, `d`, `B`, `R`, `W`, ...).
    pub kind: char,
    /// Symbol name.
    pub name: String,
    /// Optional kernel module name (`[ext4]`).
    pub module: Option<String>,
}

/// Parse an ASCII `System.map` / `/proc/kallsyms` listing into ascending-address order,
/// capped at `max_entries`.
#[must_use]
pub fn parse_system_map(text: &str, max_entries: usize) -> Vec<KernelSymbol> {
    let mut out = Vec::new();
    for line in text.lines() {
        if out.len() >= max_entries {
            break;
        }
        let mut parts = line.split_whitespace();
        let (Some(addr_s), Some(kind_s), Some(name)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        let Ok(addr) = u64::from_str_radix(addr_s, 16) else {
            continue;
        };
        let mut chars = kind_s.chars();
        let (Some(kind), None) = (chars.next(), chars.next()) else {
            continue;
        };
        let module = parts
            .next()
            .map(|m| m.trim_matches(['[', ']']).to_string())
            .filter(|m| !m.is_empty());
        out.push(KernelSymbol {
            addr,
            kind,
            name: name.to_string(),
            module,
        });
    }
    out.sort();
    out.dedup_by(|a, b| a.addr == b.addr && a.name == b.name);
    out
}

/// Resolve the closest symbol at or before `addr` in a sorted slice returned by [`parse_system_map`].
#[must_use]
pub fn lookup_kernel_symbol(syms: &[KernelSymbol], addr: u64) -> Option<(&KernelSymbol, u64)> {
    let idx = syms.partition_point(|s| s.addr <= addr).checked_sub(1)?;
    let sym = &syms[idx];
    Some((sym, addr.saturating_sub(sym.addr)))
}

/// Canonical conservative `kmemleak` scanner attached inside [`SysSanitizerSuite`].
// PUBLIC-SDK: kmemleak scanner alias consumed by SysSanitizerSuite and CLI callers.
pub type KmemleakScanner = KmemleakTracker;

/// Watch-range and buffer configuration for runtime KTSAN tracking inside [`SysSanitizerSuite`].
// PUBLIC-SDK: KTSAN configuration struct for SysSanitizerConfig.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KtsanConfig {
    /// Inclusive start address monitored for cross-chip data races.
    pub watch_start: u64,
    /// Exclusive end address monitored for cross-chip data races.
    pub watch_end: u64,
    /// Maximum raw access events retained by [`KtsanState`].
    pub max_events: usize,
    /// Maximum detected race reports retained by [`KtsanState`].
    pub max_races: usize,
}

impl Default for KtsanConfig {
    fn default() -> Self {
        Self {
            watch_start: 0,
            watch_end: u64::MAX,
            max_events: DEFAULT_MAX_SANITIZER_REPORTS * KTSAN_EVENT_MULTIPLIER,
            max_races: DEFAULT_MAX_SANITIZER_REPORTS,
        }
    }
}

/// Feature toggles and parameters for constructing a [`SysSanitizerSuite`].
// PUBLIC-SDK: typed runtime sanitizer configuration for Chip, Machine, and `gndli sys`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SysSanitizerConfig {
    /// Optional KASAN shadow-byte checker configuration.
    pub kasan: Option<KasanConfig>,
    /// Optional KMSAN uninitialized-read report cap (enables KMSAN when `Some`).
    pub kmsan_max_reports: Option<usize>,
    /// Optional KTSAN cross-chip data-race detector configuration.
    pub ktsan: Option<KtsanConfig>,
    /// Optional `kmemleak` pointer width in bytes (`4` or `8`; enables scanner when `Some`).
    pub kmemleak_ptr_bytes: Option<u8>,
}

impl SysSanitizerConfig {
    /// Construct a configuration from boolean CLI toggles using default detector parameters.
    #[must_use]
    pub fn from_flags(kasan: bool, kmsan: bool, ktsan: bool, kmemleak: bool) -> Self {
        Self {
            kasan: kasan.then(KasanConfig::default),
            kmsan_max_reports: kmsan.then_some(DEFAULT_MAX_SANITIZER_REPORTS),
            ktsan: ktsan.then(KtsanConfig::default),
            kmemleak_ptr_bytes: kmemleak.then_some(DEFAULT_PTR_BYTES),
        }
    }

    /// Return `true` when at least one runtime detector or `kmemleak` scanner is enabled.
    #[must_use]
    pub const fn any_enabled(&self) -> bool {
        self.kasan.is_some()
            || self.kmsan_max_reports.is_some()
            || self.ktsan.is_some()
            || self.kmemleak_ptr_bytes.is_some()
    }
}

/// Deterministic summary snapshot of findings recorded by [`SysSanitizerSuite`].
// PUBLIC-SDK: typed sanitizer report returned by Machine::sanitizer_report and SysSanitizerSuite.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SysSanitizerReport {
    /// Whether `KASAN` is enabled.
    pub kasan_enabled: bool,
    /// Whether `KMSAN` is enabled.
    pub kmsan_enabled: bool,
    /// Whether `KTSAN` is enabled.
    pub ktsan_enabled: bool,
    /// Whether `kmemleak` is enabled.
    pub kmemleak_enabled: bool,
    /// Recorded `KASAN` violations.
    pub kasan_violations: Vec<KasanViolation>,
    /// Recorded `KMSAN` uninitialized-read violations.
    pub kmsan_violations: Vec<KmsanViolation>,
    /// Recorded `KTSAN` cross-chip data races.
    pub ktsan_races: Vec<DataRaceReport>,
    /// Most recent `kmemleak` scan reports keyed by [`ChipId`].
    pub kmemleak_reports: BTreeMap<ChipId, KmemleakReport>,
    /// Total guest RAM reads observed through attached [`SysSanitizerInjector`] hooks.
    pub observed_reads: u64,
    /// Total guest RAM writes observed through attached [`SysSanitizerInjector`] hooks.
    pub observed_writes: u64,
}

impl SysSanitizerReport {
    /// Return the total count of findings across KASAN, KMSAN, KTSAN, and `kmemleak`.
    #[must_use]
    pub fn total_findings(&self) -> usize {
        let leaks: usize = self
            .kmemleak_reports
            .values()
            .map(|report| report.leaks.len())
            .sum();
        self.kasan_violations
            .len()
            .saturating_add(self.kmsan_violations.len())
            .saturating_add(self.ktsan_races.len())
            .saturating_add(leaks)
    }
}

/// Unified optional runtime kernel sanitizer suite attachable to [`Chip`] or [`crate::Machine`].
// PUBLIC-SDK: attachable kernel sanitizer suite unifying KASAN, KMSAN, KTSAN, and kmemleak.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SysSanitizerSuite {
    /// Optional KASAN shadow-byte checker.
    pub kasan: Option<KasanState>,
    /// Optional KMSAN byte-level uninitialized-memory tracker.
    pub kmsan: Option<KmsanState>,
    /// Optional cross-chip KTSAN vector-clock race detector.
    pub ktsan: Option<KtsanState>,
    /// Optional conservative `kmemleak` pointer scanner.
    pub kmemleak: Option<KmemleakScanner>,
    ktsan_watch_start: u64,
    ktsan_watch_end: u64,
    kmemleak_reports: BTreeMap<ChipId, KmemleakReport>,
    observed_reads: u64,
    observed_writes: u64,
}

impl SysSanitizerSuite {
    /// Build a [`SysSanitizerSuite`] from `config`.
    #[must_use]
    pub fn new(config: SysSanitizerConfig) -> Self {
        let ktsan_cfg = config.ktsan;
        Self {
            kasan: config.kasan.map(KasanState::new),
            kmsan: config.kmsan_max_reports.map(KmsanState::new),
            ktsan: ktsan_cfg.map(|cfg| KtsanState::new(cfg.max_events, cfg.max_races)),
            kmemleak: config.kmemleak_ptr_bytes.map(KmemleakScanner::new),
            ktsan_watch_start: ktsan_cfg.map_or(0, |cfg| cfg.watch_start),
            ktsan_watch_end: ktsan_cfg.map_or(u64::MAX, |cfg| cfg.watch_end),
            kmemleak_reports: BTreeMap::new(),
            observed_reads: 0,
            observed_writes: 0,
        }
    }

    /// Build a [`SysSanitizerSuite`] directly from boolean CLI flags using default settings.
    #[must_use]
    pub fn from_flags(kasan: bool, kmsan: bool, ktsan: bool, kmemleak: bool) -> Self {
        Self::new(SysSanitizerConfig::from_flags(
            kasan, kmsan, ktsan, kmemleak,
        ))
    }

    /// Wrap this suite in an `Arc<Mutex<...>>` ready for sharing across chips and [`crate::Machine`].
    #[must_use]
    pub fn into_shared(self) -> Arc<Mutex<Self>> {
        Arc::new(Mutex::new(self))
    }

    /// Return `true` when at least one per-access detector (`KASAN`, `KMSAN`, or `KTSAN`) is active.
    #[must_use]
    pub const fn has_active_hooks(&self) -> bool {
        self.kasan.is_some() || self.kmsan.is_some() || self.ktsan.is_some()
    }

    /// Restrict live KTSAN access recording to `[start, end)`.
    pub const fn set_ktsan_watch_range(&mut self, start: u64, end: u64) {
        self.ktsan_watch_start = start;
        self.ktsan_watch_end = end;
    }

    const fn ktsan_covers(&self, addr: u64, size: u32) -> bool {
        if self.ktsan_watch_start >= self.ktsan_watch_end {
            return false;
        }
        let span = if size < MIN_KTSAN_ACCESS_SIZE {
            MIN_KTSAN_ACCESS_SIZE
        } else {
            size
        };
        let end_incl = addr.saturating_add((span - 1) as u64);
        addr < self.ktsan_watch_end && end_incl >= self.ktsan_watch_start
    }

    /// Feed a guest memory read at `(chip, pc, addr, size)` into all enabled detectors.
    pub fn record_read(&mut self, chip: ChipId, pc: u64, addr: u64, size: u32, is_atomic: bool) {
        self.observed_reads = self.observed_reads.saturating_add(1);
        if let Some(kasan) = self.kasan.as_mut() {
            let _violation = kasan.check_local(pc, addr, size, false);
        }
        if let Some(kmsan) = self.kmsan.as_mut() {
            let _violation = kmsan.check_read(pc, addr, size);
        }
        if self.ktsan_covers(addr, size)
            && let Some(ktsan) = self.ktsan.as_mut()
        {
            let _race = ktsan.record_access(chip, pc, addr, size, false, is_atomic);
        }
    }

    /// Feed a guest memory write at `(chip, pc, addr, size)` into all enabled detectors.
    pub fn record_write(&mut self, chip: ChipId, pc: u64, addr: u64, size: u32, is_atomic: bool) {
        self.observed_writes = self.observed_writes.saturating_add(1);
        if let Some(kasan) = self.kasan.as_mut() {
            let _violation = kasan.check_local(pc, addr, size, true);
        }
        if let Some(kmsan) = self.kmsan.as_mut() {
            kmsan.mark_init(addr, u64::from(size));
        }
        if self.ktsan_covers(addr, size)
            && let Some(ktsan) = self.ktsan.as_mut()
        {
            let _race = ktsan.record_access(chip, pc, addr, size, true, is_atomic);
        }
    }

    /// Run `kmemleak` against `chip` (translating through `chip`'s live MMU when paging is active),
    /// cache the resulting [`KmemleakReport`] under `chip.id()`, and return it.
    ///
    /// Returns `None` if `self.kmemleak` is disabled.
    pub fn scan_chip(&mut self, chip: &Chip, reg_roots: &[u64]) -> Option<KmemleakReport> {
        let scanner = self.kmemleak.as_ref()?;
        let report = chip.scan_kmemleak_virtual(scanner, reg_roots);
        let _prev = self.kmemleak_reports.insert(chip.id(), report.clone());
        Some(report)
    }

    /// Store an externally computed [`KmemleakReport`] for `chip_id`.
    pub fn record_kmemleak_report(&mut self, chip_id: ChipId, report: KmemleakReport) {
        let _prev = self.kmemleak_reports.insert(chip_id, report);
    }

    /// Produce a deterministic [`SysSanitizerReport`] snapshot of all recorded findings.
    #[must_use]
    pub fn report(&self) -> SysSanitizerReport {
        SysSanitizerReport {
            kasan_enabled: self.kasan.is_some(),
            kmsan_enabled: self.kmsan.is_some(),
            ktsan_enabled: self.ktsan.is_some(),
            kmemleak_enabled: self.kmemleak.is_some(),
            kasan_violations: self
                .kasan
                .as_ref()
                .map_or_else(Vec::new, |state| state.reports().to_vec()),
            kmsan_violations: self
                .kmsan
                .as_ref()
                .map_or_else(Vec::new, |state| state.reports().to_vec()),
            ktsan_races: self
                .ktsan
                .as_ref()
                .map_or_else(Vec::new, |state| state.races().to_vec()),
            kmemleak_reports: self.kmemleak_reports.clone(),
            observed_reads: self.observed_reads,
            observed_writes: self.observed_writes,
        }
    }

    /// Clear recorded violation/race/leak reports while keeping shadow memory and tracked allocations.
    pub fn clear_reports(&mut self) {
        if let Some(kasan) = self.kasan.as_mut() {
            kasan.clear_reports();
        }
        if let Some(kmsan) = self.kmsan.as_mut() {
            kmsan.clear_reports();
        }
        if let Some(ktsan) = self.ktsan.as_mut() {
            ktsan.clear_races();
        }
        self.kmemleak_reports.clear();
        self.observed_reads = 0;
        self.observed_writes = 0;
    }
}

/// [`CodeInjector`] adapter forwarding live guest RAM accesses on one [`Chip`] into a shared
/// [`SysSanitizerSuite`].
// PUBLIC-SDK: CodeInjector bridge forwarding live Chip memory accesses to SysSanitizerSuite.
#[derive(Clone, Debug)]
pub struct SysSanitizerInjector {
    chip: ChipId,
    ram_space: AddressSpaceId,
    suite: Arc<Mutex<SysSanitizerSuite>>,
    last_pc: u64,
}

impl SysSanitizerInjector {
    /// Construct an injector monitoring `ram_space` accesses executed by `chip`.
    #[must_use]
    pub fn new(
        chip: ChipId,
        ram_space: AddressSpaceId,
        suite: Arc<Mutex<SysSanitizerSuite>>,
    ) -> Self {
        Self {
            chip,
            ram_space,
            suite,
            last_pc: 0,
        }
    }
}

impl CodeInjector for SysSanitizerInjector {
    fn is_active(&self) -> bool {
        match self.suite.lock() {
            Ok(guard) => guard.has_active_hooks(),
            Err(_poisoned) => false,
        }
    }

    fn on_insn_start(&mut self, addr: Address, _decoded: &DecodedInst, _cpu: &CpuState) {
        self.last_pc = addr.offset;
    }

    fn on_mem_read(&mut self, addr: Address, size: u32) {
        self.on_mem_read_atomic(addr, size, false);
    }

    fn on_mem_read_atomic(&mut self, addr: Address, size: u32, is_atomic: bool) {
        if addr.space == self.ram_space
            && let Ok(mut guard) = self.suite.lock()
        {
            guard.record_read(self.chip, self.last_pc, addr.offset, size, is_atomic);
        }
    }

    fn on_mem_write(&mut self, addr: Address, size: u32) {
        self.on_mem_write_atomic(addr, size, false);
    }

    fn on_mem_write_atomic(&mut self, addr: Address, size: u32, is_atomic: bool) {
        if addr.space == self.ram_space
            && let Ok(mut guard) = self.suite.lock()
        {
            guard.record_write(self.chip, self.last_pc, addr.offset, size, is_atomic);
        }
    }
}

/// Outcome returned by [`Chip::switch_domain_slot`] and [`crate::Machine::switch_chip_domain`].
// PUBLIC-SDK: typed domain-switch summary indicating TLB bank assignment and flush status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DomainSwitchReport {
    /// Residency result returned by [`DomainSlotTable::switch_to`].
    pub outcome: DomainSwitchOutcome,
    /// `SoftMmu` [`MmuMode`] bank activated for this domain (`0..NB_MMU_MODES`).
    pub tlb_bank: MmuMode,
    /// `true` when `SoftMmu` TLBs had to be flushed (slot miss/eviction), `false` on hit.
    pub flushed_tlb: bool,
}

impl Chip {
    /// Return `true` when an attached [`SysSanitizerSuite`] has at least one per-access hook
    /// (`KASAN`, `KMSAN`, or `KTSAN`) enabled.
    pub(crate) fn sanitizer_has_active_hooks(&self) -> bool {
        let Some(ref suite) = self.sanitizer_suite else {
            return false;
        };
        match suite.lock() {
            Ok(guard) => guard.has_active_hooks(),
            Err(_poisoned) => false,
        }
    }

    /// Synchronize the attached [`gndli_jit::JitEngine`] with the current per-access sanitizer
    /// hook state: keeps JIT enabled while flushing cached inline data TLBs and enabling
    /// `INTERCEPT_CALLOTHER` whenever `KASAN`/`KMSAN`/`KTSAN` hooks are active so RAM accesses
    /// route through the JIT memory observer and atomic instructions report exact `is_atomic`.
    pub(crate) fn sync_sanitizer_jit(&mut self) -> Result<bool, SysError> {
        let active = self.sanitizer_has_active_hooks();
        if active == self.sanitizer_hooks_active {
            return Ok(active);
        }
        let needs_overlay_intercept = self.overlay_requires_callother_intercept();
        if let Some(jit) = self.jit.as_mut() {
            if active {
                let _evicted = jit.flush_data_tlbs(&self.emu)?;
                let mask = jit.intercept_mask() | gndli_jit::INTERCEPT_CALLOTHER;
                jit.set_intercept_mask(mask);
            } else if !needs_overlay_intercept {
                let mask = jit.intercept_mask() & !gndli_jit::INTERCEPT_CALLOTHER;
                jit.set_intercept_mask(mask);
            }
        }
        self.sanitizer_hooks_active = active;
        Ok(active)
    }

    /// Attach (or detach with `None`) a shared [`SysSanitizerSuite`] to this chip.
    ///
    /// Installs a [`SysSanitizerInjector`] for Tier-0 / atomic / MMIO paths and keeps any
    /// attached [`gndli_jit::JitEngine`] active: when per-access detectors (`KASAN`, `KMSAN`, or
    /// `KTSAN`) are enabled, inline native TLB population is bypassed so every JIT RAM load/store
    /// reports into `suite` while ALU, register, and branch logic remain JIT-compiled.
    pub fn attach_sanitizer_suite(&mut self, suite: Option<Arc<Mutex<SysSanitizerSuite>>>) {
        self.sanitizer_suite = suite.clone();
        match suite {
            Some(shared) => {
                let injector = SysSanitizerInjector::new(self.id, self.default_space(), shared);
                self.set_internal_code_injector(Some(Box::new(injector)));
            }
            None => {
                self.set_internal_code_injector(None);
            }
        }
        let _sync_res = self.sync_sanitizer_jit();
    }

    /// Run `kmemleak` from `suite` over this chip's memory (using live VA translation when paging
    /// is enabled) and cache the report inside `suite`.
    pub fn scan_kmemleak_suite(
        &self,
        suite: &Arc<Mutex<SysSanitizerSuite>>,
        reg_roots: &[u64],
    ) -> Result<Option<KmemleakReport>, SysError> {
        let mut guard = suite.lock().map_err(|_poisoned| {
            SysError::InvalidConfig("SysSanitizerSuite mutex poisoned".to_string())
        })?;
        Ok(guard.scan_chip(self, reg_roots))
    }

    /// Switch this chip's active `SoftMmu` TLB bank via `slots` without issuing a full `SoftMmu`
    /// flush on resident domain hits.
    ///
    /// Each slot index `0..slots.capacity()` (`<= NB_MMU_MODES`) maps to its own dedicated
    /// [`MmuMode`] bank. On [`DomainSwitchOutcome::Hit`], only `SoftMmu` (and optional JIT)
    /// active mode is switched, preserving sibling banks and [`SoftMmu::data_tlb_epoch`]. On
    /// [`DomainSwitchOutcome::Installed`], [`Self::flush_all_tlbs`] runs fail-closed before
    /// activating the newly assigned or evicted bank.
    ///
    /// Callers that invoke [`Self::flush_all_tlbs`] directly must also call
    /// [`DomainSlotTable::flush_all`] (or [`Self::invalidate_domain_vmid`]) to keep residency
    /// metadata synchronized; [`crate::Machine::reset`], [`crate::Machine::restore`], and
    /// [`crate::Machine::invalidate_chip_domain_vmid`] already do so automatically.
    pub fn switch_domain_slot(
        &mut self,
        slots: &mut DomainSlotTable,
        key: DomainSlotKey,
    ) -> Result<DomainSwitchReport, SysError> {
        let _valid_mode = key
            .mode
            .validate()
            .map_err(|err| SysError::InvalidConfig(err.to_string()))?;
        if slots.capacity() > NB_MMU_MODES {
            return Err(SysError::InvalidConfig(format!(
                "DomainSlotTable capacity {} exceeds SoftMmu NB_MMU_MODES ({NB_MMU_MODES})",
                slots.capacity()
            )));
        }
        let outcome = slots.switch_to(key);
        let (slot, flushed_tlb) = match outcome {
            DomainSwitchOutcome::Hit { slot } => (slot, false),
            DomainSwitchOutcome::Installed { slot, .. } => {
                self.flush_all_tlbs()?;
                (slot, true)
            }
        };
        let tlb_bank =
            MmuMode::new(slot as u8).map_err(|err| SysError::InvalidConfig(err.to_string()))?;
        self.emu.set_mmu_mode(tlb_bank);
        if let Some(jit) = self.jit.as_mut() {
            jit.set_mmu_mode(tlb_bank);
        }
        Ok(DomainSwitchReport {
            outcome,
            tlb_bank,
            flushed_tlb,
        })
    }

    /// Evict all resident entries for `vmid` from `slots`, flushing `SoftMmu` TLBs when at least
    /// one slot was removed.
    pub fn invalidate_domain_vmid(
        &mut self,
        slots: &mut DomainSlotTable,
        vmid: u16,
    ) -> Result<usize, SysError> {
        let removed = slots.invalidate_vmid(vmid);
        if removed > 0 {
            self.flush_all_tlbs()?;
        }
        Ok(removed)
    }
}
