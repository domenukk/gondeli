//! Clean-room `KMEMLEAK` conservative pointer scanner and kernel symbol 4-byte magic detector.
//!
//! Strictly `#![forbid(unsafe_code)]`, `wasm32`-clean, deterministic (`BTreeMap` at boundaries,
//! `FastSet` on internal scan worklists), and bounded against oversized scans.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use gndli_core::{Address, AddressSpaceId, Endianness, FastMap, FastSet};
use gndli_emu::SoftMmu;
use serde::{Deserialize, Serialize};

const DEFAULT_PTR_BYTES: u8 = 8;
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
