//! Zero-extra-dependency fuzzing bridge matching LibAFL's observer/executor protocol.
//!
//! Provides an AFL-style [`EdgeCoverageMap`] (`cur ^ (prev >> 1)` with saturating hit counts
//! and conditional-branch fallthrough tracking), bounded [`CmpLogTable`], and [`FuzzDriver`]
//! with `< 1 ms` CoW snapshot/dirty-page restore between executions.
//!
//! Note: `libafl_bolts` / `libafl` are intentionally omitted as required dependencies
//! because even minimal `libafl_bolts` pulls 94+ crates; this module matches LibAFL's
//! observer/executor contract cleanly with zero extra dependencies and stays `wasm32`-clean.

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
#[cfg(not(target_family = "wasm"))]
use std::time::Instant;

use gndli_core::Address;
use gndli_emu::{CodeInjector, CpuState, EmuExit, EmuSnapshot, Emulator, SanitizerKind};
use gndli_jit::JitEngine;
use gndli_sleigh::{DecodedInst, PcodeOp};
use serde::{Deserialize, Serialize};

use crate::error::SysError;

/// Default AFL-style edge-coverage map size (`64 KiB`).
pub const DEFAULT_COVERAGE_MAP_SIZE: usize = 65_536;

/// Upper bound on [`EdgeCoverageMap`] length in bytes (`16 MiB`).
pub const MAX_COVERAGE_MAP_SIZE: usize = 16 * 1024 * 1024;

/// Default bounded capacity of [`CmpLogTable`].
pub const DEFAULT_CMPLOG_CAPACITY: usize = 4_096;

/// AFL-style `cur ^ (prev >> 1)` edge-coverage bitmap with saturating hit counters.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EdgeCoverageMap {
    map: Vec<u8>,
    mask: usize,
    prev_loc: usize,
    pending_cbranch_fallthrough: Option<u64>,
    #[serde(skip)]
    dirty: Vec<u32>,
    #[serde(skip)]
    dirty_valid: bool,
}

impl PartialEq for EdgeCoverageMap {
    fn eq(&self, other: &Self) -> bool {
        self.map == other.map
            && self.mask == other.mask
            && self.prev_loc == other.prev_loc
            && self.pending_cbranch_fallthrough == other.pending_cbranch_fallthrough
    }
}

impl Eq for EdgeCoverageMap {}

impl Default for EdgeCoverageMap {
    fn default() -> Self {
        Self::new(DEFAULT_COVERAGE_MAP_SIZE)
    }
}

impl EdgeCoverageMap {
    /// Allocate a zeroed coverage map sized to the next power of two in
    /// `256..=MAX_COVERAGE_MAP_SIZE` (clamped so `usize::MAX` cannot panic).
    #[must_use]
    pub fn new(size: usize) -> Self {
        let cap = size.clamp(256, MAX_COVERAGE_MAP_SIZE).next_power_of_two();
        Self {
            map: vec![0u8; cap],
            mask: cap - 1,
            prev_loc: 0,
            pending_cbranch_fallthrough: None,
            dirty: Vec::new(),
            dirty_valid: true,
        }
    }

    /// Return the map length in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Return `true` if the map has zero length (always `false` since min size is `256`).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Borrow the raw byte bitmap.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.map
    }

    /// Clear all hit counters and reset `prev_loc` between fuzzing executions.
    pub fn reset(&mut self) {
        if self.dirty_valid {
            for &idx in &self.dirty {
                if let Some(slot) = self.map.get_mut(idx as usize) {
                    *slot = 0;
                }
            }
            self.dirty.clear();
        } else {
            self.map.fill(0);
            self.dirty.clear();
            self.dirty_valid = self.map.len() <= MAX_COVERAGE_MAP_SIZE;
        }
        self.prev_loc = 0;
        self.pending_cbranch_fallthrough = None;
    }

    /// Record a control-flow edge targeting `to_pc` using `idx = (cur ^ prev_loc) & mask`.
    pub fn record_edge(&mut self, to_pc: u64) {
        let cur = (mix_pc(to_pc) as usize) & self.mask;
        let idx = (cur ^ self.prev_loc) & self.mask;
        let prev = self.map[idx];
        self.map[idx] = prev.saturating_add(1);
        if prev == 0 && self.dirty_valid {
            if self.dirty.len() < self.map.len() / 2 {
                self.dirty.push(idx as u32);
            } else {
                self.dirty_valid = false;
                self.dirty.clear();
            }
        }
        self.prev_loc = cur >> 1;
        self.pending_cbranch_fallthrough = None;
    }

    /// Return the number of non-zero edge slots in this run's bitmap.
    #[must_use]
    pub fn non_zero_count(&self) -> usize {
        if self.dirty_valid {
            self.dirty.len()
        } else {
            self.map.iter().filter(|&&b| b != 0).count()
        }
    }

    /// Merge this run's hit buckets into a persistent `virgin` map (`0xff` = unseen),
    /// returning the count of newly discovered edges.
    pub fn merge_into_virgin(&self, virgin: &mut [u8]) -> usize {
        let mut new_edges = 0usize;
        if self.dirty_valid {
            let limit = self.map.len().min(virgin.len());
            for &idx in &self.dirty {
                let i = idx as usize;
                if i >= limit {
                    continue;
                }
                let hit = self.map[i];
                if hit == 0 {
                    continue;
                }
                let bucket = hit_bucket(hit);
                let slot = &mut virgin[i];
                if *slot == 0xff {
                    new_edges += 1;
                }
                *slot &= !bucket;
            }
            return new_edges;
        }
        for (&hit, slot) in self.map.iter().zip(virgin.iter_mut()) {
            if hit == 0 {
                continue;
            }
            let bucket = hit_bucket(hit);
            if *slot == 0xff {
                new_edges += 1;
            }
            *slot &= !bucket;
        }
        new_edges
    }

    /// Compute a canonical BLAKE3 digest of the raw bitmap.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        *blake3::hash(&self.map).as_bytes()
    }
}

impl CodeInjector for EdgeCoverageMap {
    fn on_insn_start(&mut self, addr: Address, decoded: &DecodedInst, _cpu: &CpuState) {
        if let Some(ft) = self.pending_cbranch_fallthrough.take()
            && addr.offset == ft
        {
            self.record_edge(ft);
        }
        if has_guest_cbranch(decoded) {
            self.pending_cbranch_fallthrough = Some(decoded.fallthrough_addr().offset);
        }
    }

    fn on_edge(&mut self, _from: Address, to: Address, _is_indirect: bool) {
        self.record_edge(to.offset);
    }
}

/// One integer comparison observation captured for CmpLog / input-to-state mutation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CmpLogEntry {
    /// Guest instruction address performing the comparison.
    pub addr: u64,
    /// P-Code comparison opcode.
    pub op: PcodeOp,
    /// Operand width in bytes.
    pub width: u32,
    /// Left-hand operand value.
    pub lhs: u64,
    /// Right-hand operand value.
    pub rhs: u64,
}

/// Bounded table of comparison operands observed during a single fuzzing execution.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CmpLogTable {
    entries: Vec<CmpLogEntry>,
    capacity: usize,
}

impl Default for CmpLogTable {
    fn default() -> Self {
        Self::new(DEFAULT_CMPLOG_CAPACITY)
    }
}

impl CmpLogTable {
    /// Create an empty `CmpLogTable` capped at `capacity` entries.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            entries: Vec::new(),
            capacity: capacity.max(1),
        }
    }

    /// Append an entry if capacity permits.
    pub fn record(&mut self, entry: CmpLogEntry) {
        if self.entries.len() < self.capacity {
            self.entries.push(entry);
        }
    }

    /// Borrow all recorded entries.
    #[must_use]
    pub fn entries(&self) -> &[CmpLogEntry] {
        &self.entries
    }

    /// Return the number of recorded entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return `true` if no entries have been recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Clear all recorded entries.
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

#[derive(Clone, Debug)]
struct FeedbackState {
    coverage: EdgeCoverageMap,
    cmplog: CmpLogTable,
}

struct FeedbackSummary {
    edges_hit: usize,
    new_edges: usize,
    cmplog_count: usize,
}

/// Shared [`CodeInjector`] updating both [`EdgeCoverageMap`] and [`CmpLogTable`].
#[derive(Clone, Debug)]
pub struct FuzzInjector {
    state: Arc<Mutex<FeedbackState>>,
    run_gen: Arc<AtomicU64>,
    last_gen: u64,
    pending_ft: Option<u64>,
    enable_cmplog: bool,
}

impl FuzzInjector {
    #[inline]
    fn sync_run_gen(&mut self) {
        let cur_gen = self.run_gen.load(Ordering::Acquire);
        if cur_gen != self.last_gen {
            self.last_gen = cur_gen;
            self.pending_ft = None;
        }
    }
}

impl CodeInjector for FuzzInjector {
    fn on_insn_start(&mut self, addr: Address, decoded: &DecodedInst, _cpu: &CpuState) {
        self.sync_run_gen();
        let hit_ft = self.pending_ft.take().filter(|&ft| addr.offset == ft);
        if has_guest_cbranch(decoded) {
            self.pending_ft = Some(decoded.fallthrough_addr().offset);
        }
        if let Some(ft) = hit_ft
            && let Ok(mut st) = self.state.lock()
        {
            st.coverage.record_edge(ft);
        }
    }

    fn on_edge(&mut self, from: Address, to: Address, is_indirect: bool) {
        self.sync_run_gen();
        self.pending_ft = None;
        if let Ok(mut st) = self.state.lock() {
            st.coverage.on_edge(from, to, is_indirect);
        }
    }

    fn on_cmp(&mut self, addr: Address, op: PcodeOp, lhs: u64, rhs: u64, width: u32) {
        if !self.enable_cmplog {
            return;
        }
        if let Ok(mut st) = self.state.lock() {
            st.cmplog.record(CmpLogEntry {
                addr: addr.offset,
                op,
                width,
                lhs,
                rhs,
            });
        }
    }
}

/// Where [`FuzzDriver`] injects each mutated input payload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum InputTarget {
    /// Write bytes into guest RAM at `addr` (truncated to `max_len`).
    Memory {
        /// Base guest RAM offset.
        addr: u64,
        /// Maximum number of bytes written per execution.
        max_len: usize,
        /// Optional register updated with the injected byte length.
        len_reg: Option<String>,
        /// Append a trailing `0x00` byte when `written < max_len`.
        zero_terminate: bool,
    },
    /// Load up to 16 little-endian bytes directly into a named register.
    Register(String),
}

/// LibAFL-aligned execution outcome classification.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FuzzOutcome {
    /// Guest exited cleanly (`SyscallExit`).
    Ok,
    /// Guest reached a halt instruction (`Halted` / `Breakpoint`).
    Halted,
    /// Guest triggered a memory fault, divide-by-zero, decode error, or host trap.
    Crash {
        /// Faulting guest address.
        addr: u64,
        /// Diagnostic detail.
        detail: String,
    },
    /// Guest exceeded the per-run instruction budget.
    Timeout,
    /// Inline sanitizer (ASan-lite, MSan-lite, shadow call stack) triggered.
    Sanitizer {
        /// Sanitizer violation category.
        kind: SanitizerKind,
        /// Faulting address.
        addr: u64,
        /// Diagnostic detail.
        detail: String,
    },
    /// Guest hit an unmodeled `CALLOTHER` userop.
    Unmodeled {
        /// Diagnostic detail.
        detail: String,
    },
}

/// Per-execution result returned by [`FuzzDriver::run_one`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FuzzRunResult {
    /// Classified execution outcome.
    pub outcome: FuzzOutcome,
    /// Retired guest instructions during this run.
    pub insns_executed: u64,
    /// Non-zero edge slots hit during this run.
    pub edges_hit: usize,
    /// Newly discovered edge slots added to the corpus virgin map.
    pub new_edges: usize,
    /// Number of CmpLog entries recorded during this run.
    pub cmplog_count: usize,
    /// Snapshot restoration time in nanoseconds (`0` on `wasm32`).
    pub restore_ns: u64,
}

/// Cumulative statistics maintained by [`FuzzDriver`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FuzzStats {
    /// Total inputs executed.
    pub executions: u64,
    /// Total crash outcomes.
    pub crashes: u64,
    /// Total timeout outcomes.
    pub timeouts: u64,
    /// Total sanitizer outcomes.
    pub sanitizers: u64,
    /// Total unmodeled outcomes.
    pub unmodeled: u64,
    /// Cumulative retired instructions.
    pub total_insns: u64,
    /// Total unique edges discovered across all runs.
    pub unique_edges: usize,
}

/// Deterministic snapshot-based fuzzing executor for [`Emulator`] and optional [`JitEngine`].
pub struct FuzzDriver {
    base: EmuSnapshot,
    target: InputTarget,
    max_insns: u64,
    feedback: Arc<Mutex<FeedbackState>>,
    run_gen: Arc<AtomicU64>,
    virgin_map: Vec<u8>,
    stats: FuzzStats,
    last_cmplog: Vec<CmpLogEntry>,
}

impl core::fmt::Debug for FuzzDriver {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FuzzDriver")
            .field("target", &self.target)
            .field("max_insns", &self.max_insns)
            .field("stats", &self.stats)
            .finish_non_exhaustive()
    }
}

impl FuzzDriver {
    /// Capture `emu`'s current state as the reset baseline, enable `SoftMmu` dirty-page
    /// logging for `O(dirty_pages)` restores, and attach the coverage/CmpLog [`CodeInjector`].
    pub fn from_emulator(
        emu: &mut Emulator,
        target: InputTarget,
        max_insns: u64,
        map_size: usize,
        cmplog_capacity: usize,
    ) -> Self {
        let coverage = EdgeCoverageMap::new(map_size);
        let virgin_len = coverage.len();
        let feedback = Arc::new(Mutex::new(FeedbackState {
            coverage,
            cmplog: CmpLogTable::new(cmplog_capacity),
        }));
        let run_gen = Arc::new(AtomicU64::new(0));
        emu.set_code_injector(Some(Box::new(FuzzInjector {
            state: Arc::clone(&feedback),
            run_gen: Arc::clone(&run_gen),
            last_gen: 0,
            pending_ft: None,
            enable_cmplog: cmplog_capacity > 0,
        })));
        let base = emu.snapshot();
        emu.mmu_mut().begin_dirty_log();
        Self {
            base,
            target,
            max_insns: max_insns.max(1),
            feedback,
            run_gen,
            virgin_map: vec![0xffu8; virgin_len],
            stats: FuzzStats::default(),
            last_cmplog: Vec::new(),
        }
    }

    /// Execute `input` on `emu` (Tier-0), collect coverage & CmpLog, and restore the baseline.
    pub fn run_one(&mut self, emu: &mut Emulator, input: &[u8]) -> Result<FuzzRunResult, SysError> {
        self.prepare_run(emu, input)?;
        let before = emu.icount();
        let exit = emu.run(self.max_insns);
        let insns = emu.icount().saturating_sub(before);
        self.finish_run(emu, None, exit, insns)
    }

    /// Execute `input` using `jit` over `emu`, collect feedback, and restore the baseline.
    pub fn run_one_jit(
        &mut self,
        emu: &mut Emulator,
        jit: &mut JitEngine,
        input: &[u8],
    ) -> Result<FuzzRunResult, SysError> {
        self.prepare_run(emu, input)?;
        let before = emu.icount();
        let exit = jit.run(emu, self.max_insns)?;
        let insns = emu.icount().saturating_sub(before);
        self.finish_run(emu, Some(jit), exit, insns)
    }

    fn prepare_run(&mut self, emu: &mut Emulator, input: &[u8]) -> Result<(), SysError> {
        if let Ok(mut st) = self.feedback.lock() {
            st.coverage.reset();
            st.cmplog.clear();
        }
        let _prev_gen = self.run_gen.fetch_add(1, Ordering::Release);
        let space = emu.isa_info().default_space;
        match &self.target {
            InputTarget::Memory {
                addr,
                max_len,
                len_reg,
                zero_terminate,
            } => {
                let n = input.len().min(*max_len);
                if n > 0 {
                    emu.mmu_mut()
                        .write_bytes(Address::new(space, *addr), &input[..n])
                        .map_err(|f| SysError::Fuzz(f.to_string()))?;
                }
                if *zero_terminate && n < *max_len {
                    emu.mmu_mut()
                        .write_bytes(Address::new(space, addr.saturating_add(n as u64)), &[0])
                        .map_err(|f| SysError::Fuzz(f.to_string()))?;
                }
                if let Some(reg) = len_reg {
                    emu.set_reg(reg, n as u128)?;
                }
            }
            InputTarget::Register(name) => {
                let mut raw = [0u8; 16];
                let n = input.len().min(16);
                raw[..n].copy_from_slice(&input[..n]);
                emu.set_reg(name, u128::from_le_bytes(raw))?;
            }
        }
        Ok(())
    }

    fn finish_run(
        &mut self,
        emu: &mut Emulator,
        jit: Option<&mut JitEngine>,
        exit: EmuExit,
        insns: u64,
    ) -> Result<FuzzRunResult, SysError> {
        let summary = match self.feedback.lock() {
            Ok(st) => {
                let edges_hit = st.coverage.non_zero_count();
                let new_edges = st.coverage.merge_into_virgin(&mut self.virgin_map);
                self.last_cmplog.clear();
                self.last_cmplog.extend_from_slice(st.cmplog.entries());
                FeedbackSummary {
                    edges_hit,
                    new_edges,
                    cmplog_count: self.last_cmplog.len(),
                }
            }
            Err(_poisoned) => {
                return Err(SysError::Fuzz("fuzz feedback mutex poisoned".to_string()));
            }
        };

        let restore_ns = self.restore_fast(emu, jit)?;
        let outcome = classify_exit(exit);
        self.stats.executions = self.stats.executions.saturating_add(1);
        self.stats.total_insns = self.stats.total_insns.saturating_add(insns);
        self.stats.unique_edges = self.stats.unique_edges.saturating_add(summary.new_edges);
        match outcome {
            FuzzOutcome::Crash { .. } => self.stats.crashes += 1,
            FuzzOutcome::Timeout => self.stats.timeouts += 1,
            FuzzOutcome::Sanitizer { .. } => self.stats.sanitizers += 1,
            FuzzOutcome::Unmodeled { .. } => self.stats.unmodeled += 1,
            FuzzOutcome::Ok | FuzzOutcome::Halted => {}
        }
        Ok(FuzzRunResult {
            outcome,
            insns_executed: insns,
            edges_hit: summary.edges_hit,
            new_edges: summary.new_edges,
            cmplog_count: summary.cmplog_count,
            restore_ns,
        })
    }

    fn restore_fast(
        &self,
        emu: &mut Emulator,
        jit: Option<&mut JitEngine>,
    ) -> Result<u64, SysError> {
        #[cfg(not(target_family = "wasm"))]
        let t0 = Instant::now();
        let touched_code = if emu.mmu().dirty_log().is_active() {
            let had_smc = emu.mmu().has_smc_events();
            let report = emu.restore_dirty_from(&self.base, true);
            report.touched_code_page || had_smc
        } else {
            emu.restore(&self.base);
            emu.mmu_mut().begin_dirty_log();
            true
        };
        if touched_code {
            emu.clear_decode_cache();
            if let Some(engine) = jit {
                let _flushed = engine.flush()?;
            }
        }
        #[cfg(not(target_family = "wasm"))]
        {
            Ok(t0.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64)
        }
        #[cfg(target_family = "wasm")]
        {
            Ok(0)
        }
    }

    /// Borrow cumulative [`FuzzStats`].
    #[must_use]
    pub const fn stats(&self) -> &FuzzStats {
        &self.stats
    }

    /// Borrow the persistent corpus virgin map (`0xff` = edge never hit).
    #[must_use]
    pub fn virgin_map(&self) -> &[u8] {
        &self.virgin_map
    }

    /// Return a copy of the most recent run's edge-coverage bitmap.
    #[must_use]
    pub fn last_coverage_map(&self) -> Vec<u8> {
        match self.feedback.lock() {
            Ok(st) => st.coverage.as_slice().to_vec(),
            Err(_poisoned) => Vec::new(),
        }
    }

    /// Copy the most recent run's edge-coverage bitmap into `dst` without allocating,
    /// returning the number of bytes written (`min(map.len(), dst.len())`).
    pub fn copy_last_coverage_into(&self, dst: &mut [u8]) -> usize {
        match self.feedback.lock() {
            Ok(st) => {
                let src = st.coverage.as_slice();
                let n = src.len().min(dst.len());
                dst[..n].copy_from_slice(&src[..n]);
                n
            }
            Err(_poisoned) => 0,
        }
    }

    /// Borrow the CmpLog entries captured during the most recent run.
    #[must_use]
    pub fn last_cmplog(&self) -> &[CmpLogEntry] {
        &self.last_cmplog
    }

    /// Reset the persistent corpus virgin map and `unique_edges` counter.
    pub fn reset_corpus_coverage(&mut self) {
        self.virgin_map.fill(0xff);
        self.stats.unique_edges = 0;
    }
}

fn classify_exit(exit: EmuExit) -> FuzzOutcome {
    match exit {
        EmuExit::SyscallExit(_) => FuzzOutcome::Ok,
        EmuExit::Halted | EmuExit::Breakpoint(_) => FuzzOutcome::Halted,
        EmuExit::StepLimit => FuzzOutcome::Timeout,
        EmuExit::SanitizerTrap { kind, addr, detail } => FuzzOutcome::Sanitizer {
            kind,
            addr: addr.offset,
            detail,
        },
        EmuExit::UnmodeledOp { name, addr, .. } => FuzzOutcome::Unmodeled {
            detail: format!("unmodeled userop `{name}` at {addr}"),
        },
        EmuExit::MemFault { addr, kind } => FuzzOutcome::Crash {
            addr: addr.offset,
            detail: format!("memory fault ({kind})"),
        },
        EmuExit::DivideByZero { addr } => FuzzOutcome::Crash {
            addr: addr.offset,
            detail: "divide by zero".to_string(),
        },
        EmuExit::DecodeError { addr, msg } => FuzzOutcome::Crash {
            addr: addr.offset,
            detail: format!("decode error: {msg}"),
        },
        EmuExit::HostTrap(msg) => FuzzOutcome::Crash {
            addr: 0,
            detail: msg,
        },
        EmuExit::Watchpoint { addr, is_write } => FuzzOutcome::Crash {
            addr: addr.offset,
            detail: format!("{} watchpoint", if is_write { "write" } else { "read" }),
        },
        EmuExit::SelfModifyingCode { .. } => FuzzOutcome::Ok,
    }
}

#[inline]
fn has_guest_cbranch(decoded: &DecodedInst) -> bool {
    if decoded.ops.is_empty() {
        return false;
    }
    decoded.ops.iter().rev().any(|op| {
        op.op == PcodeOp::CBranch
            && op
                .inputs
                .first()
                .is_some_and(|v| v.space == decoded.addr.space)
    })
}

#[inline]
const fn mix_pc(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

#[inline]
const fn hit_bucket(count: u8) -> u8 {
    match count {
        0 => 0,
        1 => 1 << 0,
        2 => 1 << 1,
        3 => 1 << 2,
        4..=7 => 1 << 3,
        8..=15 => 1 << 4,
        16..=31 => 1 << 5,
        32..=127 => 1 << 6,
        128..=255 => 1 << 7,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coverage_map_clamps_size_bounds() {
        assert_eq!(EdgeCoverageMap::new(0).len(), 256);
        assert_eq!(EdgeCoverageMap::new(300).len(), 512);
        assert_eq!(
            EdgeCoverageMap::new(usize::MAX).len(),
            MAX_COVERAGE_MAP_SIZE
        );
    }

    #[test]
    fn coverage_map_sparse_and_dense_dirty_tracking_and_serde() {
        let mut cov = EdgeCoverageMap::new(256);
        assert!(cov.dirty_valid);
        cov.record_edge(0x1000);
        cov.record_edge(0x1004);
        cov.record_edge(0x1000);
        let expected_nz = cov.as_slice().iter().filter(|&&b| b != 0).count();
        assert_eq!(cov.non_zero_count(), expected_nz);

        // Deserialized map falls back to full scan and compares equal to the original.
        let bytes = postcard::to_allocvec(&cov).unwrap();
        let mut decoded: EdgeCoverageMap = postcard::from_bytes(&bytes).unwrap();
        assert!(!decoded.dirty_valid);
        assert_eq!(decoded, cov);
        assert_eq!(decoded.non_zero_count(), expected_nz);

        let mut virgin_a = vec![0xffu8; 256];
        let mut virgin_b = vec![0xffu8; 256];
        assert_eq!(cov.merge_into_virgin(&mut virgin_a), expected_nz);
        assert_eq!(decoded.merge_into_virgin(&mut virgin_b), expected_nz);
        assert_eq!(virgin_a, virgin_b);

        // Shorter virgin slice does not panic in sparse or fallback mode.
        let mut short_a = vec![0xffu8; 16];
        let mut short_b = vec![0xffu8; 16];
        assert_eq!(
            cov.merge_into_virgin(&mut short_a),
            decoded.merge_into_virgin(&mut short_b)
        );
        assert_eq!(short_a, short_b);

        decoded.reset();
        assert!(decoded.dirty_valid);
        assert_eq!(decoded.non_zero_count(), 0);
        assert!(decoded.as_slice().iter().all(|&b| b == 0));

        // Dense saturation switches cleanly to full-scan fallback and recovers on reset.
        for pc in 0..8_192u64 {
            cov.record_edge(pc);
        }
        assert!(!cov.dirty_valid);
        let dense_nz = cov.as_slice().iter().filter(|&&b| b != 0).count();
        assert_eq!(cov.non_zero_count(), dense_nz);
        cov.reset();
        assert!(cov.dirty_valid);
        assert_eq!(cov.non_zero_count(), 0);
        assert!(cov.as_slice().iter().all(|&b| b == 0));
    }

    #[test]
    fn fuzz_injector_skips_cmplog_when_disabled() {
        let state = Arc::new(Mutex::new(FeedbackState {
            coverage: EdgeCoverageMap::new(256),
            cmplog: CmpLogTable::new(4),
        }));
        let mut inj = FuzzInjector {
            state: Arc::clone(&state),
            run_gen: Arc::new(AtomicU64::new(0)),
            last_gen: 0,
            pending_ft: None,
            enable_cmplog: false,
        };
        inj.on_cmp(
            Address::new(gndli_core::AddressSpaceId(0), 0x10),
            PcodeOp::IntEqual,
            1,
            2,
            4,
        );
        assert!(state.lock().unwrap().cmplog.is_empty());
    }
}
