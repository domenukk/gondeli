//! User-mode dynamic sanitizers (`TSan4B`, `UBSan`, `LSan`, and `CxxEhBudget`) (`G29`).
//!
//! Strictly `#![forbid(unsafe_code)]`, deterministic at all output boundaries, and
//! `wasm32-unknown-unknown`-compatible.
//!
//! - [`Tsan4B`]: 4-byte-granule, 4-slot shadow-state data-race detector backed by per-thread
//!   vector clocks (happens-before edges for thread spawn, join, mutex lock/unlock).
//! - [`UbsanChecker`]: signed overflow (add/sub/mul), invalid shift width/negative shift,
//!   division by zero / `INT_MIN / -1`, null dereference, and misaligned access checks.
//! - [`LsanScanner`]: deterministic conservative mark-and-sweep leak detector over live
//!   [`DropInAllocator`] allocations seeded from guest registers and mapped stack/data roots.
//! - [`CxxEhBudget`]: deterministic resource cap limiting nested C++ exception unwind depth,
//!   total throws, and landing-pad dispatch steps.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{
    Address, AddressSpaceId, Endianness, FastMap, FastSet, new_fast_map, new_fast_set,
};
use gndli_sleigh::{DecodedInst, PcodeInst, PcodeOp};
use serde::{Deserialize, Serialize};

use crate::alloc_dropin::DropInAllocator;
use crate::error::EmuExit;
use crate::mem::{PAGE_SIZE, SoftMmu};
use crate::sanitizer::CodeInjector;
use crate::state::CpuState;
use crate::vmi::{ViolationCode, ViolationRecord, ViolationRing};

/// Default maximum recorded user-sanitizer findings before dropping new entries.
pub const DEFAULT_MAX_SANITIZER_FINDINGS: usize = 4_096;

/// Default maximum concurrent C++ unwind frame depth permitted by [`CxxEhBudget`].
pub const DEFAULT_MAX_CXX_EH_DEPTH: usize = 1_024;

/// Default maximum cumulative C++ `throw` operations permitted by [`CxxEhBudget`].
pub const DEFAULT_MAX_CXX_EH_THROWS: u64 = 16_384;

/// Default maximum cumulative unwind/landing-pad steps permitted by [`CxxEhBudget`].
pub const DEFAULT_MAX_CXX_EH_STEPS: u64 = 1_048_576;

/// Category of finding reported by [`UserSanitizerSuite`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum UserSanitizerKind {
    /// Concurrent conflicting non-atomic accesses on the same 4-byte granule (`TSan4B`).
    DataRace,
    /// Undefined behavior detected by [`UbsanChecker`].
    UndefinedBehavior,
    /// Live heap allocation unreachable from all scanned roots (`LSan`).
    MemoryLeak,
    /// C++ exception unwinding exceeded [`CxxEhBudget`].
    CxxEhBudgetExceeded,
}

/// Specific UB subclass flagged by [`UbsanChecker`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum UbKind {
    /// Signed integer addition overflow.
    SignedAddOverflow = 1,
    /// Signed integer subtraction overflow.
    SignedSubOverflow = 2,
    /// Signed integer multiplication overflow.
    SignedMulOverflow = 3,
    /// Shift count is negative or `>= bit_width`.
    ShiftOutOfBounds = 4,
    /// Integer division or remainder by zero.
    DivByZero = 5,
    /// Signed `INT_MIN / -1` or `INT_MIN % -1` overflow.
    SignedDivOverflow = 6,
    /// Dereference of a null (`0`) pointer.
    NullDeref = 7,
    /// Memory access address is not aligned to the required boundary.
    MisalignedAccess = 8,
}

/// One structured user-mode sanitizer finding.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct UserSanitizerFinding {
    /// Finding category.
    pub kind: UserSanitizerKind,
    /// Guest thread ID (or `0` when single-threaded / scan-time).
    pub tid: u32,
    /// Guest instruction address (or `0` for post-run `LSan` scan).
    pub pc: u64,
    /// Offending memory address or leaked allocation base pointer.
    pub addr: u64,
    /// Auxiliary numeric code (e.g. [`UbKind`] discriminant or leaked byte size).
    pub aux: u32,
    /// Human-readable description.
    pub detail: String,
}

impl UserSanitizerFinding {
    /// Convert this finding into a compact [`ViolationRecord`] for [`ViolationRing`].
    #[must_use]
    pub const fn to_record(&self) -> ViolationRecord {
        let code = match self.kind {
            UserSanitizerKind::DataRace => ViolationCode::DataRace,
            UserSanitizerKind::UndefinedBehavior => ViolationCode::UndefinedBehavior,
            UserSanitizerKind::MemoryLeak => ViolationCode::MemoryLeak,
            UserSanitizerKind::CxxEhBudgetExceeded => ViolationCode::CxxEhBudget,
        };
        ViolationRecord {
            code,
            tid: self.tid,
            pc: self.pc,
            addr: self.addr,
            aux: self.aux,
            taint_tag: 0,
        }
    }
}

/// One shadow access slot inside a 4-byte [`Tsan4B`] granule cell.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TsanSlot {
    tid: u32,
    epoch: u32,
    byte_mask: u8,
    is_write: bool,
    is_atomic: bool,
    valid: bool,
}

impl TsanSlot {
    #[inline]
    const fn conflicts_with(
        self,
        tid: u32,
        byte_mask: u8,
        is_write: bool,
        is_atomic: bool,
    ) -> bool {
        self.valid
            && self.tid != tid
            && (self.byte_mask & byte_mask) != 0
            && (self.is_write || is_write)
            && !(self.is_atomic && is_atomic)
    }
}

/// 4-byte-granule, 4-slot happens-before data-race detector (`TSan4B`).
#[derive(Clone, Debug)]
pub struct Tsan4B {
    enabled: bool,
    clocks: FastMap<u32, FastMap<u32, u32>>,
    mutex_clocks: FastMap<u64, FastMap<u32, u32>>,
    shadow: FastMap<(AddressSpaceId, u64), ([TsanSlot; 4], u8)>,
    max_granules: usize,
    findings: Vec<UserSanitizerFinding>,
    max_findings: usize,
    current_pc: u64,
}

impl Default for Tsan4B {
    fn default() -> Self {
        Self::new()
    }
}

impl Tsan4B {
    /// Default cap on distinct tracked 4-byte shadow granules (`1_048_576`).
    pub const DEFAULT_MAX_GRANULES: usize = 1_048_576;

    /// Create an enabled [`Tsan4B`] detector with thread `1` initialized at epoch `1`.
    #[must_use]
    pub fn new() -> Self {
        let mut s = Self {
            enabled: true,
            clocks: new_fast_map(),
            mutex_clocks: new_fast_map(),
            shadow: new_fast_map(),
            max_granules: Self::DEFAULT_MAX_GRANULES,
            findings: Vec::new(),
            max_findings: DEFAULT_MAX_SANITIZER_FINDINGS,
            current_pc: 0,
        };
        s.ensure_thread(1);
        s
    }

    /// Enable or disable race tracking without discarding existing vector clocks.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Return `true` when tracking is enabled.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Return the number of distinct 4-byte granules currently tracked.
    #[must_use]
    pub fn tracked_granules(&self) -> usize {
        self.shadow.len()
    }

    /// Borrow all recorded data-race findings.
    #[must_use]
    pub fn findings(&self) -> &[UserSanitizerFinding] {
        &self.findings
    }

    /// Clear all recorded findings.
    pub fn clear_findings(&mut self) {
        self.findings.clear();
    }

    /// Record a `parent` -> `child` happens-before edge when spawning a thread.
    pub fn on_thread_create(&mut self, parent: u32, child: u32) {
        self.ensure_thread(parent);
        let parent_vc = self
            .clocks
            .get(&parent)
            .cloned()
            .unwrap_or_else(new_fast_map);
        let child_vc = self.clocks.entry(child).or_insert_with(new_fast_map);
        merge_clock(child_vc, &parent_vc);
        let ce = child_vc.entry(child).or_insert(0);
        *ce = ce.saturating_add(1);
        self.bump_epoch(parent);
    }

    /// Record a `child` -> `parent` happens-before edge when joining a thread.
    pub fn on_thread_join(&mut self, parent: u32, child: u32) {
        let Some(child_vc) = self.clocks.get(&child).cloned() else {
            return;
        };
        self.ensure_thread(parent);
        if let Some(parent_vc) = self.clocks.get_mut(&parent) {
            merge_clock(parent_vc, &child_vc);
        }
        self.bump_epoch(parent);
    }

    /// Record a release edge from `tid` to `mutex_addr` on unlock.
    pub fn on_mutex_unlock(&mut self, tid: u32, mutex_addr: u64) {
        self.ensure_thread(tid);
        let t_vc = self.clocks.get(&tid).cloned().unwrap_or_else(new_fast_map);
        let m_vc = self
            .mutex_clocks
            .entry(mutex_addr)
            .or_insert_with(new_fast_map);
        merge_clock(m_vc, &t_vc);
        self.bump_epoch(tid);
    }

    /// Record an acquire edge from `mutex_addr` to `tid` on lock.
    pub fn on_mutex_lock(&mut self, tid: u32, mutex_addr: u64) {
        self.ensure_thread(tid);
        if let Some(m_vc) = self.mutex_clocks.get(&mutex_addr).cloned()
            && let Some(t_vc) = self.clocks.get_mut(&tid)
        {
            merge_clock(t_vc, &m_vc);
        }
    }

    /// Record a guest memory access of `size` bytes at `addr` by `tid`, returning `Some(finding)`
    /// on the first detected data race for this access.
    pub fn record_access(
        &mut self,
        tid: u32,
        pc: u64,
        addr: Address,
        size: u32,
        is_write: bool,
        is_atomic: bool,
    ) -> Option<UserSanitizerFinding> {
        if !self.enabled || size == 0 {
            return None;
        }
        let span = u64::from(size.min(64));
        let cur_epoch = self.ensure_thread(tid);
        let mut first_race: Option<UserSanitizerFinding> = None;
        let mut off = 0u64;
        while off < span {
            let Some(cur) = addr.offset.checked_add(off) else {
                break;
            };
            let granule = cur >> 2;
            let lane = (cur & 3) as u32;
            let take = (span - off).min(u64::from(4 - lane)) as u32;
            let mask = (((1u32 << take) - 1) << lane) as u8;
            let key = (addr.space, granule);

            if let Some((slots, _)) = self.shadow.get(&key) {
                for slot in slots {
                    if slot.conflicts_with(tid, mask, is_write, is_atomic)
                        && !self.happens_before(slot.tid, slot.epoch, tid)
                        && first_race.is_none()
                    {
                        let finding = UserSanitizerFinding {
                            kind: UserSanitizerKind::DataRace,
                            tid,
                            pc,
                            addr: cur,
                            aux: size,
                            detail: format!(
                                "data race at {addr} ({size}B): tid={tid} {} conflicts with tid={} {}",
                                if is_write { "write" } else { "read" },
                                slot.tid,
                                if slot.is_write { "write" } else { "read" }
                            ),
                        };
                        if self.findings.len() < self.max_findings {
                            self.findings.push(finding.clone());
                        }
                        first_race = Some(finding);
                        break;
                    }
                }
            }

            if self.shadow.len() < self.max_granules || self.shadow.contains_key(&key) {
                let (slots, cursor) = self
                    .shadow
                    .entry(key)
                    .or_insert_with(|| ([TsanSlot::default(); 4], 0));
                let new_slot = TsanSlot {
                    tid,
                    epoch: cur_epoch,
                    byte_mask: mask,
                    is_write,
                    is_atomic,
                    valid: true,
                };
                if let Some(pos) = slots.iter().position(|s| {
                    !s.valid
                        || (s.tid == tid
                            && s.is_write == is_write
                            && s.is_atomic == is_atomic
                            && s.byte_mask == mask)
                }) {
                    slots[pos] = new_slot;
                } else {
                    let idx = usize::from(*cursor) & 3;
                    slots[idx] = new_slot;
                    *cursor = cursor.wrapping_add(1);
                }
            }
            off += u64::from(take);
        }
        first_race
    }

    fn ensure_thread(&mut self, tid: u32) -> u32 {
        let vc = self.clocks.entry(tid).or_insert_with(new_fast_map);
        *vc.entry(tid).or_insert(1)
    }

    fn bump_epoch(&mut self, tid: u32) {
        let vc = self.clocks.entry(tid).or_insert_with(new_fast_map);
        let e = vc.entry(tid).or_insert(1);
        *e = e.saturating_add(1);
    }

    fn happens_before(&self, earlier_tid: u32, earlier_epoch: u32, reader_tid: u32) -> bool {
        self.clocks
            .get(&reader_tid)
            .and_then(|vc| vc.get(&earlier_tid))
            .is_some_and(|&seen| earlier_epoch <= seen)
    }
}

fn merge_clock(dst: &mut FastMap<u32, u32>, src: &FastMap<u32, u32>) {
    for (&tid, &epoch) in src {
        let slot = dst.entry(tid).or_insert(0);
        if epoch > *slot {
            *slot = epoch;
        }
    }
}

/// Undefined-behavior checker (`UBSan`) for arithmetic, shift, division, null, and alignment.
#[derive(Clone, Debug)]
pub struct UbsanChecker {
    enabled: bool,
    trap_on_error: bool,
    check_alignment: bool,
    findings: Vec<UserSanitizerFinding>,
    max_findings: usize,
    current_pc: u64,
    pending_trap: Option<EmuExit>,
}

impl Default for UbsanChecker {
    fn default() -> Self {
        Self::new()
    }
}

impl UbsanChecker {
    /// Create an enabled, non-trapping [`UbsanChecker`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            enabled: true,
            trap_on_error: false,
            check_alignment: false,
            findings: Vec::new(),
            max_findings: DEFAULT_MAX_SANITIZER_FINDINGS,
            current_pc: 0,
            pending_trap: None,
        }
    }

    /// Enable or disable checking.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Return `true` when checking is enabled.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Configure whether checks also return `Err(EmuExit::HostTrap)` on violation.
    pub fn set_trap_on_error(&mut self, trap: bool) {
        self.trap_on_error = trap;
    }

    /// Return `true` when violations also arm a synchronous `HostTrap`.
    #[must_use]
    pub const fn traps_on_error(&self) -> bool {
        self.trap_on_error
    }

    /// Drain any pending synchronous trap recorded while `trap_on_error` is enabled.
    pub fn take_pending_trap(&mut self) -> Option<EmuExit> {
        self.pending_trap.take()
    }

    /// Configure whether [`UserSanitizerSuite`]'s `CodeInjector` memory hooks enforce natural
    /// power-of-two access alignment (defaults to `false` to avoid false positives on
    /// unaligned-friendly ISAs such as `x86_64`; direct [`Self::check_pointer`] calls always
    /// respect their explicit `align` argument).
    pub fn set_check_alignment(&mut self, check: bool) {
        self.check_alignment = check;
    }

    /// Return `true` when `CodeInjector` memory hooks enforce natural access alignment.
    #[must_use]
    pub const fn checks_alignment(&self) -> bool {
        self.check_alignment
    }

    /// Borrow all recorded UB findings.
    #[must_use]
    pub fn findings(&self) -> &[UserSanitizerFinding] {
        &self.findings
    }

    /// Clear recorded UB findings and any armed pending trap.
    pub fn clear_findings(&mut self) {
        self.findings.clear();
        self.pending_trap = None;
    }

    /// Check signed addition `a + b` at bit width `bits` (`8`, `16`, `32`, or `64`).
    pub fn check_signed_add(
        &mut self,
        pc: u64,
        a: i64,
        b: i64,
        bits: u32,
    ) -> Result<bool, EmuExit> {
        let sa = trunc_signed(a, bits);
        let sb = trunc_signed(b, bits);
        let sum = i128::from(sa) + i128::from(sb);
        let (lo, hi) = signed_bounds(bits);
        if sum < lo || sum > hi {
            return self.report(
                pc,
                0,
                UbKind::SignedAddOverflow,
                format!("signed {bits}-bit add overflow: {sa} + {sb}"),
            );
        }
        Ok(true)
    }

    /// Check signed subtraction `a - b` at bit width `bits` (`8`, `16`, `32`, or `64`).
    pub fn check_signed_sub(
        &mut self,
        pc: u64,
        a: i64,
        b: i64,
        bits: u32,
    ) -> Result<bool, EmuExit> {
        let sa = trunc_signed(a, bits);
        let sb = trunc_signed(b, bits);
        let diff = i128::from(sa) - i128::from(sb);
        let (lo, hi) = signed_bounds(bits);
        if diff < lo || diff > hi {
            return self.report(
                pc,
                0,
                UbKind::SignedSubOverflow,
                format!("signed {bits}-bit sub overflow: {sa} - {sb}"),
            );
        }
        Ok(true)
    }

    /// Check signed multiplication `a * b` at bit width `bits` (`8`, `16`, `32`, or `64`).
    pub fn check_signed_mul(
        &mut self,
        pc: u64,
        a: i64,
        b: i64,
        bits: u32,
    ) -> Result<bool, EmuExit> {
        let sa = trunc_signed(a, bits);
        let sb = trunc_signed(b, bits);
        let prod = i128::from(sa) * i128::from(sb);
        let (lo, hi) = signed_bounds(bits);
        if prod < lo || prod > hi {
            return self.report(
                pc,
                0,
                UbKind::SignedMulOverflow,
                format!("signed {bits}-bit mul overflow: {sa} * {sb}"),
            );
        }
        Ok(true)
    }

    /// Check that signed shift exponent `shift` is in `0..bits`.
    pub fn check_shift(&mut self, pc: u64, shift: i64, bits: u32) -> Result<bool, EmuExit> {
        if shift < 0 || shift >= i64::from(bits) {
            return self.report(
                pc,
                0,
                UbKind::ShiftOutOfBounds,
                format!("shift exponent {shift} out of bounds for {bits}-bit width"),
            );
        }
        Ok(true)
    }

    /// Check signed/unsigned division `num / den` for division by zero and `INT_MIN / -1`.
    pub fn check_div(
        &mut self,
        pc: u64,
        num: i64,
        den: i64,
        bits: u32,
        signed: bool,
    ) -> Result<bool, EmuExit> {
        if trunc_signed(den, bits) == 0 {
            return self.report(pc, 0, UbKind::DivByZero, "integer division by zero".into());
        }
        if signed {
            let (lo, _) = signed_bounds(bits);
            if i128::from(trunc_signed(num, bits)) == lo && trunc_signed(den, bits) == -1 {
                return self.report(
                    pc,
                    0,
                    UbKind::SignedDivOverflow,
                    format!("signed {bits}-bit INT_MIN / -1 overflow"),
                );
            }
        }
        Ok(true)
    }

    /// Check pointer dereference `addr` for null (`0`) and required alignment `align`.
    pub fn check_pointer(&mut self, pc: u64, addr: u64, align: u64) -> Result<bool, EmuExit> {
        if addr == 0 {
            return self.report(
                pc,
                addr,
                UbKind::NullDeref,
                "null pointer dereference".into(),
            );
        }
        if align > 1 && align.is_power_of_two() && (addr & (align - 1)) != 0 {
            return self.report(
                pc,
                addr,
                UbKind::MisalignedAccess,
                format!("misaligned pointer {addr:#x} (required align {align})"),
            );
        }
        Ok(true)
    }

    /// Check a faulting memory access address for null-page dereference (`addr < PAGE_SIZE`)
    /// and required alignment `align`.
    pub fn check_fault_pointer(&mut self, pc: u64, addr: u64, align: u64) -> Result<bool, EmuExit> {
        if addr < crate::mem::PAGE_SIZE as u64 {
            return self.report(
                pc,
                addr,
                UbKind::NullDeref,
                format!("null-page pointer dereference at {addr:#x}"),
            );
        }
        self.check_pointer(pc, addr, align)
    }

    fn report(
        &mut self,
        pc: u64,
        addr: u64,
        kind: UbKind,
        detail: String,
    ) -> Result<bool, EmuExit> {
        if !self.enabled {
            return Ok(true);
        }
        let finding = UserSanitizerFinding {
            kind: UserSanitizerKind::UndefinedBehavior,
            tid: 0,
            pc,
            addr,
            aux: kind as u32,
            detail: detail.clone(),
        };
        if self.findings.len() < self.max_findings {
            self.findings.push(finding);
        }
        if self.trap_on_error {
            let trap = EmuExit::HostTrap(format!("UBSan at {pc:#x}: {detail}"));
            let _stored = self.pending_trap.get_or_insert_with(|| trap.clone());
            return Err(trap);
        }
        Ok(false)
    }
}

#[inline]
const fn signed_bounds(bits: u32) -> (i128, i128) {
    let b = if bits == 0 {
        1
    } else if bits > 64 {
        64
    } else {
        bits
    };
    let hi = (1i128 << (b - 1)) - 1;
    let lo = -(1i128 << (b - 1));
    (lo, hi)
}

#[inline]
const fn trunc_signed(v: i64, bits: u32) -> i64 {
    if bits == 0 || bits >= 64 {
        v
    } else {
        let sh = 64 - bits;
        (v << sh) >> sh
    }
}

/// One leaked allocation reported by [`LsanScanner`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LeakedBlock {
    /// Guest base address of the leaked allocation.
    pub ptr: u64,
    /// Requested payload size in bytes.
    pub size: u64,
}

/// Deterministic report produced by [`LsanScanner::scan`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LsanReport {
    /// Total live allocations inspected.
    pub total_live: usize,
    /// Total live allocations reachable from roots (directly or transitively).
    pub reachable: usize,
    /// Leaked allocations sorted by ascending guest base pointer.
    pub leaks: Vec<LeakedBlock>,
    /// Total leaked payload bytes.
    pub leaked_bytes: u64,
}

/// Conservative mark-and-sweep leak detector (`LSan`) operating on [`DropInAllocator`].
pub struct LsanScanner;

impl LsanScanner {
    /// Maximum bytes scanned per root memory range (`16 MiB`) to keep scans bounded.
    pub const MAX_ROOT_SCAN_BYTES: u64 = 16 * 1024 * 1024;

    /// Scan `allocator`'s live blocks starting from register values `reg_roots` and guest memory
    /// root ranges `mem_roots` `(space, start, len)`. Pointers are read at `ptr_bytes` (`4` or `8`)
    /// alignment using `endian`; both base and interior pointers mark a chunk reachable.
    #[must_use]
    pub fn scan(
        allocator: &DropInAllocator,
        mmu: &SoftMmu,
        reg_roots: &[u64],
        mem_roots: &[(AddressSpaceId, u64, u64)],
        ptr_bytes: usize,
        endian: Endianness,
    ) -> LsanReport {
        let live: BTreeMap<u64, u64> = allocator.live_allocations().into_iter().collect();
        let total_live = live.len();
        if total_live == 0 {
            return LsanReport::default();
        }
        let step = if ptr_bytes <= 4 { 4usize } else { 8usize };
        let mut marked: FastSet<u64> = new_fast_set();
        let mut worklist: Vec<(u64, u64)> = Vec::new();
        let mark_ptr = |cand: u64, marked: &mut FastSet<u64>, wl: &mut Vec<(u64, u64)>| {
            if let Some((&base, &sz)) = live.range(..=cand).next_back()
                && cand < base.saturating_add(sz.max(1))
                && marked.insert(base)
            {
                wl.push((base, sz));
            }
        };

        for &val in reg_roots {
            mark_ptr(val, &mut marked, &mut worklist);
        }
        for &(space, start, len) in mem_roots {
            scan_words(
                mmu,
                space,
                start,
                len.min(Self::MAX_ROOT_SCAN_BYTES),
                step,
                endian,
                |w| {
                    mark_ptr(w, &mut marked, &mut worklist);
                },
            );
        }
        let heap_space = allocator.space();
        while let Some((base, sz)) = worklist.pop() {
            scan_words(
                mmu,
                heap_space,
                base,
                sz.min(Self::MAX_ROOT_SCAN_BYTES),
                step,
                endian,
                |w| {
                    mark_ptr(w, &mut marked, &mut worklist);
                },
            );
        }

        let mut leaks = Vec::new();
        let mut leaked_bytes = 0u64;
        for (ptr, size) in live {
            if !marked.contains(&ptr) {
                leaks.push(LeakedBlock { ptr, size });
                leaked_bytes = leaked_bytes.saturating_add(size);
            }
        }
        LsanReport {
            total_live,
            reachable: marked.len(),
            leaks,
            leaked_bytes,
        }
    }
}

fn scan_words(
    mmu: &SoftMmu,
    space: AddressSpaceId,
    start: u64,
    len: u64,
    step: usize,
    endian: Endianness,
    mut on_word: impl FnMut(u64),
) {
    let mut buf = [0u8; PAGE_SIZE];
    let mut done = 0u64;
    while done + (step as u64) <= len {
        let cur = match start.checked_add(done) {
            Some(c) => c,
            None => break,
        };
        let page_rem = PAGE_SIZE - ((cur as usize) & (PAGE_SIZE - 1));
        let chunk = ((len - done) as usize).min(page_rem) & !(step - 1);
        let chunk = if chunk == 0 { step } else { chunk };
        let decode_word = |w: &[u8]| -> u64 {
            if step == 4 {
                let arr = [w[0], w[1], w[2], w[3]];
                u64::from(match endian {
                    Endianness::Little => u32::from_le_bytes(arr),
                    Endianness::Big => u32::from_be_bytes(arr),
                })
            } else {
                let arr = [w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]];
                match endian {
                    Endianness::Little => u64::from_le_bytes(arr),
                    Endianness::Big => u64::from_be_bytes(arr),
                }
            }
        };
        if mmu
            .read_bytes_ro(Address::new(space, cur), &mut buf[..chunk])
            .is_ok()
        {
            for w in buf[..chunk].chunks_exact(step) {
                on_word(decode_word(w));
            }
        } else {
            // Fall back per word so one unmapped/redzone byte does not drop valid neighbor words.
            for woff in (0..chunk).step_by(step) {
                if let Some(wa) = cur.checked_add(woff as u64)
                    && mmu
                        .read_bytes_ro(Address::new(space, wa), &mut buf[..step])
                        .is_ok()
                {
                    on_word(decode_word(&buf[..step]));
                }
            }
        }
        done += chunk as u64;
    }
}

/// Deterministic budget limiting C++ exception unwinding frames, throws, and landing-pad steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CxxEhBudget {
    /// Maximum nested active exception/unwind frame depth.
    pub max_depth: usize,
    /// Maximum cumulative `throw` entries.
    pub max_throws: u64,
    /// Maximum cumulative unwind/landing-pad dispatch steps.
    pub max_steps: u64,
    active_depth: usize,
    throws: u64,
    steps: u64,
    #[serde(default)]
    exceeded_throw_pc: Option<u64>,
    #[serde(default)]
    exceeded_depth_pc: Option<u64>,
    #[serde(default)]
    exceeded_step_pc: Option<u64>,
}

impl Default for CxxEhBudget {
    fn default() -> Self {
        Self::new(
            DEFAULT_MAX_CXX_EH_DEPTH,
            DEFAULT_MAX_CXX_EH_THROWS,
            DEFAULT_MAX_CXX_EH_STEPS,
        )
    }
}

impl CxxEhBudget {
    /// Create a new C++ EH budget with explicit caps.
    #[must_use]
    pub const fn new(max_depth: usize, max_throws: u64, max_steps: u64) -> Self {
        Self {
            max_depth,
            max_throws,
            max_steps,
            active_depth: 0,
            throws: 0,
            steps: 0,
            exceeded_throw_pc: None,
            exceeded_depth_pc: None,
            exceeded_step_pc: None,
        }
    }

    /// Return current nested unwind depth.
    #[must_use]
    pub const fn active_depth(&self) -> usize {
        self.active_depth
    }

    /// Return cumulative throws observed.
    #[must_use]
    pub const fn throws(&self) -> u64 {
        self.throws
    }

    /// Return cumulative unwind steps observed.
    #[must_use]
    pub const fn steps(&self) -> u64 {
        self.steps
    }

    /// Reset dynamic counters and recorded violations while preserving configured caps.
    pub fn reset(&mut self) {
        self.active_depth = 0;
        self.throws = 0;
        self.steps = 0;
        self.clear_findings();
    }

    /// Clear recorded budget-exceeded findings without resetting counters.
    pub fn clear_findings(&mut self) {
        self.exceeded_throw_pc = None;
        self.exceeded_depth_pc = None;
        self.exceeded_step_pc = None;
    }

    /// Record the first violating PC for a `CxxEhBudgetExceeded` finding (`aux` `1`/`2`/`3`).
    pub fn record_violation(&mut self, finding: &UserSanitizerFinding) {
        if finding.kind != UserSanitizerKind::CxxEhBudgetExceeded {
            return;
        }
        match finding.aux {
            1 => {
                self.exceeded_throw_pc.get_or_insert(finding.pc);
            }
            2 => {
                self.exceeded_depth_pc.get_or_insert(finding.pc);
            }
            3 => {
                self.exceeded_step_pc.get_or_insert(finding.pc);
            }
            _ => {}
        }
    }

    /// Return deterministically ordered findings for each budget limit exceeded since the last
    /// [`Self::reset`] or [`Self::clear_findings`].
    #[must_use]
    pub fn findings(&self) -> Vec<UserSanitizerFinding> {
        let mut out = Vec::new();
        if let Some(pc) = self.exceeded_throw_pc {
            out.push(UserSanitizerFinding {
                kind: UserSanitizerKind::CxxEhBudgetExceeded,
                tid: 0,
                pc,
                addr: 0,
                aux: 1,
                detail: format!("C++ EH throw budget exceeded ({})", self.max_throws),
            });
        }
        if let Some(pc) = self.exceeded_depth_pc {
            out.push(UserSanitizerFinding {
                kind: UserSanitizerKind::CxxEhBudgetExceeded,
                tid: 0,
                pc,
                addr: 0,
                aux: 2,
                detail: format!("C++ EH unwind depth exceeded ({})", self.max_depth),
            });
        }
        if let Some(pc) = self.exceeded_step_pc {
            out.push(UserSanitizerFinding {
                kind: UserSanitizerKind::CxxEhBudgetExceeded,
                tid: 0,
                pc,
                addr: 0,
                aux: 3,
                detail: format!("C++ EH unwind step budget exceeded ({})", self.max_steps),
            });
        }
        out
    }

    /// Record entry into `__cxa_throw`, returning `Err` if `max_throws` or `max_depth` is exceeded.
    pub fn enter_throw(&mut self, pc: u64) -> Result<(), UserSanitizerFinding> {
        if self.throws >= self.max_throws {
            self.exceeded_throw_pc.get_or_insert(pc);
            return Err(UserSanitizerFinding {
                kind: UserSanitizerKind::CxxEhBudgetExceeded,
                tid: 0,
                pc,
                addr: 0,
                aux: 1,
                detail: format!("C++ EH throw budget exceeded ({})", self.max_throws),
            });
        }
        if self.active_depth >= self.max_depth {
            self.exceeded_depth_pc.get_or_insert(pc);
            return Err(UserSanitizerFinding {
                kind: UserSanitizerKind::CxxEhBudgetExceeded,
                tid: 0,
                pc,
                addr: 0,
                aux: 2,
                detail: format!("C++ EH unwind depth exceeded ({})", self.max_depth),
            });
        }
        self.throws += 1;
        self.active_depth += 1;
        Ok(())
    }

    /// Record one unwind frame / landing-pad step, returning `Err` if `max_steps` is exceeded.
    pub fn step_unwind(&mut self, pc: u64) -> Result<(), UserSanitizerFinding> {
        if self.steps >= self.max_steps {
            self.exceeded_step_pc.get_or_insert(pc);
            return Err(UserSanitizerFinding {
                kind: UserSanitizerKind::CxxEhBudgetExceeded,
                tid: 0,
                pc,
                addr: 0,
                aux: 3,
                detail: format!("C++ EH unwind step budget exceeded ({})", self.max_steps),
            });
        }
        self.steps += 1;
        Ok(())
    }

    /// Record completion of a `catch` handler (`__cxa_end_catch`), decrementing active depth.
    pub fn enter_catch(&mut self) {
        self.active_depth = self.active_depth.saturating_sub(1);
    }
}

/// Bundled optional user-mode sanitizers attachable to [`crate::Emulator`].
#[derive(Clone, Debug, Default)]
pub struct UserSanitizerSuite {
    /// Optional 4-byte-granule data-race detector.
    pub tsan: Option<Tsan4B>,
    /// Optional undefined-behavior checker.
    pub ubsan: Option<UbsanChecker>,
    /// Optional C++ exception-handling unwind budget.
    pub cxx_eh: Option<CxxEhBudget>,
    /// Currently active guest thread ID for `CodeInjector` hooks.
    pub active_tid: u32,
}

impl UserSanitizerSuite {
    /// Return a deterministically sorted deduplicated snapshot of all `TSan4B`, `UBSan`, and
    /// `CxxEhBudget` findings.
    #[must_use]
    pub fn all_findings(&self) -> Vec<UserSanitizerFinding> {
        let mut set: BTreeSet<UserSanitizerFinding> = BTreeSet::new();
        if let Some(t) = &self.tsan {
            set.extend(t.findings().iter().cloned());
        }
        if let Some(u) = &self.ubsan {
            set.extend(u.findings().iter().cloned());
        }
        if let Some(eh) = &self.cxx_eh {
            set.extend(eh.findings());
        }
        set.into_iter().collect()
    }

    /// Forward all current `TSan4B` and `UBSan` findings into `ring`.
    pub fn flush_into_ring(&self, ring: &ViolationRing) -> usize {
        let mut pushed = 0usize;
        for f in self.all_findings() {
            if ring.try_push(f.to_record()) {
                pushed += 1;
            }
        }
        pushed
    }

    fn record_ubsan_res(u: &mut UbsanChecker, res: Result<bool, EmuExit>) {
        if let Err(trap) = res {
            let _stored = u.pending_trap.get_or_insert(trap);
        }
    }

    fn record_mem(&mut self, addr: Address, size: u32, is_write: bool, is_atomic: bool) {
        if let Some(u) = &mut self.ubsan {
            let align = if u.check_alignment && size.is_power_of_two() {
                u64::from(size)
            } else {
                1
            };
            let res = u.check_pointer(u.current_pc, addr.offset, align);
            Self::record_ubsan_res(u, res);
        }
        if let Some(t) = &mut self.tsan {
            let pc = t.current_pc;
            let _race =
                t.record_access(self.active_tid.max(1), pc, addr, size, is_write, is_atomic);
        }
    }
}

impl CodeInjector for UserSanitizerSuite {
    fn is_active(&self) -> bool {
        self.tsan.as_ref().is_some_and(Tsan4B::is_enabled)
            || self.ubsan.as_ref().is_some_and(UbsanChecker::is_enabled)
            || self.cxx_eh.is_some()
    }

    fn on_insn_start(&mut self, addr: Address, _decoded: &DecodedInst, _cpu: &CpuState) {
        if let Some(u) = &mut self.ubsan {
            u.current_pc = addr.offset;
        }
        if let Some(t) = &mut self.tsan {
            t.current_pc = addr.offset;
        }
    }

    fn on_arith(&mut self, addr: Address, op: PcodeOp, lhs: u64, rhs: u64, width: u32) {
        let Some(u) = &mut self.ubsan else {
            return;
        };
        if !matches!(width, 1 | 2 | 4 | 8) {
            return;
        }
        let bits = width * 8;
        u.current_pc = addr.offset;
        // Two's-complement `IntAdd`/`IntSub`/`IntMult` are intentionally omitted here because
        // P-Code does not distinguish wrapping unsigned arithmetic from signed C arithmetic.
        let res = match op {
            PcodeOp::IntDiv | PcodeOp::IntRem => {
                u.check_div(addr.offset, lhs as i64, rhs as i64, bits, false)
            }
            PcodeOp::IntSDiv | PcodeOp::IntSRem => {
                u.check_div(addr.offset, lhs as i64, rhs as i64, bits, true)
            }
            PcodeOp::IntLeft | PcodeOp::IntRight | PcodeOp::IntSRight => {
                let sh = i64::try_from(rhs).unwrap_or(i64::MAX);
                u.check_shift(addr.offset, sh, bits)
            }
            _ => Ok(true),
        };
        Self::record_ubsan_res(u, res);
    }

    fn on_mem_read(&mut self, addr: Address, size: u32) {
        self.record_mem(addr, size, false, false);
    }

    fn on_mem_read_atomic(&mut self, addr: Address, size: u32, is_atomic: bool) {
        self.record_mem(addr, size, false, is_atomic);
    }

    fn on_mem_write(&mut self, addr: Address, size: u32) {
        self.record_mem(addr, size, true, false);
    }

    fn on_mem_write_atomic(&mut self, addr: Address, size: u32, is_atomic: bool) {
        self.record_mem(addr, size, true, is_atomic);
    }

    fn on_mem_fault(&mut self, pc: Address, addr: Address, size: u32, _is_write: bool) {
        if let Some(u) = &mut self.ubsan {
            u.current_pc = pc.offset;
            let align = if u.check_alignment && size.is_power_of_two() {
                u64::from(size)
            } else {
                1
            };
            let res = u.check_fault_pointer(pc.offset, addr.offset, align);
            Self::record_ubsan_res(u, res);
        }
    }

    fn take_pending_trap(&mut self) -> Option<EmuExit> {
        self.ubsan
            .as_mut()
            .and_then(UbsanChecker::take_pending_trap)
    }

    fn on_pcode_op(&mut self, addr: Address, inst: &PcodeInst, _effective_addr: Option<Address>) {
        if let Some(u) = &mut self.ubsan {
            u.current_pc = addr.offset;
        }
        if let Some(t) = &mut self.tsan {
            t.current_pc = addr.offset;
        }
        if matches!(inst.op, PcodeOp::Call | PcodeOp::CallInd)
            && let Some(eh) = &mut self.cxx_eh
            && eh.active_depth() > 0
            && let Err(finding) = eh.step_unwind(addr.offset)
        {
            eh.record_violation(&finding);
        }
    }
}
