//! Inline dynamic sanitizers (MSan-lite, ASan-lite, shadow call stack) and instrumentation hook.

use std::collections::{BTreeMap, VecDeque};

use gndli_core::{Address, AddressSpaceId};
use gndli_sleigh::{DecodedInst, PcodeInst, PcodeOp};
use serde::{Deserialize, Serialize};

use crate::error::{EmuExit, SanitizerKind};
use crate::mem::{PagePerm, SoftMmu};
use crate::sanitizer_filter::{FilterSpan, SanitizerFastFilter};
use crate::state::CpuState;

/// Default shadow call stack maximum depth.
pub const DEFAULT_SHADOW_STACK_DEPTH: usize = 4_096;

/// Default ASan-lite redzone padding on each side of an allocation (bytes).
pub const DEFAULT_ASAN_REDZONE: u64 = 16;

/// Default ASan-lite bounded FIFO quarantine depth (number of freed chunks retained).
pub const DEFAULT_ASAN_QUARANTINE_LIMIT: usize = 256;

/// Configuration enabling optional inline sanitizers on [`crate::Emulator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SanitizerConfig {
    /// Enable MSan-lite uninitialized-byte checking (`SoftMmu::check_uninit`).
    pub msan_uninit: bool,
    /// Enable ASan-lite heap redzone/quarantine fault upgrade and allocator tracking.
    pub asan_heap: bool,
    /// Enable shadow call stack return-address verification on `Call`/`CallInd`/`Return`.
    pub shadow_call_stack: bool,
    /// Maximum number of frames tracked by [`ShadowCallStack`].
    pub shadow_stack_max_depth: usize,
    /// Leading and trailing redzone size in bytes for [`AsanLite`].
    pub asan_redzone: u64,
    /// Maximum number of freed chunks held in quarantine before reuse/eviction.
    pub asan_quarantine_limit: usize,
}

impl Default for SanitizerConfig {
    fn default() -> Self {
        Self {
            msan_uninit: false,
            asan_heap: false,
            shadow_call_stack: false,
            shadow_stack_max_depth: DEFAULT_SHADOW_STACK_DEPTH,
            asan_redzone: DEFAULT_ASAN_REDZONE,
            asan_quarantine_limit: DEFAULT_ASAN_QUARANTINE_LIMIT,
        }
    }
}

/// Shadow call stack tracking expected return addresses for `Call`/`CallInd`/`Return`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShadowCallStack {
    frames: Vec<Address>,
    max_depth: usize,
}

impl ShadowCallStack {
    /// Create an empty shadow call stack with the given frame cap.
    #[must_use]
    pub fn new(max_depth: usize) -> Self {
        Self {
            frames: Vec::new(),
            max_depth,
        }
    }

    /// Return the current number of active frames.
    #[must_use]
    pub fn depth(&self) -> usize {
        self.frames.len()
    }

    /// Return the configured maximum shadow call stack depth.
    #[must_use]
    pub const fn max_depth(&self) -> usize {
        self.max_depth
    }

    /// Update the maximum frame depth, truncating any frames above `max_depth`.
    pub fn set_max_depth(&mut self, max_depth: usize) {
        self.max_depth = max_depth;
        if self.frames.len() > max_depth {
            self.frames.truncate(max_depth);
        }
    }

    /// Return `true` when no return addresses are queued.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Borrow the active frames (bottom to top).
    #[must_use]
    pub fn frames(&self) -> &[Address] {
        &self.frames
    }

    /// Push an expected return address, trapping with [`SanitizerKind::ShadowStackOverflow`]
    /// if the configured depth cap would be exceeded.
    pub fn push(&mut self, call_site: Address, ret_addr: Address) -> Result<(), EmuExit> {
        if self.frames.len() >= self.max_depth {
            return Err(EmuExit::SanitizerTrap {
                kind: SanitizerKind::ShadowStackOverflow,
                addr: call_site,
                detail: format!("shadow call stack exceeded max depth {}", self.max_depth),
            });
        }
        self.frames.push(ret_addr);
        Ok(())
    }

    /// Pop and compare the expected return address against `actual_target`.
    pub fn pop_and_check(
        &mut self,
        ret_site: Address,
        actual_target: Address,
    ) -> Result<(), EmuExit> {
        let Some(expected) = self.frames.pop() else {
            return Err(EmuExit::SanitizerTrap {
                kind: SanitizerKind::ShadowStackUnderflow,
                addr: ret_site,
                detail: format!("return to {actual_target} with empty shadow call stack"),
            });
        };
        if expected != actual_target {
            // Restore popped entry before rolling back so inspector sees expected top.
            self.frames.push(expected);
            return Err(EmuExit::SanitizerTrap {
                kind: SanitizerKind::ShadowStackMismatch,
                addr: ret_site,
                detail: format!("return target {actual_target} != expected {expected}"),
            });
        }
        Ok(())
    }

    /// Truncate frames back to `depth` (used on instruction fault rollback).
    pub fn truncate(&mut self, depth: usize) {
        self.frames.truncate(depth);
    }

    /// Clear all stored frames.
    pub fn clear(&mut self) {
        self.frames.clear();
    }
}

/// Thin helper controlling MSan-lite `PagePerm::INIT` tracking on a [`SoftMmu`].
pub struct MsanLite;

impl MsanLite {
    /// Enable or disable MSan-lite uninitialized read detection.
    pub fn set_enabled(mmu: &mut SoftMmu, enabled: bool) {
        mmu.set_check_uninit(enabled);
    }

    /// Mark `[addr, addr + len)` as initialized (`PagePerm::INIT` set).
    pub fn mark_initialized(mmu: &mut SoftMmu, addr: Address, len: u64) -> Result<(), EmuExit> {
        mmu.set_init_range(addr, len, true)
            .map_err(|f| f.into_emu_exit())
    }

    /// Mark `[addr, addr + len)` as uninitialized (`PagePerm::INIT` cleared).
    pub fn mark_uninitialized(mmu: &mut SoftMmu, addr: Address, len: u64) -> Result<(), EmuExit> {
        mmu.set_init_range(addr, len, false)
            .map_err(|f| f.into_emu_exit())
    }
}

/// Metadata for a single live or quarantined ASan-lite heap allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct HeapChunk {
    space: AddressSpaceId,
    /// Start of the leading redzone.
    raw_start: u64,
    /// User-visible payload pointer.
    user_ptr: u64,
    /// User-requested payload size in bytes.
    user_size: u64,
    /// Exclusive end of the trailing redzone.
    raw_end: u64,
}

fn default_disabled_filter() -> SanitizerFastFilter {
    SanitizerFastFilter::with_enabled(false)
}

/// Redzone + bounded-quarantine heap allocator tracker backed by [`SoftMmu`] byte permissions.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AsanLite {
    space: AddressSpaceId,
    cursor: u64,
    limit: u64,
    redzone: u64,
    quarantine_limit: usize,
    live: BTreeMap<u64, HeapChunk>,
    quarantine: VecDeque<HeapChunk>,
    quarantined_by_ptr: BTreeMap<u64, HeapChunk>,
    #[serde(skip, default = "default_disabled_filter")]
    fast_filter: SanitizerFastFilter,
}

impl AsanLite {
    /// Create a new ASan-lite heap region covering `[base, base + size)` in `space`.
    #[must_use]
    pub fn new(
        space: AddressSpaceId,
        base: u64,
        size: u64,
        redzone: u64,
        quarantine_limit: usize,
    ) -> Self {
        Self {
            space,
            cursor: base,
            limit: base.saturating_add(size),
            redzone: redzone.max(8),
            quarantine_limit: quarantine_limit.max(1),
            live: BTreeMap::new(),
            quarantine: VecDeque::new(),
            quarantined_by_ptr: BTreeMap::new(),
            fast_filter: SanitizerFastFilter::new(),
        }
    }

    /// Borrow the underlying 128 KiB seqlock Bloom [`SanitizerFastFilter`].
    #[must_use]
    pub const fn fast_filter(&self) -> &SanitizerFastFilter {
        &self.fast_filter
    }

    /// Return `false` when `[addr, addr + len)` is provably disjoint from every tracked
    /// redzone and quarantined allocation.
    #[inline]
    #[must_use]
    pub fn may_need_check(&self, addr: Address, len: u64) -> bool {
        addr.space == self.space && self.fast_filter.may_need_check(addr.offset, len)
    }

    /// Rebuild the [`SanitizerFastFilter`] from all currently live redzones and quarantined
    /// allocations (and re-enable filtering, e.g. after deserialization).
    pub fn rebuild_fast_filter(&self) {
        let mut spans = Vec::with_capacity(self.live.len() * 2 + self.quarantine.len());
        for chunk in self.live.values() {
            let lead = chunk.user_ptr.saturating_sub(chunk.raw_start);
            if lead > 0 {
                spans.push(FilterSpan::new(chunk.raw_start, lead));
            }
            let user_end = chunk.user_ptr.saturating_add(chunk.user_size);
            let trail = chunk.raw_end.saturating_sub(user_end);
            if trail > 0 {
                spans.push(FilterSpan::new(user_end, trail));
            }
        }
        for chunk in &self.quarantine {
            spans.push(FilterSpan::new(chunk.user_ptr, chunk.user_size));
        }
        self.fast_filter.rebuild_from(spans);
    }

    /// Return the number of currently live allocations.
    #[must_use]
    pub fn live_count(&self) -> usize {
        self.live.len()
    }

    /// Return the number of currently quarantined (freed) allocations.
    #[must_use]
    pub fn quarantine_count(&self) -> usize {
        self.quarantine.len()
    }

    /// Allocate `size` bytes (minimum alignment `align`, clamped to power-of-two `>= 8`),
    /// poisoning leading and trailing redzones (clearing `MAP | READ | WRITE`).
    pub fn alloc(&mut self, mmu: &mut SoftMmu, size: u64, align: u64) -> Result<u64, EmuExit> {
        let align = if align.is_power_of_two() && align >= 8 {
            align
        } else {
            16
        };
        let eff_size = size.max(1);
        let raw_start = self.cursor;
        let user_ptr = raw_start
            .checked_add(self.redzone)
            .and_then(|v| align_up(v, align))
            .ok_or_else(|| EmuExit::HostTrap("ASan-lite heap address overflow".to_string()))?;
        let user_end = user_ptr
            .checked_add(eff_size)
            .ok_or_else(|| EmuExit::HostTrap("ASan-lite allocation size overflow".to_string()))?;
        let raw_end = user_end
            .checked_add(self.redzone)
            .and_then(|v| align_up(v, 16))
            .ok_or_else(|| EmuExit::HostTrap("ASan-lite trailing redzone overflow".to_string()))?;
        if raw_end > self.limit {
            return Err(EmuExit::HostTrap("ASan-lite heap exhausted".to_string()));
        }

        // Map RW user payload and leave leading/trailing redzones unmapped.
        mmu.map_range(
            Address::new(self.space, user_ptr),
            eff_size,
            PagePerm::RW | PagePerm::INIT,
        )
        .map_err(|f| f.into_emu_exit())?;
        // Poison leading and trailing redzones by unmapping their exact bytes.
        let lead_len = user_ptr - raw_start;
        if lead_len > 0 {
            mmu.unmap_range(Address::new(self.space, raw_start), lead_len)
                .map_err(|f| f.into_emu_exit())?;
        }
        let trail_len = raw_end - user_end;
        if trail_len > 0 {
            mmu.unmap_range(Address::new(self.space, user_end), trail_len)
                .map_err(|f| f.into_emu_exit())?;
        }

        self.fast_filter.insert_span(raw_start, lead_len);
        self.fast_filter.insert_span(user_end, trail_len);
        let chunk = HeapChunk {
            space: self.space,
            raw_start,
            user_ptr,
            user_size: eff_size,
            raw_end,
        };
        self.live.insert(user_ptr, chunk);
        self.cursor = raw_end;
        Ok(user_ptr)
    }

    /// Free `ptr`, poisoning its payload bytes and moving it into bounded quarantine.
    ///
    /// Traps on double-free or invalid-free.
    pub fn free(&mut self, mmu: &mut SoftMmu, ptr: u64, pc: Address) -> Result<(), EmuExit> {
        if ptr == 0 {
            return Ok(());
        }
        let Some(chunk) = self.live.remove(&ptr) else {
            if self.quarantined_by_ptr.contains_key(&ptr) {
                return Err(EmuExit::SanitizerTrap {
                    kind: SanitizerKind::AsanDoubleFree,
                    addr: Address::new(self.space, ptr),
                    detail: format!("double free of {ptr:#x} at {pc}"),
                });
            }
            return Err(EmuExit::SanitizerTrap {
                kind: SanitizerKind::AsanInvalidFree,
                addr: Address::new(self.space, ptr),
                detail: format!("free of untracked pointer {ptr:#x} at {pc}"),
            });
        };
        mmu.unmap_range(Address::new(chunk.space, chunk.user_ptr), chunk.user_size)
            .map_err(|f| f.into_emu_exit())?;
        self.quarantined_by_ptr.insert(chunk.user_ptr, chunk);
        self.quarantine.push_back(chunk);
        self.fast_filter
            .insert_span(chunk.user_ptr, chunk.user_size);
        let mut evicted_any = false;
        while self.quarantine.len() > self.quarantine_limit {
            if let Some(evicted) = self.quarantine.pop_front() {
                self.quarantined_by_ptr.remove(&evicted.user_ptr);
                evicted_any = true;
            }
        }
        if evicted_any {
            self.rebuild_fast_filter();
        }
        Ok(())
    }

    /// Classify a memory fault at `addr` as an ASan-lite OOB or UAF trap if it falls inside
    /// a tracked redzone or quarantined chunk.
    #[must_use]
    pub fn classify_fault(&self, addr: Address) -> Option<(SanitizerKind, String)> {
        if addr.space != self.space {
            return None;
        }
        if !self.fast_filter.may_need_check(addr.offset, 1) {
            return None;
        }
        let off = addr.offset;
        // Check quarantined chunks first for UAF.
        if let Some((_, chunk)) = self.quarantined_by_ptr.range(..=off).next_back()
            && off >= chunk.user_ptr
            && off < chunk.user_ptr + chunk.user_size
        {
            return Some((
                SanitizerKind::AsanUseAfterFree,
                format!(
                    "use-after-free at {off:#x} (offset {} inside freed {}-byte block at {:#x})",
                    off - chunk.user_ptr,
                    chunk.user_size,
                    chunk.user_ptr
                ),
            ));
        }
        // Check neighboring live chunks for leading/trailing redzone OOB.
        if let Some((_, chunk)) = self.live.range(..=off).next_back()
            && off >= chunk.raw_start
            && off < chunk.raw_end
        {
            let user_end = chunk.user_ptr + chunk.user_size;
            if off >= user_end {
                return Some((
                    SanitizerKind::AsanOutOfBounds,
                    format!(
                        "heap-buffer-overflow at {off:#x} ({} byte(s) right of {}-byte block at {:#x})",
                        off - user_end,
                        chunk.user_size,
                        chunk.user_ptr
                    ),
                ));
            }
        }
        if let Some((_, chunk)) = self.live.range(off..).next()
            && off >= chunk.raw_start
            && off < chunk.user_ptr
        {
            return Some((
                SanitizerKind::AsanOutOfBounds,
                format!(
                    "heap-buffer-underflow at {off:#x} ({} byte(s) left of {}-byte block at {:#x})",
                    chunk.user_ptr - off,
                    chunk.user_size,
                    chunk.user_ptr
                ),
            ));
        }
        None
    }
}

/// Thin helper controlling MTE-lite 4-bit granule tag checking on a [`SoftMmu`].
pub struct MteLite;

impl MteLite {
    /// Enable or disable MTE-lite pointer tag checking (`(addr >> 56) & 0x0f`).
    pub fn set_enabled(mmu: &mut SoftMmu, enabled: bool) {
        mmu.set_mte_enabled(enabled);
    }

    /// Assign 4-bit allocation `tag` (`0..=15`) to all 16-byte granules covering `[addr, addr + len)`.
    pub fn set_granule_tag(mmu: &mut SoftMmu, addr: Address, len: u64, tag: u8) {
        mmu.set_granule_tag(addr, len, tag);
    }

    /// Return the 4-bit allocation tag stored for the 16-byte granule holding `addr`.
    #[must_use]
    pub fn get_granule_tag(mmu: &SoftMmu, addr: Address) -> u8 {
        mmu.get_granule_tag(addr)
    }

    /// Return `addr` with `tag & 0x0f` embedded into AArch64 TBI bits `[59:56]`.
    #[must_use]
    pub const fn tag_pointer(addr: u64, tag: u8) -> u64 {
        crate::mem::mte_tag_ptr(addr, tag)
    }

    /// Strip the top-byte pointer tag from `addr`, sign-extending bit 55.
    #[must_use]
    pub const fn strip_tag(addr: u64) -> u64 {
        crate::mem::mte_strip_tag(addr)
    }

    /// Extract the 4-bit logical pointer tag `(addr >> 56) & 0x0f`.
    #[must_use]
    pub const fn ptr_tag(addr: u64) -> u8 {
        crate::mem::mte_ptr_tag(addr)
    }
}

/// Optional instrumentation callback for coverage bitmaps, CmpLog, or dynamic taint tracking.
pub trait CodeInjector: Send + Sync {
    /// Returns `true` when this injector currently wants callbacks (default `true`).
    ///
    /// Dormant wrapper injectors (such as an idle MMIO capture bridge with no inner injector) may
    /// return `false` so Tier-0 keeps bulk `REP` and zero-callback fast paths active.
    fn is_active(&self) -> bool {
        true
    }

    /// Invoked immediately before executing a decoded guest instruction.
    fn on_insn_start(&mut self, _addr: Address, _decoded: &DecodedInst, _cpu: &CpuState) {}

    /// Invoked when a guest instruction transfers control to a new target address.
    fn on_edge(&mut self, _from: Address, _to: Address, _is_indirect: bool) {}

    /// Invoked on integer comparison / equality ops (for CmpLog / fuzzing feedback).
    fn on_cmp(&mut self, _addr: Address, _op: PcodeOp, _lhs: u64, _rhs: u64, _width: u32) {}

    /// Invoked immediately before integer division, remainder, shift, or wrapping scalar
    /// `IntAdd`/`IntSub`/`IntMult` (when both inputs live in non-RAM spaces) P-Code operations
    /// with resolved operand values (`width` in bytes, `1..=8`) so runtime sanitizers (such as
    /// UBSan) can observe divide-by-zero, `INT_MIN / -1`, out-of-bounds shift exponents, and
    /// opt-in signed-overflow candidates.
    fn on_arith(&mut self, _addr: Address, _op: PcodeOp, _lhs: u64, _rhs: u64, _width: u32) {}

    /// Invoked after a successful guest memory load.
    fn on_mem_read(&mut self, _addr: Address, _size: u32) {}

    /// Invoked after a successful guest memory load, indicating whether the access is atomic.
    fn on_mem_read_atomic(&mut self, addr: Address, size: u32, _is_atomic: bool) {
        self.on_mem_read(addr, size);
    }

    /// Invoked after a successful guest memory store.
    fn on_mem_write(&mut self, _addr: Address, _size: u32) {}

    /// Invoked after a successful guest memory store, indicating whether the access is atomic.
    fn on_mem_write_atomic(&mut self, addr: Address, size: u32, _is_atomic: bool) {
        self.on_mem_write(addr, size);
    }

    /// Invoked when a guest memory read or write faults (before fault upgrade) so runtime
    /// sanitizers such as UBSan can observe null-page dereferences.
    fn on_mem_fault(&mut self, _pc: Address, _addr: Address, _size: u32, _is_write: bool) {}

    /// Drain a pending synchronous trap recorded during an instrumentation callback (for example
    /// UBSan with `trap_on_error` enabled).
    fn take_pending_trap(&mut self) -> Option<EmuExit> {
        None
    }

    /// Invoked for each executed P-Code operation (with resolved `effective_addr` for `Load`/`Store`).
    fn on_pcode_op(&mut self, _addr: Address, _inst: &PcodeInst, _effective_addr: Option<Address>) {
    }
}

#[inline]
fn align_up(val: u64, align: u64) -> Option<u64> {
    let rem = val % align;
    if rem == 0 {
        Some(val)
    } else {
        val.checked_add(align - rem)
    }
}
