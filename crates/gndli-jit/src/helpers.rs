//! `catch_unwind`-wrapped `extern "C"` helper callbacks and inline split-TLB management bridging
//! JIT-compiled native blocks to `gndli_emu::SoftMmu`.
//!
//! Every function in [`JIT_HELPERS`] catches Rust panics at the FFI boundary and records
//! [`JitExitReason::Panic`] in `JitContext::exit_reason` so unwinding can never cross JIT frames.

#![cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use gndli_core::{Address, AddressSpaceId};
use gndli_emu::{EmuExit, MemAccessFault, ShadowState, SoftMmu};

use crate::abi::{
    GUEST_PAGE_TAG_MASK, JitContext, JitExitReason, JitHelpers, NativeTlbEntry, STORE_STATUS_ABORT,
    STORE_STATUS_OK, STORE_STATUS_SMC,
};

pub(crate) use crate::helpers_direct::{
    JitMmioHook, SharedDirectState, SharedTlbToken, collect_shared_slots,
};
pub(crate) use crate::helpers_tlb::{
    NativeShadowTlb, NativeTlb, ShadowPins, invalidate_shadow_pfn, update_shadow_slot,
};

/// Per-invocation host bridge referenced via `JitContext::emu_ptr`.
///
/// Strictly disjoint from `regs_ptr` and `unique_ptr` (obtained via
/// `Emulator::split_for_jit_mut`).
pub(crate) struct JitHostState<'a, 'm, 'r> {
    pub(crate) mmu: &'a mut SoftMmu,
    pub(crate) shadow: Option<&'a mut ShadowState>,
    pub(crate) shadow_tlb: *mut NativeTlbEntry,
    pub(crate) shadow_pins: Option<&'a mut ShadowPins>,
    pub(crate) shadow_exclusive: bool,
    pub(crate) default_space: AddressSpaceId,
    /// Lookup table mapping `AddressSpaceId.0` -> `wordsize` (defaults to `1`).
    pub(crate) space_wordsizes: &'a [(AddressSpaceId, u32)],
    pub(crate) tlb_read: *mut NativeTlbEntry,
    pub(crate) tlb_write: *mut NativeTlbEntry,
    pub(crate) tlb_rw: *mut NativeTlbEntry,
    pub(crate) tlb_occ: *mut u64,
    pub(crate) tlb_len: usize,
    pub(crate) allow_tlb: bool,
    pub(crate) shared_direct: &'a mut SharedDirectState<'r>,
    pub(crate) mmio: Option<&'a mut (dyn JitMmioHook + 'm)>,
    pub(crate) pending_exit: Option<EmuExit>,
}

impl JitHostState<'_, '_, '_> {
    fn wordsize_of(&self, space: AddressSpaceId) -> u32 {
        match self
            .space_wordsizes
            .binary_search_by_key(&space, |&(s, _)| s)
        {
            Ok(idx) => self.space_wordsizes[idx].1.max(1),
            Err(_pos) => 1,
        }
    }

    #[inline]
    pub(crate) fn mark_tlb_occ(&mut self, idx: usize) {
        if !self.tlb_occ.is_null() {
            let w = idx >> 6;
            let bit = 1u64 << (idx & 63);
            // SAFETY: `self.tlb_occ` points to `self.tlb_len.div_ceil(64)` exclusively owned
            // `u64` words for this synchronous JIT call, and `idx < self.tlb_len`.
            unsafe {
                let slot = self.tlb_occ.add(w);
                ptr::write(slot, ptr::read(slot) | bit);
            }
        }
    }

    #[inline]
    pub(crate) fn install_read_entry(
        &mut self,
        page_base: u64,
        pfn: u64,
        host_base: usize,
        also_writable: bool,
    ) {
        let addend = host_base.wrapping_sub(page_base as usize);
        let idx = (pfn as usize) & (self.tlb_len - 1);
        let entry = NativeTlbEntry {
            tag: page_base,
            addend,
        };
        // SAFETY: `tlb_read`/`tlb_write`/`tlb_rw` point to `self.tlb_len` exclusively owned
        // slots for this synchronous JIT call. When `also_writable` is `true`, the caller
        // obtained `host_base` from `fast_page_write_rw` (mutable provenance + `Acquire` fence).
        unsafe {
            ptr::write(self.tlb_read.add(idx), entry);
            if also_writable {
                if !self.tlb_write.is_null() {
                    ptr::write(self.tlb_write.add(idx), entry);
                }
                if !self.tlb_rw.is_null() {
                    ptr::write(self.tlb_rw.add(idx), entry);
                }
            } else if !self.tlb_write.is_null() && !self.tlb_rw.is_null() {
                let w = ptr::read(self.tlb_write.add(idx));
                if w.tag == page_base && w.addend == addend {
                    ptr::write(self.tlb_rw.add(idx), entry);
                }
            }
        }
        self.mark_tlb_occ(idx);
    }

    #[inline]
    fn promote_read_to_rw(&mut self, pfn: u64, page_base: u64) -> Option<usize> {
        if self.tlb_write.is_null() && self.tlb_rw.is_null() {
            return None;
        }
        // Obtain mutable provenance + `Arc::make_mut` acquire fence; defensively guard against
        // any unexpected `tlb_epoch` bump (matching `fill_write_tlb`).
        let epoch_before = self.mmu.tlb_epoch();
        let (wpage, true) = self.mmu.fast_page_write_rw(self.default_space, pfn)? else {
            return None;
        };
        let host_base = wpage.data.as_mut_ptr().addr();
        if self.mmu.tlb_epoch() != epoch_before {
            self.invalidate_read_range(page_base, 1);
        }
        Some(host_base)
    }

    #[inline]
    fn try_fast_load_and_fill(
        &mut self,
        guest_addr: u64,
        page_off: usize,
        sz: usize,
    ) -> Option<u64> {
        let pfn = guest_addr >> 12;
        let Some((val, mut host_base, mut also_writable)) = self
            .mmu
            .fast_page_read_rw(self.default_space, pfn)
            .map(|hit| {
                let mut buf = [0u8; 8];
                buf[..sz].copy_from_slice(&hit.page.data[page_off..page_off + sz]);
                (
                    u64::from_le_bytes(buf),
                    hit.page.data.as_ptr().addr(),
                    hit.also_writable,
                )
            })
        else {
            return self.try_shared_load_and_fill(guest_addr, page_off, sz);
        };
        let page_base = guest_addr & GUEST_PAGE_TAG_MASK;
        if also_writable {
            if let Some(wbase) = self.promote_read_to_rw(pfn, page_base) {
                host_base = wbase;
            } else {
                also_writable = false;
            }
        }
        self.install_read_entry(page_base, pfn, host_base, also_writable);
        Some(val)
    }

    fn fill_read_tlb(&mut self, guest_addr: u64) {
        if !self.allow_tlb || self.tlb_read.is_null() || self.tlb_len == 0 {
            return;
        }
        let page_base = guest_addr & GUEST_PAGE_TAG_MASK;
        let pfn = guest_addr >> 12;
        if let Some((mut host_base, mut also_writable)) = self
            .mmu
            .fast_page_read_rw(self.default_space, pfn)
            .map(|hit| (hit.page.data.as_ptr().addr(), hit.also_writable))
        {
            if also_writable {
                if let Some(wbase) = self.promote_read_to_rw(pfn, page_base) {
                    host_base = wbase;
                } else {
                    also_writable = false;
                }
            }
            self.install_read_entry(page_base, pfn, host_base, also_writable);
        }
    }

    pub(crate) fn clear_occupied_pair(&mut self, a: *mut NativeTlbEntry, b: *mut NativeTlbEntry) {
        if !self.tlb_occ.is_null() {
            let words = self.tlb_len.div_ceil(64);
            // SAFETY: `self.tlb_occ` holds `words` valid `u64`s and `a`/`b` (when non-null) hold
            // `self.tlb_len` exclusively owned `NativeTlbEntry` slots; only bits `< self.tlb_len`
            // are ever set in `tlb_occ`. Bits stay set because the sibling table may remain live.
            unsafe {
                for w in 0..words {
                    let mut bits = ptr::read(self.tlb_occ.add(w));
                    while bits != 0 {
                        let bit = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let idx = (w << 6) | bit;
                        if !a.is_null() {
                            ptr::write(a.add(idx), NativeTlbEntry::INVALID);
                        }
                        if !b.is_null() {
                            ptr::write(b.add(idx), NativeTlbEntry::INVALID);
                        }
                    }
                }
            }
            return;
        }
        // SAFETY: `a` and `b` (when non-null) each point to `self.tlb_len` writable
        // `NativeTlbEntry` slots exclusively owned by `JitEngine` for this synchronous JIT call.
        unsafe {
            for idx in 0..self.tlb_len {
                if !a.is_null() {
                    ptr::write(a.add(idx), NativeTlbEntry::INVALID);
                }
                if !b.is_null() {
                    ptr::write(b.add(idx), NativeTlbEntry::INVALID);
                }
            }
        }
    }

    /// Invalidates `tlb_read` and `tlb_rw` slots for every `4 KiB` guest page overlapping
    /// `[addr, addr + len)` (or all occupied slots when live paging is enabled, so aliased VAs
    /// mapping the same physical page cannot retain stale pre-CoW pointers after `Arc::make_mut`).
    fn invalidate_read_range(&mut self, addr: u64, len: u64) {
        if (self.tlb_read.is_null() && self.tlb_rw.is_null()) || self.tlb_len == 0 || len == 0 {
            return;
        }
        if self.mmu.paging_enabled() {
            self.clear_occupied_pair(self.tlb_read, self.tlb_rw);
            return;
        }
        let end = addr.saturating_add(len).saturating_sub(1);
        let first_pfn = addr >> 12;
        let last_pfn = end >> 12;
        let mask = self.tlb_len - 1;
        for pfn in first_pfn..=last_pfn {
            let idx = (pfn as usize) & mask;
            // SAFETY: `self.tlb_read` and `self.tlb_rw` (when non-null) point to `self.tlb_len`
            // writable `NativeTlbEntry` slots owned exclusively by `JitEngine` for this call.
            unsafe {
                if !self.tlb_read.is_null() {
                    ptr::write(self.tlb_read.add(idx), NativeTlbEntry::INVALID);
                }
                if !self.tlb_rw.is_null() {
                    ptr::write(self.tlb_rw.add(idx), NativeTlbEntry::INVALID);
                }
            }
        }
    }

    /// Invalidates `tlb_write` and `tlb_rw` slots for every `4 KiB` guest page overlapping
    /// `[addr, addr + len)` (or the entire tables when live paging is enabled, covering SMC
    /// across aliased VAs sharing the same physical page).
    fn invalidate_write_range(&mut self, addr: u64, len: u64) {
        if (self.tlb_write.is_null() && self.tlb_rw.is_null()) || self.tlb_len == 0 || len == 0 {
            return;
        }
        if self.mmu.paging_enabled() {
            self.clear_occupied_pair(self.tlb_write, self.tlb_rw);
            return;
        }
        let end = addr.saturating_add(len).saturating_sub(1);
        let first_pfn = addr >> 12;
        let last_pfn = end >> 12;
        let mask = self.tlb_len - 1;
        for pfn in first_pfn..=last_pfn {
            let idx = (pfn as usize) & mask;
            // SAFETY: `self.tlb_write` and `self.tlb_rw` (when non-null) point to `self.tlb_len`
            // writable `NativeTlbEntry` slots owned exclusively by `JitEngine` for this call.
            unsafe {
                if !self.tlb_write.is_null() {
                    ptr::write(self.tlb_write.add(idx), NativeTlbEntry::INVALID);
                }
                if !self.tlb_rw.is_null() {
                    ptr::write(self.tlb_rw.add(idx), NativeTlbEntry::INVALID);
                }
            }
        }
    }

    fn fill_write_tlb(&mut self, guest_addr: u64) {
        if !self.allow_tlb || self.tlb_write.is_null() || self.tlb_len == 0 {
            return;
        }
        let page_base = guest_addr & GUEST_PAGE_TAG_MASK;
        let pfn = guest_addr >> 12;
        let epoch_before = self.mmu.tlb_epoch();
        let rw_host = if let Some((page, also_readable)) =
            self.mmu.fast_page_write_rw(self.default_space, pfn)
        {
            let host_base = page.data.as_mut_ptr().addr();
            let addend = host_base.wrapping_sub(page_base as usize);
            let idx = (pfn as usize) & (self.tlb_len - 1);
            if self.mmu.tlb_epoch() != epoch_before {
                self.invalidate_read_range(page_base, 1);
            }
            let entry = NativeTlbEntry {
                tag: page_base,
                addend,
            };
            // SAFETY: `tlb_write`, `tlb_read`, and `tlb_rw` point to `self.tlb_len` writable
            // `NativeTlbEntry` slots owned exclusively by `JitEngine` for this synchronous JIT
            // call; `fast_page_write_rw` broke CoW (`strong_count == 1`) and verified `MAP|WRITE`,
            // no watchpoints, no `IN_CODE_CACHE`, and `!check_uninit` (plus `READ` when
            // `also_readable` is `true`).
            unsafe {
                ptr::write(self.tlb_write.add(idx), entry);
                if also_readable {
                    if !self.tlb_read.is_null() {
                        ptr::write(self.tlb_read.add(idx), entry);
                    }
                    if !self.tlb_rw.is_null() {
                        ptr::write(self.tlb_rw.add(idx), entry);
                    }
                }
            }
            self.mark_tlb_occ(idx);
            also_readable
        } else {
            false
        };
        let _populated_rw = rw_host;
    }
}

/// Pointer to the `PreserveAll` helper table on `x86_64` Unix (null elsewhere).
#[cfg(all(target_arch = "x86_64", unix))]
#[inline]
pub(crate) fn pa_helpers_ptr() -> *const core::ffi::c_void {
    (&raw const crate::helpers_pa::PA_JIT_HELPERS).cast::<core::ffi::c_void>()
}

/// Pointer to the `PreserveAll` helper table (null on non-`x86_64`-Unix targets).
#[cfg(not(all(target_arch = "x86_64", unix)))]
#[inline]
pub(crate) const fn pa_helpers_ptr() -> *const core::ffi::c_void {
    core::ptr::null()
}

/// Static immutable [`JitHelpers`] table installed into every [`JitContext`].
pub(crate) static JIT_HELPERS: JitHelpers = JitHelpers {
    mem_load: helper_mem_load,
    mem_store: helper_mem_store,
    space_load: helper_space_load,
    space_store: helper_space_store,
    call_other: helper_call_other,
    bailout: helper_bailout,
    float_op: helper_float_op,
    breakpoint_hook: helper_breakpoint_hook,
};

#[inline]
fn record_panic(ctx: *mut JitContext) {
    if !ctx.is_null() {
        // SAFETY: `ctx` is non-null and points to the caller's live stack-pinned `JitContext`.
        unsafe {
            (*ctx).exit_reason = JitExitReason::Panic as u32;
        }
    }
}

#[inline]
fn is_valid_scalar_size(size: u32) -> bool {
    matches!(size, 1 | 2 | 4 | 8)
}

const TBI_TAG_SHIFT: u32 = 56;

#[inline]
const fn crosses_tbi_tag_byte(addr: u64, sz: usize) -> bool {
    sz > 1 && (addr >> TBI_TAG_SHIFT) != (addr.wrapping_add((sz - 1) as u64) >> TBI_TAG_SHIFT)
}

#[inline]
fn record_mem_fault(
    ctx: &mut JitContext,
    host: &mut JitHostState<'_, '_, '_>,
    err: MemAccessFault,
) {
    match err {
        MemAccessFault::Watchpoint { addr, is_write } => {
            host.pending_exit = Some(EmuExit::Watchpoint { addr, is_write });
            ctx.exit_reason = JitExitReason::Breakpoint as u32;
        }
        MemAccessFault::Fault { addr, kind } => {
            host.pending_exit = Some(EmuExit::MemFault { addr, kind });
            ctx.exit_reason = JitExitReason::Fault as u32;
        }
    }
}

/// # Safety
/// `ctx` must be null or point to a valid, exclusively-accessible [`JitContext`] whose `emu_ptr`
/// points to a live [`JitHostState`] disjoint from `regs_ptr` and `unique_ptr`.
pub(crate) unsafe extern "C" fn helper_mem_load(ctx: *mut JitContext, addr: u64, size: u32) -> u64 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() {
            return 0u64;
        }
        // SAFETY: validated non-null; `ctx` is exclusively owned by the active JIT invocation.
        let ctx_ref = unsafe { &mut *ctx };
        if ctx_ref.emu_ptr.is_null() || !is_valid_scalar_size(size) {
            ctx_ref.exit_reason = JitExitReason::Fault as u32;
            return 0u64;
        }
        // SAFETY: `emu_ptr` was initialized from `&mut JitHostState` in `JitEngine::run`.
        let host = unsafe { &mut *ctx_ref.emu_ptr.cast::<JitHostState<'_, '_, '_>>() };
        let sz = size as usize;
        let page_off = addr & (4_096 - 1);
        let in_page = page_off + u64::from(size) <= 4_096;
        let tried_fast = in_page && host.allow_tlb && !host.tlb_read.is_null() && host.tlb_len != 0;
        if tried_fast && let Some(val) = host.try_fast_load_and_fill(addr, page_off as usize, sz) {
            return val;
        }
        let mut buf = [0u8; 8];
        let guest = Address {
            space: host.default_space,
            offset: addr,
        };
        if host.mmu.mte_enabled() && crosses_tbi_tag_byte(addr, sz) {
            // Force rollback + Tier-0 replay so coalesced post-inc loads observe exact TBI tag
            // carry across bit 56.
            record_mem_fault(
                ctx_ref,
                host,
                MemAccessFault::Fault {
                    addr: guest,
                    kind: gndli_emu::MemFaultKind::AddressOverflow,
                },
            );
            return 0u64;
        }
        let is_shared = host.shared_direct.is_active()
            && host
                .mmu
                .is_unpaged_shared_page(host.default_space, addr >> 12);
        let read_res = if is_shared || (!in_page && host.shared_direct.is_active()) {
            host.with_shared_released(|h| h.mmu.read_bytes(guest, &mut buf[..sz]))
        } else {
            host.mmu.read_bytes(guest, &mut buf[..sz])
        };
        match read_res {
            Ok(()) => {
                // Only retry TLB fill after `read_bytes` when live paging may have updated an
                // accessed bit (or when `try_fast_load_and_fill` was not attempted).
                if in_page
                    && (!tried_fast || host.mmu.paging_enabled())
                    && !host
                        .mmu
                        .is_unpaged_shared_page(host.default_space, addr >> 12)
                {
                    host.fill_read_tlb(addr);
                }
                u64::from_le_bytes(buf)
            }
            Err(MemAccessFault::Watchpoint {
                addr: wp_addr,
                is_write: false,
            }) if in_page
                && !host.mmu.paging_enabled()
                && wp_addr.space == host.default_space
                && wp_addr.offset == addr
                && host.mmio.is_some() =>
            {
                let mmio_val = host
                    .mmio
                    .as_deref_mut()
                    .and_then(|hook| hook.try_read(addr, size));
                if let Some(val) = mmio_val {
                    val
                } else {
                    record_mem_fault(
                        ctx_ref,
                        host,
                        MemAccessFault::Watchpoint {
                            addr: wp_addr,
                            is_write: false,
                        },
                    );
                    0u64
                }
            }
            Err(err) => {
                record_mem_fault(ctx_ref, host, err);
                0u64
            }
        }
    }));
    match res {
        Ok(val) => val,
        Err(_panic) => {
            record_panic(ctx);
            0u64
        }
    }
}

/// # Safety
/// Same contract as [`helper_mem_load`].
pub(crate) unsafe extern "C" fn helper_mem_store(
    ctx: *mut JitContext,
    addr: u64,
    value: u64,
    size: u32,
) -> u32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() {
            return STORE_STATUS_ABORT;
        }
        // SAFETY: validated non-null; `ctx` is exclusively owned by the active JIT invocation.
        let ctx_ref = unsafe { &mut *ctx };
        if ctx_ref.emu_ptr.is_null() || !is_valid_scalar_size(size) {
            ctx_ref.exit_reason = JitExitReason::Fault as u32;
            return STORE_STATUS_ABORT;
        }
        // SAFETY: `emu_ptr` was initialized from `&mut JitHostState` in `JitEngine::run`.
        let host = unsafe { &mut *ctx_ref.emu_ptr.cast::<JitHostState<'_, '_, '_>>() };
        let bytes = value.to_le_bytes();
        let sz = size as usize;
        if host.shared_direct.is_active() && host.try_shared_store_and_fill(addr, &bytes[..sz]) {
            return STORE_STATUS_OK;
        }
        let guest = Address {
            space: host.default_space,
            offset: addr,
        };
        let in_page = (addr & (4_096 - 1)) + u64::from(size) <= 4_096;
        // Only drop cached read/rw TLB entries when a CoW break bumped `tlb_epoch` (avoids
        // wiping the entire paged read+rw TLB on every store miss with `strong_count == 1`).
        let epoch_before = host.mmu.tlb_epoch();
        let is_shared = host.shared_direct.is_active()
            && (!in_page
                || host
                    .mmu
                    .is_unpaged_shared_page(host.default_space, addr >> 12));
        let write_res = if is_shared {
            host.with_shared_released(|h| h.mmu.write_bytes(guest, &bytes[..sz]))
        } else {
            host.mmu.write_bytes(guest, &bytes[..sz])
        };
        match write_res {
            Ok(()) => {
                if host.mmu.tlb_epoch() != epoch_before {
                    host.invalidate_read_range(addr, u64::from(size));
                }
                if host.mmu.has_smc_events() {
                    host.invalidate_write_range(addr, u64::from(size));
                    STORE_STATUS_SMC
                } else {
                    if in_page
                        && !host
                            .mmu
                            .is_unpaged_shared_page(host.default_space, addr >> 12)
                    {
                        host.fill_write_tlb(addr);
                    }
                    STORE_STATUS_OK
                }
            }
            Err(MemAccessFault::Watchpoint {
                addr: wp_addr,
                is_write: true,
            }) if in_page
                && !host.mmu.paging_enabled()
                && wp_addr.space == host.default_space
                && wp_addr.offset == addr
                && host.mmio.is_some() =>
            {
                let handled = host.with_shared_released(|h| {
                    h.mmio
                        .as_deref_mut()
                        .is_some_and(|hook| hook.try_write(addr, value, size))
                });
                if handled {
                    STORE_STATUS_OK
                } else {
                    record_mem_fault(
                        ctx_ref,
                        host,
                        MemAccessFault::Watchpoint {
                            addr: wp_addr,
                            is_write: true,
                        },
                    );
                    STORE_STATUS_ABORT
                }
            }
            Err(err) => {
                if host.mmu.tlb_epoch() != epoch_before {
                    host.invalidate_read_range(addr, u64::from(size));
                }
                record_mem_fault(ctx_ref, host, err);
                STORE_STATUS_ABORT
            }
        }
    }));
    match res {
        Ok(status) => status,
        Err(_panic) => {
            record_panic(ctx);
            STORE_STATUS_ABORT
        }
    }
}

/// # Safety
/// Same contract as [`helper_mem_load`].
pub(crate) unsafe extern "C" fn helper_space_load(
    ctx: *mut JitContext,
    space_id: u32,
    addr: u64,
    size: u32,
) -> u64 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() {
            return 0u64;
        }
        // SAFETY: validated non-null; `ctx` is exclusively owned by the active JIT invocation.
        let ctx_ref = unsafe { &mut *ctx };
        let Ok(sid) = u16::try_from(space_id) else {
            ctx_ref.exit_reason = JitExitReason::Fault as u32;
            return 0u64;
        };
        if ctx_ref.emu_ptr.is_null() || !is_valid_scalar_size(size) {
            ctx_ref.exit_reason = JitExitReason::Fault as u32;
            return 0u64;
        }
        // SAFETY: `emu_ptr` was initialized from `&mut JitHostState` in `JitEngine::run`.
        let host = unsafe { &mut *ctx_ref.emu_ptr.cast::<JitHostState<'_, '_, '_>>() };
        let space = AddressSpaceId(sid);
        let wordsize = host.wordsize_of(space);
        let mut buf = [0u8; 8];
        let sz = size as usize;
        match host.with_shared_released(|h| {
            h.mmu
                .read_space_bytes(space, addr, wordsize, &mut buf[..sz])
        }) {
            Ok(()) => u64::from_le_bytes(buf),
            Err(err) => {
                record_mem_fault(ctx_ref, host, err);
                0u64
            }
        }
    }));
    match res {
        Ok(val) => val,
        Err(_panic) => {
            record_panic(ctx);
            0u64
        }
    }
}

/// # Safety
/// Same contract as [`helper_mem_load`].
pub(crate) unsafe extern "C" fn helper_space_store(
    ctx: *mut JitContext,
    space_id: u32,
    addr: u64,
    value: u64,
    size: u32,
) -> u32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() {
            return STORE_STATUS_ABORT;
        }
        // SAFETY: validated non-null; `ctx` is exclusively owned by the active JIT invocation.
        let ctx_ref = unsafe { &mut *ctx };
        let Ok(sid) = u16::try_from(space_id) else {
            ctx_ref.exit_reason = JitExitReason::Fault as u32;
            return STORE_STATUS_ABORT;
        };
        if ctx_ref.emu_ptr.is_null() || !is_valid_scalar_size(size) {
            ctx_ref.exit_reason = JitExitReason::Fault as u32;
            return STORE_STATUS_ABORT;
        }
        // SAFETY: `emu_ptr` was initialized from `&mut JitHostState` in `JitEngine::run`.
        let host = unsafe { &mut *ctx_ref.emu_ptr.cast::<JitHostState<'_, '_, '_>>() };
        let space = AddressSpaceId(sid);
        let wordsize = host.wordsize_of(space);
        let bytes = value.to_le_bytes();
        let sz = size as usize;
        if space == host.default_space {
            let byte_addr = addr.saturating_mul(u64::from(wordsize));
            host.invalidate_read_range(byte_addr, u64::from(size));
            host.invalidate_write_range(byte_addr, u64::from(size));
        }
        match host
            .with_shared_released(|h| h.mmu.write_space_bytes(space, addr, wordsize, &bytes[..sz]))
        {
            Ok(()) => {
                if host.mmu.has_smc_events() {
                    STORE_STATUS_SMC
                } else {
                    STORE_STATUS_OK
                }
            }
            Err(err) => {
                record_mem_fault(ctx_ref, host, err);
                STORE_STATUS_ABORT
            }
        }
    }));
    match res {
        Ok(status) => status,
        Err(_panic) => {
            record_panic(ctx);
            STORE_STATUS_ABORT
        }
    }
}

/// # Safety
/// Same contract as [`helper_mem_load`].
unsafe extern "C" fn helper_call_other(ctx: *mut JitContext, _user_op: u32, inst_pc: u64) -> u32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if !ctx.is_null() {
            // SAFETY: validated non-null; `ctx` is exclusively owned by the active JIT invocation.
            let ctx_ref = unsafe { &mut *ctx };
            ctx_ref.next_pc = inst_pc;
            ctx_ref.exit_reason = JitExitReason::BailoutToInterp as u32;
        }
        JitExitReason::BailoutToInterp as u32
    }));
    match res {
        Ok(code) => code,
        Err(_panic) => {
            record_panic(ctx);
            JitExitReason::Panic as u32
        }
    }
}

/// # Safety
/// Same contract as [`helper_mem_load`].
unsafe extern "C" fn helper_bailout(ctx: *mut JitContext, inst_pc: u64) -> u32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if !ctx.is_null() {
            // SAFETY: validated non-null; `ctx` is exclusively owned by the active JIT invocation.
            let ctx_ref = unsafe { &mut *ctx };
            ctx_ref.next_pc = inst_pc;
            ctx_ref.exit_reason = JitExitReason::BailoutToInterp as u32;
        }
        JitExitReason::BailoutToInterp as u32
    }));
    match res {
        Ok(code) => code,
        Err(_panic) => {
            record_panic(ctx);
            JitExitReason::Panic as u32
        }
    }
}

/// # Safety
/// Same contract as [`helper_mem_load`].
unsafe extern "C" fn helper_float_op(ctx: *mut JitContext, _opcode: u32, inst_pc: u64) -> u32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if !ctx.is_null() {
            // SAFETY: validated non-null; `ctx` is exclusively owned by the active JIT invocation.
            let ctx_ref = unsafe { &mut *ctx };
            ctx_ref.next_pc = inst_pc;
            ctx_ref.exit_reason = JitExitReason::BailoutToInterp as u32;
        }
        JitExitReason::BailoutToInterp as u32
    }));
    match res {
        Ok(code) => code,
        Err(_panic) => {
            record_panic(ctx);
            JitExitReason::Panic as u32
        }
    }
}

/// # Safety
/// Same contract as [`helper_mem_load`].
pub(crate) unsafe extern "C" fn helper_shadow_load(
    ctx: *mut JitContext,
    addr: u64,
    size: u32,
) -> u64 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() {
            return 0u64;
        }
        // SAFETY: `ctx` is exclusively owned by the active synchronous JIT invocation.
        let ctx_ref = unsafe { &mut *ctx };
        if ctx_ref.emu_ptr.is_null() {
            return 0u64;
        }
        // SAFETY: `emu_ptr` points to the caller's live `JitHostState`.
        let host = unsafe { &mut *ctx_ref.emu_ptr.cast::<JitHostState<'_, '_, '_>>() };
        let Some(shadow) = host.shadow.as_deref_mut() else {
            return 0u64;
        };
        let sz = (size as usize).min(8);
        let mask = shadow.plane.bitexact_load_mask(addr, sz);
        if host.shadow_exclusive
            && !host.shadow_tlb.is_null()
            && (addr & 0xFFF) + (sz as u64) <= 4_096
            && let Some(pins) = host.shadow_pins.as_deref_mut()
        {
            let pfn = addr >> 12;
            update_shadow_slot(host.shadow_tlb, pins, pfn, shadow);
        }
        mask
    }));
    match res {
        Ok(v) => v,
        Err(_panic) => {
            record_panic(ctx);
            0u64
        }
    }
}

/// # Safety
/// Same contract as [`helper_mem_load`].
pub(crate) unsafe extern "C" fn helper_shadow_store(
    ctx: *mut JitContext,
    addr: u64,
    mask: u64,
    size: u32,
) -> u32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() {
            return 0u32;
        }
        // SAFETY: `ctx` is exclusively owned by the active synchronous JIT invocation.
        let ctx_ref = unsafe { &mut *ctx };
        if ctx_ref.emu_ptr.is_null() {
            return 0u32;
        }
        // SAFETY: `emu_ptr` points to the caller's live `JitHostState`.
        let host = unsafe { &mut *ctx_ref.emu_ptr.cast::<JitHostState<'_, '_, '_>>() };
        let Some(shadow) = host.shadow.as_deref_mut() else {
            return 0u32;
        };
        let sz = (size as usize).min(8);
        shadow.plane.bitexact_store_mask(addr, sz, mask);
        if !host.shadow_tlb.is_null()
            && let Some(pins) = host.shadow_pins.as_deref_mut()
        {
            if host.shadow_exclusive && (addr & 0xFFF) + (sz as u64) <= 4_096 {
                let pfn = addr >> 12;
                update_shadow_slot(host.shadow_tlb, pins, pfn, shadow);
            } else if sz > 0 {
                let fp = addr >> 12;
                let lp = addr.saturating_add(sz as u64 - 1) >> 12;
                for pfn in fp..=lp {
                    invalidate_shadow_pfn(host.shadow_tlb, pins, pfn);
                }
            }
        }
        0u32
    }));
    match res {
        Ok(v) => v,
        Err(_panic) => {
            record_panic(ctx);
            0u32
        }
    }
}

/// # Safety
/// `ctx` must point to a live `ShadowJitFrame` (with provenance covering trailing fields) and
/// uphold the [`helper_mem_load`] contract.
pub(crate) unsafe extern "C" fn helper_mem_load_pair(ctx: *mut JitContext, addr: u64) -> u64 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() {
            return 0u64;
        }
        // SAFETY: validated non-null; `ctx` is exclusively owned by the active JIT invocation.
        let frame = unsafe { &mut *ctx.cast::<crate::abi::ShadowJitFrame>() };
        let ctx_ref = &mut frame.ctx;
        if ctx_ref.emu_ptr.is_null() {
            ctx_ref.exit_reason = JitExitReason::Fault as u32;
            return 0u64;
        }
        // SAFETY: `emu_ptr` was initialized from `&mut JitHostState` in `JitEngine::run`.
        let host = unsafe { &mut *ctx_ref.emu_ptr.cast::<JitHostState<'_, '_, '_>>() };
        let mut buf = [0u8; 16];
        let guest = Address {
            space: host.default_space,
            offset: addr,
        };
        if host.mmu.mte_enabled() && crosses_tbi_tag_byte(addr, buf.len()) {
            record_mem_fault(
                ctx_ref,
                host,
                MemAccessFault::Fault {
                    addr: guest,
                    kind: gndli_emu::MemFaultKind::AddressOverflow,
                },
            );
            return 0u64;
        }
        match host.with_shared_released(|h| h.mmu.read_bytes(guest, &mut buf)) {
            Ok(()) => {
                if (addr & (4_096 - 1)) + 16 <= 4_096 {
                    host.fill_read_tlb(addr);
                }
                let lo = u64::from_le_bytes([
                    buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
                ]);
                let hi = u64::from_le_bytes([
                    buf[8], buf[9], buf[10], buf[11], buf[12], buf[13], buf[14], buf[15],
                ]);
                frame.pair_hi = hi;
                lo
            }
            Err(err) => {
                record_mem_fault(ctx_ref, host, err);
                0u64
            }
        }
    }));
    match res {
        Ok(val) => val,
        Err(_panic) => {
            if !ctx.is_null() {
                // SAFETY: `ctx` was validated non-null before `catch_unwind`.
                unsafe {
                    (*ctx).exit_reason = JitExitReason::Panic as u32;
                }
            }
            0u64
        }
    }
}

/// # Safety
/// Same contract as [`helper_mem_load`].
pub(crate) unsafe extern "C" fn helper_mem_store_pair(
    ctx: *mut JitContext,
    addr: u64,
    lo: u64,
    hi: u64,
) -> u32 {
    let mut bytes = [0u8; 16];
    bytes[0..8].copy_from_slice(&lo.to_le_bytes());
    bytes[8..16].copy_from_slice(&hi.to_le_bytes());
    // SAFETY: caller upholds `helper_mem_load` contract on `ctx`.
    unsafe { helper_write_default_bytes(ctx, addr, &bytes) }
}

/// # Safety
/// Same contract as [`helper_mem_load`].
pub(crate) unsafe extern "C" fn helper_mem_store_quad(
    ctx: *mut JitContext,
    addr: u64,
    w0: u64,
    w1: u64,
    w2: u64,
    w3: u64,
) -> u32 {
    let mut bytes = [0u8; 32];
    bytes[0..8].copy_from_slice(&w0.to_le_bytes());
    bytes[8..16].copy_from_slice(&w1.to_le_bytes());
    bytes[16..24].copy_from_slice(&w2.to_le_bytes());
    bytes[24..32].copy_from_slice(&w3.to_le_bytes());
    // SAFETY: caller upholds `helper_mem_load` contract on `ctx`.
    unsafe { helper_write_default_bytes(ctx, addr, &bytes) }
}

/// # Safety
/// Same contract as [`helper_mem_load`]; additionally `src_unique..src_unique+byte_len` must lie
/// within `ctx.unique_ptr[..ctx.unique_len]` and `byte_len <= 64`.
pub(crate) unsafe extern "C" fn helper_mem_store_span(
    ctx: *mut JitContext,
    addr: u64,
    src_unique: u32,
    byte_len: u32,
) -> u32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() {
            return STORE_STATUS_ABORT;
        }
        // SAFETY: validated non-null; `ctx` is exclusively owned by the active JIT invocation.
        let ctx_ref = unsafe { &mut *ctx };
        let len = byte_len as usize;
        if len == 0 || len > 64 {
            ctx_ref.exit_reason = JitExitReason::BailoutToInterp as u32;
            return STORE_STATUS_ABORT;
        }
        let off = src_unique as usize;
        let Some(end) = off.checked_add(len) else {
            ctx_ref.exit_reason = JitExitReason::BailoutToInterp as u32;
            return STORE_STATUS_ABORT;
        };
        if ctx_ref.unique_ptr.is_null() || end > ctx_ref.unique_len {
            ctx_ref.exit_reason = JitExitReason::BailoutToInterp as u32;
            return STORE_STATUS_ABORT;
        }
        let mut bytes = [0u8; 64];
        // SAFETY: `unique_ptr[off..end]` is in-bounds and disjoint from `emu_ptr` / `bytes`.
        let status = unsafe {
            ptr::copy_nonoverlapping(ctx_ref.unique_ptr.add(off), bytes.as_mut_ptr(), len);
            helper_write_default_bytes(ctx, addr, &bytes[..len])
        };
        let cross_page =
            addr.checked_add(len as u64).is_none() || (addr & 4_095) + (len as u64) > 4_096;
        if status == STORE_STATUS_ABORT && cross_page {
            ctx_ref.exit_reason = JitExitReason::BailoutToInterp as u32;
        }
        status
    }));
    match res {
        Ok(status) => status,
        Err(_panic) => {
            record_panic(ctx);
            STORE_STATUS_ABORT
        }
    }
}

/// # Safety
/// `ctx` must point to a live `ShadowJitFrame` at offset 0.
pub(crate) unsafe extern "C" fn helper_udiv128(
    ctx: *mut JitContext,
    lo: u64,
    hi: u64,
    div: u64,
) -> u64 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() {
            return 0;
        }
        // SAFETY: validated non-null; `ctx` is at offset 0 of `ShadowJitFrame`.
        let frame = unsafe { &mut *ctx.cast::<crate::abi::ShadowJitFrame>() };
        if div == 0 || hi >= div {
            frame.ctx.exit_reason = JitExitReason::BailoutToInterp as u32;
            return 0;
        }
        let num = (u128::from(hi) << 64) | u128::from(lo);
        let d = u128::from(div);
        let q = (num / d) as u64;
        frame.pair_hi = (num % d) as u64;
        q
    }));
    match res {
        Ok(val) => val,
        Err(_panic) => {
            record_panic(ctx);
            0
        }
    }
}

/// # Safety
/// `ctx` must point to a live `ShadowJitFrame` at offset 0.
pub(crate) unsafe extern "C" fn helper_sdiv128(
    ctx: *mut JitContext,
    lo: u64,
    hi: u64,
    div: u64,
) -> u64 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() {
            return 0;
        }
        // SAFETY: validated non-null; `ctx` is at offset 0 of `ShadowJitFrame`.
        let frame = unsafe { &mut *ctx.cast::<crate::abi::ShadowJitFrame>() };
        let d = i128::from(div as i64);
        if d == 0 {
            frame.ctx.exit_reason = JitExitReason::BailoutToInterp as u32;
            return 0;
        }
        let num = (i128::from(hi as i64) << 64) | i128::from(lo);
        let (Some(q), Some(r)) = (num.checked_div(d), num.checked_rem(d)) else {
            frame.ctx.exit_reason = JitExitReason::BailoutToInterp as u32;
            return 0;
        };
        let Ok(q64) = i64::try_from(q) else {
            frame.ctx.exit_reason = JitExitReason::BailoutToInterp as u32;
            return 0;
        };
        frame.pair_hi = (r as i64) as u64;
        q64 as u64
    }));
    match res {
        Ok(val) => val,
        Err(_panic) => {
            record_panic(ctx);
            0
        }
    }
}

/// # Safety
/// Same contract as [`helper_mem_load`].
pub(crate) unsafe extern "C" fn helper_zero_cache_line(ctx: *mut JitContext, addr: u64) -> u32 {
    let zeros = [0u8; 64];
    // SAFETY: caller upholds `helper_mem_load` contract on `ctx`.
    unsafe { helper_write_default_bytes(ctx, addr & !63, &zeros) }
}

/// # Safety
/// Same contract as [`helper_mem_load`].
unsafe fn helper_write_default_bytes(ctx: *mut JitContext, addr: u64, bytes: &[u8]) -> u32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if ctx.is_null() {
            return STORE_STATUS_ABORT;
        }
        // SAFETY: validated non-null; `ctx` is exclusively owned by the active JIT invocation.
        let ctx_ref = unsafe { &mut *ctx };
        if ctx_ref.emu_ptr.is_null() {
            ctx_ref.exit_reason = JitExitReason::Fault as u32;
            return STORE_STATUS_ABORT;
        }
        // SAFETY: `emu_ptr` was initialized from `&mut JitHostState` in `JitEngine::run`.
        let host = unsafe { &mut *ctx_ref.emu_ptr.cast::<JitHostState<'_, '_, '_>>() };
        if host.shared_direct.is_active() && host.try_shared_store_and_fill(addr, bytes) {
            return STORE_STATUS_OK;
        }
        let guest = Address {
            space: host.default_space,
            offset: addr,
        };
        let len = bytes.len() as u64;
        let epoch_before = host.mmu.tlb_epoch();
        match host.with_shared_released(|h| h.mmu.write_bytes(guest, bytes)) {
            Ok(()) => {
                if host.mmu.tlb_epoch() != epoch_before {
                    host.invalidate_read_range(addr, len);
                }
                if host.mmu.has_smc_events() {
                    host.invalidate_write_range(addr, len);
                    STORE_STATUS_SMC
                } else {
                    if (addr & (4_096 - 1)) + len <= 4_096 {
                        host.fill_write_tlb(addr);
                    }
                    STORE_STATUS_OK
                }
            }
            Err(err) => {
                if host.mmu.tlb_epoch() != epoch_before {
                    host.invalidate_read_range(addr, len);
                }
                record_mem_fault(ctx_ref, host, err);
                STORE_STATUS_ABORT
            }
        }
    }));
    match res {
        Ok(status) => status,
        Err(_panic) => {
            record_panic(ctx);
            STORE_STATUS_ABORT
        }
    }
}

/// # Safety
/// Same contract as [`helper_mem_load`].
pub(crate) unsafe extern "C" fn helper_breakpoint_hook(ctx: *mut JitContext) -> u32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if !ctx.is_null() {
            // SAFETY: validated non-null; `ctx` is exclusively owned by the active JIT invocation.
            let ctx_ref = unsafe { &mut *ctx };
            ctx_ref.exit_reason = JitExitReason::Breakpoint as u32;
        }
        JitExitReason::Breakpoint as u32
    }));
    match res {
        Ok(code) => code,
        Err(_panic) => {
            record_panic(ctx);
            JitExitReason::Panic as u32
        }
    }
}
