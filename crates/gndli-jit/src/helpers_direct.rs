// SPDX-License-Identifier: MIT OR Apache-2.0
//! Cooperative direct-RAM TLB leases and optional direct MMIO hook for native JIT slices.

#[cfg(not(target_family = "wasm"))]
use std::ptr;

use gndli_core::AddressSpaceId;
use gndli_emu::{SharedDirectPage, SharedRamDirectGuard, SharedRamRegion, SoftMmu};

#[cfg(not(target_family = "wasm"))]
use crate::abi::{GUEST_PAGE_TAG_MASK, NativeTlbEntry};
#[cfg(not(target_family = "wasm"))]
use crate::helpers::JitHostState;

/// FNV-1a 64-bit offset basis used to fingerprint attached shared-RAM slot layouts and epochs.
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

/// Odd FNV-1a 64-bit mixing multiplier (bijective modulo `2^64`).
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
const fn mix_u64(hash: u64, value: u64) -> u64 {
    (hash ^ value).wrapping_mul(FNV_PRIME)
}

/// Coherence token certifying that persistent `NativeTlb` entries pointing into attached
/// [`SharedRamRegion`] backing pages remain valid across `JitEngine::run_native` calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SharedTlbToken {
    /// Fingerprint of attached `(space, base, end, region.id())` slots.
    pub(crate) slots_fp: u64,
    /// Combined `SharedRamDirectGuard::tlb_epoch()` digest across all active slots.
    pub(crate) tlb_epoch: u64,
}

/// Owned handle for one attached [`SharedRamRegion`] snapshot taken before entering JIT code.
#[derive(Clone, Debug)]
pub(crate) struct SharedRegionSlot {
    pub(crate) space: AddressSpaceId,
    pub(crate) base: u64,
    pub(crate) end: u64,
    pub(crate) region: SharedRamRegion,
}

/// Stack-inline storage for attached [`SharedRegionSlot`] handles (zero heap allocation for `<= 1`
/// shared RAM region, the common dual-core SoC case).
pub(crate) enum SharedSlotList {
    Empty,
    One(SharedRegionSlot),
    Many(Vec<SharedRegionSlot>),
}

impl SharedSlotList {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[SharedRegionSlot] {
        match self {
            Self::Empty => &[],
            Self::One(slot) => core::slice::from_ref(slot),
            Self::Many(slots) => slots.as_slice(),
        }
    }
}

/// Snapshot attached [`SharedRamRegion`] handles when cooperative direct TLB mapping is eligible.
pub(crate) fn collect_shared_slots(mmu: &SoftMmu, eligible: bool) -> SharedSlotList {
    if !eligible
        || !cfg!(target_endian = "little")
        || !mmu.has_shared_ram()
        || mmu.mte_enabled()
        || mmu.check_uninit()
    {
        return SharedSlotList::Empty;
    }
    let regs = mmu.shared_ram_regions();
    match regs {
        [] => SharedSlotList::Empty,
        [att] => SharedSlotList::One(SharedRegionSlot {
            space: att.space,
            base: att.base,
            end: att.end,
            region: att.region.clone(),
        }),
        many => SharedSlotList::Many(
            many.iter()
                .map(|att| SharedRegionSlot {
                    space: att.space,
                    base: att.base,
                    end: att.end,
                    region: att.region.clone(),
                })
                .collect(),
        ),
    }
}

#[inline]
fn fingerprint_slots(slots: &[SharedRegionSlot]) -> u64 {
    let mut fp = mix_u64(FNV_OFFSET_BASIS, slots.len() as u64);
    for slot in slots {
        fp = mix_u64(fp, u64::from(slot.space.0));
        fp = mix_u64(fp, slot.base);
        fp = mix_u64(fp, slot.end);
        fp = mix_u64(fp, slot.region.id());
    }
    fp
}

/// Stack-inline guard storage avoiding per-slice heap allocation for `<= 1` shared RAM region
/// (the common dual-core SoC case) without tripping `clippy::large_enum_variant`.
struct DirectGuards<'r> {
    first: Option<SharedRamDirectGuard<'r>>,
    rest: Vec<SharedRamDirectGuard<'r>>,
}

impl<'r> DirectGuards<'r> {
    #[inline]
    const fn empty() -> Self {
        Self {
            first: None,
            rest: Vec::new(),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.first.is_none()
    }

    #[inline]
    fn clear(&mut self) {
        self.rest.clear();
        self.first = None;
    }

    #[inline]
    fn get(&self, idx: usize) -> Option<&SharedRamDirectGuard<'r>> {
        if idx == 0 {
            self.first.as_ref()
        } else {
            self.rest.get(idx - 1)
        }
    }
}

/// Cooperative non-blocking exclusive direct-access guards held across one `invoke_jit_entry` call.
pub(crate) struct SharedDirectState<'r> {
    slots: &'r [SharedRegionSlot],
    guards: DirectGuards<'r>,
    slots_fp: u64,
    tlb_epoch: u64,
    has_epoch: bool,
    pub(crate) tlb_populated: bool,
    epoch_changed_in_slice: bool,
    disabled: bool,
}

impl<'r> SharedDirectState<'r> {
    /// Create an initially unacquired state bound to `slots` (acquired lazily before JIT entry).
    pub(crate) fn new_lazy(slots: &'r [SharedRegionSlot]) -> Self {
        let disabled = slots.is_empty() || !cfg!(target_endian = "little");
        Self {
            slots,
            guards: DirectGuards::empty(),
            slots_fp: if disabled {
                0
            } else {
                fingerprint_slots(slots)
            },
            tlb_epoch: 0,
            has_epoch: false,
            tlb_populated: false,
            epoch_changed_in_slice: false,
            disabled,
        }
    }

    /// Ensure direct guards are currently held. Returns `false` if contention or a `tlb_epoch`
    /// change occurred since the previous acquisition while shared TLB entries were live.
    #[inline]
    pub(crate) fn ensure_acquired(&mut self) -> bool {
        if self.disabled || !self.guards.is_empty() {
            return true;
        }
        self.reacquire()
    }

    /// Return the active coherence token when direct guards are currently held.
    #[inline]
    pub(crate) fn token(&self) -> Option<SharedTlbToken> {
        if self.is_active() && self.has_epoch {
            Some(SharedTlbToken {
                slots_fp: self.slots_fp,
                tlb_epoch: self.tlb_epoch,
            })
        } else {
            None
        }
    }

    /// Consume the flag indicating that contention or a `tlb_epoch` bump invalidated active
    /// shared-RAM TLB entries during the last slice (so dormant `MmuMode` banks are also cleared).
    #[inline]
    pub(crate) fn take_epoch_changed(&mut self) -> bool {
        core::mem::take(&mut self.epoch_changed_in_slice)
    }

    /// Returns `true` if contention or a `tlb_epoch` bump invalidated shared-RAM TLB entries.
    #[cfg(not(target_family = "wasm"))]
    #[inline]
    pub(crate) fn epoch_changed(&self) -> bool {
        self.epoch_changed_in_slice
    }

    /// Look up a materialized `4 KiB` shared page for `(space, guest_addr)`.
    #[inline]
    pub(crate) fn lookup(
        &self,
        space: AddressSpaceId,
        guest_addr: u64,
    ) -> Option<SharedDirectPage> {
        if self.disabled || self.guards.is_empty() {
            return None;
        }
        for (idx, slot) in self.slots.iter().enumerate() {
            if slot.space.0 == space.0 && guest_addr >= slot.base && guest_addr < slot.end {
                return self
                    .guards
                    .get(idx)?
                    .page_ptr(guest_addr - slot.base, false);
            }
        }
        None
    }

    /// Returns `true` when at least one direct guard is currently held.
    #[inline]
    pub(crate) fn is_active(&self) -> bool {
        !self.disabled && !self.guards.is_empty()
    }

    /// Release all held guards before invoking a reentrant `SoftMmu` slow path or external MMIO hook.
    #[inline]
    pub(crate) fn release(&mut self) {
        self.guards.clear();
    }

    /// Re-acquire all guards after a slow-path call. Returns `false` if contention or a `tlb_epoch`
    /// change occurred while shared-RAM TLB entries were populated.
    #[inline]
    pub(crate) fn reacquire(&mut self) -> bool {
        if self.disabled {
            return true;
        }
        let mut new_epoch = FNV_OFFSET_BASIS;
        match self.slots {
            [] => {
                self.disabled = true;
                return true;
            }
            [slot] => {
                let Some(guard) = slot.region.try_lock_direct() else {
                    self.guards.clear();
                    self.disabled = true;
                    self.tlb_populated = false;
                    self.epoch_changed_in_slice = true;
                    return false;
                };
                new_epoch = mix_u64(mix_u64(new_epoch, slot.region.id()), guard.tlb_epoch());
                self.guards.first = Some(guard);
            }
            [first_slot, rest_slots @ ..] => {
                let Some(first_guard) = first_slot.region.try_lock_direct() else {
                    self.guards.clear();
                    self.disabled = true;
                    self.tlb_populated = false;
                    self.epoch_changed_in_slice = true;
                    return false;
                };
                new_epoch = mix_u64(
                    mix_u64(new_epoch, first_slot.region.id()),
                    first_guard.tlb_epoch(),
                );
                self.guards.first = Some(first_guard);
                self.guards.rest.reserve(rest_slots.len());
                for slot in rest_slots {
                    let Some(guard) = slot.region.try_lock_direct() else {
                        self.guards.clear();
                        self.disabled = true;
                        self.tlb_populated = false;
                        self.epoch_changed_in_slice = true;
                        return false;
                    };
                    new_epoch = mix_u64(mix_u64(new_epoch, slot.region.id()), guard.tlb_epoch());
                    self.guards.rest.push(guard);
                }
            }
        }
        if !self.has_epoch {
            self.tlb_epoch = new_epoch;
            self.has_epoch = true;
            return true;
        }
        if new_epoch != self.tlb_epoch {
            let had = self.tlb_populated;
            self.tlb_epoch = new_epoch;
            self.tlb_populated = false;
            if had {
                self.epoch_changed_in_slice = true;
                return false;
            }
        }
        true
    }
}

#[cfg(not(target_family = "wasm"))]
impl JitHostState<'_, '_, '_> {
    #[inline]
    fn clear_huge_occupied_pair(&mut self, a: *mut NativeTlbEntry, b: *mut NativeTlbEntry) {
        if self.huge_tlb_len == 0 || (a.is_null() && b.is_null()) {
            return;
        }
        if !self.huge_tlb_occ.is_null() {
            let words = self.huge_tlb_len.div_ceil(64);
            // SAFETY: `self.huge_tlb_occ` holds `words` valid `u64`s and `a`/`b` (when non-null)
            // point to `self.huge_tlb_len` exclusively owned `NativeTlbEntry` slots.
            unsafe {
                for w in 0..words {
                    let mut bits = ptr::read(self.huge_tlb_occ.add(w));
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
        // SAFETY: `a` and `b` (when non-null) point to `self.huge_tlb_len` writable slots.
        unsafe {
            for idx in 0..self.huge_tlb_len {
                if !a.is_null() {
                    ptr::write(a.add(idx), NativeTlbEntry::INVALID);
                }
                if !b.is_null() {
                    ptr::write(b.add(idx), NativeTlbEntry::INVALID);
                }
            }
        }
    }

    /// Clears every native read/write/rw (and hugepage) TLB entry after any `SoftMmu::tlb_epoch`
    /// bump observed inside a helper: CoW breaks, hugepage coalescing, and overlay
    /// materialization may re-back many sibling pages at once, so per-page invalidation is unsound.
    #[inline]
    pub(crate) fn clear_all_native_tlbs(&mut self) {
        self.clear_occupied_pair(self.tlb_read, self.tlb_rw);
        self.clear_occupied_pair(self.tlb_write, self.tlb_rw);
    }

    pub(crate) fn clear_occupied_pair(&mut self, a: *mut NativeTlbEntry, b: *mut NativeTlbEntry) {
        if a == self.tlb_read {
            self.clear_huge_occupied_pair(self.huge_tlb_read, self.huge_tlb_rw);
        } else if a == self.tlb_write {
            self.clear_huge_occupied_pair(self.huge_tlb_write, self.huge_tlb_rw);
        }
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

    #[inline]
    pub(crate) fn observes_ram(&self) -> bool {
        self.mmio
            .as_deref()
            .is_some_and(crate::abi::JitMmioHook::observes_ram)
    }

    #[inline]
    pub(crate) fn notify_ram_read(&mut self, pc: u64, addr: u64, size: u32) {
        self.with_shared_released(|h| {
            if let Some(hook) = h.mmio.as_deref_mut() {
                hook.on_ram_read(pc, addr, size, false);
            }
        });
    }

    #[inline]
    pub(crate) fn notify_ram_write(&mut self, pc: u64, addr: u64, size: u32) {
        self.with_shared_released(|h| {
            if let Some(hook) = h.mmio.as_deref_mut() {
                hook.on_ram_write(pc, addr, size, false);
            }
        });
    }

    #[inline]
    pub(crate) fn try_shared_load_and_fill(
        &mut self,
        guest_addr: u64,
        page_off: usize,
        sz: usize,
    ) -> Option<u64> {
        if self.observes_ram() {
            return None;
        }
        let va_pfn = guest_addr >> 12;
        let hit = self
            .mmu()
            .lookup_shared_va_tlb(self.default_space, va_pfn)?;
        if !hit.readable {
            return None;
        }
        let phys_addr = (hit.phys_pfn << 12) | (page_off as u64);
        let page = self.shared_direct.lookup(self.default_space, phys_addr)?;
        if !page.readable {
            return None;
        }
        let mut buf = [0u8; 8];
        // SAFETY: `self.shared_direct` holds an exclusive `SharedRamDirectGuard` for this region
        // covering all 4,096 bytes of `page.host_data`, and the caller verified `page_off + sz <= 4096`.
        unsafe {
            ptr::copy_nonoverlapping(page.host_data.add(page_off), buf.as_mut_ptr(), sz);
        }
        let page_base = guest_addr & GUEST_PAGE_TAG_MASK;
        self.install_read_entry(
            page_base,
            va_pfn,
            page.host_data.addr(),
            page.writable && hit.writable,
        );
        self.shared_direct.tlb_populated = true;
        Some(u64::from_le_bytes(buf))
    }

    #[inline]
    pub(crate) fn fill_shared_read_tlb(&mut self, guest_addr: u64) -> bool {
        if !self.allow_tlb || self.observes_ram() || self.tlb_read.is_null() || self.tlb_len == 0 {
            return false;
        }
        let va_pfn = guest_addr >> 12;
        let Some(hit) = self.mmu().lookup_shared_va_tlb(self.default_space, va_pfn) else {
            return false;
        };
        if !hit.readable {
            return false;
        }
        let phys_base = hit.phys_pfn << 12;
        let Some(page) = self.shared_direct.lookup(self.default_space, phys_base) else {
            return false;
        };
        if !page.readable {
            return false;
        }
        let page_base = guest_addr & GUEST_PAGE_TAG_MASK;
        self.install_read_entry(
            page_base,
            va_pfn,
            page.host_data.addr(),
            page.writable && hit.writable,
        );
        self.shared_direct.tlb_populated = true;
        true
    }

    #[inline]
    fn install_shared_write_entry(
        &mut self,
        guest_addr: u64,
        host_base: usize,
        also_readable: bool,
    ) {
        let page_base = guest_addr & GUEST_PAGE_TAG_MASK;
        let pfn = guest_addr >> 12;
        let addend = host_base.wrapping_sub(page_base as usize);
        let idx = (pfn as usize) & (self.tlb_len - 1);
        let entry = NativeTlbEntry {
            tag: page_base,
            addend,
        };
        // SAFETY: `tlb_write`/`tlb_read`/`tlb_rw` point to `self.tlb_len` exclusively owned slots.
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
        self.shared_direct.tlb_populated = true;
    }

    #[inline]
    pub(crate) fn try_shared_store_and_fill(&mut self, guest_addr: u64, bytes: &[u8]) -> bool {
        if !self.allow_tlb
            || self.observes_ram()
            || self.tlb_write.is_null()
            || self.tlb_len == 0
            || bytes.is_empty()
        {
            return false;
        }
        let page_off = (guest_addr & (4_096 - 1)) as usize;
        if page_off + bytes.len() > 4_096 {
            return false;
        }
        let va_pfn = guest_addr >> 12;
        let Some(hit) = self.mmu().lookup_shared_va_tlb(self.default_space, va_pfn) else {
            return false;
        };
        if !hit.writable {
            return false;
        }
        let phys_addr = (hit.phys_pfn << 12) | (page_off as u64);
        let Some(page) = self.shared_direct.lookup(self.default_space, phys_addr) else {
            return false;
        };
        if !page.writable {
            return false;
        }
        // SAFETY: `self.shared_direct` holds an exclusive `SharedRamDirectGuard`, `page.writable`
        // guarantees `mutable_gen == write_gen`, `MAP|WRITE|INIT`, `!dirty_active`, and no
        // watchpoints or `IN_CODE_CACHE` bits; `page_off + bytes.len() <= 4096` is checked above.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), page.host_data.add(page_off), bytes.len());
        }
        self.install_shared_write_entry(
            guest_addr,
            page.host_data.addr(),
            page.readable && hit.readable,
        );
        true
    }

    #[inline]
    pub(crate) fn fill_shared_write_tlb(&mut self, guest_addr: u64) -> bool {
        if !self.allow_tlb || self.observes_ram() || self.tlb_write.is_null() || self.tlb_len == 0 {
            return false;
        }
        let va_pfn = guest_addr >> 12;
        let Some(hit) = self.mmu().lookup_shared_va_tlb(self.default_space, va_pfn) else {
            return false;
        };
        if !hit.writable {
            return false;
        }
        let phys_base = hit.phys_pfn << 12;
        let Some(page) = self.shared_direct.lookup(self.default_space, phys_base) else {
            return false;
        };
        if !page.writable {
            return false;
        }
        self.install_shared_write_entry(
            guest_addr,
            page.host_data.addr(),
            page.readable && hit.readable,
        );
        true
    }

    /// Invalidates `tlb_read`, `tlb_rw`, and matching hugepage TLB slots for `[addr, addr + len)`.
    pub(crate) fn invalidate_read_range(&mut self, addr: u64, len: u64) {
        if len == 0 {
            return;
        }
        if self.mmu().paging_enabled() {
            self.clear_occupied_pair(self.tlb_read, self.tlb_rw);
            return;
        }
        let end = addr.saturating_add(len).saturating_sub(1);
        if (!self.tlb_read.is_null() || !self.tlb_rw.is_null()) && self.tlb_len != 0 {
            let first_pfn = addr >> 12;
            let last_pfn = end >> 12;
            let mask = self.tlb_len - 1;
            for pfn in first_pfn..=last_pfn {
                let idx = (pfn as usize) & mask;
                // SAFETY: `self.tlb_read`/`self.tlb_rw` point to `self.tlb_len` writable slots.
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
        self.invalidate_huge_pair_range(self.huge_tlb_read, self.huge_tlb_rw, addr, end);
    }

    /// Invalidates `tlb_write`, `tlb_rw`, and matching hugepage TLB slots for `[addr, addr + len)`.
    pub(crate) fn invalidate_write_range(&mut self, addr: u64, len: u64) {
        if len == 0 {
            return;
        }
        if self.mmu().paging_enabled() {
            self.clear_occupied_pair(self.tlb_write, self.tlb_rw);
            return;
        }
        let end = addr.saturating_add(len).saturating_sub(1);
        if (!self.tlb_write.is_null() || !self.tlb_rw.is_null()) && self.tlb_len != 0 {
            let first_pfn = addr >> 12;
            let last_pfn = end >> 12;
            let mask = self.tlb_len - 1;
            for pfn in first_pfn..=last_pfn {
                let idx = (pfn as usize) & mask;
                // SAFETY: `self.tlb_write`/`self.tlb_rw` point to `self.tlb_len` writable slots.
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
        self.invalidate_huge_pair_range(self.huge_tlb_write, self.huge_tlb_rw, addr, end);
    }

    #[inline]
    fn invalidate_huge_pair_range(
        &mut self,
        a: *mut NativeTlbEntry,
        b: *mut NativeTlbEntry,
        addr: u64,
        end: u64,
    ) {
        if (a.is_null() && b.is_null()) || self.huge_tlb_len == 0 || self.huge_tlb_shift < 20 {
            return;
        }
        let shift = u32::from(self.huge_tlb_shift);
        let first_hp = addr >> shift;
        let last_hp = end >> shift;
        if last_hp.saturating_sub(first_hp) >= (self.huge_tlb_len as u64) {
            self.clear_huge_occupied_pair(a, b);
            return;
        }
        let mask = self.huge_tlb_len - 1;
        for hp in first_hp..=last_hp {
            let idx = (hp as usize) & mask;
            // SAFETY: `a` and `b` (when non-null) point to `self.huge_tlb_len` writable slots.
            unsafe {
                if !a.is_null() {
                    ptr::write(a.add(idx), NativeTlbEntry::INVALID);
                }
                if !b.is_null() {
                    ptr::write(b.add(idx), NativeTlbEntry::INVALID);
                }
            }
        }
    }

    #[inline]
    fn mark_huge_tlb_occ(&mut self, idx: usize) {
        if !self.huge_tlb_occ.is_null() {
            let w = idx >> 6;
            let bit = 1u64 << (idx & 63);
            // SAFETY: `self.huge_tlb_occ` covers `self.huge_tlb_len` bits; `idx < self.huge_tlb_len`.
            unsafe {
                let slot = self.huge_tlb_occ.add(w);
                ptr::write(slot, ptr::read(slot) | bit);
            }
        }
    }

    #[inline]
    fn install_huge_read_entry(
        &mut self,
        huge_base: u64,
        hp_idx: usize,
        host_base: usize,
        also_writable: bool,
    ) {
        if self.huge_tlb_read.is_null() || self.huge_tlb_len == 0 {
            return;
        }
        let idx = hp_idx & (self.huge_tlb_len - 1);
        let entry = NativeTlbEntry {
            tag: huge_base,
            addend: host_base.wrapping_sub(huge_base as usize),
        };
        // SAFETY: `huge_tlb_{read,write,rw}` point to `self.huge_tlb_len` writable slots.
        unsafe {
            ptr::write(self.huge_tlb_read.add(idx), entry);
            if also_writable {
                if !self.huge_tlb_write.is_null() {
                    ptr::write(self.huge_tlb_write.add(idx), entry);
                }
                if !self.huge_tlb_rw.is_null() {
                    ptr::write(self.huge_tlb_rw.add(idx), entry);
                }
            } else if !self.huge_tlb_write.is_null() && !self.huge_tlb_rw.is_null() {
                let w = ptr::read(self.huge_tlb_write.add(idx));
                if w.tag == huge_base && w.addend == entry.addend {
                    ptr::write(self.huge_tlb_rw.add(idx), entry);
                }
            }
        }
        self.mark_huge_tlb_occ(idx);
    }

    #[inline]
    fn try_fill_huge_read_tlb(&mut self, guest_addr: u64) {
        let shift = self.huge_tlb_shift;
        if self.huge_tlb_read.is_null() || self.huge_tlb_len == 0 || shift < 20 {
            return;
        }
        let space = self.default_space;
        let Some((mut host_base, mut also_writable)) = self
            .mmu_mut()
            .fast_huge_page_read_rw(space, guest_addr, shift)
            .map(|h| (h.data.as_ptr().addr(), h.also_writable))
        else {
            return;
        };
        let huge_base = guest_addr & !((1u64 << u32::from(shift)) - 1);
        if also_writable && (!self.huge_tlb_write.is_null() || !self.huge_tlb_rw.is_null()) {
            let epoch_before = self.mmu().tlb_epoch();
            if let Some(wh) = self
                .mmu_mut()
                .fast_huge_page_write_rw(space, guest_addr, shift)
            {
                host_base = wh.data.as_mut_ptr().addr();
                if self.mmu().tlb_epoch() != epoch_before {
                    self.clear_all_native_tlbs();
                }
            } else {
                also_writable = false;
            }
        }
        let hp_idx = (guest_addr >> u32::from(shift)) as usize;
        self.install_huge_read_entry(huge_base, hp_idx, host_base, also_writable);
    }

    #[inline]
    fn try_fill_huge_write_tlb(&mut self, guest_addr: u64) {
        let shift = self.huge_tlb_shift;
        if self.huge_tlb_write.is_null() || self.huge_tlb_len == 0 || shift < 20 {
            return;
        }
        let space = self.default_space;
        let epoch_before = self.mmu().tlb_epoch();
        let Some((host_base, also_readable)) = self
            .mmu_mut()
            .fast_huge_page_write_rw(space, guest_addr, shift)
            .map(|h| (h.data.as_mut_ptr().addr(), h.also_readable))
        else {
            return;
        };
        let huge_base = guest_addr & !((1u64 << u32::from(shift)) - 1);
        if self.mmu().tlb_epoch() != epoch_before {
            self.clear_all_native_tlbs();
        }
        let idx = ((guest_addr >> u32::from(shift)) as usize) & (self.huge_tlb_len - 1);
        let entry = NativeTlbEntry {
            tag: huge_base,
            addend: host_base.wrapping_sub(huge_base as usize),
        };
        // SAFETY: `huge_tlb_{write,read,rw}` point to `self.huge_tlb_len` writable slots.
        unsafe {
            ptr::write(self.huge_tlb_write.add(idx), entry);
            if also_readable {
                if !self.huge_tlb_read.is_null() {
                    ptr::write(self.huge_tlb_read.add(idx), entry);
                }
                if !self.huge_tlb_rw.is_null() {
                    ptr::write(self.huge_tlb_rw.add(idx), entry);
                }
            }
        }
        self.mark_huge_tlb_occ(idx);
    }

    #[inline]
    fn promote_read_to_rw(&mut self, pfn: u64) -> Option<(usize, u8)> {
        if self.tlb_write.is_null() && self.tlb_rw.is_null() {
            return None;
        }
        let space = self.default_space;
        let epoch_before = self.mmu().tlb_epoch();
        let hit = self.mmu_mut().fast_page_write_data_rw(space, pfn)?;
        if !hit.also_readable {
            return None;
        }
        let host_base = hit.data.as_mut_ptr().addr();
        let page_shift = hit.page_shift;
        if self.mmu().tlb_epoch() != epoch_before {
            self.clear_all_native_tlbs();
        }
        Some((host_base, page_shift))
    }

    #[inline]
    pub(crate) fn try_fast_load_and_fill(
        &mut self,
        guest_addr: u64,
        page_off: usize,
        sz: usize,
    ) -> Option<u64> {
        if self.shared_direct.is_active() {
            if let Some(val) = self.try_shared_load_and_fill(guest_addr, page_off, sz) {
                return Some(val);
            }
            if self.mmu().paging_enabled() {
                // Never call `fast_page_read_data_rw` while holding `SharedRamDirectGuard` under
                // live paging because a `read_tlb` miss could walk page tables in `SharedRamRegion`.
                return None;
            }
        }
        let space = self.default_space;
        let pfn = guest_addr >> 12;
        let (val, mut host_base, mut also_writable, mut page_shift) = self
            .mmu_mut()
            .fast_page_read_data_rw(space, pfn)
            .map(|hit| {
                let mut buf = [0u8; 8];
                buf[..sz].copy_from_slice(&hit.data[page_off..page_off + sz]);
                (
                    u64::from_le_bytes(buf),
                    hit.data.as_ptr().addr(),
                    hit.also_writable,
                    hit.page_shift,
                )
            })?;
        let page_base = guest_addr & GUEST_PAGE_TAG_MASK;
        if also_writable {
            if let Some((wbase, wshift)) = self.promote_read_to_rw(pfn) {
                host_base = wbase;
                page_shift = wshift;
            } else {
                also_writable = false;
            }
        }
        self.install_read_entry(page_base, pfn, host_base, also_writable);
        if page_shift >= self.huge_tlb_shift && self.huge_tlb_shift >= 20 {
            self.try_fill_huge_read_tlb(guest_addr);
        }
        Some(val)
    }

    pub(crate) fn fill_read_tlb(&mut self, guest_addr: u64) {
        if !self.allow_tlb || self.observes_ram() || self.tlb_read.is_null() || self.tlb_len == 0 {
            return;
        }
        if self.shared_direct.is_active() {
            if self.fill_shared_read_tlb(guest_addr) {
                return;
            }
            if self.mmu().paging_enabled() {
                self.with_shared_released(|h| h.fill_private_read_tlb(guest_addr));
                return;
            }
        }
        self.fill_private_read_tlb(guest_addr);
    }

    fn fill_private_read_tlb(&mut self, guest_addr: u64) {
        let space = self.default_space;
        let page_base = guest_addr & GUEST_PAGE_TAG_MASK;
        let pfn = guest_addr >> 12;
        if let Some((mut host_base, mut also_writable, mut page_shift)) = self
            .mmu_mut()
            .fast_page_read_data_rw(space, pfn)
            .map(|hit| (hit.data.as_ptr().addr(), hit.also_writable, hit.page_shift))
        {
            if also_writable {
                if let Some((wbase, wshift)) = self.promote_read_to_rw(pfn) {
                    host_base = wbase;
                    page_shift = wshift;
                } else {
                    also_writable = false;
                }
            }
            self.install_read_entry(page_base, pfn, host_base, also_writable);
            if page_shift >= self.huge_tlb_shift && self.huge_tlb_shift >= 20 {
                self.try_fill_huge_read_tlb(guest_addr);
            }
        }
    }

    pub(crate) fn fill_write_tlb(&mut self, guest_addr: u64) {
        if !self.allow_tlb || self.observes_ram() || self.tlb_write.is_null() || self.tlb_len == 0 {
            return;
        }
        if self.shared_direct.is_active() {
            if self.fill_shared_write_tlb(guest_addr) {
                return;
            }
            if self.mmu().paging_enabled() {
                self.with_shared_released(|h| h.fill_private_write_tlb(guest_addr));
                return;
            }
        }
        self.fill_private_write_tlb(guest_addr);
    }

    fn fill_private_write_tlb(&mut self, guest_addr: u64) {
        let space = self.default_space;
        let page_base = guest_addr & GUEST_PAGE_TAG_MASK;
        let pfn = guest_addr >> 12;
        let epoch_before = self.mmu().tlb_epoch();
        if let Some((host_base, also_readable, page_shift)) = self
            .mmu_mut()
            .fast_page_write_data_rw(space, pfn)
            .map(|hit| {
                (
                    hit.data.as_mut_ptr().addr(),
                    hit.also_readable,
                    hit.page_shift,
                )
            })
        {
            let addend = host_base.wrapping_sub(page_base as usize);
            let idx = (pfn as usize) & (self.tlb_len - 1);
            if self.mmu().tlb_epoch() != epoch_before {
                self.clear_all_native_tlbs();
            }
            let entry = NativeTlbEntry {
                tag: page_base,
                addend,
            };
            // SAFETY: `tlb_write`, `tlb_read`, and `tlb_rw` point to `self.tlb_len` writable
            // `NativeTlbEntry` slots owned exclusively by `JitEngine` for this synchronous JIT
            // call; `fast_page_write_data_rw` verified writable ownership without demoting huge
            // backing pages, no watchpoints, no `IN_CODE_CACHE`, and `!check_uninit`.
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
            if page_shift >= self.huge_tlb_shift && self.huge_tlb_shift >= 20 {
                self.try_fill_huge_write_tlb(guest_addr);
            }
        }
    }

    #[inline]
    pub(crate) fn with_shared_released<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        let had = self.shared_direct.is_active();
        if had {
            self.shared_direct.release();
        }
        let out = f(self);
        if had && !self.shared_direct.reacquire() {
            self.clear_occupied_pair(self.tlb_read, self.tlb_rw);
            self.clear_occupied_pair(self.tlb_write, self.tlb_rw);
        }
        out
    }
}
