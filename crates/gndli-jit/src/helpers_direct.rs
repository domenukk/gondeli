// SPDX-License-Identifier: MIT OR Apache-2.0
//! Cooperative direct-RAM TLB leases and optional direct MMIO hook for native JIT slices.

use std::ptr;

use gndli_core::AddressSpaceId;
use gndli_emu::{SharedDirectPage, SharedRamDirectGuard, SharedRamRegion, SoftMmu};

use crate::abi::{GUEST_PAGE_TAG_MASK, NativeTlbEntry};
use crate::helpers::JitHostState;

/// Optional synchronous callback servicing single-scalar, non-straddling MMIO accesses directly
/// from JIT memory helpers without exiting back to the outer chip loop.
///
/// Implementations must return `None` / `false` whenever the access should fall back to the full
/// watchpoint exit path (for example, user watchpoints, straddling accesses, VirtIO notify,
/// guarded-level checks, or peripherals requiring immediate IRQ/privilege re-evaluation).
/// `try_read` executes while cooperative `SharedRamRegion` direct guards may be held and must not
/// synchronously acquire blocking `SharedRamRegion` locks on the same thread; `try_write` runs
/// with direct guards released so DMA-triggering register writes may safely access shared RAM.
pub trait JitMmioHook {
    /// Attempt to read `size` (`1 | 2 | 4 | 8`) little-endian bytes from physical MMIO `addr`.
    fn try_read(&mut self, addr: u64, size: u32) -> Option<u64>;

    /// Attempt to write `size` (`1 | 2 | 4 | 8`) little-endian bytes from `value` to physical MMIO `addr`.
    fn try_write(&mut self, addr: u64, value: u64, size: u32) -> bool;
}

/// Snapshot attached [`SharedRamRegion`] handles when cooperative direct TLB mapping is eligible.
pub(crate) fn collect_shared_slots(mmu: &SoftMmu, eligible: bool) -> Vec<SharedRegionSlot> {
    if !eligible
        || !cfg!(target_endian = "little")
        || !mmu.has_shared_ram()
        || mmu.paging_enabled()
        || mmu.mte_enabled()
        || mmu.check_uninit()
    {
        return Vec::new();
    }
    mmu.shared_ram_regions()
        .iter()
        .map(|att| SharedRegionSlot {
            space: att.space,
            base: att.base,
            end: att.end,
            region: att.region.clone(),
        })
        .collect()
}

/// Owned handle for one attached [`SharedRamRegion`] snapshot taken before entering JIT code.
#[derive(Clone, Debug)]
pub(crate) struct SharedRegionSlot {
    pub(crate) space: AddressSpaceId,
    pub(crate) base: u64,
    pub(crate) end: u64,
    pub(crate) region: SharedRamRegion,
}

/// Cooperative non-blocking exclusive direct-access guards held across one `invoke_jit_entry` call.
pub(crate) struct SharedDirectState<'r> {
    slots: &'r [SharedRegionSlot],
    guards: Vec<SharedRamDirectGuard<'r>>,
    data_version: u64,
    pub(crate) tlb_populated: bool,
    disabled: bool,
}

impl<'r> SharedDirectState<'r> {
    /// Create an initially unacquired state bound to `slots` (acquired lazily before JIT entry).
    pub(crate) fn new_lazy(slots: &'r [SharedRegionSlot]) -> Self {
        Self {
            slots,
            guards: Vec::new(),
            data_version: 0,
            tlb_populated: false,
            disabled: slots.is_empty() || !cfg!(target_endian = "little"),
        }
    }

    /// Ensure direct guards are currently held. Returns `false` if contention or a structural
    /// `data_version` change occurred since the previous acquisition (caller must flush TLB).
    #[inline]
    pub(crate) fn ensure_acquired(&mut self) -> bool {
        if self.disabled || !self.guards.is_empty() {
            return true;
        }
        self.reacquire()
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
        for (slot, guard) in self.slots.iter().zip(self.guards.iter()) {
            if slot.space.0 == space.0 && guest_addr >= slot.base && guest_addr < slot.end {
                return guard.page_ptr(guest_addr - slot.base, false);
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

    /// Re-acquire all guards after a slow-path call. Returns `false` if contention or a structural
    /// `data_version` change occurred, signaling the caller to invalidate occupied JIT TLB entries.
    #[inline]
    pub(crate) fn reacquire(&mut self) -> bool {
        if self.disabled {
            return true;
        }
        let mut new_version = 0u64;
        for slot in self.slots {
            let Some(guard) = slot.region.try_lock_direct() else {
                self.guards.clear();
                self.disabled = true;
                return false;
            };
            new_version = new_version.wrapping_add(slot.region.data_version());
            self.guards.push(guard);
        }
        if new_version != self.data_version {
            let had = self.tlb_populated;
            self.data_version = new_version;
            if had {
                self.tlb_populated = false;
                return false;
            }
        }
        true
    }
}

impl JitHostState<'_, '_, '_> {
    #[inline]
    pub(crate) fn try_shared_load_and_fill(
        &mut self,
        guest_addr: u64,
        page_off: usize,
        sz: usize,
    ) -> Option<u64> {
        let page = self.shared_direct.lookup(self.default_space, guest_addr)?;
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
        let pfn = guest_addr >> 12;
        self.install_read_entry(page_base, pfn, page.host_data.addr(), page.writable);
        self.shared_direct.tlb_populated = true;
        Some(u64::from_le_bytes(buf))
    }

    #[inline]
    pub(crate) fn try_shared_store_and_fill(&mut self, guest_addr: u64, bytes: &[u8]) -> bool {
        if !self.allow_tlb || self.tlb_write.is_null() || self.tlb_len == 0 || bytes.is_empty() {
            return false;
        }
        let page_off = (guest_addr & (4_096 - 1)) as usize;
        if page_off + bytes.len() > 4_096 {
            return false;
        }
        let Some(page) = self.shared_direct.lookup(self.default_space, guest_addr) else {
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
        let page_base = guest_addr & GUEST_PAGE_TAG_MASK;
        let pfn = guest_addr >> 12;
        let addend = page.host_data.addr().wrapping_sub(page_base as usize);
        let idx = (pfn as usize) & (self.tlb_len - 1);
        let entry = NativeTlbEntry {
            tag: page_base,
            addend,
        };
        // SAFETY: `tlb_write`/`tlb_read`/`tlb_rw` point to `self.tlb_len` exclusively owned slots.
        unsafe {
            ptr::write(self.tlb_write.add(idx), entry);
            if page.readable {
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
        true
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
