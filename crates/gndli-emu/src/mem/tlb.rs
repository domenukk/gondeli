//! Per-mode (`NB_MMU_MODES = 16`) split read/write TLB entries and shootdown helpers for [`SoftMmu`].

use std::sync::Arc;

use gndli_core::{
    Address, AddressSpaceId, AlignedVpn, FastMap, MmuMode, NB_MMU_MODES, new_fast_map,
};

use super::{
    L1_MASK, L1_SHIFT, MemAccessFault, PAGE_MASK, PAGE_SHIFT, PAGE_SIZE, PageData, PagePerm,
    SoftMmu, VaAccess, checked_end,
};

/// Host backing pointers and access metadata for one `4 KiB` guest page, returned by
/// [`SoftMmu::resolve_wasm_tlb_page`] for populating a direct Wasm-in-Wasm software TLB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WasmTlbPage {
    /// Immutable pointer to the start of the `4 KiB` guest payload bytes.
    pub host_ptr: *const u8,
    /// Mutable pointer to the start of the `4 KiB` guest payload bytes (null when `!writable`).
    pub host_mut_ptr: *mut u8,
    /// Whether the entire page permits direct reads without trapping.
    pub readable: bool,
    /// Whether the entire page permits direct writes without breaking CoW or trapping.
    pub writable: bool,
    /// Snapshot of [`SoftMmu::tlb_epoch`] at resolution time.
    pub tlb_epoch: u64,
}

/// One entry in the direct-mapped read TLB tagged by `(space, pfn, mmu_mode)`.
///
/// When paging is disabled, `pfn == phys_pfn`. When paging is enabled, `pfn` is the
/// virtual page number (`va >> 12`) and `phys_pfn` is the backing physical page frame.
#[derive(Clone, Debug, Default)]
pub(super) struct ReadTlbEntry {
    pub(super) space: AddressSpaceId,
    pub(super) pfn: u64,
    pub(super) phys_pfn: u64,
    pub(super) mmu_mode: MmuMode,
    pub(super) valid: bool,
    pub(super) uniform_and: u8,
    pub(super) uniform_or: u8,
    pub(super) page_shift: u8,
    pub(super) page: Option<Arc<PageData>>,
}

/// One entry in the direct-mapped write TLB (never retains an `Arc<PageData>` so
/// single-owner pages mutate in place without spurious CoW copies).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct WriteTlbEntry {
    pub(super) space: AddressSpaceId,
    pub(super) pfn: u64,
    pub(super) phys_pfn: u64,
    pub(super) mmu_mode: MmuMode,
    pub(super) valid: bool,
    pub(super) uniform_and: u8,
    pub(super) uniform_or: u8,
    pub(super) page_shift: u8,
}

/// Cached `VA -> PA` translation for a paged [`super::SharedRamRegion`] page returned by
/// [`SoftMmu::lookup_shared_va_tlb`] without triggering a page-table walk or touching locks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedVaTlbHit {
    /// Translated physical `4 KiB` page frame number (`paddr >> 12`).
    pub phys_pfn: u64,
    /// Whether `VaAccess::Read` translation succeeded for this mapping.
    pub readable: bool,
    /// Whether `VaAccess::Write` translation succeeded for this mapping.
    pub writable: bool,
}

/// Pointer-free direct-mapped `VA -> PA` cache entry for paged [`super::SharedRamRegion`] pages.
///
/// Stores only guest architectural translation coordinates (never raw pointers or `Arc<PageData>`),
/// preserving [`super::SharedRamRegion`] multi-thread safety while letting both `SoftMmu` and
/// cooperative JIT direct-TLB fills skip repeated page-table walks.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct SharedVaTlbEntry {
    pub(super) space: AddressSpaceId,
    pub(super) pfn: u64,
    pub(super) phys_pfn: u64,
    pub(super) mmu_mode: MmuMode,
    pub(super) readable: bool,
    pub(super) writable: bool,
    pub(super) executable: bool,
    pub(super) valid: bool,
}

/// Auxiliary valid-bit masks, instruction-fetch (`exec`) TLB, and per-physical-page refcounts
/// so `flush_tlb_all` / `invalidate_read_tlb_page` touch only populated slots.
#[derive(Clone, Debug)]
pub(super) struct TlbMeta {
    pub(super) exec_tlb: Box<[ReadTlbEntry]>,
    pub(super) shared_va_tlb: Box<[SharedVaTlbEntry]>,
    pub(super) read_valid: Box<[u64]>,
    pub(super) write_valid: Box<[u64]>,
    pub(super) exec_valid: Box<[u64]>,
    pub(super) shared_va_valid: Box<[u64]>,
    /// Count of valid `read_tlb` + `exec_tlb` slots currently referencing `(space, phys_pfn)`.
    pub(super) read_phys_counts: FastMap<(AddressSpaceId, u64), u32>,
}

impl TlbMeta {
    pub(super) fn new(tlb_entries: usize) -> Self {
        let words = tlb_entries.div_ceil(64);
        Self {
            exec_tlb: vec![ReadTlbEntry::default(); tlb_entries].into_boxed_slice(),
            shared_va_tlb: vec![SharedVaTlbEntry::default(); tlb_entries].into_boxed_slice(),
            read_valid: vec![0u64; words].into_boxed_slice(),
            write_valid: vec![0u64; words].into_boxed_slice(),
            exec_valid: vec![0u64; words].into_boxed_slice(),
            shared_va_valid: vec![0u64; words].into_boxed_slice(),
            read_phys_counts: new_fast_map(),
        }
    }

    #[inline]
    fn inc_phys(&mut self, space: AddressSpaceId, phys_pfn: u64) {
        let c = self.read_phys_counts.entry((space, phys_pfn)).or_insert(0);
        *c = c.saturating_add(1);
    }

    #[inline]
    fn dec_phys(&mut self, space: AddressSpaceId, phys_pfn: u64) {
        if let Some(c) = self.read_phys_counts.get_mut(&(space, phys_pfn)) {
            if *c <= 1 {
                let _rem = self.read_phys_counts.remove(&(space, phys_pfn));
            } else {
                *c -= 1;
            }
        }
    }
}

impl SoftMmu {
    #[inline]
    pub(super) fn set_read_tlb(&mut self, idx: usize, entry: ReadTlbEntry) {
        debug_assert!(entry.valid);
        let (ns, np) = (entry.space, entry.phys_pfn);
        let prev = {
            let old = &mut self.read_tlb[idx];
            let was = if old.valid {
                Some((old.space, old.phys_pfn))
            } else {
                None
            };
            *old = entry;
            was
        };
        match prev {
            Some((os, op)) if os == ns && op == np => {}
            Some((os, op)) => {
                self.tlb_meta.dec_phys(os, op);
                self.tlb_meta.inc_phys(ns, np);
            }
            None => {
                self.tlb_meta.read_valid[idx >> 6] |= 1u64 << (idx & 63);
                self.tlb_meta.inc_phys(ns, np);
            }
        }
    }

    #[inline]
    pub(super) fn set_exec_tlb(&mut self, idx: usize, entry: ReadTlbEntry) {
        debug_assert!(entry.valid);
        let (ns, np) = (entry.space, entry.phys_pfn);
        let prev = {
            let old = &mut self.tlb_meta.exec_tlb[idx];
            let was = if old.valid {
                Some((old.space, old.phys_pfn))
            } else {
                None
            };
            *old = entry;
            was
        };
        match prev {
            Some((os, op)) if os == ns && op == np => {}
            Some((os, op)) => {
                self.tlb_meta.dec_phys(os, op);
                self.tlb_meta.inc_phys(ns, np);
            }
            None => {
                self.tlb_meta.exec_valid[idx >> 6] |= 1u64 << (idx & 63);
                self.tlb_meta.inc_phys(ns, np);
            }
        }
    }

    #[inline]
    pub(super) fn set_write_tlb(&mut self, idx: usize, entry: WriteTlbEntry) {
        self.write_tlb[idx] = entry;
        self.tlb_meta.write_valid[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    pub(super) fn record_shared_va_tlb(
        &mut self,
        idx: usize,
        space: AddressSpaceId,
        pfn: u64,
        phys_pfn: u64,
        mmu_mode: MmuMode,
        access: VaAccess,
    ) {
        let slot = &mut self.tlb_meta.shared_va_tlb[idx];
        let same = slot.valid
            && slot.space == space
            && slot.pfn == pfn
            && slot.phys_pfn == phys_pfn
            && slot.mmu_mode == mmu_mode;
        if !same {
            *slot = SharedVaTlbEntry {
                space,
                pfn,
                phys_pfn,
                mmu_mode,
                readable: false,
                writable: false,
                executable: false,
                valid: true,
            };
        }
        match access {
            VaAccess::Read => slot.readable = true,
            VaAccess::Write => slot.writable = true,
            VaAccess::Exec => slot.executable = true,
        }
        self.tlb_meta.shared_va_valid[idx >> 6] |= 1u64 << (idx & 63);
    }

    /// Look up cached `(phys_pfn, readable, writable)` for a [`super::SharedRamRegion`]-backed
    /// virtual page without invoking the [`super::VaTranslator`] (or return identity when paging
    /// is disabled). Returns `None` when MTE is enabled or on a translation cache miss.
    #[inline]
    #[must_use]
    pub fn lookup_shared_va_tlb(&self, space: AddressSpaceId, vpn: u64) -> Option<SharedVaTlbHit> {
        if self.mte_enabled {
            return None;
        }
        if !self.paging_enabled {
            return Some(SharedVaTlbHit {
                phys_pfn: vpn,
                readable: true,
                writable: true,
            });
        }
        let idx = self.tlb_index(space, vpn);
        let e = self.tlb_meta.shared_va_tlb[idx];
        if e.valid && e.space == space && e.pfn == vpn && e.mmu_mode == self.mmu_mode {
            Some(SharedVaTlbHit {
                phys_pfn: e.phys_pfn,
                readable: e.readable,
                writable: e.writable,
            })
        } else {
            None
        }
    }

    #[inline]
    fn clear_shared_va_slot(&mut self, idx: usize) {
        let s = &mut self.tlb_meta.shared_va_tlb[idx];
        if s.valid {
            s.valid = false;
            self.tlb_meta.shared_va_valid[idx >> 6] &= !(1u64 << (idx & 63));
        }
    }

    #[inline]
    fn clear_read_slot(&mut self, idx: usize) {
        let r = &mut self.read_tlb[idx];
        if r.valid {
            let (s, p) = (r.space, r.phys_pfn);
            r.valid = false;
            r.page = None;
            self.tlb_meta.read_valid[idx >> 6] &= !(1u64 << (idx & 63));
            self.tlb_meta.dec_phys(s, p);
        }
    }

    #[inline]
    fn clear_exec_slot(&mut self, idx: usize) {
        let e = &mut self.tlb_meta.exec_tlb[idx];
        if e.valid {
            let (s, p) = (e.space, e.phys_pfn);
            e.valid = false;
            e.page = None;
            self.tlb_meta.exec_valid[idx >> 6] &= !(1u64 << (idx & 63));
            self.tlb_meta.dec_phys(s, p);
        }
    }

    #[inline]
    fn clear_write_slot(&mut self, idx: usize) {
        let w = &mut self.write_tlb[idx];
        if w.valid {
            w.valid = false;
            self.tlb_meta.write_valid[idx >> 6] &= !(1u64 << (idx & 63));
        }
    }
    /// Return the active MMU translation/privilege mode (`0..NB_MMU_MODES`).
    #[must_use]
    pub const fn current_mmu_mode(&self) -> MmuMode {
        self.mmu_mode
    }

    /// Switch the active MMU mode **without** flushing other modes' `SoftMmu` TLB entries.
    ///
    /// Bumps [`Self::tlb_epoch`] when the mode changes so un-tagged JIT native TLBs refill
    /// cleanly on the next access.
    ///
    /// # Panics
    ///
    /// Panics if `mode.raw() as usize >= NB_MMU_MODES`.
    pub fn set_mmu_mode(&mut self, mode: MmuMode) {
        assert!(
            (mode.0 as usize) < NB_MMU_MODES,
            "invalid MmuMode {} (must be < {NB_MMU_MODES})",
            mode.0
        );
        if self.mmu_mode != mode {
            self.mmu_mode = mode;
            self.active_mmu_modes |= 1u16 << mode.0;
            let next = self.tlb_epoch.wrapping_add(1).max(1);
            self.mode_switch_bumps = self
                .mode_switch_bumps
                .wrapping_add(next.wrapping_sub(self.tlb_epoch));
            self.tlb_epoch = next;
        }
    }

    /// Invalidate every cached read/write TLB entry matching `vpn` across **all** MMU modes.
    pub fn invalidate_vpn(&mut self, vpn: AlignedVpn) {
        let pfn = vpn.pfn();
        let mask = self.tlb_mask;
        let mut modes = self.active_mmu_modes;
        while modes != 0 {
            let bit = modes.trailing_zeros() as u8;
            modes &= modes - 1;
            let mode = MmuMode(bit);
            let spaces: Vec<AddressSpaceId> = self.spaces.keys().copied().collect();
            for space in spaces {
                let idx = compute_tlb_index(space, pfn, mode, mask);
                if self.read_tlb[idx].valid
                    && self.read_tlb[idx].space == space
                    && self.read_tlb[idx].pfn == pfn
                    && self.read_tlb[idx].mmu_mode == mode
                {
                    self.clear_read_slot(idx);
                }
                if self.tlb_meta.exec_tlb[idx].valid
                    && self.tlb_meta.exec_tlb[idx].space == space
                    && self.tlb_meta.exec_tlb[idx].pfn == pfn
                    && self.tlb_meta.exec_tlb[idx].mmu_mode == mode
                {
                    self.clear_exec_slot(idx);
                }
                if self.write_tlb[idx].valid
                    && self.write_tlb[idx].space == space
                    && self.write_tlb[idx].pfn == pfn
                    && self.write_tlb[idx].mmu_mode == mode
                {
                    self.clear_write_slot(idx);
                }
                if self.tlb_meta.shared_va_tlb[idx].valid
                    && self.tlb_meta.shared_va_tlb[idx].space == space
                    && self.tlb_meta.shared_va_tlb[idx].pfn == pfn
                    && self.tlb_meta.shared_va_tlb[idx].mmu_mode == mode
                {
                    self.clear_shared_va_slot(idx);
                }
            }
            for s_idx in 0..self.shared_ram.len() {
                let space = self.shared_ram[s_idx].space;
                let idx = compute_tlb_index(space, pfn, mode, mask);
                if self.tlb_meta.shared_va_tlb[idx].valid
                    && self.tlb_meta.shared_va_tlb[idx].space == space
                    && self.tlb_meta.shared_va_tlb[idx].pfn == pfn
                    && self.tlb_meta.shared_va_tlb[idx].mmu_mode == mode
                {
                    self.clear_shared_va_slot(idx);
                }
            }
        }
        self.tlb_epoch = self.tlb_epoch.wrapping_add(1).max(1);
    }

    /// Invalidate cached read/write TLB entries matching `(mode, vpn)` while keeping all
    /// other MMU modes' entries hot.
    ///
    /// # Panics
    ///
    /// Panics if `mode.raw() as usize >= NB_MMU_MODES`.
    pub fn invalidate_vpn_in_mode(&mut self, mode: MmuMode, vpn: AlignedVpn) {
        assert!(
            (mode.0 as usize) < NB_MMU_MODES,
            "invalid MmuMode {} (must be < {NB_MMU_MODES})",
            mode.0
        );
        let pfn = vpn.pfn();
        let mask = self.tlb_mask;
        let spaces: Vec<AddressSpaceId> = self.spaces.keys().copied().collect();
        for space in spaces {
            let idx = compute_tlb_index(space, pfn, mode, mask);
            if self.read_tlb[idx].valid
                && self.read_tlb[idx].space == space
                && self.read_tlb[idx].pfn == pfn
                && self.read_tlb[idx].mmu_mode == mode
            {
                self.clear_read_slot(idx);
            }
            if self.tlb_meta.exec_tlb[idx].valid
                && self.tlb_meta.exec_tlb[idx].space == space
                && self.tlb_meta.exec_tlb[idx].pfn == pfn
                && self.tlb_meta.exec_tlb[idx].mmu_mode == mode
            {
                self.clear_exec_slot(idx);
            }
            if self.write_tlb[idx].valid
                && self.write_tlb[idx].space == space
                && self.write_tlb[idx].pfn == pfn
                && self.write_tlb[idx].mmu_mode == mode
            {
                self.clear_write_slot(idx);
            }
            if self.tlb_meta.shared_va_tlb[idx].valid
                && self.tlb_meta.shared_va_tlb[idx].space == space
                && self.tlb_meta.shared_va_tlb[idx].pfn == pfn
                && self.tlb_meta.shared_va_tlb[idx].mmu_mode == mode
            {
                self.clear_shared_va_slot(idx);
            }
        }
        for s_idx in 0..self.shared_ram.len() {
            let space = self.shared_ram[s_idx].space;
            let idx = compute_tlb_index(space, pfn, mode, mask);
            if self.tlb_meta.shared_va_tlb[idx].valid
                && self.tlb_meta.shared_va_tlb[idx].space == space
                && self.tlb_meta.shared_va_tlb[idx].pfn == pfn
                && self.tlb_meta.shared_va_tlb[idx].mmu_mode == mode
            {
                self.clear_shared_va_slot(idx);
            }
        }
        self.tlb_epoch = self.tlb_epoch.wrapping_add(1).max(1);
    }

    /// Return `true` if the read TLB currently holds a valid entry for `(space, vpn, mode)`.
    #[must_use]
    pub fn has_read_tlb_entry(
        &self,
        space: AddressSpaceId,
        vpn: AlignedVpn,
        mode: MmuMode,
    ) -> bool {
        if !mode.is_valid() {
            return false;
        }
        let pfn = vpn.pfn();
        let idx = compute_tlb_index(space, pfn, mode, self.tlb_mask);
        let r = &self.read_tlb[idx];
        r.valid && r.space == space && r.pfn == pfn && r.mmu_mode == mode
    }

    /// Return `true` if the write TLB currently holds a valid entry for `(space, vpn, mode)`.
    #[must_use]
    pub fn has_write_tlb_entry(
        &self,
        space: AddressSpaceId,
        vpn: AlignedVpn,
        mode: MmuMode,
    ) -> bool {
        if !mode.is_valid() {
            return false;
        }
        let pfn = vpn.pfn();
        let idx = compute_tlb_index(space, pfn, mode, self.tlb_mask);
        let w = &self.write_tlb[idx];
        w.valid && w.space == space && w.pfn == pfn && w.mmu_mode == mode
    }

    /// Resolve raw host pointers for `4 KiB` virtual page `vpn` in `space` for a Wasm-in-Wasm
    /// direct software TLB without ever breaking copy-on-write sharing or mutating page-table
    /// accessed/dirty bits.
    ///
    /// - Returns `None` when MTE checking is enabled or `vpn` exceeds `u64::MAX >> 12`.
    /// - When `require_write` is `false`, delegates to [`Self::fast_page_read`] without touching
    ///   `read_tlb` or `dirty_log` and returns `host_mut_ptr = null`, `writable = false`.
    /// - When `require_write` is `true`, rejects `check_uninit`, non-writable/watchpointed/code
    ///   pages, pages not yet recorded in an active [`super::DirtyLog`], and any shared
    ///   `L1Chunk` or `PageData` (dropping only `SoftMmu`'s own `read_tlb`/`exec_tlb` references
    ///   when the `L1Chunk` is already unique). Callers should invoke this *after*
    ///   [`Self::write_bytes`] on a store miss so CoW and dirty-logging have already fired, and
    ///   invalidate cached entries whenever [`Self::tlb_epoch`] changes.
    pub fn resolve_wasm_tlb_page(
        &mut self,
        space: AddressSpaceId,
        vpn: u64,
        require_write: bool,
    ) -> Option<WasmTlbPage> {
        if self.mte_enabled || vpn > (u64::MAX >> PAGE_SHIFT) {
            return None;
        }
        if !require_write {
            let hit = self.fast_page_read_data_rw(space, vpn)?;
            return Some(WasmTlbPage {
                host_ptr: hit.data.as_ptr(),
                host_mut_ptr: core::ptr::null_mut(),
                readable: true,
                writable: false,
                tlb_epoch: self.tlb_epoch,
            });
        }
        if self.check_uninit {
            return None;
        }
        let (phys_pfn, va_readable) = if !self.paging_enabled {
            (vpn, true)
        } else {
            let idx = self.tlb_index(space, vpn);
            let mode = self.mmu_mode;
            let va = Address::new(space, vpn << PAGE_SHIFT);
            let w = self.write_tlb[idx];
            let ppfn = if w.valid && w.space == space && w.pfn == vpn && w.mmu_mode == mode {
                w.phys_pfn
            } else {
                match self.translate_va_ro(va, VaAccess::Write, true) {
                    Ok(tr) if tr.writable => tr.paddr >> PAGE_SHIFT,
                    Ok(_ro) => return None,
                    Err(_fault) => return None,
                }
            };
            let r = &self.read_tlb[idx];
            let readable = if r.valid
                && r.space == space
                && r.pfn == vpn
                && r.mmu_mode == mode
                && r.phys_pfn == ppfn
            {
                true
            } else {
                match self.translate_va_ro(va, VaAccess::Read, true) {
                    Ok(rtr) => (rtr.paddr >> PAGE_SHIFT) == ppfn,
                    Err(_fault) => false,
                }
            };
            (ppfn, readable)
        };
        if self.pfn_overlaps_shared_ram(space, phys_pfn) {
            return None;
        }
        let req = (PagePerm::MAP | PagePerm::WRITE).bits();
        let slow = (PagePerm::WRITE_WATCH | PagePerm::IN_CODE_CACHE).bits();
        let read_req = self.read_req_bits();
        let l1 = phys_pfn >> L1_SHIFT;
        let l2 = (phys_pfn & L1_MASK) as usize;
        let h = l2 >> 9;
        let sub = l2 & (super::HUGE_SUBPAGES - 1);
        let (also_readable, need_read_inv, is_huge_direct) = {
            let chunk_arc = self.spaces.get(&space)?.chunks.get(&l1)?;
            let view = chunk_arc.page_view(l2)?;
            if (view.and & req) != req || (view.or & slow) != 0 {
                return None;
            }
            if self.dirty_log.active && !self.dirty_log.contains(space, phys_pfn) {
                return None;
            }
            if Arc::strong_count(chunk_arc) != 1 || Arc::weak_count(chunk_arc) != 0 {
                return None;
            }
            let readable = va_readable
                && (view.and & read_req) == read_req
                && (view.or & PagePerm::READ_WATCH.bits()) == 0;
            if let Some(page_arc) = chunk_arc.pages[l2].as_ref() {
                (readable, Arc::strong_count(page_arc) > 1, false)
            } else {
                match &chunk_arc.halves[h] {
                    super::HugeHalf::Alloc(hb)
                        if Arc::strong_count(hb) == 1 && Arc::weak_count(hb) == 0 =>
                    {
                        (readable, false, true)
                    }
                    _ => return None,
                }
            }
        };
        if need_read_inv {
            self.invalidate_read_tlb_page(space, phys_pfn);
        }
        let chunk_arc = self.spaces.get_mut(&space)?.chunks.get_mut(&l1)?;
        let chunk = Arc::get_mut(chunk_arc)?;
        let ptr = if is_huge_direct {
            let super::HugeHalf::Alloc(ref mut hb_arc) = chunk.halves[h] else {
                return None;
            };
            let hb = Arc::get_mut(hb_arc)?;
            // The Wasm JIT stores through this pointer, so record the sub-page as written for
            // `non_zero_mapped_pfns_in_space` / snapshot encoders.
            hb.mark_written(sub);
            hb.subpage_mut(sub).as_mut_ptr()
        } else {
            let page_arc = chunk.pages[l2].as_mut()?;
            Arc::get_mut(page_arc)?.data.as_mut_ptr()
        };
        Some(WasmTlbPage {
            host_ptr: ptr.cast_const(),
            host_mut_ptr: ptr,
            readable: also_readable,
            writable: true,
            tlb_epoch: self.tlb_epoch,
        })
    }

    /// Flush only the write TLB and bump [`Self::tlb_epoch`].
    pub fn flush_write_tlb(&mut self) {
        for (wi, word) in self.tlb_meta.write_valid.iter_mut().enumerate() {
            let mut bits = *word;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                self.write_tlb[(wi << 6) | b].valid = false;
            }
            *word = 0;
        }
        for (wi, word) in self.tlb_meta.shared_va_valid.iter().enumerate() {
            let mut bits = *word;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                self.tlb_meta.shared_va_tlb[(wi << 6) | b].writable = false;
            }
        }
        self.tlb_epoch = self.tlb_epoch.wrapping_add(1).max(1);
    }

    /// Flush read, exec, and write TLBs across all MMU modes and bump [`Self::tlb_epoch`].
    pub fn flush_tlb_all(&mut self) {
        for (wi, word) in self.tlb_meta.read_valid.iter_mut().enumerate() {
            let mut bits = *word;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let e = &mut self.read_tlb[(wi << 6) | b];
                e.valid = false;
                e.page = None;
            }
            *word = 0;
        }
        for (wi, word) in self.tlb_meta.exec_valid.iter_mut().enumerate() {
            let mut bits = *word;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let e = &mut self.tlb_meta.exec_tlb[(wi << 6) | b];
                e.valid = false;
                e.page = None;
            }
            *word = 0;
        }
        for (wi, word) in self.tlb_meta.write_valid.iter_mut().enumerate() {
            let mut bits = *word;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                self.write_tlb[(wi << 6) | b].valid = false;
            }
            *word = 0;
        }
        for (wi, word) in self.tlb_meta.shared_va_valid.iter_mut().enumerate() {
            let mut bits = *word;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                self.tlb_meta.shared_va_tlb[(wi << 6) | b].valid = false;
            }
            *word = 0;
        }
        self.tlb_meta.read_phys_counts.clear();
        self.has_paged_tlb = false;
        self.active_mmu_modes = 1u16 << self.mmu_mode.0;
        self.tlb_epoch = self.tlb_epoch.wrapping_add(1).max(1);
    }

    #[inline]
    pub(super) fn tlb_index(&self, space: AddressSpaceId, pfn: u64) -> usize {
        compute_tlb_index(space, pfn, self.mmu_mode, self.tlb_mask)
    }

    #[inline]
    pub(super) fn invalidate_read_tlb_page(&mut self, space: AddressSpaceId, phys_pfn: u64) {
        let mut remaining = match self
            .tlb_meta
            .read_phys_counts
            .get(&(space, phys_pfn))
            .copied()
        {
            Some(c) if c > 0 => c,
            _ => return,
        };
        if !self.has_paged_tlb {
            let mask = self.tlb_mask;
            let mut modes = self.active_mmu_modes;
            while modes != 0 && remaining > 0 {
                let bit = modes.trailing_zeros() as u8;
                modes &= modes - 1;
                let mode = MmuMode(bit);
                let idx = compute_tlb_index(space, phys_pfn, mode, mask);
                if self.read_tlb[idx].valid
                    && self.read_tlb[idx].space == space
                    && self.read_tlb[idx].pfn == phys_pfn
                    && self.read_tlb[idx].mmu_mode == mode
                {
                    self.clear_read_slot(idx);
                    remaining -= 1;
                }
                if remaining > 0
                    && self.tlb_meta.exec_tlb[idx].valid
                    && self.tlb_meta.exec_tlb[idx].space == space
                    && self.tlb_meta.exec_tlb[idx].pfn == phys_pfn
                    && self.tlb_meta.exec_tlb[idx].mmu_mode == mode
                {
                    self.clear_exec_slot(idx);
                    remaining -= 1;
                }
            }
            return;
        }
        let words = self.tlb_meta.read_valid.len();
        for wi in 0..words {
            let mut bits = self.tlb_meta.read_valid[wi];
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let idx = (wi << 6) | b;
                let e = &self.read_tlb[idx];
                if e.valid && e.space == space && e.phys_pfn == phys_pfn {
                    self.clear_read_slot(idx);
                    remaining -= 1;
                    if remaining == 0 {
                        return;
                    }
                }
            }
        }
        for wi in 0..words {
            let mut ebits = self.tlb_meta.exec_valid[wi];
            while ebits != 0 {
                let b = ebits.trailing_zeros() as usize;
                ebits &= ebits - 1;
                let idx = (wi << 6) | b;
                let e = &self.tlb_meta.exec_tlb[idx];
                if e.valid && e.space == space && e.phys_pfn == phys_pfn {
                    self.clear_exec_slot(idx);
                    remaining -= 1;
                    if remaining == 0 {
                        return;
                    }
                }
            }
        }
    }

    #[inline]
    pub(super) fn invalidate_tlb_page(&mut self, space: AddressSpaceId, phys_pfn: u64) {
        self.invalidate_read_tlb_page(space, phys_pfn);
        if !self.has_paged_tlb {
            let mask = self.tlb_mask;
            let mut modes = self.active_mmu_modes;
            while modes != 0 {
                let bit = modes.trailing_zeros() as u8;
                modes &= modes - 1;
                let mode = MmuMode(bit);
                let idx = compute_tlb_index(space, phys_pfn, mode, mask);
                if self.write_tlb[idx].valid
                    && self.write_tlb[idx].space == space
                    && self.write_tlb[idx].pfn == phys_pfn
                    && self.write_tlb[idx].mmu_mode == mode
                {
                    self.clear_write_slot(idx);
                }
            }
            return;
        }
        let words = self.tlb_meta.write_valid.len();
        for wi in 0..words {
            let mut bits = self.tlb_meta.write_valid[wi];
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let idx = (wi << 6) | b;
                let w = &self.write_tlb[idx];
                if w.valid && w.space == space && w.phys_pfn == phys_pfn {
                    self.clear_write_slot(idx);
                }
            }
        }
    }

    fn mark_code_phys_range(
        &mut self,
        space: AddressSpaceId,
        start_pa: u64,
        end_pa: u64,
        newly_marked_page: &mut bool,
    ) -> Result<(), MemAccessFault> {
        if !self.shared_ram.is_empty()
            && self.span_overlaps_shared_ram(space, start_pa, end_pa - start_pa)
        {
            self.mark_code_phys_shared(space, start_pa, end_pa, newly_marked_page)?;
            return Ok(());
        }
        self.mark_code_phys_private(space, start_pa, end_pa, newly_marked_page);
        Ok(())
    }

    pub(super) fn mark_code_phys_private(
        &mut self,
        space: AddressSpaceId,
        start_pa: u64,
        end_pa: u64,
        newly_marked_page: &mut bool,
    ) {
        let bit = PagePerm::IN_CODE_CACHE.bits();
        let mut cursor = start_pa;
        while cursor < end_pa {
            let pfn = cursor >> PAGE_SHIFT;
            let off = (cursor & PAGE_MASK) as usize;
            let count = ((end_pa - cursor) as usize).min(PAGE_SIZE - off);
            let state = self
                .spaces
                .get(&space)
                .and_then(|s| s.get_page_view(pfn))
                .map(|view| {
                    let done = (view.and & bit) != 0
                        || ((view.or & bit) != 0
                            && view.perm[off..off + count].iter().all(|&p| (p & bit) != 0));
                    (done, (view.or & bit) == 0)
                });
            if let Some((false, was_clean)) = state {
                let l1 = pfn >> L1_SHIFT;
                let l2 = (pfn & L1_MASK) as usize;
                let marked_huge = !self.dirty_log.active
                    && self
                        .spaces
                        .get_mut(&space)
                        .and_then(|sm| sm.chunks.get_mut(&l1))
                        .is_some_and(|chunk_arc| {
                            Arc::make_mut(chunk_arc).try_mark_code_huge(l2, off, count)
                        });
                if !marked_huge {
                    // `IN_CODE_CACHE` is host-side JIT/SMC metadata rather than guest memory state,
                    // so skip `dirty_log` recording while retaining CoW isolation and TLB coherence.
                    self.mutate_page_unlogged(space, pfn, |page, and, or| {
                        for slot in &mut page.perm[off..off + count] {
                            *slot |= bit;
                        }
                        *or |= bit;
                        if count == PAGE_SIZE {
                            *and |= bit;
                        }
                    });
                }
                if was_clean {
                    *newly_marked_page = true;
                }
            }
            cursor += count as u64;
        }
    }

    /// Set [`PagePerm::IN_CODE_CACHE`] on `[addr, addr + len)` for SMC tracking and flush
    /// the write TLB when any physical page newly transitions `0 -> 1` for the bit.
    ///
    /// Does not record the page in [`super::DirtyLog`] because `IN_CODE_CACHE` is host-side
    /// translation metadata rather than guest memory state; subsequent guest writes, remaps,
    /// unmaps, `protect_range`, or `clear_space` still log and restore the page with
    /// `touched_code_page == true`.
    ///
    /// When `paging_enabled` is `true`, each spanned virtual page is translated to its
    /// physical page via the exec TLB / [`Self::translate_va`] so `IN_CODE_CACHE` sits on
    /// the backing physical PFN for non-identity-mapped code pages.
    pub fn mark_code_range(&mut self, addr: Address, len: u64) -> Result<(), MemAccessFault> {
        if len == 0 {
            return Ok(());
        }
        let start_off = if self.mte_enabled {
            super::mte_strip_tag(addr.offset)
        } else {
            addr.offset
        };
        let addr = Address::new(addr.space, start_off);
        let end = checked_end(addr, len)?;
        let mut newly_marked_page = false;
        if !self.paging_enabled {
            self.mark_code_phys_range(addr.space, addr.offset, end, &mut newly_marked_page)?;
        } else if (addr.offset >> PAGE_SHIFT) == ((end - 1) >> PAGE_SHIFT) {
            let page_off = addr.offset & PAGE_MASK;
            let vpn = addr.offset >> PAGE_SHIFT;
            let idx = self.tlb_index(addr.space, vpn);
            let pa = if self.tlb_meta.exec_tlb[idx].valid
                && self.tlb_meta.exec_tlb[idx].space == addr.space
                && self.tlb_meta.exec_tlb[idx].pfn == vpn
                && self.tlb_meta.exec_tlb[idx].mmu_mode == self.mmu_mode
            {
                (self.tlb_meta.exec_tlb[idx].phys_pfn << PAGE_SHIFT) | page_off
            } else {
                self.translate_va(addr, VaAccess::Exec)?.paddr
            };
            let pa_end = checked_end(Address::new(addr.space, pa), len)?;
            self.mark_code_phys_range(addr.space, pa, pa_end, &mut newly_marked_page)?;
        } else {
            // Translate all spanned pages up front so a fault leaves page perms untouched.
            let mut ranges = Vec::new();
            let mut cursor = addr.offset;
            let mode = self.mmu_mode;
            while cursor < end {
                let page_off = cursor & PAGE_MASK;
                let count = (end - cursor).min((PAGE_SIZE as u64) - page_off);
                let vpn = cursor >> PAGE_SHIFT;
                let idx = self.tlb_index(addr.space, vpn);
                let pa = if self.tlb_meta.exec_tlb[idx].valid
                    && self.tlb_meta.exec_tlb[idx].space == addr.space
                    && self.tlb_meta.exec_tlb[idx].pfn == vpn
                    && self.tlb_meta.exec_tlb[idx].mmu_mode == mode
                {
                    (self.tlb_meta.exec_tlb[idx].phys_pfn << PAGE_SHIFT) | page_off
                } else {
                    self.translate_va(Address::new(addr.space, cursor), VaAccess::Exec)?
                        .paddr
                };
                ranges.push((pa, checked_end(Address::new(addr.space, pa), count)?));
                cursor += count;
            }
            for (pa, pa_end) in ranges {
                self.mark_code_phys_range(addr.space, pa, pa_end, &mut newly_marked_page)?;
            }
        }
        // Only flush the write TLB when a physical page transitions `0 -> 1` for `IN_CODE_CACHE`;
        // once `uniform_or & IN_CODE_CACHE != 0`, `fast_page_write` and `write_bytes` already
        // exclude the entire physical page from all write TLBs (including aliased VAs).
        if newly_marked_page {
            self.flush_write_tlb();
        }
        Ok(())
    }

    /// Clear [`PagePerm::IN_CODE_CACHE`] on `[addr, addr + len)` when no live JIT block covers
    /// those bytes (no-op under live paging to protect aliased virtual code mappings).
    pub fn clear_code_range(&mut self, addr: Address, len: u64) -> Result<(), MemAccessFault> {
        if len == 0 || self.paging_enabled {
            return Ok(());
        }
        let end = checked_end(addr, len)?;
        let bit = PagePerm::IN_CODE_CACHE.bits();
        let mut cursor = addr.offset;
        while cursor < end {
            let pfn = cursor >> PAGE_SHIFT;
            let off = (cursor & PAGE_MASK) as usize;
            let count = ((end - cursor) as usize).min(PAGE_SIZE - off);
            let has_any = self
                .spaces
                .get(&addr.space)
                .and_then(|s| s.get_page_view(pfn))
                .is_some_and(|view| {
                    (view.or & bit) != 0
                        && view.perm[off..off + count].iter().any(|&p| (p & bit) != 0)
                });
            if has_any {
                if self.dirty_log.active {
                    self.dirty_log.evicted_code_page = true;
                }
                self.for_each_page_span(
                    addr.space,
                    cursor,
                    cursor + count as u64,
                    false,
                    |page, o, c| {
                        for slot in &mut page.perm[o..o + c] {
                            *slot &= !bit;
                        }
                    },
                );
            }
            cursor += count as u64;
        }
        Ok(())
    }

    /// Clear [`PagePerm::IN_CODE_CACHE`] on a single private physical `4 KiB` page once no live
    /// compiled JIT block in any `MmuMode` references it (safe under live paging). Skips shared
    /// RAM pages because peer cores may still hold compiled code backed by those pages.
    pub fn clear_code_phys_page(&mut self, space: AddressSpaceId, phys_pfn: u64) {
        if self.pfn_overlaps_shared_ram(space, phys_pfn) {
            return;
        }
        let bit = PagePerm::IN_CODE_CACHE.bits();
        let has_code = self
            .spaces
            .get(&space)
            .and_then(|s| s.get_page_view(phys_pfn))
            .is_some_and(|view| (view.or & bit) != 0);
        if !has_code {
            return;
        }
        if self.dirty_log.active {
            self.dirty_log.evicted_code_page = true;
        } else {
            let l1 = phys_pfn >> L1_SHIFT;
            let l2 = (phys_pfn & L1_MASK) as usize;
            if self
                .spaces
                .get_mut(&space)
                .and_then(|sm| sm.chunks.get_mut(&l1))
                .is_some_and(|chunk_arc| Arc::make_mut(chunk_arc).try_clear_code_huge(l2))
            {
                return;
            }
        }
        self.mutate_page(space, phys_pfn, false, |page, and, or| {
            for slot in &mut page.perm {
                *slot &= !bit;
            }
            *and &= !bit;
            *or &= !bit;
        });
    }

    /// Clear [`PagePerm::IN_CODE_CACHE`] on every physical page in `space` (safe immediately after
    /// a full JIT code-cache flush when no compiled blocks remain and neither `mark_executed_code`
    /// nor `stop_on_smc` is active).
    ///
    /// Leaves pages without `IN_CODE_CACHE` untouched (no spurious CoW copies) and reuses
    /// `mutate_page` so `read_tlb`/`exec_tlb` refs, `dirty_log`, summary masks, and the highest
    /// page (`u64::MAX >> 12`, avoiding exclusive-end saturation) all stay exact.
    pub fn clear_all_code_bits(&mut self, space: AddressSpaceId) {
        let bit = PagePerm::IN_CODE_CACHE.bits();
        let Some(sm) = self.spaces.get(&space) else {
            return;
        };
        let mut dirty_pfns: Vec<u64> = Vec::new();
        for (&l1, chunk) in &sm.chunks {
            for (l2, &or) in chunk.uniform_or.iter().enumerate() {
                if (or & bit) != 0 {
                    dirty_pfns.push((l1 << super::L1_SHIFT) | (l2 as u64));
                }
            }
        }
        if dirty_pfns.is_empty() {
            return;
        }
        if self.dirty_log.active {
            self.dirty_log.evicted_code_page = true;
        }
        dirty_pfns.sort_unstable();
        for pfn in dirty_pfns {
            self.mutate_page(space, pfn, false, |page, and, or| {
                for slot in &mut page.perm {
                    *slot &= !bit;
                }
                *and &= !bit;
                *or &= !bit;
            });
        }
    }
}

#[inline]
const fn compute_tlb_index(space: AddressSpaceId, pfn: u64, mode: MmuMode, mask: usize) -> usize {
    let mixed = pfn
        ^ (space.0 as u64).wrapping_mul(0x9e37_79b9)
        ^ (mode.0 as u64).wrapping_mul(0x517c_c1b7);
    (mixed as usize) & mask
}
