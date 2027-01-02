// SPDX-License-Identifier: MIT OR Apache-2.0
//! Per-engine inline native TLB and `BitExact` shadow-page TLB storage split from `helpers.rs`
//! to keep every source module strictly under `1,200` LOC.

#![cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]

use std::ptr;
use std::sync::Arc;

use gndli_emu::{BitExactPageSlot, ShadowState};

use crate::abi::{
    DEFAULT_HUGE_TLB_ENTRIES, DEFAULT_TLB_ENTRIES, HUGE_PAGE_SHIFT, NativeTlbEntry,
    SHADOW_TLB_ENTRIES,
};

/// Maximum number of resident per-`MmuMode` split TLB banks.
const MAX_TLB_BANKS: usize = 2;

const _: () = {
    assert!(
        MAX_TLB_BANKS
            * 3
            * (DEFAULT_TLB_ENTRIES + DEFAULT_HUGE_TLB_ENTRIES)
            * core::mem::size_of::<NativeTlbEntry>()
            <= 256 * 1024
    );
    assert!(DEFAULT_HUGE_TLB_ENTRIES.is_power_of_two());
};

struct TlbBank {
    read: Box<[NativeTlbEntry]>,
    write: Box<[NativeTlbEntry]>,
    read_write: Box<[NativeTlbEntry]>,
    /// Bitmask superset of all slot indices holding a non-`INVALID` entry in any of the three
    /// `4 KiB` tables, enabling `O(live)` clears on `tlb_epoch` bumps and paged CoW invalidations.
    occ: Box<[u64]>,
    huge_read: Box<[NativeTlbEntry]>,
    huge_write: Box<[NativeTlbEntry]>,
    huge_read_write: Box<[NativeTlbEntry]>,
    /// Bitmask superset of all populated hugepage TLB slot indices (`O(live)` clears).
    huge_occ: Box<[u64]>,
    instance_id: u64,
    epoch: u64,
    mmu_mode: u8,
    last_used: u64,
}

impl TlbBank {
    fn new(
        len: usize,
        huge_len: usize,
        instance_id: u64,
        epoch: u64,
        mmu_mode: u8,
        last_used: u64,
    ) -> Self {
        Self {
            read: vec![NativeTlbEntry::INVALID; len].into_boxed_slice(),
            write: vec![NativeTlbEntry::INVALID; len].into_boxed_slice(),
            read_write: vec![NativeTlbEntry::INVALID; len].into_boxed_slice(),
            occ: vec![0u64; len.div_ceil(64)].into_boxed_slice(),
            huge_read: vec![NativeTlbEntry::INVALID; huge_len].into_boxed_slice(),
            huge_write: vec![NativeTlbEntry::INVALID; huge_len].into_boxed_slice(),
            huge_read_write: vec![NativeTlbEntry::INVALID; huge_len].into_boxed_slice(),
            huge_occ: vec![0u64; huge_len.div_ceil(64)].into_boxed_slice(),
            instance_id,
            epoch,
            mmu_mode,
            last_used,
        }
    }

    fn clear_entries(&mut self) {
        for (w, word) in self.occ.iter_mut().enumerate() {
            let mut bits = *word;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let idx = (w << 6) | bit;
                self.read[idx] = NativeTlbEntry::INVALID;
                self.write[idx] = NativeTlbEntry::INVALID;
                self.read_write[idx] = NativeTlbEntry::INVALID;
            }
            *word = 0;
        }
        self.clear_huge_entries();
    }

    fn clear_huge_entries(&mut self) {
        for (w, word) in self.huge_occ.iter_mut().enumerate() {
            let mut bits = *word;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let idx = (w << 6) | bit;
                self.huge_read[idx] = NativeTlbEntry::INVALID;
                self.huge_write[idx] = NativeTlbEntry::INVALID;
                self.huge_read_write[idx] = NativeTlbEntry::INVALID;
            }
            *word = 0;
        }
    }
}

/// Raw pointers and geometry for the active [`NativeTlb`] bank during a synchronous JIT call.
pub(crate) struct TlbRawParts {
    pub(crate) read: *mut NativeTlbEntry,
    pub(crate) write: *mut NativeTlbEntry,
    pub(crate) rw: *mut NativeTlbEntry,
    pub(crate) occ: *mut u64,
    pub(crate) len: usize,
    pub(crate) mask: u64,
    pub(crate) huge_read: *mut NativeTlbEntry,
    pub(crate) huge_write: *mut NativeTlbEntry,
    pub(crate) huge_rw: *mut NativeTlbEntry,
    pub(crate) huge_occ: *mut u64,
    pub(crate) huge_len: usize,
    pub(crate) huge_mask: u64,
    pub(crate) huge_shift: u8,
}

/// Owned split direct-mapped native inline TLB partitioned across up to [`MAX_TLB_BANKS`]
/// active `MmuMode`s (each holding `4 KiB` and `2 MiB`/`1 MiB` hugepage read, write, and combined
/// read+write tables) so privilege-level switches (`EL0 <-> EL1 <-> EL2`, `U <-> S`, `CPL3 <-> CPL0`)
/// keep sibling banks warm.
pub(crate) struct NativeTlb {
    banks: Vec<TlbBank>,
    entries: usize,
    huge_entries: usize,
    huge_shift: u8,
    active: usize,
    tick: u64,
}

impl core::fmt::Debug for NativeTlb {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("NativeTlb")
            .field("entries", &self.entries)
            .field("banks", &self.banks.len())
            .field("active", &self.active)
            .finish()
    }
}

impl Default for NativeTlb {
    fn default() -> Self {
        Self::new(DEFAULT_TLB_ENTRIES)
    }
}

impl NativeTlb {
    /// Creates an empty partitioned split TLB with `entries` `4 KiB` slots and
    /// [`DEFAULT_HUGE_TLB_ENTRIES`] hugepage slots per table (power of two).
    pub(crate) fn new(entries: usize) -> Self {
        let len = entries.max(1).next_power_of_two();
        let huge_len = DEFAULT_HUGE_TLB_ENTRIES.max(1).next_power_of_two();
        Self {
            banks: vec![TlbBank::new(len, huge_len, 0, u64::MAX, u8::MAX, 0)],
            entries: len,
            huge_entries: huge_len,
            huge_shift: HUGE_PAGE_SHIFT as u8,
            active: 0,
            tick: 1,
        }
    }

    /// Configures the inline hugepage TLB granularity (`21` for `2 MiB`, `20` for ARM32 `1 MiB`
    /// sections), clearing hugepage entries whenever the active shift changes.
    pub(crate) fn set_huge_shift(&mut self, shift: u8) {
        let clamped = if shift == 20 {
            20
        } else {
            HUGE_PAGE_SHIFT as u8
        };
        if self.huge_shift != clamped {
            self.huge_shift = clamped;
            for bank in &mut self.banks {
                bank.clear_huge_entries();
            }
        }
    }

    /// Lazily invalidates every resident `MmuMode` bank without eagerly zeroing dormant banks.
    pub(crate) fn invalidate_all(&mut self) {
        for bank in &mut self.banks {
            bank.instance_id = 0;
            bank.epoch = u64::MAX;
        }
    }

    /// Invalidates both `4 KiB` and hugepage TLB slots overlapping `[start, start + len)` across
    /// all valid banks in `O(spanned_pages)`.
    pub(crate) fn invalidate_range(&mut self, start: u64, len: u64) {
        let n = self.entries;
        if len == 0 || n == 0 {
            return;
        }
        let end = start.saturating_add(len).saturating_sub(1);
        let first_pfn = start >> 12;
        let last_pfn = end >> 12;
        let full = last_pfn.saturating_sub(first_pfn).saturating_add(1) >= n as u64;
        let mask = n - 1;
        let hn = self.huge_entries;
        let hshift = u32::from(self.huge_shift);
        let first_hfn = start >> hshift;
        let last_hfn = end >> hshift;
        let hfull = hn == 0 || last_hfn.saturating_sub(first_hfn).saturating_add(1) >= hn as u64;
        let hmask = hn.saturating_sub(1);
        for bank in &mut self.banks {
            if bank.instance_id == 0 {
                continue;
            }
            if full {
                bank.instance_id = 0;
                bank.epoch = u64::MAX;
                continue;
            }
            for pfn in first_pfn..=last_pfn {
                let idx = (pfn as usize) & mask;
                bank.read[idx] = NativeTlbEntry::INVALID;
                bank.write[idx] = NativeTlbEntry::INVALID;
                bank.read_write[idx] = NativeTlbEntry::INVALID;
                bank.occ[idx >> 6] &= !(1u64 << (idx & 63));
            }
            if hfull {
                bank.clear_huge_entries();
            } else {
                for hfn in first_hfn..=last_hfn {
                    let hidx = (hfn as usize) & hmask;
                    bank.huge_read[hidx] = NativeTlbEntry::INVALID;
                    bank.huge_write[hidx] = NativeTlbEntry::INVALID;
                    bank.huge_read_write[hidx] = NativeTlbEntry::INVALID;
                    bank.huge_occ[hidx >> 6] &= !(1u64 << (hidx & 63));
                }
            }
        }
    }

    /// Selects the bank for `mmu_mode`, clearing it only when `(instance_id, mmu_epoch)` changed
    /// since that bank was last used or when evicting an LRU bank for a newly active mode.
    #[inline]
    pub(crate) fn sync_mmu(&mut self, instance_id: u64, mmu_epoch: u64, mmu_mode: u8) {
        let cur = &mut self.banks[self.active];
        if cur.mmu_mode == mmu_mode && cur.instance_id == instance_id && cur.epoch == mmu_epoch {
            return;
        }
        self.sync_mmu_slow(instance_id, mmu_epoch, mmu_mode);
    }

    #[cold]
    #[inline(never)]
    fn sync_mmu_slow(&mut self, instance_id: u64, mmu_epoch: u64, mmu_mode: u8) {
        self.tick = self.tick.wrapping_add(1);
        let now = self.tick;
        if let Some(idx) = self.banks.iter().position(|b| b.mmu_mode == mmu_mode) {
            let bank = &mut self.banks[idx];
            if bank.instance_id != instance_id || bank.epoch != mmu_epoch {
                bank.clear_entries();
                bank.instance_id = instance_id;
                bank.epoch = mmu_epoch;
            }
            bank.last_used = now;
            self.active = idx;
            return;
        }
        if let Some(idx) = self.banks.iter().position(|b| b.mmu_mode == u8::MAX) {
            let bank = &mut self.banks[idx];
            bank.clear_entries();
            bank.instance_id = instance_id;
            bank.epoch = mmu_epoch;
            bank.mmu_mode = mmu_mode;
            bank.last_used = now;
            self.active = idx;
            return;
        }
        if self.banks.len() < MAX_TLB_BANKS {
            let idx = self.banks.len();
            self.banks.push(TlbBank::new(
                self.entries,
                self.huge_entries,
                instance_id,
                mmu_epoch,
                mmu_mode,
                now,
            ));
            self.active = idx;
            return;
        }
        let mut victim = 0usize;
        let mut oldest = now.wrapping_sub(self.banks[0].last_used);
        for (i, b) in self.banks.iter().enumerate().skip(1) {
            let age = now.wrapping_sub(b.last_used);
            if age > oldest {
                oldest = age;
                victim = i;
            }
        }
        let bank = &mut self.banks[victim];
        bank.clear_entries();
        bank.instance_id = instance_id;
        bank.epoch = mmu_epoch;
        bank.mmu_mode = mmu_mode;
        bank.last_used = now;
        self.active = victim;
    }

    /// Returns raw pointers for the active bank derived from exclusive `&mut self` borrows so JIT
    /// reads and helper-side `ptr::write` fills share the same provenance with no active slice
    /// references during execution.
    #[inline]
    pub(crate) fn raw_parts_mut(&mut self) -> TlbRawParts {
        let bank = &mut self.banks[self.active];
        let len = bank.read.len();
        let huge_len = bank.huge_read.len();
        TlbRawParts {
            read: bank.read.as_mut_ptr(),
            write: bank.write.as_mut_ptr(),
            rw: bank.read_write.as_mut_ptr(),
            occ: bank.occ.as_mut_ptr(),
            len,
            mask: (len - 1) as u64,
            huge_read: bank.huge_read.as_mut_ptr(),
            huge_write: bank.huge_write.as_mut_ptr(),
            huge_rw: bank.huge_read_write.as_mut_ptr(),
            huge_occ: bank.huge_occ.as_mut_ptr(),
            huge_len,
            huge_mask: (huge_len - 1) as u64,
            huge_shift: self.huge_shift,
        }
    }
}

const _: () = assert!(SHADOW_TLB_ENTRIES == 256);

/// 256-bit occupancy mask of [`NativeShadowTlb`] slots holding a non-zero `BitExact` bitmap
/// address, enabling `O(live)` [`Arc::get_mut`] exclusivity re-validation in
/// [`NativeShadowTlb::sync`].
///
/// Does not retain a duplicate `Arc` clone of the page bitmap so
/// [`gndli_emu::AtomicShadowPlane::bitexact_page_mut`] can verify zero external strong *and*
/// `Weak` handles atomically via [`Arc::get_mut`]. During a synchronous JIT call, `ShadowState`
/// is borrowed exclusively (`&mut`) and `AtomicShadowPlane` never drops or replaces initialized
/// `OnceLock` pages (only `clear`/`set_mode`/`restore` do, which bump `generation`).
#[derive(Default)]
pub(crate) struct ShadowPins {
    mask: [u64; 4],
}

impl ShadowPins {
    #[inline]
    fn set(&mut self, idx: usize) {
        self.mask[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    fn clear_slot(&mut self, idx: usize) {
        self.mask[idx >> 6] &= !(1u64 << (idx & 63));
    }

    #[inline]
    fn clear_all(&mut self) {
        self.mask = [0; 4];
    }
}

/// Direct-mapped `BitExact` shadow-page TLB (`addend == 0` means clean unallocated page;
/// `addend != 0` is the exclusively owned `512`-byte bitmap address verified via [`Arc::get_mut`]
/// on both `shadow.plane` and the page `Arc`, rejecting both external strong and `Weak` handles).
pub(crate) struct NativeShadowTlb {
    entries: Box<[NativeTlbEntry]>,
    pins: ShadowPins,
    plane_gen: u64,
    alloc_pages: u64,
}

impl Default for NativeShadowTlb {
    fn default() -> Self {
        Self {
            entries: vec![NativeTlbEntry::INVALID; SHADOW_TLB_ENTRIES].into_boxed_slice(),
            pins: ShadowPins::default(),
            plane_gen: 0,
            alloc_pages: 0,
        }
    }
}

impl NativeShadowTlb {
    pub(crate) fn clear(&mut self) {
        self.entries.fill(NativeTlbEntry::INVALID);
        self.pins.clear_all();
        self.plane_gen = 0;
        self.alloc_pages = 0;
    }

    pub(crate) fn sync(&mut self, shadow: &mut ShadowState) -> bool {
        // `Arc::get_mut` atomically verifies zero external strong *and* `Weak` handles (preventing
        // a concurrent `Weak::upgrade` TOCTOU race) and establishes `Acquire` synchronization.
        let Some(plane) = Arc::get_mut(&mut shadow.plane) else {
            self.clear();
            return false;
        };
        let gen_id = plane.generation();
        let pages = plane.allocated_pages();
        if self.plane_gen != gen_id || self.alloc_pages != pages {
            self.clear();
            self.plane_gen = gen_id;
            self.alloc_pages = pages;
            return true;
        }
        // Re-validate every cached bitmap slot via `Arc::get_mut` so any page that gained an
        // external strong or `Weak` handle (via `bitexact_page_arc` + `Arc::downgrade`) between
        // JIT runs is evicted before non-atomic JIT shadow accesses execute.
        for word_idx in 0..4 {
            let mut bits = self.pins.mask[word_idx];
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let idx = (word_idx << 6) | bit;
                let pfn = self.entries[idx].tag >> 12;
                if let BitExactPageSlot::Exclusive(buf) = plane.bitexact_page_mut(pfn) {
                    self.entries[idx].addend = buf.as_mut_ptr().addr();
                } else {
                    self.pins.clear_slot(idx);
                    self.entries[idx] = NativeTlbEntry::INVALID;
                }
            }
        }
        true
    }

    #[inline]
    pub(crate) fn record_alloc_pages(&mut self, pages: u64) {
        if self.plane_gen != 0 {
            self.alloc_pages = pages;
        }
    }

    #[inline]
    pub(crate) fn raw_parts_mut(&mut self) -> (*mut NativeTlbEntry, &mut ShadowPins) {
        (self.entries.as_mut_ptr(), &mut self.pins)
    }
}

#[inline]
pub(crate) fn update_shadow_slot(
    entries: *mut NativeTlbEntry,
    pins: &mut ShadowPins,
    pfn: u64,
    shadow: &mut ShadowState,
) {
    let idx = (pfn as usize) & (SHADOW_TLB_ENTRIES - 1);
    let page_base = pfn << 12;
    let slot = match Arc::get_mut(&mut shadow.plane) {
        Some(plane) => plane.bitexact_page_mut(pfn),
        None => BitExactPageSlot::Shared,
    };
    let entry = match slot {
        BitExactPageSlot::Exclusive(buf) => {
            pins.set(idx);
            NativeTlbEntry {
                tag: page_base,
                addend: buf.as_mut_ptr().addr(),
            }
        }
        BitExactPageSlot::Unallocated => {
            pins.clear_slot(idx);
            NativeTlbEntry {
                tag: page_base,
                addend: 0,
            }
        }
        BitExactPageSlot::Shared => {
            pins.clear_slot(idx);
            NativeTlbEntry::INVALID
        }
    };
    // SAFETY: `entries` points to `SHADOW_TLB_ENTRIES` exclusively owned slots for this call.
    unsafe {
        ptr::write(entries.add(idx), entry);
    }
}

#[inline]
pub(crate) fn invalidate_shadow_pfn(entries: *mut NativeTlbEntry, pins: &mut ShadowPins, pfn: u64) {
    let idx = (pfn as usize) & (SHADOW_TLB_ENTRIES - 1);
    pins.clear_slot(idx);
    // SAFETY: `entries` points to `SHADOW_TLB_ENTRIES` exclusively owned slots for this call.
    unsafe {
        ptr::write(entries.add(idx), NativeTlbEntry::INVALID);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gndli_core::ShadowTagMode;

    #[test]
    fn native_shadow_tlb_rejects_weak_plane_and_page_handles() {
        let mut shadow = ShadowState::new(ShadowTagMode::BitExact);
        shadow.plane.store(0x2000, 1);
        let mut stlb = NativeShadowTlb::default();

        // Exclusive plane + exclusive page: slot is populated with non-zero bitmap address.
        assert!(stlb.sync(&mut shadow));
        let (ptr, pins) = stlb.raw_parts_mut();
        update_shadow_slot(ptr, pins, 2, &mut shadow);
        assert_eq!(stlb.entries[2].tag, 0x2000);
        assert_ne!(stlb.entries[2].addend, 0);

        // Creating a `Weak` to the page bitmap (even after dropping the strong clone) must evict
        // the cached slot on `sync` and refuse to re-populate it in `update_shadow_slot`.
        let page_arc = shadow.plane.bitexact_page_arc(2).expect("page 2");
        let page_weak = Arc::downgrade(&page_arc);
        drop(page_arc);
        assert!(stlb.sync(&mut shadow));
        assert_eq!(stlb.entries[2].tag, NativeTlbEntry::INVALID.tag);
        let (ptr, pins) = stlb.raw_parts_mut();
        update_shadow_slot(ptr, pins, 2, &mut shadow);
        assert_eq!(stlb.entries[2].tag, NativeTlbEntry::INVALID.tag);

        // Dropping the page `Weak` restores inline caching.
        drop(page_weak);
        let (ptr, pins) = stlb.raw_parts_mut();
        update_shadow_slot(ptr, pins, 2, &mut shadow);
        assert_eq!(stlb.entries[2].tag, 0x2000);
        assert_ne!(stlb.entries[2].addend, 0);

        // Creating a `Weak` to `shadow.plane` itself must mark `sync` non-exclusive and clear all
        // entries (including cached unallocated `addend == 0` slots).
        let (ptr, pins) = stlb.raw_parts_mut();
        update_shadow_slot(ptr, pins, 5, &mut shadow);
        assert_eq!(stlb.entries[5].tag, 0x5000);
        assert_eq!(stlb.entries[5].addend, 0);
        let plane_weak = Arc::downgrade(&shadow.plane);
        assert!(!stlb.sync(&mut shadow));
        assert_eq!(stlb.entries[2].tag, NativeTlbEntry::INVALID.tag);
        assert_eq!(stlb.entries[5].tag, NativeTlbEntry::INVALID.tag);
        drop(plane_weak);
        assert!(stlb.sync(&mut shadow));
    }
}
