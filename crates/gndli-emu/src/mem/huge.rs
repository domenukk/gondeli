// SPDX-License-Identifier: MIT OR Apache-2.0
//! Contiguous `2 MiB` / `1 MiB` hugepage backing (`HugeHalf`), O(1) quarter permission/overlay/
//! watchpoint/SMC tracking, and slice-returning JIT fast-page & hugepage TLB fill APIs.
//!
//! Strictly `#![forbid(unsafe_code)]` and `wasm32`-clean.

use std::sync::{Arc, OnceLock};

use gndli_core::{Address, AddressSpaceId};

use super::{
    L1_MASK, L1_SHIFT, L1Chunk, PAGE_SHIFT, PAGE_SIZE, PageData, PagePerm, SoftMmu, VaAccess,
};

/// Log2 of a `2 MiB` hugepage (`21` bits).
pub const HUGE_PAGE_SHIFT: u32 = 21;

/// Size in bytes of a `2 MiB` hugepage (`2_097_152`).
pub const HUGE_PAGE_SIZE: usize = 1 << HUGE_PAGE_SHIFT;

/// Number of `4 KiB` sub-pages inside one `2 MiB` hugepage (`512`).
pub const HUGE_SUBPAGES: usize = HUGE_PAGE_SIZE / PAGE_SIZE;

/// Log2 of an ARM32 `1 MiB` section (`20` bits).
pub const SECTION_PAGE_SHIFT: u32 = 20;

/// Size in bytes of a `1 MiB` section (`1_048_576`).
pub const SECTION_PAGE_SIZE: usize = 1 << SECTION_PAGE_SHIFT;

/// Number of `4 KiB` sub-pages inside one `1 MiB` quarter (`256`).
pub(super) const QUARTER_PAGES: usize = SECTION_PAGE_SIZE / PAGE_SIZE;

/// Contiguous `2 MiB` host RAM backing shared by CoW snapshots (`Arc::clone` in `O(1)`).
#[derive(Clone, Debug)]
pub(super) struct HugeBlock {
    pub(super) data: Box<[u8]>,
    /// Per-`4 KiB` sub-page written bitmap (`512` bits) so `non_zero_mapped_pfns_in_space` skips
    /// untouched zero sub-pages inside a materialized `2 MiB` block.
    written: [u64; HUGE_SUBPAGES / 64],
}

impl HugeBlock {
    #[inline]
    pub(super) fn new_zeroed() -> Self {
        Self {
            data: vec![0u8; HUGE_PAGE_SIZE].into_boxed_slice(),
            written: [0u64; HUGE_SUBPAGES / 64],
        }
    }

    #[inline]
    pub(super) const fn is_written(&self, sub_idx: usize) -> bool {
        (self.written[sub_idx >> 6] & (1u64 << (sub_idx & 63))) != 0
    }

    #[inline]
    pub(super) fn mark_written(&mut self, sub_idx: usize) {
        self.written[sub_idx >> 6] |= 1u64 << (sub_idx & 63);
    }

    #[inline]
    pub(super) fn mark_span_written(&mut self, sub_base: usize, sub_count: usize) {
        let end = (sub_base + sub_count).min(HUGE_SUBPAGES);
        if (sub_base & 63) == 0 && (end & 63) == 0 {
            for word in &mut self.written[sub_base >> 6..end >> 6] {
                *word = u64::MAX;
            }
            return;
        }
        for s in sub_base..end {
            self.mark_written(s);
        }
    }

    #[inline]
    pub(super) fn subpage(&self, sub_idx: usize) -> &[u8; PAGE_SIZE] {
        let start = sub_idx * PAGE_SIZE;
        self.data[start..start + PAGE_SIZE]
            .try_into()
            .expect("HugeBlock length is always HUGE_PAGE_SIZE")
    }

    #[inline]
    pub(super) fn subpage_mut(&mut self, sub_idx: usize) -> &mut [u8; PAGE_SIZE] {
        let start = sub_idx * PAGE_SIZE;
        (&mut self.data[start..start + PAGE_SIZE])
            .try_into()
            .expect("HugeBlock length is always HUGE_PAGE_SIZE")
    }
}

/// Per-`2 MiB`-half backing state inside [`L1Chunk`].
#[derive(Clone, Debug, Default)]
pub(super) enum HugeHalf {
    /// No contiguous hugepage backing; sub-pages live in `L1Chunk::pages`.
    #[default]
    None,
    /// Demand-zero `2 MiB` backing (`0` heap bytes allocated until first write).
    Zero,
    /// Materialized contiguous `2 MiB` host RAM buffer (CoW-shared across snapshots).
    Alloc(Arc<HugeBlock>),
}

impl HugeHalf {
    #[inline]
    pub(super) const fn is_active(&self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Read-only view of one `4 KiB` guest physical page backed by either `PageData` or `HugeHalf`.
#[derive(Clone, Copy)]
pub(super) struct PageView<'a> {
    pub(super) data: &'a [u8; PAGE_SIZE],
    pub(super) perm: &'a [u8; PAGE_SIZE],
    pub(super) and: u8,
    pub(super) or: u8,
}

/// Process-wide demand-zero `2 MiB` buffer backing untouched `HugeHalf::Zero` reads.
pub(super) fn zero_huge_slice() -> &'static [u8] {
    static ZERO_HUGE: OnceLock<Box<[u8]>> = OnceLock::new();
    ZERO_HUGE
        .get_or_init(|| vec![0u8; HUGE_PAGE_SIZE].into_boxed_slice())
        .as_ref()
}

/// Process-wide all-zero `4 KiB` slice.
#[inline]
pub(super) fn zero_page_4k() -> &'static [u8; PAGE_SIZE] {
    zero_huge_slice()[..PAGE_SIZE]
        .try_into()
        .expect("zero_huge_slice is 2 MiB")
}

/// Process-wide uniform-permission `4 KiB` slice for any `PagePerm` bit pattern `bits`.
pub(super) fn uniform_perm_page(bits: u8) -> &'static [u8; PAGE_SIZE] {
    static TABLE: OnceLock<Box<[[u8; PAGE_SIZE]; 256]>> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut v: Vec<[u8; PAGE_SIZE]> = Vec::with_capacity(256);
        for b in 0..=255u8 {
            v.push([b; PAGE_SIZE]);
        }
        v.into_boxed_slice()
            .try_into()
            .expect("256 uniform perm pages")
    });
    &table[usize::from(bits)]
}

/// Result of [`SoftMmu::fast_page_read_data_rw`], pairing a `4 KiB` data slice with writability
/// and architectural translation granularity (`page_shift`: `12`, `14`, `16`, `20`, `21`, `30`).
#[derive(Clone, Copy, Debug)]
pub struct FastPageDataHit<'a> {
    /// Immutable `4 KiB` guest payload slice.
    pub data: &'a [u8; PAGE_SIZE],
    /// `true` when the page is immediately writable without CoW break, dirty logging, or extra
    /// A/D page-table writes.
    pub also_writable: bool,
    /// Log2 of the architectural guest mapping size (`12` for `4 KiB`, `20` for `1 MiB`, `21` for
    /// `2 MiB`, `30` for `1 GiB`).
    pub page_shift: u8,
}

/// Result of [`SoftMmu::fast_page_write_data_rw`], returning an exclusively writable `4 KiB` data
/// slice without demoting an enclosing contiguous `HugeHalf`.
#[derive(Debug)]
pub struct FastPageWriteHit<'a> {
    /// Exclusively mutable `4 KiB` guest payload slice.
    pub data: &'a mut [u8; PAGE_SIZE],
    /// `true` when the page also satisfies read-TLB preconditions.
    pub also_readable: bool,
    /// Log2 of the architectural guest mapping size (`12`..`30`).
    pub page_shift: u8,
}

/// Result of [`SoftMmu::fast_huge_page_read_rw`], returning a contiguous `1 MiB` (`shift = 20`)
/// or `2 MiB` (`shift = 21`) host RAM slice verified eligible for the inline hugepage read TLB.
#[derive(Clone, Copy, Debug)]
pub struct FastHugeHit<'a> {
    /// Contiguous `1 MiB` or `2 MiB` guest payload slice.
    pub data: &'a [u8],
    /// `true` when every constituent sub-page is also eligible for the inline hugepage write TLB.
    pub also_writable: bool,
    /// Hugepage shift (`20` for `1 MiB`, `21` for `2 MiB`).
    pub shift: u8,
}

/// Result of [`SoftMmu::fast_huge_page_write_rw`], returning an exclusively writable contiguous
/// `1 MiB` (`shift = 20`) or `2 MiB` (`shift = 21`) host RAM slice verified free of overlays,
/// watchpoints, `IN_CODE_CACHE` bytes, CoW sharing, and active dirty logging.
#[derive(Debug)]
pub struct FastHugeWriteHit<'a> {
    /// Exclusively mutable `1 MiB` or `2 MiB` guest payload slice.
    pub data: &'a mut [u8],
    /// `true` when every constituent sub-page also satisfies read-TLB preconditions.
    pub also_readable: bool,
    /// Hugepage shift (`20` for `1 MiB`, `21` for `2 MiB`).
    pub shift: u8,
}

impl L1Chunk {
    #[inline]
    pub(super) fn is_mapped(&self, l2: usize) -> bool {
        self.pages[l2].is_some() || (self.halves[l2 >> 9].is_active() && self.uniform_or[l2] != 0)
    }

    #[inline]
    pub(super) fn page_view(&self, l2: usize) -> Option<PageView<'_>> {
        if let Some(page) = self.pages[l2].as_ref() {
            return Some(PageView {
                data: &page.data,
                perm: &page.perm,
                and: self.uniform_and[l2],
                or: self.uniform_or[l2],
            });
        }
        let or = self.uniform_or[l2];
        if or == 0 {
            return None;
        }
        let and = self.uniform_and[l2];
        // `code_perms` entries only exist for partially-marked (`and != or`) sub-pages, so skip
        // the hash lookup entirely on the hot uniform fetch/read path.
        let perm = if and == or {
            uniform_perm_page(and)
        } else {
            self.code_perms
                .as_deref()
                .and_then(|m| m.get(&(l2 as u16)))
                .map_or_else(|| uniform_perm_page(and), |p| p.as_ref())
        };
        let sub = l2 & (HUGE_SUBPAGES - 1);
        match &self.halves[l2 >> 9] {
            HugeHalf::None => None,
            HugeHalf::Zero => Some(PageView {
                data: zero_page_4k(),
                perm,
                and,
                or,
            }),
            HugeHalf::Alloc(hb) => Some(PageView {
                data: hb.subpage(sub),
                perm,
                and,
                or,
            }),
        }
    }

    /// Borrow the `4 KiB` data bytes of sub-page `l2` (overlay or `HugeHalf`) without building
    /// a permission view.
    #[inline]
    pub(super) fn page_data(&self, l2: usize) -> Option<&[u8; PAGE_SIZE]> {
        if let Some(page) = self.pages[l2].as_ref() {
            return Some(&page.data);
        }
        if self.uniform_or[l2] == 0 {
            return None;
        }
        match &self.halves[l2 >> 9] {
            HugeHalf::None => None,
            HugeHalf::Zero => Some(zero_page_4k()),
            HugeHalf::Alloc(hb) => Some(hb.subpage(l2 & (HUGE_SUBPAGES - 1))),
        }
    }

    /// Return `(uniform_and, uniform_or)` permission summaries for mapped sub-page `l2`.
    #[inline]
    pub(super) fn perm_summary(&self, l2: usize) -> Option<(u8, u8)> {
        self.is_mapped(l2)
            .then(|| (self.uniform_and[l2], self.uniform_or[l2]))
    }

    /// Materialize an `Arc<PageData>` snapshot of sub-page `l2` without mutating `self`.
    pub(super) fn clone_page_arc(&self, l2: usize) -> Option<Arc<PageData>> {
        if let Some(page) = self.pages[l2].as_ref() {
            return Some(Arc::clone(page));
        }
        let view = self.page_view(l2)?;
        let mut pd = PageData::new_uniform(PagePerm::from_bits_retain(view.and));
        pd.data.copy_from_slice(view.data);
        pd.perm.copy_from_slice(view.perm);
        Some(Arc::new(pd))
    }

    /// Update the quarter summary counters when `(old_and, old_or)` transitions to `(new_and, new_or)`.
    #[inline]
    pub(super) fn update_quarter_perm_counters(
        &mut self,
        l2: usize,
        old_and: u8,
        old_or: u8,
        new_and: u8,
        new_or: u8,
    ) {
        let q = l2 >> 8;
        let watch_bits = (PagePerm::READ_WATCH | PagePerm::WRITE_WATCH).bits();
        let code_bit = PagePerm::IN_CODE_CACHE.bits();
        let ro_bits = (PagePerm::MAP | PagePerm::READ).bits();
        let wr_bits = (PagePerm::MAP | PagePerm::WRITE).bits();
        let init_bit = PagePerm::INIT.bits();

        let adjust = |ctr: &mut u16, was: bool, now: bool| match (was, now) {
            (false, true) => *ctr += 1,
            (true, false) => *ctr -= 1,
            _ => {}
        };
        adjust(
            &mut self.quarter_watch[q],
            (old_or & watch_bits) != 0,
            (new_or & watch_bits) != 0,
        );
        adjust(
            &mut self.quarter_code[q],
            (old_or & code_bit) != 0,
            (new_or & code_bit) != 0,
        );
        let non_code = !code_bit;
        adjust(
            &mut self.quarter_mixed[q],
            (old_and & non_code) != (old_or & non_code),
            (new_and & non_code) != (new_or & non_code),
        );
        adjust(
            &mut self.quarter_ro_ok[q],
            (old_and & ro_bits) == ro_bits,
            (new_and & ro_bits) == ro_bits,
        );
        adjust(
            &mut self.quarter_wr_ok[q],
            (old_and & wr_bits) == wr_bits,
            (new_and & wr_bits) == wr_bits,
        );
        adjust(
            &mut self.quarter_init_ok[q],
            (old_and & init_bit) != 0,
            (new_and & init_bit) != 0,
        );
    }

    /// Install an aligned `2 MiB` demand-zero half (`half` in `0..=1`) with uniform `bits`,
    /// recycling any replaced `PageData` overlays and returning whether any replaced sub-page
    /// carried `IN_CODE_CACHE`.
    pub(super) fn set_zero_huge_half(
        &mut self,
        half: usize,
        bits: u8,
        pool: &mut Vec<Arc<PageData>>,
    ) -> bool {
        let base = half * HUGE_SUBPAGES;
        let q0 = half * 2;
        let q1 = q0 + 1;
        let had_code = self.quarter_code[q0] > 0 || self.quarter_code[q1] > 0;
        let mut old_present = 0u16;
        for l2 in base..base + HUGE_SUBPAGES {
            if self.is_mapped(l2) {
                old_present += 1;
            }
            if let Some(old) = self.pages[l2].take() {
                super::recycle_page(pool, old);
            }
            if let Some(map) = self.code_perms.as_mut() {
                let _rem = map.remove(&(l2 as u16));
            }
            self.uniform_and[l2] = bits;
            self.uniform_or[l2] = bits;
        }
        self.present = self.present - old_present + (HUGE_SUBPAGES as u16);
        self.halves[half] = HugeHalf::Zero;
        let watch_bits = (PagePerm::READ_WATCH | PagePerm::WRITE_WATCH).bits();
        let code_bit = PagePerm::IN_CODE_CACHE.bits();
        let ro_bits = (PagePerm::MAP | PagePerm::READ).bits();
        let wr_bits = (PagePerm::MAP | PagePerm::WRITE).bits();
        let init_bit = PagePerm::INIT.bits();
        let q_cnt = QUARTER_PAGES as u16;
        for q in [q0, q1] {
            self.quarter_overlays[q] = 0;
            self.quarter_watch[q] = if (bits & watch_bits) != 0 { q_cnt } else { 0 };
            self.quarter_code[q] = if (bits & code_bit) != 0 { q_cnt } else { 0 };
            self.quarter_mixed[q] = 0;
            self.quarter_ro_ok[q] = if (bits & ro_bits) == ro_bits {
                q_cnt
            } else {
                0
            };
            self.quarter_wr_ok[q] = if (bits & wr_bits) == wr_bits {
                q_cnt
            } else {
                0
            };
            self.quarter_init_ok[q] = if (bits & init_bit) != 0 { q_cnt } else { 0 };
        }
        had_code
    }

    /// Demote a single `HugeHalf`-backed sub-page `l2` into a `4 KiB` `PageData` overlay in
    /// `self.pages[l2]`, preserving exact bytes and permissions and updating `quarter_overlays`.
    pub(super) fn materialize_overlay(&mut self, l2: usize, pool: &mut Vec<Arc<PageData>>) {
        if self.pages[l2].is_some() {
            return;
        }
        let h = l2 >> 9;
        let sub = l2 & (HUGE_SUBPAGES - 1);
        let q = l2 >> 8;
        let perm_bits = self.uniform_and[l2];
        let mut fresh = super::alloc_zero_page(pool, PagePerm::from_bits_retain(perm_bits));
        if let Some(dst) = Arc::get_mut(&mut fresh) {
            if self.uniform_or[l2] != 0
                && let HugeHalf::Alloc(ref hb) = self.halves[h]
            {
                dst.data.copy_from_slice(hb.subpage(sub));
            }
            if let Some(map) = self.code_perms.as_mut()
                && let Some(cp) = map.remove(&(l2 as u16))
            {
                dst.perm.copy_from_slice(cp.as_ref());
            }
        }
        if self.halves[h].is_active() {
            self.quarter_overlays[q] += 1;
        }
        if self.uniform_or[l2] == 0 {
            self.present += 1;
        }
        self.pages[l2] = Some(fresh);
    }

    /// Mark `[off..off+count)` with `IN_CODE_CACHE` on a `HugeHalf`-backed sub-page without
    /// materializing a `4 KiB` data overlay (preserving `2 MiB` / `1 MiB` hugepage read hits).
    pub(super) fn try_mark_code_huge(&mut self, l2: usize, off: usize, count: usize) -> bool {
        if self.pages[l2].is_some() || !self.halves[l2 >> 9].is_active() || self.uniform_or[l2] == 0
        {
            return false;
        }
        let bit = PagePerm::IN_CODE_CACHE.bits();
        let old_and = self.uniform_and[l2];
        let old_or = self.uniform_or[l2];
        let (new_and, new_or) = if off == 0 && count == PAGE_SIZE {
            if let Some(map) = self.code_perms.as_mut() {
                let _rem = map.remove(&(l2 as u16));
            }
            (old_and | bit, old_or | bit)
        } else {
            let map = self
                .code_perms
                .get_or_insert_with(|| Box::new(gndli_core::new_fast_map()));
            let entry = map
                .entry(l2 as u16)
                .or_insert_with(|| Box::new([old_and; PAGE_SIZE]));
            for slot in &mut entry[off..off + count] {
                *slot |= bit;
            }
            (old_and, old_or | bit)
        };
        self.update_quarter_perm_counters(l2, old_and, old_or, new_and, new_or);
        self.uniform_and[l2] = new_and;
        self.uniform_or[l2] = new_or;
        true
    }

    /// Clear `IN_CODE_CACHE` from a `HugeHalf`-backed sub-page without allocating an overlay.
    pub(super) fn try_clear_code_huge(&mut self, l2: usize) -> bool {
        if self.pages[l2].is_some() || !self.halves[l2 >> 9].is_active() {
            return false;
        }
        let bit = PagePerm::IN_CODE_CACHE.bits();
        if let Some(map) = self.code_perms.as_mut() {
            let _rem = map.remove(&(l2 as u16));
        }
        let old_and = self.uniform_and[l2];
        let old_or = self.uniform_or[l2];
        let new_and = old_and & !bit;
        let new_or = old_or & !bit;
        self.update_quarter_perm_counters(l2, old_and, old_or, new_and, new_or);
        self.uniform_and[l2] = new_and;
        self.uniform_or[l2] = new_or;
        true
    }

    /// Verify O(1) quarter invariants for a contiguous `1 MiB` (`shift = 20`) or `2 MiB`
    /// (`shift = 21`) read/write region starting at sub-page `l2_base`.
    #[inline]
    pub(super) fn huge_region_eligible(
        &self,
        l2_base: usize,
        huge_shift: u8,
        need_init: bool,
        for_write: bool,
    ) -> bool {
        let h = l2_base >> 9;
        if !self.halves[h].is_active() {
            return false;
        }
        let q_start = l2_base >> 8;
        let q_count = if huge_shift == 21 { 2 } else { 1 };
        let full = QUARTER_PAGES as u16;
        for q in q_start..q_start + q_count {
            if self.quarter_overlays[q] != 0
                || self.quarter_watch[q] != 0
                || self.quarter_mixed[q] != 0
            {
                return false;
            }
            if for_write {
                if self.quarter_code[q] != 0 || self.quarter_wr_ok[q] != full {
                    return false;
                }
            } else if self.quarter_ro_ok[q] != full {
                return false;
            }
            if need_init && self.quarter_init_ok[q] != full {
                return false;
            }
        }
        true
    }
}

impl SoftMmu {
    /// Attempt an in-place write directly into a uniquely-owned `HugeHalf` without demoting
    /// sub-page `pfn` to a `4 KiB` overlay. Returns `Some((and, or))` on success, or `None` if
    /// the caller must take the normal `mutate_page` path (CoW, `DirtyLog`, `IN_CODE_CACHE`,
    /// partial `INIT`, or non-huge backing).
    pub(super) fn try_write_huge_in_place(
        &mut self,
        space: AddressSpaceId,
        pfn: u64,
        page_off: usize,
        slice: &[u8],
        mark_init: bool,
        allow_alloc_zero: bool,
    ) -> Option<(u8, u8)> {
        if self.dirty_log.active {
            return None;
        }
        let l1 = pfn >> L1_SHIFT;
        let l2 = (pfn & L1_MASK) as usize;
        let h = l2 >> 9;
        let sub = l2 & (HUGE_SUBPAGES - 1);
        let chunk_arc = self.spaces.get_mut(&space)?.chunks.get_mut(&l1)?;
        if chunk_arc.pages[l2].is_some()
            || !chunk_arc.halves[h].is_active()
            || (!allow_alloc_zero && matches!(chunk_arc.halves[h], HugeHalf::Zero))
            || chunk_arc.uniform_or[l2] == 0
            || chunk_arc.uniform_and[l2] != chunk_arc.uniform_or[l2]
            || (chunk_arc.uniform_or[l2] & PagePerm::IN_CODE_CACHE.bits()) != 0
            || Arc::strong_count(chunk_arc) != 1
            || Arc::weak_count(chunk_arc) != 0
        {
            return None;
        }
        let cur_perm = chunk_arc.uniform_and[l2];
        let need_perm_update = mark_init && (cur_perm & PagePerm::INIT.bits()) == 0;
        if need_perm_update && slice.len() != PAGE_SIZE {
            return None;
        }
        if let HugeHalf::Alloc(ref hb) = chunk_arc.halves[h]
            && (Arc::strong_count(hb) != 1 || Arc::weak_count(hb) != 0)
        {
            return None;
        }
        let chunk = Arc::get_mut(chunk_arc)?;
        if matches!(chunk.halves[h], HugeHalf::Zero) {
            chunk.halves[h] = HugeHalf::Alloc(Arc::new(HugeBlock::new_zeroed()));
            self.tlb_epoch = self.tlb_epoch.wrapping_add(1).max(1);
        }
        let HugeHalf::Alloc(ref mut hb_arc) = chunk.halves[h] else {
            return None;
        };
        let hb = Arc::get_mut(hb_arc)?;
        hb.mark_written(sub);
        hb.subpage_mut(sub)[page_off..page_off + slice.len()].copy_from_slice(slice);
        let next_perm = if need_perm_update {
            let np = cur_perm | PagePerm::INIT.bits();
            chunk.update_quarter_perm_counters(l2, cur_perm, cur_perm, np, np);
            chunk.uniform_and[l2] = np;
            chunk.uniform_or[l2] = np;
            np
        } else {
            cur_perm
        };
        Some((next_perm, next_perm))
    }

    /// Slice-returning fast-path `4 KiB` read accessor for native/Wasm JIT inline TLB fills.
    ///
    /// Like `&self` [`Self::fast_page_read_rw`], never populates the SoftMMU read/write TLBs
    /// (avoiding `read_phys_counts` bookkeeping and write-side invalidations), and works
    /// directly on `HugeHalf`-backed RAM without allocating `PageData` overlays.
    pub fn fast_page_read_data_rw(
        &mut self,
        space: AddressSpaceId,
        pfn: u64,
    ) -> Option<FastPageDataHit<'_>> {
        if self.mte_enabled {
            return None;
        }
        let (phys_pfn, va_writable, page_shift) = if !self.paging_enabled {
            (pfn, true, PAGE_SHIFT as u8)
        } else {
            let idx = self.tlb_index(space, pfn);
            let mode = self.mmu_mode;
            let (ppfn, shift) = if self.read_tlb[idx].valid
                && self.read_tlb[idx].space == space
                && self.read_tlb[idx].pfn == pfn
                && self.read_tlb[idx].mmu_mode == mode
            {
                (self.read_tlb[idx].phys_pfn, self.read_tlb[idx].page_shift)
            } else {
                let va = Address::new(space, pfn << PAGE_SHIFT);
                let tr = self.translate_va_ro(va, VaAccess::Read, true).ok()?; // HYGIENE: miss falls back
                (tr.paddr >> PAGE_SHIFT, tr.page_shift())
            };
            if self.pfn_overlaps_shared_ram(space, ppfn) {
                return None;
            }
            let req = self.read_req_bits();
            let (and, or) = {
                let l1 = ppfn >> L1_SHIFT;
                let l2 = (ppfn & L1_MASK) as usize;
                self.spaces.get(&space)?.chunks.get(&l1)?.perm_summary(l2)?
            };
            if (and & req) != req || (or & PagePerm::READ_WATCH.bits()) != 0 {
                return None;
            }
            let w_entry = self.write_tlb[idx];
            let writable = w_entry.valid
                && w_entry.space == space
                && w_entry.pfn == pfn
                && w_entry.mmu_mode == mode
                && w_entry.phys_pfn == ppfn;
            (ppfn, writable, shift)
        };
        if self.pfn_overlaps_shared_ram(space, phys_pfn) {
            return None;
        }
        let l1 = phys_pfn >> L1_SHIFT;
        let l2 = (phys_pfn & L1_MASK) as usize;
        let req = self.read_req_bits();
        let (also_writable, eff_shift, needs_mark) = {
            let chunk_arc = self.spaces.get(&space)?.chunks.get(&l1)?;
            if !chunk_arc.is_mapped(l2) {
                return None;
            }
            let and = chunk_arc.uniform_and[l2];
            let or = chunk_arc.uniform_or[l2];
            if (and & req) != req || (or & PagePerm::READ_WATCH.bits()) != 0 {
                return None;
            }
            let w_req = (PagePerm::MAP | PagePerm::WRITE).bits();
            let w_slow = (PagePerm::WRITE_WATCH | PagePerm::IN_CODE_CACHE).bits();
            let sub = l2 & (HUGE_SUBPAGES - 1);
            let (backing_unique, huge_unwritten) = if let Some(page) = chunk_arc.pages[l2].as_ref()
            {
                (
                    Arc::strong_count(page) == 1 && Arc::weak_count(page) == 0,
                    false,
                )
            } else {
                match &chunk_arc.halves[l2 >> 9] {
                    HugeHalf::Alloc(hb) => (
                        Arc::strong_count(hb) == 1 && Arc::weak_count(hb) == 0,
                        !hb.is_written(sub),
                    ),
                    HugeHalf::Zero | HugeHalf::None => (false, false),
                }
            };
            let also_writable = va_writable
                && !self.check_uninit
                && !self.dirty_log.active
                && (and & w_req) == w_req
                && (or & w_slow) == 0
                && Arc::strong_count(chunk_arc) == 1
                && Arc::weak_count(chunk_arc) == 0
                && backing_unique;
            let raw_shift = if !self.paging_enabled && chunk_arc.halves[l2 >> 9].is_active() {
                HUGE_PAGE_SHIFT as u8
            } else {
                page_shift
            };
            let eff_shift = if raw_shift >= 21
                && chunk_arc.huge_region_eligible(
                    l2 & !(HUGE_SUBPAGES - 1),
                    21,
                    self.check_uninit,
                    false,
                ) {
                raw_shift
            } else if raw_shift >= 20
                && chunk_arc.huge_region_eligible(
                    l2 & !(QUARTER_PAGES - 1),
                    20,
                    self.check_uninit,
                    false,
                )
            {
                20
            } else {
                PAGE_SHIFT as u8
            };
            (also_writable, eff_shift, also_writable && huge_unwritten)
        };
        if needs_mark {
            let chunk_mut = Arc::get_mut(self.spaces.get_mut(&space)?.chunks.get_mut(&l1)?)?;
            if let HugeHalf::Alloc(ref mut hb_arc) = chunk_mut.halves[l2 >> 9]
                && let Some(hb) = Arc::get_mut(hb_arc)
            {
                hb.mark_written(l2 & (HUGE_SUBPAGES - 1));
            }
        }
        let data = self.spaces.get(&space)?.chunks.get(&l1)?.page_data(l2)?;
        Some(FastPageDataHit {
            data,
            also_writable,
            page_shift: eff_shift,
        })
    }

    /// Slice-returning fast-path `4 KiB` write accessor that mutates `HugeHalf`-backed pages
    /// in-place without demoting them into `4 KiB` overlays (breaking CoW only when needed).
    pub fn fast_page_write_data_rw(
        &mut self,
        space: AddressSpaceId,
        pfn: u64,
    ) -> Option<FastPageWriteHit<'_>> {
        if self.check_uninit || self.mte_enabled {
            return None;
        }
        let (phys_pfn, va_readable, page_shift) = if !self.paging_enabled {
            (pfn, true, PAGE_SHIFT as u8)
        } else {
            let idx = self.tlb_index(space, pfn);
            let mode = self.mmu_mode;
            let va = Address::new(space, pfn << PAGE_SHIFT);
            let w = self.write_tlb[idx];
            let (ppfn, shift) = if w.valid && w.space == space && w.pfn == pfn && w.mmu_mode == mode
            {
                (w.phys_pfn, w.page_shift)
            } else {
                let tr = self.translate_va(va, VaAccess::Write).ok()?; // HYGIENE: miss falls back
                if !tr.writable {
                    return None;
                }
                (tr.paddr >> PAGE_SHIFT, tr.page_shift())
            };
            let r = &self.read_tlb[idx];
            let readable = if r.valid
                && r.space == space
                && r.pfn == pfn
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
            (ppfn, readable, shift)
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
        let sub = l2 & (HUGE_SUBPAGES - 1);
        let (also_readable, can_huge_in_place, eff_shift) = {
            let chunk_arc = self.spaces.get(&space)?.chunks.get(&l1)?;
            let view = chunk_arc.page_view(l2)?;
            if (view.and & req) != req || (view.or & slow) != 0 {
                return None;
            }
            let readable = va_readable
                && (view.and & read_req) == read_req
                && (view.or & PagePerm::READ_WATCH.bits()) == 0;
            let unique_chunk = !self.dirty_log.active
                && Arc::strong_count(chunk_arc) == 1
                && Arc::weak_count(chunk_arc) == 0;
            let in_place = unique_chunk
                && chunk_arc.pages[l2].is_none()
                && match &chunk_arc.halves[h] {
                    HugeHalf::Alloc(hb) => Arc::strong_count(hb) == 1 && Arc::weak_count(hb) == 0,
                    HugeHalf::Zero | HugeHalf::None => false,
                };
            let raw_shift = if !self.paging_enabled && chunk_arc.halves[h].is_active() {
                HUGE_PAGE_SHIFT as u8
            } else {
                page_shift
            };
            let eshift = if in_place
                && raw_shift >= 21
                && chunk_arc.huge_region_eligible(l2 & !(HUGE_SUBPAGES - 1), 21, false, true)
            {
                raw_shift
            } else if in_place
                && raw_shift >= 20
                && chunk_arc.huge_region_eligible(l2 & !(QUARTER_PAGES - 1), 20, false, true)
            {
                20
            } else {
                PAGE_SHIFT as u8
            };
            (readable, in_place, eshift)
        };
        if can_huge_in_place {
            self.invalidate_read_tlb_page(space, phys_pfn);
            let chunk_arc = self.spaces.get_mut(&space)?.chunks.get_mut(&l1)?;
            let chunk = Arc::get_mut(chunk_arc)?;
            let HugeHalf::Alloc(ref mut hb_arc) = chunk.halves[h] else {
                return None;
            };
            let hb = Arc::get_mut(hb_arc)?;
            hb.mark_written(sub);
            return Some(FastPageWriteHit {
                data: hb.subpage_mut(sub),
                also_readable,
                page_shift: eff_shift,
            });
        }
        let (page, _ar) = self.fast_page_write_rw(space, pfn)?;
        Some(FastPageWriteHit {
            data: &mut page.data,
            also_readable,
            page_shift: PAGE_SHIFT as u8,
        })
    }

    /// Resolve a contiguous `1 MiB` (`huge_shift = 20`) or `2 MiB` (`huge_shift = 21`) guest
    /// hugepage for inline JIT read TLB insertion.
    ///
    /// Enforces all soundness invariants: `huge_shift in {20, 21}`, `!mte_enabled`, architectural
    /// `tr.page_size >= (1 << huge_shift)`, aligned `pa_base`, zero shared RAM overlap, contiguous
    /// `HugeHalf` backing with zero overlays, zero watchpoints, zero mixed permissions, and all
    /// constituent sub-pages uniformly readable (and `INIT` when `check_uninit`).
    pub fn fast_huge_page_read_rw(
        &mut self,
        space: AddressSpaceId,
        vaddr: u64,
        huge_shift: u8,
    ) -> Option<FastHugeHit<'_>> {
        if self.mte_enabled || !matches!(huge_shift, 20 | 21) {
            return None;
        }
        let span = 1u64 << huge_shift;
        let span_mask = span - 1;
        let va_base = vaddr & !span_mask;
        let (pa_base, va_writable) = if !self.paging_enabled {
            (va_base, true)
        } else {
            let va = Address::new(space, va_base);
            let tr = self.translate_va_ro(va, VaAccess::Read, true).ok()?; // HYGIENE: miss falls back
            if tr.page_size < span || (tr.paddr & span_mask) != 0 {
                return None;
            }
            let writable = tr.writable
                && !self.check_uninit
                && !self.dirty_log.active
                && matches!(
                    self.translate_va_ro(va, VaAccess::Write, true),
                    Ok(wtr) if wtr.writable && wtr.page_size >= span && wtr.paddr == tr.paddr
                );
            (tr.paddr, writable)
        };
        if !self.shared_ram.is_empty() && self.span_overlaps_shared_ram(space, pa_base, span) {
            return None;
        }
        let pfn_base = pa_base >> PAGE_SHIFT;
        let l1 = pfn_base >> L1_SHIFT;
        let l2_base = (pfn_base & L1_MASK) as usize;
        let h = l2_base >> 9;
        let also_writable = {
            let chunk_arc = self.spaces.get(&space)?.chunks.get(&l1)?;
            if !chunk_arc.huge_region_eligible(l2_base, huge_shift, self.check_uninit, false) {
                return None;
            }
            let backing_unique = match &chunk_arc.halves[h] {
                HugeHalf::None => return None,
                HugeHalf::Zero => false,
                HugeHalf::Alloc(hb) => Arc::strong_count(hb) == 1 && Arc::weak_count(hb) == 0,
            };
            va_writable
                && !self.check_uninit
                && !self.dirty_log.active
                && backing_unique
                && Arc::strong_count(chunk_arc) == 1
                && Arc::weak_count(chunk_arc) == 0
                && chunk_arc.huge_region_eligible(l2_base, huge_shift, false, true)
        };
        let sub_base = l2_base & (HUGE_SUBPAGES - 1);
        let byte_off = sub_base * PAGE_SIZE;
        let byte_len = span as usize;
        if also_writable {
            let chunk_mut = Arc::get_mut(self.spaces.get_mut(&space)?.chunks.get_mut(&l1)?)?;
            if let HugeHalf::Alloc(ref mut hb_arc) = chunk_mut.halves[h]
                && let Some(hb) = Arc::get_mut(hb_arc)
            {
                hb.mark_span_written(sub_base, byte_len / PAGE_SIZE);
            }
        }
        let chunk_arc = self.spaces.get(&space)?.chunks.get(&l1)?;
        let data = match &chunk_arc.halves[h] {
            HugeHalf::None => return None,
            HugeHalf::Zero => &zero_huge_slice()[byte_off..byte_off + byte_len],
            HugeHalf::Alloc(hb) => &hb.data[byte_off..byte_off + byte_len],
        };
        Some(FastHugeHit {
            data,
            also_writable,
            shift: huge_shift,
        })
    }

    /// Resolve an exclusively writable contiguous `1 MiB` (`huge_shift = 20`) or `2 MiB`
    /// (`huge_shift = 21`) guest hugepage for inline JIT write/rw TLB insertion.
    ///
    /// Enforces all soundness invariants: `!check_uninit`, `!mte_enabled`, `!dirty_log.active`,
    /// unique `L1Chunk` & `HugeBlock` ownership (`strong_count == 1`), zero overlays, zero
    /// watchpoints, zero `IN_CODE_CACHE` bytes across all constituent sub-pages, and aligned
    /// architectural hugepage translation (`tr.page_size >= (1 << huge_shift)`).
    pub fn fast_huge_page_write_rw(
        &mut self,
        space: AddressSpaceId,
        vaddr: u64,
        huge_shift: u8,
    ) -> Option<FastHugeWriteHit<'_>> {
        if self.check_uninit
            || self.mte_enabled
            || self.dirty_log.active
            || !matches!(huge_shift, 20 | 21)
        {
            return None;
        }
        let span = 1u64 << huge_shift;
        let span_mask = span - 1;
        let va_base = vaddr & !span_mask;
        let (pa_base, va_readable) = if !self.paging_enabled {
            (va_base, true)
        } else {
            let va = Address::new(space, va_base);
            let tr = self.translate_va_ro(va, VaAccess::Write, true).ok()?; // HYGIENE: miss falls back
            if !tr.writable || tr.page_size < span || (tr.paddr & span_mask) != 0 {
                return None;
            }
            let readable = matches!(
                self.translate_va_ro(va, VaAccess::Read, true),
                Ok(rtr) if rtr.page_size >= span && rtr.paddr == tr.paddr
            );
            (tr.paddr, readable)
        };
        if !self.shared_ram.is_empty() && self.span_overlaps_shared_ram(space, pa_base, span) {
            return None;
        }
        let pfn_base = pa_base >> PAGE_SHIFT;
        let l1 = pfn_base >> L1_SHIFT;
        let l2_base = (pfn_base & L1_MASK) as usize;
        let h = l2_base >> 9;
        let also_readable = {
            let chunk_arc = self.spaces.get(&space)?.chunks.get(&l1)?;
            if !chunk_arc.huge_region_eligible(l2_base, huge_shift, false, true)
                || Arc::strong_count(chunk_arc) != 1
                || Arc::weak_count(chunk_arc) != 0
            {
                return None;
            }
            if let HugeHalf::Alloc(ref hb) = chunk_arc.halves[h]
                && (Arc::strong_count(hb) != 1 || Arc::weak_count(hb) != 0)
            {
                return None;
            }
            if self.paging_enabled && matches!(chunk_arc.halves[h], HugeHalf::Zero) {
                return None;
            }
            va_readable && chunk_arc.huge_region_eligible(l2_base, huge_shift, false, false)
        };
        let chunk_arc = self.spaces.get_mut(&space)?.chunks.get_mut(&l1)?;
        let chunk = Arc::get_mut(chunk_arc)?;
        if matches!(chunk.halves[h], HugeHalf::Zero) {
            chunk.halves[h] = HugeHalf::Alloc(Arc::new(HugeBlock::new_zeroed()));
            self.tlb_epoch = self.tlb_epoch.wrapping_add(1).max(1);
        }
        let HugeHalf::Alloc(ref mut hb_arc) = chunk.halves[h] else {
            return None;
        };
        let hb = Arc::get_mut(hb_arc)?;
        let sub_base = l2_base & (HUGE_SUBPAGES - 1);
        let byte_off = sub_base * PAGE_SIZE;
        let byte_len = span as usize;
        hb.mark_span_written(sub_base, byte_len / PAGE_SIZE);
        Some(FastHugeWriteHit {
            data: &mut hb.data[byte_off..byte_off + byte_len],
            also_readable,
            shift: huge_shift,
        })
    }
}
