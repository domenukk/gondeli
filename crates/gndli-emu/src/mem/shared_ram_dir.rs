// SPDX-License-Identifier: MIT OR Apache-2.0
//! Sparse page directory, CoW generation tracking, and validation helpers for
//! [`super::SharedRamRegion`].

use core::sync::atomic::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use super::shared_ram::{FaultOrigin, SharedSmcSpan};
use super::shared_ram_gate::{
    AllGatesGuard, AtomicPageData, GateBacking, GateDataEntry, PermSummary,
    summary_is_fast_writable,
};
use super::{PAGE_MASK, PAGE_SHIFT, PAGE_SIZE, PagePerm, classify_read_fault};
use crate::error::{MemAccessFault, MemFaultKind};

/// Materialized page slot stored in [`SharedRamDir`] or a frozen [`SharedRamSnapshot`].
#[derive(Clone, Debug)]
pub(super) struct SharedPageSlot {
    pub(super) page: Arc<AtomicPageData>,
    pub(super) summary: PermSummary,
    /// Equals `SharedRamDir::write_gen` when exclusively writable by that directory (modulo
    /// transient gate-cache `Arc`s); `0` always denotes a frozen/shared CoW page.
    pub(super) mutable_gen: u64,
}

#[derive(Clone, Debug)]
pub(super) enum SharedPageEntry {
    ZeroUniform(u8),
    Data(SharedPageSlot),
}

impl SharedPageEntry {
    #[inline]
    pub(super) fn summary(&self) -> PermSummary {
        match self {
            Self::ZeroUniform(p) => PermSummary::uniform(*p),
            Self::Data(slot) => slot.summary,
        }
    }

    #[inline]
    pub(super) fn byte_perm(&self, off: usize) -> u8 {
        match self {
            Self::ZeroUniform(p) => *p,
            Self::Data(slot) => slot.page.perm[off],
        }
    }

    #[inline]
    pub(super) fn byte_data_relaxed(&self, off: usize) -> u8 {
        match self {
            Self::ZeroUniform(_) => 0,
            Self::Data(slot) => slot.page.byte_relaxed(off),
        }
    }

    #[inline]
    pub(super) fn copy_data_out_relaxed(&self, off: usize, dst: &mut [u8]) {
        match self {
            Self::ZeroUniform(_) => dst.fill(0),
            Self::Data(slot) => slot.page.copy_out_relaxed(off, dst),
        }
    }

    #[inline]
    pub(super) fn has_code(&self) -> bool {
        self.summary().has_code()
    }

    pub(super) fn clone_frozen(&self) -> Self {
        match self {
            Self::ZeroUniform(p) => Self::ZeroUniform(*p),
            Self::Data(slot) => Self::Data(SharedPageSlot {
                page: Arc::clone(&slot.page),
                summary: slot.summary,
                mutable_gen: 0,
            }),
        }
    }

    pub(super) fn mark_frozen(&mut self) {
        if let Self::Data(slot) = self {
            slot.mutable_gen = 0;
        }
    }
}

#[derive(Debug)]
pub(super) struct SharedRamDir {
    pub(super) size: u64,
    pub(super) default_perm: PagePerm,
    pub(super) write_gen: u64,
    /// Monotonic epoch bumped on any page allocation, CoW clone, permission/watchpoint/code-bit
    /// mutation, dirty-log transition, snapshot, or restore that could invalidate cached raw
    /// pointers or fast-RW flags in cooperative JIT TLBs.
    pub(super) tlb_epoch: u64,
    pub(super) pages: BTreeMap<u64, SharedPageEntry>,
    pub(super) code_pages: BTreeSet<u64>,
    pub(super) dirty_active: bool,
    pub(super) dirty_evicted_code: bool,
    pub(super) dirty_prev: BTreeMap<u64, Option<SharedPageEntry>>,
}

impl SharedRamDir {
    #[inline]
    pub(super) fn bump_tlb_epoch(&mut self) {
        self.tlb_epoch = self.tlb_epoch.wrapping_add(1);
    }

    #[inline]
    pub(super) fn default_bits(&self) -> u8 {
        self.default_perm.bits()
    }

    pub(super) fn advance_write_gen(&mut self) {
        self.bump_tlb_epoch();
        if let Some(next) = self.write_gen.checked_add(1) {
            self.write_gen = next;
        } else {
            for entry in self.pages.values_mut() {
                entry.mark_frozen();
            }
            self.write_gen = 1;
        }
    }

    #[inline]
    fn dirty_allows_fast_write(&self, pfn: u64) -> bool {
        !self.dirty_active || self.dirty_prev.contains_key(&pfn)
    }

    pub(super) fn make_gate_backing(&self, pfn: u64) -> GateBacking {
        match self.pages.get(&pfn) {
            None => GateBacking::Zero(self.default_bits()),
            Some(SharedPageEntry::ZeroUniform(p)) => GateBacking::Zero(*p),
            Some(SharedPageEntry::Data(slot)) => GateBacking::Data(GateDataEntry {
                page: Arc::clone(&slot.page),
                summary: slot.summary,
                fast_writable: slot.mutable_gen == self.write_gen
                    && self.dirty_allows_fast_write(pfn)
                    && summary_is_fast_writable(slot.summary),
            }),
        }
    }

    pub(super) fn make_fast_write_backing(&self, pfn: u64) -> Option<GateBacking> {
        if !self.dirty_allows_fast_write(pfn) {
            return None;
        }
        let SharedPageEntry::Data(slot) = self.pages.get(&pfn)? else {
            return None;
        };
        if slot.mutable_gen != self.write_gen || !summary_is_fast_writable(slot.summary) {
            return None;
        }
        Some(GateBacking::Data(GateDataEntry {
            page: Arc::clone(&slot.page),
            summary: slot.summary,
            fast_writable: true,
        }))
    }

    pub(super) fn record_dirty_if_active(&mut self, pfn: u64) {
        if !self.dirty_active || self.dirty_prev.contains_key(&pfn) {
            return;
        }
        let prev = self.pages.get(&pfn).map(SharedPageEntry::clone_frozen);
        let _ins = self.dirty_prev.insert(pfn, prev);
    }

    pub(super) fn set_entry_or_prune(
        &mut self,
        gates: &mut AllGatesGuard<'_>,
        pfn: u64,
        entry: SharedPageEntry,
    ) {
        self.bump_tlb_epoch();
        gates.invalidate_pfn(pfn);
        let def = self.default_bits();
        let is_default = match &entry {
            SharedPageEntry::ZeroUniform(p) => *p == def,
            SharedPageEntry::Data(s) => {
                s.summary.and == def && s.summary.or == def && s.page.is_all_zero_relaxed()
            }
        };
        if is_default {
            let _rem = self.pages.remove(&pfn);
            if (def & PagePerm::IN_CODE_CACHE.bits()) == 0 {
                let _rc = self.code_pages.remove(&pfn);
            }
        } else {
            let has_code = entry.has_code();
            let _prev = self.pages.insert(pfn, entry);
            if has_code {
                let _ic = self.code_pages.insert(pfn);
            } else {
                let _rc = self.code_pages.remove(&pfn);
            }
        }
    }

    pub(super) fn mutate_data_page<F>(
        &mut self,
        gates: &mut AllGatesGuard<'_>,
        pfn: u64,
        record_dirty: bool,
        f: F,
    ) where
        F: FnOnce(&mut AtomicPageData, &mut PermSummary),
    {
        if record_dirty {
            self.record_dirty_if_active(pfn);
        }
        self.bump_tlb_epoch();
        // Drop any cached gate `Arc`s for `pfn` before mutating or CoW-cloning so exclusively
        // owned pages update in place without leaving stale `fast_writable` metadata behind.
        gates.invalidate_pfn(pfn);
        let def = self.default_bits();
        let write_gen = self.write_gen;
        let next_gen = if record_dirty || self.dirty_allows_fast_write(pfn) {
            write_gen
        } else {
            0
        };
        let entry = self
            .pages
            .entry(pfn)
            .or_insert_with(|| SharedPageEntry::ZeroUniform(def));
        let slot = match entry {
            SharedPageEntry::Data(s) => s,
            SharedPageEntry::ZeroUniform(p) => {
                let perm_bits = *p;
                *entry = SharedPageEntry::Data(SharedPageSlot {
                    page: Arc::new(AtomicPageData::new_uniform(PagePerm::from_bits_retain(
                        perm_bits,
                    ))),
                    summary: PermSummary::uniform(perm_bits),
                    mutable_gen: next_gen,
                });
                match entry {
                    SharedPageEntry::Data(s) => s,
                    SharedPageEntry::ZeroUniform(_) => unreachable!(),
                }
            }
        };
        if slot.mutable_gen != write_gen {
            let cloned = (*slot.page).clone();
            slot.page = Arc::new(cloned);
            slot.mutable_gen = next_gen;
        } else if next_gen == 0 {
            slot.mutable_gen = 0;
        }
        let page = Arc::make_mut(&mut slot.page);
        f(page, &mut slot.summary);
        if slot.summary.has_code() {
            let _ic = self.code_pages.insert(pfn);
        } else {
            let _rc = self.code_pages.remove(&pfn);
        }
    }

    pub(super) fn check_bounds(
        &self,
        origin: FaultOrigin,
        offset: u64,
        len: u64,
    ) -> Result<u64, MemAccessFault> {
        check_bounds_size(self.size, origin, offset, len)
    }

    pub(super) fn validate_read(
        &self,
        origin: FaultOrigin,
        offset: u64,
        len: usize,
        req: u8,
        check_watch: bool,
    ) -> Result<(), MemAccessFault> {
        let watch = if check_watch {
            PagePerm::READ_WATCH.bits()
        } else {
            0
        };
        let def = self.default_bits();
        for_each_page_chunk(offset, len as u64, |cursor, pfn, off, count| {
            let Some(entry) = self.pages.get(&pfn) else {
                return check_read_byte(origin, cursor, def, req, watch);
            };
            let summary = entry.summary();
            if (summary.and & req) != req || (summary.or & watch) != 0 {
                for i in 0..count {
                    check_read_byte(
                        origin,
                        cursor + i as u64,
                        entry.byte_perm(off + i),
                        req,
                        watch,
                    )?;
                }
            }
            Ok(())
        })
    }

    pub(super) fn validate_write(
        &self,
        origin: FaultOrigin,
        offset: u64,
        len: usize,
    ) -> Result<(), MemAccessFault> {
        let map_bit = PagePerm::MAP.bits();
        let write_bit = PagePerm::WRITE.bits();
        let req = map_bit | write_bit;
        let watch = PagePerm::WRITE_WATCH.bits();
        let def = self.default_bits();
        for_each_page_chunk(offset, len as u64, |cursor, pfn, off, count| {
            let check_byte = |p: u8, at: u64| -> Result<(), MemAccessFault> {
                if (p & map_bit) == 0 {
                    Err(MemAccessFault::Fault {
                        addr: origin.addr(at),
                        kind: MemFaultKind::Unmapped,
                    })
                } else if (p & write_bit) == 0 {
                    Err(MemAccessFault::Fault {
                        addr: origin.addr(at),
                        kind: MemFaultKind::NoWrite,
                    })
                } else if (p & watch) != 0 {
                    Err(MemAccessFault::Watchpoint {
                        addr: origin.addr(at),
                        is_write: true,
                    })
                } else {
                    Ok(())
                }
            };
            let Some(entry) = self.pages.get(&pfn) else {
                return check_byte(def, cursor);
            };
            let summary = entry.summary();
            if (summary.and & req) != req || (summary.or & watch) != 0 {
                for i in 0..count {
                    check_byte(entry.byte_perm(off + i), cursor + i as u64)?;
                }
            }
            Ok(())
        })
    }

    pub(super) fn apply_write_unchecked(
        &mut self,
        gates: &mut AllGatesGuard<'_>,
        offset: u64,
        data: &[u8],
        mark_init: bool,
    ) -> Option<SharedSmcSpan> {
        let code_bit = PagePerm::IN_CODE_CACHE.bits();
        let init_bit = PagePerm::INIT.bits();
        let mut smc: Option<SharedSmcSpan> = None;
        let mut cursor = offset;
        let mut src_off = 0usize;
        while src_off < data.len() {
            let pfn = cursor >> PAGE_SHIFT;
            let off = (cursor & PAGE_MASK) as usize;
            let count = (data.len() - src_off).min(PAGE_SIZE - off);
            let slice = &data[src_off..src_off + count];
            let check_code =
                self.code_pages.contains(&pfn) || (self.default_bits() & code_bit) != 0;
            // In-place fast path when the page is already exclusively owned by this generation
            // and neither permission bits nor dirty-log state need updating.
            let can_write_in_place = !self.dirty_active
                && matches!(
                    self.pages.get(&pfn),
                    Some(SharedPageEntry::Data(s))
                        if s.mutable_gen == self.write_gen
                            && (!mark_init || (s.summary.and & init_bit) != 0)
                );
            if can_write_in_place {
                if let Some(SharedPageEntry::Data(slot)) = self.pages.get(&pfn) {
                    if check_code && slot.summary.has_code() {
                        scan_smc_write(&slot.page, cursor, off, slice, code_bit, &mut smc);
                    }
                    slot.page
                        .write_slice_exclusive(off, slice, Ordering::Relaxed);
                }
            } else {
                self.mutate_data_page(gates, pfn, true, |page, summary| {
                    if check_code && summary.has_code() {
                        scan_smc_write(page, cursor, off, slice, code_bit, &mut smc);
                    }
                    page.write_slice_exclusive(off, slice, Ordering::Relaxed);
                    if mark_init && (summary.and & init_bit) == 0 {
                        for p in &mut page.perm[off..off + count] {
                            *p |= init_bit;
                        }
                        summary.or |= init_bit;
                        if count == PAGE_SIZE {
                            summary.and |= init_bit;
                        }
                    }
                });
            }
            cursor += count as u64;
            src_off += count;
        }
        smc
    }
}

fn scan_smc_write(
    page: &AtomicPageData,
    cursor: u64,
    off: usize,
    slice: &[u8],
    code_bit: u8,
    smc: &mut Option<SharedSmcSpan>,
) {
    for (i, &new_b) in slice.iter().enumerate() {
        if (page.perm[off + i] & code_bit) != 0 && page.byte_relaxed(off + i) != new_b {
            let pos = cursor + i as u64;
            match smc {
                None => {
                    *smc = Some(SharedSmcSpan {
                        start: pos,
                        end: pos + 1,
                    });
                }
                Some(span) => span.end = pos + 1,
            }
        }
    }
}

#[inline]
pub(super) fn check_bounds_size(
    size: u64,
    origin: FaultOrigin,
    offset: u64,
    len: u64,
) -> Result<u64, MemAccessFault> {
    let end = offset.checked_add(len).ok_or(MemAccessFault::Fault {
        addr: origin.addr(offset),
        kind: MemFaultKind::AddressOverflow,
    })?;
    if end > size {
        let fault_off = offset.min(size);
        return Err(MemAccessFault::Fault {
            addr: origin.addr(fault_off),
            kind: MemFaultKind::Unmapped,
        });
    }
    Ok(end)
}

#[inline]
pub(super) fn check_read_byte(
    origin: FaultOrigin,
    cursor: u64,
    perm: u8,
    req: u8,
    watch: u8,
) -> Result<(), MemAccessFault> {
    if (perm & req) != req {
        return Err(MemAccessFault::Fault {
            addr: origin.addr(cursor),
            kind: classify_read_fault(perm, false),
        });
    }
    if (perm & watch) != 0 {
        return Err(MemAccessFault::Watchpoint {
            addr: origin.addr(cursor),
            is_write: false,
        });
    }
    Ok(())
}

pub(super) fn for_each_page_chunk<E, F>(offset: u64, len: u64, mut f: F) -> Result<(), E>
where
    F: FnMut(u64, u64, usize, usize) -> Result<(), E>,
{
    let end = offset + len;
    let mut cursor = offset;
    while cursor < end {
        let pfn = cursor >> PAGE_SHIFT;
        let off = (cursor & PAGE_MASK) as usize;
        let count = ((end - cursor) as usize).min(PAGE_SIZE - off);
        f(cursor, pfn, off, count)?;
        cursor += count as u64;
    }
    Ok(())
}

pub(super) fn copy_range_out_relaxed(dir: &SharedRamDir, offset: u64, dst: &mut [u8]) {
    let mut cursor = offset;
    let mut done = 0usize;
    while done < dst.len() {
        let pfn = cursor >> PAGE_SHIFT;
        let off = (cursor & PAGE_MASK) as usize;
        let count = (dst.len() - done).min(PAGE_SIZE - off);
        match dir.pages.get(&pfn) {
            None => dst[done..done + count].fill(0),
            Some(entry) => entry.copy_data_out_relaxed(off, &mut dst[done..done + count]),
        }
        cursor += count as u64;
        done += count;
    }
}
