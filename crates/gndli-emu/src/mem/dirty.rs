// SPDX-License-Identifier: MIT OR Apache-2.0
//! Dirty-page tracking and `O(dirty_pages)` restoration for [`SoftMmu`].

use std::sync::Arc;

use gndli_core::{AddressSpaceId, FastMap, new_fast_map};

use super::{
    DIRTY_WORDS, L1_MASK, L1_SHIFT, L1Chunk, MAX_PAGE_POOL, PageData, PagePerm, SoftMmu,
    recycle_page,
};

/// Prior state of one page recorded by [`DirtyLog`] before its first mutation.
#[derive(Clone, Debug)]
struct DirtyEntry {
    space: AddressSpaceId,
    pfn: u64,
    prev_page: Option<Arc<PageData>>,
    prev_and: u8,
    prev_or: u8,
}

/// Summary returned by [`SoftMmu::restore_dirty_report`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DirtyRestoreReport {
    /// Number of dirty pages restored (or dropped if newly materialized during the run).
    pub pages_restored: usize,
    /// `true` if any evicted live page or restored snapshot page held
    /// [`PagePerm::IN_CODE_CACHE`], any code page was unmapped/remapped while logging,
    /// or any SMC event remained queued at restore time.
    pub touched_code_page: bool,
}

/// Dirty-page tracker enabling `O(dirty_pages)` memory restoration via [`SoftMmu::restore_dirty`].
#[derive(Clone, Debug)]
pub struct DirtyLog {
    pub(super) active: bool,
    pub(super) evicted_code_page: bool,
    seen: FastMap<(AddressSpaceId, u64), [u64; DIRTY_WORDS]>,
    entries: Vec<DirtyEntry>,
}

impl Default for DirtyLog {
    fn default() -> Self {
        Self {
            active: false,
            evicted_code_page: false,
            seen: new_fast_map(),
            entries: Vec::new(),
        }
    }
}

impl DirtyLog {
    /// Create an inactive, empty dirty log.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Return `true` when the log is currently recording mutations.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.active
    }

    /// Return the number of distinct dirty pages recorded since recording began.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return `true` if no pages have been dirtied.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Clear all recorded entries while preserving `active` status.
    pub fn clear(&mut self) {
        self.evicted_code_page = false;
        self.seen.clear();
        self.entries.clear();
    }

    pub(super) fn contains(&self, space: AddressSpaceId, pfn: u64) -> bool {
        let l1 = pfn >> L1_SHIFT;
        let l2 = (pfn & L1_MASK) as usize;
        let Some(bitmap) = self.seen.get(&(space, l1)) else {
            return false;
        };
        (bitmap[l2 / 64] & (1u64 << (l2 % 64))) != 0
    }

    pub(super) fn record(
        &mut self,
        space: AddressSpaceId,
        pfn: u64,
        prev_page: Option<Arc<PageData>>,
        prev_and: u8,
        prev_or: u8,
    ) {
        if !self.active {
            return;
        }
        let l1 = pfn >> L1_SHIFT;
        let l2 = (pfn & L1_MASK) as usize;
        let word = l2 / 64;
        let bit = 1u64 << (l2 % 64);
        let bitmap = self.seen.entry((space, l1)).or_insert([0u64; DIRTY_WORDS]);
        if (bitmap[word] & bit) != 0 {
            return;
        }
        bitmap[word] |= bit;
        self.entries.push(DirtyEntry {
            space,
            pfn,
            prev_page,
            prev_and,
            prev_or,
        });
    }
}

impl SoftMmu {
    /// Begin recording per-page mutations for subsequent `O(dirty_pages)` [`Self::restore_dirty`].
    pub fn begin_dirty_log(&mut self) {
        self.dirty_log.clear();
        self.dirty_log.active = true;
        self.flush_write_tlb();
    }

    /// Stop recording per-page mutations without clearing existing entries.
    pub fn stop_dirty_log(&mut self) {
        self.dirty_log.active = false;
    }

    /// Borrow the active [`DirtyLog`].
    #[must_use]
    pub const fn dirty_log(&self) -> &DirtyLog {
        &self.dirty_log
    }

    /// Restore all pages recorded since [`Self::begin_dirty_log`] in `O(dirty_pages)` time.
    ///
    /// Returns the number of restored pages and keeps the dirty log active (empty) for
    /// the next fuzzing/TTD iteration if `keep_active` is `true`.
    pub fn restore_dirty(&mut self, keep_active: bool) -> usize {
        self.restore_dirty_report(keep_active).pages_restored
    }

    /// Restore all pages recorded since [`Self::begin_dirty_log`] in `O(dirty_pages)` time,
    /// also reporting whether any restored/evicted page carried [`PagePerm::IN_CODE_CACHE`]
    /// or any SMC event was still queued.
    ///
    /// Keeps the dirty log active (empty) for the next iteration when `keep_active` is `true`.
    pub fn restore_dirty_report(&mut self, keep_active: bool) -> DirtyRestoreReport {
        let mut entries = std::mem::take(&mut self.dirty_log.entries);
        let code_bit = PagePerm::IN_CODE_CACHE.bits();
        let mut touched_code_page = self.has_smc_events() || self.dirty_log.evicted_code_page;
        self.dirty_log.evicted_code_page = false;
        self.dirty_log.seen.clear();
        self.dirty_log.active = keep_active;
        let pages_restored = entries.len();
        while let Some(entry) = entries.pop() {
            let l1 = entry.pfn >> L1_SHIFT;
            let l2 = (entry.pfn & L1_MASK) as usize;
            if (entry.prev_or & code_bit) != 0 {
                touched_code_page = true;
            }
            self.invalidate_tlb_page(entry.space, entry.pfn);
            match entry.prev_page {
                Some(prev) => {
                    let space_mem = self.spaces.entry(entry.space).or_default();
                    let chunk_arc = space_mem
                        .chunks
                        .entry(l1)
                        .or_insert_with(|| Arc::new(L1Chunk::new_empty()));
                    if (chunk_arc.uniform_or[l2] & code_bit) != 0 {
                        touched_code_page = true;
                    }
                    let chunk = Arc::make_mut(chunk_arc);
                    if let Some(old) =
                        chunk.replace_page(l2, Some(prev), entry.prev_and, entry.prev_or)
                    {
                        recycle_page(&mut self.page_pool, old);
                    }
                }
                None => {
                    if let Some(space_mem) = self.spaces.get_mut(&entry.space) {
                        let remove_chunk = if let Some(chunk_arc) = space_mem.chunks.get_mut(&l1) {
                            if (chunk_arc.uniform_or[l2] & code_bit) != 0 {
                                touched_code_page = true;
                            }
                            let chunk = Arc::make_mut(chunk_arc);
                            if let Some(old) =
                                chunk.replace_page(l2, None, entry.prev_and, entry.prev_or)
                            {
                                recycle_page(&mut self.page_pool, old);
                            }
                            chunk.present == 0
                        } else {
                            false
                        };
                        if remove_chunk {
                            let _removed = space_mem.chunks.remove(&l1);
                        }
                    }
                }
            }
        }
        if entries.capacity() <= MAX_PAGE_POOL {
            self.dirty_log.entries = entries;
        }
        self.smc_events.clear();
        if pages_restored > 0 || keep_active {
            self.flush_write_tlb();
        }
        DirtyRestoreReport {
            pages_restored,
            touched_code_page,
        }
    }
}
