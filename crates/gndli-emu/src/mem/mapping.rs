// SPDX-License-Identifier: MIT OR Apache-2.0
//! Page mapping, protection, raw loading, SMC notification, and sparse PFN queries for [`SoftMmu`].

use std::sync::Arc;

use gndli_core::{AddrRange, Address, AddressSpaceId, ProgramView};

use super::shared_route::{SharedMapOp, make_watch_op};
use super::{
    L1_ENTRIES, L1_MASK, L1_SHIFT, L1Chunk, PAGE_MASK, PAGE_SHIFT, PAGE_SIZE, PageData, PagePerm,
    SoftMmu, alloc_zero_page, cow_make_mut_page,
};
use crate::error::{MemAccessFault, MemFaultKind};

impl SoftMmu {
    /// Return all materialized 4 KiB physical PFNs in `space`, sorted in ascending order.
    #[must_use]
    pub fn mapped_pfns_in_space(&self, space: AddressSpaceId) -> Vec<u64> {
        let Some(sm) = self.spaces.get(&space) else {
            return Vec::new();
        };
        let mut pfns = Vec::with_capacity(sm.page_count());
        for (&l1, chunk) in &sm.chunks {
            if chunk.present == 0 {
                continue;
            }
            let base = l1 << L1_SHIFT;
            for l2 in 0..L1_ENTRIES {
                if chunk.is_mapped(l2) {
                    pfns.push(base | (l2 as u64));
                }
            }
        }
        pfns.sort_unstable();
        pfns
    }

    /// Return materialized 4 KiB physical PFNs in `space` excluding canonical shared all-zero
    /// pages recorded in `self.zero_pages` (checked via `Arc::ptr_eq` in `O(1)` per slot), sorted
    /// in ascending order.
    ///
    /// Avoids allocating and sorting untouched zero-page PFNs during snapshot capture and
    /// stale-page clearing. Returned PFNs may still contain all-zero bytes (for example, pages
    /// explicitly written to zero, pages whose permissions were modified after mapping, or pages
    /// restored from another [`SoftMmu`]). Callers that must record permissions for every mapped
    /// page (including untouched canonical zero pages) should keep calling
    /// [`Self::mapped_pfns_in_space`].
    #[must_use]
    pub fn non_zero_mapped_pfns_in_space(&self, space: AddressSpaceId) -> Vec<u64> {
        struct CachedZero<'a> {
            bits: u8,
            page: Option<&'a Arc<PageData>>,
        }

        let Some(sm) = self.spaces.get(&space) else {
            return Vec::new();
        };
        let mut pfns = Vec::new();
        let mut cached: Option<CachedZero<'_>> = None;
        for (&l1, chunk) in &sm.chunks {
            if chunk.present == 0 {
                continue;
            }
            let base = l1 << L1_SHIFT;
            for l2 in 0..L1_ENTRIES {
                if let Some(page) = chunk.pages[l2].as_ref() {
                    let and = chunk.uniform_and[l2];
                    let or = chunk.uniform_or[l2];
                    if and == or {
                        let canon = match &cached {
                            Some(entry) if entry.bits == and => entry.page,
                            _ => {
                                let found = self.zero_pages.get(&and);
                                cached = Some(CachedZero {
                                    bits: and,
                                    page: found,
                                });
                                found
                            }
                        };
                        if canon.is_some_and(|z| Arc::ptr_eq(page, z)) {
                            continue;
                        }
                    }
                    pfns.push(base | (l2 as u64));
                } else if chunk.uniform_or[l2] != 0
                    && let super::HugeHalf::Alloc(ref hb) = chunk.halves[l2 >> 9]
                    && hb.is_written(l2 & (super::HUGE_SUBPAGES - 1))
                {
                    pfns.push(base | (l2 as u64));
                }
            }
        }
        pfns.sort_unstable();
        pfns
    }

    /// Return `true` if any materialized byte inside `[start, end)` in `space` has `PagePerm::MAP`.
    #[must_use]
    pub(crate) fn has_any_mapped_in_range(
        &self,
        space: AddressSpaceId,
        start: u64,
        end: u64,
    ) -> bool {
        if start >= end {
            return false;
        }
        if !self.shared_ram.is_empty() && self.has_any_mapped_shared(space, start, end) {
            return true;
        }
        let Some(sm) = self.spaces.get(&space) else {
            return false;
        };
        let map_bit = PagePerm::MAP.bits();
        let first_pfn = start >> PAGE_SHIFT;
        let last_pfn = (end - 1) >> PAGE_SHIFT;
        let span_pages = last_pfn - first_pfn + 1;
        if span_pages <= 1024 {
            let mut cursor = start;
            while cursor < end {
                let pfn = cursor >> PAGE_SHIFT;
                let off = (cursor & PAGE_MASK) as usize;
                let count = ((end - cursor) as usize).min(PAGE_SIZE - off);
                if let Some(view) = sm.get_page_view(pfn)
                    && (view.or & map_bit) != 0
                    && ((view.and & map_bit) != 0
                        || view.perm[off..off + count]
                            .iter()
                            .any(|&p| (p & map_bit) != 0))
                {
                    return true;
                }
                cursor += count as u64;
            }
            return false;
        }
        let first_l1 = first_pfn >> L1_SHIFT;
        let last_l1 = last_pfn >> L1_SHIFT;
        for (&l1, chunk) in &sm.chunks {
            if l1 < first_l1 || l1 > last_l1 || chunk.present == 0 {
                continue;
            }
            let base = l1 << L1_SHIFT;
            for l2 in 0..L1_ENTRIES {
                let pfn = base | (l2 as u64);
                if pfn < first_pfn || pfn > last_pfn {
                    continue;
                }
                if let Some(view) = chunk.page_view(l2)
                    && (view.or & map_bit) != 0
                {
                    let p_start = pfn << PAGE_SHIFT;
                    let off = start.saturating_sub(p_start) as usize;
                    let p_end = p_start.saturating_add(PAGE_SIZE as u64);
                    let hi = end.min(p_end).saturating_sub(p_start) as usize;
                    if (view.and & map_bit) != 0
                        || view.perm[off..hi].iter().any(|&p| (p & map_bit) != 0)
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Return materialized PFNs intersecting `[start, end)` in `space`, sorted ascending.
    #[must_use]
    pub(crate) fn mapped_pfns_in_range(
        &self,
        space: AddressSpaceId,
        start: u64,
        end: u64,
    ) -> Vec<u64> {
        if start >= end {
            return Vec::new();
        }
        let Some(sm) = self.spaces.get(&space) else {
            return Vec::new();
        };
        let first_pfn = start >> PAGE_SHIFT;
        let last_pfn = (end - 1) >> PAGE_SHIFT;
        let first_l1 = first_pfn >> L1_SHIFT;
        let last_l1 = last_pfn >> L1_SHIFT;
        let mut out = Vec::new();
        for (&l1, chunk) in &sm.chunks {
            if l1 < first_l1 || l1 > last_l1 || chunk.present == 0 {
                continue;
            }
            let base = l1 << L1_SHIFT;
            for l2 in 0..L1_ENTRIES {
                if chunk.is_mapped(l2) {
                    let pfn = base | (l2 as u64);
                    if pfn >= first_pfn && pfn <= last_pfn {
                        out.push(pfn);
                    }
                }
            }
        }
        out.sort_unstable();
        out
    }

    fn push_smc_span(&mut self, space: AddressSpaceId, start: u64, end: u64) {
        if start < end {
            self.smc_events.push(AddrRange { space, start, end });
        }
    }

    /// Map `[addr, addr + len)` with byte permission `perms` (automatically setting `MAP`).
    ///
    /// Newly materialized bytes are zero-filled and keep `INIT` if and only if
    /// `perms.contains(PagePerm::INIT)`. Emits SMC events when overwriting bytes carrying
    /// [`PagePerm::IN_CODE_CACHE`].
    pub fn map_range(
        &mut self,
        addr: Address,
        len: u64,
        perms: PagePerm,
    ) -> Result<(), MemAccessFault> {
        if len == 0 {
            return Ok(());
        }
        let end = checked_end(addr, len)?;
        if self.strict_wx && perms.contains(PagePerm::WRITE | PagePerm::EXEC) {
            return Err(MemAccessFault::Fault {
                addr,
                kind: MemFaultKind::WxViolation,
            });
        }
        if !self.shared_ram.is_empty()
            && self.span_overlaps_shared_ram(addr.space, addr.offset, len)
        {
            return self.route_map_op_shared(addr, len, SharedMapOp::Map(perms));
        }
        let _checked = end;
        self.map_range_private(addr, len, perms)
    }

    pub(super) fn map_range_private(
        &mut self,
        addr: Address,
        len: u64,
        perms: PagePerm,
    ) -> Result<(), MemAccessFault> {
        let end = addr.offset + len;
        let full_perm = perms | PagePerm::MAP;
        let bits = full_perm.bits();
        let code_bit = PagePerm::IN_CODE_CACHE.bits();
        let zero_arc = Arc::clone(
            self.zero_pages
                .entry(bits)
                .or_insert_with(|| Arc::new(PageData::new_uniform(full_perm))),
        );
        let mut cursor = addr.offset;
        let huge_bytes = super::HUGE_PAGE_SIZE as u64;
        while cursor < end {
            if self.hugepage_backing
                && !self.dirty_log.active
                && (cursor & (huge_bytes - 1)) == 0
                && end - cursor >= huge_bytes
            {
                let pfn = cursor >> PAGE_SHIFT;
                let l1 = pfn >> L1_SHIFT;
                let half = ((pfn & L1_MASK) >> 9) as usize;
                let sm = self.spaces.entry(addr.space).or_default();
                let chunk = Arc::make_mut(
                    sm.chunks
                        .entry(l1)
                        .or_insert_with(|| Arc::new(L1Chunk::new_empty())),
                );
                let had_code = chunk.set_zero_huge_half(half, bits, &mut self.page_pool);
                let span_end = cursor + huge_bytes;
                if had_code {
                    self.push_smc_span(addr.space, cursor, span_end);
                }
                cursor = span_end;
                continue;
            }
            let pfn = cursor >> PAGE_SHIFT;
            let off = (cursor & PAGE_MASK) as usize;
            let count = ((end - cursor) as usize).min(PAGE_SIZE - off);
            let span_end = cursor + count as u64;
            if off == 0 && count == PAGE_SIZE {
                let l1 = pfn >> L1_SHIFT;
                let l2 = (pfn & L1_MASK) as usize;
                let sm = self.spaces.entry(addr.space).or_default();
                let chunk = Arc::make_mut(
                    sm.chunks
                        .entry(l1)
                        .or_insert_with(|| Arc::new(L1Chunk::new_empty())),
                );
                let had_code = (chunk.uniform_or[l2] & code_bit) != 0;
                if self.dirty_log.active {
                    let prev = chunk.pages[l2].as_ref().map(Arc::clone);
                    if had_code {
                        self.dirty_log.evicted_code_page = true;
                    }
                    self.dirty_log.record(
                        addr.space,
                        pfn,
                        prev,
                        chunk.uniform_and[l2],
                        chunk.uniform_or[l2],
                    );
                }
                chunk.set_page(l2, Some(Arc::clone(&zero_arc)), bits, bits);
                if had_code {
                    self.push_smc_span(addr.space, cursor, span_end);
                }
            } else {
                let mut evicted_code = false;
                self.mutate_page(addr.space, pfn, true, |page, and, or| {
                    if (*or & code_bit) != 0
                        && page.perm[off..off + count]
                            .iter()
                            .any(|&p| (p & code_bit) != 0)
                    {
                        evicted_code = true;
                    }
                    page.data[off..off + count].fill(0);
                    page.perm[off..off + count].fill(bits);
                    let (na, no) = page.perm_summary();
                    *and = na;
                    *or = no;
                });
                if evicted_code {
                    if self.dirty_log.active {
                        self.dirty_log.evicted_code_page = true;
                    }
                    self.push_smc_span(addr.space, cursor, span_end);
                }
            }
            cursor = span_end;
        }
        self.flush_tlb_all();
        Ok(())
    }

    /// Unmap `[addr, addr + len)`, clearing all permission bits on those bytes and dropping
    /// pages whose bytes are all unmapped. Emits SMC events when unmapping bytes carrying
    /// [`PagePerm::IN_CODE_CACHE`].
    pub fn unmap_range(&mut self, addr: Address, len: u64) -> Result<(), MemAccessFault> {
        if len == 0 {
            return Ok(());
        }
        let end = checked_end(addr, len)?;
        if !self.shared_ram.is_empty()
            && self.span_overlaps_shared_ram(addr.space, addr.offset, len)
        {
            return self.route_map_op_shared(addr, len, SharedMapOp::Unmap);
        }
        let _checked = end;
        self.unmap_range_private(addr, len)
    }

    pub(super) fn unmap_range_private(
        &mut self,
        addr: Address,
        len: u64,
    ) -> Result<(), MemAccessFault> {
        let end = addr.offset + len;
        let code_bit = PagePerm::IN_CODE_CACHE.bits();
        let mut evicted_code = false;
        self.for_each_page_span(addr.space, addr.offset, end, false, |page, off, count| {
            if !evicted_code
                && page.perm[off..off + count]
                    .iter()
                    .any(|&p| (p & code_bit) != 0)
            {
                evicted_code = true;
            }
            page.perm[off..off + count].fill(0);
        });
        if evicted_code {
            if self.dirty_log.active {
                self.dirty_log.evicted_code_page = true;
            }
            self.push_smc_span(addr.space, addr.offset, end);
        }
        self.flush_tlb_all();
        Ok(())
    }

    /// Update `READ | WRITE | EXEC` (and optional `INIT` when `perms.contains(INIT)`)
    /// on `[addr, addr + len)` without zeroing data or losing watchpoint/SMC flags.
    /// Emits SMC events when changing permissions on bytes carrying [`PagePerm::IN_CODE_CACHE`]
    /// such that `EXEC` is cleared.
    pub fn protect_range(
        &mut self,
        addr: Address,
        len: u64,
        perms: PagePerm,
    ) -> Result<(), MemAccessFault> {
        if len == 0 {
            return Ok(());
        }
        let end = checked_end(addr, len)?;
        if self.strict_wx && perms.contains(PagePerm::WRITE | PagePerm::EXEC) {
            return Err(MemAccessFault::Fault {
                addr,
                kind: MemFaultKind::WxViolation,
            });
        }
        if !self.shared_ram.is_empty()
            && self.span_overlaps_shared_ram(addr.space, addr.offset, len)
        {
            return self.route_map_op_shared(addr, len, SharedMapOp::Protect(perms));
        }
        let _checked = end;
        self.protect_range_private(addr, len, perms)
    }

    pub(super) fn protect_range_private(
        &mut self,
        addr: Address,
        len: u64,
        perms: PagePerm,
    ) -> Result<(), MemAccessFault> {
        let end = addr.offset + len;
        let rwx_mask = (PagePerm::READ | PagePerm::WRITE | PagePerm::EXEC).bits();
        let new_rwx = perms.bits() & rwx_mask;
        let add_init = perms.contains(PagePerm::INIT);
        let code_bit = PagePerm::IN_CODE_CACHE.bits();
        let exec_bit = PagePerm::EXEC.bits();
        let strips_exec = (new_rwx & exec_bit) == 0;
        let mut invalidated_code = false;
        self.for_each_page_span(addr.space, addr.offset, end, false, |page, off, count| {
            for slot in &mut page.perm[off..off + count] {
                if (*slot & PagePerm::MAP.bits()) != 0 {
                    if strips_exec && (*slot & code_bit) != 0 && (*slot & exec_bit) != 0 {
                        invalidated_code = true;
                    }
                    *slot = (*slot & !rwx_mask) | new_rwx;
                    if add_init {
                        *slot |= PagePerm::INIT.bits();
                    }
                }
            }
        });
        if invalidated_code {
            if self.dirty_log.active {
                self.dirty_log.evicted_code_page = true;
            }
            self.push_smc_span(addr.space, addr.offset, end);
        }
        self.flush_tlb_all();
        Ok(())
    }

    /// Set `PagePerm::INIT` on `[addr, addr + len)` for mapped bytes.
    pub fn set_init_range(
        &mut self,
        addr: Address,
        len: u64,
        initialized: bool,
    ) -> Result<(), MemAccessFault> {
        if len == 0 {
            return Ok(());
        }
        let end = checked_end(addr, len)?;
        if !self.shared_ram.is_empty()
            && self.span_overlaps_shared_ram(addr.space, addr.offset, len)
        {
            return self.route_map_op_shared(addr, len, SharedMapOp::SetInit(initialized));
        }
        let _checked = end;
        self.set_init_range_private(addr, len, initialized)
    }

    pub(super) fn set_init_range_private(
        &mut self,
        addr: Address,
        len: u64,
        initialized: bool,
    ) -> Result<(), MemAccessFault> {
        let end = addr.offset + len;
        let bit = PagePerm::INIT.bits();
        self.for_each_page_span(addr.space, addr.offset, end, false, |page, off, count| {
            for slot in &mut page.perm[off..off + count] {
                if (*slot & PagePerm::MAP.bits()) != 0 {
                    if initialized {
                        *slot |= bit;
                    } else {
                        *slot &= !bit;
                    }
                }
            }
        });
        self.flush_tlb_all();
        Ok(())
    }

    /// Unmap every page in `space` and flush all TLBs (used by user-mode `execve`).
    ///
    /// When the dirty log is active, records every removed materialized page so
    /// [`Self::restore_dirty_report`] restores the cleared space completely.
    pub fn clear_space(&mut self, space: AddressSpaceId) {
        if let Some(removed) = self.spaces.remove(&space) {
            let bit = PagePerm::IN_CODE_CACHE.bits();
            let mut l1_keys: Vec<u64> = removed.chunks.keys().copied().collect();
            l1_keys.sort_unstable();
            let mut had_code = false;
            for l1 in l1_keys {
                let chunk = &removed.chunks[&l1];
                let base = l1 << L1_SHIFT;
                for l2 in 0..L1_ENTRIES {
                    if chunk.is_mapped(l2) {
                        let or = chunk.uniform_or[l2];
                        if (or & bit) != 0 {
                            had_code = true;
                        }
                        if self.dirty_log.active {
                            self.dirty_log.record(
                                space,
                                base | (l2 as u64),
                                chunk.clone_page_arc(l2),
                                chunk.uniform_and[l2],
                                or,
                            );
                        }
                    }
                }
            }
            if had_code {
                if self.dirty_log.active {
                    self.dirty_log.evicted_code_page = true;
                }
                self.record_code_space_invalidation(space);
            }
        }
        self.flush_tlb_all();
    }

    /// Queue a full-range SMC invalidation event for `space` so any attached JIT flushes stale
    /// translations across address-space switches (`fork`/`wait4`/`execve`).
    pub fn record_code_space_invalidation(&mut self, space: AddressSpaceId) {
        self.smc_events.push(AddrRange {
            space,
            start: 0,
            end: u64::MAX,
        });
    }

    /// Set or clear read/write watchpoints on `[addr, addr + len)`.
    pub fn set_watchpoint(
        &mut self,
        addr: Address,
        len: u64,
        read: bool,
        write: bool,
        enabled: bool,
    ) -> Result<(), MemAccessFault> {
        if len == 0 || (!read && !write) {
            return Ok(());
        }
        let end = checked_end(addr, len)?;
        if !self.shared_ram.is_empty()
            && self.span_overlaps_shared_ram(addr.space, addr.offset, len)
        {
            return self.route_map_op_shared(
                addr,
                len,
                SharedMapOp::Watch(make_watch_op(read, write, enabled)),
            );
        }
        let _checked = end;
        self.set_watchpoint_private(addr, len, read, write, enabled)
    }

    pub(super) fn set_watchpoint_private(
        &mut self,
        addr: Address,
        len: u64,
        read: bool,
        write: bool,
        enabled: bool,
    ) -> Result<(), MemAccessFault> {
        let end = addr.offset + len;
        let mut bits = 0u8;
        if read {
            bits |= PagePerm::READ_WATCH.bits();
        }
        if write {
            bits |= PagePerm::WRITE_WATCH.bits();
        }
        self.for_each_page_span(addr.space, addr.offset, end, false, |page, off, count| {
            for slot in &mut page.perm[off..off + count] {
                if enabled {
                    *slot |= bits;
                } else {
                    *slot &= !bits;
                }
            }
        });
        self.flush_tlb_all();
        Ok(())
    }

    /// Toggle watchpoint bits in place on already-watchpointed private pages without recomputing
    /// `uniform_or` or flushing the TLB.
    ///
    /// Intended strictly for short-lived single-instruction MMIO watchpoint bypasses where the
    /// caller restores the watchpoint bits before returning. Because `uniform_or` retains both
    /// `READ_WATCH` and `WRITE_WATCH`, the touched pages remain ineligible for `SoftMmu` and JIT
    /// TLB caching during the bypass. Returns `Ok(false)` when any touched page is shared, absent,
    /// dirty-logged, or lacks `READ_WATCH | WRITE_WATCH` in `uniform_or`.
    pub fn set_watchpoint_transient(
        &mut self,
        addr: Address,
        len: u64,
        read: bool,
        write: bool,
        enabled: bool,
    ) -> Result<bool, MemAccessFault> {
        if len == 0 || (!read && !write) {
            return Ok(true);
        }
        let end = checked_end(addr, len)?;
        if self.dirty_log.active
            || (!self.shared_ram.is_empty()
                && self.span_overlaps_shared_ram(addr.space, addr.offset, len))
        {
            return Ok(false);
        }
        let required_or = (PagePerm::READ_WATCH | PagePerm::WRITE_WATCH).bits();
        let Some(sm) = self.spaces.get(&addr.space) else {
            return Ok(false);
        };
        let mut cursor = addr.offset;
        while cursor < end {
            let pfn = cursor >> PAGE_SHIFT;
            let l1 = pfn >> L1_SHIFT;
            let l2 = (pfn & L1_MASK) as usize;
            let Some(chunk) = sm.chunks.get(&l1) else {
                return Ok(false);
            };
            if !chunk.is_mapped(l2) || (chunk.uniform_or[l2] & required_or) != required_or {
                return Ok(false);
            }
            let off = (cursor & PAGE_MASK) as usize;
            let count = ((end - cursor) as usize).min(PAGE_SIZE - off);
            cursor += count as u64;
        }
        let mut bits = 0u8;
        if read {
            bits |= PagePerm::READ_WATCH.bits();
        }
        if write {
            bits |= PagePerm::WRITE_WATCH.bits();
        }
        let mut cursor = addr.offset;
        while cursor < end {
            let pfn = cursor >> PAGE_SHIFT;
            let off = (cursor & PAGE_MASK) as usize;
            let count = ((end - cursor) as usize).min(PAGE_SIZE - off);
            self.mutate_page(addr.space, pfn, false, |page, _and, _or| {
                for slot in &mut page.perm[off..off + count] {
                    if enabled {
                        *slot |= bits;
                    } else {
                        *slot &= !bits;
                    }
                }
            });
            cursor += count as u64;
        }
        Ok(true)
    }

    /// Load all segments from a [`gndli_core::ProgramView`] into this `SoftMmu`.
    ///
    /// Rounds previously unmapped head/tail segment boundaries to `4 KiB` pages (matching OS
    /// `PT_LOAD` mapping and [`crate::LinuxUserEnv`] `execve`) so tail `.data`/`.bss`/`.rodata`
    /// pages carry uniform permissions for inline JIT TLB caching, while still applying each
    /// segment's exact `[start, end)` permissions and bytes on top when segments share a page.
    pub fn load_from_program_view(&mut self, view: &ProgramView) -> Result<(), MemAccessFault> {
        if self.shared_ram.is_empty() {
            for seg in view.segments() {
                let len = seg.range.len();
                if len == 0 {
                    continue;
                }
                let mut base_perm = PagePerm::from_core(seg.perms);
                if seg.zero_fill {
                    base_perm |= PagePerm::INIT;
                }
                let space = seg.range.space;
                let start = seg.range.start;
                let end = seg.range.end;
                let page_start = start & !PAGE_MASK;
                let mut head_padded = false;
                // Never pad down into address 0 for a segment starting strictly inside page 0
                // (`0 < start < 4096`) so NULL dereferences continue faulting as `Unmapped`.
                if page_start > 0
                    && page_start < start
                    && self
                        .spaces
                        .get(&space)
                        .and_then(|s| s.get_page_view(page_start >> PAGE_SHIFT))
                        .is_none()
                {
                    self.map_range(
                        Address::new(space, page_start),
                        start - page_start,
                        base_perm,
                    )?;
                    head_padded = true;
                }
                if let Some(page_end) = end.checked_add(PAGE_MASK).map(|v| v & !PAGE_MASK)
                    && page_end > end
                {
                    let tail_pfn = end >> PAGE_SHIFT;
                    let same_as_head = head_padded && tail_pfn == (page_start >> PAGE_SHIFT);
                    let tail_empty = self
                        .spaces
                        .get(&space)
                        .and_then(|s| s.get_page_view(tail_pfn))
                        .is_none();
                    if same_as_head || tail_empty {
                        self.map_range(Address::new(space, end), page_end - end, base_perm)?;
                    }
                }
            }
        }
        for seg in view.segments() {
            let mut base_perm = PagePerm::from_core(seg.perms);
            if seg.zero_fill {
                base_perm |= PagePerm::INIT;
            }
            self.map_range(seg.range.start_addr(), seg.range.len(), base_perm)?;
            if !seg.bytes.is_empty() {
                self.write_bytes_raw(seg.range.start_addr(), &seg.bytes, true)?;
            }
        }
        Ok(())
    }

    /// Write raw bytes bypassing `WRITE` permission and watchpoints (for host loading).
    ///
    /// Emits SMC events when mutating any byte carrying [`PagePerm::IN_CODE_CACHE`] whose value
    /// actually changes.
    pub fn write_bytes_raw(
        &mut self,
        addr: Address,
        data: &[u8],
        mark_init: bool,
    ) -> Result<(), MemAccessFault> {
        if data.is_empty() {
            return Ok(());
        }
        let end = checked_end(addr, data.len() as u64)?;
        if !self.shared_ram.is_empty()
            && self.span_overlaps_shared_ram(addr.space, addr.offset, data.len() as u64)
        {
            self.write_phys_raw_shared_or_mixed(addr, data, mark_init, false)?;
            self.flush_tlb_all();
            return Ok(());
        }
        let _checked = end;
        self.write_bytes_raw_private(addr, data, mark_init)
    }

    pub(super) fn write_bytes_raw_private(
        &mut self,
        addr: Address,
        data: &[u8],
        mark_init: bool,
    ) -> Result<(), MemAccessFault> {
        let end = addr.offset + data.len() as u64;
        let code_bit = PagePerm::IN_CODE_CACHE.bits();
        let mut cursor = addr.offset;
        let mut src_off = 0usize;
        let allow_alloc_zero = data.len() >= 256 * 1024;
        while cursor < end {
            let pfn = cursor >> PAGE_SHIFT;
            let page_off = (cursor & PAGE_MASK) as usize;
            let count = ((end - cursor) as usize).min(PAGE_SIZE - page_off);
            let slice = &data[src_off..src_off + count];
            let mut touched_code = false;
            if self
                .try_write_huge_in_place(
                    addr.space,
                    pfn,
                    page_off,
                    slice,
                    mark_init,
                    allow_alloc_zero,
                )
                .is_none()
            {
                self.mutate_page(addr.space, pfn, true, |page, and, or| {
                    if (*or & code_bit) != 0 {
                        for i in 0..count {
                            if (page.perm[page_off + i] & code_bit) != 0
                                && page.data[page_off + i] != slice[i]
                            {
                                touched_code = true;
                                break;
                            }
                        }
                    }
                    page.data[page_off..page_off + count].copy_from_slice(slice);
                    if mark_init {
                        page.perm[page_off..page_off + count]
                            .iter_mut()
                            .for_each(|p| {
                                *p |= PagePerm::INIT.bits();
                            });
                        *or |= PagePerm::INIT.bits();
                        if count == PAGE_SIZE {
                            *and |= PagePerm::INIT.bits();
                        }
                    }
                });
            }
            let span_end = cursor + count as u64;
            if touched_code {
                if self.dirty_log.active {
                    self.dirty_log.evicted_code_page = true;
                }
                self.push_smc_span(addr.space, cursor, span_end);
            }
            cursor = span_end;
            src_off += count;
        }
        self.flush_tlb_all();
        Ok(())
    }

    pub(super) fn mutate_page<F>(&mut self, space: AddressSpaceId, pfn: u64, create: bool, f: F)
    where
        F: FnOnce(&mut PageData, &mut u8, &mut u8),
    {
        self.mutate_page_inner(space, pfn, create, true, f);
    }

    /// Mutate an existing page in place (preserving CoW isolation and read/exec TLB coherence)
    /// without recording it into [`super::DirtyLog`]. Used strictly for non-architectural host
    /// metadata updates such as setting [`PagePerm::IN_CODE_CACHE`].
    pub(super) fn mutate_page_unlogged<F>(&mut self, space: AddressSpaceId, pfn: u64, f: F)
    where
        F: FnOnce(&mut PageData, &mut u8, &mut u8),
    {
        self.mutate_page_inner(space, pfn, false, false, f);
    }

    fn mutate_page_inner<F>(
        &mut self,
        space: AddressSpaceId,
        pfn: u64,
        create: bool,
        record_dirty: bool,
        f: F,
    ) where
        F: FnOnce(&mut PageData, &mut u8, &mut u8),
    {
        self.invalidate_read_tlb_page(space, pfn);
        let l1 = pfn >> L1_SHIFT;
        let l2 = (pfn & L1_MASK) as usize;
        if !create {
            let Some(sm) = self.spaces.get_mut(&space) else {
                return;
            };
            let Some(chunk_arc) = sm.chunks.get_mut(&l1) else {
                return;
            };
            if !chunk_arc.is_mapped(l2) {
                return;
            }
        }
        let sm = self.spaces.entry(space).or_default();
        let chunk_arc = sm
            .chunks
            .entry(l1)
            .or_insert_with(|| Arc::new(L1Chunk::new_empty()));
        let chunk = Arc::make_mut(chunk_arc);
        if record_dirty && self.dirty_log.active {
            let prev = chunk.pages[l2].as_ref().map(Arc::clone);
            self.dirty_log.record(
                space,
                pfn,
                prev,
                chunk.uniform_and[l2],
                chunk.uniform_or[l2],
            );
        }
        let page_arc = if chunk.pages[l2].is_none() {
            if chunk.is_mapped(l2) {
                chunk.materialize_overlay(l2, &mut self.page_pool);
                self.tlb_epoch = self.tlb_epoch.wrapping_add(1).max(1);
                chunk.pages[l2].as_mut().expect("materialized above")
            } else {
                chunk.present += 1;
                if chunk.halves[l2 >> 9].is_active() {
                    chunk.quarter_overlays[l2 >> 8] += 1;
                }
                let fresh = alloc_zero_page(&mut self.page_pool, PagePerm::empty());
                chunk.pages[l2].insert(fresh)
            }
        } else {
            chunk.pages[l2].as_mut().expect("checked Some above")
        };
        let page = cow_make_mut_page(&mut self.page_pool, page_arc, &mut self.tlb_epoch);
        let old_and = chunk.uniform_and[l2];
        let old_or = chunk.uniform_or[l2];
        let mut and = old_and;
        let mut or = old_or;
        f(page, &mut and, &mut or);
        chunk.update_quarter_perm_counters(l2, old_and, old_or, and, or);
        chunk.uniform_and[l2] = and;
        chunk.uniform_or[l2] = or;
    }

    pub(super) fn for_each_page_span<F>(
        &mut self,
        space: AddressSpaceId,
        start: u64,
        end: u64,
        create: bool,
        mut f: F,
    ) where
        F: FnMut(&mut PageData, usize, usize),
    {
        if start >= end {
            return;
        }
        if !create {
            let first_pfn = start >> PAGE_SHIFT;
            let last_pfn = (end - 1) >> PAGE_SHIFT;
            if last_pfn - first_pfn + 1 > (L1_ENTRIES as u64) {
                let first_l1 = first_pfn >> L1_SHIFT;
                let last_l1 = last_pfn >> L1_SHIFT;
                let mut present_pfns = Vec::new();
                if let Some(sm) = self.spaces.get(&space) {
                    for (&l1, chunk) in &sm.chunks {
                        if l1 < first_l1 || l1 > last_l1 || chunk.present == 0 {
                            continue;
                        }
                        let base = l1 << L1_SHIFT;
                        for l2 in 0..L1_ENTRIES {
                            if !chunk.is_mapped(l2) {
                                continue;
                            }
                            let pfn = base | (l2 as u64);
                            if pfn >= first_pfn && pfn <= last_pfn {
                                present_pfns.push(pfn);
                            }
                        }
                    }
                }
                present_pfns.sort_unstable();
                for pfn in present_pfns {
                    let page_lo = pfn << PAGE_SHIFT;
                    let page_hi = page_lo.saturating_add(PAGE_SIZE as u64);
                    let lo = start.max(page_lo);
                    let hi = end.min(page_hi);
                    let off = (lo - page_lo) as usize;
                    let count = (hi - lo) as usize;
                    self.mutate_page_span_and_prune(space, pfn, false, off, count, &mut f);
                }
                return;
            }
        }
        let mut cursor = start;
        while cursor < end {
            let pfn = cursor >> PAGE_SHIFT;
            let off = (cursor & PAGE_MASK) as usize;
            let count = ((end - cursor) as usize).min(PAGE_SIZE - off);
            self.mutate_page_span_and_prune(space, pfn, create, off, count, &mut f);
            cursor += count as u64;
        }
    }

    fn mutate_page_span_and_prune<F>(
        &mut self,
        space: AddressSpaceId,
        pfn: u64,
        create: bool,
        off: usize,
        count: usize,
        f: &mut F,
    ) where
        F: FnMut(&mut PageData, usize, usize),
    {
        let mut drop_empty = false;
        self.mutate_page(space, pfn, create, |page, and, or| {
            f(page, off, count);
            let (new_and, new_or) = page.perm_summary();
            *and = new_and;
            *or = new_or;
            if new_or == 0 {
                drop_empty = true;
            }
        });
        if drop_empty {
            let l1 = pfn >> L1_SHIFT;
            let l2 = (pfn & L1_MASK) as usize;
            if let Some(sm) = self.spaces.get_mut(&space) {
                let remove_chunk = if let Some(chunk_arc) = sm.chunks.get_mut(&l1) {
                    let chunk = Arc::make_mut(chunk_arc);
                    chunk.set_page(l2, None, 0, 0);
                    chunk.present == 0
                } else {
                    false
                };
                if remove_chunk {
                    let _removed = sm.chunks.remove(&l1);
                }
            }
        }
    }
}

#[inline]
pub(super) fn checked_end(addr: Address, len: u64) -> Result<u64, MemAccessFault> {
    addr.offset.checked_add(len).ok_or(MemAccessFault::Fault {
        addr,
        kind: MemFaultKind::AddressOverflow,
    })
}

#[inline]
pub(super) const fn classify_read_fault(perm_bits: u8, check_exec: bool) -> MemFaultKind {
    if (perm_bits & PagePerm::MAP.bits()) == 0 {
        MemFaultKind::Unmapped
    } else if check_exec && (perm_bits & PagePerm::EXEC.bits()) == 0 {
        MemFaultKind::NoExec
    } else if (perm_bits & PagePerm::READ.bits()) == 0 {
        MemFaultKind::NoRead
    } else {
        MemFaultKind::Uninitialized
    }
}
