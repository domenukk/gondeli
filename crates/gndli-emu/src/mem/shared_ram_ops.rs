// SPDX-License-Identifier: MIT OR Apache-2.0
//! Mapping, protection, code-tracking, fetch, and undo operations for [`SharedRamRegion`].

use std::sync::Arc;

use super::shared_ram::{
    FaultOrigin, SharedPageEntry, SharedRamDir, SharedRamRegion, SharedSmcSpan, WatchpointOp,
};
use super::shared_ram_gate::{
    AllGatesGuard, GateBacking, fits_single_line, gate_index, read_lock, write_lock,
};
use super::{PAGE_MASK, PAGE_SHIFT, PAGE_SIZE, PagePerm, classify_read_fault};
use crate::error::{MemAccessFault, MemFaultKind};

pub(super) struct SharedUndoBytes {
    pub(super) data: Vec<u8>,
    pub(super) perm: Vec<u8>,
}

struct FetchScan {
    fetched: usize,
    all_marked: bool,
}

fn fetch_from_inner(
    guard: &SharedRamDir,
    origin: FaultOrigin,
    offset: u64,
    buf: &mut [u8],
    check_exec: bool,
    check_code_mark: bool,
) -> Result<FetchScan, MemAccessFault> {
    if offset >= guard.size {
        return Err(MemAccessFault::Fault {
            addr: origin.addr(offset),
            kind: MemFaultKind::Unmapped,
        });
    }
    let mut req = (PagePerm::MAP | PagePerm::READ).bits();
    if check_exec {
        req |= PagePerm::EXEC.bits();
    }
    let code_bit = PagePerm::IN_CODE_CACHE.bits();
    let avail = (guard.size - offset).min(buf.len() as u64) as usize;
    let def = guard.default_bits();
    let mut fetched = 0usize;
    let mut all_marked = true;
    let mut cursor = offset;
    while fetched < avail {
        let pfn = cursor >> PAGE_SHIFT;
        let off = (cursor & PAGE_MASK) as usize;
        let take = (avail - fetched).min(PAGE_SIZE - off);
        match guard.pages.get(&pfn) {
            None => {
                if (def & req) != req {
                    if fetched > 0 {
                        break;
                    }
                    return Err(MemAccessFault::Fault {
                        addr: origin.addr(cursor),
                        kind: classify_read_fault(def, check_exec),
                    });
                }
                if check_code_mark && (def & code_bit) == 0 {
                    all_marked = false;
                }
                buf[fetched..fetched + take].fill(0);
                fetched += take;
            }
            Some(entry) if (entry.summary().and & req) == req => {
                if check_code_mark && all_marked {
                    let summary = entry.summary();
                    if (summary.and & code_bit) == 0
                        && ((summary.or & code_bit) == 0
                            || (0..take).any(|i| (entry.byte_perm(off + i) & code_bit) == 0))
                    {
                        all_marked = false;
                    }
                }
                entry.copy_data_out_relaxed(off, &mut buf[fetched..fetched + take]);
                fetched += take;
            }
            Some(entry) => {
                for i in 0..take {
                    let p = entry.byte_perm(off + i);
                    if (p & req) != req {
                        if fetched > 0 {
                            return Ok(FetchScan {
                                fetched,
                                all_marked,
                            });
                        }
                        return Err(MemAccessFault::Fault {
                            addr: origin.addr(cursor + i as u64),
                            kind: classify_read_fault(p, check_exec),
                        });
                    }
                    if check_code_mark && (p & code_bit) == 0 {
                        all_marked = false;
                    }
                    buf[fetched] = entry.byte_data_relaxed(off + i);
                    fetched += 1;
                }
            }
        }
        cursor += take as u64;
    }
    Ok(FetchScan {
        fetched,
        all_marked,
    })
}

fn mark_code_locked(
    guard: &mut SharedRamDir,
    gates: &mut AllGatesGuard<'_>,
    offset: u64,
    end: u64,
) {
    let bit = PagePerm::IN_CODE_CACHE.bits();
    let mut cursor = offset;
    while cursor < end {
        let pfn = cursor >> PAGE_SHIFT;
        let off = (cursor & PAGE_MASK) as usize;
        let count = ((end - cursor) as usize).min(PAGE_SIZE - off);
        let already = match guard.pages.get(&pfn) {
            None => (guard.default_bits() & bit) != 0,
            Some(SharedPageEntry::ZeroUniform(p)) => (*p & bit) != 0,
            Some(SharedPageEntry::Data(s)) => {
                (s.summary.and & bit) != 0
                    || ((s.summary.or & bit) != 0
                        && s.page.perm[off..off + count]
                            .iter()
                            .all(|&p| (p & bit) != 0))
            }
        };
        if !already {
            guard.mutate_data_page(gates, pfn, false, |page, summary| {
                for slot in &mut page.perm[off..off + count] {
                    *slot |= bit;
                }
                *summary = page.perm_summary();
            });
        }
        cursor += count as u64;
    }
}

fn fetch_from_backing(
    backing: &GateBacking,
    origin: FaultOrigin,
    offset: u64,
    off: usize,
    dst: &mut [u8],
    check_exec: bool,
    check_code_mark: bool,
) -> Result<FetchScan, MemAccessFault> {
    let mut req = (PagePerm::MAP | PagePerm::READ).bits();
    if check_exec {
        req |= PagePerm::EXEC.bits();
    }
    let code_bit = PagePerm::IN_CODE_CACHE.bits();
    let take = dst.len();
    match backing {
        GateBacking::Zero(p) => {
            if (*p & req) != req {
                return Err(MemAccessFault::Fault {
                    addr: origin.addr(offset),
                    kind: classify_read_fault(*p, check_exec),
                });
            }
            let all_marked = !check_code_mark || (*p & code_bit) != 0;
            dst.fill(0);
            Ok(FetchScan {
                fetched: take,
                all_marked,
            })
        }
        GateBacking::Data(entry) => {
            if (entry.summary.and & req) == req {
                let all_marked = if check_code_mark {
                    (entry.summary.and & code_bit) != 0
                        || ((entry.summary.or & code_bit) != 0
                            && (0..take).all(|i| (entry.page.perm[off + i] & code_bit) != 0))
                } else {
                    true
                };
                entry.page.copy_out_acquire(off, dst);
                return Ok(FetchScan {
                    fetched: take,
                    all_marked,
                });
            }
            let mut fetched = 0usize;
            let mut all_marked = true;
            for i in 0..take {
                let p = entry.page.perm[off + i];
                if (p & req) != req {
                    if fetched > 0 {
                        break;
                    }
                    return Err(MemAccessFault::Fault {
                        addr: origin.addr(offset + i as u64),
                        kind: classify_read_fault(p, check_exec),
                    });
                }
                if check_code_mark && (p & code_bit) == 0 {
                    all_marked = false;
                }
                fetched += 1;
            }
            entry.page.copy_out_acquire(off, &mut dst[..fetched]);
            Ok(FetchScan {
                fetched,
                all_marked,
            })
        }
    }
}

impl SharedRamRegion {
    pub(super) fn fetch_bytes_at(
        &self,
        origin: FaultOrigin,
        offset: u64,
        buf: &mut [u8],
        check_exec: bool,
        mark_code: bool,
    ) -> Result<usize, MemAccessFault> {
        if buf.is_empty() {
            return Ok(0);
        }
        let size = self.size();
        if offset >= size {
            return Err(MemAccessFault::Fault {
                addr: origin.addr(offset),
                kind: MemFaultKind::Unmapped,
            });
        }
        let avail = (size - offset).min(buf.len() as u64) as usize;
        if fits_single_line(offset, avail) {
            let pfn = offset >> PAGE_SHIFT;
            let off = (offset & PAGE_MASK) as usize;
            let gidx = gate_index(offset);
            let fast = {
                let guard = read_lock(&self.state.gates[gidx].lock);
                guard.get(pfn).map(|backing| {
                    fetch_from_backing(
                        backing,
                        origin,
                        offset,
                        off,
                        &mut buf[..avail],
                        check_exec,
                        mark_code,
                    )
                })
            };
            let scan = match fast {
                Some(res) => res?,
                None => {
                    let mut wguard = write_lock(&self.state.gates[gidx].lock);
                    if wguard.get(pfn).is_none() {
                        let backing = self.read_dir().make_gate_backing(pfn);
                        wguard.insert(pfn, backing);
                    }
                    let Some(backing) = wguard.get(pfn) else {
                        unreachable!();
                    };
                    fetch_from_backing(
                        backing,
                        origin,
                        offset,
                        off,
                        &mut buf[..avail],
                        check_exec,
                        mark_code,
                    )?
                }
            };
            if !mark_code || scan.all_marked || scan.fetched == 0 {
                return Ok(scan.fetched);
            }
        }
        if !mark_code {
            let guard = self.lock_consistent_read();
            let scan = fetch_from_inner(&guard.dir, origin, offset, buf, check_exec, false)?;
            return Ok(scan.fetched);
        }
        // Re-fetch and set `IN_CODE_CACHE` under the exclusive all-gates write lock so no
        // concurrent peer write can slip between reading instruction bytes and arming SMC tracking.
        let mut ex = self.lock_exclusive();
        let scan = fetch_from_inner(&ex.dir, origin, offset, buf, check_exec, false)?;
        if scan.fetched > 0 {
            mark_code_locked(
                &mut ex.dir,
                &mut ex.gates,
                offset,
                offset + scan.fetched as u64,
            );
        }
        Ok(scan.fetched)
    }

    fn fill_range_at(
        &self,
        origin: FaultOrigin,
        offset: u64,
        len: u64,
        new_perm: PagePerm,
        zero_data: bool,
    ) -> Result<bool, MemAccessFault> {
        if len == 0 {
            return Ok(false);
        }
        let mut ex = self.lock_exclusive();
        let end = ex.dir.check_bounds(origin, offset, len)?;
        let bits = new_perm.bits();
        let code_bit = PagePerm::IN_CODE_CACHE.bits();
        if !ex.dir.dirty_active && offset == 0 && len == ex.dir.size {
            let had_code = !ex.dir.code_pages.is_empty() || (ex.dir.default_bits() & code_bit) != 0;
            if zero_data || bits == 0 || ex.dir.pages.is_empty() {
                ex.dir.pages.clear();
                ex.dir.code_pages.clear();
                ex.dir.default_perm = new_perm;
                ex.dir.bump_tlb_epoch();
                ex.gates.clear_all();
                self.bump_data_version();
                if had_code {
                    self.bump_smc_epoch();
                }
                return Ok(had_code);
            }
        }
        let mut had_code = false;
        let mut cursor = offset;
        while cursor < end {
            let pfn = cursor >> PAGE_SHIFT;
            let off = (cursor & PAGE_MASK) as usize;
            let count = ((end - cursor) as usize).min(PAGE_SIZE - off);
            if off == 0 && count == PAGE_SIZE {
                let prev_code = ex.dir.pages.get(&pfn).map_or(
                    (ex.dir.default_bits() & code_bit) != 0,
                    SharedPageEntry::has_code,
                );
                had_code |= prev_code;
                ex.dir.record_dirty_if_active(pfn);
                ex.dir
                    .set_entry_or_prune(&mut ex.gates, pfn, SharedPageEntry::ZeroUniform(bits));
            } else {
                ex.dir
                    .mutate_data_page(&mut ex.gates, pfn, true, |page, summary| {
                        if summary.has_code()
                            && page.perm[off..off + count]
                                .iter()
                                .any(|&p| (p & code_bit) != 0)
                        {
                            had_code = true;
                        }
                        if zero_data {
                            page.fill_zero_relaxed(off, count);
                        }
                        page.perm[off..off + count].fill(bits);
                        *summary = page.perm_summary();
                    });
            }
            cursor += count as u64;
        }
        self.bump_data_version();
        if had_code {
            self.note_smc(&mut ex.dir);
        }
        Ok(had_code)
    }

    /// Map `[offset, offset + len)` with zeroed bytes and permission `perms | PagePerm::MAP`.
    pub fn map_range(&self, offset: u64, len: u64, perms: PagePerm) -> Result<(), MemAccessFault> {
        let _smc = self.map_range_at(FaultOrigin::DETACHED, offset, len, perms)?;
        Ok(())
    }

    pub(super) fn map_range_at(
        &self,
        origin: FaultOrigin,
        offset: u64,
        len: u64,
        perms: PagePerm,
    ) -> Result<bool, MemAccessFault> {
        let clean_perms = (perms - PagePerm::IN_CODE_CACHE) | PagePerm::MAP;
        self.fill_range_at(origin, offset, len, clean_perms, true)
    }

    /// Unmap `[offset, offset + len)`, clearing all permission bits on those bytes.
    pub fn unmap_range(&self, offset: u64, len: u64) -> Result<(), MemAccessFault> {
        let _smc = self.unmap_range_at(FaultOrigin::DETACHED, offset, len)?;
        Ok(())
    }

    pub(super) fn unmap_range_at(
        &self,
        origin: FaultOrigin,
        offset: u64,
        len: u64,
    ) -> Result<bool, MemAccessFault> {
        self.fill_range_at(origin, offset, len, PagePerm::empty(), false)
    }

    /// Update `READ | WRITE | EXEC` (and add `INIT` when set in `perms`) on `[offset, offset + len)`
    /// without zeroing data or stripping watchpoint/`IN_CODE_CACHE` flags.
    ///
    /// Bumps `data_version`, and also bumps `smc_epoch` when stripping `EXEC` from any byte
    /// carrying [`PagePerm::IN_CODE_CACHE`].
    pub fn protect_range(
        &self,
        offset: u64,
        len: u64,
        perms: PagePerm,
    ) -> Result<(), MemAccessFault> {
        let _smc = self.protect_range_at(FaultOrigin::DETACHED, offset, len, perms)?;
        Ok(())
    }

    pub(super) fn protect_range_at(
        &self,
        origin: FaultOrigin,
        offset: u64,
        len: u64,
        perms: PagePerm,
    ) -> Result<bool, MemAccessFault> {
        if len == 0 {
            return Ok(false);
        }
        let mut ex = self.lock_exclusive();
        let end = ex.dir.check_bounds(origin, offset, len)?;
        let rwx_mask = (PagePerm::READ | PagePerm::WRITE | PagePerm::EXEC).bits();
        let new_rwx = perms.bits() & rwx_mask;
        let add_init = perms.contains(PagePerm::INIT);
        let map_bit = PagePerm::MAP.bits();
        let code_bit = PagePerm::IN_CODE_CACHE.bits();
        let exec_bit = PagePerm::EXEC.bits();
        let strips_exec = (new_rwx & exec_bit) == 0;
        let update_byte = |slot: u8| -> (u8, bool) {
            if (slot & map_bit) == 0 {
                return (slot, false);
            }
            let inv = strips_exec && (slot & code_bit) != 0 && (slot & exec_bit) != 0;
            let mut next = (slot & !rwx_mask) | new_rwx;
            if add_init {
                next |= PagePerm::INIT.bits();
            }
            (next, inv)
        };
        if !ex.dir.dirty_active && offset == 0 && len == ex.dir.size {
            ex.gates.clear_all();
            let (next_def, def_inv) = update_byte(ex.dir.default_bits());
            let mut invalidated_code = def_inv;
            ex.dir.default_perm = PagePerm::from_bits_retain(next_def);
            ex.dir.bump_tlb_epoch();
            let write_gen = ex.dir.write_gen;
            let keys: Vec<u64> = ex.dir.pages.keys().copied().collect();
            for pfn in keys {
                let Some(entry) = ex.dir.pages.remove(&pfn) else {
                    continue;
                };
                match entry {
                    SharedPageEntry::ZeroUniform(p) => {
                        let (next, inv) = update_byte(p);
                        invalidated_code |= inv;
                        ex.dir.set_entry_or_prune(
                            &mut ex.gates,
                            pfn,
                            SharedPageEntry::ZeroUniform(next),
                        );
                    }
                    SharedPageEntry::Data(mut slot) => {
                        if slot.mutable_gen != write_gen {
                            let cloned = (*slot.page).clone();
                            slot.page = Arc::new(cloned);
                            slot.mutable_gen = write_gen;
                        }
                        let page = Arc::make_mut(&mut slot.page);
                        for byte in &mut page.perm {
                            let (next, inv) = update_byte(*byte);
                            invalidated_code |= inv;
                            *byte = next;
                        }
                        slot.summary = page.perm_summary();
                        ex.dir
                            .set_entry_or_prune(&mut ex.gates, pfn, SharedPageEntry::Data(slot));
                    }
                }
            }
            self.bump_data_version();
            if invalidated_code {
                self.bump_smc_epoch();
            }
            return Ok(invalidated_code);
        }
        let mut invalidated_code = false;
        let mut cursor = offset;
        while cursor < end {
            let pfn = cursor >> PAGE_SHIFT;
            let off = (cursor & PAGE_MASK) as usize;
            let count = ((end - cursor) as usize).min(PAGE_SIZE - off);
            if off == 0 && count == PAGE_SIZE {
                let uniform = match ex.dir.pages.get(&pfn) {
                    None => Some(ex.dir.default_bits()),
                    Some(SharedPageEntry::ZeroUniform(p)) => Some(*p),
                    Some(SharedPageEntry::Data(_)) => None,
                };
                if let Some(p) = uniform {
                    let (next, inv) = update_byte(p);
                    invalidated_code |= inv;
                    ex.dir.record_dirty_if_active(pfn);
                    ex.dir.set_entry_or_prune(
                        &mut ex.gates,
                        pfn,
                        SharedPageEntry::ZeroUniform(next),
                    );
                    cursor += count as u64;
                    continue;
                }
            }
            ex.dir
                .mutate_data_page(&mut ex.gates, pfn, true, |page, summary| {
                    for slot in &mut page.perm[off..off + count] {
                        let (next, inv) = update_byte(*slot);
                        invalidated_code |= inv;
                        *slot = next;
                    }
                    *summary = page.perm_summary();
                });
            cursor += count as u64;
        }
        self.bump_data_version();
        if invalidated_code {
            self.note_smc(&mut ex.dir);
        }
        Ok(invalidated_code)
    }

    pub(super) fn set_init_range_at(
        &self,
        origin: FaultOrigin,
        offset: u64,
        len: u64,
        initialized: bool,
    ) -> Result<(), MemAccessFault> {
        if len == 0 {
            return Ok(());
        }
        let mut ex = self.lock_exclusive();
        let end = ex.dir.check_bounds(origin, offset, len)?;
        let bit = PagePerm::INIT.bits();
        let map_bit = PagePerm::MAP.bits();
        let mut cursor = offset;
        while cursor < end {
            let pfn = cursor >> PAGE_SHIFT;
            let off = (cursor & PAGE_MASK) as usize;
            let count = ((end - cursor) as usize).min(PAGE_SIZE - off);
            ex.dir
                .mutate_data_page(&mut ex.gates, pfn, true, |page, summary| {
                    for slot in &mut page.perm[off..off + count] {
                        if (*slot & map_bit) != 0 {
                            if initialized {
                                *slot |= bit;
                            } else {
                                *slot &= !bit;
                            }
                        }
                    }
                    *summary = page.perm_summary();
                });
            cursor += count as u64;
        }
        Ok(())
    }

    /// Set or clear read/write watchpoints on `[offset, offset + len)`.
    pub fn set_watchpoint(
        &self,
        offset: u64,
        len: u64,
        read: bool,
        write: bool,
        enabled: bool,
    ) -> Result<(), MemAccessFault> {
        self.set_watchpoint_at(
            FaultOrigin::DETACHED,
            offset,
            len,
            WatchpointOp {
                read,
                write,
                enabled,
            },
        )
    }

    pub(super) fn set_watchpoint_at(
        &self,
        origin: FaultOrigin,
        offset: u64,
        len: u64,
        op: WatchpointOp,
    ) -> Result<(), MemAccessFault> {
        if len == 0 || (!op.read && !op.write) {
            return Ok(());
        }
        let mut ex = self.lock_exclusive();
        let end = ex.dir.check_bounds(origin, offset, len)?;
        let mut bits = 0u8;
        if op.read {
            bits |= PagePerm::READ_WATCH.bits();
        }
        if op.write {
            bits |= PagePerm::WRITE_WATCH.bits();
        }
        let mut cursor = offset;
        while cursor < end {
            let pfn = cursor >> PAGE_SHIFT;
            let off = (cursor & PAGE_MASK) as usize;
            let count = ((end - cursor) as usize).min(PAGE_SIZE - off);
            ex.dir
                .mutate_data_page(&mut ex.gates, pfn, true, |page, summary| {
                    for slot in &mut page.perm[off..off + count] {
                        if op.enabled {
                            *slot |= bits;
                        } else {
                            *slot &= !bits;
                        }
                    }
                    *summary = page.perm_summary();
                });
            cursor += count as u64;
        }
        Ok(())
    }

    /// Mark `[offset, offset + len)` with [`PagePerm::IN_CODE_CACHE`] for cross-core SMC
    /// tracking (does not record into the dirty log).
    pub fn mark_code_range(&self, offset: u64, len: u64) -> Result<(), MemAccessFault> {
        self.mark_code_range_at(FaultOrigin::DETACHED, offset, len)
    }

    pub(super) fn mark_code_range_at(
        &self,
        origin: FaultOrigin,
        offset: u64,
        len: u64,
    ) -> Result<(), MemAccessFault> {
        if len == 0 {
            return Ok(());
        }
        let mut ex = self.lock_exclusive();
        let end = ex.dir.check_bounds(origin, offset, len)?;
        mark_code_locked(&mut ex.dir, &mut ex.gates, offset, end);
        Ok(())
    }

    /// Clear [`PagePerm::IN_CODE_CACHE`] on `[offset, offset + len)`.
    pub fn clear_code_range(&self, offset: u64, len: u64) -> Result<(), MemAccessFault> {
        if len == 0 {
            return Ok(());
        }
        let mut ex = self.lock_exclusive();
        let end = ex.dir.check_bounds(FaultOrigin::DETACHED, offset, len)?;
        let bit = PagePerm::IN_CODE_CACHE.bits();
        let def_has_code = (ex.dir.default_bits() & bit) != 0;
        if ex.dir.code_pages.is_empty() && !def_has_code {
            return Ok(());
        }
        let mut cursor = offset;
        while cursor < end {
            let pfn = cursor >> PAGE_SHIFT;
            let off = (cursor & PAGE_MASK) as usize;
            let count = ((end - cursor) as usize).min(PAGE_SIZE - off);
            let page_has_code = ex.dir.code_pages.contains(&pfn)
                || (def_has_code && !ex.dir.pages.contains_key(&pfn));
            if page_has_code {
                ex.dir
                    .mutate_data_page(&mut ex.gates, pfn, false, |page, summary| {
                        for slot in &mut page.perm[off..off + count] {
                            *slot &= !bit;
                        }
                        *summary = page.perm_summary();
                    });
            }
            cursor += count as u64;
        }
        Ok(())
    }

    /// Clear [`PagePerm::IN_CODE_CACHE`] across every tracked code page in this region.
    pub fn clear_all_code_bits(&self) {
        let mut ex = self.lock_exclusive();
        let bit = PagePerm::IN_CODE_CACHE.bits();
        if (ex.dir.default_bits() & bit) != 0 {
            ex.dir.default_perm = PagePerm::from_bits_retain(ex.dir.default_bits() & !bit);
            ex.dir.bump_tlb_epoch();
            ex.gates.clear_all();
        }
        let pfns: Vec<u64> = core::mem::take(&mut ex.dir.code_pages)
            .into_iter()
            .collect();
        for pfn in pfns {
            match ex.dir.pages.get(&pfn).cloned() {
                Some(SharedPageEntry::ZeroUniform(p)) => {
                    ex.dir.set_entry_or_prune(
                        &mut ex.gates,
                        pfn,
                        SharedPageEntry::ZeroUniform(p & !bit),
                    );
                }
                Some(SharedPageEntry::Data(_)) => {
                    ex.dir
                        .mutate_data_page(&mut ex.gates, pfn, false, |page, summary| {
                            for slot in &mut page.perm {
                                *slot &= !bit;
                            }
                            summary.and &= !bit;
                            summary.or &= !bit;
                        });
                }
                None => {}
            }
        }
    }

    pub(super) fn is_range_exec(&self, offset: u64, len: u64, require_exec: bool) -> bool {
        let guard = self.read_dir();
        let Some(end) = offset.checked_add(len) else {
            return false;
        };
        if end > guard.size {
            return false;
        }
        let mut req = (PagePerm::MAP | PagePerm::READ).bits();
        if require_exec {
            req |= PagePerm::EXEC.bits();
        }
        let def = guard.default_bits();
        let mut cursor = offset;
        while cursor < end {
            let pfn = cursor >> PAGE_SHIFT;
            let off = (cursor & PAGE_MASK) as usize;
            let count = ((end - cursor) as usize).min(PAGE_SIZE - off);
            match guard.pages.get(&pfn) {
                None if (def & req) != req => return false,
                None => {}
                Some(entry) if (entry.summary().and & req) != req => {
                    for i in 0..count {
                        if (entry.byte_perm(off + i) & req) != req {
                            return false;
                        }
                    }
                }
                Some(_) => {}
            }
            cursor += count as u64;
        }
        true
    }

    /// Return `true` if any byte in `[offset, offset + len)` (clamped to `size()`) has
    /// [`PagePerm::MAP`] set, in `O(log N + k)` time over sparse materialized pages.
    #[must_use]
    pub fn has_any_mapped(&self, offset: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        let guard = self.read_dir();
        let end = offset.saturating_add(len).min(guard.size);
        if end <= offset {
            return false;
        }
        let map_bit = PagePerm::MAP.bits();
        let def_mapped = (guard.default_bits() & map_bit) != 0;
        let first_pfn = offset >> PAGE_SHIFT;
        let last_pfn = (end - 1) >> PAGE_SHIFT;
        let span_pages = last_pfn - first_pfn + 1;
        if def_mapped && span_pages > (guard.pages.len() as u64) {
            return true;
        }
        let mut seen_in_span = 0u64;
        for (&pfn, entry) in guard.pages.range(first_pfn..=last_pfn) {
            seen_in_span += 1;
            let summary = entry.summary();
            if (summary.or & map_bit) == 0 {
                continue;
            }
            if (summary.and & map_bit) != 0 {
                return true;
            }
            let p_start = pfn << PAGE_SHIFT;
            let off = offset.saturating_sub(p_start) as usize;
            let hi = end
                .min(p_start.saturating_add(PAGE_SIZE as u64))
                .saturating_sub(p_start) as usize;
            if (off..hi).any(|i| (entry.byte_perm(i) & map_bit) != 0) {
                return true;
            }
        }
        def_mapped && span_pages > seen_in_span
    }

    pub(super) fn capture_undo_slice(&self, offset: u64, len: usize) -> SharedUndoBytes {
        let guard = self.lock_consistent_read();
        let mut data = vec![0u8; len];
        let mut perm = vec![0u8; len];
        let def = guard.dir.default_bits();
        let mut cursor = offset;
        let mut done = 0usize;
        while done < len {
            let pfn = cursor >> PAGE_SHIFT;
            let off = (cursor & PAGE_MASK) as usize;
            let count = (len - done).min(PAGE_SIZE - off);
            match guard.dir.pages.get(&pfn) {
                None => perm[done..done + count].fill(def),
                Some(SharedPageEntry::ZeroUniform(p)) => perm[done..done + count].fill(*p),
                Some(SharedPageEntry::Data(slot)) => {
                    slot.page
                        .copy_out_relaxed(off, &mut data[done..done + count]);
                    perm[done..done + count].copy_from_slice(&slot.page.perm[off..off + count]);
                }
            }
            cursor += count as u64;
            done += count;
        }
        SharedUndoBytes { data, perm }
    }

    pub(super) fn restore_undo_slice(
        &self,
        offset: u64,
        data: &[u8],
        perm: &[u8],
    ) -> Option<SharedSmcSpan> {
        let mut ex = self.lock_exclusive();
        let len = data.len().min(perm.len());
        let code_bit = PagePerm::IN_CODE_CACHE.bits();
        let exec_bit = PagePerm::EXEC.bits();
        let map_bit = PagePerm::MAP.bits();
        let mut perm_changed = false;
        let mut smc: Option<SharedSmcSpan> = None;
        let mut cursor = offset;
        let mut done = 0usize;
        while done < len {
            let pfn = cursor >> PAGE_SHIFT;
            let off = (cursor & PAGE_MASK) as usize;
            let count = (len - done).min(PAGE_SIZE - off);
            ex.dir
                .mutate_data_page(&mut ex.gates, pfn, true, |page, summary| {
                    for i in 0..count {
                        let old_d = page.byte_relaxed(off + i);
                        let old_p = page.perm[off + i];
                        let new_d = data[done + i];
                        let new_p_raw = perm[done + i];
                        // Preserve any `IN_CODE_CACHE` bit set concurrently by a peer core so later
                        // SMC writes remain tracked.
                        let had_code = (old_p & code_bit) != 0;
                        let any_code = ((old_p | new_p_raw) & code_bit) != 0;
                        let new_p = new_p_raw | (old_p & code_bit);
                        if new_p != old_p {
                            perm_changed = true;
                        }
                        let lost_exec = had_code
                            && (old_p & exec_bit) != 0
                            && ((new_p & exec_bit) == 0 || (new_p & map_bit) == 0);
                        let dropped_code_flag = had_code && (new_p_raw & code_bit) == 0;
                        if (any_code && new_d != old_d) || lost_exec || dropped_code_flag {
                            let pos = cursor + i as u64;
                            match &mut smc {
                                None => {
                                    smc = Some(SharedSmcSpan {
                                        start: pos,
                                        end: pos + 1,
                                    });
                                }
                                Some(span) => span.end = pos + 1,
                            }
                        }
                        page.write_byte_relaxed(off + i, new_d);
                        page.perm[off + i] = new_p;
                    }
                    *summary = page.perm_summary();
                });
            cursor += count as u64;
            done += count;
        }
        if perm_changed {
            self.bump_data_version();
        }
        if smc.is_some() {
            self.note_smc(&mut ex.dir);
        }
        smc
    }
}
