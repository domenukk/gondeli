//! Read, write, fetch, integer, fast-page, undo, and digest operations for [`SoftMmu`].

use std::sync::Arc;

use gndli_core::{AddrRange, Address, AddressSpaceId, Endianness};

use super::{
    FastReadPage, L1_MASK, L1_SHIFT, MemUndoChunk, PAGE_MASK, PAGE_SHIFT, PAGE_SIZE, PageData,
    PagePerm, ReadTlbEntry, SoftMmu, VaAccess, WriteTlbEntry, checked_end, classify_read_fault,
    cow_make_mut_page, mte_strip_tag,
};
use crate::error::{MemAccessFault, MemFaultKind};

impl SoftMmu {
    /// Read `buf.len()` bytes starting at `addr`, checking `MAP | READ`, `READ_WATCH`,
    /// and (when enabled) `INIT`.
    pub fn read_bytes(&mut self, addr: Address, buf: &mut [u8]) -> Result<(), MemAccessFault> {
        if buf.is_empty() {
            return Ok(());
        }
        if !self.paging_enabled && !self.mte_enabled {
            let _end = checked_end(addr, buf.len() as u64)?;
            let req = self.read_req_bits();
            let watch = PagePerm::READ_WATCH.bits();
            let page_off = (addr.offset & PAGE_MASK) as usize;
            if page_off + buf.len() <= PAGE_SIZE {
                let pfn = addr.offset >> PAGE_SHIFT;
                let idx = self.tlb_index(addr.space, pfn);
                let entry = &self.read_tlb[idx];
                if entry.valid
                    && entry.space == addr.space
                    && entry.pfn == pfn
                    && entry.mmu_mode == self.mmu_mode
                    && (entry.uniform_and & req) == req
                    && (entry.uniform_or & watch) == 0
                {
                    if let Some(page) = entry.page.as_ref() {
                        buf.copy_from_slice(&page.data[page_off..page_off + buf.len()]);
                        return Ok(());
                    }
                    if let Some(view) = self
                        .spaces
                        .get(&addr.space)
                        .and_then(|s| s.get_page_view(entry.phys_pfn))
                    {
                        buf.copy_from_slice(&view.data[page_off..page_off + buf.len()]);
                        return Ok(());
                    }
                }
            }
            return self.read_bytes_slow(addr, buf, req, watch, true);
        }
        self.read_bytes_checked(addr, buf)
    }

    /// Read `buf.len()` bytes without mutating TLBs (suitable for shared `&SoftMmu` readers).
    pub fn read_bytes_ro(&self, addr: Address, buf: &mut [u8]) -> Result<(), MemAccessFault> {
        if buf.is_empty() {
            return Ok(());
        }
        let eff = if self.mte_enabled {
            self.check_mte_and_strip(addr, buf.len() as u64)?
        } else {
            addr
        };
        let _end = checked_end(eff, buf.len() as u64)?;
        let req = self.read_req_bits();
        let watch = PagePerm::READ_WATCH.bits();
        if !self.paging_enabled {
            return self.read_bytes_ro_inner(eff, buf, req, watch, true);
        }
        let mut cursor = eff.offset;
        let mut dst_off = 0usize;
        let mode = self.mmu_mode;
        while dst_off < buf.len() {
            let page_off = (cursor & PAGE_MASK) as usize;
            let count = (buf.len() - dst_off).min(PAGE_SIZE - page_off);
            let vpn = cursor >> PAGE_SHIFT;
            let idx = self.tlb_index(eff.space, vpn);
            let e = &self.read_tlb[idx];
            if e.valid
                && e.space == eff.space
                && e.pfn == vpn
                && e.mmu_mode == mode
                && (e.uniform_and & req) == req
                && (e.uniform_or & watch) == 0
            {
                if let Some(page) = e.page.as_ref() {
                    buf[dst_off..dst_off + count]
                        .copy_from_slice(&page.data[page_off..page_off + count]);
                    cursor += count as u64;
                    dst_off += count;
                    continue;
                }
                if let Some(view) = self
                    .spaces
                    .get(&eff.space)
                    .and_then(|s| s.get_page_view(e.phys_pfn))
                {
                    buf[dst_off..dst_off + count]
                        .copy_from_slice(&view.data[page_off..page_off + count]);
                    cursor += count as u64;
                    dst_off += count;
                    continue;
                }
            }
            let tr =
                self.translate_va_ro(Address::new(eff.space, cursor), VaAccess::Read, false)?;
            self.read_bytes_ro_inner(
                Address::new(eff.space, tr.paddr),
                &mut buf[dst_off..dst_off + count],
                req,
                watch,
                true,
            )?;
            cursor += count as u64;
            dst_off += count;
        }
        Ok(())
    }

    /// Read up to `buf.len()` instruction bytes starting at `addr`, checking `EXEC` when
    /// `check_exec` is `true` and stopping cleanly before unmapped/non-exec trailing bytes
    /// once at least one byte has been fetched.
    pub fn fetch_bytes(
        &self,
        addr: Address,
        buf: &mut [u8],
        check_exec: bool,
    ) -> Result<usize, MemAccessFault> {
        if buf.is_empty() {
            return Ok(0);
        }
        let start = if self.mte_enabled {
            mte_strip_tag(addr.offset)
        } else {
            addr.offset
        };
        if !self.paging_enabled {
            return self.fetch_bytes_phys(Address::new(addr.space, start), buf, check_exec);
        }
        let mut fetched = 0usize;
        let mut cursor = start;
        while fetched < buf.len() {
            let page_off = (cursor & PAGE_MASK) as usize;
            let take = (buf.len() - fetched).min(PAGE_SIZE - page_off);
            let va = Address::new(addr.space, cursor);
            let tr = match self.translate_va_ro(va, VaAccess::Exec, false) {
                Ok(t) => t,
                Err(_e) if fetched > 0 => break,
                Err(e) => return Err(e),
            };
            if check_exec && !tr.executable {
                if fetched > 0 {
                    break;
                }
                return Err(MemAccessFault::Fault {
                    addr: va,
                    kind: MemFaultKind::NoExec,
                });
            }
            let got = match self.fetch_bytes_phys(
                Address::new(addr.space, tr.paddr),
                &mut buf[fetched..fetched + take],
                check_exec,
            ) {
                Ok(n) => n,
                Err(_e) if fetched > 0 => break,
                Err(e) => return Err(e),
            };
            fetched += got;
            if got < take {
                break;
            }
            match cursor.checked_add(got as u64) {
                Some(next) => cursor = next,
                None => break,
            }
        }
        Ok(fetched)
    }

    pub(super) fn fetch_bytes_phys(
        &self,
        addr: Address,
        buf: &mut [u8],
        check_exec: bool,
    ) -> Result<usize, MemAccessFault> {
        if buf.is_empty() {
            return Ok(0);
        }
        let check_len = (buf.len() as u64).min(u64::MAX - addr.offset);
        if !self.shared_ram.is_empty()
            && self.span_overlaps_shared_ram(addr.space, addr.offset, check_len)
        {
            return self.fetch_shared_or_mixed(addr, buf, check_exec);
        }
        self.fetch_bytes_private_phys(addr, buf, check_exec)
    }

    pub(super) fn fetch_bytes_private_phys(
        &self,
        addr: Address,
        buf: &mut [u8],
        check_exec: bool,
    ) -> Result<usize, MemAccessFault> {
        if buf.is_empty() {
            return Ok(0);
        }
        let mut req = PagePerm::MAP.bits() | PagePerm::READ.bits();
        if check_exec {
            req |= PagePerm::EXEC.bits();
        }
        let mut fetched = 0usize;
        let mut cursor = addr.offset;
        while fetched < buf.len() {
            let pfn = cursor >> PAGE_SHIFT;
            let page_off = (cursor & PAGE_MASK) as usize;
            let Some(view) = self
                .spaces
                .get(&addr.space)
                .and_then(|s| s.get_page_view(pfn))
            else {
                if fetched > 0 {
                    break;
                }
                return Err(MemAccessFault::Fault {
                    addr: Address::new(addr.space, cursor),
                    kind: MemFaultKind::Unmapped,
                });
            };
            let take = (buf.len() - fetched).min(PAGE_SIZE - page_off);
            if (view.and & req) == req {
                buf[fetched..fetched + take].copy_from_slice(&view.data[page_off..page_off + take]);
                fetched += take;
            } else {
                for i in 0..take {
                    let p = view.perm[page_off + i];
                    if (p & req) != req {
                        if fetched > 0 {
                            return Ok(fetched);
                        }
                        let kind = classify_read_fault(p, check_exec);
                        return Err(MemAccessFault::Fault {
                            addr: Address::new(addr.space, cursor + i as u64),
                            kind,
                        });
                    }
                    buf[fetched] = view.data[page_off + i];
                    fetched += 1;
                }
            }
            match cursor.checked_add(take as u64) {
                Some(next) => cursor = next,
                None => break,
            }
        }
        Ok(fetched)
    }

    /// Write `data` starting at `addr`, checking `MAP | WRITE` and `WRITE_WATCH` first
    /// (atomic across the whole write: no byte is mutated if any byte faults), setting
    /// `INIT`, and recording SMC ranges only when a byte marked `IN_CODE_CACHE` changes value.
    pub fn write_bytes(&mut self, addr: Address, data: &[u8]) -> Result<(), MemAccessFault> {
        if data.is_empty() {
            return Ok(());
        }
        if !self.paging_enabled && !self.mte_enabled {
            let _end = checked_end(addr, data.len() as u64)?;
            let req = (PagePerm::MAP | PagePerm::WRITE).bits();
            let slow_flags = (PagePerm::WRITE_WATCH | PagePerm::IN_CODE_CACHE).bits();
            let page_off = (addr.offset & PAGE_MASK) as usize;
            if page_off + data.len() <= PAGE_SIZE {
                let pfn = addr.offset >> PAGE_SHIFT;
                let idx = self.tlb_index(addr.space, pfn);
                let w = self.write_tlb[idx];
                if w.valid
                    && w.space == addr.space
                    && w.pfn == pfn
                    && w.mmu_mode == self.mmu_mode
                    && (w.uniform_and & req) == req
                    && (w.uniform_or & slow_flags) == 0
                    && !self.check_uninit
                {
                    self.invalidate_read_tlb_page(addr.space, pfn);
                    if self
                        .try_write_huge_in_place(addr.space, pfn, page_off, data, true, false)
                        .is_some()
                    {
                        return Ok(());
                    }
                    if let Some(space_mem) = self.spaces.get_mut(&addr.space) {
                        let l1 = pfn >> L1_SHIFT;
                        let l2 = (pfn & L1_MASK) as usize;
                        if let Some(chunk_arc) = space_mem.chunks.get_mut(&l1) {
                            let chunk = Arc::make_mut(chunk_arc);
                            if let Some(page_arc) = chunk.pages[l2].as_mut() {
                                if self.dirty_log.active {
                                    let prev = Arc::clone(page_arc);
                                    self.dirty_log.record(
                                        addr.space,
                                        pfn,
                                        Some(prev),
                                        chunk.uniform_and[l2],
                                        chunk.uniform_or[l2],
                                    );
                                }
                                let page = cow_make_mut_page(
                                    &mut self.page_pool,
                                    page_arc,
                                    &mut self.tlb_epoch,
                                );
                                page.data[page_off..page_off + data.len()].copy_from_slice(data);
                                page.perm[page_off..page_off + data.len()]
                                    .iter_mut()
                                    .for_each(|p| *p |= PagePerm::INIT.bits());
                                let old_and = chunk.uniform_and[l2];
                                let old_or = chunk.uniform_or[l2];
                                let new_or = old_or | PagePerm::INIT.bits();
                                let new_and = if data.len() == PAGE_SIZE {
                                    old_and | PagePerm::INIT.bits()
                                } else {
                                    old_and
                                };
                                chunk.update_quarter_perm_counters(
                                    l2, old_and, old_or, new_and, new_or,
                                );
                                chunk.uniform_and[l2] = new_and;
                                chunk.uniform_or[l2] = new_or;
                                return Ok(());
                            }
                        }
                    }
                }
            }
            return self.write_bytes_slow(addr, data);
        }
        self.write_bytes_checked(addr, data)
    }

    /// Read from a possibly word-addressed space (`byte_addr = word_addr * wordsize`).
    pub fn read_space_bytes(
        &mut self,
        space: AddressSpaceId,
        word_addr: u64,
        wordsize: u32,
        buf: &mut [u8],
    ) -> Result<(), MemAccessFault> {
        let byte_off =
            word_addr
                .checked_mul(u64::from(wordsize.max(1)))
                .ok_or(MemAccessFault::Fault {
                    addr: Address::new(space, word_addr),
                    kind: MemFaultKind::AddressOverflow,
                })?;
        self.read_bytes(Address::new(space, byte_off), buf)
    }

    /// Write to a possibly word-addressed space (`byte_addr = word_addr * wordsize`).
    pub fn write_space_bytes(
        &mut self,
        space: AddressSpaceId,
        word_addr: u64,
        wordsize: u32,
        data: &[u8],
    ) -> Result<(), MemAccessFault> {
        let byte_off =
            word_addr
                .checked_mul(u64::from(wordsize.max(1)))
                .ok_or(MemAccessFault::Fault {
                    addr: Address::new(space, word_addr),
                    kind: MemFaultKind::AddressOverflow,
                })?;
        self.write_bytes(Address::new(space, byte_off), data)
    }

    /// Read an unsigned integer of `size` bytes (`1..=16`) in `endian` byte order.
    pub fn read_int(
        &mut self,
        addr: Address,
        size: usize,
        endian: Endianness,
    ) -> Result<u128, MemAccessFault> {
        if size == 0 || size > 16 {
            return Err(MemAccessFault::Fault {
                addr,
                kind: MemFaultKind::InvalidSize,
            });
        }
        let mut raw = [0u8; 16];
        self.read_bytes(addr, &mut raw[..size])?;
        let mut le = [0u8; 16];
        match endian {
            Endianness::Little => le[..size].copy_from_slice(&raw[..size]),
            Endianness::Big => {
                for i in 0..size {
                    le[i] = raw[size - 1 - i];
                }
            }
        }
        Ok(u128::from_le_bytes(le))
    }

    /// Write an unsigned integer of `size` bytes (`1..=16`) in `endian` byte order.
    pub fn write_int(
        &mut self,
        addr: Address,
        value: u128,
        size: usize,
        endian: Endianness,
    ) -> Result<(), MemAccessFault> {
        if size == 0 || size > 16 {
            return Err(MemAccessFault::Fault {
                addr,
                kind: MemFaultKind::InvalidSize,
            });
        }
        let le = value.to_le_bytes();
        let mut raw = [0u8; 16];
        match endian {
            Endianness::Little => raw[..size].copy_from_slice(&le[..size]),
            Endianness::Big => {
                for i in 0..size {
                    raw[i] = le[size - 1 - i];
                }
            }
        }
        self.write_bytes(addr, &raw[..size])
    }

    /// Safe accessor returning the raw 4 KiB page slice when `(space, pfn)` is mapped.
    #[must_use]
    pub fn page_data_slice(&self, space: AddressSpaceId, pfn: u64) -> Option<&[u8; PAGE_SIZE]> {
        Some(self.spaces.get(&space)?.get_page_view(pfn)?.data)
    }

    /// Safe accessor returning the raw 4 KiB per-byte permission slice when `(space, pfn)` is mapped.
    #[must_use]
    pub fn page_perm_slice(&self, space: AddressSpaceId, pfn: u64) -> Option<&[u8; PAGE_SIZE]> {
        Some(self.spaces.get(&space)?.get_page_view(pfn)?.perm)
    }

    /// Fast-path read page accessor for JIT inline TLB population.
    ///
    /// Returns `Some(&PageData)` **only** when every byte on the page has `MAP | READ`,
    /// no byte has `READ_WATCH`, MTE checking is disabled, and (when `check_uninit` is
    /// enabled) every byte has `INIT`. When live paging is enabled, translates `pfn`
    /// (`vaddr = pfn << 12`) to the underlying physical page (returning `None` if an A-bit
    /// write is required so the caller falls back to [`Self::read_bytes`]).
    #[must_use]
    pub fn fast_page_read(&self, space: AddressSpaceId, pfn: u64) -> Option<&PageData> {
        self.fast_page_read_rw(space, pfn).map(|r| r.page)
    }

    /// Variant of [`Self::fast_page_read`] that also reports whether the page is already
    /// exclusively owned (`strong_count == 1`, `weak_count == 0` on both `L1Chunk` and `PageData`)
    /// and immediately writable without breaking CoW, logging to [`crate::DirtyLog`], or performing an
    /// extra page-table walk.
    ///
    /// Note: callers that intend to mutate the page bytes through a raw pointer (such as JIT
    /// inline `tlb_write`/`tlb_rw` installation) must obtain a mutable reference via
    /// [`Self::fast_page_write_rw`] so `Arc::make_mut` establishes mutable provenance and an
    /// `Acquire` synchronization fence.
    #[must_use]
    pub fn fast_page_read_rw(&self, space: AddressSpaceId, pfn: u64) -> Option<FastReadPage<'_>> {
        if self.mte_enabled {
            return None;
        }
        let (phys_pfn, va_writable) = if !self.paging_enabled {
            (pfn, true)
        } else {
            let idx = self.tlb_index(space, pfn);
            let mode = self.mmu_mode;
            let ppfn = if self.read_tlb[idx].valid
                && self.read_tlb[idx].space == space
                && self.read_tlb[idx].pfn == pfn
                && self.read_tlb[idx].mmu_mode == mode
            {
                self.read_tlb[idx].phys_pfn
            } else {
                let va = Address::new(space, pfn << PAGE_SHIFT);
                let Ok(tr) = self.translate_va_ro(va, VaAccess::Read, true) else {
                    return None;
                };
                tr.paddr >> PAGE_SHIFT
            };
            let w = self.write_tlb[idx];
            let writable = w.valid
                && w.space == space
                && w.pfn == pfn
                && w.mmu_mode == mode
                && w.phys_pfn == ppfn;
            (ppfn, writable)
        };
        if self.pfn_overlaps_shared_ram(space, phys_pfn) {
            return None;
        }
        let l1 = phys_pfn >> L1_SHIFT;
        let l2 = (phys_pfn & L1_MASK) as usize;
        let chunk_arc = self.spaces.get(&space)?.chunks.get(&l1)?;
        let page = chunk_arc.pages[l2].as_ref()?;
        let and = chunk_arc.uniform_and[l2];
        let or = chunk_arc.uniform_or[l2];
        let req = self.read_req_bits();
        if (and & req) == req && (or & PagePerm::READ_WATCH.bits()) == 0 {
            let w_req = (PagePerm::MAP | PagePerm::WRITE).bits();
            let w_slow = (PagePerm::WRITE_WATCH | PagePerm::IN_CODE_CACHE).bits();
            // Require BOTH the enclosing `L1Chunk` and `PageData` `Arc`s to be uniquely owned:
            // `SoftMmu::snapshot` clones `Arc<L1Chunk>` without bumping inner `PageData` counts.
            let also_writable = va_writable
                && !self.check_uninit
                && !self.dirty_log.active
                && (and & w_req) == w_req
                && (or & w_slow) == 0
                && Arc::strong_count(chunk_arc) == 1
                && Arc::weak_count(chunk_arc) == 0
                && Arc::strong_count(page) == 1
                && Arc::weak_count(page) == 0;
            Some(FastReadPage {
                page: page.as_ref(),
                also_writable,
            })
        } else {
            None
        }
    }

    /// Fast-path write page accessor for JIT inline TLB population.
    ///
    /// Returns `Some(&mut PageData)` **only** when `check_uninit` and `mte_enabled` are
    /// disabled, every byte on the page has `MAP | WRITE`, and no byte has `WRITE_WATCH` or
    /// `IN_CODE_CACHE`. When live paging is enabled, translates `pfn` (`vaddr = pfn << 12`)
    /// and returns `None` when `!writable`. Breaks CoW via `Arc::make_mut` and logs the
    /// prior page into [`crate::DirtyLog`] when active.
    pub fn fast_page_write(&mut self, space: AddressSpaceId, pfn: u64) -> Option<&mut PageData> {
        self.fast_page_write_rw(space, pfn).map(|(page, _)| page)
    }

    /// Variant of [`Self::fast_page_write`] that also returns whether the resolved page satisfies
    /// [`Self::fast_page_read`] preconditions (including `VaAccess::Read` permission when live
    /// paging is enabled, checking `read_tlb` before invalidation to avoid redundant walks on
    /// already-read pages).
    pub fn fast_page_write_rw(
        &mut self,
        space: AddressSpaceId,
        pfn: u64,
    ) -> Option<(&mut PageData, bool)> {
        if self.check_uninit || self.mte_enabled {
            return None;
        }
        let (phys_pfn, va_readable) = if !self.paging_enabled {
            (pfn, true)
        } else {
            let idx = self.tlb_index(space, pfn);
            let mode = self.mmu_mode;
            let va = Address::new(space, pfn << PAGE_SHIFT);
            let w = self.write_tlb[idx];
            let ppfn = if w.valid && w.space == space && w.pfn == pfn && w.mmu_mode == mode {
                w.phys_pfn
            } else {
                let tr = self.translate_va(va, VaAccess::Write).ok()?; // HYGIENE: miss falls back to slow path
                if !tr.writable {
                    return None;
                }
                tr.paddr >> PAGE_SHIFT
            };
            // Check `read_tlb` *before* `invalidate_read_tlb_page` drops it; otherwise ask the
            // active `VaTranslator` so write-only mappings (e.g. AArch64 Stage-2 `S2AP=0b10`) can
            // never be inserted into `tlb_read` / `tlb_rw`.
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
            (ppfn, readable)
        };
        if self.pfn_overlaps_shared_ram(space, phys_pfn) {
            return None;
        }
        let req = (PagePerm::MAP | PagePerm::WRITE).bits();
        let slow = (PagePerm::WRITE_WATCH | PagePerm::IN_CODE_CACHE).bits();
        let read_req = self.read_req_bits();
        let also_readable = {
            let view = self.spaces.get(&space)?.get_page_view(phys_pfn)?;
            if (view.and & req) != req || (view.or & slow) != 0 {
                return None;
            }
            va_readable
                && (view.and & read_req) == read_req
                && (view.or & PagePerm::READ_WATCH.bits()) == 0
        };
        self.invalidate_read_tlb_page(space, phys_pfn);
        let l1 = phys_pfn >> L1_SHIFT;
        let l2 = (phys_pfn & L1_MASK) as usize;
        let chunk_arc = self.spaces.get_mut(&space)?.chunks.get_mut(&l1)?;
        let chunk = Arc::make_mut(chunk_arc);
        if self.dirty_log.active {
            let prev = chunk.pages[l2].as_ref().map(Arc::clone);
            self.dirty_log.record(
                space,
                phys_pfn,
                prev,
                chunk.uniform_and[l2],
                chunk.uniform_or[l2],
            );
        }
        if chunk.pages[l2].is_none() {
            if !chunk.is_mapped(l2) {
                return None;
            }
            chunk.materialize_overlay(l2, &mut self.page_pool);
            self.tlb_epoch = self.tlb_epoch.wrapping_add(1).max(1);
        }
        let page_arc = chunk.pages[l2].as_mut()?;
        let page = cow_make_mut_page(&mut self.page_pool, page_arc, &mut self.tlb_epoch);
        Some((page, also_readable))
    }

    /// Capture prior data and permission bytes across `[addr, addr + len)` for mapped bytes
    /// so a mid-instruction fault can roll back precisely.
    pub fn capture_undo(&self, addr: Address, len: usize) -> Vec<MemUndoChunk> {
        let mut out = Vec::new();
        if len == 0 {
            return out;
        }
        let start = if self.mte_enabled {
            mte_strip_tag(addr.offset)
        } else {
            addr.offset
        };
        let Some(end) = start.checked_add(len as u64) else {
            return out;
        };
        let mut cursor = start;
        while cursor < end {
            let off = (cursor & PAGE_MASK) as usize;
            let count = ((end - cursor) as usize).min(PAGE_SIZE - off);
            let phys_off = if !self.paging_enabled {
                cursor
            } else {
                let va = Address::new(addr.space, cursor);
                match self
                    .translate_va_ro(va, VaAccess::Read, false)
                    .or_else(|_| self.translate_va_ro(va, VaAccess::Write, false))
                {
                    Ok(tr) => tr.paddr,
                    Err(_fault) => {
                        cursor += count as u64;
                        continue;
                    }
                }
            };
            if !self.shared_ram.is_empty()
                && self.span_overlaps_shared_ram(addr.space, phys_off, count as u64)
            {
                self.capture_undo_shared_or_mixed(addr.space, phys_off, count, &mut out);
                cursor += count as u64;
                continue;
            }
            let pfn = phys_off >> PAGE_SHIFT;
            let p_off = (phys_off & PAGE_MASK) as usize;
            if let Some(view) = self
                .spaces
                .get(&addr.space)
                .and_then(|s| s.get_page_view(pfn))
            {
                out.push(MemUndoChunk {
                    space: addr.space,
                    pfn,
                    offset: p_off as u16,
                    len: count as u16,
                    data: view.data[p_off..p_off + count].to_vec(),
                    perm: view.perm[p_off..p_off + count].to_vec(),
                });
            }
            cursor += count as u64;
        }
        out
    }

    /// Restore prior data and permission bytes from [`MemUndoChunk`]s (in reverse order).
    pub fn restore_undo(&mut self, chunks: &[MemUndoChunk]) {
        for rec in chunks.iter().rev() {
            if self.try_restore_shared_undo(rec) {
                continue;
            }
            let off = usize::from(rec.offset);
            let len = usize::from(rec.len);
            self.invalidate_tlb_page(rec.space, rec.pfn);
            self.mutate_page(rec.space, rec.pfn, false, |page, and, or| {
                page.data[off..off + len].copy_from_slice(&rec.data);
                page.perm[off..off + len].copy_from_slice(&rec.perm);
                let (new_and, new_or) = page.perm_summary();
                *and = new_and;
                *or = new_or;
            });
        }
        if !chunks.is_empty() {
            self.tlb_epoch = self.tlb_epoch.wrapping_add(1).max(1);
        }
    }

    /// Compute a canonical 256-bit BLAKE3 digest of all mapped pages and architectural permissions.
    ///
    /// Masks out non-architectural tracking flags (`IN_CODE_CACHE`, `READ_WATCH`, `WRITE_WATCH`,
    /// and `INIT` when `check_uninit` is `false`) so Tier-0 and JIT states stay bit-identical.
    #[must_use]
    pub fn content_digest(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"gndli-softmmu-v1\0");
        let arch_mask = (PagePerm::MAP | PagePerm::READ | PagePerm::WRITE | PagePerm::EXEC).bits()
            | if self.check_uninit {
                PagePerm::INIT.bits()
            } else {
                0
            };
        let mut masked_perm = [0u8; PAGE_SIZE];
        for (&space, sm) in &self.spaces {
            let mut l1_keys: Vec<u64> = sm.chunks.keys().copied().collect();
            l1_keys.sort_unstable();
            for l1 in l1_keys {
                let chunk = &sm.chunks[&l1];
                for l2 in 0..super::L1_ENTRIES {
                    if let Some(view) = chunk.page_view(l2) {
                        let pfn = (l1 << L1_SHIFT) | (l2 as u64);
                        hasher.update(&space.0.to_le_bytes());
                        hasher.update(&pfn.to_le_bytes());
                        hasher.update(view.data);
                        if (view.or & !arch_mask) == 0 {
                            hasher.update(view.perm);
                        } else {
                            for (dst, &src) in masked_perm.iter_mut().zip(view.perm.iter()) {
                                *dst = src & arch_mask;
                            }
                            hasher.update(&masked_perm);
                        }
                    }
                }
            }
        }
        self.hash_shared_ram_digest(&mut hasher);
        *hasher.finalize().as_bytes()
    }

    /// Bump the MMU epoch to signal a software instruction-cache or out-of-band memory flush.
    #[inline]
    pub fn bump_icache_epoch(&mut self) {
        self.tlb_epoch = self.tlb_epoch.wrapping_add(1).max(1);
    }

    #[inline]
    pub(super) const fn read_req_bits(&self) -> u8 {
        if self.check_uninit {
            PagePerm::MAP.bits() | PagePerm::READ.bits() | PagePerm::INIT.bits()
        } else {
            PagePerm::MAP.bits() | PagePerm::READ.bits()
        }
    }

    pub(super) fn read_bytes_ro_inner(
        &self,
        addr: Address,
        buf: &mut [u8],
        req: u8,
        watch: u8,
        check_watch: bool,
    ) -> Result<(), MemAccessFault> {
        if !self.shared_ram.is_empty()
            && self.span_overlaps_shared_ram(addr.space, addr.offset, buf.len() as u64)
        {
            return self.read_shared_or_mixed(addr, buf, req, watch, check_watch);
        }
        self.read_bytes_private_phys(addr, buf, req, watch, check_watch)
    }

    pub(super) fn read_bytes_private_phys(
        &self,
        addr: Address,
        buf: &mut [u8],
        req: u8,
        watch: u8,
        check_watch: bool,
    ) -> Result<(), MemAccessFault> {
        let mut cursor = addr.offset;
        let mut dst_off = 0usize;
        while dst_off < buf.len() {
            let pfn = cursor >> PAGE_SHIFT;
            let page_off = (cursor & PAGE_MASK) as usize;
            let count = (buf.len() - dst_off).min(PAGE_SIZE - page_off);
            let Some(view) = self
                .spaces
                .get(&addr.space)
                .and_then(|s| s.get_page_view(pfn))
            else {
                return Err(MemAccessFault::Fault {
                    addr: Address::new(addr.space, cursor),
                    kind: MemFaultKind::Unmapped,
                });
            };
            if (view.and & req) == req && (!check_watch || (view.or & watch) == 0) {
                buf[dst_off..dst_off + count]
                    .copy_from_slice(&view.data[page_off..page_off + count]);
            } else {
                for i in 0..count {
                    let p = view.perm[page_off + i];
                    if (p & req) != req {
                        return Err(MemAccessFault::Fault {
                            addr: Address::new(addr.space, cursor + i as u64),
                            kind: classify_read_fault(p, false),
                        });
                    }
                    if check_watch && (p & watch) != 0 {
                        return Err(MemAccessFault::Watchpoint {
                            addr: Address::new(addr.space, cursor + i as u64),
                            is_write: false,
                        });
                    }
                    buf[dst_off + i] = view.data[page_off + i];
                }
            }
            cursor += count as u64;
            dst_off += count;
        }
        Ok(())
    }

    fn read_bytes_slow(
        &mut self,
        addr: Address,
        buf: &mut [u8],
        req: u8,
        watch: u8,
        check_watch: bool,
    ) -> Result<(), MemAccessFault> {
        self.read_bytes_ro_inner(addr, buf, req, watch, check_watch)?;
        let pfn = addr.offset >> PAGE_SHIFT;
        if !self.pfn_overlaps_shared_ram(addr.space, pfn)
            && let Some((page_opt, and, or)) = self.spaces.get(&addr.space).and_then(|s| {
                let view = s.get_page_view(pfn)?;
                let p = s.get_page_slot(pfn).map(|(pg, _, _)| Arc::clone(pg));
                Some((p, view.and, view.or))
            })
            && (and & req) == req
            && (or & watch) == 0
        {
            let idx = self.tlb_index(addr.space, pfn);
            self.set_read_tlb(
                idx,
                ReadTlbEntry {
                    space: addr.space,
                    pfn,
                    phys_pfn: pfn,
                    mmu_mode: self.mmu_mode,
                    valid: true,
                    uniform_and: and,
                    uniform_or: or,
                    page_shift: PAGE_SHIFT as u8,
                    page: page_opt,
                },
            );
        }
        Ok(())
    }

    pub(super) fn write_bytes_slow(
        &mut self,
        addr: Address,
        data: &[u8],
    ) -> Result<(), MemAccessFault> {
        if !self.shared_ram.is_empty()
            && self.span_overlaps_shared_ram(addr.space, addr.offset, data.len() as u64)
        {
            return self.write_shared_or_mixed(addr, data);
        }
        self.write_bytes_private_slow(addr, data)
    }

    pub(super) fn write_bytes_private_slow(
        &mut self,
        addr: Address,
        data: &[u8],
    ) -> Result<(), MemAccessFault> {
        let req = (PagePerm::MAP | PagePerm::WRITE).bits();
        let watch = PagePerm::WRITE_WATCH.bits();
        let code = PagePerm::IN_CODE_CACHE.bits();

        // Pass 1: validate every byte across all touched pages (atomicity).
        self.validate_write_phys(addr, data.len(), req, watch)?;

        // Pass 2: perform mutations and detect non-idempotent SMC writes.
        let mut cursor = addr.offset;
        let mut off_in_data = 0usize;
        let mut smc_start: Option<u64> = None;
        let mut smc_end: u64 = 0;

        while off_in_data < data.len() {
            let pfn = cursor >> PAGE_SHIFT;
            let page_off = (cursor & PAGE_MASK) as usize;
            let count = (data.len() - off_in_data).min(PAGE_SIZE - page_off);
            let slice = &data[off_in_data..off_in_data + count];
            let mut new_summary = (0u8, 0u8);
            if let Some(sum) = self.try_write_huge_in_place(
                addr.space,
                pfn,
                page_off,
                slice,
                true,
                data.len() >= 256 * 1024,
            ) {
                new_summary = sum;
            } else {
                self.mutate_page(addr.space, pfn, false, |page, and, or| {
                    let check_code = (*or & code) != 0;
                    for i in 0..count {
                        let byte_addr = cursor + i as u64;
                        let old_byte = page.data[page_off + i];
                        let new_byte = slice[i];
                        if check_code
                            && (page.perm[page_off + i] & code) != 0
                            && new_byte != old_byte
                        {
                            match smc_start {
                                None => {
                                    smc_start = Some(byte_addr);
                                    smc_end = byte_addr + 1;
                                }
                                Some(s) if byte_addr == smc_end => {
                                    smc_start = Some(s);
                                    smc_end = byte_addr + 1;
                                }
                                Some(_) => {
                                    smc_end = byte_addr + 1;
                                }
                            }
                        }
                        page.data[page_off + i] = new_byte;
                        page.perm[page_off + i] |= PagePerm::INIT.bits();
                    }
                    *or |= PagePerm::INIT.bits();
                    if count == PAGE_SIZE {
                        *and |= PagePerm::INIT.bits();
                    }
                    new_summary = (*and, *or);
                });
            }
            if !self.paging_enabled
                && !self.pfn_overlaps_shared_ram(addr.space, pfn)
                && (new_summary.0 & req) == req
                && (new_summary.1 & (watch | code)) == 0
            {
                let idx = self.tlb_index(addr.space, pfn);
                self.set_write_tlb(
                    idx,
                    WriteTlbEntry {
                        space: addr.space,
                        pfn,
                        phys_pfn: pfn,
                        mmu_mode: self.mmu_mode,
                        valid: true,
                        uniform_and: new_summary.0,
                        uniform_or: new_summary.1,
                        page_shift: PAGE_SHIFT as u8,
                    },
                );
            }
            cursor += count as u64;
            off_in_data += count;
        }

        if let Some(start) = smc_start {
            self.smc_events.push(AddrRange {
                space: addr.space,
                start,
                end: smc_end,
            });
        }
        Ok(())
    }

    pub(super) fn validate_write_phys(
        &self,
        addr: Address,
        len: usize,
        req: u8,
        watch: u8,
    ) -> Result<(), MemAccessFault> {
        if !self.shared_ram.is_empty()
            && self.span_overlaps_shared_ram(addr.space, addr.offset, len as u64)
        {
            return self.validate_write_shared_or_mixed(addr, len, req, watch);
        }
        self.validate_write_private_phys(addr, len, req, watch)
    }

    pub(super) fn validate_write_private_phys(
        &self,
        addr: Address,
        len: usize,
        req: u8,
        watch: u8,
    ) -> Result<(), MemAccessFault> {
        let mut cursor = addr.offset;
        let mut off_in_data = 0usize;
        while off_in_data < len {
            let pfn = cursor >> PAGE_SHIFT;
            let page_off = (cursor & PAGE_MASK) as usize;
            let count = (len - off_in_data).min(PAGE_SIZE - page_off);
            let Some(view) = self
                .spaces
                .get(&addr.space)
                .and_then(|s| s.get_page_view(pfn))
            else {
                return Err(MemAccessFault::Fault {
                    addr: Address::new(addr.space, cursor),
                    kind: MemFaultKind::Unmapped,
                });
            };
            if (view.and & req) != req || (view.or & watch) != 0 {
                for i in 0..count {
                    let p = view.perm[page_off + i];
                    if (p & PagePerm::MAP.bits()) == 0 {
                        return Err(MemAccessFault::Fault {
                            addr: Address::new(addr.space, cursor + i as u64),
                            kind: MemFaultKind::Unmapped,
                        });
                    }
                    if (p & PagePerm::WRITE.bits()) == 0 {
                        return Err(MemAccessFault::Fault {
                            addr: Address::new(addr.space, cursor + i as u64),
                            kind: MemFaultKind::NoWrite,
                        });
                    }
                    if (p & watch) != 0 {
                        return Err(MemAccessFault::Watchpoint {
                            addr: Address::new(addr.space, cursor + i as u64),
                            is_write: true,
                        });
                    }
                }
            }
            cursor += count as u64;
            off_in_data += count;
        }
        Ok(())
    }
}
