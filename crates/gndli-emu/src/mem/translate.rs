//! Zero-`unsafe` virtual-address translation trait, MTE-lite pointer-tagging helpers,
//! and physical/translated [`SoftMmu`] access paths.

use core::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, MmuMode};

use super::shared_ram::SharedRamAttachment;
use super::shared_route::overlaps_any_shared;
use super::{
    L1_MASK, L1_SHIFT, PAGE_MASK, PAGE_SHIFT, PAGE_SIZE, PagePerm, ReadTlbEntry, SoftMmu, SpaceMem,
    WriteTlbEntry, checked_end,
};
use crate::error::{MemAccessFault, MemFaultKind};

/// MTE-lite allocation tag granule size in bytes (`16` bytes, matching AArch64 MTE).
pub const MTE_GRANULE_SIZE: u64 = 16;

/// Log2 of [`MTE_GRANULE_SIZE`] (`4`).
pub const MTE_GRANULE_SHIFT: u32 = 4;

/// Access category passed to [`VaTranslator::translate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VaAccess {
    /// Guest data load.
    Read,
    /// Guest data store.
    Write,
    /// Guest instruction fetch.
    Exec,
}

/// Resolved physical address and effective permissions returned by [`VaTranslator::translate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VaTranslation {
    /// Translated physical byte address.
    pub paddr: u64,
    /// Leaf mapping size in bytes (at least `4096`).
    pub page_size: u64,
    /// Whether the mapping permits writes.
    pub writable: bool,
    /// Whether the mapping permits instruction fetch.
    pub executable: bool,
}

impl VaTranslation {
    /// Log2 of the leaf mapping size in bytes (`12` for `4 KiB`, `14` for `16 KiB`, `16` for
    /// `64 KiB`, `20` for `1 MiB`, `21` for `2 MiB`, `30` for `1 GiB`).
    #[inline]
    #[must_use]
    pub const fn page_shift(self) -> u8 {
        let sz = if self.page_size < PAGE_SIZE as u64 {
            PAGE_SIZE as u64
        } else {
            self.page_size
        };
        sz.trailing_zeros() as u8
    }
}

/// Callback reading physical bytes during a [`VaTranslator`] page-table walk.
pub type PhysReadCallback<'a> = &'a mut dyn FnMut(u64, &mut [u8]) -> Result<(), MemFaultKind>;

/// Callback writing physical bytes during a [`VaTranslator`] page-table walk (e.g. A/D bits).
pub type PhysWriteCallback<'a> = &'a mut dyn FnMut(u64, &[u8]) -> Result<(), MemFaultKind>;

/// Pluggable live guest MMU adapter invoked by [`crate::SoftMmu`] when paging is enabled.
///
/// Uses callback closures for raw physical page-table reads and A/D-bit updates so
/// [`crate::SoftMmu`] can break borrows cleanly with `#![forbid(unsafe_code)]`.
pub trait VaTranslator: Send + Sync {
    /// Return `true` when guest address translation is currently active.
    fn is_enabled(&self) -> bool;

    /// Translate virtual byte address `vaddr` in `space` for `access`.
    ///
    /// Implementations must read/write page-table entries strictly via `phys_read` and
    /// `phys_write` (which bypass translation, watchpoints, and MTE tag checks).
    fn translate(
        &self,
        space: AddressSpaceId,
        vaddr: u64,
        access: VaAccess,
        phys_read: PhysReadCallback<'_>,
        phys_write: PhysWriteCallback<'_>,
    ) -> Result<VaTranslation, MemFaultKind>;

    /// Mode-aware variant of [`Self::translate`] invoked with [`SoftMmu::current_mmu_mode`].
    ///
    /// Defaults to delegating to [`Self::translate`] so existing translators remain
    /// source-compatible.
    fn translate_in_mode(
        &self,
        _mode: MmuMode,
        space: AddressSpaceId,
        vaddr: u64,
        access: VaAccess,
        phys_read: PhysReadCallback<'_>,
        phys_write: PhysWriteCallback<'_>,
    ) -> Result<VaTranslation, MemFaultKind> {
        self.translate(space, vaddr, access, phys_read, phys_write)
    }
}

/// Extract the 4-bit MTE-lite logical pointer tag `(addr >> 56) & 0x0f` (AArch64 TBI).
#[inline]
#[must_use]
pub const fn mte_ptr_tag(addr: u64) -> u8 {
    ((addr >> 56) & 0x0f) as u8
}

/// Strip the top-byte tag from `addr`, sign-extending bit 55 (AArch64 TBI canonical form).
#[inline]
#[must_use]
pub const fn mte_strip_tag(addr: u64) -> u64 {
    if (addr & (1u64 << 55)) != 0 {
        addr | 0xff00_0000_0000_0000
    } else {
        addr & 0x00ff_ffff_ffff_ffff
    }
}

/// Embed a 4-bit logical tag `tag & 0x0f` into bits `[59:56]` of `addr`.
#[inline]
#[must_use]
pub const fn mte_tag_ptr(addr: u64, tag: u8) -> u64 {
    (addr & !(0x0fu64 << 56)) | (((tag & 0x0f) as u64) << 56)
}

impl SoftMmu {
    /// Read `buf.len()` bytes directly from physical backing RAM, bypassing translation,
    /// watchpoints, and MTE tag checks (used for page-table walks and DMA).
    pub fn read_phys_raw(&self, addr: Address, buf: &mut [u8]) -> Result<(), MemAccessFault> {
        if buf.is_empty() {
            return Ok(());
        }
        let _end = checked_end(addr, buf.len() as u64)?;
        read_spaces_phys(&self.spaces, &self.shared_ram, addr, buf)
    }

    /// Write `data` directly to physical backing RAM, bypassing translation, `WRITE` bits,
    /// watchpoints, and MTE tag checks (used for page-table A/D bit updates and DMA).
    pub fn write_phys_raw(&mut self, addr: Address, data: &[u8]) -> Result<(), MemAccessFault> {
        if data.is_empty() {
            return Ok(());
        }
        let end = checked_end(addr, data.len() as u64)?;
        if !self.shared_ram.is_empty()
            && self.span_overlaps_shared_ram(addr.space, addr.offset, data.len() as u64)
        {
            return self.write_phys_raw_shared_or_mixed(addr, data, true, true);
        }
        let _checked = end;
        self.write_phys_raw_private(addr, data)
    }

    pub(super) fn validate_mapped_private(
        &self,
        addr: Address,
        len: usize,
    ) -> Result<(), MemAccessFault> {
        let end = addr.offset + len as u64;
        let mut cursor = addr.offset;
        while cursor < end {
            let pfn = cursor >> PAGE_SHIFT;
            let page_off = (cursor & PAGE_MASK) as usize;
            let count = ((end - cursor) as usize).min(PAGE_SIZE - page_off);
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
            if (view.and & PagePerm::MAP.bits()) == 0 {
                for i in 0..count {
                    if (view.perm[page_off + i] & PagePerm::MAP.bits()) == 0 {
                        return Err(MemAccessFault::Fault {
                            addr: Address::new(addr.space, cursor + i as u64),
                            kind: MemFaultKind::Unmapped,
                        });
                    }
                }
            }
            cursor += count as u64;
        }
        Ok(())
    }

    pub(super) fn write_phys_raw_private(
        &mut self,
        addr: Address,
        data: &[u8],
    ) -> Result<(), MemAccessFault> {
        let end = addr.offset + data.len() as u64;
        self.validate_mapped_private(addr, data.len())?;
        let mut cursor = addr.offset;
        let mut src_off = 0usize;
        while cursor < end {
            let pfn = cursor >> PAGE_SHIFT;
            let page_off = (cursor & PAGE_MASK) as usize;
            let count = ((end - cursor) as usize).min(PAGE_SIZE - page_off);
            let slice = &data[src_off..src_off + count];
            if self
                .try_write_huge_in_place(
                    addr.space,
                    pfn,
                    page_off,
                    slice,
                    true,
                    data.len() >= 256 * 1024,
                )
                .is_none()
            {
                self.mutate_page(addr.space, pfn, false, |page, and, or| {
                    page.data[page_off..page_off + count].copy_from_slice(slice);
                    page.perm[page_off..page_off + count]
                        .iter_mut()
                        .for_each(|p| *p |= PagePerm::INIT.bits());
                    *or |= PagePerm::INIT.bits();
                    if count == PAGE_SIZE {
                        *and |= PagePerm::INIT.bits();
                    }
                });
            }
            cursor += count as u64;
            src_off += count;
        }
        Ok(())
    }

    /// Translate `addr` using the attached [`VaTranslator`] when `paging_enabled` is `true`;
    /// returns an identity mapping when paging is disabled.
    pub fn translate_va(
        &mut self,
        addr: Address,
        access: VaAccess,
    ) -> Result<VaTranslation, MemAccessFault> {
        if !self.paging_enabled {
            return Ok(VaTranslation {
                paddr: addr.offset,
                page_size: PAGE_SIZE as u64,
                writable: true,
                executable: true,
            });
        }
        let Some(tr) = self.translator.as_ref().map(Arc::clone) else {
            return Ok(VaTranslation {
                paddr: addr.offset,
                page_size: PAGE_SIZE as u64,
                writable: true,
                executable: true,
            });
        };
        let space = addr.space;
        // Buffer page-table A/D writes inside a local `RefCell` so both `phys_read` and
        // `phys_write` can coexist with zero `unsafe`, then flush them into `self`.
        let pending_writes: RefCell<Vec<(u64, Vec<u8>)>> = RefCell::new(Vec::new());
        let res = {
            let spaces = &self.spaces;
            let shared = &self.shared_ram;
            let mut pr = |pa: u64, buf: &mut [u8]| -> Result<(), MemFaultKind> {
                read_spaces_phys(spaces, shared, Address::new(space, pa), buf)
                    .map_err(fault_to_kind)?;
                for (w_pa, w_data) in pending_writes.borrow().iter() {
                    overlay_write(*w_pa, w_data, pa, buf);
                }
                Ok(())
            };
            let mut pw = |pa: u64, data: &[u8]| -> Result<(), MemFaultKind> {
                let mut probe = [0u8; 8];
                let mut off = 0usize;
                while off < data.len() {
                    let n = (data.len() - off).min(probe.len());
                    read_spaces_phys(
                        spaces,
                        shared,
                        Address::new(space, pa.wrapping_add(off as u64)),
                        &mut probe[..n],
                    )
                    .map_err(fault_to_kind)?;
                    off += n;
                }
                pending_writes.borrow_mut().push((pa, data.to_vec()));
                Ok(())
            };
            tr.translate_in_mode(self.mmu_mode, space, addr.offset, access, &mut pr, &mut pw)
        };
        for (pa, data) in pending_writes.into_inner() {
            self.write_phys_raw(Address::new(space, pa), &data)?;
        }
        res.map_err(|kind| MemAccessFault::Fault { addr, kind })
    }

    pub(super) fn translate_va_ro(
        &self,
        addr: Address,
        access: VaAccess,
        reject_writes: bool,
    ) -> Result<VaTranslation, MemAccessFault> {
        let Some(tr) = self.translator.as_ref() else {
            return Ok(VaTranslation {
                paddr: addr.offset,
                page_size: PAGE_SIZE as u64,
                writable: true,
                executable: true,
            });
        };
        let space = addr.space;
        let spaces = &self.spaces;
        let shared = &self.shared_ram;
        let mut pr = |pa: u64, buf: &mut [u8]| -> Result<(), MemFaultKind> {
            read_spaces_phys(spaces, shared, Address::new(space, pa), buf).map_err(fault_to_kind)
        };
        let mut pw = |_pa: u64, _data: &[u8]| -> Result<(), MemFaultKind> {
            if reject_writes {
                Err(MemFaultKind::NoWrite)
            } else {
                Ok(())
            }
        };
        tr.translate_in_mode(self.mmu_mode, space, addr.offset, access, &mut pr, &mut pw)
            .map_err(|kind| MemAccessFault::Fault { addr, kind })
    }

    /// Translate the `4 KiB` virtual page `va_pfn` for instruction fetch without mutating TLBs
    /// or page-table A/D bits, returning `(phys_pfn, page_size, executable)`.
    ///
    /// When `bypass_tlb` is `true` (used to revalidate cached JIT code pages after a TLB flush),
    /// skips the internal `exec_tlb` and queries the attached [`VaTranslator`] directly, failing
    /// closed (`Err`) if an A-bit update would be required. When `paging_enabled` is `false`,
    /// returns the identity mapping `(va_pfn, 4096, true)`.
    pub fn translate_exec_pfn_ro(
        &self,
        space: AddressSpaceId,
        va_pfn: u64,
        bypass_tlb: bool,
    ) -> Result<(u64, u64, bool), MemAccessFault> {
        if !self.paging_enabled {
            return Ok((va_pfn, PAGE_SIZE as u64, true));
        }
        if !bypass_tlb {
            let idx = self.tlb_index(space, va_pfn);
            let e = &self.tlb_meta.exec_tlb[idx];
            if e.valid && e.space == space && e.pfn == va_pfn && e.mmu_mode == self.mmu_mode {
                return Ok((e.phys_pfn, PAGE_SIZE as u64, true));
            }
        }
        let va = Address::new(space, va_pfn << PAGE_SHIFT);
        let tr = self.translate_va_ro(va, VaAccess::Exec, bypass_tlb)?;
        Ok((
            tr.paddr >> PAGE_SHIFT,
            tr.page_size.max(PAGE_SIZE as u64),
            tr.executable,
        ))
    }

    /// Return `true` when physical page `phys_pfn` in `space` is mapped with uniform `MAP | READ`
    /// (and `EXEC` when `require_exec` is `true`).
    #[must_use]
    pub fn is_phys_page_exec(
        &self,
        space: AddressSpaceId,
        phys_pfn: u64,
        require_exec: bool,
    ) -> bool {
        if self.pfn_overlaps_shared_ram(space, phys_pfn) {
            return self.is_phys_page_exec_shared(space, phys_pfn, require_exec);
        }
        let mut req = PagePerm::MAP.bits() | PagePerm::READ.bits();
        if require_exec {
            req |= PagePerm::EXEC.bits();
        }
        self.spaces
            .get(&space)
            .and_then(|s| s.chunks.get(&(phys_pfn >> L1_SHIFT)))
            .and_then(|c| c.perm_summary((phys_pfn & L1_MASK) as usize))
            .is_some_and(|(and, _or)| (and & req) == req)
    }

    pub(super) fn check_mte_and_strip(
        &self,
        addr: Address,
        len: u64,
    ) -> Result<Address, MemAccessFault> {
        let ptr_tag = mte_ptr_tag(addr.offset);
        let untagged = mte_strip_tag(addr.offset);
        let end = checked_end(Address::new(addr.space, untagged), len)?;
        let first = untagged >> MTE_GRANULE_SHIFT;
        let last = end.saturating_sub(1) >> MTE_GRANULE_SHIFT;
        for g in first..=last {
            let gran_tag = self.mte_tags.get(&(addr.space, g)).copied().unwrap_or(0);
            if gran_tag != ptr_tag {
                return Err(MemAccessFault::Fault {
                    addr,
                    kind: MemFaultKind::TagMismatch,
                });
            }
        }
        Ok(Address::new(addr.space, untagged))
    }

    #[inline]
    fn record_phys_fault(
        &mut self,
        va_base: Address,
        pa_base: u64,
        err: MemAccessFault,
    ) -> MemAccessFault {
        if let MemAccessFault::Fault { addr: fault_pa, .. } = err {
            let delta = fault_pa.offset.saturating_sub(pa_base);
            self.last_phys_fault_va = Some(Address::new(
                va_base.space,
                va_base.offset.wrapping_add(delta),
            ));
        }
        err
    }

    pub(super) fn read_bytes_checked(
        &mut self,
        addr: Address,
        buf: &mut [u8],
    ) -> Result<(), MemAccessFault> {
        if self.last_phys_fault_va.is_some() {
            self.last_phys_fault_va = None;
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
            let vpn_pfn = cursor >> PAGE_SHIFT;
            let idx = self.tlb_index(eff.space, vpn_pfn);
            let entry = &self.read_tlb[idx];
            if entry.valid
                && entry.space == eff.space
                && entry.pfn == vpn_pfn
                && entry.mmu_mode == mode
                && (entry.uniform_and & req) == req
                && (entry.uniform_or & watch) == 0
            {
                if let Some(page) = entry.page.as_ref() {
                    buf[dst_off..dst_off + count]
                        .copy_from_slice(&page.data[page_off..page_off + count]);
                    cursor += count as u64;
                    dst_off += count;
                    continue;
                }
                if let Some(view) = self
                    .spaces
                    .get(&eff.space)
                    .and_then(|s| s.get_page_view(entry.phys_pfn))
                {
                    buf[dst_off..dst_off + count]
                        .copy_from_slice(&view.data[page_off..page_off + count]);
                    cursor += count as u64;
                    dst_off += count;
                    continue;
                }
            }
            let s = self.tlb_meta.shared_va_tlb[idx];
            if s.valid
                && s.space == eff.space
                && s.pfn == vpn_pfn
                && s.mmu_mode == mode
                && s.readable
            {
                let pa = Address::new(eff.space, (s.phys_pfn << PAGE_SHIFT) | (page_off as u64));
                let va = Address::new(eff.space, cursor);
                if let Err(err) = self.read_bytes_ro_inner(
                    pa,
                    &mut buf[dst_off..dst_off + count],
                    req,
                    watch,
                    true,
                ) {
                    return Err(self.record_phys_fault(va, pa.offset, err));
                }
                cursor += count as u64;
                dst_off += count;
                continue;
            }
            let va = Address::new(eff.space, cursor);
            let tr = self.translate_va(va, VaAccess::Read)?;
            let pa = Address::new(eff.space, tr.paddr);
            if let Err(err) =
                self.read_bytes_ro_inner(pa, &mut buf[dst_off..dst_off + count], req, watch, true)
            {
                return Err(self.record_phys_fault(va, tr.paddr, err));
            }
            let phys_pfn = tr.paddr >> PAGE_SHIFT;
            if self.pfn_overlaps_shared_ram(eff.space, phys_pfn) {
                self.record_shared_va_tlb(idx, eff.space, vpn_pfn, phys_pfn, mode, VaAccess::Read);
                self.has_paged_tlb = true;
            } else if let Some((page_opt, and, or)) = self.spaces.get(&eff.space).and_then(|s| {
                let view = s.get_page_view(phys_pfn)?;
                let p = s.get_page_slot(phys_pfn).map(|(pg, _, _)| Arc::clone(pg));
                Some((p, view.and, view.or))
            }) && (and & req) == req
                && (or & watch) == 0
            {
                self.set_read_tlb(
                    idx,
                    ReadTlbEntry {
                        space: eff.space,
                        pfn: vpn_pfn,
                        phys_pfn,
                        mmu_mode: mode,
                        valid: true,
                        uniform_and: and,
                        uniform_or: or,
                        page_shift: tr.page_shift(),
                        page: page_opt,
                    },
                );
                self.has_paged_tlb = true;
            }
            cursor += count as u64;
            dst_off += count;
        }
        Ok(())
    }

    pub(super) fn write_bytes_checked(
        &mut self,
        addr: Address,
        data: &[u8],
    ) -> Result<(), MemAccessFault> {
        if self.last_phys_fault_va.is_some() {
            self.last_phys_fault_va = None;
        }
        let eff = if self.mte_enabled {
            self.check_mte_and_strip(addr, data.len() as u64)?
        } else {
            addr
        };
        let _end = checked_end(eff, data.len() as u64)?;
        if !self.paging_enabled {
            return self.write_bytes_slow(eff, data);
        }
        let req = (PagePerm::MAP | PagePerm::WRITE).bits();
        let watch = PagePerm::WRITE_WATCH.bits();
        let code = PagePerm::IN_CODE_CACHE.bits();
        let mode = self.mmu_mode;
        let first_off = (eff.offset & PAGE_MASK) as usize;
        if first_off + data.len() <= PAGE_SIZE && !self.check_uninit {
            let vpn_pfn = eff.offset >> PAGE_SHIFT;
            let idx = self.tlb_index(eff.space, vpn_pfn);
            let w = self.write_tlb[idx];
            if w.valid
                && w.space == eff.space
                && w.pfn == vpn_pfn
                && w.mmu_mode == mode
                && (w.uniform_and & req) == req
                && (w.uniform_or & (watch | code)) == 0
            {
                let pa = (w.phys_pfn << PAGE_SHIFT) | (first_off as u64);
                return self
                    .write_bytes_slow(Address::new(eff.space, pa), data)
                    .map_err(|err| self.record_phys_fault(eff, pa, err));
            }
            let s = self.tlb_meta.shared_va_tlb[idx];
            if s.valid
                && s.space == eff.space
                && s.pfn == vpn_pfn
                && s.mmu_mode == mode
                && s.writable
            {
                let pa = (s.phys_pfn << PAGE_SHIFT) | (first_off as u64);
                return self
                    .write_bytes_slow(Address::new(eff.space, pa), data)
                    .map_err(|err| self.record_phys_fault(eff, pa, err));
            }
        }
        let mut spans: Vec<(u64, u64, u64, usize, usize, u8)> = Vec::new();
        let mut cursor = eff.offset;
        let mut off_in_data = 0usize;
        while off_in_data < data.len() {
            let page_off = (cursor & PAGE_MASK) as usize;
            let count = (data.len() - off_in_data).min(PAGE_SIZE - page_off);
            let vpn_pfn = cursor >> PAGE_SHIFT;
            let va = Address::new(eff.space, cursor);
            let tr = self.translate_va(va, VaAccess::Write)?;
            if !tr.writable {
                return Err(MemAccessFault::Fault {
                    addr: va,
                    kind: MemFaultKind::PermissionDenied,
                });
            }
            if let Err(err) =
                self.validate_write_phys(Address::new(eff.space, tr.paddr), count, req, watch)
            {
                return Err(self.record_phys_fault(va, tr.paddr, err));
            }
            spans.push((
                vpn_pfn,
                cursor,
                tr.paddr,
                off_in_data,
                count,
                tr.page_shift(),
            ));
            cursor += count as u64;
            off_in_data += count;
        }
        for (vpn_pfn, va_cur, pa, src_off, count, pshift) in spans {
            if let Err(err) =
                self.write_bytes_slow(Address::new(eff.space, pa), &data[src_off..src_off + count])
            {
                return Err(self.record_phys_fault(Address::new(eff.space, va_cur), pa, err));
            }
            let phys_pfn = pa >> PAGE_SHIFT;
            let idx = self.tlb_index(eff.space, vpn_pfn);
            if self.pfn_overlaps_shared_ram(eff.space, phys_pfn) {
                self.record_shared_va_tlb(idx, eff.space, vpn_pfn, phys_pfn, mode, VaAccess::Write);
                self.has_paged_tlb = true;
            } else if let Some(view) = self
                .spaces
                .get(&eff.space)
                .and_then(|s| s.get_page_view(phys_pfn))
                && (view.and & req) == req
                && (view.or & (watch | code)) == 0
            {
                self.set_write_tlb(
                    idx,
                    WriteTlbEntry {
                        space: eff.space,
                        pfn: vpn_pfn,
                        phys_pfn,
                        mmu_mode: mode,
                        valid: true,
                        uniform_and: view.and,
                        uniform_or: view.or,
                        page_shift: pshift,
                    },
                );
                self.has_paged_tlb = true;
            }
        }
        Ok(())
    }

    /// Mutable variant of [`Self::fetch_bytes`] allowing guest page-table A-bit updates
    /// when live paging is enabled.
    pub fn fetch_bytes_mut(
        &mut self,
        addr: Address,
        buf: &mut [u8],
        check_exec: bool,
    ) -> Result<usize, MemAccessFault> {
        if self.last_phys_fault_va.is_some() {
            self.last_phys_fault_va = None;
        }
        if !self.paging_enabled {
            if !self.mte_enabled && !buf.is_empty() {
                let page_off = (addr.offset & PAGE_MASK) as usize;
                if page_off + buf.len() <= PAGE_SIZE {
                    let pfn = addr.offset >> PAGE_SHIFT;
                    let idx = self.tlb_index(addr.space, pfn);
                    let mode = self.mmu_mode;
                    let exec_req = if check_exec {
                        PagePerm::MAP.bits() | PagePerm::READ.bits() | PagePerm::EXEC.bits()
                    } else {
                        PagePerm::MAP.bits() | PagePerm::READ.bits()
                    };
                    let e = &self.tlb_meta.exec_tlb[idx];
                    if e.valid
                        && e.space == addr.space
                        && e.pfn == pfn
                        && e.mmu_mode == mode
                        && (e.uniform_and & exec_req) == exec_req
                        && let Some(page) = e.page.as_ref()
                    {
                        let src = &page.data[page_off..page_off + buf.len()];
                        match buf.len() {
                            4 => buf[..4].copy_from_slice(&src[..4]),
                            2 => buf[..2].copy_from_slice(&src[..2]),
                            16 => buf[..16].copy_from_slice(&src[..16]),
                            _ => buf.copy_from_slice(src),
                        }
                        return Ok(buf.len());
                    }
                    let got = self.fetch_bytes_phys(addr, buf, check_exec)?;
                    let cache_req =
                        PagePerm::MAP.bits() | PagePerm::READ.bits() | PagePerm::EXEC.bits();
                    if got == buf.len()
                        && !self.pfn_overlaps_shared_ram(addr.space, pfn)
                        && let Some((page_opt, and, or)) =
                            self.spaces.get(&addr.space).and_then(|s| {
                                let view = s.get_page_view(pfn)?;
                                let p = s.get_page_slot(pfn).map(|(pg, _, _)| Arc::clone(pg));
                                Some((p, view.and, view.or))
                            })
                        && (and & cache_req) == cache_req
                    {
                        self.set_exec_tlb(
                            idx,
                            ReadTlbEntry {
                                space: addr.space,
                                pfn,
                                phys_pfn: pfn,
                                mmu_mode: mode,
                                valid: true,
                                uniform_and: and,
                                uniform_or: or,
                                page_shift: PAGE_SHIFT as u8,
                                page: page_opt,
                            },
                        );
                    }
                    return Ok(got);
                }
            }
            return self.fetch_bytes(addr, buf, check_exec);
        }
        if buf.is_empty() {
            return Ok(0);
        }
        let start = if self.mte_enabled {
            mte_strip_tag(addr.offset)
        } else {
            addr.offset
        };
        let mut fetched = 0usize;
        let mut cursor = start;
        let mode = self.mmu_mode;
        let exec_req = if check_exec {
            PagePerm::MAP.bits() | PagePerm::READ.bits() | PagePerm::EXEC.bits()
        } else {
            PagePerm::MAP.bits() | PagePerm::READ.bits()
        };
        let cache_req = PagePerm::MAP.bits() | PagePerm::READ.bits() | PagePerm::EXEC.bits();
        while fetched < buf.len() {
            let page_off = (cursor & PAGE_MASK) as usize;
            let take = (buf.len() - fetched).min(PAGE_SIZE - page_off);
            let vpn = cursor >> PAGE_SHIFT;
            let idx = self.tlb_index(addr.space, vpn);
            let e = &self.tlb_meta.exec_tlb[idx];
            if e.valid
                && e.space == addr.space
                && e.pfn == vpn
                && e.mmu_mode == mode
                && (e.uniform_and & exec_req) == exec_req
            {
                let src_opt = e.page.as_ref().map(|p| &p.data).or_else(|| {
                    self.spaces
                        .get(&addr.space)
                        .and_then(|s| s.get_page_view(e.phys_pfn))
                        .map(|v| v.data)
                });
                if let Some(data_page) = src_opt {
                    let src = &data_page[page_off..page_off + take];
                    let dst = &mut buf[fetched..fetched + take];
                    match take {
                        4 => dst[..4].copy_from_slice(&src[..4]),
                        2 => dst[..2].copy_from_slice(&src[..2]),
                        16 => dst[..16].copy_from_slice(&src[..16]),
                        _ => dst.copy_from_slice(src),
                    }
                    fetched += take;
                    match cursor.checked_add(take as u64) {
                        Some(next) => cursor = next,
                        None => break,
                    }
                    continue;
                }
            }
            let s = self.tlb_meta.shared_va_tlb[idx];
            if s.valid
                && s.space == addr.space
                && s.pfn == vpn
                && s.mmu_mode == mode
                && s.executable
            {
                let pa = (s.phys_pfn << PAGE_SHIFT) | (page_off as u64);
                let va = Address::new(addr.space, cursor);
                let got = match self.fetch_bytes_phys(
                    Address::new(addr.space, pa),
                    &mut buf[fetched..fetched + take],
                    check_exec,
                ) {
                    Ok(n) => n,
                    Err(_e) if fetched > 0 => break,
                    Err(e) => return Err(self.record_phys_fault(va, pa, e)),
                };
                fetched += got;
                if got < take {
                    break;
                }
                match cursor.checked_add(got as u64) {
                    Some(next) => cursor = next,
                    None => break,
                }
                continue;
            }
            let va = Address::new(addr.space, cursor);
            let tr = match self.translate_va(va, VaAccess::Exec) {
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
                Err(e) => return Err(self.record_phys_fault(va, tr.paddr, e)),
            };
            if tr.executable && got == take {
                let phys_pfn = tr.paddr >> PAGE_SHIFT;
                if self.pfn_overlaps_shared_ram(addr.space, phys_pfn) {
                    self.record_shared_va_tlb(idx, addr.space, vpn, phys_pfn, mode, VaAccess::Exec);
                    self.has_paged_tlb = true;
                } else if let Some((page_opt, and, or)) =
                    self.spaces.get(&addr.space).and_then(|s| {
                        let view = s.get_page_view(phys_pfn)?;
                        let p = s.get_page_slot(phys_pfn).map(|(pg, _, _)| Arc::clone(pg));
                        Some((p, view.and, view.or))
                    })
                    && (and & cache_req) == cache_req
                {
                    self.set_exec_tlb(
                        idx,
                        ReadTlbEntry {
                            space: addr.space,
                            pfn: vpn,
                            phys_pfn,
                            mmu_mode: mode,
                            valid: true,
                            uniform_and: and,
                            uniform_or: or,
                            page_shift: tr.page_shift(),
                            page: page_opt,
                        },
                    );
                    self.has_paged_tlb = true;
                }
            }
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
}

fn read_spaces_phys(
    spaces: &BTreeMap<AddressSpaceId, SpaceMem>,
    shared: &[SharedRamAttachment],
    addr: Address,
    buf: &mut [u8],
) -> Result<(), MemAccessFault> {
    if overlaps_any_shared(shared, addr.space, addr.offset, buf.len() as u64) {
        let end = checked_end(addr, buf.len() as u64)?;
        let _checked = end;
        for seg in super::shared_route::split_across_shared(
            shared,
            addr.space,
            addr.offset,
            buf.len() as u64,
        ) {
            match seg {
                super::shared_route::SharedSplit::Private {
                    addr: pa,
                    len,
                    buf_off,
                } => read_spaces_phys(
                    spaces,
                    &[],
                    Address::new(addr.space, pa),
                    &mut buf[buf_off..buf_off + len as usize],
                )?,
                super::shared_route::SharedSplit::Shared {
                    att,
                    rel_off,
                    len,
                    buf_off,
                } => att.region.read_bytes_raw_at(
                    super::shared_ram::FaultOrigin {
                        space: addr.space,
                        base: att.base,
                    },
                    rel_off,
                    &mut buf[buf_off..buf_off + len as usize],
                )?,
            }
        }
        return Ok(());
    }
    let mut cursor = addr.offset;
    let mut dst_off = 0usize;
    while dst_off < buf.len() {
        let pfn = cursor >> PAGE_SHIFT;
        let page_off = (cursor & PAGE_MASK) as usize;
        let count = (buf.len() - dst_off).min(PAGE_SIZE - page_off);
        let Some(view) = spaces.get(&addr.space).and_then(|s| s.get_page_view(pfn)) else {
            return Err(MemAccessFault::Fault {
                addr: Address::new(addr.space, cursor),
                kind: MemFaultKind::Unmapped,
            });
        };
        if (view.and & PagePerm::MAP.bits()) != 0 {
            buf[dst_off..dst_off + count].copy_from_slice(&view.data[page_off..page_off + count]);
        } else {
            for i in 0..count {
                if (view.perm[page_off + i] & PagePerm::MAP.bits()) == 0 {
                    return Err(MemAccessFault::Fault {
                        addr: Address::new(addr.space, cursor + i as u64),
                        kind: MemFaultKind::Unmapped,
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

fn overlay_write(w_pa: u64, w_data: &[u8], r_pa: u64, r_buf: &mut [u8]) {
    let w_end = w_pa.saturating_add(w_data.len() as u64);
    let r_end = r_pa.saturating_add(r_buf.len() as u64);
    let lo = w_pa.max(r_pa);
    let hi = w_end.min(r_end);
    if lo < hi {
        let ws = (lo - w_pa) as usize;
        let rs = (lo - r_pa) as usize;
        let n = (hi - lo) as usize;
        r_buf[rs..rs + n].copy_from_slice(&w_data[ws..ws + n]);
    }
}

const fn fault_to_kind(fault: MemAccessFault) -> MemFaultKind {
    match fault {
        MemAccessFault::Fault { kind, .. } => kind,
        MemAccessFault::Watchpoint { .. } => MemFaultKind::PermissionDenied,
    }
}
