// SPDX-License-Identifier: MIT OR Apache-2.0
//! Attachment management and cross-boundary physical access routing for [`SharedRamRegion`]
//! inside [`SoftMmu`].

use gndli_core::{AddrRange, Address, AddressSpaceId};

use super::shared_ram::{
    FaultOrigin, SharedRamAttachment, SharedRamEpochs, SharedRamRegion, WatchpointOp,
};
use super::{MemUndoChunk, PAGE_MASK, PAGE_SHIFT, PAGE_SIZE, PagePerm, SoftMmu, checked_end};
use crate::error::{MemAccessFault, MemFaultKind};

/// One contiguous sub-span produced by [`split_across_shared`].
pub(super) enum SharedSplit<'a> {
    Private {
        addr: u64,
        len: u64,
        buf_off: usize,
    },
    Shared {
        att: &'a SharedRamAttachment,
        rel_off: u64,
        len: u64,
        buf_off: usize,
    },
}

#[inline]
fn find_containing_shared(
    attachments: &[SharedRamAttachment],
    space: AddressSpaceId,
    start: u64,
    len: u64,
) -> Option<&SharedRamAttachment> {
    let end = start.checked_add(len)?;
    attachments
        .iter()
        .find(|a| a.space.0 == space.0 && start >= a.base && end <= a.end)
}

#[inline]
pub(super) fn overlaps_any_shared(
    attachments: &[SharedRamAttachment],
    space: AddressSpaceId,
    start: u64,
    len: u64,
) -> bool {
    !attachments.is_empty() && len != 0 && attachments.iter().any(|a| a.overlaps(space, start, len))
}

pub(super) fn split_across_shared(
    attachments: &[SharedRamAttachment],
    space: AddressSpaceId,
    start: u64,
    len: u64,
) -> Vec<SharedSplit<'_>> {
    let mut out = Vec::new();
    let end = start + len;
    let mut cursor = start;
    while cursor < end {
        let buf_off = (cursor - start) as usize;
        let mut containing: Option<&SharedRamAttachment> = None;
        let mut next_start = end;
        for att in attachments {
            if att.space != space || att.base == att.end {
                continue;
            }
            if cursor >= att.base && cursor < att.end {
                containing = Some(att);
                break;
            }
            if att.base > cursor && att.base < next_start {
                next_start = att.base;
            }
        }
        if let Some(att) = containing {
            let chunk = end.min(att.end) - cursor;
            out.push(SharedSplit::Shared {
                att,
                rel_off: cursor - att.base,
                len: chunk,
                buf_off,
            });
            cursor += chunk;
        } else {
            let chunk = next_start - cursor;
            out.push(SharedSplit::Private {
                addr: cursor,
                len: chunk,
                buf_off,
            });
            cursor += chunk;
        }
    }
    out
}

impl SoftMmu {
    /// Attach `region` into `space` at `[base, base + region.size())`.
    ///
    /// Rejects address overflow and overlap with any already-attached shared RAM region in
    /// `space`. Flushes all per-CPU TLBs so shared pages can never be served from a cached
    /// raw pointer.
    pub fn attach_shared_ram(
        &mut self,
        space: AddressSpaceId,
        base: u64,
        region: SharedRamRegion,
    ) -> Result<(), MemAccessFault> {
        let end = checked_end(Address::new(space, base), region.size())?;
        if overlaps_any_shared(&self.shared_ram, space, base, region.size()) {
            return Err(MemAccessFault::Fault {
                addr: Address::new(space, base),
                kind: MemFaultKind::PermissionDenied,
            });
        }
        self.shared_ram.push(SharedRamAttachment {
            space,
            base,
            end,
            region,
        });
        self.shared_ram.sort_by_key(|a| (a.space, a.base));
        self.shared_attach_epoch = self.shared_attach_epoch.wrapping_add(1);
        self.seen_shared_smc_epoch = self.shared_ram_epochs().smc_epoch;
        self.flush_tlb_all();
        Ok(())
    }

    /// Detach the shared RAM region anchored at `(space, base)`, returning it if present.
    pub fn detach_shared_ram(
        &mut self,
        space: AddressSpaceId,
        base: u64,
    ) -> Option<SharedRamRegion> {
        let pos = self
            .shared_ram
            .iter()
            .position(|a| a.space == space && a.base == base)?;
        let removed = self.shared_ram.remove(pos);
        // Fold the detached region's epochs into retired accumulators so detaching a region with
        // `smc_epoch == 1` while another region remains attached can never cancel the `+1` bump.
        self.shared_retired_data_version = self
            .shared_retired_data_version
            .wrapping_add(removed.region.data_version());
        self.shared_retired_smc_epoch = self
            .shared_retired_smc_epoch
            .wrapping_add(removed.region.smc_epoch());
        self.shared_attach_epoch = self.shared_attach_epoch.wrapping_add(1);
        self.seen_shared_smc_epoch = self.shared_ram_epochs().smc_epoch;
        self.flush_tlb_all();
        Some(removed.region)
    }

    /// Return `true` when at least one [`SharedRamRegion`] is currently attached.
    #[inline]
    #[must_use]
    pub fn has_shared_ram(&self) -> bool {
        !self.shared_ram.is_empty()
    }

    /// Borrow all attached [`SharedRamAttachment`] descriptors sorted by `(space, base)`.
    #[inline]
    #[must_use]
    pub fn shared_ram_regions(&self) -> &[SharedRamAttachment] {
        &self.shared_ram
    }

    /// Enable or disable atomic `IN_CODE_CACHE` marking during instruction fetches from attached
    /// [`SharedRamRegion`]s (used while compiling JIT blocks to prevent fetch-vs-write SMC races).
    #[inline]
    pub fn set_mark_shared_code_on_fetch(&mut self, enabled: bool) {
        self.mark_shared_code_on_fetch = enabled;
    }

    /// Return `true` when instruction fetches from attached [`SharedRamRegion`]s atomically arm
    /// [`PagePerm::IN_CODE_CACHE`].
    #[inline]
    #[must_use]
    pub const fn mark_shared_code_on_fetch(&self) -> bool {
        self.mark_shared_code_on_fetch
    }

    /// Return the combined monotonic [`SharedRamEpochs`] across all attached and retired shared
    /// RAM regions plus the attach/detach generation counter.
    #[inline]
    #[must_use]
    pub fn shared_ram_epochs(&self) -> SharedRamEpochs {
        let mut data_version = self
            .shared_attach_epoch
            .wrapping_add(self.shared_retired_data_version);
        let mut smc_epoch = self
            .shared_attach_epoch
            .wrapping_add(self.shared_retired_smc_epoch);
        for att in &self.shared_ram {
            data_version = data_version.wrapping_add(att.region.data_version());
            smc_epoch = smc_epoch.wrapping_add(att.region.smc_epoch());
        }
        SharedRamEpochs {
            data_version,
            smc_epoch,
        }
    }

    /// Return `true` if the aggregate shared-RAM `smc_epoch` has advanced since the previous
    /// call (or since the most recent attach/detach), updating the internal watermark.
    pub fn has_shared_ram_smc_since(&mut self) -> bool {
        if self.shared_ram.is_empty() {
            return false;
        }
        let cur = self.shared_ram_epochs().smc_epoch;
        if cur != self.seen_shared_smc_epoch {
            self.seen_shared_smc_epoch = cur;
            true
        } else {
            false
        }
    }

    /// Return `true` when paging is disabled and physical page `pfn` overlaps an attached
    /// [`SharedRamRegion`] (used by JIT helpers to skip futile `NativeTlb` refills).
    #[inline]
    #[must_use]
    pub fn is_unpaged_shared_page(&self, space: AddressSpaceId, pfn: u64) -> bool {
        !self.shared_ram.is_empty()
            && !self.paging_enabled
            && self.pfn_overlaps_shared_ram(space, pfn)
    }

    #[inline]
    pub(super) fn pfn_overlaps_shared_ram(&self, space: AddressSpaceId, pfn: u64) -> bool {
        if self.shared_ram.is_empty() || pfn > (u64::MAX >> PAGE_SHIFT) {
            return false;
        }
        overlaps_any_shared(&self.shared_ram, space, pfn << PAGE_SHIFT, PAGE_SIZE as u64)
    }

    #[inline]
    pub(super) fn span_overlaps_shared_ram(
        &self,
        space: AddressSpaceId,
        start: u64,
        len: u64,
    ) -> bool {
        overlaps_any_shared(&self.shared_ram, space, start, len)
    }

    pub(super) fn read_shared_or_mixed(
        &self,
        addr: Address,
        buf: &mut [u8],
        req: u8,
        watch: u8,
        check_watch: bool,
    ) -> Result<(), MemAccessFault> {
        let check_uninit = (req & PagePerm::INIT.bits()) != 0;
        if let Some(att) =
            find_containing_shared(&self.shared_ram, addr.space, addr.offset, buf.len() as u64)
        {
            return att.region.read_bytes_at(
                FaultOrigin {
                    space: addr.space,
                    base: att.base,
                },
                addr.offset - att.base,
                buf,
                check_uninit,
                check_watch,
            );
        }
        for seg in split_across_shared(&self.shared_ram, addr.space, addr.offset, buf.len() as u64)
        {
            match seg {
                SharedSplit::Private {
                    addr: pa,
                    len,
                    buf_off,
                } => self.read_bytes_private_phys(
                    Address::new(addr.space, pa),
                    &mut buf[buf_off..buf_off + len as usize],
                    req,
                    watch,
                    check_watch,
                )?,
                SharedSplit::Shared {
                    att,
                    rel_off,
                    len,
                    buf_off,
                } => att.region.read_bytes_at(
                    FaultOrigin {
                        space: addr.space,
                        base: att.base,
                    },
                    rel_off,
                    &mut buf[buf_off..buf_off + len as usize],
                    check_uninit,
                    check_watch,
                )?,
            }
        }
        Ok(())
    }

    pub(super) fn fetch_shared_or_mixed(
        &self,
        addr: Address,
        buf: &mut [u8],
        check_exec: bool,
    ) -> Result<usize, MemAccessFault> {
        let max_len = (buf.len() as u64).min(u64::MAX - addr.offset);
        if max_len == buf.len() as u64
            && let Some(att) =
                find_containing_shared(&self.shared_ram, addr.space, addr.offset, max_len)
        {
            return att.region.fetch_bytes_at(
                FaultOrigin {
                    space: addr.space,
                    base: att.base,
                },
                addr.offset - att.base,
                buf,
                check_exec,
                self.mark_shared_code_on_fetch,
            );
        }
        let mut fetched = 0usize;
        for seg in split_across_shared(&self.shared_ram, addr.space, addr.offset, max_len) {
            let (want, res) = match seg {
                SharedSplit::Private {
                    addr: pa,
                    len,
                    buf_off,
                } => (
                    len as usize,
                    self.fetch_bytes_private_phys(
                        Address::new(addr.space, pa),
                        &mut buf[buf_off..buf_off + len as usize],
                        check_exec,
                    ),
                ),
                SharedSplit::Shared {
                    att,
                    rel_off,
                    len,
                    buf_off,
                } => (
                    len as usize,
                    att.region.fetch_bytes_at(
                        FaultOrigin {
                            space: addr.space,
                            base: att.base,
                        },
                        rel_off,
                        &mut buf[buf_off..buf_off + len as usize],
                        check_exec,
                        self.mark_shared_code_on_fetch,
                    ),
                ),
            };
            match res {
                Ok(n) => {
                    fetched += n;
                    if n < want {
                        break;
                    }
                }
                Err(_e) if fetched > 0 => break,
                Err(e) => return Err(e),
            }
        }
        if fetched == max_len as usize
            && fetched < buf.len()
            && let Ok(n) = self.fetch_bytes_private_phys(
                Address::new(addr.space, u64::MAX),
                &mut buf[fetched..fetched + 1],
                check_exec,
            )
        {
            fetched += n;
        }
        Ok(fetched)
    }

    pub(super) fn validate_write_shared_or_mixed(
        &self,
        addr: Address,
        len: usize,
        req: u8,
        watch: u8,
    ) -> Result<(), MemAccessFault> {
        if let Some(att) =
            find_containing_shared(&self.shared_ram, addr.space, addr.offset, len as u64)
        {
            return att.region.validate_write_at(
                FaultOrigin {
                    space: addr.space,
                    base: att.base,
                },
                addr.offset - att.base,
                len,
            );
        }
        for seg in split_across_shared(&self.shared_ram, addr.space, addr.offset, len as u64) {
            match seg {
                SharedSplit::Private { addr: pa, len, .. } => self.validate_write_private_phys(
                    Address::new(addr.space, pa),
                    len as usize,
                    req,
                    watch,
                )?,
                SharedSplit::Shared {
                    att, rel_off, len, ..
                } => att.region.validate_write_at(
                    FaultOrigin {
                        space: addr.space,
                        base: att.base,
                    },
                    rel_off,
                    len as usize,
                )?,
            }
        }
        Ok(())
    }

    pub(super) fn write_shared_or_mixed(
        &mut self,
        addr: Address,
        data: &[u8],
    ) -> Result<(), MemAccessFault> {
        let len = data.len() as u64;
        if let Some(att) = find_containing_shared(&self.shared_ram, addr.space, addr.offset, len) {
            let base = att.base;
            let span = att.region.write_bytes_at(
                FaultOrigin {
                    space: addr.space,
                    base,
                },
                addr.offset - base,
                data,
            )?;
            if let Some(span) = span {
                self.smc_events.push(AddrRange {
                    space: addr.space,
                    start: base + span.start,
                    end: base + span.end,
                });
            }
            return Ok(());
        }
        let req = (PagePerm::MAP | PagePerm::WRITE).bits();
        let watch = PagePerm::WRITE_WATCH.bits();
        self.validate_write_shared_or_mixed(addr, data.len(), req, watch)?;
        let shared_list = self.shared_ram.clone();
        for seg in split_across_shared(&shared_list, addr.space, addr.offset, len) {
            match seg {
                SharedSplit::Private {
                    addr: pa,
                    len,
                    buf_off,
                } => self.write_bytes_private_slow(
                    Address::new(addr.space, pa),
                    &data[buf_off..buf_off + len as usize],
                )?,
                SharedSplit::Shared {
                    att,
                    rel_off,
                    len,
                    buf_off,
                } => {
                    if let Some(span) = att.region.write_bytes_at(
                        FaultOrigin {
                            space: addr.space,
                            base: att.base,
                        },
                        rel_off,
                        &data[buf_off..buf_off + len as usize],
                    )? {
                        self.smc_events.push(AddrRange {
                            space: addr.space,
                            start: att.base + span.start,
                            end: att.base + span.end,
                        });
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn write_phys_raw_shared_or_mixed(
        &mut self,
        addr: Address,
        data: &[u8],
        mark_init: bool,
        require_map: bool,
    ) -> Result<(), MemAccessFault> {
        let len = data.len() as u64;
        if let Some(att) = find_containing_shared(&self.shared_ram, addr.space, addr.offset, len) {
            let base = att.base;
            let span = att.region.write_bytes_raw_at(
                FaultOrigin {
                    space: addr.space,
                    base,
                },
                addr.offset - base,
                data,
                mark_init,
                require_map,
            )?;
            if let Some(span) = span {
                self.smc_events.push(AddrRange {
                    space: addr.space,
                    start: base + span.start,
                    end: base + span.end,
                });
            }
            return Ok(());
        }
        let shared_list = self.shared_ram.clone();
        if require_map {
            for seg in split_across_shared(&shared_list, addr.space, addr.offset, len) {
                match seg {
                    SharedSplit::Private { addr: pa, len, .. } => {
                        self.validate_mapped_private(Address::new(addr.space, pa), len as usize)?;
                    }
                    SharedSplit::Shared {
                        att, rel_off, len, ..
                    } => {
                        att.region.validate_mapped_at(
                            FaultOrigin {
                                space: addr.space,
                                base: att.base,
                            },
                            rel_off,
                            len as usize,
                        )?;
                    }
                }
            }
        }
        for seg in split_across_shared(&shared_list, addr.space, addr.offset, len) {
            match seg {
                SharedSplit::Private {
                    addr: pa,
                    len,
                    buf_off,
                } => {
                    let slice = &data[buf_off..buf_off + len as usize];
                    if require_map {
                        self.write_phys_raw_private(Address::new(addr.space, pa), slice)?;
                    } else {
                        self.write_bytes_raw_private(
                            Address::new(addr.space, pa),
                            slice,
                            mark_init,
                        )?;
                    }
                }
                SharedSplit::Shared {
                    att,
                    rel_off,
                    len,
                    buf_off,
                } => {
                    if let Some(span) = att.region.write_bytes_raw_at(
                        FaultOrigin {
                            space: addr.space,
                            base: att.base,
                        },
                        rel_off,
                        &data[buf_off..buf_off + len as usize],
                        mark_init,
                        require_map,
                    )? {
                        self.smc_events.push(AddrRange {
                            space: addr.space,
                            start: att.base + span.start,
                            end: att.base + span.end,
                        });
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn mark_code_phys_shared(
        &mut self,
        space: AddressSpaceId,
        start_pa: u64,
        end_pa: u64,
        newly_marked_page: &mut bool,
    ) -> Result<(), MemAccessFault> {
        let len = end_pa - start_pa;
        let shared_list = self.shared_ram.clone();
        for seg in split_across_shared(&shared_list, space, start_pa, len) {
            match seg {
                SharedSplit::Private { addr: pa, len, .. } => {
                    self.mark_code_phys_private(space, pa, pa + len, newly_marked_page);
                }
                SharedSplit::Shared {
                    att, rel_off, len, ..
                } => {
                    att.region.mark_code_range_at(
                        FaultOrigin {
                            space,
                            base: att.base,
                        },
                        rel_off,
                        len,
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn route_map_op_shared(
        &mut self,
        addr: Address,
        len: u64,
        op: SharedMapOp,
    ) -> Result<(), MemAccessFault> {
        let shared_list = self.shared_ram.clone();
        for seg in split_across_shared(&shared_list, addr.space, addr.offset, len) {
            match seg {
                SharedSplit::Private { addr: pa, len, .. } => {
                    let a = Address::new(addr.space, pa);
                    match op {
                        SharedMapOp::Map(p) => self.map_range_private(a, len, p)?,
                        SharedMapOp::Unmap => self.unmap_range_private(a, len)?,
                        SharedMapOp::Protect(p) => self.protect_range_private(a, len, p)?,
                        SharedMapOp::SetInit(v) => self.set_init_range_private(a, len, v)?,
                        SharedMapOp::Watch(w) => {
                            self.set_watchpoint_private(a, len, w.read, w.write, w.enabled)?;
                        }
                    }
                }
                SharedSplit::Shared {
                    att, rel_off, len, ..
                } => {
                    let origin = FaultOrigin {
                        space: addr.space,
                        base: att.base,
                    };
                    let had_code = match op {
                        SharedMapOp::Map(p) => att.region.map_range_at(origin, rel_off, len, p)?,
                        SharedMapOp::Unmap => att.region.unmap_range_at(origin, rel_off, len)?,
                        SharedMapOp::Protect(p) => {
                            att.region.protect_range_at(origin, rel_off, len, p)?
                        }
                        SharedMapOp::SetInit(v) => {
                            att.region.set_init_range_at(origin, rel_off, len, v)?;
                            false
                        }
                        SharedMapOp::Watch(w) => {
                            att.region.set_watchpoint_at(origin, rel_off, len, w)?;
                            false
                        }
                    };
                    if had_code {
                        self.smc_events.push(AddrRange {
                            space: addr.space,
                            start: att.base + rel_off,
                            end: att.base + rel_off + len,
                        });
                    }
                }
            }
        }
        self.flush_tlb_all();
        Ok(())
    }

    pub(super) fn is_phys_page_exec_shared(
        &self,
        space: AddressSpaceId,
        phys_pfn: u64,
        require_exec: bool,
    ) -> bool {
        if phys_pfn > (u64::MAX >> PAGE_SHIFT) {
            return false;
        }
        let start = phys_pfn << PAGE_SHIFT;
        let len = PAGE_SIZE as u64;
        for seg in split_across_shared(&self.shared_ram, space, start, len) {
            match seg {
                SharedSplit::Private { .. } => {
                    let mut req = PagePerm::MAP.bits() | PagePerm::READ.bits();
                    if require_exec {
                        req |= PagePerm::EXEC.bits();
                    }
                    let ok = self
                        .spaces
                        .get(&space)
                        .and_then(|s| s.get_page_slot(phys_pfn))
                        .is_some_and(|(_, and, _)| (and & req) == req);
                    if !ok {
                        return false;
                    }
                }
                SharedSplit::Shared {
                    att, rel_off, len, ..
                } => {
                    if !att.region.is_range_exec(rel_off, len, require_exec) {
                        return false;
                    }
                }
            }
        }
        true
    }

    pub(super) fn has_any_mapped_shared(
        &self,
        space: AddressSpaceId,
        start: u64,
        end: u64,
    ) -> bool {
        for att in &self.shared_ram {
            if att.space != space || att.end <= start || att.base >= end {
                continue;
            }
            let lo = start.max(att.base);
            let hi = end.min(att.end);
            if att.region.has_any_mapped(lo - att.base, hi - lo) {
                return true;
            }
        }
        false
    }

    pub(super) fn capture_undo_shared_or_mixed(
        &self,
        space: AddressSpaceId,
        phys_off: u64,
        count: usize,
        out: &mut Vec<MemUndoChunk>,
    ) {
        for seg in split_across_shared(&self.shared_ram, space, phys_off, count as u64) {
            match seg {
                SharedSplit::Private { addr: pa, len, .. } => {
                    let pfn = pa >> PAGE_SHIFT;
                    let off = (pa & PAGE_MASK) as usize;
                    let n = len as usize;
                    if let Some((page, _, _)) =
                        self.spaces.get(&space).and_then(|s| s.get_page_slot(pfn))
                    {
                        out.push(MemUndoChunk {
                            space,
                            pfn,
                            offset: off as u16,
                            len: len as u16,
                            data: page.data[off..off + n].to_vec(),
                            perm: page.perm[off..off + n].to_vec(),
                        });
                    }
                }
                SharedSplit::Shared {
                    att, rel_off, len, ..
                } => {
                    let bytes = att.region.capture_undo_slice(rel_off, len as usize);
                    let pa = att.base + rel_off;
                    out.push(MemUndoChunk {
                        space,
                        pfn: pa >> PAGE_SHIFT,
                        offset: (pa & PAGE_MASK) as u16,
                        len: len as u16,
                        data: bytes.data,
                        perm: bytes.perm,
                    });
                }
            }
        }
    }

    pub(super) fn try_restore_shared_undo(&mut self, rec: &MemUndoChunk) -> bool {
        if self.shared_ram.is_empty() {
            return false;
        }
        let phys_off = (rec.pfn << PAGE_SHIFT) | u64::from(rec.offset);
        let len = u64::from(rec.len);
        let matched = self
            .shared_ram
            .iter()
            .find(|a| a.space == rec.space && phys_off >= a.base && phys_off + len <= a.end)
            .map(|a| (a.base, a.region.clone()));
        if let Some((base, region)) = matched {
            if let Some(span) = region.restore_undo_slice(phys_off - base, &rec.data, &rec.perm) {
                self.smc_events.push(AddrRange {
                    space: rec.space,
                    start: base + span.start,
                    end: base + span.end,
                });
            }
            return true;
        }
        false
    }

    pub(super) fn hash_shared_ram_digest(&self, hasher: &mut blake3::Hasher) {
        if self.shared_ram.is_empty() {
            return;
        }
        hasher.update(b"gndli-softmmu-shared-v1\0");
        hasher.update(&(self.shared_ram.len() as u64).to_le_bytes());
        for att in &self.shared_ram {
            hasher.update(&att.space.0.to_le_bytes());
            hasher.update(&att.base.to_le_bytes());
            hasher.update(&att.region.content_digest());
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum SharedMapOp {
    Map(PagePerm),
    Unmap,
    Protect(PagePerm),
    SetInit(bool),
    Watch(WatchpointOp),
}

pub(super) fn make_watch_op(read: bool, write: bool, enabled: bool) -> WatchpointOp {
    WatchpointOp {
        read,
        write,
        enabled,
    }
}
