// SPDX-License-Identifier: MIT OR Apache-2.0
//! Additional IOMMU models ([`SartFilter`], [`UatIommu`], [`S2Mpu`]) and unified [`SharedIommu`].

#![forbid(unsafe_code)]

use core::any::Any;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::bus::{BusError, Peripheral};
use crate::iommu::SharedSmmu;
use crate::iommu_ext::{
    DartIommu, DmaBuf, VtdIommu, corrupt_err, decode_exact, exec_dma, fail_inc, lock_or_recover,
    parse_table_mmio, read_table_mmio, resolve_paged, set_masked_base, snap_err,
};
use crate::iommu_riscv::RiscvIommu;
use crate::iommu_walk::{IommuMmioGate, read_le_u32, write_le_u64};
use crate::mmu::PhysMem;
use crate::trust::{AccessKind, AccessPerms, BusTxn, SecurityState};

/// Default MMIO aperture size for [`SartFilter`], [`UatIommu`], and [`S2Mpu`] (`4 KiB`).
pub const EXTRA_IOMMU_MMIO_SIZE: u64 = 0x1000;
/// [`SartRegion::flags`] bit 0: entry is valid.
pub const SART_FLAG_VALID: u8 = 1 << 0;
/// [`SartRegion::flags`] bit 1: permit DMA reads.
pub const SART_FLAG_READ: u8 = 1 << 1;
/// [`SartRegion::flags`] bit 2: permit DMA writes.
pub const SART_FLAG_WRITE: u8 = 1 << 2;
/// [`SartRegion::flags`] bit 7: sticky lock (blocks modification until reset).
pub const SART_FLAG_LOCKED: u8 = 1 << 7;

const MAX_SART_REGIONS: usize = 120;
const UAT_PAGE_SIZE: u64 = 16 * 1024;
const UAT_PAGE_MASK: u64 = 0x0000_ffff_ffff_c000;
const S2MPU_PAGE_SIZE: u64 = 4096;
const VTD_PAGE_SIZE: u64 = 4096;

macro_rules! impl_gate_and_snap {
    () => {
        /// Configure the MMIO write-privilege gate.
        pub fn set_mmio_gate(&mut self, gate: IommuMmioGate) {
            self.mmio_gate = gate;
        }
        /// Return the active MMIO write-privilege gate.
        #[must_use]
        pub const fn mmio_gate(&self) -> IommuMmioGate {
            self.mmio_gate
        }
        /// Return total faults recorded.
        #[must_use]
        pub const fn fault_count(&self) -> u64 {
            self.fault_count
        }
        /// Serialize complete state using canonical `postcard` encoding.
        pub fn snapshot_bytes(&self) -> Result<Vec<u8>, String> {
            postcard::to_allocvec(self).map_err(|err| err.to_string())
        }
    };
}

macro_rules! impl_periph_common {
    () => {
        fn name(&self) -> &str {
            &self.name
        }
        fn fidelity(&self) -> ExecutionFidelity {
            ExecutionFidelity::Behavioral
        }
        fn size(&self) -> u64 {
            EXTRA_IOMMU_MMIO_SIZE
        }
        fn snapshot(&self) -> Result<Vec<u8>, BusError> {
            self.snapshot_bytes()
                .map_err(|msg| snap_err(&self.name, msg))
        }
        fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
            self.restore_bytes(data)
                .map_err(|msg| corrupt_err(&self.name, msg))
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    };
}

macro_rules! with_iommu {
    ($self:expr, $dev:pat_param => $body:expr) => {
        match $self {
            Self::SmmuV3(s) => {
                let $dev = s.lock();
                $body
            }
            Self::Dart(d) => {
                let $dev = lock_or_recover(d);
                $body
            }
            Self::RiscvIommu(d) => {
                let $dev = lock_or_recover(d);
                $body
            }
            Self::Vtd(d) => {
                let $dev = lock_or_recover(d);
                $body
            }
            Self::Sart(d) => {
                let $dev = lock_or_recover(d);
                $body
            }
            Self::Uat(d) => {
                let $dev = lock_or_recover(d);
                $body
            }
            Self::S2Mpu(d) => {
                let $dev = lock_or_recover(d);
                $body
            }
        }
    };
}

/// Single flat physical-address allow region inside [`SartFilter`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SartRegion {
    /// Inclusive physical base address.
    pub paddr: u64,
    /// Region length in bytes.
    pub size: u64,
    /// Attribute flags (`bit 0 = valid`, `bit 1 = read`, `bit 2 = write`, `bit 7 = locked`).
    pub flags: u8,
}

/// Flat physical-address range-filter DMA controller (fail-closed, sticky-lockable regions).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SartFilter {
    name: String,
    regions: Vec<SartRegion>,
    #[serde(default)]
    mmio_gate: IommuMmioGate,
    fault_count: u64,
}

impl SartFilter {
    /// Construct a reset range filter with `num_regions` invalid slots (capped at 120).
    #[must_use]
    pub fn new(name: impl Into<String>, num_regions: usize) -> Self {
        Self {
            name: name.into(),
            regions: vec![SartRegion::default(); num_regions.min(MAX_SART_REGIONS)],
            mmio_gate: IommuMmioGate::default(),
            fault_count: 0,
        }
    }

    impl_gate_and_snap!();

    /// Program region slot `idx`, failing if out of bounds or sticky-locked.
    pub fn set_region(&mut self, idx: usize, region: SartRegion) -> Result<(), String> {
        let slot = self
            .regions
            .get_mut(idx)
            .ok_or_else(|| format!("SART region index {idx} out of range"))?;
        if (slot.flags & SART_FLAG_LOCKED) != 0 {
            return Err(format!("SART region {idx} is locked"));
        }
        *slot = region;
        Ok(())
    }

    /// Borrow all configured region slots.
    #[must_use]
    pub fn regions(&self) -> &[SartRegion] {
        &self.regions
    }

    /// Check whether `[addr, addr + len)` is completely permitted by at least one valid region.
    pub fn check_access(&mut self, addr: u64, len: u64, is_write: bool) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        let Some(end) = addr.checked_add(len) else {
            return Err(fail_inc(
                &mut self.fault_count,
                format!("SART overflow {addr:#x}+{len:#x}"),
            ));
        };
        let req = SART_FLAG_VALID
            | if is_write {
                SART_FLAG_WRITE
            } else {
                SART_FLAG_READ
            };
        if self.regions.iter().any(|r| {
            (r.flags & req) == req
                && r.paddr
                    .checked_add(r.size)
                    .is_some_and(|e| addr >= r.paddr && end <= e)
        }) {
            return Ok(());
        }
        Err(fail_inc(
            &mut self.fault_count,
            format!("SART denied {addr:#x}+{len:#x}"),
        ))
    }

    /// Perform a filter-checked DMA read into `buf`.
    pub fn dma_read(
        &mut self,
        addr: u64,
        mem: &mut dyn PhysMem,
        buf: &mut [u8],
    ) -> Result<(), String> {
        self.check_access(addr, buf.len() as u64, false)?;
        mem.read_phys(addr, buf)
    }

    /// Perform a filter-checked DMA write from `data`.
    pub fn dma_write(
        &mut self,
        addr: u64,
        mem: &mut dyn PhysMem,
        data: &[u8],
    ) -> Result<(), String> {
        self.check_access(addr, data.len() as u64, true)?;
        mem.write_phys(addr, data)
    }

    /// Restore complete filter state, rejecting trailing bytes or oversized slot tables.
    pub fn restore_bytes(&mut self, data: &[u8]) -> Result<(), String> {
        let decoded: Self = decode_exact(data, "SartFilter")?;
        if decoded.regions.len() > MAX_SART_REGIONS {
            return Err(format!(
                "SartFilter regions {} > {MAX_SART_REGIONS}",
                decoded.regions.len()
            ));
        }
        *self = decoded;
        Ok(())
    }
}

impl Peripheral for SartFilter {
    impl_periph_common!();

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        let val = match offset {
            0x0000 => self.regions.len() as u64,
            0x0004 => self.fault_count & 0xffff_ffff,
            0x0100..=0x0fff => {
                let rel = offset - 0x0100;
                self.regions
                    .get((rel / 0x20) as usize)
                    .map_or(0, |r| match rel % 0x20 {
                        0x00 => r.paddr & 0xffff_ffff,
                        0x04 => r.paddr >> 32,
                        0x08 => r.size & 0xffff_ffff,
                        0x0c => r.size >> 32,
                        0x10 => u64::from(r.flags),
                        _ => 0,
                    })
            }
            _ => 0,
        };
        write_le_u64(val, buf);
        Ok(())
    }

    fn write(&mut self, offset: u64, txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        self.mmio_gate
            .check_write(txn, txn.addr, false, &self.name)?;
        if let Some(rel) = offset.checked_sub(0x0100)
            && offset < 0x1000
            && let Some(slot) = self.regions.get_mut((rel / 0x20) as usize)
        {
            if (slot.flags & SART_FLAG_LOCKED) != 0 {
                return Err(BusError::TrustViolation {
                    addr: txn.addr,
                    reason: format!("{} region {} is locked", self.name, rel / 0x20),
                });
            }
            let val = read_le_u32(data);
            match rel % 0x20 {
                0x00 => slot.paddr = (slot.paddr & 0xffff_ffff_0000_0000) | u64::from(val),
                0x04 => slot.paddr = (slot.paddr & 0xffff_ffff) | (u64::from(val) << 32),
                0x08 => slot.size = (slot.size & 0xffff_ffff_0000_0000) | u64::from(val),
                0x0c => slot.size = (slot.size & 0xffff_ffff) | (u64::from(val) << 32),
                0x10 => slot.flags = (val & 0xff) as u8,
                _ => {}
            }
        }
        Ok(())
    }

    fn reset(&mut self) -> Result<(), BusError> {
        self.regions.fill(SartRegion::default());
        self.mmio_gate = IommuMmioGate::default();
        self.fault_count = 0;
        Ok(())
    }
}

/// 3-level 16 KiB-granule page-table IOMMU walker (`VA[46:36] / [35:25] / [24:14] / [13:0]`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UatIommu {
    name: String,
    ttbr0: BTreeMap<u32, u64>,
    #[serde(default)]
    mmio_gate: IommuMmioGate,
    fault_count: u64,
}

impl UatIommu {
    /// Construct a reset 3-level 16 KiB IOMMU with no configured contexts.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ttbr0: BTreeMap::new(),
            mmio_gate: IommuMmioGate::default(),
            fault_count: 0,
        }
    }

    impl_gate_and_snap!();

    /// Set the L1 page-table root (`TTBR0`) for `ctx_id` (`0` clears the context).
    pub fn set_context_ttbr(&mut self, ctx_id: u32, ttbr: u64) {
        set_masked_base(&mut self.ttbr0, ctx_id, ttbr, UAT_PAGE_MASK);
    }

    /// Translate `(ctx_id, iova, is_write)` through the 3-level 16 KiB guest-RAM table.
    pub fn translate(
        &mut self,
        ctx_id: u32,
        iova: u64,
        is_write: bool,
        mem: &mut dyn PhysMem,
    ) -> Result<u64, String> {
        let root = self.ttbr0.get(&ctx_id).copied().unwrap_or(0) & UAT_PAGE_MASK;
        walk_uat(ctx_id, root, iova, is_write, mem)
            .map_err(|msg| fail_inc(&mut self.fault_count, msg))
    }

    /// Perform an atomic two-pass DMA read into `buf`.
    pub fn dma_read(
        &mut self,
        ctx_id: u32,
        iova: u64,
        mem: &mut dyn PhysMem,
        buf: &mut [u8],
    ) -> Result<(), String> {
        let spans = resolve_paged(iova, buf.len(), UAT_PAGE_SIZE, "UAT", |a| {
            self.translate(ctx_id, a, false, mem)
        })?;
        exec_dma(&spans, mem, DmaBuf::Read(buf))
    }

    /// Perform an atomic two-pass DMA write from `data` (zero bytes written on fault).
    pub fn dma_write(
        &mut self,
        ctx_id: u32,
        iova: u64,
        mem: &mut dyn PhysMem,
        data: &[u8],
    ) -> Result<(), String> {
        let spans = resolve_paged(iova, data.len(), UAT_PAGE_SIZE, "UAT", |a| {
            self.translate(ctx_id, a, true, mem)
        })?;
        exec_dma(&spans, mem, DmaBuf::Write(data))
    }

    /// Restore complete walker state, rejecting trailing bytes.
    pub fn restore_bytes(&mut self, data: &[u8]) -> Result<(), String> {
        *self = decode_exact(data, "UatIommu")?;
        Ok(())
    }
}

fn walk_uat(
    ctx_id: u32,
    root: u64,
    iova: u64,
    is_write: bool,
    mem: &mut dyn PhysMem,
) -> Result<u64, String> {
    if (iova >> 47) != 0 {
        return Err(format!("UAT IOVA {iova:#x} exceeds 47-bit width"));
    }
    if root == 0 {
        return Err(format!("UAT unconfigured context {ctx_id}"));
    }
    let mut table_pa = root;
    for (lvl, shift) in [(1u8, 36u32), (2, 25), (3, 14)] {
        let entry_pa = table_pa
            .checked_add(((iova >> shift) & 0x7ff) * 8)
            .ok_or_else(|| "UAT table address overflow".to_string())?;
        let desc = mem.read_u64_le(entry_pa)?;
        if (desc & 0b11) != 0b11 {
            return Err(format!(
                "UAT invalid L{lvl} PTE ctx {ctx_id} iova {iova:#x}"
            ));
        }
        if lvl == 3 {
            if is_write && (desc & (1 << 7)) != 0 {
                return Err(format!("UAT RO write fault ctx {ctx_id} iova {iova:#x}"));
            }
            return Ok((desc & UAT_PAGE_MASK) | (iova & (UAT_PAGE_SIZE - 1)));
        }
        table_pa = desc & UAT_PAGE_MASK;
    }
    Err(format!(
        "UAT translation failed ctx {ctx_id} iova {iova:#x}"
    ))
}

impl Peripheral for UatIommu {
    impl_periph_common!();

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        read_table_mmio(0x0003_000e, self.fault_count, offset, buf, |id| {
            self.ttbr0.get(&id).copied().unwrap_or(0)
        });
        Ok(())
    }

    fn write(&mut self, offset: u64, txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        self.mmio_gate
            .check_write(txn, txn.addr, false, &self.name)?;
        if let Some((id, next)) =
            parse_table_mmio(offset, data, |id| self.ttbr0.get(&id).copied().unwrap_or(0))
        {
            self.set_context_ttbr(id, next);
        }
        Ok(())
    }

    fn reset(&mut self) -> Result<(), BusError> {
        self.ttbr0.clear();
        self.mmio_gate = IommuMmioGate::default();
        self.fault_count = 0;
        Ok(())
    }
}

/// Physical-address permission region belonging to a single virtual ID inside [`S2Mpu`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct S2MpuRegion {
    /// Inclusive physical start address.
    pub start: u64,
    /// Region length in bytes.
    pub size: u64,
    /// Permitted operations over `[start, start + size)`.
    pub perms: AccessPerms,
    /// When `true`, the region cannot be replaced or overlapped by later `set_region` calls.
    pub locked: bool,
}

/// Permission-only Stage-2 memory protection unit keyed by `vid: u16` (`stream_id & 0xffff`).
///
/// Evaluates per-VID [`S2MpuRegion`] entries and an optional 2-level guest-RAM L1/L2 table
/// (512 × 2 MiB L1, 512 × 4 KiB L2; `bit 0 = valid`, `bit 1 = table` on L1, `bit 2 = R`,
/// `bit 3 = W`). Fails closed when no rule grants permission.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct S2Mpu {
    name: String,
    regions: BTreeMap<u16, Vec<S2MpuRegion>>,
    #[serde(default)]
    mpt_l1_base: BTreeMap<u16, u64>,
    #[serde(default)]
    mmio_gate: IommuMmioGate,
    fault_count: u64,
}

impl S2Mpu {
    /// Construct a reset fail-closed `S2Mpu`.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            regions: BTreeMap::new(),
            mpt_l1_base: BTreeMap::new(),
            mmio_gate: IommuMmioGate::default(),
            fault_count: 0,
        }
    }

    impl_gate_and_snap!();

    /// Install or replace a region for `vid`, rejecting locked exact matches or locked overlaps.
    pub fn set_region(&mut self, vid: u16, region: S2MpuRegion) -> Result<(), String> {
        let end = region
            .start
            .checked_add(region.size)
            .ok_or_else(|| format!("S2MPU overflow {:#x}+{:#x}", region.start, region.size))?;
        let list = self.regions.entry(vid).or_default();
        if list.iter().any(|ex| {
            let ex_end = ex.start.saturating_add(ex.size);
            let overlaps =
                region.size > 0 && ex.size > 0 && region.start < ex_end && ex.start < end;
            ex.locked && (overlaps || (ex.start == region.start && ex.size == region.size))
        }) {
            return Err(format!("S2MPU region for vid {vid} is locked"));
        }
        if let Some(slot) = list
            .iter_mut()
            .find(|r| r.start == region.start && r.size == region.size)
        {
            *slot = region;
        } else {
            list.push(region);
        }
        Ok(())
    }

    /// Configure the optional 4 KiB-aligned guest-RAM L1 protection table root for `vid`.
    pub fn set_mpt_base(&mut self, vid: u16, l1_base: u64) {
        set_masked_base(&mut self.mpt_l1_base, vid, l1_base, 0x0000_ffff_ffff_f000);
    }

    /// Verify that `vid` is allowed to access `[paddr, paddr + len)` for read or write.
    pub fn check_access(
        &mut self,
        vid: u16,
        paddr: u64,
        len: u64,
        is_write: bool,
        mem: &mut dyn PhysMem,
    ) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        let Some(end) = paddr.checked_add(len) else {
            return Err(fail_inc(
                &mut self.fault_count,
                format!("S2MPU overflow {paddr:#x}+{len:#x}"),
            ));
        };
        let req = if is_write {
            AccessPerms::WRITE
        } else {
            AccessPerms::READ
        };
        if self.regions.get(&vid).is_some_and(|list| {
            list.iter().any(|r| {
                r.perms.contains(req)
                    && r.start
                        .checked_add(r.size)
                        .is_some_and(|e| paddr >= r.start && end <= e)
            })
        }) {
            return Ok(());
        }
        if let Some(&l1_base) = self.mpt_l1_base.get(&vid)
            && l1_base != 0
        {
            return walk_s2mpu_range(l1_base, paddr, end, is_write, mem)
                .map_err(|err| fail_inc(&mut self.fault_count, format!("S2MPU vid {vid}: {err}")));
        }
        Err(fail_inc(
            &mut self.fault_count,
            format!("S2MPU denied vid {vid} {paddr:#x}+{len:#x}"),
        ))
    }

    /// Perform a permission-checked DMA read into `buf`.
    pub fn dma_read(
        &mut self,
        vid: u16,
        paddr: u64,
        mem: &mut dyn PhysMem,
        buf: &mut [u8],
    ) -> Result<(), String> {
        self.check_access(vid, paddr, buf.len() as u64, false, mem)?;
        mem.read_phys(paddr, buf)
    }

    /// Perform a permission-checked DMA write from `data`.
    pub fn dma_write(
        &mut self,
        vid: u16,
        paddr: u64,
        mem: &mut dyn PhysMem,
        data: &[u8],
    ) -> Result<(), String> {
        self.check_access(vid, paddr, data.len() as u64, true, mem)?;
        mem.write_phys(paddr, data)
    }

    /// Restore complete S2MPU state, rejecting trailing bytes.
    pub fn restore_bytes(&mut self, data: &[u8]) -> Result<(), String> {
        *self = decode_exact(data, "S2Mpu")?;
        Ok(())
    }
}

fn walk_s2mpu_range(
    l1_base: u64,
    start: u64,
    end: u64,
    is_write: bool,
    mem: &mut dyn PhysMem,
) -> Result<(), String> {
    let req_bit: u64 = if is_write { 1 << 3 } else { 1 << 2 };
    let mut cur = start & !(S2MPU_PAGE_SIZE - 1);
    while cur < end {
        if (cur >> 30) != 0 {
            return Err(format!("S2MPU address {cur:#x} exceeds 1 GiB MPT window"));
        }
        let l1_pa = l1_base
            .checked_add(((cur >> 21) & 0x1ff) * 8)
            .ok_or_else(|| "L1 overflow".to_string())?;
        let l1 = mem.read_u64_le(l1_pa)?;
        if (l1 & 1) == 0 {
            return Err(format!("unmapped L1 at {cur:#x}"));
        }
        let next = if (l1 & (1 << 1)) == 0 {
            if (l1 & req_bit) == 0 {
                return Err(format!("L1 denied at {cur:#x}"));
            }
            (cur & !0x1f_ffff).checked_add(0x20_0000)
        } else {
            let l2_pa = (l1 & 0x0000_ffff_ffff_f000)
                .checked_add(((cur >> 12) & 0x1ff) * 8)
                .ok_or_else(|| "L2 overflow".to_string())?;
            let l2 = mem.read_u64_le(l2_pa)?;
            if (l2 & 1) == 0 || (l2 & req_bit) == 0 {
                return Err(format!("L2 denied at {cur:#x}"));
            }
            cur.checked_add(S2MPU_PAGE_SIZE)
        };
        match next {
            Some(n) => cur = n,
            None => break,
        }
    }
    Ok(())
}

impl Peripheral for S2Mpu {
    impl_periph_common!();

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        read_table_mmio(0x0002_000c, self.fault_count, offset, buf, |id| {
            self.mpt_l1_base.get(&(id as u16)).copied().unwrap_or(0)
        });
        Ok(())
    }

    fn write(&mut self, offset: u64, txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        self.mmio_gate
            .check_write(txn, txn.addr, false, &self.name)?;
        if let Some((id, next)) = parse_table_mmio(offset, data, |id| {
            self.mpt_l1_base.get(&(id as u16)).copied().unwrap_or(0)
        }) {
            self.set_mpt_base(id as u16, next);
        }
        Ok(())
    }

    fn reset(&mut self) -> Result<(), BusError> {
        self.regions.clear();
        self.mpt_l1_base.clear();
        self.mmio_gate = IommuMmioGate::default();
        self.fault_count = 0;
        Ok(())
    }
}

/// Error returned by [`SharedIommu::dma_read`] and [`SharedIommu::dma_write`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
#[error("IOMMU DMA fault (stream={stream_id}, iova={iova:#x}): {reason}")]
pub struct IommuDmaError {
    /// Originating stream, device, context, or virtual identifier.
    pub stream_id: u32,
    /// Faulting IOVA (or physical address for filter-only units).
    pub iova: u64,
    /// Human-readable fault reason.
    pub reason: String,
}

/// Unified shared handle wrapping any supported IOMMU or DMA range-filter model.
#[derive(Clone, Debug)]
pub enum SharedIommu {
    /// ARM SMMUv3 IOMMU.
    SmmuV3(SharedSmmu),
    /// DART-style stream-isolated IOMMU.
    Dart(Arc<Mutex<DartIommu>>),
    /// RISC-V IOMMU v1.0.
    RiscvIommu(Arc<Mutex<RiscvIommu>>),
    /// VT-d DMA remapping unit.
    Vtd(Arc<Mutex<VtdIommu>>),
    /// Flat physical-address DMA range filter.
    Sart(Arc<Mutex<SartFilter>>),
    /// 3-level 16 KiB page-table IOMMU.
    Uat(Arc<Mutex<UatIommu>>),
    /// Permission-only Stage-2 MPU.
    S2Mpu(Arc<Mutex<S2Mpu>>),
}

impl From<SharedSmmu> for SharedIommu {
    fn from(smmu: SharedSmmu) -> Self {
        Self::SmmuV3(smmu)
    }
}

macro_rules! impl_arc_ctor {
    ($(#[$m:meta])* $fn_name:ident, $ty:ty, $var:ident) => {
        $(#[$m])*
        #[must_use]
        pub fn $fn_name(dev: $ty) -> Self { Self::$var(Arc::new(Mutex::new(dev))) }
    };
}

macro_rules! dma_rw {
    ($buf:expr, |$b:ident| $on_r:expr, $on_w:expr) => {
        match $buf {
            DmaBuf::Read($b) => $on_r,
            DmaBuf::Write($b) => $on_w,
        }
    };
}

impl SharedIommu {
    /// Wrap an existing [`SharedSmmu`].
    #[must_use]
    pub const fn from_smmu(smmu: SharedSmmu) -> Self {
        Self::SmmuV3(smmu)
    }
    impl_arc_ctor!(
        /// Wrap a [`DartIommu`] in a shared handle.
        from_dart,
        DartIommu,
        Dart
    );
    impl_arc_ctor!(
        /// Wrap a [`RiscvIommu`] in a shared handle.
        from_riscv,
        RiscvIommu,
        RiscvIommu
    );
    impl_arc_ctor!(
        /// Wrap a [`VtdIommu`] in a shared handle.
        from_vtd,
        VtdIommu,
        Vtd
    );
    impl_arc_ctor!(
        /// Wrap a [`SartFilter`] in a shared handle.
        from_sart,
        SartFilter,
        Sart
    );
    impl_arc_ctor!(
        /// Wrap a [`UatIommu`] in a shared handle.
        from_uat,
        UatIommu,
        Uat
    );
    impl_arc_ctor!(
        /// Wrap an [`S2Mpu`] in a shared handle.
        from_s2mpu,
        S2Mpu,
        S2Mpu
    );

    /// Return the underlying instance name.
    #[must_use]
    pub fn name(&self) -> String {
        if let Self::SmmuV3(s) = self {
            return Peripheral::name(s).to_string();
        }
        with_iommu!(self, d => d.name().to_string())
    }

    /// Return the static architectural kind label for this IOMMU variant.
    #[must_use]
    pub const fn kind_name(&self) -> &'static str {
        match self {
            Self::SmmuV3(_) => "smmuv3",
            Self::Dart(_) => "dart",
            Self::RiscvIommu(_) => "riscv-iommu",
            Self::Vtd(_) => "vtd",
            Self::Sart(_) => "sart",
            Self::Uat(_) => "uat",
            Self::S2Mpu(_) => "s2mpu",
        }
    }

    /// Return a reference to the inner [`SharedSmmu`] when this handle is `SmmuV3`.
    #[must_use]
    pub const fn as_smmu(&self) -> Option<&SharedSmmu> {
        match self {
            Self::SmmuV3(s) => Some(s),
            _ => None,
        }
    }

    const fn tag(&self) -> u8 {
        match self {
            Self::SmmuV3(_) => 1,
            Self::Dart(_) => 2,
            Self::RiscvIommu(_) => 3,
            Self::Vtd(_) => 4,
            Self::Sart(_) => 5,
            Self::Uat(_) => 6,
            Self::S2Mpu(_) => 7,
        }
    }

    /// Perform an IOMMU-gated atomic DMA read into `buf`.
    pub fn dma_read(
        &self,
        stream_id: u32,
        iova: u64,
        security: SecurityState,
        mem: &mut dyn PhysMem,
        buf: &mut [u8],
    ) -> Result<(), IommuDmaError> {
        self.dma_xfer(stream_id, iova, security, mem, DmaBuf::Read(buf))
    }

    /// Perform an IOMMU-gated atomic DMA write from `data`.
    pub fn dma_write(
        &self,
        stream_id: u32,
        iova: u64,
        security: SecurityState,
        mem: &mut dyn PhysMem,
        data: &[u8],
    ) -> Result<(), IommuDmaError> {
        self.dma_xfer(stream_id, iova, security, mem, DmaBuf::Write(data))
    }

    fn dma_xfer(
        &self,
        stream_id: u32,
        iova: u64,
        security: SecurityState,
        mem: &mut dyn PhysMem,
        buf: DmaBuf<'_>,
    ) -> Result<(), IommuDmaError> {
        let mk = |reason: String| IommuDmaError {
            stream_id,
            iova,
            reason,
        };
        match self {
            Self::SmmuV3(s) => dma_rw!(
                buf,
                |b| s.dma_read(stream_id, iova, security, mem, b),
                s.dma_write(stream_id, iova, security, mem, b)
            )
            .map_err(|ev| IommuDmaError {
                stream_id: ev.stream_id,
                iova: ev.iova,
                reason: ev.detail,
            }),
            Self::Dart(d) => {
                let sid = u8::try_from(stream_id)
                    .map_err(|_e| mk(format!("DART sid {stream_id} > 255")))?;
                let mut g = lock_or_recover(d);
                dma_rw!(
                    buf,
                    |b| g.dma_read(sid, iova, mem, b),
                    g.dma_write(sid, iova, mem, b)
                )
                .map_err(mk)
            }
            Self::RiscvIommu(d) => {
                let mut g = lock_or_recover(d);
                dma_rw!(
                    buf,
                    |b| g.dma_read(stream_id, iova, mem, b),
                    g.dma_write(stream_id, iova, mem, b)
                )
                .map_err(|f| IommuDmaError {
                    stream_id: f.device_id,
                    iova: f.iova,
                    reason: f.detail,
                })
            }
            Self::Vtd(d) => {
                let bdf = u16::try_from(stream_id)
                    .map_err(|_e| mk(format!("VT-d BDF {stream_id} > 65535")))?;
                let mut g = lock_or_recover(d);
                let kind = if buf.is_write() {
                    AccessKind::DmaWrite
                } else {
                    AccessKind::DmaRead
                };
                let spans = resolve_paged(iova, buf.len(), VTD_PAGE_SIZE, "VT-d", |a| {
                    g.translate(bdf, a, kind, mem)
                })
                .map_err(mk)?;
                exec_dma(&spans, mem, buf).map_err(mk)
            }
            Self::Sart(d) => {
                let mut g = lock_or_recover(d);
                dma_rw!(buf, |b| g.dma_read(iova, mem, b), g.dma_write(iova, mem, b)).map_err(mk)
            }
            Self::Uat(d) => {
                let mut g = lock_or_recover(d);
                dma_rw!(
                    buf,
                    |b| g.dma_read(stream_id, iova, mem, b),
                    g.dma_write(stream_id, iova, mem, b)
                )
                .map_err(mk)
            }
            Self::S2Mpu(d) => {
                let vid = u16::try_from(stream_id)
                    .map_err(|_e| mk(format!("S2MPU stream_id {stream_id} > 65535")))?;
                let mut g = lock_or_recover(d);
                dma_rw!(
                    buf,
                    |b| g.dma_read(vid, iova, mem, b),
                    g.dma_write(vid, iova, mem, b)
                )
                .map_err(mk)
            }
        }
    }

    /// Reset the underlying IOMMU to its power-on state.
    pub fn reset(&self) -> Result<(), BusError> {
        with_iommu!(self, mut d => d.reset())
    }

    /// Serialize the underlying IOMMU prefixed with a 1-byte variant discriminant (`1..=7`).
    pub fn snapshot_bytes(&self) -> Result<Vec<u8>, String> {
        let payload = with_iommu!(self, d => d.snapshot().map_err(|e| e.to_string()))?;
        let mut out = Vec::with_capacity(1 + payload.len());
        out.push(self.tag());
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Restore the underlying IOMMU from bytes previously produced by [`Self::snapshot_bytes`].
    pub fn restore_bytes(&self, data: &[u8]) -> Result<(), String> {
        let Some((&tag, payload)) = data.split_first() else {
            return Err("empty SharedIommu snapshot".to_string());
        };
        if tag != self.tag() {
            return Err(format!(
                "SharedIommu tag mismatch: expected {}, got {tag}",
                self.tag()
            ));
        }
        with_iommu!(self, mut d => d.restore(payload).map_err(|e| e.to_string()))
    }
}

impl Peripheral for SharedIommu {
    fn name(&self) -> &str {
        self.kind_name()
    }
    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Behavioral
    }
    fn size(&self) -> u64 {
        with_iommu!(self, d => d.size())
    }
    fn read(&mut self, offset: u64, txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        with_iommu!(self, mut d => d.read(offset, txn, buf))
    }
    fn write(&mut self, offset: u64, txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        with_iommu!(self, mut d => d.write(offset, txn, data))
    }
    fn pending_irq(&self) -> Option<u32> {
        with_iommu!(self, d => d.pending_irq())
    }
    fn reset(&mut self) -> Result<(), BusError> {
        SharedIommu::reset(self)
    }
    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        self.snapshot_bytes()
            .map_err(|msg| snap_err(self.kind_name(), msg))
    }
    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        self.restore_bytes(data)
            .map_err(|msg| corrupt_err(self.kind_name(), msg))
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
