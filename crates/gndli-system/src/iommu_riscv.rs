// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room RISC-V IOMMU v1.0 model ([`RiscvIommu`], `G18`).
//!
//! Supports:
//! - 1-, 2-, and 3-level Device-Directory Table (`ddtp`) lookups with base 32-byte
//!   [`RiscvDeviceContext`] entries (`Off`, `Bare`, `1LVL`, `2LVL`, `3LVL`)
//! - First-stage (`iosatp`) `Sv39` / `Sv48` translation (canonical sign-extension)
//! - Second-stage / G-stage (`iohgatp`) `Sv39x4` / `Sv48x4` translation (16 KiB-aligned root,
//!   11-bit root index, zero-extended GPA, mandatory `U=1` leaf check)
//! - Nested two-stage translation (every S-stage PTE walk and `SADE` update translated through
//!   G-stage) with `R`/`W`/`X` permission enforcement and optional `SADE`/`GADE` `A`/`D` updates
//! - Atomic two-pass [`RiscvIommu::dma_read`] / [`RiscvIommu::dma_write`] (no partial writes on
//!   multi-page faults)
//! - Bounded deterministic `BTreeMap` IOTLB and DDTC with LRU eviction and `IOTINVAL` / `IODIR`
//!   invalidations, bounded fault queue, and canonical `postcard` [`crate::bus::Peripheral`] snapshot/restore

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::iommu_riscv_walk::{
    GSCID_MASK, GStageCfg, PPN_MASK, WalkFault, WalkStep, perms_allow, read_ddte, walk_gstage,
    walk_stage1,
};
pub use crate::iommu_riscv_walk::{RiscvDdtMode, RiscvDeviceContext, RiscvGStageMode, RiscvS1Mode};
use crate::iommu_walk::IommuMmioGate;
use crate::mmu::{PhysMem, TranslationPerms, TranslationResult};
use crate::trust::{AccessKind, SecurityState};

/// Default MMIO aperture size of [`RiscvIommu`] (`4 KiB`).
pub const RISCV_IOMMU_MMIO_SIZE: u64 = 0x1000;

/// Byte size of one base-format RISC-V IOMMU device-context (`DC`) entry.
pub const RISCV_DC_SIZE: usize = 32;

/// Default bounded capacity of the [`RiscvIommu`] IOTLB.
pub const DEFAULT_RISCV_IOTLB_CAP: usize = 1_024;

/// Default bounded capacity of the [`RiscvIommu`] device-directory table cache (`DDTC`).
pub const DEFAULT_RISCV_DDTC_CAP: usize = 256;

/// Default bounded capacity of the [`RiscvIommu`] fault queue.
pub const DEFAULT_RISCV_FAULT_CAP: usize = 256;

/// Hard upper bound enforced on [`RiscvIommu`] cache and fault-queue capacities.
pub const MAX_RISCV_IOMMU_CAP: usize = 65_536;

/// `DC.tc` bit 0: valid device context.
pub const DC_TC_V: u64 = 1 << 0;
/// `DC.tc` bit 5: process-directory table enabled (`PDTV`, rejected fail-closed in base model).
pub const DC_TC_PDTV: u64 = 1 << 5;
/// `DC.tc` bit 7: G-stage hardware `A`/`D` bit updates enabled (`GADE`).
pub const DC_TC_GADE: u64 = 1 << 7;
/// `DC.tc` bit 8: first-stage hardware `A`/`D` bit updates enabled (`SADE`).
pub const DC_TC_SADE: u64 = 1 << 8;
/// `DC.tc` bit 10: big-endian first-stage page tables (`SBE`, unsupported -> fail-closed).
pub const DC_TC_SBE: u64 = 1 << 10;
/// `DC.tc` bit 11: 32-bit first-stage translation (`SXL`, unsupported -> fail-closed).
pub const DC_TC_SXL: u64 = 1 << 11;

pub(crate) const DDTP_RESERVED_MASK: u64 = 0xffc0_0000_0000_03f0;

/// Version 1.0 (`0x10`) + `Sv39` + `Sv48` + `Sv39x4` + `Sv48x4` + `AMO_HWAD`.
pub(crate) const RISCV_IOMMU_CAPS: u64 =
    0x10 | (1 << 9) | (1 << 10) | (1 << 17) | (1 << 18) | (1 << 23);

pub(crate) const PAGE_4K: u64 = 0x1000;
pub(crate) const PAGE_2M: u64 = 0x20_0000;
pub(crate) const PAGE_1G: u64 = 0x4000_0000;
pub(crate) const PAGE_512G: u64 = 0x80_0000_0000;

const IOTLB_SHIFTS: [u32; 4] = [12, 21, 30, 39];

/// RISC-V IOMMU invalidation commands (`IOTINVAL` and `IODIR`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RiscvIommuCommand {
    /// `IOTINVAL.VMA`: invalidate cached first-stage IOTLB entries matching optional filters.
    IotinvalVma {
        /// Optional target IOVA (any cached page covering `iova` is evicted).
        iova: Option<u64>,
        /// Optional 20-bit `PSCID` filter.
        pscid: Option<u32>,
        /// Optional 14-bit `GSCID` filter.
        gscid: Option<u16>,
    },
    /// `IOTINVAL.GVMA`: invalidate cached G-stage / nested IOTLB entries matching optional filters.
    IotinvalGvma {
        /// Optional guest physical address (conservatively invalidates nested entries for `gscid`).
        gpa: Option<u64>,
        /// Optional 14-bit `GSCID` filter.
        gscid: Option<u16>,
    },
    /// `IODIR.INVAL_DDT`: invalidate cached device-context entries for `device_id` (or all).
    IodirInvalDdt {
        /// Optional `device_id` (`None` clears the entire DDTC).
        device_id: Option<u32>,
    },
}

/// Classification of a [`RiscvIommu`] translation or configuration fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RiscvIommuFaultKind {
    /// `ddtp.MODE == Off` denied all inbound transactions.
    AllInboundDenied,
    /// `device_id` exceeds the active `ddtp` width or a reserved `ddtp` bit is set.
    BadDeviceId,
    /// DDT entry or device context `V` bit is `0`.
    DdtEntryNotValid,
    /// DDT entry or device context carries reserved bits or unsupported mode.
    DdtEntryMisconfigured,
    /// First-stage (`Sv39`/`Sv48`) translation, canonical, reserved-PTE, or superpage fault.
    Stage1TranslationFault,
    /// First-stage permission check failed (`R`/`W`/`X` or `U=1` on supervisor DMA).
    Stage1PermissionFault,
    /// First-stage `A` or `D` bit was clear with `tc.SADE == 0`.
    Stage1AccessFault,
    /// Second-stage (`Sv39x4`/`Sv48x4`) translation, GPA-width, reserved-PTE, or alignment fault.
    Stage2TranslationFault,
    /// Second-stage permission check failed (`R`/`W`/`X` or `U=0` on G-stage leaf).
    Stage2PermissionFault,
    /// Second-stage `A` or `D` bit was clear with `tc.GADE == 0`.
    Stage2AccessFault,
    /// `iova + len` overflowed `u64`.
    AddressOverflow,
    /// Backing physical memory read/write failed.
    ExternalAbort,
}

/// One fault record queued inside [`RiscvIommu`]'s bounded fault queue.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RiscvIommuFault {
    /// Monotonic sequence number starting at `1`.
    pub seq: u64,
    /// Originating device identifier.
    pub device_id: u32,
    /// Faulting IOVA.
    pub iova: u64,
    /// Fault classification.
    pub kind: RiscvIommuFaultKind,
    /// `true` for write transactions.
    pub is_write: bool,
    /// `true` for instruction-fetch transactions.
    pub is_exec: bool,
    /// Human-readable diagnostic description.
    pub detail: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub(crate) struct IotlbKey {
    pub(crate) device_id: u32,
    pub(crate) vpn: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct IotlbEntry {
    pub(crate) iova_base: u64,
    pub(crate) pa_base: u64,
    pub(crate) page_size: u64,
    pub(crate) perms: TranslationPerms,
    pub(crate) gscid: u16,
    pub(crate) pscid: u32,
    pub(crate) has_sstage: bool,
    pub(crate) has_gstage: bool,
    pub(crate) dirty: bool,
    pub(crate) last_used_seq: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DdtcEntry {
    pub(crate) dc: RiscvDeviceContext,
    pub(crate) last_used_seq: u64,
}

struct DmaChunk {
    paddr: u64,
    len: usize,
}

/// Clean-room RISC-V IOMMU v1.0 unit with 1/2/3-level DDT, `Sv39`/`Sv48` + `Sv39x4`/`Sv48x4`,
/// bounded IOTLB/DDTC, atomic two-pass DMA, and `postcard` snapshot/restore.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RiscvIommu {
    pub(crate) name: String,
    pub(crate) ddtp: u64,
    pub(crate) fctl: u32,
    pub(crate) ipsr: u32,
    pub(crate) icvec: u64,
    #[serde(default)]
    pub(crate) mmio_gate: IommuMmioGate,
    pub(crate) iotlb_cap: usize,
    pub(crate) ddtc_cap: usize,
    pub(crate) fault_cap: usize,
    pub(crate) iotlb: BTreeMap<IotlbKey, IotlbEntry>,
    pub(crate) ddtc: BTreeMap<u32, DdtcEntry>,
    pub(crate) faults: VecDeque<RiscvIommuFault>,
    pub(crate) access_seq: u64,
    pub(crate) fault_seq: u64,
    pub(crate) fault_count: u64,
    pub(crate) iotlb_hits: u64,
    pub(crate) iotlb_misses: u64,
    pub(crate) ddtc_hits: u64,
    pub(crate) ddtc_misses: u64,
    pub(crate) invalidation_count: u64,
}

impl RiscvIommu {
    /// Construct a reset RISC-V IOMMU in fail-closed [`RiscvDdtMode::Off`] mode.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ddtp: 0,
            fctl: 0,
            ipsr: 0,
            icvec: 0,
            mmio_gate: IommuMmioGate::default(),
            iotlb_cap: DEFAULT_RISCV_IOTLB_CAP,
            ddtc_cap: DEFAULT_RISCV_DDTC_CAP,
            fault_cap: DEFAULT_RISCV_FAULT_CAP,
            iotlb: BTreeMap::new(),
            ddtc: BTreeMap::new(),
            faults: VecDeque::new(),
            access_seq: 0,
            fault_seq: 0,
            fault_count: 0,
            iotlb_hits: 0,
            iotlb_misses: 0,
            ddtc_hits: 0,
            ddtc_misses: 0,
            invalidation_count: 0,
        }
    }

    /// Override bounded capacities (each clamped to `1..=MAX_RISCV_IOMMU_CAP`).
    #[must_use]
    pub fn with_capacities(mut self, iotlb_cap: usize, ddtc_cap: usize, fault_cap: usize) -> Self {
        self.iotlb_cap = iotlb_cap.clamp(1, MAX_RISCV_IOMMU_CAP);
        self.ddtc_cap = ddtc_cap.clamp(1, MAX_RISCV_IOMMU_CAP);
        self.fault_cap = fault_cap.clamp(1, MAX_RISCV_IOMMU_CAP);
        self.evict_excess_iotlb();
        self.evict_excess_ddtc();
        while self.faults.len() > self.fault_cap {
            let _dropped = self.faults.pop_front();
        }
        self
    }

    /// Encode a `ddtp` register value from `mode` and 4 KiB-aligned root `root_ppn`.
    #[must_use]
    pub const fn encode_ddtp(mode: RiscvDdtMode, root_ppn: u64) -> u64 {
        (mode as u64) | ((root_ppn & PPN_MASK) << 10)
    }

    /// Encode a valid non-leaf DDT directory entry pointing to `next_ppn`.
    #[must_use]
    pub const fn encode_ddte(next_ppn: u64) -> u64 {
        1 | ((next_ppn & PPN_MASK) << 10)
    }

    /// Encode a first-stage `iosatp` (`DC.fsc`) value.
    #[must_use]
    pub const fn encode_iosatp(mode: RiscvS1Mode, root_ppn: u64) -> u64 {
        ((mode as u64) << 60) | (root_ppn & PPN_MASK)
    }

    /// Encode a second-stage `iohgatp` (`DC.iohgatp`) value (`root_ppn` must be 4-page-aligned
    /// for `Sv39x4`/`Sv48x4`).
    #[must_use]
    pub const fn encode_iohgatp(mode: RiscvGStageMode, gscid: u16, root_ppn: u64) -> u64 {
        ((mode as u64) << 60) | (((gscid as u64) & GSCID_MASK) << 44) | (root_ppn & PPN_MASK)
    }

    /// Write `ddtp` directly (rejecting reserved modes or reserved bits by ignoring the write).
    pub fn set_ddtp(&mut self, ddtp: u64) {
        if RiscvDdtMode::from_ddtp(ddtp).is_some() && (ddtp & DDTP_RESERVED_MASK) == 0 {
            self.ddtp = ddtp;
        }
    }

    /// Return the current `ddtp` register value.
    #[must_use]
    pub const fn ddtp(&self) -> u64 {
        self.ddtp
    }

    /// Configure the MMIO write-privilege gate.
    pub fn set_mmio_gate(&mut self, gate: IommuMmioGate) {
        self.mmio_gate = gate;
    }

    /// Return the active MMIO write-privilege gate.
    #[must_use]
    pub const fn mmio_gate(&self) -> IommuMmioGate {
        self.mmio_gate
    }

    /// Return the active [`RiscvDdtMode`].
    #[must_use]
    pub const fn ddt_mode(&self) -> Option<RiscvDdtMode> {
        RiscvDdtMode::from_ddtp(self.ddtp)
    }

    /// Return the architectural `capabilities` register value.
    #[must_use]
    pub const fn capabilities(&self) -> u64 {
        RISCV_IOMMU_CAPS
    }

    /// Return the number of entries currently cached in the IOTLB.
    #[must_use]
    pub fn iotlb_len(&self) -> usize {
        self.iotlb.len()
    }

    /// Return the configured IOTLB capacity.
    #[must_use]
    pub const fn iotlb_capacity(&self) -> usize {
        self.iotlb_cap
    }

    /// Return the number of entries currently cached in the DDTC.
    #[must_use]
    pub fn ddtc_len(&self) -> usize {
        self.ddtc.len()
    }

    /// Return total IOTLB hits.
    #[must_use]
    pub const fn iotlb_hits(&self) -> u64 {
        self.iotlb_hits
    }

    /// Return total IOTLB misses.
    #[must_use]
    pub const fn iotlb_misses(&self) -> u64 {
        self.iotlb_misses
    }

    /// Return total DDTC hits.
    #[must_use]
    pub const fn ddtc_hits(&self) -> u64 {
        self.ddtc_hits
    }

    /// Return total DDTC misses.
    #[must_use]
    pub const fn ddtc_misses(&self) -> u64 {
        self.ddtc_misses
    }

    /// Return total invalidation commands executed.
    #[must_use]
    pub const fn invalidation_count(&self) -> u64 {
        self.invalidation_count
    }

    /// Return total translation/configuration faults observed (including dropped overflow).
    #[must_use]
    pub const fn fault_count(&self) -> u64 {
        self.fault_count
    }

    /// Borrow all currently queued fault records (oldest first).
    #[must_use]
    pub const fn faults(&self) -> &VecDeque<RiscvIommuFault> {
        &self.faults
    }

    /// Drain and return all queued fault records, clearing `ipsr` fault-pending bit 1.
    pub fn take_faults(&mut self) -> Vec<RiscvIommuFault> {
        self.ipsr &= !(1 << 1);
        self.faults.drain(..).collect()
    }

    /// Execute an `IOTINVAL` or `IODIR` maintenance command, returning the count of evicted entries.
    pub fn execute_command(&mut self, cmd: RiscvIommuCommand) -> usize {
        self.invalidation_count = self.invalidation_count.saturating_add(1);
        match cmd {
            RiscvIommuCommand::IotinvalVma { iova, pscid, gscid } => {
                let before = self.iotlb.len();
                self.iotlb.retain(|_, entry| {
                    if !entry.has_sstage {
                        return true;
                    }
                    let g_match = gscid.is_none_or(|g| entry.gscid == g);
                    let p_match = pscid.is_none_or(|p| entry.pscid == p);
                    let va_match = iova.is_none_or(|v| {
                        v >= entry.iova_base && v - entry.iova_base < entry.page_size
                    });
                    !(g_match && p_match && va_match)
                });
                before.saturating_sub(self.iotlb.len())
            }
            RiscvIommuCommand::IotinvalGvma { gpa, gscid } => {
                let before = self.iotlb.len();
                self.iotlb.retain(|_, entry| {
                    if !entry.has_gstage {
                        return true;
                    }
                    let g_match = gscid.is_none_or(|g| entry.gscid == g);
                    if !g_match {
                        return true;
                    }
                    // For nested entries the IOTLB stores combined IOVA -> SPA, so any targeted
                    // GPA invalidation conservatively evicts all nested entries in `gscid`.
                    if entry.has_sstage {
                        return false;
                    }
                    let gpa_match = gpa.is_none_or(|a| {
                        a >= entry.iova_base && a - entry.iova_base < entry.page_size
                    });
                    !gpa_match
                });
                before.saturating_sub(self.iotlb.len())
            }
            RiscvIommuCommand::IodirInvalDdt { device_id } => match device_id {
                Some(id) => usize::from(self.ddtc.remove(&id).is_some()),
                None => {
                    let count = self.ddtc.len();
                    self.ddtc.clear();
                    count
                }
            },
        }
    }

    /// Translate `(device_id, iova, kind)` against physical memory `mem`.
    ///
    /// First-stage (`iosatp`) enforces supervisor DMA rules (`U == 0` required, canonical VA);
    /// G-stage (`iohgatp`) enforces mandatory `U == 1` leaf permissions and zero-extended GPA.
    pub fn translate(
        &mut self,
        device_id: u32,
        iova: u64,
        kind: AccessKind,
        mem: &mut dyn PhysMem,
    ) -> Result<TranslationResult, RiscvIommuFault> {
        let Some(mode) = RiscvDdtMode::from_ddtp(self.ddtp) else {
            return Err(self.record_fault(
                device_id,
                iova,
                kind,
                RiscvIommuFaultKind::DdtEntryMisconfigured,
                "ddtp carries reserved mode".to_string(),
            ));
        };
        if (self.ddtp & DDTP_RESERVED_MASK) != 0 {
            return Err(self.record_fault(
                device_id,
                iova,
                kind,
                RiscvIommuFaultKind::DdtEntryMisconfigured,
                "ddtp carries reserved bits".to_string(),
            ));
        }
        match mode {
            RiscvDdtMode::Off => {
                return Err(self.record_fault(
                    device_id,
                    iova,
                    kind,
                    RiscvIommuFaultKind::AllInboundDenied,
                    "RISC-V IOMMU ddtp is Off".to_string(),
                ));
            }
            RiscvDdtMode::Bare => {
                return Ok(TranslationResult {
                    paddr: iova,
                    perms: TranslationPerms::READ
                        | TranslationPerms::WRITE
                        | TranslationPerms::EXEC,
                    security: SecurityState::NonSecure,
                    page_size: PAGE_4K,
                    global: true,
                });
            }
            RiscvDdtMode::Lvl1 | RiscvDdtMode::Lvl2 | RiscvDdtMode::Lvl3 => {
                if device_id > mode.max_device_id() {
                    return Err(self.record_fault(
                        device_id,
                        iova,
                        kind,
                        RiscvIommuFaultKind::BadDeviceId,
                        format!(
                            "device_id {device_id:#x} exceeds {mode:?} limit {:#x}",
                            mode.max_device_id()
                        ),
                    ));
                }
            }
        }

        if let Some(hit) = self.lookup_iotlb(device_id, iova, kind) {
            self.iotlb_hits = self.iotlb_hits.saturating_add(1);
            let paddr = hit.pa_base | (iova & (hit.page_size - 1));
            return Ok(TranslationResult {
                paddr,
                perms: hit.perms,
                security: SecurityState::NonSecure,
                page_size: hit.page_size,
                global: false,
            });
        }
        self.iotlb_misses = self.iotlb_misses.saturating_add(1);

        let dc = self
            .load_device_context(mode, device_id, mem)
            .map_err(|f| self.record_fault(device_id, iova, kind, f.kind, f.detail))?;
        let s_mode = RiscvS1Mode::from_iosatp(dc.fsc).ok_or_else(|| {
            self.record_fault(
                device_id,
                iova,
                kind,
                RiscvIommuFaultKind::DdtEntryMisconfigured,
                "unsupported iosatp.MODE in device context".to_string(),
            )
        })?;
        let g_mode = RiscvGStageMode::from_iohgatp(dc.iohgatp).ok_or_else(|| {
            self.record_fault(
                device_id,
                iova,
                kind,
                RiscvIommuFaultKind::DdtEntryMisconfigured,
                "unsupported iohgatp.MODE in device context".to_string(),
            )
        })?;
        let has_sstage = !matches!(s_mode, RiscvS1Mode::Bare);
        let has_gstage = !matches!(g_mode, RiscvGStageMode::Bare);

        let (step, cacheable) = match (has_sstage, has_gstage) {
            (false, false) => (
                WalkStep {
                    paddr: iova,
                    page_size: PAGE_4K,
                    perms: TranslationPerms::READ
                        | TranslationPerms::WRITE
                        | TranslationPerms::EXEC,
                    dirty: true,
                },
                false,
            ),
            (true, false) => {
                let s1 = walk_stage1(s_mode, dc.fsc, None, dc.sade(), iova, kind, mem)
                    .map_err(|f| self.record_fault(device_id, iova, kind, f.kind, f.detail))?;
                (s1, true)
            }
            (false, true) => {
                let g = walk_gstage(g_mode, dc.iohgatp, dc.gade(), iova, kind, mem)
                    .map_err(|f| self.record_fault(device_id, iova, kind, f.kind, f.detail))?;
                (g, true)
            }
            (true, true) => {
                let g_cfg = GStageCfg {
                    mode: g_mode,
                    iohgatp: dc.iohgatp,
                    gade: dc.gade(),
                };
                let s1 = walk_stage1(s_mode, dc.fsc, Some(g_cfg), dc.sade(), iova, kind, mem)
                    .map_err(|f| self.record_fault(device_id, iova, kind, f.kind, f.detail))?;
                let g = walk_gstage(g_mode, dc.iohgatp, dc.gade(), s1.paddr, kind, mem)
                    .map_err(|f| self.record_fault(device_id, iova, kind, f.kind, f.detail))?;
                (
                    WalkStep {
                        paddr: g.paddr,
                        page_size: s1.page_size.min(g.page_size),
                        perms: s1.perms & g.perms,
                        dirty: s1.dirty && g.dirty,
                    },
                    true,
                )
            }
        };

        if cacheable {
            let iova_base = iova & !(step.page_size - 1);
            let pa_base = step.paddr & !(step.page_size - 1);
            self.insert_iotlb(
                IotlbKey {
                    device_id,
                    vpn: iova_base >> 12,
                },
                IotlbEntry {
                    iova_base,
                    pa_base,
                    page_size: step.page_size,
                    perms: step.perms,
                    gscid: if has_gstage { dc.gscid() } else { 0 },
                    pscid: dc.pscid(),
                    has_sstage,
                    has_gstage,
                    dirty: step.dirty,
                    last_used_seq: 0,
                },
            );
        }

        Ok(TranslationResult {
            paddr: step.paddr,
            perms: step.perms,
            security: SecurityState::NonSecure,
            page_size: step.page_size,
            global: !cacheable,
        })
    }

    /// Perform an atomic two-pass DMA read into `buf` (leaves `buf` untouched on any page fault).
    pub fn dma_read(
        &mut self,
        device_id: u32,
        iova: u64,
        mem: &mut dyn PhysMem,
        buf: &mut [u8],
    ) -> Result<(), RiscvIommuFault> {
        let chunks =
            self.resolve_dma_chunks(device_id, iova, buf.len(), AccessKind::DmaRead, mem)?;
        let mut off = 0usize;
        for chunk in chunks {
            mem.read_phys(chunk.paddr, &mut buf[off..off + chunk.len])
                .map_err(|detail| {
                    self.record_fault(
                        device_id,
                        iova.wrapping_add(off as u64),
                        AccessKind::DmaRead,
                        RiscvIommuFaultKind::ExternalAbort,
                        detail,
                    )
                })?;
            off += chunk.len;
        }
        Ok(())
    }

    /// Perform an atomic two-pass DMA write from `data` (no partial writes on multi-page faults).
    pub fn dma_write(
        &mut self,
        device_id: u32,
        iova: u64,
        mem: &mut dyn PhysMem,
        data: &[u8],
    ) -> Result<(), RiscvIommuFault> {
        let chunks =
            self.resolve_dma_chunks(device_id, iova, data.len(), AccessKind::DmaWrite, mem)?;
        let mut off = 0usize;
        for chunk in chunks {
            mem.write_phys(chunk.paddr, &data[off..off + chunk.len])
                .map_err(|detail| {
                    self.record_fault(
                        device_id,
                        iova.wrapping_add(off as u64),
                        AccessKind::DmaWrite,
                        RiscvIommuFaultKind::ExternalAbort,
                        detail,
                    )
                })?;
            off += chunk.len;
        }
        Ok(())
    }

    fn resolve_dma_chunks(
        &mut self,
        device_id: u32,
        iova: u64,
        total_len: usize,
        kind: AccessKind,
        mem: &mut dyn PhysMem,
    ) -> Result<Vec<DmaChunk>, RiscvIommuFault> {
        let len_u64 = total_len as u64;
        if iova.checked_add(len_u64).is_none() {
            return Err(self.record_fault(
                device_id,
                iova,
                kind,
                RiscvIommuFaultKind::AddressOverflow,
                format!("DMA address overflow {iova:#x}+{len_u64:#x}"),
            ));
        }
        let mut chunks = Vec::new();
        let mut done = 0usize;
        while done < total_len {
            let cur = iova.wrapping_add(done as u64);
            let tr = self.translate(device_id, cur, kind, mem)?;
            let span = tr.page_size.max(PAGE_4K);
            let page_rem = (span - (cur & (span - 1))) as usize;
            let take = (total_len - done).min(page_rem);
            chunks.push(DmaChunk {
                paddr: tr.paddr,
                len: take,
            });
            done += take;
        }
        Ok(chunks)
    }

    fn next_seq(&mut self) -> u64 {
        self.access_seq = self.access_seq.saturating_add(1);
        self.access_seq
    }

    fn lookup_iotlb(&mut self, device_id: u32, iova: u64, kind: AccessKind) -> Option<IotlbEntry> {
        for shift in IOTLB_SHIFTS {
            let page_size = 1u64 << shift;
            let key = IotlbKey {
                device_id,
                vpn: (iova & !(page_size - 1)) >> 12,
            };
            if let Some(&entry) = self.iotlb.get(&key)
                && entry.page_size == page_size
                && (!kind.is_write() || entry.dirty)
                && perms_allow(entry.perms, kind)
            {
                let seq = self.next_seq();
                if let Some(slot) = self.iotlb.get_mut(&key) {
                    slot.last_used_seq = seq;
                }
                return Some(entry);
            }
        }
        None
    }

    fn insert_iotlb(&mut self, key: IotlbKey, mut entry: IotlbEntry) {
        let seq = self.next_seq();
        entry.last_used_seq = seq;
        if !self.iotlb.contains_key(&key) {
            while self.iotlb.len() >= self.iotlb_cap {
                if !self.evict_one_iotlb() {
                    break;
                }
            }
        }
        let _prev = self.iotlb.insert(key, entry);
    }

    fn evict_excess_iotlb(&mut self) {
        while self.iotlb.len() > self.iotlb_cap {
            if !self.evict_one_iotlb() {
                break;
            }
        }
    }

    fn evict_one_iotlb(&mut self) -> bool {
        let victim = self
            .iotlb
            .iter()
            .min_by_key(|(_, e)| e.last_used_seq)
            .map(|(&k, _)| k);
        match victim {
            Some(k) => self.iotlb.remove(&k).is_some(),
            None => false,
        }
    }

    fn load_device_context(
        &mut self,
        mode: RiscvDdtMode,
        device_id: u32,
        mem: &mut dyn PhysMem,
    ) -> Result<RiscvDeviceContext, WalkFault> {
        if let Some(dc) = self.ddtc.get(&device_id).map(|e| e.dc) {
            let seq = self.next_seq();
            if let Some(slot) = self.ddtc.get_mut(&device_id) {
                slot.last_used_seq = seq;
            }
            self.ddtc_hits = self.ddtc_hits.saturating_add(1);
            return Ok(dc);
        }
        self.ddtc_misses = self.ddtc_misses.saturating_add(1);

        let mut table_pa = ((self.ddtp >> 10) & PPN_MASK) << 12;
        if matches!(mode, RiscvDdtMode::Lvl3) {
            let ddi2 = u64::from((device_id >> 16) & 0xff);
            table_pa = read_ddte(table_pa + ddi2 * 8, mem)?;
        }
        if matches!(mode, RiscvDdtMode::Lvl2 | RiscvDdtMode::Lvl3) {
            let ddi1 = u64::from((device_id >> 7) & 0x1ff);
            table_pa = read_ddte(table_pa + ddi1 * 8, mem)?;
        }
        let ddi0 = u64::from(device_id & 0x7f);
        let dc_pa = table_pa + ddi0 * (RISCV_DC_SIZE as u64);
        let mut raw = [0u8; RISCV_DC_SIZE];
        mem.read_phys(dc_pa, &mut raw).map_err(|detail| WalkFault {
            kind: RiscvIommuFaultKind::ExternalAbort,
            detail,
        })?;
        let dc = RiscvDeviceContext::from_bytes(&raw);
        if !dc.is_valid() {
            return Err(WalkFault {
                kind: RiscvIommuFaultKind::DdtEntryNotValid,
                detail: format!("device context invalid (V=0) for device_id {device_id:#x}"),
            });
        }
        if let Err(msg) = dc.validate() {
            return Err(WalkFault {
                kind: RiscvIommuFaultKind::DdtEntryMisconfigured,
                detail: format!("device_id {device_id:#x}: {msg}"),
            });
        }
        let seq = self.next_seq();
        if !self.ddtc.contains_key(&device_id) {
            while self.ddtc.len() >= self.ddtc_cap {
                if !self.evict_one_ddtc() {
                    break;
                }
            }
        }
        let _prev = self.ddtc.insert(
            device_id,
            DdtcEntry {
                dc,
                last_used_seq: seq,
            },
        );
        Ok(dc)
    }

    fn evict_excess_ddtc(&mut self) {
        while self.ddtc.len() > self.ddtc_cap {
            if !self.evict_one_ddtc() {
                break;
            }
        }
    }

    fn evict_one_ddtc(&mut self) -> bool {
        let victim = self
            .ddtc
            .iter()
            .min_by_key(|(_, e)| e.last_used_seq)
            .map(|(&k, _)| k);
        match victim {
            Some(k) => self.ddtc.remove(&k).is_some(),
            None => false,
        }
    }

    fn record_fault(
        &mut self,
        device_id: u32,
        iova: u64,
        kind: AccessKind,
        fault_kind: RiscvIommuFaultKind,
        detail: String,
    ) -> RiscvIommuFault {
        self.fault_seq = self.fault_seq.saturating_add(1);
        self.fault_count = self.fault_count.saturating_add(1);
        self.ipsr |= 1 << 1;
        let fault = RiscvIommuFault {
            seq: self.fault_seq,
            device_id,
            iova,
            kind: fault_kind,
            is_write: kind.is_write(),
            is_exec: matches!(kind, AccessKind::Exec),
            detail,
        };
        if self.faults.len() >= self.fault_cap {
            let _dropped = self.faults.pop_front();
        }
        self.faults.push_back(fault.clone());
        fault
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bus::Peripheral;

    #[test]
    fn restore_rejects_crafted_ddtc_and_iotlb_entries() {
        let mut base = RiscvIommu::new("craft");
        base.set_ddtp(RiscvIommu::encode_ddtp(RiscvDdtMode::Lvl1, 1));
        let mut out = RiscvIommu::new("dst");

        // Invalid DDTC (V=0, unsupported iosatp.MODE = 15, out-of-range device_id > 24 bits).
        for (dev, dc) in [
            (0u32, RiscvDeviceContext::default()),
            (
                0,
                RiscvDeviceContext {
                    tc: DC_TC_V,
                    iohgatp: 0,
                    ta: 0,
                    fsc: 15u64 << 60,
                },
            ),
            (0x0100_0000, RiscvDeviceContext::new_bare()),
        ] {
            let mut m = base.clone();
            let _p = m.ddtc.insert(
                dev,
                DdtcEntry {
                    dc,
                    last_used_seq: 1,
                },
            );
            assert!(out.restore(&m.snapshot().expect("s")).is_err());
        }
        // Invalid IOTLB: misaligned iova/pa, mismatched vpn, neither stage, gscid != 0 on Bare G.
        let ok_e = IotlbEntry {
            iova_base: PAGE_2M,
            pa_base: PAGE_2M,
            page_size: PAGE_2M,
            perms: TranslationPerms::READ,
            gscid: 0,
            pscid: 1,
            has_sstage: true,
            has_gstage: false,
            dirty: false,
            last_used_seq: 1,
        };
        let ok_k = IotlbKey {
            device_id: 1,
            vpn: PAGE_2M >> 12,
        };
        let bad_tlbs = [
            (
                ok_k,
                IotlbEntry {
                    iova_base: PAGE_2M + PAGE_4K,
                    ..ok_e
                },
            ),
            (
                ok_k,
                IotlbEntry {
                    pa_base: PAGE_2M + PAGE_4K,
                    ..ok_e
                },
            ),
            (
                IotlbKey {
                    device_id: 1,
                    vpn: 0,
                },
                ok_e,
            ),
            (
                ok_k,
                IotlbEntry {
                    has_sstage: false,
                    has_gstage: false,
                    ..ok_e
                },
            ),
            (ok_k, IotlbEntry { gscid: 5, ..ok_e }),
        ];
        for (k, e) in bad_tlbs {
            let mut m = base.clone();
            let _p = m.iotlb.insert(k, e);
            assert!(out.restore(&m.snapshot().expect("s")).is_err());
        }
    }
}
