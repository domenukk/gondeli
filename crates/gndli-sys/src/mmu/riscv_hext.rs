// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room RISC-V H-extension (Hypervisor) two-stage MMU built on [`TwoStageTranslator`].
//!
//! Combines `vsatp` (VS-stage `Bare`/`Sv39`/`Sv48` via [`RiscvSv`]) with `hgatp` (G-stage
//! `Bare`/`Sv39x4`/`Sv48x4` with 16 KiB-aligned root tables and 14-bit `VMID` via
//! [`RiscvGStage`]), plus `hstatus` (`SPV`/`SPVP`/`GVA`), `htval` recording (`GPA >> 2`),
//! and `HFENCE.VVMA` / `HFENCE.GVMA` TLB invalidation.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use gndli_core::AlignedVpn;
use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::mmu::riscv_sv::{RiscvPriv, RiscvSv, SvMode};
use crate::mmu::two_stage::{TwoStageFault, TwoStageTranslator};
use crate::mmu::{
    AddressTranslator, PhysMem, TranslateRequest, TranslationFault, TranslationFaultKind,
    TranslationPerms, TranslationResult,
};
use crate::trust::AccessKind;

const PAGE_SHIFT: u32 = AlignedVpn::PAGE_SHIFT;
const PAGE_SIZE_4K: u64 = AlignedVpn::PAGE_SIZE;
const LEVEL_STRIDE_BITS: usize = 9;
const ROOT_INDEX_MASK: u64 = 0x7ff;
const SUB_INDEX_MASK: u64 = 0x1ff;
const PTE_BYTES: u64 = 8;

const HGATP_MODE_SHIFT: u32 = 60;
const HGATP_RESERVED_SHIFT: u32 = 58;
const HGATP_RESERVED_MASK: u64 = 0x3;
const HGATP_VMID_SHIFT: u32 = 44;
const HGATP_VMID_MASK: u64 = (1 << 14) - 1;
const HGATP_PPN_MASK: u64 = (1 << 44) - 1;
const HGATP_ROOT_ALIGN_MASK: u64 = 0x3;
const PTE_PPN_SHIFT: u32 = 10;

const PTE_V: u64 = 1 << 0;
const PTE_R: u64 = 1 << 1;
const PTE_W: u64 = 1 << 2;
const PTE_X: u64 = 1 << 3;
const PTE_U: u64 = 1 << 4;
const PTE_G: u64 = 1 << 5;
const PTE_A: u64 = 1 << 6;
const PTE_D: u64 = 1 << 7;
const PTE_RESERVED_HIGH: u64 = 0xffc0_0000_0000_0000;

const HTVAL_GPA_SHIFT: u32 = 2;
const MACHINE_PRIV_LEVEL: u8 = 3;
const MAX_ADDRESS_BITS: u32 = 64;
const GSTAGE_LEVEL_SHIFTS: [u32; 4] = [12, 21, 30, 39];

/// `hstatus.VSBE` (bit 5): VS-mode explicit memory accesses are big-endian.
// PUBLIC-SDK: architectural RISC-V hstatus CSR bit constant.
pub const HSTATUS_VSBE: u64 = 1 << 5;
/// `hstatus.GVA` (bit 6): guest virtual address written to `stval` on trap into HS-mode.
// PUBLIC-SDK: architectural RISC-V hstatus CSR bit constant.
pub const HSTATUS_GVA: u64 = 1 << 6;
/// `hstatus.SPV` (bit 7): Supervisor Previous Virtualization Mode (`1` = trap came from `V=1`).
// PUBLIC-SDK: architectural RISC-V hstatus CSR bit constant.
pub const HSTATUS_SPV: u64 = 1 << 7;
/// `hstatus.SPVP` (bit 8): Supervisor Previous Virtual Privilege (`0` = VU, `1` = VS).
// PUBLIC-SDK: architectural RISC-V hstatus CSR bit constant.
pub const HSTATUS_SPVP: u64 = 1 << 8;
/// `hstatus.HU` (bit 9): Hypervisor User-mode load/store enable.
// PUBLIC-SDK: architectural RISC-V hstatus CSR bit constant.
pub const HSTATUS_HU: u64 = 1 << 9;
/// `hstatus.VTVM` (bit 20): trap VS-mode virtual-memory CSR access / `SFENCE.VMA`.
// PUBLIC-SDK: architectural RISC-V hstatus CSR bit constant.
pub const HSTATUS_VTVM: u64 = 1 << 20;
/// `hstatus.VTW` (bit 21): trap VS/VU-mode `WFI`.
// PUBLIC-SDK: architectural RISC-V hstatus CSR bit constant.
pub const HSTATUS_VTW: u64 = 1 << 21;
/// `hstatus.VTSR` (bit 22): trap VS-mode `SRET`.
// PUBLIC-SDK: architectural RISC-V hstatus CSR bit constant.
pub const HSTATUS_VTSR: u64 = 1 << 22;
/// `hstatus.VSXL = 2` (bits `33:32`): 64-bit VS-mode XLEN.
// PUBLIC-SDK: architectural RISC-V hstatus CSR constant.
pub const HSTATUS_VSXL_64: u64 = 2 << 32;

/// RISC-V `hgatp.MODE` guest-physical (G-stage) translation scheme.
// PUBLIC-SDK: RISC-V H-extension G-stage addressing mode enum.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum HgAtpMode {
    /// No G-stage translation or protection (`hgatp.MODE = 0`).
    #[default]
    Bare = 0,
    /// 3-level, 41-bit guest-physical addressing with 16 KiB root table (`hgatp.MODE = 8`).
    Sv39x4 = 8,
    /// 4-level, 50-bit guest-physical addressing with 16 KiB root table (`hgatp.MODE = 9`).
    Sv48x4 = 9,
}

impl HgAtpMode {
    /// Decode `hgatp[63:60]`, returning `None` for reserved or unsupported encodings.
    #[must_use]
    pub const fn from_hgatp(hgatp: u64) -> Option<Self> {
        match hgatp >> HGATP_MODE_SHIFT {
            0 => Some(Self::Bare),
            8 => Some(Self::Sv39x4),
            9 => Some(Self::Sv48x4),
            _ => None,
        }
    }

    /// Number of page-table levels (`0` for `Bare`).
    #[must_use]
    pub const fn levels(self) -> usize {
        match self {
            Self::Bare => 0,
            Self::Sv39x4 => 3,
            Self::Sv48x4 => 4,
        }
    }

    /// Supported zero-extended guest-physical address width in bits.
    #[must_use]
    pub const fn gpa_bits(self) -> u32 {
        match self {
            Self::Bare => MAX_ADDRESS_BITS,
            Self::Sv39x4 => 41,
            Self::Sv48x4 => 50,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
struct GStageTlbKey {
    vmid: u16,
    base_gpn: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct GStageTlbEntry {
    gpa_base: u64,
    pa_base: u64,
    page_size: u64,
    read: bool,
    write: bool,
    exec: bool,
    dirty: bool,
    vmid: u16,
}

/// RISC-V H-extension G-stage (`GPA -> HPA`) page-table walker and VMID-tagged TLB.
///
/// Enforces 16 KiB root table alignment (`hgatp.PPN[1:0] == 0`), reserved `hgatp[59:58] == 0`,
/// zero-extended 41-bit (`Sv39x4`) / 50-bit (`Sv48x4`) GPAs, 2048-entry root indexing,
/// mandatory `PTE.U == 1` on leaf PTEs (all G-stage accesses are checked as user-mode),
/// superpage alignment, reserved PTE bits, and optional `Svadu` `A`/`D` updates.
// PUBLIC-SDK: RISC-V H-extension G-stage AddressTranslator implementation.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RiscvGStage {
    /// `hgatp` CSR (`MODE[63:60] | 0[59:58] | VMID[57:44] | PPN[43:0]`).
    pub hgatp: u64,
    /// `mstatus.MXR` / `sstatus.MXR` making execute-only G-stage pages readable.
    pub mxr: bool,
    /// When `true`, automatically set `A`/`D` bits on G-stage leaf PTEs (`Svadu`).
    pub svadu: bool,
    tlb: BTreeMap<GStageTlbKey, GStageTlbEntry>,
}

impl RiscvGStage {
    /// Construct a G-stage translator initialized with `hgatp`.
    #[must_use]
    pub fn new(hgatp: u64) -> Self {
        Self {
            hgatp,
            mxr: false,
            svadu: false,
            tlb: BTreeMap::new(),
        }
    }

    /// Encode an `hgatp` CSR value from `mode`, 14-bit `vmid`, and 44-bit `root_ppn`.
    ///
    /// Preserves the low two bits of `root_ppn` so callers can also test misaligned root
    /// rejection during translation.
    #[must_use]
    pub const fn encode_hgatp(mode: HgAtpMode, vmid: u16, root_ppn: u64) -> u64 {
        ((mode as u64) << HGATP_MODE_SHIFT)
            | (((vmid as u64) & HGATP_VMID_MASK) << HGATP_VMID_SHIFT)
            | (root_ppn & HGATP_PPN_MASK)
    }

    /// Decode `hgatp.MODE`.
    #[must_use]
    pub const fn mode(&self) -> Option<HgAtpMode> {
        HgAtpMode::from_hgatp(self.hgatp)
    }

    /// Extract the 14-bit `hgatp.VMID` (`bits [57:44]`).
    #[must_use]
    pub const fn vmid(&self) -> u16 {
        ((self.hgatp >> HGATP_VMID_SHIFT) & HGATP_VMID_MASK) as u16
    }

    /// Extract the 44-bit `hgatp.PPN`.
    #[must_use]
    pub const fn root_ppn(&self) -> u64 {
        self.hgatp & HGATP_PPN_MASK
    }

    /// Return `true` when `hgatp.PPN` is 16 KiB-aligned (`PPN[1:0] == 0`).
    #[must_use]
    pub const fn is_root_aligned(&self) -> bool {
        (self.root_ppn() & HGATP_ROOT_ALIGN_MASK) == 0
    }

    /// Return the root G-stage page-table physical address (`PPN << 12`).
    #[must_use]
    pub const fn root_table_pa(&self) -> u64 {
        self.root_ppn() << PAGE_SHIFT
    }

    /// Return the number of cached G-stage TLB entries.
    #[must_use]
    pub fn tlb_len(&self) -> usize {
        self.tlb.len()
    }

    /// Execute `HFENCE.GVMA` with optional `gpa` and `vmid` filters (`None` = wildcard).
    pub fn hfence_gvma(&mut self, gpa: Option<u64>, vmid: Option<u16>) {
        let masked_vmid = vmid.map(|id| id & (HGATP_VMID_MASK as u16));
        match (gpa, masked_vmid) {
            (None, None) => self.tlb.clear(),
            (Some(addr), None) => self.tlb.retain(|_, entry| {
                !(addr >= entry.gpa_base && addr - entry.gpa_base < entry.page_size)
            }),
            (None, Some(target_vmid)) => self.tlb.retain(|_, entry| entry.vmid != target_vmid),
            (Some(addr), Some(target_vmid)) => self.tlb.retain(|_, entry| {
                !(entry.vmid == target_vmid
                    && addr >= entry.gpa_base
                    && addr - entry.gpa_base < entry.page_size)
            }),
        }
    }

    fn lookup_tlb(&self, gpa: u64, vmid: u16) -> Option<GStageTlbEntry> {
        for shift in GSTAGE_LEVEL_SHIFTS {
            let mask = (1u64 << shift) - 1;
            let key = GStageTlbKey {
                vmid,
                base_gpn: (gpa & !mask) >> PAGE_SHIFT,
            };
            if let Some(&entry) = self.tlb.get(&key)
                && entry.page_size == (1u64 << shift)
            {
                return Some(entry);
            }
        }
        None
    }

    fn check_perms(
        &self,
        req: TranslateRequest,
        entry: &GStageTlbEntry,
    ) -> Result<TranslationResult, TranslationFault> {
        let allowed = match req.kind {
            AccessKind::Read | AccessKind::DmaRead => entry.read || (self.mxr && entry.exec),
            AccessKind::Write | AccessKind::DmaWrite => entry.write,
            AccessKind::Exec => entry.exec,
        };
        if !allowed {
            return Err(TranslationFault::s2(
                req.vaddr,
                TranslationFaultKind::PermissionDenied,
                0,
                format!("G-stage permission denied for {:?}", req.kind),
            ));
        }
        let mut perms = TranslationPerms::USER;
        if entry.read {
            perms |= TranslationPerms::READ;
        }
        if entry.write {
            perms |= TranslationPerms::WRITE;
        }
        if entry.exec {
            perms |= TranslationPerms::EXEC;
        }
        let paddr = entry.pa_base | (req.vaddr & (entry.page_size - 1));
        Ok(TranslationResult {
            paddr,
            perms,
            security: req.security,
            page_size: entry.page_size,
            global: false,
        })
    }

    fn validate_hgatp(&self, gpa: u64) -> Result<HgAtpMode, TranslationFault> {
        let mode = self.mode().ok_or_else(|| {
            TranslationFault::s2(
                gpa,
                TranslationFaultKind::Disabled,
                0,
                "unsupported hgatp.MODE",
            )
        })?;
        if ((self.hgatp >> HGATP_RESERVED_SHIFT) & HGATP_RESERVED_MASK) != 0 {
            return Err(TranslationFault::s2(
                gpa,
                TranslationFaultKind::ReservedBit,
                0,
                "hgatp reserved bits [59:58] must be zero",
            ));
        }
        if mode != HgAtpMode::Bare && !self.is_root_aligned() {
            return Err(TranslationFault::s2(
                gpa,
                TranslationFaultKind::ReservedBit,
                (mode.levels() - 1) as u8,
                "hgatp root table must be 16 KiB-aligned (PPN[1:0] == 0)",
            ));
        }
        Ok(mode)
    }
}

impl AddressTranslator for RiscvGStage {
    fn translate(
        &mut self,
        req: TranslateRequest,
        mem: &mut dyn PhysMem,
    ) -> Result<TranslationResult, TranslationFault> {
        let gpa = req.vaddr;
        let mode = self.validate_hgatp(gpa)?;
        if mode == HgAtpMode::Bare {
            return Ok(TranslationResult {
                paddr: gpa,
                perms: TranslationPerms::READ
                    | TranslationPerms::WRITE
                    | TranslationPerms::EXEC
                    | TranslationPerms::USER,
                security: req.security,
                page_size: PAGE_SIZE_4K,
                global: false,
            });
        }
        let gpa_bits = mode.gpa_bits();
        let top_level = mode.levels() - 1;
        if gpa_bits < MAX_ADDRESS_BITS && (gpa >> gpa_bits) != 0 {
            return Err(TranslationFault::s2(
                gpa,
                TranslationFaultKind::AddressSize,
                top_level as u8,
                format!("GPA {gpa:#x} exceeds {gpa_bits}-bit {mode:?} width"),
            ));
        }

        let vmid = self.vmid();
        if let Some(cached) = self.lookup_tlb(gpa, vmid)
            && (!req.kind.is_write() || cached.dirty)
        {
            return self.check_perms(req, &cached);
        }

        let mut table_pa = self.root_table_pa();
        let mut level = top_level;
        loop {
            let shift = (PAGE_SHIFT as usize) + LEVEL_STRIDE_BITS * level;
            let idx_mask = if level == top_level {
                ROOT_INDEX_MASK
            } else {
                SUB_INDEX_MASK
            };
            let vpn_i = (gpa >> shift) & idx_mask;
            let pte_pa = table_pa + vpn_i * PTE_BYTES;
            let pte = mem.read_u64_le(pte_pa).map_err(|detail| {
                TranslationFault::s2(
                    gpa,
                    TranslationFaultKind::ExternalAbort,
                    level as u8,
                    detail,
                )
            })?;
            if (pte & PTE_V) == 0 {
                return Err(TranslationFault::s2(
                    gpa,
                    TranslationFaultKind::TranslationLevel(level as u8),
                    level as u8,
                    "G-stage PTE V bit clear",
                ));
            }
            let read = (pte & PTE_R) != 0;
            let write = (pte & PTE_W) != 0;
            let exec = (pte & PTE_X) != 0;
            if (!read && write) || (pte & PTE_RESERVED_HIGH) != 0 || (pte & PTE_G) != 0 {
                return Err(TranslationFault::s2(
                    gpa,
                    TranslationFaultKind::ReservedBit,
                    level as u8,
                    "G-stage PTE reserved encoding (R=0/W=1, G=1, or high reserved bits)",
                ));
            }
            let ppn = (pte >> PTE_PPN_SHIFT) & HGATP_PPN_MASK;
            if !read && !exec {
                if (pte & (PTE_D | PTE_A | PTE_U)) != 0 {
                    return Err(TranslationFault::s2(
                        gpa,
                        TranslationFaultKind::ReservedBit,
                        level as u8,
                        "G-stage non-leaf PTE has D/A/U bit set",
                    ));
                }
                if level == 0 {
                    return Err(TranslationFault::s2(
                        gpa,
                        TranslationFaultKind::TranslationLevel(0),
                        0,
                        "G-stage non-leaf PTE at level 0",
                    ));
                }
                table_pa = ppn << PAGE_SHIFT;
                level -= 1;
                continue;
            }

            if level > 0 {
                let low_ppn_mask = (1u64 << (LEVEL_STRIDE_BITS * level)) - 1;
                if (ppn & low_ppn_mask) != 0 {
                    return Err(TranslationFault::s2(
                        gpa,
                        TranslationFaultKind::MisalignedSuperpage,
                        level as u8,
                        format!("misaligned G-stage superpage at level {level}"),
                    ));
                }
            }
            if (pte & PTE_U) == 0 {
                return Err(TranslationFault::s2(
                    gpa,
                    TranslationFaultKind::PermissionDenied,
                    level as u8,
                    "G-stage leaf PTE requires U=1",
                ));
            }

            let accessed = (pte & PTE_A) != 0;
            let mut dirty = (pte & PTE_D) != 0;
            let page_size = 1u64 << shift;
            let gpa_base = gpa & !(page_size - 1);
            let mut entry = GStageTlbEntry {
                gpa_base,
                pa_base: ppn << PAGE_SHIFT,
                page_size,
                read,
                write,
                exec,
                dirty,
                vmid,
            };
            let result = self.check_perms(req, &entry)?;

            if !accessed || (req.kind.is_write() && !dirty) {
                if !self.svadu {
                    return Err(TranslationFault::s2(
                        gpa,
                        TranslationFaultKind::AccessFlag,
                        level as u8,
                        "G-stage PTE A or D bit clear",
                    ));
                }
                let mut updated = pte | PTE_A;
                if req.kind.is_write() {
                    updated |= PTE_D;
                    dirty = true;
                }
                mem.write_u64_le(pte_pa, updated).map_err(|detail| {
                    TranslationFault::s2(
                        gpa,
                        TranslationFaultKind::ExternalAbort,
                        level as u8,
                        detail,
                    )
                })?;
                entry.dirty = dirty;
            }
            let key = GStageTlbKey {
                vmid,
                base_gpn: gpa_base >> PAGE_SHIFT,
            };
            let _prev = self.tlb.insert(key, entry);
            return Ok(result);
        }
    }

    fn invalidate_va(&mut self, vpn: AlignedVpn) {
        self.hfence_gvma(Some(vpn.as_va()), None);
    }

    fn invalidate_all(&mut self) {
        self.hfence_gvma(None, None);
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Architectural
    }

    fn snapshot(&self) -> Result<Vec<u8>, String> {
        postcard::to_allocvec(self).map_err(|err| err.to_string())
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), String> {
        let (decoded, trailing): (Self, &[u8]) =
            postcard::take_from_bytes(data).map_err(|err| err.to_string())?;
        if !trailing.is_empty() {
            return Err("trailing bytes in RiscvGStage snapshot".to_string());
        }
        *self = decoded;
        Ok(())
    }
}

/// Complete RISC-V H-extension two-stage MMU built directly on [`TwoStageTranslator`].
// PUBLIC-SDK: RISC-V H-extension MMU combining vsatp, hgatp, and hstatus.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RiscvHExtMmu {
    /// Underlying composable two-stage translator (`VS-stage = RiscvSv`, `G-stage = RiscvGStage`).
    pub inner: TwoStageTranslator<RiscvSv, RiscvGStage>,
    /// `hstatus` CSR holding `SPV`, `SPVP`, `GVA`, `VSXL`, and hypervisor trap bits.
    pub hstatus: u64,
    /// Active RISC-V virtualization mode `V` (`true` = VS/VU guest, `false` = HS/U host).
    pub virtualized: bool,
    /// Most recent `htval` value (`faulting_gpa >> 2`) latched on a Stage-2 (G-stage) fault.
    last_htval: u64,
    /// Most recent two-stage fault recorded by [`Self::translate_detailed`].
    last_fault: Option<TwoStageFault>,
    /// Last `hgatp.VMID` whose VS-stage (`RiscvSv`) TLB entries are resident in `inner.stage1`.
    last_vmid: Option<u16>,
    /// Last `hgatp.MODE` observed when syncing `inner.stage1` TLB residency.
    last_hgatp_mode: Option<HgAtpMode>,
}

impl Default for RiscvHExtMmu {
    fn default() -> Self {
        Self::new(0, 0)
    }
}

impl RiscvHExtMmu {
    /// Construct a RISC-V H-extension MMU in virtualized mode (`V = 1`) with `vsatp` and `hgatp`.
    #[must_use]
    pub fn new(vsatp: u64, hgatp: u64) -> Self {
        let gstage = RiscvGStage::new(hgatp);
        let init_vmid = gstage.vmid();
        let init_mode = gstage.mode();
        let inner = TwoStageTranslator::new(RiscvSv::new(vsatp), gstage);
        Self {
            inner,
            hstatus: HSTATUS_VSXL_64 | HSTATUS_SPV | HSTATUS_SPVP,
            virtualized: true,
            last_htval: 0,
            last_fault: None,
            last_vmid: Some(init_vmid),
            last_hgatp_mode: init_mode,
        }
    }

    /// Encode a `vsatp` CSR value (same encoding as `satp`).
    #[must_use]
    pub const fn encode_vsatp(mode: SvMode, asid: u16, root_ppn: u64) -> u64 {
        RiscvSv::encode_satp(mode, asid, root_ppn)
    }

    /// Encode an `hgatp` CSR value.
    #[must_use]
    pub const fn encode_hgatp(mode: HgAtpMode, vmid: u16, root_ppn: u64) -> u64 {
        RiscvGStage::encode_hgatp(mode, vmid, root_ppn)
    }

    /// Return the current `vsatp` CSR value.
    #[must_use]
    pub const fn vsatp(&self) -> u64 {
        self.inner.stage1.satp
    }

    /// Update `vsatp`.
    pub const fn set_vsatp(&mut self, vsatp: u64) {
        self.inner.stage1.satp = vsatp;
    }

    /// Return the current `hgatp` CSR value.
    #[must_use]
    pub const fn hgatp(&self) -> u64 {
        self.inner.stage2.hgatp
    }

    /// Update `hgatp`, flushing VS-stage (`RiscvSv`) TLB entries whenever `VMID` or `MODE`
    /// changes so guest entries (including `G=1` globals) never alias across VMIDs.
    pub fn set_hgatp(&mut self, hgatp: u64) {
        self.inner.stage2.hgatp = hgatp;
        self.sync_vs_tlb_vmid();
    }

    fn sync_vs_tlb_vmid(&mut self) {
        let cur_vmid = self.inner.stage2.vmid();
        let cur_mode = self.inner.stage2.mode();
        if self.last_vmid != Some(cur_vmid) || self.last_hgatp_mode != cur_mode {
            self.inner.stage1.invalidate_all();
            self.last_vmid = Some(cur_vmid);
            self.last_hgatp_mode = cur_mode;
        }
    }

    /// Return the active 14-bit `hgatp.VMID`.
    #[must_use]
    pub const fn vmid(&self) -> u16 {
        self.inner.stage2.vmid()
    }

    /// Return `hstatus.SPV` (`true` when previous mode was virtualized).
    #[must_use]
    pub const fn hstatus_spv(&self) -> bool {
        (self.hstatus & HSTATUS_SPV) != 0
    }

    /// Set or clear `hstatus.SPV`.
    pub const fn set_hstatus_spv(&mut self, spv: bool) {
        if spv {
            self.hstatus |= HSTATUS_SPV;
        } else {
            self.hstatus &= !HSTATUS_SPV;
        }
    }

    /// Decode `hstatus.SPVP` (`Supervisor` = VS, `User` = VU).
    #[must_use]
    pub const fn hstatus_spvp(&self) -> RiscvPriv {
        if (self.hstatus & HSTATUS_SPVP) != 0 {
            RiscvPriv::Supervisor
        } else {
            RiscvPriv::User
        }
    }

    /// Set `hstatus.SPVP` (`Supervisor` sets the bit; `User` clears it).
    pub const fn set_hstatus_spvp(&mut self, priv_mode: RiscvPriv) {
        match priv_mode {
            RiscvPriv::User => self.hstatus &= !HSTATUS_SPVP,
            RiscvPriv::Supervisor | RiscvPriv::Machine => self.hstatus |= HSTATUS_SPVP,
        }
    }

    /// Apply an HS-mode `SRET` return: if `hstatus.SPV == 1`, enters `V = 1`, clears
    /// `hstatus.SPV` to `0` per RISC-V Privileged Spec H-ext §18.2.1, and returns the recorded
    /// `hstatus.SPVP` value; otherwise stays in `V = 0` and returns `None`.
    ///
    /// Note: architecturally `sstatus.SPP` selects the returned privilege mode while
    /// `hstatus.SPVP` governs `HLV`/`HSV` instructions; callers tracking `sstatus` externally
    /// should obtain the target privilege mode from `sstatus.SPP`.
    pub const fn sret_from_hs(&mut self) -> Option<RiscvPriv> {
        if self.hstatus_spv() {
            self.virtualized = true;
            self.set_hstatus_spv(false);
            Some(self.hstatus_spvp())
        } else {
            self.virtualized = false;
            None
        }
    }

    /// Record a trap from `prev_priv` into HS-mode, updating `hstatus.{SPV,SPVP,GVA}` and
    /// clearing `virtualized` (`V = 0`).
    pub const fn trap_to_hs(&mut self, prev_priv: RiscvPriv, is_gva: bool) {
        let was_virt = self.virtualized;
        self.set_hstatus_spv(was_virt);
        if was_virt {
            self.set_hstatus_spvp(prev_priv);
        }
        if is_gva {
            self.hstatus |= HSTATUS_GVA;
        } else {
            self.hstatus &= !HSTATUS_GVA;
        }
        self.virtualized = false;
    }

    /// Configure `vsstatus.SUM` for VS-stage translations.
    pub const fn set_vsstatus_sum(&mut self, sum: bool) {
        self.inner.stage1.sum = sum;
    }

    /// Configure `vsstatus.MXR` for VS-stage translations.
    pub const fn set_vsstatus_mxr(&mut self, mxr: bool) {
        self.inner.stage1.mxr = mxr;
    }

    /// Configure `sstatus.MXR` / `mstatus.MXR` for G-stage translations.
    pub const fn set_host_mxr(&mut self, mxr: bool) {
        self.inner.stage2.mxr = mxr;
    }

    /// Execute `HFENCE.VVMA` (invalidating VS-stage TLB entries).
    pub fn hfence_vvma(&mut self, va: Option<u64>, asid: Option<u16>) {
        self.inner.stage1.sfence_vma(va, asid);
    }

    /// Execute `HFENCE.GVMA` (invalidating G-stage TLB entries, and flushing the untagged
    /// VS-stage `RiscvSv` TLB whenever `vmid` is `None` or matches the active/resident `VMID`
    /// so remapped or unmapped VS-stage page-table pages cannot remain cached).
    pub fn hfence_gvma(&mut self, gpa: Option<u64>, vmid: Option<u16>) {
        self.inner.stage2.hfence_gvma(gpa, vmid);
        let matches_active = match vmid {
            None => true,
            Some(raw_id) => {
                let target = raw_id & (HGATP_VMID_MASK as u16);
                Some(target) == self.last_vmid || target == self.vmid()
            }
        };
        if matches_active {
            self.inner.stage1.invalidate_all();
        }
    }

    /// Return the most recent `htval` (`faulting_gpa >> 2`) latched on a G-stage fault.
    #[must_use]
    pub const fn last_htval(&self) -> u64 {
        self.last_htval
    }

    /// Borrow the most recent [`TwoStageFault`] recorded by this MMU.
    #[must_use]
    pub const fn last_fault(&self) -> Option<&TwoStageFault> {
        self.last_fault.as_ref()
    }

    /// Translate `req` using the effective `V` mode and `vsatp`/`hgatp` configuration, returning
    /// detailed [`TwoStageFault`] metadata and latching `htval` on G-stage faults.
    pub fn translate_detailed(
        &mut self,
        req: TranslateRequest,
        mem: &mut dyn PhysMem,
    ) -> Result<TranslationResult, TwoStageFault> {
        if req.priv_level >= MACHINE_PRIV_LEVEL || !self.virtualized {
            self.inner.set_stage1_enabled(false);
            self.inner.set_stage2_enabled(false);
            self.last_fault = None;
            return self.inner.translate_detailed(req, mem);
        }

        self.sync_vs_tlb_vmid();

        let vs_mode = self.inner.stage1.mode().ok_or_else(|| {
            TwoStageFault::stage1(
                req.vaddr,
                TranslationFault::s1(
                    req.vaddr,
                    TranslationFaultKind::Disabled,
                    0,
                    "unsupported vsatp.MODE",
                ),
            )
        })?;
        let g_mode_is_bare = matches!(self.inner.stage2.mode(), Some(HgAtpMode::Bare))
            && ((self.inner.stage2.hgatp >> HGATP_RESERVED_SHIFT) & HGATP_RESERVED_MASK) == 0;

        self.inner.set_stage1_enabled(vs_mode != SvMode::Bare);
        self.inner.set_stage2_enabled(!g_mode_is_bare);

        match self.inner.translate_detailed(req, mem) {
            Ok(res) => {
                self.last_fault = None;
                Ok(res)
            }
            Err(err) => {
                if let Some(ipa) = err.ipa {
                    self.last_htval = ipa >> HTVAL_GPA_SHIFT;
                } else {
                    self.last_htval = 0;
                }
                self.last_fault = Some(err.clone());
                Err(err)
            }
        }
    }
}

impl AddressTranslator for RiscvHExtMmu {
    fn translate(
        &mut self,
        req: TranslateRequest,
        mem: &mut dyn PhysMem,
    ) -> Result<TranslationResult, TranslationFault> {
        self.translate_detailed(req, mem).map_err(|err| err.fault)
    }

    fn invalidate_va(&mut self, vpn: AlignedVpn) {
        self.hfence_vvma(Some(vpn.as_va()), None);
    }

    fn invalidate_all(&mut self) {
        self.inner.invalidate_all();
    }

    fn fidelity(&self) -> ExecutionFidelity {
        self.inner.fidelity()
    }

    fn snapshot(&self) -> Result<Vec<u8>, String> {
        postcard::to_allocvec(self).map_err(|err| err.to_string())
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), String> {
        let (decoded, trailing): (Self, &[u8]) =
            postcard::take_from_bytes(data).map_err(|err| err.to_string())?;
        if !trailing.is_empty() {
            return Err("trailing bytes in RiscvHExtMmu snapshot".to_string());
        }
        *self = decoded;
        Ok(())
    }
}
