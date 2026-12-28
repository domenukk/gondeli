// SPDX-License-Identifier: MIT OR Apache-2.0
//! RISC-V IOMMU v1.0 mode encodings, device-context layout, and two-stage page-table walkers.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::iommu_riscv::{
    DC_TC_GADE, DC_TC_PDTV, DC_TC_SADE, DC_TC_SBE, DC_TC_SXL, DC_TC_V, RISCV_DC_SIZE,
    RiscvIommuFaultKind,
};
use crate::mmu::{PhysMem, TranslationPerms};
use crate::trust::AccessKind;

pub(crate) const DC_TC_KNOWN_MASK: u64 = (1 << 12) - 1;
pub(crate) const PPN_MASK: u64 = (1 << 44) - 1;
pub(crate) const GSCID_MASK: u64 = (1 << 14) - 1;
pub(crate) const PSCID_MASK: u64 = (1 << 20) - 1;
pub(crate) const DDTP_MODE_MASK: u64 = 0xf;
const DDTE_RESERVED_MASK: u64 = 0xffc0_0000_0000_03fe;

const PTE_V: u64 = 1 << 0;
const PTE_R: u64 = 1 << 1;
const PTE_W: u64 = 1 << 2;
const PTE_X: u64 = 1 << 3;
const PTE_U: u64 = 1 << 4;
const PTE_A: u64 = 1 << 6;
const PTE_D: u64 = 1 << 7;
const PTE_RESERVED_HIGH: u64 = 0xffc0_0000_0000_0000;

pub(crate) struct WalkStep {
    pub(crate) paddr: u64,
    pub(crate) page_size: u64,
    pub(crate) perms: TranslationPerms,
    pub(crate) dirty: bool,
}

pub(crate) struct WalkFault {
    pub(crate) kind: RiscvIommuFaultKind,
    pub(crate) detail: String,
}

#[derive(Clone, Copy)]
pub(crate) struct GStageCfg {
    pub(crate) mode: RiscvGStageMode,
    pub(crate) iohgatp: u64,
    pub(crate) gade: bool,
}

/// Device-directory table mode encoded in `ddtp[3:0]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RiscvDdtMode {
    /// Reject all inbound DMA transactions (fail-closed default).
    #[default]
    Off = 0,
    /// Identity-map all inbound transactions without translation.
    Bare = 1,
    /// Single-level device-directory table (7-bit `device_id`, `0..=127`).
    Lvl1 = 2,
    /// Two-level device-directory table (16-bit `device_id`, `0..=65_535`).
    Lvl2 = 3,
    /// Three-level device-directory table (24-bit `device_id`, `0..=16_777_215`).
    Lvl3 = 4,
}

impl RiscvDdtMode {
    /// Decode `ddtp[3:0]`, returning `None` for reserved encodings.
    #[must_use]
    pub const fn from_ddtp(ddtp: u64) -> Option<Self> {
        match ddtp & DDTP_MODE_MASK {
            0 => Some(Self::Off),
            1 => Some(Self::Bare),
            2 => Some(Self::Lvl1),
            3 => Some(Self::Lvl2),
            4 => Some(Self::Lvl3),
            _ => None,
        }
    }

    /// Return the maximum permitted `device_id` (inclusive) for base 32-byte contexts.
    #[must_use]
    pub const fn max_device_id(self) -> u32 {
        match self {
            Self::Off | Self::Bare => 0,
            Self::Lvl1 => 0x7f,
            Self::Lvl2 => 0xffff,
            Self::Lvl3 => 0xff_ffff,
        }
    }
}

/// First-stage translation mode encoded in `DC.fsc[63:60]` (`iosatp.MODE`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RiscvS1Mode {
    /// First-stage bypassed (IOVA passes straight to GPA / SPA).
    #[default]
    Bare = 0,
    /// 3-level, 39-bit canonical virtual addressing.
    Sv39 = 8,
    /// 4-level, 48-bit canonical virtual addressing.
    Sv48 = 9,
}

impl RiscvS1Mode {
    /// Decode `iosatp[63:60]`.
    #[must_use]
    pub const fn from_iosatp(iosatp: u64) -> Option<Self> {
        match iosatp >> 60 {
            0 => Some(Self::Bare),
            8 => Some(Self::Sv39),
            9 => Some(Self::Sv48),
            _ => None,
        }
    }

    const fn levels(self) -> usize {
        match self {
            Self::Bare => 0,
            Self::Sv39 => 3,
            Self::Sv48 => 4,
        }
    }

    const fn sign_bit(self) -> u32 {
        match self {
            Self::Bare => 63,
            Self::Sv39 => 38,
            Self::Sv48 => 47,
        }
    }
}

/// Second-stage (G-stage) translation mode encoded in `DC.iohgatp[63:60]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RiscvGStageMode {
    /// G-stage bypassed (GPA equals SPA).
    #[default]
    Bare = 0,
    /// 3-level, 41-bit guest physical addressing (16 KiB-aligned root table).
    Sv39x4 = 8,
    /// 4-level, 50-bit guest physical addressing (16 KiB-aligned root table).
    Sv48x4 = 9,
}

impl RiscvGStageMode {
    /// Decode `iohgatp[63:60]`.
    #[must_use]
    pub const fn from_iohgatp(iohgatp: u64) -> Option<Self> {
        match iohgatp >> 60 {
            0 => Some(Self::Bare),
            8 => Some(Self::Sv39x4),
            9 => Some(Self::Sv48x4),
            _ => None,
        }
    }

    const fn levels(self) -> usize {
        match self {
            Self::Bare => 0,
            Self::Sv39x4 => 3,
            Self::Sv48x4 => 4,
        }
    }

    const fn gpa_bits(self) -> u32 {
        match self {
            Self::Bare => 64,
            Self::Sv39x4 => 41,
            Self::Sv48x4 => 50,
        }
    }
}

/// Base-format 32-byte RISC-V IOMMU device-context (`DC`) structure.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RiscvDeviceContext {
    /// Translation control word (`tc`).
    pub tc: u64,
    /// Guest-physical (G-stage) root and mode (`iohgatp`).
    pub iohgatp: u64,
    /// Translation attributes (`ta`, carrying 20-bit `PSCID` in bits `31:12`).
    pub ta: u64,
    /// First-stage context (`fsc`, holding `iosatp` when `tc.PDTV == 0`).
    pub fsc: u64,
}

impl RiscvDeviceContext {
    /// Construct a valid device context performing identity pass-through (`Bare` / `Bare`).
    #[must_use]
    pub const fn new_bare() -> Self {
        Self {
            tc: DC_TC_V,
            iohgatp: 0,
            ta: 0,
            fsc: 0,
        }
    }

    /// Construct a valid device context with explicit `iosatp`, `iohgatp`, `pscid`, and `A`/`D`
    /// hardware-update flags.
    #[must_use]
    pub const fn new(iosatp: u64, iohgatp: u64, pscid: u32, gade: bool, sade: bool) -> Self {
        let mut tc = DC_TC_V;
        if gade {
            tc |= DC_TC_GADE;
        }
        if sade {
            tc |= DC_TC_SADE;
        }
        Self {
            tc,
            iohgatp,
            ta: ((pscid as u64) & PSCID_MASK) << 12,
            fsc: iosatp,
        }
    }

    /// Serialize this device context into its 32-byte little-endian architectural layout.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; RISCV_DC_SIZE] {
        let mut out = [0u8; RISCV_DC_SIZE];
        out[0..8].copy_from_slice(&self.tc.to_le_bytes());
        out[8..16].copy_from_slice(&self.iohgatp.to_le_bytes());
        out[16..24].copy_from_slice(&self.ta.to_le_bytes());
        out[24..32].copy_from_slice(&self.fsc.to_le_bytes());
        out
    }

    /// Decode a 32-byte little-endian base-format device context.
    #[must_use]
    pub fn from_bytes(raw: &[u8; RISCV_DC_SIZE]) -> Self {
        Self {
            tc: u64::from_le_bytes([
                raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
            ]),
            iohgatp: u64::from_le_bytes([
                raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15],
            ]),
            ta: u64::from_le_bytes([
                raw[16], raw[17], raw[18], raw[19], raw[20], raw[21], raw[22], raw[23],
            ]),
            fsc: u64::from_le_bytes([
                raw[24], raw[25], raw[26], raw[27], raw[28], raw[29], raw[30], raw[31],
            ]),
        }
    }

    /// Return `true` when `tc.V == 1`.
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        (self.tc & DC_TC_V) != 0
    }

    /// Return `true` when `tc.GADE == 1`.
    #[must_use]
    pub const fn gade(&self) -> bool {
        (self.tc & DC_TC_GADE) != 0
    }

    /// Return `true` when `tc.SADE == 1`.
    #[must_use]
    pub const fn sade(&self) -> bool {
        (self.tc & DC_TC_SADE) != 0
    }

    /// Extract 14-bit `iohgatp.GSCID` (bits `57:44`).
    #[must_use]
    pub const fn gscid(&self) -> u16 {
        ((self.iohgatp >> 44) & GSCID_MASK) as u16
    }

    /// Extract 20-bit `ta.PSCID` (bits `31:12`).
    #[must_use]
    pub const fn pscid(&self) -> u32 {
        ((self.ta >> 12) & PSCID_MASK) as u32
    }

    pub(crate) fn validate(&self) -> Result<(), &'static str> {
        if (self.tc & !DC_TC_KNOWN_MASK) != 0 {
            return Err("device context has reserved tc bits set");
        }
        if (self.tc & DC_TC_PDTV) != 0 {
            return Err("device context PDTV mode is unsupported");
        }
        if (self.tc & DC_TC_SBE) != 0 {
            return Err("device context big-endian SBE is unsupported");
        }
        if (self.tc & DC_TC_SXL) != 0 {
            return Err("device context 32-bit SXL is unsupported");
        }
        let Some(g_mode) = RiscvGStageMode::from_iohgatp(self.iohgatp) else {
            return Err("unsupported iohgatp.MODE");
        };
        if ((self.iohgatp >> 58) & 0x3) != 0 {
            return Err("iohgatp has reserved bits [59:58] set");
        }
        if !matches!(g_mode, RiscvGStageMode::Bare) && (self.iohgatp & 0x3) != 0 {
            return Err("iohgatp root table must be 16 KiB-aligned (PPN[1:0] == 0)");
        }
        if (self.ta & !((PSCID_MASK) << 12)) != 0 {
            return Err("device context has reserved ta bits set");
        }
        let Some(_s_mode) = RiscvS1Mode::from_iosatp(self.fsc) else {
            return Err("unsupported iosatp.MODE");
        };
        if ((self.fsc >> 44) & 0xffff) != 0 {
            return Err("iosatp has reserved bits [59:44] set");
        }
        Ok(())
    }
}

pub(crate) fn read_ddte(addr: u64, mem: &mut dyn PhysMem) -> Result<u64, WalkFault> {
    let ddte = mem.read_u64_le(addr).map_err(|detail| WalkFault {
        kind: RiscvIommuFaultKind::ExternalAbort,
        detail,
    })?;
    if (ddte & 1) == 0 {
        return Err(WalkFault {
            kind: RiscvIommuFaultKind::DdtEntryNotValid,
            detail: format!("non-leaf DDTE invalid (V=0) at {addr:#x}"),
        });
    }
    if (ddte & DDTE_RESERVED_MASK) != 0 {
        return Err(WalkFault {
            kind: RiscvIommuFaultKind::DdtEntryMisconfigured,
            detail: format!("non-leaf DDTE has reserved bits set at {addr:#x}"),
        });
    }
    Ok(((ddte >> 10) & PPN_MASK) << 12)
}

fn is_canonical_s1(mode: RiscvS1Mode, va: u64) -> bool {
    if matches!(mode, RiscvS1Mode::Bare) {
        return true;
    }
    let shifted = (va as i64) >> mode.sign_bit();
    shifted == 0 || shifted == -1
}

fn perms_from_pte(r: bool, w: bool, x: bool, user: bool) -> TranslationPerms {
    let mut perms = TranslationPerms::empty();
    if r {
        perms |= TranslationPerms::READ;
    }
    if w {
        perms |= TranslationPerms::WRITE;
    }
    if x {
        perms |= TranslationPerms::EXEC;
    }
    if user {
        perms |= TranslationPerms::USER;
    }
    perms
}

pub(crate) fn perms_allow(perms: TranslationPerms, kind: AccessKind) -> bool {
    match kind {
        AccessKind::Read | AccessKind::DmaRead => perms.contains(TranslationPerms::READ),
        AccessKind::Write | AccessKind::DmaWrite => perms.contains(TranslationPerms::WRITE),
        AccessKind::Exec => perms.contains(TranslationPerms::EXEC),
    }
}

pub(crate) fn walk_stage1(
    mode: RiscvS1Mode,
    iosatp: u64,
    g_stage: Option<GStageCfg>,
    sade: bool,
    iova: u64,
    kind: AccessKind,
    mem: &mut dyn PhysMem,
) -> Result<WalkStep, WalkFault> {
    if !is_canonical_s1(mode, iova) {
        return Err(WalkFault {
            kind: RiscvIommuFaultKind::Stage1TranslationFault,
            detail: format!("non-canonical IOVA {iova:#x} for {mode:?}"),
        });
    }
    let mut table_gpa = (iosatp & PPN_MASK) << 12;
    let mut level = mode.levels() - 1;
    loop {
        let shift = 12 + 9 * level;
        let vpn_i = (iova >> shift) & 0x1ff;
        let pte_gpa = table_gpa + vpn_i * 8;
        let pte_pa = match g_stage {
            Some(cfg) => {
                walk_gstage(
                    cfg.mode,
                    cfg.iohgatp,
                    cfg.gade,
                    pte_gpa,
                    AccessKind::Read,
                    mem,
                )?
                .paddr
            }
            None => pte_gpa,
        };
        let pte = mem.read_u64_le(pte_pa).map_err(|detail| WalkFault {
            kind: RiscvIommuFaultKind::ExternalAbort,
            detail,
        })?;
        if (pte & PTE_V) == 0 {
            return Err(WalkFault {
                kind: RiscvIommuFaultKind::Stage1TranslationFault,
                detail: format!("S1 PTE V=0 at level {level}"),
            });
        }
        let r = (pte & PTE_R) != 0;
        let w = (pte & PTE_W) != 0;
        let x = (pte & PTE_X) != 0;
        if (!r && w) || (pte & PTE_RESERVED_HIGH) != 0 {
            return Err(WalkFault {
                kind: RiscvIommuFaultKind::Stage1TranslationFault,
                detail: format!("S1 PTE reserved encoding at level {level}"),
            });
        }
        let ppn = (pte >> 10) & PPN_MASK;
        if !r && !x {
            if (pte & (PTE_D | PTE_A | PTE_U)) != 0 || level == 0 {
                return Err(WalkFault {
                    kind: RiscvIommuFaultKind::Stage1TranslationFault,
                    detail: format!("invalid S1 non-leaf PTE at level {level}"),
                });
            }
            table_gpa = ppn << 12;
            level -= 1;
            continue;
        }
        if level > 0 && (ppn & ((1u64 << (9 * level)) - 1)) != 0 {
            return Err(WalkFault {
                kind: RiscvIommuFaultKind::Stage1TranslationFault,
                detail: format!("misaligned S1 superpage at level {level}"),
            });
        }
        let user = (pte & PTE_U) != 0;
        if user {
            return Err(WalkFault {
                kind: RiscvIommuFaultKind::Stage1PermissionFault,
                detail: "S1 leaf U=1 denied for supervisor (PV=0) DMA".to_string(),
            });
        }
        let perms = perms_from_pte(r, w, x, false);
        if !perms_allow(perms, kind) {
            return Err(WalkFault {
                kind: RiscvIommuFaultKind::Stage1PermissionFault,
                detail: format!("S1 permission denied for {kind:?}"),
            });
        }
        let a = (pte & PTE_A) != 0;
        let mut d = (pte & PTE_D) != 0;
        if !a || (kind.is_write() && !d) {
            if !sade {
                return Err(WalkFault {
                    kind: RiscvIommuFaultKind::Stage1AccessFault,
                    detail: "S1 PTE A/D bit clear with SADE=0".to_string(),
                });
            }
            let write_pa = match g_stage {
                Some(cfg) => {
                    walk_gstage(
                        cfg.mode,
                        cfg.iohgatp,
                        cfg.gade,
                        pte_gpa,
                        AccessKind::Write,
                        mem,
                    )?
                    .paddr
                }
                None => pte_pa,
            };
            let mut updated = pte | PTE_A;
            if kind.is_write() {
                updated |= PTE_D;
                d = true;
            }
            mem.write_u64_le(write_pa, updated)
                .map_err(|detail| WalkFault {
                    kind: RiscvIommuFaultKind::ExternalAbort,
                    detail,
                })?;
        }
        let page_size = 1u64 << shift;
        let gpa = (ppn << 12) | (iova & (page_size - 1));
        return Ok(WalkStep {
            paddr: gpa,
            page_size,
            perms,
            dirty: d,
        });
    }
}

pub(crate) fn walk_gstage(
    mode: RiscvGStageMode,
    iohgatp: u64,
    gade: bool,
    gpa: u64,
    kind: AccessKind,
    mem: &mut dyn PhysMem,
) -> Result<WalkStep, WalkFault> {
    let bits = mode.gpa_bits();
    if bits < 64 && (gpa >> bits) != 0 {
        return Err(WalkFault {
            kind: RiscvIommuFaultKind::Stage2TranslationFault,
            detail: format!("GPA {gpa:#x} exceeds {bits}-bit {mode:?} range"),
        });
    }
    let top_level = mode.levels() - 1;
    let mut table_pa = (iohgatp & PPN_MASK) << 12;
    let mut level = top_level;
    loop {
        let shift = 12 + 9 * level;
        let idx_mask = if level == top_level { 0x7ff } else { 0x1ff };
        let vpn_i = (gpa >> shift) & idx_mask;
        let pte_pa = table_pa + vpn_i * 8;
        let pte = mem.read_u64_le(pte_pa).map_err(|detail| WalkFault {
            kind: RiscvIommuFaultKind::ExternalAbort,
            detail,
        })?;
        if (pte & PTE_V) == 0 {
            return Err(WalkFault {
                kind: RiscvIommuFaultKind::Stage2TranslationFault,
                detail: format!("G-stage PTE V=0 at level {level}"),
            });
        }
        let r = (pte & PTE_R) != 0;
        let w = (pte & PTE_W) != 0;
        let x = (pte & PTE_X) != 0;
        if (!r && w) || (pte & PTE_RESERVED_HIGH) != 0 {
            return Err(WalkFault {
                kind: RiscvIommuFaultKind::Stage2TranslationFault,
                detail: format!("G-stage PTE reserved encoding at level {level}"),
            });
        }
        let ppn = (pte >> 10) & PPN_MASK;
        if !r && !x {
            if (pte & (PTE_D | PTE_A | PTE_U)) != 0 || level == 0 {
                return Err(WalkFault {
                    kind: RiscvIommuFaultKind::Stage2TranslationFault,
                    detail: format!("invalid G-stage non-leaf PTE at level {level}"),
                });
            }
            table_pa = ppn << 12;
            level -= 1;
            continue;
        }
        if level > 0 && (ppn & ((1u64 << (9 * level)) - 1)) != 0 {
            return Err(WalkFault {
                kind: RiscvIommuFaultKind::Stage2TranslationFault,
                detail: format!("misaligned G-stage superpage at level {level}"),
            });
        }
        if (pte & PTE_U) == 0 {
            return Err(WalkFault {
                kind: RiscvIommuFaultKind::Stage2PermissionFault,
                detail: "G-stage leaf PTE requires U=1".to_string(),
            });
        }
        let perms = perms_from_pte(r, w, x, true);
        if !perms_allow(perms, kind) {
            return Err(WalkFault {
                kind: RiscvIommuFaultKind::Stage2PermissionFault,
                detail: format!("G-stage permission denied for {kind:?}"),
            });
        }
        let a = (pte & PTE_A) != 0;
        let mut d = (pte & PTE_D) != 0;
        if !a || (kind.is_write() && !d) {
            if !gade {
                return Err(WalkFault {
                    kind: RiscvIommuFaultKind::Stage2AccessFault,
                    detail: "G-stage PTE A/D bit clear with GADE=0".to_string(),
                });
            }
            let mut updated = pte | PTE_A;
            if kind.is_write() {
                updated |= PTE_D;
                d = true;
            }
            mem.write_u64_le(pte_pa, updated)
                .map_err(|detail| WalkFault {
                    kind: RiscvIommuFaultKind::ExternalAbort,
                    detail,
                })?;
        }
        let page_size = 1u64 << shift;
        let spa = (ppn << 12) | (gpa & (page_size - 1));
        return Ok(WalkStep {
            paddr: spa,
            page_size,
            perms,
            dirty: d,
        });
    }
}
