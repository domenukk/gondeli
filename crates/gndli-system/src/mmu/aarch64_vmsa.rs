//! Clean-room AArch64 VMSAv8-64 Stage-1 and Stage-2 translation unit.
//!
//! Supports `4 KiB`, `16 KiB`, and `64 KiB` granules, `TTBR0_EL1`/`TTBR1_EL1`/`VTTBR_EL2`,
//! `TCR_EL1` (`T0SZ`/`T1SZ`/`EPD0`/`EPD1`/`TG0`/`TG1`), `VTCR_EL2` (`T0SZ`/`TG0`/`SL0`),
//! hierarchical table controls (`NS`, `APTable`, `UXNTable`, `PXNTable`), leaf attributes
//! (`AF`, `AP[2:1]`, `PXN`, `UXN`, `NS`, `nG`), Stage-2 translation of **both** Stage-1
//! page-table walks and the final Stage-1 output IPA, and `TLBI` invalidation.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::mmu::{
    AddressTranslator, PhysMem, TranslateRequest, TranslationFault, TranslationFaultKind,
    TranslationPerms, TranslationResult,
};
use crate::trust::{AccessKind, SecurityState};

const DESC_VALID: u64 = 1 << 0;
const DESC_TABLE_OR_PAGE: u64 = 1 << 1;
const DESC_AF: u64 = 1 << 10;
const DESC_NG: u64 = 1 << 11;
const DESC_LEAF_NS: u64 = 1 << 5;
const DESC_ATTR_INDX_SHIFT: u32 = 2;
const DESC_ATTR_INDX_MASK: u64 = 0x7;
const DESC_SH_SHIFT: u32 = 8;
const DESC_SH_MASK: u64 = 0x3;
const DESC_PXN: u64 = 1 << 53;
const DESC_UXN: u64 = 1 << 54;
const DESC_PXN_TABLE: u64 = 1 << 59;
const DESC_UXN_TABLE: u64 = 1 << 60;
const DESC_NS_TABLE: u64 = 1 << 63;

const FSC_LEVEL_MASK: u8 = 0x3;
/// Fault-class prefix for AArch64 Translation faults (`0x04..=0x07`).
pub(crate) const FSC_TRANSLATION_BASE: u8 = 0x04;
/// Fault-class prefix for AArch64 Access Flag faults (`0x08..=0x0b`).
pub(crate) const FSC_ACCESS_FLAG_BASE: u8 = 0x08;
const FSC_PERMISSION_BASE: u8 = 0x0c;
const FSC_SYNC_EXT_ABORT: u8 = 0x10;
const FSC_SYNC_EXT_ABORT_PTW_BASE: u8 = 0x14;
/// Mask extracting the 4-bit fault-class prefix of a 6-bit AArch64 `DFSC`/`IFSC`.
pub(crate) const FSC_CLASS_MASK: u8 = 0x3c;
/// Fault-class prefix for AArch64 Permission faults (`0x0c..=0x0f`).
pub(crate) const FSC_CLASS_PERMISSION: u8 = FSC_PERMISSION_BASE;

const S1_PERM_R1: u8 = 1 << 0;
const S1_PERM_W1: u8 = 1 << 1;
const S1_PERM_X1: u8 = 1 << 2;
const S1_PERM_R0: u8 = 1 << 3;
const S1_PERM_W0: u8 = 1 << 4;
const S1_PERM_X0: u8 = 1 << 5;

/// Encode a [`TranslationFaultKind`] and lookup level into an AArch64 6-bit `DFSC`/`IFSC`.
#[must_use]
pub(crate) const fn a64_fault_fsc(kind: TranslationFaultKind, level: u8) -> u8 {
    let lvl = level & FSC_LEVEL_MASK;
    match kind {
        TranslationFaultKind::AddressSize => lvl,
        TranslationFaultKind::NonCanonical => FSC_TRANSLATION_BASE,
        TranslationFaultKind::TranslationLevel(l) => FSC_TRANSLATION_BASE | (l & FSC_LEVEL_MASK),
        TranslationFaultKind::AccessFlag => FSC_ACCESS_FLAG_BASE | lvl,
        TranslationFaultKind::PermissionDenied
        | TranslationFaultKind::SecurityViolation
        | TranslationFaultKind::PmpFault
        | TranslationFaultKind::Disabled => FSC_PERMISSION_BASE | lvl,
        TranslationFaultKind::ExternalAbort => FSC_SYNC_EXT_ABORT,
        TranslationFaultKind::ReservedBit
        | TranslationFaultKind::MisalignedSuperpage
        | TranslationFaultKind::Stage2Fault => FSC_TRANSLATION_BASE | lvl,
    }
}

/// Detailed VMSAv8-64 translation fault preserving Stage-2 `FSC`, `S1PTW`, and faulting IPA
/// without altering the public [`TranslationFault`] wire format.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct A64TranslateFault {
    pub(crate) fault: TranslationFault,
    pub(crate) fsc: u8,
    pub(crate) s1ptw: bool,
    pub(crate) fipa: Option<u64>,
}

impl A64TranslateFault {
    fn s1(fault: TranslationFault) -> Self {
        let fsc = a64_fault_fsc(fault.kind, fault.level);
        Self {
            fault,
            fsc,
            s1ptw: false,
            fipa: None,
        }
    }

    fn s2_walk(fault: TranslationFault, fipa: u64) -> Self {
        let fsc = match fault.kind {
            TranslationFaultKind::ExternalAbort => {
                FSC_SYNC_EXT_ABORT_PTW_BASE | (fault.level & FSC_LEVEL_MASK)
            }
            other => a64_fault_fsc(other, fault.level),
        };
        Self {
            fault,
            fsc,
            s1ptw: false,
            fipa: Some(fipa),
        }
    }

    fn s2_perm(vaddr: u64, fipa: u64, level: u8, s1ptw: bool, detail: String) -> Self {
        Self {
            fault: TranslationFault::s2(vaddr, TranslationFaultKind::Stage2Fault, level, detail),
            fsc: FSC_PERMISSION_BASE | (level & FSC_LEVEL_MASK),
            s1ptw,
            fipa: Some(fipa),
        }
    }
}

/// Detailed VMSAv8-64 `AT_*` translation outcome preserving Stage-1 memory attributes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct A64AtResult {
    pub(crate) paddr: u64,
    pub(crate) security: SecurityState,
    pub(crate) attr_indx: u8,
    pub(crate) sh: u8,
}

const fn s1_allows(mask: u8, kind: AccessKind, is_el0: bool) -> bool {
    let bit = match (kind, is_el0) {
        (AccessKind::Read | AccessKind::DmaRead, true) => S1_PERM_R0,
        (AccessKind::Read | AccessKind::DmaRead, false) => S1_PERM_R1,
        (AccessKind::Write | AccessKind::DmaWrite, true) => S1_PERM_W0,
        (AccessKind::Write | AccessKind::DmaWrite, false) => S1_PERM_W1,
        (AccessKind::Exec, true) => S1_PERM_X0,
        (AccessKind::Exec, false) => S1_PERM_X1,
    };
    (mask & bit) != 0
}

const fn s1_allows_with_pan(mask: u8, kind: AccessKind, priv_level: u8, pan: bool) -> bool {
    if pan
        && priv_level == 1
        && matches!(kind, AccessKind::Read | AccessKind::Write)
        && (mask & (S1_PERM_R0 | S1_PERM_W0)) != 0
    {
        return false;
    }
    s1_allows(mask, kind, priv_level == 0)
}

/// Supported VMSAv8-64 translation granule sizes.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum Granule {
    /// 4 KiB granule (`page_shift = 12`, `stride = 9`).
    #[default]
    Kb4,
    /// 16 KiB granule (`page_shift = 14`, `stride = 11`).
    Kb16,
    /// 64 KiB granule (`page_shift = 16`, `stride = 13`).
    Kb64,
}

impl Granule {
    /// Log2 of the leaf page size in bytes.
    #[must_use]
    pub const fn page_shift(self) -> u32 {
        match self {
            Self::Kb4 => 12,
            Self::Kb16 => 14,
            Self::Kb64 => 16,
        }
    }

    /// Number of VA index bits resolved per translation table level.
    #[must_use]
    pub const fn stride(self) -> u32 {
        self.page_shift() - 3
    }

    /// Leaf page size in bytes.
    #[must_use]
    pub const fn page_size(self) -> u64 {
        1u64 << self.page_shift()
    }

    /// Bit shift for a descriptor at translation level `level` (`0..=3`).
    #[must_use]
    pub const fn level_shift(self, level: u8) -> u32 {
        self.page_shift() + ((3 - level) as u32) * self.stride()
    }

    /// Block/page size mapped by a leaf at `level`.
    #[must_use]
    pub const fn level_size(self, level: u8) -> u64 {
        1u64 << self.level_shift(level)
    }

    /// Return `true` if block descriptors (`desc[1:0] == 0b01`) are architecturally legal at `level`.
    #[must_use]
    pub const fn allows_block(self, level: u8) -> bool {
        match self {
            Self::Kb4 => level == 1 || level == 2,
            Self::Kb16 | Self::Kb64 => level == 2,
        }
    }

    /// Compute Stage-1 initial lookup level for `txsz` (`va_bits = 64 - txsz`).
    #[must_use]
    pub const fn start_level(self, txsz: u8) -> Option<u8> {
        if txsz < 16 || txsz > 39 {
            return None;
        }
        let va_bits = 64 - txsz as u32;
        let ps = self.page_shift();
        let st = self.stride();
        let mut level = 3u8;
        loop {
            let resolved = ps + ((4 - level) as u32) * st;
            if va_bits <= resolved {
                return Some(level);
            }
            if level == 0 {
                return None;
            }
            level -= 1;
        }
    }

    /// Decode `TCR_EL1.TG0` (`[15:14]`).
    #[must_use]
    pub const fn from_tg0(tg0: u64) -> Option<Self> {
        match tg0 & 0b11 {
            0b00 => Some(Self::Kb4),
            0b01 => Some(Self::Kb64),
            0b10 => Some(Self::Kb16),
            _ => None,
        }
    }

    /// Decode `TCR_EL1.TG1` (`[31:30]`).
    #[must_use]
    pub const fn from_tg1(tg1: u64) -> Option<Self> {
        match tg1 & 0b11 {
            0b01 => Some(Self::Kb16),
            0b10 => Some(Self::Kb4),
            0b11 => Some(Self::Kb64),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct VmsaTlbEntry {
    va_base: u64,
    ipa_base: u64,
    pa_base: u64,
    page_size: u64,
    read_el1: bool,
    write_el1: bool,
    exec_el1: bool,
    read_el0: bool,
    write_el0: bool,
    exec_el0: bool,
    security: SecurityState,
    global: bool,
    asid: u16,
    vmid: u16,
    s1_perms: u8,
    s1_attr_indx: u8,
    s1_sh: u8,
    s1_level: u8,
    s2_level: u8,
    s2_applied: bool,
    s2_read: bool,
    s2_write: bool,
    s2_exec_el0: bool,
    s2_exec_el1: bool,
}

#[derive(Clone, Copy, Debug)]
struct S1Leaf {
    ipa_base: u64,
    page_size: u64,
    level: u8,
    read_el1: bool,
    write_el1: bool,
    exec_el1: bool,
    read_el0: bool,
    write_el0: bool,
    exec_el0: bool,
    security: SecurityState,
    global: bool,
    attr_indx: u8,
    sh: u8,
}

impl S1Leaf {
    const fn perm_mask(self) -> u8 {
        let mut m = 0u8;
        if self.read_el1 {
            m |= S1_PERM_R1;
        }
        if self.write_el1 {
            m |= S1_PERM_W1;
        }
        if self.exec_el1 {
            m |= S1_PERM_X1;
        }
        if self.read_el0 {
            m |= S1_PERM_R0;
        }
        if self.write_el0 {
            m |= S1_PERM_W0;
        }
        if self.exec_el0 {
            m |= S1_PERM_X0;
        }
        m
    }
}

#[derive(Clone, Copy, Debug)]
struct S2Leaf {
    pa_base: u64,
    page_size: u64,
    level: u8,
    read: bool,
    write: bool,
    exec_el0: bool,
    exec_el1: bool,
}

/// AArch64 VMSAv8-64 Stage-1 + Stage-2 MMU (also reused by [`crate::SmmuV3`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Aarch64Vmsa {
    /// Stage-1 enable (`SCTLR_EL1.M`).
    pub s1_enabled: bool,
    /// Stage-2 enable (`HCR_EL2.VM`).
    pub s2_enabled: bool,
    /// `TTBR0_EL1` (ASID in bits `63:48`, BADDR in `47:1`).
    pub ttbr0_el1: u64,
    /// `TTBR1_EL1` (ASID in bits `63:48`, BADDR in `47:1`).
    pub ttbr1_el1: u64,
    /// `TCR_EL1` (`T0SZ[5:0]`, `EPD0[7]`, `TG0[15:14]`, `T1SZ[21:16]`, `EPD1[23]`, `TG1[31:30]`).
    pub tcr_el1: u64,
    /// `VTTBR_EL2` (VMID in bits `63:48`, BADDR in `47:1`).
    pub vttbr_el2: u64,
    /// `VTCR_EL2` (`T0SZ[5:0]`, `SL0[7:6]`, `TG0[15:14]`).
    pub vtcr_el2: u64,
    /// Active Stage-1 ASID (overrides `TTBR0[63:48]` if explicitly configured, or kept in sync).
    pub asid: u16,
    /// Active Stage-2 VMID.
    pub vmid: u16,
    /// Enforce Access Flag (`AF=0` triggers [`TranslationFaultKind::AccessFlag`]).
    pub check_af: bool,
    /// Enforce Privileged Access Never (`PSTATE.PAN`) on Stage-1 EL1 data reads and writes.
    pub pan: bool,
    /// Combined TLB cache keyed by `(caller_security, vmid, is_global, asid, va_base >> 12)`.
    tlb: BTreeMap<(SecurityState, u16, bool, u16, u64), VmsaTlbEntry>,
}

impl Default for Aarch64Vmsa {
    fn default() -> Self {
        Self::new()
    }
}

impl Aarch64Vmsa {
    /// Construct a disabled VMSAv8-64 translator with `4 KiB` default granule (`T0SZ = T1SZ = 16`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            s1_enabled: false,
            s2_enabled: false,
            ttbr0_el1: 0,
            ttbr1_el1: 0,
            tcr_el1: encode_tcr_el1(16, Granule::Kb4, 16, Granule::Kb4),
            vttbr_el2: 0,
            vtcr_el2: encode_vtcr_el2(16, Granule::Kb4, 2),
            asid: 0,
            vmid: 0,
            check_af: true,
            pan: false,
            tlb: BTreeMap::new(),
        }
    }

    /// Configure Stage-1 with `ttbr0`, `t0sz`, and `granule` (enabling `s1_enabled`, disabling `TTBR1`).
    pub fn configure_stage1(&mut self, ttbr0: u64, t0sz: u8, granule: Granule) {
        self.s1_enabled = true;
        self.ttbr0_el1 = ttbr0;
        self.asid = (ttbr0 >> 48) as u16;
        self.tcr_el1 = encode_tcr_el1(t0sz, granule, 16, granule) | (1 << 23); // EPD1=1
        self.tlb.clear();
    }

    /// Configure Stage-2 with `vttbr`, `t0sz`, `granule`, and `sl0` (enabling `s2_enabled`).
    pub fn configure_stage2(&mut self, vttbr: u64, t0sz: u8, granule: Granule, sl0: u8) {
        self.s2_enabled = true;
        self.vttbr_el2 = vttbr;
        self.vmid = (vttbr >> 48) as u16;
        self.vtcr_el2 = encode_vtcr_el2(t0sz, granule, sl0);
        self.tlb.clear();
    }

    /// Invalidate all TLB entries (`TLBI ALLE*`).
    pub fn tlbi_all(&mut self) {
        self.tlb.clear();
    }

    /// Invalidate all TLB entries whose caller security state satisfies `predicate`.
    pub(crate) fn tlbi_matching_security(
        &mut self,
        mut predicate: impl FnMut(SecurityState) -> bool,
    ) {
        self.tlb.retain(|&(sec, _, _, _, _), _| !predicate(sec));
    }

    /// Invalidate all TLB entries matching virtual address `va` (including global).
    pub fn tlbi_va(&mut self, va: u64) {
        let _span = self.tlbi_va_span(va);
    }

    /// Invalidate all TLB entries matching `va` (including global) and return the largest evicted
    /// `(va_base, page_size)` span so callers can flush all sibling 4 KiB sub-pages of a block or
    /// non-4 KiB granule entry.
    pub fn tlbi_va_span(&mut self, va: u64) -> Option<(u64, u64)> {
        let mut evicted: Option<(u64, u64)> = None;
        self.tlb.retain(|_, e| {
            if va >= e.va_base && va - e.va_base < e.page_size {
                if evicted.is_none_or(|(_, sz)| e.page_size > sz) {
                    evicted = Some((e.va_base, e.page_size));
                }
                false
            } else {
                true
            }
        });
        evicted
    }

    /// Invalidate non-global TLB entries matching `asid` in the active VMID.
    pub fn tlbi_asid(&mut self, asid: u16) {
        let vmid = self.vmid;
        self.tlb
            .retain(|_, e| e.global || e.vmid != vmid || e.asid != asid);
    }

    /// Invalidate all TLB entries belonging to `vmid` (`TLBI VMALLS12E1`).
    pub fn tlbi_vmid(&mut self, vmid: u16) {
        self.tlb.retain(|_, e| e.vmid != vmid);
    }

    /// Invalidate all Stage-2-dependent TLB entries.
    pub fn tlbi_s2_all(&mut self) {
        self.tlb.clear();
    }

    /// Return the current TLB entry count.
    #[must_use]
    pub fn tlb_len(&self) -> usize {
        self.tlb.len()
    }

    fn walk_stage1(
        &self,
        req: TranslateRequest,
        use_s2: bool,
        mem: &mut dyn PhysMem,
    ) -> Result<S1Leaf, A64TranslateFault> {
        let select_upper = (req.vaddr >> 55) & 1 != 0;
        let (ttbr, txsz, epd, granule) = if select_upper {
            let t1sz = ((self.tcr_el1 >> 16) & 0x3f) as u8;
            let epd1 = ((self.tcr_el1 >> 23) & 1) != 0;
            let tg1 = Granule::from_tg1(self.tcr_el1 >> 30).ok_or_else(|| {
                A64TranslateFault::s1(TranslationFault::s1(
                    req.vaddr,
                    TranslationFaultKind::AddressSize,
                    0,
                    "invalid TG1",
                ))
            })?;
            (self.ttbr1_el1, t1sz, epd1, tg1)
        } else {
            let t0sz = (self.tcr_el1 & 0x3f) as u8;
            let epd0 = ((self.tcr_el1 >> 7) & 1) != 0;
            let tg0 = Granule::from_tg0(self.tcr_el1 >> 14).ok_or_else(|| {
                A64TranslateFault::s1(TranslationFault::s1(
                    req.vaddr,
                    TranslationFaultKind::AddressSize,
                    0,
                    "invalid TG0",
                ))
            })?;
            (self.ttbr0_el1, t0sz, epd0, tg0)
        };
        let start_level = granule.start_level(txsz).ok_or_else(|| {
            A64TranslateFault::s1(TranslationFault::s1(
                req.vaddr,
                TranslationFaultKind::AddressSize,
                0,
                format!("invalid TxSZ={txsz}"),
            ))
        })?;
        let va_bits = 64 - u32::from(txsz);
        let tbi = if select_upper {
            ((self.tcr_el1 >> 38) & 1) != 0
        } else {
            ((self.tcr_el1 >> 37) & 1) != 0
        };
        let eff_va = if tbi {
            if select_upper {
                req.vaddr | 0xff00_0000_0000_0000
            } else {
                req.vaddr & 0x00ff_ffff_ffff_ffff
            }
        } else {
            req.vaddr
        };
        let top_mask = !0u64 << va_bits;
        let top = eff_va & top_mask;
        if (!select_upper && top != 0) || (select_upper && top != top_mask) {
            return Err(A64TranslateFault::s1(TranslationFault::s1(
                req.vaddr,
                TranslationFaultKind::NonCanonical,
                0,
                format!(
                    "VA outside TTBR{} range (TxSZ={txsz})",
                    u8::from(select_upper)
                ),
            )));
        }
        if epd {
            return Err(A64TranslateFault::s1(TranslationFault::s1(
                req.vaddr,
                TranslationFaultKind::TranslationLevel(0),
                0,
                "TTBR walk disabled via EPD",
            )));
        }

        let oa_mask = 0x0000_ffff_ffff_f000u64 & !(granule.page_size() - 1);
        let mut table_ipa = ttbr & oa_mask;
        let mut ap_table: u8 = 0;
        let mut uxn_table = false;
        let mut pxn_table = false;
        let mut ns_table = req.security == SecurityState::NonSecure;

        let stride_mask = (1u64 << granule.stride()) - 1;
        let mut level = start_level;
        loop {
            let shift = granule.level_shift(level);
            let idx = if level == start_level {
                let first_bits = va_bits.saturating_sub(shift);
                let first_mask = (1u64 << first_bits) - 1;
                (req.vaddr >> shift) & first_mask
            } else {
                (req.vaddr >> shift) & stride_mask
            };
            let desc_ipa = table_ipa.checked_add(idx * 8).ok_or_else(|| {
                A64TranslateFault::s1(TranslationFault::s1(
                    req.vaddr,
                    TranslationFaultKind::AddressSize,
                    level,
                    "S1 descriptor IPA overflow",
                ))
            })?;
            let desc_pa = if use_s2 {
                let s2 = self
                    .walk_stage2(desc_ipa, req.vaddr, mem)
                    .map_err(|mut f| {
                        f.fault.kind = TranslationFaultKind::Stage2Fault;
                        f.fault.detail = format!(
                            "S2 fault translating S1 table IPA {desc_ipa:#x}: {}",
                            f.fault.detail
                        );
                        f.s1ptw = true;
                        f.fipa = Some(desc_ipa);
                        f
                    })?;
                if !s2.read {
                    return Err(A64TranslateFault::s2_perm(
                        req.vaddr,
                        desc_ipa,
                        s2.level,
                        true,
                        format!("S2 permission denied reading S1 table IPA {desc_ipa:#x}"),
                    ));
                }
                s2.pa_base | (desc_ipa & (s2.page_size - 1))
            } else {
                desc_ipa
            };
            let desc = mem.read_u64_le(desc_pa).map_err(|e| {
                A64TranslateFault::s1(TranslationFault::s1(
                    req.vaddr,
                    TranslationFaultKind::ExternalAbort,
                    level,
                    e,
                ))
            })?;
            if (desc & DESC_VALID) == 0 {
                return Err(A64TranslateFault::s1(TranslationFault::s1(
                    req.vaddr,
                    TranslationFaultKind::TranslationLevel(level),
                    level,
                    format!("invalid S1 descriptor at level {level}"),
                )));
            }
            let bit1 = (desc & DESC_TABLE_OR_PAGE) != 0;
            if level < 3 && bit1 {
                // Table descriptor: accumulate hierarchical restrictions.
                ns_table |= (desc & DESC_NS_TABLE) != 0;
                ap_table |= ((desc >> 61) & 0b11) as u8;
                uxn_table |= (desc & DESC_UXN_TABLE) != 0;
                pxn_table |= (desc & DESC_PXN_TABLE) != 0;
                table_ipa = desc & oa_mask;
                level += 1;
                continue;
            }
            if level < 3 && !granule.allows_block(level) {
                return Err(A64TranslateFault::s1(TranslationFault::s1(
                    req.vaddr,
                    TranslationFaultKind::TranslationLevel(level),
                    level,
                    format!("block descriptor not permitted at level {level} for {granule:?}"),
                )));
            }
            if level == 3 && !bit1 {
                return Err(A64TranslateFault::s1(TranslationFault::s1(
                    req.vaddr,
                    TranslationFaultKind::TranslationLevel(3),
                    3,
                    "reserved level-3 descriptor (bit 1 clear)",
                )));
            }
            if self.check_af && (desc & DESC_AF) == 0 {
                return Err(A64TranslateFault::s1(TranslationFault::s1(
                    req.vaddr,
                    TranslationFaultKind::AccessFlag,
                    level,
                    "S1 access flag (AF) clear",
                )));
            }

            let page_size = granule.level_size(level);
            let ipa_base = (desc & 0x0000_ffff_ffff_f000) & !(page_size - 1);
            let ap = ((desc >> 6) & 0b11) as u8;
            let (r1, mut w1, mut r0, mut w0) = match ap {
                0b00 => (true, true, false, false),
                0b01 => (true, true, true, true),
                0b10 => (true, false, false, false),
                0b11 => (true, false, true, false),
                _ => (false, false, false, false),
            };
            if (ap_table & 0b01) != 0 {
                r0 = false;
                w0 = false;
            }
            if (ap_table & 0b10) != 0 {
                w1 = false;
                w0 = false;
            }
            // Per ARMv8-A VMSAv8-64 (D8.4.4), any EL1&0 page writable at EL0 is implicitly PXN.
            let pxn = pxn_table || (desc & DESC_PXN) != 0 || w0;
            let uxn = uxn_table || (desc & DESC_UXN) != 0;
            let leaf_ns = (desc & DESC_LEAF_NS) != 0;
            let security = if ns_table || leaf_ns {
                SecurityState::NonSecure
            } else {
                req.security
            };
            return Ok(S1Leaf {
                ipa_base,
                page_size,
                level,
                read_el1: r1,
                write_el1: w1,
                exec_el1: !pxn,
                read_el0: r0,
                write_el0: w0,
                exec_el0: !uxn,
                security,
                global: (desc & DESC_NG) == 0,
                attr_indx: ((desc >> DESC_ATTR_INDX_SHIFT) & DESC_ATTR_INDX_MASK) as u8,
                sh: ((desc >> DESC_SH_SHIFT) & DESC_SH_MASK) as u8,
            });
        }
    }

    fn walk_stage2(
        &self,
        ipa: u64,
        orig_va: u64,
        mem: &mut dyn PhysMem,
    ) -> Result<S2Leaf, A64TranslateFault> {
        let s2_err = |kind, level, detail: String| {
            A64TranslateFault::s2_walk(TranslationFault::s2(orig_va, kind, level, detail), ipa)
        };
        let t0sz = (self.vtcr_el2 & 0x3f) as u8;
        let sl0 = ((self.vtcr_el2 >> 6) & 0b11) as u8;
        let granule = Granule::from_tg0(self.vtcr_el2 >> 14).ok_or_else(|| {
            s2_err(
                TranslationFaultKind::AddressSize,
                0,
                "invalid S2 TG0".into(),
            )
        })?;
        if !(16..=39).contains(&t0sz) {
            return Err(s2_err(
                TranslationFaultKind::AddressSize,
                0,
                format!("invalid S2 T0SZ={t0sz}"),
            ));
        }
        let ipa_bits = 64 - u32::from(t0sz);
        if (ipa >> ipa_bits) != 0 {
            return Err(s2_err(
                TranslationFaultKind::AddressSize,
                0,
                format!("IPA {ipa:#x} exceeds {ipa_bits}-bit Stage-2 range"),
            ));
        }
        let start_level = match (granule, sl0) {
            (Granule::Kb4, 0) => 2,
            (Granule::Kb4, 1) => 1,
            (Granule::Kb4, 2) => 0,
            (Granule::Kb16 | Granule::Kb64, 0) => 3,
            (Granule::Kb16 | Granule::Kb64, 1) => 2,
            (Granule::Kb16 | Granule::Kb64, 2) => 1,
            _ => {
                return Err(s2_err(
                    TranslationFaultKind::AddressSize,
                    0,
                    format!("invalid VTCR_EL2 SL0={sl0} for {granule:?}"),
                ));
            }
        };

        let start_shift = granule.level_shift(start_level);
        if ipa_bits <= start_shift || ipa_bits - start_shift > granule.stride() + 4 {
            return Err(s2_err(
                TranslationFaultKind::AddressSize,
                0,
                format!(
                    "incompatible S2 (T0SZ={t0sz}, SL0={sl0}) for {granule:?}: ipa_bits={ipa_bits}, start_shift={start_shift}"
                ),
            ));
        }

        let oa_mask = 0x0000_ffff_ffff_f000u64 & !(granule.page_size() - 1);
        let stride_mask = (1u64 << granule.stride()) - 1;
        let mut table_pa = self.vttbr_el2 & oa_mask;
        let mut level = start_level;
        loop {
            let shift = granule.level_shift(level);
            let idx = if level == start_level {
                let first_bits = ipa_bits - shift;
                let first_mask = (1u64 << first_bits) - 1;
                (ipa >> shift) & first_mask
            } else {
                (ipa >> shift) & stride_mask
            };
            let desc_pa = table_pa.checked_add(idx * 8).ok_or_else(|| {
                s2_err(
                    TranslationFaultKind::AddressSize,
                    level,
                    "S2 descriptor PA overflow".into(),
                )
            })?;
            let desc = mem
                .read_u64_le(desc_pa)
                .map_err(|e| s2_err(TranslationFaultKind::ExternalAbort, level, e))?;
            if (desc & DESC_VALID) == 0 {
                return Err(s2_err(
                    TranslationFaultKind::Stage2Fault,
                    level,
                    format!("invalid S2 descriptor at level {level} for IPA {ipa:#x}"),
                ));
            }
            let bit1 = (desc & DESC_TABLE_OR_PAGE) != 0;
            if level < 3 && bit1 {
                table_pa = desc & oa_mask;
                level += 1;
                continue;
            }
            if level < 3 && !granule.allows_block(level) {
                return Err(s2_err(
                    TranslationFaultKind::Stage2Fault,
                    level,
                    format!("S2 block descriptor illegal at level {level}"),
                ));
            }
            if level == 3 && !bit1 {
                return Err(s2_err(
                    TranslationFaultKind::Stage2Fault,
                    3,
                    "reserved S2 level-3 descriptor".into(),
                ));
            }
            if self.check_af && (desc & DESC_AF) == 0 {
                return Err(s2_err(
                    TranslationFaultKind::AccessFlag,
                    level,
                    "S2 access flag (AF) clear".into(),
                ));
            }
            let page_size = granule.level_size(level);
            let pa_base = (desc & 0x0000_ffff_ffff_f000) & !(page_size - 1);
            let s2ap = ((desc >> 6) & 0b11) as u8;
            let xn = ((desc >> 53) & 0b11) as u8;
            let (exec_el0, exec_el1) = match xn {
                0b00 => (true, true),
                0b01 => (true, false),
                0b10 => (false, false),
                0b11 => (false, true),
                _ => (false, false),
            };
            return Ok(S2Leaf {
                pa_base,
                page_size,
                level,
                read: (s2ap & 0b01) != 0,
                write: (s2ap & 0b10) != 0,
                exec_el0,
                exec_el1,
            });
        }
    }

    fn check_entry_perms(
        req: TranslateRequest,
        e: &VmsaTlbEntry,
        enforce_pan: bool,
    ) -> Result<TranslationResult, A64TranslateFault> {
        let is_el0 = req.priv_level == 0;
        // Stage-1 permission faults take priority over Stage-2 permission faults (ARMv8-A D8.11).
        if !s1_allows_with_pan(e.s1_perms, req.kind, req.priv_level, enforce_pan) {
            return Err(A64TranslateFault::s1(TranslationFault::s1(
                req.vaddr,
                TranslationFaultKind::PermissionDenied,
                e.s1_level,
                format!(
                    "VMSA permission denied for {:?} at EL{}",
                    req.kind, req.priv_level
                ),
            )));
        }
        let s2_ok = match (req.kind, is_el0) {
            (AccessKind::Read | AccessKind::DmaRead, _) => e.s2_read,
            (AccessKind::Write | AccessKind::DmaWrite, _) => e.s2_write,
            (AccessKind::Exec, true) => e.s2_exec_el0,
            (AccessKind::Exec, false) => e.s2_exec_el1,
        };
        if !s2_ok {
            let ipa = e.ipa_base | (req.vaddr & (e.page_size - 1));
            return Err(A64TranslateFault::s2_perm(
                req.vaddr,
                ipa,
                e.s2_level,
                false,
                format!("S2 permission denied for {:?} (cached)", req.kind),
            ));
        }
        let mut perms = TranslationPerms::empty();
        if e.read_el1 || e.read_el0 {
            perms |= TranslationPerms::READ;
        }
        if e.write_el1 || e.write_el0 {
            perms |= TranslationPerms::WRITE;
        }
        if e.exec_el1 || e.exec_el0 {
            perms |= TranslationPerms::EXEC;
        }
        if e.read_el0 || e.write_el0 || e.exec_el0 {
            perms |= TranslationPerms::USER;
        }
        if e.global {
            perms |= TranslationPerms::GLOBAL;
        }
        Ok(TranslationResult {
            paddr: e.pa_base | (req.vaddr & (e.page_size - 1)),
            perms,
            security: e.security,
            page_size: e.page_size,
            global: e.global,
        })
    }

    fn lookup_tlb(&self, va: u64, security: SecurityState, use_s2: bool) -> Option<VmsaTlbEntry> {
        let vmid = if use_s2 { self.vmid } else { 0 };
        let shifts = [12u32, 14, 16, 21, 25, 29, 30];
        for (is_global, asid_key) in [(false, self.asid), (true, 0)] {
            for shift in shifts {
                let base_vpn = (va & !((1u64 << shift) - 1)) >> 12;
                if let Some(&entry) = self
                    .tlb
                    .get(&(security, vmid, is_global, asid_key, base_vpn))
                    && entry.page_size == (1u64 << shift)
                    && entry.s2_applied == use_s2
                {
                    return Some(entry);
                }
            }
        }
        None
    }

    /// Translate `req` for `AT_*`, returning Stage-1 `AttrIndx`/`SH` alongside the resolved PA.
    pub(crate) fn translate_at(
        &mut self,
        req: TranslateRequest,
        mem: &mut dyn PhysMem,
    ) -> Result<A64AtResult, A64TranslateFault> {
        let res = self.translate_detailed(req, mem)?;
        let use_s2 = self.s2_enabled && req.priv_level < 2;
        let (attr_indx, sh) = self
            .lookup_tlb(req.vaddr, req.security, use_s2)
            .map_or((0, 0), |e| (e.s1_attr_indx, e.s1_sh));
        Ok(A64AtResult {
            paddr: res.paddr,
            security: res.security,
            attr_indx,
            sh,
        })
    }

    /// Translate `req`, returning full Stage-2 syndrome metadata (`fsc`, `s1ptw`, `fipa`) on fault.
    pub(crate) fn translate_detailed(
        &mut self,
        req: TranslateRequest,
        mem: &mut dyn PhysMem,
    ) -> Result<TranslationResult, A64TranslateFault> {
        // Stage-2 translation governs EL1&0 only; EL2 and EL3 accesses bypass Stage-2.
        let use_s2 = self.s2_enabled && req.priv_level < 2;
        let enforce_pan = self.pan && self.s1_enabled;
        if !self.s1_enabled && !use_s2 {
            return Ok(TranslationResult {
                paddr: req.vaddr,
                perms: TranslationPerms::READ
                    | TranslationPerms::WRITE
                    | TranslationPerms::EXEC
                    | TranslationPerms::USER,
                security: req.security,
                page_size: 4096,
                global: true,
            });
        }

        if let Some(cached) = self.lookup_tlb(req.vaddr, req.security, use_s2) {
            return Self::check_entry_perms(req, &cached, enforce_pan);
        }

        let s1 = if self.s1_enabled {
            self.walk_stage1(req, use_s2, mem)?
        } else {
            S1Leaf {
                ipa_base: req.vaddr & !0xfff,
                page_size: 1u64 << 48,
                level: 3,
                read_el1: true,
                write_el1: true,
                exec_el1: true,
                read_el0: true,
                write_el0: true,
                exec_el0: true,
                security: req.security,
                global: true,
                attr_indx: 0,
                sh: 0,
            }
        };

        let s1_perms = s1.perm_mask();
        if !s1_allows_with_pan(s1_perms, req.kind, req.priv_level, enforce_pan) {
            return Err(A64TranslateFault::s1(TranslationFault::s1(
                req.vaddr,
                TranslationFaultKind::PermissionDenied,
                s1.level,
                format!(
                    "VMSA permission denied for {:?} at EL{}",
                    req.kind, req.priv_level
                ),
            )));
        }

        let ipa = if self.s1_enabled {
            s1.ipa_base | (req.vaddr & (s1.page_size - 1))
        } else {
            req.vaddr
        };

        let entry = if use_s2 {
            let s2 = self.walk_stage2(ipa, req.vaddr, mem)?;
            let page_size = s1.page_size.min(s2.page_size);
            let va_base = req.vaddr & !(page_size - 1);
            let ipa_base = ipa & !(page_size - 1);
            let pa_full = s2.pa_base | (ipa & (s2.page_size - 1));
            let pa_base = pa_full & !(page_size - 1);
            let s2_ok = match (req.kind, req.priv_level == 0) {
                (AccessKind::Read | AccessKind::DmaRead, _) => s2.read,
                (AccessKind::Write | AccessKind::DmaWrite, _) => s2.write,
                (AccessKind::Exec, true) => s2.exec_el0,
                (AccessKind::Exec, false) => s2.exec_el1,
            };
            if !s2_ok {
                return Err(A64TranslateFault::s2_perm(
                    req.vaddr,
                    ipa,
                    s2.level,
                    false,
                    format!("S2 permission denied for {:?} on IPA {ipa:#x}", req.kind),
                ));
            }
            VmsaTlbEntry {
                va_base,
                ipa_base,
                pa_base,
                page_size,
                read_el1: s1.read_el1 && s2.read,
                write_el1: s1.write_el1 && s2.write,
                exec_el1: s1.exec_el1 && s2.exec_el1,
                read_el0: s1.read_el0 && s2.read,
                write_el0: s1.write_el0 && s2.write,
                exec_el0: s1.exec_el0 && s2.exec_el0,
                security: s1.security,
                global: s1.global,
                asid: if s1.global { 0 } else { self.asid },
                vmid: self.vmid,
                s1_perms,
                s1_attr_indx: s1.attr_indx,
                s1_sh: s1.sh,
                s1_level: s1.level,
                s2_level: s2.level,
                s2_applied: true,
                s2_read: s2.read,
                s2_write: s2.write,
                s2_exec_el0: s2.exec_el0,
                s2_exec_el1: s2.exec_el1,
            }
        } else {
            VmsaTlbEntry {
                va_base: req.vaddr & !(s1.page_size - 1),
                ipa_base: s1.ipa_base,
                pa_base: s1.ipa_base,
                page_size: s1.page_size,
                read_el1: s1.read_el1,
                write_el1: s1.write_el1,
                exec_el1: s1.exec_el1,
                read_el0: s1.read_el0,
                write_el0: s1.write_el0,
                exec_el0: s1.exec_el0,
                security: s1.security,
                global: s1.global,
                asid: if s1.global { 0 } else { self.asid },
                vmid: 0,
                s1_perms,
                s1_attr_indx: s1.attr_indx,
                s1_sh: s1.sh,
                s1_level: s1.level,
                s2_level: 0,
                s2_applied: false,
                s2_read: true,
                s2_write: true,
                s2_exec_el0: true,
                s2_exec_el1: true,
            }
        };

        let result = Self::check_entry_perms(req, &entry, enforce_pan)?;
        let _prev = self.tlb.insert(
            (
                req.security,
                entry.vmid,
                entry.global,
                entry.asid,
                entry.va_base >> 12,
            ),
            entry,
        );
        Ok(result)
    }
}

impl AddressTranslator for Aarch64Vmsa {
    fn translate(
        &mut self,
        req: TranslateRequest,
        mem: &mut dyn PhysMem,
    ) -> Result<TranslationResult, TranslationFault> {
        self.translate_detailed(req, mem).map_err(|f| f.fault)
    }

    fn invalidate_va(&mut self, vpn: gndli_core::AlignedVpn) {
        self.tlbi_va(vpn.as_va());
    }

    fn invalidate_all(&mut self) {
        self.tlbi_all();
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Architectural
    }

    fn snapshot(&self) -> Result<Vec<u8>, String> {
        postcard::to_allocvec(self).map_err(|e| e.to_string())
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), String> {
        *self = postcard::from_bytes(data).map_err(|e| e.to_string())?;
        Ok(())
    }
}

/// Encode `TCR_EL1` `T0SZ`, `TG0`, `T1SZ`, and `TG1` fields.
#[must_use]
pub const fn encode_tcr_el1(t0sz: u8, tg0: Granule, t1sz: u8, tg1: Granule) -> u64 {
    let tg0_bits: u64 = match tg0 {
        Granule::Kb4 => 0b00,
        Granule::Kb64 => 0b01,
        Granule::Kb16 => 0b10,
    };
    let tg1_bits: u64 = match tg1 {
        Granule::Kb16 => 0b01,
        Granule::Kb4 => 0b10,
        Granule::Kb64 => 0b11,
    };
    (t0sz as u64 & 0x3f) | (tg0_bits << 14) | ((t1sz as u64 & 0x3f) << 16) | (tg1_bits << 30)
}

/// Encode `VTCR_EL2` `T0SZ`, `TG0`, and `SL0` fields.
#[must_use]
pub const fn encode_vtcr_el2(t0sz: u8, tg0: Granule, sl0: u8) -> u64 {
    let tg0_bits: u64 = match tg0 {
        Granule::Kb4 => 0b00,
        Granule::Kb64 => 0b01,
        Granule::Kb16 => 0b10,
    };
    (t0sz as u64 & 0x3f) | ((sl0 as u64 & 0b11) << 6) | (tg0_bits << 14)
}
