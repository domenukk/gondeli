//! Clean-room AArch64 VMSAv8-64 Stage-1 and Stage-2 translation unit.
//!
//! Supports `4 KiB`, `16 KiB`, and `64 KiB` granules, `TTBR0_EL1`/`TTBR1_EL1`/`VTTBR_EL2`,
//! `TCR_EL1` (`T0SZ`/`T1SZ`/`EPD0`/`EPD1`/`TG0`/`TG1`), `VTCR_EL2` (`T0SZ`/`TG0`/`SL0`),
//! hierarchical table controls (`NS`, `APTable`, `UXNTable`, `PXNTable`), leaf attributes
//! (`AF`, `AP[2:1]`, `PXN`, `UXN`, `NS`, `nG`), Stage-2 translation of **both** Stage-1
//! page-table walks and the final Stage-1 output IPA, and `TLBI` invalidation.

#![forbid(unsafe_code)]

mod perm_indirection;
mod types;

use std::collections::BTreeMap;

use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

pub use perm_indirection::{A64PermIndexLayout, A64Stage1PermIndirection, Stage1PermEntry};
pub(crate) use types::{
    A64AtResult, A64TranslateFault, FSC_ACCESS_FLAG_BASE, FSC_CLASS_MASK, FSC_CLASS_PERMISSION,
    FSC_TRANSLATION_BASE,
};
pub use types::{Granule, encode_tcr_el1, encode_vtcr_el2};

use crate::mmu::fast_tlb::{FastTlbCache, a64_fast_ctx};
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

const S1_PERM_R1: u8 = 1 << 0;
const S1_PERM_W1: u8 = 1 << 1;
const S1_PERM_X1: u8 = 1 << 2;
const S1_PERM_R0: u8 = 1 << 3;
const S1_PERM_W0: u8 = 1 << 4;
const S1_PERM_X0: u8 = 1 << 5;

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
    /// Optional 16-entry Stage-1 permission indirection table (ARMv8.9 `FEAT_PIE` or custom
    /// `{UXN, PXN, AP[2:1]}` table). When `None`, legacy VMSAv8 `AP[2:1]`/`PXN`/`UXN` rules apply.
    pub stage1_perm_indirection: Option<A64Stage1PermIndirection>,
    /// Combined TLB cache keyed by `(caller_security, vmid, is_global, asid, va_base >> 12)`.
    tlb: BTreeMap<(SecurityState, u16, bool, u16, u64), VmsaTlbEntry>,
    #[serde(skip)]
    fast_tlb: FastTlbCache<VmsaTlbEntry>,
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
            stage1_perm_indirection: None,
            tlb: BTreeMap::new(),
            fast_tlb: FastTlbCache::new(),
        }
    }

    /// Configure Stage-1 with `ttbr0`, `t0sz`, and `granule` (enabling `s1_enabled`, disabling `TTBR1`).
    pub fn configure_stage1(&mut self, ttbr0: u64, t0sz: u8, granule: Granule) {
        self.s1_enabled = true;
        self.ttbr0_el1 = ttbr0;
        self.asid = (ttbr0 >> 48) as u16;
        self.tcr_el1 = encode_tcr_el1(t0sz, granule, 16, granule) | (1 << 23); // EPD1=1
        self.tlbi_all();
    }

    /// Configure Stage-2 with `vttbr`, `t0sz`, `granule`, and `sl0` (enabling `s2_enabled`).
    pub fn configure_stage2(&mut self, vttbr: u64, t0sz: u8, granule: Granule, sl0: u8) {
        self.s2_enabled = true;
        self.vttbr_el2 = vttbr;
        self.vmid = (vttbr >> 48) as u16;
        self.vtcr_el2 = encode_vtcr_el2(t0sz, granule, sl0);
        self.tlbi_all();
    }

    /// Invalidate all TLB entries (`TLBI ALLE*`).
    pub fn tlbi_all(&mut self) {
        self.tlb.clear();
        self.fast_tlb.clear_all();
    }

    /// Invalidate all TLB entries whose caller security state satisfies `predicate`.
    pub(crate) fn tlbi_matching_security(
        &mut self,
        mut predicate: impl FnMut(SecurityState) -> bool,
    ) {
        self.tlb.retain(|&(sec, _, _, _, _), _| !predicate(sec));
        self.fast_tlb.clear_all();
        if !self.tlb.is_empty() {
            self.fast_tlb.mark_incomplete();
        }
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
        self.fast_tlb.invalidate_va(va);
        evicted
    }

    /// Invalidate non-global TLB entries matching `asid` in the active VMID.
    pub fn tlbi_asid(&mut self, asid: u16) {
        let vmid = self.vmid;
        // Stage-1-only entries are tagged `vmid == 0` even while VTTBR_EL2 holds a nonzero VMID
        // (HCR_EL2.VM == 0), so only Stage-2-applied entries are scoped by VMID.
        self.tlb
            .retain(|_, e| e.global || (e.s2_applied && e.vmid != vmid) || e.asid != asid);
        self.fast_tlb
            .retain(|e| e.global || (e.s2_applied && e.vmid != vmid) || e.asid != asid);
    }

    /// Invalidate entries matching `va` that are either global or tagged with `asid` in the active
    /// VMID (`TLBI VAE1*`/`VALE1*`), returning the largest evicted `(va_base, page_size)` span.
    pub fn tlbi_va_asid_span(&mut self, va: u64, asid: u16) -> Option<(u64, u64)> {
        let vmid = self.vmid;
        let mut evicted: Option<(u64, u64)> = None;
        self.tlb.retain(|_, e| {
            let matches_va = va >= e.va_base && va - e.va_base < e.page_size;
            let matches_ctx = (!e.s2_applied || e.vmid == vmid) && (e.global || e.asid == asid);
            if matches_va && matches_ctx {
                if evicted.is_none_or(|(_, sz)| e.page_size > sz) {
                    evicted = Some((e.va_base, e.page_size));
                }
                false
            } else {
                true
            }
        });
        self.fast_tlb.retain(|e| {
            let matches_va = va >= e.va_base && va - e.va_base < e.page_size;
            let matches_ctx = (!e.s2_applied || e.vmid == vmid) && (e.global || e.asid == asid);
            !(matches_va && matches_ctx)
        });
        evicted
    }

    /// Invalidate all TLB entries belonging to `vmid` (`TLBI VMALLS12E1`).
    pub fn tlbi_vmid(&mut self, vmid: u16) {
        self.tlb.retain(|_, e| e.vmid != vmid);
        self.fast_tlb.retain(|e| e.vmid != vmid);
    }

    /// Invalidate all Stage-2-dependent TLB entries.
    pub fn tlbi_s2_all(&mut self) {
        self.tlbi_all();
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
        let start_shift = granule.level_shift(start_level);
        let first_bits = va_bits.saturating_sub(start_shift);
        // ARMv8-A D8.2.5 Table D8-13: initial lookup table alignment equals its byte size
        // (minimum 64 bytes), preserving subpage-aligned root tables (e.g. 1 KiB 16K-granule roots).
        let init_align = (8u64 << first_bits).max(64).min(granule.page_size());
        let init_baddr_mask = 0x0000_ffff_ffff_ffc0u64 & !(init_align - 1);
        let mut table_ipa = ttbr & init_baddr_mask;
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
            let (r1, w1, exec1, r0, w0, exec0) = if let Some(ref pi) = self.stage1_perm_indirection
            {
                let e = pi.resolve(desc);
                (
                    e.read_el1,
                    e.write_el1,
                    e.exec_el1,
                    e.read_el0,
                    e.write_el0,
                    e.exec_el0,
                )
            } else {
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
                (r1, w1, !pxn, r0, w0, !uxn)
            };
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
                exec_el1: exec1,
                read_el0: r0,
                write_el0: w0,
                exec_el0: exec0,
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
        let first_bits = ipa_bits - start_shift;
        let init_align = (8u64 << first_bits).max(64);
        let init_baddr_mask = 0x0000_ffff_ffff_ffc0u64 & !(init_align - 1);
        let mut table_pa = self.vttbr_el2 & init_baddr_mask;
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

    fn lookup_tlb_ro(
        &self,
        va: u64,
        security: SecurityState,
        use_s2: bool,
    ) -> Option<VmsaTlbEntry> {
        let vmid = if use_s2 { self.vmid } else { 0 };
        let cur = a64_fast_ctx(security, vmid, use_s2, false, self.asid);
        let glob = a64_fast_ctx(security, vmid, use_s2, true, 0);
        if let Some(hit) = self.fast_tlb.lookup_ro(va, cur, glob) {
            return Some(hit);
        }
        if self.fast_tlb.is_complete() || self.tlb.is_empty() {
            return None;
        }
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

    fn lookup_tlb(
        &mut self,
        va: u64,
        security: SecurityState,
        use_s2: bool,
    ) -> Option<VmsaTlbEntry> {
        let vmid = if use_s2 { self.vmid } else { 0 };
        let cur = a64_fast_ctx(security, vmid, use_s2, false, self.asid);
        let glob = a64_fast_ctx(security, vmid, use_s2, true, 0);
        if let Some(hit) = self.fast_tlb.lookup(va, cur, glob) {
            return Some(hit);
        }
        let hit = self.lookup_tlb_ro(va, security, use_s2)?;
        let ctx = a64_fast_ctx(security, vmid, use_s2, hit.global, hit.asid);
        self.fast_tlb.insert(hit.va_base, hit.page_size, ctx, hit);
        Some(hit)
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
            .lookup_tlb_ro(req.vaddr, req.security, use_s2)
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
        let ctx = a64_fast_ctx(
            req.security,
            entry.vmid,
            entry.s2_applied,
            entry.global,
            entry.asid,
        );
        self.fast_tlb
            .insert(entry.va_base, entry.page_size, ctx, entry);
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
