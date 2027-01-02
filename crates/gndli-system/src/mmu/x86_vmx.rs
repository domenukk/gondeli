// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room `x86_64` Intel VMX (`VMCS`, `VMXON`/`VMLAUNCH`/`VMRESUME`/`VMEXIT`,
//! `INVEPT`/`INVVPID`, and 4-level Extended Page Tables).
//!
//! Models architectural 4-level EPT (`4 KiB`, `2 MiB`, and `1 GiB` leaf pages, `R`/`W`/`X`
//! permission intersection, hardware `A`/`D` updates when `EPTP[6] = 1`, EPT misconfiguration vs
//! EPT violation exit qualification bits, and `INVEPT` single/all-context invalidation), paired
//! with [`Vmcs`] field encodings and [`VmxState`] built directly on
//! [`TwoStageTranslator<X86Paging, EptTranslator>`].

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use gndli_core::AlignedVpn;
use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::mmu::two_stage::{Stage2FaultPhase, TwoStageFault, TwoStageTranslator};
use crate::mmu::x86_paging::{CR0_PG, CR0_WP, CR4_PAE, CR4_PCIDE, EFER_LME, EFER_NXE, X86Paging};
use crate::mmu::{
    AddressTranslator, PhysMem, TranslateRequest, TranslationFault, TranslationFaultKind as Fk,
    TranslationPerms as Tp, TranslationResult,
};
use crate::trust::{AccessKind, SecurityState};

/// Architectural size of one Intel VMXON / VMCS region (`4 KiB`).
// PUBLIC-SDK: Intel VMX VMCS region size constant.
pub const VMCS_REGION_SIZE: usize = 4096;
/// Default VMCS revision identifier advertised by this clean-room VMX model.
pub const DEFAULT_VMCS_REVISION_ID: u32 = 0x0000_0001;
/// `EPTP[2:0]` memory type mask (`0` = UC, `6` = WB).
pub const EPTP_MEM_TYPE_MASK: u64 = 0x7;
/// `EPTP` memory type: Uncacheable (`UC`).
pub const EPTP_MEM_TYPE_UC: u64 = 0;
/// `EPTP` memory type: Write-Back (`WB`).
pub const EPTP_MEM_TYPE_WB: u64 = 6;
/// `EPTP[5:3]` page-walk length shift (encoded as `walk_length - 1`; `3` = 4-level EPT).
pub const EPTP_WALK_LEN_SHIFT: u32 = 3;
/// `EPTP[5:3]` 4-level page-walk length encoding (`3 << 3`).
pub const EPTP_WALK_LEN_4: u64 = 3 << EPTP_WALK_LEN_SHIFT;
/// `EPTP[6]`: enable Accessed (`A`) and Dirty (`D`) flags for EPT entries.
pub const EPTP_AD_ENABLE: u64 = 1 << 6;
/// EPT entry bit 0: read access allowed.
pub const EPT_READ: u64 = 1 << 0;
/// EPT entry bit 1: write access allowed (requires [`EPT_READ`] or raises EPT misconfig).
pub const EPT_WRITE: u64 = 1 << 1;
/// EPT entry bit 2: execute access allowed.
pub const EPT_EXEC: u64 = 1 << 2;
/// EPT leaf memory-type shift (`bits 5:3`).
pub const EPT_MEM_TYPE_SHIFT: u32 = 3;
/// EPT leaf memory-type mask (`bits 5:3`).
pub const EPT_MEM_TYPE_MASK: u64 = 0x7 << EPT_MEM_TYPE_SHIFT;
/// EPT leaf bit 6: ignore PAT memory type.
pub const EPT_IPAT: u64 = 1 << 6;
/// EPT bit 7: large-page leaf marker (`1 GiB` in PDPTE, `2 MiB` in PDE; reserved in PML4E).
pub const EPT_LARGE_PAGE: u64 = 1 << 7;
/// EPT bit 8: Accessed flag (updated when `EPTP[6] = 1`).
pub const EPT_ACCESSED: u64 = 1 << 8;
/// EPT bit 9: Dirty flag on leaf entries (updated on writes when `EPTP[6] = 1`).
pub const EPT_DIRTY: u64 = 1 << 9;
/// EPT violation exit qualification bit 0: data read caused the violation.
pub const EPT_QUAL_READ: u64 = 1 << 0;
/// EPT violation exit qualification bit 1: data write caused the violation.
pub const EPT_QUAL_WRITE: u64 = 1 << 1;
/// EPT violation exit qualification bit 2: instruction fetch caused the violation.
pub const EPT_QUAL_EXEC: u64 = 1 << 2;
/// EPT violation exit qualification bit 3: GPA was readable in EPT paging structures.
// PUBLIC-SDK: Intel VMX EPT exit qualification permission bit.
pub const EPT_QUAL_EFF_READ: u64 = 1 << 3;
/// EPT violation exit qualification bit 4: GPA was writable in EPT paging structures.
// PUBLIC-SDK: Intel VMX EPT exit qualification permission bit.
pub const EPT_QUAL_EFF_WRITE: u64 = 1 << 4;
/// EPT violation exit qualification bit 5: GPA was executable in EPT paging structures.
// PUBLIC-SDK: Intel VMX EPT exit qualification permission bit.
pub const EPT_QUAL_EFF_EXEC: u64 = 1 << 5;
/// EPT violation exit qualification bit 7: guest-linear address field is valid.
pub const EPT_QUAL_GLA_VALID: u64 = 1 << 7;
/// EPT violation exit qualification bit 8: fault occurred on final leaf GPA (`0` = guest PT walk).
pub const EPT_QUAL_FINAL_TRANSLATION: u64 = 1 << 8;

/// VMCS 16-bit control field: Virtual-Processor Identifier (`VPID`).
pub const VMCS_VPID: u32 = 0x0000;
/// VMCS 64-bit control field: EPT pointer (`EPTP`).
pub const VMCS_EPTP: u32 = 0x201a;
/// VMCS 64-bit read-only data field: Guest-physical address.
pub const VMCS_GUEST_PHYSICAL_ADDRESS: u32 = 0x2400;
/// VMCS 64-bit guest-state field: VMCS link pointer.
pub const VMCS_VMCS_LINK_POINTER: u32 = 0x2800;
/// VMCS 64-bit guest-state field: Guest `IA32_EFER`.
pub const VMCS_GUEST_IA32_EFER: u32 = 0x2806;
/// VMCS 64-bit host-state field: Host `IA32_EFER`.
pub const VMCS_HOST_IA32_EFER: u32 = 0x2c02;
/// VMCS 32-bit control field: Pin-based VM-execution controls.
// PUBLIC-SDK: Intel VMCS field encoding constant.
pub const VMCS_PIN_BASED_CTLS: u32 = 0x4000;
/// VMCS 32-bit control field: Primary processor-based VM-execution controls.
pub const VMCS_PRIMARY_PROC_CTLS: u32 = 0x4002;
/// VMCS 32-bit control field: Exception bitmap.
// PUBLIC-SDK: Intel VMCS field encoding constant.
pub const VMCS_EXCEPTION_BITMAP: u32 = 0x4004;
/// VMCS 32-bit control field: VM-exit controls.
// PUBLIC-SDK: Intel VMCS field encoding constant.
pub const VMCS_VM_EXIT_CTLS: u32 = 0x400c;
/// VMCS 32-bit control field: VM-entry controls.
// PUBLIC-SDK: Intel VMCS field encoding constant.
pub const VMCS_VM_ENTRY_CTLS: u32 = 0x4012;
/// VMCS 32-bit control field: Secondary processor-based VM-execution controls.
pub const VMCS_SECONDARY_PROC_CTLS: u32 = 0x401e;
/// VMCS 32-bit read-only data field: VM-instruction error.
pub const VMCS_VM_INSTRUCTION_ERROR: u32 = 0x4400;
/// VMCS 32-bit read-only data field: Exit reason.
pub const VMCS_EXIT_REASON: u32 = 0x4402;
/// VMCS 32-bit read-only data field: VM-exit instruction length.
pub const VMCS_EXIT_INSN_LEN: u32 = 0x440c;
/// VMCS natural-width read-only data field: Exit qualification.
pub const VMCS_EXIT_QUALIFICATION: u32 = 0x6400;
/// VMCS natural-width read-only data field: Guest-linear address.
pub const VMCS_GUEST_LINEAR_ADDRESS: u32 = 0x640a;
/// VMCS natural-width guest-state field: Guest `CR0`.
pub const VMCS_GUEST_CR0: u32 = 0x6800;
/// VMCS natural-width guest-state field: Guest `CR3`.
pub const VMCS_GUEST_CR3: u32 = 0x6802;
/// VMCS natural-width guest-state field: Guest `CR4`.
pub const VMCS_GUEST_CR4: u32 = 0x6804;
/// VMCS natural-width guest-state field: Guest `RSP`.
// PUBLIC-SDK: Intel VMCS field encoding constant.
pub const VMCS_GUEST_RSP: u32 = 0x681c;
/// VMCS natural-width guest-state field: Guest `RIP`.
// PUBLIC-SDK: Intel VMCS field encoding constant.
pub const VMCS_GUEST_RIP: u32 = 0x681e;
/// VMCS natural-width guest-state field: Guest `RFLAGS`.
pub const VMCS_GUEST_RFLAGS: u32 = 0x6820;
/// VMCS natural-width host-state field: Host `CR0`.
pub const VMCS_HOST_CR0: u32 = 0x6c00;
/// VMCS natural-width host-state field: Host `CR3`.
// PUBLIC-SDK: Intel VMCS field encoding constant.
pub const VMCS_HOST_CR3: u32 = 0x6c02;
/// VMCS natural-width host-state field: Host `CR4`.
pub const VMCS_HOST_CR4: u32 = 0x6c04;
/// VMCS natural-width host-state field: Host `RSP`.
// PUBLIC-SDK: Intel VMCS field encoding constant.
pub const VMCS_HOST_RSP: u32 = 0x6c14;
/// VMCS natural-width host-state field: Host `RIP`.
// PUBLIC-SDK: Intel VMCS field encoding constant.
pub const VMCS_HOST_RIP: u32 = 0x6c16;

/// Pin-based control bit 0: External-interrupt exiting.
// PUBLIC-SDK: Intel VMX pin-based execution control bit.
pub const PIN_CTL_EXT_INTR_EXIT: u32 = 1 << 0;
/// Pin-based control bit 3: NMI exiting.
// PUBLIC-SDK: Intel VMX pin-based execution control bit.
pub const PIN_CTL_NMI_EXIT: u32 = 1 << 3;
/// Primary processor-based control bit 7: `HLT` exiting.
// PUBLIC-SDK: Intel VMX primary proc-based execution control bit.
pub const PROC_CTL_HLT_EXIT: u32 = 1 << 7;
/// Primary processor-based control bit 9: `INVLPG` exiting.
// PUBLIC-SDK: Intel VMX primary proc-based execution control bit.
pub const PROC_CTL_INVLPG_EXIT: u32 = 1 << 9;
/// Primary processor-based control bit 31: Activate secondary controls.
pub const PROC_CTL_SECONDARY_CTLS: u32 = 1 << 31;
/// Secondary processor-based control bit 1: Enable EPT.
pub const PROC2_CTL_ENABLE_EPT: u32 = 1 << 1;
/// Secondary processor-based control bit 5: Enable VPID.
pub const PROC2_CTL_ENABLE_VPID: u32 = 1 << 5;
/// Secondary processor-based control bit 7: Unrestricted guest.
// PUBLIC-SDK: Intel VMX secondary proc-based execution control bit.
pub const PROC2_CTL_UNRESTRICTED_GUEST: u32 = 1 << 7;

/// VM-exit reason: Exception or NMI.
// PUBLIC-SDK: Intel VMX basic VM-exit reason constant.
pub const VMX_EXIT_EXCEPTION_NMI: u32 = 0;
/// VM-exit reason: External interrupt.
// PUBLIC-SDK: Intel VMX basic VM-exit reason constant.
pub const VMX_EXIT_EXT_INTR: u32 = 1;
/// VM-exit reason: `CPUID` instruction.
// PUBLIC-SDK: Intel VMX basic VM-exit reason constant.
pub const VMX_EXIT_CPUID: u32 = 10;
/// VM-exit reason: `HLT` instruction.
// PUBLIC-SDK: Intel VMX basic VM-exit reason constant.
pub const VMX_EXIT_HLT: u32 = 12;
/// VM-exit reason: `INVLPG` instruction.
// PUBLIC-SDK: Intel VMX basic VM-exit reason constant.
pub const VMX_EXIT_INVLPG: u32 = 14;
/// VM-exit reason: `VMCALL` instruction.
// PUBLIC-SDK: Intel VMX basic VM-exit reason constant.
pub const VMX_EXIT_VMCALL: u32 = 18;
/// VM-exit reason: EPT violation.
pub const VMX_EXIT_EPT_VIOLATION: u32 = 48;
/// VM-exit reason: EPT misconfiguration.
pub const VMX_EXIT_EPT_MISCONFIG: u32 = 49;

/// VM-instruction error: No error.
pub const VMX_ERR_NONE: u32 = 0;
/// VM-instruction error: `VMCLEAR` with invalid physical address.
pub const VMX_ERR_VMCLEAR_INVALID_ADDR: u32 = 2;
/// VM-instruction error: `VMCLEAR` with VMXON pointer.
pub const VMX_ERR_VMCLEAR_VMXON_PTR: u32 = 3;
/// VM-instruction error: `VMLAUNCH` with non-clear VMCS.
pub const VMX_ERR_VMLAUNCH_NON_CLEAR: u32 = 4;
/// VM-instruction error: `VMRESUME` with non-launched VMCS.
pub const VMX_ERR_VMRESUME_NON_LAUNCHED: u32 = 5;
/// VM-instruction error: VM entry with invalid control field(s).
pub const VMX_ERR_VM_ENTRY_INVALID_CTRL: u32 = 7;
/// VM-instruction error: `VMPTRLD` with invalid physical address.
pub const VMX_ERR_VMPTRLD_INVALID_ADDR: u32 = 9;
/// VM-instruction error: `VMPTRLD` with VMXON pointer.
pub const VMX_ERR_VMPTRLD_VMXON_PTR: u32 = 10;
/// VM-instruction error: `VMPTRLD` with incorrect VMCS revision identifier.
pub const VMX_ERR_VMPTRLD_BAD_REV: u32 = 11;
/// VM-instruction error: `VMREAD`/`VMWRITE` from/to unsupported VMCS component.
pub const VMX_ERR_UNSUPPORTED_VMCS_FIELD: u32 = 12;
/// VM-instruction error: `VMWRITE` to read-only VMCS component.
pub const VMX_ERR_VMWRITE_RO_FIELD: u32 = 13;
/// VM-instruction error: `VMXON` executed in VMX root operation.
pub const VMX_ERR_VMXON_IN_ROOT: u32 = 15;
/// VM-instruction error: Invalid operand to `INVEPT`/`INVVPID`.
pub const VMX_ERR_INVALID_INVEPT_INVVPID_OPERAND: u32 = 28;

const PAGE_4K: u64 = AlignedVpn::PAGE_SIZE;
const PAGE_2M: u64 = 2 * 1024 * 1024;
const PAGE_1G: u64 = 1024 * 1024 * 1024;
const PAGE_OFFSET_MASK: u64 = PAGE_4K - 1;
const RFLAGS_RESERVED_ONE: u64 = 1 << 1;
const RFLAGS_AC: u64 = 1 << 18;
const VMCS_RO_TYPE_MASK: u32 = 0x3 << 10;
const VMCS_RO_TYPE_VALUE: u32 = 0x1 << 10;
const MAX_EPT_TLB_ENTRIES: usize = 4096;

/// Architectural `INVEPT` invalidation type (Intel SDM Vol. 3C §30.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum InveptType {
    /// Invalidate mappings associated with the specified `EPTP` (`type = 1`).
    SingleContext = 1,
    /// Invalidate mappings associated with all `EPTP` values (`type = 2`).
    AllContext = 2,
}

/// Architectural `INVVPID` invalidation type (Intel SDM Vol. 3C §30.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum InvvpidType {
    /// Invalidate mappings for a single linear address within `vpid` (`type = 0`).
    IndividualAddress = 0,
    /// Invalidate all mappings tagged with `vpid` (`type = 1`).
    SingleContext = 1,
    /// Invalidate mappings for all non-zero VPIDs (`type = 2`).
    AllContext = 2,
    /// Invalidate non-global mappings tagged with `vpid` (`type = 3`).
    SingleContextRetainingGlobals = 3,
}

/// Launch state of a [`Vmcs`] tracked by `VMCLEAR` / `VMLAUNCH` / `VMRESUME`.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum VmcsLaunchState {
    /// Cleared (eligible for `VMLAUNCH`, ineligible for `VMRESUME`).
    #[default]
    Clear,
    /// Launched (eligible for `VMRESUME`, ineligible for `VMLAUNCH`).
    Launched,
}

/// Typed error returned by [`VmxState`] VMX instructions.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error, Serialize, Deserialize)]
pub enum VmxError {
    /// Instruction executed outside VMX root operation or while already in non-root mode.
    #[error("VMX instruction invalid in current mode: {0}")]
    InvalidMode(String),
    /// `VMfailInvalid`: no valid current-VMCS pointer (or `VMXON` region check failed).
    #[error("VMfailInvalid: {0}")]
    VmFailInvalid(String),
    /// `VMfailValid`: error code recorded in `VMCS_VM_INSTRUCTION_ERROR`.
    #[error("VMfailValid (code {code}): {detail}")]
    VmFailValid {
        /// Architectural VM-instruction error code (`VMX_ERR_*`).
        code: u32,
        /// Diagnostic reason.
        detail: String,
    },
    /// Backing host physical memory access failed.
    #[error("VMX physical memory error: {0}")]
    PhysMem(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct EptTlbEntry {
    eptp_root: u64,
    gpa_base: u64,
    hpa_base: u64,
    page_size: u64,
    leaf_entry_pa: u64,
    perms: Tp,
    accessed: bool,
    dirty: bool,
}

impl EptTlbEntry {
    const fn to_result(self, gpa: u64, security: SecurityState) -> TranslationResult {
        TranslationResult {
            paddr: self.hpa_base + (gpa - self.gpa_base),
            perms: self.perms,
            security,
            page_size: self.page_size,
            global: false,
        }
    }
}

/// Architectural 4-level Intel Extended Page Table (`EPT`) Stage-2 translator.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EptTranslator {
    /// Active 64-bit `EPTP` control register value.
    pub eptp: u64,
    /// Implemented host physical address width (`36..=52`, default `48`).
    pub max_phys_bits: u8,
    /// When `true` and `EPTP[6] = 1`, updates `A`/`D` bits in backing host physical memory.
    pub update_ad_bits: bool,
    last_violation_eff_perms: Tp,
    tlb: BTreeMap<(u64, u64), EptTlbEntry>,
}

impl Default for EptTranslator {
    fn default() -> Self {
        Self::new(EPTP_MEM_TYPE_WB | EPTP_WALK_LEN_4)
    }
}

impl EptTranslator {
    /// Construct a new 4-level [`EptTranslator`] using `eptp`.
    #[must_use]
    pub fn new(eptp: u64) -> Self {
        Self {
            eptp,
            max_phys_bits: 48,
            update_ad_bits: true,
            last_violation_eff_perms: Tp::empty(),
            tlb: BTreeMap::new(),
        }
    }
    /// Build a valid 4-level `EPTP` value from a 4 KiB-aligned PML4 base address.
    #[must_use]
    pub const fn make_eptp(pml4_pa: u64, enable_ad: bool) -> u64 {
        (pml4_pa & !PAGE_OFFSET_MASK)
            | EPTP_MEM_TYPE_WB
            | EPTP_WALK_LEN_4
            | if enable_ad { EPTP_AD_ENABLE } else { 0 }
    }
    /// Update `EPTP` without flushing other contexts from the EPT TLB.
    pub const fn set_eptp(&mut self, eptp: u64) {
        self.eptp = eptp;
    }
    /// Return `true` if `EPTP[6]` (Accessed/Dirty flag enable) is set.
    #[must_use]
    pub const fn ad_enabled(&self) -> bool {
        (self.eptp & EPTP_AD_ENABLE) != 0
    }
    /// Return the configured page-walk length (`EPTP[5:3] + 1`).
    #[must_use]
    pub const fn walk_length(&self) -> u8 {
        (((self.eptp >> EPTP_WALK_LEN_SHIFT) & 0x7) as u8) + 1
    }
    /// Return the 4 KiB-aligned EPT PML4 root physical address from `EPTP`.
    #[must_use]
    pub const fn pml4_base(&self) -> u64 {
        self.eptp & phys_mask_for(self.max_phys_bits)
    }
    /// Return the effective EPT `R`/`W`/`X` permissions latched on the most recent violation.
    #[must_use]
    pub const fn last_violation_eff_perms(&self) -> Tp {
        self.last_violation_eff_perms
    }
    /// Return the number of cached EPT TLB entries.
    #[must_use]
    pub fn tlb_len(&self) -> usize {
        self.tlb.len()
    }
    /// Execute architectural `INVEPT`: single-context (matching `eptp` PML4) or all-context.
    pub fn invept(&mut self, kind: InveptType, eptp: u64) {
        match kind {
            InveptType::SingleContext => {
                let root = eptp & phys_mask_for(self.max_phys_bits);
                self.tlb.retain(|&(cached_root, _), _| cached_root != root);
            }
            InveptType::AllContext => self.tlb.clear(),
        }
    }

    fn validate_eptp(&self, gpa: u64) -> Result<u64, TranslationFault> {
        validate_eptp_bits(self.eptp, self.max_phys_bits, gpa)
    }
    fn is_valid_tlb(&self) -> bool {
        self.tlb.len() <= MAX_EPT_TLB_ENTRIES
            && self.tlb.values().all(|e| {
                matches!(e.page_size, PAGE_4K | PAGE_2M | PAGE_1G)
                    && (e.gpa_base & (e.page_size - 1)) == 0
                    && (e.hpa_base & (e.page_size - 1)) == 0
            })
    }
    fn check_misconfig(
        &self,
        gpa: u64,
        e: u64,
        l: u8,
        leaf: bool,
        sz: u64,
    ) -> Result<(), TranslationFault> {
        let bits = clamp_phys_bits(self.max_phys_bits);
        let rsvd = ((1u64 << 52) - 1) ^ ((1u64 << bits) - 1);
        let bad_mt = if leaf {
            matches!((e & EPT_MEM_TYPE_MASK) >> EPT_MEM_TYPE_SHIFT, 2 | 3 | 7)
        } else {
            (e & (EPT_MEM_TYPE_MASK | EPT_IPAT)) != 0
        };
        if ((e & EPT_WRITE) != 0 && (e & EPT_READ) == 0)
            || (e & rsvd) != 0
            || (l == 4 && (e & EPT_LARGE_PAGE) != 0)
            || bad_mt
        {
            return Err(s2(gpa, Fk::ReservedBit, l, "misconfig"));
        }
        if leaf && sz > PAGE_4K && (e & ((sz - 1) & !PAGE_OFFSET_MASK)) != 0 {
            return Err(s2(gpa, Fk::MisalignedSuperpage, l, "align"));
        }
        Ok(())
    }
    fn check_access(
        &mut self,
        req: TranslateRequest,
        eff: Tp,
        l: u8,
    ) -> Result<(), TranslationFault> {
        let ok = match req.kind {
            AccessKind::Read | AccessKind::DmaRead => eff.contains(Tp::READ),
            AccessKind::Write | AccessKind::DmaWrite => eff.contains(Tp::WRITE),
            AccessKind::Exec => eff.contains(Tp::EXEC),
        };
        if !ok {
            self.last_violation_eff_perms = eff;
            return Err(s2(req.vaddr, Fk::PermissionDenied, l, "EPT"));
        }
        Ok(())
    }
    fn lookup_tlb(&self, eptp_root: u64, gpa: u64) -> Option<EptTlbEntry> {
        let masks = [
            (!PAGE_OFFSET_MASK, PAGE_4K),
            (!(PAGE_2M - 1), PAGE_2M),
            (!(PAGE_1G - 1), PAGE_1G),
        ];
        masks.into_iter().find_map(|(m, sz)| {
            self.tlb
                .get(&(eptp_root, gpa & m))
                .copied()
                .filter(|e| sz == PAGE_4K || e.page_size == sz)
        })
    }
    fn insert_tlb(&mut self, entry: EptTlbEntry) {
        if self.tlb.len() >= MAX_EPT_TLB_ENTRIES {
            self.tlb.clear();
        }
        let _prev = self.tlb.insert((entry.eptp_root, entry.gpa_base), entry);
    }
}

impl AddressTranslator for EptTranslator {
    fn translate(
        &mut self,
        req: TranslateRequest,
        mem: &mut dyn PhysMem,
    ) -> Result<TranslationResult, TranslationFault> {
        self.last_violation_eff_perms = Tp::empty();
        let (eptp_root, gpa) = (self.validate_eptp(req.vaddr)?, req.vaddr);
        if (gpa >> 48) != 0 {
            return Err(s2(gpa, Fk::AddressSize, 4, "GPA > 48b"));
        }
        let ad_active = self.ad_enabled() && self.update_ad_bits;
        let ext = |l, m| s2(gpa, Fk::ExternalAbort, l, m);
        if let Some(mut cached) = self.lookup_tlb(eptp_root, gpa)
            && (!ad_active || cached.accessed)
        {
            self.check_access(req, cached.perms, 1)?;
            if ad_active && req.kind.is_write() && !cached.dirty {
                let raw = mem
                    .read_u64_le(cached.leaf_entry_pa)
                    .map_err(|m| ext(1, m))?;
                if (raw & EPT_DIRTY) == 0 {
                    let upd = raw | EPT_ACCESSED | EPT_DIRTY;
                    mem.write_u64_le(cached.leaf_entry_pa, upd)
                        .map_err(|m| ext(1, m))?;
                }
                cached.dirty = true;
                self.insert_tlb(cached);
            }
            return Ok(cached.to_result(gpa, req.security));
        }
        let (pmask, mut table_pa) = (phys_mask_for(self.max_phys_bits), eptp_root);
        let mut eff = Tp::READ | Tp::WRITE | Tp::EXEC | Tp::USER;
        let (mut visited, mut visited_len) = ([(0u64, 0u64); 4], 0usize);
        for level in (1u8..=4u8).rev() {
            let entry_pa = table_pa + ((gpa >> (12 + u32::from(level - 1) * 9)) & 0x1ff) * 8;
            let entry = mem.read_u64_le(entry_pa).map_err(|m| ext(level, m))?;
            if (entry & (EPT_READ | EPT_WRITE | EPT_EXEC)) == 0 {
                return Err(s2(gpa, Fk::TranslationLevel(level), level, "NP"));
            }
            let is_leaf =
                level == 1 || ((level == 2 || level == 3) && (entry & EPT_LARGE_PAGE) != 0);
            let page_size = [0, PAGE_4K, PAGE_2M, PAGE_1G][usize::from(level.min(3))];
            self.check_misconfig(gpa, entry, level, is_leaf, page_size)?;
            eff = eff.intersection(ept_entry_perms(entry));
            visited[visited_len] = (entry_pa, entry);
            visited_len += 1;
            if is_leaf {
                self.check_access(req, eff, level)?;
                let mut leaf_dirty = (entry & EPT_DIRTY) != 0;
                if ad_active {
                    for (idx, &(pa, raw)) in visited[..visited_len].iter().enumerate() {
                        let is_last_wr = idx + 1 == visited_len && req.kind.is_write();
                        let upd = raw | EPT_ACCESSED | if is_last_wr { EPT_DIRTY } else { 0 };
                        leaf_dirty |= is_last_wr;
                        if upd != raw {
                            mem.write_u64_le(pa, upd).map_err(|m| ext(level, m))?;
                        }
                    }
                }
                let page_mask = !(page_size - 1);
                let (hpa_base, gpa_base) = (entry & pmask & page_mask, gpa & page_mask);
                let ent = EptTlbEntry {
                    eptp_root,
                    gpa_base,
                    hpa_base,
                    page_size,
                    leaf_entry_pa: entry_pa,
                    perms: eff,
                    accessed: ad_active,
                    dirty: leaf_dirty,
                };
                self.insert_tlb(ent);
                return Ok(ent.to_result(gpa, req.security));
            }
            table_pa = entry & pmask;
        }
        Err(s2(gpa, Fk::TranslationLevel(1), 1, "EPT walk ended"))
    }
    fn invalidate_va(&mut self, vpn: AlignedVpn) {
        let gpa = vpn.as_va();
        self.tlb
            .retain(|_, e| !(gpa >= e.gpa_base && gpa - e.gpa_base < e.page_size));
    }
    fn invalidate_all(&mut self) {
        self.tlb.clear();
    }
    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Architectural
    }
    fn snapshot(&self) -> Result<Vec<u8>, String> {
        postcard::to_allocvec(self).map_err(|e| e.to_string())
    }
    fn restore(&mut self, data: &[u8]) -> Result<(), String> {
        let (decoded, trailing): (Self, &[u8]) =
            postcard::take_from_bytes(data).map_err(|e| e.to_string())?;
        if !trailing.is_empty() || !decoded.is_valid_tlb() {
            return Err("invalid EptTranslator snapshot".to_string());
        }
        *self = decoded;
        Ok(())
    }
}

/// Architectural Intel VMX Virtual Machine Control Structure (`VMCS`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Vmcs {
    /// 31-bit VMCS revision identifier stored in bytes `0..4` of the VMCS region.
    pub revision_id: u32,
    /// Current launch state (`Clear` or `Launched`).
    pub launch_state: VmcsLaunchState,
    fields: BTreeMap<u32, u64>,
}

impl Default for Vmcs {
    fn default() -> Self {
        Self::new(DEFAULT_VMCS_REVISION_ID)
    }
}

impl Vmcs {
    /// Construct a cleared [`Vmcs`] populated with long-mode guest/host defaults.
    #[must_use]
    pub fn new(revision_id: u32) -> Self {
        let fields = BTreeMap::from([
            (VMCS_VMCS_LINK_POINTER, u64::MAX),
            (VMCS_GUEST_IA32_EFER, EFER_LME | EFER_NXE),
            (VMCS_HOST_IA32_EFER, EFER_LME | EFER_NXE),
            (VMCS_GUEST_CR0, CR0_PG | CR0_WP),
            (VMCS_GUEST_CR4, CR4_PAE),
            (VMCS_GUEST_RFLAGS, RFLAGS_RESERVED_ONE),
            (VMCS_HOST_CR0, CR0_PG | CR0_WP),
            (VMCS_HOST_CR4, CR4_PAE),
        ]);
        Self {
            revision_id: revision_id & 0x7fff_ffff,
            launch_state: VmcsLaunchState::Clear,
            fields,
        }
    }

    /// Return `true` if `field` is a supported architectural VMCS field encoding.
    #[must_use]
    pub fn is_supported_field(field: u32) -> bool {
        const KNOWN: [u32; 28] = [
            0x0000, 0x201a, 0x2400, 0x2800, 0x2806, 0x2c02, 0x4000, 0x4002, 0x4004, 0x400c, 0x4012,
            0x401e, 0x4400, 0x4402, 0x440c, 0x6400, 0x640a, 0x6800, 0x6802, 0x6804, 0x681c, 0x681e,
            0x6820, 0x6c00, 0x6c02, 0x6c04, 0x6c14, 0x6c16,
        ];
        KNOWN.contains(&field)
    }

    /// Return `true` if `field` is a read-only VMCS data field (Intel SDM Vol. 3C §24.11.2).
    #[must_use]
    pub const fn is_read_only_field(field: u32) -> bool {
        (field & VMCS_RO_TYPE_MASK) == VMCS_RO_TYPE_VALUE
    }
    /// Read a VMCS field by encoding, returning `Err(VMX_ERR_UNSUPPORTED_VMCS_FIELD)` if unknown.
    pub fn read_field(&self, field: u32) -> Result<u64, u32> {
        if !Self::is_supported_field(field) {
            return Err(VMX_ERR_UNSUPPORTED_VMCS_FIELD);
        }
        Ok(self.fields.get(&field).copied().unwrap_or(0))
    }
    /// Write a VMCS field by encoding, rejecting unknown or read-only fields.
    pub fn write_field(&mut self, field: u32, value: u64) -> Result<(), u32> {
        if !Self::is_supported_field(field) {
            return Err(VMX_ERR_UNSUPPORTED_VMCS_FIELD);
        }
        if Self::is_read_only_field(field) {
            return Err(VMX_ERR_VMWRITE_RO_FIELD);
        }
        self.set_internal(field, value);
        Ok(())
    }
    fn set_internal(&mut self, field: u32, value: u64) {
        let _prev = self.fields.insert(field, mask_field_width(field, value));
    }
    fn has_sec_ctl(&self, bit: u32) -> bool {
        (self.get_u64(VMCS_PRIMARY_PROC_CTLS) as u32 & PROC_CTL_SECONDARY_CTLS) != 0
            && (self.get_u64(VMCS_SECONDARY_PROC_CTLS) as u32 & bit) != 0
    }
    /// Return `true` when secondary controls and `PROC2_CTL_ENABLE_EPT` are both set.
    #[must_use]
    pub fn ept_enabled(&self) -> bool {
        self.has_sec_ctl(PROC2_CTL_ENABLE_EPT)
    }
    /// Return `true` when secondary controls and `PROC2_CTL_ENABLE_VPID` are both set.
    #[must_use]
    pub fn vpid_enabled(&self) -> bool {
        self.has_sec_ctl(PROC2_CTL_ENABLE_VPID)
    }
    /// Read a field as `u64` (defaulting to `0`).
    #[must_use]
    pub fn get_u64(&self, field: u32) -> u64 {
        self.fields.get(&field).copied().unwrap_or(0)
    }
    /// Validate VM-execution controls and guest paging state prior to VM entry.
    pub fn validate_controls(&self) -> Result<(), String> {
        self.validate_controls_for(48)
    }
    fn validate_controls_for(&self, max_phys_bits: u8) -> Result<(), String> {
        if self.vpid_enabled() && (self.get_u64(VMCS_VPID) as u16) == 0 {
            return Err("VPID must be non-zero when VPID control enabled".into());
        }
        if self.ept_enabled() {
            validate_eptp_bits(self.get_u64(VMCS_EPTP), max_phys_bits, 0).map_err(|f| f.detail)?;
        }
        if (self.get_u64(VMCS_GUEST_CR0) & CR0_PG) != 0
            && (self.get_u64(VMCS_GUEST_IA32_EFER) & EFER_LME) != 0
            && (self.get_u64(VMCS_GUEST_CR4) & CR4_PAE) == 0
        {
            return Err("guest CR0.PG=1 and EFER.LME=1 require CR4.PAE=1".into());
        }
        Ok(())
    }
}

/// Structured Intel VMX VM-exit payload recorded into the active [`Vmcs`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VmxExitInfo {
    /// Basic VM-exit reason (`VMX_EXIT_*`).
    pub reason: u32,
    /// Exit qualification (e.g. `EPT_QUAL_*` for EPT violations).
    pub qualification: u64,
    /// Faulting guest-physical address (valid on EPT violation / misconfiguration).
    pub guest_physical_addr: u64,
    /// Faulting guest-linear address (valid when `EPT_QUAL_GLA_VALID` is set).
    pub guest_linear_addr: u64,
    /// Instruction length in bytes (for instruction-triggered exits).
    pub insn_len: u32,
}

impl VmxExitInfo {
    /// Construct a [`VmxExitInfo`] with zeroed address/length metadata.
    #[must_use]
    pub const fn simple(reason: u32, qualification: u64) -> Self {
        Self {
            reason,
            qualification,
            guest_physical_addr: 0,
            guest_linear_addr: 0,
            insn_len: 0,
        }
    }
}

/// Clean-room Intel VMX root/non-root state machine and 2-stage EPT nested MMU.
// PUBLIC-SDK: Clean-room Intel VMX VMCS & 4-level EPT nested virtualization engine.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VmxState {
    /// Composable two-stage translator (`stage1` = guest `CR3`, `stage2` = 4-level `EPT`).
    pub inner: TwoStageTranslator<X86Paging, EptTranslator>,
    /// `true` after `VMXON` and before `VMXOFF`.
    pub vmx_enabled: bool,
    /// `true` while executing in VMX non-root (guest) mode.
    pub in_guest: bool,
    /// Implemented VMCS revision identifier.
    pub revision_id: u32,
    vmxon_region_pa: Option<u64>,
    current_vmcs_pa: Option<u64>,
    vmcs_store: BTreeMap<u64, Vmcs>,
    active_vpid: u16,
    last_error: u32,
    last_vmexit: Option<VmxExitInfo>,
    last_fault: Option<TwoStageFault>,
}

impl Default for VmxState {
    fn default() -> Self {
        Self::new()
    }
}

impl VmxState {
    /// Construct a new [`VmxState`] in host mode (`vmx_enabled = false`, `in_guest = false`).
    #[must_use]
    pub fn new() -> Self {
        let mut inner = TwoStageTranslator::new(X86Paging::new(0), EptTranslator::default());
        inner.set_stage1_enabled(false);
        inner.set_stage2_enabled(false);
        Self {
            inner,
            vmx_enabled: false,
            in_guest: false,
            revision_id: DEFAULT_VMCS_REVISION_ID,
            vmxon_region_pa: None,
            current_vmcs_pa: None,
            vmcs_store: BTreeMap::new(),
            active_vpid: 0,
            last_error: VMX_ERR_NONE,
            last_vmexit: None,
            last_fault: None,
        }
    }

    /// Return the `VMXON` region physical address if VMX operation is active.
    #[must_use]
    pub const fn vmxon_region_pa(&self) -> Option<u64> {
        self.vmxon_region_pa
    }
    /// Borrow the currently loaded [`Vmcs`], if any.
    #[must_use]
    pub fn current_vmcs(&self) -> Option<&Vmcs> {
        self.vmcs_store.get(&self.current_vmcs_pa?)
    }
    /// Return the last recorded VM-instruction error code (`VMX_ERR_*`).
    #[must_use]
    pub const fn last_error(&self) -> u32 {
        self.last_error
    }
    /// Return the most recent [`VmxExitInfo`], if any.
    #[must_use]
    pub const fn last_vmexit(&self) -> Option<VmxExitInfo> {
        self.last_vmexit
    }
    /// Borrow the most recent [`TwoStageFault`], if any.
    #[must_use]
    pub const fn last_fault(&self) -> Option<&TwoStageFault> {
        self.last_fault.as_ref()
    }

    /// Execute `VMXON`: validate 4 KiB alignment and revision ID at `region_pa`, enabling VMX root.
    pub fn vmxon(&mut self, region_pa: u64, mem: &mut dyn PhysMem) -> Result<(), VmxError> {
        if self.vmx_enabled {
            return self.fail_valid(VMX_ERR_VMXON_IN_ROOT, "VMXON while already in VMX");
        }
        let max_b = self.inner.stage2.max_phys_bits;
        if !is_valid_region_pa(region_pa, max_b)
            || Self::read_region_rev(mem, region_pa)? != self.revision_id
        {
            return Err(VmxError::VmFailInvalid(format!("bad VMXON {region_pa:#x}")));
        }
        self.vmx_enabled = true;
        self.vmxon_region_pa = Some(region_pa);
        self.current_vmcs_pa = None;
        self.last_error = VMX_ERR_NONE;
        Ok(())
    }
    /// Execute `VMXOFF`: leave VMX root operation and clear active VMCS state.
    pub fn vmxoff(&mut self) -> Result<(), VmxError> {
        self.require_vmx_root()?;
        self.vmx_enabled = false;
        self.in_guest = false;
        self.vmxon_region_pa = None;
        self.current_vmcs_pa = None;
        self.inner.set_stage1_enabled(false);
        self.inner.set_stage2_enabled(false);
        self.inner.invalidate_all();
        Ok(())
    }
    /// Execute `VMCLEAR`: mark `vmcs_pa` as `Clear` and deselect it if it was current.
    pub fn vmclear(&mut self, vmcs_pa: u64, mem: &mut dyn PhysMem) -> Result<(), VmxError> {
        let rev = self.prep_vmcs_op(
            vmcs_pa,
            VMX_ERR_VMCLEAR_INVALID_ADDR,
            VMX_ERR_VMCLEAR_VMXON_PTR,
            mem,
        )?;
        let id = if rev == 0 { self.revision_id } else { rev };
        let slot = self
            .vmcs_store
            .entry(vmcs_pa)
            .or_insert_with(|| Vmcs::new(id));
        slot.launch_state = VmcsLaunchState::Clear;
        if self.current_vmcs_pa == Some(vmcs_pa) {
            self.current_vmcs_pa = None;
        }
        self.last_error = VMX_ERR_NONE;
        Ok(())
    }
    /// Execute `VMPTRLD`: verify revision ID in `mem` and load `vmcs_pa` as the current VMCS.
    pub fn vmptrld(&mut self, vmcs_pa: u64, mem: &mut dyn PhysMem) -> Result<(), VmxError> {
        let rev = self.prep_vmcs_op(
            vmcs_pa,
            VMX_ERR_VMPTRLD_INVALID_ADDR,
            VMX_ERR_VMPTRLD_VMXON_PTR,
            mem,
        )?;
        if rev != self.revision_id {
            return self.fail_valid(VMX_ERR_VMPTRLD_BAD_REV, format!("bad rev {rev:#x}"));
        }
        self.vmcs_store
            .entry(vmcs_pa)
            .or_insert_with(|| Vmcs::new(self.revision_id));
        self.current_vmcs_pa = Some(vmcs_pa);
        self.last_error = VMX_ERR_NONE;
        Ok(())
    }

    /// Execute `VMPTRST`: return the current VMCS physical address (or `u64::MAX` if none loaded).
    pub fn vmptrst(&self) -> Result<u64, VmxError> {
        self.require_vmx_root()?;
        Ok(self.current_vmcs_pa.unwrap_or(u64::MAX))
    }
    /// Execute `VMREAD`: read `field` from the currently loaded VMCS.
    pub fn vmread(&mut self, field: u32) -> Result<u64, VmxError> {
        let pa = self.active_vmcs_pa("VMREAD")?;
        match self.vmcs_store[&pa].read_field(field) {
            Ok(val) => {
                self.last_error = VMX_ERR_NONE;
                Ok(val)
            }
            Err(code) => self.fail_valid(code, format!("VMREAD field {field:#x}")),
        }
    }
    /// Execute `VMWRITE`: write `value` to `field` in the currently loaded VMCS.
    pub fn vmwrite(&mut self, field: u32, value: u64) -> Result<(), VmxError> {
        let pa = self.active_vmcs_pa("VMWRITE")?;
        let Some(vmcs) = self.vmcs_store.get_mut(&pa) else {
            return Err(VmxError::VmFailInvalid("current VMCS missing".into()));
        };
        match vmcs.write_field(field, value) {
            Ok(()) => {
                self.last_error = VMX_ERR_NONE;
                Ok(())
            }
            Err(code) => self.fail_valid(code, format!("VMWRITE field {field:#x}")),
        }
    }
    /// Execute `VMLAUNCH`: enter VMX non-root mode from a `Clear` VMCS.
    pub fn vmlaunch(&mut self) -> Result<(), VmxError> {
        self.vm_enter(false)
    }
    /// Execute `VMRESUME`: re-enter VMX non-root mode from a `Launched` VMCS.
    pub fn vmresume(&mut self) -> Result<(), VmxError> {
        self.vm_enter(true)
    }

    fn vm_enter(&mut self, is_resume: bool) -> Result<(), VmxError> {
        let pa = self.active_vmcs_pa("VM entry")?;
        let vmcs = self.vmcs_store[&pa].clone();
        if !is_resume && vmcs.launch_state == VmcsLaunchState::Launched {
            return self.fail_valid(VMX_ERR_VMLAUNCH_NON_CLEAR, "VMLAUNCH non-clear VMCS");
        }
        if is_resume && vmcs.launch_state == VmcsLaunchState::Clear {
            return self.fail_valid(VMX_ERR_VMRESUME_NON_LAUNCHED, "VMRESUME clear VMCS");
        }
        if let Err(reason) = vmcs.validate_controls_for(self.inner.stage2.max_phys_bits) {
            return self.fail_valid(VMX_ERR_VM_ENTRY_INVALID_CTRL, reason);
        }
        let (ept_on, vpid_on) = (vmcs.ept_enabled(), vmcs.vpid_enabled());
        let new_vpid = if vpid_on {
            vmcs.get_u64(VMCS_VPID) as u16
        } else {
            0
        };
        let guest_cr0 = vmcs.get_u64(VMCS_GUEST_CR0);
        let flush = !vpid_on || new_vpid != self.active_vpid;
        let s1 = &mut self.inner.stage1;
        s1.cr0 = guest_cr0;
        s1.cr4 = vmcs.get_u64(VMCS_GUEST_CR4);
        s1.efer = vmcs.get_u64(VMCS_GUEST_IA32_EFER);
        s1.rflags_ac = (vmcs.get_u64(VMCS_GUEST_RFLAGS) & RFLAGS_AC) != 0;
        s1.reload_cr3(vmcs.get_u64(VMCS_GUEST_CR3), flush);
        if ept_on {
            self.inner.stage2.set_eptp(vmcs.get_u64(VMCS_EPTP));
        }
        self.inner.set_stage1_enabled((guest_cr0 & CR0_PG) != 0);
        self.inner.set_stage2_enabled(ept_on);
        self.active_vpid = new_vpid;
        if let Some(slot) = self.vmcs_store.get_mut(&pa) {
            slot.launch_state = VmcsLaunchState::Launched;
        }
        self.in_guest = true;
        self.last_error = VMX_ERR_NONE;
        Ok(())
    }

    /// Perform a VM exit into VMX root mode, saving guest paging registers and exit metadata.
    pub fn vmexit(&mut self, info: VmxExitInfo) -> Result<(), VmxError> {
        if !self.vmx_enabled || !self.in_guest {
            return Err(VmxError::InvalidMode("not in guest".into()));
        }
        if let Some(vmcs) = self
            .current_vmcs_pa
            .and_then(|pa| self.vmcs_store.get_mut(&pa))
        {
            let s1 = &self.inner.stage1;
            for (field, val) in [
                (VMCS_EXIT_REASON, u64::from(info.reason)),
                (VMCS_EXIT_QUALIFICATION, info.qualification),
                (VMCS_GUEST_PHYSICAL_ADDRESS, info.guest_physical_addr),
                (VMCS_GUEST_LINEAR_ADDRESS, info.guest_linear_addr),
                (VMCS_EXIT_INSN_LEN, u64::from(info.insn_len)),
                (VMCS_GUEST_CR0, s1.cr0),
                (VMCS_GUEST_CR3, s1.cr3),
                (VMCS_GUEST_CR4, s1.cr4),
                (VMCS_GUEST_IA32_EFER, s1.efer),
            ] {
                vmcs.set_internal(field, val);
            }
        }
        if self.active_vpid == 0 {
            self.inner.stage1.invalidate_all();
        }
        self.last_vmexit = Some(info);
        self.in_guest = false;
        Ok(())
    }

    /// Execute `INVEPT` (single-context or all-context EPT TLB invalidation).
    pub fn invept(&mut self, kind: InveptType, eptp: u64) -> Result<(), VmxError> {
        self.require_vmx_root()?;
        if matches!(kind, InveptType::SingleContext)
            && let Err(fault) = validate_eptp_bits(eptp, self.inner.stage2.max_phys_bits, 0)
        {
            return self.fail_valid(VMX_ERR_INVALID_INVEPT_INVVPID_OPERAND, fault.detail);
        }
        self.inner.stage2.invept(kind, eptp);
        self.last_error = VMX_ERR_NONE;
        Ok(())
    }

    /// Execute `INVVPID` (Stage-1 guest TLB invalidation by VPID / linear address).
    pub fn invvpid(&mut self, kind: InvvpidType, vpid: u16, addr: u64) -> Result<(), VmxError> {
        self.require_vmx_root()?;
        if !matches!(kind, InvvpidType::AllContext) && vpid == 0 {
            return self.fail_valid(VMX_ERR_INVALID_INVEPT_INVVPID_OPERAND, "vpid == 0");
        }
        match kind {
            InvvpidType::IndividualAddress => {
                if !self.inner.stage1.is_canonical(addr) {
                    return self.fail_valid(VMX_ERR_INVALID_INVEPT_INVVPID_OPERAND, "bad addr");
                }
                if self.active_vpid == vpid {
                    self.inner.stage1.invlpg(addr);
                }
            }
            InvvpidType::SingleContext if self.active_vpid == vpid => {
                self.inner.stage1.invalidate_all();
            }
            InvvpidType::AllContext if self.active_vpid != 0 => self.inner.stage1.invalidate_all(),
            InvvpidType::SingleContextRetainingGlobals if self.active_vpid == vpid => {
                let (cr4, cr3) = (self.inner.stage1.cr4, self.inner.stage1.cr3);
                self.inner.stage1.cr4 &= !CR4_PCIDE;
                self.inner.stage1.reload_cr3(cr3, false);
                self.inner.stage1.cr4 = cr4;
            }
            _ => {}
        }
        self.last_error = VMX_ERR_NONE;
        Ok(())
    }

    /// Translate `req` through guest `CR3` and 4-level EPT; on Stage-2 EPT fault while in guest
    /// mode, records a [`VMX_EXIT_EPT_VIOLATION`] or [`VMX_EXIT_EPT_MISCONFIG`] VM exit.
    pub fn translate_detailed(
        &mut self,
        req: TranslateRequest,
        mem: &mut dyn PhysMem,
    ) -> Result<TranslationResult, TwoStageFault> {
        match self.inner.translate_detailed(req, mem) {
            Ok(res) => {
                self.last_fault = None;
                Ok(res)
            }
            Err(err) => {
                if let Some(ipa) = err.ipa
                    && self.in_guest
                {
                    let is_mis =
                        matches!(err.fault.kind, Fk::ReservedBit | Fk::MisalignedSuperpage);
                    let s1 = self.inner.is_stage1_enabled();
                    let (reason, qualification) = if is_mis {
                        (VMX_EXIT_EPT_MISCONFIG, 0)
                    } else {
                        let eff = self.inner.stage2.last_violation_eff_perms();
                        (
                            VMX_EXIT_EPT_VIOLATION,
                            encode_ept_qual(req.kind, eff, &err, s1),
                        )
                    };
                    let _ignored = self.vmexit(VmxExitInfo {
                        reason,
                        qualification,
                        guest_physical_addr: ipa,
                        guest_linear_addr: req.vaddr,
                        insn_len: 0,
                    });
                }
                self.last_fault = Some(err.clone());
                Err(err)
            }
        }
    }
    /// Serialize complete [`VmxState`] deterministically.
    pub fn snapshot_bytes(&self) -> Result<Vec<u8>, String> {
        postcard::to_allocvec(self).map_err(|e| e.to_string())
    }
    /// Restore complete [`VmxState`] from bytes produced by [`Self::snapshot_bytes`].
    pub fn restore_bytes(&mut self, data: &[u8]) -> Result<(), String> {
        let (decoded, trailing): (Self, &[u8]) =
            postcard::take_from_bytes(data).map_err(|e| e.to_string())?;
        if !trailing.is_empty() || !decoded.inner.stage2.is_valid_tlb() {
            return Err("invalid VmxState snapshot".to_string());
        }
        *self = decoded;
        Ok(())
    }

    fn read_region_rev(mem: &mut dyn PhysMem, pa: u64) -> Result<u32, VmxError> {
        let mut buf = [0u8; 4];
        mem.read_phys(pa, &mut buf).map_err(VmxError::PhysMem)?;
        Ok(u32::from_le_bytes(buf))
    }
    fn prep_vmcs_op(
        &mut self,
        pa: u64,
        bad: u32,
        vmxon: u32,
        mem: &mut dyn PhysMem,
    ) -> Result<u32, VmxError> {
        self.require_vmx_root()?;
        if !is_valid_region_pa(pa, self.inner.stage2.max_phys_bits) {
            return self.fail_valid(bad, format!("invalid VMCS PA {pa:#x}"));
        }
        if self.vmxon_region_pa == Some(pa) {
            return self.fail_valid(vmxon, "VMCS PA equals VMXON pointer");
        }
        Self::read_region_rev(mem, pa)
    }
    fn active_vmcs_pa(&self, op: &str) -> Result<u64, VmxError> {
        self.require_vmx_root()?;
        self.current_vmcs_pa
            .filter(|pa| self.vmcs_store.contains_key(pa))
            .ok_or_else(|| VmxError::VmFailInvalid(format!("{op}: no VMCS")))
    }
    fn require_vmx_root(&self) -> Result<(), VmxError> {
        if self.vmx_enabled && !self.in_guest {
            Ok(())
        } else {
            Err(VmxError::InvalidMode("not root".into()))
        }
    }
    fn fail_valid<T>(&mut self, code: u32, detail: impl Into<String>) -> Result<T, VmxError> {
        let detail = detail.into();
        self.last_error = code;
        if let Some(vmcs) = self
            .current_vmcs_pa
            .and_then(|pa| self.vmcs_store.get_mut(&pa))
        {
            vmcs.set_internal(VMCS_VM_INSTRUCTION_ERROR, u64::from(code));
        }
        Err(VmxError::VmFailValid { code, detail })
    }
}

impl AddressTranslator for VmxState {
    fn translate(
        &mut self,
        req: TranslateRequest,
        mem: &mut dyn PhysMem,
    ) -> Result<TranslationResult, TranslationFault> {
        self.translate_detailed(req, mem).map_err(|e| e.fault)
    }
    fn invalidate_va(&mut self, vpn: AlignedVpn) {
        self.inner.invalidate_va(vpn);
    }
    fn invalidate_all(&mut self) {
        self.inner.invalidate_all();
    }
    fn fidelity(&self) -> ExecutionFidelity {
        self.inner.fidelity()
    }
    fn snapshot(&self) -> Result<Vec<u8>, String> {
        self.snapshot_bytes()
    }
    fn restore(&mut self, data: &[u8]) -> Result<(), String> {
        self.restore_bytes(data)
    }
}

fn s2(gpa: u64, kind: Fk, level: u8, d: impl Into<String>) -> TranslationFault {
    TranslationFault::s2(gpa, kind, level, d)
}
const fn clamp_phys_bits(bits: u8) -> u8 {
    if bits < 36 {
        36
    } else if bits > 52 {
        52
    } else {
        bits
    }
}
const fn phys_mask_for(bits: u8) -> u64 {
    ((1u64 << clamp_phys_bits(bits)) - 1) & !PAGE_OFFSET_MASK
}
const fn ept_entry_perms(entry: u64) -> Tp {
    Tp::from_bits_truncate(((entry & 0x7) as u8) | Tp::USER.bits())
}
fn validate_eptp_bits(eptp: u64, max_phys_bits: u8, gpa: u64) -> Result<u64, TranslationFault> {
    let (mt, wl) = (
        eptp & EPTP_MEM_TYPE_MASK,
        ((eptp >> EPTP_WALK_LEN_SHIFT) & 0x7) + 1,
    );
    let hi = !((1u64 << clamp_phys_bits(max_phys_bits)) - 1);
    if (mt != EPTP_MEM_TYPE_UC && mt != EPTP_MEM_TYPE_WB) || wl != 4 || (eptp & (0x0f80 | hi)) != 0
    {
        return Err(s2(gpa, Fk::ReservedBit, 4, "bad EPTP"));
    }
    Ok(eptp & phys_mask_for(max_phys_bits))
}
const fn encode_ept_qual(req_kind: AccessKind, eff: Tp, err: &TwoStageFault, s1_on: bool) -> u64 {
    let (base, ak) = match (s1_on, err.s2_phase) {
        (false, _) => (0, req_kind),
        (true, Some(Stage2FaultPhase::Stage1Walk)) => match err.s2_walk_access {
            Some(k) => (EPT_QUAL_GLA_VALID, k),
            None => (EPT_QUAL_GLA_VALID, AccessKind::Read),
        },
        (true, _) => (EPT_QUAL_GLA_VALID | EPT_QUAL_FINAL_TRANSLATION, req_kind),
    };
    let acc = match ak {
        AccessKind::Read | AccessKind::DmaRead => EPT_QUAL_READ,
        AccessKind::Write | AccessKind::DmaWrite => EPT_QUAL_WRITE,
        AccessKind::Exec => EPT_QUAL_EXEC,
    };
    base | acc | (((eff.bits() & 0x7) as u64) << 3)
}
const fn mask_field_width(field: u32, value: u64) -> u64 {
    match (field >> 13) & 0x3 {
        0 => value & 0xffff,
        2 => value & 0xffff_ffff,
        _ => value,
    }
}
const fn is_valid_region_pa(pa: u64, max_phys_bits: u8) -> bool {
    (pa & PAGE_OFFSET_MASK) == 0 && (pa >> clamp_phys_bits(max_phys_bits)) == 0
}
