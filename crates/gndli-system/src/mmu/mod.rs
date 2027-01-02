//! Address translation trait, page-walk memory interface, and 6 architecture subsystems.

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::BTreeMap;

use bitflags::bitflags;
use gndli_core::{Address, AddressSpaceId, AlignedVpn};
use gndli_emu::SoftMmu;
use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::trust::{AccessKind, SecurityState};

pub mod a64_guarded;
pub mod aarch64_el3;
pub mod aarch64_vmsa;
pub mod armv7_lpae;
pub mod armv7_vmsa;
pub mod armv8m_sau;
pub(crate) mod fast_tlb;
pub mod live;
pub mod riscv_hext;
pub mod riscv_sv;
pub mod two_stage;
pub mod x86_paging;
pub mod x86_smm;
pub mod x86_svm;
pub mod x86_vmx;

pub use a64_guarded::{
    Aarch64GuardedExt, GuardedLevel, GuardedPerm, GuardedReturnFrame, RoPhysRange,
};
pub use aarch64_el3::{Aarch64El3, ExceptionFrame, ExceptionLevel, ScrEl3, SmcOutcome};
pub use aarch64_vmsa::{Aarch64Vmsa, Granule};
pub use armv7_lpae::{ARM_TTBCR_EAE, Armv7LpaeMmu};
pub use armv7_vmsa::{ARM_SCTLR_M, Armv7Mmu};
pub use armv8m_sau::{
    Armv8mMpu, Idau, IdauRegion, IdauResult, MpuRegion, NoIdau, Sau, SauAttr, SauRegion,
    SauSecurity, TableIdau,
};
pub use live::{
    Aarch64VaTranslator, Armv7LpaeVaTranslator, Armv7VaTranslator, ChipTranslator, MmuExecCtx,
    RiscvVaTranslator, X86VaTranslator,
};
pub use riscv_hext::{
    HSTATUS_GVA, HSTATUS_HU, HSTATUS_SPV, HSTATUS_SPVP, HSTATUS_VSBE, HSTATUS_VSXL_64,
    HSTATUS_VTSR, HSTATUS_VTVM, HSTATUS_VTW, HgAtpMode, RiscvGStage, RiscvHExtMmu,
};
pub use riscv_sv::{PMP_ENTRIES, Pmp, PmpMatch, RiscvPriv, RiscvSv, SvMode};
pub use two_stage::{
    PageWalkMemory, Stage2FaultPhase, Stage2WalkFault, Stage2WalkMem, TwoStageFault,
    TwoStageTranslator, combine_two_stage_perms,
};
pub use x86_paging::X86Paging;
pub use x86_smm::{
    SMRAMC_D_CLS, SMRAMC_D_LCK, SMRAMC_D_OPEN, SMRAMC_G_SMRAME, SmmSaveState, X86Smm,
};
pub use x86_svm::{
    EFER_SVME, INTERCEPT_CPUID, INTERCEPT_HLT, INTERCEPT_INVLPG, INTERCEPT_IOIO_PROT,
    INTERCEPT_MSR_PROT, INTERCEPT_SHUTDOWN, INTERCEPT_VMMCALL, INTERCEPT_VMRUN, MsrpmBit,
    NPF_ERR_FETCH, NPF_ERR_FINAL_GPA, NPF_ERR_PRESENT, NPF_ERR_RESERVED, NPF_ERR_S1_WALK,
    NPF_ERR_USER, NPF_ERR_WRITE, RFLAGS_AC, SVM_IOPM_SIZE, SVM_MSRPM_SIZE, SvmInterceptEvent,
    SvmNestedMmu, VMCB_NP_ENABLE, VMCB_SIZE, VMEXIT_CPUID, VMEXIT_EXCP_BASE, VMEXIT_HLT,
    VMEXIT_INVALID, VMEXIT_IOIO, VMEXIT_MSR, VMEXIT_NPF, VMEXIT_VMMCALL, VMEXIT_VMRUN, VmExitInfo,
    Vmcb, VmcbControlArea, VmcbSaveArea,
};
pub use x86_vmx::{
    DEFAULT_VMCS_REVISION_ID, EPT_ACCESSED, EPT_DIRTY, EPT_EXEC, EPT_IPAT, EPT_LARGE_PAGE,
    EPT_MEM_TYPE_MASK, EPT_MEM_TYPE_SHIFT, EPT_QUAL_EFF_EXEC, EPT_QUAL_EFF_READ,
    EPT_QUAL_EFF_WRITE, EPT_QUAL_EXEC, EPT_QUAL_FINAL_TRANSLATION, EPT_QUAL_GLA_VALID,
    EPT_QUAL_READ, EPT_QUAL_WRITE, EPT_READ, EPT_WRITE, EPTP_AD_ENABLE, EPTP_MEM_TYPE_MASK,
    EPTP_MEM_TYPE_UC, EPTP_MEM_TYPE_WB, EPTP_WALK_LEN_4, EPTP_WALK_LEN_SHIFT, EptTranslator,
    InveptType, InvvpidType, PIN_CTL_EXT_INTR_EXIT, PIN_CTL_NMI_EXIT, PROC_CTL_HLT_EXIT,
    PROC_CTL_INVLPG_EXIT, PROC_CTL_SECONDARY_CTLS, PROC2_CTL_ENABLE_EPT, PROC2_CTL_ENABLE_VPID,
    PROC2_CTL_UNRESTRICTED_GUEST, VMCS_EPTP, VMCS_EXCEPTION_BITMAP, VMCS_EXIT_INSN_LEN,
    VMCS_EXIT_QUALIFICATION, VMCS_EXIT_REASON, VMCS_GUEST_CR0, VMCS_GUEST_CR3, VMCS_GUEST_CR4,
    VMCS_GUEST_IA32_EFER, VMCS_GUEST_LINEAR_ADDRESS, VMCS_GUEST_PHYSICAL_ADDRESS,
    VMCS_GUEST_RFLAGS, VMCS_GUEST_RIP, VMCS_GUEST_RSP, VMCS_HOST_CR0, VMCS_HOST_CR3, VMCS_HOST_CR4,
    VMCS_HOST_IA32_EFER, VMCS_HOST_RIP, VMCS_HOST_RSP, VMCS_PIN_BASED_CTLS, VMCS_PRIMARY_PROC_CTLS,
    VMCS_REGION_SIZE, VMCS_SECONDARY_PROC_CTLS, VMCS_VM_ENTRY_CTLS, VMCS_VM_EXIT_CTLS,
    VMCS_VM_INSTRUCTION_ERROR, VMCS_VMCS_LINK_POINTER, VMCS_VPID,
    VMX_ERR_INVALID_INVEPT_INVVPID_OPERAND, VMX_ERR_NONE, VMX_ERR_UNSUPPORTED_VMCS_FIELD,
    VMX_ERR_VM_ENTRY_INVALID_CTRL, VMX_ERR_VMCLEAR_INVALID_ADDR, VMX_ERR_VMCLEAR_VMXON_PTR,
    VMX_ERR_VMLAUNCH_NON_CLEAR, VMX_ERR_VMPTRLD_BAD_REV, VMX_ERR_VMPTRLD_INVALID_ADDR,
    VMX_ERR_VMPTRLD_VMXON_PTR, VMX_ERR_VMRESUME_NON_LAUNCHED, VMX_ERR_VMWRITE_RO_FIELD,
    VMX_ERR_VMXON_IN_ROOT, VMX_EXIT_CPUID, VMX_EXIT_EPT_MISCONFIG, VMX_EXIT_EPT_VIOLATION,
    VMX_EXIT_EXCEPTION_NMI, VMX_EXIT_EXT_INTR, VMX_EXIT_HLT, VMX_EXIT_INVLPG, VMX_EXIT_VMCALL,
    Vmcs, VmcsLaunchState, VmxError, VmxExitInfo, VmxState,
};

bitflags! {
    /// Effective permissions returned by a successful [`AddressTranslator::translate`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
    pub struct TranslationPerms: u8 {
        /// Page is readable.
        const READ = 1 << 0;
        /// Page is writable.
        const WRITE = 1 << 1;
        /// Page is executable.
        const EXEC = 1 << 2;
        /// Page is accessible from user/unprivileged mode.
        const USER = 1 << 3;
        /// Translation is global (retained across non-global ASID/PCID/CR3 flushes).
        const GLOBAL = 1 << 4;
    }
}

/// Successful virtual-to-physical (or IOVA-to-PA) translation output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TranslationResult {
    /// Translated physical address.
    pub paddr: u64,
    /// Effective resolved permissions.
    pub perms: TranslationPerms,
    /// Resolved output security state (e.g. after ARM NS table propagation).
    pub security: SecurityState,
    /// Leaf mapping size in bytes (`4 KiB`, `16 KiB`, `64 KiB`, `2 MiB`, `1 GiB`, etc.).
    pub page_size: u64,
    /// `true` if the mapping is global.
    pub global: bool,
}

/// Classification of an address translation, privilege, or security-gate fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TranslationFaultKind {
    /// Virtual address is non-canonical (or outside the active `T0SZ`/`T1SZ` range).
    NonCanonical,
    /// Invalid or non-present descriptor at page-table level `u8`.
    TranslationLevel(u8),
    /// Permission violation (RO write, NX/XN exec, user/supervisor, SMEP/SMAP).
    PermissionDenied,
    /// Reserved descriptor bit was set (e.g. NX with `NXE=0`, high PPN, `R=0 W=1`).
    ReservedBit,
    /// Block/superpage descriptor output address is not aligned to its page size.
    MisalignedSuperpage,
    /// Access (`A`/`AF`) or dirty (`D`) flag was clear.
    AccessFlag,
    /// Output or input address exceeded supported physical address width.
    AddressSize,
    /// Backing physical memory read/write failed while walking page tables.
    ExternalAbort,
    /// Stage-2 translation fault (either during a Stage-1 table walk or final IPA).
    Stage2Fault,
    /// TrustZone, SAU/IDAU, EL3, or SMM/SMRAM security violation.
    SecurityViolation,
    /// RISC-V PMP check denied the physical access.
    PmpFault,
    /// Translator or feature is disabled/invalid in the current mode.
    Disabled,
}

/// Typed fault produced by an [`AddressTranslator`] or security-domain check.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error, Serialize, Deserialize)]
#[error("translation fault ({kind:?}, stage {stage}, level {level}) at {vaddr:#x}: {detail}")]
pub struct TranslationFault {
    /// Faulting virtual, intermediate-physical, or physical address.
    pub vaddr: u64,
    /// Fault classification.
    pub kind: TranslationFaultKind,
    /// Page-table level where the fault occurred (`0` if not level-specific).
    pub level: u8,
    /// Translation stage (`1` or `2`).
    pub stage: u8,
    /// Human-readable diagnostic message.
    pub detail: String,
}

impl TranslationFault {
    /// Construct a stage-1 [`TranslationFault`].
    #[must_use]
    pub fn s1(
        vaddr: u64,
        kind: TranslationFaultKind,
        level: u8,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            vaddr,
            kind,
            level,
            stage: 1,
            detail: detail.into(),
        }
    }

    /// Construct a stage-2 [`TranslationFault`].
    #[must_use]
    pub fn s2(
        vaddr: u64,
        kind: TranslationFaultKind,
        level: u8,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            vaddr,
            kind,
            level,
            stage: 2,
            detail: detail.into(),
        }
    }
}

/// Physical memory interface consumed by page-table walkers and `SmmuV3`.
pub trait PhysMem {
    /// Read `buf.len()` bytes from physical address `paddr`.
    fn read_phys(&mut self, paddr: u64, buf: &mut [u8]) -> Result<(), String>;

    /// Write `data` to physical address `paddr` (used for hardware A/D updates and DMA).
    fn write_phys(&mut self, paddr: u64, data: &[u8]) -> Result<(), String>;

    /// Convenience little-endian 64-bit descriptor read.
    fn read_u64_le(&mut self, paddr: u64) -> Result<u64, String> {
        let mut buf = [0u8; 8];
        self.read_phys(paddr, &mut buf)?;
        Ok(u64::from_le_bytes(buf))
    }

    /// Convenience little-endian 64-bit descriptor write.
    fn write_u64_le(&mut self, paddr: u64, val: u64) -> Result<(), String> {
        self.write_phys(paddr, &val.to_le_bytes())
    }
}

/// Deterministic sparse physical memory backed by a [`BTreeMap`] (ideal for offline tests).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparsePhysMem {
    bytes: BTreeMap<u64, u8>,
}

impl SparsePhysMem {
    /// Create an empty sparse physical memory.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Write a little-endian 64-bit value at `paddr`.
    pub fn set_u64_le(&mut self, paddr: u64, val: u64) {
        self.write_slice(paddr, &val.to_le_bytes());
    }

    /// Write raw `data` starting at `paddr`.
    pub fn write_slice(&mut self, paddr: u64, data: &[u8]) {
        for (i, &b) in data.iter().enumerate() {
            if let Some(addr) = paddr.checked_add(i as u64) {
                let _prev = self.bytes.insert(addr, b);
            }
        }
    }

    /// Read a byte (returning `0` if uninitialized).
    #[must_use]
    pub fn get_u8(&self, paddr: u64) -> u8 {
        self.bytes.get(&paddr).copied().unwrap_or(0)
    }
}

impl PhysMem for SparsePhysMem {
    fn read_phys(&mut self, paddr: u64, buf: &mut [u8]) -> Result<(), String> {
        for (i, slot) in buf.iter_mut().enumerate() {
            let addr = paddr
                .checked_add(i as u64)
                .ok_or_else(|| format!("physical address overflow at {paddr:#x}+{i}"))?;
            *slot = self.bytes.get(&addr).copied().unwrap_or(0);
        }
        Ok(())
    }

    fn write_phys(&mut self, paddr: u64, data: &[u8]) -> Result<(), String> {
        for (i, &b) in data.iter().enumerate() {
            let addr = paddr
                .checked_add(i as u64)
                .ok_or_else(|| format!("physical address overflow at {paddr:#x}+{i}"))?;
            let _prev = self.bytes.insert(addr, b);
        }
        Ok(())
    }
}

/// Adapter exposing a [`gndli_emu::SoftMmu`] address space as [`PhysMem`].
pub struct SoftMmuPhys<'a> {
    /// Target SoftMMU.
    pub mmu: &'a mut SoftMmu,
    /// Target address space identifier.
    pub space: AddressSpaceId,
}

impl fmt::Debug for SoftMmuPhys<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SoftMmuPhys")
            .field("space", &self.space)
            .finish()
    }
}

impl PhysMem for SoftMmuPhys<'_> {
    fn read_phys(&mut self, paddr: u64, buf: &mut [u8]) -> Result<(), String> {
        self.mmu
            .read_phys_raw(Address::new(self.space, paddr), buf)
            .map_err(|e| e.to_string())
    }

    fn write_phys(&mut self, paddr: u64, data: &[u8]) -> Result<(), String> {
        self.mmu
            .write_phys_raw(Address::new(self.space, paddr), data)
            .map_err(|e| e.to_string())
    }
}

/// Access request context passed into [`AddressTranslator::translate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TranslateRequest {
    /// Virtual (or IOVA) address to translate.
    pub vaddr: u64,
    /// Access category (read, write, exec, DMA).
    pub kind: AccessKind,
    /// Architectural privilege level (`0` = user, `1` = supervisor, `2` = EL2, `3` = EL3/M).
    pub priv_level: u8,
    /// Caller security state.
    pub security: SecurityState,
}

/// Uniform trait for CPU MMUs and IOMMU translation units.
pub trait AddressTranslator: Send + Sync {
    /// Translate `req` using `mem` for page-table walks.
    fn translate(
        &mut self,
        req: TranslateRequest,
        mem: &mut dyn PhysMem,
    ) -> Result<TranslationResult, TranslationFault>;

    /// Invalidate cached TLB entries covering the 4 KiB-aligned page `vpn` (including globals).
    fn invalidate_va(&mut self, vpn: AlignedVpn);

    /// Invalidate all cached TLB entries (including global entries).
    fn invalidate_all(&mut self);

    /// Return the honest modeling fidelity of this translator.
    fn fidelity(&self) -> ExecutionFidelity;

    /// Serialize translator registers and TLB state.
    fn snapshot(&self) -> Result<Vec<u8>, String>;

    /// Restore translator registers and TLB state.
    fn restore(&mut self, data: &[u8]) -> Result<(), String>;
}
