// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room `x86_64` AMD SVM (`VMCB`, `VMRUN`/`#VMEXIT`, and Nested Page Tables).
//!
//! Models the architectural 4 KiB [`Vmcb`] control and state-save areas, `VMRUN` canonical
//! consistency checks, `CPUID`/`HLT`/`IOIO` (IOPM bitmap)/`MSR` (MSRPM bitmap)/`VMRUN`/
//! `VMMCALL`/exception intercept checks, and 4-level Nested Page Tables (`nCR3` `GPA -> HPA`)
//! built directly on [`TwoStageTranslator<X86Paging, X86Paging>`].

#![forbid(unsafe_code)]

use gndli_core::AlignedVpn;
use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::mmu::two_stage::{Stage2FaultPhase, TwoStageFault, TwoStageTranslator};
use crate::mmu::x86_paging::{CR0_PG, CR0_WP, CR4_PAE, CR4_PCIDE, EFER_LME, EFER_NXE, X86Paging};
use crate::mmu::{
    AddressTranslator, PhysMem, TranslateRequest, TranslationFault, TranslationFaultKind,
    TranslationResult,
};
use crate::trust::AccessKind;

/// Architectural size of one AMD SVM Virtual Machine Control Block (`4 KiB`).
// PUBLIC-SDK: AMD SVM VMCB size constant.
pub const VMCB_SIZE: usize = 4096;
/// Architectural size of the AMD SVM I/O permissions map (`12 KiB`, three 4 KiB pages).
// PUBLIC-SDK: AMD SVM IOPM size constant.
pub const SVM_IOPM_SIZE: usize = 3 * VMCB_SIZE;
/// Architectural size of the AMD SVM MSR permissions map (`8 KiB`, two 4 KiB pages).
// PUBLIC-SDK: AMD SVM MSRPM size constant.
pub const SVM_MSRPM_SIZE: usize = 2 * VMCB_SIZE;

/// `IA32_EFER.SVME` (bit 12): Secure Virtual Machine enable.
// PUBLIC-SDK: AMD SVM EFER.SVME bit constant.
pub const EFER_SVME: u64 = 1 << 12;
/// `RFLAGS.AC` (bit 18): alignment check flag mirrored into guest `X86Paging`.
// PUBLIC-SDK: x86 RFLAGS.AC bit constant.
pub const RFLAGS_AC: u64 = 1 << 18;
/// `RFLAGS` reserved bit 1 (always set).
const RFLAGS_RESERVED_ONE: u64 = 1 << 1;

/// `VMCB` control-area `np_enable` bit 0: enable Nested Paging (`nCR3`).
// PUBLIC-SDK: AMD SVM VMCB nested-paging enable bit.
pub const VMCB_NP_ENABLE: u64 = 1 << 0;

/// Intercept vector 3 (`0x00C`) bit 18: intercept `CPUID`.
// PUBLIC-SDK: AMD SVM CPUID intercept bit.
pub const INTERCEPT_CPUID: u32 = 1 << 18;
/// Intercept vector 3 (`0x00C`) bit 24: intercept `HLT`.
// PUBLIC-SDK: AMD SVM HLT intercept bit.
pub const INTERCEPT_HLT: u32 = 1 << 24;
/// Intercept vector 3 (`0x00C`) bit 25: intercept `INVLPG`.
// PUBLIC-SDK: AMD SVM INVLPG intercept bit.
pub const INTERCEPT_INVLPG: u32 = 1 << 25;
/// Intercept vector 3 (`0x00C`) bit 27: enable IOPM bitmap checks for `IN`/`OUT`.
// PUBLIC-SDK: AMD SVM IOIO_PROT intercept bit.
pub const INTERCEPT_IOIO_PROT: u32 = 1 << 27;
/// Intercept vector 3 (`0x00C`) bit 28: enable MSRPM bitmap checks for `RDMSR`/`WRMSR`.
// PUBLIC-SDK: AMD SVM MSR_PROT intercept bit.
pub const INTERCEPT_MSR_PROT: u32 = 1 << 28;
/// Intercept vector 3 (`0x00C`) bit 31: intercept shutdown.
// PUBLIC-SDK: AMD SVM shutdown intercept bit.
pub const INTERCEPT_SHUTDOWN: u32 = 1 << 31;

/// Intercept vector 4 (`0x010`) bit 0: intercept `VMRUN` (required by AMD APM §15.5.1).
// PUBLIC-SDK: AMD SVM VMRUN intercept bit.
pub const INTERCEPT_VMRUN: u32 = 1 << 0;
/// Intercept vector 4 (`0x010`) bit 1: intercept `VMMCALL`.
// PUBLIC-SDK: AMD SVM VMMCALL intercept bit.
pub const INTERCEPT_VMMCALL: u32 = 1 << 1;

/// `#VMEXIT` code: invalid guest state detected by `VMRUN` (`-1`).
// PUBLIC-SDK: AMD SVM VMEXIT_INVALID code.
pub const VMEXIT_INVALID: u64 = u64::MAX;
/// `#VMEXIT` code base for intercepted exceptions (`0x40 + vector`).
// PUBLIC-SDK: AMD SVM VMEXIT_EXCP_BASE code.
pub const VMEXIT_EXCP_BASE: u64 = 0x40;
/// `#VMEXIT` code: `CPUID` intercepted.
// PUBLIC-SDK: AMD SVM VMEXIT_CPUID code.
pub const VMEXIT_CPUID: u64 = 0x72;
/// `#VMEXIT` code: `HLT` intercepted.
// PUBLIC-SDK: AMD SVM VMEXIT_HLT code.
pub const VMEXIT_HLT: u64 = 0x78;
/// `#VMEXIT` code: `IN`/`OUT` intercepted via IOPM.
// PUBLIC-SDK: AMD SVM VMEXIT_IOIO code.
pub const VMEXIT_IOIO: u64 = 0x7b;
/// `#VMEXIT` code: `RDMSR`/`WRMSR` intercepted via MSRPM.
// PUBLIC-SDK: AMD SVM VMEXIT_MSR code.
pub const VMEXIT_MSR: u64 = 0x7c;
/// `#VMEXIT` code: nested `VMRUN` intercepted.
// PUBLIC-SDK: AMD SVM VMEXIT_VMRUN code.
pub const VMEXIT_VMRUN: u64 = 0x80;
/// `#VMEXIT` code: `VMMCALL` intercepted.
// PUBLIC-SDK: AMD SVM VMEXIT_VMMCALL code.
pub const VMEXIT_VMMCALL: u64 = 0x81;
/// `#VMEXIT` code: Nested Page Fault (`NPF`).
// PUBLIC-SDK: AMD SVM VMEXIT_NPF code.
pub const VMEXIT_NPF: u64 = 0x400;

/// NPF `exit_info1` bit 0: nested page was present (permission/reserved fault).
// PUBLIC-SDK: AMD SVM NPF error-code bit.
pub const NPF_ERR_PRESENT: u64 = 1 << 0;
/// NPF `exit_info1` bit 1: faulting access was a write.
// PUBLIC-SDK: AMD SVM NPF error-code bit.
pub const NPF_ERR_WRITE: u64 = 1 << 1;
/// NPF `exit_info1` bit 2: user-mode access (always set for NPT accesses).
// PUBLIC-SDK: AMD SVM NPF error-code bit.
pub const NPF_ERR_USER: u64 = 1 << 2;
/// NPF `exit_info1` bit 3: reserved bit or misaligned superpage violation.
// PUBLIC-SDK: AMD SVM NPF error-code bit.
pub const NPF_ERR_RESERVED: u64 = 1 << 3;
/// NPF `exit_info1` bit 4: faulting access was an instruction fetch.
// PUBLIC-SDK: AMD SVM NPF error-code bit.
pub const NPF_ERR_FETCH: u64 = 1 << 4;
/// NPF `exit_info1` bit 32: fault occurred translating the final guest physical address.
// PUBLIC-SDK: AMD SVM NPF error-code bit.
pub const NPF_ERR_FINAL_GPA: u64 = 1 << 32;
/// NPF `exit_info1` bit 33: fault occurred translating a guest page-table descriptor (`S1PTW`).
// PUBLIC-SDK: AMD SVM NPF error-code bit.
pub const NPF_ERR_S1_WALK: u64 = 1 << 33;

/// `VMCB` `tlb_control` value: flush entire TLB on `VMRUN`.
const TLB_CTRL_FLUSH_ALL: u8 = 0x01;
/// `VMCB` `tlb_control` value: flush this guest ASID's TLB entries on `VMRUN`.
const TLB_CTRL_FLUSH_ASID: u8 = 0x03;
/// `VMCB` `tlb_control` value: flush this guest ASID's non-global TLB entries (AMD APM §15.16).
const TLB_CTRL_FLUSH_ASID_NONGLOBAL: u8 = 0x07;
/// `CR3` bit 63 (`PCIDE` no-flush hint), cleared when `VMRUN` explicitly requests a flush.
const CR3_NO_FLUSH_BIT: u64 = 1 << 63;

const PAGE_OFFSET_MASK: u64 = AlignedVpn::PAGE_SIZE - 1;
const PAGE_BASE_MASK: u64 = AlignedVpn::PAGE_MASK;
const X86_PF_VECTOR: u8 = 14;
const MAX_EXCEPTION_VECTOR: u8 = 32;
const NPT_PRIV_LEVEL_USER: u8 = 0;
const DEFAULT_GUEST_ASID: u32 = 1;
const BITS_PER_BYTE: u64 = 8;
const BITS_PER_MSR: u64 = 2;

const IOIO_TYPE_IN: u64 = 1 << 0;
const IOIO_SZ8: u64 = 1 << 4;
const IOIO_SZ16: u64 = 1 << 5;
const IOIO_SZ32: u64 = 1 << 6;
const IOIO_PORT_SHIFT: u32 = 16;

const MSR_RANGE0_END: u32 = 0x0000_1fff;
const MSR_RANGE1_START: u32 = 0xc000_0000;
const MSR_RANGE1_END: u32 = 0xc000_1fff;
const MSR_RANGE2_START: u32 = 0xc001_0000;
const MSR_RANGE2_END: u32 = 0xc001_1fff;
const MSRPM_RANGE_BYTES: u64 = 0x0800;

// Architectural VMCB control-area offsets (AMD64 APM Vol. 2, Appendix B).
const OFF_INTERCEPT_CR_READ: usize = 0x000;
const OFF_INTERCEPT_CR_WRITE: usize = 0x002;
const OFF_INTERCEPT_DR_READ: usize = 0x004;
const OFF_INTERCEPT_DR_WRITE: usize = 0x006;
const OFF_INTERCEPT_EXCEPTIONS: usize = 0x008;
const OFF_INTERCEPT_VEC3: usize = 0x00c;
const OFF_INTERCEPT_VEC4: usize = 0x010;
const OFF_IOPM_BASE_PA: usize = 0x040;
const OFF_MSRPM_BASE_PA: usize = 0x048;
const OFF_TSC_OFFSET: usize = 0x050;
const OFF_GUEST_ASID: usize = 0x058;
const OFF_TLB_CONTROL: usize = 0x05c;
const OFF_V_INTR: usize = 0x060;
const OFF_INTERRUPT_SHADOW: usize = 0x068;
const OFF_EXIT_CODE: usize = 0x070;
const OFF_EXIT_INFO1: usize = 0x078;
const OFF_EXIT_INFO2: usize = 0x080;
const OFF_EXIT_INT_INFO: usize = 0x088;
const OFF_NP_ENABLE: usize = 0x090;
const OFF_EVENT_INJ: usize = 0x0a8;
const OFF_N_CR3: usize = 0x0b0;
const OFF_CLEAN_BITS: usize = 0x0c0;
const OFF_NEXT_RIP: usize = 0x0c8;

// Architectural VMCB state-save-area offsets (base 0x400 + offset).
const OFF_SAVE_CPL: usize = 0x4cb;
const OFF_SAVE_EFER: usize = 0x4d0;
const OFF_SAVE_CR4: usize = 0x548;
const OFF_SAVE_CR3: usize = 0x550;
const OFF_SAVE_CR0: usize = 0x558;
const OFF_SAVE_DR7: usize = 0x560;
const OFF_SAVE_DR6: usize = 0x568;
const OFF_SAVE_RFLAGS: usize = 0x570;
const OFF_SAVE_RIP: usize = 0x578;
const OFF_SAVE_RSP: usize = 0x5d8;
const OFF_SAVE_RAX: usize = 0x5f8;
const OFF_SAVE_STAR: usize = 0x600;
const OFF_SAVE_LSTAR: usize = 0x608;
const OFF_SAVE_CSTAR: usize = 0x610;
const OFF_SAVE_SFMASK: usize = 0x618;
const OFF_SAVE_KERNEL_GS_BASE: usize = 0x620;
const OFF_SAVE_G_PAT: usize = 0x668;

/// Control area of an AMD SVM [`Vmcb`] (`0x000..0x400`).
// PUBLIC-SDK: AMD SVM VMCB control-area fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VmcbControlArea {
    /// CR0..CR15 read intercept bitmap (`0x000`).
    pub intercept_cr_read: u16,
    /// CR0..CR15 write intercept bitmap (`0x002`).
    pub intercept_cr_write: u16,
    /// DR0..DR15 read intercept bitmap (`0x004`).
    pub intercept_dr_read: u16,
    /// DR0..DR15 write intercept bitmap (`0x006`).
    pub intercept_dr_write: u16,
    /// Exception vectors `0..31` intercept bitmap (`0x008`).
    pub intercept_exceptions: u32,
    /// Instruction intercept vector 3 (`0x00C`: `CPUID`, `HLT`, `IOIO_PROT`, `MSR_PROT`, ...).
    pub intercept_vec3: u32,
    /// Instruction intercept vector 4 (`0x010`: `VMRUN`, `VMMCALL`, ...).
    pub intercept_vec4: u32,
    /// Physical base address of the 12 KiB I/O permissions map (`0x040`).
    pub iopm_base_pa: u64,
    /// Physical base address of the 8 KiB MSR permissions map (`0x048`).
    pub msrpm_base_pa: u64,
    /// Guest TSC offset (`0x050`).
    pub tsc_offset: u64,
    /// Non-zero guest address-space identifier (`0x058`; `0` is reserved for the host).
    pub guest_asid: u32,
    /// TLB control byte (`0x05C`).
    pub tlb_control: u8,
    /// Virtual interrupt control word (`0x060`).
    pub v_intr: u64,
    /// Interrupt shadow / guest interrupt mask (`0x068`).
    pub interrupt_shadow: u64,
    /// Last `#VMEXIT` reason code (`0x070`).
    pub exit_code: u64,
    /// Last `#VMEXIT` auxiliary info 1 (`0x078`).
    pub exit_info1: u64,
    /// Last `#VMEXIT` auxiliary info 2 (`0x080`).
    pub exit_info2: u64,
    /// Last `#VMEXIT` interrupt info (`0x088`).
    pub exit_int_info: u64,
    /// Nested paging enable flags (`0x090`, bit 0 = [`VMCB_NP_ENABLE`]).
    pub np_enable: u64,
    /// Event injection word (`0x0A8`).
    pub event_inj: u64,
    /// Nested CR3 physical base address for 4-level `GPA -> HPA` paging (`0x0B0`).
    pub n_cr3: u64,
    /// VMCB clean-bits cache hint (`0x0C0`).
    pub clean_bits: u32,
    /// Next sequential RIP saved on `#VMEXIT` (`0x0C8`).
    pub next_rip: u64,
}

impl Default for VmcbControlArea {
    fn default() -> Self {
        Self {
            intercept_cr_read: 0,
            intercept_cr_write: 0,
            intercept_dr_read: 0,
            intercept_dr_write: 0,
            intercept_exceptions: 0,
            intercept_vec3: 0,
            intercept_vec4: INTERCEPT_VMRUN,
            iopm_base_pa: 0,
            msrpm_base_pa: 0,
            tsc_offset: 0,
            guest_asid: DEFAULT_GUEST_ASID,
            tlb_control: 0,
            v_intr: 0,
            interrupt_shadow: 0,
            exit_code: 0,
            exit_info1: 0,
            exit_info2: 0,
            exit_int_info: 0,
            np_enable: 0,
            event_inj: 0,
            n_cr3: 0,
            clean_bits: 0,
            next_rip: 0,
        }
    }
}

/// Guest state-save area of an AMD SVM [`Vmcb`] (`0x400..0x1000`).
// PUBLIC-SDK: AMD SVM VMCB state-save-area fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VmcbSaveArea {
    /// Guest current privilege level (`0x4CB`).
    pub cpl: u8,
    /// Guest `IA32_EFER` (`0x4D0`).
    pub efer: u64,
    /// Guest `CR4` (`0x548`).
    pub cr4: u64,
    /// Guest `CR3` (`0x550`).
    pub cr3: u64,
    /// Guest `CR0` (`0x558`).
    pub cr0: u64,
    /// Guest `DR7` (`0x560`).
    pub dr7: u64,
    /// Guest `DR6` (`0x568`).
    pub dr6: u64,
    /// Guest `RFLAGS` (`0x570`).
    pub rflags: u64,
    /// Guest `RIP` (`0x578`).
    pub rip: u64,
    /// Guest `RSP` (`0x5D8`).
    pub rsp: u64,
    /// Guest `RAX` (`0x5F8`).
    pub rax: u64,
    /// Guest `STAR` MSR (`0x600`).
    pub star: u64,
    /// Guest `LSTAR` MSR (`0x608`).
    pub lstar: u64,
    /// Guest `CSTAR` MSR (`0x610`).
    pub cstar: u64,
    /// Guest `SFMASK` MSR (`0x618`).
    pub sfmask: u64,
    /// Guest `KERNEL_GS_BASE` MSR (`0x620`).
    pub kernel_gs_base: u64,
    /// Guest `PAT` MSR (`0x668`).
    pub g_pat: u64,
}

impl Default for VmcbSaveArea {
    fn default() -> Self {
        Self {
            cpl: 0,
            efer: EFER_SVME | EFER_LME | EFER_NXE,
            cr4: CR4_PAE,
            cr3: 0,
            cr0: CR0_PG | CR0_WP,
            dr7: 0,
            dr6: 0,
            rflags: RFLAGS_RESERVED_ONE,
            rip: 0,
            rsp: 0,
            rax: 0,
            star: 0,
            lstar: 0,
            cstar: 0,
            sfmask: 0,
            kernel_gs_base: 0,
            g_pat: 0,
        }
    }
}

/// Guest event checked against a [`Vmcb`]'s intercept bitmaps.
// PUBLIC-SDK: AMD SVM intercept check event enum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SvmInterceptEvent {
    /// Guest executed `CPUID`.
    Cpuid,
    /// Guest executed `HLT`.
    Hlt,
    /// Guest executed an `IN` or `OUT` port access.
    Ioio {
        /// Starting 16-bit I/O port number.
        port: u16,
        /// `true` for `IN`, `false` for `OUT`.
        is_read: bool,
        /// Access width in bytes (`1`, `2`, or `4`).
        size_bytes: u8,
    },
    /// Guest executed `RDMSR` or `WRMSR`.
    Msr {
        /// 32-bit MSR index (`ECX`).
        msr: u32,
        /// `true` for `WRMSR`, `false` for `RDMSR`.
        is_write: bool,
    },
    /// Guest executed nested `VMRUN`.
    Vmrun,
    /// Guest executed `VMMCALL`.
    Vmmcall,
    /// Guest raised architectural exception `vector`.
    Exception {
        /// Exception vector (`0..31`).
        vector: u8,
        /// Optional exception error code (written to `exit_info1`).
        error_code: u64,
        /// Optional faulting address (e.g. `CR2` for `#PF`, written to `exit_info2`).
        fault_addr: u64,
    },
    /// Nested Page Fault encountered while translating `gpa`.
    NestedPageFault {
        /// Faulting guest-physical address (`exit_info2`).
        gpa: u64,
        /// Encoded NPF error code (`exit_info1`).
        error_code: u64,
    },
}

/// Structured `#VMEXIT` record captured into [`VmcbControlArea`].
// PUBLIC-SDK: AMD SVM VMEXIT summary struct.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VmExitInfo {
    /// Architectural `#VMEXIT` code (`VMEXIT_*`).
    pub code: u64,
    /// `EXITINFO1` payload.
    pub info1: u64,
    /// `EXITINFO2` payload.
    pub info2: u64,
    /// `EXITINTINFO` payload.
    pub int_info: u64,
}

impl VmExitInfo {
    /// Construct a [`VmExitInfo`] with zeroed `int_info`.
    #[must_use]
    pub const fn new(code: u64, info1: u64, info2: u64) -> Self {
        Self {
            code,
            info1,
            info2,
            int_info: 0,
        }
    }
}

/// Architectural 4 KiB AMD SVM Virtual Machine Control Block (`VMCB`).
// PUBLIC-SDK: AMD SVM VMCB wrapper with 4 KiB serialization and intercept evaluation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Vmcb {
    /// Control area (`0x000..0x400`).
    pub control: VmcbControlArea,
    /// State-save area (`0x400..0x1000`).
    pub save: VmcbSaveArea,
}

impl Vmcb {
    /// Construct a valid default long-mode [`Vmcb`] (`guest_asid = 1`, `INTERCEPT_VMRUN`,
    /// `EFER.SVME | LME | NXE`, `CR0.PG | WP`, `CR4.PAE`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Return `true` when Nested Paging (`np_enable.NP`) is enabled.
    #[must_use]
    pub const fn nested_paging_enabled(&self) -> bool {
        (self.control.np_enable & VMCB_NP_ENABLE) != 0
    }

    /// Serialize this `VMCB` into its 4 KiB little-endian architectural layout.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = vec![0u8; VMCB_SIZE];
        put_u16(
            &mut buf,
            OFF_INTERCEPT_CR_READ,
            self.control.intercept_cr_read,
        );
        put_u16(
            &mut buf,
            OFF_INTERCEPT_CR_WRITE,
            self.control.intercept_cr_write,
        );
        put_u16(
            &mut buf,
            OFF_INTERCEPT_DR_READ,
            self.control.intercept_dr_read,
        );
        put_u16(
            &mut buf,
            OFF_INTERCEPT_DR_WRITE,
            self.control.intercept_dr_write,
        );
        put_u32(
            &mut buf,
            OFF_INTERCEPT_EXCEPTIONS,
            self.control.intercept_exceptions,
        );
        put_u32(&mut buf, OFF_INTERCEPT_VEC3, self.control.intercept_vec3);
        put_u32(&mut buf, OFF_INTERCEPT_VEC4, self.control.intercept_vec4);
        put_u64(&mut buf, OFF_IOPM_BASE_PA, self.control.iopm_base_pa);
        put_u64(&mut buf, OFF_MSRPM_BASE_PA, self.control.msrpm_base_pa);
        put_u64(&mut buf, OFF_TSC_OFFSET, self.control.tsc_offset);
        put_u32(&mut buf, OFF_GUEST_ASID, self.control.guest_asid);
        buf[OFF_TLB_CONTROL] = self.control.tlb_control;
        put_u64(&mut buf, OFF_V_INTR, self.control.v_intr);
        put_u64(
            &mut buf,
            OFF_INTERRUPT_SHADOW,
            self.control.interrupt_shadow,
        );
        put_u64(&mut buf, OFF_EXIT_CODE, self.control.exit_code);
        put_u64(&mut buf, OFF_EXIT_INFO1, self.control.exit_info1);
        put_u64(&mut buf, OFF_EXIT_INFO2, self.control.exit_info2);
        put_u64(&mut buf, OFF_EXIT_INT_INFO, self.control.exit_int_info);
        put_u64(&mut buf, OFF_NP_ENABLE, self.control.np_enable);
        put_u64(&mut buf, OFF_EVENT_INJ, self.control.event_inj);
        put_u64(&mut buf, OFF_N_CR3, self.control.n_cr3);
        put_u32(&mut buf, OFF_CLEAN_BITS, self.control.clean_bits);
        put_u64(&mut buf, OFF_NEXT_RIP, self.control.next_rip);

        buf[OFF_SAVE_CPL] = self.save.cpl;
        put_u64(&mut buf, OFF_SAVE_EFER, self.save.efer);
        put_u64(&mut buf, OFF_SAVE_CR4, self.save.cr4);
        put_u64(&mut buf, OFF_SAVE_CR3, self.save.cr3);
        put_u64(&mut buf, OFF_SAVE_CR0, self.save.cr0);
        put_u64(&mut buf, OFF_SAVE_DR7, self.save.dr7);
        put_u64(&mut buf, OFF_SAVE_DR6, self.save.dr6);
        put_u64(&mut buf, OFF_SAVE_RFLAGS, self.save.rflags);
        put_u64(&mut buf, OFF_SAVE_RIP, self.save.rip);
        put_u64(&mut buf, OFF_SAVE_RSP, self.save.rsp);
        put_u64(&mut buf, OFF_SAVE_RAX, self.save.rax);
        put_u64(&mut buf, OFF_SAVE_STAR, self.save.star);
        put_u64(&mut buf, OFF_SAVE_LSTAR, self.save.lstar);
        put_u64(&mut buf, OFF_SAVE_CSTAR, self.save.cstar);
        put_u64(&mut buf, OFF_SAVE_SFMASK, self.save.sfmask);
        put_u64(&mut buf, OFF_SAVE_KERNEL_GS_BASE, self.save.kernel_gs_base);
        put_u64(&mut buf, OFF_SAVE_G_PAT, self.save.g_pat);
        buf
    }

    /// Decode a `VMCB` from a 4 KiB little-endian slice.
    pub fn from_bytes(buf: &[u8]) -> Result<Self, String> {
        if buf.len() != VMCB_SIZE {
            return Err(format!(
                "invalid VMCB buffer length {}, expected {VMCB_SIZE}",
                buf.len()
            ));
        }
        Ok(Self {
            control: VmcbControlArea {
                intercept_cr_read: get_u16(buf, OFF_INTERCEPT_CR_READ),
                intercept_cr_write: get_u16(buf, OFF_INTERCEPT_CR_WRITE),
                intercept_dr_read: get_u16(buf, OFF_INTERCEPT_DR_READ),
                intercept_dr_write: get_u16(buf, OFF_INTERCEPT_DR_WRITE),
                intercept_exceptions: get_u32(buf, OFF_INTERCEPT_EXCEPTIONS),
                intercept_vec3: get_u32(buf, OFF_INTERCEPT_VEC3),
                intercept_vec4: get_u32(buf, OFF_INTERCEPT_VEC4),
                iopm_base_pa: get_u64(buf, OFF_IOPM_BASE_PA),
                msrpm_base_pa: get_u64(buf, OFF_MSRPM_BASE_PA),
                tsc_offset: get_u64(buf, OFF_TSC_OFFSET),
                guest_asid: get_u32(buf, OFF_GUEST_ASID),
                tlb_control: buf[OFF_TLB_CONTROL],
                v_intr: get_u64(buf, OFF_V_INTR),
                interrupt_shadow: get_u64(buf, OFF_INTERRUPT_SHADOW),
                exit_code: get_u64(buf, OFF_EXIT_CODE),
                exit_info1: get_u64(buf, OFF_EXIT_INFO1),
                exit_info2: get_u64(buf, OFF_EXIT_INFO2),
                exit_int_info: get_u64(buf, OFF_EXIT_INT_INFO),
                np_enable: get_u64(buf, OFF_NP_ENABLE),
                event_inj: get_u64(buf, OFF_EVENT_INJ),
                n_cr3: get_u64(buf, OFF_N_CR3),
                clean_bits: get_u32(buf, OFF_CLEAN_BITS),
                next_rip: get_u64(buf, OFF_NEXT_RIP),
            },
            save: VmcbSaveArea {
                cpl: buf[OFF_SAVE_CPL],
                efer: get_u64(buf, OFF_SAVE_EFER),
                cr4: get_u64(buf, OFF_SAVE_CR4),
                cr3: get_u64(buf, OFF_SAVE_CR3),
                cr0: get_u64(buf, OFF_SAVE_CR0),
                dr7: get_u64(buf, OFF_SAVE_DR7),
                dr6: get_u64(buf, OFF_SAVE_DR6),
                rflags: get_u64(buf, OFF_SAVE_RFLAGS),
                rip: get_u64(buf, OFF_SAVE_RIP),
                rsp: get_u64(buf, OFF_SAVE_RSP),
                rax: get_u64(buf, OFF_SAVE_RAX),
                star: get_u64(buf, OFF_SAVE_STAR),
                lstar: get_u64(buf, OFF_SAVE_LSTAR),
                cstar: get_u64(buf, OFF_SAVE_CSTAR),
                sfmask: get_u64(buf, OFF_SAVE_SFMASK),
                kernel_gs_base: get_u64(buf, OFF_SAVE_KERNEL_GS_BASE),
                g_pat: get_u64(buf, OFF_SAVE_G_PAT),
            },
        })
    }

    /// Read a 4 KiB-aligned `VMCB` from host physical memory `mem`.
    pub fn read_from(mem: &mut dyn PhysMem, vmcb_pa: u64) -> Result<Self, String> {
        if (vmcb_pa & PAGE_OFFSET_MASK) != 0 {
            return Err(format!(
                "VMCB physical address {vmcb_pa:#x} is not 4 KiB-aligned"
            ));
        }
        let mut buf = vec![0u8; VMCB_SIZE];
        mem.read_phys(vmcb_pa, &mut buf)?;
        Self::from_bytes(&buf)
    }

    /// Write this `VMCB` to a 4 KiB-aligned host physical address in `mem`.
    pub fn write_to(&self, mem: &mut dyn PhysMem, vmcb_pa: u64) -> Result<(), String> {
        if (vmcb_pa & PAGE_OFFSET_MASK) != 0 {
            return Err(format!(
                "VMCB physical address {vmcb_pa:#x} is not 4 KiB-aligned"
            ));
        }
        let bytes = self.to_bytes();
        mem.write_phys(vmcb_pa, &bytes)
    }

    /// Validate canonical `VMRUN` consistency requirements (AMD64 APM Vol. 2 §15.5.1).
    pub fn validate_for_vmrun(&self) -> Result<(), String> {
        if self.control.guest_asid == 0 {
            return Err("VMCB guest_asid must be non-zero".to_string());
        }
        if (self.control.intercept_vec4 & INTERCEPT_VMRUN) == 0 {
            return Err("VMCB must set INTERCEPT_VMRUN (APM §15.5.1)".to_string());
        }
        if (self.save.efer & EFER_SVME) == 0 {
            return Err("VMCB guest EFER.SVME must be set".to_string());
        }
        if (self.save.cr0 & CR0_PG) != 0
            && (self.save.efer & EFER_LME) != 0
            && (self.save.cr4 & CR4_PAE) == 0
        {
            return Err("VMCB guest CR0.PG=1 and EFER.LME=1 require CR4.PAE=1".to_string());
        }
        if self.nested_paging_enabled() && (self.control.n_cr3 & PAGE_OFFSET_MASK) != 0 {
            return Err(format!(
                "VMCB nCR3 {:#x} must be 4 KiB-aligned",
                self.control.n_cr3
            ));
        }
        Ok(())
    }

    /// Compute the `(byte_offset, bit_index)` inside the 8 KiB MSRPM for `(msr, is_write)`, or
    /// `None` if `msr` lies outside the three architectural bitmap ranges (always intercepted).
    #[must_use]
    pub const fn msrpm_bit_location(msr: u32, is_write: bool) -> Option<MsrpmBit> {
        let range_base = if msr <= MSR_RANGE0_END {
            Some(0u64)
        } else if msr >= MSR_RANGE1_START && msr <= MSR_RANGE1_END {
            Some(MSRPM_RANGE_BYTES)
        } else if msr >= MSR_RANGE2_START && msr <= MSR_RANGE2_END {
            Some(MSRPM_RANGE_BYTES * 2)
        } else {
            None
        };
        let Some(base_off) = range_base else {
            return None;
        };
        let idx = (msr & MSR_RANGE0_END) as u64;
        let bit_pos = idx * BITS_PER_MSR + if is_write { 1 } else { 0 };
        Some(MsrpmBit {
            byte_offset: base_off + (bit_pos / BITS_PER_BYTE),
            bit_mask: 1u8 << ((bit_pos % BITS_PER_BYTE) as u8),
        })
    }

    /// Check whether `event` causes a `#VMEXIT` under this `VMCB`'s intercept bitmaps (reading
    /// IOPM/MSRPM entries from `mem` when `IOIO_PROT`/`MSR_PROT` are set).
    pub fn check_intercept(
        &self,
        event: SvmInterceptEvent,
        mem: &mut dyn PhysMem,
    ) -> Result<Option<VmExitInfo>, String> {
        match event {
            SvmInterceptEvent::Cpuid => Ok(((self.control.intercept_vec3 & INTERCEPT_CPUID) != 0)
                .then_some(VmExitInfo::new(VMEXIT_CPUID, 0, 0))),
            SvmInterceptEvent::Hlt => Ok(((self.control.intercept_vec3 & INTERCEPT_HLT) != 0)
                .then_some(VmExitInfo::new(VMEXIT_HLT, 0, 0))),
            SvmInterceptEvent::Vmrun => Ok(((self.control.intercept_vec4 & INTERCEPT_VMRUN) != 0)
                .then_some(VmExitInfo::new(VMEXIT_VMRUN, 0, 0))),
            SvmInterceptEvent::Vmmcall => Ok(((self.control.intercept_vec4 & INTERCEPT_VMMCALL)
                != 0)
                .then_some(VmExitInfo::new(VMEXIT_VMMCALL, 0, 0))),
            SvmInterceptEvent::Exception {
                vector,
                error_code,
                fault_addr,
            } => {
                if vector < MAX_EXCEPTION_VECTOR
                    && (self.control.intercept_exceptions & (1u32 << vector)) != 0
                {
                    Ok(Some(VmExitInfo::new(
                        VMEXIT_EXCP_BASE + u64::from(vector),
                        error_code,
                        fault_addr,
                    )))
                } else {
                    Ok(None)
                }
            }
            SvmInterceptEvent::NestedPageFault { gpa, error_code } => {
                Ok(Some(VmExitInfo::new(VMEXIT_NPF, error_code, gpa)))
            }
            SvmInterceptEvent::Ioio {
                port,
                is_read,
                size_bytes,
            } => {
                if (self.control.intercept_vec3 & INTERCEPT_IOIO_PROT) == 0 {
                    return Ok(None);
                }
                let width = u64::from(size_bytes.clamp(1, 4));
                let base = self.control.iopm_base_pa & PAGE_BASE_MASK;
                for delta in 0..width {
                    let cur_port = u64::from(port) + delta;
                    let byte_off = cur_port / BITS_PER_BYTE;
                    let bit_mask = 1u8 << ((cur_port % BITS_PER_BYTE) as u8);
                    let addr = base.checked_add(byte_off).ok_or_else(|| {
                        format!("IOPM address overflow at {base:#x}+{byte_off:#x}")
                    })?;
                    let mut byte = [0u8; 1];
                    mem.read_phys(addr, &mut byte)?;
                    if (byte[0] & bit_mask) != 0 {
                        let mut info1 = u64::from(port) << IOIO_PORT_SHIFT;
                        if is_read {
                            info1 |= IOIO_TYPE_IN;
                        }
                        info1 |= match width {
                            1 => IOIO_SZ8,
                            2 => IOIO_SZ16,
                            _ => IOIO_SZ32,
                        };
                        return Ok(Some(VmExitInfo::new(VMEXIT_IOIO, info1, 0)));
                    }
                }
                Ok(None)
            }
            SvmInterceptEvent::Msr { msr, is_write } => {
                if (self.control.intercept_vec3 & INTERCEPT_MSR_PROT) == 0 {
                    return Ok(None);
                }
                let intercepted = match Self::msrpm_bit_location(msr, is_write) {
                    None => true,
                    Some(loc) => {
                        let base = self.control.msrpm_base_pa & PAGE_BASE_MASK;
                        let addr = base.checked_add(loc.byte_offset).ok_or_else(|| {
                            format!("MSRPM address overflow at {base:#x}+{:#x}", loc.byte_offset)
                        })?;
                        let mut byte = [0u8; 1];
                        mem.read_phys(addr, &mut byte)?;
                        (byte[0] & loc.bit_mask) != 0
                    }
                };
                Ok(intercepted.then_some(VmExitInfo::new(VMEXIT_MSR, u64::from(is_write), 0)))
            }
        }
    }
}

/// Byte offset and single-bit mask inside an 8 KiB AMD SVM MSRPM.
// PUBLIC-SDK: named MSRPM bitmap location descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MsrpmBit {
    /// Byte offset relative to `msrpm_base_pa & !0xfff` (`0..SVM_MSRPM_SIZE`).
    pub byte_offset: u64,
    /// Single-bit mask selecting the read (even) or write (odd) intercept bit.
    pub bit_mask: u8,
}

/// AMD SVM nested-paging MMU and `VMRUN`/`#VMEXIT` controller built on
/// [`TwoStageTranslator<X86Paging, X86Paging>`].
// PUBLIC-SDK: AMD SVM hypervisor MMU and VMCB execution wrapper.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SvmNestedMmu {
    /// Composable two-stage translator (`stage1` = guest `CR3`, `stage2` = host `nCR3`).
    pub inner: TwoStageTranslator<X86Paging, X86Paging>,
    /// Active [`Vmcb`] control and state-save area.
    pub vmcb: Vmcb,
    /// `true` while executing inside a `VMRUN` guest context.
    pub in_guest: bool,
    /// When `true`, guest and nested page walkers update hardware `A`/`D` bits.
    pub update_ad_bits: bool,
    last_guest_asid: u32,
    last_n_cr3: u64,
    last_np_enable: bool,
    last_vmexit: Option<VmExitInfo>,
    last_fault: Option<TwoStageFault>,
}

impl Default for SvmNestedMmu {
    fn default() -> Self {
        Self::new(Vmcb::new())
    }
}

impl SvmNestedMmu {
    /// Construct an [`SvmNestedMmu`] bound to `vmcb` (initially in host mode until [`Self::vmrun`]).
    #[must_use]
    pub fn new(vmcb: Vmcb) -> Self {
        let mut s1 = X86Paging::new(vmcb.save.cr3);
        s1.cr0 = vmcb.save.cr0;
        s1.cr4 = vmcb.save.cr4;
        s1.efer = vmcb.save.efer;
        s1.rflags_ac = (vmcb.save.rflags & RFLAGS_AC) != 0;
        let mut s2 = X86Paging::new(vmcb.control.n_cr3);
        s2.cr0 = CR0_PG | CR0_WP;
        s2.cr4 = CR4_PAE;
        s2.efer = EFER_LME | EFER_NXE;
        let mut inner = TwoStageTranslator::new(s1, s2).with_stage2_priv_level(NPT_PRIV_LEVEL_USER);
        inner.set_stage1_enabled((vmcb.save.cr0 & CR0_PG) != 0);
        inner.set_stage2_enabled(vmcb.nested_paging_enabled());
        Self {
            inner,
            vmcb,
            in_guest: false,
            update_ad_bits: true,
            last_guest_asid: 0,
            last_n_cr3: 0,
            last_np_enable: false,
            last_vmexit: None,
            last_fault: None,
        }
    }

    /// Execute `VMRUN`: validate `self.vmcb`, load guest paging & `nCR3` into the underlying
    /// [`TwoStageTranslator`], flush TLBs on `tlb_control`/ASID/`nCR3` change, and enter guest mode.
    ///
    /// On invalid guest state, records [`VMEXIT_INVALID`] and returns `Err(info)`.
    pub fn vmrun(&mut self) -> Result<(), VmExitInfo> {
        if let Err(_reason) = self.vmcb.validate_for_vmrun() {
            let exit = VmExitInfo::new(VMEXIT_INVALID, 0, 0);
            self.record_vmexit_fields(exit);
            self.in_guest = false;
            return Err(exit);
        }

        let np_enabled = self.vmcb.nested_paging_enabled();
        let flush_nonglobal = self.vmcb.control.tlb_control == TLB_CTRL_FLUSH_ASID_NONGLOBAL;
        let flush_all = matches!(
            self.vmcb.control.tlb_control,
            TLB_CTRL_FLUSH_ALL | TLB_CTRL_FLUSH_ASID
        ) || self.vmcb.control.guest_asid != self.last_guest_asid
            || self.vmcb.control.n_cr3 != self.last_n_cr3
            || np_enabled != self.last_np_enable;

        self.inner.stage1.cr0 = self.vmcb.save.cr0;
        self.inner.stage1.cr4 = self.vmcb.save.cr4;
        self.inner.stage1.efer = self.vmcb.save.efer;
        self.inner.stage1.rflags_ac = (self.vmcb.save.rflags & RFLAGS_AC) != 0;
        self.inner.stage1.update_ad_bits = self.update_ad_bits;
        let guest_cr3 = if flush_nonglobal {
            self.vmcb.save.cr3 & !CR3_NO_FLUSH_BIT
        } else {
            self.vmcb.save.cr3
        };
        if flush_nonglobal && !flush_all {
            // Temporarily mask CR4.PCIDE so `reload_cr3` drops non-global entries across all
            // guest PCIDs for this ASID while still preserving global entries when CR4.PGE=1.
            self.inner.stage1.cr4 &= !CR4_PCIDE;
            self.inner.stage1.reload_cr3(guest_cr3, false);
            self.inner.stage1.cr4 = self.vmcb.save.cr4;
        } else {
            self.inner.stage1.reload_cr3(guest_cr3, flush_all);
        }

        // AMD APM §15.25.5: NPT uses 4-level paging with user-level permission checks.
        self.inner.stage2.cr0 = CR0_PG | CR0_WP;
        self.inner.stage2.cr4 = CR4_PAE;
        self.inner.stage2.efer = EFER_LME | EFER_NXE;
        self.inner.stage2.update_ad_bits = self.update_ad_bits;
        self.inner
            .stage2
            .reload_cr3(self.vmcb.control.n_cr3, flush_all || flush_nonglobal);

        self.inner
            .set_stage1_enabled((self.vmcb.save.cr0 & CR0_PG) != 0);
        self.inner.set_stage2_enabled(np_enabled);
        self.inner.stage2_priv_level = NPT_PRIV_LEVEL_USER;

        self.last_guest_asid = self.vmcb.control.guest_asid;
        self.last_n_cr3 = self.vmcb.control.n_cr3;
        self.last_np_enable = np_enabled;
        self.in_guest = true;
        Ok(())
    }

    /// Perform `#VMEXIT`, writing `info` into `self.vmcb.control`, saving guest paging registers
    /// back into `self.vmcb.save`, and returning to host mode (`in_guest = false`).
    pub fn vmexit(&mut self, info: VmExitInfo) {
        self.record_vmexit_fields(info);
        self.vmcb.save.cr0 = self.inner.stage1.cr0;
        self.vmcb.save.cr3 = self.inner.stage1.cr3;
        self.vmcb.save.cr4 = self.inner.stage1.cr4;
        self.vmcb.save.efer = self.inner.stage1.efer;
        self.in_guest = false;
    }

    fn record_vmexit_fields(&mut self, info: VmExitInfo) {
        self.vmcb.control.exit_code = info.code;
        self.vmcb.control.exit_info1 = info.info1;
        self.vmcb.control.exit_info2 = info.info2;
        self.vmcb.control.exit_int_info = info.int_info;
        self.last_vmexit = Some(info);
    }

    /// Evaluate `event` against `self.vmcb` intercepts; if intercepted while in guest mode,
    /// performs `#VMEXIT` and returns `Ok(Some(info))`.
    pub fn check_intercept(
        &mut self,
        event: SvmInterceptEvent,
        mem: &mut dyn PhysMem,
    ) -> Result<Option<VmExitInfo>, String> {
        let Some(info) = self.vmcb.check_intercept(event, mem)? else {
            return Ok(None);
        };
        if self.in_guest {
            self.vmexit(info);
        }
        Ok(Some(info))
    }

    /// Return the most recent `#VMEXIT` record, if any.
    #[must_use]
    pub const fn last_vmexit(&self) -> Option<VmExitInfo> {
        self.last_vmexit
    }

    /// Borrow the most recent [`TwoStageFault`], if any.
    #[must_use]
    pub const fn last_fault(&self) -> Option<&TwoStageFault> {
        self.last_fault.as_ref()
    }

    /// Translate `req` through guest `CR3` and nested `nCR3`, triggering `VMEXIT_NPF` on any
    /// Stage-2 fault (or `VMEXIT_EXCP_BASE + 14` on an intercepted guest `#PF`).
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
                if let Some(ipa) = err.ipa {
                    let error_code = encode_npf_error_code(req.kind, &err);
                    if self.in_guest {
                        self.vmexit(VmExitInfo::new(VMEXIT_NPF, error_code, ipa));
                    }
                } else if self.in_guest
                    && (self.vmcb.control.intercept_exceptions & (1u32 << X86_PF_VECTOR)) != 0
                {
                    let pf_err = encode_guest_pf_error_code(req, err.fault.kind);
                    self.vmexit(VmExitInfo::new(
                        VMEXIT_EXCP_BASE + u64::from(X86_PF_VECTOR),
                        pf_err,
                        err.gva,
                    ));
                }
                self.last_fault = Some(err.clone());
                Err(err)
            }
        }
    }
}

const fn encode_npf_error_code(kind: AccessKind, err: &TwoStageFault) -> u64 {
    let mut code = NPF_ERR_USER;
    if matches!(
        err.fault.kind,
        TranslationFaultKind::PermissionDenied
            | TranslationFaultKind::ReservedBit
            | TranslationFaultKind::MisalignedSuperpage
    ) {
        code |= NPF_ERR_PRESENT;
    }
    if matches!(
        err.fault.kind,
        TranslationFaultKind::ReservedBit | TranslationFaultKind::MisalignedSuperpage
    ) {
        code |= NPF_ERR_RESERVED;
    }
    match err.s2_phase {
        Some(Stage2FaultPhase::Stage1Walk) => {
            code |= NPF_ERR_S1_WALK;
            if matches!(
                err.s2_walk_access,
                Some(AccessKind::Write | AccessKind::DmaWrite)
            ) {
                code |= NPF_ERR_WRITE;
            }
        }
        Some(Stage2FaultPhase::Leaf) | None => {
            code |= NPF_ERR_FINAL_GPA;
            if kind.is_write() {
                code |= NPF_ERR_WRITE;
            }
            if matches!(kind, AccessKind::Exec) {
                code |= NPF_ERR_FETCH;
            }
        }
    }
    code
}

const fn encode_guest_pf_error_code(req: TranslateRequest, kind: TranslationFaultKind) -> u64 {
    let mut code = 0u64;
    if matches!(
        kind,
        TranslationFaultKind::PermissionDenied
            | TranslationFaultKind::ReservedBit
            | TranslationFaultKind::MisalignedSuperpage
    ) {
        code |= NPF_ERR_PRESENT;
    }
    if req.kind.is_write() {
        code |= NPF_ERR_WRITE;
    }
    if req.priv_level == NPT_PRIV_LEVEL_USER {
        code |= NPF_ERR_USER;
    }
    if matches!(req.kind, AccessKind::Exec) {
        code |= NPF_ERR_FETCH;
    }
    code
}

impl AddressTranslator for SvmNestedMmu {
    fn translate(
        &mut self,
        req: TranslateRequest,
        mem: &mut dyn PhysMem,
    ) -> Result<TranslationResult, TranslationFault> {
        self.translate_detailed(req, mem).map_err(|err| err.fault)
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
        postcard::to_allocvec(self).map_err(|err| err.to_string())
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), String> {
        let (decoded, trailing): (Self, &[u8]) =
            postcard::take_from_bytes(data).map_err(|err| err.to_string())?;
        if !trailing.is_empty() {
            return Err("trailing bytes in SvmNestedMmu snapshot".to_string());
        }
        *self = decoded;
        Ok(())
    }
}

fn put_u16(buf: &mut [u8], off: usize, val: u16) {
    buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

fn put_u32(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

fn put_u64(buf: &mut [u8], off: usize, val: u64) {
    buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
}

fn get_u16(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

fn get_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn get_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}
