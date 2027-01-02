//! Four-architecture privileged-instruction and system-register guard (`P0-5`).
//!
//! Enforces fail-closed privilege checks across `x86`/`x86_64`, `AArch64`, `RISC-V`, and
//! `ARM`/`Thumb` using `gndli-system`'s unified privilege-level numbering:
//! - `0`: unprivileged user mode (`EL0`, ring 3, U-mode, ARM USR)
//! - `1`: supervisor / kernel mode (`EL1`, ring 0, S-mode, ARM SVC)
//! - `2`: hypervisor mode (`EL2`, HS-mode)
//! - `3`: monitor / machine mode (`EL3`, M-mode)

#![forbid(unsafe_code)]

use core::fmt;

use gndli_core::{ArchId, MmuMode};
use gndli_sleigh::{DecodedInst, IsaInfo, PcodeOp};
use serde::{Deserialize, Serialize};

use crate::priv_tables::{
    a64_sysreg_min_el, a64_tlbi_min_el, is_a64_readonly_sysreg, is_a64_tvm_reg,
    is_explicit_a64_priv_reg, is_explicit_rv_priv_csr, is_x86_ctrl_or_debug_reg, parse_rv_csr_num,
    rv_named_csr_policy, split_two_operands,
};
use crate::trust::SecurityState;

const FLAG_ENABLED: u8 = 1 << 0;
const FLAG_STRICT_ALL: u8 = 1 << 1;
const FLAG_TRAP_TVM: u8 = 1 << 2;
const FLAG_TRAP_TRVM: u8 = 1 << 3;
const FLAG_ALLOW_EL0_CNT: u8 = 1 << 4;
/// Runtime bit set by `Chip::sync_priv_flags` when pre-instruction privilege checks are active.
pub(crate) const FLAG_INSN_PRIV_ACTIVE: u8 = 1 << 5;

/// Synthetic userop prepended by [`crate::priv_tables::PrivCheckDecoder`] to instructions that
/// may violate [`PrivGuard`] at some privilege level, keeping non-privileged blocks on JIT.
pub(crate) const PRIV_CHECK_USEROP_NAME: &str = "__gndli_priv_check";

pub(crate) const PRIV_META_TVM_BIT: u64 = 1 << 8;
pub(crate) const PRIV_META_TRVM_BIT: u64 = 1 << 9;

/// Evaluate packed [`PRIV_CHECK_USEROP_NAME`] metadata against the active [`PrivGuard`].
#[inline]
#[must_use]
pub(crate) const fn priv_meta_violates(meta: u64, guard: PrivGuard, priv_lvl: u8) -> bool {
    if !guard.enabled {
        return false;
    }
    let bit = 1u64 << (priv_lvl & 3);
    let deny_mask = if guard.allow_el0_cnt {
        (meta >> 4) & 0x0f
    } else {
        meta & 0x0f
    };
    if (deny_mask & bit) != 0 {
        return true;
    }
    if priv_lvl == 1 {
        if guard.trap_tvm && (meta & PRIV_META_TVM_BIT) != 0 {
            return true;
        }
        if guard.trap_trvm && (meta & PRIV_META_TRVM_BIT) != 0 {
            return true;
        }
    }
    false
}

/// Evaluate either [`crate::a64_sys_dec::A64_PRIV_CHECK_USEROP_NAME`] (`is_a64_hook == true`)
/// or [`PRIV_CHECK_USEROP_NAME`] (`is_a64_hook == false`) against packed `priv_flags`.
#[inline]
#[must_use]
pub(crate) const fn combined_priv_check_violates(
    is_a64_hook: bool,
    meta: u64,
    raw_flags: u8,
    priv_lvl: u8,
) -> bool {
    if !PrivGuard::insn_priv_active(raw_flags) {
        return false;
    }
    let guard = PrivGuard::from_flags(raw_flags);
    if is_a64_hook {
        crate::a64_sys_dec::a64_priv_meta_violates(meta, guard, priv_lvl)
    } else {
        priv_meta_violates(meta, guard, priv_lvl)
    }
}

/// Category of a privileged operation rejected by [`PrivGuard`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrivOpKind {
    /// Privileged execution-control or descriptor instruction (`HLT`, `IRETQ`, `ERET`, `MRET`, ...).
    PrivilegedInstruction,
    /// Privileged system-register read (`MRS`).
    SysRegRead,
    /// Privileged system-register write (`MSR`).
    SysRegWrite,
    /// Attempted write to an architecturally read-only system register or CSR.
    SysRegReadOnly,
    /// Unprivileged access to a control or debug register (`CR*`, `DR*`).
    ControlRegAccess,
    /// Privileged RISC-V CSR read or write (`CSRR*`/`CSRW*`).
    CsrAccess,
    /// Privileged TLB or cache maintenance instruction (`INVLPG`, `SFENCE.VMA`, `TLBI`, ...).
    TlbMaintenance,
    /// Privileged I/O port instruction (`IN`, `OUT`).
    IoPort,
}

/// Structured report describing a rejected privileged instruction or system-register access.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrivViolation {
    /// Guest architecture where the violation occurred.
    pub arch: ArchId,
    /// Caller's active privilege level (`0..=3`).
    pub priv_level: u8,
    /// Minimum privilege level required (`1..=3`, or `4` for strictly read-only writes).
    pub required_priv: u8,
    /// Mnemonic, `CALLOTHER` name, or register identifier that triggered the trap.
    pub op: String,
    /// Classification of the violation.
    pub kind: PrivOpKind,
    /// Human-readable explanation.
    pub reason: String,
}

impl PrivViolation {
    fn new(
        arch: ArchId,
        priv_level: u8,
        required_priv: u8,
        op: impl Into<String>,
        kind: PrivOpKind,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            arch,
            priv_level,
            required_priv,
            op: op.into(),
            kind,
            reason: reason.into(),
        }
    }
}

impl fmt::Display for PrivViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "privilege violation ({:?}, {:?}, priv={}, req={}): {}",
            self.arch, self.kind, self.priv_level, self.required_priv, self.reason
        )
    }
}

/// Fail-closed 4-architecture privilege guard attached to [`crate::Chip`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrivGuard {
    /// Master enable flag (defaults to `true`).
    pub enabled: bool,
    /// When `true`, pre-check every decoded instruction at all `priv_level < 3` (not only `0`).
    pub strict_all_levels: bool,
    /// AArch64 `HCR_EL2.TVM`: trap EL1 writes to virtual-memory control registers.
    pub trap_tvm: bool,
    /// AArch64 `HCR_EL2.TRVM`: trap EL1 reads of virtual-memory control registers.
    pub trap_trvm: bool,
    /// AArch64 `CNTKCTL_EL1`: allow EL0 reads of `CNTFRQ_EL0`/`CNTPCT_EL0`/`CNTVCT_EL0`.
    pub allow_el0_cnt: bool,
}

impl Default for PrivGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl PrivGuard {
    /// Construct an enabled fail-closed [`PrivGuard`] (user counters disabled, `TVM`/`TRVM` off).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            strict_all_levels: false,
            trap_tvm: false,
            trap_trvm: false,
            allow_el0_cnt: false,
        }
    }

    /// Construct a disabled guard (permits all instructions; intended for raw user-only testing).
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            strict_all_levels: false,
            trap_tvm: false,
            trap_trvm: false,
            allow_el0_cnt: true,
        }
    }

    /// Pack guard flags into a compact `u8` for lock-free sharing with `SysUserOpHandler`.
    #[must_use]
    pub const fn to_flags(self) -> u8 {
        (if self.enabled { FLAG_ENABLED } else { 0 })
            | (if self.strict_all_levels {
                FLAG_STRICT_ALL
            } else {
                0
            })
            | (if self.trap_tvm { FLAG_TRAP_TVM } else { 0 })
            | (if self.trap_trvm { FLAG_TRAP_TRVM } else { 0 })
            | (if self.allow_el0_cnt {
                FLAG_ALLOW_EL0_CNT
            } else {
                0
            })
    }

    /// Decode guard flags packed by [`Self::to_flags`].
    #[must_use]
    pub const fn from_flags(flags: u8) -> Self {
        Self {
            enabled: (flags & FLAG_ENABLED) != 0,
            strict_all_levels: (flags & FLAG_STRICT_ALL) != 0,
            trap_tvm: (flags & FLAG_TRAP_TVM) != 0,
            trap_trvm: (flags & FLAG_TRAP_TRVM) != 0,
            allow_el0_cnt: (flags & FLAG_ALLOW_EL0_CNT) != 0,
        }
    }

    /// Return `true` when `FLAG_INSN_PRIV_ACTIVE` is set in packed `priv_flags`.
    #[inline]
    #[must_use]
    pub const fn insn_priv_active(flags: u8) -> bool {
        (flags & FLAG_INSN_PRIV_ACTIVE) != 0
    }

    /// Validate a single [`DecodedInst`] (mnemonic/operands plus P-Code `CallOther`, direct
    /// privileged register touches, and 1-byte x86 self-branch `HLT` fallback for `exec_only`
    /// decoders where display text is omitted).
    ///
    /// Note: instructions whose stripped P-Code is indistinguishable from ordinary unprivileged
    /// ops (e.g. x86 `IRETQ` under `exec_only`) require a non-`exec_only` decoder for full checks.
    pub fn check_decoded(
        self,
        isa: &IsaInfo,
        priv_level: u8,
        decoded: &DecodedInst,
    ) -> Result<(), PrivViolation> {
        if !self.enabled {
            return Ok(());
        }
        if !decoded.mnemonic.is_empty() {
            self.check_insn(
                isa.arch,
                priv_level,
                &decoded.mnemonic,
                &decoded.operands_text,
            )?;
        }
        self.check_pcode_ops(isa, priv_level, decoded)
    }

    fn check_pcode_ops(
        self,
        isa: &IsaInfo,
        priv_level: u8,
        decoded: &DecodedInst,
    ) -> Result<(), PrivViolation> {
        let reg_space = isa.registers.register_space();
        let effective_ops = match decoded.ops.split_first() {
            Some((first, rest))
                if first.op == PcodeOp::CallOther
                    && first
                        .user_op
                        .or_else(|| {
                            first
                                .inputs
                                .first()
                                .map(|v| gndli_sleigh::UserOpId(v.offset as u32))
                        })
                        .and_then(|uid| isa.user_op_name(uid))
                        .is_some_and(|n| n == PRIV_CHECK_USEROP_NAME) =>
            {
                rest
            }
            _ => decoded.ops.as_slice(),
        };
        if matches!(isa.arch, ArchId::X86 | ArchId::X86_64)
            && priv_level < 1
            && decoded.mnemonic.is_empty()
            && decoded.len == 1
            && let [only] = effective_ops
            && only.op == PcodeOp::Branch
            && let Some(target) = only.inputs.first()
            && target.space == decoded.addr.space
            && target.offset == decoded.addr.offset
        {
            return Err(PrivViolation::new(
                isa.arch,
                priv_level,
                1,
                "hlt",
                PrivOpKind::PrivilegedInstruction,
                format!(
                    "x86 `hlt` (exec_only 1-byte self-branch) denied at ring 3 (priv {priv_level})"
                ),
            ));
        }
        for inst in &decoded.ops {
            if inst.op == PcodeOp::CallOther
                && let Some(uid) = inst.user_op.or_else(|| {
                    inst.inputs
                        .first()
                        .map(|v| gndli_sleigh::UserOpId(v.offset as u32))
                })
                && let Some(name) = isa.user_op_name(uid)
            {
                self.check_userop(isa.arch, priv_level, name)?;
            }
            if matches!(
                isa.arch,
                ArchId::X86 | ArchId::X86_64 | ArchId::Aarch64 | ArchId::Riscv32 | ArchId::Riscv64
            ) {
                if let Some(out) = inst.output
                    && out.space == reg_space
                    && let Some(reg) = isa.registers.exact(out)
                {
                    self.check_direct_reg_touch(isa.arch, priv_level, &reg.name, true)?;
                }
                for &inp in &inst.inputs {
                    if inp.space == reg_space
                        && let Some(reg) = isa.registers.exact(inp)
                    {
                        self.check_direct_reg_touch(isa.arch, priv_level, &reg.name, false)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn check_direct_reg_touch(
        self,
        arch: ArchId,
        priv_level: u8,
        reg_name: &str,
        is_write: bool,
    ) -> Result<(), PrivViolation> {
        let lower = reg_name.to_ascii_lowercase();
        match arch {
            ArchId::X86 | ArchId::X86_64 => {
                if is_x86_ctrl_or_debug_reg(&lower) && priv_level < 1 {
                    return Err(PrivViolation::new(
                        arch,
                        priv_level,
                        1,
                        reg_name,
                        PrivOpKind::ControlRegAccess,
                        format!("access to `{reg_name}` denied at priv {priv_level}"),
                    ));
                }
            }
            ArchId::Aarch64 => {
                // Only guard explicit EL1+/EL2+/EL3+/ICC_* privileged system registers in raw P-Code
                // (avoid rejecting implicit GPRs, SP, PC, NZCV, FPCR, FPSR, TPIDR_EL0, or DAIF flag
                // aliases referenced by normal user instructions).
                if is_explicit_a64_priv_reg(&lower) {
                    self.check_aarch64_sysreg(priv_level, reg_name, is_write)?;
                }
            }
            ArchId::Riscv32 | ArchId::Riscv64 if is_explicit_rv_priv_csr(&lower) => {
                self.check_riscv_csr(priv_level, reg_name, is_write)?;
            }
            _ => {}
        }
        Ok(())
    }

    /// Check a decoded mnemonic and operand string against `arch` and `priv_level`.
    pub fn check_insn(
        self,
        arch: ArchId,
        priv_level: u8,
        mnemonic: &str,
        operands: &str,
    ) -> Result<(), PrivViolation> {
        if !self.enabled {
            return Ok(());
        }
        let mnem = mnemonic.trim().to_ascii_lowercase();
        if mnem.is_empty() {
            return Ok(());
        }
        match arch {
            ArchId::X86 | ArchId::X86_64 => self.check_x86_insn(arch, priv_level, &mnem, operands),
            ArchId::Aarch64 => self.check_a64_insn(priv_level, &mnem, operands),
            ArchId::Riscv32 | ArchId::Riscv64 => {
                self.check_rv_insn(arch, priv_level, &mnem, operands)
            }
            ArchId::Arm | ArchId::Thumb => self.check_arm_insn(arch, priv_level, &mnem, operands),
            _ => Ok(()),
        }
    }

    /// Check a SLEIGH `CALLOTHER` userop name against `arch` and `priv_level`.
    pub fn check_userop(
        self,
        arch: ArchId,
        priv_level: u8,
        userop_name: &str,
    ) -> Result<(), PrivViolation> {
        if !self.enabled || userop_name.starts_with("__gndli_") {
            return Ok(());
        }
        match arch {
            ArchId::X86 | ArchId::X86_64 => {
                if priv_level >= 1 {
                    return Ok(());
                }
                let lower = userop_name.to_ascii_lowercase();
                let kind = match lower.as_str() {
                    "invlpg" | "invlpga" | "invpcid" | "invept" | "invvpid" => {
                        Some(PrivOpKind::TlbMaintenance)
                    }
                    "in" | "out" | "ins" | "outs" | "insb" | "insw" | "insd" | "outsb"
                    | "outsw" | "outsd" => Some(PrivOpKind::IoPort),
                    "rdmsr"
                    | "wrmsr"
                    | "rdmsrlist"
                    | "wrmsrlist"
                    | "wrmsrns"
                    | "hlt"
                    | "halt"
                    | "software_hlt"
                    | "iret"
                    | "iretd"
                    | "iretq"
                    | "sysret"
                    | "sysexit"
                    | "swapgs"
                    | "lgdt"
                    | "lidt"
                    | "lldt"
                    | "ltr"
                    | "lmsw"
                    | "clts"
                    | "interruptdescriptortableregister"
                    | "globaldescriptortableregister"
                    | "cli"
                    | "sti"
                    | "rsm"
                    | "smm_restore_state"
                    | "invd"
                    | "wbinvd"
                    | "wbnoinvd"
                    | "monitor"
                    | "monitorx"
                    | "mwait"
                    | "mwaitx"
                    | "clgi"
                    | "stgi"
                    | "skinit"
                    | "eretu"
                    | "erets"
                    | "vmxon"
                    | "vmxoff"
                    | "vmcall"
                    | "vmlaunch"
                    | "vmresume"
                    | "vmread"
                    | "vmwrite"
                    | "vmclear"
                    | "vmptrld"
                    | "vmptrst"
                    | "vmrun"
                    | "vmload"
                    | "vmsave"
                    | "vmmcall" => Some(PrivOpKind::PrivilegedInstruction),
                    _ => None,
                };
                if let Some(k) = kind {
                    return Err(PrivViolation::new(
                        arch,
                        priv_level,
                        1,
                        userop_name,
                        k,
                        format!("x86 `{userop_name}` denied at ring 3 (priv {priv_level})"),
                    ));
                }
            }
            ArchId::Aarch64 => {
                if priv_level >= 3 {
                    return Ok(());
                }
                if userop_name.len() >= 5
                    && userop_name.as_bytes()[..5].eq_ignore_ascii_case(b"tlbi_")
                {
                    let lower = userop_name.to_ascii_lowercase();
                    let req = a64_tlbi_min_el(&lower);
                    if priv_level < req {
                        return Err(PrivViolation::new(
                            arch,
                            priv_level,
                            req,
                            userop_name,
                            PrivOpKind::TlbMaintenance,
                            format!("AArch64 `{userop_name}` requires EL{req}, got EL{priv_level}"),
                        ));
                    }
                    return Ok(());
                }
                if priv_level >= 1 {
                    return Ok(());
                }
                let denied = userop_name.eq_ignore_ascii_case("exceptionreturn")
                    || userop_name.eq_ignore_ascii_case("eret")
                    || userop_name.eq_ignore_ascii_case("callsecuremonitor")
                    || userop_name.eq_ignore_ascii_case("smc")
                    || userop_name.eq_ignore_ascii_case("callhypervisor")
                    || userop_name.eq_ignore_ascii_case("hvc")
                    || userop_name.eq_ignore_ascii_case("waitforinterrupt")
                    || userop_name.eq_ignore_ascii_case("waitforevent")
                    || userop_name.eq_ignore_ascii_case("haltbreakpoint")
                    || userop_name.eq_ignore_ascii_case("ic_iallu")
                    || userop_name.eq_ignore_ascii_case("ic_ialluis");
                if denied {
                    return Err(PrivViolation::new(
                        arch,
                        priv_level,
                        1,
                        userop_name,
                        PrivOpKind::PrivilegedInstruction,
                        format!("AArch64 `{userop_name}` requires EL1, got EL{priv_level}"),
                    ));
                }
            }
            ArchId::Riscv32 | ArchId::Riscv64 => {
                if priv_level >= 3 {
                    return Ok(());
                }
                if userop_name.eq_ignore_ascii_case("mret")
                    || userop_name.eq_ignore_ascii_case("dret")
                {
                    return Err(PrivViolation::new(
                        arch,
                        priv_level,
                        3,
                        userop_name,
                        PrivOpKind::PrivilegedInstruction,
                        format!("RISC-V `{userop_name}` requires priv 3, got priv {priv_level}"),
                    ));
                }
                if priv_level >= 1 {
                    return Ok(());
                }
                let kind = if userop_name.eq_ignore_ascii_case("sret")
                    || userop_name.eq_ignore_ascii_case("wfi")
                {
                    Some(PrivOpKind::PrivilegedInstruction)
                } else if userop_name.eq_ignore_ascii_case("sfence.vma")
                    || userop_name.eq_ignore_ascii_case("sfence_vma")
                    || userop_name.eq_ignore_ascii_case("sfence.vm")
                {
                    Some(PrivOpKind::TlbMaintenance)
                } else {
                    None
                };
                if let Some(k) = kind {
                    return Err(PrivViolation::new(
                        arch,
                        priv_level,
                        1,
                        userop_name,
                        k,
                        format!("RISC-V `{userop_name}` requires priv 1, got priv {priv_level}"),
                    ));
                }
            }
            ArchId::Arm | ArchId::Thumb => {
                if priv_level >= 1 {
                    return Ok(());
                }
                let lower = userop_name.to_ascii_lowercase();
                let denied = matches!(
                    lower.as_str(),
                    "software_smc"
                        | "securemonitorcall"
                        | "software_hvc"
                        | "software_hlt"
                        | "returnfromexception"
                        | "exceptionreturn"
                        | "rfe"
                        | "cps"
                        | "setusermode"
                        | "setfiqmode"
                        | "setirqmode"
                        | "setsupervisormode"
                        | "setmonitormode"
                        | "setabortmode"
                        | "setundefinedmode"
                        | "setsystemmode"
                        | "enableirqinterrupts"
                        | "disableirqinterrupts"
                        | "enablefiqinterrupts"
                        | "disablefiqinterrupts"
                        | "enabledataabortinterrupts"
                        | "disabledataabortinterrupts"
                        | "waitforinterrupt"
                );
                if denied {
                    return Err(PrivViolation::new(
                        arch,
                        priv_level,
                        1,
                        userop_name,
                        PrivOpKind::PrivilegedInstruction,
                        format!("ARM `{userop_name}` denied in USR mode (priv {priv_level})"),
                    ));
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn check_x86_insn(
        self,
        arch: ArchId,
        priv_level: u8,
        mnem: &str,
        operands: &str,
    ) -> Result<(), PrivViolation> {
        if mnem == "mov" || mnem.starts_with("mov ") {
            let (dst, src) = split_two_operands(operands);
            if is_x86_ctrl_or_debug_reg(&dst) || is_x86_ctrl_or_debug_reg(&src) {
                if priv_level < 1 {
                    return Err(PrivViolation::new(
                        arch,
                        priv_level,
                        1,
                        format!("{mnem} {operands}").trim().to_string(),
                        PrivOpKind::ControlRegAccess,
                        format!(
                            "x86 control/debug register access `{mnem} {operands}` requires ring 0"
                        ),
                    ));
                }
                return Ok(());
            }
        }
        if matches!(mnem, "rdpmc" | "xsetbv") && priv_level < 1 {
            return Err(PrivViolation::new(
                arch,
                priv_level,
                1,
                mnem,
                PrivOpKind::PrivilegedInstruction,
                format!("x86 `{mnem}` denied at ring 3"),
            ));
        }
        self.check_userop(arch, priv_level, mnem)
    }

    fn check_a64_insn(
        self,
        priv_level: u8,
        mnem: &str,
        operands: &str,
    ) -> Result<(), PrivViolation> {
        match mnem {
            "eret" | "eretaa" | "eretab" | "smc" | "hvc" | "wfi" | "wfe" | "sys" | "sysl"
            | "at" => {
                if priv_level < 1 {
                    return Err(PrivViolation::new(
                        ArchId::Aarch64,
                        priv_level,
                        1,
                        mnem,
                        PrivOpKind::PrivilegedInstruction,
                        format!("AArch64 `{mnem}` denied at EL0"),
                    ));
                }
                if mnem == "hvc" && priv_level == 3 {
                    return Err(PrivViolation::new(
                        ArchId::Aarch64,
                        priv_level,
                        2,
                        mnem,
                        PrivOpKind::PrivilegedInstruction,
                        "AArch64 `hvc` is UNDEFINED at EL3",
                    ));
                }
            }
            "tlbi" => {
                let (op, _) = split_two_operands(operands);
                let req = a64_tlbi_min_el(&op);
                if priv_level < req {
                    return Err(PrivViolation::new(
                        ArchId::Aarch64,
                        priv_level,
                        req,
                        format!("tlbi {op}"),
                        PrivOpKind::TlbMaintenance,
                        format!("AArch64 `tlbi {op}` requires EL{req}, got EL{priv_level}"),
                    ));
                }
            }
            "ic" => {
                let (op, _) = split_two_operands(operands);
                if matches!(op.as_str(), "iallu" | "ialluis") && priv_level < 1 {
                    return Err(PrivViolation::new(
                        ArchId::Aarch64,
                        priv_level,
                        1,
                        format!("ic {op}"),
                        PrivOpKind::TlbMaintenance,
                        format!("AArch64 `ic {op}` denied at EL0"),
                    ));
                }
            }
            "dc" => {
                let (op, _) = split_two_operands(operands);
                if matches!(op.as_str(), "ivac" | "isw" | "csw" | "cisw") && priv_level < 1 {
                    return Err(PrivViolation::new(
                        ArchId::Aarch64,
                        priv_level,
                        1,
                        format!("dc {op}"),
                        PrivOpKind::TlbMaintenance,
                        format!("AArch64 `dc {op}` denied at EL0"),
                    ));
                }
            }
            "msr" => {
                let (dst, _) = split_two_operands(operands);
                self.check_aarch64_sysreg(priv_level, &dst, true)?;
            }
            "mrs" => {
                let (_, src) = split_two_operands(operands);
                self.check_aarch64_sysreg(priv_level, &src, false)?;
            }
            _ => {}
        }
        Ok(())
    }

    /// Check an AArch64 system-register read (`is_write = false`) or write (`is_write = true`).
    pub fn check_aarch64_sysreg(
        self,
        priv_level: u8,
        reg_name: &str,
        is_write: bool,
    ) -> Result<(), PrivViolation> {
        if !self.enabled {
            return Ok(());
        }
        let reg = reg_name.trim().to_ascii_lowercase();
        if reg.is_empty() {
            return Ok(());
        }
        if is_write && is_a64_readonly_sysreg(&reg, priv_level) {
            return Err(PrivViolation::new(
                ArchId::Aarch64,
                priv_level,
                4,
                reg_name,
                PrivOpKind::SysRegReadOnly,
                format!("AArch64 system register `{reg_name}` is read-only at EL{priv_level}"),
            ));
        }
        let min_el = a64_sysreg_min_el(&reg, self.allow_el0_cnt);
        if priv_level < min_el {
            return Err(PrivViolation::new(
                ArchId::Aarch64,
                priv_level,
                min_el,
                reg_name,
                if is_write {
                    PrivOpKind::SysRegWrite
                } else {
                    PrivOpKind::SysRegRead
                },
                format!(
                    "AArch64 `{}` of `{reg_name}` requires EL{min_el}, got EL{priv_level}",
                    if is_write { "MSR" } else { "MRS" }
                ),
            ));
        }
        if priv_level == 1
            && is_a64_tvm_reg(&reg)
            && ((is_write && self.trap_tvm) || (!is_write && self.trap_trvm))
        {
            return Err(PrivViolation::new(
                ArchId::Aarch64,
                priv_level,
                2,
                reg_name,
                if is_write {
                    PrivOpKind::SysRegWrite
                } else {
                    PrivOpKind::SysRegRead
                },
                format!(
                    "AArch64 `{reg_name}` trapped to EL2 by {}",
                    if is_write {
                        "HCR_EL2.TVM"
                    } else {
                        "HCR_EL2.TRVM"
                    }
                ),
            ));
        }
        Ok(())
    }

    fn check_rv_insn(
        self,
        arch: ArchId,
        priv_level: u8,
        mnem: &str,
        operands: &str,
    ) -> Result<(), PrivViolation> {
        match mnem {
            "mret" | "dret" => {
                if priv_level < 3 {
                    return Err(PrivViolation::new(
                        arch,
                        priv_level,
                        3,
                        mnem,
                        PrivOpKind::PrivilegedInstruction,
                        format!("RISC-V `{mnem}` requires M-mode (priv 3), got {priv_level}"),
                    ));
                }
            }
            "sret" | "wfi" => {
                if priv_level < 1 {
                    return Err(PrivViolation::new(
                        arch,
                        priv_level,
                        1,
                        mnem,
                        PrivOpKind::PrivilegedInstruction,
                        format!("RISC-V `{mnem}` requires S-mode (priv 1), got {priv_level}"),
                    ));
                }
            }
            "sfence.vma" | "sfence_vma" | "sfence.vm" | "sinval.vma" | "sfence.w.inval"
            | "sfence.inval.ir" => {
                if priv_level < 1 {
                    return Err(PrivViolation::new(
                        arch,
                        priv_level,
                        1,
                        mnem,
                        PrivOpKind::TlbMaintenance,
                        format!("RISC-V `{mnem}` denied in U-mode"),
                    ));
                }
            }
            m if m.starts_with("hfence.") || m.starts_with("hinval.") => {
                if priv_level < 2 {
                    return Err(PrivViolation::new(
                        arch,
                        priv_level,
                        2,
                        mnem,
                        PrivOpKind::TlbMaintenance,
                        format!("RISC-V `{mnem}` requires HS-mode (priv 2), got {priv_level}"),
                    ));
                }
            }
            "csrw" | "csrs" | "csrc" | "csrwi" | "csrsi" | "csrci" => {
                let (csr, _) = split_two_operands(operands);
                self.check_riscv_csr(priv_level, &csr, true)?;
            }
            "csrr" => {
                let (_, csr) = split_two_operands(operands);
                self.check_riscv_csr(priv_level, &csr, false)?;
            }
            "csrrw" | "csrrwi" => {
                let parts: Vec<&str> = operands.split(',').map(str::trim).collect();
                if let Some(&csr) = parts.get(1) {
                    self.check_riscv_csr(priv_level, csr, true)?;
                }
            }
            "csrrs" | "csrrc" | "csrrsi" | "csrrci" => {
                let parts: Vec<&str> = operands.split(',').map(str::trim).collect();
                if let Some(&csr) = parts.get(1) {
                    let src = parts.get(2).map(|s| s.to_ascii_lowercase());
                    let is_write = !matches!(src.as_deref(), Some("zero" | "x0" | "0" | "0x0"));
                    self.check_riscv_csr(priv_level, csr, is_write)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Check a RISC-V CSR read or write against `priv_level`.
    pub fn check_riscv_csr(
        self,
        priv_level: u8,
        csr_name: &str,
        is_write: bool,
    ) -> Result<(), PrivViolation> {
        if !self.enabled {
            return Ok(());
        }
        let csr = csr_name.trim().to_ascii_lowercase();
        if csr.is_empty() {
            return Ok(());
        }
        let (min_priv, read_only) = if let Some(num) = parse_rv_csr_num(&csr) {
            let min_p = ((num >> 8) & 0b11) as u8;
            let ro = ((num >> 10) & 0b11) == 0b11;
            (min_p, ro)
        } else {
            rv_named_csr_policy(&csr)
        };
        if is_write && read_only {
            return Err(PrivViolation::new(
                ArchId::Riscv64,
                priv_level,
                4,
                csr_name,
                PrivOpKind::SysRegReadOnly,
                format!("RISC-V CSR `{csr_name}` is read-only"),
            ));
        }
        if priv_level < min_priv {
            return Err(PrivViolation::new(
                ArchId::Riscv64,
                priv_level,
                min_priv,
                csr_name,
                PrivOpKind::CsrAccess,
                format!("RISC-V CSR `{csr_name}` requires priv {min_priv}, got {priv_level}"),
            ));
        }
        Ok(())
    }

    fn check_arm_insn(
        self,
        arch: ArchId,
        priv_level: u8,
        mnem: &str,
        operands: &str,
    ) -> Result<(), PrivViolation> {
        if priv_level >= 1 {
            return Ok(());
        }
        if mnem.starts_with("rfe")
            || mnem.starts_with("srs")
            || mnem.starts_with("cps")
            || matches!(mnem, "smc" | "hvc" | "eret" | "wfi" | "wfe")
        {
            return Err(PrivViolation::new(
                arch,
                priv_level,
                1,
                mnem,
                PrivOpKind::PrivilegedInstruction,
                format!("ARM `{mnem}` denied in unprivileged mode"),
            ));
        }
        if matches!(mnem, "mcr" | "mrc" | "mcrr" | "mrrc") {
            let (coproc, _) = split_two_operands(operands);
            if coproc == "p15" || coproc == "p14" {
                return Err(PrivViolation::new(
                    arch,
                    priv_level,
                    1,
                    format!("{mnem} {coproc}"),
                    PrivOpKind::SysRegWrite,
                    format!("ARM coprocessor `{mnem} {coproc}` denied in USR mode"),
                ));
            }
        }
        if mnem == "msr" || mnem == "mrs" {
            let (a, b) = split_two_operands(operands);
            let reg = if mnem == "msr" { a } else { b };
            if matches!(
                reg.as_str(),
                "cpsr_c"
                    | "cpsr_x"
                    | "cpsr_cx"
                    | "cpsr_fc"
                    | "cpsr_fsxc"
                    | "cpsr_cxsf"
                    | "primask"
                    | "basepri"
                    | "faultmask"
                    | "control"
                    | "msp"
                    | "psp"
            ) || reg.starts_with("spsr")
            {
                return Err(PrivViolation::new(
                    arch,
                    priv_level,
                    1,
                    format!("{mnem} {reg}"),
                    if mnem == "msr" {
                        PrivOpKind::SysRegWrite
                    } else {
                        PrivOpKind::SysRegRead
                    },
                    format!("ARM `{mnem} {reg}` denied in unprivileged mode"),
                ));
            }
        }
        Ok(())
    }
}

/// Map `(priv_level, SecurityState)` onto the canonical 4-bit [`MmuMode`] (`0..16`).
#[must_use]
pub const fn mmu_mode_for(priv_level: u8, security: SecurityState) -> MmuMode {
    match (security, priv_level) {
        (SecurityState::Root, _) => MmuMode::ROOT,
        (SecurityState::Secure, 0) => MmuMode::SECURE_USER,
        (SecurityState::Secure, _) => MmuMode::SECURE_KERNEL,
        (SecurityState::Realm, 0) => MmuMode(8),
        (SecurityState::Realm, 1) => MmuMode(9),
        (SecurityState::Realm, _) => MmuMode(10),
        (SecurityState::NonSecure, 0) => MmuMode::USER,
        (SecurityState::NonSecure, 1) => MmuMode::KERNEL,
        (SecurityState::NonSecure, 2) => MmuMode::HYP,
        (SecurityState::NonSecure, _) => MmuMode::ROOT,
        (SecurityState::TrustDomain(id), 0) => MmuMode(12 + ((id as u8) & 1) * 2),
        (SecurityState::TrustDomain(id), _) => MmuMode(13 + ((id as u8) & 1) * 2),
    }
}
