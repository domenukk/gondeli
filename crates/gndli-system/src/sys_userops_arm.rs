//! Clean-room ARMv7-A / Thumb-2 privileged `CALLOTHER` handlers (`CPSID`/`CPSIE`,
//! mode-change helpers, CP15 system registers, Generic Timer, GICv3 ICC, cache/TLB ops).
//!
//! Strictly `#![forbid(unsafe_code)]` and `wasm32`-clean. All privileged mutations check
//! `priv_level >= 1` directly (defense-in-depth even when [`crate::PrivGuard`] is disabled).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use gndli_core::ArchId;
use gndli_emu::{EmuExit, UserOpContext, UserOpOutcome, Value};
use gndli_sleigh::ExecutionFidelity;

pub(crate) const ARM_CP15_SCTLR: u32 = 0x000f_1000;
pub(crate) const ARM_CP15_TTBR0: u32 = 0x000f_2000;
pub(crate) const ARM_CP15_TTBR1: u32 = 0x000f_2001;
pub(crate) const ARM_CP15_TTBCR: u32 = 0x000f_2002;
pub(crate) const ARM_CP15_DACR: u32 = 0x000f_3000;
pub(crate) const ARM_CP15_DFSR: u32 = 0x000f_5000;
pub(crate) const ARM_CP15_IFSR: u32 = 0x000f_5001;
pub(crate) const ARM_CP15_DFAR: u32 = 0x000f_6000;
pub(crate) const ARM_CP15_IFAR: u32 = 0x000f_6002;
pub(crate) const ARM_CP15_VBAR: u32 = 0x000f_c000;
pub(crate) const ARM_CP15_CONTEXTIDR: u32 = 0x000f_d001;
pub(crate) const ARM_CP15_TPIDRPRW: u32 = ARM_CP_GENERIC_BASE | (15 << 16) | (13 << 8) | 4;
pub(crate) const ARM_CP15_CSSELR: u32 = 0x000f_0200;
pub(crate) const ARM_CP15_ACTLR: u32 = 0x000f_1001;
pub(crate) const ARM_CP15_CPACR: u32 = 0x000f_1002;

pub(crate) const ARM_CP15_CNTFRQ: u32 = 0x000f_e000;
pub(crate) const ARM_CP15_CNTKCTL: u32 = 0x000f_e010;
pub(crate) const ARM_CP15_CNTP_TVAL: u32 = 0x000f_e020;
pub(crate) const ARM_CP15_CNTP_CTL: u32 = 0x000f_e021;
pub(crate) const ARM_CP15_CNTV_TVAL: u32 = 0x000f_e030;
pub(crate) const ARM_CP15_CNTV_CTL: u32 = 0x000f_e031;

/// Shared `extra_sysregs` key for ARMv7 `ICC_PMR` (mirrors AArch64 `0x0003_0460`).
pub(crate) const ARM_KEY_ICC_PMR: u32 = 0x0003_0460;
/// Shared `extra_sysregs` key for ARMv7 `ICC_IAR1` (mirrors AArch64 `0x0003_0cc0`).
pub(crate) const ARM_KEY_ICC_IAR1: u32 = 0x0003_0cc0;
/// Shared `extra_sysregs` key for ARMv7 `ICC_EOIR1` (mirrors AArch64 `0x0003_0cc1`).
pub(crate) const ARM_KEY_ICC_EOIR1: u32 = 0x0003_0cc1;
/// Shared `extra_sysregs` key for ARMv7 `ICC_DIR` (mirrors AArch64 `0x0003_0cb1`).
pub(crate) const ARM_KEY_ICC_DIR: u32 = 0x0003_0cb1;
/// Shared `extra_sysregs` key for ARMv7 `ICC_IGRPEN1` (mirrors AArch64 `0x0003_0cc7`).
pub(crate) const ARM_KEY_ICC_IGRPEN1: u32 = 0x0003_0cc7;
/// Shared `extra_sysregs` key for ARMv7 `ICC_SRE`.
pub(crate) const ARM_KEY_ICC_SRE: u32 = 0x0003_0cc5;

/// ARMv7 Cortex-A15 r2p1 `MIDR`.
const ARM_CP15_MIDR_VAL: u64 = 0x412f_c0f1;
/// Cache Type Register (PIPT L1I, 64B I/D lines, CWG=4, ERG=4).
const ARM_CP15_CTR_VAL: u64 = 0x8444_c004;
/// Multiprocessor Affinity Register (MP extensions, CPU 0).
const ARM_CP15_MPIDR_VAL: u64 = 0x8000_0000;
/// `ID_PFR0`: ARM + Thumb-2 + ThumbEE.
const ARM_CP15_ID_PFR0_VAL: u64 = 0x0000_1131;
/// `ID_PFR1`: Programmers' model, Generic Timer (`[19:16]=1`), GICv3 sysregs (`[31:28]=1`).
const ARM_CP15_ID_PFR1_VAL: u64 = 0x1001_0011;
/// `ID_MMFR0`: VMSAv7 short-descriptor + PXN (no LPAE).
const ARM_CP15_ID_MMFR0_VAL: u64 = 0x1010_1103;
/// `ID_MMFR1`: branch predictor.
const ARM_CP15_ID_MMFR1_VAL: u64 = 0x4000_0000;
/// `ID_MMFR2`: hierarchical TLB/mem barriers.
const ARM_CP15_ID_MMFR2_VAL: u64 = 0x0124_0000;
/// `ID_MMFR3`: hierarchical cache maintenance.
const ARM_CP15_ID_MMFR3_VAL: u64 = 0x0210_2211;
/// `CLIDR`: separate L1 I/D caches, LoC = 1, LoUIS = 1.
const ARM_CP15_CLIDR_VAL: u64 = 0x0900_0003;
/// `CCSIDR`: 32 KiB, 4-way, 64-byte line (128 sets).
const ARM_CP15_CCSIDR_VAL: u64 = 0x701f_e01a;
/// `SCTLR` architectural reset value (MMU off, little-endian, aligned).
const ARM_CP15_SCTLR_RESET: u64 = 0x00c5_0078;
/// Default Generic Timer frequency (`100 MHz`, matching `arm_virt_with_ram`).
pub(crate) const ARM_DEFAULT_CNTFRQ: u64 = 100_000_000;

const ARM_CP_GENERIC_BASE: u32 = 0x0010_0000;
const ARM_CP_PAIR_BASE: u32 = 0x0020_0000;
const ARM_CR_NAMES: [&str; 16] = [
    "cr0", "cr1", "cr2", "cr3", "cr4", "cr5", "cr6", "cr7", "cr8", "cr9", "cr10", "cr11", "cr12",
    "cr13", "cr14", "cr15",
];

const CPSR_BIT_F: u64 = 1 << 6;
const CPSR_BIT_I: u64 = 1 << 7;
const CPSR_BIT_A: u64 = 1 << 8;
const CPSR_BIT_E: u64 = 1 << 9;

/// Key holding the last written 64-bit `CNTP_CVAL` / `CNTV_CVAL` in `extra_sysregs`.
pub(crate) const ARM_KEY_CNTP_CVAL: u32 = arm_coproc_pair_key(15, 2, 14, 0);
/// Key holding the 64-bit `CNTV_CVAL` in `extra_sysregs`.
pub(crate) const ARM_KEY_CNTV_CVAL: u32 = arm_coproc_pair_key(15, 3, 14, 0);

/// High-level result of checking an ARMv7 userop before dispatching to `DefaultUserOpHandler`.
pub(crate) enum ArmSysOpAction {
    /// Not an ARMv7 userop handled here.
    Unhandled,
    /// Handled directly without exiting the emulation loop.
    Outcome(UserOpOutcome),
    /// Flush TLB (optionally single VA or single ASID) and resume at `next_addr`.
    FlushTlb { va: Option<u64>, asid: Option<u8> },
    /// Synchronize paging registers (`SCTLR`/`TTBR*`/`TTBCR`/`DACR`) and resume at `next_addr`.
    SyncPaging,
    /// ARMv7 `HVC #imm` (e.g. PSCI call).
    Hvc,
    /// ARMv7 `SMC #imm` (e.g. PSCI/monitor call).
    Smc,
    /// ARMv7 `SVC #imm` from user mode.
    Svc,
    /// ARMv7 mode-change userop (`setUserMode`..`setSystemMode` fallback when decoder wrapper absent).
    SetMode { mode: u64 },
    /// Intercepted ARMv7-A / Thumb-2 system instruction from [`crate::arm_sys_dec::Armv7SysDecoder`].
    SysInsn {
        kind: u64,
        word: u32,
        is_thumb: bool,
    },
    /// Exit execution loop immediately to re-check/deliver a pending IRQ after unmasking.
    CheckIrq,
    /// Attempted unprivileged access to a privileged ARMv7 coprocessor/state op.
    PrivDenied(String),
}

/// Execution privilege and IRQ-unmask state passed into [`try_handle_arm_sysop`].
pub(crate) struct ArmSysOpEnv<'a> {
    pub(crate) priv_level: u8,
    pub(crate) auto_sync_paging: bool,
    pub(crate) irq_unmask_trap: &'a AtomicBool,
}

/// Dispatch an ARMv7/Thumb-2 `CALLOTHER` userop with strict `priv_level` enforcement.
pub(crate) fn try_handle_arm_sysop(
    name: &str,
    args: &[Value],
    out_size: Option<u8>,
    env: ArmSysOpEnv<'_>,
    ctx: &mut UserOpContext<'_>,
    extra_sysregs: &Arc<Mutex<BTreeMap<u32, u64>>>,
) -> Result<ArmSysOpAction, EmuExit> {
    let priv_level = env.priv_level;
    let auto_sync_paging = env.auto_sync_paging;
    if !matches!(ctx.isa.arch, ArchId::Arm | ArchId::Thumb) {
        return Ok(ArmSysOpAction::Unhandled);
    }
    let width = out_size.unwrap_or(4);
    match name {
        // ARMv7 CPSID / CPSIE interrupt-mask modifications.
        // Per ARMv7-A B9.3.2, CPS executes as a NOP in User mode (PL0) without modifying CPSR.
        "disableIRQinterrupts" => {
            if priv_level >= 1 {
                update_cpsr_bits(ctx, CPSR_BIT_I, CPSR_BIT_I);
            }
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            return Ok(ArmSysOpAction::Outcome(UserOpOutcome::Continue(None)));
        }
        "enableIRQinterrupts" => {
            if priv_level >= 1 {
                update_cpsr_bits(ctx, CPSR_BIT_I, 0);
                if env.irq_unmask_trap.load(Ordering::Acquire) {
                    ctx.fidelity.record(name, ExecutionFidelity::Architectural);
                    return Ok(ArmSysOpAction::CheckIrq);
                }
            }
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            return Ok(ArmSysOpAction::Outcome(UserOpOutcome::Continue(None)));
        }
        "disableFIQinterrupts" => {
            if priv_level >= 1 {
                update_cpsr_bits(ctx, CPSR_BIT_F, CPSR_BIT_F);
            }
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            return Ok(ArmSysOpAction::Outcome(UserOpOutcome::Continue(None)));
        }
        "enableFIQinterrupts" => {
            if priv_level >= 1 {
                update_cpsr_bits(ctx, CPSR_BIT_F, 0);
            }
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            return Ok(ArmSysOpAction::Outcome(UserOpOutcome::Continue(None)));
        }
        "disableDataAbortInterrupts" => {
            if priv_level >= 1 {
                update_cpsr_bits(ctx, CPSR_BIT_A, CPSR_BIT_A);
            }
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            return Ok(ArmSysOpAction::Outcome(UserOpOutcome::Continue(None)));
        }
        "enableDataAbortInterrupts" => {
            if priv_level >= 1 {
                update_cpsr_bits(ctx, CPSR_BIT_A, 0);
            }
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            return Ok(ArmSysOpAction::Outcome(UserOpOutcome::Continue(None)));
        }
        "isIRQinterruptsEnabled" => {
            let cpsr = read_cpsr(ctx);
            let enabled = (cpsr & CPSR_BIT_I) == 0;
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            return Ok(ArmSysOpAction::Outcome(UserOpOutcome::Continue(Some(
                Value::from_bool(enabled, width),
            ))));
        }
        "isFIQinterruptsEnabled" => {
            let cpsr = read_cpsr(ctx);
            let enabled = (cpsr & CPSR_BIT_F) == 0;
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            return Ok(ArmSysOpAction::Outcome(UserOpOutcome::Continue(Some(
                Value::from_bool(enabled, width),
            ))));
        }
        "isCurrentModePrivileged" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            return Ok(ArmSysOpAction::Outcome(UserOpOutcome::Continue(Some(
                Value::from_bool(priv_level >= 1, width),
            ))));
        }
        "setEndianState" => {
            let be = args.first().is_some_and(|v| !v.is_zero());
            update_cpsr_bits(ctx, CPSR_BIT_E, if be { CPSR_BIT_E } else { 0 });
            ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
            return Ok(ArmSysOpAction::Outcome(UserOpOutcome::Continue(None)));
        }
        "setUserMode" | "setFIQMode" | "setIRQMode" | "setSupervisorMode" | "setMonitorMode"
        | "setAbortMode" | "setUndefinedMode" | "setSystemMode" => {
            if priv_level < 1 {
                return Ok(ArmSysOpAction::PrivDenied(format!(
                    "ARM `{name}` denied in USR mode"
                )));
            }
            let mode = match name {
                "setUserMode" => 0x10u64,
                "setFIQMode" => 0x11,
                "setIRQMode" => 0x12,
                "setSupervisorMode" => 0x13,
                "setMonitorMode" => 0x16,
                "setAbortMode" => 0x17,
                "setUndefinedMode" => 0x1b,
                _ => 0x1f,
            };
            ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
            return Ok(ArmSysOpAction::SetMode { mode });
        }
        "software_hvc" => {
            if priv_level < 1 {
                return Ok(ArmSysOpAction::PrivDenied(
                    "ARM `HVC` denied in USR mode".to_string(),
                ));
            }
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            return Ok(ArmSysOpAction::Hvc);
        }
        "software_smc" | "secureMonitorCall" => {
            if priv_level < 1 {
                return Ok(ArmSysOpAction::PrivDenied(
                    "ARM `SMC` denied in USR mode".to_string(),
                ));
            }
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            return Ok(ArmSysOpAction::Smc);
        }
        "software_interrupt" if priv_level == 0 => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            return Ok(ArmSysOpAction::Svc);
        }
        n if n == crate::arm_sys_dec::ARM_SYS_USEROP_NAME => {
            let kind = args.first().map_or(0, Value::as_u64);
            let word = args.get(1).map_or(0, |v| v.as_u64() as u32);
            let is_thumb = args.get(2).is_some_and(|v| !v.is_zero());
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            if let Some(action) =
                try_handle_arm_mrs_msr_inline(kind, word, is_thumb, priv_level, ctx, extra_sysregs)
            {
                return Ok(action);
            }
            return Ok(ArmSysOpAction::SysInsn {
                kind,
                word,
                is_thumb,
            });
        }
        "DataMemoryBarrier"
        | "DataSynchronizationBarrier"
        | "SendEvent"
        | "consumptionOfSpeculativeDataBarrier"
        | "physicalSpeculativeStoreBypassBarrier"
        | "BranchTargetID"
        | "fpActiveCheck" => {
            ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
            return Ok(ArmSysOpAction::Outcome(UserOpOutcome::Continue(None)));
        }
        _ => {}
    }

    if name.starts_with("coproc_movefrom_") {
        if priv_level < 1 && !is_named_cp15_user_readable(name) {
            return Ok(ArmSysOpAction::PrivDenied(format!(
                "ARM `{name}` denied in USR mode"
            )));
        }
        let val = read_named_cp15(name, ctx, extra_sysregs);
        ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
        return Ok(ArmSysOpAction::Outcome(UserOpOutcome::Continue(Some(
            Value::from_u64(val, width),
        ))));
    }
    if name.starts_with("coproc_moveto_") {
        if priv_level < 1 && !is_named_cp15_user_writable(name) {
            return Ok(ArmSysOpAction::PrivDenied(format!(
                "ARM `{name}` denied in USR mode"
            )));
        }
        return Ok(write_named_cp15(name, args, ctx, extra_sysregs));
    }
    if name == "coprocessor_movefromRt" || name == "coprocessor_movefromRt2" {
        return Ok(handle_arm_coproc_read(
            name,
            args,
            width,
            priv_level,
            auto_sync_paging,
            ctx,
            extra_sysregs,
        ));
    }
    if matches!(
        name,
        "coprocessor_moveto" | "coprocessor_movetoRt" | "coprocessor_moveto2"
    ) {
        return Ok(handle_arm_coproc_write(
            name,
            args,
            priv_level,
            ctx,
            extra_sysregs,
        ));
    }
    Ok(ArmSysOpAction::Unhandled)
}

fn read_cpsr(ctx: &UserOpContext<'_>) -> u64 {
    match ctx.cpu.get_reg(ctx.isa, "cpsr") {
        Ok(v) => v as u64,
        Err(_missing) => 0,
    }
}

fn update_cpsr_bits(ctx: &mut UserOpContext<'_>, mask: u64, value: u64) {
    let cur = read_cpsr(ctx);
    let next = (cur & !mask) | (value & mask);
    if ctx.isa.registers.by_name("cpsr").is_some() {
        let _w = ctx.cpu.set_reg(ctx.isa, "cpsr", u128::from(next));
    }
}

fn is_named_cp15_user_readable(name: &str) -> bool {
    matches!(
        name,
        "coproc_movefrom_Cache_Type"
            | "coproc_movefrom_User_RW_Thread_and_Process_ID"
            | "coproc_movefrom_User_R_Thread_and_Process_ID"
    )
}

fn is_named_cp15_user_writable(name: &str) -> bool {
    matches!(
        name,
        "coproc_moveto_User_RW_Thread_and_Process_ID"
            | "coproc_moveto_Data_Synchronization"
            | "coproc_moveto_Data_Memory_Barrier"
            | "coproc_moveto_Flush_Prefetch_Buffer"
    )
}

fn arm_cp15_named_key(name: &str) -> u32 {
    let suffix = name
        .strip_prefix("coproc_movefrom_")
        .or_else(|| name.strip_prefix("coproc_moveto_"))
        .unwrap_or(name);
    match suffix {
        "Control" => ARM_CP15_SCTLR,
        "Auxiliary_Control" => ARM_CP15_ACTLR,
        "Coprocessor_Access_Control" => ARM_CP15_CPACR,
        "Translation_table_base_0" => ARM_CP15_TTBR0,
        "Translation_table_base_1" => ARM_CP15_TTBR1,
        "Translation_table_control" => ARM_CP15_TTBCR,
        "Domain_Access_Control" => ARM_CP15_DACR,
        "Data_Fault_Status" => ARM_CP15_DFSR,
        "Instruction_Fault_Status" => ARM_CP15_IFSR,
        "Fault_Address" => ARM_CP15_DFAR,
        "Instruction_Fault_Address" => ARM_CP15_IFAR,
        "Context_ID" => ARM_CP15_CONTEXTIDR,
        "Privileged_only_Thread_and_Process_ID" => ARM_CP15_TPIDRPRW,
        _ => {
            let mut h = 0x811c_9dc5u32;
            for b in suffix.bytes() {
                h ^= u32::from(b);
                h = h.wrapping_mul(0x0100_0193);
            }
            0x000d_0000 | (h & 0xffff)
        }
    }
}

fn read_named_cp15(
    name: &str,
    ctx: &UserOpContext<'_>,
    extra_sysregs: &Arc<Mutex<BTreeMap<u32, u64>>>,
) -> u64 {
    match name {
        "coproc_movefrom_Main_ID" => ARM_CP15_MIDR_VAL,
        "coproc_movefrom_Cache_Type" => ARM_CP15_CTR_VAL,
        "coproc_movefrom_Control" => {
            load_extra_sysreg(extra_sysregs, ARM_CP15_SCTLR, ARM_CP15_SCTLR_RESET)
        }
        "coproc_movefrom_User_RW_Thread_and_Process_ID" => ctx.cpu.seg_bases.tpidrurw,
        "coproc_movefrom_User_R_Thread_and_Process_ID" => ctx.cpu.seg_bases.tpidruro,
        _ => load_extra_sysreg(extra_sysregs, arm_cp15_named_key(name), 0),
    }
}

fn write_named_cp15(
    name: &str,
    args: &[Value],
    ctx: &mut UserOpContext<'_>,
    extra_sysregs: &Arc<Mutex<BTreeMap<u32, u64>>>,
) -> ArmSysOpAction {
    let val = args.first().map_or(0, Value::as_u64);
    ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
    match name {
        "coproc_moveto_User_RW_Thread_and_Process_ID" => {
            ctx.cpu.seg_bases.tpidrurw = val;
            return ArmSysOpAction::Outcome(UserOpOutcome::Continue(None));
        }
        "coproc_moveto_User_R_Thread_and_Process_ID" => {
            ctx.cpu.seg_bases.tpidruro = val;
            return ArmSysOpAction::Outcome(UserOpOutcome::Continue(None));
        }
        "coproc_moveto_Invalidate_Entire_Instruction"
        | "coproc_moveto_Invalidate_Instruction_Cache_by_MVA" => {
            return ArmSysOpAction::Outcome(UserOpOutcome::FlushIcache);
        }
        "coproc_moveto_Flush_Prefetch_Buffer" => {
            return ArmSysOpAction::SyncPaging;
        }
        _ => {}
    }
    let key = arm_cp15_named_key(name);
    if key != 0 {
        store_extra_sysreg(extra_sysregs, key, val);
    }
    if matches!(
        key,
        ARM_CP15_SCTLR
            | ARM_CP15_TTBR0
            | ARM_CP15_TTBR1
            | ARM_CP15_TTBCR
            | ARM_CP15_DACR
            | ARM_CP15_CONTEXTIDR
            | ARM_CP15_TPIDRPRW
            | ARM_CP15_CNTFRQ
    ) {
        return ArmSysOpAction::SyncPaging;
    }
    ArmSysOpAction::Outcome(UserOpOutcome::Continue(None))
}

#[derive(Clone, Copy)]
struct ArmCoprocReg {
    cpn: u32,
    opc1: u32,
    crn: u32,
    crm: u32,
    opc2: u32,
}

fn resolve_arm_cr(ctx: &UserOpContext<'_>, idx: usize, val: Value) -> u32 {
    if let Some(&vn) = ctx.arg_varnodes.get(idx)
        && vn.space == ctx.isa.register_space
    {
        for (reg_idx, reg_name) in ARM_CR_NAMES.iter().enumerate() {
            if ctx.isa.registers.varnode_by_name(reg_name) == Some(vn) {
                return reg_idx as u32;
            }
        }
    }
    val.as_u64() as u32
}

const fn is_arm_tls_reg(reg: ArmCoprocReg) -> bool {
    reg.cpn == 15 && reg.opc1 == 0 && reg.crn == 13 && reg.crm == 0 && matches!(reg.opc2, 2 | 3)
}

const fn is_arm_cp_user_read_allowed(reg: ArmCoprocReg) -> bool {
    matches!(
        (reg.cpn, reg.opc1, reg.crn, reg.crm, reg.opc2),
        (15, 0, 0, 0, 1) // CTR
            | (15, 0, 13, 0, 2 | 3) // TPIDRURW / TPIDRURO
            | (15, 0, 14, 0, 0) // CNTFRQ
    )
}

const fn is_arm_cp_user_write_allowed(reg: ArmCoprocReg) -> bool {
    matches!(
        (reg.cpn, reg.opc1, reg.crn, reg.crm, reg.opc2),
        (15, 0, 7, 5, 4) // CP15ISB
            | (15, 0, 7, 10, 4 | 5) // CP15DSB / CP15DMB
            | (15, 0, 13, 0, 2) // TPIDRURW
    )
}

const fn arm_coproc_key(reg: ArmCoprocReg) -> u32 {
    match (reg.cpn, reg.opc1, reg.crn, reg.crm, reg.opc2) {
        (15, 0, 1, 0, 0) => ARM_CP15_SCTLR,
        (15, 0, 1, 0, 1) => ARM_CP15_ACTLR,
        (15, 0, 1, 0, 2) => ARM_CP15_CPACR,
        (15, 0, 2, 0, 0) => ARM_CP15_TTBR0,
        (15, 0, 2, 0, 1) => ARM_CP15_TTBR1,
        (15, 0, 2, 0, 2) => ARM_CP15_TTBCR,
        (15, 0, 3, 0, 0) => ARM_CP15_DACR,
        (15, 0, 4, 6, 0) => ARM_KEY_ICC_PMR,
        (15, 0, 5, 0, 0) => ARM_CP15_DFSR,
        (15, 0, 5, 0, 1) => ARM_CP15_IFSR,
        (15, 0, 6, 0, 0) => ARM_CP15_DFAR,
        (15, 0, 6, 0, 2) => ARM_CP15_IFAR,
        (15, 0, 12, 0, 0) => ARM_CP15_VBAR,
        (15, 0, 12, 11, 1) => ARM_KEY_ICC_DIR,
        (15, 0, 12, 12, 0) => ARM_KEY_ICC_IAR1,
        (15, 0, 12, 12, 1) => ARM_KEY_ICC_EOIR1,
        (15, 0, 12, 12, 5) => ARM_KEY_ICC_SRE,
        (15, 0, 12, 12, 7) => ARM_KEY_ICC_IGRPEN1,
        (15, 0, 13, 0, 1) => ARM_CP15_CONTEXTIDR,
        (15, 0, 14, 0, 0) => ARM_CP15_CNTFRQ,
        (15, 0, 14, 1, 0) => ARM_CP15_CNTKCTL,
        (15, 0, 14, 2, 0) => ARM_CP15_CNTP_TVAL,
        (15, 0, 14, 2, 1) => ARM_CP15_CNTP_CTL,
        (15, 0, 14, 3, 0) => ARM_CP15_CNTV_TVAL,
        (15, 0, 14, 3, 1) => ARM_CP15_CNTV_CTL,
        (15, 2, 0, 0, 0) => ARM_CP15_CSSELR,
        _ => {
            ARM_CP_GENERIC_BASE
                | ((reg.cpn & 0xf) << 16)
                | ((reg.opc1 & 0x7) << 12)
                | ((reg.crn & 0xf) << 8)
                | ((reg.crm & 0xf) << 4)
                | (reg.opc2 & 0x7)
        }
    }
}

const fn arm_coproc_pair_key(cpn: u32, opc1: u32, crm: u32, lane: u32) -> u32 {
    ARM_CP_PAIR_BASE | ((cpn & 0xf) << 16) | ((opc1 & 0xf) << 8) | ((crm & 0xf) << 4) | (lane & 1)
}

pub(crate) fn load_extra_sysreg(
    extra_sysregs: &Arc<Mutex<BTreeMap<u32, u64>>>,
    key: u32,
    default: u64,
) -> u64 {
    match extra_sysregs.lock() {
        Ok(g) => g.get(&key).copied().unwrap_or(default),
        Err(_poison) => default,
    }
}

pub(crate) fn store_extra_sysreg(
    extra_sysregs: &Arc<Mutex<BTreeMap<u32, u64>>>,
    key: u32,
    val: u64,
) {
    if let Ok(mut g) = extra_sysregs.lock()
        && (g.len() < 4096 || g.contains_key(&key))
    {
        let _prev = g.insert(key, val);
    }
}

fn handle_arm_coproc_read(
    name: &str,
    args: &[Value],
    width: u8,
    priv_level: u8,
    auto_sync_paging: bool,
    ctx: &mut UserOpContext<'_>,
    extra_sysregs: &Arc<Mutex<BTreeMap<u32, u64>>>,
) -> ArmSysOpAction {
    let val = if name == "coprocessor_movefromRt" && args.len() >= 5 {
        let reg = ArmCoprocReg {
            cpn: args[0].as_u64() as u32,
            opc1: args[1].as_u64() as u32,
            opc2: args[2].as_u64() as u32,
            crn: resolve_arm_cr(ctx, 3, args[3]),
            crm: resolve_arm_cr(ctx, 4, args[4]),
        };
        if priv_level < 1 && !is_arm_cp_user_read_allowed(reg) {
            return ArmSysOpAction::PrivDenied(format!(
                "ARM MRC p{}, {}, c{}, c{}, {} denied in USR mode",
                reg.cpn, reg.opc1, reg.crn, reg.crm, reg.opc2
            ));
        }
        if is_arm_tls_reg(reg) {
            return ArmSysOpAction::Unhandled;
        }
        let key = arm_coproc_key(reg);
        match (reg.cpn, reg.opc1, reg.crn, reg.crm, reg.opc2) {
            (15, 0, 0, 0, 0) => ARM_CP15_MIDR_VAL,
            (15, 0, 0, 0, 1) => ARM_CP15_CTR_VAL,
            (15, 0, 0, 0, 5) => ARM_CP15_MPIDR_VAL,
            (15, 0, 0, 1, 0) => ARM_CP15_ID_PFR0_VAL,
            (15, 0, 0, 1, 1) => ARM_CP15_ID_PFR1_VAL,
            (15, 0, 0, 1, 2) => 0x0201_0555, // ID_DFR0
            (15, 0, 0, 1, 4) => ARM_CP15_ID_MMFR0_VAL,
            (15, 0, 0, 1, 5) => ARM_CP15_ID_MMFR1_VAL,
            (15, 0, 0, 1, 6) => ARM_CP15_ID_MMFR2_VAL,
            (15, 0, 0, 1, 7) => ARM_CP15_ID_MMFR3_VAL,
            (15, 0, 0, 2, 0) => 0x0210_1110, // ID_ISAR0
            (15, 0, 0, 2, 1) => 0x1311_2111, // ID_ISAR1
            (15, 0, 0, 2, 2) => 0x2123_2041, // ID_ISAR2
            (15, 0, 0, 2, 3) => 0x1111_2131, // ID_ISAR3
            (15, 0, 0, 2, 4) => 0x1001_1142, // ID_ISAR4
            (15, 1, 0, 0, 0) => ARM_CP15_CCSIDR_VAL,
            (15, 1, 0, 0, 1) => ARM_CP15_CLIDR_VAL,
            (15, 0, 1, 0, 0) => load_extra_sysreg(extra_sysregs, key, ARM_CP15_SCTLR_RESET),
            (15, 0, 1, 0, 1) => load_extra_sysreg(extra_sysregs, key, 1 << 6), // ACTLR.SMP
            (15, 0, 12, 8, 0) => 1023,                                         // ICC_IAR0: spurious
            (15, 0, 12, 12, 0) => match extra_sysregs.lock() {
                Ok(mut g) => g.insert(ARM_KEY_ICC_IAR1, 1023).unwrap_or(1023),
                Err(_p) => 1023,
            },
            (15, 0, 12, 12, 5) => 0x7, // ICC_SRE: SRE | DFB | DIB
            (15, 0, 14, 0, 0) => load_extra_sysreg(extra_sysregs, key, ARM_DEFAULT_CNTFRQ),
            (15, 0, 14, 2, 0) if auto_sync_paging => {
                let cval = load_u64_pair(extra_sysregs, ARM_KEY_CNTP_CVAL);
                cval.wrapping_sub(ctx.cpu.icount) & 0xffff_ffff
            }
            (15, 0, 14, 3, 0) if auto_sync_paging => {
                let cval = load_u64_pair(extra_sysregs, ARM_KEY_CNTV_CVAL);
                cval.wrapping_sub(ctx.cpu.icount) & 0xffff_ffff
            }
            _ => load_extra_sysreg(extra_sysregs, key, 0),
        }
    } else if args.len() >= 3 {
        let cpn = args[0].as_u64() as u32;
        let opc1 = args[1].as_u64() as u32;
        let crm = resolve_arm_cr(ctx, 2, args[2]);
        let lane = u32::from(name == "coprocessor_movefromRt2");
        if priv_level < 1 && !(cpn == 15 && crm == 14 && opc1 <= 1) {
            return ArmSysOpAction::PrivDenied(format!(
                "ARM MRRC p{cpn}, {opc1}, c{crm} denied in USR mode"
            ));
        }
        if auto_sync_paging && cpn == 15 && crm == 14 && matches!(opc1, 0 | 1) {
            // CNTPCT (opc1=0) / CNTVCT (opc1=1).
            let cnt = ctx.cpu.icount;
            if lane == 0 {
                cnt & 0xffff_ffff
            } else {
                cnt >> 32
            }
        } else {
            load_extra_sysreg(extra_sysregs, arm_coproc_pair_key(cpn, opc1, crm, lane), 0)
        }
    } else {
        return ArmSysOpAction::Unhandled;
    };
    ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
    ArmSysOpAction::Outcome(UserOpOutcome::Continue(Some(Value::from_u64(val, width))))
}

fn handle_arm_coproc_write(
    name: &str,
    args: &[Value],
    priv_level: u8,
    ctx: &mut UserOpContext<'_>,
    extra_sysregs: &Arc<Mutex<BTreeMap<u32, u64>>>,
) -> ArmSysOpAction {
    if name == "coprocessor_moveto2" && args.len() >= 5 {
        let cpn = args[0].as_u64() as u32;
        let opc1 = args[1].as_u64() as u32;
        let rt_lo = args[2].as_u64() & 0xffff_ffff;
        let rt_hi = args[3].as_u64() & 0xffff_ffff;
        let crm = resolve_arm_cr(ctx, 4, args[4]);
        if priv_level < 1 {
            return ArmSysOpAction::PrivDenied(format!(
                "ARM MCRR p{cpn}, {opc1}, c{crm} denied in USR mode"
            ));
        }
        store_extra_sysreg(extra_sysregs, arm_coproc_pair_key(cpn, opc1, crm, 0), rt_lo);
        store_extra_sysreg(extra_sysregs, arm_coproc_pair_key(cpn, opc1, crm, 1), rt_hi);
        ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
        return ArmSysOpAction::Outcome(UserOpOutcome::Continue(None));
    }
    if args.len() < 6 {
        return ArmSysOpAction::Unhandled;
    }
    let reg = ArmCoprocReg {
        cpn: args[0].as_u64() as u32,
        opc1: args[1].as_u64() as u32,
        opc2: args[2].as_u64() as u32,
        crn: resolve_arm_cr(ctx, 4, args[4]),
        crm: resolve_arm_cr(ctx, 5, args[5]),
    };
    if priv_level < 1 && !is_arm_cp_user_write_allowed(reg) {
        return ArmSysOpAction::PrivDenied(format!(
            "ARM MCR p{}, {}, c{}, c{}, {} denied in USR mode",
            reg.cpn, reg.opc1, reg.crn, reg.crm, reg.opc2
        ));
    }
    if is_arm_tls_reg(reg) {
        return ArmSysOpAction::Unhandled;
    }
    let rt_val = args[3].as_u64() & 0xffff_ffff;
    ctx.fidelity.record(name, ExecutionFidelity::Behavioral);

    if reg.cpn == 15 {
        // CP15 c8: TLB maintenance operations (`opc2=1|3` VA, `opc2=2` ASID, `opc2=0` all).
        if reg.crn == 8 {
            let va = matches!(reg.opc2, 1 | 3).then_some(rt_val & !0xfff);
            let asid = (reg.opc2 == 2).then_some((rt_val & 0xff) as u8);
            return ArmSysOpAction::FlushTlb { va, asid };
        }
        // CP15 c7: instruction cache & branch predictor invalidations + ISB.
        if reg.crn == 7 {
            if reg.crm == 5 && matches!(reg.opc2, 0 | 1 | 6) {
                return ArmSysOpAction::Outcome(UserOpOutcome::FlushIcache);
            }
            if reg.crm == 5 && reg.opc2 == 4 {
                return ArmSysOpAction::SyncPaging;
            }
            // Data cache clean/invalidate and CP15 DSB/DMB are behavioral no-ops on unified SoftMMU.
            return ArmSysOpAction::Outcome(UserOpOutcome::Continue(None));
        }
    }

    let key = arm_coproc_key(reg);
    match key {
        ARM_CP15_CNTP_TVAL => {
            let cval = ctx.cpu.icount.wrapping_add(i64::from(rt_val as i32) as u64);
            store_u64_pair(extra_sysregs, ARM_KEY_CNTP_CVAL, cval);
            store_extra_sysreg(extra_sysregs, key, rt_val);
        }
        ARM_CP15_CNTV_TVAL => {
            let cval = ctx.cpu.icount.wrapping_add(i64::from(rt_val as i32) as u64);
            store_u64_pair(extra_sysregs, ARM_KEY_CNTV_CVAL, cval);
            store_extra_sysreg(extra_sysregs, key, rt_val);
        }
        _ => store_extra_sysreg(extra_sysregs, key, rt_val),
    }

    if matches!(
        key,
        ARM_CP15_SCTLR
            | ARM_CP15_TTBR0
            | ARM_CP15_TTBR1
            | ARM_CP15_TTBCR
            | ARM_CP15_DACR
            | ARM_CP15_CONTEXTIDR
            | ARM_CP15_TPIDRPRW
            | ARM_CP15_CNTFRQ
    ) {
        return ArmSysOpAction::SyncPaging;
    }
    ArmSysOpAction::Outcome(UserOpOutcome::Continue(None))
}

pub(crate) fn load_u64_pair(extra_sysregs: &Arc<Mutex<BTreeMap<u32, u64>>>, lo_key: u32) -> u64 {
    match extra_sysregs.lock() {
        Ok(g) => {
            let lo = g.get(&lo_key).copied().unwrap_or(0) & 0xffff_ffff;
            let hi = g.get(&(lo_key | 1)).copied().unwrap_or(0) & 0xffff_ffff;
            lo | (hi << 32)
        }
        Err(_poison) => 0,
    }
}

fn store_u64_pair(extra_sysregs: &Arc<Mutex<BTreeMap<u32, u64>>>, lo_key: u32, val: u64) {
    store_extra_sysreg(extra_sysregs, lo_key, val & 0xffff_ffff);
    store_extra_sysreg(extra_sysregs, lo_key | 1, val >> 32);
}

const ARM_GPR_NAMES: [&str; 16] = [
    "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12", "sp", "lr",
    "pc",
];
const ARM_MRS_CPSR_MASK: u64 = 0xf8ff_03df;
const ARM_KEY_ACTIVE_MODE: u32 = 0xffff_a380;

fn read_opt_reg(ctx: &UserOpContext<'_>, name: &str) -> u64 {
    match ctx.cpu.get_reg(ctx.isa, name) {
        Ok(v) => v as u64,
        Err(_missing) => 0,
    }
}

fn write_opt_reg(ctx: &mut UserOpContext<'_>, name: &str, val: u64) {
    if ctx.isa.registers.by_name(name).is_some() {
        let _w = ctx
            .cpu
            .set_reg(ctx.isa, name, u128::from(val & 0xffff_ffff));
    }
}

fn active_arm_mode(
    ctx: &UserOpContext<'_>,
    priv_level: u8,
    extra_sysregs: &Arc<Mutex<BTreeMap<u32, u64>>>,
) -> u64 {
    if priv_level == 0 {
        return 0x10;
    }
    let tracked = load_extra_sysreg(extra_sysregs, ARM_KEY_ACTIVE_MODE, 0);
    if tracked != 0 && tracked != 0x10 {
        return tracked & 0x1f;
    }
    let m = read_opt_reg(ctx, "cpsr") & 0x1f;
    if m != 0 && m != 0x10 { m } else { 0x13 }
}

/// Fast-path `MRS` and non-mode-switching, non-IRQ-unmasking `MSR` inline without emitting a
/// `PendingSysOp` host trap (eliminates hundreds of thousands of exits on `local_irq_save`).
fn try_handle_arm_mrs_msr_inline(
    kind: u64,
    word: u32,
    is_thumb: bool,
    priv_level: u8,
    ctx: &mut UserOpContext<'_>,
    extra_sysregs: &Arc<Mutex<BTreeMap<u32, u64>>>,
) -> Option<ArmSysOpAction> {
    use crate::arm_sys_dec::{ARM_SYS_KIND_MRS, ARM_SYS_KIND_MSR};
    match kind {
        ARM_SYS_KIND_MRS => {
            let (read_spsr, rd) = if is_thumb {
                (((word >> 20) & 1) != 0, ((word >> 8) & 0xf) as usize)
            } else {
                (((word >> 22) & 1) != 0, ((word >> 12) & 0xf) as usize)
            };
            if read_spsr && priv_level == 0 {
                return None;
            }
            let val = if read_spsr {
                read_opt_reg(ctx, "spsr")
            } else {
                let mode = active_arm_mode(ctx, priv_level, extra_sysregs);
                let mut cpsr = (read_opt_reg(ctx, "cpsr") & 0x07ff_ffe0) | mode;
                cpsr |= (read_opt_reg(ctx, "NG") & 1) << 31;
                cpsr |= (read_opt_reg(ctx, "ZR") & 1) << 30;
                cpsr |= (read_opt_reg(ctx, "CY") & 1) << 29;
                cpsr |= (read_opt_reg(ctx, "OV") & 1) << 28;
                cpsr |= (read_opt_reg(ctx, "Q") & 1) << 27;
                cpsr & ARM_MRS_CPSR_MASK
            };
            if let Some(name) = ARM_GPR_NAMES.get(rd) {
                write_opt_reg(ctx, name, val);
            }
            Some(ArmSysOpAction::Outcome(UserOpOutcome::Continue(None)))
        }
        ARM_SYS_KIND_MSR => {
            let (write_spsr, field_mask, src_val) = if is_thumb {
                let spsr = ((word >> 20) & 1) != 0;
                let rn = ((word >> 16) & 0xf) as usize;
                let mask = ((word >> 8) & 0xf) as u8;
                let val = ARM_GPR_NAMES
                    .get(rn)
                    .map_or(0, |n| read_opt_reg(ctx, n) & 0xffff_ffff);
                (spsr, mask, val)
            } else {
                let is_imm = ((word >> 25) & 1) != 0;
                let spsr = ((word >> 22) & 1) != 0;
                let mask = ((word >> 16) & 0xf) as u8;
                let val = if is_imm {
                    u64::from((word & 0xff).rotate_right(((word >> 8) & 0xf) * 2))
                } else {
                    ARM_GPR_NAMES
                        .get((word & 0xf) as usize)
                        .map_or(0, |n| read_opt_reg(ctx, n) & 0xffff_ffff)
                };
                (spsr, mask, val)
            };
            let mut bit_mask = 0u64;
            if (field_mask & 1) != 0 {
                bit_mask |= 0x0000_00ff;
            }
            if (field_mask & 2) != 0 {
                bit_mask |= 0x0000_ff00;
            }
            if (field_mask & 4) != 0 {
                bit_mask |= 0x00ff_0000;
            }
            if (field_mask & 8) != 0 {
                bit_mask |= 0xff00_0000;
            }
            if write_spsr {
                if priv_level == 0 {
                    return None;
                }
                let cur = read_opt_reg(ctx, "spsr");
                let next = (cur & !bit_mask) | (src_val & bit_mask);
                write_opt_reg(ctx, "spsr", next);
                let mode = active_arm_mode(ctx, priv_level, extra_sysregs);
                store_extra_sysreg(extra_sysregs, 0xffff_a340 | (mode as u32 & 0x1f), next);
                if mode == 0x13 {
                    write_opt_reg(ctx, "spsr_svc", next);
                }
                return Some(ArmSysOpAction::Outcome(UserOpOutcome::Continue(None)));
            }
            let allowed = if priv_level == 0 {
                bit_mask & 0xf80f_0000
            } else {
                bit_mask & ARM_MRS_CPSR_MASK
            };
            let old_mode = active_arm_mode(ctx, priv_level, extra_sysregs);
            let cur = (read_opt_reg(ctx, "cpsr") & !0x1f) | old_mode;
            let next = (cur & !allowed) | (src_val & allowed);
            let new_mode = next & 0x1f;
            if priv_level >= 1 && new_mode != old_mode {
                return None;
            }
            // Fall back to host trap when unmasking IRQs (I: 1 -> 0) so pending IRQs fire promptly.
            if priv_level >= 1 && (cur & CPSR_BIT_I) != 0 && (next & CPSR_BIT_I) == 0 {
                return None;
            }
            write_opt_reg(ctx, "cpsr", next);
            if (allowed & 0xf800_0000) != 0 {
                write_opt_reg(ctx, "NG", (next >> 31) & 1);
                write_opt_reg(ctx, "ZR", (next >> 30) & 1);
                write_opt_reg(ctx, "CY", (next >> 29) & 1);
                write_opt_reg(ctx, "OV", (next >> 28) & 1);
                write_opt_reg(ctx, "Q", (next >> 27) & 1);
            }
            Some(ArmSysOpAction::Outcome(UserOpOutcome::Continue(None)))
        }
        crate::arm_sys_dec::ARM_SYS_KIND_MRS_BANKED => {
            if priv_level == 0 {
                return None;
            }
            if !arm_cond_passes(ctx, word >> 28) {
                return Some(ArmSysOpAction::Outcome(UserOpOutcome::Continue(None)));
            }
            let key = arm_banked_reg_key(word);
            let rd = ((word >> 12) & 0xf) as usize;
            let val = load_extra_sysreg(extra_sysregs, key, 0);
            if let Some(name) = ARM_GPR_NAMES.get(rd) {
                write_opt_reg(ctx, name, val & 0xffff_ffff);
            }
            Some(ArmSysOpAction::Outcome(UserOpOutcome::Continue(None)))
        }
        crate::arm_sys_dec::ARM_SYS_KIND_MSR_BANKED => {
            if priv_level == 0 {
                return None;
            }
            if !arm_cond_passes(ctx, word >> 28) {
                return Some(ArmSysOpAction::Outcome(UserOpOutcome::Continue(None)));
            }
            let key = arm_banked_reg_key(word);
            let rn = (word & 0xf) as usize;
            let val = ARM_GPR_NAMES
                .get(rn)
                .map_or(0, |n| read_opt_reg(ctx, n) & 0xffff_ffff);
            store_extra_sysreg(extra_sysregs, key, val);
            Some(ArmSysOpAction::Outcome(UserOpOutcome::Continue(None)))
        }
        _ => None,
    }
}

/// Pack `(R, SYSm)` from an ARMv7-A banked `MRS`/`MSR` word into a deterministic `extra_sysregs` key.
pub(crate) const fn arm_banked_reg_key(word: u32) -> u32 {
    let read_spsr = (word >> 22) & 1;
    let m_bit = (word >> 8) & 1;
    let m1 = (word >> 16) & 0xf;
    let sysm = (m_bit << 4) | m1;
    // Map architectural banked SPSR encodings onto the shared `0xffff_a340 | mode` slots.
    if read_spsr != 0 {
        let mode = match sysm {
            0b01110 => 0x11, // FIQ
            0b10000 => 0x12, // IRQ
            0b10010 => 0x13, // SVC
            0b10100 => 0x17, // ABT
            0b10110 => 0x1b, // UND
            0b11100 => 0x16, // MON
            0b11110 => 0x1a, // HYP
            _ => return 0xffff_a3c0 | (sysm & 0x1f),
        };
        return 0xffff_a340 | mode;
    }
    0xffff_a3a0 | (sysm & 0x1f)
}

fn arm_cond_passes(ctx: &UserOpContext<'_>, cond: u32) -> bool {
    let n = (read_opt_reg(ctx, "NG") & 1) != 0;
    let z = (read_opt_reg(ctx, "ZR") & 1) != 0;
    let c = (read_opt_reg(ctx, "CY") & 1) != 0;
    let v = (read_opt_reg(ctx, "OV") & 1) != 0;
    match cond & 0xf {
        0x0 => z,
        0x1 => !z,
        0x2 => c,
        0x3 => !c,
        0x4 => n,
        0x5 => !n,
        0x6 => v,
        0x7 => !v,
        0x8 => c && !z,
        0x9 => !c || z,
        0xa => n == v,
        0xb => n != v,
        0xc => !z && (n == v),
        0xd => z || (n != v),
        _ => true,
    }
}
