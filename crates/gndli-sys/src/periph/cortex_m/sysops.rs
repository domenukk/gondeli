//! Inline `CALLOTHER` handlers for ARMv8-M / Cortex-M33 system ops, exclusive atomics,
//! FPv5-SP rounding/min/max/conversion ops, and saturating DSP arithmetic.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use gndli_core::Address;
use gndli_emu::{EmuExit, UserOpContext, UserOpOutcome, Value};
use gndli_sleigh::ExecutionFidelity;

use crate::sys_userops_arm::{load_extra_sysreg, store_extra_sysreg};

use super::decoder::{
    CM_OP_CPS, CM_OP_INV_EXCL, CM_OP_LDREX, CM_OP_MRS, CM_OP_MSR, CM_OP_QSAT_ARITH, CM_OP_SEV,
    CM_OP_SEVL, CM_OP_STKOF, CM_OP_STREX, CM_OP_SVC, CM_OP_SYNC_PRIV, CM_OP_UDF, CM_OP_USAT_SSAT,
    CM_OP_VCVT_F32_TO_I32, CM_OP_WFE, CM_OP_WFI, CM_SYS_USEROP_NAME,
};
use super::{
    CM_CONTROL_FPCA, CM_CONTROL_NPRIV, CM_CONTROL_SPSEL, CM_EXC_NMI, CM_KEY_BASEPRI,
    CM_KEY_CONTROL, CM_KEY_EVENT_REG, CM_KEY_FAULTMASK, CM_KEY_FP_INEXACT, CM_KEY_IPSR, CM_KEY_MSP,
    CM_KEY_MSPLIM, CM_KEY_PRIMASK, CM_KEY_PSP, CM_KEY_PSPLIM, CM_KEY_SEEN_SEV_EPOCH,
    CM_KEY_WAIT_MODE, CM_WAIT_WFE, CM_WAIT_WFI, CortexMRuntime,
};

const GPR_NAMES: [&str; 16] = [
    "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12", "sp", "lr",
    "pc",
];
const S_REG_NAMES: [&str; 32] = [
    "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "s12", "s13", "s14",
    "s15", "s16", "s17", "s18", "s19", "s20", "s21", "s22", "s23", "s24", "s25", "s26", "s27",
    "s28", "s29", "s30", "s31",
];

const CPSR_BIT_F: u64 = 1 << 6;
const CPSR_BIT_I: u64 = 1 << 7;
const SP_ALIGN_MASK: u32 = !3;
const SPLIM_ALIGN_MASK: u32 = !7;
const IPSR_MASK: u64 = 0x1ff;
const F32_QNAN_BITS: u32 = 0x7fc0_0000;
const F64_QNAN_BITS: u64 = 0x7ff8_0000_0000_0000;

const SYSM_MSP: u32 = 8;
const SYSM_PSP: u32 = 9;
const SYSM_MSPLIM: u32 = 10;
const SYSM_PSPLIM: u32 = 11;
const SYSM_PRIMASK: u32 = 16;
const SYSM_BASEPRI: u32 = 17;
const SYSM_BASEPRI_MAX: u32 = 18;
const SYSM_FAULTMASK: u32 = 19;
const SYSM_CONTROL: u32 = 20;

const FP_RM_TIEEVEN: u64 = 0;
const FP_RM_POSINF: u64 = 1;
const FP_RM_NEGINF: u64 = 2;
const FP_RM_ZERO: u64 = 3;
const FP_RM_TIEAWAY: u64 = 4;
const FP_RM_ODD: u64 = 5;

/// Outcome of attempting to handle a `CALLOTHER` userop in Cortex-M33 mode.
pub(crate) enum CortexMSysOpAction {
    /// Not handled here; fall through to standard `SysUserOpHandler` dispatch.
    Unhandled,
    /// Completed inline without exiting the emulation loop.
    Outcome(UserOpOutcome),
    /// Enter wait state (`WFI`/`WFE`), advancing PC to `next_addr`.
    EnterWait,
    /// Re-check pending interrupts immediately (after unmasking `PRIMASK`/`BASEPRI`/`FAULTMASK`).
    CheckIrq,
    /// Escalate a synchronous trap/control action to `Chip::cortex_m_handle_sys_insn`.
    ChipTrap { kind: u64, word: u32 },
}

/// Shared Cortex-M33 execution environment passed into [`try_handle_cortex_m_sysop`].
pub(crate) struct CmSysEnv<'a> {
    pub(crate) rt: &'a CortexMRuntime,
    pub(crate) priv_level: u8,
    pub(crate) irq_unmask_trap: &'a AtomicBool,
    pub(crate) extra_sysregs: &'a Arc<Mutex<BTreeMap<u32, u64>>>,
}

/// Convenience dispatcher invoked from `SysUserOpHandler::handle`, mapping
/// [`CortexMSysOpAction`] directly into a `UserOpOutcome` or queued `PendingSysOp`.
pub(crate) fn dispatch_cortex_m_sysop(
    handler: &crate::chip_ops::SysUserOpHandler,
    priv_level: u8,
    name: &str,
    args: &[Value],
    out_size: Option<u8>,
    ctx: &mut UserOpContext<'_>,
) -> Result<Option<UserOpOutcome>, EmuExit> {
    let Some(ref rt) = handler.cortex_m_rt else {
        return Ok(None);
    };
    let env = CmSysEnv {
        rt,
        priv_level,
        irq_unmask_trap: &handler.irq_unmask_trap,
        extra_sysregs: &handler.extra_sysregs,
    };
    let next_addr = ctx.next_addr.offset;
    match try_handle_cortex_m_sysop(env, name, args, out_size, ctx)? {
        CortexMSysOpAction::Outcome(out) => Ok(Some(out)),
        CortexMSysOpAction::EnterWait => Ok(Some(
            handler.emit_sysop(crate::chip_ops::PendingSysOp::Wfi { next_addr })?,
        )),
        CortexMSysOpAction::CheckIrq => Ok(Some(
            handler.emit_sysop(crate::chip_ops::PendingSysOp::CheckIrq { next_addr })?,
        )),
        CortexMSysOpAction::ChipTrap { kind, word } => Ok(Some(handler.emit_sysop(
            crate::chip_ops::PendingSysOp::ArmSysInsn {
                kind,
                word,
                is_thumb: true,
                next_addr,
            },
        )?)),
        CortexMSysOpAction::Unhandled => Ok(None),
    }
}

/// Dispatch Cortex-M33 `CALLOTHER` userops ahead of ARMv7/default handlers.
pub(crate) fn try_handle_cortex_m_sysop(
    env: CmSysEnv<'_>,
    name: &str,
    args: &[Value],
    out_size: Option<u8>,
    ctx: &mut UserOpContext<'_>,
) -> Result<CortexMSysOpAction, EmuExit> {
    let rt = env.rt;
    let priv_level = env.priv_level;
    let irq_unmask_trap = env.irq_unmask_trap;
    let extra_sysregs = env.extra_sysregs;
    let width = out_size.unwrap_or(4);
    if name == CM_SYS_USEROP_NAME {
        let kind = args.first().map_or(0, Value::as_u64);
        let word = args.get(1).map_or(0, |v| v.as_u64() as u32);
        let extra = args.get(2).map_or(0, Value::as_u64);
        return handle_cm_synthetic(&env, kind, word, extra, ctx);
    }

    match name {
        // Keep `TMode = 1` on Cortex-M while preserving raw bit 0 inside `TB` for `EXC_RETURN`.
        "setISAMode" => {
            let bit0 = args.first().is_some_and(|v| !v.is_zero());
            write_reg_opt(ctx, "TB", u64::from(bit0));
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::SetIsaMode(true)))
        }
        "FPMaxNum" | "FPMinNum" => {
            let is_max = name == "FPMaxNum";
            let a = args.first().copied().unwrap_or(Value::zero(width));
            let b = args.get(1).copied().unwrap_or(Value::zero(width));
            let res = eval_fp_minmax_num(a, b, width, is_max);
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(Some(
                res,
            ))))
        }
        "FPRoundInt" => {
            let src = args.first().copied().unwrap_or(Value::zero(width));
            let rmode = args.get(2).map_or(FP_RM_TIEEVEN, Value::as_u64);
            let exact = args.get(3).is_some_and(|v| !v.is_zero());
            let rounded = eval_fp_round_int(src, width, rmode);
            if exact {
                store_extra_sysreg(extra_sysregs, CM_KEY_FP_INEXACT, u64::from(rounded.inexact));
            }
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(Some(
                rounded.value,
            ))))
        }
        "FPConvertInexact" => {
            let flag = load_extra_sysreg(extra_sysregs, CM_KEY_FP_INEXACT, 0) & 1;
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(Some(
                Value::from_u64(flag, width),
            ))))
        }
        "VectorFloatToSigned" | "VectorFloatToUnsigned" => {
            let src = args.first().copied().unwrap_or(Value::zero(4));
            let rmode = args.get(1).map_or(FP_RM_ZERO, Value::as_u64);
            let is_signed = name == "VectorFloatToSigned";
            let f = f32::from_bits(src.as_u64() as u32);
            let out = convert_f32_to_i32_bits(f, is_signed, rmode);
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(Some(
                Value::from_u64(u64::from(out), width),
            ))))
        }
        "ClearExclusiveLocal" => {
            ctx.cpu.exclusive.clear();
            if let Some(ref hub) = rt.exclusive_hub {
                hub.clear_core(rt.core_id);
            }
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None)))
        }
        "ExclusiveAccess" => {
            let addr = args.first().map_or(0, Value::as_u64) & 0xffff_ffff;
            let space = ctx.isa.default_space;
            ctx.cpu.exclusive.reserve(space, addr, 4);
            if let Some(ref hub) = rt.exclusive_hub {
                let obs = read_u32_le_opt(ctx, addr, 4);
                let _ok = hub.reserve(rt.core_id, addr, 4, obs);
            }
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None)))
        }
        "hasExclusiveAccess" => {
            let addr = args.first().map_or(0, Value::as_u64) & 0xffff_ffff;
            let space = ctx.isa.default_space;
            let local_ok = ctx.cpu.exclusive.check_and_clear(space, addr);
            let ok = if let Some(ref hub) = rt.exclusive_hub {
                let cur = read_u32_le_opt(ctx, addr, 4);
                local_ok && hub.check_and_consume(rt.core_id, addr, 4, cur)
            } else {
                local_ok
            };
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(Some(
                Value::from_bool(ok, width),
            ))))
        }
        "SendEvent" => {
            if let Some(ref hub) = rt.event_hub {
                let _ep = hub.send_event();
            }
            store_extra_sysreg(extra_sysregs, CM_KEY_EVENT_REG, 1);
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None)))
        }
        "SendEventLocally" => {
            store_extra_sysreg(extra_sysregs, CM_KEY_EVENT_REG, 1);
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None)))
        }
        "software_bkpt" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Exit(
                EmuExit::Breakpoint(ctx.addr),
            )))
        }
        "software_udf" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            let imm = args.first().map_or(0, |v| v.as_u64() as u32);
            Ok(CortexMSysOpAction::ChipTrap {
                kind: CM_OP_UDF,
                word: imm,
            })
        }
        "software_interrupt" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            let imm = args.first().map_or(0, |v| v.as_u64() as u32);
            Ok(CortexMSysOpAction::ChipTrap {
                kind: CM_OP_SVC,
                word: imm,
            })
        }
        // Fallback handlers for unwrapped `ARM8m_le.sla` `MRS`/`MSR` userops.
        "getMainStackPointer" => {
            let v = if priv_level >= 1 {
                read_sysm(rt, SYSM_MSP, priv_level, ctx, extra_sysregs)
            } else {
                0
            };
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(Some(
                Value::from_u64(u64::from(v), width),
            ))))
        }
        "getProcessStackPointer" => {
            let v = if priv_level >= 1 {
                read_sysm(rt, SYSM_PSP, priv_level, ctx, extra_sysregs)
            } else {
                0
            };
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(Some(
                Value::from_u64(u64::from(v), width),
            ))))
        }
        "setMainStackPointer" => {
            let val = args.first().map_or(0, |v| v.as_u64() as u32);
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(write_sysm(&env, SYSM_MSP, 0, val, ctx))
        }
        "setProcessStackPointer" => {
            let val = args.first().map_or(0, |v| v.as_u64() as u32);
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(write_sysm(&env, SYSM_PSP, 0, val, ctx))
        }
        "getMainStackPointerLimit" => {
            let v = read_sysm(rt, SYSM_MSPLIM, priv_level, ctx, extra_sysregs);
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(Some(
                Value::from_u64(u64::from(v), width),
            ))))
        }
        "getProcessStackPointerLimit" => {
            let v = read_sysm(rt, SYSM_PSPLIM, priv_level, ctx, extra_sysregs);
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(Some(
                Value::from_u64(u64::from(v), width),
            ))))
        }
        "setMainStackPointerLimit" => {
            let val = args.first().map_or(0, |v| v.as_u64() as u32);
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(write_sysm(&env, SYSM_MSPLIM, 0, val, ctx))
        }
        "setProcStackPointerLimit" | "setProcessStackPointerLimit" => {
            let val = args.first().map_or(0, |v| v.as_u64() as u32);
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(write_sysm(&env, SYSM_PSPLIM, 0, val, ctx))
        }
        "getBasePriority" => {
            let v = read_sysm(rt, SYSM_BASEPRI, priv_level, ctx, extra_sysregs);
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(Some(
                Value::from_u64(u64::from(v), width),
            ))))
        }
        "setBasePriority" => {
            let val = args.first().map_or(0, |v| v.as_u64() as u32);
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(write_sysm(&env, SYSM_BASEPRI, 0, val, ctx))
        }
        "isThreadModePrivileged" => {
            let ctrl = load_extra_sysreg(extra_sysregs, CM_KEY_CONTROL, 0) as u32;
            let privileged = (ctrl & CM_CONTROL_NPRIV) == 0;
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(Some(
                Value::from_bool(privileged, width),
            ))))
        }
        "isUsingMainStack" => {
            let using_msp = is_msp_active(extra_sysregs);
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(Some(
                Value::from_bool(using_msp, width),
            ))))
        }
        "isThreadMode" => {
            let ipsr = load_extra_sysreg(extra_sysregs, CM_KEY_IPSR, 0) & IPSR_MASK;
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(Some(
                Value::from_bool(ipsr == 0, width),
            ))))
        }
        "disableIRQinterrupts" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            if priv_level >= 1 {
                store_extra_sysreg(extra_sysregs, CM_KEY_PRIMASK, 1);
                update_cpsr_bits(ctx, CPSR_BIT_I, CPSR_BIT_I);
            }
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None)))
        }
        "enableIRQinterrupts" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            if priv_level >= 1 {
                let prev = load_extra_sysreg(extra_sysregs, CM_KEY_PRIMASK, 0) & 1;
                // Unwrapped `ARM8m_le.sla` `MSR PRIMASK, Rn` passes 1 arg `(Rn & 1) == 1`.
                let next = match args.first() {
                    Some(v) => u64::from(!v.is_zero()),
                    None => 0,
                };
                store_extra_sysreg(extra_sysregs, CM_KEY_PRIMASK, next);
                update_cpsr_bits(ctx, CPSR_BIT_I, if next != 0 { CPSR_BIT_I } else { 0 });
                if prev == 1 && next == 0 && irq_unmask_trap.load(Ordering::Acquire) {
                    return Ok(CortexMSysOpAction::CheckIrq);
                }
            }
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None)))
        }
        "isIRQinterruptsEnabled" => {
            // Unwrapped `ARM8m_le.sla` assigns `Rd = isIRQinterruptsEnabled()` for `MRS PRIMASK`.
            let primask = if priv_level >= 1 {
                load_extra_sysreg(extra_sysregs, CM_KEY_PRIMASK, 0) & 1
            } else {
                0
            };
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(Some(
                Value::from_u64(primask, width),
            ))))
        }
        "WaitForEvent" => handle_cm_wfe(rt, ctx, extra_sysregs),
        "WaitForInterrupt" => {
            store_extra_sysreg(extra_sysregs, CM_KEY_WAIT_MODE, CM_WAIT_WFI);
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            Ok(CortexMSysOpAction::EnterWait)
        }
        _ => Ok(CortexMSysOpAction::Unhandled),
    }
}

fn handle_cm_synthetic(
    env: &CmSysEnv<'_>,
    kind: u64,
    word: u32,
    extra: u64,
    ctx: &mut UserOpContext<'_>,
) -> Result<CortexMSysOpAction, EmuExit> {
    let rt = env.rt;
    let priv_level = env.priv_level;
    let irq_unmask_trap = env.irq_unmask_trap;
    let extra_sysregs = env.extra_sysregs;
    ctx.fidelity
        .record(CM_SYS_USEROP_NAME, ExecutionFidelity::Architectural);
    match kind {
        CM_OP_MRS => {
            let rd = ((word >> 8) & 0xf) as usize;
            let sysm = word & 0xff;
            let val = read_sysm(rt, sysm, priv_level, ctx, extra_sysregs);
            write_gpr(ctx, rd, val);
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None)))
        }
        CM_OP_MSR => {
            let rn = ((word >> 16) & 0xf) as usize;
            let mask = (word >> 10) & 0x3;
            let sysm = word & 0xff;
            let val = read_gpr(ctx, rn);
            Ok(write_sysm(env, sysm, mask, val, ctx))
        }
        CM_OP_CPS => {
            if priv_level >= 1 {
                let disable = ((word >> 4) & 1) != 0;
                let affect_i = ((word >> 1) & 1) != 0;
                let affect_f = (word & 1) != 0;
                let mut unmasked = false;
                if affect_i {
                    let prev = load_extra_sysreg(extra_sysregs, CM_KEY_PRIMASK, 0) & 1;
                    let next = u64::from(disable);
                    store_extra_sysreg(extra_sysregs, CM_KEY_PRIMASK, next);
                    update_cpsr_bits(ctx, CPSR_BIT_I, if disable { CPSR_BIT_I } else { 0 });
                    unmasked |= prev == 1 && next == 0;
                }
                if affect_f {
                    let ipsr = load_extra_sysreg(extra_sysregs, CM_KEY_IPSR, 0) & IPSR_MASK;
                    if !disable || ipsr != u64::from(CM_EXC_NMI) {
                        let prev = load_extra_sysreg(extra_sysregs, CM_KEY_FAULTMASK, 0) & 1;
                        let next = u64::from(disable);
                        store_extra_sysreg(extra_sysregs, CM_KEY_FAULTMASK, next);
                        update_cpsr_bits(ctx, CPSR_BIT_F, if disable { CPSR_BIT_F } else { 0 });
                        unmasked |= prev == 1 && next == 0;
                    }
                }
                if unmasked && irq_unmask_trap.load(Ordering::Acquire) {
                    return Ok(CortexMSysOpAction::CheckIrq);
                }
            }
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None)))
        }
        CM_OP_SEV => {
            if let Some(ref hub) = rt.event_hub {
                let ep = hub.send_event();
                store_extra_sysreg(extra_sysregs, CM_KEY_SEEN_SEV_EPOCH, ep);
            }
            store_extra_sysreg(extra_sysregs, CM_KEY_EVENT_REG, 1);
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None)))
        }
        CM_OP_SEVL => {
            store_extra_sysreg(extra_sysregs, CM_KEY_EVENT_REG, 1);
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None)))
        }
        CM_OP_WFE => handle_cm_wfe(rt, ctx, extra_sysregs),
        CM_OP_WFI => {
            store_extra_sysreg(extra_sysregs, CM_KEY_WAIT_MODE, CM_WAIT_WFI);
            Ok(CortexMSysOpAction::EnterWait)
        }
        CM_OP_VCVT_F32_TO_I32 => {
            let hw1 = (word >> 16) as u16;
            let hw2 = (word & 0xffff) as u16;
            let sd = ((((hw2 >> 12) & 0xf) << 1) | ((hw1 >> 6) & 1)) as usize;
            let sm = (((hw2 & 0xf) << 1) | ((hw2 >> 5) & 1)) as usize;
            let (is_signed, rmode) = if (hw1 & 0xffbc) == 0xfebc {
                let rm_field = u64::from(hw1 & 3);
                let rm = match rm_field {
                    0 => FP_RM_TIEAWAY,
                    1 => FP_RM_TIEEVEN,
                    2 => FP_RM_POSINF,
                    _ => FP_RM_NEGINF,
                };
                (((hw2 >> 7) & 1) != 0, rm)
            } else {
                let signed = (hw1 & 1) != 0;
                let round_zero = ((hw2 >> 7) & 1) != 0;
                let rm = if round_zero {
                    FP_RM_ZERO
                } else {
                    (read_reg_opt(ctx, "fpscr") >> 22) & 3
                };
                (signed, rm)
            };
            let bits = read_s_reg(ctx, sm);
            let res = convert_f32_to_i32_bits(f32::from_bits(bits), is_signed, rmode);
            write_s_reg(ctx, sd, res);
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None)))
        }
        CM_OP_QSAT_ARITH => {
            let rn = ((word >> 16) & 0xf) as usize;
            let rd = ((word >> 8) & 0xf) as usize;
            let op = (word >> 4) & 0x3;
            let rm = (word & 0xf) as usize;
            let vn = i64::from(read_gpr(ctx, rn) as i32);
            let vm = i64::from(read_gpr(ctx, rm) as i32);
            let (rhs, sat_dbl) = if (op & 1) != 0 {
                sat_i32(vn.wrapping_mul(2))
            } else {
                (vn as i32, false)
            };
            let sum = if (op & 2) != 0 {
                vm - i64::from(rhs)
            } else {
                vm + i64::from(rhs)
            };
            let (res, sat_op) = sat_i32(sum);
            write_gpr(ctx, rd, res as u32);
            if sat_dbl || sat_op {
                write_reg_opt(ctx, "Q", 1);
            }
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None)))
        }
        CM_OP_USAT_SSAT => {
            let is_unsigned = extra != 0;
            let hw1 = (word >> 16) as u16;
            let hw2 = (word & 0xffff) as u16;
            let rn = (hw1 & 0xf) as usize;
            let rd = ((hw2 >> 8) & 0xf) as usize;
            let outcome = eval_usat_ssat(read_gpr(ctx, rn), hw1, hw2, is_unsigned);
            write_gpr(ctx, rd, outcome.value);
            if outcome.saturated {
                write_reg_opt(ctx, "Q", 1);
            }
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None)))
        }
        CM_OP_LDREX => {
            let width = (extra & 0xf) as usize;
            let rn = ((extra >> 4) & 0xf) as usize;
            let rt_idx = ((extra >> 8) & 0xf) as usize;
            let imm = ((extra >> 16) & 0xffff) as u32;
            let ea = u64::from(read_gpr(ctx, rn).wrapping_add(imm));
            let space = ctx.isa.default_space;
            let mut buf = [0u8; 4];
            ctx.mmu
                .read_bytes(Address::new(space, ea), &mut buf[..width])
                .map_err(|fault| fault.into_emu_exit())?;
            let val = u32::from_le_bytes(buf);
            ctx.cpu.exclusive.reserve(space, ea, width as u64);
            if let Some(ref hub) = rt.exclusive_hub {
                let _ok = hub.reserve(rt.core_id, ea, width as u8, val);
            }
            write_gpr(ctx, rt_idx, val);
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None)))
        }
        CM_OP_STREX => {
            let width = (extra & 0xf) as usize;
            let rn = ((extra >> 4) & 0xf) as usize;
            let rt_idx = ((extra >> 8) & 0xf) as usize;
            let rd = ((extra >> 12) & 0xf) as usize;
            let imm = ((extra >> 16) & 0xffff) as u32;
            let ea = u64::from(read_gpr(ctx, rn).wrapping_add(imm));
            let space = ctx.isa.default_space;
            let local_ok = ctx.cpu.exclusive.check_and_clear(space, ea);
            let can_store = if local_ok {
                if let Some(ref hub) = rt.exclusive_hub {
                    let mut cur_buf = [0u8; 4];
                    match ctx
                        .mmu
                        .read_bytes(Address::new(space, ea), &mut cur_buf[..width])
                    {
                        Ok(()) => {
                            let cur_val = u32::from_le_bytes(cur_buf);
                            hub.check_and_consume(rt.core_id, ea, width as u8, cur_val)
                        }
                        Err(fault) => return Err(fault.into_emu_exit()),
                    }
                } else {
                    true
                }
            } else {
                if let Some(ref hub) = rt.exclusive_hub {
                    hub.clear_core(rt.core_id);
                }
                false
            };
            if can_store {
                let raw = read_gpr(ctx, rt_idx).to_le_bytes();
                ctx.mmu
                    .write_bytes(Address::new(space, ea), &raw[..width])
                    .map_err(|fault| fault.into_emu_exit())?;
                if let Some(ref hub) = rt.exclusive_hub {
                    hub.invalidate_addr(ea);
                }
                write_gpr(ctx, rd, 0);
            } else {
                write_gpr(ctx, rd, 1);
            }
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None)))
        }
        CM_OP_INV_EXCL => {
            let rn = (extra & 0xf) as usize;
            let ea = u64::from(read_gpr(ctx, rn));
            if let Some(ref hub) = rt.exclusive_hub {
                hub.invalidate_addr(ea);
            }
            Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None)))
        }
        CM_OP_STKOF => Ok(CortexMSysOpAction::ChipTrap {
            kind: CM_OP_STKOF,
            word,
        }),
        _ => Ok(CortexMSysOpAction::Unhandled),
    }
}

fn handle_cm_wfe(
    rt: &CortexMRuntime,
    ctx: &mut UserOpContext<'_>,
    extra_sysregs: &Arc<Mutex<BTreeMap<u32, u64>>>,
) -> Result<CortexMSysOpAction, EmuExit> {
    ctx.fidelity
        .record("WaitForEvent", ExecutionFidelity::Architectural);
    let mut event_set = (load_extra_sysreg(extra_sysregs, CM_KEY_EVENT_REG, 0) & 1) != 0;
    if let Some(ref hub) = rt.event_hub {
        let cur_ep = hub.epoch();
        let seen_ep = load_extra_sysreg(extra_sysregs, CM_KEY_SEEN_SEV_EPOCH, 0);
        if cur_ep != seen_ep {
            store_extra_sysreg(extra_sysregs, CM_KEY_SEEN_SEV_EPOCH, cur_ep);
            event_set = true;
        }
    }
    if event_set {
        store_extra_sysreg(extra_sysregs, CM_KEY_EVENT_REG, 0);
        store_extra_sysreg(extra_sysregs, super::CM_KEY_WAIT_MODE, super::CM_WAIT_NONE);
        Ok(CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None)))
    } else {
        store_extra_sysreg(extra_sysregs, CM_KEY_WAIT_MODE, CM_WAIT_WFE);
        Ok(CortexMSysOpAction::EnterWait)
    }
}

pub(crate) fn is_msp_active(extra_sysregs: &Arc<Mutex<BTreeMap<u32, u64>>>) -> bool {
    let ipsr = load_extra_sysreg(extra_sysregs, CM_KEY_IPSR, 0) & IPSR_MASK;
    if ipsr != 0 {
        return true;
    }
    let ctrl = load_extra_sysreg(extra_sysregs, CM_KEY_CONTROL, 0) as u32;
    (ctrl & CM_CONTROL_SPSEL) == 0
}

fn read_shadow_fpca(rt: &CortexMRuntime, ctx: &UserOpContext<'_>) -> u32 {
    let mut b = [0u8; 1];
    ctx.cpu
        .reg_file
        .read_raw(ctx.isa.register_space, rt.shadow.fpca_offset, &mut b);
    u32::from(b[0] & 1)
}

fn write_shadow_fpca(rt: &CortexMRuntime, ctx: &mut UserOpContext<'_>, active: bool) {
    ctx.cpu.reg_file.write_raw(
        ctx.isa.register_space,
        rt.shadow.fpca_offset,
        &[u8::from(active)],
    );
}

fn write_shadow_splim(rt: &CortexMRuntime, ctx: &mut UserOpContext<'_>, limit: u32) {
    ctx.cpu.reg_file.write_raw(
        ctx.isa.register_space,
        rt.shadow.splim_offset,
        &limit.to_le_bytes(),
    );
}

fn read_sysm(
    rt: &CortexMRuntime,
    sysm: u32,
    priv_level: u8,
    ctx: &UserOpContext<'_>,
    extra_sysregs: &Arc<Mutex<BTreeMap<u32, u64>>>,
) -> u32 {
    match sysm {
        0..=7 => {
            let mut val = 0u32;
            if (sysm & 4) == 0 {
                val |= ((read_reg_opt(ctx, "NG") & 1) as u32) << 31;
                val |= ((read_reg_opt(ctx, "ZR") & 1) as u32) << 30;
                val |= ((read_reg_opt(ctx, "CY") & 1) as u32) << 29;
                val |= ((read_reg_opt(ctx, "OV") & 1) as u32) << 28;
                val |= ((read_reg_opt(ctx, "Q") & 1) as u32) << 27;
                val |= (read_reg_opt(ctx, "cpsr") as u32) & 0x000f_0000;
            }
            if (sysm & 1) != 0 {
                val |= (load_extra_sysreg(extra_sysregs, CM_KEY_IPSR, 0) & IPSR_MASK) as u32;
            }
            val
        }
        SYSM_MSP if priv_level >= 1 => {
            if is_msp_active(extra_sysregs) {
                read_gpr(ctx, 13)
            } else {
                load_extra_sysreg(extra_sysregs, CM_KEY_MSP, 0) as u32
            }
        }
        SYSM_PSP if priv_level >= 1 => {
            if !is_msp_active(extra_sysregs) {
                read_gpr(ctx, 13)
            } else {
                load_extra_sysreg(extra_sysregs, CM_KEY_PSP, 0) as u32
            }
        }
        SYSM_MSPLIM if priv_level >= 1 => load_extra_sysreg(extra_sysregs, CM_KEY_MSPLIM, 0) as u32,
        SYSM_PSPLIM if priv_level >= 1 => load_extra_sysreg(extra_sysregs, CM_KEY_PSPLIM, 0) as u32,
        SYSM_PRIMASK if priv_level >= 1 => {
            (load_extra_sysreg(extra_sysregs, CM_KEY_PRIMASK, 0) & 1) as u32
        }
        SYSM_BASEPRI | SYSM_BASEPRI_MAX if priv_level >= 1 => {
            (load_extra_sysreg(extra_sysregs, CM_KEY_BASEPRI, 0) & 0xff) as u32
        }
        SYSM_FAULTMASK if priv_level >= 1 => {
            (load_extra_sysreg(extra_sysregs, CM_KEY_FAULTMASK, 0) & 1) as u32
        }
        SYSM_CONTROL => {
            let ctrl = (load_extra_sysreg(extra_sysregs, CM_KEY_CONTROL, 0) as u32)
                & (CM_CONTROL_NPRIV | CM_CONTROL_SPSEL);
            let fpca = if rt.fp_enabled {
                read_shadow_fpca(rt, ctx) << 2
            } else {
                0
            };
            ctrl | fpca
        }
        _ => 0,
    }
}

fn write_sysm(
    env: &CmSysEnv<'_>,
    sysm: u32,
    mask: u32,
    val: u32,
    ctx: &mut UserOpContext<'_>,
) -> CortexMSysOpAction {
    let rt = env.rt;
    let priv_level = env.priv_level;
    let irq_unmask_trap = env.irq_unmask_trap;
    let extra_sysregs = env.extra_sysregs;
    match sysm {
        0..=7 if (sysm & 4) == 0 => {
            if (mask & 0b10) != 0 || mask == 0 {
                write_reg_opt(ctx, "NG", u64::from((val >> 31) & 1));
                write_reg_opt(ctx, "ZR", u64::from((val >> 30) & 1));
                write_reg_opt(ctx, "CY", u64::from((val >> 29) & 1));
                write_reg_opt(ctx, "OV", u64::from((val >> 28) & 1));
                write_reg_opt(ctx, "Q", u64::from((val >> 27) & 1));
                update_cpsr_bits(ctx, 0xf800_0000, u64::from(val & 0xf800_0000));
            }
            if (mask & 0b01) != 0 {
                update_cpsr_bits(ctx, 0x000f_0000, u64::from(val & 0x000f_0000));
            }
            CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None))
        }
        SYSM_MSP if priv_level >= 1 => {
            let aligned = val & SP_ALIGN_MASK;
            let limit = load_extra_sysreg(extra_sysregs, CM_KEY_MSPLIM, 0) as u32;
            if aligned < limit {
                return CortexMSysOpAction::ChipTrap {
                    kind: CM_OP_STKOF,
                    word: aligned,
                };
            }
            store_extra_sysreg(extra_sysregs, CM_KEY_MSP, u64::from(aligned));
            if is_msp_active(extra_sysregs) {
                write_gpr(ctx, 13, aligned);
            }
            CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None))
        }
        SYSM_PSP if priv_level >= 1 => {
            let aligned = val & SP_ALIGN_MASK;
            let limit = load_extra_sysreg(extra_sysregs, CM_KEY_PSPLIM, 0) as u32;
            if aligned < limit {
                return CortexMSysOpAction::ChipTrap {
                    kind: CM_OP_STKOF,
                    word: aligned,
                };
            }
            store_extra_sysreg(extra_sysregs, CM_KEY_PSP, u64::from(aligned));
            if !is_msp_active(extra_sysregs) {
                write_gpr(ctx, 13, aligned);
            }
            CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None))
        }
        SYSM_MSPLIM if priv_level >= 1 => {
            let aligned = val & SPLIM_ALIGN_MASK;
            store_extra_sysreg(extra_sysregs, CM_KEY_MSPLIM, u64::from(aligned));
            if is_msp_active(extra_sysregs) {
                write_shadow_splim(rt, ctx, aligned);
            }
            CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None))
        }
        SYSM_PSPLIM if priv_level >= 1 => {
            let aligned = val & SPLIM_ALIGN_MASK;
            store_extra_sysreg(extra_sysregs, CM_KEY_PSPLIM, u64::from(aligned));
            if !is_msp_active(extra_sysregs) {
                write_shadow_splim(rt, ctx, aligned);
            }
            CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None))
        }
        SYSM_PRIMASK if priv_level >= 1 => {
            let prev = load_extra_sysreg(extra_sysregs, CM_KEY_PRIMASK, 0) & 1;
            let next = u64::from(val & 1);
            store_extra_sysreg(extra_sysregs, CM_KEY_PRIMASK, next);
            update_cpsr_bits(ctx, CPSR_BIT_I, if next != 0 { CPSR_BIT_I } else { 0 });
            if prev == 1 && next == 0 && irq_unmask_trap.load(Ordering::Acquire) {
                CortexMSysOpAction::CheckIrq
            } else {
                CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None))
            }
        }
        SYSM_BASEPRI if priv_level >= 1 => {
            let prev = load_extra_sysreg(extra_sysregs, CM_KEY_BASEPRI, 0) & 0xff;
            let next = u64::from(val & 0xff);
            store_extra_sysreg(extra_sysregs, CM_KEY_BASEPRI, next);
            let relaxed = prev != 0 && (next == 0 || next > prev);
            if relaxed && irq_unmask_trap.load(Ordering::Acquire) {
                CortexMSysOpAction::CheckIrq
            } else {
                CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None))
            }
        }
        SYSM_BASEPRI_MAX if priv_level >= 1 => {
            let cand = u64::from(val & 0xff);
            if cand != 0 {
                let prev = load_extra_sysreg(extra_sysregs, CM_KEY_BASEPRI, 0) & 0xff;
                if prev == 0 || cand < prev {
                    store_extra_sysreg(extra_sysregs, CM_KEY_BASEPRI, cand);
                }
            }
            CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None))
        }
        SYSM_FAULTMASK if priv_level >= 1 => {
            let ipsr = load_extra_sysreg(extra_sysregs, CM_KEY_IPSR, 0) & IPSR_MASK;
            let next = u64::from(val & 1);
            if next == 0 || ipsr != u64::from(CM_EXC_NMI) {
                let prev = load_extra_sysreg(extra_sysregs, CM_KEY_FAULTMASK, 0) & 1;
                store_extra_sysreg(extra_sysregs, CM_KEY_FAULTMASK, next);
                update_cpsr_bits(ctx, CPSR_BIT_F, if next != 0 { CPSR_BIT_F } else { 0 });
                if prev == 1 && next == 0 && irq_unmask_trap.load(Ordering::Acquire) {
                    return CortexMSysOpAction::CheckIrq;
                }
            }
            CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None))
        }
        SYSM_CONTROL if priv_level >= 1 => {
            let ipsr = load_extra_sysreg(extra_sysregs, CM_KEY_IPSR, 0) & IPSR_MASK;
            let old_ctrl = load_extra_sysreg(extra_sysregs, CM_KEY_CONTROL, 0) as u32;
            let new_npriv = val & CM_CONTROL_NPRIV;
            let new_spsel = if ipsr == 0 {
                val & CM_CONTROL_SPSEL
            } else {
                old_ctrl & CM_CONTROL_SPSEL
            };
            if ipsr == 0 && new_spsel != (old_ctrl & CM_CONTROL_SPSEL) {
                let cur_sp = read_gpr(ctx, 13);
                if new_spsel != 0 {
                    store_extra_sysreg(extra_sysregs, CM_KEY_MSP, u64::from(cur_sp));
                    let psp = load_extra_sysreg(extra_sysregs, CM_KEY_PSP, 0) as u32;
                    let psplim = load_extra_sysreg(extra_sysregs, CM_KEY_PSPLIM, 0) as u32;
                    write_gpr(ctx, 13, psp);
                    write_shadow_splim(rt, ctx, psplim);
                } else {
                    store_extra_sysreg(extra_sysregs, CM_KEY_PSP, u64::from(cur_sp));
                    let msp = load_extra_sysreg(extra_sysregs, CM_KEY_MSP, 0) as u32;
                    let msplim = load_extra_sysreg(extra_sysregs, CM_KEY_MSPLIM, 0) as u32;
                    write_gpr(ctx, 13, msp);
                    write_shadow_splim(rt, ctx, msplim);
                }
            }
            if rt.fp_enabled {
                write_shadow_fpca(rt, ctx, (val & CM_CONTROL_FPCA) != 0);
            }
            let updated = new_npriv | new_spsel;
            store_extra_sysreg(extra_sysregs, CM_KEY_CONTROL, u64::from(updated));
            if ipsr == 0 && new_npriv != (old_ctrl & CM_CONTROL_NPRIV) {
                CortexMSysOpAction::ChipTrap {
                    kind: CM_OP_SYNC_PRIV,
                    word: u32::from(new_npriv == 0),
                }
            } else {
                CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None))
            }
        }
        _ => CortexMSysOpAction::Outcome(UserOpOutcome::Continue(None)),
    }
}

struct RoundedFloat {
    value: Value,
    inexact: bool,
}

fn eval_fp_minmax_num(a: Value, b: Value, width: u8, is_max: bool) -> Value {
    match width {
        4 => {
            let fa = f32::from_bits(a.as_u64() as u32);
            let fb = f32::from_bits(b.as_u64() as u32);
            let bits = match (fa.is_nan(), fb.is_nan()) {
                (true, true) => F32_QNAN_BITS,
                (true, false) => fb.to_bits(),
                (false, true) => fa.to_bits(),
                (false, false) if fa == 0.0 && fb == 0.0 => {
                    if is_max {
                        (fa.to_bits() & fb.to_bits()) & 0x8000_0000
                    } else {
                        (fa.to_bits() | fb.to_bits()) & 0x8000_0000
                    }
                }
                (false, false) => {
                    if (is_max && fa > fb) || (!is_max && fa < fb) {
                        fa.to_bits()
                    } else {
                        fb.to_bits()
                    }
                }
            };
            Value::from_u64(u64::from(bits), 4)
        }
        8 => {
            let fa = f64::from_bits(a.as_u64());
            let fb = f64::from_bits(b.as_u64());
            let bits = match (fa.is_nan(), fb.is_nan()) {
                (true, true) => F64_QNAN_BITS,
                (true, false) => fb.to_bits(),
                (false, true) => fa.to_bits(),
                (false, false) if fa == 0.0 && fb == 0.0 => {
                    if is_max {
                        (fa.to_bits() & fb.to_bits()) & (1u64 << 63)
                    } else {
                        (fa.to_bits() | fb.to_bits()) & (1u64 << 63)
                    }
                }
                (false, false) => {
                    if (is_max && fa > fb) || (!is_max && fa < fb) {
                        fa.to_bits()
                    } else {
                        fb.to_bits()
                    }
                }
            };
            Value::from_u64(bits, 8)
        }
        _ => Value::zero(width),
    }
}

fn round_f64_mode(x: f64, rmode: u64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    match rmode {
        FP_RM_TIEEVEN => x.round_ties_even(),
        FP_RM_POSINF => x.ceil(),
        FP_RM_NEGINF => x.floor(),
        FP_RM_ZERO => x.trunc(),
        FP_RM_TIEAWAY => x.round(),
        FP_RM_ODD => {
            let t = x.trunc();
            if t == x || (t as i64 & 1) != 0 {
                t
            } else if x > 0.0 {
                t + 1.0
            } else {
                t - 1.0
            }
        }
        _ => x.round_ties_even(),
    }
}

fn eval_fp_round_int(src: Value, width: u8, rmode: u64) -> RoundedFloat {
    match width {
        4 => {
            let x = f32::from_bits(src.as_u64() as u32);
            let r = round_f64_mode(f64::from(x), rmode) as f32;
            let inexact = x.is_finite() && r != x;
            let out_bits = if x.is_nan() {
                F32_QNAN_BITS
            } else if r == 0.0 {
                x.to_bits() & 0x8000_0000
            } else {
                r.to_bits()
            };
            RoundedFloat {
                value: Value::from_u64(u64::from(out_bits), 4),
                inexact,
            }
        }
        8 => {
            let x = f64::from_bits(src.as_u64());
            let r = round_f64_mode(x, rmode);
            let inexact = x.is_finite() && r != x;
            let out_bits = if x.is_nan() {
                F64_QNAN_BITS
            } else if r == 0.0 {
                x.to_bits() & (1u64 << 63)
            } else {
                r.to_bits()
            };
            RoundedFloat {
                value: Value::from_u64(out_bits, 8),
                inexact,
            }
        }
        _ => RoundedFloat {
            value: Value::zero(width),
            inexact: false,
        },
    }
}

fn convert_f32_to_i32_bits(f: f32, is_signed: bool, rmode: u64) -> u32 {
    if f.is_nan() {
        return 0;
    }
    let rounded = round_f64_mode(f64::from(f), rmode);
    if is_signed {
        rounded.clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32 as u32
    } else {
        rounded.clamp(0.0, f64::from(u32::MAX)) as u32
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LaneClamp {
    value: i64,
    saturated: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SatOutcome {
    pub(super) value: u32,
    pub(super) saturated: bool,
}

const fn clamp_sat_lane(val: i64, sat_imm: u32, is_unsigned: bool) -> LaneClamp {
    let (lo, hi) = if is_unsigned {
        (0i64, (1i64 << sat_imm) - 1)
    } else {
        let bits = sat_imm + 1;
        (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1)
    };
    if val < lo {
        LaneClamp {
            value: lo,
            saturated: true,
        }
    } else if val > hi {
        LaneClamp {
            value: hi,
            saturated: true,
        }
    } else {
        LaneClamp {
            value: val,
            saturated: false,
        }
    }
}

pub(super) fn eval_usat_ssat(raw: u32, hw1: u16, hw2: u16, is_unsigned: bool) -> SatOutcome {
    let sh = ((hw1 >> 5) & 1) != 0;
    let imm3 = u32::from((hw2 >> 12) & 0x7);
    let imm2 = u32::from((hw2 >> 6) & 0x3);
    let sat_imm = u32::from(hw2 & 0x1f);
    let raw_shift = (imm3 << 2) | imm2;
    if sh && raw_shift == 0 {
        let imm4 = sat_imm & 0xf;
        let lo = clamp_sat_lane(raw as i16 as i64, imm4, is_unsigned);
        let hi = clamp_sat_lane((raw >> 16) as i16 as i64, imm4, is_unsigned);
        let packed = u32::from(lo.value as u16) | (u32::from(hi.value as u16) << 16);
        return SatOutcome {
            value: packed,
            saturated: lo.saturated || hi.saturated,
        };
    }
    let val = raw as i32 as i64;
    let shifted = if sh {
        val >> raw_shift
    } else {
        val << raw_shift
    };
    let clamped = clamp_sat_lane(shifted, sat_imm, is_unsigned);
    SatOutcome {
        value: clamped.value as u32,
        saturated: clamped.saturated,
    }
}

const fn sat_i32(val: i64) -> (i32, bool) {
    if val > i32::MAX as i64 {
        (i32::MAX, true)
    } else if val < i32::MIN as i64 {
        (i32::MIN, true)
    } else {
        (val as i32, false)
    }
}

fn read_u32_le_opt(ctx: &mut UserOpContext<'_>, addr: u64, width: usize) -> u32 {
    let mut buf = [0u8; 4];
    let space = ctx.isa.default_space;
    if ctx
        .mmu
        .read_bytes(Address::new(space, addr), &mut buf[..width.min(4)])
        .is_ok()
    {
        u32::from_le_bytes(buf)
    } else {
        0
    }
}

fn read_reg_opt(ctx: &UserOpContext<'_>, name: &str) -> u64 {
    match ctx.cpu.get_reg(ctx.isa, name) {
        Ok(v) => v as u64,
        Err(_missing) => 0,
    }
}

fn write_reg_opt(ctx: &mut UserOpContext<'_>, name: &str, val: u64) {
    if ctx.isa.registers.by_name(name).is_some() {
        let _w = ctx.cpu.set_reg(ctx.isa, name, u128::from(val));
    }
}

fn update_cpsr_bits(ctx: &mut UserOpContext<'_>, mask: u64, value: u64) {
    let cur = read_reg_opt(ctx, "cpsr");
    let next = (cur & !mask) | (value & mask);
    write_reg_opt(ctx, "cpsr", next);
}

fn read_gpr(ctx: &UserOpContext<'_>, idx: usize) -> u32 {
    GPR_NAMES
        .get(idx)
        .map_or(0, |name| read_reg_opt(ctx, name) as u32)
}

fn write_gpr(ctx: &mut UserOpContext<'_>, idx: usize, val: u32) {
    if let Some(name) = GPR_NAMES.get(idx) {
        write_reg_opt(ctx, name, u64::from(val));
    }
}

fn read_s_reg(ctx: &UserOpContext<'_>, idx: usize) -> u32 {
    S_REG_NAMES
        .get(idx)
        .map_or(0, |name| read_reg_opt(ctx, name) as u32)
}

fn write_s_reg(ctx: &mut UserOpContext<'_>, idx: usize, val: u32) {
    if let Some(name) = S_REG_NAMES.get(idx) {
        write_reg_opt(ctx, name, u64::from(val));
    }
}
