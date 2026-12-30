// SPDX-License-Identifier: MIT OR Apache-2.0
//! Architectural RISC-V RV64FD (`F` + `D` + `Zfa`) `CALLOTHER` user-op evaluator
//! and `fcsr`/`frm`/`fflags` CSR synchronization helpers.

#![forbid(unsafe_code)]

use core::cmp::Ordering;

use gndli_sleigh::{ExecutionFidelity, PcodeOp};
use rustc_apfloat::ieee::{Double, DoubleS, IeeeFloat, Semantics, Single, SingleS};
use rustc_apfloat::{Float, FloatConvert, Round, Status};

use crate::error::EmuExit;
use crate::float_ops::eval_float_op;
use crate::fp_fast::{
    FastBinOp, is_normal_or_zero_f32, is_normal_or_zero_f64, merge_status, to_ap_round,
    try_fast_bin_f32, try_fast_bin_f64, try_fast_cvt_f32_to_f64, try_fast_cvt_f64_to_f32,
    try_fast_f64_to_int, try_fast_fma_f32, try_fast_fma_f64, try_fast_ieee_minmax_f32,
    try_fast_ieee_minmax_f64, try_fast_int_to_f32, try_fast_int_to_f64, try_fast_rint_f32,
    try_fast_rint_f64, try_fast_sqrt_f32, try_fast_sqrt_f64,
};
use crate::overlay_handlers::{UserOpContext, UserOpOutcome};
use crate::state::{FpConfig, FpFlags, RoundingMode};
use crate::value::Value;

const OPC_MADD: u32 = 0x43;
const OPC_MSUB: u32 = 0x47;
const OPC_NMSUB: u32 = 0x4b;
const OPC_NMADD: u32 = 0x4f;
const OPC_OP_FP: u32 = 0x53;
const OPC_SYSTEM: u32 = 0x73;

const OPC_MASK: u32 = 0x7f;
const REG_MASK: u32 = 0x1f;
const F3_MASK: u32 = 0x07;
const FMT_MASK: u32 = 0x03;
const CSR_MASK: u32 = 0xfff;
const CSR_OP_MASK: u32 = 0x03;
const CSR_RW: u32 = 1;
const CSR_RS: u32 = 2;
const CSR_RC: u32 = 3;

const F3_SH: u32 = 12;
const RS1_SH: u32 = 15;
const RS2_SH: u32 = 20;
const F7_SH: u32 = 25;

const FMT_S: u32 = 0;
const FMT_D: u32 = 1;
const RM_DYN: u32 = 7;

const F3_FMIN: u32 = 0;
const F3_FMAX: u32 = 1;
const F3_FMINM: u32 = 2;
const F3_FMAXM: u32 = 3;
const F3_FLE: u32 = 0;
const F3_FLT: u32 = 1;
const F3_FEQ: u32 = 2;
const F3_FLEQ: u32 = 4;
const F3_FLTQ: u32 = 5;

const F7_FADD_S: u32 = 0x00;
const F7_FADD_D: u32 = 0x01;
const F7_FSUB_S: u32 = 0x04;
const F7_FSUB_D: u32 = 0x05;
const F7_FMUL_S: u32 = 0x08;
const F7_FMUL_D: u32 = 0x09;
const F7_FDIV_S: u32 = 0x0c;
const F7_FDIV_D: u32 = 0x0d;
const F7_FMM_S: u32 = 0x14;
const F7_FMM_D: u32 = 0x15;
const F7_FCVT_S_D: u32 = 0x20;
const F7_FCVT_D_S: u32 = 0x21;
const F7_FRND_S: u32 = 0x20;
const F7_FRND_D: u32 = 0x21;
const F7_FSQRT_S: u32 = 0x2c;
const F7_FSQRT_D: u32 = 0x2d;
const F7_FCMP_S: u32 = 0x50;
const F7_FCMP_D: u32 = 0x51;
const F7_FCVT_INT_S: u32 = 0x60;
const F7_FCVT_INT_D: u32 = 0x61;
const F7_FCVT_S_INT: u32 = 0x68;
const F7_FCVT_D_INT: u32 = 0x69;

const RS2_W: u32 = 0;
const RS2_WU: u32 = 1;
const RS2_L: u32 = 2;
const RS2_LU: u32 = 3;
const RS2_FROUND: u32 = 4;
const RS2_FROUNDNX: u32 = 5;
const RS2_FCVTMOD: u32 = 8;

const NANBOX_HI: u64 = 0xffff_ffff_0000_0000;
const LOW32_MASK: u64 = 0x0000_0000_ffff_ffff;
const CANON_QNAN_S: u64 = 0x7fc0_0000;
const CANON_QNAN_D: u64 = 0x7ff8_0000_0000_0000;
const F64_EXP_BIAS: i32 = 1023;
const F64_FRAC_BITS: i32 = 52;
const F64_EXP_MASK: u64 = 0x7ff;
const F64_FRAC_MASK: u64 = 0x000f_ffff_ffff_ffff;
const F64_IMPLICIT_ONE: u64 = 1u64 << 52;

const CSR_FFLAGS: u64 = 0x001;
const CSR_FRM: u64 = 0x002;
const CSR_FCSR: u64 = 0x003;

const RV_FLAG_NX: u64 = 1 << 0;
const RV_FLAG_UF: u64 = 1 << 1;
const RV_FLAG_OF: u64 = 1 << 2;
const RV_FLAG_DZ: u64 = 1 << 3;
const RV_FLAG_NV: u64 = 1 << 4;

/// Read RISC-V FP CSR `0x001` (`fflags`), `0x002` (`frm`), or `0x003` (`fcsr`) from `fp`.
pub(crate) const fn read_fp_csr(csr: u64, fp: &FpConfig) -> u64 {
    let fflags = encode_rv_fflags(fp.flags);
    let frm = encode_rv_frm(fp.rounding_mode);
    match csr {
        CSR_FFLAGS => fflags,
        CSR_FRM => frm,
        CSR_FCSR => (frm << 5) | fflags,
        _ => 0,
    }
}

/// Write RISC-V FP CSR `0x001` (`fflags`), `0x002` (`frm`), or `0x003` (`fcsr`) into `fp`.
pub(crate) fn write_fp_csr(csr: u64, val: u64, fp: &mut FpConfig) {
    match csr {
        CSR_FFLAGS => fp.flags = decode_rv_fflags(val, fp.flags),
        CSR_FRM => {
            if let Some(rm) = decode_rv_frm(val & 0x7) {
                fp.rounding_mode = rm;
            }
        }
        CSR_FCSR => {
            fp.flags = decode_rv_fflags(val & 0x1f, fp.flags);
            if let Some(rm) = decode_rv_frm((val >> 5) & 0x7) {
                fp.rounding_mode = rm;
            }
        }
        _ => {}
    }
}

const fn encode_rv_fflags(flags: FpFlags) -> u64 {
    let mut out = 0u64;
    if flags.contains(FpFlags::INEXACT) {
        out |= RV_FLAG_NX;
    }
    if flags.contains(FpFlags::UNDERFLOW) {
        out |= RV_FLAG_UF;
    }
    if flags.contains(FpFlags::OVERFLOW) {
        out |= RV_FLAG_OF;
    }
    if flags.contains(FpFlags::DIV_BY_ZERO) {
        out |= RV_FLAG_DZ;
    }
    if flags.contains(FpFlags::INVALID_OP) {
        out |= RV_FLAG_NV;
    }
    out
}

const fn decode_rv_fflags(val: u64, prev: FpFlags) -> FpFlags {
    let mut out = if prev.contains(FpFlags::DENORMAL) {
        FpFlags::DENORMAL
    } else {
        FpFlags::empty()
    };
    if (val & RV_FLAG_NX) != 0 {
        out = out.union(FpFlags::INEXACT);
    }
    if (val & RV_FLAG_UF) != 0 {
        out = out.union(FpFlags::UNDERFLOW);
    }
    if (val & RV_FLAG_OF) != 0 {
        out = out.union(FpFlags::OVERFLOW);
    }
    if (val & RV_FLAG_DZ) != 0 {
        out = out.union(FpFlags::DIV_BY_ZERO);
    }
    if (val & RV_FLAG_NV) != 0 {
        out = out.union(FpFlags::INVALID_OP);
    }
    out
}

const fn encode_rv_frm(mode: RoundingMode) -> u64 {
    match mode {
        RoundingMode::NearestTiesToEven => 0,
        RoundingMode::TowardZero => 1,
        RoundingMode::TowardNegative => 2,
        RoundingMode::TowardPositive => 3,
        RoundingMode::NearestTiesToAway => 4,
    }
}

const fn decode_rv_frm(raw: u64) -> Option<RoundingMode> {
    match raw {
        0 => Some(RoundingMode::NearestTiesToEven),
        1 => Some(RoundingMode::TowardZero),
        2 => Some(RoundingMode::TowardNegative),
        3 => Some(RoundingMode::TowardPositive),
        4 => Some(RoundingMode::NearestTiesToAway),
        _ => None,
    }
}

fn resolve_rm(f3: u32, fp: &FpConfig) -> Option<RoundingMode> {
    if f3 == RM_DYN {
        Some(fp.rounding_mode)
    } else {
        decode_rv_frm(u64::from(f3))
    }
}

#[inline]
fn unbox_f32_bits(raw: u64) -> u64 {
    if (raw & NANBOX_HI) == NANBOX_HI {
        raw & LOW32_MASK
    } else {
        CANON_QNAN_S
    }
}

#[inline]
fn box_f32(val: Single) -> u64 {
    let bits = if val.is_nan() {
        CANON_QNAN_S
    } else {
        val.to_bits() as u64
    };
    NANBOX_HI | (bits & LOW32_MASK)
}

#[inline]
fn canon_f64(val: Double) -> u64 {
    if val.is_nan() {
        CANON_QNAN_D
    } else {
        val.to_bits() as u64
    }
}

/// Dispatch one `riscv_fp_exec(word, src1, [src2], [src3])` `CALLOTHER` user-op.
pub(crate) fn try_handle_riscv_fp_userop(
    args: &[Value],
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> Result<Option<UserOpOutcome>, EmuExit> {
    if args.len() < 2 {
        return Ok(None);
    }
    let word = args[0].as_u64() as u32;
    let a1 = args[1].as_u64();
    let a2 = args.get(2).map_or(0, Value::as_u64);
    let a3 = args.get(3).map_or(0, Value::as_u64);
    let fp = &mut ctx.cpu.fp;

    let opc = word & OPC_MASK;
    let f3 = (word >> F3_SH) & F3_MASK;
    let rs2 = (word >> RS2_SH) & REG_MASK;
    let fmt = (word >> F7_SH) & FMT_MASK;
    let f7 = word >> F7_SH;

    let result = match opc {
        OPC_MADD | OPC_MSUB | OPC_NMSUB | OPC_NMADD => {
            let Some(rm_mode) = resolve_rm(f3, fp) else {
                return Ok(None);
            };
            let neg_prod = matches!(opc, OPC_NMSUB | OPC_NMADD);
            let sub_c = matches!(opc, OPC_MSUB | OPC_NMADD);
            match fmt {
                FMT_S => eval_fma_f32(a1, a2, a3, neg_prod, sub_c, rm_mode, fp),
                FMT_D => eval_fma_f64(a1, a2, a3, neg_prod, sub_c, rm_mode, fp),
                _ => return Ok(None),
            }
        }
        OPC_OP_FP => match (f7, rs2, f3) {
            (F7_FMM_S, _, F3_FMIN | F3_FMAX | F3_FMINM | F3_FMAXM) => {
                let is_max = matches!(f3, F3_FMAX | F3_FMAXM);
                let prop_nan = matches!(f3, F3_FMINM | F3_FMAXM);
                let (u1, u2) = (unbox_f32_bits(a1), unbox_f32_bits(a2));
                let r = try_fast_ieee_minmax_f32(u1 as u32, u2 as u32, is_max).map_or_else(
                    || eval_fminmax::<SingleS>(u1, u2, is_max, prop_nan, fp),
                    u64::from,
                );
                r | NANBOX_HI
            }
            (F7_FMM_D, _, F3_FMIN | F3_FMAX | F3_FMINM | F3_FMAXM) => {
                let is_max = matches!(f3, F3_FMAX | F3_FMAXM);
                let prop_nan = matches!(f3, F3_FMINM | F3_FMAXM);
                try_fast_ieee_minmax_f64(a1, a2, is_max)
                    .unwrap_or_else(|| eval_fminmax::<DoubleS>(a1, a2, is_max, prop_nan, fp))
            }
            (F7_FCMP_S, _, F3_FLE | F3_FLT | F3_FEQ) => {
                eval_fcmp_s(unbox_f32_bits(a1), unbox_f32_bits(a2), f3, fp)
            }
            (F7_FCMP_S, _, F3_FLEQ | F3_FLTQ) => {
                let (u1, u2) = (unbox_f32_bits(a1), unbox_f32_bits(a2));
                if is_normal_or_zero_f32(u1 as u32) && is_normal_or_zero_f32(u2 as u32) {
                    let (fa, fb) = (f32::from_bits(u1 as u32), f32::from_bits(u2 as u32));
                    u64::from(if f3 == F3_FLTQ { fa < fb } else { fa <= fb })
                } else {
                    eval_fcmpq::<SingleS>(u1, u2, f3 == F3_FLTQ, fp)
                }
            }
            (F7_FCMP_D, _, F3_FLEQ | F3_FLTQ) => {
                if is_normal_or_zero_f64(a1) && is_normal_or_zero_f64(a2) {
                    let (fa, fb) = (f64::from_bits(a1), f64::from_bits(a2));
                    u64::from(if f3 == F3_FLTQ { fa < fb } else { fa <= fb })
                } else {
                    eval_fcmpq::<DoubleS>(a1, a2, f3 == F3_FLTQ, fp)
                }
            }
            (F7_FRND_S, RS2_FROUND | RS2_FROUNDNX, _) => {
                let Some(rm_mode) = resolve_rm(f3, fp) else {
                    return Ok(None);
                };
                let u1 = unbox_f32_bits(a1);
                let sig_nx = rs2 == RS2_FROUNDNX;
                if let Some(r) = try_fast_rint_f32(u1 as u32, rm_mode, sig_nx, &mut fp.flags) {
                    NANBOX_HI | u64::from(r)
                } else {
                    box_f32(eval_fround::<SingleS>(u1, to_ap_round(rm_mode), sig_nx, fp))
                }
            }
            (F7_FRND_D, RS2_FROUND | RS2_FROUNDNX, _) => {
                let Some(rm_mode) = resolve_rm(f3, fp) else {
                    return Ok(None);
                };
                let sig_nx = rs2 == RS2_FROUNDNX;
                try_fast_rint_f64(a1, rm_mode, sig_nx, &mut fp.flags).unwrap_or_else(|| {
                    canon_f64(eval_fround::<DoubleS>(a1, to_ap_round(rm_mode), sig_nx, fp))
                })
            }
            (F7_FCVT_INT_S, RS2_W..=RS2_LU, _) => {
                let Some(rm_mode) = resolve_rm(f3, fp) else {
                    return Ok(None);
                };
                let u1 = unbox_f32_bits(a1);
                if is_normal_or_zero_f32(u1 as u32)
                    && let Some(v) = try_fast_rv_fcvt_to_int(
                        f64::from(f32::from_bits(u1 as u32)),
                        rs2,
                        rm_mode,
                        &mut fp.flags,
                    )
                {
                    v
                } else {
                    eval_fcvt_to_int::<SingleS>(u1, rs2, to_ap_round(rm_mode), fp)
                }
            }
            (F7_FCVT_INT_D, RS2_W..=RS2_LU, _) => {
                let Some(rm_mode) = resolve_rm(f3, fp) else {
                    return Ok(None);
                };
                if is_normal_or_zero_f64(a1)
                    && let Some(v) =
                        try_fast_rv_fcvt_to_int(f64::from_bits(a1), rs2, rm_mode, &mut fp.flags)
                {
                    v
                } else {
                    eval_fcvt_to_int::<DoubleS>(a1, rs2, to_ap_round(rm_mode), fp)
                }
            }
            (F7_FCVT_INT_D, RS2_FCVTMOD, 1) => eval_fcvtmod_w_d(a1, fp),
            (F7_FCVT_S_D, 1, _) => {
                let Some(rm_mode) = resolve_rm(f3, fp) else {
                    return Ok(None);
                };
                if let Some(r) = try_fast_cvt_f64_to_f32(a1, rm_mode, &mut fp.flags) {
                    NANBOX_HI | u64::from(r)
                } else {
                    let src = Double::from_bits(u128::from(a1));
                    let mut loses = false;
                    let sa: rustc_apfloat::StatusAnd<Single> =
                        src.convert_r(to_ap_round(rm_mode), &mut loses);
                    merge_status(&mut fp.flags, sa.status);
                    box_f32(sa.value)
                }
            }
            (F7_FCVT_D_S, 0, _) => {
                let Some(rm_mode) = resolve_rm(f3, fp) else {
                    return Ok(None);
                };
                let u1 = unbox_f32_bits(a1);
                try_fast_cvt_f32_to_f64(u1 as u32).unwrap_or_else(|| {
                    let src = Single::from_bits(u128::from(u1));
                    let mut loses = false;
                    let sa: rustc_apfloat::StatusAnd<Double> =
                        src.convert_r(to_ap_round(rm_mode), &mut loses);
                    merge_status(&mut fp.flags, sa.status);
                    canon_f64(sa.value)
                })
            }
            (F7_FCVT_S_INT, RS2_W..=RS2_LU, _) => {
                let Some(rm_mode) = resolve_rm(f3, fp) else {
                    return Ok(None);
                };
                eval_int_to_f32(a1, rs2, rm_mode, fp)
            }
            (F7_FCVT_D_INT, RS2_L | RS2_LU, _) => {
                let Some(rm_mode) = resolve_rm(f3, fp) else {
                    return Ok(None);
                };
                eval_int_to_f64(a1, rs2, rm_mode, fp)
            }
            (F7_FADD_S | F7_FSUB_S | F7_FMUL_S | F7_FDIV_S, _, _) => {
                let Some(rm_mode) = resolve_rm(f3, fp) else {
                    return Ok(None);
                };
                eval_bin_f32(f7, a1, a2, rm_mode, fp)
            }
            (F7_FADD_D | F7_FSUB_D | F7_FMUL_D | F7_FDIV_D, _, _) => {
                let Some(rm_mode) = resolve_rm(f3, fp) else {
                    return Ok(None);
                };
                eval_bin_f64(f7, a1, a2, rm_mode, fp)
            }
            (F7_FSQRT_S, 0, _) => {
                let Some(rm_mode) = resolve_rm(f3, fp) else {
                    return Ok(None);
                };
                eval_sqrt_s(a1, rm_mode, fp, ctx.addr)?
            }
            (F7_FSQRT_D, 0, _) => {
                let Some(rm_mode) = resolve_rm(f3, fp) else {
                    return Ok(None);
                };
                eval_sqrt_d(a1, rm_mode, fp, ctx.addr)?
            }
            _ => return Ok(None),
        },
        OPC_SYSTEM => {
            let csr = u64::from((word >> RS2_SH) & CSR_MASK);
            if !matches!(csr, CSR_FFLAGS | CSR_FRM | CSR_FCSR) {
                return Ok(None);
            }
            let op = f3 & CSR_OP_MASK;
            if !matches!(op, CSR_RW | CSR_RS | CSR_RC) {
                return Ok(None);
            }
            let rs1_field = (word >> RS1_SH) & REG_MASK;
            let old = read_fp_csr(csr, fp);
            if op == CSR_RW || rs1_field != 0 {
                let nv = match op {
                    CSR_RW => a1,
                    CSR_RS => old | a1,
                    _ => old & !a1,
                };
                write_fp_csr(csr, nv, fp);
            }
            old
        }
        _ => return Ok(None),
    };

    ctx.fidelity
        .record("riscv_fp_exec", ExecutionFidelity::Architectural);
    Ok(Some(UserOpOutcome::Continue(
        (out_len != 0).then(|| Value::from_u64(result, out_len)),
    )))
}

fn eval_fma_f32(
    a1: u64,
    a2: u64,
    a3: u64,
    neg_prod: bool,
    sub_c: bool,
    rm_mode: RoundingMode,
    fp: &mut FpConfig,
) -> u64 {
    let u1 = (unbox_f32_bits(a1) as u32) ^ (u32::from(neg_prod) << 31);
    let u2 = unbox_f32_bits(a2) as u32;
    let u3 = (unbox_f32_bits(a3) as u32) ^ (u32::from(sub_c) << 31);
    if let Some(r) = try_fast_fma_f32(u1, u2, u3, rm_mode, &mut fp.flags) {
        return NANBOX_HI | u64::from(r);
    }
    let va = Single::from_bits(u128::from(u1));
    let vb = Single::from_bits(u128::from(u2));
    let vc = Single::from_bits(u128::from(u3));
    let sa = va.mul_add_r(vb, vc, to_ap_round(rm_mode));
    merge_status(&mut fp.flags, sa.status);
    box_f32(sa.value)
}

fn eval_fma_f64(
    a1: u64,
    a2: u64,
    a3: u64,
    neg_prod: bool,
    sub_c: bool,
    rm_mode: RoundingMode,
    fp: &mut FpConfig,
) -> u64 {
    let u1 = a1 ^ (u64::from(neg_prod) << 63);
    let u3 = a3 ^ (u64::from(sub_c) << 63);
    if let Some(r) = try_fast_fma_f64(u1, a2, u3, rm_mode, &mut fp.flags) {
        return r;
    }
    let va = Double::from_bits(u128::from(u1));
    let vb = Double::from_bits(u128::from(a2));
    let vc = Double::from_bits(u128::from(u3));
    let sa = va.mul_add_r(vb, vc, to_ap_round(rm_mode));
    merge_status(&mut fp.flags, sa.status);
    canon_f64(sa.value)
}

fn eval_bin_f32(f7: u32, a1: u64, a2: u64, rm_mode: RoundingMode, fp: &mut FpConfig) -> u64 {
    let u1 = unbox_f32_bits(a1) as u32;
    let u2 = unbox_f32_bits(a2) as u32;
    let bop = match f7 {
        F7_FADD_S => FastBinOp::Add,
        F7_FSUB_S => FastBinOp::Sub,
        F7_FMUL_S => FastBinOp::Mul,
        _ => FastBinOp::Div,
    };
    if let Some(r) = try_fast_bin_f32(bop, u1, u2, rm_mode, &mut fp.flags) {
        return NANBOX_HI | u64::from(r);
    }
    let va = Single::from_bits(u128::from(u1));
    let vb = Single::from_bits(u128::from(u2));
    let rm = to_ap_round(rm_mode);
    let sa = match f7 {
        F7_FADD_S => va.add_r(vb, rm),
        F7_FSUB_S => va.sub_r(vb, rm),
        F7_FMUL_S => va.mul_r(vb, rm),
        _ => va.div_r(vb, rm),
    };
    merge_status(&mut fp.flags, sa.status);
    box_f32(sa.value)
}

fn eval_bin_f64(f7: u32, a1: u64, a2: u64, rm_mode: RoundingMode, fp: &mut FpConfig) -> u64 {
    let bop = match f7 {
        F7_FADD_D => FastBinOp::Add,
        F7_FSUB_D => FastBinOp::Sub,
        F7_FMUL_D => FastBinOp::Mul,
        _ => FastBinOp::Div,
    };
    if let Some(r) = try_fast_bin_f64(bop, a1, a2, rm_mode, &mut fp.flags) {
        return r;
    }
    let va = Double::from_bits(u128::from(a1));
    let vb = Double::from_bits(u128::from(a2));
    let rm = to_ap_round(rm_mode);
    let sa = match f7 {
        F7_FADD_D => va.add_r(vb, rm),
        F7_FSUB_D => va.sub_r(vb, rm),
        F7_FMUL_D => va.mul_r(vb, rm),
        _ => va.div_r(vb, rm),
    };
    merge_status(&mut fp.flags, sa.status);
    canon_f64(sa.value)
}

fn eval_sqrt_s(
    a1: u64,
    rm_mode: RoundingMode,
    fp: &mut FpConfig,
    addr: gndli_core::Address,
) -> Result<u64, EmuExit> {
    let u1 = unbox_f32_bits(a1);
    if let Some(r) = try_fast_sqrt_f32(u1 as u32, rm_mode, &mut fp.flags) {
        return Ok(NANBOX_HI | u64::from(r));
    }
    let mut local_fp = FpConfig {
        rounding_mode: rm_mode,
        ftz: false,
        daz: false,
        default_nan: true,
        strict_softfloat: true,
        flags: FpFlags::empty(),
    };
    let inp = Value::from_u64(u1, 4);
    let res = eval_float_op(PcodeOp::FloatSqrt, &[inp], 4, &mut local_fp)
        .map_err(|e| EmuExit::HostTrap(format!("{addr}: {e}")))?;
    fp.flags |= local_fp.flags;
    Ok(NANBOX_HI | (res.value.as_u64() & LOW32_MASK))
}

fn eval_sqrt_d(
    a1: u64,
    rm_mode: RoundingMode,
    fp: &mut FpConfig,
    addr: gndli_core::Address,
) -> Result<u64, EmuExit> {
    if let Some(r) = try_fast_sqrt_f64(a1, rm_mode, &mut fp.flags) {
        return Ok(r);
    }
    let mut local_fp = FpConfig {
        rounding_mode: rm_mode,
        ftz: false,
        daz: false,
        default_nan: true,
        strict_softfloat: true,
        flags: FpFlags::empty(),
    };
    let inp = Value::from_u64(a1, 8);
    let res = eval_float_op(PcodeOp::FloatSqrt, &[inp], 8, &mut local_fp)
        .map_err(|e| EmuExit::HostTrap(format!("{addr}: {e}")))?;
    fp.flags |= local_fp.flags;
    Ok(res.value.as_u64())
}

fn eval_fminmax<S: Semantics>(
    a_bits: u64,
    b_bits: u64,
    is_max: bool,
    propagate_nan: bool,
    fp: &mut FpConfig,
) -> u64 {
    let a = IeeeFloat::<S>::from_bits(u128::from(a_bits));
    let b = IeeeFloat::<S>::from_bits(u128::from(b_bits));
    if a.is_signaling() || b.is_signaling() {
        fp.flags |= FpFlags::INVALID_OP;
    }
    if (propagate_nan && (a.is_nan() || b.is_nan())) || (a.is_nan() && b.is_nan()) {
        return IeeeFloat::<S>::qnan(None).to_bits() as u64;
    }
    if a.is_nan() {
        return b_bits;
    }
    if b.is_nan() {
        return a_bits;
    }
    if a.is_zero() && b.is_zero() {
        return if is_max {
            if !a.is_negative() { a_bits } else { b_bits }
        } else if a.is_negative() {
            a_bits
        } else {
            b_bits
        };
    }
    let pick_a = match a.partial_cmp(&b) {
        Some(Ordering::Less) => !is_max,
        Some(Ordering::Greater) => is_max,
        _ => true,
    };
    if pick_a { a_bits } else { b_bits }
}

fn eval_fround<S: Semantics>(
    bits: u64,
    rm: Round,
    signal_nx: bool,
    fp: &mut FpConfig,
) -> IeeeFloat<S> {
    let val = IeeeFloat::<S>::from_bits(u128::from(bits));
    let sa = val.round_to_integral(rm);
    if sa.status.contains(Status::INVALID_OP) {
        fp.flags |= FpFlags::INVALID_OP;
    }
    if signal_nx && sa.status.contains(Status::INEXACT) {
        fp.flags |= FpFlags::INEXACT;
    }
    sa.value
}

fn eval_fcmpq<S: Semantics>(a_bits: u64, b_bits: u64, is_lt: bool, fp: &mut FpConfig) -> u64 {
    let a = IeeeFloat::<S>::from_bits(u128::from(a_bits));
    let b = IeeeFloat::<S>::from_bits(u128::from(b_bits));
    if a.is_signaling() || b.is_signaling() {
        fp.flags |= FpFlags::INVALID_OP;
    }
    let hit = if is_lt {
        a.partial_cmp(&b) == Some(Ordering::Less)
    } else {
        matches!(a.partial_cmp(&b), Some(Ordering::Less | Ordering::Equal))
    };
    u64::from(hit)
}

fn eval_fcmp_s(a_bits: u64, b_bits: u64, f3: u32, fp: &mut FpConfig) -> u64 {
    if is_normal_or_zero_f32(a_bits as u32) && is_normal_or_zero_f32(b_bits as u32) {
        let (fa, fb) = (f32::from_bits(a_bits as u32), f32::from_bits(b_bits as u32));
        let hit = match f3 {
            F3_FEQ => fa == fb,
            F3_FLT => fa < fb,
            _ => fa <= fb,
        };
        return u64::from(hit);
    }
    let a = Single::from_bits(u128::from(a_bits));
    let b = Single::from_bits(u128::from(b_bits));
    let hit = match f3 {
        F3_FEQ => {
            if a.is_signaling() || b.is_signaling() {
                fp.flags |= FpFlags::INVALID_OP;
            }
            a.partial_cmp(&b) == Some(Ordering::Equal)
        }
        F3_FLT => {
            if a.is_nan() || b.is_nan() {
                fp.flags |= FpFlags::INVALID_OP;
            }
            a.partial_cmp(&b) == Some(Ordering::Less)
        }
        _ => {
            if a.is_nan() || b.is_nan() {
                fp.flags |= FpFlags::INVALID_OP;
            }
            matches!(a.partial_cmp(&b), Some(Ordering::Less | Ordering::Equal))
        }
    };
    u64::from(hit)
}

fn eval_fcvt_to_int<S: Semantics>(bits: u64, rs2: u32, rm: Round, fp: &mut FpConfig) -> u64 {
    let f = IeeeFloat::<S>::from_bits(u128::from(bits));
    let is_unsigned = matches!(rs2, RS2_WU | RS2_LU);
    let is_word = matches!(rs2, RS2_W | RS2_WU);

    if f.is_nan() {
        fp.flags |= FpFlags::INVALID_OP;
        return match rs2 {
            RS2_W => i64::from(i32::MAX) as u64,
            RS2_WU | RS2_LU => u64::MAX,
            _ => i64::MAX as u64,
        };
    }
    if f.is_infinite() {
        fp.flags |= FpFlags::INVALID_OP;
        return if f.is_negative() {
            match rs2 {
                RS2_W => i64::from(i32::MIN) as u64,
                RS2_L => i64::MIN as u64,
                _ => 0,
            }
        } else {
            match rs2 {
                RS2_W => i64::from(i32::MAX) as u64,
                RS2_WU | RS2_LU => u64::MAX,
                _ => i64::MAX as u64,
            }
        };
    }

    let width = if is_word { 32 } else { 64 };
    let mut is_exact = false;
    if is_unsigned {
        let sa = f.to_u128_r(width, rm, &mut is_exact);
        merge_status(&mut fp.flags, sa.status);
        if is_word {
            i64::from((sa.value as u32) as i32) as u64
        } else {
            sa.value as u64
        }
    } else {
        let sa = f.to_i128_r(width, rm, &mut is_exact);
        merge_status(&mut fp.flags, sa.status);
        if is_word {
            i64::from(sa.value as i32) as u64
        } else {
            sa.value as i64 as u64
        }
    }
}

fn try_fast_rv_fcvt_to_int(
    x: f64,
    rs2: u32,
    rm_mode: RoundingMode,
    flags: &mut FpFlags,
) -> Option<u64> {
    let is_unsigned = matches!(rs2, RS2_WU | RS2_LU);
    let is_word = matches!(rs2, RS2_W | RS2_WU);
    let v = try_fast_f64_to_int(
        x,
        rm_mode,
        is_unsigned,
        if is_word { 32 } else { 64 },
        flags,
    )?;
    Some(if is_word {
        i64::from(v as i32) as u64
    } else {
        v
    })
}

fn eval_int_to_f32(raw: u64, rs2: u32, rm_mode: RoundingMode, fp: &mut FpConfig) -> u64 {
    let is_unsigned = matches!(rs2, RS2_WU | RS2_LU);
    let width = if matches!(rs2, RS2_W | RS2_WU) {
        32
    } else {
        64
    };
    if let Some(r) = try_fast_int_to_f32(raw, is_unsigned, width, rm_mode, &mut fp.flags) {
        return NANBOX_HI | u64::from(r);
    }
    let rm = to_ap_round(rm_mode);
    let sa = match rs2 {
        RS2_W => Single::from_i128_r(i128::from(raw as i32), rm),
        RS2_WU => Single::from_u128_r(u128::from(raw as u32), rm),
        RS2_L => Single::from_i128_r(i128::from(raw as i64), rm),
        _ => Single::from_u128_r(u128::from(raw), rm),
    };
    merge_status(&mut fp.flags, sa.status);
    box_f32(sa.value)
}

fn eval_int_to_f64(raw: u64, rs2: u32, rm_mode: RoundingMode, fp: &mut FpConfig) -> u64 {
    let is_unsigned = rs2 != RS2_L;
    if let Some(r) = try_fast_int_to_f64(raw, is_unsigned, 64, rm_mode, &mut fp.flags) {
        return r;
    }
    let rm = to_ap_round(rm_mode);
    let sa = match rs2 {
        RS2_L => Double::from_i128_r(i128::from(raw as i64), rm),
        _ => Double::from_u128_r(u128::from(raw), rm),
    };
    merge_status(&mut fp.flags, sa.status);
    canon_f64(sa.value)
}

/// Evaluates RISC-V `Zfa` `fcvtmod.w.d` (IEEE-754 double to modular 32-bit signed integer,
/// sign-extended to 64 bits; `NaN`/`±inf` return `0` with `NV`).
fn eval_fcvtmod_w_d(bits: u64, fp: &mut FpConfig) -> u64 {
    let sign = (bits >> 63) != 0;
    let raw_exp = ((bits >> 52) & F64_EXP_MASK) as i32;
    let frac = bits & F64_FRAC_MASK;
    if raw_exp == F64_EXP_MASK as i32 {
        fp.flags |= FpFlags::INVALID_OP;
        return 0;
    }
    if raw_exp == 0 && frac == 0 {
        return 0;
    }
    if raw_exp == 0 {
        fp.flags |= FpFlags::INEXACT;
        return 0;
    }
    let exp = raw_exp - F64_EXP_BIAS;
    let sig = F64_IMPLICIT_ONE | frac;
    let shift = exp - F64_FRAC_BITS;
    let (mag, overflow, inexact) = if shift >= 32 {
        (0u32, true, false)
    } else if shift >= 0 {
        let wide = u128::from(sig) << (shift as u32);
        let lim = if sign {
            u128::from(i32::MIN.unsigned_abs())
        } else {
            u128::from(i32::MAX as u32)
        };
        (wide as u32, wide > lim, false)
    } else {
        let rsh = (-shift) as u32;
        if rsh >= 64 {
            (0u32, false, true)
        } else {
            let q = sig >> rsh;
            let rem = sig & ((1u64 << rsh) - 1);
            let lim = if sign {
                u64::from(i32::MIN.unsigned_abs())
            } else {
                u64::from(i32::MAX as u32)
            };
            (q as u32, q > lim, rem != 0)
        }
    };
    if overflow {
        fp.flags |= FpFlags::INVALID_OP;
    } else if inexact {
        fp.flags |= FpFlags::INEXACT;
    }
    let signed_w = if sign {
        mag.wrapping_neg() as i32
    } else {
        mag as i32
    };
    i64::from(signed_w) as u64
}
