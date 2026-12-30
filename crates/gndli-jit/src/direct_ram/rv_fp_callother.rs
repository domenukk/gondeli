// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pre-JIT lowering of RISC-V64 `riscv_fp_exec` (`F`/`D`/`Zfa`) `CallOther` instructions into
//! Tier-2 [`OptOp::FloatExt`] sequences with exact NaN-unboxing/boxing.

use gndli_core::Varnode;
use gndli_sleigh::{IsaInfo, PcodeInst, PcodeOp};

use crate::pcode_opt::{
    FloatExtKind, FpArchFlavor, FpMinMaxStyle, FpPrecision, FpRoundMode, LowerPolicy, OptDest,
    OptOp, UniqueComponent, map_dest, map_operand,
};

use super::is_const_space;
use super::simd_callother::alloc_u64;

const fn rv_is_rne_or_dyn(f3: u32) -> bool {
    f3 == 0 || f3 == 7
}

const fn rv_round_mode(f3: u32) -> Option<FpRoundMode> {
    match f3 {
        0 | 7 => Some(FpRoundMode::NearestEven),
        1 => Some(FpRoundMode::Trunc),
        2 => Some(FpRoundMode::Floor),
        3 => Some(FpRoundMode::Ceil),
        4 => Some(FpRoundMode::NearestAway),
        _ => None,
    }
}

pub(super) fn try_lower_rv64_fp_exec(
    pinst: &PcodeInst,
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    policy: LowerPolicy,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    if pinst.inputs.len() < 3 || !is_const_space(isa, pinst.inputs[1]) {
        return None;
    }
    let word = pinst.inputs[1].offset as u32;
    let opc = word & 0x7f;
    let f3 = (word >> 12) & 0x07;
    let rs2 = (word >> 20) & 0x1f;
    let fmt = (word >> 25) & 0x03;
    let f7 = word >> 25;

    let map_dst = |out: Option<Varnode>,
                   min_r: &mut usize,
                   u_end: &mut usize|
     -> Result<OptDest, &'static str> {
        match out {
            Some(vn) => map_dest(vn, isa, comps, min_r),
            None => alloc_u64(u_end),
        }
    };

    // 1) FMA: fmadd / fmsub / fnmsub / fnmadd (.s / .d)
    if matches!(opc, 0x43 | 0x47 | 0x4b | 0x4f) {
        if !policy.allow_fma || !rv_is_rne_or_dyn(f3) || pinst.inputs.len() < 5 {
            return None;
        }
        let prec = match fmt {
            0 => FpPrecision::F32,
            1 => FpPrecision::F64,
            _ => return None,
        };
        let neg_prod = matches!(opc, 0x4b | 0x4f);
        let neg_addend = matches!(opc, 0x47 | 0x4f);
        return Some((|| {
            let dst = map_dst(pinst.output, min_regs, uniq_end)?;
            let a = map_operand(pinst.inputs[2], isa, comps, min_regs)?;
            let b = map_operand(pinst.inputs[3], isa, comps, min_regs)?;
            let c = map_operand(pinst.inputs[4], isa, comps, min_regs)?;
            Ok(vec![OptOp::FloatExt {
                kind: FloatExtKind::Fma {
                    prec,
                    neg_prod,
                    neg_addend,
                    flavor: FpArchFlavor::Riscv64,
                },
                dst,
                a,
                b: Some(b),
                c: Some(c),
            }])
        })());
    }

    if opc != 0x53 {
        return None;
    }

    // 2) Binary arithmetic & sqrt (.s any RNE/DYN, .d static RNE)
    let arith_spec = match (f7, rs2) {
        (0x00, _) if rv_is_rne_or_dyn(f3) => Some((PcodeOp::FloatAdd, FpPrecision::F32, true)),
        (0x01, _) if rv_is_rne_or_dyn(f3) => Some((PcodeOp::FloatAdd, FpPrecision::F64, true)),
        (0x04, _) if rv_is_rne_or_dyn(f3) => Some((PcodeOp::FloatSub, FpPrecision::F32, true)),
        (0x05, _) if rv_is_rne_or_dyn(f3) => Some((PcodeOp::FloatSub, FpPrecision::F64, true)),
        (0x08, _) if rv_is_rne_or_dyn(f3) => Some((PcodeOp::FloatMult, FpPrecision::F32, true)),
        (0x09, _) if rv_is_rne_or_dyn(f3) => Some((PcodeOp::FloatMult, FpPrecision::F64, true)),
        (0x0c, _) if rv_is_rne_or_dyn(f3) => Some((PcodeOp::FloatDiv, FpPrecision::F32, true)),
        (0x0d, _) if rv_is_rne_or_dyn(f3) => Some((PcodeOp::FloatDiv, FpPrecision::F64, true)),
        (0x2c, 0) if rv_is_rne_or_dyn(f3) => Some((PcodeOp::FloatSqrt, FpPrecision::F32, false)),
        (0x2d, 0) if rv_is_rne_or_dyn(f3) => Some((PcodeOp::FloatSqrt, FpPrecision::F64, false)),
        _ => None,
    };
    if let Some((op, prec, is_bin)) = arith_spec {
        if is_bin && pinst.inputs.len() < 4 {
            return None;
        }
        return Some((|| {
            let dst = map_dst(pinst.output, min_regs, uniq_end)?;
            let a = map_operand(pinst.inputs[2], isa, comps, min_regs)?;
            let b = if is_bin {
                Some(map_operand(pinst.inputs[3], isa, comps, min_regs)?)
            } else {
                None
            };
            Ok(vec![OptOp::FloatExt {
                kind: FloatExtKind::RiscvArith {
                    op,
                    src_prec: prec,
                    dst_prec: prec,
                },
                dst,
                a,
                b,
                c: None,
            }])
        })());
    }

    // 3) fmin / fmax / Zfa fminm / fmaxm (.s / .d)
    if matches!(f7, 0x14 | 0x15) && f3 <= 3 && pinst.inputs.len() >= 4 {
        let prec = if f7 == 0x14 {
            FpPrecision::F32
        } else {
            FpPrecision::F64
        };
        let is_max = f3 == 1 || f3 == 3;
        let style = if f3 <= 1 {
            FpMinMaxStyle::IeeeNum
        } else {
            FpMinMaxStyle::IeeeProp
        };
        return Some((|| {
            let dst = map_dst(pinst.output, min_regs, uniq_end)?;
            let a = map_operand(pinst.inputs[2], isa, comps, min_regs)?;
            let b = map_operand(pinst.inputs[3], isa, comps, min_regs)?;
            Ok(vec![OptOp::FloatExt {
                kind: FloatExtKind::MinMax {
                    prec,
                    is_max,
                    style,
                    flavor: FpArchFlavor::Riscv64,
                },
                dst,
                a,
                b: Some(b),
                c: None,
            }])
        })());
    }

    // 4) Zfa fround / froundnx (.s / .d)
    if matches!(f7, 0x20 | 0x21) && matches!(rs2, 4 | 5) {
        let prec = if f7 == 0x20 {
            FpPrecision::F32
        } else {
            FpPrecision::F64
        };
        let mode = rv_round_mode(f3)?;
        let signal_inexact = rs2 == 5;
        if signal_inexact && mode == FpRoundMode::NearestAway && policy.strict_fp {
            return None;
        }
        return Some((|| {
            let dst = map_dst(pinst.output, min_regs, uniq_end)?;
            let a = map_operand(pinst.inputs[2], isa, comps, min_regs)?;
            Ok(vec![OptOp::FloatExt {
                kind: FloatExtKind::Round {
                    prec,
                    mode,
                    signal_inexact,
                    flavor: FpArchFlavor::Riscv64,
                },
                dst,
                a,
                b: None,
                c: None,
            }])
        })());
    }

    // 5) fcvt.{w,wu,l,lu}.{s,d}
    if matches!(f7, 0x60 | 0x61) && rs2 <= 3 {
        let src_prec = if f7 == 0x60 {
            FpPrecision::F32
        } else {
            FpPrecision::F64
        };
        let mode = rv_round_mode(f3)?;
        let unsigned = rs2 == 1 || rs2 == 3;
        let int_bits = if rs2 <= 1 { 32 } else { 64 };
        let sext_32_to_64 = rs2 <= 1;
        return Some((|| {
            let dst = map_dst(pinst.output, min_regs, uniq_end)?;
            let a = map_operand(pinst.inputs[2], isa, comps, min_regs)?;
            Ok(vec![OptOp::FloatExt {
                kind: FloatExtKind::FpToInt {
                    src_prec,
                    mode,
                    unsigned,
                    int_bits,
                    sext_32_to_64,
                    flavor: FpArchFlavor::Riscv64,
                },
                dst,
                a,
                b: None,
                c: None,
            }])
        })());
    }

    // 6) fcvt.s.d / fcvt.d.s
    if (f7 == 0x20 && rs2 == 1 && rv_is_rne_or_dyn(f3))
        || (f7 == 0x21 && rs2 == 0 && (f3 <= 4 || f3 == 7))
    {
        let (src_prec, dst_prec) = if f7 == 0x20 {
            (FpPrecision::F64, FpPrecision::F32)
        } else {
            (FpPrecision::F32, FpPrecision::F64)
        };
        return Some((|| {
            let dst = map_dst(pinst.output, min_regs, uniq_end)?;
            let a = map_operand(pinst.inputs[2], isa, comps, min_regs)?;
            Ok(vec![OptOp::FloatExt {
                kind: FloatExtKind::RiscvArith {
                    op: PcodeOp::FloatFloat2Float,
                    src_prec,
                    dst_prec,
                },
                dst,
                a,
                b: None,
                c: None,
            }])
        })());
    }

    // 7) fcvt.s.{w,wu,l,lu} and fcvt.d.{l,lu}
    if ((f7 == 0x68 && rs2 <= 3) || (f7 == 0x69 && matches!(rs2, 2 | 3))) && rv_is_rne_or_dyn(f3) {
        let dst_prec = if f7 == 0x68 {
            FpPrecision::F32
        } else {
            FpPrecision::F64
        };
        let unsigned = rs2 == 1 || rs2 == 3;
        let int_bits = if rs2 <= 1 { 32 } else { 64 };
        return Some((|| {
            let dst = map_dst(pinst.output, min_regs, uniq_end)?;
            let a = map_operand(pinst.inputs[2], isa, comps, min_regs)?;
            Ok(vec![OptOp::FloatExt {
                kind: FloatExtKind::IntToFp {
                    dst_prec,
                    unsigned,
                    int_bits,
                    flavor: FpArchFlavor::Riscv64,
                },
                dst,
                a,
                b: None,
                c: None,
            }])
        })());
    }

    // 8) feq.s / flt.s / fle.s and Zfa fleq.{s,d} / fltq.{s,d}
    if ((f7 == 0x50 && (f3 <= 2 || f3 == 4 || f3 == 5)) || (f7 == 0x51 && (f3 == 4 || f3 == 5)))
        && pinst.inputs.len() >= 4
    {
        let prec = if f7 == 0x50 {
            FpPrecision::F32
        } else {
            FpPrecision::F64
        };
        return Some((|| {
            let dst = map_dst(pinst.output, min_regs, uniq_end)?;
            let a = map_operand(pinst.inputs[2], isa, comps, min_regs)?;
            let b = map_operand(pinst.inputs[3], isa, comps, min_regs)?;
            Ok(vec![OptOp::FloatExt {
                kind: FloatExtKind::Compare {
                    prec,
                    predicate: f3 as u8,
                    mask_out: false,
                    flavor: FpArchFlavor::Riscv64,
                },
                dst,
                a,
                b: Some(b),
                c: None,
            }])
        })());
    }

    None
}
