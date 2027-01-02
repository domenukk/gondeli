// SPDX-License-Identifier: MIT OR Apache-2.0
//! Native WebAssembly 2.0 scalar IEEE-754 `f32`/`f64` lowering for `wasm_jit`.
//!
//! Maps every [`OptOp::Float`] directly to WebAssembly `f32.*`/`f64.*` instructions (which browser
//! engines like V8 Liftoff/TurboFan and SpiderMonkey Ion lower to native SSE/AVX/NEON hardware
//! floats). Under `strict_fp`, NaN operands/results and out-of-range truncations bail cleanly to
//! Tier-0 (`rustc_apfloat`); under `!strict_fp`, arithmetic and comparisons run without NaN guards
//! while `FloatTrunc` always guards range/NaN for exact integer-truncation parity.

#![cfg(feature = "cit-runtime")]

use cit::wasm::{BlockType, Instruction as I};
use gndli_sleigh::PcodeOp;

use crate::pcode_opt::{
    FloatExtKind, FpArchFlavor, FpMinMaxStyle, FpPrecision, OptDest, OptOperand,
};

use super::emit::{EmitState, LOC_TMP_A, LOC_TMP_B, MemSlowCtx};

const RV_NANBOX_HI: i64 = 0xFFFF_FFFF_0000_0000_u64 as i64;
const F32_ABS_MASK: i64 = 0x7FFF_FFFF;
const F32_EXP_MASK: i64 = 0x7F80_0000;
const F32_QNAN_MASK: i64 = 0x7FC0_0000;
const F32_MIN_POS_M1: i64 = 0x007F_FFFF;
const F64_ABS_MASK: i64 = 0x7FFF_FFFF_FFFF_FFFF;
const F64_EXP_MASK: i64 = 0x7FF0_0000_0000_0000;
const F64_QNAN_MASK: i64 = 0x7FF8_0000_0000_0000;
const F64_MIN_POS_M1: i64 = 0x000F_FFFF_FFFF_FFFF;

/// Returns `true` when `wasm_jit` natively lowers [`OptOp::FloatExt`] of `kind`.
#[inline]
pub(super) const fn is_float_ext_supported(kind: FloatExtKind) -> bool {
    matches!(kind, FloatExtKind::MinMax { .. })
}

/// Descriptor bundling inputs for [`emit_float_ext_op`].
pub(super) struct FloatExtEmitArgs<'a> {
    pub(super) kind: FloatExtKind,
    pub(super) dst: OptDest,
    pub(super) a: OptOperand,
    pub(super) b: OptOperand,
    pub(super) strict_fp: bool,
    pub(super) bail_ctx: MemSlowCtx<'a>,
}

/// Descriptor bundling inputs for [`emit_float_op`].
pub(super) struct FloatEmitArgs<'a> {
    pub(super) op: PcodeOp,
    pub(super) dst: OptDest,
    pub(super) lhs: OptOperand,
    pub(super) rhs: Option<OptOperand>,
    pub(super) strict_fp: bool,
    pub(super) bail_ctx: MemSlowCtx<'a>,
}

/// Emits native Wasm `f32`/`f64` instructions for one [`OptOp::Float`].
pub(super) fn emit_float_op(s: &mut EmitState<'_>, args: FloatEmitArgs<'_>) {
    let lsz = args.lhs.size();
    let dsz = args.dst.size();
    match args.op {
        PcodeOp::FloatNeg => {
            let sign: i64 = if lsz == 4 {
                0x8000_0000_u32 as i64
            } else {
                i64::MIN
            };
            s.emit_load_operand(args.lhs);
            s.insn(&I::I64Const(sign));
            s.insn(&I::I64Xor);
            s.emit_mask(dsz);
            s.emit_store_dest(args.dst);
        }
        PcodeOp::FloatAbs => {
            let mask: i64 = if lsz == 4 {
                0x7fff_ffff_u32 as i64
            } else {
                i64::MAX
            };
            s.emit_load_operand(args.lhs);
            s.insn(&I::I64Const(mask));
            s.insn(&I::I64And);
            s.emit_store_dest(args.dst);
        }
        PcodeOp::FloatNaN => {
            if lsz == 4 {
                let fa = s.loc_f32_a;
                load_f32(s, args.lhs);
                s.insn(&I::LocalTee(fa));
                s.insn(&I::LocalGet(fa));
                s.insn(&I::F32Ne);
            } else {
                let fa = s.loc_f64_a;
                load_f64(s, args.lhs);
                s.insn(&I::LocalTee(fa));
                s.insn(&I::LocalGet(fa));
                s.insn(&I::F64Ne);
            }
            s.insn(&I::I64ExtendI32U);
            s.emit_store_dest(args.dst);
        }
        PcodeOp::FloatSqrt => {
            if lsz == 4 {
                let fa = s.loc_f32_a;
                load_f32(s, args.lhs);
                s.insn(&I::F32Sqrt);
                if args.strict_fp {
                    s.insn(&I::LocalTee(fa));
                    bail_if_f32_nan(s, fa, &args.bail_ctx);
                    s.insn(&I::LocalGet(fa));
                }
                store_f32_result(s, args.dst);
            } else {
                let fa = s.loc_f64_a;
                load_f64(s, args.lhs);
                s.insn(&I::F64Sqrt);
                if args.strict_fp {
                    s.insn(&I::LocalTee(fa));
                    bail_if_f64_nan(s, fa, &args.bail_ctx);
                    s.insn(&I::LocalGet(fa));
                }
                store_f64_result(s, args.dst);
            }
        }
        PcodeOp::FloatAdd | PcodeOp::FloatSub | PcodeOp::FloatMult | PcodeOp::FloatDiv => {
            let Some(rhs) = args.rhs else { return };
            if lsz == 4 {
                let fa = s.loc_f32_a;
                load_f32(s, args.lhs);
                load_f32(s, rhs);
                let inst = match args.op {
                    PcodeOp::FloatAdd => I::F32Add,
                    PcodeOp::FloatSub => I::F32Sub,
                    PcodeOp::FloatMult => I::F32Mul,
                    _ => I::F32Div,
                };
                s.insn(&inst);
                if args.strict_fp {
                    s.insn(&I::LocalTee(fa));
                    bail_if_f32_nan(s, fa, &args.bail_ctx);
                    s.insn(&I::LocalGet(fa));
                }
                store_f32_result(s, args.dst);
            } else {
                let fa = s.loc_f64_a;
                load_f64(s, args.lhs);
                load_f64(s, rhs);
                let inst = match args.op {
                    PcodeOp::FloatAdd => I::F64Add,
                    PcodeOp::FloatSub => I::F64Sub,
                    PcodeOp::FloatMult => I::F64Mul,
                    _ => I::F64Div,
                };
                s.insn(&inst);
                if args.strict_fp {
                    s.insn(&I::LocalTee(fa));
                    bail_if_f64_nan(s, fa, &args.bail_ctx);
                    s.insn(&I::LocalGet(fa));
                }
                store_f64_result(s, args.dst);
            }
        }
        PcodeOp::FloatEqual
        | PcodeOp::FloatNotEqual
        | PcodeOp::FloatLess
        | PcodeOp::FloatLessEqual => {
            let Some(rhs) = args.rhs else { return };
            if lsz == 4 {
                let (fa, fb) = (s.loc_f32_a, s.loc_f32_b);
                load_f32(s, args.lhs);
                if args.strict_fp {
                    s.insn(&I::LocalTee(fa));
                    load_f32(s, rhs);
                    s.insn(&I::LocalSet(fb));
                    bail_if_f32_pair_nan(s, fa, fb, &args.bail_ctx);
                    s.insn(&I::LocalGet(fa));
                    s.insn(&I::LocalGet(fb));
                } else {
                    load_f32(s, rhs);
                }
                let cmp = match args.op {
                    PcodeOp::FloatEqual => I::F32Eq,
                    PcodeOp::FloatNotEqual => I::F32Ne,
                    PcodeOp::FloatLess => I::F32Lt,
                    _ => I::F32Le,
                };
                s.insn(&cmp);
            } else {
                let (fa, fb) = (s.loc_f64_a, s.loc_f64_b);
                load_f64(s, args.lhs);
                if args.strict_fp {
                    s.insn(&I::LocalTee(fa));
                    load_f64(s, rhs);
                    s.insn(&I::LocalSet(fb));
                    bail_if_f64_pair_nan(s, fa, fb, &args.bail_ctx);
                    s.insn(&I::LocalGet(fa));
                    s.insn(&I::LocalGet(fb));
                } else {
                    load_f64(s, rhs);
                }
                let cmp = match args.op {
                    PcodeOp::FloatEqual => I::F64Eq,
                    PcodeOp::FloatNotEqual => I::F64Ne,
                    PcodeOp::FloatLess => I::F64Lt,
                    _ => I::F64Le,
                };
                s.insn(&cmp);
            }
            s.insn(&I::I64ExtendI32U);
            s.emit_store_dest(args.dst);
        }
        PcodeOp::FloatInt2Float => {
            s.emit_load_operand(args.lhs);
            s.emit_sext_i64(lsz);
            if dsz == 4 {
                s.insn(&I::F32ConvertI64S);
                store_f32_result(s, args.dst);
            } else {
                s.insn(&I::F64ConvertI64S);
                store_f64_result(s, args.dst);
            }
        }
        PcodeOp::FloatFloat2Float => {
            if lsz == dsz {
                if args.strict_fp {
                    if lsz == 4 {
                        let fa = s.loc_f32_a;
                        load_f32(s, args.lhs);
                        s.insn(&I::LocalSet(fa));
                        bail_if_f32_nan(s, fa, &args.bail_ctx);
                        s.insn(&I::LocalGet(fa));
                        store_f32_result(s, args.dst);
                    } else {
                        let fa = s.loc_f64_a;
                        load_f64(s, args.lhs);
                        s.insn(&I::LocalSet(fa));
                        bail_if_f64_nan(s, fa, &args.bail_ctx);
                        s.insn(&I::LocalGet(fa));
                        store_f64_result(s, args.dst);
                    }
                } else {
                    s.emit_load_operand(args.lhs);
                    s.emit_store_dest(args.dst);
                }
            } else if lsz == 4 && dsz == 8 {
                let fa = s.loc_f32_a;
                load_f32(s, args.lhs);
                if args.strict_fp {
                    s.insn(&I::LocalTee(fa));
                    bail_if_f32_nan(s, fa, &args.bail_ctx);
                    s.insn(&I::LocalGet(fa));
                }
                s.insn(&I::F64PromoteF32);
                store_f64_result(s, args.dst);
            } else {
                let fa = s.loc_f64_a;
                load_f64(s, args.lhs);
                if args.strict_fp {
                    s.insn(&I::LocalTee(fa));
                    bail_if_f64_nan(s, fa, &args.bail_ctx);
                    s.insn(&I::LocalGet(fa));
                }
                s.insn(&I::F32DemoteF64);
                store_f32_result(s, args.dst);
            }
        }
        PcodeOp::FloatTrunc => emit_float_trunc(s, args.lhs, args.dst, &args.bail_ctx),
        _ => {}
    }
}

fn load_f32(s: &mut EmitState<'_>, op: OptOperand) {
    s.emit_load_operand(op);
    s.insn(&I::I32WrapI64);
    s.insn(&I::F32ReinterpretI32);
}

fn load_f64(s: &mut EmitState<'_>, op: OptOperand) {
    s.emit_load_operand(op);
    s.insn(&I::F64ReinterpretI64);
}

fn store_f32_result(s: &mut EmitState<'_>, dst: OptDest) {
    s.insn(&I::I32ReinterpretF32);
    s.insn(&I::I64ExtendI32U);
    s.emit_store_dest(dst);
}

fn store_f64_result(s: &mut EmitState<'_>, dst: OptDest) {
    s.insn(&I::I64ReinterpretF64);
    s.emit_store_dest(dst);
}

fn bail_if_f32_nan(s: &mut EmitState<'_>, loc: u32, ctx: &MemSlowCtx<'_>) {
    s.insn(&I::LocalGet(loc));
    s.insn(&I::LocalGet(loc));
    s.insn(&I::F32Ne);
    emit_conditional_bail(s, ctx);
}

fn bail_if_f64_nan(s: &mut EmitState<'_>, loc: u32, ctx: &MemSlowCtx<'_>) {
    s.insn(&I::LocalGet(loc));
    s.insn(&I::LocalGet(loc));
    s.insn(&I::F64Ne);
    emit_conditional_bail(s, ctx);
}

fn bail_if_f32_pair_nan(s: &mut EmitState<'_>, la: u32, lb: u32, ctx: &MemSlowCtx<'_>) {
    s.insn(&I::LocalGet(la));
    s.insn(&I::LocalGet(la));
    s.insn(&I::F32Ne);
    s.insn(&I::LocalGet(lb));
    s.insn(&I::LocalGet(lb));
    s.insn(&I::F32Ne);
    s.insn(&I::I32Or);
    emit_conditional_bail(s, ctx);
}

fn bail_if_f64_pair_nan(s: &mut EmitState<'_>, la: u32, lb: u32, ctx: &MemSlowCtx<'_>) {
    s.insn(&I::LocalGet(la));
    s.insn(&I::LocalGet(la));
    s.insn(&I::F64Ne);
    s.insn(&I::LocalGet(lb));
    s.insn(&I::LocalGet(lb));
    s.insn(&I::F64Ne);
    s.insn(&I::I32Or);
    emit_conditional_bail(s, ctx);
}

fn emit_conditional_bail(s: &mut EmitState<'_>, ctx: &MemSlowCtx<'_>) {
    s.push_if(BlockType::Empty);
    s.emit_restore_undo(ctx.undo_slots);
    s.emit_bailout_return(ctx.inst_pc, ctx.entry_ctx_w0, ctx.retired_before);
    s.pop_end();
}

fn emit_float_trunc(s: &mut EmitState<'_>, lhs: OptOperand, dst: OptDest, ctx: &MemSlowCtx<'_>) {
    let lsz = lhs.size();
    let dsz = dst.size();
    if lsz == 4 {
        let fa = s.loc_f32_a;
        load_f32(s, lhs);
        s.insn(&I::LocalTee(fa));
        let (min_v, min_strict, max_excl) = match dsz {
            1 => (-129.0_f32, true, 128.0_f32),
            2 => (-32_769.0_f32, true, 32_768.0_f32),
            4 => (-2_147_483_648.0_f32, false, 2_147_483_648.0_f32),
            _ => (
                -9_223_372_036_854_775_808.0_f32,
                false,
                9_223_372_036_854_775_808.0_f32,
            ),
        };
        s.insn(&I::F32Const(min_v.into()));
        s.insn(if min_strict { &I::F32Gt } else { &I::F32Ge });
        s.insn(&I::LocalGet(fa));
        s.insn(&I::F32Const(max_excl.into()));
        s.insn(&I::F32Lt);
        s.insn(&I::I32And);
        s.insn(&I::I32Eqz);
        emit_conditional_bail(s, ctx);
        s.insn(&I::LocalGet(fa));
        if dsz == 8 {
            s.insn(&I::I64TruncSatF32S);
        } else {
            s.insn(&I::I32TruncSatF32S);
            s.insn(&I::I64ExtendI32U);
            s.emit_mask(dsz);
        }
    } else {
        let fa = s.loc_f64_a;
        load_f64(s, lhs);
        s.insn(&I::LocalTee(fa));
        let (min_v, min_strict, max_excl) = match dsz {
            1 => (-129.0_f64, true, 128.0_f64),
            2 => (-32_769.0_f64, true, 32_768.0_f64),
            4 => (-2_147_483_649.0_f64, true, 2_147_483_648.0_f64),
            _ => (
                -9_223_372_036_854_775_808.0_f64,
                false,
                9_223_372_036_854_775_808.0_f64,
            ),
        };
        s.insn(&I::F64Const(min_v.into()));
        s.insn(if min_strict { &I::F64Gt } else { &I::F64Ge });
        s.insn(&I::LocalGet(fa));
        s.insn(&I::F64Const(max_excl.into()));
        s.insn(&I::F64Lt);
        s.insn(&I::I32And);
        s.insn(&I::I32Eqz);
        emit_conditional_bail(s, ctx);
        s.insn(&I::LocalGet(fa));
        if dsz == 8 {
            s.insn(&I::I64TruncSatF64S);
        } else {
            s.insn(&I::I32TruncSatF64S);
            s.insn(&I::I64ExtendI32U);
            s.emit_mask(dsz);
        }
    }
    s.emit_store_dest(dst);
}

/// Emits native Wasm `f32`/`f64` instructions for supported [`crate::pcode_opt::OptOp::FloatExt`]
/// ops (currently [`FloatExtKind::MinMax`]: `IeeeNum` `fminnm`/`fmaxnm`/`fmin`/`fmax`, `IeeeProp`
/// `fmin`/`fmax`, and `X86` `min*`/`max*`).
///
/// For `IeeeNum` (`vminnm`/`vmaxnm`/`fminnm`/`fmaxnm`):
/// - Non-NaN pairs use a single Wasm `f32.min`/`f32.max`/`f64.min`/`f64.max` (exact `-0.0 < +0.0`).
/// - Under `!strict_fp`, a cold NaN path selects the non-NaN operand bit-exactly when the other is
///   a quiet NaN, and bails cleanly to Tier-0 on signaling NaNs or dual-NaN pairs so arch-specific
///   sNaN quieting, flags, and NaN payloads stay 100% exact.
/// - Under `strict_fp` (or `IeeeProp`), any NaN bails cleanly to Tier-0.
pub(super) fn emit_float_ext_op(s: &mut EmitState<'_>, args: FloatExtEmitArgs<'_>) {
    let FloatExtKind::MinMax {
        prec,
        is_max,
        style,
        flavor,
    } = args.kind
    else {
        s.emit_restore_undo(args.bail_ctx.undo_slots);
        s.emit_bailout_return(
            args.bail_ctx.inst_pc,
            args.bail_ctx.entry_ctx_w0,
            args.bail_ctx.retired_before,
        );
        return;
    };

    s.emit_load_operand(args.a);
    s.insn(&I::LocalSet(LOC_TMP_A));
    s.emit_load_operand(args.b);
    s.insn(&I::LocalSet(LOC_TMP_B));

    if flavor == FpArchFlavor::Riscv64 && prec == FpPrecision::F32 {
        s.insns(&[
            I::LocalGet(LOC_TMP_A),
            I::LocalGet(LOC_TMP_B),
            I::I64And,
            I::I64Const(32),
            I::I64ShrU,
            I::I64Const(0xFFFF_FFFF),
            I::I64Ne,
        ]);
        emit_conditional_bail(s, &args.bail_ctx);
    }

    let (abs_mask, exp_mask, qnan_mask, min_pos_m1) = match prec {
        FpPrecision::F32 => (F32_ABS_MASK, F32_EXP_MASK, F32_QNAN_MASK, F32_MIN_POS_M1),
        FpPrecision::F64 => (F64_ABS_MASK, F64_EXP_MASK, F64_QNAN_MASK, F64_MIN_POS_M1),
    };

    match style {
        FpMinMaxStyle::X86 => {
            if args.strict_fp {
                emit_bail_if_nan_or_subnormal(
                    s,
                    LOC_TMP_A,
                    abs_mask,
                    exp_mask,
                    min_pos_m1,
                    &args.bail_ctx,
                );
                emit_bail_if_nan_or_subnormal(
                    s,
                    LOC_TMP_B,
                    abs_mask,
                    exp_mask,
                    min_pos_m1,
                    &args.bail_ctx,
                );
            }
            // Select raw operand bits so `b` is preserved bit-for-bit on `-0.0/+0.0` and NaN.
            s.insn(&I::LocalGet(LOC_TMP_A));
            if prec == FpPrecision::F32 {
                s.insns(&[I::I64Const(0xFFFF_FFFF), I::I64And]);
            }
            s.insn(&I::LocalGet(LOC_TMP_B));
            if prec == FpPrecision::F32 {
                s.insns(&[I::I64Const(0xFFFF_FFFF), I::I64And]);
            }
            emit_load_tmp_as_float(s, LOC_TMP_A, prec);
            emit_load_tmp_as_float(s, LOC_TMP_B, prec);
            let cmp = match (prec, is_max) {
                (FpPrecision::F32, true) => I::F32Gt,
                (FpPrecision::F32, false) => I::F32Lt,
                (FpPrecision::F64, true) => I::F64Gt,
                (FpPrecision::F64, false) => I::F64Lt,
            };
            s.insns(&[cmp, I::Select]);
            emit_maybe_rv_box_and_store(s, args.dst, prec, flavor);
        }
        FpMinMaxStyle::IeeeNum | FpMinMaxStyle::IeeeProp => {
            let (fa, fb, op, ne_op) = match prec {
                FpPrecision::F32 => (
                    s.loc_f32_a,
                    s.loc_f32_b,
                    if is_max { I::F32Max } else { I::F32Min },
                    I::F32Ne,
                ),
                FpPrecision::F64 => (
                    s.loc_f64_a,
                    s.loc_f64_b,
                    if is_max { I::F64Max } else { I::F64Min },
                    I::F64Ne,
                ),
            };
            emit_load_tmp_as_float(s, LOC_TMP_A, prec);
            s.insn(&I::LocalSet(fa));
            emit_load_tmp_as_float(s, LOC_TMP_B, prec);
            s.insn(&I::LocalSet(fb));
            s.insns(&[
                I::LocalGet(fa),
                I::LocalGet(fb),
                op,
                I::LocalTee(fa),
                I::LocalGet(fa),
                ne_op,
            ]);
            s.push_if(BlockType::Empty);
            if style == FpMinMaxStyle::IeeeNum && !args.strict_fp {
                // `a` is qNaN and `b` is non-NaN -> pick `b`.
                emit_is_qnan_and_other_non_nan(
                    s, LOC_TMP_A, LOC_TMP_B, qnan_mask, abs_mask, exp_mask,
                );
                s.push_if(BlockType::Empty);
                s.insns(&[I::LocalGet(fb), I::LocalSet(fa)]);
                s.insn(&I::Else);
                // `b` is qNaN and `a` is non-NaN -> pick `a`.
                emit_is_qnan_and_other_non_nan(
                    s, LOC_TMP_B, LOC_TMP_A, qnan_mask, abs_mask, exp_mask,
                );
                s.push_if(BlockType::Empty);
                emit_load_tmp_as_float(s, LOC_TMP_A, prec);
                s.insn(&I::LocalSet(fa));
                s.insn(&I::Else);
                // sNaN or both NaN -> exact Tier-0 arch fallback.
                s.emit_restore_undo(args.bail_ctx.undo_slots);
                s.emit_bailout_return(
                    args.bail_ctx.inst_pc,
                    args.bail_ctx.entry_ctx_w0,
                    args.bail_ctx.retired_before,
                );
                s.pop_end();
                s.pop_end();
            } else {
                s.emit_restore_undo(args.bail_ctx.undo_slots);
                s.emit_bailout_return(
                    args.bail_ctx.inst_pc,
                    args.bail_ctx.entry_ctx_w0,
                    args.bail_ctx.retired_before,
                );
            }
            s.pop_end();

            s.insn(&I::LocalGet(fa));
            match prec {
                FpPrecision::F32 => s.insns(&[I::I32ReinterpretF32, I::I64ExtendI32U]),
                FpPrecision::F64 => s.insn(&I::I64ReinterpretF64),
            }
            emit_maybe_rv_box_and_store(s, args.dst, prec, flavor);
        }
    }
}

fn emit_load_tmp_as_float(s: &mut EmitState<'_>, loc: u32, prec: FpPrecision) {
    s.insn(&I::LocalGet(loc));
    match prec {
        FpPrecision::F32 => s.insns(&[I::I32WrapI64, I::F32ReinterpretI32]),
        FpPrecision::F64 => s.insn(&I::F64ReinterpretI64),
    }
}

fn emit_maybe_rv_box_and_store(
    s: &mut EmitState<'_>,
    dst: OptDest,
    prec: FpPrecision,
    flavor: FpArchFlavor,
) {
    if flavor == FpArchFlavor::Riscv64 && prec == FpPrecision::F32 {
        s.insns(&[I::I64Const(RV_NANBOX_HI), I::I64Or]);
    }
    s.emit_store_dest(dst);
}

fn emit_is_qnan_and_other_non_nan(
    s: &mut EmitState<'_>,
    qnan_loc: u32,
    other_loc: u32,
    qnan_mask: i64,
    abs_mask: i64,
    exp_mask: i64,
) {
    s.insns(&[
        I::LocalGet(qnan_loc),
        I::I64Const(qnan_mask),
        I::I64And,
        I::I64Const(qnan_mask),
        I::I64Eq,
        I::LocalGet(other_loc),
        I::I64Const(abs_mask),
        I::I64And,
        I::I64Const(exp_mask),
        I::I64LeU,
        I::I32And,
    ]);
}

fn emit_bail_if_nan_or_subnormal(
    s: &mut EmitState<'_>,
    loc: u32,
    abs_mask: i64,
    exp_mask: i64,
    min_pos_m1: i64,
    ctx: &MemSlowCtx<'_>,
) {
    s.insns(&[
        I::LocalGet(loc),
        I::I64Const(abs_mask),
        I::I64And,
        I::I64Const(exp_mask),
        I::I64GtU,
        I::LocalGet(loc),
        I::I64Const(abs_mask),
        I::I64And,
        I::I64Const(1),
        I::I64Sub,
        I::I64Const(min_pos_m1),
        I::I64LtU,
        I::I32Or,
    ]);
    emit_conditional_bail(s, ctx);
}
