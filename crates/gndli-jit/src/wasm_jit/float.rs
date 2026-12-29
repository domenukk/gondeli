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

use crate::pcode_opt::{OptDest, OptOperand};

use super::emit::{EmitState, MemSlowCtx};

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
pub(super) fn emit_float_op(s: &mut EmitState, args: FloatEmitArgs<'_>) {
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

fn load_f32(s: &mut EmitState, op: OptOperand) {
    s.emit_load_operand(op);
    s.insn(&I::I32WrapI64);
    s.insn(&I::F32ReinterpretI32);
}

fn load_f64(s: &mut EmitState, op: OptOperand) {
    s.emit_load_operand(op);
    s.insn(&I::F64ReinterpretI64);
}

fn store_f32_result(s: &mut EmitState, dst: OptDest) {
    s.insn(&I::I32ReinterpretF32);
    s.insn(&I::I64ExtendI32U);
    s.emit_store_dest(dst);
}

fn store_f64_result(s: &mut EmitState, dst: OptDest) {
    s.insn(&I::I64ReinterpretF64);
    s.emit_store_dest(dst);
}

fn bail_if_f32_nan(s: &mut EmitState, loc: u32, ctx: &MemSlowCtx<'_>) {
    s.insn(&I::LocalGet(loc));
    s.insn(&I::LocalGet(loc));
    s.insn(&I::F32Ne);
    emit_conditional_bail(s, ctx);
}

fn bail_if_f64_nan(s: &mut EmitState, loc: u32, ctx: &MemSlowCtx<'_>) {
    s.insn(&I::LocalGet(loc));
    s.insn(&I::LocalGet(loc));
    s.insn(&I::F64Ne);
    emit_conditional_bail(s, ctx);
}

fn bail_if_f32_pair_nan(s: &mut EmitState, la: u32, lb: u32, ctx: &MemSlowCtx<'_>) {
    s.insn(&I::LocalGet(la));
    s.insn(&I::LocalGet(la));
    s.insn(&I::F32Ne);
    s.insn(&I::LocalGet(lb));
    s.insn(&I::LocalGet(lb));
    s.insn(&I::F32Ne);
    s.insn(&I::I32Or);
    emit_conditional_bail(s, ctx);
}

fn bail_if_f64_pair_nan(s: &mut EmitState, la: u32, lb: u32, ctx: &MemSlowCtx<'_>) {
    s.insn(&I::LocalGet(la));
    s.insn(&I::LocalGet(la));
    s.insn(&I::F64Ne);
    s.insn(&I::LocalGet(lb));
    s.insn(&I::LocalGet(lb));
    s.insn(&I::F64Ne);
    s.insn(&I::I32Or);
    emit_conditional_bail(s, ctx);
}

fn emit_conditional_bail(s: &mut EmitState, ctx: &MemSlowCtx<'_>) {
    s.push_if(BlockType::Empty);
    s.emit_restore_undo(ctx.undo_slots);
    s.emit_bailout_return(ctx.inst_pc, ctx.entry_ctx_w0, ctx.retired_before);
    s.pop_end();
}

fn emit_float_trunc(s: &mut EmitState, lhs: OptOperand, dst: OptDest, ctx: &MemSlowCtx<'_>) {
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
