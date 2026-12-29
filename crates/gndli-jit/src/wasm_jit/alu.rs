// SPDX-License-Identifier: MIT OR Apache-2.0
//! Scalar integer/boolean ALU lowering for the WebAssembly 2.0 JIT backend (`wasm_jit`).

#![cfg(feature = "cit-runtime")]

use cit::wasm::{BlockType, Instruction as I, ValType};
use gndli_sleigh::PcodeOp;

use crate::pcode_opt::{OptDest, OptOperand, width_mask};

use super::emit::{AluArgs, EmitState, LOC_TMP_A, LOC_TMP_B, LOC_TMP_C, MemSlowCtx};

pub(super) fn emit_alu(s: &mut EmitState, args: AluArgs) {
    let lsize = args.lhs.size();
    let lbits = i64::from(lsize) * 8;
    match args.opcode {
        PcodeOp::Copy | PcodeOp::IntZExt => {
            s.emit_load_operand(args.lhs);
            if args.dst_size < lsize {
                s.emit_mask(args.dst_size);
            }
        }
        PcodeOp::IntSExt => {
            s.emit_load_operand(args.lhs);
            s.emit_sext_i64(lsize);
            s.emit_mask(args.dst_size);
        }
        PcodeOp::Int2Comp => {
            s.insn(&I::I64Const(0));
            s.emit_load_operand(args.lhs);
            s.insn(&I::I64Sub);
            s.emit_mask(args.dst_size);
        }
        PcodeOp::IntNegate => {
            s.emit_load_operand(args.lhs);
            s.insns(&[I::I64Const(-1), I::I64Xor]);
            s.emit_mask(args.dst_size);
        }
        PcodeOp::BoolNegate => {
            s.emit_load_operand(args.lhs);
            s.insns(&[I::I64Eqz, I::I64ExtendI32U]);
        }
        PcodeOp::PopCount => {
            s.emit_load_operand(args.lhs);
            s.insn(&I::I64Popcnt);
        }
        PcodeOp::LzCount => {
            s.emit_load_operand(args.lhs);
            s.insn(&I::I64Clz);
            if 64 - lbits > 0 {
                s.insns(&[I::I64Const(64 - lbits), I::I64Sub]);
            }
        }
        _ => match args.rhs {
            Some(rhs) => emit_binary_alu(s, args.opcode, args.dst_size, args.lhs, rhs),
            None => s.insn(&I::I64Const(0)),
        },
    }
}

fn emit_binary_alu(
    s: &mut EmitState,
    opcode: PcodeOp,
    dst_size: u8,
    lhs: OptOperand,
    rhs: OptOperand,
) {
    let lsize = lhs.size();
    let lbits = i64::from(lsize) * 8;
    match opcode {
        PcodeOp::IntAdd
        | PcodeOp::IntSub
        | PcodeOp::IntAnd
        | PcodeOp::IntOr
        | PcodeOp::IntXor
        | PcodeOp::IntMult => {
            s.emit_load_operand(lhs);
            s.emit_load_operand(rhs);
            let op = match opcode {
                PcodeOp::IntAdd => I::I64Add,
                PcodeOp::IntSub => I::I64Sub,
                PcodeOp::IntAnd => I::I64And,
                PcodeOp::IntOr => I::I64Or,
                PcodeOp::IntXor => I::I64Xor,
                _ => I::I64Mul,
            };
            s.insn(&op);
            let bitwise_already_masked =
                matches!(opcode, PcodeOp::IntAnd | PcodeOp::IntOr | PcodeOp::IntXor)
                    && lsize <= dst_size
                    && rhs.size() <= dst_size;
            if !bitwise_already_masked {
                s.emit_mask(dst_size);
            }
        }
        PcodeOp::IntEqual | PcodeOp::IntNotEqual | PcodeOp::IntLess | PcodeOp::IntLessEqual => {
            s.emit_load_operand(lhs);
            s.emit_load_operand(rhs);
            let cmp = match opcode {
                PcodeOp::IntEqual => I::I64Eq,
                PcodeOp::IntNotEqual => I::I64Ne,
                PcodeOp::IntLess => I::I64LtU,
                _ => I::I64LeU,
            };
            s.insns(&[cmp, I::I64ExtendI32U]);
        }
        PcodeOp::IntSLess | PcodeOp::IntSLessEqual => {
            s.emit_load_operand(lhs);
            s.emit_sext_i64(lsize);
            s.emit_load_operand(rhs);
            s.emit_sext_i64(rhs.size());
            let cmp = if opcode == PcodeOp::IntSLess {
                I::I64LtS
            } else {
                I::I64LeS
            };
            s.insns(&[cmp, I::I64ExtendI32U]);
        }
        PcodeOp::IntCarry => {
            s.emit_load_operand(lhs);
            s.insn(&I::LocalTee(LOC_TMP_A));
            s.emit_load_operand(rhs);
            s.insn(&I::I64Add);
            s.emit_mask(lsize);
            s.insns(&[I::LocalGet(LOC_TMP_A), I::I64LtU, I::I64ExtendI32U]);
        }
        PcodeOp::IntSCarry | PcodeOp::IntSBorrow => {
            let sign = (1u64 << (lbits - 1)) as i64;
            let is_c = opcode == PcodeOp::IntSCarry;
            let add_sub = if is_c { I::I64Add } else { I::I64Sub };
            let p1 = if is_c { LOC_TMP_C } else { LOC_TMP_B };
            let p2 = if is_c { LOC_TMP_B } else { LOC_TMP_A };
            s.emit_load_operand(lhs);
            s.insn(&I::LocalSet(LOC_TMP_A));
            s.emit_load_operand(rhs);
            s.insns(&[
                I::LocalSet(LOC_TMP_B),
                I::LocalGet(LOC_TMP_A),
                I::LocalGet(LOC_TMP_B),
            ]);
            s.insns(&[add_sub, I::LocalSet(LOC_TMP_C), I::LocalGet(LOC_TMP_A)]);
            s.insns(&[I::LocalGet(p1), I::I64Xor, I::LocalGet(p2)]);
            s.insns(&[I::LocalGet(LOC_TMP_C), I::I64Xor, I::I64And]);
            s.insns(&[I::I64Const(sign), I::I64And, I::I64Const(0), I::I64Ne]);
            s.insn(&I::I64ExtendI32U);
        }
        PcodeOp::IntLeft | PcodeOp::IntRight | PcodeOp::IntSRight => {
            if let OptOperand::Const { value, size } = rhs {
                let k = value & width_mask(size);
                if k == 0 {
                    s.emit_load_operand(lhs);
                    if dst_size < lsize {
                        s.emit_mask(dst_size);
                    }
                } else if k >= lbits as u64 {
                    if opcode == PcodeOp::IntSRight {
                        s.emit_load_operand(lhs);
                        s.emit_sext_i64(lsize);
                        s.insns(&[I::I64Const(63), I::I64ShrS]);
                        s.emit_mask(dst_size);
                    } else {
                        s.insn(&I::I64Const(0));
                    }
                } else {
                    s.emit_load_operand(lhs);
                    match opcode {
                        PcodeOp::IntLeft => {
                            s.insns(&[I::I64Const(k as i64), I::I64Shl]);
                            s.emit_mask(dst_size);
                        }
                        PcodeOp::IntRight => {
                            s.insns(&[I::I64Const(k as i64), I::I64ShrU]);
                            if dst_size < lsize {
                                s.emit_mask(dst_size);
                            }
                        }
                        _ => {
                            s.emit_sext_i64(lsize);
                            s.insns(&[I::I64Const(k as i64), I::I64ShrS]);
                            s.emit_mask(dst_size);
                        }
                    }
                }
                return;
            }
            s.emit_load_operand(lhs);
            s.insn(&I::LocalSet(LOC_TMP_A));
            s.emit_load_operand(rhs);
            s.insns(&[I::LocalTee(LOC_TMP_B), I::I64Const(lbits), I::I64GeU]);
            s.push_if(BlockType::Result(ValType::I64));
            if opcode == PcodeOp::IntSRight {
                s.insn(&I::LocalGet(LOC_TMP_A));
                s.emit_sext_i64(lsize);
                s.insns(&[I::I64Const(63), I::I64ShrS]);
                s.emit_mask(dst_size);
            } else {
                s.insn(&I::I64Const(0));
            }
            s.insn(&I::Else);
            s.insn(&I::LocalGet(LOC_TMP_A));
            if opcode == PcodeOp::IntSRight {
                s.emit_sext_i64(lsize);
            }
            let sop = match opcode {
                PcodeOp::IntLeft => I::I64Shl,
                PcodeOp::IntRight => I::I64ShrU,
                _ => I::I64ShrS,
            };
            s.insns(&[I::LocalGet(LOC_TMP_B), sop]);
            if opcode != PcodeOp::IntRight || dst_size < lsize {
                s.emit_mask(dst_size);
            }
            s.pop_end();
        }
        PcodeOp::BoolAnd | PcodeOp::BoolOr | PcodeOp::BoolXor => {
            s.emit_load_operand(lhs);
            s.insns(&[I::I64Const(0), I::I64Ne]);
            s.emit_load_operand(rhs);
            let bop = match opcode {
                PcodeOp::BoolAnd => I::I32And,
                PcodeOp::BoolOr => I::I32Or,
                _ => I::I32Xor,
            };
            s.insns(&[I::I64Const(0), I::I64Ne, bop, I::I64ExtendI32U]);
        }
        PcodeOp::Piece => {
            let shift = i64::from(rhs.size()) * 8;
            if shift >= 64 {
                s.emit_load_operand(rhs);
            } else {
                s.emit_load_operand(lhs);
                s.insns(&[I::I64Const(shift), I::I64Shl]);
                s.emit_load_operand(rhs);
                s.insn(&I::I64Or);
            }
            s.emit_mask(dst_size);
        }
        _ => s.insn(&I::I64Const(0)),
    }
}

pub(super) fn emit_div_rem(s: &mut EmitState, args: AluArgs, dst: OptDest, ctx: MemSlowCtx<'_>) {
    let Some(rhs) = args.rhs else { return };
    s.emit_load_operand(args.lhs);
    s.insn(&I::LocalSet(LOC_TMP_A));
    s.emit_load_operand(rhs);
    s.insns(&[I::LocalTee(LOC_TMP_B), I::I64Eqz]);
    s.push_if(BlockType::Empty);
    s.emit_restore_undo(ctx.undo_slots);
    s.emit_bailout_return(ctx.inst_pc, ctx.entry_ctx_w0, ctx.retired_before);
    s.pop_end();

    if matches!(args.opcode, PcodeOp::IntSDiv | PcodeOp::IntSRem) {
        let sign = (1u64 << (u32::from(args.lhs.size()) * 8 - 1)) as i64;
        let ones = width_mask(rhs.size()) as i64;
        s.insns(&[I::LocalGet(LOC_TMP_A), I::I64Const(sign), I::I64Eq]);
        s.insns(&[
            I::LocalGet(LOC_TMP_B),
            I::I64Const(ones),
            I::I64Eq,
            I::I32And,
        ]);
        s.push_if(BlockType::Empty);
        s.emit_restore_undo(ctx.undo_slots);
        s.emit_bailout_return(ctx.inst_pc, ctx.entry_ctx_w0, ctx.retired_before);
        s.pop_end();
        s.insn(&I::LocalGet(LOC_TMP_A));
        s.emit_sext_i64(args.lhs.size());
        s.insn(&I::LocalGet(LOC_TMP_B));
        s.emit_sext_i64(rhs.size());
        let op = if args.opcode == PcodeOp::IntSDiv {
            I::I64DivS
        } else {
            I::I64RemS
        };
        s.insn(&op);
    } else {
        let op = if args.opcode == PcodeOp::IntDiv {
            I::I64DivU
        } else {
            I::I64RemU
        };
        s.insns(&[I::LocalGet(LOC_TMP_A), I::LocalGet(LOC_TMP_B), op]);
    }
    s.emit_mask(dst.size());
    s.emit_store_dest(dst);
}
