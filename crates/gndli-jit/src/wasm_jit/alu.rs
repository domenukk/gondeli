// SPDX-License-Identifier: MIT OR Apache-2.0
//! Scalar integer/boolean ALU lowering for the WebAssembly 2.0 JIT backend (`wasm_jit`).

#![cfg(feature = "cit-runtime")]

use cit::wasm::{BlockType, Instruction as I, ValType};
use gndli_sleigh::PcodeOp;

use crate::pcode_opt::{OptBlock, OptDest, OptInst, OptOp, OptOperand, UndoSlot, width_mask};

use super::emit::{
    AluArgs, EmitState, LOC_REGS_BASE, LOC_TMP_A, LOC_TMP_B, LOC_TMP_C, LOC_UNIQ_BASE, MemSlowCtx,
};
use super::tlb::emit_load_ram_op;

#[inline]
const fn sext_const(value: u64, size: u8) -> i64 {
    let masked = value & width_mask(size);
    match size {
        1 => (masked as u8) as i8 as i64,
        2 => (masked as u16) as i16 as i64,
        4 => (masked as u32) as i32 as i64,
        _ => masked as i64,
    }
}

/// Returns `true` when `op` evaluates to a boolean `i32` (`0` or `1`) via [`emit_alu_i32_cond`].
#[inline]
pub(super) const fn is_i32_cond_op(op: PcodeOp) -> bool {
    matches!(
        op,
        PcodeOp::BoolNegate
            | PcodeOp::IntEqual
            | PcodeOp::IntNotEqual
            | PcodeOp::IntLess
            | PcodeOp::IntLessEqual
            | PcodeOp::IntSLess
            | PcodeOp::IntSLessEqual
            | PcodeOp::BoolAnd
            | PcodeOp::BoolOr
            | PcodeOp::BoolXor
    )
}

/// Emits a boolean/comparison ALU op leaving an `i32` (`0` or `1`) directly on the Wasm stack.
pub(super) fn emit_alu_i32_cond(
    s: &mut EmitState<'_>,
    op: PcodeOp,
    lhs: OptOperand,
    rhs: Option<OptOperand>,
) -> bool {
    if op == PcodeOp::BoolNegate {
        s.emit_load_operand(lhs);
        s.insn(&I::I64Eqz);
        return true;
    }
    let Some(rhs) = rhs else {
        return false;
    };
    let lsize = lhs.size();
    match op {
        PcodeOp::IntEqual | PcodeOp::IntNotEqual | PcodeOp::IntLess | PcodeOp::IntLessEqual => {
            if let OptOperand::Const { value, size } = rhs {
                let k = value & width_mask(size);
                if (op == PcodeOp::IntEqual && k == 0) || (op == PcodeOp::IntLess && k == 1) {
                    s.emit_load_operand(lhs);
                    s.insn(&I::I64Eqz);
                    return true;
                }
            }
            s.emit_load_operand(lhs);
            s.emit_load_operand(rhs);
            let cmp = match op {
                PcodeOp::IntEqual => I::I64Eq,
                PcodeOp::IntNotEqual => I::I64Ne,
                PcodeOp::IntLess => I::I64LtU,
                _ => I::I64LeU,
            };
            s.insn(&cmp);
            true
        }
        PcodeOp::IntSLess | PcodeOp::IntSLessEqual => {
            if op == PcodeOp::IntSLess
                && let OptOperand::Const { value, size } = rhs
                && (value & width_mask(size)) == 0
                && matches!(lsize, 1 | 2 | 4 | 8)
            {
                let shift = i64::from(lsize) * 8 - 1;
                s.emit_load_operand(lhs);
                s.insns(&[I::I64Const(shift), I::I64ShrU, I::I32WrapI64]);
                return true;
            }
            s.emit_load_operand(lhs);
            s.emit_sext_i64(lsize);
            if let OptOperand::Const { value, size } = rhs {
                s.insn(&I::I64Const(sext_const(value, size)));
            } else {
                s.emit_load_operand(rhs);
                s.emit_sext_i64(rhs.size());
            }
            let cmp = if op == PcodeOp::IntSLess {
                I::I64LtS
            } else {
                I::I64LeS
            };
            s.insn(&cmp);
            true
        }
        PcodeOp::BoolAnd | PcodeOp::BoolOr | PcodeOp::BoolXor => {
            s.emit_load_operand(lhs);
            s.insns(&[I::I64Const(0), I::I64Ne]);
            s.emit_load_operand(rhs);
            let bop = match op {
                PcodeOp::BoolAnd => I::I32And,
                PcodeOp::BoolOr => I::I32Or,
                _ => I::I32Xor,
            };
            s.insns(&[I::I64Const(0), I::I64Ne, bop]);
            true
        }
        _ => false,
    }
}

pub(super) fn emit_alu(s: &mut EmitState<'_>, args: AluArgs) {
    let lsize = args.lhs.size();
    let lbits = i64::from(lsize) * 8;
    if args.opcode == PcodeOp::IntSLess
        && let Some(OptOperand::Const { value, size }) = args.rhs
        && (value & width_mask(size)) == 0
        && matches!(lsize, 1 | 2 | 4 | 8)
    {
        s.emit_load_operand(args.lhs);
        s.insns(&[I::I64Const(lbits - 1), I::I64ShrU]);
        return;
    }
    if is_i32_cond_op(args.opcode) && emit_alu_i32_cond(s, args.opcode, args.lhs, args.rhs) {
        s.insn(&I::I64ExtendI32U);
        return;
    }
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
    s: &mut EmitState<'_>,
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
            if matches!(opcode, PcodeOp::IntAdd | PcodeOp::IntSub)
                && let OptOperand::Const { value, size } = rhs
                && (value & width_mask(size)) == 0
            {
                s.emit_load_operand(lhs);
                if dst_size < lsize {
                    s.emit_mask(dst_size);
                }
                return;
            }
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
        PcodeOp::IntCarry => {
            if let OptOperand::Const { value, size } = rhs
                && (value & width_mask(size)) == 1
            {
                s.emit_load_operand(lhs);
                s.insns(&[
                    I::I64Const(width_mask(lsize) as i64),
                    I::I64Eq,
                    I::I64ExtendI32U,
                ]);
                return;
            }
            s.emit_load_operand(lhs);
            s.insn(&I::LocalTee(LOC_TMP_A));
            s.emit_load_operand(rhs);
            s.insn(&I::I64Add);
            s.emit_mask(lsize);
            s.insns(&[I::LocalGet(LOC_TMP_A), I::I64LtU, I::I64ExtendI32U]);
        }
        PcodeOp::IntSCarry | PcodeOp::IntSBorrow => {
            let sign_u = 1u64 << (lbits - 1);
            if let OptOperand::Const { value, size } = rhs
                && (value & width_mask(size)) == 1
            {
                let boundary = if opcode == PcodeOp::IntSCarry {
                    sign_u - 1
                } else {
                    sign_u
                };
                s.emit_load_operand(lhs);
                s.insns(&[I::I64Const(boundary as i64), I::I64Eq, I::I64ExtendI32U]);
                return;
            }
            let sign = sign_u as i64;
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

pub(super) fn emit_div_rem(
    s: &mut EmitState<'_>,
    args: AluArgs,
    dst: OptDest,
    ctx: MemSlowCtx<'_>,
) {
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

pub(super) fn try_emit_fused_reg4_to_8(
    s: &mut EmitState<'_>,
    op: OptOp,
    off8: u32,
    inst: &OptInst,
    opt: &OptBlock,
    undo_slots: &[UndoSlot],
) -> bool {
    let dst8 = OptDest::Reg {
        offset: off8,
        size: 8,
    };
    match op {
        OptOp::Alu {
            op: alu_op,
            dst: OptDest::Reg { offset, size: 4 },
            lhs,
            rhs,
        } if offset == off8 => {
            emit_alu(
                s,
                AluArgs {
                    opcode: alu_op,
                    dst_size: 4,
                    lhs,
                    rhs,
                },
            );
            s.emit_store_dest(dst8);
            true
        }
        OptOp::SubPiece {
            dst: OptDest::Reg { offset, size: 4 },
            src,
            byte_offset,
        } if offset == off8 => {
            let shift = u64::from(byte_offset) * 8;
            if shift >= 64 {
                s.insn(&I::I64Const(0));
            } else {
                s.emit_load_operand(src);
                if shift > 0 {
                    s.insns(&[I::I64Const(shift as i64), I::I64ShrU]);
                }
                s.emit_mask(4);
            }
            s.emit_store_dest(dst8);
            true
        }
        OptOp::LoadRam {
            dst: OptDest::Reg { offset, size: 4 },
            addr,
        } if offset == off8 => {
            let slow = MemSlowCtx {
                inst_pc: inst.pc,
                entry_ctx_w0: opt.entry_ctx.words[0],
                retired_before: u64::from(inst.insn_index),
                size: 4,
                undo_slots,
            };
            emit_load_ram_op(s, dst8, addr, opt.addr_mask, slow);
            true
        }
        _ => false,
    }
}

pub(super) fn emit_load_operand(s: &mut EmitState<'_>, op: OptOperand) {
    match op {
        OptOperand::Const { value, size } => {
            s.insn(&I::I64Const((value & width_mask(size)) as i64));
        }
        OptOperand::Reg { offset, size } => {
            if let Some(hit) = s.pin.lookup_reg(offset, size) {
                s.insn(&I::LocalGet(hit.local));
                if hit.lane_offset > 0 {
                    s.insns(&[I::I64Const(i64::from(hit.lane_offset) * 8), I::I64ShrU]);
                }
                if size < hit.slot_size {
                    s.emit_mask(size);
                }
            } else {
                s.insn(&I::LocalGet(LOC_REGS_BASE));
                s.emit_mem_load_u(u64::from(offset), size);
            }
        }
        OptOperand::Unique { offset, size } => {
            if let Some(&(_, loc)) = s.inst_uniques.iter().find(|&&(k, _)| k == (offset, size)) {
                s.insn(&I::LocalGet(loc));
            } else {
                s.insn(&I::LocalGet(LOC_UNIQ_BASE));
                s.emit_mem_load_u(u64::from(offset), size);
            }
        }
    }
}

pub(super) fn emit_store_dest(s: &mut EmitState<'_>, dst: OptDest) {
    match dst {
        OptDest::Reg { offset, size } => {
            if let Some(hit) = s.pin.lookup_reg(offset, size) {
                if size == hit.slot_size && hit.lane_offset == 0 {
                    s.insn(&I::LocalSet(hit.local));
                } else {
                    let shift = u32::from(hit.lane_offset) * 8;
                    let keep = width_mask(hit.slot_size) & !(width_mask(size) << shift);
                    if shift > 0 {
                        s.insns(&[I::I64Const(i64::from(shift)), I::I64Shl]);
                    }
                    s.insns(&[
                        I::LocalGet(hit.local),
                        I::I64Const(keep as i64),
                        I::I64And,
                        I::I64Or,
                        I::LocalSet(hit.local),
                    ]);
                }
                return;
            }
        }
        OptDest::Unique { offset, size } => {
            if let Some(&(_, loc)) = s.inst_uniques.iter().find(|&&(k, _)| k == (offset, size)) {
                s.insn(&I::LocalSet(loc));
                return;
            }
        }
    }
    s.insn(&I::LocalSet(LOC_TMP_A));
    let (base, offset, size) = match dst {
        OptDest::Reg { offset, size } => (LOC_REGS_BASE, u64::from(offset), size),
        OptDest::Unique { offset, size } => (LOC_UNIQ_BASE, u64::from(offset), size),
    };
    s.insns(&[I::LocalGet(base), I::LocalGet(LOC_TMP_A)]);
    s.emit_mem_store(offset, size);
}
