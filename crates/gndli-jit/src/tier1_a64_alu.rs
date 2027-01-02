// SPDX-License-Identifier: MIT OR Apache-2.0
//! Scalar ALU, division, fast-sysreg, and pinned-register load/store primitives for `tier1_a64`.

#![forbid(unsafe_code)]

use gndli_sleigh::PcodeOp;

use crate::a64_asm::{
    A64Asm, Cond, Label, MAX_SIMM9, MIN_SIMM9, MemWidth, Reg64, fits_imm12, fits_uoff,
};
use crate::abi::{STORE_STATUS_SMC, ctx_off, fast_sysreg_off, shadow_frame_off};
use crate::error::JitError;
use crate::pcode_opt::{OptDest, OptOperand, UndoSlot, width_mask};
use crate::pcode_types::FastSysregKind;
use crate::pinned_abi::{A64PinCtx, emit_a64_pinned_flush_all, emit_a64_pinned_reload_all};
use crate::tier1_a64::{
    REG_CTX, REG_REGS, REG_SMC, REG_UNIQUE, SCR_A, SCR_ADDR, SCR_B, SCR_C, SCR_D,
};
use crate::tier1_a64_ext::emit_and_const;

const BITS_PER_BYTE: u32 = 8;
const BITS_U64: u32 = 64;
const MAX_SHIFT_U64: u8 = 63;
const BYTE_WIDTH_4: u8 = 4;
const BYTE_WIDTH_8: u8 = 8;
const UNDO_SLOT_BYTES: u32 = 8;
const SMC_FLAG_SET: u16 = 1;

// 64-bit pure-integer SWAR popcount constants (avoids touching FP/NEON registers).
const SWAR_M1: u64 = 0x5555_5555_5555_5555;
const SWAR_M2: u64 = 0x3333_3333_3333_3333;
const SWAR_M4: u64 = 0x0F0F_0F0F_0F0F_0F0F;
const SWAR_H01: u64 = 0x0101_0101_0101_0101;
const SWAR_SHIFT_1: u8 = 1;
const SWAR_SHIFT_2: u8 = 2;
const SWAR_SHIFT_4: u8 = 4;
const SWAR_SHIFT_FINAL: u8 = 56;

/// Arguments for [`emit_fast_sysreg`].
pub(crate) struct FastSysregEmitArgs {
    pub(crate) kind: FastSysregKind,
    pub(crate) cap_mask: u32,
    pub(crate) dst: Option<OptDest>,
    pub(crate) val: Option<OptOperand>,
    pub(crate) retired_before: u32,
    pub(crate) pin: A64PinCtx,
    pub(crate) bail_lbl: Label,
    pub(crate) inst_pc: u64,
}

/// Emits inline mirrored system-register / counter lowering for [`crate::pcode_opt::OptOp::FastSysreg`].
pub(crate) fn emit_fast_sysreg(asm: &mut A64Asm, args: FastSysregEmitArgs) -> Result<(), JitError> {
    asm.ldr_u(
        SCR_C,
        REG_CTX,
        shadow_frame_off::FAST_SYSREGS_PTR as u32,
        MemWidth::B8,
    );
    asm.cbz(SCR_C, args.bail_lbl);
    asm.ldr_u(
        SCR_A,
        SCR_C,
        fast_sysreg_off::ENABLE_MASK as u32,
        MemWidth::B4,
    );
    asm.mov_imm32(SCR_B.as_w(), args.cap_mask);
    asm.and(SCR_A, SCR_A, SCR_B);
    asm.cmp(SCR_A, SCR_B);
    asm.b_cond(Cond::Ne, args.bail_lbl);

    match args.kind {
        FastSysregKind::CheckCap => {}
        FastSysregKind::ReadSlot { slot } => {
            let off = (fast_sysreg_off::REGS + usize::from(slot) * 8) as u32;
            emit_load_off(asm, SCR_A, SCR_C, off, MemWidth::B8);
            if let Some(d) = args.dst {
                let w = require_width(d.size(), args.inst_pc)?;
                asm.zext(SCR_A, SCR_A, w);
                store_dest(asm, d, SCR_A, args.pin, args.inst_pc)?;
            }
        }
        FastSysregKind::WriteSlot { slot } => {
            if let Some(v_op) = args.val {
                load_operand(asm, SCR_A, v_op, args.pin, args.inst_pc)?;
                let off = (fast_sysreg_off::REGS + usize::from(slot) * 8) as u32;
                emit_store_off(asm, SCR_A, SCR_C, off, MemWidth::B8);
                asm.ldr_u(
                    SCR_A,
                    SCR_C,
                    fast_sysreg_off::DIRTY_MASK as u32,
                    MemWidth::B4,
                );
                asm.mov_imm32(SCR_B.as_w(), 1u32 << slot);
                asm.orr(SCR_A, SCR_A, SCR_B);
                asm.str_u(
                    SCR_A,
                    SCR_C,
                    fast_sysreg_off::DIRTY_MASK as u32,
                    MemWidth::B4,
                );
            }
        }
        FastSysregKind::ReadCntfrq => {
            asm.ldr_u(SCR_A, SCR_C, fast_sysreg_off::CNTFRQ as u32, MemWidth::B8);
            if let Some(d) = args.dst {
                let w = require_width(d.size(), args.inst_pc)?;
                asm.zext(SCR_A, SCR_A, w);
                store_dest(asm, d, SCR_A, args.pin, args.inst_pc)?;
            }
        }
        FastSysregKind::ReadCounter { sub_cntvoff } => {
            asm.ldr_u(
                SCR_A,
                REG_CTX,
                shadow_frame_off::COUNTER_END_TICKS as u32,
                MemWidth::B8,
            );
            asm.ldr_u(SCR_B, REG_CTX, ctx_off::ICOUNT_BUDGET as u32, MemWidth::B8);
            asm.sub(SCR_A, SCR_A, SCR_B);
            if args.retired_before > 0 {
                let delta = u64::from(args.retired_before);
                if fits_imm12(delta) {
                    asm.add_imm(SCR_A, SCR_A, args.retired_before as u16, false);
                } else {
                    asm.mov_imm64(SCR_B, delta);
                    asm.add(SCR_A, SCR_A, SCR_B);
                }
            }
            if sub_cntvoff {
                asm.ldr_u(SCR_B, SCR_C, fast_sysreg_off::CNTVOFF as u32, MemWidth::B8);
                asm.sub(SCR_A, SCR_A, SCR_B);
            }
            if let Some(d) = args.dst {
                let w = require_width(d.size(), args.inst_pc)?;
                asm.zext(SCR_A, SCR_A, w);
                store_dest(asm, d, SCR_A, args.pin, args.inst_pc)?;
            }
        }
    }
    Ok(())
}

/// Arguments for [`emit_div_rem`].
pub(crate) struct DivRemA64Args {
    pub(crate) op: PcodeOp,
    pub(crate) dst: OptDest,
    pub(crate) lhs: OptOperand,
    pub(crate) rhs: OptOperand,
    pub(crate) pin: A64PinCtx,
    pub(crate) bail_lbl: Label,
    pub(crate) pc: u64,
}

/// Emits guarded integer division or remainder (`IntDiv`, `IntSDiv`, `IntRem`, `IntSRem`),
/// bailing out to `bail_lbl` on divisor zero or signed `INT_MIN / -1`.
pub(crate) fn emit_div_rem(asm: &mut A64Asm, args: DivRemA64Args) -> Result<(), JitError> {
    let DivRemA64Args {
        op,
        dst,
        lhs,
        rhs,
        pin,
        bail_lbl,
        pc,
    } = args;
    let dst_w = require_width(dst.size(), pc)?;
    let lhs_w = require_width(lhs.size(), pc)?;
    let rhs_w = require_width(rhs.size(), pc)?;
    load_operand(asm, SCR_A, lhs, pin, pc)?;
    load_operand(asm, SCR_B, rhs, pin, pc)?;
    asm.cbz(SCR_B, bail_lbl);

    let signed = matches!(op, PcodeOp::IntSDiv | PcodeOp::IntSRem);
    if signed {
        let sign = 1u64 << (u32::from(lhs.size()) * BITS_PER_BYTE - 1);
        let all_ones = width_mask(rhs.size());
        let ok_lbl = asm.new_label();
        asm.mov_imm64(SCR_C, sign);
        asm.cmp(SCR_A, SCR_C);
        asm.b_cond(Cond::Ne, ok_lbl);
        asm.mov_imm64(SCR_C, all_ones);
        asm.cmp(SCR_B, SCR_C);
        asm.b_cond(Cond::Eq, bail_lbl);
        asm.bind(ok_lbl);

        asm.sext(SCR_A, SCR_A, lhs_w);
        asm.sext(SCR_B, SCR_B, rhs_w);
        asm.sdiv(SCR_C, SCR_A, SCR_B);
    } else {
        asm.udiv(SCR_C, SCR_A, SCR_B);
    }

    if matches!(op, PcodeOp::IntRem | PcodeOp::IntSRem) {
        asm.msub(SCR_A, SCR_C, SCR_B, SCR_A);
    } else {
        asm.mov(SCR_A, SCR_C);
    }
    asm.zext(SCR_A, SCR_A, dst_w);
    store_dest(asm, dst, SCR_A, pin, pc)
}

/// Evaluates a scalar P-Code ALU op, leaving its zero-extended result in `SCR_A`.
pub(crate) fn emit_alu(
    asm: &mut A64Asm,
    op: PcodeOp,
    dst_size: u8,
    lhs: OptOperand,
    rhs: Option<OptOperand>,
    pin: A64PinCtx,
    pc: u64,
) -> Result<(), JitError> {
    let dst_w = require_width(dst_size, pc)?;
    let lsize = lhs.size();
    let lhs_w = require_width(lsize, pc)?;
    let lbits = u32::from(lsize) * BITS_PER_BYTE;

    match op {
        PcodeOp::Copy | PcodeOp::IntZExt => {
            load_operand(asm, SCR_A, lhs, pin, pc)?;
            asm.zext(SCR_A, SCR_A, dst_w);
            return Ok(());
        }
        PcodeOp::IntSExt => {
            load_operand(asm, SCR_A, lhs, pin, pc)?;
            asm.sext(SCR_A, SCR_A, lhs_w);
            asm.zext(SCR_A, SCR_A, dst_w);
            return Ok(());
        }
        PcodeOp::Int2Comp => {
            load_operand(asm, SCR_A, lhs, pin, pc)?;
            asm.neg(SCR_A, SCR_A);
            asm.zext(SCR_A, SCR_A, dst_w);
            return Ok(());
        }
        PcodeOp::IntNegate => {
            load_operand(asm, SCR_A, lhs, pin, pc)?;
            asm.mvn(SCR_A, SCR_A);
            asm.zext(SCR_A, SCR_A, dst_w);
            return Ok(());
        }
        PcodeOp::BoolNegate => {
            load_operand(asm, SCR_A, lhs, pin, pc)?;
            asm.cmp_imm(SCR_A, 0);
            asm.cset(SCR_A, Cond::Eq);
            return Ok(());
        }
        PcodeOp::PopCount => {
            load_operand(asm, SCR_A, lhs, pin, pc)?;
            emit_popcount_swar(asm);
            asm.zext(SCR_A, SCR_A, dst_w);
            return Ok(());
        }
        PcodeOp::LzCount => {
            load_operand(asm, SCR_A, lhs, pin, pc)?;
            asm.clz(SCR_A, SCR_A);
            let bias = (BITS_U64 - lbits) as u16;
            if bias > 0 {
                asm.sub_imm(SCR_A, SCR_A, bias, false);
            }
            asm.zext(SCR_A, SCR_A, dst_w);
            return Ok(());
        }
        _ => {}
    }

    let Some(rhs_op) = rhs else {
        asm.movz(SCR_A, 0, 0);
        return Ok(());
    };
    let rsize = rhs_op.size();
    let rhs_w = require_width(rsize, pc)?;
    load_operand(asm, SCR_A, lhs, pin, pc)?;
    if let OptOperand::Const { value, size } = rhs_op
        && try_emit_alu_const_rhs(asm, op, dst_w, lhs_w, lsize, value, size)
    {
        return Ok(());
    }
    load_operand(asm, SCR_B, rhs_op, pin, pc)?;
    emit_alu_rr(asm, op, dst_w, lhs_w, rhs_w, lsize, rsize);
    Ok(())
}

fn emit_popcount_swar(asm: &mut A64Asm) {
    asm.lsr_imm(SCR_B, SCR_A, SWAR_SHIFT_1);
    emit_and_const(asm, SCR_B, SCR_B, SWAR_M1, SCR_C);
    asm.sub(SCR_A, SCR_A, SCR_B);

    emit_and_const(asm, SCR_B, SCR_A, SWAR_M2, SCR_C);
    asm.lsr_imm(SCR_A, SCR_A, SWAR_SHIFT_2);
    emit_and_const(asm, SCR_A, SCR_A, SWAR_M2, SCR_C);
    asm.add(SCR_A, SCR_B, SCR_A);

    asm.lsr_imm(SCR_B, SCR_A, SWAR_SHIFT_4);
    asm.add(SCR_A, SCR_A, SCR_B);
    emit_and_const(asm, SCR_A, SCR_A, SWAR_M4, SCR_C);

    asm.mov_imm64(SCR_C, SWAR_H01);
    asm.mul(SCR_A, SCR_A, SCR_C);
    asm.lsr_imm(SCR_A, SCR_A, SWAR_SHIFT_FINAL);
}

fn try_emit_alu_const_rhs(
    asm: &mut A64Asm,
    op: PcodeOp,
    dst_w: MemWidth,
    lhs_w: MemWidth,
    lsize: u8,
    raw_k: u64,
    rsize: u8,
) -> bool {
    let k = raw_k & width_mask(rsize);
    let lbits = u64::from(lsize) * u64::from(BITS_PER_BYTE);
    match op {
        PcodeOp::IntLeft => {
            if k >= lbits {
                asm.movz(SCR_A, 0, 0);
            } else {
                if k > 0 {
                    asm.lsl_imm(SCR_A, SCR_A, k as u8);
                }
                asm.zext(SCR_A, SCR_A, dst_w);
            }
            true
        }
        PcodeOp::IntRight => {
            if k >= lbits {
                asm.movz(SCR_A, 0, 0);
            } else {
                if k > 0 {
                    asm.lsr_imm(SCR_A, SCR_A, k as u8);
                }
                if (dst_w.bytes() as u8) < lsize {
                    asm.zext(SCR_A, SCR_A, dst_w);
                }
            }
            true
        }
        PcodeOp::IntSRight => {
            if k == 0 {
                asm.zext(SCR_A, SCR_A, dst_w);
            } else {
                asm.sext(SCR_A, SCR_A, lhs_w);
                let amt = if k >= lbits { MAX_SHIFT_U64 } else { k as u8 };
                asm.asr_imm(SCR_A, SCR_A, amt);
                asm.zext(SCR_A, SCR_A, dst_w);
            }
            true
        }
        PcodeOp::IntAdd | PcodeOp::IntSub if fits_imm12(k) => {
            if matches!(op, PcodeOp::IntAdd) {
                asm.add_imm(SCR_A, SCR_A, k as u16, false);
            } else {
                asm.sub_imm(SCR_A, SCR_A, k as u16, false);
            }
            asm.zext(SCR_A, SCR_A, dst_w);
            true
        }
        PcodeOp::IntAnd => {
            if k == 0 {
                asm.movz(SCR_A, 0, 0);
                true
            } else if k == u64::MAX || asm.try_and_imm(SCR_A, SCR_A, k) {
                asm.zext(SCR_A, SCR_A, dst_w);
                true
            } else {
                false
            }
        }
        PcodeOp::IntOr => {
            if k == 0 || asm.try_orr_imm(SCR_A, SCR_A, k) {
                asm.zext(SCR_A, SCR_A, dst_w);
                true
            } else {
                false
            }
        }
        PcodeOp::IntXor => {
            if k == 0 || asm.try_eor_imm(SCR_A, SCR_A, k) {
                asm.zext(SCR_A, SCR_A, dst_w);
                true
            } else {
                false
            }
        }
        PcodeOp::IntEqual | PcodeOp::IntNotEqual | PcodeOp::IntLess | PcodeOp::IntLessEqual
            if fits_imm12(k) =>
        {
            asm.cmp_imm(SCR_A, k as u16);
            let cond = match op {
                PcodeOp::IntEqual => Cond::Eq,
                PcodeOp::IntNotEqual => Cond::Ne,
                PcodeOp::IntLess => Cond::Cc,
                _ => Cond::Ls,
            };
            asm.cset(SCR_A, cond);
            true
        }
        _ => false,
    }
}

fn emit_alu_rr(
    asm: &mut A64Asm,
    op: PcodeOp,
    dst_w: MemWidth,
    lhs_w: MemWidth,
    rhs_w: MemWidth,
    lsize: u8,
    rsize: u8,
) {
    let lbits = u32::from(lsize) * BITS_PER_BYTE;
    match op {
        PcodeOp::IntAdd => {
            asm.add(SCR_A, SCR_A, SCR_B);
            asm.zext(SCR_A, SCR_A, dst_w);
        }
        PcodeOp::IntSub => {
            asm.sub(SCR_A, SCR_A, SCR_B);
            asm.zext(SCR_A, SCR_A, dst_w);
        }
        PcodeOp::IntAnd => {
            asm.and(SCR_A, SCR_A, SCR_B);
            asm.zext(SCR_A, SCR_A, dst_w);
        }
        PcodeOp::IntOr => {
            asm.orr(SCR_A, SCR_A, SCR_B);
            asm.zext(SCR_A, SCR_A, dst_w);
        }
        PcodeOp::IntXor => {
            asm.eor(SCR_A, SCR_A, SCR_B);
            asm.zext(SCR_A, SCR_A, dst_w);
        }
        PcodeOp::IntMult => {
            asm.mul(SCR_A, SCR_A, SCR_B);
            asm.zext(SCR_A, SCR_A, dst_w);
        }
        PcodeOp::IntEqual => {
            asm.cmp(SCR_A, SCR_B);
            asm.cset(SCR_A, Cond::Eq);
        }
        PcodeOp::IntNotEqual => {
            asm.cmp(SCR_A, SCR_B);
            asm.cset(SCR_A, Cond::Ne);
        }
        PcodeOp::IntLess => {
            asm.cmp(SCR_A, SCR_B);
            asm.cset(SCR_A, Cond::Cc);
        }
        PcodeOp::IntLessEqual => {
            asm.cmp(SCR_A, SCR_B);
            asm.cset(SCR_A, Cond::Ls);
        }
        PcodeOp::IntSLess => {
            asm.sext(SCR_A, SCR_A, lhs_w);
            asm.sext(SCR_B, SCR_B, rhs_w);
            asm.cmp(SCR_A, SCR_B);
            asm.cset(SCR_A, Cond::Lt);
        }
        PcodeOp::IntSLessEqual => {
            asm.sext(SCR_A, SCR_A, lhs_w);
            asm.sext(SCR_B, SCR_B, rhs_w);
            asm.cmp(SCR_A, SCR_B);
            asm.cset(SCR_A, Cond::Le);
        }
        PcodeOp::IntCarry if lsize == BYTE_WIDTH_8 => {
            asm.adds(SCR_A, SCR_A, SCR_B);
            asm.cset(SCR_A, Cond::Cs);
        }
        PcodeOp::IntCarry if lsize == BYTE_WIDTH_4 => {
            asm.adds_w(SCR_A.as_w(), SCR_A.as_w(), SCR_B.as_w());
            asm.cset(SCR_A, Cond::Cs);
        }
        PcodeOp::IntCarry => {
            asm.add(SCR_C, SCR_A, SCR_B);
            asm.zext(SCR_C, SCR_C, lhs_w);
            asm.cmp(SCR_C, SCR_A);
            asm.cset(SCR_A, Cond::Cc);
        }
        PcodeOp::IntSCarry if lsize == BYTE_WIDTH_8 => {
            asm.adds(SCR_A, SCR_A, SCR_B);
            asm.cset(SCR_A, Cond::Vs);
        }
        PcodeOp::IntSCarry if lsize == BYTE_WIDTH_4 => {
            asm.adds_w(SCR_A.as_w(), SCR_A.as_w(), SCR_B.as_w());
            asm.cset(SCR_A, Cond::Vs);
        }
        PcodeOp::IntSCarry => {
            asm.add(SCR_C, SCR_A, SCR_B);
            asm.eor(SCR_A, SCR_A, SCR_C);
            asm.eor(SCR_B, SCR_B, SCR_C);
            asm.and(SCR_A, SCR_A, SCR_B);
            let sign_bit = 1u64 << (lbits - 1);
            if !asm.try_tst_imm(SCR_A, sign_bit) {
                asm.mov_imm64(SCR_D, sign_bit);
                asm.tst(SCR_A, SCR_D);
            }
            asm.cset(SCR_A, Cond::Ne);
        }
        PcodeOp::IntSBorrow if lsize == BYTE_WIDTH_8 => {
            asm.cmp(SCR_A, SCR_B);
            asm.cset(SCR_A, Cond::Vs);
        }
        PcodeOp::IntSBorrow if lsize == BYTE_WIDTH_4 => {
            asm.cmp_w(SCR_A.as_w(), SCR_B.as_w());
            asm.cset(SCR_A, Cond::Vs);
        }
        PcodeOp::IntSBorrow => {
            asm.sub(SCR_C, SCR_A, SCR_B);
            asm.eor(SCR_B, SCR_A, SCR_B);
            asm.eor(SCR_A, SCR_A, SCR_C);
            asm.and(SCR_A, SCR_A, SCR_B);
            let sign_bit = 1u64 << (lbits - 1);
            if !asm.try_tst_imm(SCR_A, sign_bit) {
                asm.mov_imm64(SCR_D, sign_bit);
                asm.tst(SCR_A, SCR_D);
            }
            asm.cset(SCR_A, Cond::Ne);
        }
        PcodeOp::IntLeft => {
            asm.lslv(SCR_C, SCR_A, SCR_B);
            asm.cmp_imm(SCR_B, lbits as u16);
            asm.csel(SCR_A, Reg64::Xzr, SCR_C, Cond::Cs);
            asm.zext(SCR_A, SCR_A, dst_w);
        }
        PcodeOp::IntRight => {
            asm.lsrv(SCR_C, SCR_A, SCR_B);
            asm.cmp_imm(SCR_B, lbits as u16);
            asm.csel(SCR_A, Reg64::Xzr, SCR_C, Cond::Cs);
            asm.zext(SCR_A, SCR_A, dst_w);
        }
        PcodeOp::IntSRight => {
            asm.sext(SCR_A, SCR_A, lhs_w);
            asm.asrv(SCR_C, SCR_A, SCR_B);
            asm.asr_imm(SCR_D, SCR_A, MAX_SHIFT_U64);
            asm.cmp_imm(SCR_B, lbits as u16);
            asm.csel(SCR_A, SCR_D, SCR_C, Cond::Cs);
            asm.zext(SCR_A, SCR_A, dst_w);
        }
        PcodeOp::BoolAnd | PcodeOp::BoolOr | PcodeOp::BoolXor => {
            asm.cmp_imm(SCR_A, 0);
            asm.cset(SCR_A, Cond::Ne);
            asm.cmp_imm(SCR_B, 0);
            asm.cset(SCR_B, Cond::Ne);
            match op {
                PcodeOp::BoolAnd => asm.and(SCR_A, SCR_A, SCR_B),
                PcodeOp::BoolOr => asm.orr(SCR_A, SCR_A, SCR_B),
                _ => asm.eor(SCR_A, SCR_A, SCR_B),
            }
        }
        PcodeOp::Piece => {
            let shift = u32::from(rsize) * BITS_PER_BYTE;
            if shift >= BITS_U64 {
                asm.mov(SCR_A, SCR_B);
            } else {
                asm.lsl_imm(SCR_A, SCR_A, shift as u8);
                asm.orr(SCR_A, SCR_A, SCR_B);
            }
            asm.zext(SCR_A, SCR_A, dst_w);
        }
        _ => {
            asm.movz(SCR_A, 0, 0);
        }
    }
}

pub(crate) fn require_width(bytes: u8, pc: u64) -> Result<MemWidth, JitError> {
    MemWidth::from_bytes(bytes).ok_or_else(|| JitError::InvalidBlock {
        pc,
        detail: format!("unsupported scalar width {bytes} bytes"),
    })
}

pub(crate) fn emit_load_off(asm: &mut A64Asm, dst: Reg64, base: Reg64, off: u32, width: MemWidth) {
    if fits_uoff(off, width) {
        asm.ldr_u(dst, base, off, width);
    } else if off <= (MAX_SIMM9 as u32) && (off as i32) >= MIN_SIMM9 {
        asm.ldur_u(dst, base, off as i32, width);
    } else {
        asm.mov_imm64(SCR_ADDR, u64::from(off));
        asm.ldr_u_reg(dst, base, SCR_ADDR, width);
    }
}

pub(crate) fn emit_store_off(asm: &mut A64Asm, src: Reg64, base: Reg64, off: u32, width: MemWidth) {
    if fits_uoff(off, width) {
        asm.str_u(src, base, off, width);
    } else if off <= (MAX_SIMM9 as u32) && (off as i32) >= MIN_SIMM9 {
        asm.stur_u(src, base, off as i32, width);
    } else {
        asm.mov_imm64(SCR_ADDR, u64::from(off));
        asm.str_u_reg(src, base, SCR_ADDR, width);
    }
}

pub(crate) fn load_operand(
    asm: &mut A64Asm,
    dst: Reg64,
    op: OptOperand,
    pin: A64PinCtx,
    pc: u64,
) -> Result<(), JitError> {
    match op {
        OptOperand::Const { value, size } => {
            let _w = require_width(size, pc)?;
            asm.mov_imm64(dst, value & width_mask(size));
        }
        OptOperand::Reg { offset, size } => {
            let w = require_width(size, pc)?;
            if let Some((preg, lane_off, slot_w)) = pin.find_containing(offset, size) {
                if lane_off == 0 {
                    if dst != preg {
                        asm.mov(dst, preg);
                    }
                    if size < slot_w {
                        asm.zext(dst, dst, w);
                    }
                } else {
                    asm.lsr_imm(dst, preg, lane_off * 8);
                    asm.zext(dst, dst, w);
                }
            } else if pin.straddles_any(offset, size) {
                emit_a64_pinned_flush_all(asm, pin);
                emit_load_off(asm, dst, REG_REGS, offset, w);
            } else {
                emit_load_off(asm, dst, REG_REGS, offset, w);
            }
        }
        OptOperand::Unique { offset, size } => {
            let w = require_width(size, pc)?;
            emit_load_off(asm, dst, REG_UNIQUE, offset, w);
        }
    }
    Ok(())
}

pub(crate) fn store_dest(
    asm: &mut A64Asm,
    dst: OptDest,
    src: Reg64,
    pin: A64PinCtx,
    pc: u64,
) -> Result<(), JitError> {
    match dst {
        OptDest::Reg { offset, size } => {
            let w = require_width(size, pc)?;
            if let Some((preg, lane_off, slot_w)) = pin.find_containing(offset, size) {
                if lane_off == 0 && size == slot_w {
                    if slot_w == 4 {
                        asm.zext(preg, src, MemWidth::B4);
                    } else if preg != src {
                        asm.mov(preg, src);
                    }
                } else {
                    let bit_shift = lane_off * 8;
                    let lane_mask = width_mask(size) << bit_shift;
                    if !asm.try_and_imm(preg, preg, !lane_mask) {
                        asm.mov_imm64(SCR_ADDR, !lane_mask);
                        asm.and(preg, preg, SCR_ADDR);
                    }
                    asm.zext(SCR_D, src, w);
                    if bit_shift > 0 {
                        asm.lsl_imm(SCR_D, SCR_D, bit_shift);
                    }
                    asm.orr(preg, preg, SCR_D);
                    if slot_w == 4 {
                        asm.zext(preg, preg, MemWidth::B4);
                    }
                }
            } else if pin.straddles_any(offset, size) {
                emit_a64_pinned_flush_all(asm, pin);
                emit_store_off(asm, src, REG_REGS, offset, w);
                emit_a64_pinned_reload_all(asm, pin);
            } else {
                emit_store_off(asm, src, REG_REGS, offset, w);
            }
        }
        OptDest::Unique { offset, size } => {
            let w = require_width(size, pc)?;
            emit_store_off(asm, src, REG_UNIQUE, offset, w);
        }
    }
    Ok(())
}

pub(crate) fn emit_store_ctx_u32(asm: &mut A64Asm, off: u32, val: u32) {
    if val == 0 {
        asm.str_u(Reg64::Xzr, REG_CTX, off, MemWidth::B4);
    } else {
        asm.mov_imm32(SCR_A.as_w(), val);
        asm.str_u(SCR_A, REG_CTX, off, MemWidth::B4);
    }
}

pub(crate) fn emit_cmp_u64(asm: &mut A64Asm, lhs: Reg64, rhs: u64, scratch: Reg64) {
    if fits_imm12(rhs) {
        asm.cmp_imm(lhs, rhs as u16);
    } else {
        asm.mov_imm64(scratch, rhs);
        asm.cmp(lhs, scratch);
    }
}

pub(crate) fn emit_commit_counts(asm: &mut A64Asm, retired: u32, pinned_active: bool) {
    if retired == 0 {
        return;
    }
    let delta = u64::from(retired);
    if !pinned_active {
        asm.ldr_u(SCR_A, REG_CTX, ctx_off::INSNS_EXECUTED as u32, MemWidth::B8);
        if fits_imm12(delta) {
            asm.add_imm(SCR_A, SCR_A, retired as u16, false);
        } else {
            asm.mov_imm64(SCR_B, delta);
            asm.add(SCR_A, SCR_A, SCR_B);
        }
        asm.str_u(SCR_A, REG_CTX, ctx_off::INSNS_EXECUTED as u32, MemWidth::B8);
    }

    asm.ldr_u(SCR_A, REG_CTX, ctx_off::ICOUNT_BUDGET as u32, MemWidth::B8);
    if fits_imm12(delta) {
        asm.sub_imm(SCR_A, SCR_A, retired as u16, false);
    } else {
        asm.mov_imm64(SCR_B, delta);
        asm.sub(SCR_A, SCR_A, SCR_B);
    }
    asm.str_u(SCR_A, REG_CTX, ctx_off::ICOUNT_BUDGET as u32, MemWidth::B8);
}

pub(crate) fn emit_store_ctx_pc(asm: &mut A64Asm, pc: u64) {
    asm.mov_imm64(SCR_A, pc);
    asm.str_u(SCR_A, REG_CTX, ctx_off::NEXT_PC as u32, MemWidth::B8);
}

pub(crate) fn emit_call_helper(asm: &mut A64Asm, helper_byte_off: u32) {
    asm.ldr_u(SCR_A, REG_CTX, ctx_off::HELPER_TABLE as u32, MemWidth::B8);
    asm.ldr_u(SCR_A, SCR_A, helper_byte_off, MemWidth::B8);
    asm.blr(SCR_A);
}

pub(crate) fn emit_check_store_status(asm: &mut A64Asm, fault_lbl: Label) {
    let ok_lbl = asm.new_label();
    asm.cbz_w(Reg64::X0.as_w(), ok_lbl);
    asm.zext(SCR_A, Reg64::X0, MemWidth::B4);
    asm.cmp_imm(SCR_A, STORE_STATUS_SMC as u16);
    asm.b_cond(Cond::Ne, fault_lbl);
    asm.movz(REG_SMC, SMC_FLAG_SET, 0);
    asm.bind(ok_lbl);
}

pub(crate) fn emit_restore_undo(
    asm: &mut A64Asm,
    undo_slots: &[UndoSlot],
    saved_pairs_bytes: i32,
    pin: A64PinCtx,
    pc: u64,
) -> Result<(), JitError> {
    for (u_idx, slot) in undo_slots.iter().enumerate().rev() {
        let stack_off = (saved_pairs_bytes as u32) + (u_idx as u32) * UNDO_SLOT_BYTES;
        asm.ldr_u(SCR_B, Reg64::Sp, stack_off, MemWidth::B8);
        store_dest(
            asm,
            OptDest::Reg {
                offset: slot.reg_offset,
                size: slot.size,
            },
            SCR_B,
            pin,
            pc,
        )?;
    }
    Ok(())
}
