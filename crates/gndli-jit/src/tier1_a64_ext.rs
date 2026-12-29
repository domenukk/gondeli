// SPDX-License-Identifier: MIT OR Apache-2.0
//! Helper emitters for `tier1_a64`: scalar ALU lowering, SWAR `PopCount`, guarded `DivRem`,
//! inline TLB-accelerated `LoadRam`/`StoreRam`, and indirect branch exits (`BranchInd` /
//! `ArmBranchInd`).

#![forbid(unsafe_code)]

use gndli_sleigh::PcodeOp;

use crate::a64_asm::{A64Asm, Cond, Label, MemWidth, Reg64, fits_imm12};
use crate::abi::{
    GUEST_PAGE_SIZE, GUEST_PAGE_TAG_MASK, JitExitReason, ctx_off, helper_off, tlb_off,
};
use crate::error::JitError;
use crate::pcode_opt::{OptDest, OptOperand, width_mask};
use crate::tier1_a64::{
    REG_CTX, REG_SMC, SCR_A, SCR_B, SCR_C, SCR_D, SCR_E, emit_call_helper, emit_check_store_status,
    emit_commit_counts, emit_store_ctx_pc, emit_store_ctx_u32, load_operand, require_width,
    store_dest,
};

const BITS_PER_BYTE: u32 = 8;
const BITS_U64: u32 = 64;
const MAX_SHIFT_U64: u8 = 63;
const GUEST_PAGE_SHIFT: u8 = 12;
const GUEST_PAGE_OFF_IMMS: u8 = 11;
const TLB_ENTRY_SHIFT: u8 = 4;
const BYTE_WIDTH_4: u8 = 4;
const BYTE_WIDTH_8: u8 = 8;

// 64-bit pure-integer SWAR popcount constants (avoids touching FP/NEON registers).
const SWAR_M1: u64 = 0x5555_5555_5555_5555;
const SWAR_M2: u64 = 0x3333_3333_3333_3333;
const SWAR_M4: u64 = 0x0F0F_0F0F_0F0F_0F0F;
const SWAR_H01: u64 = 0x0101_0101_0101_0101;
const SWAR_SHIFT_1: u8 = 1;
const SWAR_SHIFT_2: u8 = 2;
const SWAR_SHIFT_4: u8 = 4;
const SWAR_SHIFT_FINAL: u8 = 56;

/// Context parameters shared by [`emit_branch_ind`] and [`emit_arm_branch_ind`].
pub(crate) struct DynExitCtx {
    pub(crate) addr_mask: u64,
    pub(crate) entry_ctx_w0: u32,
    pub(crate) next_ctx_w0: u32,
    pub(crate) retired_after: u32,
    pub(crate) smc_exit_lbl: Label,
    pub(crate) epilogue_lbl: Label,
    pub(crate) check_smc: bool,
}

/// Emits a guarded indirect branch (`BranchInd`) returning `NextBlock` cleanly to the dispatcher.
pub(crate) fn emit_branch_ind(
    asm: &mut A64Asm,
    target: OptOperand,
    ctx: DynExitCtx,
    pc: u64,
) -> Result<(), JitError> {
    load_operand(asm, SCR_A, target, pc)?;
    if ctx.addr_mask != u64::MAX {
        asm.mov_imm64(SCR_B, ctx.addr_mask);
        asm.and(SCR_A, SCR_A, SCR_B);
    }
    asm.str_u(SCR_A, REG_CTX, ctx_off::NEXT_PC as u32, MemWidth::B8);
    emit_commit_counts(asm, ctx.retired_after);
    emit_store_ctx_u32(asm, ctx_off::NEXT_CTX_W0 as u32, ctx.next_ctx_w0);
    emit_finish_indirect_exit(asm, ctx.check_smc, ctx.smc_exit_lbl, ctx.epilogue_lbl);
    Ok(())
}

/// Emits ARM/Thumb interworking `ArmBranchInd`, clearing bit 0 of `target` and updating `TMode`
/// from `tmode != 0`.
pub(crate) fn emit_arm_branch_ind(
    asm: &mut A64Asm,
    target: OptOperand,
    tmode: OptOperand,
    tmode_bit: u32,
    ctx: DynExitCtx,
    pc: u64,
) -> Result<(), JitError> {
    load_operand(asm, SCR_A, target, pc)?;
    asm.mov_imm64(SCR_B, ctx.addr_mask & !1u64);
    asm.and(SCR_A, SCR_A, SCR_B);
    asm.str_u(SCR_A, REG_CTX, ctx_off::NEXT_PC as u32, MemWidth::B8);
    load_operand(asm, SCR_C, tmode, pc)?;
    emit_commit_counts(asm, ctx.retired_after);

    let cleared = ctx.entry_ctx_w0 & !tmode_bit;
    let set = ctx.entry_ctx_w0 | tmode_bit;
    asm.mov_imm32(SCR_A.as_w(), cleared);
    asm.mov_imm32(SCR_B.as_w(), set);
    asm.cmp_imm(SCR_C, 0);
    asm.csel(SCR_A, SCR_B, SCR_A, Cond::Ne);
    asm.str_u(SCR_A, REG_CTX, ctx_off::NEXT_CTX_W0 as u32, MemWidth::B4);
    emit_finish_indirect_exit(asm, ctx.check_smc, ctx.smc_exit_lbl, ctx.epilogue_lbl);
    Ok(())
}

fn emit_finish_indirect_exit(
    asm: &mut A64Asm,
    check_smc: bool,
    smc_exit_lbl: Label,
    epilogue_lbl: Label,
) {
    if check_smc {
        asm.cbnz_w(REG_SMC.as_w(), smc_exit_lbl);
    }
    asm.str_u(
        Reg64::Xzr,
        REG_CTX,
        ctx_off::EXIT_REASON as u32,
        MemWidth::B4,
    );
    asm.movz_w(Reg64::X0.as_w(), JitExitReason::NextBlock as u16, 0);
    asm.b(epilogue_lbl);
}

/// Probes the direct-mapped inline TLB at `tlb_ctx_off` for `addr_reg`.
///
/// On a hit, writes `host_addr = addr_reg + entry.addend` into `SCR_C`. On a miss or null table,
/// branches to `slow_lbl` without modifying `addr_reg` or any `x0..=x7` register.
fn emit_probe_tlb(
    asm: &mut A64Asm,
    addr_reg: Reg64,
    tlb_ctx_off: u32,
    access_bytes: u8,
    slow_lbl: Label,
) {
    if access_bytes > 1 {
        asm.ubfm(SCR_D, addr_reg, 0, GUEST_PAGE_OFF_IMMS);
        let max_off = (GUEST_PAGE_SIZE - u64::from(access_bytes)) as u16;
        asm.cmp_imm(SCR_D, max_off);
        asm.b_cond(Cond::Hi, slow_lbl);
    }
    asm.ldr_u(SCR_C, REG_CTX, tlb_ctx_off, MemWidth::B8);
    asm.cbz(SCR_C, slow_lbl);
    asm.lsr_imm(SCR_D, addr_reg, GUEST_PAGE_SHIFT);
    asm.ldr_u(SCR_E, REG_CTX, ctx_off::TLB_MASK as u32, MemWidth::B8);
    asm.and(SCR_D, SCR_D, SCR_E);
    asm.lsl_imm(SCR_D, SCR_D, TLB_ENTRY_SHIFT);
    asm.add(SCR_C, SCR_C, SCR_D);
    asm.mov_imm64(SCR_E, GUEST_PAGE_TAG_MASK);
    asm.and(SCR_D, addr_reg, SCR_E);
    asm.ldr_u(SCR_E, SCR_C, tlb_off::TAG as u32, MemWidth::B8);
    asm.cmp(SCR_E, SCR_D);
    asm.b_cond(Cond::Ne, slow_lbl);
    asm.ldr_u(SCR_C, SCR_C, tlb_off::ADDEND as u32, MemWidth::B8);
    asm.add(SCR_C, SCR_C, addr_reg);
}

/// Emits a default-RAM load with inline read-TLB fast path and `JitHelpers::mem_load` fallback.
pub(crate) fn emit_load_ram(
    asm: &mut A64Asm,
    dst: OptDest,
    addr: OptOperand,
    fault_lbl: Label,
    pc: u64,
) -> Result<(), JitError> {
    let size = dst.size();
    let width = require_width(size, pc)?;
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();

    // `x1` holds `guest_addr` (AAPCS64 arg 1 for `mem_load(ctx, addr, size)`).
    load_operand(asm, Reg64::X1, addr, pc)?;
    emit_probe_tlb(asm, Reg64::X1, ctx_off::TLB_READ as u32, size, slow_lbl);
    asm.ldr_u(SCR_A, SCR_C, 0, width);
    asm.b(done_lbl);

    asm.bind(slow_lbl);
    asm.mov(Reg64::X0, REG_CTX);
    asm.mov_imm32(Reg64::X2.as_w(), u32::from(size));
    emit_store_ctx_pc(asm, pc);
    emit_call_helper(asm, helper_off::MEM_LOAD as u32);
    asm.ldr_u(SCR_B, REG_CTX, ctx_off::EXIT_REASON as u32, MemWidth::B4);
    asm.cbnz_w(SCR_B.as_w(), fault_lbl);
    asm.zext(SCR_A, Reg64::X0, width);

    asm.bind(done_lbl);
    store_dest(asm, dst, SCR_A, pc)
}

/// Emits a default-RAM store with inline write-TLB fast path and `JitHelpers::mem_store` fallback.
pub(crate) fn emit_store_ram(
    asm: &mut A64Asm,
    addr: OptOperand,
    val: OptOperand,
    fault_lbl: Label,
    pc: u64,
) -> Result<(), JitError> {
    let size = val.size();
    let width = require_width(size, pc)?;
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();

    // `x1` = `guest_addr`, `x2` = `value` (AAPCS64 args 1 & 2 for `mem_store`).
    load_operand(asm, Reg64::X1, addr, pc)?;
    load_operand(asm, Reg64::X2, val, pc)?;
    emit_probe_tlb(asm, Reg64::X1, ctx_off::TLB_WRITE as u32, size, slow_lbl);
    asm.str_u(Reg64::X2, SCR_C, 0, width);
    asm.b(done_lbl);

    asm.bind(slow_lbl);
    asm.mov(Reg64::X0, REG_CTX);
    asm.mov_imm32(Reg64::X3.as_w(), u32::from(size));
    emit_store_ctx_pc(asm, pc);
    emit_call_helper(asm, helper_off::MEM_STORE as u32);
    emit_check_store_status(asm, fault_lbl);

    asm.bind(done_lbl);
    Ok(())
}

/// Emits guarded integer division or remainder (`IntDiv`, `IntSDiv`, `IntRem`, `IntSRem`),
/// bailing out to `bail_lbl` on divisor zero or signed `INT_MIN / -1`.
pub(crate) fn emit_div_rem(
    asm: &mut A64Asm,
    op: PcodeOp,
    dst: OptDest,
    lhs: OptOperand,
    rhs: OptOperand,
    bail_lbl: Label,
    pc: u64,
) -> Result<(), JitError> {
    let dst_w = require_width(dst.size(), pc)?;
    let lhs_w = require_width(lhs.size(), pc)?;
    let rhs_w = require_width(rhs.size(), pc)?;
    load_operand(asm, SCR_A, lhs, pc)?;
    load_operand(asm, SCR_B, rhs, pc)?;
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
    store_dest(asm, dst, SCR_A, pc)
}

/// Evaluates a scalar P-Code ALU op, leaving its zero-extended result in `SCR_A`.
pub(crate) fn emit_alu(
    asm: &mut A64Asm,
    op: PcodeOp,
    dst_size: u8,
    lhs: OptOperand,
    rhs: Option<OptOperand>,
    pc: u64,
) -> Result<(), JitError> {
    let dst_w = require_width(dst_size, pc)?;
    let lsize = lhs.size();
    let lhs_w = require_width(lsize, pc)?;
    let lbits = u32::from(lsize) * BITS_PER_BYTE;

    match op {
        PcodeOp::Copy | PcodeOp::IntZExt => {
            load_operand(asm, SCR_A, lhs, pc)?;
            asm.zext(SCR_A, SCR_A, dst_w);
            return Ok(());
        }
        PcodeOp::IntSExt => {
            load_operand(asm, SCR_A, lhs, pc)?;
            asm.sext(SCR_A, SCR_A, lhs_w);
            asm.zext(SCR_A, SCR_A, dst_w);
            return Ok(());
        }
        PcodeOp::Int2Comp => {
            load_operand(asm, SCR_A, lhs, pc)?;
            asm.neg(SCR_A, SCR_A);
            asm.zext(SCR_A, SCR_A, dst_w);
            return Ok(());
        }
        PcodeOp::IntNegate => {
            load_operand(asm, SCR_A, lhs, pc)?;
            asm.mvn(SCR_A, SCR_A);
            asm.zext(SCR_A, SCR_A, dst_w);
            return Ok(());
        }
        PcodeOp::BoolNegate => {
            load_operand(asm, SCR_A, lhs, pc)?;
            asm.cmp_imm(SCR_A, 0);
            asm.cset(SCR_A, Cond::Eq);
            return Ok(());
        }
        PcodeOp::PopCount => {
            load_operand(asm, SCR_A, lhs, pc)?;
            emit_popcount_swar(asm);
            asm.zext(SCR_A, SCR_A, dst_w);
            return Ok(());
        }
        PcodeOp::LzCount => {
            load_operand(asm, SCR_A, lhs, pc)?;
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
    load_operand(asm, SCR_A, lhs, pc)?;
    if let OptOperand::Const { value, size } = rhs_op
        && try_emit_alu_const_rhs(asm, op, dst_w, lhs_w, lsize, value, size)
    {
        return Ok(());
    }
    load_operand(asm, SCR_B, rhs_op, pc)?;
    emit_alu_rr(asm, op, dst_w, lhs_w, rhs_w, lsize, rsize);
    Ok(())
}

fn emit_popcount_swar(asm: &mut A64Asm) {
    asm.lsr_imm(SCR_B, SCR_A, SWAR_SHIFT_1);
    asm.mov_imm64(SCR_C, SWAR_M1);
    asm.and(SCR_B, SCR_B, SCR_C);
    asm.sub(SCR_A, SCR_A, SCR_B);

    asm.mov_imm64(SCR_C, SWAR_M2);
    asm.and(SCR_B, SCR_A, SCR_C);
    asm.lsr_imm(SCR_A, SCR_A, SWAR_SHIFT_2);
    asm.and(SCR_A, SCR_A, SCR_C);
    asm.add(SCR_A, SCR_B, SCR_A);

    asm.lsr_imm(SCR_B, SCR_A, SWAR_SHIFT_4);
    asm.add(SCR_A, SCR_A, SCR_B);
    asm.mov_imm64(SCR_C, SWAR_M4);
    asm.and(SCR_A, SCR_A, SCR_C);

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
            asm.mov_imm64(SCR_D, 1u64 << (lbits - 1));
            asm.tst(SCR_A, SCR_D);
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
            asm.mov_imm64(SCR_D, 1u64 << (lbits - 1));
            asm.tst(SCR_A, SCR_D);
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
