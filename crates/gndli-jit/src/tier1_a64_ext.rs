// SPDX-License-Identifier: MIT OR Apache-2.0
//! Helper emitters for `tier1_a64`: scalar ALU lowering (including AArch64 logical bitmask
//! immediates), SWAR `PopCount`, guarded `DivRem`/`Div128`, inline TLB-accelerated scalar and
//! wide memory ops (`LoadRam`, `StoreRam`, `LoadRamPair`, `StoreRamPair`, `StoreRamQuad`,
//! `StoreRamSpan`, `ZeroCacheLine`), and 2-way inline IBTC indirect branches (`BranchInd` /
//! `ArmBranchInd`).

#![forbid(unsafe_code)]

use core::mem::{offset_of, size_of};

use gndli_sleigh::PcodeOp;

use crate::a64_asm::{A64Asm, Cond, Label, MemWidth, Reg64, fits_imm12};
use crate::abi::{
    GUEST_PAGE_SIZE, GUEST_PAGE_TAG_MASK, JitExitReason, ShadowJitFrame, ctx_off, helper_off,
    tlb_off,
};
use crate::error::JitError;
use crate::pcode_opt::{OptDest, OptOperand, width_mask};
use crate::tier1_a64::{
    REG_CTX, REG_SMC, REG_UNIQUE, SCR_A, SCR_B, SCR_C, SCR_D, SCR_E, emit_call_helper,
    emit_check_store_status, emit_cmp_u64, emit_commit_counts, emit_load_off, emit_restore_frame,
    emit_store_ctx_pc, emit_store_ctx_u32, emit_store_off, load_operand, require_width, store_dest,
};
use crate::tier2_ibtc::{IBTC_HASH_SHIFT, IBTC_MASK, IBTC_WAYS, IbtcEntry};

const BITS_PER_BYTE: u32 = 8;
const BITS_U64: u32 = 64;
const MAX_SHIFT_U64: u8 = 63;
const GUEST_PAGE_SHIFT: u8 = 12;
const GUEST_PAGE_OFF_IMMS: u8 = 11;
const TLB_ENTRY_SHIFT: u8 = 4;
const BYTE_WIDTH_4: u8 = 4;
const BYTE_WIDTH_8: u8 = 8;

const FRAME_STORE_PAIR_OFF: u32 = offset_of!(ShadowJitFrame, store_pair) as u32;
const FRAME_ZERO_CACHE_LINE_OFF: u32 = offset_of!(ShadowJitFrame, zero_cache_line) as u32;
const FRAME_LOAD_PAIR_OFF: u32 = offset_of!(ShadowJitFrame, load_pair) as u32;
const FRAME_STORE_QUAD_OFF: u32 = offset_of!(ShadowJitFrame, store_quad) as u32;
const FRAME_STORE_SPAN_OFF: u32 = offset_of!(ShadowJitFrame, store_span) as u32;
const FRAME_UDIV128_OFF: u32 = offset_of!(ShadowJitFrame, udiv128) as u32;
const FRAME_SDIV128_OFF: u32 = offset_of!(ShadowJitFrame, sdiv128) as u32;
const FRAME_PAIR_HI_OFF: u32 = offset_of!(ShadowJitFrame, pair_hi) as u32;
const FRAME_T1_IBTC_PTR_OFF: u32 = offset_of!(ShadowJitFrame, t1_ibtc_ptr) as u32;
const FRAME_IBTC_CTX_W0_OFF: u32 = offset_of!(ShadowJitFrame, ibtc_ctx_w0) as u32;
const IBTC_SET_SHIFT: u8 = (size_of::<IbtcEntry>() * IBTC_WAYS).trailing_zeros() as u8;
const IBTC_WAY1_BYTE_OFF: i32 = size_of::<IbtcEntry>() as i32;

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
    pub(crate) next_ctx_w0: u32,
    pub(crate) retired_after: u32,
    pub(crate) frame_bytes: i32,
    pub(crate) smc_exit_lbl: Label,
    pub(crate) epilogue_lbl: Label,
    pub(crate) check_smc: bool,
}

#[inline]
fn emit_and_const(asm: &mut A64Asm, dst: Reg64, src: Reg64, mask: u64, scratch: Reg64) {
    if !asm.try_and_imm(dst, src, mask) {
        asm.mov_imm64(scratch, mask);
        asm.and(dst, src, scratch);
    }
}

#[inline]
fn emit_call_frame_helper(asm: &mut A64Asm, frame_byte_off: u32) {
    asm.ldr_u(SCR_A, REG_CTX, frame_byte_off, MemWidth::B8);
    asm.blr(SCR_A);
}

/// Emits a guarded indirect branch (`BranchInd`) with inline 2-way IBTC tail-jump.
pub(crate) fn emit_branch_ind(
    asm: &mut A64Asm,
    target: OptOperand,
    ctx: DynExitCtx,
    pc: u64,
) -> Result<(), JitError> {
    load_operand(asm, Reg64::X1, target, pc)?;
    if ctx.addr_mask != u64::MAX {
        emit_and_const(asm, Reg64::X1, Reg64::X1, ctx.addr_mask, SCR_B);
    }
    asm.str_u(Reg64::X1, REG_CTX, ctx_off::NEXT_PC as u32, MemWidth::B8);
    emit_commit_counts(asm, ctx.retired_after);
    emit_store_ctx_u32(asm, ctx_off::NEXT_CTX_W0 as u32, ctx.next_ctx_w0);
    emit_ibtc_or_exit(
        asm,
        Reg64::X1,
        Some(ctx.next_ctx_w0),
        ctx.frame_bytes,
        ctx.check_smc,
        (ctx.smc_exit_lbl, ctx.epilogue_lbl),
    );
    Ok(())
}

/// Emits ARM/Thumb interworking `ArmBranchInd`, clearing bit 0 of `target` and any transient
/// `IT` state (via `ctx.next_ctx_w0`), updating `TMode` from `tmode != 0`, and tail-jumping via
/// inline 2-way IBTC when staying in `ctx.next_ctx_w0`.
pub(crate) fn emit_arm_branch_ind(
    asm: &mut A64Asm,
    target: OptOperand,
    tmode: OptOperand,
    tmode_bit: u32,
    ctx: DynExitCtx,
    pc: u64,
) -> Result<(), JitError> {
    let flip_lbl = asm.new_label();
    load_operand(asm, Reg64::X1, target, pc)?;
    emit_and_const(asm, Reg64::X1, Reg64::X1, ctx.addr_mask & !1u64, SCR_B);
    asm.str_u(Reg64::X1, REG_CTX, ctx_off::NEXT_PC as u32, MemWidth::B8);
    load_operand(asm, SCR_C, tmode, pc)?;
    emit_commit_counts(asm, ctx.retired_after);

    let base_thumb = (ctx.next_ctx_w0 & tmode_bit) != 0;
    if base_thumb {
        asm.cbz(SCR_C, flip_lbl);
    } else {
        asm.cbnz(SCR_C, flip_lbl);
    }
    emit_store_ctx_u32(asm, ctx_off::NEXT_CTX_W0 as u32, ctx.next_ctx_w0);
    emit_ibtc_or_exit(
        asm,
        Reg64::X1,
        Some(ctx.next_ctx_w0),
        ctx.frame_bytes,
        ctx.check_smc,
        (ctx.smc_exit_lbl, ctx.epilogue_lbl),
    );

    asm.bind(flip_lbl);
    emit_store_ctx_u32(
        asm,
        ctx_off::NEXT_CTX_W0 as u32,
        ctx.next_ctx_w0 ^ tmode_bit,
    );
    emit_ibtc_or_exit(
        asm,
        Reg64::X1,
        None,
        ctx.frame_bytes,
        ctx.check_smc,
        (ctx.smc_exit_lbl, ctx.epilogue_lbl),
    );
    Ok(())
}

/// Emits 2-way inline IBTC lookup + tail-jump (`BR SCR_E`) or `NextBlock` / `BudgetExhausted` exit.
///
/// Expects `pc_reg` (distinct from `SCR_B..=SCR_E` and `X0`) to hold the masked destination PC.
fn emit_ibtc_or_exit(
    asm: &mut A64Asm,
    pc_reg: Reg64,
    ibtc_ctx_w0: Option<u32>,
    frame_bytes: i32,
    check_smc: bool,
    exits: (Label, Label),
) {
    let (smc_exit_lbl, epilogue_lbl) = exits;
    if check_smc {
        asm.cbnz_w(REG_SMC.as_w(), smc_exit_lbl);
    }
    if let Some(want_ctx_w0) = ibtc_ctx_w0 {
        let miss_lbl = asm.new_label();
        let hit_lbl = asm.new_label();
        let budget_zero_lbl = asm.new_label();

        asm.ldr_u(SCR_B, REG_CTX, ctx_off::ICOUNT_BUDGET as u32, MemWidth::B8);
        asm.cbz(SCR_B, budget_zero_lbl);
        asm.ldr_u(SCR_B, REG_CTX, FRAME_IBTC_CTX_W0_OFF, MemWidth::B4);
        emit_cmp_u64(asm, SCR_B, u64::from(want_ctx_w0), SCR_C);
        asm.b_cond(Cond::Ne, miss_lbl);
        asm.ldr_u(SCR_C, REG_CTX, FRAME_T1_IBTC_PTR_OFF, MemWidth::B8);
        asm.cbz(SCR_C, miss_lbl);

        // set_off = (((pc >> IBTC_HASH_SHIFT) ^ pc) & IBTC_MASK) << IBTC_SET_SHIFT
        asm.lsr_imm(SCR_B, pc_reg, IBTC_HASH_SHIFT);
        asm.eor(SCR_B, SCR_B, pc_reg);
        emit_and_const(asm, SCR_B, SCR_B, IBTC_MASK, SCR_D);
        asm.lsl_imm(SCR_B, SCR_B, IBTC_SET_SHIFT);
        asm.add(SCR_C, SCR_C, SCR_B);

        // Way 0
        asm.ldp(SCR_D, SCR_E, SCR_C, 0);
        asm.cmp(SCR_D, pc_reg);
        asm.b_cond(Cond::Eq, hit_lbl);

        // Way 1
        asm.ldp(SCR_D, SCR_E, SCR_C, IBTC_WAY1_BYTE_OFF);
        asm.cmp(SCR_D, pc_reg);
        asm.b_cond(Cond::Ne, miss_lbl);

        asm.bind(hit_lbl);
        asm.cbz(SCR_E, miss_lbl);
        asm.mov(Reg64::X0, REG_CTX);
        emit_restore_frame(asm, frame_bytes);
        asm.br(SCR_E);

        asm.bind(budget_zero_lbl);
        asm.movz_w(Reg64::X0.as_w(), JitExitReason::BudgetExhausted as u16, 0);
        asm.str_u(
            Reg64::X0,
            REG_CTX,
            ctx_off::EXIT_REASON as u32,
            MemWidth::B4,
        );
        asm.b(epilogue_lbl);

        asm.bind(miss_lbl);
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
    emit_and_const(asm, SCR_D, addr_reg, GUEST_PAGE_TAG_MASK, SCR_E);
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

/// Emits an atomic 16-byte ascending RAM load (`ldp`) with `ShadowJitFrame::load_pair` fallback.
pub(crate) fn emit_load_ram_pair(
    asm: &mut A64Asm,
    dests: (OptDest, OptDest),
    addr: OptOperand,
    fault_lbl: Label,
    pc: u64,
) -> Result<(), JitError> {
    let (dst_lo, dst_hi) = dests;
    let w_lo = require_width(dst_lo.size(), pc)?;
    let w_hi = require_width(dst_hi.size(), pc)?;
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();

    load_operand(asm, Reg64::X1, addr, pc)?;
    emit_probe_tlb(asm, Reg64::X1, ctx_off::TLB_READ as u32, 16, slow_lbl);
    asm.ldp(SCR_A, SCR_B, SCR_C, 0);
    asm.b(done_lbl);

    asm.bind(slow_lbl);
    asm.mov(Reg64::X0, REG_CTX);
    emit_store_ctx_pc(asm, pc);
    emit_call_frame_helper(asm, FRAME_LOAD_PAIR_OFF);
    asm.ldr_u(SCR_C, REG_CTX, ctx_off::EXIT_REASON as u32, MemWidth::B4);
    asm.cbnz_w(SCR_C.as_w(), fault_lbl);
    asm.mov(SCR_A, Reg64::X0);
    asm.ldr_u(SCR_B, REG_CTX, FRAME_PAIR_HI_OFF, MemWidth::B8);

    asm.bind(done_lbl);
    asm.zext(SCR_A, SCR_A, w_lo);
    asm.zext(SCR_B, SCR_B, w_hi);
    store_dest(asm, dst_lo, SCR_A, pc)?;
    store_dest(asm, dst_hi, SCR_B, pc)
}

/// Emits an atomic 16-byte ascending RAM store (`stp`) with `ShadowJitFrame::store_pair` fallback.
pub(crate) fn emit_store_ram_pair(
    asm: &mut A64Asm,
    addr: OptOperand,
    vals: (OptOperand, OptOperand),
    fault_lbl: Label,
    pc: u64,
) -> Result<(), JitError> {
    let (lo, hi) = vals;
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();

    load_operand(asm, Reg64::X1, addr, pc)?;
    load_operand(asm, Reg64::X2, lo, pc)?;
    load_operand(asm, Reg64::X3, hi, pc)?;
    emit_probe_tlb(asm, Reg64::X1, ctx_off::TLB_WRITE as u32, 16, slow_lbl);
    asm.stp(Reg64::X2, Reg64::X3, SCR_C, 0);
    asm.b(done_lbl);

    asm.bind(slow_lbl);
    asm.mov(Reg64::X0, REG_CTX);
    emit_store_ctx_pc(asm, pc);
    emit_call_frame_helper(asm, FRAME_STORE_PAIR_OFF);
    emit_check_store_status(asm, fault_lbl);

    asm.bind(done_lbl);
    Ok(())
}

/// Emits an atomic 32-byte ascending RAM store (`2x stp`) with `ShadowJitFrame::store_quad`.
pub(crate) fn emit_store_ram_quad(
    asm: &mut A64Asm,
    addr: OptOperand,
    words: [OptOperand; 4],
    fault_lbl: Label,
    pc: u64,
) -> Result<(), JitError> {
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();

    load_operand(asm, Reg64::X1, addr, pc)?;
    load_operand(asm, Reg64::X2, words[0], pc)?;
    load_operand(asm, Reg64::X3, words[1], pc)?;
    load_operand(asm, Reg64::X4, words[2], pc)?;
    load_operand(asm, Reg64::X5, words[3], pc)?;
    emit_probe_tlb(asm, Reg64::X1, ctx_off::TLB_WRITE as u32, 32, slow_lbl);
    asm.stp(Reg64::X2, Reg64::X3, SCR_C, 0);
    asm.stp(Reg64::X4, Reg64::X5, SCR_C, 16);
    asm.b(done_lbl);

    asm.bind(slow_lbl);
    asm.mov(Reg64::X0, REG_CTX);
    emit_store_ctx_pc(asm, pc);
    emit_call_frame_helper(asm, FRAME_STORE_QUAD_OFF);
    emit_check_store_status(asm, fault_lbl);

    asm.bind(done_lbl);
    Ok(())
}

/// Emits an atomic contiguous `1..=64`-byte store from `unique[src_unique..src_unique+byte_len]`.
pub(crate) fn emit_store_ram_span(
    asm: &mut A64Asm,
    addr: OptOperand,
    src_unique: u32,
    byte_len: u8,
    fault_lbl: Label,
    pc: u64,
) -> Result<(), JitError> {
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();

    load_operand(asm, Reg64::X1, addr, pc)?;
    emit_probe_tlb(
        asm,
        Reg64::X1,
        ctx_off::TLB_WRITE as u32,
        byte_len,
        slow_lbl,
    );
    let mut cursor = 0u32;
    let total = u32::from(byte_len);
    while cursor < total {
        let rem = total - cursor;
        let width = if rem >= 8 {
            MemWidth::B8
        } else if rem >= 4 {
            MemWidth::B4
        } else if rem >= 2 {
            MemWidth::B2
        } else {
            MemWidth::B1
        };
        emit_load_off(asm, SCR_A, REG_UNIQUE, src_unique + cursor, width);
        emit_store_off(asm, SCR_A, SCR_C, cursor, width);
        cursor += width.bytes();
    }
    asm.b(done_lbl);

    asm.bind(slow_lbl);
    asm.mov(Reg64::X0, REG_CTX);
    asm.mov_imm32(Reg64::X2.as_w(), src_unique);
    asm.mov_imm32(Reg64::X3.as_w(), u32::from(byte_len));
    emit_store_ctx_pc(asm, pc);
    emit_call_frame_helper(asm, FRAME_STORE_SPAN_OFF);
    emit_check_store_status(asm, fault_lbl);

    asm.bind(done_lbl);
    Ok(())
}

/// Emits an atomic 64-byte-aligned zero fill (`4x stp xzr, xzr`) for `DC_ZVA`.
pub(crate) fn emit_zero_cache_line(
    asm: &mut A64Asm,
    addr: OptOperand,
    fault_lbl: Label,
    pc: u64,
) -> Result<(), JitError> {
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();

    load_operand(asm, Reg64::X1, addr, pc)?;
    emit_and_const(asm, Reg64::X1, Reg64::X1, !63u64, SCR_B);
    // 64-byte-aligned address never crosses a 4 KiB page boundary; skip page-offset check.
    emit_probe_tlb(asm, Reg64::X1, ctx_off::TLB_WRITE as u32, 1, slow_lbl);
    for off in [0, 16, 32, 48] {
        asm.stp(Reg64::Xzr, Reg64::Xzr, SCR_C, off);
    }
    asm.b(done_lbl);

    asm.bind(slow_lbl);
    asm.mov(Reg64::X0, REG_CTX);
    emit_store_ctx_pc(asm, pc);
    emit_call_frame_helper(asm, FRAME_ZERO_CACHE_LINE_OFF);
    emit_check_store_status(asm, fault_lbl);

    asm.bind(done_lbl);
    Ok(())
}

/// Emits guarded 128-by-64 division (`UDiv128` / `SDiv128`) via `ShadowJitFrame::{u,s}div128`.
pub(crate) fn emit_div128(
    asm: &mut A64Asm,
    signed: bool,
    dests: (OptDest, OptDest),
    args: (OptOperand, OptOperand, OptOperand),
    fault_lbl: Label,
    pc: u64,
) -> Result<(), JitError> {
    let (dst_q, dst_r) = dests;
    let (lo, hi, div) = args;
    let w_q = require_width(dst_q.size(), pc)?;
    let w_r = require_width(dst_r.size(), pc)?;

    load_operand(asm, Reg64::X1, lo, pc)?;
    load_operand(asm, Reg64::X2, hi, pc)?;
    load_operand(asm, Reg64::X3, div, pc)?;
    asm.mov(Reg64::X0, REG_CTX);
    emit_store_ctx_pc(asm, pc);
    let helper_off = if signed {
        FRAME_SDIV128_OFF
    } else {
        FRAME_UDIV128_OFF
    };
    emit_call_frame_helper(asm, helper_off);
    asm.ldr_u(SCR_C, REG_CTX, ctx_off::EXIT_REASON as u32, MemWidth::B4);
    asm.cbnz_w(SCR_C.as_w(), fault_lbl);
    asm.zext(SCR_A, Reg64::X0, w_q);
    asm.ldr_u(SCR_B, REG_CTX, FRAME_PAIR_HI_OFF, MemWidth::B8);
    asm.zext(SCR_B, SCR_B, w_r);
    store_dest(asm, dst_q, SCR_A, pc)?;
    store_dest(asm, dst_r, SCR_B, pc)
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
