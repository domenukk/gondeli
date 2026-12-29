// SPDX-License-Identifier: MIT OR Apache-2.0
//! Tier-1 `x86_64` emission helpers for contiguous multi-store spans (`StoreRamSpan`), inline
//! IBTC indirect-branch dispatch, and ARM/Thumb interworking (`ArmBranchInd`).

#![cfg(all(
    feature = "cit-runtime",
    target_arch = "x86_64",
    not(target_family = "wasm")
))]

use gndli_sleigh::PcodeOp;

use crate::abi::{
    GUEST_PAGE_OFFSET_MASK, GUEST_PAGE_SIZE, JitExitReason, ctx_off, shadow_frame_off,
};
use crate::pcode_opt::{OptOperand, width_mask};
use crate::tier1_x86::{
    FRAME_BYTES, SMC_PENDING_OFF, emit_check_store_status, emit_commit_counts,
    emit_probe_write_tlb_rsi, emit_store_next_pc, load_operand,
};
use crate::tier2_ibtc::{
    IBTC_ENTRY_PTR_OFF, IBTC_HASH_SHIFT, IBTC_MASK, IBTC_SET_SHIFT, IBTC_WAY1_PC_OFF,
    IBTC_WAY1_PTR_OFF,
};
use crate::x86_asm::{Cc, Label, Reg, X64Asm};

/// Emits an atomic contiguous `1..=64`-byte store from `unique[src_unique..src_unique+byte_len]`.
///
/// In-page hits write directly via the write TLB; TLB misses and cross-page spans call
/// `ShadowJitFrame::store_span`.
pub(crate) fn emit_store_ram_span(
    asm: &mut X64Asm,
    addr: OptOperand,
    src_unique: u32,
    byte_len: u8,
    fault_lbl: Label,
    inst_pc: u64,
) {
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();
    load_operand(asm, Reg::Rsi, addr);
    asm.mov_rr(Reg::Rcx, Reg::Rsi);
    asm.and_ri(Reg::Rcx, GUEST_PAGE_OFFSET_MASK as i32);
    asm.cmp_ri(Reg::Rcx, (GUEST_PAGE_SIZE - u64::from(byte_len)) as i32);
    asm.jcc(Cc::A, slow_lbl);
    emit_probe_write_tlb_rsi(asm, slow_lbl);
    let mut cursor = 0u32;
    let total = u32::from(byte_len);
    while cursor < total {
        let rem = total - cursor;
        let sz: u8 = if rem >= 8 {
            8
        } else if rem >= 4 {
            4
        } else if rem >= 2 {
            2
        } else {
            1
        };
        asm.load_u(Reg::Rax, Reg::R14, (src_unique + cursor) as i32, sz);
        asm.store_u(Reg::Rdx, cursor as i32, Reg::Rax, sz);
        cursor += u32::from(sz);
    }
    asm.jmp(done_lbl);

    asm.bind(slow_lbl);
    asm.mov_rr(Reg::Rdi, Reg::R12);
    asm.mov_ri32(Reg::Rdx, src_unique);
    asm.mov_ri32(Reg::Rcx, u32::from(byte_len));
    emit_store_next_pc(asm, inst_pc);
    asm.call_mem(Reg::R12, shadow_frame_off::STORE_SPAN as i32);
    emit_check_store_status(asm, fault_lbl);
    asm.bind(done_lbl);
}

/// Emits Tier-1 indirect exit (with optional inline IBTC tail-jump when `try_ibtc` is true).
///
/// Expects `RAX` to hold the masked destination guest PC and `next_ctx_w0` already stored in
/// `ctx.next_ctx_w0`.
fn emit_ibtc_or_exit(
    asm: &mut X64Asm,
    ibtc_ctx_w0: Option<u32>,
    smc_exit_lbl: Label,
    epilogue_lbl: Label,
    check_smc: bool,
) {
    if check_smc {
        asm.cmp_m32_imm(Reg::Rsp, SMC_PENDING_OFF, 0);
        asm.jcc(Cc::Ne, smc_exit_lbl);
    }
    if let Some(want_ctx_w0) = ibtc_ctx_w0 {
        let miss_lbl = asm.new_label();
        let way1_lbl = asm.new_label();
        let have_entry_lbl = asm.new_label();
        let budget_zero_lbl = asm.new_label();
        asm.cmp_m64_imm(Reg::R12, ctx_off::ICOUNT_BUDGET as i32, 0);
        asm.jcc(Cc::E, budget_zero_lbl);
        asm.cmp_m32_imm(
            Reg::R12,
            shadow_frame_off::IBTC_CTX_W0 as i32,
            want_ctx_w0 as i32,
        );
        asm.jcc(Cc::Ne, miss_lbl);
        asm.load_u(Reg::Rdx, Reg::R12, shadow_frame_off::T1_IBTC_PTR as i32, 8);
        asm.test_rr(Reg::Rdx, Reg::Rdx);
        asm.jcc(Cc::E, miss_lbl);
        asm.mov_rr(Reg::Rcx, Reg::Rax);
        asm.shr_imm(Reg::Rcx, IBTC_HASH_SHIFT);
        asm.xor_rr(Reg::Rcx, Reg::Rax);
        asm.and_ri(Reg::Rcx, IBTC_MASK as i32);
        asm.shl_imm(Reg::Rcx, IBTC_SET_SHIFT);
        asm.add_rr(Reg::Rdx, Reg::Rcx);
        asm.cmp_m64_r(Reg::Rdx, 0, Reg::Rax);
        asm.jcc(Cc::Ne, way1_lbl);
        asm.load_u(Reg::Rax, Reg::Rdx, IBTC_ENTRY_PTR_OFF, 8);
        asm.jmp(have_entry_lbl);
        asm.bind(way1_lbl);
        asm.cmp_m64_r(Reg::Rdx, IBTC_WAY1_PC_OFF, Reg::Rax);
        asm.jcc(Cc::Ne, miss_lbl);
        asm.load_u(Reg::Rax, Reg::Rdx, IBTC_WAY1_PTR_OFF, 8);
        asm.bind(have_entry_lbl);
        asm.test_rr(Reg::Rax, Reg::Rax);
        asm.jcc(Cc::E, miss_lbl);
        // Restore SysV frame with `rdi = ctx` and tail-jump into target block.
        asm.mov_rr(Reg::Rdi, Reg::R12);
        asm.add_ri(Reg::Rsp, FRAME_BYTES);
        asm.pop(Reg::R14);
        asm.pop(Reg::R13);
        asm.pop(Reg::R12);
        asm.jmp_r(Reg::Rax);

        asm.bind(budget_zero_lbl);
        asm.mov_ri32(Reg::Rax, JitExitReason::BudgetExhausted as u32);
        asm.store_u(Reg::R12, ctx_off::EXIT_REASON as i32, Reg::Rax, 4);
        asm.jmp(epilogue_lbl);

        asm.bind(miss_lbl);
    }
    asm.xor_r32(Reg::Rax, Reg::Rax);
    asm.store_u(Reg::R12, ctx_off::EXIT_REASON as i32, Reg::Rax, 4);
    asm.jmp(epilogue_lbl);
}

/// Context parameters for [`emit_branch_ind`] and [`emit_arm_branch_ind`].
pub(crate) struct DynExitCtx {
    pub(crate) addr_mask: u64,
    pub(crate) entry_ctx_w0: u32,
    pub(crate) next_ctx_w0: u32,
    pub(crate) retired_after: u32,
    pub(crate) smc_exit_lbl: Label,
    pub(crate) epilogue_lbl: Label,
    pub(crate) check_smc: bool,
}

/// Emits Tier-1 `BranchInd` with inline IBTC tail-jump when `ctx.next_ctx_w0` matches the
/// runtime `ShadowJitFrame::ibtc_ctx_w0` (checked inside `emit_ibtc_or_exit`).
pub(crate) fn emit_branch_ind(asm: &mut X64Asm, target: OptOperand, ctx: DynExitCtx) {
    load_operand(asm, Reg::Rax, target);
    if ctx.addr_mask != u64::MAX {
        asm.mov_ri64(Reg::Rcx, ctx.addr_mask);
        asm.and_rr(Reg::Rax, Reg::Rcx);
    }
    emit_commit_counts(asm, ctx.retired_after);
    asm.store_u(Reg::R12, ctx_off::NEXT_PC as i32, Reg::Rax, 8);
    asm.store_m32_imm(Reg::R12, ctx_off::NEXT_CTX_W0 as i32, ctx.next_ctx_w0);
    emit_ibtc_or_exit(
        asm,
        Some(ctx.next_ctx_w0),
        ctx.smc_exit_lbl,
        ctx.epilogue_lbl,
        ctx.check_smc,
    );
}

/// Emits Tier-1 `ArmBranchInd`, updating `TMode` from `tmode != 0`, clearing bit 0 of `target`,
/// and tail-jumping via IBTC when staying in `entry_ctx_w0`.
pub(crate) fn emit_arm_branch_ind(
    asm: &mut X64Asm,
    target: OptOperand,
    tmode: OptOperand,
    tmode_bit: u32,
    ctx: DynExitCtx,
) {
    let flip_lbl = asm.new_label();
    load_operand(asm, Reg::Rax, target);
    asm.mov_ri64(Reg::Rcx, ctx.addr_mask & !1u64);
    asm.and_rr(Reg::Rax, Reg::Rcx);
    load_operand(asm, Reg::R9, tmode);
    emit_commit_counts(asm, ctx.retired_after);
    asm.store_u(Reg::R12, ctx_off::NEXT_PC as i32, Reg::Rax, 8);
    asm.test_rr(Reg::R9, Reg::R9);
    let entry_thumb = (ctx.entry_ctx_w0 & tmode_bit) != 0;
    asm.jcc(if entry_thumb { Cc::E } else { Cc::Ne }, flip_lbl);
    asm.store_m32_imm(Reg::R12, ctx_off::NEXT_CTX_W0 as i32, ctx.entry_ctx_w0);
    emit_ibtc_or_exit(
        asm,
        Some(ctx.entry_ctx_w0),
        ctx.smc_exit_lbl,
        ctx.epilogue_lbl,
        ctx.check_smc,
    );

    asm.bind(flip_lbl);
    asm.store_m32_imm(
        Reg::R12,
        ctx_off::NEXT_CTX_W0 as i32,
        ctx.entry_ctx_w0 ^ tmode_bit,
    );
    emit_ibtc_or_exit(asm, None, ctx.smc_exit_lbl, ctx.epilogue_lbl, ctx.check_smc);
}

/// Fast-path Tier-1 emitter for binary ALU ops whose RHS is a constant (`lhs` is already loaded
/// and zero-extended in `RAX`). Returns `true` when emitted with the result in `RAX`.
pub(crate) fn try_emit_alu_const_rhs(
    asm: &mut X64Asm,
    op: PcodeOp,
    dst_size: u8,
    lsize: u8,
    raw_k: u64,
    rsize: u8,
) -> bool {
    let k = raw_k & width_mask(rsize);
    let lbits = u64::from(lsize) * 8;
    match op {
        PcodeOp::IntLeft => {
            if k >= lbits {
                asm.xor_r32(Reg::Rax, Reg::Rax);
            } else {
                if k > 0 {
                    asm.shl_imm(Reg::Rax, k as u8);
                }
                asm.zext_in_place(Reg::Rax, dst_size);
            }
            true
        }
        PcodeOp::IntRight => {
            if k >= lbits {
                asm.xor_r32(Reg::Rax, Reg::Rax);
            } else {
                if k > 0 {
                    asm.shr_imm(Reg::Rax, k as u8);
                }
                if dst_size < lsize {
                    asm.zext_in_place(Reg::Rax, dst_size);
                }
            }
            true
        }
        PcodeOp::IntSRight => {
            if k == 0 {
                asm.zext_in_place(Reg::Rax, dst_size);
            } else {
                asm.sext_in_place(Reg::Rax, lsize);
                asm.sar_imm(Reg::Rax, if k >= lbits { 63 } else { k as u8 });
                asm.zext_in_place(Reg::Rax, dst_size);
            }
            true
        }
        PcodeOp::IntAdd | PcodeOp::IntSub | PcodeOp::IntAnd | PcodeOp::IntOr | PcodeOp::IntXor => {
            let Ok(imm) = i32::try_from(k as i64) else {
                return false;
            };
            match op {
                PcodeOp::IntAdd => asm.add_ri(Reg::Rax, imm),
                PcodeOp::IntSub => asm.sub_ri(Reg::Rax, imm),
                PcodeOp::IntAnd => asm.and_ri(Reg::Rax, imm),
                PcodeOp::IntOr => asm.or_ri(Reg::Rax, imm),
                _ => asm.xor_ri(Reg::Rax, imm),
            }
            asm.zext_in_place(Reg::Rax, dst_size);
            true
        }
        PcodeOp::IntEqual | PcodeOp::IntNotEqual | PcodeOp::IntLess | PcodeOp::IntLessEqual => {
            let Ok(imm) = i32::try_from(k as i64) else {
                return false;
            };
            if imm == 0 && matches!(op, PcodeOp::IntEqual | PcodeOp::IntNotEqual) {
                asm.test_rr(Reg::Rax, Reg::Rax);
            } else {
                asm.cmp_ri(Reg::Rax, imm);
            }
            let cc = match op {
                PcodeOp::IntEqual => Cc::E,
                PcodeOp::IntNotEqual => Cc::Ne,
                PcodeOp::IntLess => Cc::B,
                _ => Cc::Be,
            };
            asm.setcc_zext(cc, Reg::Rax);
            true
        }
        _ => false,
    }
}
