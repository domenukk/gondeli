// SPDX-License-Identifier: MIT OR Apache-2.0
//! Helper emitters for `tier1_a64`: scalar ALU lowering (including AArch64 logical bitmask
//! immediates), SWAR `PopCount`, guarded `DivRem`/`Div128`, inline TLB-accelerated scalar and
//! wide memory ops (`LoadRam`, `StoreRam`, `LoadRamPair`, `StoreRamPair`, `StoreRamQuad`,
//! `StoreRamSpan`, `ZeroCacheLine`), and 2-way inline IBTC indirect branches (`BranchInd` /
//! `ArmBranchInd`).

#![forbid(unsafe_code)]

use core::mem::{offset_of, size_of};

use gndli_core::AddressSpaceId;

use crate::a64_asm::{A64Asm, Cond, Label, MemWidth, Reg64};
use crate::abi::{
    GUEST_PAGE_SIZE, GUEST_PAGE_TAG_MASK, JitExitReason, ShadowJitFrame, ctx_off, helper_off,
    shadow_frame_off, tlb_off,
};
use crate::error::JitError;
use crate::pcode_opt::{OptBlock, OptDest, OptOperand};
use crate::pinned_abi::{
    A64_PIN_REGS, A64PinCtx, emit_a64_flush_extra_only, emit_a64_pinned_flush_all,
    emit_a64_pinned_reload_all, emit_a64_probe_huge_tlb, emit_a64_sync_insns_for_callother,
};
use crate::tier1_a64::{
    A64EntryAbi, ChainExitPatch, ColdBailoutExit, ColdDirectExit, REG_CTX, REG_REGS, REG_SMC,
    REG_UNIQUE, SCR_A, SCR_B, SCR_C, SCR_D, SCR_E, emit_call_helper, emit_check_store_status,
    emit_cmp_u64, emit_commit_counts, emit_load_off, emit_restore_frame, emit_store_ctx_pc,
    emit_store_ctx_u32, emit_store_off, load_operand, require_width, store_dest,
};
use crate::tier2_ibtc::{IBTC_HASH_SHIFT, IBTC_MASK, IBTC_WAYS, IbtcEntry};

const GUEST_PAGE_SHIFT: u8 = 12;
const GUEST_PAGE_OFF_IMMS: u8 = 11;
const TLB_ENTRY_SHIFT: u8 = 4;

const FRAME_STORE_PAIR_OFF: u32 = offset_of!(ShadowJitFrame, store_pair) as u32;
const FRAME_ZERO_CACHE_LINE_OFF: u32 = offset_of!(ShadowJitFrame, zero_cache_line) as u32;
const FRAME_LOAD_PAIR_OFF: u32 = offset_of!(ShadowJitFrame, load_pair) as u32;
const FRAME_STORE_QUAD_OFF: u32 = offset_of!(ShadowJitFrame, store_quad) as u32;
const FRAME_STORE_SPAN_OFF: u32 = offset_of!(ShadowJitFrame, store_span) as u32;
const FRAME_UDIV128_OFF: u32 = offset_of!(ShadowJitFrame, udiv128) as u32;
const FRAME_SDIV128_OFF: u32 = offset_of!(ShadowJitFrame, sdiv128) as u32;
const FRAME_CALLOTHER_INLINE_OFF: u32 = offset_of!(ShadowJitFrame, callother_inline) as u32;
const FRAME_CSR_READ_OFF: u32 = offset_of!(ShadowJitFrame, csr_read) as u32;
const FRAME_CSR_WRITE_OFF: u32 = offset_of!(ShadowJitFrame, csr_write) as u32;
const FRAME_PAIR_HI_OFF: u32 = offset_of!(ShadowJitFrame, pair_hi) as u32;
const FRAME_T1_IBTC_PTR_OFF: u32 = offset_of!(ShadowJitFrame, t1_ibtc_ptr) as u32;
const FRAME_IBTC_CTX_W0_OFF: u32 = offset_of!(ShadowJitFrame, ibtc_ctx_w0) as u32;
const IBTC_SET_SHIFT: u8 = (size_of::<IbtcEntry>() * IBTC_WAYS).trailing_zeros() as u8;
const IBTC_WAY1_BYTE_OFF: i32 = size_of::<IbtcEntry>() as i32;

/// Arguments for [`emit_callother_inline`].
pub(crate) struct CallOtherA64Args {
    pub(crate) inst_pc: u64,
    pub(crate) fallthrough_pc: u64,
    pub(crate) next_ctx_w0: u32,
    pub(crate) retired_before: u32,
    pub(crate) pin: A64PinCtx,
    pub(crate) ret_reg: Reg64,
    pub(crate) epilogue_no_flush_lbl: Label,
}

/// Emits an in-place `CALLOTHER` instruction trampoline via `ShadowJitFrame::callother_inline`.
pub(crate) fn emit_callother_inline(asm: &mut A64Asm, args: CallOtherA64Args) {
    emit_a64_pinned_flush_all(asm, args.pin);
    if args.pin.abi.is_active() {
        emit_a64_sync_insns_for_callother(asm);
    }
    emit_store_ctx_u32(asm, ctx_off::NEXT_CTX_W0 as u32, args.next_ctx_w0);
    asm.mov(Reg64::X0, REG_CTX);
    asm.mov_imm64(Reg64::X1, args.inst_pc);
    asm.mov_imm64(Reg64::X2, args.fallthrough_pc);
    asm.mov_imm64(Reg64::X3, u64::from(args.retired_before));
    emit_call_frame_helper(asm, FRAME_CALLOTHER_INLINE_OFF);
    let cont_lbl = asm.new_label();
    asm.cbz_w(Reg64::X0.as_w(), cont_lbl);
    asm.ldr_u(
        args.ret_reg,
        REG_CTX,
        ctx_off::EXIT_REASON as u32,
        MemWidth::B4,
    );
    asm.b(args.epilogue_no_flush_lbl);
    asm.bind(cont_lbl);
    asm.ldr_u(REG_REGS, REG_CTX, ctx_off::REGS_PTR as u32, MemWidth::B8);
    asm.ldr_u(
        REG_UNIQUE,
        REG_CTX,
        ctx_off::UNIQUE_PTR as u32,
        MemWidth::B8,
    );
    emit_a64_pinned_reload_all(asm, args.pin);
}

/// Arguments for [`emit_cold_exits`].
pub(crate) struct ColdExitsA64Args<'a> {
    pub(crate) opt: &'a OptBlock,
    pub(crate) cold_direct: &'a [ColdDirectExit],
    pub(crate) cold_bailouts: &'a [ColdBailoutExit],
    pub(crate) pending_exits: &'a mut Vec<ChainExitPatch>,
    pub(crate) entry_abi: A64EntryAbi,
    pub(crate) pin: A64PinCtx,
    pub(crate) block_has_store: bool,
    pub(crate) frame_bytes: i32,
    pub(crate) budget_exit_lbl: Label,
    pub(crate) bounds_bail_lbl: Option<Label>,
    pub(crate) smc_exit_lbl: Label,
    pub(crate) epilogue_lbl: Label,
    pub(crate) epilogue_no_flush_lbl: Label,
}

/// Emits all cold direct-chainable exits, bailout stubs, shared exits, and common epilogue.
pub(crate) fn emit_cold_exits(asm: &mut A64Asm, args: ColdExitsA64Args<'_>) {
    let pinned_abi = args.entry_abi.pinned_abi();
    let pinned_active = pinned_abi.is_active();
    let ret_reg = args.entry_abi.ret_reg();
    // Always guard RAS pushes on the live `IBTC_CTX_W0` (ring entries carry no context).
    let ras_ctx_check = Some(args.opt.entry_ctx.words[0]);

    for exit in args.cold_direct {
        asm.bind(exit.label);
        emit_commit_counts(asm, exit.retired, pinned_active);
        let smc_stub = args.block_has_store.then(|| asm.new_label());
        if let Some(smc_lbl) = smc_stub {
            asm.cbnz_w(REG_SMC.as_w(), smc_lbl);
        }
        if let Some((ft_pc, site_id)) = exit.ras_call {
            crate::tier2_ras::emit_tier1_a64_ras_push(asm, ft_pc, site_id, ras_ctx_check);
        }
        let chain_budget_zero = asm.new_label();
        asm.ldr_u(SCR_A, REG_CTX, ctx_off::ICOUNT_BUDGET as u32, MemWidth::B8);
        asm.cbz(SCR_A, chain_budget_zero);

        if args.entry_abi.is_tail() {
            emit_a64_flush_extra_only(asm, args.pin);
            asm.mov(Reg64::X2, REG_CTX);
            if pinned_active {
                let arg_regs = [Reg64::X3, Reg64::X4, Reg64::X5, Reg64::X6, Reg64::X7];
                for (i, &dst) in arg_regs.iter().enumerate() {
                    asm.mov(dst, A64_PIN_REGS[i]);
                }
            }
            emit_restore_frame(asm, args.frame_bytes, pinned_active);
            let placeholder_off = asm.nop();
            let fallback_off = asm.offset();
            asm.mov_imm64(SCR_A, exit.target_pc);
            asm.str_u(SCR_A, Reg64::X2, ctx_off::NEXT_PC as u32, MemWidth::B8);
            if exit.ctx_w0 == 0 {
                asm.str_u(
                    Reg64::Xzr,
                    Reg64::X2,
                    ctx_off::NEXT_CTX_W0 as u32,
                    MemWidth::B4,
                );
            } else {
                asm.mov_imm32(SCR_A.as_w(), exit.ctx_w0);
                asm.str_u(SCR_A, Reg64::X2, ctx_off::NEXT_CTX_W0 as u32, MemWidth::B4);
            }
            if pinned_active {
                asm.ldr_u(
                    Reg64::X16,
                    Reg64::X2,
                    shadow_frame_off::PINNED_EXIT_TRAMP as u32,
                    MemWidth::B8,
                );
                asm.br(Reg64::X16);
            } else {
                asm.str_u(
                    Reg64::Xzr,
                    Reg64::X2,
                    ctx_off::EXIT_REASON as u32,
                    MemWidth::B4,
                );
                asm.movz_w(Reg64::X2.as_w(), JitExitReason::NextBlock as u16, 0);
                asm.ret();
            }
            args.pending_exits.push(ChainExitPatch {
                target_pc: exit.target_pc,
                target_ctx_w0_xor: exit.ctx_w0 ^ args.opt.entry_ctx.words[0],
                placeholder_off,
                fallback_off,
            });
        } else {
            asm.mov_imm64(SCR_A, exit.target_pc);
            asm.str_u(SCR_A, REG_CTX, ctx_off::NEXT_PC as u32, MemWidth::B8);
            emit_store_ctx_u32(asm, ctx_off::NEXT_CTX_W0 as u32, exit.ctx_w0);
            asm.mov(Reg64::X0, REG_CTX);
            emit_restore_frame(asm, args.frame_bytes, false);
            let placeholder_off = asm.nop();
            let fallback_off = asm.offset();
            asm.str_u(
                Reg64::Xzr,
                Reg64::X0,
                ctx_off::EXIT_REASON as u32,
                MemWidth::B4,
            );
            asm.movz_w(Reg64::X0.as_w(), JitExitReason::NextBlock as u16, 0);
            asm.ret();
            args.pending_exits.push(ChainExitPatch {
                target_pc: exit.target_pc,
                target_ctx_w0_xor: exit.ctx_w0 ^ args.opt.entry_ctx.words[0],
                placeholder_off,
                fallback_off,
            });
        }

        if let Some(smc_lbl) = smc_stub {
            asm.bind(smc_lbl);
            asm.mov_imm64(SCR_A, exit.target_pc);
            asm.str_u(SCR_A, REG_CTX, ctx_off::NEXT_PC as u32, MemWidth::B8);
            emit_store_ctx_u32(asm, ctx_off::NEXT_CTX_W0 as u32, exit.ctx_w0);
            asm.b(args.smc_exit_lbl);
        }

        asm.bind(chain_budget_zero);
        asm.mov_imm64(SCR_A, exit.target_pc);
        asm.str_u(SCR_A, REG_CTX, ctx_off::NEXT_PC as u32, MemWidth::B8);
        emit_store_ctx_u32(asm, ctx_off::NEXT_CTX_W0 as u32, exit.ctx_w0);
        emit_exit_reason_and_branch(
            asm,
            ret_reg,
            JitExitReason::BudgetExhausted,
            args.epilogue_lbl,
        );
    }

    for bail in args.cold_bailouts {
        asm.bind(bail.label);
        emit_commit_counts(asm, bail.retired, pinned_active);
        asm.mov_imm64(SCR_A, bail.inst_pc);
        asm.str_u(SCR_A, REG_CTX, ctx_off::NEXT_PC as u32, MemWidth::B8);
        emit_store_ctx_u32(asm, ctx_off::NEXT_CTX_W0 as u32, bail.ctx_w0);
        emit_exit_reason_and_branch(
            asm,
            ret_reg,
            JitExitReason::BailoutToInterp,
            args.epilogue_lbl,
        );
    }

    asm.bind(args.budget_exit_lbl);
    asm.mov_imm64(SCR_A, args.opt.entry_pc);
    asm.str_u(SCR_A, REG_CTX, ctx_off::NEXT_PC as u32, MemWidth::B8);
    emit_store_ctx_u32(
        asm,
        ctx_off::NEXT_CTX_W0 as u32,
        args.opt.entry_ctx.words[0],
    );
    emit_exit_reason_and_branch(
        asm,
        ret_reg,
        JitExitReason::BudgetExhausted,
        args.epilogue_lbl,
    );

    if let Some(bail_lbl) = args.bounds_bail_lbl {
        asm.bind(bail_lbl);
        asm.mov_imm64(SCR_A, args.opt.entry_pc);
        asm.str_u(SCR_A, REG_CTX, ctx_off::NEXT_PC as u32, MemWidth::B8);
        emit_store_ctx_u32(
            asm,
            ctx_off::NEXT_CTX_W0 as u32,
            args.opt.entry_ctx.words[0],
        );
        emit_exit_reason_and_branch(
            asm,
            ret_reg,
            JitExitReason::BailoutToInterp,
            args.epilogue_lbl,
        );
    }

    asm.bind(args.smc_exit_lbl);
    emit_exit_reason_and_branch(asm, ret_reg, JitExitReason::Smc, args.epilogue_lbl);

    asm.bind(args.epilogue_lbl);
    emit_a64_pinned_flush_all(asm, args.pin);
    asm.bind(args.epilogue_no_flush_lbl);
    emit_restore_frame(asm, args.frame_bytes, pinned_active);
    asm.ret();
}

fn emit_exit_reason_and_branch(
    asm: &mut A64Asm,
    ret_reg: Reg64,
    reason: JitExitReason,
    epilogue_lbl: Label,
) {
    asm.movz_w(ret_reg.as_w(), reason as u16, 0);
    asm.str_u(ret_reg, REG_CTX, ctx_off::EXIT_REASON as u32, MemWidth::B4);
    asm.b(epilogue_lbl);
}

/// Arguments for [`emit_csr_access`].
pub(crate) struct CsrEmitArgs {
    pub(crate) space: AddressSpaceId,
    pub(crate) byte_offset: u32,
    pub(crate) dst: Option<OptDest>,
    pub(crate) val: Option<OptOperand>,
    pub(crate) size: u8,
    pub(crate) pin: A64PinCtx,
    pub(crate) fault_lbl: Label,
    pub(crate) inst_pc: u64,
}

/// Emits an in-place `csreg` space read or write via `ShadowJitFrame::csr_read` / `csr_write`.
pub(crate) fn emit_csr_access(asm: &mut A64Asm, args: CsrEmitArgs) -> Result<(), JitError> {
    if let Some(d) = args.dst {
        let dst_w = require_width(d.size(), args.inst_pc)?;
        asm.mov(Reg64::X0, REG_CTX);
        asm.mov_imm32(Reg64::X1.as_w(), u32::from(args.space.0));
        asm.mov_imm64(Reg64::X2, u64::from(args.byte_offset));
        asm.mov_imm32(Reg64::X3.as_w(), u32::from(args.size));
        emit_store_ctx_pc(asm, args.inst_pc);
        emit_call_frame_helper(asm, FRAME_CSR_READ_OFF);
        asm.ldr_u(SCR_B, REG_CTX, ctx_off::EXIT_REASON as u32, MemWidth::B4);
        asm.cbnz_w(SCR_B.as_w(), args.fault_lbl);
        asm.zext(SCR_A, Reg64::X0, dst_w);
        store_dest(asm, d, SCR_A, args.pin, args.inst_pc)?;
    } else if let Some(v_op) = args.val {
        load_operand(asm, Reg64::X3, v_op, args.pin, args.inst_pc)?;
        asm.mov(Reg64::X0, REG_CTX);
        asm.mov_imm32(Reg64::X1.as_w(), u32::from(args.space.0));
        asm.mov_imm64(Reg64::X2, u64::from(args.byte_offset));
        asm.mov_imm32(Reg64::X4.as_w(), u32::from(args.size));
        emit_store_ctx_pc(asm, args.inst_pc);
        emit_call_frame_helper(asm, FRAME_CSR_WRITE_OFF);
        emit_check_store_status(asm, args.fault_lbl);
    }
    Ok(())
}

/// Common context passed to Tier-1 AArch64 RAM load/store emitters.
#[derive(Clone, Copy)]
pub(crate) struct MemEmitCtx {
    pub(crate) pin: A64PinCtx,
    pub(crate) huge_shift: u8,
    pub(crate) fault_lbl: Label,
    pub(crate) pc: u64,
}

/// Context parameters shared by [`emit_branch_ind`] and [`emit_arm_branch_ind`].
pub(crate) struct DynExitCtx {
    pub(crate) addr_mask: u64,
    pub(crate) entry_ctx_w0: u32,
    pub(crate) next_ctx_w0: u32,
    pub(crate) retired_after: u32,
    pub(crate) frame_bytes: i32,
    pub(crate) smc_exit_lbl: Label,
    pub(crate) epilogue_lbl: Label,
    pub(crate) check_smc: bool,
    pub(crate) entry_abi: A64EntryAbi,
    pub(crate) pin: A64PinCtx,
    pub(crate) ras_hint: Option<crate::tier2_ras::RasSiteHint>,
}

#[inline]
pub(crate) fn emit_and_const(asm: &mut A64Asm, dst: Reg64, src: Reg64, mask: u64, scratch: Reg64) {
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

/// Emits a guarded indirect branch (`BranchInd`) with inline RAS + 2-way IBTC tail-jump.
pub(crate) fn emit_branch_ind(
    asm: &mut A64Asm,
    target: OptOperand,
    ctx: DynExitCtx,
    pc: u64,
) -> Result<(), JitError> {
    load_operand(asm, Reg64::X1, target, ctx.pin, pc)?;
    if ctx.addr_mask != u64::MAX {
        emit_and_const(asm, Reg64::X1, Reg64::X1, ctx.addr_mask, SCR_B);
    }
    emit_commit_counts(asm, ctx.retired_after, ctx.pin.abi.is_active());
    emit_ibtc_or_exit(asm, Reg64::X1, ctx.next_ctx_w0, Some(ctx.next_ctx_w0), &ctx);
    Ok(())
}

/// Emits ARM/Thumb interworking `ArmBranchInd`, clearing bit 0 of `target` and any transient
/// `IT` state (via `ctx.next_ctx_w0`), updating `TMode` from `tmode != 0`, and tail-jumping via
/// inline RAS + 2-way IBTC when staying in `ctx.next_ctx_w0`.
pub(crate) fn emit_arm_branch_ind(
    asm: &mut A64Asm,
    target: OptOperand,
    tmode: OptOperand,
    tmode_bit: u32,
    ctx: DynExitCtx,
    pc: u64,
) -> Result<(), JitError> {
    let flip_lbl = asm.new_label();
    load_operand(asm, Reg64::X1, target, ctx.pin, pc)?;
    emit_and_const(asm, Reg64::X1, Reg64::X1, ctx.addr_mask & !1u64, SCR_B);
    load_operand(asm, SCR_C, tmode, ctx.pin, pc)?;
    emit_commit_counts(asm, ctx.retired_after, ctx.pin.abi.is_active());

    let base_thumb = (ctx.next_ctx_w0 & tmode_bit) != 0;
    if base_thumb {
        asm.cbz(SCR_C, flip_lbl);
    } else {
        asm.cbnz(SCR_C, flip_lbl);
    }
    emit_ibtc_or_exit(asm, Reg64::X1, ctx.next_ctx_w0, Some(ctx.next_ctx_w0), &ctx);

    asm.bind(flip_lbl);
    emit_ibtc_or_exit(asm, Reg64::X1, ctx.next_ctx_w0 ^ tmode_bit, None, &ctx);
    Ok(())
}

/// Emits inline RAS + 2-way IBTC lookup + tail-jump (`BR X16`) or `NextBlock`/`BudgetExhausted` exit.
fn emit_ibtc_or_exit(
    asm: &mut A64Asm,
    pc_reg: Reg64,
    out_ctx_w0: u32,
    ibtc_ctx_w0: Option<u32>,
    ctx: &DynExitCtx,
) {
    let ret_reg = ctx.entry_abi.ret_reg();
    let pinned_active = ctx.pin.abi.is_active();
    if ctx.check_smc {
        let no_smc = asm.new_label();
        asm.cbz_w(REG_SMC.as_w(), no_smc);
        asm.str_u(pc_reg, REG_CTX, ctx_off::NEXT_PC as u32, MemWidth::B8);
        emit_store_ctx_u32(asm, ctx_off::NEXT_CTX_W0 as u32, out_ctx_w0);
        asm.b(ctx.smc_exit_lbl);
        asm.bind(no_smc);
    }
    if let Some(crate::tier2_ras::RasSiteHint::CallInd {
        fallthrough_pc,
        site_id,
    }) = ctx.ras_hint
    {
        let ras_ctx_check = Some(ctx.entry_ctx_w0);
        crate::tier2_ras::emit_tier1_a64_ras_push(asm, fallthrough_pc, site_id, ras_ctx_check);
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
        if ctx.entry_abi.is_tail()
            && matches!(ctx.ras_hint, Some(crate::tier2_ras::RasSiteHint::Return))
        {
            let ibtc_lbl = asm.new_label();
            crate::tier2_ras::emit_tier1_a64_ras_probe(
                asm,
                pc_reg,
                ctx.pin,
                ctx.frame_bytes,
                ibtc_lbl,
            );
            asm.bind(ibtc_lbl);
        }
        asm.ldr_u(SCR_C, REG_CTX, FRAME_T1_IBTC_PTR_OFF, MemWidth::B8);
        asm.cbz(SCR_C, miss_lbl);

        // set_off = (((pc >> IBTC_HASH_SHIFT) ^ pc) & IBTC_MASK) << IBTC_SET_SHIFT
        asm.lsr_imm(SCR_B, pc_reg, IBTC_HASH_SHIFT);
        asm.eor(SCR_B, SCR_B, pc_reg);
        emit_and_const(asm, SCR_B, SCR_B, IBTC_MASK, SCR_D);
        asm.lsl_imm(SCR_B, SCR_B, IBTC_SET_SHIFT);
        asm.add(SCR_C, SCR_C, SCR_B);

        // Way 0
        asm.ldp(SCR_D, Reg64::X16, SCR_C, 0);
        asm.cmp(SCR_D, pc_reg);
        asm.b_cond(Cond::Eq, hit_lbl);

        // Way 1
        asm.ldp(SCR_D, Reg64::X16, SCR_C, IBTC_WAY1_BYTE_OFF);
        asm.cmp(SCR_D, pc_reg);
        asm.b_cond(Cond::Ne, miss_lbl);

        asm.bind(hit_lbl);
        asm.cbz(Reg64::X16, miss_lbl);
        emit_a64_flush_extra_only(asm, ctx.pin);
        asm.mov(ctx.entry_abi.ctx_arg_reg(), REG_CTX);
        if pinned_active {
            let arg_regs = [Reg64::X3, Reg64::X4, Reg64::X5, Reg64::X6, Reg64::X7];
            for (i, &dst) in arg_regs.iter().enumerate() {
                asm.mov(dst, A64_PIN_REGS[i]);
            }
        }
        emit_restore_frame(asm, ctx.frame_bytes, pinned_active);
        asm.br(Reg64::X16);

        asm.bind(budget_zero_lbl);
        asm.str_u(pc_reg, REG_CTX, ctx_off::NEXT_PC as u32, MemWidth::B8);
        emit_store_ctx_u32(asm, ctx_off::NEXT_CTX_W0 as u32, out_ctx_w0);
        asm.movz_w(ret_reg.as_w(), JitExitReason::BudgetExhausted as u16, 0);
        asm.str_u(ret_reg, REG_CTX, ctx_off::EXIT_REASON as u32, MemWidth::B4);
        asm.b(ctx.epilogue_lbl);

        asm.bind(miss_lbl);
    }
    asm.str_u(pc_reg, REG_CTX, ctx_off::NEXT_PC as u32, MemWidth::B8);
    emit_store_ctx_u32(asm, ctx_off::NEXT_CTX_W0 as u32, out_ctx_w0);
    asm.str_u(
        Reg64::Xzr,
        REG_CTX,
        ctx_off::EXIT_REASON as u32,
        MemWidth::B4,
    );
    asm.movz_w(ret_reg.as_w(), JitExitReason::NextBlock as u16, 0);
    asm.b(ctx.epilogue_lbl);
}

/// Probes the direct-mapped 4 KiB inline TLB at `tlb_ctx_off` (falling back to the 2 MiB/1 MiB
/// hugepage TLB bank on 4 KiB miss when `huge_shift >= 20`).
fn emit_probe_tlb(
    asm: &mut A64Asm,
    addr_reg: Reg64,
    tlb_ctx_off: u32,
    huge_ptr_off: u32,
    huge_shift: u8,
    access_bytes: u8,
    slow_lbl: Label,
) {
    if access_bytes > 1 {
        asm.ubfm(SCR_D, addr_reg, 0, GUEST_PAGE_OFF_IMMS);
        let max_off = (GUEST_PAGE_SIZE - u64::from(access_bytes)) as u16;
        asm.cmp_imm(SCR_D, max_off);
        asm.b_cond(Cond::Hi, slow_lbl);
    }
    let miss_target = if huge_shift >= 20 {
        asm.new_label()
    } else {
        slow_lbl
    };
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
    asm.b_cond(Cond::Ne, miss_target);
    asm.ldr_u(SCR_C, SCR_C, tlb_off::ADDEND as u32, MemWidth::B8);
    asm.add(SCR_C, SCR_C, addr_reg);
    if huge_shift >= 20 {
        let hit_lbl = asm.new_label();
        asm.b(hit_lbl);
        asm.bind(miss_target);
        emit_a64_probe_huge_tlb(asm, addr_reg, huge_ptr_off, huge_shift, slow_lbl);
        asm.bind(hit_lbl);
    }
}

/// Emits a default-RAM load with inline read-TLB fast path and `JitHelpers::mem_load` fallback.
pub(crate) fn emit_load_ram(
    asm: &mut A64Asm,
    dst: OptDest,
    addr: OptOperand,
    mctx: MemEmitCtx,
) -> Result<(), JitError> {
    let size = dst.size();
    let width = require_width(size, mctx.pc)?;
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();

    load_operand(asm, Reg64::X1, addr, mctx.pin, mctx.pc)?;
    emit_probe_tlb(
        asm,
        Reg64::X1,
        ctx_off::TLB_READ as u32,
        crate::abi::shadow_frame_off::HUGE_TLB_READ as u32,
        mctx.huge_shift,
        size,
        slow_lbl,
    );
    asm.ldr_u(SCR_A, SCR_C, 0, width);
    asm.b(done_lbl);

    asm.bind(slow_lbl);
    asm.mov(Reg64::X0, REG_CTX);
    asm.mov_imm32(Reg64::X2.as_w(), u32::from(size));
    emit_store_ctx_pc(asm, mctx.pc);
    emit_call_helper(asm, helper_off::MEM_LOAD as u32);
    asm.ldr_u(SCR_B, REG_CTX, ctx_off::EXIT_REASON as u32, MemWidth::B4);
    asm.cbnz_w(SCR_B.as_w(), mctx.fault_lbl);
    asm.zext(SCR_A, Reg64::X0, width);

    asm.bind(done_lbl);
    store_dest(asm, dst, SCR_A, mctx.pin, mctx.pc)
}

/// Emits a default-RAM store with inline write-TLB fast path and `JitHelpers::mem_store` fallback.
pub(crate) fn emit_store_ram(
    asm: &mut A64Asm,
    addr: OptOperand,
    val: OptOperand,
    mctx: MemEmitCtx,
) -> Result<(), JitError> {
    let size = val.size();
    let width = require_width(size, mctx.pc)?;
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();

    load_operand(asm, Reg64::X1, addr, mctx.pin, mctx.pc)?;
    load_operand(asm, Reg64::X2, val, mctx.pin, mctx.pc)?;
    emit_probe_tlb(
        asm,
        Reg64::X1,
        ctx_off::TLB_WRITE as u32,
        crate::abi::shadow_frame_off::HUGE_TLB_WRITE as u32,
        mctx.huge_shift,
        size,
        slow_lbl,
    );
    asm.str_u(Reg64::X2, SCR_C, 0, width);
    asm.b(done_lbl);

    asm.bind(slow_lbl);
    asm.mov(Reg64::X0, REG_CTX);
    asm.mov_imm32(Reg64::X3.as_w(), u32::from(size));
    emit_store_ctx_pc(asm, mctx.pc);
    emit_call_helper(asm, helper_off::MEM_STORE as u32);
    emit_check_store_status(asm, mctx.fault_lbl);

    asm.bind(done_lbl);
    Ok(())
}

/// Emits an atomic 16-byte ascending RAM load (`ldp`) with `ShadowJitFrame::load_pair` fallback.
pub(crate) fn emit_load_ram_pair(
    asm: &mut A64Asm,
    dests: (OptDest, OptDest),
    addr: OptOperand,
    mctx: MemEmitCtx,
) -> Result<(), JitError> {
    let (dst_lo, dst_hi) = dests;
    let w_lo = require_width(dst_lo.size(), mctx.pc)?;
    let w_hi = require_width(dst_hi.size(), mctx.pc)?;
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();

    load_operand(asm, Reg64::X1, addr, mctx.pin, mctx.pc)?;
    emit_probe_tlb(
        asm,
        Reg64::X1,
        ctx_off::TLB_READ as u32,
        crate::abi::shadow_frame_off::HUGE_TLB_READ as u32,
        mctx.huge_shift,
        16,
        slow_lbl,
    );
    asm.ldp(SCR_A, SCR_B, SCR_C, 0);
    asm.b(done_lbl);

    asm.bind(slow_lbl);
    asm.mov(Reg64::X0, REG_CTX);
    emit_store_ctx_pc(asm, mctx.pc);
    emit_call_frame_helper(asm, FRAME_LOAD_PAIR_OFF);
    asm.ldr_u(SCR_C, REG_CTX, ctx_off::EXIT_REASON as u32, MemWidth::B4);
    asm.cbnz_w(SCR_C.as_w(), mctx.fault_lbl);
    asm.mov(SCR_A, Reg64::X0);
    asm.ldr_u(SCR_B, REG_CTX, FRAME_PAIR_HI_OFF, MemWidth::B8);

    asm.bind(done_lbl);
    asm.zext(SCR_A, SCR_A, w_lo);
    asm.zext(SCR_B, SCR_B, w_hi);
    store_dest(asm, dst_lo, SCR_A, mctx.pin, mctx.pc)?;
    store_dest(asm, dst_hi, SCR_B, mctx.pin, mctx.pc)
}

/// Emits an atomic 16-byte ascending RAM store (`stp`) with `ShadowJitFrame::store_pair` fallback.
pub(crate) fn emit_store_ram_pair(
    asm: &mut A64Asm,
    addr: OptOperand,
    vals: (OptOperand, OptOperand),
    mctx: MemEmitCtx,
) -> Result<(), JitError> {
    let (lo, hi) = vals;
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();

    load_operand(asm, Reg64::X1, addr, mctx.pin, mctx.pc)?;
    load_operand(asm, Reg64::X2, lo, mctx.pin, mctx.pc)?;
    load_operand(asm, Reg64::X3, hi, mctx.pin, mctx.pc)?;
    emit_probe_tlb(
        asm,
        Reg64::X1,
        ctx_off::TLB_WRITE as u32,
        crate::abi::shadow_frame_off::HUGE_TLB_WRITE as u32,
        mctx.huge_shift,
        16,
        slow_lbl,
    );
    asm.stp(Reg64::X2, Reg64::X3, SCR_C, 0);
    asm.b(done_lbl);

    asm.bind(slow_lbl);
    asm.mov(Reg64::X0, REG_CTX);
    emit_store_ctx_pc(asm, mctx.pc);
    emit_call_frame_helper(asm, FRAME_STORE_PAIR_OFF);
    emit_check_store_status(asm, mctx.fault_lbl);

    asm.bind(done_lbl);
    Ok(())
}

/// Emits an atomic 32-byte ascending RAM store (`2x stp`) with `ShadowJitFrame::store_quad`.
pub(crate) fn emit_store_ram_quad(
    asm: &mut A64Asm,
    addr: OptOperand,
    words: [OptOperand; 4],
    mctx: MemEmitCtx,
) -> Result<(), JitError> {
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();

    load_operand(asm, Reg64::X1, addr, mctx.pin, mctx.pc)?;
    load_operand(asm, Reg64::X2, words[0], mctx.pin, mctx.pc)?;
    load_operand(asm, Reg64::X3, words[1], mctx.pin, mctx.pc)?;
    load_operand(asm, Reg64::X4, words[2], mctx.pin, mctx.pc)?;
    load_operand(asm, Reg64::X5, words[3], mctx.pin, mctx.pc)?;
    emit_probe_tlb(
        asm,
        Reg64::X1,
        ctx_off::TLB_WRITE as u32,
        crate::abi::shadow_frame_off::HUGE_TLB_WRITE as u32,
        mctx.huge_shift,
        32,
        slow_lbl,
    );
    asm.stp(Reg64::X2, Reg64::X3, SCR_C, 0);
    asm.stp(Reg64::X4, Reg64::X5, SCR_C, 16);
    asm.b(done_lbl);

    asm.bind(slow_lbl);
    asm.mov(Reg64::X0, REG_CTX);
    emit_store_ctx_pc(asm, mctx.pc);
    emit_call_frame_helper(asm, FRAME_STORE_QUAD_OFF);
    emit_check_store_status(asm, mctx.fault_lbl);

    asm.bind(done_lbl);
    Ok(())
}

/// Emits an atomic contiguous `1..=128`-byte store from `unique[src_unique..src_unique+byte_len]`.
pub(crate) fn emit_store_ram_span(
    asm: &mut A64Asm,
    addr: OptOperand,
    src_unique: u32,
    byte_len: u8,
    mctx: MemEmitCtx,
) -> Result<(), JitError> {
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();

    load_operand(asm, Reg64::X1, addr, mctx.pin, mctx.pc)?;
    if byte_len == 0 || byte_len > 128 {
        asm.b(slow_lbl);
    } else {
        emit_probe_tlb(
            asm,
            Reg64::X1,
            ctx_off::TLB_WRITE as u32,
            crate::abi::shadow_frame_off::HUGE_TLB_WRITE as u32,
            mctx.huge_shift,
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
    }

    asm.bind(slow_lbl);
    asm.mov(Reg64::X0, REG_CTX);
    asm.mov_imm32(Reg64::X2.as_w(), src_unique);
    asm.mov_imm32(Reg64::X3.as_w(), u32::from(byte_len));
    emit_store_ctx_pc(asm, mctx.pc);
    emit_call_frame_helper(asm, FRAME_STORE_SPAN_OFF);
    emit_check_store_status(asm, mctx.fault_lbl);

    asm.bind(done_lbl);
    Ok(())
}

/// Emits an atomic 64-byte-aligned zero fill (`4x stp xzr, xzr`) for `DC_ZVA`.
pub(crate) fn emit_zero_cache_line(
    asm: &mut A64Asm,
    addr: OptOperand,
    mctx: MemEmitCtx,
) -> Result<(), JitError> {
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();

    load_operand(asm, Reg64::X1, addr, mctx.pin, mctx.pc)?;
    emit_and_const(asm, Reg64::X1, Reg64::X1, !63u64, SCR_B);
    emit_probe_tlb(
        asm,
        Reg64::X1,
        ctx_off::TLB_WRITE as u32,
        crate::abi::shadow_frame_off::HUGE_TLB_WRITE as u32,
        mctx.huge_shift,
        1,
        slow_lbl,
    );
    for off in [0, 16, 32, 48] {
        asm.stp(Reg64::Xzr, Reg64::Xzr, SCR_C, off);
    }
    asm.b(done_lbl);

    asm.bind(slow_lbl);
    asm.mov(Reg64::X0, REG_CTX);
    emit_store_ctx_pc(asm, mctx.pc);
    emit_call_frame_helper(asm, FRAME_ZERO_CACHE_LINE_OFF);
    emit_check_store_status(asm, mctx.fault_lbl);

    asm.bind(done_lbl);
    Ok(())
}

/// Emits guarded 128-by-64 division (`UDiv128` / `SDiv128`) via `ShadowJitFrame::{u,s}div128`.
pub(crate) fn emit_div128(
    asm: &mut A64Asm,
    signed: bool,
    dests: (OptDest, OptDest),
    args: (OptOperand, OptOperand, OptOperand),
    pin: A64PinCtx,
    fault_lbl: Label,
    pc: u64,
) -> Result<(), JitError> {
    let (dst_q, dst_r) = dests;
    let (lo, hi, div) = args;
    let w_q = require_width(dst_q.size(), pc)?;
    let w_r = require_width(dst_r.size(), pc)?;

    load_operand(asm, Reg64::X1, lo, pin, pc)?;
    load_operand(asm, Reg64::X2, hi, pin, pc)?;
    load_operand(asm, Reg64::X3, div, pin, pc)?;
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
    store_dest(asm, dst_q, SCR_A, pin, pc)?;
    store_dest(asm, dst_r, SCR_B, pin, pc)
}
