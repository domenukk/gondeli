//! Fast, pure-Rust Tier-1 baseline `x86_64` P-Code compiler emitting directly into
//! `cit::JitPageArena` (`SlabPoolClass::Cold`).
//!
//! ## Calling & Chaining Convention
//! Every compiled block exports the uniform SysV C-ABI entry signature
//! `extern "C" fn(*mut JitContext) -> u32`. Before taking any direct patchable exit jump
//! (`cit::emit_patchable_x86_jmp_rel32`), Tier-1 restores all callee-saved registers and `RSP`
//! with `rdi = ctx`, making chained tail-calls 100% ABI-compatible across Tier-1 and Tier-2
//! (Cranelift) blocks with zero stack growth and seamless `T1 -> T2` promotion via
//! `ReverseChainList::retarget_edges_with_qsbr`.

#![cfg(all(
    feature = "cit-runtime",
    target_arch = "x86_64",
    not(target_family = "wasm")
))]

use cit::{BranchPatchKind, PatchableHookSite, TrapSiteRecord, emit_patchable_hook_site};
#[cfg(test)]
use gndli_lift::BasicBlock;
#[cfg(test)]
use gndli_sleigh::IsaInfo;
use gndli_sleigh::PcodeOp;

use crate::abi::{JitExitReason, ctx_off, helper_off};
use crate::error::JitError;
use crate::pcode_opt::{
    BranchTarget, MAX_UNDO_SLOTS, OptBlock, OptDest, OptInst, OptInstKind, OptOp, OptOperand,
};
#[cfg(test)]
use crate::pcode_opt::{LowerPolicy, OptOptions};
use crate::tier1_cache::{
    ColdDirectX64, RegValCache, Tier1CompiledMeta, Tier1Scratch, try_emit_fused_cmp_cc,
    unique_dead_after,
};
pub(crate) use crate::tier1_x86_cold::finalize_tier1_relocs_slice;
pub(super) use crate::tier1_x86_cold::{
    emit_check_store_status, emit_commit_counts, emit_probe_read_tlb_rsi, emit_probe_write_tlb_rsi,
    emit_restore_undo, emit_store_next_pc,
};
use crate::tier1_x86_ext::{
    CallOtherEmitArgs, CsrEmitArgs, DynExitCtx, MemEmitCtx, emit_alu, emit_arm_branch_ind,
    emit_branch_ind, emit_callother_inline, emit_csr_access, emit_div_rem, emit_div128,
    emit_load_ram, emit_load_ram_pair, emit_store_ram, emit_store_ram_pair, emit_store_ram_quad,
    emit_store_ram_span, emit_zero_cache_line,
};
use crate::x86_asm::{Cc, Label, Reg, X64Asm};

/// Fixed stack frame allocation (`16 * 8` undo slots + `8` B `smc_pending`/pad + `16` B cold
/// `R10`/`R11` spill slots + `24` B pinned `g2..g4` slots = `176` bytes).
///
/// With 5 callee-saved pushes (`r12, r13, r14, rbx, r15` = `40` B) + return address (`8` B),
/// `48 + 176 = 224` is a multiple of 16, maintaining SysV ABI stack alignment before every `call`.
pub(super) const FRAME_BYTES: i32 = (MAX_UNDO_SLOTS as i32) * 8 + 48;

/// Stack offset of the `u32` `smc_pending` flag (`[rsp + 128]`).
pub(super) const SMC_PENDING_OFF: i32 = (MAX_UNDO_SLOTS as i32) * 8;

/// Stack offsets for cold-path preservation of caller-saved `RegValCache` slots `R10` and `R11`.
pub(super) const SAVED_R10_OFF: i32 = SMC_PENDING_OFF + 8;
pub(super) const SAVED_R11_OFF: i32 = SMC_PENDING_OFF + 16;

/// Stack offsets holding pinned `CallConv::Tail` guest GPRs `g2, g3, g4` across helper calls.
pub(crate) const PIN_STACK_OFFS: [i32; 3] = [
    SMC_PENDING_OFF + 24,
    SMC_PENDING_OFF + 32,
    SMC_PENDING_OFF + 40,
];

/// Pending 8-byte patchable exit-jump placeholder emitted by Tier-1 `x86_64`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PendingChainExit {
    /// Guest target PC of this direct exit.
    pub(crate) target_pc: u64,
    /// XOR delta between target `next_ctx_w0` and this block's `entry_ctx.words[0]`.
    pub(crate) target_ctx_w0_xor: u32,
    /// Byte offset of the 8-byte NOP reservation inside the unpatched machine-code buffer.
    pub(crate) placeholder_off: usize,
    /// Byte offset of the unchained `NextBlock; ret` fallback stub immediately after the jump.
    pub(crate) fallback_off: usize,
}

/// Resolved direct-chain exit descriptor after publishing into `cit::JitPageArena`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedChainExit {
    /// Guest target PC.
    pub(crate) target_pc: u64,
    /// XOR delta between target `next_ctx_w0` and this block's `entry_ctx.words[0]`.
    pub(crate) target_ctx_w0_xor: u32,
    /// Byte offset inside the published slot of the 4-byte naturally aligned patch word.
    pub(crate) patch_offset: usize,
    /// Patch encoding kind (`BranchPatchKind::X86Rel32`).
    pub(crate) kind: BranchPatchKind,
    /// Byte offset inside the published slot of the fallback exit stub.
    pub(crate) fallback_offset: usize,
    /// `true` when emitted pre-linked straight to an already-published successor (or self-loop).
    pub(crate) prelinked: bool,
}

/// Compiled Tier-1 machine-code artifact ready to publish into `cit::JitPageArena`.
#[cfg(test)]
#[derive(Debug)]
pub(crate) struct Tier1Artifact {
    pub(crate) code: Vec<u8>,
    pub(crate) opt: OptBlock,
    pub(crate) hook_site: PatchableHookSite,
    pub(crate) pending_exits: Vec<PendingChainExit>,
    pub(crate) trap_sites: Vec<TrapSiteRecord>,
}

/// Finalizes all pending patchable exit jumps inside a `try_alloc_exec_with_class` staging slice.
#[cfg(test)]
pub(crate) fn finalize_tier1_relocs(
    dst: &mut [u8],
    rx_ptr: *const u8,
    artifact: &Tier1Artifact,
) -> Result<Vec<ResolvedChainExit>, JitError> {
    finalize_tier1_relocs_slice(dst, rx_ptr, &artifact.code, &artifact.pending_exits, &[])
}

/// Compiles `block` to `x86_64` Tier-1 baseline machine code.
///
/// # Errors
/// Returns [`JitError::UnsupportedBlock`] if `block` has no compilable prefix, or
/// [`JitError::CompileFailed`] on an internal encoding error.
#[cfg(test)]
pub(crate) fn compile_tier1_x86(
    block: &BasicBlock,
    isa: &IsaInfo,
) -> Result<Tier1Artifact, JitError> {
    let entry_pc = block.insts.first().map_or(0, |i| i.decoded.addr.offset);
    let opt = crate::pcode_opt::optimize_block_with_policy(
        block,
        isa,
        OptOptions::default(),
        LowerPolicy::default(),
    )
    .ok_or(JitError::UnsupportedBlock {
        pc: entry_pc,
        reason: "block ineligible for tier1 x86_64",
    })?;
    if !opt.has_compilable_prefix {
        return Err(JitError::UnsupportedBlock {
            pc: entry_pc,
            reason: "leading instruction requires tier0 fallback",
        });
    }
    compile_opt_tier1_x86(opt)
}

/// Compiles a pre-optimized [`OptBlock`] directly into `scratch` with zero `Vec<u8>` code copies.
///
/// Elides entry `REGS_LEN`/`UNIQUE_LEN` bounds checks because `JitEngine` statically sizes both
/// buffers to at least `JitCodeCache::max_{regs,unique}_bytes()` before every invocation.
pub(crate) fn compile_tier1_scratch_opt(
    scratch: &mut Tier1Scratch,
    opt: &OptBlock,
    need_trap_sites: bool,
    pinned_abi: crate::pinned_abi::PinnedGprAbi,
    ras_hints: &gndli_core::FastMap<u64, crate::tier2_ras::RasSiteHint>,
    huge_shift: u8,
) -> Result<Tier1CompiledMeta, JitError> {
    if !opt.has_compilable_prefix {
        return Err(JitError::UnsupportedBlock {
            pc: opt.entry_pc,
            reason: "leading instruction requires tier0 fallback",
        });
    }
    let hook_site = compile_opt_tier1_x86_into(
        opt,
        scratch,
        false,
        need_trap_sites,
        pinned_abi,
        ras_hints,
        huge_shift,
    )?;
    let min_regs_bytes = if pinned_abi.is_active() {
        opt.min_regs_bytes.max(pinned_abi.min_regs_bytes)
    } else {
        opt.min_regs_bytes
    };
    Ok(Tier1CompiledMeta {
        insn_count: opt.insts.len() as u16,
        opt_op_count: opt.opt_op_count,
        min_regs_bytes,
        min_unique_bytes: opt.min_unique_bytes,
        hook_site,
    })
}

/// Compiles a pre-optimized [`OptBlock`] to a standalone [`Tier1Artifact`] (with entry bounds
/// checks enabled for callers constructing raw `JitContext`s in tests).
#[cfg(test)]
pub(crate) fn compile_opt_tier1_x86(opt: OptBlock) -> Result<Tier1Artifact, JitError> {
    let mut scratch = Tier1Scratch::default();
    let empty_ras = gndli_core::new_fast_map();
    let hook_site = compile_opt_tier1_x86_into(
        &opt,
        &mut scratch,
        true,
        true,
        crate::pinned_abi::PinnedGprAbi::NONE,
        &empty_ras,
        0,
    )?;
    Ok(Tier1Artifact {
        code: scratch.asm.code().to_vec(),
        opt,
        hook_site,
        pending_exits: scratch.pending_exits,
        trap_sites: scratch.trap_sites,
    })
}

/// Restores `RSP` and all 5 callee-saved registers pushed by the Tier-1 `x86_64` prologue.
#[inline]
pub(crate) fn emit_epilogue_pops(asm: &mut X64Asm) {
    asm.add_ri(Reg::Rsp, FRAME_BYTES);
    asm.pop(Reg::R15);
    asm.pop(Reg::Rbx);
    asm.pop(Reg::R14);
    asm.pop(Reg::R13);
    asm.pop(Reg::R12);
}

fn compile_opt_tier1_x86_into(
    opt: &OptBlock,
    scratch: &mut Tier1Scratch,
    check_bounds: bool,
    need_trap_sites: bool,
    pinned_abi: crate::pinned_abi::PinnedGprAbi,
    ras_hints: &gndli_core::FastMap<u64, crate::tier2_ras::RasSiteHint>,
    huge_shift: u8,
) -> Result<PatchableHookSite, JitError> {
    let has_popcnt = std::is_x86_feature_detected!("popcnt");
    let pinned_active = pinned_abi.is_active();
    scratch.asm.reset();
    scratch.cold_direct.clear();
    scratch.cold_bailouts.clear();
    scratch.pending_exits.clear();
    scratch.trap_sites.clear();
    let asm = &mut scratch.asm;

    let budget_exit_lbl = asm.new_label();
    let bounds_bail_lbl = check_bounds.then(|| asm.new_label());
    let epilogue_lbl = asm.new_label();
    let epilogue_no_flush_lbl = asm.new_label();
    let smc_exit_lbl = asm.new_label();

    let block_has_store = opt.insts.iter().any(|i| {
        matches!(
            i.kind,
            OptInstKind::Ops {
                has_store: true,
                ..
            }
        )
    });

    // --- Prologue ---
    asm.push(Reg::R12);
    asm.push(Reg::R13);
    asm.push(Reg::R14);
    asm.push(Reg::Rbx);
    asm.push(Reg::R15);
    asm.sub_ri(Reg::Rsp, FRAME_BYTES);
    asm.mov_rr(Reg::R12, Reg::Rdi);
    if pinned_active {
        asm.mov_rr(Reg::Rbx, Reg::Rsi);
        asm.mov_rr(Reg::R15, Reg::Rdx);
        asm.store_u(Reg::Rsp, PIN_STACK_OFFS[0], Reg::Rcx, 8);
        asm.store_u(Reg::Rsp, PIN_STACK_OFFS[1], Reg::R8, 8);
        asm.store_u(Reg::Rsp, PIN_STACK_OFFS[2], Reg::R9, 8);
    }
    asm.load_u(Reg::R13, Reg::R12, ctx_off::REGS_PTR as i32, 8);
    if opt.min_unique_bytes > 0 {
        asm.load_u(Reg::R14, Reg::R12, ctx_off::UNIQUE_PTR as i32, 8);
    }
    if block_has_store {
        asm.store_m32_imm(Reg::Rsp, SMC_PENDING_OFF, 0);
    }

    // Optional entry buffer-bounds check (elided when `JitEngine` pre-sizes `regs`/`unique`).
    if let Some(bail_lbl) = bounds_bail_lbl {
        if opt.min_regs_bytes > 0 {
            asm.mov_ri64(Reg::Rax, opt.min_regs_bytes as u64);
            asm.cmp_m64_r(Reg::R12, ctx_off::REGS_LEN as i32, Reg::Rax);
            asm.jcc(Cc::B, bail_lbl);
        }
        if opt.min_unique_bytes > 0 {
            asm.mov_ri64(Reg::Rax, opt.min_unique_bytes as u64);
            asm.cmp_m64_r(Reg::R12, ctx_off::UNIQUE_LEN as i32, Reg::Rax);
            asm.jcc(Cc::B, bail_lbl);
        }
    }

    // Budget check before executing any instruction in this block.
    let needed = opt.insts.len() as i32;
    asm.cmp_m64_imm(Reg::R12, ctx_off::ICOUNT_BUDGET as i32, needed);
    asm.jcc(Cc::B, budget_exit_lbl);

    // Zero-overhead patchable breakpoint hook site (inactive nop5+nop3, 8-byte aligned).
    asm.xor_r32(Reg::Rax, Reg::Rax);
    asm.mov_rr(Reg::Rdi, Reg::R12);
    let hook_site = emit_patchable_hook_site(asm.buf_mut());
    let hook_ok = asm.new_label();
    asm.test_r32(Reg::Rax, Reg::Rax);
    asm.jcc(Cc::E, hook_ok);
    asm.store_u(Reg::R12, ctx_off::EXIT_REASON as i32, Reg::Rax, 4);
    asm.mov_ri64(Reg::Rdx, opt.entry_pc);
    asm.store_u(Reg::R12, ctx_off::NEXT_PC as i32, Reg::Rdx, 8);
    asm.store_m32_imm(
        Reg::R12,
        ctx_off::NEXT_CTX_W0 as i32,
        opt.entry_ctx.words[0],
    );
    asm.jmp(epilogue_lbl);
    asm.bind(hook_ok);

    let mut last_trap_end: u32 = 0;
    let mut emit_state = EmitState {
        cold_direct: &mut scratch.cold_direct,
        cold_bailouts: &mut scratch.cold_bailouts,
        op_labels: &mut scratch.op_labels,
        op_is_target: &mut scratch.op_is_target,
        cache: RegValCache::with_pinned_abi(pinned_abi),
        ras_hints,
        epilogue_lbl,
        epilogue_no_flush_lbl,
        smc_exit_lbl,
        has_popcnt,
        fast_tlb: !check_bounds,
        huge_shift: if check_bounds { 0 } else { huge_shift },
    };

    for inst in &opt.insts {
        emit_inst(asm, inst, opt, &mut emit_state);
        if need_trap_sites {
            let cur_end = asm.offset() as u32;
            if cur_end > last_trap_end {
                scratch.trap_sites.push(TrapSiteRecord {
                    native_end_off: cur_end,
                    guest_pc: inst.pc,
                    pcode_sub_idx: 0,
                    insns_retired_in_passage: inst.insn_index,
                    live_reg_flush_id: 0,
                });
                last_trap_end = cur_end;
            }
        }
    }

    // Normal fall-through exit (chainable unless trailing instruction bailed out; any trailing
    // store already checked `SMC_PENDING_OFF` at the end of `emit_inst`).
    if let Some(tail) = opt.insts.last()
        && matches!(tail.kind, OptInstKind::Ops { .. })
    {
        let ft_lbl = asm.new_label();
        asm.jmp(ft_lbl);
        scratch.cold_direct.push(ColdDirectX64 {
            label: ft_lbl,
            target_pc: opt.fallthrough_pc,
            ctx_w0: opt.fallthrough_ctx_w0,
            retired: opt.insts.len() as u32,
            check_smc: false,
            ras_call: None,
        });
    }

    // Always guard RAS pushes on the live `IBTC_CTX_W0` (ring entries carry no context).
    let ras_ctx_check = Some(opt.entry_ctx.words[0]);

    // --- Cold direct-chainable exit stubs ---
    for &exit in &scratch.cold_direct {
        asm.bind(exit.label);
        emit_commit_counts(asm, exit.retired, pinned_active);
        let chain_budget_zero = asm.new_label();
        let smc_stub = exit.check_smc.then(|| asm.new_label());
        if let Some(smc_lbl) = smc_stub {
            // Never chain across an SMC event so the dispatcher immediately invalidates stale code.
            asm.cmp_m32_imm(Reg::Rsp, SMC_PENDING_OFF, 0);
            asm.jcc(Cc::Ne, smc_lbl);
        }
        if let Some((ft_pc, site_id)) = exit.ras_call {
            crate::tier2_ras::emit_tier1_x86_ras_push(asm, ft_pc, site_id, ras_ctx_check);
        }
        if smc_stub.is_some() || exit.ras_call.is_some() || exit.retired == 0 {
            asm.cmp_m64_imm(Reg::R12, ctx_off::ICOUNT_BUDGET as i32, 0);
            asm.jcc(Cc::E, chain_budget_zero);
        } else {
            // `sub [r12 + ICOUNT_BUDGET], retired` already set ZF iff `ICOUNT_BUDGET == 0`.
            asm.jcc(Cc::E, chain_budget_zero);
        }
        // Restore uniform `CallConv::Tail` frame with `(rdi=ctx, rsi..r9=g0..g4)` and tail-jump.
        crate::pinned_abi::emit_x86_pinned_tail_args(asm, pinned_abi, PIN_STACK_OFFS);
        emit_epilogue_pops(asm);
        let placeholder_off = asm.nop_pad(8);
        let fallback_off = asm.offset();
        asm.mov_ri64(Reg::Rax, exit.target_pc);
        asm.store_u(Reg::Rdi, ctx_off::NEXT_PC as i32, Reg::Rax, 8);
        asm.store_m32_imm(Reg::Rdi, ctx_off::NEXT_CTX_W0 as i32, exit.ctx_w0);
        if pinned_active {
            asm.load_u(
                Reg::Rax,
                Reg::Rdi,
                crate::abi::shadow_frame_off::PINNED_EXIT_TRAMP as i32,
                8,
            );
            asm.jmp_r(Reg::Rax);
        } else {
            asm.xor_r32(Reg::Rax, Reg::Rax); // JitExitReason::NextBlock = 0
            asm.store_u(Reg::Rdi, ctx_off::EXIT_REASON as i32, Reg::Rax, 4);
            asm.ret();
        }
        scratch.pending_exits.push(PendingChainExit {
            target_pc: exit.target_pc,
            target_ctx_w0_xor: exit.ctx_w0 ^ opt.entry_ctx.words[0],
            placeholder_off,
            fallback_off,
        });

        if let Some(smc_lbl) = smc_stub {
            asm.bind(smc_lbl);
            asm.mov_ri64(Reg::Rax, exit.target_pc);
            asm.store_u(Reg::R12, ctx_off::NEXT_PC as i32, Reg::Rax, 8);
            asm.store_m32_imm(Reg::R12, ctx_off::NEXT_CTX_W0 as i32, exit.ctx_w0);
            asm.jmp(smc_exit_lbl);
        }

        asm.bind(chain_budget_zero);
        asm.mov_ri64(Reg::Rax, exit.target_pc);
        asm.store_u(Reg::R12, ctx_off::NEXT_PC as i32, Reg::Rax, 8);
        asm.store_m32_imm(Reg::R12, ctx_off::NEXT_CTX_W0 as i32, exit.ctx_w0);
        asm.mov_ri32(Reg::Rax, JitExitReason::BudgetExhausted as u32);
        asm.store_u(Reg::R12, ctx_off::EXIT_REASON as i32, Reg::Rax, 4);
        asm.jmp(epilogue_lbl);
    }

    // --- Cold bailout stubs ---
    for &(lbl, inst_pc, ctx_w0, retired) in &scratch.cold_bailouts {
        asm.bind(lbl);
        emit_commit_counts(asm, retired, pinned_active);
        asm.mov_ri64(Reg::Rax, inst_pc);
        asm.store_u(Reg::R12, ctx_off::NEXT_PC as i32, Reg::Rax, 8);
        asm.store_m32_imm(Reg::R12, ctx_off::NEXT_CTX_W0 as i32, ctx_w0);
        asm.mov_ri32(Reg::Rax, JitExitReason::BailoutToInterp as u32);
        asm.store_u(Reg::R12, ctx_off::EXIT_REASON as i32, Reg::Rax, 4);
        asm.jmp(epilogue_lbl);
    }

    // --- Shared budget-exhausted exit ---
    asm.bind(budget_exit_lbl);
    asm.mov_ri64(Reg::Rax, opt.entry_pc);
    asm.store_u(Reg::R12, ctx_off::NEXT_PC as i32, Reg::Rax, 8);
    asm.store_m32_imm(
        Reg::R12,
        ctx_off::NEXT_CTX_W0 as i32,
        opt.entry_ctx.words[0],
    );
    asm.mov_ri32(Reg::Rax, JitExitReason::BudgetExhausted as u32);
    asm.store_u(Reg::R12, ctx_off::EXIT_REASON as i32, Reg::Rax, 4);
    asm.jmp(epilogue_lbl);

    // --- Optional buffer-bounds bailout ---
    if let Some(bail_lbl) = bounds_bail_lbl {
        asm.bind(bail_lbl);
        asm.mov_ri64(Reg::Rax, opt.entry_pc);
        asm.store_u(Reg::R12, ctx_off::NEXT_PC as i32, Reg::Rax, 8);
        asm.store_m32_imm(
            Reg::R12,
            ctx_off::NEXT_CTX_W0 as i32,
            opt.entry_ctx.words[0],
        );
        asm.mov_ri32(Reg::Rax, JitExitReason::BailoutToInterp as u32);
        asm.store_u(Reg::R12, ctx_off::EXIT_REASON as i32, Reg::Rax, 4);
        asm.jmp(epilogue_lbl);
    }

    // --- Shared SMC exit (next_pc, next_ctx_w0, counts already committed) ---
    asm.bind(smc_exit_lbl);
    asm.mov_ri32(Reg::Rax, JitExitReason::Smc as u32);
    asm.store_u(Reg::R12, ctx_off::EXIT_REASON as i32, Reg::Rax, 4);
    asm.jmp(epilogue_lbl);

    // --- Common epilogue (flushes pinned GPRs to `regs_ptr`, returns eax) ---
    asm.bind(epilogue_lbl);
    crate::pinned_abi::emit_x86_pinned_flush_all(asm, pinned_abi, PIN_STACK_OFFS);
    asm.bind(epilogue_no_flush_lbl);
    emit_epilogue_pops(asm);
    asm.ret();

    let _code = asm
        .finish_in_place()
        .map_err(|reason| JitError::CompileFailed {
            tier: "tier1",
            pc: opt.entry_pc,
            detail: reason.to_string(),
        })?;

    Ok(hook_site)
}

struct EmitState<'a> {
    cold_direct: &'a mut Vec<ColdDirectX64>,
    cold_bailouts: &'a mut Vec<(Label, u64, u32, u32)>,
    op_labels: &'a mut Vec<Label>,
    op_is_target: &'a mut Vec<bool>,
    cache: RegValCache,
    ras_hints: &'a gndli_core::FastMap<u64, crate::tier2_ras::RasSiteHint>,
    epilogue_lbl: Label,
    epilogue_no_flush_lbl: Label,
    smc_exit_lbl: Label,
    has_popcnt: bool,
    fast_tlb: bool,
    huge_shift: u8,
}

fn emit_inst(asm: &mut X64Asm, inst: &OptInst, opt: &OptBlock, state: &mut EmitState<'_>) {
    let retired_before = u32::from(inst.insn_index);
    let retired_after = retired_before + 1;
    let OptInstKind::Ops {
        ops,
        undo_slots,
        has_store,
        ..
    } = &inst.kind
    else {
        let lbl = asm.new_label();
        asm.jmp(lbl);
        state
            .cold_bailouts
            .push((lbl, inst.pc, opt.entry_ctx.words[0], retired_before));
        state.cache.invalidate_all();
        return;
    };

    // If any op uses PopCount and host lacks POPCNT, bail cleanly at instruction start.
    if !state.has_popcnt
        && ops.iter().any(|op| {
            matches!(
                op,
                OptOp::Alu {
                    op: PcodeOp::PopCount,
                    ..
                }
            )
        })
    {
        let lbl = asm.new_label();
        asm.jmp(lbl);
        state
            .cold_bailouts
            .push((lbl, inst.pc, opt.entry_ctx.words[0], retired_before));
        state.cache.invalidate_all();
        return;
    }

    // Save undo slots for instruction-atomic fault/bailout rollback.
    for (u_idx, slot) in undo_slots.iter().enumerate() {
        state.cache.load_no_insert(
            asm,
            Reg::Rax,
            OptOperand::Reg {
                offset: slot.reg_offset,
                size: slot.size,
            },
        );
        asm.store_u(Reg::Rsp, (u_idx as i32) * 8, Reg::Rax, 8);
    }

    let mut has_intra_branch = false;
    let mut has_store_span = false;
    for op in ops {
        match *op {
            OptOp::Branch {
                target: BranchTarget::IntraOp(_),
            }
            | OptOp::CBranch {
                target: BranchTarget::IntraOp(_),
                ..
            } => has_intra_branch = true,
            OptOp::StoreRamSpan { .. } => has_store_span = true,
            _ => {}
        }
    }
    let allow_wb = !has_intra_branch && !has_store_span;
    if has_intra_branch {
        state.op_labels.clear();
        state.op_is_target.clear();
        state.op_labels.reserve(ops.len() + 1);
        state.op_is_target.resize(ops.len() + 1, false);
        for _ in 0..=ops.len() {
            state.op_labels.push(asm.new_label());
        }
        for op in ops {
            if let OptOp::Branch {
                target: BranchTarget::IntraOp(t),
            }
            | OptOp::CBranch {
                target: BranchTarget::IntraOp(t),
                ..
            } = *op
                && t <= ops.len()
            {
                state.op_is_target[t] = true;
            }
        }
    }

    let fault_rollback_lbl = asm.new_label();
    let bail_rollback_lbl = asm.new_label();
    let mut used_fault_rollback = false;
    let mut used_bail_rollback = false;

    let mut op_idx = 0usize;
    while op_idx < ops.len() {
        let op = ops[op_idx];
        if has_intra_branch {
            if state.op_is_target[op_idx] {
                state.cache.invalidate_all();
            }
            asm.bind(state.op_labels[op_idx]);
        }
        // Fuse compare/`BoolNegate` writing a dead `Unique` immediately consumed by `CBranch`.
        if let OptOp::Alu {
            op: cmp_op,
            dst:
                OptDest::Unique {
                    offset: uoff,
                    size: usz,
                },
            lhs,
            rhs,
        } = op
            && op_idx + 1 < ops.len()
            && !(has_intra_branch && state.op_is_target[op_idx + 1])
            && let OptOp::CBranch {
                target,
                cond:
                    OptOperand::Unique {
                        offset: coff,
                        size: csz,
                    },
            } = ops[op_idx + 1]
            && uoff == coff
            && usz == csz
            && unique_dead_after(&ops[op_idx + 2..], uoff, usz)
            && let Some(cc) = try_emit_fused_cmp_cc(asm, &mut state.cache, cmp_op, lhs, rhs)
        {
            match target {
                BranchTarget::IntraOp(t) => asm.jcc(cc, state.op_labels[t]),
                BranchTarget::ExternalPc(pc) => {
                    let lbl = asm.new_label();
                    asm.jcc(cc, lbl);
                    state.cold_direct.push(ColdDirectX64 {
                        label: lbl,
                        target_pc: pc,
                        ctx_w0: inst.next_ctx_w0,
                        retired: retired_after,
                        check_smc: *has_store,
                        ras_call: None,
                    });
                }
            }
            op_idx += 2;
            continue;
        }
        op_idx += 1;
        match op {
            OptOp::Alu {
                op: opcode,
                dst,
                lhs,
                rhs,
            } => {
                if matches!(opcode, PcodeOp::Copy | PcodeOp::IntZExt)
                    && dst.size() == lhs.size()
                    && let Some(cached) = state.cache.lookup_exact_reg(lhs)
                {
                    state.cache.store(asm, dst, cached, allow_wb);
                } else {
                    emit_alu(asm, &mut state.cache, opcode, dst.size(), lhs, rhs);
                    state.cache.store(asm, dst, Reg::Rax, allow_wb);
                }
            }
            OptOp::SubPiece {
                dst,
                src,
                byte_offset,
            } => {
                let shift = u32::from(byte_offset) * 8;
                if shift >= 64 {
                    asm.xor_r32(Reg::Rax, Reg::Rax);
                } else {
                    state.cache.load(asm, Reg::Rax, src);
                    if shift > 0 {
                        asm.shr_imm(Reg::Rax, shift as u8);
                    }
                    asm.zext_in_place(Reg::Rax, dst.size());
                }
                state.cache.store(asm, dst, Reg::Rax, allow_wb);
            }
            OptOp::UMulHi { dst, lhs, rhs } => {
                state.cache.load(asm, Reg::Rax, lhs);
                let rhs_reg = if let Some(r) = state.cache.lookup_exact_reg(rhs) {
                    r
                } else {
                    state.cache.load(asm, Reg::Rcx, rhs);
                    Reg::Rcx
                };
                asm.mul_r(rhs_reg);
                asm.zext_in_place(Reg::Rdx, dst.size());
                state.cache.store(asm, dst, Reg::Rdx, allow_wb);
            }
            OptOp::LoadRam { dst, addr } => {
                used_fault_rollback = true;
                let mctx = MemEmitCtx {
                    fast_tlb: state.fast_tlb,
                    huge_shift: state.huge_shift,
                    fault_lbl: fault_rollback_lbl,
                    inst_pc: inst.pc,
                };
                emit_load_ram(asm, &mut state.cache, dst, addr, allow_wb, mctx);
            }
            OptOp::StoreRam { addr, val } => {
                used_fault_rollback = true;
                let mctx = MemEmitCtx {
                    fast_tlb: state.fast_tlb,
                    huge_shift: state.huge_shift,
                    fault_lbl: fault_rollback_lbl,
                    inst_pc: inst.pc,
                };
                emit_store_ram(asm, &mut state.cache, addr, val, mctx);
            }
            OptOp::LoadRamPair {
                addr,
                dst_lo,
                dst_hi,
            } => {
                used_fault_rollback = true;
                let mctx = MemEmitCtx {
                    fast_tlb: state.fast_tlb,
                    huge_shift: state.huge_shift,
                    fault_lbl: fault_rollback_lbl,
                    inst_pc: inst.pc,
                };
                emit_load_ram_pair(
                    asm,
                    &mut state.cache,
                    (dst_lo, dst_hi),
                    addr,
                    allow_wb,
                    mctx,
                );
            }
            OptOp::StoreRamPair { addr, lo, hi } => {
                used_fault_rollback = true;
                let mctx = MemEmitCtx {
                    fast_tlb: state.fast_tlb,
                    huge_shift: state.huge_shift,
                    fault_lbl: fault_rollback_lbl,
                    inst_pc: inst.pc,
                };
                emit_store_ram_pair(asm, &mut state.cache, addr, (lo, hi), mctx);
            }
            OptOp::StoreRamQuad { addr, words } => {
                used_fault_rollback = true;
                let mctx = MemEmitCtx {
                    fast_tlb: state.fast_tlb,
                    huge_shift: state.huge_shift,
                    fault_lbl: fault_rollback_lbl,
                    inst_pc: inst.pc,
                };
                emit_store_ram_quad(asm, &mut state.cache, addr, words, mctx);
            }
            OptOp::StoreRamSpan {
                addr,
                src_unique,
                byte_len,
            } => {
                used_fault_rollback = true;
                let mctx = MemEmitCtx {
                    fast_tlb: state.fast_tlb,
                    huge_shift: state.huge_shift,
                    fault_lbl: fault_rollback_lbl,
                    inst_pc: inst.pc,
                };
                emit_store_ram_span(asm, &mut state.cache, addr, src_unique, byte_len, mctx);
            }
            OptOp::BailIfNonZero { cond } => {
                used_bail_rollback = true;
                let r = if let Some(cached) = state.cache.lookup_exact_reg(cond) {
                    cached
                } else {
                    state.cache.load(asm, Reg::Rax, cond);
                    Reg::Rax
                };
                asm.test_rr(r, r);
                asm.jcc(Cc::Ne, bail_rollback_lbl);
            }
            OptOp::UDiv128 {
                dst_q,
                dst_r,
                lo,
                hi,
                div,
            } => {
                used_fault_rollback = true;
                emit_div128(
                    asm,
                    &mut state.cache,
                    false,
                    (dst_q, dst_r),
                    (lo, hi, div),
                    allow_wb,
                    (fault_rollback_lbl, inst.pc),
                );
            }
            OptOp::SDiv128 {
                dst_q,
                dst_r,
                lo,
                hi,
                div,
            } => {
                used_fault_rollback = true;
                emit_div128(
                    asm,
                    &mut state.cache,
                    true,
                    (dst_q, dst_r),
                    (lo, hi, div),
                    allow_wb,
                    (fault_rollback_lbl, inst.pc),
                );
            }
            OptOp::Float { .. }
            | OptOp::FloatExt { .. }
            | OptOp::VecFloat { .. }
            | OptOp::RvvOp { .. }
            | OptOp::AvxGather { .. }
            | OptOp::VecInt { .. }
            | OptOp::VecMem { .. } => {
                used_bail_rollback = true;
                asm.jmp(bail_rollback_lbl);
            }
            OptOp::CallOtherInline {
                inst_pc,
                fallthrough_pc,
                next_ctx_w0,
            } => {
                emit_callother_inline(
                    asm,
                    &mut state.cache,
                    CallOtherEmitArgs {
                        inst_pc,
                        fallthrough_pc,
                        next_ctx_w0,
                        retired_before,
                        epilogue_no_flush_lbl: state.epilogue_no_flush_lbl,
                    },
                );
            }
            OptOp::FastSysreg {
                kind,
                cap_mask,
                dst,
                val,
            } => {
                used_bail_rollback = true;
                crate::tier1_x86_ext::emit_fast_sysreg(
                    asm,
                    &mut state.cache,
                    crate::tier1_x86_ext::FastSysregEmitArgs {
                        kind,
                        cap_mask,
                        dst,
                        val,
                        retired_before,
                        allow_wb,
                        bail_lbl: bail_rollback_lbl,
                    },
                );
            }
            OptOp::CsrAccess {
                space,
                byte_offset,
                dst,
                val,
                size,
            } => {
                used_fault_rollback = true;
                emit_csr_access(
                    asm,
                    &mut state.cache,
                    CsrEmitArgs {
                        space,
                        byte_offset,
                        dst,
                        val,
                        size,
                        allow_wb,
                        fault_lbl: fault_rollback_lbl,
                        inst_pc: inst.pc,
                    },
                );
            }
            OptOp::ZeroCacheLine { addr } => {
                used_fault_rollback = true;
                let mctx = MemEmitCtx {
                    fast_tlb: state.fast_tlb,
                    huge_shift: state.huge_shift,
                    fault_lbl: fault_rollback_lbl,
                    inst_pc: inst.pc,
                };
                emit_zero_cache_line(asm, &mut state.cache, addr, mctx);
            }
            OptOp::LoadSpace { dst, space, addr } => {
                used_fault_rollback = true;
                state.cache.load(asm, Reg::Rdx, addr);
                state.cache.before_possible_call(asm);
                asm.mov_rr(Reg::Rdi, Reg::R12);
                asm.mov_ri32(Reg::Rsi, u32::from(space.0));
                asm.mov_ri32(Reg::Rcx, u32::from(dst.size()));
                emit_store_next_pc(asm, inst.pc);
                asm.load_u(Reg::Rax, Reg::R12, ctx_off::HELPER_TABLE as i32, 8);
                asm.call_mem(Reg::Rax, helper_off::SPACE_LOAD as i32);
                asm.cmp_m32_imm(Reg::R12, ctx_off::EXIT_REASON as i32, 0);
                asm.jcc(Cc::Ne, fault_rollback_lbl);
                asm.zext_in_place(Reg::Rax, dst.size());
                state.cache.store(asm, dst, Reg::Rax, allow_wb);
            }
            OptOp::StoreSpace { space, addr, val } => {
                used_fault_rollback = true;
                state.cache.load(asm, Reg::Rdx, addr);
                state.cache.load(asm, Reg::Rcx, val);
                state.cache.before_possible_call(asm);
                asm.mov_rr(Reg::Rdi, Reg::R12);
                asm.mov_ri32(Reg::Rsi, u32::from(space.0));
                asm.mov_ri32(Reg::R8, u32::from(val.size()));
                emit_store_next_pc(asm, inst.pc);
                asm.load_u(Reg::Rax, Reg::R12, ctx_off::HELPER_TABLE as i32, 8);
                asm.call_mem(Reg::Rax, helper_off::SPACE_STORE as i32);
                emit_check_store_status(asm, fault_rollback_lbl);
            }
            OptOp::DivRem {
                op: opcode,
                dst,
                lhs,
                rhs,
            } => {
                used_bail_rollback = true;
                emit_div_rem(
                    asm,
                    &mut state.cache,
                    opcode,
                    dst,
                    (lhs, rhs),
                    allow_wb,
                    bail_rollback_lbl,
                );
            }
            OptOp::Branch { target } => match target {
                BranchTarget::IntraOp(t) => {
                    asm.jmp(state.op_labels[t]);
                    state.cache.invalidate_all();
                }
                BranchTarget::ExternalPc(pc) => {
                    let lbl = asm.new_label();
                    asm.jmp(lbl);
                    let ras_call = match state.ras_hints.get(&inst.pc).copied() {
                        Some(crate::tier2_ras::RasSiteHint::Call {
                            fallthrough_pc,
                            site_id,
                        }) => Some((fallthrough_pc, site_id)),
                        _ => None,
                    };
                    state.cold_direct.push(ColdDirectX64 {
                        label: lbl,
                        target_pc: pc,
                        ctx_w0: inst.next_ctx_w0,
                        retired: retired_after,
                        check_smc: *has_store,
                        ras_call,
                    });
                    state.cache.invalidate_all();
                }
            },
            OptOp::CBranch { target, cond } => {
                let r = if let Some(cached) = state.cache.lookup_exact_reg(cond) {
                    cached
                } else {
                    state.cache.load(asm, Reg::Rax, cond);
                    Reg::Rax
                };
                asm.test_rr(r, r);
                match target {
                    BranchTarget::IntraOp(t) => asm.jcc(Cc::Ne, state.op_labels[t]),
                    BranchTarget::ExternalPc(pc) => {
                        let lbl = asm.new_label();
                        asm.jcc(Cc::Ne, lbl);
                        state.cold_direct.push(ColdDirectX64 {
                            label: lbl,
                            target_pc: pc,
                            ctx_w0: inst.next_ctx_w0,
                            retired: retired_after,
                            check_smc: *has_store,
                            ras_call: None,
                        });
                    }
                }
            }
            OptOp::BranchInd { target } => {
                let pinned_abi = state.cache.pinned_abi();
                let ras_hint = state.ras_hints.get(&inst.pc).copied();
                emit_branch_ind(
                    asm,
                    &mut state.cache,
                    target,
                    DynExitCtx {
                        addr_mask: opt.addr_mask,
                        entry_ctx_w0: opt.entry_ctx.words[0],
                        next_ctx_w0: inst.next_ctx_w0,
                        retired_after,
                        smc_exit_lbl: state.smc_exit_lbl,
                        epilogue_lbl: state.epilogue_lbl,
                        check_smc: *has_store,
                        pinned_abi,
                        ras_hint,
                    },
                );
                state.cache.invalidate_all();
            }
            OptOp::ArmBranchInd {
                target,
                tmode,
                tmode_bit,
            } => {
                let pinned_abi = state.cache.pinned_abi();
                let ras_hint = state.ras_hints.get(&inst.pc).copied();
                emit_arm_branch_ind(
                    asm,
                    &mut state.cache,
                    target,
                    tmode,
                    tmode_bit,
                    DynExitCtx {
                        addr_mask: opt.addr_mask,
                        entry_ctx_w0: opt.entry_ctx.words[0],
                        next_ctx_w0: inst.next_ctx_w0,
                        retired_after,
                        smc_exit_lbl: state.smc_exit_lbl,
                        epilogue_lbl: state.epilogue_lbl,
                        check_smc: *has_store,
                        pinned_abi,
                        ras_hint,
                    },
                );
                state.cache.invalidate_all();
            }
        }
    }

    if has_intra_branch {
        if state.op_is_target[ops.len()] {
            state.cache.invalidate_all();
        }
        asm.bind(state.op_labels[ops.len()]);
    }
    state.cache.clear_uniques();

    let pinned_active = state.cache.pinned_abi().is_active();
    if *has_store {
        let no_smc = asm.new_label();
        asm.cmp_m32_imm(Reg::Rsp, SMC_PENDING_OFF, 0);
        asm.jcc(Cc::E, no_smc);
        emit_commit_counts(asm, retired_after, pinned_active);
        asm.mov_ri64(Reg::Rax, inst.fallthrough_pc);
        asm.store_u(Reg::R12, ctx_off::NEXT_PC as i32, Reg::Rax, 8);
        asm.store_m32_imm(Reg::R12, ctx_off::NEXT_CTX_W0 as i32, inst.next_ctx_w0);
        asm.jmp(state.smc_exit_lbl);
        asm.bind(no_smc);
    }

    if used_fault_rollback || used_bail_rollback {
        let skip_handlers = asm.new_label();
        asm.jmp(skip_handlers);
        if used_fault_rollback {
            asm.bind(fault_rollback_lbl);
            emit_restore_undo(asm, &state.cache, undo_slots);
            emit_commit_counts(asm, retired_before, pinned_active);
            asm.mov_ri64(Reg::Rdx, inst.pc);
            asm.store_u(Reg::R12, ctx_off::NEXT_PC as i32, Reg::Rdx, 8);
            asm.store_m32_imm(
                Reg::R12,
                ctx_off::NEXT_CTX_W0 as i32,
                opt.entry_ctx.words[0],
            );
            asm.load_u(Reg::Rax, Reg::R12, ctx_off::EXIT_REASON as i32, 4);
            asm.jmp(state.epilogue_lbl);
        }
        if used_bail_rollback {
            asm.bind(bail_rollback_lbl);
            emit_restore_undo(asm, &state.cache, undo_slots);
            let lbl = asm.new_label();
            asm.jmp(lbl);
            state
                .cold_bailouts
                .push((lbl, inst.pc, opt.entry_ctx.words[0], retired_before));
        }
        asm.bind(skip_handlers);
    }
}
