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

use cit::{
    BranchPatchKind, PatchableHookSite, TrapSiteRecord, emit_patchable_hook_site,
    emit_patchable_x86_jmp_rel32,
};
#[cfg(test)]
use gndli_lift::BasicBlock;
use gndli_sleigh::{ContextState, IsaInfo, PcodeOp};

use crate::abi::{
    GUEST_PAGE_OFFSET_MASK, GUEST_PAGE_SIZE, GUEST_PAGE_TAG_MASK, JitExitReason, STORE_STATUS_SMC,
    ctx_off, helper_off, tlb_off,
};
use crate::error::JitError;
use crate::pcode_opt::{
    BranchTarget, LowerPolicy, MAX_UNDO_SLOTS, OptBlock, OptDest, OptInst, OptInstKind, OptOp,
    OptOperand, OptOptions, UndoSlot, optimize_decoded_with_policy,
};
use crate::tier1_cache::{RegValCache, Tier1CompiledMeta, Tier1Scratch};
use crate::tier1_x86_ext::{
    DynExitCtx, emit_alu, emit_arm_branch_ind, emit_branch_ind, emit_div_rem, emit_div128,
    emit_load_ram_pair, emit_store_ram_pair, emit_store_ram_quad, emit_store_ram_span,
    emit_zero_cache_line,
};
use crate::x86_asm::{Cc, Label, Reg, X64Asm};

/// Fixed stack frame allocation (`16 * 8` undo slots + `16` bytes `smc_pending`/pad = `144` bytes).
///
/// With 5 callee-saved pushes (`r12, r13, r14, rbx, r15` = `40` B) + return address (`8` B),
/// `48 + 144 = 192` is a multiple of 16, maintaining SysV ABI stack alignment before every `call`.
pub(super) const FRAME_BYTES: i32 = (MAX_UNDO_SLOTS as i32) * 8 + 16;

/// Stack offset of the `u32` `smc_pending` flag (`[rsp + 128]`).
pub(super) const SMC_PENDING_OFF: i32 = (MAX_UNDO_SLOTS as i32) * 8;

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

/// Finalizes all pending patchable exit jumps from borrowed code/exit slices into a staging slice.
pub(crate) fn finalize_tier1_relocs_slice(
    dst: &mut [u8],
    rx_ptr: *const u8,
    code: &[u8],
    pending_exits: &[PendingChainExit],
) -> Result<Vec<ResolvedChainExit>, JitError> {
    dst.copy_from_slice(code);
    let rx_base = rx_ptr.addr();
    let mut resolved = Vec::with_capacity(pending_exits.len());
    for exit in pending_exits {
        let slice = dst
            .get_mut(exit.placeholder_off..exit.placeholder_off + 8)
            .ok_or_else(|| {
                JitError::Reloc("tier1 chain placeholder exceeds slot length".to_string())
            })?;
        let site = emit_patchable_x86_jmp_rel32(
            slice,
            rx_base.wrapping_add(exit.placeholder_off),
            rx_base.wrapping_add(exit.fallback_off),
        )
        .map_err(|err| JitError::Chain(err.to_string()))?;
        resolved.push(ResolvedChainExit {
            target_pc: exit.target_pc,
            target_ctx_w0_xor: exit.target_ctx_w0_xor,
            patch_offset: exit.placeholder_off + site.patch_offset,
            kind: site.kind,
            fallback_offset: exit.fallback_off,
        });
    }
    Ok(resolved)
}

/// Finalizes all pending patchable exit jumps inside a `try_alloc_exec_with_class` staging slice.
#[cfg(test)]
pub(crate) fn finalize_tier1_relocs(
    dst: &mut [u8],
    rx_ptr: *const u8,
    artifact: &Tier1Artifact,
) -> Result<Vec<ResolvedChainExit>, JitError> {
    finalize_tier1_relocs_slice(dst, rx_ptr, &artifact.code, &artifact.pending_exits)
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

/// Optimizes `scratch.insts` and compiles directly into `scratch` with zero `Vec<u8>` code copies.
///
/// Elides entry `REGS_LEN`/`UNIQUE_LEN` bounds checks because `JitEngine` statically sizes both
/// buffers to at least `JitCodeCache::max_{regs,unique}_bytes()` before every invocation.
pub(crate) fn compile_tier1_scratch_insts(
    scratch: &mut Tier1Scratch,
    entry_ctx: ContextState,
    byte_len: u64,
    isa: &IsaInfo,
    policy: LowerPolicy,
    need_trap_sites: bool,
) -> Result<Tier1CompiledMeta, JitError> {
    let entry_pc = scratch.insts.first().map_or(0, |i| i.addr.offset);
    let opt = optimize_decoded_with_policy(
        &scratch.insts,
        entry_ctx,
        byte_len,
        isa,
        OptOptions::default(),
        policy,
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
    let hook_site = compile_opt_tier1_x86_into(&opt, scratch, false, need_trap_sites)?;
    Ok(Tier1CompiledMeta {
        insn_count: opt.insts.len() as u16,
        opt_op_count: opt.opt_op_count,
        min_regs_bytes: opt.min_regs_bytes,
        min_unique_bytes: opt.min_unique_bytes,
        hook_site,
    })
}

/// Compiles a pre-optimized [`OptBlock`] to a standalone [`Tier1Artifact`] (with entry bounds
/// checks enabled for callers constructing raw `JitContext`s in tests).
#[cfg(test)]
pub(crate) fn compile_opt_tier1_x86(opt: OptBlock) -> Result<Tier1Artifact, JitError> {
    let mut scratch = Tier1Scratch::default();
    let hook_site = compile_opt_tier1_x86_into(&opt, &mut scratch, true, true)?;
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
pub(super) fn emit_epilogue_pops(asm: &mut X64Asm) {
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
) -> Result<PatchableHookSite, JitError> {
    let has_popcnt = std::is_x86_feature_detected!("popcnt");
    scratch.asm.reset();
    scratch.cold_direct.clear();
    scratch.cold_bailouts.clear();
    scratch.pending_exits.clear();
    scratch.trap_sites.clear();
    let asm = &mut scratch.asm;

    let budget_exit_lbl = asm.new_label();
    let bounds_bail_lbl = check_bounds.then(|| asm.new_label());
    let epilogue_lbl = asm.new_label();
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
        cache: RegValCache::new(),
        epilogue_lbl,
        smc_exit_lbl,
        has_popcnt,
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

    // Normal fall-through exit (chainable unless trailing instruction bailed out).
    if let Some(tail) = opt.insts.last()
        && matches!(tail.kind, OptInstKind::Ops { .. })
    {
        let ft_lbl = asm.new_label();
        asm.jmp(ft_lbl);
        scratch.cold_direct.push((
            ft_lbl,
            opt.fallthrough_pc,
            opt.fallthrough_ctx_w0,
            opt.insts.len() as u32,
        ));
    }

    // --- Cold direct-chainable exit stubs ---
    for &(lbl, target_pc, ctx_w0, retired) in &scratch.cold_direct {
        asm.bind(lbl);
        emit_commit_counts(asm, retired);
        asm.mov_ri64(Reg::Rax, target_pc);
        asm.store_u(Reg::R12, ctx_off::NEXT_PC as i32, Reg::Rax, 8);
        asm.store_m32_imm(Reg::R12, ctx_off::NEXT_CTX_W0 as i32, ctx_w0);
        // Never chain across an SMC event so the dispatcher immediately invalidates stale code.
        if block_has_store {
            asm.cmp_m32_imm(Reg::Rsp, SMC_PENDING_OFF, 0);
            asm.jcc(Cc::Ne, smc_exit_lbl);
        }
        // Stop deterministically when budget hits zero.
        let chain_budget_zero = asm.new_label();
        asm.cmp_m64_imm(Reg::R12, ctx_off::ICOUNT_BUDGET as i32, 0);
        asm.jcc(Cc::E, chain_budget_zero);
        // Restore uniform SysV ABI frame with rdi = ctx and execute patchable tail-jump.
        asm.mov_rr(Reg::Rdi, Reg::R12);
        emit_epilogue_pops(asm);
        let placeholder_off = asm.nop_pad(8);
        let fallback_off = asm.offset();
        asm.xor_r32(Reg::Rax, Reg::Rax); // JitExitReason::NextBlock = 0
        asm.store_u(Reg::Rdi, ctx_off::EXIT_REASON as i32, Reg::Rax, 4);
        asm.ret();
        scratch.pending_exits.push(PendingChainExit {
            target_pc,
            target_ctx_w0_xor: ctx_w0 ^ opt.entry_ctx.words[0],
            placeholder_off,
            fallback_off,
        });

        asm.bind(chain_budget_zero);
        asm.mov_ri32(Reg::Rax, JitExitReason::BudgetExhausted as u32);
        asm.store_u(Reg::R12, ctx_off::EXIT_REASON as i32, Reg::Rax, 4);
        asm.jmp(epilogue_lbl);
    }

    // --- Cold bailout stubs ---
    for &(lbl, inst_pc, ctx_w0, retired) in &scratch.cold_bailouts {
        asm.bind(lbl);
        emit_commit_counts(asm, retired);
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

    // --- Common epilogue (returns eax) ---
    asm.bind(epilogue_lbl);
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
    cold_direct: &'a mut Vec<(Label, u64, u32, u32)>,
    cold_bailouts: &'a mut Vec<(Label, u64, u32, u32)>,
    op_labels: &'a mut Vec<Label>,
    op_is_target: &'a mut Vec<bool>,
    cache: RegValCache,
    epilogue_lbl: Label,
    smc_exit_lbl: Label,
    has_popcnt: bool,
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

    for (op_idx, &op) in ops.iter().enumerate() {
        if has_intra_branch {
            if state.op_is_target[op_idx] {
                state.cache.invalidate_all();
            }
            asm.bind(state.op_labels[op_idx]);
        }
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
                emit_load_ram(
                    asm,
                    &mut state.cache,
                    dst,
                    addr,
                    allow_wb,
                    fault_rollback_lbl,
                    inst.pc,
                );
            }
            OptOp::StoreRam { addr, val } => {
                used_fault_rollback = true;
                emit_store_ram(
                    asm,
                    &mut state.cache,
                    addr,
                    val,
                    fault_rollback_lbl,
                    inst.pc,
                );
            }
            OptOp::LoadRamPair {
                addr,
                dst_lo,
                dst_hi,
            } => {
                used_fault_rollback = true;
                emit_load_ram_pair(
                    asm,
                    &mut state.cache,
                    (dst_lo, dst_hi),
                    addr,
                    allow_wb,
                    fault_rollback_lbl,
                    inst.pc,
                );
            }
            OptOp::StoreRamPair { addr, lo, hi } => {
                used_fault_rollback = true;
                emit_store_ram_pair(
                    asm,
                    &mut state.cache,
                    addr,
                    lo,
                    hi,
                    fault_rollback_lbl,
                    inst.pc,
                );
            }
            OptOp::StoreRamQuad { addr, words } => {
                used_fault_rollback = true;
                emit_store_ram_quad(
                    asm,
                    &mut state.cache,
                    addr,
                    words,
                    fault_rollback_lbl,
                    inst.pc,
                );
            }
            OptOp::StoreRamSpan {
                addr,
                src_unique,
                byte_len,
            } => {
                used_fault_rollback = true;
                emit_store_ram_span(
                    asm,
                    &mut state.cache,
                    addr,
                    src_unique,
                    byte_len,
                    fault_rollback_lbl,
                    inst.pc,
                );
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
            OptOp::Float { .. } | OptOp::FloatExt { .. } | OptOp::VecFloat { .. } => {
                used_bail_rollback = true;
                asm.jmp(bail_rollback_lbl);
            }
            OptOp::ZeroCacheLine { addr } => {
                used_fault_rollback = true;
                emit_zero_cache_line(asm, &mut state.cache, addr, fault_rollback_lbl, inst.pc);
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
                    state
                        .cold_direct
                        .push((lbl, pc, inst.next_ctx_w0, retired_after));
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
                        state
                            .cold_direct
                            .push((lbl, pc, inst.next_ctx_w0, retired_after));
                    }
                }
            }
            OptOp::BranchInd { target } => {
                emit_branch_ind(
                    asm,
                    &mut state.cache,
                    target,
                    DynExitCtx {
                        addr_mask: opt.addr_mask,
                        next_ctx_w0: inst.next_ctx_w0,
                        retired_after,
                        smc_exit_lbl: state.smc_exit_lbl,
                        epilogue_lbl: state.epilogue_lbl,
                        check_smc: *has_store,
                    },
                );
                state.cache.invalidate_all();
            }
            OptOp::ArmBranchInd {
                target,
                tmode,
                tmode_bit,
            } => {
                emit_arm_branch_ind(
                    asm,
                    &mut state.cache,
                    target,
                    tmode,
                    tmode_bit,
                    DynExitCtx {
                        addr_mask: opt.addr_mask,
                        next_ctx_w0: inst.next_ctx_w0,
                        retired_after,
                        smc_exit_lbl: state.smc_exit_lbl,
                        epilogue_lbl: state.epilogue_lbl,
                        check_smc: *has_store,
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

    if *has_store {
        let no_smc = asm.new_label();
        asm.cmp_m32_imm(Reg::Rsp, SMC_PENDING_OFF, 0);
        asm.jcc(Cc::E, no_smc);
        emit_commit_counts(asm, retired_after);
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
            emit_restore_undo(asm, undo_slots);
            emit_commit_counts(asm, retired_before);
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
            emit_restore_undo(asm, undo_slots);
            let lbl = asm.new_label();
            asm.jmp(lbl);
            state
                .cold_bailouts
                .push((lbl, inst.pc, opt.entry_ctx.words[0], retired_before));
        }
        asm.bind(skip_handlers);
    }
}

pub(super) fn emit_commit_counts(asm: &mut X64Asm, retired: u32) {
    if retired == 0 {
        return;
    }
    asm.add_m64_imm(Reg::R12, ctx_off::INSNS_EXECUTED as i32, retired as i32);
    asm.sub_m64_imm(Reg::R12, ctx_off::ICOUNT_BUDGET as i32, retired as i32);
}

fn emit_restore_undo(asm: &mut X64Asm, undo_slots: &[UndoSlot]) {
    for (u_idx, slot) in undo_slots.iter().enumerate().rev() {
        asm.load_u(Reg::Rcx, Reg::Rsp, (u_idx as i32) * 8, 8);
        asm.store_u(Reg::R13, slot.reg_offset as i32, Reg::Rcx, slot.size);
    }
}

pub(super) fn emit_check_store_status(asm: &mut X64Asm, fault_lbl: Label) {
    let ok_lbl = asm.new_label();
    asm.test_r32(Reg::Rax, Reg::Rax);
    asm.jcc(Cc::E, ok_lbl);
    asm.zext_in_place(Reg::Rax, 4);
    asm.cmp_ri(Reg::Rax, STORE_STATUS_SMC as i32);
    asm.jcc(Cc::Ne, fault_lbl);
    asm.store_m32_imm(Reg::Rsp, SMC_PENDING_OFF, 1);
    asm.bind(ok_lbl);
}

/// Records `inst_pc` into `ctx.next_pc` before invoking a cold memory helper (clobbers `RAX`).
#[inline]
pub(super) fn emit_store_next_pc(asm: &mut X64Asm, inst_pc: u64) {
    asm.mov_ri64(Reg::Rax, inst_pc);
    asm.store_u(Reg::R12, ctx_off::NEXT_PC as i32, Reg::Rax, 8);
}

pub(super) fn emit_probe_read_tlb_rsi(asm: &mut X64Asm, slow_lbl: Label) {
    asm.load_u(Reg::Rdx, Reg::R12, ctx_off::TLB_READ as i32, 8);
    asm.test_rr(Reg::Rdx, Reg::Rdx);
    asm.jcc(Cc::E, slow_lbl);
    asm.mov_rr(Reg::Rcx, Reg::Rsi);
    asm.shr_imm(Reg::Rcx, 12);
    asm.load_u(Reg::R8, Reg::R12, ctx_off::TLB_MASK as i32, 8);
    asm.and_rr(Reg::Rcx, Reg::R8);
    asm.shl_imm(Reg::Rcx, 4);
    asm.add_rr(Reg::Rdx, Reg::Rcx);
    asm.mov_rr(Reg::R8, Reg::Rsi);
    asm.and_ri(Reg::R8, GUEST_PAGE_TAG_MASK as i32);
    asm.cmp_m64_r(Reg::Rdx, tlb_off::TAG as i32, Reg::R8);
    asm.jcc(Cc::Ne, slow_lbl);
    asm.load_u(Reg::Rdx, Reg::Rdx, tlb_off::ADDEND as i32, 8);
    asm.add_rr(Reg::Rdx, Reg::Rsi);
}

pub(super) fn emit_probe_write_tlb_rsi(asm: &mut X64Asm, slow_lbl: Label) {
    asm.load_u(Reg::Rdx, Reg::R12, ctx_off::TLB_WRITE as i32, 8);
    asm.test_rr(Reg::Rdx, Reg::Rdx);
    asm.jcc(Cc::E, slow_lbl);
    asm.mov_rr(Reg::Rcx, Reg::Rsi);
    asm.shr_imm(Reg::Rcx, 12);
    asm.load_u(Reg::R8, Reg::R12, ctx_off::TLB_MASK as i32, 8);
    asm.and_rr(Reg::Rcx, Reg::R8);
    asm.shl_imm(Reg::Rcx, 4);
    asm.add_rr(Reg::Rdx, Reg::Rcx);
    asm.mov_rr(Reg::R8, Reg::Rsi);
    asm.and_ri(Reg::R8, GUEST_PAGE_TAG_MASK as i32);
    asm.cmp_m64_r(Reg::Rdx, tlb_off::TAG as i32, Reg::R8);
    asm.jcc(Cc::Ne, slow_lbl);
    asm.load_u(Reg::Rdx, Reg::Rdx, tlb_off::ADDEND as i32, 8);
    asm.add_rr(Reg::Rdx, Reg::Rsi);
}

fn emit_load_ram(
    asm: &mut X64Asm,
    cache: &mut RegValCache,
    dst: OptDest,
    addr: OptOperand,
    allow_wb: bool,
    fault_lbl: Label,
    inst_pc: u64,
) {
    let size = dst.size();
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();

    // rsi = guest_addr (preserved in arg2 register for slow-path call).
    cache.load(asm, Reg::Rsi, addr);
    cache.before_possible_call(asm);
    if size > 1 {
        asm.mov_rr(Reg::Rcx, Reg::Rsi);
        asm.and_ri(Reg::Rcx, GUEST_PAGE_OFFSET_MASK as i32);
        asm.cmp_ri(Reg::Rcx, (GUEST_PAGE_SIZE - u64::from(size)) as i32);
        asm.jcc(Cc::A, slow_lbl);
    }
    emit_probe_read_tlb_rsi(asm, slow_lbl);
    asm.load_u(Reg::Rax, Reg::Rdx, 0, size);
    asm.jmp(done_lbl);

    // Slow path: call helpers.mem_load(ctx, guest_addr, size).
    asm.bind(slow_lbl);
    asm.mov_rr(Reg::Rdi, Reg::R12);
    asm.mov_ri32(Reg::Rdx, u32::from(size));
    emit_store_next_pc(asm, inst_pc);
    asm.load_u(Reg::Rax, Reg::R12, ctx_off::HELPER_TABLE as i32, 8);
    asm.call_mem(Reg::Rax, helper_off::MEM_LOAD as i32);
    asm.cmp_m32_imm(Reg::R12, ctx_off::EXIT_REASON as i32, 0);
    asm.jcc(Cc::Ne, fault_lbl);
    asm.zext_in_place(Reg::Rax, size);

    asm.bind(done_lbl);
    cache.store(asm, dst, Reg::Rax, allow_wb);
}

fn emit_store_ram(
    asm: &mut X64Asm,
    cache: &mut RegValCache,
    addr: OptOperand,
    val: OptOperand,
    fault_lbl: Label,
    inst_pc: u64,
) {
    let size = val.size();
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();

    // rsi = guest_addr, r9 = value (kept across TLB check; moved to rdx on slow call).
    cache.load(asm, Reg::Rsi, addr);
    cache.load(asm, Reg::R9, val);
    cache.before_possible_call(asm);
    if size > 1 {
        asm.mov_rr(Reg::Rcx, Reg::Rsi);
        asm.and_ri(Reg::Rcx, GUEST_PAGE_OFFSET_MASK as i32);
        asm.cmp_ri(Reg::Rcx, (GUEST_PAGE_SIZE - u64::from(size)) as i32);
        asm.jcc(Cc::A, slow_lbl);
    }
    emit_probe_write_tlb_rsi(asm, slow_lbl);
    asm.store_u(Reg::Rdx, 0, Reg::R9, size);
    asm.jmp(done_lbl);

    // Slow path: call helpers.mem_store(ctx, guest_addr, value, size).
    asm.bind(slow_lbl);
    asm.mov_rr(Reg::Rdi, Reg::R12);
    asm.mov_rr(Reg::Rdx, Reg::R9);
    asm.mov_ri32(Reg::Rcx, u32::from(size));
    emit_store_next_pc(asm, inst_pc);
    asm.load_u(Reg::Rax, Reg::R12, ctx_off::HELPER_TABLE as i32, 8);
    asm.call_mem(Reg::Rax, helper_off::MEM_STORE as i32);
    emit_check_store_status(asm, fault_lbl);

    asm.bind(done_lbl);
}
