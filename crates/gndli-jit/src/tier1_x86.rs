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
use gndli_sleigh::{ContextState, DecodedInst, IsaInfo, PcodeOp};

use crate::abi::{
    GUEST_PAGE_OFFSET_MASK, GUEST_PAGE_SIZE, GUEST_PAGE_TAG_MASK, JitExitReason, STORE_STATUS_SMC,
    ctx_off, helper_off, shadow_frame_off, tlb_off,
};
use crate::error::JitError;
use crate::pcode_opt::{
    BranchTarget, LowerPolicy, MAX_UNDO_SLOTS, OptBlock, OptDest, OptInst, OptInstKind, OptOp,
    OptOperand, OptOptions, UndoSlot, optimize_decoded_with_policy, width_mask,
};
use crate::x86_asm::{Cc, Label, Reg, X64Asm};

/// Fixed stack frame allocation (`16 * 8` undo slots + `16` bytes `smc_pending`/pad = `144` bytes).
///
/// With 3 callee-saved pushes (`r12..r14`, `24` B) + return address (`8` B), `32 + 144 = 176` is a
/// multiple of 16, maintaining SysV ABI stack alignment before every `call`.
pub(super) const FRAME_BYTES: i32 = (MAX_UNDO_SLOTS as i32) * 8 + 16;

/// Stack offset of the `u32` `smc_pending` flag (`[rsp + 128]`).
pub(super) const SMC_PENDING_OFF: i32 = (MAX_UNDO_SLOTS as i32) * 8;

/// Pending 8-byte patchable exit-jump placeholder emitted by [`compile_tier1_x86`].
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
#[derive(Debug)]
pub(crate) struct Tier1Artifact {
    pub(crate) code: Vec<u8>,
    pub(crate) opt: OptBlock,
    pub(crate) hook_site: PatchableHookSite,
    pub(crate) pending_exits: Vec<PendingChainExit>,
    pub(crate) trap_sites: Vec<TrapSiteRecord>,
}

/// Finalizes all pending patchable exit jumps inside a `try_alloc_exec_with_class` staging slice.
pub(crate) fn finalize_tier1_relocs(
    dst: &mut [u8],
    rx_ptr: *const u8,
    artifact: &Tier1Artifact,
) -> Result<Vec<ResolvedChainExit>, JitError> {
    dst.copy_from_slice(&artifact.code);
    let rx_base = rx_ptr.addr();
    let mut resolved = Vec::with_capacity(artifact.pending_exits.len());
    for exit in &artifact.pending_exits {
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

pub(crate) fn compile_tier1_decoded_with_policy<T: AsRef<DecodedInst>>(
    insts: &[T],
    entry_ctx: ContextState,
    byte_len: u64,
    isa: &IsaInfo,
    policy: LowerPolicy,
) -> Result<Tier1Artifact, JitError> {
    let entry_pc = insts.first().map_or(0, |i| i.as_ref().addr.offset);
    let opts = OptOptions::default();
    let opt = optimize_decoded_with_policy(insts, entry_ctx, byte_len, isa, opts, policy).ok_or(
        JitError::UnsupportedBlock {
            pc: entry_pc,
            reason: "block ineligible for tier1 x86_64",
        },
    )?;
    if !opt.has_compilable_prefix {
        return Err(JitError::UnsupportedBlock {
            pc: entry_pc,
            reason: "leading instruction requires tier0 fallback",
        });
    }
    compile_opt_tier1_x86(opt)
}

/// Compiles a pre-optimized [`OptBlock`] to `x86_64` Tier-1 machine code.
pub(crate) fn compile_opt_tier1_x86(opt: OptBlock) -> Result<Tier1Artifact, JitError> {
    let has_popcnt = std::is_x86_feature_detected!("popcnt");
    let mut asm = X64Asm::with_capacity(opt.opt_op_count.saturating_mul(24).saturating_add(256));
    let mut pending_exits: Vec<PendingChainExit> = Vec::new();
    let mut trap_sites: Vec<TrapSiteRecord> = Vec::with_capacity(opt.insts.len());

    let budget_exit_lbl = asm.new_label();
    let bounds_bail_lbl = asm.new_label();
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
    asm.sub_ri(Reg::Rsp, FRAME_BYTES);
    asm.mov_rr(Reg::R12, Reg::Rdi);
    asm.load_u(Reg::R13, Reg::R12, ctx_off::REGS_PTR as i32, 8);
    if opt.min_unique_bytes > 0 {
        asm.load_u(Reg::R14, Reg::R12, ctx_off::UNIQUE_PTR as i32, 8);
    }
    if block_has_store {
        asm.store_m32_imm(Reg::Rsp, SMC_PENDING_OFF, 0);
    }

    // Bounds check regs_len & unique_len at entry (guards chained tail-calls from smaller blocks).
    if opt.min_regs_bytes > 0 {
        asm.mov_ri64(Reg::Rax, opt.min_regs_bytes as u64);
        asm.cmp_m64_r(Reg::R12, ctx_off::REGS_LEN as i32, Reg::Rax);
        asm.jcc(Cc::B, bounds_bail_lbl);
    }
    if opt.min_unique_bytes > 0 {
        asm.mov_ri64(Reg::Rax, opt.min_unique_bytes as u64);
        asm.cmp_m64_r(Reg::R12, ctx_off::UNIQUE_LEN as i32, Reg::Rax);
        asm.jcc(Cc::B, bounds_bail_lbl);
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

    // Track cold direct-exit stubs emitted after the main body: `(label, target_pc, ctx_w0, retired)`.
    let mut cold_direct: Vec<(Label, u64, u32, u32)> = Vec::new();
    let mut cold_bailouts: Vec<(Label, u64, u32, u32)> = Vec::new();
    let mut last_trap_end: u32 = 0;

    let mut emit_state = EmitState {
        cold_direct: &mut cold_direct,
        cold_bailouts: &mut cold_bailouts,
        epilogue_lbl,
        smc_exit_lbl,
        has_popcnt,
    };

    for inst in &opt.insts {
        emit_inst(&mut asm, inst, &opt, &mut emit_state);
        let cur_end = asm.offset() as u32;
        if cur_end > last_trap_end {
            trap_sites.push(TrapSiteRecord {
                native_end_off: cur_end,
                guest_pc: inst.pc,
                pcode_sub_idx: 0,
                insns_retired_in_passage: inst.insn_index,
                live_reg_flush_id: 0,
            });
            last_trap_end = cur_end;
        }
    }

    // Normal fall-through exit (chainable unless trailing instruction bailed out).
    if let Some(tail) = opt.insts.last()
        && matches!(tail.kind, OptInstKind::Ops { .. })
    {
        let ft_lbl = asm.new_label();
        asm.jmp(ft_lbl);
        cold_direct.push((
            ft_lbl,
            opt.fallthrough_pc,
            opt.fallthrough_ctx_w0,
            opt.insts.len() as u32,
        ));
    }

    // --- Cold direct-chainable exit stubs ---
    for (lbl, target_pc, ctx_w0, retired) in cold_direct {
        asm.bind(lbl);
        emit_commit_counts(&mut asm, retired);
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
        asm.add_ri(Reg::Rsp, FRAME_BYTES);
        asm.pop(Reg::R14);
        asm.pop(Reg::R13);
        asm.pop(Reg::R12);
        let placeholder_off = asm.nop_pad(8);
        let fallback_off = asm.offset();
        asm.xor_r32(Reg::Rax, Reg::Rax); // JitExitReason::NextBlock = 0
        asm.store_u(Reg::Rdi, ctx_off::EXIT_REASON as i32, Reg::Rax, 4);
        asm.ret();
        pending_exits.push(PendingChainExit {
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
    for (lbl, inst_pc, ctx_w0, retired) in cold_bailouts {
        asm.bind(lbl);
        emit_commit_counts(&mut asm, retired);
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

    // --- Shared buffer-bounds bailout (e.g. chained jump into block needing larger reg/unique) ---
    asm.bind(bounds_bail_lbl);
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

    // --- Shared SMC exit (next_pc, next_ctx_w0, counts already committed) ---
    asm.bind(smc_exit_lbl);
    asm.mov_ri32(Reg::Rax, JitExitReason::Smc as u32);
    asm.store_u(Reg::R12, ctx_off::EXIT_REASON as i32, Reg::Rax, 4);
    asm.jmp(epilogue_lbl);

    // --- Common epilogue (returns eax) ---
    asm.bind(epilogue_lbl);
    asm.add_ri(Reg::Rsp, FRAME_BYTES);
    asm.pop(Reg::R14);
    asm.pop(Reg::R13);
    asm.pop(Reg::R12);
    asm.ret();

    let code = asm.finish().map_err(|reason| JitError::CompileFailed {
        tier: "tier1",
        pc: opt.entry_pc,
        detail: reason.to_string(),
    })?;

    Ok(Tier1Artifact {
        code,
        opt,
        hook_site,
        pending_exits,
        trap_sites,
    })
}

struct EmitState<'a> {
    cold_direct: &'a mut Vec<(Label, u64, u32, u32)>,
    cold_bailouts: &'a mut Vec<(Label, u64, u32, u32)>,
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
        return;
    }

    // Save undo slots for instruction-atomic fault/bailout rollback.
    for (u_idx, slot) in undo_slots.iter().enumerate() {
        asm.load_u(Reg::Rax, Reg::R13, slot.reg_offset as i32, slot.size);
        asm.store_u(Reg::Rsp, (u_idx as i32) * 8, Reg::Rax, 8);
    }

    let op_labels: Vec<Label> = (0..=ops.len()).map(|_| asm.new_label()).collect();
    let fault_rollback_lbl = asm.new_label();
    let bail_rollback_lbl = asm.new_label();
    let mut used_fault_rollback = false;
    let mut used_bail_rollback = false;

    for (op_idx, &op) in ops.iter().enumerate() {
        asm.bind(op_labels[op_idx]);
        match op {
            OptOp::Alu {
                op: opcode,
                dst,
                lhs,
                rhs,
            } => {
                emit_alu(asm, opcode, dst.size(), lhs, rhs);
                store_dest(asm, dst, Reg::Rax);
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
                    load_operand(asm, Reg::Rax, src);
                    if shift > 0 {
                        asm.shr_imm(Reg::Rax, shift as u8);
                    }
                    asm.zext_in_place(Reg::Rax, dst.size());
                }
                store_dest(asm, dst, Reg::Rax);
            }
            OptOp::LoadRam { dst, addr } => {
                used_fault_rollback = true;
                emit_load_ram(asm, dst, addr, fault_rollback_lbl, inst.pc);
            }
            OptOp::StoreRam { addr, val } => {
                used_fault_rollback = true;
                emit_store_ram(asm, addr, val, fault_rollback_lbl, inst.pc);
            }
            OptOp::StoreRamPair { addr, lo, hi } => {
                used_fault_rollback = true;
                emit_store_ram_pair(asm, addr, lo, hi, fault_rollback_lbl, inst.pc);
            }
            OptOp::StoreRamSpan {
                addr,
                src_unique,
                byte_len,
            } => {
                used_fault_rollback = true;
                crate::tier1_x86_ext::emit_store_ram_span(
                    asm,
                    addr,
                    src_unique,
                    byte_len,
                    fault_rollback_lbl,
                    inst.pc,
                );
            }
            OptOp::BailIfNonZero { cond } => {
                used_bail_rollback = true;
                load_operand(asm, Reg::Rax, cond);
                asm.test_rr(Reg::Rax, Reg::Rax);
                asm.jcc(Cc::Ne, bail_rollback_lbl);
            }
            OptOp::LoadRamPair { .. }
            | OptOp::StoreRamQuad { .. }
            | OptOp::UMulHi { .. }
            | OptOp::UDiv128 { .. }
            | OptOp::SDiv128 { .. }
            | OptOp::Float { .. } => {
                used_bail_rollback = true;
                asm.jmp(bail_rollback_lbl);
            }
            OptOp::ZeroCacheLine { addr } => {
                used_fault_rollback = true;
                emit_zero_cache_line(asm, addr, fault_rollback_lbl, inst.pc);
            }
            OptOp::LoadSpace { dst, space, addr } => {
                used_fault_rollback = true;
                load_operand(asm, Reg::Rdx, addr);
                asm.mov_rr(Reg::Rdi, Reg::R12);
                asm.mov_ri32(Reg::Rsi, u32::from(space.0));
                asm.mov_ri32(Reg::Rcx, u32::from(dst.size()));
                emit_store_next_pc(asm, inst.pc);
                asm.load_u(Reg::Rax, Reg::R12, ctx_off::HELPER_TABLE as i32, 8);
                asm.call_mem(Reg::Rax, helper_off::SPACE_LOAD as i32);
                asm.cmp_m32_imm(Reg::R12, ctx_off::EXIT_REASON as i32, 0);
                asm.jcc(Cc::Ne, fault_rollback_lbl);
                asm.zext_in_place(Reg::Rax, dst.size());
                store_dest(asm, dst, Reg::Rax);
            }
            OptOp::StoreSpace { space, addr, val } => {
                used_fault_rollback = true;
                load_operand(asm, Reg::Rdx, addr);
                load_operand(asm, Reg::Rcx, val);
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
                emit_div_rem(asm, opcode, dst, lhs, rhs, bail_rollback_lbl);
            }
            OptOp::Branch { target } => match target {
                BranchTarget::IntraOp(t) => asm.jmp(op_labels[t]),
                BranchTarget::ExternalPc(pc) => {
                    let lbl = asm.new_label();
                    asm.jmp(lbl);
                    state
                        .cold_direct
                        .push((lbl, pc, inst.next_ctx_w0, retired_after));
                }
            },
            OptOp::CBranch { target, cond } => {
                load_operand(asm, Reg::Rax, cond);
                asm.test_rr(Reg::Rax, Reg::Rax);
                match target {
                    BranchTarget::IntraOp(t) => asm.jcc(Cc::Ne, op_labels[t]),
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
                crate::tier1_x86_ext::emit_branch_ind(
                    asm,
                    target,
                    crate::tier1_x86_ext::DynExitCtx {
                        addr_mask: opt.addr_mask,
                        entry_ctx_w0: opt.entry_ctx.words[0],
                        next_ctx_w0: inst.next_ctx_w0,
                        retired_after,
                        smc_exit_lbl: state.smc_exit_lbl,
                        epilogue_lbl: state.epilogue_lbl,
                        check_smc: *has_store,
                    },
                );
            }
            OptOp::ArmBranchInd {
                target,
                tmode,
                tmode_bit,
            } => {
                crate::tier1_x86_ext::emit_arm_branch_ind(
                    asm,
                    target,
                    tmode,
                    tmode_bit,
                    crate::tier1_x86_ext::DynExitCtx {
                        addr_mask: opt.addr_mask,
                        entry_ctx_w0: opt.entry_ctx.words[0],
                        next_ctx_w0: inst.next_ctx_w0,
                        retired_after,
                        smc_exit_lbl: state.smc_exit_lbl,
                        epilogue_lbl: state.epilogue_lbl,
                        check_smc: *has_store,
                    },
                );
            }
        }
    }

    asm.bind(op_labels[ops.len()]);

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

fn emit_load_ram(asm: &mut X64Asm, dst: OptDest, addr: OptOperand, fault_lbl: Label, inst_pc: u64) {
    let size = dst.size();
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();

    // rsi = guest_addr (preserved in arg2 register for slow-path call).
    load_operand(asm, Reg::Rsi, addr);
    // Reject cross-page accesses on the fast inline TLB path.
    if size > 1 {
        asm.mov_rr(Reg::Rcx, Reg::Rsi);
        asm.and_ri(Reg::Rcx, GUEST_PAGE_OFFSET_MASK as i32);
        asm.cmp_ri(Reg::Rcx, (GUEST_PAGE_SIZE - u64::from(size)) as i32);
        asm.jcc(Cc::A, slow_lbl);
    }
    // Load tlb_read base pointer; miss if null (TLB disabled).
    asm.load_u(Reg::Rdx, Reg::R12, ctx_off::TLB_READ as i32, 8);
    asm.test_rr(Reg::Rdx, Reg::Rdx);
    asm.jcc(Cc::E, slow_lbl);
    // idx = (guest_addr >> 12) & tlb_mask; entry = tlb_read + (idx << 4).
    asm.mov_rr(Reg::Rcx, Reg::Rsi);
    asm.shr_imm(Reg::Rcx, 12);
    asm.load_u(Reg::R8, Reg::R12, ctx_off::TLB_MASK as i32, 8);
    asm.and_rr(Reg::Rcx, Reg::R8);
    asm.shl_imm(Reg::Rcx, 4);
    asm.add_rr(Reg::Rdx, Reg::Rcx);
    // tag = guest_addr & GUEST_PAGE_TAG_MASK.
    asm.mov_rr(Reg::R8, Reg::Rsi);
    asm.and_ri(Reg::R8, GUEST_PAGE_TAG_MASK as i32);
    asm.cmp_m64_r(Reg::Rdx, tlb_off::TAG as i32, Reg::R8);
    asm.jcc(Cc::Ne, slow_lbl);
    // Fast hit: host_addr = guest_addr + entry.addend.
    asm.load_u(Reg::Rdx, Reg::Rdx, tlb_off::ADDEND as i32, 8);
    asm.add_rr(Reg::Rdx, Reg::Rsi);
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
    store_dest(asm, dst, Reg::Rax);
}

pub(super) fn load_operand(asm: &mut X64Asm, dst: Reg, op: OptOperand) {
    match op {
        OptOperand::Const { value, size } => asm.mov_ri64(dst, value & width_mask(size)),
        OptOperand::Reg { offset, size } => asm.load_u(dst, Reg::R13, offset as i32, size),
        OptOperand::Unique { offset, size } => asm.load_u(dst, Reg::R14, offset as i32, size),
    }
}

fn store_dest(asm: &mut X64Asm, dst: OptDest, src: Reg) {
    match dst {
        OptDest::Reg { offset, size } => asm.store_u(Reg::R13, offset as i32, src, size),
        OptDest::Unique { offset, size } => asm.store_u(Reg::R14, offset as i32, src, size),
    }
}

fn emit_store_ram(
    asm: &mut X64Asm,
    addr: OptOperand,
    val: OptOperand,
    fault_lbl: Label,
    inst_pc: u64,
) {
    let size = val.size();
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();

    // rsi = guest_addr, r9 = value (kept across TLB check; moved to rdx on slow call).
    load_operand(asm, Reg::Rsi, addr);
    load_operand(asm, Reg::R9, val);
    if size > 1 {
        asm.mov_rr(Reg::Rcx, Reg::Rsi);
        asm.and_ri(Reg::Rcx, GUEST_PAGE_OFFSET_MASK as i32);
        asm.cmp_ri(Reg::Rcx, (GUEST_PAGE_SIZE - u64::from(size)) as i32);
        asm.jcc(Cc::A, slow_lbl);
    }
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

fn emit_store_ram_pair(
    asm: &mut X64Asm,
    addr: OptOperand,
    lo: OptOperand,
    hi: OptOperand,
    fault_lbl: Label,
    inst_pc: u64,
) {
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();
    load_operand(asm, Reg::Rsi, addr);
    load_operand(asm, Reg::R9, lo);
    load_operand(asm, Reg::Rax, hi);
    asm.mov_rr(Reg::Rcx, Reg::Rsi);
    asm.and_ri(Reg::Rcx, GUEST_PAGE_OFFSET_MASK as i32);
    asm.cmp_ri(Reg::Rcx, (GUEST_PAGE_SIZE - 16) as i32);
    asm.jcc(Cc::A, slow_lbl);
    emit_probe_write_tlb_rsi(asm, slow_lbl);
    asm.store_u(Reg::Rdx, 0, Reg::R9, 8);
    asm.store_u(Reg::Rdx, 8, Reg::Rax, 8);
    asm.jmp(done_lbl);

    asm.bind(slow_lbl);
    asm.mov_rr(Reg::Rdi, Reg::R12);
    asm.mov_rr(Reg::Rdx, Reg::R9);
    asm.mov_rr(Reg::Rcx, Reg::Rax);
    emit_store_next_pc(asm, inst_pc);
    asm.call_mem(Reg::R12, shadow_frame_off::STORE_PAIR as i32);
    emit_check_store_status(asm, fault_lbl);
    asm.bind(done_lbl);
}

fn emit_zero_cache_line(asm: &mut X64Asm, addr: OptOperand, fault_lbl: Label, inst_pc: u64) {
    let slow_lbl = asm.new_label();
    let done_lbl = asm.new_label();
    load_operand(asm, Reg::Rsi, addr);
    asm.and_ri(Reg::Rsi, !63);
    emit_probe_write_tlb_rsi(asm, slow_lbl);
    asm.xor_r32(Reg::Rax, Reg::Rax);
    for i in 0..8 {
        asm.store_u(Reg::Rdx, i * 8, Reg::Rax, 8);
    }
    asm.jmp(done_lbl);

    asm.bind(slow_lbl);
    asm.mov_rr(Reg::Rdi, Reg::R12);
    emit_store_next_pc(asm, inst_pc);
    asm.call_mem(Reg::R12, shadow_frame_off::ZERO_CACHE_LINE as i32);
    emit_check_store_status(asm, fault_lbl);
    asm.bind(done_lbl);
}

fn emit_div_rem(
    asm: &mut X64Asm,
    op: PcodeOp,
    dst: OptDest,
    lhs: OptOperand,
    rhs: OptOperand,
    bail_lbl: Label,
) {
    load_operand(asm, Reg::Rax, lhs);
    load_operand(asm, Reg::Rcx, rhs);
    // Guard divisor == 0 -> bailout to Tier-0.
    asm.test_rr(Reg::Rcx, Reg::Rcx);
    asm.jcc(Cc::E, bail_lbl);

    let signed = matches!(op, PcodeOp::IntSDiv | PcodeOp::IntSRem);
    if signed {
        let sign = 1u64 << (u32::from(lhs.size()) * 8 - 1);
        let all_ones = width_mask(rhs.size());
        let ok_lbl = asm.new_label();
        asm.mov_ri64(Reg::R8, sign);
        asm.cmp_rr(Reg::Rax, Reg::R8);
        asm.jcc(Cc::Ne, ok_lbl);
        asm.mov_ri64(Reg::R8, all_ones);
        asm.cmp_rr(Reg::Rcx, Reg::R8);
        asm.jcc(Cc::E, bail_lbl);
        asm.bind(ok_lbl);

        asm.sext_in_place(Reg::Rax, lhs.size());
        asm.sext_in_place(Reg::Rcx, rhs.size());
        asm.cqo();
        asm.idiv_r(Reg::Rcx);
    } else {
        asm.xor_r32(Reg::Rdx, Reg::Rdx);
        asm.div_r(Reg::Rcx);
    }

    let result_reg = if matches!(op, PcodeOp::IntRem | PcodeOp::IntSRem) {
        Reg::Rdx
    } else {
        Reg::Rax
    };
    asm.zext_in_place(result_reg, dst.size());
    store_dest(asm, dst, result_reg);
}

/// Evaluates a scalar P-Code ALU op, leaving its zero-extended result in `RAX`.
fn emit_alu(asm: &mut X64Asm, op: PcodeOp, dst_size: u8, lhs: OptOperand, rhs: Option<OptOperand>) {
    let lsize = lhs.size();
    let lbits = i32::from(lsize) * 8;
    match op {
        PcodeOp::Copy | PcodeOp::IntZExt => {
            load_operand(asm, Reg::Rax, lhs);
            asm.zext_in_place(Reg::Rax, dst_size);
        }
        PcodeOp::IntSExt => {
            load_operand(asm, Reg::Rax, lhs);
            asm.sext_in_place(Reg::Rax, lsize);
            asm.zext_in_place(Reg::Rax, dst_size);
        }
        PcodeOp::Int2Comp => {
            load_operand(asm, Reg::Rax, lhs);
            asm.neg_r(Reg::Rax);
            asm.zext_in_place(Reg::Rax, dst_size);
        }
        PcodeOp::IntNegate => {
            load_operand(asm, Reg::Rax, lhs);
            asm.not_r(Reg::Rax);
            asm.zext_in_place(Reg::Rax, dst_size);
        }
        PcodeOp::BoolNegate => {
            load_operand(asm, Reg::Rax, lhs);
            asm.test_rr(Reg::Rax, Reg::Rax);
            asm.setcc_zext(Cc::E, Reg::Rax);
        }
        PcodeOp::PopCount => {
            load_operand(asm, Reg::Rax, lhs);
            asm.popcnt_rr(Reg::Rax, Reg::Rax);
            asm.zext_in_place(Reg::Rax, dst_size);
        }
        PcodeOp::LzCount => {
            let is_zero = asm.new_label();
            let done = asm.new_label();
            load_operand(asm, Reg::Rcx, lhs);
            asm.test_rr(Reg::Rcx, Reg::Rcx);
            asm.jcc(Cc::E, is_zero);
            asm.bsr_rr(Reg::Rcx, Reg::Rcx);
            asm.mov_ri32(Reg::Rax, (lbits - 1) as u32);
            asm.sub_rr(Reg::Rax, Reg::Rcx);
            asm.jmp(done);
            asm.bind(is_zero);
            asm.mov_ri32(Reg::Rax, lbits as u32);
            asm.bind(done);
            asm.zext_in_place(Reg::Rax, dst_size);
        }
        _ => {
            let Some(rhs_op) = rhs else {
                asm.xor_r32(Reg::Rax, Reg::Rax);
                return;
            };
            let rsize = rhs_op.size();
            load_operand(asm, Reg::Rax, lhs);
            if let OptOperand::Const { value, size } = rhs_op
                && crate::tier1_x86_ext::try_emit_alu_const_rhs(
                    asm, op, dst_size, lsize, value, size,
                )
            {
                return;
            }
            load_operand(asm, Reg::Rcx, rhs_op);
            match op {
                PcodeOp::IntAdd => {
                    asm.add_rr(Reg::Rax, Reg::Rcx);
                    asm.zext_in_place(Reg::Rax, dst_size);
                }
                PcodeOp::IntSub => {
                    asm.sub_rr(Reg::Rax, Reg::Rcx);
                    asm.zext_in_place(Reg::Rax, dst_size);
                }
                PcodeOp::IntAnd => {
                    asm.and_rr(Reg::Rax, Reg::Rcx);
                    asm.zext_in_place(Reg::Rax, dst_size);
                }
                PcodeOp::IntOr => {
                    asm.or_rr(Reg::Rax, Reg::Rcx);
                    asm.zext_in_place(Reg::Rax, dst_size);
                }
                PcodeOp::IntXor => {
                    asm.xor_rr(Reg::Rax, Reg::Rcx);
                    asm.zext_in_place(Reg::Rax, dst_size);
                }
                PcodeOp::IntMult => {
                    asm.imul_rr(Reg::Rax, Reg::Rcx);
                    asm.zext_in_place(Reg::Rax, dst_size);
                }
                PcodeOp::IntEqual => {
                    asm.cmp_rr(Reg::Rax, Reg::Rcx);
                    asm.setcc_zext(Cc::E, Reg::Rax);
                }
                PcodeOp::IntNotEqual => {
                    asm.cmp_rr(Reg::Rax, Reg::Rcx);
                    asm.setcc_zext(Cc::Ne, Reg::Rax);
                }
                PcodeOp::IntLess => {
                    asm.cmp_rr(Reg::Rax, Reg::Rcx);
                    asm.setcc_zext(Cc::B, Reg::Rax);
                }
                PcodeOp::IntLessEqual => {
                    asm.cmp_rr(Reg::Rax, Reg::Rcx);
                    asm.setcc_zext(Cc::Be, Reg::Rax);
                }
                PcodeOp::IntSLess => {
                    asm.sext_in_place(Reg::Rax, lsize);
                    asm.sext_in_place(Reg::Rcx, rsize);
                    asm.cmp_rr(Reg::Rax, Reg::Rcx);
                    asm.setcc_zext(Cc::L, Reg::Rax);
                }
                PcodeOp::IntSLessEqual => {
                    asm.sext_in_place(Reg::Rax, lsize);
                    asm.sext_in_place(Reg::Rcx, rsize);
                    asm.cmp_rr(Reg::Rax, Reg::Rcx);
                    asm.setcc_zext(Cc::Le, Reg::Rax);
                }
                PcodeOp::IntCarry if lsize == 8 => {
                    asm.add_rr(Reg::Rax, Reg::Rcx);
                    asm.setcc_zext(Cc::B, Reg::Rax);
                }
                PcodeOp::IntCarry if lsize == 4 => {
                    asm.add_r32_r32(Reg::Rax, Reg::Rcx);
                    asm.setcc_zext(Cc::B, Reg::Rax);
                }
                PcodeOp::IntCarry => {
                    // ((a + b) & lmask) < a
                    asm.mov_rr(Reg::Rdx, Reg::Rax);
                    asm.add_rr(Reg::Rdx, Reg::Rcx);
                    asm.zext_in_place(Reg::Rdx, lsize);
                    asm.cmp_rr(Reg::Rdx, Reg::Rax);
                    asm.setcc_zext(Cc::B, Reg::Rax);
                }
                PcodeOp::IntSCarry if lsize == 8 => {
                    asm.add_rr(Reg::Rax, Reg::Rcx);
                    asm.setcc_zext(Cc::O, Reg::Rax);
                }
                PcodeOp::IntSCarry if lsize == 4 => {
                    asm.add_r32_r32(Reg::Rax, Reg::Rcx);
                    asm.setcc_zext(Cc::O, Reg::Rax);
                }
                PcodeOp::IntSCarry => {
                    // ((a ^ sum) & (b ^ sum) & sign_bit) != 0
                    asm.mov_rr(Reg::Rdx, Reg::Rax);
                    asm.add_rr(Reg::Rdx, Reg::Rcx);
                    asm.xor_rr(Reg::Rax, Reg::Rdx);
                    asm.xor_rr(Reg::Rcx, Reg::Rdx);
                    asm.and_rr(Reg::Rax, Reg::Rcx);
                    asm.mov_ri64(Reg::R8, 1u64 << (lbits - 1));
                    asm.test_rr(Reg::Rax, Reg::R8);
                    asm.setcc_zext(Cc::Ne, Reg::Rax);
                }
                PcodeOp::IntSBorrow if lsize == 8 => {
                    asm.cmp_rr(Reg::Rax, Reg::Rcx);
                    asm.setcc_zext(Cc::O, Reg::Rax);
                }
                PcodeOp::IntSBorrow if lsize == 4 => {
                    asm.cmp_r32_r32(Reg::Rax, Reg::Rcx);
                    asm.setcc_zext(Cc::O, Reg::Rax);
                }
                PcodeOp::IntSBorrow => {
                    // ((a ^ b) & (a ^ diff) & sign_bit) != 0
                    asm.mov_rr(Reg::Rdx, Reg::Rax);
                    asm.sub_rr(Reg::Rdx, Reg::Rcx);
                    asm.xor_rr(Reg::Rcx, Reg::Rax);
                    asm.xor_rr(Reg::Rax, Reg::Rdx);
                    asm.and_rr(Reg::Rax, Reg::Rcx);
                    asm.mov_ri64(Reg::R8, 1u64 << (lbits - 1));
                    asm.test_rr(Reg::Rax, Reg::R8);
                    asm.setcc_zext(Cc::Ne, Reg::Rax);
                }
                PcodeOp::IntLeft => {
                    let zero_lbl = asm.new_label();
                    let done_lbl = asm.new_label();
                    asm.cmp_ri(Reg::Rcx, lbits);
                    asm.jcc(Cc::Ae, zero_lbl);
                    asm.shl_cl(Reg::Rax);
                    asm.jmp(done_lbl);
                    asm.bind(zero_lbl);
                    asm.xor_r32(Reg::Rax, Reg::Rax);
                    asm.bind(done_lbl);
                    asm.zext_in_place(Reg::Rax, dst_size);
                }
                PcodeOp::IntRight => {
                    let zero_lbl = asm.new_label();
                    let done_lbl = asm.new_label();
                    asm.cmp_ri(Reg::Rcx, lbits);
                    asm.jcc(Cc::Ae, zero_lbl);
                    asm.shr_cl(Reg::Rax);
                    asm.jmp(done_lbl);
                    asm.bind(zero_lbl);
                    asm.xor_r32(Reg::Rax, Reg::Rax);
                    asm.bind(done_lbl);
                    asm.zext_in_place(Reg::Rax, dst_size);
                }
                PcodeOp::IntSRight => {
                    let clamp_lbl = asm.new_label();
                    let done_lbl = asm.new_label();
                    asm.sext_in_place(Reg::Rax, lsize);
                    asm.cmp_ri(Reg::Rcx, lbits);
                    asm.jcc(Cc::Ae, clamp_lbl);
                    asm.sar_cl(Reg::Rax);
                    asm.jmp(done_lbl);
                    asm.bind(clamp_lbl);
                    asm.sar_imm(Reg::Rax, 63);
                    asm.bind(done_lbl);
                    asm.zext_in_place(Reg::Rax, dst_size);
                }
                PcodeOp::BoolAnd => {
                    asm.test_rr(Reg::Rax, Reg::Rax);
                    asm.setcc_zext(Cc::Ne, Reg::Rax);
                    asm.test_rr(Reg::Rcx, Reg::Rcx);
                    asm.setcc_zext(Cc::Ne, Reg::Rcx);
                    asm.and_r32_r32(Reg::Rax, Reg::Rcx);
                }
                PcodeOp::BoolOr => {
                    asm.test_rr(Reg::Rax, Reg::Rax);
                    asm.setcc_zext(Cc::Ne, Reg::Rax);
                    asm.test_rr(Reg::Rcx, Reg::Rcx);
                    asm.setcc_zext(Cc::Ne, Reg::Rcx);
                    asm.or_r32_r32(Reg::Rax, Reg::Rcx);
                }
                PcodeOp::BoolXor => {
                    asm.test_rr(Reg::Rax, Reg::Rax);
                    asm.setcc_zext(Cc::Ne, Reg::Rax);
                    asm.test_rr(Reg::Rcx, Reg::Rcx);
                    asm.setcc_zext(Cc::Ne, Reg::Rcx);
                    asm.xor_r32(Reg::Rax, Reg::Rcx);
                }
                PcodeOp::Piece => {
                    let shift = u32::from(rsize) * 8;
                    if shift >= 64 {
                        asm.mov_rr(Reg::Rax, Reg::Rcx);
                    } else {
                        asm.shl_imm(Reg::Rax, shift as u8);
                        asm.or_rr(Reg::Rax, Reg::Rcx);
                    }
                    asm.zext_in_place(Reg::Rax, dst_size);
                }
                _ => {
                    asm.xor_r32(Reg::Rax, Reg::Rax);
                }
            }
        }
    }
}
