// SPDX-License-Identifier: MIT OR Apache-2.0
//! Fast, pure-Rust Tier-1 baseline `aarch64` (ARMv8-A A64) P-Code compiler emitting W^X-safe
//! machine code for `cit::JitPageArena` (`SlabPoolClass::Cold`).
//!
//! ## Calling & Chaining Convention
//! Every compiled block exports the standard AAPCS64 C-ABI signature
//! `extern "C" fn(*mut JitContext) -> u32` (`x0` = `ctx`, return value in `w0`).
//! Callee-saved registers `x19..=x22`, `x29` (`FP`), and `x30` (`LR`) are preserved in the
//! prologue and restored in the epilogue and before every patchable direct-chain `B imm26`
//! tail-jump (`cit::emit_patchable_aarch64_b`, `±128 MiB`) and inline IBTC `BR` tail-jump.
//!
//! Compiles on all non-Wasm host architectures (including `x86_64`) so CI can assemble,
//! decode via `gndli-sleigh`, and execute via `gndli-emu` without needing native ARM64 silicon.

#![forbid(unsafe_code)]

use cit::{
    BranchPatchKind, HookSiteKind, PATCHABLE_AARCH64_B_BYTES, PatchableHookSite, TrapSiteRecord,
    emit_patchable_aarch64_b,
};
use gndli_lift::BasicBlock;
#[cfg(not(target_arch = "aarch64"))]
use gndli_sleigh::IsaInfo;
#[cfg(target_arch = "aarch64")]
use gndli_sleigh::{ContextState, IsaInfo};

use crate::a64_asm::{
    A64_INSN_BYTES, A64Asm, Cond, Label, MAX_SIMM9, MIN_SIMM9, MemWidth, Reg64, fits_imm12,
    fits_uoff,
};
use crate::abi::{JitExitReason, STORE_STATUS_SMC, ctx_off, helper_off};
use crate::error::JitError;
#[cfg(target_arch = "aarch64")]
use crate::pcode_opt::optimize_decoded_with_policy;
use crate::pcode_opt::{
    BranchTarget, LowerPolicy, MAX_UNDO_SLOTS, OptBlock, OptDest, OptInst, OptInstKind, OptOp,
    OptOperand, OptOptions, UndoSlot, optimize_block_with_policy, width_mask,
};
use crate::tier1_a64_ext::{
    DynExitCtx, emit_alu, emit_arm_branch_ind, emit_branch_ind, emit_div_rem, emit_div128,
    emit_load_ram, emit_load_ram_pair, emit_store_ram, emit_store_ram_pair, emit_store_ram_quad,
    emit_store_ram_span, emit_zero_cache_line,
};
#[cfg(target_arch = "aarch64")]
use crate::tier1_cache::{Tier1CompiledMeta, Tier1Scratch};

/// Callee-saved host register holding `*mut JitContext`.
pub(crate) const REG_CTX: Reg64 = Reg64::X19;
/// Callee-saved host register holding `JitContext::regs_ptr`.
pub(crate) const REG_REGS: Reg64 = Reg64::X20;
/// Callee-saved host register holding `JitContext::unique_ptr`.
pub(crate) const REG_UNIQUE: Reg64 = Reg64::X21;
/// Callee-saved host register tracking whether a store in this block triggered SMC (`0` or `1`).
pub(crate) const REG_SMC: Reg64 = Reg64::X22;

/// Primary caller-saved scratch register (ALU lhs / result).
pub(crate) const SCR_A: Reg64 = Reg64::X9;
/// Secondary caller-saved scratch register (ALU rhs).
pub(crate) const SCR_B: Reg64 = Reg64::X10;
/// Tertiary caller-saved scratch register.
pub(crate) const SCR_C: Reg64 = Reg64::X11;
/// Quaternary caller-saved scratch register.
pub(crate) const SCR_D: Reg64 = Reg64::X12;
/// Fifth caller-saved scratch register.
pub(crate) const SCR_E: Reg64 = Reg64::X13;
/// Reserved scratch register used only for materializing out-of-range load/store byte offsets.
pub(crate) const SCR_ADDR: Reg64 = Reg64::X15;

/// Bytes reserved at the base of the frame for the three saved register pairs
/// (`x29/x30`, `x19/x20`, `x21/x22`).
const SAVED_PAIRS_BYTES: i32 = 48;
const PAIR_OFF_X19_X20: i32 = 16;
const PAIR_OFF_X21_X22: i32 = 32;
/// Stack frame size for the standalone breakpoint hook trampoline (`x29/x30` + saved `x0`).
const TRAMP_FRAME_BYTES: i32 = 32;
const TRAMP_SAVED_CTX_OFF: u32 = 16;
const TRAMP_CAPACITY_BYTES: usize = 48;
/// Stack alignment required by AAPCS64 (`16` bytes).
const STACK_ALIGN: i32 = 16;
/// Byte width of one saved undo slot on the stack.
const UNDO_SLOT_BYTES: u32 = 8;
/// Initial estimated output bytes per optimized P-Code op.
const EST_BYTES_PER_OP: usize = 24;
/// Base estimated output bytes for prologue, epilogue, and cold exit stubs.
const EST_BASE_BYTES: usize = 256;
/// Bits per byte.
const BITS_PER_BYTE: u32 = 8;
/// Bit width of a 64-bit value.
const BITS_U64: u32 = 64;
/// Non-zero `smc_pending` marker value.
const SMC_FLAG_SET: u16 = 1;

/// Pending 4-byte patchable AArch64 `B imm26` exit placeholder emitted by [`compile_tier1_a64`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChainExitPatch {
    /// Guest target PC of this direct exit.
    pub target_pc: u64,
    /// XOR delta between target `next_ctx_w0` and this block's `entry_ctx.words[0]`.
    pub target_ctx_w0_xor: u32,
    /// Byte offset of the 4-byte `NOP` reservation inside the unpatched machine-code buffer.
    pub placeholder_off: usize,
    /// Byte offset of the unchained `NextBlock; ret` fallback stub immediately after the branch.
    pub fallback_off: usize,
}

/// Resolved AArch64 direct-chain exit descriptor after publishing into `cit::JitPageArena`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedChainExit {
    /// Guest target PC.
    pub target_pc: u64,
    /// XOR delta between target `next_ctx_w0` and this block's `entry_ctx.words[0]`.
    pub target_ctx_w0_xor: u32,
    /// Byte offset inside the published slot of the 4-byte naturally aligned `B imm26` word.
    pub patch_offset: usize,
    /// Patch encoding kind (`BranchPatchKind::Aarch64Branch26`).
    pub kind: BranchPatchKind,
    /// Byte offset inside the published slot of the fallback exit stub.
    pub fallback_offset: usize,
}

/// Compiled AArch64 Tier-1 machine-code artifact ready to publish into `cit::JitPageArena`.
#[derive(Debug)]
pub struct Tier1Artifact {
    /// Encoded little-endian AArch64 machine code (length is always a multiple of 4).
    pub code: Vec<u8>,
    /// Normalized [`OptBlock`] consumed during compilation.
    pub opt: OptBlock,
    /// Entry patchable breakpoint hook site (`NOP <-> BL imm26`, 4-byte aligned).
    pub hook_site: PatchableHookSite,
    /// Pending direct-chain exit placeholders finalized by [`finalize_tier1_relocs`].
    pub pending_exits: Vec<ChainExitPatch>,
    /// Per-instruction host-PC trap metadata records.
    pub trap_sites: Vec<TrapSiteRecord>,
}

/// Emits the standalone AArch64 breakpoint hook trampoline for `hook_addr`.
///
/// Preserves AAPCS64 callee-saved state and the caller's `ctx` pointer (`x0`), invokes
/// `hook_addr(ctx)` via `BLR x16`, stores the returned `u32` [`JitExitReason`] into
/// `ctx.exit_reason`, and returns to the patched hook site.
///
/// # Errors
/// Returns [`JitError::Arena`] if instruction encoding fails.
pub fn encode_bp_trampoline(hook_addr: u64) -> Result<Vec<u8>, JitError> {
    let mut asm = A64Asm::with_capacity(TRAMP_CAPACITY_BYTES);
    asm.stp_pre(Reg64::X29, Reg64::X30, Reg64::Sp, -TRAMP_FRAME_BYTES);
    asm.mov(Reg64::X29, Reg64::Sp);
    asm.str_u(Reg64::X0, Reg64::Sp, TRAMP_SAVED_CTX_OFF, MemWidth::B8);
    asm.mov_imm64(Reg64::X16, hook_addr);
    asm.blr(Reg64::X16);
    asm.ldr_u(Reg64::X16, Reg64::Sp, TRAMP_SAVED_CTX_OFF, MemWidth::B8);
    asm.str_u(
        Reg64::X0,
        Reg64::X16,
        ctx_off::EXIT_REASON as u32,
        MemWidth::B4,
    );
    asm.ldp_post(Reg64::X29, Reg64::X30, Reg64::Sp, TRAMP_FRAME_BYTES);
    asm.ret();
    asm.finish()
        .map_err(|reason| JitError::Arena(reason.to_string()))
}

/// Finalizes all pending patchable AArch64 `B imm26` exit jumps from borrowed code/exit slices.
///
/// # Errors
/// Returns [`JitError::Reloc`] if a placeholder lies outside `dst`, or [`JitError::Chain`] if
/// `rx_ptr` is misaligned or a fallback offset exceeds the `±128 MiB` `B imm26` reach.
pub(crate) fn finalize_tier1_relocs_slice(
    dst: &mut [u8],
    rx_ptr: *const u8,
    code: &[u8],
    pending_exits: &[ChainExitPatch],
) -> Result<Vec<ResolvedChainExit>, JitError> {
    if dst.len() < code.len() {
        return Err(JitError::Reloc(
            "tier1 aarch64 staging buffer shorter than artifact code".to_string(),
        ));
    }
    dst[..code.len()].copy_from_slice(code);
    let rx_base = rx_ptr.addr();
    let mut resolved = Vec::with_capacity(pending_exits.len());
    for exit in pending_exits {
        let end = exit
            .placeholder_off
            .checked_add(PATCHABLE_AARCH64_B_BYTES)
            .ok_or_else(|| {
                JitError::Reloc("tier1 aarch64 chain placeholder offset overflow".to_string())
            })?;
        let slice = dst.get_mut(exit.placeholder_off..end).ok_or_else(|| {
            JitError::Reloc("tier1 aarch64 chain placeholder exceeds slot length".to_string())
        })?;
        let site = emit_patchable_aarch64_b(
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

/// Finalizes all pending patchable AArch64 `B imm26` exit jumps inside a `cit` staging slice.
///
/// # Errors
/// Returns [`JitError::Reloc`] if a placeholder lies outside `dst`, or [`JitError::Chain`] if
/// `rx_ptr` is misaligned or a fallback offset exceeds the `±128 MiB` `B imm26` reach.
// PUBLIC-SDK: Cross-host AArch64 Tier-1 relocation entrypoint for tests and external tools.
pub fn finalize_tier1_relocs(
    dst: &mut [u8],
    rx_ptr: *const u8,
    artifact: &Tier1Artifact,
) -> Result<Vec<ResolvedChainExit>, JitError> {
    finalize_tier1_relocs_slice(dst, rx_ptr, &artifact.code, &artifact.pending_exits)
}

/// Compiles a lifted [`BasicBlock`] to AArch64 Tier-1 baseline machine code.
///
/// # Errors
/// Returns [`JitError::UnsupportedBlock`] if `block` has no compilable prefix, or
/// [`JitError::CompileFailed`] on an internal encoding error.
// PUBLIC-SDK: Cross-host AArch64 Tier-1 entrypoint mirroring `compile_tier1_x86` for tests and tools.
pub fn compile_tier1_block_a64(
    block: &BasicBlock,
    isa: &IsaInfo,
) -> Result<Tier1Artifact, JitError> {
    let entry_pc = block.insts.first().map_or(0, |i| i.decoded.addr.offset);
    let policy = LowerPolicy {
        allow_wide_store: true,
        allow_tier2_ext: true,
        ..LowerPolicy::default()
    };
    let opt = optimize_block_with_policy(block, isa, OptOptions::default(), policy).ok_or(
        JitError::UnsupportedBlock {
            pc: entry_pc,
            reason: "block ineligible for tier1 aarch64",
        },
    )?;
    if !opt.has_compilable_prefix {
        return Err(JitError::UnsupportedBlock {
            pc: entry_pc,
            reason: "leading instruction requires tier0 fallback",
        });
    }
    compile_tier1_a64(opt)
}

/// Optimizes `scratch.insts` and compiles directly into `scratch` with zero `Vec<u8>` code copies.
///
/// Elides entry `REGS_LEN`/`UNIQUE_LEN` bounds checks because `JitEngine` statically sizes both
/// buffers to at least `JitCodeCache::max_{regs,unique}_bytes()` before every invocation.
#[cfg(target_arch = "aarch64")]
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
        reason: "block ineligible for tier1 aarch64",
    })?;
    if !opt.has_compilable_prefix {
        return Err(JitError::UnsupportedBlock {
            pc: entry_pc,
            reason: "leading instruction requires tier0 fallback",
        });
    }
    let mut sc = A64EmitScratch {
        asm: &mut scratch.asm,
        op_labels: &mut scratch.op_labels,
        cold_direct: &mut scratch.cold_direct,
        cold_bailouts: &mut scratch.cold_bailouts,
        pending_exits: &mut scratch.pending_exits,
        trap_sites: &mut scratch.trap_sites,
    };
    let hook_site = compile_tier1_a64_into(&opt, &mut sc, false, need_trap_sites)?;
    Ok(Tier1CompiledMeta {
        insn_count: opt.insts.len() as u16,
        opt_op_count: opt.opt_op_count,
        min_regs_bytes: opt.min_regs_bytes,
        min_unique_bytes: opt.min_unique_bytes,
        hook_site,
    })
}

pub(crate) struct ColdDirectExit {
    label: Label,
    target_pc: u64,
    ctx_w0: u32,
    retired: u32,
}

pub(crate) struct ColdBailoutExit {
    label: Label,
    inst_pc: u64,
    ctx_w0: u32,
    retired: u32,
}

struct A64EmitScratch<'a> {
    asm: &'a mut A64Asm,
    op_labels: &'a mut Vec<Label>,
    cold_direct: &'a mut Vec<ColdDirectExit>,
    cold_bailouts: &'a mut Vec<ColdBailoutExit>,
    pending_exits: &'a mut Vec<ChainExitPatch>,
    trap_sites: &'a mut Vec<TrapSiteRecord>,
}

struct EmitState<'a> {
    op_labels: &'a mut Vec<Label>,
    cold_direct: &'a mut Vec<ColdDirectExit>,
    cold_bailouts: &'a mut Vec<ColdBailoutExit>,
    frame_bytes: i32,
    epilogue_lbl: Label,
    smc_exit_lbl: Label,
}

/// Compiles a pre-optimized [`OptBlock`] to AArch64 Tier-1 baseline machine code (with entry
/// bounds checks enabled for standalone callers).
///
/// # Errors
/// Returns [`JitError::InvalidBlock`] if any instruction exceeds [`MAX_UNDO_SLOTS`] or uses an
/// unsupported scalar width, or [`JitError::CompileFailed`] if a branch fixup overflows range.
pub fn compile_tier1_a64(opt: OptBlock) -> Result<Tier1Artifact, JitError> {
    let cap = opt
        .opt_op_count
        .saturating_mul(EST_BYTES_PER_OP)
        .saturating_add(EST_BASE_BYTES);
    let mut asm = A64Asm::with_capacity(cap);
    let mut op_labels = Vec::new();
    let mut cold_direct = Vec::new();
    let mut cold_bailouts = Vec::new();
    let mut pending_exits = Vec::new();
    let mut trap_sites = Vec::with_capacity(opt.insts.len());
    let mut sc = A64EmitScratch {
        asm: &mut asm,
        op_labels: &mut op_labels,
        cold_direct: &mut cold_direct,
        cold_bailouts: &mut cold_bailouts,
        pending_exits: &mut pending_exits,
        trap_sites: &mut trap_sites,
    };
    let hook_site = compile_tier1_a64_into(&opt, &mut sc, true, true)?;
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

fn compile_tier1_a64_into(
    opt: &OptBlock,
    sc: &mut A64EmitScratch<'_>,
    check_bounds: bool,
    need_trap_sites: bool,
) -> Result<PatchableHookSite, JitError> {
    let mut max_undo = 0usize;
    let mut block_has_store = false;
    for inst in &opt.insts {
        if let OptInstKind::Ops {
            undo_slots,
            has_store,
            ..
        } = &inst.kind
        {
            if undo_slots.len() > MAX_UNDO_SLOTS {
                return Err(JitError::InvalidBlock {
                    pc: inst.pc,
                    detail: format!(
                        "instruction undo slot count {} exceeds MAX_UNDO_SLOTS ({MAX_UNDO_SLOTS})",
                        undo_slots.len()
                    ),
                });
            }
            max_undo = max_undo.max(undo_slots.len());
            if *has_store {
                block_has_store = true;
            }
        }
    }
    let undo_raw = (max_undo as i32) * (UNDO_SLOT_BYTES as i32);
    let undo_aligned = ((undo_raw + STACK_ALIGN - 1) / STACK_ALIGN) * STACK_ALIGN;
    let frame_bytes = SAVED_PAIRS_BYTES + undo_aligned;

    sc.asm.reset();
    sc.cold_direct.clear();
    sc.cold_bailouts.clear();
    sc.pending_exits.clear();
    sc.trap_sites.clear();
    let asm = &mut *sc.asm;

    let budget_exit_lbl = asm.new_label();
    let bounds_bail_lbl = check_bounds.then(|| asm.new_label());
    let epilogue_lbl = asm.new_label();
    let smc_exit_lbl = asm.new_label();

    // --- Prologue ---
    asm.stp_pre(Reg64::X29, Reg64::X30, Reg64::Sp, -frame_bytes);
    asm.mov(Reg64::X29, Reg64::Sp);
    asm.stp(REG_CTX, REG_REGS, Reg64::Sp, PAIR_OFF_X19_X20);
    asm.stp(REG_UNIQUE, REG_SMC, Reg64::Sp, PAIR_OFF_X21_X22);
    asm.mov(REG_CTX, Reg64::X0);
    asm.ldr_u(REG_REGS, REG_CTX, ctx_off::REGS_PTR as u32, MemWidth::B8);
    if opt.min_unique_bytes > 0 {
        asm.ldr_u(
            REG_UNIQUE,
            REG_CTX,
            ctx_off::UNIQUE_PTR as u32,
            MemWidth::B8,
        );
    }
    if block_has_store {
        asm.movz(REG_SMC, 0, 0);
    }

    // Optional entry buffer-bounds check (elided when `JitEngine` pre-sizes `regs`/`unique`).
    if let Some(bail_lbl) = bounds_bail_lbl {
        if opt.min_regs_bytes > 0 {
            asm.ldr_u(SCR_A, REG_CTX, ctx_off::REGS_LEN as u32, MemWidth::B8);
            emit_cmp_u64(asm, SCR_A, opt.min_regs_bytes as u64, SCR_B);
            asm.b_cond(Cond::Cc, bail_lbl);
        }
        if opt.min_unique_bytes > 0 {
            asm.ldr_u(SCR_A, REG_CTX, ctx_off::UNIQUE_LEN as u32, MemWidth::B8);
            emit_cmp_u64(asm, SCR_A, opt.min_unique_bytes as u64, SCR_B);
            asm.b_cond(Cond::Cc, bail_lbl);
        }
    }

    // Budget check before executing any instruction in this block.
    asm.ldr_u(SCR_A, REG_CTX, ctx_off::ICOUNT_BUDGET as u32, MemWidth::B8);
    emit_cmp_u64(asm, SCR_A, opt.insts.len() as u64, SCR_B);
    asm.b_cond(Cond::Cc, budget_exit_lbl);

    // Zero-overhead patchable breakpoint hook site (`NOP <-> BL bp_trampoline`).
    asm.str_u(
        Reg64::Xzr,
        REG_CTX,
        ctx_off::EXIT_REASON as u32,
        MemWidth::B4,
    );
    asm.mov(Reg64::X0, REG_CTX);
    let hook_patch_off = asm.nop();
    let hook_site = PatchableHookSite {
        patch_offset: hook_patch_off,
        len: A64_INSN_BYTES,
        kind: HookSiteKind::Aarch64BlImm26,
    };
    let hook_ok = asm.new_label();
    asm.ldr_u(
        Reg64::X0,
        REG_CTX,
        ctx_off::EXIT_REASON as u32,
        MemWidth::B4,
    );
    asm.cbz_w(Reg64::X0.as_w(), hook_ok);
    asm.mov_imm64(SCR_A, opt.entry_pc);
    asm.str_u(SCR_A, REG_CTX, ctx_off::NEXT_PC as u32, MemWidth::B8);
    emit_store_ctx_u32(asm, ctx_off::NEXT_CTX_W0 as u32, opt.entry_ctx.words[0]);
    asm.b(epilogue_lbl);
    asm.bind(hook_ok);

    let mut last_trap_end = 0u32;
    let mut emit_state = EmitState {
        op_labels: sc.op_labels,
        cold_direct: sc.cold_direct,
        cold_bailouts: sc.cold_bailouts,
        frame_bytes,
        epilogue_lbl,
        smc_exit_lbl,
    };

    for inst in &opt.insts {
        emit_inst(asm, inst, opt, &mut emit_state)?;
        if need_trap_sites {
            let cur_end = asm.offset() as u32;
            if cur_end > last_trap_end {
                sc.trap_sites.push(TrapSiteRecord {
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
        asm.b(ft_lbl);
        sc.cold_direct.push(ColdDirectExit {
            label: ft_lbl,
            target_pc: opt.fallthrough_pc,
            ctx_w0: opt.fallthrough_ctx_w0,
            retired: opt.insts.len() as u32,
        });
    }

    // --- Cold direct-chainable exit stubs ---
    for exit in sc.cold_direct.iter() {
        asm.bind(exit.label);
        emit_commit_counts(asm, exit.retired);
        asm.mov_imm64(SCR_A, exit.target_pc);
        asm.str_u(SCR_A, REG_CTX, ctx_off::NEXT_PC as u32, MemWidth::B8);
        emit_store_ctx_u32(asm, ctx_off::NEXT_CTX_W0 as u32, exit.ctx_w0);
        if block_has_store {
            asm.cbnz_w(REG_SMC.as_w(), smc_exit_lbl);
        }
        let chain_budget_zero = asm.new_label();
        asm.ldr_u(SCR_A, REG_CTX, ctx_off::ICOUNT_BUDGET as u32, MemWidth::B8);
        asm.cbz(SCR_A, chain_budget_zero);

        // Restore uniform AAPCS64 frame with `x0 = ctx` and execute patchable `B imm26` tail-jump.
        asm.mov(Reg64::X0, REG_CTX);
        emit_restore_frame(asm, frame_bytes);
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
        sc.pending_exits.push(ChainExitPatch {
            target_pc: exit.target_pc,
            target_ctx_w0_xor: exit.ctx_w0 ^ opt.entry_ctx.words[0],
            placeholder_off,
            fallback_off,
        });

        asm.bind(chain_budget_zero);
        emit_exit_reason_and_branch(asm, JitExitReason::BudgetExhausted, epilogue_lbl);
    }

    // --- Cold bailout stubs ---
    for bail in sc.cold_bailouts.iter() {
        asm.bind(bail.label);
        emit_commit_counts(asm, bail.retired);
        asm.mov_imm64(SCR_A, bail.inst_pc);
        asm.str_u(SCR_A, REG_CTX, ctx_off::NEXT_PC as u32, MemWidth::B8);
        emit_store_ctx_u32(asm, ctx_off::NEXT_CTX_W0 as u32, bail.ctx_w0);
        emit_exit_reason_and_branch(asm, JitExitReason::BailoutToInterp, epilogue_lbl);
    }

    // --- Shared budget-exhausted exit ---
    asm.bind(budget_exit_lbl);
    asm.mov_imm64(SCR_A, opt.entry_pc);
    asm.str_u(SCR_A, REG_CTX, ctx_off::NEXT_PC as u32, MemWidth::B8);
    emit_store_ctx_u32(asm, ctx_off::NEXT_CTX_W0 as u32, opt.entry_ctx.words[0]);
    emit_exit_reason_and_branch(asm, JitExitReason::BudgetExhausted, epilogue_lbl);

    // --- Optional buffer-bounds bailout ---
    if let Some(bail_lbl) = bounds_bail_lbl {
        asm.bind(bail_lbl);
        asm.mov_imm64(SCR_A, opt.entry_pc);
        asm.str_u(SCR_A, REG_CTX, ctx_off::NEXT_PC as u32, MemWidth::B8);
        emit_store_ctx_u32(asm, ctx_off::NEXT_CTX_W0 as u32, opt.entry_ctx.words[0]);
        emit_exit_reason_and_branch(asm, JitExitReason::BailoutToInterp, epilogue_lbl);
    }

    // --- Shared SMC exit (next_pc, next_ctx_w0, and counts already committed) ---
    asm.bind(smc_exit_lbl);
    emit_exit_reason_and_branch(asm, JitExitReason::Smc, epilogue_lbl);

    // --- Common epilogue (returns `w0`) ---
    asm.bind(epilogue_lbl);
    emit_restore_frame(asm, frame_bytes);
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

pub(crate) fn emit_restore_frame(asm: &mut A64Asm, frame_bytes: i32) {
    asm.ldp(REG_UNIQUE, REG_SMC, Reg64::Sp, PAIR_OFF_X21_X22);
    asm.ldp(REG_CTX, REG_REGS, Reg64::Sp, PAIR_OFF_X19_X20);
    asm.ldp_post(Reg64::X29, Reg64::X30, Reg64::Sp, frame_bytes);
}

fn emit_exit_reason_and_branch(asm: &mut A64Asm, reason: JitExitReason, epilogue_lbl: Label) {
    asm.movz_w(Reg64::X0.as_w(), reason as u16, 0);
    asm.str_u(
        Reg64::X0,
        REG_CTX,
        ctx_off::EXIT_REASON as u32,
        MemWidth::B4,
    );
    asm.b(epilogue_lbl);
}

fn emit_inst(
    asm: &mut A64Asm,
    inst: &OptInst,
    opt: &OptBlock,
    state: &mut EmitState<'_>,
) -> Result<(), JitError> {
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
        asm.b(lbl);
        state.cold_bailouts.push(ColdBailoutExit {
            label: lbl,
            inst_pc: inst.pc,
            ctx_w0: opt.entry_ctx.words[0],
            retired: retired_before,
        });
        return Ok(());
    };

    // Save undo slots for instruction-atomic fault/bailout rollback.
    for (u_idx, slot) in undo_slots.iter().enumerate() {
        let width = require_width(slot.size, inst.pc)?;
        emit_load_off(asm, SCR_A, REG_REGS, slot.reg_offset, width);
        let stack_off = (SAVED_PAIRS_BYTES as u32) + (u_idx as u32) * UNDO_SLOT_BYTES;
        asm.str_u(SCR_A, Reg64::Sp, stack_off, MemWidth::B8);
    }

    let has_intra_branch = ops.iter().any(|op| {
        matches!(
            op,
            OptOp::Branch {
                target: BranchTarget::IntraOp(_)
            } | OptOp::CBranch {
                target: BranchTarget::IntraOp(_),
                ..
            }
        )
    });
    if has_intra_branch {
        state.op_labels.clear();
        state.op_labels.reserve(ops.len() + 1);
        for _ in 0..=ops.len() {
            state.op_labels.push(asm.new_label());
        }
    }

    let fault_rollback_lbl = asm.new_label();
    let bail_rollback_lbl = asm.new_label();
    let mut used_fault_rollback = false;
    let mut used_bail_rollback = false;

    for (op_idx, &op) in ops.iter().enumerate() {
        if has_intra_branch {
            asm.bind(state.op_labels[op_idx]);
        }
        match op {
            OptOp::Alu {
                op: opcode,
                dst,
                lhs,
                rhs,
            } => {
                emit_alu(asm, opcode, dst.size(), lhs, rhs, inst.pc)?;
                store_dest(asm, dst, SCR_A, inst.pc)?;
            }
            OptOp::SubPiece {
                dst,
                src,
                byte_offset,
            } => {
                let dst_w = require_width(dst.size(), inst.pc)?;
                let shift = u32::from(byte_offset) * BITS_PER_BYTE;
                if shift >= BITS_U64 {
                    asm.movz(SCR_A, 0, 0);
                } else {
                    load_operand(asm, SCR_A, src, inst.pc)?;
                    if shift > 0 {
                        asm.lsr_imm(SCR_A, SCR_A, shift as u8);
                    }
                    asm.zext(SCR_A, SCR_A, dst_w);
                }
                store_dest(asm, dst, SCR_A, inst.pc)?;
            }
            OptOp::UMulHi { dst, lhs, rhs } => {
                let dst_w = require_width(dst.size(), inst.pc)?;
                load_operand(asm, SCR_A, lhs, inst.pc)?;
                load_operand(asm, SCR_B, rhs, inst.pc)?;
                asm.umulh(SCR_A, SCR_A, SCR_B);
                asm.zext(SCR_A, SCR_A, dst_w);
                store_dest(asm, dst, SCR_A, inst.pc)?;
            }
            OptOp::BailIfNonZero { cond } => {
                used_bail_rollback = true;
                load_operand(asm, SCR_A, cond, inst.pc)?;
                asm.cbnz(SCR_A, bail_rollback_lbl);
            }
            OptOp::LoadRam { dst, addr } => {
                used_fault_rollback = true;
                emit_load_ram(asm, dst, addr, fault_rollback_lbl, inst.pc)?;
            }
            OptOp::StoreRam { addr, val } => {
                used_fault_rollback = true;
                emit_store_ram(asm, addr, val, fault_rollback_lbl, inst.pc)?;
            }
            OptOp::LoadRamPair {
                addr,
                dst_lo,
                dst_hi,
            } => {
                used_fault_rollback = true;
                emit_load_ram_pair(asm, (dst_lo, dst_hi), addr, fault_rollback_lbl, inst.pc)?;
            }
            OptOp::StoreRamPair { addr, lo, hi } => {
                used_fault_rollback = true;
                emit_store_ram_pair(asm, addr, (lo, hi), fault_rollback_lbl, inst.pc)?;
            }
            OptOp::StoreRamQuad { addr, words } => {
                used_fault_rollback = true;
                emit_store_ram_quad(asm, addr, words, fault_rollback_lbl, inst.pc)?;
            }
            OptOp::StoreRamSpan {
                addr,
                src_unique,
                byte_len,
            } => {
                used_fault_rollback = true;
                emit_store_ram_span(asm, addr, src_unique, byte_len, fault_rollback_lbl, inst.pc)?;
            }
            OptOp::ZeroCacheLine { addr } => {
                used_fault_rollback = true;
                emit_zero_cache_line(asm, addr, fault_rollback_lbl, inst.pc)?;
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
                    false,
                    (dst_q, dst_r),
                    (lo, hi, div),
                    fault_rollback_lbl,
                    inst.pc,
                )?;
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
                    true,
                    (dst_q, dst_r),
                    (lo, hi, div),
                    fault_rollback_lbl,
                    inst.pc,
                )?;
            }
            OptOp::LoadSpace { dst, space, addr } => {
                used_fault_rollback = true;
                let dst_w = require_width(dst.size(), inst.pc)?;
                load_operand(asm, Reg64::X2, addr, inst.pc)?;
                asm.mov(Reg64::X0, REG_CTX);
                asm.mov_imm32(Reg64::X1.as_w(), u32::from(space.0));
                asm.mov_imm32(Reg64::X3.as_w(), u32::from(dst.size()));
                emit_store_ctx_pc(asm, inst.pc);
                emit_call_helper(asm, helper_off::SPACE_LOAD as u32);
                asm.ldr_u(SCR_B, REG_CTX, ctx_off::EXIT_REASON as u32, MemWidth::B4);
                asm.cbnz_w(SCR_B.as_w(), fault_rollback_lbl);
                asm.zext(SCR_A, Reg64::X0, dst_w);
                store_dest(asm, dst, SCR_A, inst.pc)?;
            }
            OptOp::StoreSpace { space, addr, val } => {
                used_fault_rollback = true;
                load_operand(asm, Reg64::X2, addr, inst.pc)?;
                load_operand(asm, Reg64::X3, val, inst.pc)?;
                asm.mov(Reg64::X0, REG_CTX);
                asm.mov_imm32(Reg64::X1.as_w(), u32::from(space.0));
                asm.mov_imm32(Reg64::X4.as_w(), u32::from(val.size()));
                emit_store_ctx_pc(asm, inst.pc);
                emit_call_helper(asm, helper_off::SPACE_STORE as u32);
                emit_check_store_status(asm, fault_rollback_lbl);
            }
            OptOp::DivRem {
                op: opcode,
                dst,
                lhs,
                rhs,
            } => {
                used_bail_rollback = true;
                emit_div_rem(asm, opcode, dst, lhs, rhs, bail_rollback_lbl, inst.pc)?;
            }
            OptOp::Branch { target } => match target {
                BranchTarget::IntraOp(t) => {
                    let target_lbl =
                        *state
                            .op_labels
                            .get(t)
                            .ok_or_else(|| JitError::InvalidBlock {
                                pc: inst.pc,
                                detail: format!("intra-op branch index {t} out of bounds"),
                            })?;
                    asm.b(target_lbl);
                }
                BranchTarget::ExternalPc(pc) => {
                    let lbl = asm.new_label();
                    asm.b(lbl);
                    state.cold_direct.push(ColdDirectExit {
                        label: lbl,
                        target_pc: pc,
                        ctx_w0: inst.next_ctx_w0,
                        retired: retired_after,
                    });
                }
            },
            OptOp::CBranch { target, cond } => {
                load_operand(asm, SCR_A, cond, inst.pc)?;
                match target {
                    BranchTarget::IntraOp(t) => {
                        let target_lbl =
                            *state
                                .op_labels
                                .get(t)
                                .ok_or_else(|| JitError::InvalidBlock {
                                    pc: inst.pc,
                                    detail: format!("intra-op cbranch index {t} out of bounds"),
                                })?;
                        asm.cbnz(SCR_A, target_lbl);
                    }
                    BranchTarget::ExternalPc(pc) => {
                        let lbl = asm.new_label();
                        asm.cbnz(SCR_A, lbl);
                        state.cold_direct.push(ColdDirectExit {
                            label: lbl,
                            target_pc: pc,
                            ctx_w0: inst.next_ctx_w0,
                            retired: retired_after,
                        });
                    }
                }
            }
            OptOp::BranchInd { target } => {
                emit_branch_ind(
                    asm,
                    target,
                    DynExitCtx {
                        addr_mask: opt.addr_mask,
                        next_ctx_w0: inst.next_ctx_w0,
                        retired_after,
                        frame_bytes: state.frame_bytes,
                        smc_exit_lbl: state.smc_exit_lbl,
                        epilogue_lbl: state.epilogue_lbl,
                        check_smc: *has_store,
                    },
                    inst.pc,
                )?;
            }
            OptOp::ArmBranchInd {
                target,
                tmode,
                tmode_bit,
            } => {
                emit_arm_branch_ind(
                    asm,
                    target,
                    tmode,
                    tmode_bit,
                    DynExitCtx {
                        addr_mask: opt.addr_mask,
                        next_ctx_w0: inst.next_ctx_w0,
                        retired_after,
                        frame_bytes: state.frame_bytes,
                        smc_exit_lbl: state.smc_exit_lbl,
                        epilogue_lbl: state.epilogue_lbl,
                        check_smc: *has_store,
                    },
                    inst.pc,
                )?;
            }
            OptOp::Float { .. } | OptOp::FloatExt { .. } | OptOp::VecFloat { .. } => {
                used_bail_rollback = true;
                asm.b(bail_rollback_lbl);
            }
        }
    }

    if has_intra_branch {
        asm.bind(state.op_labels[ops.len()]);
    }

    if *has_store {
        let no_smc = asm.new_label();
        asm.cbz_w(REG_SMC.as_w(), no_smc);
        emit_commit_counts(asm, retired_after);
        asm.mov_imm64(SCR_A, inst.fallthrough_pc);
        asm.str_u(SCR_A, REG_CTX, ctx_off::NEXT_PC as u32, MemWidth::B8);
        emit_store_ctx_u32(asm, ctx_off::NEXT_CTX_W0 as u32, inst.next_ctx_w0);
        asm.b(state.smc_exit_lbl);
        asm.bind(no_smc);
    }

    if used_fault_rollback || used_bail_rollback {
        let skip_handlers = asm.new_label();
        asm.b(skip_handlers);
        if used_fault_rollback {
            asm.bind(fault_rollback_lbl);
            emit_restore_undo(asm, undo_slots, inst.pc)?;
            emit_commit_counts(asm, retired_before);
            asm.mov_imm64(SCR_A, inst.pc);
            asm.str_u(SCR_A, REG_CTX, ctx_off::NEXT_PC as u32, MemWidth::B8);
            emit_store_ctx_u32(asm, ctx_off::NEXT_CTX_W0 as u32, opt.entry_ctx.words[0]);
            asm.ldr_u(
                Reg64::X0,
                REG_CTX,
                ctx_off::EXIT_REASON as u32,
                MemWidth::B4,
            );
            asm.b(state.epilogue_lbl);
        }
        if used_bail_rollback {
            asm.bind(bail_rollback_lbl);
            emit_restore_undo(asm, undo_slots, inst.pc)?;
            let lbl = asm.new_label();
            asm.b(lbl);
            state.cold_bailouts.push(ColdBailoutExit {
                label: lbl,
                inst_pc: inst.pc,
                ctx_w0: opt.entry_ctx.words[0],
                retired: retired_before,
            });
        }
        asm.bind(skip_handlers);
    }

    Ok(())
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
    pc: u64,
) -> Result<(), JitError> {
    match op {
        OptOperand::Const { value, size } => {
            let _w = require_width(size, pc)?;
            asm.mov_imm64(dst, value & width_mask(size));
        }
        OptOperand::Reg { offset, size } => {
            let w = require_width(size, pc)?;
            emit_load_off(asm, dst, REG_REGS, offset, w);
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
    pc: u64,
) -> Result<(), JitError> {
    match dst {
        OptDest::Reg { offset, size } => {
            let w = require_width(size, pc)?;
            emit_store_off(asm, src, REG_REGS, offset, w);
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

pub(crate) fn emit_commit_counts(asm: &mut A64Asm, retired: u32) {
    if retired == 0 {
        return;
    }
    let delta = u64::from(retired);
    asm.ldr_u(SCR_A, REG_CTX, ctx_off::INSNS_EXECUTED as u32, MemWidth::B8);
    if fits_imm12(delta) {
        asm.add_imm(SCR_A, SCR_A, retired as u16, false);
    } else {
        asm.mov_imm64(SCR_B, delta);
        asm.add(SCR_A, SCR_A, SCR_B);
    }
    asm.str_u(SCR_A, REG_CTX, ctx_off::INSNS_EXECUTED as u32, MemWidth::B8);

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

fn emit_restore_undo(asm: &mut A64Asm, undo_slots: &[UndoSlot], pc: u64) -> Result<(), JitError> {
    for (u_idx, slot) in undo_slots.iter().enumerate().rev() {
        let width = require_width(slot.size, pc)?;
        let stack_off = (SAVED_PAIRS_BYTES as u32) + (u_idx as u32) * UNDO_SLOT_BYTES;
        asm.ldr_u(SCR_B, Reg64::Sp, stack_off, MemWidth::B8);
        emit_store_off(asm, SCR_B, REG_REGS, slot.reg_offset, width);
    }
    Ok(())
}
