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

use cit::{BranchPatchKind, HookSiteKind, PatchableHookSite, TrapSiteRecord};
use gndli_lift::BasicBlock;
use gndli_sleigh::IsaInfo;

use crate::a64_asm::{A64_INSN_BYTES, A64Asm, Cond, Label, MemWidth, Reg64};
use crate::abi::{ctx_off, helper_off};
use crate::error::JitError;
use crate::pcode_opt::{
    BranchTarget, LowerPolicy, MAX_UNDO_SLOTS, OptBlock, OptInst, OptInstKind, OptOp, OptOperand,
    OptOptions, optimize_block_with_policy,
};
pub use crate::pinned_abi::encode_a64_bp_trampoline as encode_bp_trampoline;
pub(crate) use crate::pinned_abi::finalize_tier1_a64_relocs_slice as finalize_tier1_relocs_slice;
use crate::pinned_abi::{
    A64_EXTRA_PIN_REG, A64_PIN_REGS, A64PinCtx, PinnedGprAbi, select_a64_extra_pin_reg,
};
use crate::tier1_a64_alu::{
    DivRemA64Args, FastSysregEmitArgs, emit_alu, emit_div_rem, emit_fast_sysreg, emit_restore_undo,
};
pub(crate) use crate::tier1_a64_alu::{
    emit_call_helper, emit_check_store_status, emit_cmp_u64, emit_commit_counts, emit_load_off,
    emit_store_ctx_pc, emit_store_ctx_u32, emit_store_off, load_operand, require_width, store_dest,
};
use crate::tier1_a64_ext::{
    CallOtherA64Args, ColdExitsA64Args, CsrEmitArgs, DynExitCtx, MemEmitCtx, emit_arm_branch_ind,
    emit_branch_ind, emit_callother_inline, emit_cold_exits, emit_csr_access, emit_div128,
    emit_load_ram, emit_load_ram_pair, emit_store_ram, emit_store_ram_pair, emit_store_ram_quad,
    emit_store_ram_span, emit_zero_cache_line,
};
#[cfg(target_arch = "aarch64")]
use crate::tier1_cache::{Tier1CompiledMeta, Tier1Scratch};

/// Calling convention exported by a Tier-1 AArch64 compiled block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum A64EntryAbi {
    /// Legacy AAPCS64 1-arg `(x0 = ctx) -> w0` (for standalone unit tests).
    Aapcs64,
    /// Unified Cranelift 0.138 `CallConv::Tail` `(x2 = ctx, x3..x7 = g0..g4) -> w2`.
    Tail(PinnedGprAbi),
}

impl A64EntryAbi {
    #[inline]
    pub(crate) const fn is_tail(self) -> bool {
        matches!(self, Self::Tail(_))
    }

    #[inline]
    pub(crate) const fn ctx_arg_reg(self) -> Reg64 {
        match self {
            Self::Aapcs64 => Reg64::X0,
            Self::Tail(_) => Reg64::X2,
        }
    }

    #[inline]
    pub(crate) const fn ret_reg(self) -> Reg64 {
        match self {
            Self::Aapcs64 => Reg64::X0,
            Self::Tail(_) => Reg64::X2,
        }
    }

    #[inline]
    pub(crate) const fn pinned_abi(self) -> PinnedGprAbi {
        match self {
            Self::Aapcs64 => PinnedGprAbi::NONE,
            Self::Tail(abi) => abi,
        }
    }
}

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

/// Bytes reserved at the base of the frame for saved register pairs
/// (`x29/x30, x19/x20, x21/x22`, plus `x23..x28` when `PinnedGprAbi` is active).
const SAVED_PAIRS_BYTES_BASE: i32 = 48;
const SAVED_PAIRS_BYTES_TAIL: i32 = 96;
const PAIR_OFF_X19_X20: i32 = 16;
const PAIR_OFF_X21_X22: i32 = 32;
const PAIR_OFF_X23_X24: i32 = 48;
const PAIR_OFF_X25_X26: i32 = 64;
const PAIR_OFF_X27_X28: i32 = 80;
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
    /// `true` when emitted pre-linked straight to an already-published successor (or self-loop).
    pub prelinked: bool,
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
    finalize_tier1_relocs_slice(dst, rx_ptr, &artifact.code, &artifact.pending_exits, &[])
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

/// Compiles a pre-optimized [`OptBlock`] directly into `scratch` with zero `Vec<u8>` code copies,
/// using Cranelift's unified `CallConv::Tail` pinned-GPR ABI `(x2=ctx, x3..x7=g0..g4) -> w2`.
#[cfg(target_arch = "aarch64")]
pub(crate) fn compile_tier1_scratch_opt(
    scratch: &mut Tier1Scratch,
    opt: &OptBlock,
    need_trap_sites: bool,
    pinned_abi: PinnedGprAbi,
    ras_hints: &gndli_core::FastMap<u64, crate::tier2_ras::RasSiteHint>,
    huge_shift: u8,
) -> Result<Tier1CompiledMeta, JitError> {
    if !opt.has_compilable_prefix {
        return Err(JitError::UnsupportedBlock {
            pc: opt.entry_pc,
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
    // `invoke_jit_entry`'s `CallConv::Tail` bridge exists only on Unix aarch64 hosts; Windows
    // aarch64 keeps the legacy AAPCS64 `(x0 = ctx) -> w0` Tier-1 entry (with pinning disabled).
    let entry_abi = if cfg!(unix) {
        A64EntryAbi::Tail(pinned_abi)
    } else {
        A64EntryAbi::Aapcs64
    };
    let hook_site = compile_tier1_a64_into(
        opt,
        &mut sc,
        entry_abi,
        ras_hints,
        huge_shift,
        false,
        need_trap_sites,
    )?;
    let min_regs_bytes = if entry_abi.pinned_abi().is_active() {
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

pub(crate) struct ColdDirectExit {
    pub(crate) label: Label,
    pub(crate) target_pc: u64,
    pub(crate) ctx_w0: u32,
    pub(crate) retired: u32,
    pub(crate) ras_call: Option<(u64, u32)>,
}

pub(crate) struct ColdBailoutExit {
    pub(crate) label: Label,
    pub(crate) inst_pc: u64,
    pub(crate) ctx_w0: u32,
    pub(crate) retired: u32,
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
    entry_abi: A64EntryAbi,
    pin: A64PinCtx,
    ras_hints: &'a gndli_core::FastMap<u64, crate::tier2_ras::RasSiteHint>,
    huge_shift: u8,
    saved_pairs_bytes: i32,
    frame_bytes: i32,
    epilogue_lbl: Label,
    epilogue_no_flush_lbl: Label,
    smc_exit_lbl: Label,
}

/// Compiles a pre-optimized [`OptBlock`] to AArch64 Tier-1 baseline machine code (legacy AAPCS64
/// `(x0) -> w0` with entry bounds checks enabled for standalone callers).
pub fn compile_tier1_a64(opt: OptBlock) -> Result<Tier1Artifact, JitError> {
    let empty_ras = gndli_core::new_fast_map();
    compile_tier1_a64_with_abi(opt, A64EntryAbi::Aapcs64, &empty_ras, 0, true)
}

/// Compiles a pre-optimized [`OptBlock`] to AArch64 Tier-1 `CallConv::Tail` machine code
/// (`(x2=ctx, x3..x7=g0..g4) -> w2`), callable on all non-Wasm hosts for cross-host emulation tests.
// PUBLIC-SDK: Cross-host `CallConv::Tail` Tier-1 AArch64 entrypoint for emulation tests.
pub fn compile_tier1_a64_tail(
    opt: OptBlock,
    pinned_abi: PinnedGprAbi,
    huge_shift: u8,
) -> Result<Tier1Artifact, JitError> {
    let empty_ras = gndli_core::new_fast_map();
    compile_tier1_a64_with_abi(
        opt,
        A64EntryAbi::Tail(pinned_abi),
        &empty_ras,
        huge_shift,
        false,
    )
}

fn compile_tier1_a64_with_abi(
    opt: OptBlock,
    entry_abi: A64EntryAbi,
    ras_hints: &gndli_core::FastMap<u64, crate::tier2_ras::RasSiteHint>,
    huge_shift: u8,
    check_bounds: bool,
) -> Result<Tier1Artifact, JitError> {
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
    let hook_site = compile_tier1_a64_into(
        &opt,
        &mut sc,
        entry_abi,
        ras_hints,
        huge_shift,
        check_bounds,
        true,
    )?;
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
    entry_abi: A64EntryAbi,
    ras_hints: &gndli_core::FastMap<u64, crate::tier2_ras::RasSiteHint>,
    huge_shift: u8,
    check_bounds: bool,
    need_trap_sites: bool,
) -> Result<PatchableHookSite, JitError> {
    let pinned_abi = entry_abi.pinned_abi();
    let pinned_active = pinned_abi.is_active();
    let pin = if pinned_active {
        A64PinCtx {
            abi: pinned_abi,
            extra_reg: select_a64_extra_pin_reg(opt, pinned_abi),
        }
    } else {
        A64PinCtx::NONE
    };
    let saved_pairs_bytes = if pinned_active {
        SAVED_PAIRS_BYTES_TAIL
    } else {
        SAVED_PAIRS_BYTES_BASE
    };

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
    let frame_bytes = saved_pairs_bytes + undo_aligned;

    sc.asm.reset();
    sc.cold_direct.clear();
    sc.cold_bailouts.clear();
    sc.pending_exits.clear();
    sc.trap_sites.clear();
    let asm = &mut *sc.asm;

    let budget_exit_lbl = asm.new_label();
    let bounds_bail_lbl = check_bounds.then(|| asm.new_label());
    let epilogue_lbl = asm.new_label();
    let epilogue_no_flush_lbl = asm.new_label();
    let smc_exit_lbl = asm.new_label();
    let ret_reg = entry_abi.ret_reg();

    // --- Prologue ---
    asm.stp_pre(Reg64::X29, Reg64::X30, Reg64::Sp, -frame_bytes);
    asm.mov(Reg64::X29, Reg64::Sp);
    asm.stp(REG_CTX, REG_REGS, Reg64::Sp, PAIR_OFF_X19_X20);
    asm.stp(REG_UNIQUE, REG_SMC, Reg64::Sp, PAIR_OFF_X21_X22);
    if pinned_active {
        asm.stp(
            A64_PIN_REGS[0],
            A64_PIN_REGS[1],
            Reg64::Sp,
            PAIR_OFF_X23_X24,
        );
        asm.stp(
            A64_PIN_REGS[2],
            A64_PIN_REGS[3],
            Reg64::Sp,
            PAIR_OFF_X25_X26,
        );
        asm.stp(
            A64_PIN_REGS[4],
            A64_EXTRA_PIN_REG,
            Reg64::Sp,
            PAIR_OFF_X27_X28,
        );
    }
    asm.mov(REG_CTX, entry_abi.ctx_arg_reg());
    if pinned_active {
        let arg_regs = [Reg64::X3, Reg64::X4, Reg64::X5, Reg64::X6, Reg64::X7];
        for (i, &src) in arg_regs.iter().enumerate() {
            asm.mov(A64_PIN_REGS[i], src);
        }
    }
    asm.ldr_u(REG_REGS, REG_CTX, ctx_off::REGS_PTR as u32, MemWidth::B8);
    if opt.min_unique_bytes > 0 {
        asm.ldr_u(
            REG_UNIQUE,
            REG_CTX,
            ctx_off::UNIQUE_PTR as u32,
            MemWidth::B8,
        );
    }
    if let Some((extra_off, extra_w)) = pin.extra_reg {
        let w = if extra_w == 4 {
            MemWidth::B4
        } else {
            MemWidth::B8
        };
        emit_load_off(asm, A64_EXTRA_PIN_REG, REG_REGS, extra_off, w);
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
    asm.ldr_u(ret_reg, REG_CTX, ctx_off::EXIT_REASON as u32, MemWidth::B4);
    asm.cbz_w(ret_reg.as_w(), hook_ok);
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
        entry_abi,
        pin,
        ras_hints,
        huge_shift: if check_bounds { 0 } else { huge_shift },
        saved_pairs_bytes,
        frame_bytes,
        epilogue_lbl,
        epilogue_no_flush_lbl,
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
            ras_call: None,
        });
    }

    emit_cold_exits(
        asm,
        ColdExitsA64Args {
            opt,
            cold_direct: sc.cold_direct,
            cold_bailouts: sc.cold_bailouts,
            pending_exits: sc.pending_exits,
            entry_abi,
            pin,
            block_has_store,
            frame_bytes,
            budget_exit_lbl,
            bounds_bail_lbl,
            smc_exit_lbl,
            epilogue_lbl,
            epilogue_no_flush_lbl,
        },
    );

    let _code = asm
        .finish_in_place()
        .map_err(|reason| JitError::CompileFailed {
            tier: "tier1",
            pc: opt.entry_pc,
            detail: reason.to_string(),
        })?;

    Ok(hook_site)
}

pub(crate) fn emit_restore_frame(asm: &mut A64Asm, frame_bytes: i32, save_pin_pairs: bool) {
    if save_pin_pairs {
        asm.ldp(
            A64_PIN_REGS[4],
            A64_EXTRA_PIN_REG,
            Reg64::Sp,
            PAIR_OFF_X27_X28,
        );
        asm.ldp(
            A64_PIN_REGS[2],
            A64_PIN_REGS[3],
            Reg64::Sp,
            PAIR_OFF_X25_X26,
        );
        asm.ldp(
            A64_PIN_REGS[0],
            A64_PIN_REGS[1],
            Reg64::Sp,
            PAIR_OFF_X23_X24,
        );
    }
    asm.ldp(REG_UNIQUE, REG_SMC, Reg64::Sp, PAIR_OFF_X21_X22);
    asm.ldp(REG_CTX, REG_REGS, Reg64::Sp, PAIR_OFF_X19_X20);
    asm.ldp_post(Reg64::X29, Reg64::X30, Reg64::Sp, frame_bytes);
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
        load_operand(
            asm,
            SCR_A,
            OptOperand::Reg {
                offset: slot.reg_offset,
                size: slot.size,
            },
            state.pin,
            inst.pc,
        )?;
        let stack_off = (state.saved_pairs_bytes as u32) + (u_idx as u32) * UNDO_SLOT_BYTES;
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
                emit_alu(asm, opcode, dst.size(), lhs, rhs, state.pin, inst.pc)?;
                store_dest(asm, dst, SCR_A, state.pin, inst.pc)?;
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
                    load_operand(asm, SCR_A, src, state.pin, inst.pc)?;
                    if shift > 0 {
                        asm.lsr_imm(SCR_A, SCR_A, shift as u8);
                    }
                    asm.zext(SCR_A, SCR_A, dst_w);
                }
                store_dest(asm, dst, SCR_A, state.pin, inst.pc)?;
            }
            OptOp::UMulHi { dst, lhs, rhs } => {
                let dst_w = require_width(dst.size(), inst.pc)?;
                load_operand(asm, SCR_A, lhs, state.pin, inst.pc)?;
                load_operand(asm, SCR_B, rhs, state.pin, inst.pc)?;
                asm.umulh(SCR_A, SCR_A, SCR_B);
                asm.zext(SCR_A, SCR_A, dst_w);
                store_dest(asm, dst, SCR_A, state.pin, inst.pc)?;
            }
            OptOp::BailIfNonZero { cond } => {
                used_bail_rollback = true;
                load_operand(asm, SCR_A, cond, state.pin, inst.pc)?;
                asm.cbnz(SCR_A, bail_rollback_lbl);
            }
            OptOp::LoadRam { dst, addr } => {
                used_fault_rollback = true;
                let mctx = MemEmitCtx {
                    pin: state.pin,
                    huge_shift: state.huge_shift,
                    fault_lbl: fault_rollback_lbl,
                    pc: inst.pc,
                };
                emit_load_ram(asm, dst, addr, mctx)?;
            }
            OptOp::StoreRam { addr, val } => {
                used_fault_rollback = true;
                let mctx = MemEmitCtx {
                    pin: state.pin,
                    huge_shift: state.huge_shift,
                    fault_lbl: fault_rollback_lbl,
                    pc: inst.pc,
                };
                emit_store_ram(asm, addr, val, mctx)?;
            }
            OptOp::LoadRamPair {
                addr,
                dst_lo,
                dst_hi,
            } => {
                used_fault_rollback = true;
                let mctx = MemEmitCtx {
                    pin: state.pin,
                    huge_shift: state.huge_shift,
                    fault_lbl: fault_rollback_lbl,
                    pc: inst.pc,
                };
                emit_load_ram_pair(asm, (dst_lo, dst_hi), addr, mctx)?;
            }
            OptOp::StoreRamPair { addr, lo, hi } => {
                used_fault_rollback = true;
                let mctx = MemEmitCtx {
                    pin: state.pin,
                    huge_shift: state.huge_shift,
                    fault_lbl: fault_rollback_lbl,
                    pc: inst.pc,
                };
                emit_store_ram_pair(asm, addr, (lo, hi), mctx)?;
            }
            OptOp::StoreRamQuad { addr, words } => {
                used_fault_rollback = true;
                let mctx = MemEmitCtx {
                    pin: state.pin,
                    huge_shift: state.huge_shift,
                    fault_lbl: fault_rollback_lbl,
                    pc: inst.pc,
                };
                emit_store_ram_quad(asm, addr, words, mctx)?;
            }
            OptOp::StoreRamSpan {
                addr,
                src_unique,
                byte_len,
            } => {
                used_fault_rollback = true;
                let mctx = MemEmitCtx {
                    pin: state.pin,
                    huge_shift: state.huge_shift,
                    fault_lbl: fault_rollback_lbl,
                    pc: inst.pc,
                };
                emit_store_ram_span(asm, addr, src_unique, byte_len, mctx)?;
            }
            OptOp::ZeroCacheLine { addr } => {
                used_fault_rollback = true;
                let mctx = MemEmitCtx {
                    pin: state.pin,
                    huge_shift: state.huge_shift,
                    fault_lbl: fault_rollback_lbl,
                    pc: inst.pc,
                };
                emit_zero_cache_line(asm, addr, mctx)?;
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
                    state.pin,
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
                    state.pin,
                    fault_rollback_lbl,
                    inst.pc,
                )?;
            }
            OptOp::LoadSpace { dst, space, addr } => {
                used_fault_rollback = true;
                let dst_w = require_width(dst.size(), inst.pc)?;
                load_operand(asm, Reg64::X2, addr, state.pin, inst.pc)?;
                asm.mov(Reg64::X0, REG_CTX);
                asm.mov_imm32(Reg64::X1.as_w(), u32::from(space.0));
                asm.mov_imm32(Reg64::X3.as_w(), u32::from(dst.size()));
                emit_store_ctx_pc(asm, inst.pc);
                emit_call_helper(asm, helper_off::SPACE_LOAD as u32);
                asm.ldr_u(SCR_B, REG_CTX, ctx_off::EXIT_REASON as u32, MemWidth::B4);
                asm.cbnz_w(SCR_B.as_w(), fault_rollback_lbl);
                asm.zext(SCR_A, Reg64::X0, dst_w);
                store_dest(asm, dst, SCR_A, state.pin, inst.pc)?;
            }
            OptOp::StoreSpace { space, addr, val } => {
                used_fault_rollback = true;
                load_operand(asm, Reg64::X2, addr, state.pin, inst.pc)?;
                load_operand(asm, Reg64::X3, val, state.pin, inst.pc)?;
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
                emit_div_rem(
                    asm,
                    DivRemA64Args {
                        op: opcode,
                        dst,
                        lhs,
                        rhs,
                        pin: state.pin,
                        bail_lbl: bail_rollback_lbl,
                        pc: inst.pc,
                    },
                )?;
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
                    let ras_call = match state.ras_hints.get(&inst.pc).copied() {
                        Some(crate::tier2_ras::RasSiteHint::Call {
                            fallthrough_pc,
                            site_id,
                        }) => Some((fallthrough_pc, site_id)),
                        _ => None,
                    };
                    state.cold_direct.push(ColdDirectExit {
                        label: lbl,
                        target_pc: pc,
                        ctx_w0: inst.next_ctx_w0,
                        retired: retired_after,
                        ras_call,
                    });
                }
            },
            OptOp::CBranch { target, cond } => {
                load_operand(asm, SCR_A, cond, state.pin, inst.pc)?;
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
                            ras_call: None,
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
                        entry_ctx_w0: opt.entry_ctx.words[0],
                        next_ctx_w0: inst.next_ctx_w0,
                        retired_after,
                        frame_bytes: state.frame_bytes,
                        smc_exit_lbl: state.smc_exit_lbl,
                        epilogue_lbl: state.epilogue_lbl,
                        check_smc: *has_store,
                        entry_abi: state.entry_abi,
                        pin: state.pin,
                        ras_hint: state.ras_hints.get(&inst.pc).copied(),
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
                        entry_ctx_w0: opt.entry_ctx.words[0],
                        next_ctx_w0: inst.next_ctx_w0,
                        retired_after,
                        frame_bytes: state.frame_bytes,
                        smc_exit_lbl: state.smc_exit_lbl,
                        epilogue_lbl: state.epilogue_lbl,
                        check_smc: *has_store,
                        entry_abi: state.entry_abi,
                        pin: state.pin,
                        ras_hint: state.ras_hints.get(&inst.pc).copied(),
                    },
                    inst.pc,
                )?;
            }
            OptOp::Float { .. }
            | OptOp::FloatExt { .. }
            | OptOp::VecFloat { .. }
            | OptOp::RvvOp { .. }
            | OptOp::AvxGather { .. }
            | OptOp::VecInt { .. }
            | OptOp::VecMem { .. } => {
                used_bail_rollback = true;
                asm.b(bail_rollback_lbl);
            }
            OptOp::CallOtherInline {
                inst_pc,
                fallthrough_pc,
                next_ctx_w0,
            } => {
                emit_callother_inline(
                    asm,
                    CallOtherA64Args {
                        inst_pc,
                        fallthrough_pc,
                        next_ctx_w0,
                        retired_before,
                        pin: state.pin,
                        ret_reg: state.entry_abi.ret_reg(),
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
                emit_fast_sysreg(
                    asm,
                    FastSysregEmitArgs {
                        kind,
                        cap_mask,
                        dst,
                        val,
                        retired_before,
                        pin: state.pin,
                        bail_lbl: bail_rollback_lbl,
                        inst_pc: inst.pc,
                    },
                )?;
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
                    CsrEmitArgs {
                        space,
                        byte_offset,
                        dst,
                        val,
                        size,
                        pin: state.pin,
                        fault_lbl: fault_rollback_lbl,
                        inst_pc: inst.pc,
                    },
                )?;
            }
        }
    }

    if has_intra_branch {
        asm.bind(state.op_labels[ops.len()]);
    }

    let pinned_active = state.pin.abi.is_active();
    if *has_store {
        let no_smc = asm.new_label();
        asm.cbz_w(REG_SMC.as_w(), no_smc);
        emit_commit_counts(asm, retired_after, pinned_active);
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
            emit_restore_undo(asm, undo_slots, state.saved_pairs_bytes, state.pin, inst.pc)?;
            emit_commit_counts(asm, retired_before, pinned_active);
            asm.mov_imm64(SCR_A, inst.pc);
            asm.str_u(SCR_A, REG_CTX, ctx_off::NEXT_PC as u32, MemWidth::B8);
            emit_store_ctx_u32(asm, ctx_off::NEXT_CTX_W0 as u32, opt.entry_ctx.words[0]);
            let ret_reg = state.entry_abi.ret_reg();
            asm.ldr_u(ret_reg, REG_CTX, ctx_off::EXIT_REASON as u32, MemWidth::B4);
            asm.b(state.epilogue_lbl);
        }
        if used_bail_rollback {
            asm.bind(bail_rollback_lbl);
            emit_restore_undo(asm, undo_slots, state.saved_pairs_bytes, state.pin, inst.pc)?;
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
