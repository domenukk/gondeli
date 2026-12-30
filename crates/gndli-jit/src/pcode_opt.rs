//! Shared pre-JIT P-Code eligibility check, `unique` temporary normalization, constant folding,
//! and byte-level dead-store elimination.
//!
//! Operates purely on [`BasicBlock`] and [`IsaInfo`] (no `unsafe`, compiles identically on native
//! and `wasm32`).

use std::borrow::Cow;

use gndli_core::new_fast_set;

use crate::direct_ram::wide16::{
    Wide16Ctx, collect_arch_scratch_bytes, collect_zero_regs, expand_wide16_and_bitscan,
    is_exclusive_load_mnemonic, overlaps_any, try_lower_wide16_op,
};
pub(crate) use crate::pcode_passes::UniqueComponent;
pub use crate::pcode_passes::eval_const_alu;
use crate::pcode_passes::{
    InstLowerCtx, apply_x86_shift_of_fixup, collect_undo_slots, eliminate_dead_stores,
    fold_unique_constants, is_guarded_trap_pair, lower_guarded_trap_cond, lower_one_op, map_unique,
    pack_unique_offsets_into, reads_undef_pc, single_leading_skip_branch_idx,
};
use crate::tier2_float::float_may_bail_for;

use gndli_core::{ArchId, Endianness, Varnode};
use gndli_lift::BasicBlock;
use gndli_sleigh::{ContextState, DecodedInst, IsaInfo, PcodeInst, PcodeOp};

/// Maximum number of architectural register undo entries saved per guest instruction for
/// instruction-atomic fault/bailout rollback.
///
/// Instructions requiring more undo slots than this emit a clean `BailoutToInterp` so the Tier-0
/// oracle handles their rollback without risking host-stack overflow.
pub const MAX_UNDO_SLOTS: usize = 16;

/// One architectural register slice saved prior to a potentially faulting operation so a cold
/// fault/bailout stub can restore pre-instruction register state in reverse order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UndoSlot {
    /// Byte offset inside the guest `Register` address space.
    pub reg_offset: u32,
    /// Width in bytes (`1`, `2`, `4`, or `8`).
    pub size: u8,
}

pub use crate::pcode_types::*;

/// Pre-optimized, backend-neutral basic block ready for Tier-1, Tier-2, or Wasm compilation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptBlock {
    /// Entry guest PC.
    pub entry_pc: u64,
    /// Fall-through guest PC immediately after the final instruction.
    pub fallthrough_pc: u64,
    /// Entry decoder context state.
    pub entry_ctx: ContextState,
    /// Low 32-bit word of the final instruction's `next_context`.
    pub fallthrough_ctx_w0: u32,
    /// Total byte span covered by the block (`[entry_pc, end_pc)`).
    pub byte_len: u64,
    /// Minimum byte length required in `JitContext::regs_ptr`.
    pub min_regs_bytes: usize,
    /// Minimum byte length required in `JitContext::unique_ptr`.
    pub min_unique_bytes: usize,
    /// Guest address width mask (`u64::MAX` for 64-bit, `0xFFFF_FFFF` for 32-bit).
    pub addr_mask: u64,
    /// Total original P-Code op count before optimization.
    pub raw_op_count: usize,
    /// Total optimized P-Code op count after optimization.
    pub opt_op_count: usize,
    /// Ordered guest instructions (`1..=u16::MAX`).
    pub insts: Vec<OptInst>,
    /// Distinct external direct-branch target PCs reachable from this block.
    pub direct_targets: Vec<u64>,
    /// `true` when at least one instruction is lowered (not a pure leading bailout).
    pub has_compilable_prefix: bool,
}

/// Options steering the pre-JIT optimizer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptOptions {
    /// Whether `IntDiv`/`IntSDiv`/`IntRem`/`IntSRem` should be lowered inline (guarded) or bailed out.
    pub allow_div_rem: bool,
    /// Whether cross-instruction intra-block dead-store elimination is enabled.
    pub enable_dse: bool,
    /// Whether trivial constant folding on `unique` temporaries is enabled.
    pub enable_const_fold: bool,
    /// Whether dead writes to known non-persistent SLEIGH scratch registers may be dropped at
    /// block exit (default `false` so raw `CpuState::arch_digest()` matches Tier-0 byte-for-byte).
    pub drop_scratch_at_exit: bool,
}

impl Default for OptOptions {
    fn default() -> Self {
        Self {
            allow_div_rem: true,
            enable_dse: true,
            enable_const_fold: true,
            drop_scratch_at_exit: false,
        }
    }
}

/// Returns the bitmask for a `size`-byte scalar integer (`1`, `2`, `4`, or `8`).
#[inline]
#[must_use]
pub const fn width_mask(size: u8) -> u64 {
    match size {
        1 => 0xFF,
        2 => 0xFFFF,
        4 => 0xFFFF_FFFF,
        8 => u64::MAX,
        _ => 0,
    }
}

/// Sign-extends `val` from `size` bytes (`1`, `2`, `4`, or `8`) into `i64`.
#[inline]
#[must_use]
pub const fn sext_to_i64(val: u64, size: u8) -> i64 {
    match size {
        1 => (val as i8) as i64,
        2 => (val as i16) as i64,
        4 => (val as i32) as i64,
        _ => val as i64,
    }
}

/// Returns `true` if `size` is a natively supported power-of-two scalar byte width (`1, 2, 4, 8`).
#[inline]
#[must_use]
pub const fn is_scalar_size(size: u32) -> bool {
    matches!(size, 1 | 2 | 4 | 8)
}

/// Internal lowering policy enabling frame-backed wide stores and safe `CALLOTHER` fast paths.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LowerPolicy {
    pub(crate) inline_safe_callothers: bool,
    pub(crate) single_vcpu: bool,
    pub(crate) allow_wide_store: bool,
    pub(crate) allow_tier2_ext: bool,
    pub(crate) allow_float: bool,
    pub(crate) strict_fp: bool,
}

/// Optimizes and normalizes `block` against `isa` using `opts`.
///
/// Never fails on unsupported P-Code opcodes — instead marks the offending instruction as
/// [`OptInstKind::Bailout`] (and stops lowering instructions after a bailout, since execution will
/// leave the compiled block there). Returns `None` if `block` is empty, exceeds `u16::MAX`
/// instructions, or targets an unsupported big-endian ISA.
#[must_use]
pub fn optimize_block(block: &BasicBlock, isa: &IsaInfo, opts: OptOptions) -> Option<OptBlock> {
    optimize_block_with_policy(block, isa, opts, LowerPolicy::default())
}

struct RefDecoded<'a>(&'a DecodedInst);
impl AsRef<DecodedInst> for RefDecoded<'_> {
    #[inline]
    fn as_ref(&self) -> &DecodedInst {
        self.0
    }
}

#[must_use]
pub(crate) fn optimize_block_with_policy(
    block: &BasicBlock,
    isa: &IsaInfo,
    opts: OptOptions,
    policy: LowerPolicy,
) -> Option<OptBlock> {
    let first = block.insts.first()?;
    let refs: Vec<RefDecoded<'_>> = block.insts.iter().map(|i| RefDecoded(&i.decoded)).collect();
    let byte_len = block.range.end.saturating_sub(block.range.start);
    optimize_decoded_with_policy(&refs, first.key.context, byte_len, isa, opts, policy)
}

/// Optimizes a contiguous straight-line slice of already-decoded instructions (e.g.
/// `&[Arc<DecodedInst>]` from `Emulator::decode_at_shared`) without cloning or constructing
/// `LiftedInst` / `BasicBlock`.
#[must_use]
pub(crate) fn optimize_decoded_with_policy<T: AsRef<DecodedInst>>(
    insts: &[T],
    entry_ctx: ContextState,
    byte_len: u64,
    isa: &IsaInfo,
    opts: OptOptions,
    policy: LowerPolicy,
) -> Option<OptBlock> {
    if insts.is_empty() || insts.len() > usize::from(u16::MAX) {
        return None;
    }
    if isa.endian != Endianness::Little {
        return None;
    }
    let addr_mask = if isa.addr_bits >= 64 {
        u64::MAX
    } else if isa.addr_bits == 0 {
        return None;
    } else {
        (1u64 << isa.addr_bits) - 1
    };

    let scratch_reg_bytes = if opts.drop_scratch_at_exit {
        collect_arch_scratch_bytes(isa)
    } else {
        new_fast_set()
    };
    let zero_buf = collect_zero_regs(isa);
    let zero_regs = zero_buf.as_slice();
    let pc_vn = isa.pc_varnode();
    let first = insts[0].as_ref();
    let last = insts[insts.len() - 1].as_ref();
    let entry_pc = first.addr.offset & addr_mask;
    let fallthrough_pc = last.fallthrough_addr().offset & addr_mask;
    let fallthrough_ctx_w0 = last.next_context.words[0];

    let excl_masks = if policy.inline_safe_callothers && policy.single_vcpu && addr_mask == u64::MAX
    {
        crate::direct_ram::find_paired_a64_exclusives_decoded(insts, isa)
    } else {
        None
    };
    let mut min_regs_bytes: usize = 0;
    let mut min_unique_bytes: usize = 0;
    let mut raw_op_count: usize = 0;
    let mut opt_insts = Vec::with_capacity(insts.len());
    let mut scratch_ranges: Vec<(u64, u64)> = Vec::new();
    let mut scratch_comps: Vec<UniqueComponent> = Vec::new();

    for (idx, item) in insts.iter().enumerate() {
        let dec = item.as_ref();
        raw_op_count = raw_op_count.saturating_add(dec.ops.len());
        let pc = dec.addr.offset & addr_mask;
        let ft = dec.fallthrough_addr().offset & addr_mask;
        let is_last = idx + 1 == insts.len();
        let (is_excl_ld, is_excl_st) = match &excl_masks {
            Some((ls, ss)) => (ls[idx], ss[idx]),
            None => (false, false),
        };

        let mut next_ctx_w0 = dec.next_context.words[0];
        let (kind, reg_end, uniq_end) = lower_inst(
            dec,
            isa,
            entry_ctx,
            addr_mask,
            is_last,
            (opts, policy, is_excl_ld, is_excl_st),
            &mut next_ctx_w0,
            &mut LowerScratch {
                zero_regs,
                pc_vn,
                ranges: &mut scratch_ranges,
                comps: &mut scratch_comps,
            },
        );
        min_regs_bytes = min_regs_bytes.max(reg_end);
        min_unique_bytes = min_unique_bytes.max(uniq_end);

        let is_bailout = matches!(kind, OptInstKind::Bailout { .. });
        opt_insts.push(OptInst {
            pc,
            fallthrough_pc: ft,
            insn_index: idx as u16,
            next_ctx_w0,
            kind,
        });
        if is_bailout {
            // Instructions after a bailout are unreachable within this compiled block.
            break;
        }
    }

    // Safety invariant: never leave a lowered paired exclusive load without its matching lowered
    // exclusive store (e.g. if an intervening instruction or the store itself bailed out).
    if let Some((excl_loads, excl_stores)) = &excl_masks {
        let mut open_load: Option<usize> = None;
        for (idx, inst) in opt_insts.iter().enumerate() {
            let is_ok = matches!(inst.kind, OptInstKind::Ops { .. });
            if excl_loads[idx] && is_ok {
                open_load = Some(idx);
            } else if excl_stores[idx] && is_ok {
                open_load = None;
            }
        }
        if let Some(cut) = open_load {
            opt_insts[cut].kind = OptInstKind::Bailout {
                reason: "unclosed paired exclusive load",
            };
            opt_insts.truncate(cut + 1);
        }
    }

    if opts.enable_dse {
        eliminate_dead_stores(&mut opt_insts, &scratch_reg_bytes, &mut min_regs_bytes);
    }

    let mut opt_op_count = 0usize;
    let mut direct_targets = Vec::new();
    for inst in &opt_insts {
        if let OptInstKind::Ops { ops, .. } = &inst.kind {
            opt_op_count = opt_op_count.saturating_add(ops.len());
            for op in ops {
                match *op {
                    OptOp::Branch {
                        target: BranchTarget::ExternalPc(pc),
                    }
                    | OptOp::CBranch {
                        target: BranchTarget::ExternalPc(pc),
                        ..
                    } => {
                        direct_targets.push(pc);
                    }
                    _ => {}
                }
            }
        }
    }
    let has_compilable_prefix = opt_insts
        .first()
        .is_some_and(|inst| matches!(inst.kind, OptInstKind::Ops { .. }));

    // Include fallthrough as a direct chainable target if the last instruction does not bail out
    // and can fall through.
    if let Some(tail) = opt_insts.last()
        && let OptInstKind::Ops { ops, .. } = &tail.kind
        && can_fallthrough_inst(ops)
    {
        direct_targets.push(tail.fallthrough_pc);
    }
    if direct_targets.len() > 1 {
        direct_targets.sort_unstable();
        direct_targets.dedup();
    }

    Some(OptBlock {
        entry_pc,
        fallthrough_pc: opt_insts
            .last()
            .map_or(fallthrough_pc, |inst| inst.fallthrough_pc),
        entry_ctx,
        fallthrough_ctx_w0: opt_insts
            .last()
            .map_or(fallthrough_ctx_w0, |inst| inst.next_ctx_w0),
        byte_len,
        min_regs_bytes,
        min_unique_bytes,
        addr_mask,
        raw_op_count,
        opt_op_count,
        insts: opt_insts,
        direct_targets,
        has_compilable_prefix,
    })
}

pub(crate) fn can_fallthrough_inst(ops: &[OptOp]) -> bool {
    if ops.iter().any(|op| {
        matches!(
            *op,
            OptOp::Branch {
                target: BranchTarget::IntraOp(t),
            } | OptOp::CBranch {
                target: BranchTarget::IntraOp(t),
                ..
            } if t == ops.len()
        )
    }) {
        return true;
    }
    match ops.last() {
        Some(OptOp::Branch {
            target: BranchTarget::ExternalPc(_),
        })
        | Some(OptOp::BranchInd { .. })
        | Some(OptOp::ArmBranchInd { .. }) => false,
        Some(OptOp::Branch {
            target: BranchTarget::IntraOp(t),
        }) => *t == ops.len(),
        _ => true,
    }
}

pub(crate) fn map_operand(
    vn: Varnode,
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    min_regs: &mut usize,
) -> Result<OptOperand, &'static str> {
    if !is_scalar_size(vn.size) {
        return Err("non-scalar varnode width");
    }
    let size = vn.size as u8;
    if vn.space == isa.const_space {
        return Ok(OptOperand::Const {
            value: vn.offset & width_mask(size),
            size,
        });
    }
    if vn.space == isa.register_space {
        let offset = match u32::try_from(vn.offset) {
            Ok(v) if v <= (i32::MAX as u32) - 8 => v,
            Ok(_over) => return Err("register offset exceeds i32"),
            Err(_err) => return Err("register offset exceeds i32"),
        };
        let end = (offset as usize).saturating_add(usize::from(size));
        *min_regs = (*min_regs).max(end);
        return Ok(OptOperand::Reg { offset, size });
    }
    if vn.space == isa.unique_space {
        let offset = map_unique(comps, vn).ok_or("unique offset packing overflow")?;
        if offset > (i32::MAX as u32) - 8 {
            return Err("unique offset exceeds i32");
        }
        return Ok(OptOperand::Unique { offset, size });
    }
    Err("operand in unsupported address space")
}

pub(crate) fn map_dest(
    vn: Varnode,
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    min_regs: &mut usize,
) -> Result<OptDest, &'static str> {
    if !is_scalar_size(vn.size) {
        return Err("non-scalar dest varnode width");
    }
    let size = vn.size as u8;
    if vn.space == isa.register_space {
        let offset = match u32::try_from(vn.offset) {
            Ok(v) if v <= (i32::MAX as u32) - 8 => v,
            Ok(_over) => return Err("register offset exceeds i32"),
            Err(_err) => return Err("register offset exceeds i32"),
        };
        let end = (offset as usize).saturating_add(usize::from(size));
        *min_regs = (*min_regs).max(end);
        return Ok(OptDest::Reg { offset, size });
    }
    if vn.space == isa.unique_space {
        let offset = map_unique(comps, vn).ok_or("unique dest packing overflow")?;
        if offset > (i32::MAX as u32) - 8 {
            return Err("unique dest offset exceeds i32");
        }
        return Ok(OptDest::Unique { offset, size });
    }
    Err("dest in unsupported address space")
}

fn bail(reason: &'static str) -> (OptInstKind, usize, usize) {
    (OptInstKind::Bailout { reason }, 0, 0)
}

struct LowerScratch<'a> {
    zero_regs: &'a [Varnode],
    pc_vn: Option<Varnode>,
    ranges: &'a mut Vec<(u64, u64)>,
    comps: &'a mut Vec<UniqueComponent>,
}

// HYGIENE: internal lowering entry carries borrowed ISA/scratch context without boxing
#[expect(clippy::too_many_arguments)]
fn lower_inst(
    dec: &DecodedInst,
    isa: &IsaInfo,
    entry_ctx: ContextState,
    addr_mask: u64,
    is_last: bool,
    (opts, policy, paired_excl_load, paired_excl_store): (OptOptions, LowerPolicy, bool, bool),
    out_next_ctx_w0: &mut u32,
    scratch: &mut LowerScratch<'_>,
) -> (OptInstKind, usize, usize) {
    let is_x86 = matches!(isa.arch, ArchId::X86 | ArchId::X86_64);
    if is_x86 && dec.mnemonic.eq_ignore_ascii_case("HLT") {
        return bail("x86 HLT instruction");
    }
    let is_x86_div = is_x86 && dec.mnemonic.eq_ignore_ascii_case("DIV");
    let is_x86_idiv = is_x86 && dec.mnemonic.eq_ignore_ascii_case("IDIV");
    let is_x86_any_div = is_x86_div || is_x86_idiv;
    if is_x86_any_div && (!policy.allow_tier2_ext || !opts.allow_div_rem) {
        return bail("x86 DIV/IDIV overflow check");
    }
    if !paired_excl_load && is_exclusive_load_mnemonic(isa.arch, &dec.mnemonic) {
        return bail("exclusive-load monitor arm");
    }
    if !policy.inline_safe_callothers
        && crate::direct_ram::wide16::is_atomic_insn_mnemonic(isa.arch, &dec.mnemonic)
    {
        return bail("atomic instruction intercept");
    }
    if dec.delay_slot_bytes != 0 {
        return bail("delay-slot instruction");
    }
    if !dec.context_commits.is_empty() {
        return bail("instruction has context_commits");
    }
    if dec.next_context != entry_ctx {
        // Non-trivial mid-block context change (e.g. ARM IT/TMode transition).
        if !is_last || dec.next_context.words[1..] != entry_ctx.words[1..] {
            return bail("decoder context transition");
        }
    }
    let base_ops: Cow<'_, [PcodeInst]> = if paired_excl_store {
        Cow::Owned(crate::direct_ram::rewrite_paired_a64_stxr(&dec.ops, isa))
    } else {
        Cow::Borrowed(&dec.ops)
    };
    let zero_regs = scratch.zero_regs;
    let ram_ops: Cow<'_, [PcodeInst]> =
        match crate::direct_ram::expand_direct_ram_ops(&base_ops, isa, addr_mask, zero_regs) {
            Ok(Some(expanded)) => Cow::Owned(expanded),
            Ok(None) => base_ops,
            Err(reason) => return bail(reason),
        };
    let mut div128_tail: Option<(crate::direct_ram::span_coalesce::X86UDiv128, bool)> = None;
    let mut udiv_uniq_end: Option<usize> = None;
    let mut is_x86_scalar_div = false;
    let raw_ops: Cow<'_, [PcodeInst]> = if is_x86_any_div {
        let has_wide16 = ram_ops.iter().any(|o| {
            o.output.is_some_and(|v| v.size == 16) || o.inputs.iter().any(|v| v.size == 16)
        });
        if has_wide16 {
            let Some(tmp_end) =
                pack_unique_offsets_into(&ram_ops, isa, scratch.ranges, scratch.comps)
            else {
                return bail("unique scratch overflow");
            };
            let mut tmp_min = 0usize;
            let Some(matched) = crate::direct_ram::simd_callother::match_x86_div128(
                &ram_ops,
                isa,
                scratch.comps,
                &mut tmp_min,
                is_x86_idiv,
            ) else {
                return bail("x86 DIV/IDIV overflow check");
            };
            if ram_ops[..matched.prefix_len].iter().any(|o| {
                matches!(
                    o.op,
                    PcodeOp::Branch | PcodeOp::CBranch | PcodeOp::Store | PcodeOp::CallOther
                )
            }) {
                return bail("x86 DIV/IDIV overflow check");
            }
            let prefix_len = matched.prefix_len;
            div128_tail = Some((matched, is_x86_idiv));
            udiv_uniq_end = Some(tmp_end);
            Cow::Owned(ram_ops[..prefix_len].to_vec())
        } else {
            if ram_ops.iter().any(|o| {
                matches!(
                    o.op,
                    PcodeOp::Branch | PcodeOp::CBranch | PcodeOp::Store | PcodeOp::CallOther
                )
            }) {
                return bail("x86 DIV/IDIV overflow check");
            }
            is_x86_scalar_div = true;
            ram_ops
        }
    } else {
        match expand_wide16_and_bitscan(&ram_ops, isa) {
            Some(expanded) => Cow::Owned(expanded),
            None => ram_ops,
        }
    };
    let mut uniq_end = if let Some(ue) = udiv_uniq_end {
        ue
    } else {
        let Some(ue) = pack_unique_offsets_into(&raw_ops, isa, scratch.ranges, scratch.comps)
        else {
            return bail("unique scratch overflow");
        };
        ue
    };
    let comps: &[UniqueComponent] = scratch.comps;
    let mut discard_unique_off: Option<u32> = None;

    let mut min_regs = 0usize;
    if let Some((m, _signed)) = &div128_tail {
        for op in [m.lo, m.hi, m.div] {
            if let OptOperand::Reg { offset, size } = op {
                min_regs = min_regs.max((offset as usize).saturating_add(usize::from(size)));
            }
        }
        for d in [m.dst_q, m.dst_r] {
            if let OptDest::Reg { offset, size } = d {
                min_regs = min_regs.max((offset as usize).saturating_add(usize::from(size)));
            }
        }
    }
    let mut ops = Vec::with_capacity(raw_ops.len());
    let op_count = raw_ops.len();
    let inst_pc = dec.addr.offset & addr_mask;
    let inst_next = dec.fallthrough_addr().offset & addr_mask;
    let mut store_count = 0usize;
    let mut has_mem_after_store = false;
    let mut has_float_any = false;
    let mut has_intra_branch = false;
    let mut may_fault_any = false;
    let is_arm = matches!(isa.arch, ArchId::Arm | ArchId::Thumb);
    let allow_guarded_trap = policy.inline_safe_callothers && policy.allow_tier2_ext;
    let dec_skip = single_leading_skip_branch_idx(
        &dec.ops,
        isa,
        dec.addr.space,
        inst_next,
        addr_mask,
        allow_guarded_trap,
    );
    if reads_undef_pc(&dec.ops, scratch.pc_vn, dec_skip) {
        return bail("direct pc register read");
    }
    let clean_ctx = entry_ctx.apply_noflow_clear(isa.noflow_mask, isa.default_context);
    let tmode_ctx_ok = (dec.next_context == entry_ctx && clean_ctx == entry_ctx)
        || (policy.allow_tier2_ext
            && dec.next_context == clean_ctx
            && clean_ctx.words[1..] == entry_ctx.words[1..]);
    let tmode_bit =
        if is_arm && policy.inline_safe_callothers && policy.allow_wide_store && tmode_ctx_ok {
            crate::direct_ram::simd_callother::arm_tmode_bit(isa)
        } else {
            None
        };
    let mut pending_const_tmode: Option<bool> = None;
    let mut pending_tmode: Option<OptOperand> = None;
    let mut last_const_copy: Option<(Varnode, u64)> = None;

    let lctx = InstLowerCtx {
        op_count,
        inst_pc,
        inst_next,
        code_space: dec.addr.space,
        isa,
        comps,
        addr_mask,
        is_last,
        is_arm,
        allow_div_rem: opts.allow_div_rem,
    };

    let w16_ctx = Wide16Ctx {
        isa,
        comps,
        addr_mask,
        policy,
        zero_regs,
    };
    let has_raw_branch = raw_ops.iter().enumerate().any(|(i, o)| {
        matches!(o.op, PcodeOp::Branch | PcodeOp::CBranch)
            && !(allow_guarded_trap
                && is_guarded_trap_pair(&raw_ops, i, isa, dec.addr.space, inst_next, addr_mask))
    });
    let raw_skip = has_raw_branch
        .then(|| {
            single_leading_skip_branch_idx(
                &raw_ops,
                isa,
                dec.addr.space,
                inst_next,
                addr_mask,
                allow_guarded_trap,
            )
        })
        .flatten();
    let mut skip_next_op = false;
    for (op_idx, pinst) in raw_ops.iter().enumerate() {
        if skip_next_op {
            skip_next_op = false;
            continue;
        }
        let allow_co = !has_raw_branch || raw_skip.is_some_and(|g| op_idx > g);
        if allow_guarded_trap
            && allow_co
            && is_guarded_trap_pair(&raw_ops, op_idx, isa, dec.addr.space, inst_next, addr_mask)
        {
            let cond = match map_operand(pinst.inputs[1], isa, comps, &mut min_regs) {
                Ok(c) => c,
                Err(reason) => return bail(reason),
            };
            let pair = match lower_guarded_trap_cond(cond, &mut uniq_end) {
                Ok(pair) => pair,
                Err(reason) => return bail(reason),
            };
            ops.extend(pair);
            has_mem_after_store |= store_count > 0;
            may_fault_any = true;
            last_const_copy = None;
            skip_next_op = true;
            continue;
        }
        if pinst.op == PcodeOp::CallOther
            && policy.inline_safe_callothers
            && pinst.output.is_none()
            && allow_co
        {
            let uid = pinst.user_op.or_else(|| {
                pinst
                    .inputs
                    .first()
                    .map(|v| gndli_sleigh::UserOpId(v.offset as u32))
            });
            if let Some(name) = uid.and_then(|u| isa.user_op_name(u)) {
                if crate::pcode_passes::is_jit_noop_callother_for_mode(name, policy.single_vcpu) {
                    continue;
                }
                if policy.allow_wide_store
                    && isa.arch == ArchId::Aarch64
                    && addr_mask == u64::MAX
                    && name == "DC_ZVA"
                    && pinst.inputs.len() == 2
                {
                    let addr = match map_operand(pinst.inputs[1], isa, comps, &mut min_regs) {
                        Ok(a) if a.size() == 8 => a,
                        Ok(_) => return bail("DC_ZVA non-64-bit address"),
                        Err(reason) => return bail(reason),
                    };
                    store_count += 1;
                    may_fault_any = true;
                    ops.push(OptOp::ZeroCacheLine { addr });
                    last_const_copy = None;
                    continue;
                }
                if name == "setISAMode" && pinst.inputs.len() == 2 && tmode_bit.is_some() {
                    let arg = pinst.inputs[1];
                    let const_v = if arg.space == isa.const_space {
                        Some(arg.offset)
                    } else if let Some((vn, kv)) = last_const_copy
                        && vn == arg
                    {
                        Some(kv)
                    } else {
                        None
                    };
                    if let Some(kv) = const_v {
                        pending_const_tmode = Some(kv != 0);
                        pending_tmode = None;
                        continue;
                    }
                    if let Ok(m_op) = map_operand(arg, isa, comps, &mut min_regs)
                        && let Ok(saved) = crate::direct_ram::simd_callother::alloc_unique_slot(
                            &mut uniq_end,
                            m_op.size(),
                        )
                    {
                        ops.push(OptOp::Alu {
                            op: PcodeOp::Copy,
                            dst: saved,
                            lhs: m_op,
                            rhs: None,
                        });
                        pending_tmode = Some(saved.as_operand());
                        pending_const_tmode = None;
                        continue;
                    }
                }
            }
        }
        if pinst.op == PcodeOp::CallOther
            && policy.inline_safe_callothers
            && allow_co
            && pinst.output.is_some()
            && let Some(name) = pinst
                .user_op
                .or_else(|| {
                    pinst
                        .inputs
                        .first()
                        .map(|v| gndli_sleigh::UserOpId(v.offset as u32))
                })
                .and_then(|u| isa.user_op_name(u))
            && let Some(res) = crate::direct_ram::simd_callother::try_lower_simd_callother(
                name,
                pinst,
                isa,
                comps,
                &mut min_regs,
                &mut uniq_end,
            )
            .or_else(|| {
                (policy.allow_float && policy.allow_tier2_ext)
                    .then(|| {
                        crate::direct_ram::simd_callother::try_lower_arm_fp_callother(
                            name,
                            pinst,
                            isa,
                            comps,
                            &mut min_regs,
                            &mut uniq_end,
                        )
                    })
                    .flatten()
            })
        {
            match res {
                Ok(emitted) => {
                    for &op in &emitted {
                        if policy.strict_fp {
                            has_float_any |= matches!(op, OptOp::Float { .. });
                        }
                        if matches!(op, OptOp::BailIfNonZero { .. })
                            || matches!(op, OptOp::Float { op: fop, .. } if float_may_bail_for(fop, policy.strict_fp))
                        {
                            has_mem_after_store |= store_count > 0;
                            may_fault_any = true;
                        }
                    }
                    ops.extend(emitted);
                    last_const_copy = None;
                    continue;
                }
                Err(reason) => return bail(reason),
            }
        }
        if !has_raw_branch
            && let Some(res) = try_lower_wide16_op(pinst, &w16_ctx, &mut min_regs, &mut uniq_end)
        {
            match res {
                Ok(emitted) => {
                    if emitted.is_load {
                        if store_count > 0 {
                            has_mem_after_store = true;
                        }
                        if has_float_any {
                            return bail("memory op after float op");
                        }
                        may_fault_any = true;
                    }
                    if emitted.is_store {
                        if has_float_any {
                            return bail("memory op after float op");
                        }
                        store_count += 1;
                        may_fault_any = true;
                    }
                    ops.extend(emitted.ops);
                    last_const_copy = None;
                    continue;
                }
                Err(reason) => return bail(reason),
            }
        }
        let mut lowered = if let Some(res) = crate::tier2_float::try_lower_float_op(
            pinst,
            &dec.mnemonic,
            isa,
            comps,
            policy,
            &mut min_regs,
        ) {
            match res {
                Ok(op) => op,
                Err(reason) => return bail(reason),
            }
        } else if is_arm
            && is_last
            && op_idx + 1 == op_count
            && matches!(
                pinst.op,
                PcodeOp::BranchInd | PcodeOp::CallInd | PcodeOp::Return
            )
            && let Some(tbit) = tmode_bit
            && (pending_tmode.is_some() || pending_const_tmode.is_some())
        {
            let Some(&tvn) = pinst.inputs.first() else {
                return bail("indirect branch missing target");
            };
            let target = match map_operand(tvn, isa, comps, &mut min_regs) {
                Ok(t) => t,
                Err(reason) => return bail(reason),
            };
            let tmode = if let Some(tm) = pending_tmode.take() {
                tm
            } else {
                let want = pending_const_tmode.take().unwrap_or(false);
                OptOperand::Const {
                    value: u64::from(want),
                    size: 1,
                }
            };
            OptOp::ArmBranchInd {
                target,
                tmode,
                tmode_bit: tbit,
            }
        } else if is_arm
            && is_last
            && op_idx + 1 == op_count
            && pinst.op == PcodeOp::BranchInd
            && policy.allow_tier2_ext
            && pending_tmode.is_none()
            && pending_const_tmode.is_none()
            && (dec.mnemonic.eq_ignore_ascii_case("tbb")
                || dec.mnemonic.eq_ignore_ascii_case("tbh"))
        {
            let Some(&tvn) = pinst.inputs.first() else {
                return bail("indirect branch missing target");
            };
            match map_operand(tvn, isa, comps, &mut min_regs) {
                Ok(target) => OptOp::BranchInd { target },
                Err(reason) => return bail(reason),
            }
        } else {
            let mut op = match lower_one_op(&lctx, op_idx, pinst, &mut min_regs) {
                Ok(op) => op,
                Err(reason) => return bail(reason),
            };
            if is_arm
                && is_last
                && pinst.op == PcodeOp::Call
                && let Some(want_thumb) = pending_const_tmode.take()
                && let Some(tbit) = tmode_bit
            {
                *out_next_ctx_w0 = if want_thumb {
                    entry_ctx.words[0] | tbit
                } else {
                    entry_ctx.words[0] & !tbit
                };
                if let OptOp::Branch {
                    target: BranchTarget::ExternalPc(pc),
                } = &mut op
                {
                    *pc &= !1;
                }
            }
            op
        };
        if pinst.op == PcodeOp::Copy
            && pinst.inputs.len() == 1
            && pinst.inputs[0].space == isa.const_space
            && let Some(out_vn) = pinst.output
        {
            last_const_copy = Some((out_vn, pinst.inputs[0].offset));
        } else if pinst.output.is_some() {
            last_const_copy = None;
        }
        // Redirect writes overlapping hardwired zero registers (`zero`/`x0`/`xzr`/`wzr`) into a
        // scratch unique slot so the architectural register stays zero while preserving side
        // effects (and letting DSE delete pure writes).
        if let Some(out_vn) = pinst.output
            && overlaps_any(out_vn, zero_regs)
        {
            let aligned = uniq_end.saturating_add(7) & !7;
            let discard = match discard_unique_off {
                Some(off) => off,
                None => match u32::try_from(aligned) {
                    Ok(off) if off <= (i32::MAX as u32) - 8 => {
                        uniq_end = aligned.saturating_add(8);
                        discard_unique_off = Some(off);
                        off
                    }
                    Ok(_over) => return bail("zero-reg discard slot overflow"),
                    Err(_err) => return bail("zero-reg discard slot overflow"),
                },
            };
            redirect_dest(&mut lowered, discard);
        }
        match lowered {
            OptOp::StoreRam { .. } | OptOp::StoreSpace { .. } => {
                if has_float_any {
                    return bail("memory op after float op");
                }
                store_count += 1;
                may_fault_any = true;
            }
            OptOp::LoadRam { .. } | OptOp::LoadSpace { .. } | OptOp::DivRem { .. } => {
                if store_count > 0 {
                    has_mem_after_store = true;
                }
                if has_float_any {
                    return bail("memory op after float op");
                }
                may_fault_any = true;
            }
            OptOp::Float { op: fop, .. } => {
                if policy.strict_fp && crate::tier2_float::float_touches_flags(fop) {
                    has_float_any = true;
                }
                if float_may_bail_for(fop, policy.strict_fp) {
                    if store_count > 0 {
                        has_mem_after_store = true;
                    }
                    may_fault_any = true;
                }
            }
            OptOp::Branch {
                target: BranchTarget::IntraOp(_),
            }
            | OptOp::CBranch {
                target: BranchTarget::IntraOp(_),
                ..
            } => {
                has_intra_branch = true;
            }
            _ => {}
        }
        ops.push(lowered);
        if is_x86_scalar_div
            && let OptOp::DivRem { op: dop, dst, .. } = lowered
            && ((is_x86_div && dop == PcodeOp::IntDiv) || (is_x86_idiv && dop == PcodeOp::IntSDiv))
            && let Err(reason) = crate::direct_ram::simd_callother::append_x86_div_ovf_guard(
                &mut ops,
                dst,
                is_x86_idiv,
                &mut uniq_end,
            )
        {
            return bail(reason);
        }
    }

    if let Some((m, signed)) = div128_tail {
        if has_float_any || store_count > 0 {
            return bail("x86 DIV/IDIV overflow check");
        }
        may_fault_any = true;
        if signed {
            ops.push(OptOp::SDiv128 {
                dst_q: m.dst_q,
                dst_r: m.dst_r,
                lo: m.lo,
                hi: m.hi,
                div: m.div,
            });
        } else {
            ops.push(OptOp::UDiv128 {
                dst_q: m.dst_q,
                dst_r: m.dst_r,
                lo: m.lo,
                hi: m.hi,
                div: m.div,
            });
        }
    }
    if pending_tmode.is_some() || pending_const_tmode.is_some() {
        return bail("unconsumed ARM setISAMode");
    }

    if opts.enable_const_fold {
        fold_unique_constants(&mut ops, has_intra_branch);
    }

    let swar_changed = policy.allow_wide_store
        && crate::direct_ram::swar_coalesce::coalesce_swar_and_postinc(
            &mut ops,
            addr_mask,
            has_intra_branch,
            policy.allow_tier2_ext,
            &mut uniq_end,
            &mut min_regs,
        );
    let mut pair_changed = swar_changed;
    for _ in 0..3 {
        if crate::direct_ram::coalesce_adjacent_ram_pairs_ext(
            &mut ops,
            addr_mask,
            has_intra_branch,
            policy.allow_wide_store,
            policy.allow_wide_store && policy.allow_tier2_ext,
            &mut uniq_end,
        ) {
            pair_changed = true;
        } else {
            break;
        }
    }
    let allow_span = policy.allow_wide_store;
    let span_changed = crate::direct_ram::simd_callother::coalesce_contiguous_store_spans(
        &mut ops,
        addr_mask,
        has_intra_branch,
        allow_span,
        &mut uniq_end,
    );
    if pair_changed || span_changed {
        store_count = 0;
        has_mem_after_store = false;
        may_fault_any = false;
        for &op in &ops {
            match op {
                OptOp::StoreRam { .. }
                | OptOp::StoreSpace { .. }
                | OptOp::StoreRamPair { .. }
                | OptOp::StoreRamQuad { .. }
                | OptOp::StoreRamSpan { .. }
                | OptOp::ZeroCacheLine { .. } => {
                    store_count += 1;
                    may_fault_any = true;
                }
                OptOp::LoadRam { .. }
                | OptOp::LoadRamPair { .. }
                | OptOp::LoadSpace { .. }
                | OptOp::DivRem { .. }
                | OptOp::UDiv128 { .. }
                | OptOp::SDiv128 { .. }
                | OptOp::BailIfNonZero { .. } => {
                    if store_count > 0 {
                        has_mem_after_store = true;
                    }
                    may_fault_any = true;
                }
                OptOp::Float { op: fop, .. } if float_may_bail_for(fop, policy.strict_fp) => {
                    if store_count > 0 {
                        has_mem_after_store = true;
                    }
                    may_fault_any = true;
                }
                _ => {}
            }
        }
    }

    // Multi-store or store-followed-by-load/div instructions delegate to Tier-0 for exact
    // multi-memory-op fault atomicity.
    if store_count > 1 || has_mem_after_store {
        return bail("multi-memory-op instruction");
    }

    // Compensate for upstream x86 SLEIGH `shrflags`/`shrdflags` `OF` bug (`ia.sinc:2218,2223`)
    // matching `gndli-emu`'s `X86ShiftOfFixup` without bailing out hot immediate `SHR` shifts.
    if matches!(isa.arch, ArchId::X86 | ArchId::X86_64)
        && (dec.mnemonic.eq_ignore_ascii_case("SHR") || dec.mnemonic.eq_ignore_ascii_case("SHRD"))
    {
        let is_shrd = dec.mnemonic.eq_ignore_ascii_case("SHRD");
        if let Err(reason) = apply_x86_shift_of_fixup(
            &mut ops,
            isa,
            is_shrd,
            has_intra_branch,
            &mut uniq_end,
            &mut min_regs,
        ) {
            return bail(reason);
        }
    }

    crate::direct_ram::swar_coalesce::forward_unique_subslices(
        &mut ops,
        has_intra_branch,
        &mut uniq_end,
    );

    // Re-anchor a leading single-guard skip `CBranch` when subsequent `CallOther`s were elided
    // (`setISAMode`, barrier noops) or expanded (`VectorFloatTo*`, `FPMaxNum`/`FPMinNum`).
    let ops_len = ops.len();
    if let Some(skip_idx) = raw_skip
        && let Some(OptOp::CBranch {
            target: BranchTarget::IntraOp(t),
            ..
        }) = ops.get_mut(skip_idx)
    {
        *t = ops_len;
    }

    // Collect architectural register undo slots for writes occurring before the last `may_fault`
    // operation inside this instruction.
    let undo_slots = match collect_undo_slots(&ops, has_intra_branch, &mut min_regs) {
        Ok(slots) => slots,
        Err(reason) => return bail(reason),
    };

    (
        OptInstKind::Ops {
            ops,
            undo_slots,
            has_store: store_count > 0,
            may_fault: may_fault_any,
        },
        min_regs,
        uniq_end,
    )
}

fn redirect_dest(op: &mut OptOp, discard_off: u32) {
    match op {
        OptOp::Alu { dst, .. }
        | OptOp::SubPiece { dst, .. }
        | OptOp::LoadRam { dst, .. }
        | OptOp::LoadSpace { dst, .. }
        | OptOp::DivRem { dst, .. }
        | OptOp::UMulHi { dst, .. }
        | OptOp::Float { dst, .. } => {
            *dst = OptDest::Unique {
                offset: discard_off,
                size: dst.size(),
            };
        }
        _ => {}
    }
}
