//! Bounded multi-block superblock tracing and local liveness metadata for Tier-2 (`J1`/`J2`).
//!
//! Collects up to `max_blocks` / `max_insns` starting at a hot guest block via deterministic BFS
//! over direct `Branch` / `CBranch` / fallthrough edges (stopping at `Call`, `CallInd`, `Return`,
//! `BranchInd`, context changes, breakpoints, unsupported blocks, or decode failures).

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use std::collections::VecDeque;
use std::sync::Arc;

use gndli_core::{Address, FastMap, FastSet, new_fast_map, new_fast_set};
use gndli_emu::Emulator;
use gndli_sleigh::{ContextState, DecodedInst, IsaInfo, PcodeOp};

use crate::error::JitError;
use crate::l1::lift_shared_block;
use crate::pcode_opt::{
    BranchTarget, LowerPolicy, OptBlock, OptInstKind, OptOp, OptOptions, can_fallthrough_inst,
    optimize_decoded_with_policy,
};
use crate::pcode_passes::compute_local_dead_in;

/// Default maximum number of guest basic blocks traced into one Tier-2 superblock.
pub(crate) const DEFAULT_MAX_SUPERBLOCK_BLOCKS: usize = 16;

/// Default maximum total guest instructions traced into one Tier-2 superblock.
pub(crate) const DEFAULT_MAX_SUPERBLOCK_INSNS: usize = 128;

/// Maximum cumulative normalized `OptOp`s added across extra acyclic superblock nodes (node 0 is
/// always retained verbatim so single hot basic blocks are never truncated).
const MAX_SUPERBLOCK_OPT_OPS: usize = 256;

/// Maximum cumulative normalized `OptOp`s allowed when closing an active multi-block loop cycle.
const MAX_LOOP_SUPERBLOCK_OPT_OPS: usize = 384;

/// Maximum cumulative RAM load/store ops added across extra acyclic superblock nodes to prevent
/// Cranelift IR blow-up from giant overlapping `ldp`/`stp` chains.
const MAX_SUPERBLOCK_MEM_OPS: usize = 10;

/// Maximum cumulative RAM load/store ops allowed for cycle-closing loop nodes (e.g. DSP/graphics
/// inner loops with `vldr`/`vstr`/`ldr`/`str` across 2-4 blocks).
const MAX_LOOP_SUPERBLOCK_MEM_OPS: usize = 28;

/// Maximum signed byte distance from entry PC when speculatively tracing a direct branch target.
const MAX_TRACE_DISTANCE: u64 = 1024 * 1024;

/// Maximum byte distance from entry PC when probing an already-compiled Tier-2 block solely to
/// close a loop back to `entry_pc` (preventing hot loops from staying permanently split across
/// separate Tier-2 functions when blocks promote out of order).
const MAX_LOOP_HEAL_DISTANCE: u64 = 512;

/// Maximum number of already-compiled Tier-2 blocks probed during a single loop-healing trace.
const MAX_LOOP_HEAL_BLOCKS: usize = 4;

/// Maximum `OptOp` count kept for a tiny memory-free post-loop leaf exit node (e.g. `ret`).
const MAX_COLD_LEAF_EXIT_OPS: usize = 12;

/// Maximum cumulative `OptOp` count retained across multi-node acyclic superblocks (node 0 is
/// always kept verbatim).
const MAX_ACYCLIC_SUPERBLOCK_OPS: usize = 96;

/// Configuration bounds for [`trace_superblock`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SuperBlockConfig {
    /// Maximum number of basic-block nodes included in the superblock (`>= 1`).
    pub(crate) max_blocks: usize,
    /// Maximum cumulative guest instructions across all nodes (`>= 1`).
    pub(crate) max_insns: usize,
    /// Optional fast-path lowering policy (inline safe `CALLOTHER`s and wide stores).
    pub(crate) policy: LowerPolicy,
}

impl Default for SuperBlockConfig {
    fn default() -> Self {
        Self {
            max_blocks: DEFAULT_MAX_SUPERBLOCK_BLOCKS,
            max_insns: DEFAULT_MAX_SUPERBLOCK_INSNS,
            policy: LowerPolicy::default(),
        }
    }
}

/// One basic-block node inside a [`SuperBlock`].
#[derive(Clone, Debug)]
pub(crate) struct SuperBlockNode {
    /// Optimized single-block P-Code body.
    pub(crate) opt: OptBlock,
    /// Register bytes guaranteed overwritten before read/fault/exit/branch inside this node.
    pub(crate) dead_in_local: FastSet<u32>,
    /// Optional length (`1..=4`) of a leading straight-line pure-load prefix whose skipping
    /// unlocks strictly more dead flag bytes (`dead_after_load_prefix`).
    pub(crate) load_prefix_len: usize,
    /// Register bytes guaranteed overwritten immediately after `opt.insts[..load_prefix_len]`.
    pub(crate) dead_after_load_prefix: FastSet<u32>,
    /// Number of incoming control-flow edges inside the superblock (`+1` for entry node `0`).
    pub(crate) in_edge_count: usize,
    /// Loop-nesting weight (`1`, `8`, `64`, `512`) used to prioritize inner-loop pinned regs.
    pub(crate) loop_weight: usize,
    /// Minimum remaining `icount_budget` required upon entering this node so all same-weight
    /// forward acyclic edges inside its loop body can execute without per-edge budget branches.
    pub(crate) entry_budget: u64,
    /// `true` when forward same-weight edges out of this node are pre-covered by `entry_budget`.
    pub(crate) hoist_forward_budget: bool,
    /// Reverse post-order rank (`0..nodes.len()`), used to distinguish forward vs back edges.
    pub(crate) rpo_pos: usize,
    /// Internal successor node IDs (in deterministic order) used for RPO traversal.
    pub(crate) succs: Vec<usize>,
    /// Whether this node's final instruction can fall through and stays in `entry_ctx`.
    pub(crate) can_fallthrough_same_ctx: bool,
}

impl SuperBlockNode {
    /// Returns `true` when this node has a single incoming edge and is not the entry node, so its
    /// unique predecessor strictly dominates it in SSA order.
    #[inline]
    #[must_use]
    pub(crate) const fn is_single_pred(&self) -> bool {
        self.in_edge_count == 1
    }
}

/// Traced multi-block CFG region compiled as a single Cranelift Tier-2 function.
#[derive(Clone, Debug)]
pub(crate) struct SuperBlock {
    /// Entry guest PC (equal to `nodes[0].opt.entry_pc`).
    pub(crate) entry_pc: u64,
    /// Entry decoder context state.
    pub(crate) entry_ctx: ContextState,
    /// Guest address width mask (`u64::MAX` for 64-bit, `0xFFFF_FFFF` for 32-bit).
    pub(crate) addr_mask: u64,
    /// Ordered basic-block nodes (`0` is always the entry node).
    pub(crate) nodes: Vec<SuperBlockNode>,
    /// Reverse post-order of reachable node indices starting from `0`.
    pub(crate) rpo: Vec<usize>,
    /// Sum of `opt.opt_op_count` across all nodes.
    pub(crate) total_opt_ops: usize,
    /// Maximum `opt.min_regs_bytes` across all nodes.
    pub(crate) min_regs_bytes: usize,
    /// Maximum `opt.min_unique_bytes` across all nodes.
    pub(crate) min_unique_bytes: usize,
    /// `true` if any node executes a `LoadRam` or `LoadRamPair` against the default RAM space.
    pub(crate) has_load_ram: bool,
    /// `true` if any node executes a `StoreRam*` or `ZeroCacheLine` against the default RAM space.
    pub(crate) has_store_ram: bool,
    /// `true` if any node executes an `OptOp::Float` operation.
    pub(crate) has_float: bool,
    /// `true` when compiled under `strict_softfloat` (emits strict subnormal/NaN flag guards).
    pub(crate) strict_fp: bool,
    /// `true` if any node executes a non-tail store (or intra-branch store) requiring `smc_var`.
    pub(crate) needs_smc_var: bool,
    /// `true` if any node needs `unique_ptr` (cannot promote all unique slots to SSA).
    pub(crate) needs_unique_ptr: bool,
    /// `true` if any node has a single-guard predicated skip with `unique` slots (the inline
    /// `BitExact` shadow path falls back to general intra-op lowering and needs `unique_ptr`).
    pub(crate) needs_unique_ptr_for_shadow: bool,
    /// Merged, sorted `(pc, byte_len)` guest code ranges covered by this superblock.
    pub(crate) covered_ranges: Vec<(u64, u64)>,
    /// Primary entry-node byte length (`nodes[0].byte_len`).
    pub(crate) primary_byte_len: u64,
    /// 1-byte architectural flag register byte offsets eligible for lazy deferral (`J2`).
    pub(crate) flag_bytes: FastSet<u32>,
}

pub(crate) use crate::tier2_mem_ext::collect_flag_bytes;

/// Classification returned by the caller's target filter during superblock BFS tracing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TargetFilter {
    /// Target is not yet compiled at Tier-2; trace normally.
    Allow,
    /// Target is already a small Tier-2 block that does not cover `entry_pc`; probe only to close
    /// a cycle returning to `entry_pc` (healing split loops).
    SkipHealable,
    /// Target is already a Tier-2 block covering `entry_pc` or too large to duplicate; never trace.
    SkipHard,
}

/// Traces a bounded multi-block [`SuperBlock`] starting at `(start, start_ctx)`.
///
/// # Errors
/// Returns [`JitError::UnsupportedBlock`] if the entry block itself cannot be lifted or compiled.
/// Same as superblock tracing, skipping speculative BFS expansion into guest PCs classified as
/// `SkipHard` (or `SkipHealable` unless closing a cycle back to `entry_pc`).
pub(crate) fn trace_superblock_with_filter<F: Fn(u64) -> TargetFilter>(
    emu: &mut Emulator,
    start: Address,
    start_ctx: ContextState,
    isa: &IsaInfo,
    cfg: SuperBlockConfig,
    skip_target: F,
) -> Result<SuperBlock, JitError> {
    let max_blocks = cfg.max_blocks.max(1);
    let max_insns = cfg.max_insns.max(1);
    let opts = OptOptions::default();
    let (mut entry_insts, mut entry_span) = lift_shared_block(emu, start, start_ctx, max_insns)?;
    // Truncate node 0 ahead of any already-compiled Tier-2 entry so promoted warmup tails (e.g.
    // unrolled SIMD blocks) are not duplicated inside overlapping superblocks.
    if let Some(cut) = entry_insts
        .iter()
        .enumerate()
        .skip(1)
        .find_map(|(k, dec)| (skip_target(dec.addr.offset) != TargetFilter::Allow).then_some(k))
    {
        entry_span = entry_insts[cut].addr.offset.saturating_sub(start.offset);
        entry_insts.truncate(cut);
    }
    let entry_opt_check =
        optimize_decoded_with_policy(&entry_insts, start_ctx, entry_span, isa, opts, cfg.policy)
            .ok_or(JitError::UnsupportedBlock {
                pc: start.offset,
                reason: "block ineligible for tier2 cranelift",
            })?;
    if !entry_opt_check.has_compilable_prefix {
        return Err(JitError::UnsupportedBlock {
            pc: start.offset,
            reason: "leading instruction requires tier0 fallback",
        });
    }

    let entry_pc = entry_opt_check.entry_pc;
    let mut cached_entry_opt = Some(entry_opt_check);
    let entry_end = start.offset.saturating_add(entry_span);
    let mut blocks: Vec<SharedBlock> = vec![SharedBlock {
        start: start.offset,
        end: entry_end,
        insts: entry_insts,
        was_t2: false,
    }];
    let mut seen: FastSet<u64> = new_fast_set();
    let mut queue: VecDeque<u64> = VecDeque::new();
    let mut total_insns = blocks[0].insts.len();
    let mut healed_t2 = 0usize;
    seen.insert(entry_pc);
    enqueue_bb_targets(&blocks[0], start_ctx, isa, entry_pc, &seen, &mut queue);

    while blocks.len() < max_blocks && total_insns < max_insns {
        let Some(target_pc) = queue.pop_front() else {
            break;
        };
        if seen.contains(&target_pc) {
            continue;
        }
        let mut is_t2_probe = false;
        if target_pc != entry_pc {
            match skip_target(target_pc) {
                TargetFilter::Allow => {}
                TargetFilter::SkipHealable
                    if healed_t2 < MAX_LOOP_HEAL_BLOCKS
                        && target_pc.abs_diff(entry_pc) <= MAX_LOOP_HEAL_DISTANCE =>
                {
                    is_t2_probe = true;
                }
                TargetFilter::SkipHealable | TargetFilter::SkipHard => {
                    seen.insert(target_pc);
                    continue;
                }
            }
        }
        // If `target_pc` lands strictly inside an already-lifted block, split that block at
        // `target_pc` to form proper non-overlapping basic blocks (avoiding duplicated loop tails
        // and preserving `single_pred` dominance for diamond arms).
        if let Some((owner_idx, split_at)) = find_interior_inst(&blocks, target_pc) {
            if owner_idx == 0 {
                cached_entry_opt = None;
            }
            let owner_was_t2 = blocks[owner_idx].was_t2;
            let tail_insts = blocks[owner_idx].insts.split_off(split_at);
            let tail_end = blocks[owner_idx].end;
            blocks[owner_idx].end = target_pc;
            blocks.push(SharedBlock {
                start: target_pc,
                end: tail_end,
                insts: tail_insts,
                was_t2: owner_was_t2 || is_t2_probe,
            });
            if is_t2_probe {
                healed_t2 += 1;
            }
            seen.insert(target_pc);
            continue;
        }
        let target_addr = Address::new(start.space, target_pc);
        if emu.has_breakpoint(target_addr) {
            continue;
        }
        let budget = max_insns - total_insns;
        let Ok((mut insts, span)) = lift_shared_block(emu, target_addr, start_ctx, budget) else {
            continue;
        };
        let mut end = target_pc.saturating_add(span);
        // Stop lifting before falling into an already-discovered block header.
        if let Some(cut) = insts
            .iter()
            .enumerate()
            .skip(1)
            .find_map(|(k, dec)| seen.contains(&dec.addr.offset).then_some(k))
        {
            end = insts[cut].addr.offset;
            insts.truncate(cut);
        }
        if insts.is_empty() || insts.len() > budget {
            continue;
        }
        if is_t2_probe {
            healed_t2 += 1;
        }
        total_insns += insts.len();
        seen.insert(target_pc);
        let idx = blocks.len();
        blocks.push(SharedBlock {
            start: target_pc,
            end,
            insts,
            was_t2: is_t2_probe,
        });
        enqueue_bb_targets(&blocks[idx], start_ctx, isa, entry_pc, &seen, &mut queue);
    }

    let mut cands: Vec<CandidateBlock> = Vec::with_capacity(blocks.len());
    for (idx, blk) in blocks.iter().enumerate() {
        let span = blk.end.saturating_sub(blk.start);
        let opt_res = if idx == 0 {
            cached_entry_opt.take().or_else(|| {
                optimize_decoded_with_policy(&blk.insts, start_ctx, span, isa, opts, cfg.policy)
            })
        } else {
            optimize_decoded_with_policy(&blk.insts, start_ctx, span, isa, opts, cfg.policy)
        };
        let Some(opt) = opt_res else {
            if idx == 0 {
                return Err(JitError::UnsupportedBlock {
                    pc: start.offset,
                    reason: "block ineligible for tier2 cranelift",
                });
            }
            continue;
        };
        if !opt.has_compilable_prefix {
            if idx == 0 {
                return Err(JitError::UnsupportedBlock {
                    pc: start.offset,
                    reason: "leading instruction requires tier0 fallback",
                });
            }
            continue;
        }
        let mem_ops = count_opt_mem_ops(&opt);
        let len = covered_span(&opt);
        cands.push(CandidateBlock {
            opt,
            len,
            mem_ops,
            was_t2: blk.was_t2,
        });
    }

    let raw = select_candidates_loop_first(cands, start_ctx.words[0]);
    let mut sb = finalize_superblock(raw, collect_flag_bytes(isa));
    sb.strict_fp = cfg.policy.strict_fp;
    Ok(sb)
}

struct SharedBlock {
    start: u64,
    end: u64,
    insts: Vec<Arc<DecodedInst>>,
    was_t2: bool,
}

struct CandidateBlock {
    opt: OptBlock,
    len: u64,
    mem_ops: usize,
    was_t2: bool,
}

fn count_opt_mem_ops(opt: &OptBlock) -> usize {
    opt.insts
        .iter()
        .map(|inst| {
            let OptInstKind::Ops { ops, .. } = &inst.kind else {
                return 0;
            };
            ops.iter()
                .filter(|op| {
                    matches!(
                        op,
                        OptOp::LoadRam { .. }
                            | OptOp::LoadRamPair { .. }
                            | OptOp::StoreRam { .. }
                            | OptOp::StoreRamPair { .. }
                            | OptOp::StoreRamQuad { .. }
                            | OptOp::StoreRamSpan { .. }
                            | OptOp::ZeroCacheLine { .. }
                    )
                })
                .count()
        })
        .sum()
}

/// Selects candidate blocks within `MAX_SUPERBLOCK_OPT_OPS` / `MAX_SUPERBLOCK_MEM_OPS`, giving
/// strict priority to loop-body blocks (and paths leading into them) over cold exit blocks so a
/// heavy exit never starves an inner loop. Probed already-compiled Tier-2 blocks (`was_t2`) are
/// kept strictly when they lie on a cycle returning to node `0` (healing split loops without
/// duplicating acyclic code).
fn select_candidates_loop_first(
    cands: Vec<CandidateBlock>,
    entry_ctx_w0: u32,
) -> Vec<(OptBlock, u64)> {
    let n = cands.len();
    if n <= 1 {
        return cands.into_iter().map(|c| (c.opt, c.len)).collect();
    }
    let mut pc_to_idx: FastMap<u64, usize> = new_fast_map();
    for (i, c) in cands.iter().enumerate() {
        pc_to_idx.insert(c.opt.entry_pc, i);
    }
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, c) in cands.iter().enumerate() {
        let mut s = Vec::new();
        for inst in &c.opt.insts {
            if inst.next_ctx_w0 != entry_ctx_w0 {
                continue;
            }
            let OptInstKind::Ops { ops, .. } = &inst.kind else {
                continue;
            };
            for &op in ops {
                if let OptOp::Branch {
                    target: BranchTarget::ExternalPc(pc),
                }
                | OptOp::CBranch {
                    target: BranchTarget::ExternalPc(pc),
                    ..
                } = op
                    && let Some(&dst) = pc_to_idx.get(&pc)
                {
                    s.push(dst);
                }
            }
        }
        if c.opt.insts.last().is_some_and(|tail| {
            tail.next_ctx_w0 == entry_ctx_w0
                && matches!(&tail.kind, OptInstKind::Ops { ops, .. } if can_fallthrough_inst(ops))
        }) && let Some(&dst) = pc_to_idx.get(&c.opt.fallthrough_pc)
        {
            s.push(dst);
        }
        s.sort_unstable();
        s.dedup();
        for &d in &s {
            preds[d].push(i);
        }
        succs[i] = s;
    }

    // Reverse reachability from node 0 identifies every node that can loop back to `entry_pc`.
    let mut reaches_entry = vec![false; n];
    let mut stack = vec![0usize];
    reaches_entry[0] = true;
    while let Some(v) = stack.pop() {
        for &p in &preds[v] {
            if !reaches_entry[p] {
                reaches_entry[p] = true;
                stack.push(p);
            }
        }
    }
    // Restrict to nodes reachable from node 0 without crossing a dropped `was_t2` node so
    // orphaned subgraphs never consume the op/mem budget before `finalize_superblock_inner`.
    let base_allowed = |i: usize| i == 0 || !cands[i].was_t2 || reaches_entry[i];
    let mut from_entry = vec![false; n];
    from_entry[0] = true;
    stack.clear();
    stack.push(0);
    while let Some(u) = stack.pop() {
        for &nx in &succs[u] {
            if base_allowed(nx) && !from_entry[nx] {
                from_entry[nx] = true;
                stack.push(nx);
            }
        }
    }
    let allowed = |i: usize| from_entry[i];
    let mut in_cycle = vec![false; n];
    for start in 0..n {
        if !allowed(start) {
            continue;
        }
        let mut vis = vec![false; n];
        let mut st = Vec::new();
        for &nx in &succs[start] {
            if allowed(nx) && !vis[nx] {
                vis[nx] = true;
                st.push(nx);
            }
        }
        while let Some(u) = st.pop() {
            if u == start {
                in_cycle[start] = true;
                break;
            }
            for &nx in &succs[u] {
                if allowed(nx) && !vis[nx] {
                    vis[nx] = true;
                    st.push(nx);
                }
            }
        }
    }
    let mut reaches_cycle = in_cycle.clone();
    stack.clear();
    for (i, &ic) in in_cycle.iter().enumerate() {
        if ic {
            stack.push(i);
        }
    }
    while let Some(v) = stack.pop() {
        for &p in &preds[v] {
            if allowed(p) && !reaches_cycle[p] {
                reaches_cycle[p] = true;
                stack.push(p);
            }
        }
    }

    // Order: node 0, then cycle members returning to entry, then other cycle/reaches-cycle nodes,
    // then remaining non-`was_t2` nodes (preserving BFS order within each priority tier).
    let mut order: Vec<usize> = (1..n).filter(|&i| allowed(i)).collect();
    order.sort_by_key(|&i| {
        let prio = if in_cycle[i] && reaches_entry[i] {
            0u8
        } else if in_cycle[i] {
            1
        } else if reaches_cycle[i] {
            2
        } else {
            3
        };
        (prio, i)
    });

    let mut keep = vec![false; n];
    keep[0] = true;
    let mut kept_ops = cands[0].opt.opt_op_count;
    let mut kept_mem = cands[0].mem_ops;
    for i in order {
        let ops = cands[i].opt.opt_op_count;
        let mem = cands[i].mem_ops;
        let (max_ops, max_mem) = if in_cycle[i] {
            (MAX_LOOP_SUPERBLOCK_OPT_OPS, MAX_LOOP_SUPERBLOCK_MEM_OPS)
        } else {
            (MAX_SUPERBLOCK_OPT_OPS, MAX_SUPERBLOCK_MEM_OPS)
        };
        if kept_ops.saturating_add(ops) > max_ops || kept_mem.saturating_add(mem) > max_mem {
            continue;
        }
        keep[i] = true;
        kept_ops = kept_ops.saturating_add(ops);
        kept_mem = kept_mem.saturating_add(mem);
    }
    // Drop any probed `was_t2` node whose cycle back to node 0 was broken by the budget cap.
    if (1..n).any(|i| keep[i] && cands[i].was_t2) {
        let mut kept_reaches_entry = vec![false; n];
        kept_reaches_entry[0] = true;
        stack.clear();
        stack.push(0);
        while let Some(v) = stack.pop() {
            for &p in &preds[v] {
                if keep[p] && !kept_reaches_entry[p] {
                    kept_reaches_entry[p] = true;
                    stack.push(p);
                }
            }
        }
        for i in 1..n {
            if keep[i] && cands[i].was_t2 && !kept_reaches_entry[i] {
                keep[i] = false;
            }
        }
    }
    cands
        .into_iter()
        .enumerate()
        .filter_map(|(i, c)| keep[i].then_some((c.opt, c.len)))
        .collect()
}

fn find_interior_inst(blocks: &[SharedBlock], target_pc: u64) -> Option<(usize, usize)> {
    for (bi, blk) in blocks.iter().enumerate() {
        if target_pc <= blk.start || target_pc >= blk.end {
            continue;
        }
        for (ii, dec) in blk.insts.iter().enumerate().skip(1) {
            if dec.addr.offset == target_pc {
                return Some((bi, ii));
            }
        }
    }
    None
}

fn covered_span(opt: &OptBlock) -> u64 {
    opt.insts
        .last()
        .map_or(opt.byte_len, |inst| {
            inst.fallthrough_pc.saturating_sub(opt.entry_pc)
        })
        .max(1)
}

fn enqueue_bb_targets(
    blk: &SharedBlock,
    start_ctx: ContextState,
    isa: &IsaInfo,
    entry_pc: u64,
    seen: &FastSet<u64>,
    queue: &mut VecDeque<u64>,
) {
    let Some(dec) = blk.insts.last() else {
        return;
    };
    if dec.next_context != start_ctx || dec.delay_slot_bytes != 0 {
        return;
    }
    if dec.ops.iter().any(|op| {
        matches!(
            op.op,
            PcodeOp::Call | PcodeOp::CallInd | PcodeOp::Return | PcodeOp::BranchInd
        )
    }) {
        return;
    }
    let addr_mask = if isa.addr_bits >= 64 {
        u64::MAX
    } else {
        (1u64 << isa.addr_bits) - 1
    };
    let mut push = |pc: u64| {
        let masked = pc & addr_mask;
        if !seen.contains(&masked) && masked.abs_diff(entry_pc) <= MAX_TRACE_DISTANCE {
            queue.push_back(masked);
        }
    };
    let mut uncond_ext = false;
    let mut saw_intra_fallthrough = false;
    let inst_pc = dec.addr.offset & addr_mask;
    let inst_next = dec.fallthrough_addr().offset;
    let mut backward: Vec<u64> = Vec::new();
    let mut forward: Vec<u64> = Vec::new();
    for (i, op) in dec.ops.iter().enumerate() {
        if matches!(op.op, PcodeOp::Branch | PcodeOp::CBranch)
            && let Some(t) = op.inputs.first()
        {
            if t.space == isa.const_space {
                let bits = t.size.clamp(1, 8) * 8;
                let delta = if bits == 64 {
                    t.offset as i64
                } else {
                    let shift = 64 - bits;
                    ((t.offset << shift) as i64) >> shift
                };
                if i128::from(i as u64) + i128::from(delta) == i128::from(dec.ops.len() as u64) {
                    saw_intra_fallthrough = true;
                }
                continue;
            }
            if t.space == dec.addr.space {
                let masked = t.offset & addr_mask;
                if i + 1 < dec.ops.len() && masked == (inst_next & addr_mask) {
                    saw_intra_fallthrough = true;
                    continue;
                }
                if masked < inst_pc {
                    backward.push(masked);
                } else {
                    forward.push(masked);
                }
                if op.op == PcodeOp::Branch && i + 1 == dec.ops.len() && !saw_intra_fallthrough {
                    uncond_ext = true;
                }
            }
        }
    }
    // Explore backward (loop) edges and fallthrough before forward (often cold-exit) branches so
    // `max_blocks` / `max_insns` are not exhausted on cold exit paths before closing a loop.
    for pc in backward {
        push(pc);
    }
    if !uncond_ext {
        push(inst_next);
    }
    for pc in forward {
        push(pc);
    }
}

pub(crate) fn finalize_superblock(
    raw: Vec<(OptBlock, u64)>,
    flag_bytes: FastSet<u32>,
) -> SuperBlock {
    finalize_superblock_inner(raw, flag_bytes, true)
}

fn finalize_superblock_inner(
    raw: Vec<(OptBlock, u64)>,
    flag_bytes: FastSet<u32>,
    prune_cold_exits: bool,
) -> SuperBlock {
    let entry_pc = raw[0].0.entry_pc;
    let entry_ctx = raw[0].0.entry_ctx;
    let entry_ctx_w0 = entry_ctx.words[0];
    let addr_mask = raw[0].0.addr_mask;
    let primary_byte_len = raw[0].1;

    let mut pc_to_node: FastMap<u64, usize> = new_fast_map();
    let mut ranges = Vec::with_capacity(raw.len());
    let mut total_opt_ops = 0usize;
    let mut min_regs_bytes = 0usize;
    let mut min_unique_bytes = 0usize;
    let mut has_load_ram = false;
    let mut has_store_ram = false;
    let mut has_float = false;
    let mut needs_smc_var = false;
    let mut needs_unique_ptr = false;
    let mut needs_unique_ptr_for_shadow = false;

    let mut nodes: Vec<SuperBlockNode> = Vec::with_capacity(raw.len());
    for (idx, (opt, byte_len)) in raw.into_iter().enumerate() {
        pc_to_node.insert(opt.entry_pc, idx);
        ranges.push((opt.entry_pc, byte_len));
        total_opt_ops = total_opt_ops.saturating_add(opt.opt_op_count);
        min_regs_bytes = min_regs_bytes.max(opt.min_regs_bytes);
        min_unique_bytes = min_unique_bytes.max(opt.min_unique_bytes);
        for inst in &opt.insts {
            if let OptInstKind::Ops { ops, has_store, .. } = &inst.kind {
                for &op in ops {
                    match op {
                        OptOp::LoadRam { .. } | OptOp::LoadRamPair { .. } => has_load_ram = true,
                        OptOp::StoreRam { .. }
                        | OptOp::StoreRamPair { .. }
                        | OptOp::StoreRamQuad { .. }
                        | OptOp::StoreRamSpan { .. }
                        | OptOp::ZeroCacheLine { .. } => {
                            has_store_ram = true;
                            if matches!(op, OptOp::StoreRamSpan { .. }) {
                                needs_unique_ptr = true;
                            }
                        }
                        OptOp::Float { .. } | OptOp::FloatExt { .. } => has_float = true,
                        OptOp::VecFloat {
                            kind, dst, a, b, c, ..
                        } => {
                            if !kind.is_pure_move() {
                                has_float = true;
                            }
                            let is_u = |loc| matches!(loc, crate::pcode_opt::VecLoc::Unique(_));
                            if is_u(dst) || is_u(a) || b.is_some_and(is_u) || c.is_some_and(is_u) {
                                needs_unique_ptr = true;
                            }
                        }
                        _ => {}
                    }
                }
                let is_intra = crate::pcode_passes::is_inst_intra_branch(ops);
                let is_pred_skip =
                    is_intra && crate::pcode_passes::single_guard_skip_idx(ops).is_some();
                if is_intra && !is_pred_skip && opt.min_unique_bytes > 0 {
                    needs_unique_ptr = true;
                } else if is_pred_skip && opt.min_unique_bytes > 0 {
                    needs_unique_ptr_for_shadow = true;
                }
                if *has_store {
                    let is_tail_store = (!is_intra || is_pred_skip)
                        && matches!(
                            ops.last(),
                            Some(
                                OptOp::StoreRam { .. }
                                    | OptOp::StoreSpace { .. }
                                    | OptOp::StoreRamPair { .. }
                                    | OptOp::StoreRamQuad { .. }
                                    | OptOp::StoreRamSpan { .. }
                                    | OptOp::ZeroCacheLine { .. }
                            )
                        );
                    if !is_tail_store {
                        needs_smc_var = true;
                    }
                }
            }
        }
        let can_ft = opt.insts.last().is_some_and(|tail| {
            tail.next_ctx_w0 == entry_ctx_w0
                && matches!(&tail.kind, OptInstKind::Ops { ops, .. } if can_fallthrough_inst(ops))
        });
        let dead_in_local = compute_local_dead_in(&opt.insts);
        let (load_prefix_len, dead_after_load_prefix) =
            compute_load_prefix(&opt.insts, &dead_in_local, &flag_bytes);
        nodes.push(SuperBlockNode {
            opt,
            dead_in_local,
            load_prefix_len,
            dead_after_load_prefix,
            in_edge_count: usize::from(idx == 0),
            loop_weight: 1,
            entry_budget: 0,
            hoist_forward_budget: false,
            rpo_pos: 0,
            succs: Vec::new(),
            can_fallthrough_same_ctx: can_ft,
        });
    }
    if min_unique_bytes > 0 && !needs_unique_ptr {
        // Conservatively keep `unique_ptr` if any straight-line instruction has overlapping uniques.
        needs_unique_ptr = nodes.iter().any(|n| {
            n.opt.insts.iter().any(|inst| {
                let OptInstKind::Ops { ops, .. } = &inst.kind else {
                    return false;
                };
                crate::tier2_emit::has_overlapping_uniques(ops)
            })
        });
    }

    // Count exact incoming edges (every Branch/CBranch/fallthrough) for dominance-safe handoff.
    for i in 0..nodes.len() {
        let mut succs: Vec<usize> = Vec::new();
        let mut edges: Vec<usize> = Vec::new();
        for inst in &nodes[i].opt.insts {
            if inst.next_ctx_w0 != entry_ctx_w0 {
                continue;
            }
            let OptInstKind::Ops { ops, .. } = &inst.kind else {
                continue;
            };
            for &op in ops {
                match op {
                    OptOp::Branch {
                        target: BranchTarget::ExternalPc(pc),
                    }
                    | OptOp::CBranch {
                        target: BranchTarget::ExternalPc(pc),
                        ..
                    } => {
                        if let Some(&dst) = pc_to_node.get(&pc) {
                            edges.push(dst);
                            succs.push(dst);
                        }
                    }
                    _ => {}
                }
            }
        }
        if nodes[i].can_fallthrough_same_ctx
            && let Some(&dst) = pc_to_node.get(&nodes[i].opt.fallthrough_pc)
        {
            edges.push(dst);
            succs.push(dst);
        }
        for dst in edges {
            nodes[dst].in_edge_count += 1;
        }
        succs.sort_unstable();
        succs.dedup();
        nodes[i].succs = succs;
    }

    let rpo = compute_rpo(&nodes);
    // Drop any node unreachable from node 0 (e.g. after budget filtering or exit pruning) so
    // `total_opt_ops`, `has_load_ram`, `has_store_ram`, `covered_ranges`, and `PinPlan` reflect
    // strictly reachable code.
    if rpo.len() < nodes.len() {
        let mut reachable = vec![false; nodes.len()];
        for &u in &rpo {
            reachable[u] = true;
        }
        let filtered: Vec<(OptBlock, u64)> = nodes
            .into_iter()
            .zip(ranges)
            .enumerate()
            .filter_map(|(idx, (node, (_, byte_len)))| {
                reachable[idx].then_some((node.opt, byte_len))
            })
            .collect();
        return finalize_superblock_inner(filtered, flag_bytes, prune_cold_exits);
    }
    assign_loop_weights(&mut nodes, &rpo);
    if prune_cold_exits
        && nodes.len() > 1
        && nodes.iter().all(|n| n.loop_weight == 1)
        && (nodes.len() > 4 || total_opt_ops > MAX_ACYCLIC_SUPERBLOCK_OPS)
    {
        let mut kept_ops = 0usize;
        let mut keep_more = true;
        let filtered: Vec<(OptBlock, u64)> = nodes
            .into_iter()
            .zip(ranges)
            .enumerate()
            .filter_map(|(idx, (node, (_, byte_len)))| {
                let ops = node.opt.opt_op_count;
                if idx == 0
                    || (keep_more
                        && idx < 4
                        && kept_ops.saturating_add(ops) <= MAX_ACYCLIC_SUPERBLOCK_OPS)
                {
                    kept_ops = kept_ops.saturating_add(ops);
                    Some((node.opt, byte_len))
                } else {
                    keep_more = false;
                    None
                }
            })
            .collect();
        return finalize_superblock_inner(filtered, flag_bytes, false);
    }
    assign_entry_budgets(&mut nodes, &rpo, has_store_ram);
    if prune_cold_exits && let Some(keep) = find_kept_without_cold_exits(&nodes) {
        let filtered: Vec<(OptBlock, u64)> = nodes
            .into_iter()
            .zip(ranges)
            .enumerate()
            .filter_map(|(idx, (node, (_, byte_len)))| keep[idx].then_some((node.opt, byte_len)))
            .collect();
        return finalize_superblock_inner(filtered, flag_bytes, false);
    }
    let covered_ranges = merge_covered_ranges(ranges);
    SuperBlock {
        entry_pc,
        entry_ctx,
        addr_mask,
        nodes,
        rpo,
        total_opt_ops,
        min_regs_bytes,
        min_unique_bytes,
        has_load_ram,
        has_store_ram,
        has_float,
        strict_fp: false,
        needs_smc_var,
        needs_unique_ptr,
        needs_unique_ptr_for_shadow,
        covered_ranges,
        primary_byte_len,
        flag_bytes,
    }
}

fn compute_load_prefix(
    insts: &[crate::pcode_opt::OptInst],
    dead_in_local: &FastSet<u32>,
    flag_bytes: &FastSet<u32>,
) -> (usize, FastSet<u32>) {
    if flag_bytes.is_empty() || insts.len() < 2 {
        return (0, new_fast_set());
    }
    let mut best_len = 0usize;
    let mut best_after = new_fast_set();
    for (idx, inst) in insts.iter().take(4.min(insts.len() - 1)).enumerate() {
        let OptInstKind::Ops { ops, has_store, .. } = &inst.kind else {
            break;
        };
        if *has_store || crate::pcode_passes::is_inst_intra_branch(ops) {
            break;
        }
        let mut ok = true;
        let mut inst_has_load = false;
        for &op in ops {
            match op {
                OptOp::LoadRam { .. } => inst_has_load = true,
                OptOp::Alu { .. } | OptOp::SubPiece { .. } => {}
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            break;
        }
        // Only terminate the peeled prefix right after a load (never peel a trailing flag-setting
        // `cmp`/`add` across the join point into `post_load_blk`).
        if inst_has_load {
            let cand_len = idx + 1;
            let after = compute_local_dead_in(&insts[cand_len..]);
            let unlocks = after
                .iter()
                .filter(|&b| flag_bytes.contains(b) && !dead_in_local.contains(b))
                .count();
            let prev_unlocks = best_after
                .iter()
                .filter(|&b| flag_bytes.contains(b) && !dead_in_local.contains(b))
                .count();
            if unlocks > prev_unlocks {
                best_len = cand_len;
                best_after = after;
            }
        }
    }
    (best_len, best_after)
}

fn assign_loop_weights(nodes: &mut [SuperBlockNode], rpo: &[usize]) {
    let n = nodes.len();
    let mut rpo_pos = vec![usize::MAX; n];
    for (pos, &u) in rpo.iter().enumerate() {
        rpo_pos[u] = pos;
    }
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (u, node) in nodes.iter().enumerate() {
        for &v in &node.succs {
            preds[v].push(u);
        }
    }
    let mut depth = vec![0u32; n];
    for (u, node) in nodes.iter().enumerate() {
        for &h in &node.succs {
            if rpo_pos[h] > rpo_pos[u] {
                continue;
            }
            // Back-edge `u -> h`: mark all nodes reaching `u` without leaving `h`.
            let mut in_loop = vec![false; n];
            in_loop[h] = true;
            let mut stack = Vec::new();
            if !in_loop[u] {
                in_loop[u] = true;
                stack.push(u);
            }
            while let Some(x) = stack.pop() {
                for &p in &preds[x] {
                    if !in_loop[p] {
                        in_loop[p] = true;
                        stack.push(p);
                    }
                }
            }
            for v in 0..n {
                if in_loop[v] {
                    depth[v] = depth[v].saturating_add(1).min(3);
                }
            }
        }
    }
    for (node, &d) in nodes.iter_mut().zip(&depth) {
        node.loop_weight = 1usize << (d * 3);
    }
}

fn assign_entry_budgets(nodes: &mut [SuperBlockNode], rpo: &[usize], has_store_ram: bool) {
    for (pos, &u) in rpo.iter().enumerate() {
        nodes[u].rpo_pos = pos;
    }
    for &u in rpo.iter().rev() {
        let own = nodes[u].opt.insts.len() as u64;
        let uw = nodes[u].loop_weight;
        let hoist = has_store_ram && uw > 1;
        let up = nodes[u].rpo_pos;
        let mut child_max = 0u64;
        if hoist {
            for &v in &nodes[u].succs {
                if nodes[v].rpo_pos > up && nodes[v].loop_weight == uw {
                    child_max = child_max.max(nodes[v].entry_budget);
                }
            }
        }
        nodes[u].hoist_forward_budget = hoist;
        nodes[u].entry_budget = own.saturating_add(child_max);
    }
}

/// Identifies non-entry exit blocks that cannot reach any loop in a looping superblock and either
/// access memory, exceed [`MAX_COLD_LEAF_EXIT_OPS`], or are not a direct single-hop leaf exit from
/// a loop-reaching node. Keeping heavy/memory-touching cold exits (such as `_int_malloc` slow
/// paths and `x86_64` memory-popping `ret` epilogues) in their own tail-chained Tier-2 blocks
/// prevents compile-time blow-up, `has_store_ram` pollution, and register spills inside the hot
/// loop while retaining tiny register-only `ret` leaves inline.
fn find_kept_without_cold_exits(nodes: &[SuperBlockNode]) -> Option<Vec<bool>> {
    let n = nodes.len();
    if n <= 1 || !nodes.iter().any(|node| node.loop_weight > 1) {
        return None;
    }
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (u, node) in nodes.iter().enumerate() {
        for &v in &node.succs {
            preds[v].push(u);
        }
    }
    let mut reaches_loop = vec![false; n];
    let mut stack = Vec::new();
    for (idx, node) in nodes.iter().enumerate() {
        if node.loop_weight > 1 {
            reaches_loop[idx] = true;
            stack.push(idx);
        }
    }
    while let Some(v) = stack.pop() {
        for &p in &preds[v] {
            if !reaches_loop[p] {
                reaches_loop[p] = true;
                stack.push(p);
            }
        }
    }
    let mut dropped = vec![false; n];
    let mut any_dropped = false;
    for (idx, node) in nodes.iter().enumerate().skip(1) {
        if reaches_loop[idx] {
            continue;
        }
        let is_tiny_reg_leaf = node.succs.is_empty()
            && node.opt.opt_op_count <= MAX_COLD_LEAF_EXIT_OPS
            && !node_has_mem_op(node)
            && preds[idx].iter().any(|&p| reaches_loop[p]);
        if !is_tiny_reg_leaf {
            dropped[idx] = true;
            any_dropped = true;
        }
    }
    if !any_dropped {
        return None;
    }
    let mut keep = vec![false; n];
    keep[0] = true;
    stack.push(0);
    while let Some(u) = stack.pop() {
        for &v in &nodes[u].succs {
            if !dropped[v] && !keep[v] {
                keep[v] = true;
                stack.push(v);
            }
        }
    }
    Some(keep)
}

fn node_has_mem_op(node: &SuperBlockNode) -> bool {
    node.opt.insts.iter().any(|inst| {
        let OptInstKind::Ops { ops, .. } = &inst.kind else {
            return false;
        };
        ops.iter().any(|op| {
            matches!(
                op,
                OptOp::LoadRam { .. }
                    | OptOp::LoadRamPair { .. }
                    | OptOp::StoreRam { .. }
                    | OptOp::LoadSpace { .. }
                    | OptOp::StoreSpace { .. }
                    | OptOp::StoreRamPair { .. }
                    | OptOp::StoreRamQuad { .. }
                    | OptOp::StoreRamSpan { .. }
                    | OptOp::ZeroCacheLine { .. }
            )
        })
    })
}

fn compute_rpo(nodes: &[SuperBlockNode]) -> Vec<usize> {
    let mut visited = vec![false; nodes.len()];
    let mut post = Vec::with_capacity(nodes.len());
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    visited[0] = true;
    while let Some((u, next_idx)) = stack.last_mut() {
        let u_val = *u;
        if *next_idx < nodes[u_val].succs.len() {
            let v = nodes[u_val].succs[*next_idx];
            *next_idx += 1;
            if !visited[v] {
                visited[v] = true;
                stack.push((v, 0));
            }
        } else {
            post.push(u_val);
            let _popped = stack.pop();
        }
    }
    post.reverse();
    post
}

pub(crate) use crate::tier2_mem_ext::merge_covered_ranges;
