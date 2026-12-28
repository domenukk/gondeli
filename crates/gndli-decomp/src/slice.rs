//! Basic-block boundary slicer for oversized functions.
//!
//! Guarantees that large or compiler-generated functions are never split mid-statement or
//! mid-basic-block when exported or dispatched to downstream analysis/agent pipelines.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{Address, BlockId};
use gndli_lift::LiftedFunction;
use serde::{Deserialize, Serialize};

/// Budget limiting the byte span and/or IR/P-Code op count of each [`FuncSlice`].
///
/// A single basic block exceeding the budget is emitted intact as a singleton slice
/// (with `exceeds_single_block_budget = true`) rather than split mid-block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SliceBudget {
    /// Maximum summed machine-code bytes per slice (`None` = unbounded).
    pub max_bytes: Option<u64>,
    /// Maximum summed ops/effects per slice (`None` = unbounded).
    pub max_ops: Option<usize>,
}

impl Default for SliceBudget {
    fn default() -> Self {
        Self {
            max_bytes: Some(16_384),
            max_ops: Some(2_048),
        }
    }
}

/// One deterministic, basic-block-aligned slice of a function.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FuncSlice {
    /// Zero-based sequential slice index.
    pub index: usize,
    /// Ordered basic-block IDs contained entirely inside this slice.
    pub blocks: Vec<BlockId>,
    /// Starting address of the first block in this slice.
    pub start_addr: Address,
    /// Total machine-code bytes across `blocks`.
    pub total_bytes: u64,
    /// Total P-Code or Mid-IR ops across `blocks`.
    pub total_ops: usize,
    /// Outgoing block IDs targeted by blocks inside this slice that live in other slices.
    pub external_out_edges: Vec<BlockId>,
    /// `true` when this singleton slice holds a single block larger than `SliceBudget`.
    pub exceeds_single_block_budget: bool,
}

/// Lightweight per-block descriptor used by the shared slicing algorithm.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SliceBlockDesc {
    /// Block identifier.
    pub id: BlockId,
    /// Block starting address.
    pub addr: Address,
    /// Block byte length.
    pub bytes: u64,
    /// Block op/effect count.
    pub ops: usize,
    /// Successor block identifiers in deterministic order.
    pub succs: Vec<BlockId>,
}

/// Partition an ordered sequence of [`SliceBlockDesc`]s strictly on basic-block boundaries.
///
/// The returned slices are guaranteed to cover every input block exactly once, in order,
/// with deterministic `external_out_edges`.
#[must_use]
pub fn slice_blocks(blocks: &[SliceBlockDesc], budget: SliceBudget) -> Vec<FuncSlice> {
    if blocks.is_empty() {
        return Vec::new();
    }

    let mut raw_groups: Vec<Vec<&SliceBlockDesc>> = Vec::new();
    let mut cur_group: Vec<&SliceBlockDesc> = Vec::new();
    let mut cur_bytes = 0u64;
    let mut cur_ops = 0usize;

    for blk in blocks {
        let next_bytes = cur_bytes.saturating_add(blk.bytes);
        let next_ops = cur_ops.saturating_add(blk.ops);
        let over_bytes = budget.max_bytes.is_some_and(|m| next_bytes > m);
        let over_ops = budget.max_ops.is_some_and(|m| next_ops > m);

        if !cur_group.is_empty() && (over_bytes || over_ops) {
            raw_groups.push(core::mem::take(&mut cur_group));
            cur_bytes = 0;
            cur_ops = 0;
        }
        cur_bytes = cur_bytes.saturating_add(blk.bytes);
        cur_ops = cur_ops.saturating_add(blk.ops);
        cur_group.push(blk);
    }
    if !cur_group.is_empty() {
        raw_groups.push(cur_group);
    }

    raw_groups
        .into_iter()
        .enumerate()
        .map(|(index, group)| {
            let member_set: BTreeSet<BlockId> = group.iter().map(|b| b.id).collect();
            let mut ext: BTreeSet<BlockId> = BTreeSet::new();
            let mut total_bytes = 0u64;
            let mut total_ops = 0usize;
            for b in &group {
                total_bytes = total_bytes.saturating_add(b.bytes);
                total_ops = total_ops.saturating_add(b.ops);
                for &succ in &b.succs {
                    if !member_set.contains(&succ) {
                        ext.insert(succ);
                    }
                }
            }
            let exceeds = group.len() == 1
                && (budget.max_bytes.is_some_and(|m| total_bytes > m)
                    || budget.max_ops.is_some_and(|m| total_ops > m));
            FuncSlice {
                index,
                blocks: group.iter().map(|b| b.id).collect(),
                start_addr: group[0].addr,
                total_bytes,
                total_ops,
                external_out_edges: ext.into_iter().collect(),
                exceeds_single_block_budget: exceeds,
            }
        })
        .collect()
}

/// Slice a lifted [`LiftedFunction`] strictly along basic-block boundaries in deterministic
/// address order.
#[must_use]
pub fn slice_lifted_function(lifted: &LiftedFunction, budget: SliceBudget) -> Vec<FuncSlice> {
    let mut addr_to_id: BTreeMap<Address, BlockId> = BTreeMap::new();
    for ((addr, _ctx), bb) in &lifted.blocks {
        addr_to_id.entry(*addr).or_insert(bb.id);
    }

    let mut descs = Vec::with_capacity(lifted.blocks.len());
    for ((addr, _ctx), bb) in &lifted.blocks {
        let ops: usize = bb.insts.iter().map(|i| i.decoded.ops.len()).sum();
        let mut succ_set = BTreeSet::new();
        for edge in &bb.edges {
            if let Some(target) = edge.target
                && let Some(&sid) = addr_to_id.get(&target)
            {
                succ_set.insert(sid);
            }
        }
        descs.push(SliceBlockDesc {
            id: bb.id,
            addr: *addr,
            bytes: bb.range.len(),
            ops,
            succs: succ_set.into_iter().collect(),
        });
    }
    slice_blocks(&descs, budget)
}

/// Slice an optimized [`gndli_ir::MidFunc`] strictly along basic-block boundaries.
#[must_use]
pub fn slice_mid_function(func: &gndli_ir::MidFunc, budget: SliceBudget) -> Vec<FuncSlice> {
    let mut descs = Vec::with_capacity(func.blocks.len());
    for (&bid, block) in &func.blocks {
        let ops = block
            .effects
            .iter()
            .filter(|eid| {
                !matches!(
                    func.effects.get(eid.index()),
                    Some(gndli_ir::EffectOp::Nop) | None
                )
            })
            .count();
        descs.push(SliceBlockDesc {
            id: bid,
            addr: block.origin_range.start_addr(),
            bytes: block.origin_range.len(),
            ops,
            succs: block.term.successors(),
        });
    }
    slice_blocks(&descs, budget)
}

/// Slice alias dispatching on [`gndli_ir::MidFunc`] (convenience wrapper over [`slice_mid_function`]).
#[must_use]
pub fn slice_function(func: &gndli_ir::MidFunc, budget: SliceBudget) -> Vec<FuncSlice> {
    slice_mid_function(func, budget)
}
