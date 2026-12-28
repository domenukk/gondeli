// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounded, deterministic `k`-hop Code Property Graph (CPG) neighborhood slicing over [`MidFunc`].

#![forbid(unsafe_code)]

use std::collections::VecDeque;

use gndli_core::{Address, BlockId, FastMap, FastSet, new_fast_map, new_fast_set};
use gndli_ir::{EffectId, EffectOp, ExprId, MidFunc, PureExpr, ValueId};
use serde::{Deserialize, Serialize};

use super::{CfgEdgeKind, ControlDepGraph, collect_mid_cfg};

/// Default maximum BFS hop distance for [`extract_cpg_slice`].
pub const DEFAULT_CPG_MAX_HOPS: usize = 3;
/// Default maximum number of nodes retained in a [`CpgSlice`].
pub const DEFAULT_CPG_MAX_NODES: usize = 256;
/// Default maximum number of edges retained in a [`CpgSlice`].
pub const DEFAULT_CPG_MAX_EDGES: usize = 1024;

/// Unified typed node identifier inside a function's binary-native Code Property Graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CpgNodeId {
    /// Basic block node (CFG and CDG anchor).
    Block(BlockId),
    /// SSA value node (parameter, live-in, phi result, or effect definition).
    Value(ValueId),
    /// Stateful Mid-IR effect node (assign, load, store, call, callother, or slot operation).
    Effect(EffectId),
}

/// Unified typed edge kind linking [`CpgNodeId`]s inside a [`CpgSlice`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CpgEdgeKind {
    /// Forward CFG edge between basic blocks.
    Cfg(CfgEdgeKind),
    /// Direct CDG edge (`guard` block -> `dependent` block).
    Controls(CfgEdgeKind),
    /// SSA def-use data-dependence edge (`def` -> `use`).
    DataDep,
    /// Structural ownership edge (`Block` -> `Effect` or entry/phi `Value`).
    Contains,
}

/// Traversal direction for [`extract_cpg_slice`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum CpgSliceDirection {
    /// Follow both incoming and outgoing edges.
    #[default]
    Both,
    /// Follow only incoming edges (backward toward defs, CFG predecessors, and CDG guards).
    Backward,
    /// Follow only outgoing edges (forward toward uses, CFG successors, and CDG dependents).
    Forward,
}

/// Configuration and hard resource bounds for [`extract_cpg_slice`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpgSliceConfig {
    /// Maximum BFS hop distance from the seed nodes (`0` returns only seeds).
    pub max_hops: usize,
    /// Hard upper bound on [`CpgSlice::nodes`] length.
    pub max_nodes: usize,
    /// Hard upper bound on [`CpgSlice::edges`] length.
    pub max_edges: usize,
    /// Traversal direction along directed CPG edges.
    pub direction: CpgSliceDirection,
    /// Include [`CpgEdgeKind::Cfg`] edges.
    pub include_cfg: bool,
    /// Include [`CpgEdgeKind::Controls`] edges.
    pub include_cdg: bool,
    /// Include [`CpgEdgeKind::DataDep`] edges.
    pub include_data: bool,
}

impl Default for CpgSliceConfig {
    fn default() -> Self {
        Self {
            max_hops: DEFAULT_CPG_MAX_HOPS,
            max_nodes: DEFAULT_CPG_MAX_NODES,
            max_edges: DEFAULT_CPG_MAX_EDGES,
            direction: CpgSliceDirection::Both,
            include_cfg: true,
            include_cdg: true,
            include_data: true,
        }
    }
}

/// A single node in a [`CpgSlice`], anchored to its originating guest [`Address`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CpgNode {
    /// Typed CPG node identifier.
    pub id: CpgNodeId,
    /// Originating guest address anchor.
    pub addr: Address,
    /// Owning basic block, when known.
    pub block: Option<BlockId>,
    /// Minimum BFS hop distance from the nearest seed node.
    pub hop: usize,
}

/// A single directed edge in a [`CpgSlice`] (always stored in canonical forward orientation).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CpgEdge {
    /// Source node identifier.
    pub src: CpgNodeId,
    /// Destination node identifier.
    pub dst: CpgNodeId,
    /// Typed edge category.
    pub kind: CpgEdgeKind,
}

/// Deterministic, bounded `k`-hop CPG neighborhood slice extracted from a [`MidFunc`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpgSlice {
    /// Entry address of the sliced function.
    pub func_addr: Address,
    /// Validated, sorted, deduplicated seed nodes present in `func`.
    pub seeds: Vec<CpgNodeId>,
    /// Retained nodes sorted ascending by [`CpgNodeId`].
    pub nodes: Vec<CpgNode>,
    /// Retained edges sorted ascending by `(src, dst, kind)` and deduplicated.
    pub edges: Vec<CpgEdge>,
    /// `true` when `max_nodes` or `max_edges` prevented retaining a reachable seed, node, or edge.
    pub truncated: bool,
}

#[derive(Clone, Copy)]
struct NodeAnchor {
    addr: Address,
    block: Option<BlockId>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct NeighborStep {
    neighbor: CpgNodeId,
    edge: CpgEdge,
}

#[derive(Clone, Copy)]
struct BfsItem {
    id: CpgNodeId,
    hop: usize,
}

/// Resolve deterministic CPG seed nodes anchored at guest address `addr` in `func`.
///
/// Prefers non-`Nop` [`CpgNodeId::Effect`] nodes whose origin address equals `addr`; if none
/// match, falls back to [`CpgNodeId::Block`] nodes whose `origin_range` covers `addr` (or starts
/// at `addr` for empty ranges).
#[must_use]
pub fn cpg_seeds_at_addr(func: &MidFunc, addr: Address) -> Vec<CpgNodeId> {
    let mut seeds = Vec::new();
    for block in func.blocks.values() {
        for &eid in &block.effects {
            let Some(eff) = func.effects.get(eid.index()) else {
                continue;
            };
            if matches!(eff, EffectOp::Nop) {
                continue;
            }
            if func.origin_addrs.get(eid.index()).copied().flatten() == Some(addr) {
                seeds.push(CpgNodeId::Effect(eid));
            }
        }
    }
    if seeds.is_empty() {
        for (&bb, block) in &func.blocks {
            let r = block.origin_range;
            let in_range = r.space == addr.space
                && ((r.start <= addr.offset && addr.offset < r.end)
                    || (r.start == r.end && r.start == addr.offset));
            if in_range {
                seeds.push(CpgNodeId::Block(bb));
            }
        }
    }
    seeds.sort();
    seeds.dedup();
    seeds
}

/// Extract a deterministic, bounded `k`-hop CPG neighborhood slice around `seeds` in `func`.
///
/// Builds only the requested edge layers (skipping [`ControlDepGraph`] when `!config.include_cdg`
/// or `config.max_hops == 0`, and skipping SSA def-use indexing when `!config.include_data`) and
/// strictly enforces `config.max_nodes` and `config.max_edges`.
#[must_use]
pub fn extract_cpg_slice(func: &MidFunc, seeds: &[CpgNodeId], config: &CpgSliceConfig) -> CpgSlice {
    if seeds.is_empty() {
        return CpgSlice {
            func_addr: func.entry_addr,
            seeds: Vec::new(),
            nodes: Vec::new(),
            edges: Vec::new(),
            truncated: false,
        };
    }

    let anchors = build_node_anchors(func);
    let mut valid_seeds: Vec<CpgNodeId> = seeds
        .iter()
        .copied()
        .filter(|id| anchors.contains_key(id))
        .collect();
    valid_seeds.sort();
    valid_seeds.dedup();

    if valid_seeds.is_empty() || config.max_nodes == 0 {
        return CpgSlice {
            func_addr: func.entry_addr,
            truncated: !valid_seeds.is_empty() && config.max_nodes == 0,
            seeds: valid_seeds,
            nodes: Vec::new(),
            edges: Vec::new(),
        };
    }

    let mut truncated = false;
    let mut visited: FastMap<CpgNodeId, usize> = new_fast_map();
    let mut queue = VecDeque::new();
    for &seed in &valid_seeds {
        if visited.len() >= config.max_nodes {
            truncated = true;
            break;
        }
        if visited.insert(seed, 0).is_none() {
            queue.push_back(BfsItem { id: seed, hop: 0 });
        }
    }

    let mut edge_set: FastSet<CpgEdge> = new_fast_set();
    let any_layer = config.include_cfg || config.include_cdg || config.include_data;
    if config.max_hops > 0 && any_layer {
        let adj = build_slice_adjacency(func, &anchors, &valid_seeds, config);
        while let Some(item) = queue.pop_front() {
            if item.hop >= config.max_hops {
                continue;
            }
            let Some(steps) = adj.get(&item.id) else {
                continue;
            };
            for step in steps {
                if visited.contains_key(&step.neighbor) {
                    if !edge_set.contains(&step.edge) {
                        if edge_set.len() >= config.max_edges {
                            truncated = true;
                        } else {
                            let _ins = edge_set.insert(step.edge);
                        }
                    }
                } else if visited.len() >= config.max_nodes || edge_set.len() >= config.max_edges {
                    truncated = true;
                } else {
                    let next_hop = item.hop + 1;
                    let _prev = visited.insert(step.neighbor, next_hop);
                    let _ins = edge_set.insert(step.edge);
                    queue.push_back(BfsItem {
                        id: step.neighbor,
                        hop: next_hop,
                    });
                }
            }
        }
    }

    let mut nodes: Vec<CpgNode> = visited
        .into_iter()
        .filter_map(|(id, hop)| {
            let a = anchors.get(&id)?;
            Some(CpgNode {
                id,
                addr: a.addr,
                block: a.block,
                hop,
            })
        })
        .collect();
    nodes.sort_by_key(|n| n.id);

    let mut edges: Vec<CpgEdge> = edge_set.into_iter().collect();
    edges.sort();

    CpgSlice {
        func_addr: func.entry_addr,
        seeds: valid_seeds,
        nodes,
        edges,
        truncated,
    }
}

fn build_node_anchors(func: &MidFunc) -> FastMap<CpgNodeId, NodeAnchor> {
    let mut anchors: FastMap<CpgNodeId, NodeAnchor> = new_fast_map();
    let entry_block = func.blocks.contains_key(&func.entry).then_some(func.entry);
    for idx in 0..func.values.len() {
        let vid = ValueId(idx as u32);
        let _prev = anchors.insert(
            CpgNodeId::Value(vid),
            NodeAnchor {
                addr: func.entry_addr,
                block: entry_block,
            },
        );
    }
    for (&bb, block) in &func.blocks {
        let bb_addr = block.origin_range.start_addr();
        let _prev = anchors.insert(
            CpgNodeId::Block(bb),
            NodeAnchor {
                addr: bb_addr,
                block: Some(bb),
            },
        );
        for phi in &block.phis {
            let _prev = anchors.insert(
                CpgNodeId::Value(phi.dst),
                NodeAnchor {
                    addr: bb_addr,
                    block: Some(bb),
                },
            );
        }
        for &eid in &block.effects {
            let Some(eff) = func.effects.get(eid.index()) else {
                continue;
            };
            if matches!(eff, EffectOp::Nop) {
                continue;
            }
            let eff_addr = func
                .origin_addrs
                .get(eid.index())
                .copied()
                .flatten()
                .unwrap_or(bb_addr);
            let anchor = NodeAnchor {
                addr: eff_addr,
                block: Some(bb),
            };
            let _prev = anchors.insert(CpgNodeId::Effect(eid), anchor);
            eff.for_each_def(|vid| {
                let _prev = anchors.insert(CpgNodeId::Value(vid), anchor);
            });
        }
    }
    anchors
}

fn record_adj_edge(
    adj: &mut FastMap<CpgNodeId, Vec<NeighborStep>>,
    anchors: &FastMap<CpgNodeId, NodeAnchor>,
    dir: CpgSliceDirection,
    edge: CpgEdge,
) {
    if !anchors.contains_key(&edge.src) || !anchors.contains_key(&edge.dst) {
        return;
    }
    if matches!(dir, CpgSliceDirection::Forward | CpgSliceDirection::Both) {
        adj.entry(edge.src).or_default().push(NeighborStep {
            neighbor: edge.dst,
            edge,
        });
    }
    if matches!(dir, CpgSliceDirection::Backward | CpgSliceDirection::Both) {
        adj.entry(edge.dst).or_default().push(NeighborStep {
            neighbor: edge.src,
            edge,
        });
    }
}

fn build_slice_adjacency(
    func: &MidFunc,
    anchors: &FastMap<CpgNodeId, NodeAnchor>,
    seeds: &[CpgNodeId],
    config: &CpgSliceConfig,
) -> FastMap<CpgNodeId, Vec<NeighborStep>> {
    let mut adj: FastMap<CpgNodeId, Vec<NeighborStep>> = new_fast_map();
    let dir = config.direction;
    let has_block_layer = config.include_cfg || config.include_cdg;

    if has_block_layer {
        let cfg = collect_mid_cfg(func);
        if config.include_cfg {
            for e in &cfg.edges {
                record_adj_edge(
                    &mut adj,
                    anchors,
                    dir,
                    CpgEdge {
                        src: CpgNodeId::Block(e.src),
                        dst: CpgNodeId::Block(e.dst),
                        kind: CpgEdgeKind::Cfg(e.kind),
                    },
                );
            }
        }
        if config.include_cdg {
            let cdg = ControlDepGraph::from_cfg(&cfg.blocks, &cfg.edges);
            for e in cdg.edges() {
                record_adj_edge(
                    &mut adj,
                    anchors,
                    dir,
                    CpgEdge {
                        src: CpgNodeId::Block(e.guard),
                        dst: CpgNodeId::Block(e.dependent),
                        kind: CpgEdgeKind::Controls(e.kind),
                    },
                );
            }
        }
    }

    if config.include_data {
        let mut expr_vals = Vec::new();
        for (&bb, block) in &func.blocks {
            let bb_node = CpgNodeId::Block(bb);
            for phi in &block.phis {
                let dst_node = CpgNodeId::Value(phi.dst);
                if has_block_layer {
                    record_adj_edge(
                        &mut adj,
                        anchors,
                        dir,
                        CpgEdge {
                            src: bb_node,
                            dst: dst_node,
                            kind: CpgEdgeKind::Contains,
                        },
                    );
                }
                for &(_, inc) in &phi.incoming {
                    record_adj_edge(
                        &mut adj,
                        anchors,
                        dir,
                        CpgEdge {
                            src: CpgNodeId::Value(inc),
                            dst: dst_node,
                            kind: CpgEdgeKind::DataDep,
                        },
                    );
                }
            }
            for &eid in &block.effects {
                let Some(eff) = func.effects.get(eid.index()) else {
                    continue;
                };
                if matches!(eff, EffectOp::Nop) {
                    continue;
                }
                let eff_node = CpgNodeId::Effect(eid);
                if has_block_layer {
                    record_adj_edge(
                        &mut adj,
                        anchors,
                        dir,
                        CpgEdge {
                            src: bb_node,
                            dst: eff_node,
                            kind: CpgEdgeKind::Contains,
                        },
                    );
                }
                expr_vals.clear();
                eff.for_each_expr(|root| collect_expr_values(func, root, &mut expr_vals));
                expr_vals.sort();
                expr_vals.dedup();
                for &vid in &expr_vals {
                    record_adj_edge(
                        &mut adj,
                        anchors,
                        dir,
                        CpgEdge {
                            src: CpgNodeId::Value(vid),
                            dst: eff_node,
                            kind: CpgEdgeKind::DataDep,
                        },
                    );
                }
                eff.for_each_def(|vid| {
                    record_adj_edge(
                        &mut adj,
                        anchors,
                        dir,
                        CpgEdge {
                            src: eff_node,
                            dst: CpgNodeId::Value(vid),
                            kind: CpgEdgeKind::DataDep,
                        },
                    );
                });
            }
            expr_vals.clear();
            block
                .term
                .for_each_expr(|root| collect_expr_values(func, root, &mut expr_vals));
            expr_vals.sort();
            expr_vals.dedup();
            for &vid in &expr_vals {
                record_adj_edge(
                    &mut adj,
                    anchors,
                    dir,
                    CpgEdge {
                        src: CpgNodeId::Value(vid),
                        dst: bb_node,
                        kind: CpgEdgeKind::DataDep,
                    },
                );
            }
        }
    } else if has_block_layer {
        // Bridge non-block seeds to their owning block in both directions (preserving canonical
        // `Block(owner) -> seed` edge orientation) so Forward/Backward/Both CFG/CDG-only slices
        // remain connected when seeded from an `Effect` or `Value`.
        for &seed in seeds {
            if !matches!(seed, CpgNodeId::Block(_))
                && let Some(owner) = anchors.get(&seed).and_then(|a| a.block)
            {
                record_adj_edge(
                    &mut adj,
                    anchors,
                    CpgSliceDirection::Both,
                    CpgEdge {
                        src: CpgNodeId::Block(owner),
                        dst: seed,
                        kind: CpgEdgeKind::Contains,
                    },
                );
            }
        }
    }

    for list in adj.values_mut() {
        list.sort();
        list.dedup();
    }
    adj
}

fn collect_expr_values(func: &MidFunc, root: ExprId, out: &mut Vec<ValueId>) {
    let mut stack = vec![root];
    let mut seen: FastSet<ExprId> = new_fast_set();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let Some(expr) = func.exprs.get(id.index()) else {
            continue;
        };
        if let PureExpr::Value(v) = expr {
            out.push(*v);
        }
        expr.for_each_child(|c| stack.push(c));
    }
}
