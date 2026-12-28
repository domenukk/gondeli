// SPDX-License-Identifier: MIT OR Apache-2.0
//! Lazy, deterministic, binary-native Post-Dominator Tree, Control Dependence Graph (CDG),
//! and bounded `k`-hop Code Property Graph (CPG) neighborhood slicing over [`MidFunc`].
//!
//! - [`PostDomTree`]: iterative Cooper–Harvey–Kennedy algorithm on the reverse CFG rooted at a
//!   virtual exit node. Non-returning / infinite-loop sink SCCs are discovered via iterative
//!   Kosaraju SCC and anchored deterministically by their smallest [`BlockId`], so the tree is
//!   always total across all blocks (including unreachable blocks) and terminates in bounded
//!   iterations with zero host-stack recursion. Euler-tour timestamps provide `O(1)`
//!   [`PostDomTree::post_dominates`] queries.
//! - [`ControlDepGraph`]: Ferrante–Ottenstein–Warren / Cytron control dependence computed from
//!   CFG edges `(u, v)` where `u` has at least two distinct real successors and `v` does not
//!   strictly post-dominate `u`, walking `ipdom` from `v` up to `ipdom(u)` while preserving
//!   branch polarity ([`CfgEdgeKind`]).
//! - [`extract_cpg_slice`]: bounded `k`-hop BFS neighborhood slice combining CFG, CDG
//!   (`Controls`), SSA def-use (`DataDep`), and structural (`Contains`) edges with explicit
//!   `max_nodes` and `max_edges` caps and [`gndli_core::Address`] anchors.
//! - Lazy `GNDQL` integration: materializes `postdom(func, dom_bb, bb)`,
//!   `controls(func, guard_bb, dep_bb)`, and `unguarded_by(func, target_bb, guard_bb)` on demand
//!   inside [`crate::datalog::eval_program`] strictly when referenced by a query.

#![forbid(unsafe_code)]

mod lazy;
mod slice;

use std::collections::VecDeque;

use gndli_core::{BlockId, FastMap, FastSet, new_fast_map, new_fast_set};
use gndli_ir::{MidFunc, Terminator};
use serde::{Deserialize, Serialize};

pub use lazy::{LAZY_CPG_ARITY, REL_CONTROLS, REL_POSTDOM, REL_UNGUARDED_BY};
pub(crate) use lazy::{LazyCpgNeeds, is_lazy_cpg_relation, materialize_lazy_cpg_facts};
pub use slice::{
    CpgEdge, CpgEdgeKind, CpgNode, CpgNodeId, CpgSlice, CpgSliceConfig, CpgSliceDirection,
    DEFAULT_CPG_MAX_EDGES, DEFAULT_CPG_MAX_HOPS, DEFAULT_CPG_MAX_NODES, cpg_seeds_at_addr,
    extract_cpg_slice,
};

/// Sentinel index for unvisited/undefined entries in iterative graph passes.
const UNDEF_IDX: usize = usize::MAX;
/// Safety multiplier and additive slack bounding Cooper–Harvey–Kennedy iterations.
const CHK_ITER_MULT: usize = 2;
const CHK_ITER_SLACK: usize = 4;

/// Polarity / classification of a directed CFG edge (and any CDG edge it induces).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CfgEdgeKind {
    /// Unconditional jump (`Terminator::Jump`).
    Jump,
    /// Conditional branch true arm (`cond != 0`).
    CondTrue,
    /// Conditional branch false arm (`cond == 0`).
    CondFalse,
    /// Multi-way switch case arm (carries the constant discriminant when built from [`MidFunc`]).
    SwitchCase(Option<u128>),
    /// Multi-way switch default arm.
    SwitchDefault,
}

impl CfgEdgeKind {
    /// Parse a `cfg_edge` fact's `kind` string into a [`CfgEdgeKind`].
    #[must_use]
    pub fn from_fact_str(kind: &str) -> Option<Self> {
        match kind {
            "jump" => Some(Self::Jump),
            "cond_true" => Some(Self::CondTrue),
            "cond_false" => Some(Self::CondFalse),
            "switch" => Some(Self::SwitchCase(None)),
            "switch_default" => Some(Self::SwitchDefault),
            _ => None,
        }
    }
}

/// Directed, labeled CFG edge between two basic blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CfgEdge {
    /// Source basic block.
    pub src: BlockId,
    /// Destination basic block.
    pub dst: BlockId,
    /// Edge polarity / kind.
    pub kind: CfgEdgeKind,
}

/// Direct control-dependence edge `guard -> dependent` induced by a branch arm of `kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ControlDepEdge {
    /// Branching guard block.
    pub guard: BlockId,
    /// Block directly control-dependent on `guard`.
    pub dependent: BlockId,
    /// Polarity / kind of the outgoing CFG edge from `guard`.
    pub kind: CfgEdgeKind,
}

/// Explicit-stack DFS frame (avoids host-stack recursion on arbitrarily deep CFGs).
#[derive(Clone, Copy)]
struct DfsFrame {
    node: usize,
    next_edge: usize,
}

/// Collect sorted block IDs and labeled CFG edges from a [`MidFunc`].
pub(super) struct MidCfg {
    pub(super) blocks: Vec<BlockId>,
    pub(super) edges: Vec<CfgEdge>,
}

pub(super) fn collect_mid_cfg(func: &MidFunc) -> MidCfg {
    let blocks: Vec<BlockId> = func.blocks.keys().copied().collect();
    let mut edges = Vec::with_capacity(blocks.len().saturating_mul(2));
    for (&bb, block) in &func.blocks {
        push_terminator_edges(bb, &block.term, &mut edges);
    }
    edges.sort();
    edges.dedup();
    MidCfg { blocks, edges }
}

fn push_terminator_edges(src: BlockId, term: &Terminator, out: &mut Vec<CfgEdge>) {
    match term {
        Terminator::Jump(dst) => out.push(CfgEdge {
            src,
            dst: *dst,
            kind: CfgEdgeKind::Jump,
        }),
        Terminator::Branch {
            then_bb, else_bb, ..
        } => {
            out.push(CfgEdge {
                src,
                dst: *then_bb,
                kind: CfgEdgeKind::CondTrue,
            });
            out.push(CfgEdge {
                src,
                dst: *else_bb,
                kind: CfgEdgeKind::CondFalse,
            });
        }
        Terminator::Switch { cases, default, .. } => {
            for (&val, &dst) in cases {
                out.push(CfgEdge {
                    src,
                    dst,
                    kind: CfgEdgeKind::SwitchCase(Some(val)),
                });
            }
            out.push(CfgEdge {
                src,
                dst: *default,
                kind: CfgEdgeKind::SwitchDefault,
            });
        }
        Terminator::Return(_) | Terminator::Indirect(_) | Terminator::Trap(_) => {}
    }
}

/// Total, deterministic post-dominator tree rooted at an implicit virtual exit node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PostDomTree {
    blocks: Vec<BlockId>,
    block_idx: FastMap<BlockId, usize>,
    ipdom: Vec<Option<BlockId>>,
    children: Vec<Vec<BlockId>>,
    exit_children: Vec<BlockId>,
    synthetic_exits: Vec<BlockId>,
    tin: Vec<usize>,
    tout: Vec<usize>,
}

impl PostDomTree {
    /// Compute the post-dominator tree over all blocks in `func`.
    #[must_use]
    pub fn compute(func: &MidFunc) -> Self {
        let cfg = collect_mid_cfg(func);
        Self::from_cfg(&cfg.blocks, &cfg.edges)
    }

    /// Compute the post-dominator tree from an explicit block slice and CFG edge list.
    ///
    /// Edges referencing block IDs absent from `blocks` are ignored.
    #[must_use]
    pub fn from_cfg(raw_blocks: &[BlockId], edges: &[CfgEdge]) -> Self {
        let mut blocks: Vec<BlockId> = raw_blocks.to_vec();
        blocks.sort();
        blocks.dedup();
        let n = blocks.len();
        if n == 0 {
            return Self {
                blocks,
                block_idx: new_fast_map(),
                ipdom: Vec::new(),
                children: Vec::new(),
                exit_children: Vec::new(),
                synthetic_exits: Vec::new(),
                tin: Vec::new(),
                tout: Vec::new(),
            };
        }

        let mut block_idx: FastMap<BlockId, usize> = new_fast_map();
        for (i, &bb) in blocks.iter().enumerate() {
            let _prev = block_idx.insert(bb, i);
        }

        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for e in edges {
            if let (Some(&u), Some(&v)) = (block_idx.get(&e.src), block_idx.get(&e.dst)) {
                succs[u].push(v);
                preds[v].push(u);
            }
        }
        for list in &mut succs {
            list.sort_unstable();
            list.dedup();
        }
        for list in &mut preds {
            list.sort_unstable();
            list.dedup();
        }

        // 1. Identify real exit blocks (0 outgoing CFG edges) and everything reaching them.
        let mut is_exit = vec![false; n];
        let mut can_reach_exit = vec![false; n];
        let mut queue = VecDeque::new();
        for (u, s) in succs.iter().enumerate() {
            if s.is_empty() {
                is_exit[u] = true;
                can_reach_exit[u] = true;
                queue.push_back(u);
            }
        }
        while let Some(v) = queue.pop_front() {
            for &u in &preds[v] {
                if !can_reach_exit[u] {
                    can_reach_exit[u] = true;
                    queue.push_back(u);
                }
            }
        }

        // 2. Anchor every non-returning sink SCC deterministically via its smallest BlockId.
        let mut synthetic_exits = Vec::new();
        if can_reach_exit.iter().any(|&ok| !ok) {
            let reps = find_nonreturning_sink_scc_reps(&succs, &preds, &can_reach_exit);
            for rep in reps {
                is_exit[rep] = true;
                synthetic_exits.push(blocks[rep]);
            }
        }

        // 3. Reverse-CFG post-order DFS rooted at `virtual_exit = n`.
        let virtual_exit = n;
        let total = n + 1;
        let mut exit_list = Vec::new();
        for (u, &ex) in is_exit.iter().enumerate() {
            if ex {
                exit_list.push(u);
            }
        }

        let mut visited = vec![false; total];
        let mut postorder = Vec::with_capacity(total);
        let mut stack = Vec::with_capacity(total);
        visited[virtual_exit] = true;
        stack.push(DfsFrame {
            node: virtual_exit,
            next_edge: 0,
        });
        while let Some(frame) = stack.last_mut() {
            let node = frame.node;
            let neighbors = if node == virtual_exit {
                exit_list.as_slice()
            } else {
                preds[node].as_slice()
            };
            if frame.next_edge < neighbors.len() {
                let nxt = neighbors[frame.next_edge];
                frame.next_edge += 1;
                if !visited[nxt] {
                    visited[nxt] = true;
                    stack.push(DfsFrame {
                        node: nxt,
                        next_edge: 0,
                    });
                }
            } else {
                let _popped = stack.pop();
                postorder.push(node);
            }
        }

        let rpo: Vec<usize> = postorder.into_iter().rev().collect();
        let rpo_len = rpo.len();
        let mut rpo_num = vec![UNDEF_IDX; total];
        for (idx, &node) in rpo.iter().enumerate() {
            rpo_num[node] = idx;
        }

        // Reverse-CFG predecessors of `node` are its forward-CFG successors (+ virtual exit).
        let mut rev_preds: Vec<Vec<usize>> = vec![Vec::new(); rpo_len];
        for (b, &node) in rpo.iter().enumerate().skip(1) {
            let list = &mut rev_preds[b];
            for &s in &succs[node] {
                let sr = rpo_num[s];
                if sr != UNDEF_IDX {
                    list.push(sr);
                }
            }
            if is_exit[node] {
                list.push(0);
            }
            list.sort_unstable();
            list.dedup();
        }

        // 4. Cooper–Harvey–Kennedy iterative dominators on the reverse CFG (RPO 0 = virtual exit).
        let mut doms = vec![UNDEF_IDX; rpo_len];
        doms[0] = 0;
        let max_iters = rpo_len
            .saturating_mul(CHK_ITER_MULT)
            .saturating_add(CHK_ITER_SLACK);
        let mut changed = true;
        let mut iters = 0usize;
        while changed && iters < max_iters {
            changed = false;
            iters += 1;
            for b in 1..rpo_len {
                let mut new_idom = UNDEF_IDX;
                for &p in &rev_preds[b] {
                    if doms[p] != UNDEF_IDX {
                        new_idom = if new_idom == UNDEF_IDX {
                            p
                        } else {
                            chk_intersect(&doms, p, new_idom)
                        };
                    }
                }
                if new_idom != UNDEF_IDX && doms[b] != new_idom {
                    doms[b] = new_idom;
                    changed = true;
                }
            }
        }

        // 5. Materialize `ipdom`, sorted child lists, and Euler-tour intervals for O(1) queries.
        let mut ipdom = vec![None; n];
        let mut child_idxs: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut exit_child_idxs = Vec::new();
        for (b, &node) in rpo.iter().enumerate().skip(1) {
            let parent_rpo = doms[b];
            let parent = if parent_rpo == UNDEF_IDX {
                virtual_exit
            } else {
                rpo[parent_rpo]
            };
            if parent == virtual_exit {
                ipdom[node] = None;
                exit_child_idxs.push(node);
            } else {
                ipdom[node] = Some(blocks[parent]);
                child_idxs[parent].push(node);
            }
        }
        exit_child_idxs.sort_unstable();
        for list in &mut child_idxs {
            list.sort_unstable();
        }

        let mut tin = vec![0usize; n];
        let mut tout = vec![0usize; n];
        let mut timer = 0usize;
        let mut euler_stack = Vec::with_capacity(n);
        for &root in &exit_child_idxs {
            timer += 1;
            tin[root] = timer;
            euler_stack.push(DfsFrame {
                node: root,
                next_edge: 0,
            });
            while let Some(frame) = euler_stack.last_mut() {
                let node = frame.node;
                if frame.next_edge < child_idxs[node].len() {
                    let ch = child_idxs[node][frame.next_edge];
                    frame.next_edge += 1;
                    timer += 1;
                    tin[ch] = timer;
                    euler_stack.push(DfsFrame {
                        node: ch,
                        next_edge: 0,
                    });
                } else {
                    timer += 1;
                    tout[node] = timer;
                    let _popped = euler_stack.pop();
                }
            }
        }

        let children = child_idxs
            .into_iter()
            .map(|list| list.into_iter().map(|i| blocks[i]).collect())
            .collect();
        let exit_children = exit_child_idxs.into_iter().map(|i| blocks[i]).collect();

        Self {
            blocks,
            block_idx,
            ipdom,
            children,
            exit_children,
            synthetic_exits,
            tin,
            tout,
        }
    }

    /// Return all blocks in the tree, sorted ascending by [`BlockId`].
    #[must_use]
    pub fn blocks(&self) -> &[BlockId] {
        &self.blocks
    }

    /// Return the number of blocks in the tree.
    #[must_use]
    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    /// Return `true` if the tree contains no blocks.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Return `true` if `bb` is present in the tree.
    #[must_use]
    pub fn contains(&self, bb: BlockId) -> bool {
        self.block_idx.contains_key(&bb)
    }

    /// Return the immediate post-dominator of `bb`, or `None` if it is the virtual exit (or `bb`
    /// is absent from the tree).
    #[must_use]
    pub fn ipdom(&self, bb: BlockId) -> Option<BlockId> {
        let &idx = self.block_idx.get(&bb)?;
        self.ipdom[idx]
    }

    /// Return the sorted immediate post-dominator tree children of `bb`.
    #[must_use]
    pub fn children(&self, bb: BlockId) -> &[BlockId] {
        match self.block_idx.get(&bb) {
            Some(&idx) => &self.children[idx],
            None => &[],
        }
    }

    /// Return the sorted blocks whose immediate post-dominator is the virtual exit.
    #[must_use]
    pub fn exit_children(&self) -> &[BlockId] {
        &self.exit_children
    }

    /// Return the sorted canonical representatives of non-returning / infinite-loop sink SCCs
    /// that were synthetically anchored to the virtual exit.
    #[must_use]
    pub fn synthetic_exits(&self) -> &[BlockId] {
        &self.synthetic_exits
    }

    /// Return `true` if `dom` post-dominates `bb` (reflexive: `post_dominates(b, b)` is `true`
    /// when `b` is in the tree).
    #[must_use]
    pub fn post_dominates(&self, dom: BlockId, bb: BlockId) -> bool {
        let (Some(&d), Some(&b)) = (self.block_idx.get(&dom), self.block_idx.get(&bb)) else {
            return false;
        };
        self.tin[d] != 0 && self.tin[d] <= self.tin[b] && self.tout[b] <= self.tout[d]
    }

    /// Return `true` if `dom` strictly post-dominates `bb` (`dom != bb`).
    #[must_use]
    pub fn strictly_post_dominates(&self, dom: BlockId, bb: BlockId) -> bool {
        dom != bb && self.post_dominates(dom, bb)
    }

    /// Return all post-dominators of `bb` from `bb` itself up toward the virtual exit.
    #[must_use]
    pub fn post_dominators_of(&self, bb: BlockId) -> Vec<BlockId> {
        let Some(&start) = self.block_idx.get(&bb) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        let mut cur = Some(self.blocks[start]);
        let limit = self.blocks.len();
        while let Some(node) = cur
            && out.len() < limit
        {
            out.push(node);
            cur = self.ipdom(node);
        }
        out
    }
}

fn chk_intersect(doms: &[usize], mut b1: usize, mut b2: usize) -> usize {
    while b1 != b2 {
        while b1 > b2 {
            b1 = doms[b1];
        }
        while b2 > b1 {
            b2 = doms[b2];
        }
    }
    b1
}

/// Iterative Kosaraju SCC restricted to blocks with `!can_reach_exit[u]`, returning the sorted
/// minimum node index of every sink SCC (no outgoing edge to a different SCC).
fn find_nonreturning_sink_scc_reps(
    succs: &[Vec<usize>],
    preds: &[Vec<usize>],
    can_reach_exit: &[bool],
) -> Vec<usize> {
    let n = succs.len();
    let mut visited = vec![false; n];
    let mut finish = Vec::new();
    let mut stack = Vec::new();

    for start in 0..n {
        if can_reach_exit[start] || visited[start] {
            continue;
        }
        visited[start] = true;
        stack.push(DfsFrame {
            node: start,
            next_edge: 0,
        });
        while let Some(frame) = stack.last_mut() {
            let u = frame.node;
            if frame.next_edge < succs[u].len() {
                let v = succs[u][frame.next_edge];
                frame.next_edge += 1;
                if !can_reach_exit[v] && !visited[v] {
                    visited[v] = true;
                    stack.push(DfsFrame {
                        node: v,
                        next_edge: 0,
                    });
                }
            } else {
                let _popped = stack.pop();
                finish.push(u);
            }
        }
    }

    let mut comp = vec![UNDEF_IDX; n];
    let mut comp_min = Vec::new();
    let mut work = Vec::new();
    for &start in finish.iter().rev() {
        if comp[start] != UNDEF_IDX {
            continue;
        }
        let cid = comp_min.len();
        let mut min_node = start;
        comp[start] = cid;
        work.push(start);
        while let Some(v) = work.pop() {
            if v < min_node {
                min_node = v;
            }
            for &u in &preds[v] {
                if !can_reach_exit[u] && comp[u] == UNDEF_IDX {
                    comp[u] = cid;
                    work.push(u);
                }
            }
        }
        comp_min.push(min_node);
    }

    let mut has_out = vec![false; comp_min.len()];
    for u in 0..n {
        let cu = comp[u];
        if cu == UNDEF_IDX {
            continue;
        }
        for &v in &succs[u] {
            let cv = comp[v];
            if cv != UNDEF_IDX && cv != cu {
                has_out[cu] = true;
                break;
            }
        }
    }

    let mut reps: Vec<usize> = comp_min
        .into_iter()
        .enumerate()
        .filter_map(|(cid, rep)| (!has_out[cid]).then_some(rep))
        .collect();
    reps.sort_unstable();
    reps
}

/// Deterministic Control Dependence Graph (CDG) over a function's basic blocks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ControlDepGraph {
    edges: Vec<ControlDepEdge>,
    by_guard: FastMap<BlockId, Vec<ControlDepEdge>>,
    by_dependent: FastMap<BlockId, Vec<ControlDepEdge>>,
}

impl ControlDepGraph {
    /// Compute the CDG for `func` (building its [`PostDomTree`] internally).
    #[must_use]
    pub fn compute(func: &MidFunc) -> Self {
        let cfg = collect_mid_cfg(func);
        let pdom = PostDomTree::from_cfg(&cfg.blocks, &cfg.edges);
        Self::from_cfg_with_postdom(&cfg.edges, &pdom)
    }

    /// Compute the CDG for `func` reusing a precomputed [`PostDomTree`].
    #[must_use]
    pub fn from_postdom(func: &MidFunc, postdom: &PostDomTree) -> Self {
        let cfg = collect_mid_cfg(func);
        Self::from_cfg_with_postdom(&cfg.edges, postdom)
    }

    /// Compute the CDG from an explicit block slice and CFG edge list.
    #[must_use]
    pub fn from_cfg(blocks: &[BlockId], edges: &[CfgEdge]) -> Self {
        let pdom = PostDomTree::from_cfg(blocks, edges);
        Self::from_cfg_with_postdom(edges, &pdom)
    }

    /// Compute the CDG from labeled CFG edges and a precomputed [`PostDomTree`].
    #[must_use]
    pub fn from_cfg_with_postdom(cfg_edges: &[CfgEdge], postdom: &PostDomTree) -> Self {
        // Track distinct real successors per source block so unconditional single-successor blocks
        // (including synthetic-exit anchors of unconditional infinite loops) never act as guards.
        let mut succ_sets: FastMap<BlockId, FastSet<BlockId>> = new_fast_map();
        for e in cfg_edges {
            if postdom.contains(e.src) && postdom.contains(e.dst) {
                let _ins = succ_sets
                    .entry(e.src)
                    .or_insert_with(new_fast_set)
                    .insert(e.dst);
            }
        }

        let step_limit = postdom.len().saturating_add(1);
        let mut edges = Vec::new();
        for e in cfg_edges {
            if !postdom.contains(e.src) || !postdom.contains(e.dst) {
                continue;
            }
            if succ_sets.get(&e.src).map_or(0, FastSet::len) < 2 {
                continue;
            }
            if postdom.strictly_post_dominates(e.dst, e.src) {
                continue;
            }
            let stop = postdom.ipdom(e.src);
            let mut runner = Some(e.dst);
            let mut steps = 0usize;
            while runner != stop && steps < step_limit {
                let Some(cur) = runner else {
                    break;
                };
                steps += 1;
                edges.push(ControlDepEdge {
                    guard: e.src,
                    dependent: cur,
                    kind: e.kind,
                });
                runner = postdom.ipdom(cur);
            }
        }
        edges.sort();
        edges.dedup();

        let mut by_guard: FastMap<BlockId, Vec<ControlDepEdge>> = new_fast_map();
        let mut by_dependent: FastMap<BlockId, Vec<ControlDepEdge>> = new_fast_map();
        for &edge in &edges {
            by_guard.entry(edge.guard).or_default().push(edge);
            by_dependent.entry(edge.dependent).or_default().push(edge);
        }

        Self {
            edges,
            by_guard,
            by_dependent,
        }
    }

    /// Return all CDG edges sorted deterministically by `(guard, dependent, kind)`.
    #[must_use]
    pub fn edges(&self) -> &[ControlDepEdge] {
        &self.edges
    }

    /// Return all outgoing CDG edges from `guard`, sorted deterministically.
    #[must_use]
    pub fn dependents_of(&self, guard: BlockId) -> &[ControlDepEdge] {
        self.by_guard.get(&guard).map_or(&[], Vec::as_slice)
    }

    /// Return all incoming CDG edges targeting `dependent`, sorted deterministically.
    #[must_use]
    pub fn guards_of(&self, dependent: BlockId) -> &[ControlDepEdge] {
        self.by_dependent.get(&dependent).map_or(&[], Vec::as_slice)
    }

    /// Return `true` if `dependent` is directly control-dependent on `guard`.
    #[must_use]
    pub fn controls(&self, guard: BlockId, dependent: BlockId) -> bool {
        self.dependents_of(guard)
            .iter()
            .any(|e| e.dependent == dependent)
    }

    /// Return `true` if there is a non-empty directed CDG path from `guard` to `target`.
    #[must_use]
    pub fn transitively_controls(&self, guard: BlockId, target: BlockId) -> bool {
        let first = self.dependents_of(guard);
        if first.is_empty() {
            return false;
        }
        let mut seen: FastSet<BlockId> = new_fast_set();
        let mut queue = VecDeque::new();
        for e in first {
            if e.dependent == target {
                return true;
            }
            if seen.insert(e.dependent) {
                queue.push_back(e.dependent);
            }
        }
        while let Some(cur) = queue.pop_front() {
            for e in self.dependents_of(cur) {
                if e.dependent == target {
                    return true;
                }
                if seen.insert(e.dependent) {
                    queue.push_back(e.dependent);
                }
            }
        }
        false
    }

    /// Return `true` if `target` is NOT transitively control-dependent on `guard`.
    #[must_use]
    pub fn is_unguarded_by(&self, target: BlockId, guard: BlockId) -> bool {
        !self.transitively_controls(guard, target)
    }

    /// Return all blocks reachable from `guard` by one or more CDG edges, sorted ascending.
    #[must_use]
    pub fn transitive_dependents(&self, guard: BlockId) -> Vec<BlockId> {
        let first = self.dependents_of(guard);
        if first.is_empty() {
            return Vec::new();
        }
        let mut seen: FastSet<BlockId> = new_fast_set();
        let mut queue = VecDeque::new();
        for e in first {
            if seen.insert(e.dependent) {
                queue.push_back(e.dependent);
            }
        }
        while let Some(cur) = queue.pop_front() {
            for e in self.dependents_of(cur) {
                if seen.insert(e.dependent) {
                    queue.push_back(e.dependent);
                }
            }
        }
        let mut out: Vec<BlockId> = seen.into_iter().collect();
        out.sort();
        out
    }
}
