//! Iterative dominator tree, dominance frontiers, RPO ordering, loop detection, and pruning.
//!
//! Implements the Cooper-Harvey-Kennedy iterative algorithm using explicit-stack DFS (zero
//! recursion on the CFG so arbitrarily deep functions cannot overflow the host stack).

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{BlockId, FastSet, LocalBitSet, new_fast_set};

use crate::ir::MidFunc;

/// A natural loop identified by a CFG back-edge `latch -> header`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NaturalLoop {
    /// Loop header (dominates every block in `body`).
    pub header: BlockId,
    /// Back-edge source blocks targeting `header`, sorted ascending.
    pub latches: Vec<BlockId>,
    /// All blocks contained in the loop (including `header` and all `latches`).
    pub body: BTreeSet<BlockId>,
}

/// Dominator tree and CFG analysis results computed over reachable blocks of a [`MidFunc`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DomTree {
    /// Reachable blocks in reverse post-order (index `0` is `entry`).
    pub rpo: Vec<BlockId>,
    /// Mapping from reachable [`BlockId`] to its RPO index (`0..rpo.len()`).
    pub rpo_num: BTreeMap<BlockId, usize>,
    /// Immediate dominator of each reachable block (`entry` maps to itself).
    pub idom: BTreeMap<BlockId, BlockId>,
    /// Dominator tree children sorted deterministically by ascending [`BlockId`].
    pub children: BTreeMap<BlockId, Vec<BlockId>>,
    /// Dominance frontier of each reachable block (sorted via `BTreeSet`).
    pub frontiers: BTreeMap<BlockId, BTreeSet<BlockId>>,
    /// Reachable-only deduplicated predecessors of each reachable block.
    pub preds: BTreeMap<BlockId, Vec<BlockId>>,
    /// Reachable-only deduplicated successors of each reachable block.
    pub succs: BTreeMap<BlockId, Vec<BlockId>>,
}

impl DomTree {
    /// Compute RPO, immediate dominators, children, and dominance frontiers for `func`.
    ///
    /// Returns an empty [`DomTree`] if `func.entry` is missing from `func.blocks`.
    #[must_use]
    pub fn compute(func: &MidFunc) -> Self {
        let Some(_) = func.blocks.get(&func.entry) else {
            return Self {
                rpo: Vec::new(),
                rpo_num: BTreeMap::new(),
                idom: BTreeMap::new(),
                children: BTreeMap::new(),
                frontiers: BTreeMap::new(),
                preds: BTreeMap::new(),
                succs: BTreeMap::new(),
            };
        };

        // Explicit-stack iterative post-order DFS for deterministic RPO.
        let mut visited: FastSet<BlockId> = new_fast_set();
        let mut postorder: Vec<BlockId> = Vec::with_capacity(func.blocks.len());
        let mut stack: Vec<(BlockId, usize, Vec<BlockId>)> = Vec::new();
        let entry_succs = existing_succs(func, func.entry);
        let _ins = visited.insert(func.entry);
        stack.push((func.entry, 0, entry_succs));

        while let Some((bb, next_idx, succ_list)) = stack.last_mut() {
            if *next_idx < succ_list.len() {
                let s = succ_list[*next_idx];
                *next_idx += 1;
                if visited.insert(s) {
                    let s_succs = existing_succs(func, s);
                    stack.push((s, 0, s_succs));
                }
            } else {
                let finished = *bb;
                let _popped = stack.pop();
                postorder.push(finished);
            }
        }

        let rpo: Vec<BlockId> = postorder.into_iter().rev().collect();
        let n = rpo.len();
        let mut rpo_num = BTreeMap::new();
        for (idx, &bb) in rpo.iter().enumerate() {
            let _prev = rpo_num.insert(bb, idx);
        }

        let mut preds_idx: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut succs_idx: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (u, &bb) in rpo.iter().enumerate() {
            let mut s_set = LocalBitSet::new();
            for s in existing_succs(func, bb) {
                if let Some(&v) = rpo_num.get(&s) {
                    let _ins = s_set.insert(v);
                }
            }
            for v in s_set.iter() {
                succs_idx[u].push(v);
                preds_idx[v].push(u);
            }
        }

        // Cooper-Harvey-Kennedy iterative dominators over RPO indices (0 = entry).
        let undef = usize::MAX;
        let mut doms = vec![undef; n];
        doms[0] = 0;

        let intersect = |doms: &[usize], mut b1: usize, mut b2: usize| -> usize {
            while b1 != b2 {
                while b1 > b2 {
                    b1 = doms[b1];
                }
                while b2 > b1 {
                    b2 = doms[b2];
                }
            }
            b1
        };

        let mut changed = true;
        while changed {
            changed = false;
            for b in 1..n {
                let mut new_idom = undef;
                for &p in &preds_idx[b] {
                    if doms[p] != undef {
                        new_idom = if new_idom == undef {
                            p
                        } else {
                            intersect(&doms, p, new_idom)
                        };
                    }
                }
                if new_idom != undef && doms[b] != new_idom {
                    doms[b] = new_idom;
                    changed = true;
                }
            }
        }

        let mut idom = BTreeMap::new();
        let mut children: BTreeMap<BlockId, Vec<BlockId>> = BTreeMap::new();
        let mut frontiers: BTreeMap<BlockId, BTreeSet<BlockId>> = BTreeMap::new();
        for &bb in &rpo {
            children.insert(bb, Vec::new());
            frontiers.insert(bb, BTreeSet::new());
        }
        for b in 0..n {
            let bb = rpo[b];
            let parent = rpo[doms[b]];
            idom.insert(bb, parent);
            if b != 0
                && let Some(list) = children.get_mut(&parent)
            {
                list.push(bb);
            }
        }
        for list in children.values_mut() {
            list.sort();
        }

        // Dominance frontiers (Cooper-Harvey-Kennedy §5).
        for b in 0..n {
            if preds_idx[b].len() < 2 {
                continue;
            }
            let bb = rpo[b];
            let stop = doms[b];
            for &p in &preds_idx[b] {
                let mut runner = p;
                while runner != stop {
                    if let Some(df) = frontiers.get_mut(&rpo[runner]) {
                        let _ins = df.insert(bb);
                    }
                    let next = doms[runner];
                    if next == runner || next == undef {
                        break;
                    }
                    runner = next;
                }
            }
        }

        let mut preds = BTreeMap::new();
        let mut succs = BTreeMap::new();
        for (i, &bb) in rpo.iter().enumerate() {
            let mut p_vec: Vec<BlockId> = preds_idx[i].iter().map(|&j| rpo[j]).collect();
            p_vec.sort();
            let mut s_vec: Vec<BlockId> = succs_idx[i].iter().map(|&j| rpo[j]).collect();
            s_vec.sort();
            preds.insert(bb, p_vec);
            succs.insert(bb, s_vec);
        }

        Self {
            rpo,
            rpo_num,
            idom,
            children,
            frontiers,
            preds,
            succs,
        }
    }

    /// Return `true` if `a` dominates `b` (including `a == b` when reachable).
    #[must_use]
    pub fn dominates(&self, a: BlockId, mut b: BlockId) -> bool {
        if !self.idom.contains_key(&a) || !self.idom.contains_key(&b) {
            return false;
        }
        loop {
            if a == b {
                return true;
            }
            let Some(&parent) = self.idom.get(&b) else {
                return false;
            };
            if parent == b {
                return false;
            }
            b = parent;
        }
    }

    /// Return `true` if `a` strictly dominates `b` (`a != b` and `a` dominates `b`).
    #[must_use]
    pub fn strictly_dominates(&self, a: BlockId, b: BlockId) -> bool {
        a != b && self.dominates(a, b)
    }

    /// Return `true` if `bb` is reachable from entry.
    #[must_use]
    pub fn is_reachable(&self, bb: BlockId) -> bool {
        self.rpo_num.contains_key(&bb)
    }

    /// Compute all natural loops via CFG back-edges, merged by header and sorted by header ID.
    #[must_use]
    pub fn natural_loops(&self) -> Vec<NaturalLoop> {
        let mut by_header: BTreeMap<BlockId, (BTreeSet<BlockId>, BTreeSet<BlockId>)> =
            BTreeMap::new();
        for (&u, s_list) in &self.succs {
            for &v in s_list {
                if self.dominates(v, u) {
                    let entry = by_header
                        .entry(v)
                        .or_insert_with(|| (BTreeSet::new(), BTreeSet::new()));
                    let _ins_l = entry.0.insert(u);
                    let _ins_h = entry.1.insert(v);
                    if entry.1.insert(u) {
                        let mut work = vec![u];
                        while let Some(cur) = work.pop() {
                            if let Some(ps) = self.preds.get(&cur) {
                                for &p in ps {
                                    if entry.1.insert(p) {
                                        work.push(p);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        by_header
            .into_iter()
            .map(|(header, (latches, body))| NaturalLoop {
                header,
                latches: latches.into_iter().collect(),
                body,
            })
            .collect()
    }
}

/// Remove all blocks unreachable from `func.entry` and strip their incoming edges from surviving
/// phi and memory-phi nodes. Returns the number of pruned blocks.
pub fn prune_unreachable(func: &mut MidFunc) -> usize {
    let dom = DomTree::compute(func);
    let reachable: FastSet<BlockId> = dom.rpo.into_iter().collect();
    let before = func.blocks.len();
    func.blocks.retain(|bb, _| reachable.contains(bb));
    let removed = before.saturating_sub(func.blocks.len());
    if removed > 0 {
        for block in func.blocks.values_mut() {
            for phi in &mut block.phis {
                phi.incoming.retain(|(pred, _)| reachable.contains(pred));
            }
            if let Some((_, ref mut incoming)) = block.mem_phi {
                incoming.retain(|(pred, _)| reachable.contains(pred));
            }
        }
    }
    removed
}

fn existing_succs(func: &MidFunc, bb: BlockId) -> Vec<BlockId> {
    let Some(block) = func.blocks.get(&bb) else {
        return Vec::new();
    };
    block
        .term
        .successors()
        .into_iter()
        .filter(|s| func.blocks.contains_key(s))
        .collect()
}
