//! SAILR compiler-optimization reversal passes operating on [`CfgMirror`].
//!
//! Each pass targets a concrete optimizing-compiler transform that injects spurious
//! `goto`s into structured control flow, bounded by a strict deterministic node-duplication
//! budget (default `<= 25%` node growth, expressed in basis points):
//!
//! 1. **Cross-jump reversion**: un-merge small shared tail blocks with multiple predecessors.
//! 2. **Eager-return / tail-duplication adjustment**: selectively duplicate tiny `Return`
//!    or epilogue blocks to eliminate shared exit `goto`s.
//! 3. **Switch-lowering recovery**: collapse cascaded `if (x == c)` chains, binary-search
//!    `if (x < mid)` trees, and constant-offset jump tables readable from RO memory in
//!    [`ProgramView`] into unified [`MirrorTerm::Switch`] nodes.
//! 4. **Constant depropagation**: thread/split merge blocks whose incoming `PhiConstHint`
//!    values resolve the merge block's branch predicate statically.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{Address, Endianness, Perms, ProgramView};
use serde::{Deserialize, Serialize};

use crate::mirror::{CfgMirror, CondAtom, CondExpr, JumpTableHint, MirrorTerm, NodeId, VarKey};

/// Hard ceiling on entries read from a single RO jump table.
const MAX_JUMP_TABLE_ENTRIES: u32 = 4_096;

/// Hard ceiling on nodes visited in a single binary-search switch tree.
const MAX_BST_SWITCH_CASES: usize = 256;

/// Configuration for SAILR deoptimization passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeoptConfig {
    /// Maximum allowed node growth in basis points relative to `mirror.original_count()`
    /// (default `2_500` = `25%`).
    pub max_growth_bps: u32,
    /// Minimum absolute extra nodes permitted on tiny CFGs (so a 4-node CFG can clone 1
    /// epilogue block even when 25% rounds down to 1).
    pub min_extra_nodes: usize,
    /// Maximum body ops in a shared tail/epilogue node eligible for cloning.
    pub max_clone_body_ops: usize,
    /// Minimum number of distinct cases required before collapsing an `if` chain into `switch`.
    pub min_switch_cases: usize,
    /// Enable cross-jump reversion.
    pub enable_cross_jump: bool,
    /// Enable eager-return duplication.
    pub enable_eager_return: bool,
    /// Enable switch-lowering recovery (chains, binary search, RO jump tables).
    pub enable_switch_recovery: bool,
    /// Enable constant depropagation threading.
    pub enable_const_deprop: bool,
}

impl Default for DeoptConfig {
    fn default() -> Self {
        Self {
            max_growth_bps: 2_500,
            min_extra_nodes: 2,
            max_clone_body_ops: 6,
            min_switch_cases: 3,
            enable_cross_jump: true,
            enable_eager_return: true,
            enable_switch_recovery: true,
            enable_const_deprop: true,
        }
    }
}

impl DeoptConfig {
    /// Compute the maximum allowed total node count for a mirror starting with `original` nodes.
    #[must_use]
    pub fn max_nodes(&self, original: usize) -> usize {
        let pct_extra = (original.saturating_mul(self.max_growth_bps as usize)) / 10_000;
        let extra = pct_extra.max(self.min_extra_nodes);
        original.saturating_add(extra)
    }

    /// Return how many additional nodes can still be created in `mirror`.
    #[must_use]
    pub fn remaining_budget(&self, mirror: &CfgMirror) -> usize {
        self.max_nodes(mirror.original_count())
            .saturating_sub(mirror.len())
    }
}

/// Summary of deoptimization passes applied to a [`CfgMirror`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeoptReport {
    /// Number of eager-return / epilogue nodes duplicated.
    pub eager_returns_cloned: usize,
    /// Number of cross-jump tail nodes duplicated.
    pub cross_jumps_cloned: usize,
    /// Number of cascaded / binary-search switch chains collapsed.
    pub switches_recovered: usize,
    /// Number of RO jump tables resolved into `Switch` terminators.
    pub jump_tables_resolved: usize,
    /// Number of constant-depropagation edge threadings applied.
    pub const_deprops_applied: usize,
    /// Total new nodes created by cloning.
    pub nodes_cloned: usize,
}

/// A single speculative deoptimization candidate generated for [`crate::structure`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeoptCandidate {
    /// Duplicate a small shared `Return` block `target` into one or more predecessors.
    EagerReturn {
        /// Shared return node.
        target: NodeId,
    },
    /// Duplicate a small shared non-return tail block `target` into its predecessors.
    CrossJump {
        /// Shared tail node.
        target: NodeId,
    },
    /// Collapse a cascaded or binary-search `if` chain starting at `root` into a `Switch`.
    SwitchChain {
        /// Entry node of the branch cascade.
        root: NodeId,
    },
    /// Resolve an `Indirect` jump table at `node` from `ProgramView` RO memory.
    JumpTable {
        /// Node ending in an `Indirect` jump with a [`JumpTableHint`].
        node: NodeId,
    },
    /// Thread predecessor edge `pred -> merge` past a branch resolved by `PhiConstHint`.
    ConstDeprop {
        /// Predecessor supplying a known constant.
        pred: NodeId,
        /// Merge node whose branch depends on the phi variable.
        merge: NodeId,
        /// Resolved destination after evaluating `merge`'s branch on the constant.
        resolved: NodeId,
    },
}

/// Run all enabled deoptimization passes directly (in deterministic order) within `config`
/// budgets, returning a [`DeoptReport`].
pub fn run_deopt_passes(
    mirror: &mut CfgMirror,
    view: Option<&ProgramView>,
    config: &DeoptConfig,
) -> DeoptReport {
    let mut report = DeoptReport::default();

    if config.enable_switch_recovery {
        if let Some(pv) = view {
            report.jump_tables_resolved += recover_jump_tables(mirror, pv);
        }
        report.switches_recovered += recover_switch_chains(mirror, config);
        report.switches_recovered += recover_bst_switches(mirror, config);
    }

    if config.enable_const_deprop {
        report.const_deprops_applied += run_const_depropagation(mirror, config);
    }

    if config.enable_eager_return {
        let cloned = duplicate_eager_returns(mirror, config);
        report.eager_returns_cloned += cloned;
        report.nodes_cloned += cloned;
    }

    if config.enable_cross_jump {
        let cloned = revert_cross_jumps(mirror, config);
        report.cross_jumps_cloned += cloned;
        report.nodes_cloned += cloned;
    }

    let _removed = mirror.prune_unreachable();
    report
}

/// Enumerate candidate deoptimization transforms on `mirror` for speculate-validate-rollback.
#[must_use]
pub fn enumerate_candidates(
    mirror: &CfgMirror,
    view: Option<&ProgramView>,
    config: &DeoptConfig,
) -> Vec<DeoptCandidate> {
    let mut out = Vec::new();
    let preds = mirror.predecessors();
    let budget = config.remaining_budget(mirror);

    if config.enable_switch_recovery {
        if view.is_some() {
            for (&id, node) in &mirror.nodes {
                if matches!(
                    node.term,
                    MirrorTerm::Indirect {
                        jump_table: Some(_),
                        ..
                    }
                ) {
                    out.push(DeoptCandidate::JumpTable { node: id });
                }
            }
        }
        for &id in mirror.nodes.keys() {
            if detect_eq_switch_chain(mirror, &preds, id, config.min_switch_cases).is_some()
                || detect_bst_switch(mirror, &preds, id, config.min_switch_cases).is_some()
            {
                out.push(DeoptCandidate::SwitchChain { root: id });
            }
        }
    }

    if config.enable_const_deprop {
        for (&merge_id, node) in &mirror.nodes {
            if let MirrorTerm::Branch {
                cond,
                then_bb,
                else_bb,
            } = &node.term
            {
                for hint in &node.phi_consts {
                    for (&pred, &val) in &hint.incoming {
                        if let Some(dir) = eval_cond_with_const(cond, hint.var, val) {
                            let resolved = if dir { *then_bb } else { *else_bb };
                            if resolved != merge_id
                                && (node.body_ops == 0
                                    || (node.body_ops <= config.max_clone_body_ops && budget > 0))
                            {
                                out.push(DeoptCandidate::ConstDeprop {
                                    pred,
                                    merge: merge_id,
                                    resolved,
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    if config.enable_eager_return && budget > 0 {
        for (&id, node) in &mirror.nodes {
            if id == mirror.entry {
                continue;
            }
            if matches!(node.term, MirrorTerm::Return) && node.body_ops <= config.max_clone_body_ops
            {
                let pcount = preds.get(&id).map_or(0, BTreeSet::len);
                if pcount >= 2 && pcount - 1 <= budget {
                    out.push(DeoptCandidate::EagerReturn { target: id });
                }
            }
        }
    }

    if config.enable_cross_jump && budget > 0 {
        for (&id, node) in &mirror.nodes {
            if id == mirror.entry || matches!(node.term, MirrorTerm::Return) {
                continue;
            }
            let is_small_tail = node.body_ops <= config.max_clone_body_ops
                && matches!(node.term, MirrorTerm::Jump(_) | MirrorTerm::Trap(_));
            if is_small_tail {
                let pset = preds.get(&id);
                let pcount = pset.map_or(0, BTreeSet::len);
                if pcount >= 2 && pcount - 1 <= budget {
                    // Never duplicate a self-loop header here.
                    let is_self_loop = matches!(node.term, MirrorTerm::Jump(t) if t == id);
                    if !is_self_loop {
                        out.push(DeoptCandidate::CrossJump { target: id });
                    }
                }
            }
        }
    }

    out
}

/// Apply a single [`DeoptCandidate`] to `mirror`. Returns `true` if `mirror` was modified.
pub fn apply_candidate(
    mirror: &mut CfgMirror,
    candidate: &DeoptCandidate,
    view: Option<&ProgramView>,
    config: &DeoptConfig,
) -> bool {
    let changed = match candidate {
        DeoptCandidate::EagerReturn { target } => clone_shared_node(mirror, *target, config) > 0,
        DeoptCandidate::CrossJump { target } => clone_shared_node(mirror, *target, config) > 0,
        DeoptCandidate::SwitchChain { root } => {
            let preds = mirror.predecessors();
            if let Some(plan) =
                detect_eq_switch_chain(mirror, &preds, *root, config.min_switch_cases)
            {
                commit_switch_plan(mirror, *root, plan)
            } else if let Some(plan) =
                detect_bst_switch(mirror, &preds, *root, config.min_switch_cases)
            {
                commit_switch_plan(mirror, *root, plan)
            } else {
                false
            }
        }
        DeoptCandidate::JumpTable { node } => match view {
            Some(pv) => recover_single_jump_table(mirror, *node, pv),
            None => false,
        },
        DeoptCandidate::ConstDeprop {
            pred,
            merge,
            resolved,
        } => apply_const_deprop(mirror, *pred, *merge, *resolved, config),
    };
    if changed {
        let _removed = mirror.prune_unreachable();
    }
    changed
}

/// Duplicate small shared `Return` blocks into each extra predecessor within budget.
pub fn duplicate_eager_returns(mirror: &mut CfgMirror, config: &DeoptConfig) -> usize {
    let ids: Vec<NodeId> = mirror.nodes.keys().copied().collect();
    let mut total = 0usize;
    for id in ids {
        if id == mirror.entry {
            continue;
        }
        let eligible = mirror.get(id).is_some_and(|n| {
            matches!(n.term, MirrorTerm::Return) && n.body_ops <= config.max_clone_body_ops
        });
        if eligible {
            total += clone_shared_node(mirror, id, config);
        }
    }
    total
}

/// Revert cross-jumping by duplicating small shared tail blocks (`Jump`/`Trap`) whose
/// predecessors have distinct control origins (not self-loops or loop headers).
pub fn revert_cross_jumps(mirror: &mut CfgMirror, config: &DeoptConfig) -> usize {
    let loops = mirror.natural_loops();
    let ids: Vec<NodeId> = mirror.nodes.keys().copied().collect();
    let mut total = 0usize;
    for id in ids {
        if id == mirror.entry || loops.contains_key(&id) {
            continue;
        }
        let eligible = mirror.get(id).is_some_and(|n| {
            n.body_ops <= config.max_clone_body_ops
                && matches!(n.term, MirrorTerm::Jump(t) if t != id)
        });
        if eligible {
            // Only un-merge when duplicating does not create a trivial jump chain over a
            // simple two-arm diamond whose predecessors are single-exit `Jump` blocks
            // already targeting the exact same merge (unless the tail itself has ops).
            let has_ops = mirror.get(id).is_some_and(|n| n.body_ops > 0);
            if has_ops {
                total += clone_shared_node(mirror, id, config);
            }
        }
    }
    total
}

fn clone_shared_node(mirror: &mut CfgMirror, target: NodeId, config: &DeoptConfig) -> usize {
    let preds: Vec<NodeId> = mirror
        .predecessors()
        .remove(&target)
        .map_or_else(Vec::new, |s| s.into_iter().collect());
    if preds.len() < 2 {
        return 0;
    }
    let needed = preds.len() - 1;
    if needed > config.remaining_budget(mirror) {
        return 0;
    }
    let mut cloned = 0usize;
    // Keep the original node for the first predecessor; clone for each subsequent predecessor.
    for &pred in preds.iter().skip(1) {
        if let Some(copy_id) = mirror.clone_node(target) {
            let _edges = mirror.redirect_edge(pred, target, copy_id);
            cloned += 1;
        }
    }
    cloned
}

struct SwitchPlan {
    selector: CondAtom,
    var: VarKey,
    cases: BTreeMap<u128, NodeId>,
    default: Option<NodeId>,
    consumed: BTreeSet<NodeId>,
}

fn commit_switch_plan(mirror: &mut CfgMirror, root: NodeId, plan: SwitchPlan) -> bool {
    let Some(root_node) = mirror.get_mut(root) else {
        return false;
    };
    root_node.term = MirrorTerm::Switch {
        selector: plan.selector,
        var: Some(plan.var),
        cases: plan.cases,
        default: plan.default,
    };
    root_node.is_pure_cond = false;
    for node_id in plan.consumed {
        if node_id != root {
            let _removed = mirror.remove_node(node_id);
        }
    }
    true
}

/// Collapse cascaded `if (x == c1) ... else if (x == c2) ...` (and inverted `!=`) chains.
pub fn recover_switch_chains(mirror: &mut CfgMirror, config: &DeoptConfig) -> usize {
    let mut recovered = 0usize;
    let mut changed = true;
    while changed {
        changed = false;
        let preds = mirror.predecessors();
        let ids: Vec<NodeId> = mirror.nodes.keys().copied().collect();
        for id in ids {
            if !mirror.nodes.contains_key(&id) {
                continue;
            }
            if let Some(plan) = detect_eq_switch_chain(mirror, &preds, id, config.min_switch_cases)
                && commit_switch_plan(mirror, id, plan)
            {
                recovered += 1;
                changed = true;
                break;
            }
        }
    }
    recovered
}

fn extract_eq_branch(term: &MirrorTerm) -> Option<(VarKey, u128, NodeId, NodeId)> {
    let MirrorTerm::Branch {
        cond,
        then_bb,
        else_bb,
    } = term
    else {
        return None;
    };
    if let Some((var, val)) = cond.as_eq_const() {
        Some((var, val, *then_bb, *else_bb))
    } else if let Some((var, val)) = cond.as_ne_const() {
        Some((var, val, *else_bb, *then_bb))
    } else {
        None
    }
}

fn detect_eq_switch_chain(
    mirror: &CfgMirror,
    preds: &BTreeMap<NodeId, BTreeSet<NodeId>>,
    root: NodeId,
    min_cases: usize,
) -> Option<SwitchPlan> {
    let root_node = mirror.get(root)?;
    let (var, first_val, first_case, mut cur_next) = extract_eq_branch(&root_node.term)?;
    let mut cases = BTreeMap::new();
    cases.insert(first_val, first_case);
    let mut consumed = BTreeSet::new();
    consumed.insert(root);

    while cases.len() < MAX_BST_SWITCH_CASES {
        if consumed.contains(&cur_next) {
            break;
        }
        let Some(next_node) = mirror.get(cur_next) else {
            break;
        };
        if !next_node.is_pure_cond {
            break;
        }
        let pcount = preds.get(&cur_next).map_or(0, BTreeSet::len);
        if pcount != 1 {
            break;
        }
        let Some((nvar, nval, ncase, nelse)) = extract_eq_branch(&next_node.term) else {
            break;
        };
        if nvar != var || cases.contains_key(&nval) {
            break;
        }
        cases.insert(nval, ncase);
        consumed.insert(cur_next);
        cur_next = nelse;
    }

    if cases.len() >= min_cases {
        Some(SwitchPlan {
            selector: CondAtom(var.0),
            var,
            cases,
            default: Some(cur_next),
            consumed,
        })
    } else {
        None
    }
}

/// Collapse binary-search `if (x < mid)` / `if (x == c)` trees into `Switch` nodes.
pub fn recover_bst_switches(mirror: &mut CfgMirror, config: &DeoptConfig) -> usize {
    let mut recovered = 0usize;
    let mut changed = true;
    while changed {
        changed = false;
        let preds = mirror.predecessors();
        let ids: Vec<NodeId> = mirror.nodes.keys().copied().collect();
        for id in ids {
            if !mirror.nodes.contains_key(&id) {
                continue;
            }
            if let Some(plan) = detect_bst_switch(mirror, &preds, id, config.min_switch_cases)
                && commit_switch_plan(mirror, id, plan)
            {
                recovered += 1;
                changed = true;
                break;
            }
        }
    }
    recovered
}

fn detect_bst_switch(
    mirror: &CfgMirror,
    preds: &BTreeMap<NodeId, BTreeSet<NodeId>>,
    root: NodeId,
    min_cases: usize,
) -> Option<SwitchPlan> {
    let root_node = mirror.get(root)?;
    let (var, mut signed_opt) = match &root_node.term {
        MirrorTerm::Branch { cond, .. } => {
            if let Some((v, _, s)) = cond.as_lt_const() {
                (v, Some(s))
            } else if let Some((v, _, s)) = cond.as_ge_const() {
                (v, Some(s))
            } else if let Some((v, _, _, _)) = extract_eq_branch(&root_node.term) {
                (v, None)
            } else {
                return None;
            }
        }
        _ => return None,
    };

    let mut cases: BTreeMap<u128, NodeId> = BTreeMap::new();
    let mut default_target: Option<NodeId> = None;
    let mut consumed = BTreeSet::new();
    let mut stack = vec![root];

    while let Some(nid) = stack.pop() {
        if !consumed.insert(nid) {
            continue;
        }
        let node = mirror.get(nid)?;
        if nid != root {
            let pcount = preds.get(&nid).map_or(0, BTreeSet::len);
            if pcount != 1 || !node.is_pure_cond {
                consumed.remove(&nid);
                match default_target {
                    None => default_target = Some(nid),
                    Some(prev) if prev == nid => {}
                    Some(_) => return None,
                }
                continue;
            }
        }
        match &node.term {
            MirrorTerm::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                if let Some((v, _, s)) = cond.as_lt_const()
                    && v == var
                    && signed_opt.is_none_or(|prev| prev == s)
                {
                    signed_opt = Some(s);
                    stack.push(*then_bb);
                    stack.push(*else_bb);
                } else if let Some((v, _, s)) = cond.as_ge_const()
                    && v == var
                    && signed_opt.is_none_or(|prev| prev == s)
                {
                    signed_opt = Some(s);
                    stack.push(*else_bb);
                    stack.push(*then_bb);
                } else if let Some((v, val, case_bb, miss_bb)) = extract_eq_branch(&node.term)
                    && v == var
                {
                    if cases.len() >= MAX_BST_SWITCH_CASES || cases.contains_key(&val) {
                        return None;
                    }
                    cases.insert(val, case_bb);
                    if is_single_pred_pure_bst(mirror, preds, miss_bb, var, signed_opt) {
                        stack.push(miss_bb);
                    } else {
                        match default_target {
                            None => default_target = Some(miss_bb),
                            Some(prev) if prev == miss_bb => {}
                            Some(_) => return None,
                        }
                    }
                } else if nid == root {
                    return None;
                } else {
                    consumed.remove(&nid);
                    match default_target {
                        None => default_target = Some(nid),
                        Some(prev) if prev == nid => {}
                        Some(_) => return None,
                    }
                }
            }
            _ => {
                consumed.remove(&nid);
                match default_target {
                    None => default_target = Some(nid),
                    Some(prev) if prev == nid => {}
                    Some(_) => return None,
                }
            }
        }
    }

    if cases.len() >= min_cases && signed_opt.is_some() {
        Some(SwitchPlan {
            selector: CondAtom(var.0),
            var,
            cases,
            default: default_target,
            consumed,
        })
    } else {
        None
    }
}

fn is_single_pred_pure_bst(
    mirror: &CfgMirror,
    preds: &BTreeMap<NodeId, BTreeSet<NodeId>>,
    nid: NodeId,
    var: VarKey,
    signed: Option<bool>,
) -> bool {
    if preds.get(&nid).map_or(0, BTreeSet::len) != 1 {
        return false;
    }
    let Some(node) = mirror.get(nid) else {
        return false;
    };
    if !node.is_pure_cond {
        return false;
    }
    match &node.term {
        MirrorTerm::Branch { cond, .. } => {
            cond.as_lt_const()
                .is_some_and(|(v, _, s)| v == var && signed.is_none_or(|p| p == s))
                || cond
                    .as_ge_const()
                    .is_some_and(|(v, _, s)| v == var && signed.is_none_or(|p| p == s))
                || cond.as_eq_const().is_some_and(|(v, _)| v == var)
                || cond.as_ne_const().is_some_and(|(v, _)| v == var)
        }
        _ => false,
    }
}

/// Resolve all annotated RO jump tables from `view` into [`MirrorTerm::Switch`] nodes.
pub fn recover_jump_tables(mirror: &mut CfgMirror, view: &ProgramView) -> usize {
    let ids: Vec<NodeId> = mirror.nodes.keys().copied().collect();
    let mut resolved = 0usize;
    for id in ids {
        if recover_single_jump_table(mirror, id, view) {
            resolved += 1;
        }
    }
    resolved
}

fn recover_single_jump_table(mirror: &mut CfgMirror, node_id: NodeId, view: &ProgramView) -> bool {
    let hint = match mirror.get(node_id) {
        Some(n) => match &n.term {
            MirrorTerm::Indirect {
                jump_table: Some(h),
                ..
            } => h.clone(),
            _ => return false,
        },
        None => return false,
    };
    let Some(cases) = read_jump_table_entries(mirror, &hint, view) else {
        return false;
    };
    if cases.is_empty() {
        return false;
    }
    if let Some(node) = mirror.get_mut(node_id) {
        node.term = MirrorTerm::Switch {
            selector: hint.selector,
            var: Some(VarKey(hint.selector.0)),
            cases,
            default: hint.default_target,
        };
        true
    } else {
        false
    }
}

/// Read jump-table targets from a read-only segment in `view`, stopping at the first
/// invalid/unmapped entry or `hint.max_entries`.
#[must_use]
pub fn read_jump_table_entries(
    mirror: &CfgMirror,
    hint: &JumpTableHint,
    view: &ProgramView,
) -> Option<BTreeMap<u128, NodeId>> {
    if !matches!(hint.entry_size, 1 | 2 | 4 | 8) {
        return None;
    }
    let seg = view.segment_at(hint.table_addr)?;
    // Only trust read-only, non-writable jump tables.
    if !seg.perms.contains(Perms::READ) || seg.perms.contains(Perms::WRITE) {
        return None;
    }
    let endian = view
        .space(hint.table_addr.space)
        .map_or(view.endian(), |s| s.endianness());
    let count = hint.max_entries.min(MAX_JUMP_TABLE_ENTRIES);
    let stride = u64::from(hint.entry_size);
    let mut cases = BTreeMap::new();

    for idx in 0..count {
        let Some(entry_off) = hint.table_addr.offset.checked_add(u64::from(idx) * stride) else {
            break;
        };
        let addr = Address::new(hint.table_addr.space, entry_off);
        let Ok(bytes) = view.read_bytes(addr, usize::from(hint.entry_size)) else {
            break;
        };
        let target_off = decode_table_target(&bytes, endian, hint.base_addr, hint.signed_entries)?;
        let target_addr = Address::new(mirror.entry_addr.space, target_off);
        let Some(&target_node) = mirror.addr_to_node.get(&target_addr) else {
            break;
        };
        cases.insert(u128::from(idx), target_node);
    }
    if cases.is_empty() { None } else { Some(cases) }
}

fn decode_table_target(
    bytes: &[u8],
    endian: Endianness,
    base_addr: u64,
    signed: bool,
) -> Option<u64> {
    let raw: i128 = match bytes.len() {
        1 => {
            if signed {
                i128::from(bytes[0] as i8)
            } else {
                i128::from(bytes[0])
            }
        }
        2 => {
            let v = endian.read_u16([bytes[0], bytes[1]]);
            if signed {
                i128::from(v as i16)
            } else {
                i128::from(v)
            }
        }
        4 => {
            let v = endian.read_u32([bytes[0], bytes[1], bytes[2], bytes[3]]);
            if signed {
                i128::from(v as i32)
            } else {
                i128::from(v)
            }
        }
        8 => {
            let v = endian.read_u64([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            if signed {
                i128::from(v as i64)
            } else {
                i128::from(v)
            }
        }
        _ => return None,
    };
    let resolved = i128::from(base_addr).wrapping_add(raw);
    if (0..=i128::from(u64::MAX)).contains(&resolved) {
        Some(resolved as u64)
    } else {
        None
    }
}

/// Thread predecessor edges past merge nodes whose branch predicate is statically determined
/// by a `PhiConstHint`.
pub fn run_const_depropagation(mirror: &mut CfgMirror, config: &DeoptConfig) -> usize {
    let mut applied = 0usize;
    let ids: Vec<NodeId> = mirror.nodes.keys().copied().collect();
    for merge_id in ids {
        let work: Vec<(NodeId, NodeId)> = {
            let Some(node) = mirror.get(merge_id) else {
                continue;
            };
            let MirrorTerm::Branch {
                cond,
                then_bb,
                else_bb,
            } = &node.term
            else {
                continue;
            };
            let mut items = Vec::new();
            for hint in &node.phi_consts {
                for (&pred, &val) in &hint.incoming {
                    if let Some(dir) = eval_cond_with_const(cond, hint.var, val) {
                        let target = if dir { *then_bb } else { *else_bb };
                        if target != merge_id {
                            items.push((pred, target));
                        }
                    }
                }
            }
            items
        };
        for (pred, resolved) in work {
            if apply_const_deprop(mirror, pred, merge_id, resolved, config) {
                applied += 1;
            }
        }
    }
    applied
}

fn apply_const_deprop(
    mirror: &mut CfgMirror,
    pred: NodeId,
    merge: NodeId,
    resolved: NodeId,
    config: &DeoptConfig,
) -> bool {
    let Some(merge_ops) = mirror.get(merge).map(|n| n.body_ops) else {
        return false;
    };
    if !mirror.nodes.contains_key(&pred) || !mirror.nodes.contains_key(&resolved) {
        return false;
    }
    if merge_ops == 0 {
        return mirror.redirect_edge(pred, merge, resolved) > 0;
    }
    if merge_ops > config.max_clone_body_ops || config.remaining_budget(mirror) == 0 {
        return false;
    }
    let Some(copy_id) = mirror.clone_node(merge) else {
        return false;
    };
    if let Some(copy) = mirror.get_mut(copy_id) {
        copy.term = MirrorTerm::Jump(resolved);
        copy.is_pure_cond = false;
        copy.phi_consts.clear();
    }
    mirror.redirect_edge(pred, merge, copy_id) > 0
}

fn eval_cond_with_const(cond: &CondExpr, var: VarKey, val: u128) -> Option<bool> {
    match cond {
        CondExpr::Const(b) => Some(*b),
        CondExpr::EqConst { var: v, value } if *v == var => Some(val == *value),
        CondExpr::LtConst {
            var: v,
            value,
            signed,
        } if *v == var => {
            if *signed {
                Some((val as i128) < (*value as i128))
            } else {
                Some(val < *value)
            }
        }
        CondExpr::Not(inner) => eval_cond_with_const(inner, var, val).map(|b| !b),
        CondExpr::And(l, r) => match eval_cond_with_const(l, var, val) {
            Some(false) => Some(false),
            Some(true) => eval_cond_with_const(r, var, val),
            None => None,
        },
        CondExpr::Or(l, r) => match eval_cond_with_const(l, var, val) {
            Some(true) => Some(true),
            Some(false) => eval_cond_with_const(r, var, val),
            None => None,
        },
        _ => None,
    }
}
