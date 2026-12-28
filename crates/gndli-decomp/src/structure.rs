//! Hybrid layered CFG structurer over [`CfgMirror`].
//!
//! Combines:
//! 1. Fixpoint short-circuit `&&` / `||` folding.
//! 2. Priority-ordered `CollapseStructure` cascade (`Seq` -> `IfThen` -> `IfElse` ->
//!    `While` -> `DoWhile` -> `InfLoop` -> `Switch` -> deferred `IfNoExit` /
//!    `CaseFallthru`, with layout-based `guardarm` tie-breaking on unoptimized code).
//! 3. Bounded-depth natural-loop sub-region structuring extracting clean `break` /
//!    `continue` edges without spurious `goto`s.
//! 4. SAILR speculate-validate-rollback using [`crate::deopt`] candidates (accepting a
//!    candidate strictly when `(goto_count, structural_cost)` improves).
//! 5. Bounded combing fallback for irreducible regions within the node-duplication cap,
//!    and minimal explicit `goto` emission with unused-label pruning and fallthrough elision.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{FastMap, ProgramView};
use serde::{Deserialize, Serialize};

use crate::deopt::{DeoptConfig, apply_candidate, enumerate_candidates, run_deopt_passes};
use crate::error::DecompError;
use crate::mirror::{CfgMirror, MirrorNode, MirrorTerm, NodeId, Region};
use crate::structure_rules::{
    fold_short_circuit, rule_do_while, rule_if_else, rule_if_no_exit, rule_if_then, rule_inf_loop,
    rule_seq, rule_switch, rule_while,
};
use crate::structure_util::{
    collect_used_labels, count_region_metrics, emit_remaining_rpo, has_free_loop_ctrl,
    prune_unused_labels, tarjan_sccs,
};

/// Maximum recursion depth when structuring nested natural loops.
const MAX_LOOP_DEPTH: usize = 32;

/// Maximum node count for full candidate-by-candidate SAILR speculation; larger CFGs use
/// a single linear deoptimization pass to guarantee fast bounded latency.
const MAX_SPECULATE_NODES: usize = 160;

/// Configuration for [`structure_cfg`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuringConfig {
    /// Enable SAILR speculate-validate-rollback deoptimization.
    pub enable_sailr: bool,
    /// SAILR deoptimization budget and pass toggles.
    pub deopt: DeoptConfig,
    /// Maximum speculate-validate-rollback rounds.
    pub max_speculate_rounds: usize,
    /// Maximum candidates evaluated per speculation round.
    pub max_candidates_per_round: usize,
    /// Enable bounded combing fallback for irreducible regions.
    pub enable_combing: bool,
    /// Maximum extra nodes allowed during combing (in basis points of original count).
    pub combing_growth_bps: u32,
    /// Maximum outer collapse iterations before falling back to RPO `goto` emission.
    pub max_collapse_iters: usize,
}

impl Default for StructuringConfig {
    fn default() -> Self {
        Self {
            enable_sailr: true,
            deopt: DeoptConfig::default(),
            max_speculate_rounds: 12,
            max_candidates_per_round: 16,
            enable_combing: true,
            combing_growth_bps: 2_500,
            max_collapse_iters: 8_192,
        }
    }
}

/// Exact structural telemetry collected during [`structure_cfg`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuringStats {
    /// Number of explicit `Region::Goto` nodes remaining in the structured region.
    pub goto_count: u32,
    /// Number of loop regions (`While`, `DoWhile`, `InfLoop`, `For`).
    pub loop_count: u32,
    /// Number of `Switch` regions.
    pub switch_count: u32,
    /// Number of `IfThen` and `IfElse` regions.
    pub if_count: u32,
    /// Number of SAILR speculative deoptimization candidates accepted.
    pub deopt_accepted: u32,
    /// Number of irreducible / multi-entry regions resolved via bounded combing.
    pub combed_regions: u32,
    /// McCabe cyclomatic complexity of the input CFG (`E - N + 2`, clamped `>= 1`).
    pub cyclomatic_complexity: u32,
}

/// Output of [`structure_cfg`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructuredCfg {
    /// Root structured region tree.
    pub region: Region,
    /// Exact structuring metrics.
    pub stats: StructuringStats,
    /// Set of `NodeId`s referenced by remaining `Region::Goto` nodes.
    pub used_labels: BTreeSet<NodeId>,
}

/// Structure a cloned [`CfgMirror`] into a [`Region`] tree using the hybrid SAILR +
/// `CollapseStructure` + bounded-combing pipeline.
pub fn structure_cfg(
    initial: &CfgMirror,
    view: Option<&ProgramView>,
    config: &StructuringConfig,
) -> Result<StructuredCfg, DecompError> {
    if initial.is_empty() || !initial.nodes.contains_key(&initial.entry) {
        return Err(DecompError::InvalidCfg {
            entry: initial.entry_addr,
            detail: "cannot structure empty CFG mirror or missing entry".to_string(),
        });
    }

    let input_cc = initial.cyclomatic_complexity();
    let mut working = initial.clone();
    let _pruned = working.prune_unreachable();

    let mut deopt_accepted = 0u32;

    if config.enable_sailr {
        if working.len() > MAX_SPECULATE_NODES {
            let mut candidate = working.clone();
            let report = run_deopt_passes(&mut candidate, view, &config.deopt);
            if report.nodes_cloned > 0
                || report.switches_recovered > 0
                || report.jump_tables_resolved > 0
                || report.const_deprops_applied > 0
            {
                let base_res = structure_core(&working, config, 0);
                let cand_res = structure_core(&candidate, config, 0);
                let chosen = if score_result(&cand_res) < score_result(&base_res) {
                    deopt_accepted += 1;
                    cand_res
                } else {
                    base_res
                };
                let (region, used_labels, stats) =
                    finalize_output(chosen, input_cc, deopt_accepted);
                return Ok(StructuredCfg {
                    region,
                    stats,
                    used_labels,
                });
            }
        } else {
            let mut best_res = structure_core(&working, config, 0);
            let mut best_score = score_result(&best_res);

            for _round in 0..config.max_speculate_rounds {
                let candidates = enumerate_candidates(&working, view, &config.deopt);
                if candidates.is_empty() {
                    break;
                }
                let mut round_best: Option<(CfgMirror, CoreResult, StructScore)> = None;
                for cand in candidates.iter().take(config.max_candidates_per_round) {
                    let mut trial = working.clone();
                    if !apply_candidate(&mut trial, cand, view, &config.deopt) {
                        continue;
                    }
                    let trial_res = structure_core(&trial, config, 0);
                    let trial_score = score_result(&trial_res);
                    if trial_score < best_score {
                        let take = match &round_best {
                            None => true,
                            Some((_, _, prev)) => trial_score < *prev,
                        };
                        if take {
                            round_best = Some((trial, trial_res, trial_score));
                        }
                    }
                }
                if let Some((next_mirror, next_res, next_score)) = round_best {
                    working = next_mirror;
                    best_res = next_res;
                    best_score = next_score;
                    deopt_accepted += 1;
                } else {
                    break;
                }
            }

            let (region, used_labels, stats) = finalize_output(best_res, input_cc, deopt_accepted);
            return Ok(StructuredCfg {
                region,
                stats,
                used_labels,
            });
        }
    }

    let core = structure_core(&working, config, 0);
    let (region, used_labels, stats) = finalize_output(core, input_cc, deopt_accepted);
    Ok(StructuredCfg {
        region,
        stats,
        used_labels,
    })
}

struct CoreResult {
    region: Region,
    combed_regions: u32,
}

type StructScore = (u32, usize, u32, usize);
type GotoCandidate = ((usize, usize, NodeId, NodeId), NodeId, NodeId);

/// Lexicographic structural score (strictly smaller is better):
/// `(goto_count, structural_cost, combed_regions, region_nodes)`.
fn score_result(res: &CoreResult) -> StructScore {
    let counts = count_region_metrics(&res.region);
    // Penalize gotos heavily, then condition bloat & nesting, then combing, then node size.
    let structural_cost = counts.cond_nodes + counts.if_count as usize + counts.nodes;
    (
        counts.goto_count,
        structural_cost,
        res.combed_regions,
        counts.nodes,
    )
}

fn finalize_output(
    core: CoreResult,
    cyclomatic_complexity: u32,
    deopt_accepted: u32,
) -> (Region, BTreeSet<NodeId>, StructuringStats) {
    let used_labels = collect_used_labels(&core.region);
    let pruned = prune_unused_labels(core.region, &used_labels);
    let counts = count_region_metrics(&pruned);
    let stats = StructuringStats {
        goto_count: counts.goto_count,
        loop_count: counts.loop_count,
        switch_count: counts.switch_count,
        if_count: counts.if_count,
        deopt_accepted,
        combed_regions: core.combed_regions,
        cyclomatic_complexity,
    };
    (pruned, used_labels, stats)
}

pub(crate) struct StructState {
    pub(crate) mirror: CfgMirror,
    /// Nodes whose terminal region (`Return`/`Trap`/`Break`/`Continue`/`Goto`/`InfLoop`)
    /// has already been folded inside `node.region`, so finalization must not append a
    /// duplicate terminal node.
    pub(crate) embedded: BTreeSet<NodeId>,
    /// Nodes whose `Region::Label(id)` has already been prepended into `node.region`
    /// because a virtualized `Region::Goto(id)` targets them.
    pub(crate) labeled: BTreeSet<NodeId>,
    /// Count of combing steps performed.
    combed_regions: u32,
    /// Remaining node-duplication allowance for combing.
    pub(crate) combing_budget: usize,
    /// True when structuring a nested natural-loop sub-mirror where unbound `Break`/`Continue`
    /// leaves may exist (at depth 0 no unbound loop control can exist).
    pub(crate) in_subloop: bool,
}

impl StructState {
    fn new(mirror: CfgMirror, config: &StructuringConfig, in_subloop: bool) -> Self {
        let combing_budget = if config.enable_combing {
            let pct = (mirror
                .original_count()
                .saturating_mul(config.combing_growth_bps as usize))
                / 10_000;
            pct.max(2)
        } else {
            0
        };
        Self {
            mirror,
            embedded: BTreeSet::new(),
            labeled: BTreeSet::new(),
            combed_regions: 0,
            combing_budget,
            in_subloop,
        }
    }

    pub(crate) fn is_node_terminal(&self, id: NodeId) -> bool {
        self.embedded.contains(&id) || self.mirror.get(id).is_some_and(|n| n.term.is_terminal())
    }

    pub(crate) fn finalize_node_region(&self, node: &MirrorNode) -> Region {
        if self.embedded.contains(&node.id) {
            return node.region.clone();
        }
        match &node.term {
            MirrorTerm::Return => Region::seq(vec![
                node.region.clone(),
                Region::Return {
                    block_id: node.origin_block,
                    addr: node.addr,
                },
            ]),
            MirrorTerm::Indirect { target, .. } => Region::seq(vec![
                node.region.clone(),
                Region::Indirect {
                    target: *target,
                    addr: node.addr,
                },
            ]),
            MirrorTerm::Trap(msg) => Region::seq(vec![
                node.region.clone(),
                Region::Trap {
                    message: msg.clone(),
                    addr: node.addr,
                },
            ]),
            MirrorTerm::Jump(t) => Region::seq(vec![node.region.clone(), Region::Goto(*t)]),
            MirrorTerm::Branch { .. } | MirrorTerm::Switch { .. } => node.region.clone(),
        }
    }

    pub(crate) fn ensure_label(&mut self, id: NodeId) {
        if self.labeled.insert(id)
            && let Some(node) = self.mirror.get_mut(id)
        {
            node.region = Region::seq(vec![Region::Label(id), node.region.clone()]);
            node.is_pure_cond = false;
        }
    }

    pub(crate) fn mark_completed(&mut self, id: NodeId) {
        self.embedded.insert(id);
        if let Some(node) = self.mirror.get_mut(id) {
            node.term = MirrorTerm::Trap("completed".to_string());
            node.is_pure_cond = false;
        }
    }
}

fn structure_core(initial: &CfgMirror, config: &StructuringConfig, depth: usize) -> CoreResult {
    structure_core_with_state(
        StructState::new(initial.clone(), config, depth > 0),
        config,
        depth,
    )
}

fn is_single_node_done(state: &StructState) -> bool {
    let Some(entry) = state.mirror.get(state.mirror.entry) else {
        return true;
    };
    state.is_node_terminal(entry.id)
}

/// Extract an innermost reducible natural loop `(header, body)` into a sub-mirror where
/// edges leaving to the chosen follow node become `Region::Break` and back-edges to
/// `header` become `Region::Continue`.
fn rule_natural_loop_region(
    state: &mut StructState,
    rpo: &[NodeId],
    preds: &FastMap<NodeId, Vec<NodeId>>,
    config: &StructuringConfig,
    depth: usize,
) -> bool {
    let loops = state.mirror.natural_loops_with_rpo_preds(rpo, preds);
    if loops.is_empty() {
        return false;
    }

    // Sort by ascending body size (innermost first), then by header NodeId for determinism.
    let mut sorted: Vec<(NodeId, BTreeSet<NodeId>)> = loops.into_iter().collect();
    sorted.sort_by(|a, b| a.1.len().cmp(&b.1.len()).then_with(|| a.0.cmp(&b.0)));

    for (header, body) in sorted {
        // Must be single-entry: no node in `body \ {header}` may have a predecessor outside `body`
        // or carry a virtualized external `Goto` label.
        let single_entry = body.iter().all(|&n| {
            n == header
                || (!state.labeled.contains(&n)
                    && preds
                        .get(&n)
                        .is_none_or(|ps| ps.iter().all(|p| body.contains(p))))
        });
        if !single_entry || body.len() < 2 {
            continue;
        }
        // Never wrap a sub-region that already holds an unbound `break`/`continue` belonging to
        // an enclosing loop (or the inner loop would silently hijack the outer jump!).
        let has_outer_ctrl = state.in_subloop
            && body.iter().any(|&n| {
                state
                    .mirror
                    .get(n)
                    .is_some_and(|nd| has_free_loop_ctrl(&nd.region, true, true))
            });
        if has_outer_ctrl {
            continue;
        }

        // Collect all edges exiting `body`.
        let mut exit_counts: BTreeMap<NodeId, usize> = BTreeMap::new();
        for &n in &body {
            if let Some(node) = state.mirror.get(n) {
                for succ in node.term.successor_edges() {
                    if !body.contains(&succ) {
                        *exit_counts.entry(succ).or_insert(0) += 1;
                    }
                }
            }
        }
        let follow = exit_counts
            .iter()
            .max_by(|(a_id, a_c), (b_id, b_c)| a_c.cmp(b_c).then_with(|| b_id.cmp(a_id)))
            .map(|(id, _)| *id);

        // Require all external exits to agree on `follow` (or no exits at all) so we don't
        // silently drop an alternate exit edge.
        if exit_counts.len() > 1 {
            continue;
        }

        // Build sub-mirror containing `body`.
        let mut sub_nodes = Vec::new();
        let mut sub_embedded = BTreeSet::new();
        let mut max_id = 0u32;
        for &n in &body {
            if let Some(node) = state.mirror.get(n) {
                max_id = max_id.max(node.id.0);
                sub_nodes.push(node.clone());
                if state.embedded.contains(&n) {
                    sub_embedded.insert(n);
                }
            }
        }
        let Ok(mut sub_mirror) = CfgMirror::new(state.mirror.entry_addr, header, sub_nodes) else {
            continue;
        };
        sub_mirror.is_unoptimized = state.mirror.is_unoptimized;

        // Ensure freshly allocated `continue`/`break` leaf IDs never collide with `header` or
        // external `follow` (which is absent from `sub_mirror` and therefore could equal
        // `max_body_id + 1`, causing a subsequent `redirect(follow, brk_id)` to clobber
        // `cont_id` into `brk_id`!).
        let alloc_fresh = |m: &mut CfgMirror| loop {
            let id = m.alloc_id();
            if id != header && Some(id) != follow {
                return id;
            }
        };

        let mut rewrote_backedge = false;
        let body_vec: Vec<NodeId> = body.iter().copied().collect();
        for n in body_vec {
            let term = match sub_mirror.get(n) {
                Some(node) => node.term.clone(),
                None => continue,
            };
            let mut new_term = term.clone();
            let mut changed = false;

            let succs = term.successors();
            for succ in succs {
                if succ == header {
                    let cont_id = alloc_fresh(&mut sub_mirror);
                    let mut cont_node = MirrorNode::leaf(
                        cont_id,
                        state.mirror.nodes[&n].origin_block,
                        state.mirror.nodes[&n].addr,
                        0,
                        MirrorTerm::Trap("continue".to_string()),
                    );
                    cont_node.region = Region::Continue;
                    sub_mirror.nodes.insert(cont_id, cont_node);
                    sub_embedded.insert(cont_id);
                    let _c = new_term.redirect(header, cont_id);
                    rewrote_backedge = true;
                    changed = true;
                } else if Some(succ) == follow {
                    let brk_id = alloc_fresh(&mut sub_mirror);
                    let mut brk_node = MirrorNode::leaf(
                        brk_id,
                        state.mirror.nodes[&n].origin_block,
                        state.mirror.nodes[&n].addr,
                        0,
                        MirrorTerm::Trap("break".to_string()),
                    );
                    brk_node.region = Region::Break;
                    sub_mirror.nodes.insert(brk_id, brk_node);
                    sub_embedded.insert(brk_id);
                    let _c = new_term.redirect(succ, brk_id);
                    changed = true;
                }
            }
            if changed && let Some(nm) = sub_mirror.get_mut(n) {
                nm.term = new_term;
            }
        }

        if !rewrote_backedge {
            continue;
        }

        let mut sub_state = StructState::new(sub_mirror, config, true);
        sub_state.embedded = sub_embedded;
        let sub_res = structure_core_with_state(sub_state, config, depth + 1);
        state.combed_regions = state.combed_regions.saturating_add(sub_res.combed_regions);

        // Trim redundant trailing `Continue` at the end of a loop body.
        let cleaned_body = strip_trailing_continue(sub_res.region);

        // Detect `while (cond) { rest }` when the loop body starts with `if (!cond) break;`.
        let loop_region = lift_header_break_to_while(cleaned_body);

        let mut extra_ops = 0usize;
        for &n in &body {
            if n != header {
                state.embedded.remove(&n);
                if let Some(removed) = state.mirror.remove_node(n) {
                    extra_ops = extra_ops.saturating_add(removed.body_ops);
                }
            }
        }
        state.embedded.remove(&header);
        if let Some(nh) = state.mirror.get_mut(header) {
            nh.region = loop_region;
            nh.body_ops = nh.body_ops.saturating_add(extra_ops);
            nh.is_pure_cond = false;
        }
        if let Some(f) = follow {
            if let Some(nh) = state.mirror.get_mut(header) {
                nh.term = MirrorTerm::Jump(f);
            }
        } else {
            state.mark_completed(header);
        }
        return true;
    }

    false
}

fn structure_core_with_state(
    mut state: StructState,
    config: &StructuringConfig,
    depth: usize,
) -> CoreResult {
    let _pruned = state.mirror.prune_unreachable();
    for _iter in 0..config.max_collapse_iters {
        if state.mirror.len() <= 1 && is_single_node_done(&state) {
            break;
        }
        let preds = state.mirror.predecessors_fast();
        if fold_short_circuit(&mut state, &preds) {
            continue;
        }
        let rpo = state.mirror.rpo();
        if rule_seq(&mut state, &rpo, &preds)
            || rule_if_then(&mut state, &rpo, &preds)
            || rule_if_else(&mut state, &rpo, &preds)
            || rule_while(&mut state, &rpo, &preds)
            || rule_do_while(&mut state, &rpo)
            || rule_inf_loop(&mut state, &rpo)
            || rule_switch(&mut state, &rpo, &preds, false)
            || rule_if_no_exit(&mut state, &rpo, &preds)
            || rule_switch(&mut state, &rpo, &preds, true)
        {
            continue;
        }
        if depth < MAX_LOOP_DEPTH
            && rule_natural_loop_region(&mut state, &rpo, &preds, config, depth)
        {
            let _pruned = state.mirror.prune_unreachable();
            continue;
        }
        if config.enable_combing
            && state.combing_budget > 0
            && rule_comb_irreducible(&mut state, &preds)
        {
            let _pruned = state.mirror.prune_unreachable();
            continue;
        }
        if state.mirror.len() > 1 && rule_virtualize_single_goto(&mut state, &rpo, &preds) {
            let _pruned = state.mirror.prune_unreachable();
            continue;
        }
        break;
    }
    CoreResult {
        region: emit_remaining_rpo(&state),
        combed_regions: state.combed_regions,
    }
}

fn strip_trailing_continue(region: Region) -> Region {
    match region {
        Region::Seq(mut items) => {
            while matches!(items.last(), Some(Region::Continue)) {
                items.pop();
            }
            Region::seq(items)
        }
        other => other,
    }
}

fn lift_header_break_to_while(body: Region) -> Region {
    match body {
        Region::Seq(mut items) if !items.is_empty() => {
            if let Region::IfThen { cond, then_body } = &items[0]
                && matches!(then_body.as_ref(), Region::Break)
            {
                let while_cond = cond.clone().negated();
                items.remove(0);
                return Region::While {
                    header: None,
                    cond: while_cond,
                    body: Box::new(Region::seq(items)),
                };
            }
            if items.len() >= 2
                && let Region::IfThen { cond, then_body } = &items[1]
                && matches!(then_body.as_ref(), Region::Break)
                && matches!(items[0], Region::Block { .. })
            {
                let while_cond = cond.clone().negated();
                let header = items.remove(0);
                items.remove(0);
                return Region::While {
                    header: Some(Box::new(header)),
                    cond: while_cond,
                    body: Box::new(Region::seq(items)),
                };
            }
            Region::InfLoop {
                body: Box::new(Region::Seq(items)),
            }
        }
        other => Region::InfLoop {
            body: Box::new(other),
        },
    }
}

/// Bounded combing fallback: locate an irreducible SCC (with >= 2 distinct entry nodes
/// targeted from outside the SCC) and duplicate the smallest secondary entry node into
/// its external predecessors, making the SCC single-entry so loop structuring succeeds.
fn rule_comb_irreducible(state: &mut StructState, preds: &FastMap<NodeId, Vec<NodeId>>) -> bool {
    let sccs = tarjan_sccs(&state.mirror);
    let entry = state.mirror.entry;
    for scc in sccs {
        if scc.len() < 2 {
            continue;
        }
        let scc_set: BTreeSet<NodeId> = scc.iter().copied().collect();
        let mut entries: Vec<NodeId> = Vec::new();
        for &n in &scc {
            if n == entry
                || preds
                    .get(&n)
                    .is_some_and(|ps| ps.iter().any(|p| !scc_set.contains(p)))
            {
                entries.push(n);
            }
        }
        if entries.len() < 2 {
            continue;
        }
        // Pick the non-root entry with the fewest body ops (and smallest external in-degree).
        entries.sort_by_key(|&n| {
            let is_root = usize::from(n == entry);
            let ops = state.mirror.get(n).map_or(usize::MAX, |nd| nd.body_ops);
            let ext_in = preds
                .get(&n)
                .map_or(0, |ps| ps.iter().filter(|p| !scc_set.contains(p)).count());
            (is_root, ops, ext_in, n)
        });
        let split = entries[0];
        if split == entry {
            continue;
        }
        let ext_preds: Vec<NodeId> = preds.get(&split).map_or_else(Vec::new, |ps| {
            ps.iter()
                .copied()
                .filter(|p| !scc_set.contains(p))
                .collect()
        });
        if ext_preds.is_empty() || ext_preds.len() > state.combing_budget {
            continue;
        }
        let mut cloned_any = false;
        let split_embedded = state.embedded.contains(&split);
        for pred in ext_preds {
            if let Some(copy_id) = state.mirror.clone_node(split) {
                if split_embedded {
                    state.embedded.insert(copy_id);
                }
                let _edges = state.mirror.redirect_edge(pred, split, copy_id);
                state.combing_budget = state.combing_budget.saturating_sub(1);
                cloned_any = true;
            }
        }
        if cloned_any {
            state.combed_regions = state.combed_regions.saturating_add(1);
            return true;
        }
    }
    false
}

/// Convert one blocking non-fallthrough edge `u -> v` (where `v` has >= 2 predecessors)
/// into a fresh `Goto(v)` leaf attached to `u` so surrounding regions can continue collapsing.
fn rule_virtualize_single_goto(
    state: &mut StructState,
    rpo: &[NodeId],
    preds: &FastMap<NodeId, Vec<NodeId>>,
) -> bool {
    let idom = state.mirror.dominators_with_rpo_preds(rpo, preds);
    let entry = state.mirror.entry;
    let keeps_reachable = |u: NodeId, v: NodeId| -> bool {
        v == entry
            || preds.get(&v).is_some_and(|ps| {
                ps.iter()
                    .any(|&p| p != u && !CfgMirror::dominates(&idom, v, p))
            })
    };
    let mut rpo_idx: BTreeMap<NodeId, usize> = BTreeMap::new();
    for (i, &n) in rpo.iter().enumerate() {
        rpo_idx.insert(n, i);
    }

    // Score candidate edges `(u, v)`: prefer non-adjacent RPO jumps targeting nodes with
    // higher predecessor counts that remain reachable from `entry` after removing `(u, v)`.
    let mut best: Option<GotoCandidate> = None;
    for (idx, &u) in rpo.iter().enumerate() {
        if state.embedded.contains(&u) {
            continue;
        }
        let Some(nu) = state.mirror.get(u) else {
            continue;
        };
        let next_rpo = rpo.get(idx + 1).copied();
        match &nu.term {
            MirrorTerm::Branch {
                then_bb, else_bb, ..
            } => {
                for &v in &[*then_bb, *else_bb] {
                    if !keeps_reachable(u, v) {
                        continue;
                    }
                    let is_next = usize::from(Some(v) == next_rpo);
                    let is_fwd = usize::from(rpo_idx.get(&v).copied().unwrap_or(0) > idx);
                    let key = (is_next, is_fwd, u, v);
                    if best.as_ref().is_none_or(|(bk, _, _)| key < *bk) {
                        best = Some((key, u, v));
                    }
                }
            }
            MirrorTerm::Jump(v) => {
                if keeps_reachable(u, *v) && Some(*v) != next_rpo {
                    let is_fwd = usize::from(rpo_idx.get(v).copied().unwrap_or(0) > idx);
                    let key = (1, is_fwd, u, *v);
                    if best.as_ref().is_none_or(|(bk, _, _)| key < *bk) {
                        best = Some((key, u, *v));
                    }
                }
            }
            MirrorTerm::Switch { cases, default, .. } => {
                let mut targets: BTreeSet<NodeId> = cases.values().copied().collect();
                if let Some(d) = *default {
                    targets.insert(d);
                }
                for v in targets {
                    if keeps_reachable(u, v) {
                        let key = (0, 0, u, v);
                        if best.as_ref().is_none_or(|(bk, _, _)| key < *bk) {
                            best = Some((key, u, v));
                        }
                    }
                }
            }
            MirrorTerm::Return | MirrorTerm::Indirect { .. } | MirrorTerm::Trap(_) => {}
        }
    }

    let Some((_, u, v)) = best else {
        return false;
    };
    let (origin_block, addr) = match state.mirror.get(u) {
        Some(nu) => (nu.origin_block, nu.addr),
        None => return false,
    };

    // For a simple `Jump(v)`, embed `Goto(v)` directly instead of creating a dead-end node.
    state.ensure_label(v);
    if state
        .mirror
        .get(u)
        .is_some_and(|n| n.term == MirrorTerm::Jump(v))
    {
        if let Some(nu) = state.mirror.get_mut(u) {
            nu.region = Region::seq(vec![nu.region.clone(), Region::Goto(v)]);
        }
        state.mark_completed(u);
        return true;
    }

    let goto_id = state.mirror.alloc_id();
    let mut goto_node = MirrorNode::leaf(
        goto_id,
        origin_block,
        addr,
        0,
        MirrorTerm::Trap("goto".to_string()),
    );
    goto_node.region = Region::Goto(v);
    state.mirror.nodes.insert(goto_id, goto_node);
    state.embedded.insert(goto_id);
    // For a Branch, redirect the matching arm; for Switch, redirect edges to `v`.
    let changed = if let Some(nu) = state.mirror.get_mut(u) {
        nu.term.redirect(v, goto_id)
    } else {
        0
    };
    changed > 0
}
