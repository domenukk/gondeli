//! Post-lowering state-machine optimizer for [`crate::rust_goto_lower`] Tier C:
//! collapses trampoline states, inlines trivial return/exit states and single-predecessor arms,
//! prunes unreachable states, and renumbers remaining arms densely from `0`.

use std::collections::{BTreeMap, BTreeSet};

use crate::rust_goto_lower::RsStmt;

pub(crate) fn optimize_sm_states(
    mut states: BTreeMap<u32, Vec<RsStmt>>,
    mut entry: u32,
) -> Vec<(u32, Vec<RsStmt>)> {
    for _pass in 0..64 {
        let mut changed = false;
        // 1. Collect trivial trampoline / return / break-sm states.
        let mut trivial_jump: BTreeMap<u32, u32> = BTreeMap::new();
        let mut trivial_term: BTreeMap<u32, RsStmt> = BTreeMap::new();
        for (&sid, body) in &states {
            if body.len() == 1 {
                match &body[0] {
                    RsStmt::SetStateContinue(t) if *t != sid => {
                        trivial_jump.insert(sid, *t);
                    }
                    RsStmt::Return(_)
                    | RsStmt::BreakStateMachine
                    | RsStmt::Break(Some(_))
                    | RsStmt::Continue(Some(_)) => {
                        trivial_term.insert(sid, body[0].clone());
                    }
                    _ => {}
                }
            }
        }
        // Resolve trampoline chains.
        let resolve = |mut s: u32| -> u32 {
            for _ in 0..32 {
                if let Some(&n) = trivial_jump.get(&s) {
                    s = n;
                } else {
                    break;
                }
            }
            s
        };
        let next_entry = resolve(entry);
        if next_entry != entry {
            entry = next_entry;
            changed = true;
        }
        if !trivial_jump.is_empty() || !trivial_term.is_empty() {
            for body in states.values_mut() {
                changed |= rewrite_sm_edges(body, &resolve, &trivial_term);
            }
        }
        // 2. Truncate dead code after any terminator inside each state arm.
        for body in states.values_mut() {
            if let Some(pos) = body.iter().position(rs_is_term)
                && pos + 1 < body.len()
            {
                body.truncate(pos + 1);
                changed = true;
            }
        }
        // 3. Prune unreachable states via BFS from `entry`.
        let mut reach = BTreeSet::new();
        let mut stack = vec![entry];
        while let Some(s) = stack.pop() {
            if reach.insert(s)
                && let Some(body) = states.get(&s)
            {
                collect_sm_targets(body, &mut stack);
            }
        }
        let before = states.len();
        states.retain(|k, _| reach.contains(k));
        if states.len() != before {
            changed = true;
        }
        // 4. Inline single-predecessor non-entry states.
        let mut indeg: BTreeMap<u32, usize> = BTreeMap::new();
        for body in states.values() {
            let mut ts = Vec::new();
            collect_sm_targets(body, &mut ts);
            for t in ts {
                *indeg.entry(t).or_insert(0) += 1;
            }
        }
        let inline_cands: Vec<u32> = indeg
            .iter()
            .filter_map(|(&s, &c)| (s != entry && c == 1 && states.contains_key(&s)).then_some(s))
            .collect();
        for target in inline_cands {
            let Some(tbody) = states.remove(&target) else {
                continue;
            };
            let mut inlined = false;
            for body in states.values_mut() {
                if inline_sm_target(body, target, &tbody) {
                    inlined = true;
                    break;
                }
            }
            if inlined {
                changed = true;
            } else {
                states.insert(target, tbody);
            }
        }
        if !changed {
            break;
        }
    }
    // Dense renumbering starting at 0 for `entry`.
    let mut remap: BTreeMap<u32, u32> = BTreeMap::new();
    remap.insert(entry, 0);
    let mut next = 1u32;
    for &k in states.keys() {
        if k != entry {
            remap.insert(k, next);
            next += 1;
        }
    }
    let resolve = |s: u32| remap.get(&s).copied().unwrap_or(s);
    let empty_term = BTreeMap::new();
    let mut out = Vec::with_capacity(states.len());
    for (k, mut body) in states {
        let _ch = rewrite_sm_edges(&mut body, &resolve, &empty_term);
        out.push((resolve(k), body));
    }
    out.sort_by_key(|(id, _)| *id);
    out
}

fn rs_is_term(s: &RsStmt) -> bool {
    matches!(
        s,
        RsStmt::SetStateContinue(_)
            | RsStmt::BreakStateMachine
            | RsStmt::Return(_)
            | RsStmt::Break(_)
            | RsStmt::Continue(_)
    )
}

pub(crate) fn rs_uses_cfg_or_interior_break(stmts: &[RsStmt]) -> bool {
    let mut ts = Vec::new();
    collect_sm_targets(stmts, &mut ts);
    if !ts.is_empty() {
        return true;
    }
    let check_len = if matches!(stmts.last(), Some(RsStmt::BreakStateMachine)) {
        stmts.len() - 1
    } else {
        stmts.len()
    };
    has_break_sm(&stmts[..check_len])
}

fn has_break_sm(stmts: &[RsStmt]) -> bool {
    stmts.iter().any(|s| match s {
        RsStmt::BreakStateMachine => true,
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => has_break_sm(then_body) || else_body.as_deref().is_some_and(has_break_sm),
        RsStmt::Switch { arms, default, .. } => {
            arms.iter().any(|(_, b)| has_break_sm(b))
                || default.as_deref().is_some_and(has_break_sm)
        }
        RsStmt::ForRange { body, .. }
        | RsStmt::While { body, .. }
        | RsStmt::DoWhile { body, .. }
        | RsStmt::Block(body)
        | RsStmt::LabeledBlock { body, .. }
        | RsStmt::LabeledLoop { body, .. } => has_break_sm(body),
        _ => false,
    })
}

pub(crate) fn strip_break_sm(mut stmts: Vec<RsStmt>) -> Vec<RsStmt> {
    while matches!(stmts.last(), Some(RsStmt::BreakStateMachine)) {
        stmts.pop();
    }
    stmts
}

fn collect_sm_targets(stmts: &[RsStmt], out: &mut Vec<u32>) {
    for s in stmts {
        match s {
            RsStmt::SetStateContinue(t) => out.push(*t),
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_sm_targets(then_body, out);
                if let Some(eb) = else_body {
                    collect_sm_targets(eb, out);
                }
            }
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms {
                    collect_sm_targets(b, out);
                }
                if let Some(d) = default {
                    collect_sm_targets(d, out);
                }
            }
            RsStmt::ForRange { body, .. }
            | RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::Block(body)
            | RsStmt::LabeledBlock { body, .. }
            | RsStmt::LabeledLoop { body, .. } => collect_sm_targets(body, out),
            _ => {}
        }
    }
}

fn rewrite_sm_edges(
    stmts: &mut [RsStmt],
    resolve: &dyn Fn(u32) -> u32,
    terms: &BTreeMap<u32, RsStmt>,
) -> bool {
    let mut changed = false;
    for s in stmts {
        match s {
            RsStmt::SetStateContinue(t) => {
                let r = resolve(*t);
                if let Some(ts) = terms.get(&r) {
                    *s = ts.clone();
                    changed = true;
                } else if r != *t {
                    *t = r;
                    changed = true;
                }
            }
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                changed |= rewrite_sm_edges(then_body, resolve, terms);
                if let Some(eb) = else_body {
                    changed |= rewrite_sm_edges(eb, resolve, terms);
                }
            }
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms {
                    changed |= rewrite_sm_edges(b, resolve, terms);
                }
                if let Some(d) = default {
                    changed |= rewrite_sm_edges(d, resolve, terms);
                }
            }
            RsStmt::ForRange { body, .. }
            | RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::Block(body)
            | RsStmt::LabeledBlock { body, .. }
            | RsStmt::LabeledLoop { body, .. } => {
                changed |= rewrite_sm_edges(body, resolve, terms);
            }
            _ => {}
        }
    }
    changed
}

fn inline_all_sm_target(stmts: &mut Vec<RsStmt>, target: u32, tbody: &[RsStmt]) -> bool {
    let mut any = false;
    while inline_sm_target(stmts, target, tbody) {
        any = true;
    }
    any
}

fn inline_sm_target(stmts: &mut Vec<RsStmt>, target: u32, tbody: &[RsStmt]) -> bool {
    for i in 0..stmts.len() {
        if matches!(stmts[i], RsStmt::SetStateContinue(t) if t == target) {
            stmts.splice(i..=i, tbody.iter().cloned());
            return true;
        }
        let hit = match &mut stmts[i] {
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                inline_sm_target(then_body, target, tbody)
                    || else_body
                        .as_mut()
                        .is_some_and(|eb| inline_sm_target(eb, target, tbody))
            }
            RsStmt::Switch { arms, default, .. } => {
                arms.iter_mut()
                    .any(|(_, b)| inline_sm_target(b, target, tbody))
                    || default
                        .as_mut()
                        .is_some_and(|d| inline_sm_target(d, target, tbody))
            }
            RsStmt::Block(b)
            | RsStmt::LabeledBlock { body: b, .. }
            | RsStmt::LabeledLoop { body: b, .. } => inline_sm_target(b, target, tbody),
            _ => false,
        };
        if hit {
            return true;
        }
    }
    false
}

const MAX_SM_STATES: usize = 32;
const MAX_SPLIT_STATES: usize = 12;
const MAX_SELF_WRAP_STATES: usize = 10;
const MAX_SPLIT_STMTS: usize = 24;
const MAX_SPLIT_EDGES: usize = 4;
const MAX_SM_SPLITS: usize = 8;
const MAX_SM_ITERS: usize = 24;
const MAX_SM_REC_DEPTH: usize = 4;
const MAX_SM_COUNT_CAP: usize = 512;
const SM_GROWTH_SLACK: usize = 48;
const IN_SCC_SPLIT_PENALTY: usize = 100;
const LOOP_SPLIT_PENALTY: usize = 200;

struct SplitChoice {
    target: u32,
    caller: u32,
}

/// Structurally eliminate small Tier-C state machines via:
/// 1. Single-external-entry self-loop wrapping (`s -> s` with 1 external pred -> `'sm_l_s: loop`),
/// 2. Zero-duplication single-predecessor multi-edge join inlining and single-entry SCC wrapping,
/// 3. SCC-aware bounded node splitting (preferring external-to-SCC callers and non-loop states),
/// 4. Kahn topological-sort acyclic DAG lowering into nested labeled blocks `'sm_s_i: { ... }`.
///
/// Returns `Some(stmts)` if `__cfg_state` was completely eliminated, else `None`.
pub(crate) fn try_eliminate_sm(
    arms: &mut Vec<(u32, Vec<RsStmt>)>,
    sm_id: &mut u32,
) -> Option<Vec<RsStmt>> {
    let mut did_split = false;
    try_eliminate_sm_rec(arms, sm_id, 0, &mut did_split)
}

fn try_eliminate_sm_rec(
    arms: &mut Vec<(u32, Vec<RsStmt>)>,
    sm_id: &mut u32,
    rec_depth: usize,
    out_did_split: &mut bool,
) -> Option<Vec<RsStmt>> {
    if rec_depth > MAX_SM_REC_DEPTH || arms.len() < 2 || arms.len() > MAX_SM_STATES {
        return None;
    }
    if arms.iter().any(|(_, b)| has_any_unlabeled_bc(b, 0)) {
        return None;
    }
    let sid_tag = *sm_id;
    *sm_id = sm_id.saturating_add(1);
    let mut work_arms = arms.clone();
    let mut states: BTreeMap<u32, Vec<RsStmt>> = work_arms.iter().cloned().collect();
    let mut next_loop = 0u32;
    let mut splits_left = MAX_SM_SPLITS;
    let mut did_split = false;
    let mut skipped_self: BTreeSet<u32> = BTreeSet::new();
    let mut skipped_scc: BTreeSet<u32> = BTreeSet::new();
    let orig_stmts: usize = work_arms
        .iter()
        .map(|(_, b)| rs_stmt_count(b, MAX_SM_COUNT_CAP))
        .sum();
    let max_total_stmts = orig_stmts.saturating_mul(2).saturating_add(SM_GROWTH_SLACK);

    for _ in 0..MAX_SM_ITERS {
        let mut changed = false;
        // 1. Wrap single-external-entry self-loop state `s != 0`.
        let mut ext_preds: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
        let mut ext_edges: BTreeMap<(u32, u32), usize> = BTreeMap::new();
        let mut self_cnt: BTreeMap<u32, usize> = BTreeMap::new();
        for (&src, body) in &states {
            let mut ts = Vec::new();
            collect_sm_targets(body, &mut ts);
            for t in ts {
                if t == src {
                    *self_cnt.entry(t).or_insert(0) += 1;
                } else {
                    ext_preds.entry(t).or_default().insert(src);
                    *ext_edges.entry((src, t)).or_insert(0) += 1;
                }
            }
        }
        let self_cand = states.keys().copied().find(|&s| {
            s != 0
                && !skipped_self.contains(&s)
                && self_cnt.get(&s).copied().unwrap_or(0) >= 1
                && ext_preds.get(&s).is_some_and(|ps| {
                    ps.len() == 1
                        && ps
                            .iter()
                            .next()
                            .is_some_and(|&p| ext_edges.get(&(p, s)).copied().unwrap_or(0) == 1)
                })
                && states.get(&s).is_some_and(|b| rs_all_paths_term(b))
        });
        if let Some(target) = self_cand
            && let Some(orig_tbody) = states.remove(&target)
        {
            let lbl = format!("sm_{sid_tag}_l{next_loop}");
            let mut tbody = orig_tbody.clone();
            rewrite_sm_self_continue(&mut tbody, target, &lbl);
            let wrapped = vec![RsStmt::LabeledLoop {
                label: lbl,
                body: tbody,
            }];
            let mut inlined = false;
            for body in states.values_mut() {
                if inline_sm_target(body, target, &wrapped) {
                    inlined = true;
                    break;
                }
            }
            if inlined {
                next_loop += 1;
                work_arms = optimize_sm_states(states, 0);
                if !did_split {
                    arms.clone_from(&work_arms);
                }
                states = work_arms.iter().cloned().collect();
                skipped_self.clear();
                skipped_scc.clear();
                continue;
            }
            // Restore `target` and fall through to Kahn topo-sort (which handles self-loops).
            states.insert(target, orig_tbody);
            skipped_self.insert(target);
        }
        // 1b. Zero-duplication join: if `s != 0` has a single predecessor state `p` with `>= 2`
        //     edges and no self-loop, append a single copy of `s` after `'sm_j: { p }`.
        let join_cand = states.keys().copied().find_map(|s| {
            if s == 0 || self_cnt.get(&s).copied().unwrap_or(0) > 0 {
                return None;
            }
            let ps = ext_preds.get(&s)?;
            if ps.len() != 1 {
                return None;
            }
            let &p = ps.iter().next()?;
            if p == s || ext_edges.get(&(p, s)).copied().unwrap_or(0) < 2 {
                return None;
            }
            let p_ok = states.get(&p).is_some_and(|pb| rs_all_paths_term(pb));
            let s_ok = states.get(&s).is_some_and(|sb| rs_all_paths_term(sb));
            (p_ok && s_ok).then_some(SplitChoice {
                target: s,
                caller: p,
            })
        });
        if let Some(jc) = join_cand
            && let Some(sbody) = states.remove(&jc.target)
        {
            let j_lbl = format!("sm_{sid_tag}_j{next_loop}");
            let mut ok = false;
            if let Some(pbody) = states.get_mut(&jc.caller) {
                let ecnt = ext_edges.get(&(jc.caller, jc.target)).copied().unwrap_or(0);
                let has_lbl_blk = sbody
                    .iter()
                    .any(|s| matches!(s, RsStmt::LabeledBlock { .. }));
                if ecnt <= 2
                    && rs_stmt_count(&sbody, 4) <= 2
                    && !rs_contains_loop(&sbody, 0)
                    && !has_lbl_blk
                {
                    let mut inner = pbody.clone();
                    if inline_all_sm_target(&mut inner, jc.target, &sbody) {
                        let mut rem = Vec::new();
                        collect_sm_targets(&inner, &mut rem);
                        if !rem.contains(&jc.target) {
                            *pbody = inner;
                            ok = true;
                        }
                    }
                }
                if !ok {
                    let mut inner = pbody.clone();
                    if rewrite_sm_target_to_break(&mut inner, jc.target, &j_lbl, 0) {
                        *pbody = vec![RsStmt::LabeledBlock {
                            label: j_lbl,
                            body: inner,
                        }];
                        pbody.extend(sbody.clone());
                        ok = true;
                    }
                }
            }
            if ok {
                next_loop += 1;
                work_arms = optimize_sm_states(states, 0);
                if !did_split {
                    arms.clone_from(&work_arms);
                }
                states = work_arms.iter().cloned().collect();
                skipped_self.clear();
                skipped_scc.clear();
                continue;
            }
            states.insert(jc.target, sbody);
        }
        // Stop before splitting if the graph is already a DAG modulo self-loops and entry `0`.
        if is_sm_dag_modulo_entry(&states, collect_sm_targets) {
            break;
        }
        // 1c. Zero-duplication collapse of any strictly-smaller single-entry SCC (not containing 0).
        let reach = compute_sm_reach(&states, collect_sm_targets);
        if rec_depth < MAX_SM_REC_DEPTH
            && let Some(scc) = find_single_entry_scc(&states, &reach, &ext_preds, &skipped_scc)
        {
            let clean = scc
                .members
                .iter()
                .all(|m| states.get(m).is_some_and(|b| !has_sm_ext_label(b, 0)));
            let mut collapsed = false;
            if clean {
                let mut remap = BTreeMap::new();
                remap.insert(scc.header, 0u32);
                let mut nid = 1u32;
                for &m in &scc.members {
                    if m != scc.header {
                        remap.insert(m, nid);
                        nid += 1;
                    }
                }
                let mut sub_arms = Vec::with_capacity(scc.members.len());
                let mut enc_ok = true;
                for &m in &scc.members {
                    let mut mb = states[&m].clone();
                    if !encode_scc_edges(&mut mb, &remap, 0) {
                        enc_ok = false;
                        break;
                    }
                    sub_arms.push((remap[&m], mb));
                }
                sub_arms.sort_by_key(|(id, _)| *id);
                let mut sub_did_split = false;
                if enc_ok
                    && let Some(mut structured) = try_eliminate_sm_rec(
                        &mut sub_arms,
                        sm_id,
                        rec_depth + 1,
                        &mut sub_did_split,
                    )
                    && decode_scc_edges(&mut structured, 0)
                {
                    let mut next_states = states.clone();
                    for &m in &scc.members {
                        if m != scc.header {
                            next_states.remove(&m);
                        }
                    }
                    next_states.insert(scc.header, structured);
                    let cur_total: usize = next_states
                        .values()
                        .map(|bd| rs_stmt_count(bd, MAX_SM_COUNT_CAP))
                        .sum();
                    if cur_total <= max_total_stmts {
                        did_split |= sub_did_split;
                        *out_did_split |= sub_did_split;
                        work_arms = optimize_sm_states(next_states, 0);
                        if !did_split {
                            arms.clone_from(&work_arms);
                        }
                        states = work_arms.iter().cloned().collect();
                        skipped_self.clear();
                        skipped_scc.clear();
                        collapsed = true;
                    }
                }
            }
            if collapsed {
                continue;
            }
            skipped_scc.insert(scc.header);
        }
        // 2. SCC-aware bounded node split on an irreducible cycle (preferring an external caller
        //    outside `b`'s SCC, smallest `b`, and non-loop bodies).
        if splits_left > 0 && states.len() <= MAX_SPLIT_STATES {
            let mut split_choice: Option<SplitChoice> = None;
            let mut best_cost = usize::MAX;
            for (&b, bbody) in &states {
                if b == 0 || self_cnt.get(&b).copied().unwrap_or(0) > 0 {
                    continue;
                }
                let b_sz = rs_stmt_count(bbody, MAX_SPLIT_STMTS + 1);
                if b_sz > MAX_SPLIT_STMTS {
                    continue;
                }
                let Some(bps) = ext_preds.get(&b) else {
                    continue;
                };
                let loop_pen = if rs_contains_loop(bbody, 0) {
                    LOOP_SPLIT_PENALTY
                } else {
                    0
                };
                let b_reach = reach.get(&b);
                if bps.len() == 2 {
                    let mut it = bps.iter().copied();
                    let (Some(p0), Some(p1)) = (it.next(), it.next()) else {
                        continue;
                    };
                    let p0_in = b_reach.is_some_and(|r| r.contains(&p0));
                    let p1_in = b_reach.is_some_and(|r| r.contains(&p1));
                    if p0_in != p1_in {
                        let ext_p = if p0_in { p1 } else { p0 };
                        let ecnt = ext_edges.get(&(ext_p, b)).copied().unwrap_or(0);
                        let can_join = ecnt == 1
                            || (ecnt <= MAX_SPLIT_EDGES
                                && states.get(&ext_p).is_some_and(|pb| rs_all_paths_term(pb)));
                        let cost = b_sz.saturating_add(loop_pen);
                        if ext_p != b && ecnt >= 1 && can_join && cost < best_cost {
                            best_cost = cost;
                            split_choice = Some(SplitChoice {
                                target: b,
                                caller: ext_p,
                            });
                        }
                    }
                }
                let mut b_targets = Vec::new();
                collect_sm_targets(bbody, &mut b_targets);
                let b_uniq: BTreeSet<u32> = b_targets.iter().copied().collect();
                // 2b. Direct 2-cycle fallback when both preds lie in the same SCC.
                if bps.len() == 2 {
                    let mut it = bps.iter().copied();
                    let (Some(p0), Some(p1)) = (it.next(), it.next()) else {
                        continue;
                    };
                    let p0_in = b_uniq.contains(&p0);
                    let p1_in = b_uniq.contains(&p1);
                    if p0_in != p1_in {
                        let ext_p = if p0_in { p1 } else { p0 };
                        let ecnt = ext_edges.get(&(ext_p, b)).copied().unwrap_or(0);
                        let can_join = ecnt == 1
                            || (ecnt <= MAX_SPLIT_EDGES
                                && states.get(&ext_p).is_some_and(|pb| rs_all_paths_term(pb)));
                        let cost = b_sz
                            .saturating_add(IN_SCC_SPLIT_PENALTY)
                            .saturating_add(loop_pen);
                        if ext_p != b && ecnt >= 1 && can_join && cost < best_cost {
                            best_cost = cost;
                            split_choice = Some(SplitChoice {
                                target: b,
                                caller: ext_p,
                            });
                        }
                    }
                }
                // 2c. Hub-star 2-cycle `h <-> b` where `b`'s only outgoing SM target is `h`:
                //     inline `b` along the `h -> b` edge to turn `h <-> b` into `h -> h`
                //     without duplicating `b` into its external entry predecessors.
                if b_uniq.len() == 1
                    && let Some(&hub) = b_uniq.iter().next()
                    && hub != b
                    && bps.contains(&hub)
                    && let Some(&ecnt) = ext_edges.get(&(hub, b))
                    && ecnt >= 1
                    && (ecnt == 1
                        || (ecnt <= MAX_SPLIT_EDGES
                            && states.get(&hub).is_some_and(|pb| rs_all_paths_term(pb))))
                {
                    let cost = b_sz
                        .saturating_add(IN_SCC_SPLIT_PENALTY)
                        .saturating_add(loop_pen);
                    if cost < best_cost {
                        best_cost = cost;
                        split_choice = Some(SplitChoice {
                            target: b,
                            caller: hub,
                        });
                    }
                }
            }
            if let Some(sc) = split_choice
                && let Some(mut b_copy) = states.get(&sc.target).cloned()
                && alpha_rename_sm_labels(&mut b_copy, sid_tag, &mut next_loop)
                && let Some(pbody) = states.get_mut(&sc.caller)
            {
                let ecnt = ext_edges.get(&(sc.caller, sc.target)).copied().unwrap_or(0);
                let ok = if ecnt == 1 {
                    inline_all_sm_target(pbody, sc.target, &b_copy)
                } else if rs_all_paths_term(pbody) {
                    // When `caller` jumps to `target` from multiple sites, emit a single shared
                    // copy after a labeled block `'sm_j` instead of duplicating at every site.
                    let j_lbl = format!("sm_{sid_tag}_j{next_loop}");
                    next_loop += 1;
                    let mut inner = pbody.clone();
                    if rewrite_sm_target_to_break(&mut inner, sc.target, &j_lbl, 0) {
                        *pbody = vec![RsStmt::LabeledBlock {
                            label: j_lbl,
                            body: inner,
                        }];
                        pbody.extend(b_copy);
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                if ok {
                    let cur_total: usize = states
                        .values()
                        .map(|bd| rs_stmt_count(bd, MAX_SM_COUNT_CAP))
                        .sum();
                    if cur_total > max_total_stmts {
                        return None;
                    }
                    splits_left -= 1;
                    did_split = true;
                    *out_did_split = true;
                    work_arms = optimize_sm_states(states, 0);
                    states = work_arms.iter().cloned().collect();
                    skipped_self.clear();
                    skipped_scc.clear();
                    changed = true;
                }
            }
        }
        // 3a. In-place self-loop wrapping for a terminating state `s != 0` with multiple external
        //     predecessors when earlier steps stalled, turning `s -> s` into `'sm_l: loop` so
        //     subsequent 2-cycle splitting can eliminate the remaining irreducible cycle.
        if !changed
            && states.len() <= MAX_SELF_WRAP_STATES
            && let Some(target) = states.keys().copied().find(|&s| {
                s != 0
                    && self_cnt.get(&s).copied().unwrap_or(0) >= 1
                    && states.get(&s).is_some_and(|b| rs_all_paths_term(b))
            })
            && let Some(tbody) = states.get_mut(&target)
        {
            let lbl = format!("sm_{sid_tag}_l{next_loop}");
            next_loop += 1;
            let mut inner = core::mem::take(tbody);
            rewrite_sm_self_continue(&mut inner, target, &lbl);
            *tbody = vec![RsStmt::LabeledLoop {
                label: lbl,
                body: inner,
            }];
            work_arms = optimize_sm_states(states, 0);
            if !did_split {
                arms.clone_from(&work_arms);
            }
            states = work_arms.iter().cloned().collect();
            skipped_self.clear();
            skipped_scc.clear();
            changed = true;
        }
        if !changed {
            break;
        }
    }

    if work_arms.len() == 1 && !rs_uses_cfg_or_interior_break(&work_arms[0].1) {
        return Some(strip_break_sm(work_arms[0].1.clone()));
    }

    // 3. Kahn topological sort (ignoring self-edges `s -> s`, which become `'sm_l{pos}: loop`,
    //    and optionally wrapping the entire SM in `'sm_entry: loop` when non-entry states branch
    //    back to entry state `0` so `indeg[0]` becomes `0`).
    let known_ids: BTreeSet<u32> = work_arms.iter().map(|(id, _)| *id).collect();
    let has_entry_back = work_arms.iter().any(|(id, body)| {
        *id != 0 && {
            let mut ts = Vec::new();
            collect_sm_targets(body, &mut ts);
            ts.contains(&0)
        }
    });
    let mut indeg: BTreeMap<u32, usize> = work_arms.iter().map(|(id, _)| (*id, 0)).collect();
    let mut adj: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    let mut has_self: BTreeSet<u32> = BTreeSet::new();
    for (id, body) in &work_arms {
        let mut ts = Vec::new();
        collect_sm_targets(body, &mut ts);
        for t in ts {
            if !known_ids.contains(&t) {
                return None;
            }
            if has_entry_back && t == 0 {
                continue;
            }
            if t == *id {
                has_self.insert(*id);
                continue;
            }
            if adj.entry(*id).or_default().insert(t) {
                *indeg.entry(t).or_insert(0) += 1;
            }
        }
    }
    if indeg.get(&0).copied().unwrap_or(1) != 0 {
        return None;
    }
    let mut ready: BTreeSet<u32> = indeg
        .iter()
        .filter_map(|(&k, &d)| (d == 0).then_some(k))
        .collect();
    let mut topo = Vec::with_capacity(work_arms.len());
    while let Some(u) = ready.pop_first() {
        topo.push(u);
        if let Some(nbrs) = adj.get(&u) {
            for &v in nbrs {
                if let Some(d) = indeg.get_mut(&v) {
                    *d = d.saturating_sub(1);
                    if *d == 0 {
                        ready.insert(v);
                    }
                }
            }
        }
    }
    if topo.len() != work_arms.len() || topo[0] != 0 {
        return None;
    }
    let body_map: BTreeMap<u32, &Vec<RsStmt>> = work_arms.iter().map(|(id, b)| (*id, b)).collect();
    // Bail out if any arm can fall off without terminating (in `match __cfg_state`, falling off
    // re-enters the same state rather than falling through to `topo[pos + 1]`).
    if !topo.iter().all(|sid| rs_all_paths_term(body_map[sid])) {
        return None;
    }
    let mut lbl_for: BTreeMap<u32, String> = BTreeMap::new();
    for (pos, &sid) in topo.iter().enumerate().skip(1) {
        lbl_for.insert(sid, format!("sm_{sid_tag}_s{pos}"));
    }
    let entry_lbl = format!("sm_{sid_tag}_entry");
    let exit_lbl = if has_entry_back {
        entry_lbl.clone()
    } else {
        format!("sm_{sid_tag}_exit")
    };
    let mut needs_exit = false;
    let mut cur: Vec<RsStmt> = Vec::new();
    for (pos, &sid) in topo.iter().enumerate() {
        if pos > 0 {
            cur = vec![RsStmt::LabeledBlock {
                label: lbl_for[&sid].clone(),
                body: cur,
            }];
        }
        let mut st = body_map[&sid].clone();
        if has_entry_back {
            rewrite_sm_self_continue(&mut st, 0, &entry_lbl);
        }
        let is_last = !has_entry_back && pos + 1 == topo.len();
        let next_lbl = topo.get(pos + 1).map(|nid| lbl_for[nid].as_str());
        if has_self.contains(&sid) {
            let loop_lbl = format!("sm_{sid_tag}_l{next_loop}");
            next_loop += 1;
            rewrite_sm_self_continue(&mut st, sid, &loop_lbl);
            rewrite_dag_jumps(&mut st, &lbl_for, &exit_lbl, &mut needs_exit, false, None);
            cur.push(RsStmt::LabeledLoop {
                label: loop_lbl,
                body: st,
            });
        } else {
            rewrite_dag_jumps(
                &mut st,
                &lbl_for,
                &exit_lbl,
                &mut needs_exit,
                is_last,
                next_lbl,
            );
            cur.extend(st);
        }
    }
    if has_entry_back {
        cur = vec![RsStmt::LabeledLoop {
            label: entry_lbl,
            body: cur,
        }];
    } else if needs_exit {
        cur = vec![RsStmt::LabeledBlock {
            label: exit_lbl,
            body: cur,
        }];
    }
    Some(cur)
}

fn rewrite_sm_self_continue(stmts: &mut [RsStmt], target: u32, lbl: &str) {
    for s in stmts {
        match s {
            RsStmt::SetStateContinue(t) if *t == target => {
                *s = RsStmt::Continue(Some(lbl.to_string()))
            }
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                rewrite_sm_self_continue(then_body, target, lbl);
                if let Some(eb) = else_body {
                    rewrite_sm_self_continue(eb, target, lbl);
                }
            }
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms {
                    rewrite_sm_self_continue(b, target, lbl);
                }
                if let Some(d) = default {
                    rewrite_sm_self_continue(d, target, lbl);
                }
            }
            RsStmt::ForRange { body, .. }
            | RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::Block(body)
            | RsStmt::LabeledBlock { body, .. }
            | RsStmt::LabeledLoop { body, .. } => rewrite_sm_self_continue(body, target, lbl),
            _ => {}
        }
    }
}

fn rewrite_dag_jumps(
    stmts: &mut Vec<RsStmt>,
    lbl_for: &BTreeMap<u32, String>,
    exit_lbl: &str,
    needs_exit: &mut bool,
    at_tail_of_last: bool,
    fallthrough_lbl: Option<&str>,
) {
    let mut keep = vec![true; stmts.len()];
    let n = stmts.len();
    for i in 0..n {
        let is_end = i + 1 == n;
        match &mut stmts[i] {
            RsStmt::SetStateContinue(t) => {
                let lbl = &lbl_for[t];
                if is_end && fallthrough_lbl == Some(lbl.as_str()) {
                    keep[i] = false;
                } else {
                    stmts[i] = RsStmt::Break(Some(lbl.clone()));
                }
            }
            RsStmt::BreakStateMachine => {
                if is_end && at_tail_of_last {
                    keep[i] = false;
                } else {
                    *needs_exit = true;
                    stmts[i] = RsStmt::Break(Some(exit_lbl.to_string()));
                }
            }
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                rewrite_dag_jumps(
                    then_body,
                    lbl_for,
                    exit_lbl,
                    needs_exit,
                    at_tail_of_last && is_end,
                    if is_end { fallthrough_lbl } else { None },
                );
                if let Some(eb) = else_body {
                    rewrite_dag_jumps(
                        eb,
                        lbl_for,
                        exit_lbl,
                        needs_exit,
                        at_tail_of_last && is_end,
                        if is_end { fallthrough_lbl } else { None },
                    );
                }
            }
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms {
                    rewrite_dag_jumps(b, lbl_for, exit_lbl, needs_exit, false, None);
                }
                if let Some(d) = default {
                    rewrite_dag_jumps(d, lbl_for, exit_lbl, needs_exit, false, None);
                }
            }
            RsStmt::ForRange { body, .. }
            | RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::Block(body)
            | RsStmt::LabeledBlock { body, .. }
            | RsStmt::LabeledLoop { body, .. } => {
                rewrite_dag_jumps(body, lbl_for, exit_lbl, needs_exit, false, None);
            }
            _ => {}
        }
    }
    let mut idx = 0usize;
    stmts.retain(|_| {
        let k = keep[idx];
        idx += 1;
        k
    });
}

fn has_any_unlabeled_bc(stmts: &[RsStmt], d: usize) -> bool {
    if d > 128 {
        return true;
    }
    stmts.iter().any(|s| match s {
        RsStmt::Break(None) | RsStmt::Continue(None) => true,
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => {
            has_any_unlabeled_bc(then_body, d + 1)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| has_any_unlabeled_bc(eb, d + 1))
        }
        RsStmt::Block(b) | RsStmt::LabeledBlock { body: b, .. } => has_any_unlabeled_bc(b, d + 1),
        RsStmt::Switch { arms, default, .. } => {
            arms.iter().any(|(_, b)| has_any_unlabeled_bc(b, d + 1))
                || default
                    .as_deref()
                    .is_some_and(|df| has_any_unlabeled_bc(df, d + 1))
        }
        _ => false,
    })
}

fn has_break_to_label(stmts: &[RsStmt], target: &str, in_inner_loop: bool, depth: usize) -> bool {
    if depth > 128 {
        return true;
    }
    stmts.iter().any(|s| match s {
        RsStmt::Break(None) => !in_inner_loop,
        RsStmt::Break(Some(l)) => l == target,
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => {
            has_break_to_label(then_body, target, in_inner_loop, depth + 1)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| has_break_to_label(eb, target, in_inner_loop, depth + 1))
        }
        RsStmt::Switch { arms, default, .. } => {
            arms.iter()
                .any(|(_, b)| has_break_to_label(b, target, in_inner_loop, depth + 1))
                || default
                    .as_deref()
                    .is_some_and(|df| has_break_to_label(df, target, in_inner_loop, depth + 1))
        }
        RsStmt::Block(b) => has_break_to_label(b, target, in_inner_loop, depth + 1),
        RsStmt::LabeledBlock { label, body } => {
            label != target && has_break_to_label(body, target, in_inner_loop, depth + 1)
        }
        RsStmt::LabeledLoop { label, body } => {
            label != target && has_break_to_label(body, target, true, depth + 1)
        }
        RsStmt::While { body, .. }
        | RsStmt::DoWhile { body, .. }
        | RsStmt::ForRange { body, .. } => has_break_to_label(body, target, true, depth + 1),
        RsStmt::StateMachine { arms } => arms
            .iter()
            .any(|(_, b)| has_break_to_label(b, target, true, depth + 1)),
        _ => false,
    })
}

fn rs_all_paths_term(stmts: &[RsStmt]) -> bool {
    fn rec(stmts: &[RsStmt], depth: usize) -> bool {
        if depth > 128 {
            return false;
        }
        match stmts.last() {
            Some(s) if rs_is_term(s) => true,
            Some(RsStmt::If {
                then_body,
                else_body: Some(eb),
                ..
            }) => rec(then_body, depth + 1) && rec(eb, depth + 1),
            Some(RsStmt::Block(b)) => rec(b, depth + 1),
            Some(RsStmt::LabeledLoop { label, body }) => !has_break_to_label(body, label, false, 0),
            _ => false,
        }
    }
    rec(stmts, 0)
}

use crate::rust_sm_util::{
    alpha_rename_sm_labels, compute_sm_reach, decode_scc_edges, encode_scc_edges,
    find_single_entry_scc, has_sm_ext_label, is_sm_dag_modulo_entry, rewrite_sm_target_to_break,
    rs_contains_loop,
};
pub(crate) use crate::rust_sm_util::{
    fix_labeled_block_exits, has_unlabeled_bc_under_lblock, replace_ast_bc_with_gotos,
    rs_stmt_count, stmts_have_unscoped_bc, wrap_labeled_while,
};
