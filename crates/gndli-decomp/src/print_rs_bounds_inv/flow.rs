// SPDX-License-Identifier: MIT OR Apache-2.0
//! Flow-sensitive statement/loop abstract interpretation and inductive loop-invariant
//! verification for [`super`].

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{AstExpr, AstExprKind};
use crate::print_rs::RsCtx;
use crate::print_rs_bounds::{
    RsRangeState, SentinelRange, URange, eval_urange_in, refine_from_cond, update_for_assign,
};
use crate::rust_goto_lower::RsStmt;

use super::{FlowExits, join_map, join_opt, join_states, unsigned_bits_ctx};

const MAX_FLOW_DEPTH: usize = 24;
const MAX_INV_DEPTH: usize = 3;
const MAX_INV_ROUNDS: usize = 8;
const MAX_CAND_BOUNDS: usize = 6;

fn kill_exits(ex: &mut FlowExits, names: &BTreeSet<String>) {
    if names.is_empty() {
        return;
    }
    for st in ex.breaks.values_mut() {
        st.kill_all(names);
    }
    for st in ex.conts.values_mut() {
        st.kill_all(names);
    }
    if let Some(st) = &mut ex.unlabeled_break {
        st.kill_all(names);
    }
    if let Some(st) = &mut ex.unlabeled_cont {
        st.kill_all(names);
    }
}

fn merge_all_exits(outer: &mut FlowExits, mut inner: FlowExits) {
    if let Some(ub) = inner.unlabeled_break.take() {
        join_opt(&mut outer.unlabeled_break, ub);
    }
    if let Some(uc) = inner.unlabeled_cont.take() {
        join_opt(&mut outer.unlabeled_cont, uc);
    }
    forward_outer_exits(outer, inner, None);
}

fn top_vardecl_names(stmts: &[RsStmt]) -> BTreeSet<String> {
    stmts
        .iter()
        .filter_map(|s| match s {
            RsStmt::VarDecl { var, .. } => Some(var.name.clone()),
            _ => None,
        })
        .collect()
}

pub(super) fn collect_declared_vars(
    stmts: &[RsStmt],
    out: &mut BTreeMap<String, usize>,
    d: usize,
) -> bool {
    if d > MAX_FLOW_DEPTH {
        return false;
    }
    for s in stmts {
        let ok = match s {
            RsStmt::VarDecl { var, .. } => {
                *out.entry(var.name.clone()).or_insert(0) += 1;
                true
            }
            RsStmt::ForRange { var, body, .. } => {
                *out.entry(var.name.clone()).or_insert(0) += 1;
                collect_declared_vars(body, out, d + 1)
            }
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_declared_vars(then_body, out, d + 1)
                    && else_body
                        .as_deref()
                        .is_none_or(|eb| collect_declared_vars(eb, out, d + 1))
            }
            RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::Block(body)
            | RsStmt::LabeledBlock { body, .. }
            | RsStmt::LabeledLoop { body, .. } => collect_declared_vars(body, out, d + 1),
            RsStmt::Switch { arms, default, .. } => {
                arms.iter()
                    .all(|(_, b)| collect_declared_vars(b, out, d + 1))
                    && default
                        .as_deref()
                        .is_none_or(|df| collect_declared_vars(df, out, d + 1))
            }
            RsStmt::StateMachine { .. } => false,
            _ => true,
        };
        if !ok {
            return false;
        }
    }
    true
}

/// Advance `state` across a scoped sequential slice, killing any locally declared `VarDecl` names
/// on fallthrough and on every recorded exit so shadowed bindings never leak into outer scopes.
pub(crate) fn advance_seq_flow(
    stmts: &[RsStmt],
    mut state: RsRangeState,
    base_ctx: &RsCtx<'_>,
    exits: &mut FlowExits,
    depth: usize,
    inv_depth: usize,
) -> Option<RsRangeState> {
    if depth > MAX_FLOW_DEPTH {
        exits.aborted = true;
        let mods = crate::print_rs_prec::collect_mutated_rs_vars(stmts, base_ctx.env);
        state.kill_all(&mods);
        return Some(state);
    }
    let mut local_ex = FlowExits::default();
    let mut scoped = BTreeSet::new();
    let mut fall = Some(state);
    for s in stmts {
        let Some(cur) = fall else {
            break;
        };
        if let RsStmt::VarDecl { var, .. } = s {
            scoped.insert(var.name.clone());
        }
        fall = advance_stmt_flow(s, cur, base_ctx, &mut local_ex, depth, inv_depth);
    }
    if !scoped.is_empty() {
        if let Some(ref mut fs) = fall {
            fs.kill_all(&scoped);
        }
        kill_exits(&mut local_ex, &scoped);
    }
    merge_all_exits(exits, local_ex);
    fall
}

pub(crate) fn advance_stmt_flow(
    stmt: &RsStmt,
    mut state: RsRangeState,
    base_ctx: &RsCtx<'_>,
    exits: &mut FlowExits,
    depth: usize,
    inv_depth: usize,
) -> Option<RsRangeState> {
    if depth > MAX_FLOW_DEPTH {
        exits.aborted = true;
        let mods = crate::print_rs_prec::collect_mutated_rs_vars(
            core::slice::from_ref(stmt),
            base_ctx.env,
        );
        state.kill_all(&mods);
        return Some(state);
    }
    match stmt {
        RsStmt::Assign { lhs, rhs } => {
            if let AstExprKind::Var(n) = &lhs.kind {
                let snap = state.clone();
                let sctx = base_ctx.with_ranges(&snap);
                let ty = sctx.effective_ty(lhs);
                update_for_assign(n, &ty, Some(rhs), &mut state, &sctx);
            }
            Some(state)
        }
        RsStmt::VarDecl { var, init } => {
            if base_ctx.env.get(&var.name) == Some(&var.ty) {
                let snap = state.clone();
                let sctx = base_ctx.with_ranges(&snap);
                update_for_assign(&var.name, &var.ty, init.as_ref(), &mut state, &sctx);
            } else {
                state.kill_var(&var.name);
            }
            Some(state)
        }
        RsStmt::Return(_) => None,
        RsStmt::Break(lbl) => {
            exits.record_break(lbl.as_deref(), state);
            None
        }
        RsStmt::Continue(lbl) => {
            exits.record_cont(lbl.as_deref(), state);
            None
        }
        RsStmt::BreakStateMachine | RsStmt::SetStateContinue(_) => {
            exits.aborted = true;
            None
        }
        RsStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            let sctx = base_ctx.with_ranges(&state);
            let mut ts = state.clone();
            refine_from_cond(cond, true, &mut ts, &sctx);
            let mut es = state.clone();
            refine_from_cond(cond, false, &mut es, &sctx);
            let t_out = advance_seq_flow(then_body, ts, base_ctx, exits, depth + 1, inv_depth);
            let e_out = match else_body {
                Some(eb) => advance_seq_flow(eb, es, base_ctx, exits, depth + 1, inv_depth),
                None => Some(es),
            };
            match (t_out, e_out) {
                (Some(a), Some(b)) => Some(join_states(&a, &b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            }
        }
        RsStmt::Block(b) => advance_seq_flow(b, state, base_ctx, exits, depth + 1, inv_depth),
        RsStmt::LabeledBlock { label, body } => {
            let saved = exits.breaks.remove(label.as_str());
            let mut merged = advance_seq_flow(body, state, base_ctx, exits, depth + 1, inv_depth);
            if let Some(bs) = exits.breaks.remove(label.as_str()) {
                join_opt(&mut merged, bs);
            }
            if let Some(prev) = saved {
                exits.breaks.insert(label.clone(), prev);
            }
            merged
        }
        RsStmt::Switch { arms, default, .. } => {
            let mut merged: Option<RsRangeState> = None;
            for (_, b) in arms {
                if let Some(o) =
                    advance_seq_flow(b, state.clone(), base_ctx, exits, depth + 1, inv_depth)
                {
                    join_opt(&mut merged, o);
                }
            }
            match default {
                Some(df) => {
                    if let Some(o) =
                        advance_seq_flow(df, state, base_ctx, exits, depth + 1, inv_depth)
                    {
                        join_opt(&mut merged, o);
                    }
                }
                None => join_opt(&mut merged, state),
            }
            merged
        }
        RsStmt::ForRange {
            var,
            start,
            end,
            inclusive,
            body,
        } => {
            let pre = state.clone();
            let mods = crate::print_rs_prec::collect_mutated_rs_vars(body, base_ctx.env);
            state.kill_all(&mods);
            // Record `best = sentinel; for i in s..e { ... best = i; }` sentinel-or-range facts.
            let sctx = base_ctx.with_ranges(&pre);
            if base_ctx.env.get(&var.name) == Some(&var.ty)
                && let Some(wb) =
                    unsigned_bits_ctx(&var.ty, &sctx).filter(|&b| (8..=64).contains(&b))
                && let (Some(sr), Some(er)) = (
                    eval_urange_in(start, wb, &sctx, 0),
                    eval_urange_in(end, wb, &sctx, 0),
                )
            {
                let hi = if *inclusive {
                    er.hi
                } else {
                    er.hi.saturating_sub(1)
                };
                if sr.lo <= hi {
                    let iv_r = URange { lo: sr.lo, hi };
                    for m in &mods {
                        if m == &var.name || base_ctx.addr_taken.contains(m) {
                            continue;
                        }
                        if let Some(&pr) = pre.ranges.get(m)
                            && pr.lo == pr.hi
                            && base_ctx
                                .env
                                .get(m)
                                .and_then(|t| unsigned_bits_ctx(t, &sctx))
                                == Some(wb)
                            && all_assigns_are_var(body, m, &var.name, 0)
                        {
                            state.sentinel.insert(
                                m.clone(),
                                SentinelRange {
                                    sentinel: pr.lo,
                                    inner: iv_r,
                                },
                            );
                        }
                    }
                }
            }
            // Conservatively propagate any labeled exits out of the `for` body (killing `var.name`
            // on entry and on exit so a shadowed loop IV never leaks into/from outer scopes).
            let mut inner_ex = FlowExits::default();
            let mut bstate = state.clone();
            bstate.kill_var(&var.name);
            let _fall = advance_seq_flow(
                body,
                bstate,
                base_ctx,
                &mut inner_ex,
                depth + 1,
                inv_depth + 1,
            );
            let mut iv_set = BTreeSet::new();
            iv_set.insert(var.name.clone());
            kill_exits(&mut inner_ex, &iv_set);
            forward_outer_exits(exits, inner_ex, None);
            Some(state)
        }
        RsStmt::While { cond, body } => {
            let spec = LoopSpec {
                body,
                while_cond: Some(cond),
                do_cond: None,
                loop_lbl: None,
            };
            summarize_loop(&state, &spec, base_ctx, exits, depth, inv_depth)
        }
        RsStmt::DoWhile { body, cond } => {
            let spec = LoopSpec {
                body,
                while_cond: None,
                do_cond: Some(cond),
                loop_lbl: None,
            };
            summarize_loop(&state, &spec, base_ctx, exits, depth, inv_depth)
        }
        RsStmt::LabeledLoop { label, body } => {
            let spec = LoopSpec {
                body,
                while_cond: None,
                do_cond: None,
                loop_lbl: Some(label.as_str()),
            };
            summarize_loop(&state, &spec, base_ctx, exits, depth, inv_depth)
        }
        RsStmt::StateMachine { arms } => {
            exits.aborted = true;
            for (_, b) in arms {
                let mods = crate::print_rs_prec::collect_mutated_rs_vars(b, base_ctx.env);
                state.kill_all(&mods);
            }
            Some(state)
        }
        _ => Some(state),
    }
}

fn forward_outer_exits(outer: &mut FlowExits, inner: FlowExits, own_lbl: Option<&str>) {
    if inner.aborted {
        outer.aborted = true;
    }
    for (k, v) in inner.breaks {
        if own_lbl != Some(k.as_str()) {
            join_map(&mut outer.breaks, &k, v);
        }
    }
    for (k, v) in inner.conts {
        if own_lbl != Some(k.as_str()) {
            join_map(&mut outer.conts, &k, v);
        }
    }
}

fn all_assigns_are_var(stmts: &[RsStmt], target: &str, src_var: &str, d: usize) -> bool {
    if d > MAX_FLOW_DEPTH {
        return false;
    }
    stmts.iter().all(|s| match s {
        RsStmt::Assign { lhs, rhs } if matches!(&lhs.kind, AstExprKind::Var(n) if n == target) => {
            matches!(&rhs.kind, AstExprKind::Var(n) if n == src_var)
        }
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => {
            all_assigns_are_var(then_body, target, src_var, d + 1)
                && else_body
                    .as_deref()
                    .is_none_or(|eb| all_assigns_are_var(eb, target, src_var, d + 1))
        }
        RsStmt::Block(b) | RsStmt::LabeledBlock { body: b, .. } => {
            all_assigns_are_var(b, target, src_var, d + 1)
        }
        RsStmt::VarDecl { var, .. } => var.name != src_var && var.name != target,
        RsStmt::ForRange { var, body, .. } => {
            var.name != src_var
                && var.name != target
                && all_assigns_are_var(body, target, src_var, d + 1)
        }
        RsStmt::While { body, .. }
        | RsStmt::DoWhile { body, .. }
        | RsStmt::LabeledLoop { body, .. } => all_assigns_are_var(body, target, src_var, d + 1),
        RsStmt::Switch { arms, default, .. } => {
            arms.iter()
                .all(|(_, b)| all_assigns_are_var(b, target, src_var, d + 1))
                && default
                    .as_deref()
                    .is_none_or(|df| all_assigns_are_var(df, target, src_var, d + 1))
        }
        RsStmt::StateMachine { .. } => false,
        _ => true,
    })
}

pub(super) struct LoopSpec<'a> {
    pub(super) body: &'a [RsStmt],
    pub(super) while_cond: Option<&'a AstExpr>,
    pub(super) do_cond: Option<&'a AstExpr>,
    pub(super) loop_lbl: Option<&'a str>,
}

fn summarize_loop(
    pre: &RsRangeState,
    spec: &LoopSpec<'_>,
    base_ctx: &RsCtx<'_>,
    outer_exits: &mut FlowExits,
    depth: usize,
    inv_depth: usize,
) -> Option<RsRangeState> {
    let body = spec.body;
    let while_cond = spec.while_cond;
    let do_cond = spec.do_cond;
    let loop_lbl = spec.loop_lbl;
    let mods = crate::print_rs_prec::collect_mutated_rs_vars(body, base_ctx.env);
    let mut base_inv = pre.clone();
    base_inv.kill_all(&mods);
    if inv_depth < MAX_INV_DEPTH && depth < MAX_FLOW_DEPTH {
        seed_inductive_inner(pre, spec, &mods, base_ctx, &mut base_inv, inv_depth + 1);
    }
    let mut b_entry = base_inv.clone();
    let mut exit_st: Option<RsRangeState> = None;
    if let Some(wc) = while_cond
        && !matches!(wc.kind, AstExprKind::BoolLit(true))
    {
        let ictx = base_ctx.with_ranges(&base_inv);
        let mut f = base_inv.clone();
        refine_from_cond(wc, false, &mut f, &ictx);
        join_opt(&mut exit_st, f);
        refine_from_cond(wc, true, &mut b_entry, &ictx);
    }
    let mut inner_ex = FlowExits::default();
    let fall = advance_seq_flow(
        body,
        b_entry,
        base_ctx,
        &mut inner_ex,
        depth + 1,
        inv_depth + 1,
    );
    if let Some(dc) = do_cond
        && let Some(fs) = fall
    {
        let fctx = base_ctx.with_ranges(&fs);
        let mut f = fs.clone();
        refine_from_cond(dc, false, &mut f, &fctx);
        f.kill_all(&top_vardecl_names(body));
        join_opt(&mut exit_st, f);
    }
    if let Some(ub) = inner_ex.unlabeled_break.take() {
        join_opt(&mut exit_st, ub);
    }
    if let Some(lbl) = loop_lbl
        && let Some(lb) = inner_ex.breaks.remove(lbl)
    {
        join_opt(&mut exit_st, lb);
    }
    let aborted = inner_ex.aborted;
    forward_outer_exits(outer_exits, inner_ex, loop_lbl);
    if aborted {
        let mut fallback = pre.clone();
        fallback.kill_all(&mods);
        return Some(fallback);
    }
    exit_st
}

/// Seed sound inductive invariants (signed counters, `ge`/`gt`, `ptr_min_off`, and verified
/// `URange` bounds) for a loop, augmenting `out` (already stripped of `mods`).
pub(crate) fn seed_inductive_loop_bounds(
    pre: &RsRangeState,
    body: &[RsStmt],
    while_cond: Option<&AstExpr>,
    do_cond: Option<&AstExpr>,
    loop_lbl: Option<&str>,
    ctx: &RsCtx<'_>,
    out: &mut RsRangeState,
) {
    let mods = crate::print_rs_prec::collect_mutated_rs_vars(body, ctx.env);
    let spec = LoopSpec {
        body,
        while_cond,
        do_cond,
        loop_lbl,
    };
    super::seed::seed_signed_counter_and_secondaries(pre, &spec, ctx, out);
    super::seed::seed_expr_bounded_unit_iv(pre, &spec, &mods, ctx, out);
    super::seed::seed_ptr_array_loop_secondaries(pre, &spec, &mods, ctx, out);
    seed_inductive_inner(pre, &spec, &mods, ctx, out, 0);
}

fn seed_inductive_inner(
    pre: &RsRangeState,
    spec: &LoopSpec<'_>,
    mods: &BTreeSet<String>,
    ctx: &RsCtx<'_>,
    out: &mut RsRangeState,
    inv_depth: usize,
) {
    if inv_depth > MAX_INV_DEPTH {
        return;
    }
    // Collect candidate `ge`, `gt`, and `ptr_min_off` facts that already hold in `pre`.
    let mut cand_ge: BTreeSet<(String, String)> = BTreeSet::new();
    let mut cand_gt: BTreeSet<(String, String)> = BTreeSet::new();
    for (a, b) in &pre.ge {
        if (mods.contains(a) || mods.contains(b)) && !out.ge.contains(&(a.clone(), b.clone())) {
            cand_ge.insert((a.clone(), b.clone()));
        }
    }
    for (a, b) in &pre.gt {
        if (mods.contains(a) || mods.contains(b)) && !out.gt.contains(&(a.clone(), b.clone())) {
            cand_gt.insert((a.clone(), b.clone()));
        }
    }
    // Also synthesize `ge`/`gt` between a modified var and an invariant var from `pre.ranges`.
    for m in mods {
        if ctx.addr_taken.contains(m) {
            continue;
        }
        let Some(&mr) = pre.ranges.get(m) else {
            continue;
        };
        let Some(mw) = ctx.env.get(m).and_then(|t| unsigned_bits_ctx(t, ctx)) else {
            continue;
        };
        for (k, &kr) in &pre.ranges {
            if k == m || mods.contains(k) || ctx.addr_taken.contains(k) {
                continue;
            }
            if ctx.env.get(k).and_then(|t| unsigned_bits_ctx(t, ctx)) != Some(mw) {
                continue;
            }
            if mr.hi < kr.lo {
                cand_gt.insert((k.clone(), m.clone()));
                cand_ge.insert((k.clone(), m.clone()));
            } else if mr.hi <= kr.lo {
                cand_ge.insert((k.clone(), m.clone()));
            }
        }
    }
    let mut cand_pmo: BTreeMap<String, u64> = BTreeMap::new();
    for m in mods {
        if let Some(&mo) = pre.ptr_min_off.get(m)
            && mo > 0
        {
            cand_pmo.insert(m.clone(), mo);
        }
    }
    // Collect candidate `URange`s for modified unsigned vars (countdown `[1, hi]` and guard bounds).
    let mut guard_consts: BTreeSet<u128> = BTreeSet::new();
    collect_guard_consts(spec.body, &mut guard_consts, 0);
    for r in out.ranges.values() {
        if guard_consts.len() < MAX_CAND_BOUNDS * 2 && r.hi > 0 {
            guard_consts.insert(r.hi);
        }
    }
    let mut cand_ranges: BTreeMap<String, URange> = BTreeMap::new();
    for m in mods {
        if ctx.addr_taken.contains(m) || out.ranges.contains_key(m) {
            continue;
        }
        let Some(&mr) = pre.ranges.get(m) else {
            continue;
        };
        let Some(mw) = ctx
            .env
            .get(m)
            .and_then(|t| unsigned_bits_ctx(t, ctx))
            .filter(|&b| (8..=64).contains(&b))
        else {
            continue;
        };
        let mask = gndli_ir::bit_mask(mw);
        // Prefer countdown `[1, mr.hi]` when `mr.lo >= 1` and `1` is in guards.
        if mr.lo >= 1 && mr.hi < mask && guard_consts.contains(&1) {
            cand_ranges.insert(m.clone(), URange { lo: 1, hi: mr.hi });
        } else if mr.lo >= 1 && mr.hi == mask {
            cand_ranges.insert(m.clone(), URange { lo: 1, hi: mask });
        } else {
            // Pick smallest guard constant `k > mr.hi` (try `k - 1` or `k`), or preserve `lo >= 1`.
            let mut seeded_any = false;
            for &k in guard_consts.iter().take(MAX_CAND_BOUNDS * 2) {
                if k > mr.hi && k < mask {
                    let hi = (k - 1).max(mr.hi);
                    cand_ranges.insert(m.clone(), URange { lo: 0, hi });
                    seeded_any = true;
                    break;
                }
            }
            if !seeded_any && mr.lo >= 1 {
                cand_ranges.insert(m.clone(), URange { lo: 1, hi: mask });
            }
        }
    }
    // Greatest-fixpoint verification: drop any candidate violated by a back-edge.
    if cand_ge.is_empty() && cand_gt.is_empty() && cand_pmo.is_empty() && cand_ranges.is_empty() {
        return;
    }
    let mut widen_cnt: BTreeMap<String, usize> = BTreeMap::new();
    for _ in 0..MAX_INV_ROUNDS {
        let mut trial = out.clone();
        for (k, &r) in &cand_ranges {
            trial.ranges.insert(k.clone(), r);
        }
        trial.ge.extend(cand_ge.iter().cloned());
        trial.gt.extend(cand_gt.iter().cloned());
        for (k, &mo) in &cand_pmo {
            trial.ptr_min_off.insert(k.clone(), mo);
        }
        let Some(back) = eval_loop_back_edge(&trial, spec, ctx, inv_depth) else {
            return;
        };
        let mut shrunk = false;
        let prev_ge = cand_ge.len();
        cand_ge.retain(|p| back.ge.contains(p));
        let prev_gt = cand_gt.len();
        cand_gt.retain(|p| back.gt.contains(p));
        let prev_pmo = cand_pmo.len();
        cand_pmo.retain(|k, &mut mo| back.ptr_min_off.get(k).is_some_and(|&bm| bm >= mo));
        if cand_ge.len() != prev_ge || cand_gt.len() != prev_gt || cand_pmo.len() != prev_pmo {
            shrunk = true;
        }
        let keys: Vec<String> = cand_ranges.keys().cloned().collect();
        for k in keys {
            let cr = cand_ranges[&k];
            let ok = back
                .ranges
                .get(&k)
                .is_some_and(|br| br.lo >= cr.lo && br.hi <= cr.hi);
            if !ok {
                shrunk = true;
                // One chance to widen `hi` to the next guard constant (e.g. `k - 1` -> `k` for `<= k`).
                let mw = ctx
                    .env
                    .get(&k)
                    .and_then(|t| unsigned_bits_ctx(t, ctx))
                    .unwrap_or(64);
                let mask = gndli_ir::bit_mask(mw);
                let mr = pre.ranges[&k];
                let wc = widen_cnt.entry(k.clone()).or_insert(0);
                *wc += 1;
                if *wc <= MAX_CAND_BOUNDS
                    && let Some(&nk) = guard_consts
                        .iter()
                        .find(|&&g| g > cr.hi && g >= mr.hi && g < mask)
                {
                    cand_ranges.insert(
                        k,
                        URange {
                            lo: mr.lo.min(cr.lo),
                            hi: nk,
                        },
                    );
                } else if mr.lo >= 1 && cr.hi < mask && *wc <= MAX_CAND_BOUNDS + 1 {
                    // Fallback: try proving pure non-zero lower bound `[1, mask]`.
                    cand_ranges.insert(k, URange { lo: 1, hi: mask });
                } else {
                    cand_ranges.remove(&k);
                }
            }
        }
        if !shrunk {
            for (k, r) in cand_ranges {
                let mw = ctx
                    .env
                    .get(&k)
                    .and_then(|t| unsigned_bits_ctx(t, ctx))
                    .unwrap_or(64);
                out.set_range(&k, r, mw);
            }
            out.ge.extend(cand_ge);
            out.gt.extend(cand_gt);
            for (k, mo) in cand_pmo {
                out.ptr_min_off.insert(k, mo);
            }
            // Also tighten `m.hi` from proven `gt(b, m)` / `ge(b, m)`!
            let ge_snap: Vec<(String, String)> = out.ge.iter().cloned().collect();
            for (b, m) in ge_snap {
                if let Some(mw) = ctx.env.get(&m).and_then(|t| unsigned_bits_ctx(t, ctx)) {
                    let bhi = out
                        .ranges
                        .get(&b)
                        .map_or_else(|| gndli_ir::bit_mask(mw), |r| r.hi);
                    if out.gt.contains(&(b, m.clone())) && bhi > 0 {
                        out.tighten_hi(&m, bhi - 1, mw);
                    } else {
                        out.tighten_hi(&m, bhi, mw);
                    }
                }
            }
            return;
        }
        if cand_ge.is_empty() && cand_gt.is_empty() && cand_pmo.is_empty() && cand_ranges.is_empty()
        {
            return;
        }
    }
}

fn eval_loop_back_edge(
    trial: &RsRangeState,
    spec: &LoopSpec<'_>,
    ctx: &RsCtx<'_>,
    inv_depth: usize,
) -> Option<RsRangeState> {
    let mut entry = trial.clone();
    if let Some(wc) = spec.while_cond
        && !matches!(wc.kind, AstExprKind::BoolLit(true))
    {
        let tctx = ctx.with_ranges(trial);
        refine_from_cond(wc, true, &mut entry, &tctx);
    }
    let mut exits = FlowExits::default();
    let fall = advance_seq_flow(spec.body, entry, ctx, &mut exits, 0, inv_depth + 1);
    if exits.aborted {
        return None;
    }
    let mut back: Option<RsRangeState> = None;
    if let Some(mut fs) = fall {
        if let Some(dc) = spec.do_cond {
            let fctx = ctx.with_ranges(&fs);
            let mut refined = fs.clone();
            refine_from_cond(dc, true, &mut refined, &fctx);
            refined.kill_all(&top_vardecl_names(spec.body));
            fs = refined;
        }
        join_opt(&mut back, fs);
    }
    if let Some(uc) = exits.unlabeled_cont {
        join_opt(&mut back, uc);
    }
    if let Some(lbl) = spec.loop_lbl
        && let Some(lc) = exits.conts.remove(lbl)
    {
        join_opt(&mut back, lc);
    }
    // Require at least one real back-edge so dead/unreachable loops aren't vacuously accepted.
    back
}

fn collect_guard_consts(stmts: &[RsStmt], out: &mut BTreeSet<u128>, d: usize) {
    if d > 8 || out.len() >= MAX_CAND_BOUNDS * 2 {
        return;
    }
    for s in stmts {
        match s {
            RsStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                if let AstExprKind::Binary { op, lhs, rhs } = &cond.kind
                    && op.is_boolean()
                {
                    if let AstExprKind::IntLit(v) = rhs.kind
                        && v > 0
                        && v <= u128::from(u32::MAX)
                    {
                        if v > 1 {
                            out.insert(v - 1);
                        }
                        out.insert(v);
                    }
                    if let AstExprKind::IntLit(v) = lhs.kind
                        && v > 0
                        && v <= u128::from(u32::MAX)
                    {
                        out.insert(v);
                    }
                }
                collect_guard_consts(then_body, out, d + 1);
                if let Some(eb) = else_body {
                    collect_guard_consts(eb, out, d + 1);
                }
            }
            RsStmt::Assign { rhs, .. } => {
                // Collect `x = ... & mask` and `x = (uK)...` upper bounds (e.g. `0xffff`).
                if let AstExprKind::Binary {
                    op: crate::ast::AstBinaryOp::BitAnd,
                    rhs: mr,
                    ..
                } = &rhs.kind
                    && let AstExprKind::IntLit(v) = mr.kind
                    && v > 0
                    && v <= u128::from(u32::MAX)
                {
                    out.insert(v);
                }
                if let AstExprKind::Cast { target, .. } = &rhs.kind
                    && let crate::ast::AstType::Int {
                        bits: tb,
                        signed: false,
                    } = target
                    && matches!(*tb, 8 | 16 | 32)
                {
                    out.insert(gndli_ir::bit_mask(*tb));
                }
            }
            RsStmt::Block(b) | RsStmt::LabeledBlock { body: b, .. } => {
                collect_guard_consts(b, out, d + 1);
            }
            _ => {}
        }
    }
}
