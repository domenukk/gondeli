// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounded control-flow, labeled-block-exit (`E0695`), SCC, and statement-equality helpers for
//! [`crate::rust_sm_opt`] and [`crate::rust_stmt_opt`].

use std::collections::{BTreeMap, BTreeSet};

use crate::ast_struct_opt::expr_struct_eq;
use crate::rust_goto_lower::RsStmt;

const MAX_SM_UTIL_DEPTH: usize = 128;

/// Return `true` if `stmts` contains an unscoped `break` (when `check_break`) or `continue`
/// (when `check_cont`) targeting an enclosing loop/switch.
pub(crate) fn stmts_have_unscoped_bc(
    stmts: &[crate::ast::AstStmt],
    check_break: bool,
    check_cont: bool,
) -> bool {
    use crate::ast::AstStmtKind;
    if !check_break && !check_cont {
        return false;
    }
    stmts.iter().any(|s| match &s.kind {
        AstStmtKind::Break => check_break,
        AstStmtKind::Continue => check_cont,
        AstStmtKind::If {
            then_body,
            else_body,
            ..
        } => {
            stmts_have_unscoped_bc(then_body, check_break, check_cont)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| stmts_have_unscoped_bc(eb, check_break, check_cont))
        }
        AstStmtKind::Block(b) => stmts_have_unscoped_bc(b, check_break, check_cont),
        AstStmtKind::Switch { arms, default, .. } => {
            check_cont
                && (arms
                    .iter()
                    .any(|a| stmts_have_unscoped_bc(&a.body, false, true))
                    || default
                        .as_deref()
                        .is_some_and(|d| stmts_have_unscoped_bc(d, false, true)))
        }
        _ => false,
    })
}

pub(crate) fn rs_stmt_count(stmts: &[RsStmt], limit: usize) -> usize {
    let mut n = 0usize;
    for s in stmts {
        n += 1;
        if n >= limit {
            return limit;
        }
        let sub = match s {
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                rs_stmt_count(then_body, limit - n)
                    + else_body
                        .as_deref()
                        .map_or(0, |eb| rs_stmt_count(eb, limit - n))
            }
            RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::ForRange { body, .. }
            | RsStmt::Block(body)
            | RsStmt::LabeledBlock { body, .. }
            | RsStmt::LabeledLoop { body, .. } => rs_stmt_count(body, limit - n),
            RsStmt::Switch { arms, default, .. } => {
                let mut acc = 0usize;
                for (_, b) in arms {
                    acc = acc.saturating_add(rs_stmt_count(b, limit.saturating_sub(n + acc)));
                    if n + acc >= limit {
                        break;
                    }
                }
                if let Some(df) = default
                    && n + acc < limit
                {
                    acc = acc.saturating_add(rs_stmt_count(df, limit.saturating_sub(n + acc)));
                }
                acc
            }
            RsStmt::StateMachine { arms } => {
                let mut acc = 0usize;
                for (_, b) in arms {
                    acc = acc.saturating_add(rs_stmt_count(b, limit.saturating_sub(n + acc)));
                    if n + acc >= limit {
                        break;
                    }
                }
                acc
            }
            _ => 0,
        };
        n = (n + sub).min(limit);
    }
    n
}

pub(crate) fn rewrite_sm_target_to_break(
    stmts: &mut [RsStmt],
    target: u32,
    lbl: &str,
    depth: usize,
) -> bool {
    if depth > MAX_SM_UTIL_DEPTH {
        return false;
    }
    for s in stmts {
        let ok = match s {
            RsStmt::SetStateContinue(t) if *t == target => {
                *s = RsStmt::Break(Some(lbl.to_string()));
                true
            }
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                rewrite_sm_target_to_break(then_body, target, lbl, depth + 1)
                    && else_body
                        .as_deref_mut()
                        .is_none_or(|eb| rewrite_sm_target_to_break(eb, target, lbl, depth + 1))
            }
            RsStmt::Switch { arms, default, .. } => {
                arms.iter_mut()
                    .all(|(_, b)| rewrite_sm_target_to_break(b, target, lbl, depth + 1))
                    && default
                        .as_deref_mut()
                        .is_none_or(|d| rewrite_sm_target_to_break(d, target, lbl, depth + 1))
            }
            RsStmt::ForRange { body, .. }
            | RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::Block(body)
            | RsStmt::LabeledBlock { body, .. }
            | RsStmt::LabeledLoop { body, .. } => {
                rewrite_sm_target_to_break(body, target, lbl, depth + 1)
            }
            _ => true,
        };
        if !ok {
            return false;
        }
    }
    true
}

/// Ensure Rust never sees `E0695` (unlabeled `break`/`continue` inside a `'lbl: { ... }` block)
/// by converting any enclosing unlabeled loop that directly surrounds such a labeled block into
/// an explicitly labeled `'loop_<n>: loop { ... }` and attaching `'loop_<n>` to its unlabeled exits.
pub(crate) fn fix_labeled_block_exits(stmts: &mut [RsStmt]) {
    let mut next_id = 0usize;
    fix_lbe_seq(stmts, &mut next_id, 0);
}

fn fix_lbe_seq(stmts: &mut [RsStmt], next_id: &mut usize, depth: usize) {
    if depth > MAX_SM_UTIL_DEPTH {
        return;
    }
    for s in stmts.iter_mut() {
        match s {
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                fix_lbe_seq(then_body, next_id, depth + 1);
                if let Some(eb) = else_body {
                    fix_lbe_seq(eb, next_id, depth + 1);
                }
            }
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms.iter_mut() {
                    fix_lbe_seq(b, next_id, depth + 1);
                }
                if let Some(d) = default {
                    fix_lbe_seq(d, next_id, depth + 1);
                }
            }
            RsStmt::Block(b) | RsStmt::LabeledBlock { body: b, .. } => {
                fix_lbe_seq(b, next_id, depth + 1);
            }
            RsStmt::LabeledLoop { label, body } => {
                if has_unlabeled_bc_under_lblock(body, false, 0) {
                    let lbl = label.clone();
                    rewrite_unlabeled_bc(body, &lbl, 0);
                }
                fix_lbe_seq(body, next_id, depth + 1);
            }
            RsStmt::ForRange { body, .. } => {
                fix_lbe_seq(body, next_id, depth + 1);
            }
            RsStmt::While { cond, body } => {
                if has_unlabeled_bc_under_lblock(body, false, 0) {
                    let lbl = format!("loop_{}", *next_id);
                    *next_id += 1;
                    let mut inner = core::mem::take(body);
                    rewrite_unlabeled_bc(&mut inner, &lbl, 0);
                    fix_lbe_seq(&mut inner, next_id, depth + 1);
                    let guard = RsStmt::If {
                        cond: cond.clone(),
                        then_body: Vec::new(),
                        else_body: Some(vec![RsStmt::Break(Some(lbl.clone()))]),
                    };
                    let mut wrapped = Vec::with_capacity(inner.len() + 1);
                    wrapped.push(guard);
                    wrapped.extend(inner);
                    *s = RsStmt::LabeledLoop {
                        label: lbl,
                        body: wrapped,
                    };
                } else {
                    fix_lbe_seq(body, next_id, depth + 1);
                }
            }
            RsStmt::DoWhile { body, cond } => {
                if has_unlabeled_bc_under_lblock(body, false, 0) {
                    let lbl = format!("loop_{}", *next_id);
                    *next_id += 1;
                    let mut inner = core::mem::take(body);
                    let cont_lbl = format!("cont_{}", *next_id);
                    *next_id += 1;
                    let has_cont = has_unlabeled_cont(&inner, 0);
                    rewrite_unlabeled_bc_split(
                        &mut inner,
                        &lbl,
                        if has_cont { &cont_lbl } else { &lbl },
                        has_cont,
                        0,
                    );
                    fix_lbe_seq(&mut inner, next_id, depth + 1);
                    let mut wrapped = if has_cont {
                        vec![RsStmt::LabeledBlock {
                            label: cont_lbl,
                            body: inner,
                        }]
                    } else {
                        inner
                    };
                    wrapped.push(RsStmt::If {
                        cond: cond.clone(),
                        then_body: Vec::new(),
                        else_body: Some(vec![RsStmt::Break(Some(lbl.clone()))]),
                    });
                    *s = RsStmt::LabeledLoop {
                        label: lbl,
                        body: wrapped,
                    };
                } else {
                    fix_lbe_seq(body, next_id, depth + 1);
                }
            }
            RsStmt::StateMachine { arms } => {
                for (_, b) in arms.iter_mut() {
                    fix_lbe_seq(b, next_id, depth + 1);
                }
            }
            _ => {}
        }
    }
}

pub(crate) fn has_unlabeled_bc_under_lblock(stmts: &[RsStmt], in_lb: bool, depth: usize) -> bool {
    if depth > MAX_SM_UTIL_DEPTH {
        return true;
    }
    stmts.iter().any(|s| match s {
        RsStmt::Break(None) | RsStmt::Continue(None) => in_lb,
        RsStmt::LabeledBlock { body, .. } => has_unlabeled_bc_under_lblock(body, true, depth + 1),
        RsStmt::Block(b) => has_unlabeled_bc_under_lblock(b, in_lb, depth + 1),
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => {
            has_unlabeled_bc_under_lblock(then_body, in_lb, depth + 1)
                || else_body
                    .as_ref()
                    .is_some_and(|eb| has_unlabeled_bc_under_lblock(eb, in_lb, depth + 1))
        }
        RsStmt::Switch { arms, default, .. } => {
            arms.iter()
                .any(|(_, b)| has_unlabeled_bc_under_lblock(b, in_lb, depth + 1))
                || default
                    .as_ref()
                    .is_some_and(|d| has_unlabeled_bc_under_lblock(d, in_lb, depth + 1))
        }
        RsStmt::ForRange { .. }
        | RsStmt::While { .. }
        | RsStmt::DoWhile { .. }
        | RsStmt::LabeledLoop { .. }
        | RsStmt::StateMachine { .. } => false,
        _ => false,
    })
}

pub(crate) fn has_unlabeled_cont(stmts: &[RsStmt], depth: usize) -> bool {
    if depth > MAX_SM_UTIL_DEPTH {
        return true;
    }
    stmts.iter().any(|s| match s {
        RsStmt::Continue(None) => true,
        RsStmt::LabeledBlock { body: b, .. } | RsStmt::Block(b) => has_unlabeled_cont(b, depth + 1),
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => {
            has_unlabeled_cont(then_body, depth + 1)
                || else_body
                    .as_ref()
                    .is_some_and(|eb| has_unlabeled_cont(eb, depth + 1))
        }
        RsStmt::Switch { arms, default, .. } => {
            arms.iter().any(|(_, b)| has_unlabeled_cont(b, depth + 1))
                || default
                    .as_ref()
                    .is_some_and(|d| has_unlabeled_cont(d, depth + 1))
        }
        _ => false,
    })
}

fn rewrite_unlabeled_bc(stmts: &mut [RsStmt], lbl: &str, depth: usize) {
    rewrite_unlabeled_bc_split(stmts, lbl, lbl, false, depth);
}

fn rewrite_unlabeled_bc_split(
    stmts: &mut [RsStmt],
    brk_lbl: &str,
    cont_lbl: &str,
    cont_is_break: bool,
    depth: usize,
) {
    if depth > MAX_SM_UTIL_DEPTH {
        return;
    }
    for s in stmts.iter_mut() {
        match s {
            RsStmt::Break(None) => *s = RsStmt::Break(Some(brk_lbl.to_string())),
            RsStmt::Continue(None) => {
                *s = if cont_is_break {
                    RsStmt::Break(Some(cont_lbl.to_string()))
                } else {
                    RsStmt::Continue(Some(cont_lbl.to_string()))
                };
            }
            RsStmt::LabeledBlock { body: b, .. } | RsStmt::Block(b) => {
                rewrite_unlabeled_bc_split(b, brk_lbl, cont_lbl, cont_is_break, depth + 1);
            }
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                rewrite_unlabeled_bc_split(then_body, brk_lbl, cont_lbl, cont_is_break, depth + 1);
                if let Some(eb) = else_body {
                    rewrite_unlabeled_bc_split(eb, brk_lbl, cont_lbl, cont_is_break, depth + 1);
                }
            }
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms.iter_mut() {
                    rewrite_unlabeled_bc_split(b, brk_lbl, cont_lbl, cont_is_break, depth + 1);
                }
                if let Some(d) = default {
                    rewrite_unlabeled_bc_split(d, brk_lbl, cont_lbl, cont_is_break, depth + 1);
                }
            }
            _ => {}
        }
    }
}

/// Replace unscoped `break` / `continue` targeting the enclosing loop inside `stmts` with
/// synthetic `Goto(brk_lbl)` / `Goto(cont_lbl)` so [`crate::rust_goto_lower`] can wrap inner
/// backward labels in Rust labeled loops without capturing the outer loop's exits.
pub(crate) fn replace_ast_bc_with_gotos(
    stmts: &mut [crate::ast::AstStmt],
    brk_lbl: Option<&str>,
    cont_lbl: Option<&str>,
    depth: usize,
) {
    use crate::ast::{AstStmt, AstStmtKind, MAX_AST_DEPTH};
    if depth > MAX_AST_DEPTH || (brk_lbl.is_none() && cont_lbl.is_none()) {
        return;
    }
    for s in stmts.iter_mut() {
        let addr = s.origin_addr;
        match &mut s.kind {
            AstStmtKind::Break => {
                if let Some(lbl) = brk_lbl {
                    *s = AstStmt::new(AstStmtKind::Goto(lbl.to_string()), addr);
                }
            }
            AstStmtKind::Continue => {
                if let Some(lbl) = cont_lbl {
                    *s = AstStmt::new(AstStmtKind::Goto(lbl.to_string()), addr);
                }
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                replace_ast_bc_with_gotos(then_body, brk_lbl, cont_lbl, depth + 1);
                if let Some(eb) = else_body {
                    replace_ast_bc_with_gotos(eb, brk_lbl, cont_lbl, depth + 1);
                }
            }
            AstStmtKind::Block(b) => replace_ast_bc_with_gotos(b, brk_lbl, cont_lbl, depth + 1),
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    replace_ast_bc_with_gotos(&mut a.body, None, cont_lbl, depth + 1);
                }
                if let Some(d) = default {
                    replace_ast_bc_with_gotos(d, None, cont_lbl, depth + 1);
                }
            }
            AstStmtKind::While { .. } | AstStmtKind::DoWhile { .. } | AstStmtKind::For { .. } => {}
            _ => {}
        }
    }
}

/// Wrap a lowered `While` body inside `LabeledLoop { label: w_lbl, .. }`, prepending a negated
/// exit guard unless `cond` is literal `true`.
pub(crate) fn wrap_labeled_while(
    w_lbl: String,
    cond: &crate::ast::AstExpr,
    inner: Vec<RsStmt>,
) -> Vec<RsStmt> {
    let mut wrapped = Vec::with_capacity(inner.len() + 1);
    if !matches!(cond.kind, crate::ast::AstExprKind::BoolLit(true)) {
        let neg = crate::rust_stmt_opt::negate_non_float_cmp(cond.clone());
        wrapped.push(RsStmt::If {
            cond: neg,
            then_body: vec![RsStmt::Break(Some(w_lbl.clone()))],
            else_body: None,
        });
    }
    wrapped.extend(inner);
    vec![RsStmt::LabeledLoop {
        label: w_lbl,
        body: wrapped,
    }]
}

/// Return `true` when `stmts` contains any loop construct (used to penalize duplicating loops
/// during irreducible state-machine node splitting).
pub(crate) fn rs_contains_loop(stmts: &[RsStmt], depth: usize) -> bool {
    if depth > MAX_SM_UTIL_DEPTH {
        return true;
    }
    stmts.iter().any(|s| match s {
        RsStmt::While { .. }
        | RsStmt::DoWhile { .. }
        | RsStmt::ForRange { .. }
        | RsStmt::LabeledLoop { .. }
        | RsStmt::StateMachine { .. } => true,
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => {
            rs_contains_loop(then_body, depth + 1)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| rs_contains_loop(eb, depth + 1))
        }
        RsStmt::Block(b) | RsStmt::LabeledBlock { body: b, .. } => rs_contains_loop(b, depth + 1),
        RsStmt::Switch { arms, default, .. } => {
            arms.iter().any(|(_, b)| rs_contains_loop(b, depth + 1))
                || default
                    .as_deref()
                    .is_some_and(|df| rs_contains_loop(df, depth + 1))
        }
        _ => false,
    })
}

/// Alpha-rename all `LabeledBlock` / `LabeledLoop` labels defined inside a cloned state body so
/// node splitting never emits duplicate or shadowing label names.
pub(crate) fn alpha_rename_sm_labels(
    stmts: &mut [RsStmt],
    sid_tag: u32,
    next_id: &mut u32,
) -> bool {
    let mut map = BTreeMap::new();
    alpha_rename_rec(stmts, sid_tag, next_id, &mut map, 0)
}

fn alpha_rename_rec(
    stmts: &mut [RsStmt],
    sid_tag: u32,
    next_id: &mut u32,
    map: &mut BTreeMap<String, String>,
    depth: usize,
) -> bool {
    if depth > MAX_SM_UTIL_DEPTH {
        return false;
    }
    for s in stmts.iter_mut() {
        let ok = match s {
            RsStmt::Break(Some(l)) | RsStmt::Continue(Some(l)) => {
                if let Some(nl) = map.get(l.as_str()) {
                    *l = nl.clone();
                }
                true
            }
            RsStmt::LabeledBlock { label, body } | RsStmt::LabeledLoop { label, body } => {
                let fresh = format!("sm_{sid_tag}_c{}", *next_id);
                *next_id = next_id.saturating_add(1);
                let old = core::mem::replace(label, fresh.clone());
                let prev = map.insert(old.clone(), fresh);
                let res = alpha_rename_rec(body, sid_tag, next_id, map, depth + 1);
                match prev {
                    Some(p) => {
                        map.insert(old, p);
                    }
                    None => {
                        map.remove(&old);
                    }
                }
                res
            }
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                alpha_rename_rec(then_body, sid_tag, next_id, map, depth + 1)
                    && else_body
                        .as_deref_mut()
                        .is_none_or(|eb| alpha_rename_rec(eb, sid_tag, next_id, map, depth + 1))
            }
            RsStmt::Block(b)
            | RsStmt::While { body: b, .. }
            | RsStmt::DoWhile { body: b, .. }
            | RsStmt::ForRange { body: b, .. } => {
                alpha_rename_rec(b, sid_tag, next_id, map, depth + 1)
            }
            RsStmt::Switch { arms, default, .. } => {
                arms.iter_mut()
                    .all(|(_, b)| alpha_rename_rec(b, sid_tag, next_id, map, depth + 1))
                    && default
                        .as_deref_mut()
                        .is_none_or(|df| alpha_rename_rec(df, sid_tag, next_id, map, depth + 1))
            }
            RsStmt::StateMachine { arms } => arms
                .iter_mut()
                .all(|(_, b)| alpha_rename_rec(b, sid_tag, next_id, map, depth + 1)),
            _ => true,
        };
        if !ok {
            return false;
        }
    }
    true
}

/// Non-trivial strongly connected component with a unique external entry header (`!= 0`).
pub(crate) struct SingleEntryScc {
    pub(crate) header: u32,
    pub(crate) members: BTreeSet<u32>,
}

/// Compute non-empty-path reachability (`u ->+ v`) over a small state-machine graph.
pub(crate) fn compute_sm_reach(
    states: &BTreeMap<u32, Vec<RsStmt>>,
    collect: fn(&[RsStmt], &mut Vec<u32>),
) -> BTreeMap<u32, BTreeSet<u32>> {
    let mut adj: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    for (&u, body) in states {
        let mut ts = Vec::new();
        collect(body, &mut ts);
        let set = adj.entry(u).or_default();
        for t in ts {
            if states.contains_key(&t) {
                set.insert(t);
            }
        }
    }
    let mut reach = BTreeMap::new();
    for &u in states.keys() {
        let mut seen = BTreeSet::new();
        let mut stack: Vec<u32> = adj.get(&u).into_iter().flatten().copied().collect();
        while let Some(v) = stack.pop() {
            if seen.insert(v)
                && let Some(nbrs) = adj.get(&v)
            {
                for &w in nbrs {
                    if !seen.contains(&w) {
                        stack.push(w);
                    }
                }
            }
        }
        reach.insert(u, seen);
    }
    reach
}

/// Find the smallest non-trivial SCC (`len >= 2`, excluding entry `0`) that has a single entry
/// node from outside the SCC, allowing zero-duplication recursive loop structuring.
pub(crate) fn find_single_entry_scc(
    states: &BTreeMap<u32, Vec<RsStmt>>,
    reach: &BTreeMap<u32, BTreeSet<u32>>,
    ext_preds: &BTreeMap<u32, BTreeSet<u32>>,
    skipped: &BTreeSet<u32>,
) -> Option<SingleEntryScc> {
    let mut visited = BTreeSet::new();
    let mut best: Option<SingleEntryScc> = None;
    for &u in states.keys() {
        if u == 0 || !visited.insert(u) {
            continue;
        }
        let Some(ru) = reach.get(&u) else {
            continue;
        };
        let mut members = BTreeSet::new();
        members.insert(u);
        for &v in ru {
            if reach.get(&v).is_some_and(|rv| rv.contains(&u)) {
                members.insert(v);
            }
        }
        for &m in &members {
            visited.insert(m);
        }
        if members.len() < 2 || members.contains(&0) || members.len() >= states.len() {
            continue;
        }
        let mut entries = Vec::new();
        for &m in &members {
            if ext_preds
                .get(&m)
                .is_some_and(|ps| ps.iter().any(|p| !members.contains(p)))
            {
                entries.push(m);
            }
        }
        if entries.len() == 1
            && !skipped.contains(&entries[0])
            && best
                .as_ref()
                .is_none_or(|prev| members.len() < prev.members.len())
        {
            best = Some(SingleEntryScc {
                header: entries[0],
                members,
            });
        }
    }
    best
}

/// Prefix used to tunnel external state-machine exits across recursive SCC structuring.
pub(crate) const SM_EXT_PREFIX: &str = "__sm_ext_";
pub(crate) const SM_EXT_EXIT: &str = "__sm_ext_exit";

/// Return `true` if any label definition or jump inside `stmts` starts with [`SM_EXT_PREFIX`].
pub(crate) fn has_sm_ext_label(stmts: &[RsStmt], depth: usize) -> bool {
    if depth > MAX_SM_UTIL_DEPTH {
        return true;
    }
    stmts.iter().any(|s| match s {
        RsStmt::Break(Some(l)) | RsStmt::Continue(Some(l)) => l.starts_with(SM_EXT_PREFIX),
        RsStmt::LabeledBlock { label, body } | RsStmt::LabeledLoop { label, body } => {
            label.starts_with(SM_EXT_PREFIX) || has_sm_ext_label(body, depth + 1)
        }
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => {
            has_sm_ext_label(then_body, depth + 1)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| has_sm_ext_label(eb, depth + 1))
        }
        RsStmt::Block(b)
        | RsStmt::While { body: b, .. }
        | RsStmt::DoWhile { body: b, .. }
        | RsStmt::ForRange { body: b, .. } => has_sm_ext_label(b, depth + 1),
        RsStmt::Switch { arms, default, .. } => {
            arms.iter().any(|(_, b)| has_sm_ext_label(b, depth + 1))
                || default
                    .as_deref()
                    .is_some_and(|df| has_sm_ext_label(df, depth + 1))
        }
        RsStmt::StateMachine { .. } => true,
        _ => false,
    })
}

/// Encode edges leaving `remap` (and `BreakStateMachine`) as sentinel labeled breaks while
/// remapping intra-SCC targets densely.
pub(crate) fn encode_scc_edges(
    stmts: &mut [RsStmt],
    remap: &BTreeMap<u32, u32>,
    depth: usize,
) -> bool {
    if depth > MAX_SM_UTIL_DEPTH {
        return false;
    }
    for s in stmts.iter_mut() {
        let ok = match s {
            RsStmt::SetStateContinue(t) => {
                if let Some(&nt) = remap.get(t) {
                    *t = nt;
                } else {
                    *s = RsStmt::Break(Some(format!("{SM_EXT_PREFIX}{t}")));
                }
                true
            }
            RsStmt::BreakStateMachine => {
                *s = RsStmt::Break(Some(SM_EXT_EXIT.to_string()));
                true
            }
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                encode_scc_edges(then_body, remap, depth + 1)
                    && else_body
                        .as_deref_mut()
                        .is_none_or(|eb| encode_scc_edges(eb, remap, depth + 1))
            }
            RsStmt::Block(b)
            | RsStmt::LabeledBlock { body: b, .. }
            | RsStmt::LabeledLoop { body: b, .. }
            | RsStmt::While { body: b, .. }
            | RsStmt::DoWhile { body: b, .. }
            | RsStmt::ForRange { body: b, .. } => encode_scc_edges(b, remap, depth + 1),
            RsStmt::Switch { arms, default, .. } => {
                arms.iter_mut()
                    .all(|(_, b)| encode_scc_edges(b, remap, depth + 1))
                    && default
                        .as_deref_mut()
                        .is_none_or(|df| encode_scc_edges(df, remap, depth + 1))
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

/// Decode sentinel labeled breaks emitted by [`encode_scc_edges`] back into outer SM transitions.
pub(crate) fn decode_scc_edges(stmts: &mut [RsStmt], depth: usize) -> bool {
    if depth > MAX_SM_UTIL_DEPTH {
        return false;
    }
    for s in stmts.iter_mut() {
        let ok = match s {
            RsStmt::Break(Some(l)) if l == SM_EXT_EXIT => {
                *s = RsStmt::BreakStateMachine;
                true
            }
            RsStmt::Break(Some(l)) if l.starts_with(SM_EXT_PREFIX) => {
                let rest = &l[SM_EXT_PREFIX.len()..];
                match rest.parse::<u32>() {
                    Ok(id) => {
                        *s = RsStmt::SetStateContinue(id);
                        true
                    }
                    Err(_parse_err) => false,
                }
            }
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                decode_scc_edges(then_body, depth + 1)
                    && else_body
                        .as_deref_mut()
                        .is_none_or(|eb| decode_scc_edges(eb, depth + 1))
            }
            RsStmt::Block(b)
            | RsStmt::LabeledBlock { body: b, .. }
            | RsStmt::LabeledLoop { body: b, .. }
            | RsStmt::While { body: b, .. }
            | RsStmt::DoWhile { body: b, .. }
            | RsStmt::ForRange { body: b, .. } => decode_scc_edges(b, depth + 1),
            RsStmt::Switch { arms, default, .. } => {
                arms.iter_mut().all(|(_, b)| decode_scc_edges(b, depth + 1))
                    && default
                        .as_deref_mut()
                        .is_none_or(|df| decode_scc_edges(df, depth + 1))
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

/// Return `true` when two [`RsStmt`] slices are structurally identical (depth-capped, fails
/// closed to `false`).
pub(crate) fn rs_stmts_eq(a: &[RsStmt], b: &[RsStmt], depth: usize) -> bool {
    if depth > MAX_SM_UTIL_DEPTH || a.len() != b.len() {
        return false;
    }
    a.iter()
        .zip(b.iter())
        .all(|(x, y)| rs_stmt_eq(x, y, depth + 1))
}

/// Return `true` when two [`RsStmt`] nodes are structurally identical (depth-capped).
pub(crate) fn rs_stmt_eq(a: &RsStmt, b: &RsStmt, depth: usize) -> bool {
    if depth > MAX_SM_UTIL_DEPTH {
        return false;
    }
    match (a, b) {
        (RsStmt::Expr(x), RsStmt::Expr(y)) => expr_struct_eq(x, y, 0),
        (RsStmt::Assign { lhs: lx, rhs: rx }, RsStmt::Assign { lhs: ly, rhs: ry }) => {
            expr_struct_eq(lx, ly, 0) && expr_struct_eq(rx, ry, 0)
        }
        (RsStmt::VarDecl { var: vx, init: ix }, RsStmt::VarDecl { var: vy, init: iy }) => {
            vx.name == vy.name
                && vx.ty == vy.ty
                && match (ix, iy) {
                    (None, None) => true,
                    (Some(ex), Some(ey)) => expr_struct_eq(ex, ey, 0),
                    _ => false,
                }
        }
        (
            RsStmt::If {
                cond: cx,
                then_body: tx,
                else_body: ex,
            },
            RsStmt::If {
                cond: cy,
                then_body: ty,
                else_body: ey,
            },
        ) => {
            expr_struct_eq(cx, cy, 0)
                && rs_stmts_eq(tx, ty, depth + 1)
                && match (ex, ey) {
                    (None, None) => true,
                    (Some(bx), Some(by)) => rs_stmts_eq(bx, by, depth + 1),
                    _ => false,
                }
        }
        (RsStmt::While { cond: cx, body: bx }, RsStmt::While { cond: cy, body: by })
        | (RsStmt::DoWhile { body: bx, cond: cx }, RsStmt::DoWhile { body: by, cond: cy }) => {
            expr_struct_eq(cx, cy, 0) && rs_stmts_eq(bx, by, depth + 1)
        }
        (
            RsStmt::ForRange {
                var: vx,
                start: sx,
                end: ex,
                inclusive: ix,
                body: bx,
            },
            RsStmt::ForRange {
                var: vy,
                start: sy,
                end: ey,
                inclusive: iy,
                body: by,
            },
        ) => {
            vx.name == vy.name
                && vx.ty == vy.ty
                && ix == iy
                && expr_struct_eq(sx, sy, 0)
                && expr_struct_eq(ex, ey, 0)
                && rs_stmts_eq(bx, by, depth + 1)
        }
        (RsStmt::Block(bx), RsStmt::Block(by)) => rs_stmts_eq(bx, by, depth + 1),
        (
            RsStmt::LabeledBlock {
                label: lx,
                body: bx,
            },
            RsStmt::LabeledBlock {
                label: ly,
                body: by,
            },
        )
        | (
            RsStmt::LabeledLoop {
                label: lx,
                body: bx,
            },
            RsStmt::LabeledLoop {
                label: ly,
                body: by,
            },
        ) => lx == ly && rs_stmts_eq(bx, by, depth + 1),
        (RsStmt::Break(x), RsStmt::Break(y)) | (RsStmt::Continue(x), RsStmt::Continue(y)) => x == y,
        (RsStmt::Return(x), RsStmt::Return(y)) => match (x, y) {
            (None, None) => true,
            (Some(ex), Some(ey)) => expr_struct_eq(ex, ey, 0),
            _ => false,
        },
        (RsStmt::Comment(x), RsStmt::Comment(y)) => x == y,
        (RsStmt::SetStateContinue(x), RsStmt::SetStateContinue(y)) => x == y,
        (RsStmt::BreakStateMachine, RsStmt::BreakStateMachine) => true,
        _ => false,
    }
}

pub(crate) fn is_sm_dag_modulo_entry(
    states: &BTreeMap<u32, Vec<RsStmt>>,
    collect: fn(&[RsStmt], &mut Vec<u32>),
) -> bool {
    let mut indeg: BTreeMap<u32, usize> = states.keys().map(|&id| (id, 0)).collect();
    let mut adj: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    for (&id, body) in states {
        let mut ts = Vec::new();
        collect(body, &mut ts);
        for t in ts {
            if !states.contains_key(&t) {
                return false;
            }
            if t == id || t == 0 {
                continue;
            }
            if adj.entry(id).or_default().insert(t) {
                *indeg.entry(t).or_insert(0) += 1;
            }
        }
    }
    let mut ready: BTreeSet<u32> = indeg
        .iter()
        .filter_map(|(&k, &d)| (d == 0).then_some(k))
        .collect();
    let mut count = 0usize;
    while let Some(u) = ready.pop_first() {
        count += 1;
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
    count == states.len()
}
