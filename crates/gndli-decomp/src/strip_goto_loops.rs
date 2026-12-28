// SPDX-License-Identifier: MIT OR Apache-2.0
//! Structured `goto`-elimination transforms: single-exit loop-tail hoisting, loop-exit constant
//! return inlining, backward-`goto` loop splitting, nested-label hoisting before terminators,
//! branch-tail `goto` folding, and guarded forward-`goto` elimination.

use std::collections::BTreeSet;

use gndli_core::{FastMap, FastSet, new_fast_set};

use crate::ast::{AstExpr, AstExprKind, AstStmt, AstStmtKind, MAX_AST_DEPTH};
use crate::ast_struct_opt::expr_struct_eq;
use crate::display_refine::{for_each_child_expr, walk_stmts};
use crate::strip_goto_const::{
    declares_var_used_in, has_any_goto, has_any_label, has_unscoped_break, has_unscoped_continue,
    rewrite_unscoped_break_to_return, safe_negate_cond,
};

/// Run extra structured `goto`-elimination transforms inside [`crate::strip_goto::strip_strict_goto`].
pub(crate) fn run_extra_goto_transforms(
    body: &mut Vec<AstStmt>,
    fn_gotos: &mut FastMap<String, usize>,
) -> bool {
    if !crate::display_ptr_opt::ast_within_depth(body) {
        return false;
    }
    let addr_taken = crate::ast_simplify::collect_addr_taken(body);
    let recount = |b: &[AstStmt], fg: &mut FastMap<String, usize>| {
        fg.clear();
        crate::strip_goto_dup::count_gotos(b, fg, 0);
    };
    let mut changed = false;
    changed |= hoist_single_exit_loop_tail(body, 0);
    changed |= inline_loop_exit_const_return(body, 0);
    if split_backward_goto_in_if(body, fn_gotos, &addr_taken, 0) {
        changed = true;
        recount(body, fn_gotos);
    }
    if hoist_if_tail_label_before_term(body, fn_gotos, false, 0) {
        changed = true;
        recount(body, fn_gotos);
    }
    if fold_if_branch_gotos_to_next_label(body, 0) {
        changed = true;
        recount(body, fn_gotos);
    }
    if fold_guarded_forward_goto(body, fn_gotos, &addr_taken, 0) {
        changed = true;
        recount(body, fn_gotos);
    }
    changed
}

/// When a `while (true)` ends with `<S...>; break;` (non-empty, label-free, no `VarDecl`s) and
/// has NO other unscoped `break;` in the loop body, hoist `<S...>` immediately after the loop so
/// the loop ends with a bare `break;` (enabling nested-label hoisting).
fn hoist_single_exit_loop_tail(stmts: &mut Vec<AstStmt>, d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return false;
    }
    let mut changed = false;
    let mut i = 0usize;
    while i < stmts.len() {
        match &mut stmts[i].kind {
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                changed |= hoist_single_exit_loop_tail(then_body, d + 1);
                if let Some(eb) = else_body {
                    changed |= hoist_single_exit_loop_tail(eb, d + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => {
                changed |= hoist_single_exit_loop_tail(body, d + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    changed |= hoist_single_exit_loop_tail(&mut a.body, d + 1);
                }
                if let Some(df) = default {
                    changed |= hoist_single_exit_loop_tail(df, d + 1);
                }
            }
            _ => {}
        }
        let hoisted = if let AstStmtKind::While { cond, body } = &mut stmts[i].kind
            && matches!(cond.kind, AstExprKind::BoolLit(true))
            && body.len() >= 3
            && has_any_goto(body)
            && !has_unscoped_break(&body[..body.len() - 1], 0)
        {
            let ends_break = matches!(body.last().map(|s| &s.kind), Some(AstStmtKind::Break));
            let ends_ret = matches!(body.last().map(|s| &s.kind), Some(AstStmtKind::Return(_)));
            let tail_pos = body.len() - 2;
            let cand_ok = matches!(
                body[tail_pos].kind,
                AstStmtKind::Expr(_) | AstStmtKind::Assign { .. }
            ) && !declares_var_used_in(&body[..tail_pos], &body[tail_pos..]);
            if cand_ok && ends_break {
                Some((body.remove(tail_pos), None))
            } else if cand_ok && ends_ret {
                let ret_stmt = body.pop();
                let addr = ret_stmt.as_ref().and_then(|s| s.origin_addr);
                let tail_stmt = body.pop();
                body.push(AstStmt::new(AstStmtKind::Break, addr));
                tail_stmt.map(|ts| (ts, ret_stmt))
            } else {
                None
            }
        } else {
            None
        };
        if let Some((h, ret_opt)) = hoisted {
            if let Some(rs) = ret_opt {
                let dup_next = stmts.get(i + 1).is_some_and(|n| {
                    crate::ast_struct_opt::stmts_struct_eq(
                        core::slice::from_ref(n),
                        core::slice::from_ref(&rs),
                        0,
                    )
                });
                if !dup_next {
                    stmts.insert(i + 1, rs);
                }
            }
            stmts.insert(i + 1, h);
            changed = true;
            continue;
        }
        i += 1;
    }
    changed
}

/// If a loop containing a `goto` is immediately followed by `return;` or `return <lit>;`, replace
/// unscoped `break;` statements inside that loop with the `return` so trailing backward-`goto`
/// regions inside the loop can be wrapped into inner loops.
fn inline_loop_exit_const_return(stmts: &mut [AstStmt], d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return false;
    }
    let mut changed = false;
    for i in 0..stmts.len() {
        let ret_after = stmts.get(i + 1).and_then(|s| match &s.kind {
            AstStmtKind::Return(None) => Some(None),
            AstStmtKind::Return(Some(e))
                if matches!(e.kind, AstExprKind::IntLit(_) | AstExprKind::BoolLit(_)) =>
            {
                Some(Some(e.clone()))
            }
            _ => None,
        });
        if let Some(ret) = ret_after
            && let AstStmtKind::While { body, .. } | AstStmtKind::DoWhile { body, .. } =
                &mut stmts[i].kind
            && has_any_goto(body)
            && has_any_label(body)
        {
            changed |= rewrite_unscoped_break_to_return(body, &ret, 0);
        }
        match &mut stmts[i].kind {
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                changed |= inline_loop_exit_const_return(then_body, d + 1);
                if let Some(eb) = else_body {
                    changed |= inline_loop_exit_const_return(eb, d + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => {
                changed |= inline_loop_exit_const_return(body, d + 1);
            }
            _ => {}
        }
    }
    changed
}

fn expr_has_call_or_raw(e: &AstExpr, d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return true;
    }
    if matches!(e.kind, AstExprKind::Call { .. } | AstExprKind::Raw(_)) {
        return true;
    }
    let mut hit = false;
    for_each_child_expr(e, &mut |c| {
        if !hit && expr_has_call_or_raw(c, d + 1) {
            hit = true;
        }
    });
    hit
}

/// Peel non-arrow `Member` (`&s.x`) and array-typed `Index` (`&arr[i]`) under `AddrOf`,
/// pushing any skipped index expressions onto `stack` so their reads remain counted.
pub(crate) fn peel_addr_of_base<'a>(
    mut cur: &'a AstExpr,
    stack: &mut Vec<&'a AstExpr>,
) -> &'a AstExpr {
    for _ in 0..=MAX_AST_DEPTH {
        match &cur.kind {
            AstExprKind::Member {
                base,
                is_arrow: false,
                ..
            } => cur = base,
            AstExprKind::Index { base, index }
                if matches!(base.ty, crate::ast::AstType::Array { .. }) =>
            {
                stack.push(index);
                cur = base;
            }
            _ => break,
        }
    }
    cur
}

fn lhs_touches_var(mut e: &AstExpr, vars: &BTreeSet<String>) -> bool {
    for _ in 0..=MAX_AST_DEPTH {
        match &e.kind {
            AstExprKind::Var(n) => return vars.contains(n),
            AstExprKind::Member {
                base,
                is_arrow: false,
                ..
            }
            | AstExprKind::Index { base, .. } => e = base,
            _ => return false,
        }
    }
    true
}

fn stmts_write_any_or_mem(
    stmts: &[AstStmt],
    vars: &BTreeSet<String>,
    check_mem: bool,
    d: usize,
) -> bool {
    if d > MAX_AST_DEPTH {
        return true;
    }
    for s in stmts {
        let bad = match &s.kind {
            AstStmtKind::Assign { lhs, rhs } => {
                let lhs_bad = match &lhs.kind {
                    AstExprKind::Var(n) => vars.contains(n),
                    _ => check_mem || lhs_touches_var(lhs, vars),
                };
                lhs_bad
                    || (check_mem && (expr_has_call_or_raw(lhs, 0) || expr_has_call_or_raw(rhs, 0)))
            }
            AstStmtKind::VarDecl { var, init } => {
                vars.contains(&var.name)
                    || (check_mem && init.as_ref().is_some_and(|e| expr_has_call_or_raw(e, 0)))
            }
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                check_mem && expr_has_call_or_raw(e, 0)
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                (check_mem && expr_has_call_or_raw(cond, 0))
                    || stmts_write_any_or_mem(then_body, vars, check_mem, d + 1)
                    || else_body
                        .as_deref()
                        .is_some_and(|eb| stmts_write_any_or_mem(eb, vars, check_mem, d + 1))
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                (check_mem && expr_has_call_or_raw(cond, 0))
                    || stmts_write_any_or_mem(body, vars, check_mem, d + 1)
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                init.as_deref().is_some_and(|i| {
                    stmts_write_any_or_mem(core::slice::from_ref(i), vars, check_mem, d + 1)
                }) || (check_mem && cond.as_ref().is_some_and(|c| expr_has_call_or_raw(c, 0)))
                    || step.as_deref().is_some_and(|st| {
                        stmts_write_any_or_mem(core::slice::from_ref(st), vars, check_mem, d + 1)
                    })
                    || stmts_write_any_or_mem(body, vars, check_mem, d + 1)
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                (check_mem && expr_has_call_or_raw(selector, 0))
                    || arms
                        .iter()
                        .any(|a| stmts_write_any_or_mem(&a.body, vars, check_mem, d + 1))
                    || default
                        .as_deref()
                        .is_some_and(|df| stmts_write_any_or_mem(df, vars, check_mem, d + 1))
            }
            AstStmtKind::Block(b) => stmts_write_any_or_mem(b, vars, check_mem, d + 1),
            _ => false,
        };
        if bad {
            return true;
        }
    }
    false
}

/// Collect all `Var` names in `e`; returns `false` (fail closed) past `MAX_AST_DEPTH`.
fn collect_expr_vars(e: &AstExpr, out: &mut BTreeSet<String>, d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return false;
    }
    if let AstExprKind::Var(n) = &e.kind {
        out.insert(n.clone());
    }
    let mut ok = true;
    for_each_child_expr(e, &mut |c| {
        if ok && !collect_expr_vars(c, out, d + 1) {
            ok = false;
        }
    });
    ok
}

/// Split `L: <P...>; if (c) { <Q...>; if (d) { <B...>; goto L; } <R...>; } [else { <E...>; }]`
/// (when `L` has only that single `goto` function-wide and `Q` cannot alter `c`) into:
/// `while (true) { <P...>; if (!c) break; <Q...>; if (!d) break; <B...>; } if (c) { <R...> } else { <E...> }`.
fn split_backward_goto_in_if(
    stmts: &mut Vec<AstStmt>,
    fn_gotos: &FastMap<String, usize>,
    addr_taken: &FastSet<String>,
    d: usize,
) -> bool {
    if d > MAX_AST_DEPTH {
        return false;
    }
    let mut changed = false;
    for s in stmts.iter_mut() {
        match &mut s.kind {
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                changed |= split_backward_goto_in_if(then_body, fn_gotos, addr_taken, d + 1);
                if let Some(eb) = else_body {
                    changed |= split_backward_goto_in_if(eb, fn_gotos, addr_taken, d + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => {
                changed |= split_backward_goto_in_if(body, fn_gotos, addr_taken, d + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    changed |= split_backward_goto_in_if(&mut a.body, fn_gotos, addr_taken, d + 1);
                }
                if let Some(df) = default {
                    changed |= split_backward_goto_in_if(df, fn_gotos, addr_taken, d + 1);
                }
            }
            _ => {}
        }
    }
    let mut i = 0usize;
    while i + 1 < stmts.len() {
        let AstStmtKind::Label(lbl) = &stmts[i].kind else {
            i += 1;
            continue;
        };
        if fn_gotos.get(lbl).copied().unwrap_or(0) != 1 {
            i += 1;
            continue;
        }
        // Find the first `If` statement after `L:` (allowing up to 8 simple prefix statements `P`).
        let mut if_idx = None;
        for (k, st) in stmts.iter().enumerate().skip(i + 1).take(9) {
            if matches!(st.kind, AstStmtKind::If { .. }) {
                if_idx = Some(k);
                break;
            }
            if !matches!(
                st.kind,
                AstStmtKind::Assign { .. } | AstStmtKind::VarDecl { .. } | AstStmtKind::Expr(_)
            ) {
                break;
            }
        }
        let Some(ik) = if_idx else {
            i += 1;
            continue;
        };
        let p_slice = &stmts[i + 1..ik];
        let AstStmtKind::If {
            cond: c,
            then_body,
            else_body,
        } = &stmts[ik].kind
        else {
            i += 1;
            continue;
        };
        if crate::display_expr_opt::expr_has_call(c, 0) || expr_has_div_or_raw(c, 0) {
            i += 1;
            continue;
        }
        let back_pos = then_body.iter().position(|st| {
            matches!(
                &st.kind,
                AstStmtKind::If {
                    then_body: tb,
                    else_body: None,
                    ..
                } if matches!(tb.last().map(|x| &x.kind), Some(AstStmtKind::Goto(g)) if g == lbl)
            )
        });
        let Some(bp) = back_pos else {
            i += 1;
            continue;
        };
        let q_slice = &then_body[..bp];
        let r_slice = &then_body[bp + 1..];
        let AstStmtKind::If {
            cond: dc,
            then_body: b_full,
            ..
        } = &then_body[bp].kind
        else {
            i += 1;
            continue;
        };
        let b_slice = &b_full[..b_full.len() - 1];
        let clean_seg = |seg: &[AstStmt]| {
            !has_any_label(seg)
                && !has_any_goto(seg)
                && !has_unscoped_break(seg, 0)
                && !has_unscoped_continue(seg, 0)
        };
        if !clean_seg(p_slice) || !clean_seg(q_slice) || !clean_seg(b_slice) {
            i += 1;
            continue;
        }
        let mut c_vars = BTreeSet::new();
        if !collect_expr_vars(c, &mut c_vars, 0) {
            i += 1;
            continue;
        }
        let c_reads_mem = crate::display_idioms::expr_reads_mem(c, 0);
        let need_mem = c_reads_mem || c_vars.iter().any(|v| addr_taken.contains(v));
        if stmts_write_any_or_mem(q_slice, &c_vars, need_mem, 0)
            || (need_mem && expr_has_call_or_raw(dc, 0))
        {
            i += 1;
            continue;
        }
        let has_post_if =
            !r_slice.is_empty() || else_body.as_deref().is_some_and(|e| !e.is_empty());
        let p_decl_in_c = has_post_if
            && p_slice.iter().any(|st| {
                matches!(&st.kind, AstStmtKind::VarDecl { var, .. } if c_vars.contains(&var.name))
            });
        // Reject overlapping top-level `VarDecl` names across `P`, `Q`, and `B` when merged into
        // a single `while (true)` body.
        let mut merged_decls: FastSet<&str> = new_fast_set();
        let mut decl_overlap = false;
        for st in p_slice.iter().chain(q_slice.iter()).chain(b_slice.iter()) {
            if let AstStmtKind::VarDecl { var, .. } = &st.kind
                && !merged_decls.insert(var.name.as_str())
            {
                decl_overlap = true;
                break;
            }
        }
        drop(merged_decls);
        let after = &stmts[ik + 1..];
        if p_decl_in_c
            || decl_overlap
            || declares_var_used_in(p_slice, r_slice)
            || declares_var_used_in(p_slice, after)
            || else_body
                .as_deref()
                .is_some_and(|eb| declares_var_used_in(p_slice, eb))
            || declares_var_used_in(q_slice, r_slice)
            || declares_var_used_in(q_slice, after)
        {
            i += 1;
            continue;
        }
        let addr = stmts[i].origin_addr;
        let mut loop_body = Vec::new();
        loop_body.extend_from_slice(p_slice);
        loop_body.push(AstStmt::new(
            AstStmtKind::If {
                cond: safe_negate_cond(c.clone()),
                then_body: vec![AstStmt::new(AstStmtKind::Break, addr)],
                else_body: None,
            },
            addr,
        ));
        loop_body.extend_from_slice(q_slice);
        loop_body.push(AstStmt::new(
            AstStmtKind::If {
                cond: safe_negate_cond(dc.clone()),
                then_body: vec![AstStmt::new(AstStmtKind::Break, addr)],
                else_body: None,
            },
            addr,
        ));
        loop_body.extend_from_slice(b_slice);
        let mut repl = vec![AstStmt::new(
            AstStmtKind::While {
                cond: AstExpr::bool_lit(true, addr),
                body: loop_body,
            },
            addr,
        )];
        let r_vec = r_slice.to_vec();
        let e_vec = else_body.clone().unwrap_or_default();
        match (r_vec.is_empty(), e_vec.is_empty()) {
            (true, true) => {}
            (false, true) => repl.push(AstStmt::new(
                AstStmtKind::If {
                    cond: c.clone(),
                    then_body: r_vec,
                    else_body: None,
                },
                addr,
            )),
            (true, false) => repl.push(AstStmt::new(
                AstStmtKind::If {
                    cond: safe_negate_cond(c.clone()),
                    then_body: e_vec,
                    else_body: None,
                },
                addr,
            )),
            (false, false) => repl.push(AstStmt::new(
                AstStmtKind::If {
                    cond: c.clone(),
                    then_body: r_vec,
                    else_body: Some(e_vec),
                },
                addr,
            )),
        }
        stmts.splice(i..=ik, repl);
        changed = true;
        i += 1;
    }
    changed
}

/// Hoist a nested `L: <suffix...>` tail out of an `if`/`else` tree immediately followed by a
/// single-statement terminator (`break`/`continue`/`return <lit>`) so `L:` becomes a sibling
/// right before that terminator (eliminating jumps into the middle of `else` branches).
fn hoist_if_tail_label_before_term(
    stmts: &mut Vec<AstStmt>,
    fn_gotos: &FastMap<String, usize>,
    is_loop_body: bool,
    d: usize,
) -> bool {
    if d > MAX_AST_DEPTH {
        return false;
    }
    let mut changed = false;
    for s in stmts.iter_mut() {
        match &mut s.kind {
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. } => {
                changed |= hoist_if_tail_label_before_term(body, fn_gotos, true, d + 1);
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                changed |= hoist_if_tail_label_before_term(then_body, fn_gotos, false, d + 1);
                if let Some(eb) = else_body {
                    changed |= hoist_if_tail_label_before_term(eb, fn_gotos, false, d + 1);
                }
            }
            AstStmtKind::Block(b) => {
                changed |= hoist_if_tail_label_before_term(b, fn_gotos, false, d + 1);
            }
            _ => {}
        }
    }
    let mut i = 0usize;
    while i < stmts.len() {
        if !matches!(stmts[i].kind, AstStmtKind::If { .. }) {
            i += 1;
            continue;
        }
        let term_stmt = if let Some(nxt) = stmts.get(i + 1) {
            match &nxt.kind {
                AstStmtKind::Break | AstStmtKind::Continue | AstStmtKind::Return(None) => {
                    Some(nxt.clone())
                }
                AstStmtKind::Return(Some(e))
                    if matches!(e.kind, AstExprKind::IntLit(_) | AstExprKind::BoolLit(_)) =>
                {
                    Some(nxt.clone())
                }
                _ => None,
            }
        } else if is_loop_body {
            Some(AstStmt::new(AstStmtKind::Continue, stmts[i].origin_addr))
        } else {
            None
        };
        let Some(term) = term_stmt else {
            i += 1;
            continue;
        };
        let outer_decls = new_fast_set();
        if let Some((lbl, tail)) =
            try_extract_tail_label_in_if(&mut stmts[i], fn_gotos, &term, &outer_decls, 0)
        {
            let addr = tail.first().and_then(|s| s.origin_addr);
            let mut ins = Vec::with_capacity(tail.len() + 1);
            ins.push(AstStmt::new(AstStmtKind::Label(lbl), addr));
            ins.extend(tail);
            stmts.splice(i + 1..i + 1, ins);
            changed = true;
            continue;
        }
        i += 1;
    }
    changed
}

fn append_term_to_fallthrough(branch: &mut Vec<AstStmt>, term: &AstStmt, d: usize) {
    if branch.last().is_some_and(AstStmt::terminates) {
        return;
    }
    if d < MAX_AST_DEPTH
        && let Some(last) = branch.last_mut()
        && let AstStmtKind::If {
            then_body,
            else_body: Some(eb),
            ..
        } = &mut last.kind
    {
        append_term_to_fallthrough(then_body, term, d + 1);
        append_term_to_fallthrough(eb, term, d + 1);
        return;
    }
    branch.push(term.clone());
}

fn try_extract_tail_label_in_if(
    if_stmt: &mut AstStmt,
    fn_gotos: &FastMap<String, usize>,
    term: &AstStmt,
    outer_decls: &FastSet<String>,
    d: usize,
) -> Option<(String, Vec<AstStmt>)> {
    if d > 16 {
        return None;
    }
    let AstStmtKind::If {
        then_body,
        else_body,
        ..
    } = &mut if_stmt.kind
    else {
        return None;
    };
    // Prefer extracting from `else_body` (tail of `if/else`), then `then_body`.
    if let Some(eb) = else_body
        && let Some(res) = try_extract_from_branch(eb, fn_gotos, term, outer_decls, d + 1)
    {
        append_term_to_fallthrough(then_body, term, 0);
        return Some(res);
    }
    if let Some(res) = try_extract_from_branch(then_body, fn_gotos, term, outer_decls, d + 1) {
        match else_body {
            Some(eb) => append_term_to_fallthrough(eb, term, 0),
            None => *else_body = Some(vec![term.clone()]),
        }
        return Some(res);
    }
    None
}

fn try_extract_from_branch(
    branch: &mut Vec<AstStmt>,
    fn_gotos: &FastMap<String, usize>,
    term: &AstStmt,
    outer_decls: &FastSet<String>,
    d: usize,
) -> Option<(String, Vec<AstStmt>)> {
    // Direct `L: <suffix...>` at the end of `branch` (no `VarDecl`s in `suffix` or used from
    // `branch[..pos]` or any enclosing `If`-branch prefix).
    for pos in 0..branch.len() {
        let AstStmtKind::Label(lbl) = &branch[pos].kind else {
            continue;
        };
        let tot = fn_gotos.get(lbl).copied().unwrap_or(0);
        if tot == 0 {
            continue;
        }
        let suffix = &branch[pos + 1..];
        let uses_outer_decl = if outer_decls.is_empty() {
            false
        } else if !crate::display_ptr_opt::ast_within_depth(suffix) {
            true
        } else {
            let mut used = BTreeSet::new();
            crate::ast_cleanup::collect_used_vars_stmts(suffix, &mut used, 0);
            outer_decls.iter().any(|n| used.contains(n))
        };
        if suffix.is_empty()
            || suffix
                .iter()
                .any(|s| matches!(s.kind, AstStmtKind::VarDecl { .. }))
            || declares_var_used_in(&branch[..pos], suffix)
            || uses_outer_decl
        {
            continue;
        }
        // Only hoist when `L` is actually targeted from OUTSIDE `suffix` (a jump-in label!).
        let mut inside = 0usize;
        walk_stmts(suffix, 0, &mut |s| {
            if matches!(&s.kind, AstStmtKind::Goto(g) if g == lbl) {
                inside += 1;
            }
        });
        if inside >= tot {
            continue;
        }
        // Require `branch[..pos]` either terminates (no fallthrough) or `suffix` has no inner label
        // (avoids hoisting arbitrary multi-entry loops unless unreachable by fallthrough).
        let prev_terms = pos > 0 && branch[pos - 1].terminates();
        if !prev_terms && has_any_label(suffix) {
            continue;
        }
        let lbl_owned = lbl.clone();
        let addr = branch[pos].origin_addr;
        let tail = branch.split_off(pos + 1);
        if prev_terms {
            branch.pop();
        } else {
            branch[pos] = AstStmt::new(AstStmtKind::Goto(lbl_owned.clone()), addr);
        }
        return Some((lbl_owned, tail));
    }
    // Recurse into a trailing `If` in `branch`, carrying `branch[..len-1]`'s `VarDecl`s.
    if branch
        .last()
        .is_some_and(|s| matches!(s.kind, AstStmtKind::If { .. }))
    {
        let mut next_decls = outer_decls.clone();
        for st in &branch[..branch.len() - 1] {
            if let AstStmtKind::VarDecl { var, .. } = &st.kind {
                next_decls.insert(var.name.clone());
            }
        }
        if let Some(last) = branch.last_mut() {
            return try_extract_tail_label_in_if(last, fn_gotos, term, &next_decls, d + 1);
        }
    }
    None
}

/// When `stmts[i]` is an `If` immediately followed by `L:`, fold trailing `goto L;` and
/// `if (g) { goto L; } <rest>` inside `stmts[i]`'s branches into structured fallthroughs.
fn fold_if_branch_gotos_to_next_label(stmts: &mut [AstStmt], d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return false;
    }
    let mut changed = false;
    for s in stmts.iter_mut() {
        match &mut s.kind {
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                changed |= fold_if_branch_gotos_to_next_label(then_body, d + 1);
                if let Some(eb) = else_body {
                    changed |= fold_if_branch_gotos_to_next_label(eb, d + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => {
                changed |= fold_if_branch_gotos_to_next_label(body, d + 1);
            }
            _ => {}
        }
    }
    fn strip_in_tail(branch: &mut Vec<AstStmt>, lbl: &str, d: usize) -> bool {
        if d > 16 || has_any_label(branch) {
            return false;
        }
        let mut ch = false;
        if matches!(branch.last().map(|s| &s.kind), Some(AstStmtKind::Goto(g)) if g == lbl) {
            branch.pop();
            ch = true;
        }
        // Fold `if (g) { goto L; } <rest>` -> `if (!g) { <rest> }` at tail of `branch`.
        let mut k = branch.len();
        while k > 0 {
            k -= 1;
            if k + 1 < branch.len()
                && let AstStmtKind::If {
                    cond,
                    then_body,
                    else_body: None,
                } = &branch[k].kind
                && then_body.len() == 1
                && matches!(&then_body[0].kind, AstStmtKind::Goto(g) if g == lbl)
            {
                let neg = safe_negate_cond(cond.clone());
                let addr = branch[k].origin_addr;
                let rest = branch.split_off(k + 1);
                branch[k] = AstStmt::new(
                    AstStmtKind::If {
                        cond: neg,
                        then_body: rest,
                        else_body: None,
                    },
                    addr,
                );
                ch = true;
            }
        }
        if let Some(last) = branch.last_mut()
            && let AstStmtKind::If {
                then_body,
                else_body,
                ..
            } = &mut last.kind
        {
            ch |= strip_in_tail(then_body, lbl, d + 1);
            if let Some(eb) = else_body {
                ch |= strip_in_tail(eb, lbl, d + 1);
            }
        }
        ch
    }
    for i in 0..stmts.len().saturating_sub(1) {
        let lbl = match &stmts[i + 1].kind {
            AstStmtKind::Label(l) => l.clone(),
            _ => continue,
        };
        if let AstStmtKind::If {
            then_body,
            else_body,
            ..
        } = &mut stmts[i].kind
        {
            changed |= strip_in_tail(then_body, &lbl, 0);
            if let Some(eb) = else_body {
                changed |= strip_in_tail(eb, &lbl, 0);
            }
        }
    }
    changed
}

/// Eliminate a single forward `goto L;` guarded by `if (G) goto L;` inside `stmts[i]` (`If`) when
/// every other fallthrough path of `stmts[i]` already exits on `if (G) { <term> }`, wrapping
/// `stmts[i+1..lbl_pos]` in `if (!G) { ... }`.
fn fold_guarded_forward_goto(
    stmts: &mut Vec<AstStmt>,
    fn_gotos: &FastMap<String, usize>,
    addr_taken: &FastSet<String>,
    d: usize,
) -> bool {
    if d > MAX_AST_DEPTH {
        return false;
    }
    let mut changed = false;
    for s in stmts.iter_mut() {
        match &mut s.kind {
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                changed |= fold_guarded_forward_goto(then_body, fn_gotos, addr_taken, d + 1);
                if let Some(eb) = else_body {
                    changed |= fold_guarded_forward_goto(eb, fn_gotos, addr_taken, d + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => {
                changed |= fold_guarded_forward_goto(body, fn_gotos, addr_taken, d + 1);
            }
            _ => {}
        }
    }
    fn find_guard_goto(branch: &[AstStmt], lbl: &str, d: usize) -> Option<AstExpr> {
        if d > 8 {
            return None;
        }
        let last = branch.last()?;
        let AstStmtKind::If {
            cond,
            then_body,
            else_body,
        } = &last.kind
        else {
            return None;
        };
        if else_body.is_none()
            && then_body.len() == 1
            && matches!(&then_body[0].kind, AstStmtKind::Goto(g) if g == lbl)
        {
            return Some(cond.clone());
        }
        find_guard_goto(then_body, lbl, d + 1).or_else(|| {
            else_body
                .as_deref()
                .and_then(|eb| find_guard_goto(eb, lbl, d + 1))
        })
    }
    fn all_fallthroughs_prove_not(branch: &[AstStmt], guard: &AstExpr, d: usize) -> bool {
        if d > 8 || has_any_label(branch) {
            return false;
        }
        for s in branch {
            if let AstStmtKind::If {
                cond,
                then_body,
                else_body: None,
            } = &s.kind
                && expr_struct_eq(cond, guard, 0)
                && then_body.last().is_some_and(AstStmt::terminates)
            {
                return true;
            }
        }
        let Some(last) = branch.last() else {
            return false;
        };
        if last.terminates() {
            return true;
        }
        if let AstStmtKind::If {
            then_body,
            else_body: Some(eb),
            ..
        } = &last.kind
        {
            return all_fallthroughs_prove_not(then_body, guard, d + 1)
                && all_fallthroughs_prove_not(eb, guard, d + 1);
        }
        false
    }
    fn remove_guard_goto(branch: &mut Vec<AstStmt>, guard: &AstExpr, lbl: &str, d: usize) -> bool {
        if d > 8 {
            return false;
        }
        if let Some(last) = branch.last()
            && let AstStmtKind::If {
                cond,
                then_body,
                else_body: None,
            } = &last.kind
            && expr_struct_eq(cond, guard, 0)
            && then_body.len() == 1
            && matches!(&then_body[0].kind, AstStmtKind::Goto(g) if g == lbl)
        {
            branch.pop();
            return true;
        }
        if let Some(last) = branch.last_mut()
            && let AstStmtKind::If {
                then_body,
                else_body,
                ..
            } = &mut last.kind
        {
            if remove_guard_goto(then_body, guard, lbl, d + 1) {
                return true;
            }
            if let Some(eb) = else_body
                && remove_guard_goto(eb, guard, lbl, d + 1)
            {
                if eb.is_empty() {
                    *else_body = None;
                }
                return true;
            }
        }
        false
    }
    let mut i = 0usize;
    while i + 2 < stmts.len() {
        if !matches!(stmts[i].kind, AstStmtKind::If { .. }) {
            i += 1;
            continue;
        }
        let Some(rel_lbl) = stmts[i + 1..]
            .iter()
            .position(|s| matches!(s.kind, AstStmtKind::Label(_)))
        else {
            i += 1;
            continue;
        };
        if rel_lbl == 0 {
            i += 1;
            continue;
        }
        let lp = i + 1 + rel_lbl;
        let AstStmtKind::Label(lbl) = &stmts[lp].kind else {
            i += 1;
            continue;
        };
        if fn_gotos.get(lbl).copied().unwrap_or(0) != 1 {
            i += 1;
            continue;
        }
        let lbl = lbl.clone();
        let mid = &stmts[i + 1..lp];
        if has_any_label(mid) || declares_var_used_in(mid, &stmts[lp + 1..]) {
            i += 1;
            continue;
        }
        let Some(guard) = find_guard_goto(core::slice::from_ref(&stmts[i]), &lbl, 0) else {
            i += 1;
            continue;
        };
        if !guard.is_pure() || crate::display_idioms::expr_reads_mem(&guard, 0) {
            i += 1;
            continue;
        }
        let mut gvars = BTreeSet::new();
        if !collect_expr_vars(&guard, &mut gvars, 0) {
            i += 1;
            continue;
        }
        let check_mem = gvars.iter().any(|v| addr_taken.contains(v));
        if stmts_write_any_or_mem(core::slice::from_ref(&stmts[i]), &gvars, check_mem, 0)
            || !all_fallthroughs_prove_not(core::slice::from_ref(&stmts[i]), &guard, 0)
        {
            i += 1;
            continue;
        }
        let mut tmp_if = vec![stmts[i].clone()];
        if !remove_guard_goto(&mut tmp_if, &guard, &lbl, 0) || tmp_if.len() != 1 {
            i += 1;
            continue;
        }
        let addr = stmts[i + 1].origin_addr;
        let wrapped = AstStmt::new(
            AstStmtKind::If {
                cond: safe_negate_cond(guard),
                then_body: mid.to_vec(),
                else_body: None,
            },
            addr,
        );
        stmts[i] = tmp_if.pop().unwrap_or_else(|| stmts[i].clone());
        stmts.splice(i + 1..lp, core::iter::once(wrapped));
        changed = true;
        i += 2;
    }
    changed
}

fn expr_has_div_or_raw(e: &AstExpr, d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return true;
    }
    match &e.kind {
        AstExprKind::Raw(_) => return true,
        AstExprKind::Binary {
            op: crate::ast::AstBinaryOp::Div | crate::ast::AstBinaryOp::Rem,
            ..
        } => return true,
        _ => {}
    }
    let mut hit = false;
    for_each_child_expr(e, &mut |c| {
        if !hit && expr_has_div_or_raw(c, d + 1) {
            hit = true;
        }
    });
    hit
}
