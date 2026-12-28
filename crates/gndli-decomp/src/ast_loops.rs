//! Loop-header/init recovery (`while (true)` lifting, `do/while -> for` init matching) and
//! declaration-at-first-def sinking split out from [`crate::ast_cleanup`] and
//! [`crate::ast_simplify`] to keep every module focused and compact.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{FastMap, FastSet, new_fast_map, new_fast_set};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstVar,
    MAX_AST_DEPTH,
};
use crate::ast_cleanup::{
    collect_used_vars_expr, collect_used_vars_stmts, contains_unscoped_continue, expr_mentions_var,
    is_step_of_var, negate_ast_expr,
};
use crate::ast_simplify::{collect_stmt_all_vars, expr_reads_var};

/// Lift `while (true) { [0..=1 pure assign not read in exit]; if (c) { E; return r; } rest... }`
/// (when `rest` has no unscoped `break`) into `while (!c) { prefix; rest... }` followed by `E; return r;`.
pub(crate) fn lift_while_true_return_exit(
    cond: &mut AstExpr,
    body: &mut Vec<AstStmt>,
) -> Option<Vec<AstStmt>> {
    if !matches!(cond.kind, AstExprKind::BoolLit(true)) || body.len() < 2 {
        return None;
    }
    let if_idx = if matches!(body[0].kind, AstStmtKind::If { .. }) {
        0
    } else if body.len() >= 3 && matches!(body[1].kind, AstStmtKind::If { .. }) {
        1
    } else {
        return None;
    };
    let AstStmtKind::If {
        cond: ref exit_c,
        ref then_body,
        else_body: None,
    } = body[if_idx].kind
    else {
        return None;
    };
    if !then_body
        .last()
        .is_some_and(|s| matches!(s.kind, AstStmtKind::Return(_)))
    {
        return None;
    }
    if stmts_have_unscoped_break(&body[if_idx + 1..]) {
        return None;
    }
    if if_idx == 1 {
        let AstStmtKind::Assign { lhs, rhs } = &body[0].kind else {
            return None;
        };
        let AstExprKind::Var(tname) = &lhs.kind else {
            return None;
        };
        if !rhs.is_pure() || expr_mentions_var(exit_c, tname) {
            return None;
        }
        let mut ex_vars = BTreeSet::new();
        collect_used_vars_stmts(then_body, &mut ex_vars, 0);
        if ex_vars.contains(tname) {
            return None;
        }
    }
    let exit_stmts = then_body.clone();
    *cond = negate_ast_expr(exit_c.clone());
    body.remove(if_idx);
    Some(exit_stmts)
}

fn stmts_have_unscoped_break(stmts: &[AstStmt]) -> bool {
    stmts.iter().any(|s| match &s.kind {
        AstStmtKind::Break => true,
        AstStmtKind::If {
            then_body,
            else_body,
            ..
        } => {
            stmts_have_unscoped_break(then_body)
                || else_body.as_deref().is_some_and(stmts_have_unscoped_break)
        }
        AstStmtKind::Block(b) => stmts_have_unscoped_break(b),
        _ => false,
    })
}

/// Thread `goto L;` statements directly to `return e;` (or `goto L2;`) whenever label `L` is
/// immediately followed by a single `Return` or `Goto` statement.
pub(crate) fn thread_trivial_gotos(stmts: Vec<AstStmt>) -> Vec<AstStmt> {
    let mut targets: FastMap<String, AstStmt> = new_fast_map();
    collect_trivial_labels(&stmts, &mut targets, 0);
    if targets.is_empty() {
        return stmts;
    }
    rewrite_trivial_gotos(stmts, &targets, 0)
}

fn collect_trivial_labels(stmts: &[AstStmt], out: &mut FastMap<String, AstStmt>, depth: usize) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for (i, s) in stmts.iter().enumerate() {
        if let AstStmtKind::Label(lbl) = &s.kind
            && let Some(nxt) = stmts.get(i + 1)
            && matches!(nxt.kind, AstStmtKind::Return(_) | AstStmtKind::Goto(_))
            && !matches!(&nxt.kind, AstStmtKind::Goto(g) if g == lbl)
        {
            out.entry(lbl.clone()).or_insert_with(|| nxt.clone());
        }
        match &s.kind {
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                collect_trivial_labels(then_body, out, depth + 1);
                if let Some(eb) = else_body {
                    collect_trivial_labels(eb, out, depth + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => collect_trivial_labels(body, out, depth + 1),
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    collect_trivial_labels(&a.body, out, depth + 1);
                }
                if let Some(d) = default {
                    collect_trivial_labels(d, out, depth + 1);
                }
            }
            _ => {}
        }
    }
}

fn rewrite_trivial_gotos(
    stmts: Vec<AstStmt>,
    targets: &FastMap<String, AstStmt>,
    depth: usize,
) -> Vec<AstStmt> {
    if depth > MAX_AST_DEPTH {
        return stmts;
    }
    stmts
        .into_iter()
        .map(|s| {
            let addr = s.origin_addr;
            let kind = match s.kind {
                AstStmtKind::Goto(ref lbl) if targets.contains_key(lbl) => {
                    return targets[lbl].clone();
                }
                AstStmtKind::If {
                    cond,
                    then_body,
                    else_body,
                } => AstStmtKind::If {
                    cond,
                    then_body: rewrite_trivial_gotos(then_body, targets, depth + 1),
                    else_body: else_body.map(|eb| rewrite_trivial_gotos(eb, targets, depth + 1)),
                },
                AstStmtKind::While { cond, body } => AstStmtKind::While {
                    cond,
                    body: rewrite_trivial_gotos(body, targets, depth + 1),
                },
                AstStmtKind::DoWhile { body, cond } => AstStmtKind::DoWhile {
                    body: rewrite_trivial_gotos(body, targets, depth + 1),
                    cond,
                },
                AstStmtKind::For {
                    init,
                    cond,
                    step,
                    body,
                } => AstStmtKind::For {
                    init,
                    cond,
                    step,
                    body: rewrite_trivial_gotos(body, targets, depth + 1),
                },
                AstStmtKind::Switch {
                    selector,
                    mut arms,
                    default,
                } => {
                    for a in &mut arms {
                        let b = core::mem::take(&mut a.body);
                        a.body = rewrite_trivial_gotos(b, targets, depth + 1);
                    }
                    AstStmtKind::Switch {
                        selector,
                        arms,
                        default: default.map(|d| rewrite_trivial_gotos(d, targets, depth + 1)),
                    }
                }
                AstStmtKind::Block(b) => {
                    AstStmtKind::Block(rewrite_trivial_gotos(b, targets, depth + 1))
                }
                other => other,
            };
            AstStmt::new(kind, addr)
        })
        .collect()
}

/// Lift `while (true) { [pure temp assigns...]; if (c) break; rest... }` and
/// `while (true) { if (c) { body... } else { break; } }` into `while (!c) { rest... }`.
pub(crate) fn lift_while_true_header(cond: &mut AstExpr, body: &mut Vec<AstStmt>) {
    if let Some(first) = body.first() {
        if let AstStmtKind::If {
            cond: ref bcond,
            ref then_body,
            else_body: None,
        } = first.kind
            && then_body.len() == 1
            && matches!(then_body[0].kind, AstStmtKind::Break)
        {
            *cond = negate_ast_expr(bcond.clone());
            body.remove(0);
            return;
        }
        if body.len() == 1
            && let AstStmtKind::If {
                cond: ref c,
                ref then_body,
                else_body: Some(ref eb),
            } = first.kind
            && eb.len() == 1
            && matches!(eb[0].kind, AstStmtKind::Break)
        {
            *cond = c.clone();
            *body = then_body.clone();
            return;
        }
    }
    for m in 1..=2usize {
        if body.len() <= m {
            break;
        }
        let AstStmtKind::If {
            cond: ref bcond,
            ref then_body,
            else_body: None,
        } = body[m].kind
        else {
            continue;
        };
        if then_body.len() != 1 || !matches!(then_body[0].kind, AstStmtKind::Break) {
            continue;
        }
        let mut rest_used = BTreeSet::new();
        collect_used_vars_stmts(&body[m + 1..], &mut rest_used, 0);
        let mut temps: Vec<(String, AstExpr)> = Vec::new();
        let mut ok = true;
        for s in &body[..m] {
            if let AstStmtKind::Assign { lhs, rhs } = &s.kind
                && let AstExprKind::Var(n) = &lhs.kind
                && !rest_used.contains(n)
                && !expr_mentions_var(rhs, n)
                && rhs.is_pure()
            {
                temps.push((n.clone(), rhs.clone()));
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            break;
        }
        let mut subst = bcond.clone();
        for (n, rhs) in temps.into_iter().rev() {
            subst_var_in_expr(&mut subst, &n, &rhs);
        }
        *cond = negate_ast_expr(subst);
        body.drain(0..=m);
        return;
    }
}

fn subst_var_in_expr(expr: &mut AstExpr, target: &str, repl: &AstExpr) {
    match &mut expr.kind {
        AstExprKind::Var(n) if n == target => *expr = repl.clone(),
        AstExprKind::Unary { arg, .. }
        | AstExprKind::Cast { expr: arg, .. }
        | AstExprKind::Member { base: arg, .. } => subst_var_in_expr(arg, target, repl),
        AstExprKind::Binary { lhs, rhs, .. }
        | AstExprKind::Index {
            base: lhs,
            index: rhs,
        } => {
            subst_var_in_expr(lhs, target, repl);
            subst_var_in_expr(rhs, target, repl);
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            subst_var_in_expr(cond, target, repl);
            subst_var_in_expr(then_expr, target, repl);
            subst_var_in_expr(else_expr, target, repl);
        }
        AstExprKind::Call { callee, args, .. } => {
            subst_var_in_expr(callee, target, repl);
            for a in args {
                subst_var_in_expr(a, target, repl);
            }
        }
        _ => {}
    }
}

/// Scan up to 4 preceding statements in `out` for an induction-variable initializer matching
/// `cond` and `body.last()`, optionally requiring `cond` to hold at the constant initial value
/// (for exact `do/while -> for` conversion).
pub(crate) fn find_loop_init_idx(
    out: &[AstStmt],
    cond: &AstExpr,
    body: &[AstStmt],
    require_true_at_init: bool,
    guard: Option<&AstExpr>,
) -> Option<usize> {
    if contains_unscoped_continue(&body[..body.len() - 1]) {
        return None;
    }
    let step_stmt = body.last()?;
    let max_back = out.len().min(12);
    for back in 1..=max_back {
        let idx = out.len() - back;
        let cand = &out[idx];
        let AstStmtKind::Assign { lhs, rhs } = &cand.kind else {
            if matches!(cand.kind, AstStmtKind::Label(_) | AstStmtKind::Goto(_)) {
                return None;
            }
            continue;
        };
        let AstExprKind::Var(init_var) = &lhs.kind else {
            continue;
        };
        if !is_step_of_var(step_stmt, init_var)
            || !expr_mentions_var(cond, init_var)
            || !rhs.is_pure()
        {
            continue;
        }
        let mut rhs_vars = BTreeSet::new();
        collect_used_vars_expr(rhs, &mut rhs_vars);
        let mut mid_vars = BTreeSet::new();
        collect_used_vars_stmts(&out[idx + 1..], &mut mid_vars, 0);
        if mid_vars.contains(init_var) || rhs_vars.iter().any(|v| mid_vars.contains(v)) {
            continue;
        }
        if require_true_at_init
            && !cond_provably_true_for_const(cond, init_var, rhs)
            && !guard.is_some_and(|g| guard_implies_init_cond(g, cond, init_var, rhs, out))
        {
            continue;
        }
        return Some(idx);
    }
    None
}

/// Rotate a `while (true)` tail `if (exit_cond) { break; } v = next_v;` into
/// `v = next_v; if (exit_cond[next_v -> v]) { break; }` when `v` is NOT read in `exit_cond` (or
/// when `v` is not read after the loop and `exit_cond` is `next_v == end`), enabling subsequent
/// `do/while` and `for` canonicalization on GCC-rotated loops.
pub(crate) fn normalize_while_true_tail(body: &mut Vec<AstStmt>, after_stmts: &[AstStmt]) {
    if body.len() < 2 {
        return;
    }
    let n = body.len();
    let (v_name, v_ty, next_expr, exit_cond, iaddr, saddr) =
        match (&body[n - 2].kind, &body[n - 1].kind) {
            (
                AstStmtKind::If {
                    cond,
                    then_body,
                    else_body: None,
                },
                AstStmtKind::Assign { lhs, rhs },
            ) if then_body.len() == 1 && matches!(then_body[0].kind, AstStmtKind::Break) => {
                let AstExprKind::Var(vn) = &lhs.kind else {
                    return;
                };
                (
                    vn.clone(),
                    lhs.ty.clone(),
                    rhs.clone(),
                    cond.clone(),
                    body[n - 2].origin_addr,
                    body[n - 1].origin_addr,
                )
            }
            _ => return,
        };
    let mut after_vars = BTreeSet::new();
    collect_used_vars_stmts(after_stmts, &mut after_vars, 0);
    if after_vars.contains(&v_name) {
        return;
    }
    // Case 1: `if (v_next == end) break; v = v_next;` (or `v_next != end`, etc.)
    if let AstExprKind::Var(ref nxt_name) = next_expr.kind
        && nxt_name != &v_name
        && v_ty == next_expr.ty
        && expr_mentions_var(&exit_cond, nxt_name)
        && !expr_mentions_var(&exit_cond, &v_name)
        && !after_vars.contains(nxt_name)
    {
        let mut new_cond = exit_cond;
        subst_var_in_expr(
            &mut new_cond,
            nxt_name,
            &AstExpr::var(v_name.clone(), v_ty.clone(), saddr),
        );
        let assign_stmt = AstStmt::new(
            AstStmtKind::Assign {
                lhs: AstExpr::var(v_name, v_ty, saddr),
                rhs: next_expr,
            },
            saddr,
        );
        body.pop();
        body.pop();
        body.push(assign_stmt);
        body.push(AstStmt::new(
            AstStmtKind::If {
                cond: new_cond,
                then_body: vec![AstStmt::new(AstStmtKind::Break, iaddr)],
                else_body: None,
            },
            iaddr,
        ));
        return;
    }
    // Case 2: `if (v == c) break; v = v + 1;` (when `v + 1` doesn't overflow) -> `v = v + 1; if (v > c) break;`
    if let AstExprKind::Binary {
        op: AstBinaryOp::Add,
        lhs: ref sl,
        rhs: ref sr,
    } = next_expr.kind
        && matches!(&sl.kind, AstExprKind::Var(s) if s == &v_name)
        && matches!(sr.kind, AstExprKind::IntLit(1))
        && let AstExprKind::Binary {
            op: AstBinaryOp::Eq,
            lhs: ref cl,
            rhs: ref cr,
        } = exit_cond.kind
        && matches!(&cl.kind, AstExprKind::Var(s) if s == &v_name)
        && let AstExprKind::IntLit(c) = cr.kind
        && c < u128::from(i32::MAX as u32)
    {
        let assign_stmt = AstStmt::new(
            AstStmtKind::Assign {
                lhs: AstExpr::var(v_name.clone(), cl.ty.clone(), saddr),
                rhs: next_expr,
            },
            saddr,
        );
        let new_cond = AstExpr::new(
            AstExprKind::Binary {
                op: AstBinaryOp::Gt,
                lhs: Box::new(AstExpr::var(v_name, cl.ty.clone(), iaddr)),
                rhs: Box::new(AstExpr::int_lit(
                    c,
                    cl.ty.bit_width().max(8),
                    matches!(cl.ty, AstType::Int { signed: true, .. }),
                    iaddr,
                )),
            },
            AstType::Bool,
            iaddr,
        );
        body.pop();
        body.pop();
        body.push(assign_stmt);
        body.push(AstStmt::new(
            AstStmtKind::If {
                cond: new_cond,
                then_body: vec![AstStmt::new(AstStmtKind::Break, iaddr)],
                else_body: None,
            },
            iaddr,
        ));
    }
}

fn guard_implies_init_cond(
    guard: &AstExpr,
    cond: &AstExpr,
    var: &str,
    init_rhs: &AstExpr,
    prior: &[AstStmt],
) -> bool {
    // Only valid when `guard` refers to variables not overwritten in `prior`.
    let mut gvars = BTreeSet::new();
    collect_used_vars_expr(guard, &mut gvars);
    for s in prior {
        if let AstStmtKind::Assign { lhs, .. } = &s.kind
            && let AstExprKind::Var(n) = &lhs.kind
            && gvars.contains(n)
        {
            return false;
        }
    }
    if !matches!(init_rhs.kind, AstExprKind::IntLit(0)) {
        return guard == cond;
    }
    // Check `cond` is `var < bound`, `var != bound`, or `bound != var`, `bound > var`.
    let AstExprKind::Binary { op, lhs, rhs } = &cond.kind else {
        return false;
    };
    let is_var = |e: &AstExpr| match &e.kind {
        AstExprKind::Var(n) => n == var,
        AstExprKind::Cast { expr, .. } => matches!(&expr.kind, AstExprKind::Var(n) if n == var),
        _ => false,
    };
    let bound = if is_var(lhs) && matches!(op, AstBinaryOp::Lt | AstBinaryOp::Ne) {
        rhs.as_ref()
    } else if is_var(rhs) && matches!(op, AstBinaryOp::Gt | AstBinaryOp::Ne) {
        lhs.as_ref()
    } else {
        return false;
    };
    // `guard` is `bound`, `bound != 0`, `bound > 0`, `0 < bound`, `bound >= 1`.
    if guard == bound {
        return true;
    }
    if let AstExprKind::Binary {
        op: gop,
        lhs: gl,
        rhs: gr,
    } = &guard.kind
    {
        if gl.as_ref() == bound {
            return matches!(
                (gop, &gr.kind),
                (AstBinaryOp::Ne | AstBinaryOp::Gt, AstExprKind::IntLit(0))
                    | (AstBinaryOp::Ge, AstExprKind::IntLit(1))
            );
        }
        if gr.as_ref() == bound {
            return matches!(
                (gop, &gl.kind),
                (AstBinaryOp::Ne | AstBinaryOp::Lt, AstExprKind::IntLit(0))
                    | (AstBinaryOp::Le, AstExprKind::IntLit(1))
            );
        }
    }
    false
}

fn cond_provably_true_for_const(cond: &AstExpr, var: &str, init_rhs: &AstExpr) -> bool {
    let AstExprKind::IntLit(iv) = init_rhs.kind else {
        return false;
    };
    let AstExprKind::Binary { op, lhs, rhs } = &cond.kind else {
        return false;
    };
    let (cmp_op, var_expr, cv) = if let AstExprKind::IntLit(cv) = rhs.kind {
        (*op, lhs.as_ref(), cv)
    } else if let AstExprKind::IntLit(cv) = lhs.kind {
        let swapped = match op {
            AstBinaryOp::Lt => AstBinaryOp::Gt,
            AstBinaryOp::Le => AstBinaryOp::Ge,
            AstBinaryOp::Gt => AstBinaryOp::Lt,
            AstBinaryOp::Ge => AstBinaryOp::Le,
            other => *other,
        };
        (swapped, rhs.as_ref(), cv)
    } else {
        return false;
    };
    let lhs_var = match &var_expr.kind {
        AstExprKind::Var(n) => Some(n.as_str()),
        AstExprKind::Cast { expr, .. } => match &expr.kind {
            AstExprKind::Var(n) => Some(n.as_str()),
            _ => None,
        },
        _ => None,
    };
    if lhs_var != Some(var) {
        return false;
    }
    if matches!(var_expr.ty, AstType::Int { signed: true, .. }) {
        let bits = var_expr.ty.bit_width().clamp(8, 64);
        let si = gndli_ir::sext_u128(iv, bits);
        let sc = gndli_ir::sext_u128(cv, bits);
        match cmp_op {
            AstBinaryOp::Lt => si < sc,
            AstBinaryOp::Le => si <= sc,
            AstBinaryOp::Gt => si > sc,
            AstBinaryOp::Ge => si >= sc,
            AstBinaryOp::Ne => si != sc,
            AstBinaryOp::Eq => si == sc,
            _ => false,
        }
    } else {
        match cmp_op {
            AstBinaryOp::Lt => iv < cv,
            AstBinaryOp::Le => iv <= cv,
            AstBinaryOp::Gt => iv > cv,
            AstBinaryOp::Ge => iv >= cv,
            AstBinaryOp::Ne => iv != cv,
            AstBinaryOp::Eq => iv == cv,
            _ => false,
        }
    }
}

/// Sink top-level local variable declarations to their first unconditional defining assignment
/// (or `for`-loop initializer when confined to that loop), never crossing any `goto`/`label`.
pub(crate) fn sink_declarations_to_first_def(func: &mut AstFunc) {
    let has_any_goto = stmts_contain_jump(&func.body, false);
    let mut eligible: BTreeMap<String, AstVar> = BTreeMap::new();
    for v in &func.locals {
        if v.name == "stack_frame"
            || matches!(v.ty, AstType::Array { .. })
            || matches!(&v.ty, AstType::Named { kind, .. } if kind == "struct" || kind == "union")
        {
            continue;
        }
        eligible.insert(v.name.clone(), v.clone());
    }
    if eligible.is_empty() {
        return;
    }

    let mut sunk: FastSet<String> = new_fast_set();
    if !has_any_goto {
        sink_in_block(&mut func.body, &eligible, &mut sunk, 0);
    } else {
        let per_stmt: Vec<BTreeSet<String>> = func
            .body
            .iter()
            .map(|s| {
                let mut set = BTreeSet::new();
                collect_stmt_all_vars(s, &mut set);
                set
            })
            .collect();
        let mut last_stmt_of: gndli_core::FastMap<&str, usize> = gndli_core::new_fast_map();
        for (i, set) in per_stmt.iter().enumerate() {
            for name in set {
                last_stmt_of.insert(name.as_str(), i);
            }
        }
        let mut seen_before: FastSet<String> = new_fast_set();
        let mut crossed_jump = false;
        for idx in 0..func.body.len() {
            let has_jl = stmts_contain_jump(core::slice::from_ref(&func.body[idx]), true);
            if has_jl {
                crossed_jump = true;
            } else if !crossed_jump {
                let cand = if let AstStmtKind::Assign { lhs, rhs } = &func.body[idx].kind
                    && let AstExprKind::Var(name) = &lhs.kind
                    && let Some(var) = eligible.get(name)
                    && !sunk.contains(name)
                    && !seen_before.contains(name)
                    && !expr_reads_var(rhs, name)
                {
                    Some((
                        name.clone(),
                        var.clone(),
                        rhs.clone(),
                        func.body[idx].origin_addr,
                    ))
                } else {
                    None
                };
                if let Some((vname, var, init, addr)) = cand {
                    func.body[idx] = AstStmt::new(
                        AstStmtKind::VarDecl {
                            var,
                            init: Some(init),
                        },
                        addr,
                    );
                    sunk.insert(vname);
                }
            } else {
                // Sink locals strictly confined inside a goto-free, label-free compound statement.
                let confined: BTreeMap<String, AstVar> = per_stmt[idx]
                    .iter()
                    .filter(|n| {
                        !sunk.contains(*n)
                            && !seen_before.contains(*n)
                            && eligible.contains_key(*n)
                            && last_stmt_of.get(n.as_str()).copied().unwrap_or(idx) <= idx
                    })
                    .filter_map(|n| eligible.get(n).map(|v| (n.clone(), v.clone())))
                    .collect();
                if !confined.is_empty() {
                    if let AstStmtKind::If {
                        cond,
                        then_body,
                        else_body,
                    } = &mut func.body[idx].kind
                    {
                        let mut c_vars = BTreeSet::new();
                        collect_used_vars_expr(cond, &mut c_vars);
                        let mut e_vars = BTreeSet::new();
                        if let Some(eb) = else_body {
                            collect_used_vars_stmts(eb, &mut e_vars, 0);
                        }
                        let then_only: BTreeMap<_, _> = confined
                            .iter()
                            .filter(|(n, _)| !c_vars.contains(*n) && !e_vars.contains(*n))
                            .map(|(k, v)| (k.clone(), v.clone()))
                            .collect();
                        if !then_only.is_empty() {
                            sink_in_block(then_body, &then_only, &mut sunk, 1);
                        }
                    } else if let AstStmtKind::While { cond, body }
                    | AstStmtKind::DoWhile { body, cond } = &mut func.body[idx].kind
                    {
                        let mut c_vars = BTreeSet::new();
                        collect_used_vars_expr(cond, &mut c_vars);
                        let body_only: BTreeMap<_, _> = confined
                            .iter()
                            .filter(|(n, _)| !c_vars.contains(*n))
                            .map(|(k, v)| (k.clone(), v.clone()))
                            .collect();
                        if !body_only.is_empty() {
                            sink_in_block(body, &body_only, &mut sunk, 1);
                        }
                    }
                }
            }
            seen_before.extend(per_stmt[idx].iter().cloned());
        }
    }
    if !sunk.is_empty() {
        func.locals.retain(|v| !sunk.contains(&v.name));
    }
}

fn sink_in_block(
    stmts: &mut [AstStmt],
    eligible: &BTreeMap<String, AstVar>,
    sunk: &mut FastSet<String>,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    let per_stmt: Vec<BTreeSet<String>> = stmts
        .iter()
        .map(|s| {
            let mut set = BTreeSet::new();
            collect_stmt_all_vars(s, &mut set);
            set
        })
        .collect();
    let mut last_stmt_of: gndli_core::FastMap<&str, usize> = gndli_core::new_fast_map();
    for (i, set) in per_stmt.iter().enumerate() {
        for name in set {
            last_stmt_of.insert(name.as_str(), i);
        }
    }
    let mut seen_before: FastSet<String> = new_fast_set();
    for idx in 0..stmts.len() {
        let assign_cand = if let AstStmtKind::Assign { lhs, rhs } = &stmts[idx].kind
            && let AstExprKind::Var(name) = &lhs.kind
            && let Some(var) = eligible.get(name)
            && !sunk.contains(name)
            && !seen_before.contains(name)
            && !expr_reads_var(rhs, name)
        {
            Some((
                name.clone(),
                var.clone(),
                rhs.clone(),
                stmts[idx].origin_addr,
            ))
        } else {
            None
        };
        if let Some((vname, var, init, addr)) = assign_cand {
            stmts[idx] = AstStmt::new(
                AstStmtKind::VarDecl {
                    var,
                    init: Some(init),
                },
                addr,
            );
            sunk.insert(vname);
        } else {
            let for_cand = if let AstStmtKind::For {
                init: Some(init_stmt),
                ..
            } = &stmts[idx].kind
                && let AstStmtKind::Assign { lhs, rhs } = &init_stmt.kind
                && let AstExprKind::Var(name) = &lhs.kind
                && let Some(var) = eligible.get(name)
                && !sunk.contains(name)
                && !seen_before.contains(name)
                && !expr_reads_var(rhs, name)
                && last_stmt_of.get(name.as_str()).copied().unwrap_or(idx) <= idx
            {
                Some((
                    name.clone(),
                    var.clone(),
                    rhs.clone(),
                    init_stmt.origin_addr,
                ))
            } else {
                None
            };
            if let Some((vname, vclone, init_rhs, init_addr)) = for_cand
                && let AstStmtKind::For {
                    init: Some(ref mut is),
                    ..
                } = stmts[idx].kind
            {
                **is = AstStmt::new(
                    AstStmtKind::VarDecl {
                        var: vclone,
                        init: Some(init_rhs),
                    },
                    init_addr,
                );
                sunk.insert(vname);
            }
        }
        // Also recurse into child blocks for variables strictly confined to `stmts[idx]`.
        let confined: BTreeMap<String, AstVar> = per_stmt[idx]
            .iter()
            .filter(|n| {
                !sunk.contains(*n)
                    && !seen_before.contains(*n)
                    && eligible.contains_key(*n)
                    && last_stmt_of.get(n.as_str()).copied().unwrap_or(idx) <= idx
            })
            .filter_map(|n| eligible.get(n).map(|v| (n.clone(), v.clone())))
            .collect();
        if !confined.is_empty() {
            match &mut stmts[idx].kind {
                AstStmtKind::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let mut c_vars = BTreeSet::new();
                    collect_used_vars_expr(cond, &mut c_vars);
                    let mut e_vars = BTreeSet::new();
                    if let Some(eb) = else_body {
                        collect_used_vars_stmts(eb, &mut e_vars, 0);
                    }
                    let mut t_vars = BTreeSet::new();
                    collect_used_vars_stmts(then_body, &mut t_vars, 0);
                    let then_only: BTreeMap<_, _> = confined
                        .iter()
                        .filter(|(n, _)| !c_vars.contains(*n) && !e_vars.contains(*n))
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect();
                    if !then_only.is_empty() {
                        sink_in_block(then_body, &then_only, sunk, depth + 1);
                    }
                    if let Some(eb) = else_body {
                        let else_only: BTreeMap<_, _> = confined
                            .iter()
                            .filter(|(n, _)| !c_vars.contains(*n) && !t_vars.contains(*n))
                            .map(|(k, v)| (k.clone(), v.clone()))
                            .collect();
                        if !else_only.is_empty() {
                            sink_in_block(eb, &else_only, sunk, depth + 1);
                        }
                    }
                }
                AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                    let mut c_vars = BTreeSet::new();
                    collect_used_vars_expr(cond, &mut c_vars);
                    let body_only: BTreeMap<_, _> = confined
                        .iter()
                        .filter(|(n, _)| !c_vars.contains(*n))
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect();
                    if !body_only.is_empty() {
                        sink_in_block(body, &body_only, sunk, depth + 1);
                    }
                }
                AstStmtKind::For {
                    init,
                    cond,
                    step,
                    body,
                } => {
                    let mut hdr_vars = BTreeSet::new();
                    if let Some(i) = init {
                        collect_used_vars_stmts(core::slice::from_ref(i), &mut hdr_vars, 0);
                    }
                    if let Some(c) = cond {
                        collect_used_vars_expr(c, &mut hdr_vars);
                    }
                    if let Some(st) = step {
                        collect_used_vars_stmts(core::slice::from_ref(st), &mut hdr_vars, 0);
                    }
                    let body_only: BTreeMap<_, _> = confined
                        .iter()
                        .filter(|(n, _)| !hdr_vars.contains(*n))
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect();
                    if !body_only.is_empty() {
                        sink_in_block(body, &body_only, sunk, depth + 1);
                    }
                }
                AstStmtKind::Block(inner) => sink_in_block(inner, &confined, sunk, depth + 1),
                _ => {}
            }
        }
        seen_before.extend(per_stmt[idx].iter().cloned());
    }
}

fn stmts_contain_jump(stmts: &[AstStmt], include_labels: bool) -> bool {
    let mut stack: Vec<&AstStmt> = stmts.iter().collect();
    while let Some(s) = stack.pop() {
        match &s.kind {
            AstStmtKind::Goto(_) => return true,
            AstStmtKind::Label(_) if include_labels => return true,
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                stack.extend(then_body.iter());
                if let Some(eb) = else_body {
                    stack.extend(eb.iter());
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => stack.extend(body.iter()),
            AstStmtKind::Switch { arms, default, .. } => {
                for arm in arms {
                    stack.extend(arm.body.iter());
                }
                if let Some(d) = default {
                    stack.extend(d.iter());
                }
            }
            _ => {}
        }
    }
    false
}

/// Strip redundant widening/sign casts inside two's-complement bit-preserving binary ops
/// (`+`, `-`, `*`, `&`, `|`, `^`) when only the low `target` bits (`<= 32`) are observed.
pub(crate) fn strip_low_bits_casts(expr: AstExpr, target: &AstType) -> AstExpr {
    let AstType::Int {
        bits: tb,
        signed: ts,
    } = *target
    else {
        return expr;
    };
    if tb != 32 {
        return expr;
    }
    let addr = expr.origin_addr;
    match expr.kind {
        AstExprKind::Cast {
            target: AstType::Int { bits: cb, .. },
            expr: inner,
        } if cb >= 32 && !inner.ty.is_ptr() && !matches!(inner.ty, AstType::Float { .. }) => {
            if matches!(inner.ty, AstType::Int { bits: 32, .. }) {
                strip_low_bits_casts(*inner, target)
            } else {
                AstExpr::new(
                    AstExprKind::Cast {
                        target: AstType::Int {
                            bits: cb,
                            signed: ts,
                        },
                        expr: inner,
                    },
                    AstType::Int {
                        bits: cb,
                        signed: ts,
                    },
                    addr,
                )
            }
        }
        AstExprKind::Binary { op, lhs, rhs }
            if matches!(
                op,
                AstBinaryOp::Add
                    | AstBinaryOp::Sub
                    | AstBinaryOp::Mul
                    | AstBinaryOp::BitAnd
                    | AstBinaryOp::BitOr
                    | AstBinaryOp::BitXor
            ) =>
        {
            let nl = narrow_low32_operand(*lhs);
            let nr = narrow_low32_operand(*rhs);
            let new_ty = if nl.ty.bit_width() <= 32 && nr.ty.bit_width() <= 32 {
                AstType::uint(32)
            } else {
                expr.ty
            };
            AstExpr {
                kind: AstExprKind::Binary {
                    op,
                    lhs: Box::new(nl),
                    rhs: Box::new(nr),
                },
                ty: new_ty,
                type_id: expr.type_id,
                origin_addr: addr,
            }
        }
        other => AstExpr {
            kind: other,
            ty: expr.ty,
            type_id: expr.type_id,
            origin_addr: addr,
        },
    }
}

fn narrow_low32_operand(expr: AstExpr) -> AstExpr {
    let addr = expr.origin_addr;
    match expr.kind {
        AstExprKind::IntLit(v)
            if expr.ty.bit_width() == 64
                && (v <= u128::from(u32::MAX)
                    || (0xffff_ffff_8000_0000..=0xffff_ffff_ffff_ffff).contains(&v)) =>
        {
            AstExpr::int_lit(v & 0xffff_ffff, 32, false, addr)
        }
        AstExprKind::Cast {
            target: AstType::Int { bits: cb, .. },
            expr: inner,
        } if cb >= 32
            && !inner.ty.is_ptr()
            && !matches!(inner.ty, AstType::Float { .. })
            && matches!(inner.ty, AstType::Int { bits: ib, .. } if ib == 32) =>
        {
            let unwrapped = narrow_low32_operand(*inner);
            if matches!(unwrapped.ty, AstType::Int { bits: 32, .. }) {
                unwrapped
            } else {
                AstExpr::new(
                    AstExprKind::Cast {
                        target: AstType::uint(32),
                        expr: Box::new(unwrapped),
                    },
                    AstType::uint(32),
                    addr,
                )
            }
        }
        other => AstExpr {
            kind: other,
            ty: expr.ty,
            type_id: expr.type_id,
            origin_addr: addr,
        },
    }
}
