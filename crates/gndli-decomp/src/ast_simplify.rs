//! Readability-focused, semantics-preserving AST simplification passes:
//! single-use local copy propagation, dead/write-only store elimination,
//! `(unsigned)(x - a) <= span` range-check folding, `enum` variant constant substitution,
//! and declaration-at-first-def sinking for single-def C11/Rust locals.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp,
    MAX_AST_DEPTH,
};

#[derive(Clone, Copy, Default)]
struct VarRw {
    reads: usize,
    writes: usize,
    addr_taken: bool,
}

/// Preserve the implicit narrowing, sign, or boolean conversion of `lhs = rhs` when eliminating
/// the assignment to `lhs` (e.g. `uint8_t r = x; return r;` -> `return (uint8_t)x;`).
pub(crate) fn cast_to_assign_lhs(rhs: AstExpr, lhs_ty: &AstType) -> AstExpr {
    if &rhs.ty == lhs_ty || *lhs_ty == AstType::Void {
        rhs
    } else if let AstExprKind::IntLit(v) = rhs.kind
        && let AstType::Int { bits, signed } = *lhs_ty
        && (8..=64).contains(&bits)
    {
        AstExpr::int_lit(v & gndli_ir::bit_mask(bits), bits, signed, rhs.origin_addr)
    } else {
        let origin = rhs.origin_addr;
        AstExpr::new(
            AstExprKind::Cast {
                target: lhs_ty.clone(),
                expr: Box::new(rhs),
            },
            lhs_ty.clone(),
            origin,
        )
    }
}

/// Drop dead local assignments (write-only locals and immediately overwritten pure writes)
/// and fold `x = expr; return x;` into `return expr;` (preserving `x`'s conversion).
pub(crate) fn eliminate_dead_writes_and_ret_copy(func: &mut AstFunc) {
    let locals: BTreeMap<String, AstType> = func
        .locals
        .iter()
        .filter(|v| {
            v.name != "stack_frame"
                && !matches!(v.ty, AstType::Array { .. })
                && !matches!(&v.ty, AstType::Named { kind, .. } if kind == "struct" || kind == "union")
        })
        .map(|v| (v.name.clone(), v.ty.clone()))
        .collect();
    if locals.is_empty() {
        return;
    }
    let mut rw: BTreeMap<String, VarRw> = BTreeMap::new();
    count_rw_stmts(&func.body, &mut rw, 0);
    let body = core::mem::take(&mut func.body);
    func.body = clean_dead_stmts(body, &locals, &rw, 0);
}

fn clean_dead_stmts(
    stmts: Vec<AstStmt>,
    locals: &BTreeMap<String, AstType>,
    rw: &BTreeMap<String, VarRw>,
    depth: usize,
) -> Vec<AstStmt> {
    if depth > MAX_AST_DEPTH {
        return stmts;
    }
    let mut rec = Vec::with_capacity(stmts.len());
    for s in stmts {
        let addr = s.origin_addr;
        let kind = match s.kind {
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => AstStmtKind::If {
                cond,
                then_body: clean_dead_stmts(then_body, locals, rw, depth + 1),
                else_body: else_body.map(|eb| clean_dead_stmts(eb, locals, rw, depth + 1)),
            },
            AstStmtKind::While { cond, body } => AstStmtKind::While {
                cond,
                body: clean_dead_stmts(body, locals, rw, depth + 1),
            },
            AstStmtKind::DoWhile { body, cond } => AstStmtKind::DoWhile {
                body: clean_dead_stmts(body, locals, rw, depth + 1),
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
                body: clean_dead_stmts(body, locals, rw, depth + 1),
            },
            AstStmtKind::Switch {
                selector,
                mut arms,
                default,
            } => {
                for arm in &mut arms {
                    let ab = core::mem::take(&mut arm.body);
                    arm.body = clean_dead_stmts(ab, locals, rw, depth + 1);
                }
                AstStmtKind::Switch {
                    selector,
                    arms,
                    default: default.map(|d| clean_dead_stmts(d, locals, rw, depth + 1)),
                }
            }
            AstStmtKind::Block(inner) => {
                AstStmtKind::Block(clean_dead_stmts(inner, locals, rw, depth + 1))
            }
            other => other,
        };
        rec.push(AstStmt::new(kind, addr));
    }

    let mut out: Vec<AstStmt> = Vec::with_capacity(rec.len());
    for stmt in rec {
        // Drop write-only local assignment (keeping side effects of RHS if any).
        if let AstStmtKind::Assign { ref lhs, ref rhs } = stmt.kind
            && let AstExprKind::Var(ref name) = lhs.kind
            && locals.contains_key(name)
            && let Some(stat) = rw.get(name)
            && stat.reads == 0
            && !stat.addr_taken
        {
            if !rhs.is_pure() {
                out.push(AstStmt::new(
                    AstStmtKind::Expr(rhs.clone()),
                    stmt.origin_addr,
                ));
            }
            continue;
        }
        // Fold `x = expr; return x;` -> `return (T_x)expr;` when `x` is a local variable.
        if let AstStmtKind::Return(Some(AstExpr {
            kind: AstExprKind::Var(ref rname),
            ..
        })) = stmt.kind
            && let Some(local_ty) = locals.get(rname)
            && let Some(prev) = out.last()
            && let AstStmtKind::Assign {
                lhs:
                    AstExpr {
                        kind: AstExprKind::Var(ref lname),
                        ty: ref lhs_ty,
                        ..
                    },
                ref rhs,
            } = prev.kind
            && lname == rname
            && !rw.get(rname).is_some_and(|st| st.addr_taken)
        {
            let target_ty = if *local_ty != AstType::Void {
                local_ty
            } else {
                lhs_ty
            };
            let ret_expr = cast_to_assign_lhs(rhs.clone(), target_ty);
            let _ = out.pop(); // HYGIENE: just inspected `out.last()` above
            out.push(AstStmt::new(
                AstStmtKind::Return(Some(ret_expr)),
                stmt.origin_addr,
            ));
            continue;
        }
        // Drop immediately overwritten pure assignment `x = e1; x = e2;` (when `e2` doesn't read `x`).
        if let AstStmtKind::Assign {
            lhs:
                AstExpr {
                    kind: AstExprKind::Var(ref name2),
                    ..
                },
            ref rhs,
        } = stmt.kind
            && locals.contains_key(name2)
            && !rw.get(name2).is_some_and(|st| st.addr_taken)
            && rhs.is_pure()
            && !expr_reads_var(rhs, name2)
            && let Some(prev) = out.last()
            && let AstStmtKind::Assign {
                lhs:
                    AstExpr {
                        kind: AstExprKind::Var(ref name1),
                        ..
                    },
                rhs: ref rhs1,
            } = prev.kind
            && name1 == name2
            && rhs1.is_pure()
        {
            let _ = out.pop(); // HYGIENE: just inspected `out.last()` above
        }
        out.push(stmt);
    }
    out
}

/// Propagate single-def, single-use pure (or simple single-load) local assignments into their
/// unique subsequent use within the same straight-line block without crossing clobbers, labels,
/// gotos, or loop boundaries.
pub(crate) fn propagate_single_use_locals(func: &mut AstFunc) {
    let locals: BTreeMap<String, AstType> = func
        .locals
        .iter()
        .filter(|v| {
            v.name != "stack_frame"
                && !matches!(v.ty, AstType::Array { .. })
                && !matches!(&v.ty, AstType::Named { kind, .. } if kind == "struct" || kind == "union")
        })
        .map(|v| (v.name.clone(), v.ty.clone()))
        .collect();
    if locals.is_empty() {
        return;
    }
    // First replace single-def copies of unmodified parameters (`var_1 = y;` -> `y`).
    let mut rw0 = BTreeMap::new();
    count_rw_stmts(&func.body, &mut rw0, 0);
    let immutable_params: BTreeMap<String, AstType> = func
        .params
        .iter()
        .filter(|p| {
            !rw0.get(&p.name)
                .is_some_and(|st| st.writes > 0 || st.addr_taken)
        })
        .map(|p| (p.name.clone(), p.ty.clone()))
        .collect();
    if !immutable_params.is_empty() {
        let mut param_aliases: BTreeMap<String, AstExpr> = BTreeMap::new();
        let mut drop_names: BTreeSet<String> = BTreeSet::new();
        for s in &func.body {
            if let AstStmtKind::Assign { lhs, rhs } = &s.kind
                && let (AstExprKind::Var(lname), AstExprKind::Var(pname)) = (&lhs.kind, &rhs.kind)
                && let Some(lty) = locals.get(lname)
                && let Some(pty) = immutable_params.get(pname)
                && lty == pty
                && rw0
                    .get(lname)
                    .is_some_and(|st| st.writes == 1 && !st.addr_taken)
            {
                param_aliases.insert(lname.clone(), rhs.clone());
                drop_names.insert(lname.clone());
            }
        }
        if !param_aliases.is_empty() {
            func.body.retain(|s| {
                !matches!(&s.kind, AstStmtKind::Assign { lhs: AstExpr { kind: AstExprKind::Var(n), .. }, .. } if drop_names.contains(n))
            });
            for (old, repl) in &param_aliases {
                replace_var_everywhere_stmts(&mut func.body, old, repl, 0);
            }
        }
    }

    for _pass in 0..3 {
        let mut rw = BTreeMap::new();
        count_rw_stmts(&func.body, &mut rw, 0);
        let mut changed = false;
        let body = core::mem::take(&mut func.body);
        func.body = prop_stmts(body, &locals, &rw, &mut changed, 0);
        if !changed {
            break;
        }
    }
}

fn prop_stmts(
    stmts: Vec<AstStmt>,
    locals: &BTreeMap<String, AstType>,
    rw: &BTreeMap<String, VarRw>,
    changed: &mut bool,
    depth: usize,
) -> Vec<AstStmt> {
    if depth > MAX_AST_DEPTH {
        return stmts;
    }
    let mut rec: Vec<AstStmt> = Vec::with_capacity(stmts.len());
    for s in stmts {
        let addr = s.origin_addr;
        let kind = match s.kind {
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => AstStmtKind::If {
                cond,
                then_body: prop_stmts(then_body, locals, rw, changed, depth + 1),
                else_body: else_body.map(|eb| prop_stmts(eb, locals, rw, changed, depth + 1)),
            },
            AstStmtKind::While { cond, body } => AstStmtKind::While {
                cond,
                body: prop_stmts(body, locals, rw, changed, depth + 1),
            },
            AstStmtKind::DoWhile { body, cond } => AstStmtKind::DoWhile {
                body: prop_stmts(body, locals, rw, changed, depth + 1),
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
                body: prop_stmts(body, locals, rw, changed, depth + 1),
            },
            AstStmtKind::Switch {
                selector,
                mut arms,
                default,
            } => {
                for arm in &mut arms {
                    let ab = core::mem::take(&mut arm.body);
                    arm.body = prop_stmts(ab, locals, rw, changed, depth + 1);
                }
                AstStmtKind::Switch {
                    selector,
                    arms,
                    default: default.map(|d| prop_stmts(d, locals, rw, changed, depth + 1)),
                }
            }
            AstStmtKind::Block(inner) => {
                AstStmtKind::Block(prop_stmts(inner, locals, rw, changed, depth + 1))
            }
            other => other,
        };
        rec.push(AstStmt::new(kind, addr));
    }

    let mut drop_flags = vec![false; rec.len()];
    let mut i = 0usize;
    while i + 1 < rec.len() {
        let cand = match &rec[i].kind {
            AstStmtKind::Assign { lhs, rhs } => match &lhs.kind {
                AstExprKind::Var(name) => {
                    if let Some(lty) = locals.get(name)
                        && let Some(stat) = rw.get(name)
                        && stat.writes == 1
                        && stat.reads == 1
                        && !stat.addr_taken
                        && !expr_reads_var(rhs, name)
                        && is_inlineable_rhs(rhs)
                        && (rhs.ty == *lty
                            || (rhs.ty.is_int_or_bool()
                                && lty.is_int_or_bool()
                                && rhs.ty.bit_width() == lty.bit_width())
                            || matches!(rhs.kind, AstExprKind::StrLit(_)))
                    {
                        let repl = if matches!(rhs.kind, AstExprKind::StrLit(_)) {
                            rhs.clone()
                        } else {
                            cast_to_assign_lhs(rhs.clone(), lty)
                        };
                        Some((name.clone(), repl))
                    } else {
                        None
                    }
                }
                _ => None,
            },
            _ => None,
        };
        let Some((name, rhs)) = cand else {
            i += 1;
            continue;
        };
        let mut deps = gndli_core::new_fast_set();
        collect_expr_reads(&rhs, &mut deps);
        let rhs_reads_mem = expr_reads_mem(&rhs)
            || deps
                .iter()
                .any(|d| rw.get(d).is_some_and(|st| st.addr_taken));
        let mut found = None;
        let scan_end = if rec.len() > 512 {
            (i + 1 + 256).min(rec.len())
        } else {
            rec.len()
        };
        for (j, target) in rec[..scan_end].iter().enumerate().skip(i + 1) {
            if matches!(target.kind, AstStmtKind::Label(_) | AstStmtKind::Goto(_)) {
                break;
            }
            if stmt_reads_var_shallow(target, &name) == 1
                && stmt_reads_var_deep(target, &name) == 1
                && !matches!(
                    target.kind,
                    AstStmtKind::While { .. }
                        | AstStmtKind::DoWhile { .. }
                        | AstStmtKind::For { .. }
                )
            {
                found = Some(j);
                break;
            }
            if stmt_reads_var_deep(target, &name) > 0 {
                break;
            }
            if stmt_clobbers(target, &deps, rhs_reads_mem) {
                break;
            }
        }
        if let Some(j) = found
            && replace_var_in_stmt_shallow(&mut rec[j], &name, &rhs)
        {
            drop_flags[i] = true;
            *changed = true;
        }
        i += 1;
    }

    rec.into_iter()
        .enumerate()
        .filter_map(|(idx, s)| (!drop_flags[idx]).then_some(s))
        .collect()
}

fn is_inlineable_rhs(expr: &AstExpr) -> bool {
    expr_node_count(expr) <= 28 && !expr_has_call_or_div(expr)
}

fn expr_node_count(root: &AstExpr) -> usize {
    let mut stack = vec![root];
    let mut n = 0usize;
    while let Some(e) = stack.pop() {
        n += 1;
        if n > 32 {
            return n;
        }
        push_expr_children(e, &mut stack);
    }
    n
}

fn expr_has_call_or_div(root: &AstExpr) -> bool {
    let mut stack = vec![root];
    while let Some(e) = stack.pop() {
        match &e.kind {
            AstExprKind::Call { .. } | AstExprKind::Raw(_) => return true,
            AstExprKind::Binary {
                op: AstBinaryOp::Div | AstBinaryOp::Rem,
                ..
            } => return true,
            _ => push_expr_children(e, &mut stack),
        }
    }
    false
}

fn expr_reads_mem(root: &AstExpr) -> bool {
    let mut stack = vec![root];
    while let Some(e) = stack.pop() {
        match &e.kind {
            AstExprKind::Unary {
                op: AstUnaryOp::Deref,
                ..
            }
            | AstExprKind::Index { .. }
            | AstExprKind::Member { is_arrow: true, .. }
            | AstExprKind::Global { .. }
            | AstExprKind::Call { .. }
            | AstExprKind::Raw(_) => return true,
            _ => push_expr_children(e, &mut stack),
        }
    }
    false
}

fn stmt_clobbers(stmt: &AstStmt, deps: &gndli_core::FastSet<String>, reads_mem: bool) -> bool {
    let mut stack = vec![stmt];
    while let Some(s) = stack.pop() {
        match &s.kind {
            AstStmtKind::Assign { lhs, rhs } => {
                if let AstExprKind::Var(n) = &lhs.kind {
                    if deps.contains(n) {
                        return true;
                    }
                } else if reads_mem {
                    return true;
                }
                if reads_mem && expr_has_call(rhs) {
                    return true;
                }
            }
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                if reads_mem && expr_has_call(e) {
                    return true;
                }
            }
            AstStmtKind::VarDecl { var, init } => {
                if deps.contains(&var.name) {
                    return true;
                }
                if reads_mem && init.as_ref().is_some_and(expr_has_call) {
                    return true;
                }
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                if reads_mem && expr_has_call(cond) {
                    return true;
                }
                stack.extend(then_body.iter());
                if let Some(eb) = else_body {
                    stack.extend(eb.iter());
                }
            }
            AstStmtKind::While { .. }
            | AstStmtKind::DoWhile { .. }
            | AstStmtKind::For { .. }
            | AstStmtKind::Switch { .. }
            | AstStmtKind::Goto(_)
            | AstStmtKind::Label(_) => return true,
            AstStmtKind::Block(inner) => stack.extend(inner.iter()),
            AstStmtKind::Break
            | AstStmtKind::Continue
            | AstStmtKind::Return(None)
            | AstStmtKind::Comment(_) => {}
        }
    }
    false
}

fn expr_has_call(root: &AstExpr) -> bool {
    let mut stack = vec![root];
    while let Some(e) = stack.pop() {
        if matches!(e.kind, AstExprKind::Call { .. } | AstExprKind::Raw(_)) {
            return true;
        }
        push_expr_children(e, &mut stack);
    }
    false
}

fn stmt_reads_var_shallow(stmt: &AstStmt, target: &str) -> usize {
    match &stmt.kind {
        AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => count_var_in_expr(e, target),
        AstStmtKind::Assign { lhs, rhs } => {
            let l = match &lhs.kind {
                AstExprKind::Var(_) => 0,
                _ => count_var_in_expr(lhs, target),
            };
            l + count_var_in_expr(rhs, target)
        }
        AstStmtKind::VarDecl { init: Some(e), .. } => count_var_in_expr(e, target),
        AstStmtKind::If { cond, .. } => count_var_in_expr(cond, target),
        AstStmtKind::Switch { selector, .. } => count_var_in_expr(selector, target),
        _ => 0,
    }
}

fn stmt_reads_var_deep(stmt: &AstStmt, target: &str) -> usize {
    let mut rw = BTreeMap::new();
    count_rw_stmts(core::slice::from_ref(stmt), &mut rw, 0);
    rw.get(target).map_or(0, |st| st.reads)
}

fn replace_var_in_stmt_shallow(stmt: &mut AstStmt, target: &str, repl: &AstExpr) -> bool {
    match &mut stmt.kind {
        AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => replace_var_in_expr(e, target, repl),
        AstStmtKind::Assign { lhs, rhs } => {
            let l = if matches!(lhs.kind, AstExprKind::Var(_)) {
                false
            } else {
                replace_var_in_expr(lhs, target, repl)
            };
            l | replace_var_in_expr(rhs, target, repl)
        }
        AstStmtKind::VarDecl { init: Some(e), .. } => replace_var_in_expr(e, target, repl),
        AstStmtKind::If { cond, .. } => replace_var_in_expr(cond, target, repl),
        AstStmtKind::Switch { selector, .. } => replace_var_in_expr(selector, target, repl),
        _ => false,
    }
}

fn replace_var_everywhere_stmts(stmts: &mut [AstStmt], target: &str, repl: &AstExpr, depth: usize) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        let _ = replace_var_in_stmt_shallow(s, target, repl); // HYGIENE: best-effort in-place rewrite
        match &mut s.kind {
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                replace_var_everywhere_stmts(then_body, target, repl, depth + 1);
                if let Some(eb) = else_body {
                    replace_var_everywhere_stmts(eb, target, repl, depth + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                let _ = replace_var_in_expr(cond, target, repl); // HYGIENE: in-place rewrite
                replace_var_everywhere_stmts(body, target, repl, depth + 1);
            }
            AstStmtKind::Block(body) => {
                replace_var_everywhere_stmts(body, target, repl, depth + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    replace_var_everywhere_stmts(core::slice::from_mut(i), target, repl, depth + 1);
                }
                if let Some(c) = cond {
                    let _ = replace_var_in_expr(c, target, repl); // HYGIENE: in-place rewrite
                }
                if let Some(st) = step {
                    replace_var_everywhere_stmts(
                        core::slice::from_mut(st),
                        target,
                        repl,
                        depth + 1,
                    );
                }
                replace_var_everywhere_stmts(body, target, repl, depth + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    replace_var_everywhere_stmts(&mut a.body, target, repl, depth + 1);
                }
                if let Some(d) = default {
                    replace_var_everywhere_stmts(d, target, repl, depth + 1);
                }
            }
            _ => {}
        }
    }
}

fn replace_var_in_expr(expr: &mut AstExpr, target: &str, repl: &AstExpr) -> bool {
    match &mut expr.kind {
        AstExprKind::Var(n) if n == target => {
            *expr = repl.clone();
            true
        }
        AstExprKind::Unary { arg, .. }
        | AstExprKind::Cast { expr: arg, .. }
        | AstExprKind::Member { base: arg, .. } => replace_var_in_expr(arg, target, repl),
        AstExprKind::Binary { lhs, rhs, .. }
        | AstExprKind::Index {
            base: lhs,
            index: rhs,
        } => replace_var_in_expr(lhs, target, repl) | replace_var_in_expr(rhs, target, repl),
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            replace_var_in_expr(cond, target, repl)
                | replace_var_in_expr(then_expr, target, repl)
                | replace_var_in_expr(else_expr, target, repl)
        }
        AstExprKind::Call { callee, args, .. } => {
            let mut hit = replace_var_in_expr(callee, target, repl);
            for a in args {
                hit |= replace_var_in_expr(a, target, repl);
            }
            hit
        }
        _ => false,
    }
}

/// Fold unsigned range checks `(uintN_t)(x - a) <= span` (and `< span`) into `x >= a && x <= b`
/// when `x` is a compact pure expression and `a + span` does not wrap `N`-bit unsigned arithmetic.
pub(crate) fn fold_range_check_expr(
    op: AstBinaryOp,
    lhs: &AstExpr,
    rhs: &AstExpr,
    addr: Option<gndli_core::Address>,
) -> Option<AstExpr> {
    if !matches!(op, AstBinaryOp::Le | AstBinaryOp::Lt) {
        return None;
    }
    let AstExprKind::IntLit(raw_span) = rhs.kind else {
        return None;
    };
    let span = if op == AstBinaryOp::Le {
        raw_span
    } else {
        raw_span.checked_sub(1)?
    };
    if span == 0 {
        return None;
    }
    let (inner_sub, cmp_bits) = match &lhs.kind {
        AstExprKind::Cast { target, expr } => match *target {
            AstType::Int {
                bits,
                signed: false,
            } if (8..=64).contains(&bits) => (expr.as_ref(), bits),
            _ => return None,
        },
        AstExprKind::Binary {
            op: AstBinaryOp::BitAnd,
            lhs: masked,
            rhs: mask_expr,
        } => {
            let AstExprKind::IntLit(mv) = mask_expr.kind else {
                return None;
            };
            let mb = match mv {
                0xff => 8u16,
                0xffff => 16u16,
                0xffff_ffff => 32u16,
                _ => return None,
            };
            (masked.as_ref(), mb)
        }
        AstExprKind::Binary { .. } => match lhs.ty {
            AstType::Int {
                bits,
                signed: false,
            } if (8..=64).contains(&bits) => (lhs, bits),
            _ => return None,
        },
        _ => return None,
    };
    let AstExprKind::Binary {
        op: AstBinaryOp::Sub,
        lhs: x,
        rhs: a_expr,
    } = &inner_sub.kind
    else {
        return None;
    };
    if !matches!(x.ty, AstType::Int { signed: false, bits } if bits <= cmp_bits) {
        return None;
    }
    if !x.is_pure() || expr_node_count(x) > 3 {
        return None;
    }
    let AstExprKind::IntLit(a) = a_expr.kind else {
        return None;
    };
    let max_u = gndli_ir::bit_mask(cmp_bits);
    if a == 0 || a > max_u || span > max_u.saturating_sub(a) {
        return None;
    }
    let b = a + span;
    if span == 1 {
        let eq_a = AstExpr::new(
            AstExprKind::Binary {
                op: AstBinaryOp::Eq,
                lhs: x.clone(),
                rhs: Box::new(AstExpr::int_lit(a, cmp_bits, false, addr)),
            },
            AstType::Bool,
            addr,
        );
        let eq_b = AstExpr::new(
            AstExprKind::Binary {
                op: AstBinaryOp::Eq,
                lhs: x.clone(),
                rhs: Box::new(AstExpr::int_lit(b, cmp_bits, false, addr)),
            },
            AstType::Bool,
            addr,
        );
        return Some(AstExpr::new(
            AstExprKind::Binary {
                op: AstBinaryOp::LogOr,
                lhs: Box::new(eq_a),
                rhs: Box::new(eq_b),
            },
            AstType::Bool,
            addr,
        ));
    }
    let lo_cmp = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Ge,
            lhs: x.clone(),
            rhs: Box::new(AstExpr::int_lit(a, cmp_bits, false, addr)),
        },
        AstType::Bool,
        addr,
    );
    let hi_cmp = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Le,
            lhs: x.clone(),
            rhs: Box::new(AstExpr::int_lit(b, cmp_bits, false, addr)),
        },
        AstType::Bool,
        addr,
    );
    Some(AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::LogAnd,
            lhs: Box::new(lo_cmp),
            rhs: Box::new(hi_cmp),
        },
        AstType::Bool,
        addr,
    ))
}

pub(crate) fn collect_stmt_all_vars(stmt: &AstStmt, out: &mut BTreeSet<String>) {
    let mut rw = BTreeMap::new();
    count_rw_stmts(core::slice::from_ref(stmt), &mut rw, 0);
    out.extend(rw.into_keys());
}

fn count_rw_stmts(stmts: &[AstStmt], out: &mut BTreeMap<String, VarRw>, depth: usize) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => count_rw_expr(e, out),
            AstStmtKind::Assign { lhs, rhs } => {
                if let AstExprKind::Var(n) = &lhs.kind {
                    out.entry(n.clone()).or_default().writes += 1;
                } else {
                    count_rw_expr(lhs, out);
                }
                count_rw_expr(rhs, out);
            }
            AstStmtKind::VarDecl { var, init } => {
                out.entry(var.name.clone()).or_default().writes += 1;
                if let Some(e) = init {
                    count_rw_expr(e, out);
                }
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                count_rw_expr(cond, out);
                count_rw_stmts(then_body, out, depth + 1);
                if let Some(eb) = else_body {
                    count_rw_stmts(eb, out, depth + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                count_rw_expr(cond, out);
                count_rw_stmts(body, out, depth + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    count_rw_stmts(core::slice::from_ref(i), out, depth + 1);
                }
                if let Some(c) = cond {
                    count_rw_expr(c, out);
                }
                if let Some(st) = step {
                    count_rw_stmts(core::slice::from_ref(st), out, depth + 1);
                }
                count_rw_stmts(body, out, depth + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                count_rw_expr(selector, out);
                for arm in arms {
                    count_rw_stmts(&arm.body, out, depth + 1);
                }
                if let Some(d) = default {
                    count_rw_stmts(d, out, depth + 1);
                }
            }
            AstStmtKind::Block(inner) => count_rw_stmts(inner, out, depth + 1),
            _ => {}
        }
    }
}

fn count_rw_expr(root: &AstExpr, out: &mut BTreeMap<String, VarRw>) {
    let mut stack = vec![root];
    while let Some(e) = stack.pop() {
        match &e.kind {
            AstExprKind::Var(n) => out.entry(n.clone()).or_default().reads += 1,
            AstExprKind::Unary {
                op: AstUnaryOp::AddrOf,
                arg,
            } => {
                let cur = crate::strip_goto_loops::peel_addr_of_base(arg, &mut stack);
                if let AstExprKind::Var(n) = &cur.kind {
                    let st = out.entry(n.clone()).or_default();
                    st.reads += 1;
                    st.addr_taken = true;
                } else {
                    stack.push(cur);
                }
            }
            _ => push_expr_children(e, &mut stack),
        }
    }
}

fn collect_expr_reads(root: &AstExpr, out: &mut gndli_core::FastSet<String>) {
    let mut stack = vec![root];
    while let Some(e) = stack.pop() {
        if let AstExprKind::Var(n) = &e.kind {
            out.insert(n.clone());
        } else {
            push_expr_children(e, &mut stack);
        }
    }
}

fn count_var_in_expr(root: &AstExpr, target: &str) -> usize {
    let mut stack = vec![root];
    let mut n = 0usize;
    while let Some(e) = stack.pop() {
        if let AstExprKind::Var(v) = &e.kind
            && v == target
        {
            n += 1;
        }
        push_expr_children(e, &mut stack);
    }
    n
}

pub(crate) fn expr_reads_var(root: &AstExpr, target: &str) -> bool {
    count_var_in_expr(root, target) > 0
}

fn push_expr_children<'a>(e: &'a AstExpr, stack: &mut Vec<&'a AstExpr>) {
    match &e.kind {
        AstExprKind::Unary { arg, .. }
        | AstExprKind::Cast { expr: arg, .. }
        | AstExprKind::Member { base: arg, .. } => stack.push(arg),
        AstExprKind::Binary { lhs, rhs, .. }
        | AstExprKind::Index {
            base: lhs,
            index: rhs,
        } => {
            stack.push(lhs);
            stack.push(rhs);
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            stack.push(cond);
            stack.push(then_expr);
            stack.push(else_expr);
        }
        AstExprKind::Call { callee, args, .. } => {
            stack.push(callee);
            stack.extend(args.iter());
        }
        _ => {}
    }
}

/// Fold constant integer comparisons, unsigned `(x - c) < 1 -> x == c`, and post-narrowing
/// `x + (x << k) -> x * ((1 << k) + 1)` expressions.
pub(crate) fn fold_misc_binary(
    op: AstBinaryOp,
    l: &AstExpr,
    r: &AstExpr,
    ty: &AstType,
    type_id: Option<gndli_core::TypeId>,
    addr: Option<gndli_core::Address>,
) -> Option<AstExpr> {
    if let (AstExprKind::IntLit(lv), AstExprKind::IntLit(rv)) = (&l.kind, &r.kind)
        && matches!(
            op,
            AstBinaryOp::Eq
                | AstBinaryOp::Ne
                | AstBinaryOp::Lt
                | AstBinaryOp::Le
                | AstBinaryOp::Gt
                | AstBinaryOp::Ge
        )
    {
        let signed = matches!(l.ty, AstType::Int { signed: true, .. })
            && matches!(r.ty, AstType::Int { signed: true, .. });
        let w = l.ty.bit_width().max(r.ty.bit_width()).clamp(8, 128);
        let b = if signed {
            let (a, c) = (gndli_ir::sext_u128(*lv, w), gndli_ir::sext_u128(*rv, w));
            match op {
                AstBinaryOp::Eq => a == c,
                AstBinaryOp::Ne => a != c,
                AstBinaryOp::Lt => a < c,
                AstBinaryOp::Le => a <= c,
                AstBinaryOp::Gt => a > c,
                AstBinaryOp::Ge => a >= c,
                _ => unreachable!(),
            }
        } else {
            let m = gndli_ir::bit_mask(w);
            let (a, c) = (*lv & m, *rv & m);
            match op {
                AstBinaryOp::Eq => a == c,
                AstBinaryOp::Ne => a != c,
                AstBinaryOp::Lt => a < c,
                AstBinaryOp::Le => a <= c,
                AstBinaryOp::Gt => a > c,
                AstBinaryOp::Ge => a >= c,
                _ => unreachable!(),
            }
        };
        return Some(AstExpr::bool_lit(b, addr));
    }
    let sub_inner = match &l.kind {
        AstExprKind::Cast {
            target: AstType::Int { signed: false, .. },
            expr,
        } => expr.as_ref(),
        _ => l,
    };
    if let AstExprKind::Binary {
        op: AstBinaryOp::Sub,
        lhs: sx,
        rhs: sc,
    } = &sub_inner.kind
        && matches!(sc.kind, AstExprKind::IntLit(_))
        && (matches!(sx.ty, AstType::Int { signed: false, .. })
            || matches!(l.ty, AstType::Int { signed: false, .. }))
        && l.ty.bit_width() >= 32
        && !matches!(r.ty, AstType::Int { signed: true, .. })
        && l.ty.bit_width() == sx.ty.bit_width()
        && sx.ty.bit_width() == sub_inner.ty.bit_width()
    {
        let eq_op = match (op, &r.kind) {
            (AstBinaryOp::Lt, AstExprKind::IntLit(1))
            | (AstBinaryOp::Le, AstExprKind::IntLit(0)) => Some(AstBinaryOp::Eq),
            (AstBinaryOp::Ge, AstExprKind::IntLit(1))
            | (AstBinaryOp::Gt, AstExprKind::IntLit(0)) => Some(AstBinaryOp::Ne),
            _ => None,
        };
        if let Some(new_op) = eq_op {
            return Some(AstExpr {
                kind: AstExprKind::Binary {
                    op: new_op,
                    lhs: sx.clone(),
                    rhs: sc.clone(),
                },
                ty: AstType::Bool,
                type_id,
                origin_addr: addr,
            });
        }
    }
    if op == AstBinaryOp::Add && ty.is_int_or_bool() && ty.bit_width() <= 64 {
        if let Some((bx, k)) = match_ast_shl_const(r)
            && bx == l
            && bx.is_pure()
        {
            return Some(AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::Mul,
                    lhs: Box::new(l.clone()),
                    rhs: Box::new(AstExpr::int_lit(
                        (1u128 << k) + 1,
                        ty.bit_width(),
                        false,
                        addr,
                    )),
                },
                ty.clone(),
                addr,
            ));
        }
        if let Some((bx, k)) = match_ast_shl_const(l)
            && bx == r
            && bx.is_pure()
        {
            return Some(AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::Mul,
                    lhs: Box::new(r.clone()),
                    rhs: Box::new(AstExpr::int_lit(
                        (1u128 << k) + 1,
                        ty.bit_width(),
                        false,
                        addr,
                    )),
                },
                ty.clone(),
                addr,
            ));
        }
    }
    None
}

fn match_ast_shl_const(expr: &AstExpr) -> Option<(&AstExpr, u32)> {
    let AstExprKind::Binary {
        op: AstBinaryOp::Shl,
        lhs,
        rhs,
    } = &expr.kind
    else {
        return None;
    };
    let AstExprKind::IntLit(k) = rhs.kind else {
        return None;
    };
    (1..=16).contains(&k).then_some((lhs.as_ref(), k as u32))
}

pub(crate) fn collect_addr_taken(stmts: &[AstStmt]) -> gndli_core::FastSet<String> {
    let mut rw = BTreeMap::new();
    count_rw_stmts(stmts, &mut rw, 0);
    rw.into_iter()
        .filter_map(|(k, v)| v.addr_taken.then_some(k))
        .collect()
}

/// Merge consecutive `if (cond) { s1; } if (cond) { s2; }` blocks (e.g. ARM `IT`-block
/// predicated pairs) when `cond` is pure and `s1` cannot alter `cond` or jump away.
pub(crate) fn fuse_adjacent_ifs(
    stmts: Vec<AstStmt>,
    addr_taken: &gndli_core::FastSet<String>,
) -> Vec<AstStmt> {
    let mut out: Vec<AstStmt> = Vec::with_capacity(stmts.len());
    for stmt in stmts {
        let can_merge = if let AstStmtKind::If {
            cond: ref c2,
            else_body: None,
            ..
        } = stmt.kind
            && c2.is_pure()
            && let Some(AstStmt {
                kind:
                    AstStmtKind::If {
                        cond: c1,
                        then_body: t1,
                        else_body: None,
                    },
                ..
            }) = out.last()
            && c1 == c2
        {
            let mut cvars = gndli_core::new_fast_set();
            collect_expr_reads(c1, &mut cvars);
            let c_mem = expr_reads_mem(c1) || cvars.iter().any(|v| addr_taken.contains(v));
            !t1.iter().any(|s| {
                stmt_clobbers(s, &cvars, c_mem)
                    || matches!(
                        s.kind,
                        AstStmtKind::Return(_) | AstStmtKind::Break | AstStmtKind::Continue
                    )
            })
        } else {
            false
        };
        if can_merge
            && let Some(AstStmt {
                kind: AstStmtKind::If { then_body: t1, .. },
                ..
            }) = out.last_mut()
            && let AstStmtKind::If { then_body: t2, .. } = stmt.kind
        {
            t1.extend(t2);
        } else {
            out.push(stmt);
        }
    }
    out
}
