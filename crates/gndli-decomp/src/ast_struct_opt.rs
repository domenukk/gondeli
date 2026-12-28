// SPDX-License-Identifier: MIT OR Apache-2.0
//! Origin-address-insensitive structural equality and readability control-flow rewrites:
//! - Common-tail hoisting across `if`/`else` ignoring differing `origin_addr` metadata
//! - Nested `if` with identical `else` folding (`if (a) { if (b) S else T } else S`)
//! - Leading `do { ... } while (c);` extraction from `while (true) { body; if (c) continue; rest }`

use std::collections::BTreeSet;

use gndli_core::{FastSet, new_fast_set};

use crate::ast::{AstExpr, AstExprKind, AstStmt, AstStmtKind, AstSwitchArm, MAX_AST_DEPTH};
use crate::ast_cleanup::{collect_used_vars_stmts, negate_ast_expr};

/// Return `true` when two expressions are structurally identical, ignoring `origin_addr`.
pub(crate) fn expr_struct_eq(a: &AstExpr, b: &AstExpr, depth: usize) -> bool {
    if depth > MAX_AST_DEPTH {
        return false;
    }
    if a.ty != b.ty {
        return false;
    }
    match (&a.kind, &b.kind) {
        (AstExprKind::IntLit(x), AstExprKind::IntLit(y)) => x == y,
        (AstExprKind::BoolLit(x), AstExprKind::BoolLit(y)) => x == y,
        (
            AstExprKind::FloatLit {
                bits: b1,
                raw_bits: r1,
            },
            AstExprKind::FloatLit {
                bits: b2,
                raw_bits: r2,
            },
        ) => b1 == b2 && r1 == r2,
        (AstExprKind::StrLit(x), AstExprKind::StrLit(y))
        | (AstExprKind::Var(x), AstExprKind::Var(y))
        | (AstExprKind::Raw(x), AstExprKind::Raw(y)) => x == y,
        (
            AstExprKind::Global { name: n1, addr: a1 },
            AstExprKind::Global { name: n2, addr: a2 },
        ) => n1 == n2 && a1 == a2,
        (AstExprKind::Unary { op: o1, arg: e1 }, AstExprKind::Unary { op: o2, arg: e2 }) => {
            o1 == o2 && expr_struct_eq(e1, e2, depth + 1)
        }
        (
            AstExprKind::Binary {
                op: o1,
                lhs: l1,
                rhs: r1,
            },
            AstExprKind::Binary {
                op: o2,
                lhs: l2,
                rhs: r2,
            },
        ) => o1 == o2 && expr_struct_eq(l1, l2, depth + 1) && expr_struct_eq(r1, r2, depth + 1),
        (
            AstExprKind::Cast {
                target: t1,
                expr: e1,
            },
            AstExprKind::Cast {
                target: t2,
                expr: e2,
            },
        ) => t1 == t2 && expr_struct_eq(e1, e2, depth + 1),
        (
            AstExprKind::Index {
                base: b1,
                index: i1,
            },
            AstExprKind::Index {
                base: b2,
                index: i2,
            },
        ) => expr_struct_eq(b1, b2, depth + 1) && expr_struct_eq(i1, i2, depth + 1),
        (
            AstExprKind::Member {
                base: b1,
                field: f1,
                is_arrow: a1,
            },
            AstExprKind::Member {
                base: b2,
                field: f2,
                is_arrow: a2,
            },
        ) => a1 == a2 && f1 == f2 && expr_struct_eq(b1, b2, depth + 1),
        (
            AstExprKind::Ternary {
                cond: c1,
                then_expr: t1,
                else_expr: e1,
            },
            AstExprKind::Ternary {
                cond: c2,
                then_expr: t2,
                else_expr: e2,
            },
        ) => {
            expr_struct_eq(c1, c2, depth + 1)
                && expr_struct_eq(t1, t2, depth + 1)
                && expr_struct_eq(e1, e2, depth + 1)
        }
        (
            AstExprKind::Call {
                callee: c1,
                args: a1,
                target_addr: ta1,
            },
            AstExprKind::Call {
                callee: c2,
                args: a2,
                target_addr: ta2,
            },
        ) => {
            ta1 == ta2
                && a1.len() == a2.len()
                && expr_struct_eq(c1, c2, depth + 1)
                && a1
                    .iter()
                    .zip(a2.iter())
                    .all(|(x, y)| expr_struct_eq(x, y, depth + 1))
        }
        _ => false,
    }
}

/// Return `true` when two statement slices are structurally identical, ignoring `origin_addr`.
pub(crate) fn stmts_struct_eq(a: &[AstStmt], b: &[AstStmt], depth: usize) -> bool {
    if depth > MAX_AST_DEPTH || a.len() != b.len() {
        return false;
    }
    a.iter()
        .zip(b.iter())
        .all(|(x, y)| stmt_struct_eq(x, y, depth + 1))
}

/// Return `true` when two statements are structurally identical, ignoring `origin_addr`.
pub(crate) fn stmt_struct_eq(a: &AstStmt, b: &AstStmt, depth: usize) -> bool {
    if depth > MAX_AST_DEPTH {
        return false;
    }
    match (&a.kind, &b.kind) {
        (AstStmtKind::Expr(e1), AstStmtKind::Expr(e2)) => expr_struct_eq(e1, e2, 0),
        (AstStmtKind::Assign { lhs: l1, rhs: r1 }, AstStmtKind::Assign { lhs: l2, rhs: r2 }) => {
            expr_struct_eq(l1, l2, 0) && expr_struct_eq(r1, r2, 0)
        }
        (AstStmtKind::Return(o1), AstStmtKind::Return(o2)) => match (o1, o2) {
            (Some(e1), Some(e2)) => expr_struct_eq(e1, e2, 0),
            (None, None) => true,
            _ => false,
        },
        (AstStmtKind::Break, AstStmtKind::Break)
        | (AstStmtKind::Continue, AstStmtKind::Continue) => true,
        (AstStmtKind::Goto(l1), AstStmtKind::Goto(l2))
        | (AstStmtKind::Label(l1), AstStmtKind::Label(l2))
        | (AstStmtKind::Comment(l1), AstStmtKind::Comment(l2)) => l1 == l2,
        (
            AstStmtKind::If {
                cond: c1,
                then_body: t1,
                else_body: e1,
            },
            AstStmtKind::If {
                cond: c2,
                then_body: t2,
                else_body: e2,
            },
        ) => {
            expr_struct_eq(c1, c2, 0)
                && stmts_struct_eq(t1, t2, depth + 1)
                && match (e1, e2) {
                    (Some(x), Some(y)) => stmts_struct_eq(x, y, depth + 1),
                    (None, None) => true,
                    _ => false,
                }
        }
        (AstStmtKind::While { cond: c1, body: b1 }, AstStmtKind::While { cond: c2, body: b2 })
        | (
            AstStmtKind::DoWhile { body: b1, cond: c1 },
            AstStmtKind::DoWhile { body: b2, cond: c2 },
        ) => expr_struct_eq(c1, c2, 0) && stmts_struct_eq(b1, b2, depth + 1),
        (AstStmtKind::Block(b1), AstStmtKind::Block(b2)) => stmts_struct_eq(b1, b2, depth + 1),
        (
            AstStmtKind::Switch {
                selector: s1,
                arms: a1,
                default: d1,
            },
            AstStmtKind::Switch {
                selector: s2,
                arms: a2,
                default: d2,
            },
        ) => {
            let arm_eq = |x: &AstSwitchArm, y: &AstSwitchArm| {
                x.values == y.values
                    && x.falls_through == y.falls_through
                    && stmts_struct_eq(&x.body, &y.body, depth + 1)
            };
            expr_struct_eq(s1, s2, 0)
                && a1.len() == a2.len()
                && a1.iter().zip(a2.iter()).all(|(x, y)| arm_eq(x, y))
                && match (d1, d2) {
                    (Some(x), Some(y)) => stmts_struct_eq(x, y, depth + 1),
                    (None, None) => true,
                    _ => false,
                }
        }
        _ => false,
    }
}

/// Run structural readability passes (common-head hoisting, nested `if` with identical `else`
/// folding, and leading `do-while` extraction).
pub(crate) fn run_struct_opt(stmts: Vec<AstStmt>) -> Vec<AstStmt> {
    let s0 = hoist_common_heads(stmts, 0);
    let s1 = merge_nested_if_same_else(s0, 0);
    let s1b = flatten_leading_inf_loops(s1, 0);
    let s2 = split_leading_do_while(s1b, 0);
    prune_after_infinite_loop(s2, 0)
}

pub(crate) fn stmt_has_unscoped_break(s: &AstStmt, depth: usize) -> bool {
    if depth > MAX_AST_DEPTH {
        return true;
    }
    match &s.kind {
        AstStmtKind::Break => true,
        AstStmtKind::If {
            then_body,
            else_body,
            ..
        } => {
            then_body
                .iter()
                .any(|x| stmt_has_unscoped_break(x, depth + 1))
                || else_body
                    .as_deref()
                    .is_some_and(|eb| eb.iter().any(|x| stmt_has_unscoped_break(x, depth + 1)))
        }
        AstStmtKind::Block(b) => b.iter().any(|x| stmt_has_unscoped_break(x, depth + 1)),
        AstStmtKind::While { .. }
        | AstStmtKind::DoWhile { .. }
        | AstStmtKind::For { .. }
        | AstStmtKind::Switch { .. } => false,
        _ => false,
    }
}

fn prune_after_infinite_loop(stmts: Vec<AstStmt>, depth: usize) -> Vec<AstStmt> {
    if depth > MAX_AST_DEPTH {
        return stmts;
    }
    let mut out = Vec::with_capacity(stmts.len());
    let last_label_idx = stmts.iter().rposition(|x| has_any_label(x, 0));
    let mut dead = false;
    for (idx, mut s) in stmts.into_iter().enumerate() {
        if dead {
            if !has_any_label(&s, 0) {
                // Keep unreachable `VarDecl`s (without their dead initializer) when a later label
                // remains in the same block so a `goto` cannot reference an undeclared variable.
                if last_label_idx.is_some_and(|li| idx < li)
                    && let AstStmtKind::VarDecl { var, .. } = s.kind
                {
                    out.push(AstStmt::new(
                        AstStmtKind::VarDecl { var, init: None },
                        s.origin_addr,
                    ));
                }
                continue;
            }
            dead = false;
        }
        match &mut s.kind {
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                *then_body = prune_after_infinite_loop(core::mem::take(then_body), depth + 1);
                if let Some(eb) = else_body {
                    *eb = prune_after_infinite_loop(core::mem::take(eb), depth + 1);
                }
            }
            AstStmtKind::While { cond, body } => {
                *body = prune_after_infinite_loop(core::mem::take(body), depth + 1);
                if matches!(cond.kind, crate::ast::AstExprKind::BoolLit(true))
                    && !body.iter().any(|x| stmt_has_unscoped_break(x, 0))
                {
                    dead = true;
                }
            }
            AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => {
                *body = prune_after_infinite_loop(core::mem::take(body), depth + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    a.body = prune_after_infinite_loop(core::mem::take(&mut a.body), depth + 1);
                }
                if let Some(d) = default {
                    *d = prune_after_infinite_loop(core::mem::take(d), depth + 1);
                }
            }
            _ => {}
        }
        out.push(s);
    }
    out
}

fn hoist_common_heads(stmts: Vec<AstStmt>, depth: usize) -> Vec<AstStmt> {
    if depth > MAX_AST_DEPTH {
        return stmts;
    }
    let mut out = Vec::with_capacity(stmts.len());
    for s in stmts {
        let addr = s.origin_addr;
        match s.kind {
            AstStmtKind::If {
                cond,
                then_body,
                else_body: Some(eb),
            } => {
                let tb = hoist_common_heads(then_body, depth + 1);
                let eb = hoist_common_heads(eb, depth + 1);
                let mut cond_vars = BTreeSet::new();
                crate::ast_cleanup::collect_used_vars_expr(&cond, &mut cond_vars);
                let mut prefix_len = 0usize;
                if cond.is_pure() {
                    while prefix_len < tb.len() && prefix_len < eb.len() {
                        let a = &tb[prefix_len];
                        let b = &eb[prefix_len];
                        let is_safe_assign = matches!(
                            &a.kind,
                            AstStmtKind::Assign { lhs: AstExpr { kind: AstExprKind::Var(vn), .. }, rhs }
                                if !cond_vars.contains(vn) && rhs.is_pure()
                        );
                        if is_safe_assign && stmt_struct_eq(a, b, 0) {
                            prefix_len += 1;
                        } else {
                            break;
                        }
                    }
                }
                if prefix_len > 0 {
                    out.extend(tb[..prefix_len].iter().cloned());
                    let new_tb = tb[prefix_len..].to_vec();
                    let new_eb = eb[prefix_len..].to_vec();
                    if !(new_tb.is_empty() && new_eb.is_empty()) {
                        out.push(AstStmt::new(
                            AstStmtKind::If {
                                cond,
                                then_body: new_tb,
                                else_body: (!new_eb.is_empty()).then_some(new_eb),
                            },
                            addr,
                        ));
                    }
                } else {
                    out.push(AstStmt::new(
                        AstStmtKind::If {
                            cond,
                            then_body: tb,
                            else_body: Some(eb),
                        },
                        addr,
                    ));
                }
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body: None,
            } => out.push(AstStmt::new(
                AstStmtKind::If {
                    cond,
                    then_body: hoist_common_heads(then_body, depth + 1),
                    else_body: None,
                },
                addr,
            )),
            AstStmtKind::While { cond, body } => out.push(AstStmt::new(
                AstStmtKind::While {
                    cond,
                    body: hoist_common_heads(body, depth + 1),
                },
                addr,
            )),
            AstStmtKind::DoWhile { body, cond } => out.push(AstStmt::new(
                AstStmtKind::DoWhile {
                    body: hoist_common_heads(body, depth + 1),
                    cond,
                },
                addr,
            )),
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => out.push(AstStmt::new(
                AstStmtKind::For {
                    init,
                    cond,
                    step,
                    body: hoist_common_heads(body, depth + 1),
                },
                addr,
            )),
            AstStmtKind::Switch {
                selector,
                mut arms,
                default,
            } => {
                for a in &mut arms {
                    let ab = core::mem::take(&mut a.body);
                    a.body = hoist_common_heads(ab, depth + 1);
                }
                out.push(AstStmt::new(
                    AstStmtKind::Switch {
                        selector,
                        arms,
                        default: default.map(|d| hoist_common_heads(d, depth + 1)),
                    },
                    addr,
                ));
            }
            AstStmtKind::Block(b) => {
                out.push(AstStmt::new(
                    AstStmtKind::Block(hoist_common_heads(b, depth + 1)),
                    addr,
                ));
            }
            other => out.push(AstStmt::new(other, addr)),
        }
    }
    out
}

/// Return `true` when storing a `src` expression into a `dst` variable and branching on `if (dst)`
/// preserves the exact truthiness of `if (src)` (no narrowing truncation or float-to-int cast).
fn truthiness_preserved(dst: &crate::ast::AstType, src: &crate::ast::AstType) -> bool {
    use crate::ast::AstType;
    if dst == src {
        return true;
    }
    match (dst, src) {
        (AstType::Bool, AstType::Int { .. } | AstType::Bool | AstType::Ptr { .. }) => true,
        (AstType::Int { bits: db, .. }, AstType::Int { bits: sb, .. }) => db >= sb,
        (AstType::Int { .. }, AstType::Bool) => true,
        _ => false,
    }
}

pub(crate) fn stmts_have_any_goto(stmts: &[AstStmt], depth: usize) -> bool {
    if depth > MAX_AST_DEPTH {
        return true;
    }
    stmts.iter().any(|s| match &s.kind {
        AstStmtKind::Goto(_) => true,
        AstStmtKind::If {
            then_body,
            else_body,
            ..
        } => {
            stmts_have_any_goto(then_body, depth + 1)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| stmts_have_any_goto(eb, depth + 1))
        }
        AstStmtKind::While { body, .. }
        | AstStmtKind::DoWhile { body, .. }
        | AstStmtKind::For { body, .. }
        | AstStmtKind::Block(body) => stmts_have_any_goto(body, depth + 1),
        AstStmtKind::Switch { arms, default, .. } => {
            arms.iter().any(|a| stmts_have_any_goto(&a.body, depth + 1))
                || default
                    .as_deref()
                    .is_some_and(|d| stmts_have_any_goto(d, depth + 1))
        }
        _ => false,
    })
}

fn merge_nested_if_same_else(stmts: Vec<AstStmt>, depth: usize) -> Vec<AstStmt> {
    if depth > MAX_AST_DEPTH {
        return stmts;
    }
    let len = stmts.len();
    let mut out = Vec::with_capacity(len);
    for (idx, s) in stmts.iter().enumerate() {
        let addr = s.origin_addr;
        let tail_slice = &stmts[idx + 1..];
        let mapped = match s.kind.clone() {
            AstStmtKind::If {
                cond,
                then_body,
                else_body: Some(eb),
            } => {
                let tb = merge_nested_if_same_else(then_body, depth + 1);
                let eb = merge_nested_if_same_else(eb, depth + 1);
                let can_inline_assign = depth == 0
                    && tail_slice
                        .iter()
                        .all(|t| matches!(t.kind, AstStmtKind::Return(_)));
                if let Some((merged_c, inner_keep)) =
                    try_fold_same_else(&cond, &tb, &eb, tail_slice, can_inline_assign, addr)
                {
                    AstStmt::new(
                        AstStmtKind::If {
                            cond: merged_c,
                            then_body: inner_keep,
                            else_body: Some(eb),
                        },
                        addr,
                    )
                } else {
                    AstStmt::new(
                        AstStmtKind::If {
                            cond,
                            then_body: tb,
                            else_body: Some(eb),
                        },
                        addr,
                    )
                }
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body: None,
            } => AstStmt::new(
                AstStmtKind::If {
                    cond,
                    then_body: merge_nested_if_same_else(then_body, depth + 1),
                    else_body: None,
                },
                addr,
            ),
            AstStmtKind::While { cond, body } => AstStmt::new(
                AstStmtKind::While {
                    cond,
                    body: merge_nested_if_same_else(body, depth + 1),
                },
                addr,
            ),
            AstStmtKind::DoWhile { body, cond } => AstStmt::new(
                AstStmtKind::DoWhile {
                    body: merge_nested_if_same_else(body, depth + 1),
                    cond,
                },
                addr,
            ),
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => AstStmt::new(
                AstStmtKind::For {
                    init,
                    cond,
                    step,
                    body: merge_nested_if_same_else(body, depth + 1),
                },
                addr,
            ),
            AstStmtKind::Switch {
                selector,
                mut arms,
                default,
            } => {
                for a in &mut arms {
                    let ab = core::mem::take(&mut a.body);
                    a.body = merge_nested_if_same_else(ab, depth + 1);
                }
                AstStmt::new(
                    AstStmtKind::Switch {
                        selector,
                        arms,
                        default: default.map(|d| merge_nested_if_same_else(d, depth + 1)),
                    },
                    addr,
                )
            }
            AstStmtKind::Block(b) => AstStmt::new(
                AstStmtKind::Block(merge_nested_if_same_else(b, depth + 1)),
                addr,
            ),
            other => AstStmt::new(other, addr),
        };
        out.push(mapped);
    }
    out
}

fn try_fold_same_else(
    outer_cond: &AstExpr,
    tb: &[AstStmt],
    eb: &[AstStmt],
    tail_slice: &[AstStmt],
    allow_assign: bool,
    addr: Option<gndli_core::Address>,
) -> Option<(AstExpr, Vec<AstStmt>)> {
    if eb.is_empty() || tb.len() > 2 || tb.is_empty() {
        return None;
    }
    let (inlined_var, inner_if) = if tb.len() == 1 {
        (None, &tb[0])
    } else if let AstStmtKind::VarDecl {
        var,
        init: Some(init),
    } = &tb[0].kind
        && truthiness_preserved(&var.ty, &init.ty)
    {
        (Some((var.name.as_str(), init, false)), &tb[1])
    } else if allow_assign
        && let AstStmtKind::Assign {
            lhs:
                AstExpr {
                    kind: AstExprKind::Var(vn),
                    ty: lty,
                    ..
                },
            rhs,
        } = &tb[0].kind
        && truthiness_preserved(lty, &rhs.ty)
    {
        (Some((vn.as_str(), rhs, true)), &tb[1])
    } else {
        return None;
    };
    let AstStmtKind::If {
        cond: ic,
        then_body: itb,
        else_body: Some(ieb),
    } = &inner_if.kind
    else {
        return None;
    };
    if let Some((vn, _, is_assign)) = inlined_var {
        let mut used_in_branches = BTreeSet::new();
        collect_used_vars_stmts(itb, &mut used_in_branches, 0);
        collect_used_vars_stmts(ieb, &mut used_in_branches, 0);
        if is_assign {
            if stmts_have_any_goto(itb, 0) || stmts_have_any_goto(ieb, 0) {
                return None;
            }
            collect_used_vars_stmts(tail_slice, &mut used_in_branches, 0);
        }
        if used_in_branches.contains(vn) {
            return None;
        }
        let mut used_in_cond = BTreeSet::new();
        crate::ast_cleanup::collect_used_vars_expr(ic, &mut used_in_cond);
        if !used_in_cond.contains(vn) || !matches!(&ic.kind, AstExprKind::Var(n) if n == vn) {
            return None;
        }
    }
    let eff_ic = match inlined_var {
        Some((_, init, _)) => init.clone(),
        None => ic.clone(),
    };
    let (branch_cond, keep) = if stmts_struct_eq(itb, eb, 0) {
        (negate_ast_expr(eff_ic), ieb.clone())
    } else if stmts_struct_eq(ieb, eb, 0) {
        (eff_ic, itb.clone())
    } else {
        return None;
    };
    let merged = AstExpr::new(
        AstExprKind::Binary {
            op: crate::ast::AstBinaryOp::LogAnd,
            lhs: Box::new(outer_cond.clone()),
            rhs: Box::new(branch_cond),
        },
        crate::ast::AstType::Bool,
        addr,
    );
    Some((merged, keep))
}

fn collect_decl_names(stmts: &[AstStmt], out: &mut FastSet<String>, depth: usize) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::VarDecl { var, .. } => {
                out.insert(var.name.clone());
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                collect_decl_names(then_body, out, depth + 1);
                if let Some(eb) = else_body {
                    collect_decl_names(eb, out, depth + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => collect_decl_names(body, out, depth + 1),
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    collect_decl_names(&a.body, out, depth + 1);
                }
                if let Some(d) = default {
                    collect_decl_names(d, out, depth + 1);
                }
            }
            _ => {}
        }
    }
}

/// Flatten `while (true) { while (true) { prefix; if (c) { break; } tail; } rest; }` into
/// `while (true) { prefix; if (!c) { tail; continue; } rest; }` when `prefix` and `tail` contain
/// no labels or unscoped `break` and `prefix` declares no variables colliding with `rest`.
/// Unscoped `continue` inside `prefix`/`tail` stays equivalent because both loops share the exact
/// same header entry point.
fn flatten_leading_inf_loops(stmts: Vec<AstStmt>, depth: usize) -> Vec<AstStmt> {
    if depth > MAX_AST_DEPTH {
        return stmts;
    }
    stmts
        .into_iter()
        .map(|s| {
            let addr = s.origin_addr;
            let kind = match s.kind {
                AstStmtKind::While { cond, body }
                    if matches!(cond.kind, AstExprKind::BoolLit(true)) =>
                {
                    let mut cur = flatten_leading_inf_loops(body, depth + 1);
                    for _ in 0..16 {
                        let can = matches!(
                            cur.first().map(|x| &x.kind),
                            Some(AstStmtKind::While { cond: ic, body: ib })
                                if matches!(ic.kind, AstExprKind::BoolLit(true))
                                    && ib.len() >= 2
                        );
                        if !can {
                            break;
                        }
                        let Some(AstStmtKind::While { body: ib, .. }) =
                            cur.first().map(|x| &x.kind)
                        else {
                            break;
                        };
                        let rest = &cur[1..];
                        // Locate the unique `if (c) { break; }` in `ib` with no labels or other
                        // unscoped `break` anywhere in `ib`.
                        let mut break_idx = None;
                        let mut ok = true;
                        for (i, st) in ib.iter().enumerate() {
                            if break_idx.is_none()
                                && let AstStmtKind::If {
                                    then_body,
                                    else_body: None,
                                    ..
                                } = &st.kind
                                && then_body.len() == 1
                                && matches!(then_body[0].kind, AstStmtKind::Break)
                            {
                                break_idx = Some(i);
                                continue;
                            }
                            if has_any_label(st, 0) || stmt_has_unscoped_break(st, 0) {
                                ok = false;
                                break;
                            }
                        }
                        let Some(bi) = break_idx.filter(|_| ok) else {
                            break;
                        };
                        let mut pref_decls = new_fast_set();
                        for st in &ib[..bi] {
                            if let AstStmtKind::VarDecl { var, .. } = &st.kind {
                                pref_decls.insert(var.name.clone());
                            }
                        }
                        let mut rest_decls = new_fast_set();
                        collect_decl_names(rest, &mut rest_decls, 0);
                        let mut rest_used = BTreeSet::new();
                        collect_used_vars_stmts(rest, &mut rest_used, 0);
                        let collides = pref_decls
                            .iter()
                            .any(|d| rest_decls.contains(d) || rest_used.contains(d));
                        if collides || ib[bi + 1..].is_empty() {
                            // If tail is empty, keep `do { ... } while (!c);` style via single
                            // `while` unless non-empty tail can become `if (!c) { tail; continue; }`.
                            break;
                        }
                        let rest_vec = cur.split_off(1);
                        let Some(AstStmt {
                            kind:
                                AstStmtKind::While {
                                    body: mut ib_own, ..
                                },
                            ..
                        }) = cur.pop()
                        else {
                            break;
                        };
                        let mut tail_vec = ib_own.split_off(bi + 1);
                        let Some(AstStmt {
                            kind: AstStmtKind::If { cond: gc, .. },
                            origin_addr: gaddr,
                        }) = ib_own.pop()
                        else {
                            break;
                        };
                        tail_vec.push(AstStmt::new(AstStmtKind::Continue, gaddr));
                        ib_own.push(AstStmt::new(
                            AstStmtKind::If {
                                cond: negate_ast_expr(gc),
                                then_body: tail_vec,
                                else_body: None,
                            },
                            gaddr,
                        ));
                        ib_own.extend(rest_vec);
                        cur = ib_own;
                    }
                    AstStmtKind::While { cond, body: cur }
                }
                AstStmtKind::While { cond, body } => AstStmtKind::While {
                    cond,
                    body: flatten_leading_inf_loops(body, depth + 1),
                },
                AstStmtKind::DoWhile { body, cond } => AstStmtKind::DoWhile {
                    body: flatten_leading_inf_loops(body, depth + 1),
                    cond,
                },
                AstStmtKind::If {
                    cond,
                    then_body,
                    else_body,
                } => AstStmtKind::If {
                    cond,
                    then_body: flatten_leading_inf_loops(then_body, depth + 1),
                    else_body: else_body.map(|eb| flatten_leading_inf_loops(eb, depth + 1)),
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
                    body: flatten_leading_inf_loops(body, depth + 1),
                },
                AstStmtKind::Switch {
                    selector,
                    mut arms,
                    default,
                } => {
                    for a in &mut arms {
                        let ab = core::mem::take(&mut a.body);
                        a.body = flatten_leading_inf_loops(ab, depth + 1);
                    }
                    AstStmtKind::Switch {
                        selector,
                        arms,
                        default: default.map(|d| flatten_leading_inf_loops(d, depth + 1)),
                    }
                }
                AstStmtKind::Block(b) => {
                    AstStmtKind::Block(flatten_leading_inf_loops(b, depth + 1))
                }
                other => other,
            };
            AstStmt::new(kind, addr)
        })
        .collect()
}

/// Extract a leading `do { <prefix>; } while (c);` loop out of
/// `while (true) { <prefix>; if (c) { <step>; continue; } <rest>; }` when `<prefix>` is non-empty,
/// `<rest>` is non-empty, and `<prefix>` contains no labels, declarations referenced in `<rest>`,
/// or unscoped `break`/`continue`.
fn split_leading_do_while(stmts: Vec<AstStmt>, depth: usize) -> Vec<AstStmt> {
    if depth > MAX_AST_DEPTH {
        return stmts;
    }
    stmts
        .into_iter()
        .map(|s| {
            let addr = s.origin_addr;
            match s.kind {
                AstStmtKind::While { cond, body }
                    if matches!(cond.kind, AstExprKind::BoolLit(true)) =>
                {
                    let mut rec = split_leading_do_while(body, depth + 1);
                    if let Some(pos) = find_leading_continue_split(&rec) {
                        let tail = rec.split_off(pos + 1);
                        let guard = rec.pop();
                        if let Some(AstStmt {
                            kind:
                                AstStmtKind::If {
                                    cond: gc,
                                    mut then_body,
                                    else_body: None,
                                },
                            origin_addr: gaddr,
                        }) = guard
                        {
                            // Pop trailing `continue;`.
                            let _ = then_body.pop(); // HYGIENE: verified trailing `Continue`
                            let mut gc_vars = BTreeSet::new();
                            crate::ast_cleanup::collect_used_vars_expr(&gc, &mut gc_vars);
                            let cond_uses_prefix_decl = rec.iter().any(|st| {
                                matches!(&st.kind, AstStmtKind::VarDecl { var, .. } if gc_vars.contains(&var.name))
                            });
                            if !then_body.is_empty() || cond_uses_prefix_decl {
                                // Keep flat `if (gc) { step; continue; }` inside the outer loop
                                // instead of peeling out deeply nested `while (true)` wrappers.
                                rec.push(AstStmt::new(
                                    AstStmtKind::If {
                                        cond: gc,
                                        then_body: {
                                            then_body.push(AstStmt::new(AstStmtKind::Continue, gaddr));
                                            then_body
                                        },
                                        else_body: None,
                                    },
                                    gaddr,
                                ));
                                rec.extend(tail);
                                return AstStmt::new(AstStmtKind::While { cond, body: rec }, addr);
                            }
                            let inner_loop = AstStmt::new(
                                AstStmtKind::DoWhile {
                                    body: rec,
                                    cond: gc,
                                },
                                gaddr,
                            );
                            let mut new_body = Vec::with_capacity(1 + tail.len());
                            new_body.push(inner_loop);
                            new_body.extend(tail);
                            return AstStmt::new(
                                AstStmtKind::While {
                                    cond,
                                    body: new_body,
                                },
                                addr,
                            );
                        }
                    }
                    AstStmt::new(AstStmtKind::While { cond, body: rec }, addr)
                }
                AstStmtKind::While { cond, body } => AstStmt::new(
                    AstStmtKind::While {
                        cond,
                        body: split_leading_do_while(body, depth + 1),
                    },
                    addr,
                ),
                AstStmtKind::DoWhile { body, cond } => AstStmt::new(
                    AstStmtKind::DoWhile {
                        body: split_leading_do_while(body, depth + 1),
                        cond,
                    },
                    addr,
                ),
                AstStmtKind::If {
                    cond,
                    then_body,
                    else_body,
                } => AstStmt::new(
                    AstStmtKind::If {
                        cond,
                        then_body: split_leading_do_while(then_body, depth + 1),
                        else_body: else_body.map(|eb| split_leading_do_while(eb, depth + 1)),
                    },
                    addr,
                ),
                AstStmtKind::For {
                    init,
                    cond,
                    step,
                    body,
                } => AstStmt::new(
                    AstStmtKind::For {
                        init,
                        cond,
                        step,
                        body: split_leading_do_while(body, depth + 1),
                    },
                    addr,
                ),
                AstStmtKind::Switch {
                    selector,
                    mut arms,
                    default,
                } => {
                    for a in &mut arms {
                        let ab = core::mem::take(&mut a.body);
                        a.body = split_leading_do_while(ab, depth + 1);
                    }
                    AstStmt::new(
                        AstStmtKind::Switch {
                            selector,
                            arms,
                            default: default.map(|d| split_leading_do_while(d, depth + 1)),
                        },
                        addr,
                    )
                }
                AstStmtKind::Block(b) => AstStmt::new(
                    AstStmtKind::Block(split_leading_do_while(b, depth + 1)),
                    addr,
                ),
                other => AstStmt::new(other, addr),
            }
        })
        .collect()
}

fn find_leading_continue_split(body: &[AstStmt]) -> Option<usize> {
    if body.len() < 3 {
        return None;
    }
    let mut prefix_decls: FastSet<String> = new_fast_set();
    for (i, s) in body.iter().enumerate() {
        if i > 0
            && i + 1 < body.len()
            && let AstStmtKind::If {
                then_body,
                else_body: None,
                ..
            } = &s.kind
            && !then_body.is_empty()
            && then_body.len() <= 4
            && matches!(
                then_body.last().map(|x| &x.kind),
                Some(AstStmtKind::Continue)
            )
            && then_body[..then_body.len() - 1]
                .iter()
                .all(|x| matches!(x.kind, AstStmtKind::Assign { .. }))
        {
            let rest = &body[i + 1..];
            let mut rest_used = BTreeSet::new();
            collect_used_vars_stmts(rest, &mut rest_used, 0);
            if prefix_decls.iter().all(|d| !rest_used.contains(d)) {
                return Some(i);
            }
            return None;
        }
        if has_label_or_unscoped_bc(s, 0) {
            return None;
        }
        if let AstStmtKind::VarDecl { var, .. } = &s.kind {
            prefix_decls.insert(var.name.clone());
        }
    }
    None
}

fn has_label_or_unscoped_bc(s: &AstStmt, depth: usize) -> bool {
    if depth > MAX_AST_DEPTH {
        return true;
    }
    match &s.kind {
        AstStmtKind::Label(_) | AstStmtKind::Break | AstStmtKind::Continue => true,
        AstStmtKind::If {
            then_body,
            else_body,
            ..
        } => {
            then_body
                .iter()
                .any(|x| has_label_or_unscoped_bc(x, depth + 1))
                || else_body
                    .as_deref()
                    .is_some_and(|eb| eb.iter().any(|x| has_label_or_unscoped_bc(x, depth + 1)))
        }
        AstStmtKind::Block(b) => b.iter().any(|x| has_label_or_unscoped_bc(x, depth + 1)),
        AstStmtKind::While { .. } | AstStmtKind::DoWhile { .. } | AstStmtKind::For { .. } => {
            has_any_label(s, depth + 1)
        }
        AstStmtKind::Switch { arms, default, .. } => {
            has_any_label(s, depth + 1)
                || arms
                    .iter()
                    .any(|a| crate::ast_cleanup::contains_unscoped_continue(&a.body))
                || default
                    .as_deref()
                    .is_some_and(crate::ast_cleanup::contains_unscoped_continue)
        }
        _ => false,
    }
}

fn has_any_label(s: &AstStmt, depth: usize) -> bool {
    if depth > MAX_AST_DEPTH {
        return true;
    }
    match &s.kind {
        AstStmtKind::Label(_) => true,
        AstStmtKind::If {
            then_body,
            else_body,
            ..
        } => {
            then_body.iter().any(|x| has_any_label(x, depth + 1))
                || else_body
                    .as_deref()
                    .is_some_and(|eb| eb.iter().any(|x| has_any_label(x, depth + 1)))
        }
        AstStmtKind::While { body, .. }
        | AstStmtKind::DoWhile { body, .. }
        | AstStmtKind::For { body, .. }
        | AstStmtKind::Block(body) => body.iter().any(|x| has_any_label(x, depth + 1)),
        AstStmtKind::Switch { arms, default, .. } => {
            arms.iter()
                .any(|a| a.body.iter().any(|x| has_any_label(x, depth + 1)))
                || default
                    .as_deref()
                    .is_some_and(|d| d.iter().any(|x| has_any_label(x, depth + 1)))
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{AstType, AstVar};

    #[test]
    fn prune_after_infinite_loop_preserves_vardecl_before_label() {
        let loop_s = AstStmt::new(
            AstStmtKind::While {
                cond: AstExpr::bool_lit(true, None),
                body: vec![AstStmt::new(AstStmtKind::Goto("lbl_out".to_string()), None)],
            },
            None,
        );
        let dead_decl = AstStmt::new(
            AstStmtKind::VarDecl {
                var: AstVar {
                    name: "x".to_string(),
                    ty: AstType::sint(32),
                    type_id: None,
                    stack_offset: None,
                },
                init: Some(AstExpr::int_lit(123, 32, true, None)),
            },
            None,
        );
        let lbl = AstStmt::new(AstStmtKind::Label("lbl_out".to_string()), None);
        let ret = AstStmt::new(
            AstStmtKind::Return(Some(AstExpr::var("x".to_string(), AstType::sint(32), None))),
            None,
        );
        let pruned =
            prune_after_infinite_loop(vec![loop_s.clone(), dead_decl.clone(), lbl, ret], 0);
        assert_eq!(pruned.len(), 4);
        match &pruned[1].kind {
            AstStmtKind::VarDecl { var, init } => {
                assert_eq!(var.name, "x");
                assert!(init.is_none(), "dead initializer must be stripped");
            }
            other => panic!("expected VarDecl before label, got {other:?}"),
        }
        let pruned_no_lbl = prune_after_infinite_loop(vec![loop_s, dead_decl], 0);
        assert_eq!(pruned_no_lbl.len(), 1);
    }
}
