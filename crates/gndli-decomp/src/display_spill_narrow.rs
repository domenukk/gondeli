// SPDX-License-Identifier: MIT OR Apache-2.0
//! Greatest-fixpoint `uint64_t -> uint32_t` equality-aware narrowing for display ASTs, invoked
//! by [`crate::display_ptr_opt`].

use gndli_core::{FastMap, FastSet, new_fast_set};

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmtKind, AstType, MAX_AST_DEPTH};
use crate::display_ptr_opt::collect_env;
use crate::display_refine::{
    for_each_child_expr, for_each_child_expr_mut, walk_stmt_exprs_mut, walk_stmts, walk_stmts_mut,
};

fn is_unsigned_le32(e: &AstExpr, env: &FastMap<String, AstType>) -> bool {
    match &e.kind {
        AstExprKind::Var(n) => env
            .get(n)
            .is_some_and(|t| matches!(t, AstType::Int { signed: false, bits } if *bits <= 32)),
        _ => matches!(e.ty, AstType::Int { signed: false, bits } if bits <= 32),
    }
}

/// Greatest-fixpoint narrowing of `uint64_t` locals whose values are strictly `<= u32::MAX`
/// (from `<= 32`-bit unsigned expressions, `IntLit(<= u32::MAX)`, or copies of other narrowed
/// locals) and whose reads are exclusively `<= 32`-bit casts, `==`/`!=` comparisons against
/// `<= u32::MAX` literals or other narrowed locals, or assignments to `<= 32`-bit/narrowed vars.
/// Fails closed (returns without editing) if the fixpoint loop does not converge within 16 steps.
pub(crate) fn narrow_u32_eq_locals(func: &mut AstFunc) {
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let mut set: FastSet<String> = func
        .locals
        .iter()
        .filter(|v| !addr_taken.contains(&v.name) && v.ty == AstType::uint(64))
        .map(|v| v.name.clone())
        .collect();
    walk_stmts(&func.body, 0, &mut |s| {
        if let AstStmtKind::VarDecl { var, .. } = &s.kind
            && !addr_taken.contains(&var.name)
            && var.ty == AstType::uint(64)
        {
            set.insert(var.name.clone());
        }
    });
    if set.is_empty() {
        return;
    }
    let env = collect_env(func);
    let is_u32_rhs = |e: &AstExpr, cur: &FastSet<String>| -> bool {
        match &e.kind {
            AstExprKind::IntLit(v) => *v <= u128::from(u32::MAX),
            AstExprKind::BoolLit(_) => true,
            AstExprKind::Var(n) => cur.contains(n) || is_unsigned_le32(e, &env),
            AstExprKind::Cast {
                target:
                    AstType::Int {
                        bits: 64,
                        signed: false,
                    },
                expr: inn,
            } => is_unsigned_le32(inn, &env),
            _ => is_unsigned_le32(e, &env),
        }
    };
    let mut ordered: Vec<String> = set.iter().cloned().collect();
    ordered.sort();
    let mut converged = false;
    for _ in 0..16 {
        let mut bad = new_fast_set();
        let mut saw_cast = new_fast_set();
        fn check_e(
            e: &AstExpr,
            cur: &FastSet<String>,
            env: &FastMap<String, AstType>,
            bad: &mut FastSet<String>,
            saw_cast: &mut FastSet<String>,
            ok: bool,
            d: usize,
        ) {
            if d > MAX_AST_DEPTH {
                bad.extend(cur.iter().cloned());
                return;
            }
            let is_u32_peer = |x: &AstExpr| {
                matches!(x.kind, AstExprKind::IntLit(v) if v <= u128::from(u32::MAX))
                    || matches!(&x.kind, AstExprKind::Var(n) if cur.contains(n) || is_unsigned_le32(x, env))
            };
            match &e.kind {
                AstExprKind::Var(n) if cur.contains(n) => {
                    if !ok {
                        bad.insert(n.clone());
                    }
                }
                AstExprKind::Cast {
                    target: AstType::Int { bits, .. },
                    expr: inn,
                } if *bits <= 32 => {
                    if let AstExprKind::Var(n) = &inn.kind
                        && cur.contains(n)
                    {
                        saw_cast.insert(n.clone());
                    }
                    check_e(inn, cur, env, bad, saw_cast, true, d + 1);
                }
                AstExprKind::Binary {
                    op: AstBinaryOp::Eq | AstBinaryOp::Ne,
                    lhs,
                    rhs,
                } => {
                    check_e(lhs, cur, env, bad, saw_cast, is_u32_peer(rhs), d + 1);
                    check_e(rhs, cur, env, bad, saw_cast, is_u32_peer(lhs), d + 1);
                }
                _ => for_each_child_expr(e, &mut |c| {
                    check_e(c, cur, env, bad, saw_cast, false, d + 1);
                }),
            }
        }
        walk_stmts(&func.body, 0, &mut |s| match &s.kind {
            AstStmtKind::VarDecl { var, init: Some(e) } => {
                let dst_ok = set.contains(&var.name)
                    || matches!(var.ty, AstType::Int { bits, .. } if bits <= 32);
                if set.contains(&var.name) && !is_u32_rhs(e, &set) {
                    bad.insert(var.name.clone());
                }
                if !dst_ok {
                    check_e(e, &set, &env, &mut bad, &mut saw_cast, false, 0);
                } else {
                    if let AstExprKind::Var(n) = &e.kind
                        && set.contains(n)
                        && matches!(var.ty, AstType::Int { bits, .. } if bits <= 32)
                    {
                        saw_cast.insert(n.clone());
                    }
                    check_e(e, &set, &env, &mut bad, &mut saw_cast, true, 0);
                }
            }
            AstStmtKind::Assign { lhs, rhs } => {
                if let AstExprKind::Var(n) = &lhs.kind {
                    let lty = env.get(n).unwrap_or(&lhs.ty);
                    let dst_u32 = matches!(lty, AstType::Int { bits, .. } if *bits <= 32);
                    let dst_ok = set.contains(n) || dst_u32;
                    if set.contains(n) && !is_u32_rhs(rhs, &set) {
                        bad.insert(n.clone());
                    }
                    if dst_u32
                        && let AstExprKind::Var(rn) = &rhs.kind
                        && set.contains(rn)
                    {
                        saw_cast.insert(rn.clone());
                    }
                    check_e(rhs, &set, &env, &mut bad, &mut saw_cast, dst_ok, 0);
                } else {
                    check_e(lhs, &set, &env, &mut bad, &mut saw_cast, false, 0);
                    check_e(rhs, &set, &env, &mut bad, &mut saw_cast, false, 0);
                }
            }
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                check_e(e, &set, &env, &mut bad, &mut saw_cast, false, 0);
            }
            AstStmtKind::If { cond, .. }
            | AstStmtKind::While { cond, .. }
            | AstStmtKind::DoWhile { cond, .. } => {
                check_e(cond, &set, &env, &mut bad, &mut saw_cast, true, 0);
            }
            AstStmtKind::For { cond: Some(c), .. } => {
                check_e(c, &set, &env, &mut bad, &mut saw_cast, true, 0);
            }
            AstStmtKind::Switch { selector, .. } => {
                check_e(selector, &set, &env, &mut bad, &mut saw_cast, false, 0);
            }
            _ => {}
        });
        let mut changed = false;
        for v in &ordered {
            if set.contains(v) && (bad.contains(v) || !saw_cast.contains(v)) {
                set.remove(v);
                changed = true;
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if !converged || set.is_empty() {
        return;
    }
    for l in &mut func.locals {
        if set.contains(&l.name) {
            l.ty = AstType::uint(32);
        }
    }
    walk_stmts_mut(&mut func.body, 0, &mut |s| match &mut s.kind {
        AstStmtKind::VarDecl { var, init } if set.contains(&var.name) => {
            var.ty = AstType::uint(32);
            if let Some(e) = init
                && let AstExprKind::Cast {
                    target:
                        AstType::Int {
                            bits: 64,
                            signed: false,
                        },
                    expr: inn,
                } = &e.kind
                && is_unsigned_le32(inn, &env)
            {
                *e = (**inn).clone();
            }
        }
        AstStmtKind::Assign { lhs, rhs } if matches!(&lhs.kind, AstExprKind::Var(n) if set.contains(n)) =>
        {
            lhs.ty = AstType::uint(32);
            if let AstExprKind::Cast {
                target:
                    AstType::Int {
                        bits: 64,
                        signed: false,
                    },
                expr: inn,
            } = &rhs.kind
                && is_unsigned_le32(inn, &env)
            {
                *rhs = (**inn).clone();
            }
        }
        _ => {}
    });
    fn rw_e(e: &mut AstExpr, set: &FastSet<String>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        if let AstExprKind::Var(n) = &e.kind
            && set.contains(n)
        {
            e.ty = AstType::uint(32);
            return;
        }
        for_each_child_expr_mut(e, &mut |c| rw_e(c, set, d + 1));
        if let AstExprKind::Cast {
            target:
                AstType::Int {
                    bits: 32,
                    signed: false,
                },
            expr: inn,
        } = &e.kind
            && matches!(&inn.kind, AstExprKind::Var(n) if set.contains(n))
        {
            *e = (**inn).clone();
        }
    }
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, _| rw_e(e, &set, 0));
}
