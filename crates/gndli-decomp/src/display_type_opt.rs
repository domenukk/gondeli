// SPDX-License-Identifier: MIT OR Apache-2.0
//! Display-only type refinement passes invoked by [`crate::display_refine`]:
//! - Promoting `uint8_t` locals whose values are strictly boolean (`bool`, comparisons, `0`/`1`)
//!   and whose reads all occur in boolean context to `bool` (eliminating `as u8` and `!= 0` in
//!   readable Rust and `(uint8_t)` casts in C11).
//! - Narrowing `uint64_t` locals to `uint32_t` when every assignment produces a zero-extended
//!   32-bit value and every read observes only the low 32 bits (including 32-bit `printf`
//!   format specifiers like `%u`/`%x`/`%X`/`%d`).

use gndli_core::{FastMap, FastSet, ProgramView, new_fast_map, new_fast_set};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp,
    MAX_AST_DEPTH,
};
use crate::display_ptr_opt::{ast_within_depth, peel_non_narrow_casts, retype_vars_lossless};
use crate::display_refine::{
    for_each_child_expr, for_each_child_expr_mut, peel_casts, walk_stmt_exprs_mut, walk_stmts,
};

/// Run all display-only type refinements on `func` (fail-closed on deep ASTs).
pub(crate) fn refine_display_types(func: &mut AstFunc) {
    if !ast_within_depth(&func.body) {
        return;
    }
    promote_bool_u8_locals(func);
    narrow_u64_to_u32_with_printf(func);
    strip_redundant_narrow_mask_in_bool(func);
}

/// Collect all variables (params, hoisted locals, and inline `VarDecl`s) whose declared type is
/// consistent across every declaration in `func`, omitting any shadowed name whose declarations
/// disagree. Fails closed (returns an empty map) when `func.body` exceeds `ast_within_depth`.
pub(crate) fn collect_consistent_env(func: &AstFunc) -> FastMap<String, AstType> {
    if !ast_within_depth(&func.body) {
        return new_fast_map();
    }
    let mut seen: FastMap<String, AstType> = new_fast_map();
    let mut conflict: FastSet<String> = new_fast_set();
    let mut record = |name: &str, ty: &AstType| {
        if conflict.contains(name) {
            return;
        }
        if let Some(prev) = seen.get(name) {
            if prev != ty {
                conflict.insert(name.to_string());
                seen.remove(name);
            }
        } else {
            seen.insert(name.to_string(), ty.clone());
        }
    };
    for p in &func.params {
        record(&p.name, &p.ty);
    }
    for l in &func.locals {
        record(&l.name, &l.ty);
    }
    walk_stmts(&func.body, 0, &mut |s| {
        if let AstStmtKind::VarDecl { var, .. } = &s.kind {
            record(&var.name, &var.ty);
        }
    });
    seen
}

/// Retype pointer-width unsigned integer locals (`uint32_t` on 32-bit, `uint64_t` on 64-bit)
/// whose every definition is a consistent pointer (or `0`/string/`malloc`) and whose every use
/// is a pointer cast, dereference, null/pointer comparison, or truthiness test.
pub(crate) fn retype_ptr_only_int_locals(func: &mut AstFunc, view: &ProgramView) {
    if !ast_within_depth(&func.body) {
        return;
    }
    let ptr_bits = view
        .default_space()
        .map_or(64u16, |s| u16::from(s.addr_bytes.max(1)) * 8);
    if ptr_bits != 32 && ptr_bits != 64 {
        return;
    }
    let ptr_int = AstType::uint(ptr_bits);
    let consistent = collect_consistent_locals(func, |ty| *ty == ptr_int);
    if consistent.is_empty() {
        return;
    }
    let cenv = collect_consistent_env(func);
    let mut cands: FastMap<String, Option<AstType>> =
        consistent.into_iter().map(|n| (n, None)).collect();
    let mut bad = new_fast_set();
    fn check(
        e: &AstExpr,
        cands: &FastMap<String, Option<AstType>>,
        bad: &mut FastSet<String>,
        ok: bool,
        ptr_bits: u16,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            bad.extend(cands.keys().cloned());
            return;
        }
        match &e.kind {
            AstExprKind::Var(n) if cands.contains_key(n) && !ok => {
                bad.insert(n.clone());
            }
            AstExprKind::Cast { target, expr: inn } => {
                let is_ok = target.is_ptr()
                    || (ok && target.is_int_or_bool() && target.bit_width() >= ptr_bits);
                check(inn, cands, bad, is_ok, ptr_bits, d + 1);
            }
            AstExprKind::Unary {
                op: AstUnaryOp::LogNot | AstUnaryOp::Deref,
                arg,
            } => check(arg, cands, bad, true, ptr_bits, d + 1),
            AstExprKind::Member { base, .. } => check(base, cands, bad, true, ptr_bits, d + 1),
            AstExprKind::Binary {
                op:
                    op @ (AstBinaryOp::Eq
                    | AstBinaryOp::Ne
                    | AstBinaryOp::Lt
                    | AstBinaryOp::Le
                    | AstBinaryOp::Gt
                    | AstBinaryOp::Ge),
                lhs,
                rhs,
            } => {
                let is_eq = matches!(op, AstBinaryOp::Eq | AstBinaryOp::Ne);
                let is_ptr_peer = |x: &AstExpr| {
                    let px = peel_non_narrow_casts(x, ptr_bits, ptr_bits);
                    px.ty.is_ptr()
                        || matches!(px.ty, AstType::Array { .. })
                        || (is_eq && matches!(px.kind, AstExprKind::IntLit(0)))
                };
                check(lhs, cands, bad, is_ptr_peer(rhs), ptr_bits, d + 1);
                check(rhs, cands, bad, is_ptr_peer(lhs), ptr_bits, d + 1);
            }
            _ => for_each_child_expr(e, &mut |c| check(c, cands, bad, false, ptr_bits, d + 1)),
        }
    }
    fn record_def(
        n: &str,
        rhs: &AstExpr,
        cenv: &FastMap<String, AstType>,
        cands: &mut FastMap<String, Option<AstType>>,
        bad: &mut FastSet<String>,
        ptr_bits: u16,
    ) {
        let p = peel_non_narrow_casts(rhs, ptr_bits, ptr_bits);
        let eff_var_ty = |e: &AstExpr| -> Option<AstType> {
            match &e.kind {
                AstExprKind::Var(vn) => cenv.get(vn).filter(|t| *t == &e.ty).cloned(),
                _ => Some(e.ty.clone()),
            }
        };
        fn is_const_lvalue(arg: &AstExpr, cenv: &FastMap<String, AstType>, depth: usize) -> bool {
            const MAX_CONST_LV_DEPTH: usize = 16;
            if depth > MAX_CONST_LV_DEPTH {
                return true;
            }
            fn base_ty<'a>(
                e: &'a AstExpr,
                cenv: &'a FastMap<String, AstType>,
            ) -> Option<&'a AstType> {
                match &e.kind {
                    AstExprKind::Var(vn) => cenv.get(vn).filter(|t| *t == &e.ty),
                    _ => Some(&e.ty),
                }
            }
            let is_const_ptr_ty = |t: &AstType| {
                matches!(t, AstType::Ptr { is_const: true, .. }) || *t == AstType::c_str()
            };
            match &arg.kind {
                AstExprKind::Member {
                    base,
                    is_arrow: true,
                    ..
                }
                | AstExprKind::Unary {
                    op: AstUnaryOp::Deref,
                    arg: base,
                } => base_ty(base, cenv).is_none_or(is_const_ptr_ty),
                AstExprKind::Member {
                    base,
                    is_arrow: false,
                    ..
                } => is_const_lvalue(base, cenv, depth + 1),
                AstExprKind::Index { base, .. } => match base_ty(base, cenv) {
                    None => true,
                    Some(t) if is_const_ptr_ty(t) => true,
                    Some(AstType::Array { .. }) => is_const_lvalue(base, cenv, depth + 1),
                    Some(_) => false,
                },
                _ => false,
            }
        }
        let ty_opt = if matches!(p.kind, AstExprKind::IntLit(0)) {
            Some(None)
        } else if matches!(p.kind, AstExprKind::StrLit(_)) {
            Some(Some(AstType::c_str()))
        } else if let AstExprKind::Call { callee, .. } = &p.kind
            && matches!(&callee.kind, AstExprKind::Global { name, .. } if matches!(name.as_str(), "malloc" | "calloc" | "realloc"))
        {
            Some(Some(AstType::ptr(AstType::Void)))
        } else if let AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            arg,
        } = &p.kind
            && !matches!(arg.ty, AstType::Array { .. })
        {
            let aty = eff_var_ty(arg);
            aty.map(|t| {
                Some(if is_const_lvalue(arg, cenv, 0) {
                    AstType::const_ptr(t.clone())
                } else {
                    AstType::ptr(t.clone())
                })
            })
        } else if let Some(AstType::Array { elem, .. }) = eff_var_ty(p) {
            Some(Some(AstType::ptr(*elem)))
        } else if let Some(pt) = eff_var_ty(p)
            && pt.is_ptr()
        {
            Some(Some(pt.clone()))
        } else {
            None
        };
        if let Some(slot) = cands.get_mut(n) {
            match ty_opt {
                Some(Some(t)) if slot.as_ref().is_none_or(|prev| prev == &t) => *slot = Some(t),
                Some(None) => {}
                _ => {
                    bad.insert(n.to_string());
                }
            }
        }
    }
    walk_stmts(&func.body, 0, &mut |s| match &s.kind {
        AstStmtKind::VarDecl { var, init: Some(e) } => {
            check(e, &cands, &mut bad, false, ptr_bits, 0);
            record_def(&var.name, e, &cenv, &mut cands, &mut bad, ptr_bits);
        }
        AstStmtKind::Assign { lhs, rhs } => {
            check(rhs, &cands, &mut bad, false, ptr_bits, 0);
            if let AstExprKind::Var(n) = &lhs.kind {
                record_def(n, rhs, &cenv, &mut cands, &mut bad, ptr_bits);
            } else {
                check(lhs, &cands, &mut bad, false, ptr_bits, 0);
            }
        }
        AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
            check(e, &cands, &mut bad, false, ptr_bits, 0);
        }
        AstStmtKind::If { cond, .. }
        | AstStmtKind::While { cond, .. }
        | AstStmtKind::DoWhile { cond, .. } => check(cond, &cands, &mut bad, true, ptr_bits, 0),
        AstStmtKind::For { cond: Some(c), .. } => check(c, &cands, &mut bad, true, ptr_bits, 0),
        AstStmtKind::Switch { selector, .. } => {
            check(selector, &cands, &mut bad, false, ptr_bits, 0);
        }
        _ => {}
    });
    let chosen: FastMap<String, AstType> = cands
        .into_iter()
        .filter_map(|(k, v)| (!bad.contains(&k)).then_some(v?).map(|t| (k, t)))
        .collect();
    if !chosen.is_empty() {
        retype_vars_lossless(func, &chosen, ptr_bits, ptr_bits);
    }
}

/// Strip redundant narrowing casts inside low-bit masks `((uint8_t)x) & m` (`m <= 0xff`) or
/// `((uint16_t)x) & m` (`m <= 0xffff`) when consumed directly by an equality-to-zero comparison
/// or boolean condition (`if ((uint8_t)x & 1)` -> `if (x & 1)`).
fn strip_redundant_narrow_mask_in_bool(func: &mut AstFunc) {
    let env = collect_consistent_env(func);
    fn simplify_mask(e: &mut AstExpr, env: &FastMap<String, AstType>) {
        let AstExprKind::Binary {
            op: AstBinaryOp::BitAnd,
            lhs,
            rhs,
        } = &mut e.kind
        else {
            return;
        };
        let (side, mask) = match (&mut lhs.kind, &mut rhs.kind) {
            (_, AstExprKind::IntLit(m)) => (lhs.as_mut(), *m),
            (AstExprKind::IntLit(m), _) => (rhs.as_mut(), *m),
            _ => return,
        };
        if let AstExprKind::Cast {
            target:
                AstType::Int {
                    bits: tb,
                    signed: false,
                },
            expr: inn,
        } = &side.kind
            && *tb <= 32
            && mask <= gndli_ir::bit_mask(*tb)
            && let AstType::Int {
                bits: ib,
                signed: false,
            } = inn.ty
            && ib > *tb
            && ib <= 64
        {
            let decl_ok = match &inn.kind {
                AstExprKind::Var(n) => matches!(
                    env.get(n),
                    Some(AstType::Int {
                        bits: db,
                        signed: false
                    }) if *db == ib
                ),
                _ => true,
            };
            if !decl_ok {
                return;
            }
            let new_ty = AstType::uint(ib);
            *side = inn.as_ref().clone();
            e.ty = new_ty;
        }
    }
    fn walk_e(e: &mut AstExpr, env: &FastMap<String, AstType>, in_bool: bool, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        if in_bool {
            simplify_mask(e, env);
        }
        match &mut e.kind {
            AstExprKind::Unary {
                op: AstUnaryOp::LogNot,
                arg,
            } => walk_e(arg, env, true, d + 1),
            AstExprKind::Binary {
                op: AstBinaryOp::LogAnd | AstBinaryOp::LogOr,
                lhs,
                rhs,
            } => {
                walk_e(lhs, env, true, d + 1);
                walk_e(rhs, env, true, d + 1);
            }
            AstExprKind::Binary {
                op: AstBinaryOp::Eq | AstBinaryOp::Ne,
                lhs,
                rhs,
            } => {
                let r_zero = matches!(rhs.kind, AstExprKind::IntLit(0));
                let l_zero = matches!(lhs.kind, AstExprKind::IntLit(0));
                walk_e(lhs, env, r_zero, d + 1);
                walk_e(rhs, env, l_zero, d + 1);
            }
            AstExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                walk_e(cond, env, true, d + 1);
                walk_e(then_expr, env, in_bool, d + 1);
                walk_e(else_expr, env, in_bool, d + 1);
            }
            _ => for_each_child_expr_mut(e, &mut |c| walk_e(c, env, false, d + 1)),
        }
    }
    fn walk_s(stmts: &mut [AstStmt], env: &FastMap<String, AstType>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        for s in stmts {
            match &mut s.kind {
                AstStmtKind::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    walk_e(cond, env, true, 0);
                    walk_s(then_body, env, d + 1);
                    if let Some(eb) = else_body {
                        walk_s(eb, env, d + 1);
                    }
                }
                AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                    walk_e(cond, env, true, 0);
                    walk_s(body, env, d + 1);
                }
                AstStmtKind::For { cond, body, .. } => {
                    if let Some(c) = cond {
                        walk_e(c, env, true, 0);
                    }
                    walk_s(body, env, d + 1);
                }
                AstStmtKind::Block(b) => walk_s(b, env, d + 1),
                AstStmtKind::Switch { arms, default, .. } => {
                    for a in arms {
                        walk_s(&mut a.body, env, d + 1);
                    }
                    if let Some(df) = default {
                        walk_s(df, env, d + 1);
                    }
                }
                _ => {}
            }
        }
    }
    walk_s(&mut func.body, &env, 0);
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, _| walk_e(e, &env, false, 0));
}

/// Collect locals having a single consistent declared type matching `pred` (excluding params,
/// address-taken variables, and shadowed names with differing declared types).
fn collect_consistent_locals(func: &AstFunc, pred: impl Fn(&AstType) -> bool) -> FastSet<String> {
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let mut seen: FastMap<String, AstType> = new_fast_map();
    let mut bad: FastSet<String> = new_fast_set();
    for p in &func.params {
        bad.insert(p.name.clone());
    }
    let mut record = |name: &str, ty: &AstType| {
        if addr_taken.contains(name) || !pred(ty) {
            bad.insert(name.to_string());
            return;
        }
        if let Some(prev) = seen.get(name) {
            if prev != ty {
                bad.insert(name.to_string());
            }
        } else {
            seen.insert(name.to_string(), ty.clone());
        }
    };
    for l in &func.locals {
        record(&l.name, &l.ty);
    }
    walk_stmts(&func.body, 0, &mut |s| {
        if let AstStmtKind::VarDecl { var, .. } = &s.kind {
            record(&var.name, &var.ty);
        }
    });
    seen.into_keys().filter(|n| !bad.contains(n)).collect()
}

fn is_bool_rhs(e: &AstExpr, cands: &FastSet<String>, cenv: &FastMap<String, AstType>) -> bool {
    let p = peel_casts(e);
    match &p.kind {
        AstExprKind::BoolLit(_) => true,
        AstExprKind::IntLit(v) => *v == 0 || *v == 1,
        AstExprKind::Var(n) => {
            cands.contains(n) || (p.ty == AstType::Bool && cenv.get(n) == Some(&AstType::Bool))
        }
        AstExprKind::Binary { op, .. } => op.is_boolean(),
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            ..
        } => true,
        _ => p.ty == AstType::Bool,
    }
}

fn promote_bool_u8_locals(func: &mut AstFunc) {
    let cenv = collect_consistent_env(func);
    let mut cands = collect_consistent_locals(func, |ty| {
        matches!(
            ty,
            AstType::Int {
                bits: 8,
                signed: false
            }
        )
    });
    if cands.is_empty() {
        return;
    }
    let mut has_cmp_def = new_fast_set();
    let mut has_read = new_fast_set();
    let mut bad = new_fast_set();

    fn check_expr(
        e: &AstExpr,
        cands: &FastSet<String>,
        bad: &mut FastSet<String>,
        has_read: &mut FastSet<String>,
        in_bool: bool,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            bad.extend(cands.iter().cloned());
            return;
        }
        match &e.kind {
            AstExprKind::Var(n) if cands.contains(n) => {
                if in_bool {
                    has_read.insert(n.clone());
                } else {
                    bad.insert(n.clone());
                }
            }
            AstExprKind::Unary {
                op: AstUnaryOp::LogNot,
                arg,
            } => check_expr(arg, cands, bad, has_read, true, d + 1),
            AstExprKind::Binary {
                op: AstBinaryOp::LogAnd | AstBinaryOp::LogOr,
                lhs,
                rhs,
            } => {
                check_expr(lhs, cands, bad, has_read, true, d + 1);
                check_expr(rhs, cands, bad, has_read, true, d + 1);
            }
            AstExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                check_expr(cond, cands, bad, has_read, true, d + 1);
                check_expr(then_expr, cands, bad, has_read, in_bool, d + 1);
                check_expr(else_expr, cands, bad, has_read, in_bool, d + 1);
            }
            _ => for_each_child_expr(e, &mut |c| {
                check_expr(c, cands, bad, has_read, false, d + 1);
            }),
        }
    }

    // Iterate to drop candidates assigned from a newly rejected candidate (fail-closed if unconverged).
    let mut converged = false;
    for _ in 0..16 {
        bad.clear();
        has_cmp_def.clear();
        has_read.clear();
        walk_stmts(&func.body, 0, &mut |s| match &s.kind {
            AstStmtKind::VarDecl { var, init: Some(e) } => {
                if cands.contains(&var.name) {
                    if !is_bool_rhs(e, &cands, &cenv) {
                        bad.insert(var.name.clone());
                    } else if matches!(
                        peel_casts(e).kind,
                        AstExprKind::BoolLit(_)
                            | AstExprKind::Binary { .. }
                            | AstExprKind::Unary {
                                op: AstUnaryOp::LogNot,
                                ..
                            }
                    ) {
                        has_cmp_def.insert(var.name.clone());
                    }
                    check_expr(e, &cands, &mut bad, &mut has_read, true, 0);
                } else {
                    check_expr(e, &cands, &mut bad, &mut has_read, false, 0);
                }
            }
            AstStmtKind::Assign { lhs, rhs } => {
                if let AstExprKind::Var(n) = &lhs.kind
                    && cands.contains(n)
                {
                    if !is_bool_rhs(rhs, &cands, &cenv) {
                        bad.insert(n.clone());
                    } else if matches!(
                        peel_casts(rhs).kind,
                        AstExprKind::BoolLit(_)
                            | AstExprKind::Binary { .. }
                            | AstExprKind::Unary {
                                op: AstUnaryOp::LogNot,
                                ..
                            }
                    ) {
                        has_cmp_def.insert(n.clone());
                    }
                    check_expr(rhs, &cands, &mut bad, &mut has_read, true, 0);
                } else {
                    check_expr(lhs, &cands, &mut bad, &mut has_read, false, 0);
                    check_expr(rhs, &cands, &mut bad, &mut has_read, false, 0);
                }
            }
            AstStmtKind::If { cond, .. }
            | AstStmtKind::While { cond, .. }
            | AstStmtKind::DoWhile { cond, .. } => {
                check_expr(cond, &cands, &mut bad, &mut has_read, true, 0);
            }
            AstStmtKind::For { cond: Some(c), .. } => {
                check_expr(c, &cands, &mut bad, &mut has_read, true, 0);
            }
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                check_expr(e, &cands, &mut bad, &mut has_read, false, 0);
            }
            AstStmtKind::Switch { selector, .. } => {
                check_expr(selector, &cands, &mut bad, &mut has_read, false, 0);
            }
            _ => {}
        });
        let before = cands.len();
        cands.retain(|n| !bad.contains(n));
        if cands.len() == before {
            converged = true;
            break;
        }
    }
    if !converged {
        return;
    }

    let chosen: FastMap<String, AstType> = cands
        .into_iter()
        .filter(|n| has_cmp_def.contains(n) && has_read.contains(n))
        .map(|n| (n, AstType::Bool))
        .collect();
    if chosen.is_empty() {
        return;
    }
    let mut bool_names = new_fast_set();
    bool_names.extend(chosen.keys().cloned());
    retype_vars_lossless(func, &chosen, 0, 64);
    rewrite_bool_inits(&mut func.body, &bool_names, 0);
}

fn rewrite_bool_inits(stmts: &mut [AstStmt], names: &FastSet<String>, d: usize) {
    if d > MAX_AST_DEPTH {
        return;
    }
    let to_bool_expr = |e: &mut AstExpr| {
        let p = peel_casts(e);
        match p.kind {
            AstExprKind::IntLit(0) => *e = AstExpr::bool_lit(false, e.origin_addr),
            AstExprKind::IntLit(1) => *e = AstExpr::bool_lit(true, e.origin_addr),
            _ if matches!(p.kind, AstExprKind::Cast { .. }) => {}
            _ if !core::ptr::eq(p, e)
                && (p.ty == AstType::Bool
                    || matches!(p.kind, AstExprKind::Binary { op, .. } if op.is_boolean())
                    || matches!(
                        p.kind,
                        AstExprKind::Unary {
                            op: AstUnaryOp::LogNot,
                            ..
                        }
                    )) =>
            {
                *e = p.clone();
            }
            _ => {}
        }
    };
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::VarDecl {
                var,
                init: Some(rhs),
            } if names.contains(&var.name) => to_bool_expr(rhs),
            AstStmtKind::Assign { lhs, rhs } if matches!(&lhs.kind, AstExprKind::Var(n) if names.contains(n)) =>
            {
                to_bool_expr(rhs);
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                rewrite_bool_inits(then_body, names, d + 1);
                if let Some(eb) = else_body {
                    rewrite_bool_inits(eb, names, d + 1);
                }
            }
            AstStmtKind::For {
                init, step, body, ..
            } => {
                if let Some(i) = init {
                    rewrite_bool_inits(core::slice::from_mut(i), names, d + 1);
                }
                if let Some(st) = step {
                    rewrite_bool_inits(core::slice::from_mut(st), names, d + 1);
                }
                rewrite_bool_inits(body, names, d + 1);
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::Block(body) => rewrite_bool_inits(body, names, d + 1),
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    rewrite_bool_inits(&mut a.body, names, d + 1);
                }
                if let Some(df) = default {
                    rewrite_bool_inits(df, names, d + 1);
                }
            }
            _ => {}
        }
    }
}

/// Return a bitmask of format-arg indices (0 = first arg after `fmt`) whose ISO C11 `printf`
/// specifier consumes a 32-bit integer (`%d`, `%i`, `%u`, `%x`, `%X`, `%o`, `%c` with no
/// `l`/`ll`/`j`/`z`/`t`/`L` length modifier). Fails closed (returns `0`) on positional `$`,
/// truncated specifiers, unknown flags/modifiers/conversions, or `arg_idx >= 64`.
pub(crate) fn printf_u32_arg_mask(fmt: &str) -> u64 {
    if fmt.contains('$') {
        return 0;
    }
    let bytes = fmt.as_bytes();
    let mut i = 0usize;
    let mut arg_idx = 0u32;
    let mut mask = 0u64;
    while i < bytes.len() {
        if bytes[i] != b'%' {
            i += 1;
            continue;
        }
        i += 1;
        if i >= bytes.len() {
            return 0;
        }
        if bytes[i] == b'%' {
            i += 1;
            continue;
        }
        while i < bytes.len() && matches!(bytes[i], b'-' | b'+' | b' ' | b'#' | b'0') {
            i += 1;
        }
        if i >= bytes.len() {
            return 0;
        }
        if bytes[i] == b'*' {
            arg_idx = arg_idx.saturating_add(1);
            if arg_idx >= 64 {
                return 0;
            }
            i += 1;
        } else {
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            if i >= bytes.len() {
                return 0;
            }
            if bytes[i] == b'*' {
                arg_idx = arg_idx.saturating_add(1);
                if arg_idx >= 64 {
                    return 0;
                }
                i += 1;
            } else {
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
        }
        if i >= bytes.len() {
            return 0;
        }
        let is_wide = match bytes[i] {
            b'h' => {
                i += 1;
                if i < bytes.len() && bytes[i] == b'h' {
                    i += 1;
                }
                false
            }
            b'l' => {
                i += 1;
                if i < bytes.len() && bytes[i] == b'l' {
                    i += 1;
                }
                true
            }
            b'j' | b'z' | b't' | b'L' => {
                i += 1;
                true
            }
            _ => false,
        };
        if i >= bytes.len() {
            return 0;
        }
        let conv = bytes[i];
        i += 1;
        let known_conv = matches!(
            conv,
            b'd' | b'i'
                | b'u'
                | b'o'
                | b'x'
                | b'X'
                | b'f'
                | b'F'
                | b'e'
                | b'E'
                | b'g'
                | b'G'
                | b'a'
                | b'A'
                | b'c'
                | b's'
                | b'p'
                | b'n'
        );
        if !known_conv {
            return 0;
        }
        if !is_wide
            && matches!(conv, b'd' | b'i' | b'u' | b'x' | b'X' | b'o' | b'c')
            && let Some(bit) = 1u64.checked_shl(arg_idx)
        {
            mask |= bit;
        }
        arg_idx = arg_idx.saturating_add(1);
    }
    mask
}

fn is_nonneg_u32_lit(e: &AstExpr) -> bool {
    let AstExprKind::IntLit(v) = e.kind else {
        return false;
    };
    if e.ty.is_ptr() {
        return false;
    }
    match e.ty {
        AstType::Int {
            bits,
            signed: false,
        }
        | AstType::Unknown { bits }
            if (1..=128).contains(&bits) =>
        {
            (v & gndli_ir::bit_mask(bits)) <= u128::from(u32::MAX)
        }
        AstType::Int { bits, signed: true } if (2..=128).contains(&bits) => {
            let sv = gndli_ir::sext_u128(v & gndli_ir::bit_mask(bits), bits);
            sv >= 0 && (sv as u128) <= u128::from(u32::MAX)
        }
        _ => false,
    }
}

fn is_u32_expr_in_env(e: &AstExpr, cenv: &FastMap<String, AstType>) -> bool {
    match &e.kind {
        AstExprKind::IntLit(_) => is_nonneg_u32_lit(e),
        AstExprKind::BoolLit(_) => true,
        AstExprKind::Var(n) => {
            matches!(cenv.get(n), Some(AstType::Int { signed: false, bits }) if *bits <= 32)
                && matches!(e.ty, AstType::Int { signed: false, bits } if bits <= 32)
        }
        _ => matches!(e.ty, AstType::Int { signed: false, bits } if bits <= 32),
    }
}

fn narrow_u64_to_u32_with_printf(func: &mut AstFunc) {
    let cands = collect_consistent_locals(func, |ty| *ty == AstType::uint(64));
    if cands.is_empty() {
        return;
    }
    let env = collect_consistent_env(func);
    let mut bad = new_fast_set();
    let mut seen_printf = new_fast_set();
    fn check(
        e: &AstExpr,
        cands: &FastSet<String>,
        cenv: &FastMap<String, AstType>,
        bad: &mut FastSet<String>,
        seen_printf: &mut FastSet<String>,
        ok: bool,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            bad.extend(cands.iter().cloned());
            return;
        }
        match &e.kind {
            AstExprKind::Var(n) if cands.contains(n) => {
                if !ok {
                    bad.insert(n.clone());
                }
            }
            AstExprKind::Cast { target, expr: inn } => {
                let narrow = matches!(target, AstType::Int { bits, .. } if *bits <= 32);
                check(inn, cands, cenv, bad, seen_printf, narrow, d + 1);
            }
            AstExprKind::Binary {
                op: AstBinaryOp::BitAnd,
                lhs,
                rhs,
            } => {
                check(lhs, cands, cenv, bad, seen_printf, ok, d + 1);
                check(rhs, cands, cenv, bad, seen_printf, ok, d + 1);
            }
            AstExprKind::Binary {
                op:
                    AstBinaryOp::Eq
                    | AstBinaryOp::Ne
                    | AstBinaryOp::Lt
                    | AstBinaryOp::Le
                    | AstBinaryOp::Gt
                    | AstBinaryOp::Ge,
                lhs,
                rhs,
            } => {
                let l_u32 = is_u32_expr_in_env(lhs, cenv);
                let r_u32 = is_u32_expr_in_env(rhs, cenv);
                check(lhs, cands, cenv, bad, seen_printf, r_u32, d + 1);
                check(rhs, cands, cenv, bad, seen_printf, l_u32, d + 1);
            }
            AstExprKind::Call { callee, args, .. } => {
                check(callee, cands, cenv, bad, seen_printf, false, d + 1);
                let fmt_info = match &callee.kind {
                    AstExprKind::Global { name, .. } => {
                        let base = name.split('@').next().unwrap_or(name);
                        match base {
                            "printf" => Some(0usize),
                            "fprintf" | "sprintf" => Some(1usize),
                            "snprintf" => Some(2usize),
                            _ => None,
                        }
                    }
                    _ => None,
                };
                let u32_mask = fmt_info.and_then(|fi| {
                    if let AstExprKind::StrLit(s) = &args.get(fi)?.kind {
                        Some((fi, printf_u32_arg_mask(s)))
                    } else {
                        None
                    }
                });
                for (i, a) in args.iter().enumerate() {
                    let arg_ok = u32_mask.is_some_and(|(fi, m)| {
                        i > fi && i - fi - 1 < 64 && (m >> (i - fi - 1)) & 1 != 0
                    });
                    if arg_ok
                        && let AstExprKind::Var(n) = &a.kind
                        && cands.contains(n)
                    {
                        seen_printf.insert(n.clone());
                    }
                    check(a, cands, cenv, bad, seen_printf, arg_ok, d + 1);
                }
            }
            _ => for_each_child_expr(e, &mut |c| {
                check(c, cands, cenv, bad, seen_printf, false, d + 1);
            }),
        }
    }
    walk_stmts(&func.body, 0, &mut |s| match &s.kind {
        AstStmtKind::VarDecl { var, init: Some(e) } => {
            check(e, &cands, &env, &mut bad, &mut seen_printf, false, 0);
            if cands.contains(&var.name) && !is_u32_expr_in_env(e, &env) {
                bad.insert(var.name.clone());
            }
        }
        AstStmtKind::Assign { lhs, rhs } => {
            check(rhs, &cands, &env, &mut bad, &mut seen_printf, false, 0);
            if let AstExprKind::Var(n) = &lhs.kind {
                if cands.contains(n) && !is_u32_expr_in_env(rhs, &env) {
                    bad.insert(n.clone());
                }
            } else {
                check(lhs, &cands, &env, &mut bad, &mut seen_printf, false, 0);
            }
        }
        AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
            check(e, &cands, &env, &mut bad, &mut seen_printf, false, 0);
        }
        AstStmtKind::If { cond, .. }
        | AstStmtKind::While { cond, .. }
        | AstStmtKind::DoWhile { cond, .. } => {
            check(cond, &cands, &env, &mut bad, &mut seen_printf, false, 0);
        }
        AstStmtKind::For { cond: Some(c), .. } => {
            check(c, &cands, &env, &mut bad, &mut seen_printf, false, 0);
        }
        AstStmtKind::Switch { selector, .. } => {
            check(selector, &cands, &env, &mut bad, &mut seen_printf, false, 0);
        }
        _ => {}
    });
    let chosen: FastMap<String, AstType> = cands
        .into_iter()
        .filter(|n| !bad.contains(n) && seen_printf.contains(n))
        .map(|n| (n, AstType::uint(32)))
        .collect();
    if !chosen.is_empty() {
        let names: FastSet<String> = chosen.keys().cloned().collect();
        retype_vars_lossless(func, &chosen, 32, 64);
        fn strip_same_u32(e: &mut AstExpr, names: &FastSet<String>, d: usize) {
            if d > MAX_AST_DEPTH {
                return;
            }
            for_each_child_expr_mut(e, &mut |c| strip_same_u32(c, names, d + 1));
            if let AstExprKind::Cast { target, expr: inn } = &e.kind
                && *target == AstType::uint(32)
                && matches!(&inn.kind, AstExprKind::Var(n) if names.contains(n))
            {
                *e = inn.as_ref().clone();
            }
        }
        walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, _| strip_same_u32(e, &names, 0));
    }
}
