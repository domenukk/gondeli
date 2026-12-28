// SPDX-License-Identifier: MIT OR Apache-2.0
//! Flow-sensitive constant-branch pruning, backward-`goto` loop splitting, nested-label hoisting,
//! guarded forward-`goto` folding, fused-loop splitting, and `!=`-return-chain inversion.
//!
//! Invoked by [`crate::strip_goto`] and [`crate::display_refine`]; operates strictly on
//! [`AstStmt`] trees with zero text post-processing.

use std::collections::BTreeSet;

use gndli_core::{FastMap, FastSet, new_fast_map, new_fast_set};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp,
    MAX_AST_DEPTH,
};
use crate::ast_cleanup::negate_ast_expr;
use crate::ast_struct_opt::{expr_struct_eq, stmts_struct_eq};
use crate::display_ptr_opt::ast_within_depth;
use crate::display_refine::{for_each_child_expr, walk_stmts};
use crate::display_type_opt::collect_consistent_env;

/// Maximum prefix length when unfusing a leading `if (c) { S; continue; }` inner loop.
const MAX_UNFUSE_PREFIX: usize = 10;

/// Maximum trailing re-init assignments rotated from before/end of a `while (true)` to its top.
const MAX_ROTATE_INITS: usize = 3;

/// Maximum expression evaluation depth for flow-sensitive constant folding.
const MAX_CONST_EVAL_DEPTH: usize = 8;

/// Safe boolean negation that preserves IEEE-754 `NaN` semantics (wraps float comparisons in `!`).
pub(crate) fn safe_negate_cond(cond: AstExpr) -> AstExpr {
    if expr_has_float(&cond, 0) {
        let orig = cond.origin_addr;
        AstExpr::new(
            AstExprKind::Unary {
                op: AstUnaryOp::LogNot,
                arg: Box::new(cond),
            },
            AstType::Bool,
            orig,
        )
    } else {
        negate_ast_expr(cond)
    }
}

pub(crate) fn expr_has_float(e: &AstExpr, d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return true;
    }
    if e.ty.is_float() || matches!(e.kind, AstExprKind::FloatLit { .. }) {
        return true;
    }
    let mut hit = false;
    for_each_child_expr(e, &mut |c| {
        if !hit && expr_has_float(c, d + 1) {
            hit = true;
        }
    });
    hit
}

/// Return `true` if `stmts` contains any `Label`, failing closed (`true`) past `MAX_AST_DEPTH`.
pub(crate) fn has_any_label(stmts: &[AstStmt]) -> bool {
    fn rec(stmts: &[AstStmt], d: usize) -> bool {
        if d > MAX_AST_DEPTH {
            return true;
        }
        for s in stmts {
            let hit = match &s.kind {
                AstStmtKind::Label(_) => true,
                AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => rec(then_body, d + 1) || else_body.as_deref().is_some_and(|eb| rec(eb, d + 1)),
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::Block(body) => rec(body, d + 1),
                AstStmtKind::For {
                    init, step, body, ..
                } => {
                    init.as_deref()
                        .is_some_and(|i| rec(core::slice::from_ref(i), d + 1))
                        || step
                            .as_deref()
                            .is_some_and(|st| rec(core::slice::from_ref(st), d + 1))
                        || rec(body, d + 1)
                }
                AstStmtKind::Switch { arms, default, .. } => {
                    arms.iter().any(|a| rec(&a.body, d + 1))
                        || default.as_deref().is_some_and(|df| rec(df, d + 1))
                }
                _ => false,
            };
            if hit {
                return true;
            }
        }
        false
    }
    rec(stmts, 0)
}

/// Return `true` if `stmts` contains any `Goto`, failing closed (`true`) past `MAX_AST_DEPTH`.
pub(crate) fn has_any_goto(stmts: &[AstStmt]) -> bool {
    fn rec(stmts: &[AstStmt], d: usize) -> bool {
        if d > MAX_AST_DEPTH {
            return true;
        }
        for s in stmts {
            let hit = match &s.kind {
                AstStmtKind::Goto(_) => true,
                AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => rec(then_body, d + 1) || else_body.as_deref().is_some_and(|eb| rec(eb, d + 1)),
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::Block(body) => rec(body, d + 1),
                AstStmtKind::For {
                    init, step, body, ..
                } => {
                    init.as_deref()
                        .is_some_and(|i| rec(core::slice::from_ref(i), d + 1))
                        || step
                            .as_deref()
                            .is_some_and(|st| rec(core::slice::from_ref(st), d + 1))
                        || rec(body, d + 1)
                }
                AstStmtKind::Switch { arms, default, .. } => {
                    arms.iter().any(|a| rec(&a.body, d + 1))
                        || default.as_deref().is_some_and(|df| rec(df, d + 1))
                }
                _ => false,
            };
            if hit {
                return true;
            }
        }
        false
    }
    rec(stmts, 0)
}

/// Count total declarations (params, hoisted locals, and inline `VarDecl`s, including
/// `init: None`) per variable name so passes can reject same-typed shadowing.
pub(crate) fn collect_decl_counts(func: &AstFunc) -> FastMap<String, usize> {
    if !crate::display_ptr_opt::ast_within_depth(&func.body) {
        return new_fast_map();
    }
    let mut counts: FastMap<String, usize> = new_fast_map();
    for v in func.params.iter().chain(func.locals.iter()) {
        *counts.entry(v.name.clone()).or_insert(0) += 1;
    }
    walk_stmts(&func.body, 0, &mut |s| {
        if let AstStmtKind::VarDecl { var, .. } = &s.kind {
            *counts.entry(var.name.clone()).or_insert(0) += 1;
        }
    });
    counts
}

pub(crate) fn has_unscoped_break(stmts: &[AstStmt], d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return true;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Break => return true,
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                if has_unscoped_break(then_body, d + 1)
                    || else_body
                        .as_deref()
                        .is_some_and(|eb| has_unscoped_break(eb, d + 1))
                {
                    return true;
                }
            }
            AstStmtKind::Block(b) if has_unscoped_break(b, d + 1) => return true,
            _ => {}
        }
    }
    false
}

pub(crate) fn has_unscoped_continue(stmts: &[AstStmt], d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return true;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Continue => return true,
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                if has_unscoped_continue(then_body, d + 1)
                    || else_body
                        .as_deref()
                        .is_some_and(|eb| has_unscoped_continue(eb, d + 1))
                {
                    return true;
                }
            }
            AstStmtKind::Block(b) if has_unscoped_continue(b, d + 1) => return true,
            AstStmtKind::Switch { arms, default, .. }
                if arms.iter().any(|a| has_unscoped_continue(&a.body, d + 1))
                    || default
                        .as_deref()
                        .is_some_and(|df| has_unscoped_continue(df, d + 1)) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

pub(crate) fn rewrite_unscoped_continue_to_break(stmts: &mut [AstStmt], d: usize) {
    if d > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::Continue => s.kind = AstStmtKind::Break,
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                rewrite_unscoped_continue_to_break(then_body, d + 1);
                if let Some(eb) = else_body {
                    rewrite_unscoped_continue_to_break(eb, d + 1);
                }
            }
            AstStmtKind::Block(b) => rewrite_unscoped_continue_to_break(b, d + 1),
            // Note: never rewrite inside `Switch`, because `break` would bind to the switch!
            _ => {}
        }
    }
}

pub(crate) fn has_switch_with_unscoped_continue(stmts: &[AstStmt], d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return true;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Switch { arms, default, .. }
                if arms.iter().any(|a| has_unscoped_continue(&a.body, d + 1))
                    || default
                        .as_deref()
                        .is_some_and(|df| has_unscoped_continue(df, d + 1)) =>
            {
                return true;
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                if has_switch_with_unscoped_continue(then_body, d + 1)
                    || else_body
                        .as_deref()
                        .is_some_and(|eb| has_switch_with_unscoped_continue(eb, d + 1))
                {
                    return true;
                }
            }
            AstStmtKind::Block(b) if has_switch_with_unscoped_continue(b, d + 1) => return true,
            _ => {}
        }
    }
    false
}

pub(crate) fn rewrite_unscoped_break_to_return(
    stmts: &mut [AstStmt],
    ret: &Option<AstExpr>,
    d: usize,
) -> bool {
    if d > MAX_AST_DEPTH {
        return false;
    }
    let mut changed = false;
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::Break => {
                s.kind = AstStmtKind::Return(ret.clone());
                changed = true;
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                changed |= rewrite_unscoped_break_to_return(then_body, ret, d + 1);
                if let Some(eb) = else_body {
                    changed |= rewrite_unscoped_break_to_return(eb, ret, d + 1);
                }
            }
            AstStmtKind::Block(b) => {
                changed |= rewrite_unscoped_break_to_return(b, ret, d + 1);
            }
            _ => {}
        }
    }
    changed
}

pub(crate) fn declares_var_used_in(prefix: &[AstStmt], after: &[AstStmt]) -> bool {
    let mut decls = new_fast_set();
    for s in prefix {
        if let AstStmtKind::VarDecl { var, .. } = &s.kind {
            decls.insert(var.name.clone());
        }
    }
    if decls.is_empty() {
        return false;
    }
    if !ast_within_depth(after) {
        return true;
    }
    let mut used = BTreeSet::new();
    crate::ast_cleanup::collect_used_vars_stmts(after, &mut used, 0);
    decls.iter().any(|d| used.contains(d))
}

pub(crate) fn has_top_vardecl(stmts: &[AstStmt]) -> bool {
    stmts
        .iter()
        .any(|s| matches!(s.kind, AstStmtKind::VarDecl { .. }))
}

/// Flow-sensitive constant-branch pruning over non-address-taken, uniquely-declared integer/bool
/// locals. Eliminates dead guards such as `if (v != 1)` inside the `else` of `if (v)` and
/// `v = 0; if (v + 1 == 32)`.
pub(crate) fn prune_flow_const_branches(func: &mut AstFunc) -> bool {
    if !ast_within_depth(&func.body) {
        return false;
    }
    let decl_counts = collect_decl_counts(func);
    let mut cenv = collect_consistent_env(func);
    // Exclude same-typed shadowed names (declared > 1 time across params/locals/VarDecls).
    cenv.retain(|n, _| decl_counts.get(n).copied().unwrap_or(0) == 1);
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let mut known: FastMap<String, u128> = new_fast_map();
    let mut changed = false;
    prune_const_stmts(
        &mut func.body,
        &cenv,
        &addr_taken,
        &mut known,
        &mut changed,
        0,
    );
    changed
}

#[derive(Clone, Copy)]
struct ConstInt {
    val: u128,
    bits: u16,
    signed: bool,
}

fn const_int_shape(ty: &AstType) -> Option<(u16, bool)> {
    match ty {
        AstType::Bool => Some((1, false)),
        AstType::Int {
            bits: b @ (8 | 16 | 32 | 64),
            signed,
        } => Some((*b, *signed)),
        AstType::Unknown {
            bits: b @ (8 | 16 | 32 | 64),
        } => Some((*b, false)),
        _ => None,
    }
}

fn coerce_const_int(ci: ConstInt, dst_ty: &AstType) -> Option<ConstInt> {
    if *dst_ty == AstType::Bool {
        return Some(ConstInt {
            val: u128::from(ci.val != 0),
            bits: 1,
            signed: false,
        });
    }
    let (tb, ts) = const_int_shape(dst_ty)?;
    let out = if tb > ci.bits && ci.signed {
        (gndli_ir::sext_u128(ci.val, ci.bits) as u128) & gndli_ir::bit_mask(tb)
    } else {
        ci.val & gndli_ir::bit_mask(tb)
    };
    Some(ConstInt {
        val: out,
        bits: tb,
        signed: ts,
    })
}

fn promote_c11(ci: ConstInt) -> ConstInt {
    if ci.bits >= 32 {
        return ci;
    }
    let val = if ci.signed {
        (gndli_ir::sext_u128(ci.val, ci.bits) as u128) & gndli_ir::bit_mask(32)
    } else {
        ci.val & gndli_ir::bit_mask(32)
    };
    ConstInt {
        val,
        bits: 32,
        signed: true,
    }
}

fn widen_const_int(ci: ConstInt, bits: u16) -> u128 {
    let m = gndli_ir::bit_mask(bits);
    if bits > ci.bits && ci.signed {
        (gndli_ir::sext_u128(ci.val, ci.bits) as u128) & m
    } else {
        ci.val & m
    }
}

/// Return `true` when `e` is a signed 64-bit `IntLit` whose value fits in `i32::MIN..=i32::MAX`
/// (which `print_c_fmt::format_c_int_ctx` emits without an `LL` suffix).
pub(crate) fn is_i32_fitting_s64_lit(e: &AstExpr) -> bool {
    let AstExprKind::IntLit(v) = e.kind else {
        return false;
    };
    if !matches!(
        e.ty,
        AstType::Int {
            bits: 64,
            signed: true
        }
    ) {
        return false;
    }
    let sv = gndli_ir::sext_u128(v & gndli_ir::bit_mask(64), 64);
    (i128::from(i32::MIN)..=i128::from(i32::MAX)).contains(&sv)
}

/// Return `false` when `e` is an `IntLit` whose emitted C11 literal type in `print_c_fmt` can
/// diverge from `promote_c11(e.ty)` when paired with a peer of promoted width `peer_bits`.
fn binary_lit_matches_c11(e: &AstExpr, peer_bits: u16) -> bool {
    let AstExprKind::IntLit(v) = e.kind else {
        return true;
    };
    if matches!(
        e.ty,
        AstType::Bool
            | AstType::Int {
                bits: 8 | 16,
                signed: false
            }
            | AstType::Unknown { bits: 8 | 16 }
    ) {
        return false;
    }
    if peer_bits < 64 {
        if is_i32_fitting_s64_lit(e) {
            return false;
        }
        if matches!(
            e.ty,
            AstType::Int {
                bits: 64,
                signed: false
            } | AstType::Unknown { bits: 64 }
        ) && (v & gndli_ir::bit_mask(64)) <= i32::MAX as u128
        {
            return false;
        }
    }
    true
}

fn eval_const_int(
    e: &AstExpr,
    known: &FastMap<String, u128>,
    cenv: &FastMap<String, AstType>,
    d: usize,
) -> Option<ConstInt> {
    if d > MAX_CONST_EVAL_DEPTH {
        return None;
    }
    let (eb, es) = const_int_shape(&e.ty)?;
    match &e.kind {
        AstExprKind::IntLit(v) => {
            // `format_c_int_ctx` prints `IntLit` with `AstType::Bool` as a 64-bit `ULL` literal
            // rather than `0`/`1`; require `BoolLit` for boolean constants.
            if e.ty == AstType::Bool {
                return None;
            }
            Some(ConstInt {
                val: *v & gndli_ir::bit_mask(eb),
                bits: eb,
                signed: es,
            })
        }
        AstExprKind::BoolLit(b) => Some(ConstInt {
            val: u128::from(*b),
            bits: 1,
            signed: false,
        }),
        AstExprKind::Var(n) => {
            let ty = cenv.get(n)?;
            let (vb, vs) = const_int_shape(ty)?;
            Some(ConstInt {
                val: *known.get(n)? & gndli_ir::bit_mask(vb),
                bits: vb,
                signed: vs,
            })
        }
        AstExprKind::Cast { target, expr: inn } => {
            let ci = eval_const_int(inn, known, cenv, d + 1)?;
            coerce_const_int(ci, target)
        }
        AstExprKind::Binary { op, lhs, rhs } => {
            let lp = promote_c11(eval_const_int(lhs, known, cenv, d + 1)?);
            let rp = promote_c11(eval_const_int(rhs, known, cenv, d + 1)?);
            if !binary_lit_matches_c11(lhs, rp.bits) || !binary_lit_matches_c11(rhs, lp.bits) {
                return None;
            }
            // C11 §6.3.1.8 usual arithmetic conversions (after integer promotion to >= 32 bits).
            let cb = lp.bits.max(rp.bits);
            let cs = if lp.bits == rp.bits {
                lp.signed && rp.signed
            } else if lp.bits > rp.bits {
                lp.signed
            } else {
                rp.signed
            };
            let lw = widen_const_int(lp, cb);
            let rw = widen_const_int(rp, cb);
            let m = gndli_ir::bit_mask(cb);
            if matches!(op, AstBinaryOp::Eq | AstBinaryOp::Ne) {
                let eq = lw == rw;
                return Some(ConstInt {
                    val: u128::from(if *op == AstBinaryOp::Eq { eq } else { !eq }),
                    bits: 1,
                    signed: false,
                });
            }
            if eb != cb || es != cs {
                return None;
            }
            let res = match op {
                AstBinaryOp::Add | AstBinaryOp::Sub if cs => {
                    let ls = gndli_ir::sext_u128(lw, cb);
                    let rs = gndli_ir::sext_u128(rw, cb);
                    let sv = if *op == AstBinaryOp::Add {
                        ls.checked_add(rs)?
                    } else {
                        ls.checked_sub(rs)?
                    };
                    let max_i = i128::MAX >> (128 - cb);
                    let min_i = -max_i - 1;
                    if !(min_i..=max_i).contains(&sv) {
                        return None;
                    }
                    (sv as u128) & m
                }
                AstBinaryOp::Add => lw.wrapping_add(rw) & m,
                AstBinaryOp::Sub => lw.wrapping_sub(rw) & m,
                AstBinaryOp::BitAnd => (lw & rw) & m,
                AstBinaryOp::BitOr => (lw | rw) & m,
                AstBinaryOp::BitXor => (lw ^ rw) & m,
                _ => return None,
            };
            Some(ConstInt {
                val: res,
                bits: cb,
                signed: cs,
            })
        }
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            arg,
        } => {
            let ci = eval_const_int(arg, known, cenv, d + 1)?;
            Some(ConstInt {
                val: u128::from(ci.val == 0),
                bits: 1,
                signed: false,
            })
        }
        _ => None,
    }
}

fn refine_branch_facts(
    cond: &AstExpr,
    cenv: &FastMap<String, AstType>,
    addr_taken: &FastSet<String>,
    then_k: &mut FastMap<String, u128>,
    else_k: &mut FastMap<String, u128>,
) {
    let trackable = |n: &str| {
        !addr_taken.contains(n) && cenv.get(n).is_some_and(|t| const_int_shape(t).is_some())
    };
    match &cond.kind {
        AstExprKind::Var(n) if trackable(n) => {
            else_k.insert(n.clone(), 0);
        }
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            arg,
        } => {
            if let AstExprKind::Var(n) = &arg.kind
                && trackable(n)
            {
                then_k.insert(n.clone(), 0);
            }
        }
        AstExprKind::Binary {
            op: op @ (AstBinaryOp::Eq | AstBinaryOp::Ne),
            lhs,
            rhs,
        } => {
            let pair = match (&lhs.kind, &rhs.kind) {
                (AstExprKind::Var(n), AstExprKind::IntLit(_) | AstExprKind::BoolLit(_)) => {
                    Some((n.as_str(), rhs.as_ref()))
                }
                (AstExprKind::IntLit(_) | AstExprKind::BoolLit(_), AstExprKind::Var(n)) => {
                    Some((n.as_str(), lhs.as_ref()))
                }
                _ => None,
            };
            if let Some((n, lit_e)) = pair
                && trackable(n)
                && let Some(ty) = cenv.get(n)
                && let Some((vb, _)) = const_int_shape(ty)
                && binary_lit_matches_c11(lit_e, vb.max(32))
                && let Some(lit_ci) = eval_const_int(lit_e, &new_fast_map(), cenv, 0)
                && let Some(coerced) = coerce_const_int(lit_ci, ty)
            {
                let vp = promote_c11(coerced);
                let lp = promote_c11(lit_ci);
                let cb = vp.bits.max(lp.bits);
                if widen_const_int(vp, cb) == widen_const_int(lp, cb) {
                    if *op == AstBinaryOp::Eq {
                        then_k.insert(n.to_string(), coerced.val);
                    } else {
                        else_k.insert(n.to_string(), coerced.val);
                    }
                }
            }
        }
        _ => {}
    }
}

fn prune_const_stmts(
    stmts: &mut Vec<AstStmt>,
    cenv: &FastMap<String, AstType>,
    addr_taken: &FastSet<String>,
    known: &mut FastMap<String, u128>,
    changed: &mut bool,
    d: usize,
) {
    if d > MAX_AST_DEPTH {
        known.clear();
        return;
    }
    let mut out = Vec::with_capacity(stmts.len());
    for mut s in stmts.drain(..) {
        match &mut s.kind {
            AstStmtKind::Label(_) => {
                known.clear();
                out.push(s);
            }
            AstStmtKind::Assign { lhs, rhs } => {
                if let AstExprKind::Var(n) = &lhs.kind {
                    let val = if !addr_taken.contains(n)
                        && let Some(dst_ty) = cenv.get(n)
                    {
                        eval_const_int(rhs, known, cenv, 0)
                            .and_then(|ci| coerce_const_int(ci, dst_ty))
                            .map(|ci| ci.val)
                    } else {
                        None
                    };
                    if let Some(v) = val {
                        known.insert(n.clone(), v);
                    } else {
                        known.remove(n);
                    }
                }
                out.push(s);
            }
            AstStmtKind::VarDecl { var, init } => {
                let val = init.as_ref().and_then(|e| {
                    if !addr_taken.contains(&var.name)
                        && let Some(dst_ty) = cenv.get(&var.name)
                    {
                        eval_const_int(e, known, cenv, 0)
                            .and_then(|ci| coerce_const_int(ci, dst_ty))
                            .map(|ci| ci.val)
                    } else {
                        None
                    }
                });
                if let Some(v) = val {
                    known.insert(var.name.clone(), v);
                } else {
                    known.remove(&var.name);
                }
                out.push(s);
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                if cond.is_pure()
                    && !expr_has_float(cond, 0)
                    && let Some(ci) = eval_const_int(cond, known, cenv, 0)
                {
                    let taken = ci.val != 0;
                    let dead_has_lbl = if taken {
                        else_body.as_deref().is_some_and(has_any_label)
                    } else {
                        has_any_label(then_body)
                    };
                    let kept_ref = if taken {
                        then_body.as_slice()
                    } else {
                        else_body.as_deref().unwrap_or(&[])
                    };
                    if !dead_has_lbl {
                        let wrap_block = has_top_vardecl(kept_ref);
                        let mut kept = if taken {
                            core::mem::take(then_body)
                        } else {
                            else_body.take().unwrap_or_default()
                        };
                        prune_const_stmts(&mut kept, cenv, addr_taken, known, changed, d + 1);
                        if wrap_block {
                            out.push(AstStmt::new(AstStmtKind::Block(kept), s.origin_addr));
                        } else {
                            out.extend(kept);
                        }
                        *changed = true;
                        continue;
                    }
                }
                let mut then_k = known.clone();
                let mut else_k = known.clone();
                refine_branch_facts(cond, cenv, addr_taken, &mut then_k, &mut else_k);
                prune_const_stmts(then_body, cenv, addr_taken, &mut then_k, changed, d + 1);
                if let Some(eb) = else_body {
                    prune_const_stmts(eb, cenv, addr_taken, &mut else_k, changed, d + 1);
                }
                let t_term = then_body.last().is_some_and(AstStmt::terminates);
                let e_term = else_body
                    .as_deref()
                    .is_some_and(|eb| eb.last().is_some_and(AstStmt::terminates));
                match (t_term, e_term) {
                    (true, true) => known.clear(),
                    (true, false) => *known = else_k,
                    (false, true) => *known = then_k,
                    (false, false) => {
                        then_k.retain(|k, v| else_k.get(k) == Some(v));
                        *known = then_k;
                    }
                }
                out.push(s);
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. } => {
                let mut inner_k = new_fast_map();
                prune_const_stmts(body, cenv, addr_taken, &mut inner_k, changed, d + 1);
                known.clear();
                out.push(s);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    let mut ak = new_fast_map();
                    prune_const_stmts(&mut a.body, cenv, addr_taken, &mut ak, changed, d + 1);
                }
                if let Some(df) = default {
                    let mut dk = new_fast_map();
                    prune_const_stmts(df, cenv, addr_taken, &mut dk, changed, d + 1);
                }
                known.clear();
                out.push(s);
            }
            AstStmtKind::Block(b) => {
                prune_const_stmts(b, cenv, addr_taken, known, changed, d + 1);
                out.push(s);
            }
            _ => out.push(s),
        }
    }
    *stmts = out;
}

/// Unfuse `while (true) { P; if (c) { S; continue; } R; }` into a sibling inner loop followed by
/// `R` when `R` itself contains a loop and has no unscoped `continue`, and rotate matching
/// pre-loop / end-of-loop re-initializations to the top of the outer loop.
pub(crate) fn unfuse_and_invert_display_cf(func: &mut AstFunc) {
    if !ast_within_depth(&func.body) {
        return;
    }
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let mut outer_decls: FastSet<String> = func
        .params
        .iter()
        .chain(func.locals.iter())
        .map(|v| v.name.clone())
        .collect();
    unfuse_stmts(&mut func.body, &addr_taken, 0);
    invert_ne_return_chains(&mut func.body, &mut outer_decls);
}

fn unfuse_stmts(stmts: &mut Vec<AstStmt>, addr_taken: &FastSet<String>, d: usize) {
    if d > MAX_AST_DEPTH {
        return;
    }
    for s in stmts.iter_mut() {
        match &mut s.kind {
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                unfuse_stmts(then_body, addr_taken, d + 1);
                if let Some(eb) = else_body {
                    unfuse_stmts(eb, addr_taken, d + 1);
                }
            }
            AstStmtKind::While { cond, body } => {
                unfuse_stmts(body, addr_taken, d + 1);
                if matches!(cond.kind, AstExprKind::BoolLit(true)) {
                    try_unfuse_leading_continue(body);
                }
            }
            AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => unfuse_stmts(body, addr_taken, d + 1),
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    unfuse_stmts(&mut a.body, addr_taken, d + 1);
                }
                if let Some(df) = default {
                    unfuse_stmts(df, addr_taken, d + 1);
                }
            }
            _ => {}
        }
    }
    // Rotate identical trailing `x = e` re-inits matching immediately preceding `VarDecl`/`Assign`
    // into the top of a `while (true)` that has no unscoped `continue` or labels.
    let mut i = 1usize;
    while i < stmts.len() {
        let mut rotated = 0usize;
        while rotated < MAX_ROTATE_INITS && i > 0 {
            let can_rot = if let AstStmtKind::While { cond, body } = &stmts[i].kind
                && matches!(cond.kind, AstExprKind::BoolLit(true))
                && !body.is_empty()
                && !has_any_label(body)
                && !has_unscoped_continue(body, 0)
                && let Some(AstStmt {
                    kind: AstStmtKind::Assign { lhs: tl, rhs: tr },
                    ..
                }) = body.last()
                && let AstExprKind::Var(tn) = &tl.kind
            {
                let after = &stmts[i + 1..];
                let body_prefix = &body[..body.len() - 1];
                let shadows_in_body = |pr: &AstExpr| {
                    let mut pr_vars = BTreeSet::new();
                    crate::ast_cleanup::collect_used_vars_expr(pr, &mut pr_vars);
                    body_prefix.iter().any(|st| {
                        matches!(&st.kind, AstStmtKind::VarDecl { var, .. }
                            if &var.name == tn || pr_vars.contains(&var.name))
                    })
                };
                match &stmts[i - 1].kind {
                    AstStmtKind::Assign { lhs: pl, rhs: pr } => {
                        matches!(&pl.kind, AstExprKind::Var(pn) if pn == tn)
                            && expr_struct_eq(pr, tr, 0)
                            && !shadows_in_body(pr)
                    }
                    AstStmtKind::VarDecl {
                        var,
                        init: Some(pr),
                    } => {
                        &var.name == tn
                            && !addr_taken.contains(&var.name)
                            && expr_struct_eq(pr, tr, 0)
                            && !shadows_in_body(pr)
                            && !declares_var_used_in(core::slice::from_ref(&stmts[i - 1]), after)
                    }
                    _ => false,
                }
            } else {
                false
            };
            if !can_rot {
                break;
            }
            let pre = stmts.remove(i - 1);
            i -= 1;
            if let AstStmtKind::While { body, .. } = &mut stmts[i].kind {
                body.pop();
                body.insert(0, pre);
            }
            rotated += 1;
        }
        i += 1;
    }
}

fn try_unfuse_leading_continue(body: &mut Vec<AstStmt>) {
    let Some(cp) = body.iter().take(MAX_UNFUSE_PREFIX + 1).position(|s| {
        matches!(
            &s.kind,
            AstStmtKind::If {
                then_body,
                else_body: None,
                ..
            } if matches!(then_body.last().map(|x| &x.kind), Some(AstStmtKind::Continue))
        )
    }) else {
        return;
    };
    if cp == 0 || cp + 3 >= body.len() {
        return;
    }
    let p = &body[..cp];
    let r = &body[cp + 1..];
    let AstStmtKind::If {
        cond, then_body, ..
    } = &body[cp].kind
    else {
        return;
    };
    let s_step = &then_body[..then_body.len() - 1];
    let clean = |seg: &[AstStmt]| {
        !has_any_label(seg)
            && !has_any_goto(seg)
            && !has_unscoped_break(seg, 0)
            && !has_unscoped_continue(seg, 0)
    };
    let r_has_loop = r.iter().any(|st| {
        matches!(
            st.kind,
            AstStmtKind::While { .. } | AstStmtKind::DoWhile { .. } | AstStmtKind::For { .. }
        )
    });
    if !r_has_loop
        || !clean(p)
        || !clean(s_step)
        || has_any_label(r)
        || has_unscoped_continue(r, 0)
        || declares_var_used_in(p, r)
    {
        return;
    }
    let mut cond_vars = BTreeSet::new();
    crate::ast_cleanup::collect_used_vars_expr(cond, &mut cond_vars);
    let p_decl_in_cond = p.iter().any(
        |st| matches!(&st.kind, AstStmtKind::VarDecl { var, .. } if cond_vars.contains(&var.name)),
    );
    let p_decls: FastSet<&str> = p
        .iter()
        .filter_map(|st| match &st.kind {
            AstStmtKind::VarDecl { var, .. } => Some(var.name.as_str()),
            _ => None,
        })
        .collect();
    let s_step_overlaps = s_step.iter().any(|st| {
        matches!(&st.kind, AstStmtKind::VarDecl { var, .. } if p_decls.contains(var.name.as_str()))
    });
    drop(p_decls);
    if s_step_overlaps {
        return;
    }
    let addr = body[0].origin_addr;
    // In C11 `do { P } while (cond)`, `P`'s `VarDecl`s are out of scope in `cond`; use
    // `while (true) { P; if (!cond) break; }` whenever `cond` references a `VarDecl` in `P`.
    let inner = if s_step.is_empty() && !p_decl_in_cond {
        AstStmt::new(
            AstStmtKind::DoWhile {
                body: p.to_vec(),
                cond: cond.clone(),
            },
            addr,
        )
    } else {
        let mut ib = p.to_vec();
        ib.push(AstStmt::new(
            AstStmtKind::If {
                cond: safe_negate_cond(cond.clone()),
                then_body: vec![AstStmt::new(AstStmtKind::Break, addr)],
                else_body: None,
            },
            addr,
        ));
        ib.extend_from_slice(s_step);
        AstStmt::new(
            AstStmtKind::While {
                cond: AstExpr::bool_lit(true, addr),
                body: ib,
            },
            addr,
        )
    };
    body.splice(0..=cp, core::iter::once(inner));
}

/// Invert `if (x != C) { if (x != D) { ... return; } ... return; } <rest returning>` into
/// `if (x == C) { <rest returning> } if (x == D) { ... return; } ... return;`.
fn invert_ne_return_chains(stmts: &mut Vec<AstStmt>, outer_decls: &mut FastSet<String>) {
    for s in stmts.iter() {
        if let AstStmtKind::VarDecl { var, .. } = &s.kind {
            outer_decls.insert(var.name.clone());
        }
    }
    let mut i = 0usize;
    let mut flips = 0usize;
    while i + 1 < stmts.len() && flips < 8 {
        let should_flip = if let AstStmtKind::If {
            cond,
            then_body,
            else_body: None,
        } = &stmts[i].kind
            && let AstExprKind::Binary {
                op: AstBinaryOp::Ne,
                lhs,
                rhs,
            } = &cond.kind
            && matches!(rhs.kind, AstExprKind::IntLit(_))
            && !expr_has_float(cond, 0)
            && then_body
                .last()
                .is_some_and(|s| matches!(s.kind, AstStmtKind::Return(_)))
            && stmts
                .last()
                .is_some_and(|s| matches!(s.kind, AstStmtKind::Return(_)))
            && !has_any_label(then_body)
            && !has_any_label(&stmts[i + 1..])
            && !then_body.iter().any(|st| {
                matches!(&st.kind, AstStmtKind::VarDecl { var, .. } if outer_decls.contains(&var.name))
            })
            && !stmts_struct_eq(then_body, &stmts[i + 1..], 0)
        {
            // Flip when `then_body` starts with another `if (x != D)` OR is a nested `!=` guard
            // longer than the remaining tail, or inside a chain we just started flipping.
            let nested_same_ne = matches!(
                then_body.first().map(|s| &s.kind),
                Some(AstStmtKind::If { cond: ic, else_body: None, .. })
                    if matches!(&ic.kind, AstExprKind::Binary { op: AstBinaryOp::Ne, lhs: il, rhs: ir }
                        if matches!(ir.kind, AstExprKind::IntLit(_)) && expr_struct_eq(il, lhs, 0))
            );
            nested_same_ne || (flips > 0 && then_body.len() <= stmts.len() - (i + 1))
        } else {
            false
        };
        if should_flip {
            let rest = stmts.split_off(i + 1);
            let addr = stmts[i].origin_addr;
            let (cond, old_then) = match stmts.pop().map(|s| s.kind) {
                Some(AstStmtKind::If {
                    cond, then_body, ..
                }) => (cond, then_body),
                _ => unreachable!(),
            };
            stmts.push(AstStmt::new(
                AstStmtKind::If {
                    cond: safe_negate_cond(cond),
                    then_body: rest,
                    else_body: None,
                },
                addr,
            ));
            for st in &old_then {
                if let AstStmtKind::VarDecl { var, .. } = &st.kind {
                    outer_decls.insert(var.name.clone());
                }
            }
            stmts.extend(old_then);
            flips += 1;
            i += 1;
            continue;
        }
        i += 1;
    }
}
