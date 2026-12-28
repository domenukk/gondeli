// SPDX-License-Identifier: MIT OR Apache-2.0
//! Display-only signed/element-width pointer-cursor retyping and same-width signed-deref store
//! simplification (split from [`crate::display_bias_opt`]).

use gndli_core::{FastMap, FastSet, new_fast_map, new_fast_set};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmtKind, AstType, AstUnaryOp, MAX_AST_DEPTH,
};
use crate::display_bias_opt::expr_mentions_var;
use crate::display_ptr_opt::{peel_non_narrow_casts, retype_vars_lossless};
use crate::display_refine::{
    for_each_child_expr, for_each_child_expr_mut, peel_casts, walk_stmt_exprs_mut, walk_stmts,
};
use crate::display_struct_stores::is_nonneg_int_mask_within;
use crate::display_type_opt::collect_consistent_env;

/// Maximum fixpoint iterations for cursor retyping.
const MAX_RETYPE_ITERS: usize = 16;

/// Retype `uintN_t *` locals initialized/assigned exclusively from `intN_t *` / `intN_t[]` (or
/// other retyped peers, plus `+/- k` byte offsets) to `intN_t *` when every dereference is safe
/// (preserving `(uintN_t)` on derefs used in unsigned-sensitive arithmetic).
pub(crate) fn retype_same_width_signed_ptrs(func: &mut AstFunc, ptr_bits: u16) {
    let cenv = collect_consistent_env(func);
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let params: FastSet<String> = func.params.iter().map(|p| p.name.clone()).collect();
    let mut cands: FastMap<String, u16> = cenv
        .iter()
        .filter_map(|(n, ty)| {
            if params.contains(n) || addr_taken.contains(n) {
                return None;
            }
            if let AstType::Ptr {
                pointee,
                is_const: false,
            } = ty
                && let AstType::Int {
                    bits: b @ (8 | 16 | 32 | 64),
                    signed: false,
                } = pointee.as_ref()
            {
                Some((n.clone(), *b))
            } else {
                None
            }
        })
        .collect();
    if cands.is_empty() {
        return;
    }
    let is_signed_ptr_of = |e: &AstExpr, bits: u16, set: &FastMap<String, u16>| -> (bool, bool) {
        let p = peel_non_narrow_casts(e, ptr_bits, ptr_bits);
        if matches!(p.kind, AstExprKind::IntLit(0)) {
            return (true, false);
        }
        let check_ty = |t: &AstType| match t {
            AstType::Ptr {
                pointee,
                is_const: false,
            }
            | AstType::Array { elem: pointee, .. } => {
                matches!(pointee.as_ref(), AstType::Int { bits: b, signed: true } if *b == bits)
            }
            _ => false,
        };
        let base = match &p.kind {
            AstExprKind::Binary {
                op: AstBinaryOp::Add | AstBinaryOp::Sub,
                lhs,
                rhs,
            } if !rhs.ty.is_ptr() => {
                if bits > 8 {
                    let elem = u128::from(bits / 8);
                    if !matches!(rhs.kind, AstExprKind::IntLit(k) if k % elem == 0) {
                        return (false, false);
                    }
                }
                peel_non_narrow_casts(lhs, ptr_bits, ptr_bits)
            }
            _ => p,
        };
        match &base.kind {
            AstExprKind::Var(n) => {
                if set.get(n).copied() == Some(bits) {
                    (true, false)
                } else if cenv.get(n).is_some_and(check_ty) {
                    (true, true)
                } else {
                    (false, false)
                }
            }
            AstExprKind::Unary {
                op: AstUnaryOp::AddrOf,
                arg,
            } => {
                if let AstExprKind::Index { base: ab, .. } = &arg.kind
                    && let AstExprKind::Var(n) = &ab.kind
                    && cenv.get(n).is_some_and(check_ty)
                {
                    (true, true)
                } else {
                    (false, false)
                }
            }
            _ => (false, false),
        }
    };
    let mut converged = false;
    for _ in 0..MAX_RETYPE_ITERS {
        let mut bad = new_fast_set();
        walk_stmts(&func.body, 0, &mut |s| {
            let (n, rhs) = match &s.kind {
                AstStmtKind::VarDecl { var, init: Some(e) } => (var.name.as_str(), e),
                AstStmtKind::Assign { lhs, rhs } => match &lhs.kind {
                    AstExprKind::Var(n) => (n.as_str(), rhs),
                    _ => return,
                },
                _ => return,
            };
            if let Some(&b) = cands.get(n)
                && !is_signed_ptr_of(rhs, b, &cands).0
            {
                bad.insert(n.to_string());
            }
        });
        let before = cands.len();
        cands.retain(|k, _| !bad.contains(k));
        if cands.len() == before {
            converged = true;
            break;
        }
    }
    if !converged || cands.is_empty() {
        return;
    }
    // Keep only candidates transitively seeded from an actual `intN_t *` / `intN_t[]` (not NULL-only).
    let mut seeded = new_fast_set();
    for _ in 0..MAX_RETYPE_ITERS {
        let before = seeded.len();
        walk_stmts(&func.body, 0, &mut |s| {
            let (n, rhs) = match &s.kind {
                AstStmtKind::VarDecl { var, init: Some(e) } => (var.name.as_str(), e),
                AstStmtKind::Assign { lhs, rhs } => match &lhs.kind {
                    AstExprKind::Var(n) => (n.as_str(), rhs),
                    _ => return,
                },
                _ => return,
            };
            let Some(&b) = cands.get(n) else { return };
            if is_signed_ptr_of(rhs, b, &cands).1 {
                seeded.insert(n.to_string());
            } else {
                let p = peel_non_narrow_casts(rhs, ptr_bits, ptr_bits);
                let base = match &p.kind {
                    AstExprKind::Binary { lhs, .. } => {
                        peel_non_narrow_casts(lhs, ptr_bits, ptr_bits)
                    }
                    _ => p,
                };
                if let AstExprKind::Var(vn) = &base.kind
                    && seeded.contains(vn)
                {
                    seeded.insert(n.to_string());
                }
            }
        });
        if seeded.len() == before {
            break;
        }
    }
    // Reject any candidate passed directly to a call (could expect `uintN_t *`) or whose `*p` is
    // read in an unsigned-sensitive operation without an explicit `(intN_t)` cast.
    let mut bad_use = new_fast_set();
    fn mentions_any(e: &AstExpr, seeded: &FastSet<String>, d: usize) -> bool {
        if d > MAX_AST_DEPTH {
            return true;
        }
        if let AstExprKind::Var(n) = &e.kind
            && seeded.contains(n)
        {
            return true;
        }
        let mut hit = false;
        for_each_child_expr(e, &mut |c| {
            if !hit && mentions_any(c, seeded, d + 1) {
                hit = true;
            }
        });
        hit
    }
    fn mark_mentioned(
        e: &AstExpr,
        seeded: &FastSet<String>,
        bad: &mut FastSet<String>,
        stop_at_deref: bool,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            bad.extend(seeded.iter().cloned());
            return;
        }
        if stop_at_deref
            && matches!(
                e.kind,
                AstExprKind::Unary {
                    op: AstUnaryOp::Deref,
                    ..
                }
            )
        {
            return;
        }
        if let AstExprKind::Var(n) = &e.kind
            && seeded.contains(n)
        {
            bad.insert(n.clone());
            return;
        }
        for_each_child_expr(e, &mut |c| {
            mark_mentioned(c, seeded, bad, stop_at_deref, d + 1);
        });
    }
    fn verified_ty<'a>(e: &'a AstExpr, cenv: &'a FastMap<String, AstType>) -> Option<&'a AstType> {
        match &e.kind {
            AstExprKind::Var(n) => cenv.get(n).filter(|t| *t == &e.ty),
            _ => Some(&e.ty),
        }
    }
    fn check_use(
        e: &AstExpr,
        seeded: &FastSet<String>,
        cenv: &FastMap<String, AstType>,
        bad: &mut FastSet<String>,
        allow_deref: bool,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            bad.extend(seeded.iter().cloned());
            return;
        }
        match &e.kind {
            AstExprKind::Call { callee, args, .. } => {
                check_use(callee, seeded, cenv, bad, false, d + 1);
                for a in args {
                    mark_mentioned(a, seeded, bad, true, d + 1);
                    check_use(a, seeded, cenv, bad, false, d + 1);
                }
            }
            AstExprKind::Index { base, index } => {
                mark_mentioned(base, seeded, bad, false, d + 1);
                check_use(index, seeded, cenv, bad, false, d + 1);
            }
            AstExprKind::Cast {
                target: AstType::Int { signed: true, bits },
                expr: inn,
            } => {
                let ok = inn.ty.bit_width() == *bits;
                check_use(inn, seeded, cenv, bad, ok, d + 1);
            }
            AstExprKind::Unary {
                op: AstUnaryOp::Deref,
                arg,
            } => {
                let preserves_elem = matches!(
                    &arg.kind,
                    AstExprKind::Cast {
                        target: AstType::Ptr { pointee, .. },
                        ..
                    } if pointee.as_ref() == &e.ty
                );
                let is_bare_var = matches!(peel_casts(arg).kind, AstExprKind::Var(_));
                if !preserves_elem && (!allow_deref || !is_bare_var) {
                    mark_mentioned(arg, seeded, bad, true, d + 1);
                }
                check_use(arg, seeded, cenv, bad, false, d + 1);
            }
            AstExprKind::Binary {
                op: AstBinaryOp::Add | AstBinaryOp::Sub | AstBinaryOp::Mul | AstBinaryOp::BitXor,
                lhs,
                rhs,
            } => {
                // Adding/xoring `*p` (`int32_t`) with an unsigned `uint32_t` converts to `uint32_t`
                // cleanly in C11; forbid peers that mention `seeded` (avoiding mutual `*p + *q`
                // signed-overflow UB) and verify `Var` peers via `cenv`.
                let is_u_peer = |peer: &AstExpr, want_bits: u16| -> bool {
                    !mentions_any(peer, seeded, 0)
                        && matches!(
                            verified_ty(peer, cenv),
                            Some(AstType::Int { signed: false, bits })
                                if *bits == want_bits && *bits >= 32
                        )
                };
                let l_u = is_u_peer(rhs, lhs.ty.bit_width());
                let r_u = is_u_peer(lhs, rhs.ty.bit_width());
                check_use(lhs, seeded, cenv, bad, l_u, d + 1);
                check_use(rhs, seeded, cenv, bad, r_u, d + 1);
            }
            _ => for_each_child_expr(e, &mut |c| check_use(c, seeded, cenv, bad, false, d + 1)),
        }
    }
    walk_stmts(&func.body, 0, &mut |s| match &s.kind {
        AstStmtKind::Assign { lhs, rhs } => {
            check_use(lhs, &seeded, &cenv, &mut bad_use, true, 0);
            let same_w = verified_ty(lhs, &cenv).is_some_and(|lt| {
                !lt.is_ptr() && lt.is_int_or_bool() && lt.bit_width() == rhs.ty.bit_width()
            });
            check_use(rhs, &seeded, &cenv, &mut bad_use, same_w, 0);
        }
        AstStmtKind::VarDecl { var, init: Some(e) } => {
            let same_w = !var.ty.is_ptr()
                && var.ty.is_int_or_bool()
                && var.ty.bit_width() == e.ty.bit_width();
            check_use(e, &seeded, &cenv, &mut bad_use, same_w, 0);
        }
        AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
            check_use(e, &seeded, &cenv, &mut bad_use, false, 0);
        }
        AstStmtKind::If { cond, .. }
        | AstStmtKind::While { cond, .. }
        | AstStmtKind::DoWhile { cond, .. } => {
            check_use(cond, &seeded, &cenv, &mut bad_use, false, 0);
        }
        AstStmtKind::For { cond: Some(c), .. } => {
            check_use(c, &seeded, &cenv, &mut bad_use, false, 0);
        }
        AstStmtKind::Switch { selector, .. } => {
            check_use(selector, &seeded, &cenv, &mut bad_use, false, 0);
        }
        _ => {}
    });
    let chosen: FastMap<String, AstType> = cands
        .into_iter()
        .filter(|(n, _)| seeded.contains(n) && !bad_use.contains(n))
        .map(|(n, b)| (n, AstType::ptr(AstType::sint(b))))
        .collect();
    if chosen.is_empty() {
        return;
    }
    retype_vars_lossless(func, &chosen, ptr_bits, ptr_bits);
    // Update `*p` / `*(intN_t *)p` / `(intN_t)*p` to match the new `intN_t *` type, and update
    // `*(p) = 0xfffffff9U` -> `-7` (signed literal).
    fn rw(e: &mut AstExpr, chosen: &FastMap<String, AstType>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        for_each_child_expr_mut(e, &mut |c| rw(c, chosen, d + 1));
        if let AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg,
        } = &mut e.kind
        {
            if let AstExprKind::Cast { target, expr: inn } = &arg.kind
                && let AstExprKind::Var(n) = &inn.kind
                && chosen.get(n) == Some(target)
            {
                **arg = inn.as_ref().clone();
            }
            if let AstExprKind::Var(n) = &arg.kind
                && let Some(AstType::Ptr { pointee, .. }) = chosen.get(n)
                && e.ty.bit_width() == pointee.bit_width()
            {
                e.ty = pointee.as_ref().clone();
            }
        }
        if let AstExprKind::Cast { target, expr: inn } = &e.kind
            && *target == inn.ty
            && match &inn.kind {
                AstExprKind::Var(n) => chosen.contains_key(n),
                AstExprKind::Unary {
                    op: AstUnaryOp::Deref,
                    arg,
                } => matches!(&arg.kind, AstExprKind::Var(n) if chosen.contains_key(n)),
                _ => false,
            }
        {
            *e = inn.as_ref().clone();
        }
    }
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, _| rw(e, &chosen, 0));
}

/// Retype `uint8_t *` locals whose every dereference is `*(T *)p` (for a single `T` of width
/// 2/4/8 bytes) and every step is `p += k * sizeof(T)` (with no other uses) to `T *`.
pub(crate) fn retype_strided_u8_ptrs(func: &mut AstFunc, ptr_bits: u16) {
    let cenv = collect_consistent_env(func);
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let params: FastSet<String> = func.params.iter().map(|p| p.name.clone()).collect();
    let u8_ptr = AstType::ptr(AstType::uint(8));
    let mut cands: FastMap<String, Option<AstType>> = cenv
        .iter()
        .filter(|(n, ty)| !params.contains(*n) && !addr_taken.contains(*n) && **ty == u8_ptr)
        .map(|(n, _)| (n.clone(), None))
        .collect();
    if cands.is_empty() {
        return;
    }
    let mut bad = new_fast_set();
    let mut steps: FastMap<String, Vec<u64>> = new_fast_map();
    fn scan_e(
        e: &AstExpr,
        cands: &mut FastMap<String, Option<AstType>>,
        bad: &mut FastSet<String>,
        ptr_bits: u16,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            bad.extend(cands.keys().cloned());
            return;
        }
        if let AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg,
        } = &e.kind
            && let AstExprKind::Cast {
                target:
                    AstType::Ptr {
                        pointee,
                        is_const: false,
                    },
                expr: inn,
            } = &arg.kind
            && let AstExprKind::Var(n) = &peel_non_narrow_casts(inn, ptr_bits, ptr_bits).kind
            && let Some(slot) = cands.get_mut(n)
            && matches!(
                pointee.as_ref(),
                AstType::Int {
                    bits: 16 | 32 | 64,
                    ..
                }
            )
            && &e.ty == pointee.as_ref()
        {
            match slot {
                None => *slot = Some(pointee.as_ref().clone()),
                Some(prev) if prev != pointee.as_ref() => {
                    bad.insert(n.clone());
                }
                Some(_) => {}
            }
            return;
        }
        if let AstExprKind::Var(n) = &e.kind
            && cands.contains_key(n)
        {
            bad.insert(n.clone());
            return;
        }
        for_each_child_expr(e, &mut |c| scan_e(c, cands, bad, ptr_bits, d + 1));
    }
    walk_stmts(&func.body, 0, &mut |s| match &s.kind {
        AstStmtKind::Assign { lhs, rhs } => {
            if let AstExprKind::Var(n) = &lhs.kind
                && cands.contains_key(n)
            {
                let p = peel_non_narrow_casts(rhs, ptr_bits, ptr_bits);
                if let AstExprKind::Binary {
                    op: AstBinaryOp::Add | AstBinaryOp::Sub,
                    lhs: bl,
                    rhs: br,
                } = &p.kind
                    && matches!(&peel_non_narrow_casts(bl, ptr_bits, ptr_bits).kind, AstExprKind::Var(bn) if bn == n)
                    && let AstExprKind::IntLit(k) = br.kind
                    && is_nonneg_int_mask_within(br, 64)
                    && let Ok(ku) = u64::try_from(k)
                    && ku > 0
                {
                    steps.entry(n.clone()).or_default().push(ku);
                    return;
                }
                if expr_mentions_var(rhs, n, 0) {
                    bad.insert(n.clone());
                }
                scan_e(rhs, &mut cands, &mut bad, ptr_bits, 0);
                return;
            }
            scan_e(lhs, &mut cands, &mut bad, ptr_bits, 0);
            scan_e(rhs, &mut cands, &mut bad, ptr_bits, 0);
        }
        AstStmtKind::VarDecl { init: Some(e), .. }
        | AstStmtKind::Expr(e)
        | AstStmtKind::Return(Some(e)) => scan_e(e, &mut cands, &mut bad, ptr_bits, 0),
        AstStmtKind::If { cond, .. }
        | AstStmtKind::While { cond, .. }
        | AstStmtKind::DoWhile { cond, .. } => scan_e(cond, &mut cands, &mut bad, ptr_bits, 0),
        AstStmtKind::For { cond: Some(c), .. } => scan_e(c, &mut cands, &mut bad, ptr_bits, 0),
        AstStmtKind::Switch { selector, .. } => scan_e(selector, &mut cands, &mut bad, ptr_bits, 0),
        _ => {}
    });
    let chosen: FastMap<String, AstType> = cands
        .into_iter()
        .filter_map(|(n, elem)| {
            if bad.contains(&n) {
                return None;
            }
            let el = elem?;
            let esz = u64::from(el.bit_width() / 8);
            let st = steps.get(&n)?;
            if st.is_empty() || !st.iter().all(|k| k.is_multiple_of(esz)) {
                return None;
            }
            Some((n, AstType::ptr(el)))
        })
        .collect();
    if chosen.is_empty() {
        return;
    }
    retype_vars_lossless(func, &chosen, ptr_bits, ptr_bits);
    fn strip_deref_cast(e: &mut AstExpr, chosen: &FastMap<String, AstType>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        for_each_child_expr_mut(e, &mut |c| strip_deref_cast(c, chosen, d + 1));
        if let AstExprKind::Cast { target, expr: inn } = &e.kind
            && let AstExprKind::Var(n) = &inn.kind
            && chosen.get(n) == Some(target)
        {
            *e = inn.as_ref().clone();
        }
    }
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, _| {
        strip_deref_cast(e, &chosen, 0)
    });
}

/// Simplify `*(uintN_t *)p = rhs` -> `*p = rhs` when `p` is `intN_t *` (same width, non-const)
/// and mark negative two's-complement integer literals on `intN_t` LHS stores as signed (e.g.
/// `0xffffffffU` -> `-1`, `0xfffffff9U` -> `-7`).
pub(crate) fn simplify_same_width_sign_deref_assign(func: &mut AstFunc, ptr_bits: u16) {
    let cenv = collect_consistent_env(func);
    crate::display_refine::walk_stmts_mut(&mut func.body, 0, &mut |s| {
        let AstStmtKind::Assign { lhs, rhs } = &mut s.kind else {
            return;
        };
        if let AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg,
        } = &mut lhs.kind
            && let AstExprKind::Cast {
                target:
                    AstType::Ptr {
                        pointee: tp,
                        is_const: false,
                    },
                expr: inn,
            } = &arg.kind
            && let AstType::Int { bits: tb, .. } = tp.as_ref()
            && let AstExprKind::Var(vn) = &peel_non_narrow_casts(inn, ptr_bits, ptr_bits).kind
            && let Some(AstType::Ptr {
                pointee: vp,
                is_const: false,
            }) = cenv.get(vn)
            && let AstType::Int { bits: vb, .. } = vp.as_ref()
            && tb == vb
            && rhs.ty.is_int_or_bool()
            && !rhs.ty.is_ptr()
        {
            let orig = arg.origin_addr;
            let pty = AstType::ptr(vp.as_ref().clone());
            **arg = AstExpr::var(vn.clone(), pty, orig);
            lhs.ty = vp.as_ref().clone();
        }
        let lhs_ok = match &lhs.kind {
            AstExprKind::Var(n) => cenv.get(n) == Some(&lhs.ty),
            _ => true,
        };
        if lhs_ok
            && let AstType::Int {
                bits: lb @ (8 | 16 | 32 | 64),
                signed: true,
            } = lhs.ty
            && let AstExprKind::IntLit(v) = rhs.kind
            && matches!(rhs.ty, AstType::Int { signed: false, bits } if bits == lb)
        {
            let sv = gndli_ir::sext_u128(v & gndli_ir::bit_mask(lb), lb);
            if (-4096..0).contains(&sv) {
                rhs.ty = AstType::sint(lb);
            }
        }
    });
}
