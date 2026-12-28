// SPDX-License-Identifier: MIT OR Apache-2.0
//! Display-only expression, uniform scalar-pointer retyping, and spilled function-pointer call
//! forwarding passes invoked by [`crate::display_idioms`].

use gndli_core::{Address, FastMap, FastSet, ProgramView, TypeDef, new_fast_map};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp,
    MAX_AST_DEPTH,
};
use crate::display_refine::{for_each_child_expr_mut, peel_casts};

#[derive(Clone)]
struct SpilledFn {
    name: String,
    addr: Address,
    arity: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LvalCtx {
    Rval,
    AssignLhs,
    AddrOf,
}

pub(crate) fn simplify_display_exprs_stmts(
    stmts: &mut [AstStmt],
    env: &FastMap<String, AstType>,
    ptr_bytes: u64,
    d: usize,
) {
    if d > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                simp_e(e, false, LvalCtx::Rval, env, ptr_bytes, 0);
            }
            AstStmtKind::Assign { lhs, rhs } => {
                simp_e(lhs, false, LvalCtx::AssignLhs, env, ptr_bytes, 0);
                simp_e(rhs, false, LvalCtx::Rval, env, ptr_bytes, 0);
            }
            AstStmtKind::VarDecl { init: Some(e), .. } => {
                simp_e(e, false, LvalCtx::Rval, env, ptr_bytes, 0);
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                simp_e(cond, true, LvalCtx::Rval, env, ptr_bytes, 0);
                simplify_display_exprs_stmts(then_body, env, ptr_bytes, d + 1);
                if let Some(eb) = else_body {
                    simplify_display_exprs_stmts(eb, env, ptr_bytes, d + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                simp_e(cond, true, LvalCtx::Rval, env, ptr_bytes, 0);
                simplify_display_exprs_stmts(body, env, ptr_bytes, d + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    simplify_display_exprs_stmts(core::slice::from_mut(i), env, ptr_bytes, d + 1);
                }
                if let Some(c) = cond {
                    simp_e(c, true, LvalCtx::Rval, env, ptr_bytes, 0);
                }
                if let Some(st) = step {
                    simplify_display_exprs_stmts(core::slice::from_mut(st), env, ptr_bytes, d + 1);
                }
                simplify_display_exprs_stmts(body, env, ptr_bytes, d + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                simp_e(selector, false, LvalCtx::Rval, env, ptr_bytes, 0);
                for a in arms {
                    simplify_display_exprs_stmts(&mut a.body, env, ptr_bytes, d + 1);
                }
                if let Some(df) = default {
                    simplify_display_exprs_stmts(df, env, ptr_bytes, d + 1);
                }
            }
            AstStmtKind::Block(b) => simplify_display_exprs_stmts(b, env, ptr_bytes, d + 1),
            _ => {}
        }
    }
}

fn simp_e(
    e: &mut AstExpr,
    in_bool: bool,
    lval: LvalCtx,
    env: &FastMap<String, AstType>,
    ptr_bytes: u64,
    d: usize,
) {
    if d > MAX_AST_DEPTH {
        return;
    }
    match &mut e.kind {
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            arg,
        } => simp_e(arg, true, LvalCtx::Rval, env, ptr_bytes, d + 1),
        AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            arg,
        } => simp_e(arg, false, LvalCtx::AddrOf, env, ptr_bytes, d + 1),
        AstExprKind::Member {
            base,
            is_arrow: false,
            ..
        } => simp_e(base, false, lval, env, ptr_bytes, d + 1),
        AstExprKind::Index { base, index } => {
            let base_ctx = if lval == LvalCtx::Rval {
                LvalCtx::Rval
            } else {
                LvalCtx::AddrOf
            };
            simp_e(base, false, base_ctx, env, ptr_bytes, d + 1);
            simp_e(index, false, LvalCtx::Rval, env, ptr_bytes, d + 1);
        }
        AstExprKind::Binary {
            op: AstBinaryOp::LogAnd | AstBinaryOp::LogOr,
            lhs,
            rhs,
        } => {
            simp_e(lhs, true, LvalCtx::Rval, env, ptr_bytes, d + 1);
            simp_e(rhs, true, LvalCtx::Rval, env, ptr_bytes, d + 1);
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            simp_e(cond, true, LvalCtx::Rval, env, ptr_bytes, d + 1);
            simp_e(then_expr, in_bool, LvalCtx::Rval, env, ptr_bytes, d + 1);
            simp_e(else_expr, in_bool, LvalCtx::Rval, env, ptr_bytes, d + 1);
        }
        _ => for_each_child_expr_mut(e, &mut |c| {
            simp_e(c, false, LvalCtx::Rval, env, ptr_bytes, d + 1);
        }),
    }
    let origin = e.origin_addr;
    // 1. In boolean context, peel `(uint8_t)(x & m)` when `m` is a non-negative literal within `tb`.
    if in_bool
        && let AstExprKind::Cast { target, expr: inn } = &e.kind
        && let AstType::Int { bits: tb, .. } = *target
        && let AstExprKind::Binary {
            op: AstBinaryOp::BitAnd,
            rhs,
            ..
        } = &inn.kind
        && crate::display_struct_stores::is_nonneg_int_mask_within(rhs, tb)
    {
        *e = (**inn).clone();
        return;
    }
    // 2. Signed `(x << k) >> k` on 64-bit -> `(int32_t)x` (k=32) or `(int16_t)x` (k=48).
    if let AstExprKind::Binary {
        op: AstBinaryOp::Shr,
        lhs,
        rhs,
    } = &e.kind
        && matches!(
            lhs.ty,
            AstType::Int {
                bits: 64,
                signed: true
            }
        )
        && let AstExprKind::IntLit(k) = rhs.kind
        && matches!(k, 32 | 48 | 56)
        && let AstExprKind::Binary {
            op: AstBinaryOp::Shl,
            lhs: inner,
            rhs: lk,
        } = &lhs.kind
        && matches!(lk.kind, AstExprKind::IntLit(k2) if k2 == k)
    {
        let nb = (64 - k) as u16;
        let orig_ty = e.ty.clone();
        let narrow = AstExpr::new(
            AstExprKind::Cast {
                target: AstType::sint(nb),
                expr: inner.clone(),
            },
            AstType::sint(nb),
            origin,
        );
        *e = if orig_ty == AstType::sint(nb) {
            narrow
        } else {
            AstExpr::new(
                AstExprKind::Cast {
                    target: orig_ty.clone(),
                    expr: Box::new(narrow),
                },
                orig_ty,
                origin,
            )
        };
        return;
    }
    // 3. Unsigned `x < 1` -> `x == 0`, `x >= 1` -> `x != 0` (checking `env` for stale `Var.ty`).
    if let AstExprKind::Binary { op, lhs, rhs } = &mut e.kind
        && matches!(rhs.kind, AstExprKind::IntLit(1))
        && matches!(lhs.ty, AstType::Int { signed: false, .. })
        && match &lhs.kind {
            AstExprKind::Var(n) => env.get(n) == Some(&lhs.ty),
            _ => true,
        }
    {
        match op {
            AstBinaryOp::Lt => {
                *op = AstBinaryOp::Eq;
                **rhs = AstExpr::int_lit(0, lhs.ty.bit_width(), false, origin);
            }
            AstBinaryOp::Ge => {
                *op = AstBinaryOp::Ne;
                **rhs = AstExpr::int_lit(0, lhs.ty.bit_width(), false, origin);
            }
            _ => {}
        }
    }
    // 4. Inside `(int32_t/uint32_t)(a | b | c)`, strip dead intermediate widening casts `>= tb`.
    if let AstExprKind::Cast { target, expr: inn } = &mut e.kind
        && let AstType::Int { bits: tb, .. } = *target
        && matches!(tb, 8 | 16 | 32)
        && matches!(
            inn.kind,
            AstExprKind::Binary {
                op: AstBinaryOp::BitOr | AstBinaryOp::BitAnd | AstBinaryOp::BitXor,
                ..
            }
        )
    {
        strip_wide_casts_in_bitwise(inn, tb, 0);
    }
    // 6. Collapse redundant pointer -> int -> pointer round-trips `(T *)(uint32_t)(uintptr_t)p`
    //    (when `int` width >= guest `ptr_bytes * 8`) -> `(T *)p` (or `p` when `p.ty == T *`).
    if let AstExprKind::Cast { target, expr: inn } = &e.kind
        && target.is_ptr()
    {
        let ptr_bits = (ptr_bytes * 8) as u16;
        let mut cur = inn.as_ref();
        let mut ok = false;
        while let AstExprKind::Cast {
            target: mt,
            expr: sub,
        } = &cur.kind
        {
            if mt.is_int_or_bool() && !mt.is_ptr() && mt.bit_width() >= ptr_bits {
                cur = sub;
                ok = true;
            } else {
                break;
            }
        }
        if ok && cur.ty.is_ptr() {
            if cur.ty == *target {
                *e = cur.clone();
            } else {
                *e = AstExpr::new(
                    AstExprKind::Cast {
                        target: target.clone(),
                        expr: Box::new(cur.clone()),
                    },
                    target.clone(),
                    origin,
                );
            }
        }
    }
    // 5. Rewrite `*(T *)((uintptr_t)base + off)` on `T *` / `U **` (e.g. `argv + 4` -> `argv[1]`)
    //    when `off == k * elem_size` and `*(T *)(...)` matches `elem_size`.
    if let AstExprKind::Unary {
        op: AstUnaryOp::Deref,
        arg,
    } = &e.kind
        && let AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs,
            rhs,
        } = &peel_casts(arg).kind
        && let Some(idx_e) =
            try_match_scaled_ptr_index(lhs, rhs, &e.ty, lval, env, ptr_bytes, origin)
    {
        *e = idx_e;
    }
}

fn strip_wide_casts_in_bitwise(e: &mut AstExpr, tb: u16, d: usize) {
    if d > 16 {
        return;
    }
    match &mut e.kind {
        AstExprKind::Binary {
            op: AstBinaryOp::BitOr | AstBinaryOp::BitAnd | AstBinaryOp::BitXor,
            lhs,
            rhs,
        } => {
            strip_wide_casts_in_bitwise(lhs, tb, d + 1);
            strip_wide_casts_in_bitwise(rhs, tb, d + 1);
        }
        AstExprKind::Cast { target, expr: inn }
            if target.is_int_or_bool()
                && !target.is_ptr()
                && target.bit_width() >= tb
                && inn.ty.is_int_or_bool()
                && !inn.ty.is_ptr()
                && inn.ty.bit_width() >= tb =>
        {
            let mut inner = (**inn).clone();
            strip_wide_casts_in_bitwise(&mut inner, tb, d + 1);
            *e = inner;
        }
        _ => {}
    }
}

fn try_match_scaled_ptr_index(
    lhs: &AstExpr,
    rhs: &AstExpr,
    deref_ty: &AstType,
    lval: LvalCtx,
    env: &FastMap<String, AstType>,
    ptr_bytes: u64,
    origin: Option<Address>,
) -> Option<AstExpr> {
    let deref_sz = u64::from(
        if deref_ty.is_ptr() {
            ptr_bytes as u16 * 8
        } else {
            deref_ty.bit_width()
        } / 8,
    );
    if !matches!(deref_sz, 2 | 4 | 8) {
        return None;
    }
    let ptr_bits = (ptr_bytes * 8) as u16;
    fn peel_non_narrow(mut e: &AstExpr, ptr_bits: u16) -> &AstExpr {
        while let AstExprKind::Cast { target, expr: inn } = &e.kind {
            let tw = if target.is_ptr() {
                ptr_bits
            } else {
                target.bit_width()
            };
            if tw >= ptr_bits {
                e = inn;
            } else {
                break;
            }
        }
        e
    }
    let check = |base_raw: &AstExpr, off_raw: &AstExpr| -> Option<AstExpr> {
        let b = peel_non_narrow(base_raw, ptr_bits);
        let bty = match &b.kind {
            AstExprKind::Var(n) => env.get(n).cloned().unwrap_or_else(|| b.ty.clone()),
            _ => b.ty.clone(),
        };
        if lval != LvalCtx::Rval && matches!(bty, AstType::Ptr { is_const: true, .. }) {
            return None;
        }
        let elem_ty = match &bty {
            AstType::Ptr { pointee, .. } | AstType::Array { elem: pointee, .. } => {
                pointee.as_ref().clone()
            }
            _ => return None,
        };
        let elem_sz = if elem_ty.is_ptr() {
            ptr_bytes
        } else if matches!(elem_ty, AstType::Int { .. } | AstType::Float { .. }) {
            u64::from(elem_ty.bit_width() / 8)
        } else {
            return None;
        };
        if elem_sz != deref_sz {
            return None;
        }
        // Only treat `base_raw + off` as a byte-offset expression when `base_raw` is either an
        // integer (`uintptr_t`), a byte pointer (`uint8_t *`), or matches `b`'s element type.
        if matches!(&base_raw.ty, AstType::Ptr { pointee, .. } if pointee.bit_width() != 8 && !pointee.is_ptr() && **pointee != elem_ty)
        {
            return None;
        }
        // Peel only non-narrowing casts on `off_raw` (preserving sign/width truncation) and reject
        // sub-pointer-width `Shl`/`Mul` scaling where wraparound (e.g. `0x4000_0000u32 << 2 == 0`)
        // would differ from C `b[i]` pointer arithmetic.
        let mut off_peeled = off_raw;
        while let AstExprKind::Cast { target, expr: inn } = &off_peeled.kind {
            if !target.is_int_or_bool() || target.is_ptr() || !inn.ty.is_int_or_bool() {
                break;
            }
            let (tb, ts) = match *target {
                AstType::Int { bits, signed } => (bits, signed),
                AstType::Unknown { bits } => (bits, false),
                AstType::Bool => (1, false),
                _ => break,
            };
            let (ib, is_) = match inn.ty {
                AstType::Int { bits, signed } => (bits, signed),
                AstType::Unknown { bits } => (bits, false),
                AstType::Bool => (1, false),
                _ => break,
            };
            if tb >= ib && ts == is_ && tb >= ptr_bits {
                off_peeled = inn;
            } else {
                break;
            }
        }
        let off_bits = off_peeled.ty.bit_width();
        let idx_expr = match &off_peeled.kind {
            AstExprKind::IntLit(k)
                if *k % u128::from(elem_sz) == 0
                    && *k <= 4096
                    && crate::display_struct_stores::is_nonneg_int_mask_within(off_peeled, 64) =>
            {
                AstExpr::int_lit(*k / u128::from(elem_sz), 64, false, origin)
            }
            AstExprKind::Binary {
                op: AstBinaryOp::Shl,
                lhs: il,
                rhs: ir,
            } if off_bits >= ptr_bits
                && matches!(ir.kind, AstExprKind::IntLit(s) if s <= 3 && (1u64 << s) == elem_sz) =>
            {
                (**il).clone()
            }
            AstExprKind::Binary {
                op: AstBinaryOp::Mul,
                lhs: il,
                rhs: ir,
            } if off_bits >= ptr_bits => {
                if matches!(ir.kind, AstExprKind::IntLit(m) if m == u128::from(elem_sz)) {
                    (**il).clone()
                } else if matches!(il.kind, AstExprKind::IntLit(m) if m == u128::from(elem_sz)) {
                    (**ir).clone()
                } else {
                    return None;
                }
            }
            _ => return None,
        };
        let idx = AstExpr::new(
            AstExprKind::Index {
                base: Box::new(b.clone()),
                index: Box::new(idx_expr),
            },
            elem_ty.clone(),
            origin,
        );
        if elem_ty == *deref_ty {
            Some(idx)
        } else if lval == LvalCtx::AssignLhs {
            // Never wrap an assignment LHS in a cast (`(uint32_t)prev[1] = ...` is invalid in
            // both C11 and Rust); same-width integer stores convert on assignment directly.
            let same_w_int = matches!(
                (&elem_ty, deref_ty),
                (AstType::Int { bits: a, .. }, AstType::Int { bits: b, .. }) if a == b
            );
            same_w_int.then_some(idx)
        } else if lval == LvalCtx::AddrOf {
            None
        } else {
            Some(AstExpr::new(
                AstExprKind::Cast {
                    target: deref_ty.clone(),
                    expr: Box::new(idx),
                },
                deref_ty.clone(),
                origin,
            ))
        }
    };
    check(lhs, rhs).or_else(|| check(rhs, lhs))
}

/// Retype `unsigned __int128 *` (16-byte SSE init cursor) locals to `T *` when every dereference
/// is `*(T *)v` (2/4/8-byte scalar) and every reassignment is `v = (u128 *)((uintptr_t)v + sz)`
/// or from a compatible pointer (e.g. `case_23` `var_7`).
pub(crate) fn retype_uniform_scalar_ptrs(func: &mut AstFunc, _ptr_bytes: u64) {
    let mut cands: FastMap<String, Option<AstType>> = new_fast_map();
    let collect_decl = |v: &crate::ast::AstVar, cands: &mut FastMap<String, Option<AstType>>| {
        if let AstType::Ptr { pointee, .. } = &v.ty
            && pointee.bit_width() == 128
        {
            cands.insert(v.name.clone(), None);
        }
    };
    for v in &func.locals {
        collect_decl(v, &mut cands);
    }
    fn scan_decls(stmts: &[AstStmt], cands: &mut FastMap<String, Option<AstType>>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        for s in stmts {
            match &s.kind {
                AstStmtKind::VarDecl { var, .. } => {
                    if let AstType::Ptr { pointee, .. } = &var.ty
                        && pointee.bit_width() == 128
                    {
                        cands.insert(var.name.clone(), None);
                    }
                }
                AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    scan_decls(then_body, cands, d + 1);
                    if let Some(eb) = else_body {
                        scan_decls(eb, cands, d + 1);
                    }
                }
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::For { body, .. }
                | AstStmtKind::Block(body) => scan_decls(body, cands, d + 1),
                AstStmtKind::Switch { arms, default, .. } => {
                    for a in arms {
                        scan_decls(&a.body, cands, d + 1);
                    }
                    if let Some(df) = default {
                        scan_decls(df, cands, d + 1);
                    }
                }
                _ => {}
            }
        }
    }
    scan_decls(&func.body, &mut cands, 0);
    if cands.is_empty() {
        return;
    }
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let mut bad: FastSet<String> = addr_taken;
    let mut step_or: FastMap<String, u128> = new_fast_map();
    crate::display_refine::walk_stmt_exprs(&func.body, 0, &mut |e| {
        scan_u128_uses(e, &mut cands, &mut bad, &mut step_or, 0);
    });
    let retype: FastMap<String, AstType> = cands
        .into_iter()
        .filter_map(|(k, v)| {
            if bad.contains(&k) {
                return None;
            }
            let t = v?;
            let sz = u128::from(t.bit_width().max(8) / 8);
            if let Some(&mask) = step_or.get(&k)
                && (mask & (sz - 1)) != 0
            {
                return None;
            }
            Some((k, t))
        })
        .collect();
    if retype.is_empty() {
        return;
    }
    for v in &mut func.locals {
        if let Some(t) = retype.get(&v.name) {
            v.ty = AstType::ptr(t.clone());
        }
    }
    fn rewrite(stmts: &mut [AstStmt], retype: &FastMap<String, AstType>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        for s in stmts {
            match &mut s.kind {
                AstStmtKind::VarDecl { var, init } => {
                    if let Some(t) = retype.get(&var.name) {
                        var.ty = AstType::ptr(t.clone());
                    }
                    if let Some(e) = init {
                        rw_e(e, retype, 0);
                    }
                }
                AstStmtKind::Assign { lhs, rhs } => {
                    rw_e(lhs, retype, 0);
                    rw_e(rhs, retype, 0);
                }
                AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => rw_e(e, retype, 0),
                AstStmtKind::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    rw_e(cond, retype, 0);
                    rewrite(then_body, retype, d + 1);
                    if let Some(eb) = else_body {
                        rewrite(eb, retype, d + 1);
                    }
                }
                AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                    rw_e(cond, retype, 0);
                    rewrite(body, retype, d + 1);
                }
                AstStmtKind::For {
                    init,
                    cond,
                    step,
                    body,
                } => {
                    if let Some(i) = init {
                        rewrite(core::slice::from_mut(i), retype, d + 1);
                    }
                    if let Some(c) = cond {
                        rw_e(c, retype, 0);
                    }
                    if let Some(st) = step {
                        rewrite(core::slice::from_mut(st), retype, d + 1);
                    }
                    rewrite(body, retype, d + 1);
                }
                AstStmtKind::Block(body) => {
                    rewrite(body, retype, d + 1);
                }
                AstStmtKind::Switch { arms, default, .. } => {
                    for a in arms {
                        rewrite(&mut a.body, retype, d + 1);
                    }
                    if let Some(df) = default {
                        rewrite(df, retype, d + 1);
                    }
                }
                _ => {}
            }
        }
    }
    fn rw_e(e: &mut AstExpr, retype: &FastMap<String, AstType>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        let origin = e.origin_addr;
        // Rewrite `(u128 *)((uintptr_t)v + k)` -> `v + k` (keeping byte offset `k`, since
        // `scaled_int_ptr_offset` divides by `sizeof(T)` at emission time) only when `target` is
        // `u128 *` or already `Ptr(t)` (never dropping a mismatched outer cast like `uint8_t *`).
        if let AstExprKind::Cast { target, expr: inn } = &e.kind
            && let AstExprKind::Binary {
                op: op @ (AstBinaryOp::Add | AstBinaryOp::Sub),
                lhs,
                rhs,
            } = &peel_casts(inn).kind
            && let AstExprKind::Var(n) = &peel_casts(lhs).kind
            && let Some(t) = retype.get(n)
            && matches!(target, AstType::Ptr { pointee, .. } if pointee.bit_width() == 128 || pointee.as_ref() == t)
            && let AstExprKind::IntLit(k) = rhs.kind
            && t.bit_width() >= 8
            && k % u128::from(t.bit_width() / 8) == 0
        {
            let pty = AstType::ptr(t.clone());
            *e = AstExpr::new(
                AstExprKind::Binary {
                    op: *op,
                    lhs: Box::new(AstExpr::var(n.clone(), pty.clone(), origin)),
                    rhs: Box::new(AstExpr::int_lit(k, 64, false, origin)),
                },
                pty,
                origin,
            );
            return;
        }
        if let AstExprKind::Binary {
            op: op @ (AstBinaryOp::Add | AstBinaryOp::Sub),
            lhs,
            rhs,
        } = &e.kind
            && let AstExprKind::Var(n) = &lhs.kind
            && let Some(t) = retype.get(n)
            && matches!(rhs.kind, AstExprKind::IntLit(_))
            && matches!(&e.ty, AstType::Ptr { pointee, .. } if pointee.bit_width() == 128 || pointee.as_ref() == t)
        {
            let pty = AstType::ptr(t.clone());
            *e = AstExpr::new(
                AstExprKind::Binary {
                    op: *op,
                    lhs: Box::new(AstExpr::var(n.clone(), pty.clone(), origin)),
                    rhs: rhs.clone(),
                },
                pty,
                origin,
            );
            return;
        }
        if let AstExprKind::Var(n) = &e.kind
            && let Some(t) = retype.get(n)
        {
            e.ty = AstType::ptr(t.clone());
            return;
        }
        for_each_child_expr_mut(e, &mut |c| rw_e(c, retype, d + 1));
        if let AstExprKind::Cast { target, expr: inn } = &e.kind
            && *target == inn.ty
            && target.is_ptr()
        {
            *e = (**inn).clone();
        }
    }
    rewrite(&mut func.body, &retype, 0);
}

fn scan_u128_uses(
    e: &AstExpr,
    cands: &mut FastMap<String, Option<AstType>>,
    bad: &mut FastSet<String>,
    step_or: &mut FastMap<String, u128>,
    d: usize,
) {
    if d > MAX_AST_DEPTH {
        return;
    }
    if let AstExprKind::Unary {
        op: AstUnaryOp::Deref,
        arg,
    } = &e.kind
        && let AstExprKind::Var(n) = &peel_casts(arg).kind
        && cands.contains_key(n)
    {
        if matches!(e.ty.bit_width(), 16 | 32 | 64) && e.ty.is_int_or_bool() {
            match cands.get(n).cloned().flatten() {
                None => {
                    cands.insert(n.clone(), Some(e.ty.clone()));
                }
                Some(prev) if prev == e.ty => {}
                Some(_) => {
                    bad.insert(n.clone());
                }
            }
        } else {
            bad.insert(n.clone());
        }
        return;
    }
    if let AstExprKind::Index { base, index } = &e.kind
        && let AstExprKind::Var(n) = &peel_casts(base).kind
        && cands.contains_key(n)
    {
        bad.insert(n.clone());
        scan_u128_uses(index, cands, bad, step_or, d + 1);
        return;
    }
    if let AstExprKind::Binary {
        op: AstBinaryOp::Add | AstBinaryOp::Sub,
        lhs,
        rhs,
    } = &e.kind
    {
        // Permit `v +/- k` when `k` is a small power-of-two-multiple byte-offset literal; the
        // accumulated OR mask is checked against `sizeof(T)` once the deref type is settled.
        let mut lhs_bad = false;
        if let AstExprKind::Var(n) = &lhs.kind
            && cands.contains_key(n)
            && lhs.ty.is_ptr()
        {
            if let AstExprKind::IntLit(k) = rhs.kind
                && matches!(k, 2 | 4 | 8 | 16)
            {
                *step_or.entry(n.clone()).or_insert(0) |= k;
            } else {
                lhs_bad = true;
            }
        }
        let rhs_bad =
            matches!(&rhs.kind, AstExprKind::Var(n) if cands.contains_key(n) && rhs.ty.is_ptr());
        if lhs_bad || rhs_bad {
            if let AstExprKind::Var(n) = &lhs.kind
                && lhs_bad
            {
                bad.insert(n.clone());
            }
            if let AstExprKind::Var(n) = &rhs.kind
                && rhs_bad
            {
                bad.insert(n.clone());
            }
            scan_u128_uses(lhs, cands, bad, step_or, d + 1);
            scan_u128_uses(rhs, cands, bad, step_or, d + 1);
            return;
        }
    }
    crate::display_refine::for_each_child_expr(e, &mut |c| {
        scan_u128_uses(c, cands, bad, step_or, d + 1)
    });
}

fn sf_add_offset(e: &AstExpr) -> Option<u64> {
    let AstExprKind::Binary {
        op: AstBinaryOp::Add,
        lhs,
        rhs,
    } = &peel_casts(e).kind
    else {
        return None;
    };
    if matches!(&peel_casts(lhs).kind, AstExprKind::Var(n) if n == "stack_frame")
        && let AstExprKind::IntLit(k) = rhs.kind
        && k <= u128::from(u64::MAX)
    {
        return Some(k as u64);
    }
    None
}

/// Forward adjacent single-slot spilled function-pointer calls:
/// `slot = (u32 *)(stack_frame + k); *slot = (u32)&memcpy; tmp = *slot; ((...)tmp)(a, b, c, d);`
/// into `memcpy(a, b, c);` when `memcpy` is a known fixed-arity prototype and no intervening call
/// or aliasing store occurs between the store and load.
pub(crate) fn forward_spilled_fn_ptr_calls(func: &mut AstFunc, view: &ProgramView, ptr_bytes: u64) {
    let mut fn_slots: FastMap<u64, SpilledFn> = new_fast_map();
    let mut sf_vars: FastMap<String, u64> = new_fast_map();
    fn rec(
        stmts: &mut [AstStmt],
        view: &ProgramView,
        ptr_bytes: u64,
        sf_vars: &mut FastMap<String, u64>,
        fn_slots: &mut FastMap<u64, SpilledFn>,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        let ptr_bits = (ptr_bytes * 8) as u16;
        let mut fn_vars: FastMap<String, SpilledFn> = new_fast_map();
        for s in stmts.iter_mut() {
            match &mut s.kind {
                AstStmtKind::Assign { lhs, rhs } => {
                    rewrite_spilled_call_in_expr(rhs, &fn_vars, 0);
                    if let AstExprKind::Unary {
                        op: AstUnaryOp::Deref,
                        arg,
                    } = &lhs.kind
                    {
                        let slot_off = match &peel_casts(arg).kind {
                            AstExprKind::Var(sn) => sf_vars.get(sn).copied(),
                            _ => sf_add_offset(arg),
                        };
                        if let Some(off) = slot_off {
                            let w_bytes = u64::from(lhs.ty.bit_width().max(8) / 8);
                            // Invalidate any overlapping `[off, off + w_bytes)` slot entry.
                            fn_slots.retain(|&k, _| {
                                k.saturating_add(ptr_bytes) <= off
                                    || off.saturating_add(w_bytes) <= k
                            });
                            if lhs.ty.bit_width() == ptr_bits
                                && let AstExprKind::Unary {
                                    op: AstUnaryOp::AddrOf,
                                    arg: g,
                                } = &peel_casts(rhs).kind
                                && let AstExprKind::Global { name, addr } = &g.kind
                                && let Some(arity) = known_fixed_arity(view, name, ptr_bytes)
                            {
                                fn_slots.insert(
                                    off,
                                    SpilledFn {
                                        name: name.clone(),
                                        addr: *addr,
                                        arity,
                                    },
                                );
                            }
                        } else {
                            fn_slots.clear();
                        }
                    } else if let AstExprKind::Var(vn) = &lhs.kind {
                        sf_vars.remove(vn);
                        if let Some(off) = sf_add_offset(rhs) {
                            sf_vars.insert(vn.clone(), off);
                        }
                        let deref_e = peel_casts(rhs);
                        if deref_e.ty.bit_width() == ptr_bits
                            && let AstExprKind::Unary {
                                op: AstUnaryOp::Deref,
                                arg,
                            } = &deref_e.kind
                            && let AstExprKind::Var(slot_n) = &peel_casts(arg).kind
                            && let Some(&off) = sf_vars.get(slot_n)
                            && let Some(info) = fn_slots.get(&off)
                        {
                            fn_vars.insert(vn.clone(), info.clone());
                        } else {
                            fn_vars.remove(vn);
                        }
                    } else {
                        // Index/Member writes (e.g. `stack_frame[k] = 0`) may alias a slot.
                        fn_slots.clear();
                    }
                    if expr_has_call(lhs, 0) || expr_has_call(rhs, 0) {
                        fn_slots.clear();
                    }
                }
                AstStmtKind::VarDecl { var, init: Some(e) } => {
                    rewrite_spilled_call_in_expr(e, &fn_vars, 0);
                    if let Some(off) = sf_add_offset(e) {
                        sf_vars.insert(var.name.clone(), off);
                    }
                    let deref_e = peel_casts(e);
                    if deref_e.ty.bit_width() == ptr_bits
                        && let AstExprKind::Unary {
                            op: AstUnaryOp::Deref,
                            arg,
                        } = &deref_e.kind
                        && let AstExprKind::Var(slot_n) = &peel_casts(arg).kind
                        && let Some(&off) = sf_vars.get(slot_n)
                        && let Some(info) = fn_slots.get(&off)
                    {
                        fn_vars.insert(var.name.clone(), info.clone());
                    }
                    if expr_has_call(e, 0) {
                        fn_slots.clear();
                    }
                }
                AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                    rewrite_spilled_call_in_expr(e, &fn_vars, 0);
                    if expr_has_call(e, 0) {
                        fn_slots.clear();
                    }
                }
                AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    let mut tsf = sf_vars.clone();
                    let mut ts = fn_slots.clone();
                    rec(then_body, view, ptr_bytes, &mut tsf, &mut ts, d + 1);
                    if let Some(eb) = else_body {
                        let mut esf = sf_vars.clone();
                        let mut es = fn_slots.clone();
                        rec(eb, view, ptr_bytes, &mut esf, &mut es, d + 1);
                    }
                    fn_slots.clear();
                    fn_vars.clear();
                    sf_vars.clear();
                }
                AstStmtKind::While { .. }
                | AstStmtKind::DoWhile { .. }
                | AstStmtKind::For { .. }
                | AstStmtKind::Switch { .. }
                | AstStmtKind::Label(_) => {
                    fn_slots.clear();
                    fn_vars.clear();
                    sf_vars.clear();
                }
                AstStmtKind::Block(b) => rec(b, view, ptr_bytes, sf_vars, fn_slots, d + 1),
                _ => {}
            }
        }
    }
    rec(
        &mut func.body,
        view,
        ptr_bytes,
        &mut sf_vars,
        &mut fn_slots,
        0,
    );
}

fn known_fixed_arity(view: &ProgramView, name: &str, _ptr_bytes: u64) -> Option<usize> {
    if let Some(f) = view.functions().find(|f| f.name == name)
        && let Some(sid) = f.signature
        && let Some(TypeDef::FuncProto {
            params, variadic, ..
        }) = view.get_type(sid)
        && !variadic
    {
        return Some(params.len());
    }
    match name {
        "memcpy" | "memmove" | "memset" | "memcmp" | "strncpy" | "strncmp" => Some(3),
        "strcpy" | "strcmp" | "strcat" | "strchr" | "strstr" => Some(2),
        "strlen" | "puts" | "free" | "malloc" | "atoi" => Some(1),
        _ => None,
    }
}

pub(crate) fn expr_has_call(e: &AstExpr, d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return true;
    }
    if matches!(e.kind, AstExprKind::Call { .. }) {
        return true;
    }
    let mut hit = false;
    crate::display_refine::for_each_child_expr(e, &mut |c| {
        if !hit && expr_has_call(c, d + 1) {
            hit = true;
        }
    });
    hit
}

fn rewrite_spilled_call_in_expr(e: &mut AstExpr, fn_vars: &FastMap<String, SpilledFn>, d: usize) {
    if d > MAX_AST_DEPTH || fn_vars.is_empty() {
        return;
    }
    if let AstExprKind::Call {
        callee,
        args,
        target_addr,
    } = &mut e.kind
        && let AstExprKind::Var(vn) = &peel_casts(callee).kind
        && let Some(SpilledFn {
            name: fname,
            addr: faddr,
            arity,
        }) = fn_vars.get(vn)
        && args.len() >= *arity
    {
        let origin = callee.origin_addr;
        **callee = AstExpr::new(
            AstExprKind::Global {
                name: fname.clone(),
                addr: *faddr,
            },
            AstType::Void,
            origin,
        );
        *target_addr = Some(*faddr);
        args.truncate(*arity);
    }
    for_each_child_expr_mut(e, &mut |c| rewrite_spilled_call_in_expr(c, fn_vars, d + 1));
}
