// SPDX-License-Identifier: MIT OR Apache-2.0
//! Type-rewrite application and definition simplification helpers for [`super`].

use std::collections::BTreeMap;

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstType, AstUnaryOp, AstVar};
use crate::print_rs::{PrintRsOptions, is_rs_int, is_rs_ptr, is_rs_usize, rs_int_bits_signed};
use crate::print_rs_expr::rs_types_same;
use crate::rust_goto_lower::RsStmt;

use super::{MAX_RETYPE_DEPTH, MAX_SMALL_SIGNED_STEP};

fn rewrite_var_ty_expr(
    e: &mut AstExpr,
    name: &str,
    new_ty: &AstType,
    ptr_bits: u16,
    d: usize,
) -> bool {
    if d > MAX_RETYPE_DEPTH {
        return false;
    }
    if matches!(&e.kind, AstExprKind::Var(n) if n == name) {
        e.ty = new_ty.clone();
        return true;
    }
    let pb_opt = matches!(ptr_bits, 32 | 64).then_some(ptr_bits);
    let is_u_pb_lit = |x: &AstExpr, pb: u16| {
        x.ty == AstType::uint(pb)
            && matches!(x.kind, AstExprKind::IntLit(k) if k <= gndli_ir::bit_mask(pb))
    };
    // Retype literal peers in `v == lit` / `v != lit` / `v +/- lit` / `v & mask` to `new_ty`
    // when compatible so `common_bin_ty` and `eval_urange_in` stay aligned with `new_ty`.
    if let AstExprKind::Binary { op, lhs, rhs } = &mut e.kind {
        let l_is = matches!(&lhs.kind, AstExprKind::Var(n) if n == name);
        let r_is = matches!(&rhs.kind, AstExprKind::Var(n) if n == name);
        if is_rs_usize(new_ty) {
            if let Some(pb) = pb_opt {
                let u_pb = AstType::uint(pb);
                if matches!(op, AstBinaryOp::Add | AstBinaryOp::Sub | AstBinaryOp::Mul)
                    && l_is
                    && e.ty == u_pb
                    && is_u_pb_lit(rhs, pb)
                {
                    rhs.ty = new_ty.clone();
                    e.ty = new_ty.clone();
                } else if matches!(
                    op,
                    AstBinaryOp::Eq
                        | AstBinaryOp::Ne
                        | AstBinaryOp::Lt
                        | AstBinaryOp::Le
                        | AstBinaryOp::Gt
                        | AstBinaryOp::Ge
                ) {
                    if l_is && is_u_pb_lit(rhs, pb) {
                        rhs.ty = new_ty.clone();
                    } else if r_is && is_u_pb_lit(lhs, pb) {
                        lhs.ty = new_ty.clone();
                    }
                }
            }
        } else if is_rs_int(new_ty) {
            let (nb, ns) = rs_int_bits_signed(new_ty);
            if matches!(op, AstBinaryOp::Eq | AstBinaryOp::Ne) {
                if l_is && matches!(rhs.kind, AstExprKind::IntLit(_)) {
                    rhs.ty = new_ty.clone();
                } else if r_is && matches!(lhs.kind, AstExprKind::IntLit(_)) {
                    lhs.ty = new_ty.clone();
                }
            } else if *op == AstBinaryOp::BitAnd
                && l_is
                && !ns
                && matches!(rhs.kind, AstExprKind::IntLit(m) if m <= gndli_ir::bit_mask(nb))
                && (rs_int_bits_signed(&e.ty).0 > nb || rs_int_bits_signed(&rhs.ty).0 > nb)
            {
                rhs.ty = new_ty.clone();
                e.ty = new_ty.clone();
            } else if *op == AstBinaryOp::Shr
                && l_is
                && !ns
                && matches!(rhs.kind, AstExprKind::IntLit(k) if k < u128::from(nb))
                && rs_int_bits_signed(&e.ty).0 > nb
            {
                e.ty = new_ty.clone();
            } else if matches!(op, AstBinaryOp::Add | AstBinaryOp::Sub)
                && l_is
                && ns
                && rs_int_bits_signed(&e.ty).0 == nb
            {
                if matches!(rhs.kind, AstExprKind::IntLit(k) if k <= MAX_SMALL_SIGNED_STEP) {
                    rhs.ty = new_ty.clone();
                    e.ty = new_ty.clone();
                } else if let AstExprKind::Cast { target, expr: inn } = &mut rhs.kind
                    && inn.ty == AstType::Bool
                {
                    *target = new_ty.clone();
                    rhs.ty = new_ty.clone();
                    e.ty = new_ty.clone();
                }
            }
        }
    }
    let mut touched = false;
    crate::display_refine::for_each_child_expr_mut(e, &mut |c| {
        touched |= rewrite_var_ty_expr(c, name, new_ty, ptr_bits, d + 1);
    });
    if touched
        && is_rs_usize(new_ty)
        && let Some(pb) = pb_opt
        && e.ty == AstType::uint(pb)
    {
        match &mut e.kind {
            AstExprKind::Binary { op, lhs, rhs } if !op.is_boolean() => {
                let lu = is_rs_usize(&lhs.ty);
                let ru = is_rs_usize(&rhs.ty);
                let is_shift = matches!(op, AstBinaryOp::Shl | AstBinaryOp::Shr);
                let ok = if is_shift {
                    lu && matches!(rhs.kind, AstExprKind::IntLit(k) if k < u128::from(pb))
                } else {
                    (lu && ru) || (lu && is_u_pb_lit(rhs, pb)) || (ru && is_u_pb_lit(lhs, pb))
                };
                if ok {
                    e.ty = new_ty.clone();
                }
            }
            AstExprKind::Ternary {
                then_expr,
                else_expr,
                ..
            } => {
                if is_rs_usize(&then_expr.ty) && is_u_pb_lit(else_expr, pb) {
                    else_expr.ty = new_ty.clone();
                    e.ty = new_ty.clone();
                } else if is_rs_usize(&else_expr.ty) && is_u_pb_lit(then_expr, pb) {
                    then_expr.ty = new_ty.clone();
                    e.ty = new_ty.clone();
                } else if is_rs_usize(&then_expr.ty) && is_rs_usize(&else_expr.ty) {
                    e.ty = new_ty.clone();
                }
            }
            _ => {}
        }
    }
    touched
}

#[derive(Clone, Copy, Default)]
pub(super) struct RetypeFlags {
    pub(super) drop_self_mask: bool,
    pub(super) peel_narrow_cast: bool,
    pub(super) preserve_trunc_bits: Option<u16>,
}

pub(super) fn apply_retype(
    name: &str,
    new_ty: &AstType,
    hoisted: &mut [AstVar],
    stmts: &mut Vec<RsStmt>,
    env: &mut BTreeMap<String, AstType>,
    opts: &PrintRsOptions,
    flags: RetypeFlags,
) {
    for l in hoisted.iter_mut() {
        if l.name == name {
            l.ty = new_ty.clone();
        }
    }
    env.insert(name.to_string(), new_ty.clone());
    let spec = ApplySpec {
        name,
        new_ty,
        env,
        opts,
        flags,
    };
    apply_retype_stmts(stmts, &spec, 0);
}

struct ApplySpec<'a> {
    name: &'a str,
    new_ty: &'a AstType,
    env: &'a BTreeMap<String, AstType>,
    opts: &'a PrintRsOptions,
    flags: RetypeFlags,
}

const MAX_TY_DEPTH: usize = 32;

pub(super) fn ty_of_with(
    e: &AstExpr,
    env: &BTreeMap<String, AstType>,
    opts: &PrintRsOptions,
) -> AstType {
    ty_of_rec(e, env, opts, 0)
}

fn ty_of_rec(
    e: &AstExpr,
    env: &BTreeMap<String, AstType>,
    opts: &PrintRsOptions,
    d: usize,
) -> AstType {
    if d > MAX_TY_DEPTH {
        return e.ty.clone();
    }
    match &e.kind {
        AstExprKind::Var(n) => env.get(n).cloned().unwrap_or_else(|| e.ty.clone()),
        AstExprKind::Cast { target, .. } => target.clone(),
        AstExprKind::BoolLit(_) => AstType::Bool,
        AstExprKind::Call { callee, .. } => {
            if let AstExprKind::Global { name, .. } = &callee.kind
                && let Some((rt, _, _)) = opts.fn_sigs.get(name)
            {
                return rt.clone();
            }
            e.ty.clone()
        }
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg,
        } => match ty_of_rec(arg, env, opts, d + 1) {
            AstType::Ptr { pointee, .. } | AstType::Array { elem: pointee, .. } => *pointee,
            _ => e.ty.clone(),
        },
        AstExprKind::Index { base, .. } => match ty_of_rec(base, env, opts, d + 1) {
            AstType::Ptr { pointee, .. } | AstType::Array { elem: pointee, .. } => *pointee,
            _ => e.ty.clone(),
        },
        _ => e.ty.clone(),
    }
}

pub(super) fn is_self_mask_rhs(rhs: &AstExpr, name: &str, new_bits: u16) -> bool {
    let mut cur = rhs;
    for _ in 0..3 {
        match &cur.kind {
            AstExprKind::Cast { target, expr: inn }
                if is_rs_int(target) && rs_int_bits_signed(target).0 >= new_bits =>
            {
                cur = inn;
            }
            _ => break,
        }
    }
    if matches!(&cur.kind, AstExprKind::Var(n) if n == name) {
        return true;
    }
    matches!(&cur.kind, AstExprKind::Binary { op: AstBinaryOp::BitAnd, lhs, rhs: rr }
        if matches!(&lhs.kind, AstExprKind::Var(n) if n == name)
            && matches!(rr.kind, AstExprKind::IntLit(m) if m == gndli_ir::bit_mask(new_bits)))
}

fn apply_retype_stmts(stmts: &mut Vec<RsStmt>, sp: &ApplySpec<'_>, d: usize) {
    if d > MAX_RETYPE_DEPTH {
        return;
    }
    let name = sp.name;
    let new_ty = sp.new_ty;
    let nb = rs_int_bits_signed(new_ty).0;
    if sp.flags.drop_self_mask {
        stmts.retain(|s| {
            !matches!(s, RsStmt::Assign { lhs, rhs }
                if matches!(&lhs.kind, AstExprKind::Var(n) if n == name)
                    && is_self_mask_rhs(rhs, name, nb))
        });
    }
    let pb = sp.opts.ptr_bits;
    for s in stmts.iter_mut() {
        match s {
            RsStmt::Expr(e) | RsStmt::Return(Some(e)) => {
                let _touched = rewrite_var_ty_expr(e, name, new_ty, pb, 0);
            }
            RsStmt::Assign { lhs, rhs } => {
                let _touched = rewrite_var_ty_expr(lhs, name, new_ty, pb, 0);
                let _touched = rewrite_var_ty_expr(rhs, name, new_ty, pb, 0);
                if matches!(&lhs.kind, AstExprKind::Var(n) if n == name) {
                    simplify_retyped_def(rhs, sp);
                }
            }
            RsStmt::VarDecl { var, init } => {
                if var.name == name {
                    var.ty = new_ty.clone();
                }
                if let Some(e) = init {
                    let _touched = rewrite_var_ty_expr(e, name, new_ty, pb, 0);
                    if var.name == name {
                        simplify_retyped_def(e, sp);
                    }
                }
            }
            RsStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let _touched = rewrite_var_ty_expr(cond, name, new_ty, pb, 0);
                apply_retype_stmts(then_body, sp, d + 1);
                if let Some(eb) = else_body {
                    apply_retype_stmts(eb, sp, d + 1);
                }
            }
            RsStmt::While { cond, body } | RsStmt::DoWhile { body, cond } => {
                let _touched = rewrite_var_ty_expr(cond, name, new_ty, pb, 0);
                apply_retype_stmts(body, sp, d + 1);
            }
            RsStmt::ForRange {
                var,
                start,
                end,
                body,
                ..
            } => {
                if var.name == name {
                    var.ty = new_ty.clone();
                }
                let _touched = rewrite_var_ty_expr(start, name, new_ty, pb, 0);
                let _touched = rewrite_var_ty_expr(end, name, new_ty, pb, 0);
                apply_retype_stmts(body, sp, d + 1);
            }
            RsStmt::Block(b)
            | RsStmt::LabeledBlock { body: b, .. }
            | RsStmt::LabeledLoop { body: b, .. } => {
                apply_retype_stmts(b, sp, d + 1);
            }
            RsStmt::Switch {
                selector,
                arms,
                default,
            } => {
                let _touched = rewrite_var_ty_expr(selector, name, new_ty, pb, 0);
                for (_, b) in arms.iter_mut() {
                    apply_retype_stmts(b, sp, d + 1);
                }
                if let Some(df) = default {
                    apply_retype_stmts(df, sp, d + 1);
                }
            }
            _ => {}
        }
    }
}

fn simplify_retyped_def(rhs: &mut AstExpr, sp: &ApplySpec<'_>) {
    let new_ty = sp.new_ty;
    let flags = sp.flags;
    if is_rs_usize(new_ty)
        && matches!(sp.opts.ptr_bits, 32 | 64)
        && rhs.ty == AstType::uint(sp.opts.ptr_bits)
        && matches!(rhs.kind, AstExprKind::IntLit(k) if k <= gndli_ir::bit_mask(sp.opts.ptr_bits))
    {
        rhs.ty = new_ty.clone();
    }
    // `*(p_iN.cast::<uN>())` assigned to `iN` -> `*p_iN` (ONLY when cast pointee has exact same
    // integer bit width as `new_ty`, so a 1-byte load is never widened to a 4-byte load!).
    if is_rs_int(new_ty)
        && !is_rs_ptr(new_ty)
        && !is_rs_usize(new_ty)
        && let AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg,
        } = &rhs.kind
        && let AstExprKind::Cast { target, expr: inn } = &arg.kind
        && let AstType::Ptr { pointee: tp, .. } = target
        && is_rs_int(tp)
        && !is_rs_ptr(tp)
        && !is_rs_usize(tp)
        && rs_int_bits_signed(tp).0 == rs_int_bits_signed(new_ty).0
        && let AstType::Ptr { pointee, .. } = ty_of_with(inn, sp.env, sp.opts)
        && rs_types_same(&pointee, new_ty)
    {
        let origin = rhs.origin_addr;
        *rhs = AstExpr::new(
            AstExprKind::Unary {
                op: AstUnaryOp::Deref,
                arg: inn.clone(),
            },
            new_ty.clone(),
            origin,
        );
    }
    // Peel `Cast(uK, e_uM)` ONLY when caller proved `e_uM` already fits in `uK`.
    if flags.peel_narrow_cast
        && let AstExprKind::Cast { target, expr: inn } = &rhs.kind
        && is_rs_int(target)
        && !is_rs_ptr(target)
        && is_rs_int(new_ty)
        && !is_rs_usize(new_ty)
        && rs_types_same(&ty_of_with(inn, sp.env, sp.opts), new_ty)
        && rs_int_bits_signed(target).0 < rs_int_bits_signed(new_ty).0
        && !rs_int_bits_signed(target).1
        && !rs_int_bits_signed(new_ty).1
    {
        *rhs = (**inn).clone();
    } else if let Some(tb) = flags.preserve_trunc_bits {
        // When widening `v: uK -> uM` without a mask proof, keep the implicit `uK` truncation if
        // `rhs` (resolved via `env`/`fn_sigs`) is wider than `uK` or signed.
        let rt = ty_of_with(rhs, sp.env, sp.opts);
        let (rb, rs) = rs_int_bits_signed(&rt);
        if (!is_rs_int(&rt) || is_rs_ptr(&rt) || rb > tb || rs)
            && !matches!(&rhs.kind, AstExprKind::Cast { target, .. }
                if is_rs_int(target) && !is_rs_ptr(target) && rs_int_bits_signed(target) == (tb, false))
        {
            let trunc_ty = AstType::uint(tb);
            let origin = rhs.origin_addr;
            let old = core::mem::replace(rhs, AstExpr::bool_lit(false, origin));
            *rhs = AstExpr::new(
                AstExprKind::Cast {
                    target: trunc_ty.clone(),
                    expr: Box::new(old),
                },
                trunc_ty,
                origin,
            );
        }
    }
    // `(v_iN as uN) +/- k` assigned to `iN` -> `v_iN +/- k` (ONLY when cast target has exact width `N`).
    if let AstType::Int { signed: true, .. } = new_ty
        && let AstExprKind::Binary {
            op: AstBinaryOp::Add | AstBinaryOp::Sub,
            lhs,
            rhs: rr,
        } = &mut rhs.kind
        && matches!(rr.kind, AstExprKind::IntLit(k) if k <= MAX_SMALL_SIGNED_STEP)
        && rs_int_bits_signed(&rhs.ty).0 == rs_int_bits_signed(new_ty).0
    {
        let nw = rs_int_bits_signed(new_ty).0;
        if let AstExprKind::Cast { target, expr: inn } = &lhs.kind
            && is_rs_int(target)
            && !is_rs_ptr(target)
            && !is_rs_usize(target)
            && rs_int_bits_signed(target).0 == nw
            && rs_types_same(&ty_of_with(inn, sp.env, sp.opts), new_ty)
        {
            **lhs = (**inn).clone();
            rr.ty = new_ty.clone();
            rhs.ty = new_ty.clone();
        } else if rs_types_same(&ty_of_with(lhs, sp.env, sp.opts), new_ty) {
            rr.ty = new_ty.clone();
            rhs.ty = new_ty.clone();
        }
    }
}
