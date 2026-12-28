// SPDX-License-Identifier: MIT OR Apache-2.0
//! Readable-mode boolean-flag (`uN -> bool`) and `usize`-seeded connected-group local retyping
//! passes for [`super`].

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstType, AstUnaryOp, AstVar};
use crate::display_refine::for_each_child_expr;
use crate::print_rs::{
    PrintRsOptions, is_rs_int, is_rs_ptr, is_rs_usize, rs_int_bits_signed, rs_usize_ty,
};
use crate::print_rs_expr::rs_types_same;
use crate::rust_goto_lower::RsStmt;

use super::MAX_RETYPE_DEPTH;
use super::apply::{RetypeFlags, apply_retype, ty_of_with};
use super::const_ptr::peel_ptr_casts;

const MAX_USIZE_GROUP_ITERS: usize = 16;
const MAX_CAST_PEEL: usize = 6;
const MAX_SMALL_MUL: u128 = 64;

// ---------------------------------------------------------------------------
// 2. Boolean-flag integer local -> `bool`
// ---------------------------------------------------------------------------

/// Promote eligible integer locals whose every def is a boolean (or `0`/`1`) and whose every use
/// is a boolean condition (including `(v as u8) == 0` / `!= 0` / `!(v as u8)`) to `bool`.
pub(super) fn pass_promote_bool_locals(
    opts: &PrintRsOptions,
    hoisted: &mut [AstVar],
    stmts: &mut Vec<RsStmt>,
    env: &mut BTreeMap<String, AstType>,
    eligible: &BTreeSet<String>,
) {
    for name in eligible {
        let Some(cur_ty) = env.get(name) else {
            continue;
        };
        if !matches!(cur_ty, AstType::Int { .. }) || is_rs_usize(cur_ty) {
            continue;
        }
        let mut st = BoolScan::default();
        scan_bool_stmts(stmts, name, env, opts, &mut st, 0);
        if st.ok && st.has_bool_def && st.uses >= 1 {
            apply_retype(
                name,
                &AstType::Bool,
                hoisted,
                stmts,
                env,
                opts,
                RetypeFlags::default(),
            );
            rewrite_bool_uses_stmts(stmts, name, 0);
        }
    }
}

struct BoolScan {
    ok: bool,
    has_bool_def: bool,
    uses: usize,
}

impl Default for BoolScan {
    fn default() -> Self {
        Self {
            ok: true,
            has_bool_def: false,
            uses: 0,
        }
    }
}

fn is_bool_def(
    e: &AstExpr,
    env: &BTreeMap<String, AstType>,
    opts: &PrintRsOptions,
) -> Option<bool> {
    let mut cur = e;
    for _ in 0..MAX_CAST_PEEL {
        if let AstExprKind::Cast { target, expr: inn } = &cur.kind
            && (is_rs_int(target) || *target == AstType::Bool)
            && !is_rs_ptr(target)
        {
            cur = inn;
        } else {
            break;
        }
    }
    match &cur.kind {
        AstExprKind::BoolLit(_) => Some(true),
        AstExprKind::IntLit(0 | 1) => Some(false),
        AstExprKind::Binary { op, .. } if op.is_boolean() => Some(true),
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            ..
        } => Some(true),
        AstExprKind::Var(_)
            if cur.ty == AstType::Bool && ty_of_with(cur, env, opts) == AstType::Bool =>
        {
            Some(true)
        }
        _ => None,
    }
}

fn is_int_cast_of_var(e: &AstExpr, name: &str) -> bool {
    let mut cur = e;
    for _ in 0..MAX_CAST_PEEL {
        if let AstExprKind::Cast { target, expr: inn } = &cur.kind
            && is_rs_int(target)
            && !is_rs_ptr(target)
        {
            cur = inn;
        } else {
            break;
        }
    }
    matches!(&cur.kind, AstExprKind::Var(n) if n == name)
}

fn scan_bool_expr(e: &AstExpr, name: &str, in_cond: bool, st: &mut BoolScan, d: usize) {
    if !st.ok {
        return;
    }
    if d > MAX_RETYPE_DEPTH {
        st.ok = false;
        return;
    }
    if in_cond && is_int_cast_of_var(e, name) {
        st.uses += 1;
        return;
    }
    match &e.kind {
        AstExprKind::Var(n) if n == name => st.ok = false,
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            arg,
        } => scan_bool_expr(arg, name, true, st, d + 1),
        AstExprKind::Binary {
            op: AstBinaryOp::LogAnd | AstBinaryOp::LogOr,
            lhs,
            rhs,
        } => {
            scan_bool_expr(lhs, name, true, st, d + 1);
            scan_bool_expr(rhs, name, true, st, d + 1);
        }
        AstExprKind::Binary {
            op: AstBinaryOp::Eq | AstBinaryOp::Ne,
            lhs,
            rhs,
        } if (is_int_cast_of_var(lhs, name) && matches!(rhs.kind, AstExprKind::IntLit(0)))
            || (is_int_cast_of_var(rhs, name) && matches!(lhs.kind, AstExprKind::IntLit(0))) =>
        {
            st.uses += 1;
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            scan_bool_expr(cond, name, true, st, d + 1);
            scan_bool_expr(then_expr, name, false, st, d + 1);
            scan_bool_expr(else_expr, name, false, st, d + 1);
        }
        _ => for_each_child_expr(e, &mut |c| scan_bool_expr(c, name, false, st, d + 1)),
    }
}

fn scan_bool_stmts(
    stmts: &[RsStmt],
    name: &str,
    env: &BTreeMap<String, AstType>,
    opts: &PrintRsOptions,
    st: &mut BoolScan,
    d: usize,
) {
    if !st.ok {
        return;
    }
    if d > MAX_RETYPE_DEPTH {
        st.ok = false;
        return;
    }
    for s in stmts {
        if !st.ok {
            break;
        }
        match s {
            RsStmt::VarDecl {
                var,
                init: Some(rhs),
            } => {
                scan_bool_expr(rhs, name, false, st, 0);
                if var.name == name {
                    match is_bool_def(rhs, env, opts) {
                        Some(true) => st.has_bool_def = true,
                        Some(false) => {}
                        None => st.ok = false,
                    }
                }
            }
            RsStmt::Assign { lhs, rhs } => {
                scan_bool_expr(rhs, name, false, st, 0);
                if matches!(&lhs.kind, AstExprKind::Var(n) if n == name) {
                    match is_bool_def(rhs, env, opts) {
                        Some(true) => st.has_bool_def = true,
                        Some(false) => {}
                        None => st.ok = false,
                    }
                } else {
                    scan_bool_expr(lhs, name, false, st, 0);
                }
            }
            RsStmt::Expr(e) | RsStmt::Return(Some(e)) => scan_bool_expr(e, name, false, st, 0),
            RsStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                scan_bool_expr(cond, name, true, st, 0);
                scan_bool_stmts(then_body, name, env, opts, st, d + 1);
                if let Some(eb) = else_body {
                    scan_bool_stmts(eb, name, env, opts, st, d + 1);
                }
            }
            RsStmt::While { cond, body } | RsStmt::DoWhile { body, cond } => {
                scan_bool_expr(cond, name, true, st, 0);
                scan_bool_stmts(body, name, env, opts, st, d + 1);
            }
            RsStmt::ForRange {
                var,
                start,
                end,
                body,
                ..
            } => {
                if var.name == name {
                    st.ok = false;
                }
                scan_bool_expr(start, name, false, st, 0);
                scan_bool_expr(end, name, false, st, 0);
                scan_bool_stmts(body, name, env, opts, st, d + 1);
            }
            RsStmt::Block(b)
            | RsStmt::LabeledBlock { body: b, .. }
            | RsStmt::LabeledLoop { body: b, .. } => {
                scan_bool_stmts(b, name, env, opts, st, d + 1);
            }
            RsStmt::Switch {
                selector,
                arms,
                default,
            } => {
                scan_bool_expr(selector, name, false, st, 0);
                for (_, b) in arms {
                    scan_bool_stmts(b, name, env, opts, st, d + 1);
                }
                if let Some(df) = default {
                    scan_bool_stmts(df, name, env, opts, st, d + 1);
                }
            }
            _ => {}
        }
    }
}

fn rewrite_bool_expr(e: &mut AstExpr, name: &str, d: usize) {
    if d > MAX_RETYPE_DEPTH {
        return;
    }
    if let AstExprKind::Binary { op, lhs, rhs } = &e.kind
        && matches!(op, AstBinaryOp::Eq | AstBinaryOp::Ne)
        && ((is_int_cast_of_var(lhs, name) && matches!(rhs.kind, AstExprKind::IntLit(0)))
            || (is_int_cast_of_var(rhs, name) && matches!(lhs.kind, AstExprKind::IntLit(0))))
    {
        let origin = e.origin_addr;
        let ve = AstExpr::var(name.to_string(), AstType::Bool, origin);
        *e = if *op == AstBinaryOp::Eq {
            AstExpr::new(
                AstExprKind::Unary {
                    op: AstUnaryOp::LogNot,
                    arg: Box::new(ve),
                },
                AstType::Bool,
                origin,
            )
        } else {
            ve
        };
        return;
    }
    if is_int_cast_of_var(e, name) {
        *e = AstExpr::var(name.to_string(), AstType::Bool, e.origin_addr);
        return;
    }
    crate::display_refine::for_each_child_expr_mut(e, &mut |c| rewrite_bool_expr(c, name, d + 1));
}

fn rewrite_bool_def(rhs: &mut AstExpr) {
    for _ in 0..MAX_CAST_PEEL {
        if let AstExprKind::Cast { target, expr: inn } = &rhs.kind
            && (is_rs_int(target) || *target == AstType::Bool)
            && !is_rs_ptr(target)
        {
            *rhs = (**inn).clone();
        } else {
            break;
        }
    }
    if let AstExprKind::IntLit(v) = rhs.kind {
        *rhs = AstExpr::bool_lit(v != 0, rhs.origin_addr);
    }
}

fn rewrite_bool_uses_stmts(stmts: &mut [RsStmt], name: &str, d: usize) {
    if d > MAX_RETYPE_DEPTH {
        return;
    }
    for s in stmts {
        match s {
            RsStmt::VarDecl {
                var,
                init: Some(rhs),
            } => {
                rewrite_bool_expr(rhs, name, 0);
                if var.name == name {
                    rewrite_bool_def(rhs);
                }
            }
            RsStmt::Assign { lhs, rhs } => {
                rewrite_bool_expr(rhs, name, 0);
                if matches!(&lhs.kind, AstExprKind::Var(n) if n == name) {
                    rewrite_bool_def(rhs);
                } else {
                    rewrite_bool_expr(lhs, name, 0);
                }
            }
            RsStmt::Expr(e) | RsStmt::Return(Some(e)) => rewrite_bool_expr(e, name, 0),
            RsStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                rewrite_bool_expr(cond, name, 0);
                rewrite_bool_uses_stmts(then_body, name, d + 1);
                if let Some(eb) = else_body {
                    rewrite_bool_uses_stmts(eb, name, d + 1);
                }
            }
            RsStmt::While { cond, body } | RsStmt::DoWhile { body, cond } => {
                rewrite_bool_expr(cond, name, 0);
                rewrite_bool_uses_stmts(body, name, d + 1);
            }
            RsStmt::ForRange {
                start, end, body, ..
            } => {
                rewrite_bool_expr(start, name, 0);
                rewrite_bool_expr(end, name, 0);
                rewrite_bool_uses_stmts(body, name, d + 1);
            }
            RsStmt::Block(b)
            | RsStmt::LabeledBlock { body: b, .. }
            | RsStmt::LabeledLoop { body: b, .. } => rewrite_bool_uses_stmts(b, name, d + 1),
            RsStmt::Switch {
                selector,
                arms,
                default,
            } => {
                rewrite_bool_expr(selector, name, 0);
                for (_, b) in arms {
                    rewrite_bool_uses_stmts(b, name, d + 1);
                }
                if let Some(df) = default {
                    rewrite_bool_uses_stmts(df, name, d + 1);
                }
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Connected-group `usize` propagation from `size_t` (`usize`) seeds
// ---------------------------------------------------------------------------

/// Propagate `usize` across connected groups of exact-pointer-width unsigned locals when seeded by
/// an existing `usize` parameter, return type, struct member, or callee signature (on known
/// `ptr_bits` `32` or `64` only; never when `ptr_bits == 0` and never from `> ptr_bits` defs).
pub(super) fn pass_promote_usize_groups(
    func: &AstFunc,
    opts: &PrintRsOptions,
    hoisted: &mut [AstVar],
    stmts: &mut Vec<RsStmt>,
    env: &mut BTreeMap<String, AstType>,
    eligible: &BTreeSet<String>,
) {
    if !matches!(opts.ptr_bits, 32 | 64) {
        return;
    }
    let pb = opts.ptr_bits;
    let pmask = gndli_ir::bit_mask(pb);
    let u_ty = AstType::uint(pb);
    let mut group: BTreeSet<String> = eligible
        .iter()
        .filter(|n| {
            env.get(*n).is_some_and(|t| {
                is_rs_int(t) && !is_rs_ptr(t) && !is_rs_usize(t) && rs_types_same(t, &u_ty)
            })
        })
        .cloned()
        .collect();
    if group.is_empty() {
        return;
    }
    let mut converged = false;
    for _ in 0..MAX_USIZE_GROUP_ITERS {
        let mut bad = BTreeSet::new();
        let uctx = UsizeCtx {
            group: &group,
            env,
            opts,
            ret_ty: &func.ret_ty,
            pb,
            pmask,
        };
        check_usize_group_stmts(stmts, &uctx, &mut bad, 0);
        if bad.is_empty() {
            converged = true;
            break;
        }
        for b in bad {
            group.remove(&b);
        }
        if group.is_empty() {
            return;
        }
    }
    if !converged {
        return;
    }
    // Keep only connected components that touch at least one real `usize` seed (so a 32-bit
    // function with NO `size_t`/`usize` values keeps its `u32` locals unchanged, preserving
    // `pr5_ptr_bits_32_usize_and_ptr_cast_guard`).
    let mut seeded = BTreeSet::new();
    let mut adj: BTreeMap<String, BTreeSet<String>> =
        group.iter().map(|n| (n.clone(), BTreeSet::new())).collect();
    let ectx = UsizeCtx {
        group: &group,
        env,
        opts,
        ret_ty: &func.ret_ty,
        pb,
        pmask,
    };
    collect_usize_edges(stmts, &ectx, &mut seeded, &mut adj, 0);
    let mut keep = BTreeSet::new();
    let mut stack: Vec<String> = seeded.into_iter().collect();
    while let Some(u) = stack.pop() {
        if keep.insert(u.clone())
            && let Some(nbrs) = adj.get(&u)
        {
            for w in nbrs {
                if !keep.contains(w) {
                    stack.push(w.clone());
                }
            }
        }
    }
    if keep.is_empty() {
        return;
    }
    let uty = rs_usize_ty();
    for name in keep {
        apply_retype(
            &name,
            &uty,
            hoisted,
            stmts,
            env,
            opts,
            RetypeFlags::default(),
        );
    }
}

fn is_usize_like_expr(
    e: &AstExpr,
    group: &BTreeSet<String>,
    env: &BTreeMap<String, AstType>,
    opts: &PrintRsOptions,
    pb: u16,
    pmask: u128,
    d: usize,
) -> bool {
    if d > MAX_RETYPE_DEPTH {
        return false;
    }
    match &e.kind {
        AstExprKind::IntLit(v) => match e.ty {
            AstType::Int { bits, signed: true } if (1..=64).contains(&bits) => {
                let sv = gndli_ir::sext_u128(*v & gndli_ir::bit_mask(bits), bits);
                sv >= 0 && (sv as u128) <= pmask
            }
            _ => *v <= pmask,
        },
        AstExprKind::Var(n) => group.contains(n) || env.get(n).is_some_and(is_rs_usize),
        AstExprKind::Cast { target, expr: inn } => {
            if is_rs_usize(target) {
                return !has_set_var(inn, group, 0)
                    || is_usize_like_expr(inn, group, env, opts, pb, pmask, d + 1);
            }
            if is_rs_int(target) && !is_rs_ptr(target) && rs_int_bits_signed(target) == (pb, false)
            {
                let it = ty_of_with(inn, env, opts);
                if is_rs_int(&it) && !is_rs_ptr(&it) && !is_rs_usize(&it) {
                    let (ib, is_) = rs_int_bits_signed(&it);
                    if !is_ && ib < pb && !has_set_var(inn, group, 0) {
                        return true;
                    }
                }
                return is_usize_like_expr(inn, group, env, opts, pb, pmask, d + 1);
            }
            false
        }
        AstExprKind::Binary { op, lhs, rhs } => {
            let res_ok = is_rs_usize(&e.ty)
                || (is_rs_int(&e.ty)
                    && !is_rs_ptr(&e.ty)
                    && !rs_int_bits_signed(&e.ty).1
                    && rs_int_bits_signed(&e.ty).0 <= pb);
            if !res_ok {
                return false;
            }
            match op {
                AstBinaryOp::Add | AstBinaryOp::Sub => {
                    is_usize_like_expr(lhs, group, env, opts, pb, pmask, d + 1)
                        && is_usize_like_expr(rhs, group, env, opts, pb, pmask, d + 1)
                }
                AstBinaryOp::Mul => {
                    (is_usize_like_expr(lhs, group, env, opts, pb, pmask, d + 1)
                        && matches!(rhs.kind, AstExprKind::IntLit(k) if k <= MAX_SMALL_MUL))
                        || (is_usize_like_expr(rhs, group, env, opts, pb, pmask, d + 1)
                            && matches!(lhs.kind, AstExprKind::IntLit(k) if k <= MAX_SMALL_MUL))
                }
                AstBinaryOp::Shl => {
                    is_usize_like_expr(lhs, group, env, opts, pb, pmask, d + 1)
                        && matches!(rhs.kind, AstExprKind::IntLit(k) if k < u128::from(pb))
                }
                _ => false,
            }
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            let cond_ok = !has_set_var(cond, group, 0)
                || matches!(&cond.kind, AstExprKind::Binary {
                    op: AstBinaryOp::Eq | AstBinaryOp::Ne | AstBinaryOp::Lt | AstBinaryOp::Le | AstBinaryOp::Gt | AstBinaryOp::Ge,
                    lhs, rhs,
                } if is_usize_like_expr(lhs, group, env, opts, pb, pmask, d + 1)
                    && is_usize_like_expr(rhs, group, env, opts, pb, pmask, d + 1));
            cond_ok
                && is_usize_like_expr(then_expr, group, env, opts, pb, pmask, d + 1)
                && is_usize_like_expr(else_expr, group, env, opts, pb, pmask, d + 1)
        }
        _ => {
            let et = ty_of_with(e, env, opts);
            if has_set_var(e, group, 0) {
                if !is_rs_usize(&et) || !matches!(e.kind, AstExprKind::Call { .. }) {
                    return false;
                }
                let mut tmp_bad = BTreeSet::new();
                let void_ty = AstType::Void;
                let uctx = UsizeCtx {
                    group,
                    env,
                    opts,
                    ret_ty: &void_ty,
                    pb,
                    pmask,
                };
                check_usize_use_expr(e, &uctx, &mut tmp_bad, d + 1);
                return tmp_bad.is_empty();
            }
            is_rs_usize(&et)
                || (is_rs_int(&et)
                    && !is_rs_ptr(&et)
                    && !rs_int_bits_signed(&et).1
                    && rs_int_bits_signed(&et).0 < pb)
        }
    }
}

fn mark_set_vars(e: &AstExpr, group: &BTreeSet<String>, out: &mut BTreeSet<String>, d: usize) {
    if d > MAX_RETYPE_DEPTH {
        out.extend(group.iter().cloned());
        return;
    }
    if let AstExprKind::Var(n) = &e.kind
        && group.contains(n)
    {
        out.insert(n.clone());
    }
    for_each_child_expr(e, &mut |c| mark_set_vars(c, group, out, d + 1));
}

fn has_set_var(e: &AstExpr, group: &BTreeSet<String>, d: usize) -> bool {
    if d > MAX_RETYPE_DEPTH {
        return true;
    }
    if let AstExprKind::Var(n) = &e.kind
        && group.contains(n)
    {
        return true;
    }
    let mut hit = false;
    for_each_child_expr(e, &mut |c| {
        if !hit && has_set_var(c, group, d + 1) {
            hit = true;
        }
    });
    hit
}

struct UsizeCtx<'a> {
    group: &'a BTreeSet<String>,
    env: &'a BTreeMap<String, AstType>,
    opts: &'a PrintRsOptions,
    ret_ty: &'a AstType,
    pb: u16,
    pmask: u128,
}

fn check_usize_use_expr(e: &AstExpr, ctx: &UsizeCtx<'_>, bad: &mut BTreeSet<String>, d: usize) {
    let (group, env, opts, pb, pmask) = (ctx.group, ctx.env, ctx.opts, ctx.pb, ctx.pmask);
    if d > MAX_RETYPE_DEPTH {
        bad.extend(group.iter().cloned());
        return;
    }
    if !has_set_var(e, group, 0) {
        return;
    }
    match &e.kind {
        AstExprKind::Index { base, index } => {
            check_usize_use_expr(base, ctx, bad, d + 1);
            if !is_usize_like_expr(index, group, env, opts, pb, pmask, 0) {
                mark_set_vars(index, group, bad, 0);
            }
        }
        AstExprKind::Binary {
            op: AstBinaryOp::Add | AstBinaryOp::Sub,
            lhs,
            rhs,
        } if is_rs_ptr(&ty_of_with(peel_ptr_casts(lhs), env, opts))
            && is_usize_like_expr(rhs, group, env, opts, pb, pmask, 0) =>
        {
            check_usize_use_expr(lhs, ctx, bad, d + 1);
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
            if is_usize_like_expr(lhs, group, env, opts, pb, pmask, 0)
                && is_usize_like_expr(rhs, group, env, opts, pb, pmask, 0)
            {
                return;
            }
            check_usize_use_expr(lhs, ctx, bad, d + 1);
            check_usize_use_expr(rhs, ctx, bad, d + 1);
        }
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            arg,
        } if is_usize_like_expr(arg, group, env, opts, pb, pmask, 0) => {}
        AstExprKind::Cast { target, expr: inn } => {
            if is_rs_int(target)
                && !is_rs_ptr(target)
                && (is_rs_usize(target) || rs_int_bits_signed(target).0 < pb)
                && is_usize_like_expr(inn, group, env, opts, pb, pmask, 0)
            {
                return;
            }
            check_usize_use_expr(inn, ctx, bad, d + 1);
        }
        AstExprKind::Call { callee, args, .. } => {
            mark_set_vars(callee, group, bad, 0);
            let sig = match &callee.kind {
                AstExprKind::Global { name, .. } => opts.fn_sigs.get(name),
                _ => None,
            };
            for (i, a) in args.iter().enumerate() {
                if !has_set_var(a, group, 0) {
                    continue;
                }
                let ok_p = sig
                    .and_then(|(_, ps, _)| ps.get(i))
                    .is_some_and(is_rs_usize)
                    && is_usize_like_expr(a, group, env, opts, pb, pmask, 0);
                if !ok_p {
                    check_usize_use_expr(a, ctx, bad, d + 1);
                }
            }
        }
        AstExprKind::Var(n) => {
            if group.contains(n) {
                bad.insert(n.clone());
            }
        }
        AstExprKind::Unary { arg, .. } | AstExprKind::Member { base: arg, .. } => {
            check_usize_use_expr(arg, ctx, bad, d + 1);
        }
        AstExprKind::Binary { lhs, rhs, .. } => {
            check_usize_use_expr(lhs, ctx, bad, d + 1);
            check_usize_use_expr(rhs, ctx, bad, d + 1);
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            check_usize_use_expr(cond, ctx, bad, d + 1);
            check_usize_use_expr(then_expr, ctx, bad, d + 1);
            check_usize_use_expr(else_expr, ctx, bad, d + 1);
        }
        _ => mark_set_vars(e, group, bad, 0),
    }
}

fn check_usize_group_stmts(
    stmts: &[RsStmt],
    ctx: &UsizeCtx<'_>,
    bad: &mut BTreeSet<String>,
    d: usize,
) {
    let (group, env, opts, ret_ty, pb, pmask) =
        (ctx.group, ctx.env, ctx.opts, ctx.ret_ty, ctx.pb, ctx.pmask);
    if d > MAX_RETYPE_DEPTH {
        bad.extend(group.iter().cloned());
        return;
    }
    let check_cond = |c: &AstExpr, bad: &mut BTreeSet<String>| {
        if !is_usize_like_expr(c, group, env, opts, pb, pmask, 0) {
            check_usize_use_expr(c, ctx, bad, 0);
        }
    };
    for s in stmts {
        match s {
            RsStmt::VarDecl { var, init } => {
                let Some(rhs) = init else { continue };
                if group.contains(&var.name) {
                    if !is_usize_like_expr(rhs, group, env, opts, pb, pmask, 0) {
                        bad.insert(var.name.clone());
                        check_usize_use_expr(rhs, ctx, bad, 0);
                    }
                } else if is_rs_usize(&var.ty)
                    && is_usize_like_expr(rhs, group, env, opts, pb, pmask, 0)
                {
                } else {
                    check_usize_use_expr(rhs, ctx, bad, 0);
                }
            }
            RsStmt::Assign { lhs, rhs } => {
                if let AstExprKind::Var(n) = &lhs.kind
                    && group.contains(n)
                {
                    if !is_usize_like_expr(rhs, group, env, opts, pb, pmask, 0) {
                        bad.insert(n.clone());
                        check_usize_use_expr(rhs, ctx, bad, 0);
                    }
                } else {
                    check_usize_use_expr(lhs, ctx, bad, 0);
                    let lt = ty_of_with(lhs, env, opts);
                    let narrow_store = is_rs_int(&lt)
                        && !is_rs_ptr(&lt)
                        && (is_rs_usize(&lt) || rs_int_bits_signed(&lt).0 < pb);
                    if !(narrow_store && is_usize_like_expr(rhs, group, env, opts, pb, pmask, 0)) {
                        check_usize_use_expr(rhs, ctx, bad, 0);
                    }
                }
            }
            RsStmt::Return(Some(e)) => {
                let ok_ret = (is_rs_usize(ret_ty)
                    || (is_rs_int(ret_ty)
                        && !is_rs_ptr(ret_ty)
                        && rs_int_bits_signed(ret_ty).0 < pb))
                    && is_usize_like_expr(e, group, env, opts, pb, pmask, 0);
                if !ok_ret {
                    check_usize_use_expr(e, ctx, bad, 0);
                }
            }
            RsStmt::Expr(e) => check_usize_use_expr(e, ctx, bad, 0),
            RsStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                check_cond(cond, bad);
                check_usize_group_stmts(then_body, ctx, bad, d + 1);
                if let Some(eb) = else_body {
                    check_usize_group_stmts(eb, ctx, bad, d + 1);
                }
            }
            RsStmt::While { cond, body } | RsStmt::DoWhile { body, cond } => {
                check_cond(cond, bad);
                check_usize_group_stmts(body, ctx, bad, d + 1);
            }
            RsStmt::ForRange {
                var,
                start,
                end,
                body,
                ..
            } => {
                if group.contains(&var.name) {
                    bad.insert(var.name.clone());
                }
                check_usize_use_expr(start, ctx, bad, 0);
                check_usize_use_expr(end, ctx, bad, 0);
                check_usize_group_stmts(body, ctx, bad, d + 1);
            }
            RsStmt::Block(b)
            | RsStmt::LabeledBlock { body: b, .. }
            | RsStmt::LabeledLoop { body: b, .. } => {
                check_usize_group_stmts(b, ctx, bad, d + 1);
            }
            RsStmt::Switch {
                selector,
                arms,
                default,
            } => {
                check_usize_use_expr(selector, ctx, bad, 0);
                for (_, b) in arms {
                    check_usize_group_stmts(b, ctx, bad, d + 1);
                }
                if let Some(df) = default {
                    check_usize_group_stmts(df, ctx, bad, d + 1);
                }
            }
            _ => {}
        }
    }
}

fn expr_has_real_usize(
    e: &AstExpr,
    env: &BTreeMap<String, AstType>,
    opts: &PrintRsOptions,
    d: usize,
) -> bool {
    if d > MAX_RETYPE_DEPTH {
        return false;
    }
    if is_rs_usize(&ty_of_with(e, env, opts)) {
        return true;
    }
    let mut hit = false;
    for_each_child_expr(e, &mut |c| {
        if !hit && expr_has_real_usize(c, env, opts, d + 1) {
            hit = true;
        }
    });
    hit
}

fn link_expr_vars(
    e: &AstExpr,
    anchor: Option<&str>,
    group: &BTreeSet<String>,
    env: &BTreeMap<String, AstType>,
    opts: &PrintRsOptions,
    seeded: &mut BTreeSet<String>,
    adj: &mut BTreeMap<String, BTreeSet<String>>,
) {
    let mut vs = BTreeSet::new();
    mark_set_vars(e, group, &mut vs, 0);
    if let Some(a) = anchor
        && group.contains(a)
    {
        vs.insert(a.to_string());
    }
    if vs.is_empty() {
        return;
    }
    if expr_has_real_usize(e, env, opts, 0) {
        seeded.extend(vs.iter().cloned());
    }
    let list: Vec<String> = vs.into_iter().collect();
    for pair in list.windows(2) {
        adj.entry(pair[0].clone())
            .or_default()
            .insert(pair[1].clone());
        adj.entry(pair[1].clone())
            .or_default()
            .insert(pair[0].clone());
    }
}

fn collect_usize_edges(
    stmts: &[RsStmt],
    ctx: &UsizeCtx<'_>,
    seeded: &mut BTreeSet<String>,
    adj: &mut BTreeMap<String, BTreeSet<String>>,
    d: usize,
) {
    let (group, env, opts, ret_ty) = (ctx.group, ctx.env, ctx.opts, ctx.ret_ty);
    if d > MAX_RETYPE_DEPTH {
        return;
    }
    for s in stmts {
        match s {
            RsStmt::VarDecl {
                var,
                init: Some(rhs),
            } => {
                if is_rs_usize(&var.ty) {
                    mark_set_vars(rhs, group, seeded, 0);
                }
                link_expr_vars(rhs, Some(&var.name), group, env, opts, seeded, adj);
            }
            RsStmt::Assign { lhs, rhs } => {
                let anc = match &lhs.kind {
                    AstExprKind::Var(n) => {
                        if env.get(n).is_some_and(is_rs_usize) {
                            mark_set_vars(rhs, group, seeded, 0);
                        }
                        Some(n.as_str())
                    }
                    _ => None,
                };
                link_expr_vars(rhs, anc, group, env, opts, seeded, adj);
            }
            RsStmt::Return(Some(e)) => {
                if is_rs_usize(ret_ty) {
                    mark_set_vars(e, group, seeded, 0);
                }
            }
            RsStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                link_expr_vars(cond, None, group, env, opts, seeded, adj);
                collect_usize_edges(then_body, ctx, seeded, adj, d + 1);
                if let Some(eb) = else_body {
                    collect_usize_edges(eb, ctx, seeded, adj, d + 1);
                }
            }
            RsStmt::While { cond, body } | RsStmt::DoWhile { body, cond } => {
                link_expr_vars(cond, None, group, env, opts, seeded, adj);
                collect_usize_edges(body, ctx, seeded, adj, d + 1);
            }
            RsStmt::ForRange { body, .. }
            | RsStmt::Block(body)
            | RsStmt::LabeledBlock { body, .. }
            | RsStmt::LabeledLoop { body, .. } => {
                collect_usize_edges(body, ctx, seeded, adj, d + 1);
            }
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms {
                    collect_usize_edges(b, ctx, seeded, adj, d + 1);
                }
                if let Some(df) = default {
                    collect_usize_edges(df, ctx, seeded, adj, d + 1);
                }
            }
            _ => {}
        }
    }
}
