// SPDX-License-Identifier: MIT OR Apache-2.0
//! Signed counter, secondary IV, and loop-invariant expression-bounded IV seeding for [`super`].

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstType};
use crate::print_rs::{RsCtx, is_rs_int, is_rs_ptr, is_rs_usize, rs_int_bits_signed};
use crate::print_rs_bounds::{RsRangeState, SRange, URange, eval_urange_in, is_unsigned_int_ty};
use crate::rust_goto_lower::RsStmt;

use super::flow::{LoopSpec, collect_declared_vars};
use super::unsigned_bits_ctx;

/// Prove `i in [0, E.hi - 1]` for `i = 0; loop { ... if i + 1 == E { break/return; } ... i = t; }`
/// where `E` is a pure, loop-invariant unsigned expression with `E.lo >= 1` (e.g. `(x & 15) + 3`).
pub(super) fn seed_expr_bounded_unit_iv(
    pre: &RsRangeState,
    spec: &LoopSpec<'_>,
    mods: &BTreeSet<String>,
    ctx: &RsCtx<'_>,
    out: &mut RsRangeState,
) {
    if spec.loop_lbl.is_some() || crate::rust_sm_util::has_unlabeled_cont(spec.body, 0) {
        return;
    }
    let mut decls = BTreeMap::new();
    if !collect_declared_vars(spec.body, &mut decls, 0) {
        return;
    }
    let out_snap = out.clone();
    let octx = ctx.with_ranges(&out_snap);
    for (name, &ir) in &pre.ranges {
        if ir.lo != 0
            || ir.hi != 0
            || ctx.addr_taken.contains(name)
            || decls.contains_key(name)
            || out.ranges.contains_key(name)
        {
            continue;
        }
        let Some(w) = ctx
            .env
            .get(name)
            .and_then(|t| unsigned_bits_ctx(t, ctx))
            .filter(|&b| (8..=64).contains(&b))
        else {
            continue;
        };
        let mut step_idx = None;
        let mut writes = 0usize;
        for (i, s) in spec.body.iter().enumerate() {
            if let RsStmt::Assign { lhs, rhs } = s
                && matches!(&lhs.kind, AstExprKind::Var(n) if n == name)
            {
                writes += 1;
                let direct = is_var_plus_one(rhs, name);
                let via_tmp = matches!(&rhs.kind, AstExprKind::Var(tn)
                    if !ctx.addr_taken.contains(tn)
                        && !mods.contains(tn)
                        && decls.get(tn).copied() == Some(1)
                        && ctx.env.get(tn).and_then(|t| unsigned_bits_ctx(t, ctx)) == Some(w)
                        && spec.body[..i].iter().any(|ps| matches!(ps, RsStmt::VarDecl { var, init: Some(ie) }
                            if &var.name == tn
                                && ctx.env.get(tn) == Some(&var.ty)
                                && is_var_plus_one(ie, name))));
                if direct || via_tmp {
                    step_idx = Some(i);
                }
            } else if crate::print_rs_prec::collect_mutated_rs_vars(
                core::slice::from_ref(s),
                ctx.env,
            )
            .contains(name)
            {
                writes += 2;
            }
        }
        let Some(si) = step_idx.filter(|_| writes == 1) else {
            continue;
        };
        for s in &spec.body[..si] {
            let RsStmt::If {
                cond,
                then_body,
                else_body: None,
            } = s
            else {
                continue;
            };
            if !crate::print_rs_bounds::rs_stmts_terminate(then_body) {
                continue;
            }
            let AstExprKind::Binary {
                op: AstBinaryOp::Eq,
                lhs,
                rhs,
            } = &cond.kind
            else {
                continue;
            };
            let bound_e = if is_var_plus_one(lhs, name) {
                rhs.as_ref()
            } else if is_var_plus_one(rhs, name) {
                lhs.as_ref()
            } else {
                continue;
            };
            if !bound_e.is_pure() || !is_loop_inv_expr(bound_e, mods, &decls, ctx, 0) {
                continue;
            }
            let cty = crate::print_rs_expr::common_bin_ty(lhs, rhs, &AstType::Bool, &octx);
            if unsigned_bits_ctx(&cty, &octx) != Some(w) {
                continue;
            }
            if let Some(er) = eval_urange_in(bound_e, w, &octx, 0)
                && er.lo >= 1
            {
                out.set_range(
                    name,
                    URange {
                        lo: 0,
                        hi: er.hi - 1,
                    },
                    w,
                );
                break;
            }
        }
    }
}

/// Evaluate exact `ptr == &arr[idx]` provenance for a same-element-type local `Array`.
pub(super) fn eval_ptr_arr_off(
    e: &AstExpr,
    dst_ty: &AstType,
    pre: &RsRangeState,
    ctx: &RsCtx<'_>,
) -> Option<crate::print_rs_bounds::PtrArrOff> {
    use crate::ast::AstUnaryOp;
    use crate::print_rs_bounds::PtrArrOff;
    let AstType::Ptr { pointee, .. } = dst_ty else {
        return None;
    };
    let mut cur = e;
    if let AstExprKind::Cast { target, expr: inn } = &cur.kind
        && crate::print_rs_expr::rs_types_same(target, dst_ty)
    {
        cur = inn;
    }
    match &cur.kind {
        AstExprKind::Var(n) => {
            if let Some(arr_ty @ AstType::Array { elem, len }) = ctx.env.get(n)
                && *len > 0
                && cur.ty == *arr_ty
                && crate::print_rs_expr::rs_types_same(elem, pointee)
            {
                return Some(PtrArrOff {
                    arr: n.clone(),
                    idx: 0,
                });
            }
            let et = ctx.effective_ty(cur);
            if !ctx.addr_taken.contains(n)
                && cur.ty == et
                && crate::print_rs_expr::rs_types_same(&et, dst_ty)
            {
                return pre.ptr_arr_off.get(n).cloned();
            }
            None
        }
        AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            arg,
        } => {
            let AstExprKind::Index { base, index } = &arg.kind else {
                return None;
            };
            let AstExprKind::Var(an) = &base.kind else {
                return None;
            };
            let Some(arr_ty @ AstType::Array { elem, len }) = ctx.env.get(an) else {
                return None;
            };
            if base.ty != *arr_ty || !crate::print_rs_expr::rs_types_same(elem, pointee) {
                return None;
            }
            let AstExprKind::IntLit(v) = index.kind else {
                return None;
            };
            if !is_rs_int(&index.ty) || is_rs_ptr(&index.ty) {
                return None;
            }
            let (ib, is_) = ctx.int_bits_signed(&index.ty);
            let mv = v & gndli_ir::bit_mask(ib);
            if v != mv || (is_ && gndli_ir::sext_u128(mv, ib) < 0) {
                return None;
            }
            (mv <= u128::from(*len)).then_some(PtrArrOff {
                arr: an.clone(),
                idx: mv as u64,
            })
        }
        _ => None,
    }
}

fn is_ptr_elem_plus_one(e: &AstExpr, name: &str, p_ty: &AstType, ctx: &RsCtx<'_>) -> bool {
    let AstExprKind::Binary {
        op: AstBinaryOp::Add,
        lhs,
        rhs,
    } = &e.kind
    else {
        return false;
    };
    let Some(bp) = crate::print_rs_cast::peel_to_rs_ptr_strict(lhs, ctx) else {
        return false;
    };
    if !matches!(&bp.kind, AstExprKind::Var(n) if n == name) {
        return false;
    }
    let AstExprKind::IntLit(k) = rhs.kind else {
        return false;
    };
    if !is_rs_int(&rhs.ty) || is_rs_ptr(&rhs.ty) {
        return false;
    }
    if let Some(eb) = crate::print_rs_prec::rs_pointee_bytes(p_ty).filter(|&b| b > 0) {
        return k == u128::from(eb);
    }
    k == 1
        && core::ptr::eq(bp, lhs.as_ref())
        && !lhs.ty.is_ptr()
        && matches!(p_ty, AstType::Ptr { pointee, .. } if matches!(pointee.as_ref(), AstType::Named { .. }))
}

/// Bound secondary unsigned additive counters in a fixed-array pointer-cursor loop
/// `p = &arr[start]; loop { ... let q = p + 1; ... if q == &arr[end] { break; } ... p = q; }`.
pub(super) fn seed_ptr_array_loop_secondaries(
    pre: &RsRangeState,
    spec: &LoopSpec<'_>,
    mods: &BTreeSet<String>,
    ctx: &RsCtx<'_>,
    out: &mut RsRangeState,
) {
    if pre.ptr_arr_off.is_empty()
        || spec.loop_lbl.is_some()
        || crate::rust_sm_util::has_unlabeled_cont(spec.body, 0)
    {
        return;
    }
    let mut decls = BTreeMap::new();
    if !collect_declared_vars(spec.body, &mut decls, 0) {
        return;
    }
    let mut best_trips: Option<u64> = None;
    for (p, ao) in &pre.ptr_arr_off {
        if ctx.addr_taken.contains(p)
            || decls.contains_key(p)
            || decls.contains_key(&ao.arr)
            || !mods.contains(p)
        {
            continue;
        }
        let Some(p_ty) = ctx.env.get(p) else { continue };
        let Some(AstType::Array { len, .. }) = ctx.env.get(&ao.arr) else {
            continue;
        };
        if ao.idx >= *len {
            continue;
        }
        struct PtrStep {
            decl_idx: usize,
            assign_idx: usize,
            next_var: String,
        }
        let mut writes = 0usize;
        let mut step_info: Option<PtrStep> = None;
        for (i, s) in spec.body.iter().enumerate() {
            if let RsStmt::Assign { lhs, rhs } = s
                && matches!(&lhs.kind, AstExprKind::Var(n) if n == p)
            {
                writes += 1;
                if is_ptr_elem_plus_one(rhs, p, p_ty, ctx) {
                    step_info = Some(PtrStep {
                        decl_idx: i,
                        assign_idx: i,
                        next_var: p.clone(),
                    });
                } else if let AstExprKind::Var(tn) = &rhs.kind
                    && !ctx.addr_taken.contains(tn)
                    && !mods.contains(tn)
                    && decls.get(tn).copied() == Some(1)
                    && ctx.env.get(tn) == Some(p_ty)
                    && let Some(di) = spec.body[..i].iter().position(|ps| {
                        matches!(ps, RsStmt::VarDecl { var, init: Some(ie) }
                            if &var.name == tn && &var.ty == p_ty && is_ptr_elem_plus_one(ie, p, p_ty, ctx))
                    })
                {
                    step_info = Some(PtrStep {
                        decl_idx: di,
                        assign_idx: i,
                        next_var: tn.clone(),
                    });
                }
            } else if crate::print_rs_prec::collect_mutated_rs_vars(
                core::slice::from_ref(s),
                ctx.env,
            )
            .contains(p)
            {
                writes += 2;
            }
        }
        let Some(PtrStep {
            decl_idx: di,
            assign_idx: si,
            next_var,
        }) = step_info.filter(|_| writes == 1)
        else {
            continue;
        };
        let match_end = |cond: &AstExpr, want_op: AstBinaryOp| -> Option<u64> {
            let AstExprKind::Binary { op, lhs, rhs } = &cond.kind else {
                return None;
            };
            if *op != want_op {
                return None;
            }
            let lp = crate::print_rs_cast::peel_to_rs_ptr_strict(lhs, ctx)?;
            let rp = crate::print_rs_cast::peel_to_rs_ptr_strict(rhs, ctx)?;
            let other = if matches!(&lp.kind, AstExprKind::Var(n) if n == &next_var) {
                rp
            } else if matches!(&rp.kind, AstExprKind::Var(n) if n == &next_var) {
                lp
            } else {
                return None;
            };
            // Peel the single same-type pointer `Cast` that `eval_ptr_arr_off` also peels (and
            // reject any remaining `Cast`) before checking `Var` against `mods`/`decls`.
            let other_inner = match &other.kind {
                AstExprKind::Cast { target, expr: inn }
                    if crate::print_rs_expr::rs_types_same(target, p_ty) =>
                {
                    inn.as_ref()
                }
                _ => other,
            };
            if matches!(other_inner.kind, AstExprKind::Cast { .. }) {
                return None;
            }
            if let AstExprKind::Var(on) = &other_inner.kind
                && (mods.contains(on) || decls.contains_key(on))
            {
                return None;
            }
            let eo = eval_ptr_arr_off(other_inner, p_ty, pre, ctx)?;
            (eo.arr == ao.arr && eo.idx > ao.idx && eo.idx <= *len).then_some(eo.idx - ao.idx)
        };
        let scan_slice = if next_var == *p {
            &spec.body[si + 1..]
        } else {
            &spec.body[di + 1..si]
        };
        for s in scan_slice {
            if let RsStmt::If {
                cond,
                then_body,
                else_body: None,
            } = s
                && crate::print_rs_bounds::rs_stmts_terminate(then_body)
                && let Some(tr) = match_end(cond, AstBinaryOp::Eq)
            {
                best_trips = Some(best_trips.map_or(tr, |b| b.min(tr)));
            }
        }
        if let Some(dc) = spec.do_cond
            && next_var == *p
            && let Some(tr) = match_end(dc, AstBinaryOp::Ne)
        {
            best_trips = Some(best_trips.map_or(tr, |b| b.min(tr)));
        }
    }
    let Some(trips) = best_trips.filter(|&t| t >= 1) else {
        return;
    };
    for (v, &ir) in &pre.ranges {
        if ctx.addr_taken.contains(v)
            || decls.contains_key(v)
            || out.ranges.contains_key(v)
            || !mods.contains(v)
        {
            continue;
        }
        let Some(w) = ctx
            .env
            .get(v)
            .and_then(|t| unsigned_bits_ctx(t, ctx))
            .filter(|&b| (8..=64).contains(&b))
        else {
            continue;
        };
        let mut writes = 0usize;
        let mut step_c: Option<u128> = None;
        for s in spec.body {
            if let RsStmt::Assign { lhs, rhs } = s
                && matches!(&lhs.kind, AstExprKind::Var(n) if n == v)
            {
                writes += 1;
                if let AstExprKind::Binary {
                    op: AstBinaryOp::Add,
                    lhs: bl,
                    rhs: br,
                } = &rhs.kind
                    && matches!(&bl.kind, AstExprKind::Var(n) if n == v)
                    && let AstExprKind::IntLit(c) = br.kind
                    && c <= u128::from(u32::MAX)
                    && unsigned_bits_ctx(
                        &crate::print_rs_expr::common_bin_ty(bl, br, &rhs.ty, ctx),
                        ctx,
                    ) == Some(w)
                    && unsigned_bits_ctx(&br.ty, ctx).is_some()
                {
                    step_c = Some(c);
                }
            } else if crate::print_rs_prec::collect_mutated_rs_vars(
                core::slice::from_ref(s),
                ctx.env,
            )
            .contains(v)
            {
                writes += 2;
            }
        }
        let Some(c) = step_c.filter(|_| writes == 1) else {
            continue;
        };
        let mask = gndli_ir::bit_mask(w);
        if let Some(total) = u128::from(trips).checked_mul(c)
            && ir.hi.checked_add(total).is_some_and(|s| s <= mask)
        {
            let hi = ir.hi + u128::from(trips - 1) * c;
            out.set_range(v, URange { lo: ir.lo, hi }, w);
        }
    }
}

fn is_var_plus_one(e: &AstExpr, name: &str) -> bool {
    matches!(&e.kind, AstExprKind::Binary { op: AstBinaryOp::Add, lhs, rhs }
        if matches!(&lhs.kind, AstExprKind::Var(n) if n == name)
            && matches!(rhs.kind, AstExprKind::IntLit(1)))
}

fn is_loop_inv_expr(
    e: &AstExpr,
    mods: &BTreeSet<String>,
    decls: &BTreeMap<String, usize>,
    ctx: &RsCtx<'_>,
    d: usize,
) -> bool {
    if d > 12 {
        return false;
    }
    match &e.kind {
        AstExprKind::IntLit(_) | AstExprKind::BoolLit(_) => true,
        AstExprKind::Var(n) => {
            !mods.contains(n) && !decls.contains_key(n) && !ctx.addr_taken.contains(n)
        }
        AstExprKind::Binary { lhs, rhs, .. } => {
            is_loop_inv_expr(lhs, mods, decls, ctx, d + 1)
                && is_loop_inv_expr(rhs, mods, decls, ctx, d + 1)
        }
        AstExprKind::Cast { expr: inn, .. } => is_loop_inv_expr(inn, mods, decls, ctx, d + 1),
        _ => false,
    }
}

pub(super) fn seed_signed_counter_and_secondaries(
    pre: &RsRangeState,
    spec: &LoopSpec<'_>,
    ctx: &RsCtx<'_>,
    out: &mut RsRangeState,
) {
    if spec.loop_lbl.is_some() || crate::rust_sm_util::has_unlabeled_cont(spec.body, 0) {
        return;
    }
    let mut decls = BTreeMap::new();
    if !collect_declared_vars(spec.body, &mut decls, 0) {
        return;
    }
    for (name, &sr) in &pre.sranges {
        if sr.lo != sr.hi || ctx.addr_taken.contains(name) || decls.contains_key(name) {
            continue;
        }
        let Some(AstType::Int { signed: true, .. }) = ctx.env.get(name) else {
            continue;
        };
        let w = rs_int_bits_signed(&ctx.env[name]).0;
        if !(8..=64).contains(&w) {
            continue;
        }
        let mut assigns = 0usize;
        let mut step_idx = None;
        let mut step_val = 0i128;
        for (idx, s) in spec.body.iter().enumerate() {
            if let RsStmt::Assign { lhs, rhs } = s
                && matches!(&lhs.kind, AstExprKind::Var(n) if n == name)
            {
                assigns += 1;
                if let AstExprKind::Binary {
                    op: AstBinaryOp::Add,
                    lhs: rl,
                    rhs: rr,
                } = &rhs.kind
                    && matches!(&rl.kind, AstExprKind::Var(n) if n == name)
                    && let AstExprKind::IntLit(k) = rr.kind
                    && k > 0
                    && k <= u128::from(i32::MAX as u32)
                {
                    step_idx = Some(idx);
                    step_val = k as i128;
                }
            }
        }
        if assigns != 1 || step_idx.is_none() {
            continue;
        }
        let mut nested_mods = 0usize;
        for (idx, s) in spec.body.iter().enumerate() {
            if Some(idx) != step_idx
                && crate::print_rs_prec::collect_mutated_rs_vars(core::slice::from_ref(s), ctx.env)
                    .contains(name)
            {
                nested_mods += 1;
            }
        }
        if nested_mods > 0 {
            continue;
        }
        let Some(dc) = spec.do_cond else {
            continue;
        };
        let AstExprKind::Binary {
            op: AstBinaryOp::Ne,
            lhs,
            rhs,
        } = &dc.kind
        else {
            continue;
        };
        let cty = crate::print_rs_expr::common_bin_ty(lhs, rhs, &AstType::Bool, ctx);
        if !is_rs_int(&cty)
            || is_rs_ptr(&cty)
            || is_rs_usize(&cty)
            || rs_int_bits_signed(&cty).0 != w
        {
            continue;
        }
        let lit_opt = if matches!(&lhs.kind, AstExprKind::Var(n) if n == name) {
            match rhs.kind {
                AstExprKind::IntLit(v) => Some(v),
                _ => None,
            }
        } else if matches!(&rhs.kind, AstExprKind::Var(n) if n == name) {
            match lhs.kind {
                AstExprKind::IntLit(v) => Some(v),
                _ => None,
            }
        } else {
            None
        };
        let Some(lv) = lit_opt else {
            continue;
        };
        let c1 = gndli_ir::sext_u128(lv & gndli_ir::bit_mask(w), w);
        if c1 > sr.lo && (c1 - sr.lo) % step_val == 0 {
            let hi = c1 - step_val;
            out.sranges.insert(name.clone(), SRange { lo: sr.lo, hi });
            let back_edges = ((c1 - sr.lo) / step_val - 1) as u128;
            crate::print_rs_bounds_loop::seed_for_range_secondaries(
                pre, spec.body, back_edges, ctx, out,
            );
            seed_sext16_secondary(pre, spec.body, back_edges, &decls, ctx, out);
            seed_signed_secondaries(pre, spec.body, back_edges, &decls, ctx, out);
        }
    }
}

fn seed_signed_secondaries(
    pre: &RsRangeState,
    body: &[RsStmt],
    max_back_edges: u128,
    decls: &BTreeMap<String, usize>,
    ctx: &RsCtx<'_>,
    out: &mut RsRangeState,
) {
    let Ok(be) = i128::try_from(max_back_edges) else {
        return;
    };
    for (name, &sr) in &pre.sranges {
        if sr.lo != sr.hi
            || ctx.addr_taken.contains(name)
            || decls.contains_key(name)
            || out.sranges.contains_key(name)
        {
            continue;
        }
        let Some(AstType::Int { signed: true, .. }) = ctx.env.get(name) else {
            continue;
        };
        let w = rs_int_bits_signed(&ctx.env[name]).0;
        if !(8..=64).contains(&w) {
            continue;
        }
        let max_s = i128::MAX >> (128 - w);
        let min_s = -max_s - 1;
        let mut writes = 0usize;
        let mut delta_step: Option<i128> = None;
        for s in body {
            if let RsStmt::Assign { lhs, rhs } = s
                && matches!(&lhs.kind, AstExprKind::Var(n) if n == name)
            {
                writes += 1;
                if let AstExprKind::Binary {
                    op: op @ (AstBinaryOp::Add | AstBinaryOp::Sub),
                    lhs: rl,
                    rhs: rr,
                } = &rhs.kind
                    && matches!(&rl.kind, AstExprKind::Var(n) if n == name)
                    && let AstExprKind::IntLit(k) = rr.kind
                    && k > 0
                    && k <= u128::from(i32::MAX as u32)
                {
                    delta_step = Some(if *op == AstBinaryOp::Add {
                        k as i128
                    } else {
                        -(k as i128)
                    });
                }
            } else if crate::print_rs_prec::collect_mutated_rs_vars(
                core::slice::from_ref(s),
                ctx.env,
            )
            .contains(name)
            {
                writes += 2;
            }
        }
        if writes == 1
            && let Some(st) = delta_step
            && let Some(tot) = be.checked_mul(st)
            && let Some(end) = sr.lo.checked_add(tot)
            && end >= min_s
            && end <= max_s
        {
            out.sranges.insert(
                name.clone(),
                SRange {
                    lo: sr.lo.min(end),
                    hi: sr.lo.max(end),
                },
            );
        }
    }
}

/// Handle `v = ((((v + step) as i32) as i64) << 48 >> 48) as u64` when `v` stays inside `0..=i16::MAX`.
fn seed_sext16_secondary(
    pre: &RsRangeState,
    body: &[RsStmt],
    max_back_edges: u128,
    decls: &BTreeMap<String, usize>,
    ctx: &RsCtx<'_>,
    out: &mut RsRangeState,
) {
    for (name, &ir) in &pre.ranges {
        if ir.lo != ir.hi
            || ctx.addr_taken.contains(name)
            || decls.contains_key(name)
            || out.ranges.contains_key(name)
        {
            continue;
        }
        let Some(w) = ctx.env.get(name).and_then(is_unsigned_int_ty) else {
            continue;
        };
        if w != 64 {
            continue;
        }
        let mut writes = 0usize;
        let mut step_opt = None;
        for s in body {
            if let RsStmt::Assign { lhs, rhs } = s
                && matches!(&lhs.kind, AstExprKind::Var(n) if n == name)
            {
                writes += 1;
                step_opt = match_sext_add_step(rhs, name);
            } else if crate::print_rs_prec::collect_mutated_rs_vars(
                core::slice::from_ref(s),
                ctx.env,
            )
            .contains(name)
            {
                writes += 2;
            }
        }
        if writes == 1
            && let Some((step, keep_bits)) = step_opt
            && let Some(delta) = max_back_edges.checked_mul(step)
            && let Some(hi) = ir.lo.checked_add(delta)
            && hi
                .checked_add(step)
                .is_some_and(|m| m < (1u128 << (keep_bits - 1)))
        {
            out.set_range(name, URange { lo: ir.lo, hi }, w);
        }
    }
}

fn match_sext_add_step(e: &AstExpr, name: &str) -> Option<(u128, u16)> {
    // Also match `(v + step) & 0xffff` (or `0xff` / `0xffff_ffff`).
    if let AstExprKind::Binary {
        op: AstBinaryOp::BitAnd,
        lhs,
        rhs,
    } = &e.kind
        && let AstExprKind::IntLit(m) = rhs.kind
        && let Some(keep) = match m {
            0xff => Some(8u16),
            0xffff => Some(16u16),
            0xffff_ffff => Some(32u16),
            _ => None,
        }
        && let AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs: al,
            rhs: ar,
        } = &lhs.kind
        && matches!(&al.kind, AstExprKind::Var(n) if n == name)
        && let AstExprKind::IntLit(step) = ar.kind
        && step > 0
        && step <= u128::from(i16::MAX as u16)
    {
        return Some((step, keep));
    }
    let mut cur = e;
    let mut min_outer_bits = 64u16;
    for _ in 0..8 {
        let AstExprKind::Cast { target, expr: inn } = &cur.kind else {
            break;
        };
        if !is_rs_int(target) || is_rs_ptr(target) || is_rs_usize(target) {
            return None;
        }
        min_outer_bits = min_outer_bits.min(rs_int_bits_signed(target).0);
        cur = inn;
    }
    let AstExprKind::Binary {
        op: AstBinaryOp::Shr,
        lhs: sl,
        rhs: sr,
    } = &cur.kind
    else {
        return None;
    };
    let AstExprKind::IntLit(k1) = sr.kind else {
        return None;
    };
    let AstExprKind::Binary {
        op: AstBinaryOp::Shl,
        lhs: il,
        rhs: ir,
    } = &sl.kind
    else {
        return None;
    };
    if !matches!(ir.kind, AstExprKind::IntLit(k2) if k2 == k1)
        || !matches!(k1, 32 | 48 | 56)
        || !is_rs_int(&sl.ty)
        || is_rs_ptr(&sl.ty)
        || !is_rs_int(&cur.ty)
        || is_rs_ptr(&cur.ty)
        || rs_int_bits_signed(&sl.ty).0 != 64
        || rs_int_bits_signed(&cur.ty).0 != 64
    {
        return None;
    }
    let keep = 64 - (k1 as u16);
    if min_outer_bits < keep {
        return None;
    }
    let mut base = il.as_ref();
    for _ in 0..8 {
        let AstExprKind::Cast { target, expr: inn } = &base.kind else {
            break;
        };
        if !is_rs_int(target)
            || is_rs_ptr(target)
            || is_rs_usize(target)
            || rs_int_bits_signed(target).0 < keep
        {
            return None;
        }
        base = inn;
    }
    let AstExprKind::Binary {
        op: AstBinaryOp::Add,
        lhs: al,
        rhs: ar,
    } = &base.kind
    else {
        return None;
    };
    if matches!(&al.kind, AstExprKind::Var(n) if n == name)
        && let AstExprKind::IntLit(step) = ar.kind
        && step > 0
        && step <= u128::from(i16::MAX as u16)
    {
        Some((step, keep))
    } else {
        None
    }
}
