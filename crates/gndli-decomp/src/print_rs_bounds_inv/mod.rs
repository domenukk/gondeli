// SPDX-License-Identifier: MIT OR Apache-2.0
//! Flow-sensitive join, signed/relational range propagation, and inductive loop-invariant
//! verification for [`crate::print_rs_bounds`] (readable `!exact_wrapping` Rust mode only).

use std::collections::BTreeMap;

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstType, AstUnaryOp};
use crate::print_rs::{RsCtx, is_rs_int, is_rs_ptr, is_rs_usize, rs_int_bits_signed};
use crate::print_rs_bounds::{
    AffineRel, RsRangeState, SRange, URange, eval_urange_in, is_unsigned_int_ty, var_unsigned_bits,
};

mod flow;
mod seed;
#[cfg(test)]
mod tests;
pub(crate) use flow::{advance_stmt_flow, seed_inductive_loop_bounds};

const MAX_SRANGE_DEPTH: usize = 16;

/// Accumulated exit states produced while abstract-interpreting a statement slice.
#[derive(Default)]
pub(crate) struct FlowExits {
    pub(crate) breaks: BTreeMap<String, RsRangeState>,
    pub(crate) conts: BTreeMap<String, RsRangeState>,
    pub(crate) unlabeled_break: Option<RsRangeState>,
    pub(crate) unlabeled_cont: Option<RsRangeState>,
    pub(crate) aborted: bool,
}

impl FlowExits {
    pub(super) fn record_break(&mut self, lbl: Option<&str>, st: RsRangeState) {
        match lbl {
            Some(l) => join_map(&mut self.breaks, l, st),
            None => join_opt(&mut self.unlabeled_break, st),
        }
    }

    pub(super) fn record_cont(&mut self, lbl: Option<&str>, st: RsRangeState) {
        match lbl {
            Some(l) => join_map(&mut self.conts, l, st),
            None => join_opt(&mut self.unlabeled_cont, st),
        }
    }
}

pub(super) fn join_map(map: &mut BTreeMap<String, RsRangeState>, key: &str, st: RsRangeState) {
    if let Some(prev) = map.get_mut(key) {
        *prev = join_states(prev, &st);
    } else {
        map.insert(key.to_string(), st);
    }
}

pub(crate) fn join_opt(acc: &mut Option<RsRangeState>, st: RsRangeState) {
    match acc {
        Some(prev) => *prev = join_states(prev, &st),
        None => *acc = Some(st),
    }
}

/// Sound pointwise join of two [`RsRangeState`]s at a control-flow merge point.
pub(crate) fn join_states(a: &RsRangeState, b: &RsRangeState) -> RsRangeState {
    let mut out = RsRangeState::default();
    for (k, ar) in &a.ranges {
        if let Some(br) = b.ranges.get(k) {
            out.ranges.insert(
                k.clone(),
                URange {
                    lo: ar.lo.min(br.lo),
                    hi: ar.hi.max(br.hi),
                },
            );
        }
    }
    for (k, ar) in &a.sranges {
        if let Some(br) = b.sranges.get(k) {
            out.sranges.insert(
                k.clone(),
                SRange {
                    lo: ar.lo.min(br.lo),
                    hi: ar.hi.max(br.hi),
                },
            );
        }
    }
    for (k, &am) in &a.ptr_min_off {
        if let Some(&bm) = b.ptr_min_off.get(k) {
            out.ptr_min_off.insert(k.clone(), am.min(bm));
        }
    }
    for (k, ao) in &a.ptr_arr_off {
        if b.ptr_arr_off.get(k) == Some(ao) {
            out.ptr_arr_off.insert(k.clone(), ao.clone());
        }
    }
    for p in &a.ge {
        if b.ge.contains(p) {
            out.ge.insert(p.clone());
        }
    }
    for p in &a.gt {
        if b.gt.contains(p) {
            out.gt.insert(p.clone());
        }
    }
    for p in &a.ptr_gt {
        if b.ptr_gt.contains(p) {
            out.ptr_gt.insert(p.clone());
        }
    }
    for (k, av) in &a.affine {
        if b.affine.get(k) == Some(av) {
            out.affine.insert(k.clone(), av.clone());
        }
    }
    for (k, av) in &a.sentinel {
        if b.sentinel.get(k) == Some(av) {
            out.sentinel.insert(k.clone(), *av);
        }
    }
    out
}

/// Propagate tightened unsigned bounds across exact non-wrapping affine relations `x == base + d`.
pub(crate) fn propagate_affine(state: &mut RsRangeState, changed_var: &str) {
    struct AffineUpdate {
        var: String,
        lo: u128,
        hi: u128,
        bits: u16,
    }
    let mut updates: Vec<AffineUpdate> = Vec::new();
    let cur = state.ranges.get(changed_var).copied();
    let Some(cr) = cur else {
        return;
    };
    for (k, rel) in &state.affine {
        if rel.bits > 64 {
            continue;
        }
        let mask = gndli_ir::bit_mask(rel.bits) as i128;
        if rel.base == changed_var {
            let nlo = (cr.lo as i128).saturating_add(rel.delta);
            let nhi = (cr.hi as i128).saturating_add(rel.delta);
            if nlo >= 0 && nhi <= mask && nlo <= nhi {
                updates.push(AffineUpdate {
                    var: k.clone(),
                    lo: nlo as u128,
                    hi: nhi as u128,
                    bits: rel.bits,
                });
            }
        } else if k == changed_var {
            let nlo = (cr.lo as i128).saturating_sub(rel.delta);
            let nhi = (cr.hi as i128).saturating_sub(rel.delta);
            if nlo >= 0 && nhi <= mask && nlo <= nhi {
                updates.push(AffineUpdate {
                    var: rel.base.clone(),
                    lo: nlo as u128,
                    hi: nhi as u128,
                    bits: rel.bits,
                });
            }
        }
    }
    for u in updates {
        state.tighten_lo(&u.var, u.lo, u.bits);
        state.tighten_hi(&u.var, u.hi, u.bits);
    }
}

fn signed_bounds(bits: u16) -> SRange {
    let max_s = i128::MAX >> (128 - bits);
    SRange {
        lo: -max_s - 1,
        hi: max_s,
    }
}

fn tighten_srange(state: &mut RsRangeState, name: &str, lo: i128, hi: i128, bits: u16) {
    if !(8..=64).contains(&bits) {
        return;
    }
    let full = signed_bounds(bits);
    let cur = state.sranges.get(name).copied().unwrap_or(full);
    let nlo = cur.lo.max(lo).max(full.lo);
    let nhi = cur.hi.min(hi).min(full.hi);
    if nlo <= nhi {
        if nlo == full.lo && nhi == full.hi {
            state.sranges.remove(name);
        } else {
            state
                .sranges
                .insert(name.to_string(), SRange { lo: nlo, hi: nhi });
        }
    }
}

/// Evaluate a sound inclusive signed range for `expr` when it has signed integer type `<= 64` bits.
pub(crate) fn eval_srange(
    expr: &AstExpr,
    bits: u16,
    ctx: &RsCtx<'_>,
    depth: usize,
) -> Option<SRange> {
    if depth > MAX_SRANGE_DEPTH || !(8..=64).contains(&bits) {
        return None;
    }
    let full = signed_bounds(bits);
    if let AstExprKind::IntLit(v) = expr.kind {
        let sv = gndli_ir::sext_u128(v & gndli_ir::bit_mask(bits), bits);
        return Some(SRange { lo: sv, hi: sv });
    }
    let et = ctx.effective_ty(expr);
    if et != expr.ty || !is_rs_int(&et) || is_rs_ptr(&et) || is_rs_usize(&et) {
        return None;
    }
    let (eb, es) = rs_int_bits_signed(&et);
    if !es {
        let ur = eval_urange_in(expr, eb, ctx, depth + 1)?;
        if ur.hi <= full.hi as u128 {
            return Some(SRange {
                lo: ur.lo as i128,
                hi: ur.hi as i128,
            });
        }
        return None;
    }
    if eb > bits {
        return None;
    }
    match &expr.kind {
        AstExprKind::Var(n) if !ctx.addr_taken.contains(n) => ctx
            .ranges
            .sranges
            .get(n)
            .copied()
            .or_else(|| Some(signed_bounds(eb))),
        AstExprKind::Cast { expr: inn, .. } => eval_srange(inn, eb, ctx, depth + 1),
        AstExprKind::Binary { op, lhs, rhs } => {
            let lr = eval_srange(lhs, eb, ctx, depth + 1)?;
            let rr = eval_srange(rhs, eb, ctx, depth + 1)?;
            let efull = signed_bounds(eb);
            let (lo, hi) = match op {
                AstBinaryOp::Add => (lr.lo.checked_add(rr.lo)?, lr.hi.checked_add(rr.hi)?),
                AstBinaryOp::Sub => (lr.lo.checked_sub(rr.hi)?, lr.hi.checked_sub(rr.lo)?),
                _ => return None,
            };
            if lo >= efull.lo && hi <= efull.hi {
                Some(SRange { lo, hi })
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Record `gt`, `affine`, `sranges`, and `ptr_min_off` facts after `name = rhs` (with `state`
/// already having killed `name` and set `state.ranges[name]`).
pub(crate) fn record_assign_extras(
    name: &str,
    var_ty: &AstType,
    rhs: Option<&AstExpr>,
    pre: &RsRangeState,
    state: &mut RsRangeState,
    ctx: &RsCtx<'_>,
) {
    if ctx.addr_taken.contains(name) {
        return;
    }
    let Some(e) = rhs else {
        return;
    };
    if let AstType::Int { signed: true, .. } = var_ty {
        let w = rs_int_bits_signed(var_ty).0;
        if let Some(sr) = eval_srange(e, w, ctx, 0) {
            let full = signed_bounds(w);
            if sr != full {
                state.sranges.insert(name.to_string(), sr);
            }
        }
        return;
    }
    if is_rs_ptr(var_ty) && !matches!(var_ty, AstType::Array { .. }) {
        if let Some(mo) = eval_ptr_min_off(e, var_ty, pre, ctx)
            && mo > 0
        {
            state.ptr_min_off.insert(name.to_string(), mo);
        }
        if let Some(ao) = seed::eval_ptr_arr_off(e, var_ty, pre, ctx) {
            state.ptr_arr_off.insert(name.to_string(), ao);
        }
        return;
    }
    let Some(w) = unsigned_bits_ctx(var_ty, ctx).filter(|&b| (8..=64).contains(&b)) else {
        return;
    };
    let mask = gndli_ir::bit_mask(w);
    if let AstExprKind::Var(src) = &e.kind
        && src != name
        && var_unsigned_bits(src, e, ctx) == Some(w)
    {
        let mut add_gt = Vec::new();
        for (a, b) in &pre.gt {
            if a == src && b != name {
                add_gt.push((name.to_string(), b.clone()));
            } else if b == src && a != name {
                add_gt.push((a.clone(), name.to_string()));
            }
        }
        state.gt.extend(add_gt);
        return;
    }
    if let AstExprKind::Binary {
        op: op @ (AstBinaryOp::Add | AstBinaryOp::Sub),
        lhs,
        rhs: rr,
    } = &e.kind
        && let AstExprKind::Var(src) = &lhs.kind
        && var_unsigned_bits(src, lhs, ctx) == Some(w)
        && let AstExprKind::IntLit(c) = rr.kind
        && c > 0
        && c <= mask
    {
        let sr = pre
            .ranges
            .get(src)
            .copied()
            .unwrap_or_else(|| URange::full(w));
        if *op == AstBinaryOp::Add {
            if c == 1 {
                // `z > src` implies `z >= src + 1` (and `src < z <= mask`, so no overflow).
                for (z, y) in &pre.gt {
                    if y == src && z != name {
                        state.ge.insert((z.clone(), name.to_string()));
                    }
                }
            }
            if src != name && sr.hi.checked_add(c).is_some_and(|s| s <= mask) {
                state.affine.insert(
                    name.to_string(),
                    AffineRel {
                        base: src.clone(),
                        delta: c as i128,
                        bits: w,
                    },
                );
            }
        } else if src != name && sr.lo >= c {
            state.affine.insert(
                name.to_string(),
                AffineRel {
                    base: src.clone(),
                    delta: -(c as i128),
                    bits: w,
                },
            );
        }
    }
}

pub(crate) fn unsigned_bits_ctx(ty: &AstType, ctx: &RsCtx<'_>) -> Option<u16> {
    if is_rs_usize(ty) {
        (ctx.opts.ptr_bits == 32 || ctx.opts.ptr_bits == 64).then(|| ctx.usize_bits())
    } else {
        is_unsigned_int_ty(ty)
    }
}

fn eval_ptr_min_off(
    e: &AstExpr,
    dst_ty: &AstType,
    pre: &RsRangeState,
    ctx: &RsCtx<'_>,
) -> Option<u64> {
    let dst_b = crate::print_rs_prec::rs_pointee_bytes(dst_ty);
    let mut cur = e;
    if let AstExprKind::Cast { target, expr: inn } = &cur.kind
        && is_rs_ptr(target)
    {
        let it = ctx.effective_ty(inn);
        if is_rs_ptr(&it) && dst_b.is_some() && crate::print_rs_prec::rs_pointee_bytes(&it) == dst_b
        {
            cur = inn;
        }
    }
    match &cur.kind {
        AstExprKind::Var(n) if !ctx.addr_taken.contains(n) => {
            if crate::print_rs_expr::rs_types_same(&ctx.effective_ty(cur), dst_ty) {
                pre.ptr_min_off.get(n).copied()
            } else {
                None
            }
        }
        AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            arg,
        } => {
            let AstExprKind::Index { base, index } = &arg.kind else {
                return None;
            };
            let bty = ctx.effective_ty(base);
            let same_elem = match (&bty, dst_ty) {
                (AstType::Array { elem, .. }, AstType::Ptr { pointee, .. })
                | (AstType::Ptr { pointee: elem, .. }, AstType::Ptr { pointee, .. }) => {
                    crate::print_rs_expr::rs_types_same(elem, pointee)
                        || (dst_b.is_some()
                            && crate::print_rs_prec::rs_pointee_bytes(&bty) == dst_b)
                }
                _ => false,
            };
            if !same_elem {
                return None;
            }
            let ub = ctx.usize_bits();
            let isize_max = (1u128 << (ub - 1)) - 1;
            if let AstExprKind::Var(bn) = &base.kind
                && matches!(bty, AstType::Ptr { .. })
                && let Some(&bm) = pre.ptr_min_off.get(bn)
            {
                if let AstExprKind::IntLit(v) = index.kind {
                    if !is_rs_int(&index.ty) || is_rs_ptr(&index.ty) {
                        return None;
                    }
                    let (ib, is_) = ctx.int_bits_signed(&index.ty);
                    let masked = v & gndli_ir::bit_mask(ib);
                    if is_ {
                        let sv = gndli_ir::sext_u128(masked, ib);
                        if sv < 0 {
                            let Ok(k) = u64::try_from(sv.unsigned_abs()) else {
                                return None;
                            };
                            return bm.checked_sub(k);
                        }
                        let uv = sv as u128;
                        return (uv <= isize_max).then(|| bm.saturating_add(uv as u64));
                    }
                    return (masked <= isize_max).then(|| bm.saturating_add(masked as u64));
                }
                if let Some(ir) = eval_urange_in(index, ub, ctx, 0)
                    && ir.hi <= isize_max
                {
                    return Some(bm.saturating_add(ir.lo as u64));
                }
                return None;
            }
            if let AstType::Array { len, .. } = bty {
                if let AstExprKind::IntLit(v) = index.kind {
                    if !is_rs_int(&index.ty) || is_rs_ptr(&index.ty) {
                        return None;
                    }
                    let (ib, is_) = ctx.int_bits_signed(&index.ty);
                    let masked = v & gndli_ir::bit_mask(ib);
                    if is_ && gndli_ir::sext_u128(masked, ib) < 0 {
                        return None;
                    }
                    return (masked > 0 && masked <= u128::from(len) && masked <= isize_max)
                        .then_some(masked as u64);
                }
                if let Some(ir) = eval_urange_in(index, ub, ctx, 0)
                    && ir.lo > 0
                    && ir.hi <= u128::from(len)
                    && ir.hi <= isize_max
                {
                    return Some(ir.lo as u64);
                }
            }
            None
        }
        AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs,
            rhs,
        } => {
            let bp = crate::print_rs_cast::peel_to_rs_ptr_strict(lhs, ctx)?;
            let AstExprKind::Var(bn) = &bp.kind else {
                return None;
            };
            let &bm = pre.ptr_min_off.get(bn)?;
            if !crate::print_rs_expr::rs_types_same(&ctx.effective_ty(bp), dst_ty) {
                return None;
            }
            let AstExprKind::IntLit(k) = rhs.kind else {
                return None;
            };
            if k > 64 {
                return None;
            }
            if let Some(eb) = dst_b.filter(|&b| b > 0) {
                return Some(bm.saturating_add((k as u64) / eb));
            }
            // Match `try_emit_rs_ptr_arith`'s element-stride `.add(1)` marker on struct pointers.
            if k == 1
                && core::ptr::eq(bp, lhs.as_ref())
                && !lhs.ty.is_ptr()
                && matches!(dst_ty, AstType::Ptr { pointee, .. } if matches!(pointee.as_ref(), AstType::Named { .. }))
            {
                return Some(bm.saturating_add(1));
            }
            None
        }
        _ => None,
    }
}

/// Extra condition refinements for signed ranges, `(uW as iW) cmp 0`, `(iW as uW) < K`,
/// pointer ordering `p > q`, `x + c cmp K`, and `sentinel` elimination.
pub(crate) fn refine_cond_extras(
    eff: AstBinaryOp,
    lhs: &AstExpr,
    rhs: &AstExpr,
    state: &mut RsRangeState,
    ctx: &RsCtx<'_>,
) {
    // Pointer strict ordering `p > q` / `p < q` (non-narrowing, unsigned, non-array).
    let op_ty = crate::print_rs_expr::common_bin_ty(lhs, rhs, &AstType::Bool, ctx);
    if let (Some(lp), Some(rp)) = (
        crate::print_rs_cast::peel_to_rs_ptr_strict(lhs, ctx),
        crate::print_rs_cast::peel_to_rs_ptr_strict(rhs, ctx),
    ) && !matches!(ctx.effective_ty(lp), AstType::Array { .. })
        && !matches!(ctx.effective_ty(rp), AstType::Array { .. })
        && is_rs_int(&op_ty)
        && ctx.int_bits_signed(&op_ty) == (64, false)
        && let (AstExprKind::Var(ln), AstExprKind::Var(rn)) = (&lp.kind, &rp.kind)
        && !ctx.addr_taken.contains(ln)
        && !ctx.addr_taken.contains(rn)
        && ln != rn
    {
        match eff {
            AstBinaryOp::Gt => {
                state.ptr_gt.insert((ln.clone(), rn.clone()));
            }
            AstBinaryOp::Lt => {
                state.ptr_gt.insert((rn.clone(), ln.clone()));
            }
            _ => {}
        }
        return;
    }
    if !is_rs_int(&op_ty) || is_rs_ptr(&op_ty) {
        return;
    }
    let (w, is_signed) = ctx.int_bits_signed(&op_ty);
    if !(8..=64).contains(&w) {
        return;
    }
    if is_signed {
        let full = signed_bounds(w);
        if let AstExprKind::IntLit(v) = rhs.kind {
            let c = gndli_ir::sext_u128(v & gndli_ir::bit_mask(w), w);
            if let AstExprKind::Var(ln) = &lhs.kind
                && !ctx.addr_taken.contains(ln)
                && ctx.effective_ty(lhs) == lhs.ty
                && rs_int_bits_signed(&lhs.ty) == (w, true)
            {
                match eff {
                    AstBinaryOp::Eq => tighten_srange(state, ln, c, c, w),
                    AstBinaryOp::Lt if c > full.lo => tighten_srange(state, ln, full.lo, c - 1, w),
                    AstBinaryOp::Le => tighten_srange(state, ln, full.lo, c, w),
                    AstBinaryOp::Gt if c < full.hi => tighten_srange(state, ln, c + 1, full.hi, w),
                    AstBinaryOp::Ge => tighten_srange(state, ln, c, full.hi, w),
                    _ => {}
                }
            } else if c == 0
                && let AstExprKind::Cast { target, expr: inn } = &lhs.kind
                && is_rs_int(target)
                && !is_rs_ptr(target)
                && !is_rs_usize(target)
                && ctx.int_bits_signed(target) == (w, true)
                && let AstExprKind::Var(un) = &inn.kind
                && var_unsigned_bits(un, inn, ctx) == Some(w)
            {
                let sign_bit = 1u128 << (w - 1);
                match eff {
                    AstBinaryOp::Lt => state.tighten_lo(un, sign_bit, w),
                    AstBinaryOp::Ge => state.tighten_hi(un, sign_bit - 1, w),
                    AstBinaryOp::Gt => {
                        state.tighten_lo(un, 1, w);
                        state.tighten_hi(un, sign_bit - 1, w);
                    }
                    _ => {}
                }
                propagate_affine(state, un);
            }
        }
        return;
    }
    let mask = gndli_ir::bit_mask(w);
    // `(x_iW as uW) < K` / `<= K` where `K <= iW::MAX`.
    if let AstExprKind::Cast { target, expr: inn } = &lhs.kind
        && is_rs_int(target)
        && !is_rs_ptr(target)
        && !is_rs_usize(target)
        && ctx.int_bits_signed(target) == (w, false)
        && let AstExprKind::Var(sn) = &inn.kind
        && !ctx.addr_taken.contains(sn)
        && ctx.effective_ty(inn) == inn.ty
        && is_rs_int(&inn.ty)
        && !is_rs_ptr(&inn.ty)
        && ctx.int_bits_signed(&inn.ty) == (w, true)
        && let AstExprKind::IntLit(v) = rhs.kind
    {
        let k = v & mask;
        let max_s = signed_bounds(w).hi as u128;
        match eff {
            AstBinaryOp::Lt if k > 0 && k - 1 <= max_s => {
                tighten_srange(state, sn, 0, (k - 1) as i128, w);
            }
            AstBinaryOp::Le if k <= max_s => {
                tighten_srange(state, sn, 0, k as i128, w);
            }
            _ => {}
        }
    }
    // `x + c cmp K` (unsigned): `==`/`!=` is a bijection mod `2^w`; ordered when non-wrapping.
    let add_pair = if let AstExprKind::IntLit(k) = rhs.kind {
        Some((lhs, eff, k & mask))
    } else if let AstExprKind::IntLit(k) = lhs.kind {
        let fl = match eff {
            AstBinaryOp::Lt => AstBinaryOp::Gt,
            AstBinaryOp::Le => AstBinaryOp::Ge,
            AstBinaryOp::Gt => AstBinaryOp::Lt,
            AstBinaryOp::Ge => AstBinaryOp::Le,
            other => other,
        };
        Some((rhs, fl, k & mask))
    } else {
        None
    };
    if let Some((ae, aop, k)) = add_pair
        && let AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs: al,
            rhs: ar,
        } = &ae.kind
        && let AstExprKind::Var(xn) = &al.kind
        && var_unsigned_bits(xn, al, ctx) == Some(w)
        && let AstExprKind::IntLit(cv) = ar.kind
    {
        let c = cv & mask;
        let cur = state
            .ranges
            .get(xn)
            .copied()
            .unwrap_or_else(|| URange::full(w));
        match aop {
            AstBinaryOp::Eq => {
                let want = k.wrapping_sub(c) & mask;
                state.tighten_lo(xn, want, w);
                state.tighten_hi(xn, want, w);
                propagate_affine(state, xn);
            }
            AstBinaryOp::Ne => {
                let excl = k.wrapping_sub(c) & mask;
                if excl == cur.lo && excl < mask {
                    state.tighten_lo(xn, excl + 1, w);
                } else if excl == cur.hi && excl > 0 {
                    state.tighten_hi(xn, excl - 1, w);
                }
                propagate_affine(state, xn);
            }
            AstBinaryOp::Lt if cur.hi.checked_add(c).is_some_and(|s| s <= mask) && k > c => {
                state.tighten_hi(xn, k - c - 1, w);
                propagate_affine(state, xn);
            }
            AstBinaryOp::Le if cur.hi.checked_add(c).is_some_and(|s| s <= mask) && k >= c => {
                state.tighten_hi(xn, k - c, w);
                propagate_affine(state, xn);
            }
            AstBinaryOp::Ge if cur.hi.checked_add(c).is_some_and(|s| s <= mask) && k >= c => {
                state.tighten_lo(xn, k - c, w);
                propagate_affine(state, xn);
            }
            AstBinaryOp::Gt
                if cur.hi.checked_add(c).is_some_and(|s| s <= mask) && k >= c && k - c < mask =>
            {
                state.tighten_lo(xn, k - c + 1, w);
                propagate_affine(state, xn);
            }
            _ => {}
        }
    }
    // Propagate `gt` and `sentinel` for `Var` comparisons.
    if let AstExprKind::Var(ln) = &lhs.kind
        && var_unsigned_bits(ln, lhs, ctx) == Some(w)
    {
        if eff == AstBinaryOp::Ne
            && let AstExprKind::IntLit(v) = rhs.kind
            && let Some(sr) = state.sentinel.get(ln).copied()
            && (v & mask) == sr.sentinel
        {
            state.sentinel.remove(ln);
            state.tighten_lo(ln, sr.inner.lo, w);
            state.tighten_hi(ln, sr.inner.hi, w);
        }
        propagate_affine(state, ln);
    }
    if let AstExprKind::Var(rn) = &rhs.kind
        && var_unsigned_bits(rn, rhs, ctx) == Some(w)
    {
        if eff == AstBinaryOp::Ne
            && let AstExprKind::IntLit(v) = lhs.kind
            && let Some(sr) = state.sentinel.get(rn).copied()
            && (v & mask) == sr.sentinel
        {
            state.sentinel.remove(rn);
            state.tighten_lo(rn, sr.inner.lo, w);
            state.tighten_hi(rn, sr.inner.hi, w);
        }
        propagate_affine(state, rn);
    }
}

/// Return `true` when `lhs - rhs` is a pointer-address subtraction proven non-underflowing via
/// `ptr_gt` (e.g. `p as u64 - q as u64` or `(p as u64 - q as u64) - 1` under `if p > q`).
pub(crate) fn ptr_sub_cannot_underflow(
    lhs: &AstExpr,
    rhs: &AstExpr,
    w: u16,
    ctx: &RsCtx<'_>,
) -> bool {
    if w != 64 {
        return false;
    }
    let is_ptr_gt_pair = |a: &AstExpr, b: &AstExpr| -> bool {
        let (Some(lp), Some(rp)) = (
            crate::print_rs_cast::peel_to_rs_ptr_strict(a, ctx),
            crate::print_rs_cast::peel_to_rs_ptr_strict(b, ctx),
        ) else {
            return false;
        };
        if matches!(ctx.effective_ty(lp), AstType::Array { .. })
            || matches!(ctx.effective_ty(rp), AstType::Array { .. })
        {
            return false;
        }
        let (AstExprKind::Var(ln), AstExprKind::Var(rn)) = (&lp.kind, &rp.kind) else {
            return false;
        };
        ctx.ranges.ptr_gt.contains(&(ln.clone(), rn.clone()))
    };
    if is_ptr_gt_pair(lhs, rhs) {
        return true;
    }
    if matches!(rhs.kind, AstExprKind::IntLit(1))
        && let AstExprKind::Binary {
            op: AstBinaryOp::Sub,
            lhs: sl,
            rhs: sr,
        } = &lhs.kind
    {
        return is_ptr_gt_pair(sl, sr);
    }
    false
}

/// Narrowed readable Rust comparison operands & common type.
pub(crate) struct NarrowCmp<'a> {
    pub(crate) lhs: &'a AstExpr,
    pub(crate) rhs: &'a AstExpr,
    pub(crate) ty: AstType,
}

/// Match redundant widening casts on a readable Rust comparison (`(a as u32) == (b as u32)` when
/// both are `u8`, or `(x as u32) != 1` when `x` is `i32`).
pub(crate) fn narrow_rs_cmp<'a>(
    op: AstBinaryOp,
    lhs: &'a AstExpr,
    rhs: &'a AstExpr,
    ctx: &RsCtx<'_>,
) -> Option<NarrowCmp<'a>> {
    if !matches!(
        op,
        AstBinaryOp::Eq
            | AstBinaryOp::Ne
            | AstBinaryOp::Lt
            | AstBinaryOp::Le
            | AstBinaryOp::Gt
            | AstBinaryOp::Ge
    ) {
        return None;
    }
    let usize_known = ctx.opts.ptr_bits == 32 || ctx.opts.ptr_bits == 64;
    let peel_zext = |e: &'a AstExpr| -> (&'a AstExpr, AstType) {
        if let AstExprKind::Cast { target, expr: inn } = &e.kind
            && !matches!(inn.kind, AstExprKind::IntLit(_))
            && is_rs_int(target)
            && !is_rs_ptr(target)
            && (usize_known || !is_rs_usize(target))
        {
            let it = ctx.effective_ty(inn);
            if is_rs_int(&it) && !is_rs_ptr(&it) && (usize_known || !is_rs_usize(&it)) {
                let (tb, ts) = ctx.int_bits_signed(target);
                let (ib, is_) = ctx.int_bits_signed(&it);
                if !is_ && !ts && ib < tb {
                    return (inn, it);
                }
            }
        }
        (e, ctx.effective_ty(e))
    };
    let (le, lt) = peel_zext(lhs);
    let (re, rt) = peel_zext(rhs);
    if is_rs_int(&lt) && !is_rs_ptr(&lt) && !is_rs_ptr(&rt) && (usize_known || !is_rs_usize(&lt)) {
        let (lb, ls) = ctx.int_bits_signed(&lt);
        if is_rs_int(&rt) && (usize_known || !is_rs_usize(&rt)) {
            let (rb, rs) = ctx.int_bits_signed(&rt);
            if lb == rb
                && ls == rs
                && is_rs_usize(&lt) == is_rs_usize(&rt)
                && (!core::ptr::eq(le, lhs) || !core::ptr::eq(re, rhs))
            {
                return Some(NarrowCmp {
                    lhs: le,
                    rhs: re,
                    ty: lt,
                });
            }
        }
        if let AstExprKind::IntLit(v) = rhs.kind
            && !ls
            && !matches!(le.kind, AstExprKind::IntLit(_))
            && is_rs_int(&rhs.ty)
            && !is_rs_ptr(&rhs.ty)
            && {
                let cty = crate::print_rs_expr::common_bin_ty(lhs, rhs, &AstType::Bool, ctx);
                let (cw, cs) = ctx.int_bits_signed(&cty);
                !cs && (usize_known || !is_rs_usize(&cty))
                    && (v & gndli_ir::bit_mask(cw)) <= gndli_ir::bit_mask(lb)
            }
            && (!core::ptr::eq(le, lhs) || ctx.int_bits_signed(&rhs.ty).0 > lb)
        {
            return Some(NarrowCmp {
                lhs: le,
                rhs,
                ty: lt,
            });
        }
    }
    // Also peel signed widening (`sext`) when both sides match signed width or peer is a fitting literal.
    let peel_sext = |e: &'a AstExpr| -> (&'a AstExpr, AstType) {
        if let AstExprKind::Cast { target, expr: inn } = &e.kind
            && !matches!(inn.kind, AstExprKind::IntLit(_))
            && let AstType::Int {
                bits: tb,
                signed: true,
            } = *target
        {
            let it = ctx.effective_ty(inn);
            if let AstType::Int {
                bits: ib,
                signed: true,
            } = it
                && ib < tb
            {
                return (inn, it);
            }
        }
        (e, ctx.effective_ty(e))
    };
    let (sle, slt) = peel_sext(lhs);
    let (sre, srt) = peel_sext(rhs);
    let cmp_ty = crate::print_rs_expr::common_bin_ty(lhs, rhs, &AstType::Bool, ctx);
    let (cmp_w, cmp_signed) = ctx.int_bits_signed(&cmp_ty);
    let lit_fits_signed = |e: &AstExpr, bits: u16| -> bool {
        let AstExprKind::IntLit(v) = e.kind else {
            return false;
        };
        if bits == 0 || bits > 128 || !is_rs_int(&cmp_ty) || is_rs_ptr(&cmp_ty) {
            return false;
        }
        let masked = v & gndli_ir::bit_mask(cmp_w);
        let sv = if cmp_signed {
            gndli_ir::sext_u128(masked, cmp_w)
        } else if masked <= i128::MAX as u128 {
            masked as i128
        } else {
            return false;
        };
        let max_s = i128::MAX >> (128 - bits);
        let min_s = -max_s - 1;
        (min_s..=max_s).contains(&sv)
    };
    if let AstType::Int {
        bits: lb,
        signed: true,
    } = slt
    {
        if slt == srt && (!core::ptr::eq(sle, lhs) || !core::ptr::eq(sre, rhs)) {
            return Some(NarrowCmp {
                lhs: sle,
                rhs: sre,
                ty: slt,
            });
        }
        let rhs_signed_lit =
            is_rs_int(&rhs.ty) && !is_rs_ptr(&rhs.ty) && ctx.int_bits_signed(&rhs.ty).1;
        if !core::ptr::eq(sle, lhs)
            && (matches!(op, AstBinaryOp::Eq | AstBinaryOp::Ne) || (cmp_signed && rhs_signed_lit))
            && lit_fits_signed(rhs, lb)
        {
            return Some(NarrowCmp {
                lhs: sle,
                rhs,
                ty: slt,
            });
        }
    }
    if is_rs_int(&rt)
        && !is_rs_ptr(&rt)
        && (usize_known || !is_rs_usize(&rt))
        && !ctx.int_bits_signed(&rt).1
        && !matches!(re.kind, AstExprKind::IntLit(_))
        && let AstExprKind::IntLit(v) = lhs.kind
        && is_rs_int(&lhs.ty)
        && !is_rs_ptr(&lhs.ty)
        && !cmp_signed
        && (usize_known || !is_rs_usize(&cmp_ty))
        && (v & gndli_ir::bit_mask(cmp_w)) <= gndli_ir::bit_mask(ctx.int_bits_signed(&rt).0)
        && (!core::ptr::eq(re, rhs) || ctx.int_bits_signed(&lhs.ty).0 > ctx.int_bits_signed(&rt).0)
    {
        return Some(NarrowCmp {
            lhs,
            rhs: re,
            ty: rt,
        });
    }
    // `(x: i32) as u32 == K` where `0 <= K <= i32::MAX` -> `x == K`.
    if matches!(op, AstBinaryOp::Eq | AstBinaryOp::Ne)
        && let AstExprKind::Cast { target, expr: inn } = &lhs.kind
        && let AstType::Int {
            bits: tb,
            signed: false,
        } = *target
        && let it @ AstType::Int {
            bits: ib,
            signed: true,
        } = ctx.effective_ty(inn)
        && tb == ib
        && (1..=128).contains(&ib)
        && let AstExprKind::IntLit(v) = rhs.kind
        && v <= (i128::MAX >> (128 - ib)) as u128
    {
        return Some(NarrowCmp {
            lhs: inn,
            rhs,
            ty: it,
        });
    }
    // Injective sign-extension on `==`/`!=`: `(a_iK as uW) == (b_iK as uW)` -> `a == b`,
    // `a_iK == (b_iK as uW)` -> `a == b`, and `(a_uK as iK as uW) == (b_uK as iK as uW)` -> `a == b`.
    if matches!(op, AstBinaryOp::Eq | AstBinaryOp::Ne)
        && is_rs_int(&cmp_ty)
        && !is_rs_ptr(&cmp_ty)
        && (usize_known || !is_rs_usize(&cmp_ty))
        && cmp_w > 0
    {
        let cw = cmp_w;
        let peel_sext_to_any = |e: &'a AstExpr| -> Option<(&'a AstExpr, u16, bool)> {
            let et = ctx.effective_ty(e);
            if !is_rs_int(&et) || is_rs_ptr(&et) || (!usize_known && is_rs_usize(&et)) {
                return None;
            }
            let (eb, es) = ctx.int_bits_signed(&et);
            // If `e` is narrower than `cw` and unsigned, coercing to `cw` zero-extends (not sext!).
            if eb < cw && !es {
                return None;
            }
            let mut cur = e;
            let mut saw_wide = false;
            for _ in 0..3 {
                let AstExprKind::Cast { target, expr: inn } = &cur.kind else {
                    break;
                };
                if matches!(inn.kind, AstExprKind::IntLit(_)) {
                    break;
                }
                if !is_rs_int(target) || is_rs_ptr(target) || (!usize_known && is_rs_usize(target))
                {
                    return None;
                }
                let it = ctx.effective_ty(inn);
                if !is_rs_int(&it) || is_rs_ptr(&it) || (!usize_known && is_rs_usize(&it)) {
                    return None;
                }
                let (tb, _) = ctx.int_bits_signed(target);
                let (ib, is_) = ctx.int_bits_signed(&it);
                if ib < tb && is_ {
                    saw_wide = true;
                    cur = inn;
                } else if ib == tb && saw_wide {
                    cur = inn;
                } else {
                    break;
                }
            }
            if matches!(cur.kind, AstExprKind::IntLit(_)) {
                return None;
            }
            let ct = ctx.effective_ty(cur);
            if !is_rs_int(&ct) || is_rs_ptr(&ct) || is_rs_usize(&ct) {
                return None;
            }
            let (cb, cs) = ctx.int_bits_signed(&ct);
            if saw_wide {
                Some((cur, cb, true))
            } else if cs && cb < cw {
                Some((cur, cb, false))
            } else {
                None
            }
        };
        if let (Some((la, lw, lwide)), Some((ra, rw, rwide))) =
            (peel_sext_to_any(lhs), peel_sext_to_any(rhs))
            && (lwide || rwide)
            && lw == rw
            && matches!(lw, 8 | 16 | 32)
        {
            let lat = ctx.effective_ty(la);
            let rat = ctx.effective_ty(ra);
            let ty = if !rs_int_bits_signed(&lat).1 && !rs_int_bits_signed(&rat).1 {
                AstType::uint(lw)
            } else {
                AstType::sint(lw)
            };
            return Some(NarrowCmp {
                lhs: la,
                rhs: ra,
                ty,
            });
        }
    }
    None
}
