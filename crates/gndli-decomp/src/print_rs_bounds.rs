// SPDX-License-Identifier: MIT OR Apache-2.0
//! Sound exact `u128` unsigned interval analysis and flow-sensitive relation tracking for
//! readable (`!exact_wrapping`) Rust emission.
//!
//! Proves when unsigned `+`, `-`, and `*` cannot overflow or underflow the target bit width in
//! either debug or release Rust, letting [`crate::print_rs`] emit idiomatic `+`/`-`/`*`/`+=`/`-=`
//! without weakening debug-mode overflow safety. Never used when `exact_wrapping == true`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstType, AstUnaryOp};
use crate::print_rs::{RsCtx, rs_int_bits_signed};
use crate::print_rs_readable::has_stale_var_ty;
use crate::rust_goto_lower::RsStmt;

const MAX_DEPTH: usize = 32;

/// Inclusive unsigned integer interval `[lo, hi]` (`lo <= hi`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct URange {
    pub(crate) lo: u128,
    pub(crate) hi: u128,
}

impl URange {
    pub(crate) const fn full(bits: u16) -> Self {
        Self {
            lo: 0,
            hi: gndli_ir::bit_mask(bits),
        }
    }

    pub(crate) const fn point(v: u128) -> Self {
        Self { lo: v, hi: v }
    }
}

/// Flow-sensitive interval & ordering facts at the current statement point in readable Rust.
#[derive(Clone, Debug, Default)]
pub(crate) struct RsRangeState {
    pub(crate) ranges: BTreeMap<String, URange>,
    /// Pairs `(a, b)` where unsigned `a >= b` (same bit width) is proven true here.
    pub(crate) ge: BTreeSet<(String, String)>,
    /// Pairs `(a, b)` where unsigned `a > b` (same bit width) is proven true here.
    pub(crate) gt: BTreeSet<(String, String)>,
    /// Pairs `(p, q)` where pointer `p > q` (by address) is proven true here.
    pub(crate) ptr_gt: BTreeSet<(String, String)>,
    /// Pointer locals proven to lie at least `k` elements past the start of an array/object.
    pub(crate) ptr_min_off: BTreeMap<String, u64>,
    /// Pointer locals proven equal to `&arr[idx]` on a same-element-type local `Array`.
    pub(crate) ptr_arr_off: BTreeMap<String, PtrArrOff>,
    /// Inclusive signed integer intervals `[lo, hi]` for signed locals/params.
    pub(crate) sranges: BTreeMap<String, SRange>,
    /// `x -> (y, delta)` when `x == y - 1` (delta = -1) or `x == y + c` (non-overflowing).
    pub(crate) affine: BTreeMap<String, AffineRel>,
    /// `x -> (sentinel, inner)` when `x` is proven in `inner ∪ {sentinel}` (e.g. `best = -1` loop).
    pub(crate) sentinel: BTreeMap<String, SentinelRange>,
}

/// Exact element-offset provenance `ptr == &arr[idx]` for a local `AstType::Array`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PtrArrOff {
    pub(crate) arr: String,
    pub(crate) idx: u64,
}

/// Inclusive signed integer interval `[lo, hi]` (`lo <= hi`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SRange {
    pub(crate) lo: i128,
    pub(crate) hi: i128,
}

/// Exact non-wrapping affine relation `var == base + delta` at unsigned width `bits`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AffineRel {
    pub(crate) base: String,
    pub(crate) delta: i128,
    pub(crate) bits: u16,
}

/// Disjoint-sentinel range `inner ∪ {sentinel}` for `best = u32::MAX; for i in 0..n { ... }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SentinelRange {
    pub(crate) sentinel: u128,
    pub(crate) inner: URange,
}

impl RsRangeState {
    pub(crate) fn kill_var(&mut self, name: &str) {
        self.ranges.remove(name);
        self.sranges.remove(name);
        self.ptr_min_off.remove(name);
        self.ptr_arr_off.remove(name);
        self.ptr_arr_off.retain(|_, v| v.arr != name);
        self.sentinel.remove(name);
        self.ge.retain(|(a, b)| a != name && b != name);
        self.gt.retain(|(a, b)| a != name && b != name);
        self.ptr_gt.retain(|(a, b)| a != name && b != name);
        self.affine.retain(|k, v| k != name && v.base != name);
    }

    pub(crate) fn kill_all(&mut self, names: &BTreeSet<String>) {
        if names.is_empty() {
            return;
        }
        self.ranges.retain(|k, _| !names.contains(k));
        self.sranges.retain(|k, _| !names.contains(k));
        self.ptr_min_off.retain(|k, _| !names.contains(k));
        self.sentinel.retain(|k, _| !names.contains(k));
        self.ge
            .retain(|(a, b)| !names.contains(a) && !names.contains(b));
        self.gt
            .retain(|(a, b)| !names.contains(a) && !names.contains(b));
        self.ptr_gt
            .retain(|(a, b)| !names.contains(a) && !names.contains(b));
        self.affine
            .retain(|k, v| !names.contains(k) && !names.contains(&v.base));
    }

    pub(crate) fn set_range(&mut self, name: &str, r: URange, bits: u16) {
        let mask = gndli_ir::bit_mask(bits);
        let lo = r.lo.min(mask);
        let hi = r.hi.min(mask);
        if lo == 0 && hi == mask {
            self.ranges.remove(name);
        } else if lo <= hi {
            self.ranges.insert(name.to_string(), URange { lo, hi });
        }
    }

    pub(crate) fn tighten_lo(&mut self, name: &str, lo: u128, bits: u16) {
        let cur = self
            .ranges
            .get(name)
            .copied()
            .unwrap_or_else(|| URange::full(bits));
        let nlo = cur.lo.max(lo);
        if nlo <= cur.hi {
            self.set_range(
                name,
                URange {
                    lo: nlo,
                    hi: cur.hi,
                },
                bits,
            );
        }
    }

    pub(crate) fn tighten_hi(&mut self, name: &str, hi: u128, bits: u16) {
        let cur = self
            .ranges
            .get(name)
            .copied()
            .unwrap_or_else(|| URange::full(bits));
        let nhi = cur.hi.min(hi);
        if cur.lo <= nhi {
            self.set_range(
                name,
                URange {
                    lo: cur.lo,
                    hi: nhi,
                },
                bits,
            );
        }
    }
}

fn fill_ones(v: u128) -> u128 {
    if v == 0 {
        return 0;
    }
    let lz = v.leading_zeros();
    u128::MAX >> lz
}

pub(super) fn is_unsigned_int_ty(ty: &AstType) -> Option<u16> {
    match ty {
        AstType::Int {
            bits,
            signed: false,
        }
        | AstType::Unknown { bits }
            if (8..=128).contains(bits) =>
        {
            Some(rs_int_bits_signed(ty).0)
        }
        AstType::Bool => Some(1),
        _ => None,
    }
}

pub(super) fn var_unsigned_bits(name: &str, e: &AstExpr, ctx: &RsCtx<'_>) -> Option<u16> {
    if ctx.addr_taken.contains(name) {
        return None;
    }
    let et = ctx.effective_ty(e);
    if et != e.ty {
        return None;
    }
    if crate::print_rs::is_rs_usize(&et) {
        return crate::print_rs_bounds_inv::unsigned_bits_ctx(&et, ctx);
    }
    match et {
        AstType::Int { signed: false, .. } | AstType::Unknown { .. } => {
            Some(rs_int_bits_signed(&et).0)
        }
        _ => None,
    }
}

/// Evaluate a sound inclusive unsigned range for `expr` when interpreted in `target_bits` width.
/// Preserves the `#669` MAJOR-5 guard on `IntLit` masking and stale `Var.ty` mismatches.
pub(crate) fn eval_urange_in(
    expr: &AstExpr,
    target_bits: u16,
    ctx: &RsCtx<'_>,
    depth: usize,
) -> Option<URange> {
    let w = target_bits.clamp(1, 128);
    let mask = gndli_ir::bit_mask(w);
    if depth > MAX_DEPTH {
        return Some(URange::full(w));
    }
    if let AstExprKind::IntLit(v) = expr.kind {
        return Some(URange::point(v & mask));
    }
    if let AstExprKind::BoolLit(b) = expr.kind {
        return Some(URange::point(u128::from(b)));
    }
    if ctx.effective_ty(expr) != expr.ty || has_stale_var_ty(expr, ctx, 0) {
        return None;
    }
    if let AstType::Int { signed: true, .. } = expr.ty {
        let eb = rs_int_bits_signed(&expr.ty).0;
        if let Some(sr) = crate::print_rs_bounds_inv::eval_srange(expr, eb, ctx, depth)
            && sr.lo >= 0
            && (sr.hi as u128) <= mask
        {
            return Some(URange {
                lo: sr.lo as u128,
                hi: sr.hi as u128,
            });
        }
        return None;
    }
    let r = eval_urange_natural(expr, ctx, depth)?;
    let ew = crate::print_rs_bounds_inv::unsigned_bits_ctx(&expr.ty, ctx)?;
    if ew <= w {
        Some(URange {
            lo: r.lo & mask,
            hi: r.hi & mask,
        })
    } else if r.hi <= mask {
        Some(r)
    } else {
        Some(URange::full(w))
    }
}

fn eval_urange_natural(expr: &AstExpr, ctx: &RsCtx<'_>, depth: usize) -> Option<URange> {
    if depth > MAX_DEPTH {
        return None;
    }
    let ew = crate::print_rs_bounds_inv::unsigned_bits_ctx(&expr.ty, ctx)?;
    if ew == 1 {
        return Some(URange { lo: 0, hi: 1 });
    }
    let mask = gndli_ir::bit_mask(ew);
    match &expr.kind {
        AstExprKind::IntLit(v) => Some(URange::point(v & mask)),
        AstExprKind::BoolLit(b) => Some(URange::point(u128::from(*b))),
        AstExprKind::Var(n) => {
            if !ctx.addr_taken.contains(n)
                && let Some(&r) = ctx.ranges.ranges.get(n)
            {
                Some(URange {
                    lo: r.lo.min(mask),
                    hi: r.hi.min(mask),
                })
            } else {
                Some(URange::full(ew))
            }
        }
        AstExprKind::Cast { target, expr: inn } => {
            let tw = crate::print_rs_bounds_inv::unsigned_bits_ctx(target, ctx)?;
            let tmask = gndli_ir::bit_mask(tw);
            if let Some(ir) = eval_urange_in(inn, tw, ctx, depth + 1) {
                Some(URange {
                    lo: ir.lo.min(tmask),
                    hi: ir.hi.min(tmask),
                })
            } else {
                Some(URange::full(tw))
            }
        }
        AstExprKind::Binary { op, lhs, rhs } => {
            let lr = eval_urange_in(lhs, ew, ctx, depth + 1).unwrap_or_else(|| URange::full(ew));
            let rr = eval_urange_in(rhs, ew, ctx, depth + 1).unwrap_or_else(|| URange::full(ew));
            match op {
                AstBinaryOp::BitAnd => Some(URange {
                    lo: 0,
                    hi: lr.hi.min(rr.hi),
                }),
                AstBinaryOp::BitOr => Some(URange {
                    lo: lr.lo.max(rr.lo),
                    hi: fill_ones(lr.hi | rr.hi) & mask,
                }),
                AstBinaryOp::BitXor => Some(URange {
                    lo: 0,
                    hi: fill_ones(lr.hi | rr.hi) & mask,
                }),
                AstBinaryOp::Shr => {
                    // Match `shift_lhs_ty` signedness and width exactly: emitting `x_i32 >> 1` or
                    // `x_u64 >> 1` truncated to `u32` uses arithmetic shift or 64-bit input bits,
                    // so only bound when the shift receiver is unsigned and evaluated at its true width.
                    let slt = crate::print_rs_expr::shift_lhs_ty(lhs, rhs, &expr.ty, ctx);
                    if let Some(sw) = crate::print_rs_bounds_inv::unsigned_bits_ctx(&slt, ctx)
                        && let AstExprKind::IntLit(k) = rhs.kind
                        && k < u128::from(sw)
                        && let Some(slr) = eval_urange_in(lhs, sw, ctx, depth + 1)
                    {
                        let s = k as u32;
                        let shi = slr.hi >> s;
                        if shi <= mask {
                            return Some(URange {
                                lo: slr.lo >> s,
                                hi: shi,
                            });
                        }
                    }
                    Some(URange::full(ew))
                }
                AstBinaryOp::Shl => {
                    let slt = crate::print_rs_expr::shift_lhs_ty(lhs, rhs, &expr.ty, ctx);
                    if let Some(sw) = crate::print_rs_bounds_inv::unsigned_bits_ctx(&slt, ctx)
                        && let AstExprKind::IntLit(k) = rhs.kind
                        && k < u128::from(sw)
                    {
                        let s = k as u32;
                        if let Some(slr) = eval_urange_in(lhs, sw, ctx, depth + 1) {
                            let cap = mask.min(gndli_ir::bit_mask(sw));
                            if let Some(hi) = slr.hi.checked_shl(s)
                                && hi <= cap
                            {
                                return Some(URange {
                                    lo: slr.lo << s,
                                    hi,
                                });
                            }
                        }
                        // Even when `x << s` wraps, its low `s` bits are always zero.
                        if s > 0 && s < u32::from(ew) {
                            let low_zero = mask & !((1u128 << s) - 1);
                            return Some(URange {
                                lo: 0,
                                hi: low_zero,
                            });
                        }
                    }
                    Some(URange::full(ew))
                }
                AstBinaryOp::Add => {
                    if let Some(hi) = lr.hi.checked_add(rr.hi)
                        && hi <= mask
                    {
                        Some(URange {
                            lo: lr.lo.saturating_add(rr.lo),
                            hi,
                        })
                    } else {
                        Some(URange::full(ew))
                    }
                }
                AstBinaryOp::Sub => {
                    if lr.lo >= rr.hi {
                        Some(URange {
                            lo: lr.lo - rr.hi,
                            hi: lr.hi - rr.lo,
                        })
                    } else if let (AstExprKind::Var(ln), AstExprKind::Var(rn)) =
                        (&lhs.kind, &rhs.kind)
                        && var_unsigned_bits(ln, lhs, ctx) == Some(ew)
                        && var_unsigned_bits(rn, rhs, ctx) == Some(ew)
                    {
                        if ctx.ranges.gt.contains(&(ln.clone(), rn.clone())) {
                            Some(URange {
                                lo: 1,
                                hi: lr.hi.saturating_sub(rr.lo).max(1),
                            })
                        } else if ctx.ranges.ge.contains(&(ln.clone(), rn.clone())) {
                            Some(URange {
                                lo: 0,
                                hi: lr.hi.saturating_sub(rr.lo),
                            })
                        } else {
                            Some(URange::full(ew))
                        }
                    } else {
                        Some(URange::full(ew))
                    }
                }
                AstBinaryOp::Mul => {
                    if let Some(hi) = lr.hi.checked_mul(rr.hi)
                        && hi <= mask
                    {
                        Some(URange {
                            lo: lr.lo.saturating_mul(rr.lo),
                            hi,
                        })
                    } else {
                        // Even when `x * k` wraps, its low `k.trailing_zeros()` bits are zero.
                        let tz_l = if lr.lo == lr.hi {
                            lr.lo.trailing_zeros()
                        } else {
                            0
                        };
                        let tz_r = if rr.lo == rr.hi {
                            rr.lo.trailing_zeros()
                        } else {
                            0
                        };
                        let tz = tz_l.saturating_add(tz_r);
                        if tz >= u32::from(ew) {
                            Some(URange::point(0))
                        } else if tz > 0 {
                            Some(URange {
                                lo: 0,
                                hi: mask & !((1u128 << tz) - 1),
                            })
                        } else {
                            Some(URange::full(ew))
                        }
                    }
                }
                AstBinaryOp::Div => {
                    let cty = crate::print_rs_expr::common_bin_ty(lhs, rhs, &expr.ty, ctx);
                    if let Some(cw) = crate::print_rs_bounds_inv::unsigned_bits_ctx(&cty, ctx)
                        && let AstExprKind::IntLit(k) = rhs.kind
                        && k > 0
                        && k <= gndli_ir::bit_mask(cw)
                        && let Some(clr) = eval_urange_in(lhs, cw, ctx, depth + 1)
                    {
                        let dhi = clr.hi / k;
                        if dhi <= mask {
                            return Some(URange {
                                lo: clr.lo / k,
                                hi: dhi,
                            });
                        }
                    }
                    Some(URange::full(ew))
                }
                AstBinaryOp::Rem => {
                    let cty = crate::print_rs_expr::common_bin_ty(lhs, rhs, &expr.ty, ctx);
                    if let Some(cw) = crate::print_rs_bounds_inv::unsigned_bits_ctx(&cty, ctx)
                        && let AstExprKind::IntLit(k) = rhs.kind
                        && k > 0
                        && k <= gndli_ir::bit_mask(cw)
                        && let Some(clr) = eval_urange_in(lhs, cw, ctx, depth + 1)
                    {
                        let rhi = (k - 1).min(clr.hi);
                        if rhi <= mask {
                            return Some(URange { lo: 0, hi: rhi });
                        }
                    }
                    Some(URange::full(ew))
                }
                _ => Some(URange::full(ew)),
            }
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            if depth >= 8 {
                return Some(URange::full(ew));
            }
            let mut ts = ctx.ranges.clone();
            refine_from_cond_d(cond, true, &mut ts, ctx, depth + 1);
            let mut es = ctx.ranges.clone();
            refine_from_cond_d(cond, false, &mut es, ctx, depth + 1);
            let tr = eval_urange_in(then_expr, ew, &ctx.with_ranges(&ts), depth + 1)?;
            let er = eval_urange_in(else_expr, ew, &ctx.with_ranges(&es), depth + 1)?;
            Some(URange {
                lo: tr.lo.min(er.lo),
                hi: tr.hi.max(er.hi),
            })
        }
        _ => Some(URange::full(ew)),
    }
}

/// Return `true` when unsigned `lhs op rhs` at `op_ty` is mathematically guaranteed not to
/// overflow or underflow.
pub(crate) fn rs_bin_cannot_overflow(
    op: AstBinaryOp,
    lhs: &AstExpr,
    rhs: &AstExpr,
    op_ty: &AstType,
    ctx: &RsCtx<'_>,
) -> bool {
    let w = if crate::print_rs::is_rs_usize(op_ty) {
        ctx.usize_bits()
    } else {
        rs_int_bits_signed(op_ty).0
    };
    if w >= 128 {
        return false;
    }
    let mask = gndli_ir::bit_mask(w);
    if op == AstBinaryOp::Add
        && matches!(rhs.kind, AstExprKind::IntLit(1))
        && let AstExprKind::Var(ln) = &lhs.kind
        && var_unsigned_bits(ln, lhs, ctx) == Some(w)
        && ctx.ranges.gt.iter().any(|(_, b)| b == ln)
    {
        return true;
    }
    if op == AstBinaryOp::Sub
        && crate::print_rs_bounds_inv::ptr_sub_cannot_underflow(lhs, rhs, w, ctx)
    {
        return true;
    }
    if op == AstBinaryOp::Sub
        && let AstExprKind::Var(rn) = &rhs.kind
        && var_unsigned_bits(rn, rhs, ctx) == Some(w)
    {
        if let AstExprKind::Var(ln) = &lhs.kind
            && var_unsigned_bits(ln, lhs, ctx) == Some(w)
            && (ctx.ranges.ge.contains(&(ln.clone(), rn.clone()))
                || ctx.ranges.gt.contains(&(ln.clone(), rn.clone())))
        {
            return true;
        }
        // `(a + c) - b` cannot underflow when `a >= b` and `a + c` itself does not overflow `op_ty`.
        if let AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs: al,
            rhs: ar,
        } = &lhs.kind
            && (matches!(&al.kind, AstExprKind::Var(ln) if var_unsigned_bits(ln, al, ctx) == Some(w) && ctx.ranges.ge.contains(&(ln.clone(), rn.clone())))
                || matches!(&ar.kind, AstExprKind::Var(ln) if var_unsigned_bits(ln, ar, ctx) == Some(w) && ctx.ranges.ge.contains(&(ln.clone(), rn.clone()))))
            && eval_urange_in(al, w, ctx, 0)
                .zip(eval_urange_in(ar, w, ctx, 0))
                .is_some_and(|(a_r, b_r)| a_r.hi.checked_add(b_r.hi).is_some_and(|s| s <= mask))
        {
            return true;
        }
    }
    let (Some(lr), Some(rr)) = (
        eval_urange_in(lhs, w, ctx, 0),
        eval_urange_in(rhs, w, ctx, 0),
    ) else {
        return false;
    };
    match op {
        AstBinaryOp::Add => lr.hi.checked_add(rr.hi).is_some_and(|s| s <= mask),
        AstBinaryOp::Mul => lr.hi.checked_mul(rr.hi).is_some_and(|p| p <= mask),
        AstBinaryOp::Sub => lr.lo >= rr.hi,
        _ => false,
    }
}

/// Return `true` if `stmts` unconditionally transfers control out of the current sequential block.
pub(crate) fn rs_stmts_terminate(stmts: &[RsStmt]) -> bool {
    matches!(
        stmts.last(),
        Some(
            RsStmt::Return(_)
                | RsStmt::Break(_)
                | RsStmt::Continue(_)
                | RsStmt::BreakStateMachine
                | RsStmt::SetStateContinue(_)
        )
    )
}

/// Tighten `state` with the assumption that `cond` evaluates to `want_true`.
pub(crate) fn refine_from_cond(
    cond: &AstExpr,
    want_true: bool,
    state: &mut RsRangeState,
    ctx: &RsCtx<'_>,
) {
    refine_from_cond_d(cond, want_true, state, ctx, 0);
}

fn refine_from_cond_d(
    cond: &AstExpr,
    want_true: bool,
    state: &mut RsRangeState,
    ctx: &RsCtx<'_>,
    depth: usize,
) {
    if depth > MAX_DEPTH {
        return;
    }
    match &cond.kind {
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            arg,
        } => refine_from_cond_d(arg, !want_true, state, ctx, depth + 1),
        AstExprKind::Binary {
            op: AstBinaryOp::LogAnd,
            lhs,
            rhs,
        } if want_true => {
            refine_from_cond_d(lhs, true, state, ctx, depth + 1);
            refine_from_cond_d(rhs, true, state, ctx, depth + 1);
        }
        AstExprKind::Binary {
            op: AstBinaryOp::LogOr,
            lhs,
            rhs,
        } if !want_true => {
            refine_from_cond_d(lhs, false, state, ctx, depth + 1);
            refine_from_cond_d(rhs, false, state, ctx, depth + 1);
        }
        AstExprKind::Var(n) if want_true => {
            if let Some(w) = var_unsigned_bits(n, cond, ctx) {
                state.tighten_lo(n, 1, w);
            }
        }
        AstExprKind::Binary { op, lhs, rhs } => {
            let eff = if want_true {
                *op
            } else {
                match op {
                    AstBinaryOp::Eq => AstBinaryOp::Ne,
                    AstBinaryOp::Ne => AstBinaryOp::Eq,
                    AstBinaryOp::Lt => AstBinaryOp::Ge,
                    AstBinaryOp::Le => AstBinaryOp::Gt,
                    AstBinaryOp::Gt => AstBinaryOp::Le,
                    AstBinaryOp::Ge => AstBinaryOp::Lt,
                    _ => return,
                }
            };
            let op_ty = crate::print_rs_expr::common_bin_ty(lhs, rhs, &AstType::Bool, ctx);
            if !matches!(
                op_ty,
                AstType::Int { signed: false, .. } | AstType::Unknown { .. }
            ) && !crate::print_rs::is_rs_usize(&op_ty)
            {
                crate::print_rs_bounds_inv::refine_cond_extras(eff, lhs, rhs, state, ctx);
                return;
            }
            let w = if crate::print_rs::is_rs_usize(&op_ty) {
                ctx.usize_bits()
            } else {
                rs_int_bits_signed(&op_ty).0
            };
            let mask = gndli_ir::bit_mask(w);
            if let AstExprKind::Var(ln) = &lhs.kind
                && var_unsigned_bits(ln, lhs, ctx) == Some(w)
            {
                if let AstExprKind::IntLit(v) = rhs.kind {
                    let c = v & mask;
                    apply_cmp_const(state, ln, eff, c, w);
                } else if let AstExprKind::Var(rn) = &rhs.kind
                    && var_unsigned_bits(rn, rhs, ctx) == Some(w)
                {
                    apply_cmp_vars(state, ln, eff, rn, w);
                } else if let Some(rr) = eval_urange_in(rhs, w, ctx, depth + 1) {
                    apply_cmp_range(state, ln, eff, rr, w);
                }
            } else if let AstExprKind::Var(rn) = &rhs.kind
                && var_unsigned_bits(rn, rhs, ctx) == Some(w)
            {
                let flipped = match eff {
                    AstBinaryOp::Lt => AstBinaryOp::Gt,
                    AstBinaryOp::Le => AstBinaryOp::Ge,
                    AstBinaryOp::Gt => AstBinaryOp::Lt,
                    AstBinaryOp::Ge => AstBinaryOp::Le,
                    other => other,
                };
                if let AstExprKind::IntLit(v) = lhs.kind {
                    let c = v & mask;
                    apply_cmp_const(state, rn, flipped, c, w);
                } else if let Some(lr) = eval_urange_in(lhs, w, ctx, depth + 1) {
                    apply_cmp_range(state, rn, flipped, lr, w);
                }
            }
            crate::print_rs_bounds_inv::refine_cond_extras(eff, lhs, rhs, state, ctx);
        }
        _ => {}
    }
}

fn apply_cmp_range(state: &mut RsRangeState, var: &str, op: AstBinaryOp, r: URange, w: u16) {
    let mask = gndli_ir::bit_mask(w);
    match op {
        AstBinaryOp::Eq => {
            state.tighten_lo(var, r.lo, w);
            state.tighten_hi(var, r.hi, w);
        }
        AstBinaryOp::Lt if r.hi > 0 => state.tighten_hi(var, r.hi - 1, w),
        AstBinaryOp::Le => state.tighten_hi(var, r.hi, w),
        AstBinaryOp::Gt if r.lo < mask => state.tighten_lo(var, r.lo + 1, w),
        AstBinaryOp::Ge => state.tighten_lo(var, r.lo, w),
        _ => {}
    }
}

fn apply_cmp_const(state: &mut RsRangeState, var: &str, op: AstBinaryOp, c: u128, w: u16) {
    let mask = gndli_ir::bit_mask(w);
    match op {
        AstBinaryOp::Eq => state.set_range(var, URange::point(c), w),
        AstBinaryOp::Ne => {
            let cur = state
                .ranges
                .get(var)
                .copied()
                .unwrap_or_else(|| URange::full(w));
            if c == cur.lo && c < mask {
                state.tighten_lo(var, c + 1, w);
            } else if c == cur.hi && c > 0 {
                state.tighten_hi(var, c - 1, w);
            }
        }
        AstBinaryOp::Lt if c > 0 => state.tighten_hi(var, c - 1, w),
        AstBinaryOp::Le => state.tighten_hi(var, c, w),
        AstBinaryOp::Gt if c < mask => state.tighten_lo(var, c + 1, w),
        AstBinaryOp::Ge => state.tighten_lo(var, c, w),
        _ => {}
    }
}

fn apply_cmp_vars(state: &mut RsRangeState, a: &str, op: AstBinaryOp, b: &str, w: u16) {
    let mask = gndli_ir::bit_mask(w);
    let ar = state
        .ranges
        .get(a)
        .copied()
        .unwrap_or_else(|| URange::full(w));
    let br = state
        .ranges
        .get(b)
        .copied()
        .unwrap_or_else(|| URange::full(w));
    match op {
        AstBinaryOp::Ge => {
            state.ge.insert((a.to_string(), b.to_string()));
            state.tighten_lo(a, br.lo, w);
            state.tighten_hi(b, ar.hi, w);
        }
        AstBinaryOp::Gt => {
            state.ge.insert((a.to_string(), b.to_string()));
            state.gt.insert((a.to_string(), b.to_string()));
            if br.lo < mask {
                state.tighten_lo(a, br.lo + 1, w);
            }
            if ar.hi > 0 {
                state.tighten_hi(b, ar.hi - 1, w);
            }
        }
        AstBinaryOp::Le => {
            state.ge.insert((b.to_string(), a.to_string()));
            state.tighten_hi(a, br.hi, w);
            state.tighten_lo(b, ar.lo, w);
        }
        AstBinaryOp::Lt => {
            state.ge.insert((b.to_string(), a.to_string()));
            state.gt.insert((b.to_string(), a.to_string()));
            if br.hi > 0 {
                state.tighten_hi(a, br.hi - 1, w);
            }
            if ar.lo < mask {
                state.tighten_lo(b, ar.lo + 1, w);
            }
        }
        AstBinaryOp::Eq => {
            state.ge.insert((a.to_string(), b.to_string()));
            state.ge.insert((b.to_string(), a.to_string()));
            let lo = ar.lo.max(br.lo);
            let hi = ar.hi.min(br.hi);
            if lo <= hi {
                state.set_range(a, URange { lo, hi }, w);
                state.set_range(b, URange { lo, hi }, w);
            }
        }
        AstBinaryOp::Ne => {
            if state.ge.contains(&(b.to_string(), a.to_string())) {
                state.gt.insert((b.to_string(), a.to_string()));
                if br.hi > 0 {
                    state.tighten_hi(a, br.hi - 1, w);
                }
                if ar.lo < mask {
                    state.tighten_lo(b, ar.lo + 1, w);
                }
            }
            if state.ge.contains(&(a.to_string(), b.to_string())) {
                state.gt.insert((a.to_string(), b.to_string()));
                if br.lo < mask {
                    state.tighten_lo(a, br.lo + 1, w);
                }
                if ar.hi > 0 {
                    state.tighten_hi(b, ar.hi - 1, w);
                }
            }
        }
        _ => {}
    }
}

/// Collect variables whose address is taken anywhere inside `stmts`.
pub(crate) fn collect_rs_addr_taken(stmts: &[RsStmt]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    fn mark_addr_root(e: &AstExpr, out: &mut BTreeSet<String>, d: usize) {
        if d > 32 {
            return;
        }
        match &e.kind {
            AstExprKind::Var(n) => {
                out.insert(n.clone());
            }
            AstExprKind::Member {
                base,
                is_arrow: false,
                ..
            } => mark_addr_root(base, out, d + 1),
            AstExprKind::Index { base, .. } if matches!(base.ty, AstType::Array { .. }) => {
                mark_addr_root(base, out, d + 1);
            }
            _ => {}
        }
    }
    fn walk_e(e: &AstExpr, out: &mut BTreeSet<String>, d: usize) {
        if d > 128 {
            return;
        }
        if let AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            arg,
        } = &e.kind
        {
            mark_addr_root(arg, out, 0);
        }
        crate::display_refine::for_each_child_expr(e, &mut |c| walk_e(c, out, d + 1));
    }
    fn walk_s(stmts: &[RsStmt], out: &mut BTreeSet<String>, d: usize) {
        if d > 128 {
            return;
        }
        for s in stmts {
            match s {
                RsStmt::Expr(e) | RsStmt::Return(Some(e)) => walk_e(e, out, 0),
                RsStmt::Assign { lhs, rhs } => {
                    walk_e(lhs, out, 0);
                    walk_e(rhs, out, 0);
                }
                RsStmt::VarDecl { init: Some(e), .. } => walk_e(e, out, 0),
                RsStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    walk_e(cond, out, 0);
                    walk_s(then_body, out, d + 1);
                    if let Some(eb) = else_body {
                        walk_s(eb, out, d + 1);
                    }
                }
                RsStmt::While { cond, body } | RsStmt::DoWhile { body, cond } => {
                    walk_e(cond, out, 0);
                    walk_s(body, out, d + 1);
                }
                RsStmt::ForRange {
                    start, end, body, ..
                } => {
                    walk_e(start, out, 0);
                    walk_e(end, out, 0);
                    walk_s(body, out, d + 1);
                }
                RsStmt::Block(b)
                | RsStmt::LabeledBlock { body: b, .. }
                | RsStmt::LabeledLoop { body: b, .. } => walk_s(b, out, d + 1),
                RsStmt::Switch {
                    selector,
                    arms,
                    default,
                } => {
                    walk_e(selector, out, 0);
                    for (_, b) in arms {
                        walk_s(b, out, d + 1);
                    }
                    if let Some(df) = default {
                        walk_s(df, out, d + 1);
                    }
                }
                RsStmt::StateMachine { arms } => {
                    for (_, b) in arms {
                        walk_s(b, out, d + 1);
                    }
                }
                _ => {}
            }
        }
    }
    walk_s(stmts, &mut out, 0);
    out
}

/// Update `state` for an assignment `lhs = rhs` or `VarDecl`.
pub(crate) fn update_for_assign(
    name: &str,
    var_ty: &AstType,
    rhs: Option<&AstExpr>,
    state: &mut RsRangeState,
    ctx: &RsCtx<'_>,
) {
    let pre = state.clone();
    let val = rhs.and_then(|e| {
        let w = crate::print_rs_bounds_inv::unsigned_bits_ctx(var_ty, ctx)?;
        if w < 8 {
            return None;
        }
        eval_urange_in(e, w, ctx, 0).map(|r| (r, w))
    });
    state.kill_var(name);
    if !ctx.addr_taken.contains(name)
        && let Some((r, w)) = val
    {
        state.set_range(name, r, w);
    }
    // Preserve `ge` ordering relations when copying an unsigned variable `name = src` of equal width.
    if !ctx.addr_taken.contains(name)
        && let Some(e) = rhs
        && let AstExprKind::Var(src) = &e.kind
        && src != name
        && let Some(w) = crate::print_rs_bounds_inv::unsigned_bits_ctx(var_ty, ctx)
        && var_unsigned_bits(src, e, ctx) == Some(w)
    {
        let mut added = Vec::new();
        for (a, b) in &state.ge {
            if a == src && b != name {
                added.push((name.to_string(), b.clone()));
            } else if b == src && a != name {
                added.push((a.clone(), name.to_string()));
            }
        }
        state.ge.extend(added);
        state.ge.insert((name.to_string(), src.clone()));
        state.ge.insert((src.clone(), name.to_string()));
    }
    crate::print_rs_bounds_inv::record_assign_extras(name, var_ty, rhs, &pre, state, ctx);
}

pub(crate) use crate::print_rs_bounds_loop::seed_monotone_loop_bounds;

pub(crate) use crate::print_rs_bounds_inv::narrow_rs_cmp;

/// Advance flow-sensitive `state` across `stmt` in readable Rust mode using exact joins for
/// `if`/`else`, `match`, `LabeledBlock`, and verified loop summaries (failing closed on overflow).
pub(crate) fn advance_rs_ranges(stmt: &RsStmt, state: &mut RsRangeState, base_ctx: &RsCtx<'_>) {
    let mut exits = crate::print_rs_bounds_inv::FlowExits::default();
    match crate::print_rs_bounds_inv::advance_stmt_flow(
        stmt,
        state.clone(),
        base_ctx,
        &mut exits,
        0,
        0,
    ) {
        Some(next) if !exits.aborted => *state = next,
        Some(_) => {
            let mods = crate::print_rs_prec::collect_mutated_rs_vars(
                core::slice::from_ref(stmt),
                base_ctx.env,
            );
            state.kill_all(&mods);
        }
        None => {
            // Unreachable fallthrough: keep conservative post-kill state (never fabricate bottom).
            let mods = crate::print_rs_prec::collect_mutated_rs_vars(
                core::slice::from_ref(stmt),
                base_ctx.env,
            );
            state.kill_all(&mods);
        }
    }
}
