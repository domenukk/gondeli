// SPDX-License-Identifier: MIT OR Apache-2.0
//! Idiomatic readable (`!exact_wrapping`) Rust expression and statement emitters:
//! - `u{16,32,64}::from_{le,be}_bytes` (and `i{16,32,64}::from_{le,be}_bytes`) for byte-load trees
//! - `rotate_left` / `rotate_right` for unsigned shift-OR rotations
//! - Sign-extension shift-pair `(x << (W - K)) >> (W - K)` elimination/simplification
//! - Redundant masked roundtrip cast peeling `((x as iT) as uW) & mask` -> `x & mask`
//! - `a.min(b)` / `a.max(b)` for integer clamp ternaries
//! - Exact interval-partition `if`/`else` decision-tree folding into Rust `match`

use core::fmt::Write as _;
use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstType, AstUnaryOp};
use crate::ast_struct_opt::expr_struct_eq;
use crate::print_rs::{
    RsCtx, format_rs_type, is_rs_int, is_rs_ptr, is_rs_usize, rs_int_bits_signed,
};
use crate::print_rs_expr::{common_bin_ty, emit_rs_coerced_hex, rs_types_same, shift_lhs_ty};
use crate::print_rs_prec::{PrecSpec, RustPrec, emit_rs_prec};
use crate::rust_goto_lower::RsStmt;
use crate::rust_sm_util::rs_stmts_eq;
use crate::rust_stmt_opt::{all_paths_term, rs_within_depth};
use crate::source_map::SourceWriter;

const MAX_IDIOM_DEPTH: usize = 16;
const MAX_MATCH_TREE_DEPTH: usize = 12;
const MAX_MATCH_LEAVES: usize = 32;
const MAX_ARM_CARD: u128 = 32;
const MAX_TOTAL_CASE_VALS: usize = 64;
const MIN_MATCH_ARMS: usize = 4;
const MIN_MATCH_ARMS_ORDERED: usize = 3;
const MAX_STMT_DEPTH: usize = 128;

struct ByteSlot<'a> {
    slot: usize,
    expr: &'a AstExpr,
}

pub(crate) fn expr_has_call_or_raw(e: &AstExpr, d: usize) -> bool {
    if d > MAX_IDIOM_DEPTH * 2 {
        return true;
    }
    if matches!(e.kind, AstExprKind::Call { .. } | AstExprKind::Raw(_)) {
        return true;
    }
    let mut hit = false;
    crate::display_refine::for_each_child_expr(e, &mut |c| {
        if !hit && expr_has_call_or_raw(c, d + 1) {
            hit = true;
        }
    });
    hit
}

fn expr_has_call(e: &AstExpr, d: usize) -> bool {
    if d > MAX_IDIOM_DEPTH {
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

fn peel_u8_mem_leaf<'a>(e: &'a AstExpr, ctx: &RsCtx<'_>) -> Option<&'a AstExpr> {
    let mut cur = e;
    for _ in 0..4 {
        let AstExprKind::Cast { target, expr: inn } = &cur.kind else {
            break;
        };
        if !is_rs_int(target) || is_rs_ptr(target) || is_rs_usize(target) {
            return None;
        }
        let (tb, ts) = rs_int_bits_signed(target);
        let it = ctx.effective_ty(inn);
        if !is_rs_int(&it) || is_rs_ptr(&it) {
            return None;
        }
        let (ib, is_) = rs_int_bits_signed(&it);
        // Must be a pure zero-extension from an unsigned narrower-or-equal type.
        if !is_ && ib <= tb && (!ts || ib < tb) {
            cur = inn;
        } else {
            return None;
        }
    }
    let ct = ctx.effective_ty(cur);
    if !is_rs_int(&ct) || is_rs_ptr(&ct) || rs_int_bits_signed(&ct) != (8, false) {
        return None;
    }
    let is_mem = matches!(
        cur.kind,
        AstExprKind::Index { .. }
            | AstExprKind::Unary {
                op: AstUnaryOp::Deref,
                ..
            }
    );
    (is_mem && !expr_has_call(cur, 0)).then_some(cur)
}

fn collect_byte_slots<'a>(
    e: &'a AstExpr,
    acc_shift: u32,
    out: &mut Vec<ByteSlot<'a>>,
    ctx: &RsCtx<'_>,
    d: usize,
) -> bool {
    if d > MAX_IDIOM_DEPTH || out.len() > 8 {
        return false;
    }
    match &e.kind {
        AstExprKind::Binary {
            op: AstBinaryOp::BitOr,
            lhs,
            rhs,
        } => {
            let et = ctx.effective_ty(e);
            if !is_rs_int(&et) || is_rs_ptr(&et) || rs_int_bits_signed(&et).1 {
                return false;
            }
            collect_byte_slots(lhs, acc_shift, out, ctx, d + 1)
                && collect_byte_slots(rhs, acc_shift, out, ctx, d + 1)
        }
        AstExprKind::Binary {
            op: AstBinaryOp::Shl,
            lhs,
            rhs,
        } => {
            let AstExprKind::IntLit(k) = rhs.kind else {
                return false;
            };
            let slt = shift_lhs_ty(lhs, rhs, &e.ty, ctx);
            if !is_rs_int(&slt) || is_rs_ptr(&slt) {
                return false;
            }
            let (sw, ss) = rs_int_bits_signed(&slt);
            if ss || k == 0 || k >= u128::from(sw) || !k.is_multiple_of(8) {
                return false;
            }
            let ns = acc_shift.saturating_add(k as u32);
            if ns >= 64 || ns >= u32::from(sw) {
                return false;
            }
            collect_byte_slots(lhs, ns, out, ctx, d + 1)
        }
        AstExprKind::Cast { target, expr: inn }
            if is_rs_int(target)
                && !is_rs_ptr(target)
                && !is_rs_usize(target)
                && !rs_int_bits_signed(target).1 =>
        {
            let it = ctx.effective_ty(inn);
            if is_rs_int(&it) && !is_rs_ptr(&it) {
                let (ib, is_) = rs_int_bits_signed(&it);
                let tb = rs_int_bits_signed(target).0;
                if !is_ && ib <= tb && matches!(inn.kind, AstExprKind::Binary { .. }) {
                    return collect_byte_slots(inn, acc_shift, out, ctx, d + 1);
                }
            }
            if let Some(leaf) = peel_u8_mem_leaf(e, ctx) {
                out.push(ByteSlot {
                    slot: (acc_shift / 8) as usize,
                    expr: leaf,
                });
                true
            } else {
                false
            }
        }
        _ => {
            if let Some(leaf) = peel_u8_mem_leaf(e, ctx) {
                out.push(ByteSlot {
                    slot: (acc_shift / 8) as usize,
                    expr: leaf,
                });
                true
            } else {
                false
            }
        }
    }
}

fn match_u8_mem_off<'a>(e: &'a AstExpr, ctx: &RsCtx<'_>) -> Option<(&'a str, u64)> {
    match &e.kind {
        AstExprKind::Index { base, index } => {
            let AstExprKind::Var(bn) = &base.kind else {
                return None;
            };
            let AstExprKind::IntLit(k) = index.kind else {
                return None;
            };
            (k <= u128::from(u32::MAX)).then_some((bn.as_str(), k as u64))
        }
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg,
        } => {
            if let AstExprKind::Var(bn) = &arg.kind {
                return Some((bn.as_str(), 0));
            }
            let mut cur = arg.as_ref();
            while let AstExprKind::Cast { expr: inn, .. } = &cur.kind {
                cur = inn;
            }
            if let AstExprKind::Var(bn) = &cur.kind {
                return Some((bn.as_str(), 0));
            }
            if let AstExprKind::Binary {
                op: AstBinaryOp::Add,
                lhs,
                rhs,
            } = &cur.kind
                && let Some(bp) = crate::print_rs_prec::peel_to_rs_ptr(lhs, ctx)
                && let AstExprKind::Var(bn) = &bp.kind
                && let AstExprKind::IntLit(k) = rhs.kind
                && k <= u128::from(u32::MAX)
            {
                return Some((bn.as_str(), k as u64));
            }
            None
        }
        _ => None,
    }
}

/// Emit `u{16,32,64}::from_{le,be}_bytes([b0, ...])` (or `i{16,32,64}::from_*_bytes` when
/// `expected` is signed of the exact same width) for a complete byte-load shift-OR tree.
pub(crate) fn try_emit_rs_from_bytes(
    w: &mut SourceWriter,
    expr: &AstExpr,
    expected: &AstType,
    ctx: &RsCtx<'_>,
    depth: usize,
) -> bool {
    if depth > MAX_IDIOM_DEPTH
        || !is_rs_int(expected)
        || is_rs_ptr(expected)
        || is_rs_usize(expected)
    {
        return false;
    }
    if !matches!(
        expr.kind,
        AstExprKind::Binary {
            op: AstBinaryOp::BitOr,
            ..
        }
    ) {
        return false;
    }
    let et = ctx.effective_ty(expr);
    if !is_rs_int(&et) || is_rs_ptr(&et) {
        return false;
    }
    let (ew, es_in) = rs_int_bits_signed(&et);
    let (eb, es_out) = rs_int_bits_signed(expected);
    if es_in || eb > 64 {
        return false;
    }
    let mut raw = Vec::new();
    if !collect_byte_slots(expr, 0, &mut raw, ctx, 0) {
        return false;
    }
    let n = raw.len();
    if !matches!(n, 2 | 4 | 8) {
        return false;
    }
    let nbits = (n * 8) as u16;
    if ew < nbits || eb < nbits {
        return false;
    }
    let mut ordered: Vec<Option<&AstExpr>> = vec![None; n];
    for bs in raw {
        if bs.slot >= n || ordered[bs.slot].is_some() {
            return false;
        }
        ordered[bs.slot] = Some(bs.expr);
    }
    let slots: Vec<&AstExpr> = match ordered.into_iter().collect::<Option<Vec<_>>>() {
        Some(v) => v,
        None => return false,
    };
    // Detect contiguous big-endian memory order: slot[n - 1 - i] is base + off0 + i.
    let is_be = match_u8_mem_off(slots[n - 1], ctx).is_some_and(|(b0, o0)| {
        (1..n).all(|i| match_u8_mem_off(slots[n - 1 - i], ctx) == Some((b0, o0 + i as u64)))
    });
    let exact_signed = es_out && eb == nbits;
    let ty_prefix = if exact_signed { "i" } else { "u" };
    let method = if is_be {
        "from_be_bytes"
    } else {
        "from_le_bytes"
    };
    let _ok = write!(w.buf, "{ty_prefix}{nbits}::{method}([");
    w.advance_cursor_to_end();
    let u8_ty = AstType::uint(8);
    for i in 0..n {
        if i > 0 {
            w.push_str(", ");
            w.allow_break(1);
        }
        let leaf = if is_be { slots[n - 1 - i] } else { slots[i] };
        crate::print_rs_prec::emit_rs_top_coerced(w, leaf, &u8_ty, ctx, depth + 1);
    }
    w.push_str("])");
    if eb > nbits {
        w.push_str(" as ");
        w.push_str(&format_rs_type(expected));
    }
    true
}

/// Emit `x.rotate_left(k)` / `x.rotate_right(k)` for `(x << k) | (x >> (W - k))` on unsigned `uW`.
pub(crate) fn try_emit_rs_rotate(
    w: &mut SourceWriter,
    lhs: &AstExpr,
    rhs: &AstExpr,
    op_ty: &AstType,
    ctx: &RsCtx<'_>,
    depth: usize,
) -> bool {
    if depth > MAX_IDIOM_DEPTH || !is_rs_int(op_ty) || is_rs_ptr(op_ty) || is_rs_usize(op_ty) {
        return false;
    }
    let (wb, ws) = rs_int_bits_signed(op_ty);
    if ws || !matches!(wb, 8 | 16 | 32 | 64) {
        return false;
    }
    fn extract_shift<'a>(
        e: &'a AstExpr,
        want: AstBinaryOp,
        wb: u16,
        op_ty: &AstType,
        ctx: &RsCtx<'_>,
    ) -> Option<(&'a AstExpr, u32)> {
        let AstExprKind::Binary {
            op,
            lhs: sl,
            rhs: sr,
        } = &e.kind
        else {
            return None;
        };
        if *op != want {
            return None;
        }
        let AstExprKind::IntLit(k) = sr.kind else {
            return None;
        };
        if k == 0 || k >= u128::from(wb) {
            return None;
        }
        let slt = shift_lhs_ty(sl, sr, &e.ty, ctx);
        if !rs_types_same(&slt, op_ty) || !rs_types_same(&ctx.effective_ty(sl), op_ty) {
            return None;
        }
        Some((sl.as_ref(), k as u32))
    }
    let pair = extract_shift(lhs, AstBinaryOp::Shl, wb, op_ty, ctx)
        .zip(extract_shift(rhs, AstBinaryOp::Shr, wb, op_ty, ctx))
        .or_else(|| {
            extract_shift(rhs, AstBinaryOp::Shl, wb, op_ty, ctx).zip(extract_shift(
                lhs,
                AstBinaryOp::Shr,
                wb,
                op_ty,
                ctx,
            ))
        });
    let Some(((lx, kl), (rx, kr))) = pair else {
        return false;
    };
    if kl + kr != u32::from(wb) || !lx.is_pure() || !expr_struct_eq(lx, rx, 0) {
        return false;
    }
    emit_rs_prec(
        w,
        lx,
        op_ty,
        PrecSpec(RustPrec::Atom, false, false),
        ctx,
        depth + 1,
    );
    if kl <= kr {
        let _ok = write!(w.buf, ".rotate_left({kl})");
    } else {
        let _ok = write!(w.buf, ".rotate_right({kr})");
    }
    w.advance_cursor_to_end();
    true
}

/// Simplify arithmetic sign-extension shift pair `(x << (W - K)) >> (W - K)` (`K in {8, 16, 32}`)
/// in readable mode when coerced to `expected`.
pub(crate) fn try_emit_rs_sext_shift_pair(
    w: &mut SourceWriter,
    expr: &AstExpr,
    expected: &AstType,
    ctx: &RsCtx<'_>,
    depth: usize,
) -> bool {
    if depth > MAX_IDIOM_DEPTH
        || !is_rs_int(expected)
        || is_rs_ptr(expected)
        || is_rs_usize(expected)
    {
        return false;
    }
    let AstExprKind::Binary {
        op: AstBinaryOp::Shr,
        lhs: sl,
        rhs: sr,
    } = &expr.kind
    else {
        return false;
    };
    let AstExprKind::IntLit(k1) = sr.kind else {
        return false;
    };
    let slt = shift_lhs_ty(sl, sr, &expr.ty, ctx);
    let (wb, ws) = rs_int_bits_signed(&slt);
    if !ws || !matches!(wb, 16 | 32 | 64) || k1 == 0 || k1 >= u128::from(wb) {
        return false;
    }
    let keep = wb - (k1 as u16);
    if !matches!(keep, 8 | 16 | 32) {
        return false;
    }
    let AstExprKind::Binary {
        op: AstBinaryOp::Shl,
        lhs: il,
        rhs: ir,
    } = &sl.kind
    else {
        return false;
    };
    if !matches!(ir.kind, AstExprKind::IntLit(k2) if k2 == k1) {
        return false;
    }
    let ilt = shift_lhs_ty(il, ir, &sl.ty, ctx);
    if rs_int_bits_signed(&ilt).0 != wb {
        return false;
    }
    let mut base = il.as_ref();
    let mut peeled_casts = 0usize;
    for _ in 0..4 {
        if let AstExprKind::Cast { target, expr: inn } = &base.kind
            && is_rs_int(target)
            && !is_rs_ptr(target)
            && rs_int_bits_signed(target).0 >= keep
            && is_rs_int(&ctx.effective_ty(inn))
            && !is_rs_ptr(&ctx.effective_ty(inn))
        {
            base = inn;
            peeled_casts += 1;
        } else {
            break;
        }
    }
    let max_pos = (1u128 << (keep - 1)) - 1;
    let bty = ctx.effective_ty(base);
    let prec_ok = !matches!(&base.kind, AstExprKind::Binary { op, .. } if crate::print_rs_prec::rust_bin_prec(*op) < RustPrec::Shift)
        && !matches!(
            base.kind,
            AstExprKind::Ternary { .. } | AstExprKind::Cast { .. } | AstExprKind::Raw(_)
        );
    if prec_ok
        && is_rs_int(&bty)
        && !is_rs_ptr(&bty)
        && !ctx.int_bits_signed(&bty).1
        && crate::print_rs_bounds::eval_urange_in(base, ctx.int_bits_signed(&bty).0, ctx, 0)
            .is_some_and(|r| r.hi <= max_pos)
    {
        emit_rs_coerced_hex(w, base, expected, ctx, false, depth + 1);
        return true;
    }
    if prec_ok && is_rs_int(&bty) && !is_rs_ptr(&bty) && ctx.int_bits_signed(&bty) == (keep, true) {
        emit_rs_coerced_hex(w, base, expected, ctx, false, depth + 1);
        return true;
    }
    let (eb, _) = ctx.int_bits_signed(expected);
    if eb >= keep && (peeled_casts >= 1 || eb == keep) {
        let s_ty = AstType::sint(keep);
        if rs_types_same(&s_ty, expected) && !prec_ok {
            return false;
        }
        w.push_str("(");
        emit_rs_prec(
            w,
            base,
            &s_ty,
            PrecSpec(RustPrec::Cast, false, false),
            ctx,
            depth + 1,
        );
        if !rs_types_same(&s_ty, expected) {
            w.push_str(" as ");
            w.push_str(&format_rs_type(expected));
        }
        w.push_str(")");
        return true;
    }
    false
}

/// Peel dead intermediate sign/zero-extension casts inside `e & mask` when `mask` clears all bits
/// above the intermediate cast width (e.g. `((x - 1) as i32 as u64) & 0xff` -> `(x - 1) & 0xff`).
pub(crate) fn peel_rs_masked_roundtrip<'a>(
    e: &'a AstExpr,
    mask: u128,
    op_ty: &AstType,
    ctx: &RsCtx<'_>,
) -> &'a AstExpr {
    if !is_rs_int(op_ty) || is_rs_ptr(op_ty) || is_rs_usize(op_ty) {
        return e;
    }
    let (wb, ws) = rs_int_bits_signed(op_ty);
    if ws || wb > 64 {
        return e;
    }
    let mut cur = e;
    let mut best = e;
    for _ in 0..4 {
        let AstExprKind::Cast { target, expr: inn } = &cur.kind else {
            break;
        };
        if !is_rs_int(target) || is_rs_ptr(target) || is_rs_usize(target) {
            break;
        }
        let tb = rs_int_bits_signed(target).0;
        if mask > gndli_ir::bit_mask(tb) {
            break;
        }
        let it = ctx.effective_ty(inn);
        if !is_rs_int(&it) || is_rs_ptr(&it) {
            break;
        }
        cur = inn;
        if rs_types_same(&it, op_ty) {
            best = cur;
        }
    }
    best
}

/// Emit `a.min(b)` / `a.max(b)` for integer clamp ternaries (never floats, preserving `NaN`).
pub(crate) fn try_emit_rs_min_max(
    w: &mut SourceWriter,
    cond: &AstExpr,
    then_expr: &AstExpr,
    else_expr: &AstExpr,
    expected: &AstType,
    ctx: &RsCtx<'_>,
    depth: usize,
) -> bool {
    if depth > MAX_IDIOM_DEPTH || !is_rs_int(expected) || is_rs_ptr(expected) {
        return false;
    }
    let AstExprKind::Binary { op, lhs, rhs } = &cond.kind else {
        return false;
    };
    if !matches!(
        op,
        AstBinaryOp::Lt | AstBinaryOp::Le | AstBinaryOp::Gt | AstBinaryOp::Ge
    ) || !lhs.is_pure()
        || !rhs.is_pure()
    {
        return false;
    }
    let cty = common_bin_ty(lhs, rhs, &AstType::Bool, ctx);
    if !rs_types_same(&cty, expected) {
        return false;
    }
    let is_min = match op {
        AstBinaryOp::Lt | AstBinaryOp::Le => {
            if expr_struct_eq(then_expr, lhs, 0) && expr_struct_eq(else_expr, rhs, 0) {
                Some(true)
            } else if expr_struct_eq(then_expr, rhs, 0) && expr_struct_eq(else_expr, lhs, 0) {
                Some(false)
            } else {
                None
            }
        }
        AstBinaryOp::Gt | AstBinaryOp::Ge => {
            if expr_struct_eq(then_expr, rhs, 0) && expr_struct_eq(else_expr, lhs, 0) {
                Some(true)
            } else if expr_struct_eq(then_expr, lhs, 0) && expr_struct_eq(else_expr, rhs, 0) {
                Some(false)
            } else {
                None
            }
        }
        _ => None,
    };
    let Some(min_flag) = is_min else {
        return false;
    };
    let (recv, arg) = if matches!(lhs.kind, AstExprKind::IntLit(_)) {
        if matches!(rhs.kind, AstExprKind::IntLit(_)) {
            return false;
        }
        (rhs.as_ref(), lhs.as_ref())
    } else {
        (lhs.as_ref(), rhs.as_ref())
    };
    emit_rs_prec(
        w,
        recv,
        expected,
        PrecSpec(RustPrec::Atom, false, false),
        ctx,
        depth + 1,
    );
    w.push_str(if min_flag { ".min(" } else { ".max(" });
    crate::print_rs_prec::emit_rs_top_coerced(w, arg, expected, ctx, depth + 1);
    w.push_str(")");
    true
}

// ---------------------------------------------------------------------------
// Exact interval-partition binary-search `if`/`else` -> `match` folding
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
struct Span {
    lo: u128,
    hi: u128,
}

#[derive(Clone, Default)]
struct Domain {
    spans: Vec<Span>,
}

impl Domain {
    fn single(lo: u128, hi: u128) -> Self {
        if lo <= hi {
            Self {
                spans: vec![Span { lo, hi }],
            }
        } else {
            Self::default()
        }
    }

    fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    fn card(&self) -> u128 {
        self.spans
            .iter()
            .fold(0u128, |acc, s| acc.saturating_add(s.hi - s.lo + 1))
    }

    fn union(&self, other: &Self) -> Self {
        let mut all = Vec::with_capacity(self.spans.len() + other.spans.len());
        all.extend_from_slice(&self.spans);
        all.extend_from_slice(&other.spans);
        all.sort_by_key(|s| (s.lo, s.hi));
        let mut out: Vec<Span> = Vec::with_capacity(all.len());
        for s in all {
            if let Some(last) = out.last_mut()
                && s.lo <= last.hi.saturating_add(1)
            {
                last.hi = last.hi.max(s.hi);
            } else {
                out.push(s);
            }
        }
        Self { spans: out }
    }

    fn intersect(&self, other: &Self) -> Self {
        let mut out = Vec::new();
        for a in &self.spans {
            for b in &other.spans {
                let lo = a.lo.max(b.lo);
                let hi = a.hi.min(b.hi);
                if lo <= hi {
                    out.push(Span { lo, hi });
                }
            }
        }
        Self { spans: out }
    }

    fn complement(&self, mask: u128) -> Self {
        let mut out = Vec::new();
        let mut cur = 0u128;
        for s in &self.spans {
            if cur < s.lo {
                out.push(Span {
                    lo: cur,
                    hi: s.lo - 1,
                });
            }
            if s.hi >= mask {
                return Self { spans: out };
            }
            cur = s.hi + 1;
        }
        if cur <= mask {
            out.push(Span { lo: cur, hi: mask });
        }
        Self { spans: out }
    }

    fn to_values(&self) -> Vec<u128> {
        let mut out = Vec::new();
        for s in &self.spans {
            for v in s.lo..=s.hi {
                out.push(v);
            }
        }
        out
    }
}

struct MatchVar {
    name: String,
    bits: u16,
    signed: bool,
    ty: AstType,
}

fn match_var_atom(e: &AstExpr, mv: &MatchVar) -> Option<bool> {
    match &e.kind {
        AstExprKind::Var(n) if n == &mv.name && e.ty == mv.ty => Some(mv.signed),
        AstExprKind::Cast { target, expr: inn }
            if matches!(&inn.kind, AstExprKind::Var(n) if n == &mv.name && inn.ty == mv.ty)
                && is_rs_int(target)
                && !is_rs_ptr(target)
                && !is_rs_usize(target)
                && rs_int_bits_signed(target).0 == mv.bits =>
        {
            Some(rs_int_bits_signed(target).1)
        }
        _ => None,
    }
}

fn eval_cond_domain(
    e: &AstExpr,
    mv: &MatchVar,
    saw_ordered: &mut bool,
    d: usize,
) -> Option<Domain> {
    if d > MAX_MATCH_TREE_DEPTH {
        return None;
    }
    let mask = gndli_ir::bit_mask(mv.bits);
    match &e.kind {
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            arg,
        } => Some(eval_cond_domain(arg, mv, saw_ordered, d + 1)?.complement(mask)),
        AstExprKind::Binary {
            op: AstBinaryOp::LogAnd,
            lhs,
            rhs,
        } => {
            let l = eval_cond_domain(lhs, mv, saw_ordered, d + 1)?;
            let r = eval_cond_domain(rhs, mv, saw_ordered, d + 1)?;
            Some(l.intersect(&r))
        }
        AstExprKind::Binary {
            op: AstBinaryOp::LogOr,
            lhs,
            rhs,
        } => {
            let l = eval_cond_domain(lhs, mv, saw_ordered, d + 1)?;
            let r = eval_cond_domain(rhs, mv, saw_ordered, d + 1)?;
            Some(l.union(&r))
        }
        AstExprKind::Binary { op, lhs, rhs } => {
            let (vs, lit_e, eff) = if let Some(s) = match_var_atom(lhs, mv) {
                (s, rhs.as_ref(), *op)
            } else {
                let s = match_var_atom(rhs, mv)?;
                let fl = match op {
                    AstBinaryOp::Lt => AstBinaryOp::Gt,
                    AstBinaryOp::Le => AstBinaryOp::Ge,
                    AstBinaryOp::Gt => AstBinaryOp::Lt,
                    AstBinaryOp::Ge => AstBinaryOp::Le,
                    AstBinaryOp::Eq | AstBinaryOp::Ne => *op,
                    _ => return None,
                };
                (s, lhs.as_ref(), fl)
            };
            let AstExprKind::IntLit(raw) = lit_e.kind else {
                return None;
            };
            if !is_rs_int(&lit_e.ty) || is_rs_ptr(&lit_e.ty) {
                return None;
            }
            let (lb, ls) = rs_int_bits_signed(&lit_e.ty);
            if (lb > mv.bits && (vs || (raw & gndli_ir::bit_mask(lb)) > mask))
                || (lb < mv.bits && ls)
            {
                return None;
            }
            let k = raw & mask;
            let cmp_signed = vs && ls;
            if matches!(
                eff,
                AstBinaryOp::Lt | AstBinaryOp::Le | AstBinaryOp::Gt | AstBinaryOp::Ge
            ) {
                *saw_ordered = true;
            }
            let dom = match eff {
                AstBinaryOp::Eq => Domain::single(k, k),
                AstBinaryOp::Ne => Domain::single(k, k).complement(mask),
                AstBinaryOp::Lt | AstBinaryOp::Le | AstBinaryOp::Gt | AstBinaryOp::Ge
                    if !cmp_signed =>
                {
                    match eff {
                        AstBinaryOp::Lt => {
                            if k == 0 {
                                Domain::default()
                            } else {
                                Domain::single(0, k - 1)
                            }
                        }
                        AstBinaryOp::Le => Domain::single(0, k),
                        AstBinaryOp::Gt => {
                            if k == mask {
                                Domain::default()
                            } else {
                                Domain::single(k + 1, mask)
                            }
                        }
                        _ => Domain::single(k, mask),
                    }
                }
                AstBinaryOp::Lt | AstBinaryOp::Le | AstBinaryOp::Gt | AstBinaryOp::Ge => {
                    let sign_bit = 1u128 << (mv.bits - 1);
                    let sv = gndli_ir::sext_u128(k, mv.bits);
                    let min_s = -(sign_bit as i128);
                    let max_s = (sign_bit - 1) as i128;
                    let (slo, shi) = match eff {
                        AstBinaryOp::Lt => (min_s, sv - 1),
                        AstBinaryOp::Le => (min_s, sv),
                        AstBinaryOp::Gt => (sv + 1, max_s),
                        _ => (sv, max_s),
                    };
                    if slo > shi {
                        Domain::default()
                    } else if slo >= 0 {
                        Domain::single(slo as u128, shi as u128)
                    } else if shi < 0 {
                        Domain::single((slo as u128) & mask, (shi as u128) & mask)
                    } else {
                        Domain::single(0, shi as u128)
                            .union(&Domain::single((slo as u128) & mask, mask))
                    }
                }
                _ => return None,
            };
            Some(dom)
        }
        _ => None,
    }
}

struct Leaf {
    dom: Domain,
    body: Vec<RsStmt>,
}

fn collect_tree_leaves(
    stmts: &[RsStmt],
    dom: Domain,
    mv: &MatchVar,
    saw_ordered: &mut bool,
    leaves: &mut Vec<Leaf>,
    d: usize,
) -> bool {
    if dom.is_empty() {
        return true;
    }
    if d > MAX_MATCH_TREE_DEPTH || leaves.len() >= MAX_MATCH_LEAVES {
        return false;
    }
    if let Some(RsStmt::If {
        cond,
        then_body,
        else_body,
    }) = stmts.first()
    {
        let tail = &stmts[1..];
        let can_split = (tail.is_empty()) || (else_body.is_none() && all_paths_term(then_body, 0));
        if can_split && let Some(cd) = eval_cond_domain(cond, mv, saw_ordered, 0) {
            let mask = gndli_ir::bit_mask(mv.bits);
            let t_dom = dom.intersect(&cd);
            let e_dom = dom.intersect(&cd.complement(mask));
            let e_slice: &[RsStmt] = if !tail.is_empty() {
                tail
            } else {
                else_body.as_deref().unwrap_or(&[])
            };
            return collect_tree_leaves(then_body, t_dom, mv, saw_ordered, leaves, d + 1)
                && collect_tree_leaves(e_slice, e_dom, mv, saw_ordered, leaves, d + 1);
        }
    }
    leaves.push(Leaf {
        dom,
        body: stmts.to_vec(),
    });
    true
}

fn extract_root_var(
    cond: &AstExpr,
    env: &BTreeMap<String, AstType>,
    addr_taken: &BTreeSet<String>,
) -> Option<MatchVar> {
    let AstExprKind::Binary { lhs, rhs, .. } = &cond.kind else {
        return None;
    };
    for side in [lhs.as_ref(), rhs.as_ref()] {
        let var_e = match &side.kind {
            AstExprKind::Var(n) => Some((n.as_str(), &side.ty)),
            AstExprKind::Cast { expr: inn, .. } => match &inn.kind {
                AstExprKind::Var(n) => Some((n.as_str(), &inn.ty)),
                _ => None,
            },
            _ => None,
        };
        if let Some((n, vty)) = var_e
            && !addr_taken.contains(n)
            && let Some(ty) = env.get(n)
            && ty == vty
            && is_rs_int(ty)
            && !is_rs_ptr(ty)
            && !is_rs_usize(ty)
        {
            let (bits, signed) = rs_int_bits_signed(ty);
            if matches!(bits, 8 | 16 | 32 | 64) {
                return Some(MatchVar {
                    name: n.to_string(),
                    bits,
                    signed,
                    ty: ty.clone(),
                });
            }
        }
    }
    None
}

fn try_fold_one_if_tree(
    stmt: &RsStmt,
    env: &BTreeMap<String, AstType>,
    addr_taken: &BTreeSet<String>,
) -> Option<RsStmt> {
    let RsStmt::If {
        cond,
        else_body: Some(_),
        ..
    } = stmt
    else {
        return None;
    };
    let mv = extract_root_var(cond, env, addr_taken)?;
    let mask = gndli_ir::bit_mask(mv.bits);
    let mut saw_ordered = false;
    let mut raw_leaves = Vec::new();
    if !collect_tree_leaves(
        core::slice::from_ref(stmt),
        Domain::single(0, mask),
        &mv,
        &mut saw_ordered,
        &mut raw_leaves,
        0,
    ) {
        return None;
    }
    // Merge leaves with structurally identical bodies.
    let mut merged: Vec<Leaf> = Vec::new();
    for lf in raw_leaves {
        if let Some(prev) = merged
            .iter_mut()
            .find(|p| rs_stmts_eq(&p.body, &lf.body, 0))
        {
            prev.dom = prev.dom.union(&lf.dom);
        } else {
            merged.push(lf);
        }
    }
    let min_arms = if saw_ordered {
        MIN_MATCH_ARMS_ORDERED
    } else {
        MIN_MATCH_ARMS
    };
    if merged.len() < min_arms + 1 {
        return None;
    }
    let def_idx = merged
        .iter()
        .enumerate()
        .max_by_key(|(_, lf)| lf.dom.card())?
        .0;
    let def_leaf = merged.remove(def_idx);
    let mut total_vals = 0usize;
    for lf in &merged {
        let c = lf.dom.card();
        if c == 0 || c > MAX_ARM_CARD {
            return None;
        }
        total_vals += c as usize;
    }
    if total_vals > MAX_TOTAL_CASE_VALS {
        return None;
    }
    let key = |m: u128| -> i128 {
        if mv.signed {
            gndli_ir::sext_u128(m, mv.bits)
        } else {
            m as i128
        }
    };
    let mut arms: Vec<(Vec<u128>, Vec<RsStmt>)> = merged
        .into_iter()
        .map(|lf| {
            let mut vs = lf.dom.to_values();
            vs.sort_by_key(|&m| key(m));
            (vs, lf.body)
        })
        .collect();
    arms.sort_by_key(|(vs, _)| key(vs[0]));
    let default = (!def_leaf.body.is_empty()).then_some(def_leaf.body);
    Some(RsStmt::Switch {
        selector: AstExpr::var(mv.name, mv.ty, cond.origin_addr),
        arms,
        default,
    })
}

/// Fold compiler-lowered binary-search `if`/`else if` decision trees on a single pure integer
/// variable into idiomatic flat Rust `match` statements (exact over all `2^w` bit patterns).
pub(crate) fn fold_if_trees_to_match(
    stmts: &mut [RsStmt],
    env: &BTreeMap<String, AstType>,
    addr_taken: &BTreeSet<String>,
) {
    if !rs_within_depth(stmts, 0) {
        return;
    }
    let mut blocked = addr_taken.clone();
    let mut decl_counts = BTreeMap::new();
    collect_conflicting_decls(stmts, env, &mut decl_counts, &mut blocked, 0);
    for (n, c) in decl_counts {
        if c > 1 {
            blocked.insert(n);
        }
    }
    fold_if_trees_rec(stmts, env, &blocked, 0);
}

fn collect_conflicting_decls(
    stmts: &[RsStmt],
    env: &BTreeMap<String, AstType>,
    counts: &mut BTreeMap<String, usize>,
    blocked: &mut BTreeSet<String>,
    d: usize,
) {
    if d > MAX_STMT_DEPTH {
        blocked.extend(env.keys().cloned());
        return;
    }
    for s in stmts {
        match s {
            RsStmt::VarDecl { var, .. } => {
                *counts.entry(var.name.clone()).or_insert(0) += 1;
                if env.get(&var.name).is_some_and(|t| *t != var.ty) {
                    blocked.insert(var.name.clone());
                }
            }
            RsStmt::ForRange { var, body, .. } => {
                *counts.entry(var.name.clone()).or_insert(0) += 1;
                if env.get(&var.name).is_some_and(|t| *t != var.ty) {
                    blocked.insert(var.name.clone());
                }
                collect_conflicting_decls(body, env, counts, blocked, d + 1);
            }
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_conflicting_decls(then_body, env, counts, blocked, d + 1);
                if let Some(eb) = else_body {
                    collect_conflicting_decls(eb, env, counts, blocked, d + 1);
                }
            }
            RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::Block(body)
            | RsStmt::LabeledBlock { body, .. }
            | RsStmt::LabeledLoop { body, .. } => {
                collect_conflicting_decls(body, env, counts, blocked, d + 1);
            }
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms {
                    collect_conflicting_decls(b, env, counts, blocked, d + 1);
                }
                if let Some(df) = default {
                    collect_conflicting_decls(df, env, counts, blocked, d + 1);
                }
            }
            RsStmt::StateMachine { arms } => {
                for (_, b) in arms {
                    collect_conflicting_decls(b, env, counts, blocked, d + 1);
                }
            }
            _ => {}
        }
    }
}

fn fold_if_trees_rec(
    stmts: &mut [RsStmt],
    env: &BTreeMap<String, AstType>,
    addr_taken: &BTreeSet<String>,
    d: usize,
) {
    if d > MAX_STMT_DEPTH {
        return;
    }
    for s in stmts.iter_mut() {
        if let Some(sw) = try_fold_one_if_tree(s, env, addr_taken) {
            *s = sw;
        }
        match s {
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                fold_if_trees_rec(then_body, env, addr_taken, d + 1);
                if let Some(eb) = else_body {
                    fold_if_trees_rec(eb, env, addr_taken, d + 1);
                }
            }
            RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::ForRange { body, .. }
            | RsStmt::Block(body)
            | RsStmt::LabeledBlock { body, .. }
            | RsStmt::LabeledLoop { body, .. } => {
                fold_if_trees_rec(body, env, addr_taken, d + 1);
            }
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms.iter_mut() {
                    fold_if_trees_rec(b, env, addr_taken, d + 1);
                }
                if let Some(df) = default {
                    fold_if_trees_rec(df, env, addr_taken, d + 1);
                }
            }
            RsStmt::StateMachine { arms } => {
                for (_, b) in arms.iter_mut() {
                    fold_if_trees_rec(b, env, addr_taken, d + 1);
                }
            }
            _ => {}
        }
    }
}
