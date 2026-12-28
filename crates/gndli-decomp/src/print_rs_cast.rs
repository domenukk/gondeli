// SPDX-License-Identifier: MIT OR Apache-2.0
//! Sound cast-narrowing and strict-provenance pointer arithmetic helpers for readable
//! (`!exact_wrapping`) Rust emission in [`crate::print_rs_expr`].

use core::fmt::Write as _;

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstType};
use crate::print_rs::{RsCtx, format_rs_type, is_rs_int, is_rs_ptr, rs_int_bits_signed};
use crate::print_rs_expr::{common_bin_ty, emit_rs_atom, emit_rs_coerced_hex};
use crate::print_rs_prec::{
    PrecSpec, RustPrec, emit_rs_prec, emit_rs_ptr_cast_suffix, rust_bin_prec,
};
use crate::print_rs_readable::format_rs_typed_lit;
use crate::source_map::SourceWriter;

const MAX_DEPTH: usize = 16;

/// Peel only non-narrowing pointer-width (`>= 64`) integer casts to reach a pointer expression.
pub(crate) fn peel_to_rs_ptr_strict<'a>(expr: &'a AstExpr, ctx: &RsCtx<'_>) -> Option<&'a AstExpr> {
    let mut cur = expr;
    for _ in 0..4 {
        let ty = ctx.effective_ty(cur);
        if is_rs_ptr(&ty) {
            return Some(cur);
        }
        let AstExprKind::Cast { target, expr: inn } = &cur.kind else {
            return None;
        };
        if !is_rs_int(target) {
            return None;
        }
        let tb = ctx.int_bits_signed(target).0;
        let it = ctx.effective_ty(inn);
        let non_narrow = tb >= 64 && (!is_rs_int(&it) || tb >= ctx.int_bits_signed(&it).0);
        if !non_narrow {
            return None;
        }
        cur = inn;
    }
    None
}

fn peel_non_narrow_int<'a>(mut expr: &'a AstExpr, min_bits: u16, ctx: &RsCtx<'_>) -> &'a AstExpr {
    for _ in 0..4 {
        let AstExprKind::Cast { target, expr: inn } = &expr.kind else {
            break;
        };
        if !is_rs_int(target) {
            break;
        }
        let tb = rs_int_bits_signed(target).0;
        let it = ctx.effective_ty(inn);
        if tb >= min_bits && (!is_rs_int(&it) || tb >= rs_int_bits_signed(&it).0) {
            expr = inn;
            continue;
        }
        break;
    }
    expr
}

fn emit_ptr_base(
    w: &mut SourceWriter,
    base: &AstExpr,
    ctx: &RsCtx<'_>,
    depth: usize,
) -> Option<AstType> {
    let bty = ctx.effective_ty(base);
    if let AstType::Array { elem, .. } = &bty {
        let AstExprKind::Var(n) = &base.kind else {
            return None;
        };
        w.push_str(&crate::print_rs::sanitize_rs_ident(n));
        w.push_str(".as_mut_ptr()");
        Some(AstType::ptr((**elem).clone()))
    } else if is_rs_ptr(&bty) {
        emit_rs_atom(w, base, ctx, depth + 1);
        Some(bty)
    } else {
        None
    }
}

/// Emit `ptr.map_addr(|a| a.wrapping_add(k) & !inv)` for aligned pointer rounding casts such as
/// `((var_3 as usize as u64).wrapping_add(11) & 0xfffffffffffffff8) as usize as *mut u32`.
pub(crate) fn try_emit_rs_aligned_ptr(
    w: &mut SourceWriter,
    expr: &AstExpr,
    expected: &AstType,
    ctx: &RsCtx<'_>,
    depth: usize,
) -> bool {
    if depth > MAX_DEPTH || !is_rs_ptr(expected) || matches!(expected, AstType::Array { .. }) {
        return false;
    }
    let inner = peel_non_narrow_int(expr, 64, ctx);
    let AstExprKind::Binary {
        op: AstBinaryOp::BitAnd,
        lhs,
        rhs,
    } = &inner.kind
    else {
        return false;
    };
    let (val_e, mask_lit) = if let AstExprKind::IntLit(m) = rhs.kind {
        (lhs.as_ref(), m)
    } else if let AstExprKind::IntLit(m) = lhs.kind {
        (rhs.as_ref(), m)
    } else {
        return false;
    };
    let vty = ctx.effective_ty(inner);
    if !is_rs_int(&vty) {
        return false;
    }
    let wb = rs_int_bits_signed(&vty).0;
    if wb != 64 {
        return false;
    }
    let full = gndli_ir::bit_mask(wb);
    let masked = mask_lit & full;
    let inv = (!masked) & full;
    if inv == 0 || inv > 0xfff || (inv & (inv + 1)) != 0 {
        return false;
    }
    let vu = peel_non_narrow_int(val_e, 64, ctx);
    struct AlignSpec<'a> {
        base: &'a AstExpr,
        delta: Option<u64>,
        is_add: bool,
    }
    let spec = if let Some(b) = peel_to_rs_ptr_strict(vu, ctx) {
        AlignSpec {
            base: b,
            delta: None,
            is_add: true,
        }
    } else if let AstExprKind::Binary {
        op: op @ (AstBinaryOp::Add | AstBinaryOp::Sub),
        lhs: bl,
        rhs: br,
    } = &vu.kind
    {
        if let Some(b) = peel_to_rs_ptr_strict(bl, ctx)
            && let AstExprKind::IntLit(k) = br.kind
            && k <= u128::from(u32::MAX)
        {
            AlignSpec {
                base: b,
                delta: Some(k as u64),
                is_add: *op == AstBinaryOp::Add,
            }
        } else if *op == AstBinaryOp::Add
            && let Some(b) = peel_to_rs_ptr_strict(br, ctx)
            && let AstExprKind::IntLit(k) = bl.kind
            && k <= u128::from(u32::MAX)
        {
            AlignSpec {
                base: b,
                delta: Some(k as u64),
                is_add: true,
            }
        } else {
            return false;
        }
    } else {
        return false;
    };
    let mut tmp = SourceWriter::new();
    let Some(res_ty) = emit_ptr_base(&mut tmp, spec.base, ctx, depth) else {
        return false;
    };
    w.push_str(&tmp.buf);
    match spec.delta {
        None => {
            let _ok = write!(w.buf, ".map_addr(|a| a & !{inv})");
        }
        Some(0) => {
            let _ok = write!(w.buf, ".map_addr(|a| a & !{inv})");
        }
        Some(k) if spec.is_add => {
            let _ok = write!(w.buf, ".map_addr(|a| a.wrapping_add({k}) & !{inv})");
        }
        Some(k) => {
            let _ok = write!(w.buf, ".map_addr(|a| a.wrapping_sub({k}) & !{inv})");
        }
    }
    w.advance_cursor_to_end();
    if format_rs_type(&res_ty) != format_rs_type(expected) {
        emit_rs_ptr_cast_suffix(w, &res_ty, expected);
    }
    true
}

struct PtrStep<'a> {
    is_add: bool,
    off: &'a AstExpr,
}

/// Emit nested pointer byte-offset arithmetic such as
/// `((stack_frame as usize as u64).wrapping_add(256).wrapping_add(v as i32 as u64)) as usize as *mut u32`
/// using UB-free `.add(k)` / `.wrapping_byte_offset(s as isize)` / `.wrapping_byte_add(...)`.
pub(crate) fn try_emit_rs_nested_ptr_arith(
    w: &mut SourceWriter,
    expr: &AstExpr,
    expected: &AstType,
    ctx: &RsCtx<'_>,
    depth: usize,
) -> bool {
    if depth > MAX_DEPTH || !is_rs_ptr(expected) || matches!(expected, AstType::Array { .. }) {
        return false;
    }
    let mut steps: Vec<PtrStep<'_>> = Vec::new();
    let mut cur = peel_non_narrow_int(expr, 64, ctx);
    for _ in 0..4 {
        let AstExprKind::Binary {
            op: op @ (AstBinaryOp::Add | AstBinaryOp::Sub),
            lhs,
            rhs,
        } = &cur.kind
        else {
            break;
        };
        let cty = ctx.effective_ty(cur);
        if is_rs_int(&cty) && rs_int_bits_signed(&cty).0 < 64 {
            return false;
        }
        if peel_to_rs_ptr_strict(rhs, ctx).is_some() {
            if *op == AstBinaryOp::Add && peel_to_rs_ptr_strict(lhs, ctx).is_none() {
                steps.push(PtrStep {
                    is_add: true,
                    off: lhs,
                });
                cur = peel_non_narrow_int(rhs, 64, ctx);
                continue;
            }
            return false;
        }
        steps.push(PtrStep {
            is_add: *op == AstBinaryOp::Add,
            off: rhs,
        });
        cur = peel_non_narrow_int(lhs, 64, ctx);
    }
    if steps.len() < 2 {
        return false;
    }
    let Some(base) = peel_to_rs_ptr_strict(cur, ctx) else {
        return false;
    };
    steps.reverse();
    let mut tmp = SourceWriter::new();
    let Some(res_ty) = emit_ptr_base(&mut tmp, base, ctx, depth) else {
        return false;
    };
    let arr_u8_len = match ctx.effective_ty(base) {
        AstType::Array { elem, len } if elem.bit_width() == 8 => Some(len),
        _ => None,
    };
    let is_u8_ptr = matches!(
        &res_ty,
        AstType::Ptr { pointee, .. }
            if pointee.bit_width() == 8 && (pointee.is_int_or_bool() || matches!(**pointee, AstType::Unknown { bits: 8 }))
    );
    w.push_str(&tmp.buf);
    let isize_max = (1u128 << (ctx.usize_bits() - 1)) - 1;
    // Combine `[off, +k]` or `[+k, off]` on non-array pointers into a single `.byte_add` / `.add`
    // (or `.wrapping_*` when not proven `<= isize::MAX`) when `peeled + k` cannot overflow at the
    // peeled expression's own bit width (matching `emit_rs_shifted_usize`).
    if arr_u8_len.is_none() && steps.len() == 2 && steps[0].is_add && steps[1].is_add {
        let pair = if let AstExprKind::IntLit(k) = steps[1].off.kind
            && k <= u128::from(u32::MAX)
            && match_sext_to_64(steps[0].off, ctx).is_none()
        {
            Some((steps[0].off, k))
        } else if let AstExprKind::IntLit(k) = steps[0].off.kind
            && k <= u128::from(u32::MAX)
            && match_sext_to_64(steps[1].off, ctx).is_none()
        {
            Some((steps[1].off, k))
        } else {
            None
        };
        if let Some((off_e, k)) = pair {
            let peeled = crate::print_rs_readable::peel_unsigned_int_widening(off_e, ctx);
            let pty = ctx.effective_ty(peeled);
            let (pw, ps) = ctx.int_bits_signed(&pty);
            if is_rs_int(&pty)
                && !is_rs_ptr(&pty)
                && !ps
                && pw <= 64
                && let Some(r) = crate::print_rs_bounds::eval_urange_in(peeled, pw, ctx, 0)
                && let Some(sum_hi) = r.hi.checked_add(k)
                && sum_hi <= gndli_ir::bit_mask(pw)
            {
                let in_isize = sum_hi <= isize_max;
                w.push_str(match (is_u8_ptr, in_isize) {
                    (true, true) => ".add(",
                    (false, true) => ".byte_add(",
                    (true, false) => ".wrapping_add(",
                    (false, false) => ".wrapping_byte_add(",
                });
                crate::print_rs_readable::emit_rs_shifted_usize(w, off_e, k as i64, ctx, depth + 1);
                w.push_str(")");
                if format_rs_type(&res_ty) != format_rs_type(expected) {
                    emit_rs_ptr_cast_suffix(w, &res_ty, expected);
                }
                return true;
            }
        }
    }
    // Combine `[+(x << s), -k]` where `k` is a multiple of `1 << s` and `x >= k >> s` is proven
    // into a single `.byte_add(((x - (k >> s)) << s) as usize)` (exact mod 2^w, no underflow).
    if arr_u8_len.is_none()
        && steps.len() == 2
        && steps[0].is_add
        && !steps[1].is_add
        && let AstExprKind::IntLit(k) = steps[1].off.kind
        && k > 0
        && k <= u128::from(u32::MAX)
        && let AstExprKind::Binary {
            op: AstBinaryOp::Shl,
            lhs: sl,
            rhs: sr,
        } = &steps[0].off.kind
        && let AstExprKind::IntLit(sh) = sr.kind
        && (1..=4).contains(&sh)
        && k.is_multiple_of(1u128 << (sh as u32))
    {
        let q = k >> (sh as u32);
        let st_ty = ctx.effective_ty(sl);
        let (sw, ss) = ctx.int_bits_signed(&st_ty);
        if is_rs_int(&st_ty)
            && !is_rs_ptr(&st_ty)
            && !ss
            && sw == 64
            && let Some(r) = crate::print_rs_bounds::eval_urange_in(sl, sw, ctx, 0)
            && r.lo >= q
        {
            let in_isize = (r.hi - q)
                .checked_shl(sh as u32)
                .is_some_and(|v| v <= isize_max);
            w.push_str(match (is_u8_ptr, in_isize) {
                (true, true) => ".add(",
                (false, true) => ".byte_add(",
                (true, false) => ".wrapping_add(",
                (false, false) => ".wrapping_byte_add(",
            });
            let already_usize = crate::print_rs::is_rs_usize(&st_ty);
            if !already_usize {
                w.push_str("(");
            }
            w.push_str("(");
            emit_rs_prec(
                w,
                sl,
                &st_ty,
                PrecSpec(RustPrec::Add, false, false),
                ctx,
                depth + 1,
            );
            let _ok = write!(w.buf, " - {q}) << {sh}");
            w.advance_cursor_to_end();
            if !already_usize {
                w.push_str(") as usize");
            }
            w.push_str(")");
            if format_rs_type(&res_ty) != format_rs_type(expected) {
                emit_rs_ptr_cast_suffix(w, &res_ty, expected);
            }
            return true;
        }
    }
    let has_later_sub = steps.iter().any(|s| !s.is_add);
    for (idx, st) in steps.iter().enumerate() {
        if let AstExprKind::IntLit(k) = st.off.kind
            && k <= u128::from(u32::MAX)
        {
            if idx == 0 && st.is_add && arr_u8_len.is_some_and(|len| k <= u128::from(len)) {
                let _ok = write!(w.buf, ".add({k})");
            } else if st.is_add && arr_u8_len.is_none() && !has_later_sub && k <= isize_max {
                let m = if is_u8_ptr { "add" } else { "byte_add" };
                let _ok = write!(w.buf, ".{m}({k})");
            } else if is_u8_ptr {
                let m = if st.is_add {
                    "wrapping_add"
                } else {
                    "wrapping_sub"
                };
                let _ok = write!(w.buf, ".{m}({k})");
            } else {
                let m = if st.is_add {
                    "wrapping_byte_add"
                } else {
                    "wrapping_byte_sub"
                };
                let _ok = write!(w.buf, ".{m}({k})");
            }
            w.advance_cursor_to_end();
        } else if st.is_add
            && let Some(sext_inn) = match_sext_to_64(st.off, ctx)
        {
            w.push_str(if is_u8_ptr {
                ".wrapping_offset("
            } else {
                ".wrapping_byte_offset("
            });
            emit_rs_clean_isize(w, sext_inn, ctx, depth + 1);
            w.push_str(")");
        } else {
            let safe_add = st.is_add && arr_u8_len.is_none() && !has_later_sub && {
                let oty = ctx.effective_ty(st.off);
                let (ow, os) = ctx.int_bits_signed(&oty);
                is_rs_int(&oty)
                    && !is_rs_ptr(&oty)
                    && !os
                    && ow <= 64
                    && crate::print_rs_bounds::eval_urange_in(st.off, ow, ctx, 0)
                        .is_some_and(|r| r.hi <= isize_max)
            };
            w.push_str(match (st.is_add, is_u8_ptr, safe_add) {
                (true, true, true) => ".add(",
                (true, false, true) => ".byte_add(",
                (true, true, false) => ".wrapping_add(",
                (false, true, _) => ".wrapping_sub(",
                (true, false, false) => ".wrapping_byte_add(",
                (false, false, _) => ".wrapping_byte_sub(",
            });
            crate::print_rs_readable::emit_rs_clean_usize(w, st.off, ctx, depth + 1);
            w.push_str(")");
        }
    }
    if format_rs_type(&res_ty) != format_rs_type(expected) {
        emit_rs_ptr_cast_suffix(w, &res_ty, expected);
    }
    true
}

fn match_sext_to_64<'a>(expr: &'a AstExpr, ctx: &RsCtx<'_>) -> Option<&'a AstExpr> {
    let AstExprKind::Cast { target, expr: inn } = &expr.kind else {
        return None;
    };
    if !is_rs_int(target) || rs_int_bits_signed(target).0 != 64 {
        return None;
    }
    let it = ctx.effective_ty(inn);
    if is_rs_int(&it) && !is_rs_ptr(&it) {
        let (ib, is_) = rs_int_bits_signed(&it);
        if is_ && ib <= 64 {
            return Some(inn);
        }
    }
    None
}

fn emit_rs_clean_isize(w: &mut SourceWriter, expr: &AstExpr, ctx: &RsCtx<'_>, depth: usize) {
    let mut cur = expr;
    // Collapse `i8/i16/i32 -> i64 -> isize` to `i8/i16/i32 -> isize`.
    for _ in 0..4 {
        if let AstExprKind::Cast { target, expr: inn } = &cur.kind
            && is_rs_int(target)
        {
            let it = ctx.effective_ty(inn);
            if is_rs_int(&it) && !is_rs_ptr(&it) {
                let (tb, ts) = ctx.int_bits_signed(target);
                let (ib, is_) = rs_int_bits_signed(&it);
                if ts && is_ && ib <= tb && tb <= 64 {
                    cur = inn;
                    continue;
                }
            }
        }
        break;
    }
    emit_rs_atom(w, cur, ctx, depth);
    w.push_str(" as isize");
}

pub(crate) use crate::print_rs_call::try_emit_rs_array_offset_int;

fn is_zext_from_le(expr: &AstExpr, eb: u16, ctx: &RsCtx<'_>, d: usize) -> bool {
    if d > MAX_DEPTH {
        return false;
    }
    if let AstExprKind::IntLit(v) = expr.kind {
        if !is_rs_int(&expr.ty) {
            return false;
        }
        let (lb, ls) = ctx.int_bits_signed(&expr.ty);
        let masked = v & gndli_ir::bit_mask(lb);
        if ls {
            let sv = gndli_ir::sext_u128(masked, lb);
            return sv >= 0 && (sv as u128) <= gndli_ir::bit_mask(eb);
        }
        return masked <= gndli_ir::bit_mask(eb);
    }
    if let AstExprKind::BoolLit(_) = expr.kind {
        return true;
    }
    let et = ctx.effective_ty(expr);
    if is_rs_int(&et) && !is_rs_ptr(&et) {
        let (b, s) = ctx.int_bits_signed(&et);
        if !s && b <= eb {
            return true;
        }
    }
    if let AstExprKind::Cast { target, expr: inn } = &expr.kind
        && is_rs_int(target)
        && !is_rs_ptr(target)
    {
        let (tb, ts) = ctx.int_bits_signed(target);
        if !ts && tb <= eb {
            return true;
        }
        if tb >= eb && (!ts || tb > eb) {
            return is_zext_from_le(inn, eb, ctx, d + 1);
        }
    }
    false
}

fn can_narrow_low_bits(expr: &AstExpr, eb: u16, ctx: &RsCtx<'_>, d: usize) -> bool {
    if d > MAX_DEPTH {
        return false;
    }
    match &expr.kind {
        AstExprKind::IntLit(_) | AstExprKind::BoolLit(_) => true,
        AstExprKind::Cast { target, expr: inn } if is_rs_int(target) && !is_rs_ptr(target) => {
            let tb = ctx.int_bits_signed(target).0;
            if tb < eb {
                return true;
            }
            let it = ctx.effective_ty(inn);
            (is_rs_int(&it) && !is_rs_ptr(&it) && ctx.int_bits_signed(&it).0 <= eb)
                || can_narrow_low_bits(inn, eb, ctx, d + 1)
        }
        AstExprKind::Binary { op, lhs, rhs } => match op {
            AstBinaryOp::BitAnd
            | AstBinaryOp::BitOr
            | AstBinaryOp::BitXor
            | AstBinaryOp::Add
            | AstBinaryOp::Sub
            | AstBinaryOp::Mul => {
                can_narrow_low_bits(lhs, eb, ctx, d + 1) && can_narrow_low_bits(rhs, eb, ctx, d + 1)
            }
            AstBinaryOp::Shl => {
                matches!(rhs.kind, AstExprKind::IntLit(k) if k < u128::from(eb))
                    && can_narrow_low_bits(lhs, eb, ctx, d + 1)
            }
            AstBinaryOp::Shr => {
                let slt = crate::print_rs_expr::shift_lhs_ty(lhs, rhs, &expr.ty, ctx);
                !ctx.int_bits_signed(&slt).1
                    && matches!(rhs.kind, AstExprKind::IntLit(k) if k < u128::from(eb))
                    && is_zext_from_le(lhs, eb, ctx, d + 1)
            }
            _ => false,
        },
        _ => {
            let et = ctx.effective_ty(expr);
            is_rs_int(&et) && !is_rs_ptr(&et) && ctx.int_bits_signed(&et).0 <= eb
        }
    }
}

fn is_signed_same_width_op(expr: &AstExpr, eb: u16, ctx: &RsCtx<'_>, d: usize) -> bool {
    if d > MAX_DEPTH {
        return false;
    }
    match &expr.kind {
        AstExprKind::IntLit(_) => true,
        AstExprKind::Cast { target, expr: inn }
            if is_rs_int(target) && ctx.int_bits_signed(target).0 == eb =>
        {
            let it = ctx.effective_ty(inn);
            (is_rs_int(&it)
                && !is_rs_ptr(&it)
                && ctx.int_bits_signed(&it).1
                && ctx.int_bits_signed(&it).0 >= eb)
                || is_signed_same_width_op(inn, eb, ctx, d + 1)
        }
        AstExprKind::Binary {
            op: AstBinaryOp::Add | AstBinaryOp::Sub | AstBinaryOp::Mul,
            lhs,
            rhs,
        } => {
            let et = ctx.effective_ty(expr);
            is_rs_int(&et)
                && ctx.int_bits_signed(&et).0 == eb
                && is_signed_same_width_op(lhs, eb, ctx, d + 1)
                && is_signed_same_width_op(rhs, eb, ctx, d + 1)
        }
        _ => {
            let et = ctx.effective_ty(expr);
            is_rs_int(&et) && !is_rs_ptr(&et) && ctx.int_bits_signed(&et) == (eb, true)
        }
    }
}

fn is_cast_from_wider_int(expr: &AstExpr, eb: u16, ctx: &RsCtx<'_>) -> bool {
    if let AstExprKind::Cast { target, expr: inn } = &expr.kind
        && is_rs_int(target)
        && ctx.int_bits_signed(target).0 == eb
    {
        let it = ctx.effective_ty(inn);
        return is_rs_int(&it) && !is_rs_ptr(&it) && ctx.int_bits_signed(&it).0 > eb;
    }
    false
}

/// Emit `expr` (a `Binary` expression) directly at narrower/signed `expected` integer type when
/// the intermediate widening or unsignedness is strictly dead under `as expected`.
pub(crate) fn try_emit_rs_narrow_bin(
    w: &mut SourceWriter,
    expr: &AstExpr,
    expected: &AstType,
    ctx: &RsCtx<'_>,
    depth: usize,
) -> bool {
    if depth > MAX_DEPTH || !is_rs_int(expected) || is_rs_ptr(expected) {
        return false;
    }
    let AstExprKind::Binary { op, lhs, rhs } = &expr.kind else {
        return false;
    };
    if op.is_boolean() {
        return false;
    }
    let (eb, es) = ctx.int_bits_signed(expected);
    if !matches!(eb, 8 | 16 | 32 | 64)
        || (crate::print_rs::is_rs_usize(expected) && !matches!(ctx.opts.ptr_bits, 32 | 64))
    {
        return false;
    }
    // 0. Strip redundant low-bit mask `(x & bit_mask(eb)) as u{eb}/i{eb}` -> `x as u{eb}/i{eb}`.
    if *op == AstBinaryOp::BitAnd && eb < 64 {
        let low_mask = gndli_ir::bit_mask(eb);
        let peeled_side = if matches!(rhs.kind, AstExprKind::IntLit(m) if m == low_mask) {
            Some(lhs.as_ref())
        } else if matches!(lhs.kind, AstExprKind::IntLit(m) if m == low_mask) {
            Some(rhs.as_ref())
        } else {
            None
        };
        if let Some(side) = peeled_side {
            emit_rs_coerced_hex(w, side, expected, ctx, false, depth + 1);
            return true;
        }
    }
    // 0b. Same-width left-shift across signedness: `((x as uW) << k) as iW` -> `(x as iW) << k`
    //     and `((x as iW) << k) as uW` -> `(x as uW) << k` (Rust `<<` has no signed UB for `k < W`).
    if *op == AstBinaryOp::Shl
        && let AstExprKind::IntLit(k) = rhs.kind
        && k < u128::from(eb)
        && !crate::print_rs::is_rs_usize(expected)
    {
        let slt = crate::print_rs_expr::shift_lhs_ty(lhs, rhs, &expr.ty, ctx);
        if is_rs_int(&slt) && ctx.int_bits_signed(&slt) == (eb, !es) {
            let inn_opt = match &lhs.kind {
                AstExprKind::Cast { target, expr: inn }
                    if is_rs_int(target) && ctx.int_bits_signed(target).0 == eb =>
                {
                    let it = ctx.effective_ty(inn);
                    let (ib, is_) = ctx.int_bits_signed(&it);
                    let ts = ctx.int_bits_signed(target).1;
                    (is_rs_int(&it) && !is_rs_ptr(&it) && (ib >= eb || is_ == ts))
                        .then_some(inn.as_ref())
                }
                _ => {
                    let it = ctx.effective_ty(lhs);
                    (is_rs_int(&it) && !is_rs_ptr(&it) && ctx.int_bits_signed(&it).0 < eb)
                        .then_some(lhs.as_ref())
                }
            };
            if let Some(inn) = inn_opt {
                emit_bin_at_ty(
                    w,
                    inn,
                    rhs,
                    BinEmitSpec {
                        op: *op,
                        op_ty: expected,
                        use_wrap: false,
                        wrap_outer: true,
                    },
                    ctx,
                    depth,
                );
                return true;
            }
        }
    }
    // 1. Same-width signed arithmetic wrapped in unsigned: `((x_i32 as u32) op (y_i32 as u32)) as i32`.
    if es && matches!(op, AstBinaryOp::Add | AstBinaryOp::Sub | AstBinaryOp::Mul) {
        let op_ty = common_bin_ty(lhs, rhs, &expr.ty, ctx);
        let l_s = is_signed_same_width_op(lhs, eb, ctx, 0);
        let r_s = is_signed_same_width_op(rhs, eb, ctx, 0);
        let mixed_ok = (l_s && r_s)
            || (l_s
                && !matches!(lhs.kind, AstExprKind::IntLit(_))
                && is_cast_from_wider_int(rhs, eb, ctx))
            || (r_s
                && !matches!(rhs.kind, AstExprKind::IntLit(_))
                && is_cast_from_wider_int(lhs, eb, ctx));
        if is_rs_int(&op_ty)
            && ctx.int_bits_signed(&op_ty) == (eb, false)
            && mixed_ok
            && (!matches!(lhs.kind, AstExprKind::IntLit(_))
                || !matches!(rhs.kind, AstExprKind::IntLit(_)))
        {
            emit_bin_at_ty(
                w,
                lhs,
                rhs,
                BinEmitSpec {
                    op: *op,
                    op_ty: expected,
                    use_wrap: false,
                    wrap_outer: true,
                },
                ctx,
                depth,
            );
            return true;
        }
    }
    // 2. Truncating dead widening (`eb < wb`).
    let (wb, ws) = if matches!(op, AstBinaryOp::Shl | AstBinaryOp::Shr) {
        let slt = crate::print_rs_expr::shift_lhs_ty(lhs, rhs, &expr.ty, ctx);
        if !is_rs_int(&slt) {
            return false;
        }
        ctx.int_bits_signed(&slt)
    } else {
        let op_ty = common_bin_ty(lhs, rhs, &expr.ty, ctx);
        if !is_rs_int(&op_ty) {
            return false;
        }
        ctx.int_bits_signed(&op_ty)
    };
    if eb >= wb {
        return false;
    }
    let target_u = AstType::uint(eb);
    let ok = match op {
        AstBinaryOp::BitAnd
        | AstBinaryOp::BitOr
        | AstBinaryOp::BitXor
        | AstBinaryOp::Add
        | AstBinaryOp::Sub
        | AstBinaryOp::Mul => {
            can_narrow_low_bits(lhs, eb, ctx, 0) && can_narrow_low_bits(rhs, eb, ctx, 0)
        }
        AstBinaryOp::Div | AstBinaryOp::Rem => {
            !ws && is_zext_from_le(lhs, eb, ctx, 0) && is_zext_from_le(rhs, eb, ctx, 0)
        }
        AstBinaryOp::Shl => {
            matches!(rhs.kind, AstExprKind::IntLit(k) if k < u128::from(eb))
                && can_narrow_low_bits(lhs, eb, ctx, 0)
        }
        AstBinaryOp::Shr => {
            !ws && matches!(rhs.kind, AstExprKind::IntLit(k) if k < u128::from(eb))
                && is_zext_from_le(lhs, eb, ctx, 0)
        }
        _ => false,
    };
    if !ok {
        // 2a. `((x_iW as uW) +/- k) as iE` (`E < W`) -> `(x_iW +/- k) as iE`.
        if es
            && !ws
            && matches!(op, AstBinaryOp::Add | AstBinaryOp::Sub | AstBinaryOp::Mul)
            && is_signed_same_width_op(lhs, wb, ctx, 0)
            && is_signed_same_width_op(rhs, wb, ctx, 0)
            && (!matches!(lhs.kind, AstExprKind::IntLit(_))
                || !matches!(rhs.kind, AstExprKind::IntLit(_)))
        {
            let s_wide = AstType::sint(wb);
            w.push_str("(");
            emit_bin_at_ty(
                w,
                lhs,
                rhs,
                BinEmitSpec {
                    op: *op,
                    op_ty: &s_wide,
                    use_wrap: false,
                    wrap_outer: false,
                },
                ctx,
                depth,
            );
            w.push_str(") as ");
            w.push_str(&format_rs_type(expected));
            return true;
        }
        // 2b. Bitwise `(x_narrow op lit) as T` or `(narrow_expr op wider_var) as T` where at least
        //     one operand was widened to `wb > eb` (explicitly or via `common_bin_ty`).
        let is_bit = matches!(
            op,
            AstBinaryOp::BitAnd | AstBinaryOp::BitOr | AstBinaryOp::BitXor
        );
        let has_wide_cast = |e: &AstExpr| {
            let et = ctx.effective_ty(e);
            (is_rs_int(&et)
                && !is_rs_ptr(&et)
                && !matches!(e.kind, AstExprKind::IntLit(_))
                && rs_int_bits_signed(&et).0 < wb)
                || matches!(&e.kind, AstExprKind::Cast { target, expr: inn }
                    if is_rs_int(target) && rs_int_bits_signed(target).0 > eb
                        && is_rs_int(&ctx.effective_ty(inn)) && !is_rs_ptr(&ctx.effective_ty(inn)))
        };
        let one_side_saves = (has_wide_cast(lhs)
            && (matches!(rhs.kind, AstExprKind::IntLit(_))
                || can_narrow_low_bits(lhs, eb, ctx, 0)))
            || (has_wide_cast(rhs)
                && (matches!(lhs.kind, AstExprKind::IntLit(_))
                    || can_narrow_low_bits(rhs, eb, ctx, 0)));
        if is_bit
            && !crate::print_rs::is_rs_usize(expected)
            && one_side_saves
            && is_rs_int(&ctx.effective_ty(lhs))
            && !is_rs_ptr(&ctx.effective_ty(lhs))
            && is_rs_int(&ctx.effective_ty(rhs))
            && !is_rs_ptr(&ctx.effective_ty(rhs))
        {
            emit_bin_at_ty(
                w,
                lhs,
                rhs,
                BinEmitSpec {
                    op: *op,
                    op_ty: expected,
                    use_wrap: false,
                    wrap_outer: true,
                },
                ctx,
                depth,
            );
            return true;
        }
        return false;
    }
    // Bitwise ops and in-range `<<` have identical two's-complement semantics in `i{eb}` and `u{eb}`.
    if es
        && matches!(
            op,
            AstBinaryOp::BitAnd | AstBinaryOp::BitOr | AstBinaryOp::BitXor | AstBinaryOp::Shl
        )
    {
        emit_bin_at_ty(
            w,
            lhs,
            rhs,
            BinEmitSpec {
                op: *op,
                op_ty: expected,
                use_wrap: false,
                wrap_outer: true,
            },
            ctx,
            depth,
        );
        return true;
    }
    let need_cast = es || crate::print_rs::is_rs_usize(expected);
    if need_cast {
        w.push_str("(");
    }
    let use_wrap = matches!(op, AstBinaryOp::Add | AstBinaryOp::Sub | AstBinaryOp::Mul)
        && !crate::print_rs_bounds::rs_bin_cannot_overflow(*op, lhs, rhs, &target_u, ctx);
    emit_bin_at_ty(
        w,
        lhs,
        rhs,
        BinEmitSpec {
            op: *op,
            op_ty: &target_u,
            use_wrap,
            wrap_outer: !need_cast,
        },
        ctx,
        depth,
    );
    if need_cast {
        w.push_str(") as ");
        w.push_str(&format_rs_type(expected));
    }
    true
}

struct BinEmitSpec<'a> {
    op: AstBinaryOp,
    op_ty: &'a AstType,
    use_wrap: bool,
    wrap_outer: bool,
}

fn emit_bin_at_ty(
    w: &mut SourceWriter,
    lhs: &AstExpr,
    rhs: &AstExpr,
    spec: BinEmitSpec<'_>,
    ctx: &RsCtx<'_>,
    depth: usize,
) {
    let BinEmitSpec {
        op,
        op_ty,
        use_wrap,
        wrap_outer,
    } = spec;
    if matches!(op, AstBinaryOp::Shl | AstBinaryOp::Shr)
        && let AstExprKind::IntLit(k) = rhs.kind
    {
        let sym = if op == AstBinaryOp::Shl { "<<" } else { ">>" };
        if wrap_outer {
            w.push_str("(");
        }
        emit_rs_prec(
            w,
            lhs,
            op_ty,
            PrecSpec(RustPrec::Shift, op == AstBinaryOp::Shl, false),
            ctx,
            depth + 1,
        );
        let _ok = write!(w.buf, " {sym} {k}");
        w.advance_cursor_to_end();
        if wrap_outer {
            w.push_str(")");
        }
        return;
    }
    if use_wrap {
        let m = match op {
            AstBinaryOp::Add => "wrapping_add",
            AstBinaryOp::Sub => "wrapping_sub",
            _ => "wrapping_mul",
        };
        emit_rs_prec(
            w,
            lhs,
            op_ty,
            PrecSpec(RustPrec::Atom, false, false),
            ctx,
            depth + 1,
        );
        let _ok = write!(w.buf, ".{m}(");
        w.advance_cursor_to_end();
        emit_rs_prec(
            w,
            rhs,
            op_ty,
            PrecSpec(RustPrec::Or, false, false),
            ctx,
            depth + 1,
        );
        w.push_str(")");
        return;
    }
    let sym = match op {
        AstBinaryOp::Add => "+",
        AstBinaryOp::Sub => "-",
        AstBinaryOp::Mul => "*",
        AstBinaryOp::Div => "/",
        AstBinaryOp::Rem => "%",
        AstBinaryOp::BitAnd => "&",
        AstBinaryOp::BitXor => "^",
        AstBinaryOp::BitOr => "|",
        _ => return,
    };
    let in_bit = matches!(
        op,
        AstBinaryOp::BitAnd | AstBinaryOp::BitOr | AstBinaryOp::BitXor
    );
    let prec = rust_bin_prec(op);
    let l_min = if crate::print_rs_readable::rs_child_needs_clarifying_parens(op, lhs) {
        RustPrec::Atom
    } else {
        prec
    };
    let r_min = if crate::print_rs_readable::rs_child_needs_clarifying_parens(op, rhs) {
        RustPrec::Atom
    } else {
        prec.next()
    };
    if wrap_outer {
        w.push_str("(");
    }
    emit_rs_prec(
        w,
        lhs,
        op_ty,
        PrecSpec(l_min, false, in_bit),
        ctx,
        depth + 1,
    );
    let _ok = write!(w.buf, " {sym} ");
    w.advance_cursor_to_end();
    emit_rs_prec(
        w,
        rhs,
        op_ty,
        PrecSpec(r_min, false, in_bit),
        ctx,
        depth + 1,
    );
    if wrap_outer {
        w.push_str(")");
    }
}

fn peel_u_zext<'a>(expr: &'a AstExpr, ctx: &RsCtx<'_>) -> Option<(&'a AstExpr, u16)> {
    if let AstExprKind::Cast { target, expr: inn } = &expr.kind
        && is_rs_int(target)
        && !is_rs_ptr(target)
        && !rs_int_bits_signed(target).1
    {
        let it = ctx.effective_ty(inn);
        if is_rs_int(&it) && !is_rs_ptr(&it) {
            let (ib, is_) = rs_int_bits_signed(&it);
            let tb = rs_int_bits_signed(target).0;
            if !is_ && ib < tb && matches!(ib, 8 | 16 | 32) {
                return Some((inn, ib));
            }
        }
        return None;
    }
    let et = ctx.effective_ty(expr);
    if is_rs_int(&et) && !is_rs_ptr(&et) && !matches!(expr.kind, AstExprKind::IntLit(_)) {
        let (ib, is_) = rs_int_bits_signed(&et);
        if !is_ && matches!(ib, 8 | 16) {
            return Some((expr, ib));
        }
    }
    None
}

/// Emit narrowed `(... ) as usize` for widened unsigned bitwise/shift index expressions such as
/// `(var_3 as u32 & 0x3f) as usize` -> `(var_3 & 0x3f) as usize`,
/// `(var_6 as u32 >> 2) as usize` -> `(var_6 >> 2) as usize`, and
/// `((var_6 as u32) << 4 & 0x30) as usize` -> `((var_6 << 4) & 0x30) as usize`.
pub(crate) fn try_emit_rs_narrow_usize(
    w: &mut SourceWriter,
    expr: &AstExpr,
    ctx: &RsCtx<'_>,
    depth: usize,
) -> bool {
    if depth > MAX_DEPTH {
        return false;
    }
    match &expr.kind {
        AstExprKind::Binary {
            op: AstBinaryOp::BitAnd,
            lhs,
            rhs,
        } => {
            let (ve, mask_e, mask_lit) = if let AstExprKind::IntLit(m) = rhs.kind {
                (lhs.as_ref(), rhs.as_ref(), m)
            } else if let AstExprKind::IntLit(m) = lhs.kind {
                (rhs.as_ref(), lhs.as_ref(), m)
            } else {
                return false;
            };
            if is_rs_ptr(&mask_e.ty) || (is_rs_int(&mask_e.ty) && rs_int_bits_signed(&mask_e.ty).1)
            {
                return false;
            }
            if let Some((inn, ib)) = peel_u_zext(ve, ctx)
                && mask_lit <= gndli_ir::bit_mask(ib)
            {
                let inn_ty = AstType::uint(ib);
                w.push_str("(");
                emit_rs_prec(
                    w,
                    inn,
                    &inn_ty,
                    PrecSpec(RustPrec::BitAnd, false, true),
                    ctx,
                    depth + 1,
                );
                let _ok = write!(
                    w.buf,
                    " & {}) as usize",
                    format_rs_typed_lit(mask_lit, ib, false, true)
                );
                w.advance_cursor_to_end();
                return true;
            }
            if let AstExprKind::Binary {
                op: AstBinaryOp::Shl,
                lhs: sl,
                rhs: sr,
            } = &ve.kind
                && let AstExprKind::IntLit(k) = sr.kind
                && let Some((inn, ib)) = peel_u_zext(sl, ctx)
                && k < u128::from(ib)
                && mask_lit <= gndli_ir::bit_mask(ib)
            {
                let inn_ty = AstType::uint(ib);
                w.push_str("((");
                emit_rs_prec(
                    w,
                    inn,
                    &inn_ty,
                    PrecSpec(RustPrec::Shift, true, false),
                    ctx,
                    depth + 1,
                );
                let _ok = write!(
                    w.buf,
                    " << {k}) & {}) as usize",
                    format_rs_typed_lit(mask_lit, ib, false, true)
                );
                w.advance_cursor_to_end();
                return true;
            }
            false
        }
        AstExprKind::Binary {
            op: AstBinaryOp::Shr,
            lhs,
            rhs,
        } => {
            let AstExprKind::IntLit(k) = rhs.kind else {
                return false;
            };
            let slt = crate::print_rs_expr::shift_lhs_ty(lhs, rhs, &expr.ty, ctx);
            if rs_int_bits_signed(&slt).1 {
                return false;
            }
            if let Some((inn, ib)) = peel_u_zext(lhs, ctx)
                && k < u128::from(ib)
            {
                let inn_ty = AstType::uint(ib);
                w.push_str("(");
                emit_rs_prec(
                    w,
                    inn,
                    &inn_ty,
                    PrecSpec(RustPrec::Shift, false, false),
                    ctx,
                    depth + 1,
                );
                let _ok = write!(w.buf, " >> {k}) as usize");
                w.advance_cursor_to_end();
                return true;
            }
            false
        }
        AstExprKind::Binary {
            op: op @ (AstBinaryOp::Add | AstBinaryOp::Sub),
            lhs,
            rhs,
        } => {
            // `((x_i64 as u64) +/- k) as usize` (or implicit `i64 + u64_lit`) -> `(x_i64 +/- k) as usize`.
            let inn = match &lhs.kind {
                AstExprKind::Cast { target, expr: i }
                    if is_rs_int(target) && rs_int_bits_signed(target) == (64, false) =>
                {
                    i.as_ref()
                }
                _ => lhs.as_ref(),
            };
            if let AstExprKind::IntLit(k) = rhs.kind
                && k <= u128::from(i32::MAX as u32)
            {
                let it = ctx.effective_ty(inn);
                if is_rs_int(&it) && !is_rs_ptr(&it) && rs_int_bits_signed(&it) == (64, true) {
                    let sym = if *op == AstBinaryOp::Add { "+" } else { "-" };
                    w.push_str("(");
                    emit_rs_prec(
                        w,
                        inn,
                        &it,
                        PrecSpec(RustPrec::Add, false, false),
                        ctx,
                        depth + 1,
                    );
                    let _ok = write!(w.buf, " {sym} {k}) as usize");
                    w.advance_cursor_to_end();
                    return true;
                }
            }
            false
        }
        _ => false,
    }
}

pub(crate) use crate::print_rs_call::try_emit_rs_signed_deref_cast;
