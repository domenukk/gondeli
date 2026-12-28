// SPDX-License-Identifier: MIT OR Apache-2.0
//! Readable (`!exact_wrapping`) Rust formatting helpers shared by [`crate::print_rs`],
//! [`crate::print_rs_expr`], and [`crate::print_rs_prec`].

use core::fmt::Write as _;

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstStmt, AstStmtKind, AstType, AstUnaryOp};
use crate::ast_struct_opt::expr_struct_eq;
use crate::print_c_fmt::{is_byte_char_expr, match_byte_ptr_deref_index, prefer_hex};
use crate::print_rs::{
    RsCtx, format_rs_type, is_rs_int, is_rs_ptr, rs_int_bits_signed, rs_int_type, sanitize_rs_ident,
};
use crate::print_rs_expr::emit_rs_expr;
use crate::print_rs_prec::{RustPrec, has_top_level_as, rust_bin_prec};
use crate::source_map::SourceWriter;

/// Return `true` when `child` (inside `parent_op`) benefits from clarifying parentheses in
/// readable Rust (matching C precedence expectations for bitwise ops inside comparisons and
/// mixed bitwise operators).
pub(crate) fn rs_child_needs_clarifying_parens(parent: AstBinaryOp, child: &AstExpr) -> bool {
    let AstExprKind::Binary { op: cop, .. } = &child.kind else {
        return false;
    };
    let p_cmp = matches!(
        parent,
        AstBinaryOp::Eq
            | AstBinaryOp::Ne
            | AstBinaryOp::Lt
            | AstBinaryOp::Le
            | AstBinaryOp::Gt
            | AstBinaryOp::Ge
    );
    let c_bit = matches!(
        cop,
        AstBinaryOp::BitAnd | AstBinaryOp::BitOr | AstBinaryOp::BitXor
    );
    let p_bit = matches!(
        parent,
        AstBinaryOp::BitAnd | AstBinaryOp::BitOr | AstBinaryOp::BitXor
    );
    let c_add = matches!(cop, AstBinaryOp::Add | AstBinaryOp::Sub);
    (p_cmp && c_bit) || (p_bit && (c_bit && *cop != parent || c_add))
}

/// Format an integer literal in readable (`!exact_wrapping`) mode when its type is already fixed
/// by the surrounding expression (assignment, return, typed comparison, binary op, or call arg).
pub(crate) fn format_rs_typed_lit(val: u128, bits: u16, signed: bool, in_bitwise: bool) -> String {
    let masked = val & gndli_ir::bit_mask(bits);
    if signed {
        let sv = gndli_ir::sext_u128(masked, bits);
        if (bits == 8 && sv == i128::from(i8::MIN))
            || (bits == 16 && sv == i128::from(i16::MIN))
            || (bits == 32 && sv == i128::from(i32::MIN))
            || (bits == 64 && sv == i128::from(i64::MIN))
            || (bits == 128 && sv == i128::MIN)
        {
            return format_rs_int_lit(val, bits, signed, in_bitwise);
        }
        if bits == 32 && sv >= 0 && crate::print_c_fmt::is_ascii_fourcc(masked as u64) {
            return format!("0x{:x}", masked as u64);
        }
        return format!("{sv}");
    }
    if bits <= 64 && prefer_hex(masked as u64, in_bitwise) {
        format!("0x{:x}", masked as u64)
    } else if bits <= 64 {
        format!("{masked}")
    } else {
        format_rs_int_lit(val, bits, signed, in_bitwise)
    }
}

/// Emit `*(base.add((idx +/- delta) as usize))` (or `as *const/mut T` when `elem_ty` is wider than
/// 1 byte) for flattened byte-pointer dereferences like `*(((src - 3) + i))` in readable mode.
pub(crate) fn try_emit_rs_byte_deref(
    w: &mut SourceWriter,
    arg: &AstExpr,
    elem_ty: &AstType,
    is_write: bool,
    ctx: &RsCtx<'_>,
    depth: usize,
) -> bool {
    let Some((base, idx_e, delta)) = match_byte_ptr_deref_index(arg) else {
        return false;
    };
    let bty = ctx.effective_ty(base);
    let elem_is_u8 = matches!(
        elem_ty,
        AstType::Int {
            bits: 8,
            signed: false
        } | AstType::Unknown { bits: 8 }
    );
    if let AstType::Array { elem, .. } = &bty {
        if elem_is_u8
            && matches!(
                elem.as_ref(),
                AstType::Int {
                    bits: 8,
                    signed: false
                } | AstType::Unknown { bits: 8 }
            )
            && delta == 0
            && let AstExprKind::Var(n) = &base.kind
        {
            w.push_str(&sanitize_rs_ident(n));
            w.push_str("[");
            emit_rs_clean_usize(w, idx_e, ctx, depth + 1);
            w.push_str("]");
            return true;
        }
        return false;
    }
    let base_is_u8 = matches!(
        &bty,
        AstType::Ptr { pointee, .. }
            if matches!(
                pointee.as_ref(),
                AstType::Int {
                    bits: 8,
                    signed: false
                } | AstType::Unknown { bits: 8 }
            )
    ) || matches!(&bty, AstType::Named { name, .. } if name == "const char *" || name == "char *");
    let need_cast = !(elem_is_u8 && base_is_u8) && !is_rs_same_pointee(&bty, elem_ty);
    let base_is_const = matches!(&bty, AstType::Ptr { is_const: true, .. })
        || matches!(&bty, AstType::Named { name, .. } if name == "const char *");
    let dst_ptr = if is_write || !base_is_const {
        AstType::ptr(elem_ty.clone())
    } else {
        AstType::const_ptr(elem_ty.clone())
    };
    // Fold `*byte_ptr.add(idx << k).cast::<T>()` -> `*byte_ptr.cast::<T>().add(idx)` when
    // `sizeof(T) == 1 << k` (`k in 1..=3`), mutability matches, and `idx << k` cannot overflow.
    if need_cast
        && delta == 0
        && (!is_write || !base_is_const)
        && let Some(dst_b) = crate::print_rs_prec::rs_pointee_bytes(&dst_ptr)
        && matches!(dst_b, 2 | 4 | 8)
        && let Some(si) = crate::print_rs_prec::match_non_overflow_scaled_idx(idx_e, dst_b, ctx)
    {
        w.push_str("*");
        crate::print_rs_call::emit_rs_postfix_or_paren(w, base, ctx, depth + 1);
        crate::print_rs_prec::emit_rs_ptr_cast_suffix(w, &bty, &dst_ptr);
        w.push_str(".add(");
        emit_rs_clean_usize(w, si, ctx, depth + 1);
        w.push_str(")");
        return true;
    }
    let mut cast_suf = SourceWriter::new();
    if need_cast {
        crate::print_rs_prec::emit_rs_ptr_cast_suffix(&mut cast_suf, &bty, &dst_ptr);
    }
    let wrap_cast = need_cast && cast_suf.buf.starts_with(" as ");
    w.push_str(if wrap_cast { "*(" } else { "*" });
    crate::print_rs_call::emit_rs_postfix_or_paren(w, base, ctx, depth + 1);
    if delta < 0 && matches!(idx_e.kind, AstExprKind::IntLit(0)) {
        let _ok = write!(w.buf, ".wrapping_sub({})", -delta);
        w.advance_cursor_to_end();
    } else {
        w.push_str(".add(");
        emit_rs_shifted_usize(w, idx_e, delta, ctx, depth + 1);
        w.push_str(")");
    }
    if need_cast {
        w.push_str(&cast_suf.buf);
        if wrap_cast {
            w.push_str(")");
        }
    }
    true
}

fn is_rs_same_pointee(bty: &AstType, elem_ty: &AstType) -> bool {
    match bty {
        AstType::Ptr { pointee, .. } => format_rs_type(pointee) == format_rs_type(elem_ty),
        _ => false,
    }
}

/// Emit `(idx +/- delta) as usize` (or `idx as usize`, peeling redundant intermediate unsigned
/// casts such as `n as u64 as usize` -> `n as usize`).
pub(crate) fn emit_rs_shifted_usize(
    w: &mut SourceWriter,
    idx_e: &AstExpr,
    delta: i64,
    ctx: &RsCtx<'_>,
    depth: usize,
) {
    if delta == 0
        && let AstExprKind::IntLit(v) = idx_e.kind
        && v <= u128::from(u32::MAX)
    {
        let _ok = write!(w.buf, "{v}");
        w.advance_cursor_to_end();
        return;
    }
    if delta == 0 {
        emit_rs_clean_usize(w, idx_e, ctx, depth);
        return;
    }
    let peeled = peel_unsigned_int_widening(idx_e, ctx);
    let already_usize = crate::print_rs::is_rs_usize(&ctx.effective_ty(peeled));
    if !already_usize {
        w.push_str("(");
    }
    let mut tmp = SourceWriter::new();
    emit_rs_expr(&mut tmp, peeled, ctx, depth + 1);
    let wrap = matches!(peeled.kind, AstExprKind::Binary { op, .. } if rust_bin_prec(op) < RustPrec::Add)
        || has_top_level_as(&tmp.buf);
    if wrap {
        w.push_str("(");
        w.push_str(&tmp.buf);
        w.push_str(")");
    } else {
        w.push_str(&tmp.buf);
    }
    if delta < 0 {
        let _ok = write!(w.buf, " - {}", -delta);
    } else {
        let _ok = write!(w.buf, " + {delta}");
    }
    w.advance_cursor_to_end();
    if !already_usize {
        w.push_str(") as usize");
    }
}

/// Emit `.add(idx)` (or `.sub(k)` when proven in-bounds, `.wrapping_sub(k)` otherwise) for
/// negative signed integer literal indices (avoiding Rust `ptr::add(-1i64 as usize)` UB on `p[-1]`).
pub(crate) fn emit_rs_ptr_index_step(
    w: &mut SourceWriter,
    base: &AstExpr,
    index: &AstExpr,
    ctx: &RsCtx<'_>,
    depth: usize,
) {
    if matches!(index.kind, AstExprKind::IntLit(0)) {
        return;
    }
    if let AstExprKind::IntLit(v) = index.kind
        && matches!(index.ty, AstType::Int { signed: true, .. })
    {
        let b = index.ty.bit_width().clamp(8, 128);
        let sv = gndli_ir::sext_u128(v & gndli_ir::bit_mask(b), b);
        if sv < 0 {
            let k = sv.unsigned_abs();
            let in_bounds = matches!(&base.kind, AstExprKind::Var(n)
                if ctx.ranges.ptr_min_off.get(n).is_some_and(|&m| k <= u128::from(m)));
            let m = if in_bounds { "sub" } else { "wrapping_sub" };
            let _ok = write!(w.buf, ".{m}({k})");
            w.advance_cursor_to_end();
            return;
        }
    }
    w.push_str(".add(");
    emit_rs_clean_usize(w, index, ctx, depth);
    w.push_str(")");
}

/// Emit `off as usize`, peeling redundant intermediate widening integer casts like `n as u64`.
pub(crate) fn emit_rs_clean_usize(
    w: &mut SourceWriter,
    off: &AstExpr,
    ctx: &RsCtx<'_>,
    depth: usize,
) {
    if let AstExprKind::IntLit(v) = off.kind
        && v <= u128::from(u32::MAX)
    {
        let _ok = write!(w.buf, "{v}");
        w.advance_cursor_to_end();
        return;
    }
    if is_rs_ptr(&ctx.effective_ty(off)) && !matches!(ctx.effective_ty(off), AstType::Array { .. })
    {
        crate::print_rs_expr::emit_rs_atom(w, off, ctx, depth);
        w.push_str(" as usize");
        return;
    }
    let peeled = peel_unsigned_int_widening(off, ctx);
    if crate::print_rs::is_rs_usize(&ctx.effective_ty(peeled)) {
        crate::print_rs_prec::emit_rs_top_coerced(
            w,
            peeled,
            &crate::print_rs::rs_usize_ty(),
            ctx,
            depth + 1,
        );
        return;
    }
    if crate::print_rs_cast::try_emit_rs_narrow_usize(w, peeled, ctx, depth) {
        return;
    }
    let mut tmp = SourceWriter::new();
    emit_rs_expr(&mut tmp, peeled, ctx, depth + 1);
    let inner = tmp.buf.as_str();
    let trimmed = inner
        .strip_prefix('(')
        .and_then(|s| s.strip_suffix(')'))
        .filter(|s| crate::print_rs_expr::parens_balanced(s))
        .unwrap_or(inner);
    if has_top_level_as(trimmed)
        || matches!(
            peeled.kind,
            AstExprKind::Binary { .. } | AstExprKind::Ternary { .. }
        )
    {
        w.push_str("(");
        w.push_str(trimmed);
        w.push_str(") as usize");
    } else {
        w.push_str(trimmed);
        w.push_str(" as usize");
    }
}

/// Peel redundant unsigned-to-unsigned widening casts (e.g. `(n as u32) as u64`) when converting
/// to a wider target width `<= 64` or `usize`.
pub(crate) fn peel_unsigned_int_widening<'a>(expr: &'a AstExpr, ctx: &RsCtx<'_>) -> &'a AstExpr {
    let mut cur = expr;
    for _ in 0..4 {
        if let AstExprKind::Cast { target, expr: inn } = &cur.kind
            && is_rs_int(target)
        {
            let it = ctx.effective_ty(inn);
            if is_rs_int(&it) && !is_rs_ptr(&it) {
                let (tb, ts) = ctx.int_bits_signed(target);
                let (ib, is_) = ctx.int_bits_signed(&it);
                if !ts && !is_ && ib <= tb && tb <= 64 {
                    cur = inn;
                    continue;
                }
            }
        }
        break;
    }
    cur
}

/// Collapse `(x as u64) as usize` or `(x as u32) as u64` when emitting a coerced integer cast in
/// readable Rust mode, returning the peeled inner expression if strictly equivalent.
pub(crate) fn peel_for_rs_int_cast<'a>(
    expr: &'a AstExpr,
    expected: &AstType,
    ctx: &RsCtx<'_>,
) -> &'a AstExpr {
    if !is_rs_int(expected) {
        return expr;
    }
    let (eb, es) = if crate::print_rs::is_rs_usize(expected) {
        (ctx.usize_bits(), false)
    } else {
        rs_int_bits_signed(expected)
    };
    let mut cur = expr;
    for _ in 0..4 {
        let AstExprKind::Cast { target, expr: inn } = &cur.kind else {
            break;
        };
        if !is_rs_int(target) {
            break;
        }
        let it = ctx.effective_ty(inn);
        if it == AstType::Bool {
            cur = inn;
            break;
        }
        if !is_rs_int(&it) || matches!(inn.kind, AstExprKind::IntLit(_)) {
            break;
        }
        let (tb, ts) = if crate::print_rs::is_rs_usize(target) {
            (ctx.usize_bits(), false)
        } else {
            rs_int_bits_signed(target)
        };
        let (ib, is_) = if crate::print_rs::is_rs_usize(&it) {
            (ctx.usize_bits(), false)
        } else {
            rs_int_bits_signed(&it)
        };
        // Truncating or same-width cast `ib >= tb >= eb`, pure zero-extension chain
        // `ib <= tb <= eb`, unsigned-to-wider-signed-to-wider `u{ib} -> i{tb} -> {eb}` (`ib < tb <= eb`),
        // pure sign-extension chain `i{ib} -> i{tb} -> {eb}` (`ib <= tb <= eb`), or provably
        // non-truncating intermediate unsigned cast.
        let zext_chain = !is_ && ib <= tb && tb <= eb && (!ts || ib < tb);
        let sext_chain = is_ && ts && ib <= tb && tb <= eb;
        let range_fits = !is_
            && !ts
            && !es
            && tb < ib
            && ib <= eb
            && crate::print_rs_bounds::eval_urange_in(inn, ib, ctx, 0)
                .is_some_and(|r| r.hi <= gndli_ir::bit_mask(tb));
        if tb >= eb || zext_chain || sext_chain || range_fits {
            cur = inn;
        } else {
            break;
        }
    }
    cur
}

/// Match a C `for (T i = start; i < end | i <= end | i != end; i = i + 1)` loop suitable for
/// rendering as idiomatic Rust `for i in start..end` (or `..=end`) in readable mode.
pub(crate) fn match_rs_for_range(
    init: Option<&AstStmt>,
    cond: Option<&AstExpr>,
    step: Option<&AstStmt>,
    body: &[AstStmt],
) -> Option<(crate::ast::AstVar, AstExpr, AstExpr, bool)> {
    let AstStmtKind::VarDecl {
        var,
        init: Some(start),
    } = &init?.kind
    else {
        return None;
    };
    let AstType::Int {
        bits: vbits,
        signed: vsigned,
    } = var.ty
    else {
        return None;
    };
    if var.ty.is_ptr() || !start.is_pure() || expr_contains_global(start, 0) {
        return None;
    }
    let AstStmtKind::Assign { lhs, rhs } = &step?.kind else {
        return None;
    };
    if !matches!(&lhs.kind, AstExprKind::Var(n) if n == &var.name) {
        return None;
    }
    let AstExprKind::Binary {
        op: AstBinaryOp::Add,
        lhs: sl,
        rhs: sr,
    } = &rhs.kind
    else {
        return None;
    };
    let is_inc_one = (expr_struct_eq(sl, lhs, 0) && matches!(sr.kind, AstExprKind::IntLit(1)))
        || (expr_struct_eq(sr, lhs, 0) && matches!(sl.kind, AstExprKind::IntLit(1)));
    if !is_inc_one {
        return None;
    }
    let AstExprKind::Binary {
        op,
        lhs: cl,
        rhs: cr,
    } = &cond?.kind
    else {
        return None;
    };
    let (vb, vs) = rs_int_bits_signed(&var.ty);
    let vmask = gndli_ir::bit_mask(vbits.clamp(8, 128));
    let lit_fits = |e: &AstExpr| -> bool {
        let AstExprKind::IntLit(v) = e.kind else {
            return false;
        };
        let (eb, es) = rs_int_bits_signed(&e.ty);
        if es && vs {
            let sv = gndli_ir::sext_u128(v & gndli_ir::bit_mask(eb), eb);
            let min_s = -(i128::MAX >> (128 - vb)) - 1;
            let max_s = i128::MAX >> (128 - vb);
            (min_s..=max_s).contains(&sv)
        } else if !es && !vs {
            (v & gndli_ir::bit_mask(eb)) <= vmask
        } else if !es && vs {
            let uv = v & gndli_ir::bit_mask(eb);
            let max_s = (i128::MAX >> (128 - vb)) as u128;
            uv <= max_s
        } else {
            false
        }
    };
    let bound_compat = |e: &AstExpr| -> bool {
        if matches!(e.kind, AstExprKind::IntLit(_)) {
            e.ty == var.ty || lit_fits(e)
        } else {
            matches!(e.ty, AstType::Int { .. }) && rs_int_bits_signed(&e.ty) == (vb, vs)
        }
    };
    if !bound_compat(start) || !bound_compat(cr) {
        return None;
    }
    let inclusive = match op {
        AstBinaryOp::Lt => false,
        AstBinaryOp::Le => {
            if let AstExprKind::IntLit(v) = cr.kind {
                let (eb, es) = rs_int_bits_signed(&cr.ty);
                let ok = if vs {
                    let max_s = i128::MAX >> (128 - vb);
                    let sv = if es && eb < vb {
                        gndli_ir::sext_u128(v & gndli_ir::bit_mask(eb), eb)
                    } else {
                        gndli_ir::sext_u128(v & gndli_ir::bit_mask(vb), vb)
                    };
                    sv < max_s
                } else {
                    (v & gndli_ir::bit_mask(vb)) < gndli_ir::bit_mask(vb)
                };
                if !ok {
                    return None;
                }
                true
            } else {
                return None;
            }
        }
        AstBinaryOp::Ne => {
            // `i != end` is equivalent to `start..end` only when `start <= end` (sign-extended
            // for signed counters) or unsigned `start == 0`.
            match (&start.kind, &cr.kind) {
                (AstExprKind::IntLit(0), _) if !vsigned => false,
                (AstExprKind::IntLit(a), AstExprKind::IntLit(b)) => {
                    let ordered = if vs {
                        let sext_lit = |e: &AstExpr, raw: u128| {
                            let (eb, es) = rs_int_bits_signed(&e.ty);
                            if es && eb < vb {
                                gndli_ir::sext_u128(raw & gndli_ir::bit_mask(eb), eb)
                            } else {
                                gndli_ir::sext_u128(raw & gndli_ir::bit_mask(vb), vb)
                            }
                        };
                        sext_lit(start, *a) <= sext_lit(cr, *b)
                    } else {
                        (a & gndli_ir::bit_mask(vb)) <= (b & gndli_ir::bit_mask(vb))
                    };
                    if ordered {
                        false
                    } else {
                        return None;
                    }
                }
                _ => return None,
            }
        }
        _ => return None,
    };
    if !matches!(&cl.kind, AstExprKind::Var(n) if n == &var.name)
        || !cr.is_pure()
        || expr_contains_global(cr, 0)
    {
        return None;
    }
    let mut writes = gndli_core::new_fast_set();
    collect_assigned_or_addr(body, &mut writes, 0);
    if writes.contains(&var.name) {
        return None;
    }
    let mut end_vars = std::collections::BTreeSet::new();
    crate::ast_cleanup::collect_used_vars_expr(cr, &mut end_vars);
    if end_vars.contains(&var.name) || end_vars.iter().any(|v| writes.contains(v)) {
        return None;
    }
    Some((var.clone(), start.clone(), (**cr).clone(), inclusive))
}

fn expr_contains_global(e: &AstExpr, d: usize) -> bool {
    if d > 128 {
        return true;
    }
    match &e.kind {
        AstExprKind::Global { .. } => true,
        AstExprKind::Unary { arg, .. }
        | AstExprKind::Cast { expr: arg, .. }
        | AstExprKind::Member { base: arg, .. } => expr_contains_global(arg, d + 1),
        AstExprKind::Binary { lhs, rhs, .. }
        | AstExprKind::Index {
            base: lhs,
            index: rhs,
        } => expr_contains_global(lhs, d + 1) || expr_contains_global(rhs, d + 1),
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_contains_global(cond, d + 1)
                || expr_contains_global(then_expr, d + 1)
                || expr_contains_global(else_expr, d + 1)
        }
        AstExprKind::Call { callee, args, .. } => {
            expr_contains_global(callee, d + 1)
                || args.iter().any(|a| expr_contains_global(a, d + 1))
        }
        _ => false,
    }
}

fn collect_assigned_or_addr(
    stmts: &[AstStmt],
    out: &mut gndli_core::FastSet<String>,
    depth: usize,
) {
    if depth > 128 {
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Assign { lhs, rhs } => {
                if let AstExprKind::Var(n) = &lhs.kind {
                    out.insert(n.clone());
                }
                collect_addr_e(lhs, out, 0);
                collect_addr_e(rhs, out, 0);
            }
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => collect_addr_e(e, out, 0),
            AstStmtKind::VarDecl { init: Some(e), .. } => collect_addr_e(e, out, 0),
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_addr_e(cond, out, 0);
                collect_assigned_or_addr(then_body, out, depth + 1);
                if let Some(eb) = else_body {
                    collect_assigned_or_addr(eb, out, depth + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                collect_addr_e(cond, out, 0);
                collect_assigned_or_addr(body, out, depth + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    collect_assigned_or_addr(core::slice::from_ref(i), out, depth + 1);
                }
                if let Some(c) = cond {
                    collect_addr_e(c, out, 0);
                }
                if let Some(st) = step {
                    collect_assigned_or_addr(core::slice::from_ref(st), out, depth + 1);
                }
                collect_assigned_or_addr(body, out, depth + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    collect_assigned_or_addr(&a.body, out, depth + 1);
                }
                if let Some(d) = default {
                    collect_assigned_or_addr(d, out, depth + 1);
                }
            }
            AstStmtKind::Block(b) => collect_assigned_or_addr(b, out, depth + 1),
            _ => {}
        }
    }
}

fn collect_addr_e(e: &AstExpr, out: &mut gndli_core::FastSet<String>, d: usize) {
    if d > 128 {
        return;
    }
    match &e.kind {
        AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            arg,
        } => {
            if let AstExprKind::Var(n) = &arg.kind {
                out.insert(n.clone());
            }
            collect_addr_e(arg, out, d + 1);
        }
        AstExprKind::Unary { arg, .. }
        | AstExprKind::Cast { expr: arg, .. }
        | AstExprKind::Member { base: arg, .. } => collect_addr_e(arg, out, d + 1),
        AstExprKind::Binary { lhs, rhs, .. }
        | AstExprKind::Index {
            base: lhs,
            index: rhs,
        } => {
            collect_addr_e(lhs, out, d + 1);
            collect_addr_e(rhs, out, d + 1);
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            collect_addr_e(cond, out, d + 1);
            collect_addr_e(then_expr, out, d + 1);
            collect_addr_e(else_expr, out, d + 1);
        }
        AstExprKind::Call { callee, args, .. } => {
            collect_addr_e(callee, out, d + 1);
            for a in args {
                collect_addr_e(a, out, d + 1);
            }
        }
        _ => {}
    }
}

/// Emit `default_rs_value` without `core::ptr::` prefix in readable (`!exact_wrapping`) mode.
pub(crate) fn readable_default_rs_value(ty: &AstType) -> String {
    match ty {
        AstType::Ptr { is_const: true, .. } => "null()".to_string(),
        AstType::Ptr {
            is_const: false, ..
        } => "null_mut()".to_string(),
        AstType::Named { name, .. } if name == "const char *" => "null()".to_string(),
        AstType::Named { name, .. } if name == "char *" => "null_mut()".to_string(),
        AstType::Named { kind, .. } if kind != "enum" && kind != "rs_prim" => {
            format!("core::mem::zeroed::<{}>()", format_rs_type(ty))
        }
        _ => crate::print_rs::default_rs_value(ty),
    }
}

/// Return `true` when `expr` emits a `.wrapping_*` method call (instead of infix `+`/`-`/`*`)
/// in readable (`!exact_wrapping`) Rust mode to preserve exact unsigned wrapping semantics without
/// triggering Rust debug-mode overflow panics.
///
/// Omits `.wrapping_*` when conservative `possible_one_bits` upper bounds prove that unsigned
/// `Add` or `Mul` cannot overflow `op_ty`'s bit width (100% semantically identical in both debug
/// and release Rust).
pub(crate) fn rs_use_wrapping_bin(
    op: AstBinaryOp,
    lhs: &AstExpr,
    rhs: &AstExpr,
    op_ty: &AstType,
    is_flt: bool,
    ctx: &RsCtx<'_>,
) -> bool {
    if is_flt {
        return false;
    }
    let is_unsigned = matches!(
        op_ty,
        AstType::Int { signed: false, .. } | AstType::Unknown { .. }
    ) || crate::print_rs::is_rs_usize(op_ty);
    if !is_unsigned || !matches!(op, AstBinaryOp::Add | AstBinaryOp::Sub | AstBinaryOp::Mul) {
        return false;
    }
    !crate::print_rs_bounds::rs_bin_cannot_overflow(op, lhs, rhs, op_ty, ctx)
}

pub(crate) fn has_stale_var_ty(e: &AstExpr, ctx: &RsCtx<'_>, d: usize) -> bool {
    if d > 32 {
        return true;
    }
    if matches!(e.kind, AstExprKind::Var(_)) {
        return ctx.effective_ty(e) != e.ty;
    }
    let mut stale = false;
    crate::display_refine::for_each_child_expr(e, &mut |c| {
        if !stale && has_stale_var_ty(c, ctx, d + 1) {
            stale = true;
        }
    });
    stale
}

/// Return `true` if a readable Rust function body genuinely requires an `unsafe { ... }` block
/// (raw-pointer dereference, function call to external C symbol, mutable/extern global access,
/// `core::mem::zeroed`, or raw/indirect expression).
pub(crate) fn rs_needs_unsafe(
    stmts: &[crate::rust_goto_lower::RsStmt],
    hoisted: &[crate::ast::AstVar],
    env: &std::collections::BTreeMap<String, AstType>,
    opts: &crate::print_rs::PrintRsOptions,
) -> bool {
    use crate::rust_goto_lower::RsStmt;
    if hoisted.iter().any(
        |v| matches!(&v.ty, AstType::Named { kind, .. } if kind != "enum" && kind != "rs_prim"),
    ) {
        return true;
    }
    fn walk_e(
        e: &AstExpr,
        env: &std::collections::BTreeMap<String, AstType>,
        opts: &crate::print_rs::PrintRsOptions,
        d: usize,
    ) -> bool {
        if d > 256 {
            return true;
        }
        match &e.kind {
            AstExprKind::Unary {
                op: AstUnaryOp::Deref,
                ..
            }
            | AstExprKind::Call { .. }
            | AstExprKind::Global { .. }
            | AstExprKind::Raw(_) => {
                if let AstExprKind::Raw(s) = &e.kind
                    && opts.enum_consts.contains(s)
                {
                    return false;
                }
                true
            }
            AstExprKind::Index { base, index } => {
                let is_arr = match &base.kind {
                    AstExprKind::Var(n) => matches!(env.get(n), Some(AstType::Array { .. })),
                    _ => matches!(base.ty, AstType::Array { .. }),
                };
                !is_arr || walk_e(base, env, opts, d + 1) || walk_e(index, env, opts, d + 1)
            }
            AstExprKind::Member { base, is_arrow, .. } => {
                let is_ptr = *is_arrow
                    || match &base.kind {
                        AstExprKind::Var(n) => env.get(n).is_some_and(AstType::is_ptr),
                        _ => base.ty.is_ptr(),
                    };
                is_ptr || walk_e(base, env, opts, d + 1)
            }
            AstExprKind::Unary { arg, .. } | AstExprKind::Cast { expr: arg, .. } => {
                walk_e(arg, env, opts, d + 1)
            }
            AstExprKind::Binary { op, lhs, rhs } => {
                let is_ptr = |x: &AstExpr| {
                    let mut cur = x;
                    for _ in 0..5 {
                        if is_rs_ptr(&cur.ty) {
                            return true;
                        }
                        match &cur.kind {
                            AstExprKind::Var(n) => return env.get(n).is_some_and(is_rs_ptr),
                            AstExprKind::Cast { target, expr: inn } => {
                                if is_rs_ptr(target) {
                                    return true;
                                }
                                cur = inn;
                            }
                            _ => return false,
                        }
                    }
                    false
                };
                (matches!(op, AstBinaryOp::Add | AstBinaryOp::Sub) && (is_ptr(lhs) || is_ptr(rhs)))
                    || walk_e(lhs, env, opts, d + 1)
                    || walk_e(rhs, env, opts, d + 1)
            }
            AstExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                walk_e(cond, env, opts, d + 1)
                    || walk_e(then_expr, env, opts, d + 1)
                    || walk_e(else_expr, env, opts, d + 1)
            }
            _ => false,
        }
    }
    fn walk_s(
        stmts: &[RsStmt],
        env: &std::collections::BTreeMap<String, AstType>,
        opts: &crate::print_rs::PrintRsOptions,
        d: usize,
    ) -> bool {
        if d > 256 {
            return true;
        }
        stmts.iter().any(|s| match s {
            RsStmt::Expr(e) | RsStmt::Return(Some(e)) => walk_e(e, env, opts, 0),
            RsStmt::Assign { lhs, rhs } => walk_e(lhs, env, opts, 0) || walk_e(rhs, env, opts, 0),
            RsStmt::VarDecl { var, init } => {
                (init.is_none()
                    && matches!(&var.ty, AstType::Named { kind, .. } if kind != "enum" && kind != "rs_prim"))
                    || init.as_ref().is_some_and(|e| walk_e(e, env, opts, 0))
            }
            RsStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                walk_e(cond, env, opts, 0)
                    || walk_s(then_body, env, opts, d + 1)
                    || else_body
                        .as_deref()
                        .is_some_and(|eb| walk_s(eb, env, opts, d + 1))
            }
            RsStmt::While { cond, body } | RsStmt::DoWhile { body, cond } => {
                walk_e(cond, env, opts, 0) || walk_s(body, env, opts, d + 1)
            }
            RsStmt::ForRange {
                start, end, body, ..
            } => {
                walk_e(start, env, opts, 0)
                    || walk_e(end, env, opts, 0)
                    || walk_s(body, env, opts, d + 1)
            }
            RsStmt::Block(b)
            | RsStmt::LabeledBlock { body: b, .. }
            | RsStmt::LabeledLoop { body: b, .. } => walk_s(b, env, opts, d + 1),
            RsStmt::Switch {
                selector,
                arms,
                default,
            } => {
                walk_e(selector, env, opts, 0)
                    || arms.iter().any(|(_, b)| walk_s(b, env, opts, d + 1))
                    || default
                        .as_deref()
                        .is_some_and(|df| walk_s(df, env, opts, d + 1))
            }
            RsStmt::StateMachine { arms } => arms.iter().any(|(_, b)| walk_s(b, env, opts, d + 1)),
            _ => false,
        })
    }
    walk_s(stmts, env, opts, 0)
}

/// Peel widening integer casts (and `bool -> int` casts) before `== 0` / `!= 0` in readable Rust
/// boolean contexts.
pub(crate) fn peel_rs_bool_widening<'a>(expr: &'a AstExpr, ctx: &RsCtx<'_>) -> &'a AstExpr {
    let mut cur = expr;
    for _ in 0..4 {
        let AstExprKind::Cast { target, expr: inn } = &cur.kind else {
            break;
        };
        if !is_rs_int(target) || is_rs_ptr(target) {
            break;
        }
        let it = ctx.effective_ty(inn);
        if it == AstType::Bool {
            return inn;
        }
        if is_rs_int(&it) && !is_rs_ptr(&it) {
            let tb = ctx.int_bits_signed(target).0;
            if tb >= ctx.int_bits_signed(&it).0 {
                cur = inn;
                continue;
            }
            if let AstExprKind::Binary {
                op: AstBinaryOp::BitAnd,
                rhs,
                ..
            } = &inn.kind
                && let AstExprKind::IntLit(m) = rhs.kind
                && m <= gndli_ir::bit_mask(tb)
            {
                cur = inn;
                continue;
            }
        }
        break;
    }
    cur
}

/// Format a loop range boundary in readable Rust, adding a suffix on `start` only if needed to
/// fix a non-`i32` integer type when `end` is also an unsuffixed literal.
pub(crate) fn emit_rs_range_bound(
    w: &mut SourceWriter,
    e: &AstExpr,
    var_ty: &AstType,
    with_suffix_if_lit: bool,
    ctx: &RsCtx<'_>,
) {
    let (b, s) = ctx.int_bits_signed(var_ty);
    if let AstExprKind::IntLit(v) = e.kind {
        if with_suffix_if_lit && crate::print_rs::is_rs_usize(var_ty) {
            let _ok = write!(w.buf, "{}usize", format_rs_typed_lit(v, b, false, false));
            w.advance_cursor_to_end();
        } else if with_suffix_if_lit {
            w.push_str(&format_rs_int_lit(v, b, s, false));
        } else {
            w.push_str(&format_rs_typed_lit(v, b, s, false));
        }
        return;
    }
    if let AstExprKind::Var(n) = &e.kind
        && !ctx.meta.wrap_vars.contains(n)
    {
        let vt = ctx.effective_ty(e);
        if format_rs_type(&vt) == format_rs_type(var_ty) {
            w.push_str(&sanitize_rs_ident(n));
            return;
        }
    }
    crate::print_rs_expr::emit_rs_coerced(w, e, var_ty, ctx, 1);
}

pub(crate) fn format_rs_int_lit(val: u128, bits: u16, signed: bool, in_bitwise: bool) -> String {
    let suf = rs_int_type(bits, signed);
    let masked = val & gndli_ir::bit_mask(bits);
    if signed {
        let sv = gndli_ir::sext_u128(masked, bits);
        if bits == 8 && sv == i128::from(i8::MIN) {
            return "i8::MIN".to_string();
        }
        if bits == 16 && sv == i128::from(i16::MIN) {
            return "i16::MIN".to_string();
        }
        if bits == 32 && sv == i128::from(i32::MIN) {
            return "i32::MIN".to_string();
        }
        if bits == 64 && sv == i128::from(i64::MIN) {
            return "i64::MIN".to_string();
        }
        if bits == 128 && sv == i128::MIN {
            return "i128::MIN".to_string();
        }
        if bits == 32 && sv >= 0 && crate::print_c_fmt::is_ascii_fourcc(masked as u64) {
            return format!("0x{:x}{suf}", masked as u64);
        }
        format!("{sv}{suf}")
    } else if bits <= 64 && prefer_hex(masked as u64, in_bitwise) {
        format!("0x{:x}{suf}", masked as u64)
    } else {
        format!("{masked}{suf}")
    }
}

pub(crate) fn try_format_rs_byte_lit(val: u128, peer: &AstExpr) -> Option<String> {
    if !is_byte_char_expr(peer) {
        return None;
    }
    let b = u8::try_from(val).ok()?; // HYGIENE: non-byte stays numeric
    match b {
        0 => Some(r"b'\0'".to_string()),
        b'\n' => Some(r"b'\n'".to_string()),
        b'\r' => Some(r"b'\r'".to_string()),
        b'\t' => Some(r"b'\t'".to_string()),
        b'\\' => Some(r"b'\\'".to_string()),
        b'\'' => Some(r"b'\''".to_string()),
        0x20..=0x7e => Some(format!("b'{}'", b as char)),
        _ => None,
    }
}

pub(crate) fn format_rs_cstr(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    out.push_str("b\"");
    for &b in s.as_bytes() {
        match b {
            b'\\' => out.push_str("\\\\"),
            b'"' => out.push_str("\\\""),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            0x20..=0x7e => out.push(b as char),
            other => {
                let _ok = write!(out, "\\x{other:02x}");
            }
        }
    }
    out.push_str("\\0\".as_ptr()");
    out
}
