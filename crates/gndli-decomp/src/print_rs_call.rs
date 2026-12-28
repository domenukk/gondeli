// SPDX-License-Identifier: MIT OR Apache-2.0
//! Rust call, intrinsic, wrapping-binary, and atom emission helpers for [`crate::print_rs_expr`].

use core::fmt::Write as _;

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstType, AstUnaryOp};
use crate::print_rs::{
    MAX_EMIT_DEPTH, RsCtx, format_rs_type, is_rs_int, is_rs_ptr, rs_int_bits_signed,
    sanitize_rs_ident,
};
use crate::print_rs_expr::{
    emit_rs_coerced, emit_rs_coerced_hex, emit_rs_expr, format_rs_int_lit, parens_balanced,
    rs_shift_is_safe, rs_types_same,
};
use crate::rust_goto_lower::RsStmt;
use crate::source_map::SourceWriter;

const MAX_INLINE_MATCH_ARM_LEN: usize = 96;
const MIN_RANGE_PAT_LEN: usize = 3;

pub(crate) fn emit_rs_wrap_bin(
    w: &mut SourceWriter,
    method: &str,
    lhs: &AstExpr,
    rhs: &AstExpr,
    op_ty: &AstType,
    ctx: &RsCtx<'_>,
    depth: usize,
) {
    w.push_str("(");
    emit_rs_coerced(w, lhs, op_ty, ctx, depth + 1);
    w.push_str(")");
    w.allow_break(5);
    let _ok = write!(w.buf, ".{method}(");
    w.advance_cursor_to_end();
    emit_rs_coerced(w, rhs, op_ty, ctx, depth + 1);
    w.push_str(")");
}

pub(crate) fn emit_rs_call(
    w: &mut SourceWriter,
    callee: &AstExpr,
    args: &[AstExpr],
    ret_ty: &AstType,
    ctx: &RsCtx<'_>,
    depth: usize,
) {
    if let AstExprKind::Global { name, .. } = &callee.kind {
        // Map C bitcast & builtin intrinsics to native Rust methods.
        if let Some(a0) = args.first() {
            match name.as_str() {
                "gndli_u32_to_f32" => {
                    w.push_str("f32::from_bits(");
                    emit_rs_coerced(w, a0, &AstType::uint(32), ctx, depth);
                    w.push_str(")");
                    return;
                }
                "gndli_f32_to_u32" => {
                    w.push_str("f32::to_bits(");
                    emit_rs_coerced(w, a0, &AstType::Float { bits: 32 }, ctx, depth);
                    w.push_str(")");
                    return;
                }
                "gndli_u64_to_f64" => {
                    w.push_str("f64::from_bits(");
                    emit_rs_coerced(w, a0, &AstType::uint(64), ctx, depth);
                    w.push_str(")");
                    return;
                }
                "gndli_f64_to_u64" => {
                    w.push_str("f64::to_bits(");
                    emit_rs_coerced(w, a0, &AstType::Float { bits: 64 }, ctx, depth);
                    w.push_str(")");
                    return;
                }
                "__builtin_bswap16" | "__builtin_bswap32" | "__builtin_bswap64" => {
                    let b = if name.ends_with("16") {
                        16
                    } else if name.ends_with("32") {
                        32
                    } else {
                        64
                    };
                    w.push_str("(");
                    emit_rs_coerced(w, a0, &AstType::uint(b), ctx, depth);
                    w.push_str(").swap_bytes()");
                    return;
                }
                "__builtin_popcount" | "__builtin_popcountll" => {
                    let b = if name.ends_with("ll") { 64 } else { 32 };
                    w.push_str("(");
                    emit_rs_coerced(w, a0, &AstType::uint(b), ctx, depth);
                    w.push_str(").count_ones()");
                    return;
                }
                "__builtin_clz" | "__builtin_clzll" => {
                    let b = if name.ends_with("ll") { 64 } else { 32 };
                    w.push_str("((");
                    emit_rs_coerced(w, a0, &AstType::uint(b), ctx, depth);
                    w.push_str(").leading_zeros() as i32)");
                    return;
                }
                "__builtin_fabs" | "__builtin_sqrt" | "__builtin_ceil" | "__builtin_floor"
                | "__builtin_round" => {
                    let m = name.trim_start_matches("__builtin_");
                    let rm = if m == "fabs" { "abs" } else { m };
                    w.push_str("(");
                    emit_rs_coerced(w, a0, &AstType::Float { bits: 64 }, ctx, depth);
                    let _ok = write!(w.buf, ").{rm}()");
                    w.advance_cursor_to_end();
                    return;
                }
                _ => {}
            }
        }
        w.push_str(&sanitize_rs_ident(name));
        w.push_str("(");
        let sig = ctx.opts.fn_sigs.get(name);
        let (fi_opt, hex_mask) = crate::print_rs_prec::rs_call_hex_arg_mask(name, args);
        for (i, a) in args.iter().enumerate() {
            if i > 0 {
                w.push_str(", ");
                w.allow_break(1);
            }
            let is_hex = fi_opt
                .is_some_and(|fi| i > fi && i - fi - 1 < 64 && (hex_mask >> (i - fi - 1)) & 1 != 0);
            if let Some((_, ptys, variadic)) = sig {
                if let Some(pty) = ptys.get(i) {
                    if !ctx.opts.exact_wrapping && !is_hex {
                        emit_rs_call_arg_coerced(w, a, pty, ctx, depth);
                    } else {
                        emit_rs_coerced_hex(w, a, pty, ctx, is_hex, depth);
                    }
                } else if *variadic
                    && is_hex
                    && !ctx.opts.exact_wrapping
                    && matches!(a.kind, AstExprKind::IntLit(_))
                {
                    emit_rs_coerced_hex(w, a, &ctx.effective_ty(a), ctx, true, depth);
                } else if *variadic {
                    emit_rs_variadic_arg(w, a, ctx, depth);
                } else {
                    emit_rs_expr(w, a, ctx, depth);
                }
            } else if !ctx.opts.exact_wrapping {
                crate::print_rs_prec::emit_rs_top_coerced(w, a, &ctx.effective_ty(a), ctx, depth);
            } else {
                emit_rs_expr(w, a, ctx, depth);
            }
        }
        w.push_str(")");
    } else if !ctx.opts.exact_wrapping && matches!(callee.kind, AstExprKind::Member { .. }) {
        crate::print_rs_prec::emit_rs_member_call(w, callee, args, ctx, depth);
    } else {
        crate::print_rs_prec::emit_rs_indirect_call(w, callee, args, ret_ty, ctx, depth);
    }
}

fn emit_rs_variadic_arg(w: &mut SourceWriter, a: &AstExpr, ctx: &RsCtx<'_>, depth: usize) {
    let ty = ctx.effective_ty(a);
    match ty {
        AstType::Bool => emit_rs_coerced(w, a, &AstType::sint(32), ctx, depth),
        AstType::Int { bits, signed } if bits < 32 => {
            emit_rs_coerced(w, a, &AstType::Int { bits: 32, signed }, ctx, depth);
        }
        AstType::Unknown { bits } if bits < 32 => {
            emit_rs_coerced(w, a, &AstType::uint(32), ctx, depth);
        }
        AstType::Float { bits } if bits <= 32 => {
            emit_rs_coerced(w, a, &AstType::Float { bits: 64 }, ctx, depth);
        }
        _ => emit_rs_expr(w, a, ctx, depth),
    }
}

pub(crate) fn emit_rs_atom(w: &mut SourceWriter, expr: &AstExpr, ctx: &RsCtx<'_>, depth: usize) {
    let simple = matches!(
        expr.kind,
        AstExprKind::BoolLit(_)
            | AstExprKind::Var(_)
            | AstExprKind::Global { .. }
            | AstExprKind::StrLit(_)
    ) || (!ctx.opts.exact_wrapping
        && (matches!(
            expr.kind,
            AstExprKind::Call { .. } | AstExprKind::Member { .. }
        ) || matches!(&expr.kind, AstExprKind::Index { base, .. } if matches!(ctx.effective_ty(base), AstType::Array { .. }))
            || matches!(
                &expr.kind,
                AstExprKind::Unary {
                    op: crate::ast::AstUnaryOp::AddrOf,
                    arg,
                } if matches!(
                    &arg.kind,
                    AstExprKind::Index { base, index }
                        if matches!(ctx.effective_ty(base), AstType::Array { len, .. } if matches!(index.kind, AstExprKind::IntLit(k) if k >= u128::from(len)))
                )
            )));
    if simple && !matches!(ctx.effective_ty(expr), AstType::Array { .. }) {
        emit_rs_expr(w, expr, ctx, depth);
    } else if !ctx.opts.exact_wrapping {
        crate::print_rs_prec::emit_rs_paren_once(w, expr, ctx, depth);
    } else {
        w.push_str("(");
        emit_rs_expr(w, expr, ctx, depth);
        w.push_str(")");
    }
}

fn norm_raw_ptr(ty: &AstType) -> Option<(AstType, bool)> {
    match ty {
        AstType::Ptr { pointee, is_const } => Some(((**pointee).clone(), *is_const)),
        AstType::Named { name, .. } if name == "const char *" => Some((AstType::uint(8), true)),
        AstType::Named { name, .. } if name == "char *" => Some((AstType::uint(8), false)),
        _ => None,
    }
}

/// Emit a readable-mode call argument at a known parameter-type coercion site, taking advantage
/// of Rust's implicit `*mut T -> *const T` coercion, `arr.as_ptr()`, and inferred `.cast()`.
fn emit_rs_call_arg_coerced(
    w: &mut SourceWriter,
    arg: &AstExpr,
    pty: &AstType,
    ctx: &RsCtx<'_>,
    depth: usize,
) {
    if let Some((dp, dc)) = norm_raw_ptr(pty) {
        let mut cur = arg;
        for _ in 0..4 {
            if let AstExprKind::Cast { target, expr: inn } = &cur.kind
                && is_rs_ptr(target)
                && is_rs_ptr(&ctx.effective_ty(inn))
            {
                cur = inn;
            } else {
                break;
            }
        }
        if is_rs_null_ptr_expr(cur, 0, false) {
            w.push_str(&crate::print_rs_readable::readable_default_rs_value(pty));
            return;
        }
        let at = ctx.effective_ty(cur);
        if let AstType::Array { elem, .. } = &at
            && let AstExprKind::Var(n) = &cur.kind
        {
            w.push_str(&sanitize_rs_ident(n));
            w.push_str(if dc { ".as_ptr()" } else { ".as_mut_ptr()" });
            if !rs_types_same(elem, &dp) {
                w.push_str(".cast()");
            }
            return;
        }
        if let Some((sp, sc)) = norm_raw_ptr(&at) {
            let same_pt = rs_types_same(&sp, &dp);
            if same_pt && (sc == dc || (!sc && dc)) {
                let dst = if matches!(cur.kind, AstExprKind::StrLit(_)) {
                    pty
                } else {
                    &at
                };
                crate::print_rs_prec::emit_rs_top_coerced(w, cur, dst, ctx, depth);
                return;
            }
            if !same_pt && (sc == dc || (!sc && dc)) {
                emit_rs_postfix_or_paren(w, cur, ctx, depth + 1);
                w.push_str(".cast()");
                return;
            }
        }
    }
    crate::print_rs_prec::emit_rs_top_coerced(w, arg, pty, ctx, depth);
}

/// Return `true` when rendered Rust expression `s` is strictly a primary/postfix expression
/// (identifier, call, index, field, method chain, or parenthesized group) that binds tighter than
/// unary `*` and `.method()` without needing extra surrounding parentheses.
pub(crate) fn is_rs_postfix_str(s: &str) -> bool {
    let bs = s.as_bytes();
    if bs.is_empty() {
        return false;
    }
    if matches!(bs[0], b'&' | b'*' | b'-' | b'!' | b'|' | b'{') {
        return false;
    }
    let mut paren = 0u32;
    let mut angle = 0u32;
    let mut i = 0usize;
    while i < bs.len() {
        let b = bs[i];
        match b {
            b'(' | b'[' | b'{' => paren += 1,
            b')' | b']' | b'}' => {
                if paren == 0 {
                    return false;
                }
                paren -= 1;
            }
            b':' if paren == 0 && bs.get(i..i + 3) == Some(b"::<") => {
                angle += 1;
                i += 2;
            }
            b'<' if paren == 0 && angle > 0 => angle += 1,
            b'>' if paren == 0 && angle > 0 => angle -= 1,
            b'.' if paren == 0 && angle == 0 && bs.get(i + 1) == Some(&b'.') => {
                return false;
            }
            _ if paren == 0 && angle == 0 => {
                let ok = b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b':');
                if !ok {
                    return false;
                }
            }
            _ => {}
        }
        i += 1;
    }
    paren == 0 && angle == 0
}

/// Emit `expr` without wrapping parentheses in readable mode when it renders as a postfix/primary
/// expression (e.g. `p.cast::<u32>()`, `arr.as_mut_ptr().add(8)`), otherwise wrap once in `(...)`.
pub(crate) fn emit_rs_postfix_or_paren(
    w: &mut SourceWriter,
    expr: &AstExpr,
    ctx: &RsCtx<'_>,
    depth: usize,
) {
    let mut tmp = SourceWriter::new();
    tmp.enable_wrap(w.wrap_soft, w.wrap_hard);
    emit_rs_expr(&mut tmp, expr, ctx, depth);
    emit_postfix_buf(w, &tmp);
}

/// Emit an already-rendered expression buffer without outer parens iff it is postfix/primary.
pub(crate) fn emit_postfix_buf(w: &mut SourceWriter, tmp: &SourceWriter) {
    let mut cur = tmp.buf.as_str();
    let mut trimmed = 0usize;
    while cur.len() >= 2
        && cur.as_bytes()[0] == b'('
        && cur.as_bytes()[cur.len() - 1] == b')'
        && crate::print_rs_expr::parens_balanced(&cur[1..cur.len() - 1])
    {
        cur = &cur[1..cur.len() - 1];
        trimmed += 1;
    }
    let need_paren = !is_rs_postfix_str(cur);
    if need_paren {
        w.push_str("(");
    }
    let base_off = w.buf.len();
    w.push_str(cur);
    w.import_breaks_from(tmp, trimmed, cur.len(), base_off);
    if need_paren {
        w.push_str(")");
    }
}

/// Emit a readable-mode `if cond { then } else { else }` with both branches coerced directly to
/// `expected` (avoiding spurious literal suffixes like `0i32`).
pub(crate) fn emit_rs_ternary_coerced(
    w: &mut SourceWriter,
    cond: &AstExpr,
    then_expr: &AstExpr,
    else_expr: &AstExpr,
    expected: &AstType,
    ctx: &RsCtx<'_>,
    depth: usize,
) {
    if depth > MAX_EMIT_DEPTH {
        w.push_str(&crate::print_rs::default_rs_value(expected));
        return;
    }
    if crate::print_rs_idioms::try_emit_rs_min_max(
        w, cond, then_expr, else_expr, expected, ctx, depth,
    ) {
        return;
    }
    w.push_str("if ");
    let mut ctmp = SourceWriter::new();
    emit_rs_bool(&mut ctmp, cond, ctx, depth + 1);
    let cs = ctmp.buf.as_str();
    if cs.len() >= 2
        && cs.as_bytes()[0] == b'('
        && cs.as_bytes()[cs.len() - 1] == b')'
        && parens_balanced(&cs[1..cs.len() - 1])
    {
        w.push_str(&cs[1..cs.len() - 1]);
    } else {
        w.push_str(cs);
    }
    w.push_str(" { ");
    crate::print_rs_prec::emit_rs_top_coerced(w, then_expr, expected, ctx, depth + 1);
    w.push_str(" } else { ");
    crate::print_rs_prec::emit_rs_top_coerced(w, else_expr, expected, ctx, depth + 1);
    w.push_str(" }");
}

/// Emit a readable-mode pointer dereference read `*arg`, dropping unnecessary `.cast_mut()` /
/// `*mut` casts when reading from a `*const` pointer and omitting redundant `*(...)` parens.
pub(crate) fn emit_rs_readable_deref_read(
    w: &mut SourceWriter,
    arg: &AstExpr,
    ctx: &RsCtx<'_>,
    depth: usize,
) {
    if let AstExprKind::Cast { target, expr: inn } = &arg.kind
        && let Some((tp, false)) = norm_raw_ptr(target)
        && let Some((ip, true)) = norm_raw_ptr(&ctx.effective_ty(inn))
    {
        if rs_types_same(&tp, &ip) {
            w.push_str("*");
            emit_rs_postfix_or_paren(w, inn, ctx, depth + 1);
            return;
        }
        let const_dst = AstType::const_ptr(tp);
        let mut tmp = SourceWriter::new();
        tmp.enable_wrap(w.wrap_soft, w.wrap_hard);
        emit_rs_coerced(&mut tmp, inn, &const_dst, ctx, depth + 1);
        w.push_str("*");
        emit_postfix_buf(w, &tmp);
        return;
    }
    w.push_str("*");
    emit_rs_postfix_or_paren(w, arg, ctx, depth + 1);
}

/// Simplify same-width opposite-signedness dereference stores in readable mode:
/// - `*p.cast::<u32>() = 0xffffffff` (`p: *mut i32`) -> `*p = -1`
/// - `*p.cast::<i8>() = *q.cast::<i8>()` (`p: *mut u8, q: *const/*mut u8`) -> `*p = *q`
/// - `*p.cast::<u32>() = x as u32` (`p: *mut i32, x: i32`) -> `*p = x`
pub(crate) fn try_emit_rs_same_width_deref_assign(
    w: &mut SourceWriter,
    lhs: &AstExpr,
    rhs: &AstExpr,
    ctx: &RsCtx<'_>,
) -> bool {
    let AstExprKind::Unary {
        op: AstUnaryOp::Deref,
        arg: larg,
    } = &lhs.kind
    else {
        return false;
    };
    let AstExprKind::Cast {
        target: ltarget,
        expr: lp,
    } = &larg.kind
    else {
        return false;
    };
    let Some((lt_elem, false)) = norm_raw_ptr(ltarget) else {
        return false;
    };
    let lp_direct = norm_raw_ptr(&ctx.effective_ty(lp));
    let lp_arith_elem = if lp_direct.is_none()
        && let AstExprKind::Binary {
            op: AstBinaryOp::Add | AstBinaryOp::Sub,
            lhs: bl,
            rhs: br,
        } = &lp.kind
        && let Some(bp) = crate::print_rs_prec::peel_to_rs_ptr(bl, ctx)
        && crate::print_rs_prec::peel_to_rs_ptr(br, ctx).is_none()
    {
        norm_raw_ptr(&ctx.effective_ty(bp))
    } else {
        None
    };
    let Some((lp_elem, false)) = lp_direct.or(lp_arith_elem) else {
        return false;
    };
    let emit_lp = |w: &mut SourceWriter| -> bool {
        let dst_p = AstType::ptr(lp_elem.clone());
        let mut tmp = SourceWriter::new();
        tmp.enable_wrap(w.wrap_soft, w.wrap_hard);
        if norm_raw_ptr(&ctx.effective_ty(lp)).is_some() {
            emit_rs_expr(&mut tmp, lp, ctx, 1);
        } else if !crate::print_rs_prec::try_emit_rs_ptr_arith(&mut tmp, lp, &dst_p, ctx, 1) {
            return false;
        }
        w.push_str("*");
        emit_postfix_buf(w, &tmp);
        true
    };
    if !is_rs_int(&lt_elem)
        || !is_rs_int(&lp_elem)
        || crate::print_rs::is_rs_usize(&lt_elem)
        || crate::print_rs::is_rs_usize(&lp_elem)
    {
        return false;
    }
    let (tb, ts) = rs_int_bits_signed(&lt_elem);
    let (pb, ps) = rs_int_bits_signed(&lp_elem);
    if tb != pb || ts == ps {
        return false;
    }
    if matches!(rhs.kind, AstExprKind::IntLit(_)) {
        if !emit_lp(w) {
            return false;
        }
        w.push_str(" = ");
        crate::print_rs_prec::emit_rs_top_coerced(w, rhs, &lp_elem, ctx, 1);
        w.push_str(";\n");
        return true;
    }
    if let AstExprKind::Unary {
        op: AstUnaryOp::Deref,
        arg: rarg,
    } = &rhs.kind
        && let AstExprKind::Cast {
            target: rtarget,
            expr: rp,
        } = &rarg.kind
        && let (Some((rt_elem, _)), Some((rp_elem, _))) =
            (norm_raw_ptr(rtarget), norm_raw_ptr(&ctx.effective_ty(rp)))
        && rs_types_same(&rt_elem, &lt_elem)
        && rs_types_same(&rp_elem, &lp_elem)
    {
        if !emit_lp(w) {
            return false;
        }
        w.push_str(" = *");
        emit_rs_postfix_or_paren(w, rp, ctx, 1);
        w.push_str(";\n");
        return true;
    }
    let r_inn = match &rhs.kind {
        AstExprKind::Cast { target, expr: inn } if rs_types_same(target, &lt_elem) => inn.as_ref(),
        _ => rhs,
    };
    if rs_types_same(&ctx.effective_ty(r_inn), &lp_elem) {
        if !emit_lp(w) {
            return false;
        }
        w.push_str(" = ");
        crate::print_rs_prec::emit_rs_top_coerced(w, r_inn, &lp_elem, ctx, 1);
        w.push_str(";\n");
        return true;
    }
    false
}

/// Matched compound-assignment operator in Rust (`+=`, `^=`, `<<=`, etc.).
pub(crate) enum RsCompound<'a> {
    Bin {
        sym: &'static str,
        rhs: &'a AstExpr,
        in_bit: bool,
        is_shift: bool,
    },
    Mask(u128),
}

/// Match `x = x op y` (or `x = (x as uK) as uW` roundtrip mask) for compound assignment emission.
pub(crate) fn match_rs_compound<'a>(
    lhs: &AstExpr,
    rhs: &'a AstExpr,
    lty: &AstType,
    ctx: &RsCtx<'_>,
) -> Option<RsCompound<'a>> {
    let exact_wrapping = ctx.opts.exact_wrapping;
    if !exact_wrapping
        && let AstExprKind::Cast { target, expr: inn } = &rhs.kind
        && is_rs_int(target)
        && !is_rs_ptr(target)
    {
        let (eb, es) = ctx.int_bits_signed(lty);
        let (tb, ts) = ctx.int_bits_signed(target);
        let usize_ok = !crate::print_rs::is_rs_usize(target) || ctx.opts.ptr_bits == 64;
        if usize_ok && !es && !ts && matches!(tb, 8 | 16 | 32) && eb > tb && eb <= 64 {
            if crate::ast_struct_opt::expr_struct_eq(inn, lhs, 0) {
                return Some(RsCompound::Mask(gndli_ir::bit_mask(tb)));
            }
        } else if rs_types_same(target, lty)
            && let AstExprKind::Cast {
                target: it,
                expr: inner2,
            } = &inn.kind
            && is_rs_int(it)
            && !is_rs_ptr(it)
            && (!crate::print_rs::is_rs_usize(it) || ctx.opts.ptr_bits == 64)
        {
            let (ib, is_) = ctx.int_bits_signed(it);
            if !es
                && !is_
                && matches!(ib, 8 | 16 | 32)
                && eb > ib
                && eb <= 64
                && crate::ast_struct_opt::expr_struct_eq(inner2, lhs, 0)
            {
                return Some(RsCompound::Mask(gndli_ir::bit_mask(ib)));
            }
        }
    }
    let AstExprKind::Binary {
        op,
        lhs: rl,
        rhs: rr,
    } = &rhs.kind
    else {
        return None;
    };
    if !exact_wrapping
        && matches!(op, AstBinaryOp::Shl | AstBinaryOp::Shr)
        && crate::ast_struct_opt::expr_struct_eq(rl, lhs, 0)
        && rs_types_same(
            &crate::print_rs_expr::shift_lhs_ty(rl, rr, &rhs.ty, ctx),
            lty,
        )
        && rs_shift_is_safe(rl, rr, &rhs.ty, ctx)
    {
        let sym = if *op == AstBinaryOp::Shl {
            "<<="
        } else {
            ">>="
        };
        return Some(RsCompound::Bin {
            sym,
            rhs: rr.as_ref(),
            in_bit: false,
            is_shift: true,
        });
    }
    let is_signed = matches!(lty, AstType::Int { signed: true, .. });
    let is_unsigned_safe = !exact_wrapping
        && !is_signed
        && matches!(op, AstBinaryOp::Add | AstBinaryOp::Sub | AstBinaryOp::Mul)
        && lhs.ty == *lty
        && crate::print_rs_bounds::rs_bin_cannot_overflow(*op, rl, rr, lty, ctx);
    let allow_arith = (!exact_wrapping && is_signed) || is_unsigned_safe;
    let (sym, comm, in_bit) = match op {
        AstBinaryOp::BitXor => ("^=", true, true),
        AstBinaryOp::BitAnd => ("&=", true, true),
        AstBinaryOp::BitOr => ("|=", true, true),
        AstBinaryOp::Add if allow_arith => ("+=", true, false),
        AstBinaryOp::Sub if allow_arith => ("-=", false, false),
        AstBinaryOp::Mul if allow_arith => ("*=", true, false),
        _ => return None,
    };
    if crate::ast_struct_opt::expr_struct_eq(rl, lhs, 0) {
        Some(RsCompound::Bin {
            sym,
            rhs: rr.as_ref(),
            in_bit,
            is_shift: false,
        })
    } else if comm && crate::ast_struct_opt::expr_struct_eq(rr, lhs, 0) {
        Some(RsCompound::Bin {
            sym,
            rhs: rl.as_ref(),
            in_bit,
            is_shift: false,
        })
    } else {
        None
    }
}

/// Emit a matched compound assignment `lhs <op>= rhs;\n`.
pub(crate) fn emit_rs_compound(
    w: &mut SourceWriter,
    lhs: &AstExpr,
    lty: &AstType,
    cmp: RsCompound<'_>,
    ctx: &RsCtx<'_>,
) {
    emit_rs_lvalue(w, lhs, ctx, 0);
    match cmp {
        RsCompound::Mask(mask) => {
            let _ok = writeln!(w.buf, " &= 0x{mask:x};");
            w.advance_cursor_to_end();
        }
        RsCompound::Bin {
            sym,
            rhs,
            in_bit,
            is_shift,
        } => {
            w.push_str(" ");
            w.push_str(sym);
            w.push_str(" ");
            if is_shift {
                emit_rs_coerced(w, rhs, &AstType::uint(32), ctx, 0);
            } else if in_bit {
                emit_rs_coerced_hex(w, rhs, lty, ctx, true, 0);
            } else {
                crate::print_rs_prec::emit_rs_top_coerced(w, rhs, lty, ctx, 0);
            }
            w.push_str(";\n");
        }
    }
}

/// Format deduplicated `match` arm patterns, collapsing runs of `>= 3` consecutive values into
/// inclusive Rust range patterns `a..=b` in readable mode.
pub(crate) fn format_rs_match_pats(
    vals: &[u128],
    seen: &mut std::collections::BTreeSet<u128>,
    mbits: u16,
    msigned: bool,
    exact_wrapping: bool,
) -> Vec<String> {
    let mask = gndli_ir::bit_mask(mbits);
    let mut uniq = Vec::new();
    for &v in vals {
        let masked = v & mask;
        if seen.insert(masked) {
            uniq.push(masked);
        }
    }
    if exact_wrapping || uniq.len() < MIN_RANGE_PAT_LEN || mbits > 64 {
        return uniq
            .into_iter()
            .map(|m| {
                if exact_wrapping {
                    format_rs_int_lit(m, mbits, msigned, false)
                } else {
                    crate::print_rs_readable::format_rs_typed_lit(m, mbits, msigned, false)
                }
            })
            .collect();
    }
    let key = |m: u128| -> i128 {
        if msigned {
            gndli_ir::sext_u128(m, mbits)
        } else {
            m as i128
        }
    };
    uniq.sort_by_key(|&m| key(m));
    let mut pats = Vec::new();
    let mut i = 0usize;
    while i < uniq.len() {
        let mut j = i;
        while j + 1 < uniq.len() && key(uniq[j]).checked_add(1) == Some(key(uniq[j + 1])) {
            j += 1;
        }
        if j - i + 1 >= MIN_RANGE_PAT_LEN {
            let lo = crate::print_rs_readable::format_rs_typed_lit(uniq[i], mbits, msigned, false);
            let hi = crate::print_rs_readable::format_rs_typed_lit(uniq[j], mbits, msigned, false);
            pats.push(format!("{lo}..={hi}"));
        } else {
            for &m in &uniq[i..=j] {
                pats.push(crate::print_rs_readable::format_rs_typed_lit(
                    m, mbits, msigned, false,
                ));
            }
        }
        i = j + 1;
    }
    pats
}

/// Try rendering a single-statement `match` arm inline as ` => <stmt>,\n` in readable mode.
/// Only accepts statements whose Rust expression type is `()` or `!` so all arms unify to `()`.
pub(crate) fn try_emit_inline_match_arm(
    w: &mut SourceWriter,
    body: &[RsStmt],
    ctx: &RsCtx<'_>,
) -> bool {
    if ctx.opts.exact_wrapping {
        return false;
    }
    if body.is_empty() {
        w.push_str(" => {}\n");
        return true;
    }
    if body.len() != 1 {
        return false;
    }
    let ok = match &body[0] {
        RsStmt::Assign { .. } | RsStmt::Break(_) | RsStmt::Continue(_) | RsStmt::Return(_) => true,
        RsStmt::Expr(e) => ctx.effective_ty(e) == AstType::Void,
        _ => false,
    };
    if !ok {
        return false;
    }
    let mut tmp = SourceWriter::new();
    crate::print_rs::emit_rs_stmt_pub(&mut tmp, &body[0], 0, ctx, 0);
    let trimmed = tmp.buf.trim();
    if trimmed.contains('\n') || trimmed.len() > MAX_INLINE_MATCH_ARM_LEN {
        return false;
    }
    let Some(no_semi) = trimmed.strip_suffix(';') else {
        return false;
    };
    w.push_str(" => ");
    w.push_str(no_semi);
    w.push_str(",\n");
    true
}

/// Return `true` when `expr` peels through pointer/integer casts to a literal zero (`null`).
/// Returns `on_limit` when cast nesting exceeds 16 so callers fail closed in either direction.
pub(crate) fn is_rs_null_ptr_expr(expr: &AstExpr, depth: usize, on_limit: bool) -> bool {
    if depth > 16 {
        return on_limit;
    }
    match &expr.kind {
        AstExprKind::IntLit(0) => true,
        AstExprKind::Cast { expr: inn, .. } => is_rs_null_ptr_expr(inn, depth + 1, on_limit),
        _ => false,
    }
}

/// Return `true` when a readable non-pointer `let` initializer may emit an unsuffixed `{integer}`
/// literal (so an explicit `: T` annotation is required to avoid defaulting to `i32`).
pub(crate) fn rs_is_untyped_int_init(expr: &AstExpr, depth: usize) -> bool {
    if depth > 16 {
        return true;
    }
    match &expr.kind {
        AstExprKind::IntLit(_) => true,
        AstExprKind::Cast { target, expr: inn } if is_rs_int(target) && !is_rs_ptr(target) => {
            rs_is_untyped_int_init(inn, depth + 1)
        }
        AstExprKind::Ternary {
            then_expr,
            else_expr,
            ..
        } => {
            rs_is_untyped_int_init(then_expr, depth + 1)
                && rs_is_untyped_int_init(else_expr, depth + 1)
        }
        _ => false,
    }
}

/// Return `true` when `expr` (already coerced to `var_ty` where `is_rs_ptr(var_ty)`) produces an
/// unambiguous Rust pointer type without needing an explicit `: *mut T` annotation on `let`.
pub(crate) fn rs_ptr_init_has_explicit_ty(
    expr: &AstExpr,
    var_ty: &AstType,
    ctx: &RsCtx<'_>,
) -> bool {
    rs_ptr_init_has_explicit_ty_rec(expr, var_ty, ctx, 0)
}

fn rs_ptr_init_has_explicit_ty_rec(
    expr: &AstExpr,
    var_ty: &AstType,
    ctx: &RsCtx<'_>,
    depth: usize,
) -> bool {
    if depth > 16 || is_rs_null_ptr_expr(expr, 0, true) {
        return false;
    }
    match &expr.kind {
        AstExprKind::IntLit(0) | AstExprKind::Raw(_) => false,
        AstExprKind::Call { .. } => {
            let et = ctx.effective_ty(expr);
            is_rs_ptr(&et) && format_rs_type(&et) != format_rs_type(var_ty)
        }
        AstExprKind::Ternary {
            then_expr,
            else_expr,
            ..
        } => {
            rs_ptr_init_has_explicit_ty_rec(then_expr, var_ty, ctx, depth + 1)
                || rs_ptr_init_has_explicit_ty_rec(else_expr, var_ty, ctx, depth + 1)
        }
        AstExprKind::Cast { .. } => {
            let et = ctx.effective_ty(expr);
            format_rs_type(&et) == format_rs_type(var_ty) || is_rs_ptr(&et) || is_rs_int(&et)
        }
        _ => {
            let et = ctx.effective_ty(expr);
            if format_rs_type(&et) == format_rs_type(var_ty) {
                return true;
            }
            is_rs_ptr(&et) || is_rs_int(&et)
        }
    }
}

pub(crate) fn emit_rs_bool(w: &mut SourceWriter, expr: &AstExpr, ctx: &RsCtx<'_>, depth: usize) {
    if depth > MAX_EMIT_DEPTH {
        w.push_str("false");
        return;
    }
    match &expr.kind {
        AstExprKind::BoolLit(b) => w.push_str(if *b { "true" } else { "false" }),
        AstExprKind::IntLit(v) => w.push_str(if *v != 0 { "true" } else { "false" }),
        AstExprKind::Binary { op, .. } if op.is_boolean() => {
            if !ctx.opts.exact_wrapping && depth == 0 {
                let mut tmp = SourceWriter::new();
                emit_rs_expr(&mut tmp, expr, ctx, depth + 1);
                let s = tmp.buf;
                if s.len() >= 2
                    && s.as_bytes()[0] == b'('
                    && s.as_bytes()[s.len() - 1] == b')'
                    && parens_balanced(&s[1..s.len() - 1])
                {
                    w.push_str(&s[1..s.len() - 1]);
                } else {
                    w.push_str(&s);
                }
            } else {
                emit_rs_expr(w, expr, ctx, depth + 1);
            }
        }
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            arg,
        } => {
            let arg = if ctx.opts.exact_wrapping {
                arg.as_ref()
            } else {
                crate::print_rs_readable::peel_rs_bool_widening(arg, ctx)
            };
            let at = ctx.effective_ty(arg);
            if at == AstType::Bool {
                w.push_str("!");
                emit_rs_atom(w, arg, ctx, depth + 1);
            } else if is_rs_ptr(&at) {
                emit_rs_atom(w, arg, ctx, depth + 1);
                w.push_str(".is_null()");
            } else if matches!(at, AstType::Float { .. }) {
                let wrap = ctx.opts.exact_wrapping || depth > 0;
                if wrap {
                    w.push_str("(");
                }
                emit_rs_expr(w, arg, ctx, depth + 1);
                w.push_str(" == 0.0");
                if wrap {
                    w.push_str(")");
                }
            } else {
                let wrap = ctx.opts.exact_wrapping
                    || (depth > 0
                        && !matches!(
                            arg.kind,
                            AstExprKind::Var(_)
                                | AstExprKind::Global { .. }
                                | AstExprKind::Member { .. }
                                | AstExprKind::Index { .. }
                                | AstExprKind::Call { .. }
                                | AstExprKind::Unary {
                                    op: AstUnaryOp::Deref,
                                    ..
                                }
                        ));
                if wrap {
                    w.push_str("(");
                }
                crate::print_rs_w12::emit_rs_bool_lhs(w, arg, ctx, depth + 1);
                w.push_str(" == 0");
                if wrap {
                    w.push_str(")");
                }
            }
        }
        _ => {
            let ty = ctx.effective_ty(expr);
            if ty == AstType::Bool {
                emit_rs_expr(w, expr, ctx, depth + 1);
            } else if is_rs_ptr(&ty) {
                w.push_str("!");
                emit_rs_atom(w, expr, ctx, depth + 1);
                w.push_str(".is_null()");
            } else if matches!(ty, AstType::Float { .. }) {
                let wrap = ctx.opts.exact_wrapping || depth > 0;
                if wrap {
                    w.push_str("(");
                }
                emit_rs_expr(w, expr, ctx, depth + 1);
                w.push_str(" != 0.0");
                if wrap {
                    w.push_str(")");
                }
            } else {
                let inner = if ctx.opts.exact_wrapping {
                    expr
                } else {
                    crate::print_rs_readable::peel_rs_bool_widening(expr, ctx)
                };
                if !ctx.opts.exact_wrapping && ctx.effective_ty(inner) == AstType::Bool {
                    emit_rs_expr(w, inner, ctx, depth + 1);
                    return;
                }
                let wrap = ctx.opts.exact_wrapping
                    || (depth > 0
                        && !matches!(
                            inner.kind,
                            AstExprKind::Var(_)
                                | AstExprKind::Global { .. }
                                | AstExprKind::Member { .. }
                                | AstExprKind::Index { .. }
                                | AstExprKind::Call { .. }
                                | AstExprKind::Unary {
                                    op: AstUnaryOp::Deref,
                                    ..
                                }
                        ));
                if wrap {
                    w.push_str("(");
                }
                crate::print_rs_w12::emit_rs_bool_lhs(w, inner, ctx, depth + 1);
                w.push_str(" != 0");
                if wrap {
                    w.push_str(")");
                }
            }
        }
    }
}

pub(crate) fn emit_rs_lvalue(w: &mut SourceWriter, expr: &AstExpr, ctx: &RsCtx<'_>, depth: usize) {
    match &expr.kind {
        AstExprKind::Var(n) => w.push_str(&sanitize_rs_ident(n)),
        AstExprKind::Index { base, index } => {
            let bty = ctx.effective_ty(base);
            if matches!(bty, AstType::Array { .. }) {
                if let AstExprKind::Var(n) = &base.kind {
                    w.push_str(&sanitize_rs_ident(n));
                } else if ctx.opts.extern_c {
                    w.push_str("(");
                    emit_rs_lvalue(w, base, ctx, depth + 1);
                    w.push_str(")");
                } else if !ctx.opts.exact_wrapping
                    && matches!(
                        base.kind,
                        AstExprKind::Member { .. } | AstExprKind::Index { .. }
                    )
                {
                    emit_rs_lvalue(w, base, ctx, depth + 1);
                } else {
                    emit_rs_atom(w, base, ctx, depth + 1);
                }
                w.push_str("[");
                if !ctx.opts.exact_wrapping {
                    crate::print_rs_readable::emit_rs_clean_usize(w, index, ctx, depth + 1);
                } else {
                    emit_rs_coerced(w, index, &AstType::uint(64), ctx, depth + 1);
                    w.push_str(" as usize");
                }
                w.push_str("]");
            } else if !ctx.opts.exact_wrapping {
                w.push_str("*");
                crate::print_rs_call::emit_rs_postfix_or_paren(w, base, ctx, depth + 1);
                crate::print_rs_readable::emit_rs_ptr_index_step(w, base, index, ctx, depth);
            } else {
                w.push_str("*(");
                emit_rs_expr(w, base, ctx, depth + 1);
                w.push_str(").wrapping_add(");
                emit_rs_coerced(w, index, &AstType::uint(64), ctx, depth + 1);
                w.push_str(" as usize)");
            }
        }
        AstExprKind::Member {
            base,
            field,
            is_arrow,
        } => {
            let bty = ctx.effective_ty(base);
            if *is_arrow || matches!(bty, AstType::Ptr { .. }) {
                w.push_str("(*");
                if !ctx.opts.exact_wrapping {
                    crate::print_rs_call::emit_rs_postfix_or_paren(w, base, ctx, depth + 1);
                } else {
                    emit_rs_atom(w, base, ctx, depth + 1);
                }
                w.push_str(").");
            } else if ctx.opts.extern_c
                && matches!(
                    base.kind,
                    AstExprKind::Index { .. }
                        | AstExprKind::Member { .. }
                        | AstExprKind::Unary {
                            op: AstUnaryOp::Deref,
                            ..
                        }
                )
            {
                w.push_str("(");
                emit_rs_lvalue(w, base, ctx, depth + 1);
                w.push_str(").");
            } else {
                emit_rs_atom(w, base, ctx, depth + 1);
                w.push_str(".");
            }
            w.push_str(&sanitize_rs_ident(field));
        }
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg,
        } => {
            if !ctx.opts.exact_wrapping {
                if crate::print_rs_readable::try_emit_rs_byte_deref(
                    w, arg, &expr.ty, true, ctx, depth,
                ) {
                    return;
                }
                w.push_str("*");
                crate::print_rs_call::emit_rs_postfix_or_paren(w, arg, ctx, depth + 1);
            } else {
                w.push_str("(*");
                emit_rs_atom(w, arg, ctx, depth + 1);
                w.push_str(")");
            }
        }
        _ => emit_rs_expr(w, expr, ctx, depth),
    }
}

/// Emit `arr.as_mut_ptr().add(k) as usize as u64` when an in-bounds constant byte offset of a
/// local byte array is coerced to a 64-bit integer (avoiding `.wrapping_add(k)`).
pub(crate) fn try_emit_rs_array_offset_int(
    w: &mut SourceWriter,
    expr: &AstExpr,
    expected: &AstType,
    ctx: &RsCtx<'_>,
) -> bool {
    if !is_rs_int(expected) || rs_int_bits_signed(expected).0 < 64 {
        return false;
    }
    let AstExprKind::Binary {
        op: AstBinaryOp::Add,
        lhs,
        rhs,
    } = &expr.kind
    else {
        return false;
    };
    let AstExprKind::IntLit(k) = rhs.kind else {
        return false;
    };
    let Some(base) = crate::print_rs_cast::peel_to_rs_ptr_strict(lhs, ctx) else {
        return false;
    };
    let AstExprKind::Var(n) = &base.kind else {
        return false;
    };
    let AstType::Array { elem, len } = ctx.effective_ty(base) else {
        return false;
    };
    if elem.bit_width() != 8 || k > u128::from(len) {
        return false;
    }
    let _ok = write!(
        w.buf,
        "{}.as_mut_ptr().add({k}) as {}",
        crate::print_rs::sanitize_rs_ident(n),
        format_rs_type(expected)
    );
    w.advance_cursor_to_end();
    true
}

/// Emit `emit_rs_coerced_hex` directly at the signedness/width of `expected` for `u16` deref
/// immediately sign-extended through `i16` (`(*p) as i16 as i32` -> `(*p.cast::<i16>()) as i32`).
pub(crate) fn try_emit_rs_signed_deref_cast(
    w: &mut SourceWriter,
    expr: &AstExpr,
    expected: &AstType,
    ctx: &RsCtx<'_>,
    depth: usize,
) -> bool {
    if depth > 16 || !is_rs_int(expected) {
        return false;
    }
    let (eb, es) = rs_int_bits_signed(expected);
    if !es || !matches!(eb, 16 | 32) {
        return false;
    }
    let AstExprKind::Unary {
        op: crate::ast::AstUnaryOp::Deref,
        arg,
    } = &expr.kind
    else {
        return false;
    };
    let at = ctx.effective_ty(arg);
    let AstType::Ptr { pointee, is_const } = at else {
        return false;
    };
    if rs_int_bits_signed(&pointee) != (eb, false) {
        return false;
    }
    let new_ptr = if is_const {
        AstType::const_ptr(AstType::sint(eb))
    } else {
        AstType::ptr(AstType::sint(eb))
    };
    let mut tmp = SourceWriter::new();
    tmp.enable_wrap(w.wrap_soft, w.wrap_hard);
    emit_rs_coerced_hex(&mut tmp, arg, &new_ptr, ctx, false, depth + 1);
    w.push_str("*");
    crate::print_rs_call::emit_postfix_buf(w, &tmp);
    true
}
