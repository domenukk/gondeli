//! Expression emission and coercion helpers for [`crate::print_rs`].

use core::fmt::Write as _;

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstType, AstUnaryOp};
use crate::print_rs::{
    MAX_EMIT_DEPTH, RsCtx, default_rs_value, format_rs_type, is_rs_int, is_rs_ptr,
    normalize_rs_bits, rs_int_bits_signed, sanitize_rs_ident,
};
pub(crate) use crate::print_rs_call::{
    emit_rs_atom, emit_rs_bool, emit_rs_call, emit_rs_lvalue, emit_rs_wrap_bin,
};
use crate::print_rs_prec::{PrecSpec, RustPrec, emit_rs_prec, rust_bin_prec};
pub(crate) use crate::print_rs_readable::format_rs_int_lit;
use crate::print_rs_readable::{format_rs_cstr, try_format_rs_byte_lit};
use crate::source_map::SourceWriter;

pub(crate) fn emit_rs_coerced(
    w: &mut SourceWriter,
    expr: &AstExpr,
    expected: &AstType,
    ctx: &RsCtx<'_>,
    depth: usize,
) {
    emit_rs_coerced_hex(w, expr, expected, ctx, false, depth);
}

pub(crate) fn emit_rs_coerced_hex(
    w: &mut SourceWriter,
    expr: &AstExpr,
    expected: &AstType,
    ctx: &RsCtx<'_>,
    in_bitwise: bool,
    depth: usize,
) {
    if depth > MAX_EMIT_DEPTH {
        w.push_str(&default_rs_value(expected));
        return;
    }
    if !ctx.opts.exact_wrapping
        && let AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } = &expr.kind
        && (rs_types_same(&ctx.effective_ty(expr), expected)
            || crate::print_rs_w12::can_narrow_rs_ternary_lit(then_expr, else_expr, expected, ctx))
        && !(*expected == AstType::c_str()
            && (matches!(then_expr.kind, AstExprKind::StrLit(_))
                != matches!(else_expr.kind, AstExprKind::StrLit(_))))
        && (is_rs_int(expected)
            || is_rs_ptr(expected)
            || *expected == AstType::Bool
            || matches!(expected, AstType::Float { .. }))
    {
        crate::print_rs_call::emit_rs_ternary_coerced(
            w, cond, then_expr, else_expr, expected, ctx, depth,
        );
        return;
    }
    if !ctx.opts.exact_wrapping
        && crate::print_rs_w12::try_emit_rs_bounded_signed_trunc_add(w, expr, expected, ctx, depth)
    {
        return;
    }
    if *expected == AstType::Bool {
        emit_rs_bool(w, expr, ctx, depth + 1);
        return;
    }
    if !ctx.opts.exact_wrapping
        && let AstExprKind::StrLit(s) = &expr.kind
    {
        // `c"...".as_ptr()` is `*const c_char` (`*const i8` on x86_64); use `b"...\0".as_ptr()`
        // when coerced directly to an explicit `*const u8` / `*mut u8` (avoiding `E0308`).
        let is_u8_const = matches!(expected, AstType::Ptr { pointee, is_const: true }
            if matches!(pointee.as_ref(), AstType::Int { bits: 8, signed: false }));
        let is_u8_mut = matches!(expected, AstType::Ptr { pointee, is_const: false }
            if matches!(pointee.as_ref(), AstType::Int { bits: 8, signed: false }))
            || matches!(expected, AstType::Named { name, .. } if name == "char *");
        if is_u8_const {
            w.push_str(&format_rs_cstr(s));
            return;
        }
        if is_u8_mut {
            w.push_str(&format_rs_cstr(s));
            w.push_str(".cast_mut()");
            return;
        }
    }
    if let AstExprKind::IntLit(v) = expr.kind {
        if is_rs_ptr(expected) {
            if v == 0 {
                w.push_str(&if ctx.opts.exact_wrapping {
                    default_rs_value(expected)
                } else {
                    crate::print_rs_readable::readable_default_rs_value(expected)
                });
            } else {
                let _ok = write!(
                    w.buf,
                    "(0x{:x}usize as {})",
                    v as u64,
                    format_rs_type(expected)
                );
                w.advance_cursor_to_end();
            }
            return;
        }
        if is_rs_int(expected) {
            let (b, s) = ctx.int_bits_signed(expected);
            if !ctx.opts.exact_wrapping {
                w.push_str(&crate::print_rs_readable::format_rs_typed_lit(
                    v, b, s, in_bitwise,
                ));
            } else {
                w.push_str(&format_rs_int_lit(v, b, s, in_bitwise));
            }
            return;
        }
        if let AstType::Float { bits } = expected {
            if *bits <= 32 {
                let _ok = write!(w.buf, "f32::from_bits(0x{:08x}u32)", v as u32);
            } else {
                let _ok = write!(w.buf, "f64::from_bits(0x{:016x}u64)", v as u64);
            }
            w.advance_cursor_to_end();
            return;
        }
    }
    let expr = if ctx.opts.exact_wrapping {
        expr
    } else {
        crate::print_rs_readable::peel_for_rs_int_cast(expr, expected, ctx)
    };
    if !ctx.opts.exact_wrapping
        && is_rs_int(expected)
        && !is_rs_ptr(expected)
        && (crate::print_rs_cast::try_emit_rs_array_offset_int(w, expr, expected, ctx)
            || crate::print_rs_idioms::try_emit_rs_from_bytes(w, expr, expected, ctx, depth)
            || crate::print_rs_idioms::try_emit_rs_sext_shift_pair(w, expr, expected, ctx, depth))
    {
        return;
    }
    let actual = ctx.effective_ty(expr);
    if !ctx.opts.exact_wrapping
        && is_rs_int(expected)
        && !is_rs_ptr(expected)
        && let AstExprKind::Cast { target, expr: inn } = &expr.kind
        && is_rs_int(target)
        && !is_rs_ptr(target)
    {
        let (eb, es) = rs_int_bits_signed(expected);
        let (tb, ts) = rs_int_bits_signed(target);
        let it = ctx.effective_ty(inn);
        if !es
            && !ts
            && matches!(tb, 8 | 16 | 32)
            && eb > tb
            && eb <= 64
            && is_rs_int(&it)
            && !is_rs_ptr(&it)
            && rs_int_bits_signed(&it) == (eb, false)
            && !matches!(inn.kind, AstExprKind::IntLit(_))
        {
            let mask = gndli_ir::bit_mask(tb);
            w.push_str("(");
            emit_rs_prec(
                w,
                inn,
                expected,
                PrecSpec(RustPrec::BitAnd, false, true),
                ctx,
                depth + 1,
            );
            let _ok = write!(w.buf, " & 0x{mask:x})");
            w.advance_cursor_to_end();
            return;
        }
    }
    if rs_types_same(&actual, expected) {
        emit_rs_expr(w, expr, ctx, depth + 1);
        return;
    }
    if matches!(actual, AstType::Array { .. }) && is_rs_ptr(expected) {
        emit_rs_array_ptr(w, expr, ctx);
        if !ctx.opts.exact_wrapping
            && let AstExprKind::Var(_) = &expr.kind
            && let AstType::Array { elem, .. } = &actual
        {
            let src_ptr = AstType::ptr((**elem).clone());
            if !rs_types_same(&src_ptr, expected) {
                crate::print_rs_prec::emit_rs_ptr_cast_suffix(w, &src_ptr, expected);
            }
            return;
        }
        let same_mut = !ctx.opts.exact_wrapping
            && matches!(expr.kind, AstExprKind::Var(_))
            && matches!((&actual, expected), (AstType::Array { elem, .. }, AstType::Ptr { pointee, is_const: false }) if rs_types_same(elem, pointee));
        if !same_mut {
            w.push_str(" as ");
            w.push_str(&format_rs_type(expected));
        }
        return;
    }
    if matches!(actual, AstType::Array { .. }) && is_rs_int(expected) {
        if !ctx.opts.exact_wrapping && matches!(expr.kind, AstExprKind::Var(_)) {
            emit_rs_array_ptr(w, expr, ctx);
            w.push_str(" as ");
            w.push_str(&format_rs_type(expected));
            return;
        }
        w.push_str("((");
        emit_rs_array_ptr(w, expr, ctx);
        w.push_str(") as usize as ");
        w.push_str(&format_rs_type(expected));
        w.push_str(")");
        return;
    }
    // Peel `int -> *mut A -> *mut B` directly to `int -> *mut B` in readable mode.
    if !ctx.opts.exact_wrapping
        && is_rs_ptr(expected)
        && !matches!(expected, AstType::Array { .. })
        && let AstExprKind::Cast { target, expr: inn } = &expr.kind
        && is_rs_ptr(target)
        && is_rs_int(&ctx.effective_ty(inn))
    {
        emit_rs_coerced_hex(w, inn, expected, ctx, in_bitwise, depth + 1);
        return;
    }
    if !ctx.opts.exact_wrapping
        && is_rs_ptr(expected)
        && (crate::print_rs_prec::try_emit_rs_peeled_ptr_cast(w, expr, expected, ctx, depth)
            || crate::print_rs_prec::try_emit_rs_ptr_arith(w, expr, expected, ctx, depth)
            || crate::print_rs_cast::try_emit_rs_aligned_ptr(w, expr, expected, ctx, depth)
            || crate::print_rs_cast::try_emit_rs_nested_ptr_arith(w, expr, expected, ctx, depth))
    {
        return;
    }
    if !ctx.opts.exact_wrapping
        && is_rs_int(expected)
        && !is_rs_ptr(expected)
        && (crate::print_rs_cast::try_emit_rs_narrow_bin(w, expr, expected, ctx, depth)
            || crate::print_rs_cast::try_emit_rs_signed_deref_cast(w, expr, expected, ctx, depth))
    {
        return;
    }
    if !ctx.opts.exact_wrapping
        && is_rs_ptr(&actual)
        && is_rs_ptr(expected)
        && !matches!(actual, AstType::Array { .. })
    {
        emit_rs_atom(w, expr, ctx, depth + 1);
        crate::print_rs_prec::emit_rs_ptr_cast_suffix(w, &actual, expected);
        return;
    }
    if is_rs_ptr(&actual) && is_rs_int(expected) {
        if !ctx.opts.exact_wrapping {
            emit_rs_atom(w, expr, ctx, depth + 1);
            w.push_str(" as ");
            w.push_str(&format_rs_type(expected));
        } else {
            w.push_str("((");
            emit_rs_expr(w, expr, ctx, depth + 1);
            w.push_str(") as usize as ");
            w.push_str(&format_rs_type(expected));
            w.push_str(")");
        }
        return;
    }
    if is_rs_int(&actual) && is_rs_ptr(expected) {
        if !ctx.opts.exact_wrapping {
            emit_rs_atom(w, expr, ctx, depth + 1);
            let ab = rs_int_bits_signed(&actual).0;
            if crate::print_rs::is_rs_usize(&actual)
                || ab >= 64
                || (ctx.opts.ptr_bits == 32 && ab == 32)
            {
                w.push_str(" as ");
            } else {
                w.push_str(" as usize as ");
            }
            w.push_str(&format_rs_type(expected));
        } else {
            w.push_str("((");
            emit_rs_expr(w, expr, ctx, depth + 1);
            w.push_str(") as usize as ");
            w.push_str(&format_rs_type(expected));
            w.push_str(")");
        }
        return;
    }
    if !ctx.opts.exact_wrapping
        && matches!(
            expr.kind,
            AstExprKind::Var(_)
                | AstExprKind::IntLit(_)
                | AstExprKind::BoolLit(_)
                | AstExprKind::Member { .. }
                | AstExprKind::Index { .. }
                | AstExprKind::Call { .. }
                | AstExprKind::Cast { .. }
                | AstExprKind::Unary {
                    op: AstUnaryOp::Deref
                        | AstUnaryOp::BitNot
                        | AstUnaryOp::LogNot
                        | AstUnaryOp::Neg,
                    ..
                }
        )
    {
        if matches!(expr.kind, AstExprKind::Cast { .. }) {
            emit_rs_prec(
                w,
                expr,
                &actual,
                PrecSpec(RustPrec::Cast, false, false),
                ctx,
                depth + 1,
            );
        } else {
            emit_rs_expr(w, expr, ctx, depth + 1);
        }
        w.push_str(" as ");
        w.push_str(&format_rs_type(expected));
        return;
    }
    w.push_str("(");
    emit_rs_atom(w, expr, ctx, depth + 1);
    w.push_str(" as ");
    w.push_str(&format_rs_type(expected));
    w.push_str(")");
}

pub(crate) fn parens_balanced(s: &str) -> bool {
    let mut d = 0i32;
    for b in s.bytes() {
        if b == b'(' {
            d += 1;
        } else if b == b')' {
            d -= 1;
            if d < 0 {
                return false;
            }
        }
    }
    d == 0
}

pub(crate) fn rs_types_same(a: &AstType, b: &AstType) -> bool {
    format_rs_type(a) == format_rs_type(b)
}

fn emit_rs_array_ptr(w: &mut SourceWriter, expr: &AstExpr, ctx: &RsCtx<'_>) {
    match &expr.kind {
        AstExprKind::Var(n) => {
            w.push_str(&sanitize_rs_ident(n));
            w.push_str(".as_mut_ptr()");
        }
        AstExprKind::Global { name, .. } => {
            if ctx.opts.mut_statics.contains(name) {
                let _ok = write!(w.buf, "(&raw mut {}) as *mut u8", sanitize_rs_ident(name));
            } else {
                let _ok = write!(
                    w.buf,
                    "(&raw const {}) as *const u8",
                    sanitize_rs_ident(name)
                );
            }
            w.advance_cursor_to_end();
        }
        _ => {
            w.push_str("(&raw mut ");
            emit_rs_expr(w, expr, ctx, 0);
            w.push_str(") as *mut u8");
        }
    }
}

pub(crate) fn rs_shift_is_safe(
    lhs: &AstExpr,
    rhs: &AstExpr,
    res_ty: &AstType,
    ctx: &RsCtx<'_>,
) -> bool {
    let lty = shift_lhs_ty(lhs, rhs, res_ty, ctx);
    let lb = u128::from(ctx.int_bits_signed(&lty).0);
    match rhs.kind {
        AstExprKind::IntLit(k) => k < lb,
        _ => crate::print_rs_bounds::eval_urange_in(rhs, 32, ctx, 0).is_some_and(|r| r.hi < lb),
    }
}

pub(crate) fn shift_lhs_ty(
    lhs: &AstExpr,
    rhs: &AstExpr,
    res_ty: &AstType,
    ctx: &RsCtx<'_>,
) -> AstType {
    let lt = ctx.effective_ty(lhs);
    if !ctx.opts.exact_wrapping
        && crate::print_rs::is_rs_usize(&lt)
        && (crate::print_rs::is_rs_usize(res_ty)
            || (is_rs_int(res_ty) && ctx.int_bits_signed(res_ty).0 <= ctx.usize_bits()))
        && matches!(rhs.kind, AstExprKind::IntLit(k) if k < u128::from(ctx.usize_bits()))
    {
        return crate::print_rs::rs_usize_ty();
    }
    let (mut lb, ls) = if is_rs_int(&lt) {
        ctx.int_bits_signed(&lt)
    } else {
        ctx.int_bits_signed(res_ty)
    };
    let rb = if is_rs_int(res_ty) {
        ctx.int_bits_signed(res_ty).0
    } else {
        lb
    };
    lb = lb.max(rb);
    // Widen receiver whenever shift amount >= width (prevents Rust wrapping_shr(32) masking bug!).
    if let AstExprKind::IntLit(k) = rhs.kind
        && k >= u128::from(lb)
    {
        if k < 64 {
            lb = 64;
        } else if k < 128 {
            lb = 128;
        }
    }
    AstType::Int {
        bits: normalize_rs_bits(lb),
        signed: ls,
    }
}

pub(crate) fn common_bin_ty(
    lhs: &AstExpr,
    rhs: &AstExpr,
    res_ty: &AstType,
    ctx: &RsCtx<'_>,
) -> AstType {
    if matches!(res_ty, AstType::Float { .. }) {
        return res_ty.clone();
    }
    let lt = ctx.effective_ty(lhs);
    let rt = ctx.effective_ty(rhs);
    if matches!(lt, AstType::Float { .. }) {
        return lt;
    }
    if matches!(rt, AstType::Float { .. }) {
        return rt;
    }
    if !ctx.opts.exact_wrapping {
        let lu = crate::print_rs::is_rs_usize(&lt);
        let ru = crate::print_rs::is_rs_usize(&rt);
        let ub = ctx.usize_bits();
        let lit_fits_u =
            |e: &AstExpr| matches!(e.kind, AstExprKind::IntLit(v) if v <= gndli_ir::bit_mask(ub));
        let res_ok = !is_rs_int(res_ty) || ctx.int_bits_signed(res_ty).0 <= ub;
        let other_prefers_u = |t: &AstType| {
            if !is_rs_int(t) || is_rs_ptr(t) || crate::print_rs::is_rs_usize(t) {
                return false;
            }
            let (ob, os) = ctx.int_bits_signed(t);
            ob <= ub
                && (ob < ub || os)
                && (ctx.opts.ptr_bits == 64 || (ctx.opts.ptr_bits == 32 && !os))
        };
        if res_ok
            && ((lu && ru)
                || (lu && (lit_fits_u(rhs) || other_prefers_u(&rt)))
                || (ru && (lit_fits_u(lhs) || other_prefers_u(&lt))))
        {
            return crate::print_rs::rs_usize_ty();
        }
    }
    let (lb, ls) = if is_rs_int(&lt) {
        ctx.int_bits_signed(&lt)
    } else {
        (64, false)
    };
    let (rb, rs) = if is_rs_int(&rt) {
        ctx.int_bits_signed(&rt)
    } else {
        (64, false)
    };
    let bits = lb.max(rb).max(if is_rs_int(res_ty) {
        ctx.int_bits_signed(res_ty).0
    } else {
        0
    });
    let signed = ls && rs && (!is_rs_int(res_ty) || ctx.int_bits_signed(res_ty).1);
    AstType::Int {
        bits: normalize_rs_bits(bits),
        signed,
    }
}

pub(crate) fn emit_rs_expr(w: &mut SourceWriter, expr: &AstExpr, ctx: &RsCtx<'_>, depth: usize) {
    if depth > MAX_EMIT_DEPTH {
        w.push_str("0u64");
        return;
    }
    match &expr.kind {
        AstExprKind::IntLit(val) => {
            if is_rs_ptr(&expr.ty) {
                if *val == 0 {
                    w.push_str(&default_rs_value(&expr.ty));
                } else {
                    let _ok = write!(
                        w.buf,
                        "(0x{:x}usize as {})",
                        *val as u64,
                        format_rs_type(&expr.ty)
                    );
                    w.advance_cursor_to_end();
                }
            } else if crate::print_rs::is_rs_usize(&expr.ty) {
                let b = ctx.usize_bits();
                let _ok = write!(
                    w.buf,
                    "{}usize",
                    crate::print_rs_readable::format_rs_typed_lit(*val, b, false, false)
                );
                w.advance_cursor_to_end();
            } else {
                let (b, s) = ctx.int_bits_signed(&expr.ty);
                w.push_str(&format_rs_int_lit(*val, b, s, false));
            }
        }
        AstExprKind::BoolLit(b) => w.push_str(if *b { "true" } else { "false" }),
        AstExprKind::FloatLit { bits, raw_bits } => {
            if *bits <= 32 {
                let f = f32::from_bits(*raw_bits as u32);
                if f.is_finite() {
                    let _ok = write!(w.buf, "{f:?}f32");
                } else {
                    let _ok = write!(w.buf, "f32::from_bits(0x{:08x}u32)", *raw_bits as u32);
                }
            } else {
                let f = f64::from_bits(*raw_bits);
                if f.is_finite() {
                    let _ok = write!(w.buf, "{f:?}f64");
                } else {
                    let _ok = write!(w.buf, "f64::from_bits(0x{raw_bits:016x}u64)");
                }
            }
            w.advance_cursor_to_end();
        }
        AstExprKind::StrLit(s) => {
            if ctx.opts.exact_wrapping {
                w.push_str(&format_rs_cstr(s));
            } else {
                w.push_str(&crate::print_rs_prec::format_rs_readable_cstr(s));
            }
        }
        AstExprKind::Var(n) => {
            if let Some(AstType::Array { .. }) = ctx.env.get(n) {
                emit_rs_array_ptr(w, expr, ctx);
            } else {
                w.push_str(&sanitize_rs_ident(n));
                if !ctx.opts.exact_wrapping && ctx.meta.wrap_vars.contains(n) {
                    w.push_str(".0");
                }
            }
        }
        AstExprKind::Global { name, .. } => {
            let is_scalar_static = ctx
                .opts
                .global_tys
                .get(name)
                .is_some_and(|t| !matches!(t, AstType::Array { .. }));
            if is_scalar_static && ctx.opts.mut_statics.contains(name) {
                let _ok = write!(w.buf, "(*(&raw const {}))", sanitize_rs_ident(name));
                w.advance_cursor_to_end();
            } else if ctx.opts.mut_statics.contains(name) || ctx.opts.const_statics.contains(name) {
                emit_rs_array_ptr(w, expr, ctx);
            } else {
                w.push_str(&sanitize_rs_ident(name));
            }
        }
        AstExprKind::Unary { op, arg } => match op {
            AstUnaryOp::Neg => {
                let at = ctx.effective_ty(arg);
                let signed_int = is_rs_int(&at) && !is_rs_ptr(&at) && ctx.int_bits_signed(&at).1;
                if matches!(at, AstType::Float { .. }) || (!ctx.opts.exact_wrapping && signed_int) {
                    w.push_str("(-");
                    emit_rs_atom(w, arg, ctx, depth + 1);
                    w.push_str(")");
                } else {
                    let target = if is_rs_int(&expr.ty)
                        && (!is_rs_int(&at)
                            || ctx.int_bits_signed(&expr.ty).0 > ctx.int_bits_signed(&at).0)
                    {
                        expr.ty.clone()
                    } else {
                        at
                    };
                    if !ctx.opts.exact_wrapping {
                        crate::print_rs_w12::emit_rs_method_recv(w, arg, &target, ctx, depth + 1);
                        w.push_str(".wrapping_neg()");
                    } else {
                        w.push_str("(");
                        emit_rs_coerced(w, arg, &target, ctx, depth + 1);
                        w.push_str(").wrapping_neg()");
                    }
                }
            }
            AstUnaryOp::BitNot => {
                w.push_str("!");
                emit_rs_atom(w, arg, ctx, depth + 1);
            }
            AstUnaryOp::LogNot => emit_rs_bool(w, expr, ctx, depth + 1),
            AstUnaryOp::AddrOf => {
                if let AstExprKind::Global { name, .. } = &arg.kind
                    && ctx.opts.fn_syms.contains(name)
                {
                    let _ok = write!(w.buf, "({} as *const ())", sanitize_rs_ident(name));
                    w.advance_cursor_to_end();
                } else if let AstExprKind::Index { base, index } = &arg.kind
                    && !matches!(ctx.effective_ty(base), AstType::Array { .. })
                {
                    if !ctx.opts.exact_wrapping {
                        crate::print_rs_call::emit_rs_postfix_or_paren(w, base, ctx, depth + 1);
                        crate::print_rs_readable::emit_rs_ptr_index_step(
                            w,
                            base,
                            index,
                            ctx,
                            depth + 1,
                        );
                    } else {
                        w.push_str("(");
                        emit_rs_expr(w, base, ctx, depth + 1);
                        w.push_str(").wrapping_add(");
                        emit_rs_coerced(w, index, &AstType::uint(64), ctx, depth + 1);
                        w.push_str(" as usize)");
                    }
                } else if crate::print_rs_prec::try_emit_rs_oob_array_addr(w, arg, ctx) {
                } else if ctx.meta.aligned_stack_frame
                    && matches!(&arg.kind, AstExprKind::Var(n) if n == "stack_frame")
                {
                    w.push_str("(&raw mut *stack_frame)");
                } else {
                    w.push_str("(&raw mut ");
                    emit_rs_lvalue(w, arg, ctx, depth + 1);
                    w.push_str(")");
                }
            }
            AstUnaryOp::Deref => {
                if ctx.opts.extern_c {
                    let elem_ty = ctx.effective_ty(expr);
                    let pty = AstType::const_ptr(elem_ty);
                    w.push_str("core::ptr::read_unaligned(");
                    emit_rs_coerced(w, arg, &pty, ctx, depth + 1);
                    w.push_str(")");
                } else if !ctx.opts.exact_wrapping
                    && crate::print_rs_readable::try_emit_rs_byte_deref(
                        w, arg, &expr.ty, false, ctx, depth,
                    )
                {
                } else if !ctx.opts.exact_wrapping
                    && let AstExprKind::Var(n) = &arg.kind
                    && let Some(AstType::Array { elem, .. }) = ctx.env.get(n)
                    && rs_types_same(elem, &expr.ty)
                {
                    w.push_str(&sanitize_rs_ident(n));
                    w.push_str("[0]");
                } else if !ctx.opts.exact_wrapping {
                    crate::print_rs_call::emit_rs_readable_deref_read(w, arg, ctx, depth);
                } else {
                    w.push_str("(*");
                    emit_rs_atom(w, arg, ctx, depth + 1);
                    w.push_str(")");
                }
            }
        },
        AstExprKind::Binary { op, lhs, rhs } => {
            if matches!(op, AstBinaryOp::LogAnd | AstBinaryOp::LogOr) {
                let sym = if *op == AstBinaryOp::LogAnd {
                    "&&"
                } else {
                    "||"
                };
                if !ctx.opts.exact_wrapping {
                    let needs_bool_wrap = |e: &AstExpr| {
                        let mut cur = crate::print_rs_readable::peel_rs_bool_widening(e, ctx);
                        for _ in 0..4 {
                            if let AstExprKind::Cast {
                                target: AstType::Bool,
                                expr: inn,
                            } = &cur.kind
                            {
                                cur = crate::print_rs_readable::peel_rs_bool_widening(inn, ctx);
                            } else {
                                break;
                            }
                        }
                        matches!(cur.kind, AstExprKind::Ternary { .. })
                            || (*op == AstBinaryOp::LogAnd
                                && matches!(
                                    cur.kind,
                                    AstExprKind::Binary {
                                        op: AstBinaryOp::LogOr,
                                        ..
                                    }
                                ))
                    };
                    let wrap_l = needs_bool_wrap(lhs);
                    let wrap_r = needs_bool_wrap(rhs);
                    if wrap_l {
                        w.push_str("(");
                    }
                    emit_rs_bool(w, lhs, ctx, depth + 1);
                    if wrap_l {
                        w.push_str(")");
                    }
                    w.allow_break(0);
                    w.push_str(" ");
                    w.push_str(sym);
                    w.push_str(" ");
                    if wrap_r {
                        w.push_str("(");
                    }
                    emit_rs_bool(w, rhs, ctx, depth + 1);
                    if wrap_r {
                        w.push_str(")");
                    }
                } else {
                    w.push_str("(");
                    emit_rs_bool(w, lhs, ctx, depth + 1);
                    w.allow_break(0);
                    w.push_str(" ");
                    w.push_str(sym);
                    w.push_str(" ");
                    emit_rs_bool(w, rhs, ctx, depth + 1);
                    w.push_str(")");
                }
                return;
            }
            if !ctx.opts.exact_wrapping
                && crate::print_rs_prec::try_emit_rs_ptr_cmp(w, *op, lhs, rhs, ctx, depth)
            {
                return;
            }
            if matches!(op, AstBinaryOp::Eq | AstBinaryOp::Ne) {
                let lt = ctx.effective_ty(lhs);
                let rt = ctx.effective_ty(rhs);
                if is_rs_ptr(&lt) && matches!(rhs.kind, AstExprKind::IntLit(0)) {
                    if *op == AstBinaryOp::Ne {
                        w.push_str("!");
                    }
                    emit_rs_atom(w, lhs, ctx, depth + 1);
                    w.push_str(".is_null()");
                    return;
                }
                if is_rs_ptr(&rt) && matches!(lhs.kind, AstExprKind::IntLit(0)) {
                    if *op == AstBinaryOp::Ne {
                        w.push_str("!");
                    }
                    emit_rs_atom(w, rhs, ctx, depth + 1);
                    w.push_str(".is_null()");
                    return;
                }
                if let AstExprKind::IntLit(v) = rhs.kind
                    && crate::print_rs_w12::is_rs_char_like_peer(lhs, ctx)
                    && let Some(bl) = try_format_rs_byte_lit(v, lhs)
                    && matches!(
                        lt,
                        AstType::Int {
                            bits: 8,
                            signed: false
                        }
                    )
                {
                    let sym = if *op == AstBinaryOp::Eq { "==" } else { "!=" };
                    if ctx.opts.exact_wrapping {
                        w.push_str("(");
                    }
                    emit_rs_expr(w, lhs, ctx, depth + 1);
                    let _ok = write!(w.buf, " {sym} {bl}");
                    if ctx.opts.exact_wrapping {
                        w.push_str(")");
                    }
                    w.advance_cursor_to_end();
                    return;
                }
                if crate::print_rs_w12::try_emit_rs_narrow_bitand_cmp(w, *op, lhs, rhs, ctx, depth)
                {
                    return;
                }
            }
            if matches!(op, AstBinaryOp::Shl | AstBinaryOp::Shr) {
                if let AstExprKind::IntLit(k) = rhs.kind
                    && k >= 128
                {
                    w.push_str("0u64");
                    return;
                }
                let lty = shift_lhs_ty(lhs, rhs, &expr.ty, ctx);
                let shift_safe =
                    !ctx.opts.exact_wrapping && rs_shift_is_safe(lhs, rhs, &expr.ty, ctx);
                if shift_safe {
                    let sym = if *op == AstBinaryOp::Shl { "<<" } else { ">>" };
                    if matches!(lhs.kind, AstExprKind::IntLit(_)) {
                        crate::print_rs_w12::emit_rs_method_recv(w, lhs, &lty, ctx, depth + 1);
                    } else {
                        emit_rs_prec(
                            w,
                            lhs,
                            &lty,
                            PrecSpec(RustPrec::Shift, *op == AstBinaryOp::Shl, false),
                            ctx,
                            depth + 1,
                        );
                    }
                    w.allow_break(4);
                    let _ok = write!(w.buf, " {sym} ");
                    w.advance_cursor_to_end();
                    let rty = ctx.effective_ty(rhs);
                    let shift_cnt_ty = if !matches!(rhs.kind, AstExprKind::IntLit(_))
                        && is_rs_int(&rty)
                        && !is_rs_ptr(&rty)
                        && !rs_int_bits_signed(&rty).1
                        && rs_int_bits_signed(&rty).0 <= 64
                    {
                        rty
                    } else {
                        AstType::uint(32)
                    };
                    emit_rs_prec(
                        w,
                        rhs,
                        &shift_cnt_ty,
                        PrecSpec(RustPrec::Add, false, false),
                        ctx,
                        depth + 1,
                    );
                    return;
                }
                let m = if *op == AstBinaryOp::Shl {
                    "wrapping_shl"
                } else {
                    "wrapping_shr"
                };
                if !ctx.opts.exact_wrapping {
                    crate::print_rs_w12::emit_rs_method_recv(w, lhs, &lty, ctx, depth + 1);
                    let _ok = write!(w.buf, ".{m}(");
                    w.advance_cursor_to_end();
                    emit_rs_prec(
                        w,
                        rhs,
                        &AstType::uint(32),
                        PrecSpec(RustPrec::Or, false, false),
                        ctx,
                        depth + 1,
                    );
                    w.push_str(")");
                    return;
                }
                w.push_str("(");
                emit_rs_coerced(w, lhs, &lty, ctx, depth + 1);
                let _ok = write!(w.buf, ").{m}(");
                w.advance_cursor_to_end();
                emit_rs_coerced(w, rhs, &AstType::uint(32), ctx, depth + 1);
                w.push_str(")");
                return;
            }
            let (lhs, rhs, op_ty) = if !ctx.opts.exact_wrapping
                && op.is_boolean()
                && let Some(nc) = crate::print_rs_bounds::narrow_rs_cmp(*op, lhs, rhs, ctx)
            {
                (nc.lhs, nc.rhs, nc.ty)
            } else {
                let cty = common_bin_ty(lhs, rhs, &expr.ty, ctx);
                if !ctx.opts.exact_wrapping
                    && *op == AstBinaryOp::BitAnd
                    && let AstExprKind::IntLit(m) = rhs.kind
                {
                    (
                        crate::print_rs_idioms::peel_rs_masked_roundtrip(lhs, m, &cty, ctx),
                        rhs.as_ref(),
                        cty,
                    )
                } else {
                    (lhs.as_ref(), rhs.as_ref(), cty)
                }
            };
            if !ctx.opts.exact_wrapping
                && *op == AstBinaryOp::BitOr
                && crate::print_rs_idioms::try_emit_rs_rotate(w, lhs, rhs, &op_ty, ctx, depth)
            {
                return;
            }
            let is_flt = matches!(op_ty, AstType::Float { .. });
            let in_bit = matches!(
                op,
                AstBinaryOp::BitAnd | AstBinaryOp::BitOr | AstBinaryOp::BitXor
            );
            let wrap_exact = ctx.opts.exact_wrapping && !is_flt;
            let wrap_clean = !ctx.opts.exact_wrapping
                && crate::print_rs_readable::rs_use_wrapping_bin(
                    *op, lhs, rhs, &op_ty, is_flt, ctx,
                );
            match op {
                AstBinaryOp::Add if wrap_exact => {
                    emit_rs_wrap_bin(w, "wrapping_add", lhs, rhs, &op_ty, ctx, depth)
                }
                AstBinaryOp::Sub if wrap_exact => {
                    emit_rs_wrap_bin(w, "wrapping_sub", lhs, rhs, &op_ty, ctx, depth)
                }
                AstBinaryOp::Mul if wrap_exact => {
                    emit_rs_wrap_bin(w, "wrapping_mul", lhs, rhs, &op_ty, ctx, depth)
                }
                AstBinaryOp::Div if wrap_exact => {
                    emit_rs_wrap_bin(w, "wrapping_div", lhs, rhs, &op_ty, ctx, depth)
                }
                AstBinaryOp::Rem if wrap_exact => {
                    emit_rs_wrap_bin(w, "wrapping_rem", lhs, rhs, &op_ty, ctx, depth)
                }
                AstBinaryOp::Add | AstBinaryOp::Sub | AstBinaryOp::Mul if wrap_clean => {
                    let m = match op {
                        AstBinaryOp::Add => "wrapping_add",
                        AstBinaryOp::Sub => "wrapping_sub",
                        _ => "wrapping_mul",
                    };
                    // Orient commutative `wrapping_add`/`wrapping_mul` into flat left-to-right
                    // method chains (e.g. `h.wrapping_mul(31).wrapping_add(b as u32)`).
                    let is_wrap_bin = |e: &AstExpr| {
                        matches!(&e.kind, AstExprKind::Binary { op: bo, lhs: bl, rhs: br }
                            if matches!(bo, AstBinaryOp::Add | AstBinaryOp::Sub | AstBinaryOp::Mul)
                                && rs_types_same(&ctx.effective_ty(e), &op_ty)
                                && crate::print_rs_readable::rs_use_wrapping_bin(*bo, bl, br, &op_ty, false, ctx))
                    };
                    let (wl, wr) = if matches!(op, AstBinaryOp::Add | AstBinaryOp::Mul)
                        && !crate::print_rs_idioms::expr_has_call_or_raw(lhs, 0)
                        && !crate::print_rs_idioms::expr_has_call_or_raw(rhs, 0)
                        && !is_wrap_bin(lhs)
                        && (is_wrap_bin(rhs)
                            || (matches!(
                                lhs.kind,
                                AstExprKind::IntLit(_) | AstExprKind::Cast { .. }
                            ) && matches!(rhs.kind, AstExprKind::Var(_))
                                && rs_types_same(&ctx.effective_ty(rhs), &op_ty)))
                    {
                        (rhs, lhs)
                    } else {
                        (lhs, rhs)
                    };
                    crate::print_rs_w12::emit_rs_method_recv(w, wl, &op_ty, ctx, depth + 1);
                    w.allow_break(5);
                    if let Some(neg) =
                        crate::print_rs_w12::try_small_neg_wrapping_add(*op, wr, &op_ty, ctx)
                    {
                        let _ok = write!(w.buf, ".wrapping_sub({neg})");
                        w.advance_cursor_to_end();
                    } else {
                        let _ok = write!(w.buf, ".{m}(");
                        w.advance_cursor_to_end();
                        emit_rs_prec(
                            w,
                            wr,
                            &op_ty,
                            PrecSpec(RustPrec::Or, false, false),
                            ctx,
                            depth + 1,
                        );
                        w.push_str(")");
                    }
                }
                other => {
                    let sym = match other {
                        AstBinaryOp::Add => "+",
                        AstBinaryOp::Sub => "-",
                        AstBinaryOp::Mul => "*",
                        AstBinaryOp::Div => "/",
                        AstBinaryOp::Rem => "%",
                        AstBinaryOp::BitAnd => "&",
                        AstBinaryOp::BitXor => "^",
                        AstBinaryOp::BitOr => "|",
                        AstBinaryOp::Eq => "==",
                        AstBinaryOp::Ne => "!=",
                        AstBinaryOp::Lt => "<",
                        AstBinaryOp::Le => "<=",
                        AstBinaryOp::Gt => ">",
                        AstBinaryOp::Ge => ">=",
                        AstBinaryOp::LogAnd
                        | AstBinaryOp::LogOr
                        | AstBinaryOp::Shl
                        | AstBinaryOp::Shr => unreachable!(),
                    };
                    let prio = match other {
                        AstBinaryOp::BitOr | AstBinaryOp::BitXor => 2,
                        AstBinaryOp::Add => 3,
                        _ => 4,
                    };
                    if !ctx.opts.exact_wrapping {
                        let prec = rust_bin_prec(*other);
                        let lhs_before_lt = matches!(other, AstBinaryOp::Lt | AstBinaryOp::Le);
                        let l_min = if crate::print_rs_readable::rs_child_needs_clarifying_parens(
                            *other, lhs,
                        ) {
                            RustPrec::Atom
                        } else if matches!(
                            other,
                            AstBinaryOp::Eq
                                | AstBinaryOp::Ne
                                | AstBinaryOp::Lt
                                | AstBinaryOp::Le
                                | AstBinaryOp::Gt
                                | AstBinaryOp::Ge
                        ) {
                            prec.next()
                        } else {
                            prec
                        };
                        let is_same_assoc_bit = in_bit
                            && matches!(&rhs.kind, AstExprKind::Binary { op: rop, .. } if rop == other)
                            && rs_types_same(&ctx.effective_ty(rhs), &op_ty);
                        let r_min = if crate::print_rs_readable::rs_child_needs_clarifying_parens(
                            *other, rhs,
                        ) {
                            RustPrec::Atom
                        } else if is_same_assoc_bit {
                            prec
                        } else {
                            prec.next()
                        };
                        emit_rs_prec(
                            w,
                            lhs,
                            &op_ty,
                            PrecSpec(l_min, lhs_before_lt, in_bit),
                            ctx,
                            depth + 1,
                        );
                        w.allow_break(prio);
                        let _ok = write!(w.buf, " {sym} ");
                        w.advance_cursor_to_end();
                        emit_rs_prec(
                            w,
                            rhs,
                            &op_ty,
                            PrecSpec(r_min, false, in_bit),
                            ctx,
                            depth + 1,
                        );
                    } else {
                        w.push_str("(");
                        emit_rs_coerced_hex(w, lhs, &op_ty, ctx, in_bit, depth + 1);
                        w.allow_break(prio);
                        let _ok = write!(w.buf, " {sym} ");
                        w.advance_cursor_to_end();
                        emit_rs_coerced_hex(w, rhs, &op_ty, ctx, in_bit, depth + 1);
                        w.push_str(")");
                    }
                }
            }
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            let mut tty = ctx.effective_ty(then_expr);
            // Avoid mixing `c"...".as_ptr()` (`*const c_char`) with a non-`StrLit` `*const u8` arm
            // without altering `tty` when `then_expr` has a different type (e.g. `*mut u8`/`u64`).
            let mix_cstr = !ctx.opts.exact_wrapping
                && tty == AstType::c_str()
                && (matches!(then_expr.kind, AstExprKind::StrLit(_))
                    != matches!(else_expr.kind, AstExprKind::StrLit(_)));
            if mix_cstr {
                tty = AstType::const_ptr(AstType::uint(8));
            }
            w.push_str("if ");
            emit_rs_bool(w, cond, ctx, depth + 1);
            w.push_str(" { ");
            if mix_cstr {
                emit_rs_coerced(w, then_expr, &tty, ctx, depth + 1);
            } else {
                emit_rs_expr(w, then_expr, ctx, depth + 1);
            }
            w.push_str(" } else { ");
            emit_rs_coerced(w, else_expr, &tty, ctx, depth + 1);
            w.push_str(" }");
        }
        AstExprKind::Cast {
            target,
            expr: inner,
        } => {
            emit_rs_coerced(w, inner, target, ctx, depth + 1);
        }
        AstExprKind::Index { base, index }
            if ctx.opts.extern_c && !matches!(ctx.effective_ty(base), AstType::Array { .. }) =>
        {
            w.push_str("core::ptr::read_unaligned((");
            emit_rs_expr(w, base, ctx, depth + 1);
            w.push_str(").wrapping_add(");
            emit_rs_coerced(w, index, &AstType::uint(64), ctx, depth + 1);
            w.push_str(" as usize))");
        }
        AstExprKind::Member {
            base,
            field,
            is_arrow,
        } if ctx.opts.extern_c
            && (*is_arrow || matches!(ctx.effective_ty(base), AstType::Ptr { .. })) =>
        {
            let elem_ty = ctx.effective_ty(expr);
            w.push_str("core::ptr::read_unaligned((&raw const (*");
            emit_rs_atom(w, base, ctx, depth + 1);
            w.push_str(").");
            w.push_str(&sanitize_rs_ident(field));
            if elem_ty != AstType::Void {
                w.push_str(") as *const () as ");
                w.push_str(&format_rs_type(&AstType::const_ptr(elem_ty)));
                w.push_str(")");
            } else {
                w.push_str("))");
            }
        }
        AstExprKind::Index { .. } | AstExprKind::Member { .. } => {
            emit_rs_lvalue(w, expr, ctx, depth);
        }
        AstExprKind::Call { callee, args, .. } => {
            emit_rs_call(w, callee, args, &expr.ty, ctx, depth + 1);
        }
        AstExprKind::Raw(text) => w.push_str(text),
    }
}
