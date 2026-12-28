//! Rust expression precedence ladder and parenthesization helper for readable (`!exact_wrapping`)
//! output in [`crate::print_rs_expr`].

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstType, AstUnaryOp};
use crate::print_rs::{RsCtx, is_rs_ptr};
use crate::print_rs_expr::{emit_rs_coerced_hex, parens_balanced, rs_types_same};
use crate::source_map::SourceWriter;

/// Rust expression precedence ladder used in readable (`!exact_wrapping`) mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum RustPrec {
    Or = 1,
    And = 2,
    Cmp = 3,
    BitOr = 4,
    BitXor = 5,
    BitAnd = 6,
    Shift = 7,
    Add = 8,
    Mul = 9,
    Cast = 10,
    Unary = 11,
    Atom = 12,
}

impl RustPrec {
    pub(crate) const fn next(self) -> Self {
        match self {
            Self::Or => Self::And,
            Self::And => Self::Cmp,
            Self::Cmp => Self::BitOr,
            Self::BitOr => Self::BitXor,
            Self::BitXor => Self::BitAnd,
            Self::BitAnd => Self::Shift,
            Self::Shift => Self::Add,
            Self::Add => Self::Mul,
            Self::Mul => Self::Cast,
            Self::Cast => Self::Unary,
            Self::Unary | Self::Atom => Self::Atom,
        }
    }
}

/// Precedence and context flags for [`emit_rs_prec`].
#[derive(Clone, Copy)]
pub(crate) struct PrecSpec(pub(crate) RustPrec, pub(crate) bool, pub(crate) bool);

pub(crate) fn rust_bin_prec(op: AstBinaryOp) -> RustPrec {
    match op {
        AstBinaryOp::LogOr => RustPrec::Or,
        AstBinaryOp::LogAnd => RustPrec::And,
        AstBinaryOp::Eq
        | AstBinaryOp::Ne
        | AstBinaryOp::Lt
        | AstBinaryOp::Le
        | AstBinaryOp::Gt
        | AstBinaryOp::Ge => RustPrec::Cmp,
        AstBinaryOp::BitOr => RustPrec::BitOr,
        AstBinaryOp::BitXor => RustPrec::BitXor,
        AstBinaryOp::BitAnd => RustPrec::BitAnd,
        AstBinaryOp::Shl | AstBinaryOp::Shr => RustPrec::Shift,
        AstBinaryOp::Add | AstBinaryOp::Sub => RustPrec::Add,
        AstBinaryOp::Mul | AstBinaryOp::Div | AstBinaryOp::Rem => RustPrec::Mul,
    }
}

fn strip_outer_parens(s: &str) -> (&str, usize) {
    let mut cur = s;
    let mut trimmed_left = 0usize;
    while cur.len() >= 2
        && cur.as_bytes()[0] == b'('
        && cur.as_bytes()[cur.len() - 1] == b')'
        && parens_balanced(&cur[1..cur.len() - 1])
    {
        cur = &cur[1..cur.len() - 1];
        trimmed_left += 1;
    }
    (cur, trimmed_left)
}

fn is_rs_roundtrip_mask_cast(expr: &AstExpr, expected: &AstType, ctx: &RsCtx<'_>) -> bool {
    let AstExprKind::Cast { target, expr: inn } = &expr.kind else {
        return false;
    };
    if !crate::print_rs::is_rs_int(expected)
        || is_rs_ptr(expected)
        || !crate::print_rs::is_rs_int(target)
        || is_rs_ptr(target)
    {
        return false;
    }
    let (eb, es) = crate::print_rs::rs_int_bits_signed(expected);
    let (tb, ts) = crate::print_rs::rs_int_bits_signed(target);
    let it = ctx.effective_ty(inn);
    !es && !ts
        && matches!(tb, 8 | 16 | 32)
        && eb > tb
        && eb <= 64
        && crate::print_rs::is_rs_int(&it)
        && !is_rs_ptr(&it)
        && crate::print_rs::rs_int_bits_signed(&it) == (eb, false)
        && !matches!(inn.kind, AstExprKind::IntLit(_))
}

const MAX_PREC_DEPTH: usize = 16;

fn emitted_prec(expr: &AstExpr, expected: &AstType, ctx: &RsCtx<'_>) -> RustPrec {
    emitted_prec_rec(expr, expected, ctx, 0)
}

fn emitted_prec_rec(expr: &AstExpr, expected: &AstType, ctx: &RsCtx<'_>, depth: usize) -> RustPrec {
    if depth > MAX_PREC_DEPTH {
        return RustPrec::Or;
    }
    if matches!(expr.kind, AstExprKind::IntLit(_)) {
        return if is_rs_ptr(expected) && !matches!(expr.kind, AstExprKind::IntLit(0)) {
            RustPrec::Cast
        } else {
            RustPrec::Atom
        };
    }
    let expr = if ctx.opts.exact_wrapping {
        expr
    } else {
        crate::print_rs_readable::peel_for_rs_int_cast(expr, expected, ctx)
    };
    let actual = ctx.effective_ty(expr);
    if !rs_types_same(&actual, expected) {
        if !ctx.opts.exact_wrapping && crate::print_rs::is_rs_int(expected) && !is_rs_ptr(expected)
        {
            if let AstExprKind::Binary { op, .. } = &expr.kind {
                if *op == AstBinaryOp::BitAnd {
                    return RustPrec::Or;
                }
                return rust_bin_prec(*op).min(RustPrec::Cast);
            }
            if is_rs_roundtrip_mask_cast(expr, expected, ctx) {
                return RustPrec::BitAnd;
            }
            if matches!(expr.kind, AstExprKind::Ternary { .. }) {
                return RustPrec::Or;
            }
        }
        return RustPrec::Cast;
    }
    match &expr.kind {
        AstExprKind::Global { name, .. }
            if (ctx.opts.mut_statics.contains(name) || ctx.opts.const_statics.contains(name))
                && ctx
                    .opts
                    .global_tys
                    .get(name)
                    .is_none_or(|t| matches!(t, AstType::Array { .. })) =>
        {
            RustPrec::Cast
        }
        AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            arg,
        } if matches!(&arg.kind, AstExprKind::Global { name, .. } if ctx.opts.fn_syms.contains(name)) => {
            RustPrec::Cast
        }
        AstExprKind::Index { base, .. }
            if !ctx.opts.extern_c && !matches!(ctx.effective_ty(base), AstType::Array { .. }) =>
        {
            RustPrec::Unary
        }
        AstExprKind::IntLit(_)
        | AstExprKind::BoolLit(_)
        | AstExprKind::FloatLit { .. }
        | AstExprKind::StrLit(_)
        | AstExprKind::Var(_)
        | AstExprKind::Global { .. }
        | AstExprKind::Index { .. }
        | AstExprKind::Member { .. }
        | AstExprKind::Call { .. }
        | AstExprKind::Raw(_) => RustPrec::Atom,
        AstExprKind::Unary { .. } => RustPrec::Unary,
        AstExprKind::Cast {
            target,
            expr: inner,
        } => {
            let peeled = if ctx.opts.exact_wrapping {
                inner.as_ref()
            } else {
                crate::print_rs_readable::peel_for_rs_int_cast(inner, target, ctx)
            };
            if !ctx.opts.exact_wrapping && rs_types_same(&ctx.effective_ty(peeled), target) {
                emitted_prec_rec(peeled, expected, ctx, depth + 1)
            } else if !ctx.opts.exact_wrapping && is_rs_roundtrip_mask_cast(peeled, target, ctx) {
                RustPrec::BitAnd
            } else if !ctx.opts.exact_wrapping
                && crate::print_rs::is_rs_int(target)
                && !is_rs_ptr(target)
                && let AstExprKind::Binary { op, .. } = &peeled.kind
            {
                if *op == AstBinaryOp::BitAnd {
                    RustPrec::Or
                } else {
                    rust_bin_prec(*op).min(RustPrec::Cast)
                }
            } else if !ctx.opts.exact_wrapping && matches!(peeled.kind, AstExprKind::Ternary { .. })
            {
                RustPrec::Or
            } else {
                RustPrec::Cast
            }
        }
        AstExprKind::Binary { op, lhs, rhs } => {
            if !ctx.opts.exact_wrapping {
                if matches!(op, AstBinaryOp::Shl | AstBinaryOp::Shr) {
                    if !crate::print_rs_expr::rs_shift_is_safe(lhs, rhs, &expr.ty, ctx) {
                        return RustPrec::Atom;
                    }
                    return RustPrec::Shift;
                }
                let op_ty = crate::print_rs_expr::common_bin_ty(lhs, rhs, &expr.ty, ctx);
                if crate::print_rs_readable::rs_use_wrapping_bin(
                    *op,
                    lhs,
                    rhs,
                    &op_ty,
                    matches!(op_ty, AstType::Float { .. }),
                    ctx,
                ) {
                    return RustPrec::Atom;
                }
            }
            rust_bin_prec(*op)
        }
        AstExprKind::Ternary { .. } => RustPrec::Or,
    }
}

pub(crate) fn has_top_level_as(s: &str) -> bool {
    let mut d = 0u32;
    let bs = s.as_bytes();
    for i in 0..bs.len() {
        match bs[i] {
            b'(' | b'[' | b'{' => d += 1,
            b')' | b']' | b'}' => d = d.saturating_sub(1),
            b' ' if d == 0 && bs.get(i..i + 4) == Some(b" as ") => return true,
            _ => {}
        }
    }
    false
}

/// Emit `expr` coerced to `expected` in top-level statement position (`let x = ...;`, `x = ...;`,
/// `return ...;`), stripping redundant outermost balanced parentheses in readable Rust mode while
/// preserving line-wrap break points.
pub(crate) fn emit_rs_top_coerced(
    w: &mut SourceWriter,
    expr: &AstExpr,
    expected: &AstType,
    ctx: &RsCtx<'_>,
    depth: usize,
) {
    if ctx.opts.exact_wrapping {
        emit_rs_coerced_hex(w, expr, expected, ctx, false, depth);
        return;
    }
    let mut tmp = SourceWriter::new();
    tmp.enable_wrap(w.wrap_soft, w.wrap_hard);
    emit_rs_coerced_hex(&mut tmp, expr, expected, ctx, false, depth);
    let (inner, trimmed_left) = strip_outer_parens(&tmp.buf);
    let base_off = w.buf.len();
    w.push_str(inner);
    w.import_breaks_from(&tmp, trimmed_left, inner.len(), base_off);
}

/// Return `true` when `default_rs_value(ty)` already includes an unambiguous scalar/struct/array
/// type suffix (`false`, `0u32`, `[0u8; 32]`, `core::mem::zeroed::<T>()`), omitting `: T`.
pub(crate) fn rs_default_has_explicit_ty(ty: &AstType) -> bool {
    match ty {
        AstType::Bool | AstType::Int { .. } | AstType::Unknown { .. } | AstType::Float { .. } => {
            true
        }
        AstType::Array { elem, .. } => rs_default_has_explicit_ty(elem),
        AstType::Named { name, .. } => name != "const char *" && name != "char *",
        _ => false,
    }
}

/// Collapse `ptr -> int -> ptr` casts in readable Rust mode into `ptr` or `ptr as *mut T`.
pub(crate) fn try_emit_rs_peeled_ptr_cast(
    w: &mut SourceWriter,
    expr: &AstExpr,
    expected: &AstType,
    ctx: &RsCtx<'_>,
    depth: usize,
) -> bool {
    let Some(p) = peel_to_rs_ptr(expr, ctx) else {
        return false;
    };
    if core::ptr::eq(p, expr) {
        return false;
    }
    let pty = ctx.effective_ty(p);
    let dst = crate::print_rs::format_rs_type(expected);
    if crate::print_rs::format_rs_type(&pty) == dst {
        crate::print_rs_expr::emit_rs_expr(w, p, ctx, depth + 1);
    } else if let AstType::Array { elem, .. } = &pty {
        crate::print_rs_expr::emit_rs_atom(w, p, ctx, depth + 1);
        let src_ptr = AstType::ptr((**elem).clone());
        emit_rs_ptr_cast_suffix(w, &src_ptr, expected);
    } else {
        crate::print_rs_expr::emit_rs_atom(w, p, ctx, depth + 1);
        emit_rs_ptr_cast_suffix(w, &pty, expected);
    }
    true
}

/// Return `(fmt_idx, hex_mask)` for a `printf`-family call so readable Rust prints `%x`/`%p`
/// integer literal arguments in hexadecimal.
pub(crate) fn rs_call_hex_arg_mask(name: &str, args: &[AstExpr]) -> (Option<usize>, u64) {
    let fi = crate::calls::variadic_fmt_arg_index(name);
    let mask = fi
        .and_then(|i| args.get(i))
        .and_then(|e| match &e.kind {
            AstExprKind::StrLit(s) => Some(crate::print_c_fmt::printf_hex_arg_mask(s)),
            _ => None,
        })
        .unwrap_or(0);
    (fi, mask)
}

/// Emit a direct readable Rust member-function-pointer call `((*cur).apply)(args...)`.
pub(crate) fn emit_rs_member_call(
    w: &mut SourceWriter,
    callee: &AstExpr,
    args: &[AstExpr],
    ctx: &RsCtx<'_>,
    depth: usize,
) {
    w.push_str("(");
    crate::print_rs_expr::emit_rs_expr(w, callee, ctx, depth + 1);
    w.push_str(")(");
    for (i, a) in args.iter().enumerate() {
        if i > 0 {
            w.push_str(", ");
            w.allow_break(1);
        }
        emit_rs_top_coerced(w, a, &ctx.effective_ty(a), ctx, depth);
    }
    w.push_str(")");
}

/// Return the Rust return type string for an indirect `extern "C" fn(...)` transmute signature.
pub(crate) fn rs_indirect_call_ret_ty(ret_ty: &AstType) -> String {
    if *ret_ty == AstType::Void {
        "()".to_string()
    } else if crate::print_rs::is_rs_int(ret_ty)
        || is_rs_ptr(ret_ty)
        || matches!(ret_ty, AstType::Float { .. })
    {
        crate::print_rs::format_rs_type(ret_ty)
    } else {
        "usize".to_string()
    }
}

/// Emit an indirect Rust `extern "C" fn(...)` transmute call.
pub(crate) fn emit_rs_indirect_call(
    w: &mut SourceWriter,
    callee: &AstExpr,
    args: &[AstExpr],
    ret_ty: &AstType,
    ctx: &RsCtx<'_>,
    depth: usize,
) {
    use core::fmt::Write as _;
    let param_list = vec!["usize"; args.len()].join(", ");
    let ret_s = rs_indirect_call_ret_ty(ret_ty);
    if !ctx.opts.exact_wrapping {
        let _ok = write!(
            w.buf,
            "(core::mem::transmute::<usize, unsafe extern \"C\" fn({param_list}) -> {ret_s}>("
        );
        w.advance_cursor_to_end();
        crate::print_rs_readable::emit_rs_clean_usize(w, callee, ctx, depth);
        w.push_str("))(");
        for (i, a) in args.iter().enumerate() {
            if i > 0 {
                w.push_str(", ");
                w.allow_break(1);
            }
            crate::print_rs_readable::emit_rs_clean_usize(w, a, ctx, depth);
        }
        w.push_str(")");
        return;
    }
    let _ok = write!(
        w.buf,
        "(core::mem::transmute::<usize, unsafe extern \"C\" fn({param_list}) -> {ret_s}>(("
    );
    w.advance_cursor_to_end();
    crate::print_rs_expr::emit_rs_coerced(w, callee, &AstType::uint(64), ctx, depth);
    w.push_str(") as usize))(");
    for (i, a) in args.iter().enumerate() {
        if i > 0 {
            w.push_str(", ");
            w.allow_break(1);
        }
        w.push_str("(");
        crate::print_rs_expr::emit_rs_coerced(w, a, &AstType::uint(64), ctx, depth);
        w.push_str(") as usize");
    }
    w.push_str(")");
}

/// Emit `expr` wrapped in at most one pair of outer balanced parentheses (used by `emit_rs_atom`
/// in readable mode to eliminate redundant `((expr))` stacking while preserving line-wrap breaks).
pub(crate) fn emit_rs_paren_once(
    w: &mut SourceWriter,
    expr: &AstExpr,
    ctx: &RsCtx<'_>,
    depth: usize,
) {
    let mut tmp = SourceWriter::new();
    tmp.enable_wrap(w.wrap_soft, w.wrap_hard);
    crate::print_rs_expr::emit_rs_expr(&mut tmp, expr, ctx, depth);
    let (inner, trimmed_left) = strip_outer_parens(&tmp.buf);
    w.push_str("(");
    let base_off = w.buf.len();
    w.push_str(inner);
    w.import_breaks_from(&tmp, trimmed_left, inner.len(), base_off);
    w.push_str(")");
}

/// Emit `expr` coerced to `expected` in readable Rust mode, eliding redundant parentheses while
/// **always** parenthesizing expressions of precedence `<= RustPrec::Cast` (or emitting a top-level
/// `as` cast) before `<`, `<=`, `<<` to avoid Rust's type-argument ambiguity.
pub(crate) fn emit_rs_prec(
    w: &mut SourceWriter,
    expr: &AstExpr,
    expected: &AstType,
    spec: PrecSpec,
    ctx: &RsCtx<'_>,
    depth: usize,
) {
    let mut tmp = SourceWriter::new();
    tmp.enable_wrap(w.wrap_soft, w.wrap_hard);
    emit_rs_coerced_hex(&mut tmp, expr, expected, ctx, spec.2, depth);
    let (inner, trimmed_left) = strip_outer_parens(&tmp.buf);
    let prec = emitted_prec(expr, expected, ctx);
    let has_as = has_top_level_as(inner);
    let is_postfix = !has_as && crate::print_rs_call::is_rs_postfix_str(inner);
    let need_paren = !is_postfix
        && (prec < spec.0
            || (has_as && spec.0 > RustPrec::Cast)
            || (spec.1 && (prec <= RustPrec::Cast || has_as)));
    if need_paren {
        w.push_str("(");
    }
    let base_off = w.buf.len();
    w.push_str(inner);
    w.import_breaks_from(&tmp, trimmed_left, inner.len(), base_off);
    if need_paren {
        w.push_str(")");
    }
}

/// Peel integer-width casts around a pointer-typed expression in readable Rust mode.
pub(crate) fn peel_to_rs_ptr<'a>(expr: &'a AstExpr, ctx: &RsCtx<'_>) -> Option<&'a AstExpr> {
    let mut cur = expr;
    for _ in 0..4 {
        let ty = ctx.effective_ty(cur);
        if is_rs_ptr(&ty) {
            return Some(cur);
        }
        match &cur.kind {
            AstExprKind::Cast { expr: inner, .. } => cur = inner,
            _ => return None,
        }
    }
    None
}

fn rs_value_bytes(ty: &AstType, depth: usize) -> Option<u64> {
    if depth > 8 {
        return None;
    }
    if ty.is_int_or_bool() || matches!(ty, AstType::Float { .. }) {
        Some(u64::from(ty.bit_width().clamp(8, 128) / 8))
    } else if let AstType::Array { elem, len } = ty {
        rs_value_bytes(elem, depth + 1)?.checked_mul(*len)
    } else {
        None
    }
}

pub(crate) fn rs_pointee_bytes(ty: &AstType) -> Option<u64> {
    match ty {
        AstType::Ptr { pointee, .. } | AstType::Array { elem: pointee, .. } => {
            rs_value_bytes(pointee, 0)
        }
        AstType::Named { name, .. } if name == "const char *" || name == "char *" => Some(1),
        _ => None,
    }
}

fn emit_rs_usize_offset(w: &mut SourceWriter, off: &AstExpr, ctx: &RsCtx<'_>, depth: usize) {
    crate::print_rs_readable::emit_rs_clean_usize(w, off, ctx, depth);
}

/// Emit readable Rust pointer arithmetic `ptr.add(k)` / `ptr.byte_add(off) as *mut T` instead of
/// `(((ptr) as usize as u64 + off) as usize as *mut T)`.
pub(crate) fn try_emit_rs_ptr_arith(
    w: &mut SourceWriter,
    expr: &AstExpr,
    expected: &AstType,
    ctx: &RsCtx<'_>,
    depth: usize,
) -> bool {
    use core::fmt::Write as _;
    let AstExprKind::Binary {
        op: op @ (AstBinaryOp::Add | AstBinaryOp::Sub),
        lhs,
        rhs,
    } = &expr.kind
    else {
        return false;
    };
    let (base, offset) = if let Some(b) = peel_to_rs_ptr(lhs, ctx)
        && peel_to_rs_ptr(rhs, ctx).is_none()
    {
        (b, rhs.as_ref())
    } else if *op == AstBinaryOp::Add
        && let Some(b) = peel_to_rs_ptr(rhs, ctx)
        && peel_to_rs_ptr(lhs, ctx).is_none()
    {
        (b, lhs.as_ref())
    } else {
        return false;
    };
    let bty = ctx.effective_ty(base);
    let elem_b = rs_pointee_bytes(&bty);
    let is_add = *op == AstBinaryOp::Add;
    let is_arr = matches!(bty, AstType::Array { .. });
    if is_arr {
        if let AstExprKind::Var(n) = &base.kind {
            w.push_str(&crate::print_rs::sanitize_rs_ident(n));
            w.push_str(".as_mut_ptr()");
        } else {
            return false;
        }
    } else {
        crate::print_rs_expr::emit_rs_atom(w, base, ctx, depth + 1);
    }
    let res_ptr_ty = match &bty {
        AstType::Array { elem, .. } => AstType::ptr((**elem).clone()),
        _ => bty.clone(),
    };
    // Fold `byte_ptr.add(idx << k).cast::<T>()` -> `byte_ptr.cast::<T>().add(idx)` when
    // `sizeof(T) == 1 << k` (`k in 1..=3`), mutability matches, and `idx << k` cannot overflow.
    if elem_b == Some(1)
        && is_add
        && let Some(dst_b) = rs_pointee_bytes(expected)
        && matches!(dst_b, 2 | 4 | 8)
        && let (AstType::Ptr { is_const: sc, .. }, AstType::Ptr { is_const: dc, .. }) =
            (&res_ptr_ty, expected)
        && sc == dc
        && let Some(idx_e) = match_non_overflow_scaled_idx(offset, dst_b, ctx)
    {
        emit_rs_ptr_cast_suffix(w, &res_ptr_ty, expected);
        w.push_str(".add(");
        emit_rs_usize_offset(w, idx_e, ctx, depth + 1);
        w.push_str(")");
        return true;
    }
    if elem_b == Some(1) {
        let sub_ok = !is_add && ptr_sub_in_bounds(base, offset, 1, ctx);
        w.push_str(if is_add {
            ".add("
        } else if sub_ok {
            ".sub("
        } else {
            ".wrapping_sub("
        });
        emit_rs_usize_offset(w, offset, ctx, depth + 1);
        w.push_str(")");
    } else if let (Some(eb), &AstExprKind::IntLit(v)) = (elem_b, &offset.kind)
        && eb > 0
        && v.is_multiple_of(u128::from(eb))
        && v <= u128::from(u32::MAX)
    {
        let cnt = v / u128::from(eb);
        let sub_ok = !is_add && ptr_sub_elems_in_bounds(base, cnt, ctx);
        let _ok = write!(
            w.buf,
            ".{}({cnt})",
            if is_add {
                "add"
            } else if sub_ok {
                "sub"
            } else {
                "wrapping_sub"
            },
        );
        w.advance_cursor_to_end();
    } else if let Some(eb) = elem_b
        && eb > 1
        && is_add
        && let Some(idx_e) = match_non_overflow_scaled_idx(offset, eb, ctx)
    {
        w.push_str(".add(");
        emit_rs_usize_offset(w, idx_e, ctx, depth + 1);
        w.push_str(")");
    } else if elem_b.is_none()
        && matches!(&bty, AstType::Ptr { pointee, .. } if matches!(pointee.as_ref(), AstType::Named { .. }))
        && matches!(offset.kind, AstExprKind::IntLit(1))
        && core::ptr::eq(base, lhs.as_ref())
        && matches!(base.kind, AstExprKind::Var(_))
        && !lhs.ty.is_ptr()
        && matches!(
            (&bty, expected),
            (AstType::Ptr { pointee: bp, .. }, AstType::Ptr { pointee: ep, .. })
                if crate::print_rs_expr::rs_types_same(bp, ep)
        )
    {
        let sub_ok = !is_add && ptr_sub_elems_in_bounds(base, 1, ctx);
        w.push_str(if is_add {
            ".add(1)"
        } else if sub_ok {
            ".sub(1)"
        } else {
            ".wrapping_sub(1)"
        });
    } else {
        w.push_str(if is_add {
            ".byte_add("
        } else {
            ".wrapping_byte_sub("
        });
        emit_rs_usize_offset(w, offset, ctx, depth + 1);
        w.push_str(")");
    }
    if !rs_types_same(&res_ptr_ty, expected) {
        emit_rs_ptr_cast_suffix(w, &res_ptr_ty, expected);
    }
    true
}

fn ptr_sub_elems_in_bounds(base: &AstExpr, cnt: u128, ctx: &RsCtx<'_>) -> bool {
    if let AstExprKind::Var(n) = &base.kind
        && let Some(&min_off) = ctx.ranges.ptr_min_off.get(n)
    {
        return cnt <= u128::from(min_off);
    }
    false
}

fn ptr_sub_in_bounds(base: &AstExpr, off: &AstExpr, eb: u64, ctx: &RsCtx<'_>) -> bool {
    if let AstExprKind::IntLit(v) = off.kind
        && eb > 0
        && v.is_multiple_of(u128::from(eb))
    {
        return ptr_sub_elems_in_bounds(base, v / u128::from(eb), ctx);
    }
    false
}

pub(crate) fn match_non_overflow_scaled_idx<'a>(
    off: &'a AstExpr,
    scale: u64,
    ctx: &RsCtx<'_>,
) -> Option<&'a AstExpr> {
    if scale < 2 {
        return None;
    }
    let peeled = crate::print_rs_readable::peel_unsigned_int_widening(off, ctx);
    let AstExprKind::Binary { op, lhs, rhs } = &peeled.kind else {
        return None;
    };
    let idx = match op {
        AstBinaryOp::Shl
            if scale.is_power_of_two()
                && matches!(rhs.kind, AstExprKind::IntLit(k) if k == u128::from(scale.trailing_zeros())) =>
        {
            lhs.as_ref()
        }
        AstBinaryOp::Mul if matches!(rhs.kind, AstExprKind::IntLit(k) if k == u128::from(scale)) => {
            lhs.as_ref()
        }
        _ => return None,
    };
    let pty = ctx.effective_ty(peeled);
    if !crate::print_rs::is_rs_int(&pty) || is_rs_ptr(&pty) {
        return None;
    }
    let (pw, ps) = ctx.int_bits_signed(&pty);
    if ps || pw > 64 {
        return None;
    }
    let max_idx = gndli_ir::bit_mask(pw) / u128::from(scale);
    let r = crate::print_rs_bounds::eval_urange_in(idx, pw, ctx, 0)?;
    (r.hi <= max_idx).then_some(idx)
}

/// Emit `.cast::<T>()` / `.cast_const()` / `.cast_mut()` when casting between raw pointers with
/// matching mutability or pointee in readable mode (falling back to ` as T` otherwise).
pub(crate) fn emit_rs_ptr_cast_suffix(w: &mut SourceWriter, src_ty: &AstType, dst_ty: &AstType) {
    let dst_s = crate::print_rs::format_rs_type(dst_ty);
    let norm = |t: &AstType| -> Option<(AstType, bool)> {
        match t {
            AstType::Ptr { pointee, is_const } => Some(((**pointee).clone(), *is_const)),
            AstType::Named { name, .. } if name == "const char *" => Some((AstType::uint(8), true)),
            AstType::Named { name, .. } if name == "char *" => Some((AstType::uint(8), false)),
            _ => None,
        }
    };
    if let (Some((sp, sc)), Some((dp, dc))) = (norm(src_ty), norm(dst_ty)) {
        let same_pt = rs_types_same(&sp, &dp);
        if same_pt && sc == dc {
            return;
        }
        if same_pt && sc != dc {
            w.push_str(if dc { ".cast_const()" } else { ".cast_mut()" });
            return;
        }
        if sc == dc {
            if dp == AstType::Void {
                w.push_str(".cast::<()>()");
            } else {
                w.push_str(".cast::<");
                w.push_str(&crate::print_rs::format_rs_type(&dp));
                w.push_str(">()");
            }
            return;
        }
    }
    w.push_str(" as ");
    w.push_str(&dst_s);
}

/// Emit readable pointer comparison `p1 == p2` (or `p1 as usize == p2 as usize` when pointee types
/// differ) instead of `(p1) as usize as u64 == (p2) as usize as u64`.
pub(crate) fn try_emit_rs_ptr_cmp(
    w: &mut SourceWriter,
    op: AstBinaryOp,
    lhs: &AstExpr,
    rhs: &AstExpr,
    ctx: &RsCtx<'_>,
    depth: usize,
) -> bool {
    let sym = match op {
        AstBinaryOp::Eq => "==",
        AstBinaryOp::Ne => "!=",
        AstBinaryOp::Lt => "<",
        AstBinaryOp::Le => "<=",
        AstBinaryOp::Gt => ">",
        AstBinaryOp::Ge => ">=",
        _ => return false,
    };
    let (Some(lp), Some(rp)) = (peel_to_rs_ptr(lhs, ctx), peel_to_rs_ptr(rhs, ctx)) else {
        // Also handle `ptr == ptr + off` where one side is a pointer-plus-offset integer expr
        // (e.g. `var_8 != stream.add(21)` instead of `var_8 as usize as u64 != (stream as usize as u64).wrapping_add(21)`).
        if let Some(lp) = peel_to_rs_ptr(lhs, ctx)
            && !matches!(ctx.effective_ty(lp), AstType::Array { .. })
        {
            let lt = ctx.effective_ty(lp);
            let mut tmp = SourceWriter::new();
            let rp_unwrapped = unwrap_int_cast(rhs, ctx);
            if try_emit_rs_ptr_arith(&mut tmp, rp_unwrapped, &lt, ctx, depth + 1) {
                crate::print_rs_expr::emit_rs_atom(w, lp, ctx, depth + 1);
                w.push_str(" ");
                w.push_str(sym);
                w.push_str(" ");
                w.push_str(&tmp.buf);
                return true;
            }
        }
        if let Some(rp) = peel_to_rs_ptr(rhs, ctx)
            && !matches!(ctx.effective_ty(rp), AstType::Array { .. })
        {
            let rt = ctx.effective_ty(rp);
            let mut tmp = SourceWriter::new();
            let lp_unwrapped = unwrap_int_cast(lhs, ctx);
            if try_emit_rs_ptr_arith(&mut tmp, lp_unwrapped, &rt, ctx, depth + 1) {
                let wrap =
                    matches!(op, AstBinaryOp::Lt | AstBinaryOp::Le) && has_top_level_as(&tmp.buf);
                if wrap {
                    w.push_str("(");
                }
                w.push_str(&tmp.buf);
                if wrap {
                    w.push_str(")");
                }
                w.push_str(" ");
                w.push_str(sym);
                w.push_str(" ");
                crate::print_rs_expr::emit_rs_atom(w, rp, ctx, depth + 1);
                return true;
            }
        }
        return false;
    };
    let lt = ctx.effective_ty(lp);
    let rt = ctx.effective_ty(rp);
    if matches!(lt, AstType::Array { .. }) || matches!(rt, AstType::Array { .. }) {
        return false;
    }
    let same = rs_types_same(&lt, &rt);
    if same {
        crate::print_rs_expr::emit_rs_atom(w, lp, ctx, depth + 1);
        w.push_str(" ");
        w.push_str(sym);
        w.push_str(" ");
        crate::print_rs_expr::emit_rs_atom(w, rp, ctx, depth + 1);
        return true;
    }
    let is_fn_addr = |e: &AstExpr| {
        matches!(&e.kind, AstExprKind::Unary { op: AstUnaryOp::AddrOf, arg }
            if matches!(&arg.kind, AstExprKind::Global { name, .. } if ctx.opts.fn_syms.contains(name)))
    };
    if !is_fn_addr(lp)
        && !is_fn_addr(rp)
        && !crate::print_rs_call::is_rs_null_ptr_expr(lp, 0, true)
        && !crate::print_rs_call::is_rs_null_ptr_expr(rp, 0, true)
        && let (
            AstType::Ptr {
                pointee: lpt,
                is_const: lc,
            },
            AstType::Ptr {
                pointee: rpt,
                is_const: rc,
            },
        ) = (&lt, &rt)
    {
        if lc == rc {
            crate::print_rs_call::emit_rs_postfix_or_paren(w, lp, ctx, depth + 1);
            w.push_str(" ");
            w.push_str(sym);
            w.push_str(" ");
            crate::print_rs_call::emit_rs_postfix_or_paren(w, rp, ctx, depth + 1);
            w.push_str(".cast()");
            return true;
        }
        if rs_types_same(lpt, rpt) {
            crate::print_rs_call::emit_rs_postfix_or_paren(w, lp, ctx, depth + 1);
            if !lc {
                w.push_str(".cast_const()");
            }
            w.push_str(" ");
            w.push_str(sym);
            w.push_str(" ");
            crate::print_rs_call::emit_rs_postfix_or_paren(w, rp, ctx, depth + 1);
            if !rc {
                w.push_str(".cast_const()");
            }
            return true;
        }
    }
    let l_null = crate::print_rs_call::is_rs_null_ptr_expr(lp, 0, false);
    let r_null = crate::print_rs_call::is_rs_null_ptr_expr(rp, 0, false);
    let wrap_lhs = !l_null && matches!(op, AstBinaryOp::Lt | AstBinaryOp::Le);
    if l_null {
        w.push_str("0usize");
    } else {
        if wrap_lhs {
            w.push_str("(");
        }
        crate::print_rs_expr::emit_rs_atom(w, lp, ctx, depth + 1);
        w.push_str(" as usize");
        if wrap_lhs {
            w.push_str(")");
        }
    }
    w.push_str(" ");
    w.push_str(sym);
    w.push_str(" ");
    if r_null {
        w.push_str("0usize");
    } else {
        crate::print_rs_expr::emit_rs_atom(w, rp, ctx, depth + 1);
        w.push_str(" as usize");
    }
    true
}

fn unwrap_int_cast<'a>(mut e: &'a AstExpr, ctx: &RsCtx<'_>) -> &'a AstExpr {
    use crate::print_rs::{is_rs_int, rs_int_bits_signed};
    for _ in 0..4 {
        if let AstExprKind::Cast { target, expr: inn } = &e.kind
            && is_rs_int(target)
        {
            let tb = rs_int_bits_signed(target).0;
            let it = ctx.effective_ty(inn);
            let non_narrow = tb >= 64 && (!is_rs_int(&it) || tb >= rs_int_bits_signed(&it).0);
            if non_narrow {
                e = inn;
                continue;
            }
        }
        break;
    }
    e
}

/// Collect variable names that are reassigned or mutably borrowed in `stmts` (for dead-`mut`
/// elimination in readable Rust output).
pub(crate) fn collect_mutated_rs_vars(
    stmts: &[crate::rust_goto_lower::RsStmt],
    env: &std::collections::BTreeMap<String, AstType>,
) -> std::collections::BTreeSet<String> {
    use crate::rust_goto_lower::RsStmt;
    let mut out = std::collections::BTreeSet::new();
    for (n, ty) in env {
        if matches!(ty, AstType::Array { .. }) {
            out.insert(n.clone());
        }
    }
    fn mark_lhs(e: &AstExpr, out: &mut std::collections::BTreeSet<String>) {
        match &e.kind {
            AstExprKind::Var(n) => {
                out.insert(n.clone());
            }
            AstExprKind::Member { base, is_arrow, .. } if !is_arrow => mark_lhs(base, out),
            AstExprKind::Index { base, .. }
                if matches!(base.kind, AstExprKind::Var(_))
                    && matches!(base.ty, AstType::Array { .. }) =>
            {
                mark_lhs(base, out);
            }
            _ => {}
        }
    }
    fn walk_e(e: &AstExpr, out: &mut std::collections::BTreeSet<String>, d: usize) {
        if d > 256 {
            return;
        }
        match &e.kind {
            AstExprKind::Unary {
                op: AstUnaryOp::AddrOf,
                arg,
            } => {
                mark_lhs(arg, out);
                walk_e(arg, out, d + 1);
            }
            AstExprKind::Unary { arg, .. }
            | AstExprKind::Cast { expr: arg, .. }
            | AstExprKind::Member { base: arg, .. } => walk_e(arg, out, d + 1),
            AstExprKind::Binary { lhs, rhs, .. } => {
                walk_e(lhs, out, d + 1);
                walk_e(rhs, out, d + 1);
            }
            AstExprKind::Index { base, index } => {
                walk_e(base, out, d + 1);
                walk_e(index, out, d + 1);
            }
            AstExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                walk_e(cond, out, d + 1);
                walk_e(then_expr, out, d + 1);
                walk_e(else_expr, out, d + 1);
            }
            AstExprKind::Call { callee, args, .. } => {
                walk_e(callee, out, d + 1);
                for a in args {
                    walk_e(a, out, d + 1);
                }
            }
            _ => {}
        }
    }
    fn walk_s(stmts: &[RsStmt], out: &mut std::collections::BTreeSet<String>, d: usize) {
        if d > 256 {
            return;
        }
        for s in stmts {
            match s {
                RsStmt::Expr(e) | RsStmt::Return(Some(e)) => walk_e(e, out, 0),
                RsStmt::Assign { lhs, rhs } => {
                    mark_lhs(lhs, out);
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
                RsStmt::ForRange {
                    start, end, body, ..
                } => {
                    walk_e(start, out, 0);
                    walk_e(end, out, 0);
                    walk_s(body, out, d + 1);
                }
                RsStmt::While { cond, body } | RsStmt::DoWhile { body, cond } => {
                    walk_e(cond, out, 0);
                    walk_s(body, out, d + 1);
                }
                RsStmt::Block(b)
                | RsStmt::LabeledBlock { body: b, .. }
                | RsStmt::LabeledLoop { body: b, .. } => {
                    walk_s(b, out, d + 1);
                }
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

/// Format a NUL-terminated string literal using strictly valid Rust Edition 2024 `c"...".as_ptr()`
/// escapes (no C-only `\a`/`\b`/`\v`/`\f`, no adjacent-literal splits; falls back to
/// `b"...\0".as_ptr()` when `s` contains an embedded NUL byte).
pub(crate) fn format_rs_readable_cstr(s: &str) -> String {
    use core::fmt::Write as _;
    let has_nul = s.as_bytes().contains(&0);
    let mut out = String::with_capacity(s.len() + 16);
    out.push_str(if has_nul { "b\"" } else { "c\"" });
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0' => out.push_str("\\0"),
            c if (c as u32) < 0x20 || c == '\u{7f}' => {
                let _ok = write!(out, "\\x{:02x}", c as u32);
            }
            c if has_nul && !c.is_ascii() => {
                let mut buf = [0u8; 4];
                for &b in c.encode_utf8(&mut buf).as_bytes() {
                    let _ok = write!(out, "\\x{b:02x}");
                }
            }
            c => out.push(c),
        }
    }
    if has_nul {
        out.push_str("\\0\".as_ptr().cast::<core::ffi::c_char>()");
    } else {
        out.push_str("\".as_ptr()");
    }
    out
}

/// Return `true` when `expr` is `&arr[k]` with `k >= len` on a fixed-size array `arr: [T; len]`,
/// emitting UB-free `arr.as_mut_ptr().wrapping_add(k)` in Rust instead of `&raw mut arr[len]`.
pub(crate) fn try_emit_rs_oob_array_addr(
    w: &mut SourceWriter,
    arg: &AstExpr,
    ctx: &RsCtx<'_>,
) -> bool {
    use core::fmt::Write as _;
    let AstExprKind::Index { base, index } = &arg.kind else {
        return false;
    };
    let AstExprKind::IntLit(k) = index.kind else {
        return false;
    };
    let AstType::Array { len, .. } = ctx.effective_ty(base) else {
        return false;
    };
    if k < u128::from(len) {
        return false;
    }
    if let AstExprKind::Var(n) = &base.kind {
        let _ok = write!(
            w.buf,
            "{}.as_mut_ptr().wrapping_add({k})",
            crate::print_rs::sanitize_rs_ident(n)
        );
        w.advance_cursor_to_end();
        return true;
    }
    false
}
