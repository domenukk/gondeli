// SPDX-License-Identifier: MIT OR Apache-2.0
//! C11 cast, pointer-classification, and coercion helpers for [`crate::print_c`].

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstStmt, AstStmtKind, AstSwitchArm, AstType, AstUnaryOp,
};
use crate::print_c::{emit_c_expr, format_c_type};
use crate::print_c_fmt::{
    IntFmtCtx, PREC_ADD, PREC_UNARY, body_always_returns, format_c_int_ctx, is_byte_ptr_or_array,
    scaled_int_ptr_offset,
};
use crate::source_map::SourceWriter;

/// Return `true` when an explicit integer cast `(target)inner` is redundant in readable C11
/// mode (identical emitted type on a non-literal, non-`Var` operand; `Var` nodes are excluded
/// because display passes can retype declarations without updating every `Var.ty` reference).
pub(crate) fn is_redundant_c_int_cast(target: &AstType, inner: &AstExpr) -> bool {
    if target.is_ptr()
        || !target.is_int_or_bool()
        || inner.ty.is_ptr()
        || !inner.ty.is_int_or_bool()
        || matches!(inner.kind, AstExprKind::IntLit(_) | AstExprKind::Var(_))
        || *target == AstType::Bool
    {
        return false;
    }
    if format_c_type(target) != format_c_type(&inner.ty) {
        return false;
    }
    // For sub-`int` widths (`< 32`), C integer promotions widen arithmetic/bitwise/unary results
    // to `int`, so `(uint16_t)(a + b)` truncates overflow and MUST be preserved.
    if target.bit_width() < 32 {
        return is_exact_width_c_leaf(inner);
    }
    true
}

fn is_exact_width_c_leaf(e: &AstExpr) -> bool {
    matches!(
        e.kind,
        AstExprKind::Var(_)
            | AstExprKind::Member { .. }
            | AstExprKind::Index { .. }
            | AstExprKind::Call { .. }
            | AstExprKind::Unary {
                op: AstUnaryOp::Deref,
                ..
            }
    )
}

/// Peel a redundant cast around `expr` in C assignment/initializer/return/argument position
/// (where C implicitly converts integer operands of equal or narrower width, and comparison
/// results `0`/`1` fit any integer width).
pub(crate) fn peel_redundant_c_coerced_cast<'a>(
    mut expr: &'a AstExpr,
    expected: &AstType,
) -> &'a AstExpr {
    if expected.is_ptr() || !expected.is_int_or_bool() || *expected == AstType::Bool {
        return expr;
    }
    // Peel chained integer casts around a boolean / comparison result (`0` or `1` fits any int).
    {
        let mut cur = expr;
        let mut peeled = false;
        while let AstExprKind::Cast { target, expr: inn } = &cur.kind {
            if !target.is_ptr() && target.is_int_or_bool() {
                cur = inn;
                peeled = true;
            } else {
                break;
            }
        }
        if peeled
            && (matches!(cur.kind, AstExprKind::BoolLit(_))
                || matches!(cur.kind, AstExprKind::Binary { op, .. } if op.is_boolean())
                || matches!(
                    cur.kind,
                    AstExprKind::Unary {
                        op: AstUnaryOp::LogNot,
                        ..
                    }
                ))
        {
            return cur;
        }
    }
    if let AstExprKind::Cast { target, expr: inn } = &expr.kind
        && *target == *expected
        && !inn.ty.is_ptr()
        && inn.ty.is_int_or_bool()
    {
        // C11 §6.3.1.3p2: conversion of any integer to an unsigned integer type is exact mod 2^N.
        if matches!(expected, AstType::Int { signed: false, .. })
            || (is_exact_width_c_leaf(inn) && expected.bit_width() >= inn.ty.bit_width())
        {
            expr = inn;
        }
    }
    expr
}

/// Peel an unsigned/signed widening cast on a `switch` selector (`switch ((uint32_t)u8_x)` ->
/// `switch (u8_x)`) only when `inner` is an exact-width leaf (for `ib < 32`) and every `case`
/// label fits cleanly inside `inner.ty`'s signed/unsigned domain (C11 §6.8.4.2p5).
pub(crate) fn peel_c_switch_selector<'a>(expr: &'a AstExpr, arms: &[AstSwitchArm]) -> &'a AstExpr {
    if let AstExprKind::Cast { target, expr: inn } = &expr.kind
        && let AstType::Int {
            bits: tb,
            signed: ts,
        } = *target
        && let AstType::Int {
            bits: ib,
            signed: is_,
        } = inn.ty
        && tb >= ib
        && (ts == is_ || (!is_ && ib < tb))
        && (ib >= 32 || is_exact_width_c_leaf(inn))
        && arms.iter().all(|a| {
            a.values
                .iter()
                .all(|&v| case_fits_int_domain(v, tb, ts, ib, is_))
        })
    {
        return inn;
    }
    expr
}

fn case_fits_int_domain(val: u128, tb: u16, ts: bool, ib: u16, is_: bool) -> bool {
    if tb == 0 || ib == 0 || tb > 128 || ib > 128 {
        return false;
    }
    let masked = val & gndli_ir::bit_mask(tb);
    if !is_ {
        if ts && gndli_ir::sext_u128(masked, tb) < 0 {
            return false;
        }
        masked <= gndli_ir::bit_mask(ib)
    } else {
        let sv = if ts {
            gndli_ir::sext_u128(masked, tb)
        } else if masked <= i128::MAX as u128 {
            masked as i128
        } else {
            return false;
        };
        let max_i = i128::MAX >> (128 - ib);
        let min_i = -max_i - 1;
        (min_i..=max_i).contains(&sv)
    }
}

pub(crate) fn try_emit_c_rd_helper(w: &mut SourceWriter, a: &AstExpr, depth: usize) -> bool {
    if !w.unaligned
        || !matches!(
            a.kind,
            AstExprKind::Unary {
                op: AstUnaryOp::Deref,
                ..
            } | AstExprKind::Index { .. }
        )
    {
        return false;
    }
    let Some(ut) = crate::print_c_fmt::unaligned_c_scalar(&a.ty) else {
        return false;
    };
    // Returning a plain scalar from a `static inline` helper strips GCC's `aligned(1)` variant
    // attribute, avoiding GCC 15 AArch64 ABI ICEs.
    w.push_str("gndli_rd_");
    w.push_str(ut.trim_end_matches("_u").trim_start_matches("gndli_"));
    w.push_str("(&(");
    emit_c_expr(w, a, 0, depth);
    w.push_str("))");
    true
}

/// Collect variables whose single consistent declared type across parameters, hoisted locals,
/// and inline `VarDecl`s is unsigned `uint8_t` or `uint16_t` (excluding shadowed names with
/// differing types so `peel_c_subint_promo` is immune to stale `Var.ty`).
pub(crate) fn collect_safe_subint_vars(
    func: &crate::ast::AstFunc,
) -> std::collections::BTreeMap<String, u16> {
    use std::collections::{BTreeMap, BTreeSet};
    if !crate::display_ptr_opt::ast_within_depth(&func.body) {
        return BTreeMap::new();
    }
    let mut seen: BTreeMap<String, Option<u16>> = BTreeMap::new();
    let mut conflict: BTreeSet<String> = BTreeSet::new();
    let mut record = |name: &str, ty: &AstType| {
        let bits = match ty {
            AstType::Int {
                bits: b @ (8 | 16),
                signed: false,
            } => Some(*b),
            _ => None,
        };
        if let Some(prev) = seen.get(name) {
            if *prev != bits {
                conflict.insert(name.to_string());
            }
        } else {
            seen.insert(name.to_string(), bits);
        }
    };
    for p in &func.params {
        record(&p.name, &p.ty);
    }
    for l in &func.locals {
        record(&l.name, &l.ty);
    }
    crate::display_refine::walk_stmts(&func.body, 0, &mut |s| {
        if let crate::ast::AstStmtKind::VarDecl { var, .. } = &s.kind {
            record(&var.name, &var.ty);
        }
    });
    seen.into_iter()
        .filter_map(|(k, v)| (!conflict.contains(&k)).then_some(v?).map(|b| (k, b)))
        .collect()
}

fn verified_subint_bits(
    e: &AstExpr,
    safe_vars: &std::collections::BTreeMap<String, u16>,
) -> Option<u16> {
    let AstType::Int {
        bits: ib @ (8 | 16),
        signed: false,
    } = e.ty
    else {
        return None;
    };
    if !is_exact_width_c_leaf(e) {
        return None;
    }
    if let AstExprKind::Var(n) = &e.kind
        && safe_vars.get(n).copied() != Some(ib)
    {
        return None;
    }
    Some(ib)
}

fn is_nonneg_u_lit(e: &AstExpr) -> bool {
    matches!(e.kind, AstExprKind::IntLit(v) if !matches!(e.ty, AstType::Int { signed: true, .. }) && v <= i32::MAX as u128)
}

/// Return `true` when `e` is provably in `0..=i32::MAX` (never negative, never shifting into the
/// sign bit) so promoting `(uint32_t)u8`/`u16` to C11 signed `int` preserves exact value and UB
/// freedom when consumed by a non-sign-sensitive parent (array index or scalar assignment).
pub(crate) fn is_nonneg_i32_expr(
    e: &AstExpr,
    safe_vars: &std::collections::BTreeMap<String, u16>,
    d: usize,
) -> bool {
    if d > 8 {
        return false;
    }
    match &e.kind {
        AstExprKind::IntLit(_) => is_nonneg_u_lit(e),
        AstExprKind::BoolLit(_) => true,
        AstExprKind::Cast {
            target:
                AstType::Int {
                    bits: 32 | 64,
                    signed: false,
                },
            expr: inn,
        } => verified_subint_bits(inn, safe_vars).is_some(),
        AstExprKind::Binary { op, lhs, rhs } => match op {
            AstBinaryOp::BitAnd => {
                (is_nonneg_u_lit(rhs) && is_nonneg_i32_expr(lhs, safe_vars, d + 1))
                    || (is_nonneg_u_lit(lhs) && is_nonneg_i32_expr(rhs, safe_vars, d + 1))
                    || (is_nonneg_i32_expr(lhs, safe_vars, d + 1)
                        && is_nonneg_i32_expr(rhs, safe_vars, d + 1))
            }
            AstBinaryOp::BitOr | AstBinaryOp::BitXor => {
                is_nonneg_i32_expr(lhs, safe_vars, d + 1)
                    && is_nonneg_i32_expr(rhs, safe_vars, d + 1)
            }
            AstBinaryOp::Shr => {
                matches!(rhs.kind, AstExprKind::IntLit(k) if (1..=31).contains(&k))
                    && is_nonneg_i32_expr(lhs, safe_vars, d + 1)
            }
            AstBinaryOp::Shl => {
                let ib = match &lhs.kind {
                    AstExprKind::Cast {
                        target:
                            AstType::Int {
                                bits: 32 | 64,
                                signed: false,
                            },
                        expr: inn,
                    } => verified_subint_bits(inn, safe_vars),
                    _ => verified_subint_bits(lhs, safe_vars),
                };
                if let (Some(ib), AstExprKind::IntLit(k)) = (ib, &rhs.kind) {
                    (1..=if ib == 8 { 22 } else { 14 }).contains(k)
                } else {
                    false
                }
            }
            _ => false,
        },
        _ => verified_subint_bits(e, safe_vars).is_some(),
    }
}

/// Peel redundant `(uint32_t)` widening casts on unsigned sub-`int` operands (`uint8_t`/`uint16_t`)
/// in readable C11 contexts: always safe for comparisons (whose C11 result is `int`) against
/// verified unsigned `uint8_t`/`uint16_t` or non-negative `int` literals; for shifts/bitwise,
/// enabled ONLY when `allow_int_result` is true (verified by `is_nonneg_i32_expr` at a safe outer
/// site such as an array index or direct scalar assignment/return).
pub(crate) fn peel_c_subint_promo<'a>(
    op: AstBinaryOp,
    expr: &'a AstExpr,
    peer: &AstExpr,
    allow_int_result: bool,
    safe_vars: &std::collections::BTreeMap<String, u16>,
) -> &'a AstExpr {
    let AstExprKind::Cast {
        target: AstType::Int {
            bits: 32 | 64,
            signed: false,
        },
        expr: inn,
    } = &expr.kind
    else {
        return expr;
    };
    let Some(ib) = verified_subint_bits(inn, safe_vars) else {
        return expr;
    };
    let peer_safe = || is_nonneg_u_lit(peer) || verified_subint_bits(peer, safe_vars).is_some();
    match op {
        AstBinaryOp::Eq
        | AstBinaryOp::Ne
        | AstBinaryOp::Lt
        | AstBinaryOp::Le
        | AstBinaryOp::Gt
        | AstBinaryOp::Ge
            if peer_safe() =>
        {
            inn
        }
        AstBinaryOp::Shr
            if allow_int_result
                && matches!(peer.kind, AstExprKind::IntLit(k) if (1..=31).contains(&k)) =>
        {
            inn
        }
        AstBinaryOp::Shl
            if allow_int_result
                && matches!(peer.kind, AstExprKind::IntLit(k) if (1..=if ib == 8 { 22 } else { 14 }).contains(&k)) =>
        {
            inn
        }
        AstBinaryOp::BitAnd | AstBinaryOp::BitOr | AstBinaryOp::BitXor
            if allow_int_result && peer_safe() =>
        {
            inn
        }
        _ => expr,
    }
}

pub(crate) fn emit_c_lit_or_expr(
    w: &mut SourceWriter,
    expr: &AstExpr,
    ctx: crate::print_c_fmt::IntFmtCtx,
    parent_prec: u8,
    depth: usize,
) {
    if let AstExprKind::IntLit(val) = expr.kind {
        w.allow_subint_promo = false;
        w.push_str(&crate::print_c_fmt::format_c_int_ctx(val, &expr.ty, ctx));
    } else {
        emit_c_expr(w, expr, parent_prec, depth);
    }
}

pub(crate) fn peel_subint_for_writer<'a>(
    w: &SourceWriter,
    op: AstBinaryOp,
    expr: &'a AstExpr,
    peer: &AstExpr,
    allow_int_result: bool,
) -> &'a AstExpr {
    if w.unaligned {
        expr
    } else {
        peel_c_subint_promo(op, expr, peer, allow_int_result, &w.safe_subint_vars)
    }
}

pub(crate) fn is_null_int(expr: &AstExpr) -> bool {
    matches!(expr.kind, AstExprKind::IntLit(0))
}

pub(crate) fn is_direct_byte_ptr_arith(op: AstBinaryOp, lhs: &AstExpr, rhs: &AstExpr) -> bool {
    is_direct_byte_ptr_arith_mode(op, lhs, rhs, false)
}

pub(crate) fn is_direct_byte_ptr_arith_mode(
    op: AstBinaryOp,
    lhs: &AstExpr,
    rhs: &AstExpr,
    allow_dyn_sub: bool,
) -> bool {
    if !matches!(op, AstBinaryOp::Add | AstBinaryOp::Sub) {
        return false;
    }
    if expr_yields_c_ptr(rhs) || !expr_yields_c_ptr(lhs) {
        return false;
    }
    if matches!(
        lhs.kind,
        AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            ..
        }
    ) {
        return false;
    }
    if is_byte_ptr_or_array(&lhs.ty) {
        return match rhs.kind {
            AstExprKind::IntLit(v) => v <= 0x1_0000_0000,
            _ => {
                op == AstBinaryOp::Add
                    || (allow_dyn_sub
                        && op == AstBinaryOp::Sub
                        && rhs.ty.is_int_or_bool()
                        && !rhs.ty.is_ptr())
            }
        };
    }
    scaled_int_ptr_offset(op, &lhs.ty, rhs).is_some()
}

pub(crate) fn expr_yields_c_ptr(expr: &AstExpr) -> bool {
    match &expr.kind {
        AstExprKind::StrLit(_) => true,
        AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            ..
        } => true,
        AstExprKind::Cast { target, .. } => target.is_ptr(),
        AstExprKind::Binary { op, lhs, rhs } => is_direct_byte_ptr_arith(*op, lhs, rhs),
        _ => expr.ty.is_ptr() || matches!(expr.ty, AstType::Array { .. }),
    }
}

/// Return `true` when `lhs` is a dereference/index into a `char *` or `char[N]` buffer (so
/// assigning printable ASCII or `0` renders as `'='` / `'\0'` in readable C11 mode).
pub(crate) fn is_char_lvalue(lhs: &AstExpr) -> bool {
    fn is_char_base(t: &AstType) -> bool {
        matches!(t, AstType::Named { name, .. } if name == "char *" || name == "const char *")
            || matches!(t, AstType::Array { elem, .. } if matches!(elem.as_ref(), AstType::Named { name, .. } if name == "char"))
    }
    fn expr_is_char_ptr(e: &AstExpr, d: usize) -> bool {
        if d > 8 {
            return false;
        }
        if is_char_base(&e.ty) {
            return true;
        }
        match &e.kind {
            AstExprKind::Cast {
                target: AstType::Ptr { pointee, .. },
                expr: inn,
            } if matches!(pointee.as_ref(), AstType::Int { bits: 8, .. }) => {
                expr_is_char_ptr(inn, d + 1)
            }
            AstExprKind::Binary {
                op: AstBinaryOp::Add | AstBinaryOp::Sub,
                lhs,
                rhs,
            } => expr_is_char_ptr(lhs, d + 1) || expr_is_char_ptr(rhs, d + 1),
            _ => false,
        }
    }
    match &lhs.kind {
        AstExprKind::Index { base, .. } => expr_is_char_ptr(base, 0),
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg,
        } => expr_is_char_ptr(arg, 0),
        _ => false,
    }
}

/// Emit a P-Code-exact guarded variable shift in `unaligned` (exported TU) mode when `rhs` is not
/// provably masked below `width` (e.g. ARM `lsl`/`lsr` where shift `>= 32` yields `0` instead of
/// C11 UB / x86 `mod 32` masking). Returns `true` if emitted.
pub(crate) fn try_emit_guarded_var_shift(
    w: &mut SourceWriter,
    op: AstBinaryOp,
    lhs: &AstExpr,
    rhs: &AstExpr,
    res_ty: &AstType,
    depth: usize,
) -> bool {
    const MAX_GUARDED_SHIFT_RHS_NODES: usize = 16;
    const MAX_GUARDED_SHIFT_RHS_DEPTH: usize = 6;
    fn rhs_small_and_shift_free(e: &AstExpr, budget: &mut usize, d: usize) -> bool {
        if d > MAX_GUARDED_SHIFT_RHS_DEPTH || *budget == 0 {
            return false;
        }
        *budget -= 1;
        if matches!(
            e.kind,
            AstExprKind::Binary {
                op: AstBinaryOp::Shl | AstBinaryOp::Shr,
                ..
            }
        ) {
            return false;
        }
        let mut ok = true;
        crate::display_refine::for_each_child_expr(e, &mut |c| {
            if ok && !rhs_small_and_shift_free(c, budget, d + 1) {
                ok = false;
            }
        });
        ok
    }
    if !w.unaligned
        || !matches!(op, AstBinaryOp::Shl | AstBinaryOp::Shr)
        || matches!(rhs.kind, AstExprKind::IntLit(_))
        || res_ty.is_ptr()
        || !res_ty.is_int_or_bool()
        || expr_yields_c_ptr(lhs)
        || expr_yields_c_ptr(rhs)
        || !rhs.is_pure()
    {
        return false;
    }
    let mut budget = MAX_GUARDED_SHIFT_RHS_NODES;
    if !rhs_small_and_shift_free(rhs, &mut budget, 0) {
        return false;
    }
    let width = res_ty.bit_width();
    if width != 32 && width != 64 {
        return false;
    }
    if let AstExprKind::Binary {
        op: AstBinaryOp::BitAnd,
        rhs: rm,
        ..
    } = &rhs.kind
        && matches!(rm.kind, AstExprKind::IntLit(m) if m < u128::from(width))
    {
        return false;
    }
    let is_signed_shr =
        op == AstBinaryOp::Shr && matches!(lhs.ty, AstType::Int { signed: true, .. });
    if is_signed_shr {
        return false;
    }
    let (ut, zero, sym) = match (width, op) {
        (32, AstBinaryOp::Shl) => ("uint32_t", "0U", "<<"),
        (32, _) => ("uint32_t", "0U", ">>"),
        (_, AstBinaryOp::Shl) => ("uint64_t", "0ULL", "<<"),
        _ => ("uint64_t", "0ULL", ">>"),
    };
    w.push_str("((uint64_t)(");
    emit_c_expr(w, rhs, 0, depth + 1);
    w.push_str(&format!(") >= {width}ULL ? {zero} : (({ut})("));
    emit_c_expr(w, lhs, 0, depth + 1);
    w.push_str(&format!(") {sym} (uint32_t)("));
    emit_c_expr(w, rhs, 0, depth + 1);
    w.push_str(")))");
    true
}

/// Return `true` when `child` of a bitwise op may drop `(uint32_t)`/`(uint64_t)` sub-`int`
/// widening casts safely: either the parent already accepts a non-negative `int` (`allow_subint`),
/// or `peer` is guaranteed to remain an unsigned 32/64-bit operand (not itself peeled to `int`),
/// so C11 usual arithmetic conversions immediately promote `child`'s non-negative `int` back to
/// `uint32_t`/`uint64_t` with identical value and zero UB.
pub(crate) fn can_promo_bitwise_child(
    w: &SourceWriter,
    allow_subint: bool,
    child: &AstExpr,
    peer: &AstExpr,
) -> bool {
    if allow_subint {
        return true;
    }
    !w.unaligned
        && !child.ty.is_ptr()
        && child.ty.is_int_or_bool()
        && matches!(
            peer.ty,
            AstType::Int {
                signed: false,
                bits: 32 | 64
            }
        )
        && peer.ty.bit_width() >= child.ty.bit_width()
        && !matches!(peer.kind, AstExprKind::IntLit(_))
        && !is_nonneg_i32_expr(peer, &w.safe_subint_vars, 0)
        && is_nonneg_i32_expr(child, &w.safe_subint_vars, 0)
}

/// Emit a C11 `Call` expression (direct, member-vtable in readable mode, or indirect).
pub(crate) fn emit_c_call(w: &mut SourceWriter, callee: &AstExpr, args: &[AstExpr], depth: usize) {
    use crate::print_c_fmt::PREC_POSTFIX;
    let is_direct = matches!(callee.kind, AstExprKind::Global { .. })
        || (!w.unaligned && matches!(callee.kind, AstExprKind::Member { .. }));
    if is_direct {
        emit_c_expr(w, callee, PREC_POSTFIX, depth + 1);
        w.push_str("(");
        let fmt_idx_opt = match &callee.kind {
            AstExprKind::Global { name, .. } => crate::calls::variadic_fmt_arg_index(name),
            _ => None,
        };
        let is_var_fmt = fmt_idx_opt.is_some();
        let fmt_str = fmt_idx_opt
            .and_then(|fi| args.get(fi))
            .and_then(|e| match &e.kind {
                AstExprKind::StrLit(s) => Some(s.as_str()),
                _ => None,
            });
        let hex_mask = fmt_str.map_or(0, crate::print_c_fmt::printf_hex_arg_mask);
        let u32_mask = fmt_str.map_or(0, crate::display_type_opt::printf_u32_arg_mask);
        for (idx, a) in args.iter().enumerate() {
            if idx > 0 {
                w.push_str(", ");
                w.allow_break(1);
            }
            if try_emit_c_rd_helper(w, a, depth + 1) {
                continue;
            }
            let fmt_bit = fmt_idx_opt
                .and_then(|fi| (idx > fi && (idx - fi - 1) < 64).then(|| 1u64 << (idx - fi - 1)));
            let is_hex_arg = fmt_bit.is_some_and(|b| (hex_mask & b) != 0);
            let is_u32_arg = !w.unaligned && fmt_bit.is_some_and(|b| (u32_mask & b) != 0);
            if is_u32_arg
                && let AstExprKind::IntLit(v) = a.kind
                && v <= u128::from(u32::MAX)
                && !matches!(a.ty, AstType::Int { signed: true, .. })
            {
                w.push_str(&crate::print_c_fmt::format_c_int_ctx(
                    v,
                    &AstType::uint(32),
                    IntFmtCtx {
                        allow_unsuffixed: true,
                        in_bitwise: is_hex_arg,
                        in_eq_byte: false,
                    },
                ));
                continue;
            }
            emit_c_lit_or_expr(
                w,
                a,
                IntFmtCtx {
                    allow_unsuffixed: !is_var_fmt,
                    in_bitwise: is_hex_arg,
                    in_eq_byte: false,
                },
                0,
                depth + 1,
            );
        }
        w.push_str(")");
    } else if args.is_empty() {
        w.push_str("((uintptr_t (*)(void))(uintptr_t)");
        emit_c_expr(w, callee, PREC_UNARY, depth + 1);
        w.push_str(")()");
    } else {
        w.push_str("((uintptr_t (*)(uintptr_t, ...))(uintptr_t)");
        emit_c_expr(w, callee, PREC_UNARY, depth + 1);
        w.push_str(")(");
        for (idx, a) in args.iter().enumerate() {
            if idx > 0 {
                w.push_str(", ");
                w.allow_break(1);
            }
            w.push_str("(uintptr_t)");
            if !try_emit_c_rd_helper(w, a, depth + 1) {
                emit_c_expr(w, a, PREC_UNARY, depth + 1);
            }
        }
        w.push_str(")");
    }
}

pub(crate) fn emit_c_coerced(w: &mut SourceWriter, expr: &AstExpr, expected: &AstType) {
    let expr = if w.unaligned {
        expr
    } else {
        peel_redundant_c_coerced_cast(expr, expected)
    };
    let e_ptr = expr_yields_c_ptr(expr);
    let is_null = is_null_int(expr);
    crate::print_c_fmt::emit_c_coerced_helper(w, expr, expected, e_ptr, is_null, |w, e, p| {
        if !w.unaligned
            && expected.is_int_or_bool()
            && !expected.is_ptr()
            && is_nonneg_i32_expr(e, &w.safe_subint_vars, 0)
        {
            w.allow_subint_promo = true;
        }
        emit_c_expr(w, e, p, 0);
        w.allow_subint_promo = false;
    });
}

pub(crate) fn is_coerced_ptr_compatible(expected: &AstType, expr: &AstExpr) -> bool {
    if expected == &expr.ty {
        return true;
    }
    let inner = match &expr.kind {
        AstExprKind::Cast { expr: inn, .. } => inn.as_ref(),
        _ => expr,
    };
    if let AstExprKind::Binary {
        op: AstBinaryOp::Add | AstBinaryOp::Sub,
        lhs,
        rhs,
    } = &inner.kind
        && (is_byte_ptr_or_array(&lhs.ty)
            || scaled_int_ptr_offset(AstBinaryOp::Add, &lhs.ty, rhs).is_some())
        && expected == &lhs.ty
    {
        return true;
    }
    is_redundant_c_ptr_cast(expected, expr, true)
}

pub(crate) fn is_redundant_c_ptr_cast(target: &AstType, inner: &AstExpr, is_ptr: bool) -> bool {
    if !is_ptr {
        return false;
    }
    match (target, &inner.ty) {
        (AstType::Ptr { pointee: tp, .. }, AstType::Ptr { pointee: ip, .. })
            if format_c_type(tp) == format_c_type(ip) =>
        {
            matches!(target, AstType::Ptr { is_const: true, .. })
                || matches!(
                    inner.ty,
                    AstType::Ptr {
                        is_const: false,
                        ..
                    }
                )
        }
        (AstType::Ptr { pointee: tp, .. }, AstType::Array { elem, .. })
            if format_c_type(tp) == format_c_type(elem) =>
        {
            true
        }
        _ => format_c_type(target) == format_c_type(&inner.ty),
    }
}

pub(crate) fn peel_redundant_c_index_cast(expr: &AstExpr) -> &AstExpr {
    if let AstExprKind::Cast {
        target: AstType::Int {
            signed: false,
            bits: tb,
        },
        expr: inn,
    } = &expr.kind
        && matches!(inn.ty, AstType::Int { signed: false, bits: ib } if ib <= *tb)
    {
        return inn;
    }
    expr
}

/// Peel a redundant widening integer cast in boolean truthiness contexts (`if ((uint32_t)x)` -> `if (x)`).
pub(crate) fn peel_widening_int_cast(expr: &AstExpr) -> &AstExpr {
    if let AstExprKind::Cast { target, expr: inn } = &expr.kind
        && target.is_int_or_bool()
        && !target.is_ptr()
        && inn.ty.is_int_or_bool()
        && !inn.ty.is_ptr()
        && target.bit_width() >= inn.ty.bit_width()
        && *target != AstType::Bool
    {
        return inn;
    }
    expr
}

/// Emit `(uint8_t *)base +/- off` (wrapped in `(target)(...)` when `target` is not `uint8_t *`)
/// for readable C11 pointer-offset casts, avoiding redundant `(uintptr_t)` wrapping while
/// preserving operator precedence, lossy casts, signedness, and `const` qualifiers.
pub(crate) fn try_emit_c_readable_ptr_offset(
    w: &mut crate::source_map::SourceWriter,
    target: &AstType,
    inner: &AstExpr,
    parent_prec: u8,
    need_paren: bool,
    emit_base: impl FnOnce(&mut crate::source_map::SourceWriter, &AstExpr),
    emit_off: impl FnOnce(&mut crate::source_map::SourceWriter, &AstExpr, u8),
) -> bool {
    let AstType::Ptr {
        pointee: tgt_pt,
        is_const: tgt_const,
    } = target
    else {
        return false;
    };
    let Some(crate::display_slots::ReadablePtrOffset { is_add, base, off }) =
        crate::display_slots::match_c_readable_ptr_offset(inner, w.ptr_bits)
    else {
        return false;
    };
    if matches!(base.ty, AstType::Array { .. }) {
        return false;
    }
    let is_u8 = |t: &AstType| {
        matches!(
            t,
            AstType::Int {
                bits: 8,
                signed: false
            }
        )
    };
    let tgt_is_u8 = is_u8(tgt_pt);
    let base_is_u8_exact = matches!(
        &base.ty,
        AstType::Ptr { pointee, is_const } if is_u8(pointee) && *is_const == *tgt_const
    );
    let extra_paren = tgt_is_u8 && parent_prec >= PREC_ADD && !need_paren;
    if extra_paren {
        w.push_str("(");
    } else if !tgt_is_u8 {
        w.push_str(&format!("({})(", format_c_type(target)));
    }
    if tgt_is_u8 {
        if !base_is_u8_exact {
            w.push_str(if *tgt_const {
                "(const uint8_t *)"
            } else {
                "(uint8_t *)"
            });
        }
    } else if !is_byte_ptr_or_array(&base.ty) {
        w.push_str("(uint8_t *)");
    }
    emit_base(w, base);
    w.push_str(if is_add { " + " } else { " - " });
    emit_off(w, off, PREC_ADD + u8::from(!is_add));
    if !tgt_is_u8 || extra_paren {
        w.push_str(")");
    }
    if need_paren {
        w.push_str(")");
    }
    true
}

/// Emit `expr` coerced to `expected` in assignment/initializer/return/argument position.
pub(crate) fn emit_c_coerced_helper(
    w: &mut crate::source_map::SourceWriter,
    expr: &AstExpr,
    expected: &AstType,
    e_ptr: bool,
    is_null: bool,
    emit_e: impl FnOnce(&mut crate::source_map::SourceWriter, &AstExpr, u8),
) {
    if expected.is_ptr() && is_null {
        w.push_str("NULL");
        return;
    }
    let scaled_step = !w.unaligned
        && expected.is_ptr()
        && expr.ty == *expected
        && matches!(
            &expr.kind,
            AstExprKind::Binary {
                op: AstBinaryOp::Add | AstBinaryOp::Sub,
                lhs,
                rhs,
            } if matches!(lhs.kind, AstExprKind::Var(_))
                && matches!(rhs.kind, AstExprKind::IntLit(1))
        );
    if scaled_step {
        emit_e(w, expr, 0);
    } else if (expected.is_ptr() && !e_ptr && !is_null) || (expected.is_int_or_bool() && e_ptr) {
        let int_w = if expected.is_ptr() {
            expr.ty.bit_width()
        } else {
            expected.bit_width()
        };
        if int_w == 64 || (!w.unaligned && int_w == w.ptr_bits) {
            w.push_str(&format!("({})", format_c_type(expected)));
        } else {
            w.push_str(&format!("({})(uintptr_t)", format_c_type(expected)));
        }
        emit_e(w, expr, PREC_UNARY);
    } else if expected.is_ptr() && e_ptr {
        let same_ptr = is_coerced_ptr_compatible(expected, expr);
        let same_void = expected.is_void_ptr() || expr.ty.is_void_ptr();
        if !same_void && !same_ptr {
            w.push_str(&format!("({})", format_c_type(expected)));
            emit_e(w, expr, PREC_UNARY);
        } else {
            emit_e(w, expr, 0);
        }
    } else if let AstExprKind::IntLit(v) = expr.kind {
        let fmt_ty = if expected.is_int_or_bool() && *expected != AstType::Bool {
            expected
        } else {
            &expr.ty
        };
        w.push_str(&format_c_int_ctx(
            v,
            fmt_ty,
            IntFmtCtx {
                allow_unsuffixed: true,
                in_bitwise: false,
                in_eq_byte: false,
            },
        ));
    } else {
        emit_e(w, expr, 0);
    }
}

pub(crate) fn body_always_returns_readable(stmts: &[AstStmt]) -> bool {
    if body_always_returns(stmts) {
        return true;
    }
    match stmts.last().map(|s| &s.kind) {
        Some(AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond })
            if matches!(cond.kind, AstExprKind::BoolLit(true))
                && !body
                    .iter()
                    .any(|s| crate::ast_struct_opt::stmt_has_unscoped_break(s, 0))
                && !crate::ast_struct_opt::stmts_have_any_goto(body, 0) =>
        {
            true
        }
        Some(AstStmtKind::Block(inner)) => body_always_returns_readable(inner),
        _ => false,
    }
}
