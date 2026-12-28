// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bit-range simplification, truncating integer-cast collapse, and flow-sensitive dead
//! partial-register mask elimination for [`crate::ast_readability`].

use gndli_core::Address;

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstStmt, AstStmtKind, AstType, AstUnaryOp, MAX_AST_DEPTH,
};
use crate::ast_struct_opt::expr_struct_eq;

pub(crate) use crate::ast_flow_bits::{strip_flow_dead_assigns, strip_flow_dead_partial_masks};

/// Conservative upper bound (bitmask) of bits that may be `1` when `expr` is evaluated in a
/// `target_w`-bit context, accounting for implicit sign-extension whenever `expr` is narrower
/// than `target_w` and is neither an unsigned integer nor `Bool`.
fn possible_one_bits_at(expr: &AstExpr, target_w: u16, depth: usize) -> u128 {
    let tw = target_w.clamp(1, 128);
    let ew = expr.ty.bit_width().clamp(1, 128);
    let tmask = gndli_ir::bit_mask(tw);
    let base = possible_one_bits(expr, depth);
    if ew < tw && !matches!(expr.ty, AstType::Int { signed: false, .. }) && expr.ty != AstType::Bool
    {
        (base | (tmask & !gndli_ir::bit_mask(ew))) & tmask
    } else {
        base & tmask
    }
}

/// Conservative upper bound (bitmask) of bits that may be `1` in `expr`'s evaluated value.
pub(crate) fn possible_one_bits(expr: &AstExpr, depth: usize) -> u128 {
    let w = expr.ty.bit_width().clamp(1, 128);
    let full = gndli_ir::bit_mask(w);
    if depth > 32 {
        return full;
    }
    match &expr.kind {
        AstExprKind::IntLit(v) => *v & full,
        AstExprKind::BoolLit(b) => u128::from(*b),
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            ..
        } => 1,
        AstExprKind::Cast { target, expr: inn } => {
            let tw = target.bit_width().clamp(1, 128);
            let tmask = gndli_ir::bit_mask(tw);
            match (target, &inn.ty) {
                (AstType::Int { signed: false, .. } | AstType::Unknown { .. }, _) => {
                    if matches!(inn.ty, AstType::Int { signed: false, .. })
                        || inn.ty == AstType::Bool
                    {
                        possible_one_bits(inn, depth + 1) & tmask
                    } else {
                        tmask
                    }
                }
                (
                    AstType::Int { signed: true, .. },
                    AstType::Int {
                        bits: ib,
                        signed: false,
                    },
                ) if tw > *ib => possible_one_bits(inn, depth + 1),
                (AstType::Int { signed: true, .. }, AstType::Bool) => 1,
                (AstType::Bool, _) => 1,
                _ => tmask,
            }
        }
        AstExprKind::Binary { op, lhs, rhs } => {
            if op.is_boolean() {
                return 1;
            }
            match op {
                AstBinaryOp::BitAnd => {
                    possible_one_bits_at(lhs, w, depth + 1)
                        & possible_one_bits_at(rhs, w, depth + 1)
                }
                AstBinaryOp::BitOr | AstBinaryOp::BitXor => {
                    possible_one_bits_at(lhs, w, depth + 1)
                        | possible_one_bits_at(rhs, w, depth + 1)
                }
                AstBinaryOp::Shl => {
                    if let AstExprKind::IntLit(k) = rhs.kind
                        && k < u128::from(w)
                    {
                        (possible_one_bits_at(lhs, w, depth + 1) << (k as u32)) & full
                    } else {
                        full
                    }
                }
                AstBinaryOp::Shr
                    if matches!(expr.ty, AstType::Int { signed: false, .. })
                        && matches!(lhs.ty, AstType::Int { signed: false, .. }) =>
                {
                    let shift_w = w.max(lhs.ty.bit_width().clamp(1, 128));
                    if let AstExprKind::IntLit(k) = rhs.kind
                        && k < u128::from(shift_w)
                    {
                        (possible_one_bits_at(lhs, shift_w, depth + 1) >> (k as u32)) & full
                    } else {
                        full
                    }
                }
                _ => full,
            }
        }
        _ => full,
    }
}

/// Collapse chained integer casts `(T)(M)x` -> `(T)x` when `x` is an integer/bool and `M` is at
/// least as wide as `T` (so `M` cannot discard bits that `T` keeps or alter the sign-extension of
/// `x` in two's complement). Never drops float casts or narrowing-then-widening casts.
pub(crate) fn collapse_trunc_int_cast(
    target: &AstType,
    inn: &AstExpr,
    addr: Option<Address>,
) -> Option<AstExpr> {
    let AstType::Int { bits: tb, .. } = *target else {
        return None;
    };
    let AstExprKind::Cast {
        target: mid,
        expr: base,
    } = &inn.kind
    else {
        return None;
    };
    let AstType::Int { bits: mb, .. } = *mid else {
        return None;
    };
    if mb < tb || !base.ty.is_int_or_bool() || matches!(base.kind, AstExprKind::IntLit(_)) {
        return None;
    }
    if base.ty == *target
        && (tb >= 32
            || matches!(
                base.kind,
                AstExprKind::Var(_)
                    | AstExprKind::Cast { .. }
                    | AstExprKind::Call { .. }
                    | AstExprKind::Index { .. }
                    | AstExprKind::Member { .. }
                    | AstExprKind::Unary {
                        op: AstUnaryOp::Deref,
                        ..
                    }
            ))
    {
        return Some((**base).clone());
    }
    Some(AstExpr::new(
        AstExprKind::Cast {
            target: target.clone(),
            expr: base.clone(),
        },
        target.clone(),
        addr,
    ))
}

fn cast_if_needed(expr: AstExpr, ty: &AstType, addr: Option<Address>) -> AstExpr {
    if expr.ty == *ty {
        expr
    } else {
        AstExpr::new(
            AstExprKind::Cast {
                target: ty.clone(),
                expr: Box::new(expr),
            },
            ty.clone(),
            addr,
        )
    }
}

/// Disjoint-bit-range algebraic simplifications for pure subexpressions.
pub(crate) fn simplify_bit_binary(
    op: AstBinaryOp,
    l: &AstExpr,
    r: &AstExpr,
    ty: &AstType,
    addr: Option<Address>,
) -> Option<AstExpr> {
    if !ty.is_int_or_bool() || ty.is_ptr() {
        return None;
    }
    let w = ty.bit_width().clamp(1, 128);
    let signed = matches!(ty, AstType::Int { signed: true, .. });

    // `x | 0` -> `x`, `0 | x` -> `x`, `x ^ 0` -> `x`.
    if matches!(op, AstBinaryOp::BitOr | AstBinaryOp::BitXor) {
        if matches!(r.kind, AstExprKind::IntLit(0)) {
            return Some(cast_if_needed(l.clone(), ty, addr));
        }
        if matches!(l.kind, AstExprKind::IntLit(0)) {
            return Some(cast_if_needed(r.clone(), ty, addr));
        }
    }

    // `x & m` when `x` is a narrowing unsigned cast `(uint8_t)y` and `m <= 0xff` (etc.) -> `y & m`.
    if op == AstBinaryOp::BitAnd
        && let AstExprKind::IntLit(m) = r.kind
        && let AstExprKind::Cast { target, expr: inn } = &l.kind
        && let AstType::Int {
            signed: false,
            bits: cb,
        } = *target
        && (8..=64).contains(&cb)
        && m <= gndli_ir::bit_mask(cb)
        && matches!(inn.ty, AstType::Int { signed: false, .. })
        && inn.ty.bit_width() >= cb
        && w >= cb
    {
        return Some(cast_if_needed(
            AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::BitAnd,
                    lhs: inn.clone(),
                    rhs: Box::new(r.clone()),
                },
                inn.ty.clone(),
                addr,
            ),
            ty,
            addr,
        ));
    }

    // Unsigned `x - c == wrap(-c)` -> `x == 0` and `x + c == 0` -> `x == wrap(-c)` (`!=` too).
    if matches!(op, AstBinaryOp::Eq | AstBinaryOp::Ne)
        && let AstExprKind::IntLit(rv) = r.kind
        && let AstType::Int {
            signed: false,
            bits: lw,
        } = l.ty
        && (32..=64).contains(&lw)
        && !matches!(r.ty, AstType::Int { signed: true, .. })
        && let AstExprKind::Binary {
            op: bop @ (AstBinaryOp::Add | AstBinaryOp::Sub),
            lhs: bx,
            rhs: bc,
        } = &l.kind
        && matches!(bx.ty, AstType::Int { signed: false, bits: bxb } if bxb == lw)
        && let AstExprKind::IntLit(cv) = bc.kind
        && cv != 0
    {
        let mask = gndli_ir::bit_mask(lw);
        if rv > mask || r.ty.bit_width() > lw {
            return None;
        }
        let cm = cv & mask;
        let rm = rv & mask;
        let new_rhs = if *bop == AstBinaryOp::Sub && cm.wrapping_add(rm) & mask == 0 {
            Some(0u128)
        } else if *bop == AstBinaryOp::Add && rm == 0 {
            Some(0u128.wrapping_sub(cm) & mask)
        } else {
            None
        };
        if let Some(nr) = new_rhs {
            return Some(AstExpr::new(
                AstExprKind::Binary {
                    op,
                    lhs: bx.clone(),
                    rhs: Box::new(AstExpr::int_lit(nr, lw, false, addr)),
                },
                AstType::Bool,
                addr,
            ));
        }
    }

    // `x & m` when no possibly-1 bit of `x` overlaps `m` -> `0`.
    if op == AstBinaryOp::BitAnd
        && let AstExprKind::IntLit(m) = r.kind
    {
        if (possible_one_bits_at(l, w, 0) & m) == 0 && l.is_pure() {
            return Some(AstExpr::int_lit(0, w.clamp(8, 128), signed, addr));
        }
        // `(a | b) & m` -> `a & m` when `b` has no bits overlapping `m` at `ty`'s width.
        let l_zero_ext =
            matches!(l.ty, AstType::Int { signed: false, .. }) || l.ty == AstType::Bool;
        let or_w = l.ty.bit_width().clamp(1, 128);
        if (or_w >= w || l_zero_ext)
            && let AstExprKind::Binary {
                op: AstBinaryOp::BitOr,
                lhs: a,
                rhs: b,
            } = &l.kind
        {
            let keep = if (possible_one_bits_at(b, w, 0) & m) == 0 && b.is_pure() {
                Some(a.as_ref())
            } else if (possible_one_bits_at(a, w, 0) & m) == 0 && a.is_pure() {
                Some(b.as_ref())
            } else {
                None
            };
            if let Some(k) = keep {
                let km = possible_one_bits_at(k, w, 0);
                let k_norm = if or_w < w {
                    cast_if_needed(k.clone(), &l.ty, addr)
                } else {
                    k.clone()
                };
                if (km & !m) == 0 && km != 0 {
                    return Some(cast_if_needed(k_norm, ty, addr));
                }
                return Some(AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::BitAnd,
                        lhs: Box::new(k_norm),
                        rhs: Box::new(r.clone()),
                    },
                    ty.clone(),
                    addr,
                ));
            }
        }
    }

    // Unsigned logical right shifts: drop shifted-out OR operands and cancel `(x << s) >> k`.
    if op == AstBinaryOp::Shr
        && matches!(ty, AstType::Int { signed: false, .. })
        && matches!(l.ty, AstType::Int { signed: false, .. })
        && let AstExprKind::IntLit(k_raw) = r.kind
        && let Ok(k) = u32::try_from(k_raw)
        && k < u32::from(w)
    {
        let lw = l.ty.bit_width().clamp(1, 128);
        if k > 0 && u32::from(lw) <= u32::from(w) {
            if let AstExprKind::Binary {
                op: AstBinaryOp::BitOr,
                lhs: a,
                rhs: b,
            } = &l.kind
            {
                if (possible_one_bits_at(b, lw, 0) >> k) == 0 && b.is_pure() {
                    return Some(AstExpr::new(
                        AstExprKind::Binary {
                            op: AstBinaryOp::Shr,
                            lhs: Box::new(cast_if_needed(a.as_ref().clone(), &l.ty, addr)),
                            rhs: Box::new(r.clone()),
                        },
                        ty.clone(),
                        addr,
                    ));
                }
                if (possible_one_bits_at(a, lw, 0) >> k) == 0 && a.is_pure() {
                    return Some(AstExpr::new(
                        AstExprKind::Binary {
                            op: AstBinaryOp::Shr,
                            lhs: Box::new(cast_if_needed(b.as_ref().clone(), &l.ty, addr)),
                            rhs: Box::new(r.clone()),
                        },
                        ty.clone(),
                        addr,
                    ));
                }
            }
            if let AstExprKind::Binary {
                op: AstBinaryOp::Shl,
                lhs: x,
                rhs: s_e,
            } = &l.kind
                && let AstExprKind::IntLit(s_raw) = s_e.kind
                && let Ok(s) = u32::try_from(s_raw)
                && s > 0
                && s <= k
                && s < u32::from(lw)
            {
                let safe_lo = gndli_ir::bit_mask(lw - (s as u16));
                if (possible_one_bits_at(x, lw, 0) & !safe_lo) == 0 {
                    let base = peel_zero_ext_to_unsigned(x);
                    let widened = if matches!(base.ty, AstType::Int { signed: false, .. }) {
                        base.clone()
                    } else {
                        cast_if_needed(base.clone(), &l.ty, addr)
                    };
                    if k == s {
                        return Some(cast_if_needed(widened, ty, addr));
                    }
                    let rem = u128::from(k - s);
                    if rem >= u128::from(widened.ty.bit_width().clamp(1, 128)) && base.is_pure() {
                        return Some(AstExpr::int_lit(0, w.clamp(8, 128), false, addr));
                    }
                    let sh = AstExpr::new(
                        AstExprKind::Binary {
                            op: AstBinaryOp::Shr,
                            lhs: Box::new(widened.clone()),
                            rhs: Box::new(AstExpr::int_lit(rem, 32, false, addr)),
                        },
                        widened.ty,
                        addr,
                    );
                    return Some(cast_if_needed(sh, ty, addr));
                }
            }
        }
    }

    // Unsigned `(x - c) < 1` -> `x == c` when `l` is an unsigned-cast narrower subtraction
    // `(uint8_t)(x - c) < 1` (not already covered by `ast_readability` rule 0f).
    if matches!(op, AstBinaryOp::Lt | AstBinaryOp::Ge)
        && matches!(r.kind, AstExprKind::IntLit(1))
        && !matches!(r.ty, AstType::Int { signed: true, .. })
        && let AstExprKind::Cast {
            target:
                AstType::Int {
                    bits: tb @ (8 | 16),
                    signed: false,
                },
            expr: sub,
        } = &l.kind
        && let AstExprKind::Binary {
            op: AstBinaryOp::Sub,
            lhs: sx,
            rhs: sc,
        } = &sub.kind
        && let AstExprKind::IntLit(c) = sc.kind
        && matches!(sx.ty, AstType::Int { bits: sb, signed: false } if sb == *tb)
    {
        let cm = c & gndli_ir::bit_mask(*tb);
        return Some(AstExpr::new(
            AstExprKind::Binary {
                op: if op == AstBinaryOp::Lt {
                    AstBinaryOp::Eq
                } else {
                    AstBinaryOp::Ne
                },
                lhs: sx.clone(),
                rhs: Box::new(AstExpr::int_lit(cm, *tb, false, addr)),
            },
            AstType::Bool,
            addr,
        ));
    }

    // `x - (x / d) * d` -> `x % d` when `x` matches modulo `origin_addr` and `r` has widened or
    // matching explicit unsigned type.
    if op == AstBinaryOp::Sub
        && let AstType::Int { signed: s, bits: b } = *ty
        && b >= 32
        && let AstExprKind::Binary {
            op: AstBinaryOp::Mul,
            lhs: ml,
            rhs: mr,
        } = &r.kind
    {
        let check = |dv: &AstExpr, mk: &AstExpr| -> Option<u128> {
            let AstExprKind::IntLit(d) = mk.kind else {
                return None;
            };
            if d == 0 || (s && d >= (1u128 << (b - 1))) {
                return None;
            }
            let AstExprKind::Binary {
                op: AstBinaryOp::Div,
                lhs: dx,
                rhs: dk,
            } = &dv.kind
            else {
                return None;
            };
            (matches!(dk.kind, AstExprKind::IntLit(v) if v == d)
                && r.ty == *ty
                && dv.ty == *ty
                && dk.ty == *ty
                && dx.ty == *ty
                && l.ty == *ty
                && expr_struct_eq(dx, l, 0)
                && l.is_pure())
            .then_some(d)
        };
        if let Some(d) = check(ml, mr).or_else(|| check(mr, ml)) {
            return Some(AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::Rem,
                    lhs: Box::new(l.clone()),
                    rhs: Box::new(AstExpr::int_lit(d, b, s, addr)),
                },
                ty.clone(),
                addr,
            ));
        }
    }

    None
}

fn peel_zero_ext_to_unsigned(mut e: &AstExpr) -> &AstExpr {
    while let AstExprKind::Cast {
        target: AstType::Int {
            signed: false,
            bits: tb,
        },
        expr: inn,
    } = &e.kind
    {
        if matches!(inn.ty, AstType::Int { signed: false, bits: ib } if ib <= *tb) {
            e = inn;
        } else {
            break;
        }
    }
    e
}

/// Merge consecutive `if (c1) { T; } if (c2) { T; }` (no `else`) into `if (c1 || c2) { T; }`
/// whenever `T` ends unconditionally, contains no labels, and `c2` is pure.
pub(crate) fn merge_same_body_terminal_ifs(mut stmts: Vec<AstStmt>, depth: usize) -> Vec<AstStmt> {
    if depth > MAX_AST_DEPTH {
        return stmts;
    }
    for s in &mut stmts {
        match &mut s.kind {
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                let tb = core::mem::take(then_body);
                *then_body = merge_same_body_terminal_ifs(tb, depth + 1);
                if let Some(eb) = else_body {
                    let e = core::mem::take(eb);
                    *eb = merge_same_body_terminal_ifs(e, depth + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => {
                let b = core::mem::take(body);
                *body = merge_same_body_terminal_ifs(b, depth + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    let b = core::mem::take(&mut a.body);
                    a.body = merge_same_body_terminal_ifs(b, depth + 1);
                }
                if let Some(df) = default {
                    let d = core::mem::take(df);
                    *df = merge_same_body_terminal_ifs(d, depth + 1);
                }
            }
            _ => {}
        }
    }
    let mut out: Vec<AstStmt> = Vec::with_capacity(stmts.len());
    for s in stmts {
        let merged = if let (
            Some(AstStmt {
                kind:
                    AstStmtKind::If {
                        cond: c1,
                        then_body: tb1,
                        else_body: None,
                    },
                ..
            }),
            AstStmtKind::If {
                cond: c2,
                then_body: tb2,
                else_body: None,
            },
        ) = (out.last_mut(), &s.kind)
            && !tb1.is_empty()
            && tb1.last().is_some_and(AstStmt::terminates)
            && !tb1
                .iter()
                .any(|x| crate::strip_goto_ext::has_any_label(x, 0))
            && !tb2
                .iter()
                .any(|x| crate::strip_goto_ext::has_any_label(x, 0))
            && c2.is_pure()
            && crate::ast_struct_opt::stmts_struct_eq(tb1, tb2, 0)
        {
            let prev_c = c1.clone();
            let addr = prev_c.origin_addr;
            *c1 = AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::LogOr,
                    lhs: Box::new(prev_c),
                    rhs: Box::new(c2.clone()),
                },
                AstType::Bool,
                addr,
            );
            true
        } else {
            false
        };
        if !merged {
            out.push(s);
        }
    }
    out
}

/// Simplify `!(!(x))` -> `x`, `!(a == b)` -> `a != b`, De Morgan `!(a && b)` -> `!a || !b`
/// when both sides are comparisons/negations, and `!((uint32_t)x && (int32_t)x >= 0)` -> `(int32_t)x <= 0`.
pub(crate) fn simplify_log_not(inn: &AstExpr, addr: Option<Address>) -> Option<AstExpr> {
    if let AstExprKind::Unary {
        op: AstUnaryOp::LogNot,
        arg,
    } = &inn.kind
        && arg.ty == AstType::Bool
    {
        return Some(arg.as_ref().clone());
    }
    if let AstExprKind::Binary {
        op: op @ (AstBinaryOp::LogAnd | AstBinaryOp::LogOr),
        lhs,
        rhs,
    } = &inn.kind
    {
        let is_cmp = |e: &AstExpr| match &e.kind {
            AstExprKind::Binary {
                op:
                    AstBinaryOp::Eq
                    | AstBinaryOp::Ne
                    | AstBinaryOp::Lt
                    | AstBinaryOp::Le
                    | AstBinaryOp::Gt
                    | AstBinaryOp::Ge,
                lhs: cl,
                rhs: cr,
            } => !matches!(cl.ty, AstType::Float { .. }) && !matches!(cr.ty, AstType::Float { .. }),
            AstExprKind::Unary {
                op: AstUnaryOp::LogNot,
                ..
            } => true,
            _ => false,
        };
        if is_cmp(lhs) && is_cmp(rhs) {
            return Some(AstExpr::new(
                AstExprKind::Binary {
                    op: if *op == AstBinaryOp::LogAnd {
                        AstBinaryOp::LogOr
                    } else {
                        AstBinaryOp::LogAnd
                    },
                    lhs: Box::new(crate::ast_cleanup::negate_ast_expr(lhs.as_ref().clone())),
                    rhs: Box::new(crate::ast_cleanup::negate_ast_expr(rhs.as_ref().clone())),
                },
                AstType::Bool,
                addr,
            ));
        }
    }
    // Also handle `!((uint32_t)x && (int32_t)x >= 0)` -> `(int32_t)x <= 0`.
    if let AstExprKind::Binary {
        op: AstBinaryOp::LogAnd,
        lhs,
        rhs,
    } = &inn.kind
        && let AstExprKind::Binary {
            op: AstBinaryOp::Ge,
            lhs: gl,
            rhs: gr,
        } = &rhs.kind
        && matches!(gr.kind, AstExprKind::IntLit(0))
        && matches!(
            gl.ty,
            AstType::Int {
                signed: true,
                bits: 32 | 64
            }
        )
    {
        let gb = gl.ty.bit_width();
        let is_plain_int = |t: &AstType| matches!(t, AstType::Int { .. } | AstType::Unknown { .. });
        let l_base = match &lhs.kind {
            AstExprKind::Cast { target, expr }
                if is_plain_int(target) && target.bit_width() == gb =>
            {
                expr.as_ref()
            }
            _ if is_plain_int(&lhs.ty) && lhs.ty.bit_width() == gb => lhs.as_ref(),
            _ => return None,
        };
        let g_base = match &gl.kind {
            AstExprKind::Cast { target, expr }
                if is_plain_int(target) && target.bit_width() == gb =>
            {
                expr.as_ref()
            }
            _ if is_plain_int(&gl.ty) && gl.ty.bit_width() == gb => gl.as_ref(),
            _ => return None,
        };
        if is_plain_int(&l_base.ty)
            && is_plain_int(&g_base.ty)
            && l_base.ty.bit_width() >= gb
            && expr_struct_eq(l_base, g_base, 0)
            && l_base.is_pure()
        {
            return Some(AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::Le,
                    lhs: gl.clone(),
                    rhs: gr.clone(),
                },
                AstType::Bool,
                addr,
            ));
        }
    }
    if let AstExprKind::Binary {
        op: AstBinaryOp::Add,
        lhs,
        rhs,
    } = &inn.kind
        && let AstType::Int {
            signed: false,
            bits,
        } = inn.ty
        && (32..=64).contains(&bits)
        && matches!(lhs.ty, AstType::Int { signed: false, bits: lb } if lb == bits)
        && let AstExprKind::IntLit(c) = rhs.kind
        && c != 0
    {
        let neg_c = 0u128.wrapping_sub(c) & gndli_ir::bit_mask(bits);
        return Some(AstExpr::new(
            AstExprKind::Binary {
                op: AstBinaryOp::Eq,
                lhs: lhs.clone(),
                rhs: Box::new(AstExpr::int_lit(neg_c, bits, false, addr)),
            },
            AstType::Bool,
            addr,
        ));
    }
    None
}

pub(crate) fn try_strip_hi_preserve(
    rhs: &AstExpr,
    lhs_ty: &AstType,
    demand_bits: u16,
    addr: Option<Address>,
) -> Option<AstExpr> {
    let mut cur = rhs;
    while let AstExprKind::Cast { target, expr: inn } = &cur.kind {
        if *target == AstType::Bool || target.bit_width() < demand_bits {
            return None;
        }
        cur = inn;
    }
    let AstExprKind::Binary {
        op: AstBinaryOp::BitOr,
        lhs,
        rhs: or_r,
    } = &cur.kind
    else {
        return None;
    };
    let check = |hi: &AstExpr, lo: &AstExpr| -> Option<AstExpr> {
        let AstExprKind::Binary {
            op: AstBinaryOp::BitAnd,
            lhs: old,
            rhs: mask_e,
        } = &hi.kind
        else {
            return None;
        };
        let AstExprKind::IntLit(m) = mask_e.kind else {
            return None;
        };
        let low_cleared = match m {
            0xffff_ffff_ffff_ff00 => 8,
            0xffff_ffff_ffff_0000 => 16,
            0xffff_ffff_0000_0000 => 32,
            _ => return None,
        };
        if low_cleared >= demand_bits && old.is_pure() {
            Some(cast_if_needed(lo.clone(), lhs_ty, addr))
        } else {
            None
        }
    };
    check(lhs, or_r).or_else(|| check(or_r, lhs))
}
