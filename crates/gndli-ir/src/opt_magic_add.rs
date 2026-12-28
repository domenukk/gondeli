// SPDX-License-Identifier: MIT OR Apache-2.0
//! Warren add-shift unsigned magic division recovery (Form D):
//! `(((n - t) >> 1) + t) >> s` where `t = hi_mul(n, m)` (`0 < m < 2^w`) -> `UDiv(n, d)`.

use crate::ir::{BinaryOp, CastKind, ExprId, MidFunc, PureExpr, bit_mask};
use crate::opt_idioms::{U256, match_wide_mul_const, recover_divisor, shift_left_u256};
use crate::opt_rules::{DefExprMap, is_const_val, same_expr, unwrap_value};

/// Match Warren add-shift unsigned magic division `(((n - t) >> 1) + t) >> sh`.
pub(crate) fn match_unsigned_magic_div_add(
    func: &mut MidFunc,
    bits: u16,
    lu: ExprId,
    sh: u32,
    defs: &DefExprMap,
) -> Option<ExprId> {
    if !(bits == 32 || bits == 64) || sh >= u32::from(bits) {
        return None;
    }
    let PureExpr::Binary {
        op: BinaryOp::Add,
        lhs: al,
        rhs: ar,
        ..
    } = func.exprs[lu.index()]
    else {
        return None;
    };
    let (n_id, magic) = match_add_shift_inner(func, bits, al, ar, defs)
        .or_else(|| match_add_shift_inner(func, bits, ar, al, defs))?;
    let full_m = (1u128 << bits).checked_add(magic)?;
    let total_sh = u32::from(bits) + 1 + sh;
    let d = recover_divisor(full_m, total_sh)?;
    if !verify_unsigned_magic_add(bits, full_m, total_sh, d) {
        return None;
    }
    let d_e = func.const_expr(bits, d);
    Some(func.alloc_expr(PureExpr::Binary {
        op: BinaryOp::UDiv,
        bits,
        lhs: n_id,
        rhs: d_e,
    }))
}

fn match_add_shift_inner(
    func: &MidFunc,
    bits: u16,
    half_part: ExprId,
    t_part: ExprId,
    defs: &DefExprMap,
) -> Option<(ExprId, u128)> {
    let hu = unwrap_value(func, half_part, defs, 3);
    let PureExpr::Binary {
        op: BinaryOp::LShr,
        lhs: sub_id,
        rhs: one_id,
        ..
    } = func.exprs[hu.index()]
    else {
        return None;
    };
    if !is_const_val(func, one_id, 1) {
        return None;
    }
    let su = unwrap_value(func, sub_id, defs, 3);
    let PureExpr::Binary {
        op: BinaryOp::Sub,
        lhs: n_id,
        rhs: t_sub,
        ..
    } = func.exprs[su.index()]
    else {
        return None;
    };
    let tu = unwrap_value(func, t_part, defs, 4);
    let tsu = unwrap_value(func, t_sub, defs, 4);
    if !same_expr(func, tu, tsu) {
        return None;
    }
    let (x, w, m) = match func.exprs[tu.index()] {
        PureExpr::Extract {
            low_bit,
            bits: eb,
            src,
        } if eb == bits && low_bit == bits => {
            match_wide_mul_const(func, unwrap_value(func, src, defs, 4), false, defs)?
        }
        PureExpr::Cast {
            kind: CastKind::Trunc,
            bits: tb,
            src,
        }
        | PureExpr::Extract {
            low_bit: 0,
            bits: tb,
            src,
        } if tb == bits => {
            let sr = unwrap_value(func, src, defs, 4);
            let PureExpr::Binary {
                op: BinaryOp::LShr,
                lhs: mul_id,
                rhs: hi_sh,
                ..
            } = func.exprs[sr.index()]
            else {
                return None;
            };
            if !is_const_val(func, hi_sh, u128::from(bits)) {
                return None;
            }
            match_wide_mul_const(func, unwrap_value(func, mul_id, defs, 4), false, defs)?
        }
        _ => return None,
    };
    if w == bits
        && m > 0
        && m <= bit_mask(bits)
        && same_expr(
            func,
            unwrap_value(func, n_id, defs, 3),
            unwrap_value(func, x, defs, 3),
        )
    {
        Some((x, m))
    } else {
        None
    }
}

/// Verify `floor(full_magic * n / 2^shift_total) == floor(n / d)` for all `0 <= n < 2^w`
/// without rejecting `full_magic = 2^w + m` whose overflow is avoided by the add-shift recurrence.
pub(crate) fn verify_unsigned_magic_add(
    w: u16,
    full_magic: u128,
    shift_total: u32,
    d: u128,
) -> bool {
    if !(2..=64).contains(&w) || d < 2 || shift_total >= 2 * u32::from(w) {
        return false;
    }
    let max_n = bit_mask(w);
    let pow_p = U256::pow2(shift_total);
    if U256::mul_u128(full_magic, d) < pow_p {
        return false;
    }
    let (q1, r1) = (max_n / d, max_n % d);
    if U256::mul_u128(full_magic, max_n) >= shift_left_u256(U256::from_u128(q1 + 1), shift_total) {
        return false;
    }
    if r1 < d - 1 && q1 >= 1 {
        let nc = q1 * d - 1;
        if U256::mul_u128(full_magic, nc) >= shift_left_u256(U256::from_u128(q1), shift_total) {
            return false;
        }
    }
    true
}
