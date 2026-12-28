//! Flag-idiom recovery, rotate/`bswap` recognition, and exact magic-multiplier division recovery.

use crate::ir::{BinaryOp, CastKind, ExprId, MidFunc, PureExpr, UnaryOp, bit_mask};
use crate::opt_rules::{
    DefExprMap, const_val, is_const_val, same_expr, strip_bool_zext, unwrap_value,
};

pub(crate) use crate::opt_mul_div::{
    match_mul_idiom, match_signed_magic_div, match_wide_mul_const, recover_divisor,
};

/// Unsigned 256-bit integer for exact verification of 32-bit and 64-bit magic-multiplier division.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct U256 {
    pub(crate) hi: u128,
    pub(crate) lo: u128,
}

impl U256 {
    const ZERO: Self = Self { hi: 0, lo: 0 };

    pub(crate) const fn from_u128(lo: u128) -> Self {
        Self { hi: 0, lo }
    }

    pub(crate) const fn pow2(exp: u32) -> Self {
        if exp < 128 {
            Self {
                hi: 0,
                lo: 1u128 << exp,
            }
        } else if exp < 256 {
            Self {
                hi: 1u128 << (exp - 128),
                lo: 0,
            }
        } else {
            Self::ZERO
        }
    }

    pub(crate) fn mul_u128(a: u128, b: u128) -> Self {
        let a_lo = a & 0xFFFF_FFFF_FFFF_FFFF;
        let a_hi = a >> 64;
        let b_lo = b & 0xFFFF_FFFF_FFFF_FFFF;
        let b_hi = b >> 64;

        let p0 = a_lo * b_lo;
        let p1 = a_lo * b_hi;
        let p2 = a_hi * b_lo;
        let p3 = a_hi * b_hi;

        let mid = (p0 >> 64) + (p1 & 0xFFFF_FFFF_FFFF_FFFF) + (p2 & 0xFFFF_FFFF_FFFF_FFFF);
        let lo = (p0 & 0xFFFF_FFFF_FFFF_FFFF) | (mid << 64);
        let hi = p3 + (p1 >> 64) + (p2 >> 64) + (mid >> 64);
        Self { hi, lo }
    }

    pub(crate) fn is_zero(self) -> bool {
        self.hi == 0 && self.lo == 0
    }

    fn shl1(self) -> Self {
        Self {
            hi: (self.hi << 1) | (self.lo >> 127),
            lo: self.lo << 1,
        }
    }

    fn sub(self, rhs: Self) -> Self {
        let (lo, borrow) = self.lo.overflowing_sub(rhs.lo);
        let hi = self
            .hi
            .wrapping_sub(rhs.hi)
            .wrapping_sub(u128::from(borrow));
        Self { hi, lo }
    }

    /// Integer division returning `(quotient, remainder)` when `rhs != 0`.
    pub(crate) fn div_rem(self, rhs: Self) -> (Self, Self) {
        if rhs.is_zero() {
            return (Self::ZERO, Self::ZERO);
        }
        let mut q = Self::ZERO;
        let mut r = Self::ZERO;
        for bit in (0..256u32).rev() {
            r = r.shl1();
            let b = if bit >= 128 {
                (self.hi >> (bit - 128)) & 1
            } else {
                (self.lo >> bit) & 1
            };
            r.lo |= b;
            if r >= rhs {
                r = r.sub(rhs);
                if bit >= 128 {
                    q.hi |= 1u128 << (bit - 128);
                } else {
                    q.lo |= 1u128 << bit;
                }
            }
        }
        (q, r)
    }
}

pub(crate) fn match_flag_idiom(
    func: &mut MidFunc,
    op: BinaryOp,
    bits: u16,
    lhs: ExprId,
    rhs: ExprId,
    defs: &DefExprMap,
) -> Option<ExprId> {
    if bits != 1 {
        return None;
    }
    let lb = func.expr_bits(lhs)?;
    let r_const = const_val(func, rhs).map(|(_, v)| v);

    // Strip `ZExt(pred) != 0` / `== 0` / `== 1` / `!= 1`.
    if matches!(op, BinaryOp::Eq | BinaryOp::Ne)
        && let Some(cv) = r_const
    {
        let lu = unwrap_value(func, lhs, defs, 4);
        if let PureExpr::Cast {
            kind: CastKind::ZExt,
            src,
            ..
        } = func.exprs[lu.index()]
            && func.expr_bits(src) == Some(1)
        {
            return match (op, cv) {
                (BinaryOp::Ne, 0) | (BinaryOp::Eq, 1) => Some(src),
                (BinaryOp::Eq, 0) | (BinaryOp::Ne, 1) => Some(func.alloc_expr(PureExpr::Unary {
                    op: UnaryOp::BoolNot,
                    bits: 1,
                    arg: src,
                })),
                _ => None,
            };
        }
        // `(a - b) == 0` -> `a == b`, `(a ^ b) == 0` -> `a == b`, `(a - b) != 0` -> `a != b`.
        if cv == 0 {
            if let PureExpr::Binary {
                op: BinaryOp::Sub | BinaryOp::BitXor,
                lhs: a,
                rhs: b,
                ..
            } = func.exprs[lu.index()]
            {
                return Some(func.alloc_expr(PureExpr::Binary {
                    op,
                    bits: 1,
                    lhs: a,
                    rhs: b,
                }));
            }
            if let PureExpr::Binary {
                op: BinaryOp::BitAnd,
                lhs: a,
                rhs: b,
                ..
            } = func.exprs[lu.index()]
                && same_expr(func, a, b)
            {
                let zero = func.const_expr(lb, 0);
                return Some(func.alloc_expr(PureExpr::Binary {
                    op,
                    bits: 1,
                    lhs: a,
                    rhs: zero,
                }));
            }
        }
        // `pred == 0` -> `!pred`, `pred != 0` -> `pred` for 1-bit `lhs`.
        if lb == 1 {
            return match (op, cv) {
                (BinaryOp::Ne, 0) | (BinaryOp::Eq, 1) => Some(lhs),
                (BinaryOp::Eq, 0) | (BinaryOp::Ne, 1) => Some(func.alloc_expr(PureExpr::Unary {
                    op: UnaryOp::BoolNot,
                    bits: 1,
                    arg: lhs,
                })),
                _ => None,
            };
        }
    }

    // Signed overflow flag idioms from `CMP a, b` (`OF = sborrow(a, b)`, `SF = (a - b) <s 0`).
    if matches!(op, BinaryOp::Ne | BinaryOp::BoolXor | BinaryOp::Eq) {
        let lu = strip_bool_zext(func, lhs, defs);
        let ru = strip_bool_zext(func, rhs, defs);
        if let Some((a, b)) =
            match_sf_of_pair(func, lu, ru, defs).or_else(|| match_sf_of_pair(func, ru, lu, defs))
        {
            let cmp = if op == BinaryOp::Eq {
                BinaryOp::SGe
            } else {
                BinaryOp::SLt
            };
            return Some(func.alloc_expr(PureExpr::Binary {
                op: cmp,
                bits: 1,
                lhs: a,
                rhs: b,
            }));
        }
    }

    // Combine `(a < b) || (a == b)` -> `a <= b`, `(a <s b) || (a == b)` -> `a <=s b`, etc.
    if op == BinaryOp::BoolOr {
        let lu = strip_bool_zext(func, lhs, defs);
        let ru = strip_bool_zext(func, rhs, defs);
        if let Some((cmp, a, b)) =
            match_cmp_or_eq(func, lu, ru, defs).or_else(|| match_cmp_or_eq(func, ru, lu, defs))
        {
            return Some(func.alloc_expr(PureExpr::Binary {
                op: cmp,
                bits: 1,
                lhs: a,
                rhs: b,
            }));
        }
    }

    // Combine `(a >= b) && (a != b)` -> `a > b`, `(a >=s b) && (a != b)` -> `a >s b`.
    if op == BinaryOp::BoolAnd {
        let lu = strip_bool_zext(func, lhs, defs);
        let ru = strip_bool_zext(func, rhs, defs);
        if let Some((cmp, a, b)) =
            match_cmp_and_ne(func, lu, ru, defs).or_else(|| match_cmp_and_ne(func, ru, lu, defs))
        {
            return Some(func.alloc_expr(PureExpr::Binary {
                op: cmp,
                bits: 1,
                lhs: a,
                rhs: b,
            }));
        }
    }

    None
}

fn match_sf_of_pair(
    func: &MidFunc,
    sf_id: ExprId,
    of_id: ExprId,
    defs: &DefExprMap,
) -> Option<(ExprId, ExprId)> {
    let of_e = strip_bool_zext(func, of_id, defs);
    let PureExpr::Binary {
        op: BinaryOp::SBorrow,
        lhs: a,
        rhs: b,
        ..
    } = func.exprs[of_e.index()]
    else {
        return None;
    };
    let sf_e = strip_bool_zext(func, sf_id, defs);
    let PureExpr::Binary {
        op: BinaryOp::SLt,
        lhs: diff,
        rhs: zero,
        ..
    } = func.exprs[sf_e.index()]
    else {
        return None;
    };
    if !is_const_val(func, zero, 0) {
        return None;
    }
    let du = unwrap_value(func, diff, defs, 4);
    if let PureExpr::Binary {
        op: BinaryOp::Sub,
        lhs: da,
        rhs: db,
        ..
    } = func.exprs[du.index()]
        && same_expr(func, a, da)
        && same_expr(func, b, db)
    {
        return Some((a, b));
    }
    None
}

fn extract_cmp_pair(
    func: &MidFunc,
    id: ExprId,
    defs: &DefExprMap,
) -> Option<(BinaryOp, ExprId, ExprId)> {
    let u = strip_bool_zext(func, id, defs);
    match func.exprs[u.index()] {
        PureExpr::Binary { op, lhs, rhs, .. } if op.is_int_cmp() => {
            if matches!(op, BinaryOp::Eq | BinaryOp::Ne) && is_const_val(func, rhs, 0) {
                let lu = unwrap_value(func, lhs, defs, 4);
                if let PureExpr::Binary {
                    op: BinaryOp::Sub,
                    lhs: a,
                    rhs: b,
                    ..
                } = func.exprs[lu.index()]
                {
                    return Some((op, a, b));
                }
            }
            Some((op, lhs, rhs))
        }
        PureExpr::Unary {
            op: UnaryOp::BoolNot,
            arg,
            ..
        } => {
            let (op, a, b) = extract_cmp_pair(func, arg, defs)?;
            Some((op.invert_cmp()?, a, b))
        }
        _ => None,
    }
}

fn match_cmp_or_eq(
    func: &MidFunc,
    cmp_id: ExprId,
    eq_id: ExprId,
    defs: &DefExprMap,
) -> Option<(BinaryOp, ExprId, ExprId)> {
    let (op1, a1, b1) = extract_cmp_pair(func, cmp_id, defs)?;
    let (op2, a2, b2) = extract_cmp_pair(func, eq_id, defs)?;
    if op2 != BinaryOp::Eq {
        return None;
    }
    let matches_ab = (same_expr(func, a1, a2) && same_expr(func, b1, b2))
        || (same_expr(func, a1, b2) && same_expr(func, b1, a2));
    if !matches_ab {
        return None;
    }
    let combined = match op1 {
        BinaryOp::ULt => BinaryOp::ULe,
        BinaryOp::UGt => BinaryOp::UGe,
        BinaryOp::SLt => BinaryOp::SLe,
        BinaryOp::SGt => BinaryOp::SGe,
        _ => return None,
    };
    Some((combined, a1, b1))
}

fn match_cmp_and_ne(
    func: &MidFunc,
    cmp_id: ExprId,
    ne_id: ExprId,
    defs: &DefExprMap,
) -> Option<(BinaryOp, ExprId, ExprId)> {
    let (op1, a1, b1) = extract_cmp_pair(func, cmp_id, defs)?;
    let (op2, a2, b2) = extract_cmp_pair(func, ne_id, defs)?;
    if op2 != BinaryOp::Ne {
        return None;
    }
    let matches_ab = (same_expr(func, a1, a2) && same_expr(func, b1, b2))
        || (same_expr(func, a1, b2) && same_expr(func, b1, a2));
    if !matches_ab {
        return None;
    }
    let combined = match op1 {
        BinaryOp::ULe => BinaryOp::ULt,
        BinaryOp::UGe => BinaryOp::UGt,
        BinaryOp::SLe => BinaryOp::SLt,
        BinaryOp::SGe => BinaryOp::SGt,
        _ => return None,
    };
    Some((combined, a1, b1))
}

pub(crate) fn match_rotate_or_bswap(
    func: &mut MidFunc,
    bits: u16,
    lhs: ExprId,
    rhs: ExprId,
    defs: &DefExprMap,
) -> Option<ExprId> {
    if bits > 128 {
        return None;
    }
    let lu = unwrap_value(func, lhs, defs, 2);
    let ru = unwrap_value(func, rhs, defs, 2);
    if let (
        PureExpr::Binary {
            op: op1,
            lhs: x1,
            rhs: c1_id,
            ..
        },
        PureExpr::Binary {
            op: op2,
            lhs: x2,
            rhs: c2_id,
            ..
        },
    ) = (
        func.exprs[lu.index()].clone(),
        func.exprs[ru.index()].clone(),
    ) && same_expr(func, x1, x2)
        && let (Some((_, c1)), Some((_, c2))) = (const_val(func, c1_id), const_val(func, c2_id))
        && c1.checked_add(c2) == Some(u128::from(bits))
        && c1 > 0
        && c2 > 0
    {
        if bits == 16 && c1 == 8 && c2 == 8 {
            return Some(func.alloc_expr(PureExpr::Unary {
                op: UnaryOp::Bswap,
                bits: 16,
                arg: x1,
            }));
        }
        let rot = match (op1, op2) {
            (BinaryOp::Shl, BinaryOp::LShr) => Some((BinaryOp::Rol, c1)),
            (BinaryOp::LShr, BinaryOp::Shl) => Some((BinaryOp::Ror, c1)),
            _ => None,
        };
        if let Some((rop, amt)) = rot {
            let amt_e = func.const_expr(bits, amt);
            return Some(func.alloc_expr(PureExpr::Binary {
                op: rop,
                bits,
                lhs: x1,
                rhs: amt_e,
            }));
        }
    }
    // 32-bit bswap: `((x << 24) | ((x & 0xff00) << 8) | ((x >> 8) & 0xff00) | (x >> 24))`
    if bits == 32
        && let Some(src) = match_bswap32(func, lhs, rhs, defs)
    {
        return Some(func.alloc_expr(PureExpr::Unary {
            op: UnaryOp::Bswap,
            bits: 32,
            arg: src,
        }));
    }
    None
}

fn collect_or_terms(func: &MidFunc, id: ExprId, defs: &DefExprMap, out: &mut Vec<ExprId>) {
    if out.len() > 8 {
        return;
    }
    let u = unwrap_value(func, id, defs, 1);
    if let PureExpr::Binary {
        op: BinaryOp::BitOr,
        lhs,
        rhs,
        ..
    } = func.exprs[u.index()]
    {
        collect_or_terms(func, lhs, defs, out);
        collect_or_terms(func, rhs, defs, out);
    } else {
        out.push(u);
    }
}

fn match_bswap32(func: &MidFunc, lhs: ExprId, rhs: ExprId, defs: &DefExprMap) -> Option<ExprId> {
    let mut terms = Vec::new();
    collect_or_terms(func, lhs, defs, &mut terms);
    collect_or_terms(func, rhs, defs, &mut terms);
    if terms.len() != 4 {
        return None;
    }
    let mut base: Option<ExprId> = None;
    let mut seen_lanes = [false; 4]; // dst byte index 0..=3 receiving src byte 3 - i
    for t in terms {
        let (x, src_byte, dst_byte) = match_byte_lane32(func, t, defs)?;
        if src_byte + dst_byte != 3 {
            return None;
        }
        match base {
            None => base = Some(x),
            Some(b) if !same_expr(func, b, x) => return None,
            _ => {}
        }
        seen_lanes[dst_byte] = true;
    }
    if seen_lanes == [true; 4] { base } else { None }
}

fn match_byte_lane32(
    func: &MidFunc,
    id: ExprId,
    defs: &DefExprMap,
) -> Option<(ExprId, usize, usize)> {
    let u = unwrap_value(func, id, defs, 2);
    match func.exprs[u.index()] {
        PureExpr::Binary {
            op: BinaryOp::Shl,
            lhs,
            rhs,
            ..
        } if is_const_val(func, rhs, 24) => Some((lhs, 0, 3)),
        PureExpr::Binary {
            op: BinaryOp::LShr,
            lhs,
            rhs,
            ..
        } if is_const_val(func, rhs, 24) => Some((lhs, 3, 0)),
        PureExpr::Binary {
            op: BinaryOp::Shl,
            lhs,
            rhs,
            ..
        } if is_const_val(func, rhs, 8) => {
            let lu = unwrap_value(func, lhs, defs, 2);
            if let PureExpr::Binary {
                op: BinaryOp::BitAnd,
                lhs: x,
                rhs: m,
                ..
            } = func.exprs[lu.index()]
                && is_const_val(func, m, 0xff00)
            {
                return Some((x, 1, 2));
            }
            None
        }
        PureExpr::Binary {
            op: BinaryOp::BitAnd,
            lhs,
            rhs,
            ..
        } => {
            let mask = const_val(func, rhs)?.1;
            let lu = unwrap_value(func, lhs, defs, 2);
            match (mask, &func.exprs[lu.index()]) {
                (
                    0xff00,
                    PureExpr::Binary {
                        op: BinaryOp::LShr,
                        lhs: x,
                        rhs: sh,
                        ..
                    },
                ) if is_const_val(func, *sh, 8) => Some((*x, 2, 1)),
                (
                    0x00ff_0000,
                    PureExpr::Binary {
                        op: BinaryOp::Shl,
                        lhs: x,
                        rhs: sh,
                        ..
                    },
                ) if is_const_val(func, *sh, 8) => Some((*x, 1, 2)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Verify `floor(magic * n / 2^p) == floor(n / d)` for ALL `0 <= n < 2^w` (`w` in `1..=64`),
/// and that the intermediate `2*w`-bit product `magic * n` cannot overflow.
#[must_use]
pub fn verify_unsigned_magic(w: u16, magic: u128, shift_total: u32, d: u128) -> bool {
    if w == 0 || w > 64 || d < 2 || magic == 0 || shift_total >= 2 * u32::from(w) {
        return false;
    }
    let max_n = bit_mask(w);
    let lhs1 = U256::mul_u128(magic, max_n);
    // Reject multipliers whose `2*w`-bit product wraps at `n = 2^w - 1`.
    if lhs1 >= U256::pow2(2 * u32::from(w)) {
        return false;
    }
    let pow_p = U256::pow2(shift_total);
    let md = U256::mul_u128(magic, d);
    if md < pow_p {
        return false;
    }
    let q1 = max_n / d;
    let r1 = max_n % d;
    // Check 1: at n = max_n, magic * max_n < (q1 + 1) * 2^p.
    let rhs1 = shift_left_u256(U256::from_u128(q1 + 1), shift_total);
    if lhs1 >= rhs1 {
        return false;
    }
    // Check 2: if r1 < d - 1 && q1 >= 1, at n = q1 * d - 1, magic * n < q1 * 2^p.
    if r1 < d - 1 && q1 >= 1 {
        let nc = q1 * d - 1;
        let lhs2 = U256::mul_u128(magic, nc);
        let rhs2 = shift_left_u256(U256::from_u128(q1), shift_total);
        if lhs2 >= rhs2 {
            return false;
        }
    }
    true
}

/// Verify signed magic division `trunc(n / d)` for ALL `-2^(w-1) <= n <= 2^(w-1) - 1` (`d >= 2`),
/// requiring `m * d > 2^p` (so negative multiples of `d` round cleanly with `+ sign_bit`) and
/// ensuring the signed `2*w`-bit product `m * n` cannot overflow.
#[must_use]
pub fn verify_signed_magic(w: u16, magic: i128, shift_total: u32, d: u128) -> bool {
    if !(2..=64).contains(&w) || d < 2 || magic <= 0 || shift_total >= 2 * u32::from(w) {
        return false;
    }
    let m = magic as u128;
    let max_pos = bit_mask(w - 1);
    let max_neg_abs = 1u128 << (w - 1);
    // Reject multipliers whose signed `2*w`-bit product overflows at `n = -2^(w-1)` (or `max_pos`).
    let wide_neg_limit = U256::pow2(2 * u32::from(w) - 1);
    let neg_prod = U256::mul_u128(m, max_neg_abs);
    if neg_prod >= wide_neg_limit {
        return false;
    }
    let pow_p = U256::pow2(shift_total);
    let md = U256::mul_u128(m, d);
    if md <= pow_p {
        return false;
    }
    // Positive bound: n in [0, max_pos] -> floor(m * n / 2^p) == n / d.
    let qp = max_pos / d;
    if U256::mul_u128(m, max_pos) >= shift_left_u256(U256::from_u128(qp + 1), shift_total) {
        return false;
    }
    if max_pos % d < d - 1 && qp >= 1 {
        let nc = qp * d - 1;
        if U256::mul_u128(m, nc) >= shift_left_u256(U256::from_u128(qp), shift_total) {
            return false;
        }
    }
    // Negative bound: for n = -k (1 <= k <= max_neg_abs), floor(-m*k / 2^p) + 1 == -(k / d).
    // That holds iff floor((m * k - 1) / 2^p) == k / d, i.e., q*2^p < m*k <= (q+1)*2^p.
    let qn = max_neg_abs / d;
    if neg_prod > shift_left_u256(U256::from_u128(qn + 1), shift_total) {
        return false;
    }
    if max_neg_abs % d < d - 1 && qn >= 1 {
        let nc = qn * d - 1;
        if U256::mul_u128(m, nc) > shift_left_u256(U256::from_u128(qn), shift_total) {
            return false;
        }
    }
    true
}

pub(crate) fn shift_left_u256(v: U256, sh: u32) -> U256 {
    if sh == 0 {
        v
    } else if sh < 128 {
        U256 {
            hi: (v.hi << sh) | (v.lo >> (128 - sh)),
            lo: v.lo << sh,
        }
    } else if sh < 256 {
        U256 {
            hi: v.lo << (sh - 128),
            lo: 0,
        }
    } else {
        U256::ZERO
    }
}

pub(crate) fn match_unsigned_magic_div(
    func: &mut MidFunc,
    bits: u16,
    lhs: ExprId,
    rhs: ExprId,
    defs: &DefExprMap,
) -> Option<ExprId> {
    let Ok(sh) = u32::try_from(const_val(func, rhs)?.1) else {
        return None;
    };
    let lu = unwrap_value(func, lhs, defs, 4);

    // Form A: `(ZExt(x:w) * magic:2w) >> (w + s)` inside wide `bits == 2*w`.
    if let Some((x, w, magic)) = match_wide_mul_const(func, lu, false, defs) {
        if sh >= 2 * u32::from(w) {
            return None;
        }
        let d = recover_divisor(magic, sh)?;
        if verify_unsigned_magic(w, magic, sh, d) {
            let d_e = func.const_expr(w, d);
            let div = func.alloc_expr(PureExpr::Binary {
                op: BinaryOp::UDiv,
                bits: w,
                lhs: x,
                rhs: d_e,
            });
            return Some(if bits == w {
                div
            } else {
                func.alloc_expr(PureExpr::Cast {
                    bits,
                    kind: CastKind::ZExt,
                    src: div,
                })
            });
        }
    }

    // Form B: `Extract(w, w, ZExt(x:w) * magic:2w) >> s` inside narrow `bits == w`.
    if let PureExpr::Extract {
        low_bit,
        bits: eb,
        src,
    } = func.exprs[lu.index()]
        && eb == bits
        && low_bit == bits
        && let su = unwrap_value(func, src, defs, 4)
        && let Some((x, w, magic)) = match_wide_mul_const(func, su, false, defs)
        && w == bits
        && sh < u32::from(w)
    {
        let total_sh = u32::from(w) + sh;
        let d = recover_divisor(magic, total_sh)?;
        if verify_unsigned_magic(w, magic, total_sh, d) {
            let d_e = func.const_expr(w, d);
            return Some(func.alloc_expr(PureExpr::Binary {
                op: BinaryOp::UDiv,
                bits: w,
                lhs: x,
                rhs: d_e,
            }));
        }
    }

    // Form C: `Trunc(w, (ZExt(x:w) * magic:2w) >> w) >> s` (split 32-bit magic division).
    if let PureExpr::Cast {
        kind: CastKind::Trunc,
        bits: tb,
        src,
    } = func.exprs[lu.index()]
        && tb == bits
        && let su = unwrap_value(func, src, defs, 4)
        && let PureExpr::Binary {
            op: BinaryOp::LShr,
            lhs: mul_id,
            rhs: hi_sh_id,
            ..
        } = func.exprs[su.index()]
        && let Some((_, hi_sh_u128)) = const_val(func, hi_sh_id)
        && let Ok(hi_sh) = u32::try_from(hi_sh_u128)
        && hi_sh >= u32::from(bits)
        && let mu = unwrap_value(func, mul_id, defs, 4)
        && let Some((x, w, magic)) = match_wide_mul_const(func, mu, false, defs)
        && w == bits
        && sh < u32::from(w)
    {
        let total_sh = hi_sh.saturating_add(sh);
        if total_sh < 2 * u32::from(w)
            && let Some(d) = recover_divisor(magic, total_sh)
            && verify_unsigned_magic(w, magic, total_sh, d)
        {
            let d_e = func.const_expr(w, d);
            return Some(func.alloc_expr(PureExpr::Binary {
                op: BinaryOp::UDiv,
                bits: w,
                lhs: x,
                rhs: d_e,
            }));
        }
    }

    crate::opt_magic_add::match_unsigned_magic_div_add(func, bits, lu, sh, defs)
}
