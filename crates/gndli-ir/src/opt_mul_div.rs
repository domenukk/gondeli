// SPDX-License-Identifier: MIT OR Apache-2.0
//! Shift-and-add/sub multiply recovery and exact signed magic-multiplier division recovery
//! for [`crate::opt_idioms`].

use gndli_core::{FastSet, new_fast_set};

use crate::ir::{
    BinaryOp, CastKind, ExprId, MidFunc, PureExpr, ValueId, ValueOrigin, bit_mask, sext_u128,
};
use crate::opt_idioms::{U256, verify_signed_magic};
use crate::opt_rules::{
    DefExprMap, const_val, is_const_val, same_expr, strip_bool_zext, unwrap_value,
};

/// Maximum shift exponent recognized as a multiply-by-constant factor.
const MAX_MUL_SHIFT: u128 = 16;

/// Maximum constant multiplier coefficient synthesized from shift-and-add/sub idioms.
const MAX_MUL_COEFF: u128 = 65_535;

/// Maximum unwrap hops through `Value` and `Trunc(w, SExt/ZExt(W, x))` wrappers.
const MAX_UNWRAP_HOPS: usize = 4;

/// Maximum total shift exponent accepted by [`recover_divisor`].
const MAX_MAGIC_SHIFT: u32 = 192;

/// Maximum phi recursion depth when proving a 64-bit SSA value is sign-extended from 32 bits.
const MAX_SEXT_PHI_DEPTH: usize = 6;

/// Unwrap SSA `Assign` chains as well as width-preserving `Trunc(w, SExt/ZExt(W, x))` roundtrips
/// (common on RISC-V 64 `*w` instructions such as `slliw` followed by `addw`).
pub(crate) fn unwrap_same_width(
    func: &MidFunc,
    mut id: ExprId,
    defs: &DefExprMap,
    depth: usize,
) -> ExprId {
    for _ in 0..depth {
        let u = unwrap_value(func, id, defs, 2);
        if let PureExpr::Cast {
            kind: CastKind::Trunc,
            bits: tb,
            src,
        } = func.exprs[u.index()]
        {
            let su = unwrap_value(func, src, defs, 2);
            if let PureExpr::Cast {
                kind: CastKind::SExt | CastKind::ZExt,
                src: inner,
                ..
            } = func.exprs[su.index()]
                && func.expr_bits(inner) == Some(tb)
            {
                id = inner;
                continue;
            }
        }
        return u;
    }
    id
}

fn same_unwrapped(func: &MidFunc, a: ExprId, b: ExprId, defs: &DefExprMap) -> bool {
    same_expr(func, a, b)
        || same_expr(
            func,
            unwrap_same_width(func, a, defs, MAX_UNWRAP_HOPS),
            unwrap_same_width(func, b, defs, MAX_UNWRAP_HOPS),
        )
}

/// Fold shift-and-add/sub multiply idioms (`(x << k) + x`, `(x << k) - x`,
/// `(x << a) +/- (x << b)`, `(x * c) +/- x`) into `x * coeff` in modular `bits`-wide Mid-IR.
///
/// Avoids emitting power-of-two constants (which `opt_rules` canonicalizes to shifts) so
/// rewriting never oscillates.
pub(crate) fn match_mul_idiom(
    func: &mut MidFunc,
    op: BinaryOp,
    bits: u16,
    lhs: ExprId,
    rhs: ExprId,
    defs: &DefExprMap,
) -> Option<ExprId> {
    if !(8..=64).contains(&bits) {
        return None;
    }
    let scale_of = |func: &MidFunc, id: ExprId, target: ExprId| -> Option<u128> {
        let u = unwrap_same_width(func, id, defs, MAX_UNWRAP_HOPS);
        if same_unwrapped(func, u, target, defs) {
            return Some(1);
        }
        match func.exprs[u.index()] {
            PureExpr::Binary {
                op: BinaryOp::Shl,
                lhs: x,
                rhs: sh,
                ..
            } => {
                let (_, k) = const_val(func, sh)?;
                if !(1..=MAX_MUL_SHIFT).contains(&k) || k >= u128::from(bits) {
                    return None;
                }
                if same_unwrapped(func, x, target, defs) {
                    Some(1u128 << (k as u32))
                } else {
                    let xu = unwrap_same_width(func, x, defs, 2);
                    if let PureExpr::Binary {
                        op: BinaryOp::Mul,
                        lhs: mx,
                        rhs: mc,
                        ..
                    } = func.exprs[xu.index()]
                        && same_unwrapped(func, mx, target, defs)
                    {
                        let (_, c) = const_val(func, mc)?;
                        c.checked_mul(1u128 << (k as u32))
                            .filter(|&v| v <= MAX_MUL_COEFF)
                    } else {
                        None
                    }
                }
            }
            PureExpr::Binary {
                op: BinaryOp::Mul,
                lhs: x,
                rhs: c,
                ..
            } if same_unwrapped(func, x, target, defs) => {
                let (_, k) = const_val(func, c)?;
                (2..=MAX_MUL_COEFF).contains(&k).then_some(k)
            }
            PureExpr::Binary {
                op: BinaryOp::Add,
                lhs: a,
                rhs: b,
                ..
            } if same_unwrapped(func, a, target, defs) && same_unwrapped(func, b, target, defs) => {
                Some(2)
            }
            _ => None,
        }
    };
    let (base, coeff) = match op {
        BinaryOp::Add => {
            if let Some(s) = scale_of(func, lhs, rhs)
                && s >= 2
            {
                (rhs, s + 1)
            } else if let Some(s) = scale_of(func, rhs, lhs)
                && s >= 2
            {
                (lhs, s + 1)
            } else {
                let pair = match_same_base_scaled_pair(func, bits, lhs, rhs, defs)?;
                (pair.base, pair.s1.saturating_add(pair.s2))
            }
        }
        BinaryOp::Sub => {
            if let Some(s) = scale_of(func, lhs, rhs)
                && s >= 3
            {
                (rhs, s - 1)
            } else if let Some(pair) = match_same_base_scaled_pair(func, bits, lhs, rhs, defs)
                && pair.s1 > pair.s2 + 1
            {
                (pair.base, pair.s1 - pair.s2)
            } else {
                return None;
            }
        }
        _ => return None,
    };
    let mask = bit_mask(bits);
    if coeff > mask || coeff < 2 || coeff.is_power_of_two() {
        return None;
    }
    let c_e = func.const_expr(bits, coeff);
    Some(func.alloc_expr(PureExpr::Binary {
        op: BinaryOp::Mul,
        bits,
        lhs: base,
        rhs: c_e,
    }))
}

struct ScaledPair {
    base: ExprId,
    s1: u128,
    s2: u128,
}

fn extract_mul_or_shl_term(
    func: &MidFunc,
    bits: u16,
    id: ExprId,
    defs: &DefExprMap,
) -> Option<(ExprId, u128)> {
    let u = unwrap_same_width(func, id, defs, MAX_UNWRAP_HOPS);
    match func.exprs[u.index()] {
        PureExpr::Binary {
            op: BinaryOp::Mul,
            lhs,
            rhs,
            ..
        } => {
            let (_, c) = const_val(func, rhs)?;
            (2..=MAX_MUL_COEFF).contains(&c).then_some((lhs, c))
        }
        PureExpr::Binary {
            op: BinaryOp::Shl,
            lhs,
            rhs,
            ..
        } => {
            let (_, k) = const_val(func, rhs)?;
            ((1..=MAX_MUL_SHIFT).contains(&k) && k < u128::from(bits))
                .then_some((lhs, 1u128 << (k as u32)))
        }
        _ => None,
    }
}

fn match_same_base_scaled_pair(
    func: &MidFunc,
    bits: u16,
    lhs: ExprId,
    rhs: ExprId,
    defs: &DefExprMap,
) -> Option<ScaledPair> {
    let (b1, s1) = extract_mul_or_shl_term(func, bits, lhs, defs)?;
    let (b2, s2) = extract_mul_or_shl_term(func, bits, rhs, defs)?;
    same_unwrapped(func, b1, b2, defs).then_some(ScaledPair { base: b1, s1, s2 })
}

/// Match `hi - (x >>s (w-1))` or `hi + (x >>u (w-1))` signed magic-multiplier division.
pub(crate) fn match_signed_magic_div(
    func: &mut MidFunc,
    bits: u16,
    lhs: ExprId,
    rhs: ExprId,
    is_sub: bool,
    defs: &DefExprMap,
) -> Option<ExprId> {
    if is_sub {
        try_signed_magic_order(func, bits, lhs, rhs, true, defs)
    } else {
        try_signed_magic_order(func, bits, lhs, rhs, false, defs)
            .or_else(|| try_signed_magic_order(func, bits, rhs, lhs, false, defs))
    }
}

/// Return `true` when a 64-bit SSA expression is provably sign-extended from its low 32 bits
/// (e.g. `SExt(64, i32)`, an `i32`-range constant, or a `Phi` whose every incoming operand is
/// inductively sign-extended from 32 bits, as produced by RISC-V 64 `addiw` loop counters).
/// Result of checking whether a 64-bit SSA expression is sign-extended from 32 bits.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Sext32Res {
    /// Definitely not proven.
    No,
    /// Only closed over an already-active `visiting` phi cycle (no concrete base witness).
    CycleOnly,
    /// Proven with at least one concrete non-cycle base witness (`Const`/`SExt`/`ZExt`).
    Grounded,
}

fn is_sext32_in_64(
    func: &MidFunc,
    id: ExprId,
    defs: &DefExprMap,
    visiting: &mut FastSet<ValueId>,
    depth: usize,
) -> bool {
    check_sext32_expr(func, id, defs, visiting, depth) == Sext32Res::Grounded
}

fn check_sext32_expr(
    func: &MidFunc,
    id: ExprId,
    defs: &DefExprMap,
    visiting: &mut FastSet<ValueId>,
    depth: usize,
) -> Sext32Res {
    if depth > MAX_SEXT_PHI_DEPTH || func.expr_bits(id) != Some(64) {
        return Sext32Res::No;
    }
    let u = unwrap_value(func, id, defs, 3);
    match func.exprs[u.index()] {
        PureExpr::Const { bits: 64, value } => {
            let sv = sext_u128(value, 64);
            if (i128::from(i32::MIN)..=i128::from(i32::MAX)).contains(&sv) {
                Sext32Res::Grounded
            } else {
                Sext32Res::No
            }
        }
        PureExpr::Cast {
            kind: CastKind::SExt,
            bits: 64,
            src,
        } => {
            if func.expr_bits(src).is_some_and(|b| b <= 32) {
                Sext32Res::Grounded
            } else {
                Sext32Res::No
            }
        }
        PureExpr::Cast {
            kind: CastKind::ZExt,
            bits: 64,
            src,
        } => {
            if func.expr_bits(src).is_some_and(|b| b <= 31) {
                Sext32Res::Grounded
            } else {
                Sext32Res::No
            }
        }
        PureExpr::Value(v) => check_sext32_phi_val(func, v, defs, visiting, depth),
        _ => Sext32Res::No,
    }
}

fn check_sext32_phi_val(
    func: &MidFunc,
    v: ValueId,
    defs: &DefExprMap,
    visiting: &mut FastSet<ValueId>,
    depth: usize,
) -> Sext32Res {
    if depth > MAX_SEXT_PHI_DEPTH || func.values[v.index()].bits != 64 {
        return Sext32Res::No;
    }
    if !visiting.insert(v) {
        return Sext32Res::CycleOnly;
    }
    let res = if let ValueOrigin::Phi(bb) = func.values[v.index()].origin
        && let Some(block) = func.blocks.get(&bb)
        && let Some(phi) = block.phis.iter().find(|p| p.dst == v)
        && !phi.incoming.is_empty()
    {
        let mut has_base = false;
        let all_ok = phi.incoming.iter().all(|&(_, iv)| {
            let sub = if visiting.contains(&iv) {
                Sext32Res::CycleOnly
            } else if let Some(&de) = defs.get(&iv) {
                check_sext32_expr(func, de, defs, visiting, depth + 1)
            } else if matches!(func.values[iv.index()].origin, ValueOrigin::Phi(_)) {
                check_sext32_phi_val(func, iv, defs, visiting, depth + 1)
            } else {
                Sext32Res::No
            };
            if sub == Sext32Res::Grounded {
                has_base = true;
            }
            sub != Sext32Res::No
        });
        if !all_ok {
            Sext32Res::No
        } else if has_base {
            Sext32Res::Grounded
        } else {
            Sext32Res::CycleOnly
        }
    } else {
        Sext32Res::No
    };
    let _rem = visiting.remove(&v);
    res
}

struct WideMulMatch {
    x: ExprId,
    w: u16,
    magic: u128,
    /// When `true`, `x` is a 64-bit value provably sign-extended from 32 bits (`w == 32`).
    x_is_sext64: bool,
}

fn match_signed_wide_mul(func: &MidFunc, id: ExprId, defs: &DefExprMap) -> Option<WideMulMatch> {
    if let Some((x, w, magic)) = match_wide_mul_const(func, id, true, defs) {
        return Some(WideMulMatch {
            x,
            w,
            magic,
            x_is_sext64: false,
        });
    }
    let PureExpr::Binary {
        op: BinaryOp::Mul,
        bits: 64,
        lhs,
        rhs,
    } = func.exprs[id.index()]
    else {
        return None;
    };
    let (ext_id, magic) = if let Some((_, c)) = const_val(func, rhs) {
        (lhs, c)
    } else if let Some((_, c)) = const_val(func, lhs) {
        (rhs, c)
    } else {
        return None;
    };
    let mut visiting = new_fast_set();
    if is_sext32_in_64(func, ext_id, defs, &mut visiting, 0) {
        Some(WideMulMatch {
            x: ext_id,
            w: 32,
            magic,
            x_is_sext64: true,
        })
    } else {
        None
    }
}

fn matches_magic_operand(
    func: &MidFunc,
    cand: ExprId,
    wm: &WideMulMatch,
    defs: &DefExprMap,
) -> bool {
    if !wm.x_is_sext64 {
        return same_unwrapped(func, cand, wm.x, defs);
    }
    let cu = unwrap_value(func, cand, defs, MAX_UNWRAP_HOPS);
    if same_unwrapped(func, cu, wm.x, defs) {
        return true;
    }
    if let PureExpr::Cast {
        kind: CastKind::Trunc,
        bits: 32,
        src,
    } = func.exprs[cu.index()]
    {
        return same_unwrapped(func, src, wm.x, defs);
    }
    false
}

fn try_signed_magic_order(
    func: &mut MidFunc,
    bits: u16,
    hi_part: ExprId,
    sign_part: ExprId,
    is_sub: bool,
    defs: &DefExprMap,
) -> Option<ExprId> {
    if bits != 32 && bits != 64 {
        return None;
    }
    let hu = unwrap_same_width(func, hi_part, defs, MAX_UNWRAP_HOPS);
    let (wm, total_sh) = match func.exprs[hu.index()] {
        PureExpr::Binary {
            op: BinaryOp::AShr,
            lhs,
            rhs,
            ..
        } => {
            let Ok(s) = u32::try_from(const_val(func, rhs)?.1) else {
                return None;
            };
            let lu = unwrap_value(func, lhs, defs, MAX_UNWRAP_HOPS);
            if let PureExpr::Extract {
                low_bit,
                bits: eb,
                src,
            } = func.exprs[lu.index()]
                && eb == bits
                && low_bit == bits
            {
                let su = unwrap_value(func, src, defs, MAX_UNWRAP_HOPS);
                let wm = match_signed_wide_mul(func, su, defs)?;
                if s >= u32::from(wm.w) {
                    return None;
                }
                let sh = u32::from(wm.w) + s;
                (wm, sh)
            } else {
                let wm = match_signed_wide_mul(func, lu, defs)?;
                if s >= 2 * u32::from(wm.w) {
                    return None;
                }
                (wm, s)
            }
        }
        PureExpr::Extract {
            low_bit,
            bits: eb,
            src,
        } if eb == bits && low_bit == bits => {
            let su = unwrap_value(func, src, defs, MAX_UNWRAP_HOPS);
            let wm = match_signed_wide_mul(func, su, defs)?;
            let sh = u32::from(wm.w);
            (wm, sh)
        }
        PureExpr::Cast {
            kind: CastKind::Trunc,
            src,
            ..
        } => {
            let su = unwrap_value(func, src, defs, MAX_UNWRAP_HOPS);
            let PureExpr::Binary {
                op: shift_op @ (BinaryOp::AShr | BinaryOp::LShr),
                lhs,
                rhs,
                ..
            } = func.exprs[su.index()]
            else {
                return None;
            };
            let Ok(s) = u32::try_from(const_val(func, rhs)?.1) else {
                return None;
            };
            let lu = unwrap_value(func, lhs, defs, MAX_UNWRAP_HOPS);
            let wm = match_signed_wide_mul(func, lu, defs)?;
            if s >= 2 * u32::from(wm.w) {
                return None;
            }
            if shift_op == BinaryOp::LShr && s != 0 && s != u32::from(wm.w) {
                return None;
            }
            (wm, s)
        }
        _ => return None,
    };
    let w = wm.w;
    if w != bits {
        return None;
    }
    // Check `sign_part`: for `Add`, `x >>u (w - 1)` / `ZExt(x <s 0)` / `hi_base >>u (w - 1)`;
    // for `Sub`, `x >>s (w - 1)` (since `hi - (x >>s (w - 1)) == hi + (x >>u (w - 1))`).
    let sp = unwrap_same_width(func, sign_part, defs, MAX_UNWRAP_HOPS);
    let sign_ok = if is_sub {
        match func.exprs[sp.index()] {
            PureExpr::Binary {
                op: BinaryOp::AShr,
                lhs,
                rhs,
                ..
            } if is_const_val(func, rhs, u128::from(w - 1)) => {
                matches_magic_operand(func, lhs, &wm, defs)
            }
            PureExpr::Cast {
                kind: CastKind::Trunc,
                src,
                ..
            } => {
                let su = unwrap_value(func, src, defs, MAX_UNWRAP_HOPS);
                match func.exprs[su.index()] {
                    PureExpr::Binary {
                        op: BinaryOp::AShr,
                        lhs,
                        rhs,
                        ..
                    } if is_const_val(func, rhs, u128::from(w - 1))
                        || (wm.x_is_sext64 && is_const_val(func, rhs, 63)) =>
                    {
                        let lu = unwrap_value(func, lhs, defs, MAX_UNWRAP_HOPS);
                        matches_magic_operand(func, lu, &wm, defs)
                            || matches!(
                                func.exprs[lu.index()],
                                PureExpr::Cast { kind: CastKind::SExt, src: sx, .. }
                                    if matches_magic_operand(func, sx, &wm, defs)
                            )
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    } else {
        match func.exprs[sp.index()] {
            PureExpr::Binary {
                op: BinaryOp::LShr,
                lhs,
                rhs,
                ..
            } if is_const_val(func, rhs, u128::from(w - 1)) => {
                matches_magic_operand(func, lhs, &wm, defs) || same_expr(func, lhs, hi_part)
            }
            PureExpr::Cast {
                kind: CastKind::ZExt,
                src,
                ..
            } => {
                let su = strip_bool_zext(func, src, defs);
                matches!(
                    func.exprs[su.index()],
                    PureExpr::Binary {
                        op: BinaryOp::SLt,
                        lhs,
                        rhs,
                        ..
                    } if matches_magic_operand(func, lhs, &wm, defs) && is_const_val(func, rhs, 0)
                )
            }
            _ => false,
        }
    };
    if !sign_ok {
        return None;
    }
    let d = recover_divisor(wm.magic, total_sh)?;
    let magic_s = i128::try_from(wm.magic).unwrap_or(0);
    if verify_signed_magic(w, magic_s, total_sh, d) {
        let dividend = if wm.x_is_sext64 {
            func.alloc_expr(PureExpr::Cast {
                bits: 32,
                kind: CastKind::Trunc,
                src: wm.x,
            })
        } else {
            wm.x
        };
        let d_e = func.const_expr(w, d);
        return Some(func.alloc_expr(PureExpr::Binary {
            op: BinaryOp::SDiv,
            bits: w,
            lhs: dividend,
            rhs: d_e,
        }));
    }
    None
}

pub(crate) fn match_wide_mul_const(
    func: &MidFunc,
    id: ExprId,
    signed: bool,
    defs: &DefExprMap,
) -> Option<(ExprId, u16, u128)> {
    let PureExpr::Binary {
        op: BinaryOp::Mul,
        bits: mb,
        lhs,
        rhs,
    } = func.exprs[id.index()]
    else {
        return None;
    };
    if mb != 64 && mb != 128 {
        return None;
    }
    let (ext_id, magic) = if let Some((_, c)) = const_val(func, rhs) {
        (lhs, c)
    } else if let Some((_, c)) = const_val(func, lhs) {
        (rhs, c)
    } else {
        return None;
    };
    let mut eu = unwrap_value(func, ext_id, defs, 3);
    if !signed
        && let PureExpr::Binary {
            op: BinaryOp::BitAnd,
            lhs: inner,
            rhs: mask_id,
            ..
        } = func.exprs[eu.index()]
        && let Some((_, mv)) = const_val(func, mask_id)
        && mv == bit_mask(mb / 2)
    {
        eu = unwrap_value(func, inner, defs, 2);
    }
    let expected_kind = if signed {
        CastKind::SExt
    } else {
        CastKind::ZExt
    };
    if let PureExpr::Cast { kind, src, .. } = func.exprs[eu.index()]
        && kind == expected_kind
    {
        let w = func.expr_bits(src)?;
        if w * 2 == mb {
            return Some((src, w, magic));
        }
    }
    None
}

pub(crate) fn recover_divisor(magic: u128, shift_total: u32) -> Option<u128> {
    if magic == 0 || shift_total >= MAX_MAGIC_SHIFT {
        return None;
    }
    let pow_p = U256::pow2(shift_total);
    let (q, r) = pow_p.div_rem(U256::from_u128(magic));
    if q.hi != 0 {
        return None;
    }
    let d = if r.is_zero() {
        q.lo
    } else {
        q.lo.checked_add(1)?
    };
    if d >= 2 { Some(d) } else { None }
}
