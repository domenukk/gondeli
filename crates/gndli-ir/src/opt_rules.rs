//! Algebraic, flag-idiom, bit-manipulation, rotate, `bswap`, and magic-multiplier division rules.
//!
//! All rewrites are strictly bit-width exact (`1..=128` bits; wider SIMD expressions pass through
//! safely untouched) and use exact `u256` boundary checks for division-by-constant recovery.

use std::collections::BTreeMap;

use crate::ir::{
    BinaryOp, CastKind, ExprId, MidFunc, PureExpr, UnaryOp, ValueId, bit_mask, mask_u128, sext_u128,
};

/// Map from SSA [`ValueId`] to its defining pure [`ExprId`] (for single-def `Assign` chains).
pub type DefExprMap = BTreeMap<ValueId, ExprId>;

use crate::opt_idioms::{
    match_flag_idiom, match_mul_idiom, match_rotate_or_bswap, match_signed_magic_div,
    match_unsigned_magic_div,
};
pub use crate::opt_idioms::{verify_signed_magic, verify_unsigned_magic};

/// Evaluate a pure unary operation on a constant `arg` of width `arg_bits` (`<= 128`).
#[must_use]
pub fn eval_unary_const(op: UnaryOp, out_bits: u16, arg_bits: u16, arg: u128) -> Option<u128> {
    if out_bits == 0 || out_bits > 128 || arg_bits == 0 || arg_bits > 128 {
        return None;
    }
    let a = mask_u128(arg, arg_bits);
    let res = match op {
        UnaryOp::Neg => mask_u128(a.wrapping_neg(), out_bits),
        UnaryOp::BitNot => mask_u128(!a, out_bits),
        UnaryOp::BoolNot => u128::from(a == 0),
        UnaryOp::PopCount => mask_u128(u128::from(a.count_ones()), out_bits),
        UnaryOp::LzCount => {
            let leading = a.leading_zeros().saturating_sub(128 - u32::from(arg_bits));
            mask_u128(u128::from(leading), out_bits)
        }
        UnaryOp::Bswap => match out_bits {
            16 => u128::from((a as u16).swap_bytes()),
            32 => u128::from((a as u32).swap_bytes()),
            64 => u128::from((a as u64).swap_bytes()),
            128 => a.swap_bytes(),
            _ => return None,
        },
        _ => return None,
    };
    Some(res)
}

/// Evaluate a pure binary operation on constants of width `in_bits` (`<= 128`).
#[must_use]
pub fn eval_binary_const(
    op: BinaryOp,
    out_bits: u16,
    lhs_bits: u16,
    lhs_raw: u128,
    rhs_bits: u16,
    rhs_raw: u128,
) -> Option<u128> {
    if out_bits == 0
        || out_bits > 128
        || lhs_bits == 0
        || lhs_bits > 128
        || rhs_bits == 0
        || rhs_bits > 128
    {
        return None;
    }
    let a = mask_u128(lhs_raw, lhs_bits);
    let b = mask_u128(rhs_raw, rhs_bits);
    let sa = sext_u128(a, lhs_bits);
    let sb = sext_u128(b, rhs_bits);
    let mask = bit_mask(out_bits);

    let res = match op {
        BinaryOp::Add => a.wrapping_add(b) & mask,
        BinaryOp::Sub => a.wrapping_sub(b) & mask,
        BinaryOp::Mul => a.wrapping_mul(b) & mask,
        BinaryOp::UDiv => {
            if b == 0 {
                return None;
            }
            (a / b) & mask
        }
        BinaryOp::SDiv => {
            if sb == 0
                || (lhs_bits < 128 && sa == -(1i128 << (lhs_bits - 1)) && sb == -1)
                || (lhs_bits == 128 && sa == i128::MIN && sb == -1)
            {
                return None;
            }
            (sa.wrapping_div(sb) as u128) & mask
        }
        BinaryOp::URem => {
            if b == 0 {
                return None;
            }
            (a % b) & mask
        }
        BinaryOp::SRem => {
            if sb == 0
                || (lhs_bits < 128 && sa == -(1i128 << (lhs_bits - 1)) && sb == -1)
                || (lhs_bits == 128 && sa == i128::MIN && sb == -1)
            {
                return None;
            }
            (sa.wrapping_rem(sb) as u128) & mask
        }
        BinaryOp::Carry => {
            if lhs_bits == 128 {
                u128::from(a.overflowing_add(b).1)
            } else {
                u128::from(((a + b) >> lhs_bits) != 0)
            }
        }
        BinaryOp::SCarry => {
            let sum = mask_u128(a.wrapping_add(b), lhs_bits);
            let sign_bit = 1u128 << (lhs_bits - 1);
            let overflow = ((a ^ sum) & (b ^ sum) & sign_bit) != 0;
            u128::from(overflow)
        }
        BinaryOp::SBorrow => {
            let diff = mask_u128(a.wrapping_sub(b), lhs_bits);
            let sign_bit = 1u128 << (lhs_bits - 1);
            let overflow = ((a ^ b) & (a ^ diff) & sign_bit) != 0;
            u128::from(overflow)
        }
        BinaryOp::BitAnd => (a & b) & mask,
        BinaryOp::BitOr => (a | b) & mask,
        BinaryOp::BitXor => (a ^ b) & mask,
        BinaryOp::Shl => {
            if b >= u128::from(out_bits) {
                0
            } else {
                a.wrapping_shl(b as u32) & mask
            }
        }
        BinaryOp::LShr => {
            if b >= u128::from(lhs_bits) {
                0
            } else {
                a.wrapping_shr(b as u32) & mask
            }
        }
        BinaryOp::AShr => {
            if b >= u128::from(lhs_bits) {
                if sa < 0 { mask } else { 0 }
            } else {
                (sa.wrapping_shr(b as u32) as u128) & mask
            }
        }
        BinaryOp::Rol => {
            let r = (b % u128::from(out_bits)) as u32;
            let w = u32::from(out_bits);
            if r == 0 {
                a & mask
            } else {
                ((a << r) | (a >> (w - r))) & mask
            }
        }
        BinaryOp::Ror => {
            let r = (b % u128::from(out_bits)) as u32;
            let w = u32::from(out_bits);
            if r == 0 {
                a & mask
            } else {
                ((a >> r) | (a << (w - r))) & mask
            }
        }
        BinaryOp::Eq => u128::from(a == b),
        BinaryOp::Ne => u128::from(a != b),
        BinaryOp::ULt => u128::from(a < b),
        BinaryOp::ULe => u128::from(a <= b),
        BinaryOp::UGt => u128::from(a > b),
        BinaryOp::UGe => u128::from(a >= b),
        BinaryOp::SLt => u128::from(sa < sb),
        BinaryOp::SLe => u128::from(sa <= sb),
        BinaryOp::SGt => u128::from(sa > sb),
        BinaryOp::SGe => u128::from(sa >= sb),
        BinaryOp::UMin => a.min(b) & mask,
        BinaryOp::UMax => a.max(b) & mask,
        BinaryOp::SMin => (sa.min(sb) as u128) & mask,
        BinaryOp::SMax => (sa.max(sb) as u128) & mask,
        BinaryOp::BoolAnd => u128::from(a != 0 && b != 0),
        BinaryOp::BoolOr => u128::from(a != 0 || b != 0),
        BinaryOp::BoolXor => u128::from((a != 0) != (b != 0)),
        _ => return None,
    };
    Some(res)
}

/// Apply one round of local algebraic, cast, flag-idiom, rotate, `bswap`, and magic-division
/// simplification to `id`, returning a replacement [`ExprId`] if simplified.
pub fn simplify_expr_once(func: &mut MidFunc, id: ExprId, defs: &DefExprMap) -> Option<ExprId> {
    let expr = func.exprs[id.index()].clone();
    match expr {
        PureExpr::Cast { bits, kind, src } => simplify_cast(func, bits, kind, src, defs),
        PureExpr::Extract { low_bit, bits, src } => {
            simplify_extract(func, low_bit, bits, src, defs)
        }
        PureExpr::Insert {
            low_bit,
            bits,
            dst,
            src,
        } => simplify_insert(func, low_bit, bits, dst, src),
        PureExpr::Concat { bits, hi, lo } => simplify_concat(func, bits, hi, lo),
        PureExpr::Unary { op, bits, arg } => simplify_unary(func, op, bits, arg, defs),
        PureExpr::Select {
            bits,
            cond,
            then_val,
            else_val,
        } => simplify_select(func, bits, cond, then_val, else_val, defs),
        PureExpr::Binary { op, bits, lhs, rhs } => simplify_binary(func, op, bits, lhs, rhs, defs),
        _ => None,
    }
}

pub(crate) fn unwrap_value(
    func: &MidFunc,
    mut id: ExprId,
    defs: &DefExprMap,
    depth: usize,
) -> ExprId {
    for _ in 0..depth {
        match &func.exprs[id.index()] {
            PureExpr::Value(v) => {
                if let Some(&d) = defs.get(v)
                    && d != id
                {
                    id = d;
                    continue;
                }
                break;
            }
            _ => break,
        }
    }
    id
}

pub(crate) fn strip_bool_zext(func: &MidFunc, id: ExprId, defs: &DefExprMap) -> ExprId {
    let u = unwrap_value(func, id, defs, 4);
    match &func.exprs[u.index()] {
        PureExpr::Cast {
            kind: CastKind::ZExt,
            src,
            ..
        } if func.expr_bits(*src) == Some(1) => strip_bool_zext(func, *src, defs),
        PureExpr::Binary {
            op: BinaryOp::Ne,
            lhs,
            rhs,
            ..
        } if is_const_val(func, *rhs, 0) && func.expr_bits(*lhs) == Some(1) => {
            strip_bool_zext(func, *lhs, defs)
        }
        PureExpr::Binary {
            op: BinaryOp::Ne,
            lhs,
            rhs,
            ..
        } if is_const_val(func, *rhs, 0) => {
            let lu = unwrap_value(func, *lhs, defs, 2);
            if let PureExpr::Cast {
                kind: CastKind::ZExt,
                src,
                ..
            } = func.exprs[lu.index()]
                && func.expr_bits(src) == Some(1)
            {
                return strip_bool_zext(func, src, defs);
            }
            u
        }
        _ => u,
    }
}

pub(crate) fn const_val(func: &MidFunc, id: ExprId) -> Option<(u16, u128)> {
    match func.exprs[id.index()] {
        PureExpr::Const { bits, value } if bits <= 128 => Some((bits, mask_u128(value, bits))),
        _ => None,
    }
}

pub(crate) fn is_const_val(func: &MidFunc, id: ExprId, target: u128) -> bool {
    const_val(func, id).is_some_and(|(b, v)| v == mask_u128(target, b))
}

pub(crate) fn same_expr(func: &MidFunc, a: ExprId, b: ExprId) -> bool {
    same_expr_depth(func, a, b, 4)
}

fn same_expr_depth(func: &MidFunc, a: ExprId, b: ExprId, depth: usize) -> bool {
    if a == b {
        return true;
    }
    match (&func.exprs[a.index()], &func.exprs[b.index()]) {
        (PureExpr::Value(va), PureExpr::Value(vb)) => va == vb,
        (
            PureExpr::Const {
                bits: ba,
                value: va,
            },
            PureExpr::Const {
                bits: bb,
                value: vb,
            },
        ) => ba == bb && va == vb,
        (PureExpr::AddrOf { bits: ba, slot: sa }, PureExpr::AddrOf { bits: bb, slot: sb }) => {
            ba == bb && sa == sb
        }
        (
            PureExpr::GlobalAddr { bits: ba, addr: aa },
            PureExpr::GlobalAddr { bits: bb, addr: ab },
        ) => ba == bb && aa == ab,
        (
            PureExpr::Extract {
                low_bit: la,
                bits: ba,
                src: sa,
            },
            PureExpr::Extract {
                low_bit: lb,
                bits: bb,
                src: sb,
            },
        ) if depth > 0 => la == lb && ba == bb && same_expr_depth(func, *sa, *sb, depth - 1),
        (
            PureExpr::Cast {
                bits: ba,
                kind: ka,
                src: sa,
            },
            PureExpr::Cast {
                bits: bb,
                kind: kb,
                src: sb,
            },
        ) if depth > 0 => ba == bb && ka == kb && same_expr_depth(func, *sa, *sb, depth - 1),
        (
            PureExpr::Unary {
                op: oa,
                bits: ba,
                arg: aa,
            },
            PureExpr::Unary {
                op: ob,
                bits: bb,
                arg: ab,
            },
        ) if depth > 0 => oa == ob && ba == bb && same_expr_depth(func, *aa, *ab, depth - 1),
        (
            PureExpr::Binary {
                op: oa,
                bits: ba,
                lhs: la,
                rhs: ra,
            },
            PureExpr::Binary {
                op: ob,
                bits: bb,
                lhs: lb,
                rhs: rb,
            },
        ) if depth > 0 => {
            oa == ob
                && ba == bb
                && same_expr_depth(func, *la, *lb, depth - 1)
                && same_expr_depth(func, *ra, *rb, depth - 1)
        }
        _ => func.exprs[a.index()] == func.exprs[b.index()],
    }
}

fn simplify_cast(
    func: &mut MidFunc,
    bits: u16,
    kind: CastKind,
    src: ExprId,
    defs: &DefExprMap,
) -> Option<ExprId> {
    let sb = func.expr_bits(src)?;
    if sb == bits && matches!(kind, CastKind::ZExt | CastKind::SExt | CastKind::Trunc) {
        return Some(src);
    }
    if let Some((_, val)) = const_val(func, src)
        && bits <= 128
    {
        match kind {
            CastKind::ZExt | CastKind::Trunc | CastKind::Bitcast => {
                return Some(func.const_expr(bits, val));
            }
            CastKind::SExt => {
                let s = sext_u128(val, sb);
                return Some(func.const_expr(bits, s as u128));
            }
            _ => {}
        }
    }
    let u = unwrap_value(func, src, defs, 2);
    match (kind, func.exprs[u.index()].clone()) {
        (
            CastKind::ZExt,
            PureExpr::Cast {
                kind: CastKind::ZExt,
                src: inner,
                ..
            },
        ) => Some(func.alloc_expr(PureExpr::Cast {
            bits,
            kind: CastKind::ZExt,
            src: inner,
        })),
        (
            CastKind::SExt,
            PureExpr::Cast {
                kind: CastKind::SExt,
                src: inner,
                ..
            },
        ) => Some(func.alloc_expr(PureExpr::Cast {
            bits,
            kind: CastKind::SExt,
            src: inner,
        })),
        (
            CastKind::Trunc,
            PureExpr::Cast {
                kind: inner_kind @ (CastKind::ZExt | CastKind::SExt),
                src: inner,
                ..
            },
        ) => {
            let ib = func.expr_bits(inner)?;
            if ib == bits {
                Some(inner)
            } else if ib < bits {
                Some(func.alloc_expr(PureExpr::Cast {
                    bits,
                    kind: inner_kind,
                    src: inner,
                }))
            } else {
                Some(func.alloc_expr(PureExpr::Cast {
                    bits,
                    kind: CastKind::Trunc,
                    src: inner,
                }))
            }
        }
        (
            CastKind::Trunc,
            PureExpr::Extract {
                low_bit,
                src: inner,
                ..
            },
        ) => Some(func.alloc_expr(PureExpr::Extract {
            low_bit,
            bits,
            src: inner,
        })),
        (
            CastKind::Trunc,
            PureExpr::Insert {
                low_bit,
                dst,
                src: ins_src,
                ..
            },
        ) => {
            let ib = func.expr_bits(ins_src)?;
            if low_bit == 0 && ib == bits {
                Some(ins_src)
            } else if low_bit == 0 && ib > bits {
                Some(func.alloc_expr(PureExpr::Cast {
                    bits,
                    kind: CastKind::Trunc,
                    src: ins_src,
                }))
            } else if low_bit >= bits {
                Some(func.alloc_expr(PureExpr::Cast {
                    bits,
                    kind: CastKind::Trunc,
                    src: dst,
                }))
            } else {
                None
            }
        }
        (CastKind::Trunc, PureExpr::Concat { lo, .. }) => {
            let lb = func.expr_bits(lo)?;
            if lb == bits {
                Some(lo)
            } else if lb > bits {
                Some(func.alloc_expr(PureExpr::Cast {
                    bits,
                    kind: CastKind::Trunc,
                    src: lo,
                }))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn simplify_extract(
    func: &mut MidFunc,
    low_bit: u16,
    bits: u16,
    src: ExprId,
    defs: &DefExprMap,
) -> Option<ExprId> {
    let sb = func.expr_bits(src)?;
    if low_bit == 0 && bits == sb {
        return Some(src);
    }
    if let Some((_, val)) = const_val(func, src)
        && bits <= 128
        && low_bit < 128
    {
        return Some(func.const_expr(bits, val >> low_bit));
    }
    let u = unwrap_value(func, src, defs, 2);
    match func.exprs[u.index()].clone() {
        PureExpr::Extract {
            low_bit: inner_lo,
            src: inner,
            ..
        } => {
            let new_lo = inner_lo.checked_add(low_bit)?;
            Some(func.alloc_expr(PureExpr::Extract {
                low_bit: new_lo,
                bits,
                src: inner,
            }))
        }
        PureExpr::Insert {
            low_bit: ins_lo,
            dst,
            src: ins_src,
            ..
        } => {
            let ins_bits = func.expr_bits(ins_src)?;
            let ext_end = u32::from(low_bit) + u32::from(bits);
            let ins_end = u32::from(ins_lo) + u32::from(ins_bits);
            if low_bit == ins_lo && bits == ins_bits {
                return Some(ins_src);
            }
            if u32::from(low_bit) >= u32::from(ins_lo) && ext_end <= ins_end {
                return Some(func.alloc_expr(PureExpr::Extract {
                    low_bit: low_bit - ins_lo,
                    bits,
                    src: ins_src,
                }));
            }
            if ext_end <= u32::from(ins_lo) || u32::from(low_bit) >= ins_end {
                return Some(func.alloc_expr(PureExpr::Extract {
                    low_bit,
                    bits,
                    src: dst,
                }));
            }
            None
        }
        PureExpr::Concat { hi, lo, .. } => {
            let lo_bits = func.expr_bits(lo)?;
            let ext_end = u32::from(low_bit) + u32::from(bits);
            if ext_end <= u32::from(lo_bits) {
                Some(func.alloc_expr(PureExpr::Extract {
                    low_bit,
                    bits,
                    src: lo,
                }))
            } else if u32::from(low_bit) >= u32::from(lo_bits) {
                Some(func.alloc_expr(PureExpr::Extract {
                    low_bit: low_bit - lo_bits,
                    bits,
                    src: hi,
                }))
            } else {
                None
            }
        }
        PureExpr::Cast {
            kind: CastKind::ZExt,
            src: inner,
            ..
        } => {
            let ib = func.expr_bits(inner)?;
            if low_bit >= ib {
                Some(func.const_expr(bits, 0))
            } else if u32::from(low_bit) + u32::from(bits) <= u32::from(ib) {
                Some(func.alloc_expr(PureExpr::Extract {
                    low_bit,
                    bits,
                    src: inner,
                }))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn simplify_insert(
    func: &mut MidFunc,
    low_bit: u16,
    bits: u16,
    dst: ExprId,
    src: ExprId,
) -> Option<ExprId> {
    let sb = func.expr_bits(src)?;
    if low_bit == 0 && sb == bits {
        return Some(src);
    }
    if bits <= 128
        && let (Some((_, dv)), Some((_, sv))) = (const_val(func, dst), const_val(func, src))
    {
        let smask = bit_mask(sb) << low_bit;
        let combined = (dv & !smask) | ((sv & bit_mask(sb)) << low_bit);
        return Some(func.const_expr(bits, combined));
    }
    // Overwriting exact same slice: Insert(lo, Insert(lo, base, old), new) -> Insert(lo, base, new).
    if let PureExpr::Insert {
        low_bit: inner_lo,
        dst: base,
        src: old,
        ..
    } = func.exprs[dst.index()]
        && inner_lo == low_bit
        && func.expr_bits(old) == Some(sb)
    {
        return Some(func.alloc_expr(PureExpr::Insert {
            low_bit,
            bits,
            dst: base,
            src,
        }));
    }
    None
}

fn simplify_concat(func: &mut MidFunc, bits: u16, hi: ExprId, lo: ExprId) -> Option<ExprId> {
    let lb = func.expr_bits(lo)?;
    if bits <= 128
        && let (Some((_, hv)), Some((_, lv))) = (const_val(func, hi), const_val(func, lo))
    {
        return Some(func.const_expr(bits, (hv << lb) | lv));
    }
    if is_const_val(func, hi, 0) {
        return Some(func.alloc_expr(PureExpr::Cast {
            bits,
            kind: CastKind::ZExt,
            src: lo,
        }));
    }
    None
}

fn simplify_unary(
    func: &mut MidFunc,
    op: UnaryOp,
    bits: u16,
    arg: ExprId,
    defs: &DefExprMap,
) -> Option<ExprId> {
    let ab = func.expr_bits(arg)?;
    if let Some((_, av)) = const_val(func, arg)
        && let Some(res) = eval_unary_const(op, bits, ab, av)
    {
        return Some(func.const_expr(bits, res));
    }
    let unwrapped = unwrap_value(func, arg, defs, 2);
    match (op, func.exprs[unwrapped.index()].clone()) {
        (
            UnaryOp::Neg,
            PureExpr::Unary {
                op: UnaryOp::Neg,
                arg: x,
                ..
            },
        )
        | (
            UnaryOp::BitNot,
            PureExpr::Unary {
                op: UnaryOp::BitNot,
                arg: x,
                ..
            },
        )
        | (
            UnaryOp::BoolNot,
            PureExpr::Unary {
                op: UnaryOp::BoolNot,
                arg: x,
                ..
            },
        ) => {
            if func.expr_bits(x) == Some(bits) {
                return Some(x);
            }
            None
        }
        (
            UnaryOp::BoolNot,
            PureExpr::Binary {
                op: cmp, lhs, rhs, ..
            },
        ) => {
            if let Some(inv) = cmp.invert_cmp() {
                return Some(func.alloc_expr(PureExpr::Binary {
                    op: inv,
                    bits: 1,
                    lhs,
                    rhs,
                }));
            }
            None
        }
        (
            UnaryOp::BitNot,
            PureExpr::Binary {
                op: cmp, lhs, rhs, ..
            },
        ) if bits == 1 => {
            let inv = cmp.invert_cmp()?;
            Some(func.alloc_expr(PureExpr::Binary {
                op: inv,
                bits: 1,
                lhs,
                rhs,
            }))
        }
        _ => None,
    }
}

fn simplify_select(
    func: &mut MidFunc,
    bits: u16,
    cond: ExprId,
    then_val: ExprId,
    else_val: ExprId,
    defs: &DefExprMap,
) -> Option<ExprId> {
    if let Some((_, cv)) = const_val(func, cond) {
        return Some(if cv != 0 { then_val } else { else_val });
    }
    if same_expr(func, then_val, else_val) {
        return Some(then_val);
    }
    let cu = strip_bool_zext(func, cond, defs);
    if let PureExpr::Unary {
        op: UnaryOp::BoolNot,
        arg: inner,
        ..
    } = func.exprs[cu.index()]
    {
        return Some(func.alloc_expr(PureExpr::Select {
            bits,
            cond: inner,
            then_val: else_val,
            else_val: then_val,
        }));
    }
    // Select -> min/max.
    if let PureExpr::Binary { op, lhs, rhs, .. } = func.exprs[cu.index()] {
        let same_order = same_expr(func, lhs, then_val) && same_expr(func, rhs, else_val);
        let flip_order = same_expr(func, lhs, else_val) && same_expr(func, rhs, then_val);
        let mm =
            match (op, same_order, flip_order) {
                (BinaryOp::ULt | BinaryOp::ULe, true, _)
                | (BinaryOp::UGt | BinaryOp::UGe, _, true) => Some(BinaryOp::UMin),
                (BinaryOp::UGt | BinaryOp::UGe, true, _)
                | (BinaryOp::ULt | BinaryOp::ULe, _, true) => Some(BinaryOp::UMax),
                (BinaryOp::SLt | BinaryOp::SLe, true, _)
                | (BinaryOp::SGt | BinaryOp::SGe, _, true) => Some(BinaryOp::SMin),
                (BinaryOp::SGt | BinaryOp::SGe, true, _)
                | (BinaryOp::SLt | BinaryOp::SLe, _, true) => Some(BinaryOp::SMax),
                _ => None,
            };
        if let Some(mop) = mm {
            return Some(func.alloc_expr(PureExpr::Binary {
                op: mop,
                bits,
                lhs: then_val,
                rhs: else_val,
            }));
        }
    }
    None
}

fn simplify_binary(
    func: &mut MidFunc,
    op: BinaryOp,
    bits: u16,
    lhs: ExprId,
    rhs: ExprId,
    defs: &DefExprMap,
) -> Option<ExprId> {
    let lb = func.expr_bits(lhs)?;
    let rb = func.expr_bits(rhs)?;

    // 1. Constant folding.
    if let (Some((_, lv)), Some((_, rv))) = (const_val(func, lhs), const_val(func, rhs))
        && let Some(res) = eval_binary_const(op, bits, lb, lv, rb, rv)
    {
        return Some(func.const_expr(bits, res));
    }

    // 2. Canonicalize constant to RHS for commutative ops and comparisons.
    if const_val(func, lhs).is_some() && const_val(func, rhs).is_none() {
        if op.is_commutative() {
            return Some(func.alloc_expr(PureExpr::Binary {
                op,
                bits,
                lhs: rhs,
                rhs: lhs,
            }));
        }
        if let Some(swapped) = op.swap_cmp() {
            return Some(func.alloc_expr(PureExpr::Binary {
                op: swapped,
                bits,
                lhs: rhs,
                rhs: lhs,
            }));
        }
    }

    // 3. Reassociate `(x + c1) + c2` -> `x + (c1 + c2)` (and Sub/BitAnd/BitOr/BitXor).
    if bits <= 128
        && let Some((_, c2)) = const_val(func, rhs)
        && matches!(
            op,
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor
        )
    {
        let lu = unwrap_value(func, lhs, defs, 1);
        if let PureExpr::Binary {
            op: lop,
            bits: lbits,
            lhs: x,
            rhs: c1_id,
        } = func.exprs[lu.index()]
            && lbits == bits
            && let Some((_, c1)) = const_val(func, c1_id)
        {
            let combined = match (lop, op) {
                (BinaryOp::Add, BinaryOp::Add) => Some((BinaryOp::Add, c1.wrapping_add(c2))),
                (BinaryOp::Add, BinaryOp::Sub) => Some((BinaryOp::Add, c1.wrapping_sub(c2))),
                (BinaryOp::Sub, BinaryOp::Add) => Some((BinaryOp::Add, c2.wrapping_sub(c1))),
                (BinaryOp::Sub, BinaryOp::Sub) => Some((BinaryOp::Sub, c1.wrapping_add(c2))),
                (BinaryOp::BitAnd, BinaryOp::BitAnd) => Some((BinaryOp::BitAnd, c1 & c2)),
                (BinaryOp::BitOr, BinaryOp::BitOr) => Some((BinaryOp::BitOr, c1 | c2)),
                (BinaryOp::BitXor, BinaryOp::BitXor) => Some((BinaryOp::BitXor, c1 ^ c2)),
                _ => None,
            };
            if let Some((new_op, val)) = combined {
                let c_expr = func.const_expr(bits, val);
                return Some(func.alloc_expr(PureExpr::Binary {
                    op: new_op,
                    bits,
                    lhs: x,
                    rhs: c_expr,
                }));
            }
        }
    }

    // 4. Same-operand & identity rules.
    let same = same_expr(func, lhs, rhs);
    let r_const = const_val(func, rhs).map(|(_, v)| v);
    let all_ones = bit_mask(bits);

    match op {
        BinaryOp::Add => {
            if r_const == Some(0) {
                return Some(lhs);
            }
            if let PureExpr::Unary {
                op: UnaryOp::Neg,
                arg: y,
                ..
            } = func.exprs[rhs.index()]
            {
                return Some(func.alloc_expr(PureExpr::Binary {
                    op: BinaryOp::Sub,
                    bits,
                    lhs,
                    rhs: y,
                }));
            }
        }
        BinaryOp::Sub => {
            if r_const == Some(0) {
                return Some(lhs);
            }
            if same {
                return Some(func.const_expr(bits, 0));
            }
            if let PureExpr::Unary {
                op: UnaryOp::Neg,
                arg: y,
                ..
            } = func.exprs[rhs.index()]
            {
                return Some(func.alloc_expr(PureExpr::Binary {
                    op: BinaryOp::Add,
                    bits,
                    lhs,
                    rhs: y,
                }));
            }
        }
        BinaryOp::Mul => {
            if r_const == Some(0) {
                return Some(func.const_expr(bits, 0));
            }
            if r_const == Some(1) {
                return Some(lhs);
            }
            if let Some(c) = r_const
                && c.is_power_of_two()
                && bits <= 128
            {
                let sh = u128::from(c.trailing_zeros());
                if sh < u128::from(bits) {
                    let sh_e = func.const_expr(bits, sh);
                    return Some(func.alloc_expr(PureExpr::Binary {
                        op: BinaryOp::Shl,
                        bits,
                        lhs,
                        rhs: sh_e,
                    }));
                }
            }
        }
        BinaryOp::UDiv => {
            if r_const == Some(1) {
                return Some(lhs);
            }
            if let Some(c) = r_const
                && c.is_power_of_two()
                && bits <= 128
            {
                let sh = func.const_expr(bits, u128::from(c.trailing_zeros()));
                return Some(func.alloc_expr(PureExpr::Binary {
                    op: BinaryOp::LShr,
                    bits,
                    lhs,
                    rhs: sh,
                }));
            }
        }
        BinaryOp::URem => {
            if r_const == Some(1) {
                return Some(func.const_expr(bits, 0));
            }
            if let Some(c) = r_const
                && c.is_power_of_two()
                && bits <= 128
            {
                let m = func.const_expr(bits, c - 1);
                return Some(func.alloc_expr(PureExpr::Binary {
                    op: BinaryOp::BitAnd,
                    bits,
                    lhs,
                    rhs: m,
                }));
            }
        }
        BinaryOp::BitAnd => {
            if r_const == Some(0) {
                return Some(func.const_expr(bits, 0));
            }
            if (bits <= 128 && r_const == Some(all_ones)) || same {
                return Some(lhs);
            }
        }
        BinaryOp::BitOr => {
            if r_const == Some(0) || same {
                return Some(lhs);
            }
            if bits <= 128 && r_const == Some(all_ones) {
                return Some(func.const_expr(bits, all_ones));
            }
            if let Some(rot) = match_rotate_or_bswap(func, bits, lhs, rhs, defs) {
                return Some(rot);
            }
        }
        BinaryOp::BitXor => {
            if r_const == Some(0) {
                return Some(lhs);
            }
            if same {
                return Some(func.const_expr(bits, 0));
            }
            if bits <= 128 && r_const == Some(all_ones) {
                return Some(func.alloc_expr(PureExpr::Unary {
                    op: UnaryOp::BitNot,
                    bits,
                    arg: lhs,
                }));
            }
        }
        BinaryOp::Shl | BinaryOp::LShr | BinaryOp::AShr => {
            if r_const == Some(0) {
                return Some(lhs);
            }
            if matches!(op, BinaryOp::Shl | BinaryOp::LShr)
                && let Some(c) = r_const
                && c >= u128::from(bits)
            {
                return Some(func.const_expr(bits, 0));
            }
            if op == BinaryOp::Shl
                && let Some(k) = r_const
                && (1..=16).contains(&k)
                && bits <= 64
            {
                let lu = unwrap_value(func, lhs, defs, 1);
                if let PureExpr::Binary {
                    op: BinaryOp::Mul,
                    lhs: mx,
                    rhs: mc,
                    ..
                } = func.exprs[lu.index()]
                    && let Some((_, c)) = const_val(func, mc)
                    && !c.is_power_of_two()
                    && let Some(nc) = c.checked_shl(k as u32)
                    && nc <= bit_mask(bits)
                {
                    let c_e = func.const_expr(bits, nc);
                    return Some(func.alloc_expr(PureExpr::Binary {
                        op: BinaryOp::Mul,
                        bits,
                        lhs: mx,
                        rhs: c_e,
                    }));
                }
            }
            if op == BinaryOp::LShr {
                if let Some(masked) =
                    crate::opt_analysis::match_lshr_shl_mask(func, bits, lhs, rhs, defs)
                {
                    return Some(masked);
                }
                if let Some(div) = match_unsigned_magic_div(func, bits, lhs, rhs, defs) {
                    return Some(div);
                }
            }
            if op == BinaryOp::AShr
                && let Some(ashr_res) =
                    crate::opt_analysis::match_ashr_idiom(func, bits, lhs, rhs, defs)
            {
                return Some(ashr_res);
            }
        }
        BinaryOp::Eq => {
            if same {
                return Some(func.const_expr(1, 1));
            }
        }
        BinaryOp::Ne | BinaryOp::ULt | BinaryOp::UGt | BinaryOp::SLt | BinaryOp::SGt => {
            if same {
                return Some(func.const_expr(1, 0));
            }
        }
        BinaryOp::ULe | BinaryOp::UGe | BinaryOp::SLe | BinaryOp::SGe => {
            if same {
                return Some(func.const_expr(1, 1));
            }
        }
        BinaryOp::BoolAnd => {
            if r_const == Some(0) {
                return Some(func.const_expr(1, 0));
            }
            if r_const.is_some_and(|v| v != 0) || same {
                return Some(as_bit1(func, lhs, lb));
            }
        }
        BinaryOp::BoolOr => {
            if r_const == Some(0) || same {
                return Some(as_bit1(func, lhs, lb));
            }
            if r_const.is_some_and(|v| v != 0) {
                return Some(func.const_expr(1, 1));
            }
        }
        BinaryOp::BoolXor => {
            if r_const == Some(0) {
                return Some(as_bit1(func, lhs, lb));
            }
            if same {
                return Some(func.const_expr(1, 0));
            }
        }
        _ => {}
    }

    // 5. Flag-idiom recovery.
    if let Some(flag_res) = match_flag_idiom(func, op, bits, lhs, rhs, defs) {
        return Some(flag_res);
    }

    // 6. Signed magic-multiplier division: `((sext(x) * m) >> (w + s)) + (t >>u (w - 1))`
    //    and `((sext(x) * m) >> (w + s)) - (x >>s (w - 1))`.
    if matches!(op, BinaryOp::Add | BinaryOp::Sub)
        && let Some(sdiv) = match_signed_magic_div(func, bits, lhs, rhs, op == BinaryOp::Sub, defs)
    {
        return Some(sdiv);
    }

    // 7. Shift-and-add/sub multiply idioms (`(x << k) +/- x`, `x + (x + x)`).
    if matches!(op, BinaryOp::Add | BinaryOp::Sub)
        && let Some(mul) = match_mul_idiom(func, op, bits, lhs, rhs, defs)
    {
        return Some(mul);
    }

    None
}

fn as_bit1(func: &mut MidFunc, expr: ExprId, bits: u16) -> ExprId {
    if bits == 1 {
        expr
    } else {
        let zero = func.const_expr(bits, 0);
        func.alloc_expr(PureExpr::Binary {
            op: BinaryOp::Ne,
            bits: 1,
            lhs: expr,
            rhs: zero,
        })
    }
}
