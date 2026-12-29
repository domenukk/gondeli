#![forbid(unsafe_code)]
//! Packed integer ALU, bitwise, horizontal, compare, sign-mask, and shift evaluators for
//! [`crate::overlay_avx`].

use crate::overlay_avx::{
    BinaryArgs, DWORD_BYTES, MSB_U8, QWORD_BYTES, WORD_BYTES, XMM_LANE_BYTES, binary_args,
    lane_mask, read_lane_u64, unary_src, write_lane_u64,
};
use crate::value::{MAX_VALUE_BYTES, Value, sign_extend_u64};

#[derive(Clone, Copy)]
pub(crate) enum IntBinOp {
    Add,
    Sub,
    AddSatS,
    AddSatU,
    SubSatS,
    SubSatU,
    AvgU,
    MinS,
    MinU,
    MaxS,
    MaxU,
    Sign,
    MulLo,
    MulHiS,
    MulHiU,
    MulHrs,
    CmpEq,
    CmpGtS,
}

#[derive(Clone, Copy)]
pub(crate) enum BitOp {
    And,
    AndNot,
    Or,
    Xor,
}

#[derive(Clone, Copy)]
pub(crate) enum ShiftKind {
    Shl,
    Lshr,
    Ashr,
}

#[derive(Clone, Copy)]
pub(crate) enum HorizKind {
    Add,
    AddSat,
    Sub,
    SubSat,
}

pub(crate) fn eval_bitwise(args: &[Value], op: BitOp, out_len: u8) -> Value {
    let pair = binary_args(args, out_len);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let lb = pair.lhs.as_le_bytes();
    let rb = pair.rhs.as_le_bytes();
    let mut out = Value::zero(out_len);
    for (i, slot) in out.as_le_bytes_mut().iter_mut().enumerate().take(total) {
        let a = lb.get(i).copied().unwrap_or(0);
        let b = rb.get(i).copied().unwrap_or(0);
        *slot = match op {
            BitOp::And => a & b,
            BitOp::AndNot => (!a) & b,
            BitOp::Or => a | b,
            BitOp::Xor => a ^ b,
        };
    }
    out
}

pub(crate) fn eval_int_binop(args: &[Value], elem: usize, op: IntBinOp, out_len: u8) -> Value {
    let pair = binary_args(args, out_len);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let mask = lane_mask(elem);
    let sz = elem as u32;
    let lb = pair.lhs.as_le_bytes();
    let rb = pair.rhs.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..(total / elem) {
        let off = i * elem;
        let a = read_lane_u64(lb, off, elem) & mask;
        let b = read_lane_u64(rb, off, elem) & mask;
        let sa = sign_extend_u64(a, sz);
        let sb = sign_extend_u64(b, sz);
        let res = match op {
            IntBinOp::Add => a.wrapping_add(b),
            IntBinOp::Sub => a.wrapping_sub(b),
            IntBinOp::AddSatS => clamp_signed(i128::from(sa) + i128::from(sb), elem),
            IntBinOp::AddSatU => a.saturating_add(b).min(mask),
            IntBinOp::SubSatS => clamp_signed(i128::from(sa) - i128::from(sb), elem),
            IntBinOp::SubSatU => a.saturating_sub(b),
            IntBinOp::AvgU => (a + b + 1) >> 1,
            IntBinOp::MinS => sa.min(sb) as u64,
            IntBinOp::MinU => a.min(b),
            IntBinOp::MaxS => sa.max(sb) as u64,
            IntBinOp::MaxU => a.max(b),
            IntBinOp::Sign => {
                if sb < 0 {
                    sa.wrapping_neg() as u64
                } else if sb == 0 {
                    0
                } else {
                    a
                }
            }
            IntBinOp::MulLo => a.wrapping_mul(b),
            IntBinOp::MulHiS => ((sa * sb) >> 16) as u64,
            IntBinOp::MulHiU => ((a * b) >> 16) & mask,
            IntBinOp::MulHrs => ((((sa * sb) >> 14) + 1) >> 1) as u64,
            IntBinOp::CmpEq => u64::from(a == b).wrapping_neg() & mask,
            IntBinOp::CmpGtS => u64::from(sa > sb).wrapping_neg() & mask,
        };
        write_lane_u64(ob, off, elem, res & mask);
    }
    out
}

fn clamp_signed(val: i128, elem: usize) -> u64 {
    let bits = (elem * 8) as u32;
    let lo = -(1i128 << (bits - 1));
    let hi = (1i128 << (bits - 1)) - 1;
    val.clamp(lo, hi) as u64
}

pub(crate) fn eval_pabs(args: &[Value], elem: usize, out_len: u8) -> Value {
    let src = unary_src(args, out_len);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let mask = lane_mask(elem);
    let sz = elem as u32;
    let sb = src.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..(total / elem) {
        let off = i * elem;
        let v = read_lane_u64(sb, off, elem) & mask;
        let sv = sign_extend_u64(v, sz);
        let res = if sv < 0 { sv.wrapping_neg() as u64 } else { v };
        write_lane_u64(ob, off, elem, res & mask);
    }
    out
}

pub(crate) fn eval_pmuldq(args: &[Value], signed: bool, out_len: u8) -> Value {
    let pair = binary_args(args, out_len);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let lb = pair.lhs.as_le_bytes();
    let rb = pair.rhs.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..(total / QWORD_BYTES) {
        let off = i * QWORD_BYTES;
        let a = read_lane_u64(lb, off, DWORD_BYTES);
        let b = read_lane_u64(rb, off, DWORD_BYTES);
        let prod = if signed {
            sign_extend_u64(a, DWORD_BYTES as u32)
                .wrapping_mul(sign_extend_u64(b, DWORD_BYTES as u32)) as u64
        } else {
            a.wrapping_mul(b)
        };
        write_lane_u64(ob, off, QWORD_BYTES, prod);
    }
    out
}

pub(crate) fn eval_pmaddwd(args: &[Value], out_len: u8) -> Value {
    let pair = binary_args(args, out_len);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let lb = pair.lhs.as_le_bytes();
    let rb = pair.rhs.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..(total / DWORD_BYTES) {
        let off = i * DWORD_BYTES;
        let a0 = sign_extend_u64(read_lane_u64(lb, off, WORD_BYTES), WORD_BYTES as u32) as i32;
        let b0 = sign_extend_u64(read_lane_u64(rb, off, WORD_BYTES), WORD_BYTES as u32) as i32;
        let a1 = sign_extend_u64(read_lane_u64(lb, off + 2, WORD_BYTES), WORD_BYTES as u32) as i32;
        let b1 = sign_extend_u64(read_lane_u64(rb, off + 2, WORD_BYTES), WORD_BYTES as u32) as i32;
        let sum = (a0 * b0).wrapping_add(a1 * b1);
        write_lane_u64(ob, off, DWORD_BYTES, u64::from(sum as u32));
    }
    out
}

pub(crate) fn eval_pmaddubsw(args: &[Value], out_len: u8) -> Value {
    let pair = binary_args(args, out_len);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let lb = pair.lhs.as_le_bytes();
    let rb = pair.rhs.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..(total / WORD_BYTES) {
        let off = i * WORD_BYTES;
        let a0 = i32::from(lb.get(off).copied().unwrap_or(0));
        let b0 = i32::from(rb.get(off).copied().unwrap_or(0) as i8);
        let a1 = i32::from(lb.get(off + 1).copied().unwrap_or(0));
        let b1 = i32::from(rb.get(off + 1).copied().unwrap_or(0) as i8);
        let sum = (a0 * b0 + a1 * b1).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        write_lane_u64(ob, off, WORD_BYTES, u64::from(sum as u16));
    }
    out
}

pub(crate) fn eval_psadbw(args: &[Value], out_len: u8) -> Value {
    let pair = binary_args(args, out_len);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let lb = pair.lhs.as_le_bytes();
    let rb = pair.rhs.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for q in 0..(total / QWORD_BYTES) {
        let base = q * QWORD_BYTES;
        let mut sum = 0u64;
        for j in 0..QWORD_BYTES {
            let a = lb.get(base + j).copied().unwrap_or(0);
            let b = rb.get(base + j).copied().unwrap_or(0);
            sum += u64::from(a.abs_diff(b));
        }
        write_lane_u64(ob, base, QWORD_BYTES, sum);
    }
    out
}

pub(crate) fn eval_phadd_sub(pair: BinaryArgs, elem: usize, kind: HorizKind, out_len: u8) -> Value {
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let lane_bytes = total.min(XMM_LANE_BYTES);
    let lane_count = (total / XMM_LANE_BYTES).max(1);
    let pairs = lane_bytes / (elem * 2);
    let sz = elem as u32;
    let mask = lane_mask(elem);
    let lb = pair.lhs.as_le_bytes();
    let rb = pair.rhs.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for lane in 0..lane_count {
        let base = lane * XMM_LANE_BYTES;
        if base + lane_bytes > total {
            break;
        }
        for i in 0..pairs {
            let a0 = sign_extend_u64(read_lane_u64(lb, base + i * 2 * elem, elem), sz);
            let a1 = sign_extend_u64(read_lane_u64(lb, base + (i * 2 + 1) * elem, elem), sz);
            let b0 = sign_extend_u64(read_lane_u64(rb, base + i * 2 * elem, elem), sz);
            let b1 = sign_extend_u64(read_lane_u64(rb, base + (i * 2 + 1) * elem, elem), sz);
            write_lane_u64(
                ob,
                base + i * elem,
                elem,
                combine_horiz(a0, a1, elem, kind) & mask,
            );
            write_lane_u64(
                ob,
                base + (pairs + i) * elem,
                elem,
                combine_horiz(b0, b1, elem, kind) & mask,
            );
        }
    }
    out
}

fn combine_horiz(a: i64, b: i64, elem: usize, kind: HorizKind) -> u64 {
    match kind {
        HorizKind::Add => a.wrapping_add(b) as u64,
        HorizKind::Sub => a.wrapping_sub(b) as u64,
        HorizKind::AddSat => clamp_signed(i128::from(a) + i128::from(b), elem),
        HorizKind::SubSat => clamp_signed(i128::from(a) - i128::from(b), elem),
    }
}

pub(crate) fn eval_phminposuw(args: &[Value], out_len: u8) -> Value {
    let src = unary_src(args, XMM_LANE_BYTES as u8);
    let sb = src.as_le_bytes();
    let mut best_val = u16::MAX;
    let mut best_idx = 0u16;
    for i in 0..(XMM_LANE_BYTES / WORD_BYTES) {
        let v = read_lane_u64(sb, i * WORD_BYTES, WORD_BYTES) as u16;
        if i == 0 || v < best_val {
            best_val = v;
            best_idx = i as u16;
        }
    }
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    write_lane_u64(ob, 0, WORD_BYTES, u64::from(best_val));
    write_lane_u64(ob, WORD_BYTES, WORD_BYTES, u64::from(best_idx));
    out
}

pub(crate) fn eval_movmsk(args: &[Value], elem: usize, out_len: u8) -> Value {
    let src = unary_src(args, XMM_LANE_BYTES as u8);
    let sb = src.as_le_bytes();
    let mut mask = 0u64;
    for i in 0..(sb.len() / elem).min(64) {
        if (sb[i * elem + elem - 1] & MSB_U8) != 0 {
            mask |= 1u64 << i;
        }
    }
    Value::from_u64(mask, out_len)
}

fn eval_shift_lane(val: u64, count: u64, elem: usize, kind: ShiftKind) -> u64 {
    let bits = (elem * 8) as u64;
    let mask = lane_mask(elem);
    let v = val & mask;
    let sign_bit = 1u64 << (bits - 1);
    if count >= bits {
        match kind {
            ShiftKind::Shl | ShiftKind::Lshr => 0,
            ShiftKind::Ashr => u64::from((v & sign_bit) != 0).wrapping_neg() & mask,
        }
    } else {
        let sh = count as u32;
        match kind {
            ShiftKind::Shl => (v << sh) & mask,
            ShiftKind::Lshr => v >> sh,
            ShiftKind::Ashr => ((sign_extend_u64(v, elem as u32) >> sh) as u64) & mask,
        }
    }
}

pub(crate) fn eval_pshift(args: &[Value], elem: usize, kind: ShiftKind, out_len: u8) -> Value {
    let pair = binary_args(args, out_len);
    let count = pair.rhs.as_u64();
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let sb = pair.lhs.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..(total / elem) {
        let off = i * elem;
        let r = eval_shift_lane(read_lane_u64(sb, off, elem), count, elem, kind);
        write_lane_u64(ob, off, elem, r);
    }
    out
}

pub(crate) fn eval_pvar_shift(args: &[Value], elem: usize, kind: ShiftKind, out_len: u8) -> Value {
    let pair = binary_args(args, out_len);
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let sb = pair.lhs.as_le_bytes();
    let cb = pair.rhs.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..(total / elem) {
        let off = i * elem;
        let count = read_lane_u64(cb, off, elem);
        let r = eval_shift_lane(read_lane_u64(sb, off, elem), count, elem, kind);
        write_lane_u64(ob, off, elem, r);
    }
    out
}

pub(crate) fn eval_pbyte_shift_inlane(args: &[Value], left: bool, out_len: u8) -> Value {
    let pair = binary_args(args, out_len);
    let count = pair.rhs.as_u64() as usize;
    let total = usize::from(out_len).min(MAX_VALUE_BYTES);
    let mut out = Value::zero(out_len);
    if count >= XMM_LANE_BYTES {
        return out;
    }
    let sb = pair.lhs.as_le_bytes();
    let ob = out.as_le_bytes_mut();
    for lane in 0..(total / XMM_LANE_BYTES) {
        let base = lane * XMM_LANE_BYTES;
        for i in 0..XMM_LANE_BYTES {
            let src_idx = if left {
                i.checked_sub(count)
            } else {
                (i + count < XMM_LANE_BYTES).then_some(i + count)
            };
            if let Some(si) = src_idx {
                ob[base + i] = sb.get(base + si).copied().unwrap_or(0);
            }
        }
    }
    out
}
