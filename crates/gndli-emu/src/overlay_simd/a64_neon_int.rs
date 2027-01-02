//! Clean-room ARMv8-A Advanced SIMD (NEON) integer `CALLOTHER` user-ops.
//!
//! Covers widening/doubling multiplies (`UMULL`, `SQDMULL`, `SQDMULH`, `SQRDMULH`,
//! `SQRDMLAH`/`SQRDMLSH`), saturating/halving/abs-diff ALU (`SQADD`, `UQADD`,
//! `SQSUB`, `UQSUB`, `USQADD`, `UHADD`, `SHADD`, `URHADD`, `SRHADD`, `UHSUB`,
//! `SHSUB`, `UABD`, `UABA`, `SABA`), bit ops (`RBIT`, `CLS`), shifts (`SHL`,
//! `SSHR`, `SRSHR`, `URSHR`, `SRSHL`, `URSHL`, `SQSHL`, `UQSHL`, `SQRSHL`,
//! `UQRSHL`, `SQSHLU`), and narrowing/rounding ops (`SQXTN`, `UQXTN`, `SQXTUN`,
//! `RSHRN`, `SQSHRN`, `UQSHRN`, `SQSHRUN`, `SQRSHRN`, `UQRSHRN`, `SQRSHRUN`,
//! `RADDHN`, `RSUBHN`, plus their `*2` upper-half forms).

use gndli_sleigh::ExecutionFidelity;

use crate::error::EmuExit;
use crate::overlay_handlers::{UserOpContext, UserOpOutcome};
use crate::value::Value;

use super::{read_lane_u64, write_lane_u64};

/// Dispatch an AArch64 integer NEON `CALLOTHER` user-op.
pub(crate) fn try_handle_a64_neon_int(
    name: &str,
    args: &[Value],
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> Result<Option<UserOpOutcome>, EmuExit> {
    let val = match name {
        "NEON_umull" => eval_widening_mul(args, out_len, false),
        "NEON_sqdmull" => eval_widening_mul(args, out_len, true),
        "NEON_sqdmulh" => eval_sqdmulh(args, out_len, false),
        "NEON_sqrdmulh" => eval_sqdmulh(args, out_len, true),
        "NEON_sqrdml_as_h" => eval_sqrdml_as_h(args, out_len),

        "NEON_sqadd" => eval_bin_alu(args, out_len, AluOp::SqAdd),
        "NEON_uqadd" => eval_bin_alu(args, out_len, AluOp::UqAdd),
        "NEON_sqsub" => eval_bin_alu(args, out_len, AluOp::SqSub),
        "NEON_uqsub" => eval_bin_alu(args, out_len, AluOp::UqSub),
        "NEON_usqadd" => eval_bin_alu(args, out_len, AluOp::UsqAdd),
        "NEON_uhadd" => eval_bin_alu(args, out_len, AluOp::UhAdd),
        "NEON_shadd" => eval_bin_alu(args, out_len, AluOp::ShAdd),
        "NEON_urhadd" => eval_bin_alu(args, out_len, AluOp::UrhAdd),
        "NEON_srhadd" => eval_bin_alu(args, out_len, AluOp::SrhAdd),
        "NEON_uhsub" => eval_bin_alu(args, out_len, AluOp::UhSub),
        "NEON_shsub" => eval_bin_alu(args, out_len, AluOp::ShSub),
        "NEON_uabd" => eval_bin_alu(args, out_len, AluOp::Uabd),
        "NEON_uaba" => eval_aba(args, out_len, false),
        "NEON_saba" => eval_aba(args, out_len, true),

        "NEON_rbit" => eval_rbit(args, out_len),
        "NEON_cls" => eval_cls(args, out_len),

        "NEON_shl" => eval_imm_shift(args, out_len, ImmShift::Shl, ctx),
        "NEON_sshr" => eval_imm_shift(args, out_len, ImmShift::Sshr, ctx),
        "NEON_srshr" => eval_imm_shift(args, out_len, ImmShift::Srshr, ctx),
        "NEON_urshr" => eval_imm_shift(args, out_len, ImmShift::Urshr, ctx),
        "NEON_srshl" => eval_var_shift(args, out_len, VarShift::Srshl),
        "NEON_urshl" => eval_var_shift(args, out_len, VarShift::Urshl),
        "NEON_sqrshl" => eval_var_shift(args, out_len, VarShift::Sqrshl),
        "NEON_uqrshl" => eval_var_shift(args, out_len, VarShift::Uqrshl),
        "NEON_sqshl" => eval_sat_shift_left_or_var(args, out_len, true, ctx),
        "NEON_uqshl" => eval_sat_shift_left_or_var(args, out_len, false, ctx),
        "NEON_sqshlu" => eval_imm_shift(args, out_len, ImmShift::Sqshlu, ctx),

        "NEON_sqxtn" => eval_narrow_xtn(args, out_len, NarrowMode::SignedToSigned, false),
        "NEON_sqxtn2" => eval_narrow_xtn(args, out_len, NarrowMode::SignedToSigned, true),
        "NEON_uqxtn" => eval_narrow_xtn(args, out_len, NarrowMode::UnsignedToUnsigned, false),
        "NEON_uqxtn2" => eval_narrow_xtn(args, out_len, NarrowMode::UnsignedToUnsigned, true),
        "NEON_sqxtun" => eval_narrow_xtn(args, out_len, NarrowMode::SignedToUnsigned, false),
        "NEON_sqxtun2" => eval_narrow_xtn(args, out_len, NarrowMode::SignedToUnsigned, true),

        "NEON_rshrn" => eval_narrow_shift(args, out_len, NarrowShift::Rshrn, false),
        "NEON_rshrn2" => eval_narrow_shift(args, out_len, NarrowShift::Rshrn, true),
        "NEON_sqshrn" => eval_narrow_shift(args, out_len, NarrowShift::Sqshrn, false),
        "NEON_sqshrn2" => eval_narrow_shift(args, out_len, NarrowShift::Sqshrn, true),
        "NEON_uqshrn" => eval_narrow_shift(args, out_len, NarrowShift::Uqshrn, false),
        "NEON_uqshrn2" => eval_narrow_shift(args, out_len, NarrowShift::Uqshrn, true),
        "NEON_sqshrun" => eval_narrow_shift(args, out_len, NarrowShift::Sqshrun, false),
        "NEON_sqshrun2" => eval_narrow_shift(args, out_len, NarrowShift::Sqshrun, true),
        "NEON_sqrshrn" => eval_narrow_shift(args, out_len, NarrowShift::Sqrshrn, false),
        "NEON_sqrshrn2" => eval_narrow_shift(args, out_len, NarrowShift::Sqrshrn, true),
        "NEON_uqrshrn" => eval_uqrshrn(args, out_len),
        "NEON_sqrshrun" => eval_narrow_shift(args, out_len, NarrowShift::Sqrshrun, false),
        "NEON_sqrshrun2" => eval_narrow_shift(args, out_len, NarrowShift::Sqrshrun, true),

        "NEON_raddhn" => eval_round_high_narrow(args, out_len, false, false),
        "NEON_rsubhn" => eval_round_high_narrow(args, out_len, true, false),
        "NEON_rsubhn2" => eval_round_high_narrow(args, out_len, true, true),
        _ => return Ok(None),
    };
    ctx.fidelity.record(name, ExecutionFidelity::Architectural);
    Ok(Some(UserOpOutcome::Continue(Some(val))))
}

#[derive(Clone, Copy)]
enum AluOp {
    SqAdd,
    UqAdd,
    SqSub,
    UqSub,
    UsqAdd,
    UhAdd,
    ShAdd,
    UrhAdd,
    SrhAdd,
    UhSub,
    ShSub,
    Uabd,
}

#[derive(Clone, Copy)]
enum ImmShift {
    Shl,
    Sshr,
    Srshr,
    Urshr,
    Sqshlu,
}

#[derive(Clone, Copy)]
enum VarShift {
    Srshl,
    Urshl,
    Sqshl,
    Uqshl,
    Sqrshl,
    Uqrshl,
}

#[derive(Clone, Copy)]
enum NarrowMode {
    SignedToSigned,
    UnsignedToUnsigned,
    SignedToUnsigned,
}

#[derive(Clone, Copy)]
enum NarrowShift {
    Rshrn,
    Sqshrn,
    Uqshrn,
    Sqshrun,
    Sqrshrn,
    Sqrshrun,
}

fn bit_mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

fn signed_lane(raw: u64, elem: usize) -> i128 {
    i128::from(crate::value::sign_extend_u64(raw, elem as u32))
}

fn unsigned_lane(raw: u64, elem: usize) -> u128 {
    u128::from(raw & bit_mask((elem * 8) as u32))
}

fn sat_signed(val: i128, bits: u32) -> u64 {
    let lo = -(1i128 << (bits - 1));
    let hi = (1i128 << (bits - 1)) - 1;
    val.clamp(lo, hi) as u64
}

fn sat_unsigned(val: i128, bits: u32) -> u64 {
    let hi = (1i128 << bits) - 1;
    val.clamp(0, hi) as u64
}

fn sat_unsigned_u128(val: u128, bits: u32) -> u64 {
    let hi = if bits >= 64 {
        u128::from(u64::MAX)
    } else {
        (1u128 << bits) - 1
    };
    val.min(hi) as u64
}

fn arg1_is_const(ctx: &UserOpContext<'_>) -> bool {
    ctx.arg_varnodes
        .get(1)
        .is_some_and(|vn| vn.space == ctx.isa.const_space)
}

fn eval_widening_mul(args: &[Value], out_len: u8, doubling_signed_sat: bool) -> Value {
    let vn = args.first().copied().unwrap_or(Value::zero(8));
    let vm = args.get(1).copied().unwrap_or(Value::zero(8));
    let in_elem = args
        .get(2)
        .map_or(vn.len().min(4), |v| v.as_u64() as usize)
        .clamp(1, 4);
    let out_elem = in_elem * 2;
    let out_bits = (out_elem * 8) as u32;
    let total = usize::from(out_len).min(16);
    let lanes = (total / out_elem)
        .min(vn.len() / in_elem)
        .min(vm.len() / in_elem);
    let vnb = vn.as_le_bytes();
    let vmb = vm.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..lanes {
        let a = read_lane_u64(vnb, i * in_elem, in_elem);
        let b = read_lane_u64(vmb, i * in_elem, in_elem);
        let res = if doubling_signed_sat {
            let prod = 2i128 * signed_lane(a, in_elem) * signed_lane(b, in_elem);
            sat_signed(prod, out_bits)
        } else {
            (unsigned_lane(a, in_elem) * unsigned_lane(b, in_elem)) as u64
        };
        write_lane_u64(ob, i * out_elem, out_elem, res);
    }
    out
}

fn eval_sqdmulh(args: &[Value], out_len: u8, rounding: bool) -> Value {
    let vn = args.first().copied().unwrap_or(Value::zero(out_len));
    let vm = args.get(1).copied().unwrap_or(Value::zero(out_len));
    let total = usize::from(out_len).min(16);
    let elem = args
        .get(2)
        .map_or(total, |v| v.as_u64() as usize)
        .clamp(2, 4);
    let bits = (elem * 8) as u32;
    let round = if rounding { 1i128 << (bits - 1) } else { 0 };
    let lanes = (total / elem).min(vn.len() / elem).min(vm.len() / elem);
    let vnb = vn.as_le_bytes();
    let vmb = vm.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..lanes {
        let a = signed_lane(read_lane_u64(vnb, i * elem, elem), elem);
        let b = signed_lane(read_lane_u64(vmb, i * elem, elem), elem);
        let shifted = (2i128 * a * b + round) >> bits;
        write_lane_u64(ob, i * elem, elem, sat_signed(shifted, bits));
    }
    out
}

fn eval_sqrdml_as_h(args: &[Value], out_len: u8) -> Value {
    let vd = args.first().copied().unwrap_or(Value::zero(out_len));
    let vn = args.get(1).copied().unwrap_or(Value::zero(out_len));
    let vm = args.get(2).copied().unwrap_or(Value::zero(out_len));
    let esize_bits = args
        .get(3)
        .map_or(32u32, |v| v.as_u64() as u32)
        .clamp(16, 32);
    let elem = (esize_bits / 8) as usize;
    let total = usize::from(out_len).min(16);
    let lanes = args
        .get(4)
        .map_or(total / elem, |v| v.as_u64() as usize)
        .min(total / elem);
    let is_sub = args.get(5).is_some_and(|v| v.as_u64() != 0);
    let indexed = args.get(6).map(|v| v.as_u64() as usize);
    let vdb = vd.as_le_bytes();
    let vnb = vn.as_le_bytes();
    let vmb = vm.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    let round = 1i128 << (esize_bits - 1);
    let double_bits = esize_bits * 2;
    let double_lo = -(1i128 << (double_bits - 1));
    let double_hi = (1i128 << (double_bits - 1)) - 1;
    for i in 0..lanes {
        let acc = signed_lane(read_lane_u64(vdb, i * elem, elem), elem);
        let a = signed_lane(read_lane_u64(vnb, i * elem, elem), elem);
        let b_idx = indexed.unwrap_or(i);
        let b = signed_lane(read_lane_u64(vmb, b_idx * elem, elem), elem);
        let prod = 2i128 * a * b;
        let wide = if is_sub {
            (acc << esize_bits) - prod + round
        } else {
            (acc << esize_bits) + prod + round
        };
        let sat = wide.clamp(double_lo, double_hi);
        let hi = (sat >> esize_bits) as u64;
        write_lane_u64(ob, i * elem, elem, hi);
    }
    out
}

fn eval_bin_alu(args: &[Value], out_len: u8, op: AluOp) -> Value {
    let vn = args.first().copied().unwrap_or(Value::zero(out_len));
    let vm = args.get(1).copied().unwrap_or(Value::zero(out_len));
    let total = usize::from(out_len).min(16);
    let elem = args
        .get(2)
        .map_or(total, |v| v.as_u64() as usize)
        .clamp(1, 8);
    let bits = (elem * 8) as u32;
    let lanes = (total / elem).min(vn.len() / elem).min(vm.len() / elem);
    let vnb = vn.as_le_bytes();
    let vmb = vm.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..lanes {
        let ra = read_lane_u64(vnb, i * elem, elem);
        let rb = read_lane_u64(vmb, i * elem, elem);
        let res = match op {
            AluOp::SqAdd => sat_signed(signed_lane(ra, elem) + signed_lane(rb, elem), bits),
            AluOp::UqAdd => {
                sat_unsigned_u128(unsigned_lane(ra, elem) + unsigned_lane(rb, elem), bits)
            }
            AluOp::SqSub => sat_signed(signed_lane(ra, elem) - signed_lane(rb, elem), bits),
            AluOp::UqSub => {
                let a = unsigned_lane(ra, elem);
                let b = unsigned_lane(rb, elem);
                a.saturating_sub(b) as u64
            }
            AluOp::UsqAdd => {
                let sum = (unsigned_lane(ra, elem) as i128) + signed_lane(rb, elem);
                sat_unsigned(sum, bits)
            }
            AluOp::UhAdd => ((unsigned_lane(ra, elem) + unsigned_lane(rb, elem)) >> 1) as u64,
            AluOp::ShAdd => ((signed_lane(ra, elem) + signed_lane(rb, elem)) >> 1) as u64,
            AluOp::UrhAdd => ((unsigned_lane(ra, elem) + unsigned_lane(rb, elem) + 1) >> 1) as u64,
            AluOp::SrhAdd => ((signed_lane(ra, elem) + signed_lane(rb, elem) + 1) >> 1) as u64,
            AluOp::UhSub => {
                (((unsigned_lane(ra, elem) as i128) - (unsigned_lane(rb, elem) as i128)) >> 1)
                    as u64
            }
            AluOp::ShSub => ((signed_lane(ra, elem) - signed_lane(rb, elem)) >> 1) as u64,
            AluOp::Uabd => unsigned_lane(ra, elem).abs_diff(unsigned_lane(rb, elem)) as u64,
        };
        write_lane_u64(ob, i * elem, elem, res);
    }
    out
}

fn eval_aba(args: &[Value], out_len: u8, signed: bool) -> Value {
    let vd = args.first().copied().unwrap_or(Value::zero(out_len));
    let vn = args.get(1).copied().unwrap_or(Value::zero(out_len));
    let vm = args.get(2).copied().unwrap_or(Value::zero(out_len));
    let total = usize::from(out_len).min(16);
    let elem = args
        .get(3)
        .map_or(total, |v| v.as_u64() as usize)
        .clamp(1, 8);
    let lanes = (total / elem)
        .min(vd.len() / elem)
        .min(vn.len() / elem)
        .min(vm.len() / elem);
    let vdb = vd.as_le_bytes();
    let vnb = vn.as_le_bytes();
    let vmb = vm.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..lanes {
        let acc = read_lane_u64(vdb, i * elem, elem);
        let ra = read_lane_u64(vnb, i * elem, elem);
        let rb = read_lane_u64(vmb, i * elem, elem);
        let diff = if signed {
            signed_lane(ra, elem).abs_diff(signed_lane(rb, elem)) as u64
        } else {
            unsigned_lane(ra, elem).abs_diff(unsigned_lane(rb, elem)) as u64
        };
        write_lane_u64(ob, i * elem, elem, acc.wrapping_add(diff));
    }
    out
}

fn eval_rbit(args: &[Value], out_len: u8) -> Value {
    let vn = args.first().copied().unwrap_or(Value::zero(out_len));
    let total = usize::from(out_len).min(vn.len()).min(16);
    let vnb = vn.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..total {
        ob[i] = vnb[i].reverse_bits();
    }
    out
}

fn eval_cls(args: &[Value], out_len: u8) -> Value {
    let vn = args.first().copied().unwrap_or(Value::zero(out_len));
    let total = usize::from(out_len).min(vn.len()).min(16);
    let elem = args
        .get(1)
        .map_or(total, |v| v.as_u64() as usize)
        .clamp(1, 8);
    let bits = (elem * 8) as u32;
    let mask = bit_mask(bits);
    let sign_bit = 1u64 << (bits - 1);
    let lanes = total / elem;
    let vnb = vn.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..lanes {
        let u = read_lane_u64(vnb, i * elem, elem) & mask;
        let sign_mask = if (u & sign_bit) != 0 { mask } else { 0 };
        let diff = (u ^ sign_mask) & mask;
        let lz = if diff == 0 {
            bits
        } else {
            (diff << (64 - bits)).leading_zeros()
        };
        write_lane_u64(ob, i * elem, elem, u64::from(lz.saturating_sub(1)));
    }
    out
}

fn eval_imm_shift(args: &[Value], out_len: u8, op: ImmShift, ctx: &UserOpContext<'_>) -> Value {
    let vn = args.first().copied().unwrap_or(Value::zero(out_len));
    let total = usize::from(out_len).min(vn.len()).min(16);
    let elem = args
        .get(2)
        .map_or(total, |v| v.as_u64() as usize)
        .clamp(1, 8);
    let bits = (elem * 8) as u32;
    let raw_imm = args.get(1).map_or(0u64, Value::as_u64);
    let scalar_const = args.len() == 2 && arg1_is_const(ctx);
    let shift = match op {
        ImmShift::Urshr if scalar_const => {
            // SLEIGH scalar `urshr` encodes `(shift - bits)` as a signed byte.
            (bits as i32 + i32::from(raw_imm as i8)).max(0) as u32
        }
        ImmShift::Sqshlu if scalar_const => {
            // SLEIGH scalar `sqshlu` encodes `(bits - shift)`.
            bits.saturating_sub(raw_imm as u32)
        }
        _ => raw_imm as u32,
    };
    let lanes = total / elem;
    let vnb = vn.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..lanes {
        let raw = read_lane_u64(vnb, i * elem, elem);
        let res = match op {
            ImmShift::Shl => {
                if shift >= bits {
                    0
                } else {
                    (unsigned_lane(raw, elem) << shift) as u64
                }
            }
            ImmShift::Sshr => {
                let s = signed_lane(raw, elem);
                if shift >= bits {
                    if s < 0 { u64::MAX } else { 0 }
                } else {
                    (s >> shift) as u64
                }
            }
            ImmShift::Srshr => {
                let s = signed_lane(raw, elem);
                if shift == 0 {
                    s as u64
                } else if shift > bits {
                    0
                } else {
                    ((s + (1i128 << (shift - 1))) >> shift) as u64
                }
            }
            ImmShift::Urshr => {
                let u = unsigned_lane(raw, elem);
                if shift == 0 {
                    u as u64
                } else if shift > bits {
                    0
                } else {
                    ((u + (1u128 << (shift - 1))) >> shift) as u64
                }
            }
            ImmShift::Sqshlu => {
                let s = signed_lane(raw, elem);
                let shifted = if s <= 0 {
                    0i128
                } else if shift >= bits {
                    i128::MAX
                } else {
                    s << shift
                };
                sat_unsigned(shifted, bits)
            }
        };
        write_lane_u64(ob, i * elem, elem, res);
    }
    out
}

fn eval_sat_shift_left_or_var(
    args: &[Value],
    out_len: u8,
    signed: bool,
    ctx: &UserOpContext<'_>,
) -> Value {
    if !arg1_is_const(ctx) {
        let kind = if signed {
            VarShift::Sqshl
        } else {
            VarShift::Uqshl
        };
        return eval_var_shift(args, out_len, kind);
    }
    let vn = args.first().copied().unwrap_or(Value::zero(out_len));
    let total = usize::from(out_len).min(vn.len()).min(16);
    let elem = args
        .get(2)
        .map_or(total, |v| v.as_u64() as usize)
        .clamp(1, 8);
    let bits = (elem * 8) as u32;
    let raw_imm = args.get(1).map_or(0u64, Value::as_u64) as u32;
    // SLEIGH scalar `sqshl`/`uqshl` immediate encodes `(bits - shift)`.
    let shift = if args.len() == 2 {
        bits.saturating_sub(raw_imm)
    } else {
        raw_imm
    };
    let lanes = total / elem;
    let vnb = vn.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..lanes {
        let raw = read_lane_u64(vnb, i * elem, elem);
        let res = if signed {
            sat_signed_shl(signed_lane(raw, elem), shift, bits)
        } else {
            sat_unsigned_shl(unsigned_lane(raw, elem), shift, bits)
        };
        write_lane_u64(ob, i * elem, elem, res);
    }
    out
}

fn sat_signed_shl(val: i128, shift: u32, bits: u32) -> u64 {
    if shift == 0 {
        return val as u64;
    }
    if val == 0 {
        return 0;
    }
    if shift >= bits {
        return sat_signed(if val < 0 { i128::MIN } else { i128::MAX }, bits);
    }
    sat_signed(val << shift, bits)
}

fn sat_unsigned_shl(val: u128, shift: u32, bits: u32) -> u64 {
    if shift == 0 {
        return val as u64;
    }
    if val == 0 {
        return 0;
    }
    if shift >= bits {
        return bit_mask(bits);
    }
    sat_unsigned_u128(val << shift, bits)
}

fn eval_var_shift(args: &[Value], out_len: u8, op: VarShift) -> Value {
    let vn = args.first().copied().unwrap_or(Value::zero(out_len));
    let vm = args.get(1).copied().unwrap_or(Value::zero(out_len));
    let total = usize::from(out_len).min(vn.len()).min(vm.len()).min(16);
    let elem = args
        .get(2)
        .map_or(total, |v| v.as_u64() as usize)
        .clamp(1, 8);
    let bits = (elem * 8) as u32;
    let lanes = total / elem;
    let vnb = vn.as_le_bytes();
    let vmb = vm.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    let is_signed = matches!(op, VarShift::Srshl | VarShift::Sqshl | VarShift::Sqrshl);
    let is_sat = matches!(
        op,
        VarShift::Sqshl | VarShift::Uqshl | VarShift::Sqrshl | VarShift::Uqrshl
    );
    let is_round = matches!(
        op,
        VarShift::Srshl | VarShift::Urshl | VarShift::Sqrshl | VarShift::Uqrshl
    );
    for i in 0..lanes {
        let raw = read_lane_u64(vnb, i * elem, elem);
        let shift = i32::from(vmb[i * elem] as i8);
        let res = if shift >= 0 {
            let s = shift as u32;
            if is_sat {
                if is_signed {
                    sat_signed_shl(signed_lane(raw, elem), s, bits)
                } else {
                    sat_unsigned_shl(unsigned_lane(raw, elem), s, bits)
                }
            } else if s >= bits {
                0
            } else {
                (unsigned_lane(raw, elem) << s) as u64
            }
        } else {
            let r = (-shift) as u32;
            if is_signed {
                let s = signed_lane(raw, elem);
                if is_round {
                    if r > bits {
                        0
                    } else {
                        ((s + (1i128 << (r - 1))) >> r) as u64
                    }
                } else if r >= bits {
                    if s < 0 { u64::MAX } else { 0 }
                } else {
                    (s >> r) as u64
                }
            } else {
                let u = unsigned_lane(raw, elem);
                if is_round {
                    if r > bits {
                        0
                    } else {
                        ((u + (1u128 << (r - 1))) >> r) as u64
                    }
                } else if r >= bits {
                    0
                } else {
                    (u >> r) as u64
                }
            }
        };
        write_lane_u64(ob, i * elem, elem, res);
    }
    out
}

fn eval_narrow_xtn(args: &[Value], out_len: u8, mode: NarrowMode, high_half: bool) -> Value {
    let vd = args.first().copied().unwrap_or(Value::zero(out_len));
    let vn = args.get(1).copied().unwrap_or(Value::zero(16));
    let in_elem = args
        .get(2)
        .map_or(vn.len(), |v| v.as_u64() as usize)
        .clamp(2, 8);
    let out_elem = in_elem / 2;
    let out_bits = (out_elem * 8) as u32;
    let mut out = if high_half { vd } else { Value::zero(out_len) };
    let dst_base = if high_half {
        usize::from(out_len) / 2
    } else {
        0
    };
    let lanes = ((usize::from(out_len) - dst_base) / out_elem).min(vn.len() / in_elem);
    let vnb = vn.as_le_bytes();
    let ob = out.as_le_bytes_mut();
    for i in 0..lanes {
        let raw = read_lane_u64(vnb, i * in_elem, in_elem);
        let res = match mode {
            NarrowMode::SignedToSigned => sat_signed(signed_lane(raw, in_elem), out_bits),
            NarrowMode::UnsignedToUnsigned => {
                sat_unsigned_u128(unsigned_lane(raw, in_elem), out_bits)
            }
            NarrowMode::SignedToUnsigned => sat_unsigned(signed_lane(raw, in_elem), out_bits),
        };
        write_lane_u64(ob, dst_base + i * out_elem, out_elem, res);
    }
    out
}

fn eval_narrow_shift(args: &[Value], out_len: u8, op: NarrowShift, high_half: bool) -> Value {
    let vd = args.first().copied().unwrap_or(Value::zero(out_len));
    let vn = args.get(1).copied().unwrap_or(Value::zero(16));
    let shift = args.get(2).map_or(0u32, |v| v.as_u64() as u32);
    let in_elem = args
        .get(3)
        .map_or(vn.len(), |v| v.as_u64() as usize)
        .clamp(2, 8);
    let out_elem = in_elem / 2;
    let out_bits = (out_elem * 8) as u32;
    let mut out = if high_half { vd } else { Value::zero(out_len) };
    let dst_base = if high_half {
        usize::from(out_len) / 2
    } else {
        0
    };
    let lanes = ((usize::from(out_len) - dst_base) / out_elem).min(vn.len() / in_elem);
    let vnb = vn.as_le_bytes();
    let ob = out.as_le_bytes_mut();
    let round = if shift > 0
        && matches!(
            op,
            NarrowShift::Rshrn | NarrowShift::Sqrshrn | NarrowShift::Sqrshrun
        ) {
        1i128 << (shift - 1)
    } else {
        0
    };
    for i in 0..lanes {
        let raw = read_lane_u64(vnb, i * in_elem, in_elem);
        let res = match op {
            NarrowShift::Rshrn => {
                let u = unsigned_lane(raw, in_elem);
                let r = if shift > 0 { 1u128 << (shift - 1) } else { 0 };
                ((u + r) >> shift) as u64
            }
            NarrowShift::Sqshrn | NarrowShift::Sqrshrn => {
                let s = (signed_lane(raw, in_elem) + round) >> shift;
                sat_signed(s, out_bits)
            }
            NarrowShift::Uqshrn => {
                let u = unsigned_lane(raw, in_elem) >> shift;
                sat_unsigned_u128(u, out_bits)
            }
            NarrowShift::Sqshrun | NarrowShift::Sqrshrun => {
                let s = (signed_lane(raw, in_elem) + round) >> shift;
                sat_unsigned(s, out_bits)
            }
        };
        write_lane_u64(ob, dst_base + i * out_elem, out_elem, res);
    }
    out
}

fn eval_uqrshrn(args: &[Value], out_len: u8) -> Value {
    // SLEIGH `NEON_uqrshrn` omits `vd` and passes `(vn, shift, [in_elem])`.
    let vn = args.first().copied().unwrap_or(Value::zero(16));
    let shift = args.get(1).map_or(0u32, |v| v.as_u64() as u32);
    let in_elem = args
        .get(2)
        .map_or(vn.len(), |v| v.as_u64() as usize)
        .clamp(2, 8);
    let out_elem = in_elem / 2;
    let out_bits = (out_elem * 8) as u32;
    let lanes = (usize::from(out_len) / out_elem).min(vn.len() / in_elem);
    let vnb = vn.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    let round = if shift > 0 { 1u128 << (shift - 1) } else { 0 };
    for i in 0..lanes {
        let u = unsigned_lane(read_lane_u64(vnb, i * in_elem, in_elem), in_elem);
        let shifted = (u + round) >> shift;
        write_lane_u64(
            ob,
            i * out_elem,
            out_elem,
            sat_unsigned_u128(shifted, out_bits),
        );
    }
    out
}

fn eval_round_high_narrow(args: &[Value], out_len: u8, is_sub: bool, high_half: bool) -> Value {
    let vd = args.first().copied().unwrap_or(Value::zero(out_len));
    let vn = args.get(1).copied().unwrap_or(Value::zero(16));
    let vm = args.get(2).copied().unwrap_or(Value::zero(16));
    let in_elem = args
        .get(3)
        .map_or(vn.len(), |v| v.as_u64() as usize)
        .clamp(2, 8);
    let out_elem = in_elem / 2;
    let out_bits = (out_elem * 8) as u32;
    let mut out = if high_half { vd } else { Value::zero(out_len) };
    let dst_base = if high_half {
        usize::from(out_len) / 2
    } else {
        0
    };
    let lanes = ((usize::from(out_len) - dst_base) / out_elem)
        .min(vn.len() / in_elem)
        .min(vm.len() / in_elem);
    let vnb = vn.as_le_bytes();
    let vmb = vm.as_le_bytes();
    let ob = out.as_le_bytes_mut();
    let round = 1i128 << (out_bits - 1);
    for i in 0..lanes {
        let a = unsigned_lane(read_lane_u64(vnb, i * in_elem, in_elem), in_elem) as i128;
        let b = unsigned_lane(read_lane_u64(vmb, i * in_elem, in_elem), in_elem) as i128;
        let wide = if is_sub { a - b } else { a + b };
        let res = ((wide + round) >> out_bits) as u64;
        write_lane_u64(ob, dst_base + i * out_elem, out_elem, res);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mem::SoftMmu;
    use crate::overlay_handlers::FidelityTracker;
    use crate::state::CpuState;
    use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
    use gndli_sleigh::{ContextState, IsaInfo, RegisterMap, SpaceDef};

    fn a64_test_isa() -> IsaInfo {
        IsaInfo {
            language_id: "AARCH64:LE:64:v8A".to_string(),
            arch: ArchId::Aarch64,
            endian: Endianness::Little,
            addr_bits: 64,
            spaces: vec![SpaceDef {
                id: AddressSpaceId(0),
                name: "ram".to_string(),
                kind: AddressSpaceKind::Ram,
                addr_bytes: 8,
                wordsize: 1,
                is_default: true,
                big_endian: false,
            }],
            default_space: AddressSpaceId(0),
            const_space: AddressSpaceId(3),
            register_space: AddressSpaceId(4),
            unique_space: AddressSpaceId(2),
            registers: RegisterMap::new(AddressSpaceId(4), Vec::new()),
            program_counter: None,
            stack_pointer: None,
            context_fields: Vec::new(),
            default_context: ContextState::default(),
            noflow_mask: ContextState::default(),
            user_ops: Vec::new(),
            max_inst_len: 4,
            unique_base: 0,
            unique_mask: 0,
        }
    }

    fn call_with_vns(name: &str, args: &[Value], vns: &[Varnode], out_len: u8) -> u128 {
        let isa = a64_test_isa();
        let mut cpu = CpuState::new(&isa);
        let mut mmu = SoftMmu::new();
        let mut fid = FidelityTracker::default();
        let mut ctx = UserOpContext {
            cpu: &mut cpu,
            mmu: &mut mmu,
            isa: &isa,
            addr: Address::new(AddressSpaceId(0), 0),
            next_addr: Address::new(AddressSpaceId(0), 4),
            arg_varnodes: vns,
            syscalls: None,
            fidelity: &mut fid,
            nondet: None,
        };
        match try_handle_a64_neon_int(name, args, out_len, &mut ctx).expect("neon op ok") {
            Some(UserOpOutcome::Continue(Some(v))) => v.as_u128(),
            other => panic!("{name}: unexpected outcome {other:?}"),
        }
    }

    fn reg_vn(size: u32) -> Varnode {
        Varnode {
            space: AddressSpaceId(4),
            offset: 0,
            size,
        }
    }

    fn const_vn(val: u64, size: u32) -> Varnode {
        Varnode {
            space: AddressSpaceId(3),
            offset: val,
            size,
        }
    }

    #[test]
    fn neon_umull_and_sqdmul_family() {
        // umull v0.2D, v1.2S, v2.2S
        let vn = Value::from_u64((0xffff_ffffu64 << 32) | 0x0001_0003, 8);
        let vm = Value::from_u64((0x0000_0002u64 << 32) | 0x0001_0005, 8);
        let got = call_with_vns(
            "NEON_umull",
            &[vn, vm, Value::from_u64(4, 1)],
            &[reg_vn(8), reg_vn(8), const_vn(4, 1)],
            16,
        );
        let lo = got as u64;
        let hi = (got >> 64) as u64;
        assert_eq!(lo, 0x0001_0003u64 * 0x0001_0005u64);
        assert_eq!(hi, 0xffff_ffffu64 * 2u64);

        // sqdmull v0.2D, v1.2S, v2.2S with MIN * MIN saturation
        let min_pair = Value::from_u64((0x8000_0000u64 << 32) | 3u64, 8);
        let rhs_pair = Value::from_u64((0x8000_0000u64 << 32) | 7u64, 8);
        let sqdmull = call_with_vns(
            "NEON_sqdmull",
            &[min_pair, rhs_pair, Value::from_u64(4, 1)],
            &[reg_vn(8), reg_vn(8), const_vn(4, 1)],
            16,
        );
        assert_eq!(sqdmull as u64, 42);
        assert_eq!((sqdmull >> 64) as u64, i64::MAX as u64);

        // sqrdmulh s0, s1, s2: 0x4000_0000 * 0x4000_0000 * 2 >> 32 = 0x2000_0000
        let sqrd = call_with_vns(
            "NEON_sqrdmulh",
            &[
                Value::from_u64(0x4000_0000, 4),
                Value::from_u64(0x4000_0000, 4),
            ],
            &[reg_vn(4), reg_vn(4)],
            4,
        );
        assert_eq!(sqrd, 0x2000_0000);

        // sqrdmlah v0.4s: acc=10, a=0x4000_0000, b=0x4000_0000 -> 10 + 0x2000_0000
        let mlah = call_with_vns(
            "NEON_sqrdml_as_h",
            &[
                Value::from_u128(10, 16),
                Value::from_u128(0x4000_0000, 16),
                Value::from_u128(0x4000_0000, 16),
                Value::from_u64(32, 1),
                Value::from_u64(4, 1),
                Value::from_u64(0, 1),
            ],
            &[],
            16,
        );
        assert_eq!(mlah as u32, 0x2000_000a);
    }

    #[test]
    fn neon_sat_halving_abs_and_bits() {
        let max_s32 = Value::from_u64(0x7fff_ffff, 4);
        let one = Value::from_u64(1, 4);
        assert_eq!(
            call_with_vns("NEON_sqadd", &[max_s32, one], &[], 4),
            0x7fff_ffff
        );
        assert_eq!(
            call_with_vns("NEON_uqsub", &[one, Value::from_u64(5, 4)], &[], 4),
            0
        );
        assert_eq!(
            call_with_vns(
                "NEON_usqadd",
                &[
                    Value::from_u64(2, 4),
                    Value::from_u64((-5i32) as u32 as u64, 4)
                ],
                &[],
                4
            ),
            0
        );
        assert_eq!(
            call_with_vns(
                "NEON_urhadd",
                &[Value::from_u64(3, 4), Value::from_u64(4, 4)],
                &[],
                4
            ),
            4
        );
        assert_eq!(
            call_with_vns(
                "NEON_uaba",
                &[
                    Value::from_u64(10, 4),
                    Value::from_u64(3, 4),
                    Value::from_u64(9, 4)
                ],
                &[],
                4
            ),
            16
        );
        assert_eq!(
            call_with_vns(
                "NEON_rbit",
                &[Value::from_u64(0x81_03, 8), Value::from_u64(1, 1)],
                &[],
                8
            ),
            0x81_c0
        );
        assert_eq!(
            call_with_vns(
                "NEON_cls",
                &[
                    Value::from_u128(
                        (u128::from(0xffff_ffffu32) << 96)
                            | (u128::from(0x2000_0000u32) << 64)
                            | (u128::from(0x8000_0000u32) << 32),
                        16
                    ),
                    Value::from_u64(4, 1)
                ],
                &[],
                16
            ),
            (31u128 << 96) | (1u128 << 64) | 31u128
        );
    }

    #[test]
    fn neon_shifts_and_narrowing_preserve_sleigh_contracts() {
        // Scalar urshr d0, d1, #2 -> SLEIGH encodes -62 (0xc2)
        let urshr = call_with_vns(
            "NEON_urshr",
            &[
                Value::from_u64(0x12, 8),
                Value::from_u64((-62i8) as u8 as u64, 1),
            ],
            &[reg_vn(8), const_vn((-62i8) as u64, 1)],
            8,
        );
        assert_eq!(urshr, 5); // (18 + 2) >> 2 = 5

        // Scalar sqshl d0, d1, #2 -> SLEIGH encodes 64 - 2 = 62
        let sqshl_imm = call_with_vns(
            "NEON_sqshl",
            &[Value::from_u64(0x10, 8), Value::from_u64(62, 1)],
            &[reg_vn(8), const_vn(62, 1)],
            8,
        );
        assert_eq!(sqshl_imm, 0x40);

        // sqxtn2 v0.8H, v1.4S preserves lower 64 bits of v0
        let vd_lo = 0x1111_2222_3333_4444u128;
        let vn = (u128::from(0x0001_0000u32) << 96)
            | (u128::from((-40000i32) as u32) << 64)
            | (u128::from(42u32) << 32)
            | u128::from((-7i32) as u32);
        let narrowed = call_with_vns(
            "NEON_sqxtn2",
            &[
                Value::from_u128(vd_lo, 16),
                Value::from_u128(vn, 16),
                Value::from_u64(4, 1),
            ],
            &[reg_vn(16), reg_vn(16), const_vn(4, 1)],
            16,
        );
        assert_eq!(narrowed as u64, vd_lo as u64);
        assert_eq!((narrowed >> 64) as u64, 0x7fff_8000_002a_fff9);

        // uqrshrn v0.4H, v1.4S, #2 (3-arg no-vd SLEIGH form)
        let uqr = call_with_vns(
            "NEON_uqrshrn",
            &[
                Value::from_u128(u128::from(0x0004_0000u32) << 32 | 10u128, 16),
                Value::from_u64(2, 1),
                Value::from_u64(4, 1),
            ],
            &[reg_vn(16), const_vn(2, 1), const_vn(4, 1)],
            8,
        );
        assert_eq!(uqr, 0xffff_0003); // lane 0: (10+2)>>2=3; lane 1: 0x10000 sat->0xffff

        // rsubhn2 v0.8H, v1.4S, v2.4S
        let rsub2 = call_with_vns(
            "NEON_rsubhn2",
            &[
                Value::from_u128(0xaaaa_bbbb_cccc_dddd, 16),
                Value::from_u128(0x0005_8000, 16),
                Value::from_u128(0x0002_0000, 16),
                Value::from_u64(4, 1),
            ],
            &[],
            16,
        );
        assert_eq!(rsub2 as u64, 0xaaaa_bbbb_cccc_dddd);
        assert_eq!(((rsub2 >> 64) as u16), 4); // (0x38000 + 0x8000) >> 16 = 4
    }
}
