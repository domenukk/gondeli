// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bit-exact architectural native `f32`/`f64` fast paths shared by `float_ops` and the
//! AArch64, RISC-V, and x86/AVX floating-point overlays.
//!
//! Every helper guarantees 100% IEEE-754 result, signed-zero, NaN, and sticky [`FpFlags`]
//! parity with `rustc_apfloat`: inputs outside the verified normal/zero domain or outputs
//! near subnormal/overflow/zero boundaries return `None` so callers fall back to softfloat.

#![forbid(unsafe_code)]

use gndli_sleigh::PcodeOp;
use rustc_apfloat::{Round, Status};

use crate::state::{FpConfig, FpFlags, RoundingMode};
use crate::value::Value;

/// Binary arithmetic selector for architectural native `f32`/`f64` fast paths.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum FastBinOp {
    Add,
    Sub,
    Mul,
    Div,
}

const F32_SIGN: u32 = 0x8000_0000;
const F32_ABS: u32 = 0x7fff_ffff;
const F32_INF: u32 = 0x7f80_0000;
const F32_MIN_POS: u32 = 0x0080_0000;
/// Biased exponent `>= 28` guarantees any non-zero `mul_add` residual is `>= 2^-147 > 2^-149`.
const F32_FMA_SAFE_MIN: u32 = 28 << 23;

const F64_SIGN: u64 = 0x8000_0000_0000_0000;
const F64_ABS: u64 = 0x7fff_ffff_ffff_ffff;
const F64_INF: u64 = 0x7ff0_0000_0000_0000;
const F64_MIN_POS: u64 = 0x0010_0000_0000_0000;
/// Biased exponent `>= 56` guarantees any non-zero `mul_add` residual is `>= 2^-1073 > 2^-1074`.
const F64_FMA_SAFE_MIN: u64 = 56 << 52;
const F64_I64_MIN: f64 = -9_223_372_036_854_775_808.0;
const F64_I64_LIM: f64 = 9_223_372_036_854_775_808.0;
const F64_U64_LIM: f64 = 18_446_744_073_709_551_616.0;

#[inline]
pub(crate) const fn to_ap_round(mode: RoundingMode) -> Round {
    match mode {
        RoundingMode::NearestTiesToEven => Round::NearestTiesToEven,
        RoundingMode::TowardPositive => Round::TowardPositive,
        RoundingMode::TowardNegative => Round::TowardNegative,
        RoundingMode::TowardZero => Round::TowardZero,
        RoundingMode::NearestTiesToAway => Round::NearestTiesToAway,
    }
}

#[inline]
pub(crate) const fn from_ap_round(mode: Round) -> RoundingMode {
    match mode {
        Round::NearestTiesToEven => RoundingMode::NearestTiesToEven,
        Round::TowardPositive => RoundingMode::TowardPositive,
        Round::TowardNegative => RoundingMode::TowardNegative,
        Round::TowardZero => RoundingMode::TowardZero,
        Round::NearestTiesToAway => RoundingMode::NearestTiesToAway,
    }
}

#[inline]
pub(crate) fn merge_status(flags: &mut FpFlags, status: Status) {
    if status.contains(Status::INVALID_OP) {
        *flags |= FpFlags::INVALID_OP;
    }
    if status.contains(Status::DIV_BY_ZERO) {
        *flags |= FpFlags::DIV_BY_ZERO;
    }
    if status.contains(Status::OVERFLOW) {
        *flags |= FpFlags::OVERFLOW;
    }
    if status.contains(Status::UNDERFLOW) {
        *flags |= FpFlags::UNDERFLOW;
    }
    if status.contains(Status::INEXACT) {
        *flags |= FpFlags::INEXACT;
    }
}

#[inline]
pub(crate) const fn is_normal_f32(b: u32) -> bool {
    (b & F32_ABS).wrapping_sub(F32_MIN_POS) < (F32_INF - F32_MIN_POS)
}

#[inline]
pub(crate) const fn is_normal_or_zero_f32(b: u32) -> bool {
    let a = b & F32_ABS;
    a == 0 || a.wrapping_sub(F32_MIN_POS) < (F32_INF - F32_MIN_POS)
}

/// Strictly normal `f32` (`MIN_POSITIVE < |x| < INF`), guaranteeing no overflow, no tininess
/// (before or after rounding), no subnormal FTZ, no NaN, and no signed-zero edge cases.
#[inline]
pub(crate) const fn is_safe_normal_f32(b: u32) -> bool {
    (b & F32_ABS).wrapping_sub(F32_MIN_POS + 1) < (F32_INF - (F32_MIN_POS + 1))
}

#[inline]
pub(crate) const fn is_normal_f64(b: u64) -> bool {
    (b & F64_ABS).wrapping_sub(F64_MIN_POS) < (F64_INF - F64_MIN_POS)
}

#[inline]
pub(crate) const fn is_normal_or_zero_f64(b: u64) -> bool {
    let a = b & F64_ABS;
    a == 0 || a.wrapping_sub(F64_MIN_POS) < (F64_INF - F64_MIN_POS)
}

/// Strictly normal `f64` (`MIN_POSITIVE < |x| < INF`), guaranteeing no overflow, no tininess
/// (before or after rounding), no subnormal FTZ, no NaN, and no signed-zero edge cases.
#[inline]
pub(crate) const fn is_safe_normal_f64(b: u64) -> bool {
    (b & F64_ABS).wrapping_sub(F64_MIN_POS + 1) < (F64_INF - (F64_MIN_POS + 1))
}

#[inline]
pub(crate) fn round_f32_native(x: f32, rm: RoundingMode) -> f32 {
    match rm {
        RoundingMode::NearestTiesToEven => x.round_ties_even(),
        RoundingMode::TowardPositive => x.ceil(),
        RoundingMode::TowardNegative => x.floor(),
        RoundingMode::TowardZero => x.trunc(),
        RoundingMode::NearestTiesToAway => x.round(),
    }
}

#[inline]
pub(crate) fn round_f64_native(x: f64, rm: RoundingMode) -> f64 {
    match rm {
        RoundingMode::NearestTiesToEven => x.round_ties_even(),
        RoundingMode::TowardPositive => x.ceil(),
        RoundingMode::TowardNegative => x.floor(),
        RoundingMode::TowardZero => x.trunc(),
        RoundingMode::NearestTiesToAway => x.round(),
    }
}

/// Architectural `f32` round-to-integral across all 5 IEEE-754 rounding modes.
#[inline]
pub(crate) fn try_fast_rint_f32(
    bits: u32,
    rm: RoundingMode,
    signal_inexact: bool,
    flags: &mut FpFlags,
) -> Option<u32> {
    if !is_normal_or_zero_f32(bits) {
        return None;
    }
    let rb = round_f32_native(f32::from_bits(bits), rm).to_bits();
    if signal_inexact && rb != bits {
        *flags |= FpFlags::INEXACT;
    }
    Some(rb)
}

/// Architectural `f64` round-to-integral across all 5 IEEE-754 rounding modes.
#[inline]
pub(crate) fn try_fast_rint_f64(
    bits: u64,
    rm: RoundingMode,
    signal_inexact: bool,
    flags: &mut FpFlags,
) -> Option<u64> {
    if !is_normal_or_zero_f64(bits) {
        return None;
    }
    let rb = round_f64_native(f64::from_bits(bits), rm).to_bits();
    if signal_inexact && rb != bits {
        *flags |= FpFlags::INEXACT;
    }
    Some(rb)
}

/// Architectural RNE `f32` `+`, `-`, `*`, `/` with exact sticky `INEXACT` detection.
#[inline]
pub(crate) fn try_fast_bin_f32(
    op: FastBinOp,
    a_bits: u32,
    b_bits: u32,
    rm: RoundingMode,
    flags: &mut FpFlags,
) -> Option<u32> {
    let b_ok = if op == FastBinOp::Div {
        is_normal_f32(b_bits)
    } else {
        is_normal_or_zero_f32(b_bits)
    };
    if rm != RoundingMode::NearestTiesToEven || !is_normal_or_zero_f32(a_bits) || !b_ok {
        return None;
    }
    let (a, b) = (f32::from_bits(a_bits), f32::from_bits(b_bits));
    let r = match op {
        FastBinOp::Add => a + b,
        FastBinOp::Sub => a - b,
        FastBinOp::Mul => a * b,
        FastBinOp::Div => a / b,
    };
    let rb = r.to_bits();
    if !is_safe_normal_f32(rb) {
        return None;
    }
    if !flags.contains(FpFlags::INEXACT) {
        let inexact = match op {
            FastBinOp::Add | FastBinOp::Sub => {
                let nb = if op == FastBinOp::Sub { -b } else { b };
                let (hi, lo) = if a.abs() >= nb.abs() {
                    (a, nb)
                } else {
                    (nb, a)
                };
                (lo - (r - hi)) != 0.0
            }
            FastBinOp::Mul => f64::from(r) != f64::from(a) * f64::from(b),
            FastBinOp::Div => {
                if (a_bits & F32_ABS) < F32_FMA_SAFE_MIN {
                    return None;
                }
                r.mul_add(b, -a) != 0.0
            }
        };
        if inexact {
            *flags |= FpFlags::INEXACT;
        }
    }
    Some(rb)
}

/// Architectural RNE `f64` `+`, `-`, `*`, `/` with exact sticky `INEXACT` detection.
#[inline]
pub(crate) fn try_fast_bin_f64(
    op: FastBinOp,
    a_bits: u64,
    b_bits: u64,
    rm: RoundingMode,
    flags: &mut FpFlags,
) -> Option<u64> {
    let b_ok = if op == FastBinOp::Div {
        is_normal_f64(b_bits)
    } else {
        is_normal_or_zero_f64(b_bits)
    };
    if rm != RoundingMode::NearestTiesToEven || !is_normal_or_zero_f64(a_bits) || !b_ok {
        return None;
    }
    let (a, b) = (f64::from_bits(a_bits), f64::from_bits(b_bits));
    let r = match op {
        FastBinOp::Add => a + b,
        FastBinOp::Sub => a - b,
        FastBinOp::Mul => a * b,
        FastBinOp::Div => a / b,
    };
    let rb = r.to_bits();
    if !is_safe_normal_f64(rb) {
        return None;
    }
    if !flags.contains(FpFlags::INEXACT) {
        let inexact = match op {
            FastBinOp::Add | FastBinOp::Sub => {
                let nb = if op == FastBinOp::Sub { -b } else { b };
                let (hi, lo) = if a.abs() >= nb.abs() {
                    (a, nb)
                } else {
                    (nb, a)
                };
                (lo - (r - hi)) != 0.0
            }
            FastBinOp::Mul => {
                if (rb & F64_ABS) < F64_FMA_SAFE_MIN {
                    return None;
                }
                a.mul_add(b, -r) != 0.0
            }
            FastBinOp::Div => {
                if (a_bits & F64_ABS) < F64_FMA_SAFE_MIN {
                    return None;
                }
                r.mul_add(b, -a) != 0.0
            }
        };
        if inexact {
            *flags |= FpFlags::INEXACT;
        }
    }
    Some(rb)
}

/// Architectural RNE `f32` `sqrt` on positive normal inputs.
#[inline]
pub(crate) fn try_fast_sqrt_f32(a_bits: u32, rm: RoundingMode, flags: &mut FpFlags) -> Option<u32> {
    if rm != RoundingMode::NearestTiesToEven
        || a_bits.wrapping_sub(F32_MIN_POS) >= (F32_INF - F32_MIN_POS)
    {
        return None;
    }
    let a = f32::from_bits(a_bits);
    let r = a.sqrt();
    if !flags.contains(FpFlags::INEXACT) {
        if a_bits < F32_FMA_SAFE_MIN {
            return None;
        }
        if r.mul_add(r, -a) != 0.0 {
            *flags |= FpFlags::INEXACT;
        }
    }
    Some(r.to_bits())
}

/// Architectural RNE `f64` `sqrt` on positive normal inputs.
#[inline]
pub(crate) fn try_fast_sqrt_f64(a_bits: u64, rm: RoundingMode, flags: &mut FpFlags) -> Option<u64> {
    if rm != RoundingMode::NearestTiesToEven
        || a_bits.wrapping_sub(F64_MIN_POS) >= (F64_INF - F64_MIN_POS)
    {
        return None;
    }
    let a = f64::from_bits(a_bits);
    let r = a.sqrt();
    if !flags.contains(FpFlags::INEXACT) {
        if a_bits < F64_FMA_SAFE_MIN {
            return None;
        }
        if r.mul_add(r, -a) != 0.0 {
            *flags |= FpFlags::INEXACT;
        }
    }
    Some(r.to_bits())
}

/// Architectural single-rounding RNE `f32` fused multiply-add (`a * b + c`).
#[inline]
pub(crate) fn try_fast_fma_f32(
    a_bits: u32,
    b_bits: u32,
    c_bits: u32,
    rm: RoundingMode,
    flags: &mut FpFlags,
) -> Option<u32> {
    if rm != RoundingMode::NearestTiesToEven
        || !is_normal_or_zero_f32(a_bits)
        || !is_normal_or_zero_f32(b_bits)
        || !is_normal_or_zero_f32(c_bits)
    {
        return None;
    }
    let (a, b, c) = (
        f32::from_bits(a_bits),
        f32::from_bits(b_bits),
        f32::from_bits(c_bits),
    );
    let r = a.mul_add(b, c);
    let rb = r.to_bits();
    if !is_safe_normal_f32(rb) {
        return None;
    }
    if !flags.contains(FpFlags::INEXACT) {
        let (pd, cd) = (f64::from(a) * f64::from(b), f64::from(c));
        let s = pd + cd;
        let (hi, lo) = if pd.abs() >= cd.abs() {
            (pd, cd)
        } else {
            (cd, pd)
        };
        if (lo - (s - hi)) != 0.0 || f64::from(r) != s {
            *flags |= FpFlags::INEXACT;
        }
    }
    Some(rb)
}

/// Architectural single-rounding RNE `f64` fused multiply-add (`a * b + c`).
#[inline]
pub(crate) fn try_fast_fma_f64(
    a_bits: u64,
    b_bits: u64,
    c_bits: u64,
    rm: RoundingMode,
    flags: &mut FpFlags,
) -> Option<u64> {
    if rm != RoundingMode::NearestTiesToEven
        || !is_normal_or_zero_f64(a_bits)
        || !is_normal_or_zero_f64(b_bits)
        || !is_normal_or_zero_f64(c_bits)
    {
        return None;
    }
    let (a, b, c) = (
        f64::from_bits(a_bits),
        f64::from_bits(b_bits),
        f64::from_bits(c_bits),
    );
    if flags.contains(FpFlags::INEXACT) {
        let rb = a.mul_add(b, c).to_bits();
        return is_safe_normal_f64(rb).then_some(rb);
    }
    let p = a * b;
    let zero_p = a == 0.0 || b == 0.0;
    if !zero_p
        && (p.to_bits() & F64_ABS).wrapping_sub(F64_FMA_SAFE_MIN) >= (F64_INF - F64_FMA_SAFE_MIN)
    {
        return None;
    }
    if !zero_p && a.mul_add(b, -p) != 0.0 {
        return None;
    }
    let r = p + c;
    let rb = r.to_bits();
    if !is_safe_normal_f64(rb) {
        return None;
    }
    let (hi, lo) = if p.abs() >= c.abs() { (p, c) } else { (c, p) };
    if (lo - (r - hi)) != 0.0 {
        *flags |= FpFlags::INEXACT;
    }
    Some(rb)
}

/// Architectural `f32 -> f64` widening conversion on finite non-subnormal inputs (always exact).
#[inline]
pub(crate) fn try_fast_cvt_f32_to_f64(a_bits: u32) -> Option<u64> {
    is_normal_or_zero_f32(a_bits).then(|| f64::from(f32::from_bits(a_bits)).to_bits())
}

/// Architectural RNE `f64 -> f32` narrowing conversion on finite normal inputs.
#[inline]
pub(crate) fn try_fast_cvt_f64_to_f32(
    a_bits: u64,
    rm: RoundingMode,
    flags: &mut FpFlags,
) -> Option<u32> {
    if rm != RoundingMode::NearestTiesToEven || !is_normal_f64(a_bits) {
        return None;
    }
    let fa = f64::from_bits(a_bits);
    let r = fa as f32;
    let rb = r.to_bits();
    if !is_safe_normal_f32(rb) {
        return None;
    }
    if f64::from(r) != fa {
        *flags |= FpFlags::INEXACT;
    }
    Some(rb)
}

/// Architectural `f64 -> int` conversion across all 5 IEEE-754 rounding modes when in range.
///
/// For 32-bit signed outputs, the returned `u64` is sign-extended from `i32`. For 32-bit unsigned
/// outputs, the returned `u64` is zero-extended from `u32`.
#[inline]
pub(crate) fn try_fast_f64_to_int(
    x: f64,
    rm: RoundingMode,
    unsigned: bool,
    width_bits: u32,
    flags: &mut FpFlags,
) -> Option<u64> {
    let r = round_f64_native(x, rm);
    let out = match (unsigned, width_bits) {
        (false, 32) if r >= f64::from(i32::MIN) && r <= f64::from(i32::MAX) => {
            i64::from(r as i32) as u64
        }
        (true, 32) if r >= 0.0 && r <= f64::from(u32::MAX) => u64::from(r as u32),
        (false, 64) if (F64_I64_MIN..F64_I64_LIM).contains(&r) => (r as i64) as u64,
        (true, 64) if (0.0..F64_U64_LIM).contains(&r) => r as u64,
        _ => return None,
    };
    if r != x {
        *flags |= FpFlags::INEXACT;
    }
    Some(out)
}

/// Architectural `int -> f32` conversion under RNE.
#[inline]
pub(crate) fn try_fast_int_to_f32(
    raw: u64,
    unsigned: bool,
    width_bits: u32,
    rm: RoundingMode,
    flags: &mut FpFlags,
) -> Option<u32> {
    if rm != RoundingMode::NearestTiesToEven {
        return None;
    }
    let (r, exact) = match (unsigned, width_bits) {
        (false, 32) => {
            let s = raw as i32;
            let r = s as f32;
            (r, (r as i64) == i64::from(s))
        }
        (true, 32) => {
            let u = raw as u32;
            let r = u as f32;
            (r, (r as u64) == u64::from(u))
        }
        (false, 64) => {
            let s = raw as i64;
            let r = s as f32;
            (r, (r as i128) == i128::from(s))
        }
        (true, 64) => {
            let r = raw as f32;
            (r, (r as u128) == u128::from(raw))
        }
        _ => return None,
    };
    if !exact {
        *flags |= FpFlags::INEXACT;
    }
    Some(r.to_bits())
}

/// Architectural `int -> f64` conversion (exact for 32-bit in all modes, RNE for 64-bit).
#[inline]
pub(crate) fn try_fast_int_to_f64(
    raw: u64,
    unsigned: bool,
    width_bits: u32,
    rm: RoundingMode,
    flags: &mut FpFlags,
) -> Option<u64> {
    match (unsigned, width_bits) {
        (false, 32) => Some(f64::from(raw as i32).to_bits()),
        (true, 32) => Some(f64::from(raw as u32).to_bits()),
        (false, 64) if rm == RoundingMode::NearestTiesToEven => {
            let s = raw as i64;
            let r = s as f64;
            if (r as i128) != i128::from(s) {
                *flags |= FpFlags::INEXACT;
            }
            Some(r.to_bits())
        }
        (true, 64) if rm == RoundingMode::NearestTiesToEven => {
            let r = raw as f64;
            if (r as u128) != u128::from(raw) {
                *flags |= FpFlags::INEXACT;
            }
            Some(r.to_bits())
        }
        _ => None,
    }
}

/// Architectural IEEE-754 `min`/`max` (`-0.0 < +0.0`) on finite non-subnormal `f32` inputs.
#[inline]
pub(crate) fn try_fast_ieee_minmax_f32(a_bits: u32, b_bits: u32, is_max: bool) -> Option<u32> {
    if !is_normal_or_zero_f32(a_bits) || !is_normal_or_zero_f32(b_bits) {
        return None;
    }
    let (a, b) = (f32::from_bits(a_bits), f32::from_bits(b_bits));
    if a == b {
        return Some(if a_bits == b_bits {
            a_bits
        } else if is_max {
            0
        } else {
            F32_SIGN
        });
    }
    Some(if (a < b) ^ is_max { a_bits } else { b_bits })
}

/// Architectural IEEE-754 `min`/`max` (`-0.0 < +0.0`) on finite non-subnormal `f64` inputs.
#[inline]
pub(crate) fn try_fast_ieee_minmax_f64(a_bits: u64, b_bits: u64, is_max: bool) -> Option<u64> {
    if !is_normal_or_zero_f64(a_bits) || !is_normal_or_zero_f64(b_bits) {
        return None;
    }
    let (a, b) = (f64::from_bits(a_bits), f64::from_bits(b_bits));
    if a == b {
        return Some(if a_bits == b_bits {
            a_bits
        } else if is_max {
            0
        } else {
            F64_SIGN
        });
    }
    Some(if (a < b) ^ is_max { a_bits } else { b_bits })
}

/// Architectural x86 SSE/AVX `min`/`max` (returns `b` on equality/`±0.0`) on finite non-subnormals.
#[inline]
pub(crate) fn try_fast_x86_minmax_f32(a_bits: u32, b_bits: u32, is_max: bool) -> Option<u32> {
    if !is_normal_or_zero_f32(a_bits) || !is_normal_or_zero_f32(b_bits) {
        return None;
    }
    let (a, b) = (f32::from_bits(a_bits), f32::from_bits(b_bits));
    let pick_a = if is_max { a > b } else { a < b };
    Some(if pick_a { a_bits } else { b_bits })
}

/// Architectural x86 SSE/AVX `min`/`max` (returns `b` on equality/`±0.0`) on finite non-subnormals.
#[inline]
pub(crate) fn try_fast_x86_minmax_f64(a_bits: u64, b_bits: u64, is_max: bool) -> Option<u64> {
    if !is_normal_or_zero_f64(a_bits) || !is_normal_or_zero_f64(b_bits) {
        return None;
    }
    let (a, b) = (f64::from_bits(a_bits), f64::from_bits(b_bits));
    let pick_a = if is_max { a > b } else { a < b };
    Some(if pick_a { a_bits } else { b_bits })
}

/// Architectural `f32`/`f64` round-to-integral dispatched by element byte width (`4` or `8`).
#[inline]
pub(crate) fn try_fast_rint_bytes(
    eb: usize,
    bits: u64,
    rm: RoundingMode,
    signal_inexact: bool,
    flags: &mut FpFlags,
) -> Option<u64> {
    match eb {
        4 => try_fast_rint_f32(bits as u32, rm, signal_inexact, flags).map(u64::from),
        8 => try_fast_rint_f64(bits, rm, signal_inexact, flags),
        _ => None,
    }
}

/// Architectural single-rounding RNE `f32`/`f64` FMA dispatched by element byte width (`4` or `8`).
#[inline]
pub(crate) fn try_fast_fma_bytes(
    eb: usize,
    a: u64,
    b: u64,
    c: u64,
    rm: RoundingMode,
    flags: &mut FpFlags,
) -> Option<u64> {
    match eb {
        4 => try_fast_fma_f32(a as u32, b as u32, c as u32, rm, flags).map(u64::from),
        8 => try_fast_fma_f64(a, b, c, rm, flags),
        _ => None,
    }
}

/// Architectural IEEE-754 `min`/`max` dispatched by element byte width (`4` or `8`).
#[inline]
pub(crate) fn try_fast_ieee_minmax_bytes(eb: usize, a: u64, b: u64, is_max: bool) -> Option<u64> {
    match eb {
        4 => try_fast_ieee_minmax_f32(a as u32, b as u32, is_max).map(u64::from),
        8 => try_fast_ieee_minmax_f64(a, b, is_max),
        _ => None,
    }
}

/// Architectural `f32`/`f64 -> int` dispatched by element byte width (`4` or `8`).
#[inline]
pub(crate) fn try_fast_fp_bytes_to_int(
    eb: usize,
    bits: u64,
    rm: RoundingMode,
    unsigned: bool,
    width_bits: u32,
    flags: &mut FpFlags,
) -> Option<u64> {
    let x = match eb {
        4 if is_normal_or_zero_f32(bits as u32) => f64::from(f32::from_bits(bits as u32)),
        8 if is_normal_or_zero_f64(bits) => f64::from_bits(bits),
        _ => return None,
    };
    try_fast_f64_to_int(x, rm, unsigned, width_bits, flags)
}

/// Architectural `int -> f32`/`f64` dispatched by element byte width (`4` or `8`).
#[inline]
pub(crate) fn try_fast_int_to_fp_bytes(
    eb: usize,
    raw: u64,
    unsigned: bool,
    width_bits: u32,
    rm: RoundingMode,
    flags: &mut FpFlags,
) -> Option<u64> {
    match eb {
        4 => try_fast_int_to_f32(raw, unsigned, width_bits, rm, flags).map(u64::from),
        8 => try_fast_int_to_f64(raw, unsigned, width_bits, rm, flags),
        _ => None,
    }
}

/// Architectural native `f32`/`f64` fast path for [`crate::float_ops::eval_float_op`].
pub(crate) fn try_eval_strict_fast(
    op: PcodeOp,
    inputs: &[Value],
    out_size: u8,
    cfg: &mut FpConfig,
) -> Option<Value> {
    let in0 = inputs.first()?;
    let (w, rm) = (in0.len(), cfg.rounding_mode);
    match op {
        PcodeOp::FloatNaN if w == 4 || w == 8 => {
            let nan = if w == 4 {
                ((in0.as_u64() as u32) & F32_ABS) > F32_INF
            } else {
                (in0.as_u64() & F64_ABS) > F64_INF
            };
            Some(Value::from_bool(nan, out_size))
        }
        PcodeOp::FloatNeg if w == 4 || w == 8 => Some(Value::from_u64(
            if w == 4 {
                u64::from((in0.as_u64() as u32) ^ F32_SIGN)
            } else {
                in0.as_u64() ^ F64_SIGN
            },
            w as u8,
        )),
        PcodeOp::FloatAbs if w == 4 || w == 8 => Some(Value::from_u64(
            if w == 4 {
                u64::from((in0.as_u64() as u32) & F32_ABS)
            } else {
                in0.as_u64() & F64_ABS
            },
            w as u8,
        )),
        PcodeOp::FloatAdd | PcodeOp::FloatSub | PcodeOp::FloatMult | PcodeOp::FloatDiv
            if inputs.len() >= 2
                && inputs[1].len() == w
                && usize::from(out_size) == w
                && (w == 4 || w == 8) =>
        {
            let bop = match op {
                PcodeOp::FloatAdd => FastBinOp::Add,
                PcodeOp::FloatSub => FastBinOp::Sub,
                PcodeOp::FloatMult => FastBinOp::Mul,
                _ => FastBinOp::Div,
            };
            let bits = if w == 4 {
                try_fast_bin_f32(
                    bop,
                    in0.as_u64() as u32,
                    inputs[1].as_u64() as u32,
                    rm,
                    &mut cfg.flags,
                )
                .map(u64::from)
            } else {
                try_fast_bin_f64(bop, in0.as_u64(), inputs[1].as_u64(), rm, &mut cfg.flags)
            }?;
            Some(Value::from_u64(bits, out_size))
        }
        PcodeOp::FloatSqrt if usize::from(out_size) == w && (w == 4 || w == 8) => {
            let bits = if w == 4 {
                try_fast_sqrt_f32(in0.as_u64() as u32, rm, &mut cfg.flags).map(u64::from)
            } else {
                try_fast_sqrt_f64(in0.as_u64(), rm, &mut cfg.flags)
            }?;
            Some(Value::from_u64(bits, out_size))
        }
        PcodeOp::FloatFloor | PcodeOp::FloatCeil | PcodeOp::FloatRound
            if usize::from(out_size) == w && (w == 4 || w == 8) =>
        {
            let eff = match op {
                PcodeOp::FloatFloor => RoundingMode::TowardNegative,
                PcodeOp::FloatCeil => RoundingMode::TowardPositive,
                _ => rm,
            };
            let bits = if w == 4 {
                try_fast_rint_f32(in0.as_u64() as u32, eff, true, &mut cfg.flags).map(u64::from)
            } else {
                try_fast_rint_f64(in0.as_u64(), eff, true, &mut cfg.flags)
            }?;
            Some(Value::from_u64(bits, out_size))
        }
        PcodeOp::FloatEqual
        | PcodeOp::FloatNotEqual
        | PcodeOp::FloatLess
        | PcodeOp::FloatLessEqual
            if inputs.len() >= 2 && inputs[1].len() == w && (w == 4 || w == 8) =>
        {
            let (fa, fb) = if w == 4 {
                let (a, b) = (in0.as_u64() as u32, inputs[1].as_u64() as u32);
                if !is_normal_or_zero_f32(a) || !is_normal_or_zero_f32(b) {
                    return None;
                }
                (f64::from(f32::from_bits(a)), f64::from(f32::from_bits(b)))
            } else {
                let (a, b) = (in0.as_u64(), inputs[1].as_u64());
                if !is_normal_or_zero_f64(a) || !is_normal_or_zero_f64(b) {
                    return None;
                }
                (f64::from_bits(a), f64::from_bits(b))
            };
            let hit = match op {
                PcodeOp::FloatEqual => fa == fb,
                PcodeOp::FloatNotEqual => fa != fb,
                PcodeOp::FloatLess => fa < fb,
                _ => fa <= fb,
            };
            Some(Value::from_bool(hit, out_size))
        }
        PcodeOp::FloatFloat2Float if w == 4 && out_size == 8 => {
            try_fast_cvt_f32_to_f64(in0.as_u64() as u32).map(|b| Value::from_u64(b, 8))
        }
        PcodeOp::FloatFloat2Float if w == 8 && out_size == 4 => {
            try_fast_cvt_f64_to_f32(in0.as_u64(), rm, &mut cfg.flags)
                .map(|b| Value::from_u64(u64::from(b), 4))
        }
        PcodeOp::FloatInt2Float if (1..=4).contains(&w) && (out_size == 4 || out_size == 8) => {
            let raw = (in0.as_i128_signed() as i32 as i64) as u64;
            let bits = if out_size == 4 {
                try_fast_int_to_f32(raw, false, 32, rm, &mut cfg.flags).map(u64::from)
            } else {
                try_fast_int_to_f64(raw, false, 32, rm, &mut cfg.flags)
            }?;
            Some(Value::from_u64(bits, out_size))
        }
        PcodeOp::FloatInt2Float if w == 8 && (out_size == 4 || out_size == 8) => {
            let raw = in0.as_u64();
            let bits = if out_size == 4 {
                try_fast_int_to_f32(raw, false, 64, rm, &mut cfg.flags).map(u64::from)
            } else {
                try_fast_int_to_f64(raw, false, 64, rm, &mut cfg.flags)
            }?;
            Some(Value::from_u64(bits, out_size))
        }
        PcodeOp::FloatTrunc if (w == 4 || w == 8) && (out_size == 4 || out_size == 8) => {
            let x = if w == 4 {
                let a = in0.as_u64() as u32;
                if !is_normal_or_zero_f32(a) {
                    return None;
                }
                f64::from(f32::from_bits(a))
            } else {
                let a = in0.as_u64();
                if !is_normal_or_zero_f64(a) {
                    return None;
                }
                f64::from_bits(a)
            };
            let v = try_fast_f64_to_int(
                x,
                RoundingMode::TowardZero,
                false,
                u32::from(out_size) * 8,
                &mut cfg.flags,
            )?;
            Some(Value::from_u64(v, out_size))
        }
        _ => None,
    }
}
