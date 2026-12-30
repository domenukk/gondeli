// SPDX-License-Identifier: MIT OR Apache-2.0
//! Architectural AArch64 scalar & NEON floating-point `CALLOTHER` user-op evaluator
//! (`aarch64_fp_exec` and companion `NEON_f*` reduction/pairwise/reciprocal ops) plus
//! `FPCR`/`FPSR` synchronization with [`FpConfig`].

#![forbid(unsafe_code)]

use core::cmp::Ordering;

use gndli_sleigh::ExecutionFidelity;
use rustc_apfloat::ieee::{Double, DoubleS, Half, HalfS, IeeeFloat, Semantics, SingleS};
use rustc_apfloat::{Float, FloatConvert, Round, Status};

use crate::error::EmuExit;
use crate::fp_fast::{
    from_ap_round, merge_status, to_ap_round, try_fast_fma_bytes, try_fast_fp_bytes_to_int,
    try_fast_ieee_minmax_bytes, try_fast_int_to_fp_bytes, try_fast_rint_bytes,
};
use crate::overlay_avx::{read_lane_u64, set_opt_reg};
use crate::overlay_handlers::{UserOpContext, UserOpOutcome};
use crate::state::{FpConfig, FpFlags, RoundingMode};
use crate::value::Value;

const FPCR_RMODE_SHIFT: u32 = 22;
const FPCR_FZ_BIT: u64 = 1 << 24;
const FPCR_DN_BIT: u64 = 1 << 25;
const FPCR_SYNC_MASK: u64 = (0x3 << FPCR_RMODE_SHIFT) | FPCR_FZ_BIT | FPCR_DN_BIT;
const FPCR_WRITABLE_MASK: u64 = 0x07cf_9f07;
const FPSR_SYNC_MASK: u64 = 0x9f;
const FPSR_WRITABLE_MASK: u64 = 0x0800_009f;

#[derive(Clone, Copy, PartialEq, Eq)]
enum FpElem {
    F16 = 2,
    F32 = 4,
    F64 = 8,
}

impl FpElem {
    const fn bytes(self) -> usize {
        self as usize
    }
    const fn from_ftype(ft: u32) -> Option<Self> {
        match ft {
            0 => Some(Self::F32),
            1 => Some(Self::F64),
            3 => Some(Self::F16),
            _ => None,
        }
    }
    const fn from_bytes(n: usize) -> Option<Self> {
        match n {
            2 => Some(Self::F16),
            4 => Some(Self::F32),
            8 => Some(Self::F64),
            _ => None,
        }
    }
    const fn from_neon(is_h: bool, word: u32) -> Self {
        if is_h {
            Self::F16
        } else if ((word >> 22) & 1) != 0 {
            Self::F64
        } else {
            Self::F32
        }
    }
    const fn sign_bit(self) -> u64 {
        1u64 << (self.bytes() * 8 - 1)
    }
    const fn traits(self) -> FpTraits {
        match self {
            Self::F16 => TRAITS_F16,
            Self::F32 => TRAITS_F32,
            Self::F64 => TRAITS_F64,
        }
    }
}

#[derive(Clone, Copy)]
struct FpTraits {
    qbit: u64,
    default_qnan: u64,
    exp_bits: u32,
    frac_bits: u32,
}

const TRAITS_F16: FpTraits = FpTraits {
    qbit: 1 << 9,
    default_qnan: 0x7e00,
    exp_bits: 5,
    frac_bits: 10,
};
const TRAITS_F32: FpTraits = FpTraits {
    qbit: 1 << 22,
    default_qnan: 0x7fc0_0000,
    exp_bits: 8,
    frac_bits: 23,
};
const TRAITS_F64: FpTraits = FpTraits {
    qbit: 1 << 51,
    default_qnan: 0x7ff8_0000_0000_0000,
    exp_bits: 11,
    frac_bits: 52,
};

#[derive(Clone, Copy)]
struct RintSpec(Round, bool, Option<u32>);

#[derive(Clone, Copy)]
struct CvtIntSpec(Round, bool, u32, u32);

#[derive(Clone, Copy)]
struct FmaSpec(bool, bool);

#[derive(Clone, Copy)]
struct MinMaxSpec(bool, bool);

#[derive(Clone, Copy)]
struct SigShift {
    sig: u64,
    shift: i32,
}

#[derive(Clone, Copy)]
enum MiscOp {
    Rint(RintSpec),
    ToInt(Round, bool),
    FromInt(bool),
}

macro_rules! dispatch_fp {
    ($elem:expr, $f:ident, $($arg:expr),+ $(,)?) => {
        match $elem {
            FpElem::F16 => $f::<HalfS>($($arg,)+ TRAITS_F16),
            FpElem::F32 => $f::<SingleS>($($arg,)+ TRAITS_F32),
            FpElem::F64 => $f::<DoubleS>($($arg,)+ TRAITS_F64),
        }
    };
}

fn read_fpcr(ctx: &UserOpContext<'_>) -> u64 {
    let stored = ctx.cpu.get_reg(ctx.isa, "fpcr").unwrap_or(0) as u64;
    let rmode = match ctx.cpu.fp.rounding_mode {
        RoundingMode::TowardPositive => 1u64,
        RoundingMode::TowardNegative => 2,
        RoundingMode::TowardZero => 3,
        RoundingMode::NearestTiesToEven | RoundingMode::NearestTiesToAway => 0,
    };
    let fz = u64::from(ctx.cpu.fp.ftz || ctx.cpu.fp.daz) * FPCR_FZ_BIT;
    let dn = u64::from(ctx.cpu.fp.default_nan) * FPCR_DN_BIT;
    ((stored & !FPCR_SYNC_MASK) | (rmode << FPCR_RMODE_SHIFT) | fz | dn) & FPCR_WRITABLE_MASK
}

fn write_fpcr(raw: u64, ctx: &mut UserOpContext<'_>) {
    let val = raw & FPCR_WRITABLE_MASK;
    ctx.cpu.fp.rounding_mode = match (val >> FPCR_RMODE_SHIFT) & 3 {
        1 => RoundingMode::TowardPositive,
        2 => RoundingMode::TowardNegative,
        3 => RoundingMode::TowardZero,
        _ => RoundingMode::NearestTiesToEven,
    };
    let fz = (val & FPCR_FZ_BIT) != 0;
    (ctx.cpu.fp.ftz, ctx.cpu.fp.daz, ctx.cpu.fp.default_nan) = (fz, fz, (val & FPCR_DN_BIT) != 0);
    set_opt_reg(ctx, "fpcr", val);
}

const FPSR_MAP: [(u64, FpFlags); 6] = [
    (0x01, FpFlags::INVALID_OP),
    (0x02, FpFlags::DIV_BY_ZERO),
    (0x04, FpFlags::OVERFLOW),
    (0x08, FpFlags::UNDERFLOW),
    (0x10, FpFlags::INEXACT),
    (0x80, FpFlags::DENORMAL),
];

fn read_fpsr(ctx: &UserOpContext<'_>) -> u64 {
    let stored = ctx.cpu.get_reg(ctx.isa, "fpsr").unwrap_or(0) as u64;
    let mut bits = 0u64;
    for (m, flag) in FPSR_MAP {
        if ctx.cpu.fp.flags.contains(flag) {
            bits |= m;
        }
    }
    ((stored & !FPSR_SYNC_MASK) | bits) & FPSR_WRITABLE_MASK
}

fn write_fpsr(raw: u64, ctx: &mut UserOpContext<'_>) {
    let val = raw & FPSR_WRITABLE_MASK;
    let mut f = FpFlags::empty();
    for (m, flag) in FPSR_MAP {
        if (val & m) != 0 {
            f |= flag;
        }
    }
    ctx.cpu.fp.flags = f;
    set_opt_reg(ctx, "fpsr", val);
}

#[inline]
fn read_lane(v: &Value, lane: usize, eb: usize) -> u64 {
    read_lane_u64(v.as_le_bytes(), lane * eb, eb)
}

fn map_lanes(out_len: u8, lanes: usize, eb: usize, mut f: impl FnMut(usize) -> u64) -> Value {
    let mut out = Value::zero(out_len);
    let n = eb.min(8);
    let ob = out.as_le_bytes_mut();
    for lane in 0..lanes {
        let off = lane * eb;
        if off + n <= ob.len() {
            ob[off..off + n].copy_from_slice(&f(lane).to_le_bytes()[..n]);
        }
    }
    out
}

fn map1(out_len: u8, eb: usize, val: u64) -> Option<Value> {
    Some(map_lanes(out_len, 1, eb, |_| val))
}

fn process_nan(bits: u64, is_snan: bool, traits: FpTraits, fp: &mut FpConfig) -> u64 {
    if is_snan {
        fp.flags |= FpFlags::INVALID_OP;
    }
    if fp.default_nan {
        traits.default_qnan
    } else {
        bits | traits.qbit
    }
}

fn signed_zero<S: Semantics>(neg: bool) -> IeeeFloat<S> {
    if neg {
        -IeeeFloat::<S>::ZERO
    } else {
        IeeeFloat::<S>::ZERO
    }
}

fn finish_ftz<S: Semantics>(v: IeeeFloat<S>, fp: &mut FpConfig) -> u64 {
    if v.is_denormal() && fp.ftz {
        fp.flags |= FpFlags::UNDERFLOW | FpFlags::INEXACT;
        return signed_zero::<S>(v.is_negative()).to_bits() as u64;
    }
    v.to_bits() as u64
}

fn unpack_fz<S: Semantics>(bits: u64, fp: &mut FpConfig) -> IeeeFloat<S> {
    let f = IeeeFloat::<S>::from_bits(u128::from(bits));
    if f.is_denormal() && fp.daz {
        fp.flags |= FpFlags::DENORMAL;
        signed_zero(f.is_negative())
    } else {
        f
    }
}

fn check_nan2<S: Semantics>(
    a: IeeeFloat<S>,
    a_bits: u64,
    b: IeeeFloat<S>,
    b_bits: u64,
    traits: FpTraits,
    fp: &mut FpConfig,
) -> Option<u64> {
    if a.is_signaling() || b.is_signaling() {
        let raw = if a.is_signaling() { a_bits } else { b_bits };
        return Some(process_nan(raw, true, traits, fp));
    }
    if a.is_nan() || b.is_nan() {
        let raw = if a.is_nan() { a_bits } else { b_bits };
        return Some(process_nan(raw, false, traits, fp));
    }
    None
}

const fn unpack_sig_shift(raw: u64, traits: FpTraits, fbits: u32) -> SigShift {
    let exp_mask = (1u64 << traits.exp_bits) - 1;
    let frac = raw & ((1u64 << traits.frac_bits) - 1);
    let bias = ((1u32 << (traits.exp_bits - 1)) - 1) as i32;
    let raw_exp = ((raw >> traits.frac_bits) & exp_mask) as i32;
    let sig = if raw_exp == 0 {
        frac
    } else {
        (1u64 << traits.frac_bits) | frac
    };
    let exp = if raw_exp == 0 {
        1 - bias
    } else {
        raw_exp - bias
    };
    SigShift {
        sig,
        shift: exp - (traits.frac_bits as i32) + (fbits as i32),
    }
}

fn eval_rint_typed<S: Semantics>(
    bits: u64,
    spec: RintSpec,
    fp: &mut FpConfig,
    traits: FpTraits,
) -> u64 {
    let RintSpec(rm, exact, int_bits) = spec;
    let f = unpack_fz::<S>(bits, fp);
    if let Some(int_bits) = int_bits {
        let min_f =
            IeeeFloat::<S>::from_i128_r(-(1i128 << (int_bits - 1)), Round::NearestTiesToEven).value;
        if f.is_nan() || f.is_infinite() {
            fp.flags |= FpFlags::INVALID_OP;
            return min_f.to_bits() as u64;
        }
        if f.is_zero() {
            return f.to_bits() as u64;
        }
        let sa = f.round_to_integral(rm);
        let r = sa.value;
        if r.partial_cmp(&min_f) == Some(Ordering::Less)
            || !matches!(r.partial_cmp(&(-min_f)), Some(Ordering::Less))
        {
            fp.flags |= FpFlags::INVALID_OP;
            return min_f.to_bits() as u64;
        }
        if sa.status.contains(Status::INEXACT) {
            fp.flags |= FpFlags::INEXACT;
        }
        return r.to_bits() as u64;
    }
    if f.is_nan() {
        return process_nan(bits, f.is_signaling(), traits, fp);
    }
    if f.is_infinite() || f.is_zero() {
        return f.to_bits() as u64;
    }
    let sa = f.round_to_integral(rm);
    if exact && sa.status.contains(Status::INEXACT) {
        fp.flags |= FpFlags::INEXACT;
    }
    sa.value.to_bits() as u64
}

fn eval_rint(elem: FpElem, bits: u64, spec: RintSpec, fp: &mut FpConfig) -> u64 {
    if spec.2.is_none()
        && let Some(r) = try_fast_rint_bytes(
            elem.bytes(),
            bits,
            from_ap_round(spec.0),
            spec.1,
            &mut fp.flags,
        )
    {
        return r;
    }
    dispatch_fp!(elem, eval_rint_typed, bits, spec, fp)
}

fn eval_fma_typed<S: Semantics>(
    add_bits: u64,
    op1_bits: u64,
    op2_bits: u64,
    fp: &mut FpConfig,
    traits: FpTraits,
) -> u64 {
    let (a, n, m) = (
        unpack_fz::<S>(add_bits, fp),
        unpack_fz::<S>(op1_bits, fp),
        unpack_fz::<S>(op2_bits, fp),
    );
    if a.is_signaling() {
        return process_nan(add_bits, true, traits, fp);
    }
    if n.is_signaling() {
        return process_nan(op1_bits, true, traits, fp);
    }
    if m.is_signaling() {
        return process_nan(op2_bits, true, traits, fp);
    }
    if a.is_nan() {
        if (n.is_zero() && m.is_infinite()) || (n.is_infinite() && m.is_zero()) {
            fp.flags |= FpFlags::INVALID_OP;
            return traits.default_qnan;
        }
        return process_nan(add_bits, false, traits, fp);
    }
    if let Some(nan) = check_nan2(n, op1_bits, m, op2_bits, traits, fp) {
        return nan;
    }
    let sa = n.mul_add_r(m, a, to_ap_round(fp.rounding_mode));
    merge_status(&mut fp.flags, sa.status);
    if sa.value.is_nan() {
        return traits.default_qnan;
    }
    finish_ftz(sa.value, fp)
}

fn eval_fma(
    elem: FpElem,
    add_bits: u64,
    op1_bits: u64,
    op2_bits: u64,
    FmaSpec(neg_n, neg_a): FmaSpec,
    fp: &mut FpConfig,
) -> u64 {
    let sb = elem.sign_bit();
    let (a, n) = (
        add_bits ^ (u64::from(neg_a) * sb),
        op1_bits ^ (u64::from(neg_n) * sb),
    );
    try_fast_fma_bytes(
        elem.bytes(),
        n,
        op2_bits,
        a,
        fp.rounding_mode,
        &mut fp.flags,
    )
    .unwrap_or_else(|| dispatch_fp!(elem, eval_fma_typed, a, n, op2_bits, fp))
}

fn eval_minmax(elem: FpElem, a: u64, b: u64, spec: MinMaxSpec, fp: &mut FpConfig) -> u64 {
    try_fast_ieee_minmax_bytes(elem.bytes(), a, b, spec.0)
        .unwrap_or_else(|| dispatch_fp!(elem, eval_minmax_typed, a, b, spec, fp))
}

fn eval_fp_to_fixed(elem: FpElem, bits: u64, spec: CvtIntSpec, fp: &mut FpConfig) -> u64 {
    let CvtIntSpec(rm, unsigned, width, fbits) = spec;
    if fbits == 0
        && let Some(v) = try_fast_fp_bytes_to_int(
            elem.bytes(),
            bits,
            from_ap_round(rm),
            unsigned,
            width,
            &mut fp.flags,
        )
    {
        return v & width_mask(width);
    }
    dispatch_fp!(elem, eval_fp_to_fixed_typed, bits, spec, fp)
}

fn eval_minmax_typed<S: Semantics>(
    a_bits: u64,
    b_bits: u64,
    MinMaxSpec(is_max, is_num): MinMaxSpec,
    fp: &mut FpConfig,
    traits: FpTraits,
) -> u64 {
    let (mut a, mut b) = (unpack_fz::<S>(a_bits, fp), unpack_fz::<S>(b_bits, fp));
    let (mut ra, mut rb) = (a_bits, b_bits);
    if is_num {
        let a_q = a.is_nan() && !a.is_signaling();
        let b_q = b.is_nan() && !b.is_signaling();
        let rep = if is_max {
            -IeeeFloat::<S>::INFINITY
        } else {
            IeeeFloat::<S>::INFINITY
        };
        if a_q && !b_q {
            a = rep;
            ra = rep.to_bits() as u64;
        } else if !a_q && b_q {
            b = rep;
            rb = rep.to_bits() as u64;
        }
    }
    if let Some(nan) = check_nan2(a, ra, b, rb, traits, fp) {
        return nan;
    }
    let pick_a = if a.is_zero() && b.is_zero() {
        a.is_negative() ^ is_max
    } else {
        match a.partial_cmp(&b) {
            Some(Ordering::Less) => !is_max,
            Some(Ordering::Greater) => is_max,
            _ => true,
        }
    };
    (if pick_a { a } else { b }).to_bits() as u64
}

const fn width_mask(width: u32) -> u64 {
    if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    }
}

const fn sat_bound(neg: bool, unsigned: bool, width: u32) -> u64 {
    let mask = width_mask(width);
    match (unsigned, neg) {
        (true, true) => 0,
        (true, false) => mask,
        (false, true) => (1u64 << (width - 1)) & mask,
        (false, false) => ((1u64 << (width - 1)) - 1) & mask,
    }
}

fn eval_fp_to_fixed_typed<S: Semantics>(
    bits: u64,
    CvtIntSpec(rm, unsigned, width, fbits): CvtIntSpec,
    fp: &mut FpConfig,
    traits: FpTraits,
) -> u64 {
    let f = unpack_fz::<S>(bits, fp);
    if f.is_nan() {
        fp.flags |= FpFlags::INVALID_OP;
        return 0;
    }
    if f.is_infinite() {
        fp.flags |= FpFlags::INVALID_OP;
        return sat_bound(f.is_negative(), unsigned, width);
    }
    if f.is_zero() {
        return 0;
    }
    let sign = f.is_negative();
    let ss = unpack_sig_shift(f.to_bits() as u64, traits, fbits);
    if ss.shift >= 65 {
        fp.flags |= FpFlags::INVALID_OP;
        return sat_bound(sign, unsigned, width);
    }
    let (mut int_part, mut half_bit, mut sticky) = (0u128, false, false);
    if ss.shift >= 0 {
        int_part = u128::from(ss.sig) << (ss.shift as u32);
    } else {
        let rsh = (-ss.shift) as u32;
        if rsh >= 128 {
            sticky = true;
        } else {
            let s128 = u128::from(ss.sig);
            int_part = s128 >> rsh;
            half_bit = ((s128 >> (rsh - 1)) & 1) != 0;
            sticky = rsh > 1 && (s128 & ((1u128 << (rsh - 1)) - 1)) != 0;
        }
    }
    let inexact = half_bit || sticky;
    let round_up = match rm {
        Round::NearestTiesToEven => half_bit && (sticky || (int_part & 1) != 0),
        Round::NearestTiesToAway => half_bit,
        Round::TowardPositive => !sign && inexact,
        Round::TowardNegative => sign && inexact,
        Round::TowardZero => false,
    };
    let mag = int_part + u128::from(round_up);
    let limit = match (unsigned, sign) {
        (true, true) => 0u128,
        (true, false) => (1u128 << width) - 1,
        (false, true) => 1u128 << (width - 1),
        (false, false) => (1u128 << (width - 1)) - 1,
    };
    if mag > limit {
        fp.flags |= FpFlags::INVALID_OP;
        return sat_bound(sign, unsigned, width);
    }
    if inexact {
        fp.flags |= FpFlags::INEXACT;
    }
    let out = if sign {
        (mag as u64).wrapping_neg()
    } else {
        mag as u64
    };
    out & width_mask(width)
}

fn scale_pow2_neg(bits: u64, traits: FpTraits, shift: u32) -> u64 {
    let exp_mask = (1u64 << traits.exp_bits) - 1;
    let new_exp = ((bits >> traits.frac_bits) & exp_mask).wrapping_sub(u64::from(shift));
    (bits & !(exp_mask << traits.frac_bits)) | ((new_exp & exp_mask) << traits.frac_bits)
}

fn int_to_ieee_scaled<S: Semantics>(
    masked: u64,
    s128: i128,
    unsigned: bool,
    fbits: u32,
    traits: FpTraits,
    fp: &mut FpConfig,
) -> u64 {
    let rm = to_ap_round(fp.rounding_mode);
    let sa = if unsigned {
        IeeeFloat::<S>::from_u128_r(u128::from(masked), rm)
    } else {
        IeeeFloat::<S>::from_i128_r(s128, rm)
    };
    merge_status(&mut fp.flags, sa.status);
    scale_pow2_neg(sa.value.to_bits() as u64, traits, fbits)
}

fn eval_fixed_to_fp(
    elem: FpElem,
    raw: u64,
    int_width: u32,
    unsigned: bool,
    fbits: u32,
    fp: &mut FpConfig,
) -> u64 {
    let masked = raw & width_mask(int_width);
    if masked == 0 {
        return 0;
    }
    if fbits == 0
        && let Some(r) = try_fast_int_to_fp_bytes(
            elem.bytes(),
            masked,
            unsigned,
            int_width,
            fp.rounding_mode,
            &mut fp.flags,
        )
    {
        return r;
    }
    let s128 = match int_width {
        16 => i128::from(masked as i16),
        32 => i128::from(masked as i32),
        _ => i128::from(masked as i64),
    };
    match elem {
        FpElem::F64 => int_to_ieee_scaled::<DoubleS>(masked, s128, unsigned, fbits, TRAITS_F64, fp),
        FpElem::F32 => int_to_ieee_scaled::<SingleS>(masked, s128, unsigned, fbits, TRAITS_F32, fp),
        FpElem::F16 => {
            let sa_d = if unsigned {
                Double::from_u128_r(u128::from(masked), Round::TowardZero)
            } else {
                Double::from_i128_r(s128, Round::TowardZero)
            };
            let mut d_bits = scale_pow2_neg(sa_d.value.to_bits() as u64, TRAITS_F64, fbits);
            d_bits |= u64::from(sa_d.status.contains(Status::INEXACT));
            let mut loses = false;
            let rm = to_ap_round(fp.rounding_mode);
            let sa_h: rustc_apfloat::StatusAnd<Half> =
                Double::from_bits(u128::from(d_bits)).convert_r(rm, &mut loses);
            merge_status(&mut fp.flags, sa_d.status | sa_h.status);
            finish_ftz(sa_h.value, fp)
        }
    }
}

/// Evaluates ARMv8.3 `FJCVTZS Wd, Dn` returning `u64::from(w_result) | (u64::from(z_flag) << 32)`.
fn eval_fjcvtzs(bits: u64, fp: &mut FpConfig) -> u64 {
    let f = Double::from_bits(u128::from(bits));
    if f.is_denormal() && fp.daz {
        fp.flags |= FpFlags::DENORMAL;
        return 0;
    }
    if f.is_nan() || f.is_infinite() {
        fp.flags |= FpFlags::INVALID_OP;
        return 0;
    }
    if f.is_zero() {
        return u64::from(!f.is_negative()) << 32;
    }
    let sign = f.is_negative();
    let ss = unpack_sig_shift(f.to_bits() as u64, TRAITS_F64, 0);
    let lim = if sign {
        u64::from(i32::MIN.unsigned_abs())
    } else {
        u64::from(i32::MAX as u32)
    };
    let (mut mag, mut in_range, mut exact) = (0u32, false, true);
    if (0..32).contains(&ss.shift) {
        let wide = u128::from(ss.sig) << (ss.shift as u32);
        mag = wide as u32;
        in_range = wide <= u128::from(lim);
    } else if ss.shift < 0 {
        let rsh = (-ss.shift) as u32;
        if rsh >= 64 {
            in_range = true;
            exact = false;
        } else {
            let q = ss.sig >> rsh;
            mag = q as u32;
            in_range = q <= lim;
            exact = (ss.sig & ((1u64 << rsh) - 1)) == 0;
        }
    }
    if !in_range {
        fp.flags |= FpFlags::INVALID_OP;
    } else if !exact {
        fp.flags |= FpFlags::INEXACT;
    }
    let res = if sign { mag.wrapping_neg() } else { mag };
    u64::from(res) | (u64::from(in_range && exact) << 32)
}

fn rint_spec_by_code(code: u32, fp: &FpConfig) -> Option<RintSpec> {
    let d = to_ap_round(fp.rounding_mode);
    Some(match code {
        0 => RintSpec(Round::NearestTiesToEven, false, None),
        1 => RintSpec(Round::TowardPositive, false, None),
        2 => RintSpec(Round::TowardNegative, false, None),
        3 => RintSpec(Round::TowardZero, false, None),
        4 => RintSpec(Round::NearestTiesToAway, false, None),
        5 => RintSpec(d, true, None),
        6 => RintSpec(d, false, None),
        7 => RintSpec(Round::TowardZero, true, Some(32)),
        8 => RintSpec(d, true, Some(32)),
        9 => RintSpec(Round::TowardZero, true, Some(64)),
        10 => RintSpec(d, true, Some(64)),
        _ => return None,
    })
}

fn misc_op_from_neon(u: bool, op_hi: u32, opc: u32, fp: &FpConfig) -> Option<MiscOp> {
    let rint_code = match (u, op_hi, opc) {
        (false, 0, 0x18) => Some(0),
        (false, 1, 0x18) => Some(1),
        (false, 0, 0x19) => Some(2),
        (false, 1, 0x19) => Some(3),
        (true, 0, 0x18) => Some(4),
        (true, 0, 0x19) => Some(5),
        (true, 1, 0x19) => Some(6),
        (false, 0, 0x1e) => Some(7),
        (true, 0, 0x1e) => Some(8),
        (false, 0, 0x1f) => Some(9),
        (true, 0, 0x1f) => Some(10),
        _ => None,
    };
    if let Some(code) = rint_code {
        return rint_spec_by_code(code, fp).map(MiscOp::Rint);
    }
    let rm = match (op_hi, opc) {
        (0, 0x1a) => Round::NearestTiesToEven,
        (1, 0x1a) => Round::TowardPositive,
        (0, 0x1b) => Round::TowardNegative,
        (1, 0x1b) => Round::TowardZero,
        (0, 0x1c) => Round::NearestTiesToAway,
        (0, 0x1d) => return Some(MiscOp::FromInt(u)),
        _ => return None,
    };
    Some(MiscOp::ToInt(rm, u))
}

/// Dispatch one `aarch64_fp_exec(word, src1, [src2], [src3])` `CALLOTHER` user-op.
pub(crate) fn try_handle_a64_fp_userop(
    args: &[Value],
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> Result<Option<UserOpOutcome>, EmuExit> {
    if args.is_empty() {
        return Ok(None);
    }
    let word = args[0].as_u64() as u32;
    if (word & 0xffdf_ffc0) == 0xd51b_4400 {
        let op2 = (word >> 5) & 7;
        if op2 > 1 {
            return Ok(None);
        }
        ctx.fidelity
            .record("aarch64_fp_exec", ExecutionFidelity::Architectural);
        if ((word >> 21) & 1) != 0 {
            let v = if op2 == 0 {
                read_fpcr(ctx)
            } else {
                read_fpsr(ctx)
            };
            return Ok(Some(UserOpOutcome::Continue(
                (out_len != 0).then(|| Value::from_u64(v, out_len)),
            )));
        }
        let src = args.get(1).map_or(0, Value::as_u64);
        if op2 == 0 {
            write_fpcr(src, ctx);
        } else {
            write_fpsr(src, ctx);
        }
        return Ok(Some(UserOpOutcome::Continue(None)));
    }
    let fp = &mut ctx.cpu.fp;
    let out_val = match word >> 24 {
        0x1f => exec_scalar_fma(word, args, out_len, fp),
        0x1e | 0x9e => exec_scalar_1e(word, args, out_len, fp),
        0x0e | 0x2e | 0x4e | 0x5e | 0x6e | 0x7e => exec_neon_0e(word, args, out_len, fp),
        0x0f | 0x2f | 0x4f | 0x5f | 0x6f | 0x7f => exec_neon_0f(word, args, out_len, fp),
        _ => None,
    };
    let Some(result) = out_val else {
        return Ok(None);
    };
    ctx.fidelity
        .record("aarch64_fp_exec", ExecutionFidelity::Architectural);
    Ok(Some(UserOpOutcome::Continue(
        (out_len != 0).then_some(result),
    )))
}

const fn lane_count(is_scalar: bool, q_bit: bool, elem: FpElem) -> usize {
    if is_scalar {
        1
    } else {
        (if q_bit { 16 } else { 8 }) / elem.bytes()
    }
}

fn exec_scalar_fma(word: u32, args: &[Value], out_len: u8, fp: &mut FpConfig) -> Option<Value> {
    if args.len() < 4 {
        return None;
    }
    let elem = FpElem::from_ftype((word >> 22) & 3)?;
    let (o1, o0, eb) = (
        ((word >> 21) & 1) != 0,
        ((word >> 15) & 1) != 0,
        elem.bytes(),
    );
    let (a, n, m) = (
        read_lane(&args[3], 0, eb),
        read_lane(&args[1], 0, eb),
        read_lane(&args[2], 0, eb),
    );
    map1(
        out_len,
        eb,
        eval_fma(elem, a, n, m, FmaSpec(o1 ^ o0, o1), fp),
    )
}

fn exec_scalar_1e(word: u32, args: &[Value], out_len: u8, fp: &mut FpConfig) -> Option<Value> {
    if args.len() < 2 {
        return None;
    }
    let sf = (word >> 31) & 1;
    let elem = FpElem::from_ftype((word >> 22) & 3)?;
    let eb = elem.bytes();
    let s1 = read_lane(&args[1], 0, eb);
    if sf == 0 && (word & 0x0020_7c00) == 0x0020_4000 {
        let opc = (word >> 15) & 0x3f;
        let code = match opc {
            0x08..=0x0c => opc - 0x08,
            0x0e..=0x13 => opc - 0x09,
            _ => return None,
        };
        let spec = rint_spec_by_code(code, fp)?;
        return map1(out_len, eb, eval_rint(elem, s1, spec, fp));
    }
    if sf == 0 && (word & 0x0020_cc00) == 0x0020_4800 && args.len() >= 3 {
        let op = (word >> 12) & 3;
        let spec = MinMaxSpec((op & 1) == 0, (op & 2) != 0);
        return map1(
            out_len,
            eb,
            eval_minmax(elem, s1, read_lane(&args[2], 0, eb), spec, fp),
        );
    }
    let (rmode, opcode, width) = (
        (word >> 19) & 3,
        (word >> 16) & 7,
        if sf != 0 { 64 } else { 32 },
    );
    if (word & 0x0020_fc00) == 0x0020_0000 {
        if sf == 0 && elem == FpElem::F64 && rmode == 3 && opcode == 6 {
            return Some(Value::from_u64(eval_fjcvtzs(s1, fp), out_len.max(8)));
        }
        let rm = match (rmode, opcode & !1) {
            (0, 0) => Round::NearestTiesToEven,
            (1, 0) => Round::TowardPositive,
            (2, 0) => Round::TowardNegative,
            (3, 0) => Round::TowardZero,
            (0, 4) => Round::NearestTiesToAway,
            _ => return None,
        };
        let spec = CvtIntSpec(rm, (opcode & 1) != 0, width, 0);
        return Some(Value::from_u64(
            eval_fp_to_fixed(elem, s1, spec, fp),
            out_len.max(1),
        ));
    }
    if (word & 0x0020_0000) == 0 {
        let fbits = 64 - ((word >> 10) & 0x3f);
        if rmode == 3 && (opcode == 0 || opcode == 1) {
            let spec = CvtIntSpec(Round::TowardZero, opcode == 1, width, fbits);
            let v = dispatch_fp!(elem, eval_fp_to_fixed_typed, s1, spec, fp);
            return Some(Value::from_u64(v, out_len.max(1)));
        }
        if rmode == 0 && (opcode == 2 || opcode == 3) {
            let v = eval_fixed_to_fp(elem, args[1].as_u64(), width, opcode == 3, fbits, fp);
            return map1(out_len, eb, v);
        }
    }
    None
}

fn exec_neon_0e(word: u32, args: &[Value], out_len: u8, fp: &mut FpConfig) -> Option<Value> {
    if args.len() < 2 {
        return None;
    }
    let (q_bit, u_bit, is_scalar) = (
        ((word >> 30) & 1) != 0,
        ((word >> 29) & 1) != 0,
        ((word >> 28) & 1) != 0,
    );
    let is_misc_h = (word & 0x007e_0c00) == 0x0078_0800;
    if (word & 0x003e_0c00) == 0x0020_0800 || is_misc_h {
        let elem = FpElem::from_neon(is_misc_h, word);
        let op = misc_op_from_neon(u_bit, (word >> 23) & 1, (word >> 12) & 0x1f, fp)?;
        let (eb, lanes) = (elem.bytes(), lane_count(is_scalar, q_bit, elem));
        let width = (eb * 8) as u32;
        return Some(map_lanes(out_len, lanes, eb, |l| {
            let src = read_lane(&args[1], l, eb);
            match op {
                MiscOp::Rint(spec) => eval_rint(elem, src, spec, fp),
                MiscOp::ToInt(rm, u) => {
                    eval_fp_to_fixed(elem, src, CvtIntSpec(rm, u, width, 0), fp)
                }
                MiscOp::FromInt(u) => eval_fixed_to_fp(elem, src, width, u, 0, fp),
            }
        }));
    }
    if is_scalar || u_bit {
        return None;
    }
    let op_bit = ((word >> 23) & 1) != 0;
    let is_fma_h = (word & 0x0060_fc00) == 0x0040_0c00;
    if ((word & 0x0020_fc00) == 0x0020_cc00 || is_fma_h) && args.len() >= 4 {
        let elem = FpElem::from_neon(is_fma_h, word);
        let (eb, lanes) = (elem.bytes(), lane_count(false, q_bit, elem));
        let spec = FmaSpec(op_bit, false);
        return Some(map_lanes(out_len, lanes, eb, |l| {
            let (a, n) = (read_lane(&args[1], l, eb), read_lane(&args[2], l, eb));
            eval_fma(elem, a, n, read_lane(&args[3], l, eb), spec, fp)
        }));
    }
    let is_mm_h = (word & 0x0060_0c00) == 0x0040_0400;
    if ((word & 0x0020_0c00) == 0x0020_0400 || is_mm_h) && args.len() >= 3 {
        let is_num = match (is_mm_h, (word >> 11) & 0x1f) {
            (false, 0x1e) | (true, 0x06) => false,
            (false, 0x18) | (true, 0x00) => true,
            _ => return None,
        };
        let elem = FpElem::from_neon(is_mm_h, word);
        let (eb, lanes) = (elem.bytes(), lane_count(false, q_bit, elem));
        let spec = MinMaxSpec(!op_bit, is_num);
        return Some(map_lanes(out_len, lanes, eb, |l| {
            eval_minmax(
                elem,
                read_lane(&args[1], l, eb),
                read_lane(&args[2], l, eb),
                spec,
                fp,
            )
        }));
    }
    None
}

fn exec_neon_0f(word: u32, args: &[Value], out_len: u8, fp: &mut FpConfig) -> Option<Value> {
    let (q_bit, u_bit, is_scalar) = (
        ((word >> 30) & 1) != 0,
        ((word >> 29) & 1) != 0,
        ((word >> 28) & 1) != 0,
    );
    if !u_bit && (word & 0x0000_b400) == 0x0000_1000 && args.len() >= 4 {
        let sz = (word >> 22) & 3;
        let elem = match sz {
            0 => FpElem::F16,
            2 => FpElem::F32,
            3 => FpElem::F64,
            _ => return None,
        };
        let (h, l, m) = ((word >> 11) & 1, (word >> 21) & 1, (word >> 20) & 1);
        let idx = match sz {
            0 => ((h << 2) | (l << 1) | m) as usize,
            2 => ((h << 1) | l) as usize,
            _ => h as usize,
        };
        let (eb, lanes) = (elem.bytes(), lane_count(is_scalar, q_bit, elem));
        let (rhs, spec) = (
            read_lane(&args[3], idx, eb),
            FmaSpec(((word >> 14) & 1) != 0, false),
        );
        return Some(map_lanes(out_len, lanes, eb, |i| {
            eval_fma(
                elem,
                read_lane(&args[1], i, eb),
                read_lane(&args[2], i, eb),
                rhs,
                spec,
                fp,
            )
        }));
    }
    let opc6 = (word >> 10) & 0x3f;
    if (word & 0x0080_0000) == 0 && (opc6 == 0x39 || opc6 == 0x3f) && args.len() >= 2 {
        let immh = (word >> 19) & 0xf;
        let elem = if (immh & 8) != 0 {
            FpElem::F64
        } else if (immh & 4) != 0 {
            FpElem::F32
        } else if (immh & 2) != 0 {
            FpElem::F16
        } else {
            return None;
        };
        let (eb, lanes) = (elem.bytes(), lane_count(is_scalar, q_bit, elem));
        let (fbits, width) = (
            (eb as u32 * 16) - ((immh << 3) | ((word >> 16) & 7)),
            (eb * 8) as u32,
        );
        return Some(map_lanes(out_len, lanes, eb, |i| {
            let src = read_lane(&args[1], i, eb);
            if opc6 == 0x39 {
                eval_fixed_to_fp(elem, src, width, u_bit, fbits, fp)
            } else {
                let spec = CvtIntSpec(Round::TowardZero, u_bit, width, fbits);
                dispatch_fp!(elem, eval_fp_to_fixed_typed, src, spec, fp)
            }
        }));
    }
    None
}

fn eval_mulx_or_step<S: Semantics>(
    name: &str,
    a_bits: u64,
    b_bits: u64,
    fp: &mut FpConfig,
    traits: FpTraits,
) -> u64 {
    let (a, b) = (unpack_fz::<S>(a_bits, fp), unpack_fz::<S>(b_bits, fp));
    if let Some(nan) = check_nan2(a, a_bits, b, b_bits, traits, fp) {
        return nan;
    }
    let rm = to_ap_round(fp.rounding_mode);
    let zero_inf = (a.is_zero() && b.is_infinite()) || (a.is_infinite() && b.is_zero());
    if name == "NEON_fmulx" {
        if zero_inf {
            let v = if a.is_negative() == b.is_negative() {
                2
            } else {
                -2
            };
            return IeeeFloat::<S>::from_i128_r(v, rm).value.to_bits() as u64;
        }
        let sa = a.mul_r(b, rm);
        merge_status(&mut fp.flags, sa.status);
        return finish_ftz(sa.value, fp);
    }
    let is_rsqrt = name == "NEON_frsqrts";
    let two = IeeeFloat::<S>::from_i128_r(2, rm).value;
    let k = IeeeFloat::<S>::from_i128_r(if is_rsqrt { 3 } else { 2 }, rm).value;
    if zero_inf {
        let out = if is_rsqrt {
            k.div_r(two, rm).value
        } else {
            two
        };
        return out.to_bits() as u64;
    }
    let sa = (-a).mul_add_r(b, k, rm);
    merge_status(&mut fp.flags, sa.status);
    if is_rsqrt {
        let d = sa.value.div_r(two, rm);
        merge_status(&mut fp.flags, d.status);
        finish_ftz(d.value, fp)
    } else {
        finish_ftz(sa.value, fp)
    }
}

fn fp_to_f64<S: Semantics>(bits: u64, fp: &mut FpConfig, traits: FpTraits) -> Result<f64, u64>
where
    IeeeFloat<S>: FloatConvert<Double>,
{
    let v = IeeeFloat::<S>::from_bits(u128::from(bits));
    if v.is_nan() {
        return Err(process_nan(bits, v.is_signaling(), traits, fp));
    }
    let mut loses = false;
    let d: Double = v.convert_r(Round::NearestTiesToEven, &mut loses).value;
    Ok(f64::from_bits(d.to_bits() as u64))
}

fn eval_recpe_or_recpx(name: &str, elem: FpElem, bits: u64, fp: &mut FpConfig) -> u64 {
    let traits = elem.traits();
    let d_val = match dispatch_fp!(elem, fp_to_f64, bits, fp) {
        Ok(v) => v,
        Err(nan) => return nan,
    };
    if name == "NEON_frecpx" {
        let mask = (1u64 << traits.exp_bits) - 1;
        let exp = (bits >> traits.frac_bits) & mask;
        let nexp = if exp == 0 {
            mask - 1
        } else if exp == mask {
            0
        } else {
            (!exp) & mask
        };
        return (bits & elem.sign_bit()) | (nexp << traits.frac_bits);
    }
    let out_f64 = if d_val == 0.0 {
        fp.flags |= FpFlags::DIV_BY_ZERO;
        f64::INFINITY.copysign(d_val)
    } else if name == "NEON_frsqrte" {
        if d_val < 0.0 {
            fp.flags |= FpFlags::INVALID_OP;
            return traits.default_qnan;
        }
        1.0 / d_val.sqrt()
    } else {
        1.0 / d_val
    };
    match elem {
        FpElem::F16 => {
            let mut loses = false;
            let h: Half = Double::from_bits(u128::from(out_f64.to_bits()))
                .convert_r(Round::NearestTiesToEven, &mut loses)
                .value;
            h.to_bits() as u64
        }
        FpElem::F32 => u64::from((out_f64 as f32).to_bits()),
        FpElem::F64 => out_f64.to_bits(),
    }
}

/// Dispatch companion `AARCH64.sla` `NEON_f*` pairwise/reduction/mulx/reciprocal `CALLOTHER`s.
pub(crate) fn try_handle_neon_fp_userop(
    name: &str,
    args: &[Value],
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> Result<Option<UserOpOutcome>, EmuExit> {
    if args.is_empty() {
        return Ok(None);
    }
    let total = usize::from(out_len).min(16);
    let eb_idx = match name {
        "NEON_fminp" | "NEON_fmaxp" | "NEON_fminnmp" | "NEON_fmaxnmp" if args.len() >= 2 => {
            if args.len() == 2 { 1 } else { 2 }
        }
        "NEON_fmulx" | "NEON_frecps" | "NEON_frsqrts" if args.len() >= 2 => 2,
        "NEON_fminv" | "NEON_fmaxv" | "NEON_fminnmv" | "NEON_fmaxnmv" | "NEON_frecpe"
        | "NEON_frsqrte" | "NEON_frecpx" => 1,
        _ => return Ok(None),
    };
    let eb = args
        .get(eb_idx)
        .map_or(total.min(8), |v| v.as_u64() as usize)
        .clamp(2, 8);
    let Some(elem) = FpElem::from_bytes(eb) else {
        return Ok(None);
    };
    let fp = &mut ctx.cpu.fp;
    let spec = MinMaxSpec(name.contains("max"), name.contains("nm"));
    let mut fid = ExecutionFidelity::Architectural;
    let val = match name {
        "NEON_fminp" | "NEON_fmaxp" | "NEON_fminnmp" | "NEON_fmaxnmp" if args.len() == 2 => {
            let (a, b) = (read_lane(&args[0], 0, eb), read_lane(&args[0], 1, eb));
            Value::from_u64(eval_minmax(elem, a, b, spec, fp), out_len)
        }
        "NEON_fminp" | "NEON_fmaxp" | "NEON_fminnmp" | "NEON_fmaxnmp" => {
            let half = (total / eb).max(1) / 2;
            map_lanes(out_len, half * 2, eb, |i| {
                let (src, p) = if i < half {
                    (&args[0], i)
                } else {
                    (&args[1], i - half)
                };
                eval_minmax(
                    elem,
                    read_lane(src, p * 2, eb),
                    read_lane(src, p * 2 + 1, eb),
                    spec,
                    fp,
                )
            })
        }
        "NEON_fminv" | "NEON_fmaxv" | "NEON_fminnmv" | "NEON_fmaxnmv" => {
            let mut acc = read_lane(&args[0], 0, eb);
            for l in 1..(args[0].len() / eb).max(1) {
                acc = eval_minmax(elem, acc, read_lane(&args[0], l, eb), spec, fp);
            }
            Value::from_u64(acc, out_len)
        }
        "NEON_fmulx" | "NEON_frecps" | "NEON_frsqrts" => {
            map_lanes(out_len, (total / eb).max(1), eb, |l| {
                let (a, b) = (read_lane(&args[0], l, eb), read_lane(&args[1], l, eb));
                dispatch_fp!(elem, eval_mulx_or_step, name, a, b, fp)
            })
        }
        _ => {
            fid = ExecutionFidelity::Behavioral;
            map_lanes(out_len, (total / eb).max(1), eb, |l| {
                eval_recpe_or_recpx(name, elem, read_lane(&args[0], l, eb), fp)
            })
        }
    };
    ctx.fidelity.record(name, fid);
    Ok(Some(UserOpOutcome::Continue(Some(val))))
}
