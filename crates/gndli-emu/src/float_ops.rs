//! IEEE-754 floating-point P-Code evaluation (`f16`/`f32`/`f64`/`f80`/`f128`).
//!
//! - When [`FpConfig::strict_softfloat`] is `true`, operations run through `rustc_apfloat`
//!   (and an exact integer-radicand, correctly-rounded `sqrt` helper) honoring rounding mode,
//!   DAZ, FTZ, default-NaN canonicalization, and sticky exception flags
//!   ([`ExecutionFidelity::Architectural`]).
//! - When [`FpConfig::strict_softfloat`] is `false`, `f32` and `f64` operations use native
//!   host IEEE-754 instructions with default rounding ([`ExecutionFidelity::Behavioral`]).
//!
//! Note on [`PcodeOp::FloatRound`]: Ghidra SLEIGH specs (e.g. x86 `CVTSD2SI`/`FRNDINT`)
//! emit `round()` which rounds to an integral floating-point value using the active
//! rounding mode (`NearestTiesToEven` by default, or `NearestTiesToAway` for C99 `round()`).

use core::cmp::Ordering;

use gndli_sleigh::{ExecutionFidelity, PcodeOp};
use rustc_apfloat::ieee::{
    Double, DoubleS, Half, HalfS, IeeeFloat, Quad, QuadS, Semantics, Single, SingleS,
    X87DoubleExtended, X87DoubleExtendedS as X87S,
};
use rustc_apfloat::{Category, Float, FloatConvert, Round, Status};

use crate::error::EmuError;
use crate::state::{FpConfig, FpFlags, RoundingMode};
use crate::value::Value;

/// Result of evaluating a floating-point P-Code operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FloatEvalResult {
    /// Computed output value (1-byte boolean for comparisons/NaN, float or signed int otherwise).
    pub value: Value,
    /// Honest execution fidelity tag (`Architectural` for strict softfloat, `Behavioral` for fast host).
    pub fidelity: ExecutionFidelity,
}

/// Evaluate any `Float*` [`PcodeOp`] on `inputs`, writing sticky flags into `cfg.flags`.
pub fn eval_float_op(
    op: PcodeOp,
    inputs: &[Value],
    out_size: u8,
    cfg: &mut FpConfig,
) -> Result<FloatEvalResult, EmuError> {
    if !cfg.strict_softfloat
        && !cfg.ftz
        && !cfg.daz
        && !cfg.default_nan
        && let Some(val) = try_eval_fast_native(op, inputs, out_size, cfg.rounding_mode)
    {
        return Ok(FloatEvalResult {
            value: val,
            fidelity: ExecutionFidelity::Behavioral,
        });
    }
    let val = eval_strict(op, inputs, out_size, cfg)?;
    Ok(FloatEvalResult {
        value: val,
        fidelity: ExecutionFidelity::Architectural,
    })
}

const fn to_ap_round(mode: RoundingMode) -> Round {
    match mode {
        RoundingMode::NearestTiesToEven => Round::NearestTiesToEven,
        RoundingMode::TowardPositive => Round::TowardPositive,
        RoundingMode::TowardNegative => Round::TowardNegative,
        RoundingMode::TowardZero => Round::TowardZero,
        RoundingMode::NearestTiesToAway => Round::NearestTiesToAway,
    }
}

fn merge_status(flags: &mut FpFlags, status: Status) {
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

fn check_arity(op: PcodeOp, inputs: &[Value], expected: usize) -> Result<(), EmuError> {
    if inputs.len() < expected {
        return Err(EmuError::UnsupportedFloatOp(format!(
            "{op:?} requires {expected} input(s), got {}",
            inputs.len()
        )));
    }
    Ok(())
}

fn apply_daz<S: Semantics>(val: IeeeFloat<S>, cfg: &mut FpConfig) -> IeeeFloat<S> {
    if val.is_denormal() {
        cfg.flags |= FpFlags::DENORMAL;
        if cfg.daz {
            return if val.is_negative() {
                -IeeeFloat::<S>::ZERO
            } else {
                IeeeFloat::<S>::ZERO
            };
        }
    }
    val
}

fn apply_post<S: Semantics>(val: IeeeFloat<S>, cfg: &mut FpConfig) -> IeeeFloat<S> {
    if val.is_nan() && cfg.default_nan {
        return IeeeFloat::<S>::qnan(None);
    }
    if val.is_denormal() && cfg.ftz {
        cfg.flags |= FpFlags::UNDERFLOW | FpFlags::INEXACT;
        return if val.is_negative() {
            -IeeeFloat::<S>::ZERO
        } else {
            IeeeFloat::<S>::ZERO
        };
    }
    val
}

fn eval_strict(
    op: PcodeOp,
    inputs: &[Value],
    out_size: u8,
    cfg: &mut FpConfig,
) -> Result<Value, EmuError> {
    match op {
        PcodeOp::FloatInt2Float => {
            check_arity(op, inputs, 1)?;
            eval_int2float(&inputs[0], out_size, cfg)
        }
        PcodeOp::FloatFloat2Float => {
            check_arity(op, inputs, 1)?;
            eval_float2float(&inputs[0], out_size, cfg)
        }
        PcodeOp::FloatTrunc => {
            check_arity(op, inputs, 1)?;
            eval_trunc(&inputs[0], out_size, cfg)
        }
        PcodeOp::FloatNaN
        | PcodeOp::FloatNeg
        | PcodeOp::FloatAbs
        | PcodeOp::FloatSqrt
        | PcodeOp::FloatCeil
        | PcodeOp::FloatFloor
        | PcodeOp::FloatRound => {
            check_arity(op, inputs, 1)?;
            match inputs[0].len() {
                2 => eval_unary::<HalfS>(op, inputs[0].as_u128(), 2, out_size, cfg),
                4 => eval_unary::<SingleS>(op, inputs[0].as_u128(), 4, out_size, cfg),
                8 => eval_unary::<DoubleS>(op, inputs[0].as_u128(), 8, out_size, cfg),
                10 => eval_unary::<X87S>(op, inputs[0].as_u128(), 10, out_size, cfg),
                16 => eval_unary::<QuadS>(op, inputs[0].as_u128(), 16, out_size, cfg),
                w => Err(EmuError::UnsupportedFloatOp(format!(
                    "unsupported float width {w} for {op:?}"
                ))),
            }
        }
        PcodeOp::FloatEqual
        | PcodeOp::FloatNotEqual
        | PcodeOp::FloatLess
        | PcodeOp::FloatLessEqual
        | PcodeOp::FloatAdd
        | PcodeOp::FloatSub
        | PcodeOp::FloatMult
        | PcodeOp::FloatDiv => {
            check_arity(op, inputs, 2)?;
            match inputs[0].len() {
                2 => eval_binary::<HalfS>(
                    op,
                    inputs[0].as_u128(),
                    inputs[1].as_u128(),
                    2,
                    out_size,
                    cfg,
                ),
                4 => eval_binary::<SingleS>(
                    op,
                    inputs[0].as_u128(),
                    inputs[1].as_u128(),
                    4,
                    out_size,
                    cfg,
                ),
                8 => eval_binary::<DoubleS>(
                    op,
                    inputs[0].as_u128(),
                    inputs[1].as_u128(),
                    8,
                    out_size,
                    cfg,
                ),
                10 => eval_binary::<X87S>(
                    op,
                    inputs[0].as_u128(),
                    inputs[1].as_u128(),
                    10,
                    out_size,
                    cfg,
                ),
                16 => eval_binary::<QuadS>(
                    op,
                    inputs[0].as_u128(),
                    inputs[1].as_u128(),
                    16,
                    out_size,
                    cfg,
                ),
                w => Err(EmuError::UnsupportedFloatOp(format!(
                    "unsupported float width {w} for {op:?}"
                ))),
            }
        }
        other => Err(EmuError::UnsupportedFloatOp(format!(
            "{other:?} is not a floating-point opcode"
        ))),
    }
}

fn eval_unary<S: Semantics>(
    op: PcodeOp,
    raw: u128,
    width: u8,
    out_size: u8,
    cfg: &mut FpConfig,
) -> Result<Value, EmuError> {
    let f = IeeeFloat::<S>::from_bits(raw);
    if op == PcodeOp::FloatNaN {
        return Ok(Value::from_bool(f.is_nan(), out_size));
    }
    if op == PcodeOp::FloatNeg {
        // IEEE-754 negate flips sign bit without altering NaN payload or flags.
        return Ok(Value::from_u128((-f).to_bits(), width));
    }
    if op == PcodeOp::FloatAbs {
        return Ok(Value::from_u128(f.abs().to_bits(), width));
    }
    let a = apply_daz(f, cfg);
    let rm = to_ap_round(cfg.rounding_mode);
    let res = match op {
        PcodeOp::FloatCeil => {
            let sa = a.round_to_integral(Round::TowardPositive);
            merge_status(&mut cfg.flags, sa.status);
            apply_post(sa.value, cfg)
        }
        PcodeOp::FloatFloor => {
            let sa = a.round_to_integral(Round::TowardNegative);
            merge_status(&mut cfg.flags, sa.status);
            apply_post(sa.value, cfg)
        }
        PcodeOp::FloatRound => {
            let sa = a.round_to_integral(rm);
            merge_status(&mut cfg.flags, sa.status);
            apply_post(sa.value, cfg)
        }
        PcodeOp::FloatSqrt => {
            let (val, st) = soft_sqrt(a, rm);
            merge_status(&mut cfg.flags, st);
            apply_post(val, cfg)
        }
        other => {
            return Err(EmuError::UnsupportedFloatOp(format!(
                "unexpected unary float op {other:?}"
            )));
        }
    };
    Ok(Value::from_u128(res.to_bits(), out_size))
}

fn eval_binary<S: Semantics>(
    op: PcodeOp,
    lhs_raw: u128,
    rhs_raw: u128,
    _width: u8,
    out_size: u8,
    cfg: &mut FpConfig,
) -> Result<Value, EmuError> {
    let a = apply_daz(IeeeFloat::<S>::from_bits(lhs_raw), cfg);
    let b = apply_daz(IeeeFloat::<S>::from_bits(rhs_raw), cfg);
    match op {
        PcodeOp::FloatEqual => {
            if a.is_signaling() || b.is_signaling() {
                cfg.flags |= FpFlags::INVALID_OP;
            }
            return Ok(Value::from_bool(
                a.partial_cmp(&b) == Some(Ordering::Equal),
                out_size,
            ));
        }
        PcodeOp::FloatNotEqual => {
            if a.is_signaling() || b.is_signaling() {
                cfg.flags |= FpFlags::INVALID_OP;
            }
            return Ok(Value::from_bool(
                a.partial_cmp(&b) != Some(Ordering::Equal),
                out_size,
            ));
        }
        PcodeOp::FloatLess => {
            if a.is_nan() || b.is_nan() {
                cfg.flags |= FpFlags::INVALID_OP;
            }
            return Ok(Value::from_bool(
                a.partial_cmp(&b) == Some(Ordering::Less),
                out_size,
            ));
        }
        PcodeOp::FloatLessEqual => {
            if a.is_nan() || b.is_nan() {
                cfg.flags |= FpFlags::INVALID_OP;
            }
            let ok = matches!(a.partial_cmp(&b), Some(Ordering::Less | Ordering::Equal));
            return Ok(Value::from_bool(ok, out_size));
        }
        _ => {}
    }
    let rm = to_ap_round(cfg.rounding_mode);
    let sa = match op {
        PcodeOp::FloatAdd => a.add_r(b, rm),
        PcodeOp::FloatSub => a.sub_r(b, rm),
        PcodeOp::FloatMult => a.mul_r(b, rm),
        PcodeOp::FloatDiv => a.div_r(b, rm),
        other => {
            return Err(EmuError::UnsupportedFloatOp(format!(
                "unexpected binary float op {other:?}"
            )));
        }
    };
    merge_status(&mut cfg.flags, sa.status);
    let res = apply_post(sa.value, cfg);
    Ok(Value::from_u128(res.to_bits(), out_size))
}

fn eval_int2float(src: &Value, out_size: u8, cfg: &mut FpConfig) -> Result<Value, EmuError> {
    if src.len() > 16 {
        return Err(EmuError::UnsupportedFloatOp(format!(
            "FloatInt2Float input width {} exceeds 16 bytes",
            src.len()
        )));
    }
    let signed = src.as_i128_signed();
    let rm = to_ap_round(cfg.rounding_mode);
    let bits = match out_size {
        2 => {
            let sa = Half::from_i128_r(signed, rm);
            merge_status(&mut cfg.flags, sa.status);
            apply_post(sa.value, cfg).to_bits()
        }
        4 => {
            let sa = Single::from_i128_r(signed, rm);
            merge_status(&mut cfg.flags, sa.status);
            apply_post(sa.value, cfg).to_bits()
        }
        8 => {
            let sa = Double::from_i128_r(signed, rm);
            merge_status(&mut cfg.flags, sa.status);
            apply_post(sa.value, cfg).to_bits()
        }
        10 => {
            let sa = X87DoubleExtended::from_i128_r(signed, rm);
            merge_status(&mut cfg.flags, sa.status);
            apply_post(sa.value, cfg).to_bits()
        }
        16 => {
            let sa = Quad::from_i128_r(signed, rm);
            merge_status(&mut cfg.flags, sa.status);
            apply_post(sa.value, cfg).to_bits()
        }
        w => {
            return Err(EmuError::UnsupportedFloatOp(format!(
                "unsupported FloatInt2Float output width {w}"
            )));
        }
    };
    Ok(Value::from_u128(bits, out_size))
}

fn convert_pair<Src: Semantics, Dst: Semantics>(raw: u128, cfg: &mut FpConfig) -> u128
where
    IeeeFloat<Src>: FloatConvert<IeeeFloat<Dst>>,
{
    let src = apply_daz(IeeeFloat::<Src>::from_bits(raw), cfg);
    let rm = to_ap_round(cfg.rounding_mode);
    let mut loses_info = false;
    let sa: rustc_apfloat::StatusAnd<IeeeFloat<Dst>> = src.convert_r(rm, &mut loses_info);
    merge_status(&mut cfg.flags, sa.status);
    apply_post(sa.value, cfg).to_bits()
}

fn eval_float2float(src: &Value, out_size: u8, cfg: &mut FpConfig) -> Result<Value, EmuError> {
    let raw = src.as_u128();
    let bits = match (src.len(), out_size) {
        (2, 2) => convert_pair::<HalfS, HalfS>(raw, cfg),
        (2, 4) => convert_pair::<HalfS, SingleS>(raw, cfg),
        (2, 8) => convert_pair::<HalfS, DoubleS>(raw, cfg),
        (2, 10) => convert_pair::<HalfS, X87S>(raw, cfg),
        (2, 16) => convert_pair::<HalfS, QuadS>(raw, cfg),
        (4, 2) => convert_pair::<SingleS, HalfS>(raw, cfg),
        (4, 4) => convert_pair::<SingleS, SingleS>(raw, cfg),
        (4, 8) => convert_pair::<SingleS, DoubleS>(raw, cfg),
        (4, 10) => convert_pair::<SingleS, X87S>(raw, cfg),
        (4, 16) => convert_pair::<SingleS, QuadS>(raw, cfg),
        (8, 2) => convert_pair::<DoubleS, HalfS>(raw, cfg),
        (8, 4) => convert_pair::<DoubleS, SingleS>(raw, cfg),
        (8, 8) => convert_pair::<DoubleS, DoubleS>(raw, cfg),
        (8, 10) => convert_pair::<DoubleS, X87S>(raw, cfg),
        (8, 16) => convert_pair::<DoubleS, QuadS>(raw, cfg),
        (10, 2) => convert_pair::<X87S, HalfS>(raw, cfg),
        (10, 4) => convert_pair::<X87S, SingleS>(raw, cfg),
        (10, 8) => convert_pair::<X87S, DoubleS>(raw, cfg),
        (10, 10) => convert_pair::<X87S, X87S>(raw, cfg),
        (10, 16) => convert_pair::<X87S, QuadS>(raw, cfg),
        (16, 2) => convert_pair::<QuadS, HalfS>(raw, cfg),
        (16, 4) => convert_pair::<QuadS, SingleS>(raw, cfg),
        (16, 8) => convert_pair::<QuadS, DoubleS>(raw, cfg),
        (16, 10) => convert_pair::<QuadS, X87S>(raw, cfg),
        (16, 16) => convert_pair::<QuadS, QuadS>(raw, cfg),
        (a, b) => {
            return Err(EmuError::UnsupportedFloatOp(format!(
                "unsupported FloatFloat2Float {a} -> {b} bytes"
            )));
        }
    };
    Ok(Value::from_u128(bits, out_size))
}

fn trunc_typed<S: Semantics>(raw: u128, out_size: u8, cfg: &mut FpConfig) -> Value {
    let f = apply_daz(IeeeFloat::<S>::from_bits(raw), cfg);
    let width_bits = usize::from(out_size) * 8;
    let mut is_exact = false;
    let sa = f.to_i128_r(width_bits, Round::TowardZero, &mut is_exact);
    merge_status(&mut cfg.flags, sa.status);
    Value::from_i128(sa.value, out_size)
}

fn eval_trunc(src: &Value, out_size: u8, cfg: &mut FpConfig) -> Result<Value, EmuError> {
    if out_size == 0 || out_size > 16 {
        return Err(EmuError::UnsupportedFloatOp(format!(
            "FloatTrunc output width {out_size} exceeds 16 bytes"
        )));
    }
    let val = match src.len() {
        2 => trunc_typed::<HalfS>(src.as_u128(), out_size, cfg),
        4 => trunc_typed::<SingleS>(src.as_u128(), out_size, cfg),
        8 => trunc_typed::<DoubleS>(src.as_u128(), out_size, cfg),
        10 => trunc_typed::<X87S>(src.as_u128(), out_size, cfg),
        16 => trunc_typed::<QuadS>(src.as_u128(), out_size, cfg),
        w => {
            return Err(EmuError::UnsupportedFloatOp(format!(
                "unsupported FloatTrunc input width {w}"
            )));
        }
    };
    Ok(val)
}

/// Correctly-rounded IEEE-754 square root using integer digit-by-digit / binary extraction
/// over the exact significand (with guard/sticky bit rounding).
fn soft_sqrt<S: Semantics>(x: IeeeFloat<S>, rm: Round) -> (IeeeFloat<S>, Status) {
    match x.category() {
        Category::NaN => {
            let st = if x.is_signaling() {
                Status::INVALID_OP
            } else {
                Status::OK
            };
            (IeeeFloat::<S>::qnan(None), st)
        }
        Category::Zero => (x, Status::OK),
        Category::Infinity => {
            if x.is_negative() {
                (IeeeFloat::<S>::qnan(None), Status::INVALID_OP)
            } else {
                (x, Status::OK)
            }
        }
        Category::Normal => {
            if x.is_negative() {
                return (IeeeFloat::<S>::qnan(None), Status::INVALID_OP);
            }
            // Fast & exact path for f16/f32/f64 using `rustc_apfloat` semantics:
            // extract unbiased exponent and normalized significand via `ilogb` and integer isqrt.
            let exp_bits = S::EXP_BITS;
            let prec = S::PRECISION;
            let has_explicit_int = S::BITS == 80;
            let frac_bits = prec - 1;
            let bias = (1i32 << (exp_bits - 1)) - 1;
            let raw = x.to_bits();
            let raw_exp = ((raw >> (S::BITS - 1 - exp_bits)) & ((1u128 << exp_bits) - 1)) as i32;
            let frac_mask = (1u128 << frac_bits) - 1;
            let mut sig = raw & frac_mask;
            let mut exp = if raw_exp == 0 {
                // Subnormal: normalize so bit `prec - 1` is set.
                if has_explicit_int {
                    sig |= ((raw >> frac_bits) & 1) << frac_bits;
                }
                let mut e = 1 - bias;
                let target_bit = 1u128 << (prec - 1);
                while sig != 0 && (sig & target_bit) == 0 {
                    sig <<= 1;
                    e -= 1;
                }
                e
            } else {
                if !has_explicit_int {
                    sig |= 1u128 << frac_bits;
                } else {
                    sig |= ((raw >> frac_bits) & 1) << frac_bits;
                }
                raw_exp - bias
            };

            // Make exponent even: value = sig * 2^(exp - (prec - 1)).
            let extra_shift = if (exp & 1) != 0 {
                exp -= 1;
                1usize
            } else {
                0usize
            };
            let res_exp = exp / 2;

            // We want `prec + 1` bits of root (prec significand bits + 1 round bit) plus sticky bit.
            // Radicand = sig * 2^(extra_shift + prec + 1) has up to `2 * prec + 2` bits.
            // Compute via 256-bit (four u64 limbs) exact binary isqrt so even f128 (prec=113, 228 bits) fits!
            let shift_rad = extra_shift + prec + 1;
            let radicand = U256::from_u128(sig).shl(shift_rad as u32);
            let (root_256, rem_256) = radicand.isqrt();
            let root = root_256.to_u128();
            let sticky = !rem_256.is_zero();

            // `root` has `prec + 1` bits: bit 0 is the round bit (half-ULP).
            let mut q = root >> 1;
            let round_bit = (root & 1) != 0;
            let inexact = round_bit || sticky;
            let round_up = match rm {
                Round::NearestTiesToEven => round_bit && (sticky || (q & 1) != 0),
                Round::NearestTiesToAway => round_bit,
                Round::TowardPositive => inexact,
                Round::TowardNegative | Round::TowardZero => false,
            };
            let mut final_exp = res_exp;
            if round_up {
                q += 1;
                if q == (1u128 << prec) {
                    q >>= 1;
                    final_exp += 1;
                }
            }
            let biased = (final_exp + bias) as u128;
            let out_bits = if has_explicit_int {
                (biased << (S::BITS - 1 - exp_bits)) | (q & ((1u128 << prec) - 1))
            } else {
                (biased << frac_bits) | (q & frac_mask)
            };
            let status = if inexact { Status::INEXACT } else { Status::OK };
            (IeeeFloat::<S>::from_bits(out_bits), status)
        }
    }
}

/// Minimal 256-bit unsigned integer used solely for exact IEEE-754 `sqrt` up to `binary128`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct U256([u64; 4]);

impl U256 {
    const ZERO: Self = Self([0; 4]);

    const fn from_u128(v: u128) -> Self {
        Self([v as u64, (v >> 64) as u64, 0, 0])
    }

    const fn is_zero(self) -> bool {
        self.0[0] == 0 && self.0[1] == 0 && self.0[2] == 0 && self.0[3] == 0
    }

    const fn to_u128(self) -> u128 {
        (self.0[0] as u128) | ((self.0[1] as u128) << 64)
    }

    fn shl(self, bits: u32) -> Self {
        if bits >= 256 {
            return Self::ZERO;
        }
        let w = (bits / 64) as usize;
        let b = bits % 64;
        let mut out = [0u64; 4];
        for i in w..4 {
            out[i] = self.0[i - w] << b;
            if b > 0 && i > w {
                out[i] |= self.0[i - w - 1] >> (64 - b);
            }
        }
        Self(out)
    }

    fn shr(self, bits: u32) -> Self {
        if bits >= 256 {
            return Self::ZERO;
        }
        let w = (bits / 64) as usize;
        let b = bits % 64;
        let mut out = [0u64; 4];
        for i in 0..(4 - w) {
            out[i] = self.0[i + w] >> b;
            if b > 0 && i + w + 1 < 4 {
                out[i] |= self.0[i + w + 1] << (64 - b);
            }
        }
        Self(out)
    }

    fn cmp_val(self, other: Self) -> Ordering {
        for i in (0..4).rev() {
            match self.0[i].cmp(&other.0[i]) {
                Ordering::Equal => {}
                ord => return ord,
            }
        }
        Ordering::Equal
    }

    fn add(self, other: Self) -> Self {
        let mut out = [0u64; 4];
        let mut carry = 0u128;
        for i in 0..4 {
            let s = u128::from(self.0[i]) + u128::from(other.0[i]) + carry;
            out[i] = s as u64;
            carry = s >> 64;
        }
        Self(out)
    }

    fn sub(self, other: Self) -> Self {
        let mut out = [0u64; 4];
        let mut borrow = 0u64;
        for i in 0..4 {
            let (d1, b1) = self.0[i].overflowing_sub(other.0[i]);
            let (d2, b2) = d1.overflowing_sub(borrow);
            out[i] = d2;
            borrow = u64::from(b1 || b2);
        }
        Self(out)
    }

    fn isqrt(self) -> (Self, Self) {
        let mut rem = self;
        let mut res = Self::ZERO;
        let mut bit = Self::from_u128(1).shl(254);
        while bit.cmp_val(rem) == Ordering::Greater {
            bit = bit.shr(2);
        }
        while !bit.is_zero() {
            let trial = res.add(bit);
            if rem.cmp_val(trial) != Ordering::Less {
                rem = rem.sub(trial);
                res = res.shr(1).add(bit);
            } else {
                res = res.shr(1);
            }
            bit = bit.shr(2);
        }
        (res, rem)
    }
}

fn try_eval_fast_native(
    op: PcodeOp,
    inputs: &[Value],
    out_size: u8,
    rm: RoundingMode,
) -> Option<Value> {
    if rm != RoundingMode::NearestTiesToEven {
        return None;
    }
    let w = inputs.first()?.len();
    match (op, w, out_size) {
        (PcodeOp::FloatAdd, 4, 4) if inputs.len() >= 2 => {
            let a = f32::from_bits(inputs[0].as_u64() as u32);
            let b = f32::from_bits(inputs[1].as_u64() as u32);
            Some(Value::from_u64(u64::from((a + b).to_bits()), 4))
        }
        (PcodeOp::FloatSub, 4, 4) if inputs.len() >= 2 => {
            let a = f32::from_bits(inputs[0].as_u64() as u32);
            let b = f32::from_bits(inputs[1].as_u64() as u32);
            Some(Value::from_u64(u64::from((a - b).to_bits()), 4))
        }
        (PcodeOp::FloatMult, 4, 4) if inputs.len() >= 2 => {
            let a = f32::from_bits(inputs[0].as_u64() as u32);
            let b = f32::from_bits(inputs[1].as_u64() as u32);
            Some(Value::from_u64(u64::from((a * b).to_bits()), 4))
        }
        (PcodeOp::FloatDiv, 4, 4) if inputs.len() >= 2 => {
            let a = f32::from_bits(inputs[0].as_u64() as u32);
            let b = f32::from_bits(inputs[1].as_u64() as u32);
            Some(Value::from_u64(u64::from((a / b).to_bits()), 4))
        }
        (PcodeOp::FloatSqrt, 4, 4) => {
            let a = f32::from_bits(inputs[0].as_u64() as u32);
            Some(Value::from_u64(u64::from(a.sqrt().to_bits()), 4))
        }
        (PcodeOp::FloatAdd, 8, 8) if inputs.len() >= 2 => {
            let a = f64::from_bits(inputs[0].as_u64());
            let b = f64::from_bits(inputs[1].as_u64());
            Some(Value::from_u64((a + b).to_bits(), 8))
        }
        (PcodeOp::FloatSub, 8, 8) if inputs.len() >= 2 => {
            let a = f64::from_bits(inputs[0].as_u64());
            let b = f64::from_bits(inputs[1].as_u64());
            Some(Value::from_u64((a - b).to_bits(), 8))
        }
        (PcodeOp::FloatMult, 8, 8) if inputs.len() >= 2 => {
            let a = f64::from_bits(inputs[0].as_u64());
            let b = f64::from_bits(inputs[1].as_u64());
            Some(Value::from_u64((a * b).to_bits(), 8))
        }
        (PcodeOp::FloatDiv, 8, 8) if inputs.len() >= 2 => {
            let a = f64::from_bits(inputs[0].as_u64());
            let b = f64::from_bits(inputs[1].as_u64());
            Some(Value::from_u64((a / b).to_bits(), 8))
        }
        (PcodeOp::FloatSqrt, 8, 8) => {
            let a = f64::from_bits(inputs[0].as_u64());
            Some(Value::from_u64(a.sqrt().to_bits(), 8))
        }
        _ => None,
    }
}

/// Evaluate x87 `FSCALE` (`st0 * 2^trunc(st1)`) in exact IEEE-754 arithmetic (`f32`/`f64`/`f80`/`f128`).
pub fn eval_fscale(
    st0: &Value,
    st1: &Value,
    out_size: u8,
    cfg: &mut FpConfig,
) -> Result<FloatEvalResult, EmuError> {
    let rm = to_ap_round(cfg.rounding_mode);
    let val = match (st0.len(), st1.len(), out_size) {
        (10, 10, 10) => fscale_typed::<X87S>(st0.as_u128(), st1.as_u128(), 10, rm, cfg),
        (8, 8, 8) => fscale_typed::<DoubleS>(st0.as_u128(), st1.as_u128(), 8, rm, cfg),
        (4, 4, 4) => fscale_typed::<SingleS>(st0.as_u128(), st1.as_u128(), 4, rm, cfg),
        (16, 16, 16) => fscale_typed::<QuadS>(st0.as_u128(), st1.as_u128(), 16, rm, cfg),
        (a, b, c) => {
            return Err(EmuError::UnsupportedFloatOp(format!(
                "unsupported fscale widths ({a}, {b}) -> {c}"
            )));
        }
    };
    Ok(FloatEvalResult {
        value: val,
        fidelity: ExecutionFidelity::Architectural,
    })
}

fn fscale_typed<S: Semantics>(
    raw0: u128,
    raw1: u128,
    width: u8,
    rm: Round,
    cfg: &mut FpConfig,
) -> Value {
    let a = apply_daz(IeeeFloat::<S>::from_bits(raw0), cfg);
    let b = apply_daz(IeeeFloat::<S>::from_bits(raw1), cfg);
    let (res, st) = match (a.category(), b.category()) {
        (Category::NaN, _) | (_, Category::NaN) => {
            let st = if a.is_signaling() || b.is_signaling() {
                Status::INVALID_OP
            } else {
                Status::OK
            };
            (IeeeFloat::<S>::qnan(None), st)
        }
        (Category::Zero, Category::Infinity) if !b.is_negative() => {
            (IeeeFloat::<S>::qnan(None), Status::INVALID_OP)
        }
        (Category::Infinity, Category::Infinity) if b.is_negative() => {
            (IeeeFloat::<S>::qnan(None), Status::INVALID_OP)
        }
        (Category::Zero, _) | (Category::Infinity, _) => (a, Status::OK),
        (_, Category::Zero) => (a, Status::OK),
        (Category::Normal, Category::Infinity) => {
            if b.is_negative() {
                let z = if a.is_negative() {
                    -IeeeFloat::<S>::ZERO
                } else {
                    IeeeFloat::<S>::ZERO
                };
                (z, Status::OK)
            } else {
                let inf = if a.is_negative() {
                    -IeeeFloat::<S>::INFINITY
                } else {
                    IeeeFloat::<S>::INFINITY
                };
                (inf, Status::OK)
            }
        }
        (Category::Normal, Category::Normal) => {
            let mut is_exact = false;
            let trunc_i = b.to_i128_r(32, Round::TowardZero, &mut is_exact).value;
            let exp_i32 = trunc_i.clamp(-100_000, 100_000) as i32;
            let scaled = a.scalbn_r(exp_i32, rm);
            let st = if scaled.is_infinite() {
                Status::OVERFLOW | Status::INEXACT
            } else if scaled.is_zero() || (exp_i32 < 0 && scaled.is_denormal()) {
                Status::UNDERFLOW | Status::INEXACT
            } else {
                Status::OK
            };
            (scaled, st)
        }
    };
    merge_status(&mut cfg.flags, st);
    let out = apply_post(res, cfg);
    Value::from_u128(out.to_bits(), width)
}

/// Evaluate x87 `FSIN` in IEEE-754 extended/double/single/quad precision using 256-bit `pi/2`
/// Cody-Waite reduction and IEEE binary128 (`Quad`) polynomial evaluation (deterministic across
/// all host platforms including `wasm32`).
///
/// Returns `(result, out_of_range)` where `out_of_range` is `true` when `|x| >= 2^63` (x87 sets
/// `FPUStatusWord.C2 = 1` and leaves `ST(0)` unchanged).
pub fn eval_fsin(
    x: &Value,
    out_size: u8,
    cfg: &mut FpConfig,
) -> Result<(FloatEvalResult, bool), EmuError> {
    eval_trig(x, out_size, cfg, false)
}

/// Evaluate x87 `FCOS` using the same deterministic binary128 kernel as [`eval_fsin`].
pub fn eval_fcos(
    x: &Value,
    out_size: u8,
    cfg: &mut FpConfig,
) -> Result<(FloatEvalResult, bool), EmuError> {
    eval_trig(x, out_size, cfg, true)
}

// IEEE-754 binary128 (`Quad`) representations of `2/pi` and 4-limb split `pi/2` (error < 4e-78).
const Q_INV_PIO2: u128 = 0x3ffe_45f3_06dc_9c88_2a53_f84e_afa3_ea6a;
const Q_PIO2_HI: u128 = 0x3fff_921f_b544_42d0_0000_0000_0000_0000;
const Q_PIO2_MID: u128 = 0x3fcf_8469_898c_c516_0000_0000_0000_0000;
const Q_PIO2_LO: u128 = 0x3f9f_01b8_39a2_5204_0000_0000_0000_0000;
const Q_PIO2_LO2: u128 = 0x3f6e_3822_299f_31d0_082e_fa98_ec4e_6c8a;

fn eval_trig(
    x: &Value,
    out_size: u8,
    cfg: &mut FpConfig,
    is_cos: bool,
) -> Result<(FloatEvalResult, bool), EmuError> {
    let rm = to_ap_round(cfg.rounding_mode);
    let (val, oor) = match (x.len(), out_size) {
        (10, 10) => trig_typed::<X87S>(x.as_u128(), 10, rm, cfg, is_cos),
        (8, 8) => trig_typed::<DoubleS>(x.as_u128(), 8, rm, cfg, is_cos),
        (4, 4) => trig_typed::<SingleS>(x.as_u128(), 4, rm, cfg, is_cos),
        (16, 16) => trig_typed::<QuadS>(x.as_u128(), 16, rm, cfg, is_cos),
        (a, b) => {
            return Err(EmuError::UnsupportedFloatOp(format!(
                "unsupported {} widths ({a}) -> {b}",
                if is_cos { "fcos" } else { "fsin" }
            )));
        }
    };
    Ok((
        FloatEvalResult {
            value: val,
            fidelity: ExecutionFidelity::Behavioral,
        },
        oor,
    ))
}

fn trig_typed<S: Semantics>(
    raw: u128,
    width: u8,
    rm: Round,
    cfg: &mut FpConfig,
    is_cos: bool,
) -> (Value, bool) {
    let v = apply_daz(IeeeFloat::<S>::from_bits(raw), cfg);
    match v.category() {
        Category::NaN => {
            if v.is_signaling() {
                cfg.flags |= FpFlags::INVALID_OP;
            }
            let out = apply_post(IeeeFloat::<S>::qnan(None), cfg);
            return (Value::from_u128(out.to_bits(), width), false);
        }
        Category::Infinity => {
            cfg.flags |= FpFlags::INVALID_OP;
            let out = apply_post(IeeeFloat::<S>::qnan(None), cfg);
            return (Value::from_u128(out.to_bits(), width), false);
        }
        Category::Zero => {
            let out = if is_cos {
                IeeeFloat::<S>::from_u128_r(1, rm).value
            } else {
                v
            };
            return (Value::from_u128(out.to_bits(), width), false);
        }
        Category::Normal => {}
    }
    let mut loses = false;
    let q: Quad = v.convert(&mut loses).value;
    let abs_q = q.abs();
    let limit = Quad::from_u128_r(1u128 << 63, Round::NearestTiesToEven).value;
    if abs_q >= limit {
        return (Value::from_u128(v.to_bits(), width), true);
    }
    let inv_pio2 = Quad::from_bits(Q_INV_PIO2);
    let k_prod = (abs_q * inv_pio2).value;
    let mut k_exact = false;
    let k = k_prod
        .to_i128_r(64, Round::NearestTiesToEven, &mut k_exact)
        .value as u64;
    let kq = Quad::from_u128_r(u128::from(k), Round::NearestTiesToEven).value;
    let r0 = (abs_q - (kq * Quad::from_bits(Q_PIO2_HI)).value).value;
    let r1 = (r0 - (kq * Quad::from_bits(Q_PIO2_MID)).value).value;
    let r2 = (r1 - (kq * Quad::from_bits(Q_PIO2_LO)).value).value;
    let r = (r2 - (kq * Quad::from_bits(Q_PIO2_LO2)).value).value;
    let r2_sq = (r * r).value;
    let quad = ((k & 3) as u8).wrapping_add(u8::from(is_cos)) & 3;
    let mag = if (quad & 1) == 0 {
        quad_sin_poly(r, r2_sq)
    } else {
        quad_cos_poly(r2_sq)
    };
    let neg_quad = (quad & 2) != 0;
    let neg_input = !is_cos && q.is_negative();
    let signed = if neg_quad ^ neg_input { -mag } else { mag };
    let mut conv_loses = false;
    let converted = FloatConvert::<IeeeFloat<S>>::convert_r(signed, rm, &mut conv_loses);
    merge_status(&mut cfg.flags, converted.status);
    cfg.flags |= FpFlags::INEXACT;
    let out = apply_post::<S>(converted.value, cfg);
    (Value::from_u128(out.to_bits(), width), false)
}

fn quad_sin_poly(r: Quad, r2: Quad) -> Quad {
    // Taylor series sum_{k=0..18} (-1)^k * r^(2k+1) / (2k+1)!; |r| <= pi/4 gives < 2^-120 error.
    let mut term = r;
    let mut acc = r;
    for k in 1..=18u128 {
        let denom = Quad::from_u128_r((2 * k) * (2 * k + 1), Round::NearestTiesToEven).value;
        term = -((term * r2).value / denom).value;
        acc = (acc + term).value;
    }
    acc
}

fn quad_cos_poly(r2: Quad) -> Quad {
    // Taylor series sum_{k=0..18} (-1)^k * r^(2k) / (2k)!; |r| <= pi/4 gives < 2^-120 error.
    let one = Quad::from_u128_r(1, Round::NearestTiesToEven).value;
    let mut term = one;
    let mut acc = one;
    for k in 1..=18u128 {
        let denom = Quad::from_u128_r((2 * k - 1) * (2 * k), Round::NearestTiesToEven).value;
        term = -((term * r2).value / denom).value;
        acc = (acc + term).value;
    }
    acc
}
