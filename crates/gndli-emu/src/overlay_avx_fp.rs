#![forbid(unsafe_code)]
//! Architectural x86/x86-64 SSE/SSE4.1/AVX floating-point `CALLOTHER` user-op evaluators and
//! Ghidra 12.2 SLEIGH P-Code fixups (true fused FMA3, `VSQRT{SS,SD}` swapped operands, scalar
//! VEX upper-lane preservation, `VCVTSD2SI r64` missing truncation, and Intel indefinite
//! integer sentinels on `NaN`/overflow).

use core::cmp::Ordering;

use gndli_core::Varnode;
use gndli_sleigh::{DecodedInst, ExecutionFidelity, IsaInfo, PcodeInst, PcodeOp};
use rustc_apfloat::ieee::{DoubleS, IeeeFloat, Semantics, SingleS};
use rustc_apfloat::{Float, FloatConvert, Round, Status};

use crate::error::EmuExit;
use crate::float_ops::eval_float_op;
use crate::fp_fast::{
    FastBinOp, from_ap_round, is_normal_or_zero_f32, is_normal_or_zero_f64, merge_status,
    to_ap_round, try_fast_bin_f32, try_fast_bin_f64, try_fast_cvt_f32_to_f64,
    try_fast_cvt_f64_to_f32, try_fast_f64_to_int, try_fast_fma_f32, try_fast_fma_f64,
    try_fast_int_to_f32, try_fast_int_to_f64, try_fast_rint_f32, try_fast_rint_f64,
    try_fast_sqrt_f32, try_fast_sqrt_f64, try_fast_x86_minmax_f32, try_fast_x86_minmax_f64,
};
use crate::overlay_avx::{
    AvxOpIo, BITS_PER_BYTE, DWORD_BYTES, QWORD_BYTES, XMM_LANE_BYTES, arg_or_zero, binary_args,
    read_lane_u64, ternary_imm_args, try_exec_cvt_int, try_exec_scalar_vex, try_exec_vsqrt_scalar,
    unary_src, write_lane_u64,
};
use crate::overlay_handlers::{UserOpContext, UserOpOutcome};
use crate::state::{FpConfig, FpFlags, RoundingMode};
use crate::value::{MAX_VALUE_BYTES, Value, sign_extend_u64};

const ROUND_MODE_MASK: u8 = 0x03;
const ROUND_USE_MXCSR_BIT: u8 = 0x04;
const ROUND_SUPPRESS_INEXACT_BIT: u8 = 0x08;
const ROUND_CODE_FLOOR: u8 = 1;
const ROUND_CODE_CEIL: u8 = 2;
const ROUND_CODE_TRUNC: u8 = 3;

const XMM_F32_LANES: usize = XMM_LANE_BYTES / DWORD_BYTES;
const XMM_F64_LANES: usize = XMM_LANE_BYTES / QWORD_BYTES;
const DP_SRC_MASK_SHIFT: usize = 4;

const F32_QNAN_BIT: u64 = 1u64 << 22;
const F32_ONE_BITS: u128 = 0x3f80_0000;
const F32_BITS: usize = DWORD_BYTES * BITS_PER_BYTE;
const F64_BITS: usize = QWORD_BYTES * BITS_PER_BYTE;

const SSE_CMP_MASK: u8 = 0x07;
const AVX_CMP_MASK: u8 = 0x1f;
const CMP_BASE_MASK: u8 = 0x0f;
const CMP_SIG_TOGGLE: u8 = 0x10;
const CMP_SIG_GROUP: u8 = 0x03;
const CMP_SIG_LO: u8 = 1;
const CMP_SIG_HI: u8 = 2;
/// Intel SDM Table 3-1 truth table for base AVX predicates `0..=15` (`bit0=LT, bit1=EQ, bit2=GT, bit3=UN`).
const CMP_LUT: [u8; 16] = [
    0b0010, 0b0001, 0b0011, 0b1000, 0b1101, 0b1110, 0b1100, 0b0111, 0b1010, 0b1001, 0b1011, 0b0000,
    0b0101, 0b0110, 0b0100, 0b1111,
];

/// Floating-point element precision.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum FpWidth {
    F32,
    F64,
}

impl FpWidth {
    const fn bytes(self) -> usize {
        match self {
            Self::F32 => DWORD_BYTES,
            Self::F64 => QWORD_BYTES,
        }
    }
}

/// Binary floating-point lane operation.
#[derive(Clone, Copy)]
enum FpBin {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
}

/// Unary floating-point lane operation.
#[derive(Clone, Copy)]
enum FpUn {
    Sqrt,
    Rcp,
    Rsqrt,
}

/// Parsed element width and scalar/packed selector from a two-letter suffix (`ss`/`sd`/`ps`/`pd`).
#[derive(Clone, Copy)]
struct FpShape {
    width: FpWidth,
    scalar: bool,
}

fn parse_fp_shape(suffix: &str) -> Option<FpShape> {
    match suffix {
        "ss" => Some(FpShape {
            width: FpWidth::F32,
            scalar: true,
        }),
        "sd" => Some(FpShape {
            width: FpWidth::F64,
            scalar: true,
        }),
        "ps" => Some(FpShape {
            width: FpWidth::F32,
            scalar: false,
        }),
        "pd" => Some(FpShape {
            width: FpWidth::F64,
            scalar: false,
        }),
        _ => None,
    }
}

/// Dispatch an x86/x86-64 SSE/SSE4.1/AVX floating-point `CALLOTHER` userop.
pub(crate) fn try_handle_avx_fp_userop(
    name: &str,
    args: &[Value],
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> Option<UserOpOutcome> {
    use FpWidth::{F32, F64};
    let is_avx = name.starts_with('v') && name.ends_with("_avx");
    let stem = if is_avx {
        &name[1..name.len() - 4]
    } else {
        name
    };
    let fp = &mut ctx.cpu.fp;
    let val = if let Some(base_end) = stem.len().checked_sub(2)
        && let Some(sh) = parse_fp_shape(&stem[base_end..])
        && let Some(v) = dispatch_shaped(&stem[..base_end], is_avx, sh, args, out_len, fp)
    {
        v
    } else {
        match name {
            "vcvtpd2ps_avx" => eval_cvt_fp(args, F64, F32, out_len, fp),
            "vcvtps2pd_avx" => eval_cvt_fp(args, F32, F64, out_len, fp),
            "vcvtdq2ps_avx" => eval_cvt_dq(args, F32, out_len, fp),
            "vcvtdq2pd_avx" => eval_cvt_dq(args, F64, out_len, fp),
            "vcvtps2dq_avx" => eval_cvt_to_i32(args, F32, false, out_len, fp),
            "vcvtpd2dq_avx" => eval_cvt_to_i32(args, F64, false, out_len, fp),
            "vcvttps2dq_avx" => eval_cvt_to_i32(args, F32, true, out_len, fp),
            "vcvttpd2dq_avx" => eval_cvt_to_i32(args, F64, true, out_len, fp),
            "vcvtsd2ss_avx" => eval_cvt_scalar_fp(args, F64, F32, out_len, fp),
            "vcvtss2sd_avx" => eval_cvt_scalar_fp(args, F32, F64, out_len, fp),
            "vcvtsi2ss_avx" => eval_cvt_si_to_fp(args, F32, out_len, fp),
            "vcvtsi2sd_avx" => eval_cvt_si_to_fp(args, F64, out_len, fp),
            "vcvtss2si_avx" => eval_cvt_to_si(args, F32, false, out_len, fp),
            "vcvtsd2si_avx" => eval_cvt_to_si(args, F64, false, out_len, fp),
            "vcvttss2si_avx" => eval_cvt_to_si(args, F32, true, out_len, fp),
            "vcvttsd2si_avx" => eval_cvt_to_si(args, F64, true, out_len, fp),
            _ => return None,
        }
    };
    ctx.fidelity.record(name, ExecutionFidelity::Architectural);
    Some(UserOpOutcome::Continue(Some(val)))
}

fn dispatch_shaped(
    root: &str,
    is_avx: bool,
    sh: FpShape,
    args: &[Value],
    out_len: u8,
    fp: &mut FpConfig,
) -> Option<Value> {
    let w = sh.width;
    let sc = sh.scalar;
    let v = match root {
        "round" if sc => eval_round_scalar(args, w, out_len, fp),
        "round" => eval_round_packed(args, w, out_len, fp),
        "add" if is_avx => eval_bin(args, w, sc, FpBin::Add, out_len, fp),
        "sub" if is_avx => eval_bin(args, w, sc, FpBin::Sub, out_len, fp),
        "mul" if is_avx => eval_bin(args, w, sc, FpBin::Mul, out_len, fp),
        "div" => eval_bin(args, w, sc, FpBin::Div, out_len, fp),
        "min" => eval_bin(args, w, sc, FpBin::Min, out_len, fp),
        "max" => eval_bin(args, w, sc, FpBin::Max, out_len, fp),
        "sqrt" => eval_un(args, w, sc, FpUn::Sqrt, out_len, fp),
        "rcp" if w == FpWidth::F32 => eval_un(args, w, sc, FpUn::Rcp, out_len, fp),
        "rsqrt" if w == FpWidth::F32 => eval_un(args, w, sc, FpUn::Rsqrt, out_len, fp),
        "hadd" if !sc => eval_horiz(args, w, FpBin::Add, out_len, fp),
        "hsub" if !sc => eval_horiz(args, w, FpBin::Sub, out_len, fp),
        "addsub" if !sc => eval_addsub(args, w, out_len, fp),
        "dp" if !sc => eval_dp(args, w, out_len, fp),
        "cmp" => {
            let mask = if is_avx { AVX_CMP_MASK } else { SSE_CMP_MASK };
            eval_cmp(args, w, sc, mask, out_len, fp)
        }
        _ => return None,
    };
    Some(v)
}

/// Fast pre-filter for x86/x86-64 `Float*` P-Code ops that require a Ghidra 12.2 quirk fixup.
#[inline]
pub(crate) fn may_need_x86_float_fixup(op: PcodeOp, mnemonic: &str) -> bool {
    matches!(
        mnemonic.as_bytes().first().copied(),
        Some(b'V' | b'v' | b'C' | b'c')
    ) && matches!(
        op,
        PcodeOp::FloatAdd
            | PcodeOp::FloatSub
            | PcodeOp::FloatMult
            | PcodeOp::FloatSqrt
            | PcodeOp::FloatRound
            | PcodeOp::FloatTrunc
    )
}

/// Execute x86/x86-64 Ghidra 12.2 floating-point P-Code fixups and return `Ok(Some(next_idx))`
/// when handled.
pub(crate) fn try_exec_x86_float_fixup(
    decoded: &DecodedInst,
    op_idx: usize,
    inst: &PcodeInst,
    io: &mut dyn AvxOpIo,
) -> Result<Option<usize>, EmuExit> {
    let mn = decoded.mnemonic.as_str();
    match inst.op {
        PcodeOp::FloatMult if is_fma3(mn) => try_exec_fma3(decoded, op_idx, inst, io),
        PcodeOp::FloatSqrt
            if mn.eq_ignore_ascii_case("VSQRTSS") || mn.eq_ignore_ascii_case("VSQRTSD") =>
        {
            try_exec_vsqrt_scalar(decoded, op_idx, inst, io)
        }
        PcodeOp::FloatAdd | PcodeOp::FloatSub | PcodeOp::FloatMult if is_scalar_vex(mn) => {
            try_exec_scalar_vex(decoded, op_idx, inst, io)
        }
        PcodeOp::FloatRound if mn.eq_ignore_ascii_case("VCVTSD2SI") => {
            try_exec_cvt_int(decoded, op_idx, inst, false, io)
        }
        PcodeOp::FloatTrunc if is_cvt_to_int(mn) => {
            let truncate =
                !(mn.eq_ignore_ascii_case("CVTPS2DQ") || mn.eq_ignore_ascii_case("CVTPD2DQ"));
            try_exec_cvt_int(decoded, op_idx, inst, truncate, io)
        }
        _ => Ok(None),
    }
}

fn is_fma3(mn: &str) -> bool {
    mn.get(..3).is_some_and(|p| p.eq_ignore_ascii_case("VFM"))
        || mn.get(..4).is_some_and(|p| p.eq_ignore_ascii_case("VFNM"))
}

fn is_scalar_vex(mn: &str) -> bool {
    ["VADDSS", "VADDSD", "VSUBSS", "VSUBSD", "VMULSS", "VMULSD"]
        .iter()
        .any(|k| mn.eq_ignore_ascii_case(k))
}

fn is_cvt_to_int(mn: &str) -> bool {
    let rest = mn.strip_prefix(['V', 'v']).unwrap_or(mn);
    [
        "CVTSS2SI",
        "CVTSD2SI",
        "CVTTSS2SI",
        "CVTTSD2SI",
        "CVTPS2DQ",
        "CVTPD2DQ",
        "CVTTPS2DQ",
        "CVTTPD2DQ",
    ]
    .iter()
    .any(|k| rest.eq_ignore_ascii_case(k))
}

struct FmaPlan {
    a: Varnode,
    b: Varnode,
    c: Varnode,
    dst: Varnode,
    neg_prod: bool,
    sub_c: bool,
    skip: usize,
}

fn match_fma(isa: &IsaInfo, ops: &[PcodeInst], i: usize, inst: &PcodeInst) -> Option<FmaPlan> {
    let prod = inst.output?;
    let w = prod.size;
    if prod.space != isa.unique_space
        || inst.inputs.len() < 2
        || (w != DWORD_BYTES as u32 && w != QWORD_BYTES as u32)
    {
        return None;
    }
    let next = ops.get(i + 1)?;
    let acc_op;
    let mid_vn;
    let neg_prod;
    let skip;
    if next.op == PcodeOp::FloatNeg
        && next.inputs.first() == Some(&prod)
        && let Some(neg) = next.output
        && neg.space == isa.unique_space
    {
        acc_op = ops.get(i + 2)?;
        mid_vn = neg;
        neg_prod = true;
        skip = 3;
    } else {
        acc_op = next;
        mid_vn = prod;
        neg_prod = false;
        skip = 2;
    }
    if !matches!(acc_op.op, PcodeOp::FloatAdd | PcodeOp::FloatSub)
        || acc_op.inputs.len() < 2
        || acc_op.inputs[0] != mid_vn
        || acc_op.inputs[1].size != w
    {
        return None;
    }
    Some(FmaPlan {
        a: inst.inputs[0],
        b: inst.inputs[1],
        c: acc_op.inputs[1],
        dst: acc_op.output?,
        neg_prod,
        sub_c: acc_op.op == PcodeOp::FloatSub,
        skip,
    })
}

fn try_exec_fma3(
    dec: &DecodedInst,
    i: usize,
    inst: &PcodeInst,
    io: &mut dyn AvxOpIo,
) -> Result<Option<usize>, EmuExit> {
    let Some(p) = match_fma(io.isa(), &dec.ops, i, inst) else {
        return Ok(None);
    };
    let a = io.read_vn(p.a)?.as_u64();
    let b = io.read_vn(p.b)?.as_u64();
    let c = io.read_vn(p.c)?.as_u64();
    let elem = p.dst.size as usize;
    let fp = io.fp_mut();
    let bits = if elem == DWORD_BYTES {
        let a32 = (a as u32) ^ (u32::from(p.neg_prod) << 31);
        let c32 = (c as u32) ^ (u32::from(p.sub_c) << 31);
        try_fast_fma_f32(a32, b as u32, c32, fp.rounding_mode, &mut fp.flags).map_or_else(
            || fma_lane::<SingleS>(a, b, c, p.neg_prod, p.sub_c, fp),
            u64::from,
        )
    } else {
        let a64 = a ^ (u64::from(p.neg_prod) << 63);
        let c64 = c ^ (u64::from(p.sub_c) << 63);
        try_fast_fma_f64(a64, b, c64, fp.rounding_mode, &mut fp.flags)
            .unwrap_or_else(|| fma_lane::<DoubleS>(a, b, c, p.neg_prod, p.sub_c, fp))
    };
    io.write_vn(p.dst, &Value::from_u64(bits, elem as u8))?;
    Ok(Some(i + p.skip))
}

fn fma_lane<S: Semantics>(
    a: u64,
    b: u64,
    c: u64,
    neg_prod: bool,
    sub_c: bool,
    fp: &mut FpConfig,
) -> u64 {
    let va = apply_daz::<S>(a, fp);
    let vb = apply_daz::<S>(b, fp);
    let vc = apply_daz::<S>(c, fp);
    let sa = (if neg_prod { -va } else { va }).mul_add_r(
        vb,
        if sub_c { -vc } else { vc },
        to_ap_round(fp.rounding_mode),
    );
    merge_status(&mut fp.flags, sa.status);
    apply_post(sa.value, fp).to_bits() as u64
}

/// Evaluate a scalar `FloatAdd`/`FloatSub`/`FloatMult` lane for `try_exec_scalar_vex`.
pub(crate) fn eval_scalar_pcode_bin(
    op: PcodeOp,
    a: u64,
    b: u64,
    w: FpWidth,
    fp: &mut FpConfig,
) -> u64 {
    let kind = match op {
        PcodeOp::FloatAdd => FpBin::Add,
        PcodeOp::FloatSub => FpBin::Sub,
        _ => FpBin::Mul,
    };
    bin_lane(a, b, w, kind, fp)
}

const fn round_from_imm(imm: u8, active: RoundingMode) -> Round {
    if (imm & ROUND_USE_MXCSR_BIT) != 0 {
        return to_ap_round(active);
    }
    match imm & ROUND_MODE_MASK {
        ROUND_CODE_FLOOR => Round::TowardNegative,
        ROUND_CODE_CEIL => Round::TowardPositive,
        ROUND_CODE_TRUNC => Round::TowardZero,
        _ => Round::NearestTiesToEven,
    }
}

fn apply_daz<S: Semantics>(bits: u64, fp: &mut FpConfig) -> IeeeFloat<S> {
    let val = IeeeFloat::<S>::from_bits(u128::from(bits));
    if val.is_denormal() {
        fp.flags |= FpFlags::DENORMAL;
        if fp.daz {
            return signed_zero(val.is_negative());
        }
    }
    val
}

fn apply_post<S: Semantics>(val: IeeeFloat<S>, fp: &mut FpConfig) -> IeeeFloat<S> {
    if val.is_nan() && fp.default_nan {
        return IeeeFloat::<S>::qnan(None);
    }
    if val.is_denormal() && fp.ftz {
        fp.flags |= FpFlags::UNDERFLOW | FpFlags::INEXACT;
        return signed_zero(val.is_negative());
    }
    val
}

fn signed_zero<S: Semantics>(neg: bool) -> IeeeFloat<S> {
    if neg {
        -IeeeFloat::<S>::ZERO
    } else {
        IeeeFloat::<S>::ZERO
    }
}

fn map_un_src(
    src: Value,
    in_elem: usize,
    out_elem: usize,
    out_len: u8,
    mut f: impl FnMut(u64) -> u64,
) -> Value {
    let sb = src.as_le_bytes();
    let lanes = (sb.len() / in_elem).min(usize::from(out_len).min(MAX_VALUE_BYTES) / out_elem);
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..lanes {
        let v = read_lane_u64(sb, i * in_elem, in_elem);
        write_lane_u64(ob, i * out_elem, out_elem, f(v));
    }
    out
}

fn map_bin_src(
    lhs: Value,
    rhs: Value,
    elem: usize,
    scalar: bool,
    out_len: u8,
    mut f: impl FnMut(usize, u64, u64) -> u64,
) -> Value {
    let lb = lhs.as_le_bytes();
    let rb = rhs.as_le_bytes();
    if scalar {
        let mut out = lhs.zext(out_len);
        let r = f(0, read_lane_u64(lb, 0, elem), read_lane_u64(rb, 0, elem));
        write_lane_u64(out.as_le_bytes_mut(), 0, elem, r);
        return out;
    }
    let lanes = usize::from(out_len).min(MAX_VALUE_BYTES) / elem;
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..lanes {
        let off = i * elem;
        let r = f(
            i,
            read_lane_u64(lb, off, elem),
            read_lane_u64(rb, off, elem),
        );
        write_lane_u64(ob, off, elem, r);
    }
    out
}

fn round_typed<S: Semantics>(bits: u64, rm: Round, quiet_inexact: bool, fp: &mut FpConfig) -> u64 {
    let raw = IeeeFloat::<S>::from_bits(u128::from(bits));
    if raw.is_nan() {
        if raw.is_signaling() {
            fp.flags |= FpFlags::INVALID_OP;
        }
        return bits | (1u64 << (S::PRECISION - 2));
    }
    let val = apply_daz::<S>(bits, fp);
    if val.is_infinite() || val.is_zero() {
        return val.to_bits() as u64;
    }
    let sa = val.round_to_integral(rm);
    if !quiet_inexact && sa.status.contains(Status::INEXACT) {
        fp.flags |= FpFlags::INEXACT;
    }
    sa.value.to_bits() as u64
}

fn round_lane(bits: u64, w: FpWidth, imm: u8, fp: &mut FpConfig) -> u64 {
    let rm = round_from_imm(imm, fp.rounding_mode);
    let quiet = (imm & ROUND_SUPPRESS_INEXACT_BIT) != 0;
    let rm_mode = from_ap_round(rm);
    match w {
        FpWidth::F32 => try_fast_rint_f32(bits as u32, rm_mode, !quiet, &mut fp.flags)
            .map_or_else(|| round_typed::<SingleS>(bits, rm, quiet, fp), u64::from),
        FpWidth::F64 => try_fast_rint_f64(bits, rm_mode, !quiet, &mut fp.flags)
            .unwrap_or_else(|| round_typed::<DoubleS>(bits, rm, quiet, fp)),
    }
}

fn eval_round_scalar(args: &[Value], w: FpWidth, out_len: u8, fp: &mut FpConfig) -> Value {
    let t = ternary_imm_args(args, out_len);
    map_bin_src(t.lhs, t.rhs, w.bytes(), true, out_len, |_, _, b| {
        round_lane(b, w, t.imm, fp)
    })
}

fn eval_round_packed(args: &[Value], w: FpWidth, out_len: u8, fp: &mut FpConfig) -> Value {
    let src = if args.len() >= 3 {
        args[1]
    } else {
        arg_or_zero(args, 0, out_len)
    };
    let imm = if args.len() >= 3 {
        args[2].as_u64() as u8
    } else {
        args.get(1).map_or(0, |v| v.as_u64() as u8)
    };
    map_un_src(src, w.bytes(), w.bytes(), out_len, |b| {
        round_lane(b, w, imm, fp)
    })
}

fn minmax_typed<S: Semantics>(a: u64, b: u64, is_max: bool, fp: &mut FpConfig) -> u64 {
    let va = apply_daz::<S>(a, fp);
    let vb = apply_daz::<S>(b, fp);
    if va.is_nan() || vb.is_nan() {
        fp.flags |= FpFlags::INVALID_OP;
        return b;
    }
    let want = if is_max {
        Ordering::Greater
    } else {
        Ordering::Less
    };
    if va.partial_cmp(&vb) == Some(want) {
        va.to_bits() as u64
    } else {
        vb.to_bits() as u64
    }
}

fn bin_lane(a: u64, b: u64, w: FpWidth, op: FpBin, fp: &mut FpConfig) -> u64 {
    let (pcode, fast_op) = match op {
        FpBin::Min | FpBin::Max => {
            let max = matches!(op, FpBin::Max);
            return match w {
                FpWidth::F32 => try_fast_x86_minmax_f32(a as u32, b as u32, max)
                    .map_or_else(|| minmax_typed::<SingleS>(a, b, max, fp), u64::from),
                FpWidth::F64 => try_fast_x86_minmax_f64(a, b, max)
                    .unwrap_or_else(|| minmax_typed::<DoubleS>(a, b, max, fp)),
            };
        }
        FpBin::Add => (PcodeOp::FloatAdd, FastBinOp::Add),
        FpBin::Sub => (PcodeOp::FloatSub, FastBinOp::Sub),
        FpBin::Mul => (PcodeOp::FloatMult, FastBinOp::Mul),
        FpBin::Div => (PcodeOp::FloatDiv, FastBinOp::Div),
    };
    match w {
        FpWidth::F32 => {
            if let Some(r) =
                try_fast_bin_f32(fast_op, a as u32, b as u32, fp.rounding_mode, &mut fp.flags)
            {
                return u64::from(r);
            }
        }
        FpWidth::F64 => {
            if let Some(r) = try_fast_bin_f64(fast_op, a, b, fp.rounding_mode, &mut fp.flags) {
                return r;
            }
        }
    }
    let elem = w.bytes() as u8;
    match eval_float_op(
        pcode,
        &[Value::from_u64(a, elem), Value::from_u64(b, elem)],
        elem,
        fp,
    ) {
        Ok(res) => res.value.as_u64(),
        Err(_invalid) => 0,
    }
}

fn eval_bin(
    args: &[Value],
    w: FpWidth,
    sc: bool,
    op: FpBin,
    out_len: u8,
    fp: &mut FpConfig,
) -> Value {
    let p = binary_args(args, out_len);
    map_bin_src(p.lhs, p.rhs, w.bytes(), sc, out_len, |_, a, b| {
        bin_lane(a, b, w, op, fp)
    })
}

pub(crate) fn eval_sqrt_lane(bits: u64, elem: u8, fp: &mut FpConfig) -> u64 {
    if elem == DWORD_BYTES as u8
        && let Some(r) = try_fast_sqrt_f32(bits as u32, fp.rounding_mode, &mut fp.flags)
    {
        return u64::from(r);
    }
    if elem == QWORD_BYTES as u8
        && let Some(r) = try_fast_sqrt_f64(bits, fp.rounding_mode, &mut fp.flags)
    {
        return r;
    }
    match eval_float_op(PcodeOp::FloatSqrt, &[Value::from_u64(bits, elem)], elem, fp) {
        Ok(res) => res.value.as_u64(),
        Err(_invalid) => 0,
    }
}

fn scratch_fp(fp: &FpConfig) -> FpConfig {
    FpConfig {
        daz: fp.daz,
        ftz: fp.ftz,
        default_nan: fp.default_nan,
        ..FpConfig::default()
    }
}

fn rcp_f32(bits: u64, fp: &FpConfig) -> u64 {
    let raw = IeeeFloat::<SingleS>::from_bits(u128::from(bits));
    if raw.is_nan() {
        return bits | F32_QNAN_BIT;
    }
    let mut sc = scratch_fp(fp);
    let x = apply_daz::<SingleS>(bits, &mut sc);
    let one = IeeeFloat::<SingleS>::from_bits(F32_ONE_BITS);
    apply_post(one.div_r(x, Round::NearestTiesToEven).value, &mut sc).to_bits() as u64
}

fn rsqrt_f32(bits: u64, fp: &FpConfig) -> u64 {
    let raw = IeeeFloat::<SingleS>::from_bits(u128::from(bits));
    if raw.is_nan() {
        return bits | F32_QNAN_BIT;
    }
    let mut sc = scratch_fp(fp);
    let x = apply_daz::<SingleS>(bits, &mut sc);
    if x.is_zero() || (x.is_infinite() && !x.is_negative()) {
        return rcp_f32(x.to_bits() as u64, &sc);
    }
    if x.is_negative() {
        return IeeeFloat::<SingleS>::qnan(None).to_bits() as u64;
    }
    let approx = (1.0f64 / f64::from(f32::from_bits(x.to_bits() as u32)).sqrt()) as f32;
    apply_post(
        IeeeFloat::<SingleS>::from_bits(u128::from(approx.to_bits())),
        &mut sc,
    )
    .to_bits() as u64
}

fn un_lane(bits: u64, w: FpWidth, op: FpUn, fp: &mut FpConfig) -> u64 {
    match op {
        FpUn::Sqrt => eval_sqrt_lane(bits, w.bytes() as u8, fp),
        FpUn::Rcp => rcp_f32(bits, fp),
        FpUn::Rsqrt => rsqrt_f32(bits, fp),
    }
}

fn eval_un(
    args: &[Value],
    w: FpWidth,
    sc: bool,
    op: FpUn,
    out_len: u8,
    fp: &mut FpConfig,
) -> Value {
    if sc {
        let p = binary_args(args, out_len);
        map_bin_src(p.lhs, p.rhs, w.bytes(), true, out_len, |_, _, b| {
            un_lane(b, w, op, fp)
        })
    } else {
        map_un_src(
            unary_src(args, out_len),
            w.bytes(),
            w.bytes(),
            out_len,
            |b| un_lane(b, w, op, fp),
        )
    }
}

fn eval_horiz(args: &[Value], w: FpWidth, op: FpBin, out_len: u8, fp: &mut FpConfig) -> Value {
    let p = binary_args(args, out_len);
    let elem = w.bytes();
    let half = (XMM_LANE_BYTES / elem) / 2;
    let lb = p.lhs.as_le_bytes();
    let rb = p.rhs.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for chunk in 0..(usize::from(out_len).min(MAX_VALUE_BYTES) / XMM_LANE_BYTES) {
        let base = chunk * XMM_LANE_BYTES;
        for i in 0..half {
            let a0 = read_lane_u64(lb, base + i * 2 * elem, elem);
            let a1 = read_lane_u64(lb, base + (i * 2 + 1) * elem, elem);
            let b0 = read_lane_u64(rb, base + i * 2 * elem, elem);
            let b1 = read_lane_u64(rb, base + (i * 2 + 1) * elem, elem);
            write_lane_u64(ob, base + i * elem, elem, bin_lane(a0, a1, w, op, fp));
            write_lane_u64(
                ob,
                base + (half + i) * elem,
                elem,
                bin_lane(b0, b1, w, op, fp),
            );
        }
    }
    out
}

fn eval_addsub(args: &[Value], w: FpWidth, out_len: u8, fp: &mut FpConfig) -> Value {
    let p = binary_args(args, out_len);
    map_bin_src(p.lhs, p.rhs, w.bytes(), false, out_len, |i, a, b| {
        bin_lane(
            a,
            b,
            w,
            if i.is_multiple_of(2) {
                FpBin::Sub
            } else {
                FpBin::Add
            },
            fp,
        )
    })
}

fn eval_dp(args: &[Value], w: FpWidth, out_len: u8, fp: &mut FpConfig) -> Value {
    let t = ternary_imm_args(args, out_len);
    let elem = w.bytes();
    let lanes = if w == FpWidth::F32 {
        XMM_F32_LANES
    } else {
        XMM_F64_LANES
    };
    let lb = t.lhs.as_le_bytes();
    let rb = t.rhs.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for chunk in 0..(usize::from(out_len).min(MAX_VALUE_BYTES) / XMM_LANE_BYTES) {
        let base = chunk * XMM_LANE_BYTES;
        let mut prod = [0u64; XMM_F32_LANES];
        for (j, slot) in prod.iter_mut().enumerate().take(lanes) {
            if (t.imm & (1u8 << (DP_SRC_MASK_SHIFT + j))) != 0 {
                let a = read_lane_u64(lb, base + j * elem, elem);
                let b = read_lane_u64(rb, base + j * elem, elem);
                *slot = bin_lane(a, b, w, FpBin::Mul, fp);
            }
        }
        let s01 = bin_lane(prod[0], prod[1], w, FpBin::Add, fp);
        let sum = if w == FpWidth::F32 {
            let s23 = bin_lane(prod[2], prod[3], w, FpBin::Add, fp);
            bin_lane(s01, s23, w, FpBin::Add, fp)
        } else {
            s01
        };
        for j in 0..lanes {
            if (t.imm & (1u8 << j)) != 0 {
                write_lane_u64(ob, base + j * elem, elem, sum);
            }
        }
    }
    out
}

fn cmp_typed<S: Semantics>(a: u64, b: u64, pred: u8, fp: &mut FpConfig) -> bool {
    let va = apply_daz::<S>(a, fp);
    let vb = apply_daz::<S>(b, fp);
    let un = va.is_nan() || vb.is_nan();
    let sig =
        matches!(pred & CMP_SIG_GROUP, CMP_SIG_LO | CMP_SIG_HI) ^ ((pred & CMP_SIG_TOGGLE) != 0);
    if va.is_signaling() || vb.is_signaling() || (un && sig) {
        fp.flags |= FpFlags::INVALID_OP;
    }
    let rel_bit = match va.partial_cmp(&vb) {
        Some(Ordering::Less) => 0,
        Some(Ordering::Equal) => 1,
        Some(Ordering::Greater) => 2,
        None => 3,
    };
    ((CMP_LUT[usize::from(pred & CMP_BASE_MASK)] >> rel_bit) & 1) != 0
}

fn eval_cmp(
    args: &[Value],
    w: FpWidth,
    sc: bool,
    mask: u8,
    out_len: u8,
    fp: &mut FpConfig,
) -> Value {
    let t = ternary_imm_args(args, out_len);
    let pred = t.imm & mask;
    map_bin_src(t.lhs, t.rhs, w.bytes(), sc, out_len, |_, a, b| {
        let hit = match w {
            FpWidth::F32 => {
                if is_normal_or_zero_f32(a as u32) && is_normal_or_zero_f32(b as u32) {
                    let (fa, fb) = (f32::from_bits(a as u32), f32::from_bits(b as u32));
                    let rel = if fa < fb {
                        0
                    } else if fa == fb {
                        1
                    } else {
                        2
                    };
                    ((CMP_LUT[usize::from(pred & CMP_BASE_MASK)] >> rel) & 1) != 0
                } else {
                    cmp_typed::<SingleS>(a, b, pred, fp)
                }
            }
            FpWidth::F64 => {
                if is_normal_or_zero_f64(a) && is_normal_or_zero_f64(b) {
                    let (fa, fb) = (f64::from_bits(a), f64::from_bits(b));
                    let rel = if fa < fb {
                        0
                    } else if fa == fb {
                        1
                    } else {
                        2
                    };
                    ((CMP_LUT[usize::from(pred & CMP_BASE_MASK)] >> rel) & 1) != 0
                } else {
                    cmp_typed::<DoubleS>(a, b, pred, fp)
                }
            }
        };
        if hit { u64::MAX } else { 0 }
    })
}

fn cvt_fp<Src: Semantics, Dst: Semantics>(bits: u64, fp: &mut FpConfig) -> u64
where
    IeeeFloat<Src>: FloatConvert<IeeeFloat<Dst>>,
{
    let src = apply_daz::<Src>(bits, fp);
    let mut loses = false;
    let sa: rustc_apfloat::StatusAnd<IeeeFloat<Dst>> =
        src.convert_r(to_ap_round(fp.rounding_mode), &mut loses);
    merge_status(&mut fp.flags, sa.status);
    apply_post(sa.value, fp).to_bits() as u64
}

fn sint_to_fp<Dst: Semantics>(signed: i64, fp: &mut FpConfig) -> u64 {
    let sa = IeeeFloat::<Dst>::from_i128_r(i128::from(signed), to_ap_round(fp.rounding_mode));
    merge_status(&mut fp.flags, sa.status);
    apply_post(sa.value, fp).to_bits() as u64
}

fn eval_cvt_scalar_fp(
    args: &[Value],
    sw: FpWidth,
    dw: FpWidth,
    out_len: u8,
    fp: &mut FpConfig,
) -> Value {
    let p = binary_args(args, out_len);
    let mut out = p.lhs.zext(out_len);
    let b = read_lane_u64(p.rhs.as_le_bytes(), 0, sw.bytes());
    let c = cvt_fp_lane(b, sw, dw, fp);
    write_lane_u64(out.as_le_bytes_mut(), 0, dw.bytes(), c);
    out
}

fn cvt_fp_lane(b: u64, sw: FpWidth, dw: FpWidth, fp: &mut FpConfig) -> u64 {
    match (sw, dw) {
        (FpWidth::F64, FpWidth::F32) => try_fast_cvt_f64_to_f32(b, fp.rounding_mode, &mut fp.flags)
            .map_or_else(|| cvt_fp::<DoubleS, SingleS>(b, fp), u64::from),
        _ => try_fast_cvt_f32_to_f64(b as u32).unwrap_or_else(|| cvt_fp::<SingleS, DoubleS>(b, fp)),
    }
}

fn sint_to_fp_lane(s: i64, dw: FpWidth, fp: &mut FpConfig) -> u64 {
    match dw {
        FpWidth::F32 => try_fast_int_to_f32(s as u64, false, 64, fp.rounding_mode, &mut fp.flags)
            .map_or_else(|| sint_to_fp::<SingleS>(s, fp), u64::from),
        FpWidth::F64 => try_fast_int_to_f64(s as u64, false, 64, fp.rounding_mode, &mut fp.flags)
            .unwrap_or_else(|| sint_to_fp::<DoubleS>(s, fp)),
    }
}

fn eval_cvt_si_to_fp(args: &[Value], dw: FpWidth, out_len: u8, fp: &mut FpConfig) -> Value {
    let p = binary_args(args, out_len);
    let s = sign_extend_u64(p.rhs.as_u64(), p.rhs.len() as u32);
    let mut out = p.lhs.zext(out_len);
    let c = sint_to_fp_lane(s, dw, fp);
    write_lane_u64(out.as_le_bytes_mut(), 0, dw.bytes(), c);
    out
}

fn fp_to_intel_sint<S: Semantics>(
    bits: u64,
    dst_bytes: usize,
    rm: Round,
    fp: &mut FpConfig,
) -> u64 {
    let f = apply_daz::<S>(bits, fp);
    let wbits = if dst_bytes == DWORD_BYTES {
        F32_BITS
    } else {
        F64_BITS
    };
    let mut exact = false;
    let sa = f.to_i128_r(wbits, rm, &mut exact);
    if f.is_nan() || f.is_infinite() || sa.status.contains(Status::INVALID_OP) {
        fp.flags |= FpFlags::INVALID_OP;
        return 1u64 << (wbits - 1);
    }
    if !exact || sa.status.contains(Status::INEXACT) {
        fp.flags |= FpFlags::INEXACT;
    }
    sa.value as u64
}

fn eval_cvt_fp(args: &[Value], sw: FpWidth, dw: FpWidth, out: u8, fp: &mut FpConfig) -> Value {
    map_un_src(unary_src(args, out), sw.bytes(), dw.bytes(), out, |b| {
        cvt_fp_lane(b, sw, dw, fp)
    })
}

fn eval_cvt_dq(args: &[Value], dw: FpWidth, out: u8, fp: &mut FpConfig) -> Value {
    map_un_src(unary_src(args, out), DWORD_BYTES, dw.bytes(), out, |b| {
        sint_to_fp_lane(i64::from(b as i32), dw, fp)
    })
}

pub(crate) fn cvt_fp_to_sint_bits(
    b: u64,
    sw: FpWidth,
    db: usize,
    truncate: bool,
    fp: &mut FpConfig,
) -> u64 {
    let rm = if truncate {
        Round::TowardZero
    } else {
        to_ap_round(fp.rounding_mode)
    };
    cvt_fp_to_sint_lane(b, sw, db, rm, fp)
}

fn cvt_fp_to_sint_lane(b: u64, sw: FpWidth, db: usize, rm: Round, fp: &mut FpConfig) -> u64 {
    let wbits = if db == DWORD_BYTES {
        F32_BITS as u32
    } else {
        F64_BITS as u32
    };
    let x = match sw {
        FpWidth::F32 if is_normal_or_zero_f32(b as u32) => {
            Some(f64::from(f32::from_bits(b as u32)))
        }
        FpWidth::F64 if is_normal_or_zero_f64(b) => Some(f64::from_bits(b)),
        _ => None,
    };
    if let Some(x) = x
        && let Some(v) = try_fast_f64_to_int(x, from_ap_round(rm), false, wbits, &mut fp.flags)
    {
        return v;
    }
    match sw {
        FpWidth::F32 => fp_to_intel_sint::<SingleS>(b, db, rm, fp),
        FpWidth::F64 => fp_to_intel_sint::<DoubleS>(b, db, rm, fp),
    }
}

fn eval_cvt_to_i32(args: &[Value], sw: FpWidth, trunc: bool, out: u8, fp: &mut FpConfig) -> Value {
    let rm = if trunc {
        Round::TowardZero
    } else {
        to_ap_round(fp.rounding_mode)
    };
    map_un_src(unary_src(args, out), sw.bytes(), DWORD_BYTES, out, |b| {
        cvt_fp_to_sint_lane(b, sw, DWORD_BYTES, rm, fp)
    })
}

fn eval_cvt_to_si(args: &[Value], sw: FpWidth, trunc: bool, out: u8, fp: &mut FpConfig) -> Value {
    let b = read_lane_u64(
        unary_src(args, sw.bytes() as u8).as_le_bytes(),
        0,
        sw.bytes(),
    );
    let rm = if trunc {
        Round::TowardZero
    } else {
        to_ap_round(fp.rounding_mode)
    };
    Value::from_u64(
        cvt_fp_to_sint_lane(b, sw, usize::from(out).min(QWORD_BYTES), rm, fp),
        out,
    )
}
