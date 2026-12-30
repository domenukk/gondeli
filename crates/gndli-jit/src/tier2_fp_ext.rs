// SPDX-License-Identifier: MIT OR Apache-2.0
//! Tier-2 Cranelift `0.138` native scalar lowering for [`crate::pcode_opt::OptOp::FloatExt`]:
//! fused FMA, integral rounding (all 5 IEEE-754 modes with exact `MXCSR.PE` isolation under
//! `strict_fp`), architectural `min`/`max` (`x86` / `IEEE minNum` / `IEEE minimum`), `vcmp*`/RV
//! comparisons, rounded/unsigned float<->int conversions, and RISC-V64 NaN-boxed operations.

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    Block as ClifBlock, Endianness, InstBuilder, MemFlagsData, Value, types,
};
use cranelift_codegen::isa::TargetIsa;
use cranelift_frontend::FunctionBuilder;

use crate::pcode_opt::{FloatExtKind, FpArchFlavor, FpMinMaxStyle, FpPrecision, FpRoundMode};
use crate::tier2_alu::mask_val;
use crate::tier2_float::emit_float_op;

const RV_NANBOX_HI: u64 = 0xFFFF_FFFF_0000_0000;
const F32_ABS_MASK: u64 = 0x7FFF_FFFF;
const F32_EXP_MASK: u64 = 0x7F80_0000;
const F32_MIN_POS: u64 = 0x0080_0000;
const F32_SIGN_BIT: u64 = 0x8000_0000;
const F32_HALF_BITS: u64 = 0x3F00_0000;
const F32_ONE_BITS: u64 = 0x3F80_0000;
const F32_NEG_ONE_BITS: u64 = 0xBF80_0000;
const F32_SAFE_C_MIN: u64 = 25u64 << 23;
const F32_SAFE_PROD_EXP: i64 = 175;

const F64_ABS_MASK: u64 = 0x7FFF_FFFF_FFFF_FFFF;
const F64_EXP_MASK: u64 = 0x7FF0_0000_0000_0000;
const F64_MIN_POS: u64 = 0x0010_0000_0000_0000;
const F64_SIGN_BIT: u64 = 0x8000_0000_0000_0000;
const F64_HALF_BITS: u64 = 0x3FE0_0000_0000_0000;
const F64_ONE_BITS: u64 = 0x3FF0_0000_0000_0000;
const F64_NEG_ONE_BITS: u64 = 0xBFF0_0000_0000_0000;
const F64_SAFE_C_MIN: u64 = 54u64 << 52;
const F64_SAFE_PROD_EXP: i64 = 1129;

/// Intel SDM Table 3-1 truth table for AVX base compare predicates `0..=15`
/// (`bit0=LT, bit1=EQ, bit2=GT, bit3=UN`).
pub(crate) const X86_CMP_LUT: [u8; 16] = [
    0b0010, 0b0001, 0b0011, 0b1000, 0b1101, 0b1110, 0b1100, 0b0111, 0b1010, 0b1001, 0b1011, 0b0000,
    0b0101, 0b0110, 0b0100, 0b1111,
];

/// Host CPU floating-point/SIMD capabilities queried dynamically from Cranelift's [`TargetIsa`].
///
/// Prevents Tier-2 from ever emitting a Cranelift instruction (`fma`, `floor`/`ceil`/`trunc`/
/// `nearest`) that would lower to an unsupported external `LibCall` relocation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HostFpCaps {
    /// `true` when Cranelift lowers `ins().fma` natively (x86-64 `has_avx && has_fma`; AArch64 baseline).
    pub(crate) has_fma: bool,
    /// `true` when Cranelift lowers `floor`/`ceil`/`trunc`/`nearest` natively (x86-64 `has_sse41`; AArch64 baseline).
    pub(crate) has_round: bool,
    /// `true` when Cranelift lowers 128-bit `F32X4`/`F64X2` vector ops natively (SSE2 / NEON).
    pub(crate) has_simd128: bool,
}

impl HostFpCaps {
    /// Queries native Cranelift FP/SIMD instruction support directly from `isa`.
    #[must_use]
    pub(crate) fn from_isa(isa: &dyn TargetIsa) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let has_flag = |name: &str| {
                isa.isa_flags()
                    .into_iter()
                    .find(|v| v.name == name)
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
            };
            Self {
                has_fma: has_flag("has_avx") && has_flag("has_fma"),
                has_round: has_flag("has_sse41"),
                has_simd128: true,
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            let _isa = isa;
            Self {
                has_fma: true,
                has_round: true,
                has_simd128: true,
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _isa = isa;
            Self::default()
        }
    }
}

#[derive(Clone, Copy)]
struct PrecConsts {
    abs_mask: u64,
    exp_mask: u64,
    min_pos: u64,
    sign_bit: u64,
    half_bits: u64,
    one_bits: u64,
    neg_one_bits: u64,
    safe_c_min: u64,
    safe_prod_exp: i64,
    mant_bits: i64,
    bias: i64,
}

const fn prec_consts(prec: FpPrecision) -> PrecConsts {
    match prec {
        FpPrecision::F32 => PrecConsts {
            abs_mask: F32_ABS_MASK,
            exp_mask: F32_EXP_MASK,
            min_pos: F32_MIN_POS,
            sign_bit: F32_SIGN_BIT,
            half_bits: F32_HALF_BITS,
            one_bits: F32_ONE_BITS,
            neg_one_bits: F32_NEG_ONE_BITS,
            safe_c_min: F32_SAFE_C_MIN,
            safe_prod_exp: F32_SAFE_PROD_EXP,
            mant_bits: 23,
            bias: 127,
        },
        FpPrecision::F64 => PrecConsts {
            abs_mask: F64_ABS_MASK,
            exp_mask: F64_EXP_MASK,
            min_pos: F64_MIN_POS,
            sign_bit: F64_SIGN_BIT,
            half_bits: F64_HALF_BITS,
            one_bits: F64_ONE_BITS,
            neg_one_bits: F64_NEG_ONE_BITS,
            safe_c_min: F64_SAFE_C_MIN,
            safe_prod_exp: F64_SAFE_PROD_EXP,
            mant_bits: 52,
            bias: 1023,
        },
    }
}

#[inline]
fn bc_flags() -> MemFlagsData {
    MemFlagsData::new().with_endianness(Endianness::Little)
}

#[inline]
fn to_float(b: &mut FunctionBuilder<'_>, v: Value, prec: FpPrecision) -> Value {
    match prec {
        FpPrecision::F32 => {
            let v32 = b.ins().ireduce(types::I32, v);
            b.ins().bitcast(types::F32, bc_flags(), v32)
        }
        FpPrecision::F64 => b.ins().bitcast(types::F64, bc_flags(), v),
    }
}

#[inline]
fn from_float(b: &mut FunctionBuilder<'_>, v: Value, prec: FpPrecision) -> Value {
    match prec {
        FpPrecision::F32 => {
            let v32 = b.ins().bitcast(types::I32, bc_flags(), v);
            b.ins().uextend(types::I64, v32)
        }
        FpPrecision::F64 => b.ins().bitcast(types::I64, bc_flags(), v),
    }
}

#[inline]
fn bail_if(b: &mut FunctionBuilder<'_>, cond: Value, bail_blk: Option<ClifBlock>) {
    if let Some(target) = bail_blk {
        let ok_blk = b.create_block();
        b.ins().brif(cond, target, &[], ok_blk, &[]);
        b.switch_to_block(ok_blk);
    }
}

#[inline]
fn is_nan_bits(b: &mut FunctionBuilder<'_>, bits: Value, pc: PrecConsts) -> Value {
    let abs_v = b.ins().band_imm_s(bits, pc.abs_mask as i64);
    b.ins()
        .icmp_imm_s(IntCC::UnsignedGreaterThan, abs_v, pc.exp_mask as i64)
}

#[inline]
fn is_subnormal_bits(b: &mut FunctionBuilder<'_>, bits: Value, pc: PrecConsts) -> Value {
    let abs_v = b.ins().band_imm_s(bits, pc.abs_mask as i64);
    let m1 = b.ins().iadd_imm_s(abs_v, -1);
    b.ins()
        .icmp_imm_s(IntCC::UnsignedLessThan, m1, (pc.min_pos - 1) as i64)
}

#[inline]
fn check_rv_nanbox(
    b: &mut FunctionBuilder<'_>,
    vals: &[Value],
    prec: FpPrecision,
    flavor: FpArchFlavor,
    bail_blk: Option<ClifBlock>,
) {
    if flavor != FpArchFlavor::Riscv64 || prec != FpPrecision::F32 || vals.is_empty() {
        return;
    }
    let mut combined = vals[0];
    for &v in &vals[1..] {
        combined = b.ins().band(combined, v);
    }
    let hi = b.ins().ushr_imm_s(combined, 32);
    let bad = b.ins().icmp_imm_s(IntCC::NotEqual, hi, 0xFFFF_FFFF);
    bail_if(b, bad, bail_blk);
}

#[inline]
fn maybe_rv_box(
    b: &mut FunctionBuilder<'_>,
    bits: Value,
    prec: FpPrecision,
    flavor: FpArchFlavor,
) -> Value {
    if flavor == FpArchFlavor::Riscv64 && prec == FpPrecision::F32 {
        let lo = b.ins().band_imm_s(bits, 0xFFFF_FFFF);
        let hi = b.ins().iconst(types::I64, RV_NANBOX_HI as i64);
        b.ins().bor(lo, hi)
    } else {
        bits
    }
}

/// Pure-integer branchless IEEE-754 integral rounding for `f32`/`f64` across all 5 rounding modes.
///
/// Touches ZERO floating-point registers and ZERO `MXCSR` sticky bits (critical for non-inexact-
/// signaling ops such as `FRINT{N,P,M,Z,A,I}`, `Zfa fround`, and `round*` with `imm8[3]=1` under
/// `strict_fp`, as well as `NearestAway` and hosts lacking SSE4.1). Assumes `bits` is NOT NaN.
pub(crate) fn emit_pure_int_round(
    b: &mut FunctionBuilder<'_>,
    raw_bits: Value,
    prec: FpPrecision,
    mode: FpRoundMode,
) -> Value {
    let pc = prec_consts(prec);
    let bits = if prec == FpPrecision::F32 {
        b.ins().band_imm_s(raw_bits, 0xFFFF_FFFF)
    } else {
        raw_bits
    };
    let abs_v = b.ins().band_imm_s(bits, pc.abs_mask as i64);
    let sign_v = b.ins().band_imm_s(bits, pc.sign_bit as i64);
    let exp = b.ins().ushr_imm_s(abs_v, pc.mant_bits);

    // 1) Small magnitude `|x| < 1.0` (`exp < bias`).
    let is_small = b.ins().icmp_imm_s(IntCC::UnsignedLessThan, exp, pc.bias);
    let is_nz = b.ins().icmp_imm_s(IntCC::NotEqual, abs_v, 0);
    let is_neg = b.ins().icmp_imm_s(IntCC::NotEqual, sign_v, 0);
    let small_res = match mode {
        FpRoundMode::Trunc => sign_v,
        FpRoundMode::Floor => {
            let neg_nz = b.ins().band(is_neg, is_nz);
            let neg_one = b.ins().iconst(types::I64, pc.neg_one_bits as i64);
            b.ins().select(neg_nz, neg_one, sign_v)
        }
        FpRoundMode::Ceil => {
            let is_pos = b.ins().icmp_imm_s(IntCC::Equal, sign_v, 0);
            let pos_nz = b.ins().band(is_pos, is_nz);
            let pos_one = b.ins().iconst(types::I64, pc.one_bits as i64);
            b.ins().select(pos_nz, pos_one, sign_v)
        }
        FpRoundMode::NearestEven => {
            let gt_half =
                b.ins()
                    .icmp_imm_s(IntCC::UnsignedGreaterThan, abs_v, pc.half_bits as i64);
            let signed_one = b.ins().bor_imm_s(sign_v, pc.one_bits as i64);
            b.ins().select(gt_half, signed_one, sign_v)
        }
        FpRoundMode::NearestAway => {
            let ge_half = b.ins().icmp_imm_s(
                IntCC::UnsignedGreaterThanOrEqual,
                abs_v,
                pc.half_bits as i64,
            );
            let signed_one = b.ins().bor_imm_s(sign_v, pc.one_bits as i64);
            b.ins().select(ge_half, signed_one, sign_v)
        }
    };

    // 2) Medium magnitude `1.0 <= |x| < 2^mant_bits` (`bias <= exp < bias + mant_bits`).
    let int_exp = pc.bias + pc.mant_bits;
    let c_int_exp = b.ins().iconst(types::I64, int_exp);
    let frac_bits = b.ins().isub(c_int_exp, exp);
    let one_i64 = b.ins().iconst(types::I64, 1);
    let ulp = b.ins().ishl(one_i64, frac_bits);
    let frac_mask = b.ins().iadd_imm_s(ulp, -1);
    let inv_mask = b.ins().bnot(frac_mask);
    let trunc_bits = b.ins().band(bits, inv_mask);
    let frac = b.ins().band(bits, frac_mask);
    let med_res = match mode {
        FpRoundMode::Trunc => trunc_bits,
        FpRoundMode::Floor => {
            let frac_nz = b.ins().icmp_imm_s(IntCC::NotEqual, frac, 0);
            let inc_cond = b.ins().band(is_neg, frac_nz);
            let zero = b.ins().iconst(types::I64, 0);
            let inc = b.ins().select(inc_cond, ulp, zero);
            b.ins().iadd(trunc_bits, inc)
        }
        FpRoundMode::Ceil => {
            let is_pos = b.ins().icmp_imm_s(IntCC::Equal, sign_v, 0);
            let frac_nz = b.ins().icmp_imm_s(IntCC::NotEqual, frac, 0);
            let inc_cond = b.ins().band(is_pos, frac_nz);
            let zero = b.ins().iconst(types::I64, 0);
            let inc = b.ins().select(inc_cond, ulp, zero);
            b.ins().iadd(trunc_bits, inc)
        }
        FpRoundMode::NearestAway => {
            let half = b.ins().ushr_imm_s(ulp, 1);
            let bumped = b.ins().iadd(bits, half);
            b.ins().band(bumped, inv_mask)
        }
        FpRoundMode::NearestEven => {
            let half = b.ins().ushr_imm_s(ulp, 1);
            let half_m1 = b.ins().iadd_imm_s(half, -1);
            let shifted = b.ins().ushr(bits, frac_bits);
            let odd = b.ins().band_imm_s(shifted, 1);
            let bias_adj = b.ins().iadd(half_m1, odd);
            let bumped = b.ins().iadd(bits, bias_adj);
            b.ins().band(bumped, inv_mask)
        }
    };

    // 3) Large magnitude / Inf (`exp >= bias + mant_bits`): already integral, return `bits`.
    let is_large = b
        .ins()
        .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, exp, int_exp);
    let fin_res = b.ins().select(is_small, small_res, med_res);
    b.ins().select(is_large, bits, fin_res)
}

/// Shared emission context for [`emit_float_ext_op`].
#[derive(Clone, Copy)]
pub(crate) struct ScalarFpCtx {
    pub(crate) bail_blk: Option<ClifBlock>,
    pub(crate) strict_fp: bool,
    pub(crate) caps: HostFpCaps,
}

/// Scalar input operands for [`emit_float_ext_op`].
#[derive(Clone, Copy)]
pub(crate) struct ScalarFpOps {
    pub(crate) a: Value,
    pub(crate) b: Option<Value>,
    pub(crate) c: Option<Value>,
}

struct FmaSpec {
    prec: FpPrecision,
    neg_prod: bool,
    neg_addend: bool,
    flavor: FpArchFlavor,
}

struct FpToIntSpec {
    src_prec: FpPrecision,
    mode: FpRoundMode,
    unsigned: bool,
    int_bits: u8,
    sext_32_to_64: bool,
    flavor: FpArchFlavor,
}

struct MinMaxSpec {
    prec: FpPrecision,
    is_max: bool,
    style: FpMinMaxStyle,
    flavor: FpArchFlavor,
}

struct CmpSpec {
    prec: FpPrecision,
    predicate: u8,
    mask_out: bool,
    flavor: FpArchFlavor,
}

/// Emits native Cranelift IR for [`crate::pcode_opt::OptOp::FloatExt`].
pub(crate) fn emit_float_ext_op(
    b: &mut FunctionBuilder<'_>,
    kind: FloatExtKind,
    dst_size: u8,
    ops: ScalarFpOps,
    ctx: ScalarFpCtx,
) -> Value {
    let ScalarFpOps {
        a,
        b: b_val,
        c: c_val,
    } = ops;
    let raw = match kind {
        FloatExtKind::Fma {
            prec,
            neg_prod,
            neg_addend,
            flavor,
        } => emit_scalar_fma(
            b,
            FmaSpec {
                prec,
                neg_prod,
                neg_addend,
                flavor,
            },
            a,
            b_val.unwrap_or(a),
            c_val.unwrap_or(a),
            ctx,
        ),
        FloatExtKind::Round {
            prec,
            mode,
            signal_inexact,
            flavor,
        } => emit_scalar_round(b, prec, mode, signal_inexact, flavor, a, ctx),
        FloatExtKind::MinMax {
            prec,
            is_max,
            style,
            flavor,
        } => emit_scalar_minmax(
            b,
            MinMaxSpec {
                prec,
                is_max,
                style,
                flavor,
            },
            a,
            b_val.unwrap_or(a),
            ctx,
        ),
        FloatExtKind::Compare {
            prec,
            predicate,
            mask_out,
            flavor,
        } => emit_scalar_compare(
            b,
            CmpSpec {
                prec,
                predicate,
                mask_out,
                flavor,
            },
            a,
            b_val.unwrap_or(a),
            ctx,
        ),
        FloatExtKind::FpToInt {
            src_prec,
            mode,
            unsigned,
            int_bits,
            sext_32_to_64,
            flavor,
        } => emit_scalar_fp_to_int(
            b,
            FpToIntSpec {
                src_prec,
                mode,
                unsigned,
                int_bits,
                sext_32_to_64,
                flavor,
            },
            a,
            ctx,
        ),
        FloatExtKind::IntToFp {
            dst_prec,
            unsigned,
            int_bits,
            flavor,
        } => emit_scalar_int_to_fp(b, dst_prec, unsigned, int_bits, flavor, a),
        FloatExtKind::RiscvArith {
            op,
            src_prec,
            dst_prec,
        } => emit_rv_arith(b, op, src_prec, dst_prec, a, b_val, ctx),
    };
    mask_val(b, raw, dst_size)
}

fn emit_scalar_fma(
    b: &mut FunctionBuilder<'_>,
    spec: FmaSpec,
    a: Value,
    bv: Value,
    cv: Value,
    ctx: ScalarFpCtx,
) -> Value {
    let FmaSpec {
        prec,
        neg_prod,
        neg_addend,
        flavor,
    } = spec;
    let ScalarFpCtx {
        bail_blk,
        strict_fp,
        caps,
    } = ctx;
    if !caps.has_fma {
        let always = b.ins().iconst(types::I8, 1);
        bail_if(b, always, bail_blk);
        return b.ins().iconst(types::I64, 0);
    }
    check_rv_nanbox(b, &[a, bv, cv], prec, flavor, bail_blk);
    let pc = prec_consts(prec);
    if strict_fp {
        let abs_a = b.ins().band_imm_s(a, pc.abs_mask as i64);
        let abs_b = b.ins().band_imm_s(bv, pc.abs_mask as i64);
        let abs_c = b.ins().band_imm_s(cv, pc.abs_mask as i64);
        let a_inf =
            b.ins()
                .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, abs_a, pc.exp_mask as i64);
        let b_inf =
            b.ins()
                .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, abs_b, pc.exp_mask as i64);
        let c_inf =
            b.ins()
                .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, abs_c, pc.exp_mask as i64);
        let sa = is_subnormal_bits(b, a, pc);
        let sb = is_subnormal_bits(b, bv, pc);
        let c_nz = b.ins().icmp_imm_s(IntCC::NotEqual, abs_c, 0);
        let c_low = b
            .ins()
            .icmp_imm_s(IntCC::UnsignedLessThan, abs_c, pc.safe_c_min as i64);
        let c_bad = b.ins().band(c_nz, c_low);
        let ea = b.ins().ushr_imm_s(abs_a, pc.mant_bits);
        let eb = b.ins().ushr_imm_s(abs_b, pc.mant_bits);
        let a_nz = b.ins().icmp_imm_s(IntCC::NotEqual, ea, 0);
        let b_nz = b.ins().icmp_imm_s(IntCC::NotEqual, eb, 0);
        let both_nz = b.ins().band(a_nz, b_nz);
        let esum = b.ins().iadd(ea, eb);
        let prod_low = b
            .ins()
            .icmp_imm_s(IntCC::UnsignedLessThan, esum, pc.safe_prod_exp);
        let prod_bad = b.ins().band(both_nz, prod_low);
        let bad0 = b.ins().bor(a_inf, b_inf);
        let bad1 = b.ins().bor(c_inf, sa);
        let bad2 = b.ins().bor(sb, c_bad);
        let bad01 = b.ins().bor(bad0, bad1);
        let bad23 = b.ins().bor(bad2, prod_bad);
        let bad = b.ins().bor(bad01, bad23);
        bail_if(b, bad, bail_blk);
    }
    let mut fa = to_float(b, a, prec);
    let fb = to_float(b, bv, prec);
    let mut fc = to_float(b, cv, prec);
    if neg_prod {
        fa = b.ins().fneg(fa);
    }
    if neg_addend {
        fc = b.ins().fneg(fc);
    }
    let res = b.ins().fma(fa, fb, fc);
    let bits = from_float(b, res, prec);
    if !strict_fp {
        let nan_out = is_nan_bits(b, bits, pc);
        bail_if(b, nan_out, bail_blk);
    }
    maybe_rv_box(b, bits, prec, flavor)
}

/// Emits a branchless, DCE-proof IEEE-754 `f32` add (`1.0 + (changed ? 2^-125 : 0.0)`) that sets
/// ONLY sticky `INEXACT` (`FPSR.IXC` / `MXCSR.PE`) iff `changed != 0`, returning an `I64` zero
/// dependency (`0` at runtime) that callers `bor` into their result so Cranelift cannot elide it.
///
/// Required on AArch64 hosts because `frint{m,p,z,n}` never set `FPSR.IXC` on inexact inputs, and
/// also avoids bailouts when `emit_pure_int_round` handles `signal_inexact = true`.
#[inline]
pub(crate) fn emit_inexact_zero_dep(b: &mut FunctionBuilder<'_>, changed: Value) -> Value {
    let ch32 = b.ins().uextend(types::I32, changed);
    // `changed ? 0x0100_0000 (2^-125, strictly normal f32) : 0x0000_0000 (+0.0f32)`.
    let eps_i32 = b.ins().ishl_imm_s(ch32, 24);
    let eps_f = b.ins().bitcast(types::F32, bc_flags(), eps_i32);
    let one_f = b.ins().f32const(1.0);
    // Under RNE, `1.0f32 + 2^-125 == 1.0f32` (`0x3F80_0000`, `IXC=1`); `1.0 + 0.0 == 1.0` (`IXC=0`).
    let sum_f = b.ins().fadd(one_f, eps_f);
    let sum_i32 = b.ins().bitcast(types::I32, bc_flags(), sum_f);
    let zero_dep32 = b.ins().bxor_imm_s(sum_i32, F32_ONE_BITS as i64);
    b.ins().uextend(types::I64, zero_dep32)
}

fn emit_scalar_round(
    b: &mut FunctionBuilder<'_>,
    prec: FpPrecision,
    mode: FpRoundMode,
    signal_inexact: bool,
    flavor: FpArchFlavor,
    a: Value,
    ctx: ScalarFpCtx,
) -> Value {
    let ScalarFpCtx {
        bail_blk,
        strict_fp,
        caps,
    } = ctx;
    check_rv_nanbox(b, &[a], prec, flavor, bail_blk);
    let pc = prec_consts(prec);
    let nan = is_nan_bits(b, a, pc);
    bail_if(b, nan, bail_blk);
    let masked_a = if prec == FpPrecision::F32 {
        b.ins().band_imm_s(a, 0xFFFF_FFFF)
    } else {
        a
    };
    // On AArch64, `frint{n,m,p,z}` never set `FPSR.IXC`, so native lowering is valid for BOTH
    // `signal_inexact == false` and `true` (synthesizing `IXC` via `emit_inexact_zero_dep` when
    // `strict_fp && signal_inexact`). On x86-64, `round*` always sets `MXCSR.PE`, so native
    // lowering is restricted to `!strict_fp || signal_inexact`.
    let aarch64_host = cfg!(target_arch = "aarch64");
    let use_native = caps.has_round
        && mode != FpRoundMode::NearestAway
        && (aarch64_host || !strict_fp || signal_inexact);
    let bits = if use_native {
        if strict_fp && (flavor == FpArchFlavor::X86 || (!aarch64_host && signal_inexact)) {
            let sub = is_subnormal_bits(b, a, pc);
            bail_if(b, sub, bail_blk);
        }
        let fa = to_float(b, a, prec);
        let r = match mode {
            FpRoundMode::NearestEven => b.ins().nearest(fa),
            FpRoundMode::Floor => b.ins().floor(fa),
            FpRoundMode::Ceil => b.ins().ceil(fa),
            FpRoundMode::Trunc => b.ins().trunc(fa),
            FpRoundMode::NearestAway => fa,
        };
        let r_bits = from_float(b, r, prec);
        if strict_fp && signal_inexact && aarch64_host {
            let changed = b.ins().icmp(IntCC::NotEqual, r_bits, masked_a);
            let zero_dep = emit_inexact_zero_dep(b, changed);
            b.ins().bor(r_bits, zero_dep)
        } else {
            r_bits
        }
    } else {
        if strict_fp && flavor == FpArchFlavor::X86 {
            let sub = is_subnormal_bits(b, a, pc);
            bail_if(b, sub, bail_blk);
        }
        let r = emit_pure_int_round(b, a, prec, mode);
        if strict_fp && signal_inexact {
            let changed = b.ins().icmp(IntCC::NotEqual, r, masked_a);
            let zero_dep = emit_inexact_zero_dep(b, changed);
            b.ins().bor(r, zero_dep)
        } else {
            r
        }
    };
    maybe_rv_box(b, bits, prec, flavor)
}

fn emit_scalar_minmax(
    b: &mut FunctionBuilder<'_>,
    spec: MinMaxSpec,
    a: Value,
    bv: Value,
    ctx: ScalarFpCtx,
) -> Value {
    let MinMaxSpec {
        prec,
        is_max,
        style,
        flavor,
    } = spec;
    let ScalarFpCtx {
        bail_blk,
        strict_fp,
        ..
    } = ctx;
    check_rv_nanbox(b, &[a, bv], prec, flavor, bail_blk);
    let pc = prec_consts(prec);
    let a_m = if prec == FpPrecision::F32 {
        b.ins().band_imm_s(a, 0xFFFF_FFFF)
    } else {
        a
    };
    let b_m = if prec == FpPrecision::F32 {
        b.ins().band_imm_s(bv, 0xFFFF_FFFF)
    } else {
        bv
    };
    let res = match style {
        FpMinMaxStyle::X86 => {
            if strict_fp {
                let na = is_nan_bits(b, a_m, pc);
                let nb = is_nan_bits(b, b_m, pc);
                let sa = is_subnormal_bits(b, a_m, pc);
                let sb = is_subnormal_bits(b, b_m, pc);
                let b0 = b.ins().bor(na, nb);
                let b1 = b.ins().bor(sa, sb);
                let bad = b.ins().bor(b0, b1);
                bail_if(b, bad, bail_blk);
            }
            let fa = to_float(b, a_m, prec);
            let fb = to_float(b, b_m, prec);
            let cc = if is_max {
                FloatCC::GreaterThan
            } else {
                FloatCC::LessThan
            };
            let pick_a = b.ins().fcmp(cc, fa, fb);
            b.ins().select(pick_a, a_m, b_m)
        }
        FpMinMaxStyle::IeeeNum | FpMinMaxStyle::IeeeProp => {
            let na = is_nan_bits(b, a_m, pc);
            let nb = is_nan_bits(b, b_m, pc);
            let any_nan = b.ins().bor(na, nb);
            bail_if(b, any_nan, bail_blk);
            // Pure-integer IEEE-754 totalOrder key (`-0.0 < +0.0`, zero MXCSR touch).
            let cc = if is_max {
                IntCC::SignedGreaterThan
            } else {
                IntCC::SignedLessThan
            };
            let pick_a = match prec {
                FpPrecision::F32 => {
                    let a32 = b.ins().ireduce(types::I32, a_m);
                    let b32 = b.ins().ireduce(types::I32, b_m);
                    let ma = b.ins().sshr_imm_s(a32, 31);
                    let mb = b.ins().sshr_imm_s(b32, 31);
                    let fa_m = b.ins().ushr_imm_s(ma, 1);
                    let fb_m = b.ins().ushr_imm_s(mb, 1);
                    let ka = b.ins().bxor(a32, fa_m);
                    let kb = b.ins().bxor(b32, fb_m);
                    b.ins().icmp(cc, ka, kb)
                }
                FpPrecision::F64 => {
                    let ma = b.ins().sshr_imm_s(a_m, 63);
                    let mb = b.ins().sshr_imm_s(b_m, 63);
                    let fa_m = b.ins().ushr_imm_s(ma, 1);
                    let fb_m = b.ins().ushr_imm_s(mb, 1);
                    let ka = b.ins().bxor(a_m, fa_m);
                    let kb = b.ins().bxor(b_m, fb_m);
                    b.ins().icmp(cc, ka, kb)
                }
            };
            b.ins().select(pick_a, a_m, b_m)
        }
    };
    maybe_rv_box(b, res, prec, flavor)
}

fn emit_scalar_compare(
    b: &mut FunctionBuilder<'_>,
    spec: CmpSpec,
    a: Value,
    bv: Value,
    ctx: ScalarFpCtx,
) -> Value {
    let CmpSpec {
        prec,
        predicate,
        mask_out,
        flavor,
    } = spec;
    let ScalarFpCtx {
        bail_blk,
        strict_fp,
        ..
    } = ctx;
    check_rv_nanbox(b, &[a, bv], prec, flavor, bail_blk);
    let pc = prec_consts(prec);
    let need_nan_bail = strict_fp || flavor == FpArchFlavor::Riscv64;
    if need_nan_bail {
        let na = is_nan_bits(b, a, pc);
        let nb = is_nan_bits(b, bv, pc);
        let mut bad = b.ins().bor(na, nb);
        if strict_fp {
            let sa = is_subnormal_bits(b, a, pc);
            let sb = is_subnormal_bits(b, bv, pc);
            let s_any = b.ins().bor(sa, sb);
            bad = b.ins().bor(bad, s_any);
        }
        bail_if(b, bad, bail_blk);
    }
    let fa = to_float(b, a, prec);
    let fb = to_float(b, bv, prec);
    let hit = if flavor == FpArchFlavor::Riscv64 {
        let cc = match predicate {
            2 => FloatCC::Equal,
            1 | 5 => FloatCC::LessThan,
            _ => FloatCC::LessThanOrEqual,
        };
        b.ins().fcmp(cc, fa, fb)
    } else {
        let bits = X86_CMP_LUT[usize::from(predicate & 0x0f)];
        match bits {
            0b0000 => b.ins().iconst(types::I8, 0),
            0b1111 => b.ins().iconst(types::I8, 1),
            0b0001 => b.ins().fcmp(FloatCC::LessThan, fa, fb),
            0b0010 => b.ins().fcmp(FloatCC::Equal, fa, fb),
            0b0011 => b.ins().fcmp(FloatCC::LessThanOrEqual, fa, fb),
            0b0100 => b.ins().fcmp(FloatCC::GreaterThan, fa, fb),
            0b0101 => {
                let ord = b.ins().fcmp(FloatCC::Ordered, fa, fb);
                let neq = b.ins().fcmp(FloatCC::NotEqual, fa, fb);
                b.ins().band(ord, neq)
            }
            0b0110 => b.ins().fcmp(FloatCC::GreaterThanOrEqual, fa, fb),
            0b0111 => b.ins().fcmp(FloatCC::Ordered, fa, fb),
            0b1000 => b.ins().fcmp(FloatCC::Unordered, fa, fb),
            0b1001 => b.ins().fcmp(FloatCC::UnorderedOrLessThan, fa, fb),
            0b1010 => b.ins().fcmp(FloatCC::UnorderedOrEqual, fa, fb),
            0b1011 => b.ins().fcmp(FloatCC::UnorderedOrLessThanOrEqual, fa, fb),
            0b1100 => b.ins().fcmp(FloatCC::UnorderedOrGreaterThan, fa, fb),
            0b1101 => b.ins().fcmp(FloatCC::NotEqual, fa, fb),
            _ => b.ins().fcmp(FloatCC::UnorderedOrGreaterThanOrEqual, fa, fb),
        }
    };
    let ext = b.ins().uextend(types::I64, hit);
    if mask_out { b.ins().ineg(ext) } else { ext }
}

/// Pre-check range bounds `(lo, lo_strict, hi, hi_strict)` such that any float satisfying
/// `lo (<|<=) x (<|<=) hi` is guaranteed NOT to overflow integer conversion after rounding with
/// `mode` (preventing `ROUNDSD` from polluting `MXCSR.PE` on out-of-range inputs before bailout).
fn fp_to_int_pre_bounds(
    prec: FpPrecision,
    mode: FpRoundMode,
    unsigned: bool,
    int_bits: u8,
    strict_fp: bool,
) -> (f64, bool, f64, bool) {
    const I32_MIN_F: f64 = -2_147_483_648.0;
    const I32_MAX_F: f64 = 2_147_483_647.0;
    const I32_LIM_F: f64 = 2_147_483_648.0;
    const U32_MAX_F: f64 = 4_294_967_295.0;
    const U32_LIM_F: f64 = 4_294_967_296.0;
    const I64_MIN_F: f64 = -9_223_372_036_854_775_808.0;
    const I64_LIM_F: f64 = 9_223_372_036_854_775_808.0;
    const U64_LIM_F: f64 = 18_446_744_073_709_551_616.0;

    if unsigned {
        let (lo, lo_gt) = if strict_fp {
            // Keep negative fractions on Tier-0 under `strict_fp` so unsigned saturating cvt
            // never drops `MXCSR.PE` when clamping `-0.x` to `0`.
            (0.0, false)
        } else {
            match mode {
                FpRoundMode::Trunc | FpRoundMode::Ceil => (-1.0, true),
                FpRoundMode::Floor => (0.0, false),
                FpRoundMode::NearestEven => (-0.5, false),
                FpRoundMode::NearestAway => (-0.5, true),
            }
        };
        if int_bits == 64 {
            (lo, lo_gt, U64_LIM_F, true)
        } else if prec == FpPrecision::F32 {
            (lo, lo_gt, U32_LIM_F, true)
        } else {
            match mode {
                FpRoundMode::Trunc | FpRoundMode::Floor => (lo, lo_gt, U32_LIM_F, true),
                FpRoundMode::Ceil => (lo, lo_gt, U32_MAX_F, false),
                FpRoundMode::NearestEven | FpRoundMode::NearestAway => {
                    (lo, lo_gt, U32_MAX_F + 0.5, true)
                }
            }
        }
    } else if int_bits == 64 {
        (I64_MIN_F, false, I64_LIM_F, true)
    } else if prec == FpPrecision::F32 {
        (I32_MIN_F, false, I32_LIM_F, true)
    } else {
        match mode {
            FpRoundMode::Trunc => (I32_MIN_F - 1.0, true, I32_LIM_F, true),
            FpRoundMode::Floor => (I32_MIN_F, false, I32_LIM_F, true),
            FpRoundMode::Ceil => (I32_MIN_F - 1.0, true, I32_MAX_F, false),
            FpRoundMode::NearestEven => (I32_MIN_F - 0.5, false, I32_MAX_F + 0.5, true),
            FpRoundMode::NearestAway => (I32_MIN_F - 0.5, true, I32_MAX_F + 0.5, true),
        }
    }
}

fn emit_scalar_fp_to_int(
    b: &mut FunctionBuilder<'_>,
    spec: FpToIntSpec,
    a: Value,
    ctx: ScalarFpCtx,
) -> Value {
    let FpToIntSpec {
        src_prec,
        mode,
        unsigned,
        int_bits,
        sext_32_to_64,
        flavor,
    } = spec;
    let ScalarFpCtx {
        bail_blk,
        strict_fp,
        caps,
    } = ctx;
    check_rv_nanbox(b, &[a], src_prec, flavor, bail_blk);
    let pc = prec_consts(src_prec);
    let mut bad_in = is_nan_bits(b, a, pc);
    if strict_fp {
        let sub = is_subnormal_bits(b, a, pc);
        bad_in = b.ins().bor(bad_in, sub);
    }
    bail_if(b, bad_in, bail_blk);

    let fa = to_float(b, a, src_prec);
    let (lo_val, lo_gt, hi_val, hi_lt) =
        fp_to_int_pre_bounds(src_prec, mode, unsigned, int_bits, strict_fp);
    let (lo_v, hi_v) = match src_prec {
        FpPrecision::F32 => (
            b.ins().f32const(lo_val as f32),
            b.ins().f32const(hi_val as f32),
        ),
        FpPrecision::F64 => (b.ins().f64const(lo_val), b.ins().f64const(hi_val)),
    };
    let ok_lo = b.ins().fcmp(
        if lo_gt {
            FloatCC::GreaterThan
        } else {
            FloatCC::GreaterThanOrEqual
        },
        fa,
        lo_v,
    );
    let ok_hi = b.ins().fcmp(
        if hi_lt {
            FloatCC::LessThan
        } else {
            FloatCC::LessThanOrEqual
        },
        fa,
        hi_v,
    );
    let in_range = b.ins().band(ok_lo, ok_hi);
    let oob = b.ins().icmp_imm_s(IntCC::Equal, in_range, 0);
    bail_if(b, oob, bail_blk);

    let dst_ty = if int_bits == 32 {
        types::I32
    } else {
        types::I64
    };
    let cvt = |b: &mut FunctionBuilder<'_>, fv: Value| -> Value {
        if unsigned {
            b.ins().fcvt_to_uint_sat(dst_ty, fv)
        } else {
            b.ins().fcvt_to_sint_sat(dst_ty, fv)
        }
    };

    let (int_val, synth_inexact_of) = if mode == FpRoundMode::Trunc {
        (cvt(b, fa), None)
    } else if mode != FpRoundMode::NearestAway && caps.has_round {
        let r = match mode {
            FpRoundMode::NearestEven => b.ins().nearest(fa),
            FpRoundMode::Floor => b.ins().floor(fa),
            FpRoundMode::Ceil => b.ins().ceil(fa),
            _ => fa,
        };
        // On AArch64, `frint{n,m,p}` does not set `FPSR.IXC`, and `fcvtz{s,u}(r)` on the already-
        // integral `r` also clears nothing and raises nothing; synthesize `IXC` iff `r != a`.
        let r_bits =
            (strict_fp && cfg!(target_arch = "aarch64")).then(|| from_float(b, r, src_prec));
        (cvt(b, r), r_bits)
    } else {
        // Compute truncated int `t` via hardware `cvtt*`/`fcvtz*` (setting `IXC`/`PE` iff `fa` is
        // non-integral!) and adjust by `±1` whenever pure-integer rounding moved away from `trunc`.
        let t = cvt(b, fa);
        let r_bits = emit_pure_int_round(b, a, src_prec, mode);
        let t_bits = emit_pure_int_round(b, a, src_prec, FpRoundMode::Trunc);
        let moved = b.ins().icmp(IntCC::NotEqual, r_bits, t_bits);
        let sign_v = b.ins().band_imm_s(a, pc.sign_bit as i64);
        let is_neg = b.ins().icmp_imm_s(IntCC::NotEqual, sign_v, 0);
        let pos_one = b.ins().iconst(dst_ty, 1);
        let neg_one = b.ins().iconst(dst_ty, -1);
        let zero = b.ins().iconst(dst_ty, 0);
        let step_nz = b.ins().select(is_neg, neg_one, pos_one);
        let step = b.ins().select(moved, step_nz, zero);
        (b.ins().iadd(t, step), None)
    };

    let out = if int_bits == 32 {
        if sext_32_to_64 {
            b.ins().sextend(types::I64, int_val)
        } else {
            b.ins().uextend(types::I64, int_val)
        }
    } else {
        int_val
    };
    if let Some(r_bits) = synth_inexact_of {
        let masked_a = if src_prec == FpPrecision::F32 {
            b.ins().band_imm_s(a, 0xFFFF_FFFF)
        } else {
            a
        };
        let changed = b.ins().icmp(IntCC::NotEqual, r_bits, masked_a);
        let zero_dep = emit_inexact_zero_dep(b, changed);
        b.ins().bor(out, zero_dep)
    } else {
        out
    }
}

fn emit_scalar_int_to_fp(
    b: &mut FunctionBuilder<'_>,
    dst_prec: FpPrecision,
    unsigned: bool,
    int_bits: u8,
    flavor: FpArchFlavor,
    a: Value,
) -> Value {
    let fty = match dst_prec {
        FpPrecision::F32 => types::F32,
        FpPrecision::F64 => types::F64,
    };
    let iv = if int_bits == 32 {
        b.ins().ireduce(types::I32, a)
    } else {
        a
    };
    let f = if unsigned {
        b.ins().fcvt_from_uint(fty, iv)
    } else {
        b.ins().fcvt_from_sint(fty, iv)
    };
    let bits = from_float(b, f, dst_prec);
    maybe_rv_box(b, bits, dst_prec, flavor)
}

fn emit_rv_arith(
    b: &mut FunctionBuilder<'_>,
    op: gndli_sleigh::PcodeOp,
    src_prec: FpPrecision,
    dst_prec: FpPrecision,
    a: Value,
    b_val: Option<Value>,
    ctx: ScalarFpCtx,
) -> Value {
    let ScalarFpCtx {
        bail_blk,
        strict_fp,
        ..
    } = ctx;
    if let Some(bv) = b_val {
        check_rv_nanbox(b, &[a, bv], src_prec, FpArchFlavor::Riscv64, bail_blk);
    } else {
        check_rv_nanbox(b, &[a], src_prec, FpArchFlavor::Riscv64, bail_blk);
    }
    let a_in = if src_prec == FpPrecision::F32 {
        b.ins().band_imm_s(a, 0xFFFF_FFFF)
    } else {
        a
    };
    let b_in = b_val.map(|v| {
        if src_prec == FpPrecision::F32 {
            b.ins().band_imm_s(v, 0xFFFF_FFFF)
        } else {
            v
        }
    });
    let bits = emit_float_op(
        b,
        op,
        dst_prec.bytes(),
        a_in,
        src_prec.bytes(),
        b_in,
        bail_blk,
        strict_fp,
    );
    // Even in `!strict_fp`, bail on NaN results so RISC-V canonical qNaN (`0x7FC0_0000` /
    // `0x7FF8_0000_0000_0000`) matches Tier-0 bit-for-bit on x86 hosts.
    if !strict_fp {
        let nan_out = is_nan_bits(b, bits, prec_consts(dst_prec));
        bail_if(b, nan_out, bail_blk);
    }
    maybe_rv_box(b, bits, dst_prec, FpArchFlavor::Riscv64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cranelift_codegen::Context;
    use cranelift_codegen::control::ControlPlane;
    use cranelift_codegen::ir::{AbiParam, Signature, UserFuncName};
    use cranelift_codegen::settings::{self, Configurable};
    use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

    #[test]
    fn host_fp_caps_disabled_emits_zero_libcall_relocs() {
        let mut fb = settings::builder();
        fb.set("is_pic", "true").expect("pic");
        fb.set("use_colocated_libcalls", "false").expect("coloc");
        let isa = cranelift_native::builder()
            .expect("native isa")
            .finish(settings::Flags::new(fb))
            .expect("finish isa");
        let mut ctx = Context::new();
        let mut sig = Signature::new(isa.default_call_conv());
        sig.params.extend([
            AbiParam::new(types::I64),
            AbiParam::new(types::I64),
            AbiParam::new(types::I64),
        ]);
        sig.returns.push(AbiParam::new(types::I64));
        ctx.func.name = UserFuncName::user(0, 1);
        ctx.func.signature = sig;
        let mut fb_ctx = FunctionBuilderContext::new();
        let no_caps = HostFpCaps {
            has_fma: false,
            has_round: false,
            has_simd128: true,
        };
        {
            let mut b = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
            let entry = b.create_block();
            b.append_block_params_for_function_params(entry);
            let bail = b.create_block();
            b.switch_to_block(entry);
            let p = b.block_params(entry).to_vec();
            let ctx = ScalarFpCtx {
                bail_blk: Some(bail),
                strict_fp: true,
                caps: no_caps,
            };
            let r1 = emit_float_ext_op(
                &mut b,
                FloatExtKind::Round {
                    prec: FpPrecision::F64,
                    mode: FpRoundMode::NearestEven,
                    signal_inexact: false,
                    flavor: FpArchFlavor::Aarch64,
                },
                8,
                ScalarFpOps {
                    a: p[0],
                    b: None,
                    c: None,
                },
                ctx,
            );
            let r2 = emit_float_ext_op(
                &mut b,
                FloatExtKind::Fma {
                    prec: FpPrecision::F64,
                    neg_prod: false,
                    neg_addend: false,
                    flavor: FpArchFlavor::X86,
                },
                8,
                ScalarFpOps {
                    a: r1,
                    b: Some(p[1]),
                    c: Some(p[2]),
                },
                ctx,
            );
            b.ins().return_(&[r2]);
            b.switch_to_block(bail);
            let z = b.ins().iconst(types::I64, 0);
            b.ins().return_(&[z]);
            b.seal_all_blocks();
            b.finalize(isa.frontend_config());
        }
        let mut ctrl = ControlPlane::default();
        ctx.compile(&*isa, &mut ctrl).expect("compile");
        let code = ctx.compiled_code().expect("compiled");
        for r in code.buffer.relocs() {
            assert!(
                matches!(r.target, cranelift_codegen::RelocTarget::Label(_)),
                "unexpected external LibCall relocation when HostFpCaps disabled: {:?}",
                r.target
            );
        }
    }
}
