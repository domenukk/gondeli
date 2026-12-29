// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exact scalar IEEE-754 `f32`/`f64` P-Code lowering for Tier-2 Cranelift.
//!
//! Only enabled when the active guest [`gndli_emu::FpConfig`] uses round-to-nearest-even with
//! `ftz = daz = default_nan = false`. Any NaN operand on comparisons/conversions, NaN result on
//! arithmetic/sqrt, or out-of-range `FloatTrunc` bails out cleanly to Tier-0 (`rustc_apfloat`)
//! at the instruction boundary so NaN payload canonicalization and sticky exception flags stay
//! bit-exact. On `x86_64` hosts, [`MxcsrGuard`] isolates host `MXCSR` to `0x1F80` (all traps
//! masked, RNE, DAZ=0, FTZ=0, cleared sticky bits) around `invoke_jit_entry` and folds all 6
//! IEEE-754 sticky bits (including `DENORMAL`) back into `CpuState::fp.flags`.

use gndli_sleigh::PcodeOp;

use crate::pcode_opt::{
    LowerPolicy, OptOp, UniqueComponent, is_scalar_size, map_dest, map_operand,
};

/// Lowers a supported scalar IEEE-754 `f32`/`f64` [`gndli_sleigh::PcodeInst`] into [`OptOp::Float`]
/// when `policy.allow_float` is enabled.
pub(crate) fn try_lower_float_op(
    pinst: &gndli_sleigh::PcodeInst,
    isa: &gndli_sleigh::IsaInfo,
    comps: &[UniqueComponent],
    policy: LowerPolicy,
    min_regs: &mut usize,
) -> Option<Result<OptOp, &'static str>> {
    if !policy.allow_float || pinst.inputs.is_empty() || pinst.inputs.len() > 2 {
        return None;
    }
    let out_vn = pinst.output?;
    let lhs_vn = pinst.inputs[0];
    if !is_supported_float_op(
        pinst.op,
        lhs_vn.size,
        pinst.inputs.get(1).map(|v| v.size),
        out_vn.size,
    ) {
        return None;
    }
    let dst = match map_dest(out_vn, isa, comps, min_regs) {
        Ok(d) => d,
        Err(reason) => return Some(Err(reason)),
    };
    let lhs = match map_operand(lhs_vn, isa, comps, min_regs) {
        Ok(v) => v,
        Err(reason) => return Some(Err(reason)),
    };
    let rhs = if let Some(&rv) = pinst.inputs.get(1) {
        match map_operand(rv, isa, comps, min_regs) {
            Ok(v) => Some(v),
            Err(reason) => return Some(Err(reason)),
        }
    } else {
        None
    };
    Some(Ok(OptOp::Float {
        op: pinst.op,
        dst,
        lhs,
        rhs,
    }))
}

/// Returns `true` when `op` is a scalar `f32`/`f64` floating-point P-Code op supported by Tier-2
/// lowering for the given operand byte widths.
#[inline]
#[must_use]
pub(crate) const fn is_supported_float_op(
    op: PcodeOp,
    lhs_size: u32,
    rhs_size: Option<u32>,
    dst_size: u32,
) -> bool {
    const fn is_f32_or_f64(s: u32) -> bool {
        s == 4 || s == 8
    }
    match op {
        PcodeOp::FloatNeg | PcodeOp::FloatAbs | PcodeOp::FloatSqrt => {
            rhs_size.is_none() && is_f32_or_f64(lhs_size) && dst_size == lhs_size
        }
        PcodeOp::FloatNaN => {
            rhs_size.is_none() && is_f32_or_f64(lhs_size) && is_scalar_size(dst_size)
        }
        PcodeOp::FloatAdd | PcodeOp::FloatSub | PcodeOp::FloatMult | PcodeOp::FloatDiv => {
            matches!(rhs_size, Some(r) if r == lhs_size)
                && is_f32_or_f64(lhs_size)
                && dst_size == lhs_size
        }
        PcodeOp::FloatEqual
        | PcodeOp::FloatNotEqual
        | PcodeOp::FloatLess
        | PcodeOp::FloatLessEqual => {
            matches!(rhs_size, Some(r) if r == lhs_size)
                && is_f32_or_f64(lhs_size)
                && is_scalar_size(dst_size)
        }
        PcodeOp::FloatInt2Float => {
            rhs_size.is_none() && is_scalar_size(lhs_size) && is_f32_or_f64(dst_size)
        }
        PcodeOp::FloatFloat2Float => {
            rhs_size.is_none() && is_f32_or_f64(lhs_size) && is_f32_or_f64(dst_size)
        }
        PcodeOp::FloatTrunc => {
            rhs_size.is_none() && is_f32_or_f64(lhs_size) && is_scalar_size(dst_size)
        }
        _ => false,
    }
}

/// Returns `true` if Tier-2 lowering of `op` may branch to `bail_blk` (e.g. NaN or `FloatTrunc`
/// range overflow) and therefore needs instruction-atomic undo slots.
#[inline]
#[must_use]
pub(crate) const fn float_may_bail_for(op: PcodeOp, strict_fp: bool) -> bool {
    match op {
        PcodeOp::FloatNeg | PcodeOp::FloatAbs | PcodeOp::FloatNaN | PcodeOp::FloatInt2Float => {
            false
        }
        PcodeOp::FloatEqual
        | PcodeOp::FloatNotEqual
        | PcodeOp::FloatLess
        | PcodeOp::FloatLessEqual
        | PcodeOp::FloatAdd
        | PcodeOp::FloatSub
        | PcodeOp::FloatMult
        | PcodeOp::FloatDiv
        | PcodeOp::FloatSqrt => strict_fp,
        _ => true,
    }
}

/// Returns `true` if Tier-2 lowering of `op` may bail under strict softfloat semantics.
#[inline]
#[must_use]
pub(crate) const fn float_may_bail(op: PcodeOp) -> bool {
    float_may_bail_for(op, true)
}

/// Returns `true` if `op` can set sticky [`gndli_emu::FpFlags`] in strict mode (and therefore must
/// not be dead-store eliminated even when its destination value is unused).
#[inline]
#[must_use]
pub(crate) const fn float_touches_flags(op: PcodeOp) -> bool {
    !matches!(
        op,
        PcodeOp::FloatNeg | PcodeOp::FloatAbs | PcodeOp::FloatNaN
    )
}

/// Returns `true` when `fp` permits Tier-2 native scalar IEEE-754 lowering on this host.
///
/// When `strict_softfloat` is `true`, only `x86_64` hosts qualify because `MXCSR.DE` tracks
/// subnormal inputs even with `DAZ=0`/`FTZ=0` (whereas `aarch64` `FPSR.IDC` only fires when
/// `FZ=1`).
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
#[inline]
#[must_use]
pub(crate) const fn fp_config_allows_jit(fp: gndli_emu::FpConfig) -> bool {
    matches!(fp.rounding_mode, gndli_emu::RoundingMode::NearestTiesToEven)
        && !fp.ftz
        && !fp.daz
        && !fp.default_nan
        && (cfg!(target_arch = "x86_64") || !fp.strict_softfloat)
}

/// RAII-style `MXCSR` isolation guard for capturing exact IEEE-754 sticky exception flags during
/// Tier-2 execution on `x86_64` hosts without perturbing the host thread's `MXCSR`.
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) struct MxcsrGuard {
    #[cfg(target_arch = "x86_64")]
    active: bool,
    #[cfg(target_arch = "x86_64")]
    saved: u32,
}

#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
impl MxcsrGuard {
    /// Saves the host thread's `MXCSR` and switches to `0x1F80` (all traps masked, RNE, DAZ=0,
    /// FTZ=0, sticky bits cleared) when `active` is `true`. When `strict_fp` is `false` and the
    /// host `MXCSR` control bits already equal `0x1F80`, skips `ldmxcsr` pipeline flushes.
    #[inline]
    pub(crate) fn enter(active: bool, strict_fp: bool) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            const DEFAULT_MXCSR: u32 = 0x1F80;
            const MXCSR_CTRL_MASK: u32 = 0xFFC0;
            if !active {
                return Self {
                    active: false,
                    saved: DEFAULT_MXCSR,
                };
            }
            let mut saved = 0u32;
            // SAFETY: SSE2 `stmxcsr` is baseline on every `x86_64` CPU and writes a stack `u32`.
            unsafe {
                core::arch::asm!(
                    "stmxcsr [{s}]",
                    s = in(reg) &raw mut saved,
                    options(nostack, preserves_flags),
                );
            }
            if !strict_fp && (saved & MXCSR_CTRL_MASK) == DEFAULT_MXCSR {
                return Self {
                    active: false,
                    saved,
                };
            }
            let init = DEFAULT_MXCSR;
            // SAFETY: SSE2 `ldmxcsr` is baseline on every `x86_64` CPU; `saved` is restored in
            // `finish` / `Drop`.
            unsafe {
                core::arch::asm!(
                    "ldmxcsr [{i}]",
                    i = in(reg) &raw const init,
                    options(nostack, preserves_flags),
                );
            }
            Self {
                active: true,
                saved,
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ignored = (active, strict_fp);
            Self {}
        }
    }

    /// Reads sticky bits raised since [`Self::enter`], restores the host thread's `MXCSR`, and
    /// returns the corresponding [`gndli_emu::FpFlags`].
    #[inline]
    pub(crate) fn finish(self) -> gndli_emu::FpFlags {
        #[cfg(target_arch = "x86_64")]
        {
            let mut guard = self;
            if !guard.active {
                return gndli_emu::FpFlags::empty();
            }
            guard.active = false;
            let mut post = 0u32;
            let saved = guard.saved;
            // SAFETY: `stmxcsr`/`ldmxcsr` operate on valid stack-aligned `u32` locals on `x86_64`.
            unsafe {
                core::arch::asm!(
                    "stmxcsr [{p}]",
                    "ldmxcsr [{s}]",
                    p = in(reg) &raw mut post,
                    s = in(reg) &raw const saved,
                    options(nostack, preserves_flags),
                );
            }
            mxcsr_sticky_to_fp_flags(post)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ignored = self;
            gndli_emu::FpFlags::empty()
        }
    }
}

#[cfg(all(
    feature = "cit-runtime",
    target_arch = "x86_64",
    not(target_family = "wasm")
))]
impl Drop for MxcsrGuard {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let saved = self.saved;
            // SAFETY: restores the host thread's prior `MXCSR` on early return/unwind.
            unsafe {
                core::arch::asm!(
                    "ldmxcsr [{s}]",
                    s = in(reg) &raw const saved,
                    options(nostack, preserves_flags),
                );
            }
        }
    }
}

#[cfg(all(
    feature = "cit-runtime",
    target_arch = "x86_64",
    not(target_family = "wasm")
))]
#[inline]
fn mxcsr_sticky_to_fp_flags(mxcsr: u32) -> gndli_emu::FpFlags {
    use gndli_emu::FpFlags;
    let mut flags = FpFlags::empty();
    if (mxcsr & (1 << 0)) != 0 {
        flags |= FpFlags::INVALID_OP;
    }
    if (mxcsr & (1 << 1)) != 0 {
        flags |= FpFlags::DENORMAL;
    }
    if (mxcsr & (1 << 2)) != 0 {
        flags |= FpFlags::DIV_BY_ZERO;
    }
    if (mxcsr & (1 << 3)) != 0 {
        flags |= FpFlags::OVERFLOW;
    }
    if (mxcsr & (1 << 4)) != 0 {
        flags |= FpFlags::UNDERFLOW;
    }
    if (mxcsr & (1 << 5)) != 0 {
        flags |= FpFlags::INEXACT;
    }
    flags
}

/// Emits Cranelift IR for a validated scalar IEEE-754 `f32`/`f64` operation, returning the raw
/// zero-extended `I64` bit pattern (or boolean `0`/`1` for comparisons/`FloatNaN`).
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
// HYGIENE: internal Cranelift lowering entry takes scalar operands and strict-flag mode directly
#[expect(clippy::too_many_arguments)]
pub(crate) fn emit_float_op(
    b: &mut cranelift_frontend::FunctionBuilder<'_>,
    op: PcodeOp,
    dst_size: u8,
    lhs: cranelift_codegen::ir::Value,
    lhs_size: u8,
    rhs: Option<cranelift_codegen::ir::Value>,
    bail_blk: Option<cranelift_codegen::ir::Block>,
    strict_fp: bool,
) -> cranelift_codegen::ir::Value {
    use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
    use cranelift_codegen::ir::{Endianness, InstBuilder, MemFlagsData, Value, types};

    use crate::tier2_alu::{mask_val, sext_val};

    let bc_flags = MemFlagsData::new().with_endianness(Endianness::Little);
    let to_float = |b: &mut cranelift_frontend::FunctionBuilder<'_>, v: Value, sz: u8| -> Value {
        if sz == 4 {
            let v32 = b.ins().ireduce(types::I32, v);
            b.ins().bitcast(types::F32, bc_flags, v32)
        } else {
            b.ins().bitcast(types::F64, bc_flags, v)
        }
    };
    let from_float = |b: &mut cranelift_frontend::FunctionBuilder<'_>, v: Value, sz: u8| -> Value {
        if sz == 4 {
            let v32 = b.ins().bitcast(types::I32, bc_flags, v);
            b.ins().uextend(types::I64, v32)
        } else {
            b.ins().bitcast(types::I64, bc_flags, v)
        }
    };
    struct FmtConsts {
        abs_mask: u64,
        exp_mask: u64,
        mant_bits: i64,
        max_exp: i64,
        bias: i64,
    }
    let fmt_consts = |sz: u8| -> FmtConsts {
        if sz == 4 {
            FmtConsts {
                abs_mask: 0x7FFF_FFFF,
                exp_mask: 0x7F80_0000,
                mant_bits: 23,
                max_exp: 0xFF,
                bias: 127,
            }
        } else {
            FmtConsts {
                abs_mask: 0x7FFF_FFFF_FFFF_FFFF,
                exp_mask: 0x7FF0_0000_0000_0000,
                mant_bits: 52,
                max_exp: 0x7FF,
                bias: 1023,
            }
        }
    };
    let bail_if = |b: &mut cranelift_frontend::FunctionBuilder<'_>, cond: Value| {
        if let Some(target) = bail_blk {
            let ok_blk = b.create_block();
            b.ins().brif(cond, target, &[], ok_blk, &[]);
            b.switch_to_block(ok_blk);
        }
    };
    // Integer NaN check (never touches `MXCSR.DE` on exact subnormal results, unlike `ucomisd`).
    let bail_if_nan_bits =
        |b: &mut cranelift_frontend::FunctionBuilder<'_>, bits: Value, sz: u8| {
            let fc = fmt_consts(sz);
            let abs_v = b.ins().band_imm_s(bits, fc.abs_mask as i64);
            let is_nan = b
                .ins()
                .icmp_imm_s(IntCC::UnsignedGreaterThan, abs_v, fc.exp_mask as i64);
            bail_if(b, is_nan);
        };
    let is_subnormal_bits =
        |b: &mut cranelift_frontend::FunctionBuilder<'_>, bits: Value, sz: u8| -> Value {
            let fc = fmt_consts(sz);
            let min_norm_minus_1 = (1i64 << fc.mant_bits) - 1;
            let abs_v = b.ins().band_imm_s(bits, fc.abs_mask as i64);
            let m1 = b.ins().iadd_imm_s(abs_v, -1);
            b.ins()
                .icmp_imm_s(IntCC::UnsignedLessThan, m1, min_norm_minus_1)
        };
    let exp_field =
        |b: &mut cranelift_frontend::FunctionBuilder<'_>, bits: Value, sz: u8| -> Value {
            let fc = fmt_consts(sz);
            let shr = b.ins().ushr_imm_s(bits, fc.mant_bits);
            b.ins().band_imm_s(shr, fc.max_exp)
        };

    match op {
        PcodeOp::FloatNeg => {
            let sign = if lhs_size == 4 {
                1u64 << 31
            } else {
                1u64 << 63
            };
            let flipped = b.ins().bxor_imm_s(lhs, sign as i64);
            mask_val(b, flipped, dst_size)
        }
        PcodeOp::FloatAbs => {
            let keep = if lhs_size == 4 {
                0x7FFF_FFFFu64
            } else {
                0x7FFF_FFFF_FFFF_FFFFu64
            };
            let cleared = b.ins().band_imm_s(lhs, keep as i64);
            mask_val(b, cleared, dst_size)
        }
        PcodeOp::FloatNaN => {
            let (abs_mask, exp_mask) = if lhs_size == 4 {
                (0x7FFF_FFFFu64, 0x7F80_0000u64)
            } else {
                (0x7FFF_FFFF_FFFF_FFFFu64, 0x7FF0_0000_0000_0000u64)
            };
            let abs_v = b.ins().band_imm_s(lhs, abs_mask as i64);
            let is_nan = b
                .ins()
                .icmp_imm_s(IntCC::UnsignedGreaterThan, abs_v, exp_mask as i64);
            b.ins().uextend(types::I64, is_nan)
        }
        PcodeOp::FloatAdd | PcodeOp::FloatSub | PcodeOp::FloatMult | PcodeOp::FloatDiv => {
            let rhs_v = rhs.unwrap_or(lhs);
            if strict_fp && matches!(op, PcodeOp::FloatMult | PcodeOp::FloatDiv) {
                // Guard before executing `mul`/`div` so `x86_64` SSE2 tininess-before-rounding
                // (`UNDERFLOW` at `MIN_POSITIVE`) and `fdiv(subnormal, 0)` (`DENORMAL`) never
                // diverge from `rustc_apfloat` (which detects tininess after rounding and checks
                // `DENORMAL` prior to divide-by-zero).
                let bias = fmt_consts(lhs_size).bias;
                let ea = exp_field(b, lhs, lhs_size);
                let eb = exp_field(b, rhs_v, lhs_size);
                let sa = is_subnormal_bits(b, lhs, lhs_size);
                let sb = is_subnormal_bits(b, rhs_v, lhs_size);
                let sub_any = b.ins().bor(sa, sb);
                let a_nz = b.ins().icmp_imm_s(IntCC::NotEqual, ea, 0);
                let b_nz = b.ins().icmp_imm_s(IntCC::NotEqual, eb, 0);
                let tiny = if op == PcodeOp::FloatMult {
                    let both_nz = b.ins().band(a_nz, b_nz);
                    let sum = b.ins().iadd(ea, eb);
                    let low = b
                        .ins()
                        .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, sum, bias + 1);
                    b.ins().band(both_nz, low)
                } else {
                    let b_zero = b.ins().icmp_imm_s(IntCC::Equal, eb, 0);
                    let lhs_e = b.ins().iadd_imm_s(ea, bias);
                    let rhs_e = b.ins().iadd_imm_s(eb, 1);
                    let low = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, lhs_e, rhs_e);
                    let low_nz = b.ins().band(a_nz, low);
                    b.ins().bor(b_zero, low_nz)
                };
                let guard = b.ins().bor(sub_any, tiny);
                bail_if(b, guard);
            }
            let fa = to_float(b, lhs, lhs_size);
            let fb = to_float(b, rhs_v, lhs_size);
            let res = match op {
                PcodeOp::FloatAdd => b.ins().fadd(fa, fb),
                PcodeOp::FloatSub => b.ins().fsub(fa, fb),
                PcodeOp::FloatMult => b.ins().fmul(fa, fb),
                _ => b.ins().fdiv(fa, fb),
            };
            let bits = from_float(b, res, dst_size);
            if strict_fp {
                bail_if_nan_bits(b, bits, dst_size);
            }
            bits
        }
        PcodeOp::FloatSqrt => {
            let fa = to_float(b, lhs, lhs_size);
            let res = b.ins().sqrt(fa);
            let bits = from_float(b, res, dst_size);
            if strict_fp {
                bail_if_nan_bits(b, bits, dst_size);
            }
            bits
        }
        PcodeOp::FloatEqual
        | PcodeOp::FloatNotEqual
        | PcodeOp::FloatLess
        | PcodeOp::FloatLessEqual => {
            let rhs_v = rhs.unwrap_or(lhs);
            if strict_fp {
                let fc = fmt_consts(lhs_size);
                let na = b.ins().band_imm_s(lhs, fc.abs_mask as i64);
                let nb = b.ins().band_imm_s(rhs_v, fc.abs_mask as i64);
                let a_nan = b
                    .ins()
                    .icmp_imm_s(IntCC::UnsignedGreaterThan, na, fc.exp_mask as i64);
                let b_nan = b
                    .ins()
                    .icmp_imm_s(IntCC::UnsignedGreaterThan, nb, fc.exp_mask as i64);
                let any_nan = b.ins().bor(a_nan, b_nan);
                // Bail before `fcmp` on NaN so `INVALID_OP` and `DENORMAL` match `rustc_apfloat`.
                bail_if(b, any_nan);
            }
            let fa = to_float(b, lhs, lhs_size);
            let fb = to_float(b, rhs_v, lhs_size);
            let cc = match op {
                PcodeOp::FloatEqual => FloatCC::Equal,
                PcodeOp::FloatNotEqual => FloatCC::NotEqual,
                PcodeOp::FloatLess => FloatCC::LessThan,
                _ => FloatCC::LessThanOrEqual,
            };
            let cmp = b.ins().fcmp(cc, fa, fb);
            b.ins().uextend(types::I64, cmp)
        }
        PcodeOp::FloatInt2Float => {
            let dst_ty = if dst_size == 4 {
                types::F32
            } else {
                types::F64
            };
            let s = sext_val(b, lhs, lhs_size);
            let f = if lhs_size <= 4 {
                let s32 = b.ins().ireduce(types::I32, s);
                b.ins().fcvt_from_sint(dst_ty, s32)
            } else {
                b.ins().fcvt_from_sint(dst_ty, s)
            };
            from_float(b, f, dst_size)
        }
        PcodeOp::FloatFloat2Float => {
            if strict_fp && lhs_size == 8 && dst_size == 4 {
                // Bail on nonzero `f64` values with `|x| < 2^-125` (`exp <= 898`) so `fdemote`
                // cannot diverge on `f32` tininess-before-rounding (`2^-126`).
                let abs_v = b.ins().band_imm_s(lhs, 0x7FFF_FFFF_FFFF_FFFFu64 as i64);
                let nz = b.ins().icmp_imm_s(IntCC::NotEqual, abs_v, 0);
                let tiny = b.ins().icmp_imm_s(
                    IntCC::UnsignedLessThan,
                    abs_v,
                    0x3820_0000_0000_0000u64 as i64,
                );
                let guard = b.ins().band(nz, tiny);
                bail_if(b, guard);
            }
            if lhs_size == dst_size {
                bail_if_nan_bits(b, lhs, lhs_size);
                if strict_fp {
                    // Match `rustc_apfloat`'s `apply_daz` `DENORMAL` flag on same-width conversion.
                    let sub = is_subnormal_bits(b, lhs, lhs_size);
                    bail_if(b, sub);
                }
                mask_val(b, lhs, dst_size)
            } else {
                let fa = to_float(b, lhs, lhs_size);
                let res = if dst_size == 8 {
                    b.ins().fpromote(types::F64, fa)
                } else {
                    b.ins().fdemote(types::F32, fa)
                };
                let bits = from_float(b, res, dst_size);
                bail_if_nan_bits(b, bits, dst_size);
                bits
            }
        }
        PcodeOp::FloatTrunc => {
            let fa = to_float(b, lhs, lhs_size);
            let (lo_bound, hi_bound): (f64, f64) = match dst_size {
                1 => (-128.0, 128.0),
                2 => (-32_768.0, 32_768.0),
                4 => (-2_147_483_648.0, 2_147_483_648.0),
                _ => (-9_223_372_036_854_775_808.0, 9_223_372_036_854_775_808.0),
            };
            let (lo_v, hi_v) = if lhs_size == 4 {
                (
                    b.ins().f32const(lo_bound as f32),
                    b.ins().f32const(hi_bound as f32),
                )
            } else {
                (b.ins().f64const(lo_bound), b.ins().f64const(hi_bound))
            };
            let ge_lo = b.ins().fcmp(FloatCC::GreaterThanOrEqual, fa, lo_v);
            let lt_hi = b.ins().fcmp(FloatCC::LessThan, fa, hi_v);
            let in_range = b.ins().band(ge_lo, lt_hi);
            if let Some(target) = bail_blk {
                let ok_blk = b.create_block();
                b.ins().brif(in_range, ok_blk, &[], target, &[]);
                b.switch_to_block(ok_blk);
            }
            let raw = if dst_size <= 4 {
                let i32_v = b.ins().fcvt_to_sint_sat(types::I32, fa);
                b.ins().uextend(types::I64, i32_v)
            } else {
                b.ins().fcvt_to_sint_sat(types::I64, fa)
            };
            mask_val(b, raw, dst_size)
        }
        _ => b.ins().iconst(types::I64, 0),
    }
}
