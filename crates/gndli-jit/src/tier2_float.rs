// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exact scalar IEEE-754 `f32`/`f64` P-Code lowering for Tier-2 Cranelift.
//!
//! Only enabled when the active guest [`gndli_emu::FpConfig`] uses round-to-nearest-even with
//! `ftz = daz = default_nan = false`. Any NaN operand on comparisons/conversions, NaN result on
//! arithmetic/sqrt, or out-of-range `FloatTrunc` bails out cleanly to Tier-0 (`rustc_apfloat`)
//! at the instruction boundary so NaN payload canonicalization and sticky exception flags stay
//! bit-exact. On `x86_64` (`MXCSR`) and `aarch64` (`FPCR`/`FPSR`) hosts, [`MxcsrGuard`] isolates
//! host FP control to default RNE with traps masked and `FTZ=DAZ=DN=0` around `invoke_jit_entry`
//! and folds sticky exception flags back into `CpuState::fp.flags`.

use gndli_core::ArchId;
use gndli_sleigh::PcodeOp;

use crate::pcode_opt::{
    LowerPolicy, OptOp, UniqueComponent, is_scalar_size, map_dest, map_operand,
};

/// Returns `true` when Ghidra 12.2 `x86`/`x86-64` P-Code for `(op, mnemonic)` relies on a Tier-0
/// architectural fixup (missing 32->64 GPR zero-extension on `VCVTT{SS,SD}2SI`, bare truncation on
/// `CVTP{S,D}2DQ`, missing `FloatTrunc` on `VCVTSD2SI`, swapped `VSQRT{SS,SD}` operands, scalar
/// VEX upper-lane preservation, or fused FMA3) and must bail out of Tier-2 and Wasm JIT lowering.
#[inline]
pub(crate) fn x86_float_needs_tier0(arch: ArchId, op: PcodeOp, mnemonic: &str) -> bool {
    if !matches!(arch, ArchId::X86 | ArchId::X86_64) {
        return false;
    }
    match op {
        PcodeOp::FloatTrunc => [
            "VCVTTSS2SI",
            "VCVTTSD2SI",
            "VCVTSS2SI",
            "VCVTSD2SI",
            "CVTPS2DQ",
            "CVTPD2DQ",
        ]
        .iter()
        .any(|k| mnemonic.eq_ignore_ascii_case(k)),
        PcodeOp::FloatSqrt => {
            mnemonic.eq_ignore_ascii_case("VSQRTSS") || mnemonic.eq_ignore_ascii_case("VSQRTSD")
        }
        PcodeOp::FloatAdd | PcodeOp::FloatSub | PcodeOp::FloatMult => {
            mnemonic
                .get(..3)
                .is_some_and(|p| p.eq_ignore_ascii_case("VFM"))
                || mnemonic
                    .get(..4)
                    .is_some_and(|p| p.eq_ignore_ascii_case("VFNM"))
                || ["VADDSS", "VADDSD", "VSUBSS", "VSUBSD", "VMULSS", "VMULSD"]
                    .iter()
                    .any(|k| mnemonic.eq_ignore_ascii_case(k))
        }
        PcodeOp::FloatRound => mnemonic.eq_ignore_ascii_case("VCVTSD2SI"),
        _ => false,
    }
}

/// Lowers a supported scalar IEEE-754 `f32`/`f64` [`gndli_sleigh::PcodeInst`] into [`OptOp::Float`]
/// when `policy.allow_float` is enabled.
pub(crate) fn try_lower_float_op(
    pinst: &gndli_sleigh::PcodeInst,
    mnemonic: &str,
    isa: &gndli_sleigh::IsaInfo,
    comps: &[UniqueComponent],
    policy: LowerPolicy,
    min_regs: &mut usize,
) -> Option<Result<OptOp, &'static str>> {
    if !policy.allow_float || pinst.inputs.is_empty() || pinst.inputs.len() > 2 {
        return None;
    }
    if x86_float_needs_tier0(isa.arch, pinst.op, mnemonic) {
        return Some(Err("x86 float op requires Tier-0 fixup"));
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
/// Both `x86_64` (`MXCSR`) and `aarch64` (`FPCR`/`FPSR`) support exact sticky exception-flag
/// tracking in `strict_softfloat` mode (`aarch64` bails subnormal inputs to Tier-0 so
/// `FpFlags::DENORMAL` remains bit-exact even with `FPCR.FZ = 0`).
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
#[inline]
#[must_use]
pub(crate) const fn fp_config_allows_jit(fp: gndli_emu::FpConfig) -> bool {
    matches!(fp.rounding_mode, gndli_emu::RoundingMode::NearestTiesToEven)
        && !fp.ftz
        && !fp.daz
        && !fp.default_nan
        && (cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) || !fp.strict_softfloat)
}

/// ARMv8 `FPCR` control bits that must be cleared for IEEE-754 RNE with traps masked (`AHP=0`,
/// `DN=0`, `FZ=0`, `RMode=00`, `FZ16=0`, `IDE/IXE/UFE/OFE/DZE/IOE=0`, `NEP/AH/FIZ=0`).
#[cfg(all(
    feature = "cit-runtime",
    target_arch = "aarch64",
    not(target_family = "wasm")
))]
const AARCH64_FPCR_CLEAR_MASK: u64 =
    (1 << 26) | (1 << 25) | (1 << 24) | (0b11 << 22) | (1 << 19) | (1 << 15) | (0x1F << 8) | 0b111;

/// ARMv8 `FPSR` sticky exception bits (`IOC=0`, `DZC=1`, `OFC=2`, `UFC=3`, `IXC=4`, `IDC=7`).
#[cfg(all(
    feature = "cit-runtime",
    target_arch = "aarch64",
    not(target_family = "wasm")
))]
const AARCH64_FPSR_STICKY_MASK: u64 = 0x9F;

/// RAII-style FP control/status isolation guard (`MXCSR` on `x86_64`, `FPCR`/`FPSR` on `aarch64`)
/// for capturing exact IEEE-754 sticky exception flags during Tier-2 execution without perturbing
/// the host thread's FP environment.
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) struct MxcsrGuard {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    active: bool,
    #[cfg(target_arch = "x86_64")]
    saved: u32,
    #[cfg(target_arch = "aarch64")]
    fpcr_dirty: bool,
    #[cfg(target_arch = "aarch64")]
    track_fpsr: bool,
    #[cfg(target_arch = "aarch64")]
    saved_fpcr: u64,
    #[cfg(target_arch = "aarch64")]
    saved_fpsr: u64,
}

#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
impl MxcsrGuard {
    /// Saves the host thread's FP control/status state and switches to IEEE-754 default RNE (traps
    /// masked, `FTZ=DAZ=DN=0`, cleared sticky bits) when `active` is `true`. When `strict_fp` is
    /// `false` and the host control bits already match defaults, skips control-register writes.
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
        #[cfg(target_arch = "aarch64")]
        {
            if !active {
                return Self {
                    active: false,
                    fpcr_dirty: false,
                    track_fpsr: false,
                    saved_fpcr: 0,
                    saved_fpsr: 0,
                };
            }
            let saved_fpcr: u64;
            // SAFETY: EL0 `mrs fpcr` is baseline on every AArch64 CPU.
            unsafe {
                core::arch::asm!(
                    "mrs {fpcr}, fpcr",
                    fpcr = out(reg) saved_fpcr,
                    options(nostack, preserves_flags),
                );
            }
            let fpcr_dirty = (saved_fpcr & AARCH64_FPCR_CLEAR_MASK) != 0;
            if !strict_fp && !fpcr_dirty {
                return Self {
                    active: false,
                    fpcr_dirty: false,
                    track_fpsr: false,
                    saved_fpcr,
                    saved_fpsr: 0,
                };
            }
            if fpcr_dirty {
                let init_fpcr = saved_fpcr & !AARCH64_FPCR_CLEAR_MASK;
                // SAFETY: EL0 `msr fpcr` is baseline on every AArch64 CPU; `saved_fpcr` is
                // restored in `finish` / `Drop`.
                unsafe {
                    core::arch::asm!(
                        "msr fpcr, {fpcr}",
                        fpcr = in(reg) init_fpcr,
                        options(nostack, preserves_flags),
                    );
                }
            }
            let saved_fpsr: u64;
            if strict_fp {
                // SAFETY: EL0 `mrs fpsr` is baseline on every AArch64 CPU.
                unsafe {
                    core::arch::asm!(
                        "mrs {fpsr}, fpsr",
                        fpsr = out(reg) saved_fpsr,
                        options(nostack, preserves_flags),
                    );
                }
                if (saved_fpsr & AARCH64_FPSR_STICKY_MASK) != 0 {
                    let init_fpsr = saved_fpsr & !AARCH64_FPSR_STICKY_MASK;
                    // SAFETY: EL0 `msr fpsr` clears sticky exception bits; `saved_fpsr` is
                    // restored in `finish` / `Drop`.
                    unsafe {
                        core::arch::asm!(
                            "msr fpsr, {fpsr}",
                            fpsr = in(reg) init_fpsr,
                            options(nostack, preserves_flags),
                        );
                    }
                }
            } else {
                saved_fpsr = 0;
            }
            Self {
                active: true,
                fpcr_dirty,
                track_fpsr: strict_fp,
                saved_fpcr,
                saved_fpsr,
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ignored = (active, strict_fp);
            Self {}
        }
    }

    /// Reads sticky bits raised since [`Self::enter`], restores the host thread's FP control and
    /// status registers, and returns the corresponding [`gndli_emu::FpFlags`].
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
        #[cfg(target_arch = "aarch64")]
        {
            let mut guard = self;
            if !guard.active {
                return gndli_emu::FpFlags::empty();
            }
            guard.active = false;
            if guard.fpcr_dirty {
                let saved_fpcr = guard.saved_fpcr;
                // SAFETY: restores the host thread's prior `FPCR`.
                unsafe {
                    core::arch::asm!(
                        "msr fpcr, {fpcr}",
                        fpcr = in(reg) saved_fpcr,
                        options(nostack, preserves_flags),
                    );
                }
            }
            if !guard.track_fpsr {
                return gndli_emu::FpFlags::empty();
            }
            let post_fpsr: u64;
            // SAFETY: EL0 `mrs fpsr` reads sticky exception bits raised during JIT execution.
            unsafe {
                core::arch::asm!(
                    "mrs {fpsr}, fpsr",
                    fpsr = out(reg) post_fpsr,
                    options(nostack, preserves_flags),
                );
            }
            if post_fpsr != guard.saved_fpsr {
                let saved_fpsr = guard.saved_fpsr;
                // SAFETY: restores the host thread's prior `FPSR`.
                unsafe {
                    core::arch::asm!(
                        "msr fpsr, {fpsr}",
                        fpsr = in(reg) saved_fpsr,
                        options(nostack, preserves_flags),
                    );
                }
            }
            fpsr_sticky_to_fp_flags(post_fpsr)
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ignored = self;
            gndli_emu::FpFlags::empty()
        }
    }

    /// Reads and clears host hardware FP sticky exception bits while inside an active
    /// [`MxcsrGuard`] region (used around in-place `CallOtherInline` `step_insn()` calls so prior
    /// JIT FP flags are flushed into `CpuState::fp.flags` and `step_insn()`'s own host FP ops do
    /// not leak spurious sticky bits back into `MxcsrGuard::finish`).
    #[inline]
    pub(crate) fn harvest_and_clear_sticky() -> gndli_emu::FpFlags {
        #[cfg(target_arch = "x86_64")]
        {
            const DEFAULT_MXCSR: u32 = 0x1F80;
            let mut cur = 0u32;
            // SAFETY: SSE2 `stmxcsr`/`ldmxcsr` are baseline on every `x86_64` CPU.
            unsafe {
                core::arch::asm!(
                    "stmxcsr [{s}]",
                    s = in(reg) &raw mut cur,
                    options(nostack, preserves_flags),
                );
                let cleared = (cur & !0x3F) | (DEFAULT_MXCSR & 0xFFC0);
                core::arch::asm!(
                    "ldmxcsr [{c}]",
                    c = in(reg) &raw const cleared,
                    options(nostack, preserves_flags),
                );
            }
            mxcsr_sticky_to_fp_flags(cur)
        }
        #[cfg(target_arch = "aarch64")]
        {
            let cur: u64;
            // SAFETY: EL0 `mrs/msr fpsr` are baseline on every AArch64 CPU.
            unsafe {
                core::arch::asm!(
                    "mrs {fpsr}, fpsr",
                    fpsr = out(reg) cur,
                    options(nostack, preserves_flags),
                );
                let cleared = cur & !0x1Fu64;
                core::arch::asm!(
                    "msr fpsr, {fpsr}",
                    fpsr = in(reg) cleared,
                    options(nostack, preserves_flags),
                );
            }
            fpsr_sticky_to_fp_flags(cur)
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            gndli_emu::FpFlags::empty()
        }
    }
}

#[cfg(all(
    feature = "cit-runtime",
    any(target_arch = "x86_64", target_arch = "aarch64"),
    not(target_family = "wasm")
))]
impl Drop for MxcsrGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        #[cfg(target_arch = "x86_64")]
        {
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
        #[cfg(target_arch = "aarch64")]
        {
            if self.fpcr_dirty {
                let saved_fpcr = self.saved_fpcr;
                // SAFETY: restores the host thread's prior `FPCR` on early return/unwind.
                unsafe {
                    core::arch::asm!(
                        "msr fpcr, {fpcr}",
                        fpcr = in(reg) saved_fpcr,
                        options(nostack, preserves_flags),
                    );
                }
            }
            if self.track_fpsr {
                let saved_fpsr = self.saved_fpsr;
                // SAFETY: restores the host thread's prior `FPSR` on early return/unwind.
                unsafe {
                    core::arch::asm!(
                        "msr fpsr, {fpsr}",
                        fpsr = in(reg) saved_fpsr,
                        options(nostack, preserves_flags),
                    );
                }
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

#[cfg(all(
    feature = "cit-runtime",
    target_arch = "aarch64",
    not(target_family = "wasm")
))]
#[inline]
fn fpsr_sticky_to_fp_flags(fpsr: u64) -> gndli_emu::FpFlags {
    use gndli_emu::FpFlags;
    let mut flags = FpFlags::empty();
    if (fpsr & (1 << 0)) != 0 {
        flags |= FpFlags::INVALID_OP;
    }
    if (fpsr & (1 << 1)) != 0 {
        flags |= FpFlags::DIV_BY_ZERO;
    }
    if (fpsr & (1 << 2)) != 0 {
        flags |= FpFlags::OVERFLOW;
    }
    if (fpsr & (1 << 3)) != 0 {
        flags |= FpFlags::UNDERFLOW;
    }
    if (fpsr & (1 << 4)) != 0 {
        flags |= FpFlags::INEXACT;
    }
    if (fpsr & (1 << 7)) != 0 {
        flags |= FpFlags::DENORMAL;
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
                // Guard before executing `mul`/`div` so host tininess-before-rounding (`UNDERFLOW`
                // at `MIN_POSITIVE`) and `fdiv(subnormal, 0)` (`DENORMAL`) never diverge from
                // `rustc_apfloat` (which detects tininess after rounding and checks `DENORMAL`
                // prior to divide-by-zero).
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
            } else if strict_fp && cfg!(not(target_arch = "x86_64")) {
                // On AArch64 (`FPCR.FZ = 0`), hardware `fadd`/`fsub` do not set `FPSR.IDC` on
                // subnormal inputs; bail to Tier-0 so `FpFlags::DENORMAL` stays exact.
                let sa = is_subnormal_bits(b, lhs, lhs_size);
                let sb = is_subnormal_bits(b, rhs_v, lhs_size);
                let sub_any = b.ins().bor(sa, sb);
                bail_if(b, sub_any);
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
            if strict_fp && cfg!(not(target_arch = "x86_64")) {
                let sub = is_subnormal_bits(b, lhs, lhs_size);
                bail_if(b, sub);
            }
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
                let mut bad = b.ins().bor(a_nan, b_nan);
                if cfg!(not(target_arch = "x86_64")) {
                    let sa = is_subnormal_bits(b, lhs, lhs_size);
                    let sb = is_subnormal_bits(b, rhs_v, lhs_size);
                    let s_any = b.ins().bor(sa, sb);
                    bad = b.ins().bor(bad, s_any);
                }
                // Bail before `fcmp` on NaN (and subnormals on non-x86 hosts) so `INVALID_OP` and
                // `DENORMAL` match `rustc_apfloat`.
                bail_if(b, bad);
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
            } else if strict_fp
                && cfg!(not(target_arch = "x86_64"))
                && lhs_size == 4
                && dst_size == 8
            {
                let sub = is_subnormal_bits(b, lhs, 4);
                bail_if(b, sub);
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
            if strict_fp && cfg!(not(target_arch = "x86_64")) {
                let sub = is_subnormal_bits(b, lhs, lhs_size);
                bail_if(b, sub);
            }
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

#[cfg(all(test, feature = "cranelift", not(target_family = "wasm")))]
mod tests {
    use std::path::Path;
    use std::sync::Arc;

    use gndli_core::Address;
    use gndli_emu::{EmuExit, Emulator, PagePerm, RoundingMode, Value};
    use gndli_sleigh::LanguageRegistry;

    use crate::{JitConfig, JitEngine, TierPolicy};

    const CODE_ADDR: u64 = 0x10_000;
    const PAGE_BYTES: u64 = 0x1000;
    const DIRTY_GPR: u128 = 0xffff_ffff_1234_5678;
    const LOOP_ITERS: u128 = 8;
    const STEP_BUDGET: u64 = 1024;
    const XMM_BYTES: usize = 16;

    fn write_xmm(emu: &mut Emulator, name: &str, bytes: &[u8]) {
        let vn = emu.isa_info().registers.varnode_by_name(name).expect(name);
        let mut buf = [0u8; XMM_BYTES];
        let n = bytes.len().min(XMM_BYTES);
        buf[..n].copy_from_slice(&bytes[..n]);
        let val = Value::from_le_bytes(&buf[..vn.size as usize]).expect("xmm val");
        emu.cpu_mut().write_varnode(vn, &val).expect("write xmm");
    }

    fn read_xmm_u32s(emu: &Emulator, name: &str) -> [u32; 4] {
        let vn = emu.isa_info().registers.varnode_by_name(name).expect(name);
        let val = emu.cpu().read_varnode(vn).expect(name);
        let mut out = [0u32; 4];
        for (dst, chunk) in out.iter_mut().zip(val.as_le_bytes().as_chunks::<4>().0) {
            *dst = u32::from_le_bytes(*chunk);
        }
        out
    }

    #[test]
    fn x86_vcvtt_zext_and_cvt_dq_round_match_tier0_in_jit() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gndli-specs/data");
        let mut reg = LanguageRegistry::new();
        assert!(reg.scan_processors_dir(&dir).expect("scan specs") > 0);
        let isa = Arc::new(
            reg.load_language("x86:LE:64:default", Some("gcc"))
                .expect("load x86-64"),
        );
        let sp = isa.info().default_space;
        // Loop re-dirties RAX/RBX every iteration so Tier-2 promotion cannot mask missing zext.
        let code: &[u8] = &[
            0x4c, 0x89, 0xc0, // mov rax, r8
            0x4c, 0x89, 0xc3, // mov rbx, r8
            0xc5, 0xfb, 0x2c, 0xc6, // vcvttsd2si eax, xmm6
            0xc5, 0xfa, 0x2c, 0xdf, // vcvttss2si ebx, xmm7
            0xf2, 0x0f, 0xe6, 0xc1, // cvtpd2dq xmm0, xmm1
            0x66, 0x0f, 0x5b, 0xd3, // cvtps2dq xmm2, xmm3
            0x48, 0x83, 0xe9, 0x01, // sub rcx, 1
            0x75, 0xe4, // jne loop
            0xf4, // hlt
        ];
        let mut pd_bytes = [0u8; XMM_BYTES];
        pd_bytes[..8].copy_from_slice(&2.6f64.to_bits().to_le_bytes());
        pd_bytes[8..].copy_from_slice(&(-2.6f64).to_bits().to_le_bytes());
        let mut ps_bytes = [0u8; XMM_BYTES];
        for (i, v) in [2.6f32, -2.6, 2.5, 3.5].iter().enumerate() {
            ps_bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_bits().to_le_bytes());
        }
        let make_emu = |mode: RoundingMode| {
            let mut emu = Emulator::from_compiled_isa(Arc::clone(&isa));
            emu.mmu_mut()
                .map_range(
                    Address::new(sp, CODE_ADDR),
                    PAGE_BYTES,
                    PagePerm::RWX | PagePerm::INIT,
                )
                .expect("map");
            emu.mmu_mut()
                .write_bytes(Address::new(sp, CODE_ADDR), code)
                .expect("write");
            emu.set_pc(Address::new(sp, CODE_ADDR));
            emu.cpu_mut().fp.rounding_mode = mode;
            emu.set_reg("R8", DIRTY_GPR).expect("r8");
            emu.set_reg("RCX", LOOP_ITERS).expect("rcx");
            write_xmm(&mut emu, "XMM6", &42.6f64.to_bits().to_le_bytes());
            write_xmm(&mut emu, "XMM7", &19.9f32.to_bits().to_le_bytes());
            write_xmm(&mut emu, "XMM1", &pd_bytes);
            write_xmm(&mut emu, "XMM3", &ps_bytes);
            emu
        };
        let mut t0 = make_emu(RoundingMode::NearestTiesToEven);
        assert_eq!(t0.run(STEP_BUDGET), EmuExit::Halted);
        let mut ej = make_emu(RoundingMode::NearestTiesToEven);
        let mut jit = JitEngine::new(JitConfig {
            enable_t1: true,
            enable_t2: true,
            policy: TierPolicy::Deterministic {
                t1_threshold: 1,
                t2_threshold: 2,
            },
            ..JitConfig::default()
        })
        .expect("jit");
        assert_eq!(jit.run(&mut ej, STEP_BUDGET).expect("run"), EmuExit::Halted);

        let want_pd = [3u32, (-3i32) as u32, 0, 0];
        let want_ps = [3u32, (-3i32) as u32, 2, 4];
        for emu in [&t0, &ej] {
            assert_eq!(emu.get_reg("RAX").expect("rax"), 42);
            assert_eq!(emu.get_reg("RBX").expect("rbx"), 19);
            assert_eq!(read_xmm_u32s(emu, "XMM0"), want_pd);
            assert_eq!(read_xmm_u32s(emu, "XMM2"), want_ps);
        }

        // Also confirm `cvt{pd,ps}2dq` honor non-default `MXCSR` rounding (`TowardNegative`).
        let mut fl = make_emu(RoundingMode::TowardNegative);
        assert_eq!(fl.run(STEP_BUDGET), EmuExit::Halted);
        assert_eq!(read_xmm_u32s(&fl, "XMM0"), [2u32, (-3i32) as u32, 0, 0]);
        assert_eq!(read_xmm_u32s(&fl, "XMM2"), [2u32, (-3i32) as u32, 2, 3]);
    }

    #[test]
    fn strict_fp_isolated_inexact_on_rounded_cvt_and_packed_vroundpd() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gndli-specs/data");
        let mut reg = LanguageRegistry::new();
        assert!(reg.scan_processors_dir(&dir).expect("scan specs") > 0);
        let isa = Arc::new(
            reg.load_language("x86:LE:64:default", Some("gcc"))
                .expect("load x86-64"),
        );
        let sp = isa.info().default_space;

        // (a) `vcvtsd2si eax, xmm1` in isolation: `2.5` must set `INEXACT`, `2.0` must not.
        let cvt_code: &[u8] = &[
            0xc5, 0xfb, 0x2d, 0xc1, // vcvtsd2si eax, xmm1
            0x48, 0xff, 0xc9, // dec rcx
            0x75, 0xf7, // jne loop
            0xf4, // hlt
        ];
        // (b) `vroundpd ymm0, ymm1, 1` (`signal_inexact=true`) & `imm=9` (`signal_inexact=false`).
        let vround1: &[u8] = &[
            0xc4, 0xe3, 0x7d, 0x09, 0xc1, 0x01, // vroundpd ymm0, ymm1, 1
            0x48, 0xff, 0xc9, // dec rcx
            0x75, 0xf5, // jne loop
            0xf4, // hlt
        ];
        let vround9: &[u8] = &[
            0xc4, 0xe3, 0x7d, 0x09, 0xc1, 0x09, // vroundpd ymm0, ymm1, 9
            0x48, 0xff, 0xc9, // dec rcx
            0x75, 0xf5, // jne loop
            0xf4, // hlt
        ];

        let cases: &[(&str, &[u8], [f64; 4], bool)] = &[
            ("vcvtsd2si_inexact", cvt_code, [2.5, 0.0, 0.0, 0.0], true),
            ("vcvtsd2si_exact", cvt_code, [2.0, 0.0, 0.0, 0.0], false),
            ("vroundpd_1_inexact", vround1, [2.0, 1.5, 3.0, 4.0], true),
            ("vroundpd_1_exact", vround1, [2.0, 3.0, 4.0, 5.0], false),
            ("vroundpd_9_suppress", vround9, [2.0, 1.5, 3.0, 4.0], false),
        ];

        for &(label, code, vals, expect_ixc) in cases {
            let mut ym = [0u8; 32];
            for (i, v) in vals.iter().enumerate() {
                ym[i * 8..i * 8 + 8].copy_from_slice(&v.to_bits().to_le_bytes());
            }
            let setup = || {
                let mut emu = Emulator::from_compiled_isa(Arc::clone(&isa));
                emu.mmu_mut()
                    .map_range(
                        Address::new(sp, CODE_ADDR),
                        PAGE_BYTES,
                        PagePerm::RWX | PagePerm::INIT,
                    )
                    .expect("map");
                emu.mmu_mut()
                    .write_bytes(Address::new(sp, CODE_ADDR), code)
                    .expect("write");
                emu.set_pc(Address::new(sp, CODE_ADDR));
                emu.cpu_mut().fp.strict_softfloat = true;
                emu.set_reg("RCX", LOOP_ITERS).expect("rcx");
                let vn = emu
                    .isa_info()
                    .registers
                    .varnode_by_name("YMM1")
                    .expect("YMM1");
                emu.cpu_mut()
                    .write_varnode(vn, &Value::from_le_bytes(&ym).expect("ymm"))
                    .expect("write ymm1");
                emu
            };
            let mut t0 = setup();
            assert_eq!(t0.run(STEP_BUDGET), EmuExit::Halted);
            let mut ej = setup();
            let mut jit = JitEngine::new(JitConfig {
                enable_t1: true,
                enable_t2: true,
                policy: TierPolicy::Deterministic {
                    t1_threshold: 1,
                    t2_threshold: 2,
                },
                ..JitConfig::default()
            })
            .expect("jit");
            assert_eq!(jit.run(&mut ej, STEP_BUDGET).expect("run"), EmuExit::Halted);
            assert_eq!(ej.cpu().fp.flags, t0.cpu().fp.flags, "{label}: flags");
            assert_eq!(
                ej.cpu().fp.flags.contains(gndli_emu::FpFlags::INEXACT),
                expect_ixc,
                "{label}: INEXACT"
            );
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            assert!(
                jit.stats().tier2_insns > 0 && jit.stats().bailouts == 0,
                "{label}: expected zero-bailout Tier-2, got {:?}",
                jit.stats()
            );
        }
    }
}
