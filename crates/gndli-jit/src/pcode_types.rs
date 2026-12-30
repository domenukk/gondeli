// SPDX-License-Identifier: MIT OR Apache-2.0
//! Normalized, backend-neutral pre-JIT P-Code IR types shared across Tier-1, Tier-2, and Wasm.

use gndli_core::AddressSpaceId;
use gndli_sleigh::PcodeOp;

use crate::pcode_opt::UndoSlot;

/// Normalized, backend-neutral P-Code operand addressing either a constant, a guest register, or a
/// packed `unique` temporary slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OptOperand {
    /// Immediate unsigned constant already masked to `size` bytes (`1`, `2`, `4`, or `8`).
    Const {
        /// Immediate value.
        value: u64,
        /// Width in bytes (`1`, `2`, `4`, or `8`).
        size: u8,
    },
    /// Guest `Register` space slot.
    Reg {
        /// Byte offset inside `Register` space.
        offset: u32,
        /// Width in bytes (`1`, `2`, `4`, or `8`).
        size: u8,
    },
    /// Packed `Unique` temporary slot (`0..block.unique_bytes`).
    Unique {
        /// Packed byte offset inside the per-block unique scratch buffer.
        offset: u32,
        /// Width in bytes (`1`, `2`, `4`, or `8`).
        size: u8,
    },
}

impl OptOperand {
    /// Width in bytes (`1`, `2`, `4`, or `8`).
    #[inline]
    #[must_use]
    pub const fn size(self) -> u8 {
        match self {
            Self::Const { size, .. } | Self::Reg { size, .. } | Self::Unique { size, .. } => size,
        }
    }

    /// Returns the constant value if `self` is [`Self::Const`].
    #[inline]
    #[must_use]
    pub const fn as_const(self) -> Option<u64> {
        match self {
            Self::Const { value, .. } => Some(value),
            Self::Reg { .. } | Self::Unique { .. } => None,
        }
    }
}

/// Normalized destination location (register or packed unique temporary).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OptDest {
    /// Guest `Register` space slot.
    Reg {
        /// Byte offset inside `Register` space.
        offset: u32,
        /// Width in bytes (`1`, `2`, `4`, or `8`).
        size: u8,
    },
    /// Packed `Unique` temporary slot.
    Unique {
        /// Packed byte offset inside `unique_ptr`.
        offset: u32,
        /// Width in bytes (`1`, `2`, `4`, or `8`).
        size: u8,
    },
}

impl OptDest {
    /// Width in bytes (`1`, `2`, `4`, or `8`).
    #[inline]
    #[must_use]
    pub const fn size(self) -> u8 {
        match self {
            Self::Reg { size, .. } | Self::Unique { size, .. } => size,
        }
    }

    /// Converts this destination into a matching [`OptOperand`].
    #[inline]
    #[must_use]
    pub const fn as_operand(self) -> OptOperand {
        match self {
            Self::Reg { offset, size } => OptOperand::Reg { offset, size },
            Self::Unique { offset, size } => OptOperand::Unique { offset, size },
        }
    }
}

/// Target of a normalized P-Code branch inside [`OptInst`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BranchTarget {
    /// Forward intra-instruction jump to op index `op_idx` (or `inst.ops.len()` for instruction end).
    IntraOp(usize),
    /// Direct jump/call to an external guest PC (in the default code space).
    ExternalPc(u64),
}

/// One normalized, supported P-Code operation inside an [`OptInst`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptOp {
    /// Unary/binary integer, bitwise, boolean, extension, or concat operation.
    Alu {
        /// Canonical P-Code opcode (guaranteed scalar `1/2/4/8`-byte op).
        op: PcodeOp,
        /// Destination register or temporary.
        dst: OptDest,
        /// First input operand.
        lhs: OptOperand,
        /// Optional second input operand (`None` for unary ops).
        rhs: Option<OptOperand>,
    },
    /// `SubPiece(src, byte_offset) -> dst`.
    SubPiece {
        /// Destination register or temporary.
        dst: OptDest,
        /// Source operand.
        src: OptOperand,
        /// Low byte offset extracted from `src`.
        byte_offset: u8,
    },
    /// Load from the ISA default RAM space (`wordsize == 1`, eligible for inline read TLB).
    LoadRam {
        /// Destination register or temporary.
        dst: OptDest,
        /// Address operand (zero-extended to `u64`).
        addr: OptOperand,
    },
    /// Store to the ISA default RAM space (`wordsize == 1`, eligible for inline write TLB).
    StoreRam {
        /// Address operand (zero-extended to `u64`).
        addr: OptOperand,
        /// Value operand to store.
        val: OptOperand,
    },
    /// Load from an explicit non-default (or `wordsize > 1`) address space via helper.
    LoadSpace {
        /// Destination register or temporary.
        dst: OptDest,
        /// Explicit target [`AddressSpaceId`].
        space: AddressSpaceId,
        /// Address operand.
        addr: OptOperand,
    },
    /// Store to an explicit non-default (or `wordsize > 1`) address space via helper.
    StoreSpace {
        /// Explicit target [`AddressSpaceId`].
        space: AddressSpaceId,
        /// Address operand.
        addr: OptOperand,
        /// Value operand.
        val: OptOperand,
    },
    /// Atomic 16-byte ascending load from default RAM (`dst_lo = [addr]`, `dst_hi = [addr + 8]`).
    LoadRamPair {
        /// Base 64-bit address operand.
        addr: OptOperand,
        /// Low 8-byte destination.
        dst_lo: OptDest,
        /// High 8-byte destination.
        dst_hi: OptDest,
    },
    /// Atomic 16-byte ascending store to default RAM (`[addr] = lo`, `[addr + 8] = hi`, 64-bit LE).
    StoreRamPair {
        /// Base 64-bit address operand.
        addr: OptOperand,
        /// Low 8-byte value stored at `addr`.
        lo: OptOperand,
        /// High 8-byte value stored at `addr + 8`.
        hi: OptOperand,
    },
    /// Atomic 32-byte ascending store to default RAM (`[addr + 8*i] = words[i]`, `stp qN, qM`).
    StoreRamQuad {
        /// Base 64-bit address operand.
        addr: OptOperand,
        /// Four 8-byte little-endian words stored consecutively from `addr`.
        words: [OptOperand; 4],
    },
    /// Atomic contiguous `1..=64`-byte ascending store sourced from packed `unique` scratch
    /// (`[addr + 0..byte_len] = unique[src_unique..src_unique + byte_len]`).
    StoreRamSpan {
        /// Base address operand (32-bit or 64-bit, must stay within one `4 KiB` page at runtime).
        addr: OptOperand,
        /// Starting byte offset inside the packed `unique` buffer.
        src_unique: u32,
        /// Number of contiguous bytes stored (`1..=64`).
        byte_len: u8,
    },
    /// Atomic 64-byte-aligned zero fill in default RAM (`[addr & !63 .. +64] = 0`, `DC_ZVA`).
    ZeroCacheLine {
        /// Unaligned 64-bit address operand inside the target 64-byte line.
        addr: OptOperand,
    },
    /// Unconditional branch or direct call.
    Branch {
        /// Resolved target (intra-instruction forward op or external guest PC).
        target: BranchTarget,
    },
    /// Conditional branch (`cond != 0`).
    CBranch {
        /// Resolved target (intra-instruction forward op or external guest PC).
        target: BranchTarget,
        /// Condition operand (non-zero is taken).
        cond: OptOperand,
    },
    /// Indirect branch, indirect call, or return (`next_pc = target_val`).
    BranchInd {
        /// Operand holding destination guest PC.
        target: OptOperand,
    },
    /// ARM/Thumb interworking indirect branch updating `TMode` from `tmode != 0` and clearing bit 0.
    ArmBranchInd {
        /// Operand holding destination guest PC (masked with `addr_mask & !1`).
        target: OptOperand,
        /// Operand passed to `setISAMode` (non-zero selects Thumb mode).
        tmode: OptOperand,
        /// Single-bit `TMode` mask inside `ContextState::words[0]`.
        tmode_bit: u32,
    },
    /// Unsigned `128 / 64` division `(hi:lo) / div` (bails to Tier-0 on `div == 0 || hi >= div`).
    UDiv128 {
        /// 8-byte quotient destination.
        dst_q: OptDest,
        /// 8-byte remainder destination.
        dst_r: OptDest,
        /// Low 64 bits of dividend.
        lo: OptOperand,
        /// High 64 bits of dividend.
        hi: OptOperand,
        /// 64-bit unsigned divisor.
        div: OptOperand,
    },
    /// Signed `128 / 64` division `(hi:lo) s/ div` (bails to Tier-0 on `div == 0` or quotient
    /// outside `i64::MIN..=i64::MAX`).
    SDiv128 {
        /// 8-byte quotient destination.
        dst_q: OptDest,
        /// 8-byte remainder destination.
        dst_r: OptDest,
        /// Low 64 bits of dividend.
        lo: OptOperand,
        /// High 64 bits of dividend.
        hi: OptOperand,
        /// 64-bit signed divisor.
        div: OptOperand,
    },
    /// Bails out cleanly to Tier-0 (with pre-instruction register rollback) whenever `cond != 0`
    /// (used for x86 `DIV`/`IDIV` `#DE` quotient-range overflow checks).
    BailIfNonZero {
        /// Condition operand checked against zero.
        cond: OptOperand,
    },
    /// Signed/unsigned integer division or remainder (guarded for `b == 0` / `INT_MIN / -1` -> bailout).
    DivRem {
        /// One of `IntDiv`, `IntSDiv`, `IntRem`, `IntSRem`.
        op: PcodeOp,
        /// Destination register or temporary.
        dst: OptDest,
        /// Dividend operand.
        lhs: OptOperand,
        /// Divisor operand.
        rhs: OptOperand,
    },
    /// High 64 bits of unsigned `64 x 64 -> 128` multiply (`lhs * rhs >> 64`).
    UMulHi {
        /// 8-byte destination register or temporary.
        dst: OptDest,
        /// First 8-byte unsigned operand.
        lhs: OptOperand,
        /// Second 8-byte unsigned operand.
        rhs: OptOperand,
    },
    /// Scalar IEEE-754 `f32`/`f64` operation (NaN / range-overflow bails out to Tier-0).
    Float {
        /// Validated `Float*` opcode.
        op: PcodeOp,
        /// Destination register or temporary.
        dst: OptDest,
        /// First input operand.
        lhs: OptOperand,
        /// Optional second input operand (`None` for unary float ops).
        rhs: Option<OptOperand>,
    },
    /// Extended scalar IEEE-754 operation (FMA, integral rounding, architectural min/max,
    /// `vcmp*`/RV compare, rounded/unsigned float<->int conversions, and RISC-V NaN-boxed ops).
    FloatExt {
        /// Extended scalar FP operation kind and architectural semantics.
        kind: FloatExtKind,
        /// Destination register or temporary.
        dst: OptDest,
        /// First input operand (`a` for FMA/binary/unary).
        a: OptOperand,
        /// Optional second input operand (`b` for FMA/binary).
        b: Option<OptOperand>,
        /// Optional third input operand (`c` addend for FMA).
        c: Option<OptOperand>,
    },
    /// Packed 128-bit (`F64X2`/`F32X4`, or `F32x2ZeroHi`) IEEE-754 SIMD operation (or 16-byte
    /// vector register copy/zero for upper-bank zeroing and multi-chunk atomic commits).
    VecFloat {
        /// Packed operation kind.
        kind: VecFloatKind,
        /// Packed lane geometry inside a 128-bit vector slice.
        shape: VecFpShape,
        /// Architectural semantics flavor (`X86` or `Aarch64`).
        flavor: FpArchFlavor,
        /// 16-byte destination slice.
        dst: VecLoc,
        /// First 16-byte input slice (ignored for [`VecFloatKind::Zero`]).
        a: VecLoc,
        /// Optional second 16-byte input slice.
        b: Option<VecLoc>,
        /// Optional third 16-byte input slice (`c` addend for FMA).
        c: Option<VecLoc>,
    },
}

/// Precision width of an extended scalar IEEE-754 operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FpPrecision {
    /// IEEE-754 binary32 (`f32`, 4 bytes).
    F32,
    /// IEEE-754 binary64 (`f64`, 8 bytes).
    F64,
}

impl FpPrecision {
    /// Width of one floating-point element in bytes (`4` or `8`).
    #[inline]
    #[must_use]
    pub const fn bytes(self) -> u8 {
        match self {
            Self::F32 => 4,
            Self::F64 => 8,
        }
    }
}

/// IEEE-754 rounding mode for integral rounding and float-to-integer conversions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FpRoundMode {
    /// Round to nearest, ties to even (`RNE`).
    NearestEven,
    /// Round toward `-inf` (`RDN` / `floor`).
    Floor,
    /// Round toward `+inf` (`RUP` / `ceil`).
    Ceil,
    /// Round toward `0` (`RTZ` / `trunc`).
    Trunc,
    /// Round to nearest, ties away from zero (`RMM` / `FRINTA`).
    NearestAway,
}

/// Architectural `min`/`max` tie-breaking and `NaN` semantics selector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FpMinMaxStyle {
    /// x86 SSE/AVX `min`/`max`: returns `rhs` on `NaN` or opposite-sign `±0.0`.
    X86,
    /// IEEE-754 `minNum`/`maxNum` (ARM `fminnm`/`fmaxnm`, RISC-V `fmin`/`fmax`): `-0.0 < +0.0`,
    /// single qNaN returns the non-NaN operand (bails on any NaN for exactness).
    IeeeNum,
    /// IEEE-754 `minimum`/`maximum` (ARM `fmin`/`fmax`, RISC-V Zfa `fminm`/`fmaxm`): `-0.0 < +0.0`,
    /// propagates NaN (bails on any NaN for exactness).
    IeeeProp,
}

/// Architectural target flavor governing NaN-boxing, `DENORMAL` flags, and integer sentinels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FpArchFlavor {
    /// x86 / x86-64 SSE/AVX (`DENORMAL` on subnormals, Intel `0x8000...` overflow/NaN sentinel).
    X86,
    /// AArch64 scalar/NEON (no `DENORMAL` when `FZ=0`, ARMv8 NaN->`0` & saturating bounds).
    Aarch64,
    /// RISC-V64 (`F`/`D`/`Zfa`; `F32` NaN-unboxed/boxed with `0xffff_ffff` upper32, canonical qNaN).
    Riscv64,
}

/// Extended scalar IEEE-754 operation kind for [`OptOp::FloatExt`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FloatExtKind {
    /// Single-rounding fused multiply-add `(±a * b) ± c`.
    Fma {
        /// Element precision (`F32` or `F64`).
        prec: FpPrecision,
        /// Negate product `a * b` (`fnmadd` / `fnmsub` / `fmls`).
        neg_prod: bool,
        /// Negate addend `c` (`fmsub` / `fnmsub`).
        neg_addend: bool,
        /// Target architectural flavor.
        flavor: FpArchFlavor,
    },
    /// Round floating-point value to an integral floating-point value.
    Round {
        /// Element precision (`F32` or `F64`).
        prec: FpPrecision,
        /// Rounding direction.
        mode: FpRoundMode,
        /// Whether non-integral inputs raise sticky `INEXACT` (`FRINTX`, `froundnx`, x86 `imm8[3]==0`).
        signal_inexact: bool,
        /// Target architectural flavor.
        flavor: FpArchFlavor,
    },
    /// Architectural `min` or `max` of two scalar floats.
    MinMax {
        /// Element precision (`F32` or `F64`).
        prec: FpPrecision,
        /// `true` for `max`, `false` for `min`.
        is_max: bool,
        /// `NaN`/`±0.0` semantics.
        style: FpMinMaxStyle,
        /// Target architectural flavor.
        flavor: FpArchFlavor,
    },
    /// x86 SSE/AVX 5-bit `vcmp{ss,sd}` (all-1s/0 lane mask) or RISC-V `feq`/`flt`/`fle`/`fleq`/`fltq` (`0`/`1`).
    Compare {
        /// Element precision (`F32` or `F64`).
        prec: FpPrecision,
        /// x86 5-bit AVX predicate (`0..=31`) or RISC-V `funct3` (`0=le, 1=lt, 2=eq, 4=leq, 5=ltq`).
        predicate: u8,
        /// `true` for all-1s/0 lane mask (`vcmp*`/`cmp*`), `false` for `0`/`1` boolean.
        mask_out: bool,
        /// Target architectural flavor.
        flavor: FpArchFlavor,
    },
    /// Float-to-integer conversion with explicit rounding mode, signedness, and target bit width.
    FpToInt {
        /// Source float precision (`F32` or `F64`).
        src_prec: FpPrecision,
        /// Rounding direction.
        mode: FpRoundMode,
        /// `true` for unsigned destination integer, `false` for signed.
        unsigned: bool,
        /// Target integer bit width (`32` or `64`).
        int_bits: u8,
        /// Sign-extend 32-bit result to 64 bits (RISC-V `.w`/`.wu`); otherwise zero-extend.
        sext_32_to_64: bool,
        /// Target architectural flavor.
        flavor: FpArchFlavor,
    },
    /// Integer-to-float conversion supporting signed/unsigned 32/64-bit inputs and RISC-V `.s` boxing.
    IntToFp {
        /// Destination float precision (`F32` or `F64`).
        dst_prec: FpPrecision,
        /// `true` for unsigned source integer, `false` for signed.
        unsigned: bool,
        /// Source integer bit width (`32` or `64`).
        int_bits: u8,
        /// Target architectural flavor.
        flavor: FpArchFlavor,
    },
    /// RISC-V64 NaN-boxed `.s` or static-RNE `.d` arithmetic (`+`/`-`/`*`/`/`), `sqrt`, or `fcvt.s.d`/`fcvt.d.s`.
    RiscvArith {
        /// Canonical P-Code opcode (`FloatAdd`, `FloatSub`, `FloatMult`, `FloatDiv`, `FloatSqrt`, `FloatFloat2Float`).
        op: PcodeOp,
        /// Source float precision (`F32` unboxes upper32).
        src_prec: FpPrecision,
        /// Destination float precision (`F32` NaN-boxes upper32).
        dst_prec: FpPrecision,
    },
}

/// 128-bit (`16`-byte) packed vector slice location in guest `Register` or packed `Unique` space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VecLoc {
    /// 16-byte slice in guest `Register` space (`[offset .. offset + 16)`).
    Reg(u32),
    /// 16-byte slice in packed `Unique` scratch buffer (`[offset .. offset + 16)`).
    Unique(u32),
}

/// Packed floating-point lane geometry inside a 128-bit SIMD slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VecFpShape {
    /// Two `f32` lanes in `[0..8)`; upper 64 bits `[8..16)` of destination are zeroed (NEON `.2s`).
    F32x2ZeroHi,
    /// Four `f32` lanes in `[0..16)` (`XMM` / `YMM` half / NEON `.4s`).
    F32x4,
    /// Two `f64` lanes in `[0..16)` (`XMM` / `YMM` half / NEON `.2d`).
    F64x2,
}

/// Packed 128-bit IEEE-754 SIMD operation kind for [`OptOp::VecFloat`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VecFloatKind {
    /// Pure 16-byte register/unique copy (`dst = a`, zero FP flag effects, never bails).
    Copy,
    /// Pure 16-byte zero fill (`dst = 0`, zero FP flag effects, never bails).
    Zero,
    /// Lane-wise `a + b`.
    Add,
    /// Lane-wise `a - b`.
    Sub,
    /// Lane-wise `a * b`.
    Mul,
    /// Lane-wise `a / b`.
    Div,
    /// Lane-wise `sqrt(a)`.
    Sqrt,
    /// Lane-wise single-rounding FMA `(±a * b) ± c`.
    Fma {
        /// Negate product `a * b`.
        neg_prod: bool,
        /// Negate addend `c`.
        neg_addend: bool,
        /// Optional lane index (`0..3`) broadcast from `b` (NEON indexed `fmla`/`fmls`).
        splat_b_lane: Option<u8>,
    },
    /// Lane-wise integral rounding.
    Round {
        /// Rounding direction.
        mode: FpRoundMode,
        /// Whether non-integral lanes raise sticky `INEXACT`.
        signal_inexact: bool,
    },
    /// Lane-wise architectural `min` / `max`.
    MinMax {
        /// `true` for `max`, `false` for `min`.
        is_max: bool,
        /// `NaN`/`±0.0` tie-breaking semantics.
        style: FpMinMaxStyle,
    },
    /// Lane-wise x86 `vcmp{ps,pd}` / `cmp{ps,pd}` producing all-1s / 0 lane masks.
    Cmp {
        /// 5-bit AVX predicate (`0..=31`).
        predicate: u8,
    },
}

impl FloatExtKind {
    /// Returns `true` if Tier-2 lowering of this op may branch to `bail_blk` under `strict_fp`.
    #[inline]
    #[must_use]
    pub const fn may_bail(self, strict_fp: bool) -> bool {
        match self {
            Self::IntToFp { .. } => false,
            Self::MinMax {
                style: FpMinMaxStyle::X86,
                ..
            } => strict_fp,
            Self::Compare {
                flavor: FpArchFlavor::X86,
                ..
            } => strict_fp,
            Self::Fma { .. }
            | Self::Round { .. }
            | Self::MinMax { .. }
            | Self::Compare { .. }
            | Self::FpToInt { .. }
            | Self::RiscvArith { .. } => true,
        }
    }

    /// Returns `true` if this op can modify sticky [`gndli_emu::FpFlags`] in strict mode.
    #[inline]
    #[must_use]
    pub const fn touches_flags(self) -> bool {
        match self {
            Self::Round {
                signal_inexact: false,
                flavor,
                ..
            } => matches!(flavor, FpArchFlavor::X86),
            _ => true,
        }
    }
}

impl VecFloatKind {
    /// Returns `true` if this op is a pure 16-byte copy/zero (never bails, never touches FP flags).
    #[inline]
    #[must_use]
    pub const fn is_pure_move(self) -> bool {
        matches!(self, Self::Copy | Self::Zero)
    }

    /// Returns `true` if Tier-2 lowering of this op may branch to `bail_blk`.
    #[inline]
    #[must_use]
    pub const fn may_bail(self, _flavor: FpArchFlavor, strict_fp: bool) -> bool {
        match self {
            Self::Copy | Self::Zero => false,
            Self::Add | Self::Sub | Self::Mul | Self::Div | Self::Sqrt => true,
            Self::MinMax {
                style: FpMinMaxStyle::X86,
                ..
            }
            | Self::Cmp { .. } => strict_fp,
            Self::Fma { .. } | Self::Round { .. } | Self::MinMax { .. } => true,
        }
    }

    /// Returns `true` if this op can modify sticky [`gndli_emu::FpFlags`] in strict mode.
    #[inline]
    #[must_use]
    pub const fn touches_flags(self, flavor: FpArchFlavor) -> bool {
        match self {
            Self::Copy | Self::Zero => false,
            Self::Round {
                signal_inexact: false,
                ..
            } => matches!(flavor, FpArchFlavor::X86),
            _ => true,
        }
    }
}

/// Lowering status of a single guest instruction inside an [`crate::pcode_opt::OptBlock`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OptInstKind {
    /// Fully lowered into scalar [`OptOp`]s with optional pre-fault undo slots.
    Ops {
        /// Sequence of normalized P-Code ops.
        ops: Vec<OptOp>,
        /// Original architectural register slices to save at instruction entry and restore on
        /// fault/bailout inside this instruction (in reverse order).
        undo_slots: Vec<UndoSlot>,
        /// `true` if `ops` contains at least one `StoreRam` or `StoreSpace` (may trigger SMC).
        has_store: bool,
        /// `true` if `ops` contains any operation that can fault or bail out.
        may_fault: bool,
    },
    /// Unsupported instruction (e.g. `CallOther`, `Float*`, `> 8` B varnode, backward intra-op
    /// loop, ARM/Thumb interworking return, or multi-store instruction).
    ///
    /// Backends emit a clean `BailoutToInterp` at `inst.pc` without counting `inst` in
    /// `insns_executed`.
    Bailout {
        /// Short diagnostic reason.
        reason: &'static str,
    },
}

/// One normalized guest instruction inside an [`crate::pcode_opt::OptBlock`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptInst {
    /// Guest start address of this instruction.
    pub pc: u64,
    /// Guest fall-through address (`pc + len + delay_slot_bytes`).
    pub fallthrough_pc: u64,
    /// Index of this instruction within the enclosing [`crate::pcode_opt::OptBlock`] (`0..block.insts.len()`).
    pub insn_index: u16,
    /// Low 32-bit word of `next_context` upon fall-through.
    pub next_ctx_w0: u32,
    /// Lowered body or bailout marker.
    pub kind: OptInstKind,
}
