// SPDX-License-Identifier: MIT OR Apache-2.0
//! Normalized, backend-neutral pre-JIT P-Code IR types shared across Tier-1, Tier-2, and Wasm.

use gndli_core::AddressSpaceId;
use gndli_sleigh::PcodeOp;
use serde::{Deserialize, Serialize};

/// One architectural register slice saved prior to a potentially faulting operation so a cold
/// fault/bailout stub can restore pre-instruction register state in reverse order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UndoSlot {
    /// Byte offset inside the guest `Register` address space.
    pub reg_offset: u32,
    /// Width in bytes (`1`, `2`, `4`, or `8`).
    pub size: u8,
}

/// Options steering the pre-JIT optimizer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptOptions {
    /// Whether `IntDiv`/`IntSDiv`/`IntRem`/`IntSRem` should be lowered inline (guarded) or bailed out.
    pub allow_div_rem: bool,
    /// Whether cross-instruction intra-block dead-store elimination is enabled.
    pub enable_dse: bool,
    /// Whether trivial constant folding on `unique` temporaries is enabled.
    pub enable_const_fold: bool,
    /// Whether dead writes to known non-persistent SLEIGH scratch registers may be dropped at
    /// block exit (default `false` so raw `CpuState::arch_digest()` matches Tier-0 byte-for-byte).
    pub drop_scratch_at_exit: bool,
}

impl Default for OptOptions {
    fn default() -> Self {
        Self {
            allow_div_rem: true,
            enable_dse: true,
            enable_const_fold: true,
            drop_scratch_at_exit: false,
        }
    }
}

/// Normalized, backend-neutral P-Code operand addressing either a constant, a guest register, or a
/// packed `unique` temporary slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BranchTarget {
    /// Forward intra-instruction jump to op index `op_idx` (or `inst.ops.len()` for instruction end).
    IntraOp(usize),
    /// Direct jump/call to an external guest PC (in the default code space).
    ExternalPc(u64),
}

/// One normalized, supported P-Code operation inside an [`OptInst`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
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
    /// Atomic contiguous `1..=128`-byte ascending store sourced from packed `unique` scratch
    /// (`[addr + 0..byte_len] = unique[src_unique..src_unique + byte_len]`).
    StoreRamSpan {
        /// Base address operand (32-bit or 64-bit, must stay within one `4 KiB` page at runtime).
        addr: OptOperand,
        /// Starting byte offset inside the packed `unique` buffer.
        src_unique: u32,
        /// Number of contiguous bytes stored (`1..=128`).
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
    /// In-place `CALLOTHER` instruction trampoline invoking `Emulator` without exiting JIT unless
    /// the handler traps, branches, modifies paging/MMU epoch, or requests a host sysop.
    CallOtherInline {
        /// Guest PC of this instruction.
        inst_pc: u64,
        /// Expected fall-through guest PC if execution continues inside the block.
        fallthrough_pc: u64,
        /// Expected low 32-bit decoder context word on continuation.
        next_ctx_w0: u32,
    },
    /// In-place read or write of a non-default CSR address space (e.g. RISC-V `csreg`) addressed
    /// by direct byte offset (no double `wordsize` scaling).
    CsrAccess {
        /// Target CSR address space ID.
        space: AddressSpaceId,
        /// Byte offset inside `space`.
        byte_offset: u32,
        /// Destination for CSR reads (`None` for writes).
        dst: Option<OptDest>,
        /// Value operand for CSR writes (`None` for reads).
        val: Option<OptOperand>,
        /// Access width in bytes (`1`, `2`, `4`, or `8`).
        size: u8,
    },
    /// Inline mirrored architectural system-register or counter access via
    /// [`crate::abi::FastSysregState`], guarded by
    /// `fast_sysregs_ptr != null && (enable_mask & cap_mask) == cap_mask` (bails cleanly to Tier-0
    /// with pre-instruction rollback if the capability bitmask is not satisfied).
    FastSysreg {
        /// Specific fast-sysreg read, write, counter, or capability-guard operation.
        kind: FastSysregKind,
        /// Required `FastSysregState::enable_mask` bitmask (all bits must be set).
        cap_mask: u32,
        /// Optional destination register or temporary (for reads).
        dst: Option<OptDest>,
        /// Optional source value operand (for writes).
        val: Option<OptOperand>,
    },
    /// Native Tier-2 128-bit RISC-V Vector (`RVV 1.0`, `VLEN=128`, `LMUL=1`, unmasked) operation
    /// operating directly on `JitRvvState` + inline TLB (bails cleanly to Tier-0 on non-full `vl`,
    /// `vstart != 0`, `lmul != 1`, or `vill != 0`).
    RvvOp {
        /// Specific RVV 1.0 load, store, integer ALU, or floating-point vector operation.
        kind: RvvOpKind,
        /// Destination vector register (`v0..v31`), or source register `vs3` for vector stores.
        vd: u8,
        /// Source vector register `vs2` (`0..31`).
        vs2: u8,
        /// Source vector register `vs1` (`0..31`) or raw 5-bit immediate (`0..31`) for `.vi`.
        vs1_or_imm: u8,
        /// Optional scalar operand (base address for `vle`/`vse`, or `rs1` for `.vx`).
        scalar: Option<OptOperand>,
    },
    /// Native Tier-2 128-bit integer/bitwise/compare/shift/shuffle/broadcast/movmsk/zero-bank
    /// SIMD operation (x86/x86-64 AVX/AVX2/SSE and AArch64 NEON).
    VecInt {
        /// Specific integer SIMD operation kind.
        kind: VecIntKind,
        /// Destination (16-byte vector slice, scalar register/unique, or `None` for `ZeroBank`).
        dst: VecIntDest,
        /// Primary 16-byte vector input (ignored for `ZeroBank` and scalar-sourced `Splat`/`ScalarToVecZero`).
        a: VecLoc,
        /// Optional second 16-byte vector input (or upper 128-bit lane for 256-bit `MovMsk`).
        b: Option<VecLoc>,
        /// Optional third 16-byte vector input (mask for `BlendVarByte`).
        c: Option<VecLoc>,
        /// Optional scalar input (`Splat`, `ScalarToVecZero`, `InsertLane`).
        scalar: Option<OptOperand>,
    },
    /// Atomic 16-byte (`hi: None`) or 32-byte (`hi: Some(_)`) default-RAM SIMD load/store via
    /// inline TLB fast path with atomic `helper_mem_{load,store}_{pair,quad}` cold fallback.
    VecMem {
        /// `true` for store (`[addr] = lo [, hi]`), `false` for load (`lo [, hi] = [addr]`).
        is_store: bool,
        /// Base guest address operand (zero-extended to `u64`).
        addr: OptOperand,
        /// Low 16-byte vector slice (`[addr .. addr + 16)`).
        lo: VecLoc,
        /// Optional high 16-byte vector slice (`[addr + 16 .. addr + 32)`).
        hi: Option<VecLoc>,
    },
    /// Native Tier-2 AVX2 masked indexed gather (`vpgather*` / `vgather*`), reading active lanes
    /// via inline TLB into SSA temporaries and committing `dst` + zeroing `mask` atomically.
    AvxGather {
        /// Byte offset of destination vector register (`XMMd`/`YMMd`) in `Register` space.
        dst_reg: u32,
        /// Byte offset of mask vector register (`XMMm`/`YMMm`) in `Register` space.
        mask_reg: u32,
        /// Byte offset of index vector register (`XMMi`/`YMMi`) in `Register` space.
        idx_reg: u32,
        /// Base + displacement address operand (already computed by preceding scalar ops).
        base_addr: OptOperand,
        /// Log2 VSIB index scale (`0, 1, 2, 3` for scale `1, 2, 4, 8`).
        scale_shift: u8,
        /// Index element width in bytes (`4` or `8`).
        idx_bytes: u8,
        /// Loaded element width in bytes (`4` or `8`).
        data_bytes: u8,
        /// Number of active/masked lanes (`2`, `4`, or `8`).
        lanes: u8,
        /// Byte width written/zeroed in `dst_reg` (`16`, `32`, or `64`).
        dst_write_bytes: u8,
        /// Enclosing full vector register width in bytes (`16`, `32`, or `64`) zeroed on `mask_reg`.
        full_vec_bytes: u8,
    },
}

/// Operation kind for [`OptOp::FastSysreg`] (inline mirrored architectural system register or
/// counter access via [`crate::abi::FastSysregState`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FastSysregKind {
    /// Read 64-bit value from `FastSysregState::regs[slot]`.
    ReadSlot {
        /// Slot index (`0..FAST_SYSREG_SLOTS`).
        slot: u8,
    },
    /// Write 64-bit value to `FastSysregState::regs[slot]` and mark `dirty_mask |= 1 << slot`.
    WriteSlot {
        /// Slot index (`0..FAST_SYSREG_SLOTS`).
        slot: u8,
    },
    /// Read live architectural counter `(counter_end_ticks - cur_budget + retired_before)`,
    /// subtracting `FastSysregState::cntvoff` when `sub_cntvoff` is `true` (`CNTVCT_EL0`).
    ReadCounter {
        /// Subtract `FastSysregState::cntvoff` (`true` for virtual counter, `false` for physical).
        sub_cntvoff: bool,
    },
    /// Read `FastSysregState::cntfrq` (`CNTFRQ_EL0`).
    ReadCntfrq,
    /// Pure capability check (`fast_sysregs_ptr != null && (enable_mask & cap_mask) == cap_mask`),
    /// bailing out cleanly to Tier-0 on failure (used for EL0 trap-elided NOPs/barriers/reads).
    CheckCap,
}

/// Operation kind for native Tier-2 128-bit RISC-V Vector ([`OptOp::RvvOp`]) lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RvvOpKind {
    /// Unit-stride vector load `vle{8,16,32,64}.v` (`eew` in `{1, 2, 4, 8}`).
    Vle {
        /// Effective element width in bytes (`1`, `2`, `4`, or `8`).
        eew: u8,
    },
    /// Unit-stride vector store `vse{8,16,32,64}.v` (`eew` in `{1, 2, 4, 8}`).
    Vse {
        /// Effective element width in bytes (`1`, `2`, `4`, or `8`).
        eew: u8,
    },
    /// `vadd.vv vd, vs2, vs1`.
    VaddVv,
    /// `vadd.vx vd, vs2, rs1`.
    VaddVx,
    /// `vadd.vi vd, vs2, simm5`.
    VaddVi,
    /// `vsub.vv vd, vs2, vs1` (`vs2 - vs1`).
    VsubVv,
    /// `vsub.vx vd, vs2, rs1` (`vs2 - rs1`).
    VsubVx,
    /// `vand.vv vd, vs2, vs1`.
    VandVv,
    /// `vand.vx vd, vs2, rs1`.
    VandVx,
    /// `vand.vi vd, vs2, simm5`.
    VandVi,
    /// `vor.vv vd, vs2, vs1`.
    VorVv,
    /// `vor.vx vd, vs2, rs1`.
    VorVx,
    /// `vor.vi vd, vs2, simm5`.
    VorVi,
    /// `vxor.vv vd, vs2, vs1`.
    VxorVv,
    /// `vxor.vx vd, vs2, rs1`.
    VxorVx,
    /// `vxor.vi vd, vs2, simm5`.
    VxorVi,
    /// `vmul.vv vd, vs2, vs1`.
    VmulVv,
    /// `vmadd.vv vd, vs1, vs2` (`vs1 * vd + vs2`).
    VmaddVv,
    /// `vmacc.vv vd, vs1, vs2` (`vs1 * vs2 + vd`).
    VmaccVv,
    /// `vfadd.vv vd, vs2, vs1` (`f32`/`f64`).
    VfaddVv,
    /// `vfsub.vv vd, vs2, vs1` (`f32`/`f64`).
    VfsubVv,
    /// `vfmul.vv vd, vs2, vs1` (`f32`/`f64`).
    VfmulVv,
}

impl RvvOpKind {
    /// Returns `true` when this RVV op stores to guest RAM (`vse*.v`).
    #[inline]
    #[must_use]
    pub const fn is_store(self) -> bool {
        matches!(self, Self::Vse { .. })
    }

    /// Returns `true` when this RVV op loads from guest RAM (`vle*.v`).
    #[inline]
    #[must_use]
    pub const fn is_load(self) -> bool {
        matches!(self, Self::Vle { .. })
    }
}

/// Precision width of an extended scalar IEEE-754 operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FpArchFlavor {
    /// x86 / x86-64 SSE/AVX (`DENORMAL` on subnormals, Intel `0x8000...` overflow/NaN sentinel).
    X86,
    /// AArch64 scalar/NEON (no `DENORMAL` when `FZ=0`, ARMv8 NaN->`0` & saturating bounds).
    Aarch64,
    /// RISC-V64 (`F`/`D`/`Zfa`; `F32` NaN-unboxed/boxed with `0xffff_ffff` upper32, canonical qNaN).
    Riscv64,
}

/// Extended scalar IEEE-754 operation kind for [`OptOp::FloatExt`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VecLoc {
    /// 16-byte slice in guest `Register` space (`[offset .. offset + 16)`).
    Reg(u32),
    /// 16-byte slice in packed `Unique` scratch buffer (`[offset .. offset + 16)`).
    Unique(u32),
}

/// Packed floating-point lane geometry inside a 128-bit SIMD slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VecFpShape {
    /// Two `f32` lanes in `[0..8)`; upper 64 bits `[8..16)` of destination are zeroed (NEON `.2s`).
    F32x2ZeroHi,
    /// Four `f32` lanes in `[0..16)` (`XMM` / `YMM` half / NEON `.4s`).
    F32x4,
    /// Two `f64` lanes in `[0..16)` (`XMM` / `YMM` half / NEON `.2d`).
    F64x2,
}

/// Packed 128-bit IEEE-754 SIMD operation kind for [`OptOp::VecFloat`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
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

/// Element lane width for [`OptOp::VecInt`] operations (`1`, `2`, `4`, or `8` bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VecIntElem {
    /// 16 x `i8`/`u8` lanes (`I8X16`).
    B1,
    /// 8 x `i16`/`u16` lanes (`I16X8`).
    B2,
    /// 4 x `i32`/`u32` lanes (`I32X4`).
    B4,
    /// 2 x `i64`/`u64` lanes (`I64X2`).
    B8,
}

impl VecIntElem {
    /// Element width in bytes (`1`, `2`, `4`, or `8`).
    #[inline]
    #[must_use]
    pub const fn bytes(self) -> u8 {
        match self {
            Self::B1 => 1,
            Self::B2 => 2,
            Self::B4 => 4,
            Self::B8 => 8,
        }
    }

    /// Element width in bits (`8`, `16`, `32`, or `64`).
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.bytes() * 8
    }

    /// Number of lanes inside one 128-bit vector (`16`, `8`, `4`, or `2`).
    #[inline]
    #[must_use]
    pub const fn lanes(self) -> u8 {
        16 / self.bytes()
    }
}

/// Destination of an [`OptOp::VecInt`] operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VecIntDest {
    /// 16-byte packed vector slice in `Register` or `Unique` space.
    Vec(VecLoc),
    /// Scalar `1/2/4/8`-byte register or unique destination (`MovMsk`, `ExtractLane`, `IsZero`).
    Scalar(OptDest),
    /// No operand destination (used by [`VecIntKind::ZeroBank`] for `VZEROUPPER`/`VZEROALL`).
    None,
}

/// Operation kind for native Tier-2 128-bit integer/bitwise/shuffle SIMD ([`OptOp::VecInt`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VecIntKind {
    /// Lane-independent `dst = a & b`.
    And,
    /// Lane-independent `dst = (!a) & b` (x86 `pandn`/`vpandn`/`vandnp*` semantics).
    AndNot,
    /// Lane-independent `dst = a | b`.
    Or,
    /// Lane-independent `dst = a ^ b`.
    Xor,
    /// Lane-independent `dst = !a`.
    Not,
    /// Scalar boolean `dst = (a == 0) ? 1 : 0` via `!vany_true(a)`.
    IsZero,
    /// Wrapping lane-wise `a + b`.
    Add(VecIntElem),
    /// Wrapping lane-wise `a - b`.
    Sub(VecIntElem),
    /// Signed saturating `a + b` (`B1` or `B2`).
    AddSatS(VecIntElem),
    /// Unsigned saturating `a + b` (`B1` or `B2`).
    AddSatU(VecIntElem),
    /// Signed saturating `a - b` (`B1` or `B2`).
    SubSatS(VecIntElem),
    /// Unsigned saturating `a - b` (`B1` or `B2`).
    SubSatU(VecIntElem),
    /// Unsigned rounding average `(a + b + 1) >> 1` (`B1` or `B2`, `vpavgb`/`vpavgw`).
    AvgU(VecIntElem),
    /// Low-half lane-wise multiply `a * b` (`B2` or `B4`, `vpmullw`/`vpmulld`).
    MulLo(VecIntElem),
    /// Even-lane unsigned `u32 * u32 -> u64` multiply (`vpmuludq`).
    MulEvenU32,
    /// Lane-wise absolute value `|a|` (`B1`, `B2`, or `B4`, `vpabsb`/`vpabsw`/`vpabsd`).
    Abs(VecIntElem),
    /// Lane-wise `a == b` producing all-1s / 0 mask per lane.
    CmpEq(VecIntElem),
    /// Lane-wise signed `a > b` producing all-1s / 0 mask per lane.
    CmpGtS(VecIntElem),
    /// Lane-wise unsigned `a > b` producing all-1s / 0 mask per lane (AArch64 `cmhi`).
    CmpGtU(VecIntElem),
    /// Lane-wise unsigned min (`B1`, `B2`, or `B4`).
    MinU(VecIntElem),
    /// Lane-wise unsigned max (`B1`, `B2`, or `B4`).
    MaxU(VecIntElem),
    /// Lane-wise signed min (`B1`, `B2`, or `B4`).
    MinS(VecIntElem),
    /// Lane-wise signed max (`B1`, `B2`, or `B4`).
    MaxS(VecIntElem),
    /// Pairwise unsigned min across `(a, b)` (AArch64 NEON `uminp`, `B1`/`B2`/`B4`).
    PairMinU(VecIntElem),
    /// Pairwise unsigned max across `(a, b)` (AArch64 NEON `umaxp`, `B1`/`B2`/`B4`).
    PairMaxU(VecIntElem),
    /// Pairwise wrapping add across `(a, b)` (AArch64 NEON `addp`, `B1`/`B2`/`B4`/`B8`).
    PairAdd(VecIntElem),
    /// Extract MSB of each lane of `a` (and optional upper 128-bit `b`) into scalar `dst`.
    MovMsk(VecIntElem),
    /// Lane-wise logical shift left by immediate `cnt` (`cnt >= elem.bits()` => `0`).
    ShlImm {
        /// Element width (`B2`, `B4`, or `B8`).
        elem: VecIntElem,
        /// Immediate shift count (`0..=255`).
        cnt: u8,
    },
    /// Lane-wise logical shift right by immediate `cnt` (`cnt >= elem.bits()` => `0`).
    ShrUImm {
        /// Element width (`B2`, `B4`, or `B8`).
        elem: VecIntElem,
        /// Immediate shift count (`0..=255`).
        cnt: u8,
    },
    /// Lane-wise arithmetic shift right by immediate `cnt` (`cnt >= elem.bits()` => sign fill).
    ShrSImm {
        /// Element width (`B2` or `B4`).
        elem: VecIntElem,
        /// Immediate shift count (`0..=255`).
        cnt: u8,
    },
    /// Lane-wise logical shift left by low 64-bit count in `b` (x86 saturating count).
    ShlCountVec(VecIntElem),
    /// Lane-wise logical shift right by low 64-bit count in `b` (x86 saturating count).
    ShrUCountVec(VecIntElem),
    /// Lane-wise arithmetic shift right by low 64-bit count in `b` (x86 saturating count).
    ShrSCountVec(VecIntElem),
    /// 128-bit byte shift left (`vpslldq`/`pslldq`, `cnt >= 16` => `0`).
    ByteShl(u8),
    /// 128-bit byte shift right (`vpsrldq`/`psrldq`, `cnt >= 16` => `0`).
    ByteShr(u8),
    /// `pshufb`/`vpshufb`: `swizzle(a, band(b, 0x8F))` (control bit 7 zeros output byte).
    SwizzleX86,
    /// Fixed 16-byte shuffle of `(a, b)` using 16 byte indices in `0..32` (`0..15=a`, `16..31=b`).
    Shuffle16([u8; 16]),
    /// Broadcast `scalar` (if `Some`) or lane 0 of `a` across all `elem` lanes.
    Splat(VecIntElem),
    /// Zero-extended lane-0 insert (`vmovd`/`vmovq` -> XMM: `[0..elem]=scalar`, `[elem..16]=0`).
    ScalarToVecZero(VecIntElem),
    /// Insert `scalar` into lane `idx` of `a` (`vpinsr*`).
    InsertLane {
        /// Element width.
        elem: VecIntElem,
        /// Lane index (`0..elem.lanes()`).
        idx: u8,
    },
    /// Extract lane `idx` of `a` into scalar `dst` (zero-extended to `dst.size()`).
    ExtractLane {
        /// Element width.
        elem: VecIntElem,
        /// Lane index (`0..elem.lanes()`).
        idx: u8,
    },
    /// Variable byte blend (`vpblendvb`/`pblendvb`): per byte, `MSB(c) ? b : a`.
    BlendVarByte,
    /// Signed-to-signed saturating narrow (`vpacksswb`/`vpackssdw`, `elem` = source `B2` or `B4`).
    PackSS(VecIntElem),
    /// Signed-to-unsigned saturating narrow (`vpackuswb`/`vpackusdw`, `elem` = source `B2` or `B4`).
    PackUS(VecIntElem),
    /// Sign-extend low elements of `a` from `src` width to `dst` width (`vpmovsx*`).
    WidenS {
        /// Source element width.
        src: VecIntElem,
        /// Destination element width (strictly wider than `src`).
        dst: VecIntElem,
    },
    /// Zero-extend low elements of `a` from `src` width to `dst` width (`vpmovzx*`).
    WidenU {
        /// Source element width.
        src: VecIntElem,
        /// Destination element width (strictly wider than `src`).
        dst: VecIntElem,
    },
    /// Zero bytes `[start_off..end_off)` of `count` registers starting at `base` with stride `stride`.
    ZeroBank {
        /// Base byte offset of register 0 (e.g. `ZMM0`).
        base: u32,
        /// Stride in bytes between consecutive registers (e.g. `64`).
        stride: u16,
        /// Number of registers in the bank (`1..=32`, e.g. `16` on x86-64).
        count: u8,
        /// First zeroed byte offset within each register (multiple of 16, e.g. `16` for `VZEROUPPER`).
        start_off: u8,
        /// End zeroed byte offset within each register (multiple of 16, e.g. `64`).
        end_off: u8,
    },
}

/// Returns up to four scalar destinations written by `op` (splitting 16-byte vector outputs into
/// two 8-byte halves, and 32-byte [`OptOp::VecMem`] loads into four 8-byte halves).
#[must_use]
pub(crate) fn opt_op_dests(op: OptOp) -> [Option<OptDest>; 4] {
    let vec_pair = |loc: VecLoc| -> (Option<OptDest>, Option<OptDest>) {
        match loc {
            VecLoc::Reg(off) => (
                Some(OptDest::Reg {
                    offset: off,
                    size: 8,
                }),
                Some(OptDest::Reg {
                    offset: off.saturating_add(8),
                    size: 8,
                }),
            ),
            VecLoc::Unique(off) => (
                Some(OptDest::Unique {
                    offset: off,
                    size: 8,
                }),
                Some(OptDest::Unique {
                    offset: off.saturating_add(8),
                    size: 8,
                }),
            ),
        }
    };
    match op {
        OptOp::Alu { dst, .. }
        | OptOp::SubPiece { dst, .. }
        | OptOp::LoadRam { dst, .. }
        | OptOp::LoadSpace { dst, .. }
        | OptOp::DivRem { dst, .. }
        | OptOp::UMulHi { dst, .. }
        | OptOp::Float { dst, .. }
        | OptOp::FloatExt { dst, .. } => [Some(dst), None, None, None],
        OptOp::CsrAccess { dst, .. } | OptOp::FastSysreg { dst, .. } => [dst, None, None, None],
        OptOp::VecFloat { dst, .. }
        | OptOp::VecInt {
            dst: VecIntDest::Vec(dst),
            ..
        } => {
            let (d0, d1) = vec_pair(dst);
            [d0, d1, None, None]
        }
        OptOp::VecInt {
            dst: VecIntDest::Scalar(d),
            ..
        } => [Some(d), None, None, None],
        OptOp::VecMem {
            is_store: false,
            lo,
            hi,
            ..
        } => {
            let (d0, d1) = vec_pair(lo);
            let (d2, d3) = hi.map_or((None, None), vec_pair);
            [d0, d1, d2, d3]
        }
        OptOp::LoadRamPair { dst_lo, dst_hi, .. } => [Some(dst_lo), Some(dst_hi), None, None],
        OptOp::UDiv128 { dst_q, dst_r, .. } | OptOp::SDiv128 { dst_q, dst_r, .. } => {
            [Some(dst_q), Some(dst_r), None, None]
        }
        _ => [None, None, None, None],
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

/// Internal lowering policy enabling frame-backed wide stores, safe `CALLOTHER` fast paths,
/// in-place `CALLOTHER`/CSR trampolines, and Tier-2 RVV/AVX2 gather lowering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LowerPolicy {
    pub(crate) inline_safe_callothers: bool,
    pub(crate) single_vcpu: bool,
    pub(crate) allow_wide_store: bool,
    pub(crate) allow_tier2_ext: bool,
    pub(crate) allow_float: bool,
    pub(crate) allow_fp_ext: bool,
    pub(crate) allow_fma: bool,
    pub(crate) strict_fp: bool,
    pub(crate) allow_callother_inline: bool,
    pub(crate) allow_csr_inline: bool,
    pub(crate) allow_rvv_inline: bool,
    pub(crate) allow_avx_gather: bool,
    pub(crate) elide_a64_fp_check: bool,
    pub(crate) allow_fast_sysregs: bool,
}
