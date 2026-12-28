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
