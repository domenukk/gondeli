//! Pure Mid-IR operator enumerations and bit-width helper functions.

use gndli_core::{AddressSpaceId, AddressSpaceKind, Varnode};
use gndli_sleigh::{IsaInfo, PcodeInst, PcodeOp};
use serde::{Deserialize, Serialize};

/// Compute a `u128` bitmask for `bits` in `0..=128` (returns `u128::MAX` for `bits >= 128`).
#[must_use]
pub const fn bit_mask(bits: u16) -> u128 {
    if bits == 0 {
        0
    } else if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

/// Mask `value` down to its lowest `bits` bits (no-op for `bits >= 128`).
#[must_use]
pub const fn mask_u128(value: u128, bits: u16) -> u128 {
    value & bit_mask(bits)
}

/// Sign-extend the lowest `bits` bits (`1..=128`) of `value` into a signed `i128`.
#[must_use]
pub const fn sext_u128(value: u128, bits: u16) -> i128 {
    if bits == 0 {
        0
    } else if bits >= 128 {
        value as i128
    } else {
        let shift = 128 - bits;
        ((value << shift) as i128) >> shift
    }
}

/// Pure unary operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum UnaryOp {
    /// Two's-complement integer negation (`-x`).
    Neg,
    /// Bitwise NOT (`~x`).
    BitNot,
    /// Logical boolean NOT (`!x`, returns 1-bit boolean).
    BoolNot,
    /// Population count (number of set bits).
    PopCount,
    /// Count leading zero bits.
    LzCount,
    /// Byte-order reversal (`bswap`).
    Bswap,
    /// Floating-point negation.
    FloatNeg,
    /// Floating-point absolute value.
    FloatAbs,
    /// Floating-point square root.
    FloatSqrt,
    /// Floating-point NaN predicate (returns 1-bit boolean).
    FloatNaN,
    /// Floating-point ceiling.
    FloatCeil,
    /// Floating-point floor.
    FloatFloor,
    /// Floating-point round to nearest.
    FloatRound,
    /// Floating-point truncate toward zero (to integer of `bits` width).
    FloatTrunc,
}

impl UnaryOp {
    /// Return `true` when this operator produces a 1-bit boolean predicate.
    #[must_use]
    pub const fn is_predicate(self) -> bool {
        matches!(self, Self::BoolNot | Self::FloatNaN)
    }

    /// Return `true` when this operator is a floating-point operation.
    #[must_use]
    pub const fn is_float(self) -> bool {
        matches!(
            self,
            Self::FloatNeg
                | Self::FloatAbs
                | Self::FloatSqrt
                | Self::FloatNaN
                | Self::FloatCeil
                | Self::FloatFloor
                | Self::FloatRound
                | Self::FloatTrunc
        )
    }

    /// Return the canonical lowercase mnemonic for this unary operator.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Neg => "neg",
            Self::BitNot => "not",
            Self::BoolNot => "bool_not",
            Self::PopCount => "popcount",
            Self::LzCount => "lzcount",
            Self::Bswap => "bswap",
            Self::FloatNeg => "fneg",
            Self::FloatAbs => "fabs",
            Self::FloatSqrt => "fsqrt",
            Self::FloatNaN => "fnan",
            Self::FloatCeil => "fceil",
            Self::FloatFloor => "ffloor",
            Self::FloatRound => "fround",
            Self::FloatTrunc => "ftrunc",
        }
    }
}

/// Pure binary operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BinaryOp {
    /// Wrapping integer addition.
    Add,
    /// Wrapping integer subtraction.
    Sub,
    /// Wrapping integer multiplication.
    Mul,
    /// Unsigned integer division.
    UDiv,
    /// Signed integer division.
    SDiv,
    /// Unsigned integer remainder.
    URem,
    /// Signed integer remainder.
    SRem,
    /// Unsigned addition carry flag (1-bit).
    Carry,
    /// Signed addition overflow flag (1-bit).
    SCarry,
    /// Signed subtraction borrow/overflow flag (1-bit).
    SBorrow,
    /// Bitwise AND.
    BitAnd,
    /// Bitwise OR.
    BitOr,
    /// Bitwise XOR.
    BitXor,
    /// Logical shift left (shifts `>= bits` yield `0`).
    Shl,
    /// Logical shift right (shifts `>= bits` yield `0`).
    LShr,
    /// Arithmetic shift right (shifts `>= bits` yield sign-fill).
    AShr,
    /// Rotate left.
    Rol,
    /// Rotate right.
    Ror,
    /// Integer equality (1-bit).
    Eq,
    /// Integer inequality (1-bit).
    Ne,
    /// Unsigned less-than (1-bit).
    ULt,
    /// Unsigned less-than-or-equal (1-bit).
    ULe,
    /// Unsigned greater-than (1-bit).
    UGt,
    /// Unsigned greater-than-or-equal (1-bit).
    UGe,
    /// Signed less-than (1-bit).
    SLt,
    /// Signed less-than-or-equal (1-bit).
    SLe,
    /// Signed greater-than (1-bit).
    SGt,
    /// Signed greater-than-or-equal (1-bit).
    SGe,
    /// Unsigned minimum.
    UMin,
    /// Unsigned maximum.
    UMax,
    /// Signed minimum.
    SMin,
    /// Signed maximum.
    SMax,
    /// Logical boolean AND (1-bit).
    BoolAnd,
    /// Logical boolean OR (1-bit).
    BoolOr,
    /// Logical boolean XOR (1-bit).
    BoolXor,
    /// Floating-point addition.
    FAdd,
    /// Floating-point subtraction.
    FSub,
    /// Floating-point multiplication.
    FMul,
    /// Floating-point division.
    FDiv,
    /// Floating-point equality (1-bit).
    FEq,
    /// Floating-point inequality (1-bit).
    FNe,
    /// Floating-point less-than (1-bit).
    FLt,
    /// Floating-point less-than-or-equal (1-bit).
    FLe,
}

impl BinaryOp {
    /// Return `true` when this operator produces a 1-bit boolean or flag result.
    #[must_use]
    pub const fn is_predicate(self) -> bool {
        matches!(
            self,
            Self::Carry
                | Self::SCarry
                | Self::SBorrow
                | Self::Eq
                | Self::Ne
                | Self::ULt
                | Self::ULe
                | Self::UGt
                | Self::UGe
                | Self::SLt
                | Self::SLe
                | Self::SGt
                | Self::SGe
                | Self::BoolAnd
                | Self::BoolOr
                | Self::BoolXor
                | Self::FEq
                | Self::FNe
                | Self::FLt
                | Self::FLe
        )
    }

    /// Return `true` when this operator is commutative.
    #[must_use]
    pub const fn is_commutative(self) -> bool {
        matches!(
            self,
            Self::Add
                | Self::Mul
                | Self::Carry
                | Self::SCarry
                | Self::BitAnd
                | Self::BitOr
                | Self::BitXor
                | Self::Eq
                | Self::Ne
                | Self::UMin
                | Self::UMax
                | Self::SMin
                | Self::SMax
                | Self::BoolAnd
                | Self::BoolOr
                | Self::BoolXor
        )
    }

    /// Return `true` when this operator is an integer comparison.
    #[must_use]
    pub const fn is_int_cmp(self) -> bool {
        matches!(
            self,
            Self::Eq
                | Self::Ne
                | Self::ULt
                | Self::ULe
                | Self::UGt
                | Self::UGe
                | Self::SLt
                | Self::SLe
                | Self::SGt
                | Self::SGe
        )
    }

    /// Return the logically negated comparison operator, if applicable.
    #[must_use]
    pub const fn invert_cmp(self) -> Option<Self> {
        match self {
            Self::Eq => Some(Self::Ne),
            Self::Ne => Some(Self::Eq),
            Self::ULt => Some(Self::UGe),
            Self::ULe => Some(Self::UGt),
            Self::UGt => Some(Self::ULe),
            Self::UGe => Some(Self::ULt),
            Self::SLt => Some(Self::SGe),
            Self::SLe => Some(Self::SGt),
            Self::SGt => Some(Self::SLe),
            Self::SGe => Some(Self::SLt),
            Self::FEq => Some(Self::FNe),
            Self::FNe => Some(Self::FEq),
            _ => None,
        }
    }

    /// Return the operator obtained by swapping `lhs` and `rhs`, if applicable.
    #[must_use]
    pub const fn swap_cmp(self) -> Option<Self> {
        match self {
            Self::Eq => Some(Self::Eq),
            Self::Ne => Some(Self::Ne),
            Self::ULt => Some(Self::UGt),
            Self::ULe => Some(Self::UGe),
            Self::UGt => Some(Self::ULt),
            Self::UGe => Some(Self::ULe),
            Self::SLt => Some(Self::SGt),
            Self::SLe => Some(Self::SGe),
            Self::SGt => Some(Self::SLt),
            Self::SGe => Some(Self::SLe),
            Self::FEq => Some(Self::FEq),
            Self::FNe => Some(Self::FNe),
            _ => None,
        }
    }

    /// Return `true` when this operator is a floating-point arithmetic or comparison op.
    #[must_use]
    pub const fn is_float(self) -> bool {
        matches!(
            self,
            Self::FAdd
                | Self::FSub
                | Self::FMul
                | Self::FDiv
                | Self::FEq
                | Self::FNe
                | Self::FLt
                | Self::FLe
        )
    }

    /// Return the canonical lowercase mnemonic for this binary operator.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::UDiv => "udiv",
            Self::SDiv => "sdiv",
            Self::URem => "urem",
            Self::SRem => "srem",
            Self::Carry => "carry",
            Self::SCarry => "scarry",
            Self::SBorrow => "sborrow",
            Self::BitAnd => "and",
            Self::BitOr => "or",
            Self::BitXor => "xor",
            Self::Shl => "shl",
            Self::LShr => "lshr",
            Self::AShr => "ashr",
            Self::Rol => "rol",
            Self::Ror => "ror",
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::ULt => "ult",
            Self::ULe => "ule",
            Self::UGt => "ugt",
            Self::UGe => "uge",
            Self::SLt => "slt",
            Self::SLe => "sle",
            Self::SGt => "sgt",
            Self::SGe => "sge",
            Self::UMin => "umin",
            Self::UMax => "umax",
            Self::SMin => "smin",
            Self::SMax => "smax",
            Self::BoolAnd => "bool_and",
            Self::BoolOr => "bool_or",
            Self::BoolXor => "bool_xor",
            Self::FAdd => "fadd",
            Self::FSub => "fsub",
            Self::FMul => "fmul",
            Self::FDiv => "fdiv",
            Self::FEq => "feq",
            Self::FNe => "fne",
            Self::FLt => "flt",
            Self::FLe => "fle",
        }
    }
}

/// Conversion kind for [`crate::ir::PureExpr::Cast`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CastKind {
    /// Zero-extend to a wider or equal integer width.
    ZExt,
    /// Sign-extend to a wider or equal integer width.
    SExt,
    /// Truncate to a narrower or equal integer width.
    Trunc,
    /// Convert signed integer to floating-point.
    IntToFloat,
    /// Convert between floating-point widths.
    FloatToFloat,
    /// Convert floating-point to signed integer (truncate toward zero).
    FloatToInt,
    /// Reinterpret raw bits without conversion.
    Bitcast,
    /// Convert pointer to integer.
    PtrToInt,
    /// Convert integer to pointer.
    IntToPtr,
}

impl CastKind {
    /// Return the canonical lowercase mnemonic for this cast conversion.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ZExt => "zext",
            Self::SExt => "sext",
            Self::Trunc => "trunc",
            Self::IntToFloat => "int2float",
            Self::FloatToFloat => "float2float",
            Self::FloatToInt => "float2int",
            Self::Bitcast => "bitcast",
            Self::PtrToInt => "ptr2int",
            Self::IntToPtr => "int2ptr",
        }
    }
}

/// Return the canonical uppercase SLEIGH mnemonic for a [`PcodeOp`].
#[must_use]
pub const fn format_pcode_opcode(op: PcodeOp) -> &'static str {
    match op {
        PcodeOp::Copy => "COPY",
        PcodeOp::Load => "LOAD",
        PcodeOp::Store => "STORE",
        PcodeOp::Branch => "BRANCH",
        PcodeOp::CBranch => "CBRANCH",
        PcodeOp::BranchInd => "BRANCHIND",
        PcodeOp::Call => "CALL",
        PcodeOp::CallInd => "CALLIND",
        PcodeOp::CallOther => "CALLOTHER",
        PcodeOp::Return => "RETURN",
        PcodeOp::IntEqual => "INT_EQUAL",
        PcodeOp::IntNotEqual => "INT_NOTEQUAL",
        PcodeOp::IntSLess => "INT_SLESS",
        PcodeOp::IntSLessEqual => "INT_SLESSEQUAL",
        PcodeOp::IntLess => "INT_LESS",
        PcodeOp::IntLessEqual => "INT_LESSEQUAL",
        PcodeOp::IntZExt => "INT_ZEXT",
        PcodeOp::IntSExt => "INT_SEXT",
        PcodeOp::IntAdd => "INT_ADD",
        PcodeOp::IntSub => "INT_SUB",
        PcodeOp::IntCarry => "INT_CARRY",
        PcodeOp::IntSCarry => "INT_SCARRY",
        PcodeOp::IntSBorrow => "INT_SBORROW",
        PcodeOp::Int2Comp => "INT_2COMP",
        PcodeOp::IntNegate => "INT_NEGATE",
        PcodeOp::IntXor => "INT_XOR",
        PcodeOp::IntAnd => "INT_AND",
        PcodeOp::IntOr => "INT_OR",
        PcodeOp::IntLeft => "INT_LEFT",
        PcodeOp::IntRight => "INT_RIGHT",
        PcodeOp::IntSRight => "INT_SRIGHT",
        PcodeOp::IntMult => "INT_MULT",
        PcodeOp::IntDiv => "INT_DIV",
        PcodeOp::IntSDiv => "INT_SDIV",
        PcodeOp::IntRem => "INT_REM",
        PcodeOp::IntSRem => "INT_SREM",
        PcodeOp::BoolNegate => "BOOL_NEGATE",
        PcodeOp::BoolXor => "BOOL_XOR",
        PcodeOp::BoolAnd => "BOOL_AND",
        PcodeOp::BoolOr => "BOOL_OR",
        PcodeOp::FloatEqual => "FLOAT_EQUAL",
        PcodeOp::FloatNotEqual => "FLOAT_NOTEQUAL",
        PcodeOp::FloatLess => "FLOAT_LESS",
        PcodeOp::FloatLessEqual => "FLOAT_LESSEQUAL",
        PcodeOp::FloatNaN => "FLOAT_NAN",
        PcodeOp::FloatAdd => "FLOAT_ADD",
        PcodeOp::FloatDiv => "FLOAT_DIV",
        PcodeOp::FloatMult => "FLOAT_MULT",
        PcodeOp::FloatSub => "FLOAT_SUB",
        PcodeOp::FloatNeg => "FLOAT_NEG",
        PcodeOp::FloatAbs => "FLOAT_ABS",
        PcodeOp::FloatSqrt => "FLOAT_SQRT",
        PcodeOp::FloatInt2Float => "INT2FLOAT",
        PcodeOp::FloatFloat2Float => "FLOAT2FLOAT",
        PcodeOp::FloatTrunc => "TRUNC",
        PcodeOp::FloatCeil => "CEIL",
        PcodeOp::FloatFloor => "FLOOR",
        PcodeOp::FloatRound => "ROUND",
        PcodeOp::Piece => "PIECE",
        PcodeOp::SubPiece => "SUBPIECE",
        PcodeOp::Insert => "INSERT",
        PcodeOp::ZPull => "EXTRACT",
        PcodeOp::SPull => "SPULL",
        PcodeOp::PopCount => "POPCOUNT",
        PcodeOp::LzCount => "LZCOUNT",
    }
}

pub(crate) fn format_space_name(space: AddressSpaceId, info: Option<&IsaInfo>) -> String {
    info.and_then(|i| i.space(space))
        .map_or_else(|| format!("s{}", space.0), |s| s.name.clone())
}

pub(crate) fn format_varnode(vn: Varnode, info: Option<&IsaInfo>) -> String {
    if let Some(info) = info
        && let Some(sp) = info.space(vn.space)
    {
        return match sp.kind {
            AddressSpaceKind::Constant => format!("0x{:x}:{}", vn.offset, vn.size),
            AddressSpaceKind::Register => info.registers.exact(vn).map_or_else(
                || format!("{}[0x{:x}:{}]", sp.name, vn.offset, vn.size),
                |r| r.name.clone(),
            ),
            AddressSpaceKind::Unique => format!("u_{:x}:{}", vn.offset, vn.size),
            _ => format!("{}[0x{:x}:{}]", sp.name, vn.offset, vn.size),
        };
    }
    format!("s{}[0x{:x}:{}]", vn.space.0, vn.offset, vn.size)
}

fn format_branch_target(vn: Varnode, info: Option<&IsaInfo>, fallback: &str) -> String {
    if info
        .and_then(|i| i.space(vn.space))
        .is_some_and(|s| s.kind == AddressSpaceKind::Constant)
    {
        let bits = (vn.size.clamp(1, 8) * 8) as u16;
        format!("rel({:+})", sext_u128(u128::from(vn.offset), bits) as i64)
    } else {
        fallback.to_string()
    }
}

pub(crate) fn format_pcode_text(
    inst: &PcodeInst,
    info: Option<&IsaInfo>,
    opcode: &str,
    output: Option<&str>,
    inputs: &[String],
) -> String {
    let prefix = output.map_or(String::new(), |d| format!("{d} = "));
    let body = match inst.op {
        PcodeOp::Load if inputs.len() >= 2 => {
            let sp = inst
                .target_space
                .map_or_else(|| "ram".to_string(), |s| format_space_name(s, info));
            format!(
                "LOAD {sp}[{}]:{}",
                inputs[1],
                inst.output.map_or(0, |v| v.size)
            )
        }
        PcodeOp::Store if inputs.len() >= 3 => {
            let sp = inst
                .target_space
                .map_or_else(|| "ram".to_string(), |s| format_space_name(s, info));
            format!(
                "STORE {sp}[{}]:{} <- {}",
                inputs[1], inst.inputs[2].size, inputs[2]
            )
        }
        PcodeOp::CallOther => {
            let name = inst
                .user_op
                .and_then(|u| info.and_then(|i| i.user_op_name(u)))
                .map_or_else(
                    || {
                        inst.user_op
                            .map_or_else(|| "unknown".to_string(), |u| format!("userop#{}", u.0))
                    },
                    str::to_string,
                );
            format!(
                "CALLOTHER {name}({})",
                inputs.get(1..).unwrap_or(&[]).join(", ")
            )
        }
        PcodeOp::Branch if !inputs.is_empty() => {
            format!(
                "BRANCH {}",
                format_branch_target(inst.inputs[0], info, &inputs[0])
            )
        }
        PcodeOp::CBranch if inputs.len() >= 2 => format!(
            "CBRANCH {}, {}",
            format_branch_target(inst.inputs[0], info, &inputs[0]),
            inputs[1]
        ),
        _ if inputs.is_empty() => opcode.to_string(),
        _ => format!("{opcode} {}", inputs.join(", ")),
    };
    format!("{prefix}{body}")
}
