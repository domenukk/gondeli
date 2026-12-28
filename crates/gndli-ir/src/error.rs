//! Error types returned by `gndli-ir` lowering, optimization, and verification passes.

use gndli_core::{Address, BlockId};
use thiserror::Error;

use crate::ir::{EffectId, ExprId, MemVer, SlotId, ValueId};

/// Errors produced when lowering, transforming, or verifying a [`crate::MidFunc`].
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum IrError {
    /// Entry block referenced by a function does not exist in `MidFunc::blocks`.
    #[error("entry block {0} is missing from function")]
    MissingEntryBlock(BlockId),

    /// A [`BlockId`] referenced by a terminator, phi, or edge does not exist.
    #[error("missing block {target} referenced from block {from}")]
    MissingBlock {
        /// Referring block.
        from: BlockId,
        /// Missing target block.
        target: BlockId,
    },

    /// A block in `MidFunc::blocks` has an `id` field that does not match its map key.
    #[error("block map key {key} disagrees with MidBlock::id {field}")]
    BlockIdMismatch {
        /// Key in `MidFunc::blocks`.
        key: BlockId,
        /// Stored `MidBlock::id`.
        field: BlockId,
    },

    /// A block in `MidFunc::blocks` is unreachable from `MidFunc::entry`.
    #[error("block {0} is unreachable from entry")]
    UnreachableBlock(BlockId),

    /// An SSA [`ValueId`] index is out of bounds.
    #[error("value id {0} is out of bounds (len {1})")]
    ValueOutOfBounds(ValueId, usize),

    /// A [`PureExpr`](crate::PureExpr) [`ExprId`] index is out of bounds.
    #[error("expr id {0} is out of bounds (len {1})")]
    ExprOutOfBounds(ExprId, usize),

    /// An [`EffectId`] index is out of bounds.
    #[error("effect id {0} is out of bounds (len {1})")]
    EffectOutOfBounds(EffectId, usize),

    /// A [`MemVer`] index is out of bounds.
    #[error("memory version {0} is out of bounds (count {1})")]
    MemVerOutOfBounds(MemVer, u32),

    /// A [`SlotId`] index is out of bounds.
    #[error("slot id {0} is out of bounds (len {1})")]
    SlotOutOfBounds(SlotId, usize),

    /// An effect appears more than once across active block effect lists.
    #[error("effect {0} appears more than once in block effect lists")]
    DuplicateEffect(EffectId),

    /// An SSA value has more than one definition.
    #[error("SSA value {value} defined more than once ({detail})")]
    MultipleValueDefinitions {
        /// Multiply-defined value.
        value: ValueId,
        /// Location detail.
        detail: String,
    },

    /// A [`MemVer`] has more than one definition.
    #[error("memory version {mem} defined more than once ({detail})")]
    MultipleMemDefinitions {
        /// Multiply-defined memory version.
        mem: MemVer,
        /// Location detail.
        detail: String,
    },

    /// A referenced SSA value has no definition.
    #[error("SSA value {value} used in block {block} has no definition")]
    UndefinedValue {
        /// Undefined value.
        value: ValueId,
        /// Using block.
        block: BlockId,
    },

    /// A referenced [`MemVer`] has no definition.
    #[error("memory version {mem} used in block {block} has no definition")]
    UndefinedMemVer {
        /// Undefined memory version.
        mem: MemVer,
        /// Using block.
        block: BlockId,
    },

    /// An SSA value use is not dominated by its definition.
    #[error(
        "SSA value {value} used in block {use_block} is not dominated by its definition in {def_block}"
    )]
    ValueDominanceViolation {
        /// Violating value.
        value: ValueId,
        /// Defining block.
        def_block: BlockId,
        /// Using block (or phi predecessor block).
        use_block: BlockId,
    },

    /// A [`MemVer`] use is not dominated by its definition.
    #[error(
        "memory version {mem} used in block {use_block} is not dominated by its definition in {def_block}"
    )]
    MemDominanceViolation {
        /// Violating memory version.
        mem: MemVer,
        /// Defining block.
        def_block: BlockId,
        /// Using block (or mem-phi predecessor block).
        use_block: BlockId,
    },

    /// A phi (or memory phi) incoming list does not match the sorted, deduplicated CFG predecessors.
    #[error("phi in block {block} has invalid incoming predecessors: {detail}")]
    InvalidPhiPredecessors {
        /// Block owning the malformed phi.
        block: BlockId,
        /// Human-readable mismatch explanation.
        detail: String,
    },

    /// A value or expression carries an invalid or inconsistent bit-width.
    #[error("bit-width invariant violation: {0}")]
    InvalidWidth(String),

    /// A cycle was detected inside `MidFunc::exprs`.
    #[error("cycle detected in PureExpr graph starting at {0}")]
    ExprCycle(ExprId),

    /// `origin_addrs` vector length does not match `effects` vector length.
    #[error("origin_addrs len ({origin_len}) does not match effects len ({effects_len})")]
    OriginAddrsLengthMismatch {
        /// Length of `MidFunc::effects`.
        effects_len: usize,
        /// Length of `MidFunc::origin_addrs`.
        origin_len: usize,
    },

    /// A lifted function could not be lowered into a valid `MidFunc`.
    #[error("lowering failed at {addr}: {detail}")]
    Lowering {
        /// Instruction or function address.
        addr: Address,
        /// Explanation.
        detail: String,
    },

    /// Internal pass invariant or arena capacity exceeded.
    #[error("internal IR error: {0}")]
    Internal(String),
}
