//! Core deterministic Mid-IR data structures with strict pure-expression vs. effect separation.
//!
//! All associative containers use `BTreeMap`/`BTreeSet` (or dense `Vec` arenas indexed by typed
//! IDs) so iteration and serialization are 100% deterministic across host OSes and `wasm32`.

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{AddrRange, Address, AddressSpaceId, BlockId, TypeId, Varnode};
use gndli_sleigh::UserOpId;
use serde::{Deserialize, Serialize};

use crate::error::IrError;

macro_rules! define_arena_id {
    ($(#[$meta:meta])* $name:ident, $prefix:literal) => {
        $(#[$meta])*
        #[derive(
            Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
        )]
        pub struct $name(pub u32);

        impl $name {
            /// Return the underlying `usize` arena index.
            #[must_use]
            pub const fn index(self) -> usize {
                self.0 as usize
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}{}", $prefix, self.0)
            }
        }
    };
}

define_arena_id!(
    /// Identifier of an SSA value stored in [`MidFunc::values`].
    ValueId,
    "v"
);
define_arena_id!(
    /// Identifier of a side-effect-free [`PureExpr`] stored in [`MidFunc::exprs`].
    ExprId,
    "e"
);
define_arena_id!(
    /// Identifier of a stateful [`EffectOp`] stored in [`MidFunc::effects`].
    EffectId,
    "eff"
);
define_arena_id!(
    /// Identifier of a `MemorySSA` version node.
    MemVer,
    "m"
);
define_arena_id!(
    /// Identifier of a promoted stack-frame local slot in [`MidFunc::slots`].
    SlotId,
    "s"
);
define_arena_id!(
    /// Identifier of a coalesced high-level variable in [`MidFunc::high_vars`].
    HighVarId,
    "hv"
);

pub use crate::ir_ops::{BinaryOp, CastKind, UnaryOp, bit_mask, mask_u128, sext_u128};

/// Strictly side-effect-free Mid-IR expression with explicit bit-width on every node.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PureExpr {
    /// Constant bitvector literal (low `bits` bits; widths `> 128` store low 128 bits).
    Const {
        /// Bit-width (`> 0`).
        bits: u16,
        /// Unsigned literal value (masked to `bits` when `bits <= 128`).
        value: u128,
    },
    /// Reference to an SSA value (width given by `MidFunc::values[id].bits`).
    Value(ValueId),
    /// Unary operation.
    Unary {
        /// Operator.
        op: UnaryOp,
        /// Result bit-width (`> 0`).
        bits: u16,
        /// Operand expression.
        arg: ExprId,
    },
    /// Binary operation.
    Binary {
        /// Operator.
        op: BinaryOp,
        /// Result bit-width (`> 0`).
        bits: u16,
        /// Left operand.
        lhs: ExprId,
        /// Right operand.
        rhs: ExprId,
    },
    /// Conditional select (`cond != 0 ? then_val : else_val`).
    Select {
        /// Result bit-width (must match `then_val` and `else_val`).
        bits: u16,
        /// Condition expression (evaluated as nonzero).
        cond: ExprId,
        /// Value chosen when `cond != 0`.
        then_val: ExprId,
        /// Value chosen when `cond == 0`.
        else_val: ExprId,
    },
    /// Extract contiguous bit slice `[low_bit, low_bit + bits)` from `src`.
    Extract {
        /// Starting least-significant bit offset.
        low_bit: u16,
        /// Slice bit-width (`> 0`; `low_bit + bits <= width(src)`).
        bits: u16,
        /// Source expression.
        src: ExprId,
    },
    /// Insert `src` into `dst` starting at `low_bit`, preserving all other bits of `dst`.
    Insert {
        /// Starting least-significant bit offset.
        low_bit: u16,
        /// Result bit-width (must equal `width(dst)`; `low_bit + width(src) <= bits`).
        bits: u16,
        /// Base destination expression.
        dst: ExprId,
        /// Inserted slice expression.
        src: ExprId,
    },
    /// Concatenate two bitvectors (`hi` as most-significant bits, `lo` as least-significant bits).
    Concat {
        /// Result bit-width (`width(hi) + width(lo)`).
        bits: u16,
        /// Most-significant part.
        hi: ExprId,
        /// Least-significant part.
        lo: ExprId,
    },
    /// Type/width conversion.
    Cast {
        /// Result bit-width (`> 0`).
        bits: u16,
        /// Conversion semantics.
        kind: CastKind,
        /// Source expression.
        src: ExprId,
    },
    /// Address of a stack slot (`&slot`).
    AddrOf {
        /// Pointer bit-width (`> 0`).
        bits: u16,
        /// Referenced stack slot.
        slot: SlotId,
    },
    /// Address of a known global symbol/data location.
    GlobalAddr {
        /// Pointer bit-width (`> 0`).
        bits: u16,
        /// Qualified target address.
        addr: Address,
    },
    /// Typed array-element pointer arithmetic (`base + index * stride`).
    PtrAdd {
        /// Pointer bit-width (`> 0`).
        bits: u16,
        /// Base pointer expression.
        base: ExprId,
        /// Element index expression.
        index: ExprId,
        /// Signed byte stride per element.
        stride: i64,
    },
    /// Constant-offset pointer adjustment (`base + offset`).
    PtrSub {
        /// Pointer bit-width (`> 0`).
        bits: u16,
        /// Base pointer expression.
        base: ExprId,
        /// Signed byte offset.
        offset: i64,
    },
    /// Resolved aggregate field pointer (`&base->field`).
    FieldAccess {
        /// Pointer bit-width (`> 0`).
        bits: u16,
        /// Base aggregate pointer expression.
        base: ExprId,
        /// Aggregate `Struct`/`Union` [`TypeId`] in `ProgramDb`.
        struct_ty: TypeId,
        /// Byte offset of the field within the aggregate.
        field_offset: u64,
        /// Resolved field name.
        field_name: String,
    },
    /// Opaque/unmodeled pure expression carrying an explicit reason string.
    Unknown {
        /// Bit-width (`> 0`).
        bits: u16,
        /// Human-readable reason.
        reason: String,
    },
}

impl PureExpr {
    /// Return the direct child [`ExprId`] operands of this expression in deterministic order.
    #[must_use]
    pub fn children(&self) -> Vec<ExprId> {
        match self {
            Self::Const { .. }
            | Self::Value(_)
            | Self::AddrOf { .. }
            | Self::GlobalAddr { .. }
            | Self::Unknown { .. } => Vec::new(),
            Self::Unary { arg, .. }
            | Self::Extract { src: arg, .. }
            | Self::Cast { src: arg, .. }
            | Self::PtrSub { base: arg, .. }
            | Self::FieldAccess { base: arg, .. } => vec![*arg],
            Self::Binary { lhs, rhs, .. }
            | Self::Insert {
                dst: lhs, src: rhs, ..
            }
            | Self::Concat {
                hi: lhs, lo: rhs, ..
            }
            | Self::PtrAdd {
                base: lhs,
                index: rhs,
                ..
            } => vec![*lhs, *rhs],
            Self::Select {
                cond,
                then_val,
                else_val,
                ..
            } => vec![*cond, *then_val, *else_val],
        }
    }

    /// Invoke `f` on every direct child [`ExprId`] without allocating.
    pub fn for_each_child(&self, mut f: impl FnMut(ExprId)) {
        match self {
            Self::Const { .. }
            | Self::Value(_)
            | Self::AddrOf { .. }
            | Self::GlobalAddr { .. }
            | Self::Unknown { .. } => {}
            Self::Unary { arg, .. }
            | Self::Extract { src: arg, .. }
            | Self::Cast { src: arg, .. }
            | Self::PtrSub { base: arg, .. }
            | Self::FieldAccess { base: arg, .. } => f(*arg),
            Self::Binary { lhs, rhs, .. }
            | Self::Insert {
                dst: lhs, src: rhs, ..
            }
            | Self::Concat {
                hi: lhs, lo: rhs, ..
            }
            | Self::PtrAdd {
                base: lhs,
                index: rhs,
                ..
            } => {
                f(*lhs);
                f(*rhs);
            }
            Self::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                f(*cond);
                f(*then_val);
                f(*else_val);
            }
        }
    }
}

/// Destination of a [`EffectOp::Call`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CallTarget {
    /// Direct statically resolved target address.
    Direct(Address),
    /// Indirect computed target expression.
    Indirect(ExprId),
}

/// Stateful Mid-IR operation inside a [`MidBlock`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum EffectOp {
    /// Assign a pure expression result to an SSA value.
    Assign {
        /// Destination SSA value.
        dst: ValueId,
        /// Pure RHS expression.
        expr: ExprId,
    },
    /// Load `size` bytes from an explicit address space.
    Load {
        /// Destination SSA value.
        dst: ValueId,
        /// Target address space.
        space: AddressSpaceId,
        /// Byte-addressed pointer expression (already scaled by `wordsize` during lowering).
        addr: ExprId,
        /// Width of the load in bytes (`> 0`).
        size: u32,
        /// Memory version observed by this load.
        mem: MemVer,
        /// `true` when the access is volatile (e.g., MMIO/CSR) and must not be eliminated.
        volatile: bool,
    },
    /// Store `size` bytes to an explicit address space, producing a new [`MemVer`].
    Store {
        /// Output memory version produced by this store.
        out_mem: MemVer,
        /// Input memory version consumed by this store.
        in_mem: MemVer,
        /// Target address space.
        space: AddressSpaceId,
        /// Byte-addressed pointer expression (already scaled by `wordsize` during lowering).
        addr: ExprId,
        /// Value expression stored to memory.
        val: ExprId,
        /// Width of the store in bytes (`> 0`).
        size: u32,
        /// `true` when the access is volatile.
        volatile: bool,
    },
    /// Direct or indirect subroutine call.
    Call {
        /// Call target.
        target: CallTarget,
        /// Argument expressions.
        args: Vec<ExprId>,
        /// Return SSA values defined by the call.
        rets: Vec<ValueId>,
        /// Memory version entering the call.
        in_mem: MemVer,
        /// Memory version leaving the call.
        out_mem: MemVer,
    },
    /// Opaque SLEIGH `CALLOTHER` user operation.
    CallOther {
        /// Resolved userop identifier.
        user_op: UserOpId,
        /// Argument expressions (excluding the leading constant userop-id input).
        args: Vec<ExprId>,
        /// Optional destination SSA value.
        dst: Option<ValueId>,
        /// Memory version entering the userop.
        in_mem: MemVer,
        /// Memory version leaving the userop.
        out_mem: MemVer,
    },
    /// Store into a promoted non-escaping stack slot.
    StoreSlot {
        /// Target slot.
        slot: SlotId,
        /// Byte offset inside the slot (`0` for whole-slot stores).
        offset: u32,
        /// Width in bytes (`> 0`).
        size: u32,
        /// Stored expression.
        val: ExprId,
    },
    /// Load from a promoted non-escaping stack slot.
    LoadSlot {
        /// Destination SSA value.
        dst: ValueId,
        /// Source slot.
        slot: SlotId,
        /// Byte offset inside the slot (`0` for whole-slot loads).
        offset: u32,
        /// Width in bytes (`> 0`).
        size: u32,
    },
    /// Removed or no-op effect (retained only to preserve dense [`EffectId`] stability).
    Nop,
}

impl EffectOp {
    /// Return the SSA values defined by this effect.
    pub fn for_each_def(&self, mut f: impl FnMut(ValueId)) {
        match self {
            Self::Assign { dst, .. } | Self::Load { dst, .. } | Self::LoadSlot { dst, .. } => {
                f(*dst);
            }
            Self::Call { rets, .. } => {
                for &r in rets {
                    f(r);
                }
            }
            Self::CallOther { dst: Some(d), .. } => f(*d),
            Self::Store { .. }
            | Self::CallOther { dst: None, .. }
            | Self::StoreSlot { .. }
            | Self::Nop => {}
        }
    }

    /// Return the [`MemVer`] defined by this effect, if any.
    #[must_use]
    pub const fn def_mem(&self) -> Option<MemVer> {
        match self {
            Self::Store { out_mem, .. }
            | Self::Call { out_mem, .. }
            | Self::CallOther { out_mem, .. } => Some(*out_mem),
            _ => None,
        }
    }

    /// Return the [`MemVer`] read by this effect, if any.
    #[must_use]
    pub const fn use_mem(&self) -> Option<MemVer> {
        match self {
            Self::Load { mem, .. } => Some(*mem),
            Self::Store { in_mem, .. }
            | Self::Call { in_mem, .. }
            | Self::CallOther { in_mem, .. } => Some(*in_mem),
            _ => None,
        }
    }

    /// Invoke `f` on every root [`ExprId`] directly referenced by this effect.
    pub fn for_each_expr(&self, mut f: impl FnMut(ExprId)) {
        match self {
            Self::Assign { expr, .. } => f(*expr),
            Self::Load { addr, .. } => f(*addr),
            Self::Store { addr, val, .. } => {
                f(*addr);
                f(*val);
            }
            Self::Call { target, args, .. } => {
                if let CallTarget::Indirect(e) = target {
                    f(*e);
                }
                for &a in args {
                    f(a);
                }
            }
            Self::CallOther { args, .. } => {
                for &a in args {
                    f(a);
                }
            }
            Self::StoreSlot { val, .. } => f(*val),
            Self::LoadSlot { .. } | Self::Nop => {}
        }
    }
}

/// SSA `phi` node at the entry of a [`MidBlock`].
///
/// `incoming` entries are strictly sorted by ascending [`BlockId`] with no duplicates and match
/// the exact deduplicated CFG predecessors of the owning block.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PhiNode {
    /// Destination SSA value.
    pub dst: ValueId,
    /// Incoming `(predecessor_block, value)` pairs sorted by `BlockId`.
    pub incoming: Vec<(BlockId, ValueId)>,
}

mod switch_cases_serde {
    use core::fmt;
    use std::collections::BTreeMap;

    use gndli_core::BlockId;
    use serde::de::{SeqAccess, Visitor};
    use serde::{Deserializer, Serializer};

    pub fn serialize<S: Serializer>(
        cases: &BTreeMap<u128, BlockId>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(cases.iter())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BTreeMap<u128, BlockId>, D::Error> {
        struct CasesVisitor;
        impl<'de> Visitor<'de> for CasesVisitor {
            type Value = BTreeMap<u128, BlockId>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a sequence of (u128, BlockId) switch case pairs")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut map = BTreeMap::new();
                while let Some((k, v)) = seq.next_element::<(u128, BlockId)>()? {
                    map.insert(k, v);
                }
                Ok(map)
            }
        }
        deserializer.deserialize_seq(CasesVisitor)
    }
}

/// Control-flow terminator of a [`MidBlock`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Terminator {
    /// Return from the current function (with optional return value expressions).
    Return(Vec<ExprId>),
    /// Unconditional branch to a single successor block.
    Jump(BlockId),
    /// Two-way conditional branch (`cond != 0 -> then_bb`, else `else_bb`).
    Branch {
        /// Branch condition expression.
        cond: ExprId,
        /// Target taken when `cond != 0`.
        then_bb: BlockId,
        /// Target taken when `cond == 0`.
        else_bb: BlockId,
    },
    /// Multi-way constant-keyed switch.
    Switch {
        /// Discriminant expression.
        val: ExprId,
        /// Constant case mapping (serialized as a sorted sequence for JSON & binary portability).
        #[serde(with = "switch_cases_serde")]
        cases: BTreeMap<u128, BlockId>,
        /// Default target when no case matches.
        default: BlockId,
    },
    /// Unresolved indirect branch.
    Indirect(ExprId),
    /// Non-returning trap or unresolved transfer.
    Trap(String),
}

impl Terminator {
    /// Return the sorted, deduplicated successor [`BlockId`]s of this terminator.
    #[must_use]
    pub fn successors(&self) -> Vec<BlockId> {
        let mut set = BTreeSet::new();
        self.for_each_successor(|bb| {
            let _inserted = set.insert(bb);
        });
        set.into_iter().collect()
    }

    /// Invoke `f` on every successor [`BlockId`] (may visit duplicates if two arms share a target).
    pub fn for_each_successor(&self, mut f: impl FnMut(BlockId)) {
        match self {
            Self::Return(_) | Self::Indirect(_) | Self::Trap(_) => {}
            Self::Jump(bb) => f(*bb),
            Self::Branch {
                then_bb, else_bb, ..
            } => {
                f(*then_bb);
                f(*else_bb);
            }
            Self::Switch { cases, default, .. } => {
                for &bb in cases.values() {
                    f(bb);
                }
                f(*default);
            }
        }
    }

    /// Invoke `f` on every root [`ExprId`] referenced by this terminator.
    pub fn for_each_expr(&self, mut f: impl FnMut(ExprId)) {
        match self {
            Self::Return(vals) => {
                for &v in vals {
                    f(v);
                }
            }
            Self::Jump(_) | Self::Trap(_) => {}
            Self::Branch { cond, .. } => f(*cond),
            Self::Switch { val, .. } => f(*val),
            Self::Indirect(target) => f(*target),
        }
    }
}

/// Basic block in a [`MidFunc`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MidBlock {
    /// Unique block identifier matching its key in [`MidFunc::blocks`].
    pub id: BlockId,
    /// SSA value phi nodes at block entry.
    pub phis: Vec<PhiNode>,
    /// Optional `MemorySSA` phi node `(dst_mem, [(pred_bb, in_mem), ...])` sorted by `BlockId`.
    pub mem_phi: Option<(MemVer, Vec<(BlockId, MemVer)>)>,
    /// Ordered sequence of stateful effects executed in this block.
    pub effects: Vec<EffectId>,
    /// Single block terminator.
    pub term: Terminator,
    /// Guest address range originating this block.
    pub origin_range: AddrRange,
    /// `true` when created by splitting intra-instruction P-Code control flow (e.g., `rep`/`cmov`).
    pub is_internal: bool,
}

pub use crate::ir_meta::{
    HighVar, InferredType, IrDiagnostic, IrDiagnosticKind, LoadGuard, SlotInfo, TypeLock,
    ValueInfo, ValueOrigin, ValuePlacement,
};

/// Complete deterministic Mid-IR representation of a single function.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MidFunc {
    /// Human-readable function name (e.g., symbol name or `sub_<hex>`).
    pub name: String,
    /// Entry guest address.
    pub entry_addr: Address,
    /// Architectural default pointer width in bits.
    pub addr_bits: u16,
    /// `true` if the target ISA is big-endian.
    pub big_endian: bool,
    /// Entry block identifier (must exist in `blocks`).
    pub entry: BlockId,
    /// Initial `MemorySSA` version at function entry.
    pub entry_mem: MemVer,
    /// Total number of allocated `MemorySSA` versions (`0..mem_versions`).
    pub mem_versions: u32,
    /// Dense arena of SSA value metadata indexed by [`ValueId`].
    pub values: Vec<ValueInfo>,
    /// Dense arena of pure expressions indexed by [`ExprId`].
    pub exprs: Vec<PureExpr>,
    /// Dense arena of stateful effects indexed by [`EffectId`].
    pub effects: Vec<EffectOp>,
    /// Originating guest address per [`EffectId`] (parallel to `effects`).
    pub origin_addrs: Vec<Option<Address>>,
    /// Stack-frame slots discovered by [`crate::stack`].
    pub slots: Vec<SlotInfo>,
    /// Load/escape guards preventing unsound dead-store or slot-promotion rewrites.
    pub load_guards: Vec<LoadGuard>,
    /// Coalesced high-level variables produced by [`crate::merge`].
    pub high_vars: Vec<HighVar>,
    /// Basic blocks ordered deterministically by [`BlockId`].
    pub blocks: BTreeMap<BlockId, MidBlock>,
    /// Formal parameter SSA values in calling-convention order.
    pub params: Vec<ValueId>,
    /// Return SSA values (when inferred or populated).
    pub returns: Vec<ValueId>,
    /// Diagnostics emitted during lowering and optimization.
    pub diagnostics: Vec<IrDiagnostic>,
    /// Stack pointer canonical varnode, if known.
    pub sp_reg: Option<Varnode>,
    /// Frame pointer canonical varnode, if known.
    pub fp_reg: Option<Varnode>,
    /// Default callee `extrapop` bytes from `.cspec` (e.g., `8` on x86-64).
    pub extrapop: i64,
    /// `true` if stack grows upward (`false` for standard downward stacks).
    pub stack_growth_positive: bool,
    /// Default memory address space identifier (ISA coordinates).
    pub default_space: AddressSpaceId,
    /// Register address space identifier (ISA coordinates).
    pub register_space: AddressSpaceId,
    /// Unique temporary address space identifier (ISA coordinates).
    pub unique_space: AddressSpaceId,
    /// Constant pseudo-space identifier (ISA coordinates).
    pub const_space: AddressSpaceId,
}

impl MidFunc {
    /// Allocate a new SSA value and return its [`ValueId`].
    pub fn alloc_value(&mut self, info: ValueInfo) -> ValueId {
        let id = ValueId(u32::try_from(self.values.len()).expect("ValueId arena overflow"));
        self.values.push(info);
        id
    }

    /// Allocate a new [`PureExpr`] and return its [`ExprId`].
    pub fn alloc_expr(&mut self, expr: PureExpr) -> ExprId {
        let id = ExprId(u32::try_from(self.exprs.len()).expect("ExprId arena overflow"));
        self.exprs.push(expr);
        id
    }

    /// Convenience helper allocating a masked [`PureExpr::Const`].
    pub fn const_expr(&mut self, bits: u16, value: u128) -> ExprId {
        let masked = mask_u128(value, bits);
        self.alloc_expr(PureExpr::Const {
            bits,
            value: masked,
        })
    }

    /// Convenience helper allocating a [`PureExpr::Value`].
    pub fn value_expr(&mut self, val: ValueId) -> ExprId {
        self.alloc_expr(PureExpr::Value(val))
    }

    /// Allocate a new [`EffectOp`] with optional originating guest address.
    pub fn alloc_effect(&mut self, op: EffectOp, origin: Option<Address>) -> EffectId {
        let id = EffectId(u32::try_from(self.effects.len()).expect("EffectId arena overflow"));
        self.effects.push(op);
        self.origin_addrs.push(origin);
        id
    }

    /// Allocate a fresh [`MemVer`].
    pub fn alloc_mem(&mut self) -> MemVer {
        let id = MemVer(self.mem_versions);
        self.mem_versions = self
            .mem_versions
            .checked_add(1)
            .expect("MemVer counter overflow");
        id
    }

    /// Record a non-fatal diagnostic.
    pub fn push_diag(
        &mut self,
        kind: IrDiagnosticKind,
        addr: Option<Address>,
        message: impl Into<String>,
    ) {
        self.diagnostics
            .push(IrDiagnostic::new(kind, addr, message));
    }

    /// Borrow a block by [`BlockId`].
    #[must_use]
    pub fn block(&self, id: BlockId) -> Option<&MidBlock> {
        self.blocks.get(&id)
    }

    /// Return the bit-width of `expr`, if all referenced arena indices are in bounds.
    #[must_use]
    pub fn expr_bits(&self, id: ExprId) -> Option<u16> {
        let expr = self.exprs.get(id.index())?;
        Some(match expr {
            PureExpr::Const { bits, .. }
            | PureExpr::Unary { bits, .. }
            | PureExpr::Binary { bits, .. }
            | PureExpr::Select { bits, .. }
            | PureExpr::Extract { bits, .. }
            | PureExpr::Insert { bits, .. }
            | PureExpr::Concat { bits, .. }
            | PureExpr::Cast { bits, .. }
            | PureExpr::AddrOf { bits, .. }
            | PureExpr::GlobalAddr { bits, .. }
            | PureExpr::PtrAdd { bits, .. }
            | PureExpr::PtrSub { bits, .. }
            | PureExpr::FieldAccess { bits, .. }
            | PureExpr::Unknown { bits, .. } => *bits,
            PureExpr::Value(v) => self.values.get(v.index())?.bits,
        })
    }

    /// Compute the sorted, deduplicated predecessor list for every block in `self.blocks`.
    #[must_use]
    pub fn predecessors(&self) -> BTreeMap<BlockId, Vec<BlockId>> {
        let mut map: BTreeMap<BlockId, BTreeSet<BlockId>> = BTreeMap::new();
        for &bb in self.blocks.keys() {
            map.insert(bb, BTreeSet::new());
        }
        for (&bb, block) in &self.blocks {
            block.term.for_each_successor(|succ| {
                if let Some(set) = map.get_mut(&succ) {
                    let _inserted = set.insert(bb);
                }
            });
        }
        map.into_iter()
            .map(|(k, v)| (k, v.into_iter().collect()))
            .collect()
    }

    /// Count active non-`Nop` effects across all blocks.
    #[must_use]
    pub fn active_effect_count(&self) -> usize {
        self.blocks
            .values()
            .flat_map(|b| b.effects.iter())
            .filter(|eid| !matches!(self.effects.get(eid.index()), Some(EffectOp::Nop) | None))
            .count()
    }

    /// Verify all structural, bit-width, SSA, dominance, and acyclicity invariants.
    pub fn verify(&self) -> Result<(), IrError> {
        crate::verify::verify_func(self)
    }
}
