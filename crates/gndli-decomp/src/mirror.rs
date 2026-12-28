//! Cloned CFG mirror and structured region tree for mutation-free structuring.
//!
//! `CfgMirror` decouples SAILR deoptimization ([`crate::deopt`]) and hybrid CFG
//! structuring ([`crate::structure`]) from `gndli-ir::MidFunc` so candidate
//! rewrites can be speculated, scored, and rolled back without mutating IR.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{Address, BlockId, FastMap, new_fast_map, new_fast_set};
use serde::{Deserialize, Serialize};

use crate::error::DecompError;

/// Stable identifier of a node inside a [`CfgMirror`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct NodeId(pub u32);

/// Opaque expression key referencing a value in the originating `MidFunc`
/// (typically `ExprId.0`).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct CondAtom(pub u32);

/// Opaque discriminant key for switch-lowering and constant-depropagation hints.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct VarKey(pub u32);

/// Boolean condition expression carried on mirror edges and structured regions.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CondExpr {
    /// Constant boolean (`true` / `false`).
    Const(bool),
    /// Atomic predicate identified by an originating expression key.
    Atom(CondAtom),
    /// Equality comparison against an integer constant (used for switch recovery).
    EqConst {
        /// Discriminant variable key.
        var: VarKey,
        /// Compared constant value.
        value: u128,
    },
    /// Strict less-than comparison against an integer constant (used for binary-search switches).
    LtConst {
        /// Discriminant variable key.
        var: VarKey,
        /// Compared constant value.
        value: u128,
        /// `true` for signed comparison, `false` for unsigned.
        signed: bool,
    },
    /// Logical negation.
    Not(Box<CondExpr>),
    /// Short-circuit logical AND (`lhs && rhs`).
    And(Box<CondExpr>, Box<CondExpr>),
    /// Short-circuit logical OR (`lhs || rhs`).
    Or(Box<CondExpr>, Box<CondExpr>),
}

impl CondExpr {
    /// Return a logically simplified negation of this condition.
    #[must_use]
    pub fn negated(self) -> Self {
        match self {
            Self::Const(b) => Self::Const(!b),
            Self::Not(inner) => *inner,
            other => Self::Not(Box::new(other)),
        }
    }

    /// Combine two conditions with short-circuit logical AND, folding constants.
    #[must_use]
    pub fn and(lhs: Self, rhs: Self) -> Self {
        match (lhs, rhs) {
            (Self::Const(false), _) => Self::Const(false),
            (Self::Const(true), r) => r,
            (l, Self::Const(true)) => l,
            (l, r) => Self::And(Box::new(l), Box::new(r)),
        }
    }

    /// Combine two conditions with short-circuit logical OR, folding constants.
    #[must_use]
    pub fn or(lhs: Self, rhs: Self) -> Self {
        match (lhs, rhs) {
            (Self::Const(true), _) => Self::Const(true),
            (Self::Const(false), r) => r,
            (l, Self::Const(false)) => l,
            (l, r) => Self::Or(Box::new(l), Box::new(r)),
        }
    }

    /// Return `true` if `self` is an `EqConst` predicate and extract `(var, value)`.
    #[must_use]
    pub fn as_eq_const(&self) -> Option<(VarKey, u128)> {
        match self {
            Self::EqConst { var, value } => Some((*var, *value)),
            _ => None,
        }
    }

    /// Return `true` if `self` is `!(var == value)` and extract `(var, value)`.
    #[must_use]
    pub fn as_ne_const(&self) -> Option<(VarKey, u128)> {
        match self {
            Self::Not(inner) => inner.as_eq_const(),
            _ => None,
        }
    }

    /// Return `Some((var, value, signed))` if `self` is `var < value`.
    #[must_use]
    pub fn as_lt_const(&self) -> Option<(VarKey, u128, bool)> {
        match self {
            Self::LtConst { var, value, signed } => Some((*var, *value, *signed)),
            _ => None,
        }
    }

    /// Return `Some((var, value, signed))` if `self` is `!(var < value)` (i.e. `var >= value`).
    #[must_use]
    pub fn as_ge_const(&self) -> Option<(VarKey, u128, bool)> {
        match self {
            Self::Not(inner) => inner.as_lt_const(),
            _ => None,
        }
    }

    /// Count condition AST nodes iteratively (for structural complexity scoring).
    #[must_use]
    pub fn size(&self) -> usize {
        let mut count = 0usize;
        let mut stack = vec![self];
        while let Some(cur) = stack.pop() {
            count += 1;
            match cur {
                Self::Not(inner) => stack.push(inner),
                Self::And(l, r) | Self::Or(l, r) => {
                    stack.push(l);
                    stack.push(r);
                }
                Self::Const(_) | Self::Atom(_) | Self::EqConst { .. } | Self::LtConst { .. } => {}
            }
        }
        count
    }
}

/// Optional metadata explaining how an indirect jump reads a RO jump table.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct JumpTableHint {
    /// Switch index expression key.
    pub selector: CondAtom,
    /// Base virtual address of the jump table in `ProgramView`.
    pub table_addr: Address,
    /// Base address added to each table entry (0 for absolute targets, `table_addr` or
    /// RIP-relative base for offset tables).
    pub base_addr: u64,
    /// Size of each table entry in bytes (`1`, `2`, `4`, or `8`).
    pub entry_size: u8,
    /// Whether entries are sign-extended offsets before adding `base_addr`.
    pub signed_entries: bool,
    /// Maximum number of entries to probe (capped strictly by the deoptimizer).
    pub max_entries: u32,
    /// Optional default target when selector exceeds `max_entries`.
    pub default_target: Option<NodeId>,
}

/// Control-flow terminator of a [`MirrorNode`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MirrorTerm {
    /// Function returns to its caller.
    Return,
    /// Unconditional transfer to `target`.
    Jump(NodeId),
    /// Conditional branch on `cond`.
    Branch {
        /// Branch predicate.
        cond: CondExpr,
        /// Target taken when `cond` evaluates to `true`.
        then_bb: NodeId,
        /// Target taken when `cond` evaluates to `false`.
        else_bb: NodeId,
    },
    /// Multi-way branch with deterministic case ordering.
    Switch {
        /// Switch selector expression key.
        selector: CondAtom,
        /// Optional discriminant variable key (when recovered from a branch chain).
        var: Option<VarKey>,
        /// Sorted mapping of case value to target node.
        cases: BTreeMap<u128, NodeId>,
        /// Default target (taken when no case matches).
        default: Option<NodeId>,
    },
    /// Unresolved indirect jump, optionally annotated with a jump-table hint.
    Indirect {
        /// Target expression key.
        target: CondAtom,
        /// Optional RO jump-table metadata for [`crate::deopt`] recovery.
        jump_table: Option<JumpTableHint>,
    },
    /// Non-returning trap or unreachable instruction.
    Trap(String),
}

impl MirrorTerm {
    /// Return all unique outgoing successor [`NodeId`]s in deterministic order.
    #[must_use]
    pub fn successors(&self) -> Vec<NodeId> {
        match self {
            Self::Return | Self::Trap(_) | Self::Indirect { .. } => Vec::new(),
            Self::Jump(t) => vec![*t],
            Self::Branch {
                then_bb, else_bb, ..
            } => {
                if then_bb == else_bb {
                    vec![*then_bb]
                } else if then_bb < else_bb {
                    vec![*then_bb, *else_bb]
                } else {
                    vec![*else_bb, *then_bb]
                }
            }
            Self::Switch { cases, default, .. } => {
                let mut set = BTreeSet::new();
                for &t in cases.values() {
                    set.insert(t);
                }
                if let Some(d) = *default {
                    set.insert(d);
                }
                set.into_iter().collect()
            }
        }
    }

    /// Visit each unique outgoing successor in deterministic ascending [`NodeId`] order
    /// without heap allocation for 0/1/2-successor terminators.
    pub(crate) fn for_each_successor(&self, mut f: impl FnMut(NodeId)) {
        match self {
            Self::Return | Self::Trap(_) | Self::Indirect { .. } => {}
            Self::Jump(t) => f(*t),
            Self::Branch {
                then_bb, else_bb, ..
            } => {
                if then_bb == else_bb {
                    f(*then_bb);
                } else if then_bb < else_bb {
                    f(*then_bb);
                    f(*else_bb);
                } else {
                    f(*else_bb);
                    f(*then_bb);
                }
            }
            Self::Switch { .. } => {
                for s in self.successors() {
                    f(s);
                }
            }
        }
    }

    /// Return outgoing successors including duplicates (preserving branch multiplicity).
    #[must_use]
    pub fn successor_edges(&self) -> Vec<NodeId> {
        match self {
            Self::Return | Self::Trap(_) | Self::Indirect { .. } => Vec::new(),
            Self::Jump(t) => vec![*t],
            Self::Branch {
                then_bb, else_bb, ..
            } => vec![*then_bb, *else_bb],
            Self::Switch { cases, default, .. } => {
                let mut out: Vec<NodeId> = cases.values().copied().collect();
                if let Some(d) = *default {
                    out.push(d);
                }
                out
            }
        }
    }

    /// Replace every reference to `from` with `to`, returning how many edges changed.
    pub fn redirect(&mut self, from: NodeId, to: NodeId) -> usize {
        let mut changed = 0usize;
        match self {
            Self::Return | Self::Trap(_) | Self::Indirect { .. } => {}
            Self::Jump(t) => {
                if *t == from {
                    *t = to;
                    changed += 1;
                }
            }
            Self::Branch {
                then_bb, else_bb, ..
            } => {
                if *then_bb == from {
                    *then_bb = to;
                    changed += 1;
                }
                if *else_bb == from {
                    *else_bb = to;
                    changed += 1;
                }
            }
            Self::Switch { cases, default, .. } => {
                for target in cases.values_mut() {
                    if *target == from {
                        *target = to;
                        changed += 1;
                    }
                }
                if let Some(d) = default
                    && *d == from
                {
                    *d = to;
                    changed += 1;
                }
            }
        }
        changed
    }

    /// Return `true` if this terminator has zero outgoing CFG edges.
    #[must_use]
    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Return | Self::Trap(_) | Self::Indirect { .. })
    }
}

/// A constant-depropagation hint on a merge node: on incoming edge from `pred`,
/// `var` takes constant `value`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PhiConstHint {
    /// Merged variable key.
    pub var: VarKey,
    /// Mapping from predecessor node to known constant value along that edge.
    pub incoming: BTreeMap<NodeId, u128>,
}

/// Structured region tree produced by [`crate::structure`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Region {
    /// Single originating basic block (possibly cloned during deoptimization/combing).
    Block {
        /// Originating block identifier in `MidFunc`.
        block_id: BlockId,
        /// Starting address of the block.
        addr: Address,
        /// If `Some(id)`, only emit the first `id` statements / marker for tail slices;
        /// typically `None` meaning the whole block body (excluding its terminator).
        is_clone: bool,
    },
    /// Sequential composition of regions.
    Seq(Vec<Region>),
    /// One-armed conditional `if (cond) { then_body }`.
    IfThen {
        /// Branch condition.
        cond: CondExpr,
        /// Body executed when `cond` is true.
        then_body: Box<Region>,
    },
    /// Two-armed conditional `if (cond) { then_body } else { else_body }`.
    IfElse {
        /// Branch condition.
        cond: CondExpr,
        /// Body executed when `cond` is true.
        then_body: Box<Region>,
        /// Body executed when `cond` is false.
        else_body: Box<Region>,
    },
    /// Pre-tested loop `while (cond) { body }`.
    While {
        /// Optional header preamble executed before evaluating `cond` (e.g. a header block).
        header: Option<Box<Region>>,
        /// Loop continuation condition.
        cond: CondExpr,
        /// Loop body.
        body: Box<Region>,
    },
    /// Post-tested loop `do { body } while (cond)`.
    DoWhile {
        /// Loop body.
        body: Box<Region>,
        /// Loop continuation condition.
        cond: CondExpr,
    },
    /// Unconditional infinite loop `while (true) { body }` (exited via `Break`/`Return`/`Goto`).
    InfLoop {
        /// Loop body.
        body: Box<Region>,
    },
    /// Canonical counted `for` loop (constructed during structuring or AST canonicalization).
    For {
        /// Initializer region executed once before the loop.
        init: Box<Region>,
        /// Continuation condition.
        cond: CondExpr,
        /// Step region executed at the end of each iteration.
        step: Box<Region>,
        /// Loop body.
        body: Box<Region>,
    },
    /// Multi-way `switch (selector)` statement.
    Switch {
        /// Switch selector expression key.
        selector: CondAtom,
        /// Optional discriminant variable key.
        var: Option<VarKey>,
        /// Ordered arms (`(case_values, body, falls_through)`).
        arms: Vec<SwitchArm>,
        /// Optional `default:` body.
        default: Option<Box<Region>>,
    },
    /// Short-circuit logical AND expression region (`lhs && rhs`).
    ShortCircuitAnd {
        /// Left-hand side condition.
        lhs: CondExpr,
        /// Right-hand side condition.
        rhs: CondExpr,
    },
    /// Short-circuit logical OR expression region (`lhs || rhs`).
    ShortCircuitOr {
        /// Left-hand side condition.
        lhs: CondExpr,
        /// Right-hand side condition.
        rhs: CondExpr,
    },
    /// Exit from the innermost enclosing loop or switch.
    Break,
    /// Jump to the next iteration of the innermost enclosing loop.
    Continue,
    /// Unstructured jump to a labeled block/node.
    Goto(NodeId),
    /// Label anchor targeting a block/node.
    Label(NodeId),
    /// Return statement referencing the originating block whose return value applies.
    Return {
        /// Originating block identifier holding the return semantics.
        block_id: BlockId,
        /// Originating address.
        addr: Address,
    },
    /// Unresolved indirect jump kept explicit so control flow is never silently dropped.
    Indirect {
        /// Target expression key.
        target: CondAtom,
        /// Originating address.
        addr: Address,
    },
    /// Explicit non-returning trap.
    Trap {
        /// Reason / mnemonic message.
        message: String,
        /// Originating address.
        addr: Address,
    },
}

/// One grouped case arm of a [`Region::Switch`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwitchArm {
    /// Sorted integer case values sharing `body`.
    pub values: Vec<u128>,
    /// Arm body region.
    pub body: Region,
    /// `true` if control falls through into the next arm (no implicit `break`).
    pub falls_through: bool,
}

impl Region {
    /// Flatten nested `Seq` nodes into a clean sequential region.
    #[must_use]
    pub fn seq(items: Vec<Region>) -> Self {
        let mut flat = Vec::new();
        for item in items {
            match item {
                Self::Seq(inner) => flat.extend(inner),
                other => flat.push(other),
            }
        }
        match flat.len() {
            1 => flat.pop().unwrap_or(Self::Seq(Vec::new())),
            _ => Self::Seq(flat),
        }
    }

    /// Append `next` onto `self` in place, flattening nested `Seq` nodes without cloning `self`.
    pub(crate) fn push_back(&mut self, next: Self) {
        if matches!(&next, Self::Seq(v) if v.is_empty()) {
            return;
        }
        match self {
            Self::Seq(items) => match next {
                Self::Seq(inner) => items.extend(inner),
                other => items.push(other),
            },
            _ => {
                let prev = core::mem::replace(self, Self::Seq(Vec::new()));
                let mut items = Vec::with_capacity(2);
                items.push(prev);
                match next {
                    Self::Seq(inner) => items.extend(inner),
                    other => items.push(other),
                }
                *self = Self::Seq(items);
            }
        }
    }

    /// Return `true` if this region is an empty `Seq`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        matches!(self, Self::Seq(items) if items.is_empty())
    }
}

/// A single node in [`CfgMirror`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirrorNode {
    /// Unique identifier within the mirror.
    pub id: NodeId,
    /// Originating `MidFunc` block ID (shared by cloned copies of the same block).
    pub origin_block: BlockId,
    /// Starting address of the originating block (used for layout-based `guardarm` tie-breaking).
    pub addr: Address,
    /// Number of side-effecting/non-trivial ops inside this node's body (for cloning heuristics).
    pub body_ops: usize,
    /// Structured payload accumulated by progressive region collapses.
    pub region: Region,
    /// Outgoing control-flow terminator.
    pub term: MirrorTerm,
    /// `true` if this node is a pure branch wrapper with zero side-effecting body ops.
    pub is_pure_cond: bool,
    /// Optional constant-depropagation hints from phi nodes at this block's entry.
    pub phi_consts: Vec<PhiConstHint>,
    /// Structural fingerprint of the block's body + terminator (excluding outgoing target IDs)
    /// used to detect identical cross-jump tails.
    pub fingerprint: u64,
    /// Whether this node was produced by cloning another node during deopt or combing.
    pub is_clone: bool,
    /// Optional layout order index (smaller appears earlier in the binary).
    pub layout_index: u32,
}

impl MirrorNode {
    /// Construct a fresh leaf [`MirrorNode`] representing one basic block.
    #[must_use]
    pub fn leaf(
        id: NodeId,
        origin_block: BlockId,
        addr: Address,
        body_ops: usize,
        term: MirrorTerm,
    ) -> Self {
        Self {
            id,
            origin_block,
            addr,
            body_ops,
            region: Region::Block {
                block_id: origin_block,
                addr,
                is_clone: false,
            },
            is_pure_cond: body_ops == 0 && matches!(term, MirrorTerm::Branch { .. }),
            term,
            phi_consts: Vec::new(),
            fingerprint: origin_block.0,
            is_clone: false,
            layout_index: id.0,
        }
    }
}

/// Cloned, mutable control-flow graph mirror used by SAILR deoptimization and structuring.
///
/// Every map is a [`BTreeMap`] so iteration and node allocation are 100% deterministic.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CfgMirror {
    /// Entry address of the mirrored function.
    pub entry_addr: Address,
    /// Entry node identifier.
    pub entry: NodeId,
    /// Active nodes keyed by [`NodeId`].
    pub nodes: BTreeMap<NodeId, MirrorNode>,
    /// Next fresh [`NodeId`] counter (monotonically increasing).
    next_id: u32,
    /// Original node count before any cloning (for duplication-budget accounting).
    original_count: usize,
    /// Address-to-node lookup for RO jump-table target resolution.
    pub addr_to_node: BTreeMap<Address, NodeId>,
    /// Optional hint that the originating function appears unoptimized (`-O0`), enabling
    /// layout-based `guardarm` tie-breaking.
    pub is_unoptimized: bool,
}

impl CfgMirror {
    /// Build a validated [`CfgMirror`] from a deterministic list of nodes and an entry ID.
    pub fn new(
        entry_addr: Address,
        entry: NodeId,
        nodes: Vec<MirrorNode>,
    ) -> Result<Self, DecompError> {
        if nodes.is_empty() {
            return Err(DecompError::InvalidCfg {
                entry: entry_addr,
                detail: "CFG mirror contains zero nodes".to_string(),
            });
        }
        let mut map = BTreeMap::new();
        let mut addr_to_node = BTreeMap::new();
        let mut max_id = 0u32;
        for node in nodes {
            max_id = max_id.max(node.id.0);
            addr_to_node.entry(node.addr).or_insert(node.id);
            if map.insert(node.id, node).is_some() {
                return Err(DecompError::InvalidCfg {
                    entry: entry_addr,
                    detail: "duplicate NodeId in CFG mirror".to_string(),
                });
            }
        }
        if !map.contains_key(&entry) {
            return Err(DecompError::InvalidCfg {
                entry: entry_addr,
                detail: format!("entry node {} missing from CFG mirror", entry.0),
            });
        }
        let original_count = map.len();
        Ok(Self {
            entry_addr,
            entry,
            nodes: map,
            next_id: max_id.saturating_add(1),
            original_count,
            addr_to_node,
            is_unoptimized: false,
        })
    }

    /// Return the number of active nodes in the mirror.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Return `true` if the mirror contains zero active nodes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Return the original node count when the mirror was constructed.
    #[must_use]
    pub const fn original_count(&self) -> usize {
        self.original_count
    }

    /// Look up a node by ID.
    #[must_use]
    pub fn get(&self, id: NodeId) -> Option<&MirrorNode> {
        self.nodes.get(&id)
    }

    /// Mutably look up a node by ID.
    #[must_use]
    pub fn get_mut(&mut self, id: NodeId) -> Option<&mut MirrorNode> {
        self.nodes.get_mut(&id)
    }

    /// Allocate a fresh [`NodeId`].
    pub fn alloc_id(&mut self) -> NodeId {
        while self.nodes.contains_key(&NodeId(self.next_id)) {
            self.next_id = self.next_id.wrapping_add(1);
        }
        let id = NodeId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    /// Clone an existing node, assign it a fresh [`NodeId`], mark `is_clone = true`,
    /// insert it into the mirror, and return the new ID.
    pub fn clone_node(&mut self, src: NodeId) -> Option<NodeId> {
        let mut copy = self.nodes.get(&src)?.clone();
        let new_id = self.alloc_id();
        copy.id = new_id;
        copy.is_clone = true;
        mark_region_cloned(&mut copy.region);
        self.nodes.insert(new_id, copy);
        Some(new_id)
    }

    /// Remove a node from the mirror and return it.
    pub fn remove_node(&mut self, id: NodeId) -> Option<MirrorNode> {
        self.nodes.remove(&id)
    }

    /// Redirect every edge `pred -> from` to `pred -> to` on a single predecessor node.
    pub fn redirect_edge(&mut self, pred: NodeId, from: NodeId, to: NodeId) -> usize {
        match self.nodes.get_mut(&pred) {
            Some(node) => node.term.redirect(from, to),
            None => 0,
        }
    }

    /// Compute the deterministic predecessor map (`node -> sorted unique predecessors`).
    #[must_use]
    pub fn predecessors(&self) -> BTreeMap<NodeId, BTreeSet<NodeId>> {
        let mut preds: BTreeMap<NodeId, BTreeSet<NodeId>> = BTreeMap::new();
        for &id in self.nodes.keys() {
            preds.insert(id, BTreeSet::new());
        }
        for (&id, node) in &self.nodes {
            node.term.for_each_successor(|succ| {
                if let Some(set) = preds.get_mut(&succ) {
                    set.insert(id);
                }
            });
        }
        preds
    }

    /// Compute the predecessor adjacency map using compact `FastMap<NodeId, Vec<NodeId>>`.
    /// Each predecessor list is strictly sorted and deduplicated because `self.nodes` is iterated
    /// in ascending `NodeId` order.
    pub(crate) fn predecessors_fast(&self) -> FastMap<NodeId, Vec<NodeId>> {
        let mut preds: FastMap<NodeId, Vec<NodeId>> = new_fast_map();
        preds.reserve(self.nodes.len());
        for (&id, node) in &self.nodes {
            node.term.for_each_successor(|succ| {
                if self.nodes.contains_key(&succ) {
                    preds.entry(succ).or_default().push(id);
                }
            });
        }
        preds
    }

    /// Compute the reverse post-order (RPO) of reachable nodes starting from `self.entry`.
    /// Strictly iterative so deep graphs never overflow the call stack.
    #[must_use]
    pub fn rpo(&self) -> Vec<NodeId> {
        if !self.nodes.contains_key(&self.entry) {
            return Vec::new();
        }
        enum RpoSuccs {
            Inline([NodeId; 2], u8, u8),
            Many(Vec<NodeId>, usize),
        }
        impl RpoSuccs {
            fn of(term: &MirrorTerm) -> Self {
                match term {
                    MirrorTerm::Return | MirrorTerm::Trap(_) | MirrorTerm::Indirect { .. } => {
                        Self::Inline([NodeId(0), NodeId(0)], 0, 0)
                    }
                    MirrorTerm::Jump(t) => Self::Inline([*t, NodeId(0)], 1, 0),
                    MirrorTerm::Branch {
                        then_bb, else_bb, ..
                    } => {
                        if then_bb == else_bb {
                            Self::Inline([*then_bb, NodeId(0)], 1, 0)
                        } else if then_bb < else_bb {
                            Self::Inline([*then_bb, *else_bb], 2, 0)
                        } else {
                            Self::Inline([*else_bb, *then_bb], 2, 0)
                        }
                    }
                    MirrorTerm::Switch { .. } => Self::Many(term.successors(), 0),
                }
            }
            fn next(&mut self) -> Option<NodeId> {
                match self {
                    Self::Inline(arr, len, idx) => {
                        if *idx < *len {
                            let n = arr[*idx as usize];
                            *idx += 1;
                            Some(n)
                        } else {
                            None
                        }
                    }
                    Self::Many(v, idx) => {
                        if *idx < v.len() {
                            let n = v[*idx];
                            *idx += 1;
                            Some(n)
                        } else {
                            None
                        }
                    }
                }
            }
        }
        struct RpoFrame {
            node: NodeId,
            succs: RpoSuccs,
        }
        let mut visited = new_fast_set();
        visited.reserve(self.nodes.len());
        let mut post = Vec::with_capacity(self.nodes.len());
        let mut stack: Vec<RpoFrame> = Vec::with_capacity(64);
        visited.insert(self.entry);
        let init_succs = RpoSuccs::of(&self.nodes[&self.entry].term);
        stack.push(RpoFrame {
            node: self.entry,
            succs: init_succs,
        });

        while let Some(frame) = stack.last_mut() {
            if let Some(next) = frame.succs.next() {
                if visited.insert(next)
                    && let Some(nd) = self.nodes.get(&next)
                {
                    let next_succs = RpoSuccs::of(&nd.term);
                    stack.push(RpoFrame {
                        node: next,
                        succs: next_succs,
                    });
                }
            } else {
                post.push(frame.node);
                stack.pop();
            }
        }
        post.reverse();
        post
    }

    /// Remove any nodes not reachable from `self.entry`. Returns the count removed.
    pub fn prune_unreachable(&mut self) -> usize {
        if !self.nodes.contains_key(&self.entry) {
            let n = self.nodes.len();
            self.nodes.clear();
            return n;
        }
        let mut reachable = new_fast_set();
        reachable.reserve(self.nodes.len());
        let mut stack = Vec::with_capacity(64);
        reachable.insert(self.entry);
        stack.push(self.entry);
        while let Some(cur) = stack.pop() {
            if let Some(nd) = self.nodes.get(&cur) {
                nd.term.for_each_successor(|succ| {
                    if self.nodes.contains_key(&succ) && reachable.insert(succ) {
                        stack.push(succ);
                    }
                });
            }
        }
        let before = self.nodes.len();
        if reachable.len() == before {
            return 0;
        }
        self.nodes.retain(|id, _| reachable.contains(id));
        before.saturating_sub(self.nodes.len())
    }

    /// Compute immediate dominators reusing precomputed `rpo` and `preds_fast`.
    pub(crate) fn dominators_with_rpo_preds(
        &self,
        rpo: &[NodeId],
        preds: &FastMap<NodeId, Vec<NodeId>>,
    ) -> BTreeMap<NodeId, NodeId> {
        if rpo.is_empty() {
            return BTreeMap::new();
        }
        let mut rpo_num: FastMap<NodeId, usize> = new_fast_map();
        rpo_num.reserve(rpo.len());
        for (i, &n) in rpo.iter().enumerate() {
            rpo_num.insert(n, i);
        }
        let mut idom: Vec<Option<usize>> = vec![None; rpo.len()];
        idom[0] = Some(0);

        let intersect = |idom: &[Option<usize>], mut b1: usize, mut b2: usize| -> usize {
            while b1 != b2 {
                while b1 > b2 {
                    b1 = idom[b1].unwrap_or(0);
                }
                while b2 > b1 {
                    b2 = idom[b2].unwrap_or(0);
                }
            }
            b1
        };

        let mut changed = true;
        while changed {
            changed = false;
            for (b_idx, &node) in rpo.iter().enumerate().skip(1) {
                let mut new_idom: Option<usize> = None;
                if let Some(pset) = preds.get(&node) {
                    for p in pset {
                        if let Some(&p_idx) = rpo_num.get(p)
                            && idom[p_idx].is_some()
                        {
                            new_idom = Some(match new_idom {
                                None => p_idx,
                                Some(cur) => intersect(&idom, p_idx, cur),
                            });
                        }
                    }
                }
                if new_idom.is_some() && idom[b_idx] != new_idom {
                    idom[b_idx] = new_idom;
                    changed = true;
                }
            }
        }

        let mut out = BTreeMap::new();
        for (i, &n) in rpo.iter().enumerate() {
            if let Some(dom_idx) = idom[i] {
                out.insert(n, rpo[dom_idx]);
            }
        }
        out
    }

    /// Compute the immediate dominator map via Cooper-Harvey-Kennedy iterative algorithm.
    /// The entry node maps to itself; unreachable nodes are omitted.
    #[must_use]
    pub fn dominators(&self) -> BTreeMap<NodeId, NodeId> {
        let rpo = self.rpo();
        if rpo.is_empty() {
            return BTreeMap::new();
        }
        let preds = self.predecessors_fast();
        self.dominators_with_rpo_preds(&rpo, &preds)
    }

    /// Return `true` if `a` dominates `b` under the given `idom` table.
    #[must_use]
    pub fn dominates(idom: &BTreeMap<NodeId, NodeId>, a: NodeId, mut b: NodeId) -> bool {
        let mut steps = 0usize;
        let limit = idom.len().saturating_add(1);
        while steps < limit {
            if a == b {
                return true;
            }
            let Some(&parent) = idom.get(&b) else {
                return false;
            };
            if parent == b {
                return false;
            }
            b = parent;
            steps += 1;
        }
        false
    }

    /// Compute McCabe cyclomatic complexity over reachable nodes, accounting accurately for
    /// multi-exit CFGs via `E - N + 1 + exits` (equivalently `1 + sum(out_deg - 1)` when every
    /// exit node has `out_deg == 0`, clamped to `>= 1`).
    #[must_use]
    pub fn cyclomatic_complexity(&self) -> u32 {
        let rpo = self.rpo();
        if rpo.is_empty() {
            return 1;
        }
        let mut decisions = 0u64;
        for id in &rpo {
            if let Some(node) = self.nodes.get(id) {
                let out_deg = node.term.successors().len() as u64;
                decisions = decisions.saturating_add(out_deg.saturating_sub(1));
            }
        }
        (decisions.saturating_add(1)).min(u64::from(u32::MAX)) as u32
    }

    /// Return the natural loop body for a back-edge `latch -> header` (both inclusive),
    /// reusing a precomputed predecessor map.
    pub(crate) fn natural_loop_with_preds(
        header: NodeId,
        latch: NodeId,
        preds: &FastMap<NodeId, Vec<NodeId>>,
    ) -> BTreeSet<NodeId> {
        let mut body = BTreeSet::new();
        body.insert(header);
        if latch == header {
            return body;
        }
        let mut work = vec![latch];
        body.insert(latch);
        while let Some(cur) = work.pop() {
            if let Some(pset) = preds.get(&cur) {
                for &p in pset {
                    if body.insert(p) {
                        work.push(p);
                    }
                }
            }
        }
        body
    }

    /// Return the natural loop body for a back-edge `latch -> header` (both inclusive).
    #[must_use]
    pub fn natural_loop(&self, header: NodeId, latch: NodeId) -> BTreeSet<NodeId> {
        let preds = self.predecessors_fast();
        Self::natural_loop_with_preds(header, latch, &preds)
    }

    /// Collect all natural loops keyed by loop header, merging multiple latches targeting the
    /// same header, reusing precomputed `rpo` and `preds_fast`.
    pub(crate) fn natural_loops_with_rpo_preds(
        &self,
        rpo: &[NodeId],
        preds: &FastMap<NodeId, Vec<NodeId>>,
    ) -> BTreeMap<NodeId, BTreeSet<NodeId>> {
        let idom = self.dominators_with_rpo_preds(rpo, preds);
        let mut loops: BTreeMap<NodeId, BTreeSet<NodeId>> = BTreeMap::new();
        for (&id, node) in &self.nodes {
            if !idom.contains_key(&id) {
                continue;
            }
            node.term.for_each_successor(|succ| {
                if Self::dominates(&idom, succ, id) {
                    let body = Self::natural_loop_with_preds(succ, id, preds);
                    loops.entry(succ).or_default().extend(body);
                }
            });
        }
        loops
    }

    /// Collect all natural loops keyed by loop header, merging multiple latches targeting the
    /// same header.
    #[must_use]
    pub fn natural_loops(&self) -> BTreeMap<NodeId, BTreeSet<NodeId>> {
        let rpo = self.rpo();
        let preds = self.predecessors_fast();
        self.natural_loops_with_rpo_preds(&rpo, &preds)
    }
}

fn mark_region_cloned(root: &mut Region) {
    let mut stack = vec![root];
    while let Some(region) = stack.pop() {
        match region {
            Region::Block { is_clone, .. } => *is_clone = true,
            Region::Seq(items) => {
                for item in items {
                    stack.push(item);
                }
            }
            Region::IfThen { then_body, .. } => stack.push(then_body),
            Region::IfElse {
                then_body,
                else_body,
                ..
            } => {
                stack.push(then_body);
                stack.push(else_body);
            }
            Region::While { header, body, .. } => {
                if let Some(h) = header {
                    stack.push(h);
                }
                stack.push(body);
            }
            Region::DoWhile { body, .. } | Region::InfLoop { body } => stack.push(body),
            Region::For {
                init, step, body, ..
            } => {
                stack.push(init);
                stack.push(step);
                stack.push(body);
            }
            Region::Switch { arms, default, .. } => {
                for arm in arms {
                    stack.push(&mut arm.body);
                }
                if let Some(d) = default {
                    stack.push(d);
                }
            }
            Region::ShortCircuitAnd { .. }
            | Region::ShortCircuitOr { .. }
            | Region::Break
            | Region::Continue
            | Region::Goto(_)
            | Region::Label(_)
            | Region::Return { .. }
            | Region::Indirect { .. }
            | Region::Trap { .. } => {}
        }
    }
}
