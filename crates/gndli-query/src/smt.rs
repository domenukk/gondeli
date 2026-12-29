//! Symbolic bitvector expression arena ([`SymArena`]), deterministic [`PureRustBvSolver`],
//! and [`SymSolver`] trait.
//!
//! `PureRustBvSolver` is 100% pure Rust and `wasm32`-clean. Every `Sat` model is verified
//! against the original constraints via concrete evaluation; `Unsat` is returned solely from
//! sound mathematical deductions (never from a bounded search timeout).

use std::collections::BTreeMap;

use gndli_core::{FastMap, FastSet, new_fast_map, new_fast_set};

use gndli_ir::{bit_mask, mask_u128, sext_u128};
use serde::{Deserialize, Serialize};

use crate::error::QueryError;

pub use crate::smt_pure::{PureRustBvSolver, SatBudget, SolverBackend};
#[cfg(not(target_arch = "wasm32"))]
pub use crate::smt_z3::{BitwuzlaCliSolver, Z3CliSolver};
pub use crate::smt_z3_fmt::escape_smt_ident;

/// Default maximum node count inside a [`SymArena`].
pub const DEFAULT_MAX_EXPR_NODES: usize = 16_384;

/// Arena handle referencing a hash-consed [`SymExpr`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct SymExprId(pub u32);

/// Unary bitvector / boolean operator in [`SymExpr`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SymUnaryOp {
    /// Two's-complement negation (`-x`).
    Neg,
    /// Bitwise NOT (`~x`).
    BitNot,
    /// Logical boolean NOT (`!x`, 1-bit).
    BoolNot,
}

/// Binary bitvector / boolean operator in [`SymExpr`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SymBinaryOp {
    /// Wrapping addition.
    Add,
    /// Wrapping subtraction.
    Sub,
    /// Wrapping multiplication.
    Mul,
    /// Unsigned division (divisor `0` returns all-ones per SMT-LIB2 `bvudiv` semantics).
    UDiv,
    /// Signed division (divisor `0` returns `±1` per SMT-LIB2 `bvsdiv` semantics).
    SDiv,
    /// Unsigned remainder (divisor `0` returns dividend per SMT-LIB2 `bvurem` semantics).
    URem,
    /// Signed remainder (divisor `0` returns dividend per SMT-LIB2 `bvsrem` semantics).
    SRem,
    /// Bitwise AND.
    BitAnd,
    /// Bitwise OR.
    BitOr,
    /// Bitwise XOR.
    BitXor,
    /// Logical shift left (shift `>= bits` yields `0`).
    Shl,
    /// Logical shift right (shift `>= bits` yields `0`).
    LShr,
    /// Arithmetic shift right (shift `>= bits` sign-fills).
    AShr,
    /// Equality (1-bit).
    Eq,
    /// Inequality (1-bit).
    Ne,
    /// Unsigned less than (1-bit).
    ULt,
    /// Unsigned less than or equal (1-bit).
    ULe,
    /// Unsigned greater than (1-bit).
    UGt,
    /// Unsigned greater than or equal (1-bit).
    UGe,
    /// Signed less than (1-bit).
    SLt,
    /// Signed less than or equal (1-bit).
    SLe,
    /// Signed greater than (1-bit).
    SGt,
    /// Signed greater than or equal (1-bit).
    SGe,
    /// Logical boolean AND (1-bit).
    BoolAnd,
    /// Logical boolean OR (1-bit).
    BoolOr,
}

impl SymBinaryOp {
    /// Return `true` if this operator produces a 1-bit predicate.
    #[must_use]
    pub const fn is_predicate(self) -> bool {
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
                | Self::BoolAnd
                | Self::BoolOr
        )
    }

    /// Return the logical negation of a comparison operator, if applicable.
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
            _ => None,
        }
    }

    /// Return the comparison operator with swapped operands, if applicable.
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
            _ => None,
        }
    }
}

/// Width-explicit symbolic bitvector expression node.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SymExpr {
    /// Constant bitvector (masked to `bits`).
    Const {
        /// Bit-width (`1..=128`).
        bits: u16,
        /// Unsigned masked value.
        val: u128,
    },
    /// Named symbolic bitvector input variable.
    Var {
        /// Numeric variable identifier.
        id: u32,
        /// Variable name.
        name: String,
        /// Bit-width (`1..=128`).
        bits: u16,
    },
    /// Unary operation.
    Unary {
        /// Operator.
        op: SymUnaryOp,
        /// Result bit-width.
        bits: u16,
        /// Operand.
        arg: SymExprId,
    },
    /// Binary operation.
    Binary {
        /// Operator.
        op: SymBinaryOp,
        /// Result bit-width.
        bits: u16,
        /// Left operand.
        lhs: SymExprId,
        /// Right operand.
        rhs: SymExprId,
    },
    /// Extract bit slice `[lo, lo + bits)` from `src`.
    Extract {
        /// Low bit offset.
        lo: u16,
        /// Output bit-width.
        bits: u16,
        /// Source expression.
        src: SymExprId,
    },
    /// Concatenate `hi` (MSB) and `lo` (LSB).
    Concat {
        /// Total output bit-width (`width(hi) + width(lo)`).
        bits: u16,
        /// High bits.
        hi: SymExprId,
        /// Low bits.
        lo: SymExprId,
    },
    /// Zero-extend `src` to `bits`.
    ZExt {
        /// Output bit-width (`>= width(src)`).
        bits: u16,
        /// Source expression.
        src: SymExprId,
    },
    /// Sign-extend `src` to `bits`.
    SExt {
        /// Output bit-width (`>= width(src)`).
        bits: u16,
        /// Source expression.
        src: SymExprId,
    },
    /// If-then-else (`cond != 0 ? then_val : else_val`).
    Ite {
        /// Output bit-width.
        bits: u16,
        /// 1-bit condition.
        cond: SymExprId,
        /// Value when `cond != 0`.
        then_val: SymExprId,
        /// Value when `cond == 0`.
        else_val: SymExprId,
    },
    /// Named symbolic byte-addressed memory array `(Array (_ BitVec 64) (_ BitVec 8))`.
    ArrayVar {
        /// Numeric variable identifier.
        id: u32,
        /// Array variable name.
        name: String,
        /// Index bit-width (64 for byte-addressed guest memory).
        index_bits: u16,
        /// Element bit-width (8 for byte-addressed guest memory).
        elem_bits: u16,
    },
    /// Array read `(select array index)` producing an `elem_bits`-wide bitvector.
    Select {
        /// Array expression node.
        array: SymExprId,
        /// Index bitvector expression node.
        index: SymExprId,
        /// Element bit-width.
        bits: u16,
    },
    /// Functional array update `(store array index value)` returning a new array.
    Store {
        /// Base array expression node.
        array: SymExprId,
        /// Index bitvector expression node.
        index: SymExprId,
        /// Stored element bitvector expression node.
        value: SymExprId,
        /// Index bit-width.
        index_bits: u16,
        /// Element bit-width.
        elem_bits: u16,
    },
}

/// Concrete model for a symbolic `(Array (_ BitVec 64) (_ BitVec 8))` variable.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArrayModel {
    /// Default element value for indices absent from `entries`.
    pub default: u8,
    /// Explicit concrete byte overrides (`index -> byte`).
    pub entries: BTreeMap<u64, u8>,
}

impl ArrayModel {
    /// Read the byte at `index`.
    #[must_use]
    pub fn get(&self, index: u64) -> u8 {
        self.entries.get(&index).copied().unwrap_or(self.default)
    }

    /// Return a copy with `index` updated to `value`.
    #[must_use]
    pub fn with_entry(&self, index: u64, value: u8) -> Self {
        let mut next = self.clone();
        next.entries.insert(index, value);
        next
    }
}

impl SymExpr {
    /// Return the bit-width of this node (`0` for array-sorted nodes).
    #[must_use]
    pub const fn bits(&self) -> u16 {
        match self {
            Self::Const { bits, .. }
            | Self::Var { bits, .. }
            | Self::Unary { bits, .. }
            | Self::Binary { bits, .. }
            | Self::Extract { bits, .. }
            | Self::Concat { bits, .. }
            | Self::ZExt { bits, .. }
            | Self::SExt { bits, .. }
            | Self::Ite { bits, .. }
            | Self::Select { bits, .. } => *bits,
            Self::ArrayVar { .. } | Self::Store { .. } => 0,
        }
    }

    /// Return `Some((index_bits, elem_bits))` when this node is array-sorted.
    #[must_use]
    pub const fn array_sort(&self) -> Option<(u16, u16)> {
        match self {
            Self::ArrayVar {
                index_bits,
                elem_bits,
                ..
            }
            | Self::Store {
                index_bits,
                elem_bits,
                ..
            } => Some((*index_bits, *elem_bits)),
            _ => None,
        }
    }

    /// Invoke `f` on every direct child [`SymExprId`].
    pub fn for_each_child(&self, mut f: impl FnMut(SymExprId)) {
        match self {
            Self::Const { .. } | Self::Var { .. } | Self::ArrayVar { .. } => {}
            Self::Unary { arg, .. }
            | Self::Extract { src: arg, .. }
            | Self::ZExt { src: arg, .. }
            | Self::SExt { src: arg, .. } => f(*arg),
            Self::Binary { lhs, rhs, .. }
            | Self::Concat {
                hi: lhs, lo: rhs, ..
            }
            | Self::Select {
                array: lhs,
                index: rhs,
                ..
            } => {
                f(*lhs);
                f(*rhs);
            }
            Self::Ite {
                cond,
                then_val,
                else_val,
                ..
            }
            | Self::Store {
                array: cond,
                index: then_val,
                value: else_val,
                ..
            } => {
                f(*cond);
                f(*then_val);
                f(*else_val);
            }
        }
    }
}

/// Deterministic, hash-consed arena storing [`SymExpr`] nodes up to `max_nodes`.
#[derive(Clone, Debug)]
pub struct SymArena {
    nodes: Vec<SymExpr>,
    intern: FastMap<SymExpr, SymExprId>,
    max_nodes: usize,
    next_var_id: u32,
}

impl Default for SymArena {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_EXPR_NODES)
    }
}

impl SymArena {
    /// Construct a new empty arena capped at `max_nodes`.
    #[must_use]
    pub fn new(max_nodes: usize) -> Self {
        Self {
            nodes: Vec::new(),
            intern: new_fast_map(),
            max_nodes: max_nodes.max(16),
            next_var_id: 0,
        }
    }

    /// Number of allocated expression nodes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Return `true` if no nodes are allocated.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Borrow all nodes in topological allocation order.
    #[must_use]
    pub fn nodes(&self) -> &[SymExpr] {
        &self.nodes
    }

    /// Look up a node by [`SymExprId`].
    #[must_use]
    pub fn get(&self, id: SymExprId) -> &SymExpr {
        &self.nodes[id.0 as usize]
    }

    /// Bit-width of node `id`.
    #[must_use]
    pub fn bits(&self, id: SymExprId) -> u16 {
        self.nodes[id.0 as usize].bits()
    }

    /// Return the constant value of `id` if it is [`SymExpr::Const`].
    #[must_use]
    pub fn as_const(&self, id: SymExprId) -> Option<(u16, u128)> {
        match self.nodes.get(id.0 as usize)? {
            SymExpr::Const { bits, val } => Some((*bits, *val)),
            _ => None,
        }
    }

    fn alloc(&mut self, node: SymExpr) -> Result<SymExprId, QueryError> {
        if let Some(&existing) = self.intern.get(&node) {
            return Ok(existing);
        }
        if self.nodes.len() >= self.max_nodes {
            return Err(QueryError::BudgetExhausted {
                kind: "max_expr_nodes".to_string(),
                limit: self.max_nodes,
            });
        }
        let id = SymExprId(self.nodes.len() as u32);
        self.intern.insert(node.clone(), id);
        self.nodes.push(node);
        Ok(id)
    }

    /// Intern a masked bitvector constant.
    pub fn bv_const(&mut self, bits: u16, val: u128) -> Result<SymExprId, QueryError> {
        let w = bits.clamp(1, 128);
        self.alloc(SymExpr::Const {
            bits: w,
            val: mask_u128(val, w),
        })
    }

    /// Intern a 1-bit boolean constant.
    pub fn bool_const(&mut self, b: bool) -> Result<SymExprId, QueryError> {
        self.bv_const(1, u128::from(b))
    }

    /// Intern a named symbolic variable with stable explicit `id`.
    pub fn var_with_id(
        &mut self,
        id: u32,
        name: impl Into<String>,
        bits: u16,
    ) -> Result<SymExprId, QueryError> {
        let w = bits.clamp(1, 128);
        self.next_var_id = self.next_var_id.max(id.saturating_add(1));
        self.alloc(SymExpr::Var {
            id,
            name: name.into(),
            bits: w,
        })
    }

    /// Allocate or intern a named symbolic variable with the next ID (reusing an existing variable
    /// with the exact same `(name, bits)` if already allocated).
    pub fn var(&mut self, name: impl Into<String>, bits: u16) -> Result<SymExprId, QueryError> {
        let name = name.into();
        let w = bits.clamp(1, 128);
        for (idx, n) in self.nodes.iter().enumerate() {
            if let SymExpr::Var {
                name: n_name,
                bits: n_bits,
                ..
            } = n
                && n_name == &name
                && *n_bits == w
            {
                return Ok(SymExprId(idx as u32));
            }
        }
        let id = self.next_var_id;
        self.next_var_id = self.next_var_id.saturating_add(1);
        self.alloc(SymExpr::Var { id, name, bits: w })
    }

    /// Allocate or reuse a symbolic byte-addressed array variable
    /// `(Array (_ BitVec 64) (_ BitVec 8))`.
    pub fn array_var(&mut self, name: impl Into<String>) -> Result<SymExprId, QueryError> {
        let name = name.into();
        for (idx, n) in self.nodes.iter().enumerate() {
            if let SymExpr::ArrayVar {
                name: n_name,
                index_bits: 64,
                elem_bits: 8,
                ..
            } = n
                && n_name == &name
            {
                return Ok(SymExprId(idx as u32));
            }
        }
        let id = self.next_var_id;
        self.next_var_id = self.next_var_id.saturating_add(1);
        self.alloc(SymExpr::ArrayVar {
            id,
            name,
            index_bits: 64,
            elem_bits: 8,
        })
    }

    /// Construct a simplified array read `(select array index)` (returning an `elem_bits` BV).
    pub fn select(&mut self, array: SymExprId, index: SymExprId) -> Result<SymExprId, QueryError> {
        let Some((idx_bits, elem_bits)) = self.get(array).array_sort() else {
            return Err(QueryError::SolverError(
                "select requires an array-sorted operand".to_string(),
            ));
        };
        let index = self.zext(idx_bits, index)?;
        let mut cur = array;
        while let SymExpr::Store {
            array: base,
            index: store_idx,
            value,
            ..
        } = *self.get(cur)
        {
            if store_idx == index {
                return Ok(value);
            }
            if let (Some((_, si)), Some((_, qi))) = (self.as_const(store_idx), self.as_const(index))
                && si != qi
            {
                cur = base;
                continue;
            }
            break;
        }
        self.alloc(SymExpr::Select {
            array: cur,
            index,
            bits: elem_bits,
        })
    }

    /// Construct a functional array update `(store array index value)`.
    pub fn store(
        &mut self,
        array: SymExprId,
        index: SymExprId,
        value: SymExprId,
    ) -> Result<SymExprId, QueryError> {
        let Some((idx_bits, elem_bits)) = self.get(array).array_sort() else {
            return Err(QueryError::SolverError(
                "store requires an array-sorted operand".to_string(),
            ));
        };
        let index = self.zext(idx_bits, index)?;
        let value = self.zext(elem_bits, value)?;
        self.alloc(SymExpr::Store {
            array,
            index,
            value,
            index_bits: idx_bits,
            elem_bits,
        })
    }

    /// Return `true` if any node reachable from `roots` uses `QF_ABV` arrays.
    #[must_use]
    pub fn has_array_nodes(&self, roots: &[SymExprId]) -> bool {
        let mut visited: FastSet<SymExprId> = new_fast_set();
        let mut stack: Vec<SymExprId> = roots.to_vec();
        while let Some(id) = stack.pop() {
            if !visited.insert(id) {
                continue;
            }
            match self.nodes.get(id.0 as usize) {
                Some(SymExpr::ArrayVar { .. } | SymExpr::Select { .. } | SymExpr::Store { .. }) => {
                    return true;
                }
                Some(other) => other.for_each_child(|c| stack.push(c)),
                None => {}
            }
        }
        false
    }

    /// Construct a simplified unary expression.
    pub fn unary(&mut self, op: SymUnaryOp, arg: SymExprId) -> Result<SymExprId, QueryError> {
        let arg_bits = self.bits(arg);
        let out_bits = if op == SymUnaryOp::BoolNot {
            1
        } else {
            arg_bits
        };
        if let Some((_, v)) = self.as_const(arg) {
            let res = eval_unary(op, arg_bits, v);
            return self.bv_const(out_bits, res);
        }
        match (op, self.get(arg).clone()) {
            (
                SymUnaryOp::Neg,
                SymExpr::Unary {
                    op: SymUnaryOp::Neg,
                    arg: inner,
                    ..
                },
            )
            | (
                SymUnaryOp::BitNot,
                SymExpr::Unary {
                    op: SymUnaryOp::BitNot,
                    arg: inner,
                    ..
                },
            ) => {
                return Ok(inner);
            }
            (
                SymUnaryOp::BoolNot,
                SymExpr::Unary {
                    op: SymUnaryOp::BoolNot,
                    arg: inner,
                    ..
                },
            ) if self.bits(inner) == 1 => {
                return Ok(inner);
            }
            (
                SymUnaryOp::BoolNot,
                SymExpr::Binary {
                    op: bop, lhs, rhs, ..
                },
            ) => {
                if let Some(inv) = bop.invert_cmp() {
                    return self.binary(inv, lhs, rhs);
                }
            }
            _ => {}
        }
        self.alloc(SymExpr::Unary {
            op,
            bits: out_bits,
            arg,
        })
    }

    /// Construct a simplified binary expression (aligning mismatched widths defensively when needed).
    pub fn binary(
        &mut self,
        op: SymBinaryOp,
        lhs: SymExprId,
        rhs: SymExprId,
    ) -> Result<SymExprId, QueryError> {
        let lb = self.bits(lhs);
        let rb = self.bits(rhs);
        let w = lb.max(rb).clamp(1, 128);
        let lhs = if lb < w { self.zext(w, lhs)? } else { lhs };
        let rhs = if rb < w { self.zext(w, rhs)? } else { rhs };
        let out_bits = if op.is_predicate() { 1 } else { w };

        if let (Some((_, lv)), Some((_, rv))) = (self.as_const(lhs), self.as_const(rhs)) {
            return self.bv_const(out_bits, eval_binary(op, w, lv, rv));
        }
        let mask = bit_mask(w);
        if lhs == rhs {
            match op {
                SymBinaryOp::Sub
                | SymBinaryOp::BitXor
                | SymBinaryOp::Ne
                | SymBinaryOp::ULt
                | SymBinaryOp::UGt
                | SymBinaryOp::SLt
                | SymBinaryOp::SGt => {
                    return self.bv_const(out_bits, 0);
                }
                SymBinaryOp::Eq
                | SymBinaryOp::ULe
                | SymBinaryOp::UGe
                | SymBinaryOp::SLe
                | SymBinaryOp::SGe => return self.bv_const(1, 1),
                SymBinaryOp::BitAnd | SymBinaryOp::BitOr => return Ok(lhs),
                SymBinaryOp::BoolAnd | SymBinaryOp::BoolOr if w == 1 => return Ok(lhs),
                _ => {}
            }
        }
        if let Some((_, rv)) = self.as_const(rhs) {
            match op {
                SymBinaryOp::Add
                | SymBinaryOp::Sub
                | SymBinaryOp::BitOr
                | SymBinaryOp::BitXor
                | SymBinaryOp::Shl
                | SymBinaryOp::LShr
                | SymBinaryOp::AShr
                    if rv == 0 =>
                {
                    return Ok(lhs);
                }
                SymBinaryOp::Mul | SymBinaryOp::BitAnd if rv == 0 => return self.bv_const(w, 0),
                SymBinaryOp::Mul | SymBinaryOp::UDiv | SymBinaryOp::SDiv if rv == 1 => {
                    return Ok(lhs);
                }
                SymBinaryOp::BitAnd if rv == mask => return Ok(lhs),
                SymBinaryOp::BitOr if rv == mask => return self.bv_const(w, mask),
                SymBinaryOp::BoolAnd if rv == 0 => return self.bool_const(false),
                SymBinaryOp::BoolAnd if w == 1 && rv == 1 => return Ok(lhs),
                SymBinaryOp::BoolOr if rv != 0 => return self.bool_const(true),
                SymBinaryOp::BoolOr if w == 1 && rv == 0 => return Ok(lhs),
                SymBinaryOp::Eq if w == 1 && rv == 1 => return Ok(lhs),
                SymBinaryOp::Eq if w == 1 && rv == 0 => {
                    return self.unary(SymUnaryOp::BoolNot, lhs);
                }
                SymBinaryOp::Ne if w == 1 && rv == 0 => return Ok(lhs),
                SymBinaryOp::Ne if w == 1 && rv == 1 => {
                    return self.unary(SymUnaryOp::BoolNot, lhs);
                }
                _ => {}
            }
        }
        if let Some((_, lv)) = self.as_const(lhs) {
            match op {
                SymBinaryOp::Add | SymBinaryOp::BitOr | SymBinaryOp::BitXor if lv == 0 => {
                    return Ok(rhs);
                }
                SymBinaryOp::Mul | SymBinaryOp::BitAnd if lv == 0 => return self.bv_const(w, 0),
                SymBinaryOp::Mul if lv == 1 => return Ok(rhs),
                SymBinaryOp::BitAnd if lv == mask => return Ok(rhs),
                SymBinaryOp::BitOr if lv == mask => return self.bv_const(w, mask),
                SymBinaryOp::BoolAnd if lv == 0 => return self.bool_const(false),
                SymBinaryOp::BoolAnd if w == 1 && lv == 1 => return Ok(rhs),
                SymBinaryOp::BoolOr if lv != 0 => return self.bool_const(true),
                SymBinaryOp::BoolOr if w == 1 && lv == 0 => return Ok(rhs),
                _ => {}
            }
        }
        self.alloc(SymExpr::Binary {
            op,
            bits: out_bits,
            lhs,
            rhs,
        })
    }

    /// Construct a simplified bit-slice extraction `[lo, lo + bits)`.
    pub fn extract(&mut self, lo: u16, bits: u16, src: SymExprId) -> Result<SymExprId, QueryError> {
        let sb = self.bits(src);
        let lo_clamped = lo.min(sb.saturating_sub(1));
        let w = bits.max(1).min(sb - lo_clamped);
        if lo_clamped == 0 && w == sb {
            return Ok(src);
        }
        if let Some((_, v)) = self.as_const(src) {
            return self.bv_const(w, mask_u128(v >> lo_clamped, w));
        }
        self.alloc(SymExpr::Extract {
            lo: lo_clamped,
            bits: w,
            src,
        })
    }

    /// Construct a simplified concatenation `hi || lo`.
    pub fn concat(&mut self, hi: SymExprId, lo: SymExprId) -> Result<SymExprId, QueryError> {
        let hb = self.bits(hi);
        let lb = self.bits(lo);
        let total = hb.saturating_add(lb);
        if total == 0 || total > 128 {
            return Err(QueryError::SolverError(format!(
                "concat width {hb} + {lb} = {total} outside 1..=128"
            )));
        }
        if let (Some((_, hv)), Some((_, lv))) = (self.as_const(hi), self.as_const(lo)) {
            let shifted = if lb >= 128 { 0 } else { hv << lb };
            return self.bv_const(total, shifted | lv);
        }
        self.alloc(SymExpr::Concat {
            bits: total,
            hi,
            lo,
        })
    }

    /// Construct a simplified zero-extension (or truncation if `bits < width(src)`).
    pub fn zext(&mut self, bits: u16, src: SymExprId) -> Result<SymExprId, QueryError> {
        let w = bits.clamp(1, 128);
        let sb = self.bits(src);
        if w == sb {
            return Ok(src);
        }
        if w < sb {
            return self.extract(0, w, src);
        }
        if let Some((_, v)) = self.as_const(src) {
            return self.bv_const(w, v);
        }
        self.alloc(SymExpr::ZExt { bits: w, src })
    }

    /// Construct a simplified sign-extension (or truncation if `bits < width(src)`).
    pub fn sext(&mut self, bits: u16, src: SymExprId) -> Result<SymExprId, QueryError> {
        let w = bits.clamp(1, 128);
        let sb = self.bits(src);
        if w == sb {
            return Ok(src);
        }
        if w < sb {
            return self.extract(0, w, src);
        }
        if let Some((_, v)) = self.as_const(src) {
            return self.bv_const(w, sext_u128(v, sb) as u128);
        }
        self.alloc(SymExpr::SExt { bits: w, src })
    }

    /// Construct a simplified if-then-else expression.
    pub fn ite(
        &mut self,
        cond: SymExprId,
        then_val: SymExprId,
        else_val: SymExprId,
    ) -> Result<SymExprId, QueryError> {
        let cond_b = if self.bits(cond) == 1 {
            cond
        } else {
            let zero = self.bv_const(self.bits(cond), 0)?;
            self.binary(SymBinaryOp::Ne, cond, zero)?
        };
        if let Some((_, c)) = self.as_const(cond_b) {
            return Ok(if c != 0 { then_val } else { else_val });
        }
        let w = self.bits(then_val).max(self.bits(else_val)).clamp(1, 128);
        let tv = if self.bits(then_val) < w {
            self.zext(w, then_val)?
        } else {
            then_val
        };
        let ev = if self.bits(else_val) < w {
            self.zext(w, else_val)?
        } else {
            else_val
        };
        if tv == ev {
            return Ok(tv);
        }
        self.alloc(SymExpr::Ite {
            bits: w,
            cond: cond_b,
            then_val: tv,
            else_val: ev,
        })
    }

    /// Collect all symbolic variables reachable from `roots` as `name -> bits`.
    #[must_use]
    pub fn collect_vars(&self, roots: &[SymExprId]) -> BTreeMap<String, u16> {
        let mut vars = BTreeMap::new();
        let mut visited: FastSet<SymExprId> = new_fast_set();
        let mut stack: Vec<SymExprId> = roots.to_vec();
        while let Some(id) = stack.pop() {
            if !visited.insert(id) {
                continue;
            }
            match self.get(id) {
                SymExpr::Var { name, bits, .. } => {
                    vars.insert(name.clone(), *bits);
                }
                other => other.for_each_child(|c| stack.push(c)),
            }
        }
        vars
    }

    /// Iteratively evaluate `root` under `model` (unbound variables return `None`).
    #[must_use]
    pub fn eval(&self, root: SymExprId, model: &BTreeMap<String, u128>) -> Option<u128> {
        self.eval_with_arrays(root, model, &BTreeMap::new())
    }

    /// Iteratively evaluate `root` under bitvector `model` and array `arrays`.
    #[must_use]
    pub fn eval_with_arrays(
        &self,
        root: SymExprId,
        model: &BTreeMap<String, u128>,
        arrays: &BTreeMap<String, ArrayModel>,
    ) -> Option<u128> {
        let mut bv_cache: FastMap<SymExprId, u128> = new_fast_map();
        let mut arr_cache: FastMap<SymExprId, ArrayModel> = new_fast_map();
        let mut stack: Vec<(SymExprId, bool)> = vec![(root, false)];
        while let Some((id, ready)) = stack.pop() {
            if bv_cache.contains_key(&id) || arr_cache.contains_key(&id) {
                continue;
            }
            let node = self.nodes.get(id.0 as usize)?;
            if !ready {
                stack.push((id, true));
                node.for_each_child(|c| {
                    if !bv_cache.contains_key(&c) && !arr_cache.contains_key(&c) {
                        stack.push((c, false));
                    }
                });
                continue;
            }
            match node {
                SymExpr::ArrayVar { name, .. } => {
                    let am = arrays.get(name)?.clone();
                    arr_cache.insert(id, am);
                }
                SymExpr::Store {
                    array,
                    index,
                    value,
                    ..
                } => {
                    let base = arr_cache.get(array)?;
                    let idx = *bv_cache.get(index)? as u64;
                    let val = *bv_cache.get(value)? as u8;
                    arr_cache.insert(id, base.with_entry(idx, val));
                }
                SymExpr::Select {
                    array, index, bits, ..
                } => {
                    let base = arr_cache.get(array)?;
                    let idx = *bv_cache.get(index)? as u64;
                    bv_cache.insert(id, mask_u128(u128::from(base.get(idx)), *bits));
                }
                SymExpr::Const { bits, val } => {
                    bv_cache.insert(id, mask_u128(*val, *bits));
                }
                SymExpr::Var { name, bits, .. } => {
                    bv_cache.insert(id, mask_u128(*model.get(name)?, *bits));
                }
                SymExpr::Unary { op, bits, arg } => {
                    let av = *bv_cache.get(arg)?;
                    bv_cache.insert(id, mask_u128(eval_unary(*op, self.bits(*arg), av), *bits));
                }
                SymExpr::Binary { op, bits, lhs, rhs } => {
                    let lv = *bv_cache.get(lhs)?;
                    let rv = *bv_cache.get(rhs)?;
                    let op_w = self.bits(*lhs).max(self.bits(*rhs));
                    bv_cache.insert(id, mask_u128(eval_binary(*op, op_w, lv, rv), *bits));
                }
                SymExpr::Extract { lo, bits, src } => {
                    let sv = *bv_cache.get(src)?;
                    let v = if *lo >= 128 {
                        0
                    } else {
                        mask_u128(sv >> lo, *bits)
                    };
                    bv_cache.insert(id, v);
                }
                SymExpr::Concat { bits, hi, lo } => {
                    let hv = *bv_cache.get(hi)?;
                    let lv = *bv_cache.get(lo)?;
                    let lb = self.bits(*lo);
                    let shifted = if lb >= 128 { 0 } else { hv << lb };
                    bv_cache.insert(id, mask_u128(shifted | lv, *bits));
                }
                SymExpr::ZExt { bits, src } => {
                    bv_cache.insert(id, mask_u128(*bv_cache.get(src)?, *bits));
                }
                SymExpr::SExt { bits, src } => {
                    let sv = *bv_cache.get(src)?;
                    bv_cache.insert(id, mask_u128(sext_u128(sv, self.bits(*src)) as u128, *bits));
                }
                SymExpr::Ite {
                    bits,
                    cond,
                    then_val,
                    else_val,
                } => {
                    let chosen = if *bv_cache.get(cond)? != 0 {
                        *bv_cache.get(then_val)?
                    } else {
                        *bv_cache.get(else_val)?
                    };
                    bv_cache.insert(id, mask_u128(chosen, *bits));
                }
            }
        }
        bv_cache.get(&root).copied()
    }

    /// Return `true` iff every constraint in `constraints` evaluates to nonzero under `model`.
    #[must_use]
    pub fn verify_model(&self, constraints: &[SymExprId], model: &BTreeMap<String, u128>) -> bool {
        constraints
            .iter()
            .all(|&c| self.eval(c, model).is_some_and(|v| v != 0))
    }

    /// Return `true` iff every constraint in `constraints` evaluates to nonzero under
    /// `(model, arrays)`.
    #[must_use]
    pub fn verify_model_with_arrays(
        &self,
        constraints: &[SymExprId],
        model: &BTreeMap<String, u128>,
        arrays: &BTreeMap<String, ArrayModel>,
    ) -> bool {
        constraints.iter().all(|&c| {
            self.eval_with_arrays(c, model, arrays)
                .is_some_and(|v| v != 0)
        })
    }
}

pub(crate) fn eval_unary(op: SymUnaryOp, bits: u16, v: u128) -> u128 {
    let mv = mask_u128(v, bits);
    match op {
        SymUnaryOp::Neg => mask_u128(mv.wrapping_neg(), bits),
        SymUnaryOp::BitNot => mask_u128(!mv, bits),
        SymUnaryOp::BoolNot => u128::from(mv == 0),
    }
}

pub(crate) fn eval_binary(op: SymBinaryOp, bits: u16, lhs: u128, rhs: u128) -> u128 {
    let l = mask_u128(lhs, bits);
    let r = mask_u128(rhs, bits);
    let mask = bit_mask(bits);
    match op {
        SymBinaryOp::Add => l.wrapping_add(r) & mask,
        SymBinaryOp::Sub => l.wrapping_sub(r) & mask,
        SymBinaryOp::Mul => l.wrapping_mul(r) & mask,
        SymBinaryOp::UDiv => l.checked_div(r).map_or(mask, |q| q & mask),
        SymBinaryOp::URem => l.checked_rem(r).map_or(l, |q| q & mask),
        SymBinaryOp::SDiv => {
            let sl = sext_u128(l, bits);
            let sr = sext_u128(r, bits);
            if sr == 0 {
                if sl < 0 { 1 } else { mask }
            } else {
                (sl.wrapping_div(sr) as u128) & mask
            }
        }
        SymBinaryOp::SRem => {
            let sl = sext_u128(l, bits);
            let sr = sext_u128(r, bits);
            if sr == 0 {
                l
            } else {
                (sl.wrapping_rem(sr) as u128) & mask
            }
        }
        SymBinaryOp::BitAnd => (l & r) & mask,
        SymBinaryOp::BitOr => (l | r) & mask,
        SymBinaryOp::BitXor => (l ^ r) & mask,
        SymBinaryOp::Shl => {
            if r >= u128::from(bits) {
                0
            } else {
                (l << (r as u32)) & mask
            }
        }
        SymBinaryOp::LShr => {
            if r >= u128::from(bits) {
                0
            } else {
                (l >> (r as u32)) & mask
            }
        }
        SymBinaryOp::AShr => {
            let sl = sext_u128(l, bits);
            if r >= u128::from(bits) {
                if sl < 0 { mask } else { 0 }
            } else {
                ((sl >> (r as u32)) as u128) & mask
            }
        }
        SymBinaryOp::Eq => u128::from(l == r),
        SymBinaryOp::Ne => u128::from(l != r),
        SymBinaryOp::ULt => u128::from(l < r),
        SymBinaryOp::ULe => u128::from(l <= r),
        SymBinaryOp::UGt => u128::from(l > r),
        SymBinaryOp::UGe => u128::from(l >= r),
        SymBinaryOp::SLt => u128::from(sext_u128(l, bits) < sext_u128(r, bits)),
        SymBinaryOp::SLe => u128::from(sext_u128(l, bits) <= sext_u128(r, bits)),
        SymBinaryOp::SGt => u128::from(sext_u128(l, bits) > sext_u128(r, bits)),
        SymBinaryOp::SGe => u128::from(sext_u128(l, bits) >= sext_u128(r, bits)),
        SymBinaryOp::BoolAnd => u128::from(l != 0 && r != 0),
        SymBinaryOp::BoolOr => u128::from(l != 0 || r != 0),
    }
}

/// Outcome of checking satisfiability of a conjunction of symbolic constraints.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SolverResult {
    /// Satisfiable with a verified concrete assignment `var_name -> value`.
    Sat(BTreeMap<String, u128>),
    /// Provably unsatisfiable.
    Unsat,
    /// Solver could not prove `Sat` or `Unsat` within its theory or timeout budget.
    Unknown(String),
}

/// Pluggable SMT / bitvector solver interface.
pub trait SymSolver: Send + Sync {
    /// Check satisfiability of the conjunction `constraints` (each expected to be nonzero).
    fn check_sat(
        &self,
        arena: &SymArena,
        constraints: &[SymExprId],
        timeout_ms: u64,
    ) -> SolverResult;
}
