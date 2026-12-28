//! Bounded pure-Rust linear Mixed Boolean-Arithmetic (SiMBA) simplifier.
//!
//! Operates strictly on true linear MBA expressions over `Z_{2^w}` (`1 <= w <= 128`) with at most
//! [`MAX_SIMBA_VARS`] (`4`) distinct variables/opaque leaves. Every linear MBA expression has a
//! unique canonical evaluation signature across the `2^n` bit-corner vectors `{0, 1}^n` modulo
//! `2^w`: bitwise operators (`&`, `|`, `^`) are restricted to pure bitwise sub-expressions (so
//! arithmetic carries can never cross bitwise boundaries), `~L` is handled via `~L = -L - 1`, and
//! `*`/`<<` are restricted to constant scalars.
//!
//! Reconstructed candidates are checked against the original `2^n` corner signature and accepted
//! only when their tree AST size is strictly smaller than the input expression's tree AST size.
//! Works identically on native targets and `wasm32-unknown-unknown` (zero `unsafe`, zero external
//! dependencies, strictly deterministic).

use std::collections::BTreeMap;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::ir::{
    BinaryOp, CallTarget, EffectOp, ExprId, MidFunc, PureExpr, Terminator, UnaryOp, ValueId,
    bit_mask, mask_u128,
};
use crate::opt::build_def_expr_map;
use crate::opt_rules::DefExprMap;

/// Maximum distinct variable/opaque leaves accepted by the linear-MBA simplifier.
pub const MAX_SIMBA_VARS: usize = 4;

const MAX_CORNERS: usize = 1 << MAX_SIMBA_VARS;
const MAX_SIMBA_BITS: u16 = 128;
const MIN_REWRITE_COST: usize = 3;
const DEFAULT_MAX_INPUT_NODES: usize = 256;
const DEFAULT_INLINE_DEPTH: usize = 32;
const DEFAULT_MAX_EXPRS_PER_FUNC: usize = 128;
const THREE_VAR_COUNT: usize = 3;
const THREE_VAR_TABLE_LEN: usize = 1 << (1 << THREE_VAR_COUNT);
const THREE_VAR_FULL_MASK: u8 = u8::MAX;
const THREE_VAR_TT_X0: u8 = 0b1010_1010;
const THREE_VAR_TT_X1: u8 = 0b1100_1100;
const THREE_VAR_TT_X2: u8 = 0b1111_0000;
const UNSET_COST: u8 = u8::MAX;
const MAX_CONST_CHASE_DEPTH: usize = 8;
const FOUR_VAR_FULL_ROW: u8 = 0x0f;
const FOUR_VAR_PAIR_SPLITS: [[u8; MAX_SIMBA_VARS]; 3] = [[0, 1, 2, 3], [0, 2, 1, 3], [0, 3, 1, 2]];

/// Strict resource bounds for [`run_simba_pass`] and [`simplify_expr_simba`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimbaConfig {
    /// Maximum AST nodes inspected in a single input expression (default `256`).
    pub max_input_nodes: usize,
    /// Maximum recursion depth when inlining single-def `Assign` operands (default `32`).
    pub inline_depth: usize,
    /// Maximum candidate root expressions processed per function (default `128`).
    pub max_exprs_per_func: usize,
}

impl Default for SimbaConfig {
    fn default() -> Self {
        Self {
            max_input_nodes: DEFAULT_MAX_INPUT_NODES,
            inline_depth: DEFAULT_INLINE_DEPTH,
            max_exprs_per_func: DEFAULT_MAX_EXPRS_PER_FUNC,
        }
    }
}

/// Outcome of simplifying one expression with [`simplify_expr_simba`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimbaResult {
    /// Resulting (possibly unchanged) [`ExprId`].
    pub expr: ExprId,
    /// `true` when the returned expression is strictly smaller than the input.
    pub simplified: bool,
    /// Input tree AST node count (`0` if unsupported/unparsed).
    pub before_cost: usize,
    /// Output tree AST node count.
    pub after_cost: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum SimbaLeaf {
    Val(ValueId),
    Opaque(ExprId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParseCtx {
    Linear,
    Bitwise,
}

#[derive(Clone, Debug)]
enum ParsedNode {
    Const(u128),
    Var(u8),
    BitNot(Box<Self>),
    Neg(Box<Self>),
    BitAnd(Box<Self>, Box<Self>),
    BitOr(Box<Self>, Box<Self>),
    BitXor(Box<Self>, Box<Self>),
    Add(Box<Self>, Box<Self>),
    Sub(Box<Self>, Box<Self>),
    MulConst(Box<Self>, u128),
}

impl ParsedNode {
    fn cost(&self) -> usize {
        match self {
            Self::Const(_) | Self::Var(_) => 1,
            Self::BitNot(a) | Self::Neg(a) => a.cost().saturating_add(1),
            Self::MulConst(a, _) => a.cost().saturating_add(2),
            Self::BitAnd(a, b)
            | Self::BitOr(a, b)
            | Self::BitXor(a, b)
            | Self::Add(a, b)
            | Self::Sub(a, b) => a.cost().saturating_add(b.cost()).saturating_add(1),
        }
    }

    fn eval(&self, corner: usize, mask: u128) -> u128 {
        match self {
            Self::Const(c) => *c & mask,
            Self::Var(i) => u128::from(((corner >> usize::from(*i)) & 1) as u8),
            Self::BitNot(a) => (!a.eval(corner, mask)) & mask,
            Self::Neg(a) => a.eval(corner, mask).wrapping_neg() & mask,
            Self::BitAnd(a, b) => (a.eval(corner, mask) & b.eval(corner, mask)) & mask,
            Self::BitOr(a, b) => (a.eval(corner, mask) | b.eval(corner, mask)) & mask,
            Self::BitXor(a, b) => (a.eval(corner, mask) ^ b.eval(corner, mask)) & mask,
            Self::Add(a, b) => a.eval(corner, mask).wrapping_add(b.eval(corner, mask)) & mask,
            Self::Sub(a, b) => a.eval(corner, mask).wrapping_sub(b.eval(corner, mask)) & mask,
            Self::MulConst(a, c) => a.eval(corner, mask).wrapping_mul(*c) & mask,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct ParseFlags {
    op_nodes: usize,
    has_arith: bool,
    has_bit_logic: bool,
    has_add_sub: bool,
    has_neg: bool,
    has_bit_not: bool,
    unary_inv: usize,
    has_dup_leaf: bool,
    seen_leaf_bits: u8,
}

struct ParseState<'a> {
    func: &'a MidFunc,
    defs: &'a DefExprMap,
    bits: u16,
    mask: u128,
    max_nodes: usize,
    visited: usize,
    leaves: Vec<SimbaLeaf>,
    leaf_index: BTreeMap<SimbaLeaf, u8>,
    flags: ParseFlags,
}

impl<'a> ParseState<'a> {
    fn new(func: &'a MidFunc, defs: &'a DefExprMap, bits: u16, max_nodes: usize) -> Self {
        Self {
            func,
            defs,
            bits,
            mask: bit_mask(bits),
            max_nodes,
            visited: 0,
            leaves: Vec::new(),
            leaf_index: BTreeMap::new(),
            flags: ParseFlags::default(),
        }
    }

    fn intern_leaf(&mut self, leaf: SimbaLeaf) -> Option<ParsedNode> {
        let idx = if let Some(&existing) = self.leaf_index.get(&leaf) {
            existing
        } else {
            if self.leaves.len() >= MAX_SIMBA_VARS {
                return None;
            }
            let next = self.leaves.len() as u8;
            self.leaves.push(leaf);
            let _prev = self.leaf_index.insert(leaf, next);
            next
        };
        let bit = 1u8 << idx;
        if (self.flags.seen_leaf_bits & bit) != 0 {
            self.flags.has_dup_leaf = true;
        } else {
            self.flags.seen_leaf_bits |= bit;
        }
        Some(ParsedNode::Var(idx))
    }

    fn has_mba_signal(&self) -> bool {
        let f = self.flags;
        (f.has_dup_leaf && f.op_nodes >= 2)
            || (f.has_arith && f.has_bit_logic && (f.has_bit_not || f.has_dup_leaf))
            || (f.has_add_sub && f.has_neg)
            || f.unary_inv >= 2
    }

    fn parse(&mut self, id: ExprId, ctx: ParseCtx, depth: usize) -> Option<ParsedNode> {
        self.visited += 1;
        if self.visited > self.max_nodes || depth == 0 {
            return None;
        }
        let expr_bits = self.func.expr_bits(id)?;
        if expr_bits != self.bits {
            return None;
        }
        match self.func.exprs[id.index()].clone() {
            PureExpr::Const { value, .. } => {
                let v = mask_u128(value, self.bits);
                if ctx == ParseCtx::Bitwise && v != 0 && v != self.mask {
                    return None;
                }
                Some(ParsedNode::Const(v))
            }
            PureExpr::Value(v) => {
                if self.leaf_index.contains_key(&SimbaLeaf::Val(v)) {
                    return self.intern_leaf(SimbaLeaf::Val(v));
                }
                if let Some(&def) = self.defs.get(&v)
                    && def != id
                {
                    let saved_visited = self.visited;
                    let saved_leaves = self.leaves.clone();
                    let saved_map = self.leaf_index.clone();
                    let saved_flags = self.flags;
                    if let Some(node) = self.parse(def, ctx, depth - 1) {
                        return Some(node);
                    }
                    self.visited = saved_visited;
                    self.leaves = saved_leaves;
                    self.leaf_index = saved_map;
                    self.flags = saved_flags;
                }
                self.intern_leaf(SimbaLeaf::Val(v))
            }
            PureExpr::Unary { op, arg, .. } => match op {
                UnaryOp::BitNot => {
                    self.flags.op_nodes += 1;
                    self.flags.has_bit_logic = true;
                    self.flags.has_bit_not = true;
                    self.flags.unary_inv += 1;
                    let a = self.parse(arg, ctx, depth - 1)?;
                    Some(ParsedNode::BitNot(Box::new(a)))
                }
                UnaryOp::Neg if ctx == ParseCtx::Linear => {
                    self.flags.op_nodes += 1;
                    self.flags.has_arith = true;
                    self.flags.has_neg = true;
                    self.flags.unary_inv += 1;
                    let a = self.parse(arg, ParseCtx::Linear, depth - 1)?;
                    Some(ParsedNode::Neg(Box::new(a)))
                }
                _ => self.intern_leaf(SimbaLeaf::Opaque(id)),
            },
            PureExpr::Binary { op, lhs, rhs, .. } => {
                if self.func.expr_bits(lhs) != Some(self.bits)
                    || self.func.expr_bits(rhs) != Some(self.bits)
                {
                    return self.intern_leaf(SimbaLeaf::Opaque(id));
                }
                match op {
                    BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => {
                        let saved_visited = self.visited;
                        let saved_leaves = self.leaves.clone();
                        let saved_map = self.leaf_index.clone();
                        let saved_flags = self.flags;
                        self.flags.op_nodes += 1;
                        self.flags.has_bit_logic = true;
                        let parsed = self.parse(lhs, ParseCtx::Bitwise, depth - 1).and_then(|a| {
                            let b = self.parse(rhs, ParseCtx::Bitwise, depth - 1)?;
                            Some(match op {
                                BinaryOp::BitAnd => ParsedNode::BitAnd(Box::new(a), Box::new(b)),
                                BinaryOp::BitOr => ParsedNode::BitOr(Box::new(a), Box::new(b)),
                                _ => ParsedNode::BitXor(Box::new(a), Box::new(b)),
                            })
                        });
                        if parsed.is_some() {
                            return parsed;
                        }
                        self.visited = saved_visited;
                        self.leaves = saved_leaves;
                        self.leaf_index = saved_map;
                        self.flags = saved_flags;
                        self.intern_leaf(SimbaLeaf::Opaque(id))
                    }
                    BinaryOp::Add | BinaryOp::Sub if ctx == ParseCtx::Linear => {
                        self.flags.op_nodes += 1;
                        self.flags.has_arith = true;
                        self.flags.has_add_sub = true;
                        let a = self.parse(lhs, ParseCtx::Linear, depth - 1)?;
                        let b = self.parse(rhs, ParseCtx::Linear, depth - 1)?;
                        Some(if op == BinaryOp::Add {
                            ParsedNode::Add(Box::new(a), Box::new(b))
                        } else {
                            ParsedNode::Sub(Box::new(a), Box::new(b))
                        })
                    }
                    BinaryOp::Mul if ctx == ParseCtx::Linear => {
                        if let Some(c) = self.const_value(lhs) {
                            self.flags.op_nodes += 1;
                            self.flags.has_arith = true;
                            let b = self.parse(rhs, ParseCtx::Linear, depth - 1)?;
                            Some(ParsedNode::MulConst(Box::new(b), c))
                        } else if let Some(c) = self.const_value(rhs) {
                            self.flags.op_nodes += 1;
                            self.flags.has_arith = true;
                            let a = self.parse(lhs, ParseCtx::Linear, depth - 1)?;
                            Some(ParsedNode::MulConst(Box::new(a), c))
                        } else {
                            self.intern_leaf(SimbaLeaf::Opaque(id))
                        }
                    }
                    BinaryOp::Shl if ctx == ParseCtx::Linear => {
                        if let Some(sh) = self.const_value(rhs)
                            && sh < u128::from(self.bits)
                        {
                            self.flags.op_nodes += 1;
                            self.flags.has_arith = true;
                            let a = self.parse(lhs, ParseCtx::Linear, depth - 1)?;
                            let factor = mask_u128(1u128 << (sh as u32), self.bits);
                            Some(ParsedNode::MulConst(Box::new(a), factor))
                        } else {
                            self.intern_leaf(SimbaLeaf::Opaque(id))
                        }
                    }
                    _ => self.intern_leaf(SimbaLeaf::Opaque(id)),
                }
            }
            _ => self.intern_leaf(SimbaLeaf::Opaque(id)),
        }
    }

    fn const_value(&self, id: ExprId) -> Option<u128> {
        let mut cur = id;
        for _ in 0..MAX_CONST_CHASE_DEPTH {
            match self.func.exprs[cur.index()] {
                PureExpr::Const { bits, value } if bits == self.bits => {
                    return Some(mask_u128(value, self.bits));
                }
                PureExpr::Value(v) => {
                    cur = *self.defs.get(&v)?;
                }
                _ => return None,
            }
        }
        None
    }
}

/// Run the bounded linear-MBA (SiMBA) pass across candidate pure expressions in `func`.
///
/// Returns the number of root expressions strictly simplified.
pub fn run_simba_pass(func: &mut MidFunc, cfg: &SimbaConfig) -> usize {
    let defs = build_def_expr_map(func);
    let mut simplified = 0usize;
    let mut remaining = cfg.max_exprs_per_func;
    let mut cache: BTreeMap<ExprId, ExprId> = BTreeMap::new();
    let bbs: Vec<_> = func.blocks.keys().copied().collect();

    for bb in bbs {
        let effs = func.blocks[&bb].effects.clone();
        for eid in effs {
            if remaining == 0 {
                return simplified;
            }
            let mut eff = func.effects[eid.index()].clone();
            let mut changed = false;
            let mut try_one = |slot: &mut ExprId| {
                if remaining == 0 {
                    return;
                }
                let orig = *slot;
                if let Some(&cached) = cache.get(&orig) {
                    if cached != orig {
                        *slot = cached;
                        changed = true;
                        simplified += 1;
                    }
                    return;
                }
                if !is_simba_root(func, orig, &defs) {
                    return;
                }
                remaining -= 1;
                let res = simplify_inner(func, orig, &defs, cfg, true);
                let _prev = cache.insert(orig, res.expr);
                if res.simplified && res.expr != orig {
                    *slot = res.expr;
                    changed = true;
                    simplified += 1;
                }
            };
            match &mut eff {
                EffectOp::Assign { expr, .. } => try_one(expr),
                EffectOp::Store { val, .. } | EffectOp::StoreSlot { val, .. } => try_one(val),
                EffectOp::Call { target, args, .. } => {
                    if let CallTarget::Indirect(e) = target {
                        try_one(e);
                    }
                    for arg in args {
                        try_one(arg);
                    }
                }
                _ => {}
            }
            if changed {
                func.effects[eid.index()] = eff;
            }
        }
        let mut term = func.blocks[&bb].term.clone();
        if remaining > 0
            && let Terminator::Branch { ref mut cond, .. } = term
            && is_simba_root(func, *cond, &defs)
        {
            let orig = *cond;
            let next = if let Some(&cached) = cache.get(&orig) {
                cached
            } else {
                remaining -= 1;
                let res = simplify_inner(func, orig, &defs, cfg, true);
                let _prev = cache.insert(orig, res.expr);
                res.expr
            };
            if next != orig {
                *cond = next;
                simplified += 1;
                if let Some(block) = func.blocks.get_mut(&bb) {
                    block.term = term;
                }
            }
        }
    }

    simplified
}

/// Simplify a single pure expression `root` inside `func` using the bounded linear-MBA solver.
pub fn simplify_expr_simba(func: &mut MidFunc, root: ExprId, cfg: &SimbaConfig) -> SimbaResult {
    let defs = build_def_expr_map(func);
    simplify_inner(func, root, &defs, cfg, false)
}

#[cfg(not(all(feature = "egraph", not(target_arch = "wasm32"))))]
pub(crate) fn simplify_expr_simba_with_defs(
    func: &mut MidFunc,
    root: ExprId,
    defs: &DefExprMap,
    cfg: &SimbaConfig,
) -> SimbaResult {
    simplify_inner(func, root, defs, cfg, false)
}

fn is_simba_root(func: &MidFunc, root: ExprId, defs: &DefExprMap) -> bool {
    let mut id = root;
    if let PureExpr::Value(v) = func.exprs[id.index()]
        && let Some(&d) = defs.get(&v)
    {
        id = d;
    }
    matches!(
        func.exprs[id.index()],
        PureExpr::Binary {
            op: BinaryOp::Add
                | BinaryOp::Sub
                | BinaryOp::Mul
                | BinaryOp::Shl
                | BinaryOp::BitAnd
                | BinaryOp::BitOr
                | BinaryOp::BitXor,
            bits,
            ..
        } if bits > 0 && bits <= MAX_SIMBA_BITS
    ) || matches!(
        func.exprs[id.index()],
        PureExpr::Unary {
            op: UnaryOp::BitNot | UnaryOp::Neg,
            bits,
            ..
        } if bits > 0 && bits <= MAX_SIMBA_BITS
    )
}

fn unchanged(root: ExprId, cost: usize) -> SimbaResult {
    SimbaResult {
        expr: root,
        simplified: false,
        before_cost: cost,
        after_cost: cost,
    }
}

fn simplify_inner(
    func: &mut MidFunc,
    root: ExprId,
    defs: &DefExprMap,
    cfg: &SimbaConfig,
    require_signal: bool,
) -> SimbaResult {
    let Some(bits) = func.expr_bits(root) else {
        return unchanged(root, 0);
    };
    if bits == 0 || bits > MAX_SIMBA_BITS || !is_simba_root(func, root, defs) {
        return unchanged(root, 1);
    }
    let mask = bit_mask(bits);
    let mut state = ParseState::new(func, defs, bits, cfg.max_input_nodes);
    let Some(parsed) = state.parse(root, ParseCtx::Linear, cfg.inline_depth.max(1)) else {
        return unchanged(root, 1);
    };
    let before_cost = parsed.cost();
    if before_cost < MIN_REWRITE_COST || (require_signal && !state.has_mba_signal()) {
        return unchanged(root, before_cost);
    }

    let var_count = state.leaves.len();
    let corners = 1usize << var_count;
    let mut target = [0u128; MAX_CORNERS];
    for (m, slot) in target.iter_mut().enumerate().take(corners) {
        *slot = parsed.eval(m, mask);
    }

    let Some(best) = synthesize_linear_mba(&target, var_count, mask, before_cost) else {
        return unchanged(root, before_cost);
    };
    let after_cost = best.cost();
    if after_cost >= before_cost {
        return unchanged(root, before_cost);
    }
    // Fail-closed semantic check across all 2^n bit-corner vectors.
    for (m, &expected) in target.iter().enumerate().take(corners) {
        if best.eval(m, mask) != expected {
            return unchanged(root, before_cost);
        }
    }

    let new_expr = emit_to_mid(func, &best, bits, &state.leaves);
    if func.expr_bits(new_expr) != Some(bits) {
        return unchanged(root, before_cost);
    }
    SimbaResult {
        expr: new_expr,
        simplified: true,
        before_cost,
        after_cost,
    }
}

fn emit_to_mid(func: &mut MidFunc, node: &ParsedNode, bits: u16, leaves: &[SimbaLeaf]) -> ExprId {
    match node {
        ParsedNode::Const(c) => func.const_expr(bits, mask_u128(*c, bits)),
        ParsedNode::Var(i) => match leaves[usize::from(*i)] {
            SimbaLeaf::Val(v) => func.value_expr(v),
            SimbaLeaf::Opaque(e) => e,
        },
        ParsedNode::BitNot(a) => {
            let na = emit_to_mid(func, a, bits, leaves);
            func.alloc_expr(PureExpr::Unary {
                op: UnaryOp::BitNot,
                bits,
                arg: na,
            })
        }
        ParsedNode::Neg(a) => {
            let na = emit_to_mid(func, a, bits, leaves);
            func.alloc_expr(PureExpr::Unary {
                op: UnaryOp::Neg,
                bits,
                arg: na,
            })
        }
        ParsedNode::MulConst(a, c) => {
            let na = emit_to_mid(func, a, bits, leaves);
            let nc = func.const_expr(bits, mask_u128(*c, bits));
            func.alloc_expr(PureExpr::Binary {
                op: BinaryOp::Mul,
                bits,
                lhs: na,
                rhs: nc,
            })
        }
        ParsedNode::BitAnd(a, b)
        | ParsedNode::BitOr(a, b)
        | ParsedNode::BitXor(a, b)
        | ParsedNode::Add(a, b)
        | ParsedNode::Sub(a, b) => {
            let op = match node {
                ParsedNode::BitAnd(..) => BinaryOp::BitAnd,
                ParsedNode::BitOr(..) => BinaryOp::BitOr,
                ParsedNode::BitXor(..) => BinaryOp::BitXor,
                ParsedNode::Add(..) => BinaryOp::Add,
                _ => BinaryOp::Sub,
            };
            let na = emit_to_mid(func, a, bits, leaves);
            let nb = emit_to_mid(func, b, bits, leaves);
            func.alloc_expr(PureExpr::Binary {
                op,
                bits,
                lhs: na,
                rhs: nb,
            })
        }
    }
}

#[derive(Clone, Copy)]
struct WeightedTerm {
    coeff: u128,
    truth_table: u16,
}

struct BestCandidate {
    cost: usize,
    node: ParsedNode,
}

fn var_truth_table(var_idx: usize, var_count: usize) -> u16 {
    let corners = 1usize << var_count;
    let mut tt = 0u16;
    for m in 0..corners {
        if ((m >> var_idx) & 1) != 0 {
            tt |= 1u16 << m;
        }
    }
    tt
}

fn full_truth_mask(var_count: usize) -> u16 {
    let corners = 1u32 << var_count;
    ((1u32 << corners) - 1) as u16
}

fn synthesize_linear_mba(
    target: &[u128; MAX_CORNERS],
    var_count: usize,
    mask: u128,
    cost_limit: usize,
) -> Option<ParsedNode> {
    let corners = 1usize << var_count;
    let c0 = target[0] & mask;
    let mut delta = [0u128; MAX_CORNERS];
    let mut any_nonzero = false;
    for m in 1..corners {
        let d = target[m].wrapping_sub(c0) & mask;
        delta[m] = d;
        if d != 0 {
            any_nonzero = true;
        }
    }
    if !any_nonzero {
        return Some(ParsedNode::Const(c0));
    }

    let full_tt = full_truth_mask(var_count);
    let mut best: Option<BestCandidate> = None;
    let mut consider = |cand: ParsedNode| {
        let c = cand.cost();
        if c < cost_limit && best.as_ref().is_none_or(|b| c < b.cost) {
            best = Some(BestCandidate {
                cost: c,
                node: cand,
            });
        }
    };

    for peel_mask in 0..corners {
        let mut rem = delta;
        let mut terms: Vec<WeightedTerm> = Vec::new();
        for i in 0..var_count {
            if ((peel_mask >> i) & 1) == 0 {
                continue;
            }
            let ai = delta[1usize << i];
            if ai == 0 {
                continue;
            }
            terms.push(WeightedTerm {
                coeff: ai,
                truth_table: var_truth_table(i, var_count),
            });
            for (m, slot) in rem.iter_mut().enumerate().take(corners).skip(1) {
                if ((m >> i) & 1) != 0 {
                    *slot = slot.wrapping_sub(ai) & mask;
                }
            }
        }
        let mut groups: BTreeMap<u128, u16> = BTreeMap::new();
        for (m, &d) in rem.iter().enumerate().take(corners).skip(1) {
            if d != 0 {
                *groups.entry(d).or_insert(0) |= 1u16 << m;
            }
        }
        for (coeff, truth_table) in groups {
            terms.push(WeightedTerm { coeff, truth_table });
        }
        if terms.len() * 2 > cost_limit {
            continue;
        }
        if let Some(ast) = build_sum_ast(c0, &terms, var_count, mask) {
            consider(ast);
        }
        // Absorb `c0` into a term with `coeff == c0`: `c0 + c0 * B == (-c0) * (~B) (mod 2^w)`.
        if c0 != 0 {
            for idx in 0..terms.len() {
                if terms[idx].coeff == c0 && (terms[idx].truth_table & 1) == 0 {
                    let mut absorbed = terms.clone();
                    absorbed[idx] = WeightedTerm {
                        coeff: c0.wrapping_neg() & mask,
                        truth_table: full_tt ^ terms[idx].truth_table,
                    };
                    if let Some(ast) = build_sum_ast(0, &absorbed, var_count, mask) {
                        consider(ast);
                    }
                }
            }
        }
    }

    best.map(|b| b.node)
}

fn build_sum_ast(
    c0: u128,
    terms: &[WeightedTerm],
    var_count: usize,
    mask: u128,
) -> Option<ParsedNode> {
    let mut pos: Vec<ParsedNode> = Vec::new();
    let mut neg: Vec<ParsedNode> = Vec::new();
    for term in terms {
        if term.coeff == 0 {
            continue;
        }
        let base = synth_bool(term.truth_table, var_count)?;
        let neg_k = term.coeff.wrapping_neg() & mask;
        let is_neg = neg_k < term.coeff;
        let mag = if is_neg { neg_k } else { term.coeff };
        let scaled = if mag == 1 {
            base
        } else {
            ParsedNode::MulConst(Box::new(base), mag)
        };
        if is_neg {
            neg.push(scaled);
        } else {
            pos.push(scaled);
        }
    }

    let c0_neg = c0.wrapping_neg() & mask;
    let c0_is_neg = c0 != 0 && c0_neg < c0;
    let mut c0_used = c0 == 0;

    let mut acc: Option<ParsedNode> = None;
    if pos.is_empty() && !c0_used && !c0_is_neg {
        acc = Some(ParsedNode::Const(c0));
        c0_used = true;
    }
    for p in pos {
        acc = Some(match acc {
            None => p,
            Some(prev) => ParsedNode::Add(Box::new(prev), Box::new(p)),
        });
    }
    for n in neg {
        acc = Some(match acc {
            None => ParsedNode::Neg(Box::new(n)),
            Some(prev) => ParsedNode::Sub(Box::new(prev), Box::new(n)),
        });
    }
    if !c0_used {
        acc = Some(match acc {
            None => ParsedNode::Const(c0),
            Some(prev) if c0_is_neg => {
                ParsedNode::Sub(Box::new(prev), Box::new(ParsedNode::Const(c0_neg)))
            }
            Some(prev) => ParsedNode::Add(Box::new(prev), Box::new(ParsedNode::Const(c0))),
        });
    }
    Some(acc.unwrap_or(ParsedNode::Const(0)))
}

#[derive(Clone, Copy)]
enum BoolOp {
    Zero,
    Ones,
    Var(u8),
    Not(u8),
    And(u8, u8),
    Or(u8, u8),
    Xor(u8, u8),
}

#[derive(Clone, Copy)]
struct BoolEntry {
    cost: u8,
    op: BoolOp,
}

fn three_var_table() -> &'static [BoolEntry; THREE_VAR_TABLE_LEN] {
    static TABLE: OnceLock<[BoolEntry; THREE_VAR_TABLE_LEN]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut tbl = [BoolEntry {
            cost: UNSET_COST,
            op: BoolOp::Zero,
        }; THREE_VAR_TABLE_LEN];
        tbl[0] = BoolEntry {
            cost: 1,
            op: BoolOp::Zero,
        };
        tbl[usize::from(THREE_VAR_FULL_MASK)] = BoolEntry {
            cost: 1,
            op: BoolOp::Ones,
        };
        tbl[usize::from(THREE_VAR_TT_X0)] = BoolEntry {
            cost: 1,
            op: BoolOp::Var(0),
        };
        tbl[usize::from(THREE_VAR_TT_X1)] = BoolEntry {
            cost: 1,
            op: BoolOp::Var(1),
        };
        tbl[usize::from(THREE_VAR_TT_X2)] = BoolEntry {
            cost: 1,
            op: BoolOp::Var(2),
        };

        loop {
            let mut improved = false;
            for a in 0..THREE_VAR_TABLE_LEN {
                let ca = tbl[a].cost;
                if ca == UNSET_COST {
                    continue;
                }
                let na = !(a as u8);
                let nc = ca.saturating_add(1);
                if nc < tbl[usize::from(na)].cost {
                    tbl[usize::from(na)] = BoolEntry {
                        cost: nc,
                        op: BoolOp::Not(a as u8),
                    };
                    improved = true;
                }
            }
            for a in 0..THREE_VAR_TABLE_LEN {
                let ca = tbl[a].cost;
                if ca == UNSET_COST {
                    continue;
                }
                for b in a..THREE_VAR_TABLE_LEN {
                    let cb = tbl[b].cost;
                    if cb == UNSET_COST {
                        continue;
                    }
                    let nc = ca.saturating_add(cb).saturating_add(1);
                    if nc == UNSET_COST {
                        continue;
                    }
                    let (au, bu) = (a as u8, b as u8);
                    let candidates = [
                        (au & bu, BoolOp::And(au, bu)),
                        (au | bu, BoolOp::Or(au, bu)),
                        (au ^ bu, BoolOp::Xor(au, bu)),
                    ];
                    for (tt, op) in candidates {
                        if nc < tbl[usize::from(tt)].cost {
                            tbl[usize::from(tt)] = BoolEntry { cost: nc, op };
                            improved = true;
                        }
                    }
                }
            }
            if !improved {
                break;
            }
        }
        tbl
    })
}

fn emit_bool3(tt: u8, vars: [Option<u8>; THREE_VAR_COUNT]) -> ParsedNode {
    let entry = three_var_table()[usize::from(tt)];
    match entry.op {
        BoolOp::Zero => ParsedNode::Const(0),
        BoolOp::Ones => ParsedNode::Const(u128::MAX),
        BoolOp::Var(i) => match vars[usize::from(i)] {
            Some(v) => ParsedNode::Var(v),
            None => ParsedNode::Const(0),
        },
        BoolOp::Not(a) => ParsedNode::BitNot(Box::new(emit_bool3(a, vars))),
        BoolOp::And(a, b) => {
            ParsedNode::BitAnd(Box::new(emit_bool3(a, vars)), Box::new(emit_bool3(b, vars)))
        }
        BoolOp::Or(a, b) => {
            ParsedNode::BitOr(Box::new(emit_bool3(a, vars)), Box::new(emit_bool3(b, vars)))
        }
        BoolOp::Xor(a, b) => {
            ParsedNode::BitXor(Box::new(emit_bool3(a, vars)), Box::new(emit_bool3(b, vars)))
        }
    }
}

fn synth_bool(tt: u16, var_count: usize) -> Option<ParsedNode> {
    if var_count <= THREE_VAR_COUNT {
        let period = 1usize << var_count;
        let mut tt8 = 0u8;
        for m in 0..(1usize << THREE_VAR_COUNT) {
            if ((tt >> (m % period)) & 1) != 0 {
                tt8 |= 1u8 << m;
            }
        }
        let vars = [
            (var_count > 0).then_some(0),
            (var_count > 1).then_some(1),
            (var_count > 2).then_some(2),
        ];
        return Some(emit_bool3(tt8, vars));
    }

    // 4-variable case: first check if the function is independent of any variable.
    let mut best: Option<BestCandidate> = None;
    let mut consider = |node: ParsedNode| {
        let c = node.cost();
        if best.as_ref().is_none_or(|b| c < b.cost) {
            best = Some(BestCandidate { cost: c, node });
        }
    };

    for split in 0..MAX_SIMBA_VARS {
        let mut rem = [0u8; THREE_VAR_COUNT];
        let mut pos = 0usize;
        for v in 0..MAX_SIMBA_VARS {
            if v != split {
                rem[pos] = v as u8;
                pos += 1;
            }
        }
        let (mut lo, mut hi) = (0u8, 0u8);
        for m3 in 0..(1usize << THREE_VAR_COUNT) {
            let mut base = 0usize;
            for (bit, &orig_v) in rem.iter().enumerate() {
                if ((m3 >> bit) & 1) != 0 {
                    base |= 1usize << usize::from(orig_v);
                }
            }
            if ((tt >> base) & 1) != 0 {
                lo |= 1u8 << m3;
            }
            if ((tt >> (base | (1usize << split))) & 1) != 0 {
                hi |= 1u8 << m3;
            }
        }
        let vars = [Some(rem[0]), Some(rem[1]), Some(rem[2])];
        if lo == hi {
            return Some(emit_bool3(lo, vars));
        }
        let sv = ParsedNode::Var(split as u8);
        if lo == 0 {
            consider(ParsedNode::BitAnd(
                Box::new(sv),
                Box::new(emit_bool3(hi, vars)),
            ));
        } else if hi == 0 {
            consider(ParsedNode::BitAnd(
                Box::new(ParsedNode::BitNot(Box::new(sv))),
                Box::new(emit_bool3(lo, vars)),
            ));
        } else if lo == THREE_VAR_FULL_MASK {
            consider(ParsedNode::BitOr(
                Box::new(ParsedNode::BitNot(Box::new(sv))),
                Box::new(emit_bool3(hi, vars)),
            ));
        } else if hi == THREE_VAR_FULL_MASK {
            consider(ParsedNode::BitOr(
                Box::new(sv),
                Box::new(emit_bool3(lo, vars)),
            ));
        } else if lo == !hi {
            consider(ParsedNode::BitXor(
                Box::new(sv),
                Box::new(emit_bool3(lo, vars)),
            ));
        } else {
            let b_lo = emit_bool3(lo, vars);
            let b_hi = emit_bool3(hi, vars);
            let mux = ParsedNode::BitOr(
                Box::new(ParsedNode::BitAnd(
                    Box::new(ParsedNode::BitNot(Box::new(sv.clone()))),
                    Box::new(b_lo.clone()),
                )),
                Box::new(ParsedNode::BitAnd(Box::new(sv.clone()), Box::new(b_hi))),
            );
            consider(mux);
            let b_diff = emit_bool3(lo ^ hi, vars);
            let reed = ParsedNode::BitXor(
                Box::new(b_lo),
                Box::new(ParsedNode::BitAnd(Box::new(sv), Box::new(b_diff))),
            );
            consider(reed);
        }
    }

    // Check disjoint 2+2 decompositions `g(a, b) op h(c, d)`.
    for [a, b, c, d] in FOUR_VAR_PAIR_SPLITS {
        let mut rows = [0u8; MAX_SIMBA_VARS];
        for (r, row_slot) in rows.iter_mut().enumerate() {
            let mut row = 0u8;
            for col in 0..MAX_SIMBA_VARS {
                let m = ((r & 1) << a)
                    | (((r >> 1) & 1) << b)
                    | ((col & 1) << c)
                    | (((col >> 1) & 1) << d);
                if ((tt >> m) & 1) != 0 {
                    row |= 1u8 << col;
                }
            }
            *row_slot = row;
        }
        let expand2 = |nibble: u8| nibble | (nibble << 4);
        let va = [Some(a), Some(b), None];
        let vc = [Some(c), Some(d), None];
        if let Some(h) = rows.iter().copied().find(|&r| r != 0)
            && rows.iter().all(|&r| r == 0 || r == h)
        {
            let mut g = 0u8;
            for (r, &rv) in rows.iter().enumerate() {
                if rv == h {
                    g |= 1u8 << r;
                }
            }
            consider(ParsedNode::BitAnd(
                Box::new(emit_bool3(expand2(g), va)),
                Box::new(emit_bool3(expand2(h), vc)),
            ));
        }
        if let Some(h) = rows.iter().copied().find(|&r| r != FOUR_VAR_FULL_ROW)
            && rows.iter().all(|&r| r == FOUR_VAR_FULL_ROW || r == h)
        {
            let mut g = 0u8;
            for (r, &rv) in rows.iter().enumerate() {
                if rv == FOUR_VAR_FULL_ROW {
                    g |= 1u8 << r;
                }
            }
            consider(ParsedNode::BitOr(
                Box::new(emit_bool3(expand2(g), va)),
                Box::new(emit_bool3(expand2(h), vc)),
            ));
        }
        let h0 = rows[0];
        let h1 = (!h0) & FOUR_VAR_FULL_ROW;
        if rows.iter().all(|&r| r == h0 || r == h1) {
            let mut g = 0u8;
            for (r, &rv) in rows.iter().enumerate() {
                if rv == h1 {
                    g |= 1u8 << r;
                }
            }
            consider(ParsedNode::BitXor(
                Box::new(emit_bool3(expand2(g), va)),
                Box::new(emit_bool3(expand2(h0), vc)),
            ));
        }
    }

    best.map(|b| b.node)
}
