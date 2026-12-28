//! Bounded width-tagged e-graph simplification for pure bitvector, boolean, and MBA expressions.
//!
//! Uses `egg 0.11` (`MIT`, `deterministic` feature) on non-`wasm32` hosts when the `egraph`
//! feature is enabled (default). On `wasm32-unknown-unknown`, `egg`'s transitive `quanta` clock
//! calls `web_sys::Window::performance`, so `egg` is excluded under `cfg(target_arch = "wasm32")`
//! to keep headless `wasmtime` builds free of JS imports; a compact deterministic pure-Rust MBA
//! fallback runs there instead.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::ir::{
    BinaryOp, CallTarget, EffectOp, ExprId, IrDiagnosticKind, MidFunc, PureExpr, Terminator,
    UnaryOp,
};
use crate::opt::build_def_expr_map;
use crate::opt_rules::DefExprMap;

/// Strict resource limits for the bounded e-graph pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EgraphConfig {
    /// Maximum e-nodes allowed per expression rewrite (default `4_096`).
    pub node_limit: usize,
    /// Maximum equality-saturation iterations per expression (default `12`).
    pub iter_limit: usize,
    /// Legacy wall-clock limit field retained for configuration compatibility (default `25`).
    /// Saturation and [`run_egraph_pass`] enforce deterministic `node_limit`, `iter_limit`, and
    /// per-function e-node budgets instead of wall-clock timers so output is strictly identical
    /// across host CPU loads.
    pub time_limit_ms: u64,
    /// Maximum AST size of a single input tree submitted to the e-graph (default `256`).
    pub max_input_nodes: usize,
    /// Maximum depth when inlining single-def `Assign` operands into an e-graph tree (default `64`).
    pub inline_depth: usize,
}

impl Default for EgraphConfig {
    fn default() -> Self {
        Self {
            node_limit: 4_096,
            iter_limit: 12,
            time_limit_ms: 25,
            max_input_nodes: 256,
            inline_depth: 64,
        }
    }
}

/// Outcome of simplifying a single expression with [`simplify_expr_egraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EgraphResult {
    /// Resulting (possibly unchanged) [`ExprId`].
    pub expr: ExprId,
    /// `true` when the returned expression is strictly smaller than the input.
    pub simplified: bool,
    /// `true` when `node_limit`, `iter_limit`, `time_limit_ms`, or `max_input_nodes` was hit.
    pub budget_exhausted: bool,
    /// Initial AST node count.
    pub before_cost: usize,
    /// Extracted AST node count.
    pub after_cost: usize,
}

const FUNC_NODE_BUDGET_MULT: usize = 8;
const DEFAULT_MAX_EXPRS_PER_FUNC: usize = 64;
const MAX_BUDGET_DIAGS: usize = 16;
const MAX_EGRAPH_BITS: u16 = 128;
const MIN_SATURATE_OPS: usize = 2;

/// Run the bounded e-graph pass across all pure expressions in `func`.
///
/// Returns the number of root expressions that were strictly simplified. Emits
/// [`IrDiagnosticKind::RewriteBudgetExhausted`] (capped at 16 per pass) whenever a limit is hit.
pub fn run_egraph_pass(func: &mut MidFunc, cfg: &EgraphConfig) -> usize {
    let defs = build_def_expr_map(func);
    let mut simplified_count = 0usize;
    let mut budget_diags = 0usize;
    let mut cache: BTreeMap<ExprId, EgraphResult> = BTreeMap::new();
    let mut remaining_nodes = cfg
        .node_limit
        .saturating_mul(FUNC_NODE_BUDGET_MULT)
        .max(cfg.node_limit);
    let mut remaining_exprs = DEFAULT_MAX_EXPRS_PER_FUNC;
    let mut budget_hit = false;

    let bbs: Vec<_> = func.blocks.keys().copied().collect();
    for bb in bbs {
        let effs = func.blocks[&bb].effects.clone();
        for eid in effs {
            if budget_hit {
                return simplified_count;
            }
            let origin = func.origin_addrs[eid.index()];
            let mut eff = func.effects[eid.index()].clone();
            let mut changed = false;
            let mut run_one = |e: &mut ExprId| {
                if budget_hit || !is_worth_saturating(func, *e, &defs, cfg) {
                    return;
                }
                let res = if let Some(&c) = cache.get(e) {
                    c
                } else {
                    if remaining_nodes == 0 || remaining_exprs == 0 {
                        if budget_diags < MAX_BUDGET_DIAGS {
                            func.push_diag(
                                IrDiagnosticKind::RewriteBudgetExhausted,
                                Some(func.entry_addr),
                                "e-graph per-function deterministic node budget exhausted",
                            );
                        }
                        budget_hit = true;
                        return;
                    }
                    remaining_exprs -= 1;
                    let (r, used) = simplify_expr_with_defs_budget(func, *e, &defs, cfg);
                    remaining_nodes = remaining_nodes.saturating_sub(used.max(1));
                    cache.insert(*e, r);
                    r
                };
                if res.budget_exhausted && budget_diags < 16 {
                    func.push_diag(
                        IrDiagnosticKind::RewriteBudgetExhausted,
                        origin,
                        format!(
                            "e-graph budget exhausted (nodes={}, before={}, after={})",
                            cfg.node_limit, res.before_cost, res.after_cost
                        ),
                    );
                    budget_diags += 1;
                }
                if res.simplified && res.expr != *e {
                    *e = res.expr;
                    changed = true;
                    simplified_count += 1;
                }
            };
            match &mut eff {
                EffectOp::Assign { expr, .. } => run_one(expr),
                EffectOp::Store { val, .. } | EffectOp::StoreSlot { val, .. } => run_one(val),
                EffectOp::Call { target, args, .. } => {
                    if let CallTarget::Indirect(e) = target {
                        run_one(e);
                    }
                    for a in args {
                        run_one(a);
                    }
                }
                _ => {}
            }
            if changed {
                func.effects[eid.index()] = eff;
            }
        }
        let mut term = func.blocks[&bb].term.clone();
        if !budget_hit
            && let Terminator::Branch { ref mut cond, .. } = term
            && is_worth_saturating(func, *cond, &defs, cfg)
        {
            let res = if let Some(&c) = cache.get(cond) {
                Some(c)
            } else if remaining_nodes == 0 || remaining_exprs == 0 {
                if budget_diags < MAX_BUDGET_DIAGS {
                    func.push_diag(
                        IrDiagnosticKind::RewriteBudgetExhausted,
                        Some(func.entry_addr),
                        "e-graph per-function deterministic node budget exhausted",
                    );
                }
                return simplified_count;
            } else {
                remaining_exprs -= 1;
                let (r, used) = simplify_expr_with_defs_budget(func, *cond, &defs, cfg);
                remaining_nodes = remaining_nodes.saturating_sub(used.max(1));
                cache.insert(*cond, r);
                Some(r)
            };
            if let Some(res) = res {
                if res.budget_exhausted && budget_diags < 16 {
                    func.push_diag(
                        IrDiagnosticKind::RewriteBudgetExhausted,
                        Some(func.blocks[&bb].origin_range.start_addr()),
                        format!(
                            "e-graph budget exhausted on branch condition (nodes={}, before={}, after={})",
                            cfg.node_limit, res.before_cost, res.after_cost
                        ),
                    );
                    budget_diags += 1;
                }
                if res.simplified && res.expr != *cond {
                    *cond = res.expr;
                    simplified_count += 1;
                    if let Some(b) = func.blocks.get_mut(&bb) {
                        b.term = term;
                    }
                }
            }
        }
    }

    simplified_count
}

/// Simplify a single pure expression `root` inside `func` using the bounded e-graph pass.
pub fn simplify_expr_egraph(func: &mut MidFunc, root: ExprId, cfg: &EgraphConfig) -> EgraphResult {
    let defs = build_def_expr_map(func);
    simplify_expr_with_defs(func, root, &defs, cfg)
}

fn simplify_expr_with_defs(
    func: &mut MidFunc,
    root: ExprId,
    defs: &DefExprMap,
    cfg: &EgraphConfig,
) -> EgraphResult {
    simplify_expr_with_defs_budget(func, root, defs, cfg).0
}

fn simplify_expr_with_defs_budget(
    func: &mut MidFunc,
    root: ExprId,
    defs: &DefExprMap,
    cfg: &EgraphConfig,
) -> (EgraphResult, usize) {
    #[cfg(all(feature = "egraph", not(target_arch = "wasm32")))]
    {
        host_egg::simplify_with_nodes(func, root, defs, cfg)
    }
    #[cfg(not(all(feature = "egraph", not(target_arch = "wasm32"))))]
    {
        let _cfg = cfg;
        let r = fallback::simplify(func, root, defs);
        (r, r.before_cost)
    }
}

/// Fast structural pre-filter avoiding `egg` construction on trivial expressions (`x + 1`,
/// `x & 0xff`, `(x + y) + z`) that no rewrite rule in `egraph_egg` can shrink.
///
/// Admits an expression when its root is a supported operator and bounded traversal finds either:
/// - mixed arithmetic and bitwise operators (MBA candidate, e.g. `(x | y) - (x & y)` or `~x + 1`),
/// - a repeated non-constant leaf (cancellation/absorption/MBA, e.g. `(x & y) | (x & ~y)`),
/// - nested negation/inversion (`~(~x)`, `!(a && b)`, `x + (-y)`), or
/// - tree size/depth reaching the scan ceiling (so oversized trees still emit diagnostics).
fn is_worth_saturating(
    func: &MidFunc,
    root: ExprId,
    defs: &DefExprMap,
    cfg: &EgraphConfig,
) -> bool {
    let mut start_id = root;
    if let PureExpr::Value(v) = &func.exprs[start_id.index()]
        && let Some(&d) = defs.get(v)
    {
        start_id = d;
    }
    let is_root_op = matches!(
        &func.exprs[start_id.index()],
        PureExpr::Binary {
            op: BinaryOp::Add
                | BinaryOp::Sub
                | BinaryOp::Mul
                | BinaryOp::BitAnd
                | BinaryOp::BitOr
                | BinaryOp::BitXor
                | BinaryOp::Shl
                | BinaryOp::BoolAnd
                | BinaryOp::BoolOr
                | BinaryOp::BoolXor,
            bits,
            ..
        } if *bits <= 128
    ) || matches!(
        &func.exprs[start_id.index()],
        PureExpr::Unary {
            op: UnaryOp::BitNot | UnaryOp::Neg | UnaryOp::BoolNot,
            bits,
            ..
        } if *bits <= 128
    );
    if !is_root_op {
        return false;
    }

    const SCAN_CAP: usize = 64;
    let max_depth = cfg.inline_depth.min(SCAN_CAP);
    let mut stack: Vec<(ExprId, usize)> = Vec::with_capacity(16);
    stack.push((start_id, 0));
    let mut seen_leaves: Vec<u64> = Vec::with_capacity(16);
    let mut visited = 0usize;
    let mut op_nodes = 0usize;
    let mut has_arith = false;
    let mut has_add_sub = false;
    let mut has_neg = false;
    let mut has_bit_logic = false;
    let mut has_bool_logic = false;
    let mut has_bool_not = false;
    let mut has_eq_ne = false;
    let mut unary_inv_count = 0usize;
    let mut has_dup_leaf = false;

    while let Some((cur, d)) = stack.pop() {
        visited += 1;
        if visited > SCAN_CAP || d >= max_depth {
            return true;
        }
        let bits = func.expr_bits(cur).unwrap_or(0);
        if bits == 0 || bits > MAX_EGRAPH_BITS {
            continue;
        }
        match &func.exprs[cur.index()] {
            PureExpr::Const { .. } => {}
            PureExpr::Value(v) => {
                if let Some(&def) = defs.get(v)
                    && def != cur
                {
                    stack.push((def, d + 1));
                } else {
                    let key = u64::from(v.0);
                    if seen_leaves.contains(&key) {
                        has_dup_leaf = true;
                    } else if seen_leaves.len() < 32 {
                        seen_leaves.push(key);
                    }
                }
            }
            PureExpr::Unary { op, arg, .. }
                if matches!(op, UnaryOp::BitNot | UnaryOp::Neg | UnaryOp::BoolNot) =>
            {
                op_nodes += 1;
                unary_inv_count += 1;
                match op {
                    UnaryOp::Neg => {
                        has_arith = true;
                        has_neg = true;
                    }
                    UnaryOp::BitNot => has_bit_logic = true,
                    UnaryOp::BoolNot => has_bool_not = true,
                    _ => {}
                }
                stack.push((*arg, d + 1));
            }
            PureExpr::Binary { op, lhs, rhs, .. }
                if matches!(
                    op,
                    BinaryOp::Add
                        | BinaryOp::Sub
                        | BinaryOp::Mul
                        | BinaryOp::BitAnd
                        | BinaryOp::BitOr
                        | BinaryOp::BitXor
                        | BinaryOp::Shl
                        | BinaryOp::LShr
                        | BinaryOp::AShr
                        | BinaryOp::BoolAnd
                        | BinaryOp::BoolOr
                        | BinaryOp::BoolXor
                        | BinaryOp::Eq
                        | BinaryOp::Ne
                ) =>
            {
                op_nodes += 1;
                match op {
                    BinaryOp::Add | BinaryOp::Sub => {
                        has_arith = true;
                        has_add_sub = true;
                    }
                    BinaryOp::Mul => has_arith = true,
                    BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor => has_bit_logic = true,
                    BinaryOp::BoolAnd | BinaryOp::BoolOr | BinaryOp::BoolXor => {
                        has_bool_logic = true;
                    }
                    BinaryOp::Eq | BinaryOp::Ne => has_eq_ne = true,
                    _ => {}
                }
                stack.push((*lhs, d + 1));
                stack.push((*rhs, d + 1));
            }
            _ => {
                let key = (1u64 << 32) | cur.0 as u64;
                if seen_leaves.contains(&key) {
                    has_dup_leaf = true;
                } else if seen_leaves.len() < 32 {
                    seen_leaves.push(key);
                }
            }
        }
        if has_dup_leaf && op_nodes >= 2 && has_arith && has_bit_logic {
            return true;
        }
    }

    (has_dup_leaf && op_nodes >= MIN_SATURATE_OPS && (has_bit_logic || has_arith || has_bool_logic))
        || (has_arith && has_bit_logic && unary_inv_count >= 1)
        || (has_add_sub && has_neg)
        || (has_bool_not && has_eq_ne)
        || unary_inv_count >= MIN_SATURATE_OPS
}

#[cfg(all(feature = "egraph", not(target_arch = "wasm32")))]
#[path = "egraph_egg.rs"]
mod host_egg;

#[cfg(not(all(feature = "egraph", not(target_arch = "wasm32"))))]
mod fallback {
    use super::{DefExprMap, EgraphResult};
    use crate::ir::{BinaryOp, ExprId, MidFunc, PureExpr};

    pub fn simplify(func: &mut MidFunc, root: ExprId, defs: &DefExprMap) -> EgraphResult {
        let simba_res = crate::simba::simplify_expr_simba_with_defs(
            func,
            root,
            defs,
            &crate::simba::SimbaConfig::default(),
        );
        if simba_res.simplified {
            return EgraphResult {
                expr: simba_res.expr,
                simplified: true,
                budget_exhausted: false,
                before_cost: simba_res.before_cost,
                after_cost: simba_res.after_cost,
            };
        }
        if let Some(new_e) = match_mba_fallback(func, root, defs) {
            return EgraphResult {
                expr: new_e,
                simplified: true,
                budget_exhausted: false,
                before_cost: 5,
                after_cost: 3,
            };
        }
        EgraphResult {
            expr: root,
            simplified: false,
            budget_exhausted: false,
            before_cost: 1,
            after_cost: 1,
        }
    }

    fn unwrap(func: &MidFunc, id: ExprId, defs: &DefExprMap) -> ExprId {
        if let PureExpr::Value(v) = func.exprs[id.index()]
            && let Some(&d) = defs.get(&v)
        {
            return d;
        }
        id
    }

    fn match_mba_fallback(func: &mut MidFunc, root: ExprId, defs: &DefExprMap) -> Option<ExprId> {
        let u = unwrap(func, root, defs);
        let PureExpr::Binary { op, bits, lhs, rhs } = func.exprs[u.index()] else {
            return None;
        };
        let lu = unwrap(func, lhs, defs);
        let ru = unwrap(func, rhs, defs);
        let (
            PureExpr::Binary {
                op: lop,
                lhs: lx,
                rhs: ly,
                ..
            },
            PureExpr::Binary {
                op: rop,
                lhs: rx,
                rhs: ry,
                ..
            },
        ) = (
            func.exprs[lu.index()].clone(),
            func.exprs[ru.index()].clone(),
        )
        else {
            return None;
        };
        let same_pair = (func.exprs[lx.index()] == func.exprs[rx.index()]
            && func.exprs[ly.index()] == func.exprs[ry.index()])
            || (func.exprs[lx.index()] == func.exprs[ry.index()]
                && func.exprs[ly.index()] == func.exprs[rx.index()]);
        if !same_pair {
            return None;
        }
        let out_op = match (op, lop, rop) {
            (BinaryOp::Sub, BinaryOp::BitOr, BinaryOp::BitAnd) => BinaryOp::BitXor,
            (BinaryOp::Add, BinaryOp::BitOr, BinaryOp::BitAnd)
            | (BinaryOp::Add, BinaryOp::BitAnd, BinaryOp::BitOr) => BinaryOp::Add,
            (BinaryOp::Add, BinaryOp::BitXor, BinaryOp::BitAnd)
            | (BinaryOp::Add, BinaryOp::BitAnd, BinaryOp::BitXor) => BinaryOp::BitOr,
            _ => return None,
        };
        Some(func.alloc_expr(PureExpr::Binary {
            op: out_op,
            bits,
            lhs: lx,
            rhs: ly,
        }))
    }
}
