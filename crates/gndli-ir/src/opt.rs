//! Fixpoint Mid-IR optimization driver: copy/constant propagation, known-bits, DCE, CSE,
//! constant branch folding, and flag/compiler-idiom simplification.

use gndli_core::{BlockId, FastMap, new_fast_map, new_fast_set};
use serde::{Deserialize, Serialize};

use crate::cff::CffConfig;
use crate::dom::{DomTree, prune_unreachable};
use crate::egraph::EgraphConfig;
use crate::error::IrError;
use crate::ir::{
    CallTarget, EffectOp, ExprId, IrDiagnosticKind, MidFunc, PureExpr, Terminator, ValueId,
    mask_u128,
};
use crate::opt_rules::{DefExprMap, simplify_expr_once};

/// Configuration governing [`crate::build_mid_func`] and [`optimize_func`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OptConfig {
    /// Maximum fixpoint iterations in [`optimize_func`] (default `8`).
    pub max_iters: usize,
    /// Enable stack-pointer affine tracking and slot promotion.
    pub enable_stack_promo: bool,
    /// Enable bounded e-graph expression simplification.
    pub enable_egraph: bool,
    /// E-graph resource limits.
    pub egraph: EgraphConfig,
    /// Enable constraint-based lattice type inference.
    pub enable_types: bool,
    /// Enable `HighVar` coalescing and `Implied`/`Explicit` marking.
    pub enable_merge: bool,
    /// Enable ISA-neutral CFF unflattening.
    pub enable_cff: bool,
    /// CFF unflattening configuration.
    pub cff: CffConfig,
    /// Enable dominator-scoped pure CSE.
    pub enable_cse: bool,
    /// Enable dead-value, dead-phi, and dead-effect elimination.
    pub enable_dce: bool,
    /// Run [`MidFunc::verify`] at the end of [`crate::build_mid_func`].
    pub verify_after_build: bool,
}

impl Default for OptConfig {
    fn default() -> Self {
        Self {
            max_iters: 8,
            enable_stack_promo: true,
            enable_egraph: true,
            egraph: EgraphConfig::default(),
            enable_types: true,
            enable_merge: true,
            enable_cff: true,
            cff: CffConfig::default(),
            enable_cse: true,
            enable_dce: true,
            verify_after_build: true,
        }
    }
}

/// Summary statistics returned by [`optimize_func`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OptStats {
    /// Fixpoint iterations executed.
    pub iterations: usize,
    /// Expressions simplified or constant-folded.
    pub exprs_simplified: usize,
    /// Trivial or copy values substituted.
    pub copies_propagated: usize,
    /// Dead effects or phis eliminated.
    pub dead_removed: usize,
    /// Branches or switches folded to a constant target.
    pub branches_folded: usize,
    /// Unreachable blocks pruned.
    pub blocks_pruned: usize,
    /// Common subexpressions reused via CSE.
    pub cse_hits: usize,
}

pub use crate::opt_analysis::{
    KnownBits, collect_expr_vals, compute_known_bits, eliminate_dead_code,
};
use crate::opt_analysis::{
    collect_expr_vals_into, compute_known_bits_with_dom, run_dom_cse_with_dom,
};

/// Run the fixpoint optimization pipeline on `func`.
pub fn optimize_func(func: &mut MidFunc, config: &OptConfig) -> Result<OptStats, IrError> {
    let mut stats = OptStats::default();
    let max_iters = config.max_iters.max(1);
    let mut ran_egraph = false;

    let mut dom = DomTree::compute(func);

    for iter in 0..max_iters {
        stats.iterations = iter + 1;
        let mut changed = false;

        // 1. Copy & constant propagation (including trivial phis and single-bit known-bits).
        let (copies, simpl_a) = propagate_copies_and_consts(func, &dom);
        if copies > 0 || simpl_a > 0 {
            stats.copies_propagated += copies;
            stats.exprs_simplified += simpl_a;
            changed = true;
        }

        // 2. Algebraic, flag-idiom, rotate, bswap, and magic-division simplification.
        let simpl_b = simplify_all_exprs(func, &dom);
        if simpl_b > 0 {
            stats.exprs_simplified += simpl_b;
            changed = true;
        }

        // 3. Optional bounded linear-MBA (SiMBA) and e-graph passes (run once after earlier
        //    rules stall, so trivial identities are already folded and MBA expressions do not
        //    re-trigger saturation).
        if config.enable_egraph && !changed && !ran_egraph {
            ran_egraph = true;
            let simba_hits =
                crate::simba::run_simba_pass(func, &crate::simba::SimbaConfig::default());
            if simba_hits > 0 {
                stats.exprs_simplified += simba_hits;
                changed = true;
            }
            let eg_hits = crate::egraph::run_egraph_pass(func, &config.egraph);
            if eg_hits > 0 {
                stats.exprs_simplified += eg_hits;
                changed = true;
            }
        }

        // 4. Dominator-scoped CSE over pure expressions.
        if config.enable_cse {
            let cse = run_dom_cse_with_dom(func, &dom);
            if cse > 0 {
                stats.cse_hits += cse;
                changed = true;
            }
        }

        // 5. Constant branch folding and unreachable block pruning.
        let (folded, pruned) = fold_branches_and_prune(func);
        if folded > 0 || pruned > 0 {
            stats.branches_folded += folded;
            stats.blocks_pruned += pruned;
            dom = DomTree::compute(func);
            changed = true;
        }

        // 6. Dead value, dead phi, and dead effect elimination.
        if config.enable_dce {
            let dead = eliminate_dead_code(func);
            if dead > 0 {
                stats.dead_removed += dead;
                changed = true;
            }
        }

        if !changed {
            break;
        }
        if iter + 1 == max_iters {
            func.push_diag(
                IrDiagnosticKind::PassLimitReached,
                Some(func.entry_addr),
                format!("optimizer reached max_iters={max_iters}"),
            );
        }
    }

    Ok(stats)
}

#[derive(Clone, Copy)]
enum Replacement {
    Val(ValueId),
    Const(u16, u128),
}

fn propagate_copies_and_consts(func: &mut MidFunc, dom: &DomTree) -> (usize, usize) {
    let mut repl: FastMap<ValueId, Replacement> = new_fast_map();
    let mut trivial_phis: Vec<(BlockId, usize)> = Vec::new();

    for &bb in &dom.rpo {
        let block = &func.blocks[&bb];
        for (p_idx, phi) in block.phis.iter().enumerate() {
            if phi.incoming.is_empty() {
                continue;
            }
            // Trivial phi: all non-self incoming values are identical.
            let mut unique: Option<ValueId> = None;
            let mut is_trivial = true;
            for &(_, iv) in &phi.incoming {
                let resolved = resolve_val_repl(iv, &repl);
                if resolved == Some(phi.dst) {
                    continue;
                }
                match (unique, resolved) {
                    (_, None) => {
                        is_trivial = false;
                        break;
                    }
                    (None, Some(v)) => unique = Some(v),
                    (Some(u), Some(v)) if u == v => {}
                    _ => {
                        is_trivial = false;
                        break;
                    }
                }
            }
            if is_trivial && let Some(u) = unique {
                if let Some(&r) = repl.get(&u) {
                    repl.insert(phi.dst, r);
                } else {
                    repl.insert(phi.dst, Replacement::Val(u));
                }
                trivial_phis.push((bb, p_idx));
            }
        }
        for &eid in &block.effects {
            if let EffectOp::Assign { dst, expr } = func.effects[eid.index()] {
                match func.exprs[expr.index()] {
                    PureExpr::Const { bits, value } if bits <= 128 => {
                        repl.insert(dst, Replacement::Const(bits, mask_u128(value, bits)));
                    }
                    PureExpr::Value(src) if src != dst => {
                        if let Some(&r) = repl.get(&src) {
                            repl.insert(dst, r);
                        } else {
                            repl.insert(dst, Replacement::Val(src));
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // Also incorporate fully-known constants from known-bits.
    let kb_vals = compute_known_bits_with_dom(func, dom);
    for (idx, kb_opt) in kb_vals.into_iter().enumerate() {
        let Some(kb) = kb_opt else {
            continue;
        };
        let vid = ValueId(idx as u32);
        if !repl.contains_key(&vid)
            && !matches!(
                func.values[idx].origin,
                crate::ir::ValueOrigin::Param(_) | crate::ir::ValueOrigin::LiveIn(_)
            )
            && let Some(c) = kb.as_const()
        {
            repl.insert(vid, Replacement::Const(kb.bits, c));
        }
    }

    if repl.is_empty() && trivial_phis.is_empty() {
        return (0, 0);
    }

    // Apply replacements to all expressions and phi incoming operands.
    let mut changes = 0usize;
    let mut expr_cache: FastMap<ExprId, ExprId> = new_fast_map();
    let mut work: Vec<(ExprId, bool)> = Vec::new();
    for &bb in &dom.rpo {
        let phi_len = func.blocks[&bb].phis.len();
        for i in 0..phi_len {
            let inc_len = func.blocks[&bb].phis[i].incoming.len();
            for j in 0..inc_len {
                let iv = func.blocks[&bb].phis[i].incoming[j].1;
                if let Some(Replacement::Val(nv)) = repl.get(&iv).copied()
                    && nv != iv
                {
                    if let Some(b) = func.blocks.get_mut(&bb) {
                        b.phis[i].incoming[j].1 = nv;
                    }
                    changes += 1;
                }
            }
        }

        let eff_len = func.blocks[&bb].effects.len();
        for i in 0..eff_len {
            let eid = func.blocks[&bb].effects[i];
            let mut eff = func.effects[eid.index()].clone();
            if rewrite_effect_exprs(func, &mut eff, &repl, &mut expr_cache, &mut work) {
                func.effects[eid.index()] = eff;
                changes += 1;
            }
        }

        let mut term = func.blocks[&bb].term.clone();
        if rewrite_term_exprs(func, &mut term, &repl, &mut expr_cache, &mut work) {
            if let Some(b) = func.blocks.get_mut(&bb) {
                b.term = term;
            }
            changes += 1;
        }
    }

    // Update func.returns for propagated copy values.
    for r in &mut func.returns {
        if let Some(Replacement::Val(nv)) = repl.get(r).copied()
            && nv != *r
        {
            *r = nv;
            changes += 1;
        }
    }

    // Remove trivial phis whose dst is no longer referenced in any phi incoming / return.
    let mut used_vals = vec![false; func.values.len()];
    let mut stack = Vec::new();
    let mut seen_exprs = new_fast_set();
    for block in func.blocks.values() {
        for phi in &block.phis {
            for &(_, iv) in &phi.incoming {
                used_vals[iv.index()] = true;
            }
        }
        for &eid in &block.effects {
            func.effects[eid.index()].for_each_expr(|e| {
                collect_expr_vals_into(func, e, &mut stack, &mut seen_exprs, |v| {
                    used_vals[v.index()] = true;
                });
            });
        }
        block.term.for_each_expr(|e| {
            collect_expr_vals_into(func, e, &mut stack, &mut seen_exprs, |v| {
                used_vals[v.index()] = true;
            });
        });
    }
    for &r in &func.returns {
        used_vals[r.index()] = true;
    }
    for block in func.blocks.values_mut() {
        let before = block.phis.len();
        block.phis.retain(|p| used_vals[p.dst.index()]);
        changes += before - block.phis.len();
    }

    (changes, 0)
}

fn resolve_val_repl(v: ValueId, repl: &FastMap<ValueId, Replacement>) -> Option<ValueId> {
    let mut cur = v;
    for _ in 0..8 {
        match repl.get(&cur) {
            Some(Replacement::Val(next)) => cur = *next,
            Some(Replacement::Const(_, _)) => return None,
            None => return Some(cur),
        }
    }
    Some(cur)
}

fn rewrite_expr_with_repl(
    func: &mut MidFunc,
    root: ExprId,
    repl: &FastMap<ValueId, Replacement>,
    cache: &mut FastMap<ExprId, ExprId>,
    work: &mut Vec<(ExprId, bool)>,
) -> ExprId {
    if let Some(&cached) = cache.get(&root) {
        return cached;
    }
    work.clear();
    work.push((root, false));
    while let Some((id, ready)) = work.pop() {
        if cache.contains_key(&id) {
            continue;
        }
        if !ready {
            work.push((id, true));
            let base = work.len();
            func.exprs[id.index()].for_each_child(|c| {
                if !cache.contains_key(&c) {
                    work.push((c, false));
                }
            });
            work[base..].reverse();
            continue;
        }
        let expr = func.exprs[id.index()].clone();
        let new_id = match expr {
            PureExpr::Value(v) => match repl.get(&v).copied() {
                Some(Replacement::Val(nv)) => func.value_expr(nv),
                Some(Replacement::Const(bits, val)) => func.const_expr(bits, val),
                None => id,
            },
            PureExpr::Unary { op, bits, arg } => {
                let na = cache[&arg];
                if na == arg {
                    id
                } else {
                    func.alloc_expr(PureExpr::Unary { op, bits, arg: na })
                }
            }
            PureExpr::Binary { op, bits, lhs, rhs } => {
                let nl = cache[&lhs];
                let nr = cache[&rhs];
                if nl == lhs && nr == rhs {
                    id
                } else {
                    func.alloc_expr(PureExpr::Binary {
                        op,
                        bits,
                        lhs: nl,
                        rhs: nr,
                    })
                }
            }
            PureExpr::Select {
                bits,
                cond,
                then_val,
                else_val,
            } => {
                let nc = cache[&cond];
                let nt = cache[&then_val];
                let ne = cache[&else_val];
                if nc == cond && nt == then_val && ne == else_val {
                    id
                } else {
                    func.alloc_expr(PureExpr::Select {
                        bits,
                        cond: nc,
                        then_val: nt,
                        else_val: ne,
                    })
                }
            }
            PureExpr::Extract { low_bit, bits, src } => {
                let ns = cache[&src];
                if ns == src {
                    id
                } else {
                    func.alloc_expr(PureExpr::Extract {
                        low_bit,
                        bits,
                        src: ns,
                    })
                }
            }
            PureExpr::Insert {
                low_bit,
                bits,
                dst,
                src,
            } => {
                let nd = cache[&dst];
                let ns = cache[&src];
                if nd == dst && ns == src {
                    id
                } else {
                    func.alloc_expr(PureExpr::Insert {
                        low_bit,
                        bits,
                        dst: nd,
                        src: ns,
                    })
                }
            }
            PureExpr::Concat { bits, hi, lo } => {
                let nh = cache[&hi];
                let nl = cache[&lo];
                if nh == hi && nl == lo {
                    id
                } else {
                    func.alloc_expr(PureExpr::Concat {
                        bits,
                        hi: nh,
                        lo: nl,
                    })
                }
            }
            PureExpr::Cast { bits, kind, src } => {
                let ns = cache[&src];
                if ns == src {
                    id
                } else {
                    func.alloc_expr(PureExpr::Cast {
                        bits,
                        kind,
                        src: ns,
                    })
                }
            }
            PureExpr::PtrAdd {
                bits,
                base,
                index,
                stride,
            } => {
                let nb = cache[&base];
                let ni = cache[&index];
                if nb == base && ni == index {
                    id
                } else {
                    func.alloc_expr(PureExpr::PtrAdd {
                        bits,
                        base: nb,
                        index: ni,
                        stride,
                    })
                }
            }
            PureExpr::PtrSub { bits, base, offset } => {
                let nb = cache[&base];
                if nb == base {
                    id
                } else {
                    func.alloc_expr(PureExpr::PtrSub {
                        bits,
                        base: nb,
                        offset,
                    })
                }
            }
            PureExpr::FieldAccess {
                bits,
                base,
                struct_ty,
                field_offset,
                field_name,
            } => {
                let nb = cache[&base];
                if nb == base {
                    id
                } else {
                    func.alloc_expr(PureExpr::FieldAccess {
                        bits,
                        base: nb,
                        struct_ty,
                        field_offset,
                        field_name,
                    })
                }
            }
            _ => id,
        };
        cache.insert(id, new_id);
    }
    cache[&root]
}

fn rewrite_effect_exprs(
    func: &mut MidFunc,
    eff: &mut EffectOp,
    repl: &FastMap<ValueId, Replacement>,
    cache: &mut FastMap<ExprId, ExprId>,
    work: &mut Vec<(ExprId, bool)>,
) -> bool {
    let mut changed = false;
    let mut upd = |e: &mut ExprId| {
        let ne = rewrite_expr_with_repl(func, *e, repl, cache, work);
        if ne != *e {
            *e = ne;
            changed = true;
        }
    };
    match eff {
        EffectOp::Assign { expr, .. } => upd(expr),
        EffectOp::Load { addr, .. } => upd(addr),
        EffectOp::Store { addr, val, .. } => {
            upd(addr);
            upd(val);
        }
        EffectOp::Call { target, args, .. } => {
            if let CallTarget::Indirect(e) = target {
                upd(e);
            }
            for a in args {
                upd(a);
            }
        }
        EffectOp::CallOther { args, .. } => {
            for a in args {
                upd(a);
            }
        }
        EffectOp::StoreSlot { val, .. } => upd(val),
        EffectOp::LoadSlot { .. } | EffectOp::Nop => {}
    }
    changed
}

fn rewrite_term_exprs(
    func: &mut MidFunc,
    term: &mut Terminator,
    repl: &FastMap<ValueId, Replacement>,
    cache: &mut FastMap<ExprId, ExprId>,
    work: &mut Vec<(ExprId, bool)>,
) -> bool {
    let mut changed = false;
    let mut upd = |e: &mut ExprId| {
        let ne = rewrite_expr_with_repl(func, *e, repl, cache, work);
        if ne != *e {
            *e = ne;
            changed = true;
        }
    };
    match term {
        Terminator::Return(vals) => {
            for v in vals {
                upd(v);
            }
        }
        Terminator::Branch { cond, .. } => upd(cond),
        Terminator::Switch { val, .. } => upd(val),
        Terminator::Indirect(t) => upd(t),
        Terminator::Jump(_) | Terminator::Trap(_) => {}
    }
    changed
}

/// Build the map of single-def `Assign` values to their RHS expressions across all blocks.
#[must_use]
pub fn build_def_expr_map(func: &MidFunc) -> DefExprMap {
    let mut defs = DefExprMap::new();
    for block in func.blocks.values() {
        for &eid in &block.effects {
            if let EffectOp::Assign { dst, expr } = func.effects[eid.index()] {
                defs.insert(dst, expr);
            }
        }
    }
    defs
}

fn simplify_all_exprs(func: &mut MidFunc, dom: &DomTree) -> usize {
    let defs = build_def_expr_map(func);
    let mut hits = 0usize;
    let mut cache: FastMap<ExprId, ExprId> = new_fast_map();
    let mut work: Vec<(ExprId, bool)> = Vec::new();

    for &bb in &dom.rpo {
        let eff_len = func.blocks[&bb].effects.len();
        for i in 0..eff_len {
            let eid = func.blocks[&bb].effects[i];
            let mut eff = func.effects[eid.index()].clone();
            let mut changed = false;
            let mut upd = |e: &mut ExprId| {
                let ne = simplify_tree(func, *e, &defs, &mut cache, &mut work, &mut hits);
                if ne != *e {
                    *e = ne;
                    changed = true;
                }
            };
            match &mut eff {
                EffectOp::Assign { expr, .. } => upd(expr),
                EffectOp::Load { addr, .. } => upd(addr),
                EffectOp::Store { addr, val, .. } => {
                    upd(addr);
                    upd(val);
                }
                EffectOp::Call { target, args, .. } => {
                    if let CallTarget::Indirect(e) = target {
                        upd(e);
                    }
                    for a in args {
                        upd(a);
                    }
                }
                EffectOp::CallOther { args, .. } => {
                    for a in args {
                        upd(a);
                    }
                }
                EffectOp::StoreSlot { val, .. } => upd(val),
                EffectOp::LoadSlot { .. } | EffectOp::Nop => {}
            }
            if changed {
                func.effects[eid.index()] = eff;
            }
        }
        let mut term = func.blocks[&bb].term.clone();
        let mut changed = false;
        let mut upd = |e: &mut ExprId| {
            let ne = simplify_tree(func, *e, &defs, &mut cache, &mut work, &mut hits);
            if ne != *e {
                *e = ne;
                changed = true;
            }
        };
        match &mut term {
            Terminator::Return(vals) => {
                for v in vals {
                    upd(v);
                }
            }
            Terminator::Branch { cond, .. } => upd(cond),
            Terminator::Switch { val, .. } => upd(val),
            Terminator::Indirect(t) => upd(t),
            Terminator::Jump(_) | Terminator::Trap(_) => {}
        }
        if changed && let Some(b) = func.blocks.get_mut(&bb) {
            b.term = term;
        }
    }
    hits
}

fn simplify_tree(
    func: &mut MidFunc,
    root: ExprId,
    defs: &DefExprMap,
    cache: &mut FastMap<ExprId, ExprId>,
    work: &mut Vec<(ExprId, bool)>,
    hits: &mut usize,
) -> ExprId {
    if let Some(&c) = cache.get(&root) {
        return c;
    }
    work.clear();
    work.push((root, false));
    while let Some((id, ready)) = work.pop() {
        if cache.contains_key(&id) {
            continue;
        }
        if !ready {
            work.push((id, true));
            let base = work.len();
            func.exprs[id.index()].for_each_child(|c| {
                if !cache.contains_key(&c) {
                    work.push((c, false));
                }
            });
            work[base..].reverse();
            continue;
        }
        let rebuilt = rebuild_with_children(func, id, cache);
        let mut cur = rebuilt;
        for _ in 0..4 {
            if let Some(next) = simplify_expr_once(func, cur, defs)
                && next != cur
            {
                *hits += 1;
                cur = next;
                continue;
            }
            break;
        }
        cache.insert(id, cur);
    }
    cache[&root]
}

fn rebuild_with_children(
    func: &mut MidFunc,
    id: ExprId,
    cache: &FastMap<ExprId, ExprId>,
) -> ExprId {
    let expr = func.exprs[id.index()].clone();
    match expr {
        PureExpr::Unary { op, bits, arg } => {
            let na = cache[&arg];
            if na == arg {
                id
            } else {
                func.alloc_expr(PureExpr::Unary { op, bits, arg: na })
            }
        }
        PureExpr::Binary { op, bits, lhs, rhs } => {
            let nl = cache[&lhs];
            let nr = cache[&rhs];
            if nl == lhs && nr == rhs {
                id
            } else {
                func.alloc_expr(PureExpr::Binary {
                    op,
                    bits,
                    lhs: nl,
                    rhs: nr,
                })
            }
        }
        PureExpr::Select {
            bits,
            cond,
            then_val,
            else_val,
        } => {
            let nc = cache[&cond];
            let nt = cache[&then_val];
            let ne = cache[&else_val];
            if nc == cond && nt == then_val && ne == else_val {
                id
            } else {
                func.alloc_expr(PureExpr::Select {
                    bits,
                    cond: nc,
                    then_val: nt,
                    else_val: ne,
                })
            }
        }
        PureExpr::Extract { low_bit, bits, src } => {
            let ns = cache[&src];
            if ns == src {
                id
            } else {
                func.alloc_expr(PureExpr::Extract {
                    low_bit,
                    bits,
                    src: ns,
                })
            }
        }
        PureExpr::Insert {
            low_bit,
            bits,
            dst,
            src,
        } => {
            let nd = cache[&dst];
            let ns = cache[&src];
            if nd == dst && ns == src {
                id
            } else {
                func.alloc_expr(PureExpr::Insert {
                    low_bit,
                    bits,
                    dst: nd,
                    src: ns,
                })
            }
        }
        PureExpr::Concat { bits, hi, lo } => {
            let nh = cache[&hi];
            let nl = cache[&lo];
            if nh == hi && nl == lo {
                id
            } else {
                func.alloc_expr(PureExpr::Concat {
                    bits,
                    hi: nh,
                    lo: nl,
                })
            }
        }
        PureExpr::Cast { bits, kind, src } => {
            let ns = cache[&src];
            if ns == src {
                id
            } else {
                func.alloc_expr(PureExpr::Cast {
                    bits,
                    kind,
                    src: ns,
                })
            }
        }
        PureExpr::PtrAdd {
            bits,
            base,
            index,
            stride,
        } => {
            let nb = cache[&base];
            let ni = cache[&index];
            if nb == base && ni == index {
                id
            } else {
                func.alloc_expr(PureExpr::PtrAdd {
                    bits,
                    base: nb,
                    index: ni,
                    stride,
                })
            }
        }
        PureExpr::PtrSub { bits, base, offset } => {
            let nb = cache[&base];
            if nb == base {
                id
            } else {
                func.alloc_expr(PureExpr::PtrSub {
                    bits,
                    base: nb,
                    offset,
                })
            }
        }
        PureExpr::FieldAccess {
            bits,
            base,
            struct_ty,
            field_offset,
            field_name,
        } => {
            let nb = cache[&base];
            if nb == base {
                id
            } else {
                func.alloc_expr(PureExpr::FieldAccess {
                    bits,
                    base: nb,
                    struct_ty,
                    field_offset,
                    field_name,
                })
            }
        }
        _ => id,
    }
}

fn fold_branches_and_prune(func: &mut MidFunc) -> (usize, usize) {
    let mut folded = 0usize;
    let mut removed_edges: Vec<(BlockId, BlockId)> = Vec::new();
    let bbs: Vec<BlockId> = func.blocks.keys().copied().collect();

    for bb in bbs {
        let old_term = func.blocks[&bb].term.clone();
        let new_term = match old_term {
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                if then_bb == else_bb {
                    folded += 1;
                    Some(Terminator::Jump(then_bb))
                } else if let PureExpr::Const { bits, value } = func.exprs[cond.index()]
                    && bits <= 128
                {
                    let taken = mask_u128(value, bits) != 0;
                    let (keep, drop_bb) = if taken {
                        (then_bb, else_bb)
                    } else {
                        (else_bb, then_bb)
                    };
                    removed_edges.push((bb, drop_bb));
                    folded += 1;
                    Some(Terminator::Jump(keep))
                } else {
                    None
                }
            }
            Terminator::Switch {
                val,
                ref cases,
                default,
            } => {
                if let PureExpr::Const { bits, value } = func.exprs[val.index()]
                    && bits <= 128
                {
                    let k = mask_u128(value, bits);
                    let keep = cases.get(&k).copied().unwrap_or(default);
                    let old_succs = old_term.successors();
                    for s in old_succs {
                        if s != keep {
                            removed_edges.push((bb, s));
                        }
                    }
                    folded += 1;
                    Some(Terminator::Jump(keep))
                } else if cases.is_empty() {
                    folded += 1;
                    Some(Terminator::Jump(default))
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(nt) = new_term
            && let Some(b) = func.blocks.get_mut(&bb)
        {
            b.term = nt;
        }
    }

    // Strip phi incoming operands for folded-away edges.
    for (pred, succ) in removed_edges {
        if let Some(sb) = func.blocks.get_mut(&succ) {
            for phi in &mut sb.phis {
                phi.incoming.retain(|(p, _)| *p != pred);
            }
            if let Some((_, ref mut inc)) = sb.mem_phi {
                inc.retain(|(p, _)| *p != pred);
            }
        }
    }

    let pruned = prune_unreachable(func);
    (folded, pruned)
}
