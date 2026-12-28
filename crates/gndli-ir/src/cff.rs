//! ISA-neutral Super-CFG control-flow flattening (CFF) unflattening helper.
//!
//! Operates strictly on [`MidFunc`] (zero hardcoded opcodes, widths, or registers):
//! 1. **Telemetry gate:** measures `Indirect` terminator/call ratio and checks for a dispatcher
//!    loop shape (`Switch` or cascaded `Branch` on a state `PhiNode` with `>= min_cases` arms).
//! 2. **Dispatcher detection:** identifies natural loops whose header dispatches on a state
//!    `PhiNode` mapped to constant case keys.
//! 3. **Backward state-constant slicing:** traces each incoming edge of the state `PhiNode` back
//!    to a constant `k` (or `Select(cond, k1, k2)`) and resolves the direct successor block(s).
//! 4. **Safe edge rewiring & SSA repair:** applies rewrites on a candidate clone, prunes
//!    unreachable dispatcher blocks, reconstructs SSA + `MemorySSA`, and commits ONLY if
//!    [`MidFunc::verify`] succeeds cleanly.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::BlockId;
use serde::{Deserialize, Serialize};

use crate::dom::{DomTree, prune_unreachable};
use crate::error::IrError;
use crate::ir::{
    BinaryOp, CallTarget, CastKind, EffectOp, ExprId, IrDiagnosticKind, MidFunc, PureExpr,
    Terminator, ValueId, bit_mask, mask_u128, sext_u128,
};
use crate::opt::build_def_expr_map;
use crate::ssa;

/// Configuration for [`unflatten_cff`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CffConfig {
    /// Minimum indirect-branch ratio in basis points (`0..=10_000`) to trigger the indirect gate
    /// (default `1500` = 15%).
    pub min_indirect_bps: u32,
    /// Minimum constant state-dispatch arms required to recognize a `Switch`/cascaded dispatcher
    /// (default `3`).
    pub min_cases: usize,
    /// Maximum dispatcher loops rewired per function (default `4`).
    pub max_dispatchers: usize,
    /// Bypass the indirect-ratio gate (still requires a valid dispatcher shape).
    pub force: bool,
}

impl Default for CffConfig {
    fn default() -> Self {
        Self {
            min_indirect_bps: 1500,
            min_cases: 3,
            max_dispatchers: 4,
            force: false,
        }
    }
}

/// Telemetry & outcome returned by [`unflatten_cff`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CffResult {
    /// Ratio of indirect control-flow sites to total blocks in basis points (`0..=10_000`).
    pub indirect_bps: u32,
    /// Number of dispatcher loops detected and unflattened.
    pub dispatchers_unflattened: usize,
    /// Number of CFG edges rewired around dispatchers.
    pub edges_rewired: usize,
    /// Number of dead dispatcher/trampoline blocks pruned.
    pub blocks_pruned: usize,
}

const SLICE_STATE_MAX_DEPTH: usize = 6;
const MAX_STATE_BITS: u16 = 128;

#[derive(Clone, Copy)]
struct KnownState {
    phi_val: ValueId,
    value: u128,
}

#[derive(Clone, Debug)]
struct Dispatcher {
    header: BlockId,
    state_phi_dst: ValueId,
    state_phi_incoming: Vec<(BlockId, ValueId)>,
    dispatch_blocks: BTreeSet<BlockId>,
    state_map: BTreeMap<u128, BlockId>,
    fallback_ranges: Vec<(u128, u128, BlockId)>,
    default_bb: BlockId,
    resolve_mask: u128,
    pred_states: BTreeMap<BlockId, u128>,
}

impl Dispatcher {
    fn resolve(&self, k: u128) -> BlockId {
        let key = k & self.resolve_mask;
        if let Some(&bb) = self.state_map.get(&key) {
            return bb;
        }
        for &(lo, hi, bb) in &self.fallback_ranges {
            if key >= lo && key <= hi {
                return bb;
            }
        }
        self.default_bb
    }
}

#[derive(Clone, Copy, Debug)]
enum NextState {
    Const(u128),
    Select(ExprId, u128, u128),
}

/// Compute indirect control-flow telemetry in basis points (`0..=10_000`).
#[must_use]
pub fn compute_indirect_bps(func: &MidFunc) -> u32 {
    let total = func.blocks.len();
    if total == 0 {
        return 0;
    }
    let mut indirect = 0usize;
    for block in func.blocks.values() {
        if matches!(block.term, Terminator::Indirect(_)) {
            indirect += 1;
        }
        for &eid in &block.effects {
            if matches!(
                func.effects[eid.index()],
                EffectOp::Call {
                    target: CallTarget::Indirect(_),
                    ..
                }
            ) {
                indirect += 1;
            }
        }
    }
    ((indirect.saturating_mul(10_000)) / total).min(10_000) as u32
}

/// Detect and unflatten CFF dispatcher loops inside `func`, preserving [`MidFunc::verify`].
pub fn unflatten_cff(func: &mut MidFunc, cfg: &CffConfig) -> Result<CffResult, IrError> {
    let indirect_bps = compute_indirect_bps(func);
    let mut result = CffResult {
        indirect_bps,
        ..CffResult::default()
    };
    if cfg.max_dispatchers == 0 || func.blocks.len() < cfg.min_cases + 1 {
        return Ok(result);
    }

    let mut rejected_headers: BTreeSet<BlockId> = BTreeSet::new();
    while result.dispatchers_unflattened < cfg.max_dispatchers {
        let Some(disp) = find_dispatcher(func, cfg, &rejected_headers) else {
            break;
        };
        // Fast telemetry gate: proceed if forced, high indirect ratio, OR strong switch/cascaded
        // dispatcher with at least `min_cases` arms.
        let gate_ok = cfg.force
            || indirect_bps >= cfg.min_indirect_bps
            || disp.state_map.len() >= cfg.min_cases;
        if !gate_ok {
            let _ins = rejected_headers.insert(disp.header);
            continue;
        }

        let defs = build_def_expr_map(func);
        let mut rewrites: BTreeMap<BlockId, Terminator> = BTreeMap::new();
        for &(pred, in_val) in &disp.state_phi_incoming {
            if disp.dispatch_blocks.contains(&pred) || rewrites.contains_key(&pred) {
                continue;
            }
            let Some(pred_blk) = func.blocks.get(&pred) else {
                continue;
            };
            let known = disp.pred_states.get(&pred).map(|&value| KnownState {
                phi_val: disp.state_phi_dst,
                value,
            });
            let Some(ns) = slice_state_value(func, in_val, &defs, known, SLICE_STATE_MAX_DEPTH)
            else {
                continue;
            };
            if let Some(new_term) = rewrite_pred_term(&pred_blk.term, &disp, ns) {
                let _prev = rewrites.insert(pred, new_term);
            }
        }

        if rewrites.is_empty() {
            let _ins = rejected_headers.insert(disp.header);
            continue;
        }

        // Apply on a cloned candidate and verify SSA/dominance before committing.
        let mut candidate = func.clone();
        // Demote phi equivalence classes to raw variables BEFORE rewriting CFG edges so
        // `ssa::construct_ssa` places fresh valid phis at the new merge points.
        let rewrote_n = rewrites.len();
        for (pred, new_term) in rewrites {
            if let Some(b) = candidate.blocks.get_mut(&pred) {
                b.term = new_term;
            }
        }
        let before_blocks = candidate.blocks.len();
        demote_phis_for_reconstruction(&mut candidate);
        let _pruned_raw = prune_unreachable(&mut candidate);
        if ssa::construct_ssa(&mut candidate).is_err() || candidate.verify().is_err() {
            let _ins = rejected_headers.insert(disp.header);
            continue;
        }
        let pruned = before_blocks.saturating_sub(candidate.blocks.len());
        candidate.push_diag(
            IrDiagnosticKind::CffUnflattened,
            Some(candidate.entry_addr),
            format!(
                "unflattened CFF dispatcher at block {} ({rewrote_n} edges rewired, {pruned} blocks pruned)",
                disp.header
            ),
        );
        *func = candidate;
        result.dispatchers_unflattened += 1;
        result.edges_rewired += rewrote_n;
        result.blocks_pruned += pruned;
    }

    Ok(result)
}

fn rewrite_pred_term(term: &Terminator, disp: &Dispatcher, ns: NextState) -> Option<Terminator> {
    let valid = |t: BlockId| t != disp.header && !disp.dispatch_blocks.contains(&t);
    let only_header = matches!(term, Terminator::Jump(t) if *t == disp.header)
        || matches!(term, Terminator::Branch { then_bb, else_bb, .. } if *then_bb == disp.header && *else_bb == disp.header);
    if only_header {
        return match ns {
            NextState::Const(k) => {
                let dst = disp.resolve(k);
                valid(dst).then_some(Terminator::Jump(dst))
            }
            NextState::Select(cond, k1, k2) => {
                let (t1, t2) = (disp.resolve(k1), disp.resolve(k2));
                (valid(t1) && valid(t2)).then_some(Terminator::Branch {
                    cond,
                    then_bb: t1,
                    else_bb: t2,
                })
            }
        };
    }
    if let (
        &Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        },
        NextState::Const(k),
    ) = (term, ns)
        && (then_bb == disp.header || else_bb == disp.header)
    {
        let dst = disp.resolve(k);
        if !valid(dst) {
            return None;
        }
        let (nt, ne) = if then_bb == disp.header {
            (dst, else_bb)
        } else {
            (then_bb, dst)
        };
        return Some(if nt == ne {
            Terminator::Jump(nt)
        } else {
            Terminator::Branch {
                cond,
                then_bb: nt,
                else_bb: ne,
            }
        });
    }
    None
}

fn uniform_dispatch_mask(
    func: &MidFunc,
    dispatch_blocks: &BTreeSet<BlockId>,
    defs: &BTreeMap<ValueId, ExprId>,
    state_val: ValueId,
) -> Option<u128> {
    let mut uniform: Option<u128> = None;
    for &bb in dispatch_blocks {
        let blk = func.blocks.get(&bb)?;
        let mask = match blk.term {
            Terminator::Switch { val, .. } => {
                let rs = resolve_state_expr(func, val, defs, 3)?;
                (rs.val == state_val).then_some(rs.mask)?
            }
            Terminator::Branch { cond, .. } => {
                let cmp = match_state_cmp_const(func, cond, defs)?;
                (cmp.val == state_val).then_some(cmp.mask)?
            }
            _ => return None,
        };
        match uniform {
            None => uniform = Some(mask),
            Some(prev) if prev != mask => return None,
            _ => {}
        }
    }
    uniform
}

fn populate_pred_states(disp: &mut Dispatcher, func: &MidFunc, dom: &DomTree) {
    let phi_bits = func.values[disp.state_phi_dst.index()].bits;
    if phi_bits == 0 || phi_bits > MAX_STATE_BITS {
        return;
    }
    let phi_mask = bit_mask(phi_bits);
    if (disp.resolve_mask & phi_mask) != phi_mask {
        return;
    }
    let mut target_counts: BTreeMap<BlockId, usize> = BTreeMap::new();
    for &arm in disp.state_map.values() {
        *target_counts.entry(arm).or_insert(0) += 1;
    }
    let mut unique_arms: Vec<(BlockId, u128)> = Vec::new();
    for (&k, &arm) in &disp.state_map {
        let excluded = k > phi_mask
            || arm == disp.header
            || arm == disp.default_bb
            || arm == func.entry
            || disp.dispatch_blocks.contains(&arm)
            || target_counts.get(&arm).copied().unwrap_or(0) != 1
            || disp.fallback_ranges.iter().any(|&(_, _, fb)| fb == arm);
        if !excluded
            && dom.preds.get(&arm).is_some_and(|ps| {
                !ps.is_empty()
                    && ps
                        .iter()
                        .all(|p| disp.dispatch_blocks.contains(p) || dom.dominates(arm, *p))
            })
        {
            unique_arms.push((arm, k));
        }
    }
    for &(pred, _) in &disp.state_phi_incoming {
        if !disp.dispatch_blocks.contains(&pred)
            && let Some(&(_, k)) = unique_arms
                .iter()
                .find(|&&(arm, _)| dom.dominates(arm, pred))
        {
            let _prev = disp.pred_states.insert(pred, k);
        }
    }
}

fn find_dispatcher(
    func: &MidFunc,
    cfg: &CffConfig,
    rejected_headers: &BTreeSet<BlockId>,
) -> Option<Dispatcher> {
    let dom = DomTree::compute(func);
    let loops = dom.natural_loops();
    let defs = build_def_expr_map(func);

    for lp in loops {
        let header = lp.header;
        if rejected_headers.contains(&header) {
            continue;
        }
        let blk = func.blocks.get(&header)?;
        if blk.phis.is_empty() {
            continue;
        }
        let phi_map: BTreeMap<ValueId, &[(BlockId, ValueId)]> = blk
            .phis
            .iter()
            .map(|p| (p.dst, p.incoming.as_slice()))
            .collect();

        let try_finish = |m: DispatchMatch| -> Option<Dispatcher> {
            let &incoming = phi_map.get(&m.state_val)?;
            if m.state_map.len() < cfg.min_cases
                || !dispatch_blocks_are_pure(func, &dom, header, &m.dispatch_blocks)
            {
                return None;
            }
            let resolve_mask = uniform_dispatch_mask(func, &m.dispatch_blocks, &defs, m.state_val)?;
            let mut disp = Dispatcher {
                header,
                state_phi_dst: m.state_val,
                state_phi_incoming: incoming.to_vec(),
                dispatch_blocks: m.dispatch_blocks,
                state_map: m.state_map,
                fallback_ranges: m.fallback_ranges,
                default_bb: m.default_bb,
                resolve_mask,
                pred_states: BTreeMap::new(),
            };
            populate_pred_states(&mut disp, func, &dom);
            Some(disp)
        };

        // Case 1: Header ends directly in `Switch { val, cases, default }`.
        if let Terminator::Switch {
            val,
            ref cases,
            default,
        } = blk.term
            && let Some(rs) = resolve_state_expr(func, val, &defs, 3)
            && let Some(d) = try_finish(DispatchMatch {
                state_val: rs.val,
                state_map: cases.clone(),
                dispatch_blocks: BTreeSet::from([header]),
                fallback_ranges: Vec::new(),
                default_bb: default,
            })
        {
            return Some(d);
        }

        // Case 2: Cascaded `if (state == k1) ... else if (state == k2) ...`.
        if let Some(m) = match_cascaded_dispatcher(func, &dom, header, &phi_map, &defs)
            && let Some(d) = try_finish(m)
        {
            return Some(d);
        }

        // Case 3: Interval-narrowing BST / range-guarded DAG dispatcher (including mixed
        // `==`/`!=`/`<`/`<=`/`>`/`>=` signed or unsigned trees and exit-guarded loop headers).
        if let Some(m) = match_bst_dispatcher(func, &dom, header, &phi_map, &defs)
            && let Some(d) = try_finish(m)
        {
            return Some(d);
        }
    }
    None
}

/// Verify every block in `dispatch_blocks` is side-effect-free and cannot leak values or receive
/// external side entries (so bypassing/pruning `dispatch_blocks` is 100% semantics-preserving).
fn dispatch_blocks_are_pure(
    func: &MidFunc,
    dom: &DomTree,
    header: BlockId,
    dispatch_blocks: &BTreeSet<BlockId>,
) -> bool {
    let mut local_defs: BTreeSet<ValueId> = BTreeSet::new();
    for &db in dispatch_blocks {
        let Some(blk) = func.blocks.get(&db) else {
            return false;
        };
        if db != header
            && (!blk.phis.is_empty()
                || blk.mem_phi.is_some()
                || dom
                    .preds
                    .get(&db)
                    .is_some_and(|ps| ps.iter().any(|p| !dispatch_blocks.contains(p))))
        {
            return false;
        }
        for &eid in &blk.effects {
            match func.effects[eid.index()] {
                EffectOp::Assign { dst, .. } => {
                    let _ins = local_defs.insert(dst);
                }
                EffectOp::Nop => {}
                _ => return false,
            }
        }
    }
    if local_defs.is_empty() {
        return true;
    }
    // Reject if any Assign-defined value inside `dispatch_blocks` escapes outside.
    for (&bb, blk) in &func.blocks {
        let in_disp = dispatch_blocks.contains(&bb);
        if blk.phis.iter().any(|phi| {
            phi.incoming
                .iter()
                .any(|(p, v)| local_defs.contains(v) && (!in_disp || !dispatch_blocks.contains(p)))
        }) {
            return false;
        }
        if in_disp {
            continue;
        }
        let mut used = BTreeSet::new();
        for &eid in &blk.effects {
            func.effects[eid.index()]
                .for_each_expr(|e| crate::opt::collect_expr_vals(func, e, &mut used));
        }
        blk.term
            .for_each_expr(|e| crate::opt::collect_expr_vals(func, e, &mut used));
        if used.iter().any(|v| local_defs.contains(v)) {
            return false;
        }
    }
    !func.returns.iter().any(|v| local_defs.contains(v))
}

struct DispatchMatch {
    state_val: ValueId,
    state_map: BTreeMap<u128, BlockId>,
    dispatch_blocks: BTreeSet<BlockId>,
    fallback_ranges: Vec<(u128, u128, BlockId)>,
    default_bb: BlockId,
}

fn match_cascaded_dispatcher(
    func: &MidFunc,
    dom: &DomTree,
    header: BlockId,
    phi_map: &BTreeMap<ValueId, &[(BlockId, ValueId)]>,
    defs: &BTreeMap<ValueId, ExprId>,
) -> Option<DispatchMatch> {
    let mut cur = header;
    let mut state_val: Option<ValueId> = None;
    let mut state_map: BTreeMap<u128, BlockId> = BTreeMap::new();
    let mut dispatch_blocks: BTreeSet<BlockId> = BTreeSet::new();
    let mut default_bb = header;

    for _step in 0..64 {
        if cur != header
            && dom
                .preds
                .get(&cur)
                .is_some_and(|ps| ps.iter().any(|p| !dispatch_blocks.contains(p)))
        {
            default_bb = cur;
            break;
        }
        if !dispatch_blocks.insert(cur) {
            break;
        }
        let blk = func.blocks.get(&cur)?;
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = blk.term
        else {
            default_bb = cur;
            let _rem = dispatch_blocks.remove(&cur);
            break;
        };
        let Some(cmp) = match_state_cmp_const(func, cond, defs)
            .filter(|c| matches!(c.op, BinaryOp::Eq | BinaryOp::Ne))
        else {
            default_bb = cur;
            let _rem = dispatch_blocks.remove(&cur);
            break;
        };
        if !phi_map.contains_key(&cmp.val) {
            return None;
        }
        match state_val {
            None => state_val = Some(cmp.val),
            Some(prev) if prev != cmp.val => break,
            _ => {}
        }
        let (arm_bb, next_bb) = if cmp.op == BinaryOp::Eq {
            (then_bb, else_bb)
        } else {
            (else_bb, then_bb)
        };
        state_map.entry(cmp.value).or_insert(arm_bb);
        default_bb = next_bb;
        cur = next_bb;
    }

    state_val.map(|sv| DispatchMatch {
        state_val: sv,
        state_map,
        dispatch_blocks,
        fallback_ranges: Vec::new(),
        default_bb,
    })
}

#[derive(Clone, Copy, Debug)]
struct URange {
    lo: u128,
    hi: u128,
}

impl URange {
    fn is_singleton(self) -> Option<u128> {
        (self.lo == self.hi).then_some(self.lo)
    }

    fn intersect(self, other: Self) -> Option<Self> {
        let lo = self.lo.max(other.lo);
        let hi = self.hi.min(other.hi);
        (lo <= hi).then_some(Self { lo, hi })
    }
}

/// Match a pure binary-search or range-guarded dispatch DAG rooted at `header` via bounded DFS
/// with unsigned closed-interval narrowing (signed comparisons split cleanly across the sign bit).
fn match_bst_dispatcher(
    func: &MidFunc,
    dom: &DomTree,
    header: BlockId,
    phi_map: &BTreeMap<ValueId, &[(BlockId, ValueId)]>,
    defs: &BTreeMap<ValueId, ExprId>,
) -> Option<DispatchMatch> {
    let hdr_blk = func.blocks.get(&header)?;
    let Terminator::Branch { cond, .. } = hdr_blk.term else {
        return None;
    };
    let cmp = match_state_cmp_const(func, cond, defs)?;
    if !phi_map.contains_key(&cmp.val) || cmp.bits == 0 || cmp.bits > MAX_STATE_BITS {
        return None;
    }
    let state_val = cmp.val;
    let val_bits = func.values[state_val.index()]
        .bits
        .min(cmp.bits)
        .clamp(1, MAX_STATE_BITS);
    let full = URange {
        lo: 0,
        hi: bit_mask(val_bits),
    };

    struct BstCtx<'a> {
        func: &'a MidFunc,
        dom: &'a DomTree,
        defs: &'a BTreeMap<ValueId, ExprId>,
        header: BlockId,
        state_val: ValueId,
        val_bits: u16,
        dispatch_blocks: BTreeSet<BlockId>,
        state_map: BTreeMap<u128, BlockId>,
        fallback_ranges: Vec<(u128, u128, BlockId)>,
        excluded: BTreeSet<u128>,
        visited_nodes: usize,
        aborted: bool,
    }

    fn is_pure_dispatch_block(ctx: &BstCtx<'_>, bb: BlockId) -> bool {
        let Some(blk) = ctx.func.blocks.get(&bb) else {
            return false;
        };
        if bb != ctx.header
            && (!blk.phis.is_empty() || blk.mem_phi.is_some() || !ctx.dom.dominates(ctx.header, bb))
        {
            return false;
        }
        blk.effects.iter().all(|&eid| {
            matches!(
                ctx.func.effects[eid.index()],
                EffectOp::Assign { .. } | EffectOp::Nop
            )
        })
    }

    fn record_leaf(ctx: &mut BstCtx<'_>, range: URange, target: BlockId) {
        if let Some(k) = range.is_singleton() {
            if !ctx.excluded.contains(&k) {
                ctx.state_map.entry(k).or_insert(target);
            }
        } else {
            ctx.fallback_ranges.push((range.lo, range.hi, target));
        }
    }

    fn dfs(
        ctx: &mut BstCtx<'_>,
        bb: BlockId,
        range: URange,
        depth: usize,
        stack: &mut Vec<BlockId>,
    ) {
        if ctx.aborted || depth > 32 || ctx.visited_nodes >= 128 {
            ctx.aborted = true;
            return;
        }
        if range.is_singleton().is_some() || stack.contains(&bb) || !is_pure_dispatch_block(ctx, bb)
        {
            record_leaf(ctx, range, bb);
            return;
        }
        let Some(blk) = ctx.func.blocks.get(&bb) else {
            return;
        };
        match blk.term {
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                let Some(cmp) = match_state_cmp_const(ctx.func, cond, ctx.defs) else {
                    record_leaf(ctx, range, bb);
                    return;
                };
                let (sv, op_bits, op, raw_k) = (cmp.val, cmp.bits, cmp.op, cmp.value);
                let min_b = op_bits.min(ctx.val_bits);
                let k = if sv == ctx.state_val && raw_k <= bit_mask(min_b) {
                    mask_u128(raw_k, min_b)
                } else {
                    record_leaf(ctx, range, bb);
                    return;
                };
                ctx.visited_nodes += 1;
                let _ins = ctx.dispatch_blocks.insert(bb);
                stack.push(bb);
                if matches!(op, BinaryOp::Eq | BinaryOp::Ne) {
                    let (arm_bb, next_bb) = if op == BinaryOp::Eq {
                        (then_bb, else_bb)
                    } else {
                        (else_bb, then_bb)
                    };
                    if k >= range.lo && k <= range.hi && !ctx.excluded.contains(&k) {
                        ctx.state_map.entry(k).or_insert(arm_bb);
                    }
                    let added = ctx.excluded.insert(k);
                    if let Some(rem) = shrink_excluded(range, k) {
                        dfs(ctx, next_bb, rem, depth + 1, stack);
                    } else if range.lo < k && k < range.hi {
                        dfs(ctx, next_bb, range, depth + 1, stack);
                    }
                    if added {
                        let _rem = ctx.excluded.remove(&k);
                    }
                } else {
                    let (t_ranges, f_ranges) = split_range_cmp(range, op, k, ctx.val_bits);
                    for tr in t_ranges {
                        dfs(ctx, then_bb, tr, depth + 1, stack);
                    }
                    for fr in f_ranges {
                        dfs(ctx, else_bb, fr, depth + 1, stack);
                    }
                }
                let _pop = stack.pop();
            }
            Terminator::Switch {
                val,
                ref cases,
                default,
            } => {
                if resolve_state_expr(ctx.func, val, ctx.defs, 3).map(|r| r.val)
                    != Some(ctx.state_val)
                {
                    record_leaf(ctx, range, bb);
                    return;
                }
                ctx.visited_nodes += 1;
                let _ins = ctx.dispatch_blocks.insert(bb);
                let mut added = Vec::new();
                for (&k, &tbb) in cases {
                    if k >= range.lo && k <= range.hi && !ctx.excluded.contains(&k) {
                        ctx.state_map.entry(k).or_insert(tbb);
                        if ctx.excluded.insert(k) {
                            added.push(k);
                        }
                    }
                }
                stack.push(bb);
                dfs(ctx, default, range, depth + 1, stack);
                let _pop = stack.pop();
                for k in added {
                    let _rem = ctx.excluded.remove(&k);
                }
            }
            _ => record_leaf(ctx, range, bb),
        }
    }

    let mut ctx = BstCtx {
        func,
        dom,
        defs,
        header,
        state_val,
        val_bits,
        dispatch_blocks: BTreeSet::new(),
        state_map: BTreeMap::new(),
        fallback_ranges: Vec::new(),
        excluded: BTreeSet::new(),
        visited_nodes: 0,
        aborted: false,
    };
    let mut stack = Vec::new();
    dfs(&mut ctx, header, full, 0, &mut stack);
    if ctx.aborted || ctx.state_map.is_empty() {
        return None;
    }
    // Pick the most frequent fallback target as default_bb (or header if none).
    let mut counts: BTreeMap<BlockId, usize> = BTreeMap::new();
    for &(_, _, bb) in &ctx.fallback_ranges {
        *counts.entry(bb).or_insert(0) += 1;
    }
    let default_bb = counts
        .into_iter()
        .max_by_key(|&(_, c)| c)
        .map_or(header, |(bb, _)| bb);
    ctx.fallback_ranges.retain(|&(_, _, bb)| bb != default_bb);
    ctx.fallback_ranges.sort_by_key(|&(lo, hi, _)| (lo, hi));
    Some(DispatchMatch {
        state_val,
        state_map: ctx.state_map,
        dispatch_blocks: ctx.dispatch_blocks,
        fallback_ranges: ctx.fallback_ranges,
        default_bb,
    })
}

fn shrink_excluded(range: URange, k: u128) -> Option<URange> {
    if k == range.lo && range.lo < range.hi {
        Some(URange {
            lo: range.lo + 1,
            hi: range.hi,
        })
    } else if k == range.hi && range.lo < range.hi {
        Some(URange {
            lo: range.lo,
            hi: range.hi - 1,
        })
    } else {
        (k < range.lo || k > range.hi).then_some(range)
    }
}

fn split_range_cmp(range: URange, op: BinaryOp, k: u128, bits: u16) -> (Vec<URange>, Vec<URange>) {
    let r = |lo, hi| URange { lo, hi };
    let max_u = bit_mask(bits);
    let sign = 1u128 << (bits - 1);
    let pos_max = sign - 1;
    let raw_true: Vec<URange> = match op {
        BinaryOp::ULt => (k > 0).then(|| r(0, k - 1)).into_iter().collect(),
        BinaryOp::ULe => vec![r(0, k)],
        BinaryOp::UGt => (k < max_u).then(|| r(k + 1, max_u)).into_iter().collect(),
        BinaryOp::UGe => vec![r(k, max_u)],
        BinaryOp::SLt | BinaryOp::SLe | BinaryOp::SGt | BinaryOp::SGe => {
            // Map signed order: negative [sign..=max_u] < non-negative [0..=pos_max].
            let mut v = Vec::new();
            let (neg, pos, k_neg) = (r(sign, max_u), r(0, pos_max), k >= sign);
            match (op, k_neg) {
                (BinaryOp::SLt, true) if k > sign => v.push(r(sign, k - 1)),
                (BinaryOp::SLt, false) => {
                    v.push(neg);
                    if k > 0 {
                        v.push(r(0, k - 1));
                    }
                }
                (BinaryOp::SLe, true) => v.push(r(sign, k)),
                (BinaryOp::SLe, false) => {
                    v.push(neg);
                    v.push(r(0, k));
                }
                (BinaryOp::SGt, true) => {
                    if k < max_u {
                        v.push(r(k + 1, max_u));
                    }
                    v.push(pos);
                }
                (BinaryOp::SGt, false) if k < pos_max => v.push(r(k + 1, pos_max)),
                (BinaryOp::SGe, true) => {
                    v.push(r(k, max_u));
                    v.push(pos);
                }
                (BinaryOp::SGe, false) => v.push(r(k, pos_max)),
                _ => {}
            }
            v
        }
        _ => return (Vec::new(), Vec::new()),
    };
    let mut t_out: Vec<URange> = raw_true
        .into_iter()
        .filter_map(|x| range.intersect(x))
        .collect();
    t_out.sort_by_key(|x| x.lo);
    let mut f_out = Vec::new();
    let mut cur = range.lo;
    for tr in &t_out {
        if tr.lo > cur {
            f_out.push(r(cur, tr.lo - 1));
        }
        if tr.hi == u128::MAX {
            return (t_out, f_out);
        }
        cur = tr.hi + 1;
    }
    if cur <= range.hi {
        f_out.push(r(cur, range.hi));
    }
    (t_out, f_out)
}

fn chase_value_expr(
    func: &MidFunc,
    mut e: ExprId,
    defs: &BTreeMap<ValueId, ExprId>,
    steps: usize,
) -> ExprId {
    for _ in 0..steps {
        if let PureExpr::Value(v) = func.exprs[e.index()]
            && let Some(&d) = defs.get(&v)
        {
            e = d;
            continue;
        }
        break;
    }
    e
}

#[derive(Clone, Copy)]
struct ResolvedState {
    val: ValueId,
    mask: u128,
}

#[derive(Clone, Copy)]
struct StateCmpMatch {
    val: ValueId,
    bits: u16,
    op: BinaryOp,
    value: u128,
    mask: u128,
}

fn match_state_cmp_const(
    func: &MidFunc,
    cond: ExprId,
    defs: &BTreeMap<ValueId, ExprId>,
) -> Option<StateCmpMatch> {
    let e = chase_value_expr(func, cond, defs, 8);
    let PureExpr::Binary { op, lhs, rhs, .. } = func.exprs[e.index()] else {
        return None;
    };
    let swapped = op.swap_cmp()?;
    for (val_e, const_e, eff_op) in [(lhs, rhs, op), (rhs, lhs, swapped)] {
        if let (Some(rs), PureExpr::Const { bits, value }) = (
            resolve_state_expr(func, val_e, defs, 8),
            func.exprs[const_e.index()].clone(),
        ) && bits <= MAX_STATE_BITS
        {
            return Some(StateCmpMatch {
                val: rs.val,
                bits,
                op: eff_op,
                value: mask_u128(value, bits),
                mask: rs.mask,
            });
        }
    }
    None
}

fn resolve_state_expr(
    func: &MidFunc,
    mut id: ExprId,
    defs: &BTreeMap<ValueId, ExprId>,
    depth: usize,
) -> Option<ResolvedState> {
    let mut mask = u128::MAX;
    for _ in 0..=depth {
        match func.exprs[id.index()] {
            PureExpr::Value(v) => {
                if let Some(&d) = defs.get(&v)
                    && matches!(
                        func.exprs[d.index()],
                        PureExpr::Value(_)
                            | PureExpr::Cast {
                                kind: CastKind::ZExt | CastKind::Trunc | CastKind::Bitcast,
                                ..
                            }
                            | PureExpr::Extract { low_bit: 0, .. }
                    )
                {
                    id = d;
                    continue;
                }
                return Some(ResolvedState { val: v, mask });
            }
            PureExpr::Cast {
                kind: CastKind::ZExt | CastKind::Bitcast,
                src,
                ..
            } => id = src,
            PureExpr::Cast {
                bits,
                kind: CastKind::Trunc,
                src,
            }
            | PureExpr::Extract {
                low_bit: 0,
                bits,
                src,
            } if bits > 0 && bits <= MAX_STATE_BITS => {
                mask &= bit_mask(bits);
                id = src;
            }
            PureExpr::Binary {
                op: BinaryOp::BitAnd,
                lhs,
                rhs,
                ..
            } if matches!(
                func.exprs[rhs.index()],
                PureExpr::Const { value, .. }
                    if value == 0xff || value == 0xffff || value == 0xffff_ffff
            ) =>
            {
                if let PureExpr::Const { value, .. } = func.exprs[rhs.index()] {
                    mask &= value;
                }
                id = lhs;
            }
            _ => return None,
        }
    }
    None
}

fn slice_state_value(
    func: &MidFunc,
    val: ValueId,
    defs: &BTreeMap<ValueId, ExprId>,
    known: Option<KnownState>,
    depth: usize,
) -> Option<NextState> {
    if depth == 0 {
        return None;
    }
    if let Some(ks) = known
        && val == ks.phi_val
    {
        return Some(NextState::Const(ks.value));
    }
    let &expr = defs.get(&val)?;
    if let PureExpr::Select {
        cond,
        then_val,
        else_val,
        ..
    } = func.exprs[expr.index()]
    {
        let k1 = eval_expr_const_shallow(func, then_val, defs, known, depth - 1)?;
        let k2 = eval_expr_const_shallow(func, else_val, defs, known, depth - 1)?;
        return Some(NextState::Select(cond, k1, k2));
    }
    if let PureExpr::Value(src) = func.exprs[expr.index()]
        && src != val
    {
        return slice_state_value(func, src, defs, known, depth - 1);
    }
    eval_expr_const_shallow(func, expr, defs, known, depth).map(NextState::Const)
}

fn eval_expr_const_shallow(
    func: &MidFunc,
    id: ExprId,
    defs: &BTreeMap<ValueId, ExprId>,
    known: Option<KnownState>,
    depth: usize,
) -> Option<u128> {
    match func.exprs[id.index()] {
        PureExpr::Const { bits, value } if bits <= MAX_STATE_BITS => Some(mask_u128(value, bits)),
        PureExpr::Cast { bits, kind, src } if depth > 0 && bits <= MAX_STATE_BITS => {
            let v = eval_expr_const_shallow(func, src, defs, known, depth - 1)?;
            match kind {
                CastKind::ZExt
                | CastKind::Trunc
                | CastKind::Bitcast
                | CastKind::PtrToInt
                | CastKind::IntToPtr => Some(mask_u128(v, bits)),
                CastKind::SExt => {
                    let src_bits = func.expr_bits(src)?;
                    Some(mask_u128(sext_u128(v, src_bits) as u128, bits))
                }
                _ => None,
            }
        }
        PureExpr::Value(v) if depth > 0 => {
            match slice_state_value(func, v, defs, known, depth - 1)? {
                NextState::Const(k) => Some(k),
                NextState::Select(..) => None,
            }
        }
        PureExpr::Binary {
            op: op @ (BinaryOp::BitXor | BinaryOp::Add | BinaryOp::Sub),
            bits,
            lhs,
            rhs,
        } if depth > 0
            && bits > 0
            && bits <= MAX_STATE_BITS
            && func.expr_bits(lhs) == Some(bits)
            && func.expr_bits(rhs) == Some(bits) =>
        {
            let lv = eval_expr_const_shallow(func, lhs, defs, known, depth - 1)?;
            let rv = eval_expr_const_shallow(func, rhs, defs, known, depth - 1)?;
            let out = match op {
                BinaryOp::BitXor => lv ^ rv,
                BinaryOp::Add => lv.wrapping_add(rv),
                _ => lv.wrapping_sub(rv),
            };
            Some(mask_u128(out, bits))
        }
        _ => None,
    }
}

/// Merge every SSA phi equivalence class back into a single representative `ValueId` so
/// `ssa::construct_ssa` can rebuild minimal valid phis after CFG edge rewiring.
fn demote_phis_for_reconstruction(func: &mut MidFunc) {
    let mut parent: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    let find = |p: &mut BTreeMap<ValueId, ValueId>, x: ValueId| -> ValueId {
        let mut r = x;
        while let Some(&next) = p.get(&r) {
            if next == r {
                break;
            }
            r = next;
        }
        let mut c = x;
        while let Some(&next) = p.get(&c) {
            if next == r {
                break;
            }
            let _prev = p.insert(c, r);
            c = next;
        }
        r
    };
    for block in func.blocks.values() {
        for phi in &block.phis {
            for &(_, iv) in &phi.incoming {
                let (ra, rb) = (find(&mut parent, phi.dst), find(&mut parent, iv));
                if ra != rb {
                    let (keep, drop) = if ra < rb { (ra, rb) } else { (rb, ra) };
                    let _prev = parent.insert(drop, keep);
                }
            }
        }
    }
    if parent.is_empty() {
        return;
    }

    let mut rep: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    for idx in 0..func.values.len() {
        let v = ValueId(idx as u32);
        let r = find(&mut parent, v);
        if r != v {
            rep.insert(v, r);
        }
    }

    // Rewrite every expression's `Value(v)` to its representative.
    for expr in &mut func.exprs {
        if let PureExpr::Value(v) = expr
            && let Some(&r) = rep.get(v)
        {
            *v = r;
        }
    }
    for eff in &mut func.effects {
        match eff {
            EffectOp::Assign { dst, .. }
            | EffectOp::Load { dst, .. }
            | EffectOp::LoadSlot { dst, .. }
            | EffectOp::CallOther { dst: Some(dst), .. } => {
                if let Some(&r) = rep.get(dst) {
                    *dst = r;
                }
            }
            EffectOp::Call { rets, .. } => {
                for r in rets {
                    if let Some(&nr) = rep.get(r) {
                        *r = nr;
                    }
                }
            }
            _ => {}
        }
    }
    for list in [&mut func.params, &mut func.returns] {
        let mut seen = BTreeSet::new();
        for v in list.iter_mut() {
            if let Some(&r) = rep.get(v) {
                *v = r;
            }
        }
        list.retain(|v| seen.insert(*v));
    }

    for block in func.blocks.values_mut() {
        block.phis.clear();
        block.mem_phi = None;
    }
}
