//! Adapter constructing a cloned [`CfgMirror`] from `gndli_ir::MidFunc`.
//!
//! Extracts normalized [`CondExpr`] equality/inequality/ordering predicates (for SAILR
//! cascaded and binary-search switch recovery), [`PhiConstHint`]s (for constant
//! depropagation), and layout ordering (for `guardarm` tie-breaking).

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{BlockId, FastMap, new_fast_map, new_fast_set};
use gndli_ir::{BinaryOp, EffectOp, ExprId, MidFunc, PureExpr, Terminator, UnaryOp, ValueId};

use crate::error::DecompError;
use crate::mirror::{
    CfgMirror, CondAtom, CondExpr, MirrorNode, MirrorTerm, NodeId, PhiConstHint, VarKey,
};

/// Result of cloning a `MidFunc` CFG into a [`CfgMirror`], together with back-mappings
/// needed by AST lowering to reconstruct expressions for [`CondAtom`] and [`VarKey`].
#[derive(Clone, Debug)]
pub struct MirroredMidFunc {
    /// Cloned CFG mirror ready for deoptimization and structuring.
    pub mirror: CfgMirror,
    /// Mapping from mirror [`NodeId`] back to the originating `MidFunc` [`BlockId`].
    pub node_to_block: BTreeMap<NodeId, BlockId>,
    /// Mapping from `MidFunc` [`BlockId`] to its initial mirror [`NodeId`].
    pub block_to_node: BTreeMap<BlockId, NodeId>,
    /// Mapping from synthesized discriminant [`VarKey`] back to a representative [`ExprId`].
    pub var_to_expr: BTreeMap<VarKey, ExprId>,
    /// Synthetic edge blocks inserted on critical `Branch`/`Switch` edges targeting blocks
    /// with SSA `phi` nodes, mapping `synthetic_block_id -> (pred_bb, succ_bb)`.
    pub phi_edge_blocks: BTreeMap<BlockId, (BlockId, BlockId)>,
}

/// Clone `func`'s CFG into a [`CfgMirror`] without mutating `func`.
pub fn mirror_mid_func(func: &MidFunc) -> Result<MirroredMidFunc, DecompError> {
    if func.blocks.is_empty() || !func.blocks.contains_key(&func.entry) {
        return Err(DecompError::InvalidCfg {
            entry: func.entry_addr,
            detail: "MidFunc has no blocks or is missing its entry block".to_string(),
        });
    }

    // Order blocks deterministically by `(origin_range.start, BlockId)`.
    let mut ordered_blocks: Vec<BlockId> = func.blocks.keys().copied().collect();
    ordered_blocks.sort_by_key(|&bid| {
        let start = func.blocks[&bid].origin_range.start;
        (start, bid)
    });

    let mut block_to_node: BTreeMap<BlockId, NodeId> = BTreeMap::new();
    let mut node_to_block: BTreeMap<NodeId, BlockId> = BTreeMap::new();
    for (idx, &bid) in ordered_blocks.iter().enumerate() {
        let nid = NodeId(idx as u32);
        block_to_node.insert(bid, nid);
        node_to_block.insert(nid, bid);
    }

    // Index single-assignment definitions `ValueId -> ExprId` for predicate normalization.
    let mut assign_defs: FastMap<ValueId, ExprId> = new_fast_map();
    for eff in &func.effects {
        if let EffectOp::Assign { dst, expr } = *eff {
            assign_defs.insert(dst, expr);
        }
    }

    let mut used_vals: BTreeSet<ValueId> = BTreeSet::new();
    for block in func.blocks.values() {
        for phi in &block.phis {
            for &(_, v) in &phi.incoming {
                used_vals.insert(v);
            }
        }
        for &eid in &block.effects {
            if let Some(eff) = func.effects.get(eid.index()) {
                eff.for_each_expr(|expr_id| {
                    gndli_ir::collect_expr_vals(func, expr_id, &mut used_vals)
                });
            }
        }
        block
            .term
            .for_each_expr(|expr_id| gndli_ir::collect_expr_vals(func, expr_id, &mut used_vals));
    }

    let mut var_to_expr: BTreeMap<VarKey, ExprId> = BTreeMap::new();
    let mut phi_alloc = SynthPhiAlloc {
        next_nid: ordered_blocks.len() as u32,
        next_bid: u64::MAX,
        phi_edges: BTreeMap::new(),
        extra: Vec::new(),
    };
    let mut nodes = Vec::with_capacity(ordered_blocks.len());

    for (idx, &bid) in ordered_blocks.iter().enumerate() {
        let block = &func.blocks[&bid];
        let nid = block_to_node[&bid];
        let body_ops = block
            .effects
            .iter()
            .filter(|eid| is_visible_effect(func, &used_vals, **eid))
            .count();

        let term = match &block.term {
            Terminator::Return(_) => MirrorTerm::Return,
            Terminator::Jump(target) => {
                if let Some(&tn) = block_to_node.get(target) {
                    MirrorTerm::Jump(tn)
                } else {
                    MirrorTerm::Trap(format!("missing target block {target}"))
                }
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                let Some(&tn_raw) = block_to_node.get(then_bb) else {
                    return Err(DecompError::MissingBlock(*then_bb));
                };
                let Some(&fn_raw) = block_to_node.get(else_bb) else {
                    return Err(DecompError::MissingBlock(*else_bb));
                };
                let tn = maybe_split_phi_edge(func, bid, *then_bb, tn_raw, &mut phi_alloc);
                let fn_id = maybe_split_phi_edge(func, bid, *else_bb, fn_raw, &mut phi_alloc);
                let cond_expr = lower_cond_expr(func, &assign_defs, *cond, &mut var_to_expr, 0);
                MirrorTerm::Branch {
                    cond: cond_expr,
                    then_bb: tn,
                    else_bb: fn_id,
                }
            }
            Terminator::Switch {
                val,
                cases,
                default,
            } => {
                let mut m_cases = BTreeMap::new();
                for (&k, target) in cases {
                    if let Some(&tn_raw) = block_to_node.get(target) {
                        let tn = maybe_split_phi_edge(func, bid, *target, tn_raw, &mut phi_alloc);
                        m_cases.insert(k, tn);
                    }
                }
                let def_node = block_to_node.get(default).copied().map(|dn_raw| {
                    maybe_split_phi_edge(func, bid, *default, dn_raw, &mut phi_alloc)
                });
                let vk = expr_var_key(func, &assign_defs, *val, &mut var_to_expr);
                MirrorTerm::Switch {
                    selector: CondAtom(val.0),
                    var: Some(vk),
                    cases: m_cases,
                    default: def_node,
                }
            }
            Terminator::Indirect(target) => MirrorTerm::Indirect {
                target: CondAtom(target.0),
                jump_table: None,
            },
            Terminator::Trap(msg) => MirrorTerm::Trap(msg.clone()),
        };

        let mut node = MirrorNode::leaf(nid, bid, block.origin_range.start_addr(), body_ops, term);
        node.layout_index = idx as u32;
        node.is_pure_cond = body_ops == 0
            && block.phis.is_empty()
            && matches!(node.term, MirrorTerm::Branch { .. });

        // Extract constant-depropagation hints from phi nodes whose incoming values are constants.
        for phi in &block.phis {
            let mut incoming = BTreeMap::new();
            for &(pred_bb, val_id) in &phi.incoming {
                if let Some(&pred_nid) = block_to_node.get(&pred_bb)
                    && let Some(cval) = resolve_const_value(func, &assign_defs, val_id, 0)
                {
                    incoming.insert(pred_nid, cval);
                }
            }
            if !incoming.is_empty() {
                let vk = value_var_key(func, phi.dst);
                if let Some(val_expr) = find_value_expr(func, phi.dst) {
                    var_to_expr.entry(vk).or_insert(val_expr);
                }
                node.phi_consts.push(PhiConstHint { var: vk, incoming });
            }
        }

        nodes.push(node);
    }

    nodes.extend(phi_alloc.extra);
    let entry_node = block_to_node[&func.entry];
    let mut mirror = CfgMirror::new(func.entry_addr, entry_node, nodes)?;
    // Heuristic: functions with frame-pointer or several promoted stack slots are often `-O0`.
    mirror.is_unoptimized = func.slots.len() >= 2;
    Ok(MirroredMidFunc {
        mirror,
        node_to_block,
        block_to_node,
        var_to_expr,
        phi_edge_blocks: phi_alloc.phi_edges,
    })
}

fn has_nontrivial_phi_copy(func: &MidFunc, pred_bb: BlockId, succ_bb: BlockId) -> bool {
    let Some(succ) = func.block(succ_bb) else {
        return false;
    };
    for phi in &succ.phis {
        let Some(&(_, src)) = phi.incoming.iter().find(|&&(p, _)| p == pred_bb) else {
            continue;
        };
        if src == phi.dst {
            continue;
        }
        let same_hv = func
            .values
            .get(phi.dst.index())
            .and_then(|d| d.high_var)
            .is_some_and(|dh| func.values.get(src.index()).and_then(|s| s.high_var) == Some(dh));
        let src_implied = func.values.get(src.index()).is_some_and(|s| s.is_implied());
        if !same_hv || src_implied {
            return true;
        }
    }
    false
}

struct SynthPhiAlloc {
    next_nid: u32,
    next_bid: u64,
    phi_edges: BTreeMap<BlockId, (BlockId, BlockId)>,
    extra: Vec<MirrorNode>,
}

fn maybe_split_phi_edge(
    func: &MidFunc,
    pred_bb: BlockId,
    succ_bb: BlockId,
    succ_node: NodeId,
    alloc: &mut SynthPhiAlloc,
) -> NodeId {
    if !has_nontrivial_phi_copy(func, pred_bb, succ_bb) {
        return succ_node;
    }
    let nid = NodeId(alloc.next_nid);
    alloc.next_nid = alloc.next_nid.saturating_add(1);
    let bid = BlockId(alloc.next_bid);
    alloc.next_bid = alloc.next_bid.saturating_sub(1);
    let addr = func
        .block(pred_bb)
        .map_or(func.entry_addr, |b| b.origin_range.start_addr());
    alloc.phi_edges.insert(bid, (pred_bb, succ_bb));
    alloc.extra.push(MirrorNode::leaf(
        nid,
        bid,
        addr,
        0,
        MirrorTerm::Jump(succ_node),
    ));
    nid
}

fn is_visible_effect(
    func: &MidFunc,
    used_vals: &BTreeSet<ValueId>,
    eid: gndli_ir::EffectId,
) -> bool {
    let Some(eff) = func.effects.get(eid.index()) else {
        return false;
    };
    match eff {
        EffectOp::Nop => false,
        EffectOp::Assign { dst, .. } => {
            if !used_vals.contains(dst) {
                return false;
            }
            if let Some(info) = func.values.get(dst.index()) {
                if info.is_implied() {
                    return false;
                }
                if info.source.is_some() && info.source == func.sp_reg {
                    return false;
                }
            }
            true
        }
        EffectOp::Load { .. }
        | EffectOp::Store { .. }
        | EffectOp::Call { .. }
        | EffectOp::CallOther { .. }
        | EffectOp::StoreSlot { .. }
        | EffectOp::LoadSlot { .. } => true,
    }
}

fn value_var_key(func: &MidFunc, val: ValueId) -> VarKey {
    if let Some(info) = func.values.get(val.index())
        && let Some(hv) = info.high_var
    {
        return VarKey(0x4000_0000 | (hv.0 & 0x3fff_ffff));
    }
    VarKey(0x8000_0000 | (val.0 & 0x3fff_ffff))
}

fn find_value_expr(func: &MidFunc, val: ValueId) -> Option<ExprId> {
    func.exprs.iter().enumerate().find_map(|(i, e)| {
        if matches!(e, PureExpr::Value(v) if *v == val) {
            Some(ExprId(i as u32))
        } else {
            None
        }
    })
}

fn expr_var_key(
    func: &MidFunc,
    assign_defs: &FastMap<ValueId, ExprId>,
    expr_id: ExprId,
    var_to_expr: &mut BTreeMap<VarKey, ExprId>,
) -> VarKey {
    let mut cur = expr_id;
    let mut seen = new_fast_set();
    for _ in 0..8 {
        if !seen.insert(cur) {
            break;
        }
        match func.exprs.get(cur.index()) {
            Some(PureExpr::Value(v)) => {
                if let Some(&def) = assign_defs.get(v)
                    && matches!(
                        func.exprs.get(def.index()),
                        Some(PureExpr::Value(_) | PureExpr::Cast { .. })
                    )
                {
                    cur = def;
                    continue;
                }
                let vk = value_var_key(func, *v);
                var_to_expr.entry(vk).or_insert(expr_id);
                return vk;
            }
            Some(PureExpr::Cast { src, .. } | PureExpr::Extract { src, .. }) => {
                cur = *src;
            }
            _ => break,
        }
    }
    let vk = VarKey(expr_id.0 & 0x3fff_ffff);
    var_to_expr.entry(vk).or_insert(expr_id);
    vk
}

fn resolve_const_expr(
    func: &MidFunc,
    assign_defs: &FastMap<ValueId, ExprId>,
    expr_id: ExprId,
    depth: usize,
) -> Option<u128> {
    if depth > 8 {
        return None;
    }
    match func.exprs.get(expr_id.index())? {
        PureExpr::Const { value, .. } => Some(*value),
        PureExpr::Value(v) => resolve_const_value(func, assign_defs, *v, depth + 1),
        PureExpr::Cast { src, .. } => resolve_const_expr(func, assign_defs, *src, depth + 1),
        _ => None,
    }
}

fn resolve_const_value(
    func: &MidFunc,
    assign_defs: &FastMap<ValueId, ExprId>,
    val: ValueId,
    depth: usize,
) -> Option<u128> {
    if depth > 8 {
        return None;
    }
    let def = *assign_defs.get(&val)?;
    resolve_const_expr(func, assign_defs, def, depth + 1)
}

fn lower_cond_expr(
    func: &MidFunc,
    assign_defs: &FastMap<ValueId, ExprId>,
    expr_id: ExprId,
    var_to_expr: &mut BTreeMap<VarKey, ExprId>,
    depth: usize,
) -> CondExpr {
    if depth > 8 {
        return CondExpr::Atom(CondAtom(expr_id.0));
    }
    let Some(expr) = func.exprs.get(expr_id.index()) else {
        return CondExpr::Atom(CondAtom(expr_id.0));
    };
    match *expr {
        PureExpr::Const { value, .. } => CondExpr::Const(value != 0),
        PureExpr::Value(v) => {
            if func.values.get(v.index()).is_some_and(|i| i.is_implied())
                && let Some(&def) = assign_defs.get(&v)
            {
                lower_cond_expr(func, assign_defs, def, var_to_expr, depth + 1)
            } else {
                CondExpr::Atom(CondAtom(expr_id.0))
            }
        }
        PureExpr::Unary {
            op: UnaryOp::BoolNot,
            arg,
            ..
        } => lower_cond_expr(func, assign_defs, arg, var_to_expr, depth + 1).negated(),
        PureExpr::Binary { op, lhs, rhs, .. } => {
            let l_const = resolve_const_expr(func, assign_defs, lhs, 0);
            let r_const = resolve_const_expr(func, assign_defs, rhs, 0);
            if let Some(c) = r_const {
                if op == BinaryOp::Ne && c == 0 && is_bool_expr(func, assign_defs, lhs) {
                    return lower_cond_expr(func, assign_defs, lhs, var_to_expr, depth + 1);
                }
                if op == BinaryOp::Eq && c == 0 && is_bool_expr(func, assign_defs, lhs) {
                    return lower_cond_expr(func, assign_defs, lhs, var_to_expr, depth + 1)
                        .negated();
                }
                if let Some(ce) = cmp_var_const(func, assign_defs, op, lhs, c, var_to_expr) {
                    return ce;
                }
            } else if let Some(c) = l_const
                && let Some(swapped) = op.swap_cmp()
                && let Some(ce) = cmp_var_const(func, assign_defs, swapped, rhs, c, var_to_expr)
            {
                return ce;
            }
            match op {
                BinaryOp::BoolAnd => CondExpr::and(
                    lower_cond_expr(func, assign_defs, lhs, var_to_expr, depth + 1),
                    lower_cond_expr(func, assign_defs, rhs, var_to_expr, depth + 1),
                ),
                BinaryOp::BoolOr => CondExpr::or(
                    lower_cond_expr(func, assign_defs, lhs, var_to_expr, depth + 1),
                    lower_cond_expr(func, assign_defs, rhs, var_to_expr, depth + 1),
                ),
                _ => CondExpr::Atom(CondAtom(expr_id.0)),
            }
        }
        _ => CondExpr::Atom(CondAtom(expr_id.0)),
    }
}

fn is_bool_expr(func: &MidFunc, assign_defs: &FastMap<ValueId, ExprId>, expr_id: ExprId) -> bool {
    match func.exprs.get(expr_id.index()) {
        Some(PureExpr::Binary { op, .. }) => op.is_predicate(),
        Some(PureExpr::Unary { op, .. }) => op.is_predicate(),
        Some(PureExpr::Value(v)) => assign_defs
            .get(v)
            .is_some_and(|&d| matches!(func.exprs.get(d.index()), Some(PureExpr::Binary { op, .. }) if op.is_predicate())),
        _ => false,
    }
}

fn cmp_var_const(
    func: &MidFunc,
    assign_defs: &FastMap<ValueId, ExprId>,
    op: BinaryOp,
    lhs: ExprId,
    c: u128,
    var_to_expr: &mut BTreeMap<VarKey, ExprId>,
) -> Option<CondExpr> {
    let var = expr_var_key(func, assign_defs, lhs, var_to_expr);
    match op {
        BinaryOp::Eq => Some(CondExpr::EqConst { var, value: c }),
        BinaryOp::Ne => Some(CondExpr::EqConst { var, value: c }.negated()),
        BinaryOp::SLt => Some(CondExpr::LtConst {
            var,
            value: c,
            signed: true,
        }),
        BinaryOp::ULt => Some(CondExpr::LtConst {
            var,
            value: c,
            signed: false,
        }),
        BinaryOp::SGe => Some(
            CondExpr::LtConst {
                var,
                value: c,
                signed: true,
            }
            .negated(),
        ),
        BinaryOp::UGe => Some(
            CondExpr::LtConst {
                var,
                value: c,
                signed: false,
            }
            .negated(),
        ),
        BinaryOp::ULe if c < u128::MAX => Some(CondExpr::LtConst {
            var,
            value: c + 1,
            signed: false,
        }),
        BinaryOp::UGt if c < u128::MAX => Some(
            CondExpr::LtConst {
                var,
                value: c + 1,
                signed: false,
            }
            .negated(),
        ),
        _ => None,
    }
}
