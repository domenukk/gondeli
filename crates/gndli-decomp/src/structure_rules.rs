//! `CollapseStructure` schema reduction rules over [`CfgMirror`].

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::FastMap;

use crate::mirror::{CondExpr, MirrorTerm, NodeId, Region, SwitchArm};
use crate::structure::StructState;
use crate::structure_util::has_free_loop_ctrl;

/// Fold degenerate branches and short-circuit `&&` / `||` patterns.
pub(crate) fn fold_short_circuit(
    state: &mut StructState,
    preds: &FastMap<NodeId, Vec<NodeId>>,
) -> bool {
    struct DegenerateJump {
        id: NodeId,
        target: NodeId,
        is_const: bool,
    }
    let mut const_folded = false;
    let mut changed = false;
    let mut to_jump: Vec<DegenerateJump> = Vec::new();
    for (&id, node) in &state.mirror.nodes {
        let MirrorTerm::Branch {
            cond,
            then_bb,
            else_bb,
        } = &node.term
        else {
            continue;
        };
        if then_bb == else_bb {
            to_jump.push(DegenerateJump {
                id,
                target: *then_bb,
                is_const: false,
            });
        } else if let CondExpr::Const(b) = cond {
            to_jump.push(DegenerateJump {
                id,
                target: if *b { *then_bb } else { *else_bb },
                is_const: true,
            });
        }
    }
    if !to_jump.is_empty() {
        for dj in to_jump {
            if let Some(n) = state.mirror.get_mut(dj.id) {
                n.term = MirrorTerm::Jump(dj.target);
                n.is_pure_cond = false;
                changed = true;
                const_folded |= dj.is_const;
            }
        }
        if const_folded {
            let _pruned = state.mirror.prune_unreachable();
        }
        if changed {
            return true;
        }
    }

    let entry = state.mirror.entry;
    let ids: Vec<NodeId> = state.mirror.nodes.keys().copied().collect();
    for id in ids {
        let Some(node) = state.mirror.get(id) else {
            continue;
        };
        let MirrorTerm::Branch {
            cond: c1,
            then_bb: t1,
            else_bb: f1,
        } = &node.term
        else {
            continue;
        };
        let (t1, f1) = (*t1, *f1);

        // `if (c1) { if (c2) T else F } else F` -> `if (c1 && c2) T else F`
        // `if (c1) { if (c2) F else T } else F` -> `if (c1 && !c2) T else F`
        if t1 != id
            && t1 != entry
            && is_single_pred(preds, t1, id)
            && let Some(tn) = state.mirror.get(t1)
            && tn.is_pure_cond
            && let MirrorTerm::Branch {
                cond: c2,
                then_bb: t2,
                else_bb: f2,
            } = &tn.term
            && (*f2 == f1 || *t2 == f1)
        {
            let c1 = c1.clone();
            let (new_cond, new_t, new_f) = if *f2 == f1 {
                (CondExpr::and(c1, c2.clone()), *t2, f1)
            } else {
                (CondExpr::and(c1, c2.clone().negated()), *f2, f1)
            };
            let _removed = state.mirror.remove_node(t1);
            if let Some(n) = state.mirror.get_mut(id) {
                n.term = MirrorTerm::Branch {
                    cond: new_cond,
                    then_bb: new_t,
                    else_bb: new_f,
                };
            }
            return true;
        }

        // `if (c1) T else { if (c2) T else F }` -> `if (c1 || c2) T else F`
        // `if (c1) T else { if (c2) F else T }` -> `if (c1 || !c2) T else F`
        if f1 != id
            && f1 != entry
            && is_single_pred(preds, f1, id)
            && let Some(fn_node) = state.mirror.get(f1)
            && fn_node.is_pure_cond
            && let MirrorTerm::Branch {
                cond: c2,
                then_bb: t2,
                else_bb: f2,
            } = &fn_node.term
            && (*t2 == t1 || *f2 == t1)
        {
            let c1 = c1.clone();
            let (new_cond, new_t, new_f) = if *t2 == t1 {
                (CondExpr::or(c1, c2.clone()), t1, *f2)
            } else {
                (CondExpr::or(c1, c2.clone().negated()), t1, *t2)
            };
            let _removed = state.mirror.remove_node(f1);
            if let Some(n) = state.mirror.get_mut(id) {
                n.term = MirrorTerm::Branch {
                    cond: new_cond,
                    then_bb: new_t,
                    else_bb: new_f,
                };
            }
            return true;
        }
    }

    false
}

fn is_single_pred(preds: &FastMap<NodeId, Vec<NodeId>>, node: NodeId, pred: NodeId) -> bool {
    preds
        .get(&node)
        .is_some_and(|list| list.len() == 1 && list[0] == pred)
}

pub(crate) fn rule_seq(
    state: &mut StructState,
    rpo: &[NodeId],
    preds: &FastMap<NodeId, Vec<NodeId>>,
) -> bool {
    let entry = state.mirror.entry;
    for &a in rpo {
        let Some(node_a) = state.mirror.get(a) else {
            continue;
        };
        if state.embedded.contains(&a) {
            continue;
        }
        let MirrorTerm::Jump(mut b) = node_a.term else {
            continue;
        };
        let mut prev = a;
        let mut merged_any = false;
        while b != a && b != prev && b != entry && is_single_pred(preds, b, prev) {
            let b_embedded = state.embedded.remove(&b);
            let Some(node_b) = state.mirror.remove_node(b) else {
                break;
            };
            let next_jump = if b_embedded {
                None
            } else if let MirrorTerm::Jump(nb) = node_b.term {
                Some(nb)
            } else {
                None
            };
            if let Some(na) = state.mirror.get_mut(a) {
                na.region.push_back(node_b.region);
                na.term = node_b.term;
                na.origin_block = node_b.origin_block;
                na.addr = node_b.addr;
                na.body_ops = na.body_ops.saturating_add(node_b.body_ops);
                na.is_pure_cond = na.body_ops == 0 && matches!(na.term, MirrorTerm::Branch { .. });
            }
            if b_embedded {
                state.embedded.insert(a);
            }
            merged_any = true;
            prev = b;
            match next_jump {
                Some(nb) => b = nb,
                None => break,
            }
        }
        if merged_any {
            return true;
        }
    }
    false
}

pub(crate) fn rule_if_then(
    state: &mut StructState,
    rpo: &[NodeId],
    preds: &FastMap<NodeId, Vec<NodeId>>,
) -> bool {
    let entry = state.mirror.entry;
    for &a in rpo {
        let Some(na) = state.mirror.get(a) else {
            continue;
        };
        let MirrorTerm::Branch {
            cond,
            then_bb,
            else_bb,
        } = &na.term
        else {
            continue;
        };
        let (cond, t, f) = (cond.clone(), *then_bb, *else_bb);

        if t != a
            && t != f
            && t != entry
            && is_single_pred(preds, t, a)
            && !state.embedded.contains(&t)
            && state
                .mirror
                .get(t)
                .is_some_and(|n| n.term == MirrorTerm::Jump(f))
            && let Some(nt) = state.mirror.remove_node(t)
        {
            if let Some(na_mut) = state.mirror.get_mut(a) {
                na_mut.region.push_back(Region::IfThen {
                    cond,
                    then_body: Box::new(nt.region),
                });
                na_mut.term = MirrorTerm::Jump(f);
                na_mut.body_ops = na_mut
                    .body_ops
                    .saturating_add(nt.body_ops)
                    .saturating_add(1);
                na_mut.is_pure_cond = false;
            }
            return true;
        }

        if f != a
            && f != t
            && f != entry
            && is_single_pred(preds, f, a)
            && !state.embedded.contains(&f)
            && state
                .mirror
                .get(f)
                .is_some_and(|n| n.term == MirrorTerm::Jump(t))
            && let Some(nf) = state.mirror.remove_node(f)
        {
            if let Some(na_mut) = state.mirror.get_mut(a) {
                na_mut.region.push_back(Region::IfThen {
                    cond: cond.negated(),
                    then_body: Box::new(nf.region),
                });
                na_mut.term = MirrorTerm::Jump(t);
                na_mut.body_ops = na_mut
                    .body_ops
                    .saturating_add(nf.body_ops)
                    .saturating_add(1);
                na_mut.is_pure_cond = false;
            }
            return true;
        }
    }
    false
}

pub(crate) fn rule_if_else(
    state: &mut StructState,
    rpo: &[NodeId],
    preds: &FastMap<NodeId, Vec<NodeId>>,
) -> bool {
    let entry = state.mirror.entry;
    let is_unopt = state.mirror.is_unoptimized;
    for &a in rpo {
        let Some(na) = state.mirror.get(a) else {
            continue;
        };
        let MirrorTerm::Branch {
            cond,
            then_bb,
            else_bb,
        } = &na.term
        else {
            continue;
        };
        let (cond, t, f) = (cond.clone(), *then_bb, *else_bb);
        if t == a
            || f == a
            || t == f
            || t == entry
            || f == entry
            || !is_single_pred(preds, t, a)
            || !is_single_pred(preds, f, a)
        {
            continue;
        }

        let (Some(nt_ref), Some(nf_ref)) = (state.mirror.get(t), state.mirror.get(f)) else {
            continue;
        };

        // Case A: Both arms converge via `Jump(m)` (with neither already embedded-terminal).
        if !state.embedded.contains(&t)
            && !state.embedded.contains(&f)
            && let (MirrorTerm::Jump(mt), MirrorTerm::Jump(mf)) = (&nt_ref.term, &nf_ref.term)
            && mt == mf
        {
            let merge = *mt;
            let swap = is_unopt && nf_ref.layout_index < nt_ref.layout_index;
            let (Some(nt), Some(nf)) = (state.mirror.remove_node(t), state.mirror.remove_node(f))
            else {
                continue;
            };
            let (final_cond, tb, fb) = if swap {
                (cond.negated(), nf.region, nt.region)
            } else {
                (cond, nt.region, nf.region)
            };
            if let Some(na_mut) = state.mirror.get_mut(a) {
                na_mut.region.push_back(Region::IfElse {
                    cond: final_cond,
                    then_body: Box::new(tb),
                    else_body: Box::new(fb),
                });
                na_mut.term = MirrorTerm::Jump(merge);
                na_mut.body_ops = na_mut
                    .body_ops
                    .saturating_add(nt.body_ops)
                    .saturating_add(nf.body_ops)
                    .saturating_add(1);
                na_mut.is_pure_cond = false;
            }
            return true;
        }

        // Case B: Both arms are terminal (e.g. `return` / `trap` / `indirect` / embedded `break`).
        if state.is_node_terminal(t) && state.is_node_terminal(f) {
            let swap = is_unopt && nf_ref.layout_index < nt_ref.layout_index;
            let t_reg = state.finalize_node_region(nt_ref);
            let f_reg = state.finalize_node_region(nf_ref);
            let t_ops = nt_ref.body_ops;
            let f_ops = nf_ref.body_ops;
            state.embedded.remove(&t);
            state.embedded.remove(&f);
            let _rt = state.mirror.remove_node(t);
            let _rf = state.mirror.remove_node(f);
            let (final_cond, tb, fb) = if swap {
                (cond.negated(), f_reg, t_reg)
            } else {
                (cond, t_reg, f_reg)
            };
            if let Some(na_mut) = state.mirror.get_mut(a) {
                na_mut.region.push_back(Region::IfElse {
                    cond: final_cond,
                    then_body: Box::new(tb),
                    else_body: Box::new(fb),
                });
                na_mut.body_ops = na_mut
                    .body_ops
                    .saturating_add(t_ops)
                    .saturating_add(f_ops)
                    .saturating_add(1);
            }
            state.mark_completed(a);
            return true;
        }
    }
    false
}

pub(crate) fn rule_if_no_exit(
    state: &mut StructState,
    rpo: &[NodeId],
    preds: &FastMap<NodeId, Vec<NodeId>>,
) -> bool {
    let entry = state.mirror.entry;
    for &a in rpo {
        let Some(na) = state.mirror.get(a) else {
            continue;
        };
        let MirrorTerm::Branch {
            cond,
            then_bb,
            else_bb,
        } = &na.term
        else {
            continue;
        };
        let (cond, t, f) = (cond.clone(), *then_bb, *else_bb);

        if t != a
            && t != f
            && t != entry
            && is_single_pred(preds, t, a)
            && state.is_node_terminal(t)
            && let Some(nt_ref) = state.mirror.get(t)
        {
            let t_reg = state.finalize_node_region(nt_ref);
            let t_ops = nt_ref.body_ops;
            state.embedded.remove(&t);
            let _rt = state.mirror.remove_node(t);
            if let Some(na_mut) = state.mirror.get_mut(a) {
                na_mut.region.push_back(Region::IfThen {
                    cond,
                    then_body: Box::new(t_reg),
                });
                na_mut.term = MirrorTerm::Jump(f);
                na_mut.body_ops = na_mut.body_ops.saturating_add(t_ops).saturating_add(1);
                na_mut.is_pure_cond = false;
            }
            return true;
        }

        if f != a
            && f != t
            && f != entry
            && is_single_pred(preds, f, a)
            && state.is_node_terminal(f)
            && let Some(nf_ref) = state.mirror.get(f)
        {
            let f_reg = state.finalize_node_region(nf_ref);
            let f_ops = nf_ref.body_ops;
            state.embedded.remove(&f);
            let _rf = state.mirror.remove_node(f);
            if let Some(na_mut) = state.mirror.get_mut(a) {
                na_mut.region.push_back(Region::IfThen {
                    cond: cond.negated(),
                    then_body: Box::new(f_reg),
                });
                na_mut.term = MirrorTerm::Jump(t);
                na_mut.body_ops = na_mut.body_ops.saturating_add(f_ops).saturating_add(1);
                na_mut.is_pure_cond = false;
            }
            return true;
        }
    }
    false
}

pub(crate) fn rule_while(
    state: &mut StructState,
    rpo: &[NodeId],
    preds: &FastMap<NodeId, Vec<NodeId>>,
) -> bool {
    let entry = state.mirror.entry;
    for &h in rpo {
        let Some(nh) = state.mirror.get(h) else {
            continue;
        };
        if state.in_subloop && has_free_loop_ctrl(&nh.region, true, true) {
            continue;
        }
        let MirrorTerm::Branch {
            cond,
            then_bb,
            else_bb,
        } = &nh.term
        else {
            continue;
        };
        let (cond, t, f) = (cond.clone(), *then_bb, *else_bb);

        if t != h
            && t != f
            && t != entry
            && is_single_pred(preds, t, h)
            && !state.embedded.contains(&t)
            && state.mirror.get(t).is_some_and(|n| {
                n.term == MirrorTerm::Jump(h)
                    && (!state.in_subloop || !has_free_loop_ctrl(&n.region, true, true))
            })
            && let Some(nt) = state.mirror.remove_node(t)
        {
            if let Some(nh_mut) = state.mirror.get_mut(h) {
                let header = if nh_mut.body_ops == 0 {
                    None
                } else {
                    Some(Box::new(core::mem::replace(
                        &mut nh_mut.region,
                        Region::Seq(Vec::new()),
                    )))
                };
                nh_mut.region = Region::While {
                    header,
                    cond,
                    body: Box::new(nt.region),
                };
                nh_mut.term = MirrorTerm::Jump(f);
                nh_mut.body_ops = nh_mut
                    .body_ops
                    .saturating_add(nt.body_ops)
                    .saturating_add(1);
                nh_mut.is_pure_cond = false;
            }
            return true;
        }

        if f != h
            && f != t
            && f != entry
            && is_single_pred(preds, f, h)
            && !state.embedded.contains(&f)
            && state.mirror.get(f).is_some_and(|n| {
                n.term == MirrorTerm::Jump(h)
                    && (!state.in_subloop || !has_free_loop_ctrl(&n.region, true, true))
            })
            && let Some(nf) = state.mirror.remove_node(f)
        {
            if let Some(nh_mut) = state.mirror.get_mut(h) {
                let header = if nh_mut.body_ops == 0 {
                    None
                } else {
                    Some(Box::new(core::mem::replace(
                        &mut nh_mut.region,
                        Region::Seq(Vec::new()),
                    )))
                };
                nh_mut.region = Region::While {
                    header,
                    cond: cond.negated(),
                    body: Box::new(nf.region),
                };
                nh_mut.term = MirrorTerm::Jump(t);
                nh_mut.body_ops = nh_mut
                    .body_ops
                    .saturating_add(nf.body_ops)
                    .saturating_add(1);
                nh_mut.is_pure_cond = false;
            }
            return true;
        }
    }
    false
}

pub(crate) fn rule_do_while(state: &mut StructState, rpo: &[NodeId]) -> bool {
    for &h in rpo {
        let Some(nh) = state.mirror.get(h) else {
            continue;
        };
        if state.in_subloop && has_free_loop_ctrl(&nh.region, true, true) {
            continue;
        }
        let MirrorTerm::Branch {
            cond,
            then_bb,
            else_bb,
        } = &nh.term
        else {
            continue;
        };
        let (cond, t, f) = (cond.clone(), *then_bb, *else_bb);
        if t == h && f != h {
            if let Some(nh_mut) = state.mirror.get_mut(h) {
                let body = core::mem::replace(&mut nh_mut.region, Region::Seq(Vec::new()));
                nh_mut.region = Region::DoWhile {
                    body: Box::new(body),
                    cond,
                };
                nh_mut.term = MirrorTerm::Jump(f);
                nh_mut.is_pure_cond = false;
            }
            return true;
        }
        if f == h && t != h {
            if let Some(nh_mut) = state.mirror.get_mut(h) {
                let body = core::mem::replace(&mut nh_mut.region, Region::Seq(Vec::new()));
                nh_mut.region = Region::DoWhile {
                    body: Box::new(body),
                    cond: cond.negated(),
                };
                nh_mut.term = MirrorTerm::Jump(t);
                nh_mut.is_pure_cond = false;
            }
            return true;
        }
    }
    false
}

pub(crate) fn rule_inf_loop(state: &mut StructState, rpo: &[NodeId]) -> bool {
    for &h in rpo {
        if state.embedded.contains(&h) {
            continue;
        }
        let Some(nh) = state.mirror.get(h) else {
            continue;
        };
        if state.in_subloop && has_free_loop_ctrl(&nh.region, true, true) {
            continue;
        }
        let is_self = match nh.term {
            MirrorTerm::Jump(t) => t == h,
            MirrorTerm::Branch {
                then_bb, else_bb, ..
            } => then_bb == h && else_bb == h,
            _ => false,
        };
        if is_self {
            if let Some(nh_mut) = state.mirror.get_mut(h) {
                let body = core::mem::replace(&mut nh_mut.region, Region::Seq(Vec::new()));
                nh_mut.region = Region::InfLoop {
                    body: Box::new(body),
                };
            }
            state.mark_completed(h);
            return true;
        }
    }
    false
}

pub(crate) fn rule_switch(
    state: &mut StructState,
    rpo: &[NodeId],
    preds: &FastMap<NodeId, Vec<NodeId>>,
    allow_fallthrough: bool,
) -> bool {
    let entry = state.mirror.entry;
    for &s in rpo {
        let Some(ns) = state.mirror.get(s) else {
            continue;
        };
        let MirrorTerm::Switch {
            selector,
            var,
            cases,
            default,
        } = &ns.term
        else {
            continue;
        };
        let (selector, var, cases, default) = (*selector, *var, cases.clone(), *default);
        if cases.is_empty() {
            continue;
        }

        // Group case values by target node.
        let mut target_values: BTreeMap<NodeId, Vec<u128>> = BTreeMap::new();
        for (&val, &t) in &cases {
            target_values.entry(t).or_default().push(val);
        }
        let all_case_targets: BTreeSet<NodeId> = target_values.keys().copied().collect();

        // Find candidate follow node: the most common Jump target among single-pred arms,
        // or `default` if it is shared by outside predecessors or all arms jump to it.
        let mut follow_votes: BTreeMap<NodeId, usize> = BTreeMap::new();
        for &t in &all_case_targets {
            if is_single_pred(preds, t, s)
                && !state.embedded.contains(&t)
                && let Some(nt) = state.mirror.get(t)
                && let MirrorTerm::Jump(j) = nt.term
                && !all_case_targets.contains(&j)
                && j != s
            {
                *follow_votes.entry(j).or_insert(0) += 1;
            }
        }
        if let Some(d) = default {
            if is_single_pred(preds, d, s)
                && !state.embedded.contains(&d)
                && let Some(nd) = state.mirror.get(d)
                && let MirrorTerm::Jump(j) = nd.term
                && !all_case_targets.contains(&j)
                && j != s
            {
                *follow_votes.entry(j).or_insert(0) += 1;
            } else if !is_single_pred(preds, d, s) {
                *follow_votes.entry(d).or_insert(0) += 1;
            }
        }
        let follow = follow_votes
            .into_iter()
            .max_by(|(a_id, a_cnt), (b_id, b_cnt)| a_cnt.cmp(b_cnt).then_with(|| b_id.cmp(a_id)))
            .map(|(id, _)| id);

        // Identify fallthrough edges `t1 -> t2` inside `all_case_targets`.
        let mut fallthrough_to: BTreeMap<NodeId, NodeId> = BTreeMap::new();
        let mut fallthrough_from: BTreeMap<NodeId, NodeId> = BTreeMap::new();
        if allow_fallthrough {
            for &t1 in &all_case_targets {
                if t1 == s || t1 == entry || !is_single_pred(preds, t1, s) {
                    continue;
                }
                if !state.embedded.contains(&t1)
                    && let Some(n1) = state.mirror.get(t1)
                    && let MirrorTerm::Jump(t2) = n1.term
                    && t2 != t1
                    && all_case_targets.contains(&t2)
                    && !fallthrough_from.contains_key(&t2)
                    && preds
                        .get(&t2)
                        .is_some_and(|p| p.len() == 2 && p.contains(&s) && p.contains(&t1))
                {
                    fallthrough_to.insert(t1, t2);
                    fallthrough_from.insert(t2, t1);
                }
            }
        }

        // Validate every non-follow case target.
        let mut ok = true;
        for &t in &all_case_targets {
            if Some(t) == follow {
                continue;
            }
            if t == s || t == entry {
                ok = false;
                break;
            }
            let pred_ok = is_single_pred(preds, t, s) || fallthrough_from.contains_key(&t);
            let ctrl_ok = !state.in_subloop
                || state
                    .mirror
                    .get(t)
                    .is_some_and(|n| !has_free_loop_ctrl(&n.region, true, false));
            if !pred_ok || !ctrl_ok {
                ok = false;
                break;
            }
            let exit_ok = state.is_node_terminal(t)
                || fallthrough_to.contains_key(&t)
                || (state
                    .mirror
                    .get(t)
                    .is_some_and(|n| matches!(n.term, MirrorTerm::Jump(j) if Some(j) == follow)));
            if !exit_ok {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }

        // Validate optional default node.
        let mut consume_default = None;
        if let Some(d) = default
            && Some(d) != follow
            && !all_case_targets.contains(&d)
        {
            let pred_ok = d != s && d != entry && is_single_pred(preds, d, s);
            let exit_ok = state.is_node_terminal(d)
                || state
                    .mirror
                    .get(d)
                    .is_some_and(|n| matches!(n.term, MirrorTerm::Jump(j) if Some(j) == follow));
            if pred_ok && exit_ok {
                consume_default = Some(d);
            } else {
                continue;
            }
        }

        // Order targets so fallthrough chains are contiguous (t1 right before t2).
        let mut ordered_targets: Vec<NodeId> = Vec::new();
        let mut visited: BTreeSet<NodeId> = BTreeSet::new();
        for &t in &all_case_targets {
            if visited.contains(&t) || fallthrough_from.contains_key(&t) {
                continue;
            }
            let mut cur = t;
            while visited.insert(cur) {
                ordered_targets.push(cur);
                if let Some(&next) = fallthrough_to.get(&cur) {
                    cur = next;
                } else {
                    break;
                }
            }
        }
        for &t in &all_case_targets {
            if visited.insert(t) {
                ordered_targets.push(t);
            }
        }

        let mut arms = Vec::new();
        let mut consumed = Vec::new();
        for t in ordered_targets {
            let values = target_values.remove(&t).unwrap_or_default();
            if Some(t) == follow {
                arms.push(SwitchArm {
                    values,
                    body: Region::Seq(Vec::new()),
                    falls_through: false,
                });
                continue;
            }
            let falls_through = fallthrough_to.contains_key(&t);
            let body = match state.mirror.get(t) {
                Some(nt) => {
                    if state.is_node_terminal(t) {
                        state.finalize_node_region(nt)
                    } else {
                        nt.region.clone()
                    }
                }
                None => continue,
            };
            consumed.push(t);
            arms.push(SwitchArm {
                values,
                body,
                falls_through,
            });
        }

        let default_region = if let Some(d) = consume_default {
            consumed.push(d);
            state.mirror.get(d).map(|nd| {
                let r = if state.is_node_terminal(d) {
                    state.finalize_node_region(nd)
                } else {
                    nd.region.clone()
                };
                Box::new(r)
            })
        } else {
            None
        };

        let mut extra_ops = 1usize;
        for c in consumed {
            state.embedded.remove(&c);
            if let Some(removed) = state.mirror.remove_node(c) {
                extra_ops = extra_ops.saturating_add(removed.body_ops);
            }
        }

        if let Some(ns_mut) = state.mirror.get_mut(s) {
            ns_mut.region.push_back(Region::Switch {
                selector,
                var,
                arms,
                default: default_region,
            });
            ns_mut.body_ops = ns_mut.body_ops.saturating_add(extra_ops);
            ns_mut.is_pure_cond = false;
        }
        if let Some(f) = follow {
            if let Some(ns_mut) = state.mirror.get_mut(s) {
                ns_mut.term = MirrorTerm::Jump(f);
            }
        } else {
            state.mark_completed(s);
        }
        return true;
    }
    false
}
