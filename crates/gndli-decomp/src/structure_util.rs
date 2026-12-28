//! Helper utilities for CFG structuring (RPO emission, SCCs, metrics, label pruning).

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{FastMap, FastSet, new_fast_map, new_fast_set};

use crate::mirror::{CfgMirror, MirrorTerm, NodeId, Region, SwitchArm};
use crate::structure::StructState;

/// Emit all remaining nodes in RPO order with fallthrough elision and explicit labels.
/// Return `true` if `root` contains a `Region::Break` or `Region::Continue` not already
/// bound by an enclosing loop (or `Switch` for `Break`) inside `root`.
pub(crate) fn has_free_loop_ctrl(root: &Region, check_break: bool, check_continue: bool) -> bool {
    let mut stack = vec![(root, check_break, check_continue)];
    while let Some((r, cb, cc)) = stack.pop() {
        if !cb && !cc {
            continue;
        }
        match r {
            Region::Break if cb => return true,
            Region::Continue if cc => return true,
            // Loops bind both `break` and `continue` inside their body.
            Region::While { .. }
            | Region::DoWhile { .. }
            | Region::InfLoop { .. }
            | Region::For { .. } => {}
            // `switch` binds `break`, not `continue`.
            Region::Switch { arms, default, .. } => {
                if cc {
                    for arm in arms {
                        stack.push((&arm.body, false, true));
                    }
                    if let Some(d) = default {
                        stack.push((d, false, true));
                    }
                }
            }
            Region::Seq(items) => {
                for item in items {
                    stack.push((item, cb, cc));
                }
            }
            Region::IfThen { then_body, .. } => stack.push((then_body, cb, cc)),
            Region::IfElse {
                then_body,
                else_body,
                ..
            } => {
                stack.push((then_body, cb, cc));
                stack.push((else_body, cb, cc));
            }
            _ => {}
        }
    }
    false
}

pub(crate) fn emit_remaining_rpo(state: &StructState) -> Region {
    let rpo = state.mirror.rpo();
    let mut items = Vec::new();
    for (idx, &id) in rpo.iter().enumerate() {
        let Some(node) = state.mirror.get(id) else {
            continue;
        };
        let next = rpo.get(idx + 1).copied();
        if (idx > 0 || state.mirror.len() > 1) && !state.labeled.contains(&id) {
            items.push(Region::Label(id));
        }
        items.push(node.region.clone());
        if state.embedded.contains(&id) {
            continue;
        }
        match &node.term {
            MirrorTerm::Return => items.push(Region::Return {
                block_id: node.origin_block,
                addr: node.addr,
            }),
            MirrorTerm::Jump(t) => {
                if Some(*t) != next {
                    items.push(Region::Goto(*t));
                }
            }
            MirrorTerm::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                if Some(*else_bb) == next {
                    items.push(Region::IfThen {
                        cond: cond.clone(),
                        then_body: Box::new(Region::Goto(*then_bb)),
                    });
                } else if Some(*then_bb) == next {
                    items.push(Region::IfThen {
                        cond: cond.clone().negated(),
                        then_body: Box::new(Region::Goto(*else_bb)),
                    });
                } else {
                    items.push(Region::IfElse {
                        cond: cond.clone(),
                        then_body: Box::new(Region::Goto(*then_bb)),
                        else_body: Box::new(Region::Goto(*else_bb)),
                    });
                }
            }
            MirrorTerm::Switch {
                selector,
                var,
                cases,
                default,
            } => {
                let mut grouped: BTreeMap<NodeId, Vec<u128>> = BTreeMap::new();
                for (&val, &t) in cases {
                    grouped.entry(t).or_default().push(val);
                }
                let arms = grouped
                    .into_iter()
                    .map(|(t, values)| SwitchArm {
                        values,
                        body: Region::Goto(t),
                        falls_through: false,
                    })
                    .collect();
                let default_reg = default.map(|d| Box::new(Region::Goto(d)));
                items.push(Region::Switch {
                    selector: *selector,
                    var: *var,
                    arms,
                    default: default_reg,
                });
            }
            MirrorTerm::Indirect { target, .. } => items.push(Region::Indirect {
                target: *target,
                addr: node.addr,
            }),
            MirrorTerm::Trap(msg) => items.push(Region::Trap {
                message: msg.clone(),
                addr: node.addr,
            }),
        }
    }
    Region::seq(items)
}

/// Iterative Tarjan's SCC over `CfgMirror` (returns SCCs in reverse topological order).
pub(crate) fn tarjan_sccs(mirror: &CfgMirror) -> Vec<Vec<NodeId>> {
    struct Frame {
        node: NodeId,
        succs: Vec<NodeId>,
        idx: usize,
    }

    let mut next_index = 0u32;
    let mut indices: FastMap<NodeId, u32> = new_fast_map();
    let mut lowlink: FastMap<NodeId, u32> = new_fast_map();
    let mut on_stack: FastSet<NodeId> = new_fast_set();
    indices.reserve(mirror.nodes.len());
    lowlink.reserve(mirror.nodes.len());
    let mut tarjan_stack: Vec<NodeId> = Vec::new();
    let mut sccs: Vec<Vec<NodeId>> = Vec::new();

    for &start in mirror.nodes.keys() {
        if indices.contains_key(&start) {
            continue;
        }
        let mut call_stack = Vec::new();
        indices.insert(start, next_index);
        lowlink.insert(start, next_index);
        next_index += 1;
        tarjan_stack.push(start);
        on_stack.insert(start);
        call_stack.push(Frame {
            node: start,
            succs: mirror.nodes[&start].term.successors(),
            idx: 0,
        });

        while let Some(frame) = call_stack.last_mut() {
            if frame.idx < frame.succs.len() {
                let w = frame.succs[frame.idx];
                frame.idx += 1;
                let v = frame.node;
                if !mirror.nodes.contains_key(&w) {
                    continue;
                }
                if !indices.contains_key(&w) {
                    indices.insert(w, next_index);
                    lowlink.insert(w, next_index);
                    next_index += 1;
                    tarjan_stack.push(w);
                    on_stack.insert(w);
                    call_stack.push(Frame {
                        node: w,
                        succs: mirror.nodes[&w].term.successors(),
                        idx: 0,
                    });
                } else if on_stack.contains(&w) {
                    let w_idx = indices[&w];
                    let v_low = lowlink[&v];
                    if w_idx < v_low {
                        lowlink.insert(v, w_idx);
                    }
                }
            } else {
                let v = frame.node;
                call_stack.pop();
                if let Some(parent) = call_stack.last() {
                    let v_low = lowlink[&v];
                    let p_low = lowlink[&parent.node];
                    if v_low < p_low {
                        lowlink.insert(parent.node, v_low);
                    }
                }
                if lowlink[&v] == indices[&v] {
                    let mut comp = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack.remove(&w);
                        comp.push(w);
                        if w == v {
                            break;
                        }
                    }
                    comp.sort();
                    sccs.push(comp);
                }
            }
        }
    }
    sccs
}

#[derive(Default)]
pub(crate) struct RegionCounts {
    pub(crate) goto_count: u32,
    pub(crate) loop_count: u32,
    pub(crate) switch_count: u32,
    pub(crate) if_count: u32,
    pub(crate) cond_nodes: usize,
    pub(crate) nodes: usize,
}

pub(crate) fn count_region_metrics(root: &Region) -> RegionCounts {
    let mut c = RegionCounts::default();
    let mut stack = vec![root];
    while let Some(r) = stack.pop() {
        c.nodes += 1;
        match r {
            Region::Goto(_) => c.goto_count += 1,
            Region::While { header, cond, body } => {
                c.loop_count += 1;
                c.cond_nodes += cond.size();
                if let Some(h) = header {
                    stack.push(h);
                }
                stack.push(body);
            }
            Region::DoWhile { body, cond } => {
                c.loop_count += 1;
                c.cond_nodes += cond.size();
                stack.push(body);
            }
            Region::InfLoop { body } => {
                c.loop_count += 1;
                stack.push(body);
            }
            Region::For {
                init,
                cond,
                step,
                body,
            } => {
                c.loop_count += 1;
                c.cond_nodes += cond.size();
                stack.push(init);
                stack.push(step);
                stack.push(body);
            }
            Region::Switch { arms, default, .. } => {
                c.switch_count += 1;
                for arm in arms {
                    stack.push(&arm.body);
                }
                if let Some(d) = default {
                    stack.push(d);
                }
            }
            Region::IfThen { cond, then_body } => {
                c.if_count += 1;
                c.cond_nodes += cond.size();
                stack.push(then_body);
            }
            Region::IfElse {
                cond,
                then_body,
                else_body,
            } => {
                c.if_count += 1;
                c.cond_nodes += cond.size();
                stack.push(then_body);
                stack.push(else_body);
            }
            Region::Seq(items) => {
                for item in items {
                    stack.push(item);
                }
            }
            Region::ShortCircuitAnd { lhs, rhs } | Region::ShortCircuitOr { lhs, rhs } => {
                c.cond_nodes += lhs.size() + rhs.size();
            }
            Region::Block { .. }
            | Region::Break
            | Region::Continue
            | Region::Label(_)
            | Region::Return { .. }
            | Region::Indirect { .. }
            | Region::Trap { .. } => {}
        }
    }
    c
}

pub(crate) fn collect_used_labels(root: &Region) -> BTreeSet<NodeId> {
    let mut used = BTreeSet::new();
    let mut stack = vec![root];
    while let Some(r) = stack.pop() {
        match r {
            Region::Goto(id) => {
                used.insert(*id);
            }
            Region::Seq(items) => stack.extend(items.iter()),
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
                    stack.push(&arm.body);
                }
                if let Some(d) = default {
                    stack.push(d);
                }
            }
            Region::Block { .. }
            | Region::ShortCircuitAnd { .. }
            | Region::ShortCircuitOr { .. }
            | Region::Break
            | Region::Continue
            | Region::Label(_)
            | Region::Return { .. }
            | Region::Indirect { .. }
            | Region::Trap { .. } => {}
        }
    }
    used
}

pub(crate) fn prune_unused_labels(root: Region, used: &BTreeSet<NodeId>) -> Region {
    prune_unused_labels_inner(root, used, 0)
}

fn prune_unused_labels_inner(region: Region, used: &BTreeSet<NodeId>, depth: usize) -> Region {
    if depth > 512 {
        return region;
    }
    match region {
        Region::Label(id) if !used.contains(&id) => Region::Seq(Vec::new()),
        Region::Seq(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let p = prune_unused_labels_inner(item, used, depth + 1);
                if !p.is_empty() {
                    out.push(p);
                }
            }
            Region::seq(out)
        }
        Region::IfThen { cond, then_body } => Region::IfThen {
            cond,
            then_body: Box::new(prune_unused_labels_inner(*then_body, used, depth + 1)),
        },
        Region::IfElse {
            cond,
            then_body,
            else_body,
        } => Region::IfElse {
            cond,
            then_body: Box::new(prune_unused_labels_inner(*then_body, used, depth + 1)),
            else_body: Box::new(prune_unused_labels_inner(*else_body, used, depth + 1)),
        },
        Region::While { header, cond, body } => Region::While {
            header: header.map(|h| Box::new(prune_unused_labels_inner(*h, used, depth + 1))),
            cond,
            body: Box::new(prune_unused_labels_inner(*body, used, depth + 1)),
        },
        Region::DoWhile { body, cond } => Region::DoWhile {
            body: Box::new(prune_unused_labels_inner(*body, used, depth + 1)),
            cond,
        },
        Region::InfLoop { body } => Region::InfLoop {
            body: Box::new(prune_unused_labels_inner(*body, used, depth + 1)),
        },
        Region::For {
            init,
            cond,
            step,
            body,
        } => Region::For {
            init: Box::new(prune_unused_labels_inner(*init, used, depth + 1)),
            cond,
            step: Box::new(prune_unused_labels_inner(*step, used, depth + 1)),
            body: Box::new(prune_unused_labels_inner(*body, used, depth + 1)),
        },
        Region::Switch {
            selector,
            var,
            arms,
            default,
        } => Region::Switch {
            selector,
            var,
            arms: arms
                .into_iter()
                .map(|arm| SwitchArm {
                    values: arm.values,
                    body: prune_unused_labels_inner(arm.body, used, depth + 1),
                    falls_through: arm.falls_through,
                })
                .collect(),
            default: default.map(|d| Box::new(prune_unused_labels_inner(*d, used, depth + 1))),
        },
        other => other,
    }
}
