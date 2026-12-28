//! Flow-sensitive post-call reachability (`call_after_call` and `use_after_call` for CWE-416).

use std::collections::{BTreeSet, VecDeque};

use gndli_core::{Address, BlockId, FastMap, FastSet, new_fast_map, new_fast_set};
use gndli_ir::{
    BinaryOp, CastKind, EffectOp, ExprId, MidFunc, PureExpr, SlotId, Terminator, ValueId,
};

use crate::datalog::FactStore;
use crate::facts::normalize_callee_name;
use crate::facts_flow::{FnCtx, collect_direct_vals};
use crate::value::Atom;

/// followed by dereference or double-free, while killing reassigned stack slots/offsets).
pub(crate) fn emit_post_call_reachability(ctx: &FnCtx<'_>, store: &mut FactStore) {
    let mid = ctx.mid;
    let fn_addr = mid.entry_addr;
    // Collect `free`-family calls and general calls with their primary argument values.
    struct CallSiteInfo {
        bb: BlockId,
        eff_pos: usize,
        site: Address,
        norm: String,
        args_vals: Vec<BTreeSet<ValueId>>,
        is_null_arg0: bool,
    }
    let mut calls = Vec::new();
    for (&bb, block) in &mid.blocks {
        for (pos, &eid) in block.effects.iter().enumerate() {
            if let Some(EffectOp::Call { target, args, .. }) = mid.effects.get(eid.index()) {
                let site = mid
                    .origin_addrs
                    .get(eid.index())
                    .copied()
                    .flatten()
                    .unwrap_or_else(|| block.origin_range.start_addr());
                let (raw, _, _) = ctx.resolve_call_target(target, site);
                let norm = normalize_callee_name(&raw);
                let args_vals: Vec<BTreeSet<ValueId>> =
                    args.iter().map(|&a| collect_direct_vals(mid, a)).collect();
                let is_null_arg0 = args
                    .first()
                    .is_some_and(|&a| ctx.eval_const(a, 0) == Some(0));
                calls.push(CallSiteInfo {
                    bb,
                    eff_pos: pos,
                    site,
                    norm,
                    args_vals,
                    is_null_arg0,
                });
            }
        }
    }

    // Track `free(p)` forward through the CFG using a bounded worklist of `(bb, start_pos)`.
    for c in &calls {
        if c.norm != "free" || c.is_null_arg0 {
            continue;
        }
        let Some(freed_roots) = c.args_vals.first() else {
            continue;
        };
        if freed_roots.is_empty() {
            continue;
        }
        // State = (freed SSA values, freed stack slots, freed affine stack offsets).
        #[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
        struct FreedState {
            vals: BTreeSet<ValueId>,
            slots: BTreeSet<SlotId>,
            stack_offs: BTreeSet<i64>,
        }
        let mut init = FreedState {
            vals: freed_roots.clone(),
            slots: BTreeSet::new(),
            stack_offs: BTreeSet::new(),
        };
        // Include any slot/stack offset that exclusively holds one of `freed_roots`.
        for (slot, writers) in &ctx.slot_stores {
            if !writers.is_empty() && writers.is_subset(freed_roots) {
                init.slots.insert(*slot);
            }
        }
        for (&off, writers) in &ctx.stack_off_stores {
            if !writers.is_empty() && writers.is_subset(freed_roots) {
                init.stack_offs.insert(off);
            }
        }
        // Also walk same-block prior `LoadSlot`/`Load` of `freed_roots` to record originating slot.
        if let Some(block) = mid.blocks.get(&c.bb) {
            for &eid in &block.effects[..c.eff_pos] {
                match mid.effects.get(eid.index()) {
                    Some(EffectOp::LoadSlot { dst, slot, .. }) if freed_roots.contains(dst) => {
                        init.slots.insert(*slot);
                    }
                    Some(EffectOp::Load { dst, addr, .. }) if freed_roots.contains(dst) => {
                        if let Some(off) = ctx.eval_sp_offset(*addr, 0) {
                            init.stack_offs.insert(off);
                        }
                    }
                    Some(EffectOp::Assign { dst, expr }) if freed_roots.contains(dst) => {
                        for v in collect_direct_vals(mid, *expr) {
                            init.vals.insert(v);
                        }
                    }
                    _ => {}
                }
            }
        }
        // In SSA, pointer-preserving interior aliases (e.g. CSE/GVN-hoisted `p->field` /
        // `PtrSub(p, 4)`) defined *before* `free(p)` still point into the freed object.
        for _iter in 0..4 {
            let mut added = false;
            for eff in &mid.effects {
                if let EffectOp::Assign { dst, expr } = eff
                    && !init.vals.contains(dst)
                    && expr_references_any(mid, *expr, &init.vals)
                    && is_pointer_preserving(mid, *expr)
                {
                    init.vals.insert(*dst);
                    added = true;
                }
            }
            if !added {
                break;
            }
        }

        const MAX_TRACKED_PATH: usize = 9;
        const MAX_UAF_STEPS: usize = 2_048;
        let mut visited_entries: FastSet<(BlockId, usize, Option<BlockId>, FreedState)> =
            new_fast_set();
        let mut queue: VecDeque<(BlockId, usize, FreedState, Vec<BlockId>)> = VecDeque::new();
        queue.push_back((c.bb, c.eff_pos + 1, init, vec![c.bb]));
        let mut steps = 0usize;
        let mut truncated = false;

        while let Some((bb, start_pos, mut st, path)) = queue.pop_front() {
            let Some(block) = mid.blocks.get(&bb) else {
                continue;
            };
            // Preserve the immediate predecessor on indirect tail-call blocks so multiple
            // distinct callers jumping into a shared PLT stub are each checked independently.
            let prev_key = if matches!(block.term, Terminator::Indirect(_)) {
                path.len().checked_sub(2).map(|i| path[i])
            } else {
                None
            };
            if !visited_entries.insert((bb, start_pos, prev_key, st.clone())) {
                continue;
            }
            steps += 1;
            if steps > MAX_UAF_STEPS {
                truncated = true;
                break;
            }
            for phi in &block.phis {
                if start_pos == 0 && phi.incoming.iter().any(|(_, v)| st.vals.contains(v)) {
                    st.vals.insert(phi.dst);
                }
            }
            for &eid in block.effects.iter().skip(start_pos) {
                let Some(eff) = mid.effects.get(eid.index()) else {
                    continue;
                };
                let site = mid
                    .origin_addrs
                    .get(eid.index())
                    .copied()
                    .flatten()
                    .unwrap_or_else(|| block.origin_range.start_addr());
                match eff {
                    EffectOp::Assign { dst, expr } => {
                        if expr_references_any(mid, *expr, &st.vals)
                            && is_pointer_preserving(mid, *expr)
                        {
                            st.vals.insert(*dst);
                        } else {
                            st.vals.remove(dst);
                        }
                    }
                    EffectOp::StoreSlot { slot, val, .. } => {
                        if expr_references_any(mid, *val, &st.vals)
                            && is_pointer_preserving(mid, *val)
                        {
                            st.slots.insert(*slot);
                        } else {
                            // Reassignment to a fresh/non-freed value kills the slot!
                            st.slots.remove(slot);
                        }
                    }
                    EffectOp::LoadSlot { dst, slot, .. } => {
                        if st.slots.contains(slot) {
                            st.vals.insert(*dst);
                        } else {
                            st.vals.remove(dst);
                        }
                    }
                    EffectOp::Load { dst, addr, .. } => {
                        if let Some(off) = ctx.eval_sp_offset(*addr, 0) {
                            if st.stack_offs.contains(&off) {
                                st.vals.insert(*dst);
                            } else {
                                st.vals.remove(dst);
                            }
                        } else if let Some(v) = first_matching_val(mid, *addr, &st.vals) {
                            let _u = store.insert_fact(
                                "use_after_call",
                                vec![
                                    Atom::Addr(fn_addr),
                                    Atom::Addr(c.site),
                                    Atom::Str("free".to_string()),
                                    Atom::Addr(site),
                                    Atom::Str("load".to_string()),
                                    Atom::Uint(u128::from(v.0)),
                                ],
                            );
                        }
                    }
                    EffectOp::Store { addr, val, .. } => {
                        if let Some(off) = ctx.eval_sp_offset(*addr, 0) {
                            if expr_references_any(mid, *val, &st.vals)
                                && is_pointer_preserving(mid, *val)
                            {
                                st.stack_offs.insert(off);
                            } else {
                                st.stack_offs.remove(&off);
                            }
                        } else if let Some(v) = first_matching_val(mid, *addr, &st.vals) {
                            let _u = store.insert_fact(
                                "use_after_call",
                                vec![
                                    Atom::Addr(fn_addr),
                                    Atom::Addr(c.site),
                                    Atom::Str("free".to_string()),
                                    Atom::Addr(site),
                                    Atom::Str("store".to_string()),
                                    Atom::Uint(u128::from(v.0)),
                                ],
                            );
                        }
                    }
                    EffectOp::Call {
                        target, args, rets, ..
                    } => {
                        let (raw2, _, _) = ctx.resolve_call_target(target, site);
                        let norm2 = normalize_callee_name(&raw2);
                        for &a in args {
                            if let Some(v) = first_matching_val(mid, a, &st.vals) {
                                let _cc = store.insert_fact(
                                    "call_after_call",
                                    vec![
                                        Atom::Addr(fn_addr),
                                        Atom::Addr(c.site),
                                        Atom::Str("free".to_string()),
                                        Atom::Addr(site),
                                        Atom::Str(norm2.clone()),
                                        Atom::Uint(u128::from(v.0)),
                                    ],
                                );
                                let kind = if norm2 == "free" {
                                    "double_free"
                                } else {
                                    "call_arg"
                                };
                                let _u = store.insert_fact(
                                    "use_after_call",
                                    vec![
                                        Atom::Addr(fn_addr),
                                        Atom::Addr(c.site),
                                        Atom::Str("free".to_string()),
                                        Atom::Addr(site),
                                        Atom::Str(kind.to_string()),
                                        Atom::Uint(u128::from(v.0)),
                                    ],
                                );
                            }
                        }
                        for &r in rets {
                            st.vals.remove(&r);
                        }
                    }
                    EffectOp::CallOther { .. } | EffectOp::Nop => {}
                }
            }
            if let Terminator::Indirect(target_expr) = &block.term
                && let Some((raw2, _)) =
                    ctx.resolve_tail_call(*target_expr, block.origin_range.start_addr())
            {
                let norm2 = normalize_callee_name(&raw2);
                let tail_site = block.origin_range.start_addr();
                let abi_args = ctx.latest_abi_arg_exprs(bb);
                let matched_val = abi_args
                    .get(&0)
                    .and_then(|&a0| first_matching_val(mid, a0, &st.vals));
                let fallback_free = norm2 == "free"
                    && !abi_args.contains_key(&0)
                    && !st.vals.is_empty()
                    && ctx.tail_free_is_double(c.site, &path);
                if let Some(v) = matched_val.or_else(|| {
                    if fallback_free {
                        st.vals.iter().next().copied()
                    } else {
                        None
                    }
                }) {
                    let _cc = store.insert_fact(
                        "call_after_call",
                        vec![
                            Atom::Addr(fn_addr),
                            Atom::Addr(c.site),
                            Atom::Str("free".to_string()),
                            Atom::Addr(tail_site),
                            Atom::Str(norm2.clone()),
                            Atom::Uint(u128::from(v.0)),
                        ],
                    );
                    let kind = if norm2 == "free" {
                        "double_free"
                    } else {
                        "call_arg"
                    };
                    let _u = store.insert_fact(
                        "use_after_call",
                        vec![
                            Atom::Addr(fn_addr),
                            Atom::Addr(c.site),
                            Atom::Str("free".to_string()),
                            Atom::Addr(tail_site),
                            Atom::Str(kind.to_string()),
                            Atom::Uint(u128::from(v.0)),
                        ],
                    );
                }
            }
            if !st.vals.is_empty() || !st.slots.is_empty() || !st.stack_offs.is_empty() {
                for succ in block.term.successors() {
                    let succ_prev = if mid
                        .blocks
                        .get(&succ)
                        .is_some_and(|b| matches!(b.term, Terminator::Indirect(_)))
                    {
                        Some(bb)
                    } else {
                        None
                    };
                    if !visited_entries.contains(&(succ, 0, succ_prev, st.clone())) {
                        let mut next_path = path.clone();
                        if next_path.len() < MAX_TRACKED_PATH {
                            next_path.push(succ);
                        }
                        queue.push_back((succ, 0, st.clone(), next_path));
                    }
                }
            }
        }
        if truncated {
            let _tr = store.insert_fact(
                "analysis_truncated",
                vec![
                    Atom::Addr(fn_addr),
                    Atom::Addr(c.site),
                    Atom::Str("uaf_reachability".to_string()),
                    Atom::Uint(MAX_UAF_STEPS as u128),
                ],
            );
        }
    }

    // Also emit general `call_after_call` for any two calls sharing a non-constant arg/ret value
    // within the same block (deterministic, bounded).
    let mut by_bb: FastMap<BlockId, Vec<&CallSiteInfo>> = new_fast_map();
    for c in &calls {
        by_bb.entry(c.bb).or_default().push(c);
    }
    for list in by_bb.values() {
        for (i, c1) in list.iter().enumerate() {
            for c2 in list.iter().skip(i + 1) {
                for a1 in &c1.args_vals {
                    for a2 in &c2.args_vals {
                        if let Some(&shared) = a1.intersection(a2).next() {
                            let _cc = store.insert_fact(
                                "call_after_call",
                                vec![
                                    Atom::Addr(fn_addr),
                                    Atom::Addr(c1.site),
                                    Atom::Str(c1.norm.clone()),
                                    Atom::Addr(c2.site),
                                    Atom::Str(c2.norm.clone()),
                                    Atom::Uint(u128::from(shared.0)),
                                ],
                            );
                        }
                    }
                }
            }
        }
    }
}

fn expr_references_any(mid: &MidFunc, root: ExprId, set: &BTreeSet<ValueId>) -> bool {
    first_matching_val(mid, root, set).is_some()
}

fn first_matching_val(mid: &MidFunc, root: ExprId, set: &BTreeSet<ValueId>) -> Option<ValueId> {
    let vals = collect_direct_vals(mid, root);
    vals.intersection(set).next().copied()
}

fn is_pointer_preserving(mid: &MidFunc, root: ExprId) -> bool {
    match mid.exprs.get(root.index()) {
        Some(PureExpr::Value(_))
        | Some(PureExpr::PtrSub { .. })
        | Some(PureExpr::PtrAdd { .. })
        | Some(PureExpr::FieldAccess { .. }) => true,
        Some(PureExpr::Cast { kind, .. }) => matches!(
            kind,
            CastKind::Bitcast | CastKind::IntToPtr | CastKind::PtrToInt | CastKind::ZExt
        ),
        Some(PureExpr::Binary {
            op: BinaryOp::Add | BinaryOp::Sub,
            ..
        }) => true,
        _ => false,
    }
}
