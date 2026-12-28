//! Iterative liveness analysis, `Cover` interference coalescing into [`HighVar`]s,
//! and `Implied` vs. `Explicit` expression folding classification.

use std::collections::BTreeSet;

use gndli_core::{BlockId, FastMap, FastSet, LocalBitSet, new_fast_map, new_fast_set};

use crate::dom::DomTree;
use crate::error::IrError;
use crate::ir::{
    EffectId, EffectOp, HighVar, HighVarId, InferredType, MidFunc, PureExpr, SlotId, ValueId,
    ValueOrigin, ValuePlacement,
};
use crate::opt::collect_expr_vals;

/// Summary statistics returned by [`merge_variables`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MergeStats {
    /// Total [`HighVar`] groups created.
    pub high_vars: usize,
    /// Number of SSA values coalesced into a multi-member [`HighVar`].
    pub merged_values: usize,
    /// Number of SSA values marked [`ValuePlacement::Implied`].
    pub implied_values: usize,
    /// Number of SSA values marked [`ValuePlacement::Explicit`].
    pub explicit_values: usize,
}

/// Per-block SSA liveness sets.
#[derive(Clone, Debug, Default)]
pub struct Liveness {
    /// Values live at entry of each block (immediately after phis).
    pub live_in: std::collections::BTreeMap<BlockId, BTreeSet<ValueId>>,
    /// Values live at exit of each block (before outgoing phi edges).
    pub live_out: std::collections::BTreeMap<BlockId, BTreeSet<ValueId>>,
}

/// Compute iterative backward liveness over all reachable blocks of `func`.
#[must_use]
pub fn compute_liveness(func: &MidFunc) -> Liveness {
    let dom = DomTree::compute(func);
    let mut live_in: FastMap<BlockId, FastSet<ValueId>> = new_fast_map();
    let mut live_out: FastMap<BlockId, FastSet<ValueId>> = new_fast_map();

    for &bb in &dom.rpo {
        live_in.insert(bb, new_fast_set());
        live_out.insert(bb, new_fast_set());
    }

    // Precompute per-block `use_before_def` and `defs` (excluding phis, handled on edges).
    let mut blk_use: FastMap<BlockId, FastSet<ValueId>> = new_fast_map();
    let mut blk_def: FastMap<BlockId, FastSet<ValueId>> = new_fast_map();
    for &bb in &dom.rpo {
        let block = &func.blocks[&bb];
        let mut uses = new_fast_set();
        let mut defs = new_fast_set();
        for phi in &block.phis {
            let _ins = defs.insert(phi.dst);
        }
        for &eid in &block.effects {
            let eff = &func.effects[eid.index()];
            let mut ev = BTreeSet::new();
            eff.for_each_expr(|e| collect_expr_vals(func, e, &mut ev));
            for v in ev {
                if !defs.contains(&v) {
                    let _ins = uses.insert(v);
                }
            }
            eff.for_each_def(|d| {
                let _ins = defs.insert(d);
            });
        }
        let mut tv = BTreeSet::new();
        block
            .term
            .for_each_expr(|e| collect_expr_vals(func, e, &mut tv));
        for v in tv {
            if !defs.contains(&v) {
                let _ins = uses.insert(v);
            }
        }
        blk_use.insert(bb, uses);
        blk_def.insert(bb, defs);
    }

    let postorder: Vec<BlockId> = dom.rpo.iter().rev().copied().collect();
    let mut changed = true;
    while changed {
        changed = false;
        for &bb in &postorder {
            let mut new_out = new_fast_set();
            let block = &func.blocks[&bb];
            for succ in block.term.successors() {
                if let Some(s_in) = live_in.get(&succ) {
                    for &v in s_in {
                        let _ins = new_out.insert(v);
                    }
                }
                if let Some(sb) = func.blocks.get(&succ) {
                    for phi in &sb.phis {
                        for &(pred, iv) in &phi.incoming {
                            if pred == bb {
                                let _ins = new_out.insert(iv);
                            }
                        }
                    }
                }
            }
            let mut new_in = blk_use[&bb].clone();
            let defs = &blk_def[&bb];
            for &v in &new_out {
                if !defs.contains(&v) {
                    let _ins = new_in.insert(v);
                }
            }
            if live_out.get(&bb) != Some(&new_out) {
                live_out.insert(bb, new_out);
                changed = true;
            }
            if live_in.get(&bb) != Some(&new_in) {
                live_in.insert(bb, new_in);
                changed = true;
            }
        }
    }

    Liveness {
        live_in: live_in
            .into_iter()
            .map(|(k, v)| (k, v.into_iter().collect()))
            .collect(),
        live_out: live_out
            .into_iter()
            .map(|(k, v)| (k, v.into_iter().collect()))
            .collect(),
    }
}

/// Coalesce non-interfering SSA values into [`HighVar`]s and classify values as
/// [`ValuePlacement::Implied`] or [`ValuePlacement::Explicit`].
pub fn merge_variables(func: &mut MidFunc) -> Result<MergeStats, IrError> {
    func.high_vars.clear();
    for info in &mut func.values {
        info.high_var = None;
        info.placement = ValuePlacement::Explicit;
    }
    for slot in &mut func.slots {
        slot.high_var = None;
    }

    let dom = DomTree::compute(func);
    let liveness = compute_liveness(func);

    // Collect active SSA values and build exact program-point `Cover` interference graph.
    let mut active_vals: FastSet<ValueId> = new_fast_set();
    for &p in &func.params {
        let _ins = active_vals.insert(p);
    }
    for &r in &func.returns {
        let _ins = active_vals.insert(r);
    }
    let mut interf: FastMap<ValueId, FastSet<ValueId>> = new_fast_map();
    let add_edge = |g: &mut FastMap<ValueId, FastSet<ValueId>>, a: ValueId, b: ValueId| {
        if a != b {
            let _i1 = g.entry(a).or_default().insert(b);
            let _i2 = g.entry(b).or_default().insert(a);
        }
    };

    for &bb in &dom.rpo {
        let block = &func.blocks[&bb];
        let mut live = liveness.live_out.get(&bb).cloned().unwrap_or_default();
        for &v in &live {
            let _ins = active_vals.insert(v);
        }
        let mut tv = BTreeSet::new();
        block
            .term
            .for_each_expr(|e| collect_expr_vals(func, e, &mut tv));
        for v in tv {
            let _ins_l = live.insert(v);
            let _ins_a = active_vals.insert(v);
        }
        for &eid in block.effects.iter().rev() {
            let eff = &func.effects[eid.index()];
            let mut defs = Vec::new();
            eff.for_each_def(|d| {
                defs.push(d);
                let _ins_a = active_vals.insert(d);
            });
            for &d in &defs {
                for &l in &live {
                    add_edge(&mut interf, d, l);
                }
            }
            for &d in &defs {
                let _rem = live.remove(&d);
            }
            let mut uv = BTreeSet::new();
            eff.for_each_expr(|e| collect_expr_vals(func, e, &mut uv));
            for v in uv {
                let _ins_l = live.insert(v);
                let _ins_a = active_vals.insert(v);
            }
        }
        // Phis are defined simultaneously at block entry; their destinations mutually interfere.
        let phi_dsts: Vec<ValueId> = block.phis.iter().map(|p| p.dst).collect();
        for &d in &phi_dsts {
            let _ins_a = active_vals.insert(d);
            for &l in &live {
                add_edge(&mut interf, d, l);
            }
            for &other in &phi_dsts {
                add_edge(&mut interf, d, other);
            }
        }
    }

    // Union-Find with group-level interference check.
    let mut uf = MergeUf::new(&active_vals);
    let try_merge = |func: &MidFunc, a: ValueId, b: ValueId, uf: &mut MergeUf| {
        if !active_vals.contains(&a) || !active_vals.contains(&b) {
            return;
        }
        if func.values[a.index()].bits != func.values[b.index()].bits {
            return;
        }
        let ra = uf.find(a);
        let rb = uf.find(b);
        if ra == rb {
            return;
        }
        // Check no member of ra interferes with any member of rb.
        let ma = &uf.members[&ra];
        let mb = &uf.members[&rb];
        for &va in ma {
            if let Some(adj) = interf.get(&va)
                && mb.iter().any(|vb| adj.contains(vb))
            {
                return;
            }
        }
        uf.union(ra, rb);
    };

    // 1. Required merges: phi result & incoming operands, and slot-linked values.
    //    Compute live-used values so dead phis never coalesce unrelated register lifetimes, and
    //    avoid coalescing pointer vs scalar (or distinct pointer types) across phis/slots/copies.
    let mut referenced_vals: FastSet<ValueId> = new_fast_set();
    for &r in &func.returns {
        let _ins = referenced_vals.insert(r);
    }
    let mut const_zero_vals: FastSet<ValueId> = new_fast_set();
    for &bb in &dom.rpo {
        let block = &func.blocks[&bb];
        for phi in &block.phis {
            for &(_, iv) in &phi.incoming {
                if iv != phi.dst {
                    let _ins = referenced_vals.insert(iv);
                }
            }
        }
        for &eid in &block.effects {
            let eff = &func.effects[eid.index()];
            if let EffectOp::Assign { dst, expr } = *eff
                && matches!(func.exprs[expr.index()], PureExpr::Const { value: 0, .. })
            {
                let _ins = const_zero_vals.insert(dst);
            }
            let mut ev = BTreeSet::new();
            eff.for_each_expr(|e| collect_expr_vals(func, e, &mut ev));
            referenced_vals.extend(ev);
        }
        let mut tv = BTreeSet::new();
        block
            .term
            .for_each_expr(|e| collect_expr_vals(func, e, &mut tv));
        referenced_vals.extend(tv);
    }

    let group_distinct_ptr = |func: &MidFunc, a: ValueId, b: ValueId, uf: &mut MergeUf| {
        let ra = uf.find(a);
        let rb = uf.find(b);
        let is_ptr =
            |t: &InferredType| matches!(t, InferredType::Ptr(_) | InferredType::Concrete(_));
        for &va in &uf.members[&ra] {
            let ta = &func.values[va.index()].ty;
            if !is_ptr(ta) {
                continue;
            }
            for &vb in &uf.members[&rb] {
                let tb = &func.values[vb.index()].ty;
                if is_ptr(tb) && ta != tb {
                    return true;
                }
            }
        }
        false
    };

    let param_set: FastSet<ValueId> = func.params.iter().copied().collect();
    let is_param_group = |v: ValueId, uf: &mut MergeUf| {
        let r = uf.find(v);
        uf.members[&r].iter().any(|m| param_set.contains(m))
    };
    let group_ptr_mismatch = |func: &MidFunc, a: ValueId, b: ValueId, uf: &mut MergeUf| {
        let ra = uf.find(a);
        let rb = uf.find(b);
        let is_non_null_scalar = |m: &ValueId| {
            !const_zero_vals.contains(m)
                && matches!(
                    func.values[m.index()].ty,
                    InferredType::Int { .. }
                        | InferredType::Uint(_)
                        | InferredType::Sint(_)
                        | InferredType::Float(_)
                        | InferredType::Bool
                )
        };
        let a_ptr = uf.members[&ra].iter().any(|m| {
            matches!(
                func.values[m.index()].ty,
                InferredType::Ptr(_) | InferredType::Concrete(_)
            )
        });
        let b_ptr = uf.members[&rb].iter().any(|m| {
            matches!(
                func.values[m.index()].ty,
                InferredType::Ptr(_) | InferredType::Concrete(_)
            )
        });
        let a_scalar = uf.members[&ra].iter().any(is_non_null_scalar);
        let b_scalar = uf.members[&rb].iter().any(is_non_null_scalar);
        (a_ptr && b_scalar) || (b_ptr && a_scalar)
    };

    let mut slot_vals: std::collections::BTreeMap<SlotId, Vec<ValueId>> =
        std::collections::BTreeMap::new();
    for &bb in &dom.rpo {
        let block = &func.blocks[&bb];
        for phi in &block.phis {
            if !referenced_vals.contains(&phi.dst) {
                continue;
            }
            for &(_, iv) in &phi.incoming {
                if !group_ptr_mismatch(func, phi.dst, iv, &mut uf)
                    && !group_distinct_ptr(func, phi.dst, iv, &mut uf)
                {
                    try_merge(func, phi.dst, iv, &mut uf);
                }
            }
        }
        for &eid in &block.effects {
            match func.effects[eid.index()] {
                EffectOp::LoadSlot { dst, slot, .. } => {
                    slot_vals.entry(slot).or_default().push(dst);
                }
                EffectOp::StoreSlot { slot, val, .. } => {
                    if let PureExpr::Value(v) = func.exprs[val.index()] {
                        slot_vals.entry(slot).or_default().push(v);
                    }
                }
                _ => {}
            }
        }
    }

    for vals in slot_vals.values() {
        for win in vals.windows(2) {
            if !group_ptr_mismatch(func, win[0], win[1], &mut uf)
                && !group_distinct_ptr(func, win[0], win[1], &mut uf)
            {
                try_merge(func, win[0], win[1], &mut uf);
            }
        }
    }

    // 2. Speculative merges: `Assign` copies (`dst = Value(src)`).
    for &bb in &dom.rpo {
        for &eid in &func.blocks[&bb].effects {
            if let EffectOp::Assign { dst, expr } = func.effects[eid.index()]
                && let PureExpr::Value(src) = func.exprs[expr.index()]
            {
                let dst_p = is_param_group(dst, &mut uf);
                let src_p = is_param_group(src, &mut uf);
                if (dst_p || src_p)
                    && (matches!(func.values[dst.index()].origin, ValueOrigin::CallRet { .. })
                        || matches!(func.values[src.index()].origin, ValueOrigin::CallRet { .. }))
                {
                    continue;
                }
                if !group_ptr_mismatch(func, dst, src, &mut uf)
                    && !group_distinct_ptr(func, dst, src, &mut uf)
                {
                    try_merge(func, dst, src, &mut uf);
                }
            }
        }
    }

    // 3. Speculative merges: matching `(name_hint, ty)` with non-overlapping covers.
    //    Skip single-use same-block `Assign`/`Load`/`LoadSlot` definitions (and values read inside
    //    their span) so unrelated lifetime reuse cannot clobber `Implied` expression inlining.
    //    Also never speculatively merge formal parameters, `CallRet`s, or `Ptr` vs scalar values
    //    just because they shared an architectural register (e.g. `argc` and `malloc` in `a0`).
    let protected_implied = find_single_use_span_values(func, &dom);
    let mut by_hint: std::collections::BTreeMap<(String, u16), Vec<ValueId>> =
        std::collections::BTreeMap::new();
    for &v in &active_vals {
        if protected_implied.contains(&v) {
            continue;
        }
        if is_param_group(v, &mut uf)
            || matches!(
                func.values[v.index()].origin,
                ValueOrigin::Param(_) | ValueOrigin::CallRet { .. }
            )
        {
            continue;
        }
        if let Some(ref hint) = func.values[v.index()].name_hint {
            by_hint
                .entry((hint.clone(), func.values[v.index()].bits))
                .or_default()
                .push(v);
        }
    }
    for vals in by_hint.values_mut() {
        vals.sort_unstable();
        if let Some(&first) = vals.first() {
            for &other in &vals[1..] {
                if groups_same_concrete_scalar(func, first, other, &mut uf) {
                    try_merge(func, first, other, &mut uf);
                }
            }
        }
    }

    // Materialize `HighVar`s in deterministic order.
    let ret_set: FastSet<ValueId> = func.returns.iter().copied().collect();
    let mut val_to_slot: FastMap<ValueId, SlotId> = new_fast_map();
    for (&slot, vals) in &slot_vals {
        for &v in vals {
            val_to_slot.entry(v).or_insert(slot);
        }
    }

    let mut roots: Vec<ValueId> = uf.members.keys().copied().collect();
    roots.sort_unstable();
    let mut merged_values = 0usize;
    for root in roots {
        let mut members = uf.members[&root].clone();
        members.sort();
        if members.len() > 1 {
            merged_values += members.len();
        }
        let hv_id = HighVarId(func.high_vars.len() as u32);
        let bits = func.values[members[0].index()].bits;
        let name_hint = members
            .iter()
            .find_map(|v| func.values[v.index()].name_hint.clone());
        let ty = pick_high_var_type(func, &members, &const_zero_vals);
        let slot = members.iter().find_map(|v| val_to_slot.get(v).copied());
        let is_param = members.iter().any(|v| param_set.contains(v));
        let is_return = members.iter().any(|v| ret_set.contains(v));

        for &m in &members {
            func.values[m.index()].high_var = Some(hv_id);
        }
        if let Some(sid) = slot {
            func.slots[sid.index()].high_var = Some(hv_id);
        }
        func.high_vars.push(HighVar {
            id: hv_id,
            name_hint,
            bits,
            ty,
            members,
            slot,
            is_param,
            is_return,
        });
    }

    // 4. Mark `Implied` vs `Explicit` placement.
    let (implied_values, explicit_values) = mark_implied_values(func, &dom, &param_set, &ret_set);

    Ok(MergeStats {
        high_vars: func.high_vars.len(),
        merged_values,
        implied_values,
        explicit_values,
    })
}

fn mark_implied_values(
    func: &mut MidFunc,
    dom: &DomTree,
    param_set: &FastSet<ValueId>,
    ret_set: &FastSet<ValueId>,
) -> (usize, usize) {
    #[derive(Clone, Copy)]
    enum UseSite {
        Effect(BlockId, usize),
        Term(BlockId),
        Phi,
    }

    let mut def_site: FastMap<ValueId, (BlockId, usize, EffectId)> = new_fast_map();
    let mut uses: FastMap<ValueId, Vec<UseSite>> = new_fast_map();

    for &bb in &dom.rpo {
        let block = &func.blocks[&bb];
        for phi in &block.phis {
            for &(_, iv) in &phi.incoming {
                uses.entry(iv).or_default().push(UseSite::Phi);
            }
        }
        for (idx, &eid) in block.effects.iter().enumerate() {
            let eff = &func.effects[eid.index()];
            let mut uv = Vec::new();
            eff.for_each_expr(|e| collect_expr_val_occurrences(func, e, &mut uv));
            for v in uv {
                uses.entry(v).or_default().push(UseSite::Effect(bb, idx));
            }
            eff.for_each_def(|d| {
                def_site.insert(d, (bb, idx, eid));
            });
        }
        let mut tv = Vec::new();
        block
            .term
            .for_each_expr(|e| collect_expr_val_occurrences(func, e, &mut tv));
        for v in tv {
            uses.entry(v).or_default().push(UseSite::Term(bb));
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
    enum StorageKey {
        Hv(HighVarId),
        Val(ValueId),
        Slot(SlotId),
    }

    let val_key = |func: &MidFunc, v: ValueId| -> StorageKey {
        match func.values[v.index()].high_var {
            Some(hv) => StorageKey::Hv(hv),
            None => StorageKey::Val(v),
        }
    };

    let mut implied = 0usize;
    let mut explicit = 0usize;
    let mut visited_vals = LocalBitSet::new();

    // Process each block in forward effect order so every earlier `Implied` `Assign` in the
    // same block already has its transitive explicit operand support computed.
    for &bb in &dom.rpo {
        let eff_ids: Vec<EffectId> = func.blocks[&bb].effects.clone();
        // Precompute storage locations written by each effect index in `bb`.
        let mut eff_writes: Vec<FastSet<StorageKey>> = Vec::with_capacity(eff_ids.len());
        for &eid in &eff_ids {
            let mut ws = new_fast_set();
            let eff = &func.effects[eid.index()];
            eff.for_each_def(|d| {
                let _ins = ws.insert(val_key(func, d));
            });
            if let EffectOp::StoreSlot { slot, .. } = *eff {
                let _ins_s = ws.insert(StorageKey::Slot(slot));
                if let Some(hv) = func.slots[slot.index()].high_var {
                    let _ins_h = ws.insert(StorageKey::Hv(hv));
                }
            }
            eff_writes.push(ws);
        }

        // Map each `Implied` value (Assign, Load, or LoadSlot) to the transitive explicit
        // storage locations and memory/slot dependencies its expanded expression reads when
        // deferred to its single use site.
        struct ImpliedDep {
            support: BTreeSet<StorageKey>,
            reads_mem: bool,
            reads_slots: BTreeSet<SlotId>,
            depth: usize,
        }
        /// Cap transitive expanded expression depth well below `gndli-decomp`'s lowering recursion
        /// cap so an implied `Assign`/`Load` is never dropped while its expansion is truncated to
        /// an unassigned zero-initialized local (e.g. long unrolled hashes).
        const MAX_IMPLIED_EXPR_DEPTH: usize = 28;
        let mut depth_memo: FastMap<crate::ExprId, usize> = new_fast_map();
        fn expr_expanded_depth(
            func: &MidFunc,
            root: crate::ExprId,
            deps: &FastMap<ValueId, ImpliedDep>,
            memo: &mut FastMap<crate::ExprId, usize>,
            d: usize,
        ) -> usize {
            if d > MAX_IMPLIED_EXPR_DEPTH {
                return MAX_IMPLIED_EXPR_DEPTH + 1;
            }
            if let Some(&cached) = memo.get(&root) {
                return cached;
            }
            let Some(e) = func.exprs.get(root.index()) else {
                return 0;
            };
            let res = if let PureExpr::Value(u) = e {
                deps.get(u).map_or(0, |s| s.depth.saturating_add(1))
            } else {
                let mut best = 0usize;
                e.for_each_child(|c| {
                    let cd = expr_expanded_depth(func, c, deps, memo, d + 1).saturating_add(1);
                    if cd > best {
                        best = cd;
                    }
                });
                best
            };
            if res <= MAX_IMPLIED_EXPR_DEPTH {
                memo.insert(root, res);
            }
            res
        }
        let mut implied_deps: FastMap<ValueId, ImpliedDep> = new_fast_map();
        let term_is_ret = matches!(func.blocks[&bb].term, crate::ir::Terminator::Return(_));

        for (def_idx, &eid) in eff_ids.iter().enumerate() {
            let mut defs = Vec::new();
            func.effects[eid.index()].for_each_def(|d| defs.push(d));
            for v in defs {
                if !visited_vals.insert(v.index()) {
                    continue;
                }
                if param_set.contains(&v)
                    || matches!(
                        func.values[v.index()].origin,
                        ValueOrigin::Param(_) | ValueOrigin::LiveIn(_) | ValueOrigin::Phi(_)
                    )
                {
                    explicit += 1;
                    continue;
                }
                let Some(u_list) = uses.get(&v) else {
                    explicit += 1;
                    continue;
                };
                if u_list.len() != 1 {
                    explicit += 1;
                    continue;
                }
                let (use_bb, use_idx, is_ret_term_use) = match u_list[0] {
                    UseSite::Effect(b, i) => (b, i, false),
                    UseSite::Term(b) => (b, eff_ids.len(), term_is_ret && b == bb),
                    UseSite::Phi => {
                        explicit += 1;
                        continue;
                    }
                };
                if use_bb != bb || use_idx <= def_idx {
                    explicit += 1;
                    continue;
                }
                // Allow `ret_set` values to inline directly into their own `Return(expr)` (or
                // same-block use) when not escaping via another return block.
                if ret_set.contains(&v) && !is_ret_term_use {
                    explicit += 1;
                    continue;
                }

                // Collect transitive explicit storage & memory/slot dependencies.
                let mut direct_vals = Vec::new();
                func.effects[eid.index()]
                    .for_each_expr(|e| collect_expr_val_occurrences(func, e, &mut direct_vals));
                let mut support = BTreeSet::new();
                let mut reads_mem = false;
                let mut reads_slots = BTreeSet::new();
                for u in direct_vals {
                    if let Some(sub) = implied_deps.get(&u) {
                        support.extend(sub.support.iter().copied());
                        reads_mem |= sub.reads_mem;
                        reads_slots.extend(sub.reads_slots.iter().copied());
                    } else {
                        let _ins = support.insert(val_key(func, u));
                    }
                }
                match func.effects[eid.index()] {
                    EffectOp::Load {
                        volatile: false, ..
                    } => reads_mem = true,
                    EffectOp::LoadSlot { slot, .. } => {
                        let _ins_sl = reads_slots.insert(slot);
                        let _ins_s = support.insert(StorageKey::Slot(slot));
                        if let Some(hv) = func.slots[slot.index()].high_var {
                            let _ins_h = support.insert(StorageKey::Hv(hv));
                        }
                    }
                    _ => {}
                }

                // Guard against deferring `v` across any intervening overwrite of its transitive
                // operands, memory (if any transitive `Load`), or read slots.
                let hi = use_idx.min(eff_writes.len());
                let clobbered = eff_writes[(def_idx + 1).min(hi)..hi]
                    .iter()
                    .any(|ws| support.iter().any(|k| ws.contains(k)))
                    || (reads_mem && has_intervening_mem_write(func, bb, def_idx + 1, use_idx))
                    || reads_slots.iter().any(|&sl| {
                        has_intervening_slot_write_for(func, bb, def_idx + 1, use_idx, sl)
                    });

                let mut expanded_depth = 0usize;
                func.effects[eid.index()].for_each_expr(|e| {
                    let d = expr_expanded_depth(func, e, &implied_deps, &mut depth_memo, 0);
                    if d > expanded_depth {
                        expanded_depth = d;
                    }
                });
                let is_safe = !clobbered
                    && expanded_depth <= MAX_IMPLIED_EXPR_DEPTH
                    && match func.effects[eid.index()] {
                        EffectOp::Assign { expr, .. } => {
                            !matches!(func.exprs[expr.index()], PureExpr::Unknown { .. })
                        }
                        EffectOp::Load {
                            volatile: false, ..
                        }
                        | EffectOp::LoadSlot { .. } => true,
                        _ => false,
                    };
                if is_safe {
                    func.values[v.index()].placement = ValuePlacement::Implied;
                    implied_deps.insert(
                        v,
                        ImpliedDep {
                            support,
                            reads_mem,
                            reads_slots,
                            depth: expanded_depth,
                        },
                    );
                    depth_memo.clear();
                    implied += 1;
                } else {
                    explicit += 1;
                }
            }
        }
    }

    // Account for any remaining `def_site` values (e.g. unreachable or duplicate edge cases).
    for v in def_site.keys() {
        if !visited_vals.contains(v.index()) {
            explicit += 1;
        }
    }

    (implied, explicit)
}

fn collect_expr_val_occurrences(func: &MidFunc, root: crate::ir::ExprId, out: &mut Vec<ValueId>) {
    let mut stack = vec![root];
    let mut steps = 0usize;
    while let Some(ex) = stack.pop() {
        steps += 1;
        if steps > 4_096 {
            break;
        }
        match &func.exprs[ex.index()] {
            PureExpr::Value(v) => out.push(*v),
            other => other.for_each_child(|c| stack.push(c)),
        }
    }
}

fn has_intervening_mem_write(func: &MidFunc, bb: BlockId, start: usize, end: usize) -> bool {
    let effs = &func.blocks[&bb].effects;
    for &eid in &effs[start.min(effs.len())..end.min(effs.len())] {
        if matches!(
            func.effects[eid.index()],
            EffectOp::Store { .. } | EffectOp::Call { .. } | EffectOp::CallOther { .. }
        ) {
            return true;
        }
    }
    false
}

fn find_single_use_span_values(func: &MidFunc, dom: &DomTree) -> FastSet<ValueId> {
    let mut use_locs: FastMap<ValueId, Vec<Option<(BlockId, usize)>>> = new_fast_map();
    for &bb in &dom.rpo {
        let block = &func.blocks[&bb];
        for phi in &block.phis {
            for &(_, iv) in &phi.incoming {
                use_locs.entry(iv).or_default().push(None);
            }
        }
        for (idx, &eid) in block.effects.iter().enumerate() {
            let mut uv = Vec::new();
            func.effects[eid.index()]
                .for_each_expr(|e| collect_expr_val_occurrences(func, e, &mut uv));
            for v in uv {
                use_locs.entry(v).or_default().push(Some((bb, idx)));
            }
        }
        let mut tv = Vec::new();
        block
            .term
            .for_each_expr(|e| collect_expr_val_occurrences(func, e, &mut tv));
        for v in tv {
            use_locs
                .entry(v)
                .or_default()
                .push(Some((bb, block.effects.len())));
        }
    }
    let mut protected = new_fast_set();
    for &bb in &dom.rpo {
        let effs = &func.blocks[&bb].effects;
        for (def_idx, &eid) in effs.iter().enumerate() {
            let cand = match func.effects[eid.index()] {
                EffectOp::Assign { dst, .. }
                | EffectOp::Load {
                    dst,
                    volatile: false,
                    ..
                }
                | EffectOp::LoadSlot { dst, .. } => dst,
                _ => continue,
            };
            if let Some(locs) = use_locs.get(&cand)
                && locs.len() == 1
                && let Some((ubb, uidx)) = locs[0]
                && ubb == bb
                && uidx > def_idx
            {
                let _ins = protected.insert(cand);
                if uidx > def_idx + 1 {
                    let mut uv = Vec::new();
                    func.effects[eid.index()]
                        .for_each_expr(|e| collect_expr_val_occurrences(func, e, &mut uv));
                    protected.extend(uv);
                }
            }
        }
    }
    protected
}

fn has_intervening_slot_write_for(
    func: &MidFunc,
    bb: BlockId,
    start: usize,
    end: usize,
    target_slot: SlotId,
) -> bool {
    let effs = &func.blocks[&bb].effects;
    for &eid in &effs[start.min(effs.len())..end.min(effs.len())] {
        if let EffectOp::StoreSlot { slot, .. } = func.effects[eid.index()]
            && slot == target_slot
        {
            return true;
        }
    }
    false
}

/// Return `true` only when every member of both groups shares the exact same concrete,
/// non-pointer, non-`Unknown`, non-unconstrained-`Int` scalar type. This prevents unrelated
/// lifetimes sharing an architectural register (e.g. `r3` or `a5`) from conflating pointers with
/// scalars, distinct pointer types (`int32_t *` vs `uint8_t *`), or untyped addresses with bytes.
fn groups_same_concrete_scalar(func: &MidFunc, a: ValueId, b: ValueId, uf: &mut MergeUf) -> bool {
    let ra = uf.find(a);
    let rb = uf.find(b);
    if ra == rb {
        return false;
    }
    let Some(first) = uf.members[&ra].first() else {
        return false;
    };
    let ref_ty = &func.values[first.index()].ty;
    if !is_speculative_scalar_type(ref_ty) {
        return false;
    }
    uf.members[&ra]
        .iter()
        .chain(uf.members[&rb].iter())
        .all(|m| &func.values[m.index()].ty == ref_ty)
}

fn is_speculative_scalar_type(ty: &InferredType) -> bool {
    matches!(
        ty,
        InferredType::Bool
            | InferredType::Float(_)
            | InferredType::Sint(_)
            | InferredType::Uint(_)
            | InferredType::Int {
                signed: Some(_),
                ..
            }
    )
}

fn pick_high_var_type(
    func: &MidFunc,
    members: &[ValueId],
    const_zero_vals: &FastSet<ValueId>,
) -> InferredType {
    let has_concrete_scalar = members.iter().any(|m| {
        !const_zero_vals.contains(m)
            && matches!(
                func.values[m.index()].ty,
                InferredType::Uint(_)
                    | InferredType::Sint(_)
                    | InferredType::Float(_)
                    | InferredType::Bool
            )
    });
    let rank = |t: &InferredType| -> u8 {
        match t {
            InferredType::Void => 0,
            InferredType::Unknown(_) => 1,
            InferredType::Int { signed: None, .. } => 2,
            InferredType::Sint(_)
            | InferredType::Int {
                signed: Some(true), ..
            } => 3,
            InferredType::Uint(_)
            | InferredType::Int {
                signed: Some(false),
                ..
            } => 4,
            InferredType::Bool => 5,
            InferredType::Float(_) => 6,
            InferredType::Ptr(_) if has_concrete_scalar => 2,
            InferredType::Ptr(inner) if matches!(inner.as_ref(), InferredType::Void) => 7,
            InferredType::Ptr(inner) if matches!(inner.as_ref(), InferredType::Concrete(_)) => 9,
            InferredType::Ptr(_) => 8,
            InferredType::Concrete(_) => 10,
        }
    };
    let mut best = &func.values[members[0].index()].ty;
    let mut best_rank = rank(best);
    for &m in &members[1..] {
        let t = &func.values[m.index()].ty;
        let r = rank(t);
        if r > best_rank {
            best = t;
            best_rank = r;
        }
    }
    best.clone()
}

struct MergeUf {
    parent: FastMap<ValueId, ValueId>,
    members: FastMap<ValueId, Vec<ValueId>>,
}

impl MergeUf {
    fn new(vals: &FastSet<ValueId>) -> Self {
        let mut parent = new_fast_map();
        let mut members = new_fast_map();
        for &v in vals {
            parent.insert(v, v);
            members.insert(v, vec![v]);
        }
        Self { parent, members }
    }

    fn find(&mut self, x: ValueId) -> ValueId {
        let mut root = x;
        while let Some(&p) = self.parent.get(&root) {
            if p == root {
                break;
            }
            root = p;
        }
        let mut cur = x;
        while let Some(&p) = self.parent.get(&cur) {
            if p == root {
                break;
            }
            self.parent.insert(cur, root);
            cur = p;
        }
        root
    }

    fn union(&mut self, a: ValueId, b: ValueId) {
        let (keep, drop) = if a < b { (a, b) } else { (b, a) };
        self.parent.insert(drop, keep);
        if let Some(dropped_members) = self.members.remove(&drop)
            && let Some(kept) = self.members.get_mut(&keep)
        {
            kept.extend(dropped_members);
        }
    }
}
