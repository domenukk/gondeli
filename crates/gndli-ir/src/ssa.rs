//! Cytron et al. SSA construction, `MemorySSA` versioning, and targeted stack-slot promotion.
//!
//! Uses an explicit-stack iterative dominator-tree walk for renaming so arbitrarily deep CFGs
//! never overflow the call stack. All containers are `BTreeMap`/`BTreeSet` for determinism.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{AddrRange, BlockId, FastSet, new_fast_set};

use crate::dom::{DomTree, prune_unreachable};
use crate::error::IrError;
use crate::ir::{
    CallTarget, EffectOp, ExprId, MemVer, MidBlock, MidFunc, PhiNode, PureExpr, Terminator,
    ValueId, ValueOrigin,
};

/// Ensure `func.entry` has zero incoming CFG edges by inserting a lightweight pre-header block
/// when a back-edge targets `func.entry`.
///
/// Returns `true` if a new pre-header block was inserted.
pub fn ensure_entry_preheader(func: &mut MidFunc) -> bool {
    let has_entry_pred = func.blocks.values().any(|b| {
        let mut hits = false;
        b.term.for_each_successor(|s| {
            if s == func.entry {
                hits = true;
            }
        });
        hits
    });
    if !has_entry_pred {
        return false;
    }
    let old_entry = func.entry;
    let origin_range = func.blocks.get(&old_entry).map_or(
        AddrRange {
            space: func.entry_addr.space,
            start: func.entry_addr.offset,
            end: func.entry_addr.offset,
        },
        |b| AddrRange {
            space: b.origin_range.space,
            start: b.origin_range.start,
            end: b.origin_range.start,
        },
    );
    let max_id = func.blocks.keys().next_back().map_or(0, |id| id.0);
    let new_entry = BlockId(max_id.saturating_add(1));
    func.blocks.insert(
        new_entry,
        MidBlock {
            id: new_entry,
            phis: Vec::new(),
            mem_phi: None,
            effects: Vec::new(),
            term: Terminator::Jump(old_entry),
            origin_range,
            is_internal: true,
        },
    );
    func.entry = new_entry;
    true
}

/// Convert a pre-SSA [`MidFunc`] (where each [`ValueId`] represents an unversioned canonical
/// variable and `MemVer`s are unversioned) into full pruned/minimal SSA + `MemorySSA`.
///
/// Preserves existing [`MidFunc::params`] as entry-defined SSA versions and materializes a single
/// [`ValueOrigin::LiveIn`] entry value for any unversioned variable read before a definition.
pub fn construct_ssa(func: &mut MidFunc) -> Result<(), IrError> {
    if !func.blocks.contains_key(&func.entry) {
        return Err(IrError::MissingEntryBlock(func.entry));
    }
    let _preheader = ensure_entry_preheader(func);
    let _pruned = prune_unreachable(func);

    let dom = DomTree::compute(func);
    let rpo = dom.rpo.clone();

    // Clear any pre-existing phis before re-placing them cleanly.
    for block in func.blocks.values_mut() {
        block.phis.clear();
        block.mem_phi = None;
    }

    // Collect defining blocks for each raw variable and for memory.
    let mut def_blocks: BTreeMap<ValueId, BTreeSet<BlockId>> = BTreeMap::new();
    let mut mem_def_blocks: BTreeSet<BlockId> = BTreeSet::new();
    for &p in &func.params {
        let _ins = def_blocks.entry(p).or_default().insert(func.entry);
    }
    let _ins_mem_entry = mem_def_blocks.insert(func.entry);

    for &bb in &rpo {
        let eff_ids = func.blocks[&bb].effects.clone();
        for eid in eff_ids {
            let eff = &func.effects[eid.index()];
            eff.for_each_def(|v| {
                let _ins = def_blocks.entry(v).or_default().insert(bb);
            });
            if eff.def_mem().is_some() {
                let _ins = mem_def_blocks.insert(bb);
            }
        }
    }

    // Place value phi nodes via iterated dominance frontiers.
    let mut phi_vars: BTreeMap<BlockId, Vec<ValueId>> = BTreeMap::new();
    for (&var, defs) in &def_blocks {
        let mut has_phi: FastSet<BlockId> = new_fast_set();
        let mut ever_on_worklist: FastSet<BlockId> = defs.iter().copied().collect();
        let mut worklist: Vec<BlockId> = defs.iter().copied().collect();
        while let Some(x) = worklist.pop() {
            if let Some(df) = dom.frontiers.get(&x) {
                for &y in df {
                    if has_phi.insert(y) {
                        phi_vars.entry(y).or_default().push(var);
                        if ever_on_worklist.insert(y) {
                            worklist.push(y);
                        }
                    }
                }
            }
        }
    }
    for vars in phi_vars.values_mut() {
        vars.sort();
    }

    // Place memory phi nodes via iterated dominance frontiers (only if memory is mutated).
    let mut mem_phi_blocks: BTreeSet<BlockId> = BTreeSet::new();
    if mem_def_blocks.len() > 1
        || func.blocks.values().any(|b| {
            b.effects
                .iter()
                .any(|eid| func.effects[eid.index()].def_mem().is_some())
        })
    {
        let mut ever: FastSet<BlockId> = mem_def_blocks.iter().copied().collect();
        let mut worklist: Vec<BlockId> = mem_def_blocks.iter().copied().collect();
        while let Some(x) = worklist.pop() {
            if let Some(df) = dom.frontiers.get(&x) {
                for &y in df {
                    if mem_phi_blocks.insert(y) && ever.insert(y) {
                        worklist.push(y);
                    }
                }
            }
        }
    }

    // Seed initial placeholders for value phis and memory phis.
    for (&bb, vars) in &phi_vars {
        let block = func.blocks.get_mut(&bb).ok_or(IrError::MissingBlock {
            from: bb,
            target: bb,
        })?;
        for &raw_v in vars {
            block.phis.push(PhiNode {
                dst: raw_v,
                incoming: Vec::new(),
            });
        }
    }
    for &bb in &mem_phi_blocks {
        if let Some(block) = func.blocks.get_mut(&bb) {
            block.mem_phi = Some((MemVer(0), Vec::new()));
        }
    }

    // Reset MemVer counter and allocate fresh entry_mem.
    func.mem_versions = 1;
    func.entry_mem = MemVer(0);

    // Initialize renaming stacks: map each param raw variable to its entry Param SSA value.
    let mut val_stacks: BTreeMap<ValueId, Vec<ValueId>> = BTreeMap::new();
    let mut live_ins: BTreeMap<ValueId, ValueId> = BTreeMap::new();
    let orig_params = func.params.clone();
    let mut new_params = Vec::with_capacity(orig_params.len());
    for (idx, raw_p) in orig_params.into_iter().enumerate() {
        let mut info = func.values[raw_p.index()].clone();
        info.origin = ValueOrigin::Param(idx);
        let fresh = func.alloc_value(info);
        val_stacks.entry(raw_p).or_default().push(fresh);
        new_params.push(fresh);
    }
    func.params = new_params;

    // Ensure raw template ValueIds do not impersonate active LiveIn definitions.
    for info in &mut func.values {
        if matches!(info.origin, ValueOrigin::LiveIn(_)) {
            info.origin = ValueOrigin::Synthetic;
        }
    }

    let mut mem_stack: Vec<MemVer> = vec![func.entry_mem];

    enum Frame {
        Enter(BlockId),
        Exit {
            pushed_vals: Vec<ValueId>,
            pushed_mem: usize,
        },
    }

    let mut stack = vec![Frame::Enter(func.entry)];
    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Exit {
                pushed_vals,
                pushed_mem,
            } => {
                for _ in 0..pushed_mem {
                    let _popped = mem_stack.pop();
                }
                for raw_v in pushed_vals.into_iter().rev() {
                    if let Some(st) = val_stacks.get_mut(&raw_v) {
                        let _popped = st.pop();
                    }
                }
            }
            Frame::Enter(bb) => {
                let mut pushed_vals = Vec::new();
                let mut pushed_mem = 0usize;

                // 1. Define fresh mem_phi destination.
                if func.blocks[&bb].mem_phi.is_some() {
                    let fresh_m = func.alloc_mem();
                    if let Some((dst_m, _)) =
                        func.blocks.get_mut(&bb).and_then(|b| b.mem_phi.as_mut())
                    {
                        *dst_m = fresh_m;
                    }
                    mem_stack.push(fresh_m);
                    pushed_mem += 1;
                }

                // 2. Define fresh value phi destinations.
                let phi_count = func.blocks[&bb].phis.len();
                for i in 0..phi_count {
                    let raw_v = func.blocks[&bb].phis[i].dst;
                    let fresh = clone_value_with_origin(func, raw_v, ValueOrigin::Phi(bb));
                    if let Some(block) = func.blocks.get_mut(&bb) {
                        block.phis[i].dst = fresh;
                    }
                    val_stacks.entry(raw_v).or_default().push(fresh);
                    pushed_vals.push(raw_v);
                }

                // 3. Rename effects in program order (uses before defs).
                let eff_ids = func.blocks[&bb].effects.clone();
                for eid in eff_ids {
                    let cur_mem = *mem_stack.last().unwrap_or(&func.entry_mem);
                    let old_eff = func.effects[eid.index()].clone();
                    let new_eff = match old_eff {
                        EffectOp::Assign { dst, expr } => {
                            let new_expr = rename_expr(func, expr, &mut val_stacks, &mut live_ins);
                            let fresh =
                                clone_value_with_origin(func, dst, ValueOrigin::Effect(eid));
                            val_stacks.entry(dst).or_default().push(fresh);
                            pushed_vals.push(dst);
                            EffectOp::Assign {
                                dst: fresh,
                                expr: new_expr,
                            }
                        }
                        EffectOp::Load {
                            dst,
                            space,
                            addr,
                            size,
                            volatile,
                            ..
                        } => {
                            let new_addr = rename_expr(func, addr, &mut val_stacks, &mut live_ins);
                            let fresh =
                                clone_value_with_origin(func, dst, ValueOrigin::Effect(eid));
                            val_stacks.entry(dst).or_default().push(fresh);
                            pushed_vals.push(dst);
                            EffectOp::Load {
                                dst: fresh,
                                space,
                                addr: new_addr,
                                size,
                                mem: cur_mem,
                                volatile,
                            }
                        }
                        EffectOp::Store {
                            space,
                            addr,
                            val,
                            size,
                            volatile,
                            ..
                        } => {
                            let new_addr = rename_expr(func, addr, &mut val_stacks, &mut live_ins);
                            let new_val = rename_expr(func, val, &mut val_stacks, &mut live_ins);
                            let fresh_m = func.alloc_mem();
                            mem_stack.push(fresh_m);
                            pushed_mem += 1;
                            EffectOp::Store {
                                out_mem: fresh_m,
                                in_mem: cur_mem,
                                space,
                                addr: new_addr,
                                val: new_val,
                                size,
                                volatile,
                            }
                        }
                        EffectOp::Call {
                            target, args, rets, ..
                        } => {
                            let new_target = match target {
                                CallTarget::Direct(a) => CallTarget::Direct(a),
                                CallTarget::Indirect(e) => CallTarget::Indirect(rename_expr(
                                    func,
                                    e,
                                    &mut val_stacks,
                                    &mut live_ins,
                                )),
                            };
                            let mut new_args = Vec::with_capacity(args.len());
                            for a in args {
                                new_args.push(rename_expr(func, a, &mut val_stacks, &mut live_ins));
                            }
                            let mut new_rets = Vec::with_capacity(rets.len());
                            for (index, raw_r) in rets.into_iter().enumerate() {
                                let fresh = clone_value_with_origin(
                                    func,
                                    raw_r,
                                    ValueOrigin::CallRet { call: eid, index },
                                );
                                val_stacks.entry(raw_r).or_default().push(fresh);
                                pushed_vals.push(raw_r);
                                new_rets.push(fresh);
                            }
                            let fresh_m = func.alloc_mem();
                            mem_stack.push(fresh_m);
                            pushed_mem += 1;
                            EffectOp::Call {
                                target: new_target,
                                args: new_args,
                                rets: new_rets,
                                in_mem: cur_mem,
                                out_mem: fresh_m,
                            }
                        }
                        EffectOp::CallOther {
                            user_op, args, dst, ..
                        } => {
                            let mut new_args = Vec::with_capacity(args.len());
                            for a in args {
                                new_args.push(rename_expr(func, a, &mut val_stacks, &mut live_ins));
                            }
                            let new_dst = dst.map(|raw_d| {
                                let fresh =
                                    clone_value_with_origin(func, raw_d, ValueOrigin::Effect(eid));
                                val_stacks.entry(raw_d).or_default().push(fresh);
                                pushed_vals.push(raw_d);
                                fresh
                            });
                            let fresh_m = func.alloc_mem();
                            mem_stack.push(fresh_m);
                            pushed_mem += 1;
                            EffectOp::CallOther {
                                user_op,
                                args: new_args,
                                dst: new_dst,
                                in_mem: cur_mem,
                                out_mem: fresh_m,
                            }
                        }
                        EffectOp::StoreSlot {
                            slot,
                            offset,
                            size,
                            val,
                        } => {
                            let new_val = rename_expr(func, val, &mut val_stacks, &mut live_ins);
                            EffectOp::StoreSlot {
                                slot,
                                offset,
                                size,
                                val: new_val,
                            }
                        }
                        EffectOp::LoadSlot {
                            dst,
                            slot,
                            offset,
                            size,
                        } => {
                            let fresh =
                                clone_value_with_origin(func, dst, ValueOrigin::Effect(eid));
                            val_stacks.entry(dst).or_default().push(fresh);
                            pushed_vals.push(dst);
                            EffectOp::LoadSlot {
                                dst: fresh,
                                slot,
                                offset,
                                size,
                            }
                        }
                        EffectOp::Nop => EffectOp::Nop,
                    };
                    func.effects[eid.index()] = new_eff;
                }

                // 4. Rename terminator expressions.
                let old_term = func.blocks[&bb].term.clone();
                let new_term = rename_term(func, old_term, &mut val_stacks, &mut live_ins);
                let succs = new_term.successors();
                if let Some(block) = func.blocks.get_mut(&bb) {
                    block.term = new_term;
                }

                // 5. Populate phi incoming operands in each distinct successor.
                let cur_mem = *mem_stack.last().unwrap_or(&func.entry_mem);
                for succ in succs {
                    if let Some(vars) = phi_vars.get(&succ) {
                        let mut resolved = Vec::with_capacity(vars.len());
                        for &raw_v in vars {
                            resolved.push(resolve_val(func, raw_v, &mut val_stacks, &mut live_ins));
                        }
                        if let Some(sb) = func.blocks.get_mut(&succ) {
                            for (i, val) in resolved.into_iter().enumerate() {
                                sb.phis[i].incoming.push((bb, val));
                            }
                        }
                    }
                    if let Some((_, incoming)) =
                        func.blocks.get_mut(&succ).and_then(|b| b.mem_phi.as_mut())
                    {
                        incoming.push((bb, cur_mem));
                    }
                }

                // 6. Schedule dominator-tree children and exit pop frame.
                stack.push(Frame::Exit {
                    pushed_vals,
                    pushed_mem,
                });
                if let Some(children) = dom.children.get(&bb) {
                    for &child in children.iter().rev() {
                        stack.push(Frame::Enter(child));
                    }
                }
            }
        }
    }

    // 7. Sort phi incoming operands by ascending BlockId.
    for block in func.blocks.values_mut() {
        for phi in &mut block.phis {
            phi.incoming.sort_by_key(|(pred, _)| *pred);
            phi.incoming.dedup_by_key(|(pred, _)| *pred);
        }
        if let Some((_, ref mut incoming)) = block.mem_phi {
            incoming.sort_by_key(|(pred, _)| *pred);
            incoming.dedup_by_key(|(pred, _)| *pred);
        }
    }

    // Update func.returns from terminator Return values if populated.
    let mut ret_set: BTreeSet<ValueId> = BTreeSet::new();
    for block in func.blocks.values() {
        if let Terminator::Return(ref vals) = block.term {
            for &ex in vals {
                if let PureExpr::Value(v) = func.exprs[ex.index()] {
                    let _ins = ret_set.insert(v);
                }
            }
        }
    }
    func.returns = ret_set.into_iter().collect();

    Ok(())
}

pub use crate::ssa_slots::{promote_slots, rebuild_memory_ssa};

fn clone_value_with_origin(func: &mut MidFunc, raw: ValueId, origin: ValueOrigin) -> ValueId {
    let mut info = func.values[raw.index()].clone();
    info.origin = origin;
    func.alloc_value(info)
}

fn resolve_val(
    func: &mut MidFunc,
    raw: ValueId,
    stacks: &mut BTreeMap<ValueId, Vec<ValueId>>,
    live_ins: &mut BTreeMap<ValueId, ValueId>,
) -> ValueId {
    if let Some(&top) = stacks.get(&raw).and_then(|s| s.last()) {
        return top;
    }
    if let Some(&li) = live_ins.get(&raw) {
        return li;
    }
    let vn = func.values[raw.index()]
        .source
        .unwrap_or(gndli_core::Varnode {
            space: func.register_space,
            offset: u64::from(raw.0),
            size: u32::from(func.values[raw.index()].bits).div_ceil(8).max(1),
        });
    let li = clone_value_with_origin(func, raw, ValueOrigin::LiveIn(vn));
    live_ins.insert(raw, li);
    li
}

fn rename_expr(
    func: &mut MidFunc,
    root: ExprId,
    stacks: &mut BTreeMap<ValueId, Vec<ValueId>>,
    live_ins: &mut BTreeMap<ValueId, ValueId>,
) -> ExprId {
    // Iterative post-order rewrite returning a new ExprId whenever any descendant changed.
    let mut work: Vec<(ExprId, bool)> = vec![(root, false)];
    let mut mapped: BTreeMap<ExprId, ExprId> = BTreeMap::new();
    while let Some((id, ready)) = work.pop() {
        if mapped.contains_key(&id) {
            continue;
        }
        if !ready {
            work.push((id, true));
            for c in func.exprs[id.index()].children().into_iter().rev() {
                if !mapped.contains_key(&c) {
                    work.push((c, false));
                }
            }
            continue;
        }
        let expr = func.exprs[id.index()].clone();
        let new_id = match expr {
            PureExpr::Value(v) => {
                let rv = resolve_val(func, v, stacks, live_ins);
                if rv == v { id } else { func.value_expr(rv) }
            }
            PureExpr::Unary { op, bits, arg } => {
                let na = mapped[&arg];
                if na == arg {
                    id
                } else {
                    func.alloc_expr(PureExpr::Unary { op, bits, arg: na })
                }
            }
            PureExpr::Binary { op, bits, lhs, rhs } => {
                let nl = mapped[&lhs];
                let nr = mapped[&rhs];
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
                let nc = mapped[&cond];
                let nt = mapped[&then_val];
                let ne = mapped[&else_val];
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
                let ns = mapped[&src];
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
                let nd = mapped[&dst];
                let ns = mapped[&src];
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
                let nh = mapped[&hi];
                let nl = mapped[&lo];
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
                let ns = mapped[&src];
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
                let nb = mapped[&base];
                let ni = mapped[&index];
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
                let nb = mapped[&base];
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
                let nb = mapped[&base];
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
            PureExpr::Const { .. }
            | PureExpr::AddrOf { .. }
            | PureExpr::GlobalAddr { .. }
            | PureExpr::Unknown { .. } => id,
        };
        mapped.insert(id, new_id);
    }
    mapped[&root]
}

fn rename_term(
    func: &mut MidFunc,
    term: Terminator,
    stacks: &mut BTreeMap<ValueId, Vec<ValueId>>,
    live_ins: &mut BTreeMap<ValueId, ValueId>,
) -> Terminator {
    match term {
        Terminator::Return(vals) => Terminator::Return(
            vals.into_iter()
                .map(|e| rename_expr(func, e, stacks, live_ins))
                .collect(),
        ),
        Terminator::Jump(bb) => Terminator::Jump(bb),
        Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } => Terminator::Branch {
            cond: rename_expr(func, cond, stacks, live_ins),
            then_bb,
            else_bb,
        },
        Terminator::Switch {
            val,
            cases,
            default,
        } => Terminator::Switch {
            val: rename_expr(func, val, stacks, live_ins),
            cases,
            default,
        },
        Terminator::Indirect(t) => Terminator::Indirect(rename_expr(func, t, stacks, live_ins)),
        Terminator::Trap(msg) => Terminator::Trap(msg),
    }
}
