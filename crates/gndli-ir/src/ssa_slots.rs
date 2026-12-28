//! Targeted stack-slot SSA promotion and `MemorySSA` reconstruction helpers.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::BlockId;

use crate::dom::DomTree;
use crate::error::IrError;
use crate::ir::{
    EffectOp, MemVer, MidFunc, PhiNode, PureExpr, SlotId, ValueId, ValueInfo, ValueOrigin,
};

/// Promote whole-slot `StoreSlot`/`LoadSlot` accesses for `promotable` non-escaping [`SlotId`]s
/// directly into SSA values and phi nodes (leaving already-SSA values untouched).
pub fn promote_slots(func: &mut MidFunc, promotable: &BTreeSet<SlotId>) -> Result<usize, IrError> {
    if promotable.is_empty() {
        return Ok(0);
    }
    let dom = DomTree::compute(func);
    let mut def_blocks: BTreeMap<SlotId, BTreeSet<BlockId>> = BTreeMap::new();
    for &bb in &dom.rpo {
        for &eid in &func.blocks[&bb].effects {
            if let EffectOp::StoreSlot { slot, .. } = func.effects[eid.index()]
                && promotable.contains(&slot)
            {
                let _ins = def_blocks.entry(slot).or_default().insert(bb);
            }
        }
    }

    let mut phi_slots: BTreeMap<BlockId, Vec<(SlotId, ValueId)>> = BTreeMap::new();
    for (&slot, defs) in &def_blocks {
        let bits = (u32::from(func.slots[slot.index()].size as u16) * 8)
            .clamp(1, u32::from(u16::MAX)) as u16;
        let name_hint = func.slots[slot.index()].name_hint.clone();
        let ty = func.slots[slot.index()].ty.clone();
        let mut has_phi = BTreeSet::new();
        let mut ever = defs.clone();
        let mut work: Vec<BlockId> = defs.iter().copied().collect();
        while let Some(x) = work.pop() {
            if let Some(df) = dom.frontiers.get(&x) {
                for &y in df {
                    if has_phi.insert(y) {
                        let mut info = ValueInfo::new(bits, ValueOrigin::Phi(y));
                        info.name_hint = name_hint.clone();
                        info.ty = ty.clone();
                        let dst = func.alloc_value(info);
                        phi_slots.entry(y).or_default().push((slot, dst));
                        if ever.insert(y) {
                            work.push(y);
                        }
                    }
                }
            }
        }
    }

    // Attach new phi placeholders and record starting index per block.
    let mut phi_base_idx: BTreeMap<BlockId, usize> = BTreeMap::new();
    for (&bb, list) in &phi_slots {
        if let Some(block) = func.blocks.get_mut(&bb) {
            phi_base_idx.insert(bb, block.phis.len());
            for &(_, dst) in list {
                block.phis.push(PhiNode {
                    dst,
                    incoming: Vec::new(),
                });
            }
        }
    }

    let mut slot_stacks: BTreeMap<SlotId, Vec<ValueId>> = BTreeMap::new();
    let mut undef_slots: BTreeMap<SlotId, ValueId> = BTreeMap::new();
    let mut promoted_ops = 0usize;

    let get_slot_val = |func: &mut MidFunc,
                        slot: SlotId,
                        stacks: &mut BTreeMap<SlotId, Vec<ValueId>>,
                        undefs: &mut BTreeMap<SlotId, ValueId>|
     -> ValueId {
        if let Some(&top) = stacks.get(&slot).and_then(|s| s.last()) {
            return top;
        }
        if let Some(&u) = undefs.get(&slot) {
            return u;
        }
        let bits = (func.slots[slot.index()].size * 8).clamp(1, u32::from(u16::MAX)) as u16;
        let mut info = ValueInfo::new(
            bits,
            ValueOrigin::LiveIn(gndli_core::Varnode {
                space: func.default_space,
                offset: func.slots[slot.index()].stack_offset as u64,
                size: func.slots[slot.index()].size,
            }),
        );
        info.name_hint = func.slots[slot.index()].name_hint.clone();
        info.ty = func.slots[slot.index()].ty.clone();
        let u = func.alloc_value(info);
        undefs.insert(slot, u);
        u
    };

    enum Frame {
        Enter(BlockId),
        Exit(Vec<SlotId>),
    }

    let mut work = vec![Frame::Enter(func.entry)];
    while let Some(frame) = work.pop() {
        match frame {
            Frame::Exit(pushed) => {
                for s in pushed.into_iter().rev() {
                    if let Some(st) = slot_stacks.get_mut(&s) {
                        let _popped = st.pop();
                    }
                }
            }
            Frame::Enter(bb) => {
                let mut pushed = Vec::new();
                if let Some(list) = phi_slots.get(&bb) {
                    for &(slot, dst) in list {
                        slot_stacks.entry(slot).or_default().push(dst);
                        pushed.push(slot);
                    }
                }

                let eff_ids = func.blocks[&bb].effects.clone();
                for eid in eff_ids {
                    match func.effects[eid.index()].clone() {
                        EffectOp::StoreSlot {
                            slot,
                            offset,
                            size,
                            val,
                        } if promotable.contains(&slot)
                            && offset == 0
                            && size == func.slots[slot.index()].size =>
                        {
                            let slot_bits = (func.slots[slot.index()].size * 8)
                                .clamp(1, u32::from(u16::MAX))
                                as u16;
                            let val_bits = func.expr_bits(val).unwrap_or(slot_bits);
                            let stored_expr = if val_bits == slot_bits {
                                val
                            } else if val_bits > slot_bits {
                                func.alloc_expr(PureExpr::Extract {
                                    low_bit: 0,
                                    bits: slot_bits,
                                    src: val,
                                })
                            } else {
                                func.alloc_expr(PureExpr::Cast {
                                    bits: slot_bits,
                                    kind: crate::ir::CastKind::ZExt,
                                    src: val,
                                })
                            };
                            let mut info = ValueInfo::new(slot_bits, ValueOrigin::Effect(eid));
                            info.name_hint = func.slots[slot.index()].name_hint.clone();
                            info.ty = func.slots[slot.index()].ty.clone();
                            let fresh = func.alloc_value(info);
                            func.effects[eid.index()] = EffectOp::Assign {
                                dst: fresh,
                                expr: stored_expr,
                            };
                            slot_stacks.entry(slot).or_default().push(fresh);
                            pushed.push(slot);
                            promoted_ops += 1;
                        }
                        EffectOp::LoadSlot {
                            dst,
                            slot,
                            offset,
                            size,
                        } if promotable.contains(&slot)
                            && offset == 0
                            && size == func.slots[slot.index()].size =>
                        {
                            let cur = get_slot_val(func, slot, &mut slot_stacks, &mut undef_slots);
                            let dst_bits = func.values[dst.index()].bits;
                            let cur_bits = func.values[cur.index()].bits;
                            let expr = if dst_bits == cur_bits {
                                func.value_expr(cur)
                            } else if cur_bits > dst_bits {
                                let v = func.value_expr(cur);
                                func.alloc_expr(PureExpr::Extract {
                                    low_bit: 0,
                                    bits: dst_bits,
                                    src: v,
                                })
                            } else {
                                let v = func.value_expr(cur);
                                func.alloc_expr(PureExpr::Cast {
                                    bits: dst_bits,
                                    kind: crate::ir::CastKind::ZExt,
                                    src: v,
                                })
                            };
                            func.effects[eid.index()] = EffectOp::Assign { dst, expr };
                            promoted_ops += 1;
                        }
                        _ => {}
                    }
                }

                let succs = func.blocks[&bb].term.successors();
                for succ in succs {
                    if let (Some(list), Some(&base)) =
                        (phi_slots.get(&succ), phi_base_idx.get(&succ))
                    {
                        let mut vals = Vec::with_capacity(list.len());
                        for &(slot, _) in list {
                            vals.push(get_slot_val(func, slot, &mut slot_stacks, &mut undef_slots));
                        }
                        if let Some(sb) = func.blocks.get_mut(&succ) {
                            for (i, v) in vals.into_iter().enumerate() {
                                sb.phis[base + i].incoming.push((bb, v));
                            }
                        }
                    }
                }

                work.push(Frame::Exit(pushed));
                if let Some(children) = dom.children.get(&bb) {
                    for &child in children.iter().rev() {
                        work.push(Frame::Enter(child));
                    }
                }
            }
        }
    }

    for (&bb, &base) in &phi_base_idx {
        if let Some(block) = func.blocks.get_mut(&bb) {
            for phi in &mut block.phis[base..] {
                phi.incoming.sort_by_key(|(p, _)| *p);
                phi.incoming.dedup_by_key(|(p, _)| *p);
            }
        }
    }

    Ok(promoted_ops)
}

/// Rebuild `MemorySSA` versioning after a CFG-rewiring pass such as [`crate::cff`].
pub fn rebuild_memory_ssa(func: &mut MidFunc) -> Result<(), IrError> {
    let dom = DomTree::compute(func);
    for block in func.blocks.values_mut() {
        block.mem_phi = None;
    }
    let mut mem_def_blocks: BTreeSet<BlockId> = BTreeSet::new();
    let _ins = mem_def_blocks.insert(func.entry);
    for &bb in &dom.rpo {
        for &eid in &func.blocks[&bb].effects {
            if func.effects[eid.index()].def_mem().is_some() {
                let _ins = mem_def_blocks.insert(bb);
            }
        }
    }
    let mut mem_phi_blocks = BTreeSet::new();
    let mut ever = mem_def_blocks.clone();
    let mut work: Vec<BlockId> = mem_def_blocks.iter().copied().collect();
    while let Some(x) = work.pop() {
        if let Some(df) = dom.frontiers.get(&x) {
            for &y in df {
                if mem_phi_blocks.insert(y) && ever.insert(y) {
                    work.push(y);
                }
            }
        }
    }
    for &bb in &mem_phi_blocks {
        if let Some(b) = func.blocks.get_mut(&bb) {
            b.mem_phi = Some((MemVer(0), Vec::new()));
        }
    }
    func.mem_versions = 1;
    func.entry_mem = MemVer(0);
    let mut mem_stack = vec![func.entry_mem];
    enum Frame {
        Enter(BlockId),
        Exit(usize),
    }
    let mut stack = vec![Frame::Enter(func.entry)];
    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Exit(n) => {
                for _ in 0..n {
                    let _pop = mem_stack.pop();
                }
            }
            Frame::Enter(bb) => {
                let mut pushed = 0usize;
                if func.blocks[&bb].mem_phi.is_some() {
                    let fm = func.alloc_mem();
                    if let Some((dm, _)) = func.blocks.get_mut(&bb).and_then(|b| b.mem_phi.as_mut())
                    {
                        *dm = fm;
                    }
                    mem_stack.push(fm);
                    pushed += 1;
                }
                let effs = func.blocks[&bb].effects.clone();
                for eid in effs {
                    let cur = *mem_stack.last().unwrap_or(&func.entry_mem);
                    let needs_new_mem = matches!(
                        func.effects[eid.index()],
                        EffectOp::Store { .. } | EffectOp::Call { .. } | EffectOp::CallOther { .. }
                    );
                    let next_mem = if needs_new_mem {
                        let fm = func.alloc_mem();
                        mem_stack.push(fm);
                        pushed += 1;
                        Some(fm)
                    } else {
                        None
                    };
                    match &mut func.effects[eid.index()] {
                        EffectOp::Load { mem, .. } => *mem = cur,
                        EffectOp::Store {
                            in_mem, out_mem, ..
                        }
                        | EffectOp::Call {
                            in_mem, out_mem, ..
                        }
                        | EffectOp::CallOther {
                            in_mem, out_mem, ..
                        } => {
                            *in_mem = cur;
                            if let Some(fm) = next_mem {
                                *out_mem = fm;
                            }
                        }
                        _ => {}
                    }
                }
                let cur = *mem_stack.last().unwrap_or(&func.entry_mem);
                let succs = func.blocks[&bb].term.successors();
                for succ in succs {
                    if let Some((_, inc)) =
                        func.blocks.get_mut(&succ).and_then(|b| b.mem_phi.as_mut())
                    {
                        inc.push((bb, cur));
                    }
                }
                stack.push(Frame::Exit(pushed));
                if let Some(children) = dom.children.get(&bb) {
                    for &c in children.iter().rev() {
                        stack.push(Frame::Enter(c));
                    }
                }
            }
        }
    }
    for block in func.blocks.values_mut() {
        if let Some((_, ref mut inc)) = block.mem_phi {
            inc.sort_by_key(|(p, _)| *p);
            inc.dedup_by_key(|(p, _)| *p);
        }
    }
    Ok(())
}
