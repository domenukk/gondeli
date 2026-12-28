//! Structural, bit-width, SSA single-definition, dominance, and expression-acyclicity verifier.

use gndli_core::{BlockId, FastMap, FastSet, new_fast_map, new_fast_set};

use crate::dom::DomTree;
use crate::error::IrError;
use crate::ir::{
    EffectId, EffectOp, ExprId, MemVer, MidFunc, PureExpr, SlotId, ValueId, ValueOrigin,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DefSite {
    /// Defined at function entry before all blocks/phis (params, live-ins, `entry_mem`).
    Entry,
    /// Defined by a phi at the entry of `block` (before all effects).
    Phi(BlockId),
    /// Defined by the effect at index `idx` within `block.effects`.
    Effect { block: BlockId, idx: usize },
}

impl DefSite {
    fn block(self, entry: BlockId) -> BlockId {
        match self {
            Self::Entry => entry,
            Self::Phi(b) | Self::Effect { block: b, .. } => b,
        }
    }
}

/// Verify all invariants of `func`.
pub fn verify_func(func: &MidFunc) -> Result<(), IrError> {
    if func.effects.len() != func.origin_addrs.len() {
        return Err(IrError::OriginAddrsLengthMismatch {
            effects_len: func.effects.len(),
            origin_len: func.origin_addrs.len(),
        });
    }
    if !func.blocks.contains_key(&func.entry) {
        return Err(IrError::MissingEntryBlock(func.entry));
    }
    if func.entry_mem.0 >= func.mem_versions {
        return Err(IrError::MemVerOutOfBounds(
            func.entry_mem,
            func.mem_versions,
        ));
    }

    // 1. Validate block IDs and terminator targets exist.
    for (&key, block) in &func.blocks {
        if block.id != key {
            return Err(IrError::BlockIdMismatch {
                key,
                field: block.id,
            });
        }
        let mut missing = None;
        block.term.for_each_successor(|succ| {
            if missing.is_none() && !func.blocks.contains_key(&succ) {
                missing = Some(succ);
            }
        });
        if let Some(target) = missing {
            return Err(IrError::MissingBlock { from: key, target });
        }
    }

    // 2. Compute dominator tree and verify every block is reachable from entry.
    let dom = DomTree::compute(func);
    for &bb in func.blocks.keys() {
        if !dom.is_reachable(bb) {
            return Err(IrError::UnreachableBlock(bb));
        }
    }

    // 3. Validate params and collect active SSA value and memory definitions.
    let mut val_defs: FastMap<ValueId, DefSite> = new_fast_map();
    let mut mem_defs: FastMap<MemVer, DefSite> = new_fast_map();
    let mut seen_effects: FastSet<EffectId> = new_fast_set();

    for &p in &func.params {
        check_val_bounds(func, p)?;
        record_val_def(&mut val_defs, p, DefSite::Entry, "duplicate param")?;
    }
    for (idx, info) in func.values.iter().enumerate() {
        if info.bits == 0 {
            return Err(IrError::InvalidWidth(format!(
                "value v{idx} has bit-width 0"
            )));
        }
        if matches!(info.origin, ValueOrigin::LiveIn(_)) {
            let vid = ValueId(idx as u32);
            record_val_def(&mut val_defs, vid, DefSite::Entry, "live-in value")?;
        }
    }
    for (idx, slot) in func.slots.iter().enumerate() {
        if slot.size == 0 {
            return Err(IrError::InvalidWidth(format!("slot s{idx} has size 0")));
        }
    }
    record_mem_def(&mut mem_defs, func.entry_mem, DefSite::Entry, "entry_mem")?;

    let empty_preds: Vec<BlockId> = Vec::new();
    for (&bb, block) in &func.blocks {
        let preds = dom.preds.get(&bb).unwrap_or(&empty_preds);

        for phi in &block.phis {
            check_val_bounds(func, phi.dst)?;
            record_val_def(&mut val_defs, phi.dst, DefSite::Phi(bb), "phi")?;
            check_phi_preds(bb, preds, phi.incoming.iter().map(|(p, _)| *p), "value phi")?;
            let dst_bits = func.values[phi.dst.index()].bits;
            for &(_, in_val) in &phi.incoming {
                check_val_bounds(func, in_val)?;
                let in_bits = func.values[in_val.index()].bits;
                if in_bits != dst_bits {
                    return Err(IrError::InvalidWidth(format!(
                        "phi {} in block {bb} has dst width {dst_bits} != incoming {in_val} width {in_bits}",
                        phi.dst
                    )));
                }
            }
        }

        if let Some((dst_mem, incoming)) = &block.mem_phi {
            check_mem_bounds(func, *dst_mem)?;
            record_mem_def(&mut mem_defs, *dst_mem, DefSite::Phi(bb), "mem_phi")?;
            check_phi_preds(bb, preds, incoming.iter().map(|(p, _)| *p), "mem phi")?;
            for &(_, in_mem) in incoming {
                check_mem_bounds(func, in_mem)?;
            }
        }

        for (eff_idx, &eid) in block.effects.iter().enumerate() {
            if eid.index() >= func.effects.len() {
                return Err(IrError::EffectOutOfBounds(eid, func.effects.len()));
            }
            if !seen_effects.insert(eid) {
                return Err(IrError::DuplicateEffect(eid));
            }
            let eff = &func.effects[eid.index()];
            let site = DefSite::Effect {
                block: bb,
                idx: eff_idx,
            };
            let mut def_err = None;
            eff.for_each_def(|v| {
                if def_err.is_none()
                    && let Err(e) = check_val_bounds(func, v)
                        .and_then(|()| record_val_def(&mut val_defs, v, site, "effect"))
                {
                    def_err = Some(e);
                }
            });
            if let Some(e) = def_err {
                return Err(e);
            }
            if let Some(m) = eff.def_mem() {
                check_mem_bounds(func, m)?;
                record_mem_def(&mut mem_defs, m, site, "effect")?;
            }
            match eff {
                EffectOp::LoadSlot {
                    slot, offset, size, ..
                }
                | EffectOp::StoreSlot {
                    slot, offset, size, ..
                } => {
                    check_slot_access(func, *slot, *offset, *size)?;
                }
                EffectOp::Load { size, .. } | EffectOp::Store { size, .. } if *size == 0 => {
                    return Err(IrError::InvalidWidth(format!(
                        "effect {eid} has load/store size 0"
                    )));
                }
                _ => {}
            }
        }
    }

    // 4. Verify PureExpr bounds, acyclicity, and bit-width consistency for all referenced exprs.
    let mut expr_state: Vec<u8> = vec![0; func.exprs.len()]; // 0=unvisited, 1=visiting, 2=done
    for block in func.blocks.values() {
        for &eid in &block.effects {
            let mut err = None;
            func.effects[eid.index()].for_each_expr(|ex| {
                if err.is_none()
                    && let Err(e) = verify_expr_dag(func, ex, &mut expr_state)
                {
                    err = Some(e);
                }
            });
            if let Some(e) = err {
                return Err(e);
            }
        }
        let mut err = None;
        block.term.for_each_expr(|ex| {
            if err.is_none()
                && let Err(e) = verify_expr_dag(func, ex, &mut expr_state)
            {
                err = Some(e);
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
    }

    // 5. Verify return values exist and have definitions.
    for &r in &func.returns {
        check_val_bounds(func, r)?;
        if !val_defs.contains_key(&r) {
            return Err(IrError::UndefinedValue {
                value: r,
                block: func.entry,
            });
        }
    }

    // 6. Verify strict dominance for every value and memory use.
    for (&bb, block) in &func.blocks {
        for phi in &block.phis {
            for &(pred, in_val) in &phi.incoming {
                check_val_dom_at_block_end(func.entry, &dom, &val_defs, in_val, pred)?;
            }
        }
        if let Some((_, incoming)) = &block.mem_phi {
            for &(pred, in_mem) in incoming {
                check_mem_dom_at_block_end(func.entry, &dom, &mem_defs, in_mem, pred)?;
            }
        }
        for (eff_idx, &eid) in block.effects.iter().enumerate() {
            let eff = &func.effects[eid.index()];
            if let Some(in_mem) = eff.use_mem() {
                check_mem_bounds(func, in_mem)?;
                check_mem_dom_at_effect(func.entry, &dom, &mem_defs, in_mem, bb, eff_idx)?;
            }
            // Check width alignment for Assign / Load / Store / LoadSlot / StoreSlot.
            verify_effect_widths(func, eid, eff)?;
            let mut err = None;
            eff.for_each_expr(|ex| {
                if err.is_none()
                    && let Err(e) =
                        check_expr_uses_at_effect(func, &dom, &val_defs, ex, bb, eff_idx)
                {
                    err = Some(e);
                }
            });
            if let Some(e) = err {
                return Err(e);
            }
        }
        let term_idx = block.effects.len();
        let mut err = None;
        block.term.for_each_expr(|ex| {
            if err.is_none()
                && let Err(e) = check_expr_uses_at_effect(func, &dom, &val_defs, ex, bb, term_idx)
            {
                err = Some(e);
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
    }

    Ok(())
}

fn check_val_bounds(func: &MidFunc, v: ValueId) -> Result<(), IrError> {
    if v.index() >= func.values.len() {
        Err(IrError::ValueOutOfBounds(v, func.values.len()))
    } else {
        Ok(())
    }
}

fn check_mem_bounds(func: &MidFunc, m: MemVer) -> Result<(), IrError> {
    if m.0 >= func.mem_versions {
        Err(IrError::MemVerOutOfBounds(m, func.mem_versions))
    } else {
        Ok(())
    }
}

fn check_slot_access(func: &MidFunc, slot: SlotId, offset: u32, size: u32) -> Result<(), IrError> {
    let Some(info) = func.slots.get(slot.index()) else {
        return Err(IrError::SlotOutOfBounds(slot, func.slots.len()));
    };
    if size == 0 {
        return Err(IrError::InvalidWidth(format!(
            "slot access on {slot} has size 0"
        )));
    }
    let end = u64::from(offset) + u64::from(size);
    if end > u64::from(info.size) {
        return Err(IrError::InvalidWidth(format!(
            "slot access on {slot} [{offset}, {end}) exceeds slot size {}",
            info.size
        )));
    }
    Ok(())
}

fn record_val_def(
    defs: &mut FastMap<ValueId, DefSite>,
    v: ValueId,
    site: DefSite,
    detail: &str,
) -> Result<(), IrError> {
    if defs.insert(v, site).is_some() {
        Err(IrError::MultipleValueDefinitions {
            value: v,
            detail: detail.to_string(),
        })
    } else {
        Ok(())
    }
}

fn record_mem_def(
    defs: &mut FastMap<MemVer, DefSite>,
    m: MemVer,
    site: DefSite,
    detail: &str,
) -> Result<(), IrError> {
    if defs.insert(m, site).is_some() {
        Err(IrError::MultipleMemDefinitions {
            mem: m,
            detail: detail.to_string(),
        })
    } else {
        Ok(())
    }
}

fn check_phi_preds(
    block: BlockId,
    expected: &[BlockId],
    actual_iter: impl Iterator<Item = BlockId>,
    label: &str,
) -> Result<(), IrError> {
    let actual: Vec<BlockId> = actual_iter.collect();
    for pair in actual.windows(2) {
        if pair[0] >= pair[1] {
            return Err(IrError::InvalidPhiPredecessors {
                block,
                detail: format!("{label} incoming blocks are not strictly sorted/unique"),
            });
        }
    }
    if actual != expected {
        return Err(IrError::InvalidPhiPredecessors {
            block,
            detail: format!("{label} incoming {actual:?} != CFG predecessors {expected:?}"),
        });
    }
    Ok(())
}

fn verify_expr_dag(func: &MidFunc, root: ExprId, state: &mut [u8]) -> Result<(), IrError> {
    if root.index() >= func.exprs.len() {
        return Err(IrError::ExprOutOfBounds(root, func.exprs.len()));
    }
    if state[root.index()] == 2 {
        return Ok(());
    }
    let mut stack: Vec<(ExprId, bool)> = vec![(root, false)];
    while let Some((id, expanded)) = stack.pop() {
        if id.index() >= func.exprs.len() {
            return Err(IrError::ExprOutOfBounds(id, func.exprs.len()));
        }
        let st = state[id.index()];
        if expanded {
            verify_expr_node(func, id)?;
            state[id.index()] = 2;
            continue;
        }
        if st == 2 {
            continue;
        }
        if st == 1 {
            return Err(IrError::ExprCycle(id));
        }
        state[id.index()] = 1;
        stack.push((id, true));
        for child in func.exprs[id.index()].children().into_iter().rev() {
            if child.index() >= func.exprs.len() {
                return Err(IrError::ExprOutOfBounds(child, func.exprs.len()));
            }
            if state[child.index()] == 1 {
                return Err(IrError::ExprCycle(child));
            }
            if state[child.index()] == 0 {
                stack.push((child, false));
            }
        }
    }
    Ok(())
}

fn verify_expr_node(func: &MidFunc, id: ExprId) -> Result<(), IrError> {
    let expr = &func.exprs[id.index()];
    match expr {
        PureExpr::Const { bits, .. }
        | PureExpr::GlobalAddr { bits, .. }
        | PureExpr::PtrAdd { bits, .. }
        | PureExpr::PtrSub { bits, .. }
        | PureExpr::FieldAccess { bits, .. }
        | PureExpr::Unknown { bits, .. } => {
            if *bits == 0 {
                return Err(IrError::InvalidWidth(format!("{id} has bit-width 0")));
            }
        }
        PureExpr::AddrOf { bits, slot } => {
            if *bits == 0 {
                return Err(IrError::InvalidWidth(format!("{id} has bit-width 0")));
            }
            if slot.index() >= func.slots.len() {
                return Err(IrError::SlotOutOfBounds(*slot, func.slots.len()));
            }
        }
        PureExpr::Value(v) => {
            check_val_bounds(func, *v)?;
        }
        PureExpr::Unary { op, bits, .. } => {
            if *bits == 0 {
                return Err(IrError::InvalidWidth(format!("{id} has bit-width 0")));
            }
            if op.is_predicate() && *bits != 1 {
                return Err(IrError::InvalidWidth(format!(
                    "{id} predicate {op:?} must have width 1, got {bits}"
                )));
            }
        }
        PureExpr::Binary { op, bits, lhs, rhs } => {
            if *bits == 0 {
                return Err(IrError::InvalidWidth(format!("{id} has bit-width 0")));
            }
            let lb = func.expr_bits(*lhs).unwrap_or(0);
            let rb = func.expr_bits(*rhs).unwrap_or(0);
            if op.is_predicate() {
                if *bits != 1 {
                    return Err(IrError::InvalidWidth(format!(
                        "{id} predicate {op:?} must have width 1, got {bits}"
                    )));
                }
                if lb != rb {
                    return Err(IrError::InvalidWidth(format!(
                        "{id} predicate {op:?} operand widths {lb} != {rb}"
                    )));
                }
            } else if lb != *bits || rb != *bits {
                return Err(IrError::InvalidWidth(format!(
                    "{id} binary {op:?} width {bits} != lhs {lb} / rhs {rb}"
                )));
            }
        }
        PureExpr::Select {
            bits,
            then_val,
            else_val,
            ..
        } => {
            let tb = func.expr_bits(*then_val).unwrap_or(0);
            let eb = func.expr_bits(*else_val).unwrap_or(0);
            if *bits == 0 || tb != *bits || eb != *bits {
                return Err(IrError::InvalidWidth(format!(
                    "{id} Select width {bits} != then {tb} / else {eb}"
                )));
            }
        }
        PureExpr::Extract { low_bit, bits, src } => {
            let sb = func.expr_bits(*src).unwrap_or(0);
            let end = u32::from(*low_bit) + u32::from(*bits);
            if *bits == 0 || end > u32::from(sb) {
                return Err(IrError::InvalidWidth(format!(
                    "{id} Extract [{low_bit}, {end}) out of src width {sb}"
                )));
            }
        }
        PureExpr::Insert {
            low_bit,
            bits,
            dst,
            src,
        } => {
            let db = func.expr_bits(*dst).unwrap_or(0);
            let sb = func.expr_bits(*src).unwrap_or(0);
            let end = u32::from(*low_bit) + u32::from(sb);
            if *bits == 0 || *bits != db || end > u32::from(*bits) {
                return Err(IrError::InvalidWidth(format!(
                    "{id} Insert [{low_bit}, {end}) invalid for dst width {db} / bits {bits}"
                )));
            }
        }
        PureExpr::Concat { bits, hi, lo } => {
            let hb = func.expr_bits(*hi).unwrap_or(0);
            let lb = func.expr_bits(*lo).unwrap_or(0);
            let sum = u32::from(hb) + u32::from(lb);
            if *bits == 0 || u32::from(*bits) != sum {
                return Err(IrError::InvalidWidth(format!(
                    "{id} Concat bits {bits} != hi {hb} + lo {lb}"
                )));
            }
        }
        PureExpr::Cast { bits, .. } => {
            if *bits == 0 {
                return Err(IrError::InvalidWidth(format!("{id} has bit-width 0")));
            }
        }
    }
    Ok(())
}

fn verify_effect_widths(func: &MidFunc, eid: EffectId, eff: &EffectOp) -> Result<(), IrError> {
    match eff {
        EffectOp::Assign { dst, expr } => {
            let db = func.values[dst.index()].bits;
            let eb = func.expr_bits(*expr).unwrap_or(0);
            if db != eb {
                return Err(IrError::InvalidWidth(format!(
                    "effect {eid} Assign {dst} ({db} bits) = {expr} ({eb} bits)"
                )));
            }
        }
        EffectOp::StoreSlot { size, val, .. } => {
            let expected = size.saturating_mul(8);
            let vb = u32::from(func.expr_bits(*val).unwrap_or(0));
            if vb != expected {
                return Err(IrError::InvalidWidth(format!(
                    "effect {eid} StoreSlot size {size}B ({expected} bits) != val ({vb} bits)"
                )));
            }
        }
        EffectOp::LoadSlot { dst, size, .. } => {
            let expected = size.saturating_mul(8);
            let db = u32::from(func.values[dst.index()].bits);
            if db != expected {
                return Err(IrError::InvalidWidth(format!(
                    "effect {eid} LoadSlot {dst} ({db} bits) != size {size}B ({expected} bits)"
                )));
            }
        }
        _ => {}
    }
    Ok(())
}

fn dominates_use(
    entry: BlockId,
    dom: &DomTree,
    def: DefSite,
    use_block: BlockId,
    use_eff_idx: usize,
) -> bool {
    match def {
        DefSite::Entry => dom.dominates(entry, use_block),
        DefSite::Phi(db) => dom.dominates(db, use_block),
        DefSite::Effect { block: db, idx } => {
            if db == use_block {
                idx < use_eff_idx
            } else {
                dom.strictly_dominates(db, use_block)
            }
        }
    }
}

fn check_val_dom_at_block_end(
    entry: BlockId,
    dom: &DomTree,
    defs: &FastMap<ValueId, DefSite>,
    v: ValueId,
    block: BlockId,
) -> Result<(), IrError> {
    let Some(&def) = defs.get(&v) else {
        return Err(IrError::UndefinedValue { value: v, block });
    };
    if !dom.dominates(def.block(entry), block) {
        return Err(IrError::ValueDominanceViolation {
            value: v,
            def_block: def.block(entry),
            use_block: block,
        });
    }
    Ok(())
}

fn check_mem_dom_at_block_end(
    entry: BlockId,
    dom: &DomTree,
    defs: &FastMap<MemVer, DefSite>,
    m: MemVer,
    block: BlockId,
) -> Result<(), IrError> {
    let Some(&def) = defs.get(&m) else {
        return Err(IrError::UndefinedMemVer { mem: m, block });
    };
    if !dom.dominates(def.block(entry), block) {
        return Err(IrError::MemDominanceViolation {
            mem: m,
            def_block: def.block(entry),
            use_block: block,
        });
    }
    Ok(())
}

fn check_mem_dom_at_effect(
    entry: BlockId,
    dom: &DomTree,
    defs: &FastMap<MemVer, DefSite>,
    m: MemVer,
    block: BlockId,
    eff_idx: usize,
) -> Result<(), IrError> {
    let Some(&def) = defs.get(&m) else {
        return Err(IrError::UndefinedMemVer { mem: m, block });
    };
    if !dominates_use(entry, dom, def, block, eff_idx) {
        return Err(IrError::MemDominanceViolation {
            mem: m,
            def_block: def.block(entry),
            use_block: block,
        });
    }
    Ok(())
}

fn check_expr_uses_at_effect(
    func: &MidFunc,
    dom: &DomTree,
    defs: &FastMap<ValueId, DefSite>,
    root: ExprId,
    block: BlockId,
    eff_idx: usize,
) -> Result<(), IrError> {
    let mut stack = vec![root];
    let mut seen: FastSet<ExprId> = new_fast_set();
    while let Some(ex) = stack.pop() {
        if !seen.insert(ex) {
            continue;
        }
        match &func.exprs[ex.index()] {
            PureExpr::Value(v) => {
                let Some(&def) = defs.get(v) else {
                    return Err(IrError::UndefinedValue { value: *v, block });
                };
                if !dominates_use(func.entry, dom, def, block, eff_idx) {
                    return Err(IrError::ValueDominanceViolation {
                        value: *v,
                        def_block: def.block(func.entry),
                        use_block: block,
                    });
                }
            }
            other => other.for_each_child(|c| stack.push(c)),
        }
    }
    Ok(())
}
