//! Anti-gaming guard rejecting synthetic `void *` pointer dereferences.
//!
//! Assigns `void *` only to genuinely opaque handles (zero `Load`/`Store` dereferences through
//! the pointer or any alias/constant-offset expression derived from it in `MidFunc`).

use gndli_core::{Address, FastSet, ProgramView, Varnode, new_fast_set};
use gndli_decomp::AbiInfo;
use gndli_ir::{
    BinaryOp, EffectOp, ExprId, InferredType, MidFunc, PureExpr, SlotId, TypeLock, ValueId,
    ValueOrigin, validate_no_synthetic_void_ptr_deref,
};
use gndli_sleigh::CompiledIsa;

use crate::error::AgentError;

/// Check whether assigning `void *` to parameter `param_index` of `mid` would cause a `void *`
/// dereference at any fixed offset (including `0`).
pub fn check_param_void_ptr_deref(
    mid: &MidFunc,
    base_view: &ProgramView,
    isa: Option<&CompiledIsa>,
    calling_conv: Option<&str>,
    param_index: usize,
    func_name: &str,
) -> Result<(), AgentError> {
    let mut seeds = new_fast_set();
    if let Some(&vid) = mid.params.get(param_index) {
        let _ins = seeds.insert(vid);
    }
    for (idx, info) in mid.values.iter().enumerate() {
        if info.origin == ValueOrigin::Param(param_index) {
            let _ins = seeds.insert(ValueId(idx as u32));
        }
    }
    if let Some(isa) = isa {
        let abi = AbiInfo::from_isa(isa, calling_conv);
        if let Some(reg_name) = abi.int_arg_regs.get(param_index)
            && let Some(arg_vn) = isa.registers().varnode_by_name(reg_name)
        {
            collect_live_in_seeds(mid, arg_vn, &mut seeds);
        }
    }
    if seeds.is_empty() {
        return Ok(());
    }

    // Run `gndli-ir`'s built-in validator on a cloned MidFunc with `void *` injected on seeds.
    let mut probe = mid.clone();
    for &vid in &seeds {
        if let Some(info) = probe.values.get_mut(vid.index()) {
            info.ty = InferredType::Ptr(Box::new(InferredType::Void));
            info.type_lock = TypeLock::Hard;
        }
    }
    let ir_diags = validate_no_synthetic_void_ptr_deref(&probe, base_view);
    if let Some(first) = ir_diags.first() {
        return Err(AgentError::SyntheticVoidPtrDeref {
            target: func_name.to_string(),
            subject: format!("param_{param_index}"),
            offset: 0,
            detail: first.message.clone(),
        });
    }

    let empty_slots = new_fast_set();
    check_tainted_derefs(
        mid,
        seeds,
        empty_slots,
        func_name,
        &format!("param_{param_index}"),
    )
}

/// Check whether assigning `void *` to stack slot `slot_index` of `mid` would cause a `void *`
/// dereference at any fixed offset.
pub fn check_slot_void_ptr_deref(
    mid: &MidFunc,
    slot_index: usize,
    func_name: &str,
) -> Result<(), AgentError> {
    if slot_index >= mid.slots.len() {
        return Err(AgentError::NotFound {
            kind: "slot",
            id: format!("{func_name}:slot#{slot_index}"),
        });
    }
    let mut slots = new_fast_set();
    let _ins = slots.insert(SlotId(slot_index as u32));
    check_tainted_derefs(
        mid,
        new_fast_set(),
        slots,
        func_name,
        &format!("slot_{slot_index}"),
    )
}

/// Check whether assigning `void *` to a global symbol at `global_addr` causes a dereference
/// through `GlobalAddr(global_addr)` or a constant matching `global_addr.offset`.
pub fn check_global_void_ptr_deref(
    mid: &MidFunc,
    global_addr: Address,
    sym_name: &str,
) -> Result<(), AgentError> {
    let mut seeds = new_fast_set();
    for block in mid.blocks.values() {
        for &eid in &block.effects {
            match mid.effects.get(eid.index()) {
                Some(EffectOp::Assign { dst, expr })
                    if expr_matches_global(mid, *expr, global_addr) =>
                {
                    let _ins = seeds.insert(*dst);
                }
                Some(EffectOp::Load { addr, .. } | EffectOp::Store { addr, .. }) => {
                    if let Some(off) = expr_global_deref_offset(mid, *addr, global_addr, 0) {
                        let origin = mid.origin_addrs.get(eid.index()).copied().flatten();
                        return Err(AgentError::SyntheticVoidPtrDeref {
                            target: mid.name.clone(),
                            subject: format!("symbol `{sym_name}`"),
                            offset: off,
                            detail: format!(
                                "effect {eid} (at {origin:?}) dereferences global `{sym_name}` + {off}"
                            ),
                        });
                    }
                }
                _ => {}
            }
        }
    }
    if seeds.is_empty() {
        return Ok(());
    }
    check_tainted_derefs(
        mid,
        seeds,
        new_fast_set(),
        &mid.name,
        &format!("symbol `{sym_name}`"),
    )
}

fn collect_live_in_seeds(mid: &MidFunc, arg_vn: Varnode, seeds: &mut FastSet<ValueId>) {
    for (idx, info) in mid.values.iter().enumerate() {
        if let ValueOrigin::LiveIn(vn) = info.origin
            && vn.overlaps(arg_vn)
        {
            let _ins = seeds.insert(ValueId(idx as u32));
        } else if let Some(src) = info.source
            && matches!(info.origin, ValueOrigin::LiveIn(_) | ValueOrigin::Param(_))
            && src.overlaps(arg_vn)
        {
            let _ins = seeds.insert(ValueId(idx as u32));
        }
    }
}

/// Identifies a constant-offset spill cell relative to a frame/stack pointer SSA value
/// (or promoted slot) so unoptimized `-O0` spills `[rbp - 8] = rdi; rax = [rbp - 8]; [rax + 4]`
/// are tracked without falsely flagging opaque-handle spills.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum FrameCell {
    Slot(SlotId, i64),
    BaseReg(ValueId, i64),
}

fn check_tainted_derefs(
    mid: &MidFunc,
    mut tainted_vals: FastSet<ValueId>,
    mut tainted_slots: FastSet<SlotId>,
    func_name: &str,
    subject: &str,
) -> Result<(), AgentError> {
    let mut frame_bases = new_fast_set();
    for (idx, info) in mid.values.iter().enumerate() {
        let is_sp_fp = |target: Option<Varnode>| {
            target.is_some_and(|tv| {
                matches!(info.origin, ValueOrigin::LiveIn(v) if v.overlaps(tv))
                    || info.source.is_some_and(|v| v.overlaps(tv))
            })
        };
        if is_sp_fp(mid.sp_reg) || is_sp_fp(mid.fp_reg) {
            let _ins = frame_bases.insert(ValueId(idx as u32));
        }
    }

    let mut tainted_cells: FastSet<FrameCell> = new_fast_set();
    let max_iters = mid
        .values
        .len()
        .saturating_add(mid.slots.len())
        .saturating_add(8);

    for _iter in 0..max_iters {
        let mut changed = false;
        for block in mid.blocks.values() {
            for phi in &block.phis {
                if !tainted_vals.contains(&phi.dst)
                    && phi.incoming.iter().any(|(_, v)| tainted_vals.contains(v))
                {
                    let _ins = tainted_vals.insert(phi.dst);
                    changed = true;
                }
                if !frame_bases.contains(&phi.dst)
                    && phi.incoming.iter().any(|(_, v)| frame_bases.contains(v))
                {
                    let _ins = frame_bases.insert(phi.dst);
                    changed = true;
                }
            }
            for &eid in &block.effects {
                let Some(eff) = mid.effects.get(eid.index()) else {
                    continue;
                };
                match eff {
                    EffectOp::Assign { dst, expr } => {
                        if !tainted_vals.contains(dst)
                            && expr_derived_offset(mid, *expr, &tainted_vals, 0).is_some()
                        {
                            let _ins = tainted_vals.insert(*dst);
                            changed = true;
                        }
                        if !frame_bases.contains(dst)
                            && expr_derived_offset(mid, *expr, &frame_bases, 0).is_some()
                        {
                            let _ins = frame_bases.insert(*dst);
                            changed = true;
                        }
                    }
                    EffectOp::StoreSlot { slot, val, .. } => {
                        if !tainted_slots.contains(slot)
                            && expr_derived_offset(mid, *val, &tainted_vals, 0).is_some()
                        {
                            let _ins = tainted_slots.insert(*slot);
                            changed = true;
                        }
                    }
                    EffectOp::LoadSlot { dst, slot, .. } => {
                        if !tainted_vals.contains(dst) && tainted_slots.contains(slot) {
                            let _ins = tainted_vals.insert(*dst);
                            changed = true;
                        }
                    }
                    EffectOp::Store { addr, val, .. } => {
                        if expr_derived_offset(mid, *val, &tainted_vals, 0).is_some()
                            && expr_derived_offset(mid, *addr, &tainted_vals, 0).is_none()
                            && let Some(cell) = expr_as_frame_cell(mid, *addr, &frame_bases, 0)
                            && tainted_cells.insert(cell)
                        {
                            changed = true;
                        }
                    }
                    EffectOp::Load { dst, addr, .. } => {
                        if !tainted_vals.contains(dst)
                            && let Some(cell) = expr_as_frame_cell(mid, *addr, &frame_bases, 0)
                            && tainted_cells.contains(&cell)
                        {
                            let _ins = tainted_vals.insert(*dst);
                            changed = true;
                        }
                    }
                    EffectOp::Call { .. } | EffectOp::CallOther { .. } | EffectOp::Nop => {}
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Also include `AddrOf(slot)` directly for tainted slots: loading through a tainted slot
    // value is already captured above; now inspect every `Load` / `Store` target address.
    for block in mid.blocks.values() {
        for &eid in &block.effects {
            let Some(eff) = mid.effects.get(eid.index()) else {
                continue;
            };
            let (kind, addr) = match eff {
                EffectOp::Load { addr, .. } => ("load", *addr),
                EffectOp::Store { addr, .. } => ("store", *addr),
                _ => continue,
            };
            if let Some(off) = expr_derived_offset(mid, addr, &tainted_vals, 0) {
                let origin = mid.origin_addrs.get(eid.index()).copied().flatten();
                let where_str = match origin {
                    Some(a) => format!(" at {a}"),
                    None => String::new(),
                };
                return Err(AgentError::SyntheticVoidPtrDeref {
                    target: func_name.to_string(),
                    subject: subject.to_string(),
                    offset: off,
                    detail: format!(
                        "{kind} effect {eid}{where_str} dereferences {subject} at constant offset {off} (define a concrete struct or typed pointer instead of `void *`)"
                    ),
                });
            }
        }
    }

    Ok(())
}

fn expr_as_frame_cell(
    mid: &MidFunc,
    id: ExprId,
    frame_bases: &FastSet<ValueId>,
    depth: usize,
) -> Option<FrameCell> {
    if depth > 12 {
        return None;
    }
    match mid.exprs.get(id.index())? {
        PureExpr::AddrOf { slot, .. } => Some(FrameCell::Slot(*slot, 0)),
        PureExpr::Value(v) if frame_bases.contains(v) => Some(FrameCell::BaseReg(*v, 0)),
        PureExpr::Cast { src, .. }
        | PureExpr::Extract {
            low_bit: 0, src, ..
        } => expr_as_frame_cell(mid, *src, frame_bases, depth + 1),
        PureExpr::PtrSub { base, offset, .. } => shift_cell(
            expr_as_frame_cell(mid, *base, frame_bases, depth + 1)?,
            *offset,
        ),
        PureExpr::Binary {
            op: BinaryOp::Add,
            lhs,
            rhs,
            ..
        } => {
            if let Some(k) = const_as_i64(mid, *rhs) {
                shift_cell(expr_as_frame_cell(mid, *lhs, frame_bases, depth + 1)?, k)
            } else if let Some(k) = const_as_i64(mid, *lhs) {
                shift_cell(expr_as_frame_cell(mid, *rhs, frame_bases, depth + 1)?, k)
            } else {
                None
            }
        }
        PureExpr::Binary {
            op: BinaryOp::Sub,
            lhs,
            rhs,
            ..
        } => {
            let k = const_as_i64(mid, *rhs)?;
            shift_cell(
                expr_as_frame_cell(mid, *lhs, frame_bases, depth + 1)?,
                k.wrapping_neg(),
            )
        }
        _ => None,
    }
}

fn shift_cell(cell: FrameCell, delta: i64) -> Option<FrameCell> {
    match cell {
        FrameCell::Slot(s, o) => Some(FrameCell::Slot(s, o.checked_add(delta)?)),
        FrameCell::BaseReg(v, o) => Some(FrameCell::BaseReg(v, o.checked_add(delta)?)),
    }
}

/// If `id` is a value in `bases` plus a constant signed byte offset, return `Some(offset)`.
fn expr_derived_offset(
    mid: &MidFunc,
    id: ExprId,
    bases: &FastSet<ValueId>,
    depth: usize,
) -> Option<i64> {
    if depth > 16 {
        return None;
    }
    match mid.exprs.get(id.index())? {
        PureExpr::Value(v) => {
            if bases.contains(v) {
                Some(0)
            } else {
                None
            }
        }
        PureExpr::Cast { src, .. }
        | PureExpr::Extract {
            low_bit: 0, src, ..
        } => expr_derived_offset(mid, *src, bases, depth + 1),
        PureExpr::PtrSub { base, offset, .. } => {
            let b = expr_derived_offset(mid, *base, bases, depth + 1)?;
            Some(b.saturating_add(*offset))
        }
        PureExpr::FieldAccess {
            base, field_offset, ..
        } => {
            let b = expr_derived_offset(mid, *base, bases, depth + 1)?;
            let fo = i64::try_from(*field_offset).unwrap_or(i64::MAX);
            Some(b.saturating_add(fo))
        }
        PureExpr::PtrAdd {
            base,
            index,
            stride,
            ..
        } => {
            let b = expr_derived_offset(mid, *base, bases, depth + 1)?;
            if let Some(k) = const_as_i64(mid, *index) {
                Some(b.saturating_add(k.saturating_mul(*stride)))
            } else {
                Some(b)
            }
        }
        PureExpr::Binary {
            op: BinaryOp::Add,
            lhs,
            rhs,
            ..
        } => {
            if let Some(k) = const_as_i64(mid, *rhs) {
                Some(expr_derived_offset(mid, *lhs, bases, depth + 1)?.saturating_add(k))
            } else if let Some(k) = const_as_i64(mid, *lhs) {
                Some(expr_derived_offset(mid, *rhs, bases, depth + 1)?.saturating_add(k))
            } else {
                None
            }
        }
        PureExpr::Binary {
            op: BinaryOp::Sub,
            lhs,
            rhs,
            ..
        } => {
            let k = const_as_i64(mid, *rhs)?;
            Some(expr_derived_offset(mid, *lhs, bases, depth + 1)?.saturating_sub(k))
        }
        PureExpr::Select {
            then_val, else_val, ..
        } => expr_derived_offset(mid, *then_val, bases, depth + 1)
            .or_else(|| expr_derived_offset(mid, *else_val, bases, depth + 1)),
        _ => None,
    }
}

fn expr_matches_global(mid: &MidFunc, id: ExprId, global_addr: Address) -> bool {
    expr_global_deref_offset(mid, id, global_addr, 0) == Some(0)
}

fn expr_global_deref_offset(
    mid: &MidFunc,
    id: ExprId,
    global_addr: Address,
    depth: usize,
) -> Option<i64> {
    if depth > 12 {
        return None;
    }
    match mid.exprs.get(id.index())? {
        PureExpr::GlobalAddr { addr, .. } if *addr == global_addr => Some(0),
        PureExpr::Const { value, .. } if *value == u128::from(global_addr.offset) => Some(0),
        PureExpr::Cast { src, .. } => expr_global_deref_offset(mid, *src, global_addr, depth + 1),
        PureExpr::PtrSub { base, offset, .. } => Some(
            expr_global_deref_offset(mid, *base, global_addr, depth + 1)?.saturating_add(*offset),
        ),
        PureExpr::Binary {
            op: BinaryOp::Add,
            lhs,
            rhs,
            ..
        } => {
            if let Some(k) = const_as_i64(mid, *rhs) {
                Some(expr_global_deref_offset(mid, *lhs, global_addr, depth + 1)?.saturating_add(k))
            } else if let Some(k) = const_as_i64(mid, *lhs) {
                Some(expr_global_deref_offset(mid, *rhs, global_addr, depth + 1)?.saturating_add(k))
            } else {
                None
            }
        }
        PureExpr::Binary {
            op: BinaryOp::Sub,
            lhs,
            rhs,
            ..
        } => {
            let k = const_as_i64(mid, *rhs)?;
            Some(expr_global_deref_offset(mid, *lhs, global_addr, depth + 1)?.saturating_sub(k))
        }
        _ => None,
    }
}

fn const_as_i64(mid: &MidFunc, id: ExprId) -> Option<i64> {
    match mid.exprs.get(id.index())? {
        PureExpr::Const { bits, value } => {
            if *bits == 0 || *bits > 64 {
                None
            } else if *bits == 64 {
                Some(*value as i64)
            } else {
                let sign_bit = 1u128 << (*bits - 1);
                let mask = (1u128 << *bits) - 1;
                let v = *value & mask;
                if (v & sign_bit) != 0 {
                    Some((v | !mask) as i64)
                } else {
                    Some(v as i64)
                }
            }
        }
        _ => None,
    }
}
