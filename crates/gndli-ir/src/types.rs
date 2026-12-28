//! Constraint-based lattice type inference, pointer arithmetic recovery, and `void *` guard.
//!
//! Specificity lattice (most specific to least specific):
//! `Concrete(Struct/Union/Array/Enum/FuncProto)` > `Ptr` > `Float` > `Bool` > `Uint` > `Sint`
//! > `Int { signed: None }` > `Unknown` > `Void`.
//!
//! Respects `TypeLock::Hard` locks from `User`, `Agent`, or `DWARF` provenance and never
//! collapses an untyped dereferenced pointer to synthetic `void *`.

use std::collections::BTreeSet;

use gndli_core::{ProgramView, ProvenanceKind, TypeDef, TypeId, TypeStore};

use crate::dom::DomTree;
use crate::error::IrError;
use crate::ir::{
    BinaryOp, CastKind, EffectOp, ExprId, InferredType, IrDiagnostic, IrDiagnosticKind, MidFunc,
    PureExpr, TypeLock, UnaryOp, sext_u128,
};
use crate::types_ptr::{recover_global_addrs, recover_pointer_ops};

/// Summary statistics returned by [`infer_types`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TypeStats {
    /// Iterations executed by the constraint propagation loop.
    pub iterations: usize,
    /// Number of value/slot types refined.
    pub refinements: usize,
    /// Number of `PtrAdd` expressions recovered.
    pub ptr_adds: usize,
    /// Number of `PtrSub` expressions recovered.
    pub ptr_subs: usize,
    /// Number of `FieldAccess` expressions recovered.
    pub field_accesses: usize,
    /// Number of `GlobalAddr` expressions recovered.
    pub global_addrs: usize,
}

/// Return a numeric specificity rank for `ty` (higher = more specific).
#[must_use]
pub fn specificity_rank(ty: &InferredType, types: &TypeStore) -> u8 {
    match ty {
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
        InferredType::Ptr(inner) => {
            if matches!(inner.as_ref(), InferredType::Void) {
                7
            } else if is_by_val_aggregate_inferred(inner, types) {
                10
            } else {
                8
            }
        }
        InferredType::Concrete(tid) => {
            let resolved = match types.resolve_typedefs(*tid) {
                Ok(r) => r,
                Err(_e) => *tid,
            };
            match types.get(resolved) {
                Some(
                    TypeDef::Struct { .. }
                    | TypeDef::Union { .. }
                    | TypeDef::Array { .. }
                    | TypeDef::Enum { .. }
                    | TypeDef::FuncProto { .. },
                ) => 11,
                Some(TypeDef::Pointer { pointee, .. }) => {
                    let pr = match types.resolve_typedefs(*pointee) {
                        Ok(r) => r,
                        Err(_e) => *pointee,
                    };
                    if matches!(types.get(pr), Some(TypeDef::Void)) {
                        7
                    } else if is_by_val_aggregate_tid(pr, types) {
                        10
                    } else {
                        9
                    }
                }
                Some(TypeDef::Float { .. }) => 6,
                Some(TypeDef::Bool) => 5,
                Some(TypeDef::Int { signed: false, .. }) => 4,
                Some(TypeDef::Int { signed: true, .. }) => 3,
                Some(TypeDef::Void) => 0,
                Some(TypeDef::Opaque { .. } | TypeDef::Typedef { .. }) | None => 2,
            }
        }
    }
}

/// Choose the more specific of `current` and `candidate` under the type lattice.
///
/// If `lock == TypeLock::Hard`, `current` is always retained.
#[must_use]
pub fn meet_type(
    current: &InferredType,
    candidate: &InferredType,
    lock: TypeLock,
    types: &TypeStore,
) -> Option<InferredType> {
    if lock == TypeLock::Hard || current == candidate {
        return None;
    }
    // Never replace a concrete typed pointer or unknown pointer with synthetic `void *`.
    if is_void_ptr(candidate, types)
        && !matches!(current, InferredType::Void | InferredType::Unknown(_))
    {
        return None;
    }
    // Never downgrade a pointer to a struct/union/array with a narrower scalar pointer
    // (e.g. from an offset-0 field load/store).
    if is_agg_ptr(current, types) && is_any_ptr(candidate, types) && !is_agg_ptr(candidate, types) {
        return None;
    }
    if let (InferredType::Ptr(a), InferredType::Ptr(b)) = (current, candidate) {
        // Preserve `intN_t *` against an inferred `uintN_t *` of the same width so signed
        // array cursors are not flipped to unsigned by a single non-negative store/load.
        if matches!(
            (a.as_ref(), b.as_ref()),
            (InferredType::Sint(sa), InferredType::Uint(ub)) if sa == ub
        ) {
            return None;
        }
        if let Some(inner) = meet_type(a, b, TypeLock::Soft, types) {
            return Some(InferredType::Ptr(Box::new(inner)));
        }
        return None;
    }
    let rc = specificity_rank(current, types);
    let rn = specificity_rank(candidate, types);
    if rn > rc {
        Some(candidate.clone())
    } else {
        None
    }
}

/// Convert a `ProgramDb` [`TypeId`] into an [`InferredType`], preserving `Concrete` for named/
/// aggregate/pointer types.
#[must_use]
pub fn inferred_from_type_id(tid: TypeId, types: &TypeStore) -> InferredType {
    let resolved = match types.resolve_typedefs(tid) {
        Ok(r) => r,
        Err(_e) => tid,
    };
    match types.get(resolved) {
        Some(TypeDef::Void) => InferredType::Void,
        Some(TypeDef::Bool) => InferredType::Bool,
        Some(TypeDef::Int { bits, signed: true }) => InferredType::Sint(*bits),
        Some(TypeDef::Int {
            bits,
            signed: false,
        }) => InferredType::Uint(*bits),
        Some(TypeDef::Float { bits }) => InferredType::Float(*bits),
        Some(_) => InferredType::Concrete(tid),
        None => InferredType::Unknown(0),
    }
}

/// Run lattice type inference and pointer/field-access recovery on `func`.
pub fn infer_types(func: &mut MidFunc, view: &ProgramView) -> Result<TypeStats, IrError> {
    let mut stats = TypeStats::default();
    let types = view.types();

    // 1. Seed Hard locks from ProgramView function prototype.
    if let Some(frec) = view.function_at(func.entry_addr)
        && let Some(sig_id) = frec.signature
    {
        let is_hard = is_hard_provenance(frec.provenance.kind, &frec.provenance.source_note);
        let resolved_sig = match types.resolve_typedefs(sig_id) {
            Ok(r) => r,
            Err(_e) => sig_id,
        };
        if let Some(TypeDef::FuncProto { ret, params, .. }) = types.get(resolved_sig) {
            let is_by_val_agg = |tid: TypeId| {
                let r = match types.resolve_typedefs(tid) {
                    Ok(v) => v,
                    Err(_e) => tid,
                };
                matches!(
                    types.get(r),
                    Some(
                        TypeDef::Struct { .. }
                            | TypeDef::Union { .. }
                            | TypeDef::Array { .. }
                            | TypeDef::Opaque { .. }
                    )
                )
            };
            if !is_by_val_agg(*ret) && params.iter().all(|p| !is_by_val_agg(p.ty)) {
                for (idx, pdef) in params.iter().enumerate() {
                    if let Some(&vid) = func.params.get(idx) {
                        let ty = inferred_from_type_id(pdef.ty, types);
                        let info = &mut func.values[vid.index()];
                        if info.type_lock != TypeLock::Hard {
                            info.ty = ty;
                            if is_hard {
                                info.type_lock = TypeLock::Hard;
                            }
                            if info.name_hint.is_none() {
                                info.name_hint = pdef.name.clone();
                            }
                            stats.refinements += 1;
                        }
                    }
                }
                let ret_ty = inferred_from_type_id(*ret, types);
                if !matches!(ret_ty, InferredType::Void) {
                    let ret_bits = match &ret_ty {
                        InferredType::Uint(b)
                        | InferredType::Sint(b)
                        | InferredType::Float(b)
                        | InferredType::Int { bits: b, .. } => Some(*b),
                        _ => None,
                    };
                    for &rv in &func.returns.clone() {
                        let info = &mut func.values[rv.index()];
                        // On 32-bit targets a 64-bit return is split across `(r0, r1)`; never
                        // widen a 32-bit half-register SSA value to `Uint(64)`/`Sint(64)`.
                        if ret_bits.is_some_and(|rb| rb > u32::from(info.bits)) {
                            continue;
                        }
                        if info.type_lock != TypeLock::Hard {
                            info.ty = ret_ty.clone();
                            if is_hard {
                                info.type_lock = TypeLock::Hard;
                            }
                            stats.refinements += 1;
                        }
                    }
                }
            }
        }
    }

    // 2. Rewrite constant addresses matching known global symbols into `GlobalAddr`.
    stats.global_addrs += recover_global_addrs(func, view);

    // 2b. Identify SSA values that provably hold non-pointer scalars (narrow widths, small loads,
    //     boolean predicates, bitwise masks, or small non-zero integer tags/states) so `Ptr(_)`
    //     is never inferred onto integer tags/states/bytes.
    let non_ptr = crate::plt::collect_non_ptr_values(func);

    // 2c. Track `ValueId` addresses written by multiple `Store`s so a softly-inferred pointer
    //     type on a reused stack spill slot (e.g. `argv`, then `argv[2]`, then `strlen`) does not
    //     poison unrelated `Load`s from that same slot.
    let mut store_addr_counts: gndli_core::FastMap<crate::ir::ValueId, usize> =
        gndli_core::new_fast_map();
    for block in func.blocks.values() {
        for &eid in &block.effects {
            if let EffectOp::Store { addr, .. } = func.effects[eid.index()]
                && let PureExpr::Value(v) = func.exprs[addr.index()]
            {
                *store_addr_counts.entry(v).or_insert(0) += 1;
            }
        }
    }

    // 3. Iterative forward/backward constraint propagation (capped at 6 iterations).
    let dom = DomTree::compute(func);
    for iter in 0..6 {
        stats.iterations = iter + 1;
        let mut changed = 0usize;

        for &bb in &dom.rpo {
            let block_phis = func.blocks[&bb].phis.clone();
            for phi in &block_phis {
                let mut best = func.values[phi.dst.index()].ty.clone();
                let lock = func.values[phi.dst.index()].type_lock;
                let phi_forbids_ptr = non_ptr.contains(&phi.dst)
                    || phi.incoming.iter().any(|&(_, iv)| non_ptr.contains(&iv));
                for &(_, iv) in &phi.incoming {
                    let it = func.values[iv.index()].ty.clone();
                    if phi_forbids_ptr && is_any_ptr(&it, types) {
                        continue;
                    }
                    if let Some(m) = meet_type(&best, &it, lock, types) {
                        best = m;
                    }
                }
                if phi_forbids_ptr && is_any_ptr(&best, types) && lock != TypeLock::Hard {
                    best = InferredType::Unknown(u32::from(func.values[phi.dst.index()].bits));
                }
                if best != func.values[phi.dst.index()].ty && lock != TypeLock::Hard {
                    func.values[phi.dst.index()].ty = best.clone();
                    changed += 1;
                }
                // Backward: propagate phi type to incoming values (including struct/union/array
                // pointers when the phi itself is pointer-compatible, never onto `non_ptr` values).
                if !is_any_ptr(&best, types) || (!phi_forbids_ptr && is_agg_ptr(&best, types)) {
                    for &(_, iv) in &phi.incoming {
                        if is_any_ptr(&best, types) && non_ptr.contains(&iv) {
                            continue;
                        }
                        let ilock = func.values[iv.index()].type_lock;
                        if let Some(m) = meet_type(&func.values[iv.index()].ty, &best, ilock, types)
                        {
                            func.values[iv.index()].ty = m;
                            changed += 1;
                        }
                    }
                }
            }

            let effs = func.blocks[&bb].effects.clone();
            for eid in effs {
                let eff = func.effects[eid.index()].clone();
                match eff {
                    EffectOp::Assign { dst, expr } => {
                        let et = infer_expr_type(func, expr, view);
                        let dlock = func.values[dst.index()].type_lock;
                        if !(non_ptr.contains(&dst) && is_any_ptr(&et, types))
                            && let Some(m) =
                                meet_type(&func.values[dst.index()].ty, &et, dlock, types)
                        {
                            func.values[dst.index()].ty = m;
                            changed += 1;
                        }
                        let dst_ty = func.values[dst.index()].ty.clone();
                        changed += propagate_expr_backward(func, expr, &dst_ty, view, &non_ptr);
                    }
                    EffectOp::Load {
                        dst, addr, size, ..
                    } => {
                        let at = infer_expr_type(func, addr, view);
                        let is_reused_soft_slot = matches!(
                            func.exprs[addr.index()],
                            PureExpr::Value(v)
                                if func.values[v.index()].type_lock != TypeLock::Hard
                                    && !matches!(at, InferredType::Concrete(_))
                                    && store_addr_counts.get(&v).copied().unwrap_or(0) >= 2
                        );
                        if let Some(pointee) = pointee_type(&at, view)
                            && !is_by_val_aggregate_inferred(&pointee, types)
                            && !(non_ptr.contains(&dst) && is_any_ptr(&pointee, types))
                            && !(is_reused_soft_slot && is_any_ptr(&pointee, types))
                        {
                            let dlock = func.values[dst.index()].type_lock;
                            if let Some(m) =
                                meet_type(&func.values[dst.index()].ty, &pointee, dlock, types)
                            {
                                func.values[dst.index()].ty = m;
                                changed += 1;
                            }
                        }
                        // Backward: addr is a pointer to `dst`'s type (never synthetic `void *`).
                        let dt = non_void_elem_type(&func.values[dst.index()].ty, size);
                        let ptr_ty = InferredType::Ptr(Box::new(dt));
                        changed += propagate_expr_backward(func, addr, &ptr_ty, view, &non_ptr);
                    }
                    EffectOp::Store {
                        addr, val, size, ..
                    } => {
                        let at = infer_expr_type(func, addr, view);
                        // Only propagate a store destination's pointee type backward into `val`
                        // when `addr` has an authoritative/concrete/field-access type (not a
                        // softly inferred `Ptr(Ptr(..))` on a reused stack spill slot, which
                        // would otherwise poison unrelated `strlen`/scalar values stored later).
                        let addr_is_authoritative = matches!(
                            func.exprs[addr.index()],
                            PureExpr::FieldAccess { .. } | PureExpr::GlobalAddr { .. }
                        ) || matches!(at, InferredType::Concrete(_))
                            || matches!(
                                func.exprs[addr.index()],
                                PureExpr::Value(v) if func.values[v.index()].type_lock == TypeLock::Hard
                            );
                        if let Some(pointee) = pointee_type(&at, view)
                            && !is_by_val_aggregate_inferred(&pointee, types)
                            && (addr_is_authoritative || !is_any_ptr(&pointee, types))
                        {
                            changed += propagate_expr_backward(func, val, &pointee, view, &non_ptr);
                        }
                        let vt = non_void_elem_type(&infer_expr_type(func, val, view), size);
                        let ptr_ty = InferredType::Ptr(Box::new(vt));
                        changed += propagate_expr_backward(func, addr, &ptr_ty, view, &non_ptr);
                    }
                    EffectOp::LoadSlot { dst, slot, .. } => {
                        let st = func.slots[slot.index()].ty.clone();
                        let dlock = func.values[dst.index()].type_lock;
                        if let Some(m) = meet_type(&func.values[dst.index()].ty, &st, dlock, types)
                        {
                            func.values[dst.index()].ty = m;
                            changed += 1;
                        }
                    }
                    EffectOp::StoreSlot { slot, val, .. } => {
                        let vt = infer_expr_type(func, val, view);
                        let slock = func.slots[slot.index()].type_lock;
                        if let Some(m) = meet_type(&func.slots[slot.index()].ty, &vt, slock, types)
                        {
                            func.slots[slot.index()].ty = m;
                            changed += 1;
                        }
                    }
                    EffectOp::Call {
                        target, args, rets, ..
                    } => {
                        if let crate::ir::CallTarget::Direct(addr) = target
                            && let Some(frec) = view.function_at(addr)
                            && let Some(sig_id) = frec.signature
                            && let Ok(rsig) = types.resolve_typedefs(sig_id)
                            && let Some(TypeDef::FuncProto { ret, params, .. }) = types.get(rsig)
                        {
                            let has_agg = is_by_val_aggregate_tid(*ret, types)
                                || params.iter().any(|p| is_by_val_aggregate_tid(p.ty, types));
                            if !has_agg {
                                for (arg, pdef) in args.iter().zip(params.iter()) {
                                    let pt = inferred_from_type_id(pdef.ty, types);
                                    changed +=
                                        propagate_expr_backward(func, *arg, &pt, view, &non_ptr);
                                }
                                if let Some(&rv) = rets.first() {
                                    let rt = inferred_from_type_id(*ret, types);
                                    let rlock = func.values[rv.index()].type_lock;
                                    if let Some(m) =
                                        meet_type(&func.values[rv.index()].ty, &rt, rlock, types)
                                    {
                                        func.values[rv.index()].ty = m;
                                        changed += 1;
                                    }
                                }
                            }
                        }
                    }
                    EffectOp::CallOther { .. } | EffectOp::Nop => {}
                }
            }
        }

        // 4. Recover `FieldAccess`, `PtrAdd`, and `PtrSub` from typed pointer arithmetic.
        let pc = recover_pointer_ops(func, view);
        stats.ptr_adds += pc.ptr_adds;
        stats.ptr_subs += pc.ptr_subs;
        stats.field_accesses += pc.field_accesses;
        changed += pc.ptr_adds + pc.ptr_subs + pc.field_accesses;

        stats.refinements += changed;
        if changed == 0 {
            break;
        }
    }

    Ok(stats)
}

/// Validate that no `void *` pointer is dereferenced in `func`.
///
/// Returns one [`IrDiagnosticKind::SyntheticVoidPtrDeref`] diagnostic per offending `Load`/`Store`.
#[must_use]
pub fn validate_no_synthetic_void_ptr_deref(
    func: &MidFunc,
    view: &ProgramView,
) -> Vec<IrDiagnostic> {
    let mut diags = Vec::new();
    let types = view.types();
    for block in func.blocks.values() {
        for &eid in &block.effects {
            let addr_opt = match func.effects[eid.index()] {
                EffectOp::Load { addr, .. } | EffectOp::Store { addr, .. } => Some(addr),
                _ => None,
            };
            let Some(addr) = addr_opt else { continue };
            let base = unwrap_ptr_offset(func, addr);
            let ty = infer_expr_type(func, base, view);
            if is_void_ptr(&ty, types) {
                diags.push(IrDiagnostic::new(
                    IrDiagnosticKind::SyntheticVoidPtrDeref,
                    func.origin_addrs.get(eid.index()).copied().flatten(),
                    format!("effect {eid} dereferences void* expression {base}"),
                ));
            }
        }
    }
    diags
}

fn unwrap_ptr_offset(func: &MidFunc, id: ExprId) -> ExprId {
    match func.exprs[id.index()] {
        PureExpr::PtrSub { base, .. } | PureExpr::PtrAdd { base, .. } => base,
        PureExpr::Binary {
            op: BinaryOp::Add | BinaryOp::Sub,
            lhs,
            rhs,
            ..
        } if matches!(func.exprs[rhs.index()], PureExpr::Const { .. }) => lhs,
        _ => id,
    }
}

fn is_hard_provenance(kind: ProvenanceKind, note: &str) -> bool {
    matches!(kind, ProvenanceKind::User | ProvenanceKind::Agent)
        || note.to_ascii_lowercase().contains("dwarf")
}

fn is_void_ptr(ty: &InferredType, types: &TypeStore) -> bool {
    match ty {
        InferredType::Ptr(inner) => matches!(inner.as_ref(), InferredType::Void),
        InferredType::Concrete(tid) => {
            let r = match types.resolve_typedefs(*tid) {
                Ok(x) => x,
                Err(_e) => *tid,
            };
            if let Some(TypeDef::Pointer { pointee, .. }) = types.get(r) {
                let pr = match types.resolve_typedefs(*pointee) {
                    Ok(x) => x,
                    Err(_e) => *pointee,
                };
                matches!(types.get(pr), Some(TypeDef::Void))
            } else {
                false
            }
        }
        _ => false,
    }
}

fn non_void_elem_type(ty: &InferredType, size_bytes: u32) -> InferredType {
    if matches!(ty, InferredType::Void) {
        InferredType::Unknown(size_bytes.saturating_mul(8).max(8))
    } else {
        ty.clone()
    }
}

/// Infer the type of pure expression `id` bottom-up without mutating `func`.
#[must_use]
pub fn infer_expr_type(func: &MidFunc, id: ExprId, view: &ProgramView) -> InferredType {
    let types = view.types();
    match &func.exprs[id.index()] {
        PureExpr::Const { bits, .. } => InferredType::Int {
            bits: u32::from(*bits),
            signed: None,
        },
        PureExpr::Value(v) => func.values[v.index()].ty.clone(),
        PureExpr::Unary { op, bits, .. } => {
            if op.is_predicate() {
                InferredType::Bool
            } else if op.is_float() {
                InferredType::Float(u32::from(*bits))
            } else if matches!(op, UnaryOp::Neg) {
                InferredType::Sint(u32::from(*bits))
            } else {
                InferredType::Unknown(u32::from(*bits))
            }
        }
        PureExpr::Binary { op, bits, lhs, rhs } => {
            if op.is_predicate() {
                InferredType::Bool
            } else if op.is_float() {
                InferredType::Float(u32::from(*bits))
            } else if matches!(
                op,
                BinaryOp::SDiv | BinaryOp::SRem | BinaryOp::AShr | BinaryOp::SMin | BinaryOp::SMax
            ) {
                InferredType::Sint(u32::from(*bits))
            } else if matches!(
                op,
                BinaryOp::UDiv | BinaryOp::URem | BinaryOp::LShr | BinaryOp::UMin | BinaryOp::UMax
            ) {
                InferredType::Uint(u32::from(*bits))
            } else if matches!(op, BinaryOp::Add | BinaryOp::Sub) {
                let lt = infer_expr_type(func, *lhs, view);
                let rt = infer_expr_type(func, *rhs, view);
                if matches!(lt, InferredType::Ptr(_)) || is_concrete_ptr(&lt, types) {
                    if *op == BinaryOp::Sub
                        && (matches!(rt, InferredType::Ptr(_)) || is_concrete_ptr(&rt, types))
                    {
                        return InferredType::Sint(u32::from(*bits));
                    }
                    return infer_ptr_offset_type(func, *rhs, *op == BinaryOp::Sub, lt, types);
                }
                if *op == BinaryOp::Add
                    && (matches!(rt, InferredType::Ptr(_)) || is_concrete_ptr(&rt, types))
                {
                    return infer_ptr_offset_type(func, *lhs, false, rt, types);
                }
                InferredType::Unknown(u32::from(*bits))
            } else {
                InferredType::Unknown(u32::from(*bits))
            }
        }
        PureExpr::Cast { bits, kind, .. } => match kind {
            CastKind::IntToFloat | CastKind::FloatToFloat => InferredType::Float(u32::from(*bits)),
            CastKind::FloatToInt | CastKind::SExt => InferredType::Sint(u32::from(*bits)),
            CastKind::ZExt => InferredType::Uint(u32::from(*bits)),
            _ => InferredType::Unknown(u32::from(*bits)),
        },
        PureExpr::AddrOf { slot, .. } => {
            InferredType::Ptr(Box::new(func.slots[slot.index()].ty.clone()))
        }
        PureExpr::GlobalAddr { addr, .. } => {
            if let Some(sym) = view.symbols_at(*addr).first()
                && let Some(tid) = sym.ty
            {
                return InferredType::Ptr(Box::new(inferred_from_type_id(tid, types)));
            }
            InferredType::Ptr(Box::new(InferredType::Unknown(8)))
        }
        PureExpr::PtrAdd { base, stride, .. } => {
            let bt = infer_expr_type(func, *base, view);
            if let Some(agg_ty) = pointee_type_id(&bt, types)
                && let Ok(Some(sz)) = types.size_of(agg_ty)
            {
                if *stride > 0 && (*stride as u64) == sz {
                    return bt;
                }
                if *stride > 0
                    && let Some((elem_tid, esz)) = first_array_elem_type(types, agg_ty)
                    && (*stride as u64) == esz
                {
                    return InferredType::Ptr(Box::new(inferred_from_type_id(elem_tid, types)));
                }
                return InferredType::Ptr(Box::new(InferredType::Uint(8)));
            }
            bt
        }
        PureExpr::PtrSub { base, offset, .. } => {
            let bt = infer_expr_type(func, *base, view);
            if *offset != 0
                && let Some(agg_ty) = pointee_type_id(&bt, types)
                && let Ok(Some(sz)) = types.size_of(agg_ty)
                && (sz == 0 || offset.unsigned_abs() % sz != 0)
            {
                return InferredType::Ptr(Box::new(InferredType::Uint(8)));
            }
            bt
        }
        PureExpr::FieldAccess {
            struct_ty,
            field_offset,
            field_name,
            ..
        } => {
            if let Some(ft) = lookup_field_type(types, *struct_ty, *field_offset, field_name) {
                InferredType::Ptr(Box::new(inferred_from_type_id(ft, types)))
            } else {
                InferredType::Ptr(Box::new(InferredType::Unknown(8)))
            }
        }
        PureExpr::Select {
            bits,
            then_val,
            else_val,
            ..
        } => {
            let tt = infer_expr_type(func, *then_val, view);
            let et = infer_expr_type(func, *else_val, view);
            meet_type(&tt, &et, TypeLock::Soft, types).unwrap_or_else(|| {
                if specificity_rank(&tt, types) >= 2 {
                    tt
                } else {
                    InferredType::Unknown(u32::from(*bits))
                }
            })
        }
        PureExpr::Extract { bits, .. }
        | PureExpr::Insert { bits, .. }
        | PureExpr::Concat { bits, .. }
        | PureExpr::Unknown { bits, .. } => InferredType::Unknown(u32::from(*bits)),
    }
}

fn infer_ptr_offset_type(
    func: &MidFunc,
    offset: ExprId,
    negate: bool,
    ptr_ty: InferredType,
    types: &TypeStore,
) -> InferredType {
    let Some(agg_ty) = pointee_type_id(&ptr_ty, types) else {
        return ptr_ty;
    };
    if let PureExpr::Const { bits, value } = func.exprs[offset.index()]
        && bits <= 64
    {
        let sc = sext_u128(value, bits) as i64;
        let off = if negate { sc.wrapping_neg() } else { sc };
        if off == 0 {
            return ptr_ty;
        }
        if off > 0
            && let Some((_, fty)) = lookup_field_at(types, agg_ty, off as u64, None)
        {
            return InferredType::Ptr(Box::new(inferred_from_type_id(fty, types)));
        }
        return InferredType::Ptr(Box::new(InferredType::Unknown(8)));
    }
    let sz = types.size_of(agg_ty).ok().flatten().unwrap_or(0); // HYGIENE: unsized aggregate falls back to ptr_ty
    if sz > 0 && crate::plt::is_const_stride_expr(func, offset, sz) {
        return ptr_ty;
    }
    if let Some((elem_tid, esz)) = first_array_elem_type(types, agg_ty)
        && crate::plt::is_const_stride_expr(func, offset, esz)
    {
        return InferredType::Ptr(Box::new(inferred_from_type_id(elem_tid, types)));
    }
    if sz > 0 {
        return InferredType::Ptr(Box::new(InferredType::Uint(8)));
    }
    ptr_ty
}

fn first_array_elem_type(types: &TypeStore, agg_ty: TypeId) -> Option<(TypeId, u64)> {
    let r = types.resolve_typedefs(agg_ty).unwrap_or(agg_ty);
    let TypeDef::Struct { fields, .. } = types.get(r)? else {
        return None;
    };
    let f0 = fields.iter().find(|f| f.offset == 0)?;
    let fr = types.resolve_typedefs(f0.ty).unwrap_or(f0.ty);
    let TypeDef::Array { elem, len } = types.get(fr)? else {
        return None;
    };
    if *len == 0 {
        return None;
    }
    let Ok(Some(esz)) = types.size_of(*elem) else {
        return None;
    };
    (esz > 0).then_some((*elem, esz))
}

fn is_any_ptr(ty: &InferredType, types: &TypeStore) -> bool {
    matches!(ty, InferredType::Ptr(_)) || is_concrete_ptr(ty, types)
}

fn propagate_expr_backward(
    func: &mut MidFunc,
    id: ExprId,
    expected: &InferredType,
    view: &ProgramView,
    non_ptr: &BTreeSet<crate::ir::ValueId>,
) -> usize {
    let types = view.types();
    match func.exprs[id.index()].clone() {
        PureExpr::Value(v) => {
            if non_ptr.contains(&v) && is_any_ptr(expected, types) {
                return 0;
            }
            let lock = func.values[v.index()].type_lock;
            if let Some(m) = meet_type(&func.values[v.index()].ty, expected, lock, types) {
                func.values[v.index()].ty = m;
                return 1;
            }
            0
        }
        PureExpr::Binary { op, lhs, rhs, .. } => {
            let mut count = 0;
            let lb = u32::from(func.expr_bits(lhs).unwrap_or(32));
            match op {
                BinaryOp::SLt
                | BinaryOp::SLe
                | BinaryOp::SGt
                | BinaryOp::SGe
                | BinaryOp::SDiv
                | BinaryOp::SRem
                | BinaryOp::SMin
                | BinaryOp::SMax => {
                    let s = InferredType::Sint(lb);
                    count += propagate_expr_backward(func, lhs, &s, view, non_ptr);
                    count += propagate_expr_backward(func, rhs, &s, view, non_ptr);
                }
                BinaryOp::ULt
                | BinaryOp::ULe
                | BinaryOp::UGt
                | BinaryOp::UGe
                | BinaryOp::UDiv
                | BinaryOp::URem
                | BinaryOp::UMin
                | BinaryOp::UMax => {
                    let u = InferredType::Uint(lb);
                    count += propagate_expr_backward(func, lhs, &u, view, non_ptr);
                    count += propagate_expr_backward(func, rhs, &u, view, non_ptr);
                }
                BinaryOp::FAdd
                | BinaryOp::FSub
                | BinaryOp::FMul
                | BinaryOp::FDiv
                | BinaryOp::FEq
                | BinaryOp::FNe
                | BinaryOp::FLt
                | BinaryOp::FLe => {
                    let f = InferredType::Float(lb);
                    count += propagate_expr_backward(func, lhs, &f, view, non_ptr);
                    count += propagate_expr_backward(func, rhs, &f, view, non_ptr);
                }
                _ => {}
            }
            count
        }
        _ => 0,
    }
}

fn is_agg_ptr(ty: &InferredType, types: &TypeStore) -> bool {
    match ty {
        InferredType::Ptr(inner) => is_by_val_aggregate_inferred(inner, types),
        InferredType::Concrete(tid) => {
            let r = types.resolve_typedefs(*tid).unwrap_or(*tid);
            matches!(
                types.get(r),
                Some(TypeDef::Pointer { pointee, .. }) if is_by_val_aggregate_tid(*pointee, types)
            )
        }
        _ => false,
    }
}

pub(crate) fn is_concrete_ptr(ty: &InferredType, types: &TypeStore) -> bool {
    let InferredType::Concrete(tid) = ty else {
        return false;
    };
    let r = match types.resolve_typedefs(*tid) {
        Ok(x) => x,
        Err(_e) => *tid,
    };
    matches!(types.get(r), Some(TypeDef::Pointer { .. }))
}

fn pointee_type(ty: &InferredType, view: &ProgramView) -> Option<InferredType> {
    let types = view.types();
    match ty {
        InferredType::Ptr(inner) => Some((**inner).clone()),
        InferredType::Concrete(tid) => {
            let r = match types.resolve_typedefs(*tid) {
                Ok(x) => x,
                Err(_e) => *tid,
            };
            if let Some(TypeDef::Pointer { pointee, .. }) = types.get(r) {
                Some(inferred_from_type_id(*pointee, types))
            } else {
                None
            }
        }
        _ => None,
    }
}

pub(crate) fn pointee_type_id(ty: &InferredType, types: &TypeStore) -> Option<TypeId> {
    match ty {
        InferredType::Ptr(inner) => match inner.as_ref() {
            InferredType::Concrete(tid) => types.resolve_typedefs(*tid).ok(), // HYGIENE: unresolved type simply yields None
            _ => None,
        },
        InferredType::Concrete(tid) => {
            let r = types.resolve_typedefs(*tid).ok()?; // HYGIENE: unresolved type simply yields None
            if let Some(TypeDef::Pointer { pointee, .. }) = types.get(r) {
                types.resolve_typedefs(*pointee).ok() // HYGIENE: unresolved pointee yields None
            } else {
                None
            }
        }
        _ => None,
    }
}

pub(crate) fn lookup_field_at(
    types: &TypeStore,
    agg_ty: TypeId,
    offset: u64,
    access_size: Option<u32>,
) -> Option<(String, TypeId)> {
    let r = match types.resolve_typedefs(agg_ty) {
        Ok(x) => x,
        Err(_e) => agg_ty,
    };
    let fields = match types.get(r) {
        Some(TypeDef::Struct { fields, .. } | TypeDef::Union { fields, .. }) => fields,
        _ => return None,
    };
    // Prefer exact offset + matching size (disambiguates union members of distinct widths).
    if let Some(sz) = access_size {
        for f in fields {
            if f.offset == offset
                && let Ok(Some(fsz)) = types.size_of(f.ty)
                && fsz == u64::from(sz)
                && fields.iter().filter(|x| x.offset == offset).count() == 1
                && !is_by_val_aggregate_tid(f.ty, types)
            {
                return Some((f.name.clone(), f.ty));
            }
        }
        return None;
    }
    if fields.iter().filter(|x| x.offset == offset).count() != 1 {
        return None;
    }
    fields
        .iter()
        .find(|f| f.offset == offset && !is_by_val_aggregate_tid(f.ty, types))
        .map(|f| (f.name.clone(), f.ty))
}

fn is_by_val_aggregate_tid(tid: TypeId, types: &TypeStore) -> bool {
    let r = match types.resolve_typedefs(tid) {
        Ok(v) => v,
        Err(_e) => tid,
    };
    matches!(
        types.get(r),
        Some(
            TypeDef::Struct { .. }
                | TypeDef::Union { .. }
                | TypeDef::Array { .. }
                | TypeDef::Opaque { .. }
        )
    )
}

fn is_by_val_aggregate_inferred(ty: &InferredType, types: &TypeStore) -> bool {
    match ty {
        InferredType::Concrete(tid) => is_by_val_aggregate_tid(*tid, types),
        _ => false,
    }
}

fn lookup_field_type(types: &TypeStore, agg_ty: TypeId, offset: u64, name: &str) -> Option<TypeId> {
    let r = match types.resolve_typedefs(agg_ty) {
        Ok(x) => x,
        Err(_e) => agg_ty,
    };
    let fields = match types.get(r) {
        Some(TypeDef::Struct { fields, .. } | TypeDef::Union { fields, .. }) => fields,
        _ => return None,
    };
    fields
        .iter()
        .find(|f| f.offset == offset && f.name == name)
        .or_else(|| fields.iter().find(|f| f.offset == offset))
        .map(|f| f.ty)
}
