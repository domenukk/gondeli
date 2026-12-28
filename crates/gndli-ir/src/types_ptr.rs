// SPDX-License-Identifier: MIT OR Apache-2.0
//! Global-address and typed pointer-arithmetic (`PtrAdd`, `PtrSub`, `FieldAccess`) recovery
//! helpers for [`crate::types`].

use gndli_core::{Address, FastMap, FastSet, ProgramView, new_fast_map, new_fast_set};

use crate::ir::{BinaryOp, EffectOp, ExprId, InferredType, MidFunc, PureExpr, ValueId, sext_u128};
use crate::types::{infer_expr_type, is_concrete_ptr, lookup_field_at, pointee_type_id};

/// Maximum constant stride accepted when recovering `PtrAdd` scaled indices.
const MAX_PTR_STRIDE: i64 = 65_536;

/// Maximum left-shift exponent accepted when recovering `PtrAdd` scaled indices.
const MAX_PTR_SHIFT: u128 = 16;

/// Maximum SSA `Assign` unwrap depth in [`match_scaled_index`].
const MAX_SCALE_DEPTH: usize = 2;

/// Rewrite constant `Load`/`Store` addresses matching known global symbols into `GlobalAddr`.
pub(crate) fn recover_global_addrs(func: &mut MidFunc, view: &ProgramView) -> usize {
    let mut sym_addrs: FastSet<Address> = new_fast_set();
    for sym in view.symbols() {
        let _ins = sym_addrs.insert(sym.addr);
    }
    if sym_addrs.is_empty() {
        return 0;
    }
    let mut count = 0usize;
    let bbs: Vec<_> = func.blocks.keys().copied().collect();
    for bb in bbs {
        let effs = func.blocks[&bb].effects.clone();
        for eid in effs {
            let (addr_expr, is_load) = match func.effects[eid.index()] {
                EffectOp::Load { addr, .. } => (addr, true),
                EffectOp::Store { addr, .. } => (addr, false),
                _ => continue,
            };
            if let PureExpr::Const { bits, value } = func.exprs[addr_expr.index()]
                && bits == func.addr_bits
                && let Ok(off) = u64::try_from(value)
            {
                let a = Address::new(func.default_space, off);
                if sym_addrs.contains(&a) {
                    let ga = func.alloc_expr(PureExpr::GlobalAddr { bits, addr: a });
                    match &mut func.effects[eid.index()] {
                        EffectOp::Load { addr, .. } if is_load => *addr = ga,
                        EffectOp::Store { addr, .. } if !is_load => *addr = ga,
                        _ => {}
                    }
                    count += 1;
                }
            }
        }
    }
    count
}

/// Counts of recovered pointer operations returned by [`recover_pointer_ops`].
#[derive(Clone, Copy, Default)]
pub(crate) struct PtrOpCounts {
    pub(crate) ptr_adds: usize,
    pub(crate) ptr_subs: usize,
    pub(crate) field_accesses: usize,
}

/// Recover `FieldAccess`, `PtrAdd`, and `PtrSub` expressions from typed pointer arithmetic.
pub(crate) fn recover_pointer_ops(func: &mut MidFunc, view: &ProgramView) -> PtrOpCounts {
    let mut counts = PtrOpCounts::default();
    let mut defs: FastMap<ValueId, ExprId> = new_fast_map();
    for eff in &func.effects {
        if let EffectOp::Assign { dst, expr } = *eff {
            defs.insert(dst, expr);
        }
    }
    let bbs: Vec<_> = func.blocks.keys().copied().collect();

    for bb in bbs {
        let effs = func.blocks[&bb].effects.clone();
        for eid in effs {
            let eff = func.effects[eid.index()].clone();
            match eff {
                EffectOp::Load { addr, size, .. } => {
                    if let Some((ne, kind)) =
                        rewrite_ptr_expr(func, addr, Some(size), view, &defs, true)
                    {
                        if let EffectOp::Load {
                            addr: ref mut a, ..
                        } = func.effects[eid.index()]
                        {
                            *a = ne;
                        }
                        bump_ptr_stat(kind, &mut counts);
                    }
                }
                EffectOp::Store { addr, size, .. } => {
                    if let Some((ne, kind)) =
                        rewrite_ptr_expr(func, addr, Some(size), view, &defs, true)
                    {
                        if let EffectOp::Store {
                            addr: ref mut a, ..
                        } = func.effects[eid.index()]
                        {
                            *a = ne;
                        }
                        bump_ptr_stat(kind, &mut counts);
                    }
                }
                EffectOp::Assign { expr, .. } => {
                    if let Some((ne, kind)) = rewrite_ptr_expr(func, expr, None, view, &defs, false)
                    {
                        if let EffectOp::Assign {
                            expr: ref mut e, ..
                        } = func.effects[eid.index()]
                        {
                            *e = ne;
                        }
                        bump_ptr_stat(kind, &mut counts);
                    }
                }
                _ => {}
            }
        }
    }
    counts
}

#[derive(Clone, Copy)]
enum PtrRewriteKind {
    Add,
    Sub,
    Field,
}

fn bump_ptr_stat(k: PtrRewriteKind, counts: &mut PtrOpCounts) {
    match k {
        PtrRewriteKind::Add => counts.ptr_adds += 1,
        PtrRewriteKind::Sub => counts.ptr_subs += 1,
        PtrRewriteKind::Field => counts.field_accesses += 1,
    }
}

fn rewrite_ptr_expr(
    func: &mut MidFunc,
    id: ExprId,
    access_size: Option<u32>,
    view: &ProgramView,
    defs: &FastMap<ValueId, ExprId>,
    is_deref: bool,
) -> Option<(ExprId, PtrRewriteKind)> {
    let types = view.types();
    let expr = func.exprs[id.index()].clone();
    match expr {
        PureExpr::Binary {
            op: op @ (BinaryOp::Add | BinaryOp::Sub),
            bits,
            lhs,
            rhs,
        } if bits == func.addr_bits => {
            let lt = infer_expr_type(func, lhs, view);
            let l_is_ptr = matches!(lt, InferredType::Ptr(_)) || is_concrete_ptr(&lt, types);
            let rt = infer_expr_type(func, rhs, view);
            let r_is_ptr = op == BinaryOp::Add
                && (matches!(rt, InferredType::Ptr(_)) || is_concrete_ptr(&rt, types));
            // Allow `base + scaled_index` even on untyped/stack derefs (or commuted `scaled + base`).
            if op == BinaryOp::Add {
                if let Some((index, stride)) = match_scaled_index(func, rhs, defs, 0)
                    && (l_is_ptr
                        || (is_deref
                            && access_size.is_some_and(|sz| stride > 0 && stride as u32 == sz)
                            && !matches!(func.exprs[lhs.index()], PureExpr::Const { .. })))
                    && match_scaled_index(func, lhs, defs, 0).is_none()
                {
                    let pa = func.alloc_expr(PureExpr::PtrAdd {
                        bits,
                        base: lhs,
                        index,
                        stride,
                    });
                    return Some((pa, PtrRewriteKind::Add));
                }
                if let Some((index, stride)) = match_scaled_index(func, lhs, defs, 0)
                    && (r_is_ptr
                        || (is_deref
                            && access_size.is_some_and(|sz| stride > 0 && stride as u32 == sz)
                            && !matches!(func.exprs[rhs.index()], PureExpr::Const { .. })))
                {
                    let pa = func.alloc_expr(PureExpr::PtrAdd {
                        bits,
                        base: rhs,
                        index,
                        stride,
                    });
                    return Some((pa, PtrRewriteKind::Add));
                }
            }
            if !l_is_ptr {
                if r_is_ptr
                    && is_deref
                    && access_size == Some(1)
                    && !matches!(func.exprs[lhs.index()], PureExpr::Const { .. })
                {
                    let pa = func.alloc_expr(PureExpr::PtrAdd {
                        bits,
                        base: rhs,
                        index: lhs,
                        stride: 1,
                    });
                    return Some((pa, PtrRewriteKind::Add));
                }
                return None;
            }
            // Case 1: `base + const` / `base - const`.
            if let PureExpr::Const {
                bits: cb,
                value: cv,
            } = func.exprs[rhs.index()]
                && cb <= 64
            {
                let signed_c = sext_u128(cv, cb) as i64;
                let off = if op == BinaryOp::Sub {
                    signed_c.checked_neg()?
                } else {
                    signed_c
                };
                if off >= 0
                    && let Some(agg_ty) = pointee_type_id(&lt, types)
                    && let Some((fname, _)) =
                        lookup_field_at(types, agg_ty, off as u64, access_size)
                {
                    let fa = func.alloc_expr(PureExpr::FieldAccess {
                        bits,
                        base: lhs,
                        struct_ty: agg_ty,
                        field_offset: off as u64,
                        field_name: fname,
                    });
                    return Some((fa, PtrRewriteKind::Field));
                }
                if off != 0 {
                    let ps = func.alloc_expr(PureExpr::PtrSub {
                        bits,
                        base: lhs,
                        offset: off,
                    });
                    return Some((ps, PtrRewriteKind::Sub));
                }
            }
            // Case 2: byte-stride `base + index` on typed pointer deref of width 1.
            if op == BinaryOp::Add
                && is_deref
                && access_size == Some(1)
                && !r_is_ptr
                && !matches!(func.exprs[rhs.index()], PureExpr::Const { .. })
            {
                let pa = func.alloc_expr(PureExpr::PtrAdd {
                    bits,
                    base: lhs,
                    index: rhs,
                    stride: 1,
                });
                return Some((pa, PtrRewriteKind::Add));
            }
            None
        }
        // Dereference of `base` at offset 0 pointing directly to a Struct/Union -> `base->field0`.
        PureExpr::Value(_) | PureExpr::GlobalAddr { .. } if is_deref => {
            let bt = infer_expr_type(func, id, view);
            let agg_ty = pointee_type_id(&bt, types)?;
            let bits = func.expr_bits(id)?;
            let (fname, _) = lookup_field_at(types, agg_ty, 0, access_size)?;
            let fa = func.alloc_expr(PureExpr::FieldAccess {
                bits,
                base: id,
                struct_ty: agg_ty,
                field_offset: 0,
                field_name: fname,
            });
            Some((fa, PtrRewriteKind::Field))
        }
        _ => None,
    }
}

fn match_scaled_index(
    func: &MidFunc,
    id: ExprId,
    defs: &FastMap<ValueId, ExprId>,
    depth: usize,
) -> Option<(ExprId, i64)> {
    if depth > MAX_SCALE_DEPTH {
        return None;
    }
    match func.exprs[id.index()] {
        PureExpr::Value(v) => {
            let &d = defs.get(&v)?;
            match_scaled_index(func, d, defs, depth + 1)
        }
        PureExpr::Binary {
            op: BinaryOp::Mul,
            lhs,
            rhs,
            ..
        } => {
            if let PureExpr::Const { bits, value } = func.exprs[rhs.index()]
                && bits <= 64
            {
                let s = sext_u128(value, bits) as i64;
                if s > 0 && s <= MAX_PTR_STRIDE {
                    return Some((lhs, s));
                }
            }
            if let PureExpr::Const { bits, value } = func.exprs[lhs.index()]
                && bits <= 64
            {
                let s = sext_u128(value, bits) as i64;
                if s > 0 && s <= MAX_PTR_STRIDE {
                    return Some((rhs, s));
                }
            }
            None
        }
        PureExpr::Binary {
            op: BinaryOp::Shl,
            lhs,
            rhs,
            ..
        } => {
            if let PureExpr::Const { value, .. } = func.exprs[rhs.index()]
                && (1..=MAX_PTR_SHIFT).contains(&value)
            {
                return Some((lhs, 1i64 << (value as u32)));
            }
            None
        }
        _ => None,
    }
}
