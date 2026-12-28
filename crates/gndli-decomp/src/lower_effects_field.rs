// SPDX-License-Identifier: MIT OR Apache-2.0
//! Struct-member recovery for memory loads/stores in [`crate::lower_effects`].

use std::collections::BTreeSet;

use gndli_core::{Address, BlockId};
use gndli_ir::{EffectOp, ExprId, PureExpr, Terminator};

use crate::ast::{AstExpr, AstExprKind, AstStmt, AstStmtKind, AstType};
use crate::lower_ast::{LowerCtx, expr_is_stack_based};
use crate::lower_fields::{
    build_member_chain, ensure_struct_ptr_base, find_nested_struct_field,
    find_unique_named_struct_field, make_member_expr,
};
use crate::lower_float::coerce_float_assign;

impl LowerCtx<'_> {
    pub(crate) fn try_recover_struct_member(
        &self,
        addr_id: ExprId,
        size: u32,
        elem_ty: &AstType,
        origin: Option<Address>,
    ) -> Option<AstExpr> {
        use gndli_ir::BinaryOp;

        // Peel only `Implied` SSA wrapper definitions (guaranteed non-clobbered) and `Cast`s to
        // expose `PtrSub` / `Add(base, off)` or a direct offset-0 typed struct base.
        let mut cur_addr = addr_id;
        for _ in 0..4 {
            match self.func.exprs.get(cur_addr.index()) {
                Some(PureExpr::Value(v))
                    if self
                        .func
                        .values
                        .get(v.index())
                        .is_some_and(|i| i.is_implied()) =>
                {
                    if let Some(&(def, _)) = self.assign_defs.get(v) {
                        cur_addr = def;
                    } else {
                        break;
                    }
                }
                Some(PureExpr::Cast { src, .. }) => cur_addr = *src,
                _ => break,
            }
        }
        let (base_id, off) = match self.func.exprs.get(cur_addr.index())? {
            PureExpr::PtrSub { base, offset, .. } if *offset >= 0 => (*base, *offset as u64),
            PureExpr::Binary {
                op: BinaryOp::Add,
                lhs,
                rhs,
                ..
            } => {
                if let Some(PureExpr::Const { value, .. }) = self.func.exprs.get(rhs.index())
                    && *value <= 0x10_000
                {
                    (*lhs, *value as u64)
                } else {
                    (cur_addr, 0)
                }
            }
            _ => (cur_addr, 0),
        };
        if expr_is_stack_based(self.func, base_id) {
            return None;
        }
        if let Some(PureExpr::PtrAdd {
            base: arr_base,
            index: arr_idx,
            stride,
            ..
        }) = self.func.exprs.get(base_id.index())
            && *stride > 0
        {
            let ab = self.lower_expr(*arr_base, origin, 0, &mut BTreeSet::new());
            let mut stid_opt = match &ab.ty {
                AstType::Ptr { pointee, .. } => match pointee.as_ref() {
                    AstType::Named {
                        kind,
                        type_id: Some(t),
                        ..
                    } if kind == "struct" || kind.is_empty() => Some(*t),
                    _ => None,
                },
                _ => None,
            };
            if stid_opt.is_none()
                && let Some(PureExpr::Value(av)) = self.func.exprs.get(arr_base.index())
            {
                stid_opt = self
                    .struct_base_hints
                    .get(&crate::lower_fields::BaseKey::of(self.func, *av))
                    .copied();
            }
            let store = self.view.types();
            if let Some(stid) = stid_opt
                && let Ok(Some(ssz)) = store.size_of(stid)
                && ssz == *stride as u64
                && let Some((chain, fty)) = find_nested_struct_field(store, stid, off, size, 0)
            {
                let typed_ab = ensure_struct_ptr_base(ab, store, stid, origin);
                let idx_e = self.lower_expr(*arr_idx, origin, 0, &mut BTreeSet::new());
                let elem_st = match &typed_ab.ty {
                    AstType::Ptr { pointee, .. } => (**pointee).clone(),
                    _ => AstType::Void,
                };
                let mut cur = AstExpr::new(
                    AstExprKind::Index {
                        base: Box::new(typed_ab),
                        index: Box::new(idx_e),
                    },
                    elem_st,
                    origin,
                );
                for (i, fname) in chain.iter().enumerate() {
                    let is_last = i + 1 == chain.len();
                    let sty = if is_last && fty != AstType::Void {
                        fty.clone()
                    } else if is_last {
                        elem_ty.clone()
                    } else {
                        AstType::Void
                    };
                    cur = make_member_expr(cur, fname.clone(), false, sty, origin);
                }
                return Some(cur);
            }
        }
        let base_expr = self.lower_expr(base_id, origin, 0, &mut BTreeSet::new());
        if matches!(
            base_expr.kind,
            AstExprKind::IntLit(_) | AstExprKind::StrLit(_) | AstExprKind::Global { .. }
        ) {
            return None;
        }
        let store = self.view.types();
        // If `base_expr` already carries a concrete struct pointer type, match strictly inside it
        // (including offset 0 and recursively through nested struct members like `r->pos.x`).
        if let AstType::Ptr { pointee, .. } = &base_expr.ty
            && let AstType::Named {
                kind,
                type_id: Some(tid),
                ..
            } = pointee.as_ref()
            && (kind == "struct" || kind.is_empty())
            && let Some((chain, fty)) = find_nested_struct_field(store, *tid, off, size, 0)
        {
            let mut cur = base_expr;
            for (i, fname) in chain.iter().enumerate() {
                let is_last = i + 1 == chain.len();
                let step_ty = if is_last {
                    if fty == AstType::Void {
                        elem_ty.clone()
                    } else {
                        fty.clone()
                    }
                } else {
                    AstType::Void
                };
                cur = make_member_expr(cur, fname.clone(), i == 0, step_ty, origin);
            }
            return Some(cur);
        }

        // Also check access-profile struct-base hints inferred across all accesses of `base_id`.
        if let Some(PureExpr::Value(bv)) = self.func.exprs.get(base_id.index()) {
            let bk = crate::lower_fields::BaseKey::of(self.func, *bv);
            if let Some(&tid) = self.struct_base_hints.get(&bk)
                && let Some((chain, fty)) = find_nested_struct_field(store, tid, off, size, 0)
            {
                let cur = ensure_struct_ptr_base(base_expr, store, tid, origin);
                return Some(build_member_chain(cur, &chain, &fty, elem_ty, origin));
            }
        }

        // Untyped fallback requires a strictly positive offset and MUST NEVER override a known
        // primitive pointer (`uint64_t *`, `int32_t *`, `uint8_t *`) or guess a system struct.
        if off == 0 {
            return None;
        }
        let is_known_prim_ptr = match &base_expr.ty {
            AstType::Ptr { pointee, .. } => matches!(
                pointee.as_ref(),
                AstType::Int { .. }
                    | AstType::Float { .. }
                    | AstType::Bool
                    | AstType::Ptr { .. }
                    | AstType::Array { .. }
            ),
            AstType::Named { name, .. } => name == "const char *" || name == "char *",
            _ => false,
        };
        if is_known_prim_ptr {
            return None;
        }

        // Otherwise match when `store` has a UNIQUE non-empty named `Struct` with a scalar/ptr
        // field (including nested struct chains like `meta.tag`) at non-zero `off` of exact size.
        let (sname, tid, chain, fty) = match self.struct_fields {
            Some(idx) => {
                let h = idx.lookup(off, size)?;
                (h.sname.clone(), h.tid, h.chain.clone(), h.fty.clone())
            }
            None => find_unique_named_struct_field(store, off, size)?,
        };
        let struct_ptr = AstType::ptr(AstType::Named {
            kind: "struct".to_string(),
            name: sname,
            type_id: Some(tid),
        });
        let cast_base = AstExpr::new(
            AstExprKind::Cast {
                target: struct_ptr.clone(),
                expr: Box::new(base_expr),
            },
            struct_ptr,
            origin,
        );
        Some(build_member_chain(cast_base, &chain, &fty, elem_ty, origin))
    }
}

impl LowerCtx<'_> {
    /// Return `true` only when `ty` is a genuine 64-bit integer/unknown value returned across
    /// a 32-bit GP register pair (`(r0, r1)`, `(eax, edx)`, `(a0, a1)`). Explicitly excludes
    /// 32-bit pointers, arrays, floats (returned in FP regs on hardfp), and non-64-bit `Named`
    /// types (since `AstType::bit_width()` returns 64 for `Ptr`/`Array`/`Named`).
    pub(crate) fn is_pair_return_ty(&self, ty: &AstType, tid: Option<gndli_core::TypeId>) -> bool {
        is_pair_return_ast_ty(self.abi.ptr_bits, self.view.types(), ty, tid)
    }

    fn combine_pair_endian(&self, r0: AstExpr, r1: AstExpr, addr: Option<Address>) -> AstExpr {
        if self.view.endian() == gndli_core::Endianness::Big {
            crate::lower_narrow::combine_u32_pair(r0, r1, addr)
        } else {
            crate::lower_narrow::combine_u32_pair(r1, r0, addr)
        }
    }

    pub(crate) fn lower_return(&self, bid: BlockId, addr: Address) -> AstStmt {
        if self.proto.ret_ty == AstType::Void {
            return AstStmt::new(AstStmtKind::Return(None), Some(addr));
        }
        let want_pair = self.is_pair_return_ty(&self.proto.ret_ty, self.proto.ret_type_id);
        if let Some(block) = self.func.block(bid) {
            // 1. Explicit `Terminator::Return(vals)`.
            if let Terminator::Return(vals) = &block.term
                && let Some(&first) = vals.first()
            {
                let lo = self.lower_expr(first, Some(addr), 0, &mut BTreeSet::new());
                let combined = if want_pair && self.func.expr_bits(first).is_some_and(|b| b <= 32) {
                    let hi_expr = vals
                        .get(1)
                        .map(|&s| self.lower_expr(s, Some(addr), 0, &mut BTreeSet::new()))
                        .or_else(|| {
                            self.last_ret_hi_val
                                .map(|hv| self.lower_value(hv, Some(addr), 0, &mut BTreeSet::new()))
                        });
                    if let Some(hi) = hi_expr {
                        self.combine_pair_endian(lo, hi, Some(addr))
                    } else {
                        lo
                    }
                } else {
                    lo
                };
                let e = coerce_float_assign(combined, &self.proto.ret_ty, Some(addr));
                return AstStmt::new(AstStmtKind::Return(Some(e)), Some(addr));
            }
            // 2. Last emitted write to the primary return register inside `bid` itself,
            //    stopping at any `Call` (which clobbers caller-saved return registers).
            let mut found_hi = None;
            let eff_len = block.effects.len();
            for (rev_pos, &eid) in block.effects.iter().rev().enumerate() {
                if let Some(eff) = self.func.effects.get(eid.index()) {
                    let is_call = matches!(eff, EffectOp::Call { .. });
                    let mut found = None;
                    eff.for_each_def(|vid| {
                        if is_call && self.use_counts.get(&vid).copied().unwrap_or(0) == 0 {
                            return;
                        }
                        if let Some(info) = self.func.values.get(vid.index()) {
                            let ridx = info
                                .source
                                .and_then(|vn| self.abi.int_ret_index(self.isa, vn));
                            if ridx == Some(0)
                                || info.high_var.is_some_and(|hv| {
                                    self.func
                                        .high_vars
                                        .get(hv.index())
                                        .is_some_and(|h| h.is_return)
                                })
                            {
                                found = Some(vid);
                            } else if want_pair && found_hi.is_none() && ridx == Some(1) {
                                found_hi = Some(vid);
                            }
                        }
                    });
                    if let Some(rv) = found {
                        let e = self.lower_value(rv, Some(addr), 0, &mut BTreeSet::new());
                        let hi_cand = if want_pair && found_hi.is_none() && !is_call {
                            // Continue scanning earlier effects in `bid` for `r1`, stopping at
                            // any intervening `Call` that clobbers `r1` so we never resurrect a
                            // stale pre-call `last_ret_hi_val`.
                            let cur_idx = eff_len - 1 - rev_pos;
                            let mut earlier_hi = None;
                            let mut hit_call = false;
                            for &peid in block.effects[..cur_idx].iter().rev() {
                                let Some(peff) = self.func.effects.get(peid.index()) else {
                                    continue;
                                };
                                let p_is_call = matches!(peff, EffectOp::Call { .. });
                                peff.for_each_def(|vid| {
                                    if p_is_call
                                        && self.use_counts.get(&vid).copied().unwrap_or(0) == 0
                                    {
                                        return;
                                    }
                                    if earlier_hi.is_none()
                                        && let Some(info) = self.func.values.get(vid.index())
                                        && info
                                            .source
                                            .and_then(|vn| self.abi.int_ret_index(self.isa, vn))
                                            == Some(1)
                                    {
                                        earlier_hi = Some(vid);
                                    }
                                });
                                if earlier_hi.is_some() {
                                    break;
                                }
                                if p_is_call {
                                    hit_call = true;
                                    break;
                                }
                            }
                            if hit_call {
                                None
                            } else {
                                earlier_hi.or(self.last_ret_hi_val)
                            }
                        } else {
                            found_hi
                        };
                        let out = if want_pair
                            && self
                                .func
                                .values
                                .get(rv.index())
                                .is_some_and(|i| i.bits <= 32)
                            && let Some(hv) = hi_cand
                        {
                            let he = self.lower_value(hv, Some(addr), 0, &mut BTreeSet::new());
                            self.combine_pair_endian(e, he, Some(addr))
                        } else {
                            e
                        };
                        return AstStmt::new(AstStmtKind::Return(Some(out)), Some(addr));
                    }
                    if is_call {
                        break;
                    }
                }
            }
            // 3. Phi node in `bid` merging the return register across predecessor arms/loops.
            for phi in &block.phis {
                if let Some(info) = self.func.values.get(phi.dst.index())
                    && (info
                        .source
                        .is_some_and(|vn| self.abi.int_ret_index(self.isa, vn) == Some(0))
                        || info.high_var.is_some_and(|hv| {
                            self.func
                                .high_vars
                                .get(hv.index())
                                .is_some_and(|h| h.is_return)
                        }))
                    && let Some(name) = self.value_names.get(&phi.dst)
                {
                    let (ty, _) = self.value_ty(phi.dst);
                    return AstStmt::new(
                        AstStmtKind::Return(Some(AstExpr::var(name.clone(), ty, Some(addr)))),
                        Some(addr),
                    );
                }
            }
        }
        // 4. Most recently assigned return-register value along the lowered control flow.
        if let Some(rv) = self.last_ret_val
            && let Some(name) = self.value_names.get(&rv)
        {
            let (ty, _) = self.value_ty(rv);
            let lo = AstExpr::var(name.clone(), ty, Some(addr));
            let out = if want_pair
                && self
                    .func
                    .values
                    .get(rv.index())
                    .is_some_and(|i| i.bits <= 32)
                && let Some(hv) = self.last_ret_hi_val
                && let Some(hname) = self.value_names.get(&hv)
            {
                let (hty, _) = self.value_ty(hv);
                self.combine_pair_endian(
                    lo,
                    AstExpr::var(hname.clone(), hty, Some(addr)),
                    Some(addr),
                )
            } else {
                lo
            };
            return AstStmt::new(AstStmtKind::Return(Some(out)), Some(addr));
        }
        // 5. Function-level `returns` or `HighVar { is_return: true }` (e.g. `result`).
        if let Some(&rv) = self.func.returns.first()
            && let Some(name) = self.value_names.get(&rv)
        {
            let (ty, _) = self.value_ty(rv);
            return AstStmt::new(
                AstStmtKind::Return(Some(AstExpr::var(name.clone(), ty, Some(addr)))),
                Some(addr),
            );
        }
        if let Some(hv) = self.func.high_vars.iter().find(|h| h.is_return)
            && let Some(&member) = hv.members.first()
            && let Some(name) = self.value_names.get(&member)
        {
            let (ty, _) = self.value_ty(member);
            return AstStmt::new(
                AstStmtKind::Return(Some(AstExpr::var(name.clone(), ty, Some(addr)))),
                Some(addr),
            );
        }
        AstStmt::new(AstStmtKind::Return(None), Some(addr))
    }
}

/// Pure helper returning `true` only when `ty` is a genuine 64-bit integer/unknown value returned
/// across a 32-bit GP register pair (excluding 32-bit pointers, arrays, floats, enums, structs).
pub(crate) fn is_pair_return_ast_ty(
    ptr_bits: u16,
    store: &gndli_core::TypeStore,
    ty: &AstType,
    tid: Option<gndli_core::TypeId>,
) -> bool {
    if ptr_bits != 32 {
        return false;
    }
    match ty {
        AstType::Int { bits: 64, .. } | AstType::Unknown { bits: 64 } => true,
        AstType::Named {
            kind,
            type_id,
            name,
        } if name != "const char *" && name != "char *" && kind != "enum" => {
            let Some(raw) = tid.or(*type_id) else {
                return false;
            };
            let r = store.resolve_typedefs(raw).unwrap_or(raw);
            matches!(
                store.get(r),
                Some(gndli_core::TypeDef::Int { bits: 64, .. })
            )
        }
        _ => false,
    }
}
