//! Sub-register `HighVar` width narrowing, struct-pointer `HighVar` promotion, and raw
//! architectural register-name detection for [`crate::lower_ast`].

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{ProgramView, TypeDef, TypeId};
use gndli_ir::{
    BinaryOp, CastKind, EffectOp, ExprId, HighVarId, InferredType, MidFunc, PureExpr, Terminator,
    ValueId, ValueOrigin, bit_mask,
};
use gndli_sleigh::CompiledIsa;

use crate::ast::{AstType, sanitize_c_ident};
use crate::calls::RecoveredProto;
use crate::lower_fields::BaseKey;

/// Sign-extend a 32-bit integer call return into a 64-bit destination register on RISC-V 64,
/// matching the RV64 psABI guarantee that all 32-bit integer returns (including `uint32_t`) are
/// sign-extended in `a0`.
pub(crate) fn rv64_sext_call_ret(
    call_expr: crate::ast::AstExpr,
    arch: gndli_core::ArchId,
    ret_ty: &AstType,
    dty: &AstType,
    origin: Option<gndli_core::Address>,
) -> crate::ast::AstExpr {
    use crate::ast::{AstExpr, AstExprKind};
    if arch != gndli_core::ArchId::Riscv64
        || ret_ty.is_ptr()
        || !matches!(
            ret_ty,
            AstType::Int {
                bits: 32,
                signed: false
            }
        )
        || dty.is_ptr()
        || !matches!(
            dty,
            AstType::Int { bits: 64, .. } | AstType::Unknown { bits: 64 }
        )
    {
        return call_expr;
    }
    let as_i32 = AstExpr::new(
        AstExprKind::Cast {
            target: AstType::sint(32),
            expr: Box::new(call_expr),
        },
        AstType::sint(32),
        origin,
    );
    let as_i64 = AstExpr::new(
        AstExprKind::Cast {
            target: AstType::sint(64),
            expr: Box::new(as_i32),
        },
        AstType::sint(64),
        origin,
    );
    if matches!(dty, AstType::Int { signed: true, .. }) {
        as_i64
    } else {
        AstExpr::new(
            AstExprKind::Cast {
                target: dty.clone(),
                expr: Box::new(as_i64),
            },
            dty.clone(),
            origin,
        )
    }
}

/// Combine a split 32-bit `(hi, lo)` return-register pair (e.g. ARM `r1:r0`) into
/// `((uint64_t)hi << 32) | (uint32_t)lo`.
pub(crate) fn combine_u32_pair(
    hi: crate::ast::AstExpr,
    lo: crate::ast::AstExpr,
    origin: Option<gndli_core::Address>,
) -> crate::ast::AstExpr {
    use crate::ast::{AstBinaryOp, AstExpr, AstExprKind};
    let u64_ty = AstType::uint(64);
    let hi64 = AstExpr::new(
        AstExprKind::Cast {
            target: u64_ty.clone(),
            expr: Box::new(hi),
        },
        u64_ty.clone(),
        origin,
    );
    let shifted = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Shl,
            lhs: Box::new(hi64),
            rhs: Box::new(AstExpr::int_lit(32, 32, false, origin)),
        },
        u64_ty.clone(),
        origin,
    );
    let lo32 = AstExpr::new(
        AstExprKind::Cast {
            target: AstType::uint(32),
            expr: Box::new(lo),
        },
        AstType::uint(32),
        origin,
    );
    AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::BitOr,
            lhs: Box::new(shifted),
            rhs: Box::new(lo32),
        },
        u64_ty,
        origin,
    )
}

/// Return `true` if `name` matches an architectural register name in `isa` (case-insensitive),
/// preventing raw register identifiers like `RAX`, `RDI`, `R8`, `x0`, `a4`, `r4` from leaking
/// into non-DWARF local declarations.
pub(crate) fn is_raw_register_name(name: &str, isa: &CompiledIsa) -> bool {
    if name.len() < 2 {
        return false;
    }
    isa.info()
        .registers
        .all()
        .iter()
        .any(|r| r.name.eq_ignore_ascii_case(name))
}

/// Infer tightened [`AstType`] overrides for coalesced non-parameter [`HighVarId`]s:
/// 1. Promote `struct S *` base hints directly onto the `HighVar` (eliminating repeated inline
///    `((struct S *)var)->field` casts).
/// 2. Narrow 64-bit integer `HighVar`s to `uint32_t` (or `int32_t`) whenever every definition
///    produces a zero/sign-extended `<= 32`-bit value OR every use reads only the low 32 bits.
pub(crate) fn compute_hv_type_overrides(
    func: &MidFunc,
    view: &ProgramView,
    proto: &RecoveredProto,
    ptr_bits: u16,
    struct_base_hints: &BTreeMap<BaseKey, TypeId>,
) -> BTreeMap<HighVarId, (AstType, Option<TypeId>)> {
    let mut out = BTreeMap::new();
    let store = view.types();

    // Map each SSA value to its defining effect index (if not a phi/param/live-in).
    let mut def_eff: BTreeMap<ValueId, usize> = BTreeMap::new();
    let mut phi_defs: BTreeMap<ValueId, Vec<ValueId>> = BTreeMap::new();
    for block in func.blocks.values() {
        for phi in &block.phis {
            phi_defs.insert(phi.dst, phi.incoming.iter().map(|&(_, v)| v).collect());
        }
        for &eid in &block.effects {
            func.effects[eid.index()].for_each_def(|d| {
                def_eff.insert(d, eid.index());
            });
        }
    }

    // Track whether each value has any use outside a `<= 32`-bit truncation.
    let mut has_wide_use: BTreeSet<ValueId> = BTreeSet::new();
    let mut has_any_use: BTreeSet<ValueId> = BTreeSet::new();
    let ret_is_wide = proto.ret_ty != AstType::Void && proto.ret_ty.bit_width() > 32;
    for block in func.blocks.values() {
        for phi in &block.phis {
            let dst_hv = func.values[phi.dst.index()].high_var;
            for &(_, iv) in &phi.incoming {
                has_any_use.insert(iv);
                if func.values[iv.index()].high_var != dst_hv {
                    has_wide_use.insert(iv);
                }
            }
        }
        for &eid in &block.effects {
            match &func.effects[eid.index()] {
                EffectOp::Assign { expr, .. } => {
                    scan_expr_uses(func, *expr, false, &mut has_any_use, &mut has_wide_use);
                }
                EffectOp::Load { addr, .. } => {
                    scan_expr_uses(func, *addr, false, &mut has_any_use, &mut has_wide_use);
                }
                EffectOp::Store {
                    addr, val, size, ..
                } => {
                    scan_expr_uses(func, *addr, false, &mut has_any_use, &mut has_wide_use);
                    scan_expr_uses(func, *val, *size <= 4, &mut has_any_use, &mut has_wide_use);
                }
                EffectOp::StoreSlot { val, size, .. } => {
                    scan_expr_uses(func, *val, *size <= 4, &mut has_any_use, &mut has_wide_use);
                }
                EffectOp::Call { target, args, .. } => {
                    if let gndli_ir::CallTarget::Indirect(e) = target {
                        scan_expr_uses(func, *e, false, &mut has_any_use, &mut has_wide_use);
                    }
                    for &a in args {
                        scan_expr_uses(func, a, false, &mut has_any_use, &mut has_wide_use);
                    }
                }
                EffectOp::CallOther { args, .. } => {
                    for &a in args {
                        scan_expr_uses(func, a, false, &mut has_any_use, &mut has_wide_use);
                    }
                }
                EffectOp::LoadSlot { .. } | EffectOp::Nop => {}
            }
        }
        match &block.term {
            Terminator::Return(vals) => {
                for &v in vals {
                    scan_expr_uses(func, v, !ret_is_wide, &mut has_any_use, &mut has_wide_use);
                }
            }
            Terminator::Branch { cond, .. } => {
                scan_expr_uses(func, *cond, false, &mut has_any_use, &mut has_wide_use);
            }
            Terminator::Switch { val, .. } | Terminator::Indirect(val) => {
                scan_expr_uses(func, *val, false, &mut has_any_use, &mut has_wide_use);
            }
            Terminator::Jump(_) | Terminator::Trap(_) => {}
        }
    }

    // Track whether each value is referenced inside a non-copy arithmetic/bitwise op.
    let mut used_in_arith: BTreeSet<ValueId> = BTreeSet::new();
    for block in func.blocks.values() {
        for &eid in &block.effects {
            func.effects[eid.index()]
                .for_each_expr(|e| collect_arith_vals(func, e, &mut used_in_arith));
        }
        block
            .term
            .for_each_expr(|e| collect_arith_vals(func, e, &mut used_in_arith));
    }

    // 1. Struct pointer HighVar promotion.
    for hv in &func.high_vars {
        if hv.is_param || hv.slot.is_some() || hv.bits != ptr_bits {
            continue;
        }
        if matches!(hv.ty, InferredType::Float(_)) {
            continue;
        }
        if let Some(&stid) = struct_base_hints.get(&BaseKey::Hv(hv.id))
            && !hv.members.iter().any(|m| used_in_arith.contains(m))
        {
            let resolved = match store.resolve_typedefs(stid) {
                Ok(r) => r,
                Err(_err) => stid,
            };
            if let Some((kind, raw)) = match store.get(resolved) {
                Some(TypeDef::Struct { name, .. } | TypeDef::Opaque { name }) => {
                    Some(("struct", name.as_str()))
                }
                Some(TypeDef::Union { name, .. }) => Some(("union", name.as_str())),
                _ => None,
            } {
                let (out_kind, sname) = if raw.is_empty()
                    && let Some(alias) =
                        crate::export_types::typedef_alias_for_anon(store, resolved)
                {
                    (String::new(), alias)
                } else if raw.is_empty() {
                    (kind.to_string(), format!("gndli_{kind}_{}", resolved.0))
                } else {
                    (
                        kind.to_string(),
                        sanitize_c_ident(raw, &format!("gndli_{kind}_{}", resolved.0)),
                    )
                };
                out.insert(
                    hv.id,
                    (
                        AstType::ptr(AstType::Named {
                            kind: out_kind,
                            name: sname,
                            type_id: Some(resolved),
                        }),
                        None,
                    ),
                );
            }
        }
    }

    // 2. 64-bit -> 32-bit integer sub-register narrowing.
    let mut hv_member_set: BTreeMap<HighVarId, BTreeSet<ValueId>> = BTreeMap::new();
    for hv in &func.high_vars {
        hv_member_set.insert(hv.id, hv.members.iter().copied().collect());
    }

    for hv in &func.high_vars {
        if hv.is_param
            || hv.slot.is_some()
            || !(hv.bits == 32 || hv.bits == 64)
            || hv.members.is_empty()
            || out.contains_key(&hv.id)
        {
            continue;
        }
        if matches!(
            hv.ty,
            InferredType::Float(_)
                | InferredType::Ptr(_)
                | InferredType::Concrete(_)
                | InferredType::Void
        ) {
            continue;
        }
        if hv.members.iter().any(|m| {
            matches!(
                func.values[m.index()].origin,
                ValueOrigin::Param(_) | ValueOrigin::LiveIn(_)
            )
        }) {
            continue;
        }
        let members = &hv_member_set[&hv.id];
        let all_zext8 = hv
            .members
            .iter()
            .all(|&m| def_is_zext_max(func, view, m, 8, members, &def_eff, &phi_defs));
        if all_zext8 {
            out.insert(hv.id, (AstType::uint(8), None));
            continue;
        }
        if hv.bits != 64 {
            continue;
        }
        let all_zext32 = hv
            .members
            .iter()
            .all(|&m| def_is_zext_max(func, view, m, 32, members, &def_eff, &phi_defs));
        let all_sext32 = !all_zext32
            && hv
                .members
                .iter()
                .all(|&m| def_is_sext32(func, view, m, members, &def_eff, &phi_defs));
        let any_use = hv.members.iter().any(|m| has_any_use.contains(m));
        let all_trunc32 = any_use && !hv.members.iter().any(|m| has_wide_use.contains(m));

        if all_zext32 {
            out.insert(hv.id, (AstType::uint(32), None));
        } else if all_sext32 {
            out.insert(hv.id, (AstType::sint(32), None));
        } else if all_trunc32 {
            let signed = matches!(
                hv.ty,
                InferredType::Sint(_)
                    | InferredType::Int {
                        signed: Some(true),
                        ..
                    }
            );
            out.insert(hv.id, (AstType::Int { bits: 32, signed }, None));
        }
    }

    out
}

fn scan_expr_uses(
    func: &MidFunc,
    root: ExprId,
    narrow_ctx: bool,
    any_use: &mut BTreeSet<ValueId>,
    wide_use: &mut BTreeSet<ValueId>,
) {
    let mut stack = vec![(root, narrow_ctx, 0usize)];
    while let Some((id, is_narrow, depth)) = stack.pop() {
        if depth > 64 {
            continue;
        }
        let Some(expr) = func.exprs.get(id.index()) else {
            continue;
        };
        match expr {
            PureExpr::Value(v) => {
                any_use.insert(*v);
                if !is_narrow {
                    wide_use.insert(*v);
                }
            }
            PureExpr::Cast {
                bits,
                kind: CastKind::Trunc,
                src,
            } => {
                stack.push((*src, *bits <= 32, depth + 1));
            }
            PureExpr::Extract { low_bit, bits, src } => {
                stack.push((*src, *low_bit == 0 && *bits <= 32, depth + 1));
            }
            PureExpr::Binary {
                op: BinaryOp::BitAnd,
                lhs,
                rhs,
                ..
            } => {
                let r_low32 = matches!(
                    func.exprs.get(rhs.index()),
                    Some(PureExpr::Const { value, .. }) if *value <= 0xffff_ffff
                );
                let l_low32 = matches!(
                    func.exprs.get(lhs.index()),
                    Some(PureExpr::Const { value, .. }) if *value <= 0xffff_ffff
                );
                stack.push((*lhs, is_narrow || r_low32, depth + 1));
                stack.push((*rhs, is_narrow || l_low32, depth + 1));
            }
            other => {
                other.for_each_child(|c| stack.push((c, false, depth + 1)));
            }
        }
    }
}

fn collect_arith_vals(func: &MidFunc, root: ExprId, out: &mut BTreeSet<ValueId>) {
    let mut stack = vec![(root, 0usize)];
    while let Some((id, depth)) = stack.pop() {
        if depth > 48 {
            continue;
        }
        let Some(expr) = func.exprs.get(id.index()) else {
            continue;
        };
        if let PureExpr::Binary { op, lhs, rhs, .. } = expr
            && matches!(
                op,
                BinaryOp::Mul
                    | BinaryOp::UDiv
                    | BinaryOp::SDiv
                    | BinaryOp::URem
                    | BinaryOp::SRem
                    | BinaryOp::BitAnd
                    | BinaryOp::BitOr
                    | BinaryOp::BitXor
                    | BinaryOp::Shl
                    | BinaryOp::LShr
                    | BinaryOp::AShr
                    | BinaryOp::Rol
                    | BinaryOp::Ror
            )
        {
            if let Some(PureExpr::Value(v)) = func.exprs.get(lhs.index()) {
                out.insert(*v);
            }
            if let Some(PureExpr::Value(v)) = func.exprs.get(rhs.index()) {
                out.insert(*v);
            }
        }
        expr.for_each_child(|c| stack.push((c, depth + 1)));
    }
}

fn def_is_zext_max(
    func: &MidFunc,
    view: &ProgramView,
    v: ValueId,
    max_bits: u16,
    members: &BTreeSet<ValueId>,
    def_eff: &BTreeMap<ValueId, usize>,
    phi_defs: &BTreeMap<ValueId, Vec<ValueId>>,
) -> bool {
    if let Some(inc) = phi_defs.get(&v) {
        return !inc.is_empty()
            && inc.iter().all(|iv| {
                members.contains(iv)
                    || matches!(
                        def_eff.get(iv).and_then(|&i| func.effects.get(i)),
                        Some(EffectOp::Assign { expr, .. }) if expr_is_zext_max(func, view, *expr, max_bits, members, 0)
                    )
            });
    }
    let Some(&eidx) = def_eff.get(&v) else {
        return false;
    };
    let max_bytes = u32::from(max_bits / 8).max(1);
    match func.effects[eidx] {
        EffectOp::Assign { expr, .. } => expr_is_zext_max(func, view, expr, max_bits, members, 0),
        EffectOp::Load { size, .. } | EffectOp::LoadSlot { size, .. } => size <= max_bytes,
        _ => false,
    }
}

fn is_mapped_va_const(func: &MidFunc, view: &ProgramView, bits: u16, value: u128) -> bool {
    if bits < 64 || value < 0x100 || value > u128::from(u64::MAX) {
        return false;
    }
    let addr = gndli_core::Address::new(func.default_space, value as u64);
    view.segment_at(addr).is_some()
}

fn expr_is_zext_max(
    func: &MidFunc,
    view: &ProgramView,
    id: ExprId,
    max_bits: u16,
    members: &BTreeSet<ValueId>,
    depth: usize,
) -> bool {
    if depth > 6 {
        return false;
    }
    let lim = bit_mask(max_bits);
    match func.exprs.get(id.index()) {
        Some(PureExpr::Const { value, bits }) => {
            if is_mapped_va_const(func, view, *bits, *value) {
                return false;
            }
            *bits <= max_bits || (*bits <= 128 && (*value & bit_mask(*bits)) <= lim)
        }
        Some(PureExpr::Value(v)) => {
            members.contains(v)
                || func
                    .values
                    .get(v.index())
                    .is_some_and(|i| i.bits <= max_bits)
        }
        Some(PureExpr::Cast {
            kind: CastKind::ZExt,
            src,
            ..
        }) => func.expr_bits(*src).is_some_and(|b| b <= max_bits),
        Some(PureExpr::Cast {
            kind: CastKind::Trunc,
            bits,
            ..
        }) => *bits <= max_bits,
        Some(PureExpr::Extract { bits, .. }) => *bits <= max_bits,
        Some(PureExpr::Binary {
            op: BinaryOp::BitAnd,
            rhs,
            ..
        }) => matches!(
            func.exprs.get(rhs.index()),
            Some(PureExpr::Const { value, .. }) if *value <= lim
        ),
        Some(PureExpr::Select {
            then_val, else_val, ..
        }) => {
            expr_is_zext_max(func, view, *then_val, max_bits, members, depth + 1)
                && expr_is_zext_max(func, view, *else_val, max_bits, members, depth + 1)
        }
        _ => false,
    }
}

fn def_is_sext32(
    func: &MidFunc,
    view: &ProgramView,
    v: ValueId,
    members: &BTreeSet<ValueId>,
    def_eff: &BTreeMap<ValueId, usize>,
    phi_defs: &BTreeMap<ValueId, Vec<ValueId>>,
) -> bool {
    if let Some(inc) = phi_defs.get(&v) {
        return !inc.is_empty() && inc.iter().all(|iv| members.contains(iv));
    }
    let Some(&eidx) = def_eff.get(&v) else {
        return false;
    };
    match func.effects[eidx] {
        EffectOp::Assign { expr, .. } => expr_is_sext32(func, view, expr, members, 0),
        _ => false,
    }
}

fn expr_is_sext32(
    func: &MidFunc,
    view: &ProgramView,
    id: ExprId,
    members: &BTreeSet<ValueId>,
    depth: usize,
) -> bool {
    if depth > 6 {
        return false;
    }
    match func.exprs.get(id.index()) {
        Some(PureExpr::Const { value, bits }) if *bits <= 128 => {
            if is_mapped_va_const(func, view, *bits, *value) {
                return false;
            }
            let s = gndli_ir::sext_u128(*value, *bits);
            s >= i128::from(i32::MIN) && s <= i128::from(i32::MAX)
        }
        Some(PureExpr::Value(v)) => members.contains(v),
        Some(PureExpr::Cast {
            kind: CastKind::SExt,
            src,
            ..
        }) => func.expr_bits(*src).is_some_and(|b| b <= 32),
        Some(PureExpr::Select {
            then_val, else_val, ..
        }) => {
            expr_is_sext32(func, view, *then_val, members, depth + 1)
                && expr_is_sext32(func, view, *else_val, members, depth + 1)
        }
        _ => false,
    }
}

impl crate::lower_ast::LowerCtx<'_> {
    pub(crate) fn simplify_slice_of_insert(
        &self,
        slice: (u16, u16),
        mut src: ExprId,
        origin: Option<gndli_core::Address>,
        depth: usize,
        visiting: &mut BTreeSet<ValueId>,
    ) -> Option<crate::ast::AstExpr> {
        if depth > 64 {
            return None;
        }
        // Peel implied SSA wrapper values to reach the underlying `Insert`.
        let mut peeled_vals = Vec::new();
        for _ in 0..8 {
            if let Some(PureExpr::Value(v)) = self.func.exprs.get(src.index())
                && let Some(info) = self.func.values.get(v.index())
                && info.is_implied()
                && let Some(&(def_expr, _)) = self.assign_defs.get(v)
                && !visiting.contains(v)
            {
                peeled_vals.push(*v);
                src = def_expr;
            } else {
                break;
            }
        }
        let (low_bit, bits) = slice;
        let PureExpr::Insert {
            low_bit: ilb,
            dst,
            src: isrc,
            ..
        } = self.func.exprs.get(src.index())?
        else {
            return None;
        };
        for &v in &peeled_vals {
            visiting.insert(v);
        }
        let result = (|| {
            let isrc_bits = self.func.expr_bits(*isrc)?;
            let req_end = low_bit.saturating_add(bits);
            let ins_end = ilb.saturating_add(isrc_bits);
            if low_bit == *ilb && bits == isrc_bits {
                return Some(self.lower_expr(*isrc, origin, depth + 1, visiting));
            }
            if low_bit >= *ilb && req_end <= ins_end {
                let shifted = self.lower_expr(*isrc, origin, depth + 1, visiting);
                let rel = low_bit - *ilb;
                let body = if rel == 0 {
                    shifted
                } else {
                    let ty = shifted.ty.clone();
                    crate::ast::AstExpr::new(
                        crate::ast::AstExprKind::Binary {
                            op: crate::ast::AstBinaryOp::Shr,
                            lhs: Box::new(shifted),
                            rhs: Box::new(crate::ast::AstExpr::int_lit(
                                u128::from(rel),
                                32,
                                false,
                                origin,
                            )),
                        },
                        ty,
                        origin,
                    )
                };
                return Some(crate::ast::AstExpr::new(
                    crate::ast::AstExprKind::Cast {
                        target: AstType::uint(bits),
                        expr: Box::new(body),
                    },
                    AstType::uint(bits),
                    origin,
                ));
            }
            if req_end <= *ilb || low_bit >= ins_end {
                return self.simplify_slice_of_insert(slice, *dst, origin, depth + 1, visiting);
            }
            None
        })();
        for v in peeled_vals {
            visiting.remove(&v);
        }
        result
    }

    pub(crate) fn const_address_of(&self, expr_id: ExprId) -> Option<gndli_core::Address> {
        let mut cur = expr_id;
        for _ in 0..8 {
            match self.func.exprs.get(cur.index())? {
                PureExpr::GlobalAddr { addr, .. } => return Some(*addr),
                PureExpr::Const { value, .. } => {
                    let off = match u64::try_from(*value) {
                        Ok(v) => v,
                        Err(_overflow) => return None,
                    };
                    let ram = self
                        .view
                        .default_space()
                        .map_or(self.func.default_space, |s| s.id);
                    return Some(gndli_core::Address::new(ram, off));
                }
                PureExpr::Value(v) => {
                    cur = self.assign_defs.get(v)?.0;
                }
                PureExpr::Cast { src, .. } => cur = *src,
                _ => return None,
            }
        }
        None
    }
}

/// Recover `base->arr_field[idx]` or `base->arr_field[idx].sub_field` when `ptr_expr` decomposes
/// into `base + const_off + idx * stride` (with `stride` equal to `sizeof(Elem)` or a small power
/// multiple `2/4/8 * sizeof(Elem)`) and `base` has a concrete `struct` type containing an array
/// field covering `const_off`.
pub(crate) fn try_recover_struct_array_field(
    ptr_expr: &crate::ast::AstExpr,
    store: &gndli_core::TypeStore,
    size: u32,
    elem_ty: &AstType,
    origin: Option<gndli_core::Address>,
) -> Option<crate::ast::AstExpr> {
    let mut base_expr: Option<&crate::ast::AstExpr> = None;
    let mut total_off: i128 = 0;
    let mut dyn_term: Option<(crate::ast::AstExpr, u64)> = None;
    let mut work: Vec<(&crate::ast::AstExpr, i8)> = vec![(ptr_expr, 1)];
    let mut steps = 0usize;
    while let Some((cur, sign)) = work.pop() {
        steps += 1;
        if steps > 16 {
            return None;
        }
        match &cur.kind {
            crate::ast::AstExprKind::Cast { expr: inner, .. } => work.push((inner, sign)),
            crate::ast::AstExprKind::IntLit(c) if *c <= u128::from(u64::MAX) => {
                total_off =
                    total_off.checked_add(i128::from(*c as u64 as i64) * i128::from(sign))?;
            }
            crate::ast::AstExprKind::Binary {
                op: crate::ast::AstBinaryOp::Add,
                lhs,
                rhs,
            } => {
                work.push((lhs, sign));
                work.push((rhs, sign));
            }
            crate::ast::AstExprKind::Binary {
                op: crate::ast::AstBinaryOp::Sub,
                lhs,
                rhs,
            } => {
                work.push((lhs, sign));
                work.push((rhs, -sign));
            }
            _ if sign == 1 => {
                if let AstType::Ptr { pointee, .. } = &cur.ty
                    && matches!(pointee.as_ref(), AstType::Named { kind, type_id: Some(_), .. } if kind == "struct" || kind.is_empty())
                    && base_expr.is_none()
                {
                    base_expr = Some(cur);
                } else if dyn_term.is_none() {
                    dyn_term = Some(crate::lower_fields::extract_scaled_ast_idx(cur)?);
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
    let b = base_expr?;
    let (raw_idx, stride) = dyn_term?;
    let off = u64::try_from(total_off).ok()?; // HYGIENE: negative offset returns None
    let stid = match &b.ty {
        AstType::Ptr { pointee, .. } => match pointee.as_ref() {
            AstType::Named {
                type_id: Some(t), ..
            } => *t,
            _ => return None,
        },
        _ => return None,
    };
    let rtid = store.resolve_typedefs(stid).unwrap_or(stid);
    let TypeDef::Struct { fields, .. } = store.get(rtid)? else {
        return None;
    };
    for f in fields {
        if f.offset > off {
            continue;
        }
        let Ok(Some(fsz)) = store.size_of(f.ty) else {
            continue;
        };
        if off >= f.offset.saturating_add(fsz) {
            continue;
        }
        let fr = store.resolve_typedefs(f.ty).unwrap_or(f.ty);
        let TypeDef::Array { elem, len } = store.get(fr)? else {
            continue;
        };
        let Ok(Some(esz)) = store.size_of(*elem) else {
            continue;
        };
        if esz == 0 || !stride.is_multiple_of(esz) {
            continue;
        }
        let mult = stride / esz;
        if !matches!(mult, 1 | 2 | 4 | 8) {
            continue;
        }
        let rel = off - f.offset;
        let base_k = rel / esz;
        let sub_off = rel % esz;
        let scaled_idx = if mult == 1 {
            raw_idx.clone()
        } else {
            crate::ast::AstExpr::new(
                crate::ast::AstExprKind::Binary {
                    op: crate::ast::AstBinaryOp::Mul,
                    lhs: Box::new(raw_idx.clone()),
                    rhs: Box::new(crate::ast::AstExpr::int_lit(
                        u128::from(mult),
                        64,
                        false,
                        origin,
                    )),
                },
                AstType::uint(64),
                origin,
            )
        };
        let final_idx = if base_k == 0 {
            scaled_idx
        } else {
            crate::ast::AstExpr::new(
                crate::ast::AstExprKind::Binary {
                    op: crate::ast::AstBinaryOp::Add,
                    lhs: Box::new(scaled_idx),
                    rhs: Box::new(crate::ast::AstExpr::int_lit(
                        u128::from(base_k),
                        64,
                        false,
                        origin,
                    )),
                },
                AstType::uint(64),
                origin,
            )
        };
        let fname = if f.name.is_empty() {
            format!("field_{:x}", f.offset)
        } else {
            sanitize_c_ident(&f.name, "items")
        };
        let er = store.resolve_typedefs(*elem).unwrap_or(*elem);
        let elem_ast = crate::export_types::type_id_to_ast(store, er);
        let arr_mem = crate::lower_fields::make_member_expr(
            b.clone(),
            fname,
            true,
            AstType::Array {
                elem: Box::new(elem_ast.clone()),
                len: *len,
            },
            origin,
        );
        let idx_node = crate::ast::AstExpr::new(
            crate::ast::AstExprKind::Index {
                base: Box::new(arr_mem),
                index: Box::new(final_idx),
            },
            elem_ast,
            origin,
        );
        if matches!(store.get(er), Some(TypeDef::Struct { .. })) {
            let (chain, fty) =
                crate::lower_fields::find_nested_struct_field(store, er, sub_off, size, 0)?;
            let mut cur = idx_node;
            for (i, sf) in chain.iter().enumerate() {
                let is_last = i + 1 == chain.len();
                let sty = if is_last && fty != AstType::Void {
                    fty.clone()
                } else if is_last {
                    elem_ty.clone()
                } else {
                    AstType::Void
                };
                cur = crate::lower_fields::make_member_expr(cur, sf.clone(), false, sty, origin);
            }
            return Some(cur);
        }
        if sub_off == 0 && esz == u64::from(size) {
            return Some(idx_node);
        }
    }
    None
}

/// Build `hi_name = (hi_ty)(lo_name >> 32)` to unpack the upper 32 bits of a 64-bit call return
/// on 32-bit ISAs when the secondary return register is read downstream.
pub(crate) fn make_hi32_unpack_stmt(
    lo_name: String,
    lo_ty: AstType,
    hi_name: String,
    hi_ty: AstType,
    hi_tid: Option<gndli_core::TypeId>,
    origin: Option<gndli_core::Address>,
) -> crate::ast::AstStmt {
    let shifted = crate::ast::AstExpr::new(
        crate::ast::AstExprKind::Binary {
            op: crate::ast::AstBinaryOp::Shr,
            lhs: Box::new(crate::ast::AstExpr::var(lo_name, lo_ty, origin)),
            rhs: Box::new(crate::ast::AstExpr::int_lit(32, 32, false, origin)),
        },
        AstType::uint(64),
        origin,
    );
    crate::ast::AstStmt::new(
        crate::ast::AstStmtKind::Assign {
            lhs: crate::ast::AstExpr::var(hi_name, hi_ty.clone(), origin).with_type_id(hi_tid),
            rhs: crate::ast::AstExpr::new(
                crate::ast::AstExprKind::Cast {
                    target: hi_ty.clone(),
                    expr: Box::new(shifted),
                },
                hi_ty,
                origin,
            ),
        },
        origin,
    )
}
