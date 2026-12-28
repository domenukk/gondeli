//! Struct-field recovery helpers (including nested struct member chains) and GOT/PLT symbol
//! resolution helpers shared by [`crate::lower_effects`] and [`crate::export_rodata`].

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{Address, ProgramView, SymbolKind, TypeDef, TypeId, TypeStore};
use gndli_ir::{BinaryOp, DwarfLocalInfo, EffectOp, ExprId, HighVarId, MidFunc, PureExpr, ValueId};
use gndli_sleigh::CompiledIsa;

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstType, AstUnaryOp, sanitize_c_ident};
use crate::export_rodata::is_mapping_symbol;
use crate::export_types::type_id_to_ast;

/// Construct `base->field` or `base.field`, simplifying `(&x)->field` to `x.field`.
pub(crate) fn make_member_expr(
    base: AstExpr,
    field: String,
    is_arrow: bool,
    ty: AstType,
    origin: Option<Address>,
) -> AstExpr {
    if is_arrow
        && let AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            arg,
        } = base.kind
    {
        return AstExpr::new(
            AstExprKind::Member {
                base: arg,
                field,
                is_arrow: false,
            },
            ty,
            origin,
        );
    }
    AstExpr::new(
        AstExprKind::Member {
            base: Box::new(base),
            field,
            is_arrow,
        },
        ty,
        origin,
    )
}

/// Apply a recovered field chain (`["pos", "x"]`) onto `base` as `base->pos.x`.
pub(crate) fn build_member_chain(
    mut cur: AstExpr,
    chain: &[String],
    leaf_ty: &AstType,
    fallback_ty: &AstType,
    origin: Option<Address>,
) -> AstExpr {
    for (i, fname) in chain.iter().enumerate() {
        let is_last = i + 1 == chain.len();
        let step_ty = if is_last {
            if *leaf_ty == AstType::Void {
                fallback_ty.clone()
            } else {
                leaf_ty.clone()
            }
        } else {
            AstType::Void
        };
        cur = make_member_expr(cur, fname.clone(), i == 0, step_ty, origin);
    }
    cur
}

/// Return `true` for libc/compiler-internal struct names (e.g. `_IO_FILE`, `__va_list_tag`)
/// that should never be guessed heuristically onto untyped or primitive pointers.
pub(crate) fn is_system_struct_name(name: &str) -> bool {
    name.is_empty() || name.starts_with('_') || name == "va_list"
}

/// Cast `base` to `struct S *` / `union U *` (or its typedef alias) unless it already carries
/// that exact pointer type.
pub(crate) fn ensure_struct_ptr_base(
    base: AstExpr,
    store: &TypeStore,
    struct_ty: TypeId,
    origin: Option<Address>,
) -> AstExpr {
    let resolved = match store.resolve_typedefs(struct_ty) {
        Ok(r) => r,
        Err(_e) => struct_ty,
    };
    if let AstType::Ptr { pointee, .. } = &base.ty
        && let AstType::Named {
            kind,
            type_id: Some(tid),
            ..
        } = pointee.as_ref()
        && (kind == "struct" || kind == "union" || kind.is_empty())
        && (*tid == struct_ty || *tid == resolved)
    {
        return base;
    }
    let (kind, raw_name) = match store.get(resolved) {
        Some(TypeDef::Union { name, .. }) => ("union", name.as_str()),
        Some(TypeDef::Struct { name, .. } | TypeDef::Opaque { name }) => ("struct", name.as_str()),
        _ => return base,
    };
    let (out_kind, sname) = if raw_name.is_empty()
        && let Some(alias) = crate::export_types::typedef_alias_for_anon(store, resolved)
    {
        (String::new(), alias)
    } else if raw_name.is_empty() {
        (kind.to_string(), format!("gndli_{kind}_{}", resolved.0))
    } else {
        (
            kind.to_string(),
            sanitize_c_ident(raw_name, &format!("gndli_{kind}_{}", resolved.0)),
        )
    };
    let ptr_ty = AstType::ptr(AstType::Named {
        kind: out_kind,
        name: sname,
        type_id: Some(resolved),
    });
    AstExpr::new(
        AstExprKind::Cast {
            target: ptr_ty.clone(),
            expr: Box::new(base),
        },
        ptr_ty,
        origin,
    )
}

/// Recursively resolve a unique scalar/pointer field chain inside `tid` at byte offset `off`
/// and exact byte size `size` (skipping ambiguous duplicate-offset bitfield entries).
pub(crate) fn find_nested_struct_field(
    store: &TypeStore,
    tid: TypeId,
    off: u64,
    size: u32,
    depth: usize,
) -> Option<(Vec<String>, AstType)> {
    if depth > 8 {
        return None;
    }
    let resolved = match store.resolve_typedefs(tid) {
        Ok(r) => r,
        Err(_e) => tid,
    };
    let TypeDef::Struct { fields, .. } = store.get(resolved)? else {
        return None;
    };
    let same_off_count = fields.iter().filter(|f| f.offset == off).count();
    if same_off_count == 1
        && let Some(f) = fields.iter().find(|f| f.offset == off)
        && let Ok(Some(fsz)) = store.size_of(f.ty)
        && fsz == u64::from(size)
        && is_scalar_or_ptr_field(store, f.ty)
    {
        let fname = if f.name.is_empty() {
            format!("field_{:x}", f.offset)
        } else {
            sanitize_c_ident(&f.name, "field")
        };
        return Some((vec![fname], type_id_to_ast(store, f.ty)));
    }
    let mut nested_match: Option<(Vec<String>, AstType)> = None;
    for f in fields {
        if f.offset > off {
            continue;
        }
        let Ok(Some(fsz)) = store.size_of(f.ty) else {
            continue;
        };
        if off.saturating_add(u64::from(size)) > f.offset.saturating_add(fsz) {
            continue;
        }
        let fr = match store.resolve_typedefs(f.ty) {
            Ok(r) => r,
            Err(_e) => f.ty,
        };
        if !matches!(store.get(fr), Some(TypeDef::Struct { .. })) {
            continue;
        }
        if let Some((mut sub_chain, fty)) =
            find_nested_struct_field(store, fr, off - f.offset, size, depth + 1)
        {
            if nested_match.is_some() {
                return None;
            }
            let fname = if f.name.is_empty() {
                format!("field_{:x}", f.offset)
            } else {
                sanitize_c_ident(&f.name, "field")
            };
            sub_chain.insert(0, fname);
            nested_match = Some((sub_chain, fty));
        }
    }
    nested_match
}

/// Identifier grouping an SSA `ValueId` with its coalesced `HighVarId` (when assigned) for
/// access-profile struct-base inference.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum BaseKey {
    Hv(HighVarId),
    Val(ValueId),
}

impl BaseKey {
    pub(crate) fn of(func: &MidFunc, v: ValueId) -> Self {
        match func.values.get(v.index()).and_then(|i| i.high_var) {
            Some(hv) => Self::Hv(hv),
            None => Self::Val(v),
        }
    }
}

/// Infer concrete `struct` `TypeId` hints for untyped pointer variables by matching each
/// variable's `(offset, size)` access profile against named structs in `view.types()`, plus
/// seeding AArch64 `x8` hidden `sret` pointers and bounded propagation across struct-pointer
/// field loads (e.g. `cur = cur->next`).
pub(crate) fn infer_struct_base_hints(
    func: &MidFunc,
    view: &ProgramView,
    isa: &CompiledIsa,
    assign_defs: &BTreeMap<ValueId, (ExprId, Option<Address>)>,
    field_index: Option<&crate::display_ro::StructFieldIndex>,
) -> BTreeMap<BaseKey, TypeId> {
    let store = view.types();
    let heuristic_ok = match field_index {
        Some(idx) => idx.has_named_struct,
        None => {
            store.len() <= crate::display_ro::MAX_HEURISTIC_STRUCTS
                && store.iter().any(|(_, d)| {
                    matches!(d, TypeDef::Struct { name, fields, .. } if !is_system_struct_name(name) && !fields.is_empty())
                })
        }
    };
    let mut hints: BTreeMap<BaseKey, TypeId> = BTreeMap::new();
    let mut profiles: BTreeMap<BaseKey, BTreeSet<(u64, u32)>> = BTreeMap::new();
    let mut loads: Vec<(ValueId, ExprId, u32)> = Vec::new();
    for block in func.blocks.values() {
        for &eid in &block.effects {
            let Some(eff) = func.effects.get(eid.index()) else {
                continue;
            };
            match *eff {
                EffectOp::Load {
                    dst, addr, size, ..
                } => {
                    loads.push((dst, addr, size));
                    if heuristic_ok
                        && let Some((bk, off)) = peel_base_offset(func, assign_defs, addr)
                    {
                        profiles.entry(bk).or_default().insert((off, size));
                    }
                }
                EffectOp::Store { addr, size, .. } => {
                    if heuristic_ok
                        && let Some((bk, off)) = peel_base_offset(func, assign_defs, addr)
                    {
                        profiles.entry(bk).or_default().insert((off, size));
                    }
                }
                _ => {}
            }
        }
    }

    if heuristic_ok && !profiles.is_empty() {
        // Identify base keys already typed as concrete primitive/array pointers (never override
        // e.g. `uint64_t *memo` or `uint32_t *dist` with a heuristically guessed struct!).
        let mut prim_ptr_keys: BTreeSet<BaseKey> = BTreeSet::new();
        for (idx, info) in func.values.iter().enumerate() {
            if is_primitive_ptr_inferred(&info.ty, store) {
                prim_ptr_keys.insert(BaseKey::of(func, ValueId(idx as u32)));
            }
        }

        for (bk, accesses) in &profiles {
            if prim_ptr_keys.contains(bk) {
                continue;
            }
            let max_end = accesses
                .iter()
                .map(|&(o, s)| o.saturating_add(u64::from(s)))
                .max()
                .unwrap_or(0);
            if max_end == 0 {
                continue;
            }
            let mut votes: BTreeMap<TypeId, usize> = BTreeMap::new();
            for &(off, size) in accesses {
                if off == 0 {
                    continue;
                }
                let hit_tid = match field_index {
                    Some(idx) => idx.lookup(off, size).map(|h| h.tid),
                    None => find_unique_named_struct_field(store, off, size).map(|h| h.1),
                };
                if let Some(tid) = hit_tid {
                    *votes.entry(tid).or_insert(0) += 1;
                }
            }
            if votes.is_empty() {
                continue;
            }
            let mut best: Option<(usize, TypeId)> = None;
            let mut ambiguous = false;
            for (&cand, &cnt) in &votes {
                let Ok(Some(csz)) = store.size_of(cand) else {
                    continue;
                };
                if csz < max_end {
                    continue;
                }
                let matched_distinct = accesses
                    .iter()
                    .filter(|&&(o, s)| find_nested_struct_field(store, cand, o, s, 0).is_some())
                    .count();
                if matched_distinct < 2 || matched_distinct != accesses.len() {
                    continue;
                }
                let covers_all = votes
                    .keys()
                    .all(|&other| other == cand || struct_embeds_at_zero(store, cand, other, 0));
                if !covers_all {
                    continue;
                }
                match best {
                    None => best = Some((cnt, cand)),
                    Some((bc, _)) if cnt > bc => {
                        best = Some((cnt, cand));
                        ambiguous = false;
                    }
                    Some((bc, bt)) if cnt == bc && bt != cand => {
                        if struct_embeds_at_zero(store, cand, bt, 0) {
                            best = Some((cnt, cand));
                        } else if !struct_embeds_at_zero(store, bt, cand, 0) {
                            ambiguous = true;
                        }
                    }
                    _ => {}
                }
            }
            if !ambiguous && let Some((_, tid)) = best {
                hints.insert(*bk, tid);
            }
        }
    }

    // Seed AArch64 `x8` indirect-result (`sret`) register and non-aggregate struct-pointer
    // parameters when the function's DWARF signature returns a large by-value struct (`> 16 B`).
    if view.arch() == gndli_core::ArchId::Aarch64
        && let Some(frec) = view.function_at(func.entry_addr)
        && let Some(sig_id) = frec.signature
        && let Some(TypeDef::FuncProto { ret, params, .. }) = view.get_type(sig_id)
    {
        let r_ret = store.resolve_typedefs(*ret).unwrap_or(*ret);
        if matches!(store.get(r_ret), Some(TypeDef::Struct { fields, .. }) if !fields.is_empty())
            && matches!(store.size_of(r_ret), Ok(Some(sz)) if sz > 16)
        {
            if let Some(x8_vn) = isa.info().registers.varnode_by_name("x8") {
                for (idx, info) in func.values.iter().enumerate() {
                    if info.origin == gndli_ir::ValueOrigin::LiveIn(x8_vn) {
                        hints
                            .entry(BaseKey::of(func, ValueId(idx as u32)))
                            .or_insert(r_ret);
                    }
                }
            }
            let x_regs = ["x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"];
            for (pi, p) in params.iter().enumerate() {
                let Some(st) = ptr_to_struct_tid(store, p.ty) else {
                    continue;
                };
                let Some(rname) = x_regs.get(pi) else {
                    break;
                };
                let Some(rvn) = isa.info().registers.varnode_by_name(rname) else {
                    continue;
                };
                for (idx, info) in func.values.iter().enumerate() {
                    if info.origin == gndli_ir::ValueOrigin::LiveIn(rvn)
                        || info.origin == gndli_ir::ValueOrigin::Param(pi)
                    {
                        hints
                            .entry(BaseKey::of(func, ValueId(idx as u32)))
                            .or_insert(st);
                    }
                }
            }
        }
    }

    // Also seed hints from values that already carry a concrete `struct S *` InferredType.
    for (idx, info) in func.values.iter().enumerate() {
        if let gndli_ir::InferredType::Concrete(tid) = info.ty
            && let Some(st) = ptr_to_struct_tid(store, tid)
        {
            hints
                .entry(BaseKey::of(func, ValueId(idx as u32)))
                .or_insert(st);
        }
    }

    // Propagate struct-pointer field types through `dst = *(base + off)` (e.g. `node->next`).
    for _round in 0..16 {
        let mut changed = false;
        for &(dst, addr, size) in &loads {
            let dk = BaseKey::of(func, dst);
            if hints.contains_key(&dk) {
                continue;
            }
            let Some((bk, off)) = peel_base_offset(func, assign_defs, addr) else {
                continue;
            };
            let Some(&btid) = hints.get(&bk) else {
                continue;
            };
            if let Some((_, fty)) = find_nested_struct_field(store, btid, off, size, 0)
                && let crate::ast::AstType::Ptr { pointee, .. } = fty
                && let crate::ast::AstType::Named {
                    kind,
                    type_id: Some(pt),
                    ..
                } = *pointee
                && kind == "struct"
            {
                hints.insert(dk, pt);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    hints
}

fn ptr_to_struct_tid(store: &TypeStore, tid: TypeId) -> Option<TypeId> {
    let r = match store.resolve_typedefs(tid) {
        Ok(v) => v,
        Err(_e) => tid,
    };
    let TypeDef::Pointer { pointee, .. } = store.get(r)? else {
        return None;
    };
    let pr = match store.resolve_typedefs(*pointee) {
        Ok(v) => v,
        Err(_e) => *pointee,
    };
    matches!(store.get(pr), Some(TypeDef::Struct { .. })).then_some(pr)
}

fn struct_embeds_at_zero(store: &TypeStore, outer: TypeId, inner: TypeId, depth: usize) -> bool {
    if depth > 6 {
        return false;
    }
    let Some(TypeDef::Struct { fields, .. }) = store.get(outer) else {
        return false;
    };
    for f in fields {
        if f.offset != 0 {
            continue;
        }
        let fr = match store.resolve_typedefs(f.ty) {
            Ok(v) => v,
            Err(_e) => f.ty,
        };
        if fr == inner || struct_embeds_at_zero(store, fr, inner, depth + 1) {
            return true;
        }
    }
    false
}

fn peel_base_offset(
    func: &MidFunc,
    assign_defs: &BTreeMap<ValueId, (ExprId, Option<Address>)>,
    addr_id: ExprId,
) -> Option<(BaseKey, u64)> {
    let mut cur = addr_id;
    let mut total_off: i64 = 0;
    for _ in 0..6 {
        match func.exprs.get(cur.index())? {
            PureExpr::Cast { src, .. } => cur = *src,
            PureExpr::PtrSub { base, offset, .. } => {
                total_off = total_off.checked_add(*offset)?;
                cur = *base;
            }
            PureExpr::Binary {
                op: BinaryOp::Add,
                lhs,
                rhs,
                ..
            } => {
                if let Some(PureExpr::Const { value, .. }) = func.exprs.get(rhs.index())
                    && *value <= 0x10_000
                {
                    total_off = total_off.checked_add(*value as i64)?;
                    cur = *lhs;
                } else {
                    return None;
                }
            }
            PureExpr::Value(v) => {
                if let Some(info) = func.values.get(v.index())
                    && info.source.is_some()
                    && (info.source == func.sp_reg || info.source == func.fp_reg)
                {
                    return None;
                }
                if let Some(&(def, _)) = assign_defs.get(v)
                    && (func.values.get(v.index()).is_some_and(|i| i.is_implied())
                        || is_const_offset_add(func, def))
                {
                    cur = def;
                    continue;
                }
                if (0..=0x10_000).contains(&total_off) {
                    return Some((BaseKey::of(func, *v), total_off as u64));
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

/// Match a non-zero `(off, size)` access against a unique named `Struct` in `store` (including
/// nested struct fields). When a nested struct `Inner` and its enclosing `Outer` both match the
/// exact same leaf field chain at `off` (e.g. `Inner` embedded at offset 0 of `Outer`), prefer
/// the unique outermost match only if all candidates share the same leaf; otherwise reject as
/// ambiguous.
pub(crate) fn find_unique_named_struct_field(
    store: &TypeStore,
    off: u64,
    size: u32,
) -> Option<(String, TypeId, Vec<String>, AstType)> {
    if store.len() > crate::display_ro::MAX_HEURISTIC_STRUCTS {
        return None;
    }
    let mut best: Option<(String, TypeId, Vec<String>, AstType)> = None;
    for (tid, def) in store.iter() {
        let TypeDef::Struct { name, .. } = def else {
            continue;
        };
        if is_system_struct_name(name) {
            continue;
        }
        if let Some((chain, fty)) = find_nested_struct_field(store, tid, off, size, 0) {
            let sname = sanitize_c_ident(name, &format!("gndli_struct_{}", tid.0));
            match &mut best {
                None => best = Some((sname, tid, chain, fty)),
                Some(prev) => {
                    if prev.2.last() != chain.last() || prev.3 != fty {
                        return None;
                    }
                    let prev_k = (prev.2.len(), prev.0.as_str(), prev.1);
                    let cur_k = (chain.len(), sname.as_str(), tid);
                    if cur_k < prev_k {
                        *prev = (sname, tid, chain, fty);
                    }
                }
            }
        }
    }
    best
}

/// Return `true` for standard weak/CRT runtime symbols that should never be materialized as
/// required external function references in exported C11 TUs.
pub(crate) fn is_weak_crt_symbol(name: &str) -> bool {
    matches!(
        name,
        "__libc_start_main"
            | "__gmon_start__"
            | "__cxa_finalize"
            | "__cxa_atexit"
            | "__dso_handle"
            | "__stack_chk_fail"
            | "_ITM_deregisterTMCloneTable"
            | "_ITM_registerTMCloneTable"
    )
}

/// If `got_addr` carries a relocation targeting a non-weak-CRT imported/function symbol, return
/// its sanitized base C identifier.
pub(crate) fn resolve_got_func_symbol(view: &ProgramView, got_addr: Address) -> Option<String> {
    for rel in view.relocations() {
        if rel.addr != got_addr {
            continue;
        }
        let Some(sid) = rel.target_symbol else {
            continue;
        };
        let Some(sym) = view.symbol(sid) else {
            continue;
        };
        if sym.name.is_empty() || is_mapping_symbol(sym) {
            continue;
        }
        let base = sym.name.split('@').next().unwrap_or(&sym.name);
        if base.is_empty() || is_weak_crt_symbol(base) {
            continue;
        }
        let is_func_rel = matches!(sym.kind, SymbolKind::Function | SymbolKind::Import)
            || rel.kind.contains("GLOB_DAT")
            || rel.kind.contains("JUMP_SLOT");
        if is_func_rel {
            return Some(sanitize_c_ident(base, "ext_fn"));
        }
    }
    None
}

/// Return `true` if `id` resolves to a scalar, pointer, or enum type (safe for direct C11 field
/// loads/stores without aggregate copying).
pub(crate) fn is_scalar_or_ptr_field(store: &TypeStore, id: TypeId) -> bool {
    let resolved = match store.resolve_typedefs(id) {
        Ok(r) => r,
        Err(_e) => id,
    };
    matches!(
        store.get(resolved),
        Some(
            TypeDef::Bool
                | TypeDef::Int { .. }
                | TypeDef::Float { .. }
                | TypeDef::Pointer { .. }
                | TypeDef::Enum { .. }
        )
    )
}

/// Resolve a PLT stub at `addr` to its relocated GOT symbol name.
pub(crate) fn resolve_plt_symbol_name(
    view: &ProgramView,
    isa: &CompiledIsa,
    addr: Address,
) -> Option<String> {
    gndli_ir::resolve_plt_symbol_name(view, isa, addr)
}

fn is_const_offset_add(func: &MidFunc, id: ExprId) -> bool {
    match func.exprs.get(id.index()) {
        Some(PureExpr::PtrSub { .. }) => true,
        Some(PureExpr::Binary {
            op: BinaryOp::Add | BinaryOp::Sub,
            rhs,
            ..
        }) => matches!(func.exprs.get(rhs.index()), Some(PureExpr::Const { .. })),
        _ => false,
    }
}

/// Recover `((struct S *)(stack_frame + base))[idx].field`, `((struct S *)(stack_frame + base))->field`,
/// or `((T *)(stack_frame + base))[idx]` from a stack-frame address expression using DWARF local
/// variable layout annotations.
pub(crate) fn try_recover_stack_dwarf_access(
    ptr_expr: &AstExpr,
    sp_frame_base: u64,
    dwarf_locals: &[DwarfLocalInfo],
    store: &TypeStore,
    size: u32,
    elem_ty: &AstType,
    origin: Option<Address>,
) -> Option<AstExpr> {
    if dwarf_locals.is_empty() {
        return None;
    }
    let (sf_var, frame_off, dyn_idx) = decompose_stack_addr(ptr_expr)?;
    let sp_off = i128::from(frame_off) - i128::from(sp_frame_base);
    let sp_off = i64::try_from(sp_off).ok()?; // HYGIENE: out-of-range offset returns None
    let dl = dwarf_locals.iter().find(|d| {
        d.size > 0
            && sp_off >= d.sp_offset
            && (sp_off as i128) < i128::from(d.sp_offset) + i128::from(d.size)
    })?;
    let local_frame_base =
        u64::try_from(i128::from(sp_frame_base) + i128::from(dl.sp_offset)).ok()?; // HYGIENE: negative base returns None
    let rel = (sp_off - dl.sp_offset) as u64;
    let base_ptr = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs: Box::new(sf_var),
            rhs: Box::new(AstExpr::int_lit(
                u128::from(local_frame_base),
                64,
                false,
                origin,
            )),
        },
        AstType::ptr(AstType::uint(8)),
        origin,
    );
    let rtid = match store.resolve_typedefs(dl.type_id) {
        Ok(r) => r,
        Err(_err) => dl.type_id,
    };
    match store.get(rtid)? {
        TypeDef::Struct { .. } if dyn_idx.is_none() => {
            let (chain, fty) = find_nested_struct_field(store, rtid, rel, size, 0)?;
            let cur = ensure_struct_ptr_base(base_ptr, store, rtid, origin);
            Some(build_member_chain(cur, &chain, &fty, elem_ty, origin))
        }
        TypeDef::Array { elem, len } => {
            let esz = match store.size_of(*elem) {
                Ok(Some(s)) if s > 0 => s,
                _ => return None,
            };
            let er = match store.resolve_typedefs(*elem) {
                Ok(r) => r,
                Err(_err) => *elem,
            };
            let idx_expr = match dyn_idx {
                None => {
                    let k = rel / esz;
                    if *len > 0 && k >= *len {
                        return None;
                    }
                    let field_rel = rel % esz;
                    return build_stack_array_elem(
                        base_ptr,
                        store,
                        er,
                        esz,
                        AstExpr::int_lit(u128::from(k), 32, false, origin),
                        field_rel,
                        size,
                        elem_ty,
                        origin,
                    );
                }
                Some((idx, stride)) if stride == esz => idx,
                _ => return None,
            };
            build_stack_array_elem(
                base_ptr, store, er, esz, idx_expr, rel, size, elem_ty, origin,
            )
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)] // HYGIENE: internal helper sharing decomposed array access parts
fn build_stack_array_elem(
    base_ptr: AstExpr,
    store: &TypeStore,
    elem_tid: TypeId,
    elem_size: u64,
    idx_expr: AstExpr,
    field_rel: u64,
    access_size: u32,
    fallback_ty: &AstType,
    origin: Option<Address>,
) -> Option<AstExpr> {
    if matches!(store.get(elem_tid), Some(TypeDef::Struct { .. })) {
        let (chain, fty) = find_nested_struct_field(store, elem_tid, field_rel, access_size, 0)?;
        let typed_base = ensure_struct_ptr_base(base_ptr, store, elem_tid, origin);
        let elem_ast = match &typed_base.ty {
            AstType::Ptr { pointee, .. } => (**pointee).clone(),
            _ => AstType::Void,
        };
        let mut cur = AstExpr::new(
            AstExprKind::Index {
                base: Box::new(typed_base),
                index: Box::new(idx_expr),
            },
            elem_ast,
            origin,
        );
        for (i, fname) in chain.iter().enumerate() {
            let is_last = i + 1 == chain.len();
            let sty = if is_last && fty != AstType::Void {
                fty.clone()
            } else if is_last {
                fallback_ty.clone()
            } else {
                AstType::Void
            };
            cur = make_member_expr(cur, fname.clone(), false, sty, origin);
        }
        return Some(cur);
    }
    if field_rel == 0
        && elem_size == u64::from(access_size)
        && is_scalar_or_ptr_field(store, elem_tid)
    {
        let ety = type_id_to_ast(store, elem_tid);
        let typed_base = AstExpr::new(
            AstExprKind::Cast {
                target: AstType::ptr(ety.clone()),
                expr: Box::new(base_ptr),
            },
            AstType::ptr(ety.clone()),
            origin,
        );
        return Some(AstExpr::new(
            AstExprKind::Index {
                base: Box::new(typed_base),
                index: Box::new(idx_expr),
            },
            ety,
            origin,
        ));
    }
    None
}

type DecomposedStackAddr = (AstExpr, u64, Option<(AstExpr, u64)>);

fn decompose_stack_addr(expr: &AstExpr) -> Option<DecomposedStackAddr> {
    let mut total_off: i128 = 0;
    let mut dyn_term: Option<(AstExpr, u64)> = None;
    let mut sf_var: Option<AstExpr> = None;
    let mut work: Vec<(&AstExpr, i8)> = vec![(expr, 1)];
    let mut steps = 0usize;
    while let Some((cur, sign)) = work.pop() {
        steps += 1;
        if steps > 24 {
            return None;
        }
        match &cur.kind {
            AstExprKind::Cast { expr: inner, .. } => work.push((inner, sign)),
            AstExprKind::Var(n) if n == "stack_frame" && sign == 1 && sf_var.is_none() => {
                sf_var = Some(cur.clone());
            }
            AstExprKind::IntLit(c) if *c <= u128::from(u64::MAX) => {
                let sc = i128::from(*c as u64 as i64) * i128::from(sign);
                total_off = total_off.checked_add(sc)?;
            }
            AstExprKind::Binary {
                op: AstBinaryOp::Add,
                lhs,
                rhs,
            } => {
                work.push((lhs, sign));
                work.push((rhs, sign));
            }
            AstExprKind::Binary {
                op: AstBinaryOp::Sub,
                lhs,
                rhs,
            } => {
                work.push((lhs, sign));
                work.push((rhs, -sign));
            }
            _ if sign == 1 && dyn_term.is_none() => {
                dyn_term = Some(extract_scaled_ast_idx(cur)?);
            }
            _ => return None,
        }
    }
    let sf = sf_var?;
    let off = u64::try_from(total_off).ok()?; // HYGIENE: negative offset returns None
    Some((sf, off, dyn_term))
}

pub(crate) fn extract_scaled_ast_idx(expr: &AstExpr) -> Option<(AstExpr, u64)> {
    match &expr.kind {
        AstExprKind::Binary {
            op: AstBinaryOp::Mul,
            lhs,
            rhs,
        } => {
            if let AstExprKind::IntLit(c) = rhs.kind
                && (1..=65_536).contains(&c)
            {
                return Some(((**lhs).clone(), c as u64));
            }
            if let AstExprKind::IntLit(c) = lhs.kind
                && (1..=65_536).contains(&c)
            {
                return Some(((**rhs).clone(), c as u64));
            }
            None
        }
        AstExprKind::Binary {
            op: AstBinaryOp::Shl,
            lhs,
            rhs,
        } => {
            if let AstExprKind::IntLit(k) = rhs.kind
                && (1..=16).contains(&k)
            {
                return Some(((**lhs).clone(), 1u64 << (k as u32)));
            }
            None
        }
        _ => None,
    }
}

/// Fold `base + (idx * size)`, `base + (idx << k)`, byte-pointer `p + idx`, or typed
/// pointer `p + k * size` into `base[idx]` (skipping redundant casts when already typed).
pub(crate) fn try_fold_scaled_index_lvalue(
    ptr_expr: &AstExpr,
    size: u32,
    elem_ty: &AstType,
    origin: Option<Address>,
) -> Option<AstExpr> {
    let AstExprKind::Binary {
        op: AstBinaryOp::Add,
        lhs,
        rhs,
    } = &ptr_expr.kind
    else {
        return None;
    };
    let is_stack = |e: &AstExpr| matches!(&e.kind, AstExprKind::Var(n) if n == "stack_frame");
    let is_byte_ptr = |t: &AstType| crate::print_c_fmt::is_byte_ptr_or_array(t);
    let already_typed_fn = |b: &AstExpr| {
        matches!(
            &b.ty,
            AstType::Ptr { pointee, .. } | AstType::Array { elem: pointee, .. }
                if pointee.as_ref() == elem_ty
                    || (size == 1 && matches!(pointee.as_ref(), AstType::Int { bits: 8, .. }))
        ) || (size == 1
            && matches!(&b.ty, AstType::Named { name, .. } if name == "const char *" || name == "char *"))
    };
    let is_ro_base = |e: &AstExpr| match &e.kind {
        AstExprKind::IntLit(v) => *v >= 0x1000,
        _ => !is_stack(e),
    };
    let (base, idx) = if let Some((i, s)) = extract_scaled_ast_idx(rhs)
        && s == u64::from(size)
        && is_ro_base(lhs)
    {
        ((**lhs).clone(), i)
    } else if let Some((i, s)) = extract_scaled_ast_idx(lhs)
        && s == u64::from(size)
        && is_ro_base(rhs)
    {
        ((**rhs).clone(), i)
    } else if size == 1
        && is_byte_ptr(&lhs.ty)
        && !is_stack(lhs)
        && !matches!(rhs.kind, AstExprKind::IntLit(v) if v >= 0x1000)
    {
        ((**lhs).clone(), (**rhs).clone())
    } else if size > 1
        && matches!(size, 2 | 4 | 8)
        && already_typed_fn(lhs)
        && !is_stack(lhs)
        && let AstExprKind::IntLit(off) = rhs.kind
        && off > 0
        && off <= 0x1000
        && off.is_multiple_of(u128::from(size))
    {
        (
            (**lhs).clone(),
            AstExpr::int_lit(off / u128::from(size), 32, false, origin),
        )
    } else {
        return None;
    };
    let typed_base = if already_typed_fn(&base) {
        base
    } else {
        AstExpr::new(
            AstExprKind::Cast {
                target: AstType::ptr(elem_ty.clone()),
                expr: Box::new(base),
            },
            AstType::ptr(elem_ty.clone()),
            origin,
        )
    };
    Some(AstExpr::new(
        AstExprKind::Index {
            base: Box::new(typed_base),
            index: Box::new(idx),
        },
        elem_ty.clone(),
        origin,
    ))
}

fn is_primitive_ptr_inferred(ty: &gndli_ir::InferredType, store: &TypeStore) -> bool {
    match ty {
        gndli_ir::InferredType::Ptr(inner) => matches!(
            inner.as_ref(),
            gndli_ir::InferredType::Uint(_)
                | gndli_ir::InferredType::Sint(_)
                | gndli_ir::InferredType::Int { .. }
                | gndli_ir::InferredType::Float(_)
                | gndli_ir::InferredType::Bool
                | gndli_ir::InferredType::Ptr(_)
        ),
        gndli_ir::InferredType::Concrete(tid) => {
            let r = store.resolve_typedefs(*tid).unwrap_or(*tid);
            if let Some(TypeDef::Pointer { pointee, .. }) = store.get(r) {
                let pr = store.resolve_typedefs(*pointee).unwrap_or(*pointee);
                matches!(
                    store.get(pr),
                    Some(
                        TypeDef::Int { .. }
                            | TypeDef::Float { .. }
                            | TypeDef::Bool
                            | TypeDef::Array { .. }
                            | TypeDef::Pointer { .. }
                    )
                )
            } else {
                false
            }
        }
        _ => false,
    }
}

/// Look up a direct struct/union field at `offset` (matching `fallback_name` if available) and
/// return its sanitized C identifier and exact [`AstType`].
pub(crate) fn resolve_direct_struct_field(
    store: &TypeStore,
    struct_ty: TypeId,
    offset: u64,
    fallback_name: &str,
) -> Option<(String, AstType)> {
    let resolved = match store.resolve_typedefs(struct_ty) {
        Ok(r) => r,
        Err(_e) => struct_ty,
    };
    let fields = match store.get(resolved)? {
        TypeDef::Struct { fields, .. } | TypeDef::Union { fields, .. } => fields,
        _ => return None,
    };
    let f = fields
        .iter()
        .find(|f| f.offset == offset && !fallback_name.is_empty() && f.name == fallback_name)
        .or_else(|| fields.iter().find(|f| f.offset == offset))?;
    let fname = if f.name.is_empty() {
        format!("field_{:x}", f.offset)
    } else {
        sanitize_c_ident(&f.name, "field")
    };
    Some((fname, type_id_to_ast(store, f.ty)))
}

/// Classify each raw IR call-site argument as coming from a floating-point/vector ABI register
/// (or exceeding 64 bits) so variadic format-string matching keeps GP and FP banks separate.
pub(crate) fn classify_float_call_args(
    func: &MidFunc,
    isa: &CompiledIsa,
    abi: &crate::calls::AbiInfo,
    args: &[ExprId],
) -> Vec<bool> {
    let info = isa.info();
    args.iter()
        .map(|&eid| {
            if let Some(PureExpr::Value(v)) = func.exprs.get(eid.index())
                && let Some(vn) = func.values.get(v.index()).and_then(|i| i.source)
                && vn.space == info.register_space
            {
                return abi.float_arg_regs.iter().any(|rn| {
                    info.registers.by_name(rn).is_some_and(|d| {
                        vn.offset >= d.offset
                            && vn.offset.saturating_add(u64::from(vn.size)) <= d.end_offset()
                    })
                });
            }
            func.expr_bits(eid).is_some_and(|b| b > 64)
        })
        .collect()
}

/// Produce a typed zero/null fallback argument for filling missing call-site operands.
pub(crate) fn default_ast_arg(ty: &AstType, origin: Option<Address>) -> AstExpr {
    match ty {
        AstType::Bool => AstExpr::bool_lit(false, origin),
        AstType::Float { bits } => AstExpr::new(
            AstExprKind::FloatLit {
                bits: *bits,
                raw_bits: 0,
            },
            ty.clone(),
            origin,
        ),
        AstType::Ptr { .. } => AstExpr::new(AstExprKind::IntLit(0), ty.clone(), origin),
        AstType::Named { name, .. } if name == "const char *" => {
            AstExpr::new(AstExprKind::StrLit(String::new()), AstType::c_str(), origin)
        }
        AstType::Named { name, .. } if name == "char *" => {
            AstExpr::new(AstExprKind::IntLit(0), AstType::c_mut_str(), origin)
        }
        AstType::Int { bits, signed } => AstExpr::int_lit(0, *bits, *signed, origin),
        _ => AstExpr::int_lit(0, ty.bit_width().max(8), false, origin),
    }
}
