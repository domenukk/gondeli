// SPDX-License-Identifier: MIT OR Apache-2.0
//! Hoisted per-program read-only symbol index and display-only address substitution, plus
//! pre-indexed `(offset, size) -> Struct` lookup for fast, bounded heuristic field recovery.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{
    Address, AddressSpaceId, FastMap, ProgramView, TypeDef, TypeId, TypeStore, new_fast_map,
};

use crate::ast::{
    AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp, sanitize_c_ident,
};
use crate::export_types::type_id_to_ast;
use crate::lower_fields::{is_scalar_or_ptr_field, is_system_struct_name};

/// Above this many non-system structs in a `TypeStore` (e.g. an 82k-type `.gdt` system archive),
/// heuristic `(offset, size)` matching is scoped to structs referenced by the program's own
/// functions/symbols (or disabled when none are referenced) to prevent `O(|Types|)` scans and
/// archive-wide collisions.
pub(crate) const MAX_HEURISTIC_STRUCTS: usize = 2_048;

/// Single indexed read-only/data symbol entry.
pub(crate) struct RoSymEntry {
    pub(crate) start: u64,
    pub(crate) end: u64,
    pub(crate) addr: Address,
    pub(crate) name: String,
    pub(crate) writable: bool,
    pub(crate) ty: Option<TypeId>,
}

/// Precomputed per-`ProgramView` read-only data symbol and range index (hoisted once across
/// all functions in a wavefront).
pub(crate) struct DisplayRoIndex {
    pub(crate) space: AddressSpaceId,
    pub(crate) ptr_bits: u16,
    /// Entries sorted strictly by `start`.
    pub(crate) syms: Vec<RoSymEntry>,
    /// Non-code initialized RO ranges `(start, end_inclusive)` for unnamed symbol/string display.
    pub(crate) ro_ranges: Vec<(u64, u64)>,
}

impl DisplayRoIndex {
    /// Build a reusable read-only symbol index for `view` (using `fallback_space` when `view`
    /// has no default space).
    pub(crate) fn build(view: &ProgramView, fallback_space: AddressSpaceId) -> Self {
        let space = view.default_space().map_or(fallback_space, |s| s.id);
        let ptr_bits = view
            .default_space()
            .map_or(64u16, |s| u16::from(s.addr_bytes.max(1)) * 8);
        let mut by_addr: BTreeMap<u64, RoSymEntry> = BTreeMap::new();
        for sym in view.symbols() {
            if sym.kind != gndli_core::SymbolKind::Data
                || sym.addr.offset < 0x100
                || sym.name.is_empty()
                || sym.name.starts_with('.')
                || sym.name.starts_with('_')
                || crate::export_rodata::is_mapping_symbol(sym)
            {
                continue;
            }
            let Some(seg) = view.segment_at(sym.addr) else {
                continue;
            };
            if !seg.perms.contains(gndli_core::Perms::READ) {
                continue;
            }
            let base = sym.name.split('.').next().unwrap_or(&sym.name);
            let clean = sanitize_c_ident(base, "");
            if !clean.is_empty() {
                let end = sym.addr.offset.saturating_add(sym.size);
                let writable = seg.perms.contains(gndli_core::Perms::WRITE);
                by_addr.entry(sym.addr.offset).or_insert(RoSymEntry {
                    start: sym.addr.offset,
                    end,
                    addr: sym.addr,
                    name: clean,
                    writable,
                    ty: sym.ty,
                });
            }
        }
        let has_sep_ro = view.segments().any(|s| {
            s.perms.contains(gndli_core::Perms::READ)
                && !s.perms.contains(gndli_core::Perms::EXECUTE)
                && !s.perms.contains(gndli_core::Perms::WRITE)
                && s.range.start >= 0x100
                && s.initialized_len > 0
        });
        let mut ro_ranges = Vec::new();
        for seg in view.segments() {
            if seg.range.space != space
                || !seg.perms.contains(gndli_core::Perms::READ)
                || seg.perms.contains(gndli_core::Perms::WRITE)
                || seg.initialized_len == 0
            {
                continue;
            }
            let seg_end = seg.range.start.saturating_add(seg.initialized_len);
            if seg.perms.contains(gndli_core::Perms::EXECUTE) {
                if has_sep_ro {
                    continue;
                }
                let fn_end = view
                    .functions()
                    .filter_map(|f| {
                        let sz = f.size.unwrap_or(0);
                        let entry = f.entry.offset & !1;
                        (sz > 0
                            && f.entry.space == space
                            && entry >= seg.range.start
                            && entry < seg_end)
                            .then_some(entry.saturating_add(sz))
                    })
                    .max()
                    .unwrap_or(0);
                let sym_end = view
                    .symbols()
                    .filter_map(|s| {
                        let off = s.addr.offset & !1;
                        if s.addr.space != space || off < seg.range.start || off >= seg_end {
                            return None;
                        }
                        let base = s.name.split('.').next().unwrap_or(&s.name);
                        let is_code_map = matches!(base, "$a" | "$t" | "$x")
                            || base.starts_with("$a.")
                            || base.starts_with("$t.")
                            || base.starts_with("$x.");
                        if matches!(base, "_fini" | "_etext" | "etext") || is_code_map {
                            Some(off.saturating_add(s.size.max(if base == "_fini" {
                                4
                            } else {
                                0
                            })))
                        } else {
                            None
                        }
                    })
                    .max()
                    .unwrap_or(0);
                let text_end = fn_end.max(sym_end).max(0x100).max(seg.range.start);
                if text_end < seg_end {
                    ro_ranges.push((text_end, seg_end));
                }
            } else if seg.range.start >= 0x100 {
                ro_ranges.push((seg.range.start, seg_end));
            }
        }
        Self {
            space,
            ptr_bits,
            syms: by_addr.into_values().collect(),
            ro_ranges,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.syms.is_empty() && self.ro_ranges.is_empty()
    }

    /// Find the first symbol (lowest `start`) covering `off` (`off == start` or `start < off <= end`).
    fn find_sym(&self, off: u64) -> Option<&RoSymEntry> {
        let pos = self.syms.partition_point(|e| e.start <= off);
        if pos == 0 {
            return None;
        }
        let mut idx = pos;
        let mut best: Option<&RoSymEntry> = None;
        // Scan backward over entries whose `start <= off` (bounded for nested/overlapping ranges).
        let floor = pos.saturating_sub(16);
        while idx > floor {
            idx -= 1;
            let e = &self.syms[idx];
            if off == e.start || (off > e.start && off <= e.end && e.end > e.start) {
                best = Some(e);
            } else if off > e.start && best.is_some() {
                break;
            }
        }
        best
    }
}

/// Replace constant integer addresses landing on named data symbols or unnamed `.rodata` strings
/// using a precomputed [`DisplayRoIndex`].
pub(crate) fn substitute_display_ro_symbols_with_index(
    func: &mut AstFunc,
    view: &ProgramView,
    index: &DisplayRoIndex,
) {
    if index.is_empty() {
        return;
    }
    subst_ro_stmts(&mut func.body, view, index, 0);
}

fn subst_ro_stmts(stmts: &mut [AstStmt], view: &ProgramView, idx: &DisplayRoIndex, depth: usize) {
    if depth > 256 {
        return;
    }
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                subst_ro_expr(e, view, idx, true, false, 0);
            }
            AstStmtKind::Assign { lhs, rhs } => {
                subst_ro_expr(lhs, view, idx, false, true, 0);
                subst_ro_expr(rhs, view, idx, true, false, 0);
            }
            AstStmtKind::VarDecl { var, init: Some(e) } => {
                subst_ro_expr(e, view, idx, true, var.ty.is_ptr(), 0);
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                subst_ro_expr(cond, view, idx, true, false, 0);
                subst_ro_stmts(then_body, view, idx, depth + 1);
                if let Some(eb) = else_body {
                    subst_ro_stmts(eb, view, idx, depth + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                subst_ro_expr(cond, view, idx, true, false, 0);
                subst_ro_stmts(body, view, idx, depth + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    subst_ro_stmts(core::slice::from_mut(i), view, idx, depth + 1);
                }
                if let Some(c) = cond {
                    subst_ro_expr(c, view, idx, true, false, 0);
                }
                if let Some(st) = step {
                    subst_ro_stmts(core::slice::from_mut(st), view, idx, depth + 1);
                }
                subst_ro_stmts(body, view, idx, depth + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                subst_ro_expr(selector, view, idx, false, false, 0);
                for a in arms {
                    subst_ro_stmts(&mut a.body, view, idx, depth + 1);
                }
                if let Some(d) = default {
                    subst_ro_stmts(d, view, idx, depth + 1);
                }
            }
            AstStmtKind::Block(inner) => subst_ro_stmts(inner, view, idx, depth + 1),
            _ => {}
        }
    }
}

fn subst_ro_expr(
    expr: &mut AstExpr,
    view: &ProgramView,
    idx: &DisplayRoIndex,
    allow_str: bool,
    ptr_ctx: bool,
    depth: usize,
) {
    if depth > 256 {
        return;
    }
    let origin = expr.origin_addr;
    match &mut expr.kind {
        AstExprKind::IntLit(v)
            if expr.ty.bit_width() >= 32 && *v >= 0x100 && *v <= u128::from(u64::MAX) =>
        {
            let off = *v as u64;
            let is_ptr_w = expr.ty.bit_width() >= idx.ptr_bits || expr.ty.is_ptr();
            if let Some(sym) = idx.find_sym(off)
                && (!sym.writable || is_ptr_w)
                && (off == sym.start || is_ptr_w)
            {
                let mut base_ty = if sym.writable {
                    AstType::ptr(AstType::uint(8))
                } else {
                    AstType::const_ptr(AstType::uint(8))
                };
                if off == sym.start
                    && let Some(tid) = sym.ty
                {
                    let sty = type_id_to_ast(view.types(), tid);
                    if let AstType::Array { elem, .. } = sty {
                        base_ty = if sym.writable {
                            AstType::ptr(*elem)
                        } else {
                            AstType::const_ptr(*elem)
                        };
                    }
                }
                let g = AstExpr::new(
                    AstExprKind::Global {
                        name: sym.name.clone(),
                        addr: sym.addr,
                    },
                    base_ty.clone(),
                    origin,
                );
                if off == sym.start {
                    *expr = g;
                } else {
                    *expr = AstExpr::new(
                        AstExprKind::Binary {
                            op: crate::ast::AstBinaryOp::Add,
                            lhs: Box::new(g),
                            rhs: Box::new(AstExpr::int_lit(
                                u128::from(off - sym.start),
                                idx.ptr_bits,
                                false,
                                origin,
                            )),
                        },
                        base_ty,
                        origin,
                    );
                }
                return;
            }
            let in_ro = idx.ro_ranges.iter().any(|&(s, e)| off >= s && off <= e);
            if in_ro && is_ptr_w {
                let addr = Address::new(idx.space, off);
                if allow_str
                    && let Some(s) = crate::ast::read_ro_c_string(view, addr)
                    && s.len() >= 2
                {
                    expr.kind = AstExprKind::StrLit(s);
                    expr.ty = AstType::c_str();
                    return;
                }
                if ptr_ctx && (idx.ptr_bits >= 64 || expr.ty.is_ptr()) {
                    expr.kind = AstExprKind::Global {
                        name: format!("rodata_{off:x}"),
                        addr,
                    };
                    expr.ty = AstType::const_ptr(AstType::uint(8));
                }
            }
        }
        AstExprKind::Unary { op, arg } => {
            let is_deref = *op == AstUnaryOp::Deref;
            let is_byte_deref = is_deref && expr.ty.bit_width() <= 8;
            subst_ro_expr(
                arg,
                view,
                idx,
                allow_str && !is_deref || is_byte_deref,
                ptr_ctx || is_deref,
                depth + 1,
            );
        }
        AstExprKind::Cast { target, expr: arg } => {
            if idx.ptr_bits < 64
                && crate::display_slots::try_symbolize_ro_cast_lit32(
                    target,
                    arg,
                    allow_str,
                    view,
                    idx.space,
                    &idx.ro_ranges,
                    |o| idx.find_sym(o).is_some(),
                )
            {
                return;
            }
            let to_ptr = target.is_ptr();
            let to_non_byte_ptr = matches!(
                target,
                AstType::Ptr { pointee, .. } if pointee.bit_width() > 8
            );
            subst_ro_expr(
                arg,
                view,
                idx,
                allow_str && !to_non_byte_ptr,
                ptr_ctx || to_ptr,
                depth + 1,
            );
        }
        AstExprKind::Member { base: arg, .. } => {
            subst_ro_expr(arg, view, idx, false, true, depth + 1);
        }
        AstExprKind::Binary { op, lhs, rhs } => {
            use crate::ast::AstBinaryOp;
            let non_ptr_lit = matches!(
                op,
                AstBinaryOp::BitXor
                    | AstBinaryOp::BitAnd
                    | AstBinaryOp::BitOr
                    | AstBinaryOp::Mul
                    | AstBinaryOp::Div
                    | AstBinaryOp::Rem
            );
            let add_sub = matches!(op, AstBinaryOp::Add | AstBinaryOp::Sub);
            if !(non_ptr_lit && matches!(lhs.kind, AstExprKind::IntLit(_))) {
                subst_ro_expr(
                    lhs,
                    view,
                    idx,
                    allow_str && !non_ptr_lit,
                    ptr_ctx || add_sub,
                    depth + 1,
                );
            }
            if !matches!(op, AstBinaryOp::Shl | AstBinaryOp::Shr)
                && !(non_ptr_lit && matches!(rhs.kind, AstExprKind::IntLit(_)))
            {
                subst_ro_expr(
                    rhs,
                    view,
                    idx,
                    allow_str && !non_ptr_lit,
                    ptr_ctx || add_sub,
                    depth + 1,
                );
            }
        }
        AstExprKind::Index { base, index } => {
            subst_ro_expr(base, view, idx, expr.ty.bit_width() <= 8, true, depth + 1);
            subst_ro_expr(index, view, idx, false, false, depth + 1);
        }
        AstExprKind::Call { callee, args, .. } => {
            subst_ro_expr(callee, view, idx, false, true, depth + 1);
            for a in args {
                subst_ro_expr(a, view, idx, true, a.ty.is_ptr(), depth + 1);
            }
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            subst_ro_expr(cond, view, idx, true, false, depth + 1);
            subst_ro_expr(then_expr, view, idx, allow_str, ptr_ctx, depth + 1);
            subst_ro_expr(else_expr, view, idx, allow_str, ptr_ctx, depth + 1);
        }
        _ => {}
    }
}

/// Unique `(offset, size)` match record inside [`StructFieldIndex`].
#[derive(Clone)]
pub(crate) struct IndexedFieldHit {
    pub(crate) sname: String,
    pub(crate) tid: TypeId,
    pub(crate) chain: Vec<String>,
    pub(crate) fty: AstType,
}

#[derive(Clone)]
enum FieldSlot {
    Unique(IndexedFieldHit),
    Ambiguous,
}

type LeafFieldMap = FastMap<(u64, u32), Option<(Vec<String>, AstType)>>;

/// Pre-indexed `(offset, size) -> unique named struct field` table hoisted once per
/// `ProgramView`. When huge system archives (`> MAX_HEURISTIC_STRUCTS` non-system structs, e.g.
/// 82k-type `.gdt` files) are loaded, scopes heuristic indexing strictly to structs referenced
/// by the program's own defined functions/data symbols (and disables it if still too large).
pub(crate) struct StructFieldIndex {
    pub(crate) has_named_struct: bool,
    entries: FastMap<(u64, u32), FieldSlot>,
}

impl StructFieldIndex {
    /// Build the `(offset, size)` field index for `view`.
    pub(crate) fn build(view: &ProgramView) -> Self {
        let store = view.types();
        let candidates = select_heuristic_structs(view, store);
        if candidates.is_empty() {
            return Self {
                has_named_struct: false,
                entries: new_fast_map(),
            };
        }
        let mut entries: FastMap<(u64, u32), FieldSlot> = new_fast_map();
        let mut prefix = Vec::new();
        for tid in candidates {
            let Some(TypeDef::Struct { name, .. }) = store.get(tid) else {
                continue;
            };
            let sname = sanitize_c_ident(name, &format!("gndli_struct_{}", tid.0));
            let mut per_struct: LeafFieldMap = new_fast_map();
            prefix.clear();
            collect_struct_leaves(store, tid, 0, &mut prefix, 0, &mut per_struct);
            for (key, val) in per_struct {
                let Some((chain, fty)) = val else {
                    continue;
                };
                let hit = IndexedFieldHit {
                    sname: sname.clone(),
                    tid,
                    chain,
                    fty,
                };
                match entries.get_mut(&key) {
                    None => {
                        entries.insert(key, FieldSlot::Unique(hit));
                    }
                    Some(slot) => match slot {
                        FieldSlot::Ambiguous => {}
                        FieldSlot::Unique(prev) => {
                            if prev.chain.last() == hit.chain.last() && prev.fty == hit.fty {
                                let prev_k = (prev.chain.len(), prev.sname.as_str(), prev.tid);
                                let hit_k = (hit.chain.len(), hit.sname.as_str(), hit.tid);
                                if hit_k < prev_k {
                                    *prev = hit;
                                }
                            } else {
                                *slot = FieldSlot::Ambiguous;
                            }
                        }
                    },
                }
            }
        }
        Self {
            has_named_struct: true,
            entries,
        }
    }

    /// Look up the unique non-system named struct field matching `(off, size)` in `O(1)`.
    pub(crate) fn lookup(&self, off: u64, size: u32) -> Option<&IndexedFieldHit> {
        match self.entries.get(&(off, size))? {
            FieldSlot::Unique(hit) => Some(hit),
            FieldSlot::Ambiguous => None,
        }
    }
}

fn select_heuristic_structs(view: &ProgramView, store: &TypeStore) -> Vec<TypeId> {
    if store.len() <= MAX_HEURISTIC_STRUCTS {
        return store
            .iter()
            .filter_map(|(tid, def)| {
                matches!(
                    def,
                    TypeDef::Struct { name, fields, .. }
                        if !is_system_struct_name(name) && !fields.is_empty()
                )
                .then_some(tid)
            })
            .collect();
    }
    // Huge TypeStore (e.g. imported 82k-type `.gdt`): check whether non-system structs alone fit
    // or else scope strictly to structs referenced by defined functions/data symbols.
    let mut all_named = Vec::new();
    let mut overflow = false;
    for (tid, def) in store.iter() {
        if matches!(
            def,
            TypeDef::Struct { name, fields, .. }
                if !is_system_struct_name(name) && !fields.is_empty()
        ) {
            if all_named.len() >= MAX_HEURISTIC_STRUCTS {
                overflow = true;
                break;
            }
            all_named.push(tid);
        }
    }
    if !overflow {
        return all_named;
    }
    // Collect structs reachable from executable defined function signatures & data symbols.
    let mut roots: Vec<TypeId> = Vec::new();
    for f in view.functions() {
        if !f.is_thunk
            && view
                .segment_at(f.entry)
                .is_some_and(|s| s.perms.contains(gndli_core::Perms::EXECUTE))
            && let Some(sig) = f.signature
        {
            roots.push(sig);
        }
    }
    for s in view.symbols() {
        if matches!(s.kind, gndli_core::SymbolKind::Data)
            && let Some(tid) = s.ty
        {
            roots.push(tid);
        }
    }
    let mut visited: BTreeSet<TypeId> = BTreeSet::new();
    let mut scoped: BTreeSet<TypeId> = BTreeSet::new();
    while let Some(tid) = roots.pop() {
        if !visited.insert(tid) || visited.len() > MAX_HEURISTIC_STRUCTS * 4 {
            continue;
        }
        let Some(def) = store.get(tid) else {
            continue;
        };
        match def {
            TypeDef::Typedef { target, .. } => roots.push(*target),
            TypeDef::Pointer { pointee, .. } => roots.push(*pointee),
            TypeDef::Array { elem, .. } => roots.push(*elem),
            TypeDef::FuncProto { ret, params, .. } => {
                roots.push(*ret);
                for p in params {
                    roots.push(p.ty);
                }
            }
            TypeDef::Struct { name, fields, .. } => {
                if !is_system_struct_name(name) && !fields.is_empty() {
                    scoped.insert(tid);
                }
                for f in fields {
                    roots.push(f.ty);
                }
            }
            TypeDef::Union { fields, .. } => {
                for f in fields {
                    roots.push(f.ty);
                }
            }
            _ => {}
        }
    }
    if scoped.len() > MAX_HEURISTIC_STRUCTS {
        Vec::new()
    } else {
        scoped.into_iter().collect()
    }
}

fn collect_struct_leaves(
    store: &TypeStore,
    tid: TypeId,
    base_off: u64,
    prefix: &mut Vec<String>,
    depth: usize,
    out: &mut LeafFieldMap,
) {
    if depth > 8 {
        return;
    }
    let resolved = store.resolve_typedefs(tid).unwrap_or(tid);
    let Some(TypeDef::Struct { fields, .. }) = store.get(resolved) else {
        return;
    };
    let mut off_counts: FastMap<u64, usize> = new_fast_map();
    for f in fields {
        *off_counts.entry(f.offset).or_insert(0) += 1;
    }
    for f in fields {
        let Some(abs_off) = base_off.checked_add(f.offset) else {
            continue;
        };
        let fname = if f.name.is_empty() {
            format!("field_{:x}", f.offset)
        } else {
            sanitize_c_ident(&f.name, "field")
        };
        if off_counts.get(&f.offset).copied().unwrap_or(0) == 1
            && let Ok(Some(fsz)) = store.size_of(f.ty)
            && let Ok(sz_u32) = u32::try_from(fsz)
            && is_scalar_or_ptr_field(store, f.ty)
        {
            let mut chain = prefix.clone();
            chain.push(fname.clone());
            let fty = type_id_to_ast(store, f.ty);
            match out.get_mut(&(abs_off, sz_u32)) {
                None => {
                    out.insert((abs_off, sz_u32), Some((chain, fty)));
                }
                Some(slot) => {
                    // Direct leaf wins over nested at same struct level; duplicate marks ambiguous.
                    if let Some((prev_c, _)) = slot {
                        if chain.len() < prev_c.len() {
                            *slot = Some((chain, fty));
                        } else if chain.len() == prev_c.len() {
                            *slot = None;
                        }
                    }
                }
            }
            continue;
        }
        let fr = store.resolve_typedefs(f.ty).unwrap_or(f.ty);
        if matches!(store.get(fr), Some(TypeDef::Struct { .. })) {
            prefix.push(fname);
            collect_struct_leaves(store, fr, abs_off, prefix, depth + 1, out);
            prefix.pop();
        }
    }
}

/// Reusable per-program indexes hoisted once across a wavefront decompilation pass.
pub(crate) struct ProgramDecompIndex {
    pub(crate) all_fn_entries: BTreeSet<Address>,
    pub(crate) fn_syms: BTreeSet<String>,
    pub(crate) ro_index: DisplayRoIndex,
    pub(crate) struct_fields: StructFieldIndex,
    pub(crate) lift_cache: std::sync::Arc<gndli_lift::LruLiftCache>,
}

impl ProgramDecompIndex {
    /// Build hoisted indexes for `view` (populating `fn_syms` only when `emit_rust` is enabled).
    pub(crate) fn build(
        view: &ProgramView,
        fallback_space: AddressSpaceId,
        emit_rust: bool,
    ) -> Self {
        let all_fn_entries = view.functions().map(|f| f.entry).collect();
        let fn_syms = if emit_rust {
            crate::vtable_promote::collect_display_rs_fn_syms(view)
        } else {
            BTreeSet::new()
        };
        let ro_index = DisplayRoIndex::build(view, fallback_space);
        let struct_fields = StructFieldIndex::build(view);
        let lift_cache = std::sync::Arc::new(gndli_lift::LruLiftCache::new(16_384));
        Self {
            all_fn_entries,
            fn_syms,
            ro_index,
            struct_fields,
            lift_cache,
        }
    }
}
