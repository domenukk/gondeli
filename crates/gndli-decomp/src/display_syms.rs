// SPDX-License-Identifier: MIT OR Apache-2.0
//! Display-only symbol/string substitution and callee signature collection for readable C11 and
//! Rust emission in [`crate::pipeline`].

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{Address, FastSet, ProgramView, TypeDef, TypeId, new_fast_set};

use crate::ast::{
    AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp, AstVar,
    sanitize_c_ident,
};
use crate::calls::{AbiInfo, RecoveredProto, resolve_known_proto};

/// Collect callee `(ret_ty, param_tys, variadic)` signatures for readable Rust emission so
/// call arguments are coerced to the callee's declared parameter types (e.g. `i32` vs `u64`).
///
/// Looks up only callees actually referenced by `func` (avoiding `O(F^2)` cloning of all
/// previously recovered `known_protos` across large programs).
pub(crate) fn collect_display_rs_fn_sigs(
    func: &AstFunc,
    view: &ProgramView,
    abi: &AbiInfo,
    known_protos: &BTreeMap<Address, RecoveredProto>,
) -> BTreeMap<String, (AstType, Vec<AstType>, bool)> {
    let mut calls: BTreeMap<String, Option<Address>> = BTreeMap::new();
    collect_call_targets(&func.body, &mut calls, 0);
    if calls.is_empty() {
        return BTreeMap::new();
    }
    let mut sigs: BTreeMap<String, (AstType, Vec<AstType>, bool)> = BTreeMap::new();
    let mut missing: Vec<(String, Option<Address>)> = Vec::new();
    let store = view.types();
    let pb = abi.ptr_bits;
    let map_proto = |name: &str, p: &RecoveredProto| {
        let mut rt = crate::display_rs_types::map_rs_size_t(&p.ret_ty, p.ret_type_id, store, pb);
        let mut ps: Vec<AstType> = p
            .params
            .iter()
            .map(|v| crate::display_rs_types::map_rs_size_t(&v.ty, v.type_id, store, pb))
            .collect();
        let ptids: Vec<Option<gndli_core::TypeId>> = p.params.iter().map(|v| v.type_id).collect();
        crate::display_rs_types::map_libc_size_t_sig(
            name,
            &mut rt,
            p.ret_type_id,
            &mut ps,
            &ptids,
            pb,
        );
        (rt, ps, p.variadic)
    };
    for (name, addr) in calls {
        if let Some(a) = addr
            && let Some(p) = known_protos.get(&a)
        {
            let sig = map_proto(&name, p);
            sigs.insert(name, sig);
            continue;
        }
        missing.push((name, addr));
    }
    if !missing.is_empty() {
        let mut by_name: BTreeMap<&str, &RecoveredProto> = BTreeMap::new();
        for p in known_protos.values() {
            by_name.entry(p.name.as_str()).or_insert(p);
        }
        for (name, addr) in missing {
            if let Some(p) = by_name.get(name.as_str()) {
                let sig = map_proto(&name, p);
                sigs.insert(name, sig);
            } else if let Some(p) = resolve_known_proto(view, addr, &name, abi) {
                let sig = map_proto(&name, &p);
                sigs.insert(name, sig);
            }
        }
    }
    sigs
}

fn collect_call_targets(
    stmts: &[AstStmt],
    out: &mut BTreeMap<String, Option<Address>>,
    depth: usize,
) {
    if depth > 256 {
        return;
    }
    fn walk_e(e: &AstExpr, out: &mut BTreeMap<String, Option<Address>>, d: usize) {
        if d > 256 {
            return;
        }
        match &e.kind {
            AstExprKind::Call {
                callee,
                args,
                target_addr,
            } => {
                if let AstExprKind::Global { name, addr } = &callee.kind {
                    out.entry(name.clone())
                        .or_insert_with(|| (*target_addr).or(Some(*addr)));
                }
                walk_e(callee, out, d + 1);
                for a in args {
                    walk_e(a, out, d + 1);
                }
            }
            AstExprKind::Unary { arg, .. }
            | AstExprKind::Cast { expr: arg, .. }
            | AstExprKind::Member { base: arg, .. } => walk_e(arg, out, d + 1),
            AstExprKind::Binary { lhs, rhs, .. } => {
                walk_e(lhs, out, d + 1);
                walk_e(rhs, out, d + 1);
            }
            AstExprKind::Index { base, index } => {
                walk_e(base, out, d + 1);
                walk_e(index, out, d + 1);
            }
            AstExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                walk_e(cond, out, d + 1);
                walk_e(then_expr, out, d + 1);
                walk_e(else_expr, out, d + 1);
            }
            _ => {}
        }
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => walk_e(e, out, 0),
            AstStmtKind::Assign { lhs, rhs } => {
                walk_e(lhs, out, 0);
                walk_e(rhs, out, 0);
            }
            AstStmtKind::VarDecl { init: Some(e), .. } => walk_e(e, out, 0),
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                walk_e(cond, out, 0);
                collect_call_targets(then_body, out, depth + 1);
                if let Some(eb) = else_body {
                    collect_call_targets(eb, out, depth + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                walk_e(cond, out, 0);
                collect_call_targets(body, out, depth + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    collect_call_targets(core::slice::from_ref(i), out, depth + 1);
                }
                if let Some(c) = cond {
                    walk_e(c, out, 0);
                }
                if let Some(st) = step {
                    collect_call_targets(core::slice::from_ref(st), out, depth + 1);
                }
                collect_call_targets(body, out, depth + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                walk_e(selector, out, 0);
                for a in arms {
                    collect_call_targets(&a.body, out, depth + 1);
                }
                if let Some(d) = default {
                    collect_call_targets(d, out, depth + 1);
                }
            }
            AstStmtKind::Block(b) => collect_call_targets(b, out, depth + 1),
            _ => {}
        }
    }
}

/// Replace constant integer addresses landing on named data symbols (including `sym + off`
/// end-of-array pointers), unnamed `.rodata` C strings, and unnamed `.rodata` table bases in
/// pointer context on a display-only AST clone so standalone `--format c` and `--format rs` stay
/// readable while `out.ast` keeps raw addresses for `export_tu`.
pub(crate) fn substitute_display_ro_symbols(func: &mut AstFunc, view: &ProgramView) {
    let idx = crate::display_ro::DisplayRoIndex::build(view, func.entry.space);
    crate::display_ro::substitute_display_ro_symbols_with_index(func, view, &idx);
}

struct PromotedLocal {
    frame_base: u64,
    size: u64,
    type_id: TypeId,
    ast_ty: AstType,
    name: String,
    is_array: bool,
    elem_size: u64,
    elem_ty: AstType,
    array_len: u64,
}

/// Promote named non-overlapping DWARF local variables out of `stack_frame[]` on a display-only
/// AST clone (leaving `out.ast` untouched for compilable `export_tu` / `export_rs_tu` output),
/// then apply user `var.rename.<old>` annotations via [`apply_display_var_renames`].
pub(crate) fn promote_display_dwarf_locals(func: &mut AstFunc, view: &ProgramView) {
    promote_dwarf_locals_inner(func, view);
    apply_display_var_renames(func, view);
}

/// Annotation key prefix written by the Ghidra-compat `rename_variable` tool on a function entry
/// (`var.rename.<old_name>` -> annotation text `<new_name>`).
pub(crate) const VAR_RENAME_KEY_PREFIX: &str = "var.rename.";

/// Collect `old -> new` display variable renames from `var.rename.<old>` annotations at `entry`.
///
/// New names are sanitized to C identifiers; empty or identity renames are dropped.
#[must_use]
pub(crate) fn collect_var_renames(view: &ProgramView, entry: Address) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for ann in view.annotations_at(entry) {
        let Some(old) = ann.key.strip_prefix(VAR_RENAME_KEY_PREFIX) else {
            continue;
        };
        let new_raw = ann.text.trim();
        if old.is_empty() || new_raw.is_empty() {
            continue;
        }
        let new_name = sanitize_c_ident(new_raw, "var");
        if new_name != old {
            out.insert(old.to_string(), new_name);
        }
    }
    out
}

/// Rename parameters, locals, inner `VarDecl`s, and every `Var` reference on a display-only AST
/// clone according to `var.rename.<old>` annotations at the function entry.
///
/// Renames are applied simultaneously (so swaps work). A rename is skipped when its target name
/// collides with another variable that is not itself being renamed away, or when two renames
/// target the same new name, so the display output never aliases two distinct variables.
pub(crate) fn apply_display_var_renames(func: &mut AstFunc, view: &ProgramView) {
    let requested = collect_var_renames(view, func.entry);
    if requested.is_empty() {
        return;
    }
    let mut existing: BTreeSet<String> = func
        .params
        .iter()
        .chain(func.locals.iter())
        .map(|v| v.name.clone())
        .collect();
    crate::ast_cleanup::collect_used_vars_stmts(&func.body, &mut existing, 0);
    let mut renames: BTreeMap<String, String> = requested
        .into_iter()
        .filter(|(old, _)| existing.contains(old))
        .collect();
    // Drop renames until the simultaneous `old -> new` mapping over all names is injective.
    loop {
        let mut final_counts: BTreeMap<&str, usize> = BTreeMap::new();
        for name in &existing {
            let fin = renames.get(name).map_or(name.as_str(), String::as_str);
            *final_counts.entry(fin).or_insert(0) += 1;
        }
        let clashing: BTreeSet<String> = renames
            .iter()
            .filter(|(_, n)| final_counts.get(n.as_str()).copied().unwrap_or(0) > 1)
            .map(|(o, _)| o.clone())
            .collect();
        if clashing.is_empty() {
            break;
        }
        renames.retain(|o, _| !clashing.contains(o));
    }
    if renames.is_empty() {
        return;
    }
    for v in func.params.iter_mut().chain(func.locals.iter_mut()) {
        if let Some(n) = renames.get(&v.name) {
            v.name.clone_from(n);
        }
    }
    crate::display_refine::walk_stmts_mut(&mut func.body, 0, &mut |st| {
        if let AstStmtKind::VarDecl { var, .. } = &mut st.kind
            && let Some(n) = renames.get(&var.name)
        {
            var.name.clone_from(n);
        }
    });
    crate::display_refine::walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, _is_lhs| {
        rename_vars_in_expr(e, &renames, 0);
    });
}

fn rename_vars_in_expr(e: &mut AstExpr, renames: &BTreeMap<String, String>, depth: usize) {
    if depth > crate::ast::MAX_AST_DEPTH {
        return;
    }
    if let AstExprKind::Var(name) = &mut e.kind
        && let Some(n) = renames.get(name.as_str())
    {
        name.clone_from(n);
    }
    crate::display_refine::for_each_child_expr_mut(e, &mut |c| {
        rename_vars_in_expr(c, renames, depth + 1);
    });
}

fn promote_dwarf_locals_inner(func: &mut AstFunc, view: &ProgramView) {
    const STACK_POS_SLACK: u64 = 128;
    let Some(frame_len) = func.locals.iter().find_map(|v| {
        if v.name == "stack_frame"
            && let AstType::Array { len, .. } = v.ty
        {
            Some(len)
        } else {
            None
        }
    }) else {
        return;
    };
    let Some(sp_frame_base) = frame_len.checked_sub(STACK_POS_SLACK) else {
        return;
    };
    let raw_locals = gndli_ir::parse_dwarf_locals(view, func.entry);
    if raw_locals.is_empty() {
        return;
    }
    let store = view.types();
    let mut used_names: BTreeSet<String> = func
        .params
        .iter()
        .chain(func.locals.iter())
        .map(|v| v.name.clone())
        .collect();
    crate::ast_cleanup::collect_used_vars_stmts(&func.body, &mut used_names, 0);

    let mut cands: Vec<PromotedLocal> = Vec::new();
    for dl in raw_locals {
        if dl.size == 0 || dl.size > sp_frame_base {
            continue;
        }
        let Ok(fb) = u64::try_from(i128::from(sp_frame_base) + i128::from(dl.sp_offset)) else {
            continue;
        };
        if fb.saturating_add(dl.size) > sp_frame_base {
            continue;
        }
        let rtid = store.resolve_typedefs(dl.type_id).unwrap_or(dl.type_id);
        let Some(tdef) = store.get(rtid) else {
            continue;
        };
        let (is_array, elem_size, elem_ty, array_len) = match tdef {
            TypeDef::Array { elem, len } if *len > 0 => {
                let Ok(Some(esz)) = store.size_of(*elem) else {
                    continue;
                };
                if esz == 0 {
                    continue;
                }
                (
                    true,
                    esz,
                    crate::export_types::type_id_to_ast(store, *elem),
                    *len,
                )
            }
            TypeDef::Struct { fields, .. } if !fields.is_empty() => (false, 0, AstType::Void, 0),
            TypeDef::Int { .. } | TypeDef::Float { .. } | TypeDef::Pointer { .. } => {
                (false, 0, AstType::Void, 0)
            }
            _ => continue,
        };
        // Reject overlaps with previously accepted locals.
        if cands
            .iter()
            .any(|c| fb < c.frame_base + c.size && c.frame_base < fb + dl.size)
        {
            continue;
        }
        let ast_ty = crate::export_types::type_id_to_ast(store, rtid);
        if ast_ty == AstType::Void {
            continue;
        }
        let base_name = sanitize_c_ident(&dl.name, "local");
        let mut name = base_name.clone();
        let mut suffix = 2u32;
        while !used_names.insert(name.clone()) {
            name = format!("{base_name}_{suffix}");
            suffix += 1;
        }
        cands.push(PromotedLocal {
            frame_base: fb,
            size: dl.size,
            type_id: rtid,
            ast_ty,
            name,
            is_array,
            elem_size,
            elem_ty,
            array_len,
        });
    }
    if cands.is_empty() {
        return;
    }
    cands.sort_by_key(|c| c.frame_base);

    // Soundness guard (all-or-nothing per candidate): collect every `stack_frame + off` reference
    // and reject promoting a local if any reference lands inside its interior without resolving to
    // it (which would disconnect `dl` from `stack_frame`), or immediately precedes it as a
    // pre-decremented base pointer (`[fb - 4, fb)`), or accesses raw `stack_frame + 0` / untracked
    // bare `stack_frame`.
    let mut sf_offs: FastSet<u64> = new_fast_set();
    let mut has_bare_sf = false;
    crate::display_slots::collect_sf_offs_stmts(&func.body, &mut sf_offs, &mut has_bare_sf);
    if has_bare_sf || sf_offs.contains(&0) {
        return;
    }
    let cand_ranges: Vec<(u64, u64)> = cands
        .iter()
        .map(|c| (c.frame_base, c.frame_base.saturating_add(c.size)))
        .collect();
    cands.retain(|dl| {
        let lo = dl.frame_base;
        let hi = lo.saturating_add(dl.size);
        let pre_lo = lo.saturating_sub(4);
        let pre_elem = (dl.is_array && (1..=4).contains(&dl.elem_size) && lo >= dl.elem_size)
            .then(|| lo - dl.elem_size);
        for &off in &sf_offs {
            if off >= pre_lo
                && off < lo
                && pre_elem != Some(off)
                && !cand_ranges.iter().any(|&(s, e)| off >= s && off < e)
            {
                return false;
            }
            if off >= lo && off < hi {
                let mut dummy_ref = BTreeSet::new();
                if resolve_dwarf_addr(off, core::slice::from_ref(dl), store, None, &mut dummy_ref)
                    .is_none()
                {
                    return false;
                }
            }
        }
        true
    });
    if cands.is_empty() {
        return;
    }

    let mut referenced: BTreeSet<usize> = BTreeSet::new();
    let ranges: Vec<crate::display_slots::DwarfRange> = cands
        .iter()
        .enumerate()
        .map(|(idx, c)| crate::display_slots::DwarfRange {
            idx,
            lo: c.frame_base,
            hi: c.frame_base + c.size,
            is_array: c.is_array,
            elem_size: c.elem_size,
            name: c.name.clone(),
            ast_ty: c.ast_ty.clone(),
        })
        .collect();
    let bad_alias =
        crate::display_slots::check_and_rewrite_sf_aliases(func, &ranges, &mut referenced);
    if !bad_alias.is_empty() {
        let mut remap: BTreeMap<usize, usize> = BTreeMap::new();
        let mut kept = Vec::with_capacity(cands.len());
        for (old_i, c) in cands.into_iter().enumerate() {
            if !bad_alias.contains(&old_i) {
                remap.insert(old_i, kept.len());
                kept.push(c);
            }
        }
        cands = kept;
        referenced = referenced
            .into_iter()
            .filter_map(|old_i| remap.get(&old_i).copied())
            .collect();
        if cands.is_empty() {
            return;
        }
    }
    rewrite_dwarf_stmts(&mut func.body, &cands, store, &mut referenced, 0);
    if referenced.is_empty() {
        return;
    }
    let kept_ranges: Vec<crate::display_slots::DwarfRange> = cands
        .iter()
        .enumerate()
        .map(|(idx, c)| crate::display_slots::DwarfRange {
            idx,
            lo: c.frame_base,
            hi: c.frame_base + c.size,
            is_array: c.is_array,
            elem_size: c.elem_size,
            name: c.name.clone(),
            ast_ty: c.ast_ty.clone(),
        })
        .collect();
    let kept_lens: Vec<u64> = cands.iter().map(|c| c.array_len).collect();
    crate::display_slots::fix_adjacent_array_end_cmps(func, &kept_ranges, &kept_lens);
    let mut still_used = BTreeSet::new();
    crate::ast_cleanup::collect_used_vars_stmts(&func.body, &mut still_used, 0);
    if !still_used.contains("stack_frame") {
        func.locals.retain(|v| v.name != "stack_frame");
    }
    let mut added: Vec<AstVar> = referenced
        .into_iter()
        .map(|i| {
            let c = &cands[i];
            AstVar {
                name: c.name.clone(),
                ty: c.ast_ty.clone(),
                type_id: Some(c.type_id),
                stack_offset: None,
            }
        })
        .collect();
    added.extend(core::mem::take(&mut func.locals));
    func.locals = added;
}

fn match_stack_frame_off(expr: &AstExpr) -> Option<u64> {
    let AstExprKind::Binary {
        op: crate::ast::AstBinaryOp::Add,
        lhs,
        rhs,
    } = &expr.kind
    else {
        return None;
    };
    let is_sf = |e: &AstExpr| matches!(&e.kind, AstExprKind::Var(n) if n == "stack_frame");
    if is_sf(lhs)
        && let AstExprKind::IntLit(v) = rhs.kind
    {
        u64::try_from(v).ok() // HYGIENE: out-of-range offset stays untouched
    } else if is_sf(rhs)
        && let AstExprKind::IntLit(v) = lhs.kind
    {
        u64::try_from(v).ok() // HYGIENE: out-of-range offset stays untouched
    } else {
        None
    }
}

fn resolve_dwarf_addr(
    off: u64,
    cands: &[PromotedLocal],
    store: &gndli_core::TypeStore,
    origin: Option<Address>,
    referenced: &mut BTreeSet<usize>,
) -> Option<AstExpr> {
    if let Some((idx, dl)) = cands.iter().enumerate().find(|(_, c)| {
        c.is_array
            && (1..=4).contains(&c.elem_size)
            && c.frame_base >= c.elem_size
            && off == c.frame_base - c.elem_size
    }) && !cands
        .iter()
        .any(|c| off >= c.frame_base && off < c.frame_base + c.size)
    {
        referenced.insert(idx);
        let info = crate::display_slots::ArrayDwarfInfo {
            name: &dl.name,
            ast_ty: &dl.ast_ty,
            elem_size: dl.elem_size,
            elem_ty: &dl.elem_ty,
            array_len: dl.array_len,
        };
        return Some(crate::display_slots::resolve_dwarf_pre_elem(&info, origin));
    }
    // Prefer strict interior containment over one-past-the-end of a preceding adjacent array so
    // adjacent stack locals (e.g. `inner[32]` followed by `kblock[64]`, `ipad[64]`, `opad[64]`,
    // `ctx`) resolve to the actual target object rather than `&inner[32]` / `&opad[64]`.
    let (idx, dl) = cands
        .iter()
        .enumerate()
        .find(|(_, c)| off >= c.frame_base && off < c.frame_base + c.size)
        .or_else(|| {
            cands
                .iter()
                .enumerate()
                .find(|(_, c)| c.is_array && off == c.frame_base + c.size)
        })?;
    let rel = off - dl.frame_base;
    let var_e = AstExpr::var(dl.name.clone(), dl.ast_ty.clone(), origin);
    if rel == 0 {
        referenced.insert(idx);
        return if dl.is_array {
            Some(var_e)
        } else {
            Some(AstExpr::new(
                AstExprKind::Unary {
                    op: AstUnaryOp::AddrOf,
                    arg: Box::new(var_e),
                },
                AstType::ptr(dl.ast_ty.clone()),
                origin,
            ))
        };
    }
    if dl.is_array && dl.elem_size > 0 && rel.is_multiple_of(dl.elem_size) {
        let k = rel / dl.elem_size;
        if k <= dl.array_len {
            referenced.insert(idx);
            let elem = AstExpr::new(
                AstExprKind::Index {
                    base: Box::new(var_e),
                    index: Box::new(AstExpr::int_lit(u128::from(k), 64, false, origin)),
                },
                dl.elem_ty.clone(),
                origin,
            );
            return Some(AstExpr::new(
                AstExprKind::Unary {
                    op: AstUnaryOp::AddrOf,
                    arg: Box::new(elem),
                },
                AstType::ptr(dl.elem_ty.clone()),
                origin,
            ));
        }
    }
    if dl.is_array && dl.elem_size > 0 && !rel.is_multiple_of(dl.elem_size) {
        let info = crate::display_slots::ArrayDwarfInfo {
            name: &dl.name,
            ast_ty: &dl.ast_ty,
            elem_size: dl.elem_size,
            elem_ty: &dl.elem_ty,
            array_len: dl.array_len,
        };
        if let Some(r) =
            crate::display_slots::resolve_dwarf_array_interior(&info, rel, store, origin)
        {
            referenced.insert(idx);
            return Some(r);
        }
    }
    if !dl.is_array
        && let Some(TypeDef::Struct { fields, .. }) = store.get(dl.type_id)
    {
        if let Some(f) = fields
            .iter()
            .find(|f| f.offset == rel && !f.name.is_empty())
        {
            referenced.insert(idx);
            let fty = crate::export_types::type_id_to_ast(store, f.ty);
            let mem = AstExpr::new(
                AstExprKind::Member {
                    base: Box::new(var_e),
                    field: sanitize_c_ident(&f.name, "field"),
                    is_arrow: false,
                },
                fty.clone(),
                origin,
            );
            return Some(AstExpr::new(
                AstExprKind::Unary {
                    op: AstUnaryOp::AddrOf,
                    arg: Box::new(mem),
                },
                AstType::ptr(fty),
                origin,
            ));
        }
        // Also resolve nested array field elements (e.g. `t.samples[1]`) inside a struct local.
        for f in fields {
            if f.offset > rel || f.name.is_empty() {
                continue;
            }
            let Ok(Some(fsz)) = store.size_of(f.ty) else {
                continue;
            };
            if rel >= f.offset.saturating_add(fsz) {
                continue;
            }
            let fr = store.resolve_typedefs(f.ty).unwrap_or(f.ty);
            if let Some(TypeDef::Array { elem, len }) = store.get(fr)
                && let Ok(Some(esz)) = store.size_of(*elem)
                && esz > 0
                && (rel - f.offset).is_multiple_of(esz)
            {
                let k = (rel - f.offset) / esz;
                if k < *len {
                    referenced.insert(idx);
                    let aty = crate::export_types::type_id_to_ast(store, fr);
                    let ety = crate::export_types::type_id_to_ast(store, *elem);
                    let mem = AstExpr::new(
                        AstExprKind::Member {
                            base: Box::new(var_e),
                            field: sanitize_c_ident(&f.name, "field"),
                            is_arrow: false,
                        },
                        aty,
                        origin,
                    );
                    let ix = AstExpr::new(
                        AstExprKind::Index {
                            base: Box::new(mem),
                            index: Box::new(AstExpr::int_lit(u128::from(k), 64, false, origin)),
                        },
                        ety.clone(),
                        origin,
                    );
                    return Some(AstExpr::new(
                        AstExprKind::Unary {
                            op: AstUnaryOp::AddrOf,
                            arg: Box::new(ix),
                        },
                        AstType::ptr(ety),
                        origin,
                    ));
                }
            }
        }
    }
    None
}

fn rewrite_dwarf_stmts(
    stmts: &mut [AstStmt],
    cands: &[PromotedLocal],
    store: &gndli_core::TypeStore,
    referenced: &mut BTreeSet<usize>,
    depth: usize,
) {
    if depth > 256 {
        return;
    }
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                rewrite_dwarf_expr(e, cands, store, referenced, 0);
            }
            AstStmtKind::Assign { lhs, rhs } => {
                rewrite_dwarf_expr(lhs, cands, store, referenced, 0);
                rewrite_dwarf_expr(rhs, cands, store, referenced, 0);
            }
            AstStmtKind::VarDecl { init: Some(e), .. } => {
                rewrite_dwarf_expr(e, cands, store, referenced, 0);
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                rewrite_dwarf_expr(cond, cands, store, referenced, 0);
                rewrite_dwarf_stmts(then_body, cands, store, referenced, depth + 1);
                if let Some(eb) = else_body {
                    rewrite_dwarf_stmts(eb, cands, store, referenced, depth + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                rewrite_dwarf_expr(cond, cands, store, referenced, 0);
                rewrite_dwarf_stmts(body, cands, store, referenced, depth + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    rewrite_dwarf_stmts(
                        core::slice::from_mut(i),
                        cands,
                        store,
                        referenced,
                        depth + 1,
                    );
                }
                if let Some(c) = cond {
                    rewrite_dwarf_expr(c, cands, store, referenced, 0);
                }
                if let Some(st) = step {
                    rewrite_dwarf_stmts(
                        core::slice::from_mut(st),
                        cands,
                        store,
                        referenced,
                        depth + 1,
                    );
                }
                rewrite_dwarf_stmts(body, cands, store, referenced, depth + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                rewrite_dwarf_expr(selector, cands, store, referenced, 0);
                for a in arms {
                    rewrite_dwarf_stmts(&mut a.body, cands, store, referenced, depth + 1);
                }
                if let Some(d) = default {
                    rewrite_dwarf_stmts(d, cands, store, referenced, depth + 1);
                }
            }
            AstStmtKind::Block(b) => rewrite_dwarf_stmts(b, cands, store, referenced, depth + 1),
            _ => {}
        }
    }
}

fn rewrite_dwarf_expr(
    expr: &mut AstExpr,
    cands: &[PromotedLocal],
    store: &gndli_core::TypeStore,
    referenced: &mut BTreeSet<usize>,
    depth: usize,
) {
    if depth > 256 {
        return;
    }
    let origin = expr.origin_addr;
    if let Some(off) = match_stack_frame_off(expr)
        && let Some(repl) = resolve_dwarf_addr(off, cands, store, origin, referenced)
    {
        *expr = repl;
        return;
    }
    match &mut expr.kind {
        AstExprKind::Cast {
            target,
            expr: inner,
        } => {
            rewrite_dwarf_expr(inner, cands, store, referenced, depth + 1);
            // Drop redundant cast `((T *)pool)` -> `pool` when `pool` is already `[T; N]`, or
            // `((T *)&x)` -> `&x` when `&x` already has type `T *`.
            let drop_cast = match (target, &inner.ty) {
                (AstType::Ptr { pointee: tp, .. }, AstType::Array { elem, .. }) => tp == elem,
                (t, it) if t.is_ptr() && t == it => true,
                _ => false,
            };
            if drop_cast {
                *expr = inner.as_ref().clone();
            }
        }
        AstExprKind::Unary { op, arg } => {
            rewrite_dwarf_expr(arg, cands, store, referenced, depth + 1);
            // Collapse `*&x` -> `x` when types agree (or are same-width integers on display AST).
            if *op == AstUnaryOp::Deref
                && let AstExprKind::Unary {
                    op: AstUnaryOp::AddrOf,
                    arg: inner,
                } = &arg.kind
                && (inner.ty == expr.ty
                    || matches!(
                        (&inner.ty, &expr.ty),
                        (AstType::Int { bits: a, .. }, AstType::Int { bits: b, .. }) if a == b
                    ))
            {
                *expr = inner.as_ref().clone();
            }
        }
        AstExprKind::Member {
            base,
            field,
            is_arrow,
        } => {
            rewrite_dwarf_expr(base, cands, store, referenced, depth + 1);
            if *is_arrow
                && let AstExprKind::Unary {
                    op: AstUnaryOp::AddrOf,
                    arg: inner,
                } = &base.kind
                && !inner.ty.is_ptr()
            {
                *expr = AstExpr::new(
                    AstExprKind::Member {
                        base: inner.clone(),
                        field: field.clone(),
                        is_arrow: false,
                    },
                    expr.ty.clone(),
                    origin,
                );
            }
        }
        AstExprKind::Binary { lhs, rhs, .. } => {
            rewrite_dwarf_expr(lhs, cands, store, referenced, depth + 1);
            rewrite_dwarf_expr(rhs, cands, store, referenced, depth + 1);
        }
        AstExprKind::Index { base, index } => {
            rewrite_dwarf_expr(base, cands, store, referenced, depth + 1);
            rewrite_dwarf_expr(index, cands, store, referenced, depth + 1);
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            rewrite_dwarf_expr(cond, cands, store, referenced, depth + 1);
            rewrite_dwarf_expr(then_expr, cands, store, referenced, depth + 1);
            rewrite_dwarf_expr(else_expr, cands, store, referenced, depth + 1);
        }
        AstExprKind::Call { callee, args, .. } => {
            rewrite_dwarf_expr(callee, cands, store, referenced, depth + 1);
            for a in args {
                rewrite_dwarf_expr(a, cands, store, referenced, depth + 1);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use gndli_core::{
        Annotation, ArchId, Confidence, DEFAULT_RAM_SPACE, Endianness, ProgramDb, Provenance,
        ProvenanceKind,
    };

    use super::*;

    const ENTRY: u64 = 0x1000;
    const I32: AstType = AstType::Int {
        bits: 32,
        signed: true,
    };

    fn var(name: &str) -> AstVar {
        AstVar {
            name: name.to_string(),
            ty: I32,
            type_id: None,
            stack_offset: None,
        }
    }

    fn vref(name: &str) -> AstExpr {
        AstExpr::var(name.to_string(), I32, None)
    }

    fn view_with(renames: &[(&str, &str)]) -> ProgramView {
        let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
        let mut tx = db.begin();
        for (old, new_name) in renames {
            tx.put_annotation(Annotation {
                addr: Address::new(DEFAULT_RAM_SPACE, ENTRY),
                key: format!("{VAR_RENAME_KEY_PREFIX}{old}"),
                text: (*new_name).to_string(),
                provenance: Provenance {
                    kind: ProvenanceKind::User,
                    confidence: Confidence(10_000),
                    revision: 0,
                    source_note: "test".to_string(),
                },
            })
            .expect("annotation");
        }
        let _rev = tx.commit().expect("commit");
        db.view()
    }

    fn func() -> AstFunc {
        let body = vec![
            AstStmt::new(
                AstStmtKind::VarDecl {
                    var: var("v3"),
                    init: Some(vref("param_1")),
                },
                None,
            ),
            AstStmt::new(
                AstStmtKind::Assign {
                    lhs: vref("v1"),
                    rhs: AstExpr::new(
                        AstExprKind::Binary {
                            op: crate::ast::AstBinaryOp::Add,
                            lhs: Box::new(vref("v2")),
                            rhs: Box::new(vref("v3")),
                        },
                        I32,
                        None,
                    ),
                },
                None,
            ),
            AstStmt::new(AstStmtKind::Return(Some(vref("v1"))), None),
        ];
        AstFunc {
            name: "f".to_string(),
            original_name: "f".to_string(),
            entry: Address::new(DEFAULT_RAM_SPACE, ENTRY),
            ret_ty: I32,
            ret_type_id: None,
            params: vec![var("param_1")],
            variadic: false,
            locals: vec![var("v1"), var("v2")],
            body,
            lifted_op_count: 1,
            calling_conv: None,
            arity_mismatch_count: 0,
        }
    }

    fn all_names(f: &AstFunc) -> BTreeSet<String> {
        let mut out: BTreeSet<String> = f
            .params
            .iter()
            .chain(f.locals.iter())
            .map(|v| v.name.clone())
            .collect();
        crate::ast_cleanup::collect_used_vars_stmts(&f.body, &mut out, 0);
        out
    }

    #[test]
    fn var_rename_annotations_rename_params_locals_decls_and_refs() {
        let view = view_with(&[("param_1", "len"), ("v1", "count"), ("v3", "tmp value")]);
        let mut f = func();
        apply_display_var_renames(&mut f, &view);
        assert_eq!(f.params[0].name, "len");
        assert_eq!(f.locals[0].name, "count");
        let names = all_names(&f);
        for gone in ["param_1", "v1", "v3"] {
            assert!(!names.contains(gone), "{gone} still present: {names:?}");
        }
        for want in ["len", "count", "tmp_value", "v2"] {
            assert!(names.contains(want), "{want} missing: {names:?}");
        }
        let (c, _map) = crate::print_c::emit_c_func(&f, &crate::print_c::PrintCConfig::default());
        assert!(c.contains("count = v2 + tmp_value"), "{c}");
    }

    #[test]
    fn var_rename_skips_collisions_and_supports_swaps() {
        // `v1 -> v2` collides with an unrenamed `v2`; `v1 <-> param_1` swap is fine.
        let view = view_with(&[("v1", "v2")]);
        let mut f = func();
        apply_display_var_renames(&mut f, &view);
        assert_eq!(f.locals[0].name, "v1");

        let view = view_with(&[("v1", "param_1"), ("param_1", "v1")]);
        let mut f = func();
        apply_display_var_renames(&mut f, &view);
        assert_eq!(f.params[0].name, "v1");
        assert_eq!(f.locals[0].name, "param_1");

        // Two renames onto the same target are both dropped; unknown old names are ignored.
        let view = view_with(&[("v1", "x"), ("v2", "x"), ("nope", "y")]);
        let mut f = func();
        apply_display_var_renames(&mut f, &view);
        assert_eq!(all_names(&f), all_names(&func()));
    }
}
