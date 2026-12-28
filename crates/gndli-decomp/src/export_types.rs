//! Topological C11 type emission and `TypeStore` -> `AstType` conversion.

use core::fmt::Write as _;
use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{ProgramView, TypeDef, TypeId, TypeStore};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, MAX_AST_DEPTH,
    sanitize_c_ident,
};
use crate::error::DecompError;
use crate::print_c::format_c_type;

/// Emit all named structs, unions, enums, and typedefs in `store` in topological order
/// (breaking pointer cycles via forward declarations).
pub fn emit_types_topo(store: &TypeStore) -> Result<String, DecompError> {
    let mut tag_names: BTreeMap<TypeId, (&'static str, String)> = BTreeMap::new();
    let mut used_tags: BTreeSet<String> = BTreeSet::new();

    for (id, def) in store.iter() {
        let (kind, raw) = match def {
            TypeDef::Struct { name, .. } => ("struct", name.as_str()),
            TypeDef::Union { name, .. } => ("union", name.as_str()),
            TypeDef::Enum { name, .. } => ("enum", name.as_str()),
            TypeDef::Opaque { name } => ("struct", name.as_str()),
            _ => continue,
        };
        let fallback = format!("gndli_{kind}_{}", id.0);
        let mut clean = if raw.is_empty() {
            fallback
        } else {
            sanitize_c_ident(raw, &fallback)
        };
        if !used_tags.insert(format!("{kind}:{clean}")) {
            clean = format!("{clean}_{}", id.0);
            used_tags.insert(format!("{kind}:{clean}"));
        }
        tag_names.insert(id, (kind, clean));
    }

    let mut out = String::new();
    // 1. Forward declarations for all struct/union/opaque tags (breaks pointer cycles cleanly).
    for (kind, name) in tag_names.values() {
        if *kind == "struct" || *kind == "union" {
            let _ok = writeln!(out, "{kind} {name};");
        }
    }
    if !out.is_empty() {
        out.push('\n');
    }

    // 2. Kahn's topological sort over by-value dependencies.
    let mut ids: Vec<TypeId> = store.iter().map(|(id, _)| id).collect();
    ids.sort();
    let id_set: BTreeSet<TypeId> = ids.iter().copied().collect();
    let mut indeg: BTreeMap<TypeId, usize> = ids.iter().map(|&id| (id, 0)).collect();
    let mut dependents: BTreeMap<TypeId, BTreeSet<TypeId>> = BTreeMap::new();

    for &id in &ids {
        let Some(def) = store.get(id) else {
            continue;
        };
        let mut deps = BTreeSet::new();
        collect_value_deps(def, &mut deps);
        for dep in deps {
            if dep != id && id_set.contains(&dep) && dependents.entry(dep).or_default().insert(id) {
                *indeg.entry(id).or_insert(0) += 1;
            }
        }
    }

    let mut ready: BTreeSet<TypeId> = indeg
        .iter()
        .filter_map(|(&id, &d)| if d == 0 { Some(id) } else { None })
        .collect();
    let mut order = Vec::with_capacity(ids.len());
    while let Some(id) = ready.pop_first() {
        order.push(id);
        if let Some(children) = dependents.get(&id) {
            for &child in children {
                if let Some(d) = indeg.get_mut(&child) {
                    *d = d.saturating_sub(1);
                    if *d == 0 {
                        ready.insert(child);
                    }
                }
            }
        }
    }
    if order.len() != ids.len() {
        return Err(DecompError::Export(
            "by-value type dependency cycle detected while exporting C11 types".to_string(),
        ));
    }

    // 3. Emit complete definitions in topological order.
    let mut used_typedefs = BTreeSet::new();
    for id in order {
        let Some(def) = store.get(id) else {
            continue;
        };
        match def {
            TypeDef::Struct { fields, .. } => {
                let (_, name) = &tag_names[&id];
                let _ok = writeln!(out, "struct {name} {{");
                if fields.is_empty() {
                    out.push_str("    uint8_t _empty;\n");
                } else {
                    let mut used_fields = BTreeSet::new();
                    for (idx, field) in fields.iter().enumerate() {
                        let base = if field.name.is_empty() {
                            format!("field_{:x}", field.offset)
                        } else {
                            sanitize_c_ident(&field.name, &format!("field_{idx}"))
                        };
                        let mut fname = base.clone();
                        let mut suffix = 2u32;
                        while !used_fields.insert(fname.clone()) {
                            fname = format!("{base}_{suffix}");
                            suffix += 1;
                        }
                        let fdecl = format_store_decl(store, &tag_names, field.ty, &fname, 0);
                        let _ok = writeln!(out, "    {fdecl};");
                    }
                }
                out.push_str("};\n");
            }
            TypeDef::Union { fields, .. } => {
                let (_, name) = &tag_names[&id];
                let _ok = writeln!(out, "union {name} {{");
                if fields.is_empty() {
                    out.push_str("    uint8_t _empty;\n");
                } else {
                    let mut used_fields = BTreeSet::new();
                    for (idx, field) in fields.iter().enumerate() {
                        let base = if field.name.is_empty() {
                            format!("member_{idx}")
                        } else {
                            sanitize_c_ident(&field.name, &format!("member_{idx}"))
                        };
                        let mut fname = base.clone();
                        let mut suffix = 2u32;
                        while !used_fields.insert(fname.clone()) {
                            fname = format!("{base}_{suffix}");
                            suffix += 1;
                        }
                        let fdecl = format_store_decl(store, &tag_names, field.ty, &fname, 0);
                        let _ok = writeln!(out, "    {fdecl};");
                    }
                }
                out.push_str("};\n");
            }
            TypeDef::Enum { variants, .. } => {
                let (_, name) = &tag_names[&id];
                let _ok = writeln!(out, "enum {name} {{");
                if variants.is_empty() {
                    let _ok = writeln!(out, "    {name}_EMPTY = 0");
                } else {
                    for (idx, (vname, val)) in variants.iter().enumerate() {
                        let clean = sanitize_c_ident(vname, &format!("{name}_{idx}"));
                        let comma = if idx + 1 < variants.len() { "," } else { "" };
                        let _ok = writeln!(out, "    {clean} = {val}{comma}");
                    }
                }
                out.push_str("};\n");
            }
            TypeDef::Typedef { name, target } => {
                let clean = sanitize_c_ident(name, &format!("gndli_td_{}", id.0));
                if is_builtin_stdint_typedef(&clean) || !used_typedefs.insert(clean.clone()) {
                    continue;
                }
                let tdecl = format_store_decl(store, &tag_names, *target, &clean, 0);
                let _ok = writeln!(out, "typedef {tdecl};");
            }
            _ => {}
        }
    }

    Ok(out)
}

fn is_builtin_stdint_typedef(name: &str) -> bool {
    matches!(
        name,
        "int8_t"
            | "uint8_t"
            | "int16_t"
            | "uint16_t"
            | "int32_t"
            | "uint32_t"
            | "int64_t"
            | "uint64_t"
            | "intptr_t"
            | "uintptr_t"
            | "size_t"
            | "ptrdiff_t"
            | "bool"
    )
}

fn collect_value_deps(def: &TypeDef, out: &mut BTreeSet<TypeId>) {
    match def {
        TypeDef::Array { elem, .. } => {
            out.insert(*elem);
        }
        TypeDef::Struct { fields, .. } | TypeDef::Union { fields, .. } => {
            for f in fields {
                out.insert(f.ty);
            }
        }
        TypeDef::Typedef { target, .. } => {
            out.insert(*target);
        }
        _ => {}
    }
}

fn format_store_decl(
    store: &TypeStore,
    tag_names: &BTreeMap<TypeId, (&'static str, String)>,
    id: TypeId,
    name: &str,
    depth: usize,
) -> String {
    if depth > 64 {
        return format!("void *{name}");
    }
    match store.get(id) {
        Some(TypeDef::Array { elem, len }) => {
            let safe_len = (*len).max(1);
            let inner = format!("{name}[{safe_len}]");
            format_store_decl(store, tag_names, *elem, &inner, depth + 1)
        }
        _ => {
            let ty = format_store_type(store, tag_names, id, depth);
            if ty.ends_with('*') {
                format!("{ty}{name}")
            } else {
                format!("{ty} {name}")
            }
        }
    }
}

/// Convert a [`TypeStore`] [`TypeId`] into a C11 type spelling (used by both `export` and `ast`).
#[must_use]
pub fn format_store_type(
    store: &TypeStore,
    tag_names: &BTreeMap<TypeId, (&'static str, String)>,
    id: TypeId,
    depth: usize,
) -> String {
    if depth > 64 {
        return "void *".to_string();
    }
    match store.get(id) {
        None | Some(TypeDef::Void) => "void".to_string(),
        Some(TypeDef::Bool) => "bool".to_string(),
        Some(TypeDef::Int { bits, signed }) => format_c_type(&AstType::Int {
            bits: (*bits).min(u32::from(u16::MAX)) as u16,
            signed: *signed,
        }),
        Some(TypeDef::Float { bits }) => format_c_type(&AstType::Float {
            bits: (*bits).min(u32::from(u16::MAX)) as u16,
        }),
        Some(TypeDef::Pointer { pointee, .. }) => {
            let inner = format_store_type(store, tag_names, *pointee, depth + 1);
            if inner.ends_with('*') {
                format!("{inner}*")
            } else {
                format!("{inner} *")
            }
        }
        Some(TypeDef::Array { elem, .. }) => {
            format!(
                "{} *",
                format_store_type(store, tag_names, *elem, depth + 1)
            )
        }
        Some(
            TypeDef::Struct { .. }
            | TypeDef::Union { .. }
            | TypeDef::Enum { .. }
            | TypeDef::Opaque { .. },
        ) => {
            if let Some((kind, name)) = tag_names.get(&id) {
                format!("{kind} {name}")
            } else {
                "uint8_t".to_string()
            }
        }
        Some(TypeDef::FuncProto { .. }) => "void *".to_string(),
        Some(TypeDef::Typedef { name, .. }) => {
            sanitize_c_ident(name, &format!("gndli_td_{}", id.0))
        }
    }
}

/// Look up the first non-empty `Typedef` alias naming an anonymous `Struct`/`Union`/`Enum` `id`
/// (recovering names like `Foo`, `Bar`, `State` instead of synthetic anonymous struct names).
pub(crate) fn typedef_alias_for_anon(store: &TypeStore, id: TypeId) -> Option<String> {
    let mut best: Option<String> = None;
    for (_, def) in store.iter() {
        if let TypeDef::Typedef { name, target } = def
            && !name.is_empty()
            && !name.starts_with('_')
            && *target == id
        {
            let clean = sanitize_c_ident(name, "");
            if !clean.is_empty() && best.as_ref().is_none_or(|b| &clean < b) {
                best = Some(clean);
            }
        }
    }
    best
}

/// Convert a `ProgramDb` [`TypeId`] to an [`AstType`] (resolving typedefs iteratively, while
/// preserving typedef names for anonymous structs/unions/enums).
#[must_use]
pub fn type_id_to_ast(store: &TypeStore, id: TypeId) -> AstType {
    let resolved = match store.resolve_typedefs(id) {
        Ok(r) => r,
        Err(_err) => id,
    };
    type_id_to_ast_inner(store, resolved, 0)
}

fn type_id_to_ast_inner(store: &TypeStore, id: TypeId, depth: usize) -> AstType {
    if depth > 32 {
        return AstType::ptr(AstType::Void);
    }
    match store.get(id) {
        None | Some(TypeDef::Void) => AstType::Void,
        Some(TypeDef::Bool) => AstType::Bool,
        Some(TypeDef::Int { bits, signed }) => AstType::Int {
            bits: (*bits).min(u32::from(u16::MAX)) as u16,
            signed: *signed,
        },
        Some(TypeDef::Float { bits }) => AstType::Float {
            bits: (*bits).min(u32::from(u16::MAX)) as u16,
        },
        Some(TypeDef::Pointer { pointee, .. }) => {
            AstType::ptr(type_id_to_ast_inner(store, *pointee, depth + 1))
        }
        Some(TypeDef::Array { elem, len }) => AstType::Array {
            elem: Box::new(type_id_to_ast_inner(store, *elem, depth + 1)),
            len: *len,
        },
        Some(TypeDef::Struct { name, .. } | TypeDef::Opaque { name }) => {
            if name.is_empty()
                && let Some(alias) = typedef_alias_for_anon(store, id)
            {
                return AstType::Named {
                    kind: String::new(),
                    name: alias,
                    type_id: Some(id),
                };
            }
            AstType::Named {
                kind: "struct".to_string(),
                name: if name.is_empty() {
                    format!("gndli_struct_{}", id.0)
                } else {
                    sanitize_c_ident(name, &format!("gndli_struct_{}", id.0))
                },
                type_id: Some(id),
            }
        }
        Some(TypeDef::Union { name, .. }) => {
            if name.is_empty()
                && let Some(alias) = typedef_alias_for_anon(store, id)
            {
                return AstType::Named {
                    kind: String::new(),
                    name: alias,
                    type_id: Some(id),
                };
            }
            AstType::Named {
                kind: "union".to_string(),
                name: if name.is_empty() {
                    format!("gndli_union_{}", id.0)
                } else {
                    sanitize_c_ident(name, &format!("gndli_union_{}", id.0))
                },
                type_id: Some(id),
            }
        }
        Some(TypeDef::Enum { name, .. }) => AstType::Named {
            kind: "enum".to_string(),
            name: if name.is_empty() {
                format!("gndli_enum_{}", id.0)
            } else {
                sanitize_c_ident(name, &format!("gndli_enum_{}", id.0))
            },
            type_id: Some(id),
        },
        Some(TypeDef::FuncProto { .. }) => AstType::ptr(AstType::Void),
        Some(TypeDef::Typedef { target, .. }) => type_id_to_ast_inner(store, *target, depth + 1),
    }
}

/// Replace integer literals compared against `enum`-typed expressions (`==` / `!=`) with their
/// unambiguous `ProgramView` enumerator constant name (e.g. `TOK_INT`).
pub(crate) fn substitute_enum_constants(func: &mut AstFunc, view: &ProgramView) {
    let store = view.types();
    let mut variant_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut enum_maps: BTreeMap<TypeId, BTreeMap<i128, String>> = BTreeMap::new();
    for (tid, def) in store.iter() {
        let TypeDef::Enum { variants, .. } = def else {
            continue;
        };
        if variants.len() < 2 {
            continue;
        }
        let mut map = BTreeMap::new();
        for (vname, val) in variants {
            if vname.is_empty() {
                continue;
            }
            let clean = sanitize_c_ident(vname, "");
            if clean.is_empty() {
                continue;
            }
            *variant_counts.entry(clean.clone()).or_insert(0) += 1;
            map.entry(*val).or_insert(clean);
        }
        if !map.is_empty() {
            enum_maps.insert(tid, map);
        }
    }
    if enum_maps.is_empty() {
        return;
    }
    let mut shadowed: BTreeSet<String> = func
        .params
        .iter()
        .chain(func.locals.iter())
        .map(|v| v.name.clone())
        .collect();
    shadowed.insert(func.name.clone());
    // Record offset-0 enum fields of every struct so `fn((Tok *)p, ...); tag = *p;` resolves `tag`.
    let mut struct_f0_enum: BTreeMap<TypeId, TypeId> = BTreeMap::new();
    for (tid, def) in store.iter() {
        if let TypeDef::Struct { fields, .. } = def
            && let Some(f0) = fields.iter().find(|f| f.offset == 0)
        {
            let fr = store.resolve_typedefs(f0.ty).unwrap_or(f0.ty);
            if enum_maps.contains_key(&fr) {
                struct_f0_enum.insert(tid, fr);
            }
        }
    }
    let mut var_enums: BTreeMap<String, TypeId> = BTreeMap::new();
    let mut ptr_f0_enums: BTreeMap<String, TypeId> = BTreeMap::new();
    subst_enum_stmts(
        &mut func.body,
        &enum_maps,
        &struct_f0_enum,
        &variant_counts,
        &shadowed,
        &mut var_enums,
        &mut ptr_f0_enums,
        0,
    );
}

fn enum_tid_of(
    expr: &AstExpr,
    var_enums: &BTreeMap<String, TypeId>,
    ptr_f0_enums: &BTreeMap<String, TypeId>,
) -> Option<TypeId> {
    if let AstType::Named {
        kind,
        type_id: Some(tid),
        ..
    } = &expr.ty
        && kind == "enum"
    {
        return Some(*tid);
    }
    if let AstExprKind::Var(n) = &expr.kind
        && let Some(&tid) = var_enums.get(n)
    {
        return Some(tid);
    }
    if let AstExprKind::Unary {
        op: crate::ast::AstUnaryOp::Deref,
        arg,
    } = &expr.kind
        && let AstExprKind::Var(n) = &arg.kind
        && let Some(&tid) = ptr_f0_enums.get(n)
    {
        return Some(tid);
    }
    if let AstExprKind::Cast { expr: inner, .. } = &expr.kind {
        return enum_tid_of(inner, var_enums, ptr_f0_enums);
    }
    expr.type_id
}

#[allow(clippy::too_many_arguments)] // HYGIENE: internal AST walker threading enum lookup maps
fn subst_enum_stmts(
    stmts: &mut [AstStmt],
    maps: &BTreeMap<TypeId, BTreeMap<i128, String>>,
    struct_f0_enum: &BTreeMap<TypeId, TypeId>,
    counts: &BTreeMap<String, usize>,
    shadowed: &BTreeSet<String>,
    var_enums: &mut BTreeMap<String, TypeId>,
    ptr_f0_enums: &mut BTreeMap<String, TypeId>,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                record_call_struct_arg_enums(e, struct_f0_enum, ptr_f0_enums);
                subst_enum_expr(e, maps, counts, shadowed, var_enums, ptr_f0_enums, 0);
            }
            AstStmtKind::Assign { lhs, rhs } => {
                record_call_struct_arg_enums(rhs, struct_f0_enum, ptr_f0_enums);
                subst_enum_expr(lhs, maps, counts, shadowed, var_enums, ptr_f0_enums, 0);
                subst_enum_expr(rhs, maps, counts, shadowed, var_enums, ptr_f0_enums, 0);
                if let AstExprKind::Var(n) = &lhs.kind
                    && let Some(et) = enum_tid_of(rhs, var_enums, ptr_f0_enums)
                    && maps.contains_key(&et)
                {
                    var_enums.insert(n.clone(), et);
                }
                try_replace_lit_with_enum(
                    lhs,
                    rhs,
                    maps,
                    counts,
                    shadowed,
                    var_enums,
                    ptr_f0_enums,
                );
            }
            AstStmtKind::VarDecl { var, init: Some(e) } => {
                record_call_struct_arg_enums(e, struct_f0_enum, ptr_f0_enums);
                subst_enum_expr(e, maps, counts, shadowed, var_enums, ptr_f0_enums, 0);
                if let Some(et) = enum_tid_of(e, var_enums, ptr_f0_enums)
                    && maps.contains_key(&et)
                {
                    var_enums.insert(var.name.clone(), et);
                }
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                subst_enum_expr(cond, maps, counts, shadowed, var_enums, ptr_f0_enums, 0);
                subst_enum_stmts(
                    then_body,
                    maps,
                    struct_f0_enum,
                    counts,
                    shadowed,
                    var_enums,
                    ptr_f0_enums,
                    depth + 1,
                );
                if let Some(eb) = else_body {
                    subst_enum_stmts(
                        eb,
                        maps,
                        struct_f0_enum,
                        counts,
                        shadowed,
                        var_enums,
                        ptr_f0_enums,
                        depth + 1,
                    );
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                subst_enum_expr(cond, maps, counts, shadowed, var_enums, ptr_f0_enums, 0);
                subst_enum_stmts(
                    body,
                    maps,
                    struct_f0_enum,
                    counts,
                    shadowed,
                    var_enums,
                    ptr_f0_enums,
                    depth + 1,
                );
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    subst_enum_stmts(
                        core::slice::from_mut(i),
                        maps,
                        struct_f0_enum,
                        counts,
                        shadowed,
                        var_enums,
                        ptr_f0_enums,
                        depth + 1,
                    );
                }
                if let Some(c) = cond {
                    subst_enum_expr(c, maps, counts, shadowed, var_enums, ptr_f0_enums, 0);
                }
                if let Some(st) = step {
                    subst_enum_stmts(
                        core::slice::from_mut(st),
                        maps,
                        struct_f0_enum,
                        counts,
                        shadowed,
                        var_enums,
                        ptr_f0_enums,
                        depth + 1,
                    );
                }
                subst_enum_stmts(
                    body,
                    maps,
                    struct_f0_enum,
                    counts,
                    shadowed,
                    var_enums,
                    ptr_f0_enums,
                    depth + 1,
                );
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                subst_enum_expr(selector, maps, counts, shadowed, var_enums, ptr_f0_enums, 0);
                for arm in arms {
                    subst_enum_stmts(
                        &mut arm.body,
                        maps,
                        struct_f0_enum,
                        counts,
                        shadowed,
                        var_enums,
                        ptr_f0_enums,
                        depth + 1,
                    );
                }
                if let Some(d) = default {
                    subst_enum_stmts(
                        d,
                        maps,
                        struct_f0_enum,
                        counts,
                        shadowed,
                        var_enums,
                        ptr_f0_enums,
                        depth + 1,
                    );
                }
            }
            AstStmtKind::Block(inner) => {
                subst_enum_stmts(
                    inner,
                    maps,
                    struct_f0_enum,
                    counts,
                    shadowed,
                    var_enums,
                    ptr_f0_enums,
                    depth + 1,
                );
            }
            _ => {}
        }
    }
}

fn subst_enum_expr(
    expr: &mut AstExpr,
    maps: &BTreeMap<TypeId, BTreeMap<i128, String>>,
    counts: &BTreeMap<String, usize>,
    shadowed: &BTreeSet<String>,
    var_enums: &BTreeMap<String, TypeId>,
    ptr_f0_enums: &BTreeMap<String, TypeId>,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    match &mut expr.kind {
        AstExprKind::Binary { op, lhs, rhs } => {
            subst_enum_expr(
                lhs,
                maps,
                counts,
                shadowed,
                var_enums,
                ptr_f0_enums,
                depth + 1,
            );
            subst_enum_expr(
                rhs,
                maps,
                counts,
                shadowed,
                var_enums,
                ptr_f0_enums,
                depth + 1,
            );
            if matches!(op, AstBinaryOp::Eq | AstBinaryOp::Ne) {
                try_replace_lit_with_enum(
                    lhs,
                    rhs,
                    maps,
                    counts,
                    shadowed,
                    var_enums,
                    ptr_f0_enums,
                );
                try_replace_lit_with_enum(
                    rhs,
                    lhs,
                    maps,
                    counts,
                    shadowed,
                    var_enums,
                    ptr_f0_enums,
                );
            }
        }
        AstExprKind::Unary { arg, .. }
        | AstExprKind::Cast { expr: arg, .. }
        | AstExprKind::Member { base: arg, .. } => {
            subst_enum_expr(
                arg,
                maps,
                counts,
                shadowed,
                var_enums,
                ptr_f0_enums,
                depth + 1,
            );
        }
        AstExprKind::Index { base, index } => {
            subst_enum_expr(
                base,
                maps,
                counts,
                shadowed,
                var_enums,
                ptr_f0_enums,
                depth + 1,
            );
            subst_enum_expr(
                index,
                maps,
                counts,
                shadowed,
                var_enums,
                ptr_f0_enums,
                depth + 1,
            );
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            subst_enum_expr(
                cond,
                maps,
                counts,
                shadowed,
                var_enums,
                ptr_f0_enums,
                depth + 1,
            );
            subst_enum_expr(
                then_expr,
                maps,
                counts,
                shadowed,
                var_enums,
                ptr_f0_enums,
                depth + 1,
            );
            subst_enum_expr(
                else_expr,
                maps,
                counts,
                shadowed,
                var_enums,
                ptr_f0_enums,
                depth + 1,
            );
        }
        AstExprKind::Call { callee, args, .. } => {
            subst_enum_expr(
                callee,
                maps,
                counts,
                shadowed,
                var_enums,
                ptr_f0_enums,
                depth + 1,
            );
            for a in args {
                subst_enum_expr(
                    a,
                    maps,
                    counts,
                    shadowed,
                    var_enums,
                    ptr_f0_enums,
                    depth + 1,
                );
            }
        }
        _ => {}
    }
}

fn try_replace_lit_with_enum(
    peer: &AstExpr,
    lit: &mut AstExpr,
    maps: &BTreeMap<TypeId, BTreeMap<i128, String>>,
    counts: &BTreeMap<String, usize>,
    shadowed: &BTreeSet<String>,
    var_enums: &BTreeMap<String, TypeId>,
    ptr_f0_enums: &BTreeMap<String, TypeId>,
) {
    let AstExprKind::IntLit(raw) = lit.kind else {
        return;
    };
    let Some(tid) = enum_tid_of(peer, var_enums, ptr_f0_enums) else {
        return;
    };
    let Some(vmap) = maps.get(&tid) else {
        return;
    };
    let Ok(val) = i128::try_from(raw) else {
        return;
    };
    if let Some(vname) = vmap.get(&val)
        && counts.get(vname).copied() == Some(1)
        && !shadowed.contains(vname)
    {
        lit.kind = AstExprKind::Raw(vname.clone());
    }
}

fn record_call_struct_arg_enums(
    expr: &AstExpr,
    struct_f0_enum: &BTreeMap<TypeId, TypeId>,
    ptr_f0_enums: &mut BTreeMap<String, TypeId>,
) {
    if struct_f0_enum.is_empty() {
        return;
    }
    if let AstExprKind::Call { args, .. } = &expr.kind {
        for a in args {
            let (var_name, tid_opt) = match &a.kind {
                AstExprKind::Cast {
                    target,
                    expr: inner,
                } => {
                    let vn = match &inner.kind {
                        AstExprKind::Var(n) => Some(n.as_str()),
                        _ => None,
                    };
                    let tid = match target {
                        AstType::Ptr { pointee, .. } => match pointee.as_ref() {
                            AstType::Named { type_id, .. } => *type_id,
                            _ => None,
                        },
                        _ => None,
                    };
                    (vn, tid)
                }
                AstExprKind::Var(n) => {
                    let tid = match &a.ty {
                        AstType::Ptr { pointee, .. } => match pointee.as_ref() {
                            AstType::Named { type_id, .. } => *type_id,
                            _ => None,
                        },
                        _ => None,
                    };
                    (Some(n.as_str()), tid)
                }
                _ => (None, None),
            };
            if let (Some(vn), Some(tid)) = (var_name, tid_opt)
                && let Some(&etid) = struct_f0_enum.get(&tid)
            {
                ptr_f0_enums.insert(vn.to_string(), etid);
            }
        }
    }
}
