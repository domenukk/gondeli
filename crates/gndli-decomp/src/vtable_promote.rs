// SPDX-License-Identifier: MIT OR Apache-2.0
//! Display-only vtable and function-pointer struct-table promotion.
//!
//! Tracks local cursor variables initialized from typed struct/array globals (or parameters
//! pointing to structs containing function-pointer fields) and promotes indirect calls of the
//! form `((...)*(uint64_t *)(cursor + off))(args...)` into typed `cursor->field(args...)` (and
//! field loads `*(T *)(cursor + off)` into `cursor->field`).

use gndli_core::{FastMap, FastSet, ProgramView, TypeDef, TypeId, TypeStore, new_fast_map};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp,
    MAX_AST_DEPTH, sanitize_c_ident,
};

use crate::vtable_promote_check::{
    AccessMode, DerefAccess, ast_deref_byte_size, lookup_data_field, lookup_fn_ptr_field,
};

const BITS_PER_BYTE_U16: u16 = 8;
const DEFAULT_PTR_BYTES: u16 = 8;
const MIN_PTR_BYTES: u8 = 4;
const MAX_PTR_BYTES: u8 = 8;

struct RewriteCtx<'a> {
    known: &'a FastMap<String, (TypeId, u64)>,
    mutable_cursors: &'a FastSet<String>,
    store: &'a TypeStore,
    ptr_bits: u16,
    ptr_bytes: u64,
}

/// Summary of display-only vtable/function-pointer promotions applied to one function.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtablePromoteStats {
    /// Number of indirect function-pointer calls promoted to `ptr->slot(...)`.
    pub calls_promoted: usize,
    /// Number of sibling scalar/pointer field reads promoted to `ptr->field`.
    pub fields_promoted: usize,
}

/// Promote indirect function-pointer calls and sibling field reads on typed vtable/ops-struct
/// pointers on a display-only AST clone (leaving `out.ast` untouched for compilable TU export).
pub fn promote_vtable_calls(func: &mut AstFunc, view: &ProgramView) -> VtablePromoteStats {
    let store = view.types();
    fold_struct_ptr_member_stmts(&mut func.body, store, 0);
    let mut ptr_structs: FastMap<String, (TypeId, u64)> = new_fast_map();
    for v in func.params.iter().chain(func.locals.iter()) {
        if let Some(info) = struct_ptr_info(&v.ty, store) {
            ptr_structs.insert(v.name.clone(), info);
        }
    }
    // Also discover local cursor variables initialized from a typed struct-array global (e.g.
    // `table` of type `const OpsVtable[4]`) or another typed struct pointer.
    collect_vtable_cursors(&func.body, store, &mut ptr_structs, 0);
    // Keep only cursors pointing to structs that contain at least one function-pointer field.
    ptr_structs.retain(|_, (tid, _)| struct_has_fn_ptr(*tid, store));
    // Structural fallback: when an untyped cursor tracks a constant-stride `S` loop over a
    // global table and makes an indirect call at `off_fp` plus a scalar read at `off_f`, match
    // against a unique non-system struct of exact size `S` in `view.types()`.
    let ptr_bytes_u16 = view.default_space().map_or(DEFAULT_PTR_BYTES, |s| {
        u16::from(s.addr_bytes.clamp(MIN_PTR_BYTES, MAX_PTR_BYTES))
    });
    let ptr_bits = ptr_bytes_u16 * BITS_PER_BYTE_U16;
    let ptr_bytes = u64::from(ptr_bytes_u16);
    let before_layout: FastSet<String> = ptr_structs.keys().cloned().collect();
    infer_vtable_cursors_by_layout(&func.body, store, &mut ptr_structs, ptr_bits);
    let layout_inferred: FastSet<String> = ptr_structs
        .keys()
        .filter(|k| !before_layout.contains(*k))
        .cloned()
        .collect();
    crate::vtable_promote_check::filter_unsafe_vtable_retypes(
        func,
        view,
        &mut ptr_structs,
        &layout_inferred,
        ptr_bits,
    );
    if ptr_structs.is_empty() {
        return VtablePromoteStats::default();
    }

    // Preserve non-const `struct S *` only for cursors already consistently declared as mutable
    // pointers to the matching struct; all retyped locals and `const` cursors stay `const`.
    let cenv = crate::display_type_opt::collect_consistent_env(func);
    let mut mutable_cursors: FastSet<String> = gndli_core::new_fast_set();
    for (name, &(tid, _)) in &ptr_structs {
        if let Some(
            ty @ AstType::Ptr {
                is_const: false, ..
            },
        ) = cenv.get(name)
            && struct_ptr_info(ty, store).is_some_and(|(ct, _)| ct == tid)
        {
            mutable_cursors.insert(name.clone());
        }
    }

    let mut stats = VtablePromoteStats::default();
    let mut retyped: FastSet<String> = new_fast_set_from_params(&func.params, &ptr_structs, store);
    for v in &func.locals {
        if ptr_structs.contains_key(&v.name) && (v.ty.is_int_or_bool() || v.ty.is_ptr()) {
            retyped.insert(v.name.clone());
        }
    }
    let rctx = RewriteCtx {
        known: &ptr_structs,
        mutable_cursors: &mutable_cursors,
        store,
        ptr_bits,
        ptr_bytes,
    };
    rewrite_stmts(&mut func.body, &rctx, &mut stats, 0);
    if stats.calls_promoted > 0 || stats.fields_promoted > 0 {
        for v in &mut func.locals {
            if let Some(&(tid, _)) = ptr_structs.get(&v.name)
                && (v.ty.is_int_or_bool()
                    || (v.ty.is_ptr() && struct_ptr_info(&v.ty, store).is_none()))
            {
                let sty = crate::export_types::type_id_to_ast(store, tid);
                v.ty = AstType::const_ptr(sty);
            }
        }
        retype_vardecls(&mut func.body, &ptr_structs, &mut retyped, store, 0);
        rewrite_stride_steps(&mut func.body, &ptr_structs, &retyped, ptr_bits, 0);
        refresh_retyped_var_tys(
            &mut func.body,
            &ptr_structs,
            &mutable_cursors,
            &retyped,
            store,
        );
    }
    stats
}

fn cursor_ptr_ty(
    name: &str,
    tid: TypeId,
    mutable_cursors: &FastSet<String>,
    store: &TypeStore,
) -> AstType {
    let sty = crate::export_types::type_id_to_ast(store, tid);
    if mutable_cursors.contains(name) {
        AstType::ptr(sty)
    } else {
        AstType::const_ptr(sty)
    }
}

fn refresh_retyped_var_tys(
    stmts: &mut [AstStmt],
    known: &FastMap<String, (TypeId, u64)>,
    mutable_cursors: &FastSet<String>,
    retyped: &FastSet<String>,
    store: &TypeStore,
) {
    if retyped.is_empty() {
        return;
    }
    fn rw(
        e: &mut AstExpr,
        known: &FastMap<String, (TypeId, u64)>,
        mutable_cursors: &FastSet<String>,
        retyped: &FastSet<String>,
        store: &TypeStore,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        // Preserve the intentional `uint64_t` marker on scaled `v + 1` LHS emitted by
        // `rewrite_stride_steps` so `print_c` renders `++v` / `v + 1` without `(uintptr_t)`.
        if let AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs,
            rhs,
        } = &e.kind
            && matches!(rhs.kind, AstExprKind::IntLit(1))
            && matches!(&lhs.kind, AstExprKind::Var(n) if retyped.contains(n))
            && lhs.ty.is_int_or_bool()
            && !lhs.ty.is_ptr()
        {
            return;
        }
        if let AstExprKind::Var(n) = &e.kind
            && retyped.contains(n)
            && struct_ptr_info(&e.ty, store).is_none()
            && (e.ty.is_int_or_bool() || e.ty.is_ptr())
            && let Some(&(tid, _)) = known.get(n)
        {
            e.ty = cursor_ptr_ty(n, tid, mutable_cursors, store);
            return;
        }
        crate::display_refine::for_each_child_expr_mut(e, &mut |c| {
            rw(c, known, mutable_cursors, retyped, store, d + 1);
        });
    }
    crate::display_refine::walk_stmt_exprs_mut(stmts, 0, &mut |e, is_lhs| {
        if !(is_lhs && matches!(e.kind, AstExprKind::Var(_))) {
            rw(e, known, mutable_cursors, retyped, store, 0);
        }
    });
    // Also refresh `Assign.lhs` `Var(n)` on non-step assignments (preserving the `uint(ptr_bits)`
    // marker only on `v = v + 1` emitted by `rewrite_stride_steps`).
    crate::display_refine::walk_stmts_mut(stmts, 0, &mut |s| {
        if let AstStmtKind::Assign { lhs, rhs } = &mut s.kind
            && let AstExprKind::Var(n) = &lhs.kind
            && retyped.contains(n)
            && struct_ptr_info(&lhs.ty, store).is_none()
            && let Some(&(tid, _)) = known.get(n)
        {
            let is_scaled_step = matches!(
                &rhs.kind,
                AstExprKind::Binary {
                    op: AstBinaryOp::Add,
                    lhs: rl,
                    rhs: rr,
                } if matches!(rr.kind, AstExprKind::IntLit(1))
                    && matches!(&rl.kind, AstExprKind::Var(rn) if rn == n)
                    && rl.ty.is_int_or_bool()
                    && !rl.ty.is_ptr()
            );
            if !is_scaled_step {
                lhs.ty = cursor_ptr_ty(n, tid, mutable_cursors, store);
            }
        }
    });
}

fn retype_vardecls(
    stmts: &mut [AstStmt],
    known: &FastMap<String, (TypeId, u64)>,
    retyped: &mut FastSet<String>,
    store: &TypeStore,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::VarDecl { var, init } => {
                if let Some(&(tid, _)) = known.get(&var.name)
                    && (var.ty.is_int_or_bool()
                        || (var.ty.is_ptr() && struct_ptr_info(&var.ty, store).is_none()))
                {
                    var.ty = AstType::const_ptr(crate::export_types::type_id_to_ast(store, tid));
                    if let Some(e) = init
                        && let AstExprKind::Cast { target, expr: inn } = &e.kind
                        && target.is_ptr()
                        && (inn.ty.is_ptr() || matches!(inn.ty, AstType::Array { .. }))
                    {
                        *e = inn.as_ref().clone();
                    }
                    retyped.insert(var.name.clone());
                } else if known.contains_key(&var.name) && struct_ptr_info(&var.ty, store).is_some()
                {
                    retyped.insert(var.name.clone());
                }
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                retype_vardecls(then_body, known, retyped, store, depth + 1);
                if let Some(eb) = else_body {
                    retype_vardecls(eb, known, retyped, store, depth + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::Block(body) => {
                retype_vardecls(body, known, retyped, store, depth + 1);
            }
            AstStmtKind::For {
                init, step, body, ..
            } => {
                if let Some(i) = init {
                    retype_vardecls(core::slice::from_mut(i), known, retyped, store, depth + 1);
                }
                if let Some(st) = step {
                    retype_vardecls(core::slice::from_mut(st), known, retyped, store, depth + 1);
                }
                retype_vardecls(body, known, retyped, store, depth + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    retype_vardecls(&mut a.body, known, retyped, store, depth + 1);
                }
                if let Some(d) = default {
                    retype_vardecls(d, known, retyped, store, depth + 1);
                }
            }
            _ => {}
        }
    }
}

fn new_fast_set_from_params(
    params: &[crate::ast::AstVar],
    known: &FastMap<String, (TypeId, u64)>,
    store: &TypeStore,
) -> FastSet<String> {
    let mut out = gndli_core::new_fast_set();
    for p in params {
        if known.contains_key(&p.name) && struct_ptr_info(&p.ty, store).is_some() {
            out.insert(p.name.clone());
        }
    }
    out
}

fn rewrite_stride_steps(
    stmts: &mut [AstStmt],
    known: &FastMap<String, (TypeId, u64)>,
    retyped: &FastSet<String>,
    ptr_bits: u16,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::Assign { lhs, rhs } => {
                if let AstExprKind::Var(n) = &lhs.kind
                    && retyped.contains(n)
                    && let Some(&(_, stride)) = known.get(n)
                    && let Some((cn, step)) =
                        crate::struct_promote_retype::match_var_byte_off_wide(rhs, ptr_bits)
                    && cn == n
                    && step == stride
                {
                    let origin = rhs.origin_addr;
                    let step_ty = if lhs.ty.is_ptr() {
                        AstType::uint(ptr_bits)
                    } else {
                        lhs.ty.clone()
                    };
                    lhs.ty = step_ty.clone();
                    *rhs = AstExpr::new(
                        AstExprKind::Binary {
                            op: AstBinaryOp::Add,
                            lhs: Box::new(AstExpr::var(n.clone(), step_ty.clone(), origin)),
                            rhs: Box::new(AstExpr::int_lit(1, ptr_bits, false, origin)),
                        },
                        step_ty,
                        origin,
                    );
                }
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                rewrite_stride_steps(then_body, known, retyped, ptr_bits, depth + 1);
                if let Some(eb) = else_body {
                    rewrite_stride_steps(eb, known, retyped, ptr_bits, depth + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::Block(body) => {
                rewrite_stride_steps(body, known, retyped, ptr_bits, depth + 1);
            }
            AstStmtKind::For {
                init, step, body, ..
            } => {
                if let Some(i) = init {
                    rewrite_stride_steps(
                        core::slice::from_mut(i),
                        known,
                        retyped,
                        ptr_bits,
                        depth + 1,
                    );
                }
                if let Some(st) = step {
                    rewrite_stride_steps(
                        core::slice::from_mut(st),
                        known,
                        retyped,
                        ptr_bits,
                        depth + 1,
                    );
                }
                rewrite_stride_steps(body, known, retyped, ptr_bits, depth + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    rewrite_stride_steps(&mut a.body, known, retyped, ptr_bits, depth + 1);
                }
                if let Some(d) = default {
                    rewrite_stride_steps(d, known, retyped, ptr_bits, depth + 1);
                }
            }
            _ => {}
        }
    }
}

fn infer_vtable_cursors_by_layout(
    stmts: &[AstStmt],
    store: &TypeStore,
    known: &mut FastMap<String, (TypeId, u64)>,
    ptr_bits: u16,
) {
    #[derive(Default)]
    struct CursorObs {
        from_global: bool,
        strides: FastSet<u64>,
        call_offs: FastSet<u64>,
        read_offs: FastSet<(u64, u32)>,
    }
    fn walk_e(
        e: &AstExpr,
        obs: &mut FastMap<String, CursorObs>,
        store: &TypeStore,
        ptr_bits: u16,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        let ptr_bytes = u64::from(ptr_bits / BITS_PER_BYTE_U16);
        match &e.kind {
            AstExprKind::Call { callee, args, .. } => {
                if let AstExprKind::Unary {
                    op: AstUnaryOp::Deref,
                    arg,
                } =
                    &crate::display_ptr_opt::peel_non_narrow_casts(callee, ptr_bits, ptr_bits).kind
                    && let Some((cn, off)) =
                        crate::struct_promote_retype::match_var_byte_off_wide(arg, ptr_bits)
                {
                    obs.entry(cn.to_string()).or_default().call_offs.insert(off);
                }
                walk_e(callee, obs, store, ptr_bits, d + 1);
                for a in args {
                    walk_e(a, obs, store, ptr_bits, d + 1);
                }
            }
            AstExprKind::Unary {
                op: AstUnaryOp::Deref,
                arg,
            } => {
                if let Some((cn, off)) =
                    crate::struct_promote_retype::match_var_byte_off_wide(arg, ptr_bits)
                    && let Some(sz64) = ast_deref_byte_size(&e.ty, store, ptr_bytes)
                    && let Ok(sz) = u32::try_from(sz64)
                {
                    obs.entry(cn.to_string())
                        .or_default()
                        .read_offs
                        .insert((off, sz));
                }
                walk_e(arg, obs, store, ptr_bits, d + 1);
            }
            _ => crate::display_refine::for_each_child_expr(e, &mut |c| {
                walk_e(c, obs, store, ptr_bits, d + 1);
            }),
        }
    }
    let mut obs: FastMap<String, CursorObs> = new_fast_map();
    crate::display_refine::walk_stmts(stmts, 0, &mut |s| match &s.kind {
        AstStmtKind::VarDecl { var, init: Some(e) } => {
            if matches!(
                crate::display_ptr_opt::peel_non_narrow_casts(e, ptr_bits, ptr_bits).kind,
                AstExprKind::Global { .. }
            ) {
                obs.entry(var.name.clone()).or_default().from_global = true;
            }
            walk_e(e, &mut obs, store, ptr_bits, 0);
        }
        AstStmtKind::Assign { lhs, rhs } => {
            if let AstExprKind::Var(n) = &lhs.kind {
                if matches!(
                    crate::display_ptr_opt::peel_non_narrow_casts(rhs, ptr_bits, ptr_bits).kind,
                    AstExprKind::Global { .. }
                ) {
                    obs.entry(n.clone()).or_default().from_global = true;
                }
                if let Some((cn, step)) =
                    crate::struct_promote_retype::match_var_byte_off_wide(rhs, ptr_bits)
                    && cn == n
                    && step > 0
                {
                    obs.entry(n.clone()).or_default().strides.insert(step);
                }
            }
            walk_e(lhs, &mut obs, store, ptr_bits, 0);
            walk_e(rhs, &mut obs, store, ptr_bits, 0);
        }
        AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
            walk_e(e, &mut obs, store, ptr_bits, 0);
        }
        AstStmtKind::If { cond, .. }
        | AstStmtKind::While { cond, .. }
        | AstStmtKind::DoWhile { cond, .. } => walk_e(cond, &mut obs, store, ptr_bits, 0),
        AstStmtKind::For { cond: Some(c), .. } => walk_e(c, &mut obs, store, ptr_bits, 0),
        AstStmtKind::Switch { selector, .. } => walk_e(selector, &mut obs, store, ptr_bits, 0),
        _ => {}
    });
    // Collect deterministic candidate non-system vtable structs.
    let mut structs: Vec<(TypeId, u64)> = Vec::new();
    for (tid, def) in store.iter() {
        if let TypeDef::Struct { name, fields, .. } = def
            && !name.is_empty()
            && !name.starts_with('_')
            && !fields.is_empty()
            && fields.iter().any(|f| is_fn_ptr_type(f.ty, store))
            && let Ok(Some(sz)) = store.size_of(tid)
            && sz > 0
        {
            structs.push((tid, sz));
        }
    }
    if structs.is_empty() {
        return;
    }
    structs.sort_by_key(|(t, _)| *t);
    let mut names: Vec<String> = obs.keys().cloned().collect();
    names.sort();
    for name in names {
        if known.contains_key(&name) {
            continue;
        }
        let o = &obs[&name];
        if !o.from_global || o.call_offs.is_empty() || o.strides.len() != 1 {
            continue;
        }
        let Some(&stride) = o.strides.iter().next() else {
            continue;
        };
        let mut matched: Option<TypeId> = None;
        let mut ambiguous = false;
        for &(tid, sz) in &structs {
            if sz != stride {
                continue;
            }
            let Some(TypeDef::Struct { fields, .. }) = store.get(tid) else {
                continue;
            };
            let calls_ok = o.call_offs.iter().all(|&co| {
                fields
                    .iter()
                    .any(|f| f.offset == co && is_fn_ptr_type(f.ty, store))
            });
            let reads_ok = o.read_offs.iter().all(|&(ro, rsz)| {
                fields.iter().any(|f| {
                    f.offset == ro
                        && matches!(store.size_of(f.ty), Ok(Some(fsz)) if fsz == u64::from(rsz))
                })
            });
            if calls_ok && reads_ok {
                if matched.is_some() {
                    ambiguous = true;
                    break;
                }
                matched = Some(tid);
            }
        }
        if !ambiguous && let Some(tid) = matched {
            known.insert(name, (tid, stride));
        }
    }
}

/// Collect sanitized known function/import symbol names so readable Rust renders `&memcpy` as
/// `memcpy as *const ()` instead of `&raw mut memcpy`.
pub(crate) fn collect_display_rs_fn_syms(view: &ProgramView) -> std::collections::BTreeSet<String> {
    let mut out = std::collections::BTreeSet::new();
    for f in view.functions() {
        let base = f.name.split('@').next().unwrap_or(&f.name);
        let clean = sanitize_c_ident(base, "");
        if !clean.is_empty() {
            out.insert(clean);
        }
    }
    for s in view.symbols() {
        if matches!(
            s.kind,
            gndli_core::SymbolKind::Function | gndli_core::SymbolKind::Import
        ) {
            let base = s.name.split('@').next().unwrap_or(&s.name);
            let clean = sanitize_c_ident(base, "");
            if !clean.is_empty() {
                out.insert(clean);
            }
        }
    }
    out
}

pub(crate) fn struct_ptr_info(ty: &AstType, store: &TypeStore) -> Option<(TypeId, u64)> {
    let inner = match ty {
        AstType::Ptr { pointee, .. } | AstType::Array { elem: pointee, .. } => pointee.as_ref(),
        _ => return None,
    };
    let AstType::Named {
        type_id: Some(tid), ..
    } = inner
    else {
        return None;
    };
    let rtid = store.resolve_typedefs(*tid).unwrap_or(*tid);
    if !matches!(store.get(rtid), Some(TypeDef::Struct { .. })) {
        return None;
    }
    let Ok(Some(sz)) = store.size_of(rtid) else {
        return None;
    };
    (sz > 0).then_some((rtid, sz))
}

fn struct_has_fn_ptr(tid: TypeId, store: &TypeStore) -> bool {
    let rtid = store.resolve_typedefs(tid).unwrap_or(tid);
    let Some(TypeDef::Struct { fields, .. }) = store.get(rtid) else {
        return false;
    };
    fields.iter().any(|f| is_fn_ptr_type(f.ty, store))
}

pub(crate) fn is_fn_ptr_type(tid: TypeId, store: &TypeStore) -> bool {
    let rtid = store.resolve_typedefs(tid).unwrap_or(tid);
    match store.get(rtid) {
        Some(TypeDef::Pointer { pointee, .. }) => {
            let pr = store.resolve_typedefs(*pointee).unwrap_or(*pointee);
            matches!(
                store.get(pr),
                Some(TypeDef::FuncProto { .. } | TypeDef::Void)
            )
        }
        Some(TypeDef::FuncProto { .. }) => true,
        _ => false,
    }
}

fn peel_casts(mut e: &AstExpr) -> &AstExpr {
    while let AstExprKind::Cast { expr: inner, .. } = &e.kind {
        e = inner;
    }
    e
}

fn infer_rhs_struct(
    rhs: &AstExpr,
    store: &TypeStore,
    known: &FastMap<String, (TypeId, u64)>,
) -> Option<(TypeId, u64)> {
    let p = peel_casts(rhs);
    if let Some(info) = struct_ptr_info(&p.ty, store) {
        return Some(info);
    }
    if let AstExprKind::Var(n) = &p.kind {
        return known.get(n).copied();
    }
    None
}

fn collect_vtable_cursors(
    stmts: &[AstStmt],
    store: &TypeStore,
    known: &mut FastMap<String, (TypeId, u64)>,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::VarDecl { var, init: Some(e) } => {
                if !known.contains_key(&var.name)
                    && let Some(info) = infer_rhs_struct(e, store, known)
                {
                    known.insert(var.name.clone(), info);
                }
            }
            AstStmtKind::Assign { lhs, rhs } => {
                if let AstExprKind::Var(n) = &lhs.kind
                    && !known.contains_key(n)
                    && let Some(info) = infer_rhs_struct(rhs, store, known)
                {
                    known.insert(n.clone(), info);
                }
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                collect_vtable_cursors(then_body, store, known, depth + 1);
                if let Some(eb) = else_body {
                    collect_vtable_cursors(eb, store, known, depth + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::Block(body) => collect_vtable_cursors(body, store, known, depth + 1),
            AstStmtKind::For {
                init, step, body, ..
            } => {
                if let Some(i) = init {
                    collect_vtable_cursors(core::slice::from_ref(i), store, known, depth + 1);
                }
                if let Some(st) = step {
                    collect_vtable_cursors(core::slice::from_ref(st), store, known, depth + 1);
                }
                collect_vtable_cursors(body, store, known, depth + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    collect_vtable_cursors(&a.body, store, known, depth + 1);
                }
                if let Some(d) = default {
                    collect_vtable_cursors(d, store, known, depth + 1);
                }
            }
            _ => {}
        }
    }
}

fn rewrite_stmts(
    stmts: &mut [AstStmt],
    ctx: &RewriteCtx<'_>,
    stats: &mut VtablePromoteStats,
    depth: usize,
) {
    crate::display_refine::walk_stmt_exprs_mut(stmts, depth, &mut |e, is_lhs| {
        let mode = if is_lhs {
            AccessMode::Write
        } else {
            AccessMode::Read
        };
        rewrite_expr(e, mode, ctx, stats, 0);
    });
}

/// Recurse into an `AddrOf` operand without promoting its outermost `Deref` (preserving constness
/// and avoiding invalid `&raw mut (*const_ptr).field` in Rust output).
fn rewrite_addr_of_unpromoted(
    expr: &mut AstExpr,
    ctx: &RewriteCtx<'_>,
    stats: &mut VtablePromoteStats,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    match &mut expr.kind {
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg,
        } => rewrite_expr(arg, AccessMode::Read, ctx, stats, depth + 1),
        AstExprKind::Cast { expr: inner, .. } => {
            rewrite_addr_of_unpromoted(inner, ctx, stats, depth + 1);
        }
        AstExprKind::Member {
            base,
            is_arrow: false,
            ..
        } => rewrite_addr_of_unpromoted(base, ctx, stats, depth + 1),
        AstExprKind::Index { base, index } if matches!(base.ty, AstType::Array { .. }) => {
            rewrite_addr_of_unpromoted(base, ctx, stats, depth + 1);
            rewrite_expr(index, AccessMode::Read, ctx, stats, depth + 1);
        }
        _ => rewrite_expr(expr, AccessMode::Read, ctx, stats, depth + 1),
    }
}

fn rewrite_expr(
    expr: &mut AstExpr,
    mode: AccessMode,
    ctx: &RewriteCtx<'_>,
    stats: &mut VtablePromoteStats,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    let origin = expr.origin_addr;
    match &mut expr.kind {
        AstExprKind::Call { callee, args, .. } => {
            for a in args {
                rewrite_expr(a, AccessMode::Read, ctx, stats, depth + 1);
            }
            if mode == AccessMode::Read {
                let inner = crate::display_ptr_opt::peel_non_narrow_casts(
                    callee,
                    ctx.ptr_bits,
                    ctx.ptr_bits,
                );
                if let AstExprKind::Unary {
                    op: AstUnaryOp::Deref,
                    arg,
                } = &inner.kind
                    && let Some((cname, off)) =
                        crate::struct_promote_retype::match_var_byte_off_wide(arg, ctx.ptr_bits)
                    && let Some(&(tid, _)) = ctx.known.get(cname)
                    && let Some(field) = lookup_fn_ptr_field(
                        tid,
                        off,
                        DerefAccess {
                            deref_ty: &inner.ty,
                            addr_ty: &arg.ty,
                            mode: AccessMode::Read,
                            ptr_bytes: ctx.ptr_bytes,
                        },
                        ctx.store,
                    )
                {
                    let base_ty = cursor_ptr_ty(cname, tid, ctx.mutable_cursors, ctx.store);
                    let mem = AstExpr::new(
                        AstExprKind::Member {
                            base: Box::new(AstExpr::var(cname.to_string(), base_ty, origin)),
                            field: field.name,
                            is_arrow: true,
                        },
                        field.ty,
                        origin,
                    );
                    **callee = mem;
                    stats.calls_promoted += 1;
                    return;
                }
            }
            rewrite_expr(callee, AccessMode::Read, ctx, stats, depth + 1);
        }
        AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            arg,
        } => {
            let allow_direct_deref = matches!(
                &expr.ty,
                AstType::Ptr {
                    pointee,
                    is_const: false,
                } if pointee.as_ref() == &arg.ty
            ) && matches!(
                arg.kind,
                AstExprKind::Unary {
                    op: AstUnaryOp::Deref,
                    ..
                }
            );
            if allow_direct_deref {
                rewrite_expr(arg, AccessMode::AddrOf, ctx, stats, depth + 1);
            } else {
                rewrite_addr_of_unpromoted(arg, ctx, stats, depth + 1);
            }
        }
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg,
        } => {
            if let Some((cname, off)) =
                crate::struct_promote_retype::match_var_byte_off_wide(arg, ctx.ptr_bits)
                && let Some(&(tid, _)) = ctx.known.get(cname)
                && (mode == AccessMode::Read || ctx.mutable_cursors.contains(cname))
                && let Some(field) = lookup_data_field(
                    tid,
                    off,
                    DerefAccess {
                        deref_ty: &expr.ty,
                        addr_ty: &arg.ty,
                        mode,
                        ptr_bytes: ctx.ptr_bytes,
                    },
                    ctx.store,
                )
            {
                let base_ty = cursor_ptr_ty(cname, tid, ctx.mutable_cursors, ctx.store);
                *expr = AstExpr::new(
                    AstExprKind::Member {
                        base: Box::new(AstExpr::var(cname.to_string(), base_ty, origin)),
                        field: field.name,
                        is_arrow: true,
                    },
                    field.ty,
                    origin,
                );
                stats.fields_promoted += 1;
                return;
            }
            rewrite_expr(arg, AccessMode::Read, ctx, stats, depth + 1);
        }
        AstExprKind::Member { base, is_arrow, .. } => {
            let base_mode = if *is_arrow { AccessMode::Read } else { mode };
            rewrite_expr(base, base_mode, ctx, stats, depth + 1);
        }
        AstExprKind::Index { base, index } => {
            let base_mode = if matches!(base.ty, AstType::Array { .. }) {
                mode
            } else {
                AccessMode::Read
            };
            rewrite_expr(base, base_mode, ctx, stats, depth + 1);
            rewrite_expr(index, AccessMode::Read, ctx, stats, depth + 1);
        }
        AstExprKind::Cast { expr: inner, .. } => {
            rewrite_expr(inner, mode, ctx, stats, depth + 1);
        }
        _ => crate::display_refine::for_each_child_expr_mut(expr, &mut |c| {
            rewrite_expr(c, AccessMode::Read, ctx, stats, depth + 1);
        }),
    }
}

/// Rewrite `((S *)((uintptr_t)p + k * sizeof(S)))->field` into `p[k].field` when `p` is already
/// typed `S *` / `const S *` / `S[N]` on the display AST.
fn fold_struct_ptr_member_stmts(stmts: &mut [AstStmt], store: &TypeStore, depth: usize) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                fold_struct_ptr_member_expr(e, store, 0);
            }
            AstStmtKind::Assign { lhs, rhs } => {
                fold_struct_ptr_member_expr(lhs, store, 0);
                fold_struct_ptr_member_expr(rhs, store, 0);
            }
            AstStmtKind::VarDecl { init: Some(e), .. } => {
                fold_struct_ptr_member_expr(e, store, 0);
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                fold_struct_ptr_member_expr(cond, store, 0);
                fold_struct_ptr_member_stmts(then_body, store, depth + 1);
                if let Some(eb) = else_body {
                    fold_struct_ptr_member_stmts(eb, store, depth + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                fold_struct_ptr_member_expr(cond, store, 0);
                fold_struct_ptr_member_stmts(body, store, depth + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    fold_struct_ptr_member_stmts(core::slice::from_mut(i), store, depth + 1);
                }
                if let Some(c) = cond {
                    fold_struct_ptr_member_expr(c, store, 0);
                }
                if let Some(st) = step {
                    fold_struct_ptr_member_stmts(core::slice::from_mut(st), store, depth + 1);
                }
                fold_struct_ptr_member_stmts(body, store, depth + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                fold_struct_ptr_member_expr(selector, store, 0);
                for a in arms {
                    fold_struct_ptr_member_stmts(&mut a.body, store, depth + 1);
                }
                if let Some(d) = default {
                    fold_struct_ptr_member_stmts(d, store, depth + 1);
                }
            }
            AstStmtKind::Block(b) => fold_struct_ptr_member_stmts(b, store, depth + 1),
            _ => {}
        }
    }
}

fn fold_struct_ptr_member_expr(expr: &mut AstExpr, store: &TypeStore, depth: usize) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    match &mut expr.kind {
        AstExprKind::Member { base, is_arrow, .. } => {
            fold_struct_ptr_member_expr(base, store, depth + 1);
            if *is_arrow
                && let Some((btid, bsz)) = struct_ptr_info(&base.ty, store)
                && let AstExprKind::Binary {
                    op: AstBinaryOp::Add,
                    lhs,
                    rhs,
                } = &peel_casts(base).kind
                && let AstExprKind::IntLit(off_u) = peel_casts(rhs).kind
                && let Ok(off) = u64::try_from(off_u)
                && off >= bsz
                && off.is_multiple_of(bsz)
            {
                let p = peel_casts(lhs);
                if let Some((ptid, _)) = struct_ptr_info(&p.ty, store)
                    && ptid == btid
                    && let Some(elem_ty) = match &p.ty {
                        AstType::Ptr { pointee, .. } | AstType::Array { elem: pointee, .. } => {
                            Some((**pointee).clone())
                        }
                        _ => None,
                    }
                {
                    let origin = base.origin_addr;
                    let idx = AstExpr::int_lit(u128::from(off / bsz), 64, false, origin);
                    **base = AstExpr::new(
                        AstExprKind::Index {
                            base: Box::new(p.clone()),
                            index: Box::new(idx),
                        },
                        elem_ty,
                        origin,
                    );
                    *is_arrow = false;
                }
            }
        }
        AstExprKind::Unary { arg, .. } | AstExprKind::Cast { expr: arg, .. } => {
            fold_struct_ptr_member_expr(arg, store, depth + 1);
        }
        AstExprKind::Binary { lhs, rhs, .. }
        | AstExprKind::Index {
            base: lhs,
            index: rhs,
        } => {
            fold_struct_ptr_member_expr(lhs, store, depth + 1);
            fold_struct_ptr_member_expr(rhs, store, depth + 1);
        }
        AstExprKind::Call { callee, args, .. } => {
            fold_struct_ptr_member_expr(callee, store, depth + 1);
            for a in args {
                fold_struct_ptr_member_expr(a, store, depth + 1);
            }
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            fold_struct_ptr_member_expr(cond, store, depth + 1);
            fold_struct_ptr_member_expr(then_expr, store, depth + 1);
            fold_struct_ptr_member_expr(else_expr, store, depth + 1);
        }
        _ => {}
    }
}
