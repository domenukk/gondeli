// SPDX-License-Identifier: MIT OR Apache-2.0
//! Display-only typed struct/array-field and cursor promotion for [`crate::pipeline`].
//!
//! Runs strictly on the display AST clone (leaving `out.ast` untouched for compilable TU export):
//! 1. Promotes offset-0 scalar/pointer accesses (`*p` / `*(T *)&s`), array-field base pointers
//!    (`(T *)((uintptr_t)p + off)` -> `p->arr`), and indexed array-field accesses
//!    (`*(T *)((uintptr_t)p + idx * stride + off)` -> `p->arr[idx].field` or
//!    `p->arr[idx * mul + k].field`) on already-typed struct pointers/locals.
//! 2. Tracks local cursor/alias variables explicitly initialized from a typed struct-array local
//!    or global (`arr`, `cases`, `pool`) or `&local_struct`, rewrites matching field accesses,
//!    and retypes the cursor when all offset steps match `sizeof(S)`.

use gndli_core::{
    Address, FastMap, FastSet, ProgramView, TypeDef, TypeId, TypeStore, new_fast_map,
};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp,
    MAX_AST_DEPTH, sanitize_c_ident,
};
use crate::export_types::type_id_to_ast;
use crate::lower_fields::{build_member_chain, find_nested_struct_field, make_member_expr};

/// Promote typed struct/array-field accesses and explicit struct-cursor aliases on a display AST.
pub(crate) fn promote_display_struct_accesses(func: &mut AstFunc, view: &ProgramView) {
    let store = view.types();
    let ptr_bytes = view
        .default_space()
        .map_or(8u64, |s| u64::from(s.addr_bytes.max(1)));
    let ptr_bits = (ptr_bytes.clamp(1, 16) as u16) * 8;
    let mut env: FastMap<String, AstType> = new_fast_map();
    for v in func.params.iter().chain(func.locals.iter()) {
        env.insert(v.name.clone(), v.ty.clone());
    }
    collect_vardecl_tys(&func.body, &mut env, 0);

    // 1. Discover local aliases/cursors explicitly initialized from typed struct arrays / `&s`.
    let mut cursors: FastMap<String, (TypeId, u64, bool)> = new_fast_map();
    let mut invalid_cursors: FastSet<String> = gndli_core::new_fast_set();
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let decl_counts = crate::strip_goto_const::collect_decl_counts(func);
    // An unshadowed local `AstType::Array` (e.g. `struct Node pool[24]` with `&pool[1]`) has a
    // fixed base address that cannot be reassigned and is never retyped; keep it as a cursor seed.
    invalid_cursors.extend(addr_taken.into_iter().filter(|n| {
        !(matches!(env.get(n), Some(AstType::Array { .. }))
            && decl_counts.get(n).copied() == Some(1)
            && !func.params.iter().any(|p| &p.name == n))
    }));
    for (name, ty) in &env {
        if let Some((tid, sz)) = struct_ptr_info(ty, store) {
            let is_const = matches!(ty, AstType::Ptr { is_const: true, .. });
            cursors.insert(name.clone(), (tid, sz, is_const));
        }
    }
    // On ABIs passing hidden `sret` struct return pointer in arg 0 (non-AArch64), seed `params[0]`
    // when the function's own DWARF prototype returns a struct larger than register-return size.
    if !matches!(view.arch(), gndli_core::ArchId::Aarch64)
        && let Some(p0) = func.params.first()
        && !cursors.contains_key(&p0.name)
        && let Some(frec) = view.function_at(func.entry)
        && let Some(sig_id) = frec.signature
        && let Some(TypeDef::FuncProto { ret, params, .. }) = view.get_type(sig_id)
        && func.params.len() > params.len()
    {
        let r_ret = store.resolve_typedefs(*ret).unwrap_or(*ret);
        let reg_ret_max = if ptr_bytes <= 4 { 4 } else { 16 };
        if matches!(store.get(r_ret), Some(TypeDef::Struct { fields, .. }) if !fields.is_empty())
            && let Ok(Some(sz)) = store.size_of(r_ret)
            && sz > reg_ret_max
        {
            cursors.insert(p0.name.clone(), (r_ret, sz, false));
        }
    }
    collect_explicit_cursors(
        &func.body,
        &env,
        view,
        store,
        &mut cursors,
        &mut invalid_cursors,
        0,
    );
    crate::struct_promote_check::infer_global_struct_cursors(
        &func.body,
        store,
        &mut cursors,
        &invalid_cursors,
    );
    crate::struct_promote_check::propagate_self_ref_cursors(
        &func.body,
        store,
        &mut cursors,
        &invalid_cursors,
        ptr_bits,
    );
    let step_aliases = crate::struct_promote_check::collect_step_aliases(&func.body);
    let mut alias_keys: Vec<String> = step_aliases.keys().cloned().collect();
    alias_keys.sort();
    for _ in 0..8 {
        let mut added_any = false;
        for alias in &alias_keys {
            if cursors.contains_key(alias) || invalid_cursors.contains(alias) {
                continue;
            }
            if let Some((base, off)) = step_aliases.get(alias)
                && let Some(&(tid, sz, is_const)) = cursors.get(base)
                && *off == sz
            {
                cursors.insert(alias.clone(), (tid, sz, is_const));
                added_any = true;
            }
        }
        if !added_any {
            break;
        }
    }
    // Do not promote a variable that is reassigned to an incompatible non-cursor value.
    crate::struct_promote_retype::check_cursor_assigns_fixpoint(
        &func.body,
        store,
        &step_aliases,
        &mut cursors,
        &mut invalid_cursors,
        ptr_bits,
    );

    // 2. Rewrite dereferences, indices, and array-field base casts using `cursors` + `env`.
    let mut promoted_vars: FastSet<String> = gndli_core::new_fast_set();
    {
        let rctx = RewriteCtx {
            cursors: &cursors,
            env: &env,
            store,
            ptr_bytes,
        };
        rewrite_stmts(&mut func.body, &rctx, &mut promoted_vars, 0);
    }
    crate::struct_promote_check::promote_biased_and_neg_cursors(
        func,
        &cursors,
        store,
        view.endian() == gndli_core::Endianness::Little,
        &mut promoted_vars,
    );
    // Collapse `var_4 = &dummy.next; ((S *)(var_4 - off))->next` -> `dummy.next` so subsequent
    // cursors initialized from `dummy.next` (e.g. `var_7`) are discovered and promoted.
    crate::struct_promote_retype::collapse_field_addr_roundtrips(func, store);
    let prev_cursor_cnt = cursors.len();
    crate::struct_promote_check::propagate_self_ref_cursors(
        &func.body,
        store,
        &mut cursors,
        &invalid_cursors,
        ptr_bits,
    );
    if cursors.len() > prev_cursor_cnt {
        crate::struct_promote_retype::check_cursor_assigns_fixpoint(
            &func.body,
            store,
            &step_aliases,
            &mut cursors,
            &mut invalid_cursors,
            ptr_bits,
        );
        let rctx = RewriteCtx {
            cursors: &cursors,
            env: &env,
            store,
            ptr_bytes,
        };
        rewrite_stmts(&mut func.body, &rctx, &mut promoted_vars, 0);
    }

    // 3. Greatest-fixpoint retyping of non-struct-typed cursor variables (including copy/step
    //    aliases sharing the same struct `TypeId`) when every use stays valid after scaling
    //    `u = v + sizeof(S)` -> `u = v + 1`.
    let retype_set = crate::struct_promote_retype::compute_retype_set(
        func,
        &cursors,
        &env,
        &promoted_vars,
        store,
        ptr_bits,
    );
    if !retype_set.is_empty() {
        crate::struct_promote_retype::apply_retype_set(
            func,
            &cursors,
            &retype_set,
            store,
            ptr_bits,
        );
    }
    // Never leave `v->field` with a non-struct-typed `v`: wrap any promoted `Member` base whose
    // variable stayed un-retyped in an explicit `(S *)v` cast so both C11 and Rust stay valid.
    let mut unretyped: FastMap<String, AstType> = new_fast_map();
    for v in &promoted_vars {
        if !retype_set.contains(v)
            && let Some(orig_ty) = env.get(v)
            && struct_ptr_info(orig_ty, store).is_none()
        {
            unretyped.insert(v.clone(), orig_ty.clone());
        }
    }
    if !unretyped.is_empty() {
        crate::struct_promote_check::wrap_unretyped_bases_stmts(&mut func.body, &unretyped, 0);
    }
}

pub(crate) fn struct_ptr_info(ty: &AstType, store: &TypeStore) -> Option<(TypeId, u64)> {
    let inner = match ty {
        AstType::Ptr { pointee, .. } | AstType::Array { elem: pointee, .. } => pointee.as_ref(),
        _ => return None,
    };
    struct_val_info(inner, store)
}

fn struct_val_info(ty: &AstType, store: &TypeStore) -> Option<(TypeId, u64)> {
    let AstType::Named {
        type_id: Some(tid), ..
    } = ty
    else {
        return None;
    };
    let rtid = store.resolve_typedefs(*tid).unwrap_or(*tid);
    let TypeDef::Struct { fields, .. } = store.get(rtid)? else {
        return None;
    };
    if fields.is_empty() {
        return None;
    }
    let Ok(Some(sz)) = store.size_of(rtid) else {
        return None;
    };
    (sz > 0).then_some((rtid, sz))
}

pub(crate) fn peel(mut e: &AstExpr) -> &AstExpr {
    while let AstExprKind::Cast { expr: inn, .. } = &e.kind {
        e = inn;
    }
    e
}

fn collect_vardecl_tys(stmts: &[AstStmt], env: &mut FastMap<String, AstType>, depth: usize) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::VarDecl { var, .. } => {
                env.entry(var.name.clone())
                    .or_insert_with(|| var.ty.clone());
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                collect_vardecl_tys(then_body, env, depth + 1);
                if let Some(eb) = else_body {
                    collect_vardecl_tys(eb, env, depth + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::Block(body) => collect_vardecl_tys(body, env, depth + 1),
            AstStmtKind::For { init, body, .. } => {
                if let Some(i) = init {
                    collect_vardecl_tys(core::slice::from_ref(i), env, depth + 1);
                }
                collect_vardecl_tys(body, env, depth + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    collect_vardecl_tys(&a.body, env, depth + 1);
                }
                if let Some(d) = default {
                    collect_vardecl_tys(d, env, depth + 1);
                }
            }
            _ => {}
        }
    }
}

fn rhs_struct_origin(
    rhs: &AstExpr,
    env: &FastMap<String, AstType>,
    view: &ProgramView,
    store: &TypeStore,
) -> Option<(TypeId, u64, bool)> {
    let p = peel(rhs);
    match &p.kind {
        AstExprKind::Var(n) => {
            let ty = env.get(n).unwrap_or(&p.ty);
            let (tid, sz) = struct_ptr_info(ty, store)?;
            let is_const = matches!(ty, AstType::Ptr { is_const: true, .. });
            Some((tid, sz, is_const))
        }
        AstExprKind::Global { addr, .. } => {
            if let Some((tid, sz)) = struct_ptr_info(&p.ty, store) {
                let is_const = matches!(p.ty, AstType::Ptr { is_const: true, .. });
                return Some((tid, sz, is_const));
            }
            for sym in view.symbols_at(*addr) {
                if let Some(stid) = sym.ty {
                    let ast_ty = type_id_to_ast(store, stid);
                    if let Some((tid, sz)) = struct_ptr_info(&ast_ty, store) {
                        let is_const = view
                            .segment_at(*addr)
                            .is_some_and(|s| !s.perms.contains(gndli_core::Perms::WRITE));
                        return Some((tid, sz, is_const));
                    }
                }
            }
            None
        }
        AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            arg,
        } => {
            if let AstExprKind::Index { base, .. } = &arg.kind {
                let bty = match &base.kind {
                    AstExprKind::Var(n) => env.get(n).unwrap_or(&base.ty),
                    _ => &base.ty,
                };
                if let Some((tid, sz)) = struct_ptr_info(bty, store) {
                    return Some((tid, sz, false));
                }
            }
            let (tid, sz) = struct_val_info(&arg.ty, store)?;
            Some((tid, sz, false))
        }
        _ => None,
    }
}

fn collect_explicit_cursors(
    stmts: &[AstStmt],
    env: &FastMap<String, AstType>,
    view: &ProgramView,
    store: &TypeStore,
    cursors: &mut FastMap<String, (TypeId, u64, bool)>,
    invalid: &mut FastSet<String>,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::VarDecl { var, init: Some(e) } => {
                if !invalid.contains(&var.name)
                    && !cursors.contains_key(&var.name)
                    && let Some(info) = rhs_struct_origin(e, env, view, store)
                {
                    cursors.insert(var.name.clone(), info);
                }
            }
            AstStmtKind::Assign { lhs, rhs } => {
                if let AstExprKind::Var(n) = &lhs.kind
                    && !invalid.contains(n)
                    && !cursors.contains_key(n)
                    && let Some(info) = rhs_struct_origin(rhs, env, view, store)
                {
                    cursors.insert(n.clone(), info);
                }
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                collect_explicit_cursors(then_body, env, view, store, cursors, invalid, depth + 1);
                if let Some(eb) = else_body {
                    collect_explicit_cursors(eb, env, view, store, cursors, invalid, depth + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::Block(body) => {
                collect_explicit_cursors(body, env, view, store, cursors, invalid, depth + 1);
            }
            AstStmtKind::For {
                init, step, body, ..
            } => {
                if let Some(i) = init {
                    collect_explicit_cursors(
                        core::slice::from_ref(i),
                        env,
                        view,
                        store,
                        cursors,
                        invalid,
                        depth + 1,
                    );
                }
                if let Some(st) = step {
                    collect_explicit_cursors(
                        core::slice::from_ref(st),
                        env,
                        view,
                        store,
                        cursors,
                        invalid,
                        depth + 1,
                    );
                }
                collect_explicit_cursors(body, env, view, store, cursors, invalid, depth + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    collect_explicit_cursors(
                        &a.body,
                        env,
                        view,
                        store,
                        cursors,
                        invalid,
                        depth + 1,
                    );
                }
                if let Some(d) = default {
                    collect_explicit_cursors(d, env, view, store, cursors, invalid, depth + 1);
                }
            }
            _ => {}
        }
    }
}

pub(crate) fn match_var_byte_off(e: &AstExpr) -> Option<(&str, u64)> {
    let p = peel(e);
    match &p.kind {
        AstExprKind::Var(n) => Some((n.as_str(), 0)),
        AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs,
            rhs,
        } => {
            if let AstExprKind::Var(n) = &peel(lhs).kind
                && let AstExprKind::IntLit(v) = peel(rhs).kind
            {
                Some((n.as_str(), u64::try_from(v).ok()?)) // HYGIENE: out-of-range offset ignored
            } else if let AstExprKind::Var(n) = &peel(rhs).kind
                && let AstExprKind::IntLit(v) = peel(lhs).kind
            {
                Some((n.as_str(), u64::try_from(v).ok()?)) // HYGIENE: out-of-range offset ignored
            } else {
                None
            }
        }
        _ => None,
    }
}

pub(crate) fn ptr_elem_bytes(ty: &AstType, ptr_bytes: u64) -> Option<u64> {
    match ty {
        AstType::Ptr { pointee, .. } | AstType::Array { elem: pointee, .. } => {
            if pointee.is_int_or_bool() || matches!(pointee.as_ref(), AstType::Float { .. }) {
                Some(u64::from(pointee.bit_width().clamp(8, 128) / 8))
            } else if pointee.is_ptr() {
                Some(ptr_bytes)
            } else {
                None
            }
        }
        AstType::Named { name, .. } if name == "const char *" || name == "char *" => Some(1),
        _ => None,
    }
}

struct RewriteCtx<'a> {
    cursors: &'a FastMap<String, (TypeId, u64, bool)>,
    env: &'a FastMap<String, AstType>,
    store: &'a TypeStore,
    ptr_bytes: u64,
}

fn try_rewrite_ptr_init(
    rhs: &mut AstExpr,
    expected: &AstType,
    cursors: &FastMap<String, (TypeId, u64, bool)>,
    store: &TypeStore,
    promoted: &mut FastSet<String>,
) -> bool {
    if let Some(repl) =
        crate::struct_promote_check::try_ptr_field_addr(rhs, expected, cursors, store, promoted)
    {
        *rhs = repl;
        return true;
    }
    if let AstType::Ptr { pointee, .. } = expected
        && let Some((cname, idx_e, stride, off)) = match_indexed_struct_addr(rhs)
        && let Some(&(tid, _, is_const)) = cursors.get(cname)
        && let Some(elem_expr) = resolve_indexed_array_field(
            &IndexedAccess {
                cname,
                tid,
                is_const,
                idx_e,
                stride,
                off,
                sz: 0,
                fallback_ty: pointee,
                origin: rhs.origin_addr,
            },
            store,
        )
    {
        promoted.insert(cname.to_string());
        *rhs = AstExpr::new(
            AstExprKind::Unary {
                op: AstUnaryOp::AddrOf,
                arg: Box::new(elem_expr),
            },
            expected.clone(),
            rhs.origin_addr,
        );
        return true;
    }
    false
}

fn rewrite_stmts(
    stmts: &mut [AstStmt],
    ctx: &RewriteCtx<'_>,
    promoted: &mut FastSet<String>,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                rewrite_expr(e, ctx, promoted, 0);
            }
            AstStmtKind::Assign { lhs, rhs } => {
                rewrite_expr(lhs, ctx, promoted, 0);
                let l_ty = match &lhs.kind {
                    AstExprKind::Var(n) => ctx.env.get(n).unwrap_or(&lhs.ty),
                    _ => &lhs.ty,
                };
                if !try_rewrite_ptr_init(rhs, l_ty, ctx.cursors, ctx.store, promoted) {
                    rewrite_expr(rhs, ctx, promoted, 0);
                }
            }
            AstStmtKind::VarDecl { var, init } => {
                if let Some(e) = init
                    && !try_rewrite_ptr_init(e, &var.ty, ctx.cursors, ctx.store, promoted)
                {
                    rewrite_expr(e, ctx, promoted, 0);
                }
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                rewrite_expr(cond, ctx, promoted, 0);
                rewrite_stmts(then_body, ctx, promoted, depth + 1);
                if let Some(eb) = else_body {
                    rewrite_stmts(eb, ctx, promoted, depth + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                rewrite_expr(cond, ctx, promoted, 0);
                rewrite_stmts(body, ctx, promoted, depth + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    rewrite_stmts(core::slice::from_mut(i), ctx, promoted, depth + 1);
                }
                if let Some(c) = cond {
                    rewrite_expr(c, ctx, promoted, 0);
                }
                if let Some(st) = step {
                    rewrite_stmts(core::slice::from_mut(st), ctx, promoted, depth + 1);
                }
                rewrite_stmts(body, ctx, promoted, depth + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                rewrite_expr(selector, ctx, promoted, 0);
                for a in arms {
                    rewrite_stmts(&mut a.body, ctx, promoted, depth + 1);
                }
                if let Some(d) = default {
                    rewrite_stmts(d, ctx, promoted, depth + 1);
                }
            }
            AstStmtKind::Block(b) => rewrite_stmts(b, ctx, promoted, depth + 1),
            _ => {}
        }
    }
}

fn find_array_field_at(store: &TypeStore, tid: TypeId, off: u64) -> Option<(String, AstType, u64)> {
    let rtid = store.resolve_typedefs(tid).unwrap_or(tid);
    let TypeDef::Struct { fields, .. } = store.get(rtid)? else {
        return None;
    };
    for f in fields {
        if f.offset != off || f.name.is_empty() {
            continue;
        }
        let fr = store.resolve_typedefs(f.ty).unwrap_or(f.ty);
        if let Some(TypeDef::Array { elem, .. }) = store.get(fr)
            && let Ok(Some(esz)) = store.size_of(*elem)
            && esz > 0
        {
            return Some((
                sanitize_c_ident(&f.name, "field"),
                type_id_to_ast(store, *elem),
                esz,
            ));
        }
    }
    None
}

fn make_cursor_base(
    name: &str,
    tid: TypeId,
    is_const: bool,
    store: &TypeStore,
    origin: Option<Address>,
) -> AstExpr {
    let sty = crate::display_refine::display_struct_ast_type(store, tid);
    let pty = if is_const {
        AstType::const_ptr(sty)
    } else {
        AstType::ptr(sty)
    };
    AstExpr::var(name.to_string(), pty, origin)
}

fn rewrite_expr(
    expr: &mut AstExpr,
    ctx: &RewriteCtx<'_>,
    promoted: &mut FastSet<String>,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    let cursors = ctx.cursors;
    let env = ctx.env;
    let store = ctx.store;
    let origin = expr.origin_addr;
    // 1. Dereference `*(T *)(cursor + off)` or `*(T *)&s` -> `cursor->field` / `s.field`.
    if let AstExprKind::Unary {
        op: AstUnaryOp::Deref,
        arg,
    } = &expr.kind
    {
        let sz = u32::from(expr.ty.bit_width() / 8);
        if sz > 0 {
            if let Some((cname, off)) = match_var_byte_off(arg)
                && let Some(&(tid, struct_sz, is_const)) = cursors.get(cname)
                && off < struct_sz
                && let Some((chain, fty)) = find_nested_struct_field(store, tid, off, sz, 0)
            {
                promoted.insert(cname.to_string());
                let base = make_cursor_base(cname, tid, is_const, store, origin);
                *expr = build_member_chain(base, &chain, &fty, &expr.ty, origin);
                return;
            }
            if let Some((cname, off)) = match_var_byte_off(arg)
                && let Some(&(tid, struct_sz, is_const)) = cursors.get(cname)
                && off < struct_sz
                && let Some(repl) = crate::display_refine::resolve_const_array_elem_field(
                    make_cursor_base(cname, tid, is_const, store, origin),
                    tid,
                    off,
                    sz,
                    &expr.ty,
                    store,
                    origin,
                )
            {
                promoted.insert(cname.to_string());
                *expr = repl;
                return;
            }
            if let Some((cname, off)) = match_var_byte_off(arg)
                && let Some(&(tid, struct_sz, is_const)) = cursors.get(cname)
                && off < struct_sz
                && let Some((fname, ety, _)) = find_array_field_at(store, tid, off)
                && u64::from(sz) <= 8
            {
                let rtid = store.resolve_typedefs(tid).unwrap_or(tid);
                if let Some(TypeDef::Struct { fields, .. }) = store.get(rtid)
                    && let Some(f) = fields.iter().find(|f| f.offset == off)
                    && let Ok(Some(fsz)) = store.size_of(f.ty)
                    && fsz == u64::from(sz)
                {
                    promoted.insert(cname.to_string());
                    let base = make_cursor_base(cname, tid, is_const, store, origin);
                    *expr = make_member_expr(base, fname, true, AstType::ptr(ety), origin);
                    return;
                }
            }
            // Indexed array-field access: `*(T *)(p + idx * stride + off)`.
            if let Some((cname, idx_e, stride, off)) = match_indexed_struct_addr(arg)
                && let Some(&(tid, _, is_const)) = cursors.get(cname)
                && let Some(repl) = resolve_indexed_array_field(
                    &IndexedAccess {
                        cname,
                        tid,
                        is_const,
                        idx_e,
                        stride,
                        off,
                        sz,
                        fallback_ty: &expr.ty,
                        origin,
                    },
                    store,
                )
            {
                promoted.insert(cname.to_string());
                *expr = repl;
                return;
            }
        }
    }

    // 2. Constant element index `cursor[k]` where `cursor` was typed `T *` (e.g. `uint32_t *`).
    if let AstExprKind::Index { base, index } = &expr.kind
        && let AstExprKind::Var(cname) = &base.kind
        && let AstExprKind::IntLit(k) = index.kind
        && let Some(eb) = ptr_elem_bytes(env.get(cname).unwrap_or(&base.ty), ctx.ptr_bytes)
        && let Ok(ku) = u64::try_from(k)
        && let Some(off) = ku.checked_mul(eb)
        && let Some(&(tid, struct_sz, is_const)) = cursors.get(cname)
        && off < struct_sz
        && let Some((chain, fty)) = find_nested_struct_field(store, tid, off, eb as u32, 0)
    {
        promoted.insert(cname.clone());
        let cbase = make_cursor_base(cname, tid, is_const, store, origin);
        *expr = build_member_chain(cbase, &chain, &fty, &expr.ty, origin);
        return;
    }

    if let AstExprKind::Index { base, index } = &expr.kind
        && let AstExprKind::Var(cname) = &peel(base).kind
        && !matches!(index.kind, AstExprKind::IntLit(_))
        && let Some(eb) = ptr_elem_bytes(&base.ty, ctx.ptr_bytes)
        && let Some(&(tid, _, is_const)) = cursors.get(cname)
        && let Some(repl) = resolve_indexed_array_field(
            &IndexedAccess {
                cname,
                tid,
                is_const,
                idx_e: index,
                stride: eb,
                off: 0,
                sz: eb as u32,
                fallback_ty: &expr.ty,
                origin,
            },
            store,
        )
    {
        promoted.insert(cname.clone());
        *expr = repl;
        return;
    }

    // 3. Array/scalar/indexed field-address casts `(T *)((uintptr_t)p + ...)` -> `p->arr` / `&p->f`.
    if let AstExprKind::Cast { target, expr: inn } = &expr.kind {
        let mut candidate = inn.as_ref().clone();
        if try_rewrite_ptr_init(&mut candidate, target, cursors, store, promoted) {
            *expr = candidate;
            return;
        }
    }

    // Recurse into children.
    match &mut expr.kind {
        AstExprKind::Member {
            base,
            field,
            is_arrow,
        } => {
            rewrite_expr(base, ctx, promoted, depth + 1);
            if *is_arrow
                && let AstExprKind::Unary {
                    op: AstUnaryOp::AddrOf,
                    arg: inner,
                } = &base.kind
            {
                let f = field.clone();
                let t = expr.ty.clone();
                *expr = make_member_expr(inner.as_ref().clone(), f, false, t, origin);
            }
        }
        AstExprKind::Unary { arg, .. } | AstExprKind::Cast { expr: arg, .. } => {
            rewrite_expr(arg, ctx, promoted, depth + 1);
        }
        AstExprKind::Binary { lhs, rhs, .. } => {
            rewrite_expr(lhs, ctx, promoted, depth + 1);
            rewrite_expr(rhs, ctx, promoted, depth + 1);
        }
        AstExprKind::Index { base, index } => {
            rewrite_expr(base, ctx, promoted, depth + 1);
            rewrite_expr(index, ctx, promoted, depth + 1);
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            rewrite_expr(cond, ctx, promoted, depth + 1);
            rewrite_expr(then_expr, ctx, promoted, depth + 1);
            rewrite_expr(else_expr, ctx, promoted, depth + 1);
        }
        AstExprKind::Call { callee, args, .. } => {
            rewrite_expr(callee, ctx, promoted, depth + 1);
            for a in args {
                rewrite_expr(a, ctx, promoted, depth + 1);
            }
        }
        _ => {}
    }
}

fn match_scaled_idx(e: &AstExpr) -> Option<(&AstExpr, u64)> {
    let p = peel(e);
    match &p.kind {
        AstExprKind::Binary {
            op: AstBinaryOp::Mul,
            lhs,
            rhs,
        } => {
            if let AstExprKind::IntLit(k) = peel(rhs).kind {
                Some((peel(lhs), u64::try_from(k).ok()?)) // HYGIENE: non-u64 stride ignored
            } else if let AstExprKind::IntLit(k) = peel(lhs).kind {
                Some((peel(rhs), u64::try_from(k).ok()?)) // HYGIENE: non-u64 stride ignored
            } else {
                None
            }
        }
        AstExprKind::Binary {
            op: AstBinaryOp::Shl,
            lhs,
            rhs,
        } => {
            if let AstExprKind::IntLit(k) = peel(rhs).kind
                && (1..=8).contains(&k)
            {
                Some((peel(lhs), 1u64 << k))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn match_indexed_struct_addr(expr: &AstExpr) -> Option<(&str, &AstExpr, u64, u64)> {
    let p = peel(expr);
    let AstExprKind::Binary {
        op: AstBinaryOp::Add,
        lhs,
        rhs,
    } = &p.kind
    else {
        return None;
    };
    let lp = peel(lhs);
    let rp = peel(rhs);
    if let AstExprKind::IntLit(c) = rp.kind
        && let Ok(off) = u64::try_from(c)
        && let Some((name, idx, stride, inner_off)) = match_indexed_struct_addr(lp)
    {
        return Some((name, idx, stride, inner_off.checked_add(off)?));
    }
    if let AstExprKind::Var(n) = &lp.kind
        && let Some((idx, stride)) = match_scaled_idx(rp)
    {
        return Some((n.as_str(), idx, stride, 0));
    }
    if let AstExprKind::Var(n) = &rp.kind
        && let Some((idx, stride)) = match_scaled_idx(lp)
    {
        return Some((n.as_str(), idx, stride, 0));
    }
    if let AstExprKind::Var(n) = &lp.kind
        && !matches!(rp.kind, AstExprKind::IntLit(_))
    {
        return Some((n.as_str(), rp, 1, 0));
    }
    if let AstExprKind::Var(n) = &rp.kind
        && !matches!(lp.kind, AstExprKind::IntLit(_))
    {
        return Some((n.as_str(), lp, 1, 0));
    }
    None
}

struct IndexedAccess<'a> {
    cname: &'a str,
    tid: TypeId,
    is_const: bool,
    idx_e: &'a AstExpr,
    stride: u64,
    off: u64,
    sz: u32,
    fallback_ty: &'a AstType,
    origin: Option<Address>,
}

fn resolve_indexed_array_field(acc: &IndexedAccess<'_>, store: &TypeStore) -> Option<AstExpr> {
    let IndexedAccess {
        cname,
        tid,
        is_const,
        idx_e,
        stride,
        off,
        sz,
        fallback_ty,
        origin,
    } = *acc;
    let rtid = store.resolve_typedefs(tid).unwrap_or(tid);
    let TypeDef::Struct { fields, .. } = store.get(rtid)? else {
        return None;
    };
    for f in fields {
        if f.offset > off || f.name.is_empty() {
            continue;
        }
        let fr = store.resolve_typedefs(f.ty).unwrap_or(f.ty);
        let Some(TypeDef::Array { elem, len }) = store.get(fr) else {
            continue;
        };
        let Ok(Some(esz)) = store.size_of(*elem) else {
            continue;
        };
        if esz == 0 || !stride.is_multiple_of(esz) {
            continue;
        }
        if *len > 0 && off >= f.offset.saturating_add(len.saturating_mul(esz)) {
            continue;
        }
        let mul = stride / esz;
        let rel = off - f.offset;
        let k = rel / esz;
        let rem = rel % esz;
        let mut index_expr = idx_e.clone();
        if mul > 1 {
            index_expr = AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::Mul,
                    lhs: Box::new(index_expr),
                    rhs: Box::new(AstExpr::int_lit(u128::from(mul), 64, false, origin)),
                },
                AstType::uint(64),
                origin,
            );
        }
        if k > 0 {
            index_expr = AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::Add,
                    lhs: Box::new(index_expr),
                    rhs: Box::new(AstExpr::int_lit(u128::from(k), 64, false, origin)),
                },
                AstType::uint(64),
                origin,
            );
        }
        let base = make_cursor_base(cname, tid, is_const, store, origin);
        let arr_ty = type_id_to_ast(store, fr);
        let ety = type_id_to_ast(store, *elem);
        let arr_mem = make_member_expr(
            base,
            sanitize_c_ident(&f.name, "field"),
            true,
            arr_ty,
            origin,
        );
        let elem_expr = AstExpr::new(
            AstExprKind::Index {
                base: Box::new(arr_mem),
                index: Box::new(index_expr),
            },
            ety.clone(),
            origin,
        );
        if rem == 0
            && (sz == 0
                && (crate::print_c_fmt::format_c_type(fallback_ty)
                    == crate::print_c_fmt::format_c_type(&ety)
                    || matches!(
                        (fallback_ty, &ety),
                        (AstType::Int { bits: a, .. }, AstType::Int { bits: b, .. }) if a == b
                    ))
                || esz == u64::from(sz))
        {
            return Some(elem_expr);
        }
        if sz == 0 {
            continue;
        }
        if let Some((chain, fty)) = find_nested_struct_field(store, *elem, rem, sz, 0) {
            let mut cur = elem_expr;
            for (i, fname) in chain.iter().enumerate() {
                let is_last = i + 1 == chain.len();
                let step_ty = if is_last {
                    if fty == AstType::Void {
                        fallback_ty.clone()
                    } else {
                        fty.clone()
                    }
                } else {
                    AstType::Void
                };
                cur = make_member_expr(cur, fname.clone(), false, step_ty, origin);
            }
            return Some(cur);
        }
    }
    None
}
