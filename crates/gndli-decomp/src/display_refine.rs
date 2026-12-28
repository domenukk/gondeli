// SPDX-License-Identifier: MIT OR Apache-2.0
//! Display-only structural refinement passes for [`crate::pipeline`].
//!
//! Runs strictly on the display AST clone (leaving `out.ast` untouched for compilable TU export):
//! - `memset` / `memcpy` / `memmove` return-alias forwarding (`p2 = memset(p, ...)` -> reuse `p`).
//! - Same-size sign-agnostic deref-of-address simplification (`*(uint16_t *)&t.samples[i]`).
//! - Flow-sensitive prefix struct-cursor promotion before first reassignment (e.g. `ctx->buf`).
//! - Single-def trivial display alias elimination (`p = &x`, `p = arr`, `y = x`).
//! - Pointer-only `uint64_t` local typing and 32-bit-only `uint64_t` local narrowing.
//! - Shared compact AST traversal helpers and anonymous-struct display naming.

use std::collections::BTreeSet;

use gndli_core::{
    Address, FastMap, FastSet, ProgramView, TypeDef, TypeId, TypeStore, new_fast_map,
};

use crate::ast::{
    AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp, MAX_AST_DEPTH,
    sanitize_c_ident,
};
use crate::export_types::type_id_to_ast;
use crate::lower_fields::make_member_expr;

/// Peel all wrapping `AstExprKind::Cast` nodes.
pub(crate) fn peel_casts(mut e: &AstExpr) -> &AstExpr {
    while let AstExprKind::Cast { expr: inn, .. } = &e.kind {
        e = inn;
    }
    e
}

/// Visit every immediate child expression of `e` in preorder/postorder via `f`.
pub(crate) fn for_each_child_expr(e: &AstExpr, f: &mut dyn FnMut(&AstExpr)) {
    match &e.kind {
        AstExprKind::Unary { arg, .. }
        | AstExprKind::Cast { expr: arg, .. }
        | AstExprKind::Member { base: arg, .. } => f(arg),
        AstExprKind::Binary { lhs, rhs, .. }
        | AstExprKind::Index {
            base: lhs,
            index: rhs,
        } => {
            f(lhs);
            f(rhs);
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            f(cond);
            f(then_expr);
            f(else_expr);
        }
        AstExprKind::Call { callee, args, .. } => {
            f(callee);
            for a in args {
                f(a);
            }
        }
        _ => {}
    }
}

/// Mutably visit every immediate child expression of `e`.
pub(crate) fn for_each_child_expr_mut(e: &mut AstExpr, f: &mut dyn FnMut(&mut AstExpr)) {
    match &mut e.kind {
        AstExprKind::Unary { arg, .. }
        | AstExprKind::Cast { expr: arg, .. }
        | AstExprKind::Member { base: arg, .. } => f(arg),
        AstExprKind::Binary { lhs, rhs, .. }
        | AstExprKind::Index {
            base: lhs,
            index: rhs,
        } => {
            f(lhs);
            f(rhs);
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            f(cond);
            f(then_expr);
            f(else_expr);
        }
        AstExprKind::Call { callee, args, .. } => {
            f(callee);
            for a in args {
                f(a);
            }
        }
        _ => {}
    }
}

/// Recursively visit every top-level expression attached to statements in `stmts`.
pub(crate) fn walk_stmt_exprs(stmts: &[AstStmt], d: usize, f: &mut dyn FnMut(&AstExpr)) {
    if d > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => f(e),
            AstStmtKind::Assign { lhs, rhs } => {
                f(lhs);
                f(rhs);
            }
            AstStmtKind::VarDecl { init: Some(e), .. } => f(e),
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                f(cond);
                walk_stmt_exprs(then_body, d + 1, f);
                if let Some(eb) = else_body {
                    walk_stmt_exprs(eb, d + 1, f);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                f(cond);
                walk_stmt_exprs(body, d + 1, f);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    walk_stmt_exprs(core::slice::from_ref(i), d + 1, f);
                }
                if let Some(c) = cond {
                    f(c);
                }
                if let Some(st) = step {
                    walk_stmt_exprs(core::slice::from_ref(st), d + 1, f);
                }
                walk_stmt_exprs(body, d + 1, f);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                f(selector);
                for a in arms {
                    walk_stmt_exprs(&a.body, d + 1, f);
                }
                if let Some(df) = default {
                    walk_stmt_exprs(df, d + 1, f);
                }
            }
            AstStmtKind::Block(b) => walk_stmt_exprs(b, d + 1, f),
            _ => {}
        }
    }
}

/// Mutably visit every top-level expression attached to statements in `stmts` (`(expr, is_lhs)`).
pub(crate) fn walk_stmt_exprs_mut(
    stmts: &mut [AstStmt],
    d: usize,
    f: &mut dyn FnMut(&mut AstExpr, bool),
) {
    if d > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => f(e, false),
            AstStmtKind::Assign { lhs, rhs } => {
                f(lhs, true);
                f(rhs, false);
            }
            AstStmtKind::VarDecl { init: Some(e), .. } => f(e, false),
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                f(cond, false);
                walk_stmt_exprs_mut(then_body, d + 1, f);
                if let Some(eb) = else_body {
                    walk_stmt_exprs_mut(eb, d + 1, f);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                f(cond, false);
                walk_stmt_exprs_mut(body, d + 1, f);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    walk_stmt_exprs_mut(core::slice::from_mut(i), d + 1, f);
                }
                if let Some(c) = cond {
                    f(c, false);
                }
                if let Some(st) = step {
                    walk_stmt_exprs_mut(core::slice::from_mut(st), d + 1, f);
                }
                walk_stmt_exprs_mut(body, d + 1, f);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                f(selector, false);
                for a in arms {
                    walk_stmt_exprs_mut(&mut a.body, d + 1, f);
                }
                if let Some(df) = default {
                    walk_stmt_exprs_mut(df, d + 1, f);
                }
            }
            AstStmtKind::Block(b) => walk_stmt_exprs_mut(b, d + 1, f),
            _ => {}
        }
    }
}

/// Recursively visit every statement node in `stmts` in preorder.
pub(crate) fn walk_stmts(stmts: &[AstStmt], d: usize, f: &mut dyn FnMut(&AstStmt)) {
    if d > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        f(s);
        match &s.kind {
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                walk_stmts(then_body, d + 1, f);
                if let Some(eb) = else_body {
                    walk_stmts(eb, d + 1, f);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::Block(body) => walk_stmts(body, d + 1, f),
            AstStmtKind::For {
                init, step, body, ..
            } => {
                if let Some(i) = init {
                    walk_stmts(core::slice::from_ref(i), d + 1, f);
                }
                if let Some(st) = step {
                    walk_stmts(core::slice::from_ref(st), d + 1, f);
                }
                walk_stmts(body, d + 1, f);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    walk_stmts(&a.body, d + 1, f);
                }
                if let Some(df) = default {
                    walk_stmts(df, d + 1, f);
                }
            }
            _ => {}
        }
    }
}

/// Mutably visit every statement node in `stmts` in preorder.
pub(crate) fn walk_stmts_mut(stmts: &mut [AstStmt], d: usize, f: &mut dyn FnMut(&mut AstStmt)) {
    if d > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        f(s);
        match &mut s.kind {
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                walk_stmts_mut(then_body, d + 1, f);
                if let Some(eb) = else_body {
                    walk_stmts_mut(eb, d + 1, f);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::Block(body) => walk_stmts_mut(body, d + 1, f),
            AstStmtKind::For {
                init, step, body, ..
            } => {
                if let Some(i) = init {
                    walk_stmts_mut(core::slice::from_mut(i), d + 1, f);
                }
                if let Some(st) = step {
                    walk_stmts_mut(core::slice::from_mut(st), d + 1, f);
                }
                walk_stmts_mut(body, d + 1, f);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    walk_stmts_mut(&mut a.body, d + 1, f);
                }
                if let Some(df) = default {
                    walk_stmts_mut(df, d + 1, f);
                }
            }
            _ => {}
        }
    }
}

/// Return a display-safe `AstType` for `tid`, replacing anonymous struct names with
/// `anon_struct_<id>` (never embedding tool-identifying prefixes).
pub(crate) fn display_struct_ast_type(store: &TypeStore, tid: TypeId) -> AstType {
    let rtid = store.resolve_typedefs(tid).unwrap_or(tid);
    if let Some(TypeDef::Struct { name, .. }) = store.get(rtid)
        && name.is_empty()
        && crate::export_types::typedef_alias_for_anon(store, rtid).is_none()
    {
        return AstType::Named {
            kind: "struct".to_string(),
            name: format!("anon_struct_{}", rtid.0),
            type_id: Some(rtid),
        };
    }
    type_id_to_ast(store, rtid)
}

pub(crate) use crate::display_slots::{
    VarStats, collect_var_stats, resolve_const_array_elem_field,
};

/// Run pre-struct-promotion display refinements.
pub(crate) fn refine_display_pre_struct(func: &mut AstFunc, view: &ProgramView) {
    let ptr_bits = view
        .default_space()
        .map_or(64u16, |s| u16::from(s.addr_bytes.clamp(4, 8)) * 8);
    forward_mem_return_aliases(func);
    crate::display_slots::promote_call_site_stack_slots(func, view);
    simplify_deref_addr(func);
    crate::display_idioms::refine_idioms_pre_struct(func, view);
    crate::display_expr_extra::inline_local_field_ptr_aliases(func, ptr_bits);
    crate::display_ptr_opt::refine_ptr_pre_struct(func, view);
}

/// Run post-struct-promotion display refinements.
pub(crate) fn refine_display_post_struct(func: &mut AstFunc, view: &ProgramView) {
    let ptr_bytes = view
        .default_space()
        .map_or(8u64, |s| u64::from(s.addr_bytes.max(1)));
    simplify_deref_addr(func);
    promote_prefix_struct_params(func, view);
    propagate_trivial_display_aliases(func);
    simplify_deref_addr(func);
    if view.endian() == gndli_core::Endianness::Little
        && crate::display_ptr_opt::ast_within_depth(&func.body)
    {
        crate::display_pair_opt::fold_split_u64_pairs(
            func,
            (ptr_bytes.clamp(4, 8) * 8) as u16,
            view.endian(),
        );
    }
    crate::display_type_opt::retype_ptr_only_int_locals(func, view);
    narrow_u32_in_u64_locals(func);
    crate::display_type_opt::refine_display_types(func);
    crate::display_idioms::refine_idioms_post_struct(func, view);
    crate::display_ptr_opt::refine_ptr_post_struct(func, view);
    crate::display_spill_promote::promote_stack_frame_spills(func, ptr_bytes);
    crate::display_align_opt::drop_redundant_zero_init_array_stores(func, ptr_bytes);
    propagate_trivial_display_aliases(func);
    crate::display_type_opt::retype_ptr_only_int_locals(func, view);
    crate::display_bias_opt::run_bias_and_pair_opts(func, view);
    crate::display_expr_extra::run_extra_display_cleanups(func, view);
    crate::display_w12_div::run_display_div_and_lit_opts(func);
    crate::display_w12::run_display_w12_cleanups(func, view);
    simplify_deref_addr(func);
    let mut used = BTreeSet::new();
    crate::ast_cleanup::collect_used_vars_stmts(&func.body, &mut used, 0);
    func.locals.retain(|v| used.contains(&v.name));
}

fn forward_mem_return_aliases(func: &mut AstFunc) {
    let stats = collect_var_stats(func);
    let mut aliases: FastMap<String, AstExpr> = new_fast_map();
    for s in &func.body {
        let (lhs_name, rhs) = match &s.kind {
            AstStmtKind::VarDecl { var, init: Some(e) } => (var.name.as_str(), e),
            AstStmtKind::Assign { lhs, rhs } => match &lhs.kind {
                AstExprKind::Var(n) => (n.as_str(), rhs),
                _ => continue,
            },
            _ => continue,
        };
        if stats
            .get(lhs_name)
            .is_none_or(|st| st.is_param || st.addr_taken || st.defs != 1)
        {
            continue;
        }
        let AstExprKind::Call { callee, args, .. } = &peel_casts(rhs).kind else {
            continue;
        };
        let is_mem = matches!(
            &callee.kind,
            AstExprKind::Global { name, .. } if matches!(name.as_str(), "memset" | "memcpy" | "memmove")
        );
        if !is_mem || args.len() != 3 {
            continue;
        }
        let dst = peel_casts(&args[0]);
        let AstExprKind::Var(dst_name) = &dst.kind else {
            continue;
        };
        let dst_ok = stats
            .get(dst_name)
            .is_some_and(VarStats::is_immutable_after_def);
        if dst_ok
            && dst_name != lhs_name
            && (dst.ty.is_ptr() || matches!(dst.ty, AstType::Array { .. }))
        {
            aliases.insert(lhs_name.to_string(), dst.clone());
        }
    }
    if aliases.is_empty() {
        return;
    }
    for s in &mut func.body {
        let addr = s.origin_addr;
        let call_only = match &s.kind {
            AstStmtKind::VarDecl { var, init: Some(e) } if aliases.contains_key(&var.name) => {
                Some(peel_casts(e).clone())
            }
            AstStmtKind::Assign { lhs, rhs } if matches!(&lhs.kind, AstExprKind::Var(n) if aliases.contains_key(n)) => {
                Some(peel_casts(rhs).clone())
            }
            _ => None,
        };
        if let Some(call_e) = call_only {
            *s = AstStmt::new(AstStmtKind::Expr(call_e), addr);
            continue;
        }
        subst_vars_in_stmts(core::slice::from_mut(s), &aliases);
    }
    func.locals.retain(|v| !aliases.contains_key(&v.name));
}

pub(crate) fn simplify_deref_addr(func: &mut AstFunc) {
    let cenv = crate::display_type_opt::collect_consistent_env(func);
    fn rewrite(e: &mut AstExpr, cenv: &FastMap<String, AstType>, is_lhs: bool, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        let origin = e.origin_addr;
        match &mut e.kind {
            AstExprKind::Unary {
                op: AstUnaryOp::AddrOf,
                arg,
            } => rewrite(arg, cenv, true, d + 1),
            AstExprKind::Member {
                base,
                is_arrow: false,
                ..
            } => rewrite(base, cenv, is_lhs, d + 1),
            AstExprKind::Index { base, index } => {
                rewrite(base, cenv, is_lhs, d + 1);
                rewrite(index, cenv, false, d + 1);
            }
            _ => for_each_child_expr_mut(e, &mut |c| rewrite(c, cenv, false, d + 1)),
        }
        match &e.kind {
            AstExprKind::Unary {
                op: AstUnaryOp::Deref,
                arg,
            } => {
                if !is_lhs
                    && let AstExprKind::Cast {
                        target:
                            AstType::Ptr {
                                pointee: tp,
                                is_const: false,
                            },
                        expr: inn,
                    } = &arg.kind
                {
                    let inn_decl_ty = match &inn.kind {
                        AstExprKind::Var(n) => cenv.get(n),
                        _ => Some(&inn.ty),
                    };
                    if let Some(AstType::Ptr {
                        pointee: ip,
                        is_const: true,
                    }) = inn_decl_ty
                        && ip == tp
                    {
                        let inner_clone = inn.as_ref().clone();
                        *e = AstExpr::new(
                            AstExprKind::Unary {
                                op: AstUnaryOp::Deref,
                                arg: Box::new(inner_clone),
                            },
                            e.ty.clone(),
                            origin,
                        );
                        return;
                    }
                }
                if let AstExprKind::Unary {
                    op: AstUnaryOp::AddrOf,
                    arg: target,
                } = &peel_casts(arg).kind
                {
                    let same_w = |a: &AstType, b: &AstType| {
                        a == b
                            || matches!(
                                (a, b),
                                (AstType::Int { bits: x, .. }, AstType::Int { bits: y, .. }) if x == y
                            )
                    };
                    if same_w(&target.ty, &e.ty) {
                        let keep = target.as_ref().clone();
                        *e = if !is_lhs && keep.ty != e.ty {
                            AstExpr::new(
                                AstExprKind::Cast {
                                    target: e.ty.clone(),
                                    expr: Box::new(keep),
                                },
                                e.ty.clone(),
                                origin,
                            )
                        } else {
                            keep
                        };
                    } else if let AstType::Array { elem, .. } = &target.ty
                        && same_w(elem, &e.ty)
                    {
                        let ix = AstExpr::new(
                            AstExprKind::Index {
                                base: target.clone(),
                                index: Box::new(AstExpr::int_lit(0, 64, false, origin)),
                            },
                            elem.as_ref().clone(),
                            origin,
                        );
                        *e = if !is_lhs && elem.as_ref() != &e.ty {
                            AstExpr::new(
                                AstExprKind::Cast {
                                    target: e.ty.clone(),
                                    expr: Box::new(ix),
                                },
                                e.ty.clone(),
                                origin,
                            )
                        } else {
                            ix
                        };
                    }
                }
            }
            AstExprKind::Cast { target, expr: inn } => {
                let drop = (target.is_ptr() && target == &inn.ty)
                    || matches!((target, &inn.ty), (AstType::Ptr { pointee: tp, .. }, AstType::Array { elem, .. }) if tp == elem);
                if drop {
                    *e = inn.as_ref().clone();
                }
            }
            AstExprKind::Member {
                base,
                field,
                is_arrow: true,
            } => {
                if let AstExprKind::Unary {
                    op: AstUnaryOp::AddrOf,
                    arg: inn,
                } = &base.kind
                    && !inn.ty.is_ptr()
                {
                    *e = make_member_expr(
                        inn.as_ref().clone(),
                        field.clone(),
                        false,
                        e.ty.clone(),
                        origin,
                    );
                } else if let AstExprKind::Cast { target, expr: ci } = &base.kind
                    && let AstExprKind::Unary {
                        op: AstUnaryOp::AddrOf,
                        arg: inn,
                    } = &ci.kind
                    && !inn.ty.is_ptr()
                    && matches!(target, AstType::Ptr { pointee, .. } if pointee.as_ref() == &inn.ty)
                {
                    *e = make_member_expr(
                        inn.as_ref().clone(),
                        field.clone(),
                        false,
                        e.ty.clone(),
                        origin,
                    );
                }
            }
            _ => {}
        }
    }
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, is_lhs| {
        rewrite(e, &cenv, is_lhs, 0);
    });
}

fn promote_prefix_struct_params(func: &mut AstFunc, view: &ProgramView) {
    let store = view.types();
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let mut params: FastMap<String, (TypeId, bool)> = new_fast_map();
    for p in &func.params {
        if !addr_taken.contains(&p.name)
            && let Some((tid, _)) = crate::struct_promote::struct_ptr_info(&p.ty, store)
        {
            params.insert(
                p.name.clone(),
                (tid, matches!(p.ty, AstType::Ptr { is_const: true, .. })),
            );
        }
    }
    if params.is_empty() {
        return;
    }
    fn try_arr_ptr(
        inn: &AstExpr,
        target: &AstType,
        params: &FastMap<String, (TypeId, bool)>,
        store: &TypeStore,
        origin: Option<Address>,
    ) -> Option<AstExpr> {
        let AstType::Ptr { pointee, .. } = target else {
            return None;
        };
        let (cname, off) = crate::struct_promote::match_var_byte_off(inn)?;
        let &(tid, is_const) = params.get(cname)?;
        let TypeDef::Struct { fields, .. } = store.get(tid)? else {
            return None;
        };
        for f in fields {
            if f.offset != off || f.name.is_empty() {
                continue;
            }
            let fr = store.resolve_typedefs(f.ty).unwrap_or(f.ty);
            if let Some(TypeDef::Array { elem, .. }) = store.get(fr) {
                let ety = type_id_to_ast(store, *elem);
                let compat = crate::print_c_fmt::format_c_type(pointee)
                    == crate::print_c_fmt::format_c_type(&ety)
                    || matches!(
                        (pointee.as_ref(), &ety),
                        (AstType::Int { bits: a, .. }, AstType::Int { bits: b, .. }) if a == b
                    );
                if compat {
                    let sty = display_struct_ast_type(store, tid);
                    let pty = if is_const {
                        AstType::const_ptr(sty)
                    } else {
                        AstType::ptr(sty)
                    };
                    return Some(make_member_expr(
                        AstExpr::var(cname.to_string(), pty, origin),
                        sanitize_c_ident(&f.name, "field"),
                        true,
                        target.clone(),
                        origin,
                    ));
                }
            }
        }
        None
    }
    fn rewrite_e(
        e: &mut AstExpr,
        params: &FastMap<String, (TypeId, bool)>,
        store: &TypeStore,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        let origin = e.origin_addr;
        if let AstExprKind::Cast { target, expr: inn } = &e.kind
            && let Some(repl) = try_arr_ptr(inn, target, params, store, origin)
        {
            *e = repl;
            return;
        }
        for_each_child_expr_mut(e, &mut |c| rewrite_e(c, params, store, d + 1));
    }
    for s in &mut func.body {
        if matches!(s.kind, AstStmtKind::Label(_)) {
            break;
        }
        let mut writes: FastSet<String> = gndli_core::new_fast_set();
        walk_stmts(core::slice::from_ref(s), 0, &mut |st| {
            if let AstStmtKind::Assign { lhs, .. } = &st.kind
                && let AstExprKind::Var(n) = &lhs.kind
            {
                writes.insert(n.clone());
            }
        });
        params.retain(|k, _| !writes.contains(k));
        if params.is_empty() {
            break;
        }
        walk_stmts_mut(core::slice::from_mut(s), 0, &mut |st| match &mut st.kind {
            AstStmtKind::VarDecl { var, init: Some(e) } => {
                if let Some(repl) = try_arr_ptr(e, &var.ty, &params, store, e.origin_addr) {
                    *e = repl;
                }
            }
            AstStmtKind::Assign { lhs, rhs } => {
                if let Some(repl) = try_arr_ptr(rhs, &lhs.ty, &params, store, rhs.origin_addr) {
                    *rhs = repl;
                }
            }
            _ => {}
        });
        walk_stmt_exprs_mut(core::slice::from_mut(s), 0, &mut |e, _| {
            rewrite_e(e, &params, store, 0);
        });
    }
}

fn propagate_trivial_display_aliases(func: &mut AstFunc) {
    let stats = collect_var_stats(func);
    let mut decl_tys: FastMap<String, AstType> = new_fast_map();
    for v in func.params.iter().chain(func.locals.iter()) {
        decl_tys.insert(v.name.clone(), v.ty.clone());
    }
    walk_stmts(&func.body, 0, &mut |s| {
        if let AstStmtKind::VarDecl { var, .. } = &s.kind {
            decl_tys
                .entry(var.name.clone())
                .or_insert_with(|| var.ty.clone());
        }
    });
    let mut aliases: FastMap<String, AstExpr> = new_fast_map();
    walk_stmts(&func.body, 0, &mut |s| {
        let AstStmtKind::VarDecl { var, init: Some(e) } = &s.kind else {
            return;
        };
        if !stats
            .get(&var.name)
            .is_some_and(|st| !st.is_param && !st.addr_taken && st.defs == 1)
        {
            return;
        }
        let p = peel_casts(e);
        match &p.kind {
            AstExprKind::Unary {
                op: AstUnaryOp::AddrOf,
                arg,
            } if var.ty == p.ty
                && (matches!(&arg.kind, AstExprKind::Var(_))
                    || matches!(
                        &arg.kind,
                        AstExprKind::Member { base, is_arrow: true, .. }
                            if matches!(&base.kind, AstExprKind::Var(bn) if stats.get(bn).is_some_and(VarStats::is_immutable_after_def))
                    )) =>
            {
                aliases.insert(var.name.clone(), p.clone());
            }
            AstExprKind::Var(src) if src != &var.name => {
                let src_ty = decl_tys.get(src).unwrap_or(&p.ty);
                let arr_decay = matches!(
                    (src_ty, &var.ty),
                    (AstType::Array { elem, .. }, AstType::Ptr { pointee, .. }) if elem == pointee
                );
                let immut = stats.get(src).is_some_and(VarStats::is_immutable_after_def);
                if arr_decay
                    || (immut && src_ty == &var.ty && !matches!(e.kind, AstExprKind::Cast { .. }))
                {
                    aliases.insert(var.name.clone(), p.clone());
                }
            }
            _ => {}
        }
    });
    if aliases.is_empty() {
        return;
    }
    let keys: Vec<String> = aliases.keys().cloned().collect();
    for k in keys {
        let mut cur = aliases[&k].clone();
        for _ in 0..4 {
            if let AstExprKind::Var(ref next) = cur.kind
                && next != &k
                && let Some(nv) = aliases.get(next)
            {
                cur = nv.clone();
            } else {
                break;
            }
        }
        aliases.insert(k, cur);
    }
    fn apply(stmts: &mut Vec<AstStmt>, aliases: &FastMap<String, AstExpr>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        let mut active: FastMap<String, AstExpr> = new_fast_map();
        let old = core::mem::take(stmts);
        for mut s in old {
            if !active.is_empty() {
                subst_vars_in_stmts(core::slice::from_mut(&mut s), &active);
            }
            if let AstStmtKind::VarDecl { ref var, .. } = s.kind
                && let Some(repl) = aliases.get(&var.name)
            {
                active.insert(var.name.clone(), repl.clone());
                continue;
            }
            match &mut s.kind {
                AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    apply(then_body, aliases, d + 1);
                    if let Some(eb) = else_body {
                        apply(eb, aliases, d + 1);
                    }
                }
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::For { body, .. }
                | AstStmtKind::Block(body) => apply(body, aliases, d + 1),
                AstStmtKind::Switch { arms, default, .. } => {
                    for a in arms {
                        apply(&mut a.body, aliases, d + 1);
                    }
                    if let Some(df) = default {
                        apply(df, aliases, d + 1);
                    }
                }
                _ => {}
            }
            stmts.push(s);
        }
    }
    apply(&mut func.body, &aliases, 0);
}

pub(crate) fn retype_vars_and_strip_casts(func: &mut AstFunc, tys: &FastMap<String, AstType>) {
    for l in &mut func.locals {
        if let Some(t) = tys.get(&l.name) {
            l.ty = t.clone();
        }
    }
    fn rewrite_e(e: &mut AstExpr, tys: &FastMap<String, AstType>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        if let AstExprKind::Var(n) = &e.kind
            && let Some(t) = tys.get(n)
        {
            e.ty = t.clone();
            return;
        }
        for_each_child_expr_mut(e, &mut |c| rewrite_e(c, tys, d + 1));
    }
    walk_stmts_mut(&mut func.body, 0, &mut |s| match &mut s.kind {
        AstStmtKind::VarDecl { var, init } => {
            if let Some(t) = tys.get(&var.name) {
                var.ty = t.clone();
                if let Some(e) = init {
                    *e = peel_casts(e).clone();
                }
            }
        }
        AstStmtKind::Assign { lhs, rhs } => {
            if let AstExprKind::Var(n) = &lhs.kind
                && tys.contains_key(n)
            {
                *rhs = peel_casts(rhs).clone();
            }
        }
        _ => {}
    });
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, _| rewrite_e(e, tys, 0));
}

fn narrow_u32_in_u64_locals(func: &mut AstFunc) {
    if !crate::display_ptr_opt::ast_within_depth(&func.body) {
        return;
    }
    let cenv = crate::display_type_opt::collect_consistent_env(func);
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let params: FastSet<String> = func.params.iter().map(|p| p.name.clone()).collect();
    let cands: FastSet<String> = cenv
        .iter()
        .filter(|(n, ty)| {
            !params.contains(*n) && !addr_taken.contains(*n) && **ty == AstType::uint(64)
        })
        .map(|(n, _)| n.clone())
        .collect();
    if cands.is_empty() {
        return;
    }
    let mut bad: FastSet<String> = gndli_core::new_fast_set();
    let mut seen: FastSet<String> = gndli_core::new_fast_set();
    let is_u32_val = |e: &AstExpr| match &e.kind {
        AstExprKind::IntLit(v) => {
            !matches!(e.ty, AstType::Int { signed: true, .. }) && *v <= u128::from(u32::MAX)
        }
        AstExprKind::BoolLit(_) => true,
        AstExprKind::Var(n) => matches!(
            cenv.get(n),
            Some(AstType::Int { signed: false, bits }) if *bits <= 32
        ),
        _ => matches!(e.ty, AstType::Int { signed: false, bits } if bits <= 32),
    };
    struct NarrowCtx<'a> {
        cands: &'a FastSet<String>,
        cenv: &'a FastMap<String, AstType>,
    }
    fn operand_ok(e: &AstExpr, cenv: &FastMap<String, AstType>, arith: bool) -> bool {
        let ty = match &e.kind {
            AstExprKind::Var(n) => cenv.get(n).filter(|t| *t == &e.ty),
            _ => Some(&e.ty),
        };
        let Some(t) = ty else { return false };
        !t.is_ptr()
            && t.is_int_or_bool()
            && !(arith && matches!(t, AstType::Int { signed: true, bits } if *bits > 32))
    }
    fn check(
        e: &AstExpr,
        ctx: &NarrowCtx<'_>,
        bad: &mut FastSet<String>,
        seen: &mut FastSet<String>,
        ok: bool,
        in_bool: bool,
        d: usize,
    ) {
        use crate::ast::AstBinaryOp;
        if d > MAX_AST_DEPTH {
            bad.extend(ctx.cands.iter().cloned());
            return;
        }
        match &e.kind {
            AstExprKind::Var(n) if ctx.cands.contains(n) => {
                if ok {
                    seen.insert(n.clone());
                } else {
                    bad.insert(n.clone());
                }
            }
            AstExprKind::Cast { target, expr: inn } => {
                let narrow = matches!(target, AstType::Int { bits, .. } if *bits <= 32);
                check(inn, ctx, bad, seen, narrow, false, d + 1);
            }
            AstExprKind::Unary {
                op: AstUnaryOp::LogNot,
                arg,
            } => check(arg, ctx, bad, seen, false, true, d + 1),
            AstExprKind::Binary {
                op: AstBinaryOp::LogAnd | AstBinaryOp::LogOr,
                lhs,
                rhs,
            } => {
                check(lhs, ctx, bad, seen, false, true, d + 1);
                check(rhs, ctx, bad, seen, false, true, d + 1);
            }
            AstExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                check(cond, ctx, bad, seen, false, true, d + 1);
                check(then_expr, ctx, bad, seen, false, false, d + 1);
                check(else_expr, ctx, bad, seen, false, false, d + 1);
            }
            AstExprKind::Binary {
                op: AstBinaryOp::BitAnd,
                lhs,
                rhs,
            } => {
                let r_mask = crate::display_struct_stores::is_nonneg_int_mask_within(rhs, 32);
                let l_mask = crate::display_struct_stores::is_nonneg_int_mask_within(lhs, 32);
                check(lhs, ctx, bad, seen, ok || (in_bool && r_mask), false, d + 1);
                check(rhs, ctx, bad, seen, ok || (in_bool && l_mask), false, d + 1);
            }
            AstExprKind::Binary {
                op:
                    op @ (AstBinaryOp::Add
                    | AstBinaryOp::Sub
                    | AstBinaryOp::Mul
                    | AstBinaryOp::BitOr
                    | AstBinaryOp::BitXor),
                lhs,
                rhs,
            } if ok => {
                let arith = matches!(op, AstBinaryOp::Add | AstBinaryOp::Sub | AstBinaryOp::Mul);
                let both_ok = operand_ok(lhs, ctx.cenv, arith) && operand_ok(rhs, ctx.cenv, arith);
                check(lhs, ctx, bad, seen, both_ok, false, d + 1);
                check(rhs, ctx, bad, seen, both_ok, false, d + 1);
            }
            AstExprKind::Binary {
                op: AstBinaryOp::Shl,
                lhs,
                rhs,
            } if ok && matches!(rhs.kind, AstExprKind::IntLit(k) if k < 32) => {
                check(lhs, ctx, bad, seen, true, false, d + 1);
            }
            _ => for_each_child_expr(e, &mut |c| check(c, ctx, bad, seen, false, false, d + 1)),
        }
    }
    let nctx = NarrowCtx {
        cands: &cands,
        cenv: &cenv,
    };
    walk_stmts(&func.body, 0, &mut |s| match &s.kind {
        AstStmtKind::VarDecl { var, init: Some(e) } => {
            check(e, &nctx, &mut bad, &mut seen, false, false, 0);
            if cands.contains(&var.name) && !is_u32_val(e) {
                bad.insert(var.name.clone());
            }
        }
        AstStmtKind::Assign { lhs, rhs } => {
            check(rhs, &nctx, &mut bad, &mut seen, false, false, 0);
            if let AstExprKind::Var(n) = &lhs.kind {
                if cands.contains(n) && !is_u32_val(rhs) {
                    bad.insert(n.clone());
                }
            } else {
                check(lhs, &nctx, &mut bad, &mut seen, false, false, 0);
            }
        }
        AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
            check(e, &nctx, &mut bad, &mut seen, false, false, 0);
        }
        AstStmtKind::If { cond, .. }
        | AstStmtKind::While { cond, .. }
        | AstStmtKind::DoWhile { cond, .. } => {
            check(cond, &nctx, &mut bad, &mut seen, false, true, 0);
        }
        AstStmtKind::For { cond: Some(c), .. } => {
            check(c, &nctx, &mut bad, &mut seen, false, true, 0);
        }
        AstStmtKind::Switch { selector, .. } => {
            check(selector, &nctx, &mut bad, &mut seen, false, false, 0);
        }
        _ => {}
    });
    let narrow: FastSet<String> = cands
        .into_iter()
        .filter(|n| !bad.contains(n) && seen.contains(n))
        .collect();
    if narrow.is_empty() {
        return;
    }
    for l in &mut func.locals {
        if narrow.contains(&l.name) {
            l.ty = AstType::uint(32);
        }
    }
    walk_stmts_mut(&mut func.body, 0, &mut |s| {
        if let AstStmtKind::VarDecl { var, .. } = &mut s.kind
            && narrow.contains(&var.name)
        {
            var.ty = AstType::uint(32);
        }
    });
    fn rewrite(e: &mut AstExpr, narrow: &FastSet<String>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        if let AstExprKind::Var(n) = &e.kind
            && narrow.contains(n)
        {
            e.ty = AstType::uint(32);
            return;
        }
        for_each_child_expr_mut(e, &mut |c| rewrite(c, narrow, d + 1));
        if let AstExprKind::Cast { target, expr: inn } = &e.kind
            && *target == AstType::uint(32)
            && matches!(&inn.kind, AstExprKind::Var(n) if narrow.contains(n))
        {
            *e = inn.as_ref().clone();
        }
    }
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, _| rewrite(e, &narrow, 0));
    fn drop_self_assigns(stmts: &mut Vec<AstStmt>, narrow: &FastSet<String>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        stmts.retain(|s| {
            !matches!(
                &s.kind,
                AstStmtKind::Assign { lhs, rhs }
                    if matches!((&lhs.kind, &rhs.kind), (AstExprKind::Var(a), AstExprKind::Var(b)) if a == b && narrow.contains(a))
            )
        });
        for s in stmts {
            match &mut s.kind {
                AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    drop_self_assigns(then_body, narrow, d + 1);
                    if let Some(eb) = else_body {
                        drop_self_assigns(eb, narrow, d + 1);
                    }
                }
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::For { body, .. }
                | AstStmtKind::Block(body) => drop_self_assigns(body, narrow, d + 1),
                AstStmtKind::Switch { arms, default, .. } => {
                    for a in arms {
                        drop_self_assigns(&mut a.body, narrow, d + 1);
                    }
                    if let Some(df) = default {
                        drop_self_assigns(df, narrow, d + 1);
                    }
                }
                _ => {}
            }
        }
    }
    drop_self_assigns(&mut func.body, &narrow, 0);
}

fn subst_vars_in_stmts(stmts: &mut [AstStmt], map: &FastMap<String, AstExpr>) {
    fn rewrite(e: &mut AstExpr, map: &FastMap<String, AstExpr>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        if let AstExprKind::Var(n) = &e.kind
            && let Some(repl) = map.get(n)
        {
            *e = repl.clone();
            return;
        }
        for_each_child_expr_mut(e, &mut |c| rewrite(c, map, d + 1));
    }
    walk_stmt_exprs_mut(stmts, 0, &mut |e, is_lhs| {
        if !(is_lhs && matches!(e.kind, AstExprKind::Var(_))) {
            rewrite(e, map, 0);
        }
    });
}
