// SPDX-License-Identifier: MIT OR Apache-2.0
//! Inter-procedural `params`/`ret_ty` pointer widening for 32-bit guest exports invoked by
//! [`crate::export_ptr32`].

use std::collections::BTreeSet;

use gndli_core::{FastMap, FastSet, new_fast_map, new_fast_set};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp,
    MAX_AST_DEPTH,
};
use crate::export_ptr32::{DefKind, classify_rhs_with_funcs, is_u32_like};

/// Collect names of functions whose address is taken via `&fn_name` (or non-call reference) or
/// referenced by `.rodata`/`.data` relocations in `view`. Fails closed (marks all `funcs`) if AST
/// nesting exceeds `MAX_AST_DEPTH`.
pub(crate) fn collect_addr_taken_funcs(
    view: &gndli_core::ProgramView,
    funcs: &[AstFunc],
) -> FastSet<String> {
    let mut out = new_fast_set();
    let mut by_entry: FastMap<(gndli_core::AddressSpaceId, u64), String> = new_fast_map();
    for f in funcs {
        by_entry.insert((f.entry.space, f.entry.offset & !1), f.name.clone());
    }
    for rel in view.relocations() {
        if let Some(ta) = rel.target_addr
            && let Some(nm) = by_entry.get(&(ta.space, ta.offset & !1))
        {
            out.insert(nm.clone());
        }
        if let Some(sid) = rel.target_symbol
            && let Some(sym) = view.symbol(sid)
        {
            let target_off = sym.addr.offset.wrapping_add_signed(rel.addend) & !1;
            if let Some(nm) = by_entry.get(&(sym.addr.space, target_off)) {
                out.insert(nm.clone());
            }
            if !sym.name.is_empty() {
                let base = sym.name.split('@').next().unwrap_or(&sym.name);
                out.insert(sym.name.clone());
                out.insert(crate::ast::sanitize_c_ident(base, ""));
            }
        } else if rel.target_addr.is_none()
            && rel.addend > 0
            && let Some(nm) = by_entry.get(&(rel.addr.space, (rel.addend as u64) & !1))
        {
            out.insert(nm.clone());
        }
    }
    fn walk_e(
        e: &AstExpr,
        is_callee: bool,
        out: &mut FastSet<String>,
        overflow: &mut bool,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            *overflow = true;
            return;
        }
        match &e.kind {
            AstExprKind::Global { name, .. } if !is_callee => {
                out.insert(name.clone());
            }
            AstExprKind::Call { callee, args, .. } => {
                walk_e(callee, true, out, overflow, d + 1);
                for a in args {
                    walk_e(a, false, out, overflow, d + 1);
                }
            }
            AstExprKind::Unary { arg, .. }
            | AstExprKind::Cast { expr: arg, .. }
            | AstExprKind::Member { base: arg, .. } => walk_e(arg, false, out, overflow, d + 1),
            AstExprKind::Binary { lhs, rhs, .. }
            | AstExprKind::Index {
                base: lhs,
                index: rhs,
            } => {
                walk_e(lhs, false, out, overflow, d + 1);
                walk_e(rhs, false, out, overflow, d + 1);
            }
            AstExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                walk_e(cond, false, out, overflow, d + 1);
                walk_e(then_expr, false, out, overflow, d + 1);
                walk_e(else_expr, false, out, overflow, d + 1);
            }
            _ => {}
        }
    }
    fn walk_s(stmts: &[AstStmt], out: &mut FastSet<String>, overflow: &mut bool, d: usize) {
        if d > MAX_AST_DEPTH {
            *overflow = true;
            return;
        }
        for s in stmts {
            match &s.kind {
                AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                    walk_e(e, false, out, overflow, 0)
                }
                AstStmtKind::Assign { lhs, rhs } => {
                    walk_e(lhs, false, out, overflow, 0);
                    walk_e(rhs, false, out, overflow, 0);
                }
                AstStmtKind::VarDecl { init: Some(e), .. } => walk_e(e, false, out, overflow, 0),
                AstStmtKind::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    walk_e(cond, false, out, overflow, 0);
                    walk_s(then_body, out, overflow, d + 1);
                    if let Some(eb) = else_body {
                        walk_s(eb, out, overflow, d + 1);
                    }
                }
                AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                    walk_e(cond, false, out, overflow, 0);
                    walk_s(body, out, overflow, d + 1);
                }
                AstStmtKind::For {
                    init,
                    cond,
                    step,
                    body,
                } => {
                    if let Some(i) = init {
                        walk_s(core::slice::from_ref(i), out, overflow, d + 1);
                    }
                    if let Some(c) = cond {
                        walk_e(c, false, out, overflow, 0);
                    }
                    if let Some(st) = step {
                        walk_s(core::slice::from_ref(st), out, overflow, d + 1);
                    }
                    walk_s(body, out, overflow, d + 1);
                }
                AstStmtKind::Switch {
                    selector,
                    arms,
                    default,
                } => {
                    walk_e(selector, false, out, overflow, 0);
                    for a in arms {
                        walk_s(&a.body, out, overflow, d + 1);
                    }
                    if let Some(df) = default {
                        walk_s(df, out, overflow, d + 1);
                    }
                }
                AstStmtKind::Block(b) => walk_s(b, out, overflow, d + 1),
                _ => {}
            }
        }
    }
    let mut overflow = false;
    for f in funcs {
        walk_s(&f.body, &mut out, &mut overflow, 0);
        if overflow {
            for all_f in funcs {
                out.insert(all_f.name.clone());
            }
            break;
        }
    }
    out
}

/// Inter-procedurally widen eligible `uint32_t` `ret_ty` and `params` on non-`main`,
/// non-address-taken exported functions to `uint8_t *`.
pub(crate) fn widen_interproc_sigs(
    funcs: &mut [AstFunc],
    addr_taken_fns: &FastSet<String>,
    fn_ret_ptr: &FastSet<String>,
) -> bool {
    let u8_ptr = AstType::ptr(AstType::uint(8));
    let empty_prom = new_fast_set();
    let mut changed = false;

    // 1. Widen `ret_ty` when every `return` yields a pointer or null (and at least one pointer).
    let mut newly_ret_ptr: FastSet<String> = new_fast_set();
    for f in funcs.iter_mut() {
        if f.name == "main" || addr_taken_fns.contains(&f.name) || !is_u32_like(&f.ret_ty) {
            continue;
        }
        let env = collect_full_env(f);
        let mut has_ptr = false;
        let mut all_ok = true;
        check_returns(
            &f.body,
            &env,
            &empty_prom,
            fn_ret_ptr,
            &mut has_ptr,
            &mut all_ok,
            0,
        );
        if has_ptr && all_ok {
            f.ret_ty = u8_ptr.clone();
            rewrite_returns_ptr(&mut f.body, &u8_ptr, 0);
            newly_ret_ptr.insert(f.name.clone());
            changed = true;
        }
    }
    if !newly_ret_ptr.is_empty() {
        for f in funcs.iter_mut() {
            update_call_ret_tys(&mut f.body, &newly_ret_ptr, &u8_ptr, 0);
        }
    }

    // 2. Widen `params[i]` when every direct call site passes a pointer or null (and >= 1 pointer),
    //    and the parameter itself is not address-taken or used as a non-pointer scalar.
    let mut call_sites: FastMap<(String, usize), (bool, bool)> = new_fast_map(); // (has_ptr, all_ok)
    let mut called_fns: FastSet<String> = new_fast_set();
    for f in funcs.iter() {
        let env = collect_full_env(f);
        crate::display_refine::walk_stmt_exprs(&f.body, 0, &mut |e| {
            collect_call_arg_kinds(
                e,
                &env,
                &empty_prom,
                fn_ret_ptr,
                &mut called_fns,
                &mut call_sites,
                0,
            );
        });
    }
    let mut newly_param_ptr: FastMap<String, BTreeSet<usize>> = new_fast_map();
    for f in funcs.iter_mut() {
        if f.name == "main" || addr_taken_fns.contains(&f.name) || !called_fns.contains(&f.name) {
            continue;
        }
        let addr_taken = crate::ast_simplify::collect_addr_taken(&f.body);
        let mut cands = new_fast_set();
        for (i, p) in f.params.iter().enumerate() {
            if is_u32_like(&p.ty)
                && !addr_taken.contains(&p.name)
                && call_sites
                    .get(&(f.name.clone(), i))
                    .is_some_and(|&(hp, ok)| hp && ok)
            {
                cands.insert(p.name.clone());
            }
        }
        if cands.is_empty() {
            continue;
        }
        let mut banned = new_fast_set();
        crate::export_ptr32::collect_banned_uses(&f.body, &cands, &mut banned, 0);
        let env = collect_full_env(f);
        let mut dummy_ptr = new_fast_set();
        let mut dctx = crate::export_ptr32::DefCheckCtx {
            cands: &cands,
            env: &env,
            promoted: &cands,
            fn_ret_ptr,
            has_ptr_def: &mut dummy_ptr,
            banned: &mut banned,
        };
        crate::export_ptr32::check_defs(&f.body, &mut dctx, 0);
        let mut used_as_ptr = new_fast_set();
        collect_ptr_like_uses(&f.body, &cands, &mut used_as_ptr, 0);
        let mut promoted = new_fast_set();
        for (i, p) in f.params.iter_mut().enumerate() {
            if cands.contains(&p.name) && !banned.contains(&p.name) && used_as_ptr.contains(&p.name)
            {
                p.ty = u8_ptr.clone();
                promoted.insert(p.name.clone());
                newly_param_ptr.entry(f.name.clone()).or_default().insert(i);
                changed = true;
            }
        }
        if !promoted.is_empty() {
            crate::export_ptr32::rewrite_promoted_stmts(&mut f.body, &promoted, &u8_ptr, 0);
        }
    }
    if !newly_param_ptr.is_empty() {
        for f in funcs.iter_mut() {
            strip_call_arg_truncs(&mut f.body, &newly_param_ptr, &u8_ptr, 0);
        }
    }

    changed
}

fn collect_ptr_like_uses(
    stmts: &[AstStmt],
    cands: &FastSet<String>,
    used: &mut FastSet<String>,
    d: usize,
) {
    if d > MAX_AST_DEPTH {
        return;
    }
    fn walk_e(
        e: &AstExpr,
        cands: &FastSet<String>,
        used: &mut FastSet<String>,
        in_ptr: bool,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        match &e.kind {
            AstExprKind::Var(n) if in_ptr && cands.contains(n) => {
                used.insert(n.clone());
            }
            AstExprKind::Unary { op, arg } => {
                walk_e(arg, cands, used, *op == AstUnaryOp::Deref, d + 1);
            }
            AstExprKind::Cast { target, expr: inn } => {
                walk_e(inn, cands, used, target.is_ptr() || in_ptr, d + 1);
            }
            AstExprKind::Member { base, is_arrow, .. } => {
                walk_e(base, cands, used, *is_arrow, d + 1);
            }
            AstExprKind::Index { base, index } => {
                walk_e(base, cands, used, true, d + 1);
                walk_e(index, cands, used, false, d + 1);
            }
            AstExprKind::Binary { op, lhs, rhs } => {
                let sub = in_ptr && matches!(op, AstBinaryOp::Add | AstBinaryOp::Sub);
                walk_e(lhs, cands, used, sub, d + 1);
                walk_e(rhs, cands, used, sub, d + 1);
            }
            AstExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                walk_e(cond, cands, used, false, d + 1);
                walk_e(then_expr, cands, used, in_ptr, d + 1);
                walk_e(else_expr, cands, used, in_ptr, d + 1);
            }
            AstExprKind::Call { callee, args, .. } => {
                walk_e(callee, cands, used, true, d + 1);
                for a in args {
                    walk_e(a, cands, used, false, d + 1);
                }
            }
            _ => {}
        }
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Assign { lhs, rhs } => {
                if !matches!(lhs.kind, AstExprKind::Var(_)) {
                    walk_e(lhs, cands, used, true, 0);
                }
                walk_e(rhs, cands, used, lhs.ty.is_ptr(), 0);
            }
            AstStmtKind::VarDecl { var, init: Some(e) } => {
                walk_e(e, cands, used, var.ty.is_ptr(), 0)
            }
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => walk_e(e, cands, used, false, 0),
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                walk_e(cond, cands, used, false, 0);
                collect_ptr_like_uses(then_body, cands, used, d + 1);
                if let Some(eb) = else_body {
                    collect_ptr_like_uses(eb, cands, used, d + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                walk_e(cond, cands, used, false, 0);
                collect_ptr_like_uses(body, cands, used, d + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    collect_ptr_like_uses(core::slice::from_ref(i), cands, used, d + 1);
                }
                if let Some(c) = cond {
                    walk_e(c, cands, used, false, 0);
                }
                if let Some(st) = step {
                    collect_ptr_like_uses(core::slice::from_ref(st), cands, used, d + 1);
                }
                collect_ptr_like_uses(body, cands, used, d + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                walk_e(selector, cands, used, false, 0);
                for a in arms {
                    collect_ptr_like_uses(&a.body, cands, used, d + 1);
                }
                if let Some(df) = default {
                    collect_ptr_like_uses(df, cands, used, d + 1);
                }
            }
            AstStmtKind::Block(b) => collect_ptr_like_uses(b, cands, used, d + 1),
            _ => {}
        }
    }
}

fn collect_full_env(f: &AstFunc) -> FastMap<String, AstType> {
    let mut env = new_fast_map();
    for p in f.params.iter().chain(f.locals.iter()) {
        env.insert(p.name.clone(), p.ty.clone());
    }
    fn walk(stmts: &[AstStmt], env: &mut FastMap<String, AstType>, d: usize) {
        if d > MAX_AST_DEPTH {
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
                    walk(then_body, env, d + 1);
                    if let Some(eb) = else_body {
                        walk(eb, env, d + 1);
                    }
                }
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::Block(body) => walk(body, env, d + 1),
                AstStmtKind::For { init, body, .. } => {
                    if let Some(i) = init {
                        walk(core::slice::from_ref(i), env, d + 1);
                    }
                    walk(body, env, d + 1);
                }
                AstStmtKind::Switch { arms, default, .. } => {
                    for a in arms {
                        walk(&a.body, env, d + 1);
                    }
                    if let Some(df) = default {
                        walk(df, env, d + 1);
                    }
                }
                _ => {}
            }
        }
    }
    walk(&f.body, &mut env, 0);
    env
}

fn check_returns(
    stmts: &[AstStmt],
    env: &FastMap<String, AstType>,
    prom: &FastSet<String>,
    fn_ret_ptr: &FastSet<String>,
    has_ptr: &mut bool,
    all_ok: &mut bool,
    d: usize,
) {
    if !*all_ok {
        return;
    }
    if d > MAX_AST_DEPTH {
        *all_ok = false;
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Return(Some(e)) => {
                match classify_rhs_with_funcs(e, "", env, prom, fn_ret_ptr, 0) {
                    DefKind::Ptr => *has_ptr = true,
                    DefKind::Null => {}
                    DefKind::Other => *all_ok = false,
                }
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                check_returns(then_body, env, prom, fn_ret_ptr, has_ptr, all_ok, d + 1);
                if let Some(eb) = else_body {
                    check_returns(eb, env, prom, fn_ret_ptr, has_ptr, all_ok, d + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => {
                check_returns(body, env, prom, fn_ret_ptr, has_ptr, all_ok, d + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    check_returns(&a.body, env, prom, fn_ret_ptr, has_ptr, all_ok, d + 1);
                }
                if let Some(df) = default {
                    check_returns(df, env, prom, fn_ret_ptr, has_ptr, all_ok, d + 1);
                }
            }
            _ => {}
        }
    }
}

fn rewrite_returns_ptr(stmts: &mut [AstStmt], u8_ptr: &AstType, d: usize) {
    if d > MAX_AST_DEPTH {
        return;
    }
    let empty = new_fast_set();
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::Return(Some(e)) => {
                crate::export_ptr32::strip_trunc_u32_ptr_cast(e, &empty, u8_ptr, true, 0);
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                rewrite_returns_ptr(then_body, u8_ptr, d + 1);
                if let Some(eb) = else_body {
                    rewrite_returns_ptr(eb, u8_ptr, d + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => rewrite_returns_ptr(body, u8_ptr, d + 1),
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    rewrite_returns_ptr(&mut a.body, u8_ptr, d + 1);
                }
                if let Some(df) = default {
                    rewrite_returns_ptr(df, u8_ptr, d + 1);
                }
            }
            _ => {}
        }
    }
}

fn update_call_ret_tys(
    stmts: &mut [AstStmt],
    ret_ptr: &FastSet<String>,
    u8_ptr: &AstType,
    d: usize,
) {
    crate::display_refine::walk_stmt_exprs_mut(stmts, d, &mut |e, _is_lhs| {
        fn rw(e: &mut AstExpr, ret_ptr: &FastSet<String>, u8_ptr: &AstType, d: usize) {
            if d > MAX_AST_DEPTH {
                return;
            }
            if let AstExprKind::Call { callee, .. } = &e.kind
                && let AstExprKind::Global { name, .. } = &callee.kind
                && ret_ptr.contains(name)
            {
                e.ty = u8_ptr.clone();
            }
            crate::display_refine::for_each_child_expr_mut(e, &mut |c| {
                rw(c, ret_ptr, u8_ptr, d + 1)
            });
        }
        rw(e, ret_ptr, u8_ptr, 0);
    });
}

fn collect_call_arg_kinds(
    e: &AstExpr,
    env: &FastMap<String, AstType>,
    prom: &FastSet<String>,
    fn_ret_ptr: &FastSet<String>,
    called_fns: &mut FastSet<String>,
    call_sites: &mut FastMap<(String, usize), (bool, bool)>,
    d: usize,
) {
    if d > MAX_AST_DEPTH {
        return;
    }
    if let AstExprKind::Call { callee, args, .. } = &e.kind
        && let AstExprKind::Global { name, .. } = &callee.kind
    {
        called_fns.insert(name.clone());
        for (i, a) in args.iter().enumerate() {
            let entry = call_sites.entry((name.clone(), i)).or_insert((false, true));
            match classify_rhs_with_funcs(a, "", env, prom, fn_ret_ptr, 0) {
                DefKind::Ptr => entry.0 = true,
                DefKind::Null => {}
                DefKind::Other => entry.1 = false,
            }
        }
    }
    crate::display_refine::for_each_child_expr(e, &mut |c| {
        collect_call_arg_kinds(c, env, prom, fn_ret_ptr, called_fns, call_sites, d + 1);
    });
}

fn strip_call_arg_truncs(
    stmts: &mut [AstStmt],
    param_ptr: &FastMap<String, BTreeSet<usize>>,
    u8_ptr: &AstType,
    d: usize,
) {
    crate::display_refine::walk_stmt_exprs_mut(stmts, d, &mut |e, _is_lhs| {
        fn rw(
            e: &mut AstExpr,
            param_ptr: &FastMap<String, BTreeSet<usize>>,
            u8_ptr: &AstType,
            d: usize,
        ) {
            if d > MAX_AST_DEPTH {
                return;
            }
            if let AstExprKind::Call { callee, args, .. } = &mut e.kind
                && let AstExprKind::Global { name, .. } = &callee.kind
                && let Some(idxs) = param_ptr.get(name)
            {
                let empty = new_fast_set();
                for &i in idxs {
                    if let Some(a) = args.get_mut(i) {
                        crate::export_ptr32::strip_trunc_u32_ptr_cast(a, &empty, u8_ptr, true, 0);
                    }
                }
            }
            crate::display_refine::for_each_child_expr_mut(e, &mut |c| {
                rw(c, param_ptr, u8_ptr, d + 1)
            });
        }
        rw(e, param_ptr, u8_ptr, 0);
    });
}
