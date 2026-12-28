// SPDX-License-Identifier: MIT OR Apache-2.0
//! Greatest-fixpoint multi-cursor struct-pointer retyping and biased field-address alias
//! folding for [`crate::struct_promote`].

use gndli_core::{FastMap, FastSet, TypeDef, TypeId, TypeStore, new_fast_map, new_fast_set};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp,
    MAX_AST_DEPTH, sanitize_c_ident,
};
use crate::display_ptr_opt::peel_non_narrow_casts;
use crate::display_refine::{for_each_child_expr_mut, walk_stmt_exprs_mut};
use crate::export_types::type_id_to_ast;
use crate::lower_fields::find_nested_struct_field;
use crate::struct_promote::{peel, struct_ptr_info};

/// Compute the greatest-fixpoint subset of non-struct-typed cursor variables (including
/// step/copy aliases of `promoted_vars`) whose every use is valid once all members of the set
/// are simultaneously retyped to `S *` (or `const S *`).
pub(crate) fn compute_retype_set(
    func: &AstFunc,
    cursors: &FastMap<String, (TypeId, u64, bool)>,
    env: &FastMap<String, AstType>,
    promoted_vars: &FastSet<String>,
    store: &TypeStore,
    ptr_bits: u16,
) -> FastSet<String> {
    if !crate::display_ptr_opt::ast_within_depth(&func.body) {
        return new_fast_set();
    }
    let params: FastSet<String> = func.params.iter().map(|p| p.name.clone()).collect();
    let promoted_tids: FastSet<TypeId> = promoted_vars
        .iter()
        .filter_map(|v| cursors.get(v).map(|&(tid, _, _)| tid))
        .collect();
    let mut set: FastSet<String> = cursors
        .iter()
        .filter_map(|(v, &(tid, sz, _))| {
            let eligible = sz > 0
                && !params.contains(v)
                && (promoted_vars.contains(v) || promoted_tids.contains(&tid))
                && !env
                    .get(v)
                    .is_some_and(|t| struct_ptr_info(t, store).is_some())
                && !matches!(type_id_to_ast(store, tid), AstType::Void);
            eligible.then(|| v.clone())
        })
        .collect();
    if set.is_empty() {
        return set;
    }
    let mut ordered: Vec<String> = set.iter().cloned().collect();
    ordered.sort();
    let mut converged = false;
    for _ in 0..32 {
        let mut removed = false;
        for v in &ordered {
            if !set.contains(v) {
                continue;
            }
            let Some(&(tid, stride, _)) = cursors.get(v) else {
                set.remove(v);
                removed = true;
                continue;
            };
            let ctx = CheckCtx {
                name: v.as_str(),
                stride,
                tid,
                ptr_bits,
                cursors,
                retype_set: &set,
                store,
            };
            if has_bad_use_stmts(&func.body, &ctx, 0) {
                set.remove(v);
                removed = true;
            }
        }
        if !removed {
            converged = true;
            break;
        }
    }
    if !converged {
        return new_fast_set();
    }
    set
}

struct CheckCtx<'a> {
    name: &'a str,
    stride: u64,
    tid: TypeId,
    ptr_bits: u16,
    cursors: &'a FastMap<String, (TypeId, u64, bool)>,
    retype_set: &'a FastSet<String>,
    store: &'a TypeStore,
}

impl CheckCtx<'_> {
    fn is_same_tid_var(&self, n: &str) -> bool {
        self.retype_set.contains(n) && self.cursors.get(n).is_some_and(|&(t, _, _)| t == self.tid)
    }

    fn is_compat_expr(&self, e: &AstExpr) -> bool {
        if matches!(e.kind, AstExprKind::IntLit(0)) {
            return true;
        }
        let p = crate::display_ptr_opt::peel_non_narrow_casts(e, self.ptr_bits, self.ptr_bits);
        if matches!(p.kind, AstExprKind::IntLit(0)) {
            return true;
        }
        if p.ty.is_void_ptr()
            || struct_ptr_info(&p.ty, self.store).is_some_and(|(t, _)| t == self.tid)
        {
            return true;
        }
        if let AstExprKind::Var(n) = &p.kind {
            return self.is_same_tid_var(n);
        }
        false
    }
}

/// Match `base + off` (byte offset `off > 0`) on a variable `base`.
struct ByteStep<'a> {
    base: &'a str,
    off: u64,
}

fn match_byte_add(e: &AstExpr, ptr_bits: u16) -> Option<ByteStep<'_>> {
    let AstExprKind::Binary {
        op: AstBinaryOp::Add,
        lhs,
        rhs,
    } = &crate::display_ptr_opt::peel_non_narrow_casts(e, ptr_bits, ptr_bits).kind
    else {
        return None;
    };
    let (ve, le) = match (
        &crate::display_ptr_opt::peel_non_narrow_casts(lhs, ptr_bits, ptr_bits).kind,
        &crate::display_ptr_opt::peel_non_narrow_casts(rhs, ptr_bits, ptr_bits).kind,
    ) {
        (AstExprKind::Var(n), AstExprKind::IntLit(v)) => (n.as_str(), *v),
        (AstExprKind::IntLit(v), AstExprKind::Var(n)) => (n.as_str(), *v),
        _ => return None,
    };
    if let Ok(off) = u64::try_from(le)
        && off > 0
    {
        Some(ByteStep { base: ve, off })
    } else {
        None
    }
}

fn has_bad_use_expr(e: &AstExpr, ctx: &CheckCtx<'_>, d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return true;
    }
    match &e.kind {
        AstExprKind::Var(n) => n == ctx.name,
        AstExprKind::Member {
            base,
            is_arrow: true,
            ..
        } if matches!(&base.kind, AstExprKind::Var(n) if n == ctx.name) => false,
        AstExprKind::Cast { target, expr }
            if (target.is_void_ptr()
                || struct_ptr_info(target, ctx.store).is_some_and(|(t, _)| t == ctx.tid)
                || (target.is_int_or_bool() && !target.is_ptr() && target.bit_width() >= 64))
                && matches!(&expr.kind, AstExprKind::Var(n) if n == ctx.name) =>
        {
            false
        }
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            arg,
        } if matches!(&peel(arg).kind, AstExprKind::Var(n) if n == ctx.name) => false,
        AstExprKind::Binary {
            op: AstBinaryOp::Eq | AstBinaryOp::Ne,
            lhs,
            rhs,
        } => {
            let is_n = |x: &AstExpr| matches!(&peel(x).kind, AstExprKind::Var(n) if n == ctx.name);
            if (is_n(lhs) && ctx.is_compat_expr(rhs)) || (is_n(rhs) && ctx.is_compat_expr(lhs)) {
                return false;
            }
            has_bad_use_expr(lhs, ctx, d + 1) || has_bad_use_expr(rhs, ctx, d + 1)
        }
        AstExprKind::Index { base, index } => {
            if let AstExprKind::Var(n) = &base.kind
                && n == ctx.name
                && struct_ptr_info(&base.ty, ctx.store).is_some_and(|(t, _)| t == ctx.tid)
            {
                has_bad_use_expr(index, ctx, d + 1)
            } else {
                has_bad_use_expr(base, ctx, d + 1) || has_bad_use_expr(index, ctx, d + 1)
            }
        }
        AstExprKind::Unary { arg, .. }
        | AstExprKind::Cast { expr: arg, .. }
        | AstExprKind::Member { base: arg, .. } => has_bad_use_expr(arg, ctx, d + 1),
        AstExprKind::Binary { lhs, rhs, .. } => {
            has_bad_use_expr(lhs, ctx, d + 1) || has_bad_use_expr(rhs, ctx, d + 1)
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            has_bad_use_expr(cond, ctx, d + 1)
                || has_bad_use_expr(then_expr, ctx, d + 1)
                || has_bad_use_expr(else_expr, ctx, d + 1)
        }
        AstExprKind::Call { callee, args, .. } => {
            let is_non_const = ctx.cursors.get(ctx.name).is_some_and(|&(_, _, c)| !c)
                || args.first().is_some_and(|a| {
                    matches!(
                        &a.kind,
                        AstExprKind::Cast {
                            target: AstType::Ptr {
                                is_const: false,
                                ..
                            },
                            ..
                        }
                    )
                });
            if is_non_const
                && matches!(&callee.kind, AstExprKind::Global { name, .. } if name == "free")
                && args.len() == 1
                && matches!(
                    &peel_non_narrow_casts(&args[0], ctx.ptr_bits, ctx.ptr_bits).kind,
                    AstExprKind::Var(n) if n == ctx.name
                )
            {
                return false;
            }
            has_bad_use_expr(callee, ctx, d + 1)
                || args.iter().any(|a| has_bad_use_expr(a, ctx, d + 1))
        }
        _ => false,
    }
}

fn is_valid_cursor_rhs(rhs: &AstExpr, ctx: &CheckCtx<'_>) -> bool {
    if ctx.is_compat_expr(rhs) {
        return true;
    }
    if let Some(st) = match_byte_add(rhs, ctx.ptr_bits)
        && ctx.is_same_tid_var(st.base)
        && st.off == ctx.stride
    {
        return true;
    }
    // Allow assigning from another pointer-typed variable that `check_cursor_assigns` already
    // permitted (e.g. `var_9 = (struct Node *)var_3` when `var_3` is later reused as a scalar).
    let p = peel(rhs);
    matches!(p.kind, AstExprKind::Var(_)) && p.ty.is_ptr()
}

fn is_cond_truthy_self(cond: &AstExpr, name: &str) -> bool {
    matches!(&peel(cond).kind, AstExprKind::Var(n) if n == name)
}

fn has_bad_use_stmts(stmts: &[AstStmt], ctx: &CheckCtx<'_>, d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return true;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::VarDecl {
                var,
                init: Some(rhs),
            } => {
                if var.name == ctx.name || ctx.is_same_tid_var(&var.name) {
                    if !is_valid_cursor_rhs(rhs, ctx) && has_bad_use_expr(rhs, ctx, 0) {
                        return true;
                    }
                    if var.name == ctx.name && !is_valid_cursor_rhs(rhs, ctx) {
                        return true;
                    }
                    continue;
                }
                if has_bad_use_expr(rhs, ctx, 0) {
                    return true;
                }
            }
            AstStmtKind::Assign { lhs, rhs } => {
                if let AstExprKind::Var(n) = &lhs.kind
                    && (n == ctx.name || ctx.is_same_tid_var(n))
                {
                    if n == ctx.name {
                        if !is_valid_cursor_rhs(rhs, ctx) {
                            return true;
                        }
                        continue;
                    }
                    if is_valid_cursor_rhs(rhs, ctx) {
                        continue;
                    }
                    if has_bad_use_expr(rhs, ctx, 0) {
                        return true;
                    }
                    continue;
                }
                let rhs_ok =
                    (matches!(&lhs.kind, AstExprKind::Member { .. } | AstExprKind::Var(_))
                        && struct_ptr_info(&lhs.ty, ctx.store).is_some_and(|(t, _)| t == ctx.tid)
                        && matches!(&peel(rhs).kind, AstExprKind::Var(n) if n == ctx.name))
                        || (matches!(&lhs.kind, AstExprKind::Var(_))
                            && lhs.ty.is_int_or_bool()
                            && !lhs.ty.is_ptr()
                            && lhs.ty.bit_width() >= 64
                            && matches!(&peel(rhs).kind, AstExprKind::Var(n) if n == ctx.name));
                if has_bad_use_expr(lhs, ctx, 0) || (!rhs_ok && has_bad_use_expr(rhs, ctx, 0)) {
                    return true;
                }
            }
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                if has_bad_use_expr(e, ctx, 0) {
                    return true;
                }
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                if (!is_cond_truthy_self(cond, ctx.name) && has_bad_use_expr(cond, ctx, 0))
                    || has_bad_use_stmts(then_body, ctx, d + 1)
                    || else_body
                        .as_deref()
                        .is_some_and(|eb| has_bad_use_stmts(eb, ctx, d + 1))
                {
                    return true;
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                if (!is_cond_truthy_self(cond, ctx.name) && has_bad_use_expr(cond, ctx, 0))
                    || has_bad_use_stmts(body, ctx, d + 1)
                {
                    return true;
                }
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if init
                    .as_deref()
                    .is_some_and(|i| has_bad_use_stmts(core::slice::from_ref(i), ctx, d + 1))
                    || cond.as_ref().is_some_and(|c| {
                        !is_cond_truthy_self(c, ctx.name) && has_bad_use_expr(c, ctx, 0)
                    })
                    || step
                        .as_deref()
                        .is_some_and(|st| has_bad_use_stmts(core::slice::from_ref(st), ctx, d + 1))
                    || has_bad_use_stmts(body, ctx, d + 1)
                {
                    return true;
                }
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                if has_bad_use_expr(selector, ctx, 0)
                    || arms.iter().any(|a| has_bad_use_stmts(&a.body, ctx, d + 1))
                    || default
                        .as_deref()
                        .is_some_and(|df| has_bad_use_stmts(df, ctx, d + 1))
                {
                    return true;
                }
            }
            AstStmtKind::Block(b) if has_bad_use_stmts(b, ctx, d + 1) => return true,
            _ => {}
        }
    }
    false
}

/// Apply `retype_set` to declarations, scale `u = v + stride` -> `u = v + 1` across any pair
/// `(u, v)` in `retype_set` sharing `tid`, refresh every `Var(n).ty`, and drop now-redundant
/// `(S *)` casts (preventing stale `Var.ty` in C/Rust printers).
pub(crate) fn apply_retype_set(
    func: &mut AstFunc,
    cursors: &FastMap<String, (TypeId, u64, bool)>,
    retype_set: &FastSet<String>,
    store: &TypeStore,
    ptr_bits: u16,
) {
    let mut ptr_tys: FastMap<String, AstType> = new_fast_map();
    for v in retype_set {
        if let Some(&(tid, _, is_const)) = cursors.get(v) {
            let sty = crate::display_refine::display_struct_ast_type(store, tid);
            let pty = if is_const {
                AstType::const_ptr(sty)
            } else {
                AstType::ptr(sty)
            };
            ptr_tys.insert(v.clone(), pty);
        }
    }
    for l in &mut func.locals {
        if let Some(pty) = ptr_tys.get(&l.name) {
            l.ty = pty.clone();
        }
    }
    let scale_rhs = |lhs_name: &str, rhs: &mut AstExpr| {
        let Some(&(tid, stride, is_const)) = cursors.get(lhs_name) else {
            return;
        };
        let Some(pty) = ptr_tys.get(lhs_name) else {
            return;
        };
        if let Some(st) = match_byte_add(rhs, ptr_bits)
            && st.off == stride
            && retype_set.contains(st.base)
            && cursors.get(st.base).is_some_and(|&(bt, _, _)| bt == tid)
        {
            let origin = rhs.origin_addr;
            *rhs = AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::Add,
                    lhs: Box::new(AstExpr::var(st.base.to_string(), AstType::uint(64), origin)),
                    rhs: Box::new(AstExpr::int_lit(1, 64, false, origin)),
                },
                pty.clone(),
                origin,
            );
            return;
        }
        if matches!(rhs.kind, AstExprKind::Cast { .. }) {
            let p = crate::display_ptr_opt::peel_non_narrow_casts(rhs, ptr_bits, ptr_bits);
            let p_const = matches!(p.ty, AstType::Ptr { is_const: true, .. });
            let same_tid_var = matches!(
                &p.kind,
                AstExprKind::Var(n)
                    if retype_set.contains(n)
                        && cursors
                            .get(n)
                            .is_some_and(|&(nt, _, nc)| nt == tid && (is_const || !nc))
            );
            if matches!(p.kind, AstExprKind::IntLit(0))
                || (p.ty.is_void_ptr() && (is_const || !p_const))
                || (struct_ptr_info(&p.ty, store).is_some_and(|(t, _)| t == tid)
                    && (is_const || !p_const))
                || same_tid_var
            {
                *rhs = p.clone();
            }
        }
    };
    fn walk_s(
        stmts: &mut [AstStmt],
        ptr_tys: &FastMap<String, AstType>,
        scale_rhs: &dyn Fn(&str, &mut AstExpr),
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        for s in stmts {
            match &mut s.kind {
                AstStmtKind::VarDecl { var, init } => {
                    if let Some(pty) = ptr_tys.get(&var.name) {
                        var.ty = pty.clone();
                        if let Some(e) = init {
                            scale_rhs(&var.name, e);
                        }
                    }
                }
                AstStmtKind::Assign { lhs, rhs } => {
                    if let AstExprKind::Var(n) = &lhs.kind
                        && let Some(pty) = ptr_tys.get(n)
                    {
                        lhs.ty = pty.clone();
                        scale_rhs(n, rhs);
                    }
                }
                AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    walk_s(then_body, ptr_tys, scale_rhs, d + 1);
                    if let Some(eb) = else_body {
                        walk_s(eb, ptr_tys, scale_rhs, d + 1);
                    }
                }
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::Block(body) => walk_s(body, ptr_tys, scale_rhs, d + 1),
                AstStmtKind::For {
                    init, step, body, ..
                } => {
                    if let Some(i) = init {
                        walk_s(core::slice::from_mut(i), ptr_tys, scale_rhs, d + 1);
                    }
                    if let Some(st) = step {
                        walk_s(core::slice::from_mut(st), ptr_tys, scale_rhs, d + 1);
                    }
                    walk_s(body, ptr_tys, scale_rhs, d + 1);
                }
                AstStmtKind::Switch { arms, default, .. } => {
                    for a in arms {
                        walk_s(&mut a.body, ptr_tys, scale_rhs, d + 1);
                    }
                    if let Some(df) = default {
                        walk_s(df, ptr_tys, scale_rhs, d + 1);
                    }
                }
                _ => {}
            }
        }
    }
    walk_s(&mut func.body, &ptr_tys, &scale_rhs, 0);

    // Refresh `Var(n).ty` (preserving the intentional `uint64_t` marker on scaled `v + 1` LHS
    // used by `print_c_fmt::emit_c_coerced_helper` / `print_rs_prec`) and drop redundant casts.
    fn refresh_e(e: &mut AstExpr, ptr_tys: &FastMap<String, AstType>, store: &TypeStore, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        if let AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs,
            rhs,
        } = &mut e.kind
            && matches!(rhs.kind, AstExprKind::IntLit(1))
            && let AstExprKind::Var(n) = &lhs.kind
            && let Some(pty) = ptr_tys.get(n)
            && struct_ptr_info(pty, store).is_some()
            && struct_ptr_info(pty, store).map(|(t, _)| t)
                == struct_ptr_info(&e.ty, store).map(|(t, _)| t)
            && lhs.ty == AstType::uint(64)
        {
            return;
        }
        if let AstExprKind::Var(n) = &e.kind
            && let Some(pty) = ptr_tys.get(n)
        {
            e.ty = pty.clone();
            return;
        }
        for_each_child_expr_mut(e, &mut |c| refresh_e(c, ptr_tys, store, d + 1));
        if let AstExprKind::Cast { target, expr: inn } = &e.kind
            && target.is_ptr()
            && *target == inn.ty
        {
            *e = (**inn).clone();
        }
    }
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, _| {
        refresh_e(e, &ptr_tys, store, 0)
    });
}

/// Collapse `((struct S *)((uint8_t *)&s.field - field_off))->field` (and single-def aliases
/// `var_4 = &dummy.next; ((struct Node *)((uint8_t *)var_4 - 8))->next`) back to `s.field`.
pub(crate) fn collapse_field_addr_roundtrips(func: &mut AstFunc, store: &TypeStore) {
    if !crate::display_ptr_opt::ast_within_depth(&func.body) {
        return;
    }
    struct FieldAlias {
        member: AstExpr,
        tid: TypeId,
        offset: u64,
        field_name: String,
    }
    let stats = crate::display_slots::collect_var_stats(func);
    let mut aliases: FastMap<String, FieldAlias> = new_fast_map();
    let mut local_tys: FastMap<String, AstType> = new_fast_map();
    for v in &func.locals {
        local_tys.insert(v.name.clone(), v.ty.clone());
    }
    crate::display_refine::walk_stmts(&func.body, 0, &mut |s| {
        if let AstStmtKind::VarDecl { var, init: Some(e) } = &s.kind
            && stats
                .get(&var.name)
                .is_some_and(|st| !st.is_param && !st.addr_taken && st.defs == 1)
            && let AstExprKind::Unary {
                op: AstUnaryOp::AddrOf,
                arg,
            } = &peel(e).kind
            && let AstExprKind::Member {
                base,
                field,
                is_arrow: false,
            } = &arg.kind
            && let AstExprKind::Var(bn) = &base.kind
            && let Some(AstType::Named {
                type_id: Some(raw_tid),
                ..
            }) = local_tys.get(bn)
        {
            let rtid = store.resolve_typedefs(*raw_tid).unwrap_or(*raw_tid);
            if let Some(gndli_core::TypeDef::Struct { fields, .. }) = store.get(rtid)
                && let Some(f) = fields
                    .iter()
                    .find(|f| sanitize_c_ident(&f.name, "field") == *field && f.offset > 0)
                && find_nested_struct_field(
                    store,
                    rtid,
                    f.offset,
                    u32::from(arg.ty.bit_width().max(8) / 8),
                    0,
                )
                .is_some()
            {
                let mut member = (**arg).clone();
                let real_fty = type_id_to_ast(store, f.ty);
                if real_fty != AstType::Void {
                    member.ty = real_fty;
                }
                aliases.insert(
                    var.name.clone(),
                    FieldAlias {
                        member,
                        tid: rtid,
                        offset: f.offset,
                        field_name: field.clone(),
                    },
                );
            }
        }
    });
    if aliases.is_empty() {
        return;
    }
    let mut replaced: FastSet<String> = new_fast_set();
    fn rw(
        e: &mut AstExpr,
        aliases: &FastMap<String, FieldAlias>,
        store: &TypeStore,
        replaced: &mut FastSet<String>,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        for_each_child_expr_mut(e, &mut |c| rw(c, aliases, store, replaced, d + 1));
        if let AstExprKind::Member {
            base,
            field,
            is_arrow: true,
        } = &e.kind
            && let AstExprKind::Cast { target, expr: inn } = &base.kind
            && let Some((tid, _)) = struct_ptr_info(target, store)
            && let AstExprKind::Binary {
                op: AstBinaryOp::Sub,
                lhs,
                rhs,
            } = &peel(inn).kind
            && let AstExprKind::Var(an) = &peel(lhs).kind
            && let AstExprKind::IntLit(k) = peel(rhs).kind
            && let Some(fa) = aliases.get(an)
            && fa.tid == tid
            && k == u128::from(fa.offset)
            && fa.field_name == *field
        {
            replaced.insert(an.clone());
            *e = fa.member.clone();
        }
    }
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, _| {
        rw(e, &aliases, store, &mut replaced, 0);
    });
    if replaced.is_empty() {
        return;
    }
    // Drop `var_4 = &dummy.next` declarations that now have zero remaining references.
    let mut used = std::collections::BTreeSet::new();
    crate::ast_cleanup::collect_used_vars_stmts(&func.body, &mut used, 0);
    fn prune_dead(
        stmts: &mut Vec<AstStmt>,
        replaced: &FastSet<String>,
        used: &std::collections::BTreeSet<String>,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        stmts.retain(|s| {
            !matches!(
                &s.kind,
                AstStmtKind::VarDecl { var, .. }
                    if replaced.contains(&var.name) && !used.contains(&var.name)
            )
        });
        for s in stmts {
            match &mut s.kind {
                AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    prune_dead(then_body, replaced, used, d + 1);
                    if let Some(eb) = else_body {
                        prune_dead(eb, replaced, used, d + 1);
                    }
                }
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::Block(body) => prune_dead(body, replaced, used, d + 1),
                AstStmtKind::For { body, .. } => prune_dead(body, replaced, used, d + 1),
                AstStmtKind::Switch { arms, default, .. } => {
                    for a in arms {
                        prune_dead(&mut a.body, replaced, used, d + 1);
                    }
                    if let Some(df) = default {
                        prune_dead(df, replaced, used, d + 1);
                    }
                }
                _ => {}
            }
        }
    }
    prune_dead(&mut func.body, &replaced, &used, 0);
}

pub(crate) fn check_cursor_assigns_fixpoint(
    stmts: &[AstStmt],
    store: &TypeStore,
    step_aliases: &FastMap<String, (String, u64)>,
    cursors: &mut FastMap<String, (TypeId, u64, bool)>,
    invalid: &mut FastSet<String>,
    ptr_bits: u16,
) {
    const MAX_CURSOR_ASSIGN_ITERS: usize = 32;
    let mut converged = false;
    for _ in 0..MAX_CURSOR_ASSIGN_ITERS {
        let before = invalid.len();
        check_cursor_assigns(stmts, store, cursors, step_aliases, ptr_bits, invalid, 0);
        cursors.retain(|k, _| !invalid.contains(k));
        if invalid.len() == before {
            converged = true;
            break;
        }
    }
    if !converged {
        invalid.extend(cursors.keys().cloned());
        cursors.clear();
    }
}

pub(crate) fn match_var_byte_off_wide(e: &AstExpr, ptr_bits: u16) -> Option<(&str, u64)> {
    let p = peel_non_narrow_casts(e, ptr_bits, ptr_bits);
    match &p.kind {
        AstExprKind::Var(n) => Some((n.as_str(), 0)),
        AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs,
            rhs,
        } => {
            let lp = peel_non_narrow_casts(lhs, ptr_bits, ptr_bits);
            let rp = peel_non_narrow_casts(rhs, ptr_bits, ptr_bits);
            let (n, lit) = match (&lp.kind, &rp.kind) {
                (AstExprKind::Var(n), AstExprKind::IntLit(_)) => (n.as_str(), rp),
                (AstExprKind::IntLit(_), AstExprKind::Var(n)) => (n.as_str(), lp),
                _ => return None,
            };
            if !crate::display_struct_stores::is_nonneg_int_mask_within(lit, ptr_bits) {
                return None;
            }
            let AstExprKind::IntLit(v) = lit.kind else {
                return None;
            };
            (v <= u128::from(u64::MAX)).then_some((n, v as u64))
        }
        _ => None,
    }
}

fn is_self_ref_field_deref(
    deref_ty: &AstType,
    arg: &AstExpr,
    tid: TypeId,
    cursors: &FastMap<String, (TypeId, u64, bool)>,
    store: &TypeStore,
    ptr_bits: u16,
) -> bool {
    if !(deref_ty.is_ptr() || (deref_ty.is_int_or_bool() && deref_ty.bit_width() == ptr_bits)) {
        return false;
    }
    let Some((cname, off)) = match_var_byte_off_wide(arg, ptr_bits) else {
        return false;
    };
    if !cursors.get(cname).is_some_and(|&(ct, _, _)| ct == tid) {
        return false;
    }
    let Some(TypeDef::Struct { fields, .. }) = store.get(tid) else {
        return false;
    };
    fields.iter().any(|f| {
        f.offset == off
            && matches!(
                store.get(store.resolve_typedefs(f.ty).unwrap_or(f.ty)),
                Some(TypeDef::Pointer { pointee, .. })
                    if store.resolve_typedefs(*pointee).unwrap_or(*pointee) == tid
            )
    })
}

struct CursorAssignCtx<'a> {
    store: &'a TypeStore,
    cursors: &'a FastMap<String, (TypeId, u64, bool)>,
    step_aliases: &'a FastMap<String, (String, u64)>,
    ptr_bits: u16,
}

fn is_cursor_def_rhs_ok(
    name: &str,
    tid: TypeId,
    sz: u64,
    rhs: &AstExpr,
    ctx: &CursorAssignCtx<'_>,
) -> bool {
    let pr = peel_non_narrow_casts(rhs, ctx.ptr_bits, ctx.ptr_bits);
    let name_is_const = ctx.cursors.get(name).is_some_and(|&(_, _, c)| c);
    let max_pos_off = if (1..=64).contains(&ctx.ptr_bits) {
        gndli_ir::bit_mask(ctx.ptr_bits - 1) as u64
    } else {
        i64::MAX as u64
    };
    match_var_byte_off_wide(rhs, ctx.ptr_bits).is_some_and(|(base, off)| {
        off <= max_pos_off
            && (off == 0 || off.is_multiple_of(sz))
            && (base == name
                || ctx
                    .cursors
                    .get(base)
                    .is_some_and(|&(bt, _, bc)| bt == tid && (name_is_const || !bc)))
    }) || match &pr.kind {
        AstExprKind::Var(other) => {
            ctx.cursors
                .get(other)
                .is_some_and(|&(otid, _, oc)| otid == tid && (name_is_const || !oc))
                || ctx
                    .step_aliases
                    .get(other)
                    .is_some_and(|(b, off)| b == name && off.is_multiple_of(sz))
        }
        AstExprKind::Member { .. } => {
            struct_ptr_info(&pr.ty, ctx.store).is_some_and(|(mt, _)| mt == tid)
        }
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg,
        } => is_self_ref_field_deref(&pr.ty, arg, tid, ctx.cursors, ctx.store, ctx.ptr_bits),
        AstExprKind::Global { .. }
        | AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            ..
        }
        | AstExprKind::IntLit(0) => true,
        _ => false,
    }
}

fn check_cursor_assigns(
    stmts: &[AstStmt],
    store: &TypeStore,
    cursors: &FastMap<String, (TypeId, u64, bool)>,
    step_aliases: &FastMap<String, (String, u64)>,
    ptr_bits: u16,
    invalid: &mut FastSet<String>,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        invalid.extend(cursors.keys().cloned());
        return;
    }
    let ctx = CursorAssignCtx {
        store,
        cursors,
        step_aliases,
        ptr_bits,
    };
    for s in stmts {
        match &s.kind {
            AstStmtKind::Assign { lhs, rhs } => {
                if let AstExprKind::Var(n) = &lhs.kind
                    && let Some(&(tid, sz, _)) = cursors.get(n)
                    && !is_cursor_def_rhs_ok(n, tid, sz, rhs, &ctx)
                {
                    invalid.insert(n.clone());
                }
            }
            AstStmtKind::VarDecl {
                var,
                init: Some(rhs),
            } => {
                if let Some(&(tid, sz, _)) = cursors.get(&var.name)
                    && !is_cursor_def_rhs_ok(&var.name, tid, sz, rhs, &ctx)
                {
                    invalid.insert(var.name.clone());
                }
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                check_cursor_assigns(
                    then_body,
                    store,
                    cursors,
                    step_aliases,
                    ptr_bits,
                    invalid,
                    depth + 1,
                );
                if let Some(eb) = else_body {
                    check_cursor_assigns(
                        eb,
                        store,
                        cursors,
                        step_aliases,
                        ptr_bits,
                        invalid,
                        depth + 1,
                    );
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::Block(body) => {
                check_cursor_assigns(
                    body,
                    store,
                    cursors,
                    step_aliases,
                    ptr_bits,
                    invalid,
                    depth + 1,
                );
            }
            AstStmtKind::For {
                init, step, body, ..
            } => {
                if let Some(i) = init {
                    check_cursor_assigns(
                        core::slice::from_ref(i),
                        store,
                        cursors,
                        step_aliases,
                        ptr_bits,
                        invalid,
                        depth + 1,
                    );
                }
                if let Some(st) = step {
                    check_cursor_assigns(
                        core::slice::from_ref(st),
                        store,
                        cursors,
                        step_aliases,
                        ptr_bits,
                        invalid,
                        depth + 1,
                    );
                }
                check_cursor_assigns(
                    body,
                    store,
                    cursors,
                    step_aliases,
                    ptr_bits,
                    invalid,
                    depth + 1,
                );
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    check_cursor_assigns(
                        &a.body,
                        store,
                        cursors,
                        step_aliases,
                        ptr_bits,
                        invalid,
                        depth + 1,
                    );
                }
                if let Some(d) = default {
                    check_cursor_assigns(
                        d,
                        store,
                        cursors,
                        step_aliases,
                        ptr_bits,
                        invalid,
                        depth + 1,
                    );
                }
            }
            _ => {}
        }
    }
}
