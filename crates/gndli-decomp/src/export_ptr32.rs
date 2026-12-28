// SPDX-License-Identifier: MIT OR Apache-2.0
//! 32-bit-guest pointer-local widening for cross-arch TU exports ([`crate::export`] and
//! [`crate::export_rs`]).
//!
//! On 32-bit guests (such as ARM32/Thumb-2), register-allocated pointers (`gndli_rodata_* + k`,
//! `stack_frame + k`, `getenv(...)`, etc.) frequently receive `uint32_t` local types. When
//! recompiled natively on an LP64 host (`x86_64`), assigning a 64-bit pointer into `uint32_t`
//! truncates the upper 32 bits and causes immediate `SIGSEGV`. This pass conservatively promotes
//! non-address-taken `uint32_t` locals whose **every** assignment derives from a pointer (or null
//! / pointer +/- integer offset) and whose **every** use is compatible with a byte pointer
//! `uint8_t *` (which has native `uintptr_t` width on both 32-bit and 64-bit targets).

use gndli_core::{FastMap, FastSet, ProgramView, new_fast_map, new_fast_set};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp,
    MAX_AST_DEPTH,
};

/// Widen eligible `uint32_t` pointer-carrying locals, `params`, `ret_ty`, and non-escaping
/// 4-byte `stack_frame` pointer spill slots to `uint8_t *` on 32-bit guest exports.
pub(crate) fn widen_32bit_ptr_locals(view: &ProgramView, funcs: &mut [AstFunc]) {
    let ptr_bits = view
        .default_space()
        .map_or(64u16, |s| u16::from(s.addr_bytes.max(1)) * 8);
    if ptr_bits != 32 {
        return;
    }
    let addr_taken_fns = crate::export_ptr32_ip::collect_addr_taken_funcs(view, funcs);
    for _round in 0..4 {
        let mut changed = crate::export_ptr32_got::rewrite_got_alias_loads(view, funcs);
        let fn_ret_ptr: FastSet<String> = funcs
            .iter()
            .filter(|f| f.ret_ty.is_ptr())
            .map(|f| f.name.clone())
            .collect();
        for f in funcs.iter_mut() {
            if crate::export_ptr32_ext::promote_stack_ptr_spills(f, &fn_ret_ptr) {
                changed = true;
            }
            if widen_func_ptr_locals(f, &fn_ret_ptr) {
                changed = true;
            }
        }
        if crate::export_ptr32_ip::widen_interproc_sigs(funcs, &addr_taken_fns, &fn_ret_ptr) {
            changed = true;
        }
        if !changed {
            break;
        }
    }
}

pub(crate) fn is_u32_like(ty: &AstType) -> bool {
    matches!(
        ty,
        AstType::Int {
            bits: 32,
            signed: false
        } | AstType::Unknown { bits: 32 }
    )
}

fn widen_func_ptr_locals(func: &mut AstFunc, fn_ret_ptr: &FastSet<String>) -> bool {
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let mut env: FastMap<String, AstType> = new_fast_map();
    for p in &func.params {
        env.insert(p.name.clone(), p.ty.clone());
    }
    let mut cands: FastSet<String> = new_fast_set();
    for l in &func.locals {
        env.insert(l.name.clone(), l.ty.clone());
        if is_u32_like(&l.ty) && !addr_taken.contains(&l.name) {
            cands.insert(l.name.clone());
        }
    }
    collect_decl_cands(&func.body, &addr_taken, &mut env, &mut cands, 0);
    if cands.is_empty() {
        return false;
    }

    // Disqualify locals used in non-pointer scalar ops (mul/div/rem/shifts/bitwise/sign-casts).
    let mut banned: FastSet<String> = new_fast_set();
    collect_banned_uses(&func.body, &cands, &mut banned, 0);
    cands.retain(|n| !banned.contains(n));
    if cands.is_empty() {
        return false;
    }

    // Fixed-point: `promoted` contains candidates initialized/assigned at least once from a
    // pointer-derived expression and never assigned from a definitely non-pointer expression.
    let mut promoted: FastSet<String> = new_fast_set();
    for _ in 0..8 {
        let mut next_banned = new_fast_set();
        let mut has_ptr_def = new_fast_set();
        let mut dctx = DefCheckCtx {
            cands: &cands,
            env: &env,
            promoted: &promoted,
            fn_ret_ptr,
            has_ptr_def: &mut has_ptr_def,
            banned: &mut next_banned,
        };
        check_defs(&func.body, &mut dctx, 0);
        cands.retain(|n| !next_banned.contains(n));
        let new_promoted: FastSet<String> = has_ptr_def
            .into_iter()
            .filter(|n| cands.contains(n))
            .collect();
        if new_promoted == promoted {
            break;
        }
        promoted = new_promoted;
    }
    if promoted.is_empty() {
        return false;
    }

    let u8_ptr = AstType::ptr(AstType::uint(8));
    for l in &mut func.locals {
        if promoted.contains(&l.name) {
            l.ty = u8_ptr.clone();
        }
    }
    rewrite_promoted_stmts(&mut func.body, &promoted, &u8_ptr, 0);
    true
}

fn collect_decl_cands(
    stmts: &[AstStmt],
    addr_taken: &FastSet<String>,
    env: &mut FastMap<String, AstType>,
    cands: &mut FastSet<String>,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::VarDecl { var, .. } => {
                env.entry(var.name.clone())
                    .or_insert_with(|| var.ty.clone());
                if is_u32_like(&var.ty) && !addr_taken.contains(&var.name) {
                    cands.insert(var.name.clone());
                }
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                collect_decl_cands(then_body, addr_taken, env, cands, depth + 1);
                if let Some(eb) = else_body {
                    collect_decl_cands(eb, addr_taken, env, cands, depth + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::Block(body) => {
                collect_decl_cands(body, addr_taken, env, cands, depth + 1)
            }
            AstStmtKind::For { init, body, .. } => {
                if let Some(i) = init {
                    collect_decl_cands(core::slice::from_ref(i), addr_taken, env, cands, depth + 1);
                }
                collect_decl_cands(body, addr_taken, env, cands, depth + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    collect_decl_cands(&a.body, addr_taken, env, cands, depth + 1);
                }
                if let Some(d) = default {
                    collect_decl_cands(d, addr_taken, env, cands, depth + 1);
                }
            }
            _ => {}
        }
    }
}

pub(crate) fn collect_banned_uses(
    stmts: &[AstStmt],
    cands: &FastSet<String>,
    banned: &mut FastSet<String>,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    fn ban_vars_in(e: &AstExpr, cands: &FastSet<String>, banned: &mut FastSet<String>, d: usize) {
        if d > 64 {
            return;
        }
        match &e.kind {
            AstExprKind::Var(n) if cands.contains(n) => {
                banned.insert(n.clone());
            }
            AstExprKind::Cast { expr: inn, .. } => ban_vars_in(inn, cands, banned, d + 1),
            _ => {}
        }
    }
    fn walk_e(e: &AstExpr, cands: &FastSet<String>, banned: &mut FastSet<String>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        match &e.kind {
            AstExprKind::Binary { op, lhs, rhs } => {
                if matches!(
                    op,
                    AstBinaryOp::Mul
                        | AstBinaryOp::Div
                        | AstBinaryOp::Rem
                        | AstBinaryOp::Shl
                        | AstBinaryOp::Shr
                        | AstBinaryOp::BitAnd
                        | AstBinaryOp::BitOr
                        | AstBinaryOp::BitXor
                ) || (matches!(
                    op,
                    AstBinaryOp::Lt | AstBinaryOp::Le | AstBinaryOp::Gt | AstBinaryOp::Ge
                ) && (matches!(lhs.ty, AstType::Int { signed: true, .. })
                    || matches!(rhs.ty, AstType::Int { signed: true, .. })))
                {
                    ban_vars_in(lhs, cands, banned, 0);
                    ban_vars_in(rhs, cands, banned, 0);
                }
                walk_e(lhs, cands, banned, d + 1);
                walk_e(rhs, cands, banned, d + 1);
            }
            AstExprKind::Unary {
                op: AstUnaryOp::Neg | AstUnaryOp::BitNot,
                arg,
            } => {
                ban_vars_in(arg, cands, banned, 0);
                walk_e(arg, cands, banned, d + 1);
            }
            AstExprKind::Cast { target, expr: inn }
                if matches!(target, AstType::Float { .. })
                    || matches!(target, AstType::Int { bits, .. } if *bits < 32) =>
            {
                ban_vars_in(inn, cands, banned, 0);
                walk_e(inn, cands, banned, d + 1);
            }
            AstExprKind::Unary { arg, .. }
            | AstExprKind::Cast { expr: arg, .. }
            | AstExprKind::Member { base: arg, .. } => walk_e(arg, cands, banned, d + 1),
            AstExprKind::Index { base, index } => {
                walk_e(base, cands, banned, d + 1);
                walk_e(index, cands, banned, d + 1);
            }
            AstExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                walk_e(cond, cands, banned, d + 1);
                walk_e(then_expr, cands, banned, d + 1);
                walk_e(else_expr, cands, banned, d + 1);
            }
            AstExprKind::Call { callee, args, .. } => {
                walk_e(callee, cands, banned, d + 1);
                for a in args {
                    walk_e(a, cands, banned, d + 1);
                }
            }
            _ => {}
        }
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => walk_e(e, cands, banned, 0),
            AstStmtKind::Assign { lhs, rhs } => {
                // Storing a promoted local directly into a 32-bit memory slot loses upper bits on LP64,
                // but `emit_c_coerced` casts cleanly; don't ban on RHS store since pointer-valued vars
                // passed elsewhere still benefit, unless LHS is a non-Var deref of `uint32_t` where
                // it's cast back on load (still safe to ban only arithmetic).
                if !matches!(lhs.kind, AstExprKind::Var(_)) {
                    walk_e(lhs, cands, banned, 0);
                }
                walk_e(rhs, cands, banned, 0);
            }
            AstStmtKind::VarDecl { init: Some(e), .. } => walk_e(e, cands, banned, 0),
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                walk_e(cond, cands, banned, 0);
                collect_banned_uses(then_body, cands, banned, depth + 1);
                if let Some(eb) = else_body {
                    collect_banned_uses(eb, cands, banned, depth + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                walk_e(cond, cands, banned, 0);
                collect_banned_uses(body, cands, banned, depth + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    collect_banned_uses(core::slice::from_ref(i), cands, banned, depth + 1);
                }
                if let Some(c) = cond {
                    walk_e(c, cands, banned, 0);
                }
                if let Some(st) = step {
                    collect_banned_uses(core::slice::from_ref(st), cands, banned, depth + 1);
                }
                collect_banned_uses(body, cands, banned, depth + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                ban_vars_in(selector, cands, banned, 0);
                walk_e(selector, cands, banned, 0);
                for a in arms {
                    collect_banned_uses(&a.body, cands, banned, depth + 1);
                }
                if let Some(d) = default {
                    collect_banned_uses(d, cands, banned, depth + 1);
                }
            }
            AstStmtKind::Block(b) => collect_banned_uses(b, cands, banned, depth + 1),
            _ => {}
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum DefKind {
    Ptr,
    Null,
    Other,
}

pub(crate) fn classify_rhs_with_funcs(
    e: &AstExpr,
    self_name: &str,
    env: &FastMap<String, AstType>,
    promoted: &FastSet<String>,
    fn_ret_ptr: &FastSet<String>,
    d: usize,
) -> DefKind {
    if d > 32 {
        return DefKind::Other;
    }
    match &e.kind {
        AstExprKind::IntLit(0) => DefKind::Null,
        AstExprKind::StrLit(_) => DefKind::Ptr,
        AstExprKind::Var(n) => {
            if n == "stack_frame"
                || n == self_name
                || promoted.contains(n)
                || env
                    .get(n)
                    .is_some_and(|t| t.is_ptr() || matches!(t, AstType::Array { .. }))
                || e.ty.is_ptr()
            {
                DefKind::Ptr
            } else {
                DefKind::Other
            }
        }
        AstExprKind::Global { .. } => {
            if e.ty.is_ptr() || matches!(e.ty, AstType::Array { .. }) {
                DefKind::Ptr
            } else {
                DefKind::Other
            }
        }
        AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            ..
        } => DefKind::Ptr,
        AstExprKind::Call { callee, .. } => {
            if e.ty.is_ptr()
                || matches!(&callee.kind, AstExprKind::Global { name, .. } if fn_ret_ptr.contains(name))
            {
                DefKind::Ptr
            } else {
                DefKind::Other
            }
        }
        AstExprKind::Cast { target, expr: inn } => {
            if target.is_ptr()
                || is_u32_like(target)
                || matches!(target, AstType::Int { bits: 64, .. })
            {
                classify_rhs_with_funcs(inn, self_name, env, promoted, fn_ret_ptr, d + 1)
            } else {
                DefKind::Other
            }
        }
        AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs,
            rhs,
        } => {
            let lk = classify_rhs_with_funcs(lhs, self_name, env, promoted, fn_ret_ptr, d + 1);
            let rk = classify_rhs_with_funcs(rhs, self_name, env, promoted, fn_ret_ptr, d + 1);
            match (lk, rk) {
                (DefKind::Ptr, DefKind::Other | DefKind::Null)
                | (DefKind::Other | DefKind::Null, DefKind::Ptr) => DefKind::Ptr,
                _ => DefKind::Other,
            }
        }
        AstExprKind::Binary {
            op: AstBinaryOp::Sub,
            lhs,
            rhs,
        } => {
            if classify_rhs_with_funcs(lhs, self_name, env, promoted, fn_ret_ptr, d + 1)
                == DefKind::Ptr
                && classify_rhs_with_funcs(rhs, self_name, env, promoted, fn_ret_ptr, d + 1)
                    != DefKind::Ptr
            {
                DefKind::Ptr
            } else {
                DefKind::Other
            }
        }
        _ => DefKind::Other,
    }
}

pub(crate) struct DefCheckCtx<'a> {
    pub(crate) cands: &'a FastSet<String>,
    pub(crate) env: &'a FastMap<String, AstType>,
    pub(crate) promoted: &'a FastSet<String>,
    pub(crate) fn_ret_ptr: &'a FastSet<String>,
    pub(crate) has_ptr_def: &'a mut FastSet<String>,
    pub(crate) banned: &'a mut FastSet<String>,
}

fn record_def(name: &str, rhs: &AstExpr, ctx: &mut DefCheckCtx<'_>) {
    if !ctx.cands.contains(name) {
        return;
    }
    match classify_rhs_with_funcs(rhs, name, ctx.env, ctx.promoted, ctx.fn_ret_ptr, 0) {
        DefKind::Ptr => {
            if !is_self_only(rhs, name) {
                ctx.has_ptr_def.insert(name.to_string());
            }
        }
        DefKind::Null => {}
        DefKind::Other => {
            ctx.banned.insert(name.to_string());
        }
    }
}

pub(crate) fn check_defs(stmts: &[AstStmt], ctx: &mut DefCheckCtx<'_>, depth: usize) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::VarDecl { var, init: Some(e) } => {
                record_def(&var.name, e, ctx);
            }
            AstStmtKind::Assign { lhs, rhs } => {
                if let AstExprKind::Var(n) = &lhs.kind {
                    record_def(n, rhs, ctx);
                }
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                check_defs(then_body, ctx, depth + 1);
                if let Some(eb) = else_body {
                    check_defs(eb, ctx, depth + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::Block(body) => {
                check_defs(body, ctx, depth + 1);
            }
            AstStmtKind::For {
                init, step, body, ..
            } => {
                if let Some(i) = init {
                    check_defs(core::slice::from_ref(i), ctx, depth + 1);
                }
                if let Some(st) = step {
                    check_defs(core::slice::from_ref(st), ctx, depth + 1);
                }
                check_defs(body, ctx, depth + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    check_defs(&a.body, ctx, depth + 1);
                }
                if let Some(d) = default {
                    check_defs(d, ctx, depth + 1);
                }
            }
            _ => {}
        }
    }
}

fn is_self_only(e: &AstExpr, name: &str) -> bool {
    match &e.kind {
        AstExprKind::Var(n) => n == name,
        AstExprKind::Cast { expr: inn, .. } => is_self_only(inn, name),
        AstExprKind::Binary {
            op: AstBinaryOp::Add | AstBinaryOp::Sub,
            lhs,
            rhs,
        } => is_self_only(lhs, name) || is_self_only(rhs, name),
        _ => false,
    }
}

fn is_unsigned_u32(ty: &AstType) -> bool {
    matches!(
        ty,
        AstType::Int {
            bits: 32,
            signed: false
        } | AstType::Unknown { bits: 32 }
    )
}

pub(crate) fn strip_trunc_u32_ptr_cast(
    e: &mut AstExpr,
    promoted: &FastSet<String>,
    u8_ptr: &AstType,
    in_ptr_ctx: bool,
    d: usize,
) {
    if d > MAX_AST_DEPTH {
        return;
    }
    match &mut e.kind {
        AstExprKind::Var(n) if promoted.contains(n) => {
            e.ty = u8_ptr.clone();
        }
        AstExprKind::Cast { target, expr: inn } => {
            let child_ptr = target.is_ptr() || (in_ptr_ctx && is_unsigned_u32(target));
            strip_trunc_u32_ptr_cast(inn, promoted, u8_ptr, child_ptr, d + 1);
            if in_ptr_ctx
                && is_unsigned_u32(target)
                && (inn.ty.is_ptr() || matches!(inn.ty, AstType::Array { .. }))
            {
                *e = AstExpr::new(
                    AstExprKind::Cast {
                        target: u8_ptr.clone(),
                        expr: inn.clone(),
                    },
                    u8_ptr.clone(),
                    e.origin_addr,
                );
            }
        }
        AstExprKind::Binary { op, lhs, rhs } => {
            let is_add_sub = matches!(op, AstBinaryOp::Add | AstBinaryOp::Sub);
            let is_eq = matches!(op, AstBinaryOp::Eq | AstBinaryOp::Ne);
            let child_ptr = (is_add_sub && in_ptr_ctx) || is_eq;
            strip_trunc_u32_ptr_cast(lhs, promoted, u8_ptr, child_ptr, d + 1);
            strip_trunc_u32_ptr_cast(rhs, promoted, u8_ptr, child_ptr, d + 1);
            let l_pa = lhs.ty.is_ptr() || matches!(lhs.ty, AstType::Array { .. });
            let r_pa = rhs.ty.is_ptr() || matches!(rhs.ty, AstType::Array { .. });
            if is_add_sub
                && in_ptr_ctx
                && (l_pa || r_pa)
                && !(l_pa && r_pa)
                && is_unsigned_u32(&e.ty)
            {
                e.ty = u8_ptr.clone();
            }
        }
        AstExprKind::Unary { op, arg } => {
            let child_ptr = *op == AstUnaryOp::Deref;
            strip_trunc_u32_ptr_cast(arg, promoted, u8_ptr, child_ptr, d + 1);
        }
        AstExprKind::Member { base, is_arrow, .. } => {
            strip_trunc_u32_ptr_cast(base, promoted, u8_ptr, *is_arrow, d + 1);
        }
        AstExprKind::Index { base, index } => {
            strip_trunc_u32_ptr_cast(base, promoted, u8_ptr, true, d + 1);
            strip_trunc_u32_ptr_cast(index, promoted, u8_ptr, false, d + 1);
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            strip_trunc_u32_ptr_cast(cond, promoted, u8_ptr, false, d + 1);
            strip_trunc_u32_ptr_cast(then_expr, promoted, u8_ptr, in_ptr_ctx, d + 1);
            strip_trunc_u32_ptr_cast(else_expr, promoted, u8_ptr, in_ptr_ctx, d + 1);
        }
        AstExprKind::Call { callee, args, .. } => {
            strip_trunc_u32_ptr_cast(callee, promoted, u8_ptr, true, d + 1);
            for a in args {
                strip_trunc_u32_ptr_cast(a, promoted, u8_ptr, false, d + 1);
            }
        }
        _ => {}
    }
}

pub(crate) fn rewrite_promoted_stmts(
    stmts: &mut [AstStmt],
    promoted: &FastSet<String>,
    u8_ptr: &AstType,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::VarDecl { var, init } => {
                let is_prom = promoted.contains(&var.name);
                if is_prom {
                    var.ty = u8_ptr.clone();
                }
                if let Some(e) = init {
                    strip_trunc_u32_ptr_cast(e, promoted, u8_ptr, is_prom || var.ty.is_ptr(), 0);
                }
            }
            AstStmtKind::Assign { lhs, rhs } => {
                let lhs_ptr = matches!(&lhs.kind, AstExprKind::Var(n) if promoted.contains(n))
                    || lhs.ty.is_ptr();
                strip_trunc_u32_ptr_cast(lhs, promoted, u8_ptr, true, 0);
                strip_trunc_u32_ptr_cast(rhs, promoted, u8_ptr, lhs_ptr, 0);
            }
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                strip_trunc_u32_ptr_cast(e, promoted, u8_ptr, false, 0);
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                strip_trunc_u32_ptr_cast(cond, promoted, u8_ptr, false, 0);
                rewrite_promoted_stmts(then_body, promoted, u8_ptr, depth + 1);
                if let Some(eb) = else_body {
                    rewrite_promoted_stmts(eb, promoted, u8_ptr, depth + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                strip_trunc_u32_ptr_cast(cond, promoted, u8_ptr, false, 0);
                rewrite_promoted_stmts(body, promoted, u8_ptr, depth + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    rewrite_promoted_stmts(core::slice::from_mut(i), promoted, u8_ptr, depth + 1);
                }
                if let Some(c) = cond {
                    strip_trunc_u32_ptr_cast(c, promoted, u8_ptr, false, 0);
                }
                if let Some(st) = step {
                    rewrite_promoted_stmts(core::slice::from_mut(st), promoted, u8_ptr, depth + 1);
                }
                rewrite_promoted_stmts(body, promoted, u8_ptr, depth + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                strip_trunc_u32_ptr_cast(selector, promoted, u8_ptr, false, 0);
                for a in arms {
                    rewrite_promoted_stmts(&mut a.body, promoted, u8_ptr, depth + 1);
                }
                if let Some(d) = default {
                    rewrite_promoted_stmts(d, promoted, u8_ptr, depth + 1);
                }
            }
            AstStmtKind::Block(b) => rewrite_promoted_stmts(b, promoted, u8_ptr, depth + 1),
            _ => {}
        }
    }
}
