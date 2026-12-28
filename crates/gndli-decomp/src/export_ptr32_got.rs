// SPDX-License-Identifier: MIT OR Apache-2.0
//! GOT-alias load rewriting and pre-increment stack-cursor detection for 32-bit guest exports.

use gndli_core::{FastMap, FastSet, ProgramView, new_fast_map, new_fast_set};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp,
    MAX_AST_DEPTH,
};

/// Rewrite 32-bit loads through a single-def global-plus-offset alias targeting a relocated
/// GOT/PLT function slot (e.g. ARM `got_base = gndli_data_1ff08 + 248; *(u32 *)(got_base + 40)`
/// -> `&printf`) into direct symbol addresses so LP64 cross-arch exports never read zero/32-bit
/// entries out of materialized `.data`/`.got` byte arrays.
pub(crate) fn rewrite_got_alias_loads(view: &ProgramView, funcs: &mut [AstFunc]) -> bool {
    use crate::display_refine::peel_casts;
    let Some(space) = view.default_space().map(|s| s.id) else {
        return false;
    };
    fn global_addr_of(e: &AstExpr, aliases: &FastMap<String, u64>) -> Option<u64> {
        let p = peel_casts(e);
        match &p.kind {
            AstExprKind::Global { addr, .. } => Some(addr.offset),
            AstExprKind::Var(n) => aliases.get(n).copied(),
            AstExprKind::Binary {
                op: AstBinaryOp::Add,
                lhs,
                rhs,
            } => {
                if let AstExprKind::IntLit(k) = rhs.kind
                    && k <= u128::from(u64::MAX)
                {
                    global_addr_of(lhs, aliases).and_then(|b| b.checked_add(k as u64))
                } else {
                    None
                }
            }
            _ => None,
        }
    }
    struct GotRwCtx<'a> {
        view: &'a ProgramView,
        space: gndli_core::AddressSpaceId,
        addr_taken: &'a FastSet<String>,
        changed: bool,
    }
    fn rw_lhs_expr(
        e: &mut AstExpr,
        ctx: &mut GotRwCtx<'_>,
        aliases: &FastMap<String, u64>,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        match &mut e.kind {
            AstExprKind::Unary {
                op: AstUnaryOp::Deref,
                arg,
            } => rw_expr(arg, ctx, aliases, d + 1),
            AstExprKind::Index { base, index } => {
                rw_expr(base, ctx, aliases, d + 1);
                rw_expr(index, ctx, aliases, d + 1);
            }
            AstExprKind::Member { base, .. } => rw_expr(base, ctx, aliases, d + 1),
            AstExprKind::Cast { expr, .. } => rw_lhs_expr(expr, ctx, aliases, d + 1),
            _ => {}
        }
    }
    fn rw_expr(e: &mut AstExpr, ctx: &mut GotRwCtx<'_>, aliases: &FastMap<String, u64>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        if let AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            arg,
        } = &mut e.kind
        {
            rw_lhs_expr(arg, ctx, aliases, d + 1);
            return;
        }
        if let AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg,
        } = &e.kind
            && e.ty.bit_width() == 32
            && let Some(off) = global_addr_of(arg, aliases)
            && let Some(sym_name) = crate::lower_fields::resolve_got_func_symbol(
                ctx.view,
                gndli_core::Address::new(ctx.space, off),
            )
        {
            let got_addr = gndli_core::Address::new(ctx.space, off);
            let origin = e.origin_addr;
            let u8_ptr = AstType::ptr(AstType::uint(8));
            let addr_expr = AstExpr::new(
                AstExprKind::Unary {
                    op: AstUnaryOp::AddrOf,
                    arg: Box::new(AstExpr::new(
                        AstExprKind::Global {
                            name: sym_name,
                            addr: got_addr,
                        },
                        AstType::Void,
                        origin,
                    )),
                },
                AstType::ptr(AstType::Void),
                origin,
            );
            // Cast through `uint8_t *` so assigning `&printf` (a function pointer) to a widened
            // `uint8_t *` spill/local does not bypass `emit_c_coerced_helper` via `is_void_ptr()`.
            *e = AstExpr::new(
                AstExprKind::Cast {
                    target: u8_ptr.clone(),
                    expr: Box::new(addr_expr),
                },
                u8_ptr,
                origin,
            );
            ctx.changed = true;
            return;
        }
        crate::display_refine::for_each_child_expr_mut(e, &mut |c| {
            rw_expr(c, ctx, aliases, d + 1);
        });
    }
    fn rw_stmts(
        stmts: &mut [AstStmt],
        ctx: &mut GotRwCtx<'_>,
        aliases: &mut FastMap<String, u64>,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            aliases.clear();
            return;
        }
        for s in stmts {
            match &mut s.kind {
                AstStmtKind::VarDecl { var, init: Some(e) } => {
                    rw_expr(e, ctx, aliases, 0);
                    if !ctx.addr_taken.contains(&var.name)
                        && let Some(off) = global_addr_of(e, aliases)
                    {
                        aliases.insert(var.name.clone(), off);
                    }
                }
                AstStmtKind::Assign { lhs, rhs } => {
                    rw_expr(rhs, ctx, aliases, 0);
                    if let AstExprKind::Var(n) = &lhs.kind {
                        if !ctx.addr_taken.contains(n)
                            && let Some(off) = global_addr_of(rhs, aliases)
                        {
                            aliases.insert(n.clone(), off);
                        } else {
                            aliases.remove(n);
                        }
                    } else {
                        rw_lhs_expr(lhs, ctx, aliases, 0);
                    }
                }
                AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                    rw_expr(e, ctx, aliases, 0);
                }
                AstStmtKind::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    rw_expr(cond, ctx, aliases, 0);
                    let mut t_a = aliases.clone();
                    let mut e_a = aliases.clone();
                    rw_stmts(then_body, ctx, &mut t_a, d + 1);
                    if let Some(eb) = else_body {
                        rw_stmts(eb, ctx, &mut e_a, d + 1);
                    }
                    aliases.retain(|k, v| t_a.get(k) == Some(v) && e_a.get(k) == Some(v));
                }
                AstStmtKind::Block(b) => rw_stmts(b, ctx, aliases, d + 1),
                AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                    let mut sub = aliases.clone();
                    let mut written = new_fast_set();
                    collect_written_vars(body, &mut written, 0);
                    for w in &written {
                        sub.remove(w);
                        aliases.remove(w);
                    }
                    rw_expr(cond, ctx, &sub, 0);
                    rw_stmts(body, ctx, &mut sub, d + 1);
                }
                AstStmtKind::For {
                    init,
                    cond,
                    step,
                    body,
                } => {
                    if let Some(i) = init {
                        rw_stmts(core::slice::from_mut(i), ctx, aliases, d + 1);
                    }
                    let mut sub = aliases.clone();
                    let mut written = new_fast_set();
                    collect_written_vars(body, &mut written, 0);
                    if let Some(st) = step {
                        collect_written_vars(core::slice::from_ref(st), &mut written, 0);
                    }
                    for w in &written {
                        sub.remove(w);
                        aliases.remove(w);
                    }
                    if let Some(c) = cond {
                        rw_expr(c, ctx, &sub, 0);
                    }
                    rw_stmts(body, ctx, &mut sub, d + 1);
                    if let Some(st) = step {
                        rw_stmts(core::slice::from_mut(st), ctx, &mut sub, d + 1);
                    }
                }
                AstStmtKind::Switch {
                    selector,
                    arms,
                    default,
                } => {
                    rw_expr(selector, ctx, aliases, 0);
                    for a in arms {
                        let mut sub = aliases.clone();
                        rw_stmts(&mut a.body, ctx, &mut sub, d + 1);
                    }
                    if let Some(df) = default {
                        let mut sub = aliases.clone();
                        rw_stmts(df, ctx, &mut sub, d + 1);
                    }
                    aliases.clear();
                }
                AstStmtKind::Label(_) => aliases.clear(),
                _ => {}
            }
        }
    }
    fn collect_written_vars(stmts: &[AstStmt], out: &mut FastSet<String>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        for s in stmts {
            match &s.kind {
                AstStmtKind::Assign { lhs, .. } => {
                    if let AstExprKind::Var(n) = &lhs.kind {
                        out.insert(n.clone());
                    }
                }
                AstStmtKind::VarDecl { var, .. } => {
                    out.insert(var.name.clone());
                }
                AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    collect_written_vars(then_body, out, d + 1);
                    if let Some(eb) = else_body {
                        collect_written_vars(eb, out, d + 1);
                    }
                }
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::Block(body) => collect_written_vars(body, out, d + 1),
                AstStmtKind::For {
                    init, step, body, ..
                } => {
                    if let Some(i) = init {
                        collect_written_vars(core::slice::from_ref(i), out, d + 1);
                    }
                    if let Some(st) = step {
                        collect_written_vars(core::slice::from_ref(st), out, d + 1);
                    }
                    collect_written_vars(body, out, d + 1);
                }
                AstStmtKind::Switch { arms, default, .. } => {
                    for a in arms {
                        collect_written_vars(&a.body, out, d + 1);
                    }
                    if let Some(df) = default {
                        collect_written_vars(df, out, d + 1);
                    }
                }
                _ => {}
            }
        }
    }
    let mut changed = false;
    for f in funcs.iter_mut() {
        let addr_taken = crate::ast_simplify::collect_addr_taken(&f.body);
        let mut ctx = GotRwCtx {
            view,
            space,
            addr_taken: &addr_taken,
            changed: false,
        };
        let mut aliases = new_fast_map();
        rw_stmts(&mut f.body, &mut ctx, &mut aliases, 0);
        changed |= ctx.changed;
    }
    changed
}

/// Return `true` if `var` is a pre-increment byte cursor (e.g. GCC ARM `ldrb r3, [r2, #1]!`
/// lowered as `p = stack_frame + (buf - 1); do { ...; ++p; ... *p ... } while ...`) that is
/// never directly dereferenced before being incremented by `>= 1` and never decremented.
pub(crate) fn var_is_pre_inc_cursor(stmts: &[AstStmt], var: &str) -> bool {
    let mut saw_decl = false;
    let mut found_inc = false;
    for s in stmts {
        if !saw_decl {
            if matches!(&s.kind, AstStmtKind::VarDecl { var: v, .. } if v.name == var) {
                saw_decl = true;
            }
            continue;
        }
        if stmt_decrements_var(s, var, 0) {
            return false;
        }
        if found_inc {
            continue;
        }
        match &s.kind {
            AstStmtKind::DoWhile { body, .. } => {
                for bs in body {
                    if let AstStmtKind::Assign { lhs, rhs } = &bs.kind
                        && matches!(&lhs.kind, AstExprKind::Var(n) if n == var)
                    {
                        if matches!(
                            &rhs.kind,
                            AstExprKind::Binary {
                                op: AstBinaryOp::Add,
                                lhs: rl,
                                rhs: rr,
                            } if matches!(&rl.kind, AstExprKind::Var(n) if n == var)
                                && matches!(rr.kind, AstExprKind::IntLit(k) if (1..=8).contains(&k))
                        ) {
                            found_inc = true;
                            break;
                        }
                        return false;
                    }
                    if stmt_reads_var_raw(bs, var, 0) {
                        return false;
                    }
                }
                if !found_inc {
                    return false;
                }
            }
            _ => {
                if stmt_reads_var_raw(s, var, 0) {
                    return false;
                }
            }
        }
    }
    found_inc
}

fn stmt_decrements_var(s: &AstStmt, var: &str, d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return true;
    }
    fn expr_sub(e: &AstExpr, var: &str, d: usize) -> bool {
        if d > MAX_AST_DEPTH {
            return true;
        }
        if let AstExprKind::Binary {
            op: AstBinaryOp::Sub,
            lhs,
            rhs,
        } = &e.kind
            && matches!(&crate::display_refine::peel_casts(lhs).kind, AstExprKind::Var(n) if n == var)
            && !crate::display_refine::peel_casts(rhs).ty.is_ptr()
        {
            return true;
        }
        let mut hit = false;
        crate::display_refine::for_each_child_expr(e, &mut |c| {
            if !hit && expr_sub(c, var, d + 1) {
                hit = true;
            }
        });
        hit
    }
    match &s.kind {
        AstStmtKind::Assign { lhs, rhs } => expr_sub(lhs, var, 0) || expr_sub(rhs, var, 0),
        AstStmtKind::VarDecl { init: Some(e), .. }
        | AstStmtKind::Expr(e)
        | AstStmtKind::Return(Some(e)) => expr_sub(e, var, 0),
        AstStmtKind::If {
            cond,
            then_body,
            else_body,
        } => {
            expr_sub(cond, var, 0)
                || then_body.iter().any(|x| stmt_decrements_var(x, var, d + 1))
                || else_body
                    .as_deref()
                    .is_some_and(|eb| eb.iter().any(|x| stmt_decrements_var(x, var, d + 1)))
        }
        AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
            expr_sub(cond, var, 0) || body.iter().any(|x| stmt_decrements_var(x, var, d + 1))
        }
        AstStmtKind::Block(b) => b.iter().any(|x| stmt_decrements_var(x, var, d + 1)),
        _ => false,
    }
}

fn stmt_reads_var_raw(s: &AstStmt, var: &str, d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return true;
    }
    fn expr_bad(e: &AstExpr, var: &str, d: usize) -> bool {
        if d > MAX_AST_DEPTH {
            return true;
        }
        match &e.kind {
            AstExprKind::Binary {
                op: AstBinaryOp::Add,
                lhs,
                rhs,
            } if matches!(&crate::display_refine::peel_casts(lhs).kind, AstExprKind::Var(n) if n == var)
                && matches!(rhs.kind, AstExprKind::IntLit(k) if (1..=64).contains(&k)) =>
            {
                false
            }
            AstExprKind::Var(n) => n == var,
            _ => {
                let mut hit = false;
                crate::display_refine::for_each_child_expr(e, &mut |c| {
                    if !hit && expr_bad(c, var, d + 1) {
                        hit = true;
                    }
                });
                hit
            }
        }
    }
    match &s.kind {
        AstStmtKind::Assign { lhs, rhs } => expr_bad(lhs, var, 0) || expr_bad(rhs, var, 0),
        AstStmtKind::VarDecl { init: Some(e), .. }
        | AstStmtKind::Expr(e)
        | AstStmtKind::Return(Some(e)) => expr_bad(e, var, 0),
        AstStmtKind::If {
            cond,
            then_body,
            else_body,
        } => {
            expr_bad(cond, var, 0)
                || then_body.iter().any(|x| stmt_reads_var_raw(x, var, d + 1))
                || else_body
                    .as_deref()
                    .is_some_and(|eb| eb.iter().any(|x| stmt_reads_var_raw(x, var, d + 1)))
        }
        AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
            expr_bad(cond, var, 0) || body.iter().any(|x| stmt_reads_var_raw(x, var, d + 1))
        }
        AstStmtKind::Block(b) => b.iter().any(|x| stmt_reads_var_raw(x, var, d + 1)),
        AstStmtKind::VarDecl { init: None, .. }
        | AstStmtKind::Return(None)
        | AstStmtKind::Comment(_) => false,
        _ => true,
    }
}
