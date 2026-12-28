// SPDX-License-Identifier: MIT OR Apache-2.0
//! Additional display-only structural readability passes invoked by [`crate::display_refine`].
//!
//! Runs strictly on the display AST clone (leaving `out.ast` untouched for compilable `export_tu`
//! and `export_rs_tu` output).

use std::collections::BTreeSet;

use gndli_core::{Endianness, FastMap, FastSet, Perms, ProgramView, new_fast_map};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp,
    MAX_AST_DEPTH,
};
use crate::ast_struct_opt::{expr_struct_eq, stmts_struct_eq};
use crate::display_refine::{for_each_child_expr_mut, peel_casts, walk_stmt_exprs_mut};
use crate::display_slots::collect_var_stats;

/// Pre-struct-promotion display cleanups: inline adjacent single-use `p = base + const` aliases
/// so `struct_promote` recognizes `*(T *)p` as a struct field (e.g. `var_14 = var_19 + 3` ->
/// `var_19->meta.tag`), and fold unnamed `*(T *)rodata_<hex>` scalar loads into integer constants.
pub(crate) fn refine_idioms_pre_struct(func: &mut AstFunc, view: &ProgramView) {
    inline_single_use_ptr_offsets(func);
    fold_unnamed_rodata_scalars(func, view);
}

/// Post-struct-promotion display cleanups.
pub(crate) fn refine_idioms_post_struct(func: &mut AstFunc, view: &ProgramView) {
    let ptr_bytes = view
        .default_space()
        .map_or(8u64, |s| u64::from(s.addr_bytes.max(1)));
    let env = collect_type_env(func);
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let stats = collect_var_stats(func);
    let mut all_reads: FastMap<String, usize> = new_fast_map();
    count_var_non_lhs_reads(&func.body, &mut all_reads, 0);
    if view.endian() == Endianness::Little {
        let pctx = crate::display_struct_stores::PackedCtx {
            env: &env,
            store: view.types(),
            reads: &all_reads,
            addr_taken: &addr_taken,
            stats: &stats,
            ptr_bits: (ptr_bytes * 8) as u16,
        };
        crate::display_struct_stores::split_packed_u64_struct_stores(&mut func.body, &pctx, 0);
    }
    let mut body = core::mem::take(&mut func.body);
    body = merge_adjacent_same_cond_ifs(body, &addr_taken, 0);
    body = factor_loop_continue_tails(body, false, 0);
    func.body = body;
    crate::display_expr_opt::simplify_display_exprs_stmts(&mut func.body, &env, ptr_bytes, 0);
    crate::display_expr_opt::retype_uniform_scalar_ptrs(func, ptr_bytes);
    crate::display_expr_opt::forward_spilled_fn_ptr_calls(func, view, ptr_bytes);
    // Refresh `env` because `retype_uniform_scalar_ptrs` may update local pointer types.
    let fresh_env = collect_type_env(func);
    crate::display_struct_stores::promote_struct_edge_fields(
        &mut func.body,
        &fresh_env,
        view,
        ptr_bytes,
    );
}

fn collect_type_env(func: &AstFunc) -> FastMap<String, AstType> {
    let mut env = new_fast_map();
    for v in func.params.iter().chain(func.locals.iter()) {
        env.insert(v.name.clone(), v.ty.clone());
    }
    fn walk(stmts: &[AstStmt], env: &mut FastMap<String, AstType>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        for s in stmts {
            match &s.kind {
                AstStmtKind::VarDecl { var, .. } => {
                    env.insert(var.name.clone(), var.ty.clone());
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
                | AstStmtKind::For { body, .. }
                | AstStmtKind::Block(body) => walk(body, env, d + 1),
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
    walk(&func.body, &mut env, 0);
    env
}

fn count_var_non_lhs_reads(stmts: &[AstStmt], out: &mut FastMap<String, usize>, d: usize) {
    if d > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => count_var_reads(e, out, 0),
            AstStmtKind::Assign { lhs, rhs } => {
                if !matches!(lhs.kind, AstExprKind::Var(_)) {
                    count_var_reads(lhs, out, 0);
                }
                count_var_reads(rhs, out, 0);
            }
            AstStmtKind::VarDecl { init: Some(e), .. } => count_var_reads(e, out, 0),
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                count_var_reads(cond, out, 0);
                count_var_non_lhs_reads(then_body, out, d + 1);
                if let Some(eb) = else_body {
                    count_var_non_lhs_reads(eb, out, d + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                count_var_reads(cond, out, 0);
                count_var_non_lhs_reads(body, out, d + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    count_var_non_lhs_reads(core::slice::from_ref(i), out, d + 1);
                }
                if let Some(c) = cond {
                    count_var_reads(c, out, 0);
                }
                if let Some(st) = step {
                    count_var_non_lhs_reads(core::slice::from_ref(st), out, d + 1);
                }
                count_var_non_lhs_reads(body, out, d + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                count_var_reads(selector, out, 0);
                for a in arms {
                    count_var_non_lhs_reads(&a.body, out, d + 1);
                }
                if let Some(df) = default {
                    count_var_non_lhs_reads(df, out, d + 1);
                }
            }
            AstStmtKind::Block(b) => count_var_non_lhs_reads(b, out, d + 1),
            _ => {}
        }
    }
}

/// Inline single-def, single-use `p = base + const` (or `p = base - const`) into the immediately
/// following statement when `p` is dereferenced directly (`*(T *)p = v` or `*(T *)p`), enabling
/// `struct_promote` to emit `base->field`.
fn inline_single_use_ptr_offsets(func: &mut AstFunc) {
    let stats = collect_var_stats(func);
    let mut reads: FastMap<String, usize> = new_fast_map();
    count_var_non_lhs_reads(&func.body, &mut reads, 0);
    fn rec(
        stmts: &mut Vec<AstStmt>,
        stats: &FastMap<String, crate::display_slots::VarStats>,
        reads: &FastMap<String, usize>,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        for s in stmts.iter_mut() {
            match &mut s.kind {
                AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    rec(then_body, stats, reads, d + 1);
                    if let Some(eb) = else_body {
                        rec(eb, stats, reads, d + 1);
                    }
                }
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::For { body, .. }
                | AstStmtKind::Block(body) => rec(body, stats, reads, d + 1),
                AstStmtKind::Switch { arms, default, .. } => {
                    for a in arms {
                        rec(&mut a.body, stats, reads, d + 1);
                    }
                    if let Some(df) = default {
                        rec(df, stats, reads, d + 1);
                    }
                }
                _ => {}
            }
        }
        let mut i = 0usize;
        while i + 1 < stmts.len() {
            struct PtrDef {
                name: String,
                rhs: AstExpr,
                ty: AstType,
            }
            let def_info = match &stmts[i].kind {
                AstStmtKind::VarDecl { var, init: Some(e) } if var.ty.is_ptr() => Some(PtrDef {
                    name: var.name.clone(),
                    rhs: e.clone(),
                    ty: var.ty.clone(),
                }),
                AstStmtKind::Assign { lhs, rhs }
                    if matches!(lhs.kind, AstExprKind::Var(_)) && lhs.ty.is_ptr() =>
                {
                    if let AstExprKind::Var(n) = &lhs.kind {
                        Some(PtrDef {
                            name: n.clone(),
                            rhs: rhs.clone(),
                            ty: lhs.ty.clone(),
                        })
                    } else {
                        None
                    }
                }
                _ => None,
            };
            let Some(PtrDef {
                name: pname,
                rhs,
                ty: pty,
            }) = def_info
            else {
                i += 1;
                continue;
            };
            let is_ptr_off = matches!(
                &peel_casts(&rhs).kind,
                AstExprKind::Binary {
                    op: AstBinaryOp::Add | AstBinaryOp::Sub,
                    lhs,
                    rhs: r,
                } if matches!(peel_casts(lhs).kind, AstExprKind::Var(_))
                    && matches!(r.kind, AstExprKind::IntLit(_))
            );
            let read_cnt = reads.get(&pname).copied().unwrap_or(0);
            let is_stack_base = matches!(
                &peel_casts(&rhs).kind,
                AstExprKind::Binary { lhs, .. } if matches!(&peel_casts(lhs).kind, AstExprKind::Var(n) if n == "stack_frame")
            );
            let is_add = matches!(
                &peel_casts(&rhs).kind,
                AstExprKind::Binary {
                    op: AstBinaryOp::Add,
                    ..
                }
            );
            let allow_keep = read_cnt > 1
                && !is_stack_base
                && is_add
                && match &stmts[i + 1].kind {
                    AstStmtKind::Assign { lhs, rhs } => {
                        matches!(
                            &lhs.kind,
                            AstExprKind::Unary {
                                op: AstUnaryOp::Deref,
                                arg
                            } if matches!(&arg.kind, AstExprKind::Cast { .. })
                        ) && rhs.is_pure()
                    }
                    _ => false,
                };
            let base_addr_taken_call = match &peel_casts(&rhs).kind {
                AstExprKind::Binary { lhs, .. } => match &peel_casts(lhs).kind {
                    AstExprKind::Var(bn) => {
                        stats.get(bn).is_some_and(|st| st.addr_taken)
                            && match &stmts[i + 1].kind {
                                AstStmtKind::Assign { lhs: al, rhs: ar } => {
                                    crate::display_expr_opt::expr_has_call(al, 0)
                                        || crate::display_expr_opt::expr_has_call(ar, 0)
                                }
                                AstStmtKind::VarDecl { init: Some(ie), .. } => {
                                    crate::display_expr_opt::expr_has_call(ie, 0)
                                }
                                _ => false,
                            }
                    }
                    _ => false,
                },
                _ => false,
            };
            if !is_ptr_off
                || base_addr_taken_call
                || !stats
                    .get(&pname)
                    .is_some_and(|st| st.defs == 1 && !st.addr_taken && !st.is_param)
                || (read_cnt != 1 && !allow_keep)
            {
                i += 1;
                continue;
            }
            // Replace `pname` only if `stmts[i + 1]` uses it as a direct deref/cast-deref once
            // (and `stmts[i + 1]` is an Assign/VarDecl). Only remove `stmts[i]` when `read_cnt == 1`
            // so later reads of `pname` (e.g. a 128-bit vector copy from `var_14`) remain declared.
            let mut hits = 0usize;
            let mut repl = rhs;
            if repl.ty != pty {
                let o = repl.origin_addr;
                repl = AstExpr::new(
                    AstExprKind::Cast {
                        target: pty.clone(),
                        expr: Box::new(repl),
                    },
                    pty,
                    o,
                );
            }
            let ok = replace_var_in_stmt_once(&mut stmts[i + 1], &pname, &repl, &mut hits);
            if ok && hits == 1 && read_cnt == 1 {
                stmts.remove(i);
            } else {
                i += 1;
            }
        }
    }
    rec(&mut func.body, &stats, &reads, 0);
}

fn count_var_reads(e: &AstExpr, out: &mut FastMap<String, usize>, d: usize) {
    if d > MAX_AST_DEPTH {
        return;
    }
    if let AstExprKind::Var(n) = &e.kind {
        *out.entry(n.clone()).or_insert(0) += 1;
        return;
    }
    crate::display_refine::for_each_child_expr(e, &mut |c| count_var_reads(c, out, d + 1));
}

fn replace_var_in_stmt_once(
    stmt: &mut AstStmt,
    name: &str,
    repl: &AstExpr,
    hits: &mut usize,
) -> bool {
    let mut only_deref = true;
    fn walk(
        e: &mut AstExpr,
        name: &str,
        in_deref_cast: bool,
        hits: &mut usize,
        only_deref: &mut bool,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            *only_deref = false;
            return;
        }
        match &mut e.kind {
            AstExprKind::Var(n) if n == name => {
                if !in_deref_cast {
                    *only_deref = false;
                }
                *hits += 1;
            }
            AstExprKind::Unary {
                op: AstUnaryOp::Deref,
                arg,
            } => walk(arg, name, true, hits, only_deref, d + 1),
            AstExprKind::Cast { expr: inn, .. } => {
                walk(inn, name, in_deref_cast, hits, only_deref, d + 1);
            }
            _ => for_each_child_expr_mut(e, &mut |c| {
                walk(c, name, false, hits, only_deref, d + 1);
            }),
        }
    }
    fn apply(e: &mut AstExpr, name: &str, repl: &AstExpr, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        if matches!(&e.kind, AstExprKind::Var(n) if n == name) {
            *e = repl.clone();
            return;
        }
        for_each_child_expr_mut(e, &mut |c| apply(c, name, repl, d + 1));
    }
    match &mut stmt.kind {
        AstStmtKind::Assign { lhs, rhs } => {
            walk(lhs, name, false, hits, &mut only_deref, 0);
            walk(rhs, name, false, hits, &mut only_deref, 0);
            if only_deref && *hits == 1 {
                apply(lhs, name, repl, 0);
                apply(rhs, name, repl, 0);
                return true;
            }
        }
        AstStmtKind::VarDecl { init: Some(e), .. } => {
            walk(e, name, false, hits, &mut only_deref, 0);
            if only_deref && *hits == 1 {
                apply(e, name, repl, 0);
                return true;
            }
        }
        _ => {}
    }
    false
}

/// Fold `*(T *)rodata_<hex>` (unnamed synthetic display-only `.rodata` scalar loads of 2/4/8
/// bytes with no overlapping relocations) into exact integer literals, and propagate resulting
/// single-use constant `VarDecl`s into their immediately-following use.
fn fold_unnamed_rodata_scalars(func: &mut AstFunc, view: &ProgramView) {
    let endian = view.endian();
    let ptr_bytes = view
        .default_space()
        .map_or(8u64, |s| u64::from(s.addr_bytes.max(1)));
    let reloc_addrs: FastSet<u64> = view
        .relocations()
        .flat_map(|r| (0..ptr_bytes).map(move |k| r.addr.offset.wrapping_add(k)))
        .collect();
    let mut folded_any = false;
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |root, is_lhs| {
        if !is_lhs {
            fold_ro_expr(root, view, endian, &reloc_addrs, &mut folded_any, 0);
        }
    });
    if folded_any {
        propagate_single_use_int_consts(func);
    }
}

fn fold_ro_expr(
    e: &mut AstExpr,
    view: &ProgramView,
    endian: Endianness,
    relocs: &FastSet<u64>,
    changed: &mut bool,
    d: usize,
) {
    if d > MAX_AST_DEPTH {
        return;
    }
    let origin = e.origin_addr;
    if let AstExprKind::Unary {
        op: AstUnaryOp::Deref,
        arg,
    } = &e.kind
        && let AstType::Int { bits, signed } = e.ty
        && matches!(bits, 16 | 32 | 64)
        && let AstExprKind::Global { name, addr } = &peel_casts(arg).kind
        && name.starts_with("rodata_")
    {
        let sz = usize::from(bits / 8);
        if let Some(seg) = view.segment_at(*addr)
            && seg.perms.contains(Perms::READ)
            && !seg.perms.contains(Perms::WRITE)
            && !(0..sz as u64).any(|k| relocs.contains(&addr.offset.wrapping_add(k)))
            && let Ok(bytes) = view.read_bytes(*addr, sz)
        {
            let val: u128 = match sz {
                2 => u128::from(endian.read_u16([bytes[0], bytes[1]])),
                4 => u128::from(endian.read_u32([bytes[0], bytes[1], bytes[2], bytes[3]])),
                8 => u128::from(endian.read_u64([
                    bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                ])),
                _ => return,
            };
            *e = AstExpr::int_lit(val, bits, signed, origin);
            *changed = true;
            return;
        }
    }
    for_each_child_expr_mut(e, &mut |c| {
        fold_ro_expr(c, view, endian, relocs, changed, d + 1)
    });
}

fn propagate_single_use_int_consts(func: &mut AstFunc) {
    let stats = collect_var_stats(func);
    let mut consts: FastMap<String, AstExpr> = new_fast_map();
    fn collect(
        stmts: &[AstStmt],
        stats: &FastMap<String, crate::display_slots::VarStats>,
        out: &mut FastMap<String, AstExpr>,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        for s in stmts {
            match &s.kind {
                AstStmtKind::VarDecl { var, init: Some(e) }
                    if matches!(e.kind, AstExprKind::IntLit(_))
                        && matches!(var.ty, AstType::Int { .. })
                        && stats
                            .get(&var.name)
                            .is_some_and(|st| st.defs == 1 && !st.addr_taken && !st.is_param) =>
                {
                    if let AstExprKind::IntLit(v) = e.kind
                        && let AstType::Int { bits, signed } = var.ty
                    {
                        out.insert(
                            var.name.clone(),
                            AstExpr::int_lit(v, bits, signed, e.origin_addr),
                        );
                    }
                }
                AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    collect(then_body, stats, out, d + 1);
                    if let Some(eb) = else_body {
                        collect(eb, stats, out, d + 1);
                    }
                }
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::For { body, .. }
                | AstStmtKind::Block(body) => collect(body, stats, out, d + 1),
                AstStmtKind::Switch { arms, default, .. } => {
                    for a in arms {
                        collect(&a.body, stats, out, d + 1);
                    }
                    if let Some(df) = default {
                        collect(df, stats, out, d + 1);
                    }
                }
                _ => {}
            }
        }
    }
    collect(&func.body, &stats, &mut consts, 0);
    if consts.is_empty() {
        return;
    }
    // Only substitute constants read exactly once (to avoid duplicating large hex values).
    let mut reads: FastMap<String, usize> = new_fast_map();
    crate::display_refine::walk_stmt_exprs(&func.body, 0, &mut |e| {
        count_var_reads(e, &mut reads, 0)
    });
    consts.retain(|k, _| reads.get(k).copied().unwrap_or(0) == 1);
    if consts.is_empty() {
        return;
    }
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |root, is_lhs| {
        if !is_lhs {
            sub_consts(root, &consts, 0);
        }
    });
    fn sub_consts(e: &mut AstExpr, consts: &FastMap<String, AstExpr>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        if let AstExprKind::Var(n) = &e.kind
            && let Some(lit) = consts.get(n)
        {
            *e = lit.clone();
            return;
        }
        for_each_child_expr_mut(e, &mut |c| sub_consts(c, consts, d + 1));
    }
    fn drop_decls(stmts: &mut Vec<AstStmt>, consts: &FastMap<String, AstExpr>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        stmts.retain(|s| !matches!(&s.kind, AstStmtKind::VarDecl { var, .. } if consts.contains_key(&var.name)));
        for s in stmts.iter_mut() {
            match &mut s.kind {
                AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    drop_decls(then_body, consts, d + 1);
                    if let Some(eb) = else_body {
                        drop_decls(eb, consts, d + 1);
                    }
                }
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::For { body, .. }
                | AstStmtKind::Block(body) => drop_decls(body, consts, d + 1),
                AstStmtKind::Switch { arms, default, .. } => {
                    for a in arms {
                        drop_decls(&mut a.body, consts, d + 1);
                    }
                    if let Some(df) = default {
                        drop_decls(df, consts, d + 1);
                    }
                }
                _ => {}
            }
        }
    }
    drop_decls(&mut func.body, &consts, 0);
}

/// Merge `if (c) { A; } [else { B; }] if (c) { C; }` into `if (c) { A; C; } [else { B; }]` when
/// `c` is pure, contains no memory reads/calls, and none of its variables are modified in `A`/`B`.
fn merge_adjacent_same_cond_ifs(
    stmts: Vec<AstStmt>,
    addr_taken: &FastSet<String>,
    d: usize,
) -> Vec<AstStmt> {
    if d > MAX_AST_DEPTH {
        return stmts;
    }
    let mut out: Vec<AstStmt> = Vec::with_capacity(stmts.len());
    for mut s in stmts {
        match &mut s.kind {
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                let tb = core::mem::take(then_body);
                *then_body = merge_adjacent_same_cond_ifs(tb, addr_taken, d + 1);
                if let Some(eb) = else_body {
                    let e = core::mem::take(eb);
                    *eb = merge_adjacent_same_cond_ifs(e, addr_taken, d + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => {
                let b = core::mem::take(body);
                *body = merge_adjacent_same_cond_ifs(b, addr_taken, d + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    let b = core::mem::take(&mut a.body);
                    a.body = merge_adjacent_same_cond_ifs(b, addr_taken, d + 1);
                }
                if let Some(df) = default {
                    let b = core::mem::take(df);
                    *df = merge_adjacent_same_cond_ifs(b, addr_taken, d + 1);
                }
            }
            _ => {}
        }
        let merged = if let (
            Some(AstStmt {
                kind:
                    AstStmtKind::If {
                        cond: c1,
                        then_body: tb1,
                        else_body: eb1,
                    },
                ..
            }),
            AstStmtKind::If {
                cond: c2,
                then_body: tb2,
                else_body: None,
            },
        ) = (out.last_mut(), &s.kind)
            && !tb1.last().is_some_and(AstStmt::terminates)
            && c1.is_pure()
            && !expr_reads_mem(c1, 0)
            && expr_struct_eq(c1, c2, 0)
            && !tb2
                .iter()
                .any(|x| crate::strip_goto_ext::has_any_label(x, 0))
            && {
                let mut cv = BTreeSet::new();
                crate::ast_cleanup::collect_used_vars_expr(c1, &mut cv);
                !cv.is_empty()
                    && cv.iter().all(|v| !addr_taken.contains(v))
                    && !stmts_write_any(tb1, &cv, 0)
                    && eb1.as_deref().is_none_or(|e| !stmts_write_any(e, &cv, 0))
            } {
            tb1.extend(tb2.clone());
            true
        } else {
            false
        };
        if !merged {
            out.push(s);
        }
    }
    out
}

pub(crate) fn expr_reads_mem(e: &AstExpr, d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return true;
    }
    match &e.kind {
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            ..
        }
        | AstExprKind::Index { .. }
        | AstExprKind::Member { is_arrow: true, .. }
        | AstExprKind::Call { .. }
        | AstExprKind::Global { .. }
        | AstExprKind::Raw(_) => true,
        AstExprKind::Unary { arg, .. }
        | AstExprKind::Cast { expr: arg, .. }
        | AstExprKind::Member { base: arg, .. } => expr_reads_mem(arg, d + 1),
        AstExprKind::Binary { lhs, rhs, .. } => {
            expr_reads_mem(lhs, d + 1) || expr_reads_mem(rhs, d + 1)
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_reads_mem(cond, d + 1)
                || expr_reads_mem(then_expr, d + 1)
                || expr_reads_mem(else_expr, d + 1)
        }
        _ => false,
    }
}

fn stmts_write_any(stmts: &[AstStmt], vars: &BTreeSet<String>, d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return true;
    }
    stmts.iter().any(|s| match &s.kind {
        AstStmtKind::Assign { lhs, .. } => {
            matches!(&lhs.kind, AstExprKind::Var(n) if vars.contains(n))
        }
        AstStmtKind::VarDecl { var, .. } => vars.contains(&var.name),
        AstStmtKind::If {
            then_body,
            else_body,
            ..
        } => {
            stmts_write_any(then_body, vars, d + 1)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| stmts_write_any(eb, vars, d + 1))
        }
        AstStmtKind::While { body, .. }
        | AstStmtKind::DoWhile { body, .. }
        | AstStmtKind::Block(body) => stmts_write_any(body, vars, d + 1),
        AstStmtKind::For {
            init, step, body, ..
        } => {
            init.as_deref()
                .is_some_and(|i| stmts_write_any(core::slice::from_ref(i), vars, d + 1))
                || step
                    .as_deref()
                    .is_some_and(|st| stmts_write_any(core::slice::from_ref(st), vars, d + 1))
                || stmts_write_any(body, vars, d + 1)
        }
        AstStmtKind::Switch { arms, default, .. } => {
            arms.iter().any(|a| stmts_write_any(&a.body, vars, d + 1))
                || default
                    .as_deref()
                    .is_some_and(|df| stmts_write_any(df, vars, d + 1))
        }
        AstStmtKind::Expr(e) => matches!(e.kind, AstExprKind::Call { .. }),
        _ => false,
    })
}

/// Inside a loop body, factor `k >= 2` consecutive `if (c_i) { P_i; T; continue; }` (no `else`)
/// where `T` is a shared `>= 2`-statement label/VarDecl-free suffix and `P_k` is empty into:
/// `if (c_1) { P_1; } else if ... else if (!c_k) { rest; continue; } T;`.
fn factor_loop_continue_tails(mut stmts: Vec<AstStmt>, is_loop: bool, d: usize) -> Vec<AstStmt> {
    if d > MAX_AST_DEPTH {
        return stmts;
    }
    for s in &mut stmts {
        match &mut s.kind {
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. } => {
                let b = core::mem::take(body);
                *body = factor_loop_continue_tails(b, true, d + 1);
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                let tb = core::mem::take(then_body);
                *then_body = factor_loop_continue_tails(tb, false, d + 1);
                if let Some(eb) = else_body {
                    let e = core::mem::take(eb);
                    *eb = factor_loop_continue_tails(e, false, d + 1);
                }
            }
            AstStmtKind::Block(b) => {
                let inner = core::mem::take(b);
                *b = factor_loop_continue_tails(inner, false, d + 1);
            }
            _ => {}
        }
    }
    if !is_loop || stmts.len() < 3 {
        return stmts;
    }
    // Look for a contiguous run `start..end` of `if (c_i) { P_i; T; continue; }` where the last
    // `if` (`end - 1`) is `if (c_last) { T; continue; }`, `T.len() >= 2`, and `end < stmts.len()`.
    for start in 0..stmts.len().saturating_sub(2) {
        let mut end = start;
        while end < stmts.len() {
            if let AstStmtKind::If {
                then_body,
                else_body: None,
                ..
            } = &stmts[end].kind
                && then_body.len() >= 3
                && matches!(
                    then_body.last().map(|x| &x.kind),
                    Some(AstStmtKind::Continue)
                )
                && !then_body.iter().any(|x| {
                    matches!(x.kind, AstStmtKind::VarDecl { .. })
                        || crate::strip_goto_ext::has_any_label(x, 0)
                })
            {
                end += 1;
            } else {
                break;
            }
        }
        if end - start < 2 || end >= stmts.len() {
            continue;
        }
        let AstStmtKind::If {
            cond: last_cond,
            then_body: last_tb,
            ..
        } = &stmts[end - 1].kind
        else {
            continue;
        };
        let tail = last_tb[..last_tb.len() - 1].to_vec();
        let tlen = tail.len();
        if tlen < 2 {
            continue;
        }
        let all_match = (start..end - 1).all(|k| {
            if let AstStmtKind::If { then_body, .. } = &stmts[k].kind {
                let body_wo_c = then_body.len() - 1;
                body_wo_c >= tlen
                    && stmts_struct_eq(&then_body[body_wo_c - tlen..body_wo_c], &tail, 0)
            } else {
                false
            }
        });
        if !all_match {
            continue;
        }
        let rest_slice = &stmts[end..];
        if rest_slice
            .iter()
            .any(|x| crate::strip_goto_ext::has_any_label(x, 0))
        {
            continue;
        }
        let neg_last = demorgan_negate(last_cond.clone(), 0);
        let last_addr = stmts[end - 1].origin_addr;
        let mut rest = stmts.split_off(end);
        if !rest.last().is_some_and(AstStmt::terminates) {
            rest.push(AstStmt::new(AstStmtKind::Continue, last_addr));
        }
        let mut chain = AstStmt::new(
            AstStmtKind::If {
                cond: neg_last,
                then_body: rest,
                else_body: None,
            },
            last_addr,
        );
        for k in (start..end - 1).rev() {
            let addr_k = stmts[k].origin_addr;
            if let AstStmtKind::If {
                cond, then_body, ..
            } = &stmts[k].kind
            {
                let pref = then_body[..then_body.len() - 1 - tlen].to_vec();
                chain = AstStmt::new(
                    AstStmtKind::If {
                        cond: cond.clone(),
                        then_body: pref,
                        else_body: Some(vec![chain]),
                    },
                    addr_k,
                );
            }
        }
        stmts.truncate(start);
        stmts.push(chain);
        stmts.extend(tail);
        break;
    }
    stmts
}

fn demorgan_negate(e: AstExpr, d: usize) -> AstExpr {
    if d > 16 {
        return crate::ast_cleanup::negate_ast_expr(e);
    }
    let addr = e.origin_addr;
    if let AstExprKind::Binary { op, lhs, rhs } = e.kind {
        match op {
            AstBinaryOp::LogOr => {
                return AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::LogAnd,
                        lhs: Box::new(demorgan_negate(*lhs, d + 1)),
                        rhs: Box::new(demorgan_negate(*rhs, d + 1)),
                    },
                    AstType::Bool,
                    addr,
                );
            }
            AstBinaryOp::LogAnd => {
                return AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::LogOr,
                        lhs: Box::new(demorgan_negate(*lhs, d + 1)),
                        rhs: Box::new(demorgan_negate(*rhs, d + 1)),
                    },
                    AstType::Bool,
                    addr,
                );
            }
            other => {
                let rebuilt = AstExpr::new(
                    AstExprKind::Binary {
                        op: other,
                        lhs,
                        rhs,
                    },
                    AstType::Bool,
                    addr,
                );
                return crate::ast_bit_simplify::simplify_log_not(&rebuilt, addr)
                    .unwrap_or_else(|| crate::ast_cleanup::negate_ast_expr(rebuilt));
            }
        }
    }
    crate::ast_bit_simplify::simplify_log_not(&e, addr)
        .unwrap_or_else(|| crate::ast_cleanup::negate_ast_expr(e))
}
