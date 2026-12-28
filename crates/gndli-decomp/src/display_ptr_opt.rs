// SPDX-License-Identifier: MIT OR Apache-2.0
//! Additional display-only pointer, partial-register, stack-spill, and loop-latch readability
//! passes invoked by [`crate::display_refine`].

use std::collections::BTreeSet;

use gndli_core::{FastMap, FastSet, ProgramView, TypeDef, new_fast_map, new_fast_set};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp,
    MAX_AST_DEPTH,
};
use crate::display_refine::{
    for_each_child_expr, for_each_child_expr_mut, peel_casts, walk_stmt_exprs_mut, walk_stmts,
    walk_stmts_mut,
};
use crate::struct_promote::struct_ptr_info;

/// Return `true` only when every statement and expression subtree in `stmts` stays strictly
/// below `MAX_AST_DEPTH - 48`, letting display passes that rely on bounded AST traversals fail
/// closed instead of silently skipping deep subtrees.
pub(crate) fn ast_within_depth(stmts: &[AstStmt]) -> bool {
    let limit = MAX_AST_DEPTH.saturating_sub(48);
    fn expr_ok(e: &AstExpr, d: usize, limit: usize) -> bool {
        if d >= limit {
            return false;
        }
        let mut ok = true;
        for_each_child_expr(e, &mut |c| {
            if ok && !expr_ok(c, d + 1, limit) {
                ok = false;
            }
        });
        ok
    }
    fn stmts_ok(stmts: &[AstStmt], d: usize, limit: usize) -> bool {
        if d >= limit {
            return false;
        }
        for s in stmts {
            let ok = match &s.kind {
                AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => expr_ok(e, 0, limit),
                AstStmtKind::Assign { lhs, rhs } => {
                    expr_ok(lhs, 0, limit) && expr_ok(rhs, 0, limit)
                }
                AstStmtKind::VarDecl { init: Some(e), .. } => expr_ok(e, 0, limit),
                AstStmtKind::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    expr_ok(cond, 0, limit)
                        && stmts_ok(then_body, d + 1, limit)
                        && else_body
                            .as_deref()
                            .is_none_or(|eb| stmts_ok(eb, d + 1, limit))
                }
                AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                    expr_ok(cond, 0, limit) && stmts_ok(body, d + 1, limit)
                }
                AstStmtKind::For {
                    init,
                    cond,
                    step,
                    body,
                } => {
                    init.as_deref()
                        .is_none_or(|i| stmts_ok(core::slice::from_ref(i), d + 1, limit))
                        && cond.as_ref().is_none_or(|c| expr_ok(c, 0, limit))
                        && step
                            .as_deref()
                            .is_none_or(|st| stmts_ok(core::slice::from_ref(st), d + 1, limit))
                        && stmts_ok(body, d + 1, limit)
                }
                AstStmtKind::Switch {
                    selector,
                    arms,
                    default,
                } => {
                    expr_ok(selector, 0, limit)
                        && arms.iter().all(|a| stmts_ok(&a.body, d + 1, limit))
                        && default
                            .as_deref()
                            .is_none_or(|df| stmts_ok(df, d + 1, limit))
                }
                AstStmtKind::Block(b) => stmts_ok(b, d + 1, limit),
                _ => true,
            };
            if !ok {
                return false;
            }
        }
        true
    }
    stmts_ok(stmts, 0, limit)
}

/// Peel only casts whose target type does not narrow below `min_bits` (counting pointers as
/// `ptr_bits`). Never drops a truncating integer cast such as `(uint32_t)p` on 64-bit guests.
pub(crate) fn peel_non_narrow_casts(mut e: &AstExpr, min_bits: u16, ptr_bits: u16) -> &AstExpr {
    for _ in 0..8 {
        let AstExprKind::Cast { target, expr: inn } = &e.kind else {
            break;
        };
        let tw = if target.is_ptr() {
            ptr_bits
        } else if target.is_int_or_bool() {
            target.bit_width()
        } else {
            break;
        };
        if tw >= min_bits {
            e = inn;
        } else {
            break;
        }
    }
    e
}

/// Run extra pre-struct-promotion display passes (inlining single-def indexed struct-base aliases
/// such as `var_14 = (uint8_t *)((uintptr_t)h + idx * 32)` so `struct_promote` recovers
/// `h->items[idx * 2 + 1].priority`).
pub(crate) fn refine_ptr_pre_struct(func: &mut AstFunc, view: &ProgramView) {
    if !ast_within_depth(&func.body) {
        return;
    }
    inline_indexed_struct_base_aliases(func, view);
}

/// Run extra post-struct-promotion display passes.
pub(crate) fn refine_ptr_post_struct(func: &mut AstFunc, view: &ProgramView) {
    if !ast_within_depth(&func.body) {
        return;
    }
    let ptr_bytes = view
        .default_space()
        .map_or(8u64, |s| u64::from(s.addr_bytes.max(1)));
    let ptr_bits = (ptr_bytes * 8) as u16;
    crate::display_cf_opt::factor_loop_latch_goto_tails(func);
    crate::display_cf_opt::strip_if_else_partial_rmw(func);
    retype_byte_array_cursor_locals(func, view);
    crate::display_spill_opt::inline_single_use_ptr_align(func, ptr_bits);
    crate::display_spill_narrow::narrow_u32_eq_locals(func);
    crate::display_spill_opt::drop_dead_stack_frame_spills(func, ptr_bytes);
    crate::display_spill_opt::simplify_extra_display_exprs(func, view);
    retype_signed_neg_init_u32_locals(func);
}

pub(crate) fn collect_env(func: &AstFunc) -> FastMap<String, AstType> {
    let mut env = new_fast_map();
    for v in func.params.iter().chain(func.locals.iter()) {
        env.insert(v.name.clone(), v.ty.clone());
    }
    walk_stmts(&func.body, 0, &mut |s| {
        if let AstStmtKind::VarDecl { var, .. } = &s.kind {
            env.insert(var.name.clone(), var.ty.clone());
        }
    });
    env
}

/// Inline single-def `p = base + idx * stride` (or `idx << k`) aliases when `base` is a struct
/// pointer owning an array field whose element size divides `stride`, and every read of `p` is
/// inside `*(T *)(p + const)` with neither `base` nor `idx` modified in between.
fn inline_indexed_struct_base_aliases(func: &mut AstFunc, view: &ProgramView) {
    let store = view.types();
    let ptr_bits = view
        .default_space()
        .map_or(64u16, |s| u16::from(s.addr_bytes.max(1)) * 8);
    let env = collect_env(func);
    let stats = crate::display_slots::collect_var_stats(func);
    let mut read_counts: FastMap<String, usize> = new_fast_map();
    count_non_lhs_reads(&func.body, &mut read_counts, 0);
    struct IdxAlias {
        rhs: AstExpr,
        deps: BTreeSet<String>,
    }
    let has_div_array = |tid: gndli_core::TypeId, stride: u64| -> bool {
        let rtid = store.resolve_typedefs(tid).unwrap_or(tid);
        let Some(TypeDef::Struct { fields, .. }) = store.get(rtid) else {
            return false;
        };
        fields.iter().any(|f| {
            let fr = store.resolve_typedefs(f.ty).unwrap_or(f.ty);
            matches!(store.get(fr), Some(TypeDef::Array { elem, .. }) if matches!(store.size_of(*elem), Ok(Some(esz)) if esz > 0 && stride.is_multiple_of(esz)))
        })
    };
    let match_stride = |e: &AstExpr| -> Option<u64> {
        let p = peel_casts(e);
        match &p.kind {
            AstExprKind::Binary {
                op: AstBinaryOp::Mul,
                lhs,
                rhs,
            } => {
                if let AstExprKind::IntLit(k) = peel_casts(rhs).kind
                    && k > 0
                    && k <= 256
                {
                    Some(k as u64)
                } else if let AstExprKind::IntLit(k) = peel_casts(lhs).kind
                    && k > 0
                    && k <= 256
                {
                    Some(k as u64)
                } else {
                    None
                }
            }
            AstExprKind::Binary {
                op: AstBinaryOp::Shl,
                rhs,
                ..
            } => {
                if let AstExprKind::IntLit(s) = peel_casts(rhs).kind
                    && (1..=8).contains(&s)
                {
                    Some(1u64 << s)
                } else {
                    None
                }
            }
            _ => None,
        }
    };
    let mut cands: FastMap<String, IdxAlias> = new_fast_map();
    walk_stmts(&func.body, 0, &mut |s| {
        let (name, rhs) = match &s.kind {
            AstStmtKind::VarDecl { var, init: Some(e) } => (var.name.as_str(), e),
            AstStmtKind::Assign { lhs, rhs } => match &lhs.kind {
                AstExprKind::Var(n) => (n.as_str(), rhs),
                _ => return,
            },
            _ => return,
        };
        if stats.get(name).is_none_or(|st| {
            st.is_param
                || st.addr_taken
                || st.defs != 1
                || !(1..=4).contains(&read_counts.get(name).copied().unwrap_or(0))
        }) {
            return;
        }
        if !rhs.is_pure() || expr_has_global(rhs, 0) {
            return;
        }
        let AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs,
            rhs: rr,
        } = &peel_non_narrow_casts(rhs, ptr_bits, ptr_bits).kind
        else {
            return;
        };
        let check = |b: &AstExpr, off: &AstExpr| -> bool {
            let bp = peel_casts(b);
            let AstExprKind::Var(bn) = &bp.kind else {
                return false;
            };
            let Some(bty) = env.get(bn) else {
                return false;
            };
            let Some((tid, _)) = struct_ptr_info(bty, store) else {
                return false;
            };
            match_stride(off).is_some_and(|st| has_div_array(tid, st))
        };
        if check(lhs, rr) || check(rr, lhs) {
            let mut deps = BTreeSet::new();
            crate::ast_cleanup::collect_used_vars_expr(rhs, &mut deps);
            if !deps.contains(name)
                && deps
                    .iter()
                    .all(|d| stats.get(d).is_none_or(|st| !st.addr_taken))
            {
                cands.insert(
                    name.to_string(),
                    IdxAlias {
                        rhs: rhs.clone(),
                        deps,
                    },
                );
            }
        }
    });
    if cands.is_empty() {
        return;
    }
    // Skip any candidate used as the LHS of subtraction `p - k` (negative byte offsets such as
    // `var_22 = &vm->stack[sp]; *(var_22 - 1)` cannot be cleanly re-promoted after inlining).
    let mut has_sub: FastSet<String> = new_fast_set();
    fn scan_sub(
        e: &AstExpr,
        cands: &FastMap<String, IdxAlias>,
        has_sub: &mut FastSet<String>,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        if let AstExprKind::Binary {
            op: AstBinaryOp::Sub,
            lhs,
            ..
        } = &e.kind
            && let AstExprKind::Var(n) = &peel_casts(lhs).kind
            && cands.contains_key(n)
        {
            has_sub.insert(n.clone());
        }
        if let AstExprKind::Member { base, .. } = &e.kind
            && let AstExprKind::Var(n) = &peel_casts(base).kind
            && cands.contains_key(n)
        {
            has_sub.insert(n.clone());
        }
        for_each_child_expr(e, &mut |c| scan_sub(c, cands, has_sub, d + 1));
    }
    crate::display_refine::walk_stmt_exprs(&func.body, 0, &mut |e| {
        scan_sub(e, &cands, &mut has_sub, 0);
    });
    cands.retain(|k, _| !has_sub.contains(k));
    if cands.is_empty() {
        return;
    }
    fn expr_has_global(e: &AstExpr, d: usize) -> bool {
        if d > MAX_AST_DEPTH {
            return true;
        }
        if matches!(e.kind, AstExprKind::Global { .. }) {
            return true;
        }
        let mut found = false;
        for_each_child_expr(e, &mut |c| {
            if !found && expr_has_global(c, d + 1) {
                found = true;
            }
        });
        found
    }
    fn invalidate(
        active: &mut FastMap<String, AstExpr>,
        deps_map: &mut FastMap<String, BTreeSet<String>>,
        written: &FastSet<String>,
    ) {
        if written.is_empty() || active.is_empty() {
            return;
        }
        let drop_keys: Vec<String> = deps_map
            .iter()
            .filter(|(k, ds)| written.contains(*k) || ds.iter().any(|w| written.contains(w)))
            .map(|(k, _)| k.clone())
            .collect();
        for k in drop_keys {
            active.remove(&k);
            deps_map.remove(&k);
        }
    }
    fn subst_in_block(
        stmts: &mut Vec<AstStmt>,
        cands: &FastMap<String, IdxAlias>,
        init_active: &FastMap<String, AstExpr>,
        init_deps: &FastMap<String, BTreeSet<String>>,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        let mut active = init_active.clone();
        let mut deps_map = init_deps.clone();
        let old = core::mem::take(stmts);
        for mut s in old {
            match &mut s.kind {
                AstStmtKind::Label(_) => {
                    active.clear();
                    deps_map.clear();
                    stmts.push(s);
                }
                AstStmtKind::If { .. } => {
                    let written = collect_written_vars(&s);
                    let AstStmtKind::If {
                        cond,
                        then_body,
                        else_body,
                    } = &mut s.kind
                    else {
                        unreachable!()
                    };
                    if !active.is_empty() {
                        subst_expr(cond, &active, 0);
                    }
                    subst_in_block(then_body, cands, &active, &deps_map, d + 1);
                    if let Some(eb) = else_body {
                        subst_in_block(eb, cands, &active, &deps_map, d + 1);
                    }
                    invalidate(&mut active, &mut deps_map, &written);
                    stmts.push(s);
                }
                AstStmtKind::Block(_) => {
                    let written = collect_written_vars(&s);
                    let AstStmtKind::Block(body) = &mut s.kind else {
                        unreachable!()
                    };
                    subst_in_block(body, cands, &active, &deps_map, d + 1);
                    invalidate(&mut active, &mut deps_map, &written);
                    stmts.push(s);
                }
                AstStmtKind::While { .. }
                | AstStmtKind::DoWhile { .. }
                | AstStmtKind::For { .. }
                | AstStmtKind::Switch { .. } => {
                    let written = collect_written_vars(&s);
                    invalidate(&mut active, &mut deps_map, &written);
                    match &mut s.kind {
                        AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                            if !active.is_empty() {
                                subst_expr(cond, &active, 0);
                            }
                            subst_in_block(body, cands, &active, &deps_map, d + 1);
                        }
                        AstStmtKind::For {
                            init,
                            cond,
                            step,
                            body,
                        } => {
                            if let Some(i) = init
                                && !active.is_empty()
                            {
                                subst_exprs(i, &active);
                            }
                            if let Some(c) = cond
                                && !active.is_empty()
                            {
                                subst_expr(c, &active, 0);
                            }
                            if let Some(st) = step
                                && !active.is_empty()
                            {
                                subst_exprs(st, &active);
                            }
                            subst_in_block(body, cands, &active, &deps_map, d + 1);
                        }
                        AstStmtKind::Switch {
                            selector,
                            arms,
                            default,
                        } => {
                            if !active.is_empty() {
                                subst_expr(selector, &active, 0);
                            }
                            for a in arms {
                                subst_in_block(&mut a.body, cands, &active, &deps_map, d + 1);
                            }
                            if let Some(df) = default {
                                subst_in_block(df, cands, &active, &deps_map, d + 1);
                            }
                        }
                        _ => {}
                    }
                    stmts.push(s);
                }
                _ => {
                    if !active.is_empty() {
                        subst_exprs(&mut s, &active);
                    }
                    let written = collect_written_vars(&s);
                    invalidate(&mut active, &mut deps_map, &written);
                    let def_name = match &s.kind {
                        AstStmtKind::VarDecl { var, init: Some(_) } => Some(var.name.clone()),
                        AstStmtKind::Assign { lhs, .. } => match &lhs.kind {
                            AstExprKind::Var(n) => Some(n.clone()),
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some(dn) = def_name
                        && let Some(ia) = cands.get(&dn)
                    {
                        active.insert(dn.clone(), ia.rhs.clone());
                        deps_map.insert(dn, ia.deps.clone());
                    }
                    stmts.push(s);
                }
            }
        }
    }
    let empty_a = new_fast_map();
    let empty_d = new_fast_map();
    subst_in_block(&mut func.body, &cands, &empty_a, &empty_d, 0);
    // Prune candidate definitions that now have zero remaining reads.
    let mut reads = new_fast_set();
    collect_non_lhs_reads(&func.body, &mut reads, 0);
    let dead: FastSet<String> = cands
        .keys()
        .filter(|k| !reads.contains(*k))
        .cloned()
        .collect();
    if !dead.is_empty() {
        prune_dead_defs(&mut func.body, &dead, 0);
    }
}

fn subst_expr(e: &mut AstExpr, active: &FastMap<String, AstExpr>, d: usize) {
    if d > MAX_AST_DEPTH {
        return;
    }
    if let AstExprKind::Var(n) = &e.kind
        && let Some(repl) = active.get(n)
    {
        *e = repl.clone();
        return;
    }
    for_each_child_expr_mut(e, &mut |c| subst_expr(c, active, d + 1));
}

fn subst_exprs(stmt: &mut AstStmt, active: &FastMap<String, AstExpr>) {
    walk_stmt_exprs_mut(core::slice::from_mut(stmt), 0, &mut |e, is_lhs| {
        if !(is_lhs && matches!(e.kind, AstExprKind::Var(_))) {
            subst_expr(e, active, 0);
        }
    });
}

fn collect_written_vars(stmt: &AstStmt) -> FastSet<String> {
    let mut out = new_fast_set();
    walk_stmts(core::slice::from_ref(stmt), 0, &mut |s| match &s.kind {
        AstStmtKind::Assign { lhs, .. } => {
            if let AstExprKind::Var(n) = &lhs.kind {
                out.insert(n.clone());
            }
        }
        AstStmtKind::VarDecl { var, .. } => {
            out.insert(var.name.clone());
        }
        _ => {}
    });
    out
}

pub(crate) fn count_non_lhs_reads(stmts: &[AstStmt], out: &mut FastMap<String, usize>, d: usize) {
    if d > MAX_AST_DEPTH {
        return;
    }
    fn we(e: &AstExpr, out: &mut FastMap<String, usize>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        if let AstExprKind::Var(n) = &e.kind {
            *out.entry(n.clone()).or_insert(0) += 1;
        }
        for_each_child_expr(e, &mut |c| we(c, out, d + 1));
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Assign { lhs, rhs } => {
                if !matches!(lhs.kind, AstExprKind::Var(_)) {
                    we(lhs, out, 0);
                }
                we(rhs, out, 0);
            }
            AstStmtKind::VarDecl { init: Some(e), .. }
            | AstStmtKind::Expr(e)
            | AstStmtKind::Return(Some(e)) => we(e, out, 0),
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                we(cond, out, 0);
                count_non_lhs_reads(then_body, out, d + 1);
                if let Some(eb) = else_body {
                    count_non_lhs_reads(eb, out, d + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                we(cond, out, 0);
                count_non_lhs_reads(body, out, d + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    count_non_lhs_reads(core::slice::from_ref(i), out, d + 1);
                }
                if let Some(c) = cond {
                    we(c, out, 0);
                }
                if let Some(st) = step {
                    count_non_lhs_reads(core::slice::from_ref(st), out, d + 1);
                }
                count_non_lhs_reads(body, out, d + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                we(selector, out, 0);
                for a in arms {
                    count_non_lhs_reads(&a.body, out, d + 1);
                }
                if let Some(df) = default {
                    count_non_lhs_reads(df, out, d + 1);
                }
            }
            AstStmtKind::Block(b) => count_non_lhs_reads(b, out, d + 1),
            _ => {}
        }
    }
}

pub(crate) fn collect_non_lhs_reads(stmts: &[AstStmt], out: &mut FastSet<String>, d: usize) {
    let mut counts = new_fast_map();
    count_non_lhs_reads(stmts, &mut counts, d);
    out.extend(counts.into_keys());
}

fn prune_dead_defs(stmts: &mut Vec<AstStmt>, dead: &FastSet<String>, d: usize) {
    if d > MAX_AST_DEPTH {
        return;
    }
    stmts.retain(|s| match &s.kind {
        AstStmtKind::VarDecl { var, .. } => !dead.contains(&var.name),
        AstStmtKind::Assign { lhs, rhs } => {
            !(matches!(&lhs.kind, AstExprKind::Var(n) if dead.contains(n)) && rhs.is_pure())
        }
        _ => true,
    });
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                prune_dead_defs(then_body, dead, d + 1);
                if let Some(eb) = else_body {
                    prune_dead_defs(eb, dead, d + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => prune_dead_defs(body, dead, d + 1),
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    prune_dead_defs(&mut a.body, dead, d + 1);
                }
                if let Some(df) = default {
                    prune_dead_defs(df, dead, d + 1);
                }
            }
            _ => {}
        }
    }
}

/// Retype `uint64_t` cursor locals strictly initialized from a byte pointer / byte array global
/// (e.g. `for (uint64_t i = (uint64_t)msg; i != (uintptr_t)(msg + 28); ++i)`), stepped only by
/// `+`/`-` small constants, dereferenced as `*(uint8_t *)i`, and compared against compatible
/// byte pointers.
fn retype_byte_array_cursor_locals(func: &mut AstFunc, view: &ProgramView) {
    let ptr_bits = view
        .default_space()
        .map_or(64u16, |s| u16::from(s.addr_bytes.max(1)) * 8);
    if ptr_bits != 64 {
        return;
    }
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let mut cands: FastMap<String, Option<bool>> = new_fast_map();
    for v in &func.locals {
        if !addr_taken.contains(&v.name) && v.ty == AstType::uint(64) {
            cands.insert(v.name.clone(), None);
        }
    }
    walk_stmts(&func.body, 0, &mut |s| {
        if let AstStmtKind::VarDecl { var, .. } = &s.kind
            && !addr_taken.contains(&var.name)
            && var.ty == AstType::uint(64)
        {
            cands.entry(var.name.clone()).or_insert(None);
        }
    });
    if cands.is_empty() {
        return;
    }
    let is_byte_ptr_ty = |t: &AstType| -> Option<bool> {
        match t {
            AstType::Ptr { pointee, is_const }
                if matches!(
                    pointee.as_ref(),
                    AstType::Int {
                        bits: 8,
                        signed: false
                    } | AstType::Unknown { bits: 8 }
                ) =>
            {
                Some(*is_const)
            }
            AstType::Array { elem, .. }
                if matches!(
                    elem.as_ref(),
                    AstType::Int {
                        bits: 8,
                        signed: false
                    } | AstType::Unknown { bits: 8 }
                ) =>
            {
                Some(false)
            }
            _ => None,
        }
    };
    let mut bad = new_fast_set();
    let is_byte_ptr_expr = |e: &AstExpr| -> Option<bool> {
        let p = peel_non_narrow_casts(e, 64, 64);
        if let Some(c) = is_byte_ptr_ty(&p.ty) {
            return Some(c);
        }
        if let AstExprKind::Binary {
            op: AstBinaryOp::Add | AstBinaryOp::Sub,
            lhs,
            rhs,
        } = &p.kind
            && let AstExprKind::IntLit(_) = rhs.kind
        {
            return is_byte_ptr_ty(&peel_non_narrow_casts(lhs, 64, 64).ty);
        }
        None
    };
    fn check_e(
        e: &AstExpr,
        cands: &FastMap<String, Option<bool>>,
        bad: &mut FastSet<String>,
        is_byte_ptr_expr: &dyn Fn(&AstExpr) -> Option<bool>,
        ok: bool,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            bad.extend(cands.keys().cloned());
            return;
        }
        match &e.kind {
            AstExprKind::Var(n) if cands.contains_key(n) && !ok => {
                bad.insert(n.clone());
            }
            AstExprKind::Cast { target, expr: inn } => {
                check_e(inn, cands, bad, is_byte_ptr_expr, target.is_ptr(), d + 1);
            }
            AstExprKind::Unary {
                op: AstUnaryOp::Deref,
                arg,
            } => check_e(arg, cands, bad, is_byte_ptr_expr, true, d + 1),
            AstExprKind::Binary {
                op:
                    AstBinaryOp::Eq
                    | AstBinaryOp::Ne
                    | AstBinaryOp::Lt
                    | AstBinaryOp::Le
                    | AstBinaryOp::Gt
                    | AstBinaryOp::Ge,
                lhs,
                rhs,
            } => {
                let l_ok = matches!(peel_casts(rhs).kind, AstExprKind::IntLit(0))
                    || is_byte_ptr_expr(rhs).is_some();
                let r_ok = matches!(peel_casts(lhs).kind, AstExprKind::IntLit(0))
                    || is_byte_ptr_expr(lhs).is_some();
                check_e(lhs, cands, bad, is_byte_ptr_expr, l_ok, d + 1);
                check_e(rhs, cands, bad, is_byte_ptr_expr, r_ok, d + 1);
            }
            _ => for_each_child_expr(e, &mut |c| {
                check_e(c, cands, bad, is_byte_ptr_expr, false, d + 1);
            }),
        }
    }
    let record_def = |n: &str,
                      rhs: &AstExpr,
                      cands: &mut FastMap<String, Option<bool>>,
                      bad: &mut FastSet<String>| {
        if !cands.contains_key(n) {
            return;
        }
        if let AstExprKind::Binary {
            op: AstBinaryOp::Add | AstBinaryOp::Sub,
            lhs,
            rhs: rr,
        } = &peel_non_narrow_casts(rhs, 64, 64).kind
            && matches!(&peel_non_narrow_casts(lhs, 64, 64).kind, AstExprKind::Var(bn) if bn == n)
            && matches!(peel_non_narrow_casts(rr, 64, 64).kind, AstExprKind::IntLit(k) if k <= 64)
        {
            return;
        }
        if let Some(is_c) = is_byte_ptr_expr(rhs) {
            if let Some(slot) = cands.get_mut(n) {
                match *slot {
                    None => *slot = Some(is_c),
                    Some(prev) => *slot = Some(prev || is_c),
                }
            }
            return;
        }
        bad.insert(n.to_string());
    };
    walk_stmts(&func.body, 0, &mut |s| match &s.kind {
        AstStmtKind::VarDecl { var, init: Some(e) } => {
            if cands.contains_key(&var.name) {
                record_def(&var.name, e, &mut cands, &mut bad);
            } else {
                check_e(e, &cands, &mut bad, &is_byte_ptr_expr, false, 0);
            }
        }
        AstStmtKind::Assign { lhs, rhs } => {
            if let AstExprKind::Var(n) = &lhs.kind
                && cands.contains_key(n)
            {
                record_def(n, rhs, &mut cands, &mut bad);
                return;
            }
            check_e(lhs, &cands, &mut bad, &is_byte_ptr_expr, false, 0);
            check_e(rhs, &cands, &mut bad, &is_byte_ptr_expr, false, 0);
        }
        AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
            check_e(e, &cands, &mut bad, &is_byte_ptr_expr, false, 0);
        }
        AstStmtKind::If { cond, .. }
        | AstStmtKind::While { cond, .. }
        | AstStmtKind::DoWhile { cond, .. } => {
            check_e(cond, &cands, &mut bad, &is_byte_ptr_expr, false, 0);
        }
        AstStmtKind::For { cond: Some(c), .. } => {
            check_e(c, &cands, &mut bad, &is_byte_ptr_expr, false, 0);
        }
        AstStmtKind::Switch { selector, .. } => {
            check_e(selector, &cands, &mut bad, &is_byte_ptr_expr, false, 0);
        }
        _ => {}
    });
    let chosen: FastMap<String, AstType> = cands
        .into_iter()
        .filter_map(|(k, v)| {
            if bad.contains(&k) {
                return None;
            }
            let is_c = v?;
            let ty = if is_c {
                AstType::const_ptr(AstType::uint(8))
            } else {
                AstType::ptr(AstType::uint(8))
            };
            Some((k, ty))
        })
        .collect();
    if !chosen.is_empty() {
        retype_vars_lossless(func, &chosen, 64, 64);
    }
}

/// Retype declared variables and their `Var` references without stripping narrowing casts on RHS.
pub(crate) fn retype_vars_lossless(
    func: &mut AstFunc,
    tys: &FastMap<String, AstType>,
    min_peel_bits: u16,
    ptr_bits: u16,
) {
    for l in &mut func.locals {
        if let Some(t) = tys.get(&l.name) {
            l.ty = t.clone();
        }
    }
    walk_stmts_mut(&mut func.body, 0, &mut |s| match &mut s.kind {
        AstStmtKind::VarDecl { var, init } => {
            if let Some(t) = tys.get(&var.name) {
                var.ty = t.clone();
                if let Some(e) = init
                    && min_peel_bits > 0
                {
                    *e = peel_non_narrow_casts(e, min_peel_bits, ptr_bits).clone();
                }
            }
        }
        AstStmtKind::Assign { lhs, rhs } => {
            if let AstExprKind::Var(n) = &lhs.kind
                && tys.contains_key(n)
                && min_peel_bits > 0
            {
                *rhs = peel_non_narrow_casts(rhs, min_peel_bits, ptr_bits).clone();
            }
        }
        _ => {}
    });
    fn rw_e(e: &mut AstExpr, tys: &FastMap<String, AstType>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        if let AstExprKind::Var(n) = &e.kind
            && let Some(t) = tys.get(n)
        {
            e.ty = t.clone();
            return;
        }
        for_each_child_expr_mut(e, &mut |c| rw_e(c, tys, d + 1));
    }
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, _| rw_e(e, tys, 0));
}

/// Retype `uint32_t` locals initialized to a small negative 32-bit offset (`0xffff_f000..=0xffff_ffff`,
/// e.g. AArch64 `va_list.__gr_offs = -56`) to `int32_t` when every read is strictly signed-safe
/// (`(int32_t)v`, `==`/`!=` zero/small const, or `v +/- small_const`, with no unsigned ordering,
/// shifts, bitwise, or division/remainder).
fn retype_signed_neg_init_u32_locals(func: &mut AstFunc) {
    let cenv = crate::display_type_opt::collect_consistent_env(func);
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let params: FastSet<String> = func.params.iter().map(|p| p.name.clone()).collect();
    let u32_locals: FastSet<String> = cenv
        .iter()
        .filter(|(n, ty)| {
            !params.contains(*n) && !addr_taken.contains(*n) && **ty == AstType::uint(32)
        })
        .map(|(n, _)| n.clone())
        .collect();
    if u32_locals.is_empty() {
        return;
    }
    let is_small_neg_u32 = |v: u128| -> bool { (0xffff_f000..=0xffff_ffff).contains(&v) };
    let mut seeds: FastSet<String> = new_fast_set();
    walk_stmts(&func.body, 0, &mut |s| {
        if let AstStmtKind::VarDecl { var, init: Some(e) } = &s.kind
            && u32_locals.contains(&var.name)
            && let AstExprKind::IntLit(v) = peel_non_narrow_casts(e, 32, 32).kind
            && is_small_neg_u32(v)
        {
            seeds.insert(var.name.clone());
        }
    });
    if seeds.is_empty() {
        return;
    }
    // 1. Expand `seeds` transitively to `u32` locals assigned `seed` or `seed +/- small_const`
    //    (e.g. `var_5 = var_1 + 8; var_14 = var_1 + 16;`), then shrink to a signed-safe fixpoint.
    for _ in 0..8 {
        let before = seeds.len();
        walk_stmts(&func.body, 0, &mut |s| {
            let (n, rhs) = match &s.kind {
                AstStmtKind::VarDecl { var, init: Some(e) } => (var.name.as_str(), e),
                AstStmtKind::Assign { lhs, rhs } => match &lhs.kind {
                    AstExprKind::Var(n) => (n.as_str(), rhs),
                    _ => return,
                },
                _ => return,
            };
            if !u32_locals.contains(n) || seeds.contains(n) {
                return;
            }
            let p = peel_non_narrow_casts(rhs, 32, 32);
            let from_seed = match &p.kind {
                AstExprKind::Var(vn) => seeds.contains(vn),
                AstExprKind::Binary {
                    op: AstBinaryOp::Add | AstBinaryOp::Sub,
                    lhs,
                    rhs: r,
                } => {
                    matches!(&lhs.kind, AstExprKind::Var(vn) if seeds.contains(vn))
                        && r.ty == AstType::uint(32)
                        && matches!(r.kind, AstExprKind::IntLit(k) if k <= 4096)
                        && crate::display_struct_stores::is_nonneg_int_mask_within(r, 32)
                }
                _ => false,
            };
            if from_seed {
                seeds.insert(n.to_string());
            }
        });
        if seeds.len() == before {
            break;
        }
    }
    // Check that each seed is never used in unsigned-sensitive operations (greatest fixpoint).
    let mut bad: FastSet<String> = new_fast_set();
    let mut saw_signed_use: FastSet<String> = new_fast_set();
    fn check_e(
        e: &AstExpr,
        seeds: &FastSet<String>,
        bad: &mut FastSet<String>,
        saw_signed: &mut FastSet<String>,
        ok_signed: bool,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            bad.extend(seeds.iter().cloned());
            return;
        }
        match &e.kind {
            AstExprKind::Var(n) if seeds.contains(n) => {
                if !ok_signed {
                    bad.insert(n.clone());
                }
            }
            AstExprKind::Cast {
                target:
                    AstType::Int {
                        bits: 32,
                        signed: true,
                    },
                expr: inn,
            } => {
                if let AstExprKind::Var(n) = &inn.kind
                    && seeds.contains(n)
                {
                    saw_signed.insert(n.clone());
                }
                check_e(inn, seeds, bad, saw_signed, true, d + 1);
            }
            AstExprKind::Binary {
                op: AstBinaryOp::Add | AstBinaryOp::Sub,
                lhs,
                rhs,
            } if rhs.ty == AstType::uint(32)
                && matches!(rhs.kind, AstExprKind::IntLit(k) if (2..=4096).contains(&k))
                && crate::display_struct_stores::is_nonneg_int_mask_within(rhs, 32) =>
            {
                check_e(lhs, seeds, bad, saw_signed, ok_signed, d + 1);
            }
            AstExprKind::Binary {
                op: AstBinaryOp::Eq | AstBinaryOp::Ne,
                lhs,
                rhs,
            } => {
                let l_ok = crate::display_struct_stores::is_nonneg_int_mask_within(rhs, 31);
                let r_ok = crate::display_struct_stores::is_nonneg_int_mask_within(lhs, 31);
                check_e(lhs, seeds, bad, saw_signed, l_ok, d + 1);
                check_e(rhs, seeds, bad, saw_signed, r_ok, d + 1);
            }
            AstExprKind::Unary {
                op: AstUnaryOp::LogNot,
                arg,
            } => check_e(arg, seeds, bad, saw_signed, true, d + 1),
            _ => for_each_child_expr(e, &mut |c| {
                check_e(c, seeds, bad, saw_signed, false, d + 1);
            }),
        }
    }
    let mut converged = false;
    for _ in 0..8 {
        bad.clear();
        saw_signed_use.clear();
        walk_stmts(&func.body, 0, &mut |s| match &s.kind {
            AstStmtKind::Assign { lhs, rhs } => {
                if let AstExprKind::Var(n) = &lhs.kind
                    && seeds.contains(n)
                {
                    let rhs_ok = matches!(rhs.kind, AstExprKind::IntLit(v) if v == 0 || is_small_neg_u32(v))
                        || matches!(rhs.ty, AstType::Int { bits: 32, .. });
                    if !rhs_ok {
                        bad.insert(n.clone());
                    }
                    check_e(rhs, &seeds, &mut bad, &mut saw_signed_use, true, 0);
                    return;
                }
                if !matches!(lhs.kind, AstExprKind::Var(_)) {
                    check_e(lhs, &seeds, &mut bad, &mut saw_signed_use, false, 0);
                }
                check_e(rhs, &seeds, &mut bad, &mut saw_signed_use, false, 0);
            }
            AstStmtKind::VarDecl { var, init: Some(e) } => {
                let is_seed = seeds.contains(&var.name);
                if is_seed {
                    let rhs_ok = matches!(e.kind, AstExprKind::IntLit(v) if v == 0 || is_small_neg_u32(v))
                        || matches!(e.ty, AstType::Int { bits: 32, .. });
                    if !rhs_ok {
                        bad.insert(var.name.clone());
                    }
                }
                check_e(e, &seeds, &mut bad, &mut saw_signed_use, is_seed, 0);
            }
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                check_e(e, &seeds, &mut bad, &mut saw_signed_use, false, 0);
            }
            AstStmtKind::If { cond, .. }
            | AstStmtKind::While { cond, .. }
            | AstStmtKind::DoWhile { cond, .. } => {
                check_e(cond, &seeds, &mut bad, &mut saw_signed_use, true, 0);
            }
            AstStmtKind::For { cond: Some(c), .. } => {
                check_e(c, &seeds, &mut bad, &mut saw_signed_use, true, 0);
            }
            AstStmtKind::Switch { selector, .. } => {
                check_e(selector, &seeds, &mut bad, &mut saw_signed_use, false, 0);
            }
            _ => {}
        });
        let before = seeds.len();
        seeds.retain(|n| !bad.contains(n));
        if seeds.len() == before {
            converged = true;
            break;
        }
    }
    if !converged {
        return;
    }
    let chosen: FastMap<String, AstType> = seeds
        .into_iter()
        .filter(|n| saw_signed_use.contains(n))
        .map(|n| (n, AstType::sint(32)))
        .collect();
    if chosen.is_empty() {
        return;
    }
    retype_vars_lossless(func, &chosen, 0, 64);
    // Strip now-redundant `(int32_t)v` casts on retyped locals.
    fn strip_i32(e: &mut AstExpr, chosen: &FastMap<String, AstType>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        for_each_child_expr_mut(e, &mut |c| strip_i32(c, chosen, d + 1));
        if let AstExprKind::Cast {
            target:
                AstType::Int {
                    bits: 32,
                    signed: true,
                },
            expr: inn,
        } = &e.kind
            && matches!(&inn.kind, AstExprKind::Var(n) if chosen.contains_key(n))
        {
            *e = (**inn).clone();
        }
    }
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, _| strip_i32(e, &chosen, 0));
}
