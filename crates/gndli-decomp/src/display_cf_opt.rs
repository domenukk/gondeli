// SPDX-License-Identifier: MIT OR Apache-2.0
//! Display-only loop-latch tail factoring and local `if/else` partial-register mask cleanup
//! invoked by [`crate::display_ptr_opt`].

use std::collections::BTreeSet;

use gndli_core::{FastMap, FastSet, new_fast_map, new_fast_set};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstVar,
    MAX_AST_DEPTH,
};
use crate::ast_struct_opt::stmts_struct_eq;
use crate::display_refine::{
    for_each_child_expr, for_each_child_expr_mut, peel_casts, walk_stmt_exprs, walk_stmts,
};

/// Factor a duplicated loop-latch tail `if (c) { ... } else { ...; T; continue; } lbl: T` at the
/// end of a loop body, fold trailing `if (k) { ...; goto lbl; } rest` into `else { rest }`, and
/// delete `lbl:` if no `goto lbl` remains anywhere in the function.
pub(crate) fn factor_loop_latch_goto_tails(func: &mut AstFunc) {
    fn has_label(stmts: &[AstStmt]) -> bool {
        let mut found = false;
        walk_stmts(stmts, 0, &mut |s| {
            if matches!(s.kind, AstStmtKind::Label(_)) {
                found = true;
            }
        });
        found
    }
    fn has_vardecl(stmts: &[AstStmt]) -> bool {
        let mut found = false;
        walk_stmts(stmts, 0, &mut |s| {
            if matches!(s.kind, AstStmtKind::VarDecl { .. }) {
                found = true;
            }
        });
        found
    }
    fn strip_tail_goto(stmts: &mut Vec<AstStmt>, lbl: &str) {
        if matches!(stmts.last().map(|s| &s.kind), Some(AstStmtKind::Goto(g)) if g == lbl) {
            stmts.pop();
        }
        if let Some(last) = stmts.last_mut()
            && let AstStmtKind::If {
                then_body,
                else_body,
                ..
            } = &mut last.kind
        {
            strip_tail_goto(then_body, lbl);
            if let Some(eb) = else_body {
                strip_tail_goto(eb, lbl);
            }
        }
    }
    fn stmt_contains_goto(stmts: &[AstStmt], lbl: &str) -> bool {
        let mut found = false;
        walk_stmts(stmts, 0, &mut |s| {
            if matches!(&s.kind, AstStmtKind::Goto(g) if g == lbl) {
                found = true;
            }
        });
        found
    }
    fn append_to_fallthrough(stmts: &mut Vec<AstStmt>, fallback: &[AstStmt]) {
        if stmts.last().is_some_and(AstStmt::terminates) {
            return;
        }
        stmts.extend(fallback.iter().cloned());
    }
    fn stmt_tree_size(stmts: &[AstStmt], limit: usize) -> usize {
        let mut n = 0usize;
        for s in stmts {
            n += 1;
            if n >= limit {
                return limit;
            }
            let sub = match &s.kind {
                AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    stmt_tree_size(then_body, limit - n)
                        + else_body
                            .as_deref()
                            .map_or(0, |eb| stmt_tree_size(eb, limit - n))
                }
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::For { body, .. }
                | AstStmtKind::Block(body) => stmt_tree_size(body, limit - n),
                AstStmtKind::Switch { arms, default, .. } => {
                    let mut acc = 0usize;
                    for a in arms {
                        acc = acc.saturating_add(stmt_tree_size(&a.body, limit));
                    }
                    if let Some(df) = default {
                        acc = acc.saturating_add(stmt_tree_size(df, limit));
                    }
                    acc
                }
                _ => 0,
            };
            n = (n + sub).min(limit);
        }
        n
    }
    fn fold_guard_gotos(stmts: &mut Vec<AstStmt>, lbl: &str, d: usize) {
        if d > 32 || has_label(stmts) {
            return;
        }
        let mut i = stmts.len();
        while i > 0 {
            i -= 1;
            let is_guard = matches!(
                &stmts[i].kind,
                AstStmtKind::If {
                    then_body,
                    else_body: None,
                    ..
                } if matches!(then_body.last().map(|s| &s.kind), Some(AstStmtKind::Goto(g)) if g == lbl)
            );
            if is_guard && i + 1 < stmts.len() {
                let mut rest = stmts.split_off(i + 1);
                strip_tail_goto(&mut rest, lbl);
                if let AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } = &mut stmts[i].kind
                {
                    then_body.pop();
                    *else_body = Some(rest);
                }
                continue;
            }
            // Also push a tiny trailing fallback `rest` (e.g. `var_4 = (uint8_t)var_2;`) into both
            // branches of a preceding `if/else` containing `goto lbl` so guard-folding can turn a
            // binary-search dispatch tree into a goto-free `if/else if` chain.
            if i + 1 < stmts.len()
                && stmts.len() - (i + 1) <= 2
                && stmt_tree_size(&stmts[i + 1..], 5) <= 4
                && !has_label(&stmts[i + 1..])
                && !has_vardecl(&stmts[i + 1..])
                && matches!(
                    &stmts[i].kind,
                    AstStmtKind::If {
                        then_body,
                        else_body: Some(eb),
                        ..
                    } if stmt_contains_goto(then_body, lbl) || stmt_contains_goto(eb, lbl)
                )
            {
                let rest = stmts.split_off(i + 1);
                if let AstStmtKind::If {
                    then_body,
                    else_body: Some(eb),
                    ..
                } = &mut stmts[i].kind
                {
                    append_to_fallthrough(then_body, &rest);
                    append_to_fallthrough(eb, &rest);
                }
            }
        }
        strip_tail_goto(stmts, lbl);
        if let Some(last) = stmts.last_mut()
            && let AstStmtKind::If {
                then_body,
                else_body,
                ..
            } = &mut last.kind
        {
            fold_guard_gotos(then_body, lbl, d + 1);
            if let Some(eb) = else_body {
                fold_guard_gotos(eb, lbl, d + 1);
            }
        }
    }
    fn try_factor_loop_body(body: &mut [AstStmt]) -> Option<String> {
        let lbl_pos = body
            .iter()
            .position(|s| matches!(s.kind, AstStmtKind::Label(_)))?;
        if lbl_pos == 0 || lbl_pos + 1 >= body.len() {
            return None;
        }
        let AstStmtKind::Label(lbl) = &body[lbl_pos].kind else {
            return None;
        };
        let lbl = lbl.clone();
        let tail = &body[lbl_pos + 1..];
        if tail.len() > 8 || has_label(tail) || has_vardecl(tail) {
            return None;
        }
        let AstStmtKind::If {
            else_body: Some(eb),
            ..
        } = &body[lbl_pos - 1].kind
        else {
            return None;
        };
        let tlen = tail.len();
        if eb.len() < tlen + 1
            || !matches!(eb.last().map(|s| &s.kind), Some(AstStmtKind::Continue))
            || has_vardecl(&eb[..eb.len() - 1 - tlen])
            || !stmts_struct_eq(&eb[eb.len() - 1 - tlen..eb.len() - 1], tail, 0)
        {
            return None;
        }
        if let AstStmtKind::If {
            then_body,
            else_body: Some(eb),
            ..
        } = &mut body[lbl_pos - 1].kind
        {
            eb.truncate(eb.len() - 1 - tlen);
            fold_guard_gotos(then_body, &lbl, 0);
            fold_guard_gotos(eb, &lbl, 0);
            return Some(lbl);
        }
        None
    }
    let mut removed_lbls = Vec::new();
    fn rec(stmts: &mut [AstStmt], removed: &mut Vec<String>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        for s in stmts {
            match &mut s.kind {
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::For { body, .. } => {
                    rec(body, removed, d + 1);
                    if let Some(lbl) = try_factor_loop_body(body) {
                        removed.push(lbl);
                    }
                }
                AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    rec(then_body, removed, d + 1);
                    if let Some(eb) = else_body {
                        rec(eb, removed, d + 1);
                    }
                }
                AstStmtKind::Block(b) => rec(b, removed, d + 1),
                AstStmtKind::Switch { arms, default, .. } => {
                    for a in arms {
                        rec(&mut a.body, removed, d + 1);
                    }
                    if let Some(df) = default {
                        rec(df, removed, d + 1);
                    }
                }
                _ => {}
            }
        }
    }
    rec(&mut func.body, &mut removed_lbls, 0);
    if removed_lbls.is_empty() {
        return;
    }
    let mut live_gotos = BTreeSet::new();
    walk_stmts(&func.body, 0, &mut |s| {
        if let AstStmtKind::Goto(g) = &s.kind {
            live_gotos.insert(g.clone());
        }
    });
    let dead_lbls: FastSet<String> = removed_lbls
        .into_iter()
        .filter(|l| !live_gotos.contains(l))
        .collect();
    if dead_lbls.is_empty() {
        return;
    }
    fn drop_lbls(stmts: &mut Vec<AstStmt>, dead: &FastSet<String>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        stmts.retain(|s| !matches!(&s.kind, AstStmtKind::Label(l) if dead.contains(l)));
        for s in stmts {
            match &mut s.kind {
                AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    drop_lbls(then_body, dead, d + 1);
                    if let Some(eb) = else_body {
                        drop_lbls(eb, dead, d + 1);
                    }
                }
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::For { body, .. }
                | AstStmtKind::Block(body) => drop_lbls(body, dead, d + 1),
                AstStmtKind::Switch { arms, default, .. } => {
                    for a in arms {
                        drop_lbls(&mut a.body, dead, d + 1);
                    }
                    if let Some(df) = default {
                        drop_lbls(df, dead, d + 1);
                    }
                }
                _ => {}
            }
        }
    }
    drop_lbls(&mut func.body, &dead_lbls, 0);
}

/// Replace an `if/else` that merges a low-byte boolean condition into a wider variable via
/// `(x & 0xffffffffffffff00ULL) | (uint8_t)cmp` immediately followed by `if (!(uint8_t)v)` with
/// a fresh `bool` temporary when `v` is provably dead on every path leaving `if (!(uint8_t)v)`.
pub(crate) fn strip_if_else_partial_rmw(func: &mut AstFunc) {
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let mut used_names: BTreeSet<String> = func
        .params
        .iter()
        .chain(func.locals.iter())
        .map(|v| v.name.clone())
        .collect();
    crate::ast_cleanup::collect_used_vars_stmts(&func.body, &mut used_names, 0);
    let added: Vec<AstVar> = Vec::new();
    let next_id = 1u32;

    let cenv = crate::display_type_opt::collect_consistent_env(func);
    fn match_rmw_bool<'a>(
        stmt: &'a AstStmt,
        cenv: &FastMap<String, AstType>,
    ) -> Option<(&'a str, AstExpr)> {
        let AstStmtKind::Assign { lhs, rhs } = &stmt.kind else {
            return None;
        };
        let AstExprKind::Var(name) = &lhs.kind else {
            return None;
        };
        let pr = peel_casts(rhs);
        let pr_is_bool = match &pr.kind {
            AstExprKind::BoolLit(_) => true,
            AstExprKind::Binary { op, .. } => op.is_boolean(),
            AstExprKind::Var(vn) => pr.ty == AstType::Bool && cenv.get(vn) == Some(&AstType::Bool),
            _ => pr.ty == AstType::Bool,
        };
        if (lhs.ty.is_ptr() || lhs.ty.bit_width() > 8) && !core::ptr::eq(pr, rhs) && pr_is_bool {
            return Some((name.as_str(), pr.clone()));
        }
        let AstExprKind::Binary {
            op: AstBinaryOp::BitOr,
            lhs: ol,
            rhs: or,
        } = &pr.kind
        else {
            return None;
        };
        let is_hi_mask = |e: &AstExpr| {
            matches!(
                &peel_casts(e).kind,
                AstExprKind::Binary {
                    op: AstBinaryOp::BitAnd,
                    rhs: m,
                    ..
                } if matches!(peel_casts(m).kind, AstExprKind::IntLit(0xffff_ffff_ffff_ff00))
            )
        };
        let lo = if is_hi_mask(ol) {
            or.as_ref()
        } else if is_hi_mask(or) {
            ol.as_ref()
        } else {
            return None;
        };
        let lp = peel_casts(lo);
        if lp.ty == AstType::Bool
            || matches!(lp.kind, AstExprKind::Binary { op, .. } if op.is_boolean())
        {
            Some((name.as_str(), lp.clone()))
        } else {
            None
        }
    }

    fn only_low8_of(e: &AstExpr, v: &str, in_low8: bool, hits: &mut usize, d: usize) -> bool {
        if d > 32 {
            return false;
        }
        match &e.kind {
            AstExprKind::Var(n) if n == v => {
                *hits += 1;
                in_low8
            }
            AstExprKind::Cast {
                target: AstType::Int { bits, .. },
                expr: inn,
            } if *bits <= 8 => only_low8_of(inn, v, true, hits, d + 1),
            AstExprKind::Cast { target, expr: inn }
                if in_low8 && (target.is_int_or_bool() || target.is_ptr()) =>
            {
                only_low8_of(inn, v, true, hits, d + 1)
            }
            _ => {
                let mut ok = true;
                for_each_child_expr(e, &mut |c| {
                    if ok && !only_low8_of(c, v, false, hits, d + 1) {
                        ok = false;
                    }
                });
                ok
            }
        }
    }

    fn expr_reads(e: &AstExpr, v: &str, d: usize) -> bool {
        if d > MAX_AST_DEPTH {
            return true;
        }
        if matches!(&e.kind, AstExprKind::Var(n) if n == v) {
            return true;
        }
        let mut found = false;
        for_each_child_expr(e, &mut |c| {
            if !found && expr_reads(c, v, d + 1) {
                found = true;
            }
        });
        found
    }

    fn stmts_read_any(stmts: &[AstStmt], v: &str) -> bool {
        let mut found = false;
        walk_stmt_exprs(stmts, 0, &mut |e| {
            if !found && expr_reads(e, v, 0) {
                found = true;
            }
        });
        found
    }

    /// True if `stmts` unconditionally writes `v = rhs` (not reading `v`) before any read of `v`,
    /// `Label`, `Goto`, `Break`, or `Continue` (or terminates via `Return` without reading `v`).
    fn dead_before_use(stmts: &[AstStmt], v: &str, d: usize) -> bool {
        if d > 32 {
            return false;
        }
        for s in stmts {
            match &s.kind {
                AstStmtKind::Assign { lhs, rhs } => {
                    if matches!(&lhs.kind, AstExprKind::Var(n) if n == v) {
                        return !expr_reads(rhs, v, 0);
                    }
                    if expr_reads(lhs, v, 0) || expr_reads(rhs, v, 0) {
                        return false;
                    }
                }
                AstStmtKind::Return(opt) => {
                    return !opt.as_ref().is_some_and(|e| expr_reads(e, v, 0));
                }
                AstStmtKind::VarDecl { init, .. } => {
                    if init.as_ref().is_some_and(|e| expr_reads(e, v, 0)) {
                        return false;
                    }
                }
                AstStmtKind::Expr(e) => {
                    if expr_reads(e, v, 0) {
                        return false;
                    }
                }
                AstStmtKind::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    if expr_reads(cond, v, 0) {
                        return false;
                    }
                    let t_dead = dead_before_use(then_body, v, d + 1);
                    let e_dead = else_body
                        .as_deref()
                        .is_some_and(|eb| dead_before_use(eb, v, d + 1));
                    if t_dead && e_dead {
                        return true;
                    }
                    let t_safe = t_dead
                        || (!stmts_read_any(then_body, v) && !has_non_return_jump(then_body));
                    let e_safe = e_dead
                        || else_body
                            .as_deref()
                            .is_none_or(|eb| !stmts_read_any(eb, v) && !has_non_return_jump(eb));
                    if t_safe && e_safe {
                        continue;
                    }
                    return false;
                }
                _ => return false,
            }
        }
        false
    }

    fn has_non_return_jump(stmts: &[AstStmt]) -> bool {
        let mut found = false;
        walk_stmts(stmts, 0, &mut |s| {
            if matches!(
                s.kind,
                AstStmtKind::Goto(_) | AstStmtKind::Break | AstStmtKind::Continue
            ) {
                found = true;
            }
        });
        found
    }

    fn replace_low8(e: &mut AstExpr, v: &str, fresh: &str, d: usize) {
        if d > 32 {
            return;
        }
        if let AstExprKind::Cast { target, expr: inn } = &e.kind
            && matches!(target, AstType::Int { bits, .. } if *bits <= 8)
            && matches!(&peel_casts(inn).kind, AstExprKind::Var(n) if n == v)
        {
            *e = AstExpr::var(fresh.to_string(), AstType::Bool, e.origin_addr);
            return;
        }
        for_each_child_expr_mut(e, &mut |c| replace_low8(c, v, fresh, d + 1));
    }

    // Also allow forward `goto` targets when the target starts with `dead_before_use` (or contains
    // no reads of `v` up to the end of `enclosing_loop` where `v` is dead on entry).
    fn check_branch_jumps_dead(stmts: &[AstStmt], v: &str, dead_labels: &FastSet<String>) -> bool {
        let mut ok = true;
        walk_stmts(stmts, 0, &mut |s| match &s.kind {
            AstStmtKind::Goto(g) => {
                if !dead_labels.contains(g) {
                    ok = false;
                }
            }
            AstStmtKind::Break | AstStmtKind::Continue => {
                ok = false;
            }
            _ => {}
        });
        if !ok {
            return false;
        }
        !stmts_read_any(stmts, v)
    }

    /// True if `stmts` contains no read of `v` before either `Return`, an unconditional write to
    /// `v` (not reading `v`), or reaching the end of `stmts` when `fall_is_dead` is true.
    fn dead_from_label(stmts: &[AstStmt], v: &str, fall_is_dead: bool) -> bool {
        if dead_before_use(stmts, v, 0) {
            return true;
        }
        fall_is_dead && !stmts_read_any(stmts, v) && !has_non_return_jump(stmts)
    }

    struct RmwState<'a> {
        addr_taken: &'a FastSet<String>,
        cenv: &'a FastMap<String, AstType>,
        used_names: BTreeSet<String>,
        added: Vec<AstVar>,
        next_id: u32,
    }

    fn rec(
        stmts: &mut [AstStmt],
        dead_after: &FastSet<String>,
        dead_labels: &FastMap<String, FastSet<String>>,
        st: &mut RmwState<'_>,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        let state_cenv = st.cenv;
        for i in 0..stmts.len() {
            if i + 1 < stmts.len()
                && let AstStmtKind::If {
                    then_body,
                    else_body: Some(eb),
                    ..
                } = &stmts[i].kind
                && let (Some(tl), Some(el)) = (then_body.last(), eb.last())
                && let (Some((vt, lo_t)), Some((ve, lo_e))) =
                    (match_rmw_bool(tl, st.cenv), match_rmw_bool(el, st.cenv))
                && vt == ve
                && !st.addr_taken.contains(vt)
                && let AstStmtKind::If {
                    cond,
                    then_body: c_then,
                    else_body: c_else,
                } = &stmts[i + 1].kind
            {
                let mut hits = 0usize;
                let cond_ok = only_low8_of(cond, vt, false, &mut hits, 0) && hits == 1;
                let fall_dead = dead_before_use(&stmts[i + 2..], vt, 0)
                    || (i + 2 == stmts.len() && dead_after.contains(vt));
                let empty_lbls = new_fast_set();
                let v_dead_lbls = dead_labels.get(vt).unwrap_or(&empty_lbls);
                let branches_ok = (!has_non_return_jump(c_then) && !stmts_read_any(c_then, vt)
                    || check_branch_jumps_dead(c_then, vt, v_dead_lbls))
                    && c_else.as_deref().is_none_or(|ce| {
                        (!has_non_return_jump(ce) && !stmts_read_any(ce, vt))
                            || check_branch_jumps_dead(ce, vt, v_dead_lbls)
                    });
                if cond_ok && fall_dead && branches_ok {
                    let vname = vt.to_string();
                    let mut fresh = format!("cmp_{}", st.next_id);
                    while !st.used_names.insert(fresh.clone()) {
                        st.next_id += 1;
                        fresh = format!("cmp_{}", st.next_id);
                    }
                    st.next_id += 1;
                    st.added.push(AstVar {
                        name: fresh.clone(),
                        ty: AstType::Bool,
                        type_id: None,
                        stack_offset: None,
                    });
                    if let AstStmtKind::If {
                        then_body,
                        else_body: Some(eb),
                        ..
                    } = &mut stmts[i].kind
                    {
                        if let Some(last) = then_body.last_mut() {
                            let addr = last.origin_addr;
                            last.kind = AstStmtKind::Assign {
                                lhs: AstExpr::var(fresh.clone(), AstType::Bool, addr),
                                rhs: lo_t,
                            };
                        }
                        if let Some(last) = eb.last_mut() {
                            let addr = last.origin_addr;
                            last.kind = AstStmtKind::Assign {
                                lhs: AstExpr::var(fresh.clone(), AstType::Bool, addr),
                                rhs: lo_e,
                            };
                        }
                    }
                    if let AstStmtKind::If { cond, .. } = &mut stmts[i + 1].kind {
                        replace_low8(cond, &vname, &fresh, 0);
                    }
                }
            }
            // Precompute per-variable dead-after and forward dead-label sets for nested `If`.
            if matches!(stmts[i].kind, AstStmtKind::If { .. }) {
                let mut cands = new_fast_set();
                walk_stmts(core::slice::from_ref(&stmts[i]), 0, &mut |st| {
                    if let Some((vn, _)) = match_rmw_bool(st, state_cenv) {
                        cands.insert(vn.to_string());
                    }
                });
                let after_slice = &stmts[i + 1..];
                let mut local_dead = dead_after.clone();
                let mut local_lbls = dead_labels.clone();
                for c in &cands {
                    if dead_before_use(after_slice, c, 0) {
                        local_dead.insert(c.clone());
                    } else if stmts_read_any(after_slice, c) || has_non_return_jump(after_slice) {
                        local_dead.remove(c);
                    }
                    let fall_is_dead = dead_after.contains(c);
                    for pos in 0..after_slice.len() {
                        if let AstStmtKind::Label(lbl) = &after_slice[pos].kind
                            && dead_from_label(&after_slice[pos + 1..], c, fall_is_dead)
                        {
                            local_lbls.entry(c.clone()).or_default().insert(lbl.clone());
                        }
                    }
                }
                if let AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } = &mut stmts[i].kind
                {
                    rec(then_body, &local_dead, &local_lbls, st, d + 1);
                    if let Some(eb) = else_body {
                        rec(eb, &local_dead, &local_lbls, st, d + 1);
                    }
                }
                continue;
            }
            if matches!(stmts[i].kind, AstStmtKind::While { .. }) {
                let mut cands = new_fast_set();
                let (cond_clone, is_inf) = match &stmts[i].kind {
                    AstStmtKind::While { cond, body } => {
                        walk_stmts(body, 0, &mut |s| {
                            if let Some((vn, _)) = match_rmw_bool(s, state_cenv) {
                                cands.insert(vn.to_string());
                            }
                        });
                        (
                            cond.clone(),
                            matches!(cond.kind, AstExprKind::BoolLit(true)),
                        )
                    }
                    _ => unreachable!(),
                };
                let after_slice = &stmts[i + 1..];
                let mut loop_dead = new_fast_set();
                let AstStmtKind::While { body, .. } = &stmts[i].kind else {
                    unreachable!()
                };
                for c in &cands {
                    let dead_on_exit = is_inf
                        || dead_before_use(after_slice, c, 0)
                        || (dead_after.contains(c)
                            && !stmts_read_any(after_slice, c)
                            && !has_non_return_jump(after_slice));
                    if dead_on_exit && !expr_reads(&cond_clone, c, 0) && dead_before_use(body, c, 0)
                    {
                        loop_dead.insert(c.clone());
                    }
                }
                let AstStmtKind::While { body, .. } = &mut stmts[i].kind else {
                    unreachable!()
                };
                let empty_l = new_fast_map();
                rec(body, &loop_dead, &empty_l, st, d + 1);
                continue;
            }
            match &mut stmts[i].kind {
                AstStmtKind::DoWhile { body, .. } | AstStmtKind::For { body, .. } => {
                    let empty = new_fast_set();
                    let empty_l = new_fast_map();
                    rec(body, &empty, &empty_l, st, d + 1);
                }
                AstStmtKind::Block(b) => {
                    rec(b, dead_after, dead_labels, st, d + 1);
                }
                AstStmtKind::Switch { arms, default, .. } => {
                    let empty = new_fast_set();
                    let empty_l = new_fast_map();
                    for a in arms {
                        rec(&mut a.body, &empty, &empty_l, st, d + 1);
                    }
                    if let Some(df) = default {
                        rec(df, &empty, &empty_l, st, d + 1);
                    }
                }
                _ => {}
            }
        }
    }
    let empty = new_fast_set();
    let empty_l = new_fast_map();
    let mut rmw_state = RmwState {
        addr_taken: &addr_taken,
        cenv: &cenv,
        used_names,
        added,
        next_id,
    };
    rec(&mut func.body, &empty, &empty_l, &mut rmw_state, 0);
    func.locals.extend(rmw_state.added);
}
