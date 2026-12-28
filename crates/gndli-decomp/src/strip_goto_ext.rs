// SPDX-License-Identifier: MIT OR Apache-2.0
//! Additional structured `goto`-elimination rewrites invoked by [`crate::strip_goto`]:
//! - Hoisting nested jump-in terminating label tails (`if (c) { ...; L: <term_tail> }`) out to the
//!   enclosing loop or terminating block whenever `<term_tail>` contains no labels or `VarDecl`s
//!   and stays strictly in the same loop/switch scope, so `strip_strict_goto` can fold incoming
//!   `goto L;` into structured `if`/`else` chains (and Rust avoids `__cfg_state` dispatch loops).

use gndli_core::{FastMap, FastSet, new_fast_map, new_fast_set};

use crate::ast::{AstStmt, AstStmtKind, MAX_AST_DEPTH};

/// Run jump-into-if-then normalization, duplicate branch-tail stripping before labels, and
/// trivial trailing `continue;` stripping (never increases `goto` count).
pub(crate) fn cleanup_dedup_and_jump_in(stmts: &mut Vec<AstStmt>, is_loop_body: bool) -> bool {
    let mut fn_gotos: FastMap<String, usize> = new_fast_map();
    count_all_gotos(stmts, &mut fn_gotos, 0);
    let mut changed = false;
    fn rec(
        stmts: &mut Vec<AstStmt>,
        is_loop: bool,
        fn_gotos: &FastMap<String, usize>,
        changed: &mut bool,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        for s in stmts.iter_mut() {
            match &mut s.kind {
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::For { body, .. } => rec(body, true, fn_gotos, changed, d + 1),
                AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    rec(then_body, false, fn_gotos, changed, d + 1);
                    if let Some(eb) = else_body {
                        rec(eb, false, fn_gotos, changed, d + 1);
                    }
                }
                AstStmtKind::Block(b) => rec(b, false, fn_gotos, changed, d + 1),
                AstStmtKind::Switch { arms, default, .. } => {
                    for a in arms {
                        rec(&mut a.body, false, fn_gotos, changed, d + 1);
                    }
                    if let Some(df) = default {
                        rec(df, false, fn_gotos, changed, d + 1);
                    }
                }
                _ => {}
            }
        }
        if is_loop && matches!(stmts.last().map(|s| &s.kind), Some(AstStmtKind::Continue)) {
            stmts.pop();
            *changed = true;
        }
        if elim_jump_into_if_then(stmts, fn_gotos) {
            *changed = true;
        }
        if dedup_branch_tail_before_label(stmts, is_loop) {
            *changed = true;
        }
    }
    rec(stmts, is_loop_body, &fn_gotos, &mut changed, 0);
    changed
}

fn count_all_gotos(stmts: &[AstStmt], out: &mut FastMap<String, usize>, depth: usize) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Goto(l) => *out.entry(l.clone()).or_insert(0) += 1,
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                count_all_gotos(then_body, out, depth + 1);
                if let Some(eb) = else_body {
                    count_all_gotos(eb, out, depth + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => count_all_gotos(body, out, depth + 1),
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    count_all_gotos(&a.body, out, depth + 1);
                }
                if let Some(df) = default {
                    count_all_gotos(df, out, depth + 1);
                }
            }
            _ => {}
        }
    }
}

/// Hoist nested jump-in terminating label tails out to enclosing loop/terminating blocks.
/// Returns `true` if any label tail was hoisted.
pub(crate) fn hoist_nested_labels_ctx(stmts: &mut Vec<AstStmt>, is_loop_body: bool) -> bool {
    let mut changed = false;
    hoist_ctx(stmts, is_loop_body, &mut changed, 0);
    changed
}

fn hoist_ctx(stmts: &mut Vec<AstStmt>, is_loop_body: bool, changed: &mut bool, depth: usize) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts.iter_mut() {
        match &mut s.kind {
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. } => hoist_ctx(body, true, changed, depth + 1),
            AstStmtKind::Block(body) => hoist_ctx(body, false, changed, depth + 1),
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    hoist_ctx(&mut a.body, false, changed, depth + 1);
                }
                if let Some(d) = default {
                    hoist_ctx(d, false, changed, depth + 1);
                }
            }
            _ => {}
        }
    }
    let ends_term = stmts.last().is_some_and(AstStmt::terminates);
    if !ends_term && !is_loop_body {
        return;
    }
    let mut local_gotos: FastMap<String, usize> = new_fast_map();
    let mut outer_gotos: FastSet<String> = new_fast_set();
    count_scope_gotos(stmts, true, &mut local_gotos, &mut outer_gotos, 0);
    if local_gotos.is_empty() {
        return;
    }
    let mut extracted: Vec<(String, Vec<AstStmt>)> = Vec::new();
    let mut seen: FastSet<String> = new_fast_set();
    for s in stmts.iter_mut() {
        extract_tail_from_if(s, &local_gotos, &outer_gotos, &mut seen, &mut extracted, 0);
    }
    if extracted.is_empty() {
        return;
    }
    if !ends_term && is_loop_body {
        stmts.push(AstStmt::new(AstStmtKind::Continue, None));
    }
    for (lbl, tail) in extracted {
        let addr = tail.first().and_then(|s| s.origin_addr);
        stmts.push(AstStmt::new(AstStmtKind::Label(lbl), addr));
        stmts.extend(tail);
    }
    let _dedup = dedup_branch_tail_before_label(stmts, is_loop_body);
    *changed = true;
}

fn count_scope_gotos(
    stmts: &[AstStmt],
    same_scope: bool,
    local: &mut FastMap<String, usize>,
    other: &mut FastSet<String>,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Goto(l) => {
                if same_scope {
                    *local.entry(l.clone()).or_insert(0) += 1;
                } else {
                    other.insert(l.clone());
                }
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                count_scope_gotos(then_body, same_scope, local, other, depth + 1);
                if let Some(eb) = else_body {
                    count_scope_gotos(eb, same_scope, local, other, depth + 1);
                }
            }
            AstStmtKind::Block(b) => count_scope_gotos(b, same_scope, local, other, depth + 1),
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. } => {
                count_scope_gotos(body, false, local, other, depth + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    count_scope_gotos(&a.body, false, local, other, depth + 1);
                }
                if let Some(d) = default {
                    count_scope_gotos(d, false, local, other, depth + 1);
                }
            }
            _ => {}
        }
    }
}

fn extract_tail_from_if(
    s: &mut AstStmt,
    local_gotos: &FastMap<String, usize>,
    outer_gotos: &FastSet<String>,
    seen: &mut FastSet<String>,
    out: &mut Vec<(String, Vec<AstStmt>)>,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    if let AstStmtKind::If {
        then_body,
        else_body,
        ..
    } = &mut s.kind
    {
        try_split_branch_tail(then_body, local_gotos, outer_gotos, seen, out);
        for child in then_body.iter_mut() {
            extract_tail_from_if(child, local_gotos, outer_gotos, seen, out, depth + 1);
        }
        if let Some(eb) = else_body {
            try_split_branch_tail(eb, local_gotos, outer_gotos, seen, out);
            for child in eb.iter_mut() {
                extract_tail_from_if(child, local_gotos, outer_gotos, seen, out, depth + 1);
            }
        }
    }
}

fn try_split_branch_tail(
    branch: &mut Vec<AstStmt>,
    local_gotos: &FastMap<String, usize>,
    outer_gotos: &FastSet<String>,
    seen: &mut FastSet<String>,
    out: &mut Vec<(String, Vec<AstStmt>)>,
) {
    if !branch.last().is_some_and(AstStmt::terminates) {
        return;
    }
    for pos in 0..branch.len() {
        let AstStmtKind::Label(ref lbl) = branch[pos].kind else {
            continue;
        };
        if seen.contains(lbl)
            || outer_gotos.contains(lbl)
            || local_gotos.get(lbl).copied().unwrap_or(0) == 0
        {
            continue;
        }
        let mut in_branch_g = new_fast_map();
        let mut in_branch_o = new_fast_set();
        count_scope_gotos(branch, true, &mut in_branch_g, &mut in_branch_o, 0);
        let tot = local_gotos.get(lbl).copied().unwrap_or(0);
        if in_branch_g.get(lbl).copied().unwrap_or(0) >= tot {
            continue;
        }
        let suffix = &branch[pos + 1..];
        if suffix.is_empty()
            || suffix.iter().any(|x| {
                matches!(x.kind, AstStmtKind::VarDecl { .. })
                    || has_any_label(x, 0)
                    || has_any_goto(x, 0)
            })
            || !suffix.last().is_some_and(AstStmt::terminates)
            || prefix_declares_var_used_in(&branch[..pos], suffix)
        {
            continue;
        }
        let lbl_owned = lbl.clone();
        let addr = branch[pos].origin_addr;
        let tail = branch.split_off(pos + 1);
        branch[pos] = AstStmt::new(AstStmtKind::Goto(lbl_owned.clone()), addr);
        seen.insert(lbl_owned.clone());
        out.push((lbl_owned, tail));
        return;
    }
}

fn has_any_goto(s: &AstStmt, depth: usize) -> bool {
    if depth > MAX_AST_DEPTH {
        return true;
    }
    match &s.kind {
        AstStmtKind::Goto(_) => true,
        AstStmtKind::If {
            then_body,
            else_body,
            ..
        } => {
            then_body.iter().any(|x| has_any_goto(x, depth + 1))
                || else_body
                    .as_deref()
                    .is_some_and(|eb| eb.iter().any(|x| has_any_goto(x, depth + 1)))
        }
        AstStmtKind::While { body, .. }
        | AstStmtKind::DoWhile { body, .. }
        | AstStmtKind::For { body, .. }
        | AstStmtKind::Block(body) => body.iter().any(|x| has_any_goto(x, depth + 1)),
        AstStmtKind::Switch { arms, default, .. } => {
            arms.iter()
                .any(|a| a.body.iter().any(|x| has_any_goto(x, depth + 1)))
                || default
                    .as_deref()
                    .is_some_and(|d| d.iter().any(|x| has_any_goto(x, depth + 1)))
        }
        _ => false,
    }
}

/// If `if (c) { ... } else { ...; T; [continue;] }` is immediately followed by `L: T;` (where
/// `T` either ends with a terminator or sits at the end of a loop body), drop the duplicated
/// trailing `T; [continue;]` from `else` so it falls through directly into `L:`.
fn dedup_branch_tail_before_label(stmts: &mut [AstStmt], is_loop_body: bool) -> bool {
    let mut changed = false;
    for i in 0..stmts.len().saturating_sub(2) {
        let AstStmtKind::Label(_) = &stmts[i + 1].kind else {
            continue;
        };
        let tail_start = i + 2;
        let tail_end = stmts[tail_start..]
            .iter()
            .position(|s| matches!(s.kind, AstStmtKind::Label(_)))
            .map_or(stmts.len(), |p| tail_start + p);
        if tail_end <= tail_start {
            continue;
        }
        let at_loop_end = is_loop_body && tail_end == stmts.len();
        let tail_slice = stmts[tail_start..tail_end].to_vec();
        let tail_len = tail_slice.len();
        if !at_loop_end && !tail_slice.last().is_some_and(AstStmt::terminates) {
            continue;
        }
        if let AstStmtKind::If {
            else_body: Some(eb),
            ..
        } = &mut stmts[i].kind
        {
            let has_trailing_cont =
                at_loop_end && matches!(eb.last().map(|s| &s.kind), Some(AstStmtKind::Continue));
            let eff_len = eb.len().saturating_sub(usize::from(has_trailing_cont));
            if eff_len >= tail_len
                && crate::ast_struct_opt::stmts_struct_eq(
                    &eb[eff_len - tail_len..eff_len],
                    &tail_slice,
                    0,
                )
            {
                eb.truncate(eff_len - tail_len);
                changed = true;
            }
        }
    }
    changed
}

fn prefix_declares_var_used_in(prefix: &[AstStmt], suffix: &[AstStmt]) -> bool {
    let mut decls = new_fast_set();
    for s in prefix {
        if let AstStmtKind::VarDecl { var, .. } = &s.kind {
            decls.insert(var.name.clone());
        }
    }
    if decls.is_empty() {
        return false;
    }
    let mut used = std::collections::BTreeSet::new();
    crate::ast_cleanup::collect_used_vars_stmts(suffix, &mut used, 0);
    decls.iter().any(|d| used.contains(d))
}

/// Normalize `if (c1) { P; if (c2) { L: S; } else { E; } R; } goto L;` when `L` has a single
/// function-wide incoming `goto` right after `if (c1)`, `S` is a small label/vardecl-free block
/// (`<= 4` stmts), and `P` declares no vars used in `R` — rewriting to
/// `if (c1) { P; if (c2) { S; } else { E; } } else { S; } R;`.
fn elim_jump_into_if_then(stmts: &mut Vec<AstStmt>, fn_gotos: &FastMap<String, usize>) -> bool {
    let mut local_g = new_fast_map();
    let mut outer_g = new_fast_set();
    count_scope_gotos(stmts, true, &mut local_g, &mut outer_g, 0);
    for i in 0..stmts.len().saturating_sub(1) {
        let AstStmtKind::Goto(ref lbl) = stmts[i + 1].kind else {
            continue;
        };
        if outer_g.contains(lbl)
            || local_g.get(lbl).copied().unwrap_or(0) != 1
            || fn_gotos.get(lbl).copied().unwrap_or(0) != 1
        {
            continue;
        }
        let target_lbl = lbl.clone();
        let can_split = if let AstStmtKind::If {
            then_body,
            else_body: None,
            ..
        } = &stmts[i].kind
            && then_body.last().is_some_and(AstStmt::terminates)
        {
            then_body.iter().position(|s| {
                if let AstStmtKind::If {
                    then_body: inner_tb,
                    ..
                } = &s.kind
                {
                    matches!(inner_tb.first().map(|x| &x.kind), Some(AstStmtKind::Label(l)) if l == &target_lbl)
                        && inner_tb.len() >= 2
                        && inner_tb.len() <= 5
                        && inner_tb[1..].iter().all(|x| !matches!(x.kind, AstStmtKind::VarDecl { .. }) && !has_any_label(x, 0))
                } else {
                    false
                }
            })
        } else {
            None
        };
        let Some(pos) = can_split else {
            continue;
        };
        let AstStmtKind::If {
            then_body,
            else_body,
            ..
        } = &mut stmts[i].kind
        else {
            continue;
        };
        if prefix_declares_var_used_in(&then_body[..pos], &then_body[pos + 1..]) {
            continue;
        }
        let suffix = then_body.split_off(pos + 1);
        let dup_s = if let AstStmtKind::If {
            then_body: inner_tb,
            ..
        } = &mut then_body[pos].kind
        {
            inner_tb.remove(0);
            inner_tb.clone()
        } else {
            continue;
        };
        *else_body = Some(dup_s);
        // Remove the now-redundant `goto L;` and splice `suffix` right after the `if/else`.
        stmts.remove(i + 1);
        stmts.splice(i + 1..i + 1, suffix);
        return true;
    }
    false
}

pub(crate) fn has_any_label(s: &AstStmt, depth: usize) -> bool {
    if depth > MAX_AST_DEPTH {
        return true;
    }
    match &s.kind {
        AstStmtKind::Label(_) => true,
        AstStmtKind::If {
            then_body,
            else_body,
            ..
        } => {
            then_body.iter().any(|x| has_any_label(x, depth + 1))
                || else_body
                    .as_deref()
                    .is_some_and(|eb| eb.iter().any(|x| has_any_label(x, depth + 1)))
        }
        AstStmtKind::While { body, .. }
        | AstStmtKind::DoWhile { body, .. }
        | AstStmtKind::For { body, .. }
        | AstStmtKind::Block(body) => body.iter().any(|x| has_any_label(x, depth + 1)),
        AstStmtKind::Switch { arms, default, .. } => {
            arms.iter()
                .any(|a| a.body.iter().any(|x| has_any_label(x, depth + 1)))
                || default
                    .as_deref()
                    .is_some_and(|d| d.iter().any(|x| has_any_label(x, depth + 1)))
        }
        _ => false,
    }
}

/// Count recursive AST statements in `stmts`, stopping early once `limit` is reached.
pub(crate) fn stmt_tree_size_cap(stmts: &[AstStmt], limit: usize, depth: usize) -> usize {
    if depth > MAX_AST_DEPTH {
        return limit;
    }
    let mut total = 0usize;
    for s in stmts {
        total = total.saturating_add(1);
        if total >= limit {
            return limit;
        }
        let rem = limit - total;
        let sub = match &s.kind {
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                let t = stmt_tree_size_cap(then_body, rem, depth + 1);
                let e = else_body.as_deref().map_or(0, |eb| {
                    stmt_tree_size_cap(eb, rem.saturating_sub(t), depth + 1)
                });
                t.saturating_add(e)
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => stmt_tree_size_cap(body, rem, depth + 1),
            AstStmtKind::Switch { arms, default, .. } => {
                let mut acc = 0usize;
                for a in arms {
                    acc = acc.saturating_add(stmt_tree_size_cap(
                        &a.body,
                        rem.saturating_sub(acc),
                        depth + 1,
                    ));
                    if acc >= rem {
                        break;
                    }
                }
                if acc < rem
                    && let Some(d) = default
                {
                    acc = acc.saturating_add(stmt_tree_size_cap(
                        d,
                        rem.saturating_sub(acc),
                        depth + 1,
                    ));
                }
                acc
            }
            _ => 0,
        };
        total = total.saturating_add(sub).min(limit);
        if total >= limit {
            return limit;
        }
    }
    total
}
