// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounded small-exit tail duplication and `goto`-counting helpers for [`crate::strip_goto`].

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{FastMap, FastSet, new_fast_map, new_fast_set};

use crate::ast::{AstStmt, AstStmtKind, MAX_AST_DEPTH};
use crate::ast_cleanup::collect_goto_labels;

/// Maximum length of a terminating suffix block eligible for tail-duplication.
const MAX_TAIL_DUP_STMTS: usize = 6;

/// Maximum incoming `goto` sites allowed when tail-duplicating a small terminating block.
const MAX_TAIL_DUP_SITES: usize = 8;

struct ScopeStats {
    next_scope: u32,
    counts: FastMap<String, usize>,
    goto_scopes: FastMap<String, FastSet<u32>>,
    label_scope: FastMap<String, u32>,
}

pub(crate) fn tail_duplicate_small_exits(stmts: Vec<AstStmt>, changed: &mut bool) -> Vec<AstStmt> {
    let mut stats = ScopeStats {
        next_scope: 1,
        counts: new_fast_map(),
        goto_scopes: new_fast_map(),
        label_scope: new_fast_map(),
    };
    collect_goto_and_label_scopes(&stmts, 0, &mut stats, 0);
    let mut cands: BTreeMap<String, Vec<AstStmt>> = BTreeMap::new();
    collect_small_exit_blocks(&stmts, &stats, &mut cands, 0);
    if cands.is_empty() {
        return stmts;
    }
    replace_gotos_with_blocks(stmts, &cands, 0, changed, 0)
}

fn collect_goto_and_label_scopes(
    stmts: &[AstStmt],
    cur_scope: u32,
    stats: &mut ScopeStats,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Label(l) => {
                stats.label_scope.entry(l.clone()).or_insert(cur_scope);
            }
            AstStmtKind::Goto(l) => {
                *stats.counts.entry(l.clone()).or_insert(0) += 1;
                stats
                    .goto_scopes
                    .entry(l.clone())
                    .or_insert_with(new_fast_set)
                    .insert(cur_scope);
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                collect_goto_and_label_scopes(then_body, cur_scope, stats, depth + 1);
                if let Some(eb) = else_body {
                    collect_goto_and_label_scopes(eb, cur_scope, stats, depth + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. } => {
                let child = stats.next_scope;
                stats.next_scope = stats.next_scope.saturating_add(1);
                collect_goto_and_label_scopes(body, child, stats, depth + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                let child = stats.next_scope;
                stats.next_scope = stats.next_scope.saturating_add(1);
                for a in arms {
                    collect_goto_and_label_scopes(&a.body, child, stats, depth + 1);
                }
                if let Some(d) = default {
                    collect_goto_and_label_scopes(d, child, stats, depth + 1);
                }
            }
            AstStmtKind::Block(body) => {
                collect_goto_and_label_scopes(body, cur_scope, stats, depth + 1);
            }
            _ => {}
        }
    }
}

pub(crate) fn count_gotos(stmts: &[AstStmt], counts: &mut FastMap<String, usize>, depth: usize) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Goto(l) => *counts.entry(l.clone()).or_insert(0) += 1,
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                count_gotos(then_body, counts, depth + 1);
                if let Some(eb) = else_body {
                    count_gotos(eb, counts, depth + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => count_gotos(body, counts, depth + 1),
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    count_gotos(&a.body, counts, depth + 1);
                }
                if let Some(d) = default {
                    count_gotos(d, counts, depth + 1);
                }
            }
            _ => {}
        }
    }
}

fn collect_small_exit_blocks(
    stmts: &[AstStmt],
    stats: &ScopeStats,
    out: &mut BTreeMap<String, Vec<AstStmt>>,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for (i, s) in stmts.iter().enumerate() {
        if let AstStmtKind::Label(lbl) = &s.kind
            && let Some(&cnt) = stats.counts.get(lbl)
            && (1..=MAX_TAIL_DUP_SITES).contains(&cnt)
        {
            let same_scope = stats.label_scope.get(lbl).is_some_and(|ls| {
                stats
                    .goto_scopes
                    .get(lbl)
                    .is_some_and(|gs| gs.len() == 1 && gs.contains(ls))
            });
            let mut chunk = Vec::new();
            let mut ok = false;
            for nxt in stmts.iter().skip(i + 1).take(MAX_TAIL_DUP_STMTS) {
                if matches!(
                    nxt.kind,
                    AstStmtKind::Label(_) | AstStmtKind::VarDecl { .. }
                ) || stmt_has_any_label(nxt, 0)
                {
                    break;
                }
                if !same_scope && matches!(nxt.kind, AstStmtKind::Break | AstStmtKind::Continue) {
                    break;
                }
                chunk.push(nxt.clone());
                if matches!(nxt.kind, AstStmtKind::Return(_))
                    || (same_scope
                        && matches!(nxt.kind, AstStmtKind::Break | AstStmtKind::Continue))
                {
                    ok = true;
                    break;
                }
                if let AstStmtKind::Goto(ref g) = nxt.kind {
                    if g != lbl {
                        ok = true;
                    }
                    break;
                }
            }
            let tree_sz = crate::strip_goto_ext::stmt_tree_size_cap(&chunk, 40, 0);
            let has_call = chunk.iter().any(|st| match &st.kind {
                AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => !e.is_pure(),
                AstStmtKind::Assign { lhs, rhs } => !lhs.is_pure() || !rhs.is_pure(),
                _ => true,
            });
            let max_sites = if tree_sz > 10 || chunk.len() > 2 || has_call {
                2
            } else {
                MAX_TAIL_DUP_SITES
            };
            let ends_in_goto = matches!(chunk.last().map(|x| &x.kind), Some(AstStmtKind::Goto(_)));
            let no_fallthrough = i > 0 && stmts[i - 1].terminates();
            let goto_dup_ok =
                !ends_in_goto || (chunk.len() <= 2 && tree_sz <= 2) || (cnt == 1 && no_fallthrough);
            if ok
                && !chunk.is_empty()
                && goto_dup_ok
                && tree_sz <= 32
                && cnt <= max_sites
                && (same_scope || !slice_has_unscoped_bc(&chunk))
                && !slice_gotos(&chunk, lbl)
            {
                out.entry(lbl.clone()).or_insert(chunk);
            }
        }
        match &s.kind {
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                collect_small_exit_blocks(then_body, stats, out, depth + 1);
                if let Some(eb) = else_body {
                    collect_small_exit_blocks(eb, stats, out, depth + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => {
                collect_small_exit_blocks(body, stats, out, depth + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    collect_small_exit_blocks(&a.body, stats, out, depth + 1);
                }
                if let Some(d) = default {
                    collect_small_exit_blocks(d, stats, out, depth + 1);
                }
            }
            _ => {}
        }
    }
}

fn stmt_has_any_label(s: &AstStmt, depth: usize) -> bool {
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
            then_body.iter().any(|x| stmt_has_any_label(x, depth + 1))
                || else_body
                    .as_deref()
                    .is_some_and(|eb| eb.iter().any(|x| stmt_has_any_label(x, depth + 1)))
        }
        AstStmtKind::While { body, .. }
        | AstStmtKind::DoWhile { body, .. }
        | AstStmtKind::For { body, .. }
        | AstStmtKind::Block(body) => body.iter().any(|x| stmt_has_any_label(x, depth + 1)),
        AstStmtKind::Switch { arms, default, .. } => {
            arms.iter()
                .any(|a| a.body.iter().any(|x| stmt_has_any_label(x, depth + 1)))
                || default
                    .as_deref()
                    .is_some_and(|d| d.iter().any(|x| stmt_has_any_label(x, depth + 1)))
        }
        _ => false,
    }
}

pub(crate) fn slice_has_unscoped_bc(slice: &[AstStmt]) -> bool {
    crate::strip_goto_const::has_unscoped_break(slice, 0)
        || crate::strip_goto_const::has_unscoped_continue(slice, 0)
}

fn slice_gotos(slice: &[AstStmt], target: &str) -> bool {
    let mut set = BTreeSet::new();
    collect_goto_labels(slice, &mut set, 0);
    set.contains(target)
}

fn replace_gotos_with_blocks(
    stmts: Vec<AstStmt>,
    cands: &BTreeMap<String, Vec<AstStmt>>,
    _loop_depth: usize,
    changed: &mut bool,
    depth: usize,
) -> Vec<AstStmt> {
    if depth > MAX_AST_DEPTH {
        return stmts;
    }
    let mut out = Vec::with_capacity(stmts.len());
    for s in stmts {
        let addr = s.origin_addr;
        match s.kind {
            AstStmtKind::Goto(ref l) if cands.contains_key(l) => {
                *changed = true;
                out.extend(cands[l].iter().cloned());
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => out.push(AstStmt::new(
                AstStmtKind::If {
                    cond,
                    then_body: replace_gotos_with_blocks(
                        then_body,
                        cands,
                        _loop_depth,
                        changed,
                        depth + 1,
                    ),
                    else_body: else_body.map(|eb| {
                        replace_gotos_with_blocks(eb, cands, _loop_depth, changed, depth + 1)
                    }),
                },
                addr,
            )),
            AstStmtKind::While { cond, body } => out.push(AstStmt::new(
                AstStmtKind::While {
                    cond,
                    body: replace_gotos_with_blocks(
                        body,
                        cands,
                        _loop_depth + 1,
                        changed,
                        depth + 1,
                    ),
                },
                addr,
            )),
            AstStmtKind::DoWhile { body, cond } => out.push(AstStmt::new(
                AstStmtKind::DoWhile {
                    body: replace_gotos_with_blocks(
                        body,
                        cands,
                        _loop_depth + 1,
                        changed,
                        depth + 1,
                    ),
                    cond,
                },
                addr,
            )),
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => out.push(AstStmt::new(
                AstStmtKind::For {
                    init,
                    cond,
                    step,
                    body: replace_gotos_with_blocks(
                        body,
                        cands,
                        _loop_depth + 1,
                        changed,
                        depth + 1,
                    ),
                },
                addr,
            )),
            AstStmtKind::Switch {
                selector,
                mut arms,
                default,
            } => {
                for a in &mut arms {
                    let ab = core::mem::take(&mut a.body);
                    a.body =
                        replace_gotos_with_blocks(ab, cands, _loop_depth + 1, changed, depth + 1);
                }
                out.push(AstStmt::new(
                    AstStmtKind::Switch {
                        selector,
                        arms,
                        default: default.map(|d| {
                            replace_gotos_with_blocks(d, cands, _loop_depth + 1, changed, depth + 1)
                        }),
                    },
                    addr,
                ));
            }
            AstStmtKind::Block(inner) => out.push(AstStmt::new(
                AstStmtKind::Block(replace_gotos_with_blocks(
                    inner,
                    cands,
                    _loop_depth,
                    changed,
                    depth + 1,
                )),
                addr,
            )),
            other => out.push(AstStmt::new(other, addr)),
        }
    }
    out
}
