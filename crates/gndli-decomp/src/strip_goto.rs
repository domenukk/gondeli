//! Bounded AST-level `goto`-elimination pass (`strip_strict_goto`).
//!
//! Operates strictly on structured [`AstStmt`] trees (zero text post-processing) in a bounded
//! fixed-point loop:
//! 1. Drops fallthrough `goto L;` immediately preceding `L:`.
//! 2. Folds `if (c) { goto L; } <S...>; L:` into `if (!c) { <S...>; } L:` when `<S...>` has no
//!    externally targeted labels (including `if (c) goto L; return x; L:` -> `if (!c) return x;`).
//! 3. Folds `if (c) { <T...>; goto L; } <S...>; L:` into `if (c) { <T...>; } else { <S...>; } L:`.
//! 4. Converts backward `goto L;` targeting an enclosing loop's leading label into `continue;`,
//!    and `goto L_after;` targeting a label immediately following the enclosing loop into `break;`.
//! 5. Tail-duplicates small (`<= 6` statement) label-free, declaration-free terminating blocks
//!    (`return`/`break`/`continue`/`goto`) up to a bounded site cap.
//! 6. Prunes unreachable statements after unconditional transfers and strips unreferenced labels.

use std::collections::BTreeSet;

use gndli_core::{FastMap, FastSet, new_fast_map, new_fast_set};

use crate::ast::{AstExpr, AstStmt, AstStmtKind, MAX_AST_DEPTH};
use crate::ast_cleanup::{collect_goto_labels, negate_ast_expr, strip_unused_labels};
use crate::strip_goto_dup::{count_gotos, slice_has_unscoped_bc, tail_duplicate_small_exits};

/// Maximum fixed-point outer iterations.
const MAX_ROUNDS: usize = 16;

/// Run bounded `goto` elimination and unused-label pruning over `body`.
pub(crate) fn strip_strict_goto(mut body: Vec<AstStmt>) -> Vec<AstStmt> {
    if !crate::display_ptr_opt::ast_within_depth(&body) {
        return body;
    }
    let is_huge = crate::strip_goto_ext::stmt_tree_size_cap(&body, 4_001, 0) > 4_000;
    let max_rounds = if is_huge { 4 } else { MAX_ROUNDS };
    for _round in 0..max_rounds {
        if !crate::display_ptr_opt::ast_within_depth(&body) {
            return body;
        }
        let mut changed = false;
        body = flatten_and_prune_dead(body, &mut changed, 0);
        let mut fn_gotos = new_fast_map();
        count_gotos(&body, &mut fn_gotos, 0);
        if fn_gotos.is_empty() {
            let _c = crate::strip_goto_ext::cleanup_dedup_and_jump_in(&mut body, false);
            break;
        }
        if !is_huge && crate::strip_goto_loops::run_extra_goto_transforms(&mut body, &mut fn_gotos)
        {
            changed = true;
        }
        body = wrap_backward_goto_loops(body, &fn_gotos, false, &mut changed, 0);
        body = rewrite_loop_gotos(body, None, None, &mut changed, 0);
        let mut used = BTreeSet::new();
        collect_goto_labels(&body, &mut used, 0);
        body = fold_structured_gotos(body, &used, &mut changed, 0);
        if !is_huge {
            let before_g = count_total_gotos(&body);
            let mut cand = body.clone();
            if crate::strip_goto_ext::hoist_nested_labels_ctx(&mut cand, false) {
                let mut cu = BTreeSet::new();
                collect_goto_labels(&cand, &mut cu, 0);
                let mut dummy = false;
                cand = fold_structured_gotos(cand, &cu, &mut dummy, 0);
                if count_total_gotos(&cand) <= before_g {
                    body = cand;
                    changed = true;
                }
            }
        }
        if crate::strip_goto_ext::cleanup_dedup_and_jump_in(&mut body, false) {
            changed = true;
        }
        body = tail_duplicate_small_exits(body, &mut changed);
        if !crate::display_ptr_opt::ast_within_depth(&body) {
            return body;
        }
        let mut used2 = BTreeSet::new();
        collect_goto_labels(&body, &mut used2, 0);
        let stripped = strip_unused_labels(body, &used2, 0);
        body = stripped;
        if !changed {
            break;
        }
    }
    if !crate::display_ptr_opt::ast_within_depth(&body) {
        return body;
    }
    let mut final_used = BTreeSet::new();
    collect_goto_labels(&body, &mut final_used, 0);
    strip_unused_labels(body, &final_used, 0)
}

fn count_total_gotos(stmts: &[AstStmt]) -> usize {
    let mut m = new_fast_map();
    count_gotos(stmts, &mut m, 0);
    m.values().sum()
}

fn flatten_and_prune_dead(stmts: Vec<AstStmt>, changed: &mut bool, depth: usize) -> Vec<AstStmt> {
    if depth > MAX_AST_DEPTH {
        return stmts;
    }
    let mut flat = Vec::with_capacity(stmts.len());
    for s in stmts {
        match s.kind {
            AstStmtKind::Block(inner) => {
                let cleaned = flatten_and_prune_dead(inner, changed, depth + 1);
                if crate::strip_goto_const::has_top_vardecl(&cleaned) {
                    flat.push(AstStmt::new(AstStmtKind::Block(cleaned), s.origin_addr));
                } else {
                    *changed = true;
                    flat.extend(cleaned);
                }
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                flat.push(AstStmt::new(
                    AstStmtKind::If {
                        cond,
                        then_body: flatten_and_prune_dead(then_body, changed, depth + 1),
                        else_body: else_body
                            .map(|eb| flatten_and_prune_dead(eb, changed, depth + 1)),
                    },
                    s.origin_addr,
                ));
            }
            AstStmtKind::While { cond, body } => {
                flat.push(AstStmt::new(
                    AstStmtKind::While {
                        cond,
                        body: flatten_and_prune_dead(body, changed, depth + 1),
                    },
                    s.origin_addr,
                ));
            }
            AstStmtKind::DoWhile { body, cond } => {
                flat.push(AstStmt::new(
                    AstStmtKind::DoWhile {
                        body: flatten_and_prune_dead(body, changed, depth + 1),
                        cond,
                    },
                    s.origin_addr,
                ));
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                flat.push(AstStmt::new(
                    AstStmtKind::For {
                        init,
                        cond,
                        step,
                        body: flatten_and_prune_dead(body, changed, depth + 1),
                    },
                    s.origin_addr,
                ));
            }
            AstStmtKind::Switch {
                selector,
                mut arms,
                default,
            } => {
                for arm in &mut arms {
                    let ab = core::mem::take(&mut arm.body);
                    arm.body = flatten_and_prune_dead(ab, changed, depth + 1);
                }
                flat.push(AstStmt::new(
                    AstStmtKind::Switch {
                        selector,
                        arms,
                        default: default.map(|d| flatten_and_prune_dead(d, changed, depth + 1)),
                    },
                    s.origin_addr,
                ));
            }
            other => flat.push(AstStmt::new(other, s.origin_addr)),
        }
    }

    // Drop unreachable statements after unconditional transfers until the next label, and drop
    // redundant `goto L;` immediately before `L:`.
    let mut out: Vec<AstStmt> = Vec::with_capacity(flat.len());
    let mut dead = false;
    for i in 0..flat.len() {
        let s = flat[i].clone();
        if let AstStmtKind::Label(_) = &s.kind {
            dead = false;
            out.push(s);
            continue;
        }
        if dead {
            if crate::strip_goto_const::has_any_label(core::slice::from_ref(&s)) {
                // Never drop an unreachable compound statement that defines a nested `Label`
                // (e.g. `if (c) { P; lbl: S }` after an unconditional `goto`). When it is a
                // single-branch `If` with a label-free prefix `P`, hoist `lbl: S` directly.
                if let AstStmtKind::If {
                    cond,
                    mut then_body,
                    else_body: None,
                } = s.kind
                {
                    if let Some(lp) = then_body
                        .iter()
                        .position(|x| matches!(x.kind, AstStmtKind::Label(_)))
                        && !crate::strip_goto_const::has_any_label(&then_body[..lp])
                        && !crate::strip_goto_const::declares_var_used_in(
                            &then_body[..lp],
                            &then_body[lp..],
                        )
                        && !then_body[lp..]
                            .iter()
                            .any(|x| matches!(x.kind, AstStmtKind::VarDecl { .. }))
                    {
                        let tail = then_body.split_off(lp);
                        dead = tail.last().is_some_and(AstStmt::terminates);
                        out.extend(tail);
                        *changed = true;
                        continue;
                    }
                    if !matches!(cond.kind, crate::ast::AstExprKind::BoolLit(false)) {
                        *changed = true;
                    }
                    dead = false;
                    out.push(AstStmt::new(
                        AstStmtKind::If {
                            cond: AstExpr::bool_lit(false, s.origin_addr),
                            then_body,
                            else_body: None,
                        },
                        s.origin_addr,
                    ));
                    continue;
                }
                dead = false;
                out.push(s);
                continue;
            }
            if let AstStmtKind::VarDecl { var, init } = s.kind
                && crate::strip_goto_const::has_any_label(&flat[i + 1..])
            {
                if init.is_some() {
                    *changed = true;
                }
                out.push(AstStmt::new(
                    AstStmtKind::VarDecl { var, init: None },
                    s.origin_addr,
                ));
                continue;
            }
            *changed = true;
            continue;
        }
        if let AstStmtKind::Goto(ref lbl) = s.kind
            && let Some(AstStmt {
                kind: AstStmtKind::Label(next_lbl),
                ..
            }) = flat.get(i + 1)
            && lbl == next_lbl
        {
            *changed = true;
            continue;
        }
        if matches!(
            s.kind,
            AstStmtKind::Return(_)
                | AstStmtKind::Break
                | AstStmtKind::Continue
                | AstStmtKind::Goto(_)
        ) {
            dead = true;
        }
        out.push(s);
    }
    out
}

fn rewrite_loop_gotos(
    stmts: Vec<AstStmt>,
    cont_lbl: Option<&str>,
    break_lbl: Option<&str>,
    changed: &mut bool,
    depth: usize,
) -> Vec<AstStmt> {
    if depth > MAX_AST_DEPTH {
        return stmts;
    }
    let len = stmts.len();
    let mut out = Vec::with_capacity(len);
    for (i, s) in stmts.iter().enumerate() {
        let next_lbl = match stmts.get(i + 1).map(|n| &n.kind) {
            Some(AstStmtKind::Label(l)) => Some(l.as_str()),
            _ => None,
        };
        let addr = s.origin_addr;
        let kind = match &s.kind {
            AstStmtKind::Goto(lbl) => {
                if cont_lbl == Some(lbl.as_str()) {
                    *changed = true;
                    AstStmtKind::Continue
                } else if break_lbl == Some(lbl.as_str()) {
                    *changed = true;
                    AstStmtKind::Break
                } else {
                    AstStmtKind::Goto(lbl.clone())
                }
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => AstStmtKind::If {
                cond: cond.clone(),
                then_body: rewrite_loop_gotos(
                    then_body.clone(),
                    cont_lbl,
                    break_lbl,
                    changed,
                    depth + 1,
                ),
                else_body: else_body.as_ref().map(|eb| {
                    rewrite_loop_gotos(eb.clone(), cont_lbl, break_lbl, changed, depth + 1)
                }),
            },
            AstStmtKind::While { cond, body } => {
                let is_inf = matches!(cond.kind, crate::ast::AstExprKind::BoolLit(true));
                let inner_cont = if is_inf {
                    match body.first().map(|f| &f.kind) {
                        Some(AstStmtKind::Label(l)) => Some(l.as_str()),
                        _ => None,
                    }
                } else {
                    None
                };
                AstStmtKind::While {
                    cond: cond.clone(),
                    body: rewrite_loop_gotos(
                        body.clone(),
                        inner_cont,
                        next_lbl,
                        changed,
                        depth + 1,
                    ),
                }
            }
            AstStmtKind::DoWhile { body, cond } => AstStmtKind::DoWhile {
                body: rewrite_loop_gotos(body.clone(), None, next_lbl, changed, depth + 1),
                cond: cond.clone(),
            },
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => AstStmtKind::For {
                init: init.clone(),
                cond: cond.clone(),
                step: step.clone(),
                body: rewrite_loop_gotos(body.clone(), None, next_lbl, changed, depth + 1),
            },
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                // Inside a `switch`, `break` exits the switch (not the outer loop), so clear
                // `break_lbl` unless it is the label immediately after the switch itself.
                let new_arms = arms
                    .iter()
                    .map(|a| crate::ast::AstSwitchArm {
                        values: a.values.clone(),
                        body: rewrite_loop_gotos(
                            a.body.clone(),
                            cont_lbl,
                            next_lbl,
                            changed,
                            depth + 1,
                        ),
                        falls_through: a.falls_through,
                    })
                    .collect();
                AstStmtKind::Switch {
                    selector: selector.clone(),
                    arms: new_arms,
                    default: default.as_ref().map(|d| {
                        rewrite_loop_gotos(d.clone(), cont_lbl, next_lbl, changed, depth + 1)
                    }),
                }
            }
            AstStmtKind::Block(inner) => AstStmtKind::Block(rewrite_loop_gotos(
                inner.clone(),
                cont_lbl,
                break_lbl,
                changed,
                depth + 1,
            )),
            other => other.clone(),
        };
        out.push(AstStmt::new(kind, addr));
    }
    out
}

fn fold_structured_gotos(
    stmts: Vec<AstStmt>,
    used: &BTreeSet<String>,
    changed: &mut bool,
    depth: usize,
) -> Vec<AstStmt> {
    if depth > MAX_AST_DEPTH {
        return stmts;
    }
    let mut rec: Vec<AstStmt> = Vec::with_capacity(stmts.len());
    for s in stmts {
        let addr = s.origin_addr;
        let kind = match s.kind {
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => AstStmtKind::If {
                cond,
                then_body: fold_structured_gotos(then_body, used, changed, depth + 1),
                else_body: else_body.map(|eb| fold_structured_gotos(eb, used, changed, depth + 1)),
            },
            AstStmtKind::While { cond, body } => AstStmtKind::While {
                cond,
                body: fold_structured_gotos(body, used, changed, depth + 1),
            },
            AstStmtKind::DoWhile { body, cond } => AstStmtKind::DoWhile {
                body: fold_structured_gotos(body, used, changed, depth + 1),
                cond,
            },
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => AstStmtKind::For {
                init,
                cond,
                step,
                body: fold_structured_gotos(body, used, changed, depth + 1),
            },
            AstStmtKind::Switch {
                selector,
                mut arms,
                default,
            } => {
                for a in &mut arms {
                    let ab = core::mem::take(&mut a.body);
                    a.body = fold_structured_gotos(ab, used, changed, depth + 1);
                }
                AstStmtKind::Switch {
                    selector,
                    arms,
                    default: default.map(|d| fold_structured_gotos(d, used, changed, depth + 1)),
                }
            }
            AstStmtKind::Block(inner) => {
                AstStmtKind::Block(fold_structured_gotos(inner, used, changed, depth + 1))
            }
            other => other,
        };
        rec.push(AstStmt::new(kind, addr));
    }

    let mut out: Vec<AstStmt> = Vec::with_capacity(rec.len());
    let mut i = 0usize;
    while i < rec.len() {
        let addr = rec[i].origin_addr;
        // Pattern A: `if (c) { goto L; } <S...>; L:` -> `if (!c) { <S...>; } L:`.
        if let AstStmtKind::If {
            ref cond,
            ref then_body,
            else_body: None,
        } = rec[i].kind
            && then_body.len() == 1
            && let AstStmtKind::Goto(ref target) = then_body[0].kind
            && let Some(lbl_pos) = find_top_label(&rec[i + 1..], target)
            && lbl_pos > 0
            && !slice_has_used_label(&rec[i + 1..i + 1 + lbl_pos], used)
            && !slice_declares_var_used_after(&rec[i + 1..i + 1 + lbl_pos], &rec[i + 1 + lbl_pos..])
        {
            let skipped = rec[i + 1..i + 1 + lbl_pos].to_vec();
            out.push(AstStmt::new(
                AstStmtKind::If {
                    cond: negate_ast_expr(cond.clone()),
                    then_body: skipped,
                    else_body: None,
                },
                addr,
            ));
            *changed = true;
            i += 1 + lbl_pos;
            continue;
        }
        // Pattern A2: `if (c) { goto L; } else { <E...>; } <S...>; L:` -> `if (!c) { <E...>; <S...>; } L:`.
        if let AstStmtKind::If {
            ref cond,
            ref then_body,
            else_body: Some(ref eb),
        } = rec[i].kind
            && then_body.len() == 1
            && let AstStmtKind::Goto(ref target) = then_body[0].kind
            && !eb.last().is_some_and(AstStmt::terminates)
            && let Some(lbl_pos) = find_top_label(&rec[i + 1..], target)
            && lbl_pos > 0
            && !slice_has_used_label(&rec[i + 1..i + 1 + lbl_pos], used)
            && !slice_declares_var_used_after(&rec[i + 1..i + 1 + lbl_pos], &rec[i + 1 + lbl_pos..])
        {
            let mut merged = eb.clone();
            merged.extend_from_slice(&rec[i + 1..i + 1 + lbl_pos]);
            out.push(AstStmt::new(
                AstStmtKind::If {
                    cond: negate_ast_expr(cond.clone()),
                    then_body: merged,
                    else_body: None,
                },
                addr,
            ));
            *changed = true;
            i += 1 + lbl_pos;
            continue;
        }
        // Pattern B: `if (c) { <T...>; goto L; } <S...>; L:` -> `if (c) { <T...>; } else { <S...>; } L:`.
        if let AstStmtKind::If {
            ref cond,
            ref then_body,
            else_body: None,
        } = rec[i].kind
            && let Some(AstStmt {
                kind: AstStmtKind::Goto(target),
                ..
            }) = then_body.last()
            && let Some(lbl_pos) = find_top_label(&rec[i + 1..], target)
            && lbl_pos > 0
            && !slice_has_used_label(&rec[i + 1..i + 1 + lbl_pos], used)
            && !slice_declares_var_used_after(&rec[i + 1..i + 1 + lbl_pos], &rec[i + 1 + lbl_pos..])
        {
            let mut new_then = then_body.clone();
            new_then.pop();
            let skipped = rec[i + 1..i + 1 + lbl_pos].to_vec();
            out.push(AstStmt::new(
                AstStmtKind::If {
                    cond: cond.clone(),
                    then_body: new_then,
                    else_body: Some(skipped),
                },
                addr,
            ));
            *changed = true;
            i += 1 + lbl_pos;
            continue;
        }
        out.push(rec[i].clone());
        i += 1;
    }
    out
}

fn find_top_label(slice: &[AstStmt], target: &str) -> Option<usize> {
    slice
        .iter()
        .position(|s| matches!(&s.kind, AstStmtKind::Label(l) if l == target))
}

fn slice_has_used_label(slice: &[AstStmt], used: &BTreeSet<String>) -> bool {
    slice.iter().any(|s| stmt_has_used_label(s, used, 0))
}

fn stmt_has_used_label(s: &AstStmt, used: &BTreeSet<String>, depth: usize) -> bool {
    if depth > MAX_AST_DEPTH {
        return true;
    }
    match &s.kind {
        AstStmtKind::Label(l) => used.contains(l),
        AstStmtKind::If {
            then_body,
            else_body,
            ..
        } => {
            then_body
                .iter()
                .any(|x| stmt_has_used_label(x, used, depth + 1))
                || else_body
                    .as_deref()
                    .is_some_and(|eb| eb.iter().any(|x| stmt_has_used_label(x, used, depth + 1)))
        }
        AstStmtKind::While { body, .. }
        | AstStmtKind::DoWhile { body, .. }
        | AstStmtKind::For { body, .. }
        | AstStmtKind::Block(body) => body.iter().any(|x| stmt_has_used_label(x, used, depth + 1)),
        AstStmtKind::Switch { arms, default, .. } => {
            arms.iter().any(|a| {
                a.body
                    .iter()
                    .any(|x| stmt_has_used_label(x, used, depth + 1))
            }) || default
                .as_deref()
                .is_some_and(|d| d.iter().any(|x| stmt_has_used_label(x, used, depth + 1)))
        }
        _ => false,
    }
}

fn slice_declares_var_used_after(slice: &[AstStmt], after: &[AstStmt]) -> bool {
    let mut decls = new_fast_set();
    for s in slice {
        if let AstStmtKind::VarDecl { var, .. } = &s.kind {
            decls.insert(var.name.clone());
        }
    }
    if decls.is_empty() {
        return false;
    }
    let mut used = BTreeSet::new();
    crate::ast_cleanup::collect_used_vars_stmts(after, &mut used, 0);
    decls.iter().any(|d| used.contains(d))
}

/// Wrap `L: <S...>;` into `L: while (true) { L: <S...>; [break;] }` whenever `L` is targeted
/// exclusively by backward `goto L;` statements inside `<S...>`, `<S...>` contains no unscoped
/// `break`/`continue` (which would change binding under a new loop), and no label inside `<S...>`
/// is targeted from outside `<S...>`. Subsequent `rewrite_loop_gotos` then turns every `goto L;`
/// inside into `continue;` and strips `L:`.
fn wrap_backward_goto_loops(
    stmts: Vec<AstStmt>,
    fn_gotos: &FastMap<String, usize>,
    is_loop_body: bool,
    changed: &mut bool,
    depth: usize,
) -> Vec<AstStmt> {
    if depth > MAX_AST_DEPTH {
        return stmts;
    }
    let mut rec = Vec::with_capacity(stmts.len());
    for s in stmts {
        let addr = s.origin_addr;
        let kind = match s.kind {
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => AstStmtKind::If {
                cond,
                then_body: wrap_backward_goto_loops(then_body, fn_gotos, false, changed, depth + 1),
                else_body: else_body
                    .map(|eb| wrap_backward_goto_loops(eb, fn_gotos, false, changed, depth + 1)),
            },
            AstStmtKind::While { cond, body } => AstStmtKind::While {
                cond,
                body: wrap_backward_goto_loops(body, fn_gotos, true, changed, depth + 1),
            },
            AstStmtKind::DoWhile { body, cond } => AstStmtKind::DoWhile {
                body: wrap_backward_goto_loops(body, fn_gotos, true, changed, depth + 1),
                cond,
            },
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => AstStmtKind::For {
                init,
                cond,
                step,
                body: wrap_backward_goto_loops(body, fn_gotos, true, changed, depth + 1),
            },
            AstStmtKind::Switch {
                selector,
                mut arms,
                default,
            } => {
                for a in &mut arms {
                    let ab = core::mem::take(&mut a.body);
                    a.body = wrap_backward_goto_loops(ab, fn_gotos, false, changed, depth + 1);
                }
                AstStmtKind::Switch {
                    selector,
                    arms,
                    default: default
                        .map(|d| wrap_backward_goto_loops(d, fn_gotos, false, changed, depth + 1)),
                }
            }
            AstStmtKind::Block(inner) => AstStmtKind::Block(wrap_backward_goto_loops(
                inner,
                fn_gotos,
                false,
                changed,
                depth + 1,
            )),
            other => other,
        };
        rec.push(AstStmt::new(kind, addr));
    }

    let mut out = Vec::with_capacity(rec.len());
    let mut i = 0usize;
    while i < rec.len() {
        if let AstStmtKind::Label(ref lbl) = rec[i].kind
            && let Some(&tot) = fn_gotos.get(lbl)
            && tot > 0
            && i + 1 < rec.len()
        {
            // Find the last statement index in `i+1..` containing a `goto lbl`.
            let mut last_idx = None;
            let mut inside_cnt = 0usize;
            for (k, st) in rec.iter().enumerate().skip(i + 1) {
                let c = count_goto_single(st, lbl, 0);
                if c > 0 {
                    inside_cnt += c;
                    last_idx = Some(k);
                }
            }
            if inside_cnt == tot
                && let Some(end_k) = last_idx
            {
                let span = &rec[i + 1..=end_k];
                let inner_labels = collect_defined_labels(span);
                let mut inside_gotos = new_fast_map();
                count_gotos(span, &mut inside_gotos, 0);
                let has_side_entry = inner_labels.iter().any(|l| {
                    fn_gotos.get(l).copied().unwrap_or(0)
                        != inside_gotos.get(l).copied().unwrap_or(0)
                });
                let at_outer_loop_tail = is_loop_body
                    && end_k + 1 == rec.len()
                    && !crate::strip_goto_const::has_unscoped_break(span, 0)
                    && !crate::strip_goto_const::has_switch_with_unscoped_continue(span, 0);
                let bc_ok = !slice_has_unscoped_bc(span) || at_outer_loop_tail;
                if !has_side_entry
                    && bc_ok
                    && !slice_declares_var_used_after(span, &rec[end_k + 1..])
                {
                    let addr = rec[i].origin_addr;
                    let mut span_vec = span.to_vec();
                    if at_outer_loop_tail {
                        // Breaking out of the new trailing inner loop falls straight off the end
                        // of the enclosing loop body, matching the original outer `continue;`.
                        crate::strip_goto_const::rewrite_unscoped_continue_to_break(
                            &mut span_vec,
                            0,
                        );
                    }
                    let mut loop_body = Vec::with_capacity(span_vec.len() + 2);
                    loop_body.push(AstStmt::new(AstStmtKind::Label(lbl.clone()), addr));
                    loop_body.extend(span_vec);
                    if !span.last().is_some_and(AstStmt::terminates) {
                        loop_body.push(AstStmt::new(AstStmtKind::Break, addr));
                    }
                    out.push(AstStmt::new(
                        AstStmtKind::While {
                            cond: AstExpr::bool_lit(true, addr),
                            body: loop_body,
                        },
                        addr,
                    ));
                    *changed = true;
                    i = end_k + 1;
                    continue;
                }
            }
        }
        out.push(rec[i].clone());
        i += 1;
    }
    out
}

fn count_goto_single(s: &AstStmt, target: &str, depth: usize) -> usize {
    if depth > MAX_AST_DEPTH {
        return 0;
    }
    match &s.kind {
        AstStmtKind::Goto(l) => usize::from(l == target),
        AstStmtKind::If {
            then_body,
            else_body,
            ..
        } => {
            then_body
                .iter()
                .map(|x| count_goto_single(x, target, depth + 1))
                .sum::<usize>()
                + else_body.as_deref().map_or(0, |eb| {
                    eb.iter()
                        .map(|x| count_goto_single(x, target, depth + 1))
                        .sum()
                })
        }
        AstStmtKind::While { body, .. }
        | AstStmtKind::DoWhile { body, .. }
        | AstStmtKind::For { body, .. }
        | AstStmtKind::Block(body) => body
            .iter()
            .map(|x| count_goto_single(x, target, depth + 1))
            .sum(),
        AstStmtKind::Switch { arms, default, .. } => {
            arms.iter()
                .flat_map(|a| a.body.iter())
                .map(|x| count_goto_single(x, target, depth + 1))
                .sum::<usize>()
                + default.as_deref().map_or(0, |d| {
                    d.iter()
                        .map(|x| count_goto_single(x, target, depth + 1))
                        .sum()
                })
        }
        _ => 0,
    }
}

fn collect_defined_labels(stmts: &[AstStmt]) -> FastSet<String> {
    let mut out = new_fast_set();
    let mut stack: Vec<&AstStmt> = stmts.iter().collect();
    while let Some(s) = stack.pop() {
        match &s.kind {
            AstStmtKind::Label(l) => {
                out.insert(l.clone());
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                stack.extend(then_body.iter());
                if let Some(eb) = else_body {
                    stack.extend(eb.iter());
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => stack.extend(body.iter()),
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    stack.extend(a.body.iter());
                }
                if let Some(d) = default {
                    stack.extend(d.iter());
                }
            }
            _ => {}
        }
    }
    out
}
