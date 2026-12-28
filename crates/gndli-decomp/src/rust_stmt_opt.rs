// SPDX-License-Identifier: MIT OR Apache-2.0
//! Readable-mode (`!exact_wrapping`) statement cleanup for lowered [`RsStmt`] trees.
//!
//! Eliminates structural noise left behind by Tier-B/Tier-C goto elimination without changing
//! control-flow semantics:
//! - Truncates unreachable statements immediately after unconditional terminators.
//! - Drops empty `else` blocks, flips `if cond {} else { E }` to `if !cond { E }`, and flips
//!   negated `if !c { A } else { B }` / `if a != b { A } else { B }` when not an `else if` chain.
//! - Flattens `if cond { ... term } else { E }`, `if cond { A } else { short_term }`, and
//!   `if cond { A } term;` into flat early-exit guards when scoping permits.
//! - Factors identical trailing statement sequences across `if`/`else` and terminating `if` + tail.
//! - Strips trailing redundant `break 'lbl;` / `continue 'lbl;`, collapses exit-equivalent nested
//!   labeled blocks (`'a: { ... 'b: { B } }`, `'b: { 'l: loop { B } }`, `'b: { B } break 't;`),
//!   unwraps unused labeled blocks/single-pass loops, and unlabels loops that need no label.
//! - Converts `if c { do { B } while c }` and `loop { if !c { break; } B }` to `while c { B }`,
//!   and `let mut i = s; while i < e { B; i += 1; }` to `for i in s..e { B }` when sound.
//! - Sinks hoisted locals into disjoint nested blocks and renames synthetic `'sm_*`/`'wloop_*`
//!   labels to clean Rust names.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstType, AstUnaryOp};
use crate::ast_cleanup::negate_ast_expr;
use crate::ast_struct_opt::expr_struct_eq;
use crate::rust_goto_lower::RsStmt;
use crate::rust_sm_util::{
    has_unlabeled_bc_under_lblock, has_unlabeled_cont, rs_stmt_count, rs_stmt_eq,
};

const MAX_RS_OPT_DEPTH: usize = 48;
const MAX_CLEANUP_PASSES: usize = 6;
const MAX_SHORT_TERM_STMTS: usize = 4;
const MIN_FLIP_THEN_STMTS: usize = 4;
const MIN_GUARD_FLIP_TERM: usize = 2;
const MIN_GUARD_FLIP_FALL: usize = 3;
const MIN_COMMON_TAIL_STMTS: usize = 3;
const MIN_IF_ELSE_TAIL_STMTS: usize = 2;
const COUNT_CAP: usize = 64;

/// Clean up a lowered readable-mode Rust statement slice in place (bounded fixpoint).
pub(crate) fn cleanup_readable_rs_stmts(stmts: &mut Vec<RsStmt>) {
    if !rs_within_depth(stmts, 0) {
        return;
    }
    let addr_taken = crate::print_rs_bounds::collect_rs_addr_taken(stmts);
    for _ in 0..MAX_CLEANUP_PASSES {
        let mut changed = false;
        cleanup_seq(stmts, &addr_taken, None, &mut changed, 0);
        if !changed {
            break;
        }
    }
}

pub(crate) fn rs_within_depth(stmts: &[RsStmt], d: usize) -> bool {
    if d >= MAX_RS_OPT_DEPTH {
        return false;
    }
    for s in stmts {
        let ok = match s {
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                rs_within_depth(then_body, d + 1)
                    && else_body
                        .as_deref()
                        .is_none_or(|eb| rs_within_depth(eb, d + 1))
            }
            RsStmt::ForRange { body, .. }
            | RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::Block(body)
            | RsStmt::LabeledBlock { body, .. }
            | RsStmt::LabeledLoop { body, .. } => rs_within_depth(body, d + 1),
            RsStmt::Switch { arms, default, .. } => {
                arms.iter().all(|(_, b)| rs_within_depth(b, d + 1))
                    && default
                        .as_deref()
                        .is_none_or(|df| rs_within_depth(df, d + 1))
            }
            RsStmt::StateMachine { arms } => arms.iter().all(|(_, b)| rs_within_depth(b, d + 1)),
            _ => true,
        };
        if !ok {
            return false;
        }
    }
    true
}

fn has_float_ordered_cmp(expr: &AstExpr, d: usize) -> bool {
    if d > MAX_RS_OPT_DEPTH {
        return true;
    }
    match &expr.kind {
        AstExprKind::Binary {
            op: AstBinaryOp::Lt | AstBinaryOp::Le | AstBinaryOp::Gt | AstBinaryOp::Ge,
            lhs,
            rhs,
        } => matches!(lhs.ty, AstType::Float { .. }) || matches!(rhs.ty, AstType::Float { .. }),
        AstExprKind::Binary {
            op: AstBinaryOp::LogAnd | AstBinaryOp::LogOr,
            lhs,
            rhs,
        } => has_float_ordered_cmp(lhs, d + 1) || has_float_ordered_cmp(rhs, d + 1),
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            arg,
        } => has_float_ordered_cmp(arg, d + 1),
        _ => false,
    }
}

/// Negate a condition expression while preserving IEEE-754 `NaN` semantics for ordered float
/// comparisons (including those nested inside `&&`/`||`).
pub(crate) fn negate_non_float_cmp(expr: AstExpr) -> AstExpr {
    if has_float_ordered_cmp(&expr, 0) {
        let origin = expr.origin_addr;
        return AstExpr::new(
            AstExprKind::Unary {
                op: AstUnaryOp::LogNot,
                arg: Box::new(expr),
            },
            AstType::Bool,
            origin,
        );
    }
    negate_ast_expr(expr)
}

fn is_direct_term(s: &RsStmt) -> bool {
    matches!(
        s,
        RsStmt::Return(_)
            | RsStmt::Break(_)
            | RsStmt::Continue(_)
            | RsStmt::BreakStateMachine
            | RsStmt::SetStateContinue(_)
    )
}

fn is_cheap_term(s: &RsStmt) -> bool {
    match s {
        RsStmt::Break(_) | RsStmt::Continue(_) | RsStmt::Return(None) => true,
        RsStmt::Return(Some(e)) => matches!(
            e.kind,
            AstExprKind::IntLit(_)
                | AstExprKind::BoolLit(_)
                | AstExprKind::FloatLit { .. }
                | AstExprKind::Var(_)
        ),
        _ => false,
    }
}

pub(crate) fn all_paths_term(stmts: &[RsStmt], d: usize) -> bool {
    if d > MAX_RS_OPT_DEPTH {
        return false;
    }
    match stmts.last() {
        Some(s) if is_direct_term(s) => true,
        Some(RsStmt::If {
            then_body,
            else_body: Some(eb),
            ..
        }) => all_paths_term(then_body, d + 1) && all_paths_term(eb, d + 1),
        Some(RsStmt::Block(b)) => all_paths_term(b, d + 1),
        Some(RsStmt::LabeledBlock { label, body }) => {
            all_paths_term(body, d + 1) && !has_break_to(body, label, d + 1)
        }
        Some(RsStmt::While { cond, body })
            if matches!(cond.kind, AstExprKind::BoolLit(true))
                && !has_unlabeled_break(body, d + 1) =>
        {
            true
        }
        _ => false,
    }
}

fn has_unlabeled_break(stmts: &[RsStmt], d: usize) -> bool {
    if d > MAX_RS_OPT_DEPTH {
        return true;
    }
    stmts.iter().any(|s| match s {
        RsStmt::Break(None) => true,
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => {
            has_unlabeled_break(then_body, d + 1)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| has_unlabeled_break(eb, d + 1))
        }
        RsStmt::Block(b) | RsStmt::LabeledBlock { body: b, .. } => has_unlabeled_break(b, d + 1),
        RsStmt::Switch { arms, default, .. } => {
            arms.iter().any(|(_, b)| has_unlabeled_break(b, d + 1))
                || default
                    .as_deref()
                    .is_some_and(|df| has_unlabeled_break(df, d + 1))
        }
        _ => false,
    })
}

fn has_break_to(stmts: &[RsStmt], target: &str, d: usize) -> bool {
    if d > MAX_RS_OPT_DEPTH {
        return true;
    }
    stmts.iter().any(|s| match s {
        RsStmt::Break(Some(l)) => l == target,
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => {
            has_break_to(then_body, target, d + 1)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| has_break_to(eb, target, d + 1))
        }
        RsStmt::LabeledBlock { label, body } | RsStmt::LabeledLoop { label, body } => {
            label != target && has_break_to(body, target, d + 1)
        }
        RsStmt::ForRange { body, .. }
        | RsStmt::While { body, .. }
        | RsStmt::DoWhile { body, .. }
        | RsStmt::Block(body) => has_break_to(body, target, d + 1),
        RsStmt::Switch { arms, default, .. } => {
            arms.iter().any(|(_, b)| has_break_to(b, target, d + 1))
                || default
                    .as_deref()
                    .is_some_and(|df| has_break_to(df, target, d + 1))
        }
        RsStmt::StateMachine { arms } => arms.iter().any(|(_, b)| has_break_to(b, target, d + 1)),
        _ => false,
    })
}

fn defines_label(stmts: &[RsStmt], target: &str, d: usize) -> bool {
    if d > MAX_RS_OPT_DEPTH {
        return true;
    }
    stmts.iter().any(|s| match s {
        RsStmt::LabeledBlock { label, body } | RsStmt::LabeledLoop { label, body } => {
            label == target || defines_label(body, target, d + 1)
        }
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => {
            defines_label(then_body, target, d + 1)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| defines_label(eb, target, d + 1))
        }
        RsStmt::ForRange { body, .. }
        | RsStmt::While { body, .. }
        | RsStmt::DoWhile { body, .. }
        | RsStmt::Block(body) => defines_label(body, target, d + 1),
        RsStmt::Switch { arms, default, .. } => {
            arms.iter().any(|(_, b)| defines_label(b, target, d + 1))
                || default
                    .as_deref()
                    .is_some_and(|df| defines_label(df, target, d + 1))
        }
        RsStmt::StateMachine { arms } => arms.iter().any(|(_, b)| defines_label(b, target, d + 1)),
        _ => false,
    })
}

fn rewrite_break_to_stmt(stmts: &mut [RsStmt], from: &str, repl: &RsStmt, d: usize) {
    if d > MAX_RS_OPT_DEPTH {
        return;
    }
    for s in stmts.iter_mut() {
        match s {
            RsStmt::Break(Some(l)) if l == from => *s = repl.clone(),
            RsStmt::LabeledBlock { label, body } | RsStmt::LabeledLoop { label, body } => {
                if label != from {
                    rewrite_break_to_stmt(body, from, repl, d + 1);
                }
            }
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                rewrite_break_to_stmt(then_body, from, repl, d + 1);
                if let Some(eb) = else_body {
                    rewrite_break_to_stmt(eb, from, repl, d + 1);
                }
            }
            RsStmt::ForRange { body, .. }
            | RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::Block(body) => rewrite_break_to_stmt(body, from, repl, d + 1),
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms.iter_mut() {
                    rewrite_break_to_stmt(b, from, repl, d + 1);
                }
                if let Some(df) = default {
                    rewrite_break_to_stmt(df, from, repl, d + 1);
                }
            }
            RsStmt::StateMachine { arms } => {
                for (_, b) in arms.iter_mut() {
                    rewrite_break_to_stmt(b, from, repl, d + 1);
                }
            }
            _ => {}
        }
    }
}

fn has_loop_ctrl(stmts: &[RsStmt], label: &str, in_inner_loop: bool, d: usize) -> bool {
    if d > MAX_RS_OPT_DEPTH {
        return true;
    }
    stmts.iter().any(|s| match s {
        RsStmt::Break(None) | RsStmt::Continue(None) => !in_inner_loop,
        RsStmt::Break(Some(l)) | RsStmt::Continue(Some(l)) => l == label,
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => {
            has_loop_ctrl(then_body, label, in_inner_loop, d + 1)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| has_loop_ctrl(eb, label, in_inner_loop, d + 1))
        }
        RsStmt::Block(b) => has_loop_ctrl(b, label, in_inner_loop, d + 1),
        RsStmt::LabeledBlock { label: bl, body } => {
            if bl == label {
                // In Rust a labeled block shadows `break 'l`, NOT unlabeled `break`/`continue`
                // or `continue 'l`; fail closed so the enclosing loop is never unwrapped.
                true
            } else {
                has_loop_ctrl(body, label, in_inner_loop, d + 1)
            }
        }
        RsStmt::LabeledLoop { label: bl, body } => {
            bl != label && has_loop_ctrl(body, label, true, d + 1)
        }
        RsStmt::ForRange { body, .. }
        | RsStmt::While { body, .. }
        | RsStmt::DoWhile { body, .. } => has_loop_ctrl(body, label, true, d + 1),
        RsStmt::Switch { arms, default, .. } => {
            arms.iter()
                .any(|(_, b)| has_loop_ctrl(b, label, in_inner_loop, d + 1))
                || default
                    .as_deref()
                    .is_some_and(|df| has_loop_ctrl(df, label, in_inner_loop, d + 1))
        }
        RsStmt::StateMachine { arms } => arms
            .iter()
            .any(|(_, b)| has_loop_ctrl(b, label, true, d + 1)),
        _ => false,
    })
}

/// Return `true` if `label` is referenced inside any nested loop, `LabeledBlock`, or
/// `StateMachine` (or shadowed by any nested `LabeledBlock`/`LabeledLoop`), meaning the enclosing
/// `LabeledLoop` MUST retain its explicit label to avoid `E0695` or retargeting.
fn needs_loop_label(stmts: &[RsStmt], label: &str, nested: bool, d: usize) -> bool {
    if d > MAX_RS_OPT_DEPTH {
        return true;
    }
    stmts.iter().any(|s| match s {
        RsStmt::Break(Some(l)) | RsStmt::Continue(Some(l)) => nested && l == label,
        RsStmt::LabeledBlock { label: bl, body } | RsStmt::LabeledLoop { label: bl, body } => {
            bl == label || needs_loop_label(body, label, true, d + 1)
        }
        RsStmt::ForRange { body, .. }
        | RsStmt::While { body, .. }
        | RsStmt::DoWhile { body, .. } => needs_loop_label(body, label, true, d + 1),
        RsStmt::StateMachine { arms } => arms
            .iter()
            .any(|(_, b)| needs_loop_label(b, label, true, d + 1)),
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => {
            needs_loop_label(then_body, label, nested, d + 1)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| needs_loop_label(eb, label, nested, d + 1))
        }
        RsStmt::Block(b) => needs_loop_label(b, label, nested, d + 1),
        RsStmt::Switch { arms, default, .. } => {
            arms.iter()
                .any(|(_, b)| needs_loop_label(b, label, nested, d + 1))
                || default
                    .as_deref()
                    .is_some_and(|df| needs_loop_label(df, label, nested, d + 1))
        }
        _ => false,
    })
}

fn strip_direct_loop_label(stmts: &mut [RsStmt], label: &str, d: usize) {
    if d > MAX_RS_OPT_DEPTH {
        return;
    }
    for s in stmts.iter_mut() {
        match s {
            RsStmt::Break(Some(l)) if l == label => *s = RsStmt::Break(None),
            RsStmt::Continue(Some(l)) if l == label => *s = RsStmt::Continue(None),
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                strip_direct_loop_label(then_body, label, d + 1);
                if let Some(eb) = else_body {
                    strip_direct_loop_label(eb, label, d + 1);
                }
            }
            RsStmt::Block(b) => strip_direct_loop_label(b, label, d + 1),
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms.iter_mut() {
                    strip_direct_loop_label(b, label, d + 1);
                }
                if let Some(df) = default {
                    strip_direct_loop_label(df, label, d + 1);
                }
            }
            _ => {}
        }
    }
}

fn has_top_vardecl(stmts: &[RsStmt]) -> bool {
    stmts.iter().any(|s| matches!(s, RsStmt::VarDecl { .. }))
}

fn has_any_lblock(stmts: &[RsStmt], d: usize) -> bool {
    if d > MAX_RS_OPT_DEPTH {
        return true;
    }
    stmts.iter().any(|s| match s {
        RsStmt::LabeledBlock { .. } => true,
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => {
            has_any_lblock(then_body, d + 1)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| has_any_lblock(eb, d + 1))
        }
        RsStmt::Block(b) => has_any_lblock(b, d + 1),
        RsStmt::Switch { arms, default, .. } => {
            arms.iter().any(|(_, b)| has_any_lblock(b, d + 1))
                || default
                    .as_deref()
                    .is_some_and(|df| has_any_lblock(df, d + 1))
        }
        _ => false,
    })
}

fn strip_trailing_break_to(body: &mut Vec<RsStmt>, label: &str, changed: &mut bool, d: usize) {
    if d > MAX_RS_OPT_DEPTH {
        return;
    }
    match body.last_mut() {
        Some(RsStmt::Break(Some(l))) if l == label => {
            body.pop();
            *changed = true;
        }
        Some(RsStmt::If {
            then_body,
            else_body,
            ..
        }) => {
            strip_trailing_break_to(then_body, label, changed, d + 1);
            if let Some(eb) = else_body {
                strip_trailing_break_to(eb, label, changed, d + 1);
            }
        }
        Some(RsStmt::Block(b)) => strip_trailing_break_to(b, label, changed, d + 1),
        _ => {}
    }
}

fn strip_trailing_continue(
    body: &mut Vec<RsStmt>,
    label: Option<&str>,
    changed: &mut bool,
    d: usize,
) {
    if d > MAX_RS_OPT_DEPTH {
        return;
    }
    let pop = match body.last() {
        Some(RsStmt::Continue(None)) => true,
        Some(RsStmt::Continue(Some(l))) => label == Some(l.as_str()),
        _ => false,
    };
    if pop {
        body.pop();
        *changed = true;
        return;
    }
    match body.last_mut() {
        Some(RsStmt::If {
            then_body,
            else_body,
            ..
        }) => {
            strip_trailing_continue(then_body, label, changed, d + 1);
            if let Some(eb) = else_body {
                strip_trailing_continue(eb, label, changed, d + 1);
            }
        }
        Some(RsStmt::Block(b)) => strip_trailing_continue(b, label, changed, d + 1),
        _ => {}
    }
}

fn strip_trailing_matching_term(body: &mut Vec<RsStmt>, term: &RsStmt, changed: &mut bool) {
    if !matches!(term, RsStmt::Break(_) | RsStmt::Continue(_)) {
        return;
    }
    if body.last().is_some_and(|last| rs_stmt_eq(last, term, 0)) {
        body.pop();
        *changed = true;
    }
}

fn try_flip_negated_cond(cond: &AstExpr) -> Option<AstExpr> {
    match &cond.kind {
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            arg,
        } => Some((**arg).clone()),
        AstExprKind::Binary {
            op: AstBinaryOp::Ne,
            lhs,
            rhs,
        } => Some(AstExpr::new(
            AstExprKind::Binary {
                op: AstBinaryOp::Eq,
                lhs: lhs.clone(),
                rhs: rhs.clone(),
            },
            AstType::Bool,
            cond.origin_addr,
        )),
        _ => None,
    }
}

fn common_suffix_len(a: &[RsStmt], b: &[RsStmt]) -> usize {
    let mut k = 0usize;
    let max_k = a.len().min(b.len());
    while k < max_k && rs_stmt_eq(&a[a.len() - 1 - k], &b[b.len() - 1 - k], 0) {
        k += 1;
    }
    k
}

fn cleanup_seq(
    stmts: &mut Vec<RsStmt>,
    addr_taken: &BTreeSet<String>,
    tail_expr: Option<&AstExpr>,
    changed: &mut bool,
    d: usize,
) {
    if d > MAX_RS_OPT_DEPTH {
        return;
    }
    let orig = core::mem::take(stmts);
    let mut out = Vec::with_capacity(orig.len());
    let mut iter = orig.into_iter().peekable();
    while let Some(mut s) = iter.next() {
        let has_next = iter.peek().is_some();
        let has_tail = has_next || tail_expr.is_some();
        match &mut s {
            RsStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                cleanup_seq(then_body, addr_taken, None, changed, d + 1);
                if let Some(eb) = else_body {
                    cleanup_seq(eb, addr_taken, None, changed, d + 1);
                    if eb.is_empty() {
                        *else_body = None;
                        *changed = true;
                    }
                }
                if let Some(next_s) = iter.peek()
                    && matches!(next_s, RsStmt::Break(_) | RsStmt::Continue(_))
                {
                    strip_trailing_matching_term(then_body, next_s, changed);
                    if let Some(eb) = else_body {
                        strip_trailing_matching_term(eb, next_s, changed);
                        if eb.is_empty() {
                            *else_body = None;
                            *changed = true;
                        }
                    }
                }
                if then_body.is_empty() {
                    if let Some(eb) = else_body.take() {
                        let old = core::mem::replace(cond, AstExpr::bool_lit(false, None));
                        *cond = negate_non_float_cmp(old);
                        *then_body = eb;
                        *changed = true;
                    } else if cond.is_pure() {
                        *changed = true;
                        continue;
                    }
                }
                // `if c { do { B } while c }` -> `while c { B }`.
                if else_body.is_none()
                    && then_body.len() == 1
                    && cond.is_pure()
                    && let RsStmt::DoWhile { body, cond: dc } = &then_body[0]
                    && expr_struct_eq(cond, dc, 0)
                    && !has_unlabeled_cont(body, 0)
                    && !body.iter().any(|bs| {
                        matches!(bs, RsStmt::VarDecl { var, .. }
                        if crate::rust_stmt_sink::expr_refs_var(cond, &var.name, 0))
                    })
                {
                    let wc = cond.clone();
                    let wb = body.clone();
                    out.push(RsStmt::While { cond: wc, body: wb });
                    *changed = true;
                    continue;
                }
                // Factor identical tail across `if c { P; TAIL } else { Q; TAIL }`.
                if let Some(eb) = else_body.as_mut()
                    && !has_top_vardecl(then_body)
                    && !has_top_vardecl(eb)
                {
                    let k = common_suffix_len(then_body, eb);
                    if k > 0
                        && rs_stmt_count(&then_body[then_body.len() - k..], COUNT_CAP)
                            >= MIN_IF_ELSE_TAIL_STMTS
                    {
                        let tail = then_body.split_off(then_body.len() - k);
                        eb.truncate(eb.len() - k);
                        if eb.is_empty() {
                            *else_body = None;
                        }
                        let tail_terms = all_paths_term(&tail, 0);
                        out.push(s);
                        out.extend(tail);
                        *changed = true;
                        if tail_terms && has_tail {
                            break;
                        }
                        continue;
                    }
                }
                // Flip `if c { A } else { short_term }` -> `if !c { short_term } A`.
                let t_term = all_paths_term(then_body, 0);
                let e_term = else_body.as_deref().is_some_and(|eb| all_paths_term(eb, 0));
                if e_term
                    && let Some(eb) = else_body.as_ref()
                    && ((!t_term && rs_stmt_count(eb, COUNT_CAP) <= MAX_SHORT_TERM_STMTS)
                        || (t_term
                            && eb.len() == 1
                            && is_cheap_term(&eb[0])
                            && rs_stmt_count(then_body, COUNT_CAP) >= MIN_FLIP_THEN_STMTS))
                    && (!has_tail || !has_top_vardecl(then_body))
                {
                    let eb_owned = else_body.take().unwrap_or_default();
                    let tb_owned = core::mem::replace(then_body, eb_owned);
                    let old = core::mem::replace(cond, AstExpr::bool_lit(false, None));
                    *cond = negate_non_float_cmp(old);
                    let tb_terms = all_paths_term(&tb_owned, 0);
                    out.push(s);
                    out.extend(tb_owned);
                    *changed = true;
                    if tb_terms && has_tail {
                        break;
                    }
                    continue;
                }
                if t_term && let Some(eb) = else_body.take() {
                    if !has_tail || !has_top_vardecl(&eb) {
                        *changed = true;
                        let eb_terms = all_paths_term(&eb, 0);
                        out.push(s);
                        out.extend(eb);
                        if eb_terms && has_tail {
                            break;
                        }
                        continue;
                    }
                    *else_body = Some(eb);
                }
                // Flip `if !c { A } else { B }` / `if a != b { A } else { B }` (not `else if`).
                if let Some(eb) = else_body.as_mut()
                    && !(eb.len() == 1 && matches!(eb[0], RsStmt::If { .. }))
                    && let Some(pos_cond) = try_flip_negated_cond(cond)
                {
                    *cond = pos_cond;
                    core::mem::swap(then_body, eb);
                    *changed = true;
                }
                // Flatten `if c { A } T` -> `if !c { T } A` (or `if !c { T } A; T`).
                if else_body.is_none()
                    && let Some(next_s) = iter.peek()
                    && is_cheap_term(next_s)
                    && !has_top_vardecl(then_body)
                {
                    let a_cnt = rs_stmt_count(then_body, COUNT_CAP);
                    let a_terms = all_paths_term(then_body, 0);
                    if (a_terms && a_cnt >= MIN_GUARD_FLIP_TERM)
                        || (!a_terms && a_cnt >= MIN_GUARD_FLIP_FALL)
                    {
                        let term_stmt = iter.next().unwrap_or(RsStmt::Break(None));
                        let old_c = core::mem::replace(cond, AstExpr::bool_lit(false, None));
                        *cond = negate_non_float_cmp(old_c);
                        let a_owned = core::mem::replace(then_body, vec![term_stmt.clone()]);
                        out.push(s);
                        out.extend(a_owned);
                        if !a_terms {
                            out.push(term_stmt);
                        }
                        *changed = true;
                        break;
                    }
                }
            }
            RsStmt::LabeledBlock { label, body } => {
                cleanup_seq(body, addr_taken, None, changed, d + 1);
                strip_trailing_break_to(body, label, changed, 0);
                // Collapse `'outer: { ... 'inner: { B } }` when `'inner` is the final stmt.
                if let Some(RsStmt::LabeledBlock {
                    label: inner_lbl,
                    body: inner_body,
                }) = body.last()
                    && inner_lbl != label
                    && !defines_label(inner_body, label, 0)
                    && let Some(RsStmt::LabeledBlock {
                        label: il,
                        body: mut ib,
                    }) = body.pop()
                {
                    rewrite_break_to_stmt(&mut ib, &il, &RsStmt::Break(Some(label.clone())), 0);
                    body.append(&mut ib);
                    strip_trailing_break_to(body, label, changed, 0);
                    *changed = true;
                }
                // Collapse `'blk: { 'lp: loop { B } }` -> `'lp: loop { B['blk -> 'lp] }`.
                if body.len() == 1
                    && let RsStmt::LabeledLoop {
                        label: lp_lbl,
                        body: lp_body,
                    } = &body[0]
                    && lp_lbl != label
                    && !defines_label(lp_body, lp_lbl, 0)
                    && let Some(RsStmt::LabeledLoop {
                        label: ll,
                        body: mut lb,
                    }) = body.pop()
                {
                    rewrite_break_to_stmt(&mut lb, label, &RsStmt::Break(Some(ll.clone())), 0);
                    out.push(RsStmt::LabeledLoop {
                        label: ll,
                        body: lb,
                    });
                    *changed = true;
                    continue;
                }
                // Collapse `'blk: { B } break/continue 'tgt;` -> `B['blk -> break/continue 'tgt]`.
                if let Some(next_s) = iter.peek()
                    && let RsStmt::Break(Some(tgt)) | RsStmt::Continue(Some(tgt)) = next_s
                    && tgt != label
                    && !defines_label(body, tgt, 0)
                    && !has_top_vardecl(body)
                {
                    let repl = next_s.clone();
                    let mut inner = core::mem::take(body);
                    rewrite_break_to_stmt(&mut inner, label, &repl, 0);
                    let terms = all_paths_term(&inner, 0);
                    out.append(&mut inner);
                    *changed = true;
                    if terms {
                        break;
                    }
                    continue;
                }
                // Collapse `'blk: { ...; if c { A; break 'blk; } B }` -> `...; if c { A } else { B }`
                // when `A` is non-empty (`then_body.len() >= 2`), `B` does not terminate, and no
                // other `break 'blk` exists.
                if let Some(pos) = body.iter().position(|st| {
                    matches!(st, RsStmt::If { then_body, else_body: None, .. }
                        if then_body.len() >= 2
                            && matches!(then_body.last(), Some(RsStmt::Break(Some(l))) if l == label))
                }) && pos + 1 < body.len()
                    && !all_paths_term(&body[pos + 1..], 0)
                    && !has_break_to(&body[..pos], label, 0)
                    && !has_break_to(&body[pos + 1..], label, 0)
                    && matches!(&body[pos], RsStmt::If { then_body, .. }
                        if !has_break_to(&then_body[..then_body.len() - 1], label, 0))
                    && (!has_tail || !has_top_vardecl(&body[..pos]))
                {
                    let tail_b = body.split_off(pos + 1);
                    if let RsStmt::If {
                        then_body,
                        else_body,
                        ..
                    } = &mut body[pos]
                    {
                        then_body.pop();
                        *else_body = Some(tail_b);
                    }
                    let mut inner = core::mem::take(body);
                    out.append(&mut inner);
                    *changed = true;
                    continue;
                }
                if !has_break_to(body, label, 0) && (!has_tail || !has_top_vardecl(body)) {
                    let mut inner = core::mem::take(body);
                    let terms = all_paths_term(&inner, 0);
                    out.append(&mut inner);
                    *changed = true;
                    if terms && has_tail {
                        break;
                    }
                    continue;
                }
            }
            RsStmt::LabeledLoop { label, body } => {
                cleanup_seq(body, addr_taken, None, changed, d + 1);
                // Collapse `'l: loop { loop { B } }` when `B` has no unlabeled `break`.
                if body.len() == 1
                    && let RsStmt::While {
                        cond,
                        body: inner_b,
                    } = &body[0]
                    && matches!(cond.kind, AstExprKind::BoolLit(true))
                    && !has_unlabeled_break(inner_b, 0)
                    && !has_unlabeled_bc_under_lblock(inner_b, false, 0)
                    && let Some(RsStmt::While { body: ib, .. }) = body.pop()
                {
                    *body = ib;
                    *changed = true;
                }
                strip_trailing_continue(body, Some(label.as_str()), changed, 0);
                let ends_break = matches!(body.last(), Some(RsStmt::Break(None)))
                    || matches!(body.last(), Some(RsStmt::Break(Some(l))) if l == label);
                if ends_break
                    && !body.is_empty()
                    && !has_loop_ctrl(&body[..body.len() - 1], label, false, 0)
                    && (!has_tail || !has_top_vardecl(body))
                {
                    let mut inner = core::mem::take(body);
                    inner.pop();
                    out.append(&mut inner);
                    *changed = true;
                    continue;
                }
                if !needs_loop_label(body, label, false, 0)
                    && !has_unlabeled_bc_under_lblock(body, false, 0)
                {
                    let mut inner = core::mem::take(body);
                    strip_direct_loop_label(&mut inner, label, 0);
                    out.push(RsStmt::While {
                        cond: AstExpr::bool_lit(true, None),
                        body: inner,
                    });
                    *changed = true;
                    continue;
                }
            }
            RsStmt::While { cond, body } => {
                cleanup_seq(body, addr_taken, None, changed, d + 1);
                strip_trailing_continue(body, None, changed, 0);
                // `loop { if c { break; } B }` -> `while !c { B }`.
                if matches!(cond.kind, AstExprKind::BoolLit(true))
                    && let Some(RsStmt::If {
                        cond: gc,
                        then_body,
                        else_body: None,
                    }) = body.first()
                    && then_body.len() == 1
                    && matches!(then_body[0], RsStmt::Break(None))
                {
                    let new_cond = negate_non_float_cmp(gc.clone());
                    body.remove(0);
                    *cond = new_cond;
                    *changed = true;
                }
            }
            RsStmt::ForRange { body, .. } => {
                cleanup_seq(body, addr_taken, None, changed, d + 1);
                strip_trailing_continue(body, None, changed, 0);
            }
            RsStmt::DoWhile { body, cond } => {
                cleanup_seq(body, addr_taken, Some(cond), changed, d + 1);
            }
            RsStmt::Block(body) => {
                cleanup_seq(body, addr_taken, None, changed, d + 1);
                if body.is_empty() {
                    *changed = true;
                    continue;
                }
                if !has_tail || !has_top_vardecl(body) {
                    let mut inner = core::mem::take(body);
                    let terms = all_paths_term(&inner, 0);
                    out.append(&mut inner);
                    *changed = true;
                    if terms && has_tail {
                        break;
                    }
                    continue;
                }
            }
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms {
                    cleanup_seq(b, addr_taken, None, changed, d + 1);
                }
                if let Some(df) = default {
                    cleanup_seq(df, addr_taken, None, changed, d + 1);
                }
            }
            RsStmt::StateMachine { arms } => {
                for (_, b) in arms {
                    cleanup_seq(b, addr_taken, None, changed, d + 1);
                }
            }
            _ => {}
        }
        let terminates = all_paths_term(core::slice::from_ref(&s), 0);
        out.push(s);
        if terminates && has_next {
            *changed = true;
            break;
        }
    }
    factor_terminating_if_tail(&mut out, changed, d);
    fold_while_to_for_range(&mut out, addr_taken, tail_expr, changed);
    *stmts = out;
}

/// Factor `if c { P; TAIL } Q; TAIL` (where `TAIL` terminates the enclosing slice) into
/// `if c { P } else { Q } TAIL`.
fn factor_terminating_if_tail(stmts: &mut Vec<RsStmt>, changed: &mut bool, d: usize) {
    if stmts.len() < 2 {
        return;
    }
    for i in 0..stmts.len() - 1 {
        let (head, rest) = stmts.split_at(i + 1);
        let RsStmt::If {
            then_body,
            else_body: None,
            ..
        } = &head[i]
        else {
            continue;
        };
        if has_top_vardecl(then_body) || has_top_vardecl(rest) {
            continue;
        }
        let k = common_suffix_len(then_body, rest);
        if k == 0 {
            continue;
        }
        let tail_slice = &then_body[then_body.len() - k..];
        if !all_paths_term(tail_slice, 0)
            || rs_stmt_count(tail_slice, COUNT_CAP) < MIN_COMMON_TAIL_STMTS
            || !rs_within_depth(&rest[..rest.len() - k], d + 1)
        {
            continue;
        }
        let mut rest_owned = stmts.split_off(i + 1);
        let tail = rest_owned.split_off(rest_owned.len() - k);
        if let RsStmt::If {
            then_body: tb,
            else_body: eb,
            ..
        } = &mut stmts[i]
        {
            tb.truncate(tb.len() - k);
            if !rest_owned.is_empty() {
                *eb = Some(rest_owned);
            }
        }
        stmts.extend(tail);
        *changed = true;
        return;
    }
}

/// Fold `let mut i = start; while i < end { B; i = i + 1; }` into `for i in start..end { B }`
/// when `i` is not mutated/address-taken in `B`, no `continue` skips `i = i + 1`, no `LabeledBlock`
/// sits inside `B`, and `i` is never referenced after the loop.
fn fold_while_to_for_range(
    stmts: &mut Vec<RsStmt>,
    addr_taken: &BTreeSet<String>,
    tail_expr: Option<&AstExpr>,
    changed: &mut bool,
) {
    let mut i = 0usize;
    while i + 1 < stmts.len() {
        let (var, start) = match &stmts[i] {
            RsStmt::VarDecl {
                var,
                init: Some(start),
            } => (var, start),
            _ => {
                i += 1;
                continue;
            }
        };
        let (cond, body) = match &stmts[i + 1] {
            RsStmt::While { cond, body } if !body.is_empty() => (cond, body),
            _ => {
                i += 1;
                continue;
            }
        };
        let Some(RsStmt::Assign { lhs, rhs }) = body.last() else {
            i += 1;
            continue;
        };
        let is_inc = matches!(&lhs.kind, AstExprKind::Var(n) if n == &var.name)
            && matches!(
                &rhs.kind,
                AstExprKind::Binary { op: AstBinaryOp::Add, lhs: sl, rhs: sr }
                    if (expr_struct_eq(sl, lhs, 0) && matches!(sr.kind, AstExprKind::IntLit(1)))
                        || (expr_struct_eq(sr, lhs, 0) && matches!(sl.kind, AstExprKind::IntLit(1)))
            );
        let init_body = &body[..body.len() - 1];
        if !is_inc
            || has_unlabeled_cont(init_body, 0)
            || has_any_lblock(init_body, 0)
            || has_unlabeled_bc_under_lblock(init_body, false, 0)
            || rs_stmts_ref_var(&stmts[i + 2..], &var.name, 0)
            || tail_expr.is_some_and(|te| crate::rust_stmt_sink::expr_refs_var(te, &var.name, 0))
            || init_body
                .iter()
                .any(|s| matches!(s, RsStmt::VarDecl { var: v, .. } if v.name == var.name))
        {
            i += 1;
            continue;
        }
        let init_ast = crate::ast::AstStmt::new(
            crate::ast::AstStmtKind::VarDecl {
                var: var.clone(),
                init: Some(start.clone()),
            },
            None,
        );
        let step_ast = crate::ast::AstStmt::new(
            crate::ast::AstStmtKind::Assign {
                lhs: lhs.clone(),
                rhs: rhs.clone(),
            },
            None,
        );
        let Some((fvar, fstart, fend, inclusive)) = crate::print_rs_readable::match_rs_for_range(
            Some(&init_ast),
            Some(cond),
            Some(&step_ast),
            &[],
        ) else {
            i += 1;
            continue;
        };
        let empty_env = BTreeMap::new();
        let mods = crate::print_rs_prec::collect_mutated_rs_vars(init_body, &empty_env);
        let mut end_vars = BTreeSet::new();
        crate::ast_cleanup::collect_used_vars_expr(&fend, &mut end_vars);
        if mods.contains(&fvar.name)
            || addr_taken.contains(&fvar.name)
            || end_vars.contains(&fvar.name)
            || end_vars
                .iter()
                .any(|v| mods.contains(v) || addr_taken.contains(v))
        {
            i += 1;
            continue;
        }
        let new_body = init_body.to_vec();
        stmts.remove(i + 1);
        stmts[i] = RsStmt::ForRange {
            var: fvar,
            start: fstart,
            end: fend,
            inclusive,
            body: new_body,
        };
        *changed = true;
        i += 1;
    }
}

pub(crate) use crate::rust_stmt_sink::{
    fold_concise_rs_assigns, rename_synthetic_labels, rs_stmts_ref_var, sink_hoisted_locals,
};
