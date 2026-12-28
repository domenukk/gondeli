// SPDX-License-Identifier: MIT OR Apache-2.0
//! Guarded loop-header deduplication and labeled-block/loop cleanup for [`crate::rust_cf_polish`].

use std::collections::BTreeSet;

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstType, AstUnaryOp};
use crate::display_refine::for_each_child_expr;
use crate::print_rs_bounds::rs_stmts_terminate;
use crate::rust_cf_polish::{
    CfCtx, collect_raws, expr_struct_eq, has_top_vardecl, is_strict_pure_nonfloat,
};
use crate::rust_goto_lower::RsStmt;

const MAX_CF_DEPTH: usize = 64;
const MAX_EXPR_DEPTH: usize = 32;

// ---------------------------------------------------------------------------
// 3. Deduplicate guarded pre-loop copy of a loop's conditional inner loop
// ---------------------------------------------------------------------------

pub(crate) struct ExitMap<'a> {
    pub(crate) from_break: &'a str,
    pub(crate) to_cont: &'a str,
    pub(crate) loop_a: Option<&'a str>,
    pub(crate) loop_b: Option<&'a str>,
}

pub(crate) fn dedup_guarded_loop_headers(stmts: &mut Vec<RsStmt>, ctx: &CfCtx<'_>, d: usize) {
    if d > MAX_CF_DEPTH {
        return;
    }
    for s in stmts.iter_mut() {
        match s {
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                dedup_guarded_loop_headers(then_body, ctx, d + 1);
                if let Some(eb) = else_body {
                    dedup_guarded_loop_headers(eb, ctx, d + 1);
                }
            }
            RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::ForRange { body, .. }
            | RsStmt::Block(body)
            | RsStmt::LabeledBlock { body, .. }
            | RsStmt::LabeledLoop { body, .. } => dedup_guarded_loop_headers(body, ctx, d + 1),
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms {
                    dedup_guarded_loop_headers(b, ctx, d + 1);
                }
                if let Some(df) = default {
                    dedup_guarded_loop_headers(df, ctx, d + 1);
                }
            }
            _ => {}
        }
    }
    let mut i = 0usize;
    while i + 1 < stmts.len() {
        if let Some(repl) = try_rotate_guarded_header(&stmts[i], &stmts[i + 1], ctx) {
            stmts.splice(i..=i + 1, repl);
            continue;
        }
        i += 1;
    }
}

/// Match:
/// ```text
/// 'b1: {
///     'b2: {
///         if cond { T }   // all paths terminate; only exits to 'b2 (or outside 'b1)
///         E               // no ref to 'b2; ends with `break 'b1`
///     }
///     A                   // single `loop` whose only exit into `'outer` is `break 'b1`
/// }
/// 'outer: loop {
///     B                   // no `continue` targeting `'outer`
///     if cond { A' }      // `A'` equals `A` with `break 'b1` <-> `continue 'outer`
///     C                   // runs only when `!cond` (since `A'` never falls through)
/// }
/// ```
/// and rotate into:
/// ```text
/// if cond { T' } else { E' }
/// 'outer: loop {
///     if cond { A'' }     // `break 'b1` -> `break` (exits `A''` into `B`)
///     B
///     if !cond { C }
/// }
/// ```
fn try_rotate_guarded_header(pre: &RsStmt, lp: &RsStmt, ctx: &CfCtx<'_>) -> Option<Vec<RsStmt>> {
    let RsStmt::LabeledBlock {
        label: b1,
        body: b1_body,
    } = pre
    else {
        return None;
    };
    let RsStmt::LabeledLoop {
        label: outer,
        body: outer_body,
    } = lp
    else {
        return None;
    };
    if b1_body.len() != 2 {
        return None;
    }
    let RsStmt::LabeledBlock {
        label: b2,
        body: b2_body,
    } = &b1_body[0]
    else {
        return None;
    };
    if b2_body.len() < 2 {
        return None;
    }
    let RsStmt::If {
        cond,
        then_body: t_body,
        else_body: None,
    } = &b2_body[0]
    else {
        return None;
    };
    let e_body = &b2_body[1..];
    let mut cvars = BTreeSet::new();
    if !is_strict_pure_nonfloat(cond, ctx, &mut cvars, 0) {
        return None;
    }
    // `T` must terminate on all paths and never break to `'b1` (only `'b2` or outside `'b1`).
    if !rs_all_term(t_body, 0) || rs_refs_label(t_body, b1, 0) {
        return None;
    }
    // `E` must end with `break 'b1` and never reference `'b2` (nor `'b1` earlier than the tail).
    if !matches!(e_body.last(), Some(RsStmt::Break(Some(l))) if l == b1)
        || rs_refs_label(e_body, b2, 0)
        || rs_refs_label(&e_body[..e_body.len() - 1], b1, 0)
    {
        return None;
    }
    // `A` must be a single unconditional loop with no unlabeled/self `break` (never falls through)
    // and no reference to `'outer` or `'b2`.
    let (a_lbl, a_body) = match &b1_body[1] {
        RsStmt::LabeledLoop { label, body } => (Some(label.as_str()), body.as_slice()),
        RsStmt::While { cond: wc, body } if matches!(wc.kind, AstExprKind::BoolLit(true)) => {
            (None, body.as_slice())
        }
        _ => return None,
    };
    if rs_refs_label(a_body, outer, 0)
        || rs_refs_label(a_body, b2, 0)
        || has_self_break(a_body, a_lbl, false, 0)
        || has_inner_loop_or_label(a_body, 0)
    {
        return None;
    }
    // `cond` must be completely invariant across `pre` and `lp`.
    let pre_mods = crate::print_rs_prec::collect_mutated_rs_vars(b1_body, ctx.env);
    let lp_mods = crate::print_rs_prec::collect_mutated_rs_vars(outer_body, ctx.env);
    if cvars
        .iter()
        .any(|v| pre_mods.contains(v) || lp_mods.contains(v))
    {
        return None;
    }
    // Find `if cond { A' }` in `outer_body`.
    let pos = outer_body.iter().position(|s| {
        let RsStmt::If {
            cond: ic,
            then_body: it,
            else_body: None,
        } = s
        else {
            return false;
        };
        if it.len() != 1 || !expr_struct_eq(ic, cond) {
            return false;
        }
        let (ap_lbl, ap_body) = match &it[0] {
            RsStmt::LabeledLoop { label, body } => (Some(label.as_str()), body.as_slice()),
            RsStmt::While { cond: wc, body } if matches!(wc.kind, AstExprKind::BoolLit(true)) => {
                (None, body.as_slice())
            }
            _ => return false,
        };
        let em = ExitMap {
            from_break: b1,
            to_cont: outer,
            loop_a: a_lbl,
            loop_b: ap_lbl,
        };
        rs_slices_eq_mapped(a_body, ap_body, Some(&em), 0)
    })?;
    let b_part = &outer_body[..pos];
    let c_part = &outer_body[pos + 1..];
    // `B` must not `continue` to `'outer` (that would previously have skipped `if cond { A' }`).
    if has_cont_to_loop(b_part, outer, false, 0) {
        return None;
    }
    // Also ensure `B` doesn't declare any var read by `A` (since `A` moves before `B`).
    let mut a_vars = BTreeSet::new();
    if !a_body
        .iter()
        .all(|s| collect_rs_stmt_vars(s, &mut a_vars, 0))
    {
        return None;
    }
    if rs_declares_any(b_part, &a_vars, 0)
        || rs_declares_any(a_body, &cvars, 0)
        || rs_declares_any(b1_body, ctx.addr_taken, 0)
        || rs_declares_any(outer_body, ctx.addr_taken, 0)
    {
        return None;
    }
    // Rewrite `T`: strip `break 'b2` inside a `'b2` wrapper if needed (or drop trailing `break 'b2`).
    let mut new_t = t_body.clone();
    strip_trailing_break(&mut new_t, b2);
    let t_stmt_body = if rs_refs_label(&new_t, b2, 0) {
        vec![RsStmt::LabeledBlock {
            label: b2.clone(),
            body: new_t,
        }]
    } else {
        new_t
    };
    let new_e = e_body[..e_body.len() - 1].to_vec();
    let init_if = RsStmt::If {
        cond: cond.clone(),
        then_body: t_stmt_body,
        else_body: (!new_e.is_empty()).then_some(new_e),
    };
    // Rewrite `A`: `break 'b1` -> `break` (exits `A`, since `A` has no inner loops/labels).
    let mut new_a_body = a_body.to_vec();
    rewrite_break_to_unlabeled(&mut new_a_body, b1, a_lbl, 0);
    let new_a = match a_lbl {
        Some(al) if rs_refs_label(&new_a_body, al, 0) => RsStmt::LabeledLoop {
            label: al.to_string(),
            body: new_a_body,
        },
        _ => RsStmt::While {
            cond: AstExpr::bool_lit(true, cond.origin_addr),
            body: new_a_body,
        },
    };
    let mut new_outer = Vec::with_capacity(b_part.len() + 2);
    new_outer.push(RsStmt::If {
        cond: cond.clone(),
        then_body: vec![new_a],
        else_body: None,
    });
    new_outer.extend_from_slice(b_part);
    if !c_part.is_empty() {
        let neg = negate_pure_cond(cond);
        new_outer.push(RsStmt::If {
            cond: neg,
            then_body: c_part.to_vec(),
            else_body: None,
        });
    }
    Some(vec![
        init_if,
        RsStmt::LabeledLoop {
            label: outer.clone(),
            body: new_outer,
        },
    ])
}

fn negate_pure_cond(cond: &AstExpr) -> AstExpr {
    if let AstExprKind::Unary {
        op: AstUnaryOp::LogNot,
        arg,
    } = &cond.kind
    {
        return (**arg).clone();
    }
    if let AstExprKind::Binary { op, lhs, rhs } = &cond.kind
        && let Some(inv) = match op {
            AstBinaryOp::Eq => Some(AstBinaryOp::Ne),
            AstBinaryOp::Ne => Some(AstBinaryOp::Eq),
            AstBinaryOp::Lt => Some(AstBinaryOp::Ge),
            AstBinaryOp::Le => Some(AstBinaryOp::Gt),
            AstBinaryOp::Gt => Some(AstBinaryOp::Le),
            AstBinaryOp::Ge => Some(AstBinaryOp::Lt),
            _ => None,
        }
    {
        return AstExpr::new(
            AstExprKind::Binary {
                op: inv,
                lhs: lhs.clone(),
                rhs: rhs.clone(),
            },
            AstType::Bool,
            cond.origin_addr,
        );
    }
    AstExpr::new(
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            arg: Box::new(cond.clone()),
        },
        AstType::Bool,
        cond.origin_addr,
    )
}

fn strip_trailing_break(stmts: &mut Vec<RsStmt>, lbl: &str) {
    if matches!(stmts.last(), Some(RsStmt::Break(Some(l))) if l == lbl) {
        stmts.pop();
    }
    // Also convert `if c { ... break 'lbl; } rest` -> `if c { ... } else { rest }` when `rest`
    // is non-empty and the `if` is the only remaining user of `'lbl`.
    if stmts.len() >= 2
        && let RsStmt::If {
            then_body,
            else_body: None,
            ..
        } = &stmts[0]
        && matches!(then_body.last(), Some(RsStmt::Break(Some(l))) if l == lbl)
        && !rs_refs_label(&then_body[..then_body.len() - 1], lbl, 0)
        && !rs_refs_label(&stmts[1..], lbl, 0)
    {
        let rest = stmts.split_off(1);
        if let RsStmt::If {
            then_body,
            else_body,
            ..
        } = &mut stmts[0]
        {
            then_body.pop();
            *else_body = Some(rest);
        }
    }
}

fn rewrite_break_to_unlabeled(
    stmts: &mut [RsStmt],
    from_break: &str,
    self_lbl: Option<&str>,
    d: usize,
) {
    if d > MAX_CF_DEPTH {
        return;
    }
    for s in stmts {
        match s {
            RsStmt::Break(Some(l)) if l == from_break => *s = RsStmt::Break(None),
            RsStmt::Continue(Some(l)) if self_lbl == Some(l.as_str()) => {
                *s = RsStmt::Continue(None);
            }
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                rewrite_break_to_unlabeled(then_body, from_break, self_lbl, d + 1);
                if let Some(eb) = else_body {
                    rewrite_break_to_unlabeled(eb, from_break, self_lbl, d + 1);
                }
            }
            RsStmt::Block(b) => rewrite_break_to_unlabeled(b, from_break, self_lbl, d + 1),
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Cleanup unused `LabeledBlock`s and unused `LabeledLoop` labels
// ---------------------------------------------------------------------------

pub(crate) fn cleanup_labels_and_loops(
    stmts: &mut Vec<RsStmt>,
    enclosing_blk: Option<&str>,
    d: usize,
) {
    if d > MAX_CF_DEPTH {
        return;
    }
    let old = core::mem::take(stmts);
    let mut out = Vec::with_capacity(old.len());
    for mut s in old {
        match &mut s {
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                cleanup_labels_and_loops(then_body, None, d + 1);
                if let Some(eb) = else_body {
                    cleanup_labels_and_loops(eb, None, d + 1);
                }
            }
            RsStmt::LabeledBlock { label, body } => {
                let lbl = label.clone();
                cleanup_labels_and_loops(body, Some(lbl.as_str()), d + 1);
            }
            RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::ForRange { body, .. }
            | RsStmt::Block(body)
            | RsStmt::LabeledLoop { body, .. } => cleanup_labels_and_loops(body, None, d + 1),
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms {
                    cleanup_labels_and_loops(b, None, d + 1);
                }
                if let Some(df) = default {
                    cleanup_labels_and_loops(df, None, d + 1);
                }
            }
            _ => {}
        }
        match s {
            RsStmt::LabeledBlock { label, mut body } => {
                if matches!(body.last(), Some(RsStmt::Break(Some(l))) if l == &label) {
                    body.pop();
                }
                if !rs_refs_label(&body, &label, 0) {
                    if has_top_vardecl(&body) {
                        out.push(RsStmt::Block(body));
                    } else {
                        out.extend(body);
                    }
                } else {
                    out.push(RsStmt::LabeledBlock { label, body });
                }
            }
            RsStmt::LabeledLoop { label, body } => {
                if !rs_refs_label(&body, &label, 0) {
                    out.push(RsStmt::While {
                        cond: AstExpr::bool_lit(true, None),
                        body,
                    });
                } else {
                    out.push(RsStmt::LabeledLoop { label, body });
                }
            }
            other => out.push(other),
        }
    }
    // Zero-duplication collapse: `'b: { body } tail` where `body` terminates on all paths and
    // references `'b` strictly once (not inside a loop), and `tail` terminates (or exits to
    // `enclosing_blk`) with no `VarDecl` or unlabeled `break`/`continue` -> inline `tail` at the
    // single `break 'b` site and unwrap `'b`.
    if out.len() >= 2
        && let Some(RsStmt::LabeledBlock { label, body }) = out.first()
        && label.starts_with("sm_")
        && rs_all_term(body, 0)
        && !has_top_vardecl(body)
        && count_label_refs(body, label, 0) == 1
    {
        let tail = &out[1..];
        let tail_terms = rs_all_term(tail, 0);
        let can_exit = tail_terms || enclosing_blk.is_some();
        let mut tvars = BTreeSet::new();
        let vars_ok = tail
            .iter()
            .all(|ts| collect_rs_stmt_vars(ts, &mut tvars, 0));
        let tail_ok = can_exit
            && vars_ok
            && !has_top_vardecl(tail)
            && !has_unlabeled_bc_rs(tail, 0)
            && !rs_declares_any(body, &tvars, 0)
            && !tail
                .iter()
                .any(|s| matches!(s, RsStmt::LabeledBlock { .. } | RsStmt::LabeledLoop { .. }))
            && !rs_refs_label(tail, label, 0);
        if tail_ok {
            let mut repl = tail.to_vec();
            if !tail_terms && let Some(eb) = enclosing_blk {
                repl.push(RsStmt::Break(Some(eb.to_string())));
            }
            let lbl = label.clone();
            let mut new_body = body.clone();
            if replace_single_break_outside_loops(&mut new_body, &lbl, &repl, 0)
                && !rs_refs_label(&new_body, &lbl, 0)
            {
                out = new_body;
            }
        }
    }
    *stmts = out;
}

fn count_label_refs(stmts: &[RsStmt], target: &str, d: usize) -> usize {
    if d > MAX_CF_DEPTH {
        return 2;
    }
    let mut n = 0usize;
    for s in stmts {
        match s {
            RsStmt::Break(Some(l)) | RsStmt::Continue(Some(l)) if l == target => n += 1,
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                n += count_label_refs(then_body, target, d + 1);
                if let Some(eb) = else_body {
                    n += count_label_refs(eb, target, d + 1);
                }
            }
            RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::ForRange { body, .. }
            | RsStmt::Block(body) => n += count_label_refs(body, target, d + 1),
            RsStmt::LabeledBlock { label, body } | RsStmt::LabeledLoop { label, body }
                if label != target =>
            {
                n += count_label_refs(body, target, d + 1);
            }
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms {
                    n += count_label_refs(b, target, d + 1);
                }
                if let Some(df) = default {
                    n += count_label_refs(df, target, d + 1);
                }
            }
            _ => {}
        }
    }
    n
}

fn has_unlabeled_bc_rs(stmts: &[RsStmt], d: usize) -> bool {
    if d > MAX_CF_DEPTH {
        return true;
    }
    stmts.iter().any(|s| match s {
        RsStmt::Break(None) | RsStmt::Continue(None) => true,
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => {
            has_unlabeled_bc_rs(then_body, d + 1)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| has_unlabeled_bc_rs(eb, d + 1))
        }
        RsStmt::Block(b) | RsStmt::LabeledBlock { body: b, .. } => has_unlabeled_bc_rs(b, d + 1),
        RsStmt::Switch { arms, default, .. } => {
            arms.iter().any(|(_, b)| has_unlabeled_bc_rs(b, d + 1))
                || default
                    .as_deref()
                    .is_some_and(|df| has_unlabeled_bc_rs(df, d + 1))
        }
        _ => false,
    })
}

fn replace_single_break_outside_loops(
    stmts: &mut Vec<RsStmt>,
    target: &str,
    repl: &[RsStmt],
    d: usize,
) -> bool {
    if d > MAX_CF_DEPTH {
        return false;
    }
    if let Some(pos) = stmts
        .iter()
        .position(|s| matches!(s, RsStmt::Break(Some(l)) if l == target))
    {
        stmts.splice(pos..=pos, repl.iter().cloned());
        return true;
    }
    for s in stmts {
        match s {
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                if replace_single_break_outside_loops(then_body, target, repl, d + 1) {
                    return true;
                }
                if let Some(eb) = else_body
                    && replace_single_break_outside_loops(eb, target, repl, d + 1)
                {
                    return true;
                }
            }
            RsStmt::Block(b) => {
                if replace_single_break_outside_loops(b, target, repl, d + 1) {
                    return true;
                }
            }
            RsStmt::LabeledBlock { label, body } if label != target => {
                if !rs_refs_label(repl, label, 0)
                    && replace_single_break_outside_loops(body, target, repl, d + 1)
                {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn rs_all_term(stmts: &[RsStmt], d: usize) -> bool {
    if d > MAX_CF_DEPTH {
        return false;
    }
    if rs_stmts_terminate(stmts) {
        return true;
    }
    match stmts.last() {
        Some(RsStmt::If {
            then_body,
            else_body: Some(eb),
            ..
        }) => rs_all_term(then_body, d + 1) && rs_all_term(eb, d + 1),
        Some(RsStmt::Block(b)) => rs_all_term(b, d + 1),
        _ => false,
    }
}

fn rs_refs_label(stmts: &[RsStmt], target: &str, d: usize) -> bool {
    if d > MAX_CF_DEPTH {
        return true;
    }
    stmts.iter().any(|s| match s {
        RsStmt::Break(Some(l)) | RsStmt::Continue(Some(l)) => l == target,
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => {
            rs_refs_label(then_body, target, d + 1)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| rs_refs_label(eb, target, d + 1))
        }
        RsStmt::While { body, .. }
        | RsStmt::DoWhile { body, .. }
        | RsStmt::ForRange { body, .. }
        | RsStmt::Block(body) => rs_refs_label(body, target, d + 1),
        RsStmt::LabeledBlock { label, body } | RsStmt::LabeledLoop { label, body } => {
            label != target && rs_refs_label(body, target, d + 1)
        }
        RsStmt::Switch { arms, default, .. } => {
            arms.iter().any(|(_, b)| rs_refs_label(b, target, d + 1))
                || default
                    .as_deref()
                    .is_some_and(|df| rs_refs_label(df, target, d + 1))
        }
        _ => false,
    })
}

fn has_self_break(stmts: &[RsStmt], self_lbl: Option<&str>, in_inner: bool, d: usize) -> bool {
    if d > MAX_CF_DEPTH {
        return true;
    }
    stmts.iter().any(|s| match s {
        RsStmt::Break(None) => !in_inner,
        RsStmt::Break(Some(l)) => self_lbl == Some(l.as_str()),
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => {
            has_self_break(then_body, self_lbl, in_inner, d + 1)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| has_self_break(eb, self_lbl, in_inner, d + 1))
        }
        RsStmt::Block(b) | RsStmt::LabeledBlock { body: b, .. } => {
            has_self_break(b, self_lbl, in_inner, d + 1)
        }
        RsStmt::While { body, .. }
        | RsStmt::DoWhile { body, .. }
        | RsStmt::ForRange { body, .. }
        | RsStmt::LabeledLoop { body, .. } => has_self_break(body, self_lbl, true, d + 1),
        RsStmt::Switch { arms, default, .. } => {
            arms.iter()
                .any(|(_, b)| has_self_break(b, self_lbl, in_inner, d + 1))
                || default
                    .as_deref()
                    .is_some_and(|df| has_self_break(df, self_lbl, in_inner, d + 1))
        }
        _ => false,
    })
}

fn has_cont_to_loop(stmts: &[RsStmt], lbl: &str, in_inner: bool, d: usize) -> bool {
    if d > MAX_CF_DEPTH {
        return true;
    }
    stmts.iter().any(|s| match s {
        RsStmt::Continue(None) => !in_inner,
        RsStmt::Continue(Some(l)) => l == lbl,
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => {
            has_cont_to_loop(then_body, lbl, in_inner, d + 1)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| has_cont_to_loop(eb, lbl, in_inner, d + 1))
        }
        RsStmt::Block(b) => has_cont_to_loop(b, lbl, in_inner, d + 1),
        RsStmt::LabeledBlock { label, body } => {
            label != lbl && has_cont_to_loop(body, lbl, in_inner, d + 1)
        }
        RsStmt::LabeledLoop { label, body } => {
            label != lbl && has_cont_to_loop(body, lbl, true, d + 1)
        }
        RsStmt::While { body, .. }
        | RsStmt::DoWhile { body, .. }
        | RsStmt::ForRange { body, .. } => has_cont_to_loop(body, lbl, true, d + 1),
        RsStmt::Switch { arms, default, .. } => {
            arms.iter()
                .any(|(_, b)| has_cont_to_loop(b, lbl, in_inner, d + 1))
                || default
                    .as_deref()
                    .is_some_and(|df| has_cont_to_loop(df, lbl, in_inner, d + 1))
        }
        _ => false,
    })
}

fn has_inner_loop_or_label(stmts: &[RsStmt], d: usize) -> bool {
    if d > MAX_CF_DEPTH {
        return true;
    }
    stmts.iter().any(|s| match s {
        RsStmt::While { .. }
        | RsStmt::DoWhile { .. }
        | RsStmt::ForRange { .. }
        | RsStmt::LabeledLoop { .. }
        | RsStmt::LabeledBlock { .. }
        | RsStmt::Switch { .. }
        | RsStmt::StateMachine { .. } => true,
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => {
            has_inner_loop_or_label(then_body, d + 1)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| has_inner_loop_or_label(eb, d + 1))
        }
        RsStmt::Block(b) => has_inner_loop_or_label(b, d + 1),
        _ => false,
    })
}

pub(crate) fn rs_slices_eq_mapped(
    a: &[RsStmt],
    b: &[RsStmt],
    em: Option<&ExitMap<'_>>,
    d: usize,
) -> bool {
    if d > MAX_CF_DEPTH || a.len() != b.len() {
        return false;
    }
    a.iter().zip(b.iter()).all(|(x, y)| match (x, y) {
        (RsStmt::Expr(ea), RsStmt::Expr(eb)) => expr_struct_eq(ea, eb),
        (RsStmt::Assign { lhs: la, rhs: ra }, RsStmt::Assign { lhs: lb, rhs: rb }) => {
            expr_struct_eq(la, lb) && expr_struct_eq(ra, rb)
        }
        (RsStmt::VarDecl { var: va, init: ia }, RsStmt::VarDecl { var: vb, init: ib }) => {
            va.name == vb.name
                && va.ty == vb.ty
                && match (ia, ib) {
                    (None, None) => true,
                    (Some(ea), Some(eb)) => expr_struct_eq(ea, eb),
                    _ => false,
                }
        }
        (
            RsStmt::If {
                cond: ca,
                then_body: ta,
                else_body: ea,
            },
            RsStmt::If {
                cond: cb,
                then_body: tb,
                else_body: eb,
            },
        ) => {
            expr_struct_eq(ca, cb)
                && rs_slices_eq_mapped(ta, tb, em, d + 1)
                && match (ea, eb) {
                    (None, None) => true,
                    (Some(x), Some(y)) => rs_slices_eq_mapped(x, y, em, d + 1),
                    _ => false,
                }
        }
        (RsStmt::Return(None), RsStmt::Return(None)) => true,
        (RsStmt::Return(Some(ea)), RsStmt::Return(Some(eb))) => expr_struct_eq(ea, eb),
        (RsStmt::Break(Some(la)), RsStmt::Continue(Some(lb))) => {
            em.is_some_and(|m| la == m.from_break && lb == m.to_cont)
        }
        (RsStmt::Break(la), RsStmt::Break(lb)) => {
            la == lb && em.is_none_or(|m| la.as_deref() != Some(m.from_break))
        }
        (RsStmt::Continue(la), RsStmt::Continue(lb)) => match em {
            None => la == lb,
            Some(m) => {
                let a_self = la.is_none() || la.as_deref() == m.loop_a;
                let b_self = lb.is_none() || lb.as_deref() == m.loop_b;
                a_self == b_self && (a_self || (la == lb && lb.as_deref() != Some(m.to_cont)))
            }
        },
        _ => false,
    })
}

/// Collect all referenced `Var` and `Global` (incl. callee) names in `s`, returning `false`
/// (fail-closed) on `Raw` or when exceeding depth limits.
pub(crate) fn collect_rs_stmt_vars(s: &RsStmt, out: &mut BTreeSet<String>, d: usize) -> bool {
    if d > MAX_CF_DEPTH {
        return false;
    }
    fn ce(e: &AstExpr, out: &mut BTreeSet<String>, d: usize) -> bool {
        if d > MAX_EXPR_DEPTH {
            return false;
        }
        match &e.kind {
            AstExprKind::Var(n) | AstExprKind::Global { name: n, .. } => {
                out.insert(n.clone());
            }
            AstExprKind::Raw(_) => return false,
            _ => {}
        }
        let mut ok = true;
        for_each_child_expr(e, &mut |c| {
            if ok && !ce(c, out, d + 1) {
                ok = false;
            }
        });
        ok
    }
    match s {
        RsStmt::Expr(e) | RsStmt::Return(Some(e)) => ce(e, out, 0),
        RsStmt::Assign { lhs, rhs } => ce(lhs, out, 0) && ce(rhs, out, 0),
        RsStmt::VarDecl { init: Some(e), .. } => ce(e, out, 0),
        RsStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            ce(cond, out, 0)
                && then_body
                    .iter()
                    .all(|x| collect_rs_stmt_vars(x, out, d + 1))
                && else_body
                    .as_deref()
                    .is_none_or(|eb| eb.iter().all(|x| collect_rs_stmt_vars(x, out, d + 1)))
        }
        RsStmt::While { cond, body } | RsStmt::DoWhile { body, cond } => {
            ce(cond, out, 0) && body.iter().all(|x| collect_rs_stmt_vars(x, out, d + 1))
        }
        RsStmt::ForRange {
            start, end, body, ..
        } => {
            ce(start, out, 0)
                && ce(end, out, 0)
                && body.iter().all(|x| collect_rs_stmt_vars(x, out, d + 1))
        }
        RsStmt::Block(body)
        | RsStmt::LabeledBlock { body, .. }
        | RsStmt::LabeledLoop { body, .. } => {
            body.iter().all(|x| collect_rs_stmt_vars(x, out, d + 1))
        }
        RsStmt::Switch {
            selector,
            arms,
            default,
        } => {
            ce(selector, out, 0)
                && arms
                    .iter()
                    .all(|(_, b)| b.iter().all(|x| collect_rs_stmt_vars(x, out, d + 1)))
                && default
                    .as_deref()
                    .is_none_or(|df| df.iter().all(|x| collect_rs_stmt_vars(x, out, d + 1)))
        }
        RsStmt::StateMachine { .. } => false,
        _ => true,
    }
}

pub(crate) fn rs_stmt_has_raw(s: &RsStmt) -> bool {
    let mut raws = Vec::new();
    let mut overflow = false;
    match s {
        RsStmt::Expr(e) | RsStmt::Return(Some(e)) => collect_raws(e, &mut raws, &mut overflow, 0),
        RsStmt::Assign { lhs, rhs } => {
            collect_raws(lhs, &mut raws, &mut overflow, 0);
            collect_raws(rhs, &mut raws, &mut overflow, 0);
        }
        _ => {}
    }
    overflow || !raws.is_empty()
}

pub(crate) fn rs_declares_any(stmts: &[RsStmt], names: &BTreeSet<String>, d: usize) -> bool {
    if d > MAX_CF_DEPTH {
        return true;
    }
    stmts.iter().any(|s| match s {
        RsStmt::VarDecl { var, .. } => names.contains(&var.name),
        RsStmt::ForRange { var, body, .. } => {
            names.contains(&var.name) || rs_declares_any(body, names, d + 1)
        }
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => {
            rs_declares_any(then_body, names, d + 1)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| rs_declares_any(eb, names, d + 1))
        }
        RsStmt::While { body, .. }
        | RsStmt::DoWhile { body, .. }
        | RsStmt::Block(body)
        | RsStmt::LabeledBlock { body, .. }
        | RsStmt::LabeledLoop { body, .. } => rs_declares_any(body, names, d + 1),
        RsStmt::Switch { arms, default, .. } => {
            arms.iter().any(|(_, b)| rs_declares_any(b, names, d + 1))
                || default
                    .as_deref()
                    .is_some_and(|df| rs_declares_any(df, names, d + 1))
        }
        _ => false,
    })
}
