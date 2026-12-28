// SPDX-License-Identifier: MIT OR Apache-2.0
//! Hoisted-local sinking, concise conditional-assignment folding, and synthetic label renaming
//! for readable (`!exact_wrapping`) [`crate::rust_goto_lower::RsStmt`] trees.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstType, AstVar};
use crate::rust_goto_lower::RsStmt;
use crate::rust_stmt_opt::{negate_non_float_cmp, rs_within_depth};

const MAX_RS_OPT_DEPTH: usize = 48;
const MAX_TERNARY_NODES: usize = 14;

fn expr_node_count(e: &AstExpr, d: usize) -> usize {
    if d > 16 {
        return MAX_TERNARY_NODES + 1;
    }
    let mut n = 1usize;
    crate::display_refine::for_each_child_expr(e, &mut |c| {
        if n <= MAX_TERNARY_NODES {
            n = n.saturating_add(expr_node_count(c, d + 1));
        }
    });
    n
}

fn expr_has_call_or_ternary(e: &AstExpr, d: usize) -> bool {
    if d > 16 {
        return true;
    }
    if matches!(
        e.kind,
        AstExprKind::Call { .. } | AstExprKind::Ternary { .. }
    ) {
        return true;
    }
    let mut hit = false;
    crate::display_refine::for_each_child_expr(e, &mut |c| {
        if !hit && expr_has_call_or_ternary(c, d + 1) {
            hit = true;
        }
    });
    hit
}

/// Fold concise `if c { x = a; } else { x = b; }` into `x = if c { a } else { b };` and
/// `b = false; if c { b = e; }` / `b = true; if c { b = e; }` into `b = c && e` / `b = !c || e`.
/// Called after `if`-tree-to-`match` folding so `else if` chains are preserved for `match`.
pub(crate) fn fold_concise_rs_assigns(
    stmts: &mut Vec<RsStmt>,
    env: &BTreeMap<String, AstType>,
    addr_taken: &BTreeSet<String>,
    d: usize,
) {
    if d > MAX_RS_OPT_DEPTH || (d == 0 && !rs_within_depth(stmts, 0)) {
        return;
    }
    for s in stmts.iter_mut() {
        match s {
            RsStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                fold_concise_rs_assigns(then_body, env, addr_taken, d + 1);
                let is_else_if = else_body
                    .as_deref()
                    .is_some_and(|eb| eb.len() == 1 && matches!(eb[0], RsStmt::If { .. }));
                if let Some(eb) = else_body {
                    if is_else_if {
                        let mut cur_eb: Option<&mut Vec<RsStmt>> = Some(eb);
                        while let Some(slice) = cur_eb.take() {
                            if slice.len() == 1 && matches!(slice[0], RsStmt::If { .. }) {
                                if let RsStmt::If {
                                    then_body: et,
                                    else_body: ee,
                                    ..
                                } = &mut slice[0]
                                {
                                    fold_concise_rs_assigns(et, env, addr_taken, d + 1);
                                    cur_eb = ee.as_mut();
                                }
                            } else {
                                fold_concise_rs_assigns(slice, env, addr_taken, d + 1);
                            }
                        }
                    } else {
                        fold_concise_rs_assigns(eb, env, addr_taken, d + 1);
                    }
                }
                if !is_else_if
                    && let Some(eb) = else_body.as_deref()
                    && then_body.len() == 1
                    && eb.len() == 1
                    && let (
                        RsStmt::Assign { lhs: tl, rhs: tr },
                        RsStmt::Assign { lhs: el, rhs: er },
                    ) = (&then_body[0], &eb[0])
                    && let AstExprKind::Var(tn) = &tl.kind
                    && matches!(&el.kind, AstExprKind::Var(en) if en == tn)
                    && !expr_has_call_or_ternary(cond, 0)
                    && !expr_has_call_or_ternary(tr, 0)
                    && !expr_has_call_or_ternary(er, 0)
                    && expr_node_count(cond, 0) + expr_node_count(tr, 0) + expr_node_count(er, 0)
                        <= MAX_TERNARY_NODES
                {
                    let vty = env.get(tn).cloned().unwrap_or_else(|| tl.ty.clone());
                    let tern = AstExpr::new(
                        AstExprKind::Ternary {
                            cond: Box::new(cond.clone()),
                            then_expr: Box::new(tr.clone()),
                            else_expr: Box::new(er.clone()),
                        },
                        vty,
                        cond.origin_addr,
                    );
                    *s = RsStmt::Assign {
                        lhs: tl.clone(),
                        rhs: tern,
                    };
                } else if else_body.is_none()
                    && then_body.len() == 1
                    && let RsStmt::Assign { lhs: tl, rhs: tr } = &then_body[0]
                    && let AstExprKind::Var(tn) = &tl.kind
                    && let AstExprKind::Binary {
                        op: AstBinaryOp::Lt | AstBinaryOp::Le | AstBinaryOp::Gt | AstBinaryOp::Ge,
                        lhs: cl,
                        rhs: cr,
                    } = &cond.kind
                    && matches!(&cl.kind, AstExprKind::Var(cn) if cn == tn)
                    && matches!(cr.kind, AstExprKind::IntLit(_))
                    && crate::ast_struct_opt::expr_struct_eq(tr, cr, 0)
                    && let Some(vty) = env.get(tn).cloned()
                    && crate::print_rs::is_rs_int(&vty)
                    && !crate::print_rs::is_rs_ptr(&vty)
                    && crate::print_rs::rs_int_bits_signed(&vty)
                        == crate::print_rs::rs_int_bits_signed(&cr.ty)
                {
                    let tern = AstExpr::new(
                        AstExprKind::Ternary {
                            cond: Box::new(cond.clone()),
                            then_expr: Box::new(tr.clone()),
                            else_expr: Box::new(tl.clone()),
                        },
                        vty,
                        cond.origin_addr,
                    );
                    *s = RsStmt::Assign {
                        lhs: tl.clone(),
                        rhs: tern,
                    };
                }
            }
            RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::ForRange { body, .. }
            | RsStmt::Block(body)
            | RsStmt::LabeledBlock { body, .. }
            | RsStmt::LabeledLoop { body, .. } => {
                fold_concise_rs_assigns(body, env, addr_taken, d + 1);
            }
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms.iter_mut() {
                    fold_concise_rs_assigns(b, env, addr_taken, d + 1);
                }
                if let Some(df) = default {
                    fold_concise_rs_assigns(df, env, addr_taken, d + 1);
                }
            }
            RsStmt::StateMachine { arms } => {
                for (_, b) in arms.iter_mut() {
                    fold_concise_rs_assigns(b, env, addr_taken, d + 1);
                }
            }
            _ => {}
        }
    }
    let mut i = 0usize;
    while i + 1 < stmts.len() {
        let init_bool = match &stmts[i] {
            RsStmt::VarDecl { var, init: Some(e) } if var.ty == AstType::Bool => match e.kind {
                AstExprKind::BoolLit(bv) => Some((var.name.clone(), bv)),
                _ => None,
            },
            RsStmt::Assign { lhs, rhs } => match (&lhs.kind, &rhs.kind) {
                (AstExprKind::Var(n), AstExprKind::BoolLit(bv))
                    if env.get(n) == Some(&AstType::Bool) =>
                {
                    Some((n.clone(), *bv))
                }
                _ => None,
            },
            _ => None,
        };
        if let Some((bname, bv)) = init_bool
            && !addr_taken.contains(&bname)
            && let RsStmt::If {
                cond,
                then_body,
                else_body: None,
            } = &stmts[i + 1]
            && then_body.len() == 1
            && let RsStmt::Assign { lhs, rhs } = &then_body[0]
            && matches!(&lhs.kind, AstExprKind::Var(n) if n == &bname)
            && rhs.ty == AstType::Bool
            && !expr_refs_var(cond, &bname, 0)
            && !expr_refs_var(rhs, &bname, 0)
        {
            let combined = if !bv {
                AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::LogAnd,
                        lhs: Box::new(cond.clone()),
                        rhs: Box::new(rhs.clone()),
                    },
                    AstType::Bool,
                    cond.origin_addr,
                )
            } else {
                AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::LogOr,
                        lhs: Box::new(negate_non_float_cmp(cond.clone())),
                        rhs: Box::new(rhs.clone()),
                    },
                    AstType::Bool,
                    cond.origin_addr,
                )
            };
            match &mut stmts[i] {
                RsStmt::VarDecl { init, .. } => *init = Some(combined),
                RsStmt::Assign { rhs: dst, .. } => *dst = combined,
                _ => {}
            }
            stmts.remove(i + 1);
            continue;
        }
        i += 1;
    }
}

pub(crate) fn expr_refs_var(e: &AstExpr, name: &str, d: usize) -> bool {
    if d > MAX_RS_OPT_DEPTH {
        return true;
    }
    if matches!(&e.kind, AstExprKind::Var(n) if n == name) {
        return true;
    }
    let mut hit = false;
    crate::display_refine::for_each_child_expr(e, &mut |c| {
        if !hit && expr_refs_var(c, name, d + 1) {
            hit = true;
        }
    });
    hit
}

fn rs_stmt_refs_var(s: &RsStmt, name: &str, d: usize) -> bool {
    if d > MAX_RS_OPT_DEPTH {
        return true;
    }
    match s {
        RsStmt::Expr(e) | RsStmt::Return(Some(e)) => expr_refs_var(e, name, 0),
        RsStmt::Assign { lhs, rhs } => expr_refs_var(lhs, name, 0) || expr_refs_var(rhs, name, 0),
        RsStmt::VarDecl { var, init } => {
            var.name == name || init.as_ref().is_some_and(|e| expr_refs_var(e, name, 0))
        }
        RsStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            expr_refs_var(cond, name, 0)
                || rs_stmts_ref_var(then_body, name, d + 1)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| rs_stmts_ref_var(eb, name, d + 1))
        }
        RsStmt::While { cond, body } | RsStmt::DoWhile { body, cond } => {
            expr_refs_var(cond, name, 0) || rs_stmts_ref_var(body, name, d + 1)
        }
        RsStmt::ForRange {
            var,
            start,
            end,
            body,
            ..
        } => {
            var.name == name
                || expr_refs_var(start, name, 0)
                || expr_refs_var(end, name, 0)
                || rs_stmts_ref_var(body, name, d + 1)
        }
        RsStmt::Block(b)
        | RsStmt::LabeledBlock { body: b, .. }
        | RsStmt::LabeledLoop { body: b, .. } => rs_stmts_ref_var(b, name, d + 1),
        RsStmt::Switch {
            selector,
            arms,
            default,
        } => {
            expr_refs_var(selector, name, 0)
                || arms.iter().any(|(_, b)| rs_stmts_ref_var(b, name, d + 1))
                || default
                    .as_deref()
                    .is_some_and(|df| rs_stmts_ref_var(df, name, d + 1))
        }
        RsStmt::StateMachine { arms } => arms.iter().any(|(_, b)| rs_stmts_ref_var(b, name, d + 1)),
        _ => false,
    }
}

pub(crate) fn rs_stmts_ref_var(stmts: &[RsStmt], name: &str, d: usize) -> bool {
    if d > MAX_RS_OPT_DEPTH {
        return true;
    }
    stmts.iter().any(|s| rs_stmt_refs_var(s, name, d + 1))
}

fn has_decl_named(stmts: &[RsStmt], name: &str, d: usize) -> bool {
    if d > MAX_RS_OPT_DEPTH {
        return true;
    }
    stmts.iter().any(|s| match s {
        RsStmt::VarDecl { var, .. } => var.name == name,
        RsStmt::ForRange { var, body, .. } => var.name == name || has_decl_named(body, name, d + 1),
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => {
            has_decl_named(then_body, name, d + 1)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| has_decl_named(eb, name, d + 1))
        }
        RsStmt::While { body, .. }
        | RsStmt::DoWhile { body, .. }
        | RsStmt::Block(body)
        | RsStmt::LabeledBlock { body, .. }
        | RsStmt::LabeledLoop { body, .. } => has_decl_named(body, name, d + 1),
        RsStmt::Switch { arms, default, .. } => {
            arms.iter().any(|(_, b)| has_decl_named(b, name, d + 1))
                || default
                    .as_deref()
                    .is_some_and(|df| has_decl_named(df, name, d + 1))
        }
        RsStmt::StateMachine { .. } => true,
        _ => false,
    })
}

fn is_fresh_assign(s: &RsStmt, name: &str) -> bool {
    matches!(s, RsStmt::Assign { lhs, rhs }
        if matches!(&lhs.kind, AstExprKind::Var(n) if n == name) && !expr_refs_var(rhs, name, 0))
}

fn can_sink_in_seq(stmts: &[RsStmt], name: &str, allow_here: bool, d: usize) -> bool {
    if d > MAX_RS_OPT_DEPTH {
        return false;
    }
    let Some(first) = stmts.iter().position(|s| rs_stmt_refs_var(s, name, 0)) else {
        return true;
    };
    if is_fresh_assign(&stmts[first], name) {
        return allow_here;
    }
    // Otherwise every statement in `stmts[first..]` that mentions `name` must be a compound block
    // that independently initializes `name` before reading it (disjoint-scope sinking).
    for s in &stmts[first..] {
        if !rs_stmt_refs_var(s, name, 0) {
            continue;
        }
        let ok = match s {
            RsStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                !expr_refs_var(cond, name, 0)
                    && can_sink_in_seq(then_body, name, true, d + 1)
                    && else_body
                        .as_deref()
                        .is_none_or(|eb| can_sink_in_seq(eb, name, true, d + 1))
            }
            RsStmt::While { cond, body } => {
                !expr_refs_var(cond, name, 0) && can_sink_in_seq(body, name, true, d + 1)
            }
            RsStmt::DoWhile { body, cond } => {
                if expr_refs_var(cond, name, 0) {
                    // `DoWhile` emits `loop { body; if !cond { break; } }`, so `cond` sees a `let`
                    // only when placed directly at `body`'s top level.
                    body.iter()
                        .position(|bs| rs_stmt_refs_var(bs, name, 0))
                        .is_some_and(|idx| is_fresh_assign(&body[idx], name))
                } else {
                    can_sink_in_seq(body, name, true, d + 1)
                }
            }
            RsStmt::ForRange {
                start, end, body, ..
            } => {
                !expr_refs_var(start, name, 0)
                    && !expr_refs_var(end, name, 0)
                    && can_sink_in_seq(body, name, true, d + 1)
            }
            RsStmt::Block(b)
            | RsStmt::LabeledBlock { body: b, .. }
            | RsStmt::LabeledLoop { body: b, .. } => can_sink_in_seq(b, name, true, d + 1),
            RsStmt::Switch {
                selector,
                arms,
                default,
            } => {
                !expr_refs_var(selector, name, 0)
                    && arms
                        .iter()
                        .all(|(_, b)| can_sink_in_seq(b, name, true, d + 1))
                    && default
                        .as_deref()
                        .is_none_or(|df| can_sink_in_seq(df, name, true, d + 1))
            }
            _ => false,
        };
        if !ok {
            return false;
        }
    }
    true
}

fn apply_sink_in_seq(stmts: &mut Vec<RsStmt>, var: &AstVar, keep_for_cond: bool, d: usize) {
    if d > MAX_RS_OPT_DEPTH || (d == 0 && !rs_within_depth(stmts, 0)) {
        return;
    }
    let name = var.name.as_str();
    let Some(first) = stmts.iter().position(|s| rs_stmt_refs_var(s, name, 0)) else {
        return;
    };
    if is_fresh_assign(&stmts[first], name) {
        let dead_pure = !keep_for_cond
            && !rs_stmts_ref_var(&stmts[first + 1..], name, 0)
            && matches!(&stmts[first], RsStmt::Assign { rhs, .. } if rhs.is_pure());
        if dead_pure {
            stmts.remove(first);
            return;
        }
        if let RsStmt::Assign { rhs, .. } = &mut stmts[first] {
            let init = core::mem::replace(rhs, AstExpr::bool_lit(false, None));
            stmts[first] = RsStmt::VarDecl {
                var: var.clone(),
                init: Some(init),
            };
        }
        return;
    }
    for s in &mut stmts[first..] {
        if !rs_stmt_refs_var(s, name, 0) {
            continue;
        }
        match s {
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                apply_sink_in_seq(then_body, var, false, d + 1);
                if let Some(eb) = else_body {
                    apply_sink_in_seq(eb, var, false, d + 1);
                    if eb.is_empty() {
                        *else_body = None;
                    }
                }
            }
            RsStmt::DoWhile { body, cond } => {
                let kc = expr_refs_var(cond, name, 0);
                apply_sink_in_seq(body, var, kc, d + 1);
            }
            RsStmt::While { body, .. }
            | RsStmt::ForRange { body, .. }
            | RsStmt::Block(body)
            | RsStmt::LabeledBlock { body, .. }
            | RsStmt::LabeledLoop { body, .. } => apply_sink_in_seq(body, var, false, d + 1),
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms.iter_mut() {
                    apply_sink_in_seq(b, var, false, d + 1);
                }
                if let Some(df) = default {
                    apply_sink_in_seq(df, var, false, d + 1);
                }
            }
            _ => {}
        }
    }
}

/// Sink hoisted scalar locals into `let` declarations at their dominating first assignment inside
/// nested (or, for locals newly hoisted by goto lowering, top-level) scopes.
pub(crate) fn sink_hoisted_locals(
    hoisted: &mut Vec<AstVar>,
    orig_locals: &BTreeSet<String>,
    stmts: &mut Vec<RsStmt>,
    addr_taken: &BTreeSet<String>,
) {
    if !rs_within_depth(stmts, 0) {
        return;
    }
    hoisted.retain(|local| {
        let is_scalar = matches!(
            &local.ty,
            AstType::Bool
                | AstType::Int { .. }
                | AstType::Unknown { .. }
                | AstType::Float { .. }
                | AstType::Ptr { .. }
        ) || crate::print_rs::is_rs_usize(&local.ty)
            || matches!(&local.ty, AstType::Named { kind, name, .. }
                if kind == "enum" || name == "char *" || name == "const char *");
        if !is_scalar
            || addr_taken.contains(&local.name)
            || has_decl_named(stmts, &local.name, 0)
            || !rs_stmts_ref_var(stmts, &local.name, 0)
        {
            return true;
        }
        let allow_top = !orig_locals.contains(&local.name);
        if can_sink_in_seq(stmts, &local.name, allow_top, 0) {
            apply_sink_in_seq(stmts, local, false, 0);
            false
        } else {
            true
        }
    });
}

/// Rename synthetic `'sm_*` and `'wloop_*` labels to concise, collision-free Rust labels
/// (`'outer`, `'loop_N`, `'exit`, `'blk_N`) in readable mode.
pub(crate) fn rename_synthetic_labels(stmts: &mut [RsStmt]) {
    if !rs_within_depth(stmts, 0) {
        return;
    }
    let mut used = BTreeSet::new();
    collect_all_labels(stmts, &mut used, 0);
    let mut state = LabelRenamer {
        used,
        loop_idx: 0,
        blk_idx: 0,
        map: BTreeMap::new(),
    };
    rename_labels_rec(stmts, &mut state, 0);
}

struct LabelRenamer {
    used: BTreeSet<String>,
    loop_idx: usize,
    blk_idx: usize,
    map: BTreeMap<String, String>,
}

impl LabelRenamer {
    fn fresh(&mut self, is_loop: bool, is_exit: bool) -> String {
        if is_loop && self.loop_idx == 0 && self.used.insert("outer".to_string()) {
            self.loop_idx = 1;
            return "outer".to_string();
        }
        if !is_loop && is_exit && self.used.insert("exit".to_string()) {
            return "exit".to_string();
        }
        loop {
            let cand = if is_loop {
                self.loop_idx += 1;
                format!("loop_{}", self.loop_idx)
            } else {
                self.blk_idx += 1;
                format!("blk_{}", self.blk_idx)
            };
            if self.used.insert(cand.clone()) {
                return cand;
            }
        }
    }
}

fn collect_all_labels(stmts: &[RsStmt], out: &mut BTreeSet<String>, d: usize) {
    if d > MAX_RS_OPT_DEPTH || (d == 0 && !rs_within_depth(stmts, 0)) {
        return;
    }
    for s in stmts {
        match s {
            RsStmt::Break(Some(l)) | RsStmt::Continue(Some(l)) => {
                out.insert(l.clone());
            }
            RsStmt::LabeledBlock { label, body } | RsStmt::LabeledLoop { label, body } => {
                out.insert(label.clone());
                collect_all_labels(body, out, d + 1);
            }
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_all_labels(then_body, out, d + 1);
                if let Some(eb) = else_body {
                    collect_all_labels(eb, out, d + 1);
                }
            }
            RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::ForRange { body, .. }
            | RsStmt::Block(body) => collect_all_labels(body, out, d + 1),
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms {
                    collect_all_labels(b, out, d + 1);
                }
                if let Some(df) = default {
                    collect_all_labels(df, out, d + 1);
                }
            }
            RsStmt::StateMachine { arms } => {
                for (_, b) in arms {
                    collect_all_labels(b, out, d + 1);
                }
            }
            _ => {}
        }
    }
}

fn rename_labels_rec(stmts: &mut [RsStmt], st: &mut LabelRenamer, d: usize) {
    if d > MAX_RS_OPT_DEPTH || (d == 0 && !rs_within_depth(stmts, 0)) {
        return;
    }
    for s in stmts.iter_mut() {
        match s {
            RsStmt::Break(Some(l)) | RsStmt::Continue(Some(l)) => {
                if let Some(nl) = st.map.get(l.as_str()) {
                    *l = nl.clone();
                }
            }
            RsStmt::LabeledBlock { label, body } => {
                rename_one_labeled(label, body, false, st, d);
            }
            RsStmt::LabeledLoop { label, body } => {
                rename_one_labeled(label, body, true, st, d);
            }
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                rename_labels_rec(then_body, st, d + 1);
                if let Some(eb) = else_body {
                    rename_labels_rec(eb, st, d + 1);
                }
            }
            RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::ForRange { body, .. }
            | RsStmt::Block(body) => rename_labels_rec(body, st, d + 1),
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms.iter_mut() {
                    rename_labels_rec(b, st, d + 1);
                }
                if let Some(df) = default {
                    rename_labels_rec(df, st, d + 1);
                }
            }
            RsStmt::StateMachine { arms } => {
                for (_, b) in arms.iter_mut() {
                    rename_labels_rec(b, st, d + 1);
                }
            }
            _ => {}
        }
    }
}

fn rename_one_labeled(
    label: &mut String,
    body: &mut [RsStmt],
    is_loop: bool,
    st: &mut LabelRenamer,
    d: usize,
) {
    let is_synth = label.starts_with("sm_") || label.starts_with("wloop_");
    if is_synth {
        let is_exit = label.ends_with("_exit");
        let fresh = st.fresh(is_loop, is_exit);
        let old = core::mem::replace(label, fresh.clone());
        let prev = st.map.insert(old.clone(), fresh);
        rename_labels_rec(body, st, d + 1);
        match prev {
            Some(p) => {
                st.map.insert(old, p);
            }
            None => {
                st.map.remove(&old);
            }
        }
    } else {
        let prev = st.map.remove(label.as_str());
        rename_labels_rec(body, st, d + 1);
        if let Some(p) = prev {
            st.map.insert(label.clone(), p);
        }
    }
}
