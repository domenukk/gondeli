// SPDX-License-Identifier: MIT OR Apache-2.0
//! Display-only control-flow and pointer-expression cleanups shared by C11 and readable Rust:
//! 1. Redirect a loop-internal label whose body duplicates the `else` arm of a `while (true)`
//!    entry guard `if (v <op> k)` back to `continue` when `!cond` is proven on all label entries.
//! 2. Replace duplicated post-loop terminating exit tails inside a loop with `break`.
//! 3. Fold redundant post-loop exit-condition re-checks when the `else` arm collapses to the
//!    `then` arm under the loop's other exit equality `a == b`.
//! 4. Reassociate `(byte_ptr - k) + idx` -> `byte_ptr + (idx - k)` when `idx` is unsigned pointer
//!    width (avoiding before-the-start pointer arithmetic in C11).
//! 5. Fold `global + N * sizeof(S)` end-pointers on DWARF-typed `S[N]` globals (and uniquely
//!    typed layout-matched vtable globals) and drop goto-free unshadowed dead local stores.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{FastMap, FastSet, ProgramView};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, MAX_AST_DEPTH,
};
pub(crate) fn expr_struct_eq(a: &AstExpr, b: &AstExpr) -> bool {
    crate::ast_struct_opt::expr_struct_eq(a, b, 0)
}
use crate::display_ptr_opt::ast_within_depth;
use crate::display_refine::for_each_child_expr;
use crate::display_type_opt::collect_consistent_env;
use crate::strip_goto_const::{collect_decl_counts, has_any_goto, has_any_label};

const MAX_TAIL_STMTS: usize = 8;
const MAX_RECHECK_DEPTH: usize = 16;

/// Run shared display-only Wave-12 cleanups on `display_ast`.
pub(crate) fn run_display_w12_cleanups(func: &mut AstFunc, view: &ProgramView) {
    if !ast_within_depth(&func.body) {
        return;
    }
    let ptr_bits = view
        .default_space()
        .map_or(64u16, |s| u16::from(s.addr_bytes.max(1)) * 8);
    fold_loop_exit_tails(func);
    redirect_guarded_loop_labels(func);
    crate::display_w12_ptr::fold_redundant_post_loop_rechecks(func);
    crate::display_w12_ptr::fold_typed_global_array_end_ptrs(func, view, ptr_bits);
    drop_safe_dead_local_assigns(func);
}

/// Run [`crate::ast_bit_simplify::strip_flow_dead_assigns`] only on goto-free, label-free
/// functions whose hoisted `locals` are never shadowed (`decl_counts == 1`).
fn drop_safe_dead_local_assigns(func: &mut AstFunc) {
    if func.locals.is_empty() || has_any_goto(&func.body) || has_any_label(&func.body) {
        return;
    }
    let decl_counts = collect_decl_counts(func);
    if !func
        .locals
        .iter()
        .all(|l| decl_counts.get(&l.name).copied() == Some(1))
    {
        return;
    }
    if stmts_have_raw(&func.body, 0) {
        return;
    }
    crate::ast_bit_simplify::strip_flow_dead_assigns(func);
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let elig: BTreeSet<String> = func
        .locals
        .iter()
        .filter(|l| {
            l.name != "stack_frame"
                && !addr_taken.contains(&l.name)
                && !matches!(l.ty, AstType::Array { .. })
        })
        .map(|l| l.name.clone())
        .collect();
    if elig.is_empty() {
        return;
    }
    // `strip_flow_dead_assigns` conservatively fills `live = ALL` on `break` in a later loop;
    // in a goto-free, label-free function, walk backward in `O(N)` and drop any pure store to an
    // unshadowed local `v` inside `func.body[i]` when `v` has zero non-LHS reads in `body[i..]`.
    let mut reads = gndli_core::new_fast_map();
    for i in (0..func.body.len()).rev() {
        crate::display_ptr_opt::count_non_lhs_reads(
            core::slice::from_ref(&func.body[i]),
            &mut reads,
            0,
        );
        let dead: BTreeSet<String> = elig
            .iter()
            .filter(|n| reads.get(*n).copied().unwrap_or(0) == 0)
            .cloned()
            .collect();
        if !dead.is_empty() {
            drop_dead_pure_assigns_in_stmt(&mut func.body[i], &dead, 0);
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Duplicated post-loop terminating tail -> `break`
// ---------------------------------------------------------------------------

fn fold_loop_exit_tails(func: &mut AstFunc) {
    let addr_taken: BTreeSet<String> = crate::ast_simplify::collect_addr_taken(&func.body)
        .into_iter()
        .collect();
    fn rec(stmts: &mut [AstStmt], addr_taken: &BTreeSet<String>, d: usize) {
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
                    rec(then_body, addr_taken, d + 1);
                    if let Some(eb) = else_body {
                        rec(eb, addr_taken, d + 1);
                    }
                }
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::For { body, .. }
                | AstStmtKind::Block(body) => rec(body, addr_taken, d + 1),
                AstStmtKind::Switch { arms, default, .. } => {
                    for a in arms {
                        rec(&mut a.body, addr_taken, d + 1);
                    }
                    if let Some(df) = default {
                        rec(df, addr_taken, d + 1);
                    }
                }
                _ => {}
            }
        }
        let n = stmts.len();
        for i in 0..n.saturating_sub(1) {
            if !matches!(
                stmts[i].kind,
                AstStmtKind::While { .. } | AstStmtKind::DoWhile { .. } | AstStmtKind::For { .. }
            ) {
                continue;
            }
            let (head, tail) = stmts.split_at_mut(i + 1);
            if tail.len() < 2 || tail.len() > MAX_TAIL_STMTS || !is_simple_return_tail(tail) {
                continue;
            }
            let mut tail_vars = BTreeSet::new();
            for ts in tail.iter() {
                collect_stmt_vars(ts, &mut tail_vars, 0);
            }
            let init_shadows = matches!(
                &head[i].kind,
                AstStmtKind::For { init: Some(init_s), .. }
                    if stmts_declare_any(core::slice::from_ref(init_s), &tail_vars, 0)
                        || stmts_declare_any(core::slice::from_ref(init_s), addr_taken, 0)
            );
            if init_shadows {
                continue;
            }
            let body = match &mut head[i].kind {
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::For { body, .. } => body,
                _ => continue,
            };
            if stmts_declare_any(body, &tail_vars, 0) || stmts_declare_any(body, addr_taken, 0) {
                continue;
            }
            replace_tail_with_break(body, tail, 0);
        }
    }
    rec(&mut func.body, &addr_taken, 0);
}

fn is_simple_return_tail(tail: &[AstStmt]) -> bool {
    if !matches!(tail.last().map(|s| &s.kind), Some(AstStmtKind::Return(_))) {
        return false;
    }
    tail.iter().all(|s| {
        matches!(
            s.kind,
            AstStmtKind::Expr(_) | AstStmtKind::Assign { .. } | AstStmtKind::Return(_)
        ) && !stmt_has_raw(s)
    })
}

fn replace_tail_with_break(stmts: &mut Vec<AstStmt>, tail: &[AstStmt], d: usize) {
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
                replace_tail_with_break(then_body, tail, d + 1);
                if let Some(eb) = else_body {
                    replace_tail_with_break(eb, tail, d + 1);
                }
            }
            AstStmtKind::Block(inner) => replace_tail_with_break(inner, tail, d + 1),
            // Do not descend into inner loops or switches (`break` would target them instead).
            _ => {}
        }
    }
    let tl = tail.len();
    if stmts.len() >= tl && stmt_slices_eq(&stmts[stmts.len() - tl..], tail, 0) {
        let origin = stmts[stmts.len() - tl].origin_addr;
        stmts.truncate(stmts.len() - tl);
        stmts.push(AstStmt::new(AstStmtKind::Break, origin));
    }
}

// ---------------------------------------------------------------------------
// 2. Redirect `lbl:` duplicating `while (true) { if (v <op> k) ... else E }`
// ---------------------------------------------------------------------------

struct VarCmpGuard {
    var: String,
    op: AstBinaryOp,
    lit: u128,
    bits: u16,
    signed: bool,
}

impl VarCmpGuard {
    fn eval_const(&self, raw: u128) -> bool {
        let mask = gndli_ir::bit_mask(self.bits);
        let lv = raw & mask;
        let rv = self.lit & mask;
        if self.signed {
            let ls = gndli_ir::sext_u128(lv, self.bits);
            let rs = gndli_ir::sext_u128(rv, self.bits);
            match self.op {
                AstBinaryOp::Eq => ls == rs,
                AstBinaryOp::Ne => ls != rs,
                AstBinaryOp::Lt => ls < rs,
                AstBinaryOp::Le => ls <= rs,
                AstBinaryOp::Gt => ls > rs,
                AstBinaryOp::Ge => ls >= rs,
                _ => true,
            }
        } else {
            match self.op {
                AstBinaryOp::Eq => lv == rv,
                AstBinaryOp::Ne => lv != rv,
                AstBinaryOp::Lt => lv < rv,
                AstBinaryOp::Le => lv <= rv,
                AstBinaryOp::Gt => lv > rv,
                AstBinaryOp::Ge => lv >= rv,
                _ => true,
            }
        }
    }
}

fn match_var_cmp_guard(
    cond: &AstExpr,
    cenv: &FastMap<String, AstType>,
    decl_counts: &FastMap<String, usize>,
    addr_taken: &FastSet<String>,
) -> Option<VarCmpGuard> {
    let AstExprKind::Binary { op, lhs, rhs } = &cond.kind else {
        return None;
    };
    if !matches!(
        op,
        AstBinaryOp::Eq
            | AstBinaryOp::Ne
            | AstBinaryOp::Lt
            | AstBinaryOp::Le
            | AstBinaryOp::Gt
            | AstBinaryOp::Ge
    ) {
        return None;
    }
    let AstExprKind::Var(name) = &lhs.kind else {
        return None;
    };
    let AstExprKind::IntLit(lit) = rhs.kind else {
        return None;
    };
    if decl_counts.get(name).copied() != Some(1) || addr_taken.contains(name) {
        return None;
    }
    let Some(AstType::Int { bits, signed }) = cenv.get(name) else {
        return None;
    };
    if !matches!(*bits, 8 | 16 | 32 | 64) || lhs.ty != *cenv.get(name)? {
        return None;
    }
    let AstType::Int {
        bits: rb,
        signed: rs,
    } = rhs.ty
    else {
        return None;
    };
    if rb != *bits || rs != *signed {
        return None;
    }
    Some(VarCmpGuard {
        var: name.clone(),
        op: *op,
        lit,
        bits: *bits,
        signed: *signed,
    })
}

fn redirect_guarded_loop_labels(func: &mut AstFunc) {
    if !has_any_goto(&func.body) || stmts_have_raw(&func.body, 0) {
        return;
    }
    let cenv = collect_consistent_env(func);
    let decl_counts = collect_decl_counts(func);
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let mut all_gotos = BTreeMap::new();
    count_gotos(&func.body, &mut all_gotos, 0);
    for s in &mut func.body {
        let AstStmtKind::While { cond, body } = &mut s.kind else {
            continue;
        };
        if !matches!(cond.kind, AstExprKind::BoolLit(true)) || body.is_empty() {
            continue;
        }
        try_redirect_one_loop(body, &cenv, &decl_counts, &addr_taken, &all_gotos);
    }
}

fn try_redirect_one_loop(
    loop_body: &mut [AstStmt],
    cenv: &FastMap<String, AstType>,
    decl_counts: &FastMap<String, usize>,
    addr_taken: &FastSet<String>,
    all_gotos: &BTreeMap<String, usize>,
) {
    let mut loop_labels = BTreeSet::new();
    collect_labels(loop_body, &mut loop_labels, 0);
    if loop_labels.is_empty() {
        return;
    }
    let mut loop_gotos = BTreeMap::new();
    count_gotos(loop_body, &mut loop_gotos, 0);
    // Reject if any `goto` outside this loop jumps into a label inside this loop.
    for lbl in &loop_labels {
        if all_gotos.get(lbl).copied().unwrap_or(0) != loop_gotos.get(lbl).copied().unwrap_or(0) {
            return;
        }
    }
    let (first, after) = loop_body.split_at_mut(1);
    let AstStmtKind::If {
        cond,
        then_body,
        else_body: Some(else_body),
    } = &mut first[0].kind
    else {
        return;
    };
    let Some(guard) = match_var_cmp_guard(cond, cenv, decl_counts, addr_taken) else {
        return;
    };
    if has_any_label(else_body)
        || stmts_have_vardecl(else_body, 0)
        || stmts_write_var(else_body, &guard.var, 0)
        || stmts_write_var(after, &guard.var, 0)
    {
        return;
    }
    // Find a trailing `Label(target)` in `then_body` whose suffix matches `else_body` (allowing
    // a nested `[Label(sub), ...]` tail in `then_body` to match `[Goto(sub)]` in `else_body`).
    let mut found: Option<FoundLabel> = None;
    for (idx, st) in then_body.iter().enumerate().rev() {
        let AstStmtKind::Label(lbl) = &st.kind else {
            continue;
        };
        let suffix = &then_body[idx + 1..];
        if suffix.is_empty() || stmts_have_vardecl(suffix, 0) {
            continue;
        }
        let mut subs = Vec::new();
        if slices_eq_mod_label_tail(suffix, else_body, &mut subs, 0) {
            found = Some(FoundLabel {
                idx,
                name: lbl.clone(),
                subs,
            });
            break;
        }
    }
    let Some(FoundLabel {
        idx: lbl_idx,
        name: target_lbl,
        subs,
    }) = found
    else {
        return;
    };
    // Reject if `then_body[..lbl_idx]` declares any variable referenced in `suffix` (including
    // nested `subs`, preventing shadowing and undeclared vars on inline) or any `addr_taken`
    // local (preventing use-after-scope when `continue` exits `then_body`).
    let mut suffix_vars = BTreeSet::new();
    for st in &then_body[lbl_idx + 1..] {
        collect_stmt_vars(st, &mut suffix_vars, 0);
    }
    let at_set: BTreeSet<String> = addr_taken.iter().cloned().collect();
    if stmts_declare_any(&then_body[..lbl_idx], &suffix_vars, 0)
        || stmts_declare_any(&then_body[..lbl_idx], &at_set, 0)
    {
        return;
    }
    // Verify `target_lbl` is not targeted from inside an inner loop (where `continue` would bind
    // to the inner loop instead of the outer `while (true)`).
    if has_goto_in_inner_loop(then_body, &target_lbl, false, 0)
        || has_goto_in_inner_loop(else_body, &target_lbl, false, 0)
        || has_goto_in_inner_loop(after, &target_lbl, false, 0)
    {
        return;
    }
    // Every nested `sub` label inside `suffix` must terminate without falling off, and have NO
    // nested labels of its own, so we can safely inline it into `else_body` (if single-use) or
    // keep it right after `continue;`.
    for sub in &subs {
        if has_any_label(&sub.body) || !ast_slice_terminates(&sub.body) {
            return;
        }
    }
    // Soundness proof: every path from `then_body` entry into ANY label in `loop_labels` (or
    // falling out of `then_body`) must establish `!guard`, and NO post-label code writes `guard.var`.
    if !verify_then_establishes_false(then_body, &guard, &loop_labels, false, 0) {
        return;
    }
    // Rewrite: replace `then_body[lbl_idx..]` with `continue;` (plus any `sub` label that has
    // callers other than `else_body`), and replace every `goto target_lbl` in the loop with
    // `continue;`.
    let origin = then_body[lbl_idx].origin_addr;
    then_body.truncate(lbl_idx);
    if !ast_slice_terminates(then_body) {
        then_body.push(AstStmt::new(AstStmtKind::Continue, origin));
    }
    for sub in subs {
        let total = loop_gotos.get(&sub.name).copied().unwrap_or(0);
        let mut else_cnt = BTreeMap::new();
        count_gotos(else_body, &mut else_cnt, 0);
        let in_else = else_cnt.get(&sub.name).copied().unwrap_or(0);
        if total == 1 && in_else == 1 && inline_single_goto(else_body, &sub.name, &sub.body, 0) {
            continue;
        }
        then_body.push(AstStmt::new(AstStmtKind::Label(sub.name), origin));
        then_body.extend(sub.body);
    }
    replace_goto_with_continue(then_body, &target_lbl, 0);
    replace_goto_with_continue(else_body, &target_lbl, 0);
    replace_goto_with_continue(after, &target_lbl, 0);
}

struct FoundLabel {
    idx: usize,
    name: String,
    subs: Vec<SubLabelTail>,
}

struct SubLabelTail {
    name: String,
    body: Vec<AstStmt>,
}

fn slices_eq_mod_label_tail(
    a: &[AstStmt],
    b: &[AstStmt],
    subs: &mut Vec<SubLabelTail>,
    d: usize,
) -> bool {
    if d > MAX_RECHECK_DEPTH {
        return false;
    }
    let mut i = 0usize;
    while i < a.len() && i < b.len() {
        if let (AstStmtKind::Label(la), AstStmtKind::Goto(lb)) = (&a[i].kind, &b[i].kind)
            && la == lb
            && i + 1 == b.len()
        {
            subs.push(SubLabelTail {
                name: la.clone(),
                body: a[i + 1..].to_vec(),
            });
            return true;
        }
        if !stmt_eq_mod_label_tail(&a[i], &b[i], subs, d + 1) {
            return false;
        }
        i += 1;
    }
    i == a.len() && i == b.len()
}

fn stmt_eq_mod_label_tail(
    a: &AstStmt,
    b: &AstStmt,
    subs: &mut Vec<SubLabelTail>,
    d: usize,
) -> bool {
    if d > MAX_RECHECK_DEPTH {
        return false;
    }
    match (&a.kind, &b.kind) {
        (
            AstStmtKind::If {
                cond: ca,
                then_body: ta,
                else_body: ea,
            },
            AstStmtKind::If {
                cond: cb,
                then_body: tb,
                else_body: eb,
            },
        ) => {
            expr_struct_eq(ca, cb)
                && slices_eq_mod_label_tail(ta, tb, subs, d + 1)
                && match (ea, eb) {
                    (None, None) => true,
                    (Some(x), Some(y)) => slices_eq_mod_label_tail(x, y, subs, d + 1),
                    _ => false,
                }
        }
        (AstStmtKind::Assign { lhs: la, rhs: ra }, AstStmtKind::Assign { lhs: lb, rhs: rb }) => {
            expr_struct_eq(la, lb) && expr_struct_eq(ra, rb)
        }
        (AstStmtKind::Expr(ea), AstStmtKind::Expr(eb)) => expr_struct_eq(ea, eb),
        (AstStmtKind::Goto(la), AstStmtKind::Goto(lb)) => la == lb,
        (AstStmtKind::Break, AstStmtKind::Break)
        | (AstStmtKind::Continue, AstStmtKind::Continue)
        | (AstStmtKind::Return(None), AstStmtKind::Return(None)) => true,
        (AstStmtKind::Return(Some(ea)), AstStmtKind::Return(Some(eb))) => expr_struct_eq(ea, eb),
        _ => false,
    }
}

/// Verify that every path in `stmts` (starting with `known_false` = whether `!guard` is known to
/// hold) only jumps to `loop_labels`, reaches a `Label`, or falls off the end when `!guard` holds,
/// AND that no code reachable after any `Label` ever writes `guard.var`.
fn verify_then_establishes_false(
    stmts: &[AstStmt],
    guard: &VarCmpGuard,
    loop_labels: &BTreeSet<String>,
    known_false: bool,
    d: usize,
) -> bool {
    verify_seq_guard(stmts, guard, loop_labels, Some(known_false), d)
        .is_some_and(|out| out.is_none_or(|kf| kf))
}

/// Returns `None` on verification failure, `Some(None)` if control cannot fall through, or
/// `Some(Some(kf))` if control can fall through with `known_false == kf`.
fn verify_seq_guard(
    stmts: &[AstStmt],
    guard: &VarCmpGuard,
    loop_labels: &BTreeSet<String>,
    mut state: Option<bool>,
    d: usize,
) -> Option<Option<bool>> {
    if d > MAX_AST_DEPTH {
        return None;
    }
    let mut after_label = false;
    for s in stmts {
        if let AstStmtKind::Label(_) = &s.kind {
            // Fallthrough into a label must already have `!guard`.
            if state == Some(false) {
                return None;
            }
            after_label = true;
            state = Some(true);
            continue;
        }
        if after_label {
            if stmts_write_var(core::slice::from_ref(s), &guard.var, 0) {
                return None;
            }
            state = if ast_slice_terminates(core::slice::from_ref(s)) {
                None
            } else {
                Some(true)
            };
            continue;
        }
        let Some(kf) = state else {
            // Unreachable before a label: if `s` contains a nested label, it can become reachable
            // via `goto` (and potentially fall through), so verify it never writes `guard.var`.
            if has_any_label(core::slice::from_ref(s)) {
                if stmts_write_var(core::slice::from_ref(s), &guard.var, 0) {
                    return None;
                }
                after_label = true;
                state = Some(true);
            }
            continue;
        };
        match &s.kind {
            AstStmtKind::Assign { lhs, rhs } => {
                if matches!(&lhs.kind, AstExprKind::Var(n) if n == &guard.var) {
                    let guard_ty = AstType::Int {
                        bits: guard.bits,
                        signed: guard.signed,
                    };
                    // Both `print_c` and `print_rs` format an `Assign` RHS `IntLit` using `lhs.ty`
                    // without sign-extending from a narrower `rhs.ty`; reject narrower `rhs.ty`
                    // and accept wider `rhs.ty` only when `v` already fits in `guard.bits` (e.g.
                    // `IntLit(0, u64)` assigned to a narrowed `i32` local).
                    state = Some(match (&rhs.kind, &rhs.ty) {
                        (AstExprKind::IntLit(v), AstType::Int { bits: rb, .. })
                            if lhs.ty == guard_ty
                                && (*rb == guard.bits
                                    || (*rb > guard.bits
                                        && *v <= gndli_ir::bit_mask(guard.bits))) =>
                        {
                            !guard.eval_const(*v & gndli_ir::bit_mask(guard.bits))
                        }
                        _ => false,
                    });
                }
            }
            AstStmtKind::VarDecl { var, .. } => {
                if var.name == guard.var {
                    return None;
                }
            }
            AstStmtKind::Goto(lbl) => {
                if loop_labels.contains(lbl) && !kf {
                    return None;
                }
                state = None;
            }
            AstStmtKind::Return(_) | AstStmtKind::Break | AstStmtKind::Continue => {
                state = None;
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                let to = verify_seq_guard(then_body, guard, loop_labels, Some(kf), d + 1)?;
                let eo = match else_body {
                    Some(eb) => verify_seq_guard(eb, guard, loop_labels, Some(kf), d + 1)?,
                    None => Some(kf),
                };
                state = match (to, eo) {
                    (None, None) => None,
                    (Some(x), None) | (None, Some(x)) => Some(x),
                    (Some(x), Some(y)) => Some(x && y),
                };
            }
            AstStmtKind::Block(inner) => {
                state = verify_seq_guard(inner, guard, loop_labels, Some(kf), d + 1)?;
            }
            AstStmtKind::While { .. }
            | AstStmtKind::DoWhile { .. }
            | AstStmtKind::For { .. }
            | AstStmtKind::Switch { .. } => {
                if has_any_label(core::slice::from_ref(s)) || has_any_goto(core::slice::from_ref(s))
                {
                    return None;
                }
                if stmts_write_var(core::slice::from_ref(s), &guard.var, 0) {
                    state = Some(false);
                }
            }
            AstStmtKind::Expr(_) | AstStmtKind::Comment(_) | AstStmtKind::Label(_) => {}
        }
    }
    Some(state)
}

fn has_goto_in_inner_loop(stmts: &[AstStmt], target: &str, in_loop: bool, d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return true;
    }
    stmts.iter().any(|s| match &s.kind {
        AstStmtKind::Goto(l) => in_loop && l == target,
        AstStmtKind::If {
            then_body,
            else_body,
            ..
        } => {
            has_goto_in_inner_loop(then_body, target, in_loop, d + 1)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| has_goto_in_inner_loop(eb, target, in_loop, d + 1))
        }
        AstStmtKind::Block(b) => has_goto_in_inner_loop(b, target, in_loop, d + 1),
        AstStmtKind::While { body, .. } | AstStmtKind::DoWhile { body, .. } => {
            has_goto_in_inner_loop(body, target, true, d + 1)
        }
        AstStmtKind::For {
            init, step, body, ..
        } => {
            init.as_deref().is_some_and(|i| {
                has_goto_in_inner_loop(core::slice::from_ref(i), target, true, d + 1)
            }) || step.as_deref().is_some_and(|st| {
                has_goto_in_inner_loop(core::slice::from_ref(st), target, true, d + 1)
            }) || has_goto_in_inner_loop(body, target, true, d + 1)
        }
        AstStmtKind::Switch { arms, default, .. } => {
            arms.iter()
                .any(|a| has_goto_in_inner_loop(&a.body, target, in_loop, d + 1))
                || default
                    .as_deref()
                    .is_some_and(|df| has_goto_in_inner_loop(df, target, in_loop, d + 1))
        }
        _ => false,
    })
}

fn replace_goto_with_continue(stmts: &mut [AstStmt], target: &str, d: usize) {
    if d > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::Goto(l) if l == target => s.kind = AstStmtKind::Continue,
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                replace_goto_with_continue(then_body, target, d + 1);
                if let Some(eb) = else_body {
                    replace_goto_with_continue(eb, target, d + 1);
                }
            }
            AstStmtKind::Block(b) => replace_goto_with_continue(b, target, d + 1),
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    replace_goto_with_continue(&mut a.body, target, d + 1);
                }
                if let Some(df) = default {
                    replace_goto_with_continue(df, target, d + 1);
                }
            }
            _ => {}
        }
    }
}

fn inline_single_goto(stmts: &mut Vec<AstStmt>, target: &str, body: &[AstStmt], d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return false;
    }
    if let Some(pos) = stmts
        .iter()
        .position(|s| matches!(&s.kind, AstStmtKind::Goto(l) if l == target))
    {
        stmts.splice(pos..=pos, body.iter().cloned());
        return true;
    }
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                if inline_single_goto(then_body, target, body, d + 1) {
                    return true;
                }
                if let Some(eb) = else_body
                    && inline_single_goto(eb, target, body, d + 1)
                {
                    return true;
                }
            }
            AstStmtKind::Block(b) => {
                if inline_single_goto(b, target, body, d + 1) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Shared AST utilities
// ---------------------------------------------------------------------------

pub(crate) fn ast_slice_terminates(stmts: &[AstStmt]) -> bool {
    matches!(
        stmts.last().map(|s| &s.kind),
        Some(
            AstStmtKind::Return(_)
                | AstStmtKind::Break
                | AstStmtKind::Continue
                | AstStmtKind::Goto(_)
        )
    )
}

fn stmt_slices_eq(a: &[AstStmt], b: &[AstStmt], d: usize) -> bool {
    if d > MAX_RECHECK_DEPTH || a.len() != b.len() {
        return false;
    }
    a.iter()
        .zip(b.iter())
        .all(|(x, y)| match (&x.kind, &y.kind) {
            (AstStmtKind::Expr(ea), AstStmtKind::Expr(eb)) => expr_struct_eq(ea, eb),
            (
                AstStmtKind::Assign { lhs: la, rhs: ra },
                AstStmtKind::Assign { lhs: lb, rhs: rb },
            ) => expr_struct_eq(la, lb) && expr_struct_eq(ra, rb),
            (AstStmtKind::Return(None), AstStmtKind::Return(None)) => true,
            (AstStmtKind::Return(Some(ea)), AstStmtKind::Return(Some(eb))) => {
                expr_struct_eq(ea, eb)
            }
            _ => false,
        })
}

pub(crate) fn is_readonly_nonfloat_expr(e: &AstExpr, d: usize) -> bool {
    if d > MAX_AST_DEPTH || matches!(e.ty, AstType::Float { .. }) {
        return false;
    }
    match &e.kind {
        AstExprKind::Call { .. } | AstExprKind::Raw(_) | AstExprKind::FloatLit { .. } => false,
        AstExprKind::Binary {
            op: AstBinaryOp::Div | AstBinaryOp::Rem,
            ..
        } => false,
        _ => {
            let mut ok = true;
            for_each_child_expr(e, &mut |c| {
                if ok && !is_readonly_nonfloat_expr(c, d + 1) {
                    ok = false;
                }
            });
            ok
        }
    }
}

fn expr_has_raw(e: &AstExpr, d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return true;
    }
    if matches!(e.kind, AstExprKind::Raw(_)) {
        return true;
    }
    let mut hit = false;
    for_each_child_expr(e, &mut |c| {
        if !hit && expr_has_raw(c, d + 1) {
            hit = true;
        }
    });
    hit
}

fn stmt_has_raw(s: &AstStmt) -> bool {
    let mut hit = false;
    crate::display_refine::walk_stmt_exprs(core::slice::from_ref(s), 0, &mut |e| {
        if !hit && expr_has_raw(e, 0) {
            hit = true;
        }
    });
    hit
}

pub(crate) fn stmts_have_raw(stmts: &[AstStmt], d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return true;
    }
    let mut hit = false;
    crate::display_refine::walk_stmt_exprs(stmts, d, &mut |e| {
        if !hit && expr_has_raw(e, 0) {
            hit = true;
        }
    });
    hit
}

pub(crate) fn collect_expr_vars(e: &AstExpr, out: &mut BTreeSet<String>, d: usize) {
    if d > MAX_AST_DEPTH {
        return;
    }
    if let AstExprKind::Var(n) = &e.kind {
        out.insert(n.clone());
    }
    for_each_child_expr(e, &mut |c| collect_expr_vars(c, out, d + 1));
}

fn collect_stmt_vars(s: &AstStmt, out: &mut BTreeSet<String>, d: usize) {
    crate::display_refine::walk_stmt_exprs(core::slice::from_ref(s), d, &mut |e| {
        collect_expr_vars(e, out, 0);
    });
}

fn stmts_declare_any(stmts: &[AstStmt], names: &BTreeSet<String>, d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return true;
    }
    let mut hit = false;
    crate::display_refine::walk_stmts(stmts, d, &mut |s| {
        if let AstStmtKind::VarDecl { var, .. } = &s.kind
            && names.contains(&var.name)
        {
            hit = true;
        }
    });
    hit
}

pub(crate) fn stmts_have_vardecl(stmts: &[AstStmt], d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return true;
    }
    let mut hit = false;
    crate::display_refine::walk_stmts(stmts, d, &mut |s| {
        if matches!(s.kind, AstStmtKind::VarDecl { .. }) {
            hit = true;
        }
    });
    hit
}

pub(crate) fn stmts_write_var(stmts: &[AstStmt], name: &str, d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return true;
    }
    let mut hit = false;
    crate::display_refine::walk_stmts(stmts, d, &mut |s| match &s.kind {
        AstStmtKind::Assign { lhs, .. } if matches!(&lhs.kind, AstExprKind::Var(n) if n == name) => {
            hit = true;
        }
        AstStmtKind::VarDecl { var, .. } if var.name == name => {
            hit = true;
        }
        _ => {}
    });
    hit
}

fn collect_labels(stmts: &[AstStmt], out: &mut BTreeSet<String>, d: usize) {
    crate::display_refine::walk_stmts(stmts, d, &mut |s| {
        if let AstStmtKind::Label(l) = &s.kind {
            out.insert(l.clone());
        }
    });
}

fn count_gotos(stmts: &[AstStmt], out: &mut BTreeMap<String, usize>, d: usize) {
    crate::display_refine::walk_stmts(stmts, d, &mut |s| {
        if let AstStmtKind::Goto(l) = &s.kind {
            *out.entry(l.clone()).or_insert(0) += 1;
        }
    });
}

fn drop_dead_pure_assigns_in_vec(stmts: &mut Vec<AstStmt>, dead: &BTreeSet<String>, d: usize) {
    if d > MAX_AST_DEPTH {
        return;
    }
    stmts.retain(|s| {
        !matches!(&s.kind, AstStmtKind::Assign { lhs, rhs }
            if matches!(&lhs.kind, AstExprKind::Var(n) if dead.contains(n)) && rhs.is_pure())
    });
    for s in stmts {
        drop_dead_pure_assigns_in_stmt(s, dead, d + 1);
    }
}

fn drop_dead_pure_assigns_in_stmt(s: &mut AstStmt, dead: &BTreeSet<String>, d: usize) {
    if d > MAX_AST_DEPTH {
        return;
    }
    match &mut s.kind {
        AstStmtKind::If {
            then_body,
            else_body,
            ..
        } => {
            drop_dead_pure_assigns_in_vec(then_body, dead, d + 1);
            if let Some(eb) = else_body {
                drop_dead_pure_assigns_in_vec(eb, dead, d + 1);
            }
        }
        AstStmtKind::While { body, .. }
        | AstStmtKind::DoWhile { body, .. }
        | AstStmtKind::For { body, .. }
        | AstStmtKind::Block(body) => drop_dead_pure_assigns_in_vec(body, dead, d + 1),
        AstStmtKind::Switch { arms, default, .. } => {
            for a in arms {
                drop_dead_pure_assigns_in_vec(&mut a.body, dead, d + 1);
            }
            if let Some(df) = default {
                drop_dead_pure_assigns_in_vec(df, dead, d + 1);
            }
        }
        _ => {}
    }
}
