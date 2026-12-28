// SPDX-License-Identifier: MIT OR Apache-2.0
//! Inductive monotone loop-bound seeding for [`crate::print_rs_bounds`].

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstType};
use crate::print_rs::{RsCtx, is_rs_int, is_rs_ptr, rs_int_bits_signed};
use crate::print_rs_bounds::{RsRangeState, URange, rs_stmts_terminate, var_unsigned_bits};
use crate::print_rs_bounds_inv::unsigned_bits_ctx;
use crate::rust_goto_lower::RsStmt;

/// Seed sound inductive bounds for simple single-step monotone counters entering a loop
/// (e.g. `i = 0; loop { ... if i == N { break; } i = i + 1; }` -> `i in [0, N]`, or
/// `n = 10; loop { ... if n == 1 { break; } n = n - 1; }` -> `n in [1, 10]`).
pub(crate) fn seed_monotone_loop_bounds(
    pre: &RsRangeState,
    body: &[RsStmt],
    while_cond: Option<&AstExpr>,
    do_cond: Option<&AstExpr>,
    loop_lbl: Option<&str>,
    ctx: &RsCtx<'_>,
    out: &mut RsRangeState,
) {
    let has_cont = has_matching_continue(body, loop_lbl, 0);
    let mods = crate::print_rs_prec::collect_mutated_rs_vars(body, ctx.env);
    // Secondary lockstep induction variables (name, c0, w, step_idx, is_add, step) that have a
    // single top-level step and no direct exit guard of their own; seeded once a primary counter
    // proves a finite trip-count upper bound in the same continue-free tail.
    struct SecondaryIv {
        name: String,
        c0: u128,
        w: u16,
        step_idx: usize,
        is_add: bool,
        step: u128,
    }
    let mut secondaries: Vec<SecondaryIv> = Vec::new();
    #[derive(Clone, Copy)]
    struct TripBound {
        max_back_edges: u128,
        tail_start: usize,
    }
    let mut trip_bound: Option<TripBound> = None;
    let record_trip = |tb: &mut Option<TripBound>, back_edges: u128, step_idx: usize| {
        if has_matching_continue(&body[step_idx..], loop_lbl, 0) {
            return;
        }
        let tail_start = if !has_cont {
            0
        } else if let Some(cont_end) = last_matching_continue_idx(body, loop_lbl)
            && step_idx > cont_end
        {
            cont_end + 1
        } else {
            return;
        };
        let replace = tb.is_none_or(|prev| {
            back_edges < prev.max_back_edges
                || (back_edges == prev.max_back_edges && tail_start < prev.tail_start)
        });
        if replace {
            *tb = Some(TripBound {
                max_back_edges: back_edges,
                tail_start,
            });
        }
    };
    for (name, &init_r) in &pre.ranges {
        if init_r.lo != init_r.hi || ctx.addr_taken.contains(name) {
            continue;
        }
        let Some(ty) = ctx.env.get(name) else {
            continue;
        };
        let Some(w) = unsigned_bits_ctx(ty, ctx).filter(|&b| (8..=64).contains(&b)) else {
            continue;
        };
        let mask = gndli_ir::bit_mask(w);
        let c0 = init_r.lo;
        let mut total_assigns = 0usize;
        count_assigns(body, name, &mut total_assigns, 0);
        if total_assigns != 1 {
            // Also seed multi-site guarded countdowns (`v = c0; ...` where every write to `v` is
            // `t = v as u32; v = (t - 1) as u64; ... if t == 1 { return; }` or `if v == 1 { return; } v = v - 1;`).
            if total_assigns >= 2
                && c0 >= 1
                && c0 <= mask.min(u128::from(u32::MAX))
                && while_cond.is_none()
                && do_cond.is_none()
                && is_guarded_unit_countdown(body, name, w, loop_lbl, ctx, 0)
            {
                out.set_range(name, URange { lo: 1, hi: c0 }, w);
            }
            continue;
        }
        struct StepInfo {
            assign_idx: usize,
            is_add: bool,
            step: u128,
        }
        // Match either `name = name +/- step` directly or `let t = name +/- step; ... name = t;`
        // (with no intervening assignment to `t` and a single write to `t` in the loop body).
        let mut step_info: Option<StepInfo> = None;
        for (idx, s) in body.iter().enumerate() {
            if let RsStmt::Assign { lhs, rhs } = s
                && matches!(&lhs.kind, AstExprKind::Var(n) if n == name)
            {
                if let Some(ms) = match_var_step(rhs, name, w, mask, ctx) {
                    step_info = Some(StepInfo {
                        assign_idx: idx,
                        is_add: ms.is_add,
                        step: ms.step,
                    });
                    break;
                }
                if let AstExprKind::Var(tmp) = &rhs.kind
                    && !ctx.addr_taken.contains(tmp)
                    && ctx
                        .env
                        .get(tmp)
                        .and_then(|t| unsigned_bits_ctx(t, ctx))
                        .is_some_and(|tw| tw == w)
                    && let Some(ts) = find_single_temp_step(body, idx, tmp, name, w, mask, ctx)
                {
                    let mut tmp_assigns = 0usize;
                    count_assigns(body, tmp, &mut tmp_assigns, 0);
                    let mut tmp_decls = 0usize;
                    count_vardecls(body, tmp, &mut tmp_decls, 0);
                    if tmp_assigns + tmp_decls == 1
                        && !has_matching_continue(&body[..idx], loop_lbl, 0)
                    {
                        step_info = Some(StepInfo {
                            assign_idx: idx,
                            is_add: ts.is_add,
                            step: ts.step,
                        });
                        break;
                    }
                }
            }
        }
        let Some(StepInfo {
            assign_idx: step_idx,
            is_add,
            step,
        }) = step_info
        else {
            continue;
        };
        // Find an unconditional top-level exit `if name == c1 { break/return }`,
        // `if name >= c1 { break/return }`, `if name + step == c1 { break/return }`,
        // or a `while name != c1` / `while name < c1` / `do { ... } while name != c1` condition.
        // Note: `continue` is safe when the exit strictly dominates `step_idx` (`before_step`),
        // because any `continue` before `step_idx` leaves `name` unchanged and any `continue`
        // after `step_idx` jumps back to the loop header where the exit check runs again.
        struct ConstExit {
            val: u128,
            before_step: bool,
            is_exact_eq: bool,
            shifted_by_step: bool,
        }
        let mut exit_val: Option<ConstExit> = None;
        if let Some(wc) = while_cond {
            if let Some(c1) = match_var_cmp_const(wc, AstBinaryOp::Ne, name, w, ctx) {
                exit_val = Some(ConstExit {
                    val: c1,
                    before_step: true,
                    is_exact_eq: true,
                    shifted_by_step: false,
                });
            } else if is_add
                && let Some(c1) = match_var_cmp_const(wc, AstBinaryOp::Lt, name, w, ctx)
                && !has_cont
            {
                exit_val = Some(ConstExit {
                    val: c1,
                    before_step: true,
                    is_exact_eq: false,
                    shifted_by_step: false,
                });
            }
        }
        if exit_val.is_none()
            && !has_cont
            && let Some(dc) = do_cond
            && let Some(c1) = match_var_cmp_const(dc, AstBinaryOp::Ne, name, w, ctx)
        {
            exit_val = Some(ConstExit {
                val: c1,
                before_step: false,
                is_exact_eq: true,
                shifted_by_step: false,
            });
        }
        if exit_val.is_none() {
            for (idx, s) in body.iter().enumerate() {
                if let RsStmt::If {
                    cond,
                    then_body,
                    else_body: None,
                } = s
                    && rs_stmts_terminate(then_body)
                {
                    let before = idx < step_idx;
                    if !before && has_cont {
                        continue;
                    }
                    if let Some(c1) = match_var_cmp_const(cond, AstBinaryOp::Eq, name, w, ctx) {
                        exit_val = Some(ConstExit {
                            val: c1,
                            before_step: before,
                            is_exact_eq: true,
                            shifted_by_step: false,
                        });
                        break;
                    }
                    if is_add
                        && before
                        && let Some(c1) = match_var_plus_const_eq(cond, name, step, w, ctx)
                    {
                        exit_val = Some(ConstExit {
                            val: c1,
                            before_step: true,
                            is_exact_eq: true,
                            shifted_by_step: true,
                        });
                        break;
                    }
                    if is_add
                        && before
                        && let Some(c1) = match_var_cmp_const(cond, AstBinaryOp::Ge, name, w, ctx)
                    {
                        exit_val = Some(ConstExit {
                            val: c1,
                            before_step: true,
                            is_exact_eq: false,
                            shifted_by_step: false,
                        });
                        break;
                    }
                }
            }
        }
        if let Some(ConstExit {
            val: c1,
            before_step,
            is_exact_eq,
            shifted_by_step,
        }) = exit_val
        {
            if is_add {
                if shifted_by_step {
                    if c1 >= c0 + step && c1 <= mask && (c1 - c0) % step == 0 {
                        record_trip(&mut trip_bound, (c1 - c0) / step - 1, step_idx);
                        out.set_range(
                            name,
                            URange {
                                lo: c0,
                                hi: c1 - step,
                            },
                            w,
                        );
                    }
                } else if is_exact_eq {
                    let add_ok = if before_step { c1 >= c0 } else { c1 > c0 };
                    if add_ok && c1 <= mask && (c1 - c0) % step == 0 {
                        let hi = if before_step { c1 } else { c1 - step };
                        let back_edges = (c1 - c0) / step - u128::from(!before_step);
                        record_trip(&mut trip_bound, back_edges, step_idx);
                        out.set_range(name, URange { lo: c0, hi }, w);
                    }
                } else if before_step && c1 >= c0 {
                    let hi = c1.saturating_add(step - 1);
                    if hi <= mask {
                        out.set_range(name, URange { lo: c0, hi }, w);
                    }
                }
            } else if is_exact_eq {
                let sub_ok = if before_step { c1 <= c0 } else { c1 < c0 };
                if sub_ok && (c0 - c1) % step == 0 {
                    let lo = if before_step { c1 } else { c1 + step };
                    out.set_range(name, URange { lo, hi: c0 }, w);
                }
            }
            continue;
        }
        // Symbolic single-step upper bound (`i = 0; while i != n / i < n { ... i += 1; }` or
        // `if i == n { break; }` with loop-invariant `n`): record `n >= i` (and `i <= n.hi`).
        if is_add && step == 1 && c0 == 0 {
            let mut sym_bound: Option<String> = None;
            if let Some(wc) = while_cond {
                sym_bound = match_var_cmp_var(wc, AstBinaryOp::Ne, name, w, ctx)
                    .or_else(|| match_var_cmp_var(wc, AstBinaryOp::Lt, name, w, ctx));
            }
            if sym_bound.is_none() {
                for s in &body[..step_idx] {
                    if let RsStmt::If {
                        cond,
                        then_body,
                        else_body: None,
                    } = s
                        && rs_stmts_terminate(then_body)
                    {
                        sym_bound = match_var_cmp_var(cond, AstBinaryOp::Eq, name, w, ctx)
                            .or_else(|| match_var_cmp_var(cond, AstBinaryOp::Ge, name, w, ctx));
                        if sym_bound.is_some() {
                            break;
                        }
                    }
                }
            }
            if let Some(bn) = sym_bound
                && bn != *name
                && !mods.contains(&bn)
                && !ctx.addr_taken.contains(&bn)
                && {
                    let mut bd = 0usize;
                    count_vardecls(body, &bn, &mut bd, 0);
                    bd == 0
                }
            {
                out.ge.insert((bn.clone(), name.clone()));
                if let Some(&br) = pre.ranges.get(&bn) {
                    out.tighten_hi(name, br.hi, w);
                }
            }
            continue;
        }
        secondaries.push(SecondaryIv {
            name: name.clone(),
            c0,
            w,
            step_idx,
            is_add,
            step,
        });
    }
    if let Some(TripBound {
        max_back_edges,
        tail_start,
    }) = trip_bound
        && !has_matching_continue(&body[tail_start..], loop_lbl, 0)
    {
        for iv in secondaries {
            if iv.step_idx < tail_start || out.ranges.contains_key(&iv.name) {
                continue;
            }
            let mask = gndli_ir::bit_mask(iv.w);
            let Some(delta) = max_back_edges.checked_mul(iv.step) else {
                continue;
            };
            if iv.is_add {
                if let Some(hi) = iv.c0.checked_add(delta)
                    && hi <= mask
                {
                    out.set_range(&iv.name, URange { lo: iv.c0, hi }, iv.w);
                }
            } else if iv.c0 >= delta {
                out.set_range(
                    &iv.name,
                    URange {
                        lo: iv.c0 - delta,
                        hi: iv.c0,
                    },
                    iv.w,
                );
            }
        }
    }
    crate::print_rs_bounds_inv::seed_inductive_loop_bounds(
        pre, body, while_cond, do_cond, loop_lbl, ctx, out,
    );
}

/// Seed secondary lockstep induction variables inside a `for i in start..end` loop whose maximum
/// number of back-edges (`max_iters - 1`) is statically bounded.
/// Also handles `continue` safely because each iteration executes a single-assignment
/// `v = v +/- step` at most once (so `v` advances by at most `max_back_edges * step` before the
/// final iteration begins).
pub(crate) fn seed_for_range_secondaries(
    pre: &RsRangeState,
    body: &[RsStmt],
    max_back_edges: u128,
    ctx: &RsCtx<'_>,
    out: &mut RsRangeState,
) {
    for (name, &init_r) in &pre.ranges {
        if init_r.lo != init_r.hi || ctx.addr_taken.contains(name) || out.ranges.contains_key(name)
        {
            continue;
        }
        let Some(ty) = ctx.env.get(name) else {
            continue;
        };
        let Some(w) = unsigned_bits_ctx(ty, ctx).filter(|&b| (8..=64).contains(&b)) else {
            continue;
        };
        let mask = gndli_ir::bit_mask(w);
        let mut total_assigns = 0usize;
        count_assigns(body, name, &mut total_assigns, 0);
        if total_assigns != 1 {
            continue;
        }
        let Some(ms) = body.iter().find_map(|s| match s {
            RsStmt::Assign { lhs, rhs }
                if matches!(&lhs.kind, AstExprKind::Var(n) if n == name) =>
            {
                match_var_step(rhs, name, w, mask, ctx)
            }
            _ => None,
        }) else {
            continue;
        };
        let Some(delta) = max_back_edges.checked_mul(ms.step) else {
            continue;
        };
        let c0 = init_r.lo;
        if ms.is_add {
            if let Some(hi) = c0.checked_add(delta)
                && hi <= mask
            {
                out.set_range(name, URange { lo: c0, hi }, w);
            }
        } else if c0 >= delta {
            out.set_range(
                name,
                URange {
                    lo: c0 - delta,
                    hi: c0,
                },
                w,
            );
        }
    }
}

fn last_matching_continue_idx(body: &[RsStmt], loop_lbl: Option<&str>) -> Option<usize> {
    body.iter().enumerate().rev().find_map(|(i, s)| {
        has_matching_continue(core::slice::from_ref(s), loop_lbl, 0).then_some(i)
    })
}

fn match_var_plus_const_eq(
    e: &AstExpr,
    name: &str,
    step: u128,
    w: u16,
    ctx: &RsCtx<'_>,
) -> Option<u128> {
    let AstExprKind::Binary {
        op: AstBinaryOp::Eq,
        lhs,
        rhs,
    } = &e.kind
    else {
        return None;
    };
    let mask = gndli_ir::bit_mask(w);
    let check = |add_e: &AstExpr, lit_e: &AstExpr| -> Option<u128> {
        let AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs: al,
            rhs: ar,
        } = &add_e.kind
        else {
            return None;
        };
        let is_var_step = matches!(&al.kind, AstExprKind::Var(n) if n == name && var_unsigned_bits(n, al, ctx) == Some(w))
            && matches!(ar.kind, AstExprKind::IntLit(k) if k == step);
        if is_var_step
            && let AstExprKind::IntLit(v) = lit_e.kind
            && v <= mask
        {
            Some(v)
        } else {
            None
        }
    };
    check(lhs, rhs).or_else(|| check(rhs, lhs))
}

fn match_var_cmp_var(
    e: &AstExpr,
    want_op: AstBinaryOp,
    name: &str,
    w: u16,
    ctx: &RsCtx<'_>,
) -> Option<String> {
    let AstExprKind::Binary { op, lhs, rhs } = &e.kind else {
        return None;
    };
    let op_ty = crate::print_rs_expr::common_bin_ty(lhs, rhs, &AstType::Bool, ctx);
    if !matches!(
        op_ty,
        AstType::Int { signed: false, .. } | AstType::Unknown { .. }
    ) || rs_int_bits_signed(&op_ty).0 != w
    {
        return None;
    }
    if *op == want_op
        && matches!(&lhs.kind, AstExprKind::Var(n) if n == name && var_unsigned_bits(n, lhs, ctx) == Some(w))
        && let AstExprKind::Var(bn) = &rhs.kind
        && var_unsigned_bits(bn, rhs, ctx) == Some(w)
    {
        return Some(bn.clone());
    }
    let flipped = match want_op {
        AstBinaryOp::Eq => AstBinaryOp::Eq,
        AstBinaryOp::Ne => AstBinaryOp::Ne,
        AstBinaryOp::Lt => AstBinaryOp::Gt,
        AstBinaryOp::Ge => AstBinaryOp::Le,
        _ => return None,
    };
    if *op == flipped
        && matches!(&rhs.kind, AstExprKind::Var(n) if n == name && var_unsigned_bits(n, rhs, ctx) == Some(w))
        && let AstExprKind::Var(bn) = &lhs.kind
        && var_unsigned_bits(bn, lhs, ctx) == Some(w)
    {
        return Some(bn.clone());
    }
    None
}

fn match_var_cmp_const(
    e: &AstExpr,
    want_op: AstBinaryOp,
    name: &str,
    w: u16,
    ctx: &RsCtx<'_>,
) -> Option<u128> {
    let AstExprKind::Binary { op, lhs, rhs } = &e.kind else {
        return None;
    };
    let op_ty = crate::print_rs_expr::common_bin_ty(lhs, rhs, &AstType::Bool, ctx);
    if !matches!(
        op_ty,
        AstType::Int { signed: false, .. } | AstType::Unknown { .. }
    ) || rs_int_bits_signed(&op_ty).0 != w
    {
        return None;
    }
    let mask = gndli_ir::bit_mask(w);
    let check_pair = |ve: &AstExpr, le: &AstExpr, expected_op: AstBinaryOp| -> Option<u128> {
        if *op == expected_op
            && matches!(&ve.kind, AstExprKind::Var(n) if n == name)
            && var_unsigned_bits(name, ve, ctx) == Some(w)
            && let AstExprKind::IntLit(v) = le.kind
            && v <= mask
        {
            Some(v)
        } else {
            None
        }
    };
    let flipped = match want_op {
        AstBinaryOp::Lt => AstBinaryOp::Gt,
        AstBinaryOp::Le => AstBinaryOp::Ge,
        AstBinaryOp::Gt => AstBinaryOp::Lt,
        AstBinaryOp::Ge => AstBinaryOp::Le,
        other => other,
    };
    check_pair(lhs, rhs, want_op).or_else(|| check_pair(rhs, lhs, flipped))
}

struct MatchedStep {
    is_add: bool,
    step: u128,
}

fn match_var_step(
    rhs: &AstExpr,
    name: &str,
    w: u16,
    mask: u128,
    ctx: &RsCtx<'_>,
) -> Option<MatchedStep> {
    let AstExprKind::Binary {
        op,
        lhs: rl,
        rhs: rr,
    } = &rhs.kind
    else {
        return None;
    };
    if matches!(op, AstBinaryOp::Add | AstBinaryOp::Sub)
        && unsigned_bits_ctx(&rhs.ty, ctx).is_some_and(|rw| rw == w)
        && matches!(&rl.kind, AstExprKind::Var(n) if n == name)
        && let AstExprKind::IntLit(sv) = rr.kind
        && !rs_int_bits_signed(&rr.ty).1
        && sv > 0
        && sv <= u128::from(u32::MAX)
        && sv <= mask
    {
        Some(MatchedStep {
            is_add: *op == AstBinaryOp::Add,
            step: sv,
        })
    } else {
        None
    }
}

fn find_single_temp_step(
    body: &[RsStmt],
    assign_idx: usize,
    tmp: &str,
    name: &str,
    w: u16,
    mask: u128,
    ctx: &RsCtx<'_>,
) -> Option<MatchedStep> {
    for s in &body[..assign_idx] {
        let rhs = match s {
            RsStmt::VarDecl { var, init: Some(e) } if var.name == tmp => e,
            RsStmt::Assign { lhs, rhs } if matches!(&lhs.kind, AstExprKind::Var(n) if n == tmp) => {
                rhs
            }
            _ => continue,
        };
        if let Some(ms) = match_var_step(rhs, name, w, mask, ctx) {
            return Some(ms);
        }
    }
    None
}

fn count_vardecls(stmts: &[RsStmt], name: &str, count: &mut usize, d: usize) {
    if d > 128 {
        *count += 2;
        return;
    }
    for s in stmts {
        match s {
            RsStmt::VarDecl { var, .. } if var.name == name => *count += 1,
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                count_vardecls(then_body, name, count, d + 1);
                if let Some(eb) = else_body {
                    count_vardecls(eb, name, count, d + 1);
                }
            }
            RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::ForRange { body, .. }
            | RsStmt::Block(body)
            | RsStmt::LabeledBlock { body, .. }
            | RsStmt::LabeledLoop { body, .. } => count_vardecls(body, name, count, d + 1),
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms {
                    count_vardecls(b, name, count, d + 1);
                }
                if let Some(df) = default {
                    count_vardecls(df, name, count, d + 1);
                }
            }
            RsStmt::StateMachine { arms } => {
                for (_, b) in arms {
                    count_vardecls(b, name, count, d + 1);
                }
            }
            _ => {}
        }
    }
}

/// Return `true` when `stmts` contains `name` only in guarded unit-countdown updates:
/// either `if name == 1 { return/break; } ... name = name - 1;` (or `(name as u32 - 1) as u64`)
/// or `t = name as u32; name = (t - 1) as u64; ... if t == 1 { return/break; }` (with no write to
/// `t` in between and no control transfer skipping the exit check). Soundly proves `name in [1, c0]`
/// at every entry of the enclosing loop when `c0 >= 1`.
fn is_guarded_unit_countdown(
    stmts: &[RsStmt],
    name: &str,
    w: u16,
    loop_lbl: Option<&str>,
    ctx: &RsCtx<'_>,
    d: usize,
) -> bool {
    if d > 64 {
        return false;
    }
    let peels_to_var = |e: &AstExpr, want: &str| -> bool {
        let mut cur = e;
        for _ in 0..3 {
            match &cur.kind {
                AstExprKind::Var(n) => return n == want,
                AstExprKind::Cast {
                    target:
                        AstType::Int {
                            bits,
                            signed: false,
                        }
                        | AstType::Unknown { bits },
                    expr: inn,
                } if *bits >= 32 => {
                    cur = inn;
                }
                _ => return false,
            }
        }
        false
    };
    let is_sub_one_of = |rhs: &AstExpr| -> Option<String> {
        let mut cur = rhs;
        for _ in 0..2 {
            if let AstExprKind::Cast { target, expr: inn } = &cur.kind
                && matches!(target, AstType::Int { bits, .. } | AstType::Unknown { bits } if *bits == w)
            {
                cur = inn;
            } else {
                break;
            }
        }
        let AstExprKind::Binary {
            op: AstBinaryOp::Sub,
            lhs,
            rhs: rr,
        } = &cur.kind
        else {
            return None;
        };
        if !matches!(rr.kind, AstExprKind::IntLit(1)) {
            return None;
        }
        let mut lc = lhs.as_ref();
        for _ in 0..2 {
            match &lc.kind {
                AstExprKind::Var(n) => return Some(n.clone()),
                AstExprKind::Cast {
                    target:
                        AstType::Int {
                            bits,
                            signed: false,
                        }
                        | AstType::Unknown { bits },
                    expr: inn,
                } if *bits >= 32 => {
                    lc = inn;
                }
                _ => return None,
            }
        }
        None
    };
    fn body_unconditionally_exits_loop(
        stmts: &[RsStmt],
        loop_lbl: Option<&str>,
        in_inner_loop: bool,
        d: usize,
    ) -> bool {
        if d > 64 || stmts.is_empty() {
            return false;
        }
        // Reject any statement that can `continue` or `break` to an enclosing non-target block/loop
        // before reaching the trailing exit.
        fn has_early_escape(
            stmts: &[RsStmt],
            loop_lbl: Option<&str>,
            in_inner_loop: bool,
            d: usize,
        ) -> bool {
            if d > 64 {
                return true;
            }
            stmts.iter().any(|s| match s {
                RsStmt::Continue(None) => !in_inner_loop,
                RsStmt::Continue(Some(l)) => loop_lbl.is_some_and(|ll| ll == l.as_str()),
                RsStmt::Break(None) => !in_inner_loop && loop_lbl.is_some(),
                RsStmt::Break(Some(l)) => loop_lbl.is_none_or(|ll| ll != l.as_str()),
                RsStmt::SetStateContinue(_) | RsStmt::BreakStateMachine => true,
                RsStmt::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    has_early_escape(then_body, loop_lbl, in_inner_loop, d + 1)
                        || else_body
                            .as_deref()
                            .is_some_and(|eb| has_early_escape(eb, loop_lbl, in_inner_loop, d + 1))
                }
                RsStmt::Block(b) => has_early_escape(b, loop_lbl, in_inner_loop, d + 1),
                RsStmt::LabeledBlock { label, body } => {
                    loop_lbl.is_some_and(|ll| ll == label.as_str())
                        || has_early_escape(body, loop_lbl, in_inner_loop, d + 1)
                }
                RsStmt::LabeledLoop { label, body } => {
                    loop_lbl.is_some_and(|ll| ll == label.as_str())
                        || has_early_escape(body, loop_lbl, true, d + 1)
                }
                RsStmt::While { body, .. }
                | RsStmt::DoWhile { body, .. }
                | RsStmt::ForRange { body, .. } => has_early_escape(body, loop_lbl, true, d + 1),
                RsStmt::Switch { arms, default, .. } => {
                    arms.iter()
                        .any(|(_, b)| has_early_escape(b, loop_lbl, in_inner_loop, d + 1))
                        || default
                            .as_deref()
                            .is_some_and(|df| has_early_escape(df, loop_lbl, in_inner_loop, d + 1))
                }
                RsStmt::StateMachine { .. } => true,
                _ => false,
            })
        }
        if has_early_escape(&stmts[..stmts.len() - 1], loop_lbl, in_inner_loop, d) {
            return false;
        }
        match stmts.last() {
            Some(RsStmt::Return(_)) => true,
            Some(RsStmt::Break(None)) => !in_inner_loop && loop_lbl.is_none(),
            Some(RsStmt::Break(Some(l))) => loop_lbl.is_some_and(|ll| ll == l.as_str()),
            Some(RsStmt::Block(b)) => {
                body_unconditionally_exits_loop(b, loop_lbl, in_inner_loop, d + 1)
            }
            Some(RsStmt::If {
                then_body,
                else_body: Some(eb),
                ..
            }) => {
                body_unconditionally_exits_loop(then_body, loop_lbl, in_inner_loop, d + 1)
                    && body_unconditionally_exits_loop(eb, loop_lbl, in_inner_loop, d + 1)
            }
            _ => false,
        }
    }
    let is_exit_on_one = |s: &RsStmt, v: &str| -> bool {
        let RsStmt::If {
            cond,
            then_body,
            else_body: None,
        } = s
        else {
            return false;
        };
        if !body_unconditionally_exits_loop(then_body, loop_lbl, false, 0) {
            return false;
        }
        let AstExprKind::Binary {
            op: AstBinaryOp::Eq,
            lhs,
            rhs,
        } = &cond.kind
        else {
            return false;
        };
        (peels_to_var(lhs, v) && matches!(rhs.kind, AstExprKind::IntLit(1)))
            || (peels_to_var(rhs, v) && matches!(lhs.kind, AstExprKind::IntLit(1)))
    };
    let is_plain_stmt = |s: &RsStmt| -> bool {
        matches!(
            s,
            RsStmt::Assign { .. } | RsStmt::VarDecl { .. } | RsStmt::Expr(_)
        )
    };
    let assigns_var = |s: &RsStmt, v: &str| -> bool {
        match s {
            RsStmt::Assign { lhs, .. } => matches!(&lhs.kind, AstExprKind::Var(n) if n == v),
            RsStmt::VarDecl { var, .. } => var.name == v,
            _ => false,
        }
    };
    for (i, s) in stmts.iter().enumerate() {
        match s {
            RsStmt::Assign { lhs, rhs } if matches!(&lhs.kind, AstExprKind::Var(n) if n == name) => {
                let Some(src) = is_sub_one_of(rhs) else {
                    return false;
                };
                if src == name {
                    // Must be preceded in the same block (with only plain stmts not writing `name`)
                    // by `if name == 1 { return/break; }`.
                    let mut ok = false;
                    for j in (0..i).rev() {
                        if is_exit_on_one(&stmts[j], name) {
                            ok = true;
                            break;
                        }
                        if !is_plain_stmt(&stmts[j]) || assigns_var(&stmts[j], name) {
                            break;
                        }
                    }
                    if !ok {
                        return false;
                    }
                } else if !ctx.addr_taken.contains(&src)
                    && ctx.env.get(&src).is_some_and(|t| {
                        is_rs_int(t)
                            && !is_rs_ptr(t)
                            && !rs_int_bits_signed(t).1
                            && rs_int_bits_signed(t).0 >= 32
                    })
                {
                    // Must be preceded immediately (ignoring plain stmts not writing `name`/`src`)
                    // by `src = name` (or `name as u32`), AND followed (ignoring plain stmts not
                    // writing `name`/`src`) by `if src == 1 { return/break; }`.
                    let mut pre_ok = false;
                    for j in (0..i).rev() {
                        let copied = match &stmts[j] {
                            RsStmt::Assign { lhs: al, rhs: ar } if matches!(&al.kind, AstExprKind::Var(n) if n == &src) => {
                                peels_to_var(ar, name)
                            }
                            RsStmt::VarDecl {
                                var,
                                init: Some(ar),
                            } if var.name == src => peels_to_var(ar, name),
                            _ => false,
                        };
                        if copied {
                            pre_ok = true;
                            break;
                        }
                        if !is_plain_stmt(&stmts[j])
                            || assigns_var(&stmts[j], name)
                            || assigns_var(&stmts[j], &src)
                        {
                            break;
                        }
                    }
                    let mut post_ok = false;
                    for st in &stmts[i + 1..] {
                        if is_exit_on_one(st, &src) {
                            post_ok = true;
                            break;
                        }
                        if !is_plain_stmt(st) || assigns_var(st, name) || assigns_var(st, &src) {
                            break;
                        }
                    }
                    if !pre_ok || !post_ok {
                        return false;
                    }
                } else {
                    return false;
                }
            }
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                if !is_guarded_unit_countdown(then_body, name, w, loop_lbl, ctx, d + 1)
                    || else_body.as_deref().is_some_and(|eb| {
                        !is_guarded_unit_countdown(eb, name, w, loop_lbl, ctx, d + 1)
                    })
                {
                    return false;
                }
            }
            RsStmt::Block(b) => {
                if !is_guarded_unit_countdown(b, name, w, loop_lbl, ctx, d + 1) {
                    return false;
                }
            }
            RsStmt::LabeledBlock { label, body: b } => {
                if loop_lbl.is_some_and(|ll| ll == label.as_str())
                    || !is_guarded_unit_countdown(b, name, w, loop_lbl, ctx, d + 1)
                {
                    return false;
                }
            }
            RsStmt::Switch { arms, default, .. } => {
                if arms
                    .iter()
                    .any(|(_, b)| !is_guarded_unit_countdown(b, name, w, loop_lbl, ctx, d + 1))
                    || default.as_deref().is_some_and(|df| {
                        !is_guarded_unit_countdown(df, name, w, loop_lbl, ctx, d + 1)
                    })
                {
                    return false;
                }
            }
            RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::ForRange { body, .. }
            | RsStmt::LabeledLoop { body, .. } => {
                let mut inner_assigns = 0usize;
                count_assigns(body, name, &mut inner_assigns, 0);
                if inner_assigns > 0 {
                    return false;
                }
            }
            RsStmt::StateMachine { arms }
                if arms.iter().any(|(_, b)| {
                    let mut c = 0usize;
                    count_assigns(b, name, &mut c, 0);
                    c > 0
                }) =>
            {
                return false;
            }
            _ => {}
        }
    }
    true
}

fn count_assigns(stmts: &[RsStmt], name: &str, count: &mut usize, d: usize) {
    if d > 128 {
        *count += 2;
        return;
    }
    for s in stmts {
        match s {
            RsStmt::Assign { lhs, .. } if matches!(&lhs.kind, AstExprKind::Var(n) if n == name) => {
                *count += 1;
            }
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                count_assigns(then_body, name, count, d + 1);
                if let Some(eb) = else_body {
                    count_assigns(eb, name, count, d + 1);
                }
            }
            RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::ForRange { body, .. }
            | RsStmt::Block(body)
            | RsStmt::LabeledBlock { body, .. }
            | RsStmt::LabeledLoop { body, .. } => count_assigns(body, name, count, d + 1),
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms {
                    count_assigns(b, name, count, d + 1);
                }
                if let Some(df) = default {
                    count_assigns(df, name, count, d + 1);
                }
            }
            RsStmt::StateMachine { arms } => {
                for (_, b) in arms {
                    count_assigns(b, name, count, d + 1);
                }
            }
            _ => {}
        }
    }
}

fn has_matching_continue(stmts: &[RsStmt], loop_lbl: Option<&str>, d: usize) -> bool {
    if d > 128 {
        return true;
    }
    stmts.iter().any(|s| match s {
        RsStmt::Continue(lbl) => {
            lbl.is_none() || (loop_lbl.is_some() && lbl.as_deref() == loop_lbl)
        }
        RsStmt::StateMachine { .. } => true,
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => {
            has_matching_continue(then_body, loop_lbl, d + 1)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| has_matching_continue(eb, loop_lbl, d + 1))
        }
        RsStmt::Block(b) | RsStmt::LabeledBlock { body: b, .. } => {
            has_matching_continue(b, loop_lbl, d + 1)
        }
        RsStmt::Switch { arms, default, .. } => {
            arms.iter()
                .any(|(_, b)| has_matching_continue(b, loop_lbl, d + 1))
                || default
                    .as_deref()
                    .is_some_and(|df| has_matching_continue(df, loop_lbl, d + 1))
        }
        RsStmt::While { body, .. }
        | RsStmt::DoWhile { body, .. }
        | RsStmt::ForRange { body, .. }
        | RsStmt::LabeledLoop { body, .. } => {
            loop_lbl.is_some() && has_matching_continue(body, loop_lbl, d + 1)
        }
        _ => false,
    })
}
