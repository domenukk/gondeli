// SPDX-License-Identifier: MIT OR Apache-2.0
//! Dense-indexed flow-sensitive backward passes for dead partial-register masks and dead pure
//! local assignments.
//!
//! Uses flat `Vec<u16>` / `Vec<u64>` tables indexed by local variable slot instead of cloning
//! `String`-keyed maps at every branch, loop, and label, keeping large functions (thousands of
//! locals) strictly bounded and deterministic.

use gndli_core::{FastMap, new_fast_map};

use crate::ast::MAX_AST_DEPTH;
use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType};
use crate::ast_bit_simplify::try_strip_hi_preserve;

/// Above this local count, skip the 5-iteration loop fixed-point probe (keep single-pass sound
/// full-demand fallback) and cap label-snapshot retention.
const MAX_LFP_LOCALS: usize = 256;

/// Maximum label snapshots tracked in `lbl_demand` / `lbl_live`; beyond this bound, `Goto` to
/// unrecorded labels conservatively assumes all locals are fully live/demanded.
const MAX_LABEL_SNAPSHOTS: usize = 128;

/// Clear dead high-byte preserve masks (e.g. `(x & 0xffffffffffffff00ULL) | y`) when every
/// subsequent read before overwrite/exit only observes the low `<= k` bits.
pub(crate) fn strip_flow_dead_partial_masks(func: &mut AstFunc) {
    if func.locals.is_empty()
        || (func.locals.len() > MAX_LFP_LOCALS && !stmts_have_hi_preserve(&func.body, 0))
    {
        return;
    }
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let mut name_idx: FastMap<String, usize> = new_fast_map();
    let mut decl_bits: Vec<u16> = Vec::new();
    for v in &func.locals {
        if !addr_taken.contains(&v.name) && !name_idx.contains_key(&v.name) {
            let next = name_idx.len();
            name_idx.insert(v.name.clone(), next);
            let db = match &v.ty {
                AstType::Int { .. } | AstType::Unknown { .. } | AstType::Bool => {
                    v.ty.bit_width().max(8)
                }
                _ => v.ty.bit_width().max(64),
            };
            decl_bits.push(db);
        }
    }
    let n = name_idx.len();
    if n == 0 {
        return;
    }
    let mut demand = vec![0u16; n];
    let mut lbl_demand: FastMap<String, Vec<u16>> = new_fast_map();
    let allow_lfp = n <= MAX_LFP_LOCALS;
    let mut dctx = DemandCtx {
        name_idx: &name_idx,
        decl_bits: &decl_bits,
        lbl_demand: &mut lbl_demand,
    };
    walk_back_stmts(&mut func.body, &mut dctx, &mut demand, allow_lfp, 0);
}

fn stmts_have_hi_preserve(stmts: &[AstStmt], depth: usize) -> bool {
    if depth > MAX_AST_DEPTH {
        return false;
    }
    for s in stmts {
        let hit = match &s.kind {
            AstStmtKind::Assign { rhs, .. } => expr_has_hi_preserve(rhs, 0),
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                stmts_have_hi_preserve(then_body, depth + 1)
                    || else_body
                        .as_deref()
                        .is_some_and(|eb| stmts_have_hi_preserve(eb, depth + 1))
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => stmts_have_hi_preserve(body, depth + 1),
            AstStmtKind::Switch { arms, default, .. } => {
                arms.iter()
                    .any(|a| stmts_have_hi_preserve(&a.body, depth + 1))
                    || default
                        .as_deref()
                        .is_some_and(|d| stmts_have_hi_preserve(d, depth + 1))
            }
            _ => false,
        };
        if hit {
            return true;
        }
    }
    false
}

fn expr_has_hi_preserve(expr: &AstExpr, depth: usize) -> bool {
    if depth > 16 {
        return false;
    }
    match &expr.kind {
        AstExprKind::Cast { expr: inn, .. } => expr_has_hi_preserve(inn, depth + 1),
        AstExprKind::Binary {
            op: AstBinaryOp::BitOr,
            lhs,
            rhs,
        } => is_hi_mask_and(lhs) || is_hi_mask_and(rhs),
        _ => false,
    }
}

fn is_hi_mask_and(expr: &AstExpr) -> bool {
    matches!(
        &expr.kind,
        AstExprKind::Binary {
            op: AstBinaryOp::BitAnd,
            rhs,
            ..
        } if matches!(
            rhs.kind,
            AstExprKind::IntLit(
                0xffff_ffff_ffff_ff00 | 0xffff_ffff_ffff_0000 | 0xffff_ffff_0000_0000
            )
        )
    )
}

struct DemandCtx<'a> {
    name_idx: &'a FastMap<String, usize>,
    decl_bits: &'a [u16],
    lbl_demand: &'a mut FastMap<String, Vec<u16>>,
}

fn walk_back_stmts(
    stmts: &mut [AstStmt],
    dctx: &mut DemandCtx<'_>,
    demand: &mut [u16],
    allow_lfp: bool,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        demand.fill(64);
        return;
    }
    for s in stmts.iter_mut().rev() {
        let addr = s.origin_addr;
        match &mut s.kind {
            AstStmtKind::Return(opt) => {
                demand.fill(0);
                if let Some(e) = opt {
                    add_reads(e, None, dctx, demand, 0);
                }
            }
            AstStmtKind::Assign { lhs, rhs } => {
                if let AstExprKind::Var(n) = &lhs.kind
                    && let Some(&idx) = dctx.name_idx.get(n)
                {
                    let db = demand[idx];
                    if db > 0
                        && db <= 32
                        && let Some(stripped) = try_strip_hi_preserve(rhs, &lhs.ty, db, addr)
                    {
                        *rhs = stripped;
                    }
                    demand[idx] = 0;
                } else {
                    add_reads(lhs, None, dctx, demand, 0);
                }
                add_reads(rhs, None, dctx, demand, 0);
            }
            AstStmtKind::VarDecl { var, init } => {
                if let Some(&idx) = dctx.name_idx.get(&var.name) {
                    demand[idx] = 0;
                }
                if let Some(e) = init {
                    add_reads(e, None, dctx, demand, 0);
                }
            }
            AstStmtKind::Expr(e) => add_reads(e, None, dctx, demand, 0),
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                let mut td = demand.to_vec();
                walk_back_stmts(then_body, dctx, &mut td, allow_lfp, depth + 1);
                if let Some(eb) = else_body {
                    walk_back_stmts(eb, dctx, demand, allow_lfp, depth + 1);
                }
                for (v, &a) in demand.iter_mut().zip(td.iter()) {
                    *v = (*v).max(a);
                }
                add_reads(cond, None, dctx, demand, 0);
            }
            AstStmtKind::Block(inner) => {
                walk_back_stmts(inner, dctx, demand, allow_lfp, depth + 1);
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                let mut converged = false;
                let mut head = Vec::new();
                if allow_lfp && dctx.lbl_demand.len() <= 32 {
                    let exit_d = demand.to_vec();
                    head.clone_from(&exit_d);
                    for _ in 0..5 {
                        let mut bd = head.clone();
                        add_reads(cond, None, dctx, &mut bd, 0);
                        let mut bl = dctx.lbl_demand.clone();
                        let mut sub_ctx = DemandCtx {
                            name_idx: dctx.name_idx,
                            decl_bits: dctx.decl_bits,
                            lbl_demand: &mut bl,
                        };
                        let mut snap = body.clone();
                        walk_back_stmts(&mut snap, &mut sub_ctx, &mut bd, false, depth + 1);
                        add_reads(cond, None, dctx, &mut bd, 0);
                        let mut grew = false;
                        for i in 0..head.len() {
                            let nv = head[i].max(bd[i]).max(exit_d[i]);
                            if nv > head[i] {
                                head[i] = nv;
                                grew = true;
                            }
                        }
                        if !grew {
                            converged = true;
                            break;
                        }
                    }
                }
                if converged {
                    demand.copy_from_slice(&head);
                    add_reads(cond, None, dctx, demand, 0);
                    walk_back_stmts(body, dctx, demand, allow_lfp, depth + 1);
                } else {
                    demand.fill(64);
                    walk_back_stmts(body, dctx, demand, false, depth + 1);
                }
                demand.fill(64);
            }
            AstStmtKind::For { body, .. } => {
                demand.fill(64);
                walk_back_stmts(body, dctx, demand, false, depth + 1);
                demand.fill(64);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                let mut scratch = vec![64u16; demand.len()];
                for a in arms {
                    scratch.fill(64);
                    walk_back_stmts(&mut a.body, dctx, &mut scratch, false, depth + 1);
                }
                if let Some(d) = default {
                    scratch.fill(64);
                    walk_back_stmts(d, dctx, &mut scratch, false, depth + 1);
                }
                demand.fill(64);
            }
            AstStmtKind::Label(lbl) => {
                if dctx.lbl_demand.len() < MAX_LABEL_SNAPSHOTS || dctx.lbl_demand.contains_key(lbl)
                {
                    dctx.lbl_demand.insert(lbl.clone(), demand.to_vec());
                }
            }
            AstStmtKind::Comment(_) => {}
            AstStmtKind::Goto(lbl) => {
                if let Some(saved) = dctx.lbl_demand.get(lbl) {
                    demand.copy_from_slice(saved);
                } else {
                    demand.fill(64);
                }
            }
            AstStmtKind::Break | AstStmtKind::Continue => {
                demand.fill(64);
            }
        }
    }
}

fn add_reads(
    e: &AstExpr,
    need: Option<u16>,
    dctx: &DemandCtx<'_>,
    demand: &mut [u16],
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        demand.fill(64);
        return;
    }
    match &e.kind {
        AstExprKind::Var(n) => {
            if let Some(&idx) = dctx.name_idx.get(n) {
                let b = need.unwrap_or_else(|| dctx.decl_bits[idx].max(e.ty.bit_width().max(8)));
                demand[idx] = demand[idx].max(b);
            }
        }
        AstExprKind::Cast { target, expr: inn }
            if matches!(target, AstType::Int { .. } | AstType::Unknown { .. }) =>
        {
            let tb = target.bit_width().max(8);
            let sub = need.map_or(tb, |d| d.min(tb));
            add_reads(inn, Some(sub), dctx, demand, depth + 1);
        }
        AstExprKind::Cast { expr: inn, .. } | AstExprKind::Member { base: inn, .. } => {
            add_reads(inn, None, dctx, demand, depth + 1);
        }
        AstExprKind::Unary { arg, .. } => {
            add_reads(arg, None, dctx, demand, depth + 1);
        }
        AstExprKind::Binary {
            op: AstBinaryOp::BitAnd,
            lhs,
            rhs,
        } => {
            if let AstExprKind::IntLit(m) = rhs.kind {
                let mb = if m <= 0xff {
                    Some(8)
                } else if m <= 0xffff {
                    Some(16)
                } else if m <= 0xffff_ffff {
                    Some(32)
                } else {
                    None
                };
                let sub = match (need, mb) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (a, b) => a.or(b),
                };
                add_reads(lhs, sub, dctx, demand, depth + 1);
            } else {
                add_reads(lhs, None, dctx, demand, depth + 1);
                add_reads(rhs, None, dctx, demand, depth + 1);
            }
        }
        AstExprKind::Binary { lhs, rhs, .. }
        | AstExprKind::Index {
            base: lhs,
            index: rhs,
        } => {
            add_reads(lhs, None, dctx, demand, depth + 1);
            add_reads(rhs, None, dctx, demand, depth + 1);
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            add_reads(cond, None, dctx, demand, depth + 1);
            add_reads(then_expr, need, dctx, demand, depth + 1);
            add_reads(else_expr, need, dctx, demand, depth + 1);
        }
        AstExprKind::Call { callee, args, .. } => {
            add_reads(callee, None, dctx, demand, depth + 1);
            for a in args {
                add_reads(a, None, dctx, demand, depth + 1);
            }
        }
        _ => {}
    }
}

/// Flow-sensitive backward pass removing dead pure local assignments (e.g. `result = -1;` right
/// before `return -1;`, or dead register-save stores overwritten/exited without being read).
pub(crate) fn strip_flow_dead_assigns(func: &mut AstFunc) {
    if func.locals.is_empty() {
        return;
    }
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let mut name_idx: FastMap<String, usize> = new_fast_map();
    for v in &func.locals {
        if v.name != "stack_frame"
            && !addr_taken.contains(&v.name)
            && !matches!(v.ty, AstType::Array { .. })
            && !name_idx.contains_key(&v.name)
        {
            let next = name_idx.len();
            name_idx.insert(v.name.clone(), next);
        }
    }
    let n = name_idx.len();
    if n == 0 {
        return;
    }
    let words = n.div_ceil(64);
    let mut live = vec![0u64; words];
    let mut lbl_live: FastMap<String, Vec<u64>> = new_fast_map();
    let mut body = core::mem::take(&mut func.body);
    prune_dead_assigns(&mut body, &name_idx, &mut live, &mut lbl_live, 0);
    func.body = body;
}

#[inline]
fn bit_get(bits: &[u64], idx: usize) -> bool {
    (bits[idx >> 6] & (1u64 << (idx & 63))) != 0
}

#[inline]
fn bit_set(bits: &mut [u64], idx: usize) {
    bits[idx >> 6] |= 1u64 << (idx & 63);
}

#[inline]
fn bit_clear(bits: &mut [u64], idx: usize) {
    bits[idx >> 6] &= !(1u64 << (idx & 63));
}

#[inline]
fn bit_or_assign(dst: &mut [u64], src: &[u64]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d |= s;
    }
}

fn mark_live_expr(e: &AstExpr, name_idx: &FastMap<String, usize>, live: &mut [u64], d: usize) {
    if d > MAX_AST_DEPTH {
        live.fill(u64::MAX);
        return;
    }
    if let AstExprKind::Var(n) = &e.kind {
        if let Some(&idx) = name_idx.get(n) {
            bit_set(live, idx);
        }
        return;
    }
    crate::display_refine::for_each_child_expr(e, &mut |c| {
        mark_live_expr(c, name_idx, live, d + 1)
    });
}

fn mark_used_in_stmts(
    stmts: &[AstStmt],
    name_idx: &FastMap<String, usize>,
    live: &mut [u64],
    d: usize,
) {
    if d > MAX_AST_DEPTH {
        live.fill(u64::MAX);
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                mark_live_expr(e, name_idx, live, 0);
            }
            AstStmtKind::Assign { lhs, rhs } => {
                if !matches!(lhs.kind, AstExprKind::Var(_)) {
                    mark_live_expr(lhs, name_idx, live, 0);
                }
                mark_live_expr(rhs, name_idx, live, 0);
            }
            AstStmtKind::VarDecl { init: Some(e), .. } => mark_live_expr(e, name_idx, live, 0),
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                mark_live_expr(cond, name_idx, live, 0);
                mark_used_in_stmts(then_body, name_idx, live, d + 1);
                if let Some(eb) = else_body {
                    mark_used_in_stmts(eb, name_idx, live, d + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                mark_live_expr(cond, name_idx, live, 0);
                mark_used_in_stmts(body, name_idx, live, d + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    mark_used_in_stmts(core::slice::from_ref(i), name_idx, live, d + 1);
                }
                if let Some(c) = cond {
                    mark_live_expr(c, name_idx, live, 0);
                }
                if let Some(st) = step {
                    mark_used_in_stmts(core::slice::from_ref(st), name_idx, live, d + 1);
                }
                mark_used_in_stmts(body, name_idx, live, d + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                mark_live_expr(selector, name_idx, live, 0);
                for a in arms {
                    mark_used_in_stmts(&a.body, name_idx, live, d + 1);
                }
                if let Some(df) = default {
                    mark_used_in_stmts(df, name_idx, live, d + 1);
                }
            }
            AstStmtKind::Block(b) => mark_used_in_stmts(b, name_idx, live, d + 1),
            _ => {}
        }
    }
}

fn prune_dead_assigns(
    stmts: &mut Vec<AstStmt>,
    name_idx: &FastMap<String, usize>,
    live: &mut [u64],
    lbl_live: &mut FastMap<String, Vec<u64>>,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        live.fill(u64::MAX);
        return;
    }
    let mut keep = vec![true; stmts.len()];
    for i in (0..stmts.len()).rev() {
        match &mut stmts[i].kind {
            AstStmtKind::Return(opt) => {
                live.fill(0);
                if let Some(e) = opt {
                    mark_live_expr(e, name_idx, live, 0);
                }
            }
            AstStmtKind::Assign { lhs, rhs } => {
                if let AstExprKind::Var(n) = &lhs.kind
                    && let Some(&idx) = name_idx.get(n)
                {
                    if !bit_get(live, idx) && rhs.is_pure() {
                        keep[i] = false;
                        continue;
                    }
                    bit_clear(live, idx);
                } else {
                    mark_live_expr(lhs, name_idx, live, 0);
                }
                mark_live_expr(rhs, name_idx, live, 0);
            }
            AstStmtKind::VarDecl { var, init } => {
                if let Some(&idx) = name_idx.get(&var.name) {
                    bit_clear(live, idx);
                }
                if let Some(e) = init {
                    mark_live_expr(e, name_idx, live, 0);
                }
            }
            AstStmtKind::Expr(e) => mark_live_expr(e, name_idx, live, 0),
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                let mut tl = live.to_vec();
                prune_dead_assigns(then_body, name_idx, &mut tl, lbl_live, depth + 1);
                if let Some(eb) = else_body {
                    prune_dead_assigns(eb, name_idx, live, lbl_live, depth + 1);
                }
                bit_or_assign(live, &tl);
                mark_live_expr(cond, name_idx, live, 0);
            }
            AstStmtKind::Block(inner) => {
                prune_dead_assigns(inner, name_idx, live, lbl_live, depth + 1);
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                mark_live_expr(cond, name_idx, live, 0);
                mark_used_in_stmts(body, name_idx, live, 0);
                let saved_loop_used = live.to_vec();
                let mut bl = saved_loop_used.clone();
                prune_dead_assigns(body, name_idx, &mut bl, lbl_live, depth + 1);
                bit_or_assign(live, &bl);
                bit_or_assign(live, &saved_loop_used);
            }
            AstStmtKind::For { body, .. } => {
                live.fill(u64::MAX);
                prune_dead_assigns(body, name_idx, live, lbl_live, depth + 1);
                live.fill(u64::MAX);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                let mut scratch = vec![u64::MAX; live.len()];
                for a in arms {
                    scratch.fill(u64::MAX);
                    prune_dead_assigns(&mut a.body, name_idx, &mut scratch, lbl_live, depth + 1);
                }
                if let Some(df) = default {
                    scratch.fill(u64::MAX);
                    prune_dead_assigns(df, name_idx, &mut scratch, lbl_live, depth + 1);
                }
                live.fill(u64::MAX);
            }
            AstStmtKind::Label(lbl) => {
                if lbl_live.len() < MAX_LABEL_SNAPSHOTS || lbl_live.contains_key(lbl) {
                    lbl_live.insert(lbl.clone(), live.to_vec());
                }
            }
            AstStmtKind::Comment(_) => {}
            AstStmtKind::Goto(lbl) => {
                if let Some(saved) = lbl_live.get(lbl) {
                    live.copy_from_slice(saved);
                } else {
                    live.fill(u64::MAX);
                }
            }
            AstStmtKind::Break | AstStmtKind::Continue => {
                live.fill(u64::MAX);
            }
        }
    }
    let mut idx = 0usize;
    stmts.retain(|_| {
        let k = keep[idx];
        idx += 1;
        k
    });
}
