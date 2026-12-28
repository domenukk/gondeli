// SPDX-License-Identifier: MIT OR Apache-2.0
//! Read-only `*mut T` -> `*const T` local-variable promotion for [`super`] (eliminating spurious
//! `.cast_mut()` on pointers derived from read-only globals/rodata).

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstType, AstUnaryOp, AstVar};
use crate::display_refine::for_each_child_expr;
use crate::print_rs::{PrintRsOptions, is_rs_int, is_rs_ptr};
use crate::print_rs_expr::rs_types_same;
use crate::rust_goto_lower::RsStmt;

use super::apply::{RetypeFlags, apply_retype, ty_of_with};
use super::{MAX_RETYPE_DEPTH, count_decls, find_stale_vars_stmts};

const MAX_CONST_PTR_ITERS: usize = 16;
const MAX_CAST_PEEL: usize = 6;

// ---------------------------------------------------------------------------
// 1. Read-only `*mut T` -> `*const T`
// ---------------------------------------------------------------------------

/// Promote unshadowed, non-address-taken `*mut T` locals seeded from `*const T` (e.g. read-only
/// globals) to `*const T` when every def preserves `*const T` and every use is strictly read-only.
pub(super) fn pass_promote_const_ptr_locals(
    func: &AstFunc,
    opts: &PrintRsOptions,
    hoisted: &mut [AstVar],
    stmts: &mut Vec<RsStmt>,
    env: &mut BTreeMap<String, AstType>,
    addr_taken: &BTreeSet<String>,
) {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut forbidden = addr_taken.clone();
    for p in &func.params {
        forbidden.insert(p.name.clone());
    }
    forbidden.extend(opts.global_tys.keys().cloned());
    forbidden.extend(opts.mut_statics.iter().cloned());
    forbidden.extend(opts.const_statics.iter().cloned());
    forbidden.extend(opts.fn_syms.iter().cloned());
    forbidden.extend(opts.enum_consts.iter().cloned());
    for l in hoisted.iter() {
        *counts.entry(l.name.clone()).or_insert(0) += 1;
    }
    count_decls(stmts, &mut counts, 0);
    let mut stale = BTreeSet::new();
    let mut raws = Vec::new();
    find_stale_vars_stmts(stmts, env, &mut stale, &mut raws, 0);

    let mut group: BTreeMap<String, AstType> = BTreeMap::new();
    for (name, cnt) in counts {
        if cnt == 1
            && !forbidden.contains(&name)
            && !stale.contains(&name)
            && !raws.iter().any(|r| r.contains(name.as_str()))
            && let Some(AstType::Ptr {
                pointee,
                is_const: false,
            }) = env.get(&name)
        {
            group.insert(name, (**pointee).clone());
        }
    }
    if group.is_empty() {
        return;
    }
    let mut converged = false;
    let mut direct_seeds = BTreeSet::new();
    for _ in 0..MAX_CONST_PTR_ITERS {
        let mut bad = BTreeSet::new();
        let mut seeds = BTreeSet::new();
        let cctx = ConstPtrCtx {
            group: &group,
            env,
            opts,
            ret_ty: &func.ret_ty,
        };
        scan_const_ptr_stmts(stmts, &cctx, &mut bad, &mut seeds, 0);
        if bad.is_empty() {
            direct_seeds = seeds;
            converged = true;
            break;
        }
        for b in bad {
            group.remove(&b);
        }
        if group.is_empty() {
            return;
        }
    }
    if !converged || direct_seeds.is_empty() {
        return;
    }
    // Keep only members transitively seeded from a real `*const T` (never flip NULL-only locals).
    let mut reachable = direct_seeds;
    for _ in 0..MAX_CONST_PTR_ITERS {
        let before = reachable.len();
        collect_const_ptr_reach(stmts, &group, &mut reachable, 0);
        if reachable.len() == before {
            break;
        }
    }
    // Re-check that dropping unseeded members doesn't leave a kept member assigned from an
    // unseeded member (an unseeded member can only be NULL or another unseeded member, so safe,
    // except if a kept member flows into an unseeded member which stays `*mut T`!).
    let mut keep: BTreeMap<String, AstType> = group
        .into_iter()
        .filter(|(k, _)| reachable.contains(k))
        .collect();
    let mut final_bad = BTreeSet::new();
    let mut final_seeds = BTreeSet::new();
    let final_ctx = ConstPtrCtx {
        group: &keep,
        env,
        opts,
        ret_ty: &func.ret_ty,
    };
    scan_const_ptr_stmts(stmts, &final_ctx, &mut final_bad, &mut final_seeds, 0);
    if !final_bad.is_empty() {
        keep.clear();
        return;
    }
    let mut retyped: BTreeMap<String, AstType> = BTreeMap::new();
    for (name, pointee) in keep {
        let cty = AstType::const_ptr(pointee);
        apply_retype(
            &name,
            &cty,
            hoisted,
            stmts,
            env,
            opts,
            RetypeFlags::default(),
        );
        retyped.insert(name, cty);
    }
    for (name, cty) in &retyped {
        strip_mut_cast_on_const_defs(stmts, name, cty, env, opts, 0);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ConstSrc {
    Null,
    ConstSeed,
    GroupVar,
}

pub(super) fn peel_ptr_casts(mut e: &AstExpr) -> &AstExpr {
    for _ in 0..MAX_CAST_PEEL {
        if let AstExprKind::Cast { target, expr: inn } = &e.kind
            && (is_rs_ptr(target) || is_rs_int(target))
        {
            e = inn;
        } else {
            break;
        }
    }
    e
}

fn classify_const_ptr_src(
    e: &AstExpr,
    want_elem: &AstType,
    group: &BTreeMap<String, AstType>,
    env: &BTreeMap<String, AstType>,
    opts: &PrintRsOptions,
    d: usize,
) -> Option<ConstSrc> {
    if d > MAX_RETYPE_DEPTH {
        return None;
    }
    let p = peel_ptr_casts(e);
    if matches!(p.kind, AstExprKind::Cast { .. }) {
        return None;
    }
    if matches!(p.kind, AstExprKind::IntLit(0)) {
        return Some(ConstSrc::Null);
    }
    if let AstExprKind::Var(n) = &p.kind
        && let Some(ge) = group.get(n)
    {
        return rs_types_same(ge, want_elem).then_some(ConstSrc::GroupVar);
    }
    if let AstExprKind::Binary {
        op: AstBinaryOp::Add | AstBinaryOp::Sub,
        lhs,
        rhs,
    } = &p.kind
        && !expr_mentions_group(rhs, group, 0)
        && !is_rs_ptr(&ty_of_with(rhs, env, opts))
    {
        return classify_const_ptr_src(lhs, want_elem, group, env, opts, d + 1)
            .filter(|s| *s != ConstSrc::Null);
    }
    let pt = ty_of_with(p, env, opts);
    match pt {
        AstType::Ptr {
            pointee,
            is_const: true,
        } if rs_types_same(&pointee, want_elem) => Some(ConstSrc::ConstSeed),
        AstType::Named { ref name, .. }
            if name == "const char *" && rs_types_same(&AstType::uint(8), want_elem) =>
        {
            Some(ConstSrc::ConstSeed)
        }
        _ => None,
    }
}

fn is_group_derived(e: &AstExpr, group: &BTreeMap<String, AstType>, d: usize) -> bool {
    if d > MAX_RETYPE_DEPTH {
        return false;
    }
    let p = peel_ptr_casts(e);
    if matches!(p.kind, AstExprKind::Cast { .. }) {
        return false;
    }
    match &p.kind {
        AstExprKind::Var(n) => group.contains_key(n),
        AstExprKind::Binary {
            op: AstBinaryOp::Add | AstBinaryOp::Sub,
            lhs,
            rhs,
        } => !expr_mentions_group(rhs, group, 0) && is_group_derived(lhs, group, d + 1),
        _ => false,
    }
}

fn expr_mentions_group(e: &AstExpr, group: &BTreeMap<String, AstType>, d: usize) -> bool {
    if d > MAX_RETYPE_DEPTH {
        return true;
    }
    if let AstExprKind::Var(n) = &e.kind
        && group.contains_key(n)
    {
        return true;
    }
    let mut hit = false;
    for_each_child_expr(e, &mut |c| {
        if !hit && expr_mentions_group(c, group, d + 1) {
            hit = true;
        }
    });
    hit
}

fn mark_all_group_vars(
    e: &AstExpr,
    group: &BTreeMap<String, AstType>,
    bad: &mut BTreeSet<String>,
    d: usize,
) {
    if d > MAX_RETYPE_DEPTH {
        bad.extend(group.keys().cloned());
        return;
    }
    if let AstExprKind::Var(n) = &e.kind
        && group.contains_key(n)
    {
        bad.insert(n.clone());
    }
    for_each_child_expr(e, &mut |c| mark_all_group_vars(c, group, bad, d + 1));
}

fn is_array_read(e: &AstExpr, ptr_e: &AstExpr, group: &BTreeMap<String, AstType>) -> bool {
    if matches!(e.ty, AstType::Array { .. }) {
        return true;
    }
    if let AstType::Ptr { pointee, .. } = &ptr_e.ty
        && matches!(pointee.as_ref(), AstType::Array { .. })
    {
        return true;
    }
    if let AstExprKind::Var(n) = &peel_ptr_casts(ptr_e).kind
        && group
            .get(n)
            .is_some_and(|pt| matches!(pt, AstType::Array { .. }))
    {
        return true;
    }
    false
}

fn is_const_ptr_ty(ty: &AstType) -> bool {
    matches!(ty, AstType::Ptr { is_const: true, .. })
        || matches!(ty, AstType::Named { name, .. } if name == "const char *")
}

/// Check that every mention of a `group` variable inside a read-context expression `e` is
/// strictly read-only and never escapes as `*mut`.
fn scan_const_ptr_read(
    e: &AstExpr,
    group: &BTreeMap<String, AstType>,
    opts: &PrintRsOptions,
    bad: &mut BTreeSet<String>,
    d: usize,
) {
    if d > MAX_RETYPE_DEPTH {
        bad.extend(group.keys().cloned());
        return;
    }
    if !expr_mentions_group(e, group, 0) {
        return;
    }
    match &e.kind {
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg,
        } if is_group_derived(arg, group, 0) && !is_array_read(e, arg, group) => {}
        AstExprKind::Index { base, index }
            if is_group_derived(base, group, 0)
                && !expr_mentions_group(index, group, 0)
                && !is_array_read(e, base, group) => {}
        AstExprKind::Member {
            base,
            is_arrow: true,
            ..
        } if is_group_derived(base, group, 0) && !matches!(e.ty, AstType::Array { .. }) => {}
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            arg,
        } if is_group_derived(arg, group, 0) => {}
        AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            ..
        } => mark_all_group_vars(e, group, bad, 0),
        AstExprKind::Binary {
            op:
                AstBinaryOp::Eq
                | AstBinaryOp::Ne
                | AstBinaryOp::Lt
                | AstBinaryOp::Le
                | AstBinaryOp::Gt
                | AstBinaryOp::Ge,
            lhs,
            rhs,
        } => {
            if !is_group_derived(lhs, group, 0) {
                scan_const_ptr_read(lhs, group, opts, bad, d + 1);
            }
            if !is_group_derived(rhs, group, 0) {
                scan_const_ptr_read(rhs, group, opts, bad, d + 1);
            }
        }
        AstExprKind::Cast { expr: inn, .. } => {
            scan_const_ptr_read(inn, group, opts, bad, d + 1);
        }
        AstExprKind::Call { callee, args, .. } => {
            mark_all_group_vars(callee, group, bad, 0);
            let sig = match &callee.kind {
                AstExprKind::Global { name, .. } => opts.fn_sigs.get(name),
                _ => None,
            };
            for (i, a) in args.iter().enumerate() {
                if !expr_mentions_group(a, group, 0) {
                    continue;
                }
                let ok_param = is_group_derived(a, group, 0)
                    && sig
                        .and_then(|(_, ps, _)| ps.get(i))
                        .is_some_and(is_const_ptr_ty);
                if !ok_param {
                    scan_const_ptr_read(a, group, opts, bad, d + 1);
                }
            }
        }
        AstExprKind::Var(n) => {
            if group.contains_key(n) {
                bad.insert(n.clone());
            }
        }
        AstExprKind::Binary { lhs, rhs, .. } => {
            scan_const_ptr_read(lhs, group, opts, bad, d + 1);
            scan_const_ptr_read(rhs, group, opts, bad, d + 1);
        }
        AstExprKind::Unary { arg, .. } | AstExprKind::Member { base: arg, .. } => {
            scan_const_ptr_read(arg, group, opts, bad, d + 1);
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            scan_const_ptr_read(cond, group, opts, bad, d + 1);
            scan_const_ptr_read(then_expr, group, opts, bad, d + 1);
            scan_const_ptr_read(else_expr, group, opts, bad, d + 1);
        }
        _ => mark_all_group_vars(e, group, bad, 0),
    }
}

struct ConstPtrCtx<'a> {
    group: &'a BTreeMap<String, AstType>,
    env: &'a BTreeMap<String, AstType>,
    opts: &'a PrintRsOptions,
    ret_ty: &'a AstType,
}

fn scan_const_ptr_stmts(
    stmts: &[RsStmt],
    ctx: &ConstPtrCtx<'_>,
    bad: &mut BTreeSet<String>,
    seeds: &mut BTreeSet<String>,
    d: usize,
) {
    let (group, env, opts, ret_ty) = (ctx.group, ctx.env, ctx.opts, ctx.ret_ty);
    if d > MAX_RETYPE_DEPTH {
        bad.extend(group.keys().cloned());
        return;
    }
    let check_cond = |c: &AstExpr, bad: &mut BTreeSet<String>| {
        if !is_group_derived(c, group, 0) {
            scan_const_ptr_read(c, group, opts, bad, 0);
        }
    };
    for s in stmts {
        match s {
            RsStmt::VarDecl { var, init } => {
                let Some(rhs) = init else { continue };
                if let Some(elem) = group.get(&var.name) {
                    match classify_const_ptr_src(rhs, elem, group, env, opts, 0) {
                        Some(ConstSrc::ConstSeed) => {
                            seeds.insert(var.name.clone());
                            scan_const_ptr_read(rhs, group, opts, bad, 0);
                        }
                        Some(ConstSrc::Null | ConstSrc::GroupVar) => {}
                        None => {
                            bad.insert(var.name.clone());
                            scan_const_ptr_read(rhs, group, opts, bad, 0);
                        }
                    }
                } else if is_const_ptr_ty(&var.ty) && is_group_derived(rhs, group, 0) {
                } else {
                    scan_const_ptr_read(rhs, group, opts, bad, 0);
                }
            }
            RsStmt::Assign { lhs, rhs } => {
                if let AstExprKind::Var(n) = &lhs.kind
                    && let Some(elem) = group.get(n)
                {
                    match classify_const_ptr_src(rhs, elem, group, env, opts, 0) {
                        Some(ConstSrc::ConstSeed) => {
                            seeds.insert(n.clone());
                            scan_const_ptr_read(rhs, group, opts, bad, 0);
                        }
                        Some(ConstSrc::Null | ConstSrc::GroupVar) => {}
                        None => {
                            bad.insert(n.clone());
                            scan_const_ptr_read(rhs, group, opts, bad, 0);
                        }
                    }
                } else {
                    // Any write through a group pointer (e.g. `*p = x`, `p[i] = x`) forbids `*const`.
                    mark_all_group_vars(lhs, group, bad, 0);
                    if !(is_const_ptr_ty(&ty_of_with(lhs, env, opts))
                        && is_group_derived(rhs, group, 0))
                    {
                        scan_const_ptr_read(rhs, group, opts, bad, 0);
                    }
                }
            }
            RsStmt::Return(Some(e)) => {
                if !(is_const_ptr_ty(ret_ty) && is_group_derived(e, group, 0)) {
                    scan_const_ptr_read(e, group, opts, bad, 0);
                }
            }
            RsStmt::Expr(e) => scan_const_ptr_read(e, group, opts, bad, 0),
            RsStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                check_cond(cond, bad);
                scan_const_ptr_stmts(then_body, ctx, bad, seeds, d + 1);
                if let Some(eb) = else_body {
                    scan_const_ptr_stmts(eb, ctx, bad, seeds, d + 1);
                }
            }
            RsStmt::While { cond, body } | RsStmt::DoWhile { body, cond } => {
                check_cond(cond, bad);
                scan_const_ptr_stmts(body, ctx, bad, seeds, d + 1);
            }
            RsStmt::ForRange {
                start, end, body, ..
            } => {
                scan_const_ptr_read(start, group, opts, bad, 0);
                scan_const_ptr_read(end, group, opts, bad, 0);
                scan_const_ptr_stmts(body, ctx, bad, seeds, d + 1);
            }
            RsStmt::Block(b)
            | RsStmt::LabeledBlock { body: b, .. }
            | RsStmt::LabeledLoop { body: b, .. } => {
                scan_const_ptr_stmts(b, ctx, bad, seeds, d + 1);
            }
            RsStmt::Switch {
                selector,
                arms,
                default,
            } => {
                scan_const_ptr_read(selector, group, opts, bad, 0);
                for (_, b) in arms {
                    scan_const_ptr_stmts(b, ctx, bad, seeds, d + 1);
                }
                if let Some(df) = default {
                    scan_const_ptr_stmts(df, ctx, bad, seeds, d + 1);
                }
            }
            _ => {}
        }
    }
}

fn collect_const_ptr_reach(
    stmts: &[RsStmt],
    group: &BTreeMap<String, AstType>,
    reach: &mut BTreeSet<String>,
    d: usize,
) {
    if d > MAX_RETYPE_DEPTH {
        return;
    }
    let check_def = |n: &str, rhs: &AstExpr, reach: &mut BTreeSet<String>| {
        if !group.contains_key(n) || reach.contains(n) {
            return;
        }
        let mut cur = peel_ptr_casts(rhs);
        for _ in 0..MAX_CAST_PEEL {
            if let AstExprKind::Binary {
                op: AstBinaryOp::Add | AstBinaryOp::Sub,
                lhs,
                ..
            } = &cur.kind
            {
                cur = peel_ptr_casts(lhs);
            } else {
                break;
            }
        }
        if let AstExprKind::Var(src) = &cur.kind
            && reach.contains(src)
        {
            reach.insert(n.to_string());
        }
    };
    for s in stmts {
        match s {
            RsStmt::VarDecl {
                var,
                init: Some(rhs),
            } => check_def(&var.name, rhs, reach),
            RsStmt::Assign { lhs, rhs } => {
                if let AstExprKind::Var(n) = &lhs.kind {
                    check_def(n, rhs, reach);
                }
            }
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_const_ptr_reach(then_body, group, reach, d + 1);
                if let Some(eb) = else_body {
                    collect_const_ptr_reach(eb, group, reach, d + 1);
                }
            }
            RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::ForRange { body, .. }
            | RsStmt::Block(body)
            | RsStmt::LabeledBlock { body, .. }
            | RsStmt::LabeledLoop { body, .. } => {
                collect_const_ptr_reach(body, group, reach, d + 1)
            }
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms {
                    collect_const_ptr_reach(b, group, reach, d + 1);
                }
                if let Some(df) = default {
                    collect_const_ptr_reach(df, group, reach, d + 1);
                }
            }
            _ => {}
        }
    }
}

fn strip_mut_cast_on_const_defs(
    stmts: &mut [RsStmt],
    name: &str,
    cty: &AstType,
    env: &BTreeMap<String, AstType>,
    opts: &PrintRsOptions,
    d: usize,
) {
    if d > MAX_RETYPE_DEPTH {
        return;
    }
    let peel_def = |rhs: &mut AstExpr| {
        if let AstExprKind::Cast {
            target: AstType::Ptr {
                is_const: false, ..
            },
            expr: inn,
        } = &rhs.kind
            && rs_types_same(&ty_of_with(inn, env, opts), cty)
        {
            *rhs = (**inn).clone();
        }
    };
    for s in stmts {
        match s {
            RsStmt::VarDecl {
                var,
                init: Some(rhs),
            } if var.name == name => peel_def(rhs),
            RsStmt::Assign { lhs, rhs } if matches!(&lhs.kind, AstExprKind::Var(n) if n == name) => {
                peel_def(rhs);
            }
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                strip_mut_cast_on_const_defs(then_body, name, cty, env, opts, d + 1);
                if let Some(eb) = else_body {
                    strip_mut_cast_on_const_defs(eb, name, cty, env, opts, d + 1);
                }
            }
            RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::ForRange { body, .. }
            | RsStmt::Block(body)
            | RsStmt::LabeledBlock { body, .. }
            | RsStmt::LabeledLoop { body, .. } => {
                strip_mut_cast_on_const_defs(body, name, cty, env, opts, d + 1);
            }
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms {
                    strip_mut_cast_on_const_defs(b, name, cty, env, opts, d + 1);
                }
                if let Some(df) = default {
                    strip_mut_cast_on_const_defs(df, name, cty, env, opts, d + 1);
                }
            }
            _ => {}
        }
    }
}
