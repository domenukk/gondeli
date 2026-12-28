// SPDX-License-Identifier: MIT OR Apache-2.0
//! Display-only 32-bit little-endian split 64-bit load/store/recombine folding and typed
//! struct-chunk save/restore recovery (split from [`crate::display_bias_opt`]).

use std::collections::BTreeSet;

use gndli_core::{FastMap, FastSet, ProgramView, TypeDef, new_fast_map, new_fast_set};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp, AstVar,
    MAX_AST_DEPTH, sanitize_c_ident,
};
use crate::ast_struct_opt::expr_struct_eq;
use crate::display_bias_opt::remove_vardecls;
use crate::display_ptr_opt::{count_non_lhs_reads, peel_non_narrow_casts};
use crate::display_refine::{
    for_each_child_expr, for_each_child_expr_mut, walk_stmt_exprs_mut, walk_stmts,
};
use crate::display_type_opt::collect_consistent_env;
use crate::struct_promote::struct_ptr_info;

/// Maximum straight-line distance between struct-chunk save and restore.
const MAX_SWAP_SPAN: usize = 8;

/// Maximum chunks (`u32`/`u64`) collapsed into a single struct save/restore.
const MAX_STRUCT_CHUNKS: usize = 4;

struct PairCtx<'a> {
    cenv: &'a FastMap<String, AstType>,
    stats: &'a FastMap<String, crate::display_slots::VarStats>,
    reads: &'a FastMap<String, usize>,
    hi_aliases: &'a FastMap<String, String>,
    match_u32_deref: &'a dyn Fn(&AstExpr) -> Option<(String, bool)>,
}

struct SwapCtx<'a> {
    cenv: &'a FastMap<String, AstType>,
    stats: &'a FastMap<String, crate::display_slots::VarStats>,
    reads: &'a FastMap<String, usize>,
    store: &'a gndli_core::TypeStore,
    ptr_bits: u16,
}

/// Peel only unsigned integer casts whose target width is `>= min_bits` and never cross a
/// narrowing cast or a signed-to-wider sign-extending cast.
fn peel_uint_casts_min(mut e: &AstExpr, min_bits: u16) -> &AstExpr {
    for _ in 0..8 {
        let AstExprKind::Cast { target, expr: inn } = &e.kind else {
            break;
        };
        let AstType::Int {
            bits: tb,
            signed: false,
        } = *target
        else {
            break;
        };
        let AstType::Int {
            bits: ib,
            signed: is_,
        } = inn.ty
        else {
            break;
        };
        if tb < min_bits || ib < min_bits || (is_ && tb > ib) {
            break;
        }
        e = inn;
    }
    e
}

/// Fold 32-bit little-endian split 64-bit loads, stores, and `(hi << 32) | (uint32_t)lo`
/// recombinations on `uint64_t *` pointers (e.g. ARM `fib_memo`).
pub(crate) fn fold_split_u64_pairs(
    func: &mut AstFunc,
    ptr_bits: u16,
    endian: gndli_core::Endianness,
) {
    if endian != gndli_core::Endianness::Little
        || (ptr_bits != 32 && ptr_bits != 64)
        || !crate::display_ptr_opt::ast_within_depth(&func.body)
    {
        return;
    }
    let cenv = collect_consistent_env(func);
    let stats = crate::display_slots::collect_var_stats(func);
    let has_goto = crate::strip_goto_const::has_any_goto(&func.body);
    let mut hi_aliases: FastMap<String, String> = new_fast_map();
    let u64_ptr = AstType::ptr(AstType::uint(64));
    walk_stmts(&func.body, 0, &mut |s| {
        if let AstStmtKind::VarDecl { var, init: Some(e) } = &s.kind
            && cenv.get(&var.name) == Some(&var.ty)
            && stats
                .get(&var.name)
                .is_some_and(|st| !st.is_param && !st.addr_taken && st.defs == 1)
            && let AstExprKind::Binary {
                op: AstBinaryOp::Add,
                lhs,
                rhs,
            } = &peel_non_narrow_casts(e, ptr_bits, ptr_bits).kind
            && matches!(rhs.kind, AstExprKind::IntLit(4))
            && let AstExprKind::Var(pn) = &peel_non_narrow_casts(lhs, ptr_bits, ptr_bits).kind
            && cenv.get(pn) == Some(&u64_ptr)
            && stats
                .get(pn)
                .is_some_and(|st| st.is_immutable_after_def() && (st.is_param || !has_goto))
        {
            hi_aliases.insert(var.name.clone(), pn.clone());
        }
    });
    let match_u32_deref = |e: &AstExpr| -> Option<(String, bool)> {
        let p = peel_uint_casts_min(e, 32);
        let AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg,
        } = &p.kind
        else {
            return None;
        };
        if p.ty != AstType::uint(32) {
            return None;
        }
        let ap = peel_non_narrow_casts(arg, ptr_bits, ptr_bits);
        if let AstExprKind::Var(n) = &ap.kind {
            if cenv.get(n) == Some(&u64_ptr) {
                return Some((n.clone(), false));
            }
            if let Some(base) = hi_aliases.get(n) {
                return Some((base.clone(), true));
            }
        }
        if let AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs,
            rhs,
        } = &ap.kind
            && matches!(rhs.kind, AstExprKind::IntLit(4))
            && let AstExprKind::Var(n) = &peel_non_narrow_casts(lhs, ptr_bits, ptr_bits).kind
            && cenv.get(n) == Some(&u64_ptr)
        {
            return Some((n.clone(), true));
        }
        None
    };

    let mut reads = new_fast_map();
    count_non_lhs_reads(&func.body, &mut reads, 0);
    let mut pair_map: FastMap<String, String> = new_fast_map(); // hi -> lo (when lo holds full u64)
    let mut dead_vars: FastSet<String> = new_fast_set();
    let pctx = PairCtx {
        cenv: &cenv,
        stats: &stats,
        reads: &reads,
        hi_aliases: &hi_aliases,
        match_u32_deref: &match_u32_deref,
    };
    fold_split_u64_in_block(&mut func.body, &pctx, &mut pair_map, &mut dead_vars, 0);
    if !pair_map.is_empty() {
        rewrite_u64_pair_uses(&mut func.body, &pair_map);
    }
    if !dead_vars.is_empty() {
        remove_vardecls(&mut func.body, &dead_vars, 0);
    }
    if !hi_aliases.is_empty() {
        let mut after_reads = new_fast_map();
        count_non_lhs_reads(&func.body, &mut after_reads, 0);
        let dead_hi: FastSet<String> = hi_aliases
            .keys()
            .filter(|n| after_reads.get(*n).copied().unwrap_or(0) == 0)
            .cloned()
            .collect();
        if !dead_hi.is_empty() {
            remove_vardecls(&mut func.body, &dead_hi, 0);
        }
    }
}

fn match_hi32_full_u64(
    rhs: &AstExpr,
    lo_name: &str,
    lo_rhs: &AstExpr,
    cenv: &FastMap<String, AstType>,
) -> Option<Option<AstExpr>> {
    let p = peel_uint_casts_min(rhs, 32);
    let AstExprKind::Binary {
        op: AstBinaryOp::Shr,
        lhs,
        rhs: sh,
    } = &p.kind
    else {
        return None;
    };
    if !matches!(sh.kind, AstExprKind::IntLit(32)) || lhs.ty != AstType::uint(64) {
        return None;
    }
    let lp = peel_uint_casts_min(lhs, 64);
    if matches!(&lp.kind, AstExprKind::Var(n) if n == lo_name)
        && cenv.get(lo_name) == Some(&AstType::uint(64))
    {
        return Some(None);
    }
    if lo_rhs.is_pure() && !crate::display_idioms::expr_reads_mem(lo_rhs, 0) {
        if lp.ty == AstType::uint(64) && expr_struct_eq(lp, lo_rhs, 0) {
            return Some(None);
        }
        // On 32-bit targets, `lo = a + b` can carry `ty = uint(32)` (or a `(uint32_t)` wrapper)
        // while `hi = (uint32_t)((a + b) >> 32)` carries `ty = uint(64)` over the exact same
        // `uint64_t` operands `a` and `b`.
        let lr = peel_uint_casts_min(lo_rhs, 32);
        if let (
            AstExprKind::Binary {
                op: op1 @ (AstBinaryOp::Add | AstBinaryOp::Sub),
                lhs: a1,
                rhs: b1,
            },
            AstExprKind::Binary {
                op: op2,
                lhs: a2,
                rhs: b2,
            },
        ) = (&lp.kind, &lr.kind)
            && op1 == op2
            && lp.ty == AstType::uint(64)
            && matches!(
                lr.ty,
                AstType::Int {
                    bits: 32 | 64,
                    signed: false
                }
            )
            && let (AstExprKind::Var(na1), AstExprKind::Var(nb1)) = (
                &peel_uint_casts_min(a1, 64).kind,
                &peel_uint_casts_min(b1, 64).kind,
            )
            && let (AstExprKind::Var(na2), AstExprKind::Var(nb2)) = (
                &peel_uint_casts_min(a2, 32).kind,
                &peel_uint_casts_min(b2, 32).kind,
            )
            && ((na1 == na2 && nb1 == nb2)
                || (*op1 == AstBinaryOp::Add && na1 == nb2 && nb1 == na2))
            && cenv.get(na1) == Some(&AstType::uint(64))
            && cenv.get(nb1) == Some(&AstType::uint(64))
        {
            return Some(Some(lp.clone()));
        }
    }
    None
}

fn count_pair_uses_in_expr(
    e: &AstExpr,
    lo: &str,
    hi: &str,
    in_bool: bool,
    lo_ok: &mut usize,
    hi_ok: &mut usize,
    d: usize,
) {
    if d > MAX_AST_DEPTH {
        return;
    }
    if let Some((pl, ph)) = match_u64_recombine(e)
        && pl == lo
        && ph == hi
    {
        *lo_ok += 1;
        *hi_ok += 1;
        return;
    }
    if in_bool
        && let AstExprKind::Binary {
            op: AstBinaryOp::BitOr,
            lhs,
            rhs,
        } = &e.kind
        && matches!(
            (&peel_uint_casts_min(lhs, 32).kind, &peel_uint_casts_min(rhs, 32).kind),
            (AstExprKind::Var(a), AstExprKind::Var(b)) if (a == lo && b == hi) || (a == hi && b == lo)
        )
    {
        *lo_ok += 1;
        *hi_ok += 1;
        return;
    }
    match &e.kind {
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            arg,
        } => count_pair_uses_in_expr(arg, lo, hi, true, lo_ok, hi_ok, d + 1),
        AstExprKind::Binary {
            op: AstBinaryOp::LogAnd | AstBinaryOp::LogOr,
            lhs,
            rhs,
        } => {
            count_pair_uses_in_expr(lhs, lo, hi, true, lo_ok, hi_ok, d + 1);
            count_pair_uses_in_expr(rhs, lo, hi, true, lo_ok, hi_ok, d + 1);
        }
        _ => for_each_child_expr(e, &mut |c| {
            count_pair_uses_in_expr(c, lo, hi, false, lo_ok, hi_ok, d + 1);
        }),
    }
}

fn match_u64_recombine(e: &AstExpr) -> Option<(&str, &str)> {
    let AstExprKind::Binary {
        op: AstBinaryOp::BitOr,
        lhs,
        rhs,
    } = &e.kind
    else {
        return None;
    };
    fn as_hi(x: &AstExpr) -> Option<&str> {
        let px = peel_uint_casts_min(x, 64);
        let AstExprKind::Binary {
            op: AstBinaryOp::Shl,
            lhs: sl,
            rhs: sr,
        } = &px.kind
        else {
            return None;
        };
        if !matches!(sr.kind, AstExprKind::IntLit(32)) || px.ty.bit_width() < 64 {
            return None;
        }
        match &peel_uint_casts_min(sl, 32).kind {
            AstExprKind::Var(n) => Some(n.as_str()),
            _ => None,
        }
    }
    fn as_lo(x: &AstExpr) -> Option<&str> {
        match &x.kind {
            AstExprKind::Cast {
                target:
                    AstType::Int {
                        bits: 32,
                        signed: false,
                    },
                expr: inn,
            } => match &inn.kind {
                AstExprKind::Var(n) => Some(n.as_str()),
                _ => None,
            },
            AstExprKind::Cast {
                target:
                    AstType::Int {
                        bits: 64,
                        signed: false,
                    },
                expr: inn,
            } => match &inn.kind {
                AstExprKind::Cast {
                    target:
                        AstType::Int {
                            bits: 32,
                            signed: false,
                        },
                    expr: i2,
                } => match &i2.kind {
                    AstExprKind::Var(n) => Some(n.as_str()),
                    _ => None,
                },
                AstExprKind::Var(n) if inn.ty == AstType::uint(32) => Some(n.as_str()),
                _ => None,
            },
            AstExprKind::Var(n) if x.ty == AstType::uint(32) => Some(n.as_str()),
            _ => None,
        }
    }
    if let (Some(h), Some(l)) = (as_hi(lhs), as_lo(rhs)) {
        Some((l, h))
    } else if let (Some(h), Some(l)) = (as_hi(rhs), as_lo(lhs)) {
        Some((l, h))
    } else {
        None
    }
}

fn fold_split_u64_in_block(
    stmts: &mut Vec<AstStmt>,
    pctx: &PairCtx<'_>,
    pair_map: &mut FastMap<String, String>,
    dead_vars: &mut FastSet<String>,
    d: usize,
) {
    let (cenv, stats, reads, hi_aliases, match_u32_deref) = (
        pctx.cenv,
        pctx.stats,
        pctx.reads,
        pctx.hi_aliases,
        pctx.match_u32_deref,
    );
    if d > MAX_AST_DEPTH {
        return;
    }
    let single_def_u32_or_64 = |n: &str| {
        matches!(
            cenv.get(n),
            Some(AstType::Int {
                bits: 32 | 64,
                signed: false
            })
        ) && stats
            .get(n)
            .is_some_and(|st| !st.is_param && !st.addr_taken && st.defs == 1)
    };
    let mut i = 0usize;
    while i + 1 < stmts.len() {
        // Pattern 1: `uint32/64_t lo = *(u32 *)p; [p_hi = p + 4;] uint32/64_t hi = *(u32 *)p_hi;`
        if let AstStmtKind::VarDecl {
            var: lo_v,
            init: Some(lo_e),
        } = &stmts[i].kind
            && single_def_u32_or_64(&lo_v.name)
            && let Some((p1, false)) = match_u32_deref(lo_e)
        {
            let hi_idx = if matches!(&stmts[i + 1].kind, AstStmtKind::VarDecl { var, .. } if hi_aliases.contains_key(&var.name))
                && i + 2 < stmts.len()
            {
                i + 2
            } else {
                i + 1
            };
            if let AstStmtKind::VarDecl {
                var: hi_v,
                init: Some(hi_e),
            } = &stmts[hi_idx].kind
                && single_def_u32_or_64(&hi_v.name)
                && let Some((p2, true)) = match_u32_deref(hi_e)
                && p1 == p2
            {
                let (mut lo_ok, mut hi_ok) = (0usize, 0usize);
                walk_stmts(&stmts[hi_idx + 1..], 0, &mut |s| match &s.kind {
                    AstStmtKind::If { cond, .. }
                    | AstStmtKind::While { cond, .. }
                    | AstStmtKind::DoWhile { cond, .. } => {
                        count_pair_uses_in_expr(
                            cond, &lo_v.name, &hi_v.name, true, &mut lo_ok, &mut hi_ok, 0,
                        );
                    }
                    AstStmtKind::Return(Some(e))
                    | AstStmtKind::Expr(e)
                    | AstStmtKind::VarDecl { init: Some(e), .. } => {
                        count_pair_uses_in_expr(
                            e, &lo_v.name, &hi_v.name, false, &mut lo_ok, &mut hi_ok, 0,
                        );
                    }
                    AstStmtKind::Assign { lhs, rhs } => {
                        count_pair_uses_in_expr(
                            lhs, &lo_v.name, &hi_v.name, false, &mut lo_ok, &mut hi_ok, 0,
                        );
                        count_pair_uses_in_expr(
                            rhs, &lo_v.name, &hi_v.name, false, &mut lo_ok, &mut hi_ok, 0,
                        );
                    }
                    _ => {}
                });
                if lo_ok > 0
                    && lo_ok == reads.get(&lo_v.name).copied().unwrap_or(0)
                    && hi_ok == reads.get(&hi_v.name).copied().unwrap_or(0)
                {
                    let orig = stmts[i].origin_addr;
                    let lo_name = lo_v.name.clone();
                    let hi_name = hi_v.name.clone();
                    let deref64 = AstExpr::new(
                        AstExprKind::Unary {
                            op: AstUnaryOp::Deref,
                            arg: Box::new(AstExpr::var(p1, AstType::ptr(AstType::uint(64)), orig)),
                        },
                        AstType::uint(64),
                        orig,
                    );
                    if let AstStmtKind::VarDecl {
                        var,
                        init: Some(ie),
                    } = &mut stmts[i].kind
                    {
                        var.ty = AstType::uint(64);
                        *ie = deref64;
                    }
                    pair_map.insert(hi_name.clone(), lo_name);
                    dead_vars.insert(hi_name);
                    i = hi_idx + 1;
                    continue;
                }
            }
        }
        // Pattern 2: `uint64_t lo = E; uint64_t hi = (u32)(E >> 32); *(u32 *)p = lo; *(u32 *)p_hi = hi;`
        if i + 3 < stmts.len()
            && let AstStmtKind::VarDecl {
                var: lo_v,
                init: Some(lo_e),
            } = &stmts[i].kind
            && let AstStmtKind::VarDecl {
                var: hi_v,
                init: Some(hi_e),
            } = &stmts[i + 1].kind
            && single_def_u32_or_64(&lo_v.name)
            && single_def_u32_or_64(&hi_v.name)
            && let Some(full_lo_opt) = match_hi32_full_u64(hi_e, &lo_v.name, lo_e, cenv)
            && let AstStmtKind::Assign { lhs: sl1, rhs: sr1 } = &stmts[i + 2].kind
            && let AstStmtKind::Assign { lhs: sl2, rhs: sr2 } = &stmts[i + 3].kind
            && let Some((p1, false)) = match_u32_deref(sl1)
            && let Some((p2, true)) = match_u32_deref(sl2)
            && p1 == p2
            && matches!(&peel_uint_casts_min(sr1, 32).kind, AstExprKind::Var(n) if n == &lo_v.name)
            && matches!(&peel_uint_casts_min(sr2, 32).kind, AstExprKind::Var(n) if n == &hi_v.name)
        {
            let (mut lo_ok, mut hi_ok) = (0usize, 0usize);
            walk_stmts(&stmts[i + 4..], 0, &mut |s| match &s.kind {
                AstStmtKind::Return(Some(e))
                | AstStmtKind::Expr(e)
                | AstStmtKind::VarDecl { init: Some(e), .. } => {
                    count_pair_uses_in_expr(
                        e, &lo_v.name, &hi_v.name, false, &mut lo_ok, &mut hi_ok, 0,
                    );
                }
                AstStmtKind::Assign { rhs, .. } => {
                    count_pair_uses_in_expr(
                        rhs, &lo_v.name, &hi_v.name, false, &mut lo_ok, &mut hi_ok, 0,
                    );
                }
                _ => {}
            });
            let lo_was_u32 = lo_v.ty != AstType::uint(64);
            let lo_safe = (!lo_was_u32 && full_lo_opt.is_none())
                || lo_ok + 1 == reads.get(&lo_v.name).copied().unwrap_or(0);
            if lo_safe && hi_ok + 1 == reads.get(&hi_v.name).copied().unwrap_or(0) {
                let orig = stmts[i + 2].origin_addr;
                let lo_name = lo_v.name.clone();
                let hi_name = hi_v.name.clone();
                if let AstStmtKind::VarDecl {
                    var,
                    init: Some(ie),
                } = &mut stmts[i].kind
                {
                    var.ty = AstType::uint(64);
                    if let Some(full_lo) = full_lo_opt {
                        *ie = full_lo;
                    } else if lo_was_u32 {
                        let p = peel_uint_casts_min(ie, 64);
                        if p.ty == AstType::uint(64) {
                            *ie = p.clone();
                        }
                    }
                }
                stmts[i + 2] = AstStmt::new(
                    AstStmtKind::Assign {
                        lhs: AstExpr::new(
                            AstExprKind::Unary {
                                op: AstUnaryOp::Deref,
                                arg: Box::new(AstExpr::var(
                                    p1,
                                    AstType::ptr(AstType::uint(64)),
                                    orig,
                                )),
                            },
                            AstType::uint(64),
                            orig,
                        ),
                        rhs: AstExpr::var(lo_name.clone(), AstType::uint(64), orig),
                    },
                    orig,
                );
                stmts.remove(i + 3);
                pair_map.insert(hi_name.clone(), lo_name);
                dead_vars.insert(hi_name);
                i += 3;
                continue;
            }
        }
        i += 1;
    }
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                fold_split_u64_in_block(then_body, pctx, pair_map, dead_vars, d + 1);
                if let Some(eb) = else_body {
                    fold_split_u64_in_block(eb, pctx, pair_map, dead_vars, d + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => {
                fold_split_u64_in_block(body, pctx, pair_map, dead_vars, d + 1)
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    fold_split_u64_in_block(&mut a.body, pctx, pair_map, dead_vars, d + 1);
                }
                if let Some(df) = default {
                    fold_split_u64_in_block(df, pctx, pair_map, dead_vars, d + 1);
                }
            }
            _ => {}
        }
    }
}

fn rewrite_u64_pair_uses(stmts: &mut [AstStmt], pair_map: &FastMap<String, String>) {
    fn rw(e: &mut AstExpr, pair_map: &FastMap<String, String>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        if let Some((lo, hi)) = match_u64_recombine(e)
            && pair_map.get(hi).is_some_and(|l| l == lo)
        {
            *e = AstExpr::var(lo.to_string(), AstType::uint(64), e.origin_addr);
            return;
        }
        if let AstExprKind::Binary {
            op: AstBinaryOp::BitOr,
            lhs,
            rhs,
        } = &e.kind
            && let (AstExprKind::Var(a), AstExprKind::Var(b)) = (
                &peel_uint_casts_min(lhs, 32).kind,
                &peel_uint_casts_min(rhs, 32).kind,
            )
        {
            if pair_map.get(b).is_some_and(|l| l == a) {
                *e = AstExpr::var(a.clone(), AstType::uint(64), e.origin_addr);
                return;
            }
            if pair_map.get(a).is_some_and(|l| l == b) {
                *e = AstExpr::var(b.clone(), AstType::uint(64), e.origin_addr);
                return;
            }
        }
        for_each_child_expr_mut(e, &mut |c| rw(c, pair_map, d + 1));
    }
    walk_stmt_exprs_mut(stmts, 0, &mut |e, _| rw(e, pair_map, 0));
}

struct ChunkRef {
    base_var: String,
    base_is_const: bool,
    field_name: String,
    elem_ty: AstType,
    elem_tid: gndli_core::TypeId,
    elem_sz: u64,
    arr_len: u64,
    idx_expr: AstExpr,
    chunk_off: u64,
    chunk_bytes: u64,
}

/// Return `true` when `tid` is a struct/scalar/array with zero padding bytes (so C11 struct
/// assignment preserves every byte identically to raw integer-chunk loads/stores, §6.2.6.1p6).
fn type_has_no_padding(
    store: &gndli_core::TypeStore,
    tid: gndli_core::TypeId,
    depth: usize,
) -> bool {
    if depth > 8 {
        return false;
    }
    let r = store.resolve_typedefs(tid).unwrap_or(tid);
    match store.get(r) {
        Some(TypeDef::Int { bits, .. }) => matches!(bits, 8 | 16 | 32 | 64 | 128),
        Some(TypeDef::Float { bits }) => matches!(bits, 32 | 64),
        Some(TypeDef::Pointer { size, .. }) => matches!(size, 4 | 8),
        Some(TypeDef::Bool) => true,
        Some(TypeDef::Array { elem, len }) => {
            *len > 0 && type_has_no_padding(store, *elem, depth + 1)
        }
        Some(TypeDef::Struct { size, fields, .. }) => {
            if *size == 0 || fields.is_empty() {
                return false;
            }
            let mut spans: Vec<(u64, u64)> = Vec::with_capacity(fields.len());
            for f in fields {
                if !type_has_no_padding(store, f.ty, depth + 1) {
                    return false;
                }
                let Ok(Some(fsz)) = store.size_of(f.ty) else {
                    return false;
                };
                let Some(end) = f.offset.checked_add(fsz) else {
                    return false;
                };
                spans.push((f.offset, end));
            }
            spans.sort_unstable();
            let mut cur = 0u64;
            for (lo, hi) in spans {
                if lo != cur {
                    return false;
                }
                cur = hi;
            }
            cur == *size
        }
        _ => false,
    }
}

fn match_struct_arr_chunk(
    e: &AstExpr,
    cenv: &FastMap<String, AstType>,
    store: &gndli_core::TypeStore,
    ptr_bits: u16,
) -> Option<ChunkRef> {
    let AstExprKind::Unary {
        op: AstUnaryOp::Deref,
        arg,
    } = &e.kind
    else {
        return None;
    };
    let chunk_bytes = match e.ty {
        AstType::Int {
            bits: b @ (32 | 64),
            ..
        } => u64::from(b / 8),
        _ => return None,
    };
    // Flatten `Add` chain into `(base_var, idx * stride, const_off)`.
    let mut terms = Vec::new();
    fn collect_add<'a>(x: &'a AstExpr, ptr_bits: u16, out: &mut Vec<&'a AstExpr>, d: usize) {
        if d > 4 {
            out.push(x);
            return;
        }
        let p = peel_non_narrow_casts(x, ptr_bits, ptr_bits);
        let p_wide = p.ty.is_ptr() || (p.ty.is_int_or_bool() && p.ty.bit_width() >= ptr_bits);
        if p_wide
            && let AstExprKind::Binary {
                op: AstBinaryOp::Add,
                lhs,
                rhs,
            } = &p.kind
        {
            collect_add(lhs, ptr_bits, out, d + 1);
            collect_add(rhs, ptr_bits, out, d + 1);
        } else {
            out.push(p);
        }
    }
    collect_add(arg, ptr_bits, &mut terms, 0);
    let mut base_var: Option<&str> = None;
    let mut scaled: Option<(AstExpr, u64)> = None;
    let mut const_off = 0u64;
    for t in terms {
        match &t.kind {
            AstExprKind::IntLit(v)
                if crate::display_struct_stores::is_nonneg_int_mask_within(t, 64) =>
            {
                let Ok(vu) = u64::try_from(*v) else {
                    return None;
                };
                const_off = const_off.checked_add(vu)?;
            }
            AstExprKind::Var(n)
                if base_var.is_none()
                    && cenv
                        .get(n)
                        .is_some_and(|ty| struct_ptr_info(ty, store).is_some()) =>
            {
                base_var = Some(n.as_str());
            }
            AstExprKind::Binary {
                op: AstBinaryOp::Mul,
                lhs,
                rhs,
            } if scaled.is_none()
                && !t.ty.is_ptr()
                && t.ty.is_int_or_bool()
                && t.ty.bit_width() >= ptr_bits
                && !lhs.ty.is_ptr()
                && lhs.ty.is_int_or_bool()
                && lhs.ty.bit_width() >= ptr_bits =>
            {
                if crate::display_struct_stores::is_nonneg_int_mask_within(rhs, 64)
                    && let AstExprKind::IntLit(k) = rhs.kind
                    && let Ok(ku) = u64::try_from(k)
                {
                    scaled = Some((lhs.as_ref().clone(), ku));
                } else if crate::display_struct_stores::is_nonneg_int_mask_within(lhs, 64)
                    && let AstExprKind::IntLit(k) = lhs.kind
                    && let Ok(ku) = u64::try_from(k)
                {
                    scaled = Some((rhs.as_ref().clone(), ku));
                } else {
                    return None;
                }
            }
            AstExprKind::Binary {
                op: AstBinaryOp::Shl,
                lhs,
                rhs,
            } if scaled.is_none()
                && !t.ty.is_ptr()
                && t.ty.is_int_or_bool()
                && t.ty.bit_width() >= ptr_bits
                && !lhs.ty.is_ptr()
                && lhs.ty.is_int_or_bool()
                && lhs.ty.bit_width() >= ptr_bits =>
            {
                if let AstExprKind::IntLit(s) = rhs.kind
                    && (1..=8).contains(&s)
                {
                    scaled = Some((lhs.as_ref().clone(), 1u64 << (s as u32)));
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
    let bv = base_var?;
    let (idx_expr, stride) = scaled?;
    if !idx_expr.is_pure() {
        return None;
    }
    let bv_ty = cenv.get(bv)?;
    let base_is_const = matches!(bv_ty, AstType::Ptr { is_const: true, .. });
    let (stid, _) = struct_ptr_info(bv_ty, store)?;
    let TypeDef::Struct { fields, .. } = store.get(stid)? else {
        return None;
    };
    for f in fields {
        if f.name.is_empty() || const_off < f.offset {
            continue;
        }
        let fr = store.resolve_typedefs(f.ty).unwrap_or(f.ty);
        let Some(TypeDef::Array { elem, len }) = store.get(fr) else {
            continue;
        };
        let er = store.resolve_typedefs(*elem).unwrap_or(*elem);
        if !matches!(store.get(er), Some(TypeDef::Struct { .. })) {
            continue;
        }
        let Ok(Some(esz)) = store.size_of(er) else {
            continue;
        };
        let rel = const_off - f.offset;
        if esz == stride
            && rel.checked_add(chunk_bytes).is_some_and(|end| end <= esz)
            && type_has_no_padding(store, er, 0)
        {
            return Some(ChunkRef {
                base_var: bv.to_string(),
                base_is_const,
                field_name: sanitize_c_ident(&f.name, "field"),
                elem_ty: crate::display_refine::display_struct_ast_type(store, er),
                elem_tid: er,
                elem_sz: esz,
                arr_len: *len,
                idx_expr,
                chunk_off: rel,
                chunk_bytes,
            });
        }
    }
    None
}

fn make_chunk_elem_lval(
    cr: &ChunkRef,
    cenv: &FastMap<String, AstType>,
    origin: Option<gndli_core::Address>,
) -> AstExpr {
    let bty = cenv
        .get(&cr.base_var)
        .cloned()
        .unwrap_or_else(|| AstType::ptr(AstType::uint(8)));
    let arr_e = AstExpr::new(
        AstExprKind::Member {
            base: Box::new(AstExpr::var(cr.base_var.clone(), bty, origin)),
            field: cr.field_name.clone(),
            is_arrow: true,
        },
        AstType::Array {
            elem: Box::new(cr.elem_ty.clone()),
            len: cr.arr_len,
        },
        origin,
    );
    AstExpr::new(
        AstExprKind::Index {
            base: Box::new(arr_e),
            index: Box::new(cr.idx_expr.clone()),
        },
        cr.elem_ty.clone(),
        origin,
    )
}

/// Collapse raw 4/8-byte struct-element save/restore sequences (e.g. `t0 = *(u64*)(h + i*16);
/// t1 = *(u64*)(h + i*16 + 8); h->items[i] = h->items[j]; *(u64*)(h + j*16) = t0;
/// *(u64*)(h + j*16 + 8) = t1;`) into `S tmp = h->items[i]; ... h->items[j] = tmp;`.
pub(crate) fn fold_struct_chunk_save_restore(
    func: &mut AstFunc,
    view: &ProgramView,
    ptr_bits: u16,
) {
    if !crate::display_ptr_opt::ast_within_depth(&func.body) {
        return;
    }
    let store = view.types();
    let cenv = collect_consistent_env(func);
    let stats = crate::display_slots::collect_var_stats(func);
    let mut reads = new_fast_map();
    count_non_lhs_reads(&func.body, &mut reads, 0);
    let mut used_names: BTreeSet<String> =
        crate::display_spill_promote::collect_all_var_names(func);
    let mut counter = 0usize;
    fn rec(
        stmts: &mut Vec<AstStmt>,
        sctx: &SwapCtx<'_>,
        used_names: &mut BTreeSet<String>,
        counter: &mut usize,
        d: usize,
    ) {
        let (cenv, stats, reads, store, ptr_bits) =
            (sctx.cenv, sctx.stats, sctx.reads, sctx.store, sctx.ptr_bits);
        if d > MAX_AST_DEPTH {
            return;
        }
        let mut i = 0usize;
        while i + 1 < stmts.len() {
            let load_of = |s: &AstStmt| -> Option<(String, ChunkRef)> {
                let (n, rhs) = match &s.kind {
                    AstStmtKind::Assign { lhs, rhs } => match &lhs.kind {
                        AstExprKind::Var(n) => (n.as_str(), rhs),
                        _ => return None,
                    },
                    AstStmtKind::VarDecl { var, init: Some(e) } => (var.name.as_str(), e),
                    _ => return None,
                };
                if stats
                    .get(n)
                    .is_none_or(|st| st.is_param || st.addr_taken || st.defs != 1)
                    || reads.get(n).copied().unwrap_or(0) != 1
                {
                    return None;
                }
                let cr = match_struct_arr_chunk(rhs, cenv, store, ptr_bits)?;
                let want_bits = (cr.chunk_bytes * 8) as u16;
                if !matches!(cenv.get(n), Some(AstType::Int { bits, .. }) if *bits == want_bits) {
                    return None;
                }
                Some((n.to_string(), cr))
            };
            let Some((t0, c0)) = load_of(&stmts[i]) else {
                i += 1;
                continue;
            };
            if c0.chunk_off != 0 || !c0.elem_sz.is_multiple_of(c0.chunk_bytes) {
                i += 1;
                continue;
            }
            let nchunks = (c0.elem_sz / c0.chunk_bytes) as usize;
            if !(2..=MAX_STRUCT_CHUNKS).contains(&nchunks) || i + 2 * nchunks > stmts.len() {
                i += 1;
                continue;
            }
            let mut temps = vec![t0];
            let mut loads_ok = true;
            for k in 1..nchunks {
                let Some((tk, ck)) = load_of(&stmts[i + k]) else {
                    loads_ok = false;
                    break;
                };
                if ck.base_var != c0.base_var
                    || ck.field_name != c0.field_name
                    || ck.elem_tid != c0.elem_tid
                    || ck.chunk_bytes != c0.chunk_bytes
                    || ck.chunk_off != (k as u64) * c0.chunk_bytes
                    || !expr_struct_eq(&ck.idx_expr, &c0.idx_expr, 0)
                    || temps.contains(&tk)
                {
                    loads_ok = false;
                    break;
                }
                temps.push(tk);
            }
            if !loads_ok {
                i += 1;
                continue;
            }
            // Search forward within `MAX_SWAP_SPAN` straight-line statements for the matching store.
            let search_end = (i + nchunks + MAX_SWAP_SPAN).min(stmts.len() + 1 - nchunks);
            let mut found_store: Option<(usize, ChunkRef)> = None;
            for si in (i + nchunks)..search_end {
                if !matches!(
                    stmts[si].kind,
                    AstStmtKind::Assign { .. } | AstStmtKind::VarDecl { .. }
                ) {
                    break;
                }
                let store_of = |s: &AstStmt, expect_t: &str| -> Option<ChunkRef> {
                    let AstStmtKind::Assign { lhs, rhs } = &s.kind else {
                        return None;
                    };
                    if !matches!(&rhs.kind, AstExprKind::Var(n) if n == expect_t) {
                        return None;
                    }
                    match_struct_arr_chunk(lhs, cenv, store, ptr_bits)
                };
                let Some(d0) = store_of(&stmts[si], &temps[0]) else {
                    continue;
                };
                if d0.base_is_const
                    || d0.elem_tid != c0.elem_tid
                    || d0.chunk_off != 0
                    || d0.chunk_bytes != c0.chunk_bytes
                {
                    continue;
                }
                let all_match = (1..nchunks).all(|k| {
                    store_of(&stmts[si + k], &temps[k]).is_some_and(|dk| {
                        dk.base_var == d0.base_var
                            && dk.field_name == d0.field_name
                            && dk.elem_tid == d0.elem_tid
                            && dk.chunk_bytes == d0.chunk_bytes
                            && dk.chunk_off == (k as u64) * d0.chunk_bytes
                            && expr_struct_eq(&dk.idx_expr, &d0.idx_expr, 0)
                    })
                });
                if all_match {
                    found_store = Some((si, d0));
                    break;
                }
            }
            let Some((si, d0)) = found_store else {
                i += 1;
                continue;
            };
            let tmp_name = loop {
                *counter += 1;
                let cand = if *counter == 1 {
                    "tmp".to_string()
                } else {
                    format!("tmp_{}", *counter)
                };
                if used_names.insert(cand.clone()) {
                    break cand;
                }
            };
            let s_orig = stmts[si].origin_addr;
            let l_orig = stmts[i].origin_addr;
            let dst_lval = make_chunk_elem_lval(&d0, cenv, s_orig);
            let src_lval = make_chunk_elem_lval(&c0, cenv, l_orig);
            let ety = c0.elem_ty.clone();
            stmts.drain(si + 1..si + nchunks);
            stmts[si] = AstStmt::new(
                AstStmtKind::Assign {
                    lhs: dst_lval,
                    rhs: AstExpr::var(tmp_name.clone(), ety.clone(), s_orig),
                },
                s_orig,
            );
            stmts.drain(i + 1..i + nchunks);
            stmts[i] = AstStmt::new(
                AstStmtKind::VarDecl {
                    var: AstVar {
                        name: tmp_name,
                        ty: ety,
                        type_id: Some(c0.elem_tid),
                        stack_offset: None,
                    },
                    init: Some(src_lval),
                },
                l_orig,
            );
            i += 1;
        }
        for s in stmts {
            match &mut s.kind {
                AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    rec(then_body, sctx, used_names, counter, d + 1);
                    if let Some(eb) = else_body {
                        rec(eb, sctx, used_names, counter, d + 1);
                    }
                }
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::For { body, .. }
                | AstStmtKind::Block(body) => {
                    rec(body, sctx, used_names, counter, d + 1);
                }
                AstStmtKind::Switch { arms, default, .. } => {
                    for a in arms {
                        rec(&mut a.body, sctx, used_names, counter, d + 1);
                    }
                    if let Some(df) = default {
                        rec(df, sctx, used_names, counter, d + 1);
                    }
                }
                _ => {}
            }
        }
    }
    let sctx = SwapCtx {
        cenv: &cenv,
        stats: &stats,
        reads: &reads,
        store,
        ptr_bits,
    };
    rec(&mut func.body, &sctx, &mut used_names, &mut counter, 0);
}
