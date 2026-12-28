// SPDX-License-Identifier: MIT OR Apache-2.0
//! Display-only biased/pre-decremented pointer folding, 2D-array row indexing, signed/element
//! pointer-cursor retyping, 32-bit LE split 64-bit load/store folding, and typed struct-chunk
//! save/restore recovery.
//!
//! Runs strictly on the display AST clone (leaving `out.ast` untouched for compilable TU export).

use std::collections::BTreeSet;

use gndli_core::{Endianness, FastMap, FastSet, ProgramView, new_fast_map, new_fast_set};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, MAX_AST_DEPTH,
};
use crate::display_ptr_opt::{ast_within_depth, count_non_lhs_reads, peel_non_narrow_casts};
use crate::display_refine::{
    for_each_child_expr, for_each_child_expr_mut, walk_stmt_exprs_mut, walk_stmts,
};
use crate::display_type_opt::collect_consistent_env;
use crate::print_c_fmt::is_byte_ptr_or_array;

/// Maximum positive byte bias `K` folded from `base - K`.
const MAX_PTR_BIAS: u64 = 64;

/// Run all biased-pointer, cursor-retyping, split-u64, and struct-swap display passes.
pub(crate) fn run_bias_and_pair_opts(func: &mut AstFunc, view: &ProgramView) {
    if !ast_within_depth(&func.body) {
        return;
    }
    let ptr_bytes = view
        .default_space()
        .map_or(8u64, |s| u64::from(s.addr_bytes.max(1)));
    if ptr_bytes != 4 && ptr_bytes != 8 {
        return;
    }
    let ptr_bits = (ptr_bytes * 8) as u16;
    if view.endian() == Endianness::Little {
        crate::display_pair_opt::fold_split_u64_pairs(func, ptr_bits, view.endian());
    }
    crate::display_pair_opt::fold_struct_chunk_save_restore(func, view, ptr_bits);
    crate::display_ptr_retype::retype_same_width_signed_ptrs(func, ptr_bits);
    crate::display_ptr_retype::retype_strided_u8_ptrs(func, ptr_bits);
    crate::display_ptr_retype::simplify_same_width_sign_deref_assign(func, ptr_bits);
    fold_biased_byte_ptrs(func, ptr_bits);
    normalize_predec_loop_cursors(func, ptr_bits);
}

fn is_ptr_width_ty(ty: &AstType, ptr_bits: u16) -> bool {
    ty.is_ptr() || matches!(ty, AstType::Int { bits, .. } if *bits >= ptr_bits)
}

fn is_const_byte_ptr(ty: &AstType) -> bool {
    matches!(ty, AstType::Ptr { is_const: true, .. })
        || matches!(ty, AstType::Named { name, .. } if name == "const char *")
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ByteElemKind {
    U8,
    I8,
    Char,
}

fn byte_elem_kind(ty: &AstType) -> Option<ByteElemKind> {
    match ty {
        AstType::Array { elem, .. } | AstType::Ptr { pointee: elem, .. } => match elem.as_ref() {
            AstType::Int {
                bits: 8,
                signed: false,
            } => Some(ByteElemKind::U8),
            AstType::Int {
                bits: 8,
                signed: true,
            } => Some(ByteElemKind::I8),
            AstType::Named { name, .. } if name == "char" => Some(ByteElemKind::Char),
            _ => None,
        },
        AstType::Named { name, .. } if name == "const char *" || name == "char *" => {
            Some(ByteElemKind::Char)
        }
        _ => None,
    }
}

fn same_byte_elem(a: &AstType, b: &AstType) -> bool {
    byte_elem_kind(a).is_some_and(|ka| byte_elem_kind(b) == Some(ka))
}

/// Return the resolved `AstType` of `idx` when `idx - k` computes the exact same pointer offset as
/// `(base - k) + idx` without sub-pointer-width wraparound or signed-overflow UB:
/// - `IntLit`: must be non-negative (after `sext_u128` for signed types) and `>= k`.
/// - `Var`: must be present in `cenv` with `cenv[n] == idx.ty` (rejecting shadowed/stale `Var.ty`).
/// - Integer width must be `>= ptr_bits` (for `signed`, `make_idx_minus_k` emits an unsigned
///   `bits`-wide literal `k` so C11 §6.3.1.8 converts to unsigned mod-`2^bits` with zero UB).
fn resolved_safe_index_ty(
    idx: &AstExpr,
    k: u64,
    ptr_bits: u16,
    cenv: &FastMap<String, AstType>,
) -> Option<AstType> {
    if let AstExprKind::IntLit(v) = idx.kind {
        let b = match idx.ty {
            AstType::Int {
                bits: b @ (8 | 16 | 32 | 64),
                signed: true,
            } => {
                let sv = gndli_ir::sext_u128(v & gndli_ir::bit_mask(b), b);
                if sv < 0 || (sv as u128) < u128::from(k) {
                    return None;
                }
                b
            }
            AstType::Int {
                bits: b @ (8 | 16 | 32 | 64),
                signed: false,
            } => {
                let mv = v & gndli_ir::bit_mask(b);
                if mv < u128::from(k) {
                    return None;
                }
                b
            }
            _ => return None,
        };
        return Some(AstType::uint(b.max(32)));
    }
    let ty = match &idx.kind {
        AstExprKind::Var(n) => cenv.get(n).filter(|t| *t == &idx.ty)?,
        _ => &idx.ty,
    };
    match ty {
        AstType::Int {
            bits: b @ (32 | 64),
            ..
        } if *b == ptr_bits => Some(ty.clone()),
        AstType::Int {
            bits: b @ (32 | 64),
            signed: false,
        } if *b >= ptr_bits => Some(ty.clone()),
        _ => None,
    }
}

struct BiasedBase<'a> {
    name: &'a str,
    ty: AstType,
    k: u64,
}

fn match_biased_byte_base<'a>(
    e: &'a AstExpr,
    cenv: &FastMap<String, AstType>,
    ptr_bits: u16,
) -> Option<BiasedBase<'a>> {
    let p = peel_non_narrow_casts(e, ptr_bits, ptr_bits);
    if !is_ptr_width_ty(&p.ty, ptr_bits) {
        return None;
    }
    let AstExprKind::Binary {
        op: AstBinaryOp::Sub,
        lhs,
        rhs,
    } = &p.kind
    else {
        return None;
    };
    if !crate::display_struct_stores::is_nonneg_int_mask_within(rhs, ptr_bits) {
        return None;
    }
    let AstExprKind::IntLit(k) = rhs.kind else {
        return None;
    };
    let Ok(ku) = u64::try_from(k) else {
        return None;
    };
    if ku == 0 || ku > MAX_PTR_BIAS {
        return None;
    }
    let lp = peel_non_narrow_casts(lhs, ptr_bits, ptr_bits);
    let AstExprKind::Var(bn) = &lp.kind else {
        return None;
    };
    let bty = cenv.get(bn)?;
    if !is_byte_ptr_or_array(bty) {
        return None;
    }
    Some(BiasedBase {
        name: bn.as_str(),
        ty: bty.clone(),
        k: ku,
    })
}

fn make_idx_minus_k(
    idx: &AstExpr,
    idx_ty: &AstType,
    k: u64,
    origin: Option<gndli_core::Address>,
) -> AstExpr {
    let bits = idx_ty.bit_width().clamp(32, 64);
    if let AstExprKind::IntLit(v) = idx.kind {
        let mv = v & gndli_ir::bit_mask(idx.ty.bit_width().clamp(8, 64));
        if mv >= u128::from(k) {
            return AstExpr::int_lit(mv - u128::from(k), bits, false, origin);
        }
    }
    // Always use an unsigned `bits`-wide subtrahend (`bits >= ptr_bits`) so `idx - k` executes in
    // unsigned modulo-`2^bits` arithmetic (avoiding C11 signed-overflow UB at `INT_MIN - k`).
    let k_lit = AstExpr::int_lit(u128::from(k), bits, false, origin);
    AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Sub,
            lhs: Box::new(idx.clone()),
            rhs: Box::new(k_lit),
        },
        AstType::uint(bits),
        origin,
    )
}

/// Fold `((base - K) + idx)` -> `base + (idx - K)` and single-def immutable `p = base - K`
/// aliases used only as `p[idx]` / `p + idx` into `base[idx - K]` / `base + (idx - K)`.
fn fold_biased_byte_ptrs(func: &mut AstFunc, ptr_bits: u16) {
    let cenv = collect_consistent_env(func);
    // 1. Direct `((uint8_t *)(base - K) + idx)` -> `base + (idx - K)`.
    fn rw_direct(e: &mut AstExpr, cenv: &FastMap<String, AstType>, ptr_bits: u16, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        for_each_child_expr_mut(e, &mut |c| rw_direct(c, cenv, ptr_bits, d + 1));
        if let AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs,
            rhs,
        } = &e.kind
            && let Some(BiasedBase {
                name: bn,
                ty: bty,
                k,
            }) = match_biased_byte_base(lhs, cenv, ptr_bits)
            && !rhs.ty.is_ptr()
            && is_ptr_width_ty(&e.ty, ptr_bits)
            && same_byte_elem(&lhs.ty, &bty)
            && (!is_const_byte_ptr(&bty) || is_const_byte_ptr(&lhs.ty))
            && let Some(rty) = resolved_safe_index_ty(rhs, k, ptr_bits, cenv)
        {
            let origin = e.origin_addr;
            let new_idx = make_idx_minus_k(rhs, &rty, k, origin);
            let res_ty = match &bty {
                AstType::Array { elem, .. } => AstType::ptr(elem.as_ref().clone()),
                _ => bty.clone(),
            };
            *e = AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::Add,
                    lhs: Box::new(AstExpr::var(bn.to_string(), bty, origin)),
                    rhs: Box::new(new_idx),
                },
                res_ty,
                origin,
            );
        }
    }
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, _| {
        rw_direct(e, &cenv, ptr_bits, 0)
    });

    // 2. Single-def `p = base - K` aliases where `base` is immutable and every use of `p` is
    //    `p[idx]` or `p + idx` with `index_sub_safe`.
    let stats = crate::display_slots::collect_var_stats(func);
    struct BiasAlias {
        base: String,
        base_ty: AstType,
        k: u64,
    }
    let has_goto = crate::strip_goto_const::has_any_goto(&func.body);
    let mut cands: FastMap<String, BiasAlias> = new_fast_map();
    walk_stmts(&func.body, 0, &mut |s| {
        if let AstStmtKind::VarDecl { var, init: Some(e) } = &s.kind
            && cenv.get(&var.name) == Some(&var.ty)
            && is_byte_ptr_or_array(&var.ty)
            && stats
                .get(&var.name)
                .is_some_and(|st| !st.is_param && !st.addr_taken && st.defs == 1)
            && let Some(BiasedBase {
                name: bn,
                ty: bty,
                k,
            }) = match_biased_byte_base(e, &cenv, ptr_bits)
            && bn != var.name
            && same_byte_elem(&var.ty, &bty)
            && (!is_const_byte_ptr(&bty) || is_const_byte_ptr(&var.ty))
            && stats
                .get(bn)
                .is_some_and(|st| st.is_immutable_after_def() && (st.is_param || !has_goto))
        {
            cands.insert(
                var.name.clone(),
                BiasAlias {
                    base: bn.to_string(),
                    base_ty: bty,
                    k,
                },
            );
        }
    });
    if cands.is_empty() {
        return;
    }
    let mut bad = new_fast_set();
    let mut seen = new_fast_set();
    fn check_e(
        e: &AstExpr,
        cands: &FastMap<String, BiasAlias>,
        cenv: &FastMap<String, AstType>,
        bad: &mut FastSet<String>,
        seen: &mut FastSet<String>,
        ptr_bits: u16,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            bad.extend(cands.keys().cloned());
            return;
        }
        match &e.kind {
            AstExprKind::Index { base, index } => {
                if let AstExprKind::Var(n) = &base.kind
                    && let Some(ba) = cands.get(n)
                {
                    if resolved_safe_index_ty(index, ba.k, ptr_bits, cenv).is_some() {
                        seen.insert(n.clone());
                    } else {
                        bad.insert(n.clone());
                    }
                    check_e(index, cands, cenv, bad, seen, ptr_bits, d + 1);
                    return;
                }
            }
            AstExprKind::Binary {
                op: AstBinaryOp::Add,
                lhs,
                rhs,
            } => {
                if let AstExprKind::Var(n) = &peel_non_narrow_casts(lhs, ptr_bits, ptr_bits).kind
                    && let Some(ba) = cands.get(n)
                    && !rhs.ty.is_ptr()
                {
                    if is_ptr_width_ty(&e.ty, ptr_bits)
                        && same_byte_elem(&lhs.ty, &ba.base_ty)
                        && (!is_const_byte_ptr(&ba.base_ty) || is_const_byte_ptr(&lhs.ty))
                        && resolved_safe_index_ty(rhs, ba.k, ptr_bits, cenv).is_some()
                    {
                        seen.insert(n.clone());
                    } else {
                        bad.insert(n.clone());
                    }
                    check_e(rhs, cands, cenv, bad, seen, ptr_bits, d + 1);
                    return;
                }
            }
            AstExprKind::Var(n) if cands.contains_key(n) => {
                bad.insert(n.clone());
                return;
            }
            _ => {}
        }
        for_each_child_expr(e, &mut |c| {
            check_e(c, cands, cenv, bad, seen, ptr_bits, d + 1);
        });
    }
    crate::display_refine::walk_stmt_exprs(&func.body, 0, &mut |e| {
        check_e(e, &cands, &cenv, &mut bad, &mut seen, ptr_bits, 0);
    });
    cands.retain(|k, _| !bad.contains(k) && seen.contains(k));
    if cands.is_empty() {
        return;
    }
    fn rw_alias(
        e: &mut AstExpr,
        cands: &FastMap<String, BiasAlias>,
        cenv: &FastMap<String, AstType>,
        ptr_bits: u16,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        let origin = e.origin_addr;
        match &mut e.kind {
            AstExprKind::Index { base, index } => {
                rw_alias(index, cands, cenv, ptr_bits, d + 1);
                if let AstExprKind::Var(n) = &base.kind
                    && let Some(ba) = cands.get(n)
                    && let Some(ity) = resolved_safe_index_ty(index, ba.k, ptr_bits, cenv)
                {
                    let new_idx = make_idx_minus_k(index, &ity, ba.k, origin);
                    **base = AstExpr::var(ba.base.clone(), ba.base_ty.clone(), origin);
                    **index = new_idx;
                    return;
                }
                rw_alias(base, cands, cenv, ptr_bits, d + 1);
            }
            AstExprKind::Binary {
                op: AstBinaryOp::Add,
                lhs,
                rhs,
            } => {
                rw_alias(rhs, cands, cenv, ptr_bits, d + 1);
                if let AstExprKind::Var(n) = &peel_non_narrow_casts(lhs, ptr_bits, ptr_bits).kind
                    && let Some(ba) = cands.get(n)
                    && !rhs.ty.is_ptr()
                    && same_byte_elem(&lhs.ty, &ba.base_ty)
                    && (!is_const_byte_ptr(&ba.base_ty) || is_const_byte_ptr(&lhs.ty))
                    && let Some(rty) = resolved_safe_index_ty(rhs, ba.k, ptr_bits, cenv)
                {
                    let new_idx = make_idx_minus_k(rhs, &rty, ba.k, origin);
                    **lhs = AstExpr::var(ba.base.clone(), ba.base_ty.clone(), origin);
                    **rhs = new_idx;
                    return;
                }
                rw_alias(lhs, cands, cenv, ptr_bits, d + 1);
            }
            _ => for_each_child_expr_mut(e, &mut |c| rw_alias(c, cands, cenv, ptr_bits, d + 1)),
        }
    }
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, _| {
        rw_alias(e, &cands, &cenv, ptr_bits, 0)
    });
    remove_vardecls(&mut func.body, &cands.keys().cloned().collect(), 0);
}

pub(crate) fn remove_vardecls(stmts: &mut Vec<AstStmt>, names: &FastSet<String>, d: usize) {
    if d > MAX_AST_DEPTH {
        return;
    }
    stmts.retain(
        |s| !matches!(&s.kind, AstStmtKind::VarDecl { var, .. } if names.contains(&var.name)),
    );
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                remove_vardecls(then_body, names, d + 1);
                if let Some(eb) = else_body {
                    remove_vardecls(eb, names, d + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::Block(body) => remove_vardecls(body, names, d + 1),
            AstStmtKind::For {
                init, step, body, ..
            } => {
                if let Some(i) = init.take() {
                    let mut v = vec![*i];
                    remove_vardecls(&mut v, names, d + 1);
                    *init = v.pop().map(Box::new);
                }
                if let Some(st) = step.take() {
                    let mut v = vec![*st];
                    remove_vardecls(&mut v, names, d + 1);
                    *step = v.pop().map(Box::new);
                }
                remove_vardecls(body, names, d + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    remove_vardecls(&mut a.body, names, d + 1);
                }
                if let Some(df) = default {
                    remove_vardecls(df, names, d + 1);
                }
            }
            _ => {}
        }
    }
}

fn ptr_int_elem_bytes(ty: &AstType) -> Option<u64> {
    match ty {
        AstType::Ptr { pointee, .. } => match pointee.as_ref() {
            AstType::Int {
                bits: b @ (8 | 16 | 32 | 64),
                ..
            } => Some(u64::from(*b / 8)),
            _ => None,
        },
        AstType::Named { name, .. } if name == "char *" || name == "const char *" => Some(1),
        _ => None,
    }
}

fn match_self_ptr_step(s: &AstStmt, name: &str, step: u64, ptr_bits: u16) -> bool {
    let AstStmtKind::Assign { lhs, rhs } = &s.kind else {
        return false;
    };
    if !matches!(&lhs.kind, AstExprKind::Var(n) if n == name) {
        return false;
    }
    let p = peel_non_narrow_casts(rhs, ptr_bits, ptr_bits);
    if !is_ptr_width_ty(&p.ty, ptr_bits) {
        return false;
    }
    matches!(
        &p.kind,
        AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs: bl,
            rhs: br,
        } if matches!(&peel_non_narrow_casts(bl, ptr_bits, ptr_bits).kind, AstExprKind::Var(n) if n == name)
            && crate::display_struct_stores::is_nonneg_int_mask_within(br, ptr_bits)
            && matches!(br.kind, AstExprKind::IntLit(k) if k == u128::from(step))
    )
}

fn has_label_goto_or_unscoped_cont(stmts: &[AstStmt], d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return true;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Label(_) | AstStmtKind::Goto(_) | AstStmtKind::Continue => return true,
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                if has_label_goto_or_unscoped_cont(then_body, d + 1)
                    || else_body
                        .as_deref()
                        .is_some_and(|eb| has_label_goto_or_unscoped_cont(eb, d + 1))
                {
                    return true;
                }
            }
            AstStmtKind::Block(b) if has_label_goto_or_unscoped_cont(b, d + 1) => return true,
            AstStmtKind::Switch { arms, default, .. } => {
                if arms
                    .iter()
                    .any(|a| has_label_goto_or_unscoped_cont(&a.body, d + 1))
                    || default
                        .as_deref()
                        .is_some_and(|df| has_label_goto_or_unscoped_cont(df, d + 1))
                {
                    return true;
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. } => {
                let mut lg = false;
                walk_stmts(body, d + 1, &mut |sub| {
                    if matches!(sub.kind, AstStmtKind::Label(_) | AstStmtKind::Goto(_)) {
                        lg = true;
                    }
                });
                if lg {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn count_var_writes(stmts: &[AstStmt], name: &str) -> usize {
    let mut n = 0usize;
    walk_stmts(stmts, 0, &mut |s| match &s.kind {
        AstStmtKind::Assign { lhs, .. } if matches!(&lhs.kind, AstExprKind::Var(v) if v == name) => {
            n += 1;
        }
        AstStmtKind::VarDecl { var, .. } if var.name == name => n += 1,
        _ => {}
    });
    n
}

fn stmts_mention_var(stmts: &[AstStmt], name: &str) -> bool {
    let mut used = BTreeSet::new();
    crate::ast_cleanup::collect_used_vars_stmts(stmts, &mut used, 0);
    used.contains(name)
}

pub(crate) fn expr_mentions_var(e: &AstExpr, name: &str, d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return true;
    }
    if matches!(&e.kind, AstExprKind::Var(v) if v == name) {
        return true;
    }
    let mut hit = false;
    for_each_child_expr(e, &mut |c| {
        if !hit && expr_mentions_var(c, name, d + 1) {
            hit = true;
        }
    });
    hit
}

/// Normalize ARM/GCC pre-decremented loop cursors:
/// `p = base - step; ... do { p += step; <body using p> } while (cond);`
/// -> `p = base; ... do { <body using p>; p += step; } while (cond');`
/// (and likewise for `for` loops whose header does not mention `p`), eliminating OOB `base - 1`
/// pointers whenever `p` is not used outside the loop.
fn normalize_predec_loop_cursors(func: &mut AstFunc, ptr_bits: u16) {
    let cenv = collect_consistent_env(func);
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let mut total_reads = new_fast_map();
    count_non_lhs_reads(&func.body, &mut total_reads, 0);
    let stats = crate::display_slots::collect_var_stats(func);
    fn rec(
        stmts: &mut [AstStmt],
        cenv: &FastMap<String, AstType>,
        addr_taken: &FastSet<String>,
        total_reads: &FastMap<String, usize>,
        stats: &FastMap<String, crate::display_slots::VarStats>,
        ptr_bits: u16,
        d: usize,
    ) {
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
                    rec(
                        then_body,
                        cenv,
                        addr_taken,
                        total_reads,
                        stats,
                        ptr_bits,
                        d + 1,
                    );
                    if let Some(eb) = else_body {
                        rec(eb, cenv, addr_taken, total_reads, stats, ptr_bits, d + 1);
                    }
                }
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::For { body, .. }
                | AstStmtKind::Block(body) => {
                    rec(body, cenv, addr_taken, total_reads, stats, ptr_bits, d + 1);
                }
                AstStmtKind::Switch { arms, default, .. } => {
                    for a in arms {
                        rec(
                            &mut a.body,
                            cenv,
                            addr_taken,
                            total_reads,
                            stats,
                            ptr_bits,
                            d + 1,
                        );
                    }
                    if let Some(df) = default {
                        rec(df, cenv, addr_taken, total_reads, stats, ptr_bits, d + 1);
                    }
                }
                _ => {}
            }
        }
        for li in 0..stmts.len() {
            if !matches!(
                stmts[li].kind,
                AstStmtKind::DoWhile { .. } | AstStmtKind::For { .. }
            ) {
                continue;
            }
            // Inspect up to 6 immediately preceding simple `VarDecl`/`Assign` inits.
            let start = li.saturating_sub(6);
            for ii in (start..li).rev() {
                if matches!(stmts[ii].kind, AstStmtKind::Label(_)) {
                    break;
                }
                let Some(PredecInit {
                    name: pname,
                    ty: pty,
                    base: base_expr,
                    step,
                }) = match_predec_init(&stmts[ii], cenv, addr_taken, ptr_bits)
                else {
                    continue;
                };
                if stmts_mention_var(&stmts[ii + 1..li], &pname) {
                    continue;
                }
                // `pname` must be defined only at `ii` and once inside `stmts[li]`, with ALL reads
                // inside `stmts[li]` (never live after the loop).
                if stats
                    .get(&pname)
                    .is_none_or(|st| st.is_param || st.defs != 2)
                {
                    continue;
                }
                let mut loop_reads = new_fast_map();
                count_non_lhs_reads(core::slice::from_ref(&stmts[li]), &mut loop_reads, 0);
                if loop_reads.get(&pname).copied().unwrap_or(0)
                    != total_reads.get(&pname).copied().unwrap_or(0)
                {
                    continue;
                }
                let mut end_bump_idx: Option<usize> = None;
                let inc_pos = match &stmts[li].kind {
                    AstStmtKind::DoWhile { body, cond } => {
                        if has_label_goto_or_unscoped_cont(body, 0)
                            || count_var_writes(body, &pname) != 1
                        {
                            continue;
                        }
                        if expr_mentions_var(cond, &pname, 0) {
                            let ectx = EndBumpCtx {
                                cenv,
                                total_reads,
                                stats,
                                ptr_bits,
                                step,
                            };
                            let Some(eidx) = find_bumpable_end_var(
                                &stmts[start..li],
                                start,
                                cond,
                                &pname,
                                &ectx,
                            ) else {
                                continue;
                            };
                            end_bump_idx = Some(eidx);
                        }
                        find_leading_step(body, &pname, step, ptr_bits)
                    }
                    AstStmtKind::For {
                        init,
                        cond,
                        step: fstep,
                        body,
                    } => {
                        let hdr_uses = init
                            .as_deref()
                            .is_some_and(|s| stmts_mention_var(core::slice::from_ref(s), &pname))
                            || cond
                                .as_ref()
                                .is_some_and(|c| expr_mentions_var(c, &pname, 0))
                            || fstep.as_deref().is_some_and(|s| {
                                stmts_mention_var(core::slice::from_ref(s), &pname)
                            });
                        if hdr_uses
                            || has_label_goto_or_unscoped_cont(body, 0)
                            || count_var_writes(body, &pname) != 1
                        {
                            continue;
                        }
                        find_leading_step(body, &pname, step, ptr_bits)
                    }
                    _ => None,
                };
                let Some(pos) = inc_pos else {
                    continue;
                };
                // Apply rewrite: `p = base`, optional `end += step`, move `p += step` to loop tail.
                let new_init = if base_expr.ty == pty
                    || matches!((&base_expr.ty, &pty), (AstType::Array { elem, .. }, AstType::Ptr { pointee, .. }) if elem == pointee)
                {
                    base_expr
                } else {
                    let orig = base_expr.origin_addr;
                    AstExpr::new(
                        AstExprKind::Cast {
                            target: pty.clone(),
                            expr: Box::new(base_expr),
                        },
                        pty,
                        orig,
                    )
                };
                if let AstStmtKind::VarDecl {
                    init: Some(rhs), ..
                } = &mut stmts[ii].kind
                {
                    *rhs = new_init;
                } else if let AstStmtKind::Assign { rhs, .. } = &mut stmts[ii].kind {
                    *rhs = new_init;
                }
                if let Some(eidx) = end_bump_idx {
                    bump_end_init(&mut stmts[eidx], step, ptr_bits);
                }
                if let AstStmtKind::DoWhile { body, .. } | AstStmtKind::For { body, .. } =
                    &mut stmts[li].kind
                {
                    let inc_stmt = body.remove(pos);
                    body.push(inc_stmt);
                }
            }
        }
    }
    rec(
        &mut func.body,
        &cenv,
        &addr_taken,
        &total_reads,
        &stats,
        ptr_bits,
        0,
    );
}

struct PredecInit {
    name: String,
    ty: AstType,
    base: AstExpr,
    step: u64,
}

fn match_predec_init(
    s: &AstStmt,
    cenv: &FastMap<String, AstType>,
    addr_taken: &FastSet<String>,
    ptr_bits: u16,
) -> Option<PredecInit> {
    let (name, rhs) = match &s.kind {
        AstStmtKind::VarDecl { var, init: Some(e) } => (var.name.as_str(), e),
        AstStmtKind::Assign { lhs, rhs } => match &lhs.kind {
            AstExprKind::Var(n) => (n.as_str(), rhs),
            _ => return None,
        },
        _ => return None,
    };
    if addr_taken.contains(name) {
        return None;
    }
    let pty = cenv.get(name)?.clone();
    let elem = ptr_int_elem_bytes(&pty)?;
    let p = peel_non_narrow_casts(rhs, ptr_bits, ptr_bits);
    if !is_ptr_width_ty(&p.ty, ptr_bits) {
        return None;
    }
    let AstExprKind::Binary {
        op: AstBinaryOp::Sub,
        lhs,
        rhs: r,
    } = &p.kind
    else {
        return None;
    };
    if !crate::display_struct_stores::is_nonneg_int_mask_within(r, ptr_bits) {
        return None;
    }
    let AstExprKind::IntLit(k) = r.kind else {
        return None;
    };
    let Ok(ku) = u64::try_from(k) else {
        return None;
    };
    if ku != elem && !(elem == 1 && matches!(ku, 1 | 2 | 4 | 8)) {
        return None;
    }
    let base = peel_non_narrow_casts(lhs, ptr_bits, ptr_bits).clone();
    if !base.is_pure() || expr_mentions_var(&base, name, 0) {
        return None;
    }
    Some(PredecInit {
        name: name.to_string(),
        ty: pty,
        base,
        step: ku,
    })
}

fn find_leading_step(body: &[AstStmt], name: &str, step: u64, ptr_bits: u16) -> Option<usize> {
    for (i, s) in body.iter().enumerate() {
        if match_self_ptr_step(s, name, step, ptr_bits) {
            return Some(i);
        }
        // Only walk past simple non-branching statements that do not mention `name`.
        if !matches!(
            s.kind,
            AstStmtKind::Assign { .. } | AstStmtKind::VarDecl { .. }
        ) || stmts_mention_var(core::slice::from_ref(s), name)
        {
            return None;
        }
    }
    None
}

struct EndBumpCtx<'a> {
    cenv: &'a FastMap<String, AstType>,
    total_reads: &'a FastMap<String, usize>,
    stats: &'a FastMap<String, crate::display_slots::VarStats>,
    ptr_bits: u16,
    step: u64,
}

fn find_bumpable_end_var(
    window: &[AstStmt],
    base_idx: usize,
    cond: &AstExpr,
    pname: &str,
    ctx: &EndBumpCtx<'_>,
) -> Option<usize> {
    let (total_reads, stats, ptr_bits, step) = (ctx.total_reads, ctx.stats, ctx.ptr_bits, ctx.step);
    let AstExprKind::Binary {
        op: AstBinaryOp::Eq | AstBinaryOp::Ne,
        lhs,
        rhs,
    } = &cond.kind
    else {
        return None;
    };
    let lp = peel_non_narrow_casts(lhs, ptr_bits, ptr_bits);
    let rp = peel_non_narrow_casts(rhs, ptr_bits, ptr_bits);
    let end_name = match (&lp.kind, &rp.kind) {
        (AstExprKind::Var(a), AstExprKind::Var(b)) if a == pname && b != pname => b.as_str(),
        (AstExprKind::Var(a), AstExprKind::Var(b)) if b == pname && a != pname => a.as_str(),
        _ => return None,
    };
    if total_reads.get(end_name).copied().unwrap_or(0) != 1
        || !ctx
            .cenv
            .get(end_name)
            .is_some_and(|t| is_ptr_width_ty(t, ptr_bits))
        || stats
            .get(end_name)
            .is_none_or(|st| st.is_param || st.addr_taken || st.defs != 1)
    {
        return None;
    }
    let ptr_cap = ptr_bits.clamp(32, 64);
    for (off, s) in window.iter().enumerate().rev() {
        if crate::strip_goto_const::has_any_label(core::slice::from_ref(s)) {
            break;
        }
        if let AstStmtKind::VarDecl { var, init: Some(e) } = &s.kind
            && var.name == end_name
        {
            let ep = peel_non_narrow_casts(e, ptr_bits, ptr_bits);
            if is_ptr_width_ty(&ep.ty, ptr_bits)
                && let AstExprKind::Binary {
                    op: AstBinaryOp::Add,
                    rhs: er,
                    ..
                } = &ep.kind
                && crate::display_struct_stores::is_nonneg_int_mask_within(er, ptr_bits)
                && let AstExprKind::IntLit(k) = er.kind
                && k.checked_add(u128::from(step)).is_some_and(|sum| {
                    let cap_bits = er.ty.bit_width().min(ptr_cap);
                    cap_bits >= 1
                        && crate::display_struct_stores::is_nonneg_int_mask_within(
                            &AstExpr::new(AstExprKind::IntLit(sum), er.ty.clone(), None),
                            cap_bits,
                        )
                })
            {
                return Some(base_idx + off);
            }
            return None;
        }
    }
    None
}

fn bump_end_init(s: &mut AstStmt, step: u64, ptr_bits: u16) {
    fn bump_expr(e: &mut AstExpr, step: u64, ptr_bits: u16, d: usize) {
        if d > 8 {
            return;
        }
        match &mut e.kind {
            AstExprKind::Cast { target, expr: inn }
                if target.is_ptr()
                    || (target.is_int_or_bool() && target.bit_width() >= ptr_bits) =>
            {
                bump_expr(inn, step, ptr_bits, d + 1);
            }
            AstExprKind::Binary {
                op: AstBinaryOp::Add,
                rhs,
                ..
            } => {
                if let AstExprKind::IntLit(ref mut k) = rhs.kind {
                    *k = k.saturating_add(u128::from(step));
                }
            }
            _ => {}
        }
    }
    if let AstStmtKind::VarDecl { init: Some(e), .. } = &mut s.kind {
        bump_expr(e, step, ptr_bits, 0);
    }
}
