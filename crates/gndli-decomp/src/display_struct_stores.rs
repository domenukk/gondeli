// SPDX-License-Identifier: MIT OR Apache-2.0
//! Display-only packed/split 64-bit struct store and immediate struct-init deref promotion
//! passes invoked by [`crate::display_idioms`].

use gndli_core::{FastMap, FastSet, ProgramView, TypeDef, new_fast_map};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstStmt, AstStmtKind, AstType, AstUnaryOp, MAX_AST_DEPTH,
    sanitize_c_ident,
};
use crate::display_refine::peel_casts;
use crate::export_types::type_id_to_ast;

pub(crate) struct PackedCtx<'a> {
    pub(crate) env: &'a FastMap<String, AstType>,
    pub(crate) store: &'a gndli_core::TypeStore,
    pub(crate) reads: &'a FastMap<String, usize>,
    pub(crate) addr_taken: &'a FastSet<String>,
    pub(crate) stats: &'a FastMap<String, crate::display_slots::VarStats>,
    pub(crate) ptr_bits: u16,
}

/// Split little-endian packed 64-bit struct stores (`s->f1 = (uint64_t)(lo | (hi << 32))`) onto
/// two adjacent 4-byte scalar fields (`s->f1 = (T1)lo; s->f2 = (T2)hi;`).
pub(crate) fn split_packed_u64_struct_stores(
    stmts: &mut Vec<AstStmt>,
    pctx: &PackedCtx<'_>,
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
                split_packed_u64_struct_stores(then_body, pctx, d + 1);
                if let Some(eb) = else_body {
                    split_packed_u64_struct_stores(eb, pctx, d + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => split_packed_u64_struct_stores(body, pctx, d + 1),
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    split_packed_u64_struct_stores(&mut a.body, pctx, d + 1);
                }
                if let Some(df) = default {
                    split_packed_u64_struct_stores(df, pctx, d + 1);
                }
            }
            _ => {}
        }
    }
    let mut i = 0usize;
    while i < stmts.len() {
        if let Some(PackedSplit { drop_prev, s1, s2 }) = try_match_packed_store(stmts, i, pctx) {
            stmts[i] = s1;
            stmts.insert(i + 1, s2);
            if drop_prev && i > 0 {
                stmts.remove(i - 1);
                i += 1;
            } else {
                i += 2;
            }
        } else {
            i += 1;
        }
    }
}

/// Return `true` when `rhs` is an unsigned (or provably non-negative signed) integer literal
/// whose bit pattern fits strictly within `max_bits` without sign-extension above bit `max_bits-1`.
pub(crate) fn is_nonneg_int_mask_within(rhs: &AstExpr, max_bits: u16) -> bool {
    let AstExprKind::IntLit(m) = rhs.kind else {
        return false;
    };
    let cap = gndli_ir::bit_mask(max_bits.clamp(1, 128));
    if m > cap {
        return false;
    }
    match rhs.ty {
        AstType::Int { signed: false, .. } | AstType::Unknown { .. } => true,
        AstType::Int { bits, signed: true } if bits >= 2 => {
            let b = bits.min(128);
            m <= (i128::MAX >> (128 - b)) as u128
        }
        AstType::Bool => m <= 1,
        _ => false,
    }
}

/// Peel wrapping casts whose target bit-width is at least `min_bits` (stopping before any
/// narrowing cast that would drop bits below `min_bits`, using the guest `ptr_bits` for pointers).
fn peel_casts_min_bits(mut e: &AstExpr, min_bits: u16, ptr_bits: u16) -> &AstExpr {
    while let AstExprKind::Cast { target, expr: inn } = &e.kind {
        let tw = if target.is_ptr() {
            ptr_bits
        } else {
            target.bit_width()
        };
        if tw >= min_bits {
            e = inn;
        } else {
            break;
        }
    }
    e
}

fn is_zero_hi32(e: &AstExpr, env: &FastMap<String, AstType>, d: usize) -> bool {
    if d > 8 {
        return false;
    }
    let eff_u = |x: &AstExpr| -> Option<u16> {
        let t = match &x.kind {
            AstExprKind::Var(n) => env.get(n)?,
            _ => &x.ty,
        };
        if *t != x.ty && matches!(x.kind, AstExprKind::Var(_)) {
            return None;
        }
        match t {
            AstType::Int {
                bits,
                signed: false,
            } => Some(*bits),
            AstType::Bool => Some(1),
            _ => None,
        }
    };
    match &e.kind {
        AstExprKind::IntLit(v) => *v <= 0xffff_ffff && eff_u(e).is_some(),
        AstExprKind::Var(_) => eff_u(e).is_some_and(|b| b <= 32),
        AstExprKind::Binary {
            op: AstBinaryOp::BitAnd,
            rhs,
            ..
        } => is_nonneg_int_mask_within(rhs, 32),
        AstExprKind::Cast { target, expr: inn } => {
            matches!(target, AstType::Int { bits, signed: false } if *bits >= 32)
                && (eff_u(inn).is_some_and(|b| b <= 32) || is_zero_hi32(inn, env, d + 1))
        }
        _ => eff_u(e).is_some_and(|b| b <= 32),
    }
}

fn match_lo_hi_32(
    e: &AstExpr,
    env: &FastMap<String, AstType>,
    ptr_bits: u16,
) -> Option<(AstExpr, AstExpr)> {
    let AstExprKind::Binary {
        op: AstBinaryOp::BitOr,
        lhs,
        rhs,
    } = &peel_casts_min_bits(e, 64, ptr_bits).kind
    else {
        return None;
    };
    let is_shl32 = |x: &AstExpr| -> Option<AstExpr> {
        let px = peel_casts_min_bits(x, 64, ptr_bits);
        if px.ty.bit_width() >= 64
            && let AstExprKind::Binary {
                op: AstBinaryOp::Shl,
                lhs: sl,
                rhs: sr,
            } = &px.kind
            && matches!(sr.kind, AstExprKind::IntLit(32))
        {
            // Keep narrowing casts `< 32` bits (e.g. `(uint64_t)(uint8_t)x`) intact so upper bits
            // of the 32-bit field stay zeroed.
            Some(peel_casts_min_bits(sl, 32, ptr_bits).clone())
        } else {
            None
        }
    };
    if let Some(hi) = is_shl32(rhs)
        && is_zero_hi32(lhs, env, 0)
    {
        Some((peel_casts_min_bits(lhs, 32, ptr_bits).clone(), hi))
    } else if let Some(hi) = is_shl32(lhs)
        && is_zero_hi32(rhs, env, 0)
    {
        Some((peel_casts_min_bits(rhs, 32, ptr_bits).clone(), hi))
    } else {
        None
    }
}

struct PackedSplit {
    drop_prev: bool,
    s1: AstStmt,
    s2: AstStmt,
}

fn try_match_packed_store(
    stmts: &[AstStmt],
    i: usize,
    pctx: &PackedCtx<'_>,
) -> Option<PackedSplit> {
    let (env, store) = (pctx.env, pctx.store);
    let addr = stmts[i].origin_addr;
    let AstStmtKind::Assign { lhs, rhs } = &stmts[i].kind else {
        return None;
    };
    let AstExprKind::Member {
        base,
        field,
        is_arrow,
    } = &lhs.kind
    else {
        return None;
    };
    if lhs.ty.bit_width() != 64 || rhs.ty.bit_width() != 64 {
        return None;
    }
    let bty = match &base.kind {
        AstExprKind::Var(n) => env.get(n).cloned().unwrap_or_else(|| base.ty.clone()),
        _ => base.ty.clone(),
    };
    let raw_sty = match &bty {
        AstType::Ptr { pointee, .. } => pointee.as_ref(),
        other => other,
    };
    let AstType::Named {
        type_id: Some(tid), ..
    } = raw_sty
    else {
        return None;
    };
    let rtid = store.resolve_typedefs(*tid).unwrap_or(*tid);
    let TypeDef::Struct { fields, .. } = store.get(rtid)? else {
        return None;
    };
    let f1 = fields
        .iter()
        .find(|f| sanitize_c_ident(&f.name, "field") == *field)?;
    if !matches!(store.size_of(f1.ty), Ok(Some(4))) {
        return None;
    }
    let f2 = fields
        .iter()
        .find(|f| f.offset == f1.offset + 4 && !f.name.is_empty())?;
    if !matches!(store.size_of(f2.ty), Ok(Some(4))) {
        return None;
    }
    let f1_ty = type_id_to_ast(store, f1.ty);
    let f2_ty = type_id_to_ast(store, f2.ty);
    if !f1_ty.is_int_or_bool() || !f2_ty.is_int_or_bool() {
        return None;
    }
    let (drop_prev, lo, hi) = if let Some((lo, hi)) = match_lo_hi_32(rhs, env, pctx.ptr_bits) {
        (false, lo, hi)
    } else if i > 0
        && let AstExprKind::Var(vn) = &peel_casts_min_bits(rhs, 64, pctx.ptr_bits).kind
        && let AstStmtKind::Assign { lhs: pl, rhs: pr } = &stmts[i - 1].kind
        && matches!(&pl.kind, AstExprKind::Var(n) if n == vn)
        && let Some((lo, hi)) = match_lo_hi_32(pr, env, pctx.ptr_bits)
    {
        let can_drop = pctx.reads.get(vn).copied().unwrap_or(0) == 1
            && !pctx.addr_taken.contains(vn)
            && pctx.stats.get(vn).is_some_and(|st| !st.is_param);
        (can_drop, lo, hi)
    } else {
        return None;
    };
    if !lo.is_pure()
        || !hi.is_pure()
        || crate::display_idioms::expr_reads_mem(&lo, 0)
        || crate::display_idioms::expr_reads_mem(&hi, 0)
    {
        return None;
    }
    let mk_cast = |e: AstExpr, ty: &AstType| {
        if e.ty == *ty {
            e
        } else {
            let o = e.origin_addr;
            AstExpr::new(
                AstExprKind::Cast {
                    target: ty.clone(),
                    expr: Box::new(e),
                },
                ty.clone(),
                o,
            )
        }
    };
    let s1 = AstStmt::new(
        AstStmtKind::Assign {
            lhs: AstExpr::new(
                AstExprKind::Member {
                    base: base.clone(),
                    field: field.clone(),
                    is_arrow: *is_arrow,
                },
                f1_ty.clone(),
                addr,
            ),
            rhs: mk_cast(lo, &f1_ty),
        },
        addr,
    );
    let s2 = AstStmt::new(
        AstStmtKind::Assign {
            lhs: AstExpr::new(
                AstExprKind::Member {
                    base: base.clone(),
                    field: sanitize_c_ident(&f2.name, "field"),
                    is_arrow: *is_arrow,
                },
                f2_ty.clone(),
                addr,
            ),
            rhs: mk_cast(hi, &f2_ty),
        },
        addr,
    );
    Some(PackedSplit { drop_prev, s1, s2 })
}

/// Recover two remaining struct-field display idioms:
/// 1. `T *p = (T *)arr; *p = v;` (immediately after init from a typed `S[N]` or `&s`) -> `arr[0].f = v` / `s.f = v`.
/// 2. On little-endian 32-bit targets, `*(uint32_t *)(p + off) = lo; *(uint32_t *)(p + off + 4) = hi;`
///    where `p` is cast to `S *` in sibling statements and `S` has an 8-byte int field at `off`
///    -> `((S *)p)->field = (int64_t)((uint64_t)hi << 32 | lo);`.
pub(crate) fn promote_struct_edge_fields(
    stmts: &mut Vec<AstStmt>,
    env: &FastMap<String, AstType>,
    view: &ProgramView,
    ptr_bytes: u64,
) {
    let store = view.types();
    let is_le = view.endian() == gndli_core::Endianness::Little;
    let addr_taken = crate::ast_simplify::collect_addr_taken(stmts);
    let mut raw_hints: FastMap<String, Option<gndli_core::TypeId>> = new_fast_map();
    crate::display_refine::walk_stmt_exprs(stmts, 0, &mut |e| {
        collect_cast_struct_hints(e, store, &mut raw_hints, 0);
    });
    let mut assign_counts: FastMap<String, usize> = new_fast_map();
    count_stmt_assigns(stmts, &mut assign_counts, 0);
    // Keep function-wide cast hints only when the variable is never reassigned (at most 1 write),
    // not address-taken, and never cast to conflicting struct types. Reassigned variables rely on
    // straight-line segment-local hints computed in `rec_edge`.
    let cast_hints: FastMap<String, gndli_core::TypeId> = raw_hints
        .into_iter()
        .filter_map(|(k, v)| {
            let tid = v?;
            (!addr_taken.contains(&k) && assign_counts.get(&k).copied().unwrap_or(0) <= 1)
                .then_some((k, tid))
        })
        .collect();
    let edge_ctx = EdgeCtx {
        env,
        store,
        global_hints: &cast_hints,
        addr_taken: &addr_taken,
        split_u64_ok: is_le && ptr_bytes == 4,
    };
    rec_edge(stmts, &edge_ctx, 0);
}

struct EdgeCtx<'a> {
    env: &'a FastMap<String, AstType>,
    store: &'a gndli_core::TypeStore,
    global_hints: &'a FastMap<String, gndli_core::TypeId>,
    addr_taken: &'a FastSet<String>,
    split_u64_ok: bool,
}

fn count_stmt_assigns(stmts: &[AstStmt], counts: &mut FastMap<String, usize>, d: usize) {
    if d > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Assign { lhs, .. } => {
                if let AstExprKind::Var(n) = &lhs.kind {
                    *counts.entry(n.clone()).or_insert(0) += 1;
                }
            }
            AstStmtKind::VarDecl { var, init: Some(_) } => {
                *counts.entry(var.name.clone()).or_insert(0) += 1;
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                count_stmt_assigns(then_body, counts, d + 1);
                if let Some(eb) = else_body {
                    count_stmt_assigns(eb, counts, d + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => {
                if let AstStmtKind::For {
                    init: Some(init_s), ..
                } = &s.kind
                {
                    count_stmt_assigns(core::slice::from_ref(init_s), counts, d + 1);
                }
                if let AstStmtKind::For {
                    step: Some(step_s), ..
                } = &s.kind
                {
                    count_stmt_assigns(core::slice::from_ref(step_s), counts, d + 1);
                }
                count_stmt_assigns(body, counts, d + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    count_stmt_assigns(&a.body, counts, d + 1);
                }
                if let Some(df) = default {
                    count_stmt_assigns(df, counts, d + 1);
                }
            }
            _ => {}
        }
    }
}

fn stmt_may_assign_var(s: &AstStmt, var: &str, d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return true;
    }
    match &s.kind {
        AstStmtKind::Assign { lhs, .. } => matches!(&lhs.kind, AstExprKind::Var(n) if n == var),
        AstStmtKind::VarDecl { var: v, .. } => v.name == var,
        AstStmtKind::Label(_) | AstStmtKind::Goto(_) => true,
        AstStmtKind::If {
            then_body,
            else_body,
            ..
        } => {
            then_body.iter().any(|x| stmt_may_assign_var(x, var, d + 1))
                || else_body
                    .as_deref()
                    .is_some_and(|eb| eb.iter().any(|x| stmt_may_assign_var(x, var, d + 1)))
        }
        AstStmtKind::While { body, .. }
        | AstStmtKind::DoWhile { body, .. }
        | AstStmtKind::Block(body) => body.iter().any(|x| stmt_may_assign_var(x, var, d + 1)),
        AstStmtKind::For {
            init, step, body, ..
        } => {
            init.as_deref()
                .is_some_and(|x| stmt_may_assign_var(x, var, d + 1))
                || step
                    .as_deref()
                    .is_some_and(|x| stmt_may_assign_var(x, var, d + 1))
                || body.iter().any(|x| stmt_may_assign_var(x, var, d + 1))
        }
        AstStmtKind::Switch { arms, default, .. } => {
            arms.iter()
                .any(|a| a.body.iter().any(|x| stmt_may_assign_var(x, var, d + 1)))
                || default
                    .as_deref()
                    .is_some_and(|df| df.iter().any(|x| stmt_may_assign_var(x, var, d + 1)))
        }
        _ => false,
    }
}

fn find_local_struct_hint(
    stmts: &[AstStmt],
    idx: usize,
    var: &str,
    ctx: &EdgeCtx<'_>,
) -> Option<gndli_core::TypeId> {
    if let Some(&tid) = ctx.global_hints.get(var) {
        return Some(tid);
    }
    if ctx.addr_taken.contains(var) {
        return None;
    }
    let mut lo = idx;
    while lo > 0 && !stmt_may_assign_var(&stmts[lo - 1], var, 0) {
        lo -= 1;
    }
    let mut hi = (idx + 2).min(stmts.len());
    while hi < stmts.len() && !stmt_may_assign_var(&stmts[hi], var, 0) {
        hi += 1;
    }
    let mut local: FastMap<String, Option<gndli_core::TypeId>> = new_fast_map();
    crate::display_refine::walk_stmt_exprs(&stmts[lo..hi], 0, &mut |e| {
        collect_cast_struct_hints(e, ctx.store, &mut local, 0);
    });
    local.get(var).copied().flatten()
}

fn collect_cast_struct_hints(
    e: &AstExpr,
    store: &gndli_core::TypeStore,
    out: &mut FastMap<String, Option<gndli_core::TypeId>>,
    d: usize,
) {
    if d > MAX_AST_DEPTH {
        return;
    }
    if let AstExprKind::Member {
        base,
        is_arrow: true,
        ..
    } = &e.kind
        && let AstType::Ptr { pointee, .. } = &base.ty
        && let AstType::Named {
            type_id: Some(tid), ..
        } = pointee.as_ref()
        && let AstExprKind::Var(n) = &peel_casts(base).kind
    {
        let rtid = store.resolve_typedefs(*tid).unwrap_or(*tid);
        if matches!(store.get(rtid), Some(TypeDef::Struct { fields, .. }) if !fields.is_empty()) {
            match out.get_mut(n) {
                None => {
                    out.insert(n.clone(), Some(rtid));
                }
                Some(slot) if *slot != Some(rtid) => {
                    *slot = None;
                }
                _ => {}
            }
        }
    }
    crate::display_refine::for_each_child_expr(e, &mut |c| {
        collect_cast_struct_hints(c, store, out, d + 1);
    });
}

fn rec_edge(stmts: &mut Vec<AstStmt>, ctx: &EdgeCtx<'_>, d: usize) {
    if d > MAX_AST_DEPTH {
        return;
    }
    let (env, store, split_u64_ok) = (ctx.env, ctx.store, ctx.split_u64_ok);
    for s in stmts.iter_mut() {
        match &mut s.kind {
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                rec_edge(then_body, ctx, d + 1);
                if let Some(eb) = else_body {
                    rec_edge(eb, ctx, d + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => {
                rec_edge(body, ctx, d + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    rec_edge(&mut a.body, ctx, d + 1);
                }
                if let Some(df) = default {
                    rec_edge(df, ctx, d + 1);
                }
            }
            _ => {}
        }
    }
    let mut i = 0usize;
    while i + 1 < stmts.len() {
        // 1. `p = (T *)arr; *p = v;` (where `arr` is `S[N]` or `&s`).
        if let AstStmtKind::VarDecl {
            var,
            init: Some(init_e),
        } = &stmts[i].kind
        {
            struct InitBase {
                name: String,
                is_arr: bool,
                sty: AstType,
            }
            let target_base = match &peel_casts(init_e).kind {
                AstExprKind::Var(an) => match env.get(an) {
                    Some(AstType::Array { elem, .. }) => Some(InitBase {
                        name: an.clone(),
                        is_arr: true,
                        sty: elem.as_ref().clone(),
                    }),
                    _ => None,
                },
                AstExprKind::Unary {
                    op: AstUnaryOp::AddrOf,
                    arg,
                } => match &arg.kind {
                    AstExprKind::Var(sn) => env
                        .get(sn)
                        .filter(|t| matches!(t, AstType::Named { .. }))
                        .map(|t| InitBase {
                            name: sn.clone(),
                            is_arr: false,
                            sty: t.clone(),
                        }),
                    _ => None,
                },
                _ => None,
            };
            if let Some(InitBase {
                name: base_name,
                is_arr,
                sty,
            }) = target_base
                && let AstType::Named {
                    type_id: Some(tid), ..
                } = &sty
                && let Some(TypeDef::Struct { fields, .. }) =
                    store.get(store.resolve_typedefs(*tid).unwrap_or(*tid))
                && let AstStmtKind::Assign { lhs, rhs } = &stmts[i + 1].kind
                && let AstExprKind::Unary {
                    op: AstUnaryOp::Deref,
                    arg,
                } = &lhs.kind
                && matches!(&peel_casts(arg).kind, AstExprKind::Var(n) if n == &var.name)
                && lhs.ty.bit_width() >= 8
                && lhs.ty.bit_width().is_multiple_of(8)
                && (lhs.ty.is_int_or_bool()
                    || lhs.ty.is_ptr()
                    || matches!(lhs.ty, AstType::Float { .. }))
                && fields.iter().filter(|f| f.offset == 0).count() == 1
                && let Some(f0) = fields.iter().find(|f| {
                    f.offset == 0
                        && !f.name.is_empty()
                        && crate::lower_fields::is_scalar_or_ptr_field(store, f.ty)
                        && matches!(store.size_of(f.ty), Ok(Some(sz)) if sz == u64::from(lhs.ty.bit_width() / 8))
                })
            {
                let addr = stmts[i + 1].origin_addr;
                let fty = crate::export_types::type_id_to_ast(store, f0.ty);
                let arr_e = if is_arr {
                    let aty = env.get(&base_name).cloned().unwrap_or_else(|| sty.clone());
                    AstExpr::new(
                        AstExprKind::Index {
                            base: Box::new(AstExpr::var(base_name, aty, addr)),
                            index: Box::new(AstExpr::int_lit(0, 64, false, addr)),
                        },
                        sty,
                        addr,
                    )
                } else {
                    AstExpr::var(base_name, sty, addr)
                };
                stmts[i + 1] = AstStmt::new(
                    AstStmtKind::Assign {
                        lhs: AstExpr::new(
                            AstExprKind::Member {
                                base: Box::new(arr_e),
                                field: crate::ast::sanitize_c_ident(&f0.name, "field"),
                                is_arrow: false,
                            },
                            fty,
                            addr,
                        ),
                        rhs: rhs.clone(),
                    },
                    addr,
                );
                i += 2;
                continue;
            }
        }
        // 2. Little-endian 32-bit split u64 store `*(u32 *)(p + off) = lo; *(u32 *)(p + off + 4) = hi;`.
        if split_u64_ok
            && let AstStmtKind::Assign { lhs: l1, rhs: r1 } = &stmts[i].kind
            && let AstStmtKind::Assign { lhs: l2, rhs: r2 } = &stmts[i + 1].kind
            && l1.ty.bit_width() == 32
            && l2.ty.bit_width() == 32
            && let Some((v1, o1)) = match_u32_var_off(l1)
            && let Some((v2, o2)) = match_u32_var_off(l2)
            && v1 == v2
            && o2 == o1.saturating_add(4)
            && !crate::display_expr_opt::expr_has_call(r1, 0)
            && r2.is_pure()
            && !crate::display_idioms::expr_reads_mem(r2, 0)
            && let Some(rtid) = find_local_struct_hint(stmts, i, v1, ctx)
            && let Some(TypeDef::Struct { fields, .. }) = store.get(rtid)
            && let Some(f64) = fields.iter().find(|f| {
                f.offset == o1 && !f.name.is_empty() && matches!(store.size_of(f.ty), Ok(Some(8)))
            })
        {
            let addr = stmts[i].origin_addr;
            let fty = crate::export_types::type_id_to_ast(store, f64.ty);
            if fty.is_int_or_bool() && !fty.is_ptr() {
                let sty = crate::display_refine::display_struct_ast_type(store, rtid);
                let pty = AstType::ptr(sty);
                let vty = env.get(v1).cloned().unwrap_or_else(|| AstType::uint(32));
                let base_cast = AstExpr::new(
                    AstExprKind::Cast {
                        target: pty.clone(),
                        expr: Box::new(AstExpr::var(v1.to_string(), vty, addr)),
                    },
                    pty,
                    addr,
                );
                let hi64 = AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::Shl,
                        lhs: Box::new(AstExpr::new(
                            AstExprKind::Cast {
                                target: AstType::uint(64),
                                expr: Box::new(r2.clone()),
                            },
                            AstType::uint(64),
                            addr,
                        )),
                        rhs: Box::new(AstExpr::int_lit(32, 32, false, addr)),
                    },
                    AstType::uint(64),
                    addr,
                );
                // Cast through `uint32_t` first so a signed `int32_t` `r1` is zero-extended
                // rather than sign-extended into the upper 32 bits of `hi64 | lo64`.
                let r1_u32 = if r1.ty == AstType::uint(32)
                    && match &r1.kind {
                        AstExprKind::Var(n) => env.get(n) == Some(&r1.ty),
                        _ => true,
                    } {
                    r1.clone()
                } else {
                    AstExpr::new(
                        AstExprKind::Cast {
                            target: AstType::uint(32),
                            expr: Box::new(r1.clone()),
                        },
                        AstType::uint(32),
                        addr,
                    )
                };
                let lo64 = AstExpr::new(
                    AstExprKind::Cast {
                        target: AstType::uint(64),
                        expr: Box::new(r1_u32),
                    },
                    AstType::uint(64),
                    addr,
                );
                let combined = AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::BitOr,
                        lhs: Box::new(hi64),
                        rhs: Box::new(lo64),
                    },
                    AstType::uint(64),
                    addr,
                );
                let rhs64 = if fty == AstType::uint(64) {
                    combined
                } else {
                    AstExpr::new(
                        AstExprKind::Cast {
                            target: fty.clone(),
                            expr: Box::new(combined),
                        },
                        fty.clone(),
                        addr,
                    )
                };
                stmts[i] = AstStmt::new(
                    AstStmtKind::Assign {
                        lhs: AstExpr::new(
                            AstExprKind::Member {
                                base: Box::new(base_cast),
                                field: crate::ast::sanitize_c_ident(&f64.name, "field"),
                                is_arrow: true,
                            },
                            fty,
                            addr,
                        ),
                        rhs: rhs64,
                    },
                    addr,
                );
                stmts.remove(i + 1);
                continue;
            }
        }
        i += 1;
    }
}

fn match_u32_var_off(lhs: &AstExpr) -> Option<(&str, u64)> {
    let AstExprKind::Unary {
        op: AstUnaryOp::Deref,
        arg,
    } = &lhs.kind
    else {
        return None;
    };
    let AstExprKind::Binary {
        op: AstBinaryOp::Add,
        lhs: bl,
        rhs: br,
    } = &peel_casts(arg).kind
    else {
        return None;
    };
    if let AstExprKind::Var(n) = &peel_casts(bl).kind
        && let AstExprKind::IntLit(k) = br.kind
        && k <= u128::from(u64::MAX)
    {
        return Some((n.as_str(), k as u64));
    }
    None
}

#[cfg(test)]
#[path = "display_struct_stores_tests.rs"]
mod tests;
