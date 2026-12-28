// SPDX-License-Identifier: MIT OR Apache-2.0
//! Display-only post-loop re-check folding, biased byte-pointer reassociation, and typed global
//! struct-array end-pointer folding (companion to [`crate::display_w12`]).

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{Address, FastMap, FastSet, ProgramView, TypeDef};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp,
    MAX_AST_DEPTH,
};
use crate::display_ptr_opt::{ast_within_depth, count_non_lhs_reads, peel_non_narrow_casts};
use crate::display_refine::{for_each_child_expr, for_each_child_expr_mut, walk_stmt_exprs_mut};
use crate::display_type_opt::collect_consistent_env;
use crate::display_w12::{
    ast_slice_terminates, collect_expr_vars, expr_struct_eq, is_readonly_nonfloat_expr,
    stmts_have_vardecl, stmts_write_var,
};
use crate::strip_goto_const::{collect_decl_counts, has_any_goto, has_any_label};

const MAX_DEAD_CLEAN_ROUNDS: usize = 4;
const MAX_RECHECK_DEPTH: usize = 16;

// ---------------------------------------------------------------------------
// 3. Redundant post-loop exit-condition re-check (`if c { T } else { E }` -> `E`)
// ---------------------------------------------------------------------------

struct EqPair {
    a: String,
    b: String,
}

pub(crate) fn fold_redundant_post_loop_rechecks(func: &mut AstFunc) {
    if !ast_within_depth(&func.body) {
        return;
    }
    let cenv = collect_consistent_env(func);
    let decl_counts = collect_decl_counts(func);
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    fold_recheck_seq(&mut func.body, &cenv, &decl_counts, &addr_taken, 0);
}

fn fold_recheck_seq(
    stmts: &mut Vec<AstStmt>,
    cenv: &FastMap<String, AstType>,
    decl_counts: &FastMap<String, usize>,
    addr_taken: &FastSet<String>,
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
                fold_recheck_seq(then_body, cenv, decl_counts, addr_taken, d + 1);
                if let Some(eb) = else_body {
                    fold_recheck_seq(eb, cenv, decl_counts, addr_taken, d + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => {
                fold_recheck_seq(body, cenv, decl_counts, addr_taken, d + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    fold_recheck_seq(&mut a.body, cenv, decl_counts, addr_taken, d + 1);
                }
                if let Some(df) = default {
                    fold_recheck_seq(df, cenv, decl_counts, addr_taken, d + 1);
                }
            }
            _ => {}
        }
    }
    let mut i = 0usize;
    while i + 1 < stmts.len() {
        let Some(repl) =
            try_fold_recheck_pair(&stmts[i], &stmts[i + 1], cenv, decl_counts, addr_taken)
        else {
            i += 1;
            continue;
        };
        stmts.splice(i + 1..=i + 1, repl);
        i += 1;
    }
}

fn try_fold_recheck_pair(
    loop_stmt: &AstStmt,
    if_stmt: &AstStmt,
    cenv: &FastMap<String, AstType>,
    decl_counts: &FastMap<String, usize>,
    addr_taken: &FastSet<String>,
) -> Option<Vec<AstStmt>> {
    let AstStmtKind::If {
        cond: post_cond,
        then_body,
        else_body: Some(else_body),
    } = &if_stmt.kind
    else {
        return None;
    };
    if has_any_label(then_body)
        || has_any_label(else_body)
        || has_any_goto(then_body)
        || has_any_goto(else_body)
        || stmts_have_vardecl(then_body, 0)
        || stmts_have_vardecl(else_body, 0)
        || !is_readonly_nonfloat_expr(post_cond, 0)
    {
        return None;
    }
    let (body, do_cond) = match &loop_stmt.kind {
        AstStmtKind::DoWhile { body, cond } => (body.as_slice(), Some(cond)),
        AstStmtKind::While { cond, body } if matches!(cond.kind, AstExprKind::BoolLit(true)) => {
            (body.as_slice(), None)
        }
        _ => return None,
    };
    if has_any_label(body) || has_any_goto(body) {
        return None;
    }
    // Match a loop body whose ONLY exits are:
    //   1) `if (!post_cond) { break; }` (at top level, no prior `break`/`continue`), and
    //   2) a trailing `if (a == b) { break; }` (or `DoWhile` `a != b`), with no memory writes,
    //      calls, or writes to variables of `post_cond` after exit (1).
    let (core_body, eq_pair) = if let Some(dc) = do_cond {
        (
            body,
            match_var_eq_ne(dc, AstBinaryOp::Ne, cenv, decl_counts, addr_taken)?,
        )
    } else {
        let last = body.last()?;
        let AstStmtKind::If {
            cond: lc,
            then_body: lt,
            else_body: None,
        } = &last.kind
        else {
            return None;
        };
        if lt.len() != 1 || !matches!(lt[0].kind, AstStmtKind::Break) {
            return None;
        }
        let ep = match_var_eq_ne(lc, AstBinaryOp::Eq, cenv, decl_counts, addr_taken)?;
        (&body[..body.len() - 1], ep)
    };
    let mut cond_vars = BTreeSet::new();
    collect_expr_vars(post_cond, &mut cond_vars, 0);
    if cond_vars
        .iter()
        .any(|v| decl_counts.get(v).copied() != Some(1) || addr_taken.contains(v))
    {
        return None;
    }
    let mut saw_guard = false;
    for st in core_body {
        match &st.kind {
            AstStmtKind::Assign { lhs, rhs } => {
                let AstExprKind::Var(vn) = &lhs.kind else {
                    return None;
                };
                if !is_readonly_nonfloat_expr(rhs, 0) {
                    return None;
                }
                if saw_guard && cond_vars.contains(vn) {
                    return None;
                }
            }
            AstStmtKind::If {
                cond: gc,
                then_body: gt,
                else_body: None,
            } if !saw_guard
                && gt.len() == 1
                && matches!(gt[0].kind, AstStmtKind::Break)
                && is_exact_nonfloat_neg(gc, post_cond) =>
            {
                saw_guard = true;
            }
            _ => return None,
        }
    }
    if !saw_guard {
        return None;
    }
    if stmts_write_var(else_body, &eq_pair.a, 0) || stmts_write_var(else_body, &eq_pair.b, 0) {
        return None;
    }
    let spec_else = specialize_under_eq(else_body, &eq_pair, 0)?;
    if stmts_equiv_under_eq(then_body, &spec_else, &eq_pair, 0) {
        Some(else_body.clone())
    } else {
        None
    }
}

fn match_var_eq_ne(
    e: &AstExpr,
    want: AstBinaryOp,
    cenv: &FastMap<String, AstType>,
    decl_counts: &FastMap<String, usize>,
    addr_taken: &FastSet<String>,
) -> Option<EqPair> {
    let AstExprKind::Binary { op, lhs, rhs } = &e.kind else {
        return None;
    };
    if *op != want {
        return None;
    }
    let (AstExprKind::Var(a), AstExprKind::Var(b)) = (&lhs.kind, &rhs.kind) else {
        return None;
    };
    if a == b
        || decl_counts.get(a).copied() != Some(1)
        || decl_counts.get(b).copied() != Some(1)
        || addr_taken.contains(a)
        || addr_taken.contains(b)
    {
        return None;
    }
    let ta = cenv.get(a)?;
    let tb = cenv.get(b)?;
    if ta != tb || *ta != lhs.ty || *tb != rhs.ty || !matches!(ta, AstType::Int { .. }) {
        return None;
    }
    Some(EqPair {
        a: a.clone(),
        b: b.clone(),
    })
}

fn is_exact_nonfloat_neg(a: &AstExpr, b: &AstExpr) -> bool {
    if let (
        AstExprKind::Binary {
            op: oa,
            lhs: la,
            rhs: ra,
        },
        AstExprKind::Binary {
            op: ob,
            lhs: lb,
            rhs: rb,
        },
    ) = (&a.kind, &b.kind)
        && matches!(
            (oa, ob),
            (AstBinaryOp::Eq, AstBinaryOp::Ne) | (AstBinaryOp::Ne, AstBinaryOp::Eq)
        )
        && !matches!(la.ty, AstType::Float { .. })
        && !matches!(ra.ty, AstType::Float { .. })
    {
        return (expr_struct_eq(la, lb) && expr_struct_eq(ra, rb))
            || (expr_struct_eq(la, rb) && expr_struct_eq(ra, lb));
    }
    false
}

fn specialize_under_eq(stmts: &[AstStmt], eq: &EqPair, d: usize) -> Option<Vec<AstStmt>> {
    if d > MAX_RECHECK_DEPTH {
        return None;
    }
    let mut out = Vec::new();
    for s in stmts {
        match &s.kind {
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                if let Some(val) = eval_eq_cond(cond, eq) {
                    let chosen = if val {
                        then_body.as_slice()
                    } else {
                        else_body.as_deref().unwrap_or(&[])
                    };
                    let sub = specialize_under_eq(chosen, eq, d + 1)?;
                    let term = ast_slice_terminates(&sub);
                    out.extend(sub);
                    if term {
                        break;
                    }
                } else {
                    let tb = specialize_under_eq(then_body, eq, d + 1)?;
                    let eb = match else_body {
                        Some(x) => Some(specialize_under_eq(x, eq, d + 1)?),
                        None => None,
                    };
                    out.push(AstStmt::new(
                        AstStmtKind::If {
                            cond: cond.clone(),
                            then_body: tb,
                            else_body: eb,
                        },
                        s.origin_addr,
                    ));
                }
            }
            AstStmtKind::Assign { lhs, rhs } => {
                if !matches!(lhs.kind, AstExprKind::Var(_)) || !is_readonly_nonfloat_expr(rhs, 0) {
                    return None;
                }
                out.push(s.clone());
            }
            AstStmtKind::Break | AstStmtKind::Continue | AstStmtKind::Return(_) => {
                out.push(s.clone());
                break;
            }
            _ => return None,
        }
    }
    Some(out)
}

fn eval_eq_cond(cond: &AstExpr, eq: &EqPair) -> Option<bool> {
    let AstExprKind::Binary { op, lhs, rhs } = &cond.kind else {
        return None;
    };
    let (AstExprKind::Var(x), AstExprKind::Var(y)) = (&lhs.kind, &rhs.kind) else {
        return None;
    };
    let same = (x == &eq.a && y == &eq.b) || (x == &eq.b && y == &eq.a);
    if !same {
        return None;
    }
    match op {
        AstBinaryOp::Eq => Some(true),
        AstBinaryOp::Ne => Some(false),
        _ => None,
    }
}

fn expr_equiv_under_eq(x: &AstExpr, y: &AstExpr, eq: &EqPair, d: usize) -> bool {
    if d > MAX_RECHECK_DEPTH || x.ty != y.ty {
        return false;
    }
    let canon = |n: &str| -> String {
        if n == eq.b {
            eq.a.clone()
        } else {
            n.to_string()
        }
    };
    match (&x.kind, &y.kind) {
        (AstExprKind::Var(a), AstExprKind::Var(b)) => canon(a) == canon(b),
        (AstExprKind::IntLit(a), AstExprKind::IntLit(b)) => a == b,
        (AstExprKind::BoolLit(a), AstExprKind::BoolLit(b)) => a == b,
        (
            AstExprKind::Binary {
                op: ox,
                lhs: lx,
                rhs: rx,
            },
            AstExprKind::Binary {
                op: oy,
                lhs: ly,
                rhs: ry,
            },
        ) => {
            if ox == oy {
                expr_equiv_under_eq(lx, ly, eq, d + 1) && expr_equiv_under_eq(rx, ry, eq, d + 1)
            } else {
                let flipped = matches!(
                    (ox, oy),
                    (AstBinaryOp::Lt, AstBinaryOp::Gt)
                        | (AstBinaryOp::Gt, AstBinaryOp::Lt)
                        | (AstBinaryOp::Le, AstBinaryOp::Ge)
                        | (AstBinaryOp::Ge, AstBinaryOp::Le)
                );
                flipped
                    && !matches!(lx.ty, AstType::Float { .. })
                    && !matches!(rx.ty, AstType::Float { .. })
                    && expr_equiv_under_eq(lx, ry, eq, d + 1)
                    && expr_equiv_under_eq(rx, ly, eq, d + 1)
            }
        }
        _ => false,
    }
}

fn stmts_equiv_under_eq(a: &[AstStmt], b: &[AstStmt], eq: &EqPair, d: usize) -> bool {
    if d > MAX_RECHECK_DEPTH || a.len() != b.len() {
        return false;
    }
    a.iter()
        .zip(b.iter())
        .all(|(sa, sb)| match (&sa.kind, &sb.kind) {
            (
                AstStmtKind::Assign { lhs: la, rhs: ra },
                AstStmtKind::Assign { lhs: lb, rhs: rb },
            ) => expr_struct_eq(la, lb) && expr_equiv_under_eq(ra, rb, eq, d + 1),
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
                expr_equiv_under_eq(ca, cb, eq, d + 1)
                    && stmts_equiv_under_eq(ta, tb, eq, d + 1)
                    && match (ea, eb) {
                        (None, None) => true,
                        (Some(x), Some(y)) => stmts_equiv_under_eq(x, y, eq, d + 1),
                        _ => false,
                    }
            }
            (AstStmtKind::Break, AstStmtKind::Break)
            | (AstStmtKind::Continue, AstStmtKind::Continue)
            | (AstStmtKind::Return(None), AstStmtKind::Return(None)) => true,
            (AstStmtKind::Return(Some(x)), AstStmtKind::Return(Some(y))) => {
                expr_equiv_under_eq(x, y, eq, d + 1)
            }
            _ => false,
        })
}

// ---------------------------------------------------------------------------
// 4. Typed global struct-array end pointer `table + N * sizeof(S)` -> `&table[N]`
// ---------------------------------------------------------------------------

struct GlobalArrInfo {
    elem_ty: AstType,
    elem_sz: u64,
    len: u64,
    is_const: bool,
}

struct SymSize {
    size: u64,
    is_const: bool,
}

struct CursorSeed {
    elem_ty: AstType,
    elem_sz: u64,
}

fn is_valid_nonneg_byte_off(rhs: &AstExpr, ptr_bits: u16) -> Option<u64> {
    let AstExprKind::IntLit(k) = rhs.kind else {
        return None;
    };
    let AstType::Int { bits: rb, .. } = rhs.ty else {
        return None;
    };
    if !(1..=64).contains(&rb)
        || k > gndli_ir::bit_mask(rb)
        || !crate::display_struct_stores::is_nonneg_int_mask_within(rhs, ptr_bits)
    {
        return None;
    }
    let Ok(bo) = u64::try_from(k) else {
        return None;
    };
    Some(bo)
}

fn lhs_width_ok(ty: &AstType, ptr_bits: u16) -> bool {
    ty.is_ptr() || matches!(ty, AstType::Int { bits, .. } if *bits <= ptr_bits)
}

fn is_ptr_to_elem(ty: &AstType, elem_ty: &AstType, require_const: bool) -> bool {
    matches!(
        ty,
        AstType::Ptr { pointee, is_const }
            if pointee.as_ref() == elem_ty && (!require_const || *is_const)
    )
}

pub(crate) fn fold_typed_global_array_end_ptrs(
    func: &mut AstFunc,
    view: &ProgramView,
    ptr_bits: u16,
) {
    if !matches!(ptr_bits, 32 | 64)
        || !ast_within_depth(&func.body)
        || crate::display_w12::stmts_have_raw(&func.body, 0)
    {
        return;
    }
    let store = view.types();
    let mut cands: BTreeMap<Address, GlobalArrInfo> = BTreeMap::new();
    let mut sym_sizes: BTreeMap<Address, SymSize> = BTreeMap::new();
    for sym in view.symbols() {
        if sym.kind != gndli_core::SymbolKind::Data {
            continue;
        }
        let is_const = view
            .segment_at(sym.addr)
            .is_some_and(|seg| !seg.perms.contains(gndli_core::Perms::WRITE));
        let Some(tid) = sym.ty else {
            if sym.size > 0 {
                sym_sizes.entry(sym.addr).or_insert(SymSize {
                    size: sym.size,
                    is_const,
                });
            }
            continue;
        };
        let rtid = store.resolve_typedefs(tid).unwrap_or(tid);
        let Some(TypeDef::Array { elem, len }) = store.get(rtid) else {
            continue;
        };
        let Ok(Some(elem_sz)) = store.size_of(*elem) else {
            continue;
        };
        if elem_sz <= 1 || *len == 0 {
            continue;
        }
        let elem_ty = crate::export_types::type_id_to_ast(store, *elem);
        if matches!(elem_ty, AstType::Void) {
            continue;
        }
        cands.entry(sym.addr).or_insert(GlobalArrInfo {
            elem_ty,
            elem_sz,
            len: *len,
            is_const,
        });
    }
    let cenv = collect_consistent_env(func);
    let decl_counts = collect_decl_counts(func);
    let mut decl_tys: BTreeMap<String, AstType> = BTreeMap::new();
    for v in func.params.iter().chain(func.locals.iter()) {
        if decl_counts.get(&v.name).copied() == Some(1) {
            decl_tys.insert(v.name.clone(), v.ty.clone());
        }
    }
    crate::display_refine::walk_stmts(&func.body, 0, &mut |s| {
        if let AstStmtKind::VarDecl { var, .. } = &s.kind
            && decl_counts.get(&var.name).copied() == Some(1)
        {
            decl_tys.insert(var.name.clone(), var.ty.clone());
        }
    });
    // Also consider untyped data symbols (e.g. function-local `static struct S table[N]`) when
    // `sym.size == N * sizeof(S)` and a unique `S *` cursor is seeded from `table`.
    if !sym_sizes.is_empty() {
        let mut cursor_seeds: BTreeMap<Address, CursorSeed> = BTreeMap::new();
        let mut bad_addrs: BTreeSet<Address> = BTreeSet::new();
        crate::display_refine::walk_stmts(&func.body, 0, &mut |s| {
            let (dst_ty, rhs) = match &s.kind {
                AstStmtKind::VarDecl { var, init: Some(e) } => (&var.ty, e),
                AstStmtKind::Assign { lhs, rhs } => match &lhs.kind {
                    AstExprKind::Var(n) => match cenv.get(n).or_else(|| decl_tys.get(n)) {
                        Some(t) => (t, rhs),
                        None => return,
                    },
                    _ => return,
                },
                _ => return,
            };
            let Some((tid, sz)) = crate::struct_promote::struct_ptr_info(dst_ty, store) else {
                return;
            };
            if sz <= 1 {
                return;
            }
            let p = peel_non_narrow_casts(rhs, ptr_bits, ptr_bits);
            if let AstExprKind::Global { addr, .. } = &p.kind
                && !cands.contains_key(addr)
                && let Some(ss) = sym_sizes.get(addr)
                && ss.size >= sz
                && ss.size.is_multiple_of(sz)
            {
                let sty = crate::display_refine::display_struct_ast_type(store, tid);
                match cursor_seeds.get(addr) {
                    None => {
                        cursor_seeds.insert(
                            *addr,
                            CursorSeed {
                                elem_ty: sty,
                                elem_sz: sz,
                            },
                        );
                    }
                    Some(prev) if prev.elem_ty == sty && prev.elem_sz == sz => {}
                    _ => {
                        bad_addrs.insert(*addr);
                    }
                }
            }
        });
        for (addr, seed) in cursor_seeds {
            if bad_addrs.contains(&addr) {
                continue;
            }
            let ss = &sym_sizes[&addr];
            cands.insert(
                addr,
                GlobalArrInfo {
                    elem_ty: seed.elem_ty,
                    elem_sz: seed.elem_sz,
                    len: ss.size / seed.elem_sz,
                    is_const: ss.is_const,
                },
            );
        }
    }
    // Gate BOTH DWARF-typed and inferred globals on a strict whole-function check (including
    // `Assign.lhs`, dst/peer `S *` types, and at least one non-zero stride-multiple `Add`).
    let globals: BTreeMap<Address, GlobalArrInfo> = cands
        .into_iter()
        .filter(|(addr, info)| {
            all_global_uses_are_struct_array(func, *addr, info, &cenv, &decl_tys, ptr_bits)
        })
        .collect();
    if globals.is_empty() {
        return;
    }
    fn rw(e: &mut AstExpr, globals: &BTreeMap<Address, GlobalArrInfo>, ptr_bits: u16, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        if let AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs,
            rhs,
        } = &e.kind
            && lhs_width_ok(&lhs.ty, ptr_bits)
            && let lp = peel_non_narrow_casts(lhs, ptr_bits, ptr_bits)
            && let AstExprKind::Global { name, addr } = &lp.kind
            && let Some(info) = globals.get(addr)
            && matches!(
                &lp.ty,
                AstType::Ptr { pointee, .. } if matches!(pointee.as_ref(), AstType::Int { bits: 8, .. })
            )
            && let Some(byte_off) = is_valid_nonneg_byte_off(rhs, ptr_bits)
            && byte_off > 0
            && byte_off.is_multiple_of(info.elem_sz)
            && byte_off / info.elem_sz <= info.len
        {
            let idx = byte_off / info.elem_sz;
            let origin = e.origin_addr;
            let pty = if info.is_const {
                AstType::const_ptr(info.elem_ty.clone())
            } else {
                AstType::ptr(info.elem_ty.clone())
            };
            let g = AstExpr::new(
                AstExprKind::Global {
                    name: name.clone(),
                    addr: *addr,
                },
                pty.clone(),
                origin,
            );
            let elem_e = AstExpr::new(
                AstExprKind::Index {
                    base: Box::new(g),
                    index: Box::new(AstExpr::int_lit(u128::from(idx), ptr_bits, false, origin)),
                },
                info.elem_ty.clone(),
                origin,
            );
            *e = AstExpr::new(
                AstExprKind::Unary {
                    op: AstUnaryOp::AddrOf,
                    arg: Box::new(elem_e),
                },
                pty,
                origin,
            );
            return;
        }
        for_each_child_expr_mut(e, &mut |c| rw(c, globals, ptr_bits, d + 1));
        if let AstExprKind::Global { addr, .. } = &e.kind
            && let Some(info) = globals.get(addr)
            && matches!(
                &e.ty,
                AstType::Ptr { pointee, .. } if matches!(pointee.as_ref(), AstType::Int { bits: 8, .. })
            )
        {
            e.ty = if info.is_const {
                AstType::const_ptr(info.elem_ty.clone())
            } else {
                AstType::ptr(info.elem_ty.clone())
            };
        }
    }
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, _| {
        rw(e, &globals, ptr_bits, 0);
    });
}

fn all_global_uses_are_struct_array(
    func: &AstFunc,
    target: Address,
    info: &GlobalArrInfo,
    cenv: &FastMap<String, AstType>,
    decl_tys: &BTreeMap<String, AstType>,
    ptr_bits: u16,
) -> bool {
    /// Returns `Some(false)` for bare `Global`, `Some(true)` for valid `Global + k * elem_sz`.
    fn classify_g(
        e: &AstExpr,
        target: Address,
        info: &GlobalArrInfo,
        ptr_bits: u16,
    ) -> Option<bool> {
        let p = peel_non_narrow_casts(e, ptr_bits, ptr_bits);
        if matches!(&p.kind, AstExprKind::Global { addr, .. } if *addr == target) {
            return Some(false);
        }
        if let AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs,
            rhs,
        } = &p.kind
            && lhs_width_ok(&lhs.ty, ptr_bits)
            && let lp = peel_non_narrow_casts(lhs, ptr_bits, ptr_bits)
            && matches!(&lp.kind, AstExprKind::Global { addr, .. } if *addr == target)
            && matches!(
                &lp.ty,
                AstType::Ptr { pointee, .. } if matches!(pointee.as_ref(), AstType::Int { bits: 8, .. })
            )
            && let Some(bo) = is_valid_nonneg_byte_off(rhs, ptr_bits)
            && bo > 0
            && bo.is_multiple_of(info.elem_sz)
            && bo / info.elem_sz <= info.len
        {
            return Some(true);
        }
        None
    }
    fn has_g(e: &AstExpr, target: Address, d: usize) -> bool {
        if d > MAX_AST_DEPTH {
            return true;
        }
        if matches!(&e.kind, AstExprKind::Global { addr, .. } if *addr == target) {
            return true;
        }
        let mut hit = false;
        for_each_child_expr(e, &mut |c| {
            if !hit && has_g(c, target, d + 1) {
                hit = true;
            }
        });
        hit
    }
    let peer_is_elem_ptr = |e: &AstExpr| -> bool {
        let p = peel_non_narrow_casts(e, ptr_bits, ptr_bits);
        let ty = match &p.kind {
            AstExprKind::Var(n) => cenv
                .get(n)
                .or_else(|| decl_tys.get(n))
                .filter(|t| *t == &p.ty),
            _ => Some(&p.ty),
        };
        ty.is_some_and(|t| is_ptr_to_elem(t, &info.elem_ty, false))
    };
    let check_cmp = |c: &AstExpr, saw_end: &mut bool| -> bool {
        if !has_g(c, target, 0) {
            return true;
        }
        let AstExprKind::Binary {
            op: AstBinaryOp::Eq | AstBinaryOp::Ne,
            lhs,
            rhs,
        } = &c.kind
        else {
            return false;
        };
        let lh = has_g(lhs, target, 0);
        let rh = has_g(rhs, target, 0);
        if lh && rh {
            return false;
        }
        let (ge, pe) = if lh {
            (lhs.as_ref(), rhs.as_ref())
        } else {
            (rhs.as_ref(), lhs.as_ref())
        };
        let Some(is_add) = classify_g(ge, target, info, ptr_bits) else {
            return false;
        };
        if !peer_is_elem_ptr(pe) {
            return false;
        }
        if is_add {
            *saw_end = true;
        }
        true
    };
    let mut ok = true;
    let mut saw_end = false;
    crate::display_refine::walk_stmts(&func.body, 0, &mut |s| {
        if !ok {
            return;
        }
        match &s.kind {
            AstStmtKind::VarDecl {
                var,
                init: Some(rhs),
            } if has_g(rhs, target, 0) => {
                if let Some(is_add) = classify_g(rhs, target, info, ptr_bits)
                    && is_ptr_to_elem(&var.ty, &info.elem_ty, info.is_const)
                {
                    saw_end |= is_add;
                } else {
                    ok = false;
                }
            }
            AstStmtKind::Assign { lhs, rhs } => {
                if has_g(lhs, target, 0) {
                    ok = false;
                    return;
                }
                if has_g(rhs, target, 0) {
                    let dst_ty = match &lhs.kind {
                        AstExprKind::Var(n) => cenv
                            .get(n)
                            .or_else(|| decl_tys.get(n))
                            .filter(|t| *t == &lhs.ty),
                        _ => Some(&lhs.ty),
                    };
                    if let Some(is_add) = classify_g(rhs, target, info, ptr_bits)
                        && dst_ty.is_some_and(|t| is_ptr_to_elem(t, &info.elem_ty, info.is_const))
                    {
                        saw_end |= is_add;
                    } else {
                        ok = false;
                    }
                }
            }
            AstStmtKind::Return(Some(e)) if has_g(e, target, 0) => {
                if let Some(is_add) = classify_g(e, target, info, ptr_bits)
                    && is_ptr_to_elem(&func.ret_ty, &info.elem_ty, info.is_const)
                {
                    saw_end |= is_add;
                } else {
                    ok = false;
                }
            }
            AstStmtKind::If { cond, .. }
            | AstStmtKind::While { cond, .. }
            | AstStmtKind::DoWhile { cond, .. } => {
                if !check_cmp(cond, &mut saw_end) {
                    ok = false;
                }
            }
            AstStmtKind::For { cond: Some(c), .. } => {
                if !check_cmp(c, &mut saw_end) {
                    ok = false;
                }
            }
            AstStmtKind::Expr(e) | AstStmtKind::Switch { selector: e, .. }
                if has_g(e, target, 0) =>
            {
                ok = false;
            }
            _ => {}
        }
    });
    ok && saw_end
}

// ---------------------------------------------------------------------------
// 5. Orphaned division/remainder temporary pruning (for `display_w12_div`)
// ---------------------------------------------------------------------------

struct PruneCtx<'a> {
    cands: &'a BTreeSet<String>,
    cenv: &'a FastMap<String, AstType>,
    decl_counts: &'a FastMap<String, usize>,
    addr_taken: &'a FastSet<String>,
}

impl PruneCtx<'_> {
    fn is_safe(&self, name: &str) -> bool {
        self.cands.contains(name)
            && self.decl_counts.get(name).copied() == Some(1)
            && !self.addr_taken.contains(name)
            && self.cenv.contains_key(name)
    }
}

fn is_non_trapping_pure(e: &AstExpr, d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return false;
    }
    match &e.kind {
        AstExprKind::IntLit(_) | AstExprKind::BoolLit(_) | AstExprKind::Var(_) => true,
        AstExprKind::Cast { expr, .. } => is_non_trapping_pure(expr, d + 1),
        AstExprKind::Unary {
            op: AstUnaryOp::BitNot | AstUnaryOp::LogNot | AstUnaryOp::Neg,
            arg,
        } => is_non_trapping_pure(arg, d + 1),
        AstExprKind::Binary {
            op: AstBinaryOp::Div | AstBinaryOp::Rem,
            lhs,
            rhs,
        } => {
            let safe_d = matches!((&rhs.kind, &rhs.ty), (AstExprKind::IntLit(v), AstType::Int { bits, signed })
            if matches!(*bits, 8 | 16 | 32 | 64) && {
                let mv = *v & gndli_ir::bit_mask(*bits);
                if *signed { gndli_ir::sext_u128(mv, *bits) >= 2 } else { mv >= 2 }
            });
            safe_d && is_non_trapping_pure(lhs, d + 1)
        }
        AstExprKind::Binary { lhs, rhs, .. } => {
            is_non_trapping_pure(lhs, d + 1) && is_non_trapping_pure(rhs, d + 1)
        }
        _ => false,
    }
}

fn expr_reads_var(e: &AstExpr, name: &str, d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return true;
    }
    if matches!(&e.kind, AstExprKind::Var(n) if n == name)
        || matches!(&e.kind, AstExprKind::Raw(s) if s.contains(name))
    {
        return true;
    }
    let mut hit = false;
    for_each_child_expr(e, &mut |c| {
        if !hit && expr_reads_var(c, name, d + 1) {
            hit = true;
        }
    });
    hit
}

/// Remove pure unread `Assign`s first, then drop pure `VarDecl`s ONLY when zero references remain
/// anywhere in `func.body` (including LHS writes and `For.init`/`For.step`), and collapse
/// overwritten straight-line `T q = pure; ...; q = rhs;` -> `T q = rhs;`.
pub(crate) fn prune_orphaned_div_temps(
    func: &mut AstFunc,
    seed: &BTreeSet<String>,
    cenv: &FastMap<String, AstType>,
    decl_counts: &FastMap<String, usize>,
    addr_taken: &FastSet<String>,
) {
    if !ast_within_depth(&func.body) || crate::display_w12::stmts_have_raw(&func.body, 0) {
        return;
    }
    let mut cands = seed.clone();
    for _ in 0..MAX_DEAD_CLEAN_ROUNDS {
        let mut reads = gndli_core::new_fast_map();
        count_non_lhs_reads(&func.body, &mut reads, 0);
        let pctx = PruneCtx {
            cands: &cands,
            cenv,
            decl_counts,
            addr_taken,
        };
        let mut next_cands = BTreeSet::new();
        let mut changed = drop_unread_assigns(&mut func.body, &pctx, &reads, &mut next_cands, 0);
        let mut used = BTreeSet::new();
        crate::ast_cleanup::collect_used_vars_stmts(&func.body, &mut used, 0);
        changed |= drop_unused_decls_and_fold(&mut func.body, &pctx, &used, &mut next_cands, 0);
        if !changed {
            break;
        }
        cands.extend(next_cands);
    }
}

fn drop_unread_assigns(
    stmts: &mut Vec<AstStmt>,
    pctx: &PruneCtx<'_>,
    reads: &FastMap<String, usize>,
    next_cands: &mut BTreeSet<String>,
    d: usize,
) -> bool {
    if d > MAX_AST_DEPTH {
        return false;
    }
    let mut changed = false;
    for s in stmts.iter_mut() {
        match &mut s.kind {
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                changed |= drop_unread_assigns(then_body, pctx, reads, next_cands, d + 1);
                if let Some(eb) = else_body {
                    changed |= drop_unread_assigns(eb, pctx, reads, next_cands, d + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => {
                changed |= drop_unread_assigns(body, pctx, reads, next_cands, d + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    changed |= drop_unread_assigns(&mut a.body, pctx, reads, next_cands, d + 1);
                }
                if let Some(df) = default {
                    changed |= drop_unread_assigns(df, pctx, reads, next_cands, d + 1);
                }
            }
            _ => {}
        }
    }
    let before = stmts.len();
    stmts.retain(|s| match &s.kind {
        AstStmtKind::Assign { lhs, rhs }
            if matches!(&lhs.kind, AstExprKind::Var(n)
                if pctx.is_safe(n) && reads.get(n).copied().unwrap_or(0) == 0)
                && is_non_trapping_pure(rhs, 0) =>
        {
            collect_expr_vars(rhs, next_cands, 0);
            false
        }
        _ => true,
    });
    changed || stmts.len() != before
}

fn drop_unused_decls_and_fold(
    stmts: &mut Vec<AstStmt>,
    pctx: &PruneCtx<'_>,
    used: &BTreeSet<String>,
    next_cands: &mut BTreeSet<String>,
    d: usize,
) -> bool {
    if d > MAX_AST_DEPTH {
        return false;
    }
    let mut changed = false;
    for s in stmts.iter_mut() {
        match &mut s.kind {
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                changed |= drop_unused_decls_and_fold(then_body, pctx, used, next_cands, d + 1);
                if let Some(eb) = else_body {
                    changed |= drop_unused_decls_and_fold(eb, pctx, used, next_cands, d + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => {
                changed |= drop_unused_decls_and_fold(body, pctx, used, next_cands, d + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    changed |=
                        drop_unused_decls_and_fold(&mut a.body, pctx, used, next_cands, d + 1);
                }
                if let Some(df) = default {
                    changed |= drop_unused_decls_and_fold(df, pctx, used, next_cands, d + 1);
                }
            }
            _ => {}
        }
    }
    let before = stmts.len();
    stmts.retain(|s| match &s.kind {
        AstStmtKind::VarDecl { var, init }
            if pctx.is_safe(&var.name)
                && !used.contains(&var.name)
                && init.as_ref().is_none_or(|e| is_non_trapping_pure(e, 0)) =>
        {
            if let Some(e) = init {
                collect_expr_vars(e, next_cands, 0);
            }
            false
        }
        _ => true,
    });
    if stmts.len() != before {
        changed = true;
    }
    let mut i = 0usize;
    while i + 1 < stmts.len() {
        let Some(var) = (match &stmts[i].kind {
            AstStmtKind::VarDecl {
                var,
                init: Some(ie),
            } if pctx.is_safe(&var.name) && is_non_trapping_pure(ie, 0) => Some(var.clone()),
            _ => None,
        }) else {
            i += 1;
            continue;
        };
        let mut overwrite = None;
        for (j, st) in stmts.iter().enumerate().skip(i + 1) {
            match &st.kind {
                AstStmtKind::Assign { lhs, rhs } => {
                    if matches!(&lhs.kind, AstExprKind::Var(n) if n == &var.name) {
                        if !expr_reads_var(rhs, &var.name, 0) {
                            overwrite = Some(j);
                        }
                        break;
                    }
                    if expr_reads_var(lhs, &var.name, 0) || expr_reads_var(rhs, &var.name, 0) {
                        break;
                    }
                }
                AstStmtKind::VarDecl { init, .. } => {
                    if init
                        .as_ref()
                        .is_some_and(|e| expr_reads_var(e, &var.name, 0))
                    {
                        break;
                    }
                }
                AstStmtKind::Expr(e) => {
                    if expr_reads_var(e, &var.name, 0) {
                        break;
                    }
                }
                AstStmtKind::Comment(_) => {}
                _ => break,
            }
        }
        if let Some(j) = overwrite {
            let rhs = match &mut stmts[j].kind {
                AstStmtKind::Assign { rhs, .. } => {
                    core::mem::replace(rhs, AstExpr::bool_lit(false, None))
                }
                _ => {
                    i += 1;
                    continue;
                }
            };
            stmts[j].kind = AstStmtKind::VarDecl {
                var,
                init: Some(rhs),
            };
            stmts.remove(i);
            changed = true;
            continue;
        }
        i += 1;
    }
    changed
}
