// SPDX-License-Identifier: MIT OR Apache-2.0
//! C11-only idiomatic display type spellings (`size_t`, `char *`, `char **`, `char[N]`, 2D-array
//! row indexing) and `u128` high-64-bit-only lane collapse for 32-bit targets.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{ArchId, FastMap, FastSet, ProgramView, TypeDef, TypeId, new_fast_set};

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmtKind, AstType, MAX_AST_DEPTH};
use crate::display_ptr_opt::{ast_within_depth, peel_non_narrow_casts};
use crate::display_refine::{
    for_each_child_expr, for_each_child_expr_mut, walk_stmt_exprs_mut, walk_stmts,
};
use crate::display_struct_stores::is_nonneg_int_mask_within;
use crate::display_type_opt::collect_consistent_env;

struct CharRwCtx<'a> {
    cps: &'a BTreeSet<String>,
    ccps: &'a BTreeSet<String>,
    cpps: &'a BTreeSet<String>,
    carrs: &'a BTreeMap<String, u64>,
    char_signed: bool,
    ptr_bits: u16,
}

fn matching_i8_ptr_const(ty: &AstType, char_signed: bool) -> Option<bool> {
    match ty {
        AstType::Ptr { pointee, is_const } if matches!(pointee.as_ref(), AstType::Int { bits: 8, signed } if *signed == char_signed) => {
            Some(*is_const)
        }
        _ => None,
    }
}

fn is_matching_i8_ptr_ptr(ty: &AstType, char_signed: bool) -> bool {
    matches!(
        ty,
        AstType::Ptr {
            pointee,
            is_const: false,
        } if matching_i8_ptr_const(pointee, char_signed) == Some(false)
    )
}

fn verified_expr_ty<'a>(e: &'a AstExpr, cenv: &'a FastMap<String, AstType>) -> Option<&'a AstType> {
    match &e.kind {
        AstExprKind::Var(n) => cenv.get(n).filter(|t| *t == &e.ty),
        _ => Some(&e.ty),
    }
}

fn is_pure_or_float_bitcast(e: &AstExpr, d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return false;
    }
    match &e.kind {
        AstExprKind::IntLit(_)
        | AstExprKind::BoolLit(_)
        | AstExprKind::FloatLit { .. }
        | AstExprKind::StrLit(_)
        | AstExprKind::Var(_)
        | AstExprKind::Global { .. } => true,
        AstExprKind::Call { callee, args, .. } => {
            let is_bc = matches!(
                &callee.kind,
                AstExprKind::Global { name, .. } | AstExprKind::Var(name)
                    if matches!(
                        name.as_str(),
                        "gndli_f64_to_u64" | "gndli_u64_to_f64" | "gndli_f32_to_u32" | "gndli_u32_to_f32"
                    )
            );
            is_bc && args.iter().all(|a| is_pure_or_float_bitcast(a, d + 1))
        }
        AstExprKind::Unary {
            op: crate::ast::AstUnaryOp::Deref,
            ..
        }
        | AstExprKind::Index { .. }
        | AstExprKind::Member { is_arrow: true, .. }
        | AstExprKind::Raw(_) => false,
        AstExprKind::Binary {
            op: AstBinaryOp::Div | AstBinaryOp::Rem,
            ..
        } => false,
        _ => {
            let mut ok = true;
            for_each_child_expr(e, &mut |c| {
                if ok && !is_pure_or_float_bitcast(c, d + 1) {
                    ok = false;
                }
            });
            ok
        }
    }
}

/// Apply C11-only idiomatic display type spellings on a clone of `display_ast` right before
/// `print_c` (leaving `display_ast` untouched for `print_rs`):
/// - Preserve `size_t` from DWARF `TypeDef::Typedef { name: "size_t" }` on params and return type.
/// - Recover `char *` / `char **` (and `main`'s `char **argv`) from DWARF raw 8-bit `char` base
///   types (distinguishing `char` from `typedef int8_t` / `typedef uint8_t`), propagating `char *`
///   to locals assigned exclusively from `char *` and stripping redundant `(const char *)` casts.
/// - Fold 2D-array row pointers `(uintptr_t)adj + idx * (N * sizeof(T))` -> `adj[idx]`.
pub(crate) fn apply_c_only_display_types(func: &mut AstFunc, view: &ProgramView, ptr_bits: u16) {
    if !ast_within_depth(&func.body) {
        return;
    }
    let store = view.types();
    let char_signed = matches!(
        view.arch(),
        ArchId::X86 | ArchId::X86_64 | ArchId::Mips32 | ArchId::Mips64
    );
    let is_size_t_tid = |tid: TypeId| -> bool {
        matches!(store.get(tid), Some(TypeDef::Typedef { name, .. }) if name == "size_t")
    };
    let is_raw_char_tid = |tid: TypeId| -> bool {
        matches!(
            store.get(tid),
            Some(TypeDef::Int { bits: 8, signed }) if *signed == char_signed
        )
    };
    let is_raw_char_ptr_tid = |tid: TypeId| -> bool {
        matches!(
            store.get(tid),
            Some(TypeDef::Pointer { pointee, .. }) if is_raw_char_tid(*pointee)
        )
    };
    let is_raw_char_ptr_ptr_tid = |tid: TypeId| -> bool {
        matches!(
            store.get(tid),
            Some(TypeDef::Pointer { pointee, .. }) if is_raw_char_ptr_tid(*pointee)
        )
    };
    let is_raw_char_arr_tid = |tid: TypeId| -> bool {
        matches!(
            store.get(tid),
            Some(TypeDef::Array { elem, .. }) if is_raw_char_tid(*elem)
        )
    };

    // 0. Reflect DWARF `DW_TAG_unspecified_parameters` (`...`) on C11 display signatures when at
    //    least one named parameter is present (leaving `out.ast` untouched for compilable export).
    if !func.variadic
        && !func.params.is_empty()
        && let Some(frec) = view.function_at(func.entry)
        && let Some(sig_id) = frec.signature
        && matches!(
            view.get_type(sig_id),
            Some(TypeDef::FuncProto { variadic: true, params, .. })
                if func.params.len() == params.len()
        )
    {
        func.variadic = true;
    }

    // 1. `size_t` on return type & params (leaving `Var.ty` in body as `uint(ptr_bits)` so all
    //    `print_c` width/signedness/compound-assign checks remain exact).
    let size_t_ty = |tid: TypeId| AstType::Named {
        kind: String::new(),
        name: "size_t".to_string(),
        type_id: Some(tid),
    };
    if let Some(rtid) = func.ret_type_id
        && func.ret_ty == AstType::uint(ptr_bits)
        && is_size_t_tid(rtid)
    {
        func.ret_ty = size_t_ty(rtid);
    }
    let decl_counts = crate::strip_goto_const::collect_decl_counts(func);
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let mut char_ptrs: BTreeSet<String> = BTreeSet::new();
    let mut const_char_ptrs: BTreeSet<String> = BTreeSet::new();
    let mut char_ptr_ptrs: BTreeSet<String> = BTreeSet::new();
    for (idx, p) in func.params.iter_mut().enumerate() {
        let unique = decl_counts.get(&p.name).copied() == Some(1) && !addr_taken.contains(&p.name);
        if let Some(tid) = p.type_id {
            if p.ty == AstType::uint(ptr_bits) && is_size_t_tid(tid) {
                p.ty = size_t_ty(tid);
                continue;
            }
            if unique
                && is_raw_char_ptr_tid(tid)
                && let Some(is_const) = matching_i8_ptr_const(&p.ty, char_signed)
            {
                if is_const {
                    p.ty = AstType::c_str();
                    const_char_ptrs.insert(p.name.clone());
                } else {
                    p.ty = AstType::c_mut_str();
                    char_ptrs.insert(p.name.clone());
                }
                continue;
            }
            if unique && is_raw_char_ptr_ptr_tid(tid) && is_matching_i8_ptr_ptr(&p.ty, char_signed)
            {
                p.ty = AstType::ptr(AstType::c_mut_str());
                char_ptr_ptrs.insert(p.name.clone());
                continue;
            }
        }
        if unique && func.name == "main" && idx == 1 && is_matching_i8_ptr_ptr(&p.ty, char_signed) {
            p.ty = AstType::ptr(AstType::c_mut_str());
            char_ptr_ptrs.insert(p.name.clone());
        }
    }
    // Also mark local `char buf[N]` arrays (only when DWARF says raw `char[N]` and signedness
    // matches the target's plain `char`).
    let mut char_arrs: BTreeMap<String, u64> = BTreeMap::new();
    for l in &mut func.locals {
        if decl_counts.get(&l.name).copied() == Some(1)
            && !addr_taken.contains(&l.name)
            && let Some(tid) = l.type_id
            && is_raw_char_arr_tid(tid)
            && let AstType::Array { elem, len } = &l.ty
            && matches!(elem.as_ref(), AstType::Int { bits: 8, signed } if *signed == char_signed)
        {
            let arr_len = *len;
            l.ty = AstType::Array {
                elem: Box::new(AstType::Named {
                    kind: String::new(),
                    name: "char".to_string(),
                    type_id: None,
                }),
                len: arr_len,
            };
            char_arrs.insert(l.name.clone(), arr_len);
        }
    }
    // Propagate `char *` to matching-signedness `int8_t *`/`uint8_t *` locals whose every def
    // comes from a `char *` (with at least one non-NULL seed, e.g. `var_5 = dst + result`).
    if !char_ptrs.is_empty()
        || !const_char_ptrs.is_empty()
        || !char_ptr_ptrs.is_empty()
        || !char_arrs.is_empty()
    {
        let cenv0 = collect_consistent_env(func);
        let mut local_cands: FastSet<String> = new_fast_set();
        let is_elig_local = |name: &str, ty: &AstType| -> bool {
            decl_counts.get(name).copied() == Some(1)
                && !addr_taken.contains(name)
                && cenv0.get(name) == Some(ty)
                && matching_i8_ptr_const(ty, char_signed) == Some(false)
        };
        for l in &func.locals {
            if is_elig_local(&l.name, &l.ty) {
                local_cands.insert(l.name.clone());
            }
        }
        walk_stmts(&func.body, 0, &mut |s| {
            if let AstStmtKind::VarDecl { var, .. } = &s.kind
                && is_elig_local(&var.name, &var.ty)
            {
                local_cands.insert(var.name.clone());
            }
        });
        // Returns `Some(true)` for a non-NULL `char *` seed, `Some(false)` for NULL, `None` else.
        let char_src_kind = |e: &AstExpr,
                             cps: &BTreeSet<String>,
                             cpps: &BTreeSet<String>|
         -> Option<bool> {
            let p = peel_non_narrow_casts(e, ptr_bits, ptr_bits);
            match &p.kind {
                AstExprKind::IntLit(0) => Some(false),
                AstExprKind::Var(n) if cps.contains(n) => Some(true),
                AstExprKind::Binary {
                    op: AstBinaryOp::Add | AstBinaryOp::Sub,
                    lhs,
                    rhs,
                } if !rhs.ty.is_ptr()
                    && matches!(&peel_non_narrow_casts(lhs, ptr_bits, ptr_bits).kind, AstExprKind::Var(n) if cps.contains(n)) =>
                {
                    Some(true)
                }
                AstExprKind::Index { base, .. } if matches!(&base.kind, AstExprKind::Var(n) if cpps.contains(n)) => {
                    Some(true)
                }
                _ => None,
            }
        };
        let mut promoted: BTreeSet<String> = BTreeSet::new();
        for _ in 0..4 {
            let mut bad = new_fast_set();
            let mut has_seed = new_fast_set();
            walk_stmts(&func.body, 0, &mut |s| {
                let (n, rhs) = match &s.kind {
                    AstStmtKind::VarDecl { var, init: Some(e) } => (var.name.as_str(), e),
                    AstStmtKind::Assign { lhs, rhs } => match &lhs.kind {
                        AstExprKind::Var(n) => (n.as_str(), rhs),
                        _ => return,
                    },
                    _ => return,
                };
                if local_cands.contains(n) && !char_ptrs.contains(n) {
                    match char_src_kind(rhs, &char_ptrs, &char_ptr_ptrs) {
                        Some(true) => {
                            has_seed.insert(n.to_string());
                        }
                        Some(false) => {}
                        None => {
                            bad.insert(n.to_string());
                        }
                    }
                }
            });
            let newly: Vec<String> = local_cands
                .iter()
                .filter(|n| !char_ptrs.contains(*n) && has_seed.contains(*n) && !bad.contains(*n))
                .cloned()
                .collect();
            if newly.is_empty() {
                break;
            }
            for n in newly {
                char_ptrs.insert(n.clone());
                promoted.insert(n);
            }
        }
        for l in &mut func.locals {
            if promoted.contains(&l.name) {
                l.ty = AstType::c_mut_str();
            }
        }
        crate::display_refine::walk_stmts_mut(&mut func.body, 0, &mut |s| {
            if let AstStmtKind::VarDecl { var, .. } = &mut s.kind
                && promoted.contains(&var.name)
            {
                var.ty = AstType::c_mut_str();
            }
        });
        // Refresh `Var.ty` for `char *` / `const char *` / `char **` and drop redundant casts
        // without ever flipping target `char` signedness or discarding `const`.
        fn rw_char(
            e: &mut AstExpr,
            ctx: &CharRwCtx<'_>,
            in_deref: bool,
            in_addr_of: bool,
            d: usize,
        ) {
            if d > MAX_AST_DEPTH {
                return;
            }
            match &mut e.kind {
                AstExprKind::Unary {
                    op: crate::ast::AstUnaryOp::AddrOf,
                    arg,
                } => rw_char(arg, ctx, false, true, d + 1),
                AstExprKind::Unary {
                    op: crate::ast::AstUnaryOp::Deref,
                    arg,
                } => rw_char(arg, ctx, !in_addr_of, false, d + 1),
                AstExprKind::Index { base, index } => {
                    rw_char(base, ctx, !in_addr_of, false, d + 1);
                    rw_char(index, ctx, false, false, d + 1);
                }
                _ => for_each_child_expr_mut(e, &mut |c| rw_char(c, ctx, false, false, d + 1)),
            }
            match &e.kind {
                AstExprKind::Var(n) if ctx.cps.contains(n) => {
                    e.ty = AstType::c_mut_str();
                }
                AstExprKind::Var(n) if ctx.ccps.contains(n) => {
                    e.ty = AstType::c_str();
                }
                AstExprKind::Var(n) if ctx.cpps.contains(n) => {
                    e.ty = AstType::ptr(AstType::c_mut_str());
                }
                AstExprKind::Var(n) if ctx.carrs.contains_key(n) => {
                    if let Some(&len) = ctx.carrs.get(n) {
                        e.ty = AstType::Array {
                            elem: Box::new(AstType::Named {
                                kind: String::new(),
                                name: "char".to_string(),
                                type_id: None,
                            }),
                            len,
                        };
                    }
                }
                AstExprKind::Index { base, .. } if matches!(&base.kind, AstExprKind::Var(n) if ctx.cpps.contains(n)) =>
                {
                    e.ty = AstType::c_mut_str();
                }
                AstExprKind::Binary {
                    op: AstBinaryOp::Add | AstBinaryOp::Sub,
                    lhs,
                    rhs,
                } if !rhs.ty.is_ptr()
                    && (lhs.ty == AstType::c_mut_str() || lhs.ty == AstType::c_str()) =>
                {
                    e.ty = lhs.ty.clone();
                }
                AstExprKind::Cast { target, expr: inn } if *target == AstType::c_str() => {
                    let p = peel_non_narrow_casts(inn, ctx.ptr_bits, ctx.ptr_bits);
                    let is_c = p.ty == AstType::c_mut_str()
                        || p.ty == AstType::c_str()
                        || matches!(
                            &p.kind,
                            AstExprKind::Var(n)
                                if ctx.cps.contains(n)
                                    || ctx.ccps.contains(n)
                                    || ctx.carrs.contains_key(n)
                        );
                    if is_c {
                        *e = p.clone();
                    }
                }
                AstExprKind::Cast { target, expr: inn } if *target == AstType::c_mut_str() => {
                    let p = peel_non_narrow_casts(inn, ctx.ptr_bits, ctx.ptr_bits);
                    let is_mut_c = p.ty == AstType::c_mut_str()
                        || matches!(
                            &p.kind,
                            AstExprKind::Var(n) if ctx.cps.contains(n) || ctx.carrs.contains_key(n)
                        );
                    if is_mut_c {
                        *e = p.clone();
                    }
                }
                AstExprKind::Cast { target, expr: inn } if in_deref => {
                    if let Some(t_const) = matching_i8_ptr_const(target, ctx.char_signed) {
                        let p = peel_non_narrow_casts(inn, ctx.ptr_bits, ctx.ptr_bits);
                        if p.ty == AstType::c_mut_str() || (t_const && p.ty == AstType::c_str()) {
                            *e = p.clone();
                        }
                    }
                }
                _ => {}
            }
        }
        let ctx = CharRwCtx {
            cps: &char_ptrs,
            ccps: &const_char_ptrs,
            cpps: &char_ptr_ptrs,
            carrs: &char_arrs,
            char_signed,
            ptr_bits,
        };
        walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, _| {
            rw_char(e, &ctx, false, false, 0);
        });
        // Drop `(uint32_t)`/`(int8_t *)` wrappers on `char *` / `char **` assignments and update
        // struct `Member` LHS types whose DWARF field is raw `char *`.
        crate::display_refine::walk_stmts_mut(&mut func.body, 0, &mut |s| match &mut s.kind {
            AstStmtKind::VarDecl { var, init: Some(e) }
                if var.ty == AstType::c_mut_str()
                    || var.ty == AstType::ptr(AstType::c_mut_str()) =>
            {
                let p = peel_non_narrow_casts(e, ptr_bits, ptr_bits);
                if p.ty == var.ty {
                    *e = p.clone();
                }
            }
            AstStmtKind::Assign { lhs, rhs } => {
                if let AstExprKind::Member { base, field, .. } = &lhs.kind
                    && rhs.ty == AstType::c_mut_str()
                {
                    let raw_sty = match &base.ty {
                        AstType::Ptr { pointee, .. } => pointee.as_ref(),
                        other => other,
                    };
                    if let AstType::Named {
                        type_id: Some(tid), ..
                    } = raw_sty
                        && let Some(TypeDef::Struct { fields, .. }) =
                            store.get(store.resolve_typedefs(*tid).unwrap_or(*tid))
                        && fields.iter().any(|f| {
                            crate::ast::sanitize_c_ident(&f.name, "field") == *field
                                && is_raw_char_ptr_tid(f.ty)
                        })
                    {
                        lhs.ty = AstType::c_mut_str();
                    }
                }
                if lhs.ty == AstType::c_mut_str() || lhs.ty == AstType::ptr(AstType::c_mut_str()) {
                    let p = peel_non_narrow_casts(rhs, ptr_bits, ptr_bits);
                    if p.ty == lhs.ty {
                        *rhs = p.clone();
                    }
                }
            }
            _ => {}
        });
    }
    // Strip redundant `(void *)` on `free(p)` in C11 (any non-const object pointer converts
    // implicitly; keep the cast on `const T *`, `const char *`, and stale/conflicting `Var`s).
    let cenv = collect_consistent_env(func);
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, _| {
        if let AstExprKind::Call { callee, args, .. } = &mut e.kind
            && matches!(&callee.kind, AstExprKind::Global { name, .. } if name == "free")
            && args.len() == 1
            && let Some(a0) = args.first_mut()
            && let AstExprKind::Cast { target, expr: inn } = &a0.kind
            && target.is_void_ptr()
            && let Some(ity) = verified_expr_ty(inn, &cenv)
            && ity.is_ptr()
            && !matches!(ity, AstType::Ptr { is_const: true, .. })
            && *ity != AstType::c_str()
        {
            *a0 = inn.as_ref().clone();
        }
    });

    // 2. Fold 2D-array row pointers `(T *)((uintptr_t)adj + idx * (N * sizeof(T)))` -> `adj[idx]`.
    fn try_fold_2d_row(
        e: &AstExpr,
        cenv: &FastMap<String, AstType>,
        ptr_bits: u16,
        expected: Option<&AstType>,
    ) -> Option<AstExpr> {
        let p = peel_non_narrow_casts(e, ptr_bits, ptr_bits);
        if !(p.ty.is_ptr() || (p.ty.is_int_or_bool() && p.ty.bit_width() >= ptr_bits)) {
            return None;
        }
        let AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs,
            rhs,
        } = &p.kind
        else {
            return None;
        };
        let AstExprKind::Var(an) = &peel_non_narrow_casts(lhs, ptr_bits, ptr_bits).kind else {
            return None;
        };
        let Some(AstType::Ptr { pointee, is_const }) = cenv.get(an) else {
            return None;
        };
        let AstType::Array { elem, len } = pointee.as_ref() else {
            return None;
        };
        if *len == 0 {
            return None;
        }
        let esz: u64 = match elem.as_ref() {
            AstType::Bool => 1,
            AstType::Int {
                bits: b @ (8 | 16 | 32 | 64),
                ..
            } => u64::from(*b / 8),
            _ => return None,
        };
        let row_bytes = len.checked_mul(esz)?;
        let rp = peel_non_narrow_casts(rhs, ptr_bits, ptr_bits);
        if rp.ty.is_ptr() || !rp.ty.is_int_or_bool() || rp.ty.bit_width() < ptr_bits {
            return None;
        }
        let idx = match &rp.kind {
            AstExprKind::Binary {
                op: AstBinaryOp::Mul,
                lhs: ml,
                rhs: mr,
            } => {
                let (idx_e, lit_e, lit_on_rhs) = if matches!(mr.kind, AstExprKind::IntLit(k) if k == u128::from(row_bytes))
                    && is_nonneg_int_mask_within(mr, 64)
                {
                    (ml.as_ref(), mr.as_ref(), true)
                } else if matches!(ml.kind, AstExprKind::IntLit(k) if k == u128::from(row_bytes))
                    && is_nonneg_int_mask_within(ml, 64)
                {
                    (mr.as_ref(), ml.as_ref(), false)
                } else {
                    return None;
                };
                let ity = verified_expr_ty(idx_e, cenv)?;
                if ity.is_ptr() || !ity.is_int_or_bool() {
                    return None;
                }
                let idx_wide = ity.bit_width() >= ptr_bits
                    && !(ptr_bits > 32 && crate::strip_goto_const::is_i32_fitting_s64_lit(idx_e));
                // `print_c` skips `widen_64_lhs` when either operand is an `IntLit`, drops `LL` on
                // `i32`-fitting `sint(64)`, and only forces `ULL` via `widen_lit` on the RHS.
                let lit_wide = !lit_e.ty.is_ptr()
                    && lit_e.ty.is_int_or_bool()
                    && lit_e.ty.bit_width() >= ptr_bits
                    && !(ptr_bits > 32
                        && (crate::strip_goto_const::is_i32_fitting_s64_lit(lit_e)
                            || (!lit_on_rhs && row_bytes <= i32::MAX as u64)));
                if !idx_wide && !lit_wide {
                    return None;
                }
                idx_e.clone()
            }
            _ => return None,
        };
        let row_ptr_ty = if *is_const {
            AstType::const_ptr(elem.as_ref().clone())
        } else {
            AstType::ptr(elem.as_ref().clone())
        };
        if e.ty != row_ptr_ty && expected != Some(&row_ptr_ty) {
            return None;
        }
        let orig = e.origin_addr;
        let base_ty = cenv[an].clone();
        Some(AstExpr::new(
            AstExprKind::Index {
                base: Box::new(AstExpr::var(an.clone(), base_ty, orig)),
                index: Box::new(idx),
            },
            row_ptr_ty,
            orig,
        ))
    }
    fn rw_2d(e: &mut AstExpr, cenv: &FastMap<String, AstType>, ptr_bits: u16, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        for_each_child_expr_mut(e, &mut |c| rw_2d(c, cenv, ptr_bits, d + 1));
        if let Some(repl) = try_fold_2d_row(e, cenv, ptr_bits, None) {
            *e = repl;
        }
    }
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, is_lhs| {
        if !is_lhs {
            rw_2d(e, &cenv, ptr_bits, 0);
        }
    });
    crate::display_refine::walk_stmts_mut(&mut func.body, 0, &mut |s| match &mut s.kind {
        AstStmtKind::VarDecl { var, init: Some(e) } => {
            if let Some(repl) = try_fold_2d_row(e, &cenv, ptr_bits, Some(&var.ty)) {
                *e = repl;
            }
        }
        AstStmtKind::Assign { lhs, rhs } => {
            if let Some(lty) = verified_expr_ty(lhs, &cenv)
                && let Some(repl) = try_fold_2d_row(rhs, &cenv, ptr_bits, Some(lty))
            {
                *rhs = repl;
            }
        }
        _ => {}
    });
}

/// Collapse `unsigned __int128` locals whose ONLY observed bits are the upper 64-bit lane
/// (`(uint64_t)(v >> 64)` or forwarding into another upper-lane-only `u128` local) into plain
/// `uint64_t` locals. Eliminates spurious `__int128` on 32-bit ARM VFP/NEON `d`-in-`q` pairs.
pub(crate) fn collapse_hi64_only_u128_locals(func: &mut AstFunc) {
    if !ast_within_depth(&func.body) {
        return;
    }
    let cenv = collect_consistent_env(func);
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let params: FastSet<String> = func.params.iter().map(|p| p.name.clone()).collect();
    let mut cands: FastSet<String> = cenv
        .iter()
        .filter(|(n, ty)| {
            !params.contains(*n) && !addr_taken.contains(*n) && **ty == AstType::uint(128)
        })
        .map(|(n, _)| n.clone())
        .collect();
    if cands.is_empty() {
        return;
    }
    fn is_unsigned_le64(ty: &AstType) -> bool {
        matches!(ty, AstType::Bool)
            || matches!(ty, AstType::Int { signed: false, bits } if *bits <= 64)
    }
    fn extract_hi64(
        e: &AstExpr,
        cands: &FastSet<String>,
        cenv: &FastMap<String, AstType>,
        d: usize,
    ) -> Option<AstExpr> {
        if d > 8 {
            return None;
        }
        let orig = e.origin_addr;
        match &e.kind {
            AstExprKind::IntLit(v) => match e.ty {
                AstType::Int { bits, signed: true } if (1..=128).contains(&bits) => {
                    let sv = gndli_ir::sext_u128(*v & gndli_ir::bit_mask(bits), bits) as u128;
                    Some(AstExpr::int_lit(sv >> 64, 64, false, orig))
                }
                AstType::Int { signed: false, .. } | AstType::Unknown { .. } | AstType::Bool => {
                    Some(AstExpr::int_lit(*v >> 64, 64, false, orig))
                }
                _ => None,
            },
            AstExprKind::Var(n) if cands.contains(n) => {
                Some(AstExpr::var(n.clone(), AstType::uint(64), orig))
            }
            AstExprKind::Binary {
                op: AstBinaryOp::BitOr,
                lhs,
                rhs,
            } => {
                let is_lo_only = |x: &AstExpr| match &x.kind {
                    AstExprKind::IntLit(_) => is_nonneg_int_mask_within(x, 64),
                    AstExprKind::Binary {
                        op: AstBinaryOp::BitAnd,
                        lhs: lm,
                        rhs: rm,
                    } => is_nonneg_int_mask_within(rm, 64) || is_nonneg_int_mask_within(lm, 64),
                    AstExprKind::Cast { target, expr: inn } => {
                        is_unsigned_le64(target)
                            || (*target == AstType::uint(128)
                                && verified_expr_ty(inn, cenv).is_some_and(is_unsigned_le64))
                    }
                    _ => false,
                };
                if is_lo_only(lhs) && is_pure_or_float_bitcast(lhs, 0) {
                    extract_hi64(rhs, cands, cenv, d + 1)
                } else if is_lo_only(rhs) && is_pure_or_float_bitcast(rhs, 0) {
                    extract_hi64(lhs, cands, cenv, d + 1)
                } else {
                    None
                }
            }
            AstExprKind::Binary {
                op: AstBinaryOp::Shl,
                lhs,
                rhs,
            } if matches!(rhs.kind, AstExprKind::IntLit(64)) => {
                let p = match &lhs.kind {
                    AstExprKind::Cast { target, expr: inn } if *target == AstType::uint(128) => {
                        inn.as_ref()
                    }
                    _ => lhs.as_ref(),
                };
                let pty = verified_expr_ty(p, cenv)?;
                if pty.is_ptr() || !pty.is_int_or_bool() || pty.bit_width() > 64 {
                    return None;
                }
                if *pty == AstType::uint(64) {
                    Some(p.clone())
                } else {
                    Some(AstExpr::new(
                        AstExprKind::Cast {
                            target: AstType::uint(64),
                            expr: Box::new(p.clone()),
                        },
                        AstType::uint(64),
                        orig,
                    ))
                }
            }
            _ => None,
        }
    }
    fn check_reads(e: &AstExpr, cands: &FastSet<String>, bad: &mut FastSet<String>, d: usize) {
        if d > MAX_AST_DEPTH {
            bad.extend(cands.iter().cloned());
            return;
        }
        if let AstExprKind::Cast { target, expr: inn } = &e.kind
            && !target.is_ptr()
            && target.is_int_or_bool()
            && target.bit_width() <= 64
            && let AstExprKind::Binary {
                op: AstBinaryOp::Shr,
                lhs,
                rhs,
            } = &inn.kind
            && matches!(rhs.kind, AstExprKind::IntLit(64))
            && matches!(&lhs.kind, AstExprKind::Var(n) if cands.contains(n))
        {
            return;
        }
        if let AstExprKind::Var(n) = &e.kind
            && cands.contains(n)
        {
            bad.insert(n.clone());
            return;
        }
        for_each_child_expr(e, &mut |c| check_reads(c, cands, bad, d + 1));
    }
    let mut converged = false;
    for _ in 0..8 {
        let mut bad = new_fast_set();
        walk_stmts(&func.body, 0, &mut |s| match &s.kind {
            AstStmtKind::VarDecl { var, init: Some(e) } if cands.contains(&var.name) => {
                if let Some(hi) = extract_hi64(e, &cands, &cenv, 0) {
                    if !matches!(&hi.kind, AstExprKind::Var(n) if cands.contains(n)) {
                        check_reads(&hi, &cands, &mut bad, 0);
                    }
                } else {
                    bad.insert(var.name.clone());
                    check_reads(e, &cands, &mut bad, 0);
                }
            }
            AstStmtKind::Assign { lhs, rhs } => {
                if let AstExprKind::Var(n) = &lhs.kind
                    && cands.contains(n)
                {
                    if let Some(hi) = extract_hi64(rhs, &cands, &cenv, 0) {
                        if !matches!(&hi.kind, AstExprKind::Var(rn) if cands.contains(rn)) {
                            check_reads(&hi, &cands, &mut bad, 0);
                        }
                    } else {
                        bad.insert(n.clone());
                        check_reads(rhs, &cands, &mut bad, 0);
                    }
                } else {
                    check_reads(lhs, &cands, &mut bad, 0);
                    check_reads(rhs, &cands, &mut bad, 0);
                }
            }
            AstStmtKind::VarDecl { init: Some(e), .. }
            | AstStmtKind::Expr(e)
            | AstStmtKind::Return(Some(e)) => check_reads(e, &cands, &mut bad, 0),
            AstStmtKind::If { cond, .. }
            | AstStmtKind::While { cond, .. }
            | AstStmtKind::DoWhile { cond, .. } => check_reads(cond, &cands, &mut bad, 0),
            AstStmtKind::For { cond: Some(c), .. } => check_reads(c, &cands, &mut bad, 0),
            AstStmtKind::Switch { selector, .. } => check_reads(selector, &cands, &mut bad, 0),
            _ => {}
        });
        let before = cands.len();
        cands.retain(|n| !bad.contains(n));
        if cands.len() == before {
            converged = true;
            break;
        }
    }
    if !converged || cands.is_empty() {
        return;
    }
    for l in &mut func.locals {
        if cands.contains(&l.name) {
            l.ty = AstType::uint(64);
        }
    }
    crate::display_refine::walk_stmts_mut(&mut func.body, 0, &mut |s| match &mut s.kind {
        AstStmtKind::VarDecl { var, init } if cands.contains(&var.name) => {
            var.ty = AstType::uint(64);
            if let Some(e) = init
                && let Some(hi) = extract_hi64(e, &cands, &cenv, 0)
            {
                *e = hi;
            }
        }
        AstStmtKind::Assign { lhs, rhs } => {
            if let AstExprKind::Var(n) = &lhs.kind
                && cands.contains(n)
                && let Some(hi) = extract_hi64(rhs, &cands, &cenv, 0)
            {
                lhs.ty = AstType::uint(64);
                *rhs = hi;
            }
        }
        _ => {}
    });
    fn rw_reads(e: &mut AstExpr, cands: &FastSet<String>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        if let AstExprKind::Binary {
            op: AstBinaryOp::Shr,
            lhs,
            rhs,
        } = &e.kind
            && matches!(rhs.kind, AstExprKind::IntLit(64))
            && let AstExprKind::Var(n) = &lhs.kind
            && cands.contains(n)
        {
            *e = AstExpr::var(n.clone(), AstType::uint(64), e.origin_addr);
            return;
        }
        for_each_child_expr_mut(e, &mut |c| rw_reads(c, cands, d + 1));
        if let AstExprKind::Cast { target, expr: inn } = &e.kind
            && *target == AstType::uint(64)
            && matches!(&inn.kind, AstExprKind::Var(n) if cands.contains(n))
        {
            *e = inn.as_ref().clone();
        }
    }
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, is_lhs| {
        if !(is_lhs && matches!(e.kind, AstExprKind::Var(_))) {
            rw_reads(e, &cands, 0);
        }
    });
}
