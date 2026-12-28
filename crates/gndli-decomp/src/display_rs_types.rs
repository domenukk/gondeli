// SPDX-License-Identifier: MIT OR Apache-2.0
//! Readable-Rust-only DWARF display type propagation (`size_t` -> `usize`, and sign-safe
//! `char *` / `const char *` -> `AstType::c_mut_str()` / `AstType::c_str()`).
//!
//! Runs strictly on a clone of `display_ast` right before `emit_rs_func_with_opts` with
//! `exact_wrapping: false`; `out.ast` and `export_rs_tu` are never touched.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{ArchId, ProgramView, TypeDef, TypeId, TypeStore};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp,
    MAX_AST_DEPTH, sanitize_c_ident,
};
use crate::display_ptr_opt::{ast_within_depth, peel_non_narrow_casts};
use crate::display_refine::{
    for_each_child_expr, for_each_child_expr_mut, walk_stmt_exprs_mut, walk_stmts, walk_stmts_mut,
};
use crate::display_type_opt::collect_consistent_env;
use crate::print_rs::rs_usize_ty;
use crate::strip_goto_const::collect_decl_counts;

const MAX_CHAR_PROP_ROUNDS: usize = 6;
const MAX_ASCII_BYTE: u128 = 0x7f;

/// Return `true` when `tid` is a DWARF `typedef ... size_t` whose byte size matches `ptr_bits`.
pub(crate) fn is_dwarf_size_t(store: &TypeStore, tid: TypeId, ptr_bits: u16) -> bool {
    if !matches!(ptr_bits, 32 | 64) {
        return false;
    }
    matches!(store.get(tid), Some(TypeDef::Typedef { name, .. }) if name == "size_t")
        && matches!(store.size_of(tid), Ok(Some(sz)) if sz == u64::from(ptr_bits / 8))
}

/// Map `ty` to `rs_usize_ty()` when `type_id` is a matching-width DWARF `size_t`.
pub(crate) fn map_rs_size_t(
    ty: &AstType,
    type_id: Option<TypeId>,
    store: &TypeStore,
    ptr_bits: u16,
) -> AstType {
    if matches!(ptr_bits, 32 | 64)
        && *ty == AstType::uint(ptr_bits)
        && type_id.is_some_and(|tid| is_dwarf_size_t(store, tid, ptr_bits))
    {
        rs_usize_ty()
    } else {
        ty.clone()
    }
}

struct LibcSizeSlots {
    ret_is_size: bool,
    param_idxs: &'static [usize],
}

/// Map standard C11 libc `size_t` parameter/return slots (whose builtin prototypes in `calls_fmt`
/// carry `type_id: None`) to `rs_usize_ty()` when their AST type matches `uint(ptr_bits)`.
pub(crate) fn map_libc_size_t_sig(
    name: &str,
    ret_ty: &mut AstType,
    ret_type_id: Option<TypeId>,
    params: &mut [AstType],
    param_type_ids: &[Option<TypeId>],
    ptr_bits: u16,
) {
    if !matches!(ptr_bits, 32 | 64) {
        return;
    }
    let u_ptr = AstType::uint(ptr_bits);
    let set_u = |t: &mut AstType| {
        if *t == u_ptr {
            *t = rs_usize_ty();
        }
    };
    let mk = |ret_is_size, param_idxs| LibcSizeSlots {
        ret_is_size,
        param_idxs,
    };
    let slots = match name {
        "strlen" => mk(true, &[]),
        "strnlen" => mk(true, &[1]),
        "memcpy" | "memmove" | "memset" | "memcmp" | "memchr" | "strncmp" | "strncpy"
        | "strncat" => mk(false, &[2]),
        "snprintf" | "vsnprintf" => mk(false, &[1]),
        "malloc" => mk(false, &[0]),
        "calloc" => mk(false, &[0, 1]),
        "realloc" => mk(false, &[1]),
        "fread" | "fwrite" => mk(true, &[1, 2]),
        "qsort" => mk(false, &[1, 2]),
        _ => return,
    };
    if slots.ret_is_size && ret_type_id.is_none() {
        set_u(ret_ty);
    }
    for &i in slots.param_idxs {
        if param_type_ids.get(i).copied().flatten().is_none()
            && let Some(p) = params.get_mut(i)
        {
            set_u(p);
        }
    }
}

/// Apply readable-Rust-only DWARF `size_t -> usize` and sign-safe `char * -> *mut u8` (via
/// `AstType::c_mut_str()` / `AstType::c_str()`, preserving char-buffer provenance for `b'='` /
/// `b'\0'` store literals).
pub(crate) fn apply_rs_only_display_types(
    func: &mut AstFunc,
    view: &ProgramView,
    ptr_bits: u16,
    fn_sigs: &BTreeMap<String, (AstType, Vec<AstType>, bool)>,
) {
    if !matches!(ptr_bits, 32 | 64) || !ast_within_depth(&func.body) {
        return;
    }
    let store = view.types();
    let decl_counts = collect_decl_counts(func);
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let cenv = collect_consistent_env(func);
    let u_ptr = AstType::uint(ptr_bits);
    let uty = rs_usize_ty();

    // 1. `size_t` -> `usize` on return type, unshadowed non-address-taken params/locals, and
    //    `size_t`-typed struct member accesses.
    if func.ret_ty == u_ptr
        && func
            .ret_type_id
            .is_some_and(|tid| is_dwarf_size_t(store, tid, ptr_bits))
    {
        func.ret_ty = uty.clone();
    }
    let mut usize_vars = BTreeSet::new();
    let can_retype_u = |name: &str, ty: &AstType, tid: Option<TypeId>| -> bool {
        *ty == u_ptr
            && decl_counts.get(name).copied() == Some(1)
            && !addr_taken.contains(name)
            && cenv.get(name) == Some(&u_ptr)
            && tid.is_some_and(|id| is_dwarf_size_t(store, id, ptr_bits))
    };
    for p in &mut func.params {
        if can_retype_u(&p.name, &p.ty, p.type_id) {
            p.ty = uty.clone();
            usize_vars.insert(p.name.clone());
        }
    }
    for l in &mut func.locals {
        if can_retype_u(&l.name, &l.ty, l.type_id) {
            l.ty = uty.clone();
            usize_vars.insert(l.name.clone());
        }
    }
    walk_stmts_mut(&mut func.body, 0, &mut |s| {
        if let AstStmtKind::VarDecl { var, .. } = &mut s.kind
            && can_retype_u(&var.name, &var.ty, var.type_id)
        {
            var.ty = uty.clone();
            usize_vars.insert(var.name.clone());
        }
    });
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, _| {
        refresh_usize_expr(e, &usize_vars, store, ptr_bits, 0);
    });

    // 2. Sign-safe DWARF `char *` / `const char *` -> `c_mut_str()` / `c_str()`.
    apply_rs_char_ptrs(func, view, ptr_bits, &decl_counts, &addr_taken, fn_sigs);

    // 3. Strip redundant same-width opposite-signedness cast on integer store RHS
    //    (exact in Rust since `(x as uK) as iK == x as iK` whenever `width(x) >= K`).
    let post_cenv = collect_consistent_env(func);
    let verified_int = |e: &AstExpr| -> Option<AstType> {
        let ty = match &e.kind {
            AstExprKind::Var(n) => {
                if decl_counts.get(n).copied() != Some(1) {
                    return None;
                }
                post_cenv.get(n).filter(|t| *t == &e.ty)?
            }
            AstExprKind::Unary {
                op: AstUnaryOp::Deref,
                arg,
            } => match &arg.ty {
                AstType::Ptr { pointee, .. } if pointee.as_ref() == &e.ty => &e.ty,
                AstType::Named { name, .. }
                    if (name == "char *" || name == "const char *") && e.ty == AstType::uint(8) =>
                {
                    &e.ty
                }
                _ => return None,
            },
            AstExprKind::Index { base, .. } => match &base.ty {
                AstType::Ptr { pointee, .. } | AstType::Array { elem: pointee, .. }
                    if pointee.as_ref() == &e.ty =>
                {
                    &e.ty
                }
                AstType::Named { name, .. }
                    if (name == "char *" || name == "const char *") && e.ty == AstType::uint(8) =>
                {
                    &e.ty
                }
                _ => return None,
            },
            AstExprKind::Member { .. } => &e.ty,
            _ => return None,
        };
        matches!(ty, AstType::Int { bits, .. } if matches!(*bits, 8 | 16 | 32 | 64))
            .then(|| ty.clone())
    };
    walk_stmts_mut(&mut func.body, 0, &mut |s| {
        if let AstStmtKind::Assign { lhs, rhs } = &mut s.kind
            && let Some(AstType::Int {
                bits: lb,
                signed: ls,
            }) = verified_int(lhs)
            && let AstExprKind::Cast {
                target:
                    AstType::Int {
                        bits: tb,
                        signed: ts,
                    },
                expr: inn,
            } = &rhs.kind
            && *tb == lb
            && *ts != ls
            && let Some(AstType::Int { bits: ib, .. }) = verified_int(inn)
            && ib >= lb
        {
            *rhs = (**inn).clone();
        }
    });
}

fn member_is_size_t(
    base_ty: &AstType,
    is_arrow: bool,
    field: &str,
    store: &TypeStore,
    ptr_bits: u16,
) -> bool {
    let sty = if is_arrow {
        match base_ty {
            AstType::Ptr { pointee, .. } => pointee.as_ref(),
            _ => return false,
        }
    } else {
        base_ty
    };
    let AstType::Named {
        type_id: Some(tid), ..
    } = sty
    else {
        return false;
    };
    let rtid = store.resolve_typedefs(*tid).unwrap_or(*tid);
    let Some(TypeDef::Struct { fields, .. }) = store.get(rtid) else {
        return false;
    };
    fields.iter().any(|f| {
        !f.name.is_empty()
            && sanitize_c_ident(&f.name, "field") == field
            && is_dwarf_size_t(store, f.ty, ptr_bits)
    })
}

fn refresh_usize_expr(
    e: &mut AstExpr,
    usize_vars: &BTreeSet<String>,
    store: &TypeStore,
    ptr_bits: u16,
    d: usize,
) {
    if d > MAX_AST_DEPTH {
        return;
    }
    for_each_child_expr_mut(e, &mut |c| {
        refresh_usize_expr(c, usize_vars, store, ptr_bits, d + 1);
    });
    match &e.kind {
        AstExprKind::Var(n) if usize_vars.contains(n) => {
            e.ty = rs_usize_ty();
        }
        AstExprKind::Member {
            base,
            field,
            is_arrow,
        } if e.ty == AstType::uint(ptr_bits)
            && member_is_size_t(&base.ty, *is_arrow, field, store, ptr_bits) =>
        {
            e.ty = rs_usize_ty();
        }
        AstExprKind::Binary { op, lhs, rhs }
            if !op.is_boolean() && e.ty == AstType::uint(ptr_bits) =>
        {
            let lu = crate::print_rs::is_rs_usize(&lhs.ty);
            let ru = crate::print_rs::is_rs_usize(&rhs.ty);
            let pmask = gndli_ir::bit_mask(ptr_bits);
            let is_shift = matches!(op, AstBinaryOp::Shl | AstBinaryOp::Shr);
            let lit_ok = |x: &AstExpr| matches!(x.kind, AstExprKind::IntLit(v) if v <= pmask);
            let shift_ok = is_shift
                && lu
                && matches!(rhs.kind, AstExprKind::IntLit(k) if k < u128::from(ptr_bits));
            if shift_ok || (!is_shift && ((lu && ru) || (lu && lit_ok(rhs)) || (ru && lit_ok(lhs))))
            {
                e.ty = rs_usize_ty();
            }
        }
        _ => {}
    }
}

fn matching_char_ptr_const(ty: &AstType, char_signed: bool) -> Option<bool> {
    match ty {
        AstType::Ptr { pointee, is_const } if matches!(pointee.as_ref(), AstType::Int { bits: 8, signed } if *signed == char_signed) => {
            Some(*is_const)
        }
        _ => None,
    }
}

fn apply_rs_char_ptrs(
    func: &mut AstFunc,
    view: &ProgramView,
    ptr_bits: u16,
    decl_counts: &gndli_core::FastMap<String, usize>,
    addr_taken: &gndli_core::FastSet<String>,
    fn_sigs: &BTreeMap<String, (AstType, Vec<AstType>, bool)>,
) {
    let store = view.types();
    let char_signed = matches!(
        view.arch(),
        ArchId::X86 | ArchId::X86_64 | ArchId::Mips32 | ArchId::Mips64
    );
    let cenv = collect_consistent_env(func);
    let is_raw_char_ptr = |tid: TypeId| -> bool {
        matches!(
            store.get(tid),
            Some(TypeDef::Pointer { pointee, .. })
                if matches!(store.get(*pointee), Some(TypeDef::Int { bits: 8, signed }) if *signed == char_signed)
        )
    };
    let mut mut_ptrs = BTreeSet::new();
    let mut const_ptrs = BTreeSet::new();
    for p in &func.params {
        if decl_counts.get(&p.name).copied() == Some(1)
            && !addr_taken.contains(&p.name)
            && cenv.get(&p.name) == Some(&p.ty)
            && p.type_id.is_some_and(is_raw_char_ptr)
            && let Some(ic) = matching_char_ptr_const(&p.ty, char_signed)
        {
            if ic {
                const_ptrs.insert(p.name.clone());
            } else {
                mut_ptrs.insert(p.name.clone());
            }
        }
    }
    if mut_ptrs.is_empty() && const_ptrs.is_empty() {
        return;
    }
    // Propagate `char *` to matching-signedness unshadowed locals whose every def is NULL or
    // derived from a `char *` (e.g. `var_5 = dst + result; var_7 = var_5;`).
    let mut local_cands = BTreeSet::new();
    let is_elig = |n: &str, ty: &AstType| -> bool {
        decl_counts.get(n).copied() == Some(1)
            && !addr_taken.contains(n)
            && cenv.get(n) == Some(ty)
            && matching_char_ptr_const(ty, char_signed) == Some(false)
    };
    for l in &func.locals {
        if is_elig(&l.name, &l.ty) {
            local_cands.insert(l.name.clone());
        }
    }
    walk_stmts(&func.body, 0, &mut |s| {
        if let AstStmtKind::VarDecl { var, .. } = &s.kind
            && is_elig(&var.name, &var.ty)
        {
            local_cands.insert(var.name.clone());
        }
    });
    for _ in 0..MAX_CHAR_PROP_ROUNDS {
        let mut bad = BTreeSet::new();
        let mut seeded = BTreeSet::new();
        walk_stmts(&func.body, 0, &mut |s| {
            let (n, rhs) = match &s.kind {
                AstStmtKind::VarDecl { var, init: Some(e) } => (var.name.as_str(), e),
                AstStmtKind::Assign { lhs, rhs } => match &lhs.kind {
                    AstExprKind::Var(n) => (n.as_str(), rhs),
                    _ => return,
                },
                _ => return,
            };
            if !local_cands.contains(n) || mut_ptrs.contains(n) {
                return;
            }
            match char_src_kind(rhs, &mut_ptrs, ptr_bits) {
                Some(true) => {
                    seeded.insert(n.to_string());
                }
                Some(false) => {}
                None => {
                    bad.insert(n.to_string());
                }
            }
        });
        let newly: Vec<String> = local_cands
            .iter()
            .filter(|n| !mut_ptrs.contains(*n) && seeded.contains(*n) && !bad.contains(*n))
            .cloned()
            .collect();
        if newly.is_empty() {
            break;
        }
        mut_ptrs.extend(newly);
    }
    // On signed-`char` targets (e.g. x86_64), converting `*mut i8` to `*mut u8` is only sound
    // when NO read relies on `i8` sign-extension or signed ordering (and no `*mut i8` escapes).
    if char_signed {
        let mut all: BTreeSet<String> = mut_ptrs.union(&const_ptrs).cloned().collect();
        if !all_char_uses_sign_agnostic(&func.body, &all, fn_sigs, ptr_bits, 0) {
            // Try per-seed restriction: fail closed for the whole group if any use is unsafe.
            all.clear();
            return;
        }
    }
    for p in &mut func.params {
        if mut_ptrs.contains(&p.name) {
            p.ty = AstType::c_mut_str();
        } else if const_ptrs.contains(&p.name) {
            p.ty = AstType::c_str();
        }
    }
    for l in &mut func.locals {
        if mut_ptrs.contains(&l.name) {
            l.ty = AstType::c_mut_str();
        }
    }
    walk_stmts_mut(&mut func.body, 0, &mut |s| {
        if let AstStmtKind::VarDecl { var, .. } = &mut s.kind
            && mut_ptrs.contains(&var.name)
        {
            var.ty = AstType::c_mut_str();
        }
    });
    rewrite_char_stmts(&mut func.body, &mut_ptrs, &const_ptrs, ptr_bits);
}

fn char_src_kind(e: &AstExpr, cps: &BTreeSet<String>, ptr_bits: u16) -> Option<bool> {
    char_src_kind_d(e, cps, ptr_bits, 0)
}

fn char_src_kind_d(e: &AstExpr, cps: &BTreeSet<String>, ptr_bits: u16, d: usize) -> Option<bool> {
    if d > MAX_AST_DEPTH {
        return None;
    }
    let p = peel_non_narrow_casts(e, ptr_bits, ptr_bits);
    match &p.kind {
        AstExprKind::IntLit(0) => Some(false),
        AstExprKind::Var(n) if cps.contains(n) => Some(true),
        AstExprKind::Binary {
            op: AstBinaryOp::Add | AstBinaryOp::Sub,
            lhs,
            rhs,
        } if !rhs.ty.is_ptr() && !expr_mentions_any(rhs, cps, 0) => {
            char_src_kind_d(lhs, cps, ptr_bits, d + 1).filter(|&b| b)
        }
        _ => None,
    }
}

fn is_char_derived_ptr(e: &AstExpr, all: &BTreeSet<String>, ptr_bits: u16, d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return false;
    }
    let p = peel_non_narrow_casts(e, ptr_bits, ptr_bits);
    match &p.kind {
        AstExprKind::Var(n) => all.contains(n),
        AstExprKind::Binary {
            op: AstBinaryOp::Add | AstBinaryOp::Sub,
            lhs,
            rhs,
        } => !expr_mentions_any(rhs, all, d + 1) && is_char_derived_ptr(lhs, all, ptr_bits, d + 1),
        _ => false,
    }
}

fn expr_mentions_any(e: &AstExpr, all: &BTreeSet<String>, d: usize) -> bool {
    if d > MAX_AST_DEPTH {
        return true;
    }
    match &e.kind {
        AstExprKind::Var(n) => all.contains(n),
        AstExprKind::Raw(s) => all.iter().any(|n| s.contains(n.as_str())),
        _ => {
            let mut hit = false;
            for_each_child_expr(e, &mut |c| {
                if !hit && expr_mentions_any(c, all, d + 1) {
                    hit = true;
                }
            });
            hit
        }
    }
}

fn is_byte_deref_of(e: &AstExpr, all: &BTreeSet<String>, ptr_bits: u16) -> bool {
    match &e.kind {
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg,
        } => is_char_derived_ptr(arg, all, ptr_bits, 0),
        AstExprKind::Index { base, index } => {
            !expr_mentions_any(index, all, 0) && is_char_derived_ptr(base, all, ptr_bits, 0)
        }
        _ => false,
    }
}

fn check_char_expr(
    e: &AstExpr,
    all: &BTreeSet<String>,
    fn_sigs: &BTreeMap<String, (AstType, Vec<AstType>, bool)>,
    ptr_bits: u16,
    d: usize,
) -> bool {
    if d > MAX_AST_DEPTH {
        return false;
    }
    if !expr_mentions_any(e, all, 0) {
        return true;
    }
    match &e.kind {
        AstExprKind::Cast { target, expr: inn } => {
            // `*(u8 *)p` or `(*p) as u8` is sign-agnostic.
            if matches!(
                target,
                AstType::Int {
                    bits: 8,
                    signed: false
                }
            ) && is_byte_deref_of(inn, all, ptr_bits)
            {
                return true;
            }
            // Explicit cast to a non-`i8` pointer (e.g. `(uint32_t *)(dst + k)`) is safe.
            if let AstType::Ptr { pointee, .. } = target
                && !matches!(
                    pointee.as_ref(),
                    AstType::Int {
                        bits: 8,
                        signed: true
                    }
                )
                && is_char_derived_ptr(inn, all, ptr_bits, 0)
            {
                return true;
            }
            false
        }
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            arg,
        } => is_char_derived_ptr(arg, all, ptr_bits, 0) || is_byte_deref_of(arg, all, ptr_bits),
        AstExprKind::Binary {
            op: AstBinaryOp::Eq | AstBinaryOp::Ne,
            lhs,
            rhs,
        } => {
            if is_byte_deref_of(lhs, all, ptr_bits)
                && matches!(lhs.ty, AstType::Int { bits: 8, .. })
                && matches!(rhs.kind, AstExprKind::IntLit(v) if v <= MAX_ASCII_BYTE)
            {
                return true;
            }
            if is_byte_deref_of(rhs, all, ptr_bits)
                && matches!(rhs.ty, AstType::Int { bits: 8, .. })
                && matches!(lhs.kind, AstExprKind::IntLit(v) if v <= MAX_ASCII_BYTE)
            {
                return true;
            }
            if is_char_derived_ptr(lhs, all, ptr_bits, 0)
                && (matches!(rhs.kind, AstExprKind::IntLit(0))
                    || is_char_derived_ptr(rhs, all, ptr_bits, 0))
            {
                return true;
            }
            check_char_expr(lhs, all, fn_sigs, ptr_bits, d + 1)
                && check_char_expr(rhs, all, fn_sigs, ptr_bits, d + 1)
        }
        AstExprKind::Call { callee, args, .. } => {
            if expr_mentions_any(callee, all, 0) {
                return false;
            }
            let sig = match &callee.kind {
                AstExprKind::Global { name, .. } => fn_sigs.get(name),
                _ => None,
            };
            args.iter().enumerate().all(|(i, a)| {
                if !expr_mentions_any(a, all, 0) {
                    return true;
                }
                if is_char_derived_ptr(a, all, ptr_bits, 0)
                    && let Some((_, ptys, _)) = sig
                    && let Some(pt) = ptys.get(i)
                {
                    return pt.is_void_ptr()
                        || matches!(pt, AstType::Named { name, .. } if name == "char *" || name == "const char *");
                }
                check_char_expr(a, all, fn_sigs, ptr_bits, d + 1)
            })
        }
        AstExprKind::Binary { lhs, rhs, .. } => {
            check_char_expr(lhs, all, fn_sigs, ptr_bits, d + 1)
                && check_char_expr(rhs, all, fn_sigs, ptr_bits, d + 1)
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            check_char_expr(cond, all, fn_sigs, ptr_bits, d + 1)
                && check_char_expr(then_expr, all, fn_sigs, ptr_bits, d + 1)
                && check_char_expr(else_expr, all, fn_sigs, ptr_bits, d + 1)
        }
        // Any bare `Var`, `Deref`, `Index`, `AddrOf`, `Raw`, etc. reaching here fails closed.
        _ => false,
    }
}

fn all_char_uses_sign_agnostic(
    stmts: &[AstStmt],
    all: &BTreeSet<String>,
    fn_sigs: &BTreeMap<String, (AstType, Vec<AstType>, bool)>,
    ptr_bits: u16,
    d: usize,
) -> bool {
    if d > MAX_AST_DEPTH {
        return false;
    }
    stmts.iter().all(|s| match &s.kind {
        AstStmtKind::VarDecl { var, init } => {
            let Some(rhs) = init else {
                return true;
            };
            if all.contains(&var.name) {
                char_src_kind(rhs, all, ptr_bits).is_some()
            } else {
                check_char_expr(rhs, all, fn_sigs, ptr_bits, 0)
            }
        }
        AstStmtKind::Assign { lhs, rhs } => {
            if let AstExprKind::Var(n) = &lhs.kind
                && all.contains(n)
            {
                return char_src_kind(rhs, all, ptr_bits).is_some();
            }
            let lhs_ok = !expr_mentions_any(lhs, all, 0) || is_byte_deref_of(lhs, all, ptr_bits);
            lhs_ok && check_char_expr(rhs, all, fn_sigs, ptr_bits, 0)
        }
        AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
            check_char_expr(e, all, fn_sigs, ptr_bits, 0)
        }
        AstStmtKind::If {
            cond,
            then_body,
            else_body,
        } => {
            (is_char_derived_ptr(cond, all, ptr_bits, 0)
                || check_char_expr(cond, all, fn_sigs, ptr_bits, 0))
                && all_char_uses_sign_agnostic(then_body, all, fn_sigs, ptr_bits, d + 1)
                && else_body
                    .as_deref()
                    .is_none_or(|eb| all_char_uses_sign_agnostic(eb, all, fn_sigs, ptr_bits, d + 1))
        }
        AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
            (is_char_derived_ptr(cond, all, ptr_bits, 0)
                || check_char_expr(cond, all, fn_sigs, ptr_bits, 0))
                && all_char_uses_sign_agnostic(body, all, fn_sigs, ptr_bits, d + 1)
        }
        AstStmtKind::For {
            init,
            cond,
            step,
            body,
        } => {
            init.as_deref().is_none_or(|i| {
                all_char_uses_sign_agnostic(core::slice::from_ref(i), all, fn_sigs, ptr_bits, d + 1)
            }) && cond
                .as_ref()
                .is_none_or(|c| check_char_expr(c, all, fn_sigs, ptr_bits, 0))
                && step.as_deref().is_none_or(|st| {
                    all_char_uses_sign_agnostic(
                        core::slice::from_ref(st),
                        all,
                        fn_sigs,
                        ptr_bits,
                        d + 1,
                    )
                })
                && all_char_uses_sign_agnostic(body, all, fn_sigs, ptr_bits, d + 1)
        }
        AstStmtKind::Switch {
            selector,
            arms,
            default,
        } => {
            check_char_expr(selector, all, fn_sigs, ptr_bits, 0)
                && arms
                    .iter()
                    .all(|a| all_char_uses_sign_agnostic(&a.body, all, fn_sigs, ptr_bits, d + 1))
                && default
                    .as_deref()
                    .is_none_or(|df| all_char_uses_sign_agnostic(df, all, fn_sigs, ptr_bits, d + 1))
        }
        AstStmtKind::Block(b) => all_char_uses_sign_agnostic(b, all, fn_sigs, ptr_bits, d + 1),
        _ => true,
    })
}

fn rewrite_char_stmts(
    stmts: &mut [AstStmt],
    mut_ptrs: &BTreeSet<String>,
    const_ptrs: &BTreeSet<String>,
    ptr_bits: u16,
) {
    let all: BTreeSet<String> = mut_ptrs.union(const_ptrs).cloned().collect();
    walk_stmts_mut(stmts, 0, &mut |s| {
        if let AstStmtKind::Assign { lhs, rhs } = &mut s.kind
            && is_byte_deref_of(lhs, &all, ptr_bits)
            && matches!(lhs.ty, AstType::Int { bits: 8, .. })
        {
            // `*dst = *(i8 *)q` -> `*dst = *(u8 *)q` (or `*q` when `q` is already `*u8`),
            // dropping `.cast::<i8>() as u8` on byte-buffer copies.
            if let AstExprKind::Unary {
                op: AstUnaryOp::Deref,
                arg,
            } = &rhs.kind
                && let AstExprKind::Cast {
                    target:
                        AstType::Ptr {
                            pointee: tp,
                            is_const: tc,
                        },
                    expr: inn,
                } = &arg.kind
                && matches!(
                    tp.as_ref(),
                    AstType::Int {
                        bits: 8,
                        signed: true
                    }
                )
            {
                let origin = rhs.origin_addr;
                let new_arg = if matches!(&inn.ty, AstType::Ptr { pointee: ip, .. } if matches!(ip.as_ref(), AstType::Int { bits: 8, signed: false }))
                {
                    inn.clone()
                } else {
                    let u8p = if *tc {
                        AstType::const_ptr(AstType::uint(8))
                    } else {
                        AstType::ptr(AstType::uint(8))
                    };
                    Box::new(AstExpr::new(
                        AstExprKind::Cast {
                            target: u8p.clone(),
                            expr: inn.clone(),
                        },
                        u8p,
                        arg.origin_addr,
                    ))
                };
                *rhs = AstExpr::new(
                    AstExprKind::Unary {
                        op: AstUnaryOp::Deref,
                        arg: new_arg,
                    },
                    AstType::uint(8),
                    origin,
                );
            }
            // Also rewrite any outer `Cast(*i8, ...)` inside `lhs` to `*u8` so `effective_ty(lhs)`
            // stays consistent with `lhs.ty = u8` (avoiding `*dst.add(1) = x as i8` `E0308`).
            let ptr_slot = match &mut lhs.kind {
                AstExprKind::Unary {
                    op: AstUnaryOp::Deref,
                    arg,
                } => Some(arg.as_mut()),
                AstExprKind::Index { base, .. } => Some(base.as_mut()),
                _ => None,
            };
            if let Some(ps) = ptr_slot
                && let AstExprKind::Cast { target, .. } = &mut ps.kind
                && let AstType::Ptr { pointee, is_const } = target
                && matches!(
                    pointee.as_ref(),
                    AstType::Int {
                        bits: 8,
                        signed: true
                    }
                )
            {
                let u8p = if *is_const {
                    AstType::const_ptr(AstType::uint(8))
                } else {
                    AstType::ptr(AstType::uint(8))
                };
                *target = u8p.clone();
                ps.ty = u8p;
            }
            lhs.ty = AstType::uint(8);
        }
    });
    walk_stmt_exprs_mut(stmts, 0, &mut |e, _| {
        rewrite_char_expr(e, mut_ptrs, const_ptrs, 0);
    });
}

fn rewrite_char_expr(
    e: &mut AstExpr,
    mut_ptrs: &BTreeSet<String>,
    const_ptrs: &BTreeSet<String>,
    d: usize,
) {
    if d > MAX_AST_DEPTH {
        return;
    }
    for_each_child_expr_mut(e, &mut |c| {
        rewrite_char_expr(c, mut_ptrs, const_ptrs, d + 1);
    });
    match &e.kind {
        AstExprKind::Var(n) if mut_ptrs.contains(n) => e.ty = AstType::c_mut_str(),
        AstExprKind::Var(n) if const_ptrs.contains(n) => e.ty = AstType::c_str(),
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg,
        } if matches!(&arg.ty, AstType::Named { name, .. } if name == "char *" || name == "const char *")
            && matches!(e.ty, AstType::Int { bits: 8, .. }) =>
        {
            e.ty = AstType::uint(8);
        }
        AstExprKind::Index { base, .. }
            if matches!(&base.ty, AstType::Named { name, .. } if name == "char *" || name == "const char *")
                && matches!(e.ty, AstType::Int { bits: 8, .. }) =>
        {
            e.ty = AstType::uint(8);
        }
        _ => {}
    }
}
