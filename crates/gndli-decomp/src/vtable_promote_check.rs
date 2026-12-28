// SPDX-License-Identifier: MIT OR Apache-2.0
//! Soundness filter for retyping non-struct-typed vtable cursor locals in
//! [`crate::vtable_promote`].

use gndli_core::{FastMap, FastSet, ProgramView, TypeDef, TypeId, TypeStore, new_fast_set};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmtKind, AstType, AstUnaryOp, MAX_AST_DEPTH,
    sanitize_c_ident,
};
use crate::display_ptr_opt::peel_non_narrow_casts;
use crate::display_refine::{for_each_child_expr, walk_stmts};
use crate::struct_promote_retype::match_var_byte_off_wide;
use crate::vtable_promote::{is_fn_ptr_type, struct_ptr_info};

const MAX_VT_ITERS: usize = 16;
const BITS_PER_BYTE: u16 = 8;
const BITS_PER_BYTE_U64: u64 = 8;

/// Access context for a candidate `*(T *)(cursor + off)` dereference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AccessMode {
    /// Value read (rvalue).
    Read,
    /// Direct assignment target (`Assign.lhs`).
    Write,
    /// Direct operand of `AddrOf` (`&*(T *)(cursor + off)`).
    AddrOf,
}

/// Type and target-width metadata describing one `Deref` site.
#[derive(Clone, Copy)]
pub(crate) struct DerefAccess<'a> {
    pub(crate) deref_ty: &'a AstType,
    pub(crate) addr_ty: &'a AstType,
    pub(crate) mode: AccessMode,
    pub(crate) ptr_bytes: u64,
}

/// Validated struct field selected for vtable/ops-struct promotion.
pub(crate) struct VtableField {
    pub(crate) name: String,
    pub(crate) ty: AstType,
}

struct RawStructField {
    name: String,
    ty_id: TypeId,
    size: u64,
}

/// Compute the exact byte size of a scalar/pointer dereference type using the target's
/// `ptr_bytes` (unlike [`AstType::bit_width`], which returns `64` for `Ptr`/`Array`/`Named` even
/// on 32-bit targets). Returns `None` for `Void`, `Array`, non-byte-aligned widths, and unsized
/// `Named` types.
pub(crate) fn ast_deref_byte_size(ty: &AstType, store: &TypeStore, ptr_bytes: u64) -> Option<u64> {
    match ty {
        AstType::Void | AstType::Array { .. } => None,
        AstType::Bool => Some(1),
        AstType::Int { bits, .. } | AstType::Float { bits } | AstType::Unknown { bits } => {
            (*bits > 0 && bits.is_multiple_of(BITS_PER_BYTE))
                .then_some(u64::from(*bits / BITS_PER_BYTE))
        }
        AstType::Ptr { .. } => Some(ptr_bytes),
        AstType::Named { .. } if ty.is_ptr() => Some(ptr_bytes),
        AstType::Named {
            type_id: Some(tid), ..
        } => match store.size_of(*tid) {
            Ok(Some(sz)) if sz > 0 => Some(sz),
            _ => None,
        },
        AstType::Named { type_id: None, .. } => None,
    }
}

fn find_unique_struct_field(tid: TypeId, off: u64, store: &TypeStore) -> Option<RawStructField> {
    let rtid = store.resolve_typedefs(tid).unwrap_or(tid);
    let TypeDef::Struct { fields, .. } = store.get(rtid)? else {
        return None;
    };
    if fields.iter().filter(|f| f.offset == off).count() != 1 {
        return None;
    }
    let f = fields.iter().find(|f| f.offset == off)?;
    let Ok(Some(size)) = store.size_of(f.ty) else {
        return None;
    };
    if size == 0 {
        return None;
    }
    let name = if f.name.is_empty() {
        format!("slot_{off:x}")
    } else {
        sanitize_c_ident(&f.name, "slot")
    };
    Some(RawStructField {
        name,
        ty_id: f.ty,
        size,
    })
}

fn addr_pointee_compatible(
    addr_ty: &AstType,
    mode: AccessMode,
    check: impl Fn(&AstType) -> bool,
) -> bool {
    let needs_mut = matches!(mode, AccessMode::Write | AccessMode::AddrOf);
    match addr_ty {
        AstType::Ptr { pointee, is_const } => {
            if needs_mut && *is_const {
                return false;
            }
            matches!(pointee.as_ref(), AstType::Void) || check(pointee.as_ref())
        }
        AstType::Named { name, .. } if name == "const char *" => {
            !needs_mut
                && (check(&AstType::uint(BITS_PER_BYTE)) || check(&AstType::sint(BITS_PER_BYTE)))
        }
        AstType::Named { name, .. } if name == "char *" => {
            check(&AstType::uint(BITS_PER_BYTE)) || check(&AstType::sint(BITS_PER_BYTE))
        }
        _ => true,
    }
}

fn ty_matches_fn_ptr(ty: &AstType, field_bytes: u64, store: &TypeStore, ptr_bytes: u64) -> bool {
    if field_bytes != ptr_bytes || ast_deref_byte_size(ty, store, ptr_bytes) != Some(field_bytes) {
        return false;
    }
    let ptr_bits = ptr_bytes.saturating_mul(BITS_PER_BYTE_U64);
    ty.is_ptr()
        || matches!(
            ty,
            AstType::Int {
                bits,
                signed: false
            } | AstType::Unknown { bits } if u64::from(*bits) == ptr_bits
        )
}

fn ty_matches_data_field(
    ty: &AstType,
    raw: &RawStructField,
    field_ast: &AstType,
    mode: AccessMode,
    store: &TypeStore,
    ptr_bytes: u64,
) -> bool {
    if ast_deref_byte_size(ty, store, ptr_bytes) != Some(raw.size) {
        return false;
    }
    let rftid = store.resolve_typedefs(raw.ty_id).unwrap_or(raw.ty_id);
    let field_bits = raw.size.saturating_mul(BITS_PER_BYTE_U64);
    match store.get(rftid) {
        Some(TypeDef::Bool) => matches!(ty, AstType::Bool),
        Some(TypeDef::Int {
            bits: fb,
            signed: fs,
        }) => {
            u64::from(*fb) == field_bits
                && match ty {
                    AstType::Int {
                        bits: db,
                        signed: ds,
                    } => u32::from(*db) == *fb && *ds == *fs,
                    AstType::Unknown { bits: db } => {
                        mode != AccessMode::AddrOf && !*fs && u32::from(*db) == *fb
                    }
                    _ => false,
                }
        }
        Some(TypeDef::Float { bits: fb }) => {
            u64::from(*fb) == field_bits
                && matches!(ty, AstType::Float { bits: db } if u32::from(*db) == *fb)
        }
        Some(TypeDef::Pointer { size, .. }) => u64::from(*size) == ptr_bytes && ty == field_ast,
        Some(TypeDef::Enum {
            repr_bits, signed, ..
        }) => {
            u64::from(*repr_bits) == field_bits
                && if mode == AccessMode::AddrOf {
                    ty == field_ast
                } else {
                    match ty {
                        AstType::Named {
                            type_id: Some(dt), ..
                        } => store.resolve_typedefs(*dt).unwrap_or(*dt) == rftid,
                        AstType::Int {
                            bits: db,
                            signed: ds,
                        } => u32::from(*db) == *repr_bits && *ds == *signed,
                        _ => false,
                    }
                }
        }
        _ => false,
    }
}

/// Look up a unique function-pointer field at `off` whose storage size matches `access` and the
/// target pointer width.
pub(crate) fn lookup_fn_ptr_field(
    tid: TypeId,
    off: u64,
    access: DerefAccess<'_>,
    store: &TypeStore,
) -> Option<VtableField> {
    let raw = find_unique_struct_field(tid, off, store)?;
    if !is_fn_ptr_type(raw.ty_id, store) {
        return None;
    }
    let ok = |t: &AstType| ty_matches_fn_ptr(t, raw.size, store, access.ptr_bytes);
    if !ok(access.deref_ty) || !addr_pointee_compatible(access.addr_ty, access.mode, ok) {
        return None;
    }
    Some(VtableField {
        name: raw.name,
        ty: crate::export_types::type_id_to_ast(store, raw.ty_id),
    })
}

/// Look up a unique non-function-pointer scalar/pointer/enum field at `off` whose byte width,
/// signedness, and type kind match `access`.
pub(crate) fn lookup_data_field(
    tid: TypeId,
    off: u64,
    access: DerefAccess<'_>,
    store: &TypeStore,
) -> Option<VtableField> {
    let raw = find_unique_struct_field(tid, off, store)?;
    if is_fn_ptr_type(raw.ty_id, store)
        || !crate::lower_fields::is_scalar_or_ptr_field(store, raw.ty_id)
    {
        return None;
    }
    let field_ast = crate::export_types::type_id_to_ast(store, raw.ty_id);
    let ok = |t: &AstType| {
        ty_matches_data_field(t, &raw, &field_ast, access.mode, store, access.ptr_bytes)
    };
    if !ok(access.deref_ty) || !addr_pointee_compatible(access.addr_ty, access.mode, ok) {
        return None;
    }
    Some(VtableField {
        name: raw.name,
        ty: field_ast,
    })
}

/// Drop non-struct-typed vtable cursor candidates that cannot safely be retyped to
/// `const struct S *`: inconsistent decls, params, address-taken, written through (including
/// dynamic/compound base expressions), assigned from an incompatible expression or non-`stride`
/// step, or used in any unpromoted `Deref`/`Index`/`Call` position.
pub(crate) fn filter_unsafe_vtable_retypes(
    func: &AstFunc,
    view: &ProgramView,
    ptr_structs: &mut FastMap<String, (TypeId, u64)>,
    layout_inferred: &FastSet<String>,
    ptr_bits: u16,
) {
    if ptr_structs.is_empty() {
        return;
    }
    let store = view.types();
    let cenv = crate::display_type_opt::collect_consistent_env(func);
    let already_struct = |name: &str, tid: TypeId| -> bool {
        cenv.get(name)
            .is_some_and(|t| struct_ptr_info(t, store).is_some_and(|(ct, _)| ct == tid))
    };
    if !crate::display_ptr_opt::ast_within_depth(&func.body) {
        ptr_structs.retain(|n, &mut (tid, _)| already_struct(n, tid));
        return;
    }
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let params: FastSet<String> = func.params.iter().map(|p| p.name.clone()).collect();
    ptr_structs.retain(|n, &mut (tid, _)| {
        if already_struct(n, tid) {
            return true;
        }
        !params.contains(n)
            && !addr_taken.contains(n)
            && cenv.get(n).is_some_and(|t| {
                struct_ptr_info(t, store).is_none()
                    && (t.is_ptr() || (t.is_int_or_bool() && t.bit_width() == ptr_bits))
            })
    });

    // 1. Reject any write through a candidate, walking the full base-pointer expression chain
    //    (catches `*(v + i) = 1`, `*(v - 8) = 1`, `((S *)(v + 8))->f = 1`, `((T *)(v + 8))[i] = 1`).
    let mut written = new_fast_set();
    walk_stmts(&func.body, 0, &mut |s| {
        if let AstStmtKind::Assign { lhs, .. } = &s.kind
            && !matches!(lhs.kind, AstExprKind::Var(_))
        {
            mark_lhs_written(lhs, ptr_structs, &mut written, 0);
        }
    });
    ptr_structs.retain(|n, &mut (tid, _)| already_struct(n, tid) || !written.contains(n));

    // 2. Greatest-fixpoint check of all defs/steps AND all read/use sites of non-struct-typed
    //    candidates (strict allowlist: promoted fn-ptr call callee, promoted scalar field deref,
    //    self `v + stride` step, copy to same-`tid` candidate, comparison, bool test, or explicit
    //    pointer-width integer cast).
    let mut converged = false;
    for _ in 0..MAX_VT_ITERS {
        let mut bad = new_fast_set();
        let rctx = VtRhsCtx {
            view,
            known: ptr_structs,
            ptr_bits,
        };
        walk_stmts(&func.body, 0, &mut |s| match &s.kind {
            AstStmtKind::VarDecl { var, init: Some(e) } => {
                if let Some(&(tid, stride)) = ptr_structs.get(&var.name)
                    && !already_struct(&var.name, tid)
                {
                    if !is_valid_vt_rhs(
                        &var.name,
                        tid,
                        stride,
                        e,
                        layout_inferred.contains(&var.name),
                        &rctx,
                    ) {
                        bad.insert(var.name.clone());
                        scan_uses(e, ptr_structs, store, ptr_bits, false, &mut bad, 0);
                    }
                } else {
                    scan_uses(e, ptr_structs, store, ptr_bits, false, &mut bad, 0);
                }
            }
            AstStmtKind::Assign { lhs, rhs } => {
                if let AstExprKind::Var(n) = &lhs.kind
                    && let Some(&(tid, stride)) = ptr_structs.get(n)
                    && !already_struct(n, tid)
                {
                    if !is_valid_vt_rhs(n, tid, stride, rhs, layout_inferred.contains(n), &rctx) {
                        bad.insert(n.clone());
                        scan_uses(rhs, ptr_structs, store, ptr_bits, false, &mut bad, 0);
                    }
                } else {
                    if !matches!(lhs.kind, AstExprKind::Var(_)) {
                        scan_uses(lhs, ptr_structs, store, ptr_bits, false, &mut bad, 0);
                    }
                    scan_uses(rhs, ptr_structs, store, ptr_bits, false, &mut bad, 0);
                }
            }
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                scan_uses(e, ptr_structs, store, ptr_bits, false, &mut bad, 0);
            }
            AstStmtKind::If { cond, .. }
            | AstStmtKind::While { cond, .. }
            | AstStmtKind::DoWhile { cond, .. } => {
                scan_uses(cond, ptr_structs, store, ptr_bits, true, &mut bad, 0);
            }
            AstStmtKind::For { cond: Some(c), .. } => {
                scan_uses(c, ptr_structs, store, ptr_bits, true, &mut bad, 0);
            }
            AstStmtKind::Switch { selector, .. } => {
                scan_uses(selector, ptr_structs, store, ptr_bits, false, &mut bad, 0);
            }
            _ => {}
        });
        let before = ptr_structs.len();
        ptr_structs.retain(|n, &mut (tid, _)| already_struct(n, tid) || !bad.contains(n));
        if ptr_structs.len() == before {
            converged = true;
            break;
        }
    }
    if !converged {
        ptr_structs.retain(|n, &mut (tid, _)| already_struct(n, tid));
    }
}

fn mark_all_cands(
    e: &AstExpr,
    known: &FastMap<String, (TypeId, u64)>,
    bad: &mut FastSet<String>,
    d: usize,
) {
    if d > MAX_AST_DEPTH {
        bad.extend(known.keys().cloned());
        return;
    }
    if let AstExprKind::Var(n) = &e.kind
        && known.contains_key(n)
    {
        bad.insert(n.clone());
        return;
    }
    for_each_child_expr(e, &mut |c| mark_all_cands(c, known, bad, d + 1));
}

fn mark_lhs_written(
    e: &AstExpr,
    known: &FastMap<String, (TypeId, u64)>,
    bad: &mut FastSet<String>,
    d: usize,
) {
    if d > MAX_AST_DEPTH {
        bad.extend(known.keys().cloned());
        return;
    }
    match &e.kind {
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg,
        } => mark_all_cands(arg, known, bad, d + 1),
        AstExprKind::Index { base, .. } | AstExprKind::Member { base, .. } => {
            mark_all_cands(base, known, bad, d + 1);
        }
        _ => mark_all_cands(e, known, bad, d + 1),
    }
}

fn is_untyped_raw_global_ty(ty: &AstType) -> bool {
    match ty {
        AstType::Ptr { pointee, .. } | AstType::Array { elem: pointee, .. } => {
            matches!(
                pointee.as_ref(),
                AstType::Void | AstType::Int { bits: 8, .. }
            )
        }
        AstType::Unknown { .. } => true,
        _ => false,
    }
}

fn is_valid_vt_global(
    pr: &AstExpr,
    addr: gndli_core::Address,
    tid: TypeId,
    view: &ProgramView,
    allow_untyped: bool,
) -> bool {
    let store = view.types();
    if let Some((gt, _)) = struct_ptr_info(&pr.ty, store) {
        return gt == tid;
    }
    let mut saw_typed_sym = false;
    for sym in view.symbols_at(addr) {
        if let Some(stid) = sym.ty {
            saw_typed_sym = true;
            let ast_ty = crate::export_types::type_id_to_ast(store, stid);
            if struct_ptr_info(&ast_ty, store).is_some_and(|(gt, _)| gt == tid) {
                return true;
            }
        }
    }
    !saw_typed_sym && allow_untyped && is_untyped_raw_global_ty(&pr.ty)
}

struct VtRhsCtx<'a> {
    view: &'a ProgramView,
    known: &'a FastMap<String, (TypeId, u64)>,
    ptr_bits: u16,
}

fn is_valid_vt_rhs(
    name: &str,
    tid: TypeId,
    stride: u64,
    rhs: &AstExpr,
    allow_untyped_global: bool,
    ctx: &VtRhsCtx<'_>,
) -> bool {
    let store = ctx.view.types();
    let pr = peel_non_narrow_casts(rhs, ctx.ptr_bits, ctx.ptr_bits);
    if match_var_byte_off_wide(pr, ctx.ptr_bits)
        .is_some_and(|(cn, step)| cn == name && (step == 0 || step == stride))
    {
        return true;
    }
    match &pr.kind {
        AstExprKind::IntLit(0) => true,
        AstExprKind::Global { addr, .. } => {
            is_valid_vt_global(pr, *addr, tid, ctx.view, allow_untyped_global)
        }
        AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            arg,
        } => {
            struct_ptr_info(&pr.ty, store).is_some_and(|(at, _)| at == tid)
                || matches!(
                    &arg.ty,
                    AstType::Named { type_id: Some(t), .. }
                        if store.resolve_typedefs(*t).unwrap_or(*t) == tid
                )
        }
        AstExprKind::Var(other) => ctx.known.get(other).is_some_and(|&(ot, _)| ot == tid),
        AstExprKind::Member { .. } => {
            struct_ptr_info(&pr.ty, store).is_some_and(|(mt, _)| mt == tid)
        }
        _ => false,
    }
}

fn scan_uses(
    e: &AstExpr,
    known: &FastMap<String, (TypeId, u64)>,
    store: &TypeStore,
    ptr_bits: u16,
    allow_bare: bool,
    bad: &mut FastSet<String>,
    d: usize,
) {
    if d > MAX_AST_DEPTH {
        bad.extend(known.keys().cloned());
        return;
    }
    let ptr_bytes = u64::from(ptr_bits / BITS_PER_BYTE);
    match &e.kind {
        AstExprKind::Call { callee, args, .. } => {
            for a in args {
                scan_uses(a, known, store, ptr_bits, false, bad, d + 1);
            }
            let inner = peel_non_narrow_casts(callee, ptr_bits, ptr_bits);
            if let AstExprKind::Unary {
                op: AstUnaryOp::Deref,
                arg,
            } = &inner.kind
                && let Some((cn, off)) = match_var_byte_off_wide(arg, ptr_bits)
                && let Some(&(tid, _)) = known.get(cn)
                && lookup_fn_ptr_field(
                    tid,
                    off,
                    DerefAccess {
                        deref_ty: &inner.ty,
                        addr_ty: &arg.ty,
                        mode: AccessMode::Read,
                        ptr_bytes,
                    },
                    store,
                )
                .is_some()
            {
                return;
            }
            scan_uses(callee, known, store, ptr_bits, false, bad, d + 1);
        }
        AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            arg,
        } => {
            // Non-struct-typed candidates are retyped to `const struct S *`, so taking the address
            // of a dereferenced field is never promoted and must disqualify the candidate.
            let mut cur = arg.as_ref();
            let mut steps = 0usize;
            while steps < MAX_AST_DEPTH {
                match &cur.kind {
                    AstExprKind::Cast { expr: inn, .. } => cur = inn,
                    AstExprKind::Member {
                        base,
                        is_arrow: false,
                        ..
                    } => cur = base,
                    _ => break,
                }
                steps += 1;
            }
            if steps >= MAX_AST_DEPTH {
                bad.extend(known.keys().cloned());
            } else if let AstExprKind::Unary {
                op: AstUnaryOp::Deref,
                arg: inner_arg,
            } = &cur.kind
            {
                mark_all_cands(inner_arg, known, bad, d + 1);
            } else {
                scan_uses(cur, known, store, ptr_bits, false, bad, d + 1);
            }
        }
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg,
        } => {
            if let Some((cn, off)) = match_var_byte_off_wide(arg, ptr_bits)
                && let Some(&(tid, _)) = known.get(cn)
                && lookup_data_field(
                    tid,
                    off,
                    DerefAccess {
                        deref_ty: &e.ty,
                        addr_ty: &arg.ty,
                        mode: AccessMode::Read,
                        ptr_bytes,
                    },
                    store,
                )
                .is_some()
            {
                return;
            }
            mark_all_cands(arg, known, bad, d + 1);
        }
        AstExprKind::Index { base, index } => {
            mark_all_cands(base, known, bad, d + 1);
            scan_uses(index, known, store, ptr_bits, false, bad, d + 1);
        }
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
            scan_uses(lhs, known, store, ptr_bits, true, bad, d + 1);
            scan_uses(rhs, known, store, ptr_bits, true, bad, d + 1);
        }
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            arg,
        } => scan_uses(arg, known, store, ptr_bits, true, bad, d + 1),
        AstExprKind::Binary {
            op: AstBinaryOp::LogAnd | AstBinaryOp::LogOr,
            lhs,
            rhs,
        } => {
            scan_uses(lhs, known, store, ptr_bits, true, bad, d + 1);
            scan_uses(rhs, known, store, ptr_bits, true, bad, d + 1);
        }
        AstExprKind::Cast { target, expr: inn } => {
            let ok_int =
                !target.is_ptr() && target.is_int_or_bool() && target.bit_width() >= ptr_bits;
            let ok_bare = allow_bare && (target.is_ptr() || target.is_int_or_bool());
            scan_uses(inn, known, store, ptr_bits, ok_bare || ok_int, bad, d + 1);
        }
        AstExprKind::Var(n) if known.contains_key(n) => {
            if !allow_bare {
                bad.insert(n.clone());
            }
        }
        _ => for_each_child_expr(e, &mut |c| {
            scan_uses(c, known, store, ptr_bits, false, bad, d + 1);
        }),
    }
}
