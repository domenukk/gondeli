// SPDX-License-Identifier: MIT OR Apache-2.0
//! Redundant zero-init array-store removal, inductive pointer-alignment mask folding
//! (display-only; both `print_c` `_Alignas(16)` and readable `print_rs` `#[repr(align(16))]`
//! align `stack_frame: [u8; N]`), and `mod 8` negative-offset
//! guard pruning (note: [`prune_mod8_neg_offset_guards`] also runs on primary `out.ast` via
//! [`crate::ast_polish::polish_ast`]).

use std::collections::BTreeSet;

use gndli_core::{ArchId, FastMap, FastSet, new_fast_map, new_fast_set};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp,
    MAX_AST_DEPTH,
};
use crate::display_ptr_opt::{ast_within_depth, peel_non_narrow_casts};
use crate::display_refine::{for_each_child_expr_mut, peel_casts, walk_stmt_exprs_mut, walk_stmts};
use crate::display_spill_promote::match_sf_const_off;
use crate::display_type_opt::collect_consistent_env;

/// Return the conservative entry-SP / `stack_frame` alignment (in bytes) guaranteed by the target
/// ABI (e.g. `4` on IA-32 where `call` pushes a 4-byte return address, `8` on 64-bit/AAPCS/RV).
fn abi_stack_align_bytes(arch: ArchId) -> Option<u64> {
    match arch {
        ArchId::X86_64
        | ArchId::Aarch64
        | ArchId::Riscv64
        | ArchId::Riscv32
        | ArchId::Arm
        | ArchId::Thumb
        | ArchId::Mips64 => Some(8),
        ArchId::X86 | ArchId::Mips32 => Some(4),
        ArchId::Custom(_) => None,
    }
}

/// Maximum fixpoint iterations for inductive alignment propagation.
const MAX_ALIGN_ITERS: usize = 16;

/// Maximum lookback for `t = (p + c) & ~mask; ...; p = t;` alignment chains.
const MAX_ALIGN_LOOKBACK: usize = 3;

/// Maximum small offset accepted when folding `(p + c) & ~(A - 1)`.
const MAX_ALIGN_ADDEND: u128 = 4096;

struct ArrayStore {
    name: String,
    off: u64,
    width: u64,
}

/// Drop redundant `= 0` stores into a zero-initialized hoisted local byte array (`uint8_t a[N] = {0}`)
/// before `a` (or any alias of `a`) is ever read, passed to a call, or written with a non-zero value.
pub(crate) fn drop_redundant_zero_init_array_stores(func: &mut AstFunc, ptr_bytes: u64) {
    if !ast_within_depth(&func.body) || (ptr_bytes != 4 && ptr_bytes != 8) {
        return;
    }
    let cenv = collect_consistent_env(func);
    let decl_counts = crate::strip_goto_const::collect_decl_counts(func);
    let mut untouched: FastMap<String, u64> = new_fast_map();
    for l in &func.locals {
        if l.name == "stack_frame"
            || !cenv.contains_key(&l.name)
            || decl_counts.get(&l.name).copied().unwrap_or(0) != 1
        {
            continue;
        }
        if let AstType::Array { elem, len } = &l.ty
            && matches!(elem.as_ref(), AstType::Int { bits: 8, .. })
            && *len > 0
        {
            untouched.insert(l.name.clone(), *len);
        }
    }
    if untouched.is_empty() {
        return;
    }
    let ptr_bits = (ptr_bytes * 8) as u16;
    let mut aliases: FastMap<String, String> = new_fast_map();
    let mut drop_idx: FastSet<usize> = new_fast_set();
    for (i, s) in func.body.iter().enumerate() {
        if untouched.is_empty() {
            break;
        }
        // Stop immediately on any label/goto (conservative, zero aliasing risk).
        if crate::strip_goto_const::has_any_label(core::slice::from_ref(s))
            || crate::strip_goto_const::has_any_goto(core::slice::from_ref(s))
        {
            break;
        }
        // Track uniquely-declared `T *p = arr;` alias without invalidating `arr` yet.
        if let AstStmtKind::VarDecl { var, init: Some(e) } = &s.kind
            && cenv.get(&var.name) == Some(&var.ty)
            && decl_counts.get(&var.name).copied().unwrap_or(0) == 1
            && var.ty.is_ptr()
            && let AstExprKind::Var(an) = &peel_non_narrow_casts(e, ptr_bits, ptr_bits).kind
            && untouched.contains_key(an)
        {
            aliases.insert(var.name.clone(), an.clone());
            continue;
        }
        // Match `*(T *)arr = 0`, `*(T *)&arr[k] = 0`, `*(T *)(arr + k) = 0`, `*(T *)alias = 0`.
        if let AstStmtKind::Assign { lhs, rhs } = &s.kind
            && matches!(peel_casts(rhs).kind, AstExprKind::IntLit(0))
            && let Some(ArrayStore {
                name: arr_name,
                off,
                width: w,
            }) = match_array_const_store(lhs, &untouched, &aliases, &cenv, ptr_bits)
            && let Some(&alen) = untouched.get(&arr_name)
            && off.checked_add(w).is_some_and(|end| end <= alen)
        {
            drop_idx.insert(i);
            continue;
        }
        // Otherwise invalidate any array (or alias) referenced or redeclared by `s`.
        let mut used = BTreeSet::new();
        crate::ast_cleanup::collect_used_vars_stmts(core::slice::from_ref(s), &mut used, 0);
        if let AstStmtKind::VarDecl { var, .. } = &s.kind {
            used.insert(var.name.clone());
        }
        for u in &used {
            untouched.remove(u);
            if let Some(an) = aliases.get(u).cloned() {
                untouched.remove(&an);
            }
        }
        aliases.retain(|k, v| !used.contains(k) && untouched.contains_key(v));
    }
    if drop_idx.is_empty() {
        return;
    }
    let mut idx = 0usize;
    func.body.retain(|_| {
        let keep = !drop_idx.contains(&idx);
        idx += 1;
        keep
    });
}

fn match_array_const_store(
    lhs: &AstExpr,
    arrays: &FastMap<String, u64>,
    aliases: &FastMap<String, String>,
    cenv: &FastMap<String, AstType>,
    ptr_bits: u16,
) -> Option<ArrayStore> {
    let resolve = |n: &str| -> Option<String> {
        if arrays.contains_key(n) {
            Some(n.to_string())
        } else {
            aliases.get(n).cloned()
        }
    };
    let is_byte_var = |n: &str| {
        cenv.get(n)
            .is_some_and(crate::print_c_fmt::is_byte_ptr_or_array)
    };
    let nonneg_u64 = |e: &AstExpr| -> Option<u64> {
        if !crate::display_struct_stores::is_nonneg_int_mask_within(e, 64) {
            return None;
        }
        let AstExprKind::IntLit(k) = e.kind else {
            return None;
        };
        (k <= u128::from(u64::MAX)).then_some(k as u64)
    };
    let w = if lhs.ty.is_int_or_bool() && !lhs.ty.is_ptr() {
        let b = lhs.ty.bit_width();
        if matches!(b, 8 | 16 | 32 | 64 | 128) {
            u64::from(b / 8)
        } else {
            return None;
        }
    } else {
        return None;
    };
    match &lhs.kind {
        AstExprKind::Index { base, index } => {
            let AstExprKind::Var(n) = &base.kind else {
                return None;
            };
            if !is_byte_var(n) {
                return None;
            }
            let off = nonneg_u64(index)?;
            Some(ArrayStore {
                name: resolve(n)?,
                off,
                width: w,
            })
        }
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg,
        } => {
            let p = peel_non_narrow_casts(arg, ptr_bits, ptr_bits);
            match &p.kind {
                AstExprKind::Var(n) => Some(ArrayStore {
                    name: resolve(n)?,
                    off: 0,
                    width: w,
                }),
                AstExprKind::Unary {
                    op: AstUnaryOp::AddrOf,
                    arg: inner,
                } => {
                    let AstExprKind::Index { base, index } = &inner.kind else {
                        return None;
                    };
                    let AstExprKind::Var(n) = &base.kind else {
                        return None;
                    };
                    if !is_byte_var(n) {
                        return None;
                    }
                    let off = nonneg_u64(index)?;
                    Some(ArrayStore {
                        name: resolve(n)?,
                        off,
                        width: w,
                    })
                }
                AstExprKind::Binary {
                    op: AstBinaryOp::Add,
                    lhs: bl,
                    rhs: br,
                } => {
                    let AstExprKind::Var(n) = &peel_non_narrow_casts(bl, ptr_bits, ptr_bits).kind
                    else {
                        return None;
                    };
                    let off = nonneg_u64(br)?;
                    Some(ArrayStore {
                        name: resolve(n)?,
                        off,
                        width: w,
                    })
                }
                _ => None,
            }
        }
        _ => None,
    }
}

struct AlignMaskMatch<'a> {
    base: &'a str,
    addend: u128,
    align: u64,
}

fn match_align_mask_expr(e: &AstExpr, ptr_bits: u16, max_align: u64) -> Option<AlignMaskMatch<'_>> {
    let AstExprKind::Binary {
        op: AstBinaryOp::BitAnd,
        lhs,
        rhs,
    } = &peel_non_narrow_casts(e, ptr_bits, ptr_bits).kind
    else {
        return None;
    };
    let (ve, m) = match (&lhs.kind, &rhs.kind) {
        (_, AstExprKind::IntLit(m)) => (lhs.as_ref(), *m),
        (AstExprKind::IntLit(m), _) => (rhs.as_ref(), *m),
        _ => return None,
    };
    let full = gndli_ir::bit_mask(ptr_bits.clamp(32, 64));
    let inv = (!m) & full;
    if inv == 0 || inv >= u128::from(max_align) || (inv & (inv + 1)) != 0 {
        return None;
    }
    let align = (inv + 1) as u64;
    let AstExprKind::Binary {
        op: AstBinaryOp::Add,
        lhs: al,
        rhs: ar,
    } = &peel_non_narrow_casts(ve, ptr_bits, ptr_bits).kind
    else {
        return None;
    };
    let AstExprKind::Var(base) = &peel_non_narrow_casts(al, ptr_bits, ptr_bits).kind else {
        return None;
    };
    let AstExprKind::IntLit(addend) = ar.kind else {
        return None;
    };
    if !crate::display_struct_stores::is_nonneg_int_mask_within(ar, ptr_bits)
        || addend > MAX_ALIGN_ADDEND
    {
        return None;
    }
    Some(AlignMaskMatch {
        base: base.as_str(),
        addend,
        align,
    })
}

/// Fold `((uintptr_t)p + c) & ~(A - 1)` -> `p + (c & ~(A - 1))` when `p` is inductively proven
/// `A`-byte aligned (`A` dividing the target ABI's entry-SP alignment, seeded from
/// `stack_frame + K` with `K % A == 0`). Callers must ensure the emitted `stack_frame` is
/// aligned to at least `align` (e.g. `print_c` emits `_Alignas(16)` on `stack_frame`).
pub(crate) fn fold_aligned_ptr_masks(func: &mut AstFunc, ptr_bytes: u64, arch: ArchId) {
    if !ast_within_depth(&func.body) || (ptr_bytes != 4 && ptr_bytes != 8) {
        return;
    }
    let Some(align) = abi_stack_align_bytes(arch) else {
        return;
    };
    if !func.locals.iter().any(|v| v.name == "stack_frame") {
        return;
    }
    let ptr_bits = (ptr_bytes * 8) as u16;
    let cenv = collect_consistent_env(func);
    if !matches!(
        cenv.get("stack_frame"),
        Some(AstType::Array { elem, .. })
            if matches!(elem.as_ref(), AstType::Int { bits: 8, signed: false })
    ) || crate::strip_goto_const::collect_decl_counts(func)
        .get("stack_frame")
        .copied()
        != Some(1)
    {
        return;
    }
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let params: FastSet<String> = func.params.iter().map(|p| p.name.clone()).collect();

    let mut aligned: FastSet<String> = cenv
        .iter()
        .filter(|(n, ty)| {
            !params.contains(*n)
                && !addr_taken.contains(*n)
                && n.as_str() != "stack_frame"
                && (ty.is_ptr() || (ty.is_int_or_bool() && ty.bit_width() == ptr_bits))
        })
        .map(|(n, _)| n.clone())
        .collect();
    if aligned.is_empty() {
        return;
    }

    let is_aligned_rhs = |rhs: &AstExpr, set: &FastSet<String>, prev: &[AstStmt]| -> bool {
        if let Some(off) = match_sf_const_off(rhs, ptr_bits) {
            return off.is_multiple_of(align);
        }
        if let Some(am) = match_align_mask_expr(rhs, ptr_bits, align)
            && am.align >= align
            && am.align.is_multiple_of(align)
        {
            return true;
        }
        let p = peel_non_narrow_casts(rhs, ptr_bits, ptr_bits);
        if matches!(p.kind, AstExprKind::IntLit(0)) {
            return true;
        }
        if let AstExprKind::Var(vn) = &p.kind {
            if set.contains(vn) {
                return true;
            }
            if addr_taken.contains(vn) {
                return false;
            }
            // Check immediate straight-line `vn = (q + c) & ~(A - 1)` within last 3 stmts.
            for ps in prev.iter().rev().take(MAX_ALIGN_LOOKBACK) {
                match &ps.kind {
                    AstStmtKind::Label(_) => break,
                    AstStmtKind::Assign { lhs, rhs: pr } if matches!(&lhs.kind, AstExprKind::Var(ln) if ln == vn) =>
                    {
                        return match_align_mask_expr(pr, ptr_bits, align)
                            .is_some_and(|am| am.align >= align && am.align.is_multiple_of(align));
                    }
                    AstStmtKind::VarDecl {
                        var,
                        init: Some(pr),
                    } if &var.name == vn => {
                        return match_align_mask_expr(pr, ptr_bits, align)
                            .is_some_and(|am| am.align >= align && am.align.is_multiple_of(align));
                    }
                    AstStmtKind::VarDecl { var, init: None } if &var.name == vn => return false,
                    AstStmtKind::Assign { .. } | AstStmtKind::VarDecl { .. } => {}
                    _ => break,
                }
            }
            return false;
        }
        if let AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs,
            rhs: r,
        } = &p.kind
            && let AstExprKind::Var(vn) = &peel_non_narrow_casts(lhs, ptr_bits, ptr_bits).kind
            && set.contains(vn)
            && let AstExprKind::IntLit(k) = r.kind
            && k % u128::from(align) == 0
        {
            return true;
        }
        false
    };

    type AlignPred<'a> = &'a dyn Fn(&AstExpr, &FastSet<String>, &[AstStmt]) -> bool;
    struct AlignCheckCtx<'a> {
        set: &'a FastSet<String>,
        ptr_bits: u16,
        align: u64,
        is_ok: AlignPred<'a>,
    }
    fn check_defs(
        stmts: &[AstStmt],
        ctx: &AlignCheckCtx<'_>,
        bad: &mut FastSet<String>,
        seeded: &mut FastSet<String>,
        d: usize,
    ) {
        let (set, ptr_bits, align, is_ok) = (ctx.set, ctx.ptr_bits, ctx.align, ctx.is_ok);
        if d > MAX_AST_DEPTH {
            bad.extend(set.iter().cloned());
            return;
        }
        for (i, s) in stmts.iter().enumerate() {
            match &s.kind {
                AstStmtKind::VarDecl { var, init: None } if set.contains(&var.name) => {
                    // Inline `VarDecl { init: None }` for pointers is not zero-initialized by
                    // `print_c`, so treat it conservatively as unaligned.
                    if var.ty.is_ptr() {
                        bad.insert(var.name.clone());
                    }
                }
                AstStmtKind::VarDecl { var, init: Some(e) } if set.contains(&var.name) => {
                    if !is_ok(e, set, &stmts[..i]) {
                        bad.insert(var.name.clone());
                    } else if match_sf_const_off(e, ptr_bits)
                        .is_some_and(|o| o.is_multiple_of(align))
                    {
                        seeded.insert(var.name.clone());
                    }
                }
                AstStmtKind::Assign { lhs, rhs } => {
                    if let AstExprKind::Var(n) = &lhs.kind
                        && set.contains(n)
                    {
                        if !is_ok(rhs, set, &stmts[..i]) {
                            bad.insert(n.clone());
                        } else if match_sf_const_off(rhs, ptr_bits)
                            .is_some_and(|o| o.is_multiple_of(align))
                        {
                            seeded.insert(n.clone());
                        }
                    }
                }
                AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    check_defs(then_body, ctx, bad, seeded, d + 1);
                    if let Some(eb) = else_body {
                        check_defs(eb, ctx, bad, seeded, d + 1);
                    }
                }
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::Block(body) => {
                    check_defs(body, ctx, bad, seeded, d + 1);
                }
                AstStmtKind::For {
                    init, step, body, ..
                } => {
                    if let Some(it) = init {
                        check_defs(core::slice::from_ref(it), ctx, bad, seeded, d + 1);
                    }
                    if let Some(st) = step {
                        check_defs(core::slice::from_ref(st), ctx, bad, seeded, d + 1);
                    }
                    check_defs(body, ctx, bad, seeded, d + 1);
                }
                AstStmtKind::Switch { arms, default, .. } => {
                    for a in arms {
                        check_defs(&a.body, ctx, bad, seeded, d + 1);
                    }
                    if let Some(df) = default {
                        check_defs(df, ctx, bad, seeded, d + 1);
                    }
                }
                _ => {}
            }
        }
    }

    let mut converged = false;
    let mut seeded = new_fast_set();
    for _ in 0..MAX_ALIGN_ITERS {
        let mut bad = new_fast_set();
        seeded.clear();
        let actx = AlignCheckCtx {
            set: &aligned,
            ptr_bits,
            align,
            is_ok: &is_aligned_rhs,
        };
        check_defs(&func.body, &actx, &mut bad, &mut seeded, 0);
        let before = aligned.len();
        aligned.retain(|n| !bad.contains(n));
        if aligned.len() == before {
            converged = true;
            break;
        }
    }
    if !converged || seeded.is_empty() {
        return;
    }
    // Keep only variables seeded from an aligned `stack_frame` base (so we never rewrite
    // arbitrary zero-only integers).
    let proven: FastSet<String> = aligned.into_iter().filter(|n| seeded.contains(n)).collect();
    if proven.is_empty() {
        return;
    }

    fn rw(
        e: &mut AstExpr,
        proven: &FastSet<String>,
        cenv: &FastMap<String, AstType>,
        ptr_bits: u16,
        max_align: u64,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        if let Some(am) = match_align_mask_expr(e, ptr_bits, max_align)
            && proven.contains(am.base)
            && let Some(bty) = cenv.get(am.base)
        {
            let step = am.addend & !(u128::from(am.align) - 1);
            let origin = e.origin_addr;
            let orig_ty = e.ty.clone();
            let base_e = AstExpr::var(am.base.to_string(), bty.clone(), origin);
            let add_ty = if bty.is_ptr() {
                bty.clone()
            } else {
                AstType::uint(ptr_bits)
            };
            let add_e = if step == 0 {
                base_e
            } else {
                AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::Add,
                        lhs: Box::new(base_e),
                        rhs: Box::new(AstExpr::int_lit(step, ptr_bits, false, origin)),
                    },
                    add_ty.clone(),
                    origin,
                )
            };
            let ptr_ok = !orig_ty.is_ptr() || crate::print_c_cast::expr_yields_c_ptr(&add_e);
            *e = if ptr_ok && (orig_ty == add_ty || (orig_ty.is_ptr() && bty == &orig_ty)) {
                add_e
            } else {
                AstExpr::new(
                    AstExprKind::Cast {
                        target: orig_ty.clone(),
                        expr: Box::new(add_e),
                    },
                    orig_ty,
                    origin,
                )
            };
            return;
        }
        for_each_child_expr_mut(e, &mut |c| rw(c, proven, cenv, ptr_bits, max_align, d + 1));
    }
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, is_lhs| {
        if !is_lhs {
            rw(e, &proven, &cenv, ptr_bits, align, 0);
        }
    });
    // Strip redundant `(uint64_t)`/`(T *)` wrappers around `p + step` when assigned straight back
    // to a proven-aligned pointer variable of the same `cenv`-verified type.
    crate::display_refine::walk_stmts_mut(&mut func.body, 0, &mut |s| {
        let (name, rhs) = match &mut s.kind {
            AstStmtKind::Assign { lhs, rhs } => match &lhs.kind {
                AstExprKind::Var(n) if proven.contains(n) => (n.as_str(), rhs),
                _ => return,
            },
            AstStmtKind::VarDecl { var, init: Some(e) } if proven.contains(&var.name) => {
                (var.name.as_str(), e)
            }
            _ => return,
        };
        let Some(want_ty) = cenv.get(name).filter(|t| t.is_ptr()) else {
            return;
        };
        let p = peel_non_narrow_casts(rhs, ptr_bits, ptr_bits);
        if &p.ty == want_ty && crate::print_c_cast::expr_yields_c_ptr(p) && !core::ptr::eq(p, rhs) {
            *rhs = p.clone();
        }
    });
}

/// Prune dead signed-zero-crossing branches on 32-bit integer locals inductively congruent to
/// `0 (mod 8)` (e.g. AAPCS64 `va_list.__gr_offs` starting at `-56` and advancing by `+8`/`+16`):
/// because `2^32 ≡ 0 (mod 8)`, any `x ≡ 0 (mod 8)` with `(int32_t)x < 0` lies in `[i32::MIN, -8]`,
/// so `x + 8` cannot overflow `i32` and satisfies `(int32_t)(x + 8) <= 0` unconditionally; and if
/// `x + 8 != 0`, then `x <= -16` and `(int32_t)(x + 16) <= 0` unconditionally.
pub(crate) fn prune_mod8_neg_offset_guards(func: &mut AstFunc) -> bool {
    const STRIDE: i32 = 8;
    const MAX_STEP: u128 = 64;
    if !ast_within_depth(&func.body) {
        return false;
    }
    let cenv = collect_consistent_env(func);
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let params: FastSet<String> = func.params.iter().map(|p| p.name.clone()).collect();
    let mut mod8: FastSet<String> = cenv
        .iter()
        .filter(|(n, ty)| {
            !params.contains(*n)
                && !addr_taken.contains(*n)
                && matches!(ty, AstType::Int { bits: 32 | 64, .. })
        })
        .map(|(n, _)| n.clone())
        .collect();
    if mod8.is_empty() {
        return false;
    }
    let is_mod8_rhs = |e: &AstExpr, set: &FastSet<String>| -> bool {
        let p = match &e.kind {
            AstExprKind::Cast {
                target: AstType::Int { bits: 32 | 64, .. },
                expr: inn,
            } => inn.as_ref(),
            _ => e,
        };
        match &p.kind {
            AstExprKind::IntLit(v) => (*v & 7) == 0,
            AstExprKind::Var(n) => set.contains(n),
            AstExprKind::Binary {
                op: AstBinaryOp::Add | AstBinaryOp::Sub,
                lhs,
                rhs,
            } => {
                matches!(&lhs.kind, AstExprKind::Var(n) if set.contains(n))
                    && matches!(rhs.kind, AstExprKind::IntLit(k) if (k & 7) == 0)
            }
            AstExprKind::Binary {
                op: AstBinaryOp::BitAnd,
                lhs,
                rhs,
            } => {
                matches!(rhs.kind, AstExprKind::IntLit(m) if (m & 7) == 0)
                    || matches!(lhs.kind, AstExprKind::IntLit(m) if (m & 7) == 0)
            }
            _ => false,
        }
    };
    let mut converged = false;
    for _ in 0..MAX_ALIGN_ITERS {
        let mut bad = new_fast_set();
        walk_stmts(&func.body, 0, &mut |s| {
            let (n, rhs) = match &s.kind {
                AstStmtKind::VarDecl { var, init: Some(e) } => (var.name.as_str(), e),
                AstStmtKind::Assign { lhs, rhs } => match &lhs.kind {
                    AstExprKind::Var(n) => (n.as_str(), rhs),
                    _ => return,
                },
                _ => return,
            };
            if mod8.contains(n) && !is_mod8_rhs(rhs, &mod8) {
                bad.insert(n.to_string());
            }
        });
        let before = mod8.len();
        mod8.retain(|n| !bad.contains(n));
        if mod8.len() == before {
            converged = true;
            break;
        }
    }
    if !converged || mod8.is_empty() {
        return false;
    }

    #[derive(Clone, Default)]
    struct State {
        /// Proven `(v as i32) <= hi` with `hi <= 0`.
        upper: FastMap<String, i32>,
        /// Proven `v == base + delta` (`delta > 0`, both in `mod8`, `base` unmodified since def).
        rel: FastMap<String, (String, i32)>,
    }
    impl State {
        fn tighten(&mut self, name: &str, hi: i32) {
            if hi > 0 {
                return;
            }
            let cur = self.upper.get(name).copied().unwrap_or(1);
            if hi < cur {
                self.upper.insert(name.to_string(), hi);
            }
            if let Some((base, delta)) = self.rel.get(name).cloned()
                && let Some(bhi) = hi.checked_sub(delta)
            {
                let bcur = self.upper.get(&base).copied().unwrap_or(1);
                if bhi < bcur {
                    self.upper.insert(base, bhi);
                }
            }
        }
        fn kill(&mut self, name: &str) {
            self.upper.remove(name);
            self.rel.remove(name);
            self.rel.retain(|_, (b, _)| b != name);
        }
    }
    fn as_i32_var<'a>(
        e: &'a AstExpr,
        mod8: &FastSet<String>,
        cenv: &FastMap<String, AstType>,
    ) -> Option<&'a str> {
        match &e.kind {
            AstExprKind::Cast {
                target:
                    AstType::Int {
                        bits: 32,
                        signed: true,
                    },
                expr: inn,
            } => match &inn.kind {
                AstExprKind::Var(n) if mod8.contains(n) => Some(n.as_str()),
                _ => None,
            },
            AstExprKind::Var(n) if mod8.contains(n) && cenv.get(n) == Some(&AstType::sint(32)) => {
                Some(n.as_str())
            }
            _ => None,
        }
    }
    fn has_label(stmts: &[AstStmt]) -> bool {
        crate::strip_goto_const::has_any_label(stmts)
    }
    fn rec(
        stmts: &mut Vec<AstStmt>,
        mod8: &FastSet<String>,
        cenv: &FastMap<String, AstType>,
        st: &mut State,
        changed: &mut bool,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            *st = State::default();
            return;
        }
        let mut out = Vec::with_capacity(stmts.len());
        let mut deferred_labels: Vec<AstStmt> = Vec::new();
        for mut s in stmts.drain(..) {
            match &mut s.kind {
                AstStmtKind::Label(_) => {
                    *st = State::default();
                    out.push(s);
                }
                AstStmtKind::Assign { lhs, rhs } => {
                    if let AstExprKind::Var(n) = &lhs.kind {
                        let upd = if mod8.contains(n) {
                            match &rhs.kind {
                                AstExprKind::Var(y) if mod8.contains(y) => {
                                    st.upper.get(y).copied().map(|hy| (hy, None))
                                }
                                AstExprKind::Binary {
                                    op: AstBinaryOp::Add,
                                    lhs: bl,
                                    rhs: br,
                                } => {
                                    if let (AstExprKind::Var(y), AstExprKind::IntLit(k)) =
                                        (&bl.kind, &br.kind)
                                        && mod8.contains(y)
                                        && *k <= MAX_STEP
                                        && let Some(&hy) = st.upper.get(y)
                                        && let Some(nh) = hy.checked_add(*k as i32)
                                        && nh <= 0
                                    {
                                        let rel = (y != n).then(|| (y.clone(), *k as i32));
                                        Some((nh, rel))
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            }
                        } else {
                            None
                        };
                        st.kill(n);
                        if let Some((nh, rel)) = upd {
                            st.upper.insert(n.clone(), nh);
                            if let Some(r) = rel {
                                st.rel.insert(n.clone(), r);
                            }
                        }
                    }
                    out.push(s);
                }
                AstStmtKind::VarDecl { var, init } => {
                    let upd = init.as_ref().and_then(|rhs| {
                        if !mod8.contains(&var.name) {
                            return None;
                        }
                        if let AstExprKind::Binary {
                            op: AstBinaryOp::Add,
                            lhs: bl,
                            rhs: br,
                        } = &rhs.kind
                            && let (AstExprKind::Var(y), AstExprKind::IntLit(k)) =
                                (&bl.kind, &br.kind)
                            && mod8.contains(y)
                            && *k <= MAX_STEP
                            && let Some(&hy) = st.upper.get(y)
                            && let Some(nh) = hy.checked_add(*k as i32)
                            && nh <= 0
                        {
                            Some((nh, (y != &var.name).then(|| (y.clone(), *k as i32))))
                        } else {
                            None
                        }
                    });
                    st.kill(&var.name);
                    if let Some((nh, rel)) = upd {
                        st.upper.insert(var.name.clone(), nh);
                        if let Some(r) = rel {
                            st.rel.insert(var.name.clone(), r);
                        }
                    }
                    out.push(s);
                }
                AstStmtKind::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let is_signed_zero = |r: &AstExpr| {
                        matches!(r.kind, AstExprKind::IntLit(0))
                            && matches!(
                                r.ty,
                                AstType::Int {
                                    bits: 8 | 16 | 32 | 64,
                                    signed: true,
                                }
                            )
                    };
                    let known_bool = match &cond.kind {
                        AstExprKind::Binary {
                            op:
                                op @ (AstBinaryOp::Le
                                | AstBinaryOp::Gt
                                | AstBinaryOp::Lt
                                | AstBinaryOp::Ge),
                            lhs,
                            rhs,
                        } if is_signed_zero(rhs) => as_i32_var(lhs, mod8, cenv)
                            .and_then(|n| st.upper.get(n).copied())
                            .and_then(|hi| match op {
                                AstBinaryOp::Le if hi <= 0 => Some(true),
                                AstBinaryOp::Gt if hi <= 0 => Some(false),
                                AstBinaryOp::Lt if hi < 0 => Some(true),
                                AstBinaryOp::Ge if hi < 0 => Some(false),
                                _ => None,
                            }),
                        _ => None,
                    };
                    if let Some(taken) = known_bool {
                        let dead = if taken {
                            else_body.as_deref().unwrap_or(&[])
                        } else {
                            then_body.as_slice()
                        };
                        if !has_label(dead) {
                            let mut kept = if taken {
                                core::mem::take(then_body)
                            } else {
                                else_body.take().unwrap_or_default()
                            };
                            rec(&mut kept, mod8, cenv, st, changed, d + 1);
                            if crate::strip_goto_const::has_top_vardecl(&kept) {
                                out.push(AstStmt::new(AstStmtKind::Block(kept), s.origin_addr));
                            } else {
                                out.extend(kept);
                            }
                            *changed = true;
                            continue;
                        }
                        // If the dead branch starts with label-free statements before its first
                        // label and the kept branch terminates, emit `kept` then the dead suffix
                        // starting at its first label (preserving every jump target!).
                        let kept_terms = if taken {
                            then_body.last().is_some_and(AstStmt::terminates)
                        } else {
                            else_body
                                .as_deref()
                                .is_some_and(|eb| eb.last().is_some_and(AstStmt::terminates))
                        };
                        if kept_terms
                            && let Some(lp) = dead
                                .iter()
                                .position(|x| matches!(x.kind, AstStmtKind::Label(_)))
                            && !has_label(&dead[..lp])
                            && !crate::strip_goto_const::declares_var_used_in(
                                &dead[..lp],
                                &dead[lp..],
                            )
                            && !crate::strip_goto_const::has_top_vardecl(&dead[lp..])
                        {
                            let mut kept = if taken {
                                core::mem::take(then_body)
                            } else {
                                else_body.take().unwrap_or_default()
                            };
                            let mut dead_vec = if taken {
                                else_body.take().unwrap_or_default()
                            } else {
                                core::mem::take(then_body)
                            };
                            let mut tail = dead_vec.split_off(lp);
                            rec(&mut kept, mod8, cenv, st, changed, d + 1);
                            let mut tail_st = State::default();
                            rec(&mut tail, mod8, cenv, &mut tail_st, changed, d + 1);
                            if crate::strip_goto_const::has_top_vardecl(&kept) {
                                out.push(AstStmt::new(AstStmtKind::Block(kept), s.origin_addr));
                            } else {
                                out.extend(kept);
                            }
                            out.extend(tail);
                            *st = tail_st;
                            *changed = true;
                            continue;
                        }
                        // Also handle `if (false) { P; L: S }` (no `else`) where `P` is label-free
                        // and `S` terminates: drop `P` and defer `L: S` until after the enclosing
                        // block's terminating statement (or keep inside `if (false)` if none).
                        if !taken
                            && else_body.is_none()
                            && then_body.last().is_some_and(AstStmt::terminates)
                            && let Some(lp) = then_body
                                .iter()
                                .position(|x| matches!(x.kind, AstStmtKind::Label(_)))
                            && !has_label(&then_body[..lp])
                            && !crate::strip_goto_const::declares_var_used_in(
                                &then_body[..lp],
                                &then_body[lp..],
                            )
                            && !crate::strip_goto_const::has_top_vardecl(&then_body[lp..])
                        {
                            let mut tail = then_body.split_off(lp);
                            let mut tail_st = State::default();
                            rec(&mut tail, mod8, cenv, &mut tail_st, changed, d + 1);
                            deferred_labels.extend(tail);
                            *changed = true;
                            continue;
                        }
                    }
                    let mut tst = st.clone();
                    let mut est = st.clone();
                    match &cond.kind {
                        AstExprKind::Binary {
                            op: AstBinaryOp::BitAnd,
                            lhs,
                            rhs,
                        } if matches!(rhs.kind, AstExprKind::IntLit(1)) => {
                            if let AstExprKind::Binary {
                                op: AstBinaryOp::Shr,
                                lhs: sl,
                                rhs: sr,
                            } = &peel_non_narrow_casts(lhs, 32, 32).kind
                                && matches!(sr.kind, AstExprKind::IntLit(31))
                                && let AstExprKind::Var(n) = &peel_non_narrow_casts(sl, 32, 32).kind
                                && mod8.contains(n)
                                && matches!(cenv.get(n), Some(AstType::Int { bits: 32, .. }))
                            {
                                tst.tighten(n, -STRIDE);
                            }
                        }
                        AstExprKind::Binary {
                            op: AstBinaryOp::Lt,
                            lhs,
                            rhs,
                        } if is_signed_zero(rhs) => {
                            if let Some(n) = as_i32_var(lhs, mod8, cenv) {
                                tst.tighten(n, -STRIDE);
                            }
                        }
                        AstExprKind::Binary {
                            op: AstBinaryOp::Le,
                            lhs,
                            rhs,
                        } if is_signed_zero(rhs) => {
                            if let Some(n) = as_i32_var(lhs, mod8, cenv) {
                                tst.tighten(n, 0);
                            }
                        }
                        AstExprKind::Var(n)
                            if mod8.contains(n)
                                && matches!(cenv.get(n), Some(AstType::Int { bits: 32, .. })) =>
                        {
                            if st.upper.get(n).is_some_and(|&h| h <= 0) {
                                tst.tighten(n, -STRIDE);
                            }
                        }
                        AstExprKind::Unary {
                            op: AstUnaryOp::LogNot,
                            arg,
                        } => {
                            if let AstExprKind::Var(n) = &arg.kind
                                && mod8.contains(n)
                                && matches!(cenv.get(n), Some(AstType::Int { bits: 32, .. }))
                                && st.upper.get(n).is_some_and(|&h| h <= 0)
                            {
                                est.tighten(n, -STRIDE);
                            }
                        }
                        _ => {}
                    }
                    rec(then_body, mod8, cenv, &mut tst, changed, d + 1);
                    if let Some(eb) = else_body {
                        rec(eb, mod8, cenv, &mut est, changed, d + 1);
                    }
                    let tt = then_body.last().is_some_and(AstStmt::terminates);
                    let et = else_body
                        .as_deref()
                        .is_some_and(|eb| eb.last().is_some_and(AstStmt::terminates));
                    *st = match (tt, et) {
                        (true, false) => est,
                        (false, true) => tst,
                        _ => State::default(),
                    };
                    out.push(s);
                }
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::For { body, .. } => {
                    let mut ist = State::default();
                    rec(body, mod8, cenv, &mut ist, changed, d + 1);
                    *st = State::default();
                    out.push(s);
                }
                AstStmtKind::Switch { arms, default, .. } => {
                    for a in arms {
                        let mut ast = State::default();
                        rec(&mut a.body, mod8, cenv, &mut ast, changed, d + 1);
                    }
                    if let Some(df) = default {
                        let mut dst = State::default();
                        rec(df, mod8, cenv, &mut dst, changed, d + 1);
                    }
                    *st = State::default();
                    out.push(s);
                }
                AstStmtKind::Block(b) => {
                    rec(b, mod8, cenv, st, changed, d + 1);
                    out.push(s);
                }
                _ => out.push(s),
            }
        }
        if !deferred_labels.is_empty() {
            if out.last().is_some_and(AstStmt::terminates) {
                out.extend(deferred_labels);
            } else {
                let addr = deferred_labels.first().and_then(|x| x.origin_addr);
                out.push(AstStmt::new(
                    AstStmtKind::If {
                        cond: AstExpr::bool_lit(false, addr),
                        then_body: deferred_labels,
                        else_body: None,
                    },
                    addr,
                ));
            }
        }
        *stmts = out;
    }
    let mut st = State::default();
    let mut changed = false;
    rec(&mut func.body, &mod8, &cenv, &mut st, &mut changed, 0);
    changed
}
