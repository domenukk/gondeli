// SPDX-License-Identifier: MIT OR Apache-2.0
//! Display-only `stack_frame` spill-slot promotion, redundant zero-init array-store removal,
//! and inductive pointer-alignment mask folding.
//!
//! Runs strictly on the display AST clone (leaving `out.ast` untouched for compilable TU export).
//! Every pass fails closed on `!ast_within_depth`, shadowed declarations, or any potential alias
//! or escape.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{FastMap, FastSet, new_fast_map, new_fast_set};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp, AstVar,
    MAX_AST_DEPTH,
};
use crate::display_ptr_opt::{ast_within_depth, count_non_lhs_reads, peel_non_narrow_casts};
use crate::display_refine::{for_each_child_expr, for_each_child_expr_mut, walk_stmts};
use crate::display_type_opt::collect_consistent_env;

/// Maximum scalar/pointer spill-slot byte width promoted to a local variable.
const MAX_SPILL_BYTES: u64 = 8;

fn scalar_or_ptr_bytes(ty: &AstType, ptr_bytes: u64) -> Option<u64> {
    if ty.is_ptr() {
        Some(ptr_bytes)
    } else if ty.is_int_or_bool() || matches!(ty, AstType::Float { .. }) {
        let b = ty.bit_width();
        let w = u64::from(b).div_ceil(8);
        matches!(w, 1 | 2 | 4 | 8).then_some(w)
    } else {
        None
    }
}

pub(crate) fn match_sf_const_off(e: &AstExpr, ptr_bits: u16) -> Option<u64> {
    let p = peel_non_narrow_casts(e, ptr_bits, ptr_bits);
    if matches!(&p.kind, AstExprKind::Var(n) if n == "stack_frame") {
        return Some(0);
    }
    let AstExprKind::Binary {
        op: AstBinaryOp::Add,
        lhs,
        rhs,
    } = &p.kind
    else {
        return None;
    };
    if matches!(&peel_non_narrow_casts(lhs, ptr_bits, ptr_bits).kind, AstExprKind::Var(n) if n == "stack_frame")
        && let AstExprKind::IntLit(k) = rhs.kind
        && let Ok(off) = u64::try_from(k)
    {
        Some(off)
    } else {
        None
    }
}

fn match_sf_deref_off(e: &AstExpr, ptr_off: &FastMap<String, u64>, ptr_bits: u16) -> Option<u64> {
    let AstExprKind::Unary {
        op: AstUnaryOp::Deref,
        arg,
    } = &e.kind
    else {
        return None;
    };
    let inner = peel_non_narrow_casts(arg, ptr_bits, ptr_bits);
    if let AstExprKind::Var(pn) = &inner.kind
        && let Some(&off) = ptr_off.get(pn)
    {
        return Some(off);
    }
    match_sf_const_off(arg, ptr_bits)
}

#[derive(Default)]
struct SlotInfo {
    width: Option<u64>,
    bad_width: bool,
    ptr_ty: Option<AstType>,
    ptr_conflict: bool,
    saw_non_ptr_val: bool,
    flt_ty: Option<AstType>,
    saw_non_flt: bool,
    writes: usize,
    reads: usize,
}

impl SlotInfo {
    fn note_width(&mut self, w: u64) {
        if w == 0 || w > MAX_SPILL_BYTES {
            self.bad_width = true;
            return;
        }
        match self.width {
            None => self.width = Some(w),
            Some(prev) if prev != w => self.bad_width = true,
            Some(_) => {}
        }
    }

    fn note_ptr_hint(&mut self, ty: &AstType) {
        if self.ptr_conflict || !ty.is_ptr() {
            return;
        }
        match &self.ptr_ty {
            None => self.ptr_ty = Some(ty.clone()),
            Some(prev) if prev != ty => self.ptr_conflict = true,
            Some(_) => {}
        }
    }

    fn note_deref_ty(&mut self, ty: &AstType) {
        if matches!(ty, AstType::Float { .. }) {
            match &self.flt_ty {
                None => self.flt_ty = Some(ty.clone()),
                Some(prev) if prev != ty => self.saw_non_flt = true,
                Some(_) => {}
            }
        } else {
            self.saw_non_flt = true;
        }
    }

    fn choose_type(&self, ptr_bytes: u64) -> Option<AstType> {
        let w = self.width?;
        if self.bad_width {
            return None;
        }
        if !self.saw_non_flt
            && let Some(ft) = &self.flt_ty
        {
            return Some(ft.clone());
        }
        if w == ptr_bytes
            && !self.ptr_conflict
            && !self.saw_non_ptr_val
            && let Some(pt) = &self.ptr_ty
        {
            return Some(pt.clone());
        }
        Some(AstType::uint((w * 8) as u16))
    }
}

struct PromoteScan {
    slots: BTreeMap<u64, SlotInfo>,
    escaped: bool,
}

fn infer_rhs_ptr_ty(
    rhs: &AstExpr,
    cenv: &FastMap<String, AstType>,
    ptr_bits: u16,
) -> Option<AstType> {
    let p = peel_non_narrow_casts(rhs, ptr_bits, ptr_bits);
    if matches!(p.kind, AstExprKind::IntLit(0)) {
        return None;
    }
    let ty = match &p.kind {
        AstExprKind::Var(n) => cenv.get(n)?,
        _ => &p.ty,
    };
    if ty.is_ptr() {
        Some(ty.clone())
    } else if let AstType::Array { elem, .. } = ty {
        Some(AstType::ptr(elem.as_ref().clone()))
    } else {
        None
    }
}

fn scan_sf_expr(
    e: &AstExpr,
    ptr_off: &FastMap<String, u64>,
    ptr_bytes: u64,
    ptr_bits: u16,
    outer_ptr_cast: Option<&AstType>,
    scan: &mut PromoteScan,
    d: usize,
) {
    if d > MAX_AST_DEPTH || scan.escaped {
        scan.escaped = true;
        return;
    }
    // `&(*p)` or `&(*(T *)(stack_frame + off))` takes the slot's address -> fail closed.
    if let AstExprKind::Unary {
        op: AstUnaryOp::AddrOf,
        arg,
    } = &e.kind
        && match_sf_deref_off(arg, ptr_off, ptr_bits).is_some()
    {
        scan.escaped = true;
        return;
    }
    if let AstExprKind::Cast { target, expr: inn } = &e.kind
        && target.is_ptr()
    {
        scan_sf_expr(inn, ptr_off, ptr_bytes, ptr_bits, Some(target), scan, d + 1);
        return;
    }
    if let Some(off) = match_sf_deref_off(e, ptr_off, ptr_bits) {
        let Some(w) = scalar_or_ptr_bytes(&e.ty, ptr_bytes) else {
            scan.escaped = true;
            return;
        };
        let info = scan.slots.entry(off).or_default();
        info.note_width(w);
        info.note_deref_ty(&e.ty);
        info.reads += 1;
        if e.ty.is_ptr() {
            info.note_ptr_hint(&e.ty);
        } else if let Some(pt) = outer_ptr_cast {
            info.note_ptr_hint(pt);
        } else {
            info.saw_non_ptr_val = true;
        }
        return;
    }
    if let AstExprKind::Var(n) = &e.kind
        && (n == "stack_frame" || ptr_off.contains_key(n))
    {
        scan.escaped = true;
        return;
    }
    for_each_child_expr(e, &mut |c| {
        scan_sf_expr(c, ptr_off, ptr_bytes, ptr_bits, None, scan, d + 1);
    });
}

pub(crate) fn collect_all_var_names(func: &AstFunc) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for v in func.params.iter().chain(func.locals.iter()) {
        names.insert(v.name.clone());
    }
    walk_stmts(&func.body, 0, &mut |s| {
        if let AstStmtKind::VarDecl { var, .. } = &s.kind {
            names.insert(var.name.clone());
        }
    });
    names
}

fn fresh_local_name(used: &mut BTreeSet<String>, prefix: &str, counter: &mut usize) -> String {
    loop {
        *counter += 1;
        let cand = format!("{prefix}_{}", *counter);
        if used.insert(cand.clone()) {
            return cand;
        }
    }
}

/// Promote fixed-offset, non-overlapping, non-escaping `stack_frame` scalar/pointer spill slots
/// (both direct `*(T *)(stack_frame + off)` and single-def `p = (T *)(stack_frame + off)` aliases)
/// into typed local variables, then forward unmodified straight-line spill-reload copies.
pub(crate) fn promote_stack_frame_spills(func: &mut AstFunc, ptr_bytes: u64) {
    if !ast_within_depth(&func.body) || (ptr_bytes != 4 && ptr_bytes != 8) {
        return;
    }
    let Some(sf_len) = func.locals.iter().find_map(|v| {
        if v.name == "stack_frame"
            && let AstType::Array { elem, len } = &v.ty
            && matches!(elem.as_ref(), AstType::Int { bits: 8, .. })
        {
            Some(*len)
        } else {
            None
        }
    }) else {
        return;
    };
    let cenv = collect_consistent_env(func);
    if !cenv.contains_key("stack_frame") {
        return;
    }
    let ptr_bits = (ptr_bytes * 8) as u16;
    let stats = crate::display_slots::collect_var_stats(func);
    // Do not promote outgoing stack-argument stores that sit at/above `sp_base` (incoming args)
    // when they have reads with zero writes, and reject shadowed `stack_frame` aliases.
    let mut ptr_off: FastMap<String, u64> = new_fast_map();
    let mut alias_decls: FastMap<String, usize> = new_fast_map();
    walk_stmts(&func.body, 0, &mut |s| {
        if let AstStmtKind::VarDecl { var, init } = &s.kind {
            *alias_decls.entry(var.name.clone()).or_insert(0) += 1;
            if let Some(e) = init
                && cenv.contains_key(&var.name)
                && stats
                    .get(&var.name)
                    .is_some_and(|st| !st.is_param && !st.addr_taken && st.defs == 1)
                && let Some(off) = match_sf_const_off(e, ptr_bits)
            {
                ptr_off.insert(var.name.clone(), off);
            }
        }
    });
    ptr_off.retain(|k, _| alias_decls.get(k).copied().unwrap_or(0) == 1);

    let mut scan = PromoteScan {
        slots: BTreeMap::new(),
        escaped: false,
    };
    walk_stmts(&func.body, 0, &mut |s| {
        if scan.escaped {
            return;
        }
        match &s.kind {
            AstStmtKind::VarDecl { var, init: Some(e) } => {
                if ptr_off.contains_key(&var.name) {
                    return;
                }
                let hint = var.ty.is_ptr().then_some(&var.ty);
                scan_sf_expr(e, &ptr_off, ptr_bytes, ptr_bits, hint, &mut scan, 0);
            }
            AstStmtKind::Assign { lhs, rhs } => {
                if let Some(off) = match_sf_deref_off(lhs, &ptr_off, ptr_bits) {
                    let Some(w) = scalar_or_ptr_bytes(&lhs.ty, ptr_bytes) else {
                        scan.escaped = true;
                        return;
                    };
                    let info = scan.slots.entry(off).or_default();
                    info.note_width(w);
                    info.note_deref_ty(&lhs.ty);
                    info.writes += 1;
                    if let Some(pt) = infer_rhs_ptr_ty(rhs, &cenv, ptr_bits) {
                        info.note_ptr_hint(&pt);
                    } else if !matches!(
                        peel_non_narrow_casts(rhs, ptr_bits, ptr_bits).kind,
                        AstExprKind::IntLit(0)
                    ) {
                        info.saw_non_ptr_val = true;
                    }
                    scan_sf_expr(rhs, &ptr_off, ptr_bytes, ptr_bits, None, &mut scan, 0);
                } else {
                    let hint = lhs.ty.is_ptr().then_some(&lhs.ty);
                    scan_sf_expr(lhs, &ptr_off, ptr_bytes, ptr_bits, None, &mut scan, 0);
                    scan_sf_expr(rhs, &ptr_off, ptr_bytes, ptr_bits, hint, &mut scan, 0);
                }
            }
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                scan_sf_expr(e, &ptr_off, ptr_bytes, ptr_bits, None, &mut scan, 0);
            }
            AstStmtKind::If { cond, .. }
            | AstStmtKind::While { cond, .. }
            | AstStmtKind::DoWhile { cond, .. } => {
                scan_sf_expr(cond, &ptr_off, ptr_bytes, ptr_bits, None, &mut scan, 0);
            }
            AstStmtKind::For { cond: Some(c), .. } => {
                scan_sf_expr(c, &ptr_off, ptr_bytes, ptr_bits, None, &mut scan, 0);
            }
            AstStmtKind::Switch { selector, .. } => {
                scan_sf_expr(selector, &ptr_off, ptr_bytes, ptr_bits, None, &mut scan, 0);
            }
            _ => {}
        }
    });
    if scan.escaped || scan.slots.is_empty() {
        return;
    }

    // Check pairwise non-overlap and in-bounds within `stack_frame[0..sf_len)`.
    let mut prev_end = 0u64;
    let mut chosen_tys: BTreeMap<u64, AstType> = BTreeMap::new();
    for (&off, info) in &scan.slots {
        let Some(w) = info.width else {
            return;
        };
        let Some(end) = off.checked_add(w) else {
            return;
        };
        if info.bad_width || off < prev_end || end > sf_len {
            return;
        }
        // Only promote slots that are actually written (skip read-only incoming stack args).
        if info.writes == 0 {
            prev_end = end;
            continue;
        }
        let Some(ty) = info.choose_type(ptr_bytes) else {
            return;
        };
        chosen_tys.insert(off, ty);
        prev_end = end;
    }
    if chosen_tys.is_empty() {
        return;
    }

    let mut used_names = collect_all_var_names(func);
    let mut counter = 0usize;
    let mut slot_vars: BTreeMap<u64, (String, AstType)> = BTreeMap::new();
    let mut promoted_names: FastSet<String> = new_fast_set();
    for (off, ty) in chosen_tys {
        let name = fresh_local_name(&mut used_names, "spill", &mut counter);
        promoted_names.insert(name.clone());
        func.locals.push(AstVar {
            name: name.clone(),
            ty: ty.clone(),
            type_id: None,
            stack_offset: None,
        });
        slot_vars.insert(off, (name, ty));
    }

    // Remove promoted alias `VarDecl`s and rewrite every promoted slot store/load.
    let dead_aliases: FastSet<String> = ptr_off
        .iter()
        .filter(|(_, off)| slot_vars.contains_key(off))
        .map(|(n, _)| n.clone())
        .collect();
    rewrite_spill_stmts(
        &mut func.body,
        &ptr_off,
        &dead_aliases,
        &slot_vars,
        ptr_bits,
        0,
    );

    // Forward unmodified straight-line `spill = x; ... spill` copies (even across calls, since
    // `spill` and non-addr-taken `x` cannot be clobbered by callees!), splitting reused slots
    // such as `spill = klen; ...; spill = ipad;` or `spill = argv; ...; spill = len;`.
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let fresh_cenv = collect_consistent_env(func);
    forward_spill_copies(
        &mut func.body,
        &promoted_names,
        &addr_taken,
        &fresh_cenv,
        ptr_bits,
        0,
    );
    drop_unread_spill_writes(func, &promoted_names);
}

fn coerce_to_ty(expr: AstExpr, target: &AstType, ptr_bits: u16) -> AstExpr {
    let origin = expr.origin_addr;
    if &expr.ty == target {
        return expr;
    }
    if target.is_ptr() {
        let p = peel_non_narrow_casts(&expr, ptr_bits, ptr_bits);
        if &p.ty == target || matches!(p.kind, AstExprKind::IntLit(0)) {
            return p.clone();
        }
        if let AstType::Array { elem, .. } = &p.ty
            && matches!(target, AstType::Ptr { pointee, .. } if pointee == elem)
        {
            return p.clone();
        }
        return AstExpr::new(
            AstExprKind::Cast {
                target: target.clone(),
                expr: Box::new(p.clone()),
            },
            target.clone(),
            origin,
        );
    }
    // Preserve explicit cast whenever `expr.ty != *target` (including same-width signedness
    // changes such as `int64_t` -> `uint64_t`, which govern shift/widening semantics).
    AstExpr::new(
        AstExprKind::Cast {
            target: target.clone(),
            expr: Box::new(expr),
        },
        target.clone(),
        origin,
    )
}

fn rewrite_spill_expr(
    e: &mut AstExpr,
    ptr_off: &FastMap<String, u64>,
    slot_vars: &BTreeMap<u64, (String, AstType)>,
    ptr_bits: u16,
    d: usize,
) {
    if d > MAX_AST_DEPTH {
        return;
    }
    if let Some(off) = match_sf_deref_off(e, ptr_off, ptr_bits)
        && let Some((name, sty)) = slot_vars.get(&off)
    {
        let origin = e.origin_addr;
        let orig_ty = e.ty.clone();
        let ve = AstExpr::var(name.clone(), sty.clone(), origin);
        *e = if &orig_ty == sty {
            ve
        } else {
            AstExpr::new(
                AstExprKind::Cast {
                    target: orig_ty.clone(),
                    expr: Box::new(ve),
                },
                orig_ty,
                origin,
            )
        };
        return;
    }
    for_each_child_expr_mut(e, &mut |c| {
        rewrite_spill_expr(c, ptr_off, slot_vars, ptr_bits, d + 1);
    });
    // Collapse `(T *)(uintN_t)spill` -> `spill` only for promoted `slot_vars` whose type is `T *`.
    if let AstExprKind::Cast { target, expr: inn } = &e.kind
        && target.is_ptr()
    {
        let p = peel_non_narrow_casts(inn, ptr_bits, ptr_bits);
        if let AstExprKind::Var(vn) = &p.kind
            && slot_vars.values().any(|(sn, st)| sn == vn && st == target)
        {
            *e = p.clone();
        }
    }
}

fn rewrite_spill_stmts(
    stmts: &mut Vec<AstStmt>,
    ptr_off: &FastMap<String, u64>,
    dead_aliases: &FastSet<String>,
    slot_vars: &BTreeMap<u64, (String, AstType)>,
    ptr_bits: u16,
    d: usize,
) {
    if d > MAX_AST_DEPTH {
        return;
    }
    stmts.retain(|s| {
        !matches!(&s.kind, AstStmtKind::VarDecl { var, .. } if dead_aliases.contains(&var.name))
    });
    for s in stmts.iter_mut() {
        match &mut s.kind {
            AstStmtKind::Assign { lhs, rhs } => {
                rewrite_spill_expr(rhs, ptr_off, slot_vars, ptr_bits, 0);
                if let Some(off) = match_sf_deref_off(lhs, ptr_off, ptr_bits)
                    && let Some((name, sty)) = slot_vars.get(&off)
                {
                    let origin = lhs.origin_addr;
                    *lhs = AstExpr::var(name.clone(), sty.clone(), origin);
                    let r = core::mem::replace(rhs, AstExpr::int_lit(0, 32, false, origin));
                    *rhs = coerce_to_ty(r, sty, ptr_bits);
                } else {
                    rewrite_spill_expr(lhs, ptr_off, slot_vars, ptr_bits, 0);
                    if lhs.ty.is_ptr() {
                        let p = peel_non_narrow_casts(rhs, ptr_bits, ptr_bits);
                        if let AstExprKind::Var(vn) = &p.kind
                            && slot_vars.values().any(|(sn, st)| sn == vn && *st == lhs.ty)
                            && !core::ptr::eq(p, rhs)
                        {
                            *rhs = p.clone();
                        }
                    }
                }
            }
            AstStmtKind::VarDecl { var, init: Some(e) } => {
                rewrite_spill_expr(e, ptr_off, slot_vars, ptr_bits, 0);
                if var.ty.is_ptr() {
                    let p = peel_non_narrow_casts(e, ptr_bits, ptr_bits);
                    if let AstExprKind::Var(vn) = &p.kind
                        && slot_vars.values().any(|(sn, st)| sn == vn && *st == var.ty)
                        && !core::ptr::eq(p, e)
                    {
                        *e = p.clone();
                    }
                }
            }
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                rewrite_spill_expr(e, ptr_off, slot_vars, ptr_bits, 0);
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                rewrite_spill_expr(cond, ptr_off, slot_vars, ptr_bits, 0);
                rewrite_spill_stmts(then_body, ptr_off, dead_aliases, slot_vars, ptr_bits, d + 1);
                if let Some(eb) = else_body {
                    rewrite_spill_stmts(eb, ptr_off, dead_aliases, slot_vars, ptr_bits, d + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                rewrite_spill_expr(cond, ptr_off, slot_vars, ptr_bits, 0);
                rewrite_spill_stmts(body, ptr_off, dead_aliases, slot_vars, ptr_bits, d + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init.take() {
                    let mut v = vec![*i];
                    rewrite_spill_stmts(&mut v, ptr_off, dead_aliases, slot_vars, ptr_bits, d + 1);
                    *init = v.pop().map(Box::new);
                }
                if let Some(c) = cond {
                    rewrite_spill_expr(c, ptr_off, slot_vars, ptr_bits, 0);
                }
                if let Some(st) = step.take() {
                    let mut v = vec![*st];
                    rewrite_spill_stmts(&mut v, ptr_off, dead_aliases, slot_vars, ptr_bits, d + 1);
                    *step = v.pop().map(Box::new);
                }
                rewrite_spill_stmts(body, ptr_off, dead_aliases, slot_vars, ptr_bits, d + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                rewrite_spill_expr(selector, ptr_off, slot_vars, ptr_bits, 0);
                for a in arms {
                    rewrite_spill_stmts(
                        &mut a.body,
                        ptr_off,
                        dead_aliases,
                        slot_vars,
                        ptr_bits,
                        d + 1,
                    );
                }
                if let Some(df) = default {
                    rewrite_spill_stmts(df, ptr_off, dead_aliases, slot_vars, ptr_bits, d + 1);
                }
            }
            AstStmtKind::Block(b) => {
                rewrite_spill_stmts(b, ptr_off, dead_aliases, slot_vars, ptr_bits, d + 1);
            }
            _ => {}
        }
    }
}

#[derive(Clone)]
struct ForwardVal {
    src_var: Option<String>,
    expr: AstExpr,
}

fn forward_spill_copies(
    stmts: &mut [AstStmt],
    spills: &FastSet<String>,
    addr_taken: &FastSet<String>,
    cenv: &FastMap<String, AstType>,
    ptr_bits: u16,
    d: usize,
) {
    if d > MAX_AST_DEPTH {
        return;
    }
    let mut active: FastMap<String, ForwardVal> = new_fast_map();
    fn peel_exact_width_casts(mut e: &AstExpr, req_bits: u16, ptr_bits: u16) -> &AstExpr {
        let ty_w = |t: &AstType| -> Option<u16> {
            if t.is_ptr() || matches!(t, AstType::Array { .. }) {
                Some(ptr_bits)
            } else if t.is_int_or_bool() {
                Some(t.bit_width())
            } else {
                None
            }
        };
        for _ in 0..8 {
            let AstExprKind::Cast { target, expr: inn } = &e.kind else {
                break;
            };
            let (Some(tw), Some(iw)) = (ty_w(target), ty_w(&inn.ty)) else {
                break;
            };
            // Only peel exact-width bit-preserving casts (never narrowing or widening, which
            // could drop upper bits or introduce sign/zero extension).
            if tw == req_bits && iw == req_bits {
                e = inn;
            } else {
                break;
            }
        }
        e
    }
    fn subst(e: &mut AstExpr, active: &FastMap<String, ForwardVal>, ptr_bits: u16, d: usize) {
        if d > MAX_AST_DEPTH || active.is_empty() {
            return;
        }
        // Collapse `(T *)spill` when `spill` holds a `T *` (or `T[]`) value directly (only
        // through exact-width casts so e.g. `(uint64_t)(uint32_t)spill` on 32-bit is preserved).
        if let AstExprKind::Cast { target, expr: inn } = &e.kind
            && target.is_ptr()
        {
            let p = peel_exact_width_casts(inn, ptr_bits, ptr_bits);
            if let AstExprKind::Var(n) = &p.kind
                && let Some(fv) = active.get(n)
            {
                let orig = e.origin_addr;
                let mut repl = fv.expr.clone();
                repl.origin_addr = orig;
                let rp = peel_exact_width_casts(&repl, ptr_bits, ptr_bits);
                if &rp.ty == target
                    || matches!((&rp.ty, target), (AstType::Array { elem, .. }, AstType::Ptr { pointee, .. }) if elem == pointee)
                {
                    *e = rp.clone();
                    return;
                }
                if rp.ty.is_ptr() {
                    *e = AstExpr::new(
                        AstExprKind::Cast {
                            target: target.clone(),
                            expr: Box::new(rp.clone()),
                        },
                        target.clone(),
                        orig,
                    );
                    return;
                }
            }
        }
        if let AstExprKind::Var(n) = &e.kind
            && let Some(fv) = active.get(n)
        {
            let orig = e.origin_addr;
            let want = e.ty.clone();
            let mut repl = fv.expr.clone();
            repl.origin_addr = orig;
            *e = coerce_to_ty(repl, &want, ptr_bits);
            return;
        }
        for_each_child_expr_mut(e, &mut |c| subst(c, active, ptr_bits, d + 1));
    }
    let kill_var = |active: &mut FastMap<String, ForwardVal>, name: &str| {
        active.remove(name);
        active.retain(|_, fv| fv.src_var.as_deref() != Some(name));
    };
    for s in stmts.iter_mut() {
        match &mut s.kind {
            AstStmtKind::Label(_) => active.clear(),
            AstStmtKind::Assign { lhs, rhs } => {
                subst(rhs, &active, ptr_bits, 0);
                if let AstExprKind::Var(n) = &lhs.kind {
                    kill_var(&mut active, n);
                    if spills.contains(n) {
                        let slot_bits = if lhs.ty.is_ptr() {
                            ptr_bits
                        } else {
                            lhs.ty.bit_width()
                        };
                        let slot_is_ptr_w =
                            lhs.ty.is_ptr() || (lhs.ty.is_int_or_bool() && slot_bits == ptr_bits);
                        let p = peel_exact_width_casts(rhs, slot_bits, ptr_bits);
                        let fv = match &p.kind {
                            AstExprKind::Var(sv)
                                if sv != n
                                    && !addr_taken.contains(sv)
                                    && cenv.get(sv).is_some_and(|t| {
                                        t == &p.ty
                                            && (((t.is_ptr()
                                                || matches!(t, AstType::Array { .. }))
                                                && slot_is_ptr_w)
                                                || (!t.is_ptr()
                                                    && t.is_int_or_bool()
                                                    && !lhs.ty.is_ptr()
                                                    && lhs.ty.is_int_or_bool()
                                                    && t.bit_width() == slot_bits))
                                    }) =>
                            {
                                Some(ForwardVal {
                                    src_var: Some(sv.clone()),
                                    expr: p.clone(),
                                })
                            }
                            AstExprKind::IntLit(v)
                                if !lhs.ty.is_ptr()
                                    && matches!(
                                        lhs.ty,
                                        AstType::Int {
                                            bits: 8 | 16 | 32 | 64,
                                            ..
                                        }
                                    )
                                    && matches!(rhs.kind, AstExprKind::IntLit(_))
                                    && matches!(
                                        rhs.ty,
                                        AstType::Int { .. } | AstType::Unknown { .. }
                                    ) =>
                            {
                                let b = lhs.ty.bit_width();
                                let signed = matches!(lhs.ty, AstType::Int { signed: true, .. });
                                let src_b = rhs.ty.bit_width().clamp(1, 128);
                                let src_s = matches!(rhs.ty, AstType::Int { signed: true, .. });
                                let masked = if b > src_b && src_s {
                                    let sv = *v & gndli_ir::bit_mask(src_b);
                                    (gndli_ir::sext_u128(sv, src_b) as u128) & gndli_ir::bit_mask(b)
                                } else {
                                    *v & gndli_ir::bit_mask(src_b.min(b))
                                };
                                Some(ForwardVal {
                                    src_var: None,
                                    expr: AstExpr::int_lit(masked, b, signed, rhs.origin_addr),
                                })
                            }
                            AstExprKind::StrLit(_) if slot_is_ptr_w => Some(ForwardVal {
                                src_var: None,
                                expr: rhs.clone(),
                            }),
                            _ => None,
                        };
                        if let Some(val) = fv {
                            active.insert(n.clone(), val);
                        }
                    }
                } else {
                    subst(lhs, &active, ptr_bits, 0);
                }
            }
            AstStmtKind::VarDecl { var, init } => {
                if let Some(e) = init {
                    subst(e, &active, ptr_bits, 0);
                }
                kill_var(&mut active, &var.name);
            }
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                subst(e, &active, ptr_bits, 0);
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                subst(cond, &active, ptr_bits, 0);
                forward_spill_copies(then_body, spills, addr_taken, cenv, ptr_bits, d + 1);
                if let Some(eb) = else_body {
                    forward_spill_copies(eb, spills, addr_taken, cenv, ptr_bits, d + 1);
                }
                active.clear();
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => {
                forward_spill_copies(body, spills, addr_taken, cenv, ptr_bits, d + 1);
                active.clear();
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                subst(selector, &active, ptr_bits, 0);
                for a in arms {
                    forward_spill_copies(&mut a.body, spills, addr_taken, cenv, ptr_bits, d + 1);
                }
                if let Some(df) = default {
                    forward_spill_copies(df, spills, addr_taken, cenv, ptr_bits, d + 1);
                }
                active.clear();
            }
            _ => {}
        }
    }
}

fn drop_unread_spill_writes(func: &mut AstFunc, spills: &FastSet<String>) {
    let mut reads = new_fast_map();
    count_non_lhs_reads(&func.body, &mut reads, 0);
    let dead: FastSet<String> = spills
        .iter()
        .filter(|n| reads.get(*n).copied().unwrap_or(0) == 0)
        .cloned()
        .collect();
    if dead.is_empty() {
        return;
    }
    fn rec(stmts: &mut Vec<AstStmt>, dead: &FastSet<String>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        let mut out = Vec::with_capacity(stmts.len());
        for mut s in stmts.drain(..) {
            if let AstStmtKind::Assign { lhs, rhs } = &s.kind
                && let AstExprKind::Var(n) = &lhs.kind
                && dead.contains(n)
            {
                if !rhs.is_pure() {
                    out.push(AstStmt::new(AstStmtKind::Expr(rhs.clone()), s.origin_addr));
                }
                continue;
            }
            match &mut s.kind {
                AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    rec(then_body, dead, d + 1);
                    if let Some(eb) = else_body {
                        rec(eb, dead, d + 1);
                    }
                }
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::Block(body) => rec(body, dead, d + 1),
                AstStmtKind::For {
                    init, step, body, ..
                } => {
                    if let Some(i) = init.take() {
                        let mut v = vec![*i];
                        rec(&mut v, dead, d + 1);
                        *init = v.pop().map(Box::new);
                    }
                    if let Some(st) = step.take() {
                        let mut v = vec![*st];
                        rec(&mut v, dead, d + 1);
                        *step = v.pop().map(Box::new);
                    }
                    rec(body, dead, d + 1);
                }
                AstStmtKind::Switch { arms, default, .. } => {
                    for a in arms {
                        rec(&mut a.body, dead, d + 1);
                    }
                    if let Some(df) = default {
                        rec(df, dead, d + 1);
                    }
                }
                _ => {}
            }
            out.push(s);
        }
        *stmts = out;
    }
    rec(&mut func.body, &dead, 0);
    func.locals.retain(|v| !dead.contains(&v.name));
}
