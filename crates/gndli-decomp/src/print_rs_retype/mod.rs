// SPDX-License-Identifier: MIT OR Apache-2.0
//! Sound, conflict-aware, depth-guarded local-variable retyping for readable (`!exact_wrapping`)
//! Rust emission.
//!
//! Never retypes parameters, globals, address-taken locals, shadowed names, or stale-typed `Var`
//! nodes. Runs four strictly semantics-preserving passes:
//! 1. Narrow dead-widened locals (`u64/i64 -> u32/i32/u16/i16/u8`).
//! 2. Same-width signedness alignment (`uN <-> iN`) with explicit signed/unsigned evidence.
//! 3. Widen narrow unsigned single-assignment locals (`u8/u16 -> u32/u64`) when already masked or
//!    repeatedly zero-extended.
//! 4. Promote pointer-width unsigned index/offset locals to `usize` (respecting `opts.ptr_bits`).

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstType, AstUnaryOp, AstVar};
use crate::print_rs::{PrintRsOptions, is_rs_int, is_rs_ptr, is_rs_usize, rs_int_bits_signed};
use crate::rust_goto_lower::RsStmt;
use crate::rust_stmt_opt::rs_within_depth;

pub(super) const MAX_RETYPE_DEPTH: usize = 64;
const MAX_RETYPE_ROUNDS: usize = 3;
pub(super) const MAX_SMALL_SIGNED_STEP: u128 = 0x1000;

mod apply;
mod const_ptr;
mod extra;
mod passes;
#[cfg(test)]
mod tests;
use apply::{RetypeFlags, apply_retype, is_self_mask_rhs};
use passes::{
    pass_align_signedness, pass_narrow_locals, pass_promote_ptr_locals, pass_promote_usize,
    pass_widen_narrow_locals,
};

pub(super) struct RetypeCtx<'a> {
    pub(super) func: &'a AstFunc,
    pub(super) opts: &'a PrintRsOptions,
    pub(super) env: &'a BTreeMap<String, AstType>,
    pub(super) eligible: &'a BTreeSet<String>,
}

impl RetypeCtx<'_> {
    pub(super) fn ty_of(&self, e: &AstExpr) -> AstType {
        apply::ty_of_with(e, self.env, self.opts)
    }
}

/// Run readable-mode local-variable retyping in place before hoisted-local sinking.
pub(crate) fn retype_readable_rs_locals(
    func: &AstFunc,
    opts: &PrintRsOptions,
    hoisted: &mut [AstVar],
    stmts: &mut Vec<RsStmt>,
    env: &mut BTreeMap<String, AstType>,
    addr_taken: &BTreeSet<String>,
) {
    if opts.exact_wrapping || !rs_within_depth(stmts, 0) || has_sm_or_raw(stmts, 0) {
        return;
    }
    const_ptr::pass_promote_const_ptr_locals(func, opts, hoisted, stmts, env, addr_taken);
    let mut eligible = collect_eligible_locals(func, opts, hoisted, stmts, env, addr_taken);
    if eligible.is_empty() {
        return;
    }
    extra::pass_promote_bool_locals(opts, hoisted, stmts, env, &eligible);
    eligible.retain(|n| env.get(n).is_some_and(is_rs_int));
    for _ in 0..MAX_RETYPE_ROUNDS {
        let mut changed = false;
        changed |= pass_narrow_locals(func, opts, hoisted, stmts, env, &eligible);
        changed |= pass_align_signedness(func, opts, hoisted, stmts, env, &eligible);
        changed |= pass_widen_narrow_locals(func, opts, hoisted, stmts, env, &eligible);
        if !changed {
            break;
        }
    }
    pass_promote_ptr_locals(func, opts, hoisted, stmts, env, &eligible);
    extra::pass_promote_usize_groups(func, opts, hoisted, stmts, env, &eligible);
    pass_promote_usize(func, opts, hoisted, stmts, env, &eligible);
    extra::pass_promote_usize_groups(func, opts, hoisted, stmts, env, &eligible);
}

fn has_sm_or_raw(stmts: &[RsStmt], d: usize) -> bool {
    if d > MAX_RETYPE_DEPTH {
        return true;
    }
    stmts.iter().any(|s| match s {
        RsStmt::StateMachine { .. } => true,
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => {
            has_sm_or_raw(then_body, d + 1)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| has_sm_or_raw(eb, d + 1))
        }
        RsStmt::While { body, .. }
        | RsStmt::DoWhile { body, .. }
        | RsStmt::ForRange { body, .. }
        | RsStmt::Block(body)
        | RsStmt::LabeledBlock { body, .. }
        | RsStmt::LabeledLoop { body, .. } => has_sm_or_raw(body, d + 1),
        RsStmt::Switch { arms, default, .. } => {
            arms.iter().any(|(_, b)| has_sm_or_raw(b, d + 1))
                || default
                    .as_deref()
                    .is_some_and(|df| has_sm_or_raw(df, d + 1))
        }
        _ => false,
    })
}

fn collect_eligible_locals(
    func: &AstFunc,
    opts: &PrintRsOptions,
    hoisted: &[AstVar],
    stmts: &[RsStmt],
    env: &BTreeMap<String, AstType>,
    addr_taken: &BTreeSet<String>,
) -> BTreeSet<String> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut forbidden: BTreeSet<String> = addr_taken.clone();
    for p in &func.params {
        forbidden.insert(p.name.clone());
    }
    forbidden.extend(opts.global_tys.keys().cloned());
    forbidden.extend(opts.mut_statics.iter().cloned());
    forbidden.extend(opts.const_statics.iter().cloned());
    forbidden.extend(opts.fn_syms.iter().cloned());
    forbidden.extend(opts.enum_consts.iter().cloned());
    for l in hoisted {
        *counts.entry(l.name.clone()).or_insert(0) += 1;
    }
    count_decls(stmts, &mut counts, 0);
    let mut stale = BTreeSet::new();
    let mut raw_texts = Vec::new();
    find_stale_vars_stmts(stmts, env, &mut stale, &mut raw_texts, 0);
    let mut out = BTreeSet::new();
    for (name, cnt) in counts {
        if cnt == 1
            && !forbidden.contains(&name)
            && !stale.contains(&name)
            && !raw_texts.iter().any(|r| r.contains(name.as_str()))
            && let Some(ty) = env.get(&name)
            && matches!(ty, AstType::Int { .. } | AstType::Unknown { .. })
            && rs_int_bits_signed(ty).0 <= 64
        {
            out.insert(name);
        }
    }
    out
}

fn count_decls(stmts: &[RsStmt], out: &mut BTreeMap<String, usize>, d: usize) {
    if d > MAX_RETYPE_DEPTH {
        return;
    }
    for s in stmts {
        match s {
            RsStmt::VarDecl { var, .. } => *out.entry(var.name.clone()).or_insert(0) += 1,
            RsStmt::ForRange { var, body, .. } => {
                *out.entry(var.name.clone()).or_insert(0) += 1;
                count_decls(body, out, d + 1);
            }
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                count_decls(then_body, out, d + 1);
                if let Some(eb) = else_body {
                    count_decls(eb, out, d + 1);
                }
            }
            RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::Block(body)
            | RsStmt::LabeledBlock { body, .. }
            | RsStmt::LabeledLoop { body, .. } => count_decls(body, out, d + 1),
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms {
                    count_decls(b, out, d + 1);
                }
                if let Some(df) = default {
                    count_decls(df, out, d + 1);
                }
            }
            _ => {}
        }
    }
}

fn find_stale_vars_expr(
    e: &AstExpr,
    env: &BTreeMap<String, AstType>,
    stale: &mut BTreeSet<String>,
    raw_texts: &mut Vec<String>,
    d: usize,
) {
    if d > MAX_RETYPE_DEPTH {
        stale.extend(env.keys().cloned());
        return;
    }
    match &e.kind {
        AstExprKind::Var(n) if env.get(n).is_some_and(|t| *t != e.ty) => {
            stale.insert(n.clone());
        }
        AstExprKind::Raw(s) => raw_texts.push(s.clone()),
        _ => {}
    }
    crate::display_refine::for_each_child_expr(e, &mut |c| {
        find_stale_vars_expr(c, env, stale, raw_texts, d + 1);
    });
}

fn find_stale_vars_stmts(
    stmts: &[RsStmt],
    env: &BTreeMap<String, AstType>,
    stale: &mut BTreeSet<String>,
    raw_texts: &mut Vec<String>,
    d: usize,
) {
    if d > MAX_RETYPE_DEPTH {
        stale.extend(env.keys().cloned());
        return;
    }
    for s in stmts {
        match s {
            RsStmt::Expr(e) | RsStmt::Return(Some(e)) => {
                find_stale_vars_expr(e, env, stale, raw_texts, 0);
            }
            RsStmt::Assign { lhs, rhs } => {
                find_stale_vars_expr(lhs, env, stale, raw_texts, 0);
                find_stale_vars_expr(rhs, env, stale, raw_texts, 0);
            }
            RsStmt::VarDecl { init: Some(e), .. } => {
                find_stale_vars_expr(e, env, stale, raw_texts, 0);
            }
            RsStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                find_stale_vars_expr(cond, env, stale, raw_texts, 0);
                find_stale_vars_stmts(then_body, env, stale, raw_texts, d + 1);
                if let Some(eb) = else_body {
                    find_stale_vars_stmts(eb, env, stale, raw_texts, d + 1);
                }
            }
            RsStmt::While { cond, body } | RsStmt::DoWhile { body, cond } => {
                find_stale_vars_expr(cond, env, stale, raw_texts, 0);
                find_stale_vars_stmts(body, env, stale, raw_texts, d + 1);
            }
            RsStmt::ForRange {
                start, end, body, ..
            } => {
                find_stale_vars_expr(start, env, stale, raw_texts, 0);
                find_stale_vars_expr(end, env, stale, raw_texts, 0);
                find_stale_vars_stmts(body, env, stale, raw_texts, d + 1);
            }
            RsStmt::Block(b)
            | RsStmt::LabeledBlock { body: b, .. }
            | RsStmt::LabeledLoop { body: b, .. } => {
                find_stale_vars_stmts(b, env, stale, raw_texts, d + 1);
            }
            RsStmt::Switch {
                selector,
                arms,
                default,
            } => {
                find_stale_vars_expr(selector, env, stale, raw_texts, 0);
                for (_, b) in arms {
                    find_stale_vars_stmts(b, env, stale, raw_texts, d + 1);
                }
                if let Some(df) = default {
                    find_stale_vars_stmts(df, env, stale, raw_texts, d + 1);
                }
            }
            _ => {}
        }
    }
}

/// Immediate use-site context of a variable read.
#[derive(Clone, Debug)]
pub(super) enum UseKind {
    CastTo(AstType),
    CoerceTo(AstType),
    EqLit(u128, u16),
    OrdLit { signed_cmp: bool, val: u128 },
    EqPeerSext(u16),
    BoolCond,
    SwitchSel,
    IndexVar,
    IndexAddSub,
    ShrConst(u32),
    ShlConst(u16),
    BitAndLit(u128),
    BitOrXor(u16),
    AddSubSmallLit { bits: u16 },
    AddSubBool { is_self_def: bool },
    SextShift(u16),
    TruncArith(u16),
    Other,
}

#[derive(Default)]
pub(super) struct VarInfo<'a> {
    pub(super) is_for_iv: bool,
    pub(super) is_hoisted: bool,
    pub(super) defs: Vec<&'a AstExpr>,
    pub(super) uses: Vec<UseKind>,
}

pub(super) fn collect_var_info<'a>(
    name: &str,
    hoisted: &[AstVar],
    stmts: &'a [RsStmt],
    rctx: &RetypeCtx<'_>,
) -> VarInfo<'a> {
    let mut info = VarInfo {
        is_hoisted: hoisted.iter().any(|v| v.name == name),
        ..VarInfo::default()
    };
    scan_stmts(stmts, name, rctx, &mut info, 0);
    info
}

fn scan_stmts<'a>(
    stmts: &'a [RsStmt],
    name: &str,
    rctx: &RetypeCtx<'_>,
    info: &mut VarInfo<'a>,
    d: usize,
) {
    if d > MAX_RETYPE_DEPTH {
        info.uses.push(UseKind::Other);
        return;
    }
    for s in stmts {
        match s {
            RsStmt::Expr(e) => scan_expr(e, name, UseKind::Other, false, rctx, info, 0),
            RsStmt::Return(Some(e)) => scan_expr(
                e,
                name,
                UseKind::CoerceTo(rctx.func.ret_ty.clone()),
                false,
                rctx,
                info,
                0,
            ),
            RsStmt::VarDecl { var, init } => {
                if var.name == name {
                    if let Some(e) = init {
                        info.defs.push(e);
                        scan_expr(e, name, UseKind::Other, true, rctx, info, 0);
                    }
                } else if let Some(e) = init {
                    scan_expr(
                        e,
                        name,
                        UseKind::CoerceTo(var.ty.clone()),
                        false,
                        rctx,
                        info,
                        0,
                    );
                }
            }
            RsStmt::Assign { lhs, rhs } => {
                if matches!(&lhs.kind, AstExprKind::Var(n) if n == name) {
                    info.defs.push(rhs);
                    scan_expr(rhs, name, UseKind::Other, true, rctx, info, 0);
                } else {
                    scan_expr(lhs, name, UseKind::Other, false, rctx, info, 0);
                    let lty = rctx.ty_of(lhs);
                    scan_expr(rhs, name, UseKind::CoerceTo(lty), false, rctx, info, 0);
                }
            }
            RsStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                scan_expr(cond, name, UseKind::BoolCond, false, rctx, info, 0);
                scan_stmts(then_body, name, rctx, info, d + 1);
                if let Some(eb) = else_body {
                    scan_stmts(eb, name, rctx, info, d + 1);
                }
            }
            RsStmt::While { cond, body } | RsStmt::DoWhile { body, cond } => {
                scan_expr(cond, name, UseKind::BoolCond, false, rctx, info, 0);
                scan_stmts(body, name, rctx, info, d + 1);
            }
            RsStmt::ForRange {
                var,
                start,
                end,
                body,
                ..
            } => {
                if var.name == name {
                    info.is_for_iv = true;
                }
                scan_expr(start, name, UseKind::Other, false, rctx, info, 0);
                scan_expr(end, name, UseKind::Other, false, rctx, info, 0);
                scan_stmts(body, name, rctx, info, d + 1);
            }
            RsStmt::Block(b)
            | RsStmt::LabeledBlock { body: b, .. }
            | RsStmt::LabeledLoop { body: b, .. } => scan_stmts(b, name, rctx, info, d + 1),
            RsStmt::Switch {
                selector,
                arms,
                default,
            } => {
                scan_expr(selector, name, UseKind::SwitchSel, false, rctx, info, 0);
                for (_, b) in arms {
                    scan_stmts(b, name, rctx, info, d + 1);
                }
                if let Some(df) = default {
                    scan_stmts(df, name, rctx, info, d + 1);
                }
            }
            _ => {}
        }
    }
}

fn is_ptr_like_expr(e: &AstExpr, rctx: &RetypeCtx<'_>) -> bool {
    let mut cur = e;
    for _ in 0..4 {
        if is_rs_ptr(&rctx.ty_of(cur)) {
            return true;
        }
        match &cur.kind {
            AstExprKind::Cast { expr: inn, .. } => cur = inn,
            _ => return false,
        }
    }
    false
}

fn match_sext_from_bits(e: &AstExpr, peer_w: u16, rctx: &RetypeCtx<'_>) -> Option<u16> {
    if let AstExprKind::Cast { target, expr: inn } = &e.kind {
        if matches!(inn.kind, AstExprKind::IntLit(_))
            || !is_rs_int(target)
            || is_rs_ptr(target)
            || is_rs_usize(target)
        {
            return None;
        }
        let it = rctx.ty_of(inn);
        if !is_rs_int(&it) || is_rs_ptr(&it) || is_rs_usize(&it) {
            return None;
        }
        let (tb, ts) = rs_int_bits_signed(target);
        let (ib, is_) = rs_int_bits_signed(&it);
        return (is_ && ib < tb && (tb >= peer_w || ts) && matches!(ib, 8 | 16 | 32)).then_some(ib);
    }
    let et = rctx.ty_of(e);
    if is_rs_int(&et) && !is_rs_ptr(&et) && !matches!(e.kind, AstExprKind::IntLit(_)) {
        let (ib, is_) = rs_int_bits_signed(&et);
        return (is_ && ib < peer_w && matches!(ib, 8 | 16 | 32)).then_some(ib);
    }
    None
}

fn scan_index_expr<'a>(
    e: &'a AstExpr,
    name: &str,
    rctx: &RetypeCtx<'_>,
    info: &mut VarInfo<'a>,
    d: usize,
) {
    if d > MAX_RETYPE_DEPTH {
        info.uses.push(UseKind::Other);
        return;
    }
    match &e.kind {
        AstExprKind::Var(n) if n == name => info.uses.push(UseKind::IndexVar),
        AstExprKind::Cast { target, expr: inn }
            if is_rs_int(target) && !is_rs_ptr(target) && !rs_int_bits_signed(target).1 =>
        {
            let it = rctx.ty_of(inn);
            if is_rs_int(&it)
                && !is_rs_ptr(&it)
                && !rs_int_bits_signed(&it).1
                && rs_int_bits_signed(&it).0 <= rs_int_bits_signed(target).0
            {
                scan_index_expr(inn, name, rctx, info, d + 1);
            } else {
                scan_expr(e, name, UseKind::Other, false, rctx, info, d + 1);
            }
        }
        AstExprKind::Binary {
            op: AstBinaryOp::Add | AstBinaryOp::Sub,
            lhs,
            rhs,
        } if matches!(&lhs.kind, AstExprKind::Var(n) if n == name)
            && matches!(rhs.kind, AstExprKind::IntLit(_)) =>
        {
            info.uses.push(UseKind::IndexAddSub);
        }
        AstExprKind::Binary {
            op: AstBinaryOp::BitAnd | AstBinaryOp::Shr,
            ..
        } => scan_expr(e, name, UseKind::IndexVar, false, rctx, info, d + 1),
        _ => scan_expr(e, name, UseKind::Other, false, rctx, info, d + 1),
    }
}

fn scan_expr<'a>(
    e: &'a AstExpr,
    name: &str,
    parent: UseKind,
    in_self_def: bool,
    rctx: &RetypeCtx<'_>,
    info: &mut VarInfo<'a>,
    d: usize,
) {
    if d > MAX_RETYPE_DEPTH {
        info.uses.push(UseKind::Other);
        return;
    }
    match &e.kind {
        AstExprKind::Var(n) => {
            if n == name {
                info.uses.push(parent);
            }
        }
        AstExprKind::Cast { target, expr: inn } => {
            if is_rs_ptr(target)
                && let AstExprKind::Binary {
                    op: AstBinaryOp::Add | AstBinaryOp::Sub,
                    lhs,
                    rhs,
                } = &inn.kind
                && is_ptr_like_expr(lhs, rctx)
                && !is_ptr_like_expr(rhs, rctx)
            {
                scan_expr(lhs, name, UseKind::Other, false, rctx, info, d + 1);
                scan_index_expr(rhs, name, rctx, info, d + 1);
                return;
            }
            // `(v * k) as uK` / `(v + k) as uK` where `K < width(v)`.
            if is_rs_int(target)
                && !is_rs_ptr(target)
                && !rs_int_bits_signed(target).1
                && let AstExprKind::Binary {
                    op: AstBinaryOp::Add | AstBinaryOp::Sub | AstBinaryOp::Mul,
                    lhs,
                    rhs,
                } = &inn.kind
                && matches!(&lhs.kind, AstExprKind::Var(n) if n == name)
                && matches!(rhs.kind, AstExprKind::IntLit(_))
            {
                let tb = rs_int_bits_signed(target).0;
                info.uses.push(UseKind::TruncArith(tb));
                return;
            }
            scan_expr(
                inn,
                name,
                UseKind::CastTo(target.clone()),
                in_self_def,
                rctx,
                info,
                d + 1,
            );
        }
        AstExprKind::Index { base, index } => {
            scan_expr(base, name, UseKind::Other, false, rctx, info, d + 1);
            scan_index_expr(index, name, rctx, info, d + 1);
        }
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            arg,
        } => scan_expr(arg, name, UseKind::BoolCond, false, rctx, info, d + 1),
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg,
        } => {
            if let Some((base, idx_e, _)) = crate::print_c_fmt::match_byte_ptr_deref_index(arg) {
                scan_expr(base, name, UseKind::Other, false, rctx, info, d + 1);
                scan_index_expr(idx_e, name, rctx, info, d + 1);
            } else {
                scan_expr(arg, name, UseKind::Other, false, rctx, info, d + 1);
            }
        }
        AstExprKind::Unary { arg, .. } | AstExprKind::Member { base: arg, .. } => {
            scan_expr(arg, name, UseKind::Other, false, rctx, info, d + 1);
        }
        AstExprKind::Binary { op, lhs, rhs } => {
            if matches!(op, AstBinaryOp::Add | AstBinaryOp::Sub)
                && matches!(&parent, UseKind::CoerceTo(t) if is_rs_ptr(t))
                && is_ptr_like_expr(lhs, rctx)
                && !is_ptr_like_expr(rhs, rctx)
            {
                scan_expr(lhs, name, UseKind::Other, false, rctx, info, d + 1);
                scan_index_expr(rhs, name, rctx, info, d + 1);
                return;
            }
            // `(v << k) >> k` signed shift pair.
            if *op == AstBinaryOp::Shr
                && let AstExprKind::IntLit(k1) = rhs.kind
                && let AstExprKind::Binary {
                    op: AstBinaryOp::Shl,
                    lhs: il,
                    rhs: ir,
                } = &lhs.kind
                && matches!(ir.kind, AstExprKind::IntLit(k2) if k2 == k1)
                && matches!(&il.kind, AstExprKind::Var(n) if n == name)
            {
                let vt = rctx.ty_of(il);
                let (vw, vs) = rs_int_bits_signed(&vt);
                if vs && k1 > 0 && k1 < u128::from(vw) {
                    let keep = vw - (k1 as u16);
                    if matches!(keep, 8 | 16 | 32) {
                        info.uses.push(UseKind::SextShift(keep));
                        return;
                    }
                }
            }
            if matches!(op, AstBinaryOp::Eq | AstBinaryOp::Ne) {
                if matches!(rhs.kind, AstExprKind::IntLit(0))
                    && matches!(
                        lhs.kind,
                        AstExprKind::Binary {
                            op: AstBinaryOp::BitAnd | AstBinaryOp::Shr,
                            ..
                        }
                    )
                {
                    scan_expr(lhs, name, UseKind::BoolCond, false, rctx, info, d + 1);
                    return;
                }
                if matches!(&lhs.kind, AstExprKind::Var(n) if n == name) {
                    if let AstExprKind::IntLit(v) = rhs.kind {
                        info.uses
                            .push(UseKind::EqLit(v, rs_int_bits_signed(&rhs.ty).0));
                        return;
                    }
                    let pw = rs_int_bits_signed(&rctx.ty_of(lhs)).0;
                    if let Some(sb) = match_sext_from_bits(rhs, pw, rctx) {
                        info.uses.push(UseKind::EqPeerSext(sb));
                        scan_expr(rhs, name, UseKind::Other, false, rctx, info, d + 1);
                        return;
                    }
                }
                if matches!(&rhs.kind, AstExprKind::Var(n) if n == name) {
                    if let AstExprKind::IntLit(v) = lhs.kind {
                        info.uses
                            .push(UseKind::EqLit(v, rs_int_bits_signed(&lhs.ty).0));
                        return;
                    }
                    let pw = rs_int_bits_signed(&rctx.ty_of(rhs)).0;
                    if let Some(sb) = match_sext_from_bits(lhs, pw, rctx) {
                        info.uses.push(UseKind::EqPeerSext(sb));
                        scan_expr(lhs, name, UseKind::Other, false, rctx, info, d + 1);
                        return;
                    }
                }
            }
            if matches!(
                op,
                AstBinaryOp::Lt | AstBinaryOp::Le | AstBinaryOp::Gt | AstBinaryOp::Ge
            ) {
                let lt = rctx.ty_of(lhs);
                let rt = rctx.ty_of(rhs);
                let sc = is_rs_int(&lt)
                    && is_rs_int(&rt)
                    && rs_int_bits_signed(&lt).1
                    && rs_int_bits_signed(&rt).1;
                if matches!(&lhs.kind, AstExprKind::Var(n) if n == name)
                    && let AstExprKind::IntLit(v) = rhs.kind
                {
                    info.uses.push(UseKind::OrdLit {
                        signed_cmp: sc,
                        val: v,
                    });
                    return;
                }
                if matches!(&rhs.kind, AstExprKind::Var(n) if n == name)
                    && let AstExprKind::IntLit(v) = lhs.kind
                {
                    info.uses.push(UseKind::OrdLit {
                        signed_cmp: sc,
                        val: v,
                    });
                    return;
                }
            }
            let width_safe_parent = match &parent {
                UseKind::BoolCond | UseKind::IndexVar => true,
                UseKind::CastTo(t) | UseKind::CoerceTo(t) => {
                    is_rs_int(t) && !is_rs_ptr(t) && !rs_int_bits_signed(t).1
                }
                _ => false,
            };
            if *op == AstBinaryOp::BitAnd
                && matches!(&lhs.kind, AstExprKind::Var(n) if n == name)
                && let AstExprKind::IntLit(m) = rhs.kind
            {
                info.uses.push(if width_safe_parent {
                    UseKind::BitAndLit(m)
                } else {
                    UseKind::Other
                });
                return;
            }
            if matches!(op, AstBinaryOp::Shr | AstBinaryOp::Shl)
                && matches!(&lhs.kind, AstExprKind::Var(n) if n == name)
                && let AstExprKind::IntLit(k) = rhs.kind
                && k < 64
            {
                let (ew, es) = rs_int_bits_signed(&e.ty);
                info.uses.push(if *op == AstBinaryOp::Shr {
                    if width_safe_parent && !es {
                        UseKind::ShrConst(k as u32)
                    } else {
                        UseKind::Other
                    }
                } else if !es {
                    UseKind::ShlConst(ew)
                } else {
                    UseKind::Other
                });
                return;
            }
            if matches!(op, AstBinaryOp::BitOr | AstBinaryOp::BitXor) {
                let (ew, es) = rs_int_bits_signed(&e.ty);
                let uk = if !es {
                    UseKind::BitOrXor(ew)
                } else {
                    UseKind::Other
                };
                scan_expr(lhs, name, uk.clone(), false, rctx, info, d + 1);
                scan_expr(rhs, name, uk, false, rctx, info, d + 1);
                return;
            }
            if matches!(op, AstBinaryOp::Add | AstBinaryOp::Sub)
                && matches!(&lhs.kind, AstExprKind::Var(n) if n == name)
            {
                let ew = rs_int_bits_signed(&e.ty).0;
                let same_w_parent = in_self_def
                    || matches!(&parent, UseKind::CastTo(t) | UseKind::CoerceTo(t)
                        if is_rs_int(t) && !is_rs_ptr(t) && rs_int_bits_signed(t).0 == ew);
                if same_w_parent
                    && let AstExprKind::IntLit(k) = rhs.kind
                    && k <= MAX_SMALL_SIGNED_STEP
                {
                    info.uses.push(UseKind::AddSubSmallLit { bits: ew });
                    return;
                }
                if matches!(&rhs.kind, AstExprKind::Cast { expr: inn, .. } if rctx.ty_of(inn) == AstType::Bool)
                    || rctx.ty_of(rhs) == AstType::Bool
                {
                    info.uses.push(UseKind::AddSubBool {
                        is_self_def: in_self_def,
                    });
                    scan_expr(rhs, name, UseKind::Other, false, rctx, info, d + 1);
                    return;
                }
            }
            if matches!(op, AstBinaryOp::LogAnd | AstBinaryOp::LogOr) {
                scan_expr(lhs, name, UseKind::BoolCond, false, rctx, info, d + 1);
                scan_expr(rhs, name, UseKind::BoolCond, false, rctx, info, d + 1);
                return;
            }
            scan_expr(lhs, name, UseKind::Other, false, rctx, info, d + 1);
            scan_expr(rhs, name, UseKind::Other, false, rctx, info, d + 1);
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            scan_expr(cond, name, UseKind::BoolCond, false, rctx, info, d + 1);
            scan_expr(then_expr, name, UseKind::Other, false, rctx, info, d + 1);
            scan_expr(else_expr, name, UseKind::Other, false, rctx, info, d + 1);
        }
        AstExprKind::Call { callee, args, .. } => {
            scan_expr(callee, name, UseKind::Other, false, rctx, info, d + 1);
            let sig = match &callee.kind {
                AstExprKind::Global { name: cn, .. } => rctx.opts.fn_sigs.get(cn),
                _ => None,
            };
            for (i, a) in args.iter().enumerate() {
                let uk = sig
                    .and_then(|(_, ptys, _)| ptys.get(i))
                    .map_or(UseKind::Other, |pt| UseKind::CoerceTo(pt.clone()));
                scan_expr(a, name, uk, false, rctx, info, d + 1);
            }
        }
        _ => {}
    }
}

pub(super) fn expr_upper_bits(e: &AstExpr, rctx: &RetypeCtx<'_>, d: usize) -> Option<u128> {
    if d > 12 {
        return None;
    }
    match &e.kind {
        AstExprKind::IntLit(v) => {
            let (b, s) = rs_int_bits_signed(&e.ty);
            if s || b > 64 {
                None
            } else {
                Some(v & gndli_ir::bit_mask(b))
            }
        }
        AstExprKind::BoolLit(_) => Some(1),
        AstExprKind::Cast { target, expr: inn }
            if is_rs_int(target) && !is_rs_ptr(target) && !rs_int_bits_signed(target).1 =>
        {
            let tb = rs_int_bits_signed(target).0;
            if tb > 64 {
                return None;
            }
            let tm = gndli_ir::bit_mask(tb);
            let it = rctx.ty_of(inn);
            if is_rs_int(&it) && !is_rs_ptr(&it) && !rs_int_bits_signed(&it).1 {
                Some(expr_upper_bits(inn, rctx, d + 1).map_or(tm, |u| u.min(tm)))
            } else {
                Some(tm)
            }
        }
        AstExprKind::Binary { op, lhs, rhs } => {
            if !is_rs_int(&e.ty) || is_rs_ptr(&e.ty) || rs_int_bits_signed(&e.ty).1 {
                return None;
            }
            match op {
                AstBinaryOp::BitAnd => {
                    let l = expr_upper_bits(lhs, rctx, d + 1);
                    let r = expr_upper_bits(rhs, rctx, d + 1);
                    match (l, r) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (Some(a), None) | (None, Some(a)) => Some(a),
                        _ => None,
                    }
                }
                AstBinaryOp::BitOr | AstBinaryOp::BitXor => {
                    let l = expr_upper_bits(lhs, rctx, d + 1)?;
                    let r = expr_upper_bits(rhs, rctx, d + 1)?;
                    let m = l | r;
                    Some(if m == 0 {
                        0
                    } else {
                        u128::MAX >> m.leading_zeros()
                    })
                }
                AstBinaryOp::Shl => {
                    let AstExprKind::IntLit(k) = rhs.kind else {
                        return None;
                    };
                    if k >= 64 {
                        return None;
                    }
                    let l = expr_upper_bits(lhs, rctx, d + 1)?;
                    l.checked_shl(k as u32)
                }
                _ => None,
            }
        }
        _ => {
            let t = rctx.ty_of(e);
            if is_rs_int(&t) && !is_rs_ptr(&t) && !rs_int_bits_signed(&t).1 {
                let b = rs_int_bits_signed(&t).0;
                (b <= 64).then(|| gndli_ir::bit_mask(b))
            } else {
                None
            }
        }
    }
}
