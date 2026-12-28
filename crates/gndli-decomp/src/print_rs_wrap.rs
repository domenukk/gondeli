// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strictly gated, emission-only `core::num::Wrapping<uN>` rendering for heavily-wrapping
//! unsigned `u32`/`u64` local groups in readable (`!exact_wrapping`) Rust mode.

use core::fmt::Write as _;
use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstType, AstUnaryOp, AstVar};
use crate::display_refine::for_each_child_expr;
use crate::print_rs::{
    MAX_EMIT_DEPTH, PrintRsOptions, RsCtx, default_rs_value, format_rs_type, rs_int_bits_signed,
    sanitize_rs_ident,
};
use crate::print_rs_expr::{common_bin_ty, format_rs_int_lit, rs_types_same, shift_lhs_ty};
use crate::print_rs_prec::{RustPrec, emit_rs_top_coerced, rust_bin_prec};
use crate::print_rs_readable::format_rs_typed_lit;
use crate::print_rs_w12::{RsReadableMeta, type_mentions_name};
use crate::rust_goto_lower::RsStmt;
use crate::source_map::SourceWriter;

const MAX_META_DEPTH: usize = 64;
const MIN_WRAP_SAVED: usize = 4;
const WRAP_MARGIN: usize = 2;
const WRAP_NAME_SHORT: &str = "W";
const WRAP_NAME_LONG: &str = "Wrapping";
const WRAP_COST_PER_CALL: usize = 12;
const WRAP_COST_PER_LIT: usize = 3;
const WRAP_COST_PER_BOUNDARY: usize = 3;
const MIN_WRAP_CHAR_GAIN: usize = 32;

// ---------------------------------------------------------------------------
// 5. Emission-only `core::num::Wrapping<uN>` for heavily-wrapping local groups
// ---------------------------------------------------------------------------

#[derive(Default)]
struct WrapScore {
    saved_calls: usize,
    lit_wraps: usize,
    non_lit_wraps: usize,
    dot0_uses: usize,
    per_saved: BTreeMap<String, usize>,
    per_dot0: BTreeMap<String, usize>,
}

struct WrapScoreCtx<'a> {
    active: &'a BTreeSet<String>,
    u_ty: &'a AstType,
    bits: u16,
    rs: &'a RsCtx<'a>,
}

pub(crate) struct WrapSelection {
    pub(crate) vars: BTreeSet<String>,
    pub(crate) name: &'static str,
}

#[derive(Clone, Copy)]
struct WrapEmitSpec {
    min_prec: RustPrec,
    in_bitwise: bool,
}

pub(crate) fn select_wrapping_vars(
    func: &AstFunc,
    opts: &PrintRsOptions,
    hoisted: &[AstVar],
    stmts: &[RsStmt],
    env: &BTreeMap<String, AstType>,
    addr_taken: &BTreeSet<String>,
    reserved: &BTreeSet<String>,
) -> WrapSelection {
    let wname = if is_ident_free(WRAP_NAME_SHORT, env, opts, reserved) {
        WRAP_NAME_SHORT
    } else if is_ident_free(WRAP_NAME_LONG, env, opts, reserved) {
        WRAP_NAME_LONG
    } else {
        return WrapSelection {
            vars: BTreeSet::new(),
            name: WRAP_NAME_SHORT,
        };
    };
    let mut counts = BTreeMap::new();
    for p in &func.params {
        *counts.entry(p.name.clone()).or_insert(0) += 2;
    }
    for l in hoisted {
        *counts.entry(l.name.clone()).or_insert(0) += 1;
    }
    let mut for_ivs = BTreeSet::new();
    let mut has_sm_or_raw = false;
    scan_wrap_decls(stmts, &mut counts, &mut for_ivs, &mut has_sm_or_raw, 0);
    if has_sm_or_raw {
        return WrapSelection {
            vars: BTreeSet::new(),
            name: wname,
        };
    }
    let empty_set = BTreeSet::new();
    let empty_ranges = crate::print_rs_bounds::RsRangeState::default();
    let empty_meta = RsReadableMeta::default();
    let dummy_ctx = RsCtx {
        opts,
        env,
        ret_ty: &func.ret_ty,
        mutated: &empty_set,
        addr_taken,
        ranges: &empty_ranges,
        meta: &empty_meta,
    };
    let mut chosen = BTreeSet::new();
    for bits in [32u16, 64u16] {
        let u_ty = AstType::uint(bits);
        let cands: BTreeSet<String> = counts
            .iter()
            .filter(|(n, c)| {
                **c == 1
                    && !addr_taken.contains(*n)
                    && !for_ivs.contains(*n)
                    && !opts.global_tys.contains_key(*n)
                    && !opts.mut_statics.contains(*n)
                    && !opts.const_statics.contains(*n)
                    && !opts.fn_syms.contains(*n)
                    && !opts.enum_consts.contains(*n)
                    && env.get(*n) == Some(&u_ty)
            })
            .map(|(n, _)| n.clone())
            .collect();
        if cands.is_empty() {
            continue;
        }
        // Keep only candidates that actually participate in at least one wrapping op or are
        // connected to one via a `uN` def/assign, then prune any variable that hurts the score.
        let mut active = cands;
        for _ in 0..8 {
            let mut sc = WrapScore::default();
            let wctx = WrapScoreCtx {
                active: &active,
                u_ty: &u_ty,
                bits,
                rs: &dummy_ctx,
            };
            score_wrap_stmts(stmts, &wctx, &mut sc, 0);
            let before = active.len();
            active.retain(|n| {
                let sv = sc.per_saved.get(n).copied().unwrap_or(0);
                let d0 = sc.per_dot0.get(n).copied().unwrap_or(0);
                sv > 0 && sv >= d0
            });
            if active.len() == before {
                let boundary = sc.non_lit_wraps + sc.dot0_uses;
                let gain = sc.saved_calls.saturating_mul(WRAP_COST_PER_CALL);
                let lit_cost = if wname == WRAP_NAME_SHORT {
                    WRAP_COST_PER_LIT
                } else {
                    WRAP_NAME_LONG.len() + 2
                };
                let cost = sc
                    .lit_wraps
                    .saturating_mul(lit_cost)
                    .saturating_add(boundary.saturating_mul(WRAP_COST_PER_BOUNDARY));
                if sc.saved_calls >= MIN_WRAP_SAVED
                    && sc.saved_calls > boundary + WRAP_MARGIN
                    && gain >= cost + MIN_WRAP_CHAR_GAIN
                {
                    chosen.extend(active);
                }
                break;
            }
            if active.is_empty() {
                break;
            }
        }
    }
    WrapSelection {
        vars: chosen,
        name: wname,
    }
}

fn is_ident_free(
    name: &str,
    env: &BTreeMap<String, AstType>,
    opts: &PrintRsOptions,
    reserved: &BTreeSet<String>,
) -> bool {
    !reserved.contains(name)
        && !env.contains_key(name)
        && !opts.fn_syms.contains(name)
        && !opts.enum_consts.contains(name)
        && !opts.mut_statics.contains(name)
        && !opts.const_statics.contains(name)
        && !env.values().any(|t| type_mentions_name(t, name, 0))
}

fn scan_wrap_decls(
    stmts: &[RsStmt],
    counts: &mut BTreeMap<String, usize>,
    for_ivs: &mut BTreeSet<String>,
    bad: &mut bool,
    d: usize,
) {
    if *bad || d > MAX_META_DEPTH {
        *bad = true;
        return;
    }
    fn has_raw(e: &AstExpr, d: usize) -> bool {
        if d > MAX_META_DEPTH {
            return true;
        }
        if matches!(e.kind, AstExprKind::Raw(_)) {
            return true;
        }
        let mut h = false;
        for_each_child_expr(e, &mut |c| {
            if !h && has_raw(c, d + 1) {
                h = true;
            }
        });
        h
    }
    for s in stmts {
        match s {
            RsStmt::StateMachine { .. } => {
                *bad = true;
                return;
            }
            RsStmt::VarDecl { var, init } => {
                *counts.entry(var.name.clone()).or_insert(0) += 1;
                if init.as_ref().is_some_and(|e| has_raw(e, 0)) {
                    *bad = true;
                }
            }
            RsStmt::ForRange {
                var,
                start,
                end,
                body,
                ..
            } => {
                for_ivs.insert(var.name.clone());
                *counts.entry(var.name.clone()).or_insert(0) += 1;
                if has_raw(start, 0) || has_raw(end, 0) {
                    *bad = true;
                }
                scan_wrap_decls(body, counts, for_ivs, bad, d + 1);
            }
            RsStmt::Expr(e) | RsStmt::Return(Some(e)) => {
                if has_raw(e, 0) {
                    *bad = true;
                }
            }
            RsStmt::Assign { lhs, rhs } => {
                if has_raw(lhs, 0) || has_raw(rhs, 0) {
                    *bad = true;
                }
            }
            RsStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                if has_raw(cond, 0) {
                    *bad = true;
                }
                scan_wrap_decls(then_body, counts, for_ivs, bad, d + 1);
                if let Some(eb) = else_body {
                    scan_wrap_decls(eb, counts, for_ivs, bad, d + 1);
                }
            }
            RsStmt::While { cond, body } | RsStmt::DoWhile { body, cond } => {
                if has_raw(cond, 0) {
                    *bad = true;
                }
                scan_wrap_decls(body, counts, for_ivs, bad, d + 1);
            }
            RsStmt::Block(b)
            | RsStmt::LabeledBlock { body: b, .. }
            | RsStmt::LabeledLoop { body: b, .. } => {
                scan_wrap_decls(b, counts, for_ivs, bad, d + 1);
            }
            RsStmt::Switch {
                selector,
                arms,
                default,
            } => {
                if has_raw(selector, 0) {
                    *bad = true;
                }
                for (_, b) in arms {
                    scan_wrap_decls(b, counts, for_ivs, bad, d + 1);
                }
                if let Some(df) = default {
                    scan_wrap_decls(df, counts, for_ivs, bad, d + 1);
                }
            }
            _ => {}
        }
    }
}

fn expr_contains_wrap_var(
    e: &AstExpr,
    active: &BTreeSet<String>,
    env: &BTreeMap<String, AstType>,
    u_ty: &AstType,
    d: usize,
) -> bool {
    if d > MAX_META_DEPTH {
        return false;
    }
    if let AstExprKind::Var(n) = &e.kind
        && active.contains(n)
        && env.get(n) == Some(u_ty)
    {
        return true;
    }
    let mut hit = false;
    for_each_child_expr(e, &mut |c| {
        if !hit && expr_contains_wrap_var(c, active, env, u_ty, d + 1) {
            hit = true;
        }
    });
    hit
}

fn score_plain_expr(e: &AstExpr, active: &BTreeSet<String>, sc: &mut WrapScore, d: usize) {
    if d > MAX_META_DEPTH {
        return;
    }
    if let AstExprKind::Var(n) = &e.kind
        && active.contains(n)
    {
        sc.dot0_uses += 1;
        *sc.per_dot0.entry(n.clone()).or_insert(0) += 1;
        return;
    }
    for_each_child_expr(e, &mut |c| score_plain_expr(c, active, sc, d + 1));
}

fn score_wrap_expr(e: &AstExpr, dst: &str, wctx: &WrapScoreCtx<'_>, sc: &mut WrapScore, d: usize) {
    if d > MAX_META_DEPTH {
        return;
    }
    let (active, u_ty, bits, ctx) = (wctx.active, wctx.u_ty, wctx.bits, wctx.rs);
    match &e.kind {
        AstExprKind::Var(n) if active.contains(n) => {}
        AstExprKind::IntLit(_) => sc.lit_wraps += 1,
        AstExprKind::Binary { op, lhs, rhs }
            if matches!(
                op,
                AstBinaryOp::Add
                    | AstBinaryOp::Sub
                    | AstBinaryOp::Mul
                    | AstBinaryOp::BitAnd
                    | AstBinaryOp::BitOr
                    | AstBinaryOp::BitXor
            ) && rs_types_same(&common_bin_ty(lhs, rhs, &e.ty, ctx), u_ty)
                && expr_contains_wrap_var(e, active, ctx.env, u_ty, 0) =>
        {
            if matches!(op, AstBinaryOp::Add | AstBinaryOp::Sub | AstBinaryOp::Mul)
                && !crate::print_rs_bounds::rs_bin_cannot_overflow(*op, lhs, rhs, u_ty, ctx)
            {
                sc.saved_calls += 1;
                *sc.per_saved.entry(dst.to_string()).or_insert(0) += 1;
                if let AstExprKind::Var(ln) = &lhs.kind
                    && ln != dst
                    && active.contains(ln)
                {
                    *sc.per_saved.entry(ln.clone()).or_insert(0) += 1;
                }
                if let AstExprKind::Var(rn) = &rhs.kind
                    && rn != dst
                    && active.contains(rn)
                {
                    *sc.per_saved.entry(rn.clone()).or_insert(0) += 1;
                }
            }
            score_wrap_expr(lhs, dst, wctx, sc, d + 1);
            score_wrap_expr(rhs, dst, wctx, sc, d + 1);
        }
        AstExprKind::Binary {
            op: AstBinaryOp::Shl | AstBinaryOp::Shr,
            lhs,
            rhs,
        } if matches!(rhs.kind, AstExprKind::IntLit(k) if k < u128::from(bits))
            && rs_types_same(&shift_lhs_ty(lhs, rhs, &e.ty, ctx), u_ty)
            && expr_contains_wrap_var(lhs, active, ctx.env, u_ty, 0) =>
        {
            score_wrap_expr(lhs, dst, wctx, sc, d + 1);
        }
        AstExprKind::Unary {
            op: AstUnaryOp::BitNot,
            arg,
        } if rs_types_same(&ctx.effective_ty(arg), u_ty)
            && expr_contains_wrap_var(arg, active, ctx.env, u_ty, 0) =>
        {
            score_wrap_expr(arg, dst, wctx, sc, d + 1);
        }
        _ => {
            sc.non_lit_wraps += 1;
            score_plain_expr(e, active, sc, d + 1);
        }
    }
}

fn score_wrap_stmts(stmts: &[RsStmt], wctx: &WrapScoreCtx<'_>, sc: &mut WrapScore, d: usize) {
    if d > MAX_META_DEPTH {
        return;
    }
    let active = wctx.active;
    for s in stmts {
        match s {
            RsStmt::VarDecl {
                var,
                init: Some(rhs),
            } => {
                if active.contains(&var.name) {
                    score_wrap_expr(rhs, &var.name, wctx, sc, 0);
                } else {
                    score_plain_expr(rhs, active, sc, 0);
                }
            }
            RsStmt::Assign { lhs, rhs } => {
                if let AstExprKind::Var(n) = &lhs.kind
                    && active.contains(n)
                {
                    score_wrap_expr(rhs, n, wctx, sc, 0);
                } else {
                    score_plain_expr(lhs, active, sc, 0);
                    score_plain_expr(rhs, active, sc, 0);
                }
            }
            RsStmt::Expr(e) | RsStmt::Return(Some(e)) => score_plain_expr(e, active, sc, 0),
            RsStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                score_plain_expr(cond, active, sc, 0);
                score_wrap_stmts(then_body, wctx, sc, d + 1);
                if let Some(eb) = else_body {
                    score_wrap_stmts(eb, wctx, sc, d + 1);
                }
            }
            RsStmt::While { cond, body } | RsStmt::DoWhile { body, cond } => {
                score_plain_expr(cond, active, sc, 0);
                score_wrap_stmts(body, wctx, sc, d + 1);
            }
            RsStmt::ForRange {
                start, end, body, ..
            } => {
                score_plain_expr(start, active, sc, 0);
                score_plain_expr(end, active, sc, 0);
                score_wrap_stmts(body, wctx, sc, d + 1);
            }
            RsStmt::Block(b)
            | RsStmt::LabeledBlock { body: b, .. }
            | RsStmt::LabeledLoop { body: b, .. } => score_wrap_stmts(b, wctx, sc, d + 1),
            RsStmt::Switch {
                selector,
                arms,
                default,
            } => {
                score_plain_expr(selector, active, sc, 0);
                for (_, b) in arms {
                    score_wrap_stmts(b, wctx, sc, d + 1);
                }
                if let Some(df) = default {
                    score_wrap_stmts(df, wctx, sc, d + 1);
                }
            }
            _ => {}
        }
    }
}

/// Emit `use core::num::Wrapping as W;` (or `use core::num::Wrapping;`) when `wrap_vars` is
/// non-empty.
pub(crate) fn emit_rs_wrap_import(w: &mut SourceWriter, indent: usize, meta: &RsReadableMeta) {
    if meta.wrap_vars.is_empty() {
        return;
    }
    w.indent(indent);
    if meta.wrap_alias == WRAP_NAME_LONG {
        w.push_str("use core::num::Wrapping;\n");
    } else {
        let _ok = writeln!(w.buf, "use core::num::Wrapping as {};", meta.wrap_alias);
        w.advance_cursor_to_end();
    }
}

/// Emit a `VarDecl` for a variable in `ctx.meta.wrap_vars`. Returns `true` if handled.
pub(crate) fn try_emit_rs_wrap_decl(
    w: &mut SourceWriter,
    var: &AstVar,
    init: Option<&AstExpr>,
    ctx: &RsCtx<'_>,
) -> bool {
    if ctx.opts.exact_wrapping || !ctx.meta.wrap_vars.contains(&var.name) {
        return false;
    }
    let wname = ctx.meta.wrap_alias;
    let bits = rs_int_bits_signed(&var.ty).0;
    let Some(rhs) = init else {
        let _ok = writeln!(w.buf, " = {wname}({});", default_rs_value(&var.ty));
        w.advance_cursor_to_end();
        return true;
    };
    if let AstExprKind::IntLit(v) = rhs.kind {
        let _ok = writeln!(
            w.buf,
            " = {wname}({});",
            format_rs_int_lit(v, bits, false, false)
        );
        w.advance_cursor_to_end();
        return true;
    }
    if crate::print_rs_call::rs_is_untyped_int_init(rhs, 0) {
        let _ok = write!(w.buf, ": {wname}<{}>", format_rs_type(&var.ty));
        w.advance_cursor_to_end();
    }
    w.push_str(" = ");
    emit_rs_wrap_expr(w, rhs, &var.ty, bits, RustPrec::Or, ctx, 0);
    w.push_str(";\n");
    true
}

/// Emit an `Assign` whose LHS is a variable in `ctx.meta.wrap_vars`. Returns `true` if handled.
pub(crate) fn try_emit_rs_wrap_assign(
    w: &mut SourceWriter,
    lhs: &AstExpr,
    rhs: &AstExpr,
    lty: &AstType,
    ctx: &RsCtx<'_>,
) -> bool {
    if ctx.opts.exact_wrapping {
        return false;
    }
    let AstExprKind::Var(name) = &lhs.kind else {
        return false;
    };
    if !ctx.meta.wrap_vars.contains(name) {
        return false;
    }
    let bits = rs_int_bits_signed(lty).0;
    let ident = sanitize_rs_ident(name);
    if let AstExprKind::Binary {
        op,
        lhs: bl,
        rhs: br,
    } = &rhs.kind
    {
        if matches!(op, AstBinaryOp::Shl | AstBinaryOp::Shr)
            && matches!(&bl.kind, AstExprKind::Var(n) if n == name)
            && let AstExprKind::IntLit(k) = br.kind
            && k < u128::from(bits)
            && rs_types_same(&shift_lhs_ty(bl, br, &rhs.ty, ctx), lty)
        {
            let sym = if *op == AstBinaryOp::Shl {
                "<<="
            } else {
                ">>="
            };
            let _ok = writeln!(w.buf, "{ident} {sym} {k};");
            w.advance_cursor_to_end();
            return true;
        }
        if rs_types_same(&common_bin_ty(bl, br, &rhs.ty, ctx), lty) {
            let sym = match op {
                AstBinaryOp::Add => Some("+="),
                AstBinaryOp::Sub => Some("-="),
                AstBinaryOp::Mul => Some("*="),
                AstBinaryOp::BitAnd => Some("&="),
                AstBinaryOp::BitOr => Some("|="),
                AstBinaryOp::BitXor => Some("^="),
                _ => None,
            };
            if let Some(s) = sym {
                let in_bit = matches!(
                    op,
                    AstBinaryOp::BitAnd | AstBinaryOp::BitOr | AstBinaryOp::BitXor
                );
                let spec = WrapEmitSpec {
                    min_prec: RustPrec::Or,
                    in_bitwise: in_bit,
                };
                if matches!(&bl.kind, AstExprKind::Var(n) if n == name) {
                    let _ok = write!(w.buf, "{ident} {s} ");
                    w.advance_cursor_to_end();
                    emit_rs_wrap_expr_hex(w, br, lty, bits, spec, ctx, 0);
                    w.push_str(";\n");
                    return true;
                }
                if matches!(
                    op,
                    AstBinaryOp::Add
                        | AstBinaryOp::Mul
                        | AstBinaryOp::BitAnd
                        | AstBinaryOp::BitOr
                        | AstBinaryOp::BitXor
                ) && matches!(&br.kind, AstExprKind::Var(n) if n == name)
                    && !crate::print_rs_idioms::expr_has_call_or_raw(bl, 0)
                {
                    let _ok = write!(w.buf, "{ident} {s} ");
                    w.advance_cursor_to_end();
                    emit_rs_wrap_expr_hex(w, bl, lty, bits, spec, ctx, 0);
                    w.push_str(";\n");
                    return true;
                }
            }
        }
    }
    let _ok = write!(w.buf, "{ident} = ");
    w.advance_cursor_to_end();
    emit_rs_wrap_expr(w, rhs, lty, bits, RustPrec::Or, ctx, 0);
    w.push_str(";\n");
    true
}

fn emit_rs_wrap_expr(
    w: &mut SourceWriter,
    e: &AstExpr,
    u_ty: &AstType,
    bits: u16,
    min_prec: RustPrec,
    ctx: &RsCtx<'_>,
    depth: usize,
) {
    emit_rs_wrap_expr_hex(
        w,
        e,
        u_ty,
        bits,
        WrapEmitSpec {
            min_prec,
            in_bitwise: false,
        },
        ctx,
        depth,
    );
}

fn emit_rs_wrap_expr_hex(
    w: &mut SourceWriter,
    e: &AstExpr,
    u_ty: &AstType,
    bits: u16,
    spec: WrapEmitSpec,
    ctx: &RsCtx<'_>,
    depth: usize,
) {
    let min_prec = spec.min_prec;
    let in_bitwise = spec.in_bitwise;
    let wname = ctx.meta.wrap_alias;
    if depth > MAX_EMIT_DEPTH {
        let _ok = write!(w.buf, "{wname}({})", default_rs_value(u_ty));
        w.advance_cursor_to_end();
        return;
    }
    match &e.kind {
        AstExprKind::Var(n) if ctx.meta.wrap_vars.contains(n) && ctx.env.get(n) == Some(u_ty) => {
            w.push_str(&sanitize_rs_ident(n));
        }
        AstExprKind::IntLit(v) => {
            let _ok = write!(
                w.buf,
                "{wname}({})",
                format_rs_typed_lit(*v, bits, false, in_bitwise)
            );
            w.advance_cursor_to_end();
        }
        AstExprKind::Binary { op, lhs, rhs }
            if matches!(
                op,
                AstBinaryOp::Add
                    | AstBinaryOp::Sub
                    | AstBinaryOp::Mul
                    | AstBinaryOp::BitAnd
                    | AstBinaryOp::BitOr
                    | AstBinaryOp::BitXor
            ) && rs_types_same(&common_bin_ty(lhs, rhs, &e.ty, ctx), u_ty)
                && expr_contains_wrap_var(e, &ctx.meta.wrap_vars, ctx.env, u_ty, 0) =>
        {
            if *op == AstBinaryOp::BitOr {
                let mut rtmp = SourceWriter::new();
                if crate::print_rs_idioms::try_emit_rs_rotate(&mut rtmp, lhs, rhs, u_ty, ctx, depth)
                {
                    let _ok = write!(w.buf, "{wname}({})", rtmp.buf);
                    w.advance_cursor_to_end();
                    return;
                }
            }
            let child_bit = matches!(
                op,
                AstBinaryOp::BitAnd | AstBinaryOp::BitOr | AstBinaryOp::BitXor
            );
            let prec = rust_bin_prec(*op);
            let need_p = prec < min_prec;
            if need_p {
                w.push_str("(");
            }
            let sym = match op {
                AstBinaryOp::Add => "+",
                AstBinaryOp::Sub => "-",
                AstBinaryOp::Mul => "*",
                AstBinaryOp::BitAnd => "&",
                AstBinaryOp::BitOr => "|",
                _ => "^",
            };
            let r_prec = if matches!(op, AstBinaryOp::Sub) {
                prec.next()
            } else {
                prec
            };
            // Keep explicit parens around `+`/`-` inside `^`/`&`/`|` for instant readability.
            let child_min = |c: &AstExpr, base: RustPrec| -> RustPrec {
                if matches!(
                    op,
                    AstBinaryOp::BitXor | AstBinaryOp::BitOr | AstBinaryOp::BitAnd
                ) && matches!(
                    c.kind,
                    AstExprKind::Binary {
                        op: AstBinaryOp::Add | AstBinaryOp::Sub,
                        ..
                    }
                ) {
                    RustPrec::Mul
                } else {
                    base
                }
            };
            emit_rs_wrap_expr_hex(
                w,
                lhs,
                u_ty,
                bits,
                WrapEmitSpec {
                    min_prec: child_min(lhs, prec),
                    in_bitwise: child_bit,
                },
                ctx,
                depth + 1,
            );
            w.allow_break(2);
            let _ok = write!(w.buf, " {sym} ");
            w.advance_cursor_to_end();
            emit_rs_wrap_expr_hex(
                w,
                rhs,
                u_ty,
                bits,
                WrapEmitSpec {
                    min_prec: child_min(rhs, r_prec),
                    in_bitwise: child_bit,
                },
                ctx,
                depth + 1,
            );
            if need_p {
                w.push_str(")");
            }
        }
        AstExprKind::Binary {
            op: op @ (AstBinaryOp::Shl | AstBinaryOp::Shr),
            lhs,
            rhs,
        } if matches!(rhs.kind, AstExprKind::IntLit(k) if k < u128::from(bits))
            && rs_types_same(&shift_lhs_ty(lhs, rhs, &e.ty, ctx), u_ty)
            && expr_contains_wrap_var(lhs, &ctx.meta.wrap_vars, ctx.env, u_ty, 0) =>
        {
            let AstExprKind::IntLit(k) = rhs.kind else {
                return;
            };
            let prec = RustPrec::Shift;
            let need_p = prec < min_prec;
            if need_p {
                w.push_str("(");
            }
            emit_rs_wrap_expr(w, lhs, u_ty, bits, prec, ctx, depth + 1);
            let sym = if *op == AstBinaryOp::Shl { "<<" } else { ">>" };
            let _ok = write!(w.buf, " {sym} {k}");
            w.advance_cursor_to_end();
            if need_p {
                w.push_str(")");
            }
        }
        AstExprKind::Unary {
            op: AstUnaryOp::BitNot,
            arg,
        } if rs_types_same(&ctx.effective_ty(arg), u_ty)
            && expr_contains_wrap_var(arg, &ctx.meta.wrap_vars, ctx.env, u_ty, 0) =>
        {
            w.push_str("!");
            emit_rs_wrap_expr(w, arg, u_ty, bits, RustPrec::Unary, ctx, depth + 1);
        }
        _ => {
            let _ok = write!(w.buf, "{wname}(");
            w.advance_cursor_to_end();
            emit_rs_top_coerced(w, e, u_ty, ctx, depth + 1);
            w.push_str(")");
        }
    }
}
