// SPDX-License-Identifier: MIT OR Apache-2.0
//! Readable-mode (`!exact_wrapping`) structured [`RsStmt`] control-flow polish:
//! 1. Prune proven-dead `if` branches using dominating pure non-float conditions and exact
//!    straight-line integer constants (never dropping side effects; preserving `VarDecl` scope).
//! 2. Replace duplicated post-loop terminating exit tails inside a loop with `break 'lbl` / `break`.
//! 3. Deduplicate a guarded loop-header copy preceding a loop when the guard is pure, non-float,
//!    and loop-invariant (rotating `if c { A } 'l: loop { B; if c { A' } C }` into
//!    `'l: loop { if c { A'' } B; if !c { C } }`).
//! 4. Collapse redundant `'a: loop { 'b: loop { ... } }` and unused `LabeledBlock`s.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstType, AstUnaryOp, AstVar};
pub(crate) fn expr_struct_eq(a: &AstExpr, b: &AstExpr) -> bool {
    crate::ast_struct_opt::expr_struct_eq(a, b, 0)
}
use crate::display_refine::for_each_child_expr;
use crate::print_rs::{PrintRsOptions, is_rs_int, is_rs_ptr, is_rs_usize, rs_int_bits_signed};
use crate::rust_goto_lower::RsStmt;
use crate::rust_stmt_opt::rs_within_depth;

const MAX_CF_DEPTH: usize = 64;
const MAX_EXPR_DEPTH: usize = 32;
const MAX_TAIL_STMTS: usize = 8;
const MAX_ACTIVE_CONDS: usize = 24;

#[derive(Clone, Copy, PartialEq, Eq)]
struct ConstInt {
    val: u128,
    bits: u16,
    signed: bool,
}

#[derive(Clone)]
struct CondFact {
    expr: AstExpr,
    truth: bool,
    vars: BTreeSet<String>,
}

#[derive(Clone, Default)]
struct PruneState {
    conds: Vec<CondFact>,
    consts: BTreeMap<String, ConstInt>,
}

impl PruneState {
    fn kill_var(&mut self, name: &str) {
        self.consts.remove(name);
        self.conds.retain(|f| !f.vars.contains(name));
    }

    fn kill_all(&mut self, names: &BTreeSet<String>) {
        for n in names {
            self.kill_var(n);
        }
    }

    fn clear(&mut self) {
        self.conds.clear();
        self.consts.clear();
    }

    fn add_cond(&mut self, expr: &AstExpr, truth: bool, vars: BTreeSet<String>) {
        if self.conds.len() >= MAX_ACTIVE_CONDS {
            return;
        }
        if self.conds.iter().any(|f| expr_struct_eq(&f.expr, expr)) {
            return;
        }
        self.conds.push(CondFact {
            expr: expr.clone(),
            truth,
            vars,
        });
    }

    fn join(a: &Self, b: &Self) -> Self {
        let mut out = Self::default();
        for (k, av) in &a.consts {
            if b.consts.get(k) == Some(av) {
                out.consts.insert(k.clone(), *av);
            }
        }
        for af in &a.conds {
            if b.conds
                .iter()
                .any(|bf| bf.truth == af.truth && expr_struct_eq(&bf.expr, &af.expr))
            {
                out.conds.push(af.clone());
            }
        }
        out
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct CfIntSpec {
    bits: u16,
    signed: bool,
}

pub(crate) struct CfCtx<'a> {
    pub(crate) env: &'a BTreeMap<String, AstType>,
    pub(crate) addr_taken: &'a BTreeSet<String>,
    safe_vars: BTreeSet<String>,
    opts: &'a PrintRsOptions,
    ret_ty: &'a AstType,
}

impl CfCtx<'_> {
    fn int_spec(&self, ty: &AstType) -> Option<CfIntSpec> {
        if !is_rs_int(ty) || is_rs_ptr(ty) {
            return None;
        }
        if is_rs_usize(ty) {
            return matches!(self.opts.ptr_bits, 32 | 64).then_some(CfIntSpec {
                bits: self.opts.ptr_bits,
                signed: false,
            });
        }
        let (b, s) = rs_int_bits_signed(ty);
        (b <= 64).then_some(CfIntSpec { bits: b, signed: s })
    }

    fn bin_op_ty(
        &self,
        op: AstBinaryOp,
        lhs: &AstExpr,
        rhs: &AstExpr,
        res_ty: &AstType,
    ) -> AstType {
        let empty = BTreeSet::new();
        let ranges = crate::print_rs_bounds::RsRangeState::default();
        let meta = crate::print_rs_w12::RsReadableMeta::default();
        let rctx = crate::print_rs::RsCtx {
            opts: self.opts,
            env: self.env,
            ret_ty: self.ret_ty,
            mutated: &empty,
            addr_taken: self.addr_taken,
            ranges: &ranges,
            meta: &meta,
        };
        if matches!(op, AstBinaryOp::Shl | AstBinaryOp::Shr) {
            crate::print_rs_expr::shift_lhs_ty(lhs, rhs, res_ty, &rctx)
        } else {
            crate::print_rs_expr::common_bin_ty(lhs, rhs, res_ty, &rctx)
        }
    }
}

/// Run readable-mode structured control-flow polish on `stmts`.
pub(crate) fn polish_readable_rs_cf(
    func: &AstFunc,
    opts: &PrintRsOptions,
    hoisted: &[AstVar],
    stmts: &mut Vec<RsStmt>,
    env: &BTreeMap<String, AstType>,
    addr_taken: &BTreeSet<String>,
) {
    if opts.exact_wrapping || !rs_within_depth(stmts, 0) || has_state_machine(stmts, 0) {
        return;
    }
    let safe_vars = collect_safe_vars(func, opts, hoisted, stmts, addr_taken);
    let ctx = CfCtx {
        env,
        addr_taken,
        safe_vars,
        opts,
        ret_ty: &func.ret_ty,
    };
    let mut init = PruneState::default();
    for l in hoisted {
        if ctx.safe_vars.contains(&l.name)
            && let Some(sp) = ctx.int_spec(&l.ty)
        {
            init.consts.insert(
                l.name.clone(),
                ConstInt {
                    val: 0,
                    bits: sp.bits,
                    signed: sp.signed,
                },
            );
        }
    }
    let _fall = prune_seq(stmts, init, &ctx, 0);
    fold_rs_loop_exit_tails(stmts, addr_taken, 0);
    crate::rust_cf_rotate::dedup_guarded_loop_headers(stmts, &ctx, 0);
    crate::rust_cf_rotate::cleanup_labels_and_loops(stmts, None, 0);
}

fn collect_safe_vars(
    func: &AstFunc,
    opts: &PrintRsOptions,
    hoisted: &[AstVar],
    stmts: &[RsStmt],
    addr_taken: &BTreeSet<String>,
) -> BTreeSet<String> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for p in &func.params {
        *counts.entry(p.name.clone()).or_insert(0) += 1;
    }
    for l in hoisted {
        *counts.entry(l.name.clone()).or_insert(0) += 1;
    }
    let mut raw_texts = Vec::new();
    let mut overflow = false;
    count_rs_decls(stmts, &mut counts, &mut raw_texts, &mut overflow, 0);
    if overflow {
        return BTreeSet::new();
    }
    counts
        .into_iter()
        .filter(|(n, c)| {
            *c == 1
                && !addr_taken.contains(n)
                && !opts.mut_statics.contains(n)
                && !opts.const_statics.contains(n)
                && !opts.global_tys.contains_key(n)
                && !raw_texts.iter().any(|r| r.contains(n.as_str()))
        })
        .map(|(n, _)| n)
        .collect()
}

fn count_rs_decls(
    stmts: &[RsStmt],
    counts: &mut BTreeMap<String, usize>,
    raws: &mut Vec<String>,
    overflow: &mut bool,
    d: usize,
) {
    if *overflow || d > MAX_CF_DEPTH {
        *overflow = true;
        return;
    }
    for s in stmts {
        match s {
            RsStmt::VarDecl { var, init } => {
                *counts.entry(var.name.clone()).or_insert(0) += 1;
                if let Some(e) = init {
                    collect_raws(e, raws, overflow, 0);
                }
            }
            RsStmt::ForRange {
                var,
                start,
                end,
                body,
                ..
            } => {
                *counts.entry(var.name.clone()).or_insert(0) += 1;
                collect_raws(start, raws, overflow, 0);
                collect_raws(end, raws, overflow, 0);
                count_rs_decls(body, counts, raws, overflow, d + 1);
            }
            RsStmt::Expr(e) | RsStmt::Return(Some(e)) => collect_raws(e, raws, overflow, 0),
            RsStmt::Assign { lhs, rhs } => {
                collect_raws(lhs, raws, overflow, 0);
                collect_raws(rhs, raws, overflow, 0);
            }
            RsStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_raws(cond, raws, overflow, 0);
                count_rs_decls(then_body, counts, raws, overflow, d + 1);
                if let Some(eb) = else_body {
                    count_rs_decls(eb, counts, raws, overflow, d + 1);
                }
            }
            RsStmt::While { cond, body } | RsStmt::DoWhile { body, cond } => {
                collect_raws(cond, raws, overflow, 0);
                count_rs_decls(body, counts, raws, overflow, d + 1);
            }
            RsStmt::Block(b)
            | RsStmt::LabeledBlock { body: b, .. }
            | RsStmt::LabeledLoop { body: b, .. } => {
                count_rs_decls(b, counts, raws, overflow, d + 1);
            }
            RsStmt::Switch {
                selector,
                arms,
                default,
            } => {
                collect_raws(selector, raws, overflow, 0);
                for (_, b) in arms {
                    count_rs_decls(b, counts, raws, overflow, d + 1);
                }
                if let Some(df) = default {
                    count_rs_decls(df, counts, raws, overflow, d + 1);
                }
            }
            _ => {}
        }
    }
}

pub(crate) fn collect_raws(e: &AstExpr, out: &mut Vec<String>, overflow: &mut bool, d: usize) {
    if *overflow || d > MAX_EXPR_DEPTH {
        *overflow = true;
        return;
    }
    if let AstExprKind::Raw(s) = &e.kind {
        out.push(s.clone());
    }
    for_each_child_expr(e, &mut |c| collect_raws(c, out, overflow, d + 1));
}

fn has_state_machine(stmts: &[RsStmt], d: usize) -> bool {
    if d > MAX_CF_DEPTH {
        return true;
    }
    stmts.iter().any(|s| match s {
        RsStmt::StateMachine { .. } => true,
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => {
            has_state_machine(then_body, d + 1)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| has_state_machine(eb, d + 1))
        }
        RsStmt::While { body, .. }
        | RsStmt::DoWhile { body, .. }
        | RsStmt::ForRange { body, .. }
        | RsStmt::Block(body)
        | RsStmt::LabeledBlock { body, .. }
        | RsStmt::LabeledLoop { body, .. } => has_state_machine(body, d + 1),
        RsStmt::Switch { arms, default, .. } => {
            arms.iter().any(|(_, b)| has_state_machine(b, d + 1))
                || default
                    .as_deref()
                    .is_some_and(|df| has_state_machine(df, d + 1))
        }
        _ => false,
    })
}

// ---------------------------------------------------------------------------
// 1. Dominating-condition & exact-constant dead-branch pruning
// ---------------------------------------------------------------------------

pub(crate) fn is_strict_pure_nonfloat(
    e: &AstExpr,
    ctx: &CfCtx<'_>,
    vars: &mut BTreeSet<String>,
    d: usize,
) -> bool {
    if d > MAX_EXPR_DEPTH || matches!(e.ty, AstType::Float { .. }) {
        return false;
    }
    match &e.kind {
        AstExprKind::IntLit(_) | AstExprKind::BoolLit(_) => true,
        AstExprKind::Var(n) => {
            if !ctx.safe_vars.contains(n) {
                return false;
            }
            if ctx
                .env
                .get(n)
                .is_none_or(|t| matches!(t, AstType::Float { .. }))
            {
                return false;
            }
            vars.insert(n.clone());
            true
        }
        AstExprKind::Cast { target, expr } => {
            !matches!(target, AstType::Float { .. })
                && is_strict_pure_nonfloat(expr, ctx, vars, d + 1)
        }
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot | AstUnaryOp::BitNot | AstUnaryOp::Neg,
            arg,
        } => is_strict_pure_nonfloat(arg, ctx, vars, d + 1),
        AstExprKind::Binary {
            op: AstBinaryOp::Div | AstBinaryOp::Rem,
            ..
        } => false,
        AstExprKind::Binary { lhs, rhs, .. } => {
            is_strict_pure_nonfloat(lhs, ctx, vars, d + 1)
                && is_strict_pure_nonfloat(rhs, ctx, vars, d + 1)
        }
        _ => false,
    }
}

/// Evaluate `e` coerced to `expected`, matching `emit_rs_coerced_hex` (a direct `IntLit(v)` is
/// masked directly to `expected`'s width without sign-extending from a narrower `e.ty`).
fn eval_const_coerced(
    e: &AstExpr,
    expected: &AstType,
    st: &PruneState,
    ctx: &CfCtx<'_>,
    d: usize,
) -> Option<ConstInt> {
    if d > MAX_EXPR_DEPTH {
        return None;
    }
    let ts = ctx.int_spec(expected)?;
    if let AstExprKind::IntLit(v) = e.kind {
        return Some(ConstInt {
            val: v & gndli_ir::bit_mask(ts.bits),
            bits: ts.bits,
            signed: ts.signed,
        });
    }
    let iv = eval_const_int(e, st, ctx, d + 1)?;
    let ext = if ts.bits > iv.bits && iv.signed {
        gndli_ir::sext_u128(iv.val, iv.bits) as u128
    } else {
        iv.val
    };
    Some(ConstInt {
        val: ext & gndli_ir::bit_mask(ts.bits),
        bits: ts.bits,
        signed: ts.signed,
    })
}

fn eval_const_int(e: &AstExpr, st: &PruneState, ctx: &CfCtx<'_>, d: usize) -> Option<ConstInt> {
    if d > MAX_EXPR_DEPTH {
        return None;
    }
    match &e.kind {
        AstExprKind::IntLit(v) => {
            let sp = ctx.int_spec(&e.ty)?;
            Some(ConstInt {
                val: *v & gndli_ir::bit_mask(sp.bits),
                bits: sp.bits,
                signed: sp.signed,
            })
        }
        AstExprKind::Var(n) => st.consts.get(n).copied(),
        AstExprKind::Cast { target, expr } => eval_const_coerced(expr, target, st, ctx, d + 1),
        AstExprKind::Binary { op, lhs, rhs } => {
            if matches!(op, AstBinaryOp::Shl | AstBinaryOp::Shr) {
                if let AstExprKind::IntLit(k) = rhs.kind
                    && k >= 128
                {
                    return None;
                }
                let op_ty = ctx.bin_op_ty(*op, lhs, rhs, &e.ty);
                let sp = ctx.int_spec(&op_ty)?;
                let lv = eval_const_coerced(lhs, &op_ty, st, ctx, d + 1)?;
                let sh = match rhs.kind {
                    AstExprKind::IntLit(k) => k,
                    _ => {
                        let rv = eval_const_coerced(rhs, &AstType::uint(32), st, ctx, d + 1)?;
                        rv.val
                    }
                };
                if sh >= u128::from(sp.bits) {
                    return None;
                }
                let mask = gndli_ir::bit_mask(sp.bits);
                let out = if *op == AstBinaryOp::Shl {
                    (lv.val << (sh as u32)) & mask
                } else if sp.signed {
                    (gndli_ir::sext_u128(lv.val, sp.bits) >> (sh as u32)) as u128 & mask
                } else {
                    lv.val >> (sh as u32)
                };
                return Some(ConstInt {
                    val: out,
                    bits: sp.bits,
                    signed: sp.signed,
                });
            }
            let op_ty = ctx.bin_op_ty(*op, lhs, rhs, &e.ty);
            let sp = ctx.int_spec(&op_ty)?;
            let a = eval_const_coerced(lhs, &op_ty, st, ctx, d + 1)?.val;
            let b = eval_const_coerced(rhs, &op_ty, st, ctx, d + 1)?.val;
            let mask = gndli_ir::bit_mask(sp.bits);
            let out = match op {
                AstBinaryOp::Add => a.wrapping_add(b) & mask,
                AstBinaryOp::Sub => a.wrapping_sub(b) & mask,
                AstBinaryOp::Mul => a.wrapping_mul(b) & mask,
                AstBinaryOp::BitAnd => a & b,
                AstBinaryOp::BitOr => a | b,
                AstBinaryOp::BitXor => a ^ b,
                _ => return None,
            };
            Some(ConstInt {
                val: out,
                bits: sp.bits,
                signed: sp.signed,
            })
        }
        _ => None,
    }
}

fn eval_const_bool(e: &AstExpr, st: &PruneState, ctx: &CfCtx<'_>, d: usize) -> Option<bool> {
    if d > MAX_EXPR_DEPTH {
        return None;
    }
    match &e.kind {
        AstExprKind::BoolLit(b) => Some(*b),
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            arg,
        } => eval_const_bool(arg, st, ctx, d + 1).map(|b| !b),
        AstExprKind::Binary { op, lhs, rhs }
            if matches!(
                op,
                AstBinaryOp::Eq
                    | AstBinaryOp::Ne
                    | AstBinaryOp::Lt
                    | AstBinaryOp::Le
                    | AstBinaryOp::Gt
                    | AstBinaryOp::Ge
            ) =>
        {
            let cmp_ty = ctx.bin_op_ty(*op, lhs, rhs, &AstType::Bool);
            let sp = ctx.int_spec(&cmp_ty)?;
            let a = eval_const_coerced(lhs, &cmp_ty, st, ctx, d + 1)?.val;
            let b = eval_const_coerced(rhs, &cmp_ty, st, ctx, d + 1)?.val;
            if sp.signed {
                let sa = gndli_ir::sext_u128(a, sp.bits);
                let sb = gndli_ir::sext_u128(b, sp.bits);
                Some(match op {
                    AstBinaryOp::Eq => sa == sb,
                    AstBinaryOp::Ne => sa != sb,
                    AstBinaryOp::Lt => sa < sb,
                    AstBinaryOp::Le => sa <= sb,
                    AstBinaryOp::Gt => sa > sb,
                    _ => sa >= sb,
                })
            } else {
                Some(match op {
                    AstBinaryOp::Eq => a == b,
                    AstBinaryOp::Ne => a != b,
                    AstBinaryOp::Lt => a < b,
                    AstBinaryOp::Le => a <= b,
                    AstBinaryOp::Gt => a > b,
                    _ => a >= b,
                })
            }
        }
        _ => eval_const_int(e, st, ctx, d + 1).map(|c| c.val != 0),
    }
}

fn lookup_cond(cond: &AstExpr, st: &PruneState, ctx: &CfCtx<'_>) -> Option<bool> {
    for f in &st.conds {
        if expr_struct_eq(&f.expr, cond) {
            return Some(f.truth);
        }
        if let AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            arg,
        } = &cond.kind
            && expr_struct_eq(&f.expr, arg)
        {
            return Some(!f.truth);
        }
        if let AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            arg,
        } = &f.expr.kind
            && expr_struct_eq(arg, cond)
        {
            return Some(!f.truth);
        }
    }
    eval_const_bool(cond, st, ctx, 0)
}

pub(crate) fn has_top_vardecl(stmts: &[RsStmt]) -> bool {
    stmts.iter().any(|s| matches!(s, RsStmt::VarDecl { .. }))
}

/// Returns `Some(out_state)` if control can fall through, `None` if it unconditionally terminates.
fn prune_seq(
    stmts: &mut Vec<RsStmt>,
    mut st: PruneState,
    ctx: &CfCtx<'_>,
    d: usize,
) -> Option<PruneState> {
    if d > MAX_CF_DEPTH {
        return Some(PruneState::default());
    }
    let old = core::mem::take(stmts);
    let mut out = Vec::with_capacity(old.len());
    let mut alive = true;
    for stmt in old {
        if !alive {
            break;
        }
        match stmt {
            RsStmt::VarDecl { var, init } => {
                let cv = init
                    .as_ref()
                    .filter(|_| ctx.safe_vars.contains(&var.name))
                    .and_then(|e| eval_const_coerced(e, &var.ty, &st, ctx, 0));
                st.kill_var(&var.name);
                if let Some(c) = cv {
                    st.consts.insert(var.name.clone(), c);
                }
                out.push(RsStmt::VarDecl { var, init });
            }
            RsStmt::Assign { lhs, rhs } => {
                if let AstExprKind::Var(n) = &lhs.kind {
                    let cv = if ctx.safe_vars.contains(n)
                        && let Some(ty) = ctx.env.get(n)
                    {
                        eval_const_coerced(&rhs, ty, &st, ctx, 0)
                    } else {
                        None
                    };
                    st.kill_var(n);
                    if let Some(c) = cv {
                        st.consts.insert(n.clone(), c);
                    }
                }
                out.push(RsStmt::Assign { lhs, rhs });
            }
            RsStmt::If {
                cond,
                mut then_body,
                mut else_body,
            } => {
                let mut cvars = BTreeSet::new();
                let pure = is_strict_pure_nonfloat(&cond, ctx, &mut cvars, 0);
                if pure && let Some(val) = lookup_cond(&cond, &st, ctx) {
                    let mut chosen = if val {
                        then_body
                    } else {
                        else_body.unwrap_or_default()
                    };
                    let res = prune_seq(&mut chosen, st.clone(), ctx, d + 1);
                    if !chosen.is_empty() {
                        if has_top_vardecl(&chosen) {
                            out.push(RsStmt::Block(chosen));
                        } else {
                            out.extend(chosen);
                        }
                    }
                    match res {
                        Some(ns) => st = ns,
                        None => alive = false,
                    }
                    continue;
                }
                let mut t_st = st.clone();
                let mut e_st = st.clone();
                if pure {
                    t_st.add_cond(&cond, true, cvars.clone());
                    e_st.add_cond(&cond, false, cvars);
                }
                let t_out = prune_seq(&mut then_body, t_st, ctx, d + 1);
                let e_out = match &mut else_body {
                    Some(eb) => prune_seq(eb, e_st, ctx, d + 1),
                    None => Some(e_st),
                };
                if else_body.as_ref().is_some_and(Vec::is_empty) {
                    else_body = None;
                }
                out.push(RsStmt::If {
                    cond,
                    then_body,
                    else_body,
                });
                match (t_out, e_out) {
                    (Some(a), Some(b)) => st = PruneState::join(&a, &b),
                    (Some(a), None) | (None, Some(a)) => st = a,
                    (None, None) => alive = false,
                }
            }
            RsStmt::Block(mut b) => {
                let res = prune_seq(&mut b, st.clone(), ctx, d + 1);
                out.push(RsStmt::Block(b));
                match res {
                    Some(ns) => st = ns,
                    None => alive = false,
                }
            }
            RsStmt::LabeledBlock { label, mut body } => {
                let mods = crate::print_rs_prec::collect_mutated_rs_vars(&body, ctx.env);
                let _res = prune_seq(&mut body, st.clone(), ctx, d + 1);
                // Early `break 'label` may exit before later writes, so kill all vars mutated
                // anywhere inside `body` (keeping facts on untouched vars).
                st.kill_all(&mods);
                out.push(RsStmt::LabeledBlock { label, body });
            }
            RsStmt::While { cond, mut body } => {
                let mods = crate::print_rs_prec::collect_mutated_rs_vars(&body, ctx.env);
                st.kill_all(&mods);
                let mut b_st = st.clone();
                let mut cvars = BTreeSet::new();
                if is_strict_pure_nonfloat(&cond, ctx, &mut cvars, 0) {
                    b_st.add_cond(&cond, true, cvars);
                }
                let _res = prune_seq(&mut body, b_st, ctx, d + 1);
                out.push(RsStmt::While { cond, body });
            }
            RsStmt::DoWhile { mut body, cond } => {
                let mods = crate::print_rs_prec::collect_mutated_rs_vars(&body, ctx.env);
                st.kill_all(&mods);
                let _res = prune_seq(&mut body, st.clone(), ctx, d + 1);
                out.push(RsStmt::DoWhile { body, cond });
            }
            RsStmt::LabeledLoop { label, mut body } => {
                let mods = crate::print_rs_prec::collect_mutated_rs_vars(&body, ctx.env);
                st.kill_all(&mods);
                let _res = prune_seq(&mut body, st.clone(), ctx, d + 1);
                out.push(RsStmt::LabeledLoop { label, body });
            }
            RsStmt::ForRange {
                var,
                start,
                end,
                inclusive,
                mut body,
            } => {
                let mut mods = crate::print_rs_prec::collect_mutated_rs_vars(&body, ctx.env);
                mods.insert(var.name.clone());
                st.kill_all(&mods);
                let _res = prune_seq(&mut body, st.clone(), ctx, d + 1);
                out.push(RsStmt::ForRange {
                    var,
                    start,
                    end,
                    inclusive,
                    body,
                });
            }
            RsStmt::Switch {
                selector,
                mut arms,
                mut default,
            } => {
                let mut mods = BTreeSet::new();
                for (_, b) in &mut arms {
                    mods.extend(crate::print_rs_prec::collect_mutated_rs_vars(b, ctx.env));
                    let _res = prune_seq(b, st.clone(), ctx, d + 1);
                }
                if let Some(df) = &mut default {
                    mods.extend(crate::print_rs_prec::collect_mutated_rs_vars(df, ctx.env));
                    let _res = prune_seq(df, st.clone(), ctx, d + 1);
                }
                st.kill_all(&mods);
                out.push(RsStmt::Switch {
                    selector,
                    arms,
                    default,
                });
            }
            RsStmt::Return(_)
            | RsStmt::Break(_)
            | RsStmt::Continue(_)
            | RsStmt::BreakStateMachine
            | RsStmt::SetStateContinue(_) => {
                out.push(stmt);
                alive = false;
            }
            RsStmt::StateMachine { .. } => {
                st.clear();
                out.push(stmt);
            }
            RsStmt::Expr(_) | RsStmt::Comment(_) => out.push(stmt),
        }
    }
    *stmts = out;
    alive.then_some(st)
}

// ---------------------------------------------------------------------------
// 2. Duplicated post-loop terminating tail -> `break 'lbl` / `break`
// ---------------------------------------------------------------------------

fn fold_rs_loop_exit_tails(stmts: &mut [RsStmt], addr_taken: &BTreeSet<String>, d: usize) {
    if d > MAX_CF_DEPTH {
        return;
    }
    for s in stmts.iter_mut() {
        match s {
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                fold_rs_loop_exit_tails(then_body, addr_taken, d + 1);
                if let Some(eb) = else_body {
                    fold_rs_loop_exit_tails(eb, addr_taken, d + 1);
                }
            }
            RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::ForRange { body, .. }
            | RsStmt::Block(body)
            | RsStmt::LabeledBlock { body, .. }
            | RsStmt::LabeledLoop { body, .. } => {
                fold_rs_loop_exit_tails(body, addr_taken, d + 1);
            }
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms {
                    fold_rs_loop_exit_tails(b, addr_taken, d + 1);
                }
                if let Some(df) = default {
                    fold_rs_loop_exit_tails(df, addr_taken, d + 1);
                }
            }
            _ => {}
        }
    }
    let n = stmts.len();
    for i in 0..n.saturating_sub(1) {
        let is_loop = matches!(
            stmts[i],
            RsStmt::LabeledLoop { .. } | RsStmt::While { .. } | RsStmt::DoWhile { .. }
        );
        if !is_loop {
            continue;
        }
        let (head, tail) = stmts.split_at_mut(i + 1);
        if tail.len() < 2 || tail.len() > MAX_TAIL_STMTS || !is_simple_rs_return_tail(tail) {
            continue;
        }
        let mut tvars = BTreeSet::new();
        if !tail
            .iter()
            .all(|ts| crate::rust_cf_rotate::collect_rs_stmt_vars(ts, &mut tvars, 0))
        {
            continue;
        }
        let (lbl, body) = match &mut head[i] {
            RsStmt::LabeledLoop { label, body } => (Some(label.clone()), body),
            RsStmt::While { body, .. } | RsStmt::DoWhile { body, .. } => (None, body),
            _ => continue,
        };
        if crate::rust_cf_rotate::rs_declares_any(body, &tvars, 0)
            || crate::rust_cf_rotate::rs_declares_any(body, addr_taken, 0)
        {
            continue;
        }
        replace_rs_tail(body, tail, lbl.as_deref(), false, 0);
    }
}

fn is_simple_rs_return_tail(tail: &[RsStmt]) -> bool {
    matches!(tail.last(), Some(RsStmt::Return(_)))
        && tail.iter().all(|s| {
            matches!(
                s,
                RsStmt::Expr(_) | RsStmt::Assign { .. } | RsStmt::Return(_)
            ) && !crate::rust_cf_rotate::rs_stmt_has_raw(s)
        })
}

fn replace_rs_tail(
    stmts: &mut Vec<RsStmt>,
    tail: &[RsStmt],
    lbl: Option<&str>,
    in_inner: bool,
    d: usize,
) {
    if d > MAX_CF_DEPTH {
        return;
    }
    for s in stmts.iter_mut() {
        match s {
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                replace_rs_tail(then_body, tail, lbl, in_inner, d + 1);
                if let Some(eb) = else_body {
                    replace_rs_tail(eb, tail, lbl, in_inner, d + 1);
                }
            }
            RsStmt::Block(b) => replace_rs_tail(b, tail, lbl, in_inner, d + 1),
            RsStmt::LabeledBlock { label, body } if lbl != Some(label.as_str()) => {
                replace_rs_tail(body, tail, lbl, in_inner, d + 1);
            }
            RsStmt::LabeledLoop { label, body } if lbl.is_some() && lbl != Some(label.as_str()) => {
                replace_rs_tail(body, tail, lbl, true, d + 1);
            }
            RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::ForRange { body, .. }
                if lbl.is_some() =>
            {
                replace_rs_tail(body, tail, lbl, true, d + 1);
            }
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms {
                    replace_rs_tail(b, tail, lbl, in_inner, d + 1);
                }
                if let Some(df) = default {
                    replace_rs_tail(df, tail, lbl, in_inner, d + 1);
                }
            }
            _ => {}
        }
    }
    if in_inner && lbl.is_none() {
        return;
    }
    let tl = tail.len();
    if stmts.len() >= tl
        && crate::rust_cf_rotate::rs_slices_eq_mapped(&stmts[stmts.len() - tl..], tail, None, 0)
    {
        stmts.truncate(stmts.len() - tl);
        stmts.push(RsStmt::Break(lbl.map(str::to_string)));
    }
}
