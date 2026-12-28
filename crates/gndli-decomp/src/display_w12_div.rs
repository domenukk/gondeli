// SPDX-License-Identifier: MIT OR Apache-2.0
//! Display-only signed magic-multiplier division, signed divide-by-two, remainder (`x - (x / d) * d`),
//! UB-free widened signed left-shift (`x << k` -> `x * 2^k`), and narrowing literal-ternary folds.
//!
//! Runs strictly on the display AST clone (leaving `out.ast` untouched for compilable TU export).
//! Reuses [`gndli_ir::verify_signed_magic`] for exact two's-complement soundness across all inputs.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{FastMap, FastSet};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, MAX_AST_DEPTH,
};
use crate::display_ptr_opt::ast_within_depth;
use crate::display_refine::for_each_child_expr_mut;
use crate::display_type_opt::collect_consistent_env;

const MAX_CAST_PEEL: usize = 6;
const MAX_WIDEN_SHL: u128 = 3;
const MAX_MAGIC_WIDTH: u16 = 32;
const MAX_INT_WIDTH: u16 = 64;
const MIN_TERN_FOLD_BITS: u16 = 32;

#[derive(Clone, Debug)]
struct DivFact {
    dividend: String,
    divisor: u128,
    bits: u16,
    signed: bool,
}

#[derive(Clone, Debug)]
struct BitAlias {
    root: String,
    bits: u16,
}

#[derive(Default)]
struct BlockFacts {
    /// Same-width two's-complement bit-pattern alias (`u32 y = x_i32`).
    aliases: BTreeMap<String, BitAlias>,
    /// `q = x / d` (exact truncated division, `d >= 2`).
    divs: BTreeMap<String, DivFact>,
    /// `m = (x / d) * d` (remains valid even if `q` is later reassigned, as long as `x` and `m`
    /// are not reassigned).
    muls: BTreeMap<String, DivFact>,
}

impl BlockFacts {
    fn clear(&mut self) {
        self.aliases.clear();
        self.divs.clear();
        self.muls.clear();
    }

    fn kill(&mut self, name: &str) {
        self.aliases.remove(name);
        self.aliases.retain(|_, a| a.root != name);
        self.divs.remove(name);
        self.divs.retain(|_, f| f.dividend != name);
        self.muls.remove(name);
        self.muls.retain(|_, f| f.dividend != name);
    }

    fn resolve_root<'a>(&'a self, name: &'a str, bits: u16) -> &'a str {
        if let Some(a) = self.aliases.get(name)
            && a.bits == bits
        {
            a.root.as_str()
        } else {
            name
        }
    }
}

struct DivCtx<'a> {
    cenv: &'a FastMap<String, AstType>,
    decl_counts: &'a FastMap<String, usize>,
    addr_taken: &'a FastSet<String>,
}

impl DivCtx<'_> {
    fn is_safe_var(&self, name: &str) -> bool {
        self.decl_counts.get(name).copied() == Some(1)
            && !self.addr_taken.contains(name)
            && self.cenv.contains_key(name)
    }

    fn exact_int_ty(&self, e: &AstExpr) -> Option<IntSpec> {
        let ty = match &e.kind {
            AstExprKind::Var(n) => self.cenv.get(n).filter(|t| *t == &e.ty)?,
            _ => &e.ty,
        };
        int_spec(ty)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct IntSpec {
    bits: u16,
    signed: bool,
}

fn int_spec(ty: &AstType) -> Option<IntSpec> {
    match ty {
        AstType::Int { bits, signed } if matches!(*bits, 8 | 16 | 32 | 64) => Some(IntSpec {
            bits: *bits,
            signed: *signed,
        }),
        _ => None,
    }
}

/// Run display-only division, remainder, widened signed shift, and literal-ternary folds.
pub(crate) fn run_display_div_and_lit_opts(func: &mut AstFunc) {
    if !ast_within_depth(&func.body) {
        return;
    }
    let cenv = collect_consistent_env(func);
    let decl_counts = crate::strip_goto_const::collect_decl_counts(func);
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let ctx = DivCtx {
        cenv: &cenv,
        decl_counts: &decl_counts,
        addr_taken: &addr_taken,
    };
    let mut orphaned_cands = BTreeSet::new();
    let ret_ty = func.ret_ty.clone();
    rewrite_block(&mut func.body, &ctx, &ret_ty, &mut orphaned_cands, 0);
    if !orphaned_cands.is_empty() {
        crate::display_w12_ptr::prune_orphaned_div_temps(
            func,
            &orphaned_cands,
            &cenv,
            &decl_counts,
            &addr_taken,
        );
    }
}

fn rewrite_block(
    stmts: &mut [AstStmt],
    ctx: &DivCtx<'_>,
    ret_ty: &AstType,
    orphaned: &mut BTreeSet<String>,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    let mut facts = BlockFacts::default();
    for s in stmts.iter_mut() {
        if crate::display_w12::stmts_have_raw(core::slice::from_ref(s), 0) {
            facts.clear();
            continue;
        }
        match &mut s.kind {
            AstStmtKind::Label(_) | AstStmtKind::Goto(_) => {
                facts.clear();
            }
            AstStmtKind::VarDecl { var, init } => {
                if let Some(rhs) = init {
                    rewrite_expr(rhs, &facts, ctx, orphaned, 0);
                    fold_ternary_lit_to_ty(rhs, &var.ty);
                    peel_redundant_div_sign_cast(rhs, &var.ty);
                }
                facts.kill(&var.name);
                if let Some(rhs) = init {
                    record_def(&var.name, &var.ty, rhs, &mut facts, ctx);
                }
            }
            AstStmtKind::Assign { lhs, rhs } => {
                rewrite_expr(lhs, &facts, ctx, orphaned, 0);
                rewrite_expr(rhs, &facts, ctx, orphaned, 0);
                let lhs_ty_ok = match &lhs.kind {
                    AstExprKind::Var(n) => ctx.cenv.get(n) == Some(&lhs.ty),
                    _ => true,
                };
                if lhs_ty_ok {
                    fold_ternary_lit_to_ty(rhs, &lhs.ty);
                    peel_redundant_div_sign_cast(rhs, &lhs.ty);
                }
                if let AstExprKind::Var(n) = &lhs.kind {
                    facts.kill(n);
                    record_def(n, &lhs.ty, rhs, &mut facts, ctx);
                }
            }
            AstStmtKind::Expr(e) => {
                rewrite_expr(e, &facts, ctx, orphaned, 0);
            }
            AstStmtKind::Return(Some(e)) => {
                rewrite_expr(e, &facts, ctx, orphaned, 0);
                fold_ternary_lit_to_ty(e, ret_ty);
                facts.clear();
            }
            AstStmtKind::Return(None) | AstStmtKind::Break | AstStmtKind::Continue => {
                facts.clear();
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                rewrite_expr(cond, &facts, ctx, orphaned, 0);
                rewrite_block(then_body, ctx, ret_ty, orphaned, depth + 1);
                if let Some(eb) = else_body {
                    rewrite_block(eb, ctx, ret_ty, orphaned, depth + 1);
                }
                // Conservative kill across branches (also handles interior labels/gotos).
                facts.clear();
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                facts.clear();
                rewrite_expr(cond, &facts, ctx, orphaned, 0);
                rewrite_block(body, ctx, ret_ty, orphaned, depth + 1);
                facts.clear();
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                facts.clear();
                if let Some(i) = init {
                    rewrite_block(core::slice::from_mut(i), ctx, ret_ty, orphaned, depth + 1);
                }
                if let Some(c) = cond {
                    rewrite_expr(c, &facts, ctx, orphaned, 0);
                }
                if let Some(st) = step {
                    rewrite_block(core::slice::from_mut(st), ctx, ret_ty, orphaned, depth + 1);
                }
                rewrite_block(body, ctx, ret_ty, orphaned, depth + 1);
                facts.clear();
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                rewrite_expr(selector, &facts, ctx, orphaned, 0);
                for a in arms {
                    rewrite_block(&mut a.body, ctx, ret_ty, orphaned, depth + 1);
                }
                if let Some(df) = default {
                    rewrite_block(df, ctx, ret_ty, orphaned, depth + 1);
                }
                facts.clear();
            }
            AstStmtKind::Block(inner) => {
                rewrite_block(inner, ctx, ret_ty, orphaned, depth + 1);
                facts.clear();
            }
            AstStmtKind::Comment(_) => {}
        }
    }
}

fn record_def(
    name: &str,
    dst_ty: &AstType,
    rhs: &AstExpr,
    facts: &mut BlockFacts,
    ctx: &DivCtx<'_>,
) {
    if !ctx.is_safe_var(name) || ctx.cenv.get(name) != Some(dst_ty) {
        return;
    }
    let Some(ds) = int_spec(dst_ty) else {
        return;
    };
    if let Some(src) = peel_same_width_var(rhs, ds.bits, ctx)
        && src != name
    {
        let root = facts.resolve_root(src, ds.bits).to_string();
        if root != name {
            facts.aliases.insert(
                name.to_string(),
                BitAlias {
                    root,
                    bits: ds.bits,
                },
            );
        }
        return;
    }
    if let Some(df) = match_div_fact(rhs, ds.bits, facts, ctx)
        && df.dividend != name
    {
        facts.divs.insert(name.to_string(), df);
        return;
    }
    if let Some(mf) = match_mul_of_div(rhs, ds.bits, facts, ctx)
        && mf.dividend != name
    {
        facts.muls.insert(name.to_string(), mf);
    }
}

/// Peel same-width (or non-narrowing when inspecting the low `bits` bits) integer casts to reach
/// a safe `Var` of exact width `bits`.
fn peel_same_width_var<'a>(e: &'a AstExpr, bits: u16, ctx: &DivCtx<'_>) -> Option<&'a str> {
    let mut cur = e;
    for _ in 0..MAX_CAST_PEEL {
        match &cur.kind {
            AstExprKind::Cast { target, expr: inn } => {
                let ts = int_spec(target)?;
                if ts.bits != bits {
                    return None;
                }
                cur = inn;
            }
            AstExprKind::Var(n) => {
                if !ctx.is_safe_var(n) {
                    return None;
                }
                let vs = ctx.exact_int_ty(cur)?;
                return (vs.bits == bits).then_some(n.as_str());
            }
            _ => return None,
        }
    }
    None
}

/// Peel casts that preserve the low `bits` bits when `cur` is a signed/unsigned `bits`-bit value.
fn peel_exact_width_casts(mut e: &AstExpr, bits: u16) -> &AstExpr {
    for _ in 0..MAX_CAST_PEEL {
        if let AstExprKind::Cast { target, expr: inn } = &e.kind
            && let Some(ts) = int_spec(target)
            && ts.bits == bits
            && int_spec(&inn.ty).is_some_and(|is_| is_.bits == bits)
        {
            e = inn;
        } else {
            break;
        }
    }
    e
}

fn match_div_fact(e: &AstExpr, bits: u16, facts: &BlockFacts, ctx: &DivCtx<'_>) -> Option<DivFact> {
    let p = peel_exact_width_casts(e, bits);
    let AstExprKind::Binary {
        op: AstBinaryOp::Div,
        lhs,
        rhs,
    } = &p.kind
    else {
        return None;
    };
    let ps = int_spec(&p.ty)?;
    let ls = ctx.exact_int_ty(lhs)?;
    let rs = int_spec(&rhs.ty)?;
    if ps.bits != bits || ls.bits != bits || rs.bits != bits {
        return None;
    }
    if ls.signed != ps.signed || rs.signed != ps.signed {
        return None;
    }
    let AstExprKind::IntLit(raw_d) = rhs.kind else {
        return None;
    };
    let d = raw_d & gndli_ir::bit_mask(bits);
    let max_d = if ps.signed {
        gndli_ir::bit_mask(bits - 1)
    } else {
        gndli_ir::bit_mask(bits)
    };
    if d < 2 || d > max_d {
        return None;
    }
    let vn = peel_same_width_var(lhs, bits, ctx)?;
    let root = facts.resolve_root(vn, bits).to_string();
    Some(DivFact {
        dividend: root,
        divisor: d,
        bits,
        signed: ps.signed,
    })
}

fn match_mul_of_div(
    e: &AstExpr,
    bits: u16,
    facts: &BlockFacts,
    ctx: &DivCtx<'_>,
) -> Option<DivFact> {
    let p = peel_exact_width_casts(e, bits);
    let AstExprKind::Binary {
        op: AstBinaryOp::Mul,
        lhs,
        rhs,
    } = &p.kind
    else {
        return None;
    };
    let ps = int_spec(&p.ty)?;
    if ps.bits != bits {
        return None;
    }
    let (q_e, k_e, k_raw) = match (&lhs.kind, &rhs.kind) {
        (_, AstExprKind::IntLit(k)) => (lhs.as_ref(), rhs.as_ref(), *k),
        (AstExprKind::IntLit(k), _) => (rhs.as_ref(), lhs.as_ref(), *k),
        _ => return None,
    };
    let ks = int_spec(&k_e.ty)?;
    if ks.bits > bits
        || k_raw > gndli_ir::bit_mask(ks.bits)
        || !crate::display_struct_stores::is_nonneg_int_mask_within(k_e, bits)
    {
        return None;
    }
    let k = k_raw;
    let df = if let Some(qn) = peel_same_width_var(q_e, bits, ctx)
        && let Some(f) = facts.divs.get(qn)
    {
        f.clone()
    } else {
        match_div_fact(q_e, bits, facts, ctx)?
    };
    // `(x / d) * d` never overflows `bits` (signed or unsigned) for `d >= 2` because
    // `|(x / d) * d| <= |x|`.
    (df.bits == bits && df.divisor == k).then_some(df)
}

fn rewrite_expr(
    e: &mut AstExpr,
    facts: &BlockFacts,
    ctx: &DivCtx<'_>,
    orphaned: &mut BTreeSet<String>,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for_each_child_expr_mut(e, &mut |c| {
        rewrite_expr(c, facts, ctx, orphaned, depth + 1);
    });
    if let Some(repl) = try_fold_signed_magic_div(e, facts, ctx, orphaned)
        .or_else(|| try_fold_signed_div_by_two(e, facts, ctx, orphaned))
        .or_else(|| try_fold_rem(e, facts, ctx, orphaned))
        .or_else(|| try_fold_widened_signed_shl(e, ctx))
        .or_else(|| try_fold_cast_ternary_lit(e))
    {
        *e = repl;
    }
}

fn wrap_if_signedness_differs(expr: AstExpr, orig_ty: &AstType) -> AstExpr {
    if expr.ty == *orig_ty {
        expr
    } else {
        let origin = expr.origin_addr;
        AstExpr::new(
            AstExprKind::Cast {
                target: orig_ty.clone(),
                expr: Box::new(expr),
            },
            orig_ty.clone(),
            origin,
        )
    }
}

fn peel_redundant_div_sign_cast(rhs: &mut AstExpr, dst_ty: &AstType) {
    if let AstExprKind::Cast { target, expr: inn } = &rhs.kind
        && inn.ty == *dst_ty
        && int_spec(target)
            .zip(int_spec(dst_ty))
            .is_some_and(|(a, b)| a.bits == b.bits)
        && matches!(
            inn.kind,
            AstExprKind::Binary {
                op: AstBinaryOp::Div | AstBinaryOp::Rem,
                ..
            }
        )
    {
        *rhs = (**inn).clone();
    }
}

fn make_typed_var_expr(
    root: &str,
    bits: u16,
    signed: bool,
    ctx: &DivCtx<'_>,
    origin: Option<gndli_core::Address>,
) -> Option<AstExpr> {
    let rty = ctx.cenv.get(root)?;
    let rs = int_spec(rty)?;
    if rs.bits != bits {
        return None;
    }
    let ve = AstExpr::var(root.to_string(), rty.clone(), origin);
    if rs.signed == signed {
        Some(ve)
    } else {
        let tty = AstType::Int { bits, signed };
        Some(AstExpr::new(
            AstExprKind::Cast {
                target: tty.clone(),
                expr: Box::new(ve),
            },
            tty,
            origin,
        ))
    }
}

/// Match an expression that yields the `2*w`-bit sign-extension of a `w`-bit safe variable.
/// Rejects any intermediate unsigned cast of width `w` (which would zero-extend instead of
/// sign-extend). Note: in both C11 and Rust, converting `iW` directly to `i(2W)` or `u(2W)`
/// sign-extends `iW` to `2W` bits.
fn match_sext_var_to_wide<'a>(e: &'a AstExpr, w: u16, ctx: &DivCtx<'_>) -> Option<&'a str> {
    let wide = w * 2;
    let mut cur = e;
    for _ in 0..MAX_CAST_PEEL {
        match &cur.kind {
            AstExprKind::Cast { target, expr: inn } => {
                let ts = int_spec(target)?;
                if ts.bits == wide {
                    let is_ = ctx.exact_int_ty(inn)?;
                    if is_.bits == wide {
                        cur = inn;
                        continue;
                    }
                    if is_.bits == w && is_.signed {
                        return peel_same_width_var(inn, w, ctx);
                    }
                    return None;
                }
                if ts.bits == w && ts.signed {
                    return peel_same_width_var(inn, w, ctx);
                }
                return None;
            }
            AstExprKind::Var(n) => {
                if !ctx.is_safe_var(n) {
                    return None;
                }
                let vs = ctx.exact_int_ty(cur)?;
                return (vs.bits == w && vs.signed).then_some(n.as_str());
            }
            _ => return None,
        }
    }
    None
}

struct HiMulMatch<'a> {
    var: &'a str,
    magic: u128,
    shift: u32,
}

fn match_hi_signed_mul<'a>(e: &'a AstExpr, w: u16, ctx: &DivCtx<'_>) -> Option<HiMulMatch<'a>> {
    let wide = w * 2;
    let mut cur = e;
    for _ in 0..MAX_CAST_PEEL {
        if let AstExprKind::Cast { target, expr: inn } = &cur.kind
            && let Some(ts) = int_spec(target)
            && (ts.bits == w || ts.bits == wide)
        {
            cur = inn;
        } else {
            break;
        }
    }
    let AstExprKind::Binary {
        op: AstBinaryOp::Shr,
        lhs: mul_e,
        rhs: sh_e,
    } = &cur.kind
    else {
        return None;
    };
    let AstExprKind::IntLit(sh_raw) = sh_e.kind else {
        return None;
    };
    let Ok(shift) = u32::try_from(sh_raw) else {
        return None;
    };
    let sh_spec = int_spec(&cur.ty)?;
    if sh_spec.bits != wide || shift < u32::from(w) || shift >= u32::from(wide) {
        return None;
    }
    let mul_lhs_spec = int_spec(&mul_e.ty)?;
    let mul_is_explicit_signed = matches!(
        &mul_e.kind,
        AstExprKind::Cast { target, .. } if int_spec(target) == Some(IntSpec { bits: wide, signed: true })
    );
    let mp = peel_exact_width_casts(mul_e, wide);
    let AstExprKind::Binary {
        op: AstBinaryOp::Mul,
        lhs: ml,
        rhs: mr,
    } = &mp.kind
    else {
        return None;
    };
    let both_mul_signed = ctx.exact_int_ty(ml).is_some_and(|s| s.signed)
        && ctx.exact_int_ty(mr).is_some_and(|s| s.signed)
        && ((!matches!(ml.kind, AstExprKind::IntLit(_))
            && ctx.exact_int_ty(ml).is_some_and(|s| s.bits == wide))
            || (!matches!(mr.kind, AstExprKind::IntLit(_))
                && ctx.exact_int_ty(mr).is_some_and(|s| s.bits == wide)));
    let is_arith_shr =
        sh_spec.signed && mul_lhs_spec.signed && (mul_is_explicit_signed || both_mul_signed);
    // Logical `>>` only agrees with arithmetic `>>` on the low `w` bits when `shift == w` and
    // the outer `hi_e` is truncated to `w` bits (otherwise C11/Rust `Sub` runs at `wide` bits).
    if !is_arith_shr && (shift != u32::from(w) || int_spec(&e.ty)?.bits != w) {
        return None;
    }
    let ms = int_spec(&mp.ty)?;
    if ms.bits != wide {
        return None;
    }
    let (x_e, m_raw, m_ty) = match (&ml.kind, &mr.kind) {
        (_, AstExprKind::IntLit(m)) => (ml.as_ref(), *m, &mr.ty),
        (AstExprKind::IntLit(m), _) => (mr.as_ref(), *m, &ml.ty),
        _ => return None,
    };
    let m_spec = int_spec(m_ty)?;
    if m_spec.bits > wide {
        return None;
    }
    let magic = m_raw & gndli_ir::bit_mask(m_spec.bits);
    if m_spec.signed && gndli_ir::sext_u128(magic, m_spec.bits) <= 0 {
        return None;
    }
    if magic == 0 || magic > gndli_ir::bit_mask(w - 1) {
        return None;
    }
    // Ensure the multiply itself actually runs at width `wide` (not `w`-bit truncated in C11).
    let x_spec = ctx.exact_int_ty(x_e)?;
    if x_spec.bits < wide && m_spec.bits < wide {
        return None;
    }
    let var = match_sext_var_to_wide(x_e, w, ctx)?;
    Some(HiMulMatch { var, magic, shift })
}

fn match_sign_shift_var<'a>(
    e: &'a AstExpr,
    w: u16,
    want_signed: bool,
    ctx: &DivCtx<'_>,
) -> Option<&'a str> {
    let p = peel_exact_width_casts(e, w);
    let AstExprKind::Binary {
        op: AstBinaryOp::Shr,
        lhs,
        rhs,
    } = &p.kind
    else {
        return None;
    };
    let AstExprKind::IntLit(sh) = rhs.kind else {
        return None;
    };
    if sh != u128::from(w - 1) {
        return None;
    }
    let ps = int_spec(&p.ty)?;
    let ls = ctx.exact_int_ty(lhs)?;
    if ps.bits != w || ls.bits != w || ls.signed != want_signed || ps.signed != want_signed {
        return None;
    }
    peel_same_width_var(lhs, w, ctx)
}

struct MagicHit {
    root: String,
    sign_var: String,
    divisor: u128,
}

fn try_fold_signed_magic_div(
    e: &AstExpr,
    facts: &BlockFacts,
    ctx: &DivCtx<'_>,
    orphaned: &mut BTreeSet<String>,
) -> Option<AstExpr> {
    let AstExprKind::Binary { op, lhs, rhs } = &e.kind else {
        return None;
    };
    if !matches!(op, AstBinaryOp::Sub | AstBinaryOp::Add) {
        return None;
    }
    let es = int_spec(&e.ty)?;
    let w = es.bits;
    if w > MAX_MAGIC_WIDTH {
        return None;
    }
    let is_sub = *op == AstBinaryOp::Sub;
    let try_order = |hi_e: &AstExpr, sg_e: &AstExpr| -> Option<MagicHit> {
        let hm = match_hi_signed_mul(hi_e, w, ctx)?;
        let sv = match_sign_shift_var(sg_e, w, is_sub, ctx)?;
        let r1 = facts.resolve_root(hm.var, w);
        let r2 = facts.resolve_root(sv, w);
        if r1 != r2 {
            return None;
        }
        let pow_p = 1u128 << hm.shift;
        let d = pow_p.div_ceil(hm.magic);
        if d < 2 || d > gndli_ir::bit_mask(w - 1) {
            return None;
        }
        let Ok(magic_s) = i128::try_from(hm.magic) else {
            return None;
        };
        if !gndli_ir::verify_signed_magic(w, magic_s, hm.shift, d) {
            return None;
        }
        Some(MagicHit {
            root: r1.to_string(),
            sign_var: sv.to_string(),
            divisor: d,
        })
    };
    let hit = if is_sub {
        try_order(lhs, rhs)?
    } else {
        try_order(lhs, rhs).or_else(|| try_order(rhs, lhs))?
    };
    let (root, sign_var, d) = (hit.root, hit.sign_var, hit.divisor);
    let origin = e.origin_addr;
    let x_e = make_typed_var_expr(&root, w, true, ctx, origin)?;
    if sign_var != root {
        orphaned.insert(sign_var);
    }
    let div_e = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Div,
            lhs: Box::new(x_e),
            rhs: Box::new(AstExpr::int_lit(d, w, true, origin)),
        },
        AstType::sint(w),
        origin,
    );
    Some(wrap_if_signedness_differs(div_e, &e.ty))
}

/// Fold `((iW)(((uW)x >> (W - 1)) + (uW)x)) >> 1` -> `x / 2` (exact for all `2^W` signed values,
/// including `iW::MIN`, `-1`, `0`, `1`, and `iW::MAX`).
fn try_fold_signed_div_by_two(
    e: &AstExpr,
    facts: &BlockFacts,
    ctx: &DivCtx<'_>,
    orphaned: &mut BTreeSet<String>,
) -> Option<AstExpr> {
    let AstExprKind::Binary {
        op: AstBinaryOp::Shr,
        lhs,
        rhs,
    } = &e.kind
    else {
        return None;
    };
    if !matches!(rhs.kind, AstExprKind::IntLit(1)) {
        return None;
    }
    let es = int_spec(&e.ty)?;
    let ls = ctx.exact_int_ty(lhs)?;
    let w = es.bits;
    if !es.signed || !ls.signed || ls.bits != w || w > MAX_INT_WIDTH {
        return None;
    }
    let lhs_explicit_signed = matches!(
        &lhs.kind,
        AstExprKind::Cast { target, .. } if int_spec(target) == Some(IntSpec { bits: w, signed: true })
    );
    let sum = peel_exact_width_casts(lhs, w);
    let AstExprKind::Binary {
        op: AstBinaryOp::Add,
        lhs: al,
        rhs: ar,
    } = &sum.kind
    else {
        return None;
    };
    let both_add_signed = ctx.exact_int_ty(al)
        == Some(IntSpec {
            bits: w,
            signed: true,
        })
        && ctx.exact_int_ty(ar)
            == Some(IntSpec {
                bits: w,
                signed: true,
            });
    if !lhs_explicit_signed && !both_add_signed {
        return None;
    }
    let ss = int_spec(&sum.ty)?;
    if ss.bits != w {
        return None;
    }
    struct Div2Hit {
        root: String,
        sign_var: String,
    }
    let try_pair = |sh_e: &AstExpr, x_e: &AstExpr| -> Option<Div2Hit> {
        let sv = match_sign_shift_var(sh_e, w, false, ctx)?;
        let xv = peel_same_width_var(x_e, w, ctx)?;
        let r1 = facts.resolve_root(sv, w);
        let r2 = facts.resolve_root(xv, w);
        (r1 == r2).then(|| Div2Hit {
            root: r1.to_string(),
            sign_var: sv.to_string(),
        })
    };
    let hit = try_pair(al, ar).or_else(|| try_pair(ar, al))?;
    let (root, sign_var) = (hit.root, hit.sign_var);
    let origin = e.origin_addr;
    let x_e = make_typed_var_expr(&root, w, true, ctx, origin)?;
    if sign_var != root {
        orphaned.insert(sign_var);
    }
    Some(AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Div,
            lhs: Box::new(x_e),
            rhs: Box::new(AstExpr::int_lit(2, w, true, origin)),
        },
        AstType::sint(w),
        origin,
    ))
}

/// Fold `x - (x / d) * d` -> `x % d` (both inline and across straight-line `q = x / d; m = q * d`).
fn try_fold_rem(
    e: &AstExpr,
    facts: &BlockFacts,
    ctx: &DivCtx<'_>,
    orphaned: &mut BTreeSet<String>,
) -> Option<AstExpr> {
    let AstExprKind::Binary {
        op: AstBinaryOp::Sub,
        lhs,
        rhs,
    } = &e.kind
    else {
        return None;
    };
    let es = int_spec(&e.ty)?;
    let w = es.bits;
    let xv = peel_same_width_var(lhs, w, ctx)?;
    let x_root = facts.resolve_root(xv, w);
    let mut mul_var = None;
    let mf = if let Some(mn) = peel_same_width_var(rhs, w, ctx)
        && let Some(f) = facts.muls.get(mn)
    {
        mul_var = Some(mn.to_string());
        f.clone()
    } else {
        match_mul_of_div(rhs, w, facts, ctx)?
    };
    if mf.bits != w || mf.dividend != x_root || mf.divisor < 2 {
        return None;
    }
    let origin = e.origin_addr;
    let x_e = make_typed_var_expr(x_root, w, mf.signed, ctx, origin)?;
    if let Some(mn) = mul_var {
        orphaned.insert(mn);
    }
    if xv != x_root {
        orphaned.insert(xv.to_string());
    }
    let rem_ty = AstType::Int {
        bits: w,
        signed: mf.signed,
    };
    let rem_e = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Rem,
            lhs: Box::new(x_e),
            rhs: Box::new(AstExpr::int_lit(mf.divisor, w, mf.signed, origin)),
        },
        rem_ty,
        origin,
    );
    Some(wrap_if_signedness_differs(rem_e, &e.ty))
}

/// Rewrite widened signed left-shift `(iW)x << k` (with `W <= 32`, `1 <= k <= 3`, result width 64)
/// into UB-free `(int64_t)x * (1 << k)` (or `(uint64_t)((int64_t)x * (1 << k))` for `u64` result),
/// eliminating C11 negative left-shift UB with zero possibility of 64-bit signed overflow.
fn try_fold_widened_signed_shl(e: &AstExpr, ctx: &DivCtx<'_>) -> Option<AstExpr> {
    let AstExprKind::Binary {
        op: AstBinaryOp::Shl,
        lhs,
        rhs,
    } = &e.kind
    else {
        return None;
    };
    let AstExprKind::IntLit(k) = rhs.kind else {
        return None;
    };
    if k == 0 || k > MAX_WIDEN_SHL {
        return None;
    }
    let es = int_spec(&e.ty)?;
    if es.bits != MAX_INT_WIDTH {
        return None;
    }
    let base_lhs = if let AstExprKind::Cast { target, expr: inn } = &lhs.kind
        && int_spec(target).is_some_and(|ts| ts.bits == MAX_INT_WIDTH)
    {
        inn.as_ref()
    } else {
        lhs.as_ref()
    };
    let ls = ctx.exact_int_ty(base_lhs)?;
    if !ls.signed || ls.bits > MAX_MAGIC_WIDTH {
        return None;
    }
    let origin = e.origin_addr;
    let factor = 1u128 << (k as u32);
    let i64_ty = AstType::sint(MAX_INT_WIDTH);
    let wide_lhs = AstExpr::new(
        AstExprKind::Cast {
            target: i64_ty.clone(),
            expr: Box::new(base_lhs.clone()),
        },
        i64_ty.clone(),
        origin,
    );
    let mul = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Mul,
            lhs: Box::new(wide_lhs),
            rhs: Box::new(AstExpr::int_lit(factor, MAX_INT_WIDTH, true, origin)),
        },
        i64_ty,
        origin,
    );
    Some(wrap_if_signedness_differs(mul, &e.ty))
}

/// Push a narrowing/same-width 32/64-bit integer cast into a `Ternary` whose both arms are integer
/// literals (e.g. `(int32_t)(c ? 0ULL : 0xfffffffffffffffbULL)` -> `c ? 0 : -5`).
fn try_fold_cast_ternary_lit(e: &AstExpr) -> Option<AstExpr> {
    let AstExprKind::Cast { target, expr: inn } = &e.kind else {
        return None;
    };
    let repl = narrow_ternary_lit(inn, target, e.origin_addr)?;
    // `print_c_fmt` omits `LL` on `i64` literals fitting in `i32`, which would drop the
    // `(int64_t)` ternary's C11 type from 64-bit to 32-bit `int` in expression contexts.
    if *target == AstType::sint(64)
        && let AstExprKind::Ternary {
            then_expr,
            else_expr,
            ..
        } = &repl.kind
        && let (AstExprKind::IntLit(tv), AstExprKind::IntLit(ev)) =
            (&then_expr.kind, &else_expr.kind)
    {
        let fits_i32 = |v: u128| {
            let sv = gndli_ir::sext_u128(v, 64);
            (i128::from(i32::MIN)..=i128::from(i32::MAX)).contains(&sv)
        };
        if fits_i32(*tv) && fits_i32(*ev) {
            return None;
        }
    }
    Some(repl)
}

fn fold_ternary_lit_to_ty(e: &mut AstExpr, target: &AstType) {
    if let Some(repl) = narrow_ternary_lit(e, target, e.origin_addr) {
        *e = repl;
    }
}

fn narrow_ternary_lit(
    e: &AstExpr,
    target: &AstType,
    origin: Option<gndli_core::Address>,
) -> Option<AstExpr> {
    let ts = int_spec(target)?;
    if ts.bits < MIN_TERN_FOLD_BITS {
        return None;
    }
    let AstExprKind::Ternary {
        cond,
        then_expr,
        else_expr,
    } = &e.kind
    else {
        return None;
    };
    let es = int_spec(&e.ty)?;
    if es.bits < ts.bits || (es == ts && then_expr.ty == *target && else_expr.ty == *target) {
        return None;
    }
    let (AstExprKind::IntLit(tv), AstExprKind::IntLit(ev)) = (&then_expr.kind, &else_expr.kind)
    else {
        return None;
    };
    let t_as = int_spec(&then_expr.ty)?;
    let e_as = int_spec(&else_expr.ty)?;
    if t_as.bits < ts.bits || e_as.bits < ts.bits {
        return None;
    }
    let mask = gndli_ir::bit_mask(ts.bits);
    Some(AstExpr::new(
        AstExprKind::Ternary {
            cond: cond.clone(),
            then_expr: Box::new(AstExpr::int_lit(
                *tv & mask,
                ts.bits,
                ts.signed,
                then_expr.origin_addr,
            )),
            else_expr: Box::new(AstExpr::int_lit(
                *ev & mask,
                ts.bits,
                ts.signed,
                else_expr.origin_addr,
            )),
        },
        target.clone(),
        origin,
    ))
}
