//! General caller-to-callee stack-argument forwarding for exported C11 translation units.
//!
//! Each decompiled function models its unpromoted local frame using a private `stack_frame[]`
//! byte array whose entry stack pointer sits at `sp_base = len - STACK_FRAME_POS_SLACK`. When
//! a callee reads positive offsets above entry SP (`sp_base + ret_slot_bytes`, e.g. large
//! by-value struct parameters or trailing variadic arguments past register slots), callers
//! store those outgoing bytes into their own `stack_frame[]` immediately before the call.
//! This module detects exported callees with positive-SP reads, emits a small private staging
//! buffer (`gndli_stack_args`) with a portable C11 byte-copy helper (only when needed), stages
//! contiguous outgoing stack-argument stores right before each matching call site, and copies
//! them into the callee's `stack_frame[]` on entry.

use std::collections::BTreeMap;

use gndli_core::Address;

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp,
};

/// Positive slack bytes appended above `sp_frame_base` by `lower_ast::estimate_stack_frame_size`.
pub(crate) const STACK_FRAME_POS_SLACK: u64 = 128;

/// Maximum stack-argument window staged across a single internal call (matches positive slack).
pub(crate) const MAX_STAGE_BYTES: u64 = STACK_FRAME_POS_SLACK;

/// Helper function / buffer identifiers (kept unique and ignored by external prototype collection).
pub(crate) const COPY_HELPER: &str = "gndli_rt_copy_bytes";
pub(crate) const STAGE_BUF: &str = "gndli_rt_stack_args";
pub(crate) const STAGE_LEN: &str = "gndli_rt_stack_args_len";

/// Placeholder variable prefix for spilled variadic stack arguments created during AST
/// lowering and resolved by [`fill_variadic_stack_args`] before polish/printing.
pub(crate) const VARG_STACK_PREFIX: &str = "__gndli_varg_stack_";

/// Return `true` if `name` is an internal runtime symbol emitted by this module.
pub(crate) fn is_stack_arg_helper(name: &str) -> bool {
    matches!(name, COPY_HELPER | STAGE_BUF | STAGE_LEN)
}

use crate::export_stack_stage::{eval_stack_frame_offset, expr_has_call, stack_frame_len};
pub(crate) use crate::export_stack_stage::{instrument_stack_args, instrument_stack_args_rs};

/// ABI context for ordering a variadic `printf`/`scanf`-family call's operands.
pub(crate) struct VariadicCallSpec<'a> {
    pub(crate) fixed_args: &'a [AstExpr],
    pub(crate) var_tys: &'a [AstType],
    pub(crate) all_raw_args: &'a [AstExpr],
    pub(crate) is_float_arg: &'a [bool],
    pub(crate) max_gp: usize,
    pub(crate) max_fp: usize,
    pub(crate) separate_fp_bank: bool,
    pub(crate) ptr_bits: u16,
    /// When `true` on 32-bit targets (e.g. ARM AAPCS), 64-bit variadic arguments align to an
    /// even GP register pair `(r0:r1)` / `(r2:r3)` (and 8-byte stack slots).
    pub(crate) align_64_pairs: bool,
    /// `true` for little-endian targets (controls `(lo, hi)` vs `(hi, lo)` 64-bit pair order).
    pub(crate) is_little_endian: bool,
    pub(crate) origin: Option<Address>,
}

/// Reorder a variadic `printf`/`scanf`-family call's arguments into exact ABI GP/FP register
/// slots and synthesize typed `__gndli_varg_stack_<k>` placeholders for any trailing arguments
/// that spilled to the outgoing stack (resolved later by [`fill_variadic_stack_args`]).
pub(crate) fn build_variadic_call_args(spec: &VariadicCallSpec<'_>) -> Vec<AstExpr> {
    let VariadicCallSpec {
        fixed_args,
        var_tys,
        all_raw_args,
        is_float_arg,
        max_gp,
        max_fp,
        separate_fp_bank,
        ptr_bits,
        align_64_pairs,
        is_little_endian,
        origin,
    } = *spec;
    let fixed_len = fixed_args.len();
    let mut gp_used = 0usize;
    let mut fp_used = 0usize;
    for (i, a) in fixed_args.iter().enumerate() {
        let flt = is_float_arg
            .get(i)
            .copied()
            .unwrap_or(matches!(a.ty, AstType::Float { .. }));
        if separate_fp_bank && flt {
            fp_used += 1;
        } else {
            gp_used += 1;
        }
    }
    let mut gp_pool: Vec<&AstExpr> = Vec::new();
    let mut fp_pool: Vec<&AstExpr> = Vec::new();
    for (i, a) in all_raw_args.iter().enumerate().skip(fixed_len) {
        let flt = is_float_arg.get(i).copied().unwrap_or(false);
        if separate_fp_bank && flt {
            fp_pool.push(a);
        } else if a.ty.bit_width() <= 64 {
            gp_pool.push(a);
        } else {
            fp_pool.push(a);
        }
    }
    let mut out: Vec<AstExpr> = fixed_args.to_vec();
    let mut gp_take = 0usize;
    let mut fp_take = 0usize;
    let mut stack_slot = 0usize;
    let take_gp = |take: &mut usize, ty: &AstType| -> AstExpr {
        let res = gp_pool.get(*take).map_or_else(
            || crate::lower_fields::default_ast_arg(ty, origin),
            |a| (*a).clone(),
        );
        *take += 1;
        res
    };
    for vty in var_tys {
        let want_fp = separate_fp_bank && matches!(vty, AstType::Float { .. });
        if want_fp {
            if fp_used < max_fp {
                if let Some(&arg) = fp_pool.get(fp_take) {
                    out.push(arg.clone());
                } else {
                    out.push(crate::lower_fields::default_ast_arg(vty, origin));
                }
                fp_take += 1;
                fp_used += 1;
            } else {
                out.push(AstExpr::var(
                    format!("{VARG_STACK_PREFIX}{stack_slot}"),
                    vty.clone(),
                    origin,
                ));
                stack_slot += 1;
            }
        } else if ptr_bits == 32 && !vty.is_ptr() && vty.bit_width() == 64 {
            if align_64_pairs && !gp_used.is_multiple_of(2) && gp_used < max_gp {
                gp_used += 1;
                gp_take += 1;
            }
            if gp_used + 1 < max_gp {
                let u32_ty = AstType::uint(32);
                let first = take_gp(&mut gp_take, &u32_ty);
                let second = take_gp(&mut gp_take, &u32_ty);
                let (lo, hi) = if is_little_endian {
                    (first, second)
                } else {
                    (second, first)
                };
                gp_used += 2;
                let lo_u64 = AstExpr::new(
                    AstExprKind::Cast {
                        target: AstType::uint(64),
                        expr: Box::new(AstExpr::new(
                            AstExprKind::Cast {
                                target: u32_ty.clone(),
                                expr: Box::new(lo),
                            },
                            u32_ty.clone(),
                            origin,
                        )),
                    },
                    AstType::uint(64),
                    origin,
                );
                let hi_u64 = AstExpr::new(
                    AstExprKind::Cast {
                        target: AstType::uint(64),
                        expr: Box::new(AstExpr::new(
                            AstExprKind::Cast {
                                target: u32_ty.clone(),
                                expr: Box::new(hi),
                            },
                            u32_ty,
                            origin,
                        )),
                    },
                    AstType::uint(64),
                    origin,
                );
                let hi_sh = AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::Shl,
                        lhs: Box::new(hi_u64),
                        rhs: Box::new(AstExpr::int_lit(32, 32, false, origin)),
                    },
                    AstType::uint(64),
                    origin,
                );
                let combined = AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::BitOr,
                        lhs: Box::new(lo_u64),
                        rhs: Box::new(hi_sh),
                    },
                    AstType::uint(64),
                    origin,
                );
                let packed = if matches!(vty, AstType::Float { bits: 64 }) {
                    crate::lower_expr::make_builtin_call(
                        "gndli_u64_to_f64",
                        vec![combined],
                        vty.clone(),
                        origin,
                    )
                } else {
                    combined
                };
                out.push(packed);
            } else {
                if align_64_pairs && !stack_slot.is_multiple_of(2) {
                    stack_slot += 1;
                }
                out.push(AstExpr::var(
                    format!("{VARG_STACK_PREFIX}{stack_slot}"),
                    vty.clone(),
                    origin,
                ));
                stack_slot += 2;
            }
        } else if gp_used < max_gp {
            out.push(take_gp(&mut gp_take, vty));
            gp_used += 1;
        } else {
            out.push(AstExpr::var(
                format!("{VARG_STACK_PREFIX}{stack_slot}"),
                vty.clone(),
                origin,
            ));
            stack_slot += 1;
        }
    }
    out
}

/// Replace any `__gndli_varg_stack_<k>` placeholders emitted for variadic calls whose arguments
/// exceeded register-passing slots with typed reads from the caller's contiguous outgoing
/// `stack_frame` store window (falling back to typed zero/null so no placeholder ever leaks).
pub(crate) fn fill_variadic_stack_args(func: &mut AstFunc, ptr_bytes: u64) {
    fill_variadic_stack_args_opt(func, ptr_bytes, true);
}

/// Variant of [`fill_variadic_stack_args`] allowing unresolved placeholders to remain intact
/// when `fallback_zero` is `false` (so a follow-up pass after block flattening can resolve them).
struct VargFillCtx<'a> {
    frame_len: u64,
    slot_bytes: u64,
    aliases: &'a BTreeMap<String, u64>,
    fallback_zero: bool,
}

pub(crate) fn fill_variadic_stack_args_opt(
    func: &mut AstFunc,
    ptr_bytes: u64,
    fallback_zero: bool,
) {
    let mut aliases: BTreeMap<String, Option<u64>> = BTreeMap::new();
    collect_stack_ptr_aliases(&func.body, &mut aliases, 0);
    let alias_map: BTreeMap<String, u64> = aliases
        .into_iter()
        .filter_map(|(k, v)| v.map(|off| (k, off)))
        .collect();
    let ctx = VargFillCtx {
        frame_len: stack_frame_len(func).unwrap_or(0),
        slot_bytes: ptr_bytes.clamp(4, 8),
        aliases: &alias_map,
        fallback_zero,
    };
    fill_varg_stmts(&mut func.body, &[], &ctx, 0);
}

pub(crate) fn collect_stack_ptr_aliases(
    stmts: &[AstStmt],
    aliases: &mut BTreeMap<String, Option<u64>>,
    depth: usize,
) {
    if depth > 256 {
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Assign { lhs, rhs } => {
                if let AstExprKind::Var(name) = &lhs.kind {
                    let val = eval_stack_frame_offset(rhs).and_then(|o| u64::try_from(o).ok()); // HYGIENE: negative offset ignored
                    aliases
                        .entry(name.clone())
                        .and_modify(|e| *e = None)
                        .or_insert(val);
                }
            }
            AstStmtKind::VarDecl {
                var,
                init: Some(rhs),
            } => {
                let val = eval_stack_frame_offset(rhs).and_then(|o| u64::try_from(o).ok()); // HYGIENE: negative offset ignored
                aliases
                    .entry(var.name.clone())
                    .and_modify(|e| *e = None)
                    .or_insert(val);
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                collect_stack_ptr_aliases(then_body, aliases, depth + 1);
                if let Some(eb) = else_body {
                    collect_stack_ptr_aliases(eb, aliases, depth + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => collect_stack_ptr_aliases(body, aliases, depth + 1),
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    collect_stack_ptr_aliases(&a.body, aliases, depth + 1);
                }
                if let Some(d) = default {
                    collect_stack_ptr_aliases(d, aliases, depth + 1);
                }
            }
            _ => {}
        }
    }
}

fn eval_stack_off_with_alias(expr: &AstExpr, aliases: &BTreeMap<String, u64>) -> Option<u64> {
    if let Some(o) = eval_stack_frame_offset(expr) {
        return u64::try_from(o).ok(); // HYGIENE: negative offset ignored
    }
    match &expr.kind {
        AstExprKind::Cast { expr: inner, .. } => eval_stack_off_with_alias(inner, aliases),
        AstExprKind::Var(n) => aliases.get(n).copied(),
        AstExprKind::Binary {
            op: op @ (AstBinaryOp::Add | AstBinaryOp::Sub),
            lhs,
            rhs,
        } => {
            if let (Some(base), AstExprKind::IntLit(c)) =
                (eval_stack_off_with_alias(lhs, aliases), &rhs.kind)
            {
                let d = *c as u64 as i64;
                let signed = if *op == AstBinaryOp::Add {
                    d
                } else {
                    d.checked_neg()?
                };
                base.checked_add_signed(signed)
            } else if *op == AstBinaryOp::Add
                && let (AstExprKind::IntLit(c), Some(base)) =
                    (&lhs.kind, eval_stack_off_with_alias(rhs, aliases))
            {
                base.checked_add_signed(*c as u64 as i64)
            } else {
                None
            }
        }
        _ => None,
    }
}

pub(crate) fn stack_store_range_alias(
    stmt: &AstStmt,
    aliases: &BTreeMap<String, u64>,
) -> Option<(u64, u64)> {
    let AstStmtKind::Assign { lhs, .. } = &stmt.kind else {
        return None;
    };
    let AstExprKind::Unary {
        op: AstUnaryOp::Deref,
        arg,
    } = &lhs.kind
    else {
        return None;
    };
    let off = eval_stack_off_with_alias(arg, aliases)?;
    let bytes = u64::from(lhs.ty.bit_width().div_ceil(8).clamp(1, 16));
    Some((off, off.saturating_add(bytes)))
}

fn fill_varg_stmts(
    stmts: &mut [AstStmt],
    outer_prior: &[AstStmt],
    ctx: &VargFillCtx<'_>,
    depth: usize,
) {
    if depth > 256 {
        return;
    }
    for i in 0..stmts.len() {
        let base_off = if stmt_has_varg_placeholder(&stmts[i]) && ctx.frame_len > 0 {
            find_outgoing_varg_base(&stmts[..i], outer_prior, ctx)
        } else {
            None
        };
        if matches!(stmts[i].kind, AstStmtKind::Block(_)) {
            let (before, rest) = stmts.split_at_mut(i);
            let combined: Vec<AstStmt> = outer_prior.iter().chain(before.iter()).cloned().collect();
            if let AstStmtKind::Block(inner) = &mut rest[0].kind {
                fill_varg_stmts(inner, &combined, ctx, depth + 1);
            }
            continue;
        }
        match &mut stmts[i].kind {
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                replace_varg_expr(e, base_off, ctx);
            }
            AstStmtKind::Assign { lhs, rhs } => {
                replace_varg_expr(lhs, base_off, ctx);
                replace_varg_expr(rhs, base_off, ctx);
            }
            AstStmtKind::VarDecl { init: Some(e), .. } => replace_varg_expr(e, base_off, ctx),
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                replace_varg_expr(cond, None, ctx);
                fill_varg_stmts(then_body, &[], ctx, depth + 1);
                if let Some(eb) = else_body {
                    fill_varg_stmts(eb, &[], ctx, depth + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                replace_varg_expr(cond, None, ctx);
                fill_varg_stmts(body, &[], ctx, depth + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(ix) = init {
                    fill_varg_stmts(core::slice::from_mut(ix), &[], ctx, depth + 1);
                }
                if let Some(c) = cond {
                    replace_varg_expr(c, None, ctx);
                }
                if let Some(st) = step {
                    fill_varg_stmts(core::slice::from_mut(st), &[], ctx, depth + 1);
                }
                fill_varg_stmts(body, &[], ctx, depth + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                replace_varg_expr(selector, None, ctx);
                for a in arms {
                    fill_varg_stmts(&mut a.body, &[], ctx, depth + 1);
                }
                if let Some(d) = default {
                    fill_varg_stmts(d, &[], ctx, depth + 1);
                }
            }
            _ => {}
        }
    }
}

fn find_outgoing_varg_base(
    prior: &[AstStmt],
    outer_prior: &[AstStmt],
    ctx: &VargFillCtx<'_>,
) -> Option<u64> {
    let mut min_off = u64::MAX;
    let mut max_end = 0u64;
    let mut skipped = 0usize;
    let mut flat: Vec<&AstStmt> = outer_prior.iter().chain(prior.iter()).collect();
    let mut j = flat.len();
    while j > 0 && skipped <= 24 {
        j -= 1;
        let st = flat[j];
        if let AstStmtKind::Block(inner) = &st.kind {
            if !inner.is_empty() {
                flat.truncate(j);
                flat.extend(inner.iter());
                j = flat.len();
            }
            continue;
        }
        if let Some((lo, hi)) = stack_store_range_alias(st, ctx.aliases) {
            if hi > ctx.frame_len {
                break;
            }
            let contiguous = min_off == u64::MAX
                || (lo <= max_end.saturating_add(ctx.slot_bytes)
                    && hi.saturating_add(ctx.slot_bytes) >= min_off);
            let cand_min = min_off.min(lo);
            let cand_max = max_end.max(hi);
            if contiguous && cand_max.saturating_sub(cand_min) <= 128 {
                min_off = cand_min;
                max_end = cand_max;
                continue;
            }
            if min_off != u64::MAX {
                break;
            }
            skipped += 1;
            continue;
        }
        if matches!(
            &st.kind,
            AstStmtKind::Assign { lhs, rhs }
                if matches!(lhs.kind, AstExprKind::Var(_)) && !expr_has_call(rhs)
        ) || matches!(
            &st.kind,
            AstStmtKind::VarDecl { init: Some(rhs), .. } if !expr_has_call(rhs)
        ) || matches!(
            &st.kind,
            AstStmtKind::VarDecl { init: None, .. } | AstStmtKind::Comment(_)
        ) {
            skipped += 1;
            continue;
        }
        break;
    }
    (min_off < max_end).then_some(min_off)
}

fn stmt_has_varg_placeholder(stmt: &AstStmt) -> bool {
    match &stmt.kind {
        AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => expr_has_varg_placeholder(e),
        AstStmtKind::Assign { rhs, .. } => expr_has_varg_placeholder(rhs),
        AstStmtKind::VarDecl { init: Some(e), .. } => expr_has_varg_placeholder(e),
        _ => false,
    }
}

fn expr_has_varg_placeholder(root: &AstExpr) -> bool {
    let mut stack = vec![root];
    while let Some(e) = stack.pop() {
        match &e.kind {
            AstExprKind::Var(n) if n.starts_with(VARG_STACK_PREFIX) => return true,
            AstExprKind::Unary { arg, .. }
            | AstExprKind::Cast { expr: arg, .. }
            | AstExprKind::Member { base: arg, .. } => stack.push(arg),
            AstExprKind::Binary { lhs, rhs, .. }
            | AstExprKind::Index {
                base: lhs,
                index: rhs,
            } => {
                stack.push(lhs);
                stack.push(rhs);
            }
            AstExprKind::Call { callee, args, .. } => {
                stack.push(callee);
                stack.extend(args.iter());
            }
            _ => {}
        }
    }
    false
}

fn replace_varg_expr(expr: &mut AstExpr, base_off: Option<u64>, ctx: &VargFillCtx<'_>) {
    let origin = expr.origin_addr;
    if let AstExprKind::Var(ref n) = expr.kind
        && let Some(rest) = n.strip_prefix(VARG_STACK_PREFIX)
        && let Ok(slot) = rest.parse::<u64>()
    {
        if let Some(base) = base_off {
            let off = base.saturating_add(slot.saturating_mul(ctx.slot_bytes));
            let sf = AstExpr::var(
                "stack_frame".to_string(),
                AstType::ptr(AstType::uint(8)),
                origin,
            );
            let addr = AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::Add,
                    lhs: Box::new(sf),
                    rhs: Box::new(AstExpr::int_lit(u128::from(off), 64, false, origin)),
                },
                AstType::ptr(AstType::uint(8)),
                origin,
            );
            let read_ty = if expr.ty == AstType::Void {
                AstType::uint((ctx.slot_bytes * 8) as u16)
            } else {
                expr.ty.clone()
            };
            let ptr = AstExpr::new(
                AstExprKind::Cast {
                    target: AstType::ptr(read_ty.clone()),
                    expr: Box::new(addr),
                },
                AstType::ptr(read_ty.clone()),
                origin,
            );
            *expr = AstExpr::new(
                AstExprKind::Unary {
                    op: AstUnaryOp::Deref,
                    arg: Box::new(ptr),
                },
                read_ty,
                origin,
            );
        } else if ctx.fallback_zero {
            *expr = crate::lower_fields::default_ast_arg(&expr.ty, origin);
        }
        return;
    }
    match &mut expr.kind {
        AstExprKind::Unary { arg, .. }
        | AstExprKind::Cast { expr: arg, .. }
        | AstExprKind::Member { base: arg, .. } => replace_varg_expr(arg, base_off, ctx),
        AstExprKind::Binary { lhs, rhs, .. }
        | AstExprKind::Index {
            base: lhs,
            index: rhs,
        } => {
            replace_varg_expr(lhs, base_off, ctx);
            replace_varg_expr(rhs, base_off, ctx);
        }
        AstExprKind::Call { callee, args, .. } => {
            replace_varg_expr(callee, base_off, ctx);
            for a in args {
                replace_varg_expr(a, base_off, ctx);
            }
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            replace_varg_expr(cond, base_off, ctx);
            replace_varg_expr(then_expr, base_off, ctx);
            replace_varg_expr(else_expr, base_off, ctx);
        }
        _ => {}
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_stack_off_with_alias_sub_i64_min_does_not_panic() {
        let mut aliases = BTreeMap::new();
        aliases.insert("sp".to_string(), 64u64);
        let expr = AstExpr::new(
            AstExprKind::Binary {
                op: AstBinaryOp::Sub,
                lhs: Box::new(AstExpr::var("sp".to_string(), AstType::uint(64), None)),
                rhs: Box::new(AstExpr::int_lit(0x8000_0000_0000_0000u128, 64, false, None)),
            },
            AstType::uint(64),
            None,
        );
        assert_eq!(eval_stack_off_with_alias(&expr, &aliases), None);
    }
}
