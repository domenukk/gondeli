//! Readability-focused, semantics-preserving AST rewrites (128-bit lane-insert collapse,
//! dead upper-bit partial-register mask elimination, if/else common-tail hoisting, flat
//! early-return guard flipping, signed `/ 2^k`, magic-multiplier `% d == 0`, and boolean-cast
//! simplification).

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{FastSet, new_fast_set};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp,
    MAX_AST_DEPTH,
};
use crate::ast_cleanup::negate_ast_expr;

/// Apply all readability-focused statement & expression passes to `func`.
pub(crate) fn run_readability_passes(func: &mut AstFunc) {
    // 1. Fold 128-bit SIMD lane-insert / zero-mask chains, signed `/ 2`, magic mod-check, and
    //    `((bool) as u8) == 0/1` / `(x - c) < 1` expressions.
    rewrite_exprs_stmts(&mut func.body, 0);

    // 2. Eliminate partial-register high-bit preserve masks (`(old & ~0xff) | (u8)y`) on locals
    //    whose reads all observe only the low bits, plus `x = (u32)x; if (c) { x = (x & ~u32) | y; }`.
    crate::ast_masks::strip_dead_partial_reg_masks(func);
    crate::ast_bit_simplify::strip_flow_dead_partial_masks(func);
    crate::ast_bit_simplify::strip_flow_dead_assigns(func);

    // 3. Hoist identical trailing statements out of `if/else` and flatten early-return pyramids.
    let var_types: BTreeMap<String, AstType> = func
        .params
        .iter()
        .chain(func.locals.iter())
        .filter(|v| v.ty != AstType::Void)
        .map(|v| (v.name.clone(), v.ty.clone()))
        .collect();
    let body = core::mem::take(&mut func.body);
    let body = hoist_common_tails(body, 0);
    let body = crate::ast_masks::merge_adjacent_same_cond_ifs(body, 0);
    let body = crate::ast_struct_opt::run_struct_opt(body);
    let body = crate::ast_bit_simplify::merge_same_body_terminal_ifs(body, 0);
    func.body = flatten_early_returns(body, &var_types, true, 0);
    crate::ast_masks::sync_declared_var_types(func);
}

pub(crate) fn rewrite_exprs_stmts(stmts: &mut [AstStmt], depth: usize) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                *e = rewrite_expr(e.clone(), 0);
            }
            AstStmtKind::Assign { lhs, rhs } => {
                *lhs = rewrite_expr(lhs.clone(), 0);
                *rhs = rewrite_expr(rhs.clone(), 0);
            }
            AstStmtKind::VarDecl { init: Some(e), .. } => {
                *e = rewrite_expr(e.clone(), 0);
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                *cond = rewrite_expr(cond.clone(), 0);
                rewrite_exprs_stmts(then_body, depth + 1);
                if let Some(eb) = else_body {
                    rewrite_exprs_stmts(eb, depth + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                *cond = rewrite_expr(cond.clone(), 0);
                rewrite_exprs_stmts(body, depth + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    rewrite_exprs_stmts(core::slice::from_mut(i), depth + 1);
                }
                if let Some(c) = cond {
                    *c = rewrite_expr(c.clone(), 0);
                }
                if let Some(st) = step {
                    rewrite_exprs_stmts(core::slice::from_mut(st), depth + 1);
                }
                rewrite_exprs_stmts(body, depth + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                *selector = rewrite_expr(selector.clone(), 0);
                for a in arms {
                    rewrite_exprs_stmts(&mut a.body, depth + 1);
                }
                if let Some(d) = default {
                    rewrite_exprs_stmts(d, depth + 1);
                }
            }
            AstStmtKind::Block(inner) => rewrite_exprs_stmts(inner, depth + 1),
            _ => {}
        }
    }
}

fn rewrite_expr(expr: AstExpr, depth: usize) -> AstExpr {
    if depth > MAX_AST_DEPTH {
        return expr;
    }
    let addr = expr.origin_addr;
    let ty = expr.ty;
    let type_id = expr.type_id;
    let mut cur = match expr.kind {
        AstExprKind::Unary { op, arg } => {
            let inn = rewrite_expr(*arg, depth + 1);
            if op == AstUnaryOp::LogNot
                && let Some(sim) = crate::ast_bit_simplify::simplify_log_not(&inn, addr)
            {
                return sim;
            }
            AstExpr {
                kind: AstExprKind::Unary {
                    op,
                    arg: Box::new(inn),
                },
                ty,
                type_id,
                origin_addr: addr,
            }
        }
        AstExprKind::Cast {
            target,
            expr: inner,
        } => {
            let inn = rewrite_expr(*inner, depth + 1);
            // Constant-fold integer-literal casts `(int32_t)0xfffffffffffffffeULL` -> `-2`.
            if let AstExprKind::IntLit(v) = inn.kind
                && let AstType::Int { bits, signed } = target
                && (8..=64).contains(&bits)
            {
                let masked = v & gndli_ir::bit_mask(bits);
                return AstExpr::int_lit(masked, bits, signed, addr);
            }
            // Collapse redundant identical cast `(T)(T)x` -> `(T)x`. Never drop a sub-int (`< 32`
            // bit) cast over `Binary`/`Unary` arithmetic because ISO C11 promotes narrow operands
            // to `int` (so `(uint16_t)((uint16_t)a + (uint16_t)b)` masks off carry bits).
            let safe_same_ty = inn.ty == target
                && (target.bit_width() >= 32
                    || matches!(
                        inn.kind,
                        AstExprKind::Var(_)
                            | AstExprKind::Cast { .. }
                            | AstExprKind::Call { .. }
                            | AstExprKind::Index { .. }
                            | AstExprKind::Member { .. }
                            | AstExprKind::Unary {
                                op: AstUnaryOp::Deref,
                                ..
                            }
                    ))
                && !matches!(inn.kind, AstExprKind::IntLit(_));
            if safe_same_ty {
                return inn;
            }
            if let AstExprKind::Cast {
                target: inner_t, ..
            } = &inn.kind
                && *inner_t == target
            {
                return inn;
            }
            if let Some(collapsed) =
                crate::ast_bit_simplify::collapse_trunc_int_cast(&target, &inn, addr)
            {
                return collapsed;
            }
            AstExpr {
                kind: AstExprKind::Cast {
                    target,
                    expr: Box::new(inn),
                },
                ty,
                type_id,
                origin_addr: addr,
            }
        }
        AstExprKind::Binary { op, lhs, rhs } => {
            let l = rewrite_expr(*lhs, depth + 1);
            let r = rewrite_expr(*rhs, depth + 1);
            if let Some(folded) = fold_readability_binary(op, &l, &r, &ty, addr) {
                return folded;
            }
            AstExpr {
                kind: AstExprKind::Binary {
                    op,
                    lhs: Box::new(l),
                    rhs: Box::new(r),
                },
                ty,
                type_id,
                origin_addr: addr,
            }
        }
        AstExprKind::Index { base, index } => AstExpr {
            kind: AstExprKind::Index {
                base: Box::new(rewrite_expr(*base, depth + 1)),
                index: Box::new(rewrite_expr(*index, depth + 1)),
            },
            ty,
            type_id,
            origin_addr: addr,
        },
        AstExprKind::Member {
            base,
            field,
            is_arrow,
        } => AstExpr {
            kind: AstExprKind::Member {
                base: Box::new(rewrite_expr(*base, depth + 1)),
                field,
                is_arrow,
            },
            ty,
            type_id,
            origin_addr: addr,
        },
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => AstExpr {
            kind: AstExprKind::Ternary {
                cond: Box::new(rewrite_expr(*cond, depth + 1)),
                then_expr: Box::new(rewrite_expr(*then_expr, depth + 1)),
                else_expr: Box::new(rewrite_expr(*else_expr, depth + 1)),
            },
            ty,
            type_id,
            origin_addr: addr,
        },
        AstExprKind::Call {
            callee,
            args,
            target_addr,
        } => AstExpr {
            kind: AstExprKind::Call {
                callee: Box::new(rewrite_expr(*callee, depth + 1)),
                args: args
                    .into_iter()
                    .map(|a| rewrite_expr(a, depth + 1))
                    .collect(),
                target_addr,
            },
            ty,
            type_id,
            origin_addr: addr,
        },
        other => AstExpr {
            kind: other,
            ty,
            type_id,
            origin_addr: addr,
        },
    };
    if let Some(collapsed) = try_collapse_128_lanes(&cur) {
        cur = collapsed;
    }
    cur
}

fn fold_readability_binary(
    op: AstBinaryOp,
    l: &AstExpr,
    r: &AstExpr,
    ty: &AstType,
    addr: Option<gndli_core::Address>,
) -> Option<AstExpr> {
    // 0. Constant-fold pure binary ops on two integer literals (e.g. `(0x1c & 0x1f)` -> `28`
    //    and `(32 - 28) & 0x1f` -> `4` produced by rotate lowering).
    if let (AstExprKind::IntLit(lv), AstExprKind::IntLit(rv)) = (&l.kind, &r.kind) {
        let bits = ty.bit_width().clamp(8, 128);
        let mask = gndli_ir::bit_mask(bits);
        let signed = matches!(ty, AstType::Int { signed: true, .. });
        let folded = match op {
            AstBinaryOp::BitAnd => Some((lv & rv) & mask),
            AstBinaryOp::BitOr => Some((lv | rv) & mask),
            AstBinaryOp::BitXor => Some((lv ^ rv) & mask),
            AstBinaryOp::Add => Some(lv.wrapping_add(*rv) & mask),
            AstBinaryOp::Sub => Some(lv.wrapping_sub(*rv) & mask),
            AstBinaryOp::Mul => Some(lv.wrapping_mul(*rv) & mask),
            AstBinaryOp::Shl if *rv < u128::from(bits) => Some(lv.wrapping_shl(*rv as u32) & mask),
            AstBinaryOp::Shr if *rv < u128::from(bits) && !signed => {
                Some((lv & mask).wrapping_shr(*rv as u32))
            }
            _ => None,
        };
        if let Some(v) = folded {
            return Some(AstExpr::int_lit(v, bits, signed, addr));
        }
    }

    // 0b. Collapse redundant full-width unsigned mask `x & 0xff` on `uint8_t` (etc.).
    if let Some(sim) = crate::ast_bit_simplify::simplify_bit_binary(op, l, r, ty, addr) {
        return Some(sim);
    }
    if op == AstBinaryOp::BitAnd
        && let AstExprKind::IntLit(m) = r.kind
        && let AstType::Int {
            bits: lb,
            signed: false,
        } = l.ty
        && lb <= 64
        && (m & gndli_ir::bit_mask(lb)) == gndli_ir::bit_mask(lb)
        && ty.bit_width() >= lb
    {
        if ty.bit_width() == lb {
            return Some(l.clone());
        }
        return Some(AstExpr::new(
            AstExprKind::Cast {
                target: ty.clone(),
                expr: Box::new(l.clone()),
            },
            ty.clone(),
            addr,
        ));
    }

    // 0c. Rotate-and-mask collapse: `((x >> r) | (x << s)) & mask` where `r + s == w`.
    if op == AstBinaryOp::BitAnd
        && let AstExprKind::IntLit(m) = r.kind
        && let AstExprKind::Binary {
            op: AstBinaryOp::BitOr,
            lhs: ol,
            rhs: or,
        } = &l.kind
        && let Some(simplified) = crate::ast_masks::try_fold_rot_mask(ol, or, m, ty, addr)
            .or_else(|| crate::ast_masks::try_fold_rot_mask(or, ol, m, ty, addr))
    {
        return Some(simplified);
    }

    // 0d. Shift-add/sub strength-reduction reversal: `(x << k) + x` -> `x * ((1<<k)+1)`,
    //     `(x << k) - x` -> `x * ((1<<k)-1)` for `1 <= k <= 6`, and `x + x` -> `x * 2`.
    if matches!(op, AstBinaryOp::Add | AstBinaryOp::Sub)
        && ty.is_int_or_bool()
        && !ty.is_ptr()
        && l.ty.bit_width() == ty.bit_width()
        && r.ty.bit_width() == ty.bit_width()
    {
        let bits = ty.bit_width().clamp(8, 128);
        let signed = matches!(ty, AstType::Int { signed: true, .. });
        let match_shl = |sh: &AstExpr, base: &AstExpr| -> Option<u32> {
            let AstExprKind::Binary {
                op: AstBinaryOp::Shl,
                lhs: sx,
                rhs: sk,
            } = &sh.kind
            else {
                return None;
            };
            let AstExprKind::IntLit(k) = sk.kind else {
                return None;
            };
            let k = u32::try_from(k).ok()?; // HYGIENE: out-of-range shift stays unchanged
            ((1..=6).contains(&k)
                && crate::ast_struct_opt::expr_struct_eq(sx, base, 0)
                && base.is_pure()
                && !base.ty.is_ptr())
            .then_some(k)
        };
        if op == AstBinaryOp::Add {
            if let Some(k) = match_shl(l, r) {
                return Some(crate::ast_masks::make_mul_lit(
                    r,
                    (1u128 << k) + 1,
                    bits,
                    signed,
                    ty,
                    addr,
                ));
            }
            if let Some(k) = match_shl(r, l) {
                return Some(crate::ast_masks::make_mul_lit(
                    l,
                    (1u128 << k) + 1,
                    bits,
                    signed,
                    ty,
                    addr,
                ));
            }
            if crate::ast_struct_opt::expr_struct_eq(l, r, 0)
                && l.is_pure()
                && !l.ty.is_ptr()
                && matches!(l.kind, AstExprKind::Var(_))
            {
                return Some(crate::ast_masks::make_mul_lit(l, 2, bits, signed, ty, addr));
            }
        } else if let Some(k) = match_shl(l, r)
            && k >= 2
        {
            return Some(crate::ast_masks::make_mul_lit(
                r,
                (1u128 << k) - 1,
                bits,
                signed,
                ty,
                addr,
            ));
        }
    }

    // 0e. `x - (x / d) * d` -> `x % d` for pure `x` and nonzero constant `d`, requiring matching
    //     explicit signedness and width across all operands (never crossing signed/unsigned casts).
    if op == AstBinaryOp::Sub
        && let AstType::Int { signed, bits } = *ty
        && l.ty == (AstType::Int { signed, bits })
        && r.ty == (AstType::Int { signed, bits })
        && let AstExprKind::Binary {
            op: AstBinaryOp::Mul,
            lhs: ml,
            rhs: mr,
        } = &r.kind
    {
        let target_ty = AstType::Int { signed, bits };
        let match_div = |div_e: &AstExpr, mul_k: &AstExpr| -> Option<u128> {
            let AstExprKind::IntLit(d) = mul_k.kind else {
                return None;
            };
            if d == 0 || div_e.ty != target_ty {
                return None;
            }
            let AstExprKind::Binary {
                op: AstBinaryOp::Div,
                lhs: dx,
                rhs: dk,
            } = &div_e.kind
            else {
                return None;
            };
            (matches!(dk.kind, AstExprKind::IntLit(v) if v == d)
                && dx.ty == target_ty
                && crate::ast_struct_opt::expr_struct_eq(dx, l, 0)
                && l.is_pure())
            .then_some(d)
        };
        if let Some(d) = match_div(ml, mr).or_else(|| match_div(mr, ml)) {
            return Some(AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::Rem,
                    lhs: Box::new(l.clone()),
                    rhs: Box::new(AstExpr::int_lit(d, bits.clamp(8, 128), signed, addr)),
                },
                target_ty,
                addr,
            ));
        }
    }

    // 0f. Unsigned `(x - c) < 1` -> `x == c` and `(x - c) >= 1` -> `x != c` for explicit unsigned
    //     types `>= 32` bits (excludes `Unknown` and narrow types subject to C11 signed promotion).
    if matches!(op, AstBinaryOp::Lt | AstBinaryOp::Ge)
        && matches!(r.kind, AstExprKind::IntLit(1))
        && !matches!(r.ty, AstType::Int { signed: true, .. })
        && let AstType::Int {
            signed: false,
            bits,
        } = l.ty
        && bits >= 32
        && let AstExprKind::Binary {
            op: AstBinaryOp::Sub,
            lhs: sx,
            rhs: sc,
        } = &l.kind
        && matches!(sc.kind, AstExprKind::IntLit(_))
        && sx.ty
            == (AstType::Int {
                signed: false,
                bits,
            })
    {
        return Some(AstExpr::new(
            AstExprKind::Binary {
                op: if op == AstBinaryOp::Lt {
                    AstBinaryOp::Eq
                } else {
                    AstBinaryOp::Ne
                },
                lhs: sx.clone(),
                rhs: sc.clone(),
            },
            AstType::Bool,
            addr,
        ));
    }

    // 0g. Fold 64-bit split add-with-carry high word:
    //     `hi32(a) + (hi32(b) + (uint8_t)((uint32_t)a + (uint32_t)b < (uint32_t)a))`
    //     -> `(uint32_t)((a + b) >> 32)`.
    if op == AstBinaryOp::Add
        && let Some(folded) = crate::ast_masks::try_fold_split_add64_hi(l, r, ty, addr)
    {
        return Some(folded);
    }

    // 1. Merge chained `BitAnd` masks: `(x & m1) & m2` -> `x & (m1 & m2)` (and `0` when disjoint).
    if op == AstBinaryOp::BitAnd
        && let AstExprKind::IntLit(m2) = r.kind
        && let AstExprKind::Binary {
            op: AstBinaryOp::BitAnd,
            lhs: x,
            rhs: m1_e,
        } = &l.kind
        && let AstExprKind::IntLit(m1) = m1_e.kind
    {
        let comb = m1 & m2;
        let bits = ty.bit_width().clamp(8, 128);
        if comb == 0 && x.is_pure() {
            return Some(AstExpr::int_lit(0, bits, false, addr));
        }
        return Some(AstExpr::new(
            AstExprKind::Binary {
                op: AstBinaryOp::BitAnd,
                lhs: x.clone(),
                rhs: Box::new(AstExpr::int_lit(comb, bits, false, addr)),
            },
            ty.clone(),
            addr,
        ));
    }

    // 2. `((x & m1) | y) & m2` -> `y & m2` when `m1 & m2 == 0` and `x` is pure (e.g. `movsd`
    //    inserting low 64 bits then masking `& 0xffff_ffff_ffff_ffff`).
    if op == AstBinaryOp::BitAnd
        && let AstExprKind::IntLit(m2) = r.kind
        && let AstExprKind::Binary {
            op: AstBinaryOp::BitOr,
            lhs: ol,
            rhs: or,
        } = &l.kind
    {
        let bits = ty.bit_width().clamp(8, 128);
        if let AstExprKind::Binary {
            op: AstBinaryOp::BitAnd,
            lhs: x,
            rhs: m1_e,
        } = &ol.kind
            && let AstExprKind::IntLit(m1) = m1_e.kind
            && (m1 & m2) == 0
            && x.is_pure()
        {
            if m2 == u128::from(u64::MAX)
                && or.ty.bit_width() <= 64
                && matches!(or.ty, AstType::Int { signed: false, .. })
            {
                return Some((**or).clone());
            }
            if m2 == u128::from(u64::MAX)
                && let AstExprKind::Cast { expr: inner, .. } = &or.kind
                && inner.ty.bit_width() <= 64
                && matches!(inner.ty, AstType::Int { signed: false, .. })
            {
                return Some((**or).clone());
            }
            return Some(AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::BitAnd,
                    lhs: or.clone(),
                    rhs: Box::new(AstExpr::int_lit(m2, bits, false, addr)),
                },
                ty.clone(),
                addr,
            ));
        }
    }

    // 3. Simplify `((bool_expr) as u8) == 0` / `false` / `1` / `true` (and `!=`).
    if matches!(op, AstBinaryOp::Eq | AstBinaryOp::Ne) {
        if let Some((b_expr, cmp_val)) =
            extract_cast_bool_cmp(l, r).or_else(|| extract_cast_bool_cmp(r, l))
        {
            let want_true = (op == AstBinaryOp::Eq) == cmp_val;
            return Some(if want_true {
                b_expr.clone()
            } else {
                negate_ast_expr(b_expr.clone())
            });
        }
        // `((uint8_t)a & (uint8_t)b) == 1` -> `a && b`, `== 0` -> `!(a && b)`.
        if let Some(c) = as_zero_or_one(r)
            && let AstExprKind::Binary {
                op: bop @ (AstBinaryOp::BitAnd | AstBinaryOp::BitOr),
                lhs: bl,
                rhs: br,
            } = &l.kind
            && let (Some(ab), Some(bb)) = (unwrap_bool_cast(bl), unwrap_bool_cast(br))
            && bb.is_pure()
        {
            let log_op = if *bop == AstBinaryOp::BitAnd {
                AstBinaryOp::LogAnd
            } else {
                AstBinaryOp::LogOr
            };
            let combined = AstExpr::new(
                AstExprKind::Binary {
                    op: log_op,
                    lhs: Box::new(ab.clone()),
                    rhs: Box::new(bb.clone()),
                },
                AstType::Bool,
                addr,
            );
            let want_true = (op == AstBinaryOp::Eq) == (c == 1);
            return Some(if want_true {
                combined
            } else {
                negate_ast_expr(combined)
            });
        }
    }

    // 4. Signed division by 2: `((int32_t)((x >> 31) + x)) >> 1` -> `x / 2` (and 64-bit).
    if op == AstBinaryOp::Shr
        && let AstExprKind::IntLit(1) = r.kind
        && matches!(
            ty,
            AstType::Int {
                signed: true,
                bits: 32 | 64
            }
        )
    {
        let w = ty.bit_width();
        let inner = strip_same_width_int_cast(l, w);
        if let AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs: al,
            rhs: ar,
        } = &inner.kind
            && let Some(x) = match_signed_sign_bit_add(al, ar, w)
                .or_else(|| match_signed_sign_bit_add(ar, al, w))
            && x.is_pure()
        {
            let sx = AstExpr::new(
                AstExprKind::Cast {
                    target: AstType::sint(w),
                    expr: Box::new(x.clone()),
                },
                AstType::sint(w),
                addr,
            );
            return Some(AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::Div,
                    lhs: Box::new(if x.ty == AstType::sint(w) {
                        x.clone()
                    } else {
                        sx
                    }),
                    rhs: Box::new(AstExpr::int_lit(2, w, true, addr)),
                },
                AstType::sint(w),
                addr,
            ));
        }
    }

    // 5. Granlund-Montgomery unsigned divisibility test:
    //    `(x * M) < T` -> `x % d == 0`, `(x * M) >= T` -> `x % d != 0` for odd `3 <= d <= 1024`.
    if matches!(
        op,
        AstBinaryOp::Lt | AstBinaryOp::Le | AstBinaryOp::Gt | AstBinaryOp::Ge
    ) && let AstExprKind::IntLit(bound) = r.kind
        && let AstExprKind::Binary {
            op: AstBinaryOp::Mul,
            lhs: ml,
            rhs: mr,
        } = &l.kind
    {
        let (x_expr, magic) = match (&ml.kind, &mr.kind) {
            (_, AstExprKind::IntLit(m)) => (ml.as_ref(), *m),
            (AstExprKind::IntLit(m), _) => (mr.as_ref(), *m),
            _ => return None,
        };
        if matches!(
            l.ty,
            AstType::Int {
                bits: 32,
                signed: false
            }
        ) && let (Ok(m32), Ok(b32)) = (u32::try_from(magic), u32::try_from(bound))
            && (m32 & 1) == 1
        {
            let thresh = match op {
                AstBinaryOp::Lt | AstBinaryOp::Ge => Some(b32.wrapping_sub(1)),
                AstBinaryOp::Le | AstBinaryOp::Gt => Some(b32),
                _ => None,
            };
            if let Some(t) = thresh
                && t >= 4
            {
                let d = u32::MAX / t;
                if (3..=1024).contains(&d)
                    && (d & 1) == 1
                    && d.wrapping_mul(m32) == 1
                    && u32::MAX / d == t
                {
                    let is_eq = matches!(op, AstBinaryOp::Lt | AstBinaryOp::Le);
                    let rem = AstExpr::new(
                        AstExprKind::Binary {
                            op: AstBinaryOp::Rem,
                            lhs: Box::new(x_expr.clone()),
                            rhs: Box::new(AstExpr::int_lit(u128::from(d), 32, false, addr)),
                        },
                        AstType::uint(32),
                        addr,
                    );
                    return Some(AstExpr::new(
                        AstExprKind::Binary {
                            op: if is_eq {
                                AstBinaryOp::Eq
                            } else {
                                AstBinaryOp::Ne
                            },
                            lhs: Box::new(rem),
                            rhs: Box::new(AstExpr::int_lit(0, 32, false, addr)),
                        },
                        AstType::Bool,
                        addr,
                    ));
                }
            }
        }
    }

    None
}

fn unwrap_bool_cast(expr: &AstExpr) -> Option<&AstExpr> {
    match &expr.kind {
        AstExprKind::Binary { op, .. } if op.is_boolean() => Some(expr),
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            ..
        } => Some(expr),
        AstExprKind::BoolLit(_) => Some(expr),
        AstExprKind::Cast { expr: inner, .. } => unwrap_bool_cast(inner),
        _ => None,
    }
}

fn as_zero_or_one(expr: &AstExpr) -> Option<u8> {
    match &expr.kind {
        AstExprKind::IntLit(0) | AstExprKind::BoolLit(false) => Some(0),
        AstExprKind::IntLit(1) | AstExprKind::BoolLit(true) => Some(1),
        AstExprKind::Cast { expr: inner, .. } => as_zero_or_one(inner),
        _ => None,
    }
}

fn extract_cast_bool_cmp<'a>(a: &'a AstExpr, b: &'a AstExpr) -> Option<(&'a AstExpr, bool)> {
    let val = as_zero_or_one(b)?;
    let inner = match &a.kind {
        AstExprKind::Cast { expr, .. } => unwrap_bool_cast(expr)?,
        _ if a.ty == AstType::Bool => a,
        _ => return None,
    };
    Some((inner, val == 1))
}

fn strip_same_width_int_cast(expr: &AstExpr, w: u16) -> &AstExpr {
    let mut cur = expr;
    while let AstExprKind::Cast {
        target,
        expr: inner,
    } = &cur.kind
    {
        if target.bit_width() == w && target.is_int_or_bool() && inner.ty.bit_width() == w {
            cur = inner;
        } else {
            break;
        }
    }
    cur
}

fn match_signed_sign_bit_add<'a>(
    shift_side: &'a AstExpr,
    x_side: &'a AstExpr,
    w: u16,
) -> Option<&'a AstExpr> {
    let s = strip_same_width_int_cast(shift_side, w);
    let AstExprKind::Binary {
        op: AstBinaryOp::Shr,
        lhs,
        rhs,
    } = &s.kind
    else {
        return None;
    };
    let AstExprKind::IntLit(k) = rhs.kind else {
        return None;
    };
    if k != u128::from(w - 1) {
        return None;
    }
    // Require strictly unsigned logical right shift (`(uint32_t)x >> 31 == 0 or 1`), NOT arithmetic shift.
    if !matches!(lhs.ty, AstType::Int { signed: false, .. }) {
        return None;
    }
    let lx = strip_same_width_int_cast(lhs, w);
    let rx = strip_same_width_int_cast(x_side, w);
    (lx == rx).then_some(rx)
}

/// Collapse full-width 128-bit lane-insert chains (e.g. x86 SSE `movdqu`/`movaps` lifted as 4
/// 32-bit `((dst & ~lane_mask) | (u128)(u32)(src >> shift & 0xffffffff) << shift)` updates) back
/// to `src` (or `0` when every lane is zeroed).
fn try_collapse_128_lanes(root: &AstExpr) -> Option<AstExpr> {
    if root.ty.bit_width() != 128 {
        return None;
    }
    let mut lanes: [Option<AstExpr>; 4] = [None, None, None, None];
    let mut cur = root;
    let mut steps = 0usize;
    while steps < 16 {
        steps += 1;
        match &cur.kind {
            AstExprKind::Binary {
                op: AstBinaryOp::BitOr,
                lhs,
                rhs,
            } => {
                let (lane_idx, src_lane) = parse_u128_lane_insert(rhs)?;
                if lanes[lane_idx].is_none() {
                    lanes[lane_idx] = Some(src_lane);
                }
                let lane_clear = !(u128::from(u32::MAX) << (lane_idx * 32));
                if let AstExprKind::Binary {
                    op: AstBinaryOp::BitAnd,
                    lhs: prev,
                    rhs: mask_e,
                } = &lhs.kind
                    && let AstExprKind::IntLit(m) = mask_e.kind
                    && m == lane_clear
                {
                    cur = prev;
                    continue;
                }
                break;
            }
            _ => break,
        }
    }
    let l0 = lanes[0].as_ref()?;
    let l1 = lanes[1].as_ref()?;
    let l2 = lanes[2].as_ref()?;
    let l3 = lanes[3].as_ref()?;
    let (base0, sh0) = parse_lane_extract(l0)?;
    let (base1, sh1) = parse_lane_extract(l1)?;
    let (base2, sh2) = parse_lane_extract(l2)?;
    let (base3, sh3) = parse_lane_extract(l3)?;
    if sh0 == 0
        && sh1 == 32
        && sh2 == 64
        && sh3 == 96
        && base0 == base1
        && base0 == base2
        && base0 == base3
        && base0.is_pure()
        && base0.ty.bit_width() == 128
    {
        return Some(base0.clone());
    }
    None
}

fn parse_u128_lane_insert(expr: &AstExpr) -> Option<(usize, AstExpr)> {
    if let AstExprKind::Binary {
        op: AstBinaryOp::Shl,
        lhs,
        rhs,
    } = &expr.kind
        && let AstExprKind::IntLit(sh) = rhs.kind
        && matches!(sh, 32 | 64 | 96)
    {
        return Some(((sh / 32) as usize, (**lhs).clone()));
    }
    Some((0, expr.clone()))
}

fn parse_lane_extract(expr: &AstExpr) -> Option<(&AstExpr, u32)> {
    let mut cur = expr;
    while let AstExprKind::Cast { expr: inner, .. } = &cur.kind {
        cur = inner;
    }
    if let AstExprKind::Binary {
        op: AstBinaryOp::BitAnd,
        lhs,
        rhs,
    } = &cur.kind
        && matches!(rhs.kind, AstExprKind::IntLit(m) if m == u128::from(u32::MAX))
    {
        cur = lhs;
    }
    while let AstExprKind::Cast { expr: inner, .. } = &cur.kind {
        cur = inner;
    }
    if let AstExprKind::Binary {
        op: AstBinaryOp::Shr,
        lhs,
        rhs,
    } = &cur.kind
        && let AstExprKind::IntLit(sh) = rhs.kind
        && matches!(sh, 0 | 32 | 64 | 96)
    {
        let mut base = lhs.as_ref();
        while let AstExprKind::Cast { expr: inner, .. } = &base.kind {
            base = inner;
        }
        return Some((base, sh as u32));
    }
    Some((cur, 0))
}

/// Hoist identical trailing statements out of `if (c) { A...; T; } else { B...; T; }`.
fn hoist_common_tails(stmts: Vec<AstStmt>, depth: usize) -> Vec<AstStmt> {
    if depth > MAX_AST_DEPTH {
        return stmts;
    }
    let mut out = Vec::with_capacity(stmts.len());
    for s in stmts {
        let addr = s.origin_addr;
        match s.kind {
            AstStmtKind::If {
                cond,
                then_body,
                else_body: Some(eb),
            } => {
                let mut tb = hoist_common_tails(then_body, depth + 1);
                let mut eb = hoist_common_tails(eb, depth + 1);
                let mut hoisted = Vec::new();
                loop {
                    let can_hoist = match (tb.last(), eb.last()) {
                        (Some(tl), Some(el)) => {
                            crate::ast_struct_opt::stmt_struct_eq(tl, el, 0)
                                && !matches!(
                                    tl.kind,
                                    AstStmtKind::VarDecl { .. } | AstStmtKind::Label(_)
                                )
                                && !stmt_uses_branch_local(tl, &tb[..tb.len() - 1])
                                && !stmt_uses_branch_local(el, &eb[..eb.len() - 1])
                        }
                        _ => false,
                    };
                    if !can_hoist {
                        break;
                    }
                    if let Some(popped) = tb.pop() {
                        hoisted.push(popped);
                    }
                    let _ = eb.pop(); // HYGIENE: matched `eb.last()` above
                }
                hoisted.reverse();
                if tb.is_empty() && eb.is_empty() {
                    if !cond.is_pure() {
                        out.push(AstStmt::new(AstStmtKind::Expr(cond), addr));
                    }
                } else {
                    out.push(AstStmt::new(
                        AstStmtKind::If {
                            cond,
                            then_body: tb,
                            else_body: (!eb.is_empty()).then_some(eb),
                        },
                        addr,
                    ));
                }
                out.extend(hoisted);
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body: None,
            } => out.push(AstStmt::new(
                AstStmtKind::If {
                    cond,
                    then_body: hoist_common_tails(then_body, depth + 1),
                    else_body: None,
                },
                addr,
            )),
            AstStmtKind::While { cond, body } => out.push(AstStmt::new(
                AstStmtKind::While {
                    cond,
                    body: hoist_common_tails(body, depth + 1),
                },
                addr,
            )),
            AstStmtKind::DoWhile { body, cond } => out.push(AstStmt::new(
                AstStmtKind::DoWhile {
                    body: hoist_common_tails(body, depth + 1),
                    cond,
                },
                addr,
            )),
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => out.push(AstStmt::new(
                AstStmtKind::For {
                    init,
                    cond,
                    step,
                    body: hoist_common_tails(body, depth + 1),
                },
                addr,
            )),
            AstStmtKind::Switch {
                selector,
                mut arms,
                default,
            } => {
                for a in &mut arms {
                    let ab = core::mem::take(&mut a.body);
                    a.body = hoist_common_tails(ab, depth + 1);
                }
                out.push(AstStmt::new(
                    AstStmtKind::Switch {
                        selector,
                        arms,
                        default: default.map(|d| hoist_common_tails(d, depth + 1)),
                    },
                    addr,
                ));
            }
            AstStmtKind::Block(b) => {
                out.push(AstStmt::new(
                    AstStmtKind::Block(hoist_common_tails(b, depth + 1)),
                    addr,
                ));
            }
            other => out.push(AstStmt::new(other, addr)),
        }
    }
    out
}

fn stmt_uses_branch_local(stmt: &AstStmt, prefix: &[AstStmt]) -> bool {
    let decls: FastSet<String> = {
        let mut d = new_fast_set();
        for s in prefix {
            if let AstStmtKind::VarDecl { var, .. } = &s.kind {
                d.insert(var.name.clone());
            }
        }
        d
    };
    if decls.is_empty() {
        return false;
    }
    let mut used = BTreeSet::new();
    crate::ast_cleanup::collect_used_vars_stmts(core::slice::from_ref(stmt), &mut used, 0);
    decls.iter().any(|d| used.contains(d))
}

/// Flatten nested `if (c) { <big>; } else { r = k; } return r;` and `if (c) { <big>; return x; } return k;`
/// guard pyramids into crisp sequential early-return guard clauses.
fn flatten_early_returns(
    mut stmts: Vec<AstStmt>,
    var_types: &BTreeMap<String, AstType>,
    at_tail: bool,
    depth: usize,
) -> Vec<AstStmt> {
    if depth > MAX_AST_DEPTH {
        return stmts;
    }
    // Distribute `if (c) { A } else { r = K; } return r;` into `if (!c) { return K; } A; return r;`.
    if at_tail && stmts.len() >= 2 {
        loop {
            let n = stmts.len();
            if n < 2 {
                break;
            }
            let ret_var = match &stmts[n - 1].kind {
                AstStmtKind::Return(Some(AstExpr {
                    kind: AstExprKind::Var(rv),
                    ..
                })) => rv.clone(),
                _ => break,
            };
            let flip = if let AstStmtKind::If {
                ref cond,
                ref then_body,
                else_body: Some(ref eb),
            } = stmts[n - 2].kind
                && eb.len() == 1
                && let AstStmtKind::Assign {
                    lhs:
                        AstExpr {
                            kind: AstExprKind::Var(ref lv),
                            ty: ref lhs_ty,
                            ..
                        },
                    ref rhs,
                } = eb[0].kind
                && lv == &ret_var
                && (then_body.len() >= 2
                    || (then_body.len() == 1
                        && matches!(then_body[0].kind, AstStmtKind::If { .. })))
            {
                let target_ty = var_types.get(lv).unwrap_or(lhs_ty);
                let k_expr = crate::ast_simplify::cast_to_assign_lhs(rhs.clone(), target_ty);
                Some((
                    stmts[n - 2].origin_addr,
                    negate_ast_expr(cond.clone()),
                    k_expr,
                    then_body.clone(),
                ))
            } else {
                None
            };
            if let Some((addr, neg_c, k_expr, tb)) = flip {
                let ret_stmt = stmts
                    .pop()
                    .unwrap_or_else(|| AstStmt::new(AstStmtKind::Return(None), addr));
                stmts.pop();
                stmts.push(AstStmt::new(
                    AstStmtKind::If {
                        cond: neg_c,
                        then_body: vec![AstStmt::new(AstStmtKind::Return(Some(k_expr)), addr)],
                        else_body: None,
                    },
                    addr,
                ));
                stmts.extend(tb);
                stmts.push(ret_stmt);
                continue;
            }
            break;
        }
        // Also flip `if (c) { <big>; return x; } return k;` -> `if (!c) { return k; } <big>; return x;`.
        let n = stmts.len();
        if n >= 2
            && matches!(stmts[n - 1].kind, AstStmtKind::Return(_))
            && let AstStmtKind::If {
                ref cond,
                ref then_body,
                else_body: None,
            } = stmts[n - 2].kind
            && then_body.len() >= 3
            && then_body.last().is_some_and(AstStmt::terminates)
        {
            let addr = stmts[n - 2].origin_addr;
            let neg_c = negate_ast_expr(cond.clone());
            let tb = then_body.clone();
            let short_ret = stmts
                .pop()
                .unwrap_or_else(|| AstStmt::new(AstStmtKind::Return(None), addr));
            stmts.pop();
            stmts.push(AstStmt::new(
                AstStmtKind::If {
                    cond: neg_c,
                    then_body: vec![short_ret],
                    else_body: None,
                },
                addr,
            ));
            stmts.extend(tb);
            return flatten_early_returns(stmts, var_types, true, depth + 1);
        }
    }
    stmts
}
