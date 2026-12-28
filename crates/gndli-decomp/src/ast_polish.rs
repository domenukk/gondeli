//! Expression-level AST polish passes and RO string-literal substitution.

use std::collections::BTreeSet;

use gndli_core::{Address, AddressSpaceId, ProgramView};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp,
    MAX_AST_DEPTH, PolishConfig, read_ro_c_string, sanitize_c_ident,
};
use crate::ast_cleanup::{
    canonicalize_for_stmts, collect_goto_labels, deduplicate_var_names, prune_branches_stmts,
    prune_unused_locals, rename_loop_counters, strip_unused_labels,
};
use crate::ast_switch::recover_ast_switches;

/// Run all enabled AST polish passes over `func` in deterministic order.
pub fn polish_ast(func: &mut AstFunc, view: Option<&ProgramView>, config: &PolishConfig) {
    func.name = sanitize_c_ident(&func.name, &format!("sub_{:x}", func.entry.offset));
    for (idx, param) in func.params.iter_mut().enumerate() {
        param.name = sanitize_c_ident(&param.name, &format!("param_{}", idx + 1));
    }
    for (idx, local) in func.locals.iter_mut().enumerate() {
        local.name = sanitize_c_ident(&local.name, &format!("var_{}", idx + 1));
    }

    // Substitute RO string literals first so cast/comparison simplification can see them.
    if config.substitute_strings
        && let Some(pv) = view
    {
        substitute_strings_stmts(&mut func.body, pv, config.ram_space, 0);
    }

    // Drop dead/write-only writes & fold `x = e; return x;`, then propagate single-use locals.
    crate::ast_simplify::eliminate_dead_writes_and_ret_copy(func);
    crate::ast_simplify::propagate_single_use_locals(func);

    // Expression-level polish (casts + boolean simplification + negation folding).
    if config.elide_casts || config.simplify_booleans {
        polish_exprs_stmts(&mut func.body, config, 0);
    }

    // Statement-level polish: empty branches, redundant else, for-loop canonicalization.
    let mut body = core::mem::take(&mut func.body);
    if config.prune_branches {
        body = prune_branches_stmts(body, 0);
        body = recover_ast_switches(body, 0);
    }
    if config.canonicalize_for {
        body = canonicalize_for_stmts(body, 0);
    }
    // Re-run boolean simplification once after `if (c) {} else { B }` flips.
    if config.simplify_booleans {
        polish_exprs_stmts(&mut body, config, 0);
    }
    // Thread trivial `goto L;` -> `return e;` / `goto L2;`, run bounded goto elimination, and
    // remove unreferenced labels.
    body = crate::ast_loops::thread_trivial_gotos(body);
    body = crate::strip_goto::strip_strict_goto(body);
    let mut used_labels = BTreeSet::new();
    collect_goto_labels(&body, &mut used_labels, 0);
    body = strip_unused_labels(body, &used_labels, 0);

    // Trim trailing void `return;` for clean C11 presentation.
    if func.ret_ty == AstType::Void {
        while matches!(
            body.last().map(|s| &s.kind),
            Some(AstStmtKind::Return(None))
        ) {
            body.pop();
        }
    }

    func.body = body;
    // Readability passes (128-bit lane collapse, dead partial-register masks, common-tail hoist,
    // flat early returns, signed `/ 2`, magic mod-checks, bool-cast folding).
    crate::ast_readability::run_readability_passes(func);
    // Second pass after branch/loop/readability passes exposes newly dead or single-use temps.
    if config.prune_branches {
        let _pruned = crate::strip_goto_const::prune_flow_const_branches(func);
        let _mod8 = crate::display_align_opt::prune_mod8_neg_offset_guards(func);
        let bp = core::mem::take(&mut func.body);
        let bp = crate::strip_goto::strip_strict_goto(bp);
        let bp = prune_branches_stmts(bp, 0);
        func.body = recover_ast_switches(bp, 0);
    }
    crate::display_c_types::collapse_hi64_only_u128_locals(func);
    crate::ast_simplify::eliminate_dead_writes_and_ret_copy(func);
    crate::ast_simplify::propagate_single_use_locals(func);
    crate::ast_readability::rewrite_exprs_stmts(&mut func.body, 0);
    if config.canonicalize_for {
        let b2 = core::mem::take(&mut func.body);
        func.body = canonicalize_for_stmts(b2, 0);
    }
    if let Some(pv) = view {
        crate::export_types::substitute_enum_constants(func, pv);
    }

    if config.clean_loop_names {
        rename_loop_counters(func);
    }

    if config.tighten_locals {
        prune_unused_locals(func);
        deduplicate_var_names(func);
        crate::ast_loops::sink_declarations_to_first_def(func);
    }
}

fn substitute_strings_stmts(
    stmts: &mut [AstStmt],
    view: &ProgramView,
    ram_space: AddressSpaceId,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for stmt in stmts {
        match &mut stmt.kind {
            AstStmtKind::Expr(e) => substitute_strings_expr(e, view, ram_space, false, depth + 1),
            AstStmtKind::Assign { lhs, rhs } => {
                let expect_str = matches!(lhs.ty, AstType::Ptr { .. })
                    || matches!(&lhs.ty, AstType::Named { name, .. } if name == "const char *");
                substitute_strings_expr(lhs, view, ram_space, false, depth + 1);
                substitute_strings_expr(rhs, view, ram_space, expect_str, depth + 1);
            }
            AstStmtKind::VarDecl { var, init: Some(e) } => {
                substitute_strings_expr(e, view, ram_space, var.ty.is_ptr(), depth + 1);
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                substitute_strings_expr(cond, view, ram_space, false, depth + 1);
                substitute_strings_stmts(then_body, view, ram_space, depth + 1);
                if let Some(eb) = else_body {
                    substitute_strings_stmts(eb, view, ram_space, depth + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                substitute_strings_expr(cond, view, ram_space, false, depth + 1);
                substitute_strings_stmts(body, view, ram_space, depth + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    substitute_strings_stmts(core::slice::from_mut(i), view, ram_space, depth + 1);
                }
                if let Some(c) = cond {
                    substitute_strings_expr(c, view, ram_space, false, depth + 1);
                }
                if let Some(s) = step {
                    substitute_strings_stmts(core::slice::from_mut(s), view, ram_space, depth + 1);
                }
                substitute_strings_stmts(body, view, ram_space, depth + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                substitute_strings_expr(selector, view, ram_space, false, depth + 1);
                for arm in arms {
                    substitute_strings_stmts(&mut arm.body, view, ram_space, depth + 1);
                }
                if let Some(d) = default {
                    substitute_strings_stmts(d, view, ram_space, depth + 1);
                }
            }
            AstStmtKind::Return(Some(e)) => {
                substitute_strings_expr(e, view, ram_space, e.ty.is_ptr(), depth + 1);
            }
            AstStmtKind::Block(inner) => {
                substitute_strings_stmts(inner, view, ram_space, depth + 1);
            }
            AstStmtKind::VarDecl { init: None, .. }
            | AstStmtKind::Break
            | AstStmtKind::Continue
            | AstStmtKind::Goto(_)
            | AstStmtKind::Label(_)
            | AstStmtKind::Return(None)
            | AstStmtKind::Comment(_) => {}
        }
    }
}

fn is_char_ptr_type(ty: &AstType) -> bool {
    match ty {
        AstType::Named { name, .. } if name == "const char *" || name == "char *" => true,
        AstType::Ptr { pointee, .. } => matches!(
            pointee.as_ref(),
            AstType::Int { bits: 8, .. } | AstType::Void
        ),
        _ => false,
    }
}

fn substitute_strings_expr(
    expr: &mut AstExpr,
    view: &ProgramView,
    ram_space: AddressSpaceId,
    in_ptr_context: bool,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    let want_str = in_ptr_context || is_char_ptr_type(&expr.ty);
    match &mut expr.kind {
        AstExprKind::IntLit(val) => {
            if want_str
                && let Ok(off) = u64::try_from(*val)
                && off >= 0x100
            {
                let addr = Address::new(ram_space, off);
                let has_named_sym = view
                    .symbols_at(addr)
                    .iter()
                    .any(|s| !s.name.is_empty() && !crate::export_rodata::is_mapping_symbol(s));
                if !has_named_sym && let Some(text) = read_ro_c_string(view, addr) {
                    expr.kind = AstExprKind::StrLit(text);
                    expr.ty = AstType::c_str();
                }
            }
        }
        AstExprKind::Cast {
            target,
            expr: inner,
        } => {
            let cast_ptr = is_char_ptr_type(target);
            substitute_strings_expr(inner, view, ram_space, cast_ptr || want_str, depth + 1);
            if matches!(inner.kind, AstExprKind::StrLit(_)) && cast_ptr {
                let text = match &inner.kind {
                    AstExprKind::StrLit(s) => s.clone(),
                    _ => return,
                };
                expr.kind = AstExprKind::StrLit(text);
                expr.ty = AstType::c_str();
            }
        }
        AstExprKind::Call { callee, args, .. } => {
            let callee_name = match &callee.kind {
                AstExprKind::Global { name, .. } | AstExprKind::Var(name) => Some(name.as_str()),
                _ => None,
            };
            let is_str_fn = callee_name.is_some_and(takes_string_arg);
            for arg in args.iter_mut() {
                substitute_strings_expr(
                    arg,
                    view,
                    ram_space,
                    is_str_fn || is_char_ptr_type(&arg.ty),
                    depth + 1,
                );
            }
        }
        AstExprKind::Unary { arg, .. } => {
            substitute_strings_expr(arg, view, ram_space, false, depth + 1);
        }
        AstExprKind::Binary { op, lhs, rhs } => {
            // Never turn a raw address in a pointer comparison (e.g. loop end sentinel
            // `p != msg + 28`) into a distinct string literal, which breaks pointer identity.
            if matches!(
                op,
                AstBinaryOp::Eq
                    | AstBinaryOp::Ne
                    | AstBinaryOp::Lt
                    | AstBinaryOp::Le
                    | AstBinaryOp::Gt
                    | AstBinaryOp::Ge
            ) {
                return;
            }
            substitute_strings_expr(lhs, view, ram_space, false, depth + 1);
            substitute_strings_expr(rhs, view, ram_space, false, depth + 1);
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            substitute_strings_expr(cond, view, ram_space, false, depth + 1);
            substitute_strings_expr(then_expr, view, ram_space, want_str, depth + 1);
            substitute_strings_expr(else_expr, view, ram_space, want_str, depth + 1);
        }
        AstExprKind::Index { base, index } => {
            substitute_strings_expr(base, view, ram_space, false, depth + 1);
            substitute_strings_expr(index, view, ram_space, false, depth + 1);
        }
        AstExprKind::Member { base, .. } => {
            substitute_strings_expr(base, view, ram_space, false, depth + 1);
        }
        AstExprKind::BoolLit(_)
        | AstExprKind::FloatLit { .. }
        | AstExprKind::StrLit(_)
        | AstExprKind::Var(_)
        | AstExprKind::Global { .. }
        | AstExprKind::Raw(_) => {}
    }
}

fn takes_string_arg(name: &str) -> bool {
    let base = name
        .split('@')
        .next()
        .unwrap_or(name)
        .trim_start_matches('_');
    matches!(
        base,
        "printf"
            | "fprintf"
            | "sprintf"
            | "snprintf"
            | "scanf"
            | "fscanf"
            | "sscanf"
            | "puts"
            | "fputs"
            | "strlen"
            | "strcmp"
            | "strncmp"
            | "strcpy"
            | "strncpy"
            | "strcat"
            | "strchr"
            | "strstr"
            | "strdup"
            | "fopen"
            | "perror"
            | "system"
            | "getenv"
            | "atoi"
            | "atol"
            | "strtol"
            | "strtoul"
            | "memcpy"
            | "memcmp"
    )
}

fn polish_exprs_stmts(stmts: &mut [AstStmt], config: &PolishConfig, depth: usize) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for stmt in stmts {
        match &mut stmt.kind {
            AstStmtKind::Expr(e) => {
                *e = polish_expr(e.clone(), false, config, 0);
            }
            AstStmtKind::Assign { lhs, rhs } => {
                *lhs = polish_expr(lhs.clone(), false, config, 0);
                let mut r = polish_expr(rhs.clone(), lhs.ty == AstType::Bool, config, 0);
                if config.elide_casts {
                    r = strip_implicit_widening(r, &lhs.ty);
                    r = crate::ast_loops::strip_low_bits_casts(r, &lhs.ty);
                }
                *rhs = r;
            }
            AstStmtKind::VarDecl { var, init: Some(e) } => {
                let mut r = polish_expr(e.clone(), var.ty == AstType::Bool, config, 0);
                if config.elide_casts {
                    r = strip_implicit_widening(r, &var.ty);
                }
                *e = r;
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                *cond = polish_expr(cond.clone(), true, config, 0);
                polish_exprs_stmts(then_body, config, depth + 1);
                if let Some(eb) = else_body {
                    polish_exprs_stmts(eb, config, depth + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                *cond = polish_expr(cond.clone(), true, config, 0);
                polish_exprs_stmts(body, config, depth + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    polish_exprs_stmts(core::slice::from_mut(i), config, depth + 1);
                }
                if let Some(c) = cond {
                    *c = polish_expr(c.clone(), true, config, 0);
                }
                if let Some(s) = step {
                    polish_exprs_stmts(core::slice::from_mut(s), config, depth + 1);
                }
                polish_exprs_stmts(body, config, depth + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                *selector = polish_expr(selector.clone(), false, config, 0);
                for arm in arms {
                    polish_exprs_stmts(&mut arm.body, config, depth + 1);
                }
                if let Some(d) = default {
                    polish_exprs_stmts(d, config, depth + 1);
                }
            }
            AstStmtKind::Return(Some(e)) => {
                let mut r = polish_expr(e.clone(), false, config, 0);
                if config.elide_casts
                    && let AstExprKind::Cast {
                        target:
                            AstType::Int {
                                bits: 64,
                                signed: false,
                            },
                        expr: inner,
                    } = &r.kind
                    && matches!(
                        inner.ty,
                        AstType::Int {
                            bits: 1..=64,
                            signed: false
                        }
                    )
                {
                    r = (**inner).clone();
                }
                *e = r;
            }
            AstStmtKind::Block(inner) => polish_exprs_stmts(inner, config, depth + 1),
            AstStmtKind::VarDecl { init: None, .. }
            | AstStmtKind::Break
            | AstStmtKind::Continue
            | AstStmtKind::Goto(_)
            | AstStmtKind::Label(_)
            | AstStmtKind::Return(None)
            | AstStmtKind::Comment(_) => {}
        }
    }
}

fn polish_expr(expr: AstExpr, in_bool_ctx: bool, config: &PolishConfig, depth: usize) -> AstExpr {
    if depth > MAX_AST_DEPTH {
        return expr;
    }
    let addr = expr.origin_addr;
    let ty = expr.ty;
    let type_id = expr.type_id;

    let mut cur = match expr.kind {
        AstExprKind::Unary { op, arg } => {
            let child_bool = op == AstUnaryOp::LogNot;
            let inner = polish_expr(*arg, child_bool, config, depth + 1);
            if config.simplify_booleans && op == AstUnaryOp::LogNot {
                match inner.kind {
                    AstExprKind::BoolLit(b) => AstExpr::bool_lit(!b, addr),
                    AstExprKind::Unary {
                        op: AstUnaryOp::LogNot,
                        arg: inner2,
                    } if inner2.ty == AstType::Bool || in_bool_ctx => *inner2,
                    AstExprKind::Binary { op: bop, lhs, rhs } if bop.negated_cmp().is_some() => {
                        AstExpr {
                            kind: AstExprKind::Binary {
                                op: bop.negated_cmp().unwrap_or(bop),
                                lhs,
                                rhs,
                            },
                            ty: AstType::Bool,
                            type_id,
                            origin_addr: addr,
                        }
                    }
                    AstExprKind::Binary {
                        op: AstBinaryOp::Sub,
                        lhs,
                        rhs,
                    } if in_bool_ctx => AstExpr {
                        kind: AstExprKind::Binary {
                            op: AstBinaryOp::Eq,
                            lhs,
                            rhs,
                        },
                        ty: AstType::Bool,
                        type_id,
                        origin_addr: addr,
                    },
                    AstExprKind::Binary {
                        op: AstBinaryOp::LogOr,
                        lhs,
                        rhs,
                    } if in_bool_ctx
                        && (matches!(
                            lhs.kind,
                            AstExprKind::Unary {
                                op: AstUnaryOp::LogNot,
                                ..
                            }
                        ) || matches!(lhs.kind, AstExprKind::Binary { op: o, .. } if o.is_boolean())) =>
                    {
                        let nl = polish_expr(
                            AstExpr::new(
                                AstExprKind::Unary {
                                    op: AstUnaryOp::LogNot,
                                    arg: lhs,
                                },
                                AstType::Bool,
                                addr,
                            ),
                            true,
                            config,
                            depth + 1,
                        );
                        let nr = polish_expr(
                            AstExpr::new(
                                AstExprKind::Unary {
                                    op: AstUnaryOp::LogNot,
                                    arg: rhs,
                                },
                                AstType::Bool,
                                addr,
                            ),
                            true,
                            config,
                            depth + 1,
                        );
                        AstExpr {
                            kind: AstExprKind::Binary {
                                op: AstBinaryOp::LogAnd,
                                lhs: Box::new(nl),
                                rhs: Box::new(nr),
                            },
                            ty: AstType::Bool,
                            type_id,
                            origin_addr: addr,
                        }
                    }
                    AstExprKind::Cast {
                        target: AstType::Int { bits: tb, .. },
                        expr: src,
                    } if in_bool_ctx && tb >= src.ty.bit_width() && src.ty.is_int_or_bool() => {
                        AstExpr {
                            kind: AstExprKind::Unary {
                                op: AstUnaryOp::LogNot,
                                arg: src,
                            },
                            ty: AstType::Bool,
                            type_id,
                            origin_addr: addr,
                        }
                    }
                    other_kind => AstExpr {
                        kind: AstExprKind::Unary {
                            op: AstUnaryOp::LogNot,
                            arg: Box::new(AstExpr {
                                kind: other_kind,
                                ty: inner.ty,
                                type_id: inner.type_id,
                                origin_addr: inner.origin_addr,
                            }),
                        },
                        ty: AstType::Bool,
                        type_id,
                        origin_addr: addr,
                    },
                }
            } else {
                AstExpr {
                    kind: AstExprKind::Unary {
                        op,
                        arg: Box::new(inner),
                    },
                    ty,
                    type_id,
                    origin_addr: addr,
                }
            }
        }
        AstExprKind::Binary { op, lhs, rhs } => {
            let child_bool = matches!(op, AstBinaryOp::LogAnd | AstBinaryOp::LogOr);
            let l = polish_expr(*lhs, child_bool, config, depth + 1);
            let r = polish_expr(*rhs, child_bool, config, depth + 1);
            if matches!(op, AstBinaryOp::Add | AstBinaryOp::Sub)
                && matches!(r.kind, AstExprKind::IntLit(0))
            {
                return l;
            }
            if op == AstBinaryOp::Sub
                && matches!(l.kind, AstExprKind::IntLit(0))
                && !matches!(r.ty, AstType::Float { .. })
                && r.ty == ty
                && r.ty.is_int_or_bool()
                && r.ty.bit_width() >= 32
            {
                return AstExpr {
                    kind: AstExprKind::Unary {
                        op: AstUnaryOp::Neg,
                        arg: Box::new(r),
                    },
                    ty,
                    type_id,
                    origin_addr: addr,
                };
            }
            if matches!(op, AstBinaryOp::Add | AstBinaryOp::Sub)
                && let AstExprKind::IntLit(c2) = r.kind
                && matches!(
                    &l.kind,
                    AstExprKind::Binary {
                        op: AstBinaryOp::Add | AstBinaryOp::Sub,
                        rhs,
                        ..
                    } if matches!(rhs.kind, AstExprKind::IntLit(_))
                )
            {
                let w = ty.bit_width().clamp(8, 64);
                let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
                if let AstExprKind::Binary {
                    op: inner_op,
                    lhs: inner_x,
                    rhs: inner_c1,
                } = &l.kind
                    && let AstExprKind::IntLit(c1) = inner_c1.kind
                {
                    let a = if *inner_op == AstBinaryOp::Sub {
                        (c1 as u64).wrapping_neg()
                    } else {
                        c1 as u64
                    };
                    let b = if op == AstBinaryOp::Sub {
                        (c2 as u64).wrapping_neg()
                    } else {
                        c2 as u64
                    };
                    let sum = a.wrapping_add(b) & mask;
                    if sum == 0 {
                        return (**inner_x).clone();
                    }
                    let signed_sum = if w == 64 {
                        sum as i64
                    } else if w == 32 {
                        i64::from(sum as i32)
                    } else {
                        sum as i64
                    };
                    if (-0x1_0000..0).contains(&signed_sum)
                        && !matches!(inner_x.ty, AstType::Array { .. })
                    {
                        return AstExpr {
                            kind: AstExprKind::Binary {
                                op: AstBinaryOp::Sub,
                                lhs: inner_x.clone(),
                                rhs: Box::new(AstExpr::int_lit(
                                    u128::from(signed_sum.unsigned_abs()),
                                    w,
                                    false,
                                    addr,
                                )),
                            },
                            ty,
                            type_id,
                            origin_addr: addr,
                        };
                    }
                    return AstExpr {
                        kind: AstExprKind::Binary {
                            op: AstBinaryOp::Add,
                            lhs: inner_x.clone(),
                            rhs: Box::new(AstExpr::int_lit(u128::from(sum), w, false, addr)),
                        },
                        ty,
                        type_id,
                        origin_addr: addr,
                    };
                }
            }
            if op == AstBinaryOp::Add
                && let AstExprKind::IntLit(c2) = r.kind
            {
                let w = ty.bit_width().clamp(8, 64);
                // Rewrite `x + 0xffffffffffffffd8ULL` -> `x - 40ULL` for readability.
                let signed_c2 = if w == 64 && c2 <= u128::from(u64::MAX) {
                    c2 as i64
                } else if w == 32 && c2 <= u128::from(u32::MAX) {
                    i64::from(c2 as i32)
                } else {
                    0
                };
                if (-0x1_0000..0).contains(&signed_c2) && !matches!(l.ty, AstType::Array { .. }) {
                    return AstExpr {
                        kind: AstExprKind::Binary {
                            op: AstBinaryOp::Sub,
                            lhs: Box::new(l),
                            rhs: Box::new(AstExpr::int_lit(
                                u128::from(signed_c2.unsigned_abs()),
                                w,
                                false,
                                addr,
                            )),
                        },
                        ty,
                        type_id,
                        origin_addr: addr,
                    };
                }
            }
            if matches!(op, AstBinaryOp::BitAnd | AstBinaryOp::BitOr) && l == r && l.is_pure() {
                return l;
            }
            if op == AstBinaryOp::BitXor {
                if l == r && l.is_pure() {
                    return AstExpr::int_lit(0, ty.bit_width().max(8), false, addr);
                }
                if matches!(r.kind, AstExprKind::IntLit(0)) {
                    return l;
                }
                if matches!(l.kind, AstExprKind::IntLit(0)) {
                    return r;
                }
            }
            if matches!(op, AstBinaryOp::Shl | AstBinaryOp::Shr) {
                if matches!(r.kind, AstExprKind::IntLit(0)) {
                    return l;
                }
                if matches!(l.kind, AstExprKind::IntLit(0)) && r.is_pure() {
                    return AstExpr::int_lit(0, ty.bit_width().max(8), false, addr);
                }
            }
            if op == AstBinaryOp::BitOr {
                if matches!(r.kind, AstExprKind::IntLit(0)) {
                    return l;
                }
                if matches!(l.kind, AstExprKind::IntLit(0)) {
                    return r;
                }
                if let AstExprKind::Binary {
                    op: AstBinaryOp::BitAnd,
                    lhs: mx,
                    rhs: mm,
                } = &l.kind
                    && matches!(mm.kind, AstExprKind::IntLit(0xffff_ffff_0000_0000))
                    && matches!(mx.ty, AstType::Int { bits, signed: false } if bits <= 32)
                    && mx.is_pure()
                {
                    return r;
                }
            }
            if op == AstBinaryOp::BitAnd
                && ((matches!(r.kind, AstExprKind::IntLit(0)) && l.is_pure())
                    || (matches!(l.kind, AstExprKind::IntLit(0)) && r.is_pure()))
            {
                return AstExpr::int_lit(0, ty.bit_width().max(8), false, addr);
            }
            if let Some(f_res) =
                crate::ast_simplify::fold_misc_binary(op, &l, &r, &ty, type_id, addr)
            {
                return f_res;
            }
            if config.simplify_booleans
                && let Some(folded) = simplify_bool_binary(op, &l, &r, in_bool_ctx, addr)
            {
                return folded;
            }
            if config.simplify_booleans
                && let Some(rng) = crate::ast_simplify::fold_range_check_expr(op, &l, &r, addr)
            {
                return rng;
            }
            if config.elide_casts
                && !matches!(
                    op,
                    AstBinaryOp::Shl | AstBinaryOp::Shr | AstBinaryOp::LogAnd | AstBinaryOp::LogOr
                )
            {
                let (l2, r2) = elide_binary_widening_casts(op, l, r);
                return AstExpr {
                    kind: AstExprKind::Binary {
                        op,
                        lhs: Box::new(l2),
                        rhs: Box::new(r2),
                    },
                    ty: if op.is_boolean() { AstType::Bool } else { ty },
                    type_id,
                    origin_addr: addr,
                };
            }
            AstExpr {
                kind: AstExprKind::Binary {
                    op,
                    lhs: Box::new(l),
                    rhs: Box::new(r),
                },
                ty: if op.is_boolean() { AstType::Bool } else { ty },
                type_id,
                origin_addr: addr,
            }
        }
        AstExprKind::Cast {
            target,
            expr: inner,
        } => {
            let mut inner = polish_expr(*inner, false, config, depth + 1);
            if config.elide_casts {
                inner = crate::ast_loops::strip_low_bits_casts(inner, &target);
            }
            // Collapse redundant nested integer casts when semantically exact in two's
            // complement:
            //   1. `(T_a)(T_b)x -> (T_a)x` when `T_a.bits <= T_b.bits` (widening or
            //      same-width intermediate cast before narrowing/re-signing has no effect on
            //      the low `T_a.bits` bits; excluded when `x` is a float).
            //   2. `(T_a)(T_b)x -> (T_a)x` for monotonic same-signedness widening
            //      (`T_a.bits >= T_b.bits >= x.bits`, `T_b.signed == x.signed`, and not
            //      stripping a `< 32`-bit narrowing mask around a C-promoted compound expr).
            if config.elide_casts {
                while let AstExprKind::Cast {
                    target: ref mid,
                    expr: ref src,
                } = inner.kind
                    && let AstType::Int { bits: tb, .. } = target
                    && let AstType::Int {
                        bits: mb,
                        signed: ms,
                    } = *mid
                    && !matches!(src.ty, AstType::Float { .. })
                    && {
                        let is_drop_wider = tb <= mb && !src.ty.is_ptr();
                        let is_promo_guard = mb < 32
                            && matches!(
                                src.kind,
                                AstExprKind::Binary { .. } | AstExprKind::Unary { .. }
                            );
                        let is_mono_widen = !is_promo_guard
                            && matches!(
                                src.ty,
                                AstType::Int {
                                    bits: sb,
                                    signed: ss
                                } if tb >= mb && mb >= sb && ms == ss
                            );
                        is_drop_wider || is_mono_widen
                    }
                {
                    inner = (**src).clone();
                }
            }
            if config.elide_casts && can_elide_cast(&target, &inner) {
                let mut res = inner;
                res.ty = target;
                if res.origin_addr.is_none() {
                    res.origin_addr = addr;
                }
                res
            } else {
                AstExpr {
                    kind: AstExprKind::Cast {
                        target: target.clone(),
                        expr: Box::new(inner),
                    },
                    ty: target,
                    type_id,
                    origin_addr: addr,
                }
            }
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            let c = polish_expr(*cond, true, config, depth + 1);
            let t = polish_expr(*then_expr, in_bool_ctx, config, depth + 1);
            let e = polish_expr(*else_expr, in_bool_ctx, config, depth + 1);
            AstExpr {
                kind: AstExprKind::Ternary {
                    cond: Box::new(c),
                    then_expr: Box::new(t),
                    else_expr: Box::new(e),
                },
                ty,
                type_id,
                origin_addr: addr,
            }
        }
        AstExprKind::Index { base, index } => AstExpr {
            kind: AstExprKind::Index {
                base: Box::new(polish_expr(*base, false, config, depth + 1)),
                index: Box::new(polish_expr(*index, false, config, depth + 1)),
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
                base: Box::new(polish_expr(*base, false, config, depth + 1)),
                field,
                is_arrow,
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
                callee: Box::new(polish_expr(*callee, false, config, depth + 1)),
                args: args
                    .into_iter()
                    .map(|a| polish_expr(a, false, config, depth + 1))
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

    if config.simplify_booleans
        && in_bool_ctx
        && let AstExprKind::IntLit(v) = cur.kind
    {
        cur = AstExpr::bool_lit(v != 0, cur.origin_addr);
    }
    cur
}

fn strip_implicit_widening(expr: AstExpr, expected: &AstType) -> AstExpr {
    let AstType::Int {
        bits: exp_bits,
        signed: exp_signed,
    } = *expected
    else {
        return expr;
    };
    let AstExprKind::Cast {
        target: AstType::Int {
            bits: tgt_bits,
            signed: tgt_signed,
        },
        expr: inner,
    } = &expr.kind
    else {
        return expr;
    };
    if *tgt_bits >= exp_bits
        && let AstType::Int {
            bits: in_bits,
            signed: in_signed,
        } = inner.ty
    {
        if *tgt_bits == exp_bits && *tgt_signed == exp_signed {
            let safe = (in_bits <= exp_bits && in_signed == exp_signed)
                || (!in_signed && in_bits < exp_bits);
            if safe {
                return (**inner).clone();
            }
        }
        // Strip redundant widening cast `(uint64_t)(x)` immediately truncated back to `exp_bits`
        // (e.g. `uint32_t v = (uint64_t)(a + 1)` -> `uint32_t v = a + 1`).
        if *tgt_bits > exp_bits
            && ((in_bits == exp_bits && !(*tgt_bits < 32))
                || (in_bits < exp_bits
                    && (*tgt_signed == in_signed)
                    && (in_signed == exp_signed || !in_signed)))
        {
            return strip_implicit_widening((**inner).clone(), expected);
        }
    }
    expr
}

fn elide_binary_widening_casts(
    op: AstBinaryOp,
    mut lhs: AstExpr,
    mut rhs: AstExpr,
) -> (AstExpr, AstExpr) {
    let is_unsigned_wide = |t: &AstType| {
        matches!(
            t,
            AstType::Int {
                bits: 32..=64,
                signed: false
            }
        )
    };
    if !matches!(
        op,
        AstBinaryOp::Div
            | AstBinaryOp::Rem
            | AstBinaryOp::Lt
            | AstBinaryOp::Le
            | AstBinaryOp::Gt
            | AstBinaryOp::Ge
    ) || (is_unsigned_wide(&lhs.ty) && is_unsigned_wide(&rhs.ty))
    {
        if rhs.ty.bit_width() == 64 && matches!(rhs.ty, AstType::Int { signed: false, .. }) {
            lhs = strip_implicit_widening(lhs, &rhs.ty);
        }
        if lhs.ty.bit_width() == 64 && matches!(lhs.ty, AstType::Int { signed: false, .. }) {
            rhs = strip_implicit_widening(rhs, &lhs.ty);
        }
        if rhs.ty == AstType::uint(32) {
            lhs = strip_implicit_widening(lhs, &rhs.ty);
        }
        if lhs.ty == AstType::uint(32) {
            rhs = strip_implicit_widening(rhs, &lhs.ty);
        }
    }
    (lhs, rhs)
}

fn is_zero_lit(expr: &AstExpr) -> bool {
    matches!(
        expr.kind,
        AstExprKind::IntLit(0) | AstExprKind::BoolLit(false)
    )
}

fn simplify_bool_binary(
    op: AstBinaryOp,
    lhs: &AstExpr,
    rhs: &AstExpr,
    in_bool_ctx: bool,
    addr: Option<Address>,
) -> Option<AstExpr> {
    let lhs_is_bool = lhs.ty == AstType::Bool
        || matches!(lhs.kind, AstExprKind::Binary { op: o, .. } if o.is_boolean())
        || matches!(
            lhs.kind,
            AstExprKind::Unary {
                op: AstUnaryOp::LogNot,
                ..
            }
        );

    match op {
        AstBinaryOp::Ne if is_zero_lit(rhs) && (lhs_is_bool || in_bool_ctx) => Some(lhs.clone()),
        AstBinaryOp::Ne if is_zero_lit(lhs) && in_bool_ctx => Some(rhs.clone()),
        AstBinaryOp::Eq if is_zero_lit(rhs) && (lhs_is_bool || in_bool_ctx) => Some(AstExpr::new(
            AstExprKind::Unary {
                op: AstUnaryOp::LogNot,
                arg: Box::new(lhs.clone()),
            },
            AstType::Bool,
            addr,
        )),
        AstBinaryOp::LogAnd => match (&lhs.kind, &rhs.kind) {
            (AstExprKind::BoolLit(false), _) => Some(AstExpr::bool_lit(false, addr)),
            (_, AstExprKind::BoolLit(false)) if lhs.is_pure() => {
                Some(AstExpr::bool_lit(false, addr))
            }
            (AstExprKind::BoolLit(true), _) => Some(rhs.clone()),
            (_, AstExprKind::BoolLit(true)) => Some(lhs.clone()),
            _ => None,
        },
        AstBinaryOp::LogOr => match (&lhs.kind, &rhs.kind) {
            (AstExprKind::BoolLit(true), _) => Some(AstExpr::bool_lit(true, addr)),
            (_, AstExprKind::BoolLit(true)) if lhs.is_pure() => Some(AstExpr::bool_lit(true, addr)),
            (AstExprKind::BoolLit(false), _) => Some(rhs.clone()),
            (_, AstExprKind::BoolLit(false)) => Some(lhs.clone()),
            _ => None,
        },
        _ => None,
    }
}

fn can_elide_cast(target: &AstType, inner: &AstExpr) -> bool {
    if target == &inner.ty {
        // Preserve explicit narrowing casts to < 32 bits around unary/binary ops whose C
        // integer-promoted result is `int` (32-bit signed), e.g. `(uint8_t)~x`.
        if let AstType::Int { bits, .. } = target
            && *bits < 32
            && matches!(
                inner.kind,
                AstExprKind::Unary {
                    op: AstUnaryOp::BitNot | AstUnaryOp::Neg,
                    ..
                } | AstExprKind::Binary { .. }
            )
        {
            return false;
        }
        return true;
    }
    match (target, &inner.kind) {
        (AstType::Int { bits, signed }, AstExprKind::IntLit(val)) => {
            if *bits == 0 {
                false
            } else if *bits >= 128 {
                true
            } else if *signed {
                *val < (1u128 << bits.saturating_sub(1).min(126))
            } else {
                *val < (1u128 << (*bits).min(127))
            }
        }
        _ => matches!(
            (target, &inner.ty),
            (
                AstType::Unknown { bits: a },
                AstType::Int {
                    bits: b,
                    signed: false
                }
            ) | (
                AstType::Int {
                    bits: a,
                    signed: false
                },
                AstType::Unknown { bits: b }
            ) if a == b
        ),
    }
}
