//! Statement-level AST cleanup passes (branch pruning, `for` canonicalization,
//! label/local tightening, and loop-counter renaming).

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstSwitchArm, AstType,
    AstUnaryOp, MAX_AST_DEPTH,
};

pub(crate) fn prune_branches_stmts(stmts: Vec<AstStmt>, depth: usize) -> Vec<AstStmt> {
    if !crate::display_ptr_opt::ast_within_depth(&stmts) {
        return stmts;
    }
    let addr_taken = crate::ast_simplify::collect_addr_taken(&stmts);
    prune_branches_inner(stmts, &addr_taken, depth)
}

fn prune_branches_inner(
    stmts: Vec<AstStmt>,
    addr_taken: &gndli_core::FastSet<String>,
    depth: usize,
) -> Vec<AstStmt> {
    if depth > MAX_AST_DEPTH {
        return stmts;
    }
    let mut out = Vec::with_capacity(stmts.len());
    for stmt in stmts {
        let addr = stmt.origin_addr;
        match stmt.kind {
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                let then_clean = prune_branches_inner(then_body, addr_taken, depth + 1);
                let else_clean =
                    else_body.map(|eb| prune_branches_inner(eb, addr_taken, depth + 1));
                let else_non_empty = else_clean.filter(|eb| !eb.is_empty());

                // Eliminate constant `if (true)` / `if (false)` branches only when the discarded
                // branch defines no nested `Label` (preserving reachable `goto` targets).
                if let AstExprKind::BoolLit(cv) = cond.kind {
                    let dropped = if cv {
                        else_non_empty.as_deref().unwrap_or(&[])
                    } else {
                        then_clean.as_slice()
                    };
                    if !crate::strip_goto_const::has_any_label(dropped) {
                        if cv {
                            out.extend(then_clean);
                        } else if let Some(eb) = else_non_empty {
                            out.extend(eb);
                        }
                        continue;
                    }
                }

                if then_clean.is_empty() {
                    if let Some(eb) = else_non_empty {
                        out.push(AstStmt::new(
                            AstStmtKind::If {
                                cond: AstExpr::new(
                                    AstExprKind::Unary {
                                        op: AstUnaryOp::LogNot,
                                        arg: Box::new(cond),
                                    },
                                    AstType::Bool,
                                    addr,
                                ),
                                then_body: eb,
                                else_body: None,
                            },
                            addr,
                        ));
                    } else if !cond.is_pure() {
                        out.push(AstStmt::new(AstStmtKind::Expr(cond), addr));
                    }
                    continue;
                }

                // Redundant `else` after a terminal `then` branch, or invert short early-return
                // `else` after a long `then` branch to keep control flow flat.
                if let Some(eb) = else_non_empty {
                    if then_clean.last().is_some_and(AstStmt::terminates) {
                        out.push(AstStmt::new(
                            AstStmtKind::If {
                                cond,
                                then_body: then_clean,
                                else_body: None,
                            },
                            addr,
                        ));
                        out.extend(eb);
                    } else if eb.len() == 1 && eb[0].terminates() && then_clean.len() >= 3 {
                        out.push(AstStmt::new(
                            AstStmtKind::If {
                                cond: negate_ast_expr(cond),
                                then_body: eb,
                                else_body: None,
                            },
                            addr,
                        ));
                        out.extend(then_clean);
                    } else if matches!(
                        &cond.kind,
                        AstExprKind::Binary {
                            op: AstBinaryOp::Ne,
                            ..
                        }
                    ) && (then_clean.len() > eb.len()
                        || (then_clean.len() == 1
                            && matches!(then_clean[0].kind, AstStmtKind::If { .. })))
                    {
                        // Flip inverted `if (x != c) { nested/big } else { small }` so the printer
                        // emits flat `if (x == c) { small } else if ...` chains.
                        out.push(AstStmt::new(
                            AstStmtKind::If {
                                cond: negate_ast_expr(cond),
                                then_body: eb,
                                else_body: Some(then_clean),
                            },
                            addr,
                        ));
                    } else {
                        out.push(AstStmt::new(
                            AstStmtKind::If {
                                cond,
                                then_body: then_clean,
                                else_body: Some(eb),
                            },
                            addr,
                        ));
                    }
                } else {
                    // Merge nested `if (a) { if (b) { body } }` -> `if (a && b) { body }`.
                    if then_clean.len() == 1
                        && let AstStmtKind::If {
                            cond: inner_c,
                            then_body: inner_b,
                            else_body: None,
                        } = &then_clean[0].kind
                    {
                        let combined = AstExpr::new(
                            AstExprKind::Binary {
                                op: AstBinaryOp::LogAnd,
                                lhs: Box::new(cond),
                                rhs: Box::new(inner_c.clone()),
                            },
                            AstType::Bool,
                            addr,
                        );
                        out.push(AstStmt::new(
                            AstStmtKind::If {
                                cond: combined,
                                then_body: inner_b.clone(),
                                else_body: None,
                            },
                            addr,
                        ));
                    } else {
                        out.push(AstStmt::new(
                            AstStmtKind::If {
                                cond,
                                then_body: then_clean,
                                else_body: None,
                            },
                            addr,
                        ));
                    }
                }
            }
            AstStmtKind::While { cond, body } => out.push(AstStmt::new(
                AstStmtKind::While {
                    cond,
                    body: prune_branches_inner(body, addr_taken, depth + 1),
                },
                addr,
            )),
            AstStmtKind::DoWhile { body, cond } => out.push(AstStmt::new(
                AstStmtKind::DoWhile {
                    body: prune_branches_inner(body, addr_taken, depth + 1),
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
                    body: prune_branches_inner(body, addr_taken, depth + 1),
                },
                addr,
            )),
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => out.push(AstStmt::new(
                AstStmtKind::Switch {
                    selector,
                    arms: arms
                        .into_iter()
                        .map(|arm| AstSwitchArm {
                            values: arm.values,
                            body: prune_branches_inner(arm.body, addr_taken, depth + 1),
                            falls_through: arm.falls_through,
                        })
                        .collect(),
                    default: default.map(|d| prune_branches_inner(d, addr_taken, depth + 1)),
                },
                addr,
            )),
            AstStmtKind::Block(inner) => {
                let cleaned = prune_branches_inner(inner, addr_taken, depth + 1);
                if !cleaned.is_empty() {
                    out.push(AstStmt::new(AstStmtKind::Block(cleaned), addr));
                }
            }
            other => out.push(AstStmt::new(other, addr)),
        }
    }
    crate::ast_simplify::fuse_adjacent_ifs(out, addr_taken)
}

pub(crate) fn canonicalize_for_stmts(stmts: Vec<AstStmt>, depth: usize) -> Vec<AstStmt> {
    canonicalize_for_stmts_guarded(stmts, None, depth)
}

fn canonicalize_for_stmts_guarded(
    stmts: Vec<AstStmt>,
    guard: Option<&AstExpr>,
    depth: usize,
) -> Vec<AstStmt> {
    if depth > MAX_AST_DEPTH {
        return stmts;
    }
    let mut rec = Vec::with_capacity(stmts.len());
    for stmt in stmts {
        let addr = stmt.origin_addr;
        let kind = match stmt.kind {
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                let tb = canonicalize_for_stmts_guarded(then_body, Some(&cond), depth + 1);
                let neg_c = negate_ast_expr(cond.clone());
                let eb =
                    else_body.map(|e| canonicalize_for_stmts_guarded(e, Some(&neg_c), depth + 1));
                AstStmtKind::If {
                    cond,
                    then_body: tb,
                    else_body: eb,
                }
            }
            AstStmtKind::While { cond, body } => AstStmtKind::While {
                cond,
                body: canonicalize_for_stmts_guarded(body, None, depth + 1),
            },
            AstStmtKind::DoWhile { body, cond } => AstStmtKind::DoWhile {
                body: canonicalize_for_stmts_guarded(body, None, depth + 1),
                cond,
            },
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => AstStmtKind::For {
                init,
                cond,
                step,
                body: canonicalize_for_stmts_guarded(body, None, depth + 1),
            },
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => AstStmtKind::Switch {
                selector,
                arms: arms
                    .into_iter()
                    .map(|arm| AstSwitchArm {
                        values: arm.values,
                        body: canonicalize_for_stmts_guarded(arm.body, None, depth + 1),
                        falls_through: arm.falls_through,
                    })
                    .collect(),
                default: default.map(|d| canonicalize_for_stmts_guarded(d, None, depth + 1)),
            },
            AstStmtKind::Block(inner) => {
                AstStmtKind::Block(canonicalize_for_stmts_guarded(inner, guard, depth + 1))
            }
            other => other,
        };
        rec.push(AstStmt::new(kind, addr));
    }

    let mut out = Vec::with_capacity(rec.len());
    let total_rec = rec.len();
    for rec_idx in 0..total_rec {
        let mut stmt = rec[rec_idx].clone();
        let mut lifted_exit: Option<Vec<AstStmt>> = None;
        // Lift `while (true)` header/tail break idioms into structured `while` / `do-while` loops.
        if let AstStmtKind::While {
            ref mut cond,
            ref mut body,
        } = stmt.kind
        {
            if matches!(cond.kind, AstExprKind::BoolLit(true)) {
                crate::ast_loops::lift_while_true_header(cond, body);
            }
            if matches!(cond.kind, AstExprKind::BoolLit(true)) {
                lifted_exit = crate::ast_loops::lift_while_true_return_exit(cond, body);
            }
            if matches!(cond.kind, AstExprKind::BoolLit(true)) && body.len() >= 2 {
                // Rewrite trailing `if (c) { step...; continue; } break;` -> `if (!c) { break; } step...;`
                let n = body.len();
                let tail_cont = if matches!(body[n - 1].kind, AstStmtKind::Break)
                    && let AstStmtKind::If {
                        cond: ref c,
                        ref then_body,
                        else_body: None,
                    } = body[n - 2].kind
                    && then_body
                        .last()
                        .is_some_and(|s| matches!(s.kind, AstStmtKind::Continue))
                {
                    let mut stmts_in = then_body[..then_body.len() - 1].to_vec();
                    stmts_in.shrink_to_fit();
                    Some((c.clone(), stmts_in, body[n - 2].origin_addr))
                } else {
                    None
                };
                if let Some((c, step_stmts, iaddr)) = tail_cont {
                    body.pop();
                    body.pop();
                    body.push(AstStmt::new(
                        AstStmtKind::If {
                            cond: negate_ast_expr(c),
                            then_body: vec![AstStmt::new(AstStmtKind::Break, iaddr)],
                            else_body: None,
                        },
                        iaddr,
                    ));
                    body.extend(step_stmts);
                }
                crate::ast_loops::normalize_while_true_tail(body, &rec[rec_idx + 1..]);
            }
            if matches!(cond.kind, AstExprKind::BoolLit(true))
                && body.len() >= 2
                && let Some(last) = body.last()
                && let AstStmtKind::If {
                    cond: ref bcond,
                    ref then_body,
                    else_body: None,
                } = last.kind
                && then_body.len() == 1
                && matches!(then_body[0].kind, AstStmtKind::Break)
                && !contains_unscoped_continue(&body[..body.len() - 1])
                && {
                    let mut bvars = BTreeSet::new();
                    collect_used_vars_expr(bcond, &mut bvars);
                    !body[..body.len() - 1].iter().any(|st| {
                        matches!(&st.kind, AstStmtKind::VarDecl { var, .. } if bvars.contains(&var.name))
                    })
                }
            {
                let neg = negate_ast_expr(bcond.clone());
                let mut new_body = core::mem::take(body);
                new_body.pop();
                stmt.kind = AstStmtKind::DoWhile {
                    body: new_body,
                    cond: neg,
                };
            }
        }
        if let AstStmtKind::While {
            ref cond,
            ref mut body,
        }
        | AstStmtKind::DoWhile {
            ref mut body,
            ref cond,
        } = stmt.kind
            && body.len() >= 2
        {
            let n = body.len();
            let fold_step = if let (
                AstStmtKind::Assign {
                    lhs: t_lhs,
                    rhs: t_rhs,
                },
                AstStmtKind::Assign {
                    lhs: v_lhs,
                    rhs: v_rhs,
                },
            ) = (&body[n - 2].kind, &body[n - 1].kind)
                && let AstExprKind::Var(tname) = &t_lhs.kind
                && let AstExprKind::Var(rname) = &v_rhs.kind
                && tname == rname
                && let AstExprKind::Var(vname) = &v_lhs.kind
                && tname != vname
                && t_rhs.is_pure()
                && expr_mentions_var(t_rhs, vname)
                && !expr_mentions_var(t_rhs, tname)
                && !expr_mentions_var(cond, tname)
                && {
                    let mut later = BTreeSet::new();
                    collect_used_vars_stmts(&rec[rec_idx + 1..], &mut later, 0);
                    collect_used_vars_stmts(&body[..n - 2], &mut later, 0);
                    !later.contains(tname)
                } {
                Some((v_lhs.clone(), t_rhs.clone(), body[n - 1].origin_addr))
            } else {
                None
            };
            if let Some((v_lhs, new_rhs, saddr)) = fold_step {
                body.pop();
                body.pop();
                body.push(AstStmt::new(
                    AstStmtKind::Assign {
                        lhs: v_lhs,
                        rhs: new_rhs,
                    },
                    saddr,
                ));
            }
        }

        // Convert `while (cond) { body; step; }` or `do { body; step; } while (cond);` (when
        // `cond` is provably true on the initial value) into `for (init; cond; step) { body; }`,
        // scanning up to 4 preceding non-aliasing statements for `init`.
        let match_info = match &stmt.kind {
            AstStmtKind::While { cond, body } if !body.is_empty() => {
                crate::ast_loops::find_loop_init_idx(&out, cond, body, false, None)
            }
            AstStmtKind::DoWhile { body, cond } if !body.is_empty() => {
                crate::ast_loops::find_loop_init_idx(&out, cond, body, true, guard)
            }
            _ => None,
        };
        if let Some(init_idx) = match_info {
            let init = Some(Box::new(out.remove(init_idx)));
            let addr = stmt.origin_addr;
            let (cond, mut body) = match stmt.kind {
                AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                    (cond, body)
                }
                _ => unreachable!(),
            };
            let step = body.pop().map(Box::new);
            out.push(AstStmt::new(
                AstStmtKind::For {
                    init,
                    cond: Some(cond),
                    step,
                    body,
                },
                addr,
            ));
        } else {
            out.push(stmt);
        }
        if let Some(ex) = lifted_exit {
            out.extend(ex);
        }
    }
    out
}

pub(crate) fn negate_ast_expr(expr: AstExpr) -> AstExpr {
    let addr = expr.origin_addr;
    match expr.kind {
        AstExprKind::BoolLit(b) => AstExpr::bool_lit(!b, addr),
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            arg,
        } => *arg,
        AstExprKind::Binary { op, lhs, rhs } if op.negated_cmp().is_some() => AstExpr::new(
            AstExprKind::Binary {
                op: op.negated_cmp().unwrap_or(op),
                lhs,
                rhs,
            },
            AstType::Bool,
            addr,
        ),
        other => AstExpr::new(
            AstExprKind::Unary {
                op: AstUnaryOp::LogNot,
                arg: Box::new(AstExpr::new(other, expr.ty, addr)),
            },
            AstType::Bool,
            addr,
        ),
    }
}

fn assigned_var_name(stmt: &AstStmt) -> Option<&str> {
    match &stmt.kind {
        AstStmtKind::Assign { lhs, .. } => match &lhs.kind {
            AstExprKind::Var(name) => Some(name.as_str()),
            _ => None,
        },
        _ => None,
    }
}

pub(crate) fn is_step_of_var(stmt: &AstStmt, var: &str) -> bool {
    let AstStmtKind::Assign { lhs, rhs } = &stmt.kind else {
        return false;
    };
    if !matches!(&lhs.kind, AstExprKind::Var(n) if n == var) {
        return false;
    }
    let unwrapped = match &rhs.kind {
        AstExprKind::Cast { expr, .. } => expr.as_ref(),
        _ => rhs,
    };
    matches!(
        &unwrapped.kind,
        AstExprKind::Binary {
            op: AstBinaryOp::Add | AstBinaryOp::Sub | AstBinaryOp::Shl | AstBinaryOp::Shr,
            ..
        }
    ) && expr_mentions_var(unwrapped, var)
}

pub(crate) fn expr_mentions_var(expr: &AstExpr, target: &str) -> bool {
    let mut stack = vec![expr];
    while let Some(e) = stack.pop() {
        match &e.kind {
            AstExprKind::Var(n) if n == target => return true,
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
            AstExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                stack.push(cond);
                stack.push(then_expr);
                stack.push(else_expr);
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

pub(crate) fn contains_unscoped_continue(stmts: &[AstStmt]) -> bool {
    let mut stack: Vec<&AstStmt> = stmts.iter().collect();
    while let Some(s) = stack.pop() {
        match &s.kind {
            AstStmtKind::Continue => return true,
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                stack.extend(then_body.iter());
                if let Some(eb) = else_body {
                    stack.extend(eb.iter());
                }
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for arm in arms {
                    stack.extend(arm.body.iter());
                }
                if let Some(d) = default {
                    stack.extend(d.iter());
                }
            }
            AstStmtKind::Block(inner) => stack.extend(inner.iter()),
            // Inner loops bind their own `continue`.
            AstStmtKind::While { .. } | AstStmtKind::DoWhile { .. } | AstStmtKind::For { .. } => {}
            _ => {}
        }
    }
    false
}

pub(crate) fn collect_goto_labels(stmts: &[AstStmt], out: &mut BTreeSet<String>, depth: usize) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Goto(lbl) => {
                out.insert(lbl.clone());
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                collect_goto_labels(then_body, out, depth + 1);
                if let Some(eb) = else_body {
                    collect_goto_labels(eb, out, depth + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => collect_goto_labels(body, out, depth + 1),
            AstStmtKind::Switch { arms, default, .. } => {
                for arm in arms {
                    collect_goto_labels(&arm.body, out, depth + 1);
                }
                if let Some(d) = default {
                    collect_goto_labels(d, out, depth + 1);
                }
            }
            _ => {}
        }
    }
}

pub(crate) fn strip_unused_labels(
    stmts: Vec<AstStmt>,
    used: &BTreeSet<String>,
    depth: usize,
) -> Vec<AstStmt> {
    let mut seen = BTreeSet::new();
    let addr_taken = crate::ast_simplify::collect_addr_taken(&stmts);
    strip_unused_labels_inner(stmts, used, &mut seen, &addr_taken, depth)
}

fn strip_unused_labels_inner(
    stmts: Vec<AstStmt>,
    used: &BTreeSet<String>,
    seen: &mut BTreeSet<String>,
    addr_taken: &gndli_core::FastSet<String>,
    depth: usize,
) -> Vec<AstStmt> {
    if depth > MAX_AST_DEPTH {
        return stmts;
    }
    let mut out = Vec::with_capacity(stmts.len());
    for s in stmts {
        let addr = s.origin_addr;
        match s.kind {
            AstStmtKind::Label(ref lbl) if !used.contains(lbl) || !seen.insert(lbl.clone()) => {}
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => out.push(AstStmt::new(
                AstStmtKind::If {
                    cond,
                    then_body: strip_unused_labels_inner(
                        then_body,
                        used,
                        seen,
                        addr_taken,
                        depth + 1,
                    ),
                    else_body: else_body
                        .map(|eb| strip_unused_labels_inner(eb, used, seen, addr_taken, depth + 1)),
                },
                addr,
            )),
            AstStmtKind::While { cond, body } => out.push(AstStmt::new(
                AstStmtKind::While {
                    cond,
                    body: strip_unused_labels_inner(body, used, seen, addr_taken, depth + 1),
                },
                addr,
            )),
            AstStmtKind::DoWhile { body, cond } => out.push(AstStmt::new(
                AstStmtKind::DoWhile {
                    body: strip_unused_labels_inner(body, used, seen, addr_taken, depth + 1),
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
                    body: strip_unused_labels_inner(body, used, seen, addr_taken, depth + 1),
                },
                addr,
            )),
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => out.push(AstStmt::new(
                AstStmtKind::Switch {
                    selector,
                    arms: arms
                        .into_iter()
                        .map(|arm| AstSwitchArm {
                            values: arm.values,
                            body: strip_unused_labels_inner(
                                arm.body,
                                used,
                                seen,
                                addr_taken,
                                depth + 1,
                            ),
                            falls_through: arm.falls_through,
                        })
                        .collect(),
                    default: default
                        .map(|d| strip_unused_labels_inner(d, used, seen, addr_taken, depth + 1)),
                },
                addr,
            )),
            AstStmtKind::Block(inner) => out.push(AstStmt::new(
                AstStmtKind::Block(strip_unused_labels_inner(
                    inner,
                    used,
                    seen,
                    addr_taken,
                    depth + 1,
                )),
                addr,
            )),
            other => out.push(AstStmt::new(other, addr)),
        }
    }
    crate::ast_simplify::fuse_adjacent_ifs(out, addr_taken)
}

pub(crate) fn rename_loop_counters(func: &mut AstFunc) {
    let mut occupied: BTreeSet<String> = func
        .params
        .iter()
        .chain(func.locals.iter())
        .map(|v| v.name.clone())
        .collect();
    occupied.insert(func.name.clone());
    let local_names: BTreeSet<String> = func.locals.iter().map(|v| v.name.clone()).collect();

    let mut candidates = Vec::new();
    collect_for_counters(&func.body, &local_names, &mut candidates, 0);
    let preferred = ["i", "j", "k", "m", "n"];
    let mut renames: BTreeMap<String, String> = BTreeMap::new();
    for old in candidates {
        if !old.starts_with("var_") || renames.contains_key(&old) {
            continue;
        }
        if let Some(&new_name) = preferred.iter().find(|&&p| !occupied.contains(p)) {
            occupied.insert(new_name.to_string());
            renames.insert(old, new_name.to_string());
        }
    }
    if renames.is_empty() {
        return;
    }
    for local in &mut func.locals {
        if let Some(new_name) = renames.get(&local.name) {
            local.name = new_name.clone();
        }
    }
    apply_renames_stmts(&mut func.body, &renames, 0);
}

fn collect_for_counters(
    stmts: &[AstStmt],
    locals: &BTreeSet<String>,
    out: &mut Vec<String>,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::For { init, body, .. } => {
                if let Some(i) = init
                    && let Some(v) = assigned_var_name(i)
                    && locals.contains(v)
                {
                    out.push(v.to_string());
                }
                collect_for_counters(body, locals, out, depth + 1);
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                collect_for_counters(then_body, locals, out, depth + 1);
                if let Some(eb) = else_body {
                    collect_for_counters(eb, locals, out, depth + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::Block(body) => collect_for_counters(body, locals, out, depth + 1),
            AstStmtKind::Switch { arms, default, .. } => {
                for arm in arms {
                    collect_for_counters(&arm.body, locals, out, depth + 1);
                }
                if let Some(d) = default {
                    collect_for_counters(d, locals, out, depth + 1);
                }
            }
            _ => {}
        }
    }
}

fn apply_renames_stmts(stmts: &mut [AstStmt], map: &BTreeMap<String, String>, depth: usize) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::Expr(e) => apply_renames_expr(e, map, 0),
            AstStmtKind::Assign { lhs, rhs } => {
                apply_renames_expr(lhs, map, 0);
                apply_renames_expr(rhs, map, 0);
            }
            AstStmtKind::VarDecl { init: Some(e), .. } => apply_renames_expr(e, map, 0),
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                apply_renames_expr(cond, map, 0);
                apply_renames_stmts(then_body, map, depth + 1);
                if let Some(eb) = else_body {
                    apply_renames_stmts(eb, map, depth + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                apply_renames_expr(cond, map, 0);
                apply_renames_stmts(body, map, depth + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    apply_renames_stmts(core::slice::from_mut(i), map, depth + 1);
                }
                if let Some(c) = cond {
                    apply_renames_expr(c, map, 0);
                }
                if let Some(st) = step {
                    apply_renames_stmts(core::slice::from_mut(st), map, depth + 1);
                }
                apply_renames_stmts(body, map, depth + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                apply_renames_expr(selector, map, 0);
                for arm in arms {
                    apply_renames_stmts(&mut arm.body, map, depth + 1);
                }
                if let Some(d) = default {
                    apply_renames_stmts(d, map, depth + 1);
                }
            }
            AstStmtKind::Return(Some(e)) => apply_renames_expr(e, map, 0),
            AstStmtKind::Block(inner) => apply_renames_stmts(inner, map, depth + 1),
            _ => {}
        }
    }
}

fn apply_renames_expr(expr: &mut AstExpr, map: &BTreeMap<String, String>, depth: usize) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    match &mut expr.kind {
        AstExprKind::Var(n) => {
            if let Some(new_name) = map.get(n) {
                *n = new_name.clone();
            }
        }
        AstExprKind::Unary { arg, .. }
        | AstExprKind::Cast { expr: arg, .. }
        | AstExprKind::Member { base: arg, .. } => apply_renames_expr(arg, map, depth + 1),
        AstExprKind::Binary { lhs, rhs, .. }
        | AstExprKind::Index {
            base: lhs,
            index: rhs,
        } => {
            apply_renames_expr(lhs, map, depth + 1);
            apply_renames_expr(rhs, map, depth + 1);
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            apply_renames_expr(cond, map, depth + 1);
            apply_renames_expr(then_expr, map, depth + 1);
            apply_renames_expr(else_expr, map, depth + 1);
        }
        AstExprKind::Call { callee, args, .. } => {
            apply_renames_expr(callee, map, depth + 1);
            for a in args {
                apply_renames_expr(a, map, depth + 1);
            }
        }
        _ => {}
    }
}

pub(crate) fn prune_unused_locals(func: &mut AstFunc) {
    let mut used = BTreeSet::new();
    collect_used_vars_stmts(&func.body, &mut used, 0);
    func.locals.retain(|v| used.contains(&v.name));

    // Renumber remaining generic `var_N` locals sequentially (`var_1`, `var_2`, ...).
    let mut occupied: BTreeSet<String> = func.params.iter().map(|p| p.name.clone()).collect();
    occupied.insert(func.name.clone());
    for l in &func.locals {
        if !is_generic_var_name(&l.name) {
            occupied.insert(l.name.clone());
        }
    }
    let mut renames: BTreeMap<String, String> = BTreeMap::new();
    let mut next_idx = 1u32;
    for l in &mut func.locals {
        if !is_generic_var_name(&l.name) {
            continue;
        }
        let new_name = loop {
            let cand = format!("var_{next_idx}");
            next_idx += 1;
            if occupied.insert(cand.clone()) {
                break cand;
            }
        };
        if new_name != l.name {
            renames.insert(l.name.clone(), new_name.clone());
            l.name = new_name;
        }
    }
    if !renames.is_empty() {
        apply_renames_stmts(&mut func.body, &renames, 0);
    }
}

fn is_generic_var_name(name: &str) -> bool {
    name.strip_prefix("var_")
        .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
}

pub(crate) fn collect_used_vars_stmts(stmts: &[AstStmt], out: &mut BTreeSet<String>, depth: usize) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Expr(e) => collect_used_vars_expr(e, out),
            AstStmtKind::Assign { lhs, rhs } => {
                collect_used_vars_expr(lhs, out);
                collect_used_vars_expr(rhs, out);
            }
            AstStmtKind::VarDecl { init: Some(e), .. } => collect_used_vars_expr(e, out),
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_used_vars_expr(cond, out);
                collect_used_vars_stmts(then_body, out, depth + 1);
                if let Some(eb) = else_body {
                    collect_used_vars_stmts(eb, out, depth + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                collect_used_vars_expr(cond, out);
                collect_used_vars_stmts(body, out, depth + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    collect_used_vars_stmts(core::slice::from_ref(i), out, depth + 1);
                }
                if let Some(c) = cond {
                    collect_used_vars_expr(c, out);
                }
                if let Some(st) = step {
                    collect_used_vars_stmts(core::slice::from_ref(st), out, depth + 1);
                }
                collect_used_vars_stmts(body, out, depth + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                collect_used_vars_expr(selector, out);
                for arm in arms {
                    collect_used_vars_stmts(&arm.body, out, depth + 1);
                }
                if let Some(d) = default {
                    collect_used_vars_stmts(d, out, depth + 1);
                }
            }
            AstStmtKind::Return(Some(e)) => collect_used_vars_expr(e, out),
            AstStmtKind::Block(inner) => collect_used_vars_stmts(inner, out, depth + 1),
            _ => {}
        }
    }
}

pub(crate) fn collect_used_vars_expr(expr: &AstExpr, out: &mut BTreeSet<String>) {
    let mut stack = vec![expr];
    while let Some(e) = stack.pop() {
        match &e.kind {
            AstExprKind::Var(n) => {
                out.insert(n.clone());
            }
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
            AstExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                stack.push(cond);
                stack.push(then_expr);
                stack.push(else_expr);
            }
            AstExprKind::Call { callee, args, .. } => {
                stack.push(callee);
                stack.extend(args.iter());
            }
            _ => {}
        }
    }
}

pub(crate) fn deduplicate_var_names(func: &mut AstFunc) {
    let mut seen = BTreeSet::new();
    seen.insert(func.name.clone());
    for p in &mut func.params {
        if !seen.insert(p.name.clone()) {
            let base = p.name.clone();
            let mut idx = 2u32;
            while !seen.insert(format!("{base}_{idx}")) {
                idx += 1;
            }
            p.name = format!("{base}_{idx}");
        }
    }
    let mut unique_locals = Vec::with_capacity(func.locals.len());
    for l in func.locals.drain(..) {
        if seen.insert(l.name.clone()) {
            unique_locals.push(l);
        }
    }
    func.locals = unique_locals;
}
