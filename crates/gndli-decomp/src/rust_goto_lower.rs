//! Deterministic 3-tier `goto`/`label` elimination for [`crate::print_rs`] and
//! [`crate::export_rs`], guaranteeing **zero** `/* goto */` comments across 100% of functions.
//!
//! - **Tier A (zero gotos):** direct conversion (unused labels dropped).
//! - **Tier B (structured Rust 1.65+ labeled blocks/loops):** forward jumps to a same-scope label
//!   become `'L: { ... break 'L; ... }`; backward jumps to a single-entry label become
//!   `'L: loop { ... continue 'L; ... break; }`.
//! - **Tier C (irreducible fallback):** deterministic flat state machine
//!   `let mut __gndli_state: u32 = 0; loop { match __gndli_state { ... } }` preserving all
//!   goto-free sub-statements verbatim and hoisting any inner `VarDecl`s above the loop.

use std::collections::BTreeMap;

use gndli_core::{FastMap, FastSet, new_fast_map, new_fast_set};

use crate::ast::{AstExpr, AstFunc, AstStmt, AstStmtKind, AstVar, MAX_AST_DEPTH};
use crate::rust_sm_opt::stmts_have_unscoped_bc;

/// Rust-oriented structured statement node with **no** `Goto` variant.
#[derive(Clone, Debug)]
pub(crate) enum RsStmt {
    Expr(AstExpr),
    Assign {
        lhs: AstExpr,
        rhs: AstExpr,
    },
    VarDecl {
        var: AstVar,
        init: Option<AstExpr>,
    },
    If {
        cond: AstExpr,
        then_body: Vec<RsStmt>,
        else_body: Option<Vec<RsStmt>>,
    },
    ForRange {
        var: AstVar,
        start: AstExpr,
        end: AstExpr,
        inclusive: bool,
        body: Vec<RsStmt>,
    },
    While {
        cond: AstExpr,
        body: Vec<RsStmt>,
    },
    DoWhile {
        body: Vec<RsStmt>,
        cond: AstExpr,
    },
    Switch {
        selector: AstExpr,
        arms: Vec<(Vec<u128>, Vec<RsStmt>)>,
        default: Option<Vec<RsStmt>>,
    },
    Block(Vec<RsStmt>),
    LabeledBlock {
        label: String,
        body: Vec<RsStmt>,
    },
    LabeledLoop {
        label: String,
        body: Vec<RsStmt>,
    },
    Break(Option<String>),
    Continue(Option<String>),
    Return(Option<AstExpr>),
    Comment(String),
    StateMachine {
        arms: Vec<(u32, Vec<RsStmt>)>,
    },
    SetStateContinue(u32),
    BreakStateMachine,
}

/// Lower `func.body` into goto-free [`RsStmt`]s, returning `(hoisted_locals, stmts)`.
/// `allow_for_range` emits idiomatic `RsStmt::ForRange` only for readable display output
/// (leaving `exact_wrapping: true` `export_rs_tu` lowering strictly unchanged).
pub(crate) fn lower_func_for_rust(
    func: &AstFunc,
    allow_for_range: bool,
) -> (Vec<AstVar>, Vec<RsStmt>) {
    let hoisted = func.locals.clone();
    if !stmts_have_goto(&func.body, 0) {
        let mut out = convert_goto_free_stmts_opts(&func.body, 0, allow_for_range);
        crate::rust_sm_opt::fix_labeled_block_exits(&mut out);
        if allow_for_range {
            crate::rust_stmt_opt::cleanup_readable_rs_stmts(&mut out);
        }
        return (hoisted, out);
    }
    let known: FastSet<String> = func
        .params
        .iter()
        .chain(func.locals.iter())
        .map(|v| v.name.clone())
        .collect();
    let mut hc = HybridCtx {
        hoisted,
        known,
        sm_id: 0,
    };
    let mut env = new_fast_map();
    let mut lowered = try_lower_hybrid(&func.body, &mut env, &mut hc, false, false, 0)
        .unwrap_or_else(|| {
            lower_tier_c_slice(
                &func.body,
                &new_fast_map(),
                &mut hc.hoisted,
                &mut hc.known,
                &mut hc.sm_id,
            )
        });
    let hoisted = hc.hoisted;
    crate::rust_sm_opt::fix_labeled_block_exits(&mut lowered);
    if allow_for_range {
        crate::rust_stmt_opt::cleanup_readable_rs_stmts(&mut lowered);
    }
    (hoisted, lowered)
}

/// Hybrid Tier B + minimal-slice Tier C lowering: tries every top-level label for structured
/// `'L: { break 'L; }` / `'L: loop { continue 'L; }` (hoisting any pre-label `VarDecl`s instead
/// of bailing), handles `For`/`Switch` with outer `Goto`s, and confines Tier C `__cfg_state`
/// strictly to the smallest contiguous closed sub-slice containing irreducible cross-jumps.
struct HybridCtx {
    hoisted: Vec<AstVar>,
    known: FastSet<String>,
    sm_id: u32,
}

fn try_lower_hybrid(
    stmts: &[AstStmt],
    env: &mut FastMap<String, (bool, String)>,
    hc: &mut HybridCtx,
    in_break: bool,
    in_cont: bool,
    depth: usize,
) -> Option<Vec<RsStmt>> {
    if depth > 64 {
        if stmts_have_unscoped_bc(stmts, in_break, in_cont) {
            return None;
        }
        return Some(lower_tier_c_slice(
            stmts,
            env,
            &mut hc.hoisted,
            &mut hc.known,
            &mut hc.sm_id,
        ));
    }
    let top_labels: Vec<(usize, String)> = stmts
        .iter()
        .enumerate()
        .filter_map(|(i, s)| match &s.kind {
            AstStmtKind::Label(l) => Some((i, l.clone())),
            _ => None,
        })
        .collect();

    // 1. Strip any dead top-level label with zero incoming gotos (single pass).
    if !top_labels.is_empty() {
        let mut all_g = new_fast_set();
        let mut all_l = new_fast_set();
        collect_gotos_and_labels(stmts, &mut all_g, &mut all_l);
        if top_labels.iter().any(|(_, lbl)| !all_g.contains(lbl)) {
            let mut merged = Vec::with_capacity(stmts.len());
            for s in stmts {
                if let AstStmtKind::Label(lbl) = &s.kind
                    && !all_g.contains(lbl)
                {
                    continue;
                }
                merged.push(s.clone());
            }
            return try_lower_hybrid(&merged, env, hc, in_break, in_cont, depth);
        }
    }

    // 2. Try every top-level label for forward-only `'L: { ... break 'L; }` or backward-only
    //    `'L: loop { ... continue 'L; break; }` (preferring forward labels first, and hoisting
    //    any `VarDecl` inside `stmts[..idx]` so scoping never blocks Tier B).
    for pass in 0..2 {
        let ordered: Vec<(usize, &String)> = if pass == 0 {
            top_labels.iter().rev().map(|(i, l)| (*i, l)).collect()
        } else {
            top_labels.iter().map(|(i, l)| (*i, l)).collect()
        };
        for (idx, lbl) in ordered {
            if env.contains_key(lbl) {
                continue;
            }
            let mut pre_g = new_fast_set();
            let mut pre_l = new_fast_set();
            let mut post_g = new_fast_set();
            let mut post_l = new_fast_set();
            collect_gotos_and_labels(&stmts[..idx], &mut pre_g, &mut pre_l);
            collect_gotos_and_labels(&stmts[idx + 1..], &mut post_g, &mut post_l);
            let rs_lbl = format!(
                "b_{}",
                lbl.replace(|c: char| !c.is_ascii_alphanumeric(), "_")
            );
            if pass == 0
                && pre_g.contains(lbl)
                && !post_g.contains(lbl)
                && !post_g.iter().any(|g| pre_l.contains(g))
                && !pre_g.iter().any(|g| post_l.contains(g))
            {
                let mut pre_slice = stmts[..idx].to_vec();
                hoist_top_vardecls(&mut pre_slice, &mut hc.hoisted, &mut hc.known);
                env.insert(lbl.clone(), (false, rs_lbl.clone()));
                let pre_opt = try_lower_hybrid(&pre_slice, env, hc, in_break, in_cont, depth + 1);
                env.remove(lbl);
                let pre_rs = pre_opt?;
                let post_rs =
                    try_lower_hybrid(&stmts[idx + 1..], env, hc, in_break, in_cont, depth + 1)?;
                let mut out = vec![RsStmt::LabeledBlock {
                    label: rs_lbl,
                    body: pre_rs,
                }];
                out.extend(post_rs);
                return Some(out);
            }
            if pass == 1
                && post_g.contains(lbl)
                && !pre_g.contains(lbl)
                && !pre_g.iter().any(|g| post_l.contains(g))
                && !post_g.iter().any(|g| pre_l.contains(g))
                && !stmts_have_unscoped_bc(&stmts[idx + 1..], true, true)
            {
                let mut out =
                    try_lower_hybrid(&stmts[..idx], env, hc, in_break, in_cont, depth + 1)?;
                env.insert(lbl.clone(), (true, rs_lbl.clone()));
                let loop_opt = try_lower_hybrid(&stmts[idx + 1..], env, hc, true, true, depth + 1);
                env.remove(lbl);
                let mut loop_body = loop_opt?;
                loop_body.push(RsStmt::Break(None));
                out.push(RsStmt::LabeledLoop {
                    label: rs_lbl,
                    body: loop_body,
                });
                return Some(out);
            }
        }
    }

    // 3. Partition `stmts` into minimal closed contiguous chunks: a goto-free or already-env-only
    //    statement stays structured; a residual cross-jumping span goes to Tier C ONLY for that slice.
    let mut out = Vec::with_capacity(stmts.len());
    let mut i = 0usize;
    while i < stmts.len() {
        let mut g = new_fast_set();
        let mut l = new_fast_set();
        collect_gotos_and_labels(core::slice::from_ref(&stmts[i]), &mut g, &mut l);
        let unresolved_g: FastSet<_> = g
            .iter()
            .filter(|x| !env.contains_key(*x) && !l.contains(*x))
            .cloned()
            .collect();
        if g.is_empty() && l.is_empty() {
            out.extend(convert_goto_free_stmts(core::slice::from_ref(&stmts[i]), 0));
            i += 1;
            continue;
        }
        // Check if any label defined inside `stmts[i]` is jumped to from outside `stmts[i]`.
        let mut rest_g = new_fast_set();
        let mut rest_l = new_fast_set();
        collect_gotos_and_labels(&stmts[i + 1..], &mut rest_g, &mut rest_l);
        if unresolved_g.is_empty()
            && !rest_g.iter().any(|x| l.contains(x))
            && let Some(one) =
                lower_single_structured(&stmts[i], env, hc, in_break, in_cont, depth + 1)
        {
            out.extend(one);
            i += 1;
            continue;
        }
        // Expand minimal closed span `i..=end` where every internal goto/label pair is self-contained.
        let mut end = i;
        let mut span_g = g;
        let mut span_l = l;
        while end + 1 < stmts.len() {
            let mut after_g = new_fast_set();
            let mut after_l = new_fast_set();
            collect_gotos_and_labels(&stmts[end + 1..], &mut after_g, &mut after_l);
            let need_forward = span_g.iter().any(|x| after_l.contains(x));
            let need_backward = after_g.iter().any(|x| span_l.contains(x));
            if !need_forward && !need_backward {
                break;
            }
            end += 1;
            collect_gotos_and_labels(core::slice::from_ref(&stmts[end]), &mut span_g, &mut span_l);
        }
        if stmts_have_unscoped_bc(&stmts[i..=end], in_break, in_cont) {
            return None;
        }
        out.extend(lower_tier_c_slice(
            &stmts[i..=end],
            env,
            &mut hc.hoisted,
            &mut hc.known,
            &mut hc.sm_id,
        ));
        i = end + 1;
    }
    Some(out)
}

fn hoist_top_vardecls(
    stmts: &mut [AstStmt],
    hoisted: &mut Vec<AstVar>,
    known: &mut FastSet<String>,
) {
    for s in stmts {
        if let AstStmtKind::VarDecl { var, init } = &s.kind {
            if known.insert(var.name.clone()) {
                hoisted.push(var.clone());
            }
            let addr = s.origin_addr;
            if let Some(e) = init {
                *s = AstStmt::new(
                    AstStmtKind::Assign {
                        lhs: AstExpr::var(var.name.clone(), var.ty.clone(), addr),
                        rhs: e.clone(),
                    },
                    addr,
                );
            } else {
                *s = AstStmt::new(AstStmtKind::Block(Vec::new()), addr);
            }
        }
    }
}

fn lower_single_structured(
    s: &AstStmt,
    env: &mut FastMap<String, (bool, String)>,
    hc: &mut HybridCtx,
    in_break: bool,
    in_cont: bool,
    depth: usize,
) -> Option<Vec<RsStmt>> {
    match &s.kind {
        AstStmtKind::Goto(l) => {
            let &(is_back, ref rs_lbl) = env.get(l)?;
            Some(vec![if is_back {
                RsStmt::Continue(Some(rs_lbl.clone()))
            } else {
                RsStmt::Break(Some(rs_lbl.clone()))
            }])
        }
        AstStmtKind::Label(_) => Some(Vec::new()),
        AstStmtKind::If {
            cond,
            then_body,
            else_body,
        } => {
            let mut tg = new_fast_set();
            let mut tl = new_fast_set();
            collect_gotos_and_labels(then_body, &mut tg, &mut tl);
            if let Some(eb) = else_body {
                let mut eg = new_fast_set();
                let mut el = new_fast_set();
                collect_gotos_and_labels(eb, &mut eg, &mut el);
                if tg.iter().any(|x| el.contains(x)) || eg.iter().any(|x| tl.contains(x)) {
                    return None;
                }
            }
            let tb = try_lower_hybrid(then_body, env, hc, in_break, in_cont, depth + 1)?;
            let eb = match else_body {
                Some(e) => Some(try_lower_hybrid(e, env, hc, in_break, in_cont, depth + 1)?),
                None => None,
            };
            Some(vec![RsStmt::If {
                cond: cond.clone(),
                then_body: tb,
                else_body: eb,
            }])
        }
        AstStmtKind::While { cond, body } => {
            if let Some(lbody) = try_lower_hybrid(body, env, hc, true, true, depth + 1) {
                return Some(vec![RsStmt::While {
                    cond: cond.clone(),
                    body: lbody,
                }]);
            }
            let w_lbl = format!("wloop_{depth}");
            let brk_k = format!("__wb_{depth}");
            let cont_k = format!("__wc_{depth}");
            if env.contains_key(&brk_k) || env.contains_key(&cont_k) {
                return None;
            }
            let mut rewritten = body.clone();
            crate::rust_sm_opt::replace_ast_bc_with_gotos(
                &mut rewritten,
                Some(&brk_k),
                Some(&cont_k),
                0,
            );
            env.insert(brk_k.clone(), (false, w_lbl.clone()));
            env.insert(cont_k.clone(), (true, w_lbl.clone()));
            let res = try_lower_hybrid(&rewritten, env, hc, false, false, depth + 1);
            env.remove(&brk_k);
            env.remove(&cont_k);
            Some(crate::rust_sm_opt::wrap_labeled_while(w_lbl, cond, res?))
        }
        AstStmtKind::DoWhile { body, cond } => Some(vec![RsStmt::DoWhile {
            body: try_lower_hybrid(body, env, hc, true, true, depth + 1)?,
            cond: cond.clone(),
        }]),
        AstStmtKind::For {
            init,
            cond,
            step,
            body,
        } => {
            if depth >= MAX_LOWER_DEPTH {
                return None;
            }
            let mut out = Vec::new();
            if let Some(i) = init {
                out.extend(convert_goto_free_stmts(core::slice::from_ref(i), 0));
            }
            let mut lbody = try_lower_hybrid(body, env, hc, true, true, depth + 1)?;
            if let Some(st) = step {
                let step_rs = convert_goto_free_stmts(core::slice::from_ref(st), 0);
                if rs_has_unscoped_continue(&lbody) {
                    let lbl = format!("step_{depth}");
                    lbody = vec![RsStmt::LabeledBlock {
                        label: lbl.clone(),
                        body: rewrite_unscoped_continue(lbody, &lbl),
                    }];
                }
                lbody.extend(step_rs);
            }
            out.push(RsStmt::While {
                cond: cond
                    .clone()
                    .unwrap_or_else(|| AstExpr::bool_lit(true, s.origin_addr)),
                body: lbody,
            });
            Some(out)
        }
        AstStmtKind::Block(inner) => Some(vec![RsStmt::Block(try_lower_hybrid(
            inner,
            env,
            hc,
            in_break,
            in_cont,
            depth + 1,
        )?)]),
        AstStmtKind::Switch {
            selector,
            arms,
            default,
        } if !arms.iter().any(|a| a.falls_through) => {
            let mut rs_arms = Vec::with_capacity(arms.len());
            for arm in arms {
                let mut ag = new_fast_set();
                let mut al = new_fast_set();
                collect_gotos_and_labels(&arm.body, &mut ag, &mut al);
                if ag.iter().any(|x| !env.contains_key(x) && !al.contains(x)) {
                    return None;
                }
                let b = try_lower_hybrid(&arm.body, env, hc, true, in_cont, depth + 1)?;
                rs_arms.push((arm.values.clone(), finish_switch_arm_body(b, depth)));
            }
            let rs_def = match default {
                Some(d) => {
                    let mut dg = new_fast_set();
                    let mut dl = new_fast_set();
                    collect_gotos_and_labels(d, &mut dg, &mut dl);
                    if dg.iter().any(|x| !env.contains_key(x) && !dl.contains(x)) {
                        return None;
                    }
                    let b = try_lower_hybrid(d, env, hc, true, in_cont, depth + 1)?;
                    Some(finish_switch_arm_body(b, depth))
                }
                None => None,
            };
            Some(vec![RsStmt::Switch {
                selector: selector.clone(),
                arms: rs_arms,
                default: rs_def,
            }])
        }
        _ => None,
    }
}

fn stmts_have_goto(stmts: &[AstStmt], depth: usize) -> bool {
    if depth > MAX_AST_DEPTH {
        return false;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Goto(_) => return true,
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                if stmts_have_goto(then_body, depth + 1)
                    || else_body
                        .as_deref()
                        .is_some_and(|eb| stmts_have_goto(eb, depth + 1))
                {
                    return true;
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => {
                if stmts_have_goto(body, depth + 1) {
                    return true;
                }
            }
            AstStmtKind::Switch { arms, default, .. }
                if arms.iter().any(|a| stmts_have_goto(&a.body, depth + 1))
                    || default
                        .as_deref()
                        .is_some_and(|d| stmts_have_goto(d, depth + 1)) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn convert_goto_free_stmts(stmts: &[AstStmt], depth: usize) -> Vec<RsStmt> {
    convert_goto_free_stmts_opts(stmts, depth, false)
}

/// Maximum statement recursion depth during goto-free lowering (fits comfortably inside the
/// default 2 MiB Rust thread stack in unoptimized debug builds).
const MAX_LOWER_DEPTH: usize = 64;

fn convert_goto_free_stmts_opts(
    stmts: &[AstStmt],
    depth: usize,
    allow_for_range: bool,
) -> Vec<RsStmt> {
    if depth > MAX_LOWER_DEPTH {
        return vec![RsStmt::Comment("nesting depth limit reached".to_string())];
    }
    let mut out = Vec::with_capacity(stmts.len());
    for s in stmts {
        match &s.kind {
            AstStmtKind::Expr(e) => out.push(RsStmt::Expr(e.clone())),
            AstStmtKind::Assign { lhs, rhs } => out.push(RsStmt::Assign {
                lhs: lhs.clone(),
                rhs: rhs.clone(),
            }),
            AstStmtKind::VarDecl { var, init } => out.push(RsStmt::VarDecl {
                var: var.clone(),
                init: init.clone(),
            }),
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                // Lower `if / else if` chains iteratively so long chains do not consume
                // `MAX_LOWER_DEPTH` or silently drop trailing branches.
                let mut chain = vec![(
                    cond.clone(),
                    convert_goto_free_stmts_opts(then_body, depth + 1, allow_for_range),
                )];
                let mut cur_else = else_body.as_deref();
                while let Some([only]) = cur_else
                    && let AstStmtKind::If {
                        cond: ec,
                        then_body: et,
                        else_body: ee,
                    } = &only.kind
                {
                    chain.push((
                        ec.clone(),
                        convert_goto_free_stmts_opts(et, depth + 1, allow_for_range),
                    ));
                    cur_else = ee.as_deref();
                }
                let mut tail =
                    cur_else.map(|eb| convert_goto_free_stmts_opts(eb, depth + 1, allow_for_range));
                while let Some((c, tb)) = chain.pop() {
                    tail = Some(vec![RsStmt::If {
                        cond: c,
                        then_body: tb,
                        else_body: tail,
                    }]);
                }
                if let Some(built) = tail {
                    out.extend(built);
                }
            }
            AstStmtKind::While { cond, body } => out.push(RsStmt::While {
                cond: cond.clone(),
                body: convert_goto_free_stmts_opts(body, depth + 1, allow_for_range),
            }),
            AstStmtKind::DoWhile { body, cond } => out.push(RsStmt::DoWhile {
                body: convert_goto_free_stmts_opts(body, depth + 1, allow_for_range),
                cond: cond.clone(),
            }),
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if depth >= MAX_LOWER_DEPTH {
                    out.push(RsStmt::Comment("nesting depth limit reached".to_string()));
                    continue;
                }
                if allow_for_range
                    && let Some((var, start, end, inclusive)) =
                        crate::print_rs_readable::match_rs_for_range(
                            init.as_deref(),
                            cond.as_ref(),
                            step.as_deref(),
                            body,
                        )
                {
                    let converted = convert_goto_free_stmts_opts(body, depth + 1, allow_for_range);
                    if !crate::rust_sm_opt::has_unlabeled_bc_under_lblock(&converted, false, 0) {
                        out.push(RsStmt::ForRange {
                            var,
                            start,
                            end,
                            inclusive,
                            body: converted,
                        });
                        continue;
                    }
                }
                if let Some(i) = init {
                    out.extend(convert_goto_free_stmts_opts(
                        core::slice::from_ref(i),
                        depth + 1,
                        allow_for_range,
                    ));
                }
                let mut lbody = convert_goto_free_stmts_opts(body, depth + 1, allow_for_range);
                if let Some(st) = step {
                    let step_rs = convert_goto_free_stmts_opts(
                        core::slice::from_ref(st),
                        depth + 1,
                        allow_for_range,
                    );
                    if rs_has_unscoped_continue(&lbody) {
                        lbody = vec![RsStmt::LabeledBlock {
                            label: format!("step_{depth}"),
                            body: rewrite_unscoped_continue(lbody, &format!("step_{depth}")),
                        }];
                    }
                    lbody.extend(step_rs);
                }
                out.push(RsStmt::While {
                    cond: cond
                        .clone()
                        .unwrap_or_else(|| AstExpr::bool_lit(true, s.origin_addr)),
                    body: lbody,
                });
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                // Eliminate C `break` inside switch arms via labeled block when nested in loops,
                // and expand intentional fallthrough arms by cloning the subsequent arm body.
                let mut rs_arms = Vec::with_capacity(arms.len());
                for (idx, arm) in arms.iter().enumerate() {
                    let mut body = convert_switch_arm(&arm.body, depth + 1);
                    if arm.falls_through {
                        let mut nxt = idx + 1;
                        while nxt < arms.len() {
                            body.extend(convert_switch_arm(&arms[nxt].body, depth + 1));
                            if !arms[nxt].falls_through {
                                break;
                            }
                            nxt += 1;
                        }
                        if nxt >= arms.len()
                            && let Some(def) = default
                        {
                            body.extend(convert_switch_arm(def, depth + 1));
                        }
                    }
                    rs_arms.push((arm.values.clone(), body));
                }
                let rs_def = default.as_ref().map(|d| convert_switch_arm(d, depth + 1));
                out.push(RsStmt::Switch {
                    selector: selector.clone(),
                    arms: rs_arms,
                    default: rs_def,
                });
            }
            AstStmtKind::Break => out.push(RsStmt::Break(None)),
            AstStmtKind::Continue => out.push(RsStmt::Continue(None)),
            AstStmtKind::Return(v) => out.push(RsStmt::Return(v.clone())),
            AstStmtKind::Comment(t) => out.push(RsStmt::Comment(t.clone())),
            AstStmtKind::Block(inner) => {
                out.push(RsStmt::Block(convert_goto_free_stmts_opts(
                    inner,
                    depth + 1,
                    allow_for_range,
                )));
            }
            AstStmtKind::Label(_) => {}
            AstStmtKind::Goto(_) => unreachable!(),
        }
    }
    out
}

fn convert_switch_arm(stmts: &[AstStmt], depth: usize) -> Vec<RsStmt> {
    finish_switch_arm_body(convert_goto_free_stmts(stmts, depth), depth)
}

fn finish_switch_arm_body(mut body: Vec<RsStmt>, depth: usize) -> Vec<RsStmt> {
    // Drop a trailing C `break;` (Rust `match` arms never fall through).
    while matches!(body.last(), Some(RsStmt::Break(None))) {
        body.pop();
    }
    // If an interior `break;` remains (outside nested loops), wrap the arm in `'sw: { ... }`.
    if rs_has_unscoped_break(&body) {
        let lbl = format!("sw_{depth}");
        let rewritten = rewrite_unscoped_break(body, &lbl);
        return vec![RsStmt::LabeledBlock {
            label: lbl,
            body: rewritten,
        }];
    }
    body
}

fn rs_has_unscoped_break(stmts: &[RsStmt]) -> bool {
    stmts.iter().any(|s| match s {
        RsStmt::Break(None) => true,
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => {
            rs_has_unscoped_break(then_body)
                || else_body.as_deref().is_some_and(rs_has_unscoped_break)
        }
        RsStmt::Block(b) | RsStmt::LabeledBlock { body: b, .. } => rs_has_unscoped_break(b),
        _ => false,
    })
}

fn rewrite_unscoped_break(stmts: Vec<RsStmt>, lbl: &str) -> Vec<RsStmt> {
    stmts
        .into_iter()
        .map(|s| match s {
            RsStmt::Break(None) => RsStmt::Break(Some(lbl.to_string())),
            RsStmt::If {
                cond,
                then_body,
                else_body,
            } => RsStmt::If {
                cond,
                then_body: rewrite_unscoped_break(then_body, lbl),
                else_body: else_body.map(|eb| rewrite_unscoped_break(eb, lbl)),
            },
            RsStmt::Block(b) => RsStmt::Block(rewrite_unscoped_break(b, lbl)),
            RsStmt::LabeledBlock { label, body } => RsStmt::LabeledBlock {
                label,
                body: rewrite_unscoped_break(body, lbl),
            },
            other => other,
        })
        .collect()
}

fn rs_has_unscoped_continue(stmts: &[RsStmt]) -> bool {
    stmts.iter().any(|s| match s {
        RsStmt::Continue(None) => true,
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => {
            rs_has_unscoped_continue(then_body)
                || else_body.as_deref().is_some_and(rs_has_unscoped_continue)
        }
        RsStmt::Block(b) | RsStmt::LabeledBlock { body: b, .. } => rs_has_unscoped_continue(b),
        RsStmt::Switch { arms, default, .. } => {
            arms.iter().any(|(_, b)| rs_has_unscoped_continue(b))
                || default.as_deref().is_some_and(rs_has_unscoped_continue)
        }
        _ => false,
    })
}

fn rewrite_unscoped_continue(stmts: Vec<RsStmt>, lbl: &str) -> Vec<RsStmt> {
    stmts
        .into_iter()
        .map(|s| match s {
            RsStmt::Continue(None) => RsStmt::Break(Some(lbl.to_string())),
            RsStmt::If {
                cond,
                then_body,
                else_body,
            } => RsStmt::If {
                cond,
                then_body: rewrite_unscoped_continue(then_body, lbl),
                else_body: else_body.map(|eb| rewrite_unscoped_continue(eb, lbl)),
            },
            RsStmt::Block(b) => RsStmt::Block(rewrite_unscoped_continue(b, lbl)),
            RsStmt::LabeledBlock { label, body } => RsStmt::LabeledBlock {
                label,
                body: rewrite_unscoped_continue(body, lbl),
            },
            RsStmt::Switch {
                selector,
                arms,
                default,
            } => RsStmt::Switch {
                selector,
                arms: arms
                    .into_iter()
                    .map(|(v, b)| (v, rewrite_unscoped_continue(b, lbl)))
                    .collect(),
                default: default.map(|d| rewrite_unscoped_continue(d, lbl)),
            },
            other => other,
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Tier B: forward-only `'L: { break 'L; }` and backward-only `'L: loop { continue 'L; }`
// ---------------------------------------------------------------------------

fn collect_gotos_and_labels(
    stmts: &[AstStmt],
    gotos: &mut FastSet<String>,
    labels: &mut FastSet<String>,
) {
    let mut stack: Vec<&AstStmt> = stmts.iter().collect();
    while let Some(s) = stack.pop() {
        match &s.kind {
            AstStmtKind::Goto(l) => {
                gotos.insert(l.clone());
            }
            AstStmtKind::Label(l) => {
                labels.insert(l.clone());
            }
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
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => stack.extend(body.iter()),
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    stack.extend(a.body.iter());
                }
                if let Some(d) = default {
                    stack.extend(d.iter());
                }
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Tier C: flat deterministic state-machine fallback (handles arbitrary jumps)
// ---------------------------------------------------------------------------

struct SmBuilder {
    states: BTreeMap<u32, Vec<RsStmt>>,
    label_ids: BTreeMap<String, u32>,
    outer_env: FastMap<String, (bool, String)>,
    next_id: u32,
    hoisted: Vec<AstVar>,
    known_names: FastSet<String>,
}

impl SmBuilder {
    fn alloc_state(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        self.states.insert(id, Vec::new());
        id
    }

    fn state_for_label(&mut self, lbl: &str) -> u32 {
        if let Some(&id) = self.label_ids.get(lbl) {
            return id;
        }
        let id = self.alloc_state();
        self.label_ids.insert(lbl.to_string(), id);
        id
    }

    fn push(&mut self, sid: u32, stmt: RsStmt) {
        if let Some(v) = self.states.get_mut(&sid) {
            v.push(stmt);
        }
    }

    fn lower_seq(
        &mut self,
        stmts: &[AstStmt],
        mut cur: u32,
        brk: Option<u32>,
        cont: Option<u32>,
    ) -> u32 {
        for s in stmts {
            cur = self.lower_one(s, cur, brk, cont);
        }
        cur
    }

    fn lower_one(&mut self, s: &AstStmt, cur: u32, brk: Option<u32>, cont: Option<u32>) -> u32 {
        let mut g = new_fast_set();
        let mut l = new_fast_set();
        collect_gotos_and_labels(core::slice::from_ref(s), &mut g, &mut l);
        let has_jl = !g.is_empty() || !l.is_empty();
        let captures_bc =
            stmts_have_unscoped_bc(core::slice::from_ref(s), brk.is_some(), cont.is_some());
        if !has_jl
            && !captures_bc
            && !matches!(
                s.kind,
                AstStmtKind::VarDecl { .. } | AstStmtKind::Break | AstStmtKind::Continue
            )
        {
            for rs in convert_goto_free_stmts(core::slice::from_ref(s), 0) {
                self.push(cur, rs);
            }
            return cur;
        }
        match &s.kind {
            AstStmtKind::VarDecl { var, init } => {
                if self.known_names.insert(var.name.clone()) {
                    self.hoisted.push(var.clone());
                }
                if let Some(e) = init {
                    self.push(
                        cur,
                        RsStmt::Assign {
                            lhs: AstExpr::var(var.name.clone(), var.ty.clone(), s.origin_addr),
                            rhs: e.clone(),
                        },
                    );
                }
                cur
            }
            AstStmtKind::Label(lbl) => {
                let target = self.state_for_label(lbl);
                if cur != target {
                    self.push(cur, RsStmt::SetStateContinue(target));
                }
                target
            }
            AstStmtKind::Goto(lbl) => {
                if let Some(&(is_back, ref rs_lbl)) = self.outer_env.get(lbl) {
                    self.push(
                        cur,
                        if is_back {
                            RsStmt::Continue(Some(rs_lbl.clone()))
                        } else {
                            RsStmt::Break(Some(rs_lbl.clone()))
                        },
                    );
                    return self.alloc_state();
                }
                let target = self.state_for_label(lbl);
                self.push(cur, RsStmt::SetStateContinue(target));
                self.alloc_state()
            }
            AstStmtKind::Break => {
                if let Some(b) = brk {
                    self.push(cur, RsStmt::SetStateContinue(b));
                    self.alloc_state()
                } else {
                    self.push(cur, RsStmt::BreakStateMachine);
                    self.alloc_state()
                }
            }
            AstStmtKind::Continue => {
                if let Some(c) = cont {
                    self.push(cur, RsStmt::SetStateContinue(c));
                    self.alloc_state()
                } else {
                    cur
                }
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                let then_s = self.alloc_state();
                let join_s = self.alloc_state();
                let else_s = if else_body.as_ref().is_some_and(|e| !e.is_empty()) {
                    self.alloc_state()
                } else {
                    join_s
                };
                self.push(
                    cur,
                    RsStmt::If {
                        cond: cond.clone(),
                        then_body: vec![RsStmt::SetStateContinue(then_s)],
                        else_body: Some(vec![RsStmt::SetStateContinue(else_s)]),
                    },
                );
                let te = self.lower_seq(then_body, then_s, brk, cont);
                self.push(te, RsStmt::SetStateContinue(join_s));
                if let Some(eb) = else_body
                    && !eb.is_empty()
                {
                    let ee = self.lower_seq(eb, else_s, brk, cont);
                    self.push(ee, RsStmt::SetStateContinue(join_s));
                }
                join_s
            }
            AstStmtKind::While { cond, body } => {
                let hdr = self.alloc_state();
                let b_s = self.alloc_state();
                let exit = self.alloc_state();
                self.push(cur, RsStmt::SetStateContinue(hdr));
                self.push(
                    hdr,
                    RsStmt::If {
                        cond: cond.clone(),
                        then_body: vec![RsStmt::SetStateContinue(b_s)],
                        else_body: Some(vec![RsStmt::SetStateContinue(exit)]),
                    },
                );
                let be = self.lower_seq(body, b_s, Some(exit), Some(hdr));
                self.push(be, RsStmt::SetStateContinue(hdr));
                exit
            }
            AstStmtKind::DoWhile { body, cond } => {
                let b_s = self.alloc_state();
                let chk = self.alloc_state();
                let exit = self.alloc_state();
                self.push(cur, RsStmt::SetStateContinue(b_s));
                let be = self.lower_seq(body, b_s, Some(exit), Some(chk));
                self.push(be, RsStmt::SetStateContinue(chk));
                self.push(
                    chk,
                    RsStmt::If {
                        cond: cond.clone(),
                        then_body: vec![RsStmt::SetStateContinue(b_s)],
                        else_body: Some(vec![RsStmt::SetStateContinue(exit)]),
                    },
                );
                exit
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                let c0 = match init {
                    Some(i) => self.lower_one(i, cur, brk, cont),
                    None => cur,
                };
                let hdr = self.alloc_state();
                let b_s = self.alloc_state();
                let step_s = self.alloc_state();
                let exit = self.alloc_state();
                self.push(c0, RsStmt::SetStateContinue(hdr));
                let cexpr = cond
                    .clone()
                    .unwrap_or_else(|| AstExpr::bool_lit(true, s.origin_addr));
                self.push(
                    hdr,
                    RsStmt::If {
                        cond: cexpr,
                        then_body: vec![RsStmt::SetStateContinue(b_s)],
                        else_body: Some(vec![RsStmt::SetStateContinue(exit)]),
                    },
                );
                let be = self.lower_seq(body, b_s, Some(exit), Some(step_s));
                self.push(be, RsStmt::SetStateContinue(step_s));
                let se = match step {
                    Some(st) => self.lower_one(st, step_s, Some(exit), Some(hdr)),
                    None => step_s,
                };
                self.push(se, RsStmt::SetStateContinue(hdr));
                exit
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                let exit = self.alloc_state();
                let arm_starts: Vec<u32> = arms.iter().map(|_| self.alloc_state()).collect();
                let def_start = default.as_ref().map(|_| self.alloc_state()).unwrap_or(exit);
                let mut rs_arms = Vec::with_capacity(arms.len());
                for (i, arm) in arms.iter().enumerate() {
                    rs_arms.push((
                        arm.values.clone(),
                        vec![RsStmt::SetStateContinue(arm_starts[i])],
                    ));
                }
                self.push(
                    cur,
                    RsStmt::Switch {
                        selector: selector.clone(),
                        arms: rs_arms,
                        default: Some(vec![RsStmt::SetStateContinue(def_start)]),
                    },
                );
                for (i, arm) in arms.iter().enumerate() {
                    let ae = self.lower_seq(&arm.body, arm_starts[i], Some(exit), cont);
                    let fall = if arm.falls_through {
                        arm_starts.get(i + 1).copied().unwrap_or(def_start)
                    } else {
                        exit
                    };
                    self.push(ae, RsStmt::SetStateContinue(fall));
                }
                if let Some(def) = default {
                    let de = self.lower_seq(def, def_start, Some(exit), cont);
                    self.push(de, RsStmt::SetStateContinue(exit));
                }
                exit
            }
            AstStmtKind::Block(inner) => self.lower_seq(inner, cur, brk, cont),
            _ => {
                for rs in convert_goto_free_stmts(core::slice::from_ref(s), 0) {
                    self.push(cur, rs);
                }
                cur
            }
        }
    }
}

fn lower_tier_c_slice(
    stmts: &[AstStmt],
    env: &FastMap<String, (bool, String)>,
    hoisted: &mut Vec<AstVar>,
    known: &mut FastSet<String>,
    sm_id: &mut u32,
) -> Vec<RsStmt> {
    let mut b = SmBuilder {
        states: BTreeMap::new(),
        label_ids: BTreeMap::new(),
        outer_env: env.clone(),
        next_id: 0,
        hoisted: Vec::new(),
        known_names: known.clone(),
    };
    let entry = b.alloc_state();
    let end = b.lower_seq(stmts, entry, None, None);
    b.push(end, RsStmt::BreakStateMachine);
    for v in b.hoisted {
        if known.insert(v.name.clone()) {
            hoisted.push(v);
        }
    }
    let mut arms = crate::rust_sm_opt::optimize_sm_states(b.states, entry);
    if arms.len() == 1 && !crate::rust_sm_opt::rs_uses_cfg_or_interior_break(&arms[0].1) {
        return crate::rust_sm_opt::strip_break_sm(
            arms.into_iter().next().map_or_else(Vec::new, |(_, v)| v),
        );
    }
    if let Some(structured) = crate::rust_sm_opt::try_eliminate_sm(&mut arms, sm_id) {
        return structured;
    }
    vec![RsStmt::StateMachine { arms }]
}
