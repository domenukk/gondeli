//! AST-level `if`-tree to `switch` recovery, including single-hop case fallthrough via
//! internal `goto lbl` targeting a label inside a sibling case arm.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{FastMap, new_fast_map};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstStmt, AstStmtKind, AstSwitchArm, AstType, AstUnaryOp,
    MAX_AST_DEPTH,
};

/// Collapse eligible cascaded or binary-search `if` chains on a single integer selector into
/// `AstStmtKind::Switch` statements (including clean fallthrough pairs where one arm is
/// `goto lbl` into a sibling arm's `lbl:` suffix).
pub(crate) fn recover_ast_switches(stmts: Vec<AstStmt>, depth: usize) -> Vec<AstStmt> {
    if depth > MAX_AST_DEPTH {
        return stmts;
    }
    let mut out = Vec::with_capacity(stmts.len());
    let mut idx = 0usize;
    while idx < stmts.len() {
        let stmt = stmts[idx].clone();
        let addr = stmt.origin_addr;
        // Also handle flattened sequential guard chains `if (v == c) { goto lbl; }` followed
        // by another `if` on the same variable (produced when `prune_branches_stmts` strips
        // `else` after a terminal `goto` or `return`).
        if let AstStmtKind::If { ref cond, .. } = stmt.kind
            && let Some((consumed, sw)) = try_collapse_seq_and_if_to_switch(&stmts[idx..], cond)
        {
            out.push(AstStmt::new(recurse_switch(sw, depth + 1), addr));
            idx += consumed;
            continue;
        }
        let kind = match stmt.kind {
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                let tb = recover_ast_switches(then_body, depth + 1);
                let eb = else_body.map(|e| recover_ast_switches(e, depth + 1));
                if let Some(ref e_stmts) = eb
                    && tb.len() == 1
                    && let AstStmtKind::Switch {
                        ref selector,
                        ref arms,
                        default: Some(ref def),
                    } = tb[0].kind
                    && is_redundant_switch_range_guard(&cond, selector, arms)
                    && crate::ast_struct_opt::stmts_struct_eq(e_stmts, def, 0)
                    && !stmts_have_unscoped_break(e_stmts, 0)
                {
                    tb.into_iter()
                        .next()
                        .unwrap_or(AstStmt::new(
                            AstStmtKind::If {
                                cond,
                                then_body: Vec::new(),
                                else_body: eb,
                            },
                            addr,
                        ))
                        .kind
                } else {
                    AstStmtKind::If {
                        cond,
                        then_body: tb,
                        else_body: eb,
                    }
                }
            }
            AstStmtKind::While { cond, body } => AstStmtKind::While {
                cond,
                body: recover_ast_switches(body, depth + 1),
            },
            AstStmtKind::DoWhile { body, cond } => AstStmtKind::DoWhile {
                body: recover_ast_switches(body, depth + 1),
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
                body: recover_ast_switches(body, depth + 1),
            },
            AstStmtKind::Switch { .. } => recurse_switch(stmt.kind, depth + 1),
            AstStmtKind::Block(inner) => AstStmtKind::Block(recover_ast_switches(inner, depth + 1)),
            other => other,
        };
        out.push(AstStmt::new(kind, addr));
        idx += 1;
    }
    out
}

fn recurse_switch(sw: AstStmtKind, depth: usize) -> AstStmtKind {
    match sw {
        AstStmtKind::Switch {
            selector,
            arms,
            default,
        } => {
            let mut rec_arms: Vec<AstSwitchArm> = arms
                .into_iter()
                .map(|arm| AstSwitchArm {
                    values: arm.values,
                    body: recover_ast_switches(arm.body, depth),
                    falls_through: arm.falls_through,
                })
                .collect();
            collapse_switch_fallthrough_gotos(&mut rec_arms);
            sort_switch_arm_runs(&mut rec_arms);
            AstStmtKind::Switch {
                selector,
                arms: rec_arms,
                default: default.map(|d| recover_ast_switches(d, depth)),
            }
        }
        other => other,
    }
}

/// Convert `case C: goto L;` into an inline fallthrough when `L:` appears at the top level of
/// a single sibling arm `P` (`case P: prefix; /* fallthrough */ case C: suffix;`).
fn collapse_switch_fallthrough_gotos(arms: &mut Vec<AstSwitchArm>) {
    let mut goto_arms: FastMap<String, Vec<usize>> = new_fast_map();
    for (idx, arm) in arms.iter().enumerate() {
        if !arm.falls_through
            && arm.body.len() == 1
            && let AstStmtKind::Goto(lbl) = &arm.body[0].kind
        {
            goto_arms.entry(lbl.clone()).or_default().push(idx);
        }
    }
    if goto_arms.is_empty() {
        return;
    }
    let mut label_owners: FastMap<String, (usize, usize)> = new_fast_map();
    for (idx, arm) in arms.iter().enumerate() {
        for (pos, s) in arm.body.iter().enumerate() {
            if let AstStmtKind::Label(lbl) = &s.kind
                && goto_arms.contains_key(lbl)
                && label_owners.insert(lbl.clone(), (idx, pos)).is_some()
            {
                return;
            }
        }
    }
    if label_owners.is_empty() {
        return;
    }
    let mut consumed: BTreeSet<usize> = BTreeSet::new();
    let mut splits: BTreeMap<usize, Vec<(usize, String, Vec<u128>)>> = BTreeMap::new();
    for (lbl, (owner_idx, pos)) in label_owners {
        if arms[owner_idx].falls_through {
            continue;
        }
        let Some(src_indices) = goto_arms.get(&lbl) else {
            continue;
        };
        if src_indices.contains(&owner_idx) {
            continue;
        }
        let mut vals = Vec::new();
        for &si in src_indices {
            vals.extend_from_slice(&arms[si].values);
            consumed.insert(si);
        }
        splits.entry(owner_idx).or_default().push((pos, lbl, vals));
    }
    if consumed.is_empty() {
        return;
    }
    let old = core::mem::take(arms);
    for (idx, arm) in old.into_iter().enumerate() {
        if consumed.contains(&idx) {
            continue;
        }
        if let Some(mut arm_splits) = splits.remove(&idx) {
            arm_splits.sort_by_key(|(pos, _, _)| *pos);
            let mut cur_vals = arm.values;
            let mut start = 0usize;
            for (pos, _lbl, next_vals) in arm_splits {
                let chunk = arm.body[start..pos].to_vec();
                if chunk.is_empty() {
                    cur_vals.extend(next_vals);
                } else {
                    arms.push(AstSwitchArm {
                        values: cur_vals,
                        body: chunk,
                        falls_through: true,
                    });
                    cur_vals = next_vals;
                }
                start = pos + 1;
            }
            arms.push(AstSwitchArm {
                values: cur_vals,
                body: arm.body[start..].to_vec(),
                falls_through: arm.falls_through,
            });
        } else {
            arms.push(arm);
        }
    }
}

enum SwitchCond<'a> {
    Eq(&'a str, AstType, u128),
    Ne(&'a str, AstType, u128),
    Range(&'a str, AstType),
}

fn classify_switch_cond(cond: &AstExpr) -> Option<SwitchCond<'_>> {
    match &cond.kind {
        AstExprKind::Var(n) => Some(SwitchCond::Ne(n, cond.ty.clone(), 0)),
        AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            arg,
        } => match &arg.kind {
            AstExprKind::Var(n) => Some(SwitchCond::Eq(n, arg.ty.clone(), 0)),
            _ => None,
        },
        AstExprKind::Binary { op, lhs, rhs } => {
            let (var_expr, val) = match (&lhs.kind, &rhs.kind) {
                (_, AstExprKind::IntLit(v)) => (lhs.as_ref(), *v),
                (AstExprKind::IntLit(v), _) => (rhs.as_ref(), *v),
                _ => return None,
            };
            let var_inner = match &var_expr.kind {
                AstExprKind::Cast { expr, .. } => expr.as_ref(),
                _ => var_expr,
            };
            let AstExprKind::Var(n) = &var_inner.kind else {
                return None;
            };
            match op {
                AstBinaryOp::Eq => Some(SwitchCond::Eq(n, var_inner.ty.clone(), val)),
                AstBinaryOp::Ne => Some(SwitchCond::Ne(n, var_inner.ty.clone(), val)),
                AstBinaryOp::Lt | AstBinaryOp::Le | AstBinaryOp::Gt | AstBinaryOp::Ge => {
                    Some(SwitchCond::Range(n, var_inner.ty.clone()))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn is_switch_cond_on(cond: &AstExpr, var_name: &str) -> bool {
    matches!(
        classify_switch_cond(cond),
        Some(SwitchCond::Eq(n, _, _) | SwitchCond::Ne(n, _, _) | SwitchCond::Range(n, _))
            if n == var_name
    )
}

fn stmts_have_unscoped_break_or_goto(stmts: &[AstStmt], allow_top_level_labels: bool) -> bool {
    let mut stack: Vec<(&AstStmt, bool)> = stmts.iter().map(|s| (s, true)).collect();
    while let Some((s, is_top)) = stack.pop() {
        match &s.kind {
            AstStmtKind::Break | AstStmtKind::Goto(_) => return true,
            AstStmtKind::Label(_) if !(allow_top_level_labels && is_top) => return true,
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                stack.extend(then_body.iter().map(|x| (x, false)));
                if let Some(eb) = else_body {
                    stack.extend(eb.iter().map(|x| (x, false)));
                }
            }
            AstStmtKind::Block(inner) => stack.extend(inner.iter().map(|x| (x, false))),
            _ => {}
        }
    }
    false
}

/// Extract a leading sequence of `if (v == c) { ...terminal... }` followed by one final
/// dispatch `if` on `v`, collapsing the whole group if it forms `>= 3` valid switch cases.
fn try_collapse_seq_and_if_to_switch(
    slice: &[AstStmt],
    first_cond: &AstExpr,
) -> Option<(usize, AstStmtKind)> {
    let (var_name, var_ty) = match classify_switch_cond(first_cond)? {
        SwitchCond::Eq(n, t, _) | SwitchCond::Ne(n, t, _) | SwitchCond::Range(n, t) => {
            (n.to_string(), t)
        }
    };
    if !var_ty.is_int_or_bool() || var_ty.bit_width() > 64 {
        return None;
    }

    // Try single-statement `if` first; if it fails, try collecting a chain of leading
    // `if (v == c) { goto L; }` / terminal guards ending in an `if` on `v`.
    let sw = try_collapse_slice_to_switch(&slice[..1], &var_name, &var_ty);
    if let Some(s) = sw {
        return Some((1, s));
    }
    let mut end = 0usize;
    while end + 1 < slice.len() {
        if let AstStmtKind::If {
            cond,
            then_body,
            else_body: None,
        } = &slice[end].kind
            && is_switch_cond_on(cond, &var_name)
            && then_body.last().is_some_and(AstStmt::terminates)
            && let AstStmtKind::If { cond: next_c, .. } = &slice[end + 1].kind
            && is_switch_cond_on(next_c, &var_name)
        {
            end += 1;
            continue;
        }
        break;
    }
    if end > 0
        && let Some(s) = try_collapse_slice_to_switch(&slice[..=end], &var_name, &var_ty)
    {
        return Some((end + 1, s));
    }
    None
}

enum CaseEntry {
    Body(Vec<AstStmt>),
    GotoLabel(String),
}

fn try_collapse_slice_to_switch(
    root_slice: &[AstStmt],
    var_name: &str,
    var_ty: &AstType,
) -> Option<AstStmtKind> {
    let mut cases: BTreeMap<u128, CaseEntry> = BTreeMap::new();
    let mut default_body: Option<Vec<AstStmt>> = None;
    let mut stack: Vec<&[AstStmt]> = vec![root_slice];
    let mut steps = 0usize;

    let mut accept_default = |body: &[AstStmt]| -> bool {
        if stmts_have_unscoped_break_or_goto(body, false) {
            return false;
        }
        match &default_body {
            None => {
                default_body = Some(body.to_vec());
                true
            }
            Some(prev) => crate::ast_struct_opt::stmts_struct_eq(prev, body, 0),
        }
    };

    let insert_case =
        |cases: &mut BTreeMap<u128, CaseEntry>, val: u128, body: &[AstStmt]| -> bool {
            if cases.contains_key(&val) {
                return false;
            }
            if body.len() == 1
                && let AstStmtKind::Goto(lbl) = &body[0].kind
            {
                cases.insert(val, CaseEntry::GotoLabel(lbl.clone()));
                return true;
            }
            if stmts_have_unscoped_break_or_goto(body, true) {
                return false;
            }
            cases.insert(val, CaseEntry::Body(body.to_vec()));
            true
        };

    while let Some(seq) = stack.pop() {
        steps += 1;
        if steps > 128 || seq.is_empty() {
            return None;
        }
        let AstStmtKind::If {
            cond,
            then_body,
            else_body,
        } = &seq[0].kind
        else {
            return None;
        };
        let rest = &seq[1..];
        let eb: &[AstStmt] = if !rest.is_empty() {
            if else_body.is_some() || !then_body.last().is_some_and(AstStmt::terminates) {
                return None;
            }
            rest
        } else {
            else_body.as_deref().unwrap_or(&[])
        };

        let is_dispatch_slice = |s: &[AstStmt]| -> bool {
            !s.is_empty()
                && matches!(&s[0].kind, AstStmtKind::If { cond: c, .. } if is_switch_cond_on(c, var_name))
                && (s.len() == 1
                    || matches!(&s[0].kind, AstStmtKind::If { then_body: tb, else_body: None, .. } if tb.last().is_some_and(AstStmt::terminates)))
        };

        match classify_switch_cond(cond)? {
            SwitchCond::Eq(n, _, val) if n == var_name => {
                if !insert_case(&mut cases, val, then_body) {
                    return None;
                }
                if is_dispatch_slice(eb) {
                    stack.push(eb);
                } else if !accept_default(eb) {
                    return None;
                }
            }
            SwitchCond::Ne(n, _, val) if n == var_name => {
                if !insert_case(&mut cases, val, eb) {
                    return None;
                }
                if is_dispatch_slice(then_body) {
                    stack.push(then_body);
                } else if !accept_default(then_body) {
                    return None;
                }
            }
            SwitchCond::Range(n, _) if n == var_name => {
                let mut pushed_any = false;
                for arm in [then_body.as_slice(), eb] {
                    if is_dispatch_slice(arm) {
                        stack.push(arm);
                        pushed_any = true;
                    } else if !accept_default(arm) {
                        return None;
                    }
                }
                if !pushed_any {
                    return None;
                }
            }
            _ => return None,
        }
    }

    if cases.len() < 3 {
        return None;
    }

    // Resolve single-hop fallthroughs: `case C: goto L;` where `L:` appears at top level of a
    // unique `Body` arm `P` (with no stray top-level labels left unresolved).
    let mut bodies: BTreeMap<u128, Vec<AstStmt>> = BTreeMap::new();
    let mut label_targets: BTreeMap<String, Vec<u128>> = BTreeMap::new();
    for (val, entry) in cases {
        match entry {
            CaseEntry::Body(b) => {
                bodies.insert(val, b);
            }
            CaseEntry::GotoLabel(lbl) => {
                label_targets.entry(lbl).or_default().push(val);
            }
        }
    }

    // Map each label to `(owner_case, stmt_index)`.
    let mut label_locs: BTreeMap<String, (u128, usize)> = BTreeMap::new();
    for (&val, body) in &bodies {
        for (i, s) in body.iter().enumerate() {
            if let AstStmtKind::Label(lbl) = &s.kind
                && label_locs.insert(lbl.clone(), (val, i)).is_some()
            {
                return None; // duplicate label
            }
        }
    }

    // Every `GotoLabel` must land inside a sibling `Body`, and every top-level label inside a
    // `Body` must be accounted for (reject otherwise so we don't move an externally targeted
    // label across a `switch` boundary).
    for lbl in label_targets.keys() {
        if !label_locs.contains_key(lbl) {
            return None;
        }
    }
    for lbl in label_locs.keys() {
        if !label_targets.contains_key(lbl) {
            return None;
        }
    }

    // Build ordered switch arms, splitting each owner arm that holds a single fallthrough label.
    let mut arms: Vec<AstSwitchArm> = Vec::new();
    let mut owner_splits: BTreeMap<u128, Vec<(usize, String)>> = BTreeMap::new();
    for (lbl, &(owner, pos)) in &label_locs {
        owner_splits
            .entry(owner)
            .or_default()
            .push((pos, lbl.clone()));
    }
    let mut emitted_labels: BTreeSet<String> = BTreeSet::new();

    for (val, body) in bodies {
        if let Some(mut splits) = owner_splits.remove(&val) {
            splits.sort_by_key(|(pos, _)| *pos);
            let mut cur_vals = vec![val];
            let mut start = 0usize;
            for (pos, lbl) in splits {
                emitted_labels.insert(lbl.clone());
                let chunk = body[start..pos].to_vec();
                let next_vals = label_targets.remove(&lbl)?;
                if chunk.is_empty() {
                    cur_vals.extend(next_vals);
                } else {
                    arms.push(AstSwitchArm {
                        values: cur_vals,
                        body: chunk,
                        falls_through: true,
                    });
                    cur_vals = next_vals;
                }
                start = pos + 1;
            }
            arms.push(AstSwitchArm {
                values: cur_vals,
                body: body[start..].to_vec(),
                falls_through: false,
            });
        } else {
            arms.push(AstSwitchArm {
                values: vec![val],
                body,
                falls_through: false,
            });
        }
    }

    if emitted_labels.len() != label_locs.len() || !label_targets.is_empty() {
        return None;
    }

    Some(AstStmtKind::Switch {
        selector: AstExpr::var(var_name.to_string(), var_ty.clone(), None),
        arms,
        default: default_body.filter(|d| !d.is_empty()),
    })
}

/// Group consecutive `falls_through` arms into atomic runs and sort runs ascending by their
/// leading `case` value so fallthrough chains (e.g. `case 2: ... case 3:`) stay intact. Any
/// trailing run whose last arm has `falls_through == true` stays pinned at the end regardless of
/// whether `default:` is present.
fn sort_switch_arm_runs(arms: &mut Vec<AstSwitchArm>) {
    if arms.len() <= 1 {
        return;
    }
    let mut runs: Vec<Vec<AstSwitchArm>> = Vec::new();
    let mut cur: Vec<AstSwitchArm> = Vec::new();
    for mut arm in core::mem::take(arms) {
        arm.values.sort_unstable();
        let ft = arm.falls_through;
        cur.push(arm);
        if !ft {
            runs.push(core::mem::take(&mut cur));
        }
    }
    let trailing_ft = (!cur.is_empty()).then_some(cur);
    runs.sort_by_key(|run| {
        run.first()
            .and_then(|a| a.values.first().copied())
            .unwrap_or(u128::MAX)
    });
    for run in runs {
        arms.extend(run);
    }
    if let Some(tail) = trailing_ft {
        arms.extend(tail);
    }
}

fn stmts_have_unscoped_break(stmts: &[AstStmt], depth: usize) -> bool {
    if depth > MAX_AST_DEPTH {
        return true;
    }
    stmts.iter().any(|s| match &s.kind {
        AstStmtKind::Break => true,
        AstStmtKind::If {
            then_body,
            else_body,
            ..
        } => {
            stmts_have_unscoped_break(then_body, depth + 1)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| stmts_have_unscoped_break(eb, depth + 1))
        }
        AstStmtKind::Block(b) => stmts_have_unscoped_break(b, depth + 1),
        _ => false,
    })
}

fn is_redundant_switch_range_guard(
    cond: &AstExpr,
    selector: &AstExpr,
    arms: &[AstSwitchArm],
) -> bool {
    let AstExprKind::Binary { op, lhs, rhs } = &cond.kind else {
        return false;
    };
    if lhs.as_ref() != selector || matches!(selector.ty, AstType::Int { signed: true, .. }) {
        return false;
    }
    let AstExprKind::IntLit(bound) = rhs.kind else {
        return false;
    };
    match op {
        crate::ast::AstBinaryOp::Lt => arms.iter().all(|a| a.values.iter().all(|&v| v < bound)),
        crate::ast::AstBinaryOp::Le => arms.iter().all(|a| a.values.iter().all(|&v| v <= bound)),
        _ => false,
    }
}
