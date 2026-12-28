// SPDX-License-Identifier: MIT OR Apache-2.0
//! Additional display-only expression, copy-temp, boolean-flag, and C11-only type-spelling passes
//! (plus `u128` high-64-bit-only lane collapse for 32-bit targets like ARM VFP/NEON).

use gndli_core::{FastMap, FastSet, ProgramView, new_fast_map, new_fast_set};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp,
    MAX_AST_DEPTH,
};
use crate::ast_struct_opt::expr_struct_eq;
use crate::display_ptr_opt::{ast_within_depth, count_non_lhs_reads, peel_non_narrow_casts};
use crate::display_refine::{
    for_each_child_expr, for_each_child_expr_mut, peel_casts, walk_stmt_exprs_mut, walk_stmts,
};
use crate::display_struct_stores::is_nonneg_int_mask_within;
use crate::display_type_opt::collect_consistent_env;

/// Maximum shift exponent folded in AST shift-and-add/sub multiply recovery.
const MAX_AST_MUL_SHIFT: u128 = 16;

/// Maximum number of reads when inlining a local `p = base + const` field-address alias.
const MAX_LOCAL_PTR_ALIAS_READS: usize = 3;

/// Inline single-def `p = base + const` aliases (e.g. `var_2 = &var_9->next; var_3 = *var_2;
/// *var_2 = var_1;`) when `p` has `1..=3` reads, all as direct dereferences in the immediately
/// following straight-line statements before `base` is reassigned or any label/branch/call.
pub(crate) fn inline_local_field_ptr_aliases(func: &mut AstFunc, ptr_bits: u16) {
    if !ast_within_depth(&func.body) {
        return;
    }
    let stats = crate::display_slots::collect_var_stats(func);
    let mut reads = new_fast_map();
    count_non_lhs_reads(&func.body, &mut reads, 0);
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    fn rec(
        stmts: &mut Vec<AstStmt>,
        stats: &FastMap<String, crate::display_slots::VarStats>,
        reads: &FastMap<String, usize>,
        addr_taken: &FastSet<String>,
        ptr_bits: u16,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        for s in stmts.iter_mut() {
            match &mut s.kind {
                AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    rec(then_body, stats, reads, addr_taken, ptr_bits, d + 1);
                    if let Some(eb) = else_body {
                        rec(eb, stats, reads, addr_taken, ptr_bits, d + 1);
                    }
                }
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::For { body, .. }
                | AstStmtKind::Block(body) => {
                    rec(body, stats, reads, addr_taken, ptr_bits, d + 1);
                }
                AstStmtKind::Switch { arms, default, .. } => {
                    for a in arms {
                        rec(&mut a.body, stats, reads, addr_taken, ptr_bits, d + 1);
                    }
                    if let Some(df) = default {
                        rec(df, stats, reads, addr_taken, ptr_bits, d + 1);
                    }
                }
                _ => {}
            }
        }
        let mut i = 0usize;
        while i + 1 < stmts.len() {
            let Some(FieldPtrAlias {
                name: pname,
                ty: pty,
                rhs,
                base: base_name,
            }) = match_field_ptr_alias(&stmts[i], stats, reads, addr_taken, ptr_bits)
            else {
                i += 1;
                continue;
            };
            let need = reads.get(&pname).copied().unwrap_or(0);
            let mut found = 0usize;
            let mut end_j = i;
            for (j, st) in stmts.iter().enumerate().skip(i + 1).take(6) {
                if !matches!(
                    st.kind,
                    AstStmtKind::Assign { .. } | AstStmtKind::VarDecl { .. }
                ) {
                    break;
                }
                if matches!(&st.kind, AstStmtKind::VarDecl { var, .. } if var.name == base_name) {
                    break;
                }
                let mut local_r = new_fast_map();
                count_non_lhs_reads(core::slice::from_ref(st), &mut local_r, 0);
                let cnt = local_r.get(&pname).copied().unwrap_or(0);
                if cnt > 0 {
                    if !all_uses_are_deref(st, &pname, ptr_bits) {
                        found = 0;
                        break;
                    }
                    found += cnt;
                    end_j = j;
                }
                let writes_base = match &st.kind {
                    AstStmtKind::Assign { lhs, .. } => {
                        matches!(&lhs.kind, AstExprKind::Var(n) if n == &base_name)
                    }
                    AstStmtKind::VarDecl { var, .. } => var.name == base_name,
                    _ => false,
                };
                if found == need || writes_base {
                    break;
                }
            }
            if found == need && need > 0 {
                let repl = if rhs.ty == pty {
                    rhs
                } else {
                    let orig = rhs.origin_addr;
                    AstExpr::new(
                        AstExprKind::Cast {
                            target: pty.clone(),
                            expr: Box::new(rhs),
                        },
                        pty,
                        orig,
                    )
                };
                for st in &mut stmts[i + 1..=end_j] {
                    subst_var_in_stmt(st, &pname, &repl);
                }
                stmts.remove(i);
                continue;
            }
            i += 1;
        }
    }
    rec(&mut func.body, &stats, &reads, &addr_taken, ptr_bits, 0);
}

struct FieldPtrAlias {
    name: String,
    ty: AstType,
    rhs: AstExpr,
    base: String,
}

fn match_field_ptr_alias(
    s: &AstStmt,
    stats: &FastMap<String, crate::display_slots::VarStats>,
    reads: &FastMap<String, usize>,
    addr_taken: &FastSet<String>,
    ptr_bits: u16,
) -> Option<FieldPtrAlias> {
    let AstStmtKind::VarDecl { var, init: Some(e) } = &s.kind else {
        return None;
    };
    if !var.ty.is_ptr()
        || addr_taken.contains(&var.name)
        || stats
            .get(&var.name)
            .is_none_or(|st| st.is_param || st.defs != 1)
    {
        return None;
    }
    let rc = reads.get(&var.name).copied().unwrap_or(0);
    if !(1..=MAX_LOCAL_PTR_ALIAS_READS).contains(&rc) {
        return None;
    }
    let p = peel_non_narrow_casts(e, ptr_bits, ptr_bits);
    let AstExprKind::Binary {
        op: AstBinaryOp::Add,
        lhs,
        rhs,
    } = &p.kind
    else {
        return None;
    };
    let AstExprKind::Var(bn) = &peel_non_narrow_casts(lhs, ptr_bits, ptr_bits).kind else {
        return None;
    };
    if bn == "stack_frame" || bn == &var.name || addr_taken.contains(bn) {
        return None;
    }
    if !matches!(rhs.kind, AstExprKind::IntLit(k) if k > 0 && k <= 4096) {
        return None;
    }
    Some(FieldPtrAlias {
        name: var.name.clone(),
        ty: var.ty.clone(),
        rhs: e.clone(),
        base: bn.clone(),
    })
}

fn all_uses_are_deref(s: &AstStmt, name: &str, ptr_bits: u16) -> bool {
    fn check(e: &AstExpr, name: &str, ptr_bits: u16, d: usize) -> bool {
        if d > MAX_AST_DEPTH {
            return false;
        }
        if let AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg,
        } = &e.kind
            && matches!(&peel_non_narrow_casts(arg, ptr_bits, ptr_bits).kind, AstExprKind::Var(n) if n == name)
        {
            return true;
        }
        if matches!(&e.kind, AstExprKind::Var(n) if n == name) {
            return false;
        }
        let mut ok = true;
        for_each_child_expr(e, &mut |c| {
            if ok && !check(c, name, ptr_bits, d + 1) {
                ok = false;
            }
        });
        ok
    }
    match &s.kind {
        AstStmtKind::Assign { lhs, rhs } => {
            check(lhs, name, ptr_bits, 0) && check(rhs, name, ptr_bits, 0)
        }
        AstStmtKind::VarDecl { init: Some(e), .. } => check(e, name, ptr_bits, 0),
        _ => false,
    }
}

fn subst_var_in_stmt(s: &mut AstStmt, name: &str, repl: &AstExpr) {
    fn rw(e: &mut AstExpr, name: &str, repl: &AstExpr, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        if matches!(&e.kind, AstExprKind::Var(n) if n == name) {
            *e = repl.clone();
            return;
        }
        for_each_child_expr_mut(e, &mut |c| rw(c, name, repl, d + 1));
    }
    walk_stmt_exprs_mut(core::slice::from_mut(s), 0, &mut |e, is_lhs| {
        if !(is_lhs && matches!(e.kind, AstExprKind::Var(_))) {
            rw(e, name, repl, 0);
        }
    });
}

/// Run extra post-struct display expression, copy-temp, and boolean-flag cleanups.
pub(crate) fn run_extra_display_cleanups(func: &mut AstFunc, view: &ProgramView) {
    if !ast_within_depth(&func.body) {
        return;
    }
    let ptr_bits = view
        .default_space()
        .map_or(64u16, |s| u16::from(s.addr_bytes.clamp(4, 8)) * 8);
    retype_malloc_struct_ptrs(func, view, ptr_bits);
    inline_single_use_const_locals(func);
    collapse_update_copy_temps(func);
    collapse_bool_flag_ifs(func);
    simplify_w10_exprs(func);
    strip_redundant_self_call_arg_casts(func);
    crate::strip_goto_const::unfuse_and_invert_display_cf(func);
}

/// Retype `void *p = malloc(...)` (or `calloc`/`realloc`) to `S *` when every use of `p` is
/// `((S *)p)->field`, `free(p)`, or a null/truthiness test (for a single struct type `S`).
fn retype_malloc_struct_ptrs(func: &mut AstFunc, view: &ProgramView, ptr_bits: u16) {
    let store = view.types();
    let cenv = collect_consistent_env(func);
    let stats = crate::display_slots::collect_var_stats(func);
    let mut cands: FastMap<String, Option<AstType>> = new_fast_map();
    walk_stmts(&func.body, 0, &mut |s| {
        if let AstStmtKind::VarDecl { var, init: Some(e) } = &s.kind
            && var.ty.is_void_ptr()
            && matches!(
                var.ty,
                AstType::Ptr {
                    is_const: false,
                    ..
                }
            )
            && cenv.get(&var.name) == Some(&var.ty)
            && stats
                .get(&var.name)
                .is_some_and(|st| !st.is_param && !st.addr_taken && st.defs == 1)
            && let AstExprKind::Call { callee, .. } = &peel_casts(e).kind
            && matches!(&callee.kind, AstExprKind::Global { name, .. } if matches!(name.as_str(), "malloc" | "calloc" | "realloc"))
        {
            cands.insert(var.name.clone(), None);
        }
    });
    if cands.is_empty() {
        return;
    }
    let mut bad = new_fast_set();
    fn scan(
        e: &AstExpr,
        cands: &mut FastMap<String, Option<AstType>>,
        bad: &mut FastSet<String>,
        store: &gndli_core::TypeStore,
        in_bool: bool,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            bad.extend(cands.keys().cloned());
            return;
        }
        match &e.kind {
            AstExprKind::Cast { target, expr: inn }
                if matches!(
                    target,
                    AstType::Ptr {
                        is_const: false,
                        ..
                    }
                ) && crate::struct_promote::struct_ptr_info(target, store).is_some() =>
            {
                if let AstExprKind::Var(n) = &inn.kind
                    && let Some(slot) = cands.get_mut(n)
                {
                    match slot {
                        None => *slot = Some(target.clone()),
                        Some(prev) if prev != target => {
                            bad.insert(n.clone());
                        }
                        Some(_) => {}
                    }
                    return;
                }
            }
            AstExprKind::Call { callee, args, .. }
                if matches!(&callee.kind, AstExprKind::Global { name, .. } if name == "free")
                    && args.len() == 1
                    && matches!(&peel_casts(&args[0]).kind, AstExprKind::Var(n) if cands.contains_key(n)) =>
            {
                return;
            }
            AstExprKind::Unary {
                op: AstUnaryOp::LogNot,
                arg,
            } => {
                scan(arg, cands, bad, store, true, d + 1);
                return;
            }
            AstExprKind::Var(n) if cands.contains_key(n) => {
                if !in_bool {
                    bad.insert(n.clone());
                }
                return;
            }
            _ => {}
        }
        for_each_child_expr(e, &mut |c| scan(c, cands, bad, store, false, d + 1));
    }
    walk_stmts(&func.body, 0, &mut |s| match &s.kind {
        AstStmtKind::If { cond, .. }
        | AstStmtKind::While { cond, .. }
        | AstStmtKind::DoWhile { cond, .. } => scan(cond, &mut cands, &mut bad, store, true, 0),
        AstStmtKind::For { cond: Some(c), .. } => scan(c, &mut cands, &mut bad, store, true, 0),
        AstStmtKind::Switch { selector, .. } => {
            scan(selector, &mut cands, &mut bad, store, false, 0);
        }
        AstStmtKind::Assign { lhs, rhs } => {
            scan(lhs, &mut cands, &mut bad, store, false, 0);
            scan(rhs, &mut cands, &mut bad, store, false, 0);
        }
        AstStmtKind::VarDecl { init: Some(e), .. }
        | AstStmtKind::Expr(e)
        | AstStmtKind::Return(Some(e)) => scan(e, &mut cands, &mut bad, store, false, 0),
        _ => {}
    });
    let chosen: FastMap<String, AstType> = cands
        .into_iter()
        .filter_map(|(n, ty)| (!bad.contains(&n)).then_some(ty?).map(|t| (n, t)))
        .collect();
    if chosen.is_empty() {
        return;
    }
    crate::display_ptr_opt::retype_vars_lossless(func, &chosen, ptr_bits, ptr_bits);
    fn strip(e: &mut AstExpr, chosen: &FastMap<String, AstType>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        for_each_child_expr_mut(e, &mut |c| strip(c, chosen, d + 1));
        if let AstExprKind::Cast { target, expr: inn } = &e.kind
            && let AstExprKind::Var(n) = &inn.kind
            && chosen.get(n) == Some(target)
        {
            *e = inn.as_ref().clone();
        }
    }
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, _| strip(e, &chosen, 0));
}

/// Inline single-def, single-use integer-literal locals (e.g. `uint32_t var_8 = 0xedb88320U;`).
fn inline_single_use_const_locals(func: &mut AstFunc) {
    let cenv = collect_consistent_env(func);
    let decl_counts = crate::strip_goto_const::collect_decl_counts(func);
    let stats = crate::display_slots::collect_var_stats(func);
    let mut reads = new_fast_map();
    count_non_lhs_reads(&func.body, &mut reads, 0);
    let mut consts: FastMap<String, AstExpr> = new_fast_map();
    walk_stmts(&func.body, 0, &mut |s| {
        if let AstStmtKind::VarDecl { var, init: Some(e) } = &s.kind
            && decl_counts.get(&var.name).copied() == Some(1)
            && cenv.get(&var.name) == Some(&var.ty)
            && stats
                .get(&var.name)
                .is_some_and(|st| !st.is_param && !st.addr_taken && st.defs == 1)
            && reads.get(&var.name).copied().unwrap_or(0) == 1
            && let AstExprKind::IntLit(v) = e.kind
        {
            let lit = match var.ty {
                AstType::Bool => {
                    AstExpr::new(AstExprKind::BoolLit(v != 0), AstType::Bool, e.origin_addr)
                }
                AstType::Int {
                    bits: b @ (32 | 64),
                    signed,
                } => {
                    let raw = match e.ty {
                        AstType::Int {
                            bits: eb,
                            signed: true,
                        } if (1..=128).contains(&eb) => {
                            gndli_ir::sext_u128(v & gndli_ir::bit_mask(eb), eb) as u128
                        }
                        _ => v,
                    };
                    let masked = raw & gndli_ir::bit_mask(b);
                    // `print_c_fmt` omits `LL` on `i32`-fitting `sint(64)` literals, which would
                    // change C11 promotion/shift-width/variadic ABI if inlined.
                    if b == 64
                        && signed
                        && (i128::from(i32::MIN)..=i128::from(i32::MAX))
                            .contains(&gndli_ir::sext_u128(masked, 64))
                    {
                        return;
                    }
                    AstExpr::int_lit(masked, b, signed, e.origin_addr)
                }
                _ => return,
            };
            consts.insert(var.name.clone(), lit);
        }
    });
    if consts.is_empty() {
        return;
    }
    // Keep 32-bit locals out of 64-bit `Add`/`Sub`/`Mul` operands where `print_c`'s
    // `widen_64_lhs` skips widening when either operand becomes an `IntLit`.
    let mut skip = new_fast_set();
    fn find_widen64_uses(
        e: &AstExpr,
        consts: &FastMap<String, AstExpr>,
        skip: &mut FastSet<String>,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            skip.extend(consts.keys().cloned());
            return;
        }
        if let AstExprKind::Binary {
            op: AstBinaryOp::Add | AstBinaryOp::Sub | AstBinaryOp::Mul,
            lhs,
            rhs,
        } = &e.kind
            && e.ty.bit_width() == 64
        {
            for side in [lhs.as_ref(), rhs.as_ref()] {
                if let AstExprKind::Var(n) = &side.kind
                    && consts.get(n).is_some_and(|l| l.ty.bit_width() == 32)
                {
                    skip.insert(n.clone());
                }
            }
        }
        for_each_child_expr(e, &mut |c| find_widen64_uses(c, consts, skip, d + 1));
    }
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, _| {
        find_widen64_uses(e, &consts, &mut skip, 0);
    });
    consts.retain(|n, _| !skip.contains(n));
    if consts.is_empty() {
        return;
    }
    fn rw(e: &mut AstExpr, consts: &FastMap<String, AstExpr>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        if let AstExprKind::Var(n) = &e.kind
            && let Some(lit) = consts.get(n)
        {
            let mut c = lit.clone();
            c.origin_addr = e.origin_addr;
            *e = c;
            return;
        }
        for_each_child_expr_mut(e, &mut |c| rw(c, consts, d + 1));
    }
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, is_lhs| {
        if !(is_lhs && matches!(e.kind, AstExprKind::Var(_))) {
            rw(e, &consts, 0);
        }
    });
    crate::display_bias_opt::remove_vardecls(&mut func.body, &consts.keys().cloned().collect(), 0);
}

/// Collapse `t = expr; x = t;` -> `x = expr;` (substituting `t` -> `x`) when `t` is single-def,
/// non-addr-taken, same declared type as `x`, and ALL reads of `t` occur in the same straight-line
/// tail (plus an enclosing `DoWhile.cond`) before `x` is reassigned or any label is hit.
fn collapse_update_copy_temps(func: &mut AstFunc) {
    let mut cenv = collect_consistent_env(func);
    let decl_counts = crate::strip_goto_const::collect_decl_counts(func);
    cenv.retain(|n, _| decl_counts.get(n).copied() == Some(1));
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    for _ in 0..12 {
        let stats = crate::display_slots::collect_var_stats(func);
        let mut reads = new_fast_map();
        count_non_lhs_reads(&func.body, &mut reads, 0);
        if !collapse_copy_in_stmts(&mut func.body, None, &cenv, &addr_taken, &stats, &reads, 0) {
            break;
        }
    }
}

fn collapse_copy_in_stmts(
    stmts: &mut Vec<AstStmt>,
    mut dowhile_cond: Option<&mut AstExpr>,
    cenv: &FastMap<String, AstType>,
    addr_taken: &FastSet<String>,
    stats: &FastMap<String, crate::display_slots::VarStats>,
    reads: &FastMap<String, usize>,
    d: usize,
) -> bool {
    if d > MAX_AST_DEPTH {
        return false;
    }
    for s in stmts.iter_mut() {
        let hit = match &mut s.kind {
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                collapse_copy_in_stmts(then_body, None, cenv, addr_taken, stats, reads, d + 1)
                    || else_body.as_mut().is_some_and(|eb| {
                        collapse_copy_in_stmts(eb, None, cenv, addr_taken, stats, reads, d + 1)
                    })
            }
            AstStmtKind::DoWhile { body, cond } => {
                collapse_copy_in_stmts(body, Some(cond), cenv, addr_taken, stats, reads, d + 1)
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => {
                collapse_copy_in_stmts(body, None, cenv, addr_taken, stats, reads, d + 1)
            }
            _ => false,
        };
        if hit {
            return true;
        }
    }
    for i in 0..stmts.len().saturating_sub(1) {
        let (tname, expr) = match &stmts[i].kind {
            AstStmtKind::VarDecl { var, init: Some(e) } => (var.name.clone(), e.clone()),
            AstStmtKind::Assign { lhs, rhs } => match &lhs.kind {
                AstExprKind::Var(n) => (n.clone(), rhs.clone()),
                _ => continue,
            },
            _ => continue,
        };
        let AstStmtKind::Assign { lhs: xl, rhs: xr } = &stmts[i + 1].kind else {
            continue;
        };
        let AstExprKind::Var(xname) = &xl.kind else {
            continue;
        };
        if !matches!(&xr.kind, AstExprKind::Var(rn) if rn == &tname) || xname == &tname {
            continue;
        }
        let (Some(tty), Some(xty)) = (cenv.get(&tname), cenv.get(xname)) else {
            continue;
        };
        if tty != xty
            || addr_taken.contains(&tname)
            || addr_taken.contains(xname)
            || stats
                .get(&tname)
                .is_none_or(|st| st.is_param || st.defs != 1)
        {
            continue;
        }
        let total_t = reads.get(&tname).copied().unwrap_or(0);
        // Count reads of `t` in `stmts[i+2..]` while `x` is unmodified (stopping at labels/branches).
        let mut seen_t = 1usize; // the `x = t` copy itself
        let mut reached_end = true;
        let mut span_end = i + 1;
        for (j, st) in stmts.iter().enumerate().skip(i + 2) {
            if !matches!(
                st.kind,
                AstStmtKind::Assign { .. }
                    | AstStmtKind::VarDecl { .. }
                    | AstStmtKind::Expr(_)
                    | AstStmtKind::Return(_)
            ) {
                reached_end = false;
                break;
            }
            if matches!(&st.kind, AstStmtKind::VarDecl { var, .. } if &var.name == xname) {
                reached_end = false;
                break;
            }
            let mut lr = new_fast_map();
            count_non_lhs_reads(core::slice::from_ref(st), &mut lr, 0);
            seen_t += lr.get(&tname).copied().unwrap_or(0);
            span_end = j;
            if matches!(st.kind, AstStmtKind::Return(_)) {
                reached_end = false;
                break;
            }
            let writes_x = matches!(
                &st.kind,
                AstStmtKind::Assign { lhs, .. }
                    if matches!(&lhs.kind, AstExprKind::Var(n) if n == xname)
            );
            if writes_x {
                reached_end = false;
                break;
            }
        }
        let mut in_cond = 0usize;
        if reached_end
            && !matches!(stmts[i].kind, AstStmtKind::VarDecl { .. })
            && !stmts[..i]
                .iter()
                .any(|s| matches!(&s.kind, AstStmtKind::VarDecl { var, .. } if &var.name == xname))
            && !crate::strip_goto_const::has_unscoped_continue(&stmts[..i], 0)
            && let Some(ref c) = dowhile_cond
        {
            in_cond = count_var_in_expr(c, &tname, 0);
        }
        if seen_t + in_cond != total_t {
            continue;
        }
        let x_expr = AstExpr::var(xname.clone(), xty.clone(), stmts[i].origin_addr);
        for st in &mut stmts[i + 2..=span_end] {
            subst_var_in_stmt(st, &tname, &x_expr);
        }
        if in_cond > 0
            && let Some(ref mut c) = dowhile_cond
        {
            let mut dummy = AstStmt::new(AstStmtKind::Expr((*c).clone()), c.origin_addr);
            subst_var_in_stmt(&mut dummy, &tname, &x_expr);
            if let AstStmtKind::Expr(ne) = dummy.kind {
                **c = ne;
            }
        }
        let orig = stmts[i].origin_addr;
        stmts[i + 1] = AstStmt::new(
            AstStmtKind::Assign {
                lhs: x_expr,
                rhs: expr,
            },
            orig,
        );
        stmts.remove(i);
        return true;
    }
    false
}

fn count_var_in_expr(e: &AstExpr, name: &str, d: usize) -> usize {
    if d > MAX_AST_DEPTH {
        return 0;
    }
    let mut n = usize::from(matches!(&e.kind, AstExprKind::Var(v) if v == name));
    for_each_child_expr(e, &mut |c| n += count_var_in_expr(c, name, d + 1));
    n
}

/// Collapse `bool b = false; if (c1) { b = c2; } if ([!]b) ...` -> `if ([!](c1 && c2)) ...`
/// (and `bool b = true; if (c1) { b = c2; } if ([!]b) ...` -> `if ([!](!c1 || c2)) ...`) when `b`
/// is only used in that immediately following `if` and `c1`, `c2` are pure.
fn collapse_bool_flag_ifs(func: &mut AstFunc) {
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let mut reads = new_fast_map();
    count_non_lhs_reads(&func.body, &mut reads, 0);
    fn rec(
        stmts: &mut Vec<AstStmt>,
        addr_taken: &FastSet<String>,
        reads: &FastMap<String, usize>,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        for s in stmts.iter_mut() {
            match &mut s.kind {
                AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    rec(then_body, addr_taken, reads, d + 1);
                    if let Some(eb) = else_body {
                        rec(eb, addr_taken, reads, d + 1);
                    }
                }
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::For { body, .. }
                | AstStmtKind::Block(body) => rec(body, addr_taken, reads, d + 1),
                _ => {}
            }
        }
        let mut i = 0usize;
        while i + 2 < stmts.len() {
            let init_info = match &stmts[i].kind {
                AstStmtKind::VarDecl { var, init: Some(e) } if var.ty == AstType::Bool => {
                    if let AstExprKind::BoolLit(b) = e.kind {
                        Some((var.name.clone(), b))
                    } else {
                        None
                    }
                }
                AstStmtKind::Assign { lhs, rhs } if lhs.ty == AstType::Bool => {
                    if let (AstExprKind::Var(n), AstExprKind::BoolLit(b)) = (&lhs.kind, &rhs.kind) {
                        Some((n.clone(), *b))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            let Some((bname, init_val)) = init_info else {
                i += 1;
                continue;
            };
            if addr_taken.contains(&bname) || reads.get(&bname).copied().unwrap_or(0) != 1 {
                i += 1;
                continue;
            }
            let AstStmtKind::If {
                cond: c1,
                then_body,
                else_body: None,
            } = &stmts[i + 1].kind
            else {
                i += 1;
                continue;
            };
            if then_body.len() != 1 || !c1.is_pure() {
                i += 1;
                continue;
            }
            let AstStmtKind::Assign { lhs: bl, rhs: c2 } = &then_body[0].kind else {
                i += 1;
                continue;
            };
            if !matches!(&bl.kind, AstExprKind::Var(n) if n == &bname)
                || !c2.is_pure()
                || c2.ty != AstType::Bool
            {
                i += 1;
                continue;
            }
            let negated = match &stmts[i + 2].kind {
                AstStmtKind::If { cond, .. } => match &cond.kind {
                    AstExprKind::Var(n) if n == &bname => Some(false),
                    AstExprKind::Unary {
                        op: AstUnaryOp::LogNot,
                        arg,
                    } if matches!(&arg.kind, AstExprKind::Var(n) if n == &bname) => Some(true),
                    _ => None,
                },
                _ => None,
            };
            let Some(neg) = negated else {
                i += 1;
                continue;
            };
            let orig = stmts[i + 2].origin_addr;
            let combined = match (init_val, neg) {
                (false, false) => AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::LogAnd,
                        lhs: Box::new(c1.clone()),
                        rhs: Box::new(c2.clone()),
                    },
                    AstType::Bool,
                    orig,
                ),
                (false, true) => AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::LogOr,
                        lhs: Box::new(crate::strip_goto_const::safe_negate_cond(c1.clone())),
                        rhs: Box::new(crate::strip_goto_const::safe_negate_cond(c2.clone())),
                    },
                    AstType::Bool,
                    orig,
                ),
                (true, false) => AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::LogOr,
                        lhs: Box::new(crate::strip_goto_const::safe_negate_cond(c1.clone())),
                        rhs: Box::new(c2.clone()),
                    },
                    AstType::Bool,
                    orig,
                ),
                (true, true) => AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::LogAnd,
                        lhs: Box::new(c1.clone()),
                        rhs: Box::new(crate::strip_goto_const::safe_negate_cond(c2.clone())),
                    },
                    AstType::Bool,
                    orig,
                ),
            };
            if let AstStmtKind::If { cond, .. } = &mut stmts[i + 2].kind {
                *cond = combined;
            }
            stmts.drain(i..i + 2);
        }
    }
    rec(&mut func.body, &addr_taken, &reads, 0);
}

/// Sound AST-level expression simplifications using conflict-aware `collect_consistent_env`:
/// - `(uint32_t)i32_x ==/!= C` -> `i32_x ==/!= C` when `0 <= C <= i32::MAX`.
/// - `(uint32_t)((uint64_t)u32_x >> k & m)` -> `(u32_x >> k) & m` (`k < 32`).
/// - `(uint32_t)((uint64_t)u32_a +/-/* u32_b)` -> `u32_a +/-/* u32_b`.
/// - Unsigned `(x << k) + x` -> `x * ((1 << k) + 1)`, `(x << k) - x` -> `x * ((1 << k) - 1)`,
///   and `((x << k) & (m << k)) + (x & m)` -> `(x & m) * ((1 << k) + 1)`.
fn simplify_w10_exprs(func: &mut AstFunc) {
    let cenv = collect_consistent_env(func);
    fn is_verified_ty(e: &AstExpr, want: &AstType, cenv: &FastMap<String, AstType>) -> bool {
        &e.ty == want
            && match &e.kind {
                AstExprKind::Var(n) => cenv.get(n) == Some(want),
                _ => true,
            }
    }
    fn peel_u64_of_u32<'a>(e: &'a AstExpr, cenv: &FastMap<String, AstType>) -> Option<&'a AstExpr> {
        let u32_t = AstType::uint(32);
        if is_verified_ty(e, &u32_t, cenv) {
            return Some(e);
        }
        if let AstExprKind::Cast { target, expr: inn } = &e.kind
            && *target == AstType::uint(64)
            && is_verified_ty(inn, &u32_t, cenv)
        {
            return Some(inn);
        }
        None
    }
    fn rw(e: &mut AstExpr, cenv: &FastMap<String, AstType>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        for_each_child_expr_mut(e, &mut |c| rw(c, cenv, d + 1));
        let orig = e.origin_addr;
        // 1. `(uint32_t)i32_x ==/!= nonneg_const` -> `i32_x ==/!= nonneg_const`.
        if let AstExprKind::Binary {
            op: AstBinaryOp::Eq | AstBinaryOp::Ne,
            lhs,
            rhs,
        } = &mut e.kind
            && let AstExprKind::Cast { target, expr: inn } = &lhs.kind
            && *target == AstType::uint(32)
            && is_verified_ty(inn, &AstType::sint(32), cenv)
            && is_nonneg_int_mask_within(rhs, 31)
        {
            **lhs = inn.as_ref().clone();
            rhs.ty = AstType::sint(32);
        }
        // 2. `(uint32_t)((uint64_t)u32_a <op> u32_b)` -> `u32_a <op> u32_b` and
        //    `(uint32_t)(((uint64_t)u32_x >> k) & m)` -> `(u32_x >> k) & m`.
        if let AstExprKind::Cast { target, expr: inn } = &e.kind
            && *target == AstType::uint(32)
            && let AstExprKind::Binary { op, lhs, rhs } = &inn.kind
        {
            if matches!(op, AstBinaryOp::Add | AstBinaryOp::Sub | AstBinaryOp::Mul)
                && let Some(la) = peel_u64_of_u32(lhs, cenv)
            {
                let rb_opt = peel_u64_of_u32(rhs, cenv).cloned().or_else(|| {
                    if let AstExprKind::IntLit(v) = rhs.kind
                        && is_nonneg_int_mask_within(rhs, 32)
                    {
                        Some(AstExpr::int_lit(v, 32, false, orig))
                    } else {
                        None
                    }
                });
                if let Some(rb) = rb_opt {
                    *e = AstExpr::new(
                        AstExprKind::Binary {
                            op: *op,
                            lhs: Box::new(la.clone()),
                            rhs: Box::new(rb),
                        },
                        AstType::uint(32),
                        orig,
                    );
                    return;
                }
            }
            if *op == AstBinaryOp::BitAnd
                && let AstExprKind::IntLit(m) = rhs.kind
                && is_nonneg_int_mask_within(rhs, 32)
                && let AstExprKind::Binary {
                    op: AstBinaryOp::Shr,
                    lhs: sl,
                    rhs: sr,
                } = &lhs.kind
                && let AstExprKind::IntLit(k) = sr.kind
                && is_nonneg_int_mask_within(sr, 5)
                && let Some(x) = peel_u64_of_u32(sl, cenv)
            {
                let shr = AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::Shr,
                        lhs: Box::new(x.clone()),
                        rhs: Box::new(AstExpr::int_lit(k, 32, false, orig)),
                    },
                    AstType::uint(32),
                    orig,
                );
                *e = AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::BitAnd,
                        lhs: Box::new(shr),
                        rhs: Box::new(AstExpr::int_lit(m, 32, false, orig)),
                    },
                    AstType::uint(32),
                    orig,
                );
                return;
            }
        }
        // 3. Unsigned `(x << k) +/- x` and `((x << k) & (m << k)) + (x & m)`.
        if let AstType::Int {
            bits: b @ (32 | 64),
            signed: false,
        } = e.ty
            && let AstExprKind::Binary {
                op: op @ (AstBinaryOp::Add | AstBinaryOp::Sub),
                lhs,
                rhs,
            } = &e.kind
        {
            fn strip_same_w_sign(x: &AstExpr, b: u16) -> &AstExpr {
                if let AstExprKind::Cast { target, expr: inn } = &x.kind
                    && matches!(target, AstType::Int { bits, .. } if *bits == b)
                    && matches!(inn.ty, AstType::Int { bits, .. } if bits == b)
                {
                    inn.as_ref()
                } else {
                    x
                }
            }
            let shl_of = |a: &AstExpr, base: &AstExpr| -> Option<u128> {
                let au = strip_same_w_sign(a, b);
                let bu = strip_same_w_sign(base, b);
                if let AstExprKind::Binary {
                    op: AstBinaryOp::Shl,
                    lhs: sl,
                    rhs: sr,
                } = &au.kind
                    && let AstExprKind::IntLit(k) = sr.kind
                    && (1..=MAX_AST_MUL_SHIFT).contains(&k)
                    && k < u128::from(b)
                    && base.is_pure()
                    && !crate::display_idioms::expr_reads_mem(base, 0)
                    && is_verified_ty(sl, &AstType::uint(b), cenv)
                    && (expr_struct_eq(sl, base, 0)
                        || expr_struct_eq(strip_same_w_sign(sl, b), bu, 0))
                {
                    Some(1u128 << (k as u32))
                } else {
                    None
                }
            };
            let as_u_base = |x: &AstExpr| -> AstExpr {
                if is_verified_ty(x, &AstType::uint(b), cenv) {
                    x.clone()
                } else {
                    AstExpr::new(
                        AstExprKind::Cast {
                            target: AstType::uint(b),
                            expr: Box::new(x.clone()),
                        },
                        AstType::uint(b),
                        orig,
                    )
                }
            };
            let hit = if *op == AstBinaryOp::Add {
                shl_of(lhs, rhs)
                    .map(|s| (as_u_base(rhs), s + 1))
                    .or_else(|| shl_of(rhs, lhs).map(|s| (as_u_base(lhs), s + 1)))
            } else {
                shl_of(lhs, rhs)
                    .filter(|&s| s >= 3)
                    .map(|s| (as_u_base(rhs), s - 1))
            };
            if let Some((base, coeff)) = hit
                && !coeff.is_power_of_two()
            {
                *e = AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::Mul,
                        lhs: Box::new(base),
                        rhs: Box::new(AstExpr::int_lit(coeff, b, false, orig)),
                    },
                    AstType::uint(b),
                    orig,
                );
                return;
            }
            // `((x << k) & (m << k)) + (x & m)` -> `(x & m) * ((1 << k) + 1)`.
            if *op == AstBinaryOp::Add
                && let (
                    AstExprKind::Binary {
                        op: AstBinaryOp::BitAnd,
                        lhs: ll,
                        rhs: lr,
                    },
                    AstExprKind::Binary {
                        op: AstBinaryOp::BitAnd,
                        lhs: rl,
                        rhs: rr,
                    },
                ) = (&lhs.kind, &rhs.kind)
                && let (AstExprKind::IntLit(ml), AstExprKind::IntLit(mr)) = (&lr.kind, &rr.kind)
                && is_nonneg_int_mask_within(lr, b)
                && is_nonneg_int_mask_within(rr, b)
                && let AstExprKind::Binary {
                    op: AstBinaryOp::Shl,
                    lhs: sx,
                    rhs: sk,
                } = &ll.kind
                && let AstExprKind::IntLit(k) = sk.kind
                && (1..=MAX_AST_MUL_SHIFT).contains(&k)
                && mr.checked_shl(k as u32) == Some(*ml)
                && *ml <= gndli_ir::bit_mask(b)
                && rl.is_pure()
                && !crate::display_idioms::expr_reads_mem(rl, 0)
                && is_verified_ty(rl, &AstType::uint(b), cenv)
                && expr_struct_eq(sx, rl, 0)
            {
                let coeff = (1u128 << (k as u32)) + 1;
                *e = AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::Mul,
                        lhs: rhs.clone(),
                        rhs: Box::new(AstExpr::int_lit(coeff, b, false, orig)),
                    },
                    AstType::uint(b),
                    orig,
                );
            }
        }
    }
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, is_lhs| {
        if !is_lhs {
            rw(e, &cenv, 0);
        }
    });
    // Also simplify `u32_lhs = (uint64_t)u32_a + u32_b` -> `u32_lhs = u32_a + u32_b`.
    crate::display_refine::walk_stmts_mut(&mut func.body, 0, &mut |s| {
        let (want_u32, rhs) = match &mut s.kind {
            AstStmtKind::Assign { lhs, rhs } => {
                (is_verified_ty(lhs, &AstType::uint(32), &cenv), rhs)
            }
            AstStmtKind::VarDecl { var, init: Some(e) } => (var.ty == AstType::uint(32), e),
            _ => return,
        };
        if want_u32
            && let AstExprKind::Binary {
                op: op @ (AstBinaryOp::Add | AstBinaryOp::Sub | AstBinaryOp::Mul),
                lhs,
                rhs: rr,
            } = &rhs.kind
            && let (Some(la), Some(rb)) = (peel_u64_of_u32(lhs, &cenv), peel_u64_of_u32(rr, &cenv))
        {
            let orig = rhs.origin_addr;
            *rhs = AstExpr::new(
                AstExprKind::Binary {
                    op: *op,
                    lhs: Box::new(la.clone()),
                    rhs: Box::new(rb.clone()),
                },
                AstType::uint(32),
                orig,
            );
        }
    });
}

/// Strip redundant widening integer casts (e.g. `(uint64_t)u32_x`) passed to a recursive call
/// parameter whose declared width equals `inner.ty.bit_width()`.
fn strip_redundant_self_call_arg_casts(func: &mut AstFunc) {
    struct SelfCallSig<'a> {
        name: &'a str,
        entry: gndli_core::Address,
        variadic: bool,
        ptys: &'a [AstType],
    }
    let fname = func.name.clone();
    let ptys: Vec<AstType> = func.params.iter().map(|p| p.ty.clone()).collect();
    if ptys.is_empty() {
        return;
    }
    let sig = SelfCallSig {
        name: &fname,
        entry: func.entry,
        variadic: func.variadic,
        ptys: &ptys,
    };
    let cenv = collect_consistent_env(func);
    fn rw(e: &mut AstExpr, sig: &SelfCallSig<'_>, cenv: &FastMap<String, AstType>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        for_each_child_expr_mut(e, &mut |c| rw(c, sig, cenv, d + 1));
        if let AstExprKind::Call { callee, args, .. } = &mut e.kind
            && matches!(
                &callee.kind,
                AstExprKind::Global { name, addr } if name == sig.name && *addr == sig.entry
            )
            && if sig.variadic {
                args.len() >= sig.ptys.len()
            } else {
                args.len() == sig.ptys.len()
            }
        {
            for (arg, pty) in args.iter_mut().zip(sig.ptys.iter()) {
                if !pty.is_ptr()
                    && pty.is_int_or_bool()
                    && let AstExprKind::Cast { target, expr: inn } = &arg.kind
                    && !target.is_ptr()
                    && target.is_int_or_bool()
                    && target.bit_width() > pty.bit_width()
                    && !inn.ty.is_ptr()
                    && inn.ty.is_int_or_bool()
                    && inn.ty.bit_width() == pty.bit_width()
                    && match &inn.kind {
                        AstExprKind::Var(n) => cenv.get(n) == Some(&inn.ty),
                        _ => true,
                    }
                {
                    *arg = inn.as_ref().clone();
                }
            }
        }
    }
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, _| rw(e, &sig, &cenv, 0));
}
