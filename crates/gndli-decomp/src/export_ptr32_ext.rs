// SPDX-License-Identifier: MIT OR Apache-2.0
//! Inter-procedural `params`/`ret_ty` pointer widening and non-escaping 4-byte `stack_frame`
//! pointer-spill promotion for 32-bit guest exports invoked by [`crate::export_ptr32`].

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{FastMap, FastSet, new_fast_map, new_fast_set};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp, AstVar,
    MAX_AST_DEPTH,
};
use crate::display_refine::peel_casts;
use crate::export_ptr32::{DefKind, classify_rhs_with_funcs};

/// Promote non-escaping 4-byte `stack_frame + K` pointer spill slots to dedicated `uint8_t *`
/// local variables so 64-bit host pointers spilled to the 32-bit guest stack frame are never
/// truncated when recompiled on LP64 hosts.
pub(crate) fn promote_stack_ptr_spills(func: &mut AstFunc, fn_ret_ptr: &FastSet<String>) -> bool {
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let mut env: FastMap<String, AstType> = new_fast_map();
    for p in &func.params {
        env.insert(p.name.clone(), p.ty.clone());
    }
    for l in &func.locals {
        env.insert(l.name.clone(), l.ty.clone());
    }
    // 1. Collect single-assignment, non-address-taken aliases `v = (T *)(stack_frame + K)`.
    let mut assign_cnt: FastMap<String, usize> = new_fast_map();
    let mut alias_init: FastMap<String, u64> = new_fast_map();
    let mut alias_overflow = false;
    collect_sf_aliases(
        &func.body,
        &addr_taken,
        &mut AliasScanState {
            assign_cnt: &mut assign_cnt,
            alias_init: &mut alias_init,
            env: &mut env,
            overflow: &mut alias_overflow,
        },
        0,
    );
    if alias_overflow {
        return false;
    }
    let aliases: FastMap<String, u64> = alias_init
        .into_iter()
        .filter(|(n, _)| assign_cnt.get(n).copied().unwrap_or(0) == 1)
        .collect();

    // 2. Scan all uses of `stack_frame` and `aliases`.
    let mut scan = SfScan::default();
    scan_sf_stmts(&func.body, &aliases, &env, fn_ret_ptr, &mut scan, 0);
    if scan.ban_all || scan.slot_has_ptr_write.is_empty() {
        return false;
    }

    // 3. Keep only slots that have >= 1 pointer write, >= 1 read, zero non-pointer writes, and
    //    do not overlap any non-32-bit access or escaped `stack_frame + K2` range.
    let mut eligible: BTreeSet<u64> = BTreeSet::new();
    for &off in &scan.slot_has_ptr_write {
        if !scan.slot_has_read.contains(&off) || scan.slot_bad.contains(&off) {
            continue;
        }
        let end = off.saturating_add(4);
        let overlaps_bad = scan
            .banned_ranges
            .iter()
            .any(|&(lo, hi)| off < hi && lo < end);
        let overlaps_other = scan
            .all_32_offs
            .iter()
            .any(|&o| o != off && off < o.saturating_add(4) && o < end);
        if !overlaps_bad && !overlaps_other {
            eligible.insert(off);
        }
    }
    if eligible.is_empty() {
        return false;
    }

    // 4. Create one `uint8_t *gndli_ptr_spill_<off>` local per eligible slot and rewrite all
    //    32-bit reads/writes to that slot.
    let u8_ptr = AstType::ptr(AstType::uint(8));
    let mut used_names: FastSet<String> = new_fast_set();
    used_names.extend(env.keys().cloned());
    let mut slot_vars: BTreeMap<u64, String> = BTreeMap::new();
    for off in eligible {
        let mut name = format!("gndli_ptr_spill_{off}");
        let mut suffix = 1u32;
        while !used_names.insert(name.clone()) {
            name = format!("gndli_ptr_spill_{off}_{suffix}");
            suffix += 1;
        }
        func.locals.push(AstVar {
            name: name.clone(),
            ty: u8_ptr.clone(),
            type_id: None,
            stack_offset: None,
        });
        slot_vars.insert(off, name);
    }
    rewrite_sf_stmts(&mut func.body, &aliases, &slot_vars, &u8_ptr, 0);
    true
}

fn match_sf_const_off(e: &AstExpr) -> Option<u64> {
    let p = peel_casts(e);
    match &p.kind {
        AstExprKind::Var(n) if n == "stack_frame" => Some(0),
        AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs,
            rhs,
        } => {
            if matches!(&peel_casts(lhs).kind, AstExprKind::Var(n) if n == "stack_frame")
                && let AstExprKind::IntLit(k) = rhs.kind
                && k <= u128::from(u64::MAX)
            {
                Some(k as u64)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn match_slot_ptr(e: &AstExpr, aliases: &FastMap<String, u64>) -> Option<u64> {
    let p = peel_casts(e);
    if let AstExprKind::Var(n) = &p.kind
        && let Some(&off) = aliases.get(n)
    {
        return Some(off);
    }
    match_sf_const_off(e)
}

struct AliasScanState<'a> {
    assign_cnt: &'a mut FastMap<String, usize>,
    alias_init: &'a mut FastMap<String, u64>,
    env: &'a mut FastMap<String, AstType>,
    overflow: &'a mut bool,
}

fn collect_sf_aliases(
    stmts: &[AstStmt],
    addr_taken: &FastSet<String>,
    st: &mut AliasScanState<'_>,
    d: usize,
) {
    if d > MAX_AST_DEPTH {
        *st.overflow = true;
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::VarDecl { var, init } => {
                st.env
                    .entry(var.name.clone())
                    .or_insert_with(|| var.ty.clone());
                if let Some(e) = init {
                    *st.assign_cnt.entry(var.name.clone()).or_insert(0) += 1;
                    if !addr_taken.contains(&var.name)
                        && let Some(off) = match_sf_const_off(e)
                    {
                        st.alias_init.insert(var.name.clone(), off);
                    }
                }
            }
            AstStmtKind::Assign { lhs, rhs } => {
                if let AstExprKind::Var(n) = &lhs.kind {
                    *st.assign_cnt.entry(n.clone()).or_insert(0) += 1;
                    if !addr_taken.contains(n)
                        && let Some(off) = match_sf_const_off(rhs)
                    {
                        st.alias_init.insert(n.clone(), off);
                    }
                }
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                collect_sf_aliases(then_body, addr_taken, st, d + 1);
                if let Some(eb) = else_body {
                    collect_sf_aliases(eb, addr_taken, st, d + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::Block(body) => {
                collect_sf_aliases(body, addr_taken, st, d + 1);
            }
            AstStmtKind::For {
                init, step, body, ..
            } => {
                if let Some(i) = init {
                    collect_sf_aliases(core::slice::from_ref(i), addr_taken, st, d + 1);
                }
                if let Some(step_s) = step {
                    collect_sf_aliases(core::slice::from_ref(step_s), addr_taken, st, d + 1);
                }
                collect_sf_aliases(body, addr_taken, st, d + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    collect_sf_aliases(&a.body, addr_taken, st, d + 1);
                }
                if let Some(df) = default {
                    collect_sf_aliases(df, addr_taken, st, d + 1);
                }
            }
            _ => {}
        }
    }
}

#[derive(Default)]
struct SfScan {
    ban_all: bool,
    all_32_offs: BTreeSet<u64>,
    slot_has_ptr_write: BTreeSet<u64>,
    slot_has_read: BTreeSet<u64>,
    slot_bad: BTreeSet<u64>,
    banned_ranges: Vec<(u64, u64)>,
}

#[derive(Clone, Copy)]
enum SfEscape {
    None,
    Forward,
    SubConst(u64),
    SubDyn,
}

impl SfEscape {
    fn or_forward(self) -> Self {
        match self {
            Self::None => Self::Forward,
            other => other,
        }
    }

    fn combine_sub(self, k: u64) -> Self {
        match self {
            Self::None | Self::Forward => Self::SubConst(k),
            Self::SubConst(prev) => Self::SubConst(prev.saturating_add(k)),
            Self::SubDyn => Self::SubDyn,
        }
    }
}

fn scan_sf_stmts(
    stmts: &[AstStmt],
    aliases: &FastMap<String, u64>,
    env: &FastMap<String, AstType>,
    fn_ret_ptr: &FastSet<String>,
    scan: &mut SfScan,
    d: usize,
) {
    if scan.ban_all {
        return;
    }
    if d > MAX_AST_DEPTH {
        scan.ban_all = true;
        return;
    }
    let empty_prom = new_fast_set();
    for s in stmts {
        match &s.kind {
            AstStmtKind::VarDecl { var, init: Some(e) } => {
                if aliases.contains_key(&var.name) {
                    continue;
                }
                if let Some(off) = match_slot_ptr(e, aliases)
                    && crate::export_ptr32_got::var_is_pre_inc_cursor(stmts, &var.name)
                {
                    scan.banned_ranges.push((off.saturating_add(1), u64::MAX));
                    continue;
                }
                scan_sf_expr(e, aliases, env, scan, SfEscape::None, 0);
            }
            AstStmtKind::Assign { lhs, rhs } => {
                if let AstExprKind::Var(n) = &lhs.kind
                    && aliases.contains_key(n)
                {
                    continue;
                }
                if let AstExprKind::Unary {
                    op: AstUnaryOp::Deref,
                    arg,
                } = &lhs.kind
                    && let Some(off) = match_slot_ptr(arg, aliases)
                {
                    let bw = lhs.ty.bit_width();
                    if bw == 32 && !lhs.ty.is_ptr() && !matches!(lhs.ty, AstType::Float { .. }) {
                        scan.all_32_offs.insert(off);
                        match classify_rhs_with_funcs(rhs, "", env, &empty_prom, fn_ret_ptr, 0) {
                            DefKind::Ptr => {
                                scan.slot_has_ptr_write.insert(off);
                            }
                            DefKind::Null => {}
                            DefKind::Other => {
                                scan.slot_bad.insert(off);
                            }
                        }
                    } else {
                        let bytes = u64::from(bw.max(8) / 8);
                        scan.banned_ranges.push((off, off.saturating_add(bytes)));
                    }
                    scan_sf_expr(rhs, aliases, env, scan, SfEscape::None, 0);
                    continue;
                }
                scan_sf_expr(lhs, aliases, env, scan, SfEscape::None, 0);
                scan_sf_expr(rhs, aliases, env, scan, SfEscape::None, 0);
            }
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                scan_sf_expr(e, aliases, env, scan, SfEscape::None, 0);
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                scan_sf_expr(cond, aliases, env, scan, SfEscape::None, 0);
                scan_sf_stmts(then_body, aliases, env, fn_ret_ptr, scan, d + 1);
                if let Some(eb) = else_body {
                    scan_sf_stmts(eb, aliases, env, fn_ret_ptr, scan, d + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                scan_sf_expr(cond, aliases, env, scan, SfEscape::None, 0);
                scan_sf_stmts(body, aliases, env, fn_ret_ptr, scan, d + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    scan_sf_stmts(
                        core::slice::from_ref(i),
                        aliases,
                        env,
                        fn_ret_ptr,
                        scan,
                        d + 1,
                    );
                }
                if let Some(c) = cond {
                    scan_sf_expr(c, aliases, env, scan, SfEscape::None, 0);
                }
                if let Some(st) = step {
                    scan_sf_stmts(
                        core::slice::from_ref(st),
                        aliases,
                        env,
                        fn_ret_ptr,
                        scan,
                        d + 1,
                    );
                }
                scan_sf_stmts(body, aliases, env, fn_ret_ptr, scan, d + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                scan_sf_expr(selector, aliases, env, scan, SfEscape::None, 0);
                for a in arms {
                    scan_sf_stmts(&a.body, aliases, env, fn_ret_ptr, scan, d + 1);
                }
                if let Some(df) = default {
                    scan_sf_stmts(df, aliases, env, fn_ret_ptr, scan, d + 1);
                }
            }
            AstStmtKind::Block(b) => {
                scan_sf_stmts(b, aliases, env, fn_ret_ptr, scan, d + 1);
            }
            _ => {}
        }
    }
}

fn expr_is_ptr_or_sf_alias(
    e: &AstExpr,
    aliases: &FastMap<String, u64>,
    env: &FastMap<String, AstType>,
) -> bool {
    let p = peel_casts(e);
    if p.ty.is_ptr() || matches!(p.ty, AstType::Array { .. }) {
        return true;
    }
    matches!(&p.kind, AstExprKind::Var(n) if n == "stack_frame"
        || aliases.contains_key(n)
        || env.get(n).is_some_and(|t| t.is_ptr() || matches!(t, AstType::Array { .. })))
}

fn scan_sf_expr(
    e: &AstExpr,
    aliases: &FastMap<String, u64>,
    env: &FastMap<String, AstType>,
    scan: &mut SfScan,
    esc: SfEscape,
    d: usize,
) {
    if scan.ban_all {
        return;
    }
    if d > MAX_AST_DEPTH {
        scan.ban_all = true;
        return;
    }
    if let AstExprKind::Unary {
        op: AstUnaryOp::Deref,
        arg,
    } = &e.kind
        && let Some(off) = match_slot_ptr(arg, aliases)
    {
        let bw = e.ty.bit_width();
        if bw == 32 && !e.ty.is_ptr() && !matches!(e.ty, AstType::Float { .. }) {
            scan.all_32_offs.insert(off);
            scan.slot_has_read.insert(off);
        } else {
            let bytes = u64::from(bw.max(8) / 8);
            scan.banned_ranges.push((off, off.saturating_add(bytes)));
        }
        return;
    }
    if let Some(off) = match_slot_ptr(e, aliases) {
        // Non-deref escape of `stack_frame + off`: ban `[lo, u64::MAX)` conservatively unless an
        // exact upper bound is proven. Constant `Sub(k)` bans down to `off - k`; dynamic `Sub`
        // bans the entire frame.
        match esc {
            SfEscape::None | SfEscape::Forward => scan.banned_ranges.push((off, u64::MAX)),
            SfEscape::SubConst(k) => scan.banned_ranges.push((off.saturating_sub(k), u64::MAX)),
            SfEscape::SubDyn => scan.ban_all = true,
        }
        return;
    }
    if matches!(&e.kind, AstExprKind::Var(n) if n == "stack_frame") {
        scan.ban_all = true;
        return;
    }
    match &e.kind {
        AstExprKind::Unary { arg, .. }
        | AstExprKind::Cast { expr: arg, .. }
        | AstExprKind::Member { base: arg, .. } => {
            scan_sf_expr(arg, aliases, env, scan, esc, d + 1)
        }
        AstExprKind::Binary { op, lhs, rhs } => {
            let (l_esc, r_esc) = match op {
                AstBinaryOp::Sub => {
                    if let AstExprKind::IntLit(k) = rhs.kind {
                        (
                            esc.combine_sub(k.min(u128::from(u64::MAX)) as u64),
                            SfEscape::None,
                        )
                    } else if expr_is_ptr_or_sf_alias(rhs, aliases, env) {
                        (esc.or_forward(), SfEscape::None)
                    } else {
                        (SfEscape::SubDyn, SfEscape::None)
                    }
                }
                AstBinaryOp::Add => (esc.or_forward(), esc.or_forward()),
                _ => (esc, esc),
            };
            scan_sf_expr(lhs, aliases, env, scan, l_esc, d + 1);
            scan_sf_expr(rhs, aliases, env, scan, r_esc, d + 1);
        }
        AstExprKind::Index { base, index } => {
            scan_sf_expr(base, aliases, env, scan, esc.or_forward(), d + 1);
            scan_sf_expr(index, aliases, env, scan, SfEscape::None, d + 1);
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            scan_sf_expr(cond, aliases, env, scan, SfEscape::None, d + 1);
            scan_sf_expr(then_expr, aliases, env, scan, esc, d + 1);
            scan_sf_expr(else_expr, aliases, env, scan, esc, d + 1);
        }
        AstExprKind::Call { callee, args, .. } => {
            scan_sf_expr(callee, aliases, env, scan, SfEscape::None, d + 1);
            for a in args {
                scan_sf_expr(a, aliases, env, scan, SfEscape::None, d + 1);
            }
        }
        _ => {}
    }
}

fn rewrite_sf_stmts(
    stmts: &mut [AstStmt],
    aliases: &FastMap<String, u64>,
    slot_vars: &BTreeMap<u64, String>,
    u8_ptr: &AstType,
    d: usize,
) {
    if d > MAX_AST_DEPTH {
        return;
    }
    let empty = new_fast_set();
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::Assign { lhs, rhs } => {
                rewrite_sf_expr(rhs, aliases, slot_vars, u8_ptr, 0);
                if let AstExprKind::Unary {
                    op: AstUnaryOp::Deref,
                    arg,
                } = &lhs.kind
                    && let Some(off) = match_slot_ptr(arg, aliases)
                    && let Some(vname) = slot_vars.get(&off)
                {
                    *lhs = AstExpr::var(vname.clone(), u8_ptr.clone(), lhs.origin_addr);
                    crate::export_ptr32::strip_trunc_u32_ptr_cast(rhs, &empty, u8_ptr, true, 0);
                    continue;
                }
                rewrite_sf_expr(lhs, aliases, slot_vars, u8_ptr, 0);
            }
            AstStmtKind::VarDecl { init: Some(e), .. }
            | AstStmtKind::Expr(e)
            | AstStmtKind::Return(Some(e)) => {
                rewrite_sf_expr(e, aliases, slot_vars, u8_ptr, 0);
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                rewrite_sf_expr(cond, aliases, slot_vars, u8_ptr, 0);
                rewrite_sf_stmts(then_body, aliases, slot_vars, u8_ptr, d + 1);
                if let Some(eb) = else_body {
                    rewrite_sf_stmts(eb, aliases, slot_vars, u8_ptr, d + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                rewrite_sf_expr(cond, aliases, slot_vars, u8_ptr, 0);
                rewrite_sf_stmts(body, aliases, slot_vars, u8_ptr, d + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    rewrite_sf_stmts(core::slice::from_mut(i), aliases, slot_vars, u8_ptr, d + 1);
                }
                if let Some(c) = cond {
                    rewrite_sf_expr(c, aliases, slot_vars, u8_ptr, 0);
                }
                if let Some(st) = step {
                    rewrite_sf_stmts(core::slice::from_mut(st), aliases, slot_vars, u8_ptr, d + 1);
                }
                rewrite_sf_stmts(body, aliases, slot_vars, u8_ptr, d + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                rewrite_sf_expr(selector, aliases, slot_vars, u8_ptr, 0);
                for a in arms {
                    rewrite_sf_stmts(&mut a.body, aliases, slot_vars, u8_ptr, d + 1);
                }
                if let Some(df) = default {
                    rewrite_sf_stmts(df, aliases, slot_vars, u8_ptr, d + 1);
                }
            }
            AstStmtKind::Block(b) => rewrite_sf_stmts(b, aliases, slot_vars, u8_ptr, d + 1),
            _ => {}
        }
    }
}

fn rewrite_sf_expr(
    e: &mut AstExpr,
    aliases: &FastMap<String, u64>,
    slot_vars: &BTreeMap<u64, String>,
    u8_ptr: &AstType,
    d: usize,
) {
    if d > MAX_AST_DEPTH {
        return;
    }
    if let AstExprKind::Unary {
        op: AstUnaryOp::Deref,
        arg,
    } = &e.kind
        && let Some(off) = match_slot_ptr(arg, aliases)
        && let Some(vname) = slot_vars.get(&off)
    {
        *e = AstExpr::var(vname.clone(), u8_ptr.clone(), e.origin_addr);
        return;
    }
    crate::display_refine::for_each_child_expr_mut(e, &mut |c| {
        rewrite_sf_expr(c, aliases, slot_vars, u8_ptr, d + 1);
    });
}
