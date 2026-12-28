//! Dead upper-bit partial-register mask elimination for [`crate::ast_readability`].

use gndli_core::{FastMap, FastSet, new_fast_map, new_fast_set};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp,
    MAX_AST_DEPTH,
};

/// Strip `(old & ~mask_k) | y` partial-register preservation masks when every read of the local
/// only observes the low `k` bits (or after an immediate zero-extending `x = (uint32_t)x;`).
pub(crate) fn strip_dead_partial_reg_masks(func: &mut AstFunc) {
    let mut max_read_bits: FastMap<String, u16> = new_fast_map();
    let mut addr_taken: FastSet<String> = new_fast_set();
    let locals: FastSet<String> = func.locals.iter().map(|v| v.name.clone()).collect();
    collect_read_widths_stmts(&func.body, &mut max_read_bits, &mut addr_taken, 0);
    let narrow_locals: FastMap<String, u16> = locals
        .into_iter()
        .filter(|n| !addr_taken.contains(n))
        .filter_map(|n| {
            let b = *max_read_bits.get(&n)?;
            matches!(b, 8 | 16 | 32).then_some((n, b))
        })
        .collect();
    let mut zero_hi32 = new_fast_set();
    apply_partial_mask_strip(&mut func.body, &narrow_locals, &mut zero_hi32, 0);
}

fn collect_read_widths_stmts(
    stmts: &[AstStmt],
    max_bits: &mut FastMap<String, u16>,
    addr_taken: &mut FastSet<String>,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                collect_read_widths_expr(e, None, max_bits, addr_taken, 0);
            }
            AstStmtKind::Assign { lhs, rhs } => {
                if !matches!(lhs.kind, AstExprKind::Var(_)) {
                    collect_read_widths_expr(lhs, None, max_bits, addr_taken, 0);
                }
                collect_read_widths_expr(rhs, None, max_bits, addr_taken, 0);
            }
            AstStmtKind::VarDecl { init: Some(e), .. } => {
                collect_read_widths_expr(e, None, max_bits, addr_taken, 0);
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_read_widths_expr(cond, None, max_bits, addr_taken, 0);
                collect_read_widths_stmts(then_body, max_bits, addr_taken, depth + 1);
                if let Some(eb) = else_body {
                    collect_read_widths_stmts(eb, max_bits, addr_taken, depth + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                collect_read_widths_expr(cond, None, max_bits, addr_taken, 0);
                collect_read_widths_stmts(body, max_bits, addr_taken, depth + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    collect_read_widths_stmts(
                        core::slice::from_ref(i),
                        max_bits,
                        addr_taken,
                        depth + 1,
                    );
                }
                if let Some(c) = cond {
                    collect_read_widths_expr(c, None, max_bits, addr_taken, 0);
                }
                if let Some(st) = step {
                    collect_read_widths_stmts(
                        core::slice::from_ref(st),
                        max_bits,
                        addr_taken,
                        depth + 1,
                    );
                }
                collect_read_widths_stmts(body, max_bits, addr_taken, depth + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                collect_read_widths_expr(selector, None, max_bits, addr_taken, 0);
                for a in arms {
                    collect_read_widths_stmts(&a.body, max_bits, addr_taken, depth + 1);
                }
                if let Some(d) = default {
                    collect_read_widths_stmts(d, max_bits, addr_taken, depth + 1);
                }
            }
            AstStmtKind::Block(b) => collect_read_widths_stmts(b, max_bits, addr_taken, depth + 1),
            _ => {}
        }
    }
}

fn collect_read_widths_expr(
    expr: &AstExpr,
    demand: Option<u16>,
    max_bits: &mut FastMap<String, u16>,
    addr_taken: &mut FastSet<String>,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    match &expr.kind {
        AstExprKind::Var(n) => {
            let need = demand.unwrap_or_else(|| expr.ty.bit_width().max(8));
            max_bits
                .entry(n.clone())
                .and_modify(|cur| *cur = (*cur).max(need))
                .or_insert(need);
        }
        AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            arg,
        } => {
            if let AstExprKind::Var(n) = &arg.kind {
                addr_taken.insert(n.clone());
            } else {
                collect_read_widths_expr(arg, None, max_bits, addr_taken, depth + 1);
            }
        }
        AstExprKind::Cast {
            target,
            expr: inner,
        } if matches!(target, AstType::Int { .. } | AstType::Unknown { .. }) => {
            let tb = target.bit_width();
            let sub = demand.map_or(tb, |d| d.min(tb));
            collect_read_widths_expr(inner, Some(sub), max_bits, addr_taken, depth + 1);
        }
        AstExprKind::Binary {
            op: AstBinaryOp::BitAnd,
            lhs,
            rhs,
        } => {
            if let AstExprKind::IntLit(m) = rhs.kind {
                let mb = mask_low_bits(m);
                let sub = match (demand, mb) {
                    (Some(d), Some(b)) => Some(d.min(b)),
                    (Some(d), None) => Some(d),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                };
                collect_read_widths_expr(lhs, sub, max_bits, addr_taken, depth + 1);
            } else {
                collect_read_widths_expr(lhs, None, max_bits, addr_taken, depth + 1);
                collect_read_widths_expr(rhs, None, max_bits, addr_taken, depth + 1);
            }
        }
        AstExprKind::Unary { arg, .. }
        | AstExprKind::Cast { expr: arg, .. }
        | AstExprKind::Member { base: arg, .. } => {
            collect_read_widths_expr(arg, None, max_bits, addr_taken, depth + 1);
        }
        AstExprKind::Binary { lhs, rhs, .. }
        | AstExprKind::Index {
            base: lhs,
            index: rhs,
        } => {
            collect_read_widths_expr(lhs, None, max_bits, addr_taken, depth + 1);
            collect_read_widths_expr(rhs, None, max_bits, addr_taken, depth + 1);
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            collect_read_widths_expr(cond, None, max_bits, addr_taken, depth + 1);
            collect_read_widths_expr(then_expr, demand, max_bits, addr_taken, depth + 1);
            collect_read_widths_expr(else_expr, demand, max_bits, addr_taken, depth + 1);
        }
        AstExprKind::Call { callee, args, .. } => {
            collect_read_widths_expr(callee, None, max_bits, addr_taken, depth + 1);
            for a in args {
                collect_read_widths_expr(a, None, max_bits, addr_taken, depth + 1);
            }
        }
        _ => {}
    }
}

fn mask_low_bits(m: u128) -> Option<u16> {
    if m <= 0xff {
        Some(8)
    } else if m <= 0xffff {
        Some(16)
    } else if m <= 0xffff_ffff {
        Some(32)
    } else {
        None
    }
}

fn high_preserve_mask_bits(m: u128) -> Option<u16> {
    match m {
        0xffff_ffff_ffff_ff00 => Some(8),
        0xffff_ffff_ffff_0000 => Some(16),
        0xffff_ffff_0000_0000 => Some(32),
        _ => None,
    }
}

fn apply_partial_mask_strip(
    stmts: &mut [AstStmt],
    narrow_locals: &FastMap<String, u16>,
    zero_hi32: &mut FastSet<String>,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::Label(_) => zero_hi32.clear(),
            AstStmtKind::Assign { lhs, rhs } => {
                let addr = s.origin_addr;
                if let AstExprKind::Var(name) = &lhs.kind {
                    let allow_bits = narrow_locals.get(name).copied();
                    let hi32_zero = zero_hi32.contains(name);
                    if let Some(new_rhs) =
                        strip_preserve_mask_rhs(name, rhs, allow_bits, hi32_zero, addr)
                    {
                        *rhs = new_rhs;
                    }
                    if is_zero_ext_u32(rhs) {
                        zero_hi32.insert(name.clone());
                    } else {
                        zero_hi32.remove(name);
                    }
                }
            }
            AstStmtKind::VarDecl {
                var,
                init: Some(rhs),
            } => {
                let addr = s.origin_addr;
                let allow_bits = narrow_locals.get(&var.name).copied();
                if let Some(new_rhs) =
                    strip_preserve_mask_rhs(&var.name, rhs, allow_bits, false, addr)
                {
                    *rhs = new_rhs;
                }
                if is_zero_ext_u32(rhs) {
                    zero_hi32.insert(var.name.clone());
                } else {
                    zero_hi32.remove(&var.name);
                }
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                let mut tz = zero_hi32.clone();
                apply_partial_mask_strip(then_body, narrow_locals, &mut tz, depth + 1);
                if let Some(eb) = else_body {
                    let mut ez = zero_hi32.clone();
                    apply_partial_mask_strip(eb, narrow_locals, &mut ez, depth + 1);
                    *zero_hi32 = tz.intersection(&ez).cloned().collect();
                } else {
                    *zero_hi32 = zero_hi32.intersection(&tz).cloned().collect();
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. } => {
                zero_hi32.clear();
                apply_partial_mask_strip(body, narrow_locals, &mut new_fast_set(), depth + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                zero_hi32.clear();
                for a in arms {
                    apply_partial_mask_strip(
                        &mut a.body,
                        narrow_locals,
                        &mut new_fast_set(),
                        depth + 1,
                    );
                }
                if let Some(d) = default {
                    apply_partial_mask_strip(d, narrow_locals, &mut new_fast_set(), depth + 1);
                }
            }
            AstStmtKind::Block(b) => {
                apply_partial_mask_strip(b, narrow_locals, zero_hi32, depth + 1);
            }
            _ => {}
        }
    }
}

fn is_zero_ext_u32(expr: &AstExpr) -> bool {
    match &expr.kind {
        AstExprKind::Cast { target, .. } => {
            matches!(
                target,
                AstType::Int {
                    bits: 8 | 16 | 32,
                    signed: false
                }
            )
        }
        AstExprKind::IntLit(v) => *v <= u128::from(u32::MAX),
        _ => matches!(
            expr.ty,
            AstType::Int {
                bits: 8 | 16 | 32,
                signed: false
            }
        ),
    }
}

fn strip_preserve_mask_rhs(
    lhs_name: &str,
    rhs: &AstExpr,
    allow_bits: Option<u16>,
    hi32_zero: bool,
    addr: Option<gndli_core::Address>,
) -> Option<AstExpr> {
    let mut cur = rhs;
    while let AstExprKind::Cast { expr: inner, .. } = &cur.kind {
        cur = inner;
    }
    match &cur.kind {
        AstExprKind::Binary {
            op: AstBinaryOp::BitOr,
            lhs,
            rhs: new_lo,
        } => {
            if let AstExprKind::Binary {
                op: AstBinaryOp::BitAnd,
                lhs: old,
                rhs: mask_e,
            } = &lhs.kind
                && let AstExprKind::IntLit(m) = mask_e.kind
                && let Some(cleared_bits) = high_preserve_mask_bits(m)
                && old.is_pure()
            {
                let safe_narrow = allow_bits.is_some_and(|ab| ab <= cleared_bits);
                let safe_zero = cleared_bits == 32
                    && hi32_zero
                    && matches!(&old.kind, AstExprKind::Var(v) if v == lhs_name)
                    && new_lo.ty.bit_width() <= 32
                    && !matches!(new_lo.ty, AstType::Int { signed: true, .. });
                if safe_narrow || safe_zero {
                    return Some((**new_lo).clone());
                }
            }
            None
        }
        AstExprKind::Binary {
            op: AstBinaryOp::BitAnd,
            lhs: old,
            rhs: mask_e,
        } => {
            if let AstExprKind::IntLit(m) = mask_e.kind
                && let Some(cleared_bits) = high_preserve_mask_bits(m)
                && old.is_pure()
            {
                let safe_narrow = allow_bits.is_some_and(|ab| ab <= cleared_bits);
                let safe_zero = cleared_bits == 32
                    && hi32_zero
                    && matches!(&old.kind, AstExprKind::Var(v) if v == lhs_name);
                if safe_narrow || safe_zero {
                    return Some(AstExpr::int_lit(
                        0,
                        rhs.ty.bit_width().clamp(8, 64),
                        false,
                        addr,
                    ));
                }
            }
            None
        }
        _ => None,
    }
}

pub(crate) fn make_mul_lit(
    base: &AstExpr,
    k: u128,
    bits: u16,
    signed: bool,
    ty: &AstType,
    addr: Option<gndli_core::Address>,
) -> AstExpr {
    AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Mul,
            lhs: Box::new(base.clone()),
            rhs: Box::new(AstExpr::int_lit(k, bits, signed, addr)),
        },
        ty.clone(),
        addr,
    )
}

pub(crate) fn try_fold_rot_mask(
    shr_e: &AstExpr,
    shl_e: &AstExpr,
    mask: u128,
    ty: &AstType,
    addr: Option<gndli_core::Address>,
) -> Option<AstExpr> {
    let AstExprKind::Binary {
        op: AstBinaryOp::Shr,
        lhs: rx,
        rhs: rk,
    } = &shr_e.kind
    else {
        return None;
    };
    let AstExprKind::Binary {
        op: AstBinaryOp::Shl,
        lhs: lx,
        rhs: lk,
    } = &shl_e.kind
    else {
        return None;
    };
    let (&AstExprKind::IntLit(r), &AstExprKind::IntLit(s)) = (&rk.kind, &lk.kind) else {
        return None;
    };
    let AstType::Int {
        signed: false,
        bits: w_bits @ (32 | 64),
    } = rx.ty
    else {
        return None;
    };
    let w = u128::from(w_bits);
    if r == 0
        || s == 0
        || r + s != w
        || rx != lx
        || !rx.is_pure()
        || shr_e.ty != rx.ty
        || shl_e.ty != rx.ty
        || mask > gndli_ir::bit_mask(w_bits)
    {
        return None;
    }
    let bits = ty.bit_width().clamp(8, 128);
    let low_mask = (1u128 << s) - 1;
    let keep = if (mask & low_mask) == 0 {
        shl_e
    } else if mask <= ((1u128 << (w - r)) - 1) {
        shr_e
    } else {
        return None;
    };
    Some(AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::BitAnd,
            lhs: Box::new(keep.clone()),
            rhs: Box::new(AstExpr::int_lit(mask, bits, false, addr)),
        },
        ty.clone(),
        addr,
    ))
}

/// Merge adjacent `if (c) { A } [else { E1 }]` and `if (c) { B } [else { E2 }]` when `c` is pure
/// and neither `A` nor `E1` terminates, declares locals, or modifies any variable/memory read by `c`.
pub(crate) fn merge_adjacent_same_cond_ifs(stmts: Vec<AstStmt>, depth: usize) -> Vec<AstStmt> {
    let addr_taken = crate::ast_simplify::collect_addr_taken(&stmts);
    merge_adjacent_same_cond_ifs_inner(stmts, &addr_taken, depth)
}

fn merge_adjacent_same_cond_ifs_inner(
    stmts: Vec<AstStmt>,
    addr_taken: &gndli_core::FastSet<String>,
    depth: usize,
) -> Vec<AstStmt> {
    if depth > MAX_AST_DEPTH {
        return stmts;
    }
    let mut out: Vec<AstStmt> = Vec::with_capacity(stmts.len());
    for stmt in stmts {
        let addr = stmt.origin_addr;
        let rec = match stmt.kind {
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => AstStmtKind::If {
                cond,
                then_body: merge_adjacent_same_cond_ifs_inner(then_body, addr_taken, depth + 1),
                else_body: else_body
                    .map(|eb| merge_adjacent_same_cond_ifs_inner(eb, addr_taken, depth + 1)),
            },
            AstStmtKind::While { cond, body } => AstStmtKind::While {
                cond,
                body: merge_adjacent_same_cond_ifs_inner(body, addr_taken, depth + 1),
            },
            AstStmtKind::DoWhile { body, cond } => AstStmtKind::DoWhile {
                body: merge_adjacent_same_cond_ifs_inner(body, addr_taken, depth + 1),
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
                body: merge_adjacent_same_cond_ifs_inner(body, addr_taken, depth + 1),
            },
            AstStmtKind::Switch {
                selector,
                mut arms,
                default,
            } => {
                for a in &mut arms {
                    let ab = core::mem::take(&mut a.body);
                    a.body = merge_adjacent_same_cond_ifs_inner(ab, addr_taken, depth + 1);
                }
                AstStmtKind::Switch {
                    selector,
                    arms,
                    default: default
                        .map(|d| merge_adjacent_same_cond_ifs_inner(d, addr_taken, depth + 1)),
                }
            }
            AstStmtKind::Block(b) => {
                AstStmtKind::Block(merge_adjacent_same_cond_ifs_inner(b, addr_taken, depth + 1))
            }
            other => other,
        };
        // Allow hoisting up to 3 pure, non-aliasing intervening `Var` assignments/decls above the
        // preceding `if (c)` so compiler-interleaved guarded updates (e.g. `if (c) a=1; b=y; if (c) b=2;`)
        // become adjacent and merge cleanly into one `if (c)` block.
        if let AstStmtKind::If { ref cond, .. } = rec
            && cond.is_pure()
            && !expr_reads_mem_or_addr(cond, addr_taken)
        {
            let mut k = out.len();
            while k > 0 && out.len() - k < 3 {
                let is_pure_local_init = match &out[k - 1].kind {
                    AstStmtKind::Assign { lhs, rhs } => {
                        matches!(&lhs.kind, AstExprKind::Var(n) if !addr_taken.contains(n))
                            && rhs.is_pure()
                            && !expr_reads_mem_or_addr(rhs, addr_taken)
                    }
                    AstStmtKind::VarDecl { var, init } => {
                        !addr_taken.contains(&var.name)
                            && init.as_ref().is_none_or(|e| {
                                e.is_pure() && !expr_reads_mem_or_addr(e, addr_taken)
                            })
                    }
                    _ => false,
                };
                if is_pure_local_init {
                    k -= 1;
                } else {
                    break;
                }
            }
            if k < out.len()
                && k > 0
                && let AstStmtKind::If {
                    cond: ref c1,
                    then_body: ref b1,
                    else_body: ref e1,
                } = out[k - 1].kind
                && crate::ast_struct_opt::expr_struct_eq(c1, cond, 0)
                && !body_breaks_or_clobbers_cond(b1, c1, addr_taken)
                && e1
                    .as_deref()
                    .is_none_or(|eb| !body_breaks_or_clobbers_cond(eb, c1, addr_taken))
                && can_hoist_past_if(&out[k..], c1, b1, e1.as_deref())
            {
                let if_stmt = out.remove(k - 1);
                out.push(if_stmt);
            }
        }
        let can_merge = matches!(
            (&out.last().map(|s| &s.kind), &rec),
            (
                Some(AstStmtKind::If {
                    cond: c1,
                    then_body: b1,
                    else_body: e1,
                }),
                AstStmtKind::If { cond: c2, .. },
            ) if crate::ast_struct_opt::expr_struct_eq(c1, c2, 0)
                && c1.is_pure()
                && !body_breaks_or_clobbers_cond(b1, c1, addr_taken)
                && e1
                    .as_deref()
                    .is_none_or(|eb| !body_breaks_or_clobbers_cond(eb, c1, addr_taken))
        );
        if can_merge
            && let Some(AstStmt {
                kind:
                    AstStmtKind::If {
                        then_body: b1,
                        else_body: e1,
                        ..
                    },
                ..
            }) = out.last_mut()
            && let AstStmtKind::If {
                then_body: b2,
                else_body: e2,
                ..
            } = rec
        {
            b1.extend(b2);
            if let Some(eb2) = e2 {
                e1.get_or_insert_with(Vec::new).extend(eb2);
            }
            continue;
        }
        out.push(AstStmt::new(rec, addr));
    }
    out
}

fn can_hoist_past_if(
    mid: &[AstStmt],
    cond: &AstExpr,
    tb: &[AstStmt],
    eb: Option<&[AstStmt]>,
) -> bool {
    let mut if_rw = std::collections::BTreeSet::new();
    crate::ast_cleanup::collect_used_vars_expr(cond, &mut if_rw);
    crate::ast_cleanup::collect_used_vars_stmts(tb, &mut if_rw, 0);
    if let Some(e) = eb {
        crate::ast_cleanup::collect_used_vars_stmts(e, &mut if_rw, 0);
    }
    let mut mid_writes: FastSet<&str> = new_fast_set();
    let mut mid_reads = std::collections::BTreeSet::new();
    for s in mid {
        match &s.kind {
            AstStmtKind::Assign { lhs, rhs } => {
                if let AstExprKind::Var(n) = &lhs.kind {
                    mid_writes.insert(n.as_str());
                } else {
                    return false;
                }
                crate::ast_cleanup::collect_used_vars_expr(rhs, &mut mid_reads);
            }
            AstStmtKind::VarDecl { var, init } => {
                mid_writes.insert(var.name.as_str());
                if let Some(e) = init {
                    crate::ast_cleanup::collect_used_vars_expr(e, &mut mid_reads);
                }
            }
            _ => return false,
        }
    }
    mid_writes.iter().all(|w| !if_rw.contains(*w)) && mid_reads.iter().all(|r| !if_rw.contains(r))
}

fn expr_reads_mem_or_addr(e: &AstExpr, addr_taken: &gndli_core::FastSet<String>) -> bool {
    if expr_reads_mem(e, 0) {
        return true;
    }
    let mut vars = std::collections::BTreeSet::new();
    crate::ast_cleanup::collect_used_vars_expr(e, &mut vars);
    vars.iter().any(|v| addr_taken.contains(v))
}

fn body_breaks_or_clobbers_cond(
    body: &[AstStmt],
    cond: &AstExpr,
    addr_taken: &gndli_core::FastSet<String>,
) -> bool {
    let mut cvars = std::collections::BTreeSet::new();
    crate::ast_cleanup::collect_used_vars_expr(cond, &mut cvars);
    let c_reads_mem = expr_reads_mem(cond, 0) || cvars.iter().any(|v| addr_taken.contains(v));
    for s in body {
        if matches!(
            s.kind,
            AstStmtKind::Return(_)
                | AstStmtKind::Goto(_)
                | AstStmtKind::Break
                | AstStmtKind::Continue
                | AstStmtKind::VarDecl { .. }
                | AstStmtKind::Label(_)
        ) {
            return true;
        }
        if stmt_modifies(s, &cvars, c_reads_mem, 0) {
            return true;
        }
    }
    false
}

fn expr_reads_mem(e: &AstExpr, depth: usize) -> bool {
    if depth > MAX_AST_DEPTH {
        return true;
    }
    match &e.kind {
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            ..
        }
        | AstExprKind::Index { .. }
        | AstExprKind::Member { .. }
        | AstExprKind::Call { .. }
        | AstExprKind::Global { .. } => true,
        AstExprKind::Unary { arg, .. } | AstExprKind::Cast { expr: arg, .. } => {
            expr_reads_mem(arg, depth + 1)
        }
        AstExprKind::Binary { lhs, rhs, .. } => {
            expr_reads_mem(lhs, depth + 1) || expr_reads_mem(rhs, depth + 1)
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_reads_mem(cond, depth + 1)
                || expr_reads_mem(then_expr, depth + 1)
                || expr_reads_mem(else_expr, depth + 1)
        }
        _ => false,
    }
}

fn stmt_modifies(
    s: &AstStmt,
    cvars: &std::collections::BTreeSet<String>,
    c_reads_mem: bool,
    depth: usize,
) -> bool {
    if depth > MAX_AST_DEPTH {
        return true;
    }
    match &s.kind {
        AstStmtKind::Assign { lhs, rhs } => {
            if c_reads_mem && (!matches!(lhs.kind, AstExprKind::Var(_)) || !rhs.is_pure()) {
                return true;
            }
            if !rhs.is_pure() {
                return true;
            }
            match &lhs.kind {
                AstExprKind::Var(n) => cvars.contains(n),
                _ => c_reads_mem,
            }
        }
        AstStmtKind::Expr(e) => !e.is_pure(),
        AstStmtKind::If {
            cond,
            then_body,
            else_body,
        } => {
            !cond.is_pure()
                || then_body
                    .iter()
                    .any(|x| stmt_modifies(x, cvars, c_reads_mem, depth + 1))
                || else_body.as_ref().is_some_and(|eb| {
                    eb.iter()
                        .any(|x| stmt_modifies(x, cvars, c_reads_mem, depth + 1))
                })
        }
        AstStmtKind::Block(b) => b
            .iter()
            .any(|x| stmt_modifies(x, cvars, c_reads_mem, depth + 1)),
        _ => true,
    }
}

/// Synchronize `AstExprKind::Var(n).ty` with its declared pointer-vs-scalar type when coalescing
/// splits or `VarDecl` declarations leave a stale `Var` type annotation on an assignment/index.
pub(crate) fn sync_declared_var_types(func: &mut AstFunc) {
    let mut tys: FastMap<String, AstType> = new_fast_map();
    for v in func.params.iter().chain(func.locals.iter()) {
        if v.ty != AstType::Void {
            tys.insert(v.name.clone(), v.ty.clone());
        }
    }
    collect_decl_tys(&func.body, &mut tys, 0);
    if tys.is_empty() {
        return;
    }
    sync_stmts(&mut func.body, &tys, 0);
}

fn collect_decl_tys(stmts: &[AstStmt], tys: &mut FastMap<String, AstType>, depth: usize) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::VarDecl { var, .. } if var.ty != AstType::Void => {
                tys.insert(var.name.clone(), var.ty.clone());
            }
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                collect_decl_tys(then_body, tys, depth + 1);
                if let Some(eb) = else_body {
                    collect_decl_tys(eb, tys, depth + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::Block(body) => collect_decl_tys(body, tys, depth + 1),
            AstStmtKind::For { init, body, .. } => {
                if let Some(i) = init {
                    collect_decl_tys(core::slice::from_ref(i), tys, depth + 1);
                }
                collect_decl_tys(body, tys, depth + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for a in arms {
                    collect_decl_tys(&a.body, tys, depth + 1);
                }
                if let Some(d) = default {
                    collect_decl_tys(d, tys, depth + 1);
                }
            }
            _ => {}
        }
    }
}

fn sync_stmts(stmts: &mut [AstStmt], tys: &FastMap<String, AstType>, depth: usize) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => sync_expr(e, tys, 0),
            AstStmtKind::Assign { lhs, rhs } => {
                sync_expr(lhs, tys, 0);
                sync_expr(rhs, tys, 0);
            }
            AstStmtKind::VarDecl { init: Some(e), .. } => sync_expr(e, tys, 0),
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                sync_expr(cond, tys, 0);
                sync_stmts(then_body, tys, depth + 1);
                if let Some(eb) = else_body {
                    sync_stmts(eb, tys, depth + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                sync_expr(cond, tys, 0);
                sync_stmts(body, tys, depth + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    sync_stmts(core::slice::from_mut(i), tys, depth + 1);
                }
                if let Some(c) = cond {
                    sync_expr(c, tys, 0);
                }
                if let Some(st) = step {
                    sync_stmts(core::slice::from_mut(st), tys, depth + 1);
                }
                sync_stmts(body, tys, depth + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                sync_expr(selector, tys, 0);
                for a in arms {
                    sync_stmts(&mut a.body, tys, depth + 1);
                }
                if let Some(d) = default {
                    sync_stmts(d, tys, depth + 1);
                }
            }
            AstStmtKind::Block(b) => sync_stmts(b, tys, depth + 1),
            _ => {}
        }
    }
}

fn sync_expr(e: &mut AstExpr, tys: &FastMap<String, AstType>, depth: usize) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    match &mut e.kind {
        AstExprKind::Var(n) => {
            if let Some(decl_ty) = tys.get(n)
                && (decl_ty.is_ptr() != e.ty.is_ptr()
                    || matches!(decl_ty, AstType::Array { .. })
                        != matches!(e.ty, AstType::Array { .. }))
            {
                e.ty = decl_ty.clone();
            }
        }
        AstExprKind::Unary { arg, .. }
        | AstExprKind::Cast { expr: arg, .. }
        | AstExprKind::Member { base: arg, .. } => sync_expr(arg, tys, depth + 1),
        AstExprKind::Binary { lhs, rhs, .. } => {
            sync_expr(lhs, tys, depth + 1);
            sync_expr(rhs, tys, depth + 1);
        }
        AstExprKind::Index { base, index } => {
            sync_expr(base, tys, depth + 1);
            sync_expr(index, tys, depth + 1);
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            sync_expr(cond, tys, depth + 1);
            sync_expr(then_expr, tys, depth + 1);
            sync_expr(else_expr, tys, depth + 1);
        }
        AstExprKind::Call { callee, args, .. } => {
            sync_expr(callee, tys, depth + 1);
            for a in args {
                sync_expr(a, tys, depth + 1);
            }
        }
        _ => {}
    }
}

/// Fold 32-bit split add-with-carry high-word idioms produced on 32-bit ISAs (e.g. ARM `adds` +
/// `adc` on `uint64_t` values):
/// `(uint32_t)(a >> 32) + ((uint32_t)(b >> 32) + (uint8_t)((uint32_t)a + (uint32_t)b < (uint32_t)a))`
/// -> `(uint32_t)((a + b) >> 32)`.
pub(crate) fn try_fold_split_add64_hi(
    l: &AstExpr,
    r: &AstExpr,
    ty: &AstType,
    addr: Option<gndli_core::Address>,
) -> Option<AstExpr> {
    if ty.bit_width() != 32 {
        return None;
    }
    fn peel_hi32(e: &AstExpr) -> Option<&str> {
        let cur = match &e.kind {
            AstExprKind::Cast { target, expr } if target.bit_width() == 32 => expr.as_ref(),
            _ => e,
        };
        if let AstExprKind::Binary {
            op: AstBinaryOp::Shr,
            lhs,
            rhs,
        } = &cur.kind
            && matches!(rhs.kind, AstExprKind::IntLit(32))
            && let AstExprKind::Var(n) = &lhs.kind
            && matches!(
                lhs.ty,
                AstType::Int {
                    bits: 64,
                    signed: false
                }
            )
        {
            return Some(n.as_str());
        }
        None
    }
    fn peel_lo32(e: &AstExpr) -> Option<&str> {
        if let AstExprKind::Cast { target, expr } = &e.kind
            && matches!(
                target,
                AstType::Int {
                    bits: 32,
                    signed: false
                }
            )
            && let AstExprKind::Var(n) = &expr.kind
            && matches!(
                expr.ty,
                AstType::Int {
                    bits: 64,
                    signed: false
                }
            )
        {
            return Some(n.as_str());
        }
        None
    }
    fn match_carry32(e: &AstExpr) -> Option<(&str, &str)> {
        let mut cur = e;
        while let AstExprKind::Cast { expr, .. } = &cur.kind {
            cur = expr;
        }
        let AstExprKind::Binary {
            op: AstBinaryOp::Lt,
            lhs,
            rhs,
        } = &cur.kind
        else {
            return None;
        };
        let AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs: al,
            rhs: ar,
        } = &lhs.kind
        else {
            return None;
        };
        let a = peel_lo32(al)?;
        let b = peel_lo32(ar)?;
        let c = peel_lo32(rhs)?;
        if c == a || c == b { Some((a, b)) } else { None }
    }
    let mut terms: Vec<&AstExpr> = Vec::with_capacity(4);
    let mut stack = vec![l, r];
    while let Some(cur) = stack.pop() {
        if let AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs,
            rhs,
        } = &cur.kind
            && cur.ty.bit_width() == 32
            && terms.len() + stack.len() < 4
        {
            stack.push(lhs);
            stack.push(rhs);
        } else {
            terms.push(cur);
        }
    }
    if terms.len() != 3 {
        return None;
    }
    let mut his: Vec<&str> = Vec::new();
    let mut carry: Option<(&str, &str)> = None;
    for t in terms {
        if let Some(h) = peel_hi32(t) {
            his.push(h);
        } else if carry.is_none()
            && let Some(c) = match_carry32(t)
        {
            carry = Some(c);
        } else {
            return None;
        }
    }
    let (ca, cb) = carry?;
    if his.len() != 2 || !((his[0] == ca && his[1] == cb) || (his[0] == cb && his[1] == ca)) {
        return None;
    }
    let u64_ty = AstType::uint(64);
    let sum = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs: Box::new(AstExpr::var(ca.to_string(), u64_ty.clone(), addr)),
            rhs: Box::new(AstExpr::var(cb.to_string(), u64_ty.clone(), addr)),
        },
        u64_ty.clone(),
        addr,
    );
    let hi = AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Shr,
            lhs: Box::new(sum),
            rhs: Box::new(AstExpr::int_lit(32, 32, false, addr)),
        },
        u64_ty,
        addr,
    );
    let res = AstExpr::new(
        AstExprKind::Cast {
            target: AstType::uint(32),
            expr: Box::new(hi),
        },
        ty.clone(),
        addr,
    );
    Some(res)
}
