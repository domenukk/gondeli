// SPDX-License-Identifier: MIT OR Apache-2.0
//! Display-only dead stack-frame spill removal and extra local expression simplifications
//! invoked by [`crate::display_ptr_opt`].

use gndli_core::{FastMap, FastSet, ProgramView, new_fast_map, new_fast_set};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp,
    MAX_AST_DEPTH,
};
use crate::display_ptr_opt::{
    collect_env, collect_non_lhs_reads, count_non_lhs_reads, peel_non_narrow_casts,
};
use crate::display_refine::{for_each_child_expr, for_each_child_expr_mut, peel_casts, walk_stmts};

struct AlignTriplet<'a> {
    temp: &'a str,
    rhs: &'a AstExpr,
}

fn align_base_var(rhs: &AstExpr, ptr_bits: u16) -> Option<&str> {
    let AstExprKind::Binary {
        op: AstBinaryOp::BitAnd,
        lhs,
        rhs: rm,
    } = &peel_non_narrow_casts(rhs, ptr_bits, ptr_bits).kind
    else {
        return None;
    };
    let (ve, m) = match (&lhs.kind, &rm.kind) {
        (_, AstExprKind::IntLit(m)) => (lhs.as_ref(), *m),
        (AstExprKind::IntLit(m), _) => (rm.as_ref(), *m),
        _ => return None,
    };
    let full = gndli_ir::bit_mask(ptr_bits.clamp(32, 64));
    let inv = (!m) & full;
    if inv == 0 || inv > 0xfff || (inv & (inv + 1)) != 0 {
        return None;
    }
    let AstExprKind::Binary {
        op: AstBinaryOp::Add,
        lhs: al,
        rhs: ar,
    } = &peel_non_narrow_casts(ve, ptr_bits, ptr_bits).kind
    else {
        return None;
    };
    if let AstExprKind::Var(pn) = &peel_non_narrow_casts(al, ptr_bits, ptr_bits).kind
        && matches!(ar.kind, AstExprKind::IntLit(_))
    {
        Some(pn.as_str())
    } else {
        None
    }
}

fn var_has_ptr_width(name: &str, env: &FastMap<String, AstType>, ptr_bits: u16) -> bool {
    env.get(name).is_some_and(|t| {
        t.is_ptr() || (t.is_int_or_bool() && !t.is_ptr() && t.bit_width() >= ptr_bits)
    })
}

fn match_align_triplet<'a>(
    stmts: &'a [AstStmt],
    i: usize,
    addr_taken: &FastSet<String>,
    env: &FastMap<String, AstType>,
    def_counts: &FastMap<String, usize>,
    ptr_bits: u16,
) -> Option<AlignTriplet<'a>> {
    let (tn, rhs) = match &stmts[i].kind {
        AstStmtKind::Assign { lhs, rhs } => match &lhs.kind {
            AstExprKind::Var(tn)
                if !addr_taken.contains(tn) && var_has_ptr_width(tn, env, ptr_bits) =>
            {
                (tn.as_str(), rhs)
            }
            _ => return None,
        },
        AstStmtKind::VarDecl {
            var,
            init: Some(rhs),
        } if !addr_taken.contains(&var.name)
            && var_has_ptr_width(&var.name, env, ptr_bits)
            && def_counts.get(&var.name).copied().unwrap_or(0) == 1 =>
        {
            (var.name.as_str(), rhs)
        }
        _ => return None,
    };
    let pn = align_base_var(rhs, ptr_bits)?;
    if tn == pn {
        return None;
    }
    let AstStmtKind::Assign { lhs: ql, rhs: qr } = &stmts[i + 1].kind else {
        return None;
    };
    if !matches!(&ql.kind, AstExprKind::Var(qn) if qn != pn && qn != tn)
        || !matches!(&peel_non_narrow_casts(qr, ptr_bits, ptr_bits).kind, AstExprKind::Var(rn) if rn == pn)
    {
        return None;
    }
    let AstStmtKind::Assign { lhs: pl, rhs: pr } = &stmts[i + 2].kind else {
        return None;
    };
    if matches!(&pl.kind, AstExprKind::Var(rn) if rn == pn)
        && matches!(&peel_non_narrow_casts(pr, ptr_bits, ptr_bits).kind, AstExprKind::Var(rn) if rn == tn)
    {
        Some(AlignTriplet { temp: tn, rhs })
    } else {
        None
    }
}

struct TripletCfg<'a> {
    addr_taken: &'a FastSet<String>,
    env: &'a FastMap<String, AstType>,
    def_counts: &'a FastMap<String, usize>,
    ptr_bits: u16,
}

/// Forward adjacent `t = (p + k) & mask; q = p; p = (T *)t;` pointer-alignment triplets into
/// `q = p; p = (T *)((p + k) & mask);` whenever every read of `t` is safely satisfied without
/// deleting a `VarDecl` that is reassigned later or stripping narrowing casts.
pub(crate) fn inline_single_use_ptr_align(func: &mut AstFunc, ptr_bits: u16) {
    let mut read_counts: FastMap<String, usize> = new_fast_map();
    count_non_lhs_reads(&func.body, &mut read_counts, 0);
    let stats = crate::display_slots::collect_var_stats(func);
    let def_counts: FastMap<String, usize> =
        stats.iter().map(|(k, st)| (k.clone(), st.defs)).collect();
    let env = collect_env(func);
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let cfg = TripletCfg {
        addr_taken: &addr_taken,
        env: &env,
        def_counts: &def_counts,
        ptr_bits,
    };
    let mut triplet_counts: FastMap<String, usize> = new_fast_map();
    fn count_rec(
        stmts: &[AstStmt],
        cfg: &TripletCfg<'_>,
        out: &mut FastMap<String, usize>,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        for i in 0..stmts.len() {
            if i + 2 < stmts.len()
                && let Some(tr) = match_align_triplet(
                    stmts,
                    i,
                    cfg.addr_taken,
                    cfg.env,
                    cfg.def_counts,
                    cfg.ptr_bits,
                )
            {
                *out.entry(tr.temp.to_string()).or_insert(0) += 1;
            }
            match &stmts[i].kind {
                AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    count_rec(then_body, cfg, out, d + 1);
                    if let Some(eb) = else_body {
                        count_rec(eb, cfg, out, d + 1);
                    }
                }
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::For { body, .. }
                | AstStmtKind::Block(body) => count_rec(body, cfg, out, d + 1),
                AstStmtKind::Switch { arms, default, .. } => {
                    for a in arms {
                        count_rec(&a.body, cfg, out, d + 1);
                    }
                    if let Some(df) = default {
                        count_rec(df, cfg, out, d + 1);
                    }
                }
                _ => {}
            }
        }
    }
    count_rec(&func.body, &cfg, &mut triplet_counts, 0);
    // A triplet `t = align(p); q = p; p = (T *)t;` is also safe when `stmts[i+3..]` does not read
    // `t` and every non-triplet read of `t` in the function is preceded in the same straight-line
    // block by a non-triplet assignment to `t` (no label intervening), plus `t` is dead at the
    // end of the triplet (which terminates via `Goto`/`Return`/`Continue`/`Break`).
    let mut non_triplet_exposed = new_fast_set();
    fn check_exposed(
        stmts: &[AstStmt],
        cands: &FastMap<String, usize>,
        cfg: &TripletCfg<'_>,
        defined: &FastSet<String>,
        exposed: &mut FastSet<String>,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            exposed.extend(cands.keys().cloned());
            return;
        }
        fn scan_e(
            e: &AstExpr,
            cands: &FastMap<String, usize>,
            cur_def: &FastSet<String>,
            exposed: &mut FastSet<String>,
            d: usize,
        ) {
            if d > MAX_AST_DEPTH {
                exposed.extend(cands.keys().cloned());
                return;
            }
            if let AstExprKind::Var(n) = &e.kind
                && cands.contains_key(n)
                && !cur_def.contains(n)
            {
                exposed.insert(n.clone());
            }
            for_each_child_expr(e, &mut |c| scan_e(c, cands, cur_def, exposed, d + 1));
        }
        let mut cur_def = defined.clone();
        let mut skip_until = 0usize;
        for (i, s) in stmts.iter().enumerate() {
            if i < skip_until {
                continue;
            }
            if i + 2 < stmts.len()
                && let Some(tr) = match_align_triplet(
                    stmts,
                    i,
                    cfg.addr_taken,
                    cfg.env,
                    cfg.def_counts,
                    cfg.ptr_bits,
                )
            {
                // The triplet itself kills `tr.temp` from prior defs and reads only its own write.
                cur_def.remove(tr.temp);
                skip_until = i + 3;
                continue;
            }
            match &s.kind {
                AstStmtKind::Label(_) => cur_def.clear(),
                AstStmtKind::Assign { lhs, rhs } => {
                    if !matches!(lhs.kind, AstExprKind::Var(_)) {
                        scan_e(lhs, cands, &cur_def, exposed, 0);
                    }
                    scan_e(rhs, cands, &cur_def, exposed, 0);
                    if let AstExprKind::Var(n) = &lhs.kind
                        && cands.contains_key(n)
                    {
                        cur_def.insert(n.clone());
                    }
                }
                AstStmtKind::VarDecl { var, init } => {
                    if let Some(e) = init {
                        scan_e(e, cands, &cur_def, exposed, 0);
                    }
                    if cands.contains_key(&var.name) {
                        cur_def.insert(var.name.clone());
                    }
                }
                AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                    scan_e(e, cands, &cur_def, exposed, 0);
                }
                AstStmtKind::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    scan_e(cond, cands, &cur_def, exposed, 0);
                    check_exposed(then_body, cands, cfg, &cur_def, exposed, d + 1);
                    if let Some(eb) = else_body {
                        check_exposed(eb, cands, cfg, &cur_def, exposed, d + 1);
                    }
                    let empty = new_fast_set();
                    cur_def = empty;
                }
                AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                    let empty = new_fast_set();
                    scan_e(cond, cands, &empty, exposed, 0);
                    check_exposed(body, cands, cfg, &empty, exposed, d + 1);
                    cur_def.clear();
                }
                AstStmtKind::For {
                    init,
                    cond,
                    step,
                    body,
                } => {
                    let empty = new_fast_set();
                    if let Some(i) = init {
                        check_exposed(
                            core::slice::from_ref(i),
                            cands,
                            cfg,
                            &cur_def,
                            exposed,
                            d + 1,
                        );
                    }
                    if let Some(c) = cond {
                        scan_e(c, cands, &empty, exposed, 0);
                    }
                    if let Some(st) = step {
                        check_exposed(
                            core::slice::from_ref(st),
                            cands,
                            cfg,
                            &empty,
                            exposed,
                            d + 1,
                        );
                    }
                    check_exposed(body, cands, cfg, &empty, exposed, d + 1);
                    cur_def.clear();
                }
                AstStmtKind::Switch {
                    selector,
                    arms,
                    default,
                } => {
                    scan_e(selector, cands, &cur_def, exposed, 0);
                    let empty = new_fast_set();
                    for a in arms {
                        check_exposed(&a.body, cands, cfg, &empty, exposed, d + 1);
                    }
                    if let Some(df) = default {
                        check_exposed(df, cands, cfg, &empty, exposed, d + 1);
                    }
                    cur_def.clear();
                }
                AstStmtKind::Block(b) => {
                    check_exposed(b, cands, cfg, &cur_def, exposed, d + 1);
                    cur_def.clear();
                }
                _ => {}
            }
        }
    }
    let empty_def = new_fast_set();
    check_exposed(
        &func.body,
        &triplet_counts,
        &cfg,
        &empty_def,
        &mut non_triplet_exposed,
        0,
    );
    let safe_temps: FastSet<String> = triplet_counts
        .into_iter()
        .filter_map(|(tn, tc)| {
            (tc > 0
                && (read_counts.get(&tn).copied().unwrap_or(0) == tc
                    || !non_triplet_exposed.contains(&tn)))
            .then_some(tn)
        })
        .collect();
    if safe_temps.is_empty() {
        return;
    }
    fn rw(stmts: &mut Vec<AstStmt>, safe: &FastSet<String>, cfg: &TripletCfg<'_>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        let mut i = 0usize;
        while i + 2 < stmts.len() {
            if let Some(tr) = match_align_triplet(
                stmts,
                i,
                cfg.addr_taken,
                cfg.env,
                cfg.def_counts,
                cfg.ptr_bits,
            ) && safe.contains(tr.temp)
            {
                let align_rhs = tr.rhs.clone();
                if let AstStmtKind::Assign { lhs: pl, rhs: pr } = &mut stmts[i + 2].kind {
                    let target_ty = pl.ty.clone();
                    let origin = pr.origin_addr;
                    *pr = AstExpr::new(
                        AstExprKind::Cast {
                            target: target_ty.clone(),
                            expr: Box::new(align_rhs),
                        },
                        target_ty,
                        origin,
                    );
                }
                stmts.remove(i);
                continue;
            }
            i += 1;
        }
        for s in stmts {
            match &mut s.kind {
                AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    rw(then_body, safe, cfg, d + 1);
                    if let Some(eb) = else_body {
                        rw(eb, safe, cfg, d + 1);
                    }
                }
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::For { body, .. }
                | AstStmtKind::Block(body) => rw(body, safe, cfg, d + 1),
                AstStmtKind::Switch { arms, default, .. } => {
                    for a in arms {
                        rw(&mut a.body, safe, cfg, d + 1);
                    }
                    if let Some(df) = default {
                        rw(df, safe, cfg, d + 1);
                    }
                }
                _ => {}
            }
        }
    }
    rw(&mut func.body, &safe_temps, &cfg, 0);
}

fn deref_byte_width(deref_ty: &AstType, ptr_bytes: u64) -> Option<u64> {
    if deref_ty.is_ptr() {
        Some(ptr_bytes)
    } else if deref_ty.is_int_or_bool() || matches!(deref_ty, AstType::Float { .. }) {
        let b = deref_ty.bit_width();
        if b == 0 {
            None
        } else {
            Some(u64::from(b).div_ceil(8))
        }
    } else {
        None
    }
}

fn match_sf_const_off(e: &AstExpr, ptr_bits: u16) -> Option<u64> {
    let AstExprKind::Binary {
        op: AstBinaryOp::Add,
        lhs,
        rhs,
    } = &peel_non_narrow_casts(e, ptr_bits, ptr_bits).kind
    else {
        return None;
    };
    if matches!(&peel_non_narrow_casts(lhs, ptr_bits, ptr_bits).kind, AstExprKind::Var(n) if n == "stack_frame")
        && let AstExprKind::IntLit(k) = rhs.kind
        && let Ok(off) = u64::try_from(k)
    {
        Some(off)
    } else {
        None
    }
}

#[derive(Clone, Copy)]
struct ByteInterval {
    lo: u64,
    hi: u64,
}

impl ByteInterval {
    fn overlaps(self, other: Self) -> bool {
        self.lo < other.hi && other.lo < self.hi
    }
}

/// Drop unused `v = *p;`, `*p = pure_val;`, and `p = stack_frame + off;` dead-spill triplets when
/// `p` is a single-def pointer to a constant `stack_frame` offset with zero escapes/aliasing uses
/// anywhere in the function and no overlapping `[off, off + width)` byte interval with any other
/// `stack_frame` access. Fails closed if any `stack_frame` pointer (or derived alias) escapes into
/// a call, arithmetic offset, store value, or unknown-width dereference.
pub(crate) fn drop_dead_stack_frame_spills(func: &mut AstFunc, ptr_bytes: u64) {
    if !func.locals.iter().any(|v| v.name == "stack_frame") {
        return;
    }
    let ptr_bits = (ptr_bytes.clamp(4, 8) * 8) as u16;
    let stats = crate::display_slots::collect_var_stats(func);
    let mut ptr_off: FastMap<String, u64> = new_fast_map();
    walk_stmts(&func.body, 0, &mut |s| {
        if let AstStmtKind::VarDecl { var, init: Some(e) } = &s.kind
            && stats
                .get(&var.name)
                .is_some_and(|st| !st.is_param && !st.addr_taken && st.defs == 1)
            && let Some(off) = match_sf_const_off(e, ptr_bits)
        {
            ptr_off.insert(var.name.clone(), off);
        }
    });
    if ptr_off.is_empty() {
        return;
    }
    // Check EVERY occurrence of `stack_frame` outside the `ptr_off` initializers: only direct
    // scalar/pointer dereferences `*(T *)(stack_frame + const_off)` are allowed; any other use
    // (bare var, call arg, extra offset, escape into another var) fails closed for the function.
    struct SfScan {
        direct_intervals: Vec<ByteInterval>,
        p_intervals: FastMap<String, ByteInterval>,
        p_live: FastSet<String>,
        escaped: bool,
    }
    let mut scan = SfScan {
        direct_intervals: Vec::new(),
        p_intervals: new_fast_map(),
        p_live: new_fast_set(),
        escaped: false,
    };
    let mut reads = new_fast_set();
    collect_non_lhs_reads(&func.body, &mut reads, 0);

    fn record_p_width(scan: &mut SfScan, pn: &str, off: u64, deref_ty: &AstType, ptr_bytes: u64) {
        let Some(w) = deref_byte_width(deref_ty, ptr_bytes) else {
            scan.escaped = true;
            return;
        };
        let Some(hi) = off.checked_add(w) else {
            scan.escaped = true;
            return;
        };
        let iv = ByteInterval { lo: off, hi };
        scan.p_intervals
            .entry(pn.to_string())
            .and_modify(|cur| {
                cur.lo = cur.lo.min(iv.lo);
                cur.hi = cur.hi.max(iv.hi);
            })
            .or_insert(iv);
    }

    fn scan_expr(
        e: &AstExpr,
        ptr_off: &FastMap<String, u64>,
        ptr_bytes: u64,
        ptr_bits: u16,
        scan: &mut SfScan,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH || scan.escaped {
            scan.escaped = true;
            return;
        }
        if let AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg,
        } = &e.kind
        {
            let inner = peel_non_narrow_casts(arg, ptr_bits, ptr_bits);
            if let AstExprKind::Var(pn) = &inner.kind
                && let Some(&off) = ptr_off.get(pn)
            {
                record_p_width(scan, pn, off, &e.ty, ptr_bytes);
                scan.p_live.insert(pn.clone());
                return;
            }
            if let Some(off) = match_sf_const_off(arg, ptr_bits) {
                if let Some(w) = deref_byte_width(&e.ty, ptr_bytes)
                    && let Some(hi) = off.checked_add(w)
                {
                    scan.direct_intervals.push(ByteInterval { lo: off, hi });
                } else {
                    scan.escaped = true;
                }
                return;
            }
        }
        if let AstExprKind::Var(n) = &e.kind
            && (n == "stack_frame" || ptr_off.contains_key(n))
        {
            // Any non-direct-deref use of `stack_frame` or any `ptr_off` alias can escape or alias.
            scan.escaped = true;
            return;
        }
        for_each_child_expr(e, &mut |c| {
            scan_expr(c, ptr_off, ptr_bytes, ptr_bits, scan, d + 1);
        });
    }

    struct ScanCfg<'a> {
        ptr_off: &'a FastMap<String, u64>,
        reads: &'a FastSet<String>,
        ptr_bytes: u64,
        ptr_bits: u16,
    }

    fn scan_stmts(stmts: &[AstStmt], cfg: &ScanCfg<'_>, scan: &mut SfScan, d: usize) {
        if d > MAX_AST_DEPTH || scan.escaped {
            scan.escaped = true;
            return;
        }
        for s in stmts {
            if scan.escaped {
                return;
            }
            match &s.kind {
                AstStmtKind::VarDecl { var, init: Some(e) } => {
                    if cfg.ptr_off.contains_key(&var.name) {
                        continue;
                    }
                    // Unused dead load `let v = *p;` where `v` has 0 reads.
                    if !cfg.reads.contains(&var.name) {
                        let deref = peel_casts(e);
                        if let AstExprKind::Unary {
                            op: AstUnaryOp::Deref,
                            arg,
                        } = &deref.kind
                            && let AstExprKind::Var(pn) =
                                &peel_non_narrow_casts(arg, cfg.ptr_bits, cfg.ptr_bits).kind
                            && let Some(&off) = cfg.ptr_off.get(pn)
                        {
                            record_p_width(scan, pn, off, &deref.ty, cfg.ptr_bytes);
                            continue;
                        }
                    }
                    scan_expr(e, cfg.ptr_off, cfg.ptr_bytes, cfg.ptr_bits, scan, 0);
                }
                AstStmtKind::Assign { lhs, rhs } => {
                    if let AstExprKind::Unary {
                        op: AstUnaryOp::Deref,
                        arg,
                    } = &peel_non_narrow_casts(lhs, cfg.ptr_bits, cfg.ptr_bits).kind
                        && let AstExprKind::Var(pn) =
                            &peel_non_narrow_casts(arg, cfg.ptr_bits, cfg.ptr_bits).kind
                        && let Some(&off) = cfg.ptr_off.get(pn)
                    {
                        record_p_width(scan, pn, off, &lhs.ty, cfg.ptr_bytes);
                        if !rhs.is_pure() {
                            scan.p_live.insert(pn.clone());
                        }
                        scan_expr(rhs, cfg.ptr_off, cfg.ptr_bytes, cfg.ptr_bits, scan, 0);
                        continue;
                    }
                    scan_expr(lhs, cfg.ptr_off, cfg.ptr_bytes, cfg.ptr_bits, scan, 0);
                    scan_expr(rhs, cfg.ptr_off, cfg.ptr_bytes, cfg.ptr_bits, scan, 0);
                }
                AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                    scan_expr(e, cfg.ptr_off, cfg.ptr_bytes, cfg.ptr_bits, scan, 0);
                }
                AstStmtKind::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    scan_expr(cond, cfg.ptr_off, cfg.ptr_bytes, cfg.ptr_bits, scan, 0);
                    scan_stmts(then_body, cfg, scan, d + 1);
                    if let Some(eb) = else_body {
                        scan_stmts(eb, cfg, scan, d + 1);
                    }
                }
                AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                    scan_expr(cond, cfg.ptr_off, cfg.ptr_bytes, cfg.ptr_bits, scan, 0);
                    scan_stmts(body, cfg, scan, d + 1);
                }
                AstStmtKind::For {
                    init,
                    cond,
                    step,
                    body,
                } => {
                    if let Some(i) = init {
                        scan_stmts(core::slice::from_ref(i), cfg, scan, d + 1);
                    }
                    if let Some(c) = cond {
                        scan_expr(c, cfg.ptr_off, cfg.ptr_bytes, cfg.ptr_bits, scan, 0);
                    }
                    if let Some(st) = step {
                        scan_stmts(core::slice::from_ref(st), cfg, scan, d + 1);
                    }
                    scan_stmts(body, cfg, scan, d + 1);
                }
                AstStmtKind::Switch {
                    selector,
                    arms,
                    default,
                } => {
                    scan_expr(selector, cfg.ptr_off, cfg.ptr_bytes, cfg.ptr_bits, scan, 0);
                    for a in arms {
                        scan_stmts(&a.body, cfg, scan, d + 1);
                    }
                    if let Some(df) = default {
                        scan_stmts(df, cfg, scan, d + 1);
                    }
                }
                AstStmtKind::Block(b) => scan_stmts(b, cfg, scan, d + 1),
                _ => {}
            }
        }
    }
    let cfg = ScanCfg {
        ptr_off: &ptr_off,
        reads: &reads,
        ptr_bytes,
        ptr_bits,
    };
    scan_stmts(&func.body, &cfg, &mut scan, 0);
    if scan.escaped {
        return;
    }
    let mut off_counts: FastMap<u64, usize> = new_fast_map();
    for &off in ptr_off.values() {
        *off_counts.entry(off).or_insert(0) += 1;
    }
    let dead_ptrs: FastSet<String> = ptr_off
        .iter()
        .filter_map(|(pn, &off)| {
            if scan.p_live.contains(pn) || off_counts.get(&off).copied().unwrap_or(0) != 1 {
                return None;
            }
            let iv = scan.p_intervals.get(pn).copied().unwrap_or(ByteInterval {
                lo: off,
                hi: off.checked_add(ptr_bytes)?,
            });
            if scan.direct_intervals.iter().any(|&d| iv.overlaps(d)) {
                return None;
            }
            let overlaps_other = scan
                .p_intervals
                .iter()
                .any(|(other, &oiv)| other != pn && iv.overlaps(oiv));
            if overlaps_other {
                return None;
            }
            Some(pn.clone())
        })
        .collect();
    if dead_ptrs.is_empty() {
        return;
    }
    fn remove_dead_spill_stmts(
        stmts: &mut Vec<AstStmt>,
        dead: &FastSet<String>,
        ptr_bits: u16,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        stmts.retain(|s| match &s.kind {
            AstStmtKind::VarDecl { var, .. } if dead.contains(&var.name) => false,
            AstStmtKind::VarDecl { init: Some(e), .. } => {
                !matches!(
                    &peel_casts(e).kind,
                    AstExprKind::Unary {
                        op: AstUnaryOp::Deref,
                        arg,
                    } if matches!(&peel_non_narrow_casts(arg, ptr_bits, ptr_bits).kind, AstExprKind::Var(pn) if dead.contains(pn))
                )
            }
            AstStmtKind::Assign { lhs, .. } => {
                !matches!(
                    &peel_non_narrow_casts(lhs, ptr_bits, ptr_bits).kind,
                    AstExprKind::Unary {
                        op: AstUnaryOp::Deref,
                        arg,
                    } if matches!(&peel_non_narrow_casts(arg, ptr_bits, ptr_bits).kind, AstExprKind::Var(pn) if dead.contains(pn))
                )
            }
            _ => true,
        });
        for s in stmts {
            match &mut s.kind {
                AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    remove_dead_spill_stmts(then_body, dead, ptr_bits, d + 1);
                    if let Some(eb) = else_body {
                        remove_dead_spill_stmts(eb, dead, ptr_bits, d + 1);
                    }
                }
                AstStmtKind::While { body, .. }
                | AstStmtKind::DoWhile { body, .. }
                | AstStmtKind::For { body, .. }
                | AstStmtKind::Block(body) => remove_dead_spill_stmts(body, dead, ptr_bits, d + 1),
                AstStmtKind::Switch { arms, default, .. } => {
                    for a in arms {
                        remove_dead_spill_stmts(&mut a.body, dead, ptr_bits, d + 1);
                    }
                    if let Some(df) = default {
                        remove_dead_spill_stmts(df, dead, ptr_bits, d + 1);
                    }
                }
                _ => {}
            }
        }
    }
    remove_dead_spill_stmts(&mut func.body, &dead_ptrs, ptr_bits, 0);
}

/// Extra local expression cleanups:
/// - `!(a == b)` -> `a != b` (and `!=`, `<`, `<=`, `>`, `>=` for non-float operands).
/// - `(x >> 31) & 1` on `u32` -> `(int32_t)x < 0` in boolean context (and `>> 63` on `u64`).
/// - `(T *)(uint{ptr_bits})arr[i]` -> `arr[i]` when `arr[i]`'s true element type is `T *`.
pub(crate) fn simplify_extra_display_exprs(func: &mut AstFunc, view: &ProgramView) {
    let ptr_bits = view
        .default_space()
        .map_or(64u16, |s| u16::from(s.addr_bytes.max(1)) * 8);
    let env = collect_env(func);
    fn rw_e(
        e: &mut AstExpr,
        in_bool: bool,
        env: &FastMap<String, AstType>,
        ptr_bits: u16,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        match &mut e.kind {
            AstExprKind::Unary {
                op: AstUnaryOp::LogNot,
                arg,
            } => rw_e(arg, true, env, ptr_bits, d + 1),
            AstExprKind::Binary {
                op: AstBinaryOp::LogAnd | AstBinaryOp::LogOr,
                lhs,
                rhs,
            } => {
                rw_e(lhs, true, env, ptr_bits, d + 1);
                rw_e(rhs, true, env, ptr_bits, d + 1);
            }
            _ => for_each_child_expr_mut(e, &mut |c| rw_e(c, false, env, ptr_bits, d + 1)),
        }
        let origin = e.origin_addr;
        // 1. `!(a cmp b)` -> `a flipped_cmp b` (non-float only, preserving NaN semantics).
        if let AstExprKind::Unary {
            op: AstUnaryOp::LogNot,
            arg,
        } = &e.kind
            && let AstExprKind::Binary { op, lhs, rhs } = &arg.kind
            && !matches!(
                match &lhs.kind {
                    AstExprKind::Var(n) => env.get(n).unwrap_or(&lhs.ty),
                    _ => &lhs.ty,
                },
                AstType::Float { .. }
            )
            && !matches!(
                match &rhs.kind {
                    AstExprKind::Var(n) => env.get(n).unwrap_or(&rhs.ty),
                    _ => &rhs.ty,
                },
                AstType::Float { .. }
            )
        {
            let flipped = match op {
                AstBinaryOp::Eq => Some(AstBinaryOp::Ne),
                AstBinaryOp::Ne => Some(AstBinaryOp::Eq),
                AstBinaryOp::Lt => Some(AstBinaryOp::Ge),
                AstBinaryOp::Le => Some(AstBinaryOp::Gt),
                AstBinaryOp::Gt => Some(AstBinaryOp::Le),
                AstBinaryOp::Ge => Some(AstBinaryOp::Lt),
                _ => None,
            };
            if let Some(fop) = flipped {
                *e = AstExpr::new(
                    AstExprKind::Binary {
                        op: fop,
                        lhs: lhs.clone(),
                        rhs: rhs.clone(),
                    },
                    AstType::Bool,
                    origin,
                );
                return;
            }
        }
        // 2. Boolean `(x >> (w - 1)) & 1` -> `(int{w}_t)x < 0` for `w in {32, 64}`.
        if in_bool
            && let AstExprKind::Binary {
                op: AstBinaryOp::BitAnd,
                lhs,
                rhs,
            } = &e.kind
            && matches!(rhs.kind, AstExprKind::IntLit(1))
            && let AstExprKind::Binary {
                op: AstBinaryOp::Shr,
                lhs: sl,
                rhs: sr,
            } = &lhs.kind
            && let AstExprKind::IntLit(k) = sr.kind
            && (k == 31 || k == 63)
        {
            let w = (k + 1) as u16;
            let sl_ty = match &sl.kind {
                AstExprKind::Var(n) => env.get(n).cloned().unwrap_or_else(|| sl.ty.clone()),
                _ => sl.ty.clone(),
            };
            if matches!(sl_ty, AstType::Int { bits, signed: false } | AstType::Unknown { bits } if bits == w)
            {
                let sty = AstType::sint(w);
                *e = AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::Lt,
                        lhs: Box::new(AstExpr::new(
                            AstExprKind::Cast {
                                target: sty.clone(),
                                expr: sl.clone(),
                            },
                            sty,
                            origin,
                        )),
                        rhs: Box::new(AstExpr::int_lit(0, w, true, origin)),
                    },
                    AstType::Bool,
                    origin,
                );
                return;
            }
        }
        // 3. `(T *)(uint{ptr_bits})arr[i]` -> `(T *)arr[i]` (or `arr[i]` if matching `T`).
        if let AstExprKind::Cast { target, expr: inn } = &e.kind
            && target.is_ptr()
            && let AstExprKind::Cast {
                target: mid,
                expr: sub,
            } = &inn.kind
            && mid.is_int_or_bool()
            && !mid.is_ptr()
            && mid.bit_width() >= ptr_bits
            && let AstExprKind::Index { base, .. } = &sub.kind
        {
            let bty = match &base.kind {
                AstExprKind::Var(n) => env.get(n).cloned().unwrap_or_else(|| base.ty.clone()),
                _ => base.ty.clone(),
            };
            let elem_ty = match bty {
                AstType::Ptr { pointee, .. } | AstType::Array { elem: pointee, .. } => {
                    Some(*pointee)
                }
                _ => None,
            };
            if let Some(et) = elem_ty
                && et.is_ptr()
            {
                let mut fixed = (**sub).clone();
                fixed.ty = et.clone();
                *e = if et == *target {
                    fixed
                } else {
                    AstExpr::new(
                        AstExprKind::Cast {
                            target: target.clone(),
                            expr: Box::new(fixed),
                        },
                        target.clone(),
                        origin,
                    )
                };
            }
        }
    }
    fn rw_s(stmts: &mut [AstStmt], env: &FastMap<String, AstType>, ptr_bits: u16, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        for s in stmts {
            match &mut s.kind {
                AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                    rw_e(e, false, env, ptr_bits, 0);
                }
                AstStmtKind::Assign { lhs, rhs } => {
                    rw_e(lhs, false, env, ptr_bits, 0);
                    rw_e(rhs, false, env, ptr_bits, 0);
                }
                AstStmtKind::VarDecl { init: Some(e), .. } => {
                    rw_e(e, false, env, ptr_bits, 0);
                }
                AstStmtKind::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    rw_e(cond, true, env, ptr_bits, 0);
                    rw_s(then_body, env, ptr_bits, d + 1);
                    if let Some(eb) = else_body {
                        rw_s(eb, env, ptr_bits, d + 1);
                    }
                }
                AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                    rw_e(cond, true, env, ptr_bits, 0);
                    rw_s(body, env, ptr_bits, d + 1);
                }
                AstStmtKind::For {
                    init,
                    cond,
                    step,
                    body,
                } => {
                    if let Some(i) = init {
                        rw_s(core::slice::from_mut(i), env, ptr_bits, d + 1);
                    }
                    if let Some(c) = cond {
                        rw_e(c, true, env, ptr_bits, 0);
                    }
                    if let Some(st) = step {
                        rw_s(core::slice::from_mut(st), env, ptr_bits, d + 1);
                    }
                    rw_s(body, env, ptr_bits, d + 1);
                }
                AstStmtKind::Switch {
                    selector,
                    arms,
                    default,
                } => {
                    rw_e(selector, false, env, ptr_bits, 0);
                    for a in arms {
                        rw_s(&mut a.body, env, ptr_bits, d + 1);
                    }
                    if let Some(df) = default {
                        rw_s(df, env, ptr_bits, d + 1);
                    }
                }
                AstStmtKind::Block(b) => rw_s(b, env, ptr_bits, d + 1),
                _ => {}
            }
        }
    }
    rw_s(&mut func.body, &env, ptr_bits, 0);
}
