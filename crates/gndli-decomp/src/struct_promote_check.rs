// SPDX-License-Identifier: MIT OR Apache-2.0
//! Cursor layout inference and retype-safety helpers for [`crate::struct_promote`].

use gndli_core::{FastMap, FastSet, TypeDef, TypeId, TypeStore, new_fast_map};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstStmt, AstStmtKind, AstType, AstUnaryOp, MAX_AST_DEPTH,
};
use crate::lower_fields::find_nested_struct_field;
use crate::struct_promote::{match_var_byte_off, peel, struct_ptr_info};

/// Rewrite `(T *)(p + off)` or a pointer-typed `p + off` into `p->arr` or `&p->field` when `p`
/// is an active struct cursor and `off` lands on a compatible array or scalar/pointer field.
pub(crate) fn try_ptr_field_addr(
    expr: &AstExpr,
    expected_ty: &AstType,
    cursors: &FastMap<String, (TypeId, u64, bool)>,
    store: &TypeStore,
    promoted: &mut FastSet<String>,
) -> Option<AstExpr> {
    let AstType::Ptr { pointee, .. } = expected_ty else {
        return None;
    };
    let (cname, off) = match_var_byte_off(expr)?;
    let &(tid, struct_sz, is_const) = cursors.get(cname)?;
    if off >= struct_sz {
        return None;
    }
    let origin = expr.origin_addr;
    let sty = crate::display_refine::display_struct_ast_type(store, tid);
    let pty = if is_const {
        AstType::const_ptr(sty)
    } else {
        AstType::ptr(sty)
    };
    let base = AstExpr::var(cname.to_string(), pty, origin);
    let same_ty_or_w = |a: &AstType, b: &AstType| {
        crate::print_c_fmt::format_c_type(a) == crate::print_c_fmt::format_c_type(b)
            || (a.is_ptr() && b.is_ptr())
            || matches!(
                (a, b),
                (AstType::Int { bits: x, .. }, AstType::Int { bits: y, .. }) if x == y
            )
    };
    let rtid = store.resolve_typedefs(tid).unwrap_or(tid);
    if let Some(TypeDef::Struct { fields, .. }) = store.get(rtid) {
        for f in fields {
            if f.offset != off || f.name.is_empty() {
                continue;
            }
            let fr = store.resolve_typedefs(f.ty).unwrap_or(f.ty);
            if let Some(TypeDef::Array { elem, .. }) = store.get(fr)
                && same_ty_or_w(pointee, &crate::export_types::type_id_to_ast(store, *elem))
            {
                promoted.insert(cname.to_string());
                return Some(crate::lower_fields::make_member_expr(
                    base,
                    crate::ast::sanitize_c_ident(&f.name, "field"),
                    true,
                    expected_ty.clone(),
                    origin,
                ));
            }
        }
    }
    let sz = u32::from(pointee.bit_width() / 8);
    if off > 0
        && sz > 0
        && let Some((chain, fty)) = find_nested_struct_field(store, tid, off, sz, 0)
        && same_ty_or_w(pointee, &fty)
    {
        promoted.insert(cname.to_string());
        let mem = crate::lower_fields::build_member_chain(base, &chain, &fty, pointee, origin);
        return Some(AstExpr::new(
            AstExprKind::Unary {
                op: AstUnaryOp::AddrOf,
                arg: Box::new(mem),
            },
            AstType::ptr(fty),
            origin,
        ));
    }
    None
}

/// Propagate cursor types across 1-hop step aliases (`tmp = base + stride; base = tmp;`) and
/// self-referential struct pointer-field loads (`next = *(T **)(cur + off); cur = next;`), plus
/// biased interior struct cursors (`cur = base + bias; cur += stride;`).
pub(crate) fn collect_step_aliases(stmts: &[AstStmt]) -> FastMap<String, (String, u64)> {
    let mut defs: FastMap<String, usize> = new_fast_map();
    let mut out = new_fast_map();
    crate::display_refine::walk_stmts(stmts, 0, &mut |s| {
        let (n, rhs) = match &s.kind {
            AstStmtKind::VarDecl { var, init: Some(e) } => (var.name.as_str(), e),
            AstStmtKind::Assign { lhs, rhs } => match &lhs.kind {
                AstExprKind::Var(n) => (n.as_str(), rhs),
                _ => return,
            },
            _ => return,
        };
        *defs.entry(n.to_string()).or_insert(0) += 1;
        if let Some((b, off)) = match_var_byte_off(rhs)
            && b != n
            && off >= 4
        {
            out.entry(n.to_string()).or_insert((b.to_string(), off));
        }
    });
    out.retain(|k, _| defs.get(k).copied().unwrap_or(0) == 1);
    out
}

/// Promote self-referential pointer-field loads (`v = *(T **)(cur + next_off)`) when `cur` is a
/// cursor of struct `S` and `S` has a pointer-to-`S` field at `next_off`.
pub(crate) fn propagate_self_ref_cursors(
    stmts: &[AstStmt],
    store: &TypeStore,
    cursors: &mut FastMap<String, (TypeId, u64, bool)>,
    invalid: &FastSet<String>,
    ptr_bits: u16,
) {
    struct CursorCand {
        name: String,
        tid: TypeId,
        sz: u64,
        is_const: bool,
    }
    const MAX_PROP_ITERS: usize = 32;
    let mut converged = false;
    for _ in 0..MAX_PROP_ITERS {
        let mut added: Vec<CursorCand> = Vec::new();
        crate::display_refine::walk_stmts(stmts, 0, &mut |s| {
            let (n, rhs) = match &s.kind {
                AstStmtKind::VarDecl { var, init: Some(e) } => (var.name.as_str(), e),
                AstStmtKind::Assign { lhs, rhs } => match &lhs.kind {
                    AstExprKind::Var(n) => (n.as_str(), rhs),
                    _ => return,
                },
                _ => return,
            };
            if invalid.contains(n) {
                return;
            }
            let p = crate::display_ptr_opt::peel_non_narrow_casts(rhs, ptr_bits, ptr_bits);
            let found = if let AstExprKind::Var(src) = &p.kind
                && let Some(&(tid, sz, is_const)) = cursors.get(src)
            {
                Some((tid, sz, is_const))
            } else if matches!(p.kind, AstExprKind::Member { .. })
                && let Some((tid, sz)) = struct_ptr_info(&p.ty, store)
            {
                Some((tid, sz, matches!(p.ty, AstType::Ptr { is_const: true, .. })))
            } else if let AstExprKind::Unary {
                op: AstUnaryOp::Deref,
                arg,
            } = &p.kind
                && (p.ty.is_ptr() || (p.ty.is_int_or_bool() && p.ty.bit_width() == ptr_bits))
                && let Some((cname, off)) =
                    crate::struct_promote_retype::match_var_byte_off_wide(arg, ptr_bits)
                && let Some(&(tid, sz, is_const)) = cursors.get(cname)
                && let Some(TypeDef::Struct { fields, .. }) = store.get(tid)
                && fields.iter().any(|f| {
                    f.offset == off
                        && matches!(
                            store.get(store.resolve_typedefs(f.ty).unwrap_or(f.ty)),
                            Some(TypeDef::Pointer { pointee, .. })
                                if store.resolve_typedefs(*pointee).unwrap_or(*pointee) == tid
                        )
                })
            {
                Some((tid, sz, is_const))
            } else {
                None
            };
            if let Some((tid, sz, is_const)) = found {
                let needs_update = match cursors.get(n) {
                    None => true,
                    Some(&(ct, _, cc)) => ct == tid && is_const && !cc,
                };
                if needs_update {
                    added.push(CursorCand {
                        name: n.to_string(),
                        tid,
                        sz,
                        is_const,
                    });
                }
            }
        });
        if added.is_empty() {
            converged = true;
            break;
        }
        for c in added {
            cursors
                .entry(c.name)
                .and_modify(|entry| {
                    if entry.0 == c.tid {
                        entry.2 |= c.is_const;
                    }
                })
                .or_insert((c.tid, c.sz, c.is_const));
        }
    }
    if !converged {
        for entry in cursors.values_mut() {
            entry.2 = true;
        }
    }
}

pub(crate) fn infer_global_struct_cursors(
    stmts: &[AstStmt],
    store: &TypeStore,
    cursors: &mut FastMap<String, (TypeId, u64, bool)>,
    invalid: &FastSet<String>,
) {
    #[derive(Default)]
    struct Obs {
        from_global: bool,
        strides: FastSet<u64>,
        reads: FastSet<(u64, u32)>,
    }
    fn walk_e(e: &AstExpr, obs: &mut FastMap<String, Obs>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        match &e.kind {
            AstExprKind::Unary {
                op: AstUnaryOp::Deref,
                arg,
            } => {
                if let Some((cn, off)) = match_var_byte_off(arg) {
                    let sz = u32::from(e.ty.bit_width() / 8);
                    if sz > 0 {
                        obs.entry(cn.to_string())
                            .or_default()
                            .reads
                            .insert((off, sz));
                    }
                }
                walk_e(arg, obs, d + 1);
            }
            AstExprKind::Unary { arg, .. }
            | AstExprKind::Cast { expr: arg, .. }
            | AstExprKind::Member { base: arg, .. } => walk_e(arg, obs, d + 1),
            AstExprKind::Binary { lhs, rhs, .. }
            | AstExprKind::Index {
                base: lhs,
                index: rhs,
            } => {
                walk_e(lhs, obs, d + 1);
                walk_e(rhs, obs, d + 1);
            }
            AstExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                walk_e(cond, obs, d + 1);
                walk_e(then_expr, obs, d + 1);
                walk_e(else_expr, obs, d + 1);
            }
            AstExprKind::Call { callee, args, .. } => {
                walk_e(callee, obs, d + 1);
                for a in args {
                    walk_e(a, obs, d + 1);
                }
            }
            _ => {}
        }
    }
    fn walk_s(stmts: &[AstStmt], obs: &mut FastMap<String, Obs>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        for s in stmts {
            match &s.kind {
                AstStmtKind::VarDecl { var, init: Some(e) } => {
                    if matches!(peel(e).kind, AstExprKind::Global { .. }) {
                        obs.entry(var.name.clone()).or_default().from_global = true;
                    }
                    walk_e(e, obs, 0);
                }
                AstStmtKind::Assign { lhs, rhs } => {
                    if let AstExprKind::Var(n) = &lhs.kind {
                        if matches!(peel(rhs).kind, AstExprKind::Global { .. }) {
                            obs.entry(n.clone()).or_default().from_global = true;
                        } else if let Some((b, off)) = match_var_byte_off(rhs)
                            && b == n
                            && off >= 8
                        {
                            obs.entry(n.clone()).or_default().strides.insert(off);
                        }
                    }
                    walk_e(lhs, obs, 0);
                    walk_e(rhs, obs, 0);
                }
                AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => walk_e(e, obs, 0),
                AstStmtKind::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    walk_e(cond, obs, 0);
                    walk_s(then_body, obs, d + 1);
                    if let Some(eb) = else_body {
                        walk_s(eb, obs, d + 1);
                    }
                }
                AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                    walk_e(cond, obs, 0);
                    walk_s(body, obs, d + 1);
                }
                AstStmtKind::For {
                    init,
                    cond,
                    step,
                    body,
                } => {
                    if let Some(i) = init {
                        walk_s(core::slice::from_ref(i), obs, d + 1);
                    }
                    if let Some(c) = cond {
                        walk_e(c, obs, 0);
                    }
                    if let Some(st) = step {
                        walk_s(core::slice::from_ref(st), obs, d + 1);
                    }
                    walk_s(body, obs, d + 1);
                }
                AstStmtKind::Switch {
                    selector,
                    arms,
                    default,
                } => {
                    walk_e(selector, obs, 0);
                    for a in arms {
                        walk_s(&a.body, obs, d + 1);
                    }
                    if let Some(df) = default {
                        walk_s(df, obs, d + 1);
                    }
                }
                AstStmtKind::Block(b) => walk_s(b, obs, d + 1),
                _ => {}
            }
        }
    }
    let step_aliases = collect_step_aliases(stmts);
    let mut obs = new_fast_map();
    walk_s(stmts, &mut obs, 0);
    // Also record 1-hop step strides (`tmp = base + stride; ... base = tmp;`).
    crate::display_refine::walk_stmts(stmts, 0, &mut |s| {
        if let AstStmtKind::Assign { lhs, rhs } = &s.kind
            && let AstExprKind::Var(n) = &lhs.kind
            && let AstExprKind::Var(tmp) = &peel(rhs).kind
            && let Some((base, off)) = step_aliases.get(tmp)
            && base == n
            && *off >= 8
        {
            obs.entry(n.clone()).or_default().strides.insert(*off);
        }
    });
    let structs: Vec<(TypeId, u64)> = store
        .iter()
        .filter_map(|(tid, def)| {
            let TypeDef::Struct { name, fields, .. } = def else {
                return None;
            };
            if fields.is_empty()
                || (!name.is_empty() && crate::lower_fields::is_system_struct_name(name))
            {
                return None;
            }
            if name.is_empty() {
                if let Some(a) = crate::export_types::typedef_alias_for_anon(store, tid)
                    && crate::lower_fields::is_system_struct_name(&a)
                {
                    return None;
                }
                // Allow anonymous user structs when every field is named (e.g. `static const struct { ... } cases[]`).
                if fields
                    .iter()
                    .any(|f| f.name.is_empty() || f.name.starts_with('_'))
                {
                    return None;
                }
            }
            let Ok(Some(sz)) = store.size_of(tid) else {
                return None;
            };
            (sz >= 8).then_some((tid, sz))
        })
        .collect();
    for (name, o) in obs {
        if !o.from_global
            || invalid.contains(&name)
            || cursors.contains_key(&name)
            || o.strides.len() != 1
            || o.reads.len() < 2
        {
            continue;
        }
        let stride = *o.strides.iter().next().unwrap_or(&0);
        let mut matched: Option<TypeId> = None;
        let mut ambiguous = false;
        for &(tid, sz) in &structs {
            if sz != stride {
                continue;
            }
            if o.reads
                .iter()
                .all(|&(ro, rsz)| find_nested_struct_field(store, tid, ro, rsz, 0).is_some())
            {
                if matched.is_some() {
                    ambiguous = true;
                    break;
                }
                matched = Some(tid);
            }
        }
        if !ambiguous && let Some(tid) = matched {
            cursors.insert(name, (tid, stride, true));
        }
    }
    // Also infer biased interior global struct cursors (`cur = global + bias; cur += stride;`)
    // and direct anonymous-struct array pointers initialized from a `Global`.
}

/// Promote negative-offset reads/writes on struct array cursors (`*(cursor - 8)` -> `cursor[-1].next`)
/// and biased interior struct cursors (`var_1 = table + 4` with `bias = 4, stride = 8`, or
/// `var_46 = &arr[0].samples` with `bias = 20, stride = 28`).
pub(crate) fn promote_biased_and_neg_cursors(
    func: &mut crate::ast::AstFunc,
    cursors: &FastMap<String, (TypeId, u64, bool)>,
    store: &TypeStore,
    is_little_endian: bool,
    promoted: &mut FastSet<String>,
) {
    struct Biased {
        tid: TypeId,
        sz: u64,
        bias: u64,
        is_const: bool,
    }
    let addr_taken = crate::ast_simplify::collect_addr_taken(&func.body);
    let mut env: FastMap<String, AstType> = new_fast_map();
    for v in func.params.iter().chain(func.locals.iter()) {
        env.insert(v.name.clone(), v.ty.clone());
    }
    crate::display_refine::walk_stmts(&func.body, 0, &mut |s| {
        if let AstStmtKind::VarDecl { var, .. } = &s.kind {
            env.entry(var.name.clone())
                .or_insert_with(|| var.ty.clone());
        }
    });
    let mut biased: FastMap<String, Biased> = new_fast_map();
    // Discover `v = &arr[k].field` (e.g. `&arr[0].samples`) and `v = global + bias`.
    crate::display_refine::walk_stmts(&func.body, 0, &mut |s| {
        let (n, rhs) = match &s.kind {
            AstStmtKind::VarDecl { var, init: Some(e) } => (var.name.as_str(), e),
            AstStmtKind::Assign { lhs, rhs } => match &lhs.kind {
                AstExprKind::Var(n) => (n.as_str(), rhs),
                _ => return,
            },
            _ => return,
        };
        if addr_taken.contains(n) || cursors.contains_key(n) || biased.contains_key(n) {
            return;
        }
        let p = peel(rhs);
        if let AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            arg,
        } = &p.kind
            && let AstExprKind::Member {
                base,
                field,
                is_arrow: false,
            } = &arg.kind
            && let Some((tid, sz)) = struct_ptr_info(&AstType::ptr(base.ty.clone()), store)
            && let Some(TypeDef::Struct { fields, .. }) = store.get(tid)
            && let Some(f) = fields.iter().find(|f| {
                !f.name.is_empty()
                    && crate::ast::sanitize_c_ident(&f.name, "field") == *field
                    && f.offset > 0
                    && f.offset < sz
            })
        {
            biased.insert(
                n.to_string(),
                Biased {
                    tid,
                    sz,
                    bias: f.offset,
                    is_const: false,
                },
            );
        }
    });
    // Also detect `v = global + bias; v += stride;` where `global` is a typed struct-array global
    // or a unique user struct matches `stride` and all observed `(bias + off, sz)` accesses.
    struct GlobalBiasObs {
        bias: u64,
        strides: FastSet<u64>,
        reads: FastSet<(i128, u32)>,
    }
    let mut g_obs: FastMap<String, GlobalBiasObs> = new_fast_map();
    crate::display_refine::walk_stmts(&func.body, 0, &mut |s| {
        if let AstStmtKind::VarDecl { var, init: Some(e) } = &s.kind
            && !addr_taken.contains(&var.name)
            && !cursors.contains_key(&var.name)
            && !biased.contains_key(&var.name)
            && let AstExprKind::Binary {
                op: AstBinaryOp::Add,
                lhs,
                rhs,
            } = &peel(e).kind
            && let AstExprKind::Global { .. } = &peel(lhs).kind
            && let AstExprKind::IntLit(b) = peel(rhs).kind
            && let Ok(bu) = u64::try_from(b)
            && bu > 0
            && bu < 256
        {
            g_obs
                .entry(var.name.clone())
                .or_insert_with(|| GlobalBiasObs {
                    bias: bu,
                    strides: gndli_core::new_fast_set(),
                    reads: gndli_core::new_fast_set(),
                });
        } else if let AstStmtKind::Assign { lhs, rhs } = &s.kind
            && let AstExprKind::Var(n) = &lhs.kind
            && let Some(entry) = g_obs.get_mut(n)
            && let Some((b, off)) = match_var_byte_off(rhs)
            && b == n
            && off >= 8
        {
            entry.strides.insert(off);
        }
    });
    if !g_obs.is_empty() {
        fn scan_r(e: &AstExpr, g_obs: &mut FastMap<String, GlobalBiasObs>, d: usize) {
            if d > MAX_AST_DEPTH {
                return;
            }
            if let AstExprKind::Unary {
                op: AstUnaryOp::Deref,
                arg,
            } = &e.kind
            {
                let sz = u32::from(e.ty.bit_width() / 8);
                if sz > 0 {
                    if let Some((n, off)) = match_var_byte_off(arg)
                        && let Some(en) = g_obs.get_mut(n)
                    {
                        en.reads.insert((i128::from(off), sz));
                    } else if let Some((n, off)) = match_var_neg_byte_off(arg)
                        && let Some(en) = g_obs.get_mut(n)
                    {
                        en.reads.insert((-i128::from(off), sz));
                    }
                }
            }
            crate::display_refine::for_each_child_expr(e, &mut |c| scan_r(c, g_obs, d + 1));
        }
        crate::display_refine::walk_stmt_exprs(&func.body, 0, &mut |e| scan_r(e, &mut g_obs, 0));
        for (
            name,
            GlobalBiasObs {
                bias,
                strides,
                reads,
            },
        ) in g_obs
        {
            if strides.len() != 1 || reads.len() < 2 {
                continue;
            }
            let stride = *strides.iter().next().unwrap_or(&0);
            if bias >= stride {
                continue;
            }
            let mut matched: Option<TypeId> = None;
            let mut ambig = false;
            for (tid, def) in store.iter() {
                let TypeDef::Struct {
                    name: sn, fields, ..
                } = def
                else {
                    continue;
                };
                if fields.is_empty()
                    || (!sn.is_empty() && crate::lower_fields::is_system_struct_name(sn))
                {
                    continue;
                }
                let Ok(Some(sz)) = store.size_of(tid) else {
                    continue;
                };
                if sz != stride {
                    continue;
                }
                let all_ok = reads.iter().all(|&(ro, rsz)| {
                    let abs = i128::from(bias) + ro;
                    abs >= 0
                        && abs < i128::from(sz)
                        && find_nested_struct_field(store, tid, abs as u64, rsz, 0).is_some()
                });
                if all_ok {
                    if matched.is_some() {
                        ambig = true;
                        break;
                    }
                    matched = Some(tid);
                }
            }
            if !ambig && let Some(tid) = matched {
                biased.insert(
                    name,
                    Biased {
                        tid,
                        sz: stride,
                        bias,
                        is_const: true,
                    },
                );
            }
        }
    }
    // Validate biased cursors are only stepped by multiples of `sz` (or assigned compatible alias).
    let mut bad_b = gndli_core::new_fast_set();
    crate::display_refine::walk_stmts(&func.body, 0, &mut |s| {
        if let AstStmtKind::Assign { lhs, rhs } = &s.kind
            && let AstExprKind::Var(n) = &lhs.kind
            && let Some(b) = biased.get(n)
        {
            let ok = match_var_byte_off(rhs)
                .is_some_and(|(bn, off)| bn == n && (off == 0 || off.is_multiple_of(b.sz)));
            if !ok {
                bad_b.insert(n.clone());
            }
        }
    });
    biased.retain(|k, _| !bad_b.contains(k));
    // Also discover single-def unbiased base pointers `v = biased_var - bias` (e.g. `var_59 = var_46 - 20`
    // where `var_46 = &arr[0].samples`, unlocking offset-0 `pos.x` on ARM `04_nested_structs`).
    let mut extra_cursors: FastMap<String, (TypeId, u64, bool)> = cursors.clone();
    let vstats = crate::display_refine::collect_var_stats(func);
    crate::display_refine::walk_stmts(&func.body, 0, &mut |s| {
        if let AstStmtKind::VarDecl { var, init: Some(e) } = &s.kind
            && vstats
                .get(&var.name)
                .is_some_and(|st| !st.is_param && !st.addr_taken && st.defs == 1)
            && !extra_cursors.contains_key(&var.name)
            && let Some((bn, neg)) = match_var_neg_byte_off(e)
            && let Some(b) = biased.get(bn)
            && neg == b.bias
        {
            extra_cursors.insert(var.name.clone(), (b.tid, b.sz, b.is_const));
        }
    });

    struct BiasRewriteCtx<'a> {
        cursors: &'a FastMap<String, (TypeId, u64, bool)>,
        extra: &'a FastMap<String, (TypeId, u64, bool)>,
        biased: &'a FastMap<String, Biased>,
        env: &'a FastMap<String, AstType>,
        store: &'a TypeStore,
        is_le: bool,
    }
    fn rewrite(
        e: &mut AstExpr,
        ctx: &BiasRewriteCtx<'_>,
        promoted: &mut FastSet<String>,
        d: usize,
    ) {
        let (cursors, extra_cursors, biased, env, store) =
            (ctx.cursors, ctx.extra, ctx.biased, ctx.env, ctx.store);
        if d > MAX_AST_DEPTH {
            return;
        }
        let origin = e.origin_addr;
        if let AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            arg,
        } = &e.kind
        {
            let sz = u32::from(e.ty.bit_width() / 8);
            if sz > 0 {
                // Offset-0 / positive field on unbiased alias of a biased cursor (`v = biased_var - bias`).
                if let Some((cname, off)) = match_var_byte_off(arg)
                    && !cursors.contains_key(cname)
                    && let Some(&(tid, struct_sz, is_const)) = extra_cursors.get(cname)
                    && off < struct_sz
                    && let Some((chain, fty)) = find_nested_struct_field(store, tid, off, sz, 0)
                {
                    let sty = crate::display_refine::display_struct_ast_type(store, tid);
                    let pty = if is_const {
                        AstType::const_ptr(sty)
                    } else {
                        AstType::ptr(sty)
                    };
                    let raw_ty = env
                        .get(cname)
                        .cloned()
                        .unwrap_or_else(|| AstType::ptr(AstType::uint(8)));
                    let cast_base = AstExpr::new(
                        AstExprKind::Cast {
                            target: pty.clone(),
                            expr: Box::new(AstExpr::var(cname.to_string(), raw_ty, origin)),
                        },
                        pty,
                        origin,
                    );
                    *e = crate::lower_fields::build_member_chain(
                        cast_base, &chain, &fty, &e.ty, origin,
                    );
                    return;
                }
                // Negative offset on regular struct array cursor: `*(p - 8)` -> `p[-1].next`.
                if let Some((cname, neg)) = match_var_neg_byte_off(arg)
                    && let Some(&(tid, struct_sz, is_const)) = cursors.get(cname)
                    && neg <= struct_sz
                {
                    let off = struct_sz - neg;
                    if let Some((chain, fty)) = find_nested_struct_field(store, tid, off, sz, 0) {
                        let sty = crate::display_refine::display_struct_ast_type(store, tid);
                        let pty = if is_const {
                            AstType::const_ptr(sty.clone())
                        } else {
                            AstType::ptr(sty.clone())
                        };
                        let elem = AstExpr::new(
                            AstExprKind::Index {
                                base: Box::new(AstExpr::var(cname.to_string(), pty, origin)),
                                index: Box::new(AstExpr::int_lit(u128::MAX, 64, true, origin)),
                            },
                            sty,
                            origin,
                        );
                        let mut cur = elem;
                        for (i, fname) in chain.iter().enumerate() {
                            let st = if i + 1 == chain.len() {
                                fty.clone()
                            } else {
                                AstType::Void
                            };
                            cur = crate::lower_fields::make_member_expr(
                                cur,
                                fname.clone(),
                                false,
                                st,
                                origin,
                            );
                        }
                        promoted.insert(cname.to_string());
                        *e = cur;
                        return;
                    }
                }
                // Low-byte read of offset-0 scalar integer field (little-endian only).
                if ctx.is_le
                    && sz == 1
                    && let Some((cname, 0)) = match_var_byte_off(arg)
                    && let Some(&(tid, _, is_const)) = cursors.get(cname)
                    && let Some((chain, fty)) = find_nested_struct_field(store, tid, 0, 4, 0)
                        .or_else(|| find_nested_struct_field(store, tid, 0, 8, 0))
                        .or_else(|| find_nested_struct_field(store, tid, 0, 2, 0))
                    && fty.is_int_or_bool()
                {
                    let sty = crate::display_refine::display_struct_ast_type(store, tid);
                    let pty = if is_const {
                        AstType::const_ptr(sty)
                    } else {
                        AstType::ptr(sty)
                    };
                    let base = AstExpr::var(cname.to_string(), pty, origin);
                    let mem =
                        crate::lower_fields::build_member_chain(base, &chain, &fty, &fty, origin);
                    promoted.insert(cname.to_string());
                    *e = AstExpr::new(
                        AstExprKind::Cast {
                            target: e.ty.clone(),
                            expr: Box::new(mem),
                        },
                        e.ty.clone(),
                        origin,
                    );
                    return;
                }
                // Biased interior cursor access: `*(v + off)` -> `((S *)((uint8_t *)v - bias))->field`.
                let signed_off = match_var_byte_off(arg)
                    .map(|(n, o)| (n, i128::from(o)))
                    .or_else(|| match_var_neg_byte_off(arg).map(|(n, o)| (n, -i128::from(o))));
                if let Some((cname, rel)) = signed_off
                    && let Some(b) = biased.get(cname)
                {
                    let abs = i128::from(b.bias) + rel;
                    if abs >= 0
                        && abs < i128::from(b.sz)
                        && let Some((chain, fty)) =
                            find_nested_struct_field(store, b.tid, abs as u64, sz, 0)
                    {
                        let sty = crate::display_refine::display_struct_ast_type(store, b.tid);
                        let pty = if b.is_const {
                            AstType::const_ptr(sty)
                        } else {
                            AstType::ptr(sty)
                        };
                        let raw_ty = env
                            .get(cname)
                            .cloned()
                            .unwrap_or_else(|| AstType::ptr(AstType::uint(8)));
                        let shifted = AstExpr::new(
                            AstExprKind::Binary {
                                op: AstBinaryOp::Sub,
                                lhs: Box::new(AstExpr::var(cname.to_string(), raw_ty, origin)),
                                rhs: Box::new(AstExpr::int_lit(
                                    u128::from(b.bias),
                                    64,
                                    false,
                                    origin,
                                )),
                            },
                            AstType::uint(64),
                            origin,
                        );
                        let cast_base = AstExpr::new(
                            AstExprKind::Cast {
                                target: pty.clone(),
                                expr: Box::new(shifted),
                            },
                            pty,
                            origin,
                        );
                        *e = crate::lower_fields::build_member_chain(
                            cast_base, &chain, &fty, &e.ty, origin,
                        );
                        return;
                    }
                }
            }
        }
        crate::display_refine::for_each_child_expr_mut(e, &mut |c| {
            rewrite(c, ctx, promoted, d + 1);
        });
    }
    let rctx = BiasRewriteCtx {
        cursors,
        extra: &extra_cursors,
        biased: &biased,
        env: &env,
        store,
        is_le: is_little_endian,
    };
    crate::display_refine::walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, _| {
        rewrite(e, &rctx, promoted, 0);
    });
}

/// Match `*(T *)(cursor - off)` (negative constant byte offset into a preceding element of a
/// struct array cursor, e.g. `var_10 = &pool[1]; *(var_10 - 8)` -> `var_10[-1].next`).
pub(crate) fn match_var_neg_byte_off(e: &AstExpr) -> Option<(&str, u64)> {
    let AstExprKind::Binary {
        op: AstBinaryOp::Sub,
        lhs,
        rhs,
    } = &peel(e).kind
    else {
        return None;
    };
    let AstExprKind::Var(n) = &peel(lhs).kind else {
        return None;
    };
    let AstExprKind::IntLit(v) = peel(rhs).kind else {
        return None;
    };
    let off = u64::try_from(v).ok()?; // HYGIENE: out-of-range offset ignored
    (off > 0).then_some((n.as_str(), off))
}

pub(crate) fn wrap_unretyped_bases_stmts(
    stmts: &mut [AstStmt],
    unretyped: &FastMap<String, AstType>,
    depth: usize,
) {
    if depth > MAX_AST_DEPTH {
        return;
    }
    fn walk_e(e: &mut AstExpr, unretyped: &FastMap<String, AstType>, d: usize) {
        if d > MAX_AST_DEPTH {
            return;
        }
        match &mut e.kind {
            AstExprKind::Member {
                base,
                is_arrow: true,
                ..
            } => {
                if let AstExprKind::Var(n) = &base.kind
                    && let Some(orig_ty) = unretyped.get(n)
                    && base.ty.is_ptr()
                {
                    let want = base.ty.clone();
                    let raw = AstExpr::var(n.clone(), orig_ty.clone(), base.origin_addr);
                    **base = AstExpr::new(
                        AstExprKind::Cast {
                            target: want.clone(),
                            expr: Box::new(raw),
                        },
                        want,
                        base.origin_addr,
                    );
                } else {
                    walk_e(base, unretyped, d + 1);
                }
            }
            AstExprKind::Unary { arg, .. }
            | AstExprKind::Cast { expr: arg, .. }
            | AstExprKind::Member { base: arg, .. } => walk_e(arg, unretyped, d + 1),
            AstExprKind::Binary { lhs, rhs, .. } => {
                walk_e(lhs, unretyped, d + 1);
                walk_e(rhs, unretyped, d + 1);
            }
            AstExprKind::Index { base, index } => {
                if let AstExprKind::Var(n) = &base.kind
                    && let Some(orig_ty) = unretyped.get(n)
                    && base.ty != *orig_ty
                    && base.ty.is_ptr()
                {
                    let want = base.ty.clone();
                    let raw = AstExpr::var(n.clone(), orig_ty.clone(), base.origin_addr);
                    **base = AstExpr::new(
                        AstExprKind::Cast {
                            target: want.clone(),
                            expr: Box::new(raw),
                        },
                        want,
                        base.origin_addr,
                    );
                } else {
                    walk_e(base, unretyped, d + 1);
                }
                walk_e(index, unretyped, d + 1);
            }
            AstExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                walk_e(cond, unretyped, d + 1);
                walk_e(then_expr, unretyped, d + 1);
                walk_e(else_expr, unretyped, d + 1);
            }
            AstExprKind::Call { callee, args, .. } => {
                walk_e(callee, unretyped, d + 1);
                for a in args {
                    walk_e(a, unretyped, d + 1);
                }
            }
            _ => {}
        }
    }
    for s in stmts {
        match &mut s.kind {
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => walk_e(e, unretyped, 0),
            AstStmtKind::Assign { lhs, rhs } => {
                walk_e(lhs, unretyped, 0);
                walk_e(rhs, unretyped, 0);
            }
            AstStmtKind::VarDecl { init: Some(e), .. } => walk_e(e, unretyped, 0),
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                walk_e(cond, unretyped, 0);
                wrap_unretyped_bases_stmts(then_body, unretyped, depth + 1);
                if let Some(eb) = else_body {
                    wrap_unretyped_bases_stmts(eb, unretyped, depth + 1);
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                walk_e(cond, unretyped, 0);
                wrap_unretyped_bases_stmts(body, unretyped, depth + 1);
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    wrap_unretyped_bases_stmts(core::slice::from_mut(i), unretyped, depth + 1);
                }
                if let Some(c) = cond {
                    walk_e(c, unretyped, 0);
                }
                if let Some(st) = step {
                    wrap_unretyped_bases_stmts(core::slice::from_mut(st), unretyped, depth + 1);
                }
                wrap_unretyped_bases_stmts(body, unretyped, depth + 1);
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                walk_e(selector, unretyped, 0);
                for a in arms {
                    wrap_unretyped_bases_stmts(&mut a.body, unretyped, depth + 1);
                }
                if let Some(d) = default {
                    wrap_unretyped_bases_stmts(d, unretyped, depth + 1);
                }
            }
            AstStmtKind::Block(b) => wrap_unretyped_bases_stmts(b, unretyped, depth + 1),
            _ => {}
        }
    }
}
