// SPDX-License-Identifier: MIT OR Apache-2.0
//! Display-only call-site stack-slot struct promotion, DWARF struct-array interior resolution,
//! and 32-bit `.rodata` pointer-cast symbolization helpers.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{
    Address, AddressSpaceId, FastMap, FastSet, ProgramView, TypeDef, TypeId, TypeStore,
    new_fast_map,
};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmtKind, AstType, AstUnaryOp, AstVar,
    MAX_AST_DEPTH, sanitize_c_ident,
};
use crate::display_refine::{
    display_struct_ast_type, for_each_child_expr, for_each_child_expr_mut, peel_casts,
    retype_vars_and_strip_casts, walk_stmt_exprs, walk_stmt_exprs_mut, walk_stmts,
};
use crate::export_types::type_id_to_ast;
use crate::lower_fields::{find_nested_struct_field, is_system_struct_name, make_member_expr};

/// Resolve a constant byte offset `off` inside a struct `tid` that lands on an element of an
/// `Array` field (e.g. `var_3 + 22` -> `var_3->samples[1]`).
pub(crate) fn resolve_const_array_elem_field(
    base: AstExpr,
    tid: TypeId,
    off: u64,
    sz: u32,
    fallback_ty: &AstType,
    store: &TypeStore,
    origin: Option<Address>,
) -> Option<AstExpr> {
    let rtid = store.resolve_typedefs(tid).unwrap_or(tid);
    let TypeDef::Struct { fields, .. } = store.get(rtid)? else {
        return None;
    };
    for f in fields {
        if f.offset > off || f.name.is_empty() {
            continue;
        }
        let fr = store.resolve_typedefs(f.ty).unwrap_or(f.ty);
        let Some(TypeDef::Array { elem, len }) = store.get(fr) else {
            continue;
        };
        let Ok(Some(esz)) = store.size_of(*elem) else {
            continue;
        };
        if esz == 0 || *len == 0 {
            continue;
        }
        let rel = off - f.offset;
        if rel >= len.saturating_mul(esz) {
            continue;
        }
        let (k, rem) = (rel / esz, rel % esz);
        let arr_mem = make_member_expr(
            base.clone(),
            sanitize_c_ident(&f.name, "field"),
            true,
            type_id_to_ast(store, fr),
            origin,
        );
        let ety = type_id_to_ast(store, *elem);
        let ix = AstExpr::new(
            AstExprKind::Index {
                base: Box::new(arr_mem),
                index: Box::new(AstExpr::int_lit(u128::from(k), 64, false, origin)),
            },
            ety.clone(),
            origin,
        );
        if rem == 0 && esz == u64::from(sz) {
            return Some(ix);
        }
        if let Some((chain, fty)) = find_nested_struct_field(store, *elem, rem, sz, 0) {
            let mut cur = ix;
            for (i, fname) in chain.iter().enumerate() {
                let sty = if i + 1 != chain.len() {
                    AstType::Void
                } else if fty != AstType::Void {
                    fty.clone()
                } else {
                    fallback_ty.clone()
                };
                cur = make_member_expr(cur, fname.clone(), false, sty, origin);
            }
            return Some(cur);
        }
    }
    None
}

/// Metadata describing an array candidate passed from [`crate::display_syms`].
pub(crate) struct ArrayDwarfInfo<'a> {
    pub(crate) name: &'a str,
    pub(crate) ast_ty: &'a AstType,
    pub(crate) elem_size: u64,
    pub(crate) elem_ty: &'a AstType,
    pub(crate) array_len: u64,
}

/// Resolve an interior byte offset `rel` inside a DWARF struct array `arr` to `&arr[k].field`.
pub(crate) fn resolve_dwarf_array_interior(
    info: &ArrayDwarfInfo<'_>,
    rel: u64,
    store: &TypeStore,
    origin: Option<Address>,
) -> Option<AstExpr> {
    if info.elem_size == 0 || rel == 0 {
        return None;
    }
    let (k, sub) = (rel / info.elem_size, rel % info.elem_size);
    if k >= info.array_len || sub == 0 {
        return None;
    }
    let AstType::Named {
        type_id: Some(raw_tid),
        ..
    } = info.elem_ty
    else {
        return None;
    };
    let rtid = store.resolve_typedefs(*raw_tid).unwrap_or(*raw_tid);
    let TypeDef::Struct { fields, .. } = store.get(rtid)? else {
        return None;
    };
    let f = fields
        .iter()
        .find(|f| f.offset == sub && !f.name.is_empty())?;
    let fty = type_id_to_ast(store, f.ty);
    if fty == AstType::Void {
        return None;
    }
    let elem = AstExpr::new(
        AstExprKind::Index {
            base: Box::new(AstExpr::var(
                info.name.to_string(),
                info.ast_ty.clone(),
                origin,
            )),
            index: Box::new(AstExpr::int_lit(u128::from(k), 64, false, origin)),
        },
        info.elem_ty.clone(),
        origin,
    );
    let mem = make_member_expr(
        elem,
        sanitize_c_ident(&f.name, "field"),
        false,
        fty.clone(),
        origin,
    );
    Some(AstExpr::new(
        AstExprKind::Unary {
            op: AstUnaryOp::AddrOf,
            arg: Box::new(mem),
        },
        AstType::ptr(fty),
        origin,
    ))
}

/// Resolve a pre-decremented stack-array base pointer `stack_frame + (lo - elem_size)` to
/// `arr - elem_size` (rendered as `arr - 1` by the C printer).
pub(crate) fn resolve_dwarf_pre_elem(
    info: &ArrayDwarfInfo<'_>,
    origin: Option<Address>,
) -> AstExpr {
    AstExpr::new(
        AstExprKind::Binary {
            op: AstBinaryOp::Sub,
            lhs: Box::new(AstExpr::var(
                info.name.to_string(),
                info.ast_ty.clone(),
                origin,
            )),
            rhs: Box::new(AstExpr::int_lit(
                u128::from(info.elem_size),
                64,
                false,
                origin,
            )),
        },
        AstType::ptr(info.elem_ty.clone()),
        origin,
    )
}

/// Symbolize a direct 32-bit pointer cast `(T *)0xADDR` landing in an unnamed `.rodata` range
/// (not covered by a named symbol) into `rodata_<hex>` or a C string literal.
pub(crate) fn try_symbolize_ro_cast_lit32(
    target: &AstType,
    arg: &mut AstExpr,
    allow_str: bool,
    view: &ProgramView,
    space: AddressSpaceId,
    ro_ranges: &[(u64, u64)],
    has_named_sym: impl FnOnce(u64) -> bool,
) -> bool {
    let AstExprKind::IntLit(v) = arg.kind else {
        return false;
    };
    if !target.is_ptr() || v < 0x100 || v > u128::from(u64::MAX) {
        return false;
    }
    let off = v as u64;
    if has_named_sym(off) || !ro_ranges.iter().any(|&(s, e)| off >= s && off <= e) {
        return false;
    }
    let addr = Address::new(space, off);
    let to_byte = matches!(target, AstType::Ptr { pointee, .. } if pointee.bit_width() <= 8)
        || target.is_void_ptr();
    if allow_str
        && to_byte
        && let Some(s) = crate::ast::read_ro_c_string(view, addr)
        && s.len() >= 2
    {
        arg.kind = AstExprKind::StrLit(s);
        arg.ty = AstType::c_str();
    } else {
        arg.kind = AstExprKind::Global {
            name: format!("rodata_{off:x}"),
            addr,
        };
        arg.ty = AstType::const_ptr(AstType::uint(8));
    }
    true
}

struct SlotHint {
    off: u64,
    tid: TypeId,
    size: u64,
    local_name: String,
    ast_ty: AstType,
}

fn match_sf_off(expr: &AstExpr) -> Option<u64> {
    let AstExprKind::Binary {
        op: AstBinaryOp::Add,
        lhs,
        rhs,
    } = &peel_casts(expr).kind
    else {
        return None;
    };
    let is_sf =
        |e: &AstExpr| matches!(&peel_casts(e).kind, AstExprKind::Var(n) if n == "stack_frame");
    if is_sf(lhs)
        && let AstExprKind::IntLit(v) = peel_casts(rhs).kind
    {
        u64::try_from(v).ok() // HYGIENE: out-of-range offset ignored
    } else if is_sf(rhs)
        && let AstExprKind::IntLit(v) = peel_casts(lhs).kind
    {
        u64::try_from(v).ok() // HYGIENE: out-of-range offset ignored
    } else {
        None
    }
}

fn struct_ptr_tid(ty: &AstType, store: &TypeStore) -> Option<TypeId> {
    let AstType::Ptr { pointee, .. } = ty else {
        return None;
    };
    let AstType::Named {
        type_id: Some(tid), ..
    } = pointee.as_ref()
    else {
        return None;
    };
    let rtid = store.resolve_typedefs(*tid).unwrap_or(*tid);
    matches!(store.get(rtid), Some(TypeDef::Struct { fields, .. }) if !fields.is_empty())
        .then_some(rtid)
}

/// Matched lossless pointer-offset expression for readable C11 emission.
pub(crate) struct ReadablePtrOffset<'a> {
    pub(crate) is_add: bool,
    pub(crate) base: &'a AstExpr,
    pub(crate) off: &'a AstExpr,
}

/// Match `(T *)(p + off)` or `(T *)(p - off)` without stripping lossy casts on `p` or `off`.
/// Requires `inner.ty` to be an integer/pointer of width `>= 32` (matching `p`'s pointer width when
/// known), peels only lossless pointer-width int/ptr casts on `base`, and preserves all casts on
/// `off` (requiring `off` to be a non-pointer integer expression).
pub(crate) fn match_c_readable_ptr_offset(
    inner: &AstExpr,
    ptr_bits: u16,
) -> Option<ReadablePtrOffset<'_>> {
    let inner = match &inner.kind {
        AstExprKind::Cast { target, expr: sub }
            if target.is_int_or_bool()
                && !target.is_ptr()
                && target.bit_width() >= ptr_bits.clamp(32, 64) =>
        {
            sub.as_ref()
        }
        _ => inner,
    };
    let AstExprKind::Binary {
        op: op @ (AstBinaryOp::Add | AstBinaryOp::Sub),
        lhs,
        rhs,
    } = &inner.kind
    else {
        return None;
    };
    let inner_w = inner.ty.bit_width();
    let eff_ptr = ptr_bits.clamp(32, 64);
    if inner_w != 64 && inner_w != eff_ptr {
        return None;
    }
    fn peel_lossless_ptr(mut e: &AstExpr, ptr_w: u16) -> &AstExpr {
        while let AstExprKind::Cast { target, expr: i } = &e.kind {
            let tw = target.bit_width();
            let lossless = (target.is_ptr()
                || matches!(target, AstType::Int { .. } | AstType::Unknown { .. }))
                && tw >= ptr_w
                && (i.ty.is_ptr()
                    || (matches!(i.ty, AstType::Int { .. } | AstType::Unknown { .. })
                        && i.ty.bit_width() >= ptr_w));
            if lossless {
                e = i;
            } else {
                break;
            }
        }
        e
    }
    let is_int_off = |e: &AstExpr| {
        !e.ty.is_ptr()
            && matches!(
                e.ty,
                AstType::Int { .. } | AstType::Unknown { .. } | AstType::Bool
            )
    };
    let lp = peel_lossless_ptr(lhs, inner_w);
    let rp = peel_lossless_ptr(rhs, inner_w);
    let is_ptr_like = |e: &AstExpr| {
        e.ty.is_ptr()
            || matches!(e.kind, AstExprKind::Binary { .. })
                && crate::print_c_cast::expr_yields_c_ptr(e)
    };
    if is_ptr_like(lp) && is_int_off(rhs) {
        Some(ReadablePtrOffset {
            is_add: *op == AstBinaryOp::Add,
            base: lp,
            off: rhs,
        })
    } else if *op == AstBinaryOp::Add && is_ptr_like(rp) && is_int_off(lhs) {
        Some(ReadablePtrOffset {
            is_add: true,
            base: rp,
            off: lhs,
        })
    } else {
        None
    }
}

/// Summary of definition count, address-taken status, and loop-variant hoisting for a variable.
#[derive(Default)]
pub(crate) struct VarStats {
    pub(crate) defs: usize,
    pub(crate) addr_taken: bool,
    pub(crate) is_param: bool,
    pub(crate) in_loop_def: bool,
    pub(crate) is_hoisted: bool,
}

impl VarStats {
    /// True when this variable holds a single immutable value after its defining statement (never
    /// address-taken, and never an uninitialized hoisted `func.locals` var written inside a loop).
    pub(crate) const fn is_immutable_after_def(&self) -> bool {
        !self.addr_taken
            && !self.in_loop_def
            && ((self.is_param && self.defs == 0) || (!self.is_param && self.defs == 1))
    }
}

/// Collect per-variable definition counts, address-taken flags, and loop-nested hoisted writes.
pub(crate) fn collect_var_stats(func: &AstFunc) -> FastMap<String, VarStats> {
    let mut stats: FastMap<String, VarStats> = new_fast_map();
    for p in &func.params {
        stats.insert(
            p.name.clone(),
            VarStats {
                is_param: true,
                ..VarStats::default()
            },
        );
    }
    for l in &func.locals {
        stats.entry(l.name.clone()).or_default().is_hoisted = true;
    }
    for n in crate::ast_simplify::collect_addr_taken(&func.body) {
        stats.entry(n).or_default().addr_taken = true;
    }
    fn walk(
        stmts: &[crate::ast::AstStmt],
        in_loop: bool,
        stats: &mut FastMap<String, VarStats>,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        for s in stmts {
            match &s.kind {
                AstStmtKind::VarDecl { var, init: Some(_) } => {
                    let st = stats.entry(var.name.clone()).or_default();
                    st.defs += 1;
                    if in_loop && st.is_hoisted {
                        st.in_loop_def = true;
                    }
                }
                AstStmtKind::Assign { lhs, .. } => {
                    if let AstExprKind::Var(n) = &lhs.kind {
                        let st = stats.entry(n.clone()).or_default();
                        st.defs += 1;
                        if in_loop && st.is_hoisted {
                            st.in_loop_def = true;
                        }
                    }
                }
                AstStmtKind::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    walk(then_body, in_loop, stats, d + 1);
                    if let Some(eb) = else_body {
                        walk(eb, in_loop, stats, d + 1);
                    }
                }
                AstStmtKind::While { body, .. } | AstStmtKind::DoWhile { body, .. } => {
                    walk(body, true, stats, d + 1);
                }
                AstStmtKind::For {
                    init, step, body, ..
                } => {
                    if let Some(i) = init {
                        walk(core::slice::from_ref(i), in_loop, stats, d + 1);
                    }
                    if let Some(st) = step {
                        walk(core::slice::from_ref(st), true, stats, d + 1);
                    }
                    walk(body, true, stats, d + 1);
                }
                AstStmtKind::Switch { arms, default, .. } => {
                    for a in arms {
                        walk(&a.body, in_loop, stats, d + 1);
                    }
                    if let Some(df) = default {
                        walk(df, in_loop, stats, d + 1);
                    }
                }
                AstStmtKind::Block(b) => walk(b, in_loop, stats, d + 1),
                _ => {}
            }
        }
    }
    walk(&func.body, false, &mut stats, 0);
    stats
}

/// Metadata describing a candidate DWARF stack local interval for alias safety checks.
pub(crate) struct DwarfRange {
    pub(crate) idx: usize,
    pub(crate) lo: u64,
    pub(crate) hi: u64,
    pub(crate) is_array: bool,
    pub(crate) elem_size: u64,
    pub(crate) name: String,
    pub(crate) ast_ty: AstType,
}

/// Rewrite `cursor == next_arr` / `cursor != next_arr` (cross-array one-past-the-end comparison
/// produced when GCC uses the start of an adjacent stack array as a loop sentinel, e.g.
/// `hmac_sha256` `kblock[64]` followed by `ipad[64]`) into `cursor == &kblock[64]` whenever
/// `cursor` is initialized strictly from `kblock`.
pub(crate) fn fix_adjacent_array_end_cmps(
    func: &mut AstFunc,
    cands: &[DwarfRange],
    array_lens: &[u64],
) {
    struct AdjArray {
        next_name: String,
        len: u64,
        ast_ty: AstType,
    }
    let mut adj: FastMap<String, AdjArray> = new_fast_map();
    for (i, a) in cands.iter().enumerate() {
        if !a.is_array || array_lens[i] == 0 {
            continue;
        }
        if let Some(b) = cands.iter().find(|b| b.lo == a.hi && b.is_array) {
            adj.insert(
                a.name.clone(),
                AdjArray {
                    next_name: b.name.clone(),
                    len: array_lens[i],
                    ast_ty: a.ast_ty.clone(),
                },
            );
        }
    }
    if adj.is_empty() {
        return;
    }
    let stats = collect_var_stats(func);
    let mut cursor_origin: FastMap<String, String> = new_fast_map();
    let mut bad_cursor: FastSet<String> = gndli_core::new_fast_set();
    let mut alias_of: FastMap<String, String> = new_fast_map();
    walk_stmts(&func.body, 0, &mut |s| match &s.kind {
        AstStmtKind::VarDecl { var, init: Some(e) } => {
            if let AstExprKind::Var(src) = &peel_casts(e).kind {
                if adj.contains_key(src) && !stats.get(&var.name).is_some_and(|st| st.addr_taken) {
                    cursor_origin.insert(var.name.clone(), src.clone());
                }
                if cands.iter().any(|c| c.is_array && &c.name == src)
                    && stats
                        .get(&var.name)
                        .is_some_and(VarStats::is_immutable_after_def)
                {
                    alias_of.insert(var.name.clone(), src.clone());
                }
            }
        }
        AstStmtKind::Assign { lhs, rhs } => {
            if let AstExprKind::Var(n) = &lhs.kind
                && !crate::struct_promote::match_var_byte_off(rhs).is_some_and(|(b, _)| b == n)
            {
                bad_cursor.insert(n.clone());
            }
        }
        _ => {}
    });
    cursor_origin.retain(|k, _| !bad_cursor.contains(k));
    if cursor_origin.is_empty() {
        return;
    }
    fn make_end_ptr(
        arr_name: &str,
        len: u64,
        arr_ty: &AstType,
        origin: Option<Address>,
    ) -> AstExpr {
        let elem_ty = match arr_ty {
            AstType::Array { elem, .. } => elem.as_ref().clone(),
            _ => AstType::uint(8),
        };
        AstExpr::new(
            AstExprKind::Unary {
                op: AstUnaryOp::AddrOf,
                arg: Box::new(AstExpr::new(
                    AstExprKind::Index {
                        base: Box::new(AstExpr::var(arr_name.to_string(), arr_ty.clone(), origin)),
                        index: Box::new(AstExpr::int_lit(u128::from(len), 64, false, origin)),
                    },
                    elem_ty.clone(),
                    origin,
                )),
            },
            AstType::ptr(elem_ty),
            origin,
        )
    }
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, _| {
        fn walk_e(
            e: &mut AstExpr,
            cursor_origin: &FastMap<String, String>,
            alias_of: &FastMap<String, String>,
            adj: &FastMap<String, AdjArray>,
            d: usize,
        ) {
            if d > MAX_AST_DEPTH {
                return;
            }
            let origin = e.origin_addr;
            if let AstExprKind::Binary {
                op: AstBinaryOp::Eq | AstBinaryOp::Ne,
                lhs,
                rhs,
            } = &mut e.kind
            {
                let try_fix = |cur_side: &AstExpr, sent_side: &mut AstExpr| {
                    if let AstExprKind::Var(cn) = &peel_casts(cur_side).kind
                        && let Some(arr_a) = cursor_origin.get(cn)
                        && let Some(AdjArray {
                            next_name: arr_b,
                            len: len_a,
                            ast_ty: ty_a,
                        }) = adj.get(arr_a)
                        && let AstExprKind::Var(sn) = &peel_casts(sent_side).kind
                        && (sn == arr_b || alias_of.get(sn) == Some(arr_b))
                    {
                        *sent_side = make_end_ptr(arr_a, *len_a, ty_a, origin);
                    }
                };
                try_fix(lhs, rhs);
                try_fix(rhs, lhs);
            }
            for_each_child_expr_mut(e, &mut |c| {
                walk_e(c, cursor_origin, alias_of, adj, d + 1);
            });
        }
        walk_e(e, &cursor_origin, &alias_of, &adj, 0);
    });
}

/// Resolve `stack_frame + base_off` single-def aliases, reject any DWARF array/struct local whose
/// interior is reached via an unrewritable `alias + ...` expression, and rewrite exact
/// `alias + idx + k` (where `base_off + k == dl.frame_base`) to `dl + idx` so promoting `dl` never
/// disconnects indirect indexed accesses from `dl` (e.g. ARM `visited[u] = 1`).
pub(crate) fn check_and_rewrite_sf_aliases(
    func: &mut AstFunc,
    ranges: &[DwarfRange],
    referenced: &mut BTreeSet<usize>,
) -> FastSet<usize> {
    let mut unsafe_idx: FastSet<usize> = gndli_core::new_fast_set();
    let stats = collect_var_stats(func);
    let mut var_off: FastMap<String, u64> = new_fast_map();
    walk_stmts(&func.body, 0, &mut |s| {
        let (n, rhs) = match &s.kind {
            AstStmtKind::VarDecl { var, init: Some(e) } => (var.name.as_str(), e),
            AstStmtKind::Assign { lhs, rhs } => match &lhs.kind {
                AstExprKind::Var(n) => (n.as_str(), rhs),
                _ => return,
            },
            _ => return,
        };
        if stats
            .get(n)
            .is_some_and(|st| !st.is_param && !st.addr_taken && st.defs == 1)
            && let Some(off) = match_sf_off(rhs)
        {
            var_off.insert(n.to_string(), off);
        }
    });
    if var_off.is_empty() {
        return unsafe_idx;
    }
    struct VarIdxConst<'a> {
        var: &'a str,
        idx: Option<AstExpr>,
        k: u64,
    }
    fn match_var_idx_const(e: &AstExpr) -> Option<VarIdxConst<'_>> {
        let AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs,
            rhs,
        } = &peel_casts(e).kind
        else {
            return None;
        };
        let (inner, k) = if let AstExprKind::IntLit(v) = peel_casts(rhs).kind {
            (peel_casts(lhs), u64::try_from(v).ok()?) // HYGIENE: out-of-range ignored
        } else if let AstExprKind::IntLit(v) = peel_casts(lhs).kind {
            (peel_casts(rhs), u64::try_from(v).ok()?) // HYGIENE: out-of-range ignored
        } else {
            return None;
        };
        if k == 0 {
            return None;
        }
        if let AstExprKind::Var(n) = &inner.kind {
            return Some(VarIdxConst {
                var: n.as_str(),
                idx: None,
                k,
            });
        }
        if let AstExprKind::Binary {
            op: AstBinaryOp::Add,
            lhs: il,
            rhs: ir,
        } = &inner.kind
        {
            if let AstExprKind::Var(n) = &peel_casts(il).kind {
                return Some(VarIdxConst {
                    var: n.as_str(),
                    idx: Some(ir.as_ref().clone()),
                    k,
                });
            }
            if let AstExprKind::Var(n) = &peel_casts(ir).kind {
                return Some(VarIdxConst {
                    var: n.as_str(),
                    idx: Some(il.as_ref().clone()),
                    k,
                });
            }
        }
        None
    }
    // Pass 1: find any alias-derived offset landing strictly inside `(lo, hi)` (unsafe).
    fn scan(
        e: &AstExpr,
        var_off: &FastMap<String, u64>,
        ranges: &[DwarfRange],
        unsafe_idx: &mut FastSet<usize>,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        if !matches!(e.kind, AstExprKind::Cast { .. })
            && let Some(VarIdxConst { var: vn, idx, k }) = match_var_idx_const(e)
            && let Some(&base) = var_off.get(vn)
            && let Some(eff) = base.checked_add(k)
        {
            let has_dyn = idx.is_some();
            for r in ranges {
                let rewritable = eff == r.lo && r.is_array && (!has_dyn || r.elem_size == 1);
                if base < r.lo && eff >= r.lo && eff < r.hi && !rewritable {
                    unsafe_idx.insert(r.idx);
                }
            }
            return;
        }
        for_each_child_expr(e, &mut |c| scan(c, var_off, ranges, unsafe_idx, d + 1));
    }
    walk_stmt_exprs(&func.body, 0, &mut |e| {
        scan(e, &var_off, ranges, &mut unsafe_idx, 0);
    });
    // Pass 2: rewrite safe `alias + [idx +] k` where `base + k == lo` on an array local.
    fn rewrite(
        e: &mut AstExpr,
        var_off: &FastMap<String, u64>,
        ranges: &[DwarfRange],
        unsafe_idx: &FastSet<usize>,
        referenced: &mut BTreeSet<usize>,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        let origin = e.origin_addr;
        if !matches!(e.kind, AstExprKind::Cast { .. })
            && let Some(VarIdxConst {
                var: vn,
                idx: idx_opt,
                k,
            }) = match_var_idx_const(e)
            && let Some(&base) = var_off.get(vn)
            && let Some(eff) = base.checked_add(k)
            && let Some(r) = ranges.iter().find(|r| {
                !unsafe_idx.contains(&r.idx)
                    && r.is_array
                    && (idx_opt.is_none() || r.elem_size == 1)
                    && base < r.lo
                    && eff == r.lo
            })
        {
            referenced.insert(r.idx);
            let arr_e = AstExpr::var(r.name.clone(), r.ast_ty.clone(), origin);
            *e = if let Some(ix) = idx_opt {
                AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::Add,
                        lhs: Box::new(arr_e),
                        rhs: Box::new(ix),
                    },
                    AstType::ptr(AstType::uint(8)),
                    origin,
                )
            } else {
                arr_e
            };
            return;
        }
        for_each_child_expr_mut(e, &mut |c| {
            rewrite(c, var_off, ranges, unsafe_idx, referenced, d + 1);
        });
    }
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, _| {
        rewrite(e, &var_off, ranges, &unsafe_idx, referenced, 0);
    });
    unsafe_idx
}

/// Collect every constant `stack_frame + off` and `stack_frame[off]` offset in `stmts`, setting
/// `*has_bare = true` if an un-indexed bare `stack_frame` reference appears.
pub(crate) fn collect_sf_offs_stmts(
    stmts: &[crate::ast::AstStmt],
    out: &mut FastSet<u64>,
    has_bare: &mut bool,
) {
    fn scan(e: &AstExpr, out: &mut FastSet<u64>, has_bare: &mut bool, d: usize) {
        if d > MAX_AST_DEPTH || *has_bare {
            return;
        }
        if !matches!(e.kind, AstExprKind::Cast { .. })
            && let Some(off) = match_sf_off(e)
        {
            out.insert(off);
            return;
        }
        if let AstExprKind::Index { base, index } = &e.kind
            && matches!(&base.kind, AstExprKind::Var(n) if n == "stack_frame")
            && let AstExprKind::IntLit(v) = index.kind
            && let Ok(off) = u64::try_from(v)
        {
            out.insert(off);
            return;
        }
        if matches!(&e.kind, AstExprKind::Var(n) if n == "stack_frame") {
            *has_bare = true;
            return;
        }
        for_each_child_expr(e, &mut |c| scan(c, out, has_bare, d + 1));
    }
    walk_stmt_exprs(stmts, 0, &mut |e| scan(e, out, has_bare, 0));
}

/// Promote unnamed `stack_frame + off` slots passed as typed struct pointers `(S *)arg` to
/// synthesized display locals (e.g. `JsonToken jsontoken_1;`) when every interior `stack_frame`
/// reference matches a named field of `S`.
pub(crate) fn promote_call_site_stack_slots(func: &mut AstFunc, view: &ProgramView) {
    let Some(frame_len) = func.locals.iter().find_map(|v| {
        if v.name == "stack_frame"
            && let AstType::Array { len, .. } = v.ty
        {
            Some(len)
        } else {
            None
        }
    }) else {
        return;
    };
    let store = view.types();
    let stats = collect_var_stats(func);
    let mut var_off: FastMap<String, u64> = new_fast_map();
    walk_stmts(&func.body, 0, &mut |s| {
        let (n, rhs) = match &s.kind {
            AstStmtKind::VarDecl { var, init: Some(e) } => (var.name.as_str(), e),
            AstStmtKind::Assign { lhs, rhs } => match &lhs.kind {
                AstExprKind::Var(n) => (n.as_str(), rhs),
                _ => return,
            },
            _ => return,
        };
        if stats
            .get(n)
            .is_some_and(|st| !st.is_param && !st.addr_taken && st.defs == 1)
            && let Some(off) = match_sf_off(rhs)
        {
            var_off.insert(n.to_string(), off);
        }
    });

    let mut raw_hints: BTreeMap<u64, TypeId> = BTreeMap::new();
    let mut conflict: FastSet<u64> = gndli_core::new_fast_set();
    fn scan_calls(
        e: &AstExpr,
        var_off: &FastMap<String, u64>,
        view: &ProgramView,
        store: &TypeStore,
        out: &mut BTreeMap<u64, TypeId>,
        conflict: &mut FastSet<u64>,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        if let AstExprKind::Call {
            callee,
            args,
            target_addr,
        } = &e.kind
        {
            let mut record = |arg: &AstExpr, tid: TypeId| {
                let inn = peel_casts(arg);
                let off_opt = match_sf_off(inn).or_else(|| match &inn.kind {
                    AstExprKind::Var(n) => var_off.get(n).copied(),
                    _ => None,
                });
                if let Some(off) = off_opt {
                    if let Some(&prev) = out.get(&off) {
                        if prev != tid {
                            conflict.insert(off);
                        }
                    } else {
                        out.insert(off, tid);
                    }
                }
            };
            // Resolve callee DWARF prototype (including hidden `sret` struct return pointer at arg 0).
            let mut proto_tys: Vec<Option<TypeId>> = Vec::new();
            let frec =
                target_addr
                    .and_then(|a| view.function_at(a))
                    .or_else(|| match &callee.kind {
                        AstExprKind::Global { name, addr } => view
                            .function_at(*addr)
                            .or_else(|| view.function_by_name(name)),
                        _ => None,
                    });
            if let Some(f) = frec
                && let Some(sig_id) = f.signature
                && let Some(TypeDef::FuncProto { ret, params, .. }) = view.get_type(sig_id)
            {
                let r_ret = store.resolve_typedefs(*ret).unwrap_or(*ret);
                let ptr_bytes = view
                    .default_space()
                    .map_or(8u64, |s| u64::from(s.addr_bytes.max(1)));
                let reg_ret_max = if ptr_bytes <= 4 { 4 } else { 16 };
                let ret_is_sret = args.len() > params.len()
                    && matches!(store.get(r_ret), Some(TypeDef::Struct { fields, .. }) if !fields.is_empty())
                    && matches!(store.size_of(r_ret), Ok(Some(sz)) if sz > reg_ret_max);
                if ret_is_sret {
                    proto_tys.push(Some(r_ret));
                }
                for p in params {
                    let rp = store.resolve_typedefs(p.ty).unwrap_or(p.ty);
                    let st = if let Some(TypeDef::Pointer { pointee, .. }) = store.get(rp) {
                        let rpt = store.resolve_typedefs(*pointee).unwrap_or(*pointee);
                        matches!(store.get(rpt), Some(TypeDef::Struct { fields, .. }) if !fields.is_empty())
                            .then_some(rpt)
                    } else {
                        None
                    };
                    proto_tys.push(st);
                }
            }
            for (i, a) in args.iter().enumerate() {
                if let AstExprKind::Cast { target, .. } = &a.kind
                    && let Some(tid) = struct_ptr_tid(target, store)
                {
                    record(a, tid);
                } else if let Some(Some(tid)) = proto_tys.get(i) {
                    record(a, *tid);
                }
            }
        }
        for_each_child_expr(e, &mut |c| {
            scan_calls(c, var_off, view, store, out, conflict, d + 1);
        });
    }
    walk_stmt_exprs(&func.body, 0, &mut |e| {
        scan_calls(e, &var_off, view, store, &mut raw_hints, &mut conflict, 0);
    });
    if raw_hints.is_empty() {
        return;
    }

    let mut all_offs: FastSet<u64> = gndli_core::new_fast_set();
    let mut has_bare = false;
    fn scan_sf(e: &AstExpr, out: &mut FastSet<u64>, has_bare: &mut bool, d: usize) {
        if d > MAX_AST_DEPTH || *has_bare {
            return;
        }
        if !matches!(e.kind, AstExprKind::Cast { .. })
            && let Some(off) = match_sf_off(e)
        {
            out.insert(off);
            return;
        }
        if let AstExprKind::Index { base, index } = &e.kind
            && matches!(&base.kind, AstExprKind::Var(n) if n == "stack_frame")
            && let AstExprKind::IntLit(v) = index.kind
            && let Ok(off) = u64::try_from(v)
        {
            out.insert(off);
            return;
        }
        if matches!(&e.kind, AstExprKind::Var(n) if n == "stack_frame") {
            *has_bare = true;
            return;
        }
        for_each_child_expr(e, &mut |c| scan_sf(c, out, has_bare, d + 1));
    }
    walk_stmt_exprs(&func.body, 0, &mut |e| {
        scan_sf(e, &mut all_offs, &mut has_bare, 0);
    });
    if has_bare || all_offs.contains(&0) {
        return;
    }

    let mut used_names: BTreeSet<String> = func
        .params
        .iter()
        .chain(func.locals.iter())
        .map(|v| v.name.clone())
        .collect();
    crate::ast_cleanup::collect_used_vars_stmts(&func.body, &mut used_names, 0);

    let mut hints: Vec<SlotHint> = Vec::new();
    for (off, tid) in raw_hints {
        if conflict.contains(&off) {
            continue;
        }
        let rtid = store.resolve_typedefs(tid).unwrap_or(tid);
        let Some(TypeDef::Struct { name, fields, .. }) = store.get(rtid) else {
            continue;
        };
        if fields.is_empty() || (!name.is_empty() && is_system_struct_name(name)) {
            continue;
        }
        let Ok(Some(sz)) = store.size_of(rtid) else {
            continue;
        };
        if sz < 8 || off.saturating_add(sz) > frame_len {
            continue;
        }
        if hints
            .iter()
            .any(|h| off < h.off + h.size && h.off < off + sz)
        {
            continue;
        }
        let ast_ty = display_struct_ast_type(store, rtid);
        if ast_ty == AstType::Void {
            continue;
        }
        let interior_ok = all_offs.iter().all(|&o| {
            o <= off
                || o >= off + sz
                || fields
                    .iter()
                    .any(|f| f.offset == o - off && !f.name.is_empty())
        });
        if !interior_ok {
            continue;
        }
        let base = if name.is_empty() {
            crate::export_types::typedef_alias_for_anon(store, rtid)
                .unwrap_or_else(|| "slot".to_string())
        } else {
            name.clone()
        };
        let short = sanitize_c_ident(&base.to_ascii_lowercase(), "slot");
        let prefix = if short.len() > 16 {
            &short[..16]
        } else {
            &short
        };
        let mut idx = 1u32;
        let mut lname = format!("{prefix}_{idx}");
        while !used_names.insert(lname.clone()) {
            idx += 1;
            lname = format!("{prefix}_{idx}");
        }
        hints.push(SlotHint {
            off,
            tid: rtid,
            size: sz,
            local_name: lname,
            ast_ty,
        });
    }
    if hints.is_empty() {
        return;
    }

    let mut used_slots: BTreeSet<usize> = BTreeSet::new();
    fn rewrite(
        e: &mut AstExpr,
        hints: &[SlotHint],
        store: &TypeStore,
        used: &mut BTreeSet<usize>,
        d: usize,
    ) {
        if d > MAX_AST_DEPTH {
            return;
        }
        let origin = e.origin_addr;
        if !matches!(e.kind, AstExprKind::Cast { .. })
            && let Some(off) = match_sf_off(e)
            && let Some((idx, h)) = hints
                .iter()
                .enumerate()
                .find(|(_, h)| off >= h.off && off < h.off + h.size)
        {
            let rel = off - h.off;
            let var_e = AstExpr::var(h.local_name.clone(), h.ast_ty.clone(), origin);
            if rel == 0 {
                used.insert(idx);
                *e = AstExpr::new(
                    AstExprKind::Unary {
                        op: AstUnaryOp::AddrOf,
                        arg: Box::new(var_e),
                    },
                    AstType::ptr(h.ast_ty.clone()),
                    origin,
                );
                return;
            }
            if let Some(TypeDef::Struct { fields, .. }) = store.get(h.tid)
                && let Some(f) = fields
                    .iter()
                    .find(|f| f.offset == rel && !f.name.is_empty())
            {
                let fty = type_id_to_ast(store, f.ty);
                let mem = make_member_expr(
                    var_e,
                    sanitize_c_ident(&f.name, "field"),
                    false,
                    fty.clone(),
                    origin,
                );
                used.insert(idx);
                *e = AstExpr::new(
                    AstExprKind::Unary {
                        op: AstUnaryOp::AddrOf,
                        arg: Box::new(mem),
                    },
                    AstType::ptr(fty),
                    origin,
                );
                return;
            }
        }
        for_each_child_expr_mut(e, &mut |c| rewrite(c, hints, store, used, d + 1));
    }
    walk_stmt_exprs_mut(&mut func.body, 0, &mut |e, _| {
        rewrite(e, &hints, store, &mut used_slots, 0);
    });
    if used_slots.is_empty() {
        return;
    }
    let mut slot_var_tys: FastMap<String, AstType> = new_fast_map();
    for (vname, off) in &var_off {
        if let Some((idx, h)) = hints.iter().enumerate().find(|(_, h)| h.off == *off)
            && used_slots.contains(&idx)
        {
            slot_var_tys.insert(vname.clone(), AstType::ptr(h.ast_ty.clone()));
        }
    }
    if !slot_var_tys.is_empty() {
        retype_vars_and_strip_casts(func, &slot_var_tys);
    }
    let mut added: Vec<AstVar> = used_slots
        .into_iter()
        .map(|i| AstVar {
            name: hints[i].local_name.clone(),
            ty: hints[i].ast_ty.clone(),
            type_id: Some(hints[i].tid),
            stack_offset: None,
        })
        .collect();
    added.extend(core::mem::take(&mut func.locals));
    func.locals = added;
}
