// SPDX-License-Identifier: MIT OR Apache-2.0
//! Individual readable-mode local-variable retyping passes for [`super`].

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{AstBinaryOp, AstExprKind, AstFunc, AstType, AstUnaryOp, AstVar};
use crate::print_rs::{
    PrintRsOptions, is_rs_int, is_rs_ptr, is_rs_usize, rs_int_bits_signed, rs_usize_ty,
};
use crate::print_rs_expr::rs_types_same;
use crate::rust_goto_lower::RsStmt;

use super::{
    MAX_SMALL_SIGNED_STEP, RetypeCtx, RetypeFlags, UseKind, apply_retype, collect_var_info,
    expr_upper_bits, is_self_mask_rhs,
};

pub(super) fn pass_narrow_locals(
    func: &AstFunc,
    opts: &PrintRsOptions,
    hoisted: &mut [AstVar],
    stmts: &mut Vec<RsStmt>,
    env: &mut BTreeMap<String, AstType>,
    eligible: &BTreeSet<String>,
) -> bool {
    let mut changed = false;
    for name in eligible {
        let Some(cur_ty) = env.get(name).cloned() else {
            continue;
        };
        if is_rs_usize(&cur_ty) {
            continue;
        }
        let (cw, cs) = rs_int_bits_signed(&cur_ty);
        if cw <= 8 {
            continue;
        }
        let rctx = RetypeCtx {
            func,
            opts,
            env,
            eligible,
        };
        let info = collect_var_info(name, hoisted, stmts, &rctx);
        if info.is_for_iv || info.defs.is_empty() || info.uses.is_empty() {
            continue;
        }
        // 3a. Single-assignment `let v: W = ...` where EVERY use casts/coerces to the same `K < W`.
        if !info.is_hoisted && info.defs.len() == 1 && info.uses.len() >= 2 {
            let mut common_k: Option<AstType> = None;
            let mut all_k = true;
            for u in &info.uses {
                let t = match u {
                    UseKind::CastTo(t) | UseKind::CoerceTo(t) => t,
                    _ => {
                        all_k = false;
                        break;
                    }
                };
                if !is_rs_int(t) || is_rs_ptr(t) || is_rs_usize(t) || rs_int_bits_signed(t).0 >= cw
                {
                    all_k = false;
                    break;
                }
                match &common_k {
                    None => common_k = Some(t.clone()),
                    Some(prev) if rs_types_same(prev, t) => {}
                    _ => {
                        all_k = false;
                        break;
                    }
                }
            }
            if all_k && let Some(kt) = common_k {
                apply_retype(name, &kt, hoisted, stmts, env, opts, RetypeFlags::default());
                changed = true;
                continue;
            }
        }
        // 3b. Single-assignment `let v: W = Cast(W, e_K)` (widening from `K < W`) whose uses all
        //     preserve the exact value at `K`.
        if !info.is_hoisted && info.defs.len() == 1 {
            let def = info.defs[0];
            let cand_k = match &def.kind {
                AstExprKind::Cast { target, expr: inn }
                    if is_rs_int(target) && rs_int_bits_signed(target).0 == cw =>
                {
                    let it = rctx.ty_of(inn);
                    if is_rs_int(&it) && !is_rs_ptr(&it) && !is_rs_usize(&it) {
                        let (ib, is_) = rs_int_bits_signed(&it);
                        (ib < cw && matches!(ib, 8 | 16 | 32)).then_some(AstType::Int {
                            bits: ib,
                            signed: is_,
                        })
                    } else {
                        None
                    }
                }
                _ => {
                    let it = rctx.ty_of(def);
                    if is_rs_int(&it) && !is_rs_ptr(&it) && !is_rs_usize(&it) {
                        let (ib, is_) = rs_int_bits_signed(&it);
                        if ib < cw && matches!(ib, 8 | 16 | 32) {
                            Some(AstType::Int {
                                bits: ib,
                                signed: is_,
                            })
                        } else if !cs && let Some(hi) = expr_upper_bits(def, &rctx, 0) {
                            if hi <= 0xff {
                                Some(AstType::uint(8))
                            } else if hi <= 0xffff && cw > 16 {
                                Some(AstType::uint(16))
                            } else if hi <= u128::from(u32::MAX) && cw > 32 {
                                Some(AstType::uint(32))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
            };
            if let Some(kt) = cand_k {
                let (kb, ks) = rs_int_bits_signed(&kt);
                let kmask = gndli_ir::bit_mask(kb);
                let kmax_s = (i128::MAX >> (128 - kb)) as u128;
                let ok = info.uses.iter().all(|u| match u {
                    UseKind::BoolCond => true,
                    UseKind::EqLit(v, lb) => {
                        let mv = v & gndli_ir::bit_mask((*lb).max(cw));
                        if ks { mv <= kmax_s } else { mv <= kmask }
                    }
                    UseKind::EqPeerSext(sb) => ks && *sb == kb,
                    UseKind::SextShift(sb) => ks && *sb == kb,
                    UseKind::CastTo(t) | UseKind::CoerceTo(t) => {
                        is_rs_int(t)
                            && !is_rs_ptr(t)
                            && (rs_int_bits_signed(t).0 <= kb
                                || (ks && cs && rs_int_bits_signed(t).0 >= cw)
                                || (!ks && !cs && rs_int_bits_signed(t).0 >= cw))
                    }
                    _ => false,
                });
                if ok {
                    apply_retype(name, &kt, hoisted, stmts, env, opts, RetypeFlags::default());
                    changed = true;
                    continue;
                }
            }
        }
        // 3c. Mutable `u64 -> u32` when every def fits in `u32` and every use only needs low 32 bits.
        if !cs && cw == 64 {
            let defs_ok = info.defs.iter().all(|d| {
                is_self_mask_rhs(d, name, 32)
                    || expr_upper_bits(d, &rctx, 0).is_some_and(|hi| hi <= u128::from(u32::MAX))
            });
            let uses_ok = info.uses.iter().all(|u| match u {
                UseKind::BoolCond => true,
                UseKind::CastTo(t) | UseKind::CoerceTo(t) => {
                    is_rs_int(t) && !is_rs_ptr(t) && rs_int_bits_signed(t).0 <= 32
                }
                UseKind::BitAndLit(m) => *m <= u128::from(u32::MAX),
                UseKind::ShrConst(k) => *k < 32,
                UseKind::TruncArith(tb) => *tb <= 32,
                UseKind::EqLit(v, _) => *v <= u128::from(u32::MAX),
                UseKind::OrdLit {
                    signed_cmp: false,
                    val,
                    ..
                } => *val <= u128::from(u32::MAX),
                _ => false,
            });
            if defs_ok && uses_ok {
                apply_retype(
                    name,
                    &AstType::uint(32),
                    hoisted,
                    stmts,
                    env,
                    opts,
                    RetypeFlags {
                        drop_self_mask: true,
                        ..RetypeFlags::default()
                    },
                );
                changed = true;
            }
        }
    }
    changed
}

pub(super) fn pass_align_signedness(
    func: &AstFunc,
    opts: &PrintRsOptions,
    hoisted: &mut [AstVar],
    stmts: &mut Vec<RsStmt>,
    env: &mut BTreeMap<String, AstType>,
    eligible: &BTreeSet<String>,
) -> bool {
    let mut changed = pass_align_signed_groups(func, opts, hoisted, stmts, env, eligible);
    for name in eligible {
        let Some(cur_ty) = env.get(name).cloned() else {
            continue;
        };
        if is_rs_usize(&cur_ty) {
            continue;
        }
        let (cw, cs) = rs_int_bits_signed(&cur_ty);
        if !matches!(cw, 8 | 16 | 32 | 64) {
            continue;
        }
        let rctx = RetypeCtx {
            func,
            opts,
            env,
            eligible,
        };
        let info = collect_var_info(name, hoisted, stmts, &rctx);
        if info.is_for_iv || info.defs.is_empty() || info.uses.is_empty() {
            continue;
        }
        if !cs {
            // Try `uN -> iN`.
            let s_ty = AstType::sint(cw);
            let mut score = 0i32;
            let mut ok = true;
            for d in &info.defs {
                match &d.kind {
                    AstExprKind::IntLit(_) => {}
                    AstExprKind::Cast { target, expr: inn }
                        if is_rs_int(target) && rs_int_bits_signed(target).0 == cw =>
                    {
                        let it = rctx.ty_of(inn);
                        if is_rs_int(&it)
                            && !is_rs_ptr(&it)
                            && rs_int_bits_signed(&it) == (cw, true)
                        {
                            score += 1;
                        } else if is_rs_int(&it)
                            && !is_rs_ptr(&it)
                            && rs_int_bits_signed(&it).0 > cw
                        {
                            // Truncation keeps identical low `cw` bits.
                        } else {
                            ok = false;
                        }
                    }
                    AstExprKind::Unary {
                        op: AstUnaryOp::Deref,
                        arg,
                    } if matches!(&arg.kind, AstExprKind::Cast { target: AstType::Ptr { pointee: tp, .. }, expr: inn }
                        if is_rs_int(tp) && !is_rs_ptr(tp) && !is_rs_usize(tp)
                            && rs_int_bits_signed(tp).0 == cw
                            && matches!(rctx.ty_of(inn), AstType::Ptr { pointee, .. } if rs_types_same(&pointee, &s_ty))) =>
                    {
                        score += 1;
                    }
                    AstExprKind::Binary {
                        op: AstBinaryOp::Add | AstBinaryOp::Sub,
                        lhs,
                        rhs,
                    } if rs_int_bits_signed(&d.ty).0 == cw => {
                        let rhs_ok = matches!(rhs.kind, AstExprKind::IntLit(k) if k <= MAX_SMALL_SIGNED_STEP)
                            || rctx.ty_of(rhs) == AstType::Bool
                            || matches!(&rhs.kind, AstExprKind::Cast { expr: inn, .. } if rctx.ty_of(inn) == AstType::Bool);
                        let lhs_self = matches!(&lhs.kind, AstExprKind::Var(n) if n == name);
                        let lhs_signed = rs_types_same(&rctx.ty_of(lhs), &s_ty)
                            || matches!(&lhs.kind, AstExprKind::Cast { target, expr: inn }
                                if is_rs_int(target) && !is_rs_ptr(target) && !is_rs_usize(target)
                                    && rs_int_bits_signed(target).0 == cw
                                    && rs_types_same(&rctx.ty_of(inn), &s_ty));
                        if rhs_ok && lhs_signed {
                            score += 1;
                        } else if !(rhs_ok && lhs_self) {
                            ok = false;
                        }
                    }
                    _ => {
                        let dt = rctx.ty_of(d);
                        if rs_types_same(&dt, &s_ty) {
                            score += 1;
                        } else if is_rs_int(&dt)
                            && !is_rs_ptr(&dt)
                            && !is_rs_usize(&dt)
                            && rs_int_bits_signed(&dt).0 > cw
                        {
                            // Implicit truncation keeps identical low `cw` bits.
                        } else if matches!(&d.kind, AstExprKind::Var(vn) if rctx.eligible.contains(vn) && rs_types_same(&dt, &cur_ty))
                        {
                            score -= 1;
                        } else {
                            ok = false;
                        }
                    }
                }
                if !ok {
                    break;
                }
            }
            if ok {
                for u in &info.uses {
                    match u {
                        UseKind::CastTo(t) | UseKind::CoerceTo(t) => {
                            if rs_types_same(t, &s_ty) {
                                score += 1;
                            } else if rs_types_same(t, &cur_ty) {
                                score -= 1;
                            } else {
                                ok = false;
                            }
                        }
                        UseKind::EqLit(v, lb) => {
                            let max_s = (i128::MAX >> (128 - cw)) as u128;
                            if *lb > cw && (*v & gndli_ir::bit_mask(*lb)) > max_s {
                                ok = false;
                            }
                        }
                        UseKind::BoolCond | UseKind::SwitchSel => {}
                        UseKind::AddSubSmallLit { bits, .. } if *bits == cw => {}
                        UseKind::AddSubBool { is_self_def: true } => {}
                        _ => ok = false,
                    }
                    if !ok {
                        break;
                    }
                }
            }
            if ok && score > 0 {
                apply_retype(
                    name,
                    &s_ty,
                    hoisted,
                    stmts,
                    env,
                    opts,
                    RetypeFlags::default(),
                );
                changed = true;
            }
        } else {
            // Try `iN -> uN` (only when NO arithmetic, so we never introduce `wrapping_*`).
            let u_ty = AstType::uint(cw);
            let mut score = 0i32;
            let mut ok = true;
            for d in &info.defs {
                match &d.kind {
                    AstExprKind::IntLit(_) => {}
                    AstExprKind::Cast { target, expr: inn }
                        if is_rs_int(target) && rs_int_bits_signed(target).0 == cw =>
                    {
                        let it = rctx.ty_of(inn);
                        if rs_types_same(&it, &u_ty) {
                            score += 1;
                        } else if is_rs_int(&it)
                            && !is_rs_ptr(&it)
                            && !is_rs_usize(&it)
                            && rs_int_bits_signed(&it).0 > cw
                        {
                            // Truncation keeps identical low `cw` bits.
                        } else {
                            ok = false;
                        }
                    }
                    _ if rs_types_same(&rctx.ty_of(d), &u_ty) => score += 1,
                    _ if {
                        let dt = rctx.ty_of(d);
                        is_rs_int(&dt)
                            && !is_rs_ptr(&dt)
                            && !is_rs_usize(&dt)
                            && rs_int_bits_signed(&dt).0 > cw
                    } => {}
                    _ => ok = false,
                }
                if !ok {
                    break;
                }
            }
            if ok {
                for u in &info.uses {
                    match u {
                        UseKind::CastTo(t) | UseKind::CoerceTo(t) if rs_types_same(t, &u_ty) => {
                            score += 1;
                        }
                        UseKind::EqLit(v, lb)
                            if *lb <= cw
                                || (*v & gndli_ir::bit_mask(*lb))
                                    <= (i128::MAX >> (128 - cw)) as u128 => {}
                        UseKind::BoolCond | UseKind::SwitchSel => {}
                        _ => ok = false,
                    }
                    if !ok {
                        break;
                    }
                }
            }
            if ok && score > 0 {
                apply_retype(
                    name,
                    &u_ty,
                    hoisted,
                    stmts,
                    env,
                    opts,
                    RetypeFlags::default(),
                );
                changed = true;
            }
        }
    }
    changed
}

pub(super) fn pass_widen_narrow_locals(
    func: &AstFunc,
    opts: &PrintRsOptions,
    hoisted: &mut [AstVar],
    stmts: &mut Vec<RsStmt>,
    env: &mut BTreeMap<String, AstType>,
    eligible: &BTreeSet<String>,
) -> bool {
    let mut changed = false;
    for name in eligible {
        let Some(cur_ty) = env.get(name).cloned() else {
            continue;
        };
        if is_rs_usize(&cur_ty) {
            continue;
        }
        let (cw, cs) = rs_int_bits_signed(&cur_ty);
        if cs || !matches!(cw, 8 | 16) {
            continue;
        }
        let rctx = RetypeCtx {
            func,
            opts,
            env,
            eligible,
        };
        let info = collect_var_info(name, hoisted, stmts, &rctx);
        if info.is_for_iv || info.is_hoisted || info.defs.len() != 1 || info.uses.is_empty() {
            continue;
        }
        let cmask = gndli_ir::bit_mask(cw);
        let mut target_w: Option<u16> = None;
        let mut cast_uses = 0usize;
        let mut ok = true;
        for u in &info.uses {
            match u {
                UseKind::CastTo(t)
                    if is_rs_int(t)
                        && !is_rs_ptr(t)
                        && !is_rs_usize(t)
                        && !rs_int_bits_signed(t).1
                        && matches!(rs_int_bits_signed(t).0, 32 | 64) =>
                {
                    let tw = rs_int_bits_signed(t).0;
                    match target_w {
                        None => target_w = Some(tw),
                        Some(prev) if prev == tw => {}
                        _ => ok = false,
                    }
                    cast_uses += 1;
                }
                UseKind::ShlConst(ew) | UseKind::BitOrXor(ew)
                    if *ew > cw && matches!(*ew, 32 | 64) =>
                {
                    match target_w {
                        None => target_w = Some(*ew),
                        Some(prev) if prev == *ew => {}
                        _ => ok = false,
                    }
                    cast_uses += 1;
                }
                UseKind::ShrConst(k) if *k < u32::from(cw) => {}
                UseKind::BitAndLit(m) if *m <= cmask => {}
                UseKind::IndexVar => {}
                _ => ok = false,
            }
            if !ok {
                break;
            }
        }
        let Some(tw) = target_w else {
            continue;
        };
        if !ok {
            continue;
        }
        let def = info.defs[0];
        let masked_from_tw = match &def.kind {
            AstExprKind::Cast { target, expr: inn } => {
                is_rs_int(target)
                    && rs_int_bits_signed(target) == (cw, false)
                    && rs_types_same(&rctx.ty_of(inn), &AstType::uint(tw))
                    && expr_upper_bits(inn, &rctx, 0).is_some_and(|hi| hi <= cmask)
            }
            _ => {
                rs_types_same(&rctx.ty_of(def), &AstType::uint(tw))
                    && expr_upper_bits(def, &rctx, 0).is_some_and(|hi| hi <= cmask)
            }
        };
        if (masked_from_tw && cast_uses >= 1) || cast_uses >= 2 {
            apply_retype(
                name,
                &AstType::uint(tw),
                hoisted,
                stmts,
                env,
                opts,
                RetypeFlags {
                    peel_narrow_cast: masked_from_tw,
                    preserve_trunc_bits: (!masked_from_tw).then_some(cw),
                    ..RetypeFlags::default()
                },
            );
            changed = true;
        }
    }
    changed
}

pub(super) fn pass_promote_usize(
    func: &AstFunc,
    opts: &PrintRsOptions,
    hoisted: &mut [AstVar],
    stmts: &mut Vec<RsStmt>,
    env: &mut BTreeMap<String, AstType>,
    eligible: &BTreeSet<String>,
) {
    let pb = if opts.ptr_bits == 64 { 64u16 } else { 32u16 };
    let uty = rs_usize_ty();
    let pmask = gndli_ir::bit_mask(pb);
    for _ in 0..6 {
        let mut any = false;
        for name in eligible {
            let Some(cur_ty) = env.get(name).cloned() else {
                continue;
            };
            if !is_rs_int(&cur_ty) || is_rs_ptr(&cur_ty) || is_rs_usize(&cur_ty) {
                continue;
            }
            let (cw, cs) = rs_int_bits_signed(&cur_ty);
            // Only promote exact pointer-width unsigned locals (never `u64` on 32-bit/unknown).
            if cs || cw != pb {
                continue;
            }
            let rctx = RetypeCtx {
                func,
                opts,
                env,
                eligible,
            };
            let info = collect_var_info(name, hoisted, stmts, &rctx);
            if info.uses.is_empty() {
                continue;
            }
            let mut idx_uses = 0i32;
            let mut cost = 0i32;
            let mut ok = true;
            for d in &info.defs {
                match &d.kind {
                    AstExprKind::IntLit(v) if *v <= pmask => {}
                    AstExprKind::Binary {
                        op: AstBinaryOp::Add | AstBinaryOp::Sub,
                        lhs,
                        rhs,
                    } if matches!(rhs.kind, AstExprKind::IntLit(k) if k <= MAX_SMALL_SIGNED_STEP)
                        && (matches!(&lhs.kind, AstExprKind::Var(n) if n == name)
                            || is_rs_usize(&rctx.ty_of(lhs))) =>
                    {
                        // On unknown/32-bit `ptr_bits`, skip arithmetic to avoid 32-vs-64-bit
                        // wraparound divergence if compiled on a 64-bit host.
                        if opts.ptr_bits != 64 {
                            ok = false;
                        }
                    }
                    _ => {
                        let dt = rctx.ty_of(d);
                        if is_rs_usize(&dt) {
                            // free
                        } else if rs_types_same(&dt, &cur_ty) {
                            cost += 1;
                        } else if is_rs_int(&dt)
                            && !is_rs_ptr(&dt)
                            && !rs_int_bits_signed(&dt).1
                            && (opts.ptr_bits == 64 || rs_int_bits_signed(&dt).0 <= pb)
                        {
                            // already needed a cast to `cur_ty`
                        } else {
                            ok = false;
                        }
                    }
                }
                if !ok {
                    break;
                }
            }
            if !ok {
                continue;
            }
            for u in &info.uses {
                match u {
                    UseKind::IndexVar => idx_uses += 1,
                    UseKind::IndexAddSub if opts.ptr_bits == 64 => idx_uses += 1,
                    UseKind::BoolCond => {}
                    UseKind::EqLit(v, _) if *v <= pmask => {}
                    UseKind::OrdLit {
                        signed_cmp: false,
                        val,
                        ..
                    } if *val <= pmask => {}
                    UseKind::AddSubSmallLit { .. } if opts.ptr_bits == 64 => {}
                    UseKind::CastTo(t) | UseKind::CoerceTo(t) => {
                        if is_rs_usize(t) {
                            idx_uses += 1;
                        } else if rs_types_same(t, &cur_ty) {
                            cost += 1;
                        } else if is_rs_int(t) && !is_rs_ptr(t) {
                            // already a cast (e.g. `as i32`, `as u8`)
                        } else {
                            ok = false;
                        }
                    }
                    UseKind::Other => {
                        if opts.ptr_bits == 64 {
                            cost += 1;
                        } else {
                            ok = false;
                        }
                    }
                    _ => ok = false,
                }
                if !ok {
                    break;
                }
            }
            if ok && idx_uses >= 1 && idx_uses - cost >= 1 {
                apply_retype(
                    name,
                    &uty,
                    hoisted,
                    stmts,
                    env,
                    opts,
                    RetypeFlags::default(),
                );
                any = true;
            }
        }
        if !any {
            break;
        }
    }
}

/// Simultaneously flip connected groups of `u32` (or `uN`) locals to `iN` when every def/use is
/// `iN`-compatible assuming the group flips together (e.g. `v = -56; t = v + 16; v = t; if t > 0`).
fn pass_align_signed_groups(
    func: &AstFunc,
    opts: &PrintRsOptions,
    hoisted: &mut [AstVar],
    stmts: &mut Vec<RsStmt>,
    env: &mut BTreeMap<String, AstType>,
    eligible: &BTreeSet<String>,
) -> bool {
    let mut changed = false;
    for cw in [32u16, 64u16] {
        let u_ty = AstType::uint(cw);
        let s_ty = AstType::sint(cw);
        let rctx = RetypeCtx {
            func,
            opts,
            env,
            eligible,
        };
        let mut group: BTreeSet<String> = eligible
            .iter()
            .filter(|n| env.get(*n).is_some_and(|t| rs_types_same(t, &u_ty)))
            .cloned()
            .collect();
        if group.len() < 2 {
            continue;
        }
        let mut infos = BTreeMap::new();
        for n in &group {
            infos.insert(n.clone(), collect_var_info(n, hoisted, stmts, &rctx));
        }
        // Greatest fixpoint: retain only locals whose every def/use is sound when `group` is `iN`.
        loop {
            let prev = group.len();
            let snap = group.clone();
            group.retain(|n| {
                let info = &infos[n];
                if info.is_for_iv || info.defs.is_empty() || info.uses.is_empty() {
                    return false;
                }
                let defs_ok = info.defs.iter().all(|d| match &d.kind {
                    AstExprKind::IntLit(_) => true,
                    AstExprKind::Var(vn) => {
                        snap.contains(vn) || rs_types_same(&rctx.ty_of(d), &s_ty)
                    }
                    AstExprKind::Cast { target, expr: inn }
                        if is_rs_int(target) && rs_int_bits_signed(target).0 == cw =>
                    {
                        let it = rctx.ty_of(inn);
                        is_rs_int(&it)
                            && !is_rs_ptr(&it)
                            && (rs_int_bits_signed(&it) == (cw, true)
                                || rs_int_bits_signed(&it).0 > cw)
                    }
                    AstExprKind::Binary {
                        op: AstBinaryOp::Add | AstBinaryOp::Sub,
                        lhs,
                        rhs,
                    } if rs_int_bits_signed(&d.ty).0 == cw
                        && matches!(rhs.kind, AstExprKind::IntLit(k) if k <= MAX_SMALL_SIGNED_STEP) =>
                    {
                        matches!(&lhs.kind, AstExprKind::Var(vn) if snap.contains(vn))
                            || rs_types_same(&rctx.ty_of(lhs), &s_ty)
                            || matches!(&lhs.kind, AstExprKind::Cast { target, expr: inn }
                                if is_rs_int(target) && !is_rs_ptr(target) && !is_rs_usize(target)
                                    && rs_int_bits_signed(target).0 == cw
                                    && rs_types_same(&rctx.ty_of(inn), &s_ty))
                    }
                    _ => rs_types_same(&rctx.ty_of(d), &s_ty),
                });
                let uses_ok = info.uses.iter().all(|u| match u {
                    UseKind::CastTo(t) | UseKind::CoerceTo(t) => {
                        rs_types_same(t, &s_ty) || rs_types_same(t, &u_ty)
                    }
                    UseKind::EqLit(v, lb) => {
                        *lb <= cw
                            || (*v & gndli_ir::bit_mask(*lb)) <= (i128::MAX >> (128 - cw)) as u128
                    }
                    UseKind::BoolCond | UseKind::SwitchSel => true,
                    UseKind::AddSubSmallLit { bits } => *bits == cw,
                    UseKind::AddSubBool { is_self_def: true } => true,
                    _ => false,
                });
                defs_ok && uses_ok
            });
            if group.len() == prev {
                break;
            }
        }
        // Build undirected def-edge graph inside `group` and flip components with net `score > 0`.
        let mut adj: BTreeMap<String, BTreeSet<String>> =
            group.iter().map(|n| (n.clone(), BTreeSet::new())).collect();
        let mut intra_copy_uses: BTreeMap<String, i32> = BTreeMap::new();
        for n in &group {
            for d in &infos[n].defs {
                match &d.kind {
                    AstExprKind::Var(vn) if group.contains(vn) && vn != n => {
                        adj.entry(n.clone()).or_default().insert(vn.clone());
                        adj.entry(vn.clone()).or_default().insert(n.clone());
                        *intra_copy_uses.entry(vn.clone()).or_insert(0) += 1;
                    }
                    AstExprKind::Binary { lhs, .. } => {
                        if let AstExprKind::Var(vn) = &lhs.kind
                            && group.contains(vn)
                            && vn != n
                        {
                            adj.entry(n.clone()).or_default().insert(vn.clone());
                            adj.entry(vn.clone()).or_default().insert(n.clone());
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut to_flip = Vec::new();
        let mut seen = BTreeSet::new();
        for start in &group {
            if !seen.insert(start.clone()) {
                continue;
            }
            let mut comp = Vec::new();
            let mut stack = vec![start.clone()];
            while let Some(u) = stack.pop() {
                comp.push(u.clone());
                if let Some(nbrs) = adj.get(&u) {
                    for w in nbrs {
                        if seen.insert(w.clone()) {
                            stack.push(w.clone());
                        }
                    }
                }
            }
            if comp.len() < 2 {
                continue;
            }
            let mut score = 0i32;
            for n in &comp {
                let info = &infos[n];
                for d in &info.defs {
                    if rs_types_same(&rctx.ty_of(d), &s_ty)
                        || matches!(&d.kind, AstExprKind::Cast { expr: inn, .. } if rs_types_same(&rctx.ty_of(inn), &s_ty))
                        || matches!(&d.kind, AstExprKind::Binary { lhs, .. }
                            if rs_types_same(&rctx.ty_of(lhs), &s_ty)
                                || matches!(&lhs.kind, AstExprKind::Cast { expr: inn, .. } if rs_types_same(&rctx.ty_of(inn), &s_ty)))
                    {
                        score += 1;
                    }
                }
                for u in &info.uses {
                    if let UseKind::CastTo(t) | UseKind::CoerceTo(t) = u {
                        if rs_types_same(t, &s_ty) {
                            score += 1;
                        } else if rs_types_same(t, &u_ty) {
                            score -= 1;
                        }
                    }
                }
                score += intra_copy_uses.get(n).copied().unwrap_or(0);
            }
            if score > 0 {
                comp.sort();
                to_flip.extend(comp);
            }
        }
        drop(infos);
        for n in to_flip {
            apply_retype(&n, &s_ty, hoisted, stmts, env, opts, RetypeFlags::default());
            changed = true;
        }
    }
    changed
}

/// Retype single-assignment pointer-width unsigned locals initialized from a pointer/array whose
/// every use is a cast/coercion back to a pointer (e.g. `let p = ipad.as_mut_ptr() as u64;`).
pub(super) fn pass_promote_ptr_locals(
    func: &AstFunc,
    opts: &PrintRsOptions,
    hoisted: &mut [AstVar],
    stmts: &mut Vec<RsStmt>,
    env: &mut BTreeMap<String, AstType>,
    eligible: &BTreeSet<String>,
) {
    let pb = if opts.ptr_bits == 32 { 32u16 } else { 64u16 };
    for name in eligible {
        let Some(cur_ty) = env.get(name).cloned() else {
            continue;
        };
        if !is_rs_int(&cur_ty) || is_rs_usize(&cur_ty) || rs_int_bits_signed(&cur_ty) != (pb, false)
        {
            continue;
        }
        let rctx = RetypeCtx {
            func,
            opts,
            env,
            eligible,
        };
        let info = collect_var_info(name, hoisted, stmts, &rctx);
        if info.is_for_iv || info.is_hoisted || info.defs.len() != 1 || info.uses.is_empty() {
            continue;
        }
        let mut src = info.defs[0];
        if let AstExprKind::Cast { target, expr: inn } = &src.kind
            && is_rs_int(target)
            && rs_int_bits_signed(target).0 == pb
        {
            src = inn;
        }
        let ptr_ty = match rctx.ty_of(src) {
            AstType::Array { elem, .. } => AstType::ptr(*elem),
            t @ AstType::Ptr { .. } => t,
            _ => continue,
        };
        let all_ptr_uses = info.uses.iter().all(|u| match u {
            UseKind::CastTo(t) | UseKind::CoerceTo(t) => {
                is_rs_ptr(t) && !matches!(t, AstType::Array { .. })
            }
            _ => false,
        });
        if all_ptr_uses {
            apply_retype(
                name,
                &ptr_ty,
                hoisted,
                stmts,
                env,
                opts,
                RetypeFlags::default(),
            );
        }
    }
}
