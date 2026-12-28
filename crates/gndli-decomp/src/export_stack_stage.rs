// SPDX-License-Identifier: MIT OR Apache-2.0
//! Caller-to-callee stack-argument staging for exported C11 and Rust translation units.
//!
//! Split from [`crate::export_stack_args`] to keep both modules well below the LOC limit.

use core::fmt::Write as _;
use std::collections::BTreeMap;

use gndli_core::{Address, ArchId, ProgramView};

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType};
use crate::export_stack_args::{
    COPY_HELPER, MAX_STAGE_BYTES, STACK_FRAME_POS_SLACK, STAGE_BUF, STAGE_LEN,
    collect_stack_ptr_aliases, stack_store_range_alias,
};

/// Maximum AST recursion depth for stack-argument staging scans.
const MAX_STAGE_DEPTH: usize = 256;

/// Maximum non-call local assignments skipped when scanning backward for outgoing stack stores.
const MAX_SKIPPED_ASSIGNS: usize = 24;

/// Maximum preceding stack stores inspected before a single call site.
const MAX_SCAN_STORES: usize = 24;

/// Maximum trailing parameter registers considered when recognizing a variadic save area.
const MAX_SAVE_AREA_REGS: u64 = 8;

#[derive(Clone, Copy, Debug)]
struct CalleeStackReq {
    dst_off: u64,
    max_copy: u64,
}

struct StageCtx<'a> {
    caller_len: u64,
    ptr_bytes: u64,
    aliases: &'a BTreeMap<String, u64>,
    by_addr: &'a BTreeMap<Address, CalleeStackReq>,
    by_name: &'a BTreeMap<String, CalleeStackReq>,
    for_rust: bool,
}

/// Instrument `funcs` in place to forward caller stack-passed arguments into callees that read
/// above their entry stack pointer (or walk a variadic register-save area immediately below entry
/// SP into caller overflow arguments). Returns the C11 static helper/buffer declarations (empty
/// when no exported function needs forwarding).
pub(crate) fn instrument_stack_args(
    view: &ProgramView,
    emitted_names: &BTreeMap<Address, String>,
    funcs: &mut [AstFunc],
) -> String {
    instrument_stack_args_inner(view, emitted_names, funcs, false)
}

/// Rust Edition 2024 variant of [`instrument_stack_args`], returning static buffer + helper defs.
pub(crate) fn instrument_stack_args_rs(
    view: &ProgramView,
    emitted_names: &BTreeMap<Address, String>,
    funcs: &mut [AstFunc],
) -> String {
    instrument_stack_args_inner(view, emitted_names, funcs, true)
}

fn instrument_stack_args_inner(
    view: &ProgramView,
    emitted_names: &BTreeMap<Address, String>,
    funcs: &mut [AstFunc],
    for_rust: bool,
) -> String {
    let ptr_bytes = u64::from(view.default_space().map_or(8u8, |s| s.addr_bytes.max(1)));
    // x86 / x86_64 push the return address onto the stack on `call`; RISC link-register ISAs do not.
    let ret_slot_bytes = if matches!(view.arch(), ArchId::X86 | ArchId::X86_64) {
        ptr_bytes
    } else {
        0
    };

    let mut reqs_by_addr: BTreeMap<Address, CalleeStackReq> = BTreeMap::new();
    let mut reqs_by_name: BTreeMap<String, CalleeStackReq> = BTreeMap::new();

    for f in funcs.iter() {
        let Some(frame_len) = stack_frame_len(f) else {
            continue;
        };
        if frame_len <= STACK_FRAME_POS_SLACK + ret_slot_bytes {
            continue;
        }
        let sp_base = frame_len - STACK_FRAME_POS_SLACK;
        let arg_base = sp_base + ret_slot_bytes;
        let needs_args = stmts_read_stack_at_or_above(&f.body, arg_base, 0)
            || (ret_slot_bytes == 0 && has_variadic_save_area_at_sp_base(f, sp_base, ptr_bytes));
        if needs_args {
            let req = CalleeStackReq {
                dst_off: arg_base,
                max_copy: (frame_len - arg_base).min(MAX_STAGE_BYTES),
            };
            reqs_by_addr.insert(f.entry, req);
            reqs_by_name.insert(f.name.clone(), req);
            if let Some(sym) = emitted_names.get(&f.entry) {
                reqs_by_name.insert(sym.clone(), req);
            }
        }
    }

    if reqs_by_addr.is_empty() {
        return String::new();
    }

    let mut any_instrumented = false;
    for f in funcs.iter_mut() {
        if let Some(caller_len) = stack_frame_len(f) {
            let mut raw_aliases: BTreeMap<String, Option<u64>> = BTreeMap::new();
            collect_stack_ptr_aliases(&f.body, &mut raw_aliases, 0);
            let aliases: BTreeMap<String, u64> = raw_aliases
                .into_iter()
                .filter_map(|(k, v)| v.map(|off| (k, off)))
                .collect();
            let ctx = StageCtx {
                caller_len,
                ptr_bytes,
                aliases: &aliases,
                by_addr: &reqs_by_addr,
                by_name: &reqs_by_name,
                for_rust,
            };
            if stage_caller_stmts(&mut f.body, &ctx, 0) {
                any_instrumented = true;
            }
        }
        if let Some(&req) = reqs_by_addr.get(&f.entry) {
            let raw = if for_rust {
                format!(
                    "{{ let __n = if {STAGE_LEN} < {}usize {{ {STAGE_LEN} }} else {{ {}usize }}; {COPY_HELPER}(stack_frame.as_mut_ptr().wrapping_add({}usize), (&raw const {STAGE_BUF}) as *const u8, __n); {STAGE_LEN} = 0; }}",
                    req.max_copy, req.max_copy, req.dst_off
                )
            } else {
                format!(
                    "{COPY_HELPER}(stack_frame + {}ULL, {STAGE_BUF}, {STAGE_LEN} < {}ULL ? {STAGE_LEN} : {}ULL); {STAGE_LEN} = 0",
                    req.dst_off, req.max_copy, req.max_copy
                )
            };
            let load_stmt = AstStmt::new(
                AstStmtKind::Expr(AstExpr::new(
                    AstExprKind::Raw(raw),
                    AstType::Void,
                    Some(f.entry),
                )),
                Some(f.entry),
            );
            f.body.insert(0, load_stmt);
            any_instrumented = true;
        }
    }

    if !any_instrumented {
        return String::new();
    }

    let mut out = String::new();
    if for_rust {
        let _ok = writeln!(
            out,
            "static mut {STAGE_BUF}: [u8; {MAX_STAGE_BYTES}] = [0u8; {MAX_STAGE_BYTES}];"
        );
        let _ok = writeln!(out, "static mut {STAGE_LEN}: usize = 0;");
        let _ok = writeln!(
            out,
            "unsafe fn {COPY_HELPER}(dst: *mut u8, src: *const u8, n: usize) {{ let mut i = 0usize; while i < n {{ *dst.wrapping_add(i) = *src.wrapping_add(i); i += 1; }} }}"
        );
    } else {
        let _ok = writeln!(out, "static uint8_t {STAGE_BUF}[{MAX_STAGE_BYTES}];");
        let _ok = writeln!(out, "static size_t {STAGE_LEN} = 0;");
        let _ok = writeln!(
            out,
            "static inline void {COPY_HELPER}(uint8_t *dst, const uint8_t *src, size_t n) {{ for (size_t i = 0; i < n; i++) {{ dst[i] = src[i]; }} }}"
        );
    }
    out
}

/// Detect RISC-V / ARM / AArch64 variadic callees that spill their trailing formal parameter(s)
/// into `[sp_base - k * ptr_bytes, sp_base)` (specifically storing the last parameter right at
/// `sp_base - ptr_bytes`) and take a pointer into that save area to walk forward past `sp_base`
/// into caller-supplied overflow stack arguments (without an explicit `stack_frame + sp_base`
/// literal in the AST).
fn has_variadic_save_area_at_sp_base(f: &AstFunc, sp_base: u64, ptr_bytes: u64) -> bool {
    if f.params.len() < 2 || sp_base < ptr_bytes {
        return false;
    }
    let Some(last_param) = f.params.last() else {
        return false;
    };
    let top_slot = sp_base - ptr_bytes;
    let min_save = sp_base.saturating_sub(MAX_SAVE_AREA_REGS.saturating_mul(ptr_bytes));
    let mut raw_aliases: BTreeMap<String, Option<u64>> = BTreeMap::new();
    collect_stack_ptr_aliases(&f.body, &mut raw_aliases, 0);
    let aliases: BTreeMap<String, u64> = raw_aliases
        .into_iter()
        .filter_map(|(k, v)| v.map(|off| (k, off)))
        .collect();
    let mut saved_last_at_top = false;
    let mut saved_param_slots = 0usize;
    let mut has_cursor_into_save = false;
    fn peel(mut e: &AstExpr) -> &AstExpr {
        while let AstExprKind::Cast { expr: inn, .. } = &e.kind {
            e = inn;
        }
        e
    }
    for s in &f.body {
        match &s.kind {
            AstStmtKind::Assign { lhs, rhs } => {
                if let Some((lo, hi)) = stack_store_range_alias(s, &aliases)
                    && lo >= min_save
                    && hi <= sp_base
                    && let AstExprKind::Var(rn) = &peel(rhs).kind
                    && f.params.iter().any(|p| &p.name == rn)
                {
                    saved_param_slots += 1;
                    if lo == top_slot && rn == &last_param.name {
                        saved_last_at_top = true;
                    }
                } else if matches!(lhs.kind, AstExprKind::Var(_))
                    && let Some(off) = eval_stack_frame_offset(rhs)
                    && off >= 0
                    && (min_save..sp_base).contains(&(off as u64))
                {
                    has_cursor_into_save = true;
                }
            }
            AstStmtKind::VarDecl { init: Some(e), .. } => {
                if let Some(off) = eval_stack_frame_offset(e)
                    && off >= 0
                    && (min_save..sp_base).contains(&(off as u64))
                {
                    has_cursor_into_save = true;
                }
            }
            _ => {}
        }
    }
    saved_last_at_top && saved_param_slots >= 2 && has_cursor_into_save
}

pub(crate) fn stack_frame_len(f: &AstFunc) -> Option<u64> {
    f.locals.iter().find_map(|v| {
        if v.name == "stack_frame"
            && let AstType::Array { elem, len } = &v.ty
            && matches!(elem.as_ref(), AstType::Int { bits: 8, .. })
        {
            Some(*len)
        } else {
            None
        }
    })
}

/// Evaluate `stack_frame + c` (including nested `+/- const` and casts) to its byte offset.
pub(crate) fn eval_stack_frame_offset(expr: &AstExpr) -> Option<i64> {
    match &expr.kind {
        AstExprKind::Var(n) if n == "stack_frame" => Some(0),
        AstExprKind::Cast { expr: inner, .. } => eval_stack_frame_offset(inner),
        AstExprKind::Binary { op, lhs, rhs } => match op {
            AstBinaryOp::Add => {
                if let (Some(base), AstExprKind::IntLit(c)) =
                    (eval_stack_frame_offset(lhs), &rhs.kind)
                {
                    let delta = *c as u64 as i64;
                    base.checked_add(delta)
                } else if let (AstExprKind::IntLit(c), Some(base)) =
                    (&lhs.kind, eval_stack_frame_offset(rhs))
                {
                    let delta = *c as u64 as i64;
                    base.checked_add(delta)
                } else {
                    None
                }
            }
            AstBinaryOp::Sub => {
                if let (Some(base), AstExprKind::IntLit(c)) =
                    (eval_stack_frame_offset(lhs), &rhs.kind)
                {
                    let delta = *c as u64 as i64;
                    base.checked_sub(delta)
                } else {
                    None
                }
            }
            _ => None,
        },
        _ => None,
    }
}

fn expr_reads_stack_at_or_above(root: &AstExpr, threshold: u64) -> bool {
    let mut stack = vec![root];
    while let Some(e) = stack.pop() {
        if let Some(off) = eval_stack_frame_offset(e) {
            if off >= 0 && (off as u64) >= threshold {
                return true;
            }
            continue;
        }
        match &e.kind {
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

fn stmts_read_stack_at_or_above(stmts: &[AstStmt], threshold: u64, depth: usize) -> bool {
    if depth > MAX_STAGE_DEPTH {
        return false;
    }
    for s in stmts {
        match &s.kind {
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => {
                if expr_reads_stack_at_or_above(e, threshold) {
                    return true;
                }
            }
            AstStmtKind::Assign { lhs, rhs } => {
                if expr_reads_stack_at_or_above(lhs, threshold)
                    || expr_reads_stack_at_or_above(rhs, threshold)
                {
                    return true;
                }
            }
            AstStmtKind::VarDecl { init: Some(e), .. } => {
                if expr_reads_stack_at_or_above(e, threshold) {
                    return true;
                }
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                if expr_reads_stack_at_or_above(cond, threshold)
                    || stmts_read_stack_at_or_above(then_body, threshold, depth + 1)
                    || else_body
                        .as_deref()
                        .is_some_and(|eb| stmts_read_stack_at_or_above(eb, threshold, depth + 1))
                {
                    return true;
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                if expr_reads_stack_at_or_above(cond, threshold)
                    || stmts_read_stack_at_or_above(body, threshold, depth + 1)
                {
                    return true;
                }
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if init.as_deref().is_some_and(|i| {
                    stmts_read_stack_at_or_above(core::slice::from_ref(i), threshold, depth + 1)
                }) || cond
                    .as_ref()
                    .is_some_and(|c| expr_reads_stack_at_or_above(c, threshold))
                    || step.as_deref().is_some_and(|st| {
                        stmts_read_stack_at_or_above(
                            core::slice::from_ref(st),
                            threshold,
                            depth + 1,
                        )
                    })
                    || stmts_read_stack_at_or_above(body, threshold, depth + 1)
                {
                    return true;
                }
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                if expr_reads_stack_at_or_above(selector, threshold)
                    || arms
                        .iter()
                        .any(|a| stmts_read_stack_at_or_above(&a.body, threshold, depth + 1))
                    || default
                        .as_deref()
                        .is_some_and(|d| stmts_read_stack_at_or_above(d, threshold, depth + 1))
                {
                    return true;
                }
            }
            AstStmtKind::Block(inner)
                if stmts_read_stack_at_or_above(inner, threshold, depth + 1) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn direct_call_matches(
    stmt: &AstStmt,
    by_addr: &BTreeMap<Address, CalleeStackReq>,
    by_name: &BTreeMap<String, CalleeStackReq>,
) -> Option<CalleeStackReq> {
    let call_expr = match &stmt.kind {
        AstStmtKind::Expr(e) => e,
        AstStmtKind::Assign { rhs, .. } => rhs,
        AstStmtKind::VarDecl { init: Some(e), .. } => e,
        _ => return None,
    };
    let AstExprKind::Call {
        callee,
        target_addr,
        ..
    } = &call_expr.kind
    else {
        return None;
    };
    if let Some(a) = target_addr
        && let Some(&req) = by_addr.get(a)
    {
        return Some(req);
    }
    if let AstExprKind::Global { name, addr } = &callee.kind {
        return by_addr.get(addr).or_else(|| by_name.get(name)).copied();
    }
    None
}

pub(crate) fn expr_has_call(root: &AstExpr) -> bool {
    let mut stack = vec![root];
    while let Some(e) = stack.pop() {
        match &e.kind {
            AstExprKind::Call { .. } => return true,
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
            _ => {}
        }
    }
    false
}

/// Find the outgoing stack-argument byte range `[lo, hi)` immediately preceding `stmts[call_idx]`.
///
/// Compilers routinely schedule outgoing stack-argument stores out of offset order (e.g. `sp+8`,
/// `sp+16`, `sp+0` on AArch64 `-O2`) and store `sp+0` through a hoisted pointer alias (`*var_9`),
/// with 4-byte writes occupying 8-byte aligned slots on 64-bit ABIs. Collect the preceding
/// non-call-separated stack stores, sort by offset, and return the contiguous cluster (allowing
/// up to `max(8, ptr_bytes)` slot-padding gap) containing the most-recent store before the call.
fn find_outgoing_stage_range(
    stmts: &[AstStmt],
    call_idx: usize,
    max_copy: u64,
    ctx: &StageCtx<'_>,
) -> Option<(u64, u64)> {
    let mut stores: Vec<(u64, u64)> = Vec::new();
    let mut j = call_idx;
    let mut skipped_assigns = 0usize;
    let slot = ctx.ptr_bytes.clamp(4, 8);
    while j > 0 && skipped_assigns <= MAX_SKIPPED_ASSIGNS && stores.len() < MAX_SCAN_STORES {
        j -= 1;
        if let Some((lo, hi)) = stack_store_range_alias(&stmts[j], ctx.aliases) {
            if hi > ctx.caller_len {
                break;
            }
            let padded_hi = lo
                .saturating_add(hi.saturating_sub(lo).max(slot))
                .min(ctx.caller_len);
            stores.push((lo, padded_hi));
            continue;
        }
        // Allow skipping interleaved local-register loads/computations (no calls) emitted between
        // chunks of a multi-word struct copy or variadic argument setup onto the outgoing stack.
        let is_pure_local = match &stmts[j].kind {
            AstStmtKind::Assign { lhs, rhs } => {
                matches!(lhs.kind, AstExprKind::Var(_)) && !expr_has_call(rhs)
            }
            AstStmtKind::VarDecl {
                init: Some(rhs), ..
            } => !expr_has_call(rhs),
            AstStmtKind::VarDecl { init: None, .. } => true,
            _ => false,
        };
        if is_pure_local {
            skipped_assigns += 1;
            continue;
        }
        break;
    }
    let &anchor = stores.first()?;
    stores.sort_unstable();
    let gap = slot.max(8);
    // Partition sorted stores into contiguous clusters (gap <= `gap`) and select the cluster
    // containing the store closest to the call site (lowest offset in that cluster is `call_sp`).
    let mut cur_lo = stores[0].0;
    let mut cur_hi = stores[0].1;
    let mut has_anchor = stores[0] == anchor;
    for &(lo, hi) in &stores[1..] {
        if lo <= cur_hi.saturating_add(gap) {
            cur_hi = cur_hi.max(hi);
            if (lo, hi) == anchor {
                has_anchor = true;
            }
        } else {
            if has_anchor {
                break;
            }
            cur_lo = lo;
            cur_hi = hi;
            has_anchor = (lo, hi) == anchor;
        }
    }
    if cur_hi <= cur_lo {
        return None;
    }
    let clamped_hi = cur_hi
        .min(cur_lo.saturating_add(max_copy))
        .min(ctx.caller_len);
    (clamped_hi > cur_lo).then_some((cur_lo, clamped_hi))
}

fn stage_caller_stmts(stmts: &mut Vec<AstStmt>, ctx: &StageCtx<'_>, depth: usize) -> bool {
    if depth > MAX_STAGE_DEPTH {
        return false;
    }
    let mut changed = false;
    let mut i = 0usize;
    while i < stmts.len() {
        match &mut stmts[i].kind {
            AstStmtKind::If {
                then_body,
                else_body,
                ..
            } => {
                changed |= stage_caller_stmts(then_body, ctx, depth + 1);
                if let Some(eb) = else_body {
                    changed |= stage_caller_stmts(eb, ctx, depth + 1);
                }
            }
            AstStmtKind::While { body, .. }
            | AstStmtKind::DoWhile { body, .. }
            | AstStmtKind::For { body, .. }
            | AstStmtKind::Block(body) => {
                changed |= stage_caller_stmts(body, ctx, depth + 1);
            }
            AstStmtKind::Switch { arms, default, .. } => {
                for arm in arms {
                    changed |= stage_caller_stmts(&mut arm.body, ctx, depth + 1);
                }
                if let Some(d) = default {
                    changed |= stage_caller_stmts(d, ctx, depth + 1);
                }
            }
            _ => {}
        }

        if let Some(req) = direct_call_matches(&stmts[i], ctx.by_addr, ctx.by_name)
            && let Some((min_off, max_end)) = find_outgoing_stage_range(stmts, i, req.max_copy, ctx)
        {
            let n = max_end - min_off;
            let addr = stmts[i].origin_addr;
            let raw = if ctx.for_rust {
                format!(
                    "{{ {STAGE_LEN} = {n}usize; {COPY_HELPER}((&raw mut {STAGE_BUF}) as *mut u8, stack_frame.as_ptr().wrapping_add({min_off}usize), {n}usize); }}"
                )
            } else {
                format!(
                    "{STAGE_LEN} = {n}ULL; {COPY_HELPER}({STAGE_BUF}, stack_frame + {min_off}ULL, {n}ULL)"
                )
            };
            let stage_stmt = AstStmt::new(
                AstStmtKind::Expr(AstExpr::new(AstExprKind::Raw(raw), AstType::Void, addr)),
                addr,
            );
            stmts.insert(i, stage_stmt);
            changed = true;
            i += 1;
        }
        i += 1;
    }
    changed
}
