// SPDX-License-Identifier: MIT OR Apache-2.0
//! Readable-Rust (`!exact_wrapping`) emission helpers:
//! - 16-byte-aligned `stack_frame` emission (matching `print_c`'s `_Alignas(16)` so
//!   `fold_aligned_ptr_masks` is sound on both C and Rust display ASTs).
//! - Context-aware byte/char literal formatting (avoiding `b'0'` on integer-only `u8` state vars,
//!   while emitting `b'='` / `b'\0'` on stores into `char *` buffers).
//! - Narrowed `BitAnd` emission in boolean / `== 0` / `!= 0` contexts (`x as u64 & 1` -> `x & 1`).
//! - Suffixed integer-literal method receivers (`0u32.wrapping_sub(x)`) and small negative
//!   two's-complement `wrapping_add` -> `wrapping_sub`.
//! - Strictly gated, emission-only `core::num::Wrapping` (`use core::num::Wrapping as W;`) for
//!   heavily-wrapping unsigned `u32`/`u64` local groups (100% exact in debug and release Rust).

use core::fmt::Write as _;
use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstType, AstUnaryOp, AstVar};
use crate::print_rs::{
    PrintRsOptions, RsCtx, default_rs_value, format_rs_type, is_rs_int, is_rs_ptr, is_rs_usize,
    sanitize_rs_ident,
};
use crate::print_rs_expr::{common_bin_ty, emit_rs_expr, format_rs_int_lit};
use crate::print_rs_prec::{PrecSpec, RustPrec, emit_rs_prec};
use crate::print_rs_readable::format_rs_typed_lit;
use crate::rust_goto_lower::RsStmt;
use crate::source_map::SourceWriter;

const MAX_META_DEPTH: usize = 64;
const MAX_CHAR_ROUNDS: usize = 8;
const MAX_CAST_PEEL: usize = 4;
const MAX_SMALL_NEG_ADD: u128 = 4096;

/// Per-function readable-Rust metadata attached to [`RsCtx`]. Always empty in `exact_wrapping`
/// mode (and via `Default` in standalone unit tests).
#[derive(Clone, Debug, Default)]
pub(crate) struct RsReadableMeta {
    /// `u8` variables with byte/char provenance (memory load, `u8` param, or `u8` call return).
    pub(crate) char_like_vars: BTreeSet<String>,
    /// Unshadowed, non-address-taken `u32`/`u64` locals emitted as `core::num::Wrapping<uN>`.
    pub(crate) wrap_vars: BTreeSet<String>,
    /// Local alias name for `core::num::Wrapping` (`"W"` or `"Wrapping"`).
    pub(crate) wrap_alias: &'static str,
    /// True when a hoisted `stack_frame: [u8; N]` was emitted as `&mut [u8; N]` with align 16.
    pub(crate) aligned_stack_frame: bool,
    /// Names already referenced in `func` (ret_ty, globals, calls, cast types) for collision checks.
    pub(crate) reserved_names: BTreeSet<String>,
}

impl RsReadableMeta {
    pub(crate) fn build(
        func: &AstFunc,
        opts: &PrintRsOptions,
        hoisted: &[AstVar],
        stmts: &[RsStmt],
        env: &BTreeMap<String, AstType>,
        addr_taken: &BTreeSet<String>,
    ) -> Self {
        if opts.exact_wrapping {
            return Self::default();
        }
        let char_like_vars = collect_char_like_vars(func, stmts, env);
        let reserved_names = collect_reserved_names(func, opts, stmts, env);
        let sf_unique = hoisted.iter().filter(|l| l.name == "stack_frame").count() == 1
            && !func.params.iter().any(|p| p.name == "stack_frame")
            && !rs_declares_name(stmts, "stack_frame", 0);
        let aligned_stack_frame = sf_unique && hoisted.iter().any(is_u8_stack_frame);
        let ws = crate::print_rs_wrap::select_wrapping_vars(
            func,
            opts,
            hoisted,
            stmts,
            env,
            addr_taken,
            &reserved_names,
        );
        Self {
            char_like_vars,
            wrap_vars: ws.vars,
            wrap_alias: ws.name,
            aligned_stack_frame,
            reserved_names,
        }
    }
}

/// Compute `RsCtx::effective_ty` for `AddrOf(arg)`, preserving `exact_wrapping` byte-identity.
pub(crate) fn rs_addr_of_ty(arg: &AstExpr, ctx: &RsCtx<'_>) -> AstType {
    if !ctx.opts.exact_wrapping
        && let AstExprKind::Index { base, .. } = &arg.kind
    {
        match ctx.effective_ty(base) {
            AstType::Ptr {
                pointee,
                is_const: true,
            } => return AstType::const_ptr(*pointee),
            AstType::Named { name, .. } if name == "const char *" => {
                return AstType::const_ptr(AstType::uint(8));
            }
            _ => {}
        }
    }
    AstType::ptr(ctx.effective_ty(arg))
}

/// Compute `RsCtx::effective_ty` for `Deref(base)` / `Index(base, _)`, preserving `exact_wrapping`
/// semantics on `c_mut_str()` / `c_str()` (where `expr.ty` may be `i8` on signed-`char` targets).
pub(crate) fn rs_deref_elem_ty(base: &AstExpr, fallback: &AstType, ctx: &RsCtx<'_>) -> AstType {
    match ctx.effective_ty(base) {
        AstType::Ptr { pointee, .. } | AstType::Array { elem: pointee, .. } => *pointee,
        AstType::Named { name, .. }
            if !ctx.opts.exact_wrapping && (name == "char *" || name == "const char *") =>
        {
            AstType::uint(8)
        }
        _ => fallback.clone(),
    }
}

fn is_u8_stack_frame(local: &AstVar) -> bool {
    local.name == "stack_frame"
        && matches!(
            &local.ty,
            AstType::Array { elem, .. }
                if matches!(elem.as_ref(), AstType::Int { bits: 8, signed: false })
        )
}

// ---------------------------------------------------------------------------
// 1. Hoisted local emission (incl. 16-byte-aligned `stack_frame`)
// ---------------------------------------------------------------------------

pub(crate) fn emit_rs_hoisted_local(
    w: &mut SourceWriter,
    local: &AstVar,
    indent: usize,
    opts: &PrintRsOptions,
    mutated: &BTreeSet<String>,
    env: &BTreeMap<String, AstType>,
    meta: &RsReadableMeta,
) {
    if !opts.exact_wrapping
        && meta.aligned_stack_frame
        && is_u8_stack_frame(local)
        && let AstType::Array { len, .. } = local.ty
    {
        let ty_name = pick_free_type_name(
            env,
            &meta.reserved_names,
            &["StackFrame", "AlignedStackFrame", "StackFrame16"],
        );
        let buf_name = pick_free_var_name(env, &meta.reserved_names, "stack_frame_buf");
        w.indent(indent);
        w.push_str("#[repr(align(16))]\n");
        w.indent(indent);
        let _ok = writeln!(w.buf, "struct {ty_name}([u8; {len}]);");
        w.advance_cursor_to_end();
        w.indent(indent);
        let _ok = writeln!(w.buf, "let mut {buf_name} = {ty_name}([0u8; {len}]);");
        w.advance_cursor_to_end();
        w.indent(indent);
        let _ok = writeln!(w.buf, "let stack_frame = &mut {buf_name}.0;");
        w.advance_cursor_to_end();
        return;
    }
    w.indent(indent);
    if opts.exact_wrapping || mutated.contains(&local.name) {
        w.push_str("let mut ");
    } else {
        w.push_str("let ");
    }
    w.push_str(&sanitize_rs_ident(&local.name));
    if !opts.exact_wrapping && meta.wrap_vars.contains(&local.name) {
        let _ok = writeln!(
            w.buf,
            " = {}({});",
            meta.wrap_alias,
            default_rs_value(&local.ty)
        );
        w.advance_cursor_to_end();
        return;
    }
    if opts.exact_wrapping || !crate::print_rs_prec::rs_default_has_explicit_ty(&local.ty) {
        w.push_str(": ");
        w.push_str(&format_rs_type(&local.ty));
    }
    w.push_str(" = ");
    if opts.exact_wrapping {
        w.push_str(&default_rs_value(&local.ty));
    } else {
        w.push_str(&crate::print_rs_readable::readable_default_rs_value(
            &local.ty,
        ));
    }
    w.push_str(";\n");
}

pub(crate) fn type_mentions_name(ty: &AstType, name: &str, d: usize) -> bool {
    if d > 16 {
        return true;
    }
    match ty {
        AstType::Named { name: n, .. } => sanitize_rs_ident(n) == name,
        AstType::Ptr { pointee, .. } | AstType::Array { elem: pointee, .. } => {
            type_mentions_name(pointee, name, d + 1)
        }
        _ => false,
    }
}

fn collect_type_names(ty: &AstType, out: &mut BTreeSet<String>, d: usize) {
    if d > 16 {
        return;
    }
    match ty {
        AstType::Named { name, .. } => {
            out.insert(sanitize_rs_ident(name));
        }
        AstType::Ptr { pointee, .. } | AstType::Array { elem: pointee, .. } => {
            collect_type_names(pointee, out, d + 1);
        }
        _ => {}
    }
}

fn collect_reserved_names(
    func: &AstFunc,
    opts: &PrintRsOptions,
    stmts: &[RsStmt],
    env: &BTreeMap<String, AstType>,
) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for (k, t) in env {
        out.insert(sanitize_rs_ident(k));
        collect_type_names(t, &mut out, 0);
    }
    collect_type_names(&func.ret_ty, &mut out, 0);
    for s in opts
        .fn_syms
        .iter()
        .chain(opts.mut_statics.iter())
        .chain(opts.const_statics.iter())
        .chain(opts.enum_consts.iter())
        .chain(opts.fn_sigs.keys())
    {
        out.insert(sanitize_rs_ident(s));
    }
    fn walk_e(e: &AstExpr, out: &mut BTreeSet<String>, d: usize) {
        if d > MAX_META_DEPTH {
            return;
        }
        collect_type_names(&e.ty, out, 0);
        match &e.kind {
            AstExprKind::Global { name, .. } | AstExprKind::Var(name) => {
                out.insert(sanitize_rs_ident(name));
            }
            AstExprKind::Cast { target, .. } => collect_type_names(target, out, 0),
            _ => {}
        }
        crate::display_refine::for_each_child_expr(e, &mut |c| walk_e(c, out, d + 1));
    }
    fn walk_s(stmts: &[RsStmt], out: &mut BTreeSet<String>, d: usize) {
        if d > MAX_META_DEPTH {
            return;
        }
        for s in stmts {
            match s {
                RsStmt::Expr(e) | RsStmt::Return(Some(e)) => walk_e(e, out, 0),
                RsStmt::Assign { lhs, rhs } => {
                    walk_e(lhs, out, 0);
                    walk_e(rhs, out, 0);
                }
                RsStmt::VarDecl { var, init } => {
                    out.insert(sanitize_rs_ident(&var.name));
                    collect_type_names(&var.ty, out, 0);
                    if let Some(e) = init {
                        walk_e(e, out, 0);
                    }
                }
                RsStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    walk_e(cond, out, 0);
                    walk_s(then_body, out, d + 1);
                    if let Some(eb) = else_body {
                        walk_s(eb, out, d + 1);
                    }
                }
                RsStmt::While { cond, body } | RsStmt::DoWhile { body, cond } => {
                    walk_e(cond, out, 0);
                    walk_s(body, out, d + 1);
                }
                RsStmt::ForRange {
                    var,
                    start,
                    end,
                    body,
                    ..
                } => {
                    out.insert(sanitize_rs_ident(&var.name));
                    walk_e(start, out, 0);
                    walk_e(end, out, 0);
                    walk_s(body, out, d + 1);
                }
                RsStmt::Block(b)
                | RsStmt::LabeledBlock { body: b, .. }
                | RsStmt::LabeledLoop { body: b, .. } => walk_s(b, out, d + 1),
                RsStmt::Switch {
                    selector,
                    arms,
                    default,
                } => {
                    walk_e(selector, out, 0);
                    for (_, b) in arms {
                        walk_s(b, out, d + 1);
                    }
                    if let Some(df) = default {
                        walk_s(df, out, d + 1);
                    }
                }
                RsStmt::StateMachine { arms } => {
                    for (_, b) in arms {
                        walk_s(b, out, d + 1);
                    }
                }
                _ => {}
            }
        }
    }
    walk_s(stmts, &mut out, 0);
    out
}

/// Iteratively check whether `stmts` declares `name` anywhere (including `StateMachine` arms and
/// depths above `MAX_CF_DEPTH`, matching `fold_aligned_ptr_masks`'s `MAX_AST_DEPTH` range).
fn rs_declares_name(stmts: &[RsStmt], name: &str, _d: usize) -> bool {
    let mut stack = vec![stmts];
    while let Some(slice) = stack.pop() {
        for s in slice {
            match s {
                RsStmt::VarDecl { var, .. } if var.name == name => return true,
                RsStmt::ForRange { var, body, .. } => {
                    if var.name == name {
                        return true;
                    }
                    stack.push(body);
                }
                RsStmt::If {
                    then_body,
                    else_body,
                    ..
                } => {
                    stack.push(then_body);
                    if let Some(eb) = else_body {
                        stack.push(eb);
                    }
                }
                RsStmt::While { body, .. }
                | RsStmt::DoWhile { body, .. }
                | RsStmt::Block(body)
                | RsStmt::LabeledBlock { body, .. }
                | RsStmt::LabeledLoop { body, .. } => stack.push(body),
                RsStmt::Switch { arms, default, .. } => {
                    for (_, b) in arms {
                        stack.push(b);
                    }
                    if let Some(df) = default {
                        stack.push(df);
                    }
                }
                RsStmt::StateMachine { arms } => {
                    for (_, b) in arms {
                        stack.push(b);
                    }
                }
                _ => {}
            }
        }
    }
    false
}

fn pick_free_type_name(
    env: &BTreeMap<String, AstType>,
    reserved: &BTreeSet<String>,
    cands: &[&'static str],
) -> &'static str {
    for &c in cands {
        if !reserved.contains(c)
            && !env.contains_key(c)
            && !env.values().any(|t| type_mentions_name(t, c, 0))
        {
            return c;
        }
    }
    "StackFrameAligned16"
}

fn pick_free_var_name(
    env: &BTreeMap<String, AstType>,
    reserved: &BTreeSet<String>,
    base: &str,
) -> String {
    if !env.contains_key(base) && !reserved.contains(base) {
        return base.to_string();
    }
    for i in 1..1024usize {
        let cand = format!("{base}_{i}");
        if !env.contains_key(&cand) && !reserved.contains(&cand) {
            return cand;
        }
    }
    format!("{base}_aligned")
}

// ---------------------------------------------------------------------------
// 2. Char/byte literal provenance & `char *` store literals
// ---------------------------------------------------------------------------

fn collect_char_like_vars(
    func: &AstFunc,
    stmts: &[RsStmt],
    env: &BTreeMap<String, AstType>,
) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for p in &func.params {
        if matches!(p.ty, AstType::Int { bits: 8, .. }) {
            out.insert(p.name.clone());
        }
    }
    for _ in 0..MAX_CHAR_ROUNDS {
        let before = out.len();
        scan_char_defs(stmts, env, &mut out, 0);
        if out.len() == before {
            break;
        }
    }
    out
}

fn is_char_source_expr(e: &AstExpr, known: &BTreeSet<String>, d: usize) -> bool {
    if d > MAX_CAST_PEEL {
        return false;
    }
    match &e.kind {
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            ..
        }
        | AstExprKind::Index { .. }
        | AstExprKind::Member { .. }
        | AstExprKind::Call { .. } => matches!(e.ty, AstType::Int { bits: 8, .. }),
        AstExprKind::Var(n) => known.contains(n),
        AstExprKind::Cast {
            target: AstType::Int { bits: 8, .. },
            expr: inn,
        } => is_char_source_expr(inn, known, d + 1),
        _ => false,
    }
}

fn scan_char_defs(
    stmts: &[RsStmt],
    env: &BTreeMap<String, AstType>,
    out: &mut BTreeSet<String>,
    d: usize,
) {
    if d > MAX_META_DEPTH {
        return;
    }
    let check = |n: &str, rhs: &AstExpr, out: &mut BTreeSet<String>| {
        if !out.contains(n)
            && matches!(env.get(n), Some(AstType::Int { bits: 8, .. }))
            && is_char_source_expr(rhs, out, 0)
        {
            out.insert(n.to_string());
        }
    };
    for s in stmts {
        match s {
            RsStmt::VarDecl {
                var,
                init: Some(rhs),
            } => check(&var.name, rhs, out),
            RsStmt::Assign { lhs, rhs } => {
                if let AstExprKind::Var(n) = &lhs.kind {
                    check(n, rhs, out);
                }
            }
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                scan_char_defs(then_body, env, out, d + 1);
                if let Some(eb) = else_body {
                    scan_char_defs(eb, env, out, d + 1);
                }
            }
            RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::ForRange { body, .. }
            | RsStmt::Block(body)
            | RsStmt::LabeledBlock { body, .. }
            | RsStmt::LabeledLoop { body, .. } => scan_char_defs(body, env, out, d + 1),
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms {
                    scan_char_defs(b, env, out, d + 1);
                }
                if let Some(df) = default {
                    scan_char_defs(df, env, out, d + 1);
                }
            }
            _ => {}
        }
    }
}

/// Return `true` when `peer` should format compared byte constants as `b'...'` in readable Rust.
pub(crate) fn is_rs_char_like_peer(peer: &AstExpr, ctx: &RsCtx<'_>) -> bool {
    if ctx.opts.exact_wrapping {
        return true;
    }
    let mut cur = peer;
    for _ in 0..MAX_CAST_PEEL {
        if let AstExprKind::Cast { expr: inn, .. } = &cur.kind {
            cur = inn;
        } else {
            break;
        }
    }
    match &cur.kind {
        AstExprKind::Var(n) => ctx.meta.char_like_vars.contains(n),
        AstExprKind::Unary {
            op: AstUnaryOp::Deref,
            ..
        }
        | AstExprKind::Index { .. }
        | AstExprKind::Member { .. }
        | AstExprKind::Call { .. } => true,
        _ => false,
    }
}

/// Format an integer literal stored into a `char *` (`u8`) lvalue as `b'='` / `b'\0'` / `b'\n'`.
pub(crate) fn try_format_rs_char_store_lit(
    lhs: &AstExpr,
    lty: &AstType,
    rhs: &AstExpr,
    ctx: &RsCtx<'_>,
) -> Option<String> {
    if ctx.opts.exact_wrapping
        || ctx.opts.extern_c
        || !matches!(
            lty,
            AstType::Int {
                bits: 8,
                signed: false
            }
        )
    {
        return None;
    }
    let AstExprKind::IntLit(v) = rhs.kind else {
        return None;
    };
    if !crate::print_c_cast::is_char_lvalue(lhs) {
        return None;
    }
    let Ok(b) = u8::try_from(v & 0xff) else {
        return None;
    };
    if v > 0xff {
        return None;
    }
    match b {
        0 => Some(r"b'\0'".to_string()),
        b'\n' => Some(r"b'\n'".to_string()),
        b'\r' => Some(r"b'\r'".to_string()),
        b'\t' => Some(r"b'\t'".to_string()),
        b'\\' => Some(r"b'\\'".to_string()),
        b'\'' => Some(r"b'\''".to_string()),
        0x20..=0x7e => Some(format!("b'{}'", b as char)),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// 3. Narrowed `BitAnd` in boolean / equality contexts (`x as u64 & 1` -> `x & 1`)
// ---------------------------------------------------------------------------

struct NarrowMask<'a> {
    inner: &'a AstExpr,
    ty: AstType,
    mask: u128,
}

fn match_narrow_bitand<'a>(e: &'a AstExpr, ctx: &RsCtx<'_>) -> Option<NarrowMask<'a>> {
    if ctx.opts.exact_wrapping {
        return None;
    }
    let AstExprKind::Binary {
        op: AstBinaryOp::BitAnd,
        lhs,
        rhs,
    } = &e.kind
    else {
        return None;
    };
    let AstExprKind::IntLit(raw_m) = rhs.kind else {
        return None;
    };
    let op_ty = common_bin_ty(lhs, rhs, &e.ty, ctx);
    let usize_known = matches!(ctx.opts.ptr_bits, 32 | 64);
    if !is_rs_int(&op_ty) || is_rs_ptr(&op_ty) || (!usize_known && is_rs_usize(&op_ty)) {
        return None;
    }
    let (wb, _) = ctx.int_bits_signed(&op_ty);
    if wb > 64 {
        return None;
    }
    let mask = raw_m & gndli_ir::bit_mask(wb);
    let mut cur = lhs.as_ref();
    let mut best: Option<NarrowMask<'a>> = None;
    let mut best_bits = wb;
    for _ in 0..=MAX_CAST_PEEL {
        if matches!(cur.kind, AstExprKind::IntLit(_)) {
            break;
        }
        let ct = ctx.effective_ty(cur);
        if !is_rs_int(&ct) || is_rs_ptr(&ct) || (!usize_known && is_rs_usize(&ct)) {
            break;
        }
        let (cb, cs) = ctx.int_bits_signed(&ct);
        if mask > gndli_ir::bit_mask(cb) {
            break;
        }
        if !cs && cb < best_bits {
            best_bits = cb;
            best = Some(NarrowMask {
                inner: cur,
                ty: ct.clone(),
                mask,
            });
        }
        if let AstExprKind::Cast { target, expr: inn } = &cur.kind
            && is_rs_int(target)
            && !is_rs_ptr(target)
            && (usize_known || !is_rs_usize(target))
            && mask <= gndli_ir::bit_mask(ctx.int_bits_signed(target).0)
        {
            cur = inn;
        } else {
            break;
        }
    }
    best
}

/// Emit `expr` as the LHS of `== 0` / `!= 0` inside `emit_rs_bool`, dropping redundant widening
/// casts on `BitAnd` with a mask fitting the narrow unsigned operand.
pub(crate) fn emit_rs_bool_lhs(
    w: &mut SourceWriter,
    expr: &AstExpr,
    ctx: &RsCtx<'_>,
    depth: usize,
) {
    if let Some(nm) = match_narrow_bitand(expr, ctx) {
        let (nb, _) = ctx.int_bits_signed(&nm.ty);
        emit_rs_prec(
            w,
            nm.inner,
            &nm.ty,
            PrecSpec(RustPrec::BitAnd, false, true),
            ctx,
            depth + 1,
        );
        w.push_str(" & ");
        w.push_str(&format_rs_typed_lit(nm.mask, nb, false, true));
        return;
    }
    emit_rs_expr(w, expr, ctx, depth);
}

/// Emit `(x as u64 & m) == k` / `!= k` as `x & m == k` when `m` and `k` both fit in `x`'s narrow
/// unsigned type.
pub(crate) fn try_emit_rs_narrow_bitand_cmp(
    w: &mut SourceWriter,
    op: AstBinaryOp,
    lhs: &AstExpr,
    rhs: &AstExpr,
    ctx: &RsCtx<'_>,
    depth: usize,
) -> bool {
    if ctx.opts.exact_wrapping || !matches!(op, AstBinaryOp::Eq | AstBinaryOp::Ne) {
        return false;
    }
    let AstExprKind::IntLit(raw_k) = rhs.kind else {
        return false;
    };
    let Some(nm) = match_narrow_bitand(lhs, ctx) else {
        return false;
    };
    let cty = common_bin_ty(lhs, rhs, &AstType::Bool, ctx);
    let usize_known = matches!(ctx.opts.ptr_bits, 32 | 64);
    if !is_rs_int(&cty) || is_rs_ptr(&cty) || (!usize_known && is_rs_usize(&cty)) {
        return false;
    }
    let (cb, _) = ctx.int_bits_signed(&cty);
    let (nb, _) = ctx.int_bits_signed(&nm.ty);
    let k = raw_k & gndli_ir::bit_mask(cb);
    if k > gndli_ir::bit_mask(nb) {
        return false;
    }
    emit_rs_prec(
        w,
        nm.inner,
        &nm.ty,
        PrecSpec(RustPrec::BitAnd, false, true),
        ctx,
        depth + 1,
    );
    w.push_str(" & ");
    w.push_str(&format_rs_typed_lit(nm.mask, nb, false, true));
    w.push_str(if op == AstBinaryOp::Eq {
        " == "
    } else {
        " != "
    });
    w.push_str(&format_rs_typed_lit(k, nb, false, false));
    true
}

// ---------------------------------------------------------------------------
// 4. Suffixed literal method receiver (`E0689`) & small negative `wrapping_add`
// ---------------------------------------------------------------------------

/// Emit a method-call receiver (e.g. for `.wrapping_sub` / `.wrapping_shl`), forcing an explicit
/// type suffix on `IntLit` so `rustc` never fails with `E0689` on `0.wrapping_sub(x)`.
pub(crate) fn emit_rs_method_recv(
    w: &mut SourceWriter,
    expr: &AstExpr,
    op_ty: &AstType,
    ctx: &RsCtx<'_>,
    depth: usize,
) {
    if let AstExprKind::IntLit(v) = expr.kind
        && is_rs_int(op_ty)
        && !is_rs_ptr(op_ty)
    {
        let (b, s) = ctx.int_bits_signed(op_ty);
        if is_rs_usize(op_ty) {
            let _ok = write!(w.buf, "{}usize", format_rs_typed_lit(v, b, false, false));
            w.advance_cursor_to_end();
        } else {
            let lit = format_rs_int_lit(v, b, s, false);
            if lit.starts_with('-') {
                let _ok = write!(w.buf, "({lit})");
                w.advance_cursor_to_end();
            } else {
                w.push_str(&lit);
            }
        }
        return;
    }
    emit_rs_prec(
        w,
        expr,
        op_ty,
        PrecSpec(RustPrec::Atom, false, false),
        ctx,
        depth,
    );
}

/// If `op == Add` and `rhs` is an exact-width unsigned `IntLit` representing a small negative
/// two's-complement offset `-k` (`1 <= k <= 4096`), return `Some(k)` to emit `.wrapping_sub(k)`.
pub(crate) fn try_small_neg_wrapping_add(
    op: AstBinaryOp,
    rhs: &AstExpr,
    op_ty: &AstType,
    ctx: &RsCtx<'_>,
) -> Option<u128> {
    if op != AstBinaryOp::Add || !is_rs_int(op_ty) || is_rs_ptr(op_ty) {
        return None;
    }
    if is_rs_usize(op_ty) && ctx.opts.ptr_bits != 64 {
        return None;
    }
    let (wb, ws) = ctx.int_bits_signed(op_ty);
    if ws || !matches!(wb, 16 | 32 | 64) {
        return None;
    }
    let AstExprKind::IntLit(v) = rhs.kind else {
        return None;
    };
    // Require matching unsigned literal type so narrow/signed test literals stay `wrapping_add`.
    if !is_rs_int(&rhs.ty) || is_rs_ptr(&rhs.ty) || ctx.int_bits_signed(&rhs.ty) != (wb, false) {
        return None;
    }
    let mask = gndli_ir::bit_mask(wb);
    let mv = v & mask;
    let neg = (mask - mv).checked_add(1)?;
    (1..=MAX_SMALL_NEG_ADD).contains(&neg).then_some(neg)
}

pub(crate) use crate::print_rs_wrap::{
    emit_rs_wrap_import, try_emit_rs_wrap_assign, try_emit_rs_wrap_decl,
};

/// Run the readable-mode (`!exact_wrapping`) pre-emission statement and local-retyping passes.
pub(crate) fn prepare_readable_rs_stmts(
    func: &AstFunc,
    opts: &PrintRsOptions,
    hoisted_locals: &mut Vec<AstVar>,
    rs_stmts: &mut Vec<RsStmt>,
    env: &mut BTreeMap<String, AstType>,
    addr_taken: &BTreeSet<String>,
) {
    if func.ret_ty == AstType::Void && matches!(rs_stmts.last(), Some(RsStmt::Return(None))) {
        rs_stmts.pop();
    }
    crate::rust_cf_polish::polish_readable_rs_cf(
        func,
        opts,
        hoisted_locals,
        rs_stmts,
        env,
        addr_taken,
    );
    crate::print_rs_idioms::fold_if_trees_to_match(rs_stmts, env, addr_taken);
    crate::print_rs_retype::retype_readable_rs_locals(
        func,
        opts,
        hoisted_locals,
        rs_stmts,
        env,
        addr_taken,
    );
    crate::rust_stmt_opt::fold_concise_rs_assigns(rs_stmts, env, addr_taken, 0);
    let orig_locals: BTreeSet<String> = func.locals.iter().map(|v| v.name.clone()).collect();
    crate::rust_stmt_opt::sink_hoisted_locals(hoisted_locals, &orig_locals, rs_stmts, addr_taken);
    crate::rust_stmt_opt::rename_synthetic_labels(rs_stmts);
}

/// Return `true` when `if c { lit_a } else { lit_b }` can be coerced directly to a narrower or
/// same-width integer `expected` (e.g. `(if c { 0u64 } else { 0xfffffffffffffffb }) as i32` ->
/// `if c { 0 } else { -5 }`).
pub(crate) fn can_narrow_rs_ternary_lit(
    then_expr: &AstExpr,
    else_expr: &AstExpr,
    expected: &AstType,
    ctx: &RsCtx<'_>,
) -> bool {
    if !matches!(then_expr.kind, AstExprKind::IntLit(_))
        || !matches!(else_expr.kind, AstExprKind::IntLit(_))
    {
        return false;
    }
    let usize_known = matches!(ctx.opts.ptr_bits, 32 | 64);
    let ok_int = |t: &AstType| is_rs_int(t) && !is_rs_ptr(t) && (usize_known || !is_rs_usize(t));
    if !ok_int(expected) || !ok_int(&then_expr.ty) || !ok_int(&else_expr.ty) {
        return false;
    }
    let eb = ctx.int_bits_signed(expected).0;
    let tb = ctx.int_bits_signed(&then_expr.ty).0;
    let fb = ctx.int_bits_signed(&else_expr.ty).0;
    eb <= tb && eb <= fb
}

/// Emit `((v_iN as uN).wrapping_{add,sub}(k)) as T` as `(v_iN +/- k) as T` when `v_iN`'s proven
/// signed interval guarantees `v_iN +/- k` does not overflow `iN` and `width(T) <= N` (exact in
/// both debug and release Rust).
pub(crate) fn try_emit_rs_bounded_signed_trunc_add(
    w: &mut SourceWriter,
    expr: &AstExpr,
    expected: &AstType,
    ctx: &RsCtx<'_>,
    depth: usize,
) -> bool {
    if ctx.opts.exact_wrapping
        || !is_rs_int(expected)
        || is_rs_ptr(expected)
        || is_rs_usize(expected)
    {
        return false;
    }
    let AstExprKind::Binary { op, lhs, rhs } = &expr.kind else {
        return false;
    };
    if !matches!(op, AstBinaryOp::Add | AstBinaryOp::Sub) {
        return false;
    }
    let AstExprKind::IntLit(raw_k) = rhs.kind else {
        return false;
    };
    let op_ty = common_bin_ty(lhs, rhs, &expr.ty, ctx);
    if !is_rs_int(&op_ty) || is_rs_ptr(&op_ty) || is_rs_usize(&op_ty) {
        return false;
    }
    let (wb, ws) = ctx.int_bits_signed(&op_ty);
    let (eb, es) = ctx.int_bits_signed(expected);
    if ws || !matches!(wb, 16 | 32 | 64) || eb > wb || (eb == wb && !es) {
        return false;
    }
    let inner = match &lhs.kind {
        AstExprKind::Cast { target, expr: inn }
            if is_rs_int(target)
                && !is_rs_ptr(target)
                && !is_rs_usize(target)
                && ctx.int_bits_signed(target) == (wb, false) =>
        {
            inn.as_ref()
        }
        _ => lhs.as_ref(),
    };
    let it = ctx.effective_ty(inner);
    if !matches!(it, AstType::Int { signed: true, .. }) || ctx.int_bits_signed(&it) != (wb, true) {
        return false;
    }
    let k = raw_k & gndli_ir::bit_mask(wb);
    let s_max = (1i128 << (wb - 1)) - 1;
    let s_min = -(1i128 << (wb - 1));
    let Ok(ks) = i128::try_from(k) else {
        return false;
    };
    if ks > s_max {
        return false;
    }
    let Some(sr) = crate::print_rs_bounds_inv::eval_srange(inner, wb, ctx, 0) else {
        return false;
    };
    let (nlo, nhi) = if *op == AstBinaryOp::Add {
        (sr.lo.checked_add(ks), sr.hi.checked_add(ks))
    } else {
        (sr.lo.checked_sub(ks), sr.hi.checked_sub(ks))
    };
    let (Some(nlo), Some(nhi)) = (nlo, nhi) else {
        return false;
    };
    if nlo < s_min || nhi > s_max {
        return false;
    }
    let sym = if *op == AstBinaryOp::Add { "+" } else { "-" };
    let same_ty = crate::print_rs_expr::rs_types_same(&it, expected);
    if !same_ty {
        w.push_str("(");
    }
    emit_rs_prec(
        w,
        inner,
        &it,
        PrecSpec(RustPrec::Add, false, false),
        ctx,
        depth + 1,
    );
    let _ok = write!(w.buf, " {sym} {}", format_rs_typed_lit(k, wb, true, false));
    w.advance_cursor_to_end();
    if !same_ty {
        let _ok = write!(w.buf, ") as {}", format_rs_type(expected));
        w.advance_cursor_to_end();
    }
    true
}
