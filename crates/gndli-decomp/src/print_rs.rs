//! Deterministic Edition 2024 Rust emitter with goto-free lowering, explicit width/pointer
//! coercions, and [`SourceMap`] spans.

use core::fmt::Write as _;
use std::collections::BTreeMap;

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstType, AstUnaryOp, sanitize_c_ident,
};
use crate::print_rs_expr::{
    common_bin_ty, emit_rs_bool, emit_rs_coerced, emit_rs_expr, emit_rs_lvalue, shift_lhs_ty,
};
use crate::rust_goto_lower::{RsStmt, lower_func_for_rust};
use crate::source_map::{SourceMap, SourceWriter};

/// Maximum recursive emission depth for expressions.
pub(crate) const MAX_EMIT_DEPTH: usize = 512;
/// Maximum recursive statement emission depth (keeps unoptimized debug-mode stack frames well
/// inside the default 2 MiB Rust thread stack).
const MAX_STMT_EMIT_DEPTH: usize = 96;

/// Options controlling [`emit_rs_func_with_opts`].
#[derive(Clone, Debug, Default)]
pub struct PrintRsOptions {
    /// Emit `#[unsafe(no_mangle)] pub extern "C" fn` instead of `pub fn`.
    pub extern_c: bool,
    /// Emit strict `wrapping_*` arithmetic, explicit literal suffixes, `b"...\0".as_ptr()`, and
    /// unaligned pointer helpers (enabled by `export_rs_tu` for L2 compilation; `false` gives
    /// concise readable Rust in `--format rs`).
    pub exact_wrapping: bool,
    /// Optional function name override (used by `export_rs` after prefixing).
    pub emit_name: Option<String>,
    /// Wrap function body in `unsafe { ... }` (for compilable standalone Rust output).
    pub wrap_unsafe: bool,
    /// Known mutable `static mut` array/global names (require `&raw mut name` in Edition 2024).
    pub mut_statics: std::collections::BTreeSet<String>,
    /// Known immutable `static` array names (require `(&raw const name) as *const u8`).
    pub const_statics: std::collections::BTreeSet<String>,
    /// Known function symbols (used to emit `fn_name as *const ()` instead of `&raw mut fn_name`).
    pub fn_syms: std::collections::BTreeSet<String>,
    /// Known external callee signatures `(name -> (ret_ty, param_tys, variadic))`.
    pub fn_sigs: BTreeMap<String, (AstType, Vec<AstType>, bool)>,
    /// Known local/global `Array` or `Ptr` types for accurate `expr_rs_ty` lookups.
    pub global_tys: BTreeMap<String, AstType>,
    /// Known `enum` variant constant names (emitted as `i32` constants in `export_rs`).
    pub enum_consts: std::collections::BTreeSet<String>,
    /// Target pointer width in bits (`32` or `64`; `0` means unknown/conservative `32`-bit for
    /// readable-mode `usize` index promotion).
    pub ptr_bits: u16,
}

/// Emit a single [`AstFunc`] as deterministic goto-free Rust plus its [`SourceMap`].
#[must_use]
pub fn emit_rs_func(func: &AstFunc) -> (String, SourceMap) {
    emit_rs_func_with_opts(
        func,
        &PrintRsOptions {
            wrap_unsafe: true,
            exact_wrapping: false,
            ..PrintRsOptions::default()
        },
    )
}

/// Emit a single [`AstFunc`] as deterministic Edition 2024 Rust using explicit [`PrintRsOptions`].
#[must_use]
pub fn emit_rs_func_with_opts(func: &AstFunc, opts: &PrintRsOptions) -> (String, SourceMap) {
    let mut w = SourceWriter::new();
    w.enable_wrap(120, 160);
    let (mut hoisted_locals, mut rs_stmts) = lower_func_for_rust(func, !opts.exact_wrapping);

    let mut env: BTreeMap<String, AstType> = opts.global_tys.clone();
    for p in &func.params {
        env.insert(p.name.clone(), p.ty.clone());
    }
    for l in &hoisted_locals {
        env.insert(l.name.clone(), l.ty.clone());
    }
    collect_vardecl_tys(&rs_stmts, &mut env);
    let addr_taken = if opts.exact_wrapping {
        std::collections::BTreeSet::new()
    } else {
        crate::print_rs_bounds::collect_rs_addr_taken(&rs_stmts)
    };
    if !opts.exact_wrapping {
        crate::print_rs_w12::prepare_readable_rs_stmts(
            func,
            opts,
            &mut hoisted_locals,
            &mut rs_stmts,
            &mut env,
            &addr_taken,
        );
    }
    let mutated = if opts.exact_wrapping {
        std::collections::BTreeSet::new()
    } else {
        crate::print_rs_prec::collect_mutated_rs_vars(&rs_stmts, &env)
    };

    let start = w.mark();
    if opts.extern_c {
        w.push_str("#[unsafe(no_mangle)]\npub extern \"C\" fn ");
    } else {
        w.push_str("pub fn ");
    }
    let fn_name = opts.emit_name.as_deref().unwrap_or(&func.name);
    w.push_str(&sanitize_rs_ident(fn_name));
    w.push_str("(");
    for (idx, p) in func.params.iter().enumerate() {
        if idx > 0 {
            w.push_str(", ");
        }
        if opts.exact_wrapping || mutated.contains(&p.name) {
            w.push_str("mut ");
        }
        w.push_str(&sanitize_rs_ident(&p.name));
        w.push_str(": ");
        w.push_str(&format_rs_type(&p.ty));
    }
    w.push_str(")");
    if func.ret_ty != AstType::Void {
        w.push_str(" -> ");
        w.push_str(&format_rs_type(&func.ret_ty));
    }
    w.record_span(start, Some(func.entry));
    w.push_str(" {\n");

    let emit_unsafe = opts.wrap_unsafe
        && (opts.exact_wrapping
            || crate::print_rs_readable::rs_needs_unsafe(&rs_stmts, &hoisted_locals, &env, opts));
    let base_indent = if emit_unsafe {
        w.indent(1);
        w.push_str("unsafe {\n");
        2
    } else {
        1
    };

    let meta = crate::print_rs_w12::RsReadableMeta::build(
        func,
        opts,
        &hoisted_locals,
        &rs_stmts,
        &env,
        &addr_taken,
    );
    crate::print_rs_w12::emit_rs_wrap_import(&mut w, base_indent, &meta);
    for local in &hoisted_locals {
        crate::print_rs_w12::emit_rs_hoisted_local(
            &mut w,
            local,
            base_indent,
            opts,
            &mutated,
            &env,
            &meta,
        );
    }
    if !hoisted_locals.is_empty() && !rs_stmts.is_empty() {
        w.push_str("\n");
    }

    let mut init_ranges = crate::print_rs_bounds::RsRangeState::default();
    if !opts.exact_wrapping {
        for l in &hoisted_locals {
            if !addr_taken.contains(&l.name)
                && matches!(
                    l.ty,
                    AstType::Int { signed: false, .. } | AstType::Unknown { .. }
                )
            {
                let wb = rs_int_bits_signed(&l.ty).0;
                init_ranges.set_range(&l.name, crate::print_rs_bounds::URange::point(0), wb);
            }
        }
    }
    let ctx = RsCtx {
        opts,
        env: &env,
        ret_ty: &func.ret_ty,
        mutated: &mutated,
        addr_taken: &addr_taken,
        ranges: &init_ranges,
        meta: &meta,
    };
    emit_rs_stmts(&mut w, &rs_stmts, base_indent, &ctx, 0);

    if func.ret_ty != AstType::Void && !rs_always_returns(&rs_stmts, opts.exact_wrapping) {
        w.indent(base_indent);
        w.push_str(&default_rs_value(&func.ret_ty));
        w.push_str("\n");
    }

    if emit_unsafe {
        w.indent(1);
        w.push_str("}\n");
    }
    w.push_str("}\n");
    w.finish()
}

pub(crate) struct RsCtx<'a> {
    pub(crate) opts: &'a PrintRsOptions,
    pub(crate) env: &'a BTreeMap<String, AstType>,
    pub(crate) ret_ty: &'a AstType,
    pub(crate) mutated: &'a std::collections::BTreeSet<String>,
    pub(crate) addr_taken: &'a std::collections::BTreeSet<String>,
    pub(crate) ranges: &'a crate::print_rs_bounds::RsRangeState,
    pub(crate) meta: &'a crate::print_rs_w12::RsReadableMeta,
}

impl RsCtx<'_> {
    pub(crate) fn with_ranges<'b>(
        &'b self,
        ranges: &'b crate::print_rs_bounds::RsRangeState,
    ) -> RsCtx<'b> {
        RsCtx {
            opts: self.opts,
            env: self.env,
            ret_ty: self.ret_ty,
            mutated: self.mutated,
            addr_taken: self.addr_taken,
            ranges,
            meta: self.meta,
        }
    }
    pub(crate) fn usize_bits(&self) -> u16 {
        if self.opts.ptr_bits == 64 { 64 } else { 32 }
    }
    pub(crate) fn int_bits_signed(&self, ty: &AstType) -> (u16, bool) {
        if is_rs_usize(ty) {
            (self.usize_bits(), false)
        } else {
            rs_int_bits_signed(ty)
        }
    }
    pub(crate) fn effective_ty(&self, expr: &AstExpr) -> AstType {
        match &expr.kind {
            AstExprKind::Var(n) => self.env.get(n).cloned().unwrap_or_else(|| expr.ty.clone()),
            AstExprKind::Global { name, .. } => {
                if let Some(t) = self.env.get(name)
                    && !matches!(t, AstType::Array { .. })
                {
                    t.clone()
                } else if self.opts.const_statics.contains(name) {
                    AstType::const_ptr(AstType::uint(8))
                } else if self.opts.mut_statics.contains(name) {
                    AstType::ptr(AstType::uint(8))
                } else if let Some(t) = self.env.get(name) {
                    t.clone()
                } else {
                    expr.ty.clone()
                }
            }
            AstExprKind::StrLit(_) if !self.opts.exact_wrapping => AstType::c_str(),
            AstExprKind::StrLit(_) => AstType::const_ptr(AstType::uint(8)),
            AstExprKind::BoolLit(_) => AstType::Bool,
            AstExprKind::Cast { target, .. } => target.clone(),
            AstExprKind::Unary { op, arg } => match op {
                AstUnaryOp::LogNot => AstType::Bool,
                AstUnaryOp::AddrOf => crate::print_rs_w12::rs_addr_of_ty(arg, self),
                AstUnaryOp::Deref => crate::print_rs_w12::rs_deref_elem_ty(arg, &expr.ty, self),
                AstUnaryOp::Neg => {
                    let at = self.effective_ty(arg);
                    let wider = is_rs_int(&expr.ty)
                        && (!is_rs_int(&at)
                            || self.int_bits_signed(&expr.ty).0 > self.int_bits_signed(&at).0);
                    if wider || !is_rs_int(&at) {
                        expr.ty.clone()
                    } else {
                        at
                    }
                }
                AstUnaryOp::BitNot => {
                    let at = self.effective_ty(arg);
                    if is_rs_int(&at) { at } else { expr.ty.clone() }
                }
            },
            AstExprKind::Binary { op, lhs, rhs } => {
                if op.is_boolean() {
                    AstType::Bool
                } else if matches!(op, AstBinaryOp::Shl | AstBinaryOp::Shr) {
                    shift_lhs_ty(lhs, rhs, &expr.ty, self)
                } else {
                    common_bin_ty(lhs, rhs, &expr.ty, self)
                }
            }
            AstExprKind::Ternary { then_expr, .. } => self.effective_ty(then_expr),
            AstExprKind::Index { base, .. } => {
                crate::print_rs_w12::rs_deref_elem_ty(base, &expr.ty, self)
            }
            AstExprKind::Raw(s) if self.opts.enum_consts.contains(s) => AstType::sint(32),
            AstExprKind::Call { callee, .. } => {
                if let AstExprKind::Global { name, .. } = &callee.kind
                    && let Some((rt, _, _)) = self.opts.fn_sigs.get(name)
                {
                    return rt.clone();
                }
                expr.ty.clone()
            }
            _ => expr.ty.clone(),
        }
    }
}

/// Format an [`AstType`] as an explicit Rust type expression.
#[must_use]
pub fn format_rs_type(ty: &AstType) -> String {
    match ty {
        AstType::Void => "()".to_string(),
        AstType::Bool => "bool".to_string(),
        AstType::Int { bits, signed } => rs_int_type(*bits, *signed).to_string(),
        AstType::Unknown { bits } => rs_int_type(*bits, false).to_string(),
        AstType::Float { bits } => {
            if *bits <= 32 {
                "f32".to_string()
            } else {
                "f64".to_string()
            }
        }
        AstType::Ptr { pointee, is_const } => {
            let prefix = if *is_const { "*const " } else { "*mut " };
            format!("{prefix}{}", format_rs_type(pointee))
        }
        AstType::Array { elem, len } => format!("[{}; {len}]", format_rs_type(elem)),
        AstType::Named { kind, name, .. } => {
            if name == "const char *" {
                "*const u8".to_string()
            } else if name == "char *" {
                "*mut u8".to_string()
            } else if kind == "enum" {
                "i32".to_string()
            } else {
                sanitize_rs_ident(if name.is_empty() { "GndliType" } else { name })
            }
        }
    }
}

pub(crate) fn rs_int_type(bits: u16, signed: bool) -> &'static str {
    match (bits, signed) {
        (0..=8, true) => "i8",
        (0..=8, false) => "u8",
        (9..=16, true) => "i16",
        (9..=16, false) => "u16",
        (17..=32, true) => "i32",
        (17..=32, false) => "u32",
        (33..=64, true) => "i64",
        (33..=64, false) => "u64",
        (_, true) => "i128",
        (_, false) => "u128",
    }
}

/// Produce a valid Edition 2024 zero/default initializer expression for any [`AstType`].
pub(crate) fn default_rs_value(ty: &AstType) -> String {
    match ty {
        AstType::Void => "()".to_string(),
        AstType::Bool => "false".to_string(),
        AstType::Int { bits, signed } => format!("0{}", rs_int_type(*bits, *signed)),
        AstType::Unknown { bits } => format!("0{}", rs_int_type(*bits, false)),
        AstType::Float { bits } if *bits <= 32 => "0.0f32".to_string(),
        AstType::Float { .. } => "0.0f64".to_string(),
        AstType::Ptr { is_const: true, .. } => "core::ptr::null()".to_string(),
        AstType::Ptr {
            is_const: false, ..
        } => "core::ptr::null_mut()".to_string(),
        AstType::Named { name, .. } if name == "const char *" => "core::ptr::null()".to_string(),
        AstType::Named { name, .. } if name == "char *" => "core::ptr::null_mut()".to_string(),
        AstType::Named { kind, .. } if kind == "enum" => "0i32".to_string(),
        AstType::Named { kind, name, .. } if kind == "rs_prim" && name == "usize" => {
            "0usize".to_string()
        }
        AstType::Array { elem, len } => format!("[{}; {len}]", default_rs_value(elem)),
        AstType::Named { .. } => format!("core::mem::zeroed::<{}>()", format_rs_type(ty)),
    }
}

/// Sanitize an identifier so it is never a Rust keyword (including Edition 2024 `gen`).
pub(crate) fn sanitize_rs_ident(raw: &str) -> String {
    let s = sanitize_c_ident(raw, "v");
    match s.as_str() {
        "as" | "async" | "await" | "crate" | "dyn" | "fn" | "gen" | "impl" | "in" | "let"
        | "loop" | "match" | "mod" | "move" | "mut" | "pub" | "ref" | "self" | "Self" | "super"
        | "trait" | "type" | "unsafe" | "use" | "where" | "yield" | "try" | "macro"
        | "abstract" | "become" | "box" | "final" | "override" | "priv" | "typeof" | "unsized"
        | "virtual" => format!("r_{s}"),
        _ => s,
    }
}

/// Synthetic printer-only `usize` type used strictly inside readable (`!exact_wrapping`) Rust
/// emission so index/offset locals print without redundant `as usize` casts.
pub(crate) fn rs_usize_ty() -> AstType {
    AstType::Named {
        kind: "rs_prim".to_string(),
        name: "usize".to_string(),
        type_id: None,
    }
}

/// Return `true` when `ty` is the printer-only readable `usize` type.
pub(crate) fn is_rs_usize(ty: &AstType) -> bool {
    matches!(ty, AstType::Named { kind, name, .. } if kind == "rs_prim" && name == "usize")
}

pub(crate) fn is_rs_int(ty: &AstType) -> bool {
    match ty {
        AstType::Int { .. } | AstType::Unknown { .. } => true,
        AstType::Named { kind, name, .. } => {
            kind == "enum" || (kind == "rs_prim" && name == "usize")
        }
        _ => false,
    }
}

pub(crate) fn rs_int_bits_signed(ty: &AstType) -> (u16, bool) {
    match ty {
        AstType::Int { bits, signed } => (normalize_rs_bits(*bits), *signed),
        AstType::Unknown { bits } => (normalize_rs_bits(*bits), false),
        AstType::Named { kind, .. } if kind == "enum" => (32, true),
        AstType::Named { kind, name, .. } if kind == "rs_prim" && name == "usize" => (64, false),
        AstType::Bool => (8, false),
        _ => (64, false),
    }
}

pub(crate) fn normalize_rs_bits(bits: u16) -> u16 {
    match bits {
        0..=8 => 8,
        9..=16 => 16,
        17..=32 => 32,
        33..=64 => 64,
        _ => 128,
    }
}

pub(crate) fn is_rs_ptr(ty: &AstType) -> bool {
    matches!(ty, AstType::Ptr { .. } | AstType::Array { .. })
        || matches!(ty, AstType::Named { name, .. } if name == "const char *" || name == "char *")
}

fn collect_vardecl_tys(stmts: &[RsStmt], env: &mut BTreeMap<String, AstType>) {
    collect_vardecl_tys_rec(stmts, env, 0);
}

fn collect_vardecl_tys_rec(stmts: &[RsStmt], env: &mut BTreeMap<String, AstType>, depth: usize) {
    if depth > MAX_STMT_EMIT_DEPTH {
        return;
    }
    for s in stmts {
        match s {
            RsStmt::VarDecl { var, .. } => {
                env.entry(var.name.clone())
                    .or_insert_with(|| var.ty.clone());
            }
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_vardecl_tys_rec(then_body, env, depth + 1);
                if let Some(eb) = else_body {
                    collect_vardecl_tys_rec(eb, env, depth + 1);
                }
            }
            RsStmt::ForRange { var, body, .. } => {
                env.entry(var.name.clone())
                    .or_insert_with(|| var.ty.clone());
                collect_vardecl_tys_rec(body, env, depth + 1);
            }
            RsStmt::While { body, .. }
            | RsStmt::DoWhile { body, .. }
            | RsStmt::Block(body)
            | RsStmt::LabeledBlock { body, .. }
            | RsStmt::LabeledLoop { body, .. } => collect_vardecl_tys_rec(body, env, depth + 1),
            RsStmt::Switch { arms, default, .. } => {
                for (_, b) in arms {
                    collect_vardecl_tys_rec(b, env, depth + 1);
                }
                if let Some(d) = default {
                    collect_vardecl_tys_rec(d, env, depth + 1);
                }
            }
            RsStmt::StateMachine { arms } => {
                for (_, b) in arms {
                    collect_vardecl_tys_rec(b, env, depth + 1);
                }
            }
            _ => {}
        }
    }
}

fn rs_always_returns(stmts: &[RsStmt], exact_wrapping: bool) -> bool {
    match stmts.last() {
        Some(RsStmt::Return(_)) => true,
        Some(RsStmt::While { cond, body })
            if !exact_wrapping
                && matches!(cond.kind, AstExprKind::BoolLit(true))
                && !rs_has_break(body, None, 0) =>
        {
            true
        }
        Some(RsStmt::LabeledLoop { label, body })
            if !exact_wrapping && !rs_has_break(body, Some(label.as_str()), 0) =>
        {
            true
        }
        Some(RsStmt::StateMachine { arms }) if !exact_wrapping && !rs_has_break_sm(arms, 0) => true,
        Some(RsStmt::If {
            then_body,
            else_body: Some(eb),
            ..
        }) => rs_always_returns(then_body, exact_wrapping) && rs_always_returns(eb, exact_wrapping),
        Some(RsStmt::Block(b)) => rs_always_returns(b, exact_wrapping),
        _ => false,
    }
}

fn rs_has_break_sm(arms: &[(u32, Vec<RsStmt>)], depth: usize) -> bool {
    if depth > MAX_EMIT_DEPTH {
        return true;
    }
    fn walk(stmts: &[RsStmt], d: usize) -> bool {
        if d > MAX_EMIT_DEPTH {
            return true;
        }
        stmts.iter().any(|s| match s {
            RsStmt::BreakStateMachine => true,
            RsStmt::If {
                then_body,
                else_body,
                ..
            } => walk(then_body, d + 1) || else_body.as_deref().is_some_and(|e| walk(e, d + 1)),
            RsStmt::Block(b)
            | RsStmt::LabeledBlock { body: b, .. }
            | RsStmt::LabeledLoop { body: b, .. }
            | RsStmt::While { body: b, .. }
            | RsStmt::DoWhile { body: b, .. }
            | RsStmt::ForRange { body: b, .. } => walk(b, d + 1),
            RsStmt::Switch { arms, default, .. } => {
                arms.iter().any(|(_, b)| walk(b, d + 1))
                    || default.as_deref().is_some_and(|df| walk(df, d + 1))
            }
            RsStmt::StateMachine { .. } => false,
            _ => false,
        })
    }
    arms.iter().any(|(_, b)| walk(b, depth))
}

fn rs_has_break(stmts: &[RsStmt], target: Option<&str>, depth: usize) -> bool {
    if depth > MAX_EMIT_DEPTH {
        return true;
    }
    stmts.iter().any(|s| match s {
        RsStmt::Break(lbl) => lbl.is_none() || lbl.as_deref() == target,
        RsStmt::If {
            then_body,
            else_body,
            ..
        } => {
            rs_has_break(then_body, target, depth + 1)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| rs_has_break(eb, target, depth + 1))
        }
        RsStmt::Block(b) | RsStmt::LabeledBlock { body: b, .. } => {
            rs_has_break(b, target, depth + 1)
        }
        RsStmt::ForRange { body, .. }
        | RsStmt::While { body, .. }
        | RsStmt::DoWhile { body, .. }
        | RsStmt::LabeledLoop { body, .. } => {
            target.is_some() && rs_has_break(body, target, depth + 1)
        }
        RsStmt::Switch { arms, default, .. } => {
            arms.iter().any(|(_, b)| rs_has_break(b, target, depth + 1))
                || default
                    .as_deref()
                    .is_some_and(|d| rs_has_break(d, target, depth + 1))
        }
        RsStmt::StateMachine { arms } => {
            target.is_some() && arms.iter().any(|(_, b)| rs_has_break(b, target, depth + 1))
        }
        _ => false,
    })
}

fn emit_rs_stmts(
    w: &mut SourceWriter,
    stmts: &[RsStmt],
    indent: usize,
    ctx: &RsCtx<'_>,
    depth: usize,
) {
    if depth > MAX_STMT_EMIT_DEPTH {
        w.indent(indent);
        w.push_str("// nesting depth limit reached\n");
        return;
    }
    if ctx.opts.exact_wrapping {
        for s in stmts {
            emit_rs_stmt(w, s, indent, ctx, depth);
        }
        return;
    }
    let mut cur = ctx.ranges.clone();
    for s in stmts {
        let sctx = ctx.with_ranges(&cur);
        emit_rs_stmt(w, s, indent, &sctx, depth);
        crate::print_rs_bounds::advance_rs_ranges(s, &mut cur, ctx);
    }
}

pub(crate) fn emit_rs_stmt_pub(
    w: &mut SourceWriter,
    stmt: &RsStmt,
    indent: usize,
    ctx: &RsCtx<'_>,
    depth: usize,
) {
    emit_rs_stmt(w, stmt, indent, ctx, depth);
}

fn emit_rs_stmt(w: &mut SourceWriter, stmt: &RsStmt, indent: usize, ctx: &RsCtx<'_>, depth: usize) {
    if depth > MAX_STMT_EMIT_DEPTH {
        return;
    }
    match stmt {
        RsStmt::Expr(e) => {
            w.indent(indent);
            emit_rs_expr(w, e, ctx, 0);
            w.push_str(";\n");
        }
        RsStmt::Assign { lhs, rhs } => {
            w.indent(indent);
            let lty = ctx.effective_ty(lhs);
            if crate::print_rs_w12::try_emit_rs_wrap_assign(w, lhs, rhs, &lty, ctx) {
                return;
            }
            if matches!(lhs.kind, AstExprKind::Var(_))
                && is_rs_int(&lty)
                && let Some(cmp) = crate::print_rs_call::match_rs_compound(lhs, rhs, &lty, ctx)
            {
                crate::print_rs_call::emit_rs_compound(w, lhs, &lty, cmp, ctx);
                return;
            }
            if !ctx.opts.exact_wrapping
                && !ctx.opts.extern_c
                && crate::print_rs_call::try_emit_rs_same_width_deref_assign(w, lhs, rhs, ctx)
            {
                return;
            }
            if ctx.opts.extern_c {
                match &lhs.kind {
                    AstExprKind::Unary {
                        op: AstUnaryOp::Deref,
                        arg,
                    } => {
                        let pty = AstType::ptr(lty.clone());
                        w.push_str("core::ptr::write_unaligned(");
                        emit_rs_coerced(w, arg, &pty, ctx, 0);
                        w.push_str(", ");
                        emit_rs_coerced(w, rhs, &lty, ctx, 0);
                        w.push_str(");\n");
                        return;
                    }
                    AstExprKind::Index { base, index }
                        if !matches!(ctx.effective_ty(base), AstType::Array { .. }) =>
                    {
                        let pty = AstType::ptr(lty.clone());
                        w.push_str("core::ptr::write_unaligned((");
                        emit_rs_coerced(w, base, &pty, ctx, 0);
                        w.push_str(").wrapping_add(");
                        emit_rs_coerced(w, index, &AstType::uint(64), ctx, 0);
                        w.push_str(" as usize), ");
                        emit_rs_coerced(w, rhs, &lty, ctx, 0);
                        w.push_str(");\n");
                        return;
                    }
                    AstExprKind::Member { .. } => {
                        w.push_str("core::ptr::write_unaligned((&raw mut ");
                        emit_rs_lvalue(w, lhs, ctx, 0);
                        if lty != AstType::Void {
                            w.push_str(") as *mut () as ");
                            w.push_str(&format_rs_type(&AstType::ptr(lty.clone())));
                            w.push_str(", ");
                        } else {
                            w.push_str("), ");
                        }
                        emit_rs_coerced(w, rhs, &lty, ctx, 0);
                        w.push_str(");\n");
                        return;
                    }
                    _ => {}
                }
            }
            emit_rs_lvalue(w, lhs, ctx, 0);
            w.push_str(" = ");
            if let Some(bl) = crate::print_rs_w12::try_format_rs_char_store_lit(lhs, &lty, rhs, ctx)
            {
                w.push_str(&bl);
            } else {
                crate::print_rs_prec::emit_rs_top_coerced(w, rhs, &lty, ctx, 0);
            }
            w.push_str(";\n");
        }
        RsStmt::VarDecl { var, init } => {
            w.indent(indent);
            if ctx.opts.exact_wrapping || ctx.mutated.contains(&var.name) {
                w.push_str("let mut ");
            } else {
                w.push_str("let ");
            }
            w.push_str(&sanitize_rs_ident(&var.name));
            if crate::print_rs_w12::try_emit_rs_wrap_decl(w, var, init.as_ref(), ctx) {
                return;
            }
            let omit_ty = !ctx.opts.exact_wrapping
                && init.as_ref().is_some_and(|e| {
                    if matches!(e.kind, AstExprKind::IntLit(_)) {
                        return false;
                    }
                    if !is_rs_ptr(&var.ty) {
                        return !crate::print_rs_call::rs_is_untyped_int_init(e, 0);
                    }
                    crate::print_rs_call::rs_ptr_init_has_explicit_ty(e, &var.ty, ctx)
                });
            if !omit_ty {
                w.push_str(": ");
                w.push_str(&format_rs_type(&var.ty));
            }
            w.push_str(" = ");
            match init {
                Some(e) => crate::print_rs_prec::emit_rs_top_coerced(w, e, &var.ty, ctx, 0),
                None => w.push_str(&if ctx.opts.exact_wrapping {
                    default_rs_value(&var.ty)
                } else {
                    crate::print_rs_readable::readable_default_rs_value(&var.ty)
                }),
            }
            w.push_str(";\n");
        }
        RsStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            if matches!(cond.kind, AstExprKind::BoolLit(true)) {
                emit_rs_stmts(w, then_body, indent, ctx, depth + 1);
            } else if matches!(cond.kind, AstExprKind::BoolLit(false)) {
                if let Some(eb) = else_body {
                    emit_rs_stmts(w, eb, indent, ctx, depth + 1);
                }
            } else {
                w.indent(indent);
                emit_rs_if(w, cond, then_body, else_body.as_deref(), indent, ctx, depth);
            }
        }
        RsStmt::ForRange {
            var,
            start,
            end,
            inclusive,
            body,
        } => {
            w.indent(indent);
            w.push_str("for ");
            w.push_str(&sanitize_rs_ident(&var.name));
            w.push_str(" in ");
            let need_suf = ctx.opts.exact_wrapping
                || (matches!(start.kind, AstExprKind::IntLit(_))
                    && matches!(end.kind, AstExprKind::IntLit(_))
                    && rs_int_bits_signed(&var.ty) != (32, true));
            crate::print_rs_readable::emit_rs_range_bound(w, start, &var.ty, need_suf, ctx);
            w.push_str(if *inclusive { "..=" } else { ".." });
            crate::print_rs_readable::emit_rs_range_bound(
                w,
                end,
                &var.ty,
                ctx.opts.exact_wrapping,
                ctx,
            );
            w.push_str(" {\n");
            if ctx.opts.exact_wrapping {
                emit_rs_stmts(w, body, indent + 1, ctx, depth + 1);
            } else {
                let mut lstate = ctx.ranges.clone();
                let mods = crate::print_rs_prec::collect_mutated_rs_vars(body, ctx.env);
                lstate.kill_all(&mods);
                lstate.kill_var(&var.name);
                if ctx.env.get(&var.name) == Some(&var.ty)
                    && matches!(
                        var.ty,
                        AstType::Int { signed: false, .. } | AstType::Unknown { .. }
                    )
                {
                    let wb = rs_int_bits_signed(&var.ty).0;
                    if let (Some(sr), Some(er)) = (
                        crate::print_rs_bounds::eval_urange_in(start, wb, ctx, 0),
                        crate::print_rs_bounds::eval_urange_in(end, wb, ctx, 0),
                    ) {
                        let hi = if *inclusive {
                            er.hi
                        } else {
                            er.hi.saturating_sub(1)
                        };
                        lstate.set_range(
                            &var.name,
                            crate::print_rs_bounds::URange { lo: sr.lo, hi },
                            wb,
                        );
                        if hi >= sr.lo {
                            crate::print_rs_bounds_loop::seed_for_range_secondaries(
                                ctx.ranges,
                                body,
                                hi - sr.lo,
                                ctx,
                                &mut lstate,
                            );
                        }
                    }
                    if let AstExprKind::Var(en) = &end.kind
                        && !mods.contains(en)
                        && !ctx.addr_taken.contains(en)
                        && ctx.effective_ty(end) == end.ty
                        && matches!(
                            end.ty,
                            AstType::Int { signed: false, .. } | AstType::Unknown { .. }
                        )
                        && rs_int_bits_signed(&end.ty).0 == wb
                    {
                        lstate.ge.insert((en.clone(), var.name.clone()));
                    }
                }
                let lctx = ctx.with_ranges(&lstate);
                emit_rs_stmts(w, body, indent + 1, &lctx, depth + 1);
            }
            w.indent(indent);
            w.push_str("}\n");
        }
        RsStmt::While { cond, body } => {
            if ctx.opts.exact_wrapping {
                w.indent(indent);
                if matches!(cond.kind, AstExprKind::BoolLit(true)) {
                    w.push_str("loop {\n");
                } else {
                    w.push_str("while ");
                    emit_rs_bool(w, cond, ctx, 0);
                    w.push_str(" {\n");
                }
                emit_rs_stmts(w, body, indent + 1, ctx, depth + 1);
                w.indent(indent);
                w.push_str("}\n");
            } else {
                let mut lstate = ctx.ranges.clone();
                let mods = crate::print_rs_prec::collect_mutated_rs_vars(body, ctx.env);
                lstate.kill_all(&mods);
                crate::print_rs_bounds::seed_monotone_loop_bounds(
                    ctx.ranges,
                    body,
                    Some(cond),
                    None,
                    None,
                    ctx,
                    &mut lstate,
                );
                let lctx = ctx.with_ranges(&lstate);
                w.indent(indent);
                if matches!(cond.kind, AstExprKind::BoolLit(true)) {
                    w.push_str("loop {\n");
                } else {
                    w.push_str("while ");
                    emit_rs_bool(w, cond, &lctx, 0);
                    w.push_str(" {\n");
                }
                let mut bstate = lstate.clone();
                crate::print_rs_bounds::refine_from_cond(cond, true, &mut bstate, &lctx);
                let bctx = ctx.with_ranges(&bstate);
                emit_rs_stmts(w, body, indent + 1, &bctx, depth + 1);
                w.indent(indent);
                w.push_str("}\n");
            }
        }
        RsStmt::DoWhile { body, cond } => {
            w.indent(indent);
            w.push_str("loop {\n");
            if ctx.opts.exact_wrapping {
                emit_rs_stmts(w, body, indent + 1, ctx, depth + 1);
                w.indent(indent + 1);
                w.push_str("if !(");
                emit_rs_bool(w, cond, ctx, 0);
                w.push_str(") { break; }\n");
            } else {
                let mut lstate = ctx.ranges.clone();
                let mods = crate::print_rs_prec::collect_mutated_rs_vars(body, ctx.env);
                lstate.kill_all(&mods);
                crate::print_rs_bounds::seed_monotone_loop_bounds(
                    ctx.ranges,
                    body,
                    None,
                    Some(cond),
                    None,
                    ctx,
                    &mut lstate,
                );
                let lctx = ctx.with_ranges(&lstate);
                emit_rs_stmts(w, body, indent + 1, &lctx, depth + 1);
                let cstate = {
                    let mut s = lstate.clone();
                    s.kill_all(&mods);
                    s
                };
                let cctx = ctx.with_ranges(&cstate);
                w.indent(indent + 1);
                let neg = crate::rust_stmt_opt::negate_non_float_cmp(cond.clone());
                w.push_str("if ");
                emit_rs_bool(w, &neg, &cctx, 0);
                w.push_str(" { break; }\n");
            }
            w.indent(indent);
            w.push_str("}\n");
        }
        RsStmt::Switch {
            selector,
            arms,
            default,
        } => {
            w.indent(indent);
            let sty = ctx.effective_ty(selector);
            let match_ty = if is_rs_int(&sty) {
                sty
            } else {
                AstType::uint(64)
            };
            w.push_str("match ");
            emit_rs_coerced(w, selector, &match_ty, ctx, 0);
            w.push_str(" {\n");
            let mut seen = std::collections::BTreeSet::new();
            let (mbits, msigned) = ctx.int_bits_signed(&match_ty);
            for (vals, body) in arms {
                let pats = crate::print_rs_call::format_rs_match_pats(
                    vals,
                    &mut seen,
                    mbits,
                    msigned,
                    ctx.opts.exact_wrapping,
                );
                if pats.is_empty() {
                    continue;
                }
                w.indent(indent + 1);
                w.push_str(&pats.join(" | "));
                if !crate::print_rs_call::try_emit_inline_match_arm(w, body, ctx) {
                    w.push_str(" => {\n");
                    emit_rs_stmts(w, body, indent + 2, ctx, depth + 1);
                    w.indent(indent + 1);
                    w.push_str("}\n");
                }
            }
            w.indent(indent + 1);
            if let Some(def) = default {
                w.push_str("_");
                if !crate::print_rs_call::try_emit_inline_match_arm(w, def, ctx) {
                    w.push_str(" => {\n");
                    emit_rs_stmts(w, def, indent + 2, ctx, depth + 1);
                    w.indent(indent + 1);
                    w.push_str("}\n");
                }
            } else {
                w.push_str("_ => {}\n");
            }
            w.indent(indent);
            w.push_str("}\n");
        }
        RsStmt::Block(inner) => {
            w.indent(indent);
            w.push_str("{\n");
            emit_rs_stmts(w, inner, indent + 1, ctx, depth + 1);
            w.indent(indent);
            w.push_str("}\n");
        }
        RsStmt::LabeledBlock { label, body } => {
            w.indent(indent);
            let _ok = writeln!(w.buf, "'{label}: {{");
            w.advance_cursor_to_end();
            emit_rs_stmts(w, body, indent + 1, ctx, depth + 1);
            w.indent(indent);
            w.push_str("}\n");
        }
        RsStmt::LabeledLoop { label, body } => {
            w.indent(indent);
            let _ok = writeln!(w.buf, "'{label}: loop {{");
            w.advance_cursor_to_end();
            if ctx.opts.exact_wrapping {
                emit_rs_stmts(w, body, indent + 1, ctx, depth + 1);
            } else {
                let mut lstate = ctx.ranges.clone();
                let mods = crate::print_rs_prec::collect_mutated_rs_vars(body, ctx.env);
                lstate.kill_all(&mods);
                crate::print_rs_bounds::seed_monotone_loop_bounds(
                    ctx.ranges,
                    body,
                    None,
                    None,
                    Some(label.as_str()),
                    ctx,
                    &mut lstate,
                );
                let lctx = ctx.with_ranges(&lstate);
                emit_rs_stmts(w, body, indent + 1, &lctx, depth + 1);
            }
            w.indent(indent);
            w.push_str("}\n");
        }
        RsStmt::Break(None) => {
            w.indent(indent);
            w.push_str("break;\n");
        }
        RsStmt::Break(Some(lbl)) => {
            w.indent(indent);
            let _ok = writeln!(w.buf, "break '{lbl};");
            w.advance_cursor_to_end();
        }
        RsStmt::Continue(None) => {
            w.indent(indent);
            w.push_str("continue;\n");
        }
        RsStmt::Continue(Some(lbl)) => {
            w.indent(indent);
            let _ok = writeln!(w.buf, "continue '{lbl};");
            w.advance_cursor_to_end();
        }
        RsStmt::Return(val) => {
            w.indent(indent);
            if *ctx.ret_ty == AstType::Void {
                if let Some(e) = val
                    && !e.is_pure()
                {
                    emit_rs_expr(w, e, ctx, 0);
                    w.push_str(";\n");
                    w.indent(indent);
                }
                w.push_str("return;\n");
            } else {
                w.push_str("return ");
                match val {
                    Some(e) => crate::print_rs_prec::emit_rs_top_coerced(w, e, ctx.ret_ty, ctx, 0),
                    None => w.push_str(&default_rs_value(ctx.ret_ty)),
                }
                w.push_str(";\n");
            }
        }
        RsStmt::Comment(text) => {
            w.indent(indent);
            w.push_str("// ");
            w.push_str(&text.replace('\n', " "));
            w.push_str("\n");
        }
        RsStmt::StateMachine { arms } => {
            w.indent(indent);
            w.push_str("let mut __cfg_state: u32 = 0;\n");
            w.indent(indent);
            w.push_str("'__cfg: loop {\n");
            w.indent(indent + 1);
            w.push_str("match __cfg_state {\n");
            for (id, body) in arms {
                w.indent(indent + 2);
                let suf = if ctx.opts.exact_wrapping { "u32" } else { "" };
                let _ok = writeln!(w.buf, "{id}{suf} => {{");
                w.advance_cursor_to_end();
                if ctx.opts.exact_wrapping {
                    emit_rs_stmts(w, body, indent + 3, ctx, depth + 1);
                } else {
                    let empty = crate::print_rs_bounds::RsRangeState::default();
                    let sctx = ctx.with_ranges(&empty);
                    emit_rs_stmts(w, body, indent + 3, &sctx, depth + 1);
                }
                w.indent(indent + 2);
                w.push_str("}\n");
            }
            w.indent(indent + 2);
            w.push_str("_ => break '__cfg,\n");
            w.indent(indent + 1);
            w.push_str("}\n");
            w.indent(indent);
            w.push_str("}\n");
        }
        RsStmt::SetStateContinue(next) => {
            w.indent(indent);
            let suf = if ctx.opts.exact_wrapping { "u32" } else { "" };
            let _ok = writeln!(w.buf, "__cfg_state = {next}{suf}; continue '__cfg;");
            w.advance_cursor_to_end();
        }
        RsStmt::BreakStateMachine => {
            w.indent(indent);
            w.push_str("break '__cfg;\n");
        }
    }
}

fn emit_rs_if<'a>(
    w: &mut SourceWriter,
    mut cond: &'a AstExpr,
    mut then_body: &'a [RsStmt],
    mut else_body: Option<&'a [RsStmt]>,
    indent: usize,
    ctx: &RsCtx<'_>,
    depth: usize,
) {
    let mut cur_ranges = if ctx.opts.exact_wrapping {
        crate::print_rs_bounds::RsRangeState::default()
    } else {
        ctx.ranges.clone()
    };
    loop {
        let cctx = if ctx.opts.exact_wrapping {
            ctx.with_ranges(ctx.ranges)
        } else {
            ctx.with_ranges(&cur_ranges)
        };
        w.push_str("if ");
        emit_rs_bool(w, cond, &cctx, 0);
        w.push_str(" {\n");
        if ctx.opts.exact_wrapping {
            emit_rs_stmts(w, then_body, indent + 1, ctx, depth + 1);
        } else {
            let mut ts = cur_ranges.clone();
            crate::print_rs_bounds::refine_from_cond(cond, true, &mut ts, &cctx);
            let tctx = ctx.with_ranges(&ts);
            emit_rs_stmts(w, then_body, indent + 1, &tctx, depth + 1);
        }
        w.indent(indent);
        let Some(eb) = else_body.filter(|e| !e.is_empty()) else {
            w.push_str("}\n");
            return;
        };
        if !ctx.opts.exact_wrapping {
            let mut es = cur_ranges.clone();
            crate::print_rs_bounds::refine_from_cond(cond, false, &mut es, &cctx);
            cur_ranges = es;
        }
        if let [
            RsStmt::If {
                cond: ec,
                then_body: et,
                else_body: ee,
            },
        ] = eb
        {
            w.push_str("} else ");
            cond = ec;
            then_body = et;
            else_body = ee.as_deref();
            continue;
        }
        let ectx = if ctx.opts.exact_wrapping {
            ctx.with_ranges(ctx.ranges)
        } else {
            ctx.with_ranges(&cur_ranges)
        };
        w.push_str("} else {\n");
        emit_rs_stmts(w, eb, indent + 1, &ectx, depth + 1);
        w.indent(indent);
        w.push_str("}\n");
        return;
    }
}
