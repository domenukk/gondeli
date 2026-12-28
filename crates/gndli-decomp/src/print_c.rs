//! Deterministic ISO C11 emitter with operator-precedence minimal parentheses and
//! bidirectional [`SourceMap`] spans.

use core::fmt::Write as _;
use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

pub(crate) use crate::print_c_fmt::prefixed_name;
use crate::print_c_fmt::{
    CompoundForm, IntFmtCtx, PREC_ADD, PREC_POSTFIX, PREC_TERNARY, PREC_UNARY, body_always_returns,
    c_bin_prec, c_break_prio, c_expr_actual_bits, child_needs_clarifying_parens,
    collect_referenced_vars, default_c_return_value, format_c_case_literal, is_byte_ptr_or_array,
    is_zero_init_scalar, match_compound_assign, scaled_int_ptr_offset, try_format_c_char_lit,
};
pub use crate::print_c_fmt::{
    escape_c_string, format_c_decl, format_c_int_literal, format_c_signature, format_c_type,
};
use crate::source_map::SourceWriter;
pub use crate::source_map::{SourceMap, SourceSpan};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstType, AstUnaryOp,
    sanitize_c_ident,
};
use crate::print_c_cast::{
    emit_c_coerced, emit_c_lit_or_expr, expr_yields_c_ptr, is_direct_byte_ptr_arith_mode,
    is_null_int, peel_subint_for_writer,
};

/// Maximum recursive expression/statement emission depth (guards against stack overflow).
const MAX_EMIT_DEPTH: usize = 512;

/// Options controlling [`emit_c_func`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrintCConfig {
    /// Optional symbol prefix prepended to the emitted function definition name (e.g. `"gndli_"`).
    pub fn_prefix: Option<String>,
    /// Emit `static` linkage before the function signature.
    pub is_static: bool,
    /// Emit `(void)param;` lines for unused parameters (keeps `-Wunused-parameter -Werror` clean).
    pub silence_unused_params: bool,
    /// Emit `aligned(1), may_alias` scalar typedefs on pointer dereferences (for exported TUs).
    #[serde(default)]
    pub unaligned_mem_access: bool,
}

/// Emit a single [`AstFunc`] as deterministic ISO C11 together with its [`SourceMap`].
#[must_use]
pub fn emit_c_func(func: &AstFunc, config: &PrintCConfig) -> (String, SourceMap) {
    emit_c_func_with_ptr_bits(func, config, 64)
}

/// Internal variant supplying the guest pointer width (`32` or `64`) for readable pointer casts.
pub(crate) fn emit_c_func_with_ptr_bits(
    func: &AstFunc,
    config: &PrintCConfig,
    ptr_bits: u16,
) -> (String, SourceMap) {
    let mut w = SourceWriter::new();
    w.unaligned = config.unaligned_mem_access;
    w.ptr_bits = ptr_bits.clamp(32, 64);
    if !config.unaligned_mem_access {
        w.safe_subint_vars = crate::print_c_cast::collect_safe_subint_vars(func);
    }
    w.enable_wrap(120, 160);
    let emit_name = prefixed_name(&func.name, config.fn_prefix.as_deref());

    let sig_start = w.mark();
    if config.is_static {
        w.push_str("static ");
    }
    w.push_str(&format_c_signature(
        &func.ret_ty,
        &emit_name,
        &func.params,
        func.variadic,
    ));
    w.record_span(sig_start, Some(func.entry));
    w.push_str(" {\n");

    // Emit zero-initialized local variable declarations so `-Wuninitialized` stays silent.
    for local in &func.locals {
        w.indent(1);
        if local.name == "stack_frame" {
            w.push_str("_Alignas(16) ");
        }
        w.push_str(&format_c_decl(&local.ty, &local.name));
        if is_zero_init_scalar(&local.ty) {
            w.push_str(" = 0");
        } else if matches!(local.ty, AstType::Bool) {
            w.push_str(" = false");
        } else if matches!(local.ty, AstType::Array { .. })
            || matches!(&local.ty, AstType::Named { kind, .. } if kind == "struct" || kind == "union")
        {
            w.push_str(" = {0}");
        } else if local.ty.is_ptr() {
            w.push_str(" = NULL");
        }
        w.push_str(";\n");
    }

    if config.silence_unused_params {
        let used = collect_referenced_vars(&func.body);
        for param in &func.params {
            if !used.contains(&param.name) {
                w.indent(1);
                w.push_str("(void)");
                w.push_str(&param.name);
                w.push_str(";\n");
            }
        }
    }

    if !func.locals.is_empty() && !func.body.is_empty() {
        w.push_str("\n");
    }

    emit_c_stmts(&mut w, &func.body, 1, &func.ret_ty, 0);

    // Ensure non-void functions always have a fallback return on fallthrough (`-Wreturn-type`).
    let returns = if config.unaligned_mem_access {
        body_always_returns(&func.body)
    } else {
        crate::print_c_fmt::body_always_returns_readable(&func.body)
    };
    if func.ret_ty != AstType::Void && !returns {
        let start = w.mark();
        w.indent(1);
        w.push_str("return ");
        w.push_str(&default_c_return_value(&func.ret_ty));
        w.push_str(";\n");
        w.record_span(start, Some(func.entry));
    }

    w.push_str("}\n");
    w.finish()
}

fn emit_c_stmts(
    w: &mut SourceWriter,
    stmts: &[AstStmt],
    indent: usize,
    ret_ty: &AstType,
    depth: usize,
) {
    if depth > MAX_EMIT_DEPTH {
        w.indent(indent);
        w.push_str("/* nesting depth limit reached */\n");
        return;
    }
    for stmt in stmts {
        emit_c_stmt(w, stmt, indent, ret_ty, depth + 1);
    }
    // ISO C11 forbids a label immediately before `}` (that is a C23 extension).
    if matches!(stmts.last().map(|s| &s.kind), Some(AstStmtKind::Label(_))) {
        w.indent(indent);
        w.push_str(";\n");
    }
}

fn emit_c_stmt(
    w: &mut SourceWriter,
    stmt: &AstStmt,
    indent: usize,
    ret_ty: &AstType,
    depth: usize,
) {
    if depth > MAX_EMIT_DEPTH {
        return;
    }
    let start = w.mark();
    match &stmt.kind {
        AstStmtKind::Expr(e) => {
            w.indent(indent);
            emit_c_expr(w, e, 0, 0);
            w.push_str(";\n");
        }
        AstStmtKind::Assign { lhs, rhs } => {
            w.indent(indent);
            emit_c_assign_inner(w, lhs, rhs);
            w.push_str(";\n");
        }
        AstStmtKind::VarDecl { var, init } => {
            w.indent(indent);
            w.push_str(&format_c_decl(&var.ty, &var.name));
            if let Some(e) = init {
                w.push_str(" = ");
                emit_c_coerced(w, e, &var.ty);
            } else if is_zero_init_scalar(&var.ty) {
                w.push_str(" = 0");
            }
            w.push_str(";\n");
        }
        AstStmtKind::If {
            cond,
            then_body,
            else_body,
        } => {
            w.indent(indent);
            w.push_str("if (");
            let c = if w.unaligned {
                cond
            } else {
                crate::print_c_fmt::peel_widening_int_cast(cond)
            };
            emit_c_expr(w, c, 0, 0);
            w.push_str(") {\n");
            emit_c_stmts(w, then_body, indent + 1, ret_ty, depth + 1);
            w.indent(indent);
            if let Some(eb) = else_body
                && !eb.is_empty()
            {
                if eb.len() == 1
                    && matches!(eb[0].kind, AstStmtKind::If { .. })
                    && depth + 1 < MAX_EMIT_DEPTH
                {
                    w.push_str("} else ");
                    emit_c_if_chain(w, &eb[0], indent, ret_ty, depth + 1);
                } else {
                    w.push_str("} else {\n");
                    emit_c_stmts(w, eb, indent + 1, ret_ty, depth + 1);
                    w.indent(indent);
                    w.push_str("}\n");
                }
            } else {
                w.push_str("}\n");
            }
        }
        AstStmtKind::While { cond, body } => {
            w.indent(indent);
            w.push_str("while (");
            let c = if w.unaligned {
                cond
            } else {
                crate::print_c_fmt::peel_widening_int_cast(cond)
            };
            emit_c_expr(w, c, 0, 0);
            w.push_str(") {\n");
            emit_c_stmts(w, body, indent + 1, ret_ty, depth + 1);
            w.indent(indent);
            w.push_str("}\n");
        }
        AstStmtKind::DoWhile { body, cond } => {
            w.indent(indent);
            w.push_str("do {\n");
            emit_c_stmts(w, body, indent + 1, ret_ty, depth + 1);
            w.indent(indent);
            w.push_str("} while (");
            let c = if w.unaligned {
                cond
            } else {
                crate::print_c_fmt::peel_widening_int_cast(cond)
            };
            emit_c_expr(w, c, 0, 0);
            w.push_str(");\n");
        }
        AstStmtKind::For {
            init,
            cond,
            step,
            body,
        } => {
            w.indent(indent);
            w.push_str("for (");
            if let Some(i) = init {
                emit_c_inline_stmt(w, i);
            }
            w.push_str("; ");
            if let Some(c) = cond {
                emit_c_expr(w, c, 0, 0);
            }
            w.push_str("; ");
            if let Some(s) = step {
                emit_c_inline_stmt(w, s);
            }
            w.push_str(") {\n");
            emit_c_stmts(w, body, indent + 1, ret_ty, depth + 1);
            w.indent(indent);
            w.push_str("}\n");
        }
        AstStmtKind::Switch {
            selector,
            arms,
            default,
        } => {
            w.indent(indent);
            w.push_str("switch (");
            let sel = if !w.unaligned && selector.ty.is_int_or_bool() {
                crate::print_c_cast::peel_c_switch_selector(selector, arms)
            } else {
                selector
            };
            if sel.ty.is_int_or_bool() {
                emit_c_expr(w, sel, 0, 0);
            } else {
                w.push_str("(uint64_t)");
                emit_c_expr(w, sel, PREC_UNARY, 0);
            }
            w.push_str(") {\n");
            let mut seen_cases = BTreeSet::new();
            let arm_count = arms.len();
            for (arm_idx, arm) in arms.iter().enumerate() {
                let mut emitted_any = false;
                for &val in &arm.values {
                    if !seen_cases.insert(val) {
                        continue;
                    }
                    w.indent(indent + 1);
                    let lit = format_c_case_literal(val, &sel.ty);
                    let _ok = writeln!(w.buf, "case {lit}:");
                    w.advance_cursor_to_end();
                    emitted_any = true;
                }
                if !emitted_any {
                    continue;
                }
                emit_c_stmts(w, &arm.body, indent + 2, ret_ty, depth + 1);
                let is_last_with_no_default = arm_idx + 1 == arm_count && default.is_none();
                if arm.falls_through && !is_last_with_no_default {
                    w.indent(indent + 2);
                    w.push_str("/* fallthrough */\n");
                } else if !arm.body.last().is_some_and(AstStmt::terminates) {
                    w.indent(indent + 2);
                    w.push_str("break;\n");
                }
            }
            if let Some(def) = default {
                w.indent(indent + 1);
                w.push_str("default:\n");
                emit_c_stmts(w, def, indent + 2, ret_ty, depth + 1);
                if !def.last().is_some_and(AstStmt::terminates) {
                    w.indent(indent + 2);
                    w.push_str("break;\n");
                }
            }
            w.indent(indent);
            w.push_str("}\n");
        }
        AstStmtKind::Break => {
            w.indent(indent);
            w.push_str("break;\n");
        }
        AstStmtKind::Continue => {
            w.indent(indent);
            w.push_str("continue;\n");
        }
        AstStmtKind::Goto(lbl) => {
            w.indent(indent);
            w.push_str("goto ");
            w.push_str(&sanitize_c_ident(lbl, "lbl"));
            w.push_str(";\n");
        }
        AstStmtKind::Label(lbl) => {
            w.push_str(&sanitize_c_ident(lbl, "lbl"));
            w.push_str(":\n");
        }
        AstStmtKind::Return(val) => {
            w.indent(indent);
            if *ret_ty == AstType::Void {
                if let Some(e) = val
                    && !e.is_pure()
                {
                    w.push_str("(void)(");
                    emit_c_expr(w, e, 0, 0);
                    w.push_str(");\n");
                    w.indent(indent);
                }
                w.push_str("return;\n");
            } else {
                w.push_str("return ");
                match val {
                    Some(e) => emit_c_coerced(w, e, ret_ty),
                    None => w.push_str(&default_c_return_value(ret_ty)),
                }
                w.push_str(";\n");
            }
        }
        AstStmtKind::Comment(text) => {
            w.indent(indent);
            w.push_str("/* ");
            w.push_str(&text.replace("*/", "* /").replace('\n', " "));
            w.push_str(" */\n");
        }
        AstStmtKind::Block(inner) => {
            w.indent(indent);
            w.push_str("{\n");
            emit_c_stmts(w, inner, indent + 1, ret_ty, depth + 1);
            w.indent(indent);
            w.push_str("}\n");
        }
    }
    w.record_span(start, stmt.origin_addr);
}

fn emit_c_if_chain(
    w: &mut SourceWriter,
    stmt: &AstStmt,
    indent: usize,
    ret_ty: &AstType,
    depth: usize,
) {
    let start = w.mark();
    if let AstStmtKind::If {
        cond,
        then_body,
        else_body,
    } = &stmt.kind
    {
        w.push_str("if (");
        emit_c_expr(w, cond, 0, 0);
        w.push_str(") {\n");
        emit_c_stmts(w, then_body, indent + 1, ret_ty, depth + 1);
        w.indent(indent);
        if let Some(eb) = else_body
            && !eb.is_empty()
        {
            if eb.len() == 1
                && matches!(eb[0].kind, AstStmtKind::If { .. })
                && depth + 1 < MAX_EMIT_DEPTH
            {
                w.push_str("} else ");
                emit_c_if_chain(w, &eb[0], indent, ret_ty, depth + 1);
            } else {
                w.push_str("} else {\n");
                emit_c_stmts(w, eb, indent + 1, ret_ty, depth + 1);
                w.indent(indent);
                w.push_str("}\n");
            }
        } else {
            w.push_str("}\n");
        }
    }
    w.record_span(start, stmt.origin_addr);
}

fn emit_c_assign_inner(w: &mut SourceWriter, lhs: &AstExpr, rhs: &AstExpr) {
    let rhs_for_ptr = match &rhs.kind {
        AstExprKind::Cast { target, expr } if target == &lhs.ty && target.is_ptr() => expr.as_ref(),
        _ => rhs,
    };
    let rhs_is_non_byte_ptr = expr_yields_c_ptr(rhs_for_ptr) && !is_byte_ptr_or_array(&lhs.ty);
    if !w.unaligned
        && rhs_is_non_byte_ptr
        && matches!(lhs.kind, AstExprKind::Var(_))
        && let AstExprKind::Binary {
            op: bop @ (AstBinaryOp::Add | AstBinaryOp::Sub),
            lhs: bl,
            rhs: br,
        } = &rhs_for_ptr.kind
        && crate::ast_struct_opt::expr_struct_eq(bl, lhs, 0)
        && let Some(k) = scaled_int_ptr_offset(*bop, &lhs.ty, br)
    {
        if k == 1 {
            w.push_str(if *bop == AstBinaryOp::Add { "++" } else { "--" });
            emit_c_expr(w, lhs, PREC_UNARY, 0);
        } else {
            emit_c_expr(w, lhs, 0, 0);
            w.push_str(if *bop == AstBinaryOp::Add {
                " += "
            } else {
                " -= "
            });
            let _ok = write!(w.buf, "{k}");
            w.advance_cursor_to_end();
        }
        return;
    }
    if let Some(form) = match_compound_assign(lhs, rhs, rhs_is_non_byte_ptr) {
        match form {
            CompoundForm::PreInc => {
                w.push_str("++");
                emit_c_expr(w, lhs, PREC_UNARY, 0);
                return;
            }
            CompoundForm::PreDec => {
                w.push_str("--");
                emit_c_expr(w, lhs, PREC_UNARY, 0);
                return;
            }
            CompoundForm::AssignOp(sym, operand) if !expr_yields_c_ptr(operand) => {
                emit_c_expr(w, lhs, 0, 0);
                w.push_str(" ");
                w.push_str(sym);
                w.push_str(" ");
                let in_bit = matches!(sym, "&=" | "|=" | "^=");
                emit_c_lit_or_expr(
                    w,
                    operand,
                    IntFmtCtx {
                        allow_unsuffixed: !matches!(lhs.ty, AstType::Int { signed: true, .. }),
                        in_bitwise: in_bit,
                        in_eq_byte: false,
                    },
                    0,
                    0,
                );
                return;
            }
            _ => {}
        }
    }
    emit_c_expr(w, lhs, 0, 0);
    w.push_str(" = ");
    if !w.unaligned
        && crate::print_c_cast::is_char_lvalue(lhs)
        && let AstExprKind::IntLit(v) = rhs.kind
        && let Some(clit) = try_format_c_char_lit(v, lhs)
    {
        w.push_str(&clit);
        return;
    }
    emit_c_coerced(w, rhs, &lhs.ty);
}

fn emit_c_inline_stmt(w: &mut SourceWriter, stmt: &AstStmt) {
    match &stmt.kind {
        AstStmtKind::Assign { lhs, rhs } => emit_c_assign_inner(w, lhs, rhs),
        AstStmtKind::VarDecl { var, init } => {
            w.push_str(&format_c_decl(&var.ty, &var.name));
            if let Some(e) = init {
                w.push_str(" = ");
                emit_c_coerced(w, e, &var.ty);
            }
        }
        AstStmtKind::Expr(e) => emit_c_expr(w, e, 0, 0),
        _ => {}
    }
}

/// Format a single C11 expression with minimal operator-precedence parentheses.
#[must_use]
pub fn format_c_expr(expr: &AstExpr) -> String {
    let mut w = SourceWriter::new();
    emit_c_expr(&mut w, expr, 0, 0);
    w.buf
}

pub(crate) fn emit_c_expr(w: &mut SourceWriter, expr: &AstExpr, parent_prec: u8, depth: usize) {
    let allow_subint = core::mem::take(&mut w.allow_subint_promo) && !w.unaligned;
    if depth > MAX_EMIT_DEPTH {
        w.push_str("0 /* expr depth */");
        return;
    }
    match &expr.kind {
        AstExprKind::IntLit(val) => {
            w.push_str(&format_c_int_literal(*val, &expr.ty));
        }
        AstExprKind::BoolLit(b) => {
            w.push_str(if *b { "true" } else { "false" });
        }
        AstExprKind::FloatLit { bits, raw_bits } => {
            if *bits <= 32 {
                let f = f32::from_bits(*raw_bits as u32);
                if f.is_finite() {
                    let s = format!("{f}");
                    if s.contains('.') || s.contains('e') || s.contains('E') {
                        w.push_str(&format!("{s}f"));
                    } else {
                        w.push_str(&format!("{s}.0f"));
                    }
                } else {
                    w.push_str(&format!("0.0f /* raw 0x{:08x} */", *raw_bits as u32));
                }
            } else {
                let f = f64::from_bits(*raw_bits);
                if f.is_finite() {
                    let s = format!("{f}");
                    if s.contains('.') || s.contains('e') || s.contains('E') {
                        w.push_str(&s);
                    } else {
                        w.push_str(&format!("{s}.0"));
                    }
                } else {
                    w.push_str(&format!("0.0 /* raw 0x{raw_bits:016x} */"));
                }
            }
        }
        AstExprKind::StrLit(s) => {
            w.push_str(&escape_c_string(s));
        }
        AstExprKind::Var(name) => w.push_str(name),
        AstExprKind::Global { name, .. } => w.push_str(name),
        AstExprKind::Unary { op, arg } => {
            let need_paren = parent_prec > PREC_UNARY;
            if need_paren {
                w.push_str("(");
            }
            match op {
                AstUnaryOp::Neg => w.push_str("-"),
                AstUnaryOp::BitNot => w.push_str("~"),
                AstUnaryOp::LogNot => w.push_str("!"),
                AstUnaryOp::AddrOf => w.push_str("&"),
                AstUnaryOp::Deref => {
                    if w.unaligned
                        && let Some(ut) = crate::print_c_fmt::unaligned_c_scalar(&expr.ty)
                    {
                        w.push_str("*(");
                        w.push_str(ut);
                        w.push_str(" *)");
                        emit_c_expr(w, arg, PREC_UNARY, depth + 1);
                        if need_paren {
                            w.push_str(")");
                        }
                        return;
                    }
                    if !w.unaligned
                        && expr.ty.bit_width() == 8
                        && let Some((base, idx_e, delta)) =
                            crate::print_c_fmt::match_byte_ptr_deref_index(arg)
                    {
                        emit_c_expr(w, base, PREC_POSTFIX, depth + 1);
                        w.push_str("[");
                        if delta != 0 {
                            emit_c_expr(w, idx_e, PREC_ADD, depth + 1);
                            if delta < 0 {
                                w.push_str(&format!(" - {}", -delta));
                            } else {
                                w.push_str(&format!(" + {delta}"));
                            }
                        } else {
                            if crate::print_c_cast::is_nonneg_i32_expr(
                                idx_e,
                                &w.safe_subint_vars,
                                0,
                            ) {
                                w.allow_subint_promo = true;
                            }
                            emit_c_lit_or_expr(
                                w,
                                idx_e,
                                IntFmtCtx {
                                    allow_unsuffixed: true,
                                    in_bitwise: false,
                                    in_eq_byte: false,
                                },
                                0,
                                depth + 1,
                            );
                            w.allow_subint_promo = false;
                        }
                        w.push_str("]");
                        if need_paren {
                            w.push_str(")");
                        }
                        return;
                    }
                    w.push_str("*");
                }
            }
            emit_c_expr(w, arg, PREC_UNARY, depth + 1);
            if need_paren {
                w.push_str(")");
            }
        }
        AstExprKind::Binary { op, lhs, rhs } => {
            let (prec, sym) = c_bin_prec(*op);
            // Guard against `-Werror=shift-count-overflow` on narrow C operands and coerce
            // pointer-typed operands to `uintptr_t` (bitwise shifts require integers in C11).
            if crate::print_c_cast::try_emit_guarded_var_shift(w, *op, lhs, rhs, &expr.ty, depth) {
                return;
            }
            if matches!(op, AstBinaryOp::Shl | AstBinaryOp::Shr)
                && let AstExprKind::IntLit(shift_amt) = rhs.kind
            {
                if shift_amt >= 128 {
                    w.push_str("0");
                    return;
                }
                let l_ptr = expr_yields_c_ptr(lhs);
                let lhs_w = if l_ptr { 64 } else { c_expr_actual_bits(lhs) };
                let wrap_signed_shl = w.unaligned
                    && *op == AstBinaryOp::Shl
                    && !l_ptr
                    && shift_amt < u128::from(lhs_w)
                    && matches!(lhs.ty, AstType::Int { signed: true, .. });
                let need_paren = prec < parent_prec;
                if need_paren {
                    w.push_str("(");
                }
                if wrap_signed_shl {
                    let (st, ut) = match lhs.ty.bit_width() {
                        0..=32 => ("(int32_t)((uint32_t)", ")"),
                        33..=64 => ("(int64_t)((uint64_t)", ")"),
                        _ => ("(__int128)((unsigned __int128)", ")"),
                    };
                    w.push_str(st);
                    emit_c_expr(w, lhs, PREC_UNARY, depth + 1);
                    w.push_str(" << ");
                    emit_c_lit_or_expr(
                        w,
                        rhs,
                        IntFmtCtx {
                            allow_unsuffixed: true,
                            in_bitwise: false,
                            in_eq_byte: false,
                        },
                        prec + 1,
                        depth + 1,
                    );
                    w.push_str(ut);
                    if need_paren {
                        w.push_str(")");
                    }
                    return;
                }
                let need_widen_128 =
                    *op == AstBinaryOp::Shl && !l_ptr && expr.ty.bit_width() > 64 && lhs_w < 128;
                if shift_amt >= u128::from(lhs_w) || need_widen_128 {
                    let widen = if shift_amt >= 64 || need_widen_128 {
                        "(unsigned __int128)"
                    } else {
                        "(uint64_t)"
                    };
                    w.push_str(widen);
                    if l_ptr {
                        w.push_str("(uintptr_t)");
                    }
                    emit_c_expr(w, lhs, PREC_UNARY, depth + 1);
                } else if l_ptr {
                    w.push_str("(uintptr_t)");
                    emit_c_expr(w, lhs, PREC_UNARY, depth + 1);
                } else {
                    let emit_lhs = peel_subint_for_writer(w, *op, lhs, rhs, allow_subint);
                    w.allow_subint_promo = allow_subint && *op == AstBinaryOp::Shr;
                    emit_c_expr(w, emit_lhs, prec, depth + 1);
                    w.allow_subint_promo = false;
                }
                w.push_str(" ");
                w.push_str(sym);
                w.push_str(" ");
                emit_c_lit_or_expr(
                    w,
                    rhs,
                    IntFmtCtx {
                        allow_unsuffixed: true,
                        in_bitwise: false,
                        in_eq_byte: false,
                    },
                    prec + 1,
                    depth + 1,
                );
                if need_paren {
                    w.push_str(")");
                }
                return;
            }
            // Emit exact 1-byte pointer arithmetic `byte_ptr + off` directly without `(uintptr_t)`
            // whenever `lhs` is a `uint8_t`/`int8_t`/`char` pointer or array and `rhs` is a small
            // non-negative integer offset (preserving exact byte semantics in ISO C11).
            let l_is_ptr = expr_yields_c_ptr(lhs);
            let r_is_ptr = expr_yields_c_ptr(rhs);
            let scaled_ptr_k = if l_is_ptr && !r_is_ptr {
                scaled_int_ptr_offset(*op, &lhs.ty, rhs)
            } else {
                None
            };
            let is_clean_byte_ptr_add = is_direct_byte_ptr_arith_mode(*op, lhs, rhs, !w.unaligned)
                || scaled_ptr_k.is_some();
            let same_ptr_unqual = |a: &AstType, b: &AstType| match (a, b) {
                (AstType::Ptr { pointee: pa, .. }, AstType::Ptr { pointee: pb, .. }) => {
                    pa == pb || format_c_type(pa) == format_c_type(pb)
                }
                (AstType::Named { name: na, .. }, AstType::Named { name: nb, .. }) => {
                    matches!(na.as_str(), "char *" | "const char *")
                        && matches!(nb.as_str(), "char *" | "const char *")
                }
                _ => false,
            };
            let same_ptr_cmp = l_is_ptr
                && r_is_ptr
                && (lhs.ty == rhs.ty
                    || (!w.unaligned
                        && (format_c_type(&lhs.ty) == format_c_type(&rhs.ty)
                            || same_ptr_unqual(&lhs.ty, &rhs.ty))))
                && matches!(
                    op,
                    AstBinaryOp::Eq
                        | AstBinaryOp::Ne
                        | AstBinaryOp::Lt
                        | AstBinaryOp::Le
                        | AstBinaryOp::Gt
                        | AstBinaryOp::Ge
                );
            let need_int_coerce = !is_clean_byte_ptr_add
                && !same_ptr_cmp
                && !matches!(op, AstBinaryOp::LogAnd | AstBinaryOp::LogOr)
                && (l_is_ptr || r_is_ptr)
                && !(matches!(op, AstBinaryOp::Eq | AstBinaryOp::Ne)
                    && ((l_is_ptr && is_null_int(rhs)) || (r_is_ptr && is_null_int(lhs))));
            let in_bitwise = matches!(
                op,
                AstBinaryOp::BitAnd | AstBinaryOp::BitOr | AstBinaryOp::BitXor
            );
            let is_cmp = matches!(
                op,
                AstBinaryOp::Eq
                    | AstBinaryOp::Ne
                    | AstBinaryOp::Lt
                    | AstBinaryOp::Le
                    | AstBinaryOp::Gt
                    | AstBinaryOp::Ge
            );
            let peer_signed = |e: &AstExpr| matches!(e.ty, AstType::Int { signed: true, .. });
            let need_paren = prec < parent_prec;
            if need_paren {
                w.push_str("(");
            }
            let widen_64_lhs = !is_cmp
                && !l_is_ptr
                && !r_is_ptr
                && expr.ty.bit_width() == 64
                && matches!(op, AstBinaryOp::Mul | AstBinaryOp::Add | AstBinaryOp::Sub)
                && c_expr_actual_bits(lhs) < 64
                && c_expr_actual_bits(rhs) < 64
                && !matches!(lhs.kind, AstExprKind::IntLit(_))
                && !matches!(rhs.kind, AstExprKind::IntLit(_));
            if need_int_coerce && l_is_ptr {
                w.push_str("(uintptr_t)");
                emit_c_expr(w, lhs, PREC_UNARY, depth + 1);
            } else if widen_64_lhs {
                let is_u32 = |t: &AstType| {
                    matches!(
                        t,
                        AstType::Int {
                            signed: false,
                            bits: 32
                        }
                    )
                };
                let u32_mul = *op == AstBinaryOp::Mul && is_u32(&lhs.ty) && is_u32(&rhs.ty);
                if matches!(expr.ty, AstType::Int { signed: true, .. }) && !u32_mul {
                    w.push_str("(int64_t)");
                } else {
                    w.push_str("(uint64_t)");
                }
                emit_c_expr(w, lhs, PREC_UNARY, depth + 1);
            } else if is_cmp
                && let AstExprKind::IntLit(v) = lhs.kind
                && let Some(clit) = try_format_c_char_lit(v, rhs)
            {
                w.push_str(&clit);
            } else if matches!(op, AstBinaryOp::Eq | AstBinaryOp::Ne)
                && r_is_ptr
                && is_null_int(lhs)
            {
                w.push_str("NULL");
            } else {
                let emit_lhs = if widen_64_lhs {
                    lhs
                } else {
                    peel_subint_for_writer(w, *op, lhs, rhs, allow_subint)
                };
                let lhs_prec = if child_needs_clarifying_parens(*op, emit_lhs) {
                    PREC_UNARY
                } else {
                    prec
                };
                let widen_lit = expr.ty.bit_width() == 64
                    && matches!(
                        op,
                        AstBinaryOp::Mul
                            | AstBinaryOp::Add
                            | AstBinaryOp::Sub
                            | AstBinaryOp::Div
                            | AstBinaryOp::Rem
                            | AstBinaryOp::BitAnd
                            | AstBinaryOp::BitOr
                            | AstBinaryOp::BitXor
                    )
                    && rhs.ty.bit_width() < 64;
                let allow_unsuf = !matches!(op, AstBinaryOp::Shl | AstBinaryOp::Shr)
                    && !peer_signed(rhs)
                    && !widen_lit;
                if in_bitwise
                    && crate::print_c_cast::can_promo_bitwise_child(w, allow_subint, emit_lhs, rhs)
                {
                    w.allow_subint_promo = true;
                }
                emit_c_lit_or_expr(
                    w,
                    emit_lhs,
                    IntFmtCtx {
                        allow_unsuffixed: allow_unsuf,
                        in_bitwise,
                        in_eq_byte: false,
                    },
                    lhs_prec,
                    depth + 1,
                );
                w.allow_subint_promo = false;
            }
            w.allow_break(c_break_prio(*op));
            w.push_str(" ");
            w.push_str(sym);
            w.push_str(" ");
            if need_int_coerce && r_is_ptr {
                w.push_str("(uintptr_t)");
                emit_c_expr(w, rhs, PREC_UNARY, depth + 1);
            } else if let Some(k) = scaled_ptr_k {
                let _ok = write!(w.buf, "{k}");
                w.advance_cursor_to_end();
            } else if is_cmp
                && let AstExprKind::IntLit(v) = rhs.kind
                && let Some(clit) = try_format_c_char_lit(v, lhs)
            {
                w.push_str(&clit);
            } else if matches!(op, AstBinaryOp::Eq | AstBinaryOp::Ne)
                && l_is_ptr
                && is_null_int(rhs)
            {
                w.push_str("NULL");
            } else {
                let emit_rhs = if matches!(op, AstBinaryOp::Shl | AstBinaryOp::Shr) {
                    rhs
                } else {
                    peel_subint_for_writer(w, *op, rhs, lhs, allow_subint)
                };
                let rhs_prec = if child_needs_clarifying_parens(*op, emit_rhs) {
                    PREC_UNARY
                } else {
                    prec + 1
                };
                let widen_lit = expr.ty.bit_width() == 64
                    && matches!(
                        op,
                        AstBinaryOp::Mul
                            | AstBinaryOp::Add
                            | AstBinaryOp::Sub
                            | AstBinaryOp::Div
                            | AstBinaryOp::Rem
                            | AstBinaryOp::BitAnd
                            | AstBinaryOp::BitOr
                            | AstBinaryOp::BitXor
                    )
                    && lhs.ty.bit_width() < 64;
                let allow_unsuf = (!peer_signed(lhs) && !widen_lit)
                    || matches!(op, AstBinaryOp::Shl | AstBinaryOp::Shr);
                if in_bitwise
                    && crate::print_c_cast::can_promo_bitwise_child(w, allow_subint, emit_rhs, lhs)
                {
                    w.allow_subint_promo = true;
                }
                emit_c_lit_or_expr(
                    w,
                    emit_rhs,
                    IntFmtCtx {
                        allow_unsuffixed: allow_unsuf,
                        in_bitwise,
                        in_eq_byte: false,
                    },
                    rhs_prec,
                    depth + 1,
                );
                w.allow_subint_promo = false;
            }
            if need_paren {
                w.push_str(")");
            }
        }
        AstExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            let need_paren = parent_prec > PREC_TERNARY;
            if need_paren {
                w.push_str("(");
            }
            emit_c_expr(w, cond, PREC_TERNARY + 1, depth + 1);
            w.push_str(" ? ");
            emit_c_expr(w, then_expr, 0, depth + 1);
            w.push_str(" : ");
            emit_c_expr(w, else_expr, PREC_TERNARY, depth + 1);
            if need_paren {
                w.push_str(")");
            }
        }
        AstExprKind::Cast {
            target,
            expr: inner,
        } => {
            let need_paren = parent_prec > PREC_UNARY;
            if need_paren {
                w.push_str("(");
            }
            if let AstExprKind::Binary {
                op: bop @ (AstBinaryOp::Add | AstBinaryOp::Sub),
                lhs,
                rhs,
            } = &inner.kind
                && is_direct_byte_ptr_arith_mode(*bop, lhs, rhs, !w.unaligned)
            {
                let same_ptr = target == &lhs.ty && target.is_ptr();
                if same_ptr {
                    emit_c_expr(w, inner, parent_prec, depth + 1);
                } else {
                    w.push_str(&format!("({})", format_c_type(target)));
                    emit_c_expr(w, inner, PREC_UNARY, depth + 1);
                }
                if need_paren {
                    w.push_str(")");
                }
                return;
            }
            // Emit bare `NULL` only in readable mode and outside pointer-consuming unary/postfix/
            // additive operators (avoiding `*NULL`, `NULL[i]`, `NULL->f`, `NULL + 1`, `NULL()`).
            if !w.unaligned && parent_prec < PREC_ADD && target.is_ptr() && is_null_int(inner) {
                w.push_str("NULL");
                return;
            }
            // Route int <-> ptr casts through `uintptr_t` to avoid `-Wint-to-pointer-cast`.
            let inner_is_ptr = expr_yields_c_ptr(inner);
            if !w.unaligned
                && crate::print_c_fmt::try_emit_c_readable_ptr_offset(
                    w,
                    target,
                    inner,
                    parent_prec,
                    need_paren,
                    |w, b| emit_c_expr(w, b, PREC_UNARY, depth + 1),
                    |w, o, p| {
                        emit_c_lit_or_expr(
                            w,
                            o,
                            IntFmtCtx {
                                allow_unsuffixed: true,
                                in_bitwise: false,
                                in_eq_byte: false,
                            },
                            p,
                            depth + 1,
                        );
                    },
                )
            {
                return;
            }
            if !w.unaligned
                && (crate::print_c_fmt::is_redundant_c_ptr_cast(target, inner, inner_is_ptr)
                    || crate::print_c_cast::is_redundant_c_int_cast(target, inner))
            {
                emit_c_expr(w, inner, parent_prec, depth + 1);
                if need_paren {
                    w.push_str(")");
                }
                return;
            }
            let ptr_w = if !w.unaligned { w.ptr_bits } else { 64 };
            let need_uintptr = (target.is_ptr()
                && !inner_is_ptr
                && !is_null_int(inner)
                && inner.ty.bit_width() != 64
                && inner.ty.bit_width() != ptr_w)
                || (target.is_int_or_bool()
                    && inner_is_ptr
                    && target.bit_width() != 64
                    && target.bit_width() != ptr_w);
            if need_uintptr {
                w.push_str(&format!("({})(uintptr_t)", format_c_type(target)));
            } else {
                w.push_str(&format!("({})", format_c_type(target)));
            }
            if !w.unaligned
                && !target.is_ptr()
                && target.is_int_or_bool()
                && crate::print_c_cast::is_nonneg_i32_expr(inner, &w.safe_subint_vars, 0)
            {
                w.allow_subint_promo = true;
            }
            emit_c_expr(w, inner, PREC_UNARY, depth + 1);
            w.allow_subint_promo = false;
            if need_paren {
                w.push_str(")");
            }
        }
        AstExprKind::Index { base, index } => {
            if w.unaligned
                && !matches!(base.ty, AstType::Array { .. })
                && let Some(ut) = crate::print_c_fmt::unaligned_c_scalar(&expr.ty)
            {
                w.push_str("((");
                w.push_str(ut);
                w.push_str(" *)");
                emit_c_expr(w, base, PREC_UNARY, depth + 1);
                w.push_str(")[");
            } else {
                emit_c_expr(w, base, PREC_POSTFIX, depth + 1);
                w.push_str("[");
            }
            if expr_yields_c_ptr(index) {
                w.push_str("(uintptr_t)");
            }
            let emit_idx = if w.unaligned {
                index
            } else {
                crate::print_c_fmt::peel_redundant_c_index_cast(index)
            };
            if !w.unaligned
                && crate::print_c_cast::is_nonneg_i32_expr(emit_idx, &w.safe_subint_vars, 0)
            {
                w.allow_subint_promo = true;
            }
            emit_c_lit_or_expr(
                w,
                emit_idx,
                IntFmtCtx {
                    allow_unsuffixed: true,
                    in_bitwise: false,
                    in_eq_byte: false,
                },
                0,
                depth + 1,
            );
            w.allow_subint_promo = false;
            w.push_str("]");
        }
        AstExprKind::Member {
            base,
            field,
            is_arrow,
        } => {
            emit_c_expr(w, base, PREC_POSTFIX, depth + 1);
            w.push_str(if *is_arrow { "->" } else { "." });
            w.push_str(&sanitize_c_ident(field, "field"));
        }
        AstExprKind::Call { callee, args, .. } => {
            crate::print_c_cast::emit_c_call(w, callee, args, depth);
        }
        AstExprKind::Raw(text) => {
            w.push_str(text);
        }
    }
}
