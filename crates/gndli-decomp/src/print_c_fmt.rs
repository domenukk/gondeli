//! Integer/character literal formatting and compound-assignment helpers shared by
//! [`crate::print_c`].

use core::fmt::Write as _;
use std::collections::BTreeSet;

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstStmt, AstStmtKind, AstType};

/// Format a C11 function prototype signature without trailing semicolon or brace.
#[must_use]
pub fn format_c_signature(
    ret_ty: &AstType,
    name: &str,
    params: &[crate::ast::AstVar],
    variadic: bool,
) -> String {
    let mut out = String::new();
    out.push_str(&format_c_type(ret_ty));
    if !out.ends_with('*') {
        out.push(' ');
    }
    out.push_str(name);
    out.push('(');
    if params.is_empty() {
        if !variadic {
            out.push_str("void");
        }
    } else {
        for (idx, p) in params.iter().enumerate() {
            if idx > 0 {
                out.push_str(", ");
            }
            out.push_str(&format_c_decl(&p.ty, &p.name));
        }
        if variadic {
            out.push_str(", ...");
        }
    }
    out.push(')');
    out
}

/// Format a C11 parameter/local declarator `type name` (handling arrays and pointers cleanly).
#[must_use]
pub fn format_c_decl(ty: &AstType, name: &str) -> String {
    match ty {
        AstType::Array { elem, len } => format!("{}[{}]", format_c_decl(elem, name), len),
        AstType::Ptr { pointee, is_const } if matches!(pointee.as_ref(), AstType::Array { .. }) => {
            if let AstType::Array { elem, len } = pointee.as_ref() {
                let q = if *is_const { "const " } else { "" };
                format!("{q}{}", format_c_decl(elem, &format!("(*{name})[{len}]")))
            } else {
                unreachable!()
            }
        }
        other => {
            let t = format_c_type(other);
            if t.ends_with('*') {
                format!("{t}{name}")
            } else {
                format!("{t} {name}")
            }
        }
    }
}

/// Format a C11 abstract type name (used in casts, prototypes, and return types).
#[must_use]
pub fn format_c_type(ty: &AstType) -> String {
    match ty {
        AstType::Void => "void".to_string(),
        AstType::Bool => "bool".to_string(),
        AstType::Int { bits, signed } => c_int_type(*bits, *signed).to_string(),
        AstType::Unknown { bits } => c_int_type(*bits, false).to_string(),
        AstType::Float { bits } => {
            if *bits <= 32 {
                "float".to_string()
            } else {
                "double".to_string()
            }
        }
        AstType::Ptr { pointee, is_const } if matches!(pointee.as_ref(), AstType::Array { .. }) => {
            if let AstType::Array { elem, len } = pointee.as_ref() {
                let q = if *is_const { "const " } else { "" };
                format!("{q}{} (*)[{len}]", format_c_type(elem))
            } else {
                unreachable!()
            }
        }
        AstType::Ptr { pointee, is_const } => {
            let inner = format_c_type(pointee);
            let qualifier = if *is_const { "const " } else { "" };
            if inner.ends_with('*') {
                format!("{qualifier}{inner}*")
            } else {
                format!("{qualifier}{inner} *")
            }
        }
        AstType::Array { elem, .. } => format!("{} *", format_c_type(elem)),
        AstType::Named { kind, name, .. } => {
            if name == "const char *" || name == "char *" || name == "char" || name == "size_t" {
                name.clone()
            } else if kind.is_empty() {
                crate::ast::sanitize_c_ident(name, "gndli_type_t")
            } else {
                format!(
                    "{kind} {}",
                    crate::ast::sanitize_c_ident(name, "gndli_anon")
                )
            }
        }
    }
}

fn c_int_type(bits: u16, signed: bool) -> &'static str {
    match (bits, signed) {
        (0..=8, true) => "int8_t",
        (0..=8, false) => "uint8_t",
        (9..=16, true) => "int16_t",
        (9..=16, false) => "uint16_t",
        (17..=32, true) => "int32_t",
        (17..=32, false) => "uint32_t",
        (33..=64, true) => "int64_t",
        (33..=64, false) => "uint64_t",
        (_, true) => "__int128",
        (_, false) => "unsigned __int128",
    }
}

pub(crate) fn is_zero_init_scalar(ty: &AstType) -> bool {
    matches!(
        ty,
        AstType::Int { .. } | AstType::Unknown { .. } | AstType::Float { .. }
    ) || matches!(ty, AstType::Named { name, .. } if name == "size_t" || name == "char")
}

pub(crate) fn default_c_return_value(ty: &AstType) -> String {
    match ty {
        AstType::Void => String::new(),
        AstType::Bool => "false".to_string(),
        AstType::Int { .. } | AstType::Unknown { .. } => "0".to_string(),
        AstType::Float { bits } if *bits <= 32 => "0.0f".to_string(),
        AstType::Float { .. } => "0.0".to_string(),
        AstType::Ptr { .. } | AstType::Array { .. } => "NULL".to_string(),
        AstType::Named { name, .. } if name == "const char *" || name == "char *" => {
            "NULL".to_string()
        }
        AstType::Named { kind, name, .. }
            if kind == "enum" || name == "size_t" || name == "char" =>
        {
            "0".to_string()
        }
        AstType::Named { .. } => format!("({}){{0}}", format_c_type(ty)),
    }
}

pub(crate) fn body_always_returns(stmts: &[AstStmt]) -> bool {
    match stmts.last().map(|s| &s.kind) {
        Some(AstStmtKind::Return(_)) => true,
        Some(AstStmtKind::If {
            then_body,
            else_body: Some(eb),
            ..
        }) => body_always_returns(then_body) && body_always_returns(eb),
        Some(AstStmtKind::Block(inner)) => body_always_returns(inner),
        _ => false,
    }
}

pub(crate) fn prefixed_name(name: &str, prefix: Option<&str>) -> String {
    match prefix {
        Some(p) if !p.is_empty() && !name.starts_with(p) => format!("{p}{name}"),
        _ => name.to_string(),
    }
}

/// Unaligned, aliasing-safe scalar typedefs emitted in exported C11 translation units so
/// arbitrary-offset binary pointer loads/stores stay free of UBSan misaligned-address UB.
pub(crate) const UNALIGNED_TYPEDEFS_C: &str = "\
#if defined(__GNUC__) || defined(__clang__)
#define GNDLI_UNALIGNED __attribute__((aligned(1), may_alias))
#else
#define GNDLI_UNALIGNED
#endif
typedef uint16_t gndli_u16_u GNDLI_UNALIGNED;
typedef int16_t gndli_i16_u GNDLI_UNALIGNED;
typedef uint32_t gndli_u32_u GNDLI_UNALIGNED;
typedef int32_t gndli_i32_u GNDLI_UNALIGNED;
typedef uint64_t gndli_u64_u GNDLI_UNALIGNED;
typedef int64_t gndli_i64_u GNDLI_UNALIGNED;
#if defined(__SIZEOF_INT128__)
typedef unsigned __int128 gndli_u128_u GNDLI_UNALIGNED;
typedef __int128 gndli_i128_u GNDLI_UNALIGNED;
#endif
typedef float gndli_f32_u GNDLI_UNALIGNED;
typedef double gndli_f64_u GNDLI_UNALIGNED;
static inline uint16_t gndli_rd_u16(const void *p) { uint16_t v = *(const gndli_u16_u *)p; return v; }
static inline int16_t gndli_rd_i16(const void *p) { int16_t v = *(const gndli_i16_u *)p; return v; }
static inline uint32_t gndli_rd_u32(const void *p) { uint32_t v = *(const gndli_u32_u *)p; return v; }
static inline int32_t gndli_rd_i32(const void *p) { int32_t v = *(const gndli_i32_u *)p; return v; }
static inline uint64_t gndli_rd_u64(const void *p) { uint64_t v = *(const gndli_u64_u *)p; return v; }
static inline int64_t gndli_rd_i64(const void *p) { int64_t v = *(const gndli_i64_u *)p; return v; }
#if defined(__SIZEOF_INT128__)
static inline unsigned __int128 gndli_rd_u128(const void *p) { unsigned __int128 v = *(const gndli_u128_u *)p; return v; }
static inline __int128 gndli_rd_i128(const void *p) { __int128 v = *(const gndli_i128_u *)p; return v; }
#endif
static inline float gndli_rd_f32(const void *p) { float v = *(const gndli_f32_u *)p; return v; }
static inline double gndli_rd_f64(const void *p) { double v = *(const gndli_f64_u *)p; return v; }
";

/// Return the unaligned typedef name for a multi-byte scalar [`AstType`], if any.
pub(crate) fn unaligned_c_scalar(ty: &AstType) -> Option<&'static str> {
    match ty {
        AstType::Int {
            bits: 9..=16,
            signed: false,
        }
        | AstType::Unknown { bits: 9..=16 } => Some("gndli_u16_u"),
        AstType::Int {
            bits: 9..=16,
            signed: true,
        } => Some("gndli_i16_u"),
        AstType::Int {
            bits: 17..=32,
            signed: false,
        }
        | AstType::Unknown { bits: 17..=32 } => Some("gndli_u32_u"),
        AstType::Int {
            bits: 17..=32,
            signed: true,
        } => Some("gndli_i32_u"),
        AstType::Int {
            bits: 33..=64,
            signed: false,
        }
        | AstType::Unknown { bits: 33..=64 } => Some("gndli_u64_u"),
        AstType::Int {
            bits: 33..=64,
            signed: true,
        } => Some("gndli_i64_u"),
        AstType::Int {
            bits: 65..=128,
            signed: false,
        }
        | AstType::Unknown { bits: 65..=128 } => Some("gndli_u128_u"),
        AstType::Int {
            bits: 65..=128,
            signed: true,
        } => Some("gndli_i128_u"),
        AstType::Float { bits: 0..=32 } => Some("gndli_f32_u"),
        AstType::Float { .. } => Some("gndli_f64_u"),
        _ => None,
    }
}

/// Formatting context for an ISO C11 integer literal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct IntFmtCtx {
    /// Suppress redundant `U`/`ULL` suffixes when value fits in signed `int` (`<= INT32_MAX`).
    pub allow_unsuffixed: bool,
    /// Prefer hexadecimal spelling for small masks (`>= 0x10`) in bitwise operations.
    pub in_bitwise: bool,
    /// Prefer hexadecimal spelling for non-printable high bytes (`>= 0x80`) in `==`/`!=` checks.
    pub in_eq_byte: bool,
}

/// Format an integer literal using compact hex heuristics and minimal ISO C11 suffixes while
/// preserving exact C11 width/signedness semantics.
pub(crate) fn format_c_int_ctx(val: u128, ty: &AstType, ctx: IntFmtCtx) -> String {
    let (bits, signed) = match ty {
        AstType::Int { bits, signed } => (*bits, *signed),
        AstType::Unknown { bits } => (*bits, false),
        AstType::Ptr { .. } => {
            if val == 0 {
                return "NULL".to_string();
            }
            return format!("0x{:x}ULL", val as u64);
        }
        _ => (64, false),
    };

    if bits > 64 {
        let lo = val as u64;
        let hi = (val >> 64) as u64;
        if hi == 0 {
            return format!("{lo}ULL");
        }
        return format!("(((unsigned __int128){hi}ULL << 64) | {lo}ULL)");
    }

    let mask = if bits == 64 {
        u64::MAX
    } else if bits == 0 {
        0
    } else {
        (1u64 << bits) - 1
    };
    let raw = (val as u64) & mask;

    if signed {
        match bits {
            0..=8 => format!("{}", raw as i8),
            9..=16 => format!("{}", raw as i16),
            17..=32 => {
                let s = sign_extend_u64(raw, bits) as i32;
                if s == i32::MIN {
                    "(-2147483647 - 1)".to_string()
                } else if s >= 0 && is_ascii_fourcc(raw) {
                    format!("0x{raw:x}")
                } else {
                    format!("{s}")
                }
            }
            _ => {
                let s = sign_extend_u64(raw, bits);
                if s == i64::MIN {
                    "(-9223372036854775807LL - 1)".to_string()
                } else if (i64::from(i32::MIN)..=i64::from(i32::MAX)).contains(&s) {
                    format!("{s}")
                } else {
                    format!("{s}LL")
                }
            }
        }
    } else {
        let use_hex = prefer_hex(raw, ctx.in_bitwise)
            || (ctx.in_eq_byte
                && (raw >= 0x80 || (raw >= 0x10 && (raw & 0xf0) == ((raw & 0x0f) << 4))));
        let fits_int = raw <= i64::from(i32::MAX) as u64;
        let suffix = if ctx.allow_unsuffixed && fits_int {
            ""
        } else if bits <= 32 {
            "U"
        } else {
            "ULL"
        };
        if use_hex {
            format!("0x{raw:x}{suffix}")
        } else {
            format!("{raw}{suffix}")
        }
    }
}

/// Return `true` if `raw` reads more naturally in hexadecimal (bitwise masks, magic numbers,
/// powers of two, 4-byte ASCII FourCCs, and large aligned constants).
pub(crate) fn prefer_hex(raw: u64, in_bitwise: bool) -> bool {
    if in_bitwise && raw >= 0x10 {
        return true;
    }
    if raw >= 0x10000 {
        return true;
    }
    if raw >= 0x1000 {
        return raw.is_power_of_two()
            || raw.wrapping_add(1).is_power_of_two()
            || raw.count_ones() <= 2
            || (raw & 0xff) == 0
            || is_ascii_fourcc(raw);
    }
    false
}

pub(crate) fn is_ascii_fourcc(raw: u64) -> bool {
    if raw == 0 || raw > u64::from(u32::MAX) {
        return false;
    }
    let bytes = (raw as u32).to_be_bytes();
    bytes.iter().all(|&b| (0x20..=0x7e).contains(&b))
}

fn sign_extend_u64(raw: u64, bits: u16) -> i64 {
    if bits == 0 || bits >= 64 {
        raw as i64
    } else {
        let shift = 64 - u32::from(bits);
        ((raw << shift) as i64) >> shift
    }
}

/// Return `true` if `expr` has an 8-bit character/byte underlying type (including `uint8_t`
/// widened by an explicit cast or `& 0xff`).
pub(crate) fn is_byte_char_expr(expr: &AstExpr) -> bool {
    match &expr.kind {
        AstExprKind::IntLit(_) | AstExprKind::BoolLit(_) | AstExprKind::StrLit(_) => false,
        AstExprKind::Cast { expr: inner, .. } => is_byte_char_expr(inner),
        AstExprKind::Binary {
            op: AstBinaryOp::BitAnd,
            rhs,
            ..
        } => matches!(rhs.kind, AstExprKind::IntLit(0xff)),
        _ => matches!(expr.ty, AstType::Int { bits: 8, .. }),
    }
}

/// Return a C11 character literal (e.g. `'*'`, `'\n'`, `'\0'`) if `val` is a printable ASCII
/// codepoint or common escape compared against a byte/char expression `peer`.
pub(crate) fn try_format_c_char_lit(val: u128, peer: &AstExpr) -> Option<String> {
    if !is_byte_char_expr(peer) {
        return None;
    }
    let b = u8::try_from(val).ok()?; // HYGIENE: non-byte literal stays numeric
    let is_mem_char = is_char_deref(peer);
    let lit = match b {
        0 if is_mem_char => r"'\0'".to_string(),
        b'\n' => r"'\n'".to_string(),
        b'\r' => r"'\r'".to_string(),
        b'\t' => r"'\t'".to_string(),
        b'\\' => r"'\\'".to_string(),
        b'\'' => r"'\''".to_string(),
        0x20..=0x7e => {
            let mut s = String::with_capacity(3);
            let _ok = write!(s, "'{}'", b as char);
            s
        }
        _ => return None,
    };
    Some(lit)
}

fn is_char_deref(expr: &AstExpr) -> bool {
    match &expr.kind {
        AstExprKind::Cast { expr: inner, .. } => is_char_deref(inner),
        AstExprKind::Index { .. } => true,
        AstExprKind::Unary {
            op: crate::ast::AstUnaryOp::Deref,
            ..
        } => true,
        AstExprKind::Member { .. } => true,
        _ => false,
    }
}

/// Recognized compound-assignment or increment/decrement rendering of `lhs = rhs`.
pub(crate) enum CompoundForm<'a> {
    PreInc,
    PreDec,
    AssignOp(&'static str, &'a AstExpr),
}

/// Match `lhs = lhs <op> rhs` (or `lhs = rhs <comm_op> lhs`) for integer/byte-pointer lvalues
/// into `++lhs`, `--lhs`, or `lhs op= rhs`.
pub(crate) fn match_compound_assign<'a>(
    lhs: &AstExpr,
    rhs: &'a AstExpr,
    rhs_is_ptr: bool,
) -> Option<CompoundForm<'a>> {
    if rhs_is_ptr || !lhs.is_pure() {
        return None;
    }
    let lhs_bits = match &lhs.ty {
        AstType::Int { bits, .. } if *bits >= 8 => *bits,
        AstType::Unknown { bits } if *bits >= 8 => *bits,
        t if t.is_ptr() && is_byte_ptr_or_array(t) => 64,
        _ => return None,
    };
    if !matches!(lhs.kind, AstExprKind::Var(_)) {
        return None;
    }
    let rhs_unwrapped = match &rhs.kind {
        AstExprKind::Cast { target, expr }
            if target == &lhs.ty && target.is_ptr() && is_byte_ptr_or_array(target) =>
        {
            expr.as_ref()
        }
        _ => rhs,
    };
    let AstExprKind::Binary {
        op,
        lhs: rl,
        rhs: rr,
    } = &rhs_unwrapped.kind
    else {
        return None;
    };
    let is_comm = matches!(
        op,
        AstBinaryOp::Add
            | AstBinaryOp::Mul
            | AstBinaryOp::BitAnd
            | AstBinaryOp::BitOr
            | AstBinaryOp::BitXor
    );
    let operand = if crate::ast_struct_opt::expr_struct_eq(rl, lhs, 0) {
        rr.as_ref()
    } else if is_comm && crate::ast_struct_opt::expr_struct_eq(rr, lhs, 0) {
        rl.as_ref()
    } else {
        return None;
    };
    if matches!(op, AstBinaryOp::Shl | AstBinaryOp::Shr) {
        if let AstExprKind::IntLit(k) = operand.kind {
            if k >= u128::from(lhs_bits) {
                return None;
            }
        } else {
            return None;
        }
    }
    let sym = match op {
        AstBinaryOp::Add => {
            if matches!(operand.kind, AstExprKind::IntLit(1)) {
                return Some(CompoundForm::PreInc);
            }
            "+="
        }
        AstBinaryOp::Sub => {
            if matches!(operand.kind, AstExprKind::IntLit(1)) {
                return Some(CompoundForm::PreDec);
            }
            "-="
        }
        AstBinaryOp::Mul => "*=",
        AstBinaryOp::BitAnd => "&=",
        AstBinaryOp::BitOr => "|=",
        AstBinaryOp::BitXor => "^=",
        AstBinaryOp::Shl => "<<=",
        AstBinaryOp::Shr => ">>=",
        _ => return None,
    };
    Some(CompoundForm::AssignOp(sym, operand))
}

/// Return `(elem_bytes, scaled_count)` if `lhs +/- rhs` is exact constant-stride C11 pointer
/// arithmetic on a scalar integer pointer (`uint8_t *`, `uint16_t *`, `uint32_t *`, `uint64_t *`,
/// signed variants, `char *`, or byte array), letting us omit `(uintptr_t)` completely.
pub(crate) fn scaled_int_ptr_offset(
    op: AstBinaryOp,
    lhs_ty: &AstType,
    rhs: &AstExpr,
) -> Option<u64> {
    if !matches!(op, AstBinaryOp::Add | AstBinaryOp::Sub) {
        return None;
    }
    let elem_bytes: u64 = match lhs_ty {
        AstType::Array { elem, .. } if matches!(elem.as_ref(), AstType::Int { bits: 8, .. }) => 1,
        AstType::Ptr { pointee, .. } => match pointee.as_ref() {
            AstType::Int { bits, .. } if matches!(bits, 8 | 16 | 32 | 64) => u64::from(*bits / 8),
            _ => return None,
        },
        AstType::Named { name, .. } if name == "const char *" || name == "char *" => 1,
        _ => return None,
    };
    let AstExprKind::IntLit(v) = rhs.kind else {
        return None;
    };
    if v <= 0x10_0000 && v.is_multiple_of(u128::from(elem_bytes)) {
        Some((v / u128::from(elem_bytes)) as u64)
    } else {
        None
    }
}

/// Return `true` if `ty` is a pointer or array whose element is 1 byte wide (`uint8_t`, `int8_t`,
/// `char`), meaning C11 pointer addition/subtraction has exact 1-byte stride.
pub(crate) fn is_byte_ptr_or_array(ty: &AstType) -> bool {
    match ty {
        AstType::Array { elem, .. } | AstType::Ptr { pointee: elem, .. } => {
            matches!(elem.as_ref(), AstType::Int { bits: 8, .. })
                || matches!(elem.as_ref(), AstType::Named { name, .. } if name == "char")
        }
        AstType::Named { name, .. } => name == "const char *" || name == "char *",
        _ => false,
    }
}

/// Escape a UTF-8 string into a valid ISO C11 double-quoted string literal, preventing
/// `\xNN` escape swallowing of subsequent hex digits.
#[must_use]
pub fn escape_c_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    let bytes = s.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        match b {
            b'\\' => out.push_str("\\\\"),
            b'"' => out.push_str("\\\""),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            0x07 => out.push_str("\\a"),
            0x08 => out.push_str("\\b"),
            0x0b => out.push_str("\\v"),
            0x0c => out.push_str("\\f"),
            0x20..=0x7e => out.push(b as char),
            other => {
                let _ok = write!(out, "\\x{other:02x}");
                if let Some(&next) = bytes.get(idx + 1)
                    && next.is_ascii_hexdigit()
                {
                    out.push_str("\" \"");
                }
            }
        }
    }
    out.push('"');
    out
}

pub(crate) fn collect_referenced_vars(stmts: &[AstStmt]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut stack: Vec<&AstStmt> = stmts.iter().collect();
    while let Some(s) = stack.pop() {
        match &s.kind {
            AstStmtKind::Expr(e) | AstStmtKind::Return(Some(e)) => collect_expr_vars(e, &mut out),
            AstStmtKind::Assign { lhs, rhs } => {
                collect_expr_vars(lhs, &mut out);
                collect_expr_vars(rhs, &mut out);
            }
            AstStmtKind::VarDecl { init: Some(e), .. } => collect_expr_vars(e, &mut out),
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_expr_vars(cond, &mut out);
                stack.extend(then_body.iter());
                if let Some(eb) = else_body {
                    stack.extend(eb.iter());
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                collect_expr_vars(cond, &mut out);
                stack.extend(body.iter());
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    stack.push(i);
                }
                if let Some(c) = cond {
                    collect_expr_vars(c, &mut out);
                }
                if let Some(st) = step {
                    stack.push(st);
                }
                stack.extend(body.iter());
            }
            AstStmtKind::Switch {
                selector,
                arms,
                default,
            } => {
                collect_expr_vars(selector, &mut out);
                for arm in arms {
                    stack.extend(arm.body.iter());
                }
                if let Some(d) = default {
                    stack.extend(d.iter());
                }
            }
            AstStmtKind::Block(inner) => stack.extend(inner.iter()),
            _ => {}
        }
    }
    out
}

fn collect_expr_vars(expr: &AstExpr, out: &mut BTreeSet<String>) {
    let mut stack = vec![expr];
    while let Some(e) = stack.pop() {
        match &e.kind {
            AstExprKind::Var(n) => {
                out.insert(n.clone());
            }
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
}

pub(crate) fn c_expr_actual_bits(expr: &AstExpr) -> u16 {
    match &expr.kind {
        AstExprKind::Cast { target, .. } => c_promoted_bits(target),
        AstExprKind::Binary { op, lhs, rhs } if !op.is_boolean() => {
            if matches!(op, AstBinaryOp::Shl | AstBinaryOp::Shr) {
                c_expr_actual_bits(lhs)
            } else {
                c_expr_actual_bits(lhs).max(c_expr_actual_bits(rhs))
            }
        }
        AstExprKind::IntLit(v) => {
            if expr.ty.bit_width() > 64 && (*v >> 64) == 0 {
                64
            } else {
                c_promoted_bits(&expr.ty)
            }
        }
        _ => c_promoted_bits(&expr.ty),
    }
}

fn c_promoted_bits(ty: &AstType) -> u16 {
    match ty.bit_width() {
        0..=32 => 32,
        33..=64 => 64,
        _ => 128,
    }
}

pub(crate) fn child_needs_clarifying_parens(parent: AstBinaryOp, child: &AstExpr) -> bool {
    let AstExprKind::Binary { op: cop, .. } = child.kind else {
        return false;
    };
    let is_bit = |o: AstBinaryOp| {
        matches!(
            o,
            AstBinaryOp::BitAnd | AstBinaryOp::BitXor | AstBinaryOp::BitOr
        )
    };
    let is_add = |o: AstBinaryOp| matches!(o, AstBinaryOp::Add | AstBinaryOp::Sub);
    let is_shift = |o: AstBinaryOp| matches!(o, AstBinaryOp::Shl | AstBinaryOp::Shr);
    let is_cmp = |o: AstBinaryOp| {
        matches!(
            o,
            AstBinaryOp::Eq
                | AstBinaryOp::Ne
                | AstBinaryOp::Lt
                | AstBinaryOp::Le
                | AstBinaryOp::Gt
                | AstBinaryOp::Ge
        )
    };
    (is_shift(parent) && is_add(cop))
        || (is_bit(parent) && (is_add(cop) || is_cmp(cop) || (is_bit(cop) && cop != parent)))
        || (is_cmp(parent) && is_bit(cop))
        || (parent == AstBinaryOp::LogOr && cop == AstBinaryOp::LogAnd)
}

/// Return a bitmask of 0-based variadic format-argument positions (starting after `fmt`) whose
/// `printf`-family conversion specifier is hexadecimal or pointer (`%x`, `%X`, `%p`).
pub(crate) fn printf_hex_arg_mask(fmt: &str) -> u64 {
    let mut mask = 0u64;
    let mut arg_idx = 0usize;
    let bs = fmt.as_bytes();
    let mut i = 0usize;
    while i < bs.len() {
        if bs[i] != b'%' {
            i += 1;
            continue;
        }
        i += 1;
        if i < bs.len() && bs[i] == b'%' {
            i += 1;
            continue;
        }
        // Skip flags, width, precision, length modifiers (counting `*` dynamic args).
        while i < bs.len() && matches!(bs[i], b'-' | b'+' | b' ' | b'#' | b'0') {
            i += 1;
        }
        if i < bs.len() && bs[i] == b'*' {
            arg_idx += 1;
            i += 1;
        } else {
            while i < bs.len() && bs[i].is_ascii_digit() {
                i += 1;
            }
        }
        if i < bs.len() && bs[i] == b'.' {
            i += 1;
            if i < bs.len() && bs[i] == b'*' {
                arg_idx += 1;
                i += 1;
            } else {
                while i < bs.len() && bs[i].is_ascii_digit() {
                    i += 1;
                }
            }
        }
        while i < bs.len() && matches!(bs[i], b'h' | b'l' | b'j' | b'z' | b't' | b'L') {
            i += 1;
        }
        if i < bs.len() {
            if matches!(bs[i], b'x' | b'X' | b'p') && arg_idx < 64 {
                mask |= 1u64 << arg_idx;
            }
            arg_idx += 1;
            i += 1;
        }
    }
    mask
}

/// Match a byte-pointer dereference address expression of the form `ptr + off`, `off + ptr`,
/// `(ptr - k) + off`, or `(ptr + k) + off` (peeling integer/pointer casts), returning
/// `(ptr, index_expr, signed_delta)` for clean `ptr[index]` / `ptr[index - k]` / `ptr[index + k]`
/// rendering in readable C11 display mode.
pub(crate) fn match_byte_ptr_deref_index(addr: &AstExpr) -> Option<(&AstExpr, &AstExpr, i64)> {
    fn peel(mut e: &AstExpr) -> &AstExpr {
        while let AstExprKind::Cast { expr: inner, .. } = &e.kind {
            e = inner;
        }
        e
    }
    fn is_byte_base(e: &AstExpr) -> bool {
        matches!(e.kind, AstExprKind::Var(_) | AstExprKind::Global { .. })
            && is_byte_ptr_or_array(&e.ty)
    }
    fn match_shifted(e: &AstExpr) -> Option<(&AstExpr, i64)> {
        let AstExprKind::Binary {
            op: op @ (AstBinaryOp::Sub | AstBinaryOp::Add),
            lhs: sl,
            rhs: sr,
        } = &e.kind
        else {
            return None;
        };
        if is_byte_base(peel(sl))
            && let AstExprKind::IntLit(k) = peel(sr).kind
            && k <= 64
        {
            let dk = k as i64;
            return Some((peel(sl), if *op == AstBinaryOp::Sub { -dk } else { dk }));
        }
        None
    }
    let inner = peel(addr);
    let AstExprKind::Binary {
        op: AstBinaryOp::Add,
        lhs,
        rhs,
    } = &inner.kind
    else {
        return None;
    };
    let lp = peel(lhs);
    let rp = peel(rhs);
    if is_byte_base(lp) && !is_byte_base(rp) {
        return Some((lp, rp, 0));
    }
    if is_byte_base(rp) && !is_byte_base(lp) {
        return Some((rp, lp, 0));
    }
    if let Some((b, d)) = match_shifted(lp)
        && !is_byte_base(rp)
    {
        return Some((b, rp, d));
    }
    if let Some((b, d)) = match_shifted(rp)
        && !is_byte_base(lp)
    {
        return Some((b, lp, d));
    }
    None
}

pub(crate) const PREC_TERNARY: u8 = 2;
pub(crate) const PREC_LOG_OR: u8 = 3;
pub(crate) const PREC_LOG_AND: u8 = 4;
pub(crate) const PREC_BIT_OR: u8 = 5;
pub(crate) const PREC_BIT_XOR: u8 = 6;
pub(crate) const PREC_BIT_AND: u8 = 7;
pub(crate) const PREC_EQ: u8 = 8;
pub(crate) const PREC_REL: u8 = 9;
pub(crate) const PREC_SHIFT: u8 = 10;
pub(crate) const PREC_ADD: u8 = 11;
pub(crate) const PREC_MUL: u8 = 12;
pub(crate) const PREC_UNARY: u8 = 13;
pub(crate) const PREC_POSTFIX: u8 = 14;

pub(crate) fn c_bin_prec(op: AstBinaryOp) -> (u8, &'static str) {
    match op {
        AstBinaryOp::LogOr => (PREC_LOG_OR, "||"),
        AstBinaryOp::LogAnd => (PREC_LOG_AND, "&&"),
        AstBinaryOp::BitOr => (PREC_BIT_OR, "|"),
        AstBinaryOp::BitXor => (PREC_BIT_XOR, "^"),
        AstBinaryOp::BitAnd => (PREC_BIT_AND, "&"),
        AstBinaryOp::Eq => (PREC_EQ, "=="),
        AstBinaryOp::Ne => (PREC_EQ, "!="),
        AstBinaryOp::Lt => (PREC_REL, "<"),
        AstBinaryOp::Le => (PREC_REL, "<="),
        AstBinaryOp::Gt => (PREC_REL, ">"),
        AstBinaryOp::Ge => (PREC_REL, ">="),
        AstBinaryOp::Shl => (PREC_SHIFT, "<<"),
        AstBinaryOp::Shr => (PREC_SHIFT, ">>"),
        AstBinaryOp::Add => (PREC_ADD, "+"),
        AstBinaryOp::Sub => (PREC_ADD, "-"),
        AstBinaryOp::Mul => (PREC_MUL, "*"),
        AstBinaryOp::Div => (PREC_MUL, "/"),
        AstBinaryOp::Rem => (PREC_MUL, "%"),
    }
}

pub(crate) fn format_c_case_literal(val: u128, sel_ty: &AstType) -> String {
    if sel_ty.is_int_or_bool() {
        format_c_int_ctx(
            val,
            sel_ty,
            IntFmtCtx {
                allow_unsuffixed: true,
                in_bitwise: false,
                in_eq_byte: false,
            },
        )
    } else {
        format!("{}ULL", val as u64)
    }
}

/// Format an integer literal with exact ISO C11 suffixes (`U`/`LL`/`ULL`) and safe
/// `INT64_MIN` / `INT32_MIN` spelling.
#[must_use]
pub fn format_c_int_literal(val: u128, ty: &AstType) -> String {
    format_c_int_ctx(val, ty, IntFmtCtx::default())
}

pub(crate) fn c_break_prio(op: AstBinaryOp) -> u8 {
    match op {
        AstBinaryOp::LogAnd | AstBinaryOp::LogOr => 0,
        AstBinaryOp::BitOr | AstBinaryOp::BitXor => 2,
        AstBinaryOp::Add => 3,
        _ => 4,
    }
}

pub(crate) use crate::print_c_cast::{
    body_always_returns_readable, emit_c_coerced_helper, is_redundant_c_ptr_cast,
    peel_redundant_c_index_cast, peel_widening_int_cast, try_emit_c_readable_ptr_offset,
};
