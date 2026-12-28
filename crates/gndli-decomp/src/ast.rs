//! Typed pre-emission AST (`AstFunc`, `AstStmt`, `AstExpr`), polish passes,
//! and decompilation quality metrics (including the semantic-collapse detector).

use std::collections::BTreeSet;

use gndli_core::{Address, AddressSpaceId, Perms, ProgramView, TypeId};
use serde::{Deserialize, Serialize};

/// Maximum recursive traversal depth during AST polish passes.
pub(crate) const MAX_AST_DEPTH: usize = 512;

/// Maximum byte length inspected when substituting RO string literals.
const MAX_STRING_LITERAL_LEN: usize = 4_096;

/// C11 reserved keywords avoided when generating deterministic identifiers.
const C11_KEYWORDS: &[&str] = &[
    "auto",
    "break",
    "case",
    "char",
    "const",
    "continue",
    "default",
    "do",
    "double",
    "else",
    "enum",
    "extern",
    "float",
    "for",
    "goto",
    "if",
    "inline",
    "int",
    "long",
    "register",
    "restrict",
    "return",
    "short",
    "signed",
    "sizeof",
    "static",
    "struct",
    "switch",
    "typedef",
    "union",
    "unsigned",
    "void",
    "volatile",
    "while",
    "_Alignas",
    "_Alignof",
    "_Atomic",
    "_Bool",
    "_Complex",
    "_Generic",
    "_Imaginary",
    "_Noreturn",
    "_Static_assert",
    "_Thread_local",
    "bool",
    "true",
    "false",
    "NULL",
];

/// Typed pre-emission representation of a C-like type.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AstType {
    /// `void`.
    Void,
    /// `bool`.
    Bool,
    /// Fixed-width integer (`1..=128` bits).
    Int {
        /// Bit width.
        bits: u16,
        /// `true` for signed, `false` for unsigned.
        signed: bool,
    },
    /// IEEE-754 floating-point scalar (`32` or `64` bits).
    Float {
        /// Bit width.
        bits: u16,
    },
    /// Pointer to `pointee`.
    Ptr {
        /// Pointee type.
        pointee: Box<AstType>,
        /// Whether the pointee is `const`-qualified.
        is_const: bool,
    },
    /// Fixed-length array.
    Array {
        /// Element type.
        elem: Box<AstType>,
        /// Element count.
        len: u64,
    },
    /// Named struct/union/enum/typedef reference.
    Named {
        /// Type specifier prefix (`"struct"`, `"union"`, `"enum"`, or `""` for typedef).
        kind: String,
        /// Sanitized identifier.
        name: String,
        /// Optional backing `ProgramDb` [`TypeId`].
        type_id: Option<TypeId>,
    },
    /// Untyped scalar of known byte/bit width (`uintN_t` fallback).
    Unknown {
        /// Bit width.
        bits: u16,
    },
}

impl AstType {
    /// Construct a `void` type.
    #[must_use]
    pub const fn void() -> Self {
        Self::Void
    }

    /// Construct a `bool` type.
    #[must_use]
    pub const fn bool_ty() -> Self {
        Self::Bool
    }

    /// Construct a signed integer type of `bits`.
    #[must_use]
    pub const fn sint(bits: u16) -> Self {
        Self::Int { bits, signed: true }
    }

    /// Construct an unsigned integer type of `bits`.
    #[must_use]
    pub const fn uint(bits: u16) -> Self {
        Self::Int {
            bits,
            signed: false,
        }
    }

    /// Construct a non-const pointer to `pointee`.
    #[must_use]
    pub fn ptr(pointee: Self) -> Self {
        Self::Ptr {
            pointee: Box::new(pointee),
            is_const: false,
        }
    }

    /// Construct a `const` pointer to `pointee`.
    #[must_use]
    pub fn const_ptr(pointee: Self) -> Self {
        Self::Ptr {
            pointee: Box::new(pointee),
            is_const: true,
        }
    }

    /// Construct `const char *`.
    #[must_use]
    pub fn c_str() -> Self {
        Self::Named {
            kind: String::new(),
            name: "const char *".to_string(),
            type_id: None,
        }
    }

    /// Construct mutable `char *` (for libc string buffer parameters like `snprintf`).
    #[must_use]
    pub fn c_mut_str() -> Self {
        Self::Named {
            kind: String::new(),
            name: "char *".to_string(),
            type_id: None,
        }
    }

    /// Return `true` if this type is `void *` or `const void *`.
    #[must_use]
    pub fn is_void_ptr(&self) -> bool {
        matches!(self, Self::Ptr { pointee, .. } if matches!(pointee.as_ref(), Self::Void))
    }

    /// Return `true` if this type is a pointer type.
    #[must_use]
    pub fn is_ptr(&self) -> bool {
        matches!(self, Self::Ptr { .. })
            || matches!(self, Self::Named { name, .. } if name == "const char *" || name == "char *")
    }

    /// Return `true` if this type is an integer or boolean type.
    #[must_use]
    pub const fn is_int_or_bool(&self) -> bool {
        matches!(self, Self::Int { .. } | Self::Bool | Self::Unknown { .. })
    }

    /// Return `true` if this type is a floating-point scalar.
    #[must_use]
    pub const fn is_float(&self) -> bool {
        matches!(self, Self::Float { .. })
    }

    /// Return the bit width of a scalar type (or `64` for pointers if unknown).
    #[must_use]
    pub const fn bit_width(&self) -> u16 {
        match self {
            Self::Void => 0,
            Self::Bool => 1,
            Self::Int { bits, .. } | Self::Float { bits } | Self::Unknown { bits } => *bits,
            Self::Ptr { .. } | Self::Array { .. } | Self::Named { .. } => 64,
        }
    }
}

/// Unary operator in [`AstExprKind::Unary`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AstUnaryOp {
    /// Arithmetic negation (`-x`).
    Neg,
    /// Bitwise NOT (`~x`).
    BitNot,
    /// Logical NOT (`!x`).
    LogNot,
    /// Address-of (`&x`).
    AddrOf,
    /// Dereference (`*x`).
    Deref,
}

/// Binary operator in [`AstExprKind::Binary`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AstBinaryOp {
    /// Addition (`+`).
    Add,
    /// Subtraction (`-`).
    Sub,
    /// Multiplication (`*`).
    Mul,
    /// Division (`/`).
    Div,
    /// Remainder (`%`).
    Rem,
    /// Shift left (`<<`).
    Shl,
    /// Shift right (`>>`).
    Shr,
    /// Bitwise AND (`&`).
    BitAnd,
    /// Bitwise XOR (`^`).
    BitXor,
    /// Bitwise OR (`|`).
    BitOr,
    /// Equality (`==`).
    Eq,
    /// Inequality (`!=`).
    Ne,
    /// Less than (`<`).
    Lt,
    /// Less than or equal (`<=`).
    Le,
    /// Greater than (`>`).
    Gt,
    /// Greater than or equal (`>=`).
    Ge,
    /// Logical AND (`&&`).
    LogAnd,
    /// Logical OR (`||`).
    LogOr,
}

impl AstBinaryOp {
    /// Return the inverted comparison operator if `self` is a comparison, else `None`.
    #[must_use]
    pub const fn negated_cmp(self) -> Option<Self> {
        match self {
            Self::Eq => Some(Self::Ne),
            Self::Ne => Some(Self::Eq),
            Self::Lt => Some(Self::Ge),
            Self::Le => Some(Self::Gt),
            Self::Gt => Some(Self::Le),
            Self::Ge => Some(Self::Lt),
            _ => None,
        }
    }

    /// Return `true` if `self` yields a boolean result.
    #[must_use]
    pub const fn is_boolean(self) -> bool {
        matches!(
            self,
            Self::Eq
                | Self::Ne
                | Self::Lt
                | Self::Le
                | Self::Gt
                | Self::Ge
                | Self::LogAnd
                | Self::LogOr
        )
    }
}

/// Expression payload of [`AstExpr`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AstExprKind {
    /// Integer literal (bit pattern stored in `u128`; signedness comes from `AstExpr::ty`).
    IntLit(u128),
    /// Boolean literal (`true` / `false`).
    BoolLit(bool),
    /// IEEE-754 floating-point literal stored as raw bits (deterministic equality/hashing).
    FloatLit {
        /// Bit width (`32` or `64`).
        bits: u16,
        /// Raw IEEE-754 bit pattern.
        raw_bits: u64,
    },
    /// NUL-terminated string literal (stored without trailing NUL).
    StrLit(String),
    /// Local variable or parameter identifier.
    Var(String),
    /// Global symbol reference.
    Global {
        /// Sanitized symbol name.
        name: String,
        /// Address of the global in `ProgramView`.
        addr: Address,
    },
    /// Unary operation.
    Unary {
        /// Operator.
        op: AstUnaryOp,
        /// Operand expression.
        arg: Box<AstExpr>,
    },
    /// Binary operation.
    Binary {
        /// Operator.
        op: AstBinaryOp,
        /// Left-hand side.
        lhs: Box<AstExpr>,
        /// Right-hand side.
        rhs: Box<AstExpr>,
    },
    /// Ternary conditional (`cond ? then_expr : else_expr`).
    Ternary {
        /// Condition.
        cond: Box<AstExpr>,
        /// Value when true.
        then_expr: Box<AstExpr>,
        /// Value when false.
        else_expr: Box<AstExpr>,
    },
    /// Explicit type cast (`(target)expr`).
    Cast {
        /// Target type.
        target: AstType,
        /// Inner expression.
        expr: Box<AstExpr>,
    },
    /// Array indexing (`base[index]`).
    Index {
        /// Base pointer or array.
        base: Box<AstExpr>,
        /// Index expression.
        index: Box<AstExpr>,
    },
    /// Struct/union member access (`base.field` or `base->field`).
    Member {
        /// Base expression.
        base: Box<AstExpr>,
        /// Field name.
        field: String,
        /// `true` for pointer arrow (`->`), `false` for dot (`.`).
        is_arrow: bool,
    },
    /// Direct or indirect call expression.
    Call {
        /// Callee target expression (usually `Global` or `Var`).
        callee: Box<AstExpr>,
        /// Argument list.
        args: Vec<AstExpr>,
        /// Optional resolved callee address.
        target_addr: Option<Address>,
    },
    /// Raw opaque/unmodeled expression comment (never silently drops semantics).
    Raw(String),
}

/// Typed AST expression with optional `ProgramDb` [`TypeId`] and originating [`Address`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AstExpr {
    /// Expression variant.
    pub kind: AstExprKind,
    /// Pre-emission static type.
    pub ty: AstType,
    /// Optional backing `ProgramDb` [`TypeId`].
    pub type_id: Option<TypeId>,
    /// Originating machine instruction address (for [`crate::print_c::SourceMap`]).
    pub origin_addr: Option<Address>,
}

impl AstExpr {
    /// Construct a new [`AstExpr`].
    #[must_use]
    pub const fn new(kind: AstExprKind, ty: AstType, origin_addr: Option<Address>) -> Self {
        Self {
            kind,
            ty,
            type_id: None,
            origin_addr,
        }
    }

    /// Attach a `ProgramDb` [`TypeId`].
    #[must_use]
    pub const fn with_type_id(mut self, type_id: Option<TypeId>) -> Self {
        self.type_id = type_id;
        self
    }

    /// Convenience constructor for an integer literal.
    #[must_use]
    pub const fn int_lit(val: u128, bits: u16, signed: bool, addr: Option<Address>) -> Self {
        Self::new(
            AstExprKind::IntLit(val),
            AstType::Int { bits, signed },
            addr,
        )
    }

    /// Convenience constructor for a boolean literal.
    #[must_use]
    pub const fn bool_lit(val: bool, addr: Option<Address>) -> Self {
        Self::new(AstExprKind::BoolLit(val), AstType::Bool, addr)
    }

    /// Convenience constructor for a variable reference.
    #[must_use]
    pub fn var(name: impl Into<String>, ty: AstType, addr: Option<Address>) -> Self {
        Self::new(AstExprKind::Var(name.into()), ty, addr)
    }

    /// Return `true` if evaluating this expression is guaranteed to have no side effects.
    #[must_use]
    pub fn is_pure(&self) -> bool {
        let mut stack = vec![self];
        while let Some(e) = stack.pop() {
            match &e.kind {
                AstExprKind::IntLit(_)
                | AstExprKind::BoolLit(_)
                | AstExprKind::FloatLit { .. }
                | AstExprKind::StrLit(_)
                | AstExprKind::Var(_)
                | AstExprKind::Global { .. } => {}
                AstExprKind::Unary { op, arg } => {
                    if *op == AstUnaryOp::Deref {
                        return false;
                    }
                    stack.push(arg);
                }
                AstExprKind::Binary { lhs, rhs, op } => {
                    if matches!(op, AstBinaryOp::Div | AstBinaryOp::Rem) {
                        return false;
                    }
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
                AstExprKind::Cast { expr, .. } => stack.push(expr),
                AstExprKind::Index { .. } | AstExprKind::Member { is_arrow: true, .. } => {
                    return false;
                }
                AstExprKind::Member { base, .. } => stack.push(base),
                AstExprKind::Call { .. } | AstExprKind::Raw(_) => return false,
            }
        }
        true
    }
}

/// One arm of an [`AstStmtKind::Switch`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AstSwitchArm {
    /// Sorted integer case constants sharing `body`.
    pub values: Vec<u128>,
    /// Statements in this case arm.
    pub body: Vec<AstStmt>,
    /// `true` if control intentionally falls through to the next arm.
    pub falls_through: bool,
}

/// Statement payload of [`AstStmt`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AstStmtKind {
    /// Expression evaluated for side effects (`expr;`).
    Expr(AstExpr),
    /// Assignment (`lhs = rhs;`).
    Assign {
        /// Destination lvalue expression.
        lhs: AstExpr,
        /// Source value expression.
        rhs: AstExpr,
    },
    /// Local variable declaration (for tightened inner scopes).
    VarDecl {
        /// Local variable descriptor.
        var: AstVar,
        /// Optional initializer.
        init: Option<AstExpr>,
    },
    /// Conditional statement (`if (cond) { then_body } [else { else_body }]`).
    If {
        /// Condition expression.
        cond: AstExpr,
        /// Then branch statements.
        then_body: Vec<AstStmt>,
        /// Optional else branch statements.
        else_body: Option<Vec<AstStmt>>,
    },
    /// Pre-tested `while (cond) { body }`.
    While {
        /// Continuation condition.
        cond: AstExpr,
        /// Body statements.
        body: Vec<AstStmt>,
    },
    /// Post-tested `do { body } while (cond);`.
    DoWhile {
        /// Body statements.
        body: Vec<AstStmt>,
        /// Continuation condition.
        cond: AstExpr,
    },
    /// Canonical `for (init; cond; step) { body }`.
    For {
        /// Optional initializer statement (typically `Assign`).
        init: Option<Box<AstStmt>>,
        /// Optional continuation condition (`None` means infinite).
        cond: Option<AstExpr>,
        /// Optional step statement (typically `Assign`).
        step: Option<Box<AstStmt>>,
        /// Body statements.
        body: Vec<AstStmt>,
    },
    /// Multi-way `switch (selector)`.
    Switch {
        /// Selector expression.
        selector: AstExpr,
        /// Ordered case arms.
        arms: Vec<AstSwitchArm>,
        /// Optional `default:` body.
        default: Option<Vec<AstStmt>>,
    },
    /// `break;`.
    Break,
    /// `continue;`.
    Continue,
    /// `goto label;`.
    Goto(String),
    /// `label:`.
    Label(String),
    /// `return [value];`.
    Return(Option<AstExpr>),
    /// Inline comment (used for diagnostics, unmodeled ops, or indirect jumps).
    Comment(String),
    /// Explicit block scope (`{ ... }`).
    Block(Vec<AstStmt>),
}

/// AST statement tagged with its originating machine instruction address.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AstStmt {
    /// Statement payload.
    pub kind: AstStmtKind,
    /// Originating machine instruction address.
    pub origin_addr: Option<Address>,
}

impl AstStmt {
    /// Construct a new [`AstStmt`].
    #[must_use]
    pub const fn new(kind: AstStmtKind, origin_addr: Option<Address>) -> Self {
        Self { kind, origin_addr }
    }

    /// Return `true` if executing this statement always transfers control away (never falls through).
    #[must_use]
    pub fn terminates(&self) -> bool {
        matches!(
            self.kind,
            AstStmtKind::Return(_)
                | AstStmtKind::Break
                | AstStmtKind::Continue
                | AstStmtKind::Goto(_)
        )
    }
}

/// Parameter or local variable declaration inside [`AstFunc`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AstVar {
    /// Sanitized identifier name.
    pub name: String,
    /// Pre-emission static type.
    pub ty: AstType,
    /// Optional backing `ProgramDb` [`TypeId`].
    pub type_id: Option<TypeId>,
    /// Optional fixed stack-frame offset (for diagnostics / DWARF matching).
    pub stack_offset: Option<i64>,
}

/// Complete typed pre-emission representation of one decompiled function.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AstFunc {
    /// Sanitized C-compatible function name.
    pub name: String,
    /// Original (unsanitized) symbol name in `ProgramDb`.
    pub original_name: String,
    /// Normalized function entry address.
    pub entry: Address,
    /// Return type.
    pub ret_ty: AstType,
    /// Optional return `ProgramDb` [`TypeId`].
    pub ret_type_id: Option<TypeId>,
    /// Formal parameters in ABI order.
    pub params: Vec<AstVar>,
    /// Whether this function accepts variadic arguments (`...`).
    pub variadic: bool,
    /// Function-scoped local variables.
    pub locals: Vec<AstVar>,
    /// Ordered top-level statements.
    pub body: Vec<AstStmt>,
    /// Number of non-trivial lifted P-Code/IR ops in the originating function (used by the
    /// semantic-collapse detector).
    pub lifted_op_count: usize,
    /// Calling convention name used for signature recovery.
    pub calling_conv: Option<String>,
    /// Known caller/callee arity mismatches observed while lowering call sites.
    pub arity_mismatch_count: u32,
}

pub use crate::ast_polish::polish_ast;

/// Configuration for [`polish_ast`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PolishConfig {
    /// Elide redundant casts.
    pub elide_casts: bool,
    /// Elide `!= 0` / `== 0` in boolean contexts and fold logical negations.
    pub simplify_booleans: bool,
    /// Remove empty `if` branches and redundant `else` after terminal `then`.
    pub prune_branches: bool,
    /// Canonicalize `init; while (cond) { body; step; }` into `for (init; cond; step)`.
    pub canonicalize_for: bool,
    /// Substitute constant pointers into RO segments with string literals.
    pub substitute_strings: bool,
    /// Tighten single-block local declarations and drop unused locals/labels.
    pub tighten_locals: bool,
    /// Rename generic `for`-loop induction variables to `i`/`j`/`k` when unambiguous.
    pub clean_loop_names: bool,
    /// Default RAM address space used when resolving constant pointers to RO strings.
    pub ram_space: AddressSpaceId,
}

impl Default for PolishConfig {
    fn default() -> Self {
        Self {
            elide_casts: true,
            simplify_booleans: true,
            prune_branches: true,
            canonicalize_for: true,
            substitute_strings: true,
            tighten_locals: true,
            clean_loop_names: true,
            ram_space: AddressSpaceId(0),
        }
    }
}

/// Sanitize an arbitrary symbol/variable name into a deterministic valid C11 identifier,
/// avoiding reserved keywords.
#[must_use]
pub fn sanitize_c_ident(raw: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 4);
    for (idx, ch) in raw.chars().enumerate() {
        let valid = ch.is_ascii_alphanumeric() || ch == '_';
        if idx == 0 && ch.is_ascii_digit() {
            out.push('_');
        }
        if valid {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || out.chars().all(|c| c == '_') {
        return fallback.to_string();
    }
    if C11_KEYWORDS.contains(&out.as_str()) {
        out.push_str("_v");
    }
    out
}

/// Try to read a NUL-terminated printable ASCII/UTF-8 string from a read-only segment in `view`.
#[must_use]
pub fn read_ro_c_string(view: &ProgramView, addr: Address) -> Option<String> {
    let seg = view.segment_at(addr)?;
    if !seg.perms.contains(Perms::READ) || seg.perms.contains(Perms::WRITE) {
        return None;
    }
    // Avoid mistaking executable code bytes for strings unless inside an explicit rodata section
    // or outside all known function bodies in a merged `RX` PT_LOAD segment (e.g. ARM ELF).
    if seg.perms.contains(Perms::EXECUTE) && !seg.name.contains("rodata") {
        let inside_fn = view.functions().any(|f| {
            let sz = f.size.unwrap_or(0);
            sz > 0
                && f.entry.space == addr.space
                && addr.offset >= f.entry.offset
                && addr.offset < f.entry.offset.saturating_add(sz)
        });
        if inside_fn {
            return None;
        }
    }
    let rel = addr.offset.checked_sub(seg.range.start)?;
    if rel >= seg.initialized_len {
        return None;
    }
    let start = usize::try_from(rel).unwrap_or(usize::MAX);
    let bytes = seg.bytes.as_ref();
    if start >= bytes.len() {
        return None;
    }
    let limit = (bytes.len() - start).min(MAX_STRING_LITERAL_LEN);
    let slice = &bytes[start..start + limit];
    let nul_pos = slice.iter().position(|&b| b == 0)?;
    if nul_pos == 0 {
        return None;
    }
    let raw = &slice[..nul_pos];
    let text = match core::str::from_utf8(raw) {
        Ok(s) => s,
        Err(_utf8) => return None,
    };
    let printable = text
        .chars()
        .all(|c| c == '\n' || c == '\r' || c == '\t' || (!c.is_control() && c != '\u{007f}'));
    if !printable {
        return None;
    }
    Some(text.to_string())
}

/// Run all enabled AST polish passes over `func` in deterministic order.
/// Objective 0-agent readability and quality metrics for a decompiled function.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DecompMetrics {
    /// Non-empty lines of emitted C11 code.
    pub loc: u32,
    /// Number of `goto` statements in the emitted AST.
    pub goto_count: u32,
    /// `goto_count * 100.0 / loc.max(1)`.
    pub goto_per_100_loc: f64,
    /// McCabe cyclomatic complexity (`1 + branch_points`).
    pub cyclomatic_complexity: u32,
    /// Number of explicit `AstExprKind::Cast` nodes.
    pub cast_count: u32,
    /// Number of dereferences of `void *` / `const void *`.
    pub void_ptr_deref_count: u32,
    /// Fraction of declared locals/referenced vars named `in_*` / `unaff_*` / `extraout_*`.
    pub spurious_abi_temp_ratio: f64,
    /// `true` if the emitted function body is empty despite non-trivial lifted ops.
    pub collapsed_empty: bool,
    /// Number of caller/callee arity mismatches observed during lowering.
    pub arity_mismatch_count: u32,
}

/// Compute [`DecompMetrics`] and run the semantic-collapse detector for `func`.
#[must_use]
pub fn compute_metrics(func: &AstFunc, emitted_c: &str, cfg_cyclomatic: u32) -> DecompMetrics {
    let loc = emitted_c.lines().filter(|l| !l.trim().is_empty()).count() as u32;
    let mut goto_count = 0u32;
    let mut cast_count = 0u32;
    let mut void_ptr_deref_count = 0u32;
    let mut meaningful_stmts = 0u32;
    let mut all_vars = BTreeSet::new();

    let mut stack: Vec<&AstStmt> = func.body.iter().collect();
    while let Some(s) = stack.pop() {
        match &s.kind {
            AstStmtKind::Comment(_) | AstStmtKind::Label(_) => {}
            AstStmtKind::Goto(_) => {
                goto_count += 1;
                meaningful_stmts += 1;
            }
            AstStmtKind::Return(None) => {}
            AstStmtKind::Return(Some(e)) => {
                meaningful_stmts += 1;
                scan_expr_metrics(e, &mut cast_count, &mut void_ptr_deref_count, &mut all_vars);
            }
            AstStmtKind::Expr(e) => {
                meaningful_stmts += 1;
                scan_expr_metrics(e, &mut cast_count, &mut void_ptr_deref_count, &mut all_vars);
            }
            AstStmtKind::Assign { lhs, rhs } => {
                meaningful_stmts += 1;
                scan_expr_metrics(
                    lhs,
                    &mut cast_count,
                    &mut void_ptr_deref_count,
                    &mut all_vars,
                );
                scan_expr_metrics(
                    rhs,
                    &mut cast_count,
                    &mut void_ptr_deref_count,
                    &mut all_vars,
                );
            }
            AstStmtKind::VarDecl { var, init } => {
                all_vars.insert(var.name.clone());
                if let Some(e) = init {
                    meaningful_stmts += 1;
                    scan_expr_metrics(e, &mut cast_count, &mut void_ptr_deref_count, &mut all_vars);
                }
            }
            AstStmtKind::If {
                cond,
                then_body,
                else_body,
            } => {
                meaningful_stmts += 1;
                scan_expr_metrics(
                    cond,
                    &mut cast_count,
                    &mut void_ptr_deref_count,
                    &mut all_vars,
                );
                stack.extend(then_body.iter());
                if let Some(eb) = else_body {
                    stack.extend(eb.iter());
                }
            }
            AstStmtKind::While { cond, body } | AstStmtKind::DoWhile { body, cond } => {
                meaningful_stmts += 1;
                scan_expr_metrics(
                    cond,
                    &mut cast_count,
                    &mut void_ptr_deref_count,
                    &mut all_vars,
                );
                stack.extend(body.iter());
            }
            AstStmtKind::For {
                init,
                cond,
                step,
                body,
            } => {
                meaningful_stmts += 1;
                if let Some(i) = init {
                    stack.push(i);
                }
                if let Some(c) = cond {
                    scan_expr_metrics(c, &mut cast_count, &mut void_ptr_deref_count, &mut all_vars);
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
                meaningful_stmts += 1;
                scan_expr_metrics(
                    selector,
                    &mut cast_count,
                    &mut void_ptr_deref_count,
                    &mut all_vars,
                );
                for arm in arms {
                    stack.extend(arm.body.iter());
                }
                if let Some(d) = default {
                    stack.extend(d.iter());
                }
            }
            AstStmtKind::Block(inner) => stack.extend(inner.iter()),
            AstStmtKind::Break | AstStmtKind::Continue => {
                meaningful_stmts += 1;
            }
        }
    }

    for v in &func.locals {
        all_vars.insert(v.name.clone());
    }
    let spurious = all_vars
        .iter()
        .filter(|n| n.starts_with("in_") || n.starts_with("unaff_") || n.starts_with("extraout_"))
        .count();
    let spurious_abi_temp_ratio = if all_vars.is_empty() {
        0.0
    } else {
        (spurious as f64) / (all_vars.len() as f64)
    };
    let goto_per_100_loc = (f64::from(goto_count) * 100.0) / f64::from(loc.max(1));
    // Non-trivial lifted function (more than a trivial prologue/return of ~4 ops) collapsing to empty.
    let collapsed_empty = func.lifted_op_count > 4 && meaningful_stmts == 0;

    DecompMetrics {
        loc,
        goto_count,
        goto_per_100_loc,
        cyclomatic_complexity: cfg_cyclomatic.max(1),
        cast_count,
        void_ptr_deref_count,
        spurious_abi_temp_ratio,
        collapsed_empty,
        arity_mismatch_count: func.arity_mismatch_count,
    }
}

fn scan_expr_metrics(
    root: &AstExpr,
    casts: &mut u32,
    void_derefs: &mut u32,
    vars: &mut BTreeSet<String>,
) {
    let mut stack = vec![root];
    while let Some(e) = stack.pop() {
        match &e.kind {
            AstExprKind::Var(n) => {
                vars.insert(n.clone());
            }
            AstExprKind::Cast { expr, .. } => {
                *casts += 1;
                stack.push(expr);
            }
            AstExprKind::Unary { op, arg } => {
                if *op == AstUnaryOp::Deref && arg.ty.is_void_ptr() {
                    *void_derefs += 1;
                }
                stack.push(arg);
            }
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
            AstExprKind::Member { base, .. } => stack.push(base),
            AstExprKind::Call { callee, args, .. } => {
                stack.push(callee);
                stack.extend(args.iter());
            }
            _ => {}
        }
    }
}
