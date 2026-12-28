//! Typed errors returned by `gndli-query`.

/// Error returned by the GNDQL parser, Datalog engine, solver, concolic engine, or verifier.
#[derive(Debug, thiserror::Error)]
pub enum QueryError {
    /// Syntax or lexical error while parsing a GNDQL program.
    #[error("parse error at {line}:{col}: {msg}")]
    ParseError {
        /// 1-based line number.
        line: usize,
        /// 1-based column number (Unicode scalar offset within the line).
        col: usize,
        /// Diagnostic description.
        msg: String,
    },
    /// A negation or aggregation edge lies inside a recursive strongly connected component.
    #[error("unstratifiable negation/aggregation cycle: {}", cycle.join(" -> "))]
    UnstratifiableNegation {
        /// Predicate names forming the offending cycle (starts and ends on the same predicate).
        cycle: Vec<String>,
    },
    /// A rule head, negated atom, or filter references a variable not bound by a positive atom.
    #[error("unsafe variable `{var}` in rule `{rule}`")]
    UnsafeVariable {
        /// Head predicate name (or `"query"` for a top-level query).
        rule: String,
        /// Unbound variable name.
        var: String,
    },
    /// A predicate was used with inconsistent arities across facts, rules, or queries.
    #[error("arity mismatch for relation `{relation}`: expected {expected}, got {actual}")]
    ArityMismatch {
        /// Predicate name.
        relation: String,
        /// Previously recorded or required arity.
        expected: usize,
        /// Conflicting arity encountered.
        actual: usize,
    },
    /// A hard resource budget (facts, iterations, results, or expression nodes) was exceeded.
    #[error("query budget exhausted ({kind} > {limit})")]
    BudgetExhausted {
        /// Name of the exceeded cap.
        kind: String,
        /// Configured inclusive limit.
        limit: usize,
    },
    /// Symbolic solver configuration, encoding, or execution failure.
    #[error("solver error: {0}")]
    SolverError(String),
    /// Verification pipeline failure.
    #[error("verification error: {0}")]
    VerifyError(String),
    /// Underlying emulator error during concrete witness or differential verification.
    #[error("emulator error: {0}")]
    EmuError(#[from] gndli_emu::EmuError),
    /// Underlying `ProgramDb` error.
    #[error("program db error: {0}")]
    ProgramError(#[from] gndli_core::ProgramError),
    /// Serialization or hashing codec error.
    #[error("codec error: {0}")]
    CodecError(String),
}
