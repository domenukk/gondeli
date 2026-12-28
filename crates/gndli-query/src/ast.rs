//! Abstract syntax tree for the `GNDQL` stratified-Datalog query language.

use serde::{Deserialize, Serialize};

use crate::value::Atom;

/// A single term appearing inside a predicate argument or comparison.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Term {
    /// Named logic variable (starts with an uppercase letter or `_` + identifier char).
    Var(String),
    /// Anonymous wildcard `_`.
    Wildcard,
    /// Constant ground literal.
    Lit(Atom),
}

/// Supported aggregation functions in rule heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AggOp {
    /// Count of matching tuples in the group.
    Count,
    /// Minimum value of the aggregated variable in the group.
    Min,
    /// Maximum value of the aggregated variable in the group.
    Max,
}

/// Aggregation expression allowed inside a rule head.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct AggExpr {
    /// Aggregation operator.
    pub op: AggOp,
    /// Aggregated variable (`None` for `count()`, `Some` for `min(V)` / `max(V)`).
    pub var: Option<String>,
}

/// A single element inside a [`HeadAtom`] argument list.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum HeadTerm {
    /// Ordinary term (variable or ground literal).
    Term(Term),
    /// Stratified aggregation term (`count()`, `min(V)`, `max(V)`).
    Agg(AggExpr),
}

/// A predicate application `name(arg1, ..., argN)` inside a rule or query body.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct AtomPred {
    /// Relation name.
    pub name: String,
    /// Ordered argument terms.
    pub args: Vec<Term>,
}

/// The head atom of a Datalog rule (may contain one or more [`HeadTerm::Agg`] terms).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct HeadAtom {
    /// Target relation name.
    pub name: String,
    /// Ordered head terms.
    pub args: Vec<HeadTerm>,
}

impl HeadAtom {
    /// Return `true` if any head argument is an aggregation expression.
    #[must_use]
    pub fn has_aggregation(&self) -> bool {
        self.args.iter().any(|t| matches!(t, HeadTerm::Agg(_)))
    }
}

/// Binary comparison operator supported in rule/query bodies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CmpOp {
    /// Equality (`=` or `==`).
    Eq,
    /// Inequality (`!=`).
    Ne,
    /// Strictly less than (`<`).
    Lt,
    /// Less than or equal (`<=`).
    Le,
    /// Strictly greater than (`>`).
    Gt,
    /// Greater than or equal (`>=`).
    Ge,
}

impl CmpOp {
    /// Return the logical negation of this comparison operator.
    #[must_use]
    pub const fn negate(self) -> Self {
        match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Lt => Self::Ge,
            Self::Le => Self::Gt,
            Self::Gt => Self::Le,
            Self::Ge => Self::Lt,
        }
    }
}

/// Built-in predicate / filter operator supported in rule/query bodies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BuiltinOp {
    /// `contains(s, sub)` — string `s` contains substring `sub`.
    Contains,
    /// `starts_with(s, pre)` — string `s` starts with `pre`.
    StartsWith,
    /// `ends_with(s, suf)` — string `s` ends with `suf`.
    EndsWith,
    /// `matches_any(s, "a|b|c")` — string `s` equals or contains any `|`-separated alternative.
    MatchesAny,
    /// `bit_and_nz(a, mask)` — `(a & mask) != 0`.
    BitAndNz,
    /// `str_len(s, n)` — byte/char length of string `s` equals (or binds) `n`.
    StrLen,
}

impl BuiltinOp {
    /// Required argument count for this built-in predicate.
    #[must_use]
    pub const fn arity(self) -> usize {
        match self {
            Self::Contains
            | Self::StartsWith
            | Self::EndsWith
            | Self::MatchesAny
            | Self::BitAndNz
            | Self::StrLen => 2,
        }
    }

    /// Parse a lowercase identifier as a built-in predicate name.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "contains" => Some(Self::Contains),
            "starts_with" => Some(Self::StartsWith),
            "ends_with" => Some(Self::EndsWith),
            "matches_any" => Some(Self::MatchesAny),
            "bit_and_nz" => Some(Self::BitAndNz),
            "str_len" => Some(Self::StrLen),
            _ => None,
        }
    }
}

/// A single conjunct in the body of a rule or query.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BodyLiteral {
    /// Positive relational atom.
    Pos(AtomPred),
    /// Negated relational atom (`not pred(...)`).
    Neg(AtomPred),
    /// Comparison filter (`lhs op rhs`).
    Cmp {
        /// Comparison operator.
        op: CmpOp,
        /// Left-hand term.
        lhs: Term,
        /// Right-hand term.
        rhs: Term,
    },
    /// Built-in predicate filter (optionally negated via `not`).
    Builtin {
        /// Built-in operator.
        op: BuiltinOp,
        /// Argument terms.
        args: Vec<Term>,
        /// `true` when prefixed by `not`.
        negated: bool,
    },
}

/// A ground `fact pred(arg1, ..., argN).` declaration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FactStmt {
    /// Relation name.
    pub name: String,
    /// Ground argument values.
    pub args: Vec<Atom>,
}

/// A deductive `rule head(...) :- body1, body2, ....` declaration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuleStmt {
    /// Rule head.
    pub head: HeadAtom,
    /// Non-empty (or empty for unconditional) conjunction of body literals.
    pub body: Vec<BodyLiteral>,
}

/// Sort direction for `order by` clauses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SortDir {
    /// Ascending order.
    Asc,
    /// Descending order.
    Desc,
}

/// Optional `order by` directive on a `select` query.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrderBy {
    /// Variable name (must be present in the query's `select` projection list).
    pub var: String,
    /// Sort direction.
    pub dir: SortDir,
}

/// A top-level query (`select ... from ... [where ...] [order by ...] [limit N].` or `?- ... .`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryStmt {
    /// Projected variable names in output column order.
    pub select: Vec<String>,
    /// Conjunction of body literals defining matching bindings.
    pub body: Vec<BodyLiteral>,
    /// Optional ordering specification.
    pub order_by: Option<OrderBy>,
    /// Optional row cap.
    pub limit: Option<usize>,
}

/// A parsed `GNDQL` program (with `+`/`*` transitive closure sugar already desugared).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Program {
    /// Ground facts declared in the program.
    pub facts: Vec<FactStmt>,
    /// Rules declared in the program (plus synthesized closure helper rules).
    pub rules: Vec<RuleStmt>,
    /// Queries to evaluate after materializing all strata.
    pub queries: Vec<QueryStmt>,
}
