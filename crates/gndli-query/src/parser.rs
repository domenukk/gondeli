//! Clean-room hand-written recursive-descent parser for `GNDQL`.
//!
//! Guarantees zero panics on malformed input (bounded nesting depth, typed [`QueryError`]).

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{
    AggExpr, AggOp, AtomPred, BodyLiteral, BuiltinOp, CmpOp, FactStmt, HeadAtom, HeadTerm, OrderBy,
    Program, QueryStmt, RuleStmt, SortDir, Term,
};
use crate::error::QueryError;
use crate::lexer::{Lexer, Token, TokenKind, err};
use crate::value::Atom;

/// Hard bound on recursive nesting depth (parentheses / expressions).
const MAX_PARSE_DEPTH: usize = 64;

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    depth: usize,
    /// All user-declared or user-referenced predicate names in the parsed program.
    used_preds: BTreeSet<String>,
    /// Deferred `(base_pred, is_plus) -> placeholder` closure helper mappings.
    closures: BTreeMap<(String, bool), String>,
    synth_rules: Vec<RuleStmt>,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self {
            tokens,
            pos: 0,
            depth: 0,
            used_preds: BTreeSet::new(),
            closures: BTreeMap::new(),
            synth_rules: Vec::new(),
        }
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len().saturating_sub(1))]
    }

    fn peek_at(&self, delta: usize) -> &Token {
        let idx = self
            .pos
            .saturating_add(delta)
            .min(self.tokens.len().saturating_sub(1));
        &self.tokens[idx]
    }

    fn bump(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn is_kw(&self, kw: &str) -> bool {
        matches!(&self.peek().kind, TokenKind::Ident(s) if s == kw)
    }

    fn expect_kw(&mut self, kw: &str) -> Result<(), QueryError> {
        let tok = self.bump();
        match tok.kind {
            TokenKind::Ident(ref s) if s == kw => Ok(()),
            _ => Err(err(tok.line, tok.col, format!("expected keyword `{kw}`"))),
        }
    }

    fn expect_kind(&mut self, expected: &TokenKind, label: &str) -> Result<(), QueryError> {
        let tok = self.bump();
        if &tok.kind == expected {
            Ok(())
        } else {
            Err(err(tok.line, tok.col, format!("expected {label}")))
        }
    }

    fn enter_depth(&mut self) -> Result<(), QueryError> {
        self.depth += 1;
        if self.depth > MAX_PARSE_DEPTH {
            let tok = self.peek();
            return Err(err(
                tok.line,
                tok.col,
                format!("maximum nesting depth ({MAX_PARSE_DEPTH}) exceeded"),
            ));
        }
        Ok(())
    }

    fn leave_depth(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    fn parse_ident(&mut self, label: &str) -> Result<(String, usize, usize), QueryError> {
        let tok = self.bump();
        match tok.kind {
            TokenKind::Ident(s) => Ok((s, tok.line, tok.col)),
            _ => Err(err(tok.line, tok.col, format!("expected {label}"))),
        }
    }

    fn parse_pred_name(&mut self) -> Result<(String, usize, usize), QueryError> {
        let (name, line, col) = self.parse_ident("predicate name")?;
        let first = name.chars().next();
        if !matches!(first, Some(c) if c.is_ascii_lowercase()) {
            return Err(err(
                line,
                col,
                format!("predicate name `{name}` must start with a lowercase letter"),
            ));
        }
        if matches!(
            name.as_str(),
            "fact" | "rule" | "not" | "select" | "from" | "where" | "order" | "limit"
        ) {
            return Err(err(
                line,
                col,
                format!("keyword `{name}` cannot be used as a predicate name"),
            ));
        }
        Ok((name, line, col))
    }

    fn is_var_name(name: &str) -> bool {
        let Some(first) = name.chars().next() else {
            return false;
        };
        first.is_ascii_uppercase() || (first == '_' && name.len() > 1)
    }

    fn parse_program(mut self, is_reserved: impl Fn(&str) -> bool) -> Result<Program, QueryError> {
        let mut prog = Program::default();
        while self.peek().kind != TokenKind::Eof {
            if self.is_kw("fact") {
                let _f = self.bump();
                let fact = self.parse_fact_stmt()?;
                prog.facts.push(fact);
            } else if self.is_kw("rule") {
                let _r = self.bump();
                let rule = self.parse_rule_stmt()?;
                prog.rules.push(rule);
            } else if self.is_kw("select") {
                let query = self.parse_select_query()?;
                prog.queries.push(query);
            } else if self.peek().kind == TokenKind::QueryMark {
                let _q = self.bump();
                let query = self.parse_shorthand_query()?;
                prog.queries.push(query);
            } else if matches!(&self.peek().kind, TokenKind::Ident(_)) {
                // Allow bare `pred(1, 2).` facts and bare `head(X) :- body(X).` rules.
                let head = self.parse_head_atom()?;
                if self.peek().kind == TokenKind::Turnstile {
                    let _ts = self.bump();
                    let body = self.parse_body_list(false)?;
                    self.expect_kind(&TokenKind::Dot, "`.`")?;
                    prog.rules.push(RuleStmt { head, body });
                } else {
                    let tok = self.peek().clone();
                    self.expect_kind(&TokenKind::Dot, "`.` or `:-`")?;
                    let mut args = Vec::with_capacity(head.args.len());
                    for ht in head.args {
                        match ht {
                            HeadTerm::Term(Term::Lit(atom)) => args.push(atom),
                            _ => {
                                return Err(err(
                                    tok.line,
                                    tok.col,
                                    "ground fact arguments must be literals",
                                ));
                            }
                        }
                    }
                    prog.facts.push(FactStmt {
                        name: head.name,
                        args,
                    });
                }
            } else {
                let tok = self.peek();
                return Err(err(
                    tok.line,
                    tok.col,
                    "expected `fact`, `rule`, `select`, `?-`, or predicate",
                ));
            }
        }
        // Resolve deferred `+`/`*` closure placeholders to guaranteed-fresh helper names that
        // do not collide with any user-declared/referenced predicate or external fact relation,
        // regardless of statement ordering.
        if !self.closures.is_empty() {
            let mut rename = BTreeMap::new();
            for ((base, is_plus), placeholder) in &self.closures {
                let stem = if *is_plus {
                    format!("{base}__tc")
                } else {
                    format!("{base}__rtc")
                };
                let mut helper = stem.clone();
                let mut suffix = 1u64;
                while self.used_preds.contains(&helper) || is_reserved(&helper) {
                    helper = format!("{stem}_{suffix}");
                    suffix = suffix.saturating_add(1);
                }
                let _ins = self.used_preds.insert(helper.clone());
                if *is_plus {
                    push_tc_rules(&mut self.synth_rules, base, &helper);
                } else {
                    push_rtc_rules(&mut self.synth_rules, base, &helper);
                }
                rename.insert(placeholder.clone(), helper);
            }
            rewrite_program_preds(&mut prog, &rename);
        }
        // Prepend synthesized closure helper rules so stratification & evaluation see them.
        self.synth_rules.append(&mut prog.rules);
        prog.rules = self.synth_rules;
        Ok(prog)
    }

    fn parse_fact_stmt(&mut self) -> Result<FactStmt, QueryError> {
        let (name, _, _) = self.parse_pred_name()?;
        let _ins = self.used_preds.insert(name.clone());
        self.expect_kind(&TokenKind::LParen, "`(`")?;
        self.enter_depth()?;
        let mut args = Vec::new();
        if self.peek().kind != TokenKind::RParen {
            loop {
                args.push(self.parse_literal()?);
                if self.peek().kind == TokenKind::Comma {
                    let _c = self.bump();
                } else {
                    break;
                }
            }
        }
        self.expect_kind(&TokenKind::RParen, "`)`")?;
        self.leave_depth();
        self.expect_kind(&TokenKind::Dot, "`.`")?;
        Ok(FactStmt { name, args })
    }

    fn parse_rule_stmt(&mut self) -> Result<RuleStmt, QueryError> {
        let head = self.parse_head_atom()?;
        self.expect_kind(&TokenKind::Turnstile, "`:-`")?;
        let body = self.parse_body_list(false)?;
        self.expect_kind(&TokenKind::Dot, "`.`")?;
        Ok(RuleStmt { head, body })
    }

    fn parse_head_atom(&mut self) -> Result<HeadAtom, QueryError> {
        let (name, _, _) = self.parse_pred_name()?;
        let _ins = self.used_preds.insert(name.clone());
        self.expect_kind(&TokenKind::LParen, "`(`")?;
        self.enter_depth()?;
        let mut args = Vec::new();
        if self.peek().kind != TokenKind::RParen {
            loop {
                args.push(self.parse_head_term()?);
                if self.peek().kind == TokenKind::Comma {
                    let _c = self.bump();
                } else {
                    break;
                }
            }
        }
        self.expect_kind(&TokenKind::RParen, "`)`")?;
        self.leave_depth();
        Ok(HeadAtom { name, args })
    }

    fn parse_head_term(&mut self) -> Result<HeadTerm, QueryError> {
        if let TokenKind::Ident(ref s) = self.peek().kind
            && self.peek_at(1).kind == TokenKind::LParen
        {
            let agg_op = match s.as_str() {
                "count" => Some(AggOp::Count),
                "min" => Some(AggOp::Min),
                "max" => Some(AggOp::Max),
                _ => None,
            };
            if let Some(op) = agg_op {
                let tok = self.bump();
                let _lp = self.bump();
                self.enter_depth()?;
                let var = match op {
                    AggOp::Count => {
                        if self.peek().kind != TokenKind::RParen {
                            return Err(err(tok.line, tok.col, "`count()` takes zero arguments"));
                        }
                        None
                    }
                    AggOp::Min | AggOp::Max => {
                        let (v, vline, vcol) = self.parse_ident("variable")?;
                        if !Self::is_var_name(&v) {
                            return Err(err(
                                vline,
                                vcol,
                                format!("aggregation argument `{v}` must be a variable"),
                            ));
                        }
                        Some(v)
                    }
                };
                self.expect_kind(&TokenKind::RParen, "`)`")?;
                self.leave_depth();
                return Ok(HeadTerm::Agg(AggExpr { op, var }));
            }
        }
        Ok(HeadTerm::Term(self.parse_term()?))
    }

    fn parse_select_query(&mut self) -> Result<QueryStmt, QueryError> {
        self.expect_kw("select")?;
        let mut select = Vec::new();
        let select_all = if self.peek().kind == TokenKind::Star {
            let _st = self.bump();
            true
        } else {
            loop {
                let (v, line, col) = self.parse_ident("variable")?;
                if !Self::is_var_name(&v) {
                    return Err(err(line, col, format!("expected variable, got `{v}`")));
                }
                select.push(v);
                if self.peek().kind == TokenKind::Comma {
                    let _c = self.bump();
                } else {
                    break;
                }
            }
            false
        };
        self.expect_kw("from")?;
        let mut body = self.parse_body_list(true)?;
        if self.is_kw("where") {
            let _w = self.bump();
            let mut conds = self.parse_body_list(true)?;
            body.append(&mut conds);
        }
        let order_by = if self.is_kw("order") {
            let _o = self.bump();
            self.expect_kw("by")?;
            let (var, line, col) = self.parse_ident("variable")?;
            if !Self::is_var_name(&var) {
                return Err(err(line, col, format!("expected variable, got `{var}`")));
            }
            let dir = if self.is_kw("desc") {
                let _d = self.bump();
                SortDir::Desc
            } else if self.is_kw("asc") {
                let _a = self.bump();
                SortDir::Asc
            } else {
                SortDir::Asc
            };
            Some(OrderBy { var, dir })
        } else {
            None
        };
        let limit = if self.is_kw("limit") {
            let _l = self.bump();
            let tok = self.bump();
            let n =
                match tok.kind {
                    TokenKind::Int(v) if v >= 0 => usize::try_from(v)
                        .map_err(|_| err(tok.line, tok.col, "limit exceeds usize"))?,
                    TokenKind::Uint(v) => usize::try_from(v)
                        .map_err(|_| err(tok.line, tok.col, "limit exceeds usize"))?,
                    _ => {
                        return Err(err(
                            tok.line,
                            tok.col,
                            "expected non-negative integer after `limit`",
                        ));
                    }
                };
            Some(n)
        } else {
            None
        };
        self.expect_kind(&TokenKind::Dot, "`.`")?;
        if select_all {
            select = collect_body_vars(&body);
        }
        Ok(QueryStmt {
            select,
            body,
            order_by,
            limit,
        })
    }

    fn parse_shorthand_query(&mut self) -> Result<QueryStmt, QueryError> {
        let body = self.parse_body_list(false)?;
        self.expect_kind(&TokenKind::Dot, "`.`")?;
        let select = collect_body_vars(&body);
        Ok(QueryStmt {
            select,
            body,
            order_by: None,
            limit: None,
        })
    }

    fn parse_body_list(&mut self, allow_and: bool) -> Result<Vec<BodyLiteral>, QueryError> {
        let mut lits = Vec::new();
        lits.push(self.parse_body_literal()?);
        loop {
            if self.peek().kind == TokenKind::Comma || (allow_and && self.is_kw("and")) {
                let _sep = self.bump();
                lits.push(self.parse_body_literal()?);
            } else {
                break;
            }
        }
        Ok(lits)
    }

    fn parse_body_literal(&mut self) -> Result<BodyLiteral, QueryError> {
        if self.peek().kind == TokenKind::LParen {
            let _lp = self.bump();
            self.enter_depth()?;
            let inner = self.parse_body_literal()?;
            self.expect_kind(&TokenKind::RParen, "`)`")?;
            self.leave_depth();
            return Ok(inner);
        }
        let negated = if self.is_kw("not") {
            let _n = self.bump();
            true
        } else {
            false
        };
        if let TokenKind::Ident(ref name) = self.peek().kind
            && name.chars().next().is_some_and(|c| c.is_ascii_lowercase())
        {
            let next = &self.peek_at(1).kind;
            if matches!(next, TokenKind::LParen | TokenKind::Plus | TokenKind::Star) {
                let (pred_name, line, col) = self.parse_pred_name()?;
                let closure = if self.peek().kind == TokenKind::Plus {
                    let _p = self.bump();
                    Some(true)
                } else if self.peek().kind == TokenKind::Star {
                    let _s = self.bump();
                    Some(false)
                } else {
                    None
                };
                if closure.is_none()
                    && let Some(op) = BuiltinOp::from_name(&pred_name)
                {
                    let args = self.parse_term_args()?;
                    if args.len() != op.arity() {
                        return Err(QueryError::ArityMismatch {
                            relation: pred_name,
                            expected: op.arity(),
                            actual: args.len(),
                        });
                    }
                    return Ok(BodyLiteral::Builtin { op, args, negated });
                }
                let _ins = self.used_preds.insert(pred_name.clone());
                let args = self.parse_term_args()?;
                let resolved_name = match closure {
                    Some(is_plus) => {
                        if args.len() != 2 {
                            return Err(err(
                                line,
                                col,
                                format!(
                                    "transitive closure on `{pred_name}` requires arity 2, got {}",
                                    args.len()
                                ),
                            ));
                        }
                        self.alloc_closure_placeholder(&pred_name, is_plus)
                    }
                    None => pred_name,
                };
                let atom = AtomPred {
                    name: resolved_name,
                    args,
                };
                return Ok(if negated {
                    BodyLiteral::Neg(atom)
                } else {
                    BodyLiteral::Pos(atom)
                });
            }
        }
        let lhs = self.parse_term()?;
        let op_tok = self.bump();
        let raw_op = match op_tok.kind {
            TokenKind::Eq => CmpOp::Eq,
            TokenKind::Ne => CmpOp::Ne,
            TokenKind::Lt => CmpOp::Lt,
            TokenKind::Le => CmpOp::Le,
            TokenKind::Gt => CmpOp::Gt,
            TokenKind::Ge => CmpOp::Ge,
            _ => {
                return Err(err(
                    op_tok.line,
                    op_tok.col,
                    "expected predicate application or comparison operator",
                ));
            }
        };
        let rhs = self.parse_term()?;
        let op = if negated { raw_op.negate() } else { raw_op };
        Ok(BodyLiteral::Cmp { op, lhs, rhs })
    }

    fn parse_term_args(&mut self) -> Result<Vec<Term>, QueryError> {
        self.expect_kind(&TokenKind::LParen, "`(`")?;
        self.enter_depth()?;
        let mut args = Vec::new();
        if self.peek().kind != TokenKind::RParen {
            loop {
                args.push(self.parse_term()?);
                if self.peek().kind == TokenKind::Comma {
                    let _c = self.bump();
                } else {
                    break;
                }
            }
        }
        self.expect_kind(&TokenKind::RParen, "`)`")?;
        self.leave_depth();
        Ok(args)
    }

    fn parse_term(&mut self) -> Result<Term, QueryError> {
        let tok = self.bump();
        match tok.kind {
            TokenKind::Ident(s) => match s.as_str() {
                "_" => Ok(Term::Wildcard),
                "true" => Ok(Term::Lit(Atom::Bool(true))),
                "false" => Ok(Term::Lit(Atom::Bool(false))),
                _ if Self::is_var_name(&s) => Ok(Term::Var(s)),
                _ => Err(err(
                    tok.line,
                    tok.col,
                    format!("unexpected identifier `{s}` (variables start with uppercase or `_`)"),
                )),
            },
            TokenKind::Int(v) => Ok(Term::Lit(Atom::Int(v))),
            TokenKind::Uint(v) => Ok(Term::Lit(Atom::Uint(v))),
            TokenKind::Str(s) => Ok(Term::Lit(Atom::Str(s))),
            TokenKind::Addr(a) => Ok(Term::Lit(Atom::Addr(a))),
            _ => Err(err(tok.line, tok.col, "expected variable or literal term")),
        }
    }

    fn parse_literal(&mut self) -> Result<Atom, QueryError> {
        let tok = self.bump();
        match tok.kind {
            TokenKind::Int(v) => Ok(Atom::Int(v)),
            TokenKind::Uint(v) => Ok(Atom::Uint(v)),
            TokenKind::Str(s) => Ok(Atom::Str(s)),
            TokenKind::Addr(a) => Ok(Atom::Addr(a)),
            TokenKind::Ident(ref s) if s == "true" => Ok(Atom::Bool(true)),
            TokenKind::Ident(ref s) if s == "false" => Ok(Atom::Bool(false)),
            _ => Err(err(tok.line, tok.col, "expected constant literal")),
        }
    }

    fn alloc_closure_placeholder(&mut self, base: &str, is_plus: bool) -> String {
        let next_id = self.closures.len();
        self.closures
            .entry((base.to_string(), is_plus))
            // `$` is never accepted as a `GNDQL` identifier character, so placeholders cannot
            // collide with any parsed user predicate name prior to final renaming.
            .or_insert_with(|| format!("$tc${next_id}"))
            .clone()
    }
}

fn push_tc_rules(synth_rules: &mut Vec<RuleStmt>, base: &str, helper: &str) {
    let x = || Term::Var("_tc_x".to_string());
    let y = || Term::Var("_tc_y".to_string());
    let z = || Term::Var("_tc_z".to_string());
    // helper(X, Y) :- base(X, Y).
    synth_rules.push(RuleStmt {
        head: HeadAtom {
            name: helper.to_string(),
            args: vec![HeadTerm::Term(x()), HeadTerm::Term(y())],
        },
        body: vec![BodyLiteral::Pos(AtomPred {
            name: base.to_string(),
            args: vec![x(), y()],
        })],
    });
    // helper(X, Z) :- helper(X, Y), base(Y, Z).
    synth_rules.push(RuleStmt {
        head: HeadAtom {
            name: helper.to_string(),
            args: vec![HeadTerm::Term(x()), HeadTerm::Term(z())],
        },
        body: vec![
            BodyLiteral::Pos(AtomPred {
                name: helper.to_string(),
                args: vec![x(), y()],
            }),
            BodyLiteral::Pos(AtomPred {
                name: base.to_string(),
                args: vec![y(), z()],
            }),
        ],
    });
}

fn push_rtc_rules(synth_rules: &mut Vec<RuleStmt>, base: &str, helper: &str) {
    let x = || Term::Var("_rtc_x".to_string());
    let y = || Term::Var("_rtc_y".to_string());
    let z = || Term::Var("_rtc_z".to_string());
    // helper(X, X) :- base(X, _).
    synth_rules.push(RuleStmt {
        head: HeadAtom {
            name: helper.to_string(),
            args: vec![HeadTerm::Term(x()), HeadTerm::Term(x())],
        },
        body: vec![BodyLiteral::Pos(AtomPred {
            name: base.to_string(),
            args: vec![x(), Term::Wildcard],
        })],
    });
    // helper(Y, Y) :- base(_, Y).
    synth_rules.push(RuleStmt {
        head: HeadAtom {
            name: helper.to_string(),
            args: vec![HeadTerm::Term(y()), HeadTerm::Term(y())],
        },
        body: vec![BodyLiteral::Pos(AtomPred {
            name: base.to_string(),
            args: vec![Term::Wildcard, y()],
        })],
    });
    // helper(X, Z) :- helper(X, Y), base(Y, Z).
    synth_rules.push(RuleStmt {
        head: HeadAtom {
            name: helper.to_string(),
            args: vec![HeadTerm::Term(x()), HeadTerm::Term(z())],
        },
        body: vec![
            BodyLiteral::Pos(AtomPred {
                name: helper.to_string(),
                args: vec![x(), y()],
            }),
            BodyLiteral::Pos(AtomPred {
                name: base.to_string(),
                args: vec![y(), z()],
            }),
        ],
    });
}

fn rewrite_body_preds(body: &mut [BodyLiteral], rename: &BTreeMap<String, String>) {
    for lit in body {
        let atom = match lit {
            BodyLiteral::Pos(a) | BodyLiteral::Neg(a) => a,
            BodyLiteral::Cmp { .. } | BodyLiteral::Builtin { .. } => continue,
        };
        if let Some(fresh) = rename.get(&atom.name) {
            atom.name.clone_from(fresh);
        }
    }
}

fn rewrite_program_preds(prog: &mut Program, rename: &BTreeMap<String, String>) {
    for rule in &mut prog.rules {
        rewrite_body_preds(&mut rule.body, rename);
    }
    for query in &mut prog.queries {
        rewrite_body_preds(&mut query.body, rename);
    }
}

fn collect_body_vars(body: &[BodyLiteral]) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    let mut visit = |term: &Term| {
        if let Term::Var(v) = term
            && seen.insert(v.clone())
        {
            out.push(v.clone());
        }
    };
    for lit in body {
        match lit {
            BodyLiteral::Pos(a) | BodyLiteral::Neg(a) => {
                for arg in &a.args {
                    visit(arg);
                }
            }
            BodyLiteral::Cmp { lhs, rhs, .. } => {
                visit(lhs);
                visit(rhs);
            }
            BodyLiteral::Builtin { args, .. } => {
                for arg in args {
                    visit(arg);
                }
            }
        }
    }
    out
}

/// Parse a `GNDQL` source string into a desugared [`Program`].
///
/// Synthesized transitive-closure (`+`/`*`) helper predicates (`<pred>__tc`, `<pred>__rtc`)
/// automatically append numeric suffixes (`_1`, `_2`, ...) whenever needed to avoid colliding
/// with any predicate declared or referenced in `source`.
pub fn parse_program(source: &str) -> Result<Program, QueryError> {
    parse_program_avoiding(source, |_| false)
}

/// Parse a `GNDQL` source string while also avoiding any external reserved relation names
/// (such as pre-populated relations in a [`crate::FactStore`]) when synthesizing `+`/`*` helpers.
pub(crate) fn parse_program_avoiding(
    source: &str,
    is_reserved: impl Fn(&str) -> bool,
) -> Result<Program, QueryError> {
    let tokens = Lexer::new(source).tokenize()?;
    Parser::new(tokens).parse_program(is_reserved)
}
