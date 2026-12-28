//! Portable SMT-LIB2 `(set-logic QF_BV)` / `(set-logic QF_ABV)` formatter and strict identifier escaping.

use core::fmt::Write as _;
use std::collections::BTreeMap;

use gndli_core::{FastSet, new_fast_set};

use crate::error::QueryError;
use crate::smt::{SymArena, SymBinaryOp, SymExpr, SymExprId, SymUnaryOp};

/// Escape `name` as a strictly validated SMT-LIB2 quoted symbol `|...|`.
///
/// Rejects `|`, `\`, NUL, newlines, and non-printable ASCII control characters so
/// attacker-controlled variable names can never break out of symbol quotes or inject
/// SMT-LIB2 commands.
pub fn escape_smt_ident(name: &str) -> Result<String, QueryError> {
    if name.is_empty() {
        return Err(QueryError::SolverError(
            "SMT-LIB2 identifier must not be empty".to_string(),
        ));
    }
    for ch in name.chars() {
        let code = ch as u32;
        if ch == '|' || ch == '\\' || !(0x20..=0x7e).contains(&code) {
            return Err(QueryError::SolverError(format!(
                "invalid character `{}` in SMT-LIB2 identifier",
                ch.escape_default()
            )));
        }
    }
    Ok(format!("|{name}|"))
}

/// Mapping from original variable name to `(escaped_smt_symbol, bit_width)`.
pub type SmtVarMap = BTreeMap<String, (String, u16)>;

/// Encoded SMT-LIB2 `QF_BV` script together with its declared variable map.
pub type EncodedSmt = (String, SmtVarMap);

/// Format a conjunction of constraints into a self-contained SMT-LIB2 `QF_BV` (or `QF_ABV`
/// when any symbolic array node is reachable) script using `(define-fun ...)` / linear
/// topological bindings to prevent exponential DAG expansion.
///
/// Returns `(script, var_to_escaped_name)`.
pub fn encode_smtlib2(
    arena: &SymArena,
    constraints: &[SymExprId],
) -> Result<EncodedSmt, QueryError> {
    let (script, vars, _arrays) = encode_smtlib2_with_arrays(arena, constraints)?;
    Ok((script, vars))
}

/// Mapping from original array variable name to `(escaped_smt_symbol, index_bits, elem_bits)`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) type SmtArrayMap = BTreeMap<String, (String, u16, u16)>;
#[cfg(target_arch = "wasm32")]
type SmtArrayMap = BTreeMap<String, (String, u16, u16)>;

/// Variant of [`encode_smtlib2`] also returning declared `QF_ABV` array variables.
pub(crate) fn encode_smtlib2_with_arrays(
    arena: &SymArena,
    constraints: &[SymExprId],
) -> Result<(String, SmtVarMap, SmtArrayMap), QueryError> {
    // Collect reachable nodes in sorted `SymExprId` order (arena indices are topological!).
    let mut reachable_set: FastSet<SymExprId> = new_fast_set();
    let mut stack: Vec<SymExprId> = constraints.to_vec();
    let mut has_arrays = false;
    while let Some(id) = stack.pop() {
        if !reachable_set.insert(id) {
            continue;
        }
        let node = arena.get(id);
        if matches!(
            node,
            SymExpr::ArrayVar { .. } | SymExpr::Select { .. } | SymExpr::Store { .. }
        ) {
            has_arrays = true;
        }
        node.for_each_child(|c| stack.push(c));
    }
    let mut reachable: Vec<SymExprId> = reachable_set.into_iter().collect();
    reachable.sort_unstable();

    let mut script = String::with_capacity(512 + reachable.len() * 48);
    if has_arrays {
        script.push_str("(set-logic QF_ABV)\n");
    } else {
        script.push_str("(set-logic QF_BV)\n");
    }
    script.push_str("(set-option :produce-models true)\n");

    let mut vars: BTreeMap<String, (String, u16)> = BTreeMap::new();
    let mut arrays: SmtArrayMap = BTreeMap::new();
    for &id in &reachable {
        match arena.get(id) {
            SymExpr::Var { name, bits, .. } => {
                if let Some(&(_, prev_bits)) = vars.get(name) {
                    if prev_bits != *bits {
                        return Err(QueryError::SolverError(format!(
                            "variable `{name}` used with conflicting widths {prev_bits} and {bits}"
                        )));
                    }
                } else {
                    let escaped = escape_smt_ident(name)?;
                    let _w = writeln!(script, "(declare-const {escaped} (_ BitVec {bits}))");
                    vars.insert(name.clone(), (escaped, *bits));
                }
            }
            SymExpr::ArrayVar {
                name,
                index_bits,
                elem_bits,
                ..
            } => {
                if let Some(&(_, pi, pe)) = arrays.get(name) {
                    if pi != *index_bits || pe != *elem_bits {
                        return Err(QueryError::SolverError(format!(
                            "array `{name}` used with conflicting sorts ({pi},{pe}) and ({index_bits},{elem_bits})"
                        )));
                    }
                } else {
                    let escaped = escape_smt_ident(name)?;
                    let _w = writeln!(
                        script,
                        "(declare-const {escaped} (Array (_ BitVec {index_bits}) (_ BitVec {elem_bits})))"
                    );
                    arrays.insert(name.clone(), (escaped, *index_bits, *elem_bits));
                }
            }
            _ => {}
        }
    }

    let mut prefix = "__gndli_n".to_string();
    while vars.keys().any(|k| k.starts_with(&prefix))
        || arrays.keys().any(|k| k.starts_with(&prefix))
    {
        prefix.push('_');
    }

    // Bind every reachable node to a unique `|<prefix><id>|` symbol to keep output strictly O(N).
    for &id in &reachable {
        let node = arena.get(id);
        let sym = node_sym(&prefix, id);
        if let Some((ib, eb)) = node.array_sort() {
            let rhs = match node {
                SymExpr::ArrayVar { name, .. } => arrays[name].0.clone(),
                SymExpr::Store {
                    array,
                    index,
                    value,
                    ..
                } => format!(
                    "(store {} {} {})",
                    node_sym(&prefix, *array),
                    node_sym(&prefix, *index),
                    node_sym(&prefix, *value)
                ),
                _ => {
                    return Err(QueryError::SolverError(
                        "unexpected non-array node with array_sort".to_string(),
                    ));
                }
            };
            let _w = writeln!(
                script,
                "(define-fun {sym} () (Array (_ BitVec {ib}) (_ BitVec {eb})) {rhs})"
            );
            continue;
        }
        let bits = node.bits();
        let rhs = match node {
            SymExpr::Const { bits, val } => fmt_bv(*bits, *val),
            SymExpr::Var { name, .. } => vars[name].0.clone(),
            SymExpr::Select { array, index, .. } => {
                format!(
                    "(select {} {})",
                    node_sym(&prefix, *array),
                    node_sym(&prefix, *index)
                )
            }
            SymExpr::ArrayVar { .. } | SymExpr::Store { .. } => {
                return Err(QueryError::SolverError(
                    "array node handled above".to_string(),
                ));
            }
            SymExpr::Unary { op, arg, .. } => {
                let a = node_sym(&prefix, *arg);
                let ab = arena.bits(*arg);
                match op {
                    SymUnaryOp::Neg => format!("(bvneg {a})"),
                    SymUnaryOp::BitNot => format!("(bvnot {a})"),
                    SymUnaryOp::BoolNot => {
                        format!("(ite (= {a} {}) #b1 #b0)", fmt_bv(ab, 0))
                    }
                }
            }
            SymExpr::Binary { op, lhs, rhs, .. } => {
                let l = node_sym(&prefix, *lhs);
                let r = node_sym(&prefix, *rhs);
                let lb = arena.bits(*lhs);
                let rb = arena.bits(*rhs);
                match op {
                    SymBinaryOp::Add => format!("(bvadd {l} {r})"),
                    SymBinaryOp::Sub => format!("(bvsub {l} {r})"),
                    SymBinaryOp::Mul => format!("(bvmul {l} {r})"),
                    SymBinaryOp::UDiv => format!("(bvudiv {l} {r})"),
                    SymBinaryOp::SDiv => format!("(bvsdiv {l} {r})"),
                    SymBinaryOp::URem => format!("(bvurem {l} {r})"),
                    SymBinaryOp::SRem => format!("(bvsrem {l} {r})"),
                    SymBinaryOp::BitAnd => format!("(bvand {l} {r})"),
                    SymBinaryOp::BitOr => format!("(bvor {l} {r})"),
                    SymBinaryOp::BitXor => format!("(bvxor {l} {r})"),
                    SymBinaryOp::Shl => format!("(bvshl {l} {r})"),
                    SymBinaryOp::LShr => format!("(bvlshr {l} {r})"),
                    SymBinaryOp::AShr => format!("(bvashr {l} {r})"),
                    SymBinaryOp::Eq => format!("(ite (= {l} {r}) #b1 #b0)"),
                    SymBinaryOp::Ne => format!("(ite (distinct {l} {r}) #b1 #b0)"),
                    SymBinaryOp::ULt => format!("(ite (bvult {l} {r}) #b1 #b0)"),
                    SymBinaryOp::ULe => format!("(ite (bvule {l} {r}) #b1 #b0)"),
                    SymBinaryOp::UGt => format!("(ite (bvugt {l} {r}) #b1 #b0)"),
                    SymBinaryOp::UGe => format!("(ite (bvuge {l} {r}) #b1 #b0)"),
                    SymBinaryOp::SLt => format!("(ite (bvslt {l} {r}) #b1 #b0)"),
                    SymBinaryOp::SLe => format!("(ite (bvsle {l} {r}) #b1 #b0)"),
                    SymBinaryOp::SGt => format!("(ite (bvsgt {l} {r}) #b1 #b0)"),
                    SymBinaryOp::SGe => format!("(ite (bvsge {l} {r}) #b1 #b0)"),
                    SymBinaryOp::BoolAnd => format!(
                        "(ite (and (distinct {l} {}) (distinct {r} {})) #b1 #b0)",
                        fmt_bv(lb, 0),
                        fmt_bv(rb, 0)
                    ),
                    SymBinaryOp::BoolOr => format!(
                        "(ite (or (distinct {l} {}) (distinct {r} {})) #b1 #b0)",
                        fmt_bv(lb, 0),
                        fmt_bv(rb, 0)
                    ),
                }
            }
            SymExpr::Extract { lo, bits, src } => {
                let hi = lo + bits - 1;
                format!("((_ extract {hi} {lo}) {})", node_sym(&prefix, *src))
            }
            SymExpr::Concat { hi, lo, .. } => {
                format!(
                    "(concat {} {})",
                    node_sym(&prefix, *hi),
                    node_sym(&prefix, *lo)
                )
            }
            SymExpr::ZExt { bits, src } => {
                let extra = bits.saturating_sub(arena.bits(*src));
                format!("((_ zero_extend {extra}) {})", node_sym(&prefix, *src))
            }
            SymExpr::SExt { bits, src } => {
                let extra = bits.saturating_sub(arena.bits(*src));
                format!("((_ sign_extend {extra}) {})", node_sym(&prefix, *src))
            }
            SymExpr::Ite {
                cond,
                then_val,
                else_val,
                ..
            } => {
                let cb = arena.bits(*cond);
                format!(
                    "(ite (distinct {} {}) {} {})",
                    node_sym(&prefix, *cond),
                    fmt_bv(cb, 0),
                    node_sym(&prefix, *then_val),
                    node_sym(&prefix, *else_val)
                )
            }
        };
        let _w = writeln!(script, "(define-fun {sym} () (_ BitVec {bits}) {rhs})");
    }

    for &cid in constraints {
        let cb = arena.bits(cid);
        let _w = writeln!(
            script,
            "(assert (distinct {} {}))",
            node_sym(&prefix, cid),
            fmt_bv(cb, 0)
        );
    }
    script.push_str("(check-sat)\n");
    if !vars.is_empty() || !arrays.is_empty() {
        script.push_str("(get-model)\n");
    }
    Ok((script, vars, arrays))
}

fn node_sym(prefix: &str, id: SymExprId) -> String {
    format!("|{prefix}{}|", id.0)
}

fn fmt_bv(bits: u16, val: u128) -> String {
    format!("(_ bv{val} {bits})")
}
