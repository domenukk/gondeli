//! Indexed relation storage, selective backtracking join, and aggregation helpers for `GNDQL`.

use core::cmp::Ordering;
use std::collections::BTreeSet;

use gndli_core::{FastMap, FastSet, new_fast_map, new_fast_set};

use crate::ast::{AggOp, AtomPred, BodyLiteral, BuiltinOp, CmpOp, HeadTerm, RuleStmt, Term};
use crate::datalog::QueryBudget;
use crate::error::QueryError;
use crate::value::{Atom, Tuple};

/// Relation backed by a `Vec<Tuple>` plus lazy canonicalized single-column [`FastMap`] indexes.
#[derive(Clone, Debug, Default)]
pub(crate) struct IndexedRel {
    pub(crate) arity: usize,
    pub(crate) rows: Vec<Tuple>,
    pub(crate) seen: FastSet<Tuple>,
    col_indexes: Vec<Option<FastMap<Atom, Vec<usize>>>>,
}

impl IndexedRel {
    pub(crate) fn new(arity: usize) -> Self {
        Self {
            arity,
            rows: Vec::new(),
            seen: new_fast_set(),
            col_indexes: vec![None; arity],
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.rows.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub(crate) fn insert(&mut self, tuple: Tuple) -> bool {
        if !self.seen.insert(tuple.clone()) {
            return false;
        }
        let idx = self.rows.len();
        for (col, atom) in tuple.iter().enumerate() {
            if let Some(Some(map)) = self.col_indexes.get_mut(col) {
                map.entry(atom.canonical_join_key()).or_default().push(idx);
            }
        }
        self.rows.push(tuple);
        true
    }

    fn ensure_col_index(&mut self, col: usize) {
        if col < self.col_indexes.len() && self.col_indexes[col].is_none() {
            let mut map: FastMap<Atom, Vec<usize>> = new_fast_map();
            for (idx, row) in self.rows.iter().enumerate() {
                if let Some(atom) = row.get(col) {
                    map.entry(atom.canonical_join_key()).or_default().push(idx);
                }
            }
            self.col_indexes[col] = Some(map);
        }
    }

    fn lookup_col(&self, col: usize, val: &Atom) -> Option<&[usize]> {
        let map = self.col_indexes.get(col)?.as_ref()?;
        let key = val.canonical_join_key();
        Some(map.get(&key).map_or(&[], Vec::as_slice))
    }

    pub(crate) fn into_set(self) -> BTreeSet<Tuple> {
        self.seen.into_iter().collect()
    }
}

/// Bindings map from variable name to concrete [`Atom`].
pub(crate) type Env = FastMap<String, Atom>;

/// Stateless evaluation facade over [`eval_program`] and [`parse_program`].
#[derive(Clone, Debug)]
enum AggAcc {
    Count(i128),
    Min(Option<Atom>),
    Max(Option<Atom>),
}

impl AggAcc {
    fn new(op: AggOp) -> Self {
        match op {
            AggOp::Count => Self::Count(0),
            AggOp::Min => Self::Min(None),
            AggOp::Max => Self::Max(None),
        }
    }

    fn update(&mut self, val: Option<&Atom>) {
        match self {
            Self::Count(c) => *c = c.saturating_add(1),
            Self::Min(cur) => {
                if let Some(v) = val {
                    let take = cur.as_ref().is_none_or(|c| {
                        v.value_cmp(c).unwrap_or_else(|| v.cmp(c)) == Ordering::Less
                    });
                    if take {
                        *cur = Some(v.clone());
                    }
                }
            }
            Self::Max(cur) => {
                if let Some(v) = val {
                    let take = cur.as_ref().is_none_or(|c| {
                        v.value_cmp(c).unwrap_or_else(|| v.cmp(c)) == Ordering::Greater
                    });
                    if take {
                        *cur = Some(v.clone());
                    }
                }
            }
        }
    }

    fn finalize(self) -> Option<Atom> {
        match self {
            Self::Count(c) => Some(Atom::Int(c)),
            Self::Min(v) | Self::Max(v) => v,
        }
    }
}

pub(crate) fn eval_agg_rule(
    rule: &RuleStmt,
    total: &mut FastMap<String, IndexedRel>,
    _arities: &FastMap<String, usize>,
    budget: &QueryBudget,
) -> Result<Vec<Tuple>, QueryError> {
    let mut agg_ops = Vec::new();
    let mut key_positions = Vec::new();
    for (idx, ht) in rule.head.args.iter().enumerate() {
        match ht {
            HeadTerm::Term(_) => key_positions.push(idx),
            HeadTerm::Agg(a) => agg_ops.push((idx, a.clone())),
        }
    }
    let mut groups: FastMap<Tuple, Vec<AggAcc>> = new_fast_map();
    let max_steps = max_join_steps(budget);
    eval_body(rule.body.as_slice(), None, total, max_steps, &mut |env| {
        let mut key = Vec::with_capacity(key_positions.len());
        for &pos in &key_positions {
            match &rule.head.args[pos] {
                HeadTerm::Term(Term::Lit(a)) => key.push(a.clone()),
                HeadTerm::Term(Term::Var(v)) => key.push(env[v].clone()),
                _ => {}
            }
        }
        if !groups.contains_key(&key) && groups.len() >= budget.max_facts_per_relation {
            return Err(QueryError::BudgetExhausted {
                kind: "max_facts_per_relation".to_string(),
                limit: budget.max_facts_per_relation,
            });
        }
        let accs = groups
            .entry(key)
            .or_insert_with(|| agg_ops.iter().map(|(_, a)| AggAcc::new(a.op)).collect());
        for (acc, (_, expr)) in accs.iter_mut().zip(agg_ops.iter()) {
            let val = expr.var.as_ref().and_then(|v| env.get(v));
            acc.update(val);
        }
        Ok(())
    })?;

    let mut out = Vec::new();
    if groups.is_empty()
        && key_positions.is_empty()
        && agg_ops.iter().all(|(_, a)| a.op == AggOp::Count)
    {
        out.push(vec![Atom::Int(0); agg_ops.len()]);
        return Ok(out);
    }
    for (key, accs) in groups {
        let mut row = vec![Atom::Bool(false); rule.head.args.len()];
        for (&pos, val) in key_positions.iter().zip(key) {
            row[pos] = val;
        }
        let mut valid = true;
        for ((pos, _), acc) in agg_ops.iter().zip(accs) {
            match acc.finalize() {
                Some(v) => row[*pos] = v,
                None => valid = false,
            }
        }
        if valid {
            out.push(row);
        }
    }
    out.sort();
    Ok(out)
}

struct JoinCtx<'a, F> {
    pos_atoms: Vec<(usize, &'a AtomPred)>,
    filters: Vec<&'a BodyLiteral>,
    used: Vec<bool>,
    filter_done: Vec<bool>,
    env: Env,
    delta: Option<(usize, &'a mut IndexedRel)>,
    total: &'a mut FastMap<String, IndexedRel>,
    steps: usize,
    max_steps: usize,
    on_match: &'a mut F,
}

type AppliedFilters = (Vec<usize>, Vec<String>);
type AtomCandidate = (usize, usize, Option<(usize, Atom)>);

impl<F> JoinCtx<'_, F>
where
    F: FnMut(&Env) -> Result<(), QueryError>,
{
    fn resolve_term(&self, term: &Term) -> Option<Atom> {
        match term {
            Term::Lit(a) => Some(a.clone()),
            Term::Var(v) => self.env.get(v).cloned(),
            Term::Wildcard => None,
        }
    }

    fn apply_ready_filters(&mut self) -> Result<Option<AppliedFilters>, QueryError> {
        let mut newly_done = Vec::new();
        let mut newly_bound = Vec::new();
        loop {
            let mut progress = false;
            for idx in 0..self.filters.len() {
                if self.filter_done[idx] {
                    continue;
                }
                match self.filters[idx] {
                    BodyLiteral::Cmp { op, lhs, rhs } => {
                        let (Some(lv), Some(rv)) = (self.resolve_term(lhs), self.resolve_term(rhs))
                        else {
                            continue;
                        };
                        if !eval_cmp(*op, &lv, &rv) {
                            self.undo_filters(&newly_done, &newly_bound);
                            return Ok(None);
                        }
                        self.filter_done[idx] = true;
                        newly_done.push(idx);
                        progress = true;
                    }
                    BodyLiteral::Builtin { op, args, negated } => {
                        if *op == BuiltinOp::StrLen
                            && !*negated
                            && let Some(sv) = self.resolve_term(&args[0])
                        {
                            let Some(s) = sv.as_str() else {
                                self.undo_filters(&newly_done, &newly_bound);
                                return Ok(None);
                            };
                            let len_atom = Atom::Int(s.len() as i128);
                            match &args[1] {
                                Term::Var(v) if !self.env.contains_key(v) => {
                                    self.env.insert(v.clone(), len_atom);
                                    newly_bound.push(v.clone());
                                }
                                Term::Wildcard => {}
                                other => {
                                    if let Some(rv) = self.resolve_term(other)
                                        && !len_atom.value_eq(&rv)
                                    {
                                        self.undo_filters(&newly_done, &newly_bound);
                                        return Ok(None);
                                    }
                                }
                            }
                            self.filter_done[idx] = true;
                            newly_done.push(idx);
                            progress = true;
                            continue;
                        }
                        let mut resolved = Vec::with_capacity(args.len());
                        let mut all_ready = true;
                        for a in args {
                            match self.resolve_term(a) {
                                Some(v) => resolved.push(v),
                                None => {
                                    all_ready = false;
                                    break;
                                }
                            }
                        }
                        if !all_ready {
                            continue;
                        }
                        let matched = eval_builtin(*op, &resolved);
                        let ok = if *negated { !matched } else { matched };
                        if !ok {
                            self.undo_filters(&newly_done, &newly_bound);
                            return Ok(None);
                        }
                        self.filter_done[idx] = true;
                        newly_done.push(idx);
                        progress = true;
                    }
                    BodyLiteral::Neg(atom) => {
                        let all_ready = atom.args.iter().all(|t| {
                            matches!(t, Term::Wildcard | Term::Lit(_))
                                || matches!(t, Term::Var(v) if self.env.contains_key(v))
                        });
                        if !all_ready {
                            continue;
                        }
                        if self.neg_atom_matches(atom) {
                            self.undo_filters(&newly_done, &newly_bound);
                            return Ok(None);
                        }
                        self.filter_done[idx] = true;
                        newly_done.push(idx);
                        progress = true;
                    }
                    BodyLiteral::Pos(_) => {
                        self.filter_done[idx] = true;
                        newly_done.push(idx);
                    }
                }
            }
            if !progress {
                break;
            }
        }
        Ok(Some((newly_done, newly_bound)))
    }

    fn undo_filters(&mut self, done: &[usize], bound: &[String]) {
        for &i in done {
            self.filter_done[i] = false;
        }
        for v in bound {
            self.env.remove(v);
        }
    }

    fn neg_atom_matches(&mut self, atom: &AtomPred) -> bool {
        let bound_cols: Vec<(usize, Atom)> = atom
            .args
            .iter()
            .enumerate()
            .filter_map(|(c, t)| self.resolve_term(t).map(|v| (c, v)))
            .collect();
        let Some(rel) = self.total.get_mut(&atom.name) else {
            return false;
        };
        if rel.is_empty() {
            return false;
        }
        if bound_cols.is_empty() {
            return true;
        }
        // Build index on the first bound column and pick the smallest bucket.
        let mut best_col: Option<(usize, usize)> = None;
        for (idx, (col, val)) in bound_cols.iter().enumerate() {
            rel.ensure_col_index(*col);
            let count = rel.lookup_col(*col, val).map_or(0, |s| s.len());
            if count == 0 {
                return false;
            }
            if best_col.is_none_or(|(_, bc)| count < bc) {
                best_col = Some((idx, count));
            }
        }
        let (best_idx, _) = best_col.expect("bound_cols is non-empty");
        let (sel_col, ref sel_val) = bound_cols[best_idx];
        let Some(candidates) = rel.lookup_col(sel_col, sel_val) else {
            return false;
        };
        candidates.iter().any(|&row_idx| {
            let row = &rel.rows[row_idx];
            bound_cols.iter().all(|(c, v)| row[*c].value_eq(v))
        })
    }

    fn pick_next_atom(&mut self) -> Option<(usize, Option<(usize, Atom)>)> {
        let mut best: Option<AtomCandidate> = None;
        for i in 0..self.pos_atoms.len() {
            if self.used[i] {
                continue;
            }
            let (body_idx, atom) = self.pos_atoms[i];
            let bound_cols: Vec<(usize, Atom)> = atom
                .args
                .iter()
                .enumerate()
                .filter_map(|(c, t)| self.resolve_term(t).map(|v| (c, v)))
                .collect();
            let is_delta = self.delta.as_ref().is_some_and(|(di, _)| *di == body_idx);
            let rel_opt = if is_delta {
                self.delta.as_mut().map(|(_, r)| &mut **r)
            } else {
                self.total.get_mut(&atom.name)
            };
            let Some(rel) = rel_opt else {
                return Some((i, None));
            };
            let mut est = rel.len();
            let mut chosen_col: Option<(usize, Atom)> = None;
            for (col, val) in &bound_cols {
                rel.ensure_col_index(*col);
                let cnt = rel.lookup_col(*col, val).map_or(0, |s| s.len());
                if cnt < est {
                    est = cnt;
                    chosen_col = Some((*col, val.clone()));
                }
                if est == 0 {
                    return Some((i, chosen_col));
                }
            }
            if best.as_ref().is_none_or(|b| est < b.1) {
                best = Some((i, est, chosen_col));
            }
        }
        best.map(|(i, _, col)| (i, col))
    }

    fn step(&mut self) -> Result<(), QueryError> {
        self.steps += 1;
        if self.steps > self.max_steps {
            return Err(QueryError::BudgetExhausted {
                kind: "max_join_steps".to_string(),
                limit: self.max_steps,
            });
        }
        let Some((done_filters, bound_filters)) = self.apply_ready_filters()? else {
            return Ok(());
        };
        let next = self.pick_next_atom();
        let result = match next {
            None => (self.on_match)(&self.env),
            Some((pos_i, index_col)) => {
                let (body_idx, atom) = self.pos_atoms[pos_i];
                let is_delta = self.delta.as_ref().is_some_and(|(di, _)| *di == body_idx);
                let candidate_indices: Vec<usize> = {
                    let rel_opt = if is_delta {
                        self.delta.as_ref().map(|(_, r)| &**r)
                    } else {
                        self.total.get(&atom.name)
                    };
                    match rel_opt {
                        None => Vec::new(),
                        Some(rel) => match &index_col {
                            Some((col, val)) => rel
                                .lookup_col(*col, val)
                                .map_or_else(Vec::new, |s| s.to_vec()),
                            None => (0..rel.len()).collect(),
                        },
                    }
                };
                self.used[pos_i] = true;
                let mut inner_res = Ok(());
                let mut local_bound: Vec<String> = Vec::new();
                for row_idx in candidate_indices {
                    let row = {
                        let rel = if is_delta {
                            &*self.delta.as_ref().expect("delta present").1
                        } else {
                            &self.total[&atom.name]
                        };
                        rel.rows[row_idx].clone()
                    };
                    if row.len() != atom.args.len() {
                        continue;
                    }
                    local_bound.clear();
                    let mut matched = true;
                    for (arg, val) in atom.args.iter().zip(row.iter()) {
                        match arg {
                            Term::Wildcard => {}
                            Term::Lit(lit) => {
                                if !val.value_eq(lit) {
                                    matched = false;
                                    break;
                                }
                            }
                            Term::Var(v) => {
                                if let Some(existing) = self.env.get(v) {
                                    if !existing.value_eq(val) {
                                        matched = false;
                                        break;
                                    }
                                } else {
                                    self.env.insert(v.clone(), val.clone());
                                    local_bound.push(v.clone());
                                }
                            }
                        }
                    }
                    if matched && let Err(e) = self.step() {
                        for v in &local_bound {
                            self.env.remove(v);
                        }
                        inner_res = Err(e);
                        break;
                    }
                    for v in &local_bound {
                        self.env.remove(v);
                    }
                }
                self.used[pos_i] = false;
                inner_res
            }
        };
        self.undo_filters(&done_filters, &bound_filters);
        result
    }
}

fn eval_cmp(op: CmpOp, lhs: &Atom, rhs: &Atom) -> bool {
    let Some(ord) = lhs.value_cmp(rhs) else {
        return matches!(op, CmpOp::Ne);
    };
    match op {
        CmpOp::Eq => ord == Ordering::Equal,
        CmpOp::Ne => ord != Ordering::Equal,
        CmpOp::Lt => ord == Ordering::Less,
        CmpOp::Le => ord != Ordering::Greater,
        CmpOp::Gt => ord == Ordering::Greater,
        CmpOp::Ge => ord != Ordering::Less,
    }
}

fn eval_builtin(op: BuiltinOp, args: &[Atom]) -> bool {
    match op {
        BuiltinOp::Contains => args
            .first()
            .and_then(Atom::as_str)
            .zip(args.get(1).and_then(Atom::as_str))
            .is_some_and(|(s, sub)| s.contains(sub)),
        BuiltinOp::StartsWith => args
            .first()
            .and_then(Atom::as_str)
            .zip(args.get(1).and_then(Atom::as_str))
            .is_some_and(|(s, pre)| s.starts_with(pre)),
        BuiltinOp::EndsWith => args
            .first()
            .and_then(Atom::as_str)
            .zip(args.get(1).and_then(Atom::as_str))
            .is_some_and(|(s, suf)| s.ends_with(suf)),
        BuiltinOp::MatchesAny => args
            .first()
            .and_then(Atom::as_str)
            .zip(args.get(1).and_then(Atom::as_str))
            .is_some_and(|(s, pat)| pat.split('|').any(|alt| !alt.is_empty() && s == alt)),
        BuiltinOp::BitAndNz => args
            .first()
            .and_then(Atom::as_u128)
            .zip(args.get(1).and_then(Atom::as_u128))
            .is_some_and(|(a, m)| (a & m) != 0),
        BuiltinOp::StrLen => args
            .first()
            .and_then(Atom::as_str)
            .zip(args.get(1).and_then(Atom::as_u128))
            .is_some_and(|(s, n)| (s.len() as u128) == n),
    }
}

/// Compute the conservative cap on intermediate backtracking join steps from `budget`.
pub(crate) fn max_join_steps(budget: &QueryBudget) -> usize {
    budget
        .max_total_facts
        .saturating_mul(4)
        .clamp(10_000, 2_000_000)
}

/// Evaluate a conjunction of body literals, invoking `on_match` for every valid variable binding.
///
/// If `delta_override` is `Some((body_idx, delta_rel))`, the positive atom at `body_idx` reads
/// strictly from `delta_rel` (semi-naive evaluation).
pub(crate) fn eval_body<F>(
    body: &[BodyLiteral],
    delta_override: Option<(usize, &mut IndexedRel)>,
    total: &mut FastMap<String, IndexedRel>,
    max_steps: usize,
    on_match: &mut F,
) -> Result<(), QueryError>
where
    F: FnMut(&Env) -> Result<(), QueryError>,
{
    let mut pos_atoms: Vec<(usize, &AtomPred)> = Vec::new();
    let mut filters: Vec<&BodyLiteral> = Vec::new();
    for (idx, lit) in body.iter().enumerate() {
        match lit {
            BodyLiteral::Pos(a) => pos_atoms.push((idx, a)),
            other => filters.push(other),
        }
    }
    for &(idx, atom) in &pos_atoms {
        let is_empty = if let Some((d_idx, ref d_rel)) = delta_override
            && idx == d_idx
        {
            d_rel.is_empty()
        } else {
            total.get(&atom.name).is_none_or(IndexedRel::is_empty)
        };
        if is_empty {
            return Ok(());
        }
    }

    let pos_len = pos_atoms.len();
    let flt_len = filters.len();
    let mut ctx = JoinCtx {
        pos_atoms,
        filters,
        used: vec![false; pos_len],
        filter_done: vec![false; flt_len],
        env: new_fast_map(),
        delta: delta_override,
        total,
        steps: 0,
        max_steps,
        on_match,
    };
    ctx.step()
}
