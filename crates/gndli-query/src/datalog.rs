//! Stratified semi-naive bottom-up Datalog engine for `GNDQL`.
//!
//! - Strict range-restriction (safety) checking rejecting unbound variables.
//! - Tarjan SCC stratification rejecting negative and aggregation cycles with the exact cycle.
//! - Semi-naive fixpoint evaluation with lazy per-column [`FastMap`] join indexing.
//! - Hard resource caps ([`QueryBudget`]) enforced on every inserted tuple to prevent OOM/DoS.
//! - 100% deterministic (deterministic `FastMap`/`FastSet` internally; `BTreeMap`/`BTreeSet`
//!   and canonical sorting at [`FactStore`], output, and digest boundaries).

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{FastMap, FastSet, RevisionId, new_fast_map, new_fast_set};
use serde::{Deserialize, Serialize};

use crate::ast::{
    BodyLiteral, BuiltinOp, HeadTerm, OrderBy, Program, QueryStmt, RuleStmt, SortDir, Term,
};
use crate::cpg::{LAZY_CPG_ARITY, LazyCpgNeeds, is_lazy_cpg_relation, materialize_lazy_cpg_facts};
use crate::datalog_join::{Env, IndexedRel, eval_agg_rule, eval_body, max_join_steps};
use crate::error::QueryError;
use crate::parser::parse_program_avoiding;
use crate::value::Tuple;

/// Hard resource caps protecting `GNDQL` evaluation against blowup and non-termination.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryBudget {
    /// Maximum tuples allowed inside any single relation (default `100_000`).
    pub max_facts_per_relation: usize,
    /// Maximum total tuples across all relations (default `500_000`).
    pub max_total_facts: usize,
    /// Maximum semi-naive fixpoint iterations per recursive stratum (default `1_000`).
    pub max_iterations: usize,
    /// Maximum rows returned by a single query without a smaller `limit` (default `10_000`).
    pub max_results: usize,
}

impl Default for QueryBudget {
    fn default() -> Self {
        Self {
            max_facts_per_relation: 100_000,
            max_total_facts: 500_000,
            max_iterations: 1_000,
            max_results: 10_000,
        }
    }
}

/// Deterministic, revision-keyed collection of materialized `GNDQL` relations.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FactStore {
    revision: RevisionId,
    relations: BTreeMap<String, BTreeSet<Tuple>>,
}

impl FactStore {
    /// Create an empty [`FactStore`] pinned to `revision`.
    #[must_use]
    pub fn new(revision: RevisionId) -> Self {
        Self {
            revision,
            relations: BTreeMap::new(),
        }
    }

    pub(crate) const fn from_parts(
        revision: RevisionId,
        relations: BTreeMap<String, BTreeSet<Tuple>>,
    ) -> Self {
        Self {
            revision,
            relations,
        }
    }

    /// Return the [`RevisionId`] associated with this fact store.
    #[must_use]
    pub const fn revision(&self) -> RevisionId {
        self.revision
    }

    /// Insert a single tuple into `relation`. Returns `true` if the tuple was newly added.
    pub fn insert_fact(&mut self, relation: impl Into<String>, tuple: Tuple) -> bool {
        self.relations
            .entry(relation.into())
            .or_default()
            .insert(tuple)
    }

    /// Borrow all tuples in `relation`, if present.
    #[must_use]
    pub fn relation(&self, name: &str) -> Option<&BTreeSet<Tuple>> {
        self.relations.get(name)
    }

    /// Borrow the underlying deterministic map of relation names to tuple sets.
    #[must_use]
    pub const fn relations(&self) -> &BTreeMap<String, BTreeSet<Tuple>> {
        &self.relations
    }

    /// Return the total number of tuples stored across all relations.
    #[must_use]
    pub fn len(&self) -> usize {
        self.relations.values().map(BTreeSet::len).sum()
    }

    /// Return `true` when the store contains zero tuples.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.relations.values().all(BTreeSet::is_empty)
    }

    /// Compute a canonical, deterministic 256-bit BLAKE3 digest of this store and its revision.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"gndli-query::FactStore::v1\0");
        hasher.update(&self.revision.seq.to_le_bytes());
        hasher.update(&self.revision.digest);
        hasher.update(&(self.relations.len() as u64).to_le_bytes());
        for (name, tuples) in &self.relations {
            if tuples.is_empty() {
                continue;
            }
            hasher.update(&(name.len() as u64).to_le_bytes());
            hasher.update(name.as_bytes());
            hasher.update(&(tuples.len() as u64).to_le_bytes());
            for tuple in tuples {
                match postcard::to_allocvec(tuple) {
                    Ok(bytes) => {
                        hasher.update(&(bytes.len() as u64).to_le_bytes());
                        hasher.update(&bytes);
                    }
                    Err(err) => {
                        hasher.update(b"ERR:");
                        hasher.update(err.to_string().as_bytes());
                    }
                }
            }
        }
        *hasher.finalize().as_bytes()
    }
}

/// Result rows emitted by a single `select` or `?-` query.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryResult {
    /// Output column variable names.
    pub columns: Vec<String>,
    /// Deterministic ordered result rows.
    pub rows: Vec<Tuple>,
}

/// Aggregate report returned after evaluating a `GNDQL` [`Program`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalReport {
    /// Results for every query in program order.
    pub results: Vec<QueryResult>,
    /// Total semi-naive fixpoint iterations executed across all strata.
    pub iterations: usize,
    /// Number of newly derived tuples added to the store.
    pub facts_derived: usize,
    /// Number of computed strata (SCCs).
    pub strata: usize,
}

/// Stateless evaluation facade over [`eval_program`] and [`crate::parser::parse_program`].
#[derive(Clone, Copy, Debug, Default)]
pub struct DatalogEngine {
    budget: QueryBudget,
}

impl DatalogEngine {
    /// Construct an engine enforcing `budget`.
    #[must_use]
    pub const fn new(budget: QueryBudget) -> Self {
        Self { budget }
    }

    /// Borrow the active [`QueryBudget`].
    #[must_use]
    pub const fn budget(&self) -> &QueryBudget {
        &self.budget
    }

    /// Parse and evaluate `source` on top of `base`, returning the updated [`FactStore`] and report.
    pub fn run(
        &self,
        base: &FactStore,
        source: &str,
    ) -> Result<(FactStore, EvalReport), QueryError> {
        let program = parse_program_avoiding(source, |name| {
            base.relation(name).is_some() || is_lazy_cpg_relation(name)
        })?;
        eval_program(base, &program, &self.budget)
    }
}

/// Parse and evaluate a `GNDQL` source string against `base`, returning only the query results.
pub fn run_query(
    base: &FactStore,
    source: &str,
    budget: &QueryBudget,
) -> Result<Vec<QueryResult>, QueryError> {
    let program = parse_program_avoiding(source, |name| {
        base.relation(name).is_some() || is_lazy_cpg_relation(name)
    })?;
    let (_store, report) = eval_program(base, &program, budget)?;
    Ok(report.results)
}

/// Evaluate a parsed `GNDQL` [`Program`] on top of `base` with strict safety, stratification,
/// and resource-budget enforcement.
pub fn eval_program(
    base: &FactStore,
    program: &Program,
    budget: &QueryBudget,
) -> Result<(FactStore, EvalReport), QueryError> {
    // 1. Validate arity consistency across base facts, program facts, rules, and queries.
    let lazy_cpg = LazyCpgNeeds::detect(base, program);
    let mut arities = check_arities(base, program)?;
    if lazy_cpg.any() && (arities.get("block") == Some(&4) || arities.get("cfg_edge") == Some(&4)) {
        for name in lazy_cpg.requested_names() {
            record_arity(&mut arities, name, LAZY_CPG_ARITY)?;
        }
    }

    // 2. Validate range-restriction (safety) on every rule and query.
    for rule in &program.rules {
        check_rule_safety(rule)?;
    }
    for query in &program.queries {
        check_query_safety(query)?;
    }

    // 3. Stratify predicates via Tarjan SCC (rejecting negative/aggregation cycles).
    let strata = stratify_rules(&program.rules)?;
    let num_strata = strata.len();

    // 4. Load base facts and program facts into indexed relations.
    let mut total: FastMap<String, IndexedRel> = new_fast_map();
    let mut total_facts = 0usize;
    for (name, tuples) in base.relations() {
        let arity = arities.get(name).copied().unwrap_or(0);
        let rel = total
            .entry(name.clone())
            .or_insert_with(|| IndexedRel::new(arity));
        for t in tuples {
            if rel.insert(t.clone()) {
                total_facts += 1;
                check_fact_budget(rel.len(), total_facts, budget)?;
            }
        }
    }
    let mut facts_derived = 0usize;
    for fact in &program.facts {
        let rel = total
            .entry(fact.name.clone())
            .or_insert_with(|| IndexedRel::new(fact.args.len()));
        if rel.insert(fact.args.clone()) {
            total_facts += 1;
            facts_derived += 1;
            check_fact_budget(rel.len(), total_facts, budget)?;
        }
    }

    // 4b. Lazily materialize `postdom` / `controls` / `unguarded_by` only when referenced.
    if lazy_cpg.any() {
        materialize_lazy_cpg_facts(
            &lazy_cpg,
            &mut total,
            &mut total_facts,
            &mut facts_derived,
            budget,
        )?;
    }

    // Group rules by head predicate.
    let mut rules_by_head: FastMap<String, Vec<&RuleStmt>> = new_fast_map();
    for rule in &program.rules {
        rules_by_head
            .entry(rule.head.name.clone())
            .or_default()
            .push(rule);
    }

    // 5. Evaluate strata in topological order (dependencies strictly before dependents).
    let mut iterations = 0usize;
    for scc in &strata {
        let scc_set: FastSet<&str> = scc.iter().map(String::as_str).collect();
        let mut non_rec = Vec::new();
        let mut rec = Vec::new();
        let mut agg_rules = Vec::new();
        for pred in scc {
            if let Some(list) = rules_by_head.get(pred) {
                for &rule in list {
                    if rule.head.has_aggregation() {
                        agg_rules.push(rule);
                    } else if rule_depends_on_scc(rule, &scc_set) {
                        rec.push(rule);
                    } else {
                        non_rec.push(rule);
                    }
                }
            }
        }

        // 5a. Aggregation rules (all body predicates are strictly lower stratum).
        for rule in agg_rules {
            let produced = eval_agg_rule(rule, &mut total, &arities, budget)?;
            for tuple in produced {
                let rel = total
                    .entry(rule.head.name.clone())
                    .or_insert_with(|| IndexedRel::new(tuple.len()));
                if rel.insert(tuple) {
                    total_facts += 1;
                    facts_derived += 1;
                    check_fact_budget(rel.len(), total_facts, budget)?;
                }
            }
        }

        // 5b. Non-recursive rules (also seeds delta when this SCC has recursive rules).
        let mut delta: FastMap<String, IndexedRel> = new_fast_map();
        let mut staged: Vec<(String, Tuple)> = Vec::new();
        for rule in &non_rec {
            let head_arity = rule.head.args.len();
            let head_name = rule.head.name.clone();
            let mut local_count = total.get(&head_name).map_or(0, IndexedRel::len);
            let mut local_total = total_facts;
            let mut local_seen: FastSet<Tuple> = new_fast_set();
            let existing_seen = total
                .get(&head_name)
                .filter(|r| !r.is_empty())
                .map(|r| r.seen.clone());
            let step_cap = max_join_steps(budget);
            eval_body(
                rule.body.as_slice(),
                None,
                &mut total,
                step_cap,
                &mut |env| {
                    let tuple = instantiate_head(rule, env);
                    let already = existing_seen.as_ref().is_some_and(|s| s.contains(&tuple));
                    if !already && local_seen.insert(tuple.clone()) {
                        local_count += 1;
                        local_total += 1;
                        check_fact_budget(local_count, local_total, budget)?;
                        if !rec.is_empty() {
                            delta
                                .entry(head_name.clone())
                                .or_insert_with(|| IndexedRel::new(head_arity))
                                .insert(tuple.clone());
                        }
                        staged.push((head_name.clone(), tuple));
                    }
                    Ok(())
                },
            )?;
            // Commit staged tuples immediately so later rules in the same SCC see them.
            for (name, tuple) in staged.drain(..) {
                let rel = total
                    .entry(name)
                    .or_insert_with(|| IndexedRel::new(head_arity));
                if rel.insert(tuple) {
                    total_facts += 1;
                    facts_derived += 1;
                }
            }
        }

        // Seed delta with any pre-existing facts in the SCC if recursive rules exist (e.g.
        // when facts for a recursive predicate were inserted directly into `FactStore`).
        if !rec.is_empty() {
            for pred in scc {
                if let Some(rel) = total.get(pred)
                    && !rel.is_empty()
                {
                    let d = delta
                        .entry(pred.clone())
                        .or_insert_with(|| IndexedRel::new(rel.arity));
                    for row in &rel.rows {
                        let _ins = d.insert(row.clone());
                    }
                }
            }
        }

        // 5c. Semi-naive fixpoint loop for recursive rules in this SCC.
        while !rec.is_empty() && delta.values().any(|r| !r.is_empty()) {
            iterations += 1;
            if iterations > budget.max_iterations {
                return Err(QueryError::BudgetExhausted {
                    kind: "max_iterations".to_string(),
                    limit: budget.max_iterations,
                });
            }
            let mut next_delta: FastMap<String, IndexedRel> = new_fast_map();
            let mut round_total = total_facts;
            let mut round_per_rel: FastMap<String, usize> = new_fast_map();
            for pred in scc {
                round_per_rel.insert(pred.clone(), total.get(pred).map_or(0, IndexedRel::len));
            }
            for &rule in &rec {
                let head_name = &rule.head.name;
                let head_arity = rule.head.args.len();
                let pos_indices: Vec<(usize, String)> = rule
                    .body
                    .iter()
                    .enumerate()
                    .filter_map(|(i, lit)| match lit {
                        BodyLiteral::Pos(a) if scc_set.contains(a.name.as_str()) => {
                            Some((i, a.name.clone()))
                        }
                        _ => None,
                    })
                    .collect();

                for (delta_pos, pred_name) in pos_indices {
                    let Some(delta_rel) = delta.get_mut(&pred_name) else {
                        continue;
                    };
                    if delta_rel.is_empty() {
                        continue;
                    }
                    let existing_seen = total
                        .get(head_name)
                        .filter(|r| !r.is_empty())
                        .map(|r| r.seen.clone());
                    let mut newly_added: Vec<Tuple> = Vec::new();
                    let mut batch_seen: FastSet<Tuple> = new_fast_set();
                    let mut cur_rel_len = round_per_rel.get(head_name).copied().unwrap_or(0);
                    let mut cur_total = round_total;
                    let already_in_next = next_delta
                        .get(head_name)
                        .filter(|r| !r.is_empty())
                        .map(|r| r.seen.clone());
                    let step_cap = max_join_steps(budget);
                    // Swap delta_rel out temporarily so we can pass `&mut total` freely.
                    let mut d_owned = std::mem::take(delta_rel);
                    eval_body(
                        rule.body.as_slice(),
                        Some((delta_pos, &mut d_owned)),
                        &mut total,
                        step_cap,
                        &mut |env| {
                            let tuple = instantiate_head(rule, env);
                            let in_total =
                                existing_seen.as_ref().is_some_and(|s| s.contains(&tuple));
                            let in_next =
                                already_in_next.as_ref().is_some_and(|s| s.contains(&tuple));
                            if !in_total && !in_next && batch_seen.insert(tuple.clone()) {
                                cur_rel_len += 1;
                                cur_total += 1;
                                check_fact_budget(cur_rel_len, cur_total, budget)?;
                                newly_added.push(tuple);
                            }
                            Ok(())
                        },
                    )?;
                    if let Some(slot) = delta.get_mut(&pred_name) {
                        *slot = d_owned;
                    }
                    if !newly_added.is_empty() {
                        let nd = next_delta
                            .entry(head_name.clone())
                            .or_insert_with(|| IndexedRel::new(head_arity));
                        for t in newly_added {
                            if nd.insert(t) {
                                round_total += 1;
                                let cnt = round_per_rel.entry(head_name.clone()).or_insert(0);
                                *cnt += 1;
                            }
                        }
                    }
                }
            }
            // Commit `next_delta` into `total`.
            for (name, drel) in &next_delta {
                let rel = total
                    .entry(name.clone())
                    .or_insert_with(|| IndexedRel::new(drel.arity));
                for t in &drel.rows {
                    if rel.insert(t.clone()) {
                        total_facts += 1;
                        facts_derived += 1;
                        check_fact_budget(rel.len(), total_facts, budget)?;
                    }
                }
            }
            delta = next_delta;
        }
    }

    // 6. Execute top-level queries.
    let mut results = Vec::with_capacity(program.queries.len());
    for query in &program.queries {
        results.push(eval_query(query, &mut total, budget)?);
    }

    let mut out_store = FactStore::new(base.revision());
    for (name, rel) in total {
        let set = rel.into_set();
        if !set.is_empty() {
            out_store.relations.insert(name, set);
        }
    }

    Ok((
        out_store,
        EvalReport {
            results,
            iterations,
            facts_derived,
            strata: num_strata,
        },
    ))
}

fn check_fact_budget(
    rel_len: usize,
    total_facts: usize,
    budget: &QueryBudget,
) -> Result<(), QueryError> {
    if rel_len > budget.max_facts_per_relation {
        return Err(QueryError::BudgetExhausted {
            kind: "max_facts_per_relation".to_string(),
            limit: budget.max_facts_per_relation,
        });
    }
    if total_facts > budget.max_total_facts {
        return Err(QueryError::BudgetExhausted {
            kind: "max_total_facts".to_string(),
            limit: budget.max_total_facts,
        });
    }
    Ok(())
}

fn record_arity(
    arities: &mut FastMap<String, usize>,
    name: &str,
    actual: usize,
) -> Result<(), QueryError> {
    if let Some(&expected) = arities.get(name) {
        if expected != actual {
            return Err(QueryError::ArityMismatch {
                relation: name.to_string(),
                expected,
                actual,
            });
        }
    } else {
        arities.insert(name.to_string(), actual);
    }
    Ok(())
}

fn check_arities(
    base: &FactStore,
    program: &Program,
) -> Result<FastMap<String, usize>, QueryError> {
    let mut arities = new_fast_map();
    for (name, tuples) in base.relations() {
        for t in tuples {
            record_arity(&mut arities, name, t.len())?;
        }
    }
    for fact in &program.facts {
        record_arity(&mut arities, &fact.name, fact.args.len())?;
    }
    for rule in &program.rules {
        record_arity(&mut arities, &rule.head.name, rule.head.args.len())?;
        for lit in &rule.body {
            if let BodyLiteral::Pos(a) | BodyLiteral::Neg(a) = lit {
                record_arity(&mut arities, &a.name, a.args.len())?;
            }
        }
    }
    for query in &program.queries {
        for lit in &query.body {
            if let BodyLiteral::Pos(a) | BodyLiteral::Neg(a) = lit {
                record_arity(&mut arities, &a.name, a.args.len())?;
            }
        }
    }
    Ok(arities)
}

fn collect_bound_vars(body: &[BodyLiteral]) -> FastSet<String> {
    let mut bound = new_fast_set();
    for lit in body {
        if let BodyLiteral::Pos(a) = lit {
            for arg in &a.args {
                if let Term::Var(v) = arg {
                    bound.insert(v.clone());
                }
            }
        }
    }
    // `str_len(S, N)` (non-negated) can bind `N` once `S` is bound (or literal).
    let mut changed = true;
    while changed {
        changed = false;
        for lit in body {
            if let BodyLiteral::Builtin {
                op: BuiltinOp::StrLen,
                args,
                negated: false,
            } = lit
                && let (Some(src), Some(Term::Var(dst))) = (args.first(), args.get(1))
                && term_is_bound(src, &bound)
                && bound.insert(dst.clone())
            {
                changed = true;
            }
        }
    }
    bound
}

fn term_is_bound(term: &Term, bound: &FastSet<String>) -> bool {
    match term {
        Term::Lit(_) | Term::Wildcard => true,
        Term::Var(v) => bound.contains(v),
    }
}

fn check_body_safety(rule_name: &str, body: &[BodyLiteral]) -> Result<FastSet<String>, QueryError> {
    let bound = collect_bound_vars(body);
    for lit in body {
        match lit {
            BodyLiteral::Pos(_) => {}
            BodyLiteral::Neg(a) => {
                for arg in &a.args {
                    if let Term::Var(v) = arg
                        && !bound.contains(v)
                    {
                        return Err(QueryError::UnsafeVariable {
                            rule: rule_name.to_string(),
                            var: v.clone(),
                        });
                    }
                }
            }
            BodyLiteral::Cmp { lhs, rhs, .. } => {
                for term in [lhs, rhs] {
                    if let Term::Var(v) = term
                        && !bound.contains(v)
                    {
                        return Err(QueryError::UnsafeVariable {
                            rule: rule_name.to_string(),
                            var: v.clone(),
                        });
                    }
                    if matches!(term, Term::Wildcard) {
                        return Err(QueryError::UnsafeVariable {
                            rule: rule_name.to_string(),
                            var: "_".to_string(),
                        });
                    }
                }
            }
            BodyLiteral::Builtin { args, .. } => {
                for term in args {
                    if let Term::Var(v) = term
                        && !bound.contains(v)
                    {
                        return Err(QueryError::UnsafeVariable {
                            rule: rule_name.to_string(),
                            var: v.clone(),
                        });
                    }
                }
            }
        }
    }
    Ok(bound)
}

fn check_rule_safety(rule: &RuleStmt) -> Result<(), QueryError> {
    let bound = check_body_safety(&rule.head.name, &rule.body)?;
    for ht in &rule.head.args {
        match ht {
            HeadTerm::Term(Term::Var(v)) => {
                if !bound.contains(v) {
                    return Err(QueryError::UnsafeVariable {
                        rule: rule.head.name.clone(),
                        var: v.clone(),
                    });
                }
            }
            HeadTerm::Term(Term::Wildcard) => {
                return Err(QueryError::UnsafeVariable {
                    rule: rule.head.name.clone(),
                    var: "_".to_string(),
                });
            }
            HeadTerm::Term(Term::Lit(_)) => {}
            HeadTerm::Agg(agg) => {
                if let Some(ref v) = agg.var
                    && !bound.contains(v)
                {
                    return Err(QueryError::UnsafeVariable {
                        rule: rule.head.name.clone(),
                        var: v.clone(),
                    });
                }
            }
        }
    }
    Ok(())
}

fn check_query_safety(query: &QueryStmt) -> Result<(), QueryError> {
    let bound = check_body_safety("query", &query.body)?;
    for v in &query.select {
        if !bound.contains(v) {
            return Err(QueryError::UnsafeVariable {
                rule: "query".to_string(),
                var: v.clone(),
            });
        }
    }
    if let Some(ref ob) = query.order_by
        && !query.select.contains(&ob.var)
    {
        return Err(QueryError::UnsafeVariable {
            rule: "query".to_string(),
            var: ob.var.clone(),
        });
    }
    Ok(())
}

fn stratify_rules(rules: &[RuleStmt]) -> Result<Vec<Vec<String>>, QueryError> {
    let mut nodes: BTreeSet<String> = BTreeSet::new();
    // Map `head -> body -> is_strict` (strict = negation or aggregation dependency).
    let mut adj: BTreeMap<String, BTreeMap<String, bool>> = BTreeMap::new();
    for rule in rules {
        let head = &rule.head.name;
        let has_agg = rule.head.has_aggregation();
        nodes.insert(head.clone());
        let entry = adj.entry(head.clone()).or_default();
        for lit in &rule.body {
            match lit {
                BodyLiteral::Pos(a) => {
                    nodes.insert(a.name.clone());
                    let flag = entry.entry(a.name.clone()).or_insert(false);
                    if has_agg {
                        *flag = true;
                    }
                }
                BodyLiteral::Neg(a) => {
                    nodes.insert(a.name.clone());
                    entry.insert(a.name.clone(), true);
                }
                BodyLiteral::Cmp { .. } | BodyLiteral::Builtin { .. } => {}
            }
        }
    }

    // Iterative-safe Tarjan SCC (node counts are small predicate graphs).
    struct Tarjan<'a> {
        adj: &'a BTreeMap<String, BTreeMap<String, bool>>,
        index: usize,
        indices: FastMap<String, usize>,
        lowlink: FastMap<String, usize>,
        on_stack: FastSet<String>,
        stack: Vec<String>,
        sccs: Vec<Vec<String>>,
    }

    impl Tarjan<'_> {
        fn strongconnect(&mut self, v: &str) {
            self.indices.insert(v.to_string(), self.index);
            self.lowlink.insert(v.to_string(), self.index);
            self.index += 1;
            self.stack.push(v.to_string());
            self.on_stack.insert(v.to_string());

            if let Some(neighbors) = self.adj.get(v) {
                for w in neighbors.keys() {
                    if !self.indices.contains_key(w) {
                        self.strongconnect(w);
                        let lw = self.lowlink[w];
                        let lv = self.lowlink[v];
                        if lw < lv {
                            self.lowlink.insert(v.to_string(), lw);
                        }
                    } else if self.on_stack.contains(w) {
                        let iw = self.indices[w];
                        let lv = self.lowlink[v];
                        if iw < lv {
                            self.lowlink.insert(v.to_string(), iw);
                        }
                    }
                }
            }

            if self.lowlink[v] == self.indices[v] {
                let mut comp = Vec::new();
                while let Some(w) = self.stack.pop() {
                    self.on_stack.remove(&w);
                    let done = w == v;
                    comp.push(w);
                    if done {
                        break;
                    }
                }
                comp.sort();
                self.sccs.push(comp);
            }
        }
    }

    let mut tarjan = Tarjan {
        adj: &adj,
        index: 0,
        indices: new_fast_map(),
        lowlink: new_fast_map(),
        on_stack: new_fast_set(),
        stack: Vec::new(),
        sccs: Vec::new(),
    };
    for node in &nodes {
        if !tarjan.indices.contains_key(node) {
            tarjan.strongconnect(node);
        }
    }

    // Verify no strict (negation or aggregation) edge lies inside any SCC.
    for scc in &tarjan.sccs {
        let scc_set: FastSet<&str> = scc.iter().map(String::as_str).collect();
        for u in scc {
            if let Some(neighbors) = adj.get(u) {
                for (v, &is_strict) in neighbors {
                    if is_strict && scc_set.contains(v.as_str()) {
                        let cycle = find_cycle_path(u, v, &adj, &scc_set);
                        return Err(QueryError::UnstratifiableNegation { cycle });
                    }
                }
            }
        }
    }

    // Tarjan emits dependencies before dependents, matching evaluation order.
    Ok(tarjan.sccs)
}

fn find_cycle_path(
    u: &str,
    v: &str,
    adj: &BTreeMap<String, BTreeMap<String, bool>>,
    scc: &FastSet<&str>,
) -> Vec<String> {
    if u == v {
        return vec![u.to_string(), u.to_string()];
    }
    // BFS from v back to u within the SCC.
    let mut queue = std::collections::VecDeque::new();
    let mut parent: FastMap<String, String> = new_fast_map();
    let mut visited: FastSet<String> = new_fast_set();
    queue.push_back(v.to_string());
    visited.insert(v.to_string());
    while let Some(cur) = queue.pop_front() {
        if cur == u {
            let mut path = vec![u.to_string()];
            let mut walk = cur;
            while let Some(p) = parent.get(&walk) {
                path.push(p.clone());
                walk = p.clone();
            }
            path.reverse();
            let mut cycle = vec![u.to_string()];
            cycle.extend(path);
            return cycle;
        }
        if let Some(neighbors) = adj.get(&cur) {
            for nxt in neighbors.keys() {
                if scc.contains(nxt.as_str()) && visited.insert(nxt.clone()) {
                    parent.insert(nxt.clone(), cur.clone());
                    queue.push_back(nxt.clone());
                }
            }
        }
    }
    vec![u.to_string(), v.to_string(), u.to_string()]
}

fn rule_depends_on_scc(rule: &RuleStmt, scc: &FastSet<&str>) -> bool {
    rule.body.iter().any(|lit| match lit {
        BodyLiteral::Pos(a) => scc.contains(a.name.as_str()),
        _ => false,
    })
}

fn instantiate_head(rule: &RuleStmt, env: &Env) -> Tuple {
    rule.head
        .args
        .iter()
        .map(|ht| match ht {
            HeadTerm::Term(Term::Lit(a)) => a.clone(),
            HeadTerm::Term(Term::Var(v)) => env[v].clone(),
            HeadTerm::Term(Term::Wildcard) | HeadTerm::Agg(_) => {
                unreachable!("validated non-aggregate safe head term")
            }
        })
        .collect()
}

fn eval_query(
    query: &QueryStmt,
    total: &mut FastMap<String, IndexedRel>,
    budget: &QueryBudget,
) -> Result<QueryResult, QueryError> {
    let mut seen: FastSet<Tuple> = new_fast_set();
    let early_limit = query
        .limit
        .filter(|&lim| query.order_by.is_none() && lim <= budget.max_results);
    if early_limit == Some(0) {
        return Ok(QueryResult {
            columns: query.select.clone(),
            rows: Vec::new(),
        });
    }
    let step_cap = max_join_steps(budget);
    let res = eval_body(query.body.as_slice(), None, total, step_cap, &mut |env| {
        let row: Tuple = query.select.iter().map(|v| env[v].clone()).collect();
        if seen.insert(row) {
            if let Some(lim) = early_limit
                && seen.len() >= lim
            {
                return Err(QueryError::BudgetExhausted {
                    kind: "__internal_limit__".to_string(),
                    limit: lim,
                });
            }
            if seen.len() > budget.max_results {
                return Err(QueryError::BudgetExhausted {
                    kind: "max_results".to_string(),
                    limit: budget.max_results,
                });
            }
        }
        Ok(())
    });
    match res {
        Ok(()) => {}
        Err(QueryError::BudgetExhausted { ref kind, .. }) if kind == "__internal_limit__" => {}
        Err(err) => return Err(err),
    }
    let mut rows: Vec<Tuple> = seen.into_iter().collect();
    if let Some(OrderBy { ref var, dir }) = query.order_by
        && let Some(col_idx) = query.select.iter().position(|c| c == var)
    {
        rows.sort_by(|a, b| {
            let ord = a[col_idx]
                .value_cmp(&b[col_idx])
                .unwrap_or_else(|| a[col_idx].cmp(&b[col_idx]));
            let directed = match dir {
                SortDir::Asc => ord,
                SortDir::Desc => ord.reverse(),
            };
            directed.then_with(|| a.cmp(b))
        });
    } else {
        rows.sort();
    }
    if let Some(lim) = query.limit {
        rows.truncate(lim.min(budget.max_results));
    }
    Ok(QueryResult {
        columns: query.select.clone(),
        rows,
    })
}
