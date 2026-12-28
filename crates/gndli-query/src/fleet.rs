//! Deterministic multi-target fleet query runner with optional `rayon` parallelism.
//!
//! When compiled with `feature = "parallel"` on non-`wasm32` targets, per-target evaluation runs
//! across the `rayon` thread pool and collects results in input slice order before merging into a
//! [`BTreeMap`], guaranteeing byte-identical output and deterministic first-error reporting
//! compared to sequential execution.

use std::collections::BTreeMap;

#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
use rayon::prelude::*;

use crate::cwe::{CweRule, Finding, Severity, builtin_cwe_rules, run_cwe_rules};
use crate::datalog::{FactStore, QueryBudget, QueryResult, run_query};
use crate::error::QueryError;

/// Multi-target `GNDQL` and CWE suite evaluator enforcing a shared [`QueryBudget`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FleetQuery {
    budget: QueryBudget,
}

impl FleetQuery {
    /// Construct a [`FleetQuery`] applying `budget` independently to each target.
    #[must_use]
    pub const fn new(budget: QueryBudget) -> Self {
        Self { budget }
    }

    /// Borrow the active per-target [`QueryBudget`].
    #[must_use]
    pub const fn budget(&self) -> &QueryBudget {
        &self.budget
    }

    /// Return `true` when compiled with parallel `rayon` execution enabled on this target.
    #[must_use]
    pub const fn is_parallel_enabled() -> bool {
        cfg!(all(feature = "parallel", not(target_arch = "wasm32")))
    }

    /// Evaluate the full built-in CWE rule suite across every `(label, store)` in `targets`.
    ///
    /// Duplicate labels retain the last entry in slice order for deterministic merging.
    pub fn run_cwe_suite(
        &self,
        targets: &[(String, &FactStore)],
    ) -> Result<BTreeMap<String, Vec<Finding>>, QueryError> {
        let rules = builtin_cwe_rules();
        self.run_cwe_rules(targets, &rules)
    }

    /// Evaluate a custom slice of [`CweRule`]s across every `(label, store)` in `targets`.
    pub fn run_cwe_rules(
        &self,
        targets: &[(String, &FactStore)],
        rules: &[CweRule],
    ) -> Result<BTreeMap<String, Vec<Finding>>, QueryError> {
        let budget = self.budget;
        eval_fleet(targets, |store| run_cwe_rules(store, rules, &budget))
    }

    /// Evaluate an arbitrary `GNDQL` query across every `(label, store)` in `targets`.
    pub fn run_query(
        &self,
        targets: &[(String, &FactStore)],
        query_src: &str,
    ) -> Result<BTreeMap<String, Vec<QueryResult>>, QueryError> {
        let budget = self.budget;
        eval_fleet(targets, |store| run_query(store, query_src, &budget))
    }

    /// Evaluate a single `(FuncAddr, SiteAddr, Detail)` `GNDQL` rule across every target and
    /// return deterministic [`Finding`]s merged by target label.
    pub fn run_query_as_findings(
        &self,
        targets: &[(String, &FactStore)],
        rule_id: &str,
        title: &str,
        severity: Severity,
        query_src: &str,
    ) -> Result<BTreeMap<String, Vec<Finding>>, QueryError> {
        let rule = CweRule {
            id: rule_id.to_string(),
            cwe: None,
            title: title.to_string(),
            severity,
            query_src: query_src.to_string(),
            description: title.to_string(),
        };
        self.run_cwe_rules(targets, &[rule])
    }
}

/// Evaluate the built-in CWE suite across `targets`, merging results into a sorted [`BTreeMap`].
pub fn fleet_cwe_suite(
    targets: &[(String, &FactStore)],
    budget: &QueryBudget,
) -> Result<BTreeMap<String, Vec<Finding>>, QueryError> {
    FleetQuery::new(*budget).run_cwe_suite(targets)
}

/// Evaluate `query_src` across `targets`, merging [`QueryResult`]s into a sorted [`BTreeMap`].
pub fn fleet_query(
    targets: &[(String, &FactStore)],
    query_src: &str,
    budget: &QueryBudget,
) -> Result<BTreeMap<String, Vec<QueryResult>>, QueryError> {
    FleetQuery::new(*budget).run_query(targets, query_src)
}

fn eval_fleet<T, F>(
    targets: &[(String, &FactStore)],
    eval_one: F,
) -> Result<BTreeMap<String, T>, QueryError>
where
    T: Send,
    F: Fn(&FactStore) -> Result<T, QueryError> + Sync,
{
    #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
    let per_target: Vec<(&str, Result<T, QueryError>)> = targets
        .par_iter()
        .map(|(label, store)| (label.as_str(), eval_one(store)))
        .collect();

    #[cfg(not(all(feature = "parallel", not(target_arch = "wasm32"))))]
    let per_target: Vec<(&str, Result<T, QueryError>)> = targets
        .iter()
        .map(|(label, store)| (label.as_str(), eval_one(store)))
        .collect();

    let mut merged = BTreeMap::new();
    for (label, outcome) in per_target {
        let value = outcome?;
        let _prev = merged.insert(label.to_string(), value);
    }
    Ok(merged)
}
