// SPDX-License-Identifier: MIT OR Apache-2.0
//! On-demand `GNDQL` materialization of `postdom`, `controls`, and `unguarded_by` from loaded
//! `block` and `cfg_edge` facts, strictly bounded by [`QueryBudget`].

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use gndli_core::{BlockId, FastMap, FastSet, new_fast_set};

use super::{CfgEdge, CfgEdgeKind, ControlDepGraph, PostDomTree};
use crate::ast::{AtomPred, BodyLiteral, Program, Term};
use crate::datalog::{FactStore, QueryBudget};
use crate::datalog_join::IndexedRel;
use crate::error::QueryError;
use crate::value::Atom;

/// Lazy `GNDQL` relation name: `postdom(func, dom_bb, bb)` (reflexive post-dominance).
pub const REL_POSTDOM: &str = "postdom";
/// Lazy `GNDQL` relation name: `controls(func, guard_bb, dep_bb)` (direct CDG edge).
pub const REL_CONTROLS: &str = "controls";
/// Lazy `GNDQL` relation name: `unguarded_by(func, target_bb, guard_bb)` (holds when `guard_bb`
/// does not transitively control `target_bb` in `func`).
pub const REL_UNGUARDED_BY: &str = "unguarded_by";
/// Arity shared by `postdom`, `controls`, and `unguarded_by`.
pub const LAZY_CPG_ARITY: usize = 3;

/// Expected arity of base `block(func, bb, start, end)` and `cfg_edge(func, src, dst, kind)` facts.
const BASE_CFG_REL_ARITY: usize = 4;

/// Return `true` when `name` is one of the lazily materialized CPG `GNDQL` relations.
#[must_use]
pub(crate) fn is_lazy_cpg_relation(name: &str) -> bool {
    matches!(name, REL_POSTDOM | REL_CONTROLS | REL_UNGUARDED_BY)
}

#[derive(Default)]
struct PredDemand {
    needed: bool,
    /// `None` = all values; `Some(keys)` = only values whose canonical join key is in `keys`.
    func_filter: Option<FastSet<Atom>>,
    arg1_filter: Option<FastSet<Atom>>,
    arg2_filter: Option<FastSet<Atom>>,
}

fn update_col_filter(first: bool, slot: &mut Option<FastSet<Atom>>, term: Option<&Term>) {
    let lit = match term {
        Some(Term::Lit(v)) => Some(v.canonical_join_key()),
        _ => None,
    };
    if first {
        *slot = lit.map(|k| {
            let mut set = new_fast_set();
            let _ins = set.insert(k);
            set
        });
    } else if let Some(set) = slot.as_mut() {
        match lit {
            Some(k) => {
                let _ins = set.insert(k);
            }
            None => *slot = None,
        }
    }
}

impl PredDemand {
    fn observe(&mut self, atom: &AtomPred) {
        let first = !self.needed;
        self.needed = true;
        update_col_filter(first, &mut self.func_filter, atom.args.first());
        update_col_filter(first, &mut self.arg1_filter, atom.args.get(1));
        update_col_filter(first, &mut self.arg2_filter, atom.args.get(2));
    }

    fn wants_func(&self, func_key: &Atom) -> bool {
        self.needed
            && self
                .func_filter
                .as_ref()
                .is_none_or(|set| set.contains(func_key))
    }

    fn wants_arg1(&self, key: &Atom) -> bool {
        self.arg1_filter
            .as_ref()
            .is_none_or(|set| set.contains(key))
    }

    fn wants_arg2(&self, key: &Atom) -> bool {
        self.arg2_filter
            .as_ref()
            .is_none_or(|set| set.contains(key))
    }
}

/// Demand summary describing which lazy CPG relations a `GNDQL` [`Program`] requires.
#[derive(Default)]
pub(crate) struct LazyCpgNeeds {
    postdom: PredDemand,
    controls: PredDemand,
    unguarded_by: PredDemand,
}

impl LazyCpgNeeds {
    pub(crate) fn detect(base: &FactStore, program: &Program) -> Self {
        let mut needs = Self::default();
        let mut observe_lit = |lit: &BodyLiteral| {
            if let BodyLiteral::Pos(a) | BodyLiteral::Neg(a) = lit {
                match a.name.as_str() {
                    REL_POSTDOM => needs.postdom.observe(a),
                    REL_CONTROLS => needs.controls.observe(a),
                    REL_UNGUARDED_BY => needs.unguarded_by.observe(a),
                    _ => {}
                }
            }
        };
        for rule in &program.rules {
            for lit in &rule.body {
                observe_lit(lit);
            }
        }
        for query in &program.queries {
            for lit in &query.body {
                observe_lit(lit);
            }
        }
        if !needs.any() {
            return needs;
        }
        // Respect caller-supplied facts or user-defined rules sharing a lazy predicate name.
        let is_shadowed = |name: &str| {
            base.relation(name).is_some_and(|s| !s.is_empty())
                || program.facts.iter().any(|f| f.name == name)
                || program.rules.iter().any(|r| r.head.name == name)
        };
        if needs.postdom.needed && is_shadowed(REL_POSTDOM) {
            needs.postdom.needed = false;
        }
        if needs.controls.needed && is_shadowed(REL_CONTROLS) {
            needs.controls.needed = false;
        }
        if needs.unguarded_by.needed && is_shadowed(REL_UNGUARDED_BY) {
            needs.unguarded_by.needed = false;
        }
        needs
    }

    pub(crate) const fn any(&self) -> bool {
        self.postdom.needed || self.controls.needed || self.unguarded_by.needed
    }

    pub(crate) fn requested_names(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if self.postdom.needed {
            out.push(REL_POSTDOM);
        }
        if self.controls.needed {
            out.push(REL_CONTROLS);
        }
        if self.unguarded_by.needed {
            out.push(REL_UNGUARDED_BY);
        }
        out
    }
}

#[derive(Default)]
struct FuncCfgFacts {
    display_func: Option<Atom>,
    blocks: Vec<BlockId>,
    edges: Vec<CfgEdge>,
    has_explicit_blocks: bool,
}

impl FuncCfgFacts {
    /// Choose a deterministic representative `Atom` for a canonical function key, preferring
    /// `Atom::Addr` when present and otherwise the smallest raw `Atom`.
    fn record_func(&mut self, func: &Atom) {
        let replace = match &self.display_func {
            None => true,
            Some(cur) => match (cur, func) {
                (Atom::Addr(_), Atom::Addr(_)) => func < cur,
                (Atom::Addr(_), _) => false,
                (_, Atom::Addr(_)) => true,
                _ => func < cur,
            },
        };
        if replace {
            self.display_func = Some(func.clone());
        }
    }
}

fn atom_to_block_id(atom: &Atom) -> Option<BlockId> {
    let raw = atom.as_u128()?;
    match u64::try_from(raw) {
        Ok(id) => Some(BlockId(id)),
        Err(_overflow) => None,
    }
}

fn insert_budgeted(
    total: &mut FastMap<String, IndexedRel>,
    rel_name: &str,
    tuple: Vec<Atom>,
    total_facts: &mut usize,
    facts_derived: &mut usize,
    budget: &QueryBudget,
) -> Result<(), QueryError> {
    let rel = total
        .entry(rel_name.to_string())
        .or_insert_with(|| IndexedRel::new(LAZY_CPG_ARITY));
    if rel.insert(tuple) {
        *total_facts += 1;
        *facts_derived += 1;
        if rel.len() > budget.max_facts_per_relation {
            return Err(QueryError::BudgetExhausted {
                kind: "max_facts_per_relation".to_string(),
                limit: budget.max_facts_per_relation,
            });
        }
        if *total_facts > budget.max_total_facts {
            return Err(QueryError::BudgetExhausted {
                kind: "max_total_facts".to_string(),
                limit: budget.max_total_facts,
            });
        }
    }
    Ok(())
}

/// Lazily materialize `postdom`, `controls`, and/or `unguarded_by` from loaded `block` and
/// `cfg_edge` facts (both arity 4), enforcing `budget` on every emitted tuple.
pub(crate) fn materialize_lazy_cpg_facts(
    needs: &LazyCpgNeeds,
    total: &mut FastMap<String, IndexedRel>,
    total_facts: &mut usize,
    facts_derived: &mut usize,
    budget: &QueryBudget,
) -> Result<(), QueryError> {
    if !needs.any() {
        return Ok(());
    }
    let mut by_func: BTreeMap<Atom, FuncCfgFacts> = BTreeMap::new();
    if let Some(block_rel) = total.get("block")
        && block_rel.arity == BASE_CFG_REL_ARITY
    {
        for row in &block_rel.rows {
            if let (Some(func), Some(bb_atom)) = (row.first(), row.get(1))
                && let Some(bb) = atom_to_block_id(bb_atom)
            {
                let entry = by_func.entry(func.canonical_join_key()).or_default();
                entry.record_func(func);
                entry.blocks.push(bb);
                entry.has_explicit_blocks = true;
            }
        }
    }
    if let Some(edge_rel) = total.get("cfg_edge")
        && edge_rel.arity == BASE_CFG_REL_ARITY
    {
        for row in &edge_rel.rows {
            if let (Some(func), Some(src_a), Some(dst_a), Some(kind_a)) =
                (row.first(), row.get(1), row.get(2), row.get(3))
                && let (Some(src), Some(dst)) = (atom_to_block_id(src_a), atom_to_block_id(dst_a))
                && let Some(kind) = kind_a.as_str().and_then(CfgEdgeKind::from_fact_str)
            {
                let entry = by_func.entry(func.canonical_join_key()).or_default();
                entry.record_func(func);
                entry.edges.push(CfgEdge { src, dst, kind });
            }
        }
    }

    for (key, mut cfg) in by_func {
        let want_postdom = needs.postdom.wants_func(&key);
        let want_controls = needs.controls.wants_func(&key);
        let want_unguarded = needs.unguarded_by.wants_func(&key);
        if !want_postdom && !want_controls && !want_unguarded {
            continue;
        }
        let func = cfg.display_func.unwrap_or(key);
        if !cfg.has_explicit_blocks {
            for e in &cfg.edges {
                cfg.blocks.push(e.src);
                cfg.blocks.push(e.dst);
            }
        }
        let pdom = PostDomTree::from_cfg(&cfg.blocks, &cfg.edges);
        if want_postdom {
            for &bb in pdom.blocks() {
                for dom in pdom.post_dominators_of(bb) {
                    insert_budgeted(
                        total,
                        REL_POSTDOM,
                        vec![
                            func.clone(),
                            Atom::Uint(u128::from(dom.0)),
                            Atom::Uint(u128::from(bb.0)),
                        ],
                        total_facts,
                        facts_derived,
                        budget,
                    )?;
                }
            }
        }
        if want_controls || want_unguarded {
            let cdg = ControlDepGraph::from_cfg_with_postdom(&cfg.edges, &pdom);
            if want_controls {
                for e in cdg.edges() {
                    insert_budgeted(
                        total,
                        REL_CONTROLS,
                        vec![
                            func.clone(),
                            Atom::Uint(u128::from(e.guard.0)),
                            Atom::Uint(u128::from(e.dependent.0)),
                        ],
                        total_facts,
                        facts_derived,
                        budget,
                    )?;
                }
            }
            if want_unguarded {
                for &guard in pdom.blocks() {
                    let guard_atom = Atom::Uint(u128::from(guard.0));
                    if !needs.unguarded_by.wants_arg2(&guard_atom) {
                        continue;
                    }
                    let guarded: FastSet<BlockId> =
                        cdg.transitive_dependents(guard).into_iter().collect();
                    for &target in pdom.blocks() {
                        let target_atom = Atom::Uint(u128::from(target.0));
                        if !needs.unguarded_by.wants_arg1(&target_atom) {
                            continue;
                        }
                        if !guarded.contains(&target) {
                            insert_budgeted(
                                total,
                                REL_UNGUARDED_BY,
                                vec![func.clone(), target_atom, guard_atom.clone()],
                                total_facts,
                                facts_derived,
                                budget,
                            )?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
