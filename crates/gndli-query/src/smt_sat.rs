// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic, fuel-bounded bit-vector bit-blaster and two-watched-literal (2WL) CDCL SAT
//! solver backing [`crate::smt_pure::PureRustBvSolver`].
//!
//! Uses exclusively `Vec` and `BTreeMap` (zero `HashMap`/`HashSet`, zero external crates,
//! `#![forbid(unsafe_code)]`, `wasm32`-clean). `SatOutcome::Unsat` is returned solely when a
//! contradiction is derived at decision level 0 (or an empty clause is emitted); budget exhaustion
//! and unsupported operations always return `SatOutcome::Unknown`.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Default maximum boolean variables created during bit-blasting.
pub const DEFAULT_SAT_MAX_VARS: usize = 65_536;
/// Default maximum CNF clauses (original + learned).
pub const DEFAULT_SAT_MAX_CLAUSES: usize = 262_144;
/// Default maximum CDCL conflicts before returning `Unknown`.
pub const DEFAULT_SAT_MAX_CONFLICTS: usize = 8_192;
/// Default maximum unit propagations before returning `Unknown`.
pub const DEFAULT_SAT_MAX_PROPAGATIONS: usize = 2_000_000;
/// Default maximum bit-width for general symbolic-by-symbolic division/remainder bit-blasting.
const DEFAULT_MAX_DIV_BITS: u16 = 32;
/// Default maximum bit-width for general symbolic-by-symbolic multiplication bit-blasting.
const DEFAULT_MAX_MUL_BITS: u16 = 64;
/// Base conflict interval used by Luby restarts.
const LUBY_RESTART_UNIT: usize = 64;
/// Initial activity increment added to variables appearing in conflict analysis.
const INITIAL_VAR_INC: u64 = 1;
/// Activity threshold triggering deterministic rescaling of all variable scores.
const ACTIVITY_RESCALE_THRESHOLD: u64 = 1 << 48;
/// Right-shift applied during deterministic activity rescaling.
const ACTIVITY_RESCALE_SHIFT: u32 = 24;
/// Divisor controlling deterministic VSIDS-style activity increment growth.
const ACTIVITY_DECAY_DIVISOR: u64 = 16;
/// Maximum bit-shift exponent returned by [`luby`] to prevent shift overflow.
const LUBY_MAX_SHIFT: usize = 20;
/// Hard ceiling on boolean variables so `(var << 1) | 1` always fits in `u32`.
const MAX_HARD_SAT_VARS: usize = (u32::MAX / 2) as usize;
/// Maximum bit-width supported by [`SymExpr`].
pub(crate) const MAX_BV_BITS: u16 = 128;

/// Sentinel variable index reserved for the constant `true` literal.
const CONST_TRUE_VAR: u32 = 0;

/// Strict deterministic resource bounds for the bit-blaster and CDCL SAT solver inside
/// [`crate::PureRustBvSolver`].
// PUBLIC-SDK: configurable bit-blaster / CDCL SAT budget for `PureRustBvSolver`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SatBudget {
    /// Maximum number of boolean variables (including the reserved constant variable).
    pub max_vars: usize,
    /// Maximum total CNF clauses (problem + learned).
    pub max_clauses: usize,
    /// Maximum CDCL conflicts before returning `Unknown`.
    pub max_conflicts: usize,
    /// Maximum unit-propagation steps before returning `Unknown`.
    pub max_propagations: usize,
    /// Maximum operand width for full two-variable multiplier bit-blasting.
    pub max_mul_bits: u16,
    /// Maximum operand width for full restoring divider/remainder bit-blasting.
    pub max_div_bits: u16,
}

impl Default for SatBudget {
    fn default() -> Self {
        Self {
            max_vars: DEFAULT_SAT_MAX_VARS,
            max_clauses: DEFAULT_SAT_MAX_CLAUSES,
            max_conflicts: DEFAULT_SAT_MAX_CONFLICTS,
            max_propagations: DEFAULT_SAT_MAX_PROPAGATIONS,
            max_mul_bits: DEFAULT_MAX_MUL_BITS,
            max_div_bits: DEFAULT_MAX_DIV_BITS,
        }
    }
}

/// Optional domain hints forwarded from algebraic/interval propagation into bit-blasting.
#[derive(Clone, Debug)]
pub(crate) struct BlastDomainHint {
    pub bits: u16,
    pub known_ones: u128,
    pub known_zeros: u128,
    pub lo_u: u128,
    pub hi_u: u128,
    pub forbidden: Vec<u128>,
}

/// Result of attempting to bit-blast and solve a conjunction of `SymExprId` predicates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum BitBlastOutcome {
    Sat(BTreeMap<String, u128>),
    Unsat,
    Unknown(&'static str),
}

/// Compact signed boolean literal encoded as `(var << 1) | is_neg`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Lit(u32);

impl Lit {
    pub(crate) const TRUE: Self = Self(CONST_TRUE_VAR << 1);
    pub(crate) const FALSE: Self = Self((CONST_TRUE_VAR << 1) | 1);

    #[inline]
    const fn pos(var: u32) -> Self {
        Self(var << 1)
    }

    #[inline]
    const fn neg(var: u32) -> Self {
        Self((var << 1) | 1)
    }

    #[inline]
    pub(crate) const fn from_bool(val: bool) -> Self {
        if val { Self::TRUE } else { Self::FALSE }
    }

    #[inline]
    pub(crate) const fn inverted(self) -> Self {
        Self(self.0 ^ 1)
    }

    #[inline]
    pub(crate) const fn var(self) -> usize {
        (self.0 >> 1) as usize
    }

    #[inline]
    pub(crate) const fn is_neg(self) -> bool {
        (self.0 & 1) != 0
    }

    #[inline]
    const fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Val {
    Undef,
    True,
    False,
}

impl Val {
    #[inline]
    const fn from_bool(b: bool) -> Self {
        if b { Self::True } else { Self::False }
    }

    #[inline]
    const fn negated(self) -> Self {
        match self {
            Self::Undef => Self::Undef,
            Self::True => Self::False,
            Self::False => Self::True,
        }
    }
}

#[derive(Clone, Debug)]
struct Clause {
    lits: Vec<Lit>,
}

#[derive(Clone, Copy, Debug)]
struct Watch {
    clause: usize,
    blocker: Lit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlastErr {
    Budget(&'static str),
    Unsupported(&'static str),
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AdderSum {
    pub(crate) sum: Lit,
    pub(crate) carry: Lit,
}

#[derive(Clone, Copy, Debug)]
struct WatchReplacement {
    idx: usize,
    lit: Lit,
}

#[derive(Clone, Debug)]
pub(crate) struct BvAddResult {
    pub(crate) bits: Vec<Lit>,
    pub(crate) carry_out: Lit,
}

#[derive(Clone, Debug)]
pub(crate) struct BvDivResult {
    pub(crate) quot: Vec<Lit>,
    pub(crate) rem: Vec<Lit>,
}

struct ConflictAnalysis {
    learnt: Vec<Lit>,
    backtrack_level: usize,
}

pub(crate) enum SatOutcome {
    Sat(Vec<bool>),
    Unsat,
    Unknown(&'static str),
}

/// Deterministic two-watched-literal CDCL SAT solver.
pub(crate) struct CdclSolver {
    pub(crate) budget: SatBudget,
    clauses: Vec<Clause>,
    watches: Vec<Vec<Watch>>,
    assigns: Vec<Val>,
    saved_phase: Vec<bool>,
    levels: Vec<usize>,
    reasons: Vec<Option<usize>>,
    activities: Vec<u64>,
    var_inc: u64,
    trail: Vec<Lit>,
    trail_lim: Vec<usize>,
    qhead: usize,
    pub(crate) unsat: bool,
    conflicts: usize,
    propagations: usize,
    seen: Vec<bool>,
    and_cache: BTreeMap<[u32; 2], Lit>,
    xor_cache: BTreeMap<[u32; 2], Lit>,
}

impl CdclSolver {
    pub(crate) fn new(budget: SatBudget) -> Self {
        let mut solver = Self {
            budget,
            clauses: Vec::new(),
            watches: Vec::new(),
            assigns: Vec::new(),
            saved_phase: Vec::new(),
            levels: Vec::new(),
            reasons: Vec::new(),
            activities: Vec::new(),
            var_inc: INITIAL_VAR_INC,
            trail: Vec::new(),
            trail_lim: Vec::new(),
            qhead: 0,
            unsat: false,
            conflicts: 0,
            propagations: 0,
            seen: Vec::new(),
            and_cache: BTreeMap::new(),
            xor_cache: BTreeMap::new(),
        };
        solver.push_var_unchecked();
        solver.assigns[CONST_TRUE_VAR as usize] = Val::True;
        solver.saved_phase[CONST_TRUE_VAR as usize] = true;
        solver.trail.push(Lit::TRUE);
        solver
    }

    fn push_var_unchecked(&mut self) -> u32 {
        let v = self.assigns.len() as u32;
        self.assigns.push(Val::Undef);
        self.saved_phase.push(false);
        self.levels.push(0);
        self.reasons.push(None);
        self.activities.push(0);
        self.seen.push(false);
        self.watches.push(Vec::new());
        self.watches.push(Vec::new());
        v
    }

    fn new_var(&mut self) -> Result<u32, BlastErr> {
        let cap = self.budget.max_vars.min(MAX_HARD_SAT_VARS);
        if self.assigns.len() >= cap {
            return Err(BlastErr::Budget("sat variable budget exhausted"));
        }
        Ok(self.push_var_unchecked())
    }

    pub(crate) fn new_lit(&mut self) -> Result<Lit, BlastErr> {
        Ok(Lit::pos(self.new_var()?))
    }

    #[inline]
    fn decision_level(&self) -> usize {
        self.trail_lim.len()
    }

    #[inline]
    fn lit_val(&self, lit: Lit) -> Val {
        let v = self.assigns[lit.var()];
        if lit.is_neg() { v.negated() } else { v }
    }

    fn enqueue(&mut self, lit: Lit, reason: Option<usize>) -> bool {
        match self.lit_val(lit) {
            Val::True => true,
            Val::False => false,
            Val::Undef => {
                let var = lit.var();
                let truth = !lit.is_neg();
                self.assigns[var] = Val::from_bool(truth);
                self.saved_phase[var] = truth;
                self.levels[var] = self.decision_level();
                self.reasons[var] = reason;
                self.trail.push(lit);
                true
            }
        }
    }

    pub(crate) fn add_clause(&mut self, raw: &[Lit]) -> Result<(), BlastErr> {
        if self.unsat {
            return Ok(());
        }
        let mut lits = Vec::with_capacity(raw.len());
        for &lit in raw {
            match self.lit_val(lit) {
                Val::True => return Ok(()),
                Val::False => continue,
                Val::Undef => lits.push(lit),
            }
        }
        lits.sort_unstable();
        lits.dedup();
        for pair in lits.windows(2) {
            if pair[0] == pair[1].inverted() {
                return Ok(());
            }
        }
        match lits.len() {
            0 => {
                self.unsat = true;
                Ok(())
            }
            1 => {
                if !self.enqueue(lits[0], None) {
                    self.unsat = true;
                }
                Ok(())
            }
            _ => {
                if self.clauses.len() >= self.budget.max_clauses {
                    return Err(BlastErr::Budget("sat clause budget exhausted"));
                }
                let cref = self.clauses.len();
                let w0 = lits[0];
                let w1 = lits[1];
                self.clauses.push(Clause { lits });
                self.watches[w0.inverted().index()].push(Watch {
                    clause: cref,
                    blocker: w1,
                });
                self.watches[w1.inverted().index()].push(Watch {
                    clause: cref,
                    blocker: w0,
                });
                Ok(())
            }
        }
    }

    pub(crate) fn mk_and(&mut self, a: Lit, b: Lit) -> Result<Lit, BlastErr> {
        if a == Lit::FALSE || b == Lit::FALSE || a == b.inverted() {
            return Ok(Lit::FALSE);
        }
        if a == Lit::TRUE {
            return Ok(b);
        }
        if b == Lit::TRUE || a == b {
            return Ok(a);
        }
        let key = if a.0 < b.0 { [a.0, b.0] } else { [b.0, a.0] };
        if let Some(&cached) = self.and_cache.get(&key) {
            return Ok(cached);
        }
        let out = self.new_lit()?;
        self.add_clause(&[out.inverted(), a])?;
        self.add_clause(&[out.inverted(), b])?;
        self.add_clause(&[a.inverted(), b.inverted(), out])?;
        let _prev = self.and_cache.insert(key, out);
        Ok(out)
    }

    pub(crate) fn mk_or(&mut self, a: Lit, b: Lit) -> Result<Lit, BlastErr> {
        Ok(self.mk_and(a.inverted(), b.inverted())?.inverted())
    }

    pub(crate) fn mk_xor(&mut self, a: Lit, b: Lit) -> Result<Lit, BlastErr> {
        if a == Lit::FALSE {
            return Ok(b);
        }
        if b == Lit::FALSE {
            return Ok(a);
        }
        if a == Lit::TRUE {
            return Ok(b.inverted());
        }
        if b == Lit::TRUE {
            return Ok(a.inverted());
        }
        if a == b {
            return Ok(Lit::FALSE);
        }
        if a == b.inverted() {
            return Ok(Lit::TRUE);
        }
        let pa = Lit::pos(a.var() as u32);
        let pb = Lit::pos(b.var() as u32);
        let flip = a.is_neg() ^ b.is_neg();
        let key = if pa.0 < pb.0 {
            [pa.0, pb.0]
        } else {
            [pb.0, pa.0]
        };
        let base = if let Some(&cached) = self.xor_cache.get(&key) {
            cached
        } else {
            let out = self.new_lit()?;
            self.add_clause(&[pa.inverted(), pb.inverted(), out.inverted()])?;
            self.add_clause(&[pa, pb, out.inverted()])?;
            self.add_clause(&[pa.inverted(), pb, out])?;
            self.add_clause(&[pa, pb.inverted(), out])?;
            let _prev = self.xor_cache.insert(key, out);
            out
        };
        Ok(if flip { base.inverted() } else { base })
    }

    #[cfg(test)]
    fn mk_iff(&mut self, a: Lit, b: Lit) -> Result<Lit, BlastErr> {
        Ok(self.mk_xor(a, b)?.inverted())
    }

    pub(crate) fn mk_ite(&mut self, cond: Lit, then_l: Lit, else_l: Lit) -> Result<Lit, BlastErr> {
        if cond == Lit::TRUE {
            return Ok(then_l);
        }
        if cond == Lit::FALSE {
            return Ok(else_l);
        }
        if then_l == else_l {
            return Ok(then_l);
        }
        if then_l == Lit::TRUE {
            return self.mk_or(cond, else_l);
        }
        if then_l == Lit::FALSE {
            return self.mk_and(cond.inverted(), else_l);
        }
        if else_l == Lit::TRUE {
            return self.mk_or(cond.inverted(), then_l);
        }
        if else_l == Lit::FALSE {
            return self.mk_and(cond, then_l);
        }
        let out = self.new_lit()?;
        self.add_clause(&[cond.inverted(), then_l.inverted(), out])?;
        self.add_clause(&[cond.inverted(), then_l, out.inverted()])?;
        self.add_clause(&[cond, else_l.inverted(), out])?;
        self.add_clause(&[cond, else_l, out.inverted()])?;
        Ok(out)
    }

    pub(crate) fn mk_full_adder(&mut self, a: Lit, b: Lit, cin: Lit) -> Result<AdderSum, BlastErr> {
        let ax = self.mk_xor(a, b)?;
        let sum = self.mk_xor(ax, cin)?;
        let ab = self.mk_and(a, b)?;
        let ac = self.mk_and(ax, cin)?;
        let carry = self.mk_or(ab, ac)?;
        Ok(AdderSum { sum, carry })
    }

    fn propagate(&mut self) -> Result<Option<usize>, BlastErr> {
        while self.qhead < self.trail.len() {
            if self.propagations >= self.budget.max_propagations {
                return Err(BlastErr::Budget("sat propagation budget exhausted"));
            }
            let p = self.trail[self.qhead];
            self.qhead += 1;
            self.propagations += 1;
            let false_lit = p.inverted();
            let w_idx = p.index();
            let mut watchers = core::mem::take(&mut self.watches[w_idx]);
            let mut write_idx = 0usize;
            let mut read_idx = 0usize;
            let mut conflict: Option<usize> = None;

            while read_idx < watchers.len() {
                let w = watchers[read_idx];
                read_idx += 1;
                if self.lit_val(w.blocker) == Val::True {
                    watchers[write_idx] = w;
                    write_idx += 1;
                    continue;
                }
                let cref = w.clause;
                if self.clauses[cref].lits[0] == false_lit {
                    self.clauses[cref].lits.swap(0, 1);
                }
                let first = self.clauses[cref].lits[0];
                if self.lit_val(first) == Val::True {
                    watchers[write_idx] = Watch {
                        clause: cref,
                        blocker: first,
                    };
                    write_idx += 1;
                    continue;
                }
                let mut found_replacement: Option<WatchReplacement> = None;
                for k in 2..self.clauses[cref].lits.len() {
                    let cand = self.clauses[cref].lits[k];
                    if self.lit_val(cand) != Val::False {
                        found_replacement = Some(WatchReplacement { idx: k, lit: cand });
                        break;
                    }
                }
                if let Some(rep) = found_replacement {
                    self.clauses[cref].lits.swap(1, rep.idx);
                    self.watches[rep.lit.inverted().index()].push(Watch {
                        clause: cref,
                        blocker: first,
                    });
                    continue;
                }
                watchers[write_idx] = Watch {
                    clause: cref,
                    blocker: first,
                };
                write_idx += 1;
                if self.lit_val(first) == Val::False {
                    conflict = Some(cref);
                    while read_idx < watchers.len() {
                        watchers[write_idx] = watchers[read_idx];
                        write_idx += 1;
                        read_idx += 1;
                    }
                    break;
                }
                let ok = self.enqueue(first, Some(cref));
                debug_assert!(ok);
            }
            watchers.truncate(write_idx);
            self.watches[w_idx] = watchers;
            if conflict.is_some() {
                self.qhead = self.trail.len();
                return Ok(conflict);
            }
        }
        Ok(None)
    }

    fn bump_var(&mut self, var: usize) {
        let next = self.activities[var].saturating_add(self.var_inc);
        self.activities[var] = next;
        if next >= ACTIVITY_RESCALE_THRESHOLD {
            for score in &mut self.activities {
                *score >>= ACTIVITY_RESCALE_SHIFT;
            }
            self.var_inc = (self.var_inc >> ACTIVITY_RESCALE_SHIFT).max(1);
        }
    }

    fn decay_activities(&mut self) {
        let step = (self.var_inc / ACTIVITY_DECAY_DIVISOR).max(1);
        self.var_inc = self.var_inc.saturating_add(step);
        if self.var_inc >= ACTIVITY_RESCALE_THRESHOLD {
            for score in &mut self.activities {
                *score >>= ACTIVITY_RESCALE_SHIFT;
            }
            self.var_inc = (self.var_inc >> ACTIVITY_RESCALE_SHIFT).max(1);
        }
    }

    fn analyze(&mut self, mut confl: usize) -> ConflictAnalysis {
        let cur_level = self.decision_level();
        let mut learnt = vec![Lit::FALSE];
        let mut seen_vars = Vec::new();
        let mut path_c = 0usize;
        let mut p: Option<Lit> = None;
        let mut trail_idx = self.trail.len();

        loop {
            let start = usize::from(p.is_some());
            let clause_len = self.clauses[confl].lits.len();
            for j in start..clause_len {
                let q = self.clauses[confl].lits[j];
                let v = q.var();
                if !self.seen[v] && self.levels[v] > 0 {
                    self.seen[v] = true;
                    seen_vars.push(v);
                    self.bump_var(v);
                    if self.levels[v] >= cur_level {
                        path_c += 1;
                    } else {
                        learnt.push(q);
                    }
                }
            }
            let picked = loop {
                trail_idx -= 1;
                let cand = self.trail[trail_idx];
                if self.seen[cand.var()] {
                    break cand;
                }
            };
            self.seen[picked.var()] = false;
            path_c -= 1;
            p = Some(picked);
            if path_c == 0 {
                break;
            }
            confl = match self.reasons[picked.var()] {
                Some(r) => r,
                None => break,
            };
        }

        let uip = p.map_or(Lit::FALSE, Lit::inverted);
        learnt[0] = uip;
        for v in seen_vars {
            self.seen[v] = false;
        }

        let backtrack_level = if learnt.len() == 1 {
            0
        } else {
            let mut max_idx = 1usize;
            let mut max_lvl = self.levels[learnt[1].var()];
            for i in 2..learnt.len() {
                let lvl = self.levels[learnt[i].var()];
                if lvl > max_lvl {
                    max_lvl = lvl;
                    max_idx = i;
                }
            }
            learnt.swap(1, max_idx);
            max_lvl
        };
        ConflictAnalysis {
            learnt,
            backtrack_level,
        }
    }

    fn backtrack(&mut self, level: usize) {
        if self.decision_level() <= level {
            return;
        }
        let target_len = self.trail_lim[level];
        while self.trail.len() > target_len {
            if let Some(lit) = self.trail.pop() {
                let v = lit.var();
                self.assigns[v] = Val::Undef;
                self.reasons[v] = None;
                self.levels[v] = 0;
            }
        }
        self.qhead = self.trail.len();
        self.trail_lim.truncate(level);
    }

    fn pick_branch_lit(&self) -> Option<Lit> {
        let mut best_var: Option<usize> = None;
        let mut best_score = 0u64;
        for v in 1..self.assigns.len() {
            if self.assigns[v] != Val::Undef {
                continue;
            }
            let score = self.activities[v];
            if best_var.is_none() || score > best_score {
                best_var = Some(v);
                best_score = score;
            }
        }
        best_var.map(|v| {
            if self.saved_phase[v] {
                Lit::pos(v as u32)
            } else {
                Lit::neg(v as u32)
            }
        })
    }

    pub(crate) fn solve(mut self) -> SatOutcome {
        if self.unsat {
            return SatOutcome::Unsat;
        }
        let mut restart_idx = 0usize;
        let mut conflicts_since_restart = 0usize;
        let mut restart_limit = luby(restart_idx).saturating_mul(LUBY_RESTART_UNIT);

        loop {
            let confl = match self.propagate() {
                Ok(c) => c,
                Err(BlastErr::Budget(msg) | BlastErr::Unsupported(msg)) => {
                    return SatOutcome::Unknown(msg);
                }
            };
            if let Some(cref) = confl {
                self.conflicts += 1;
                conflicts_since_restart += 1;
                if self.decision_level() == 0 {
                    return SatOutcome::Unsat;
                }
                if self.conflicts >= self.budget.max_conflicts {
                    return SatOutcome::Unknown("sat conflict budget exhausted");
                }
                let analysis = self.analyze(cref);
                self.backtrack(analysis.backtrack_level);
                if analysis.learnt.len() == 1 {
                    let ok = self.enqueue(analysis.learnt[0], None);
                    if !ok {
                        return SatOutcome::Unsat;
                    }
                } else {
                    if self.clauses.len() >= self.budget.max_clauses {
                        return SatOutcome::Unknown("sat clause budget exhausted");
                    }
                    let new_ref = self.clauses.len();
                    let w0 = analysis.learnt[0];
                    let w1 = analysis.learnt[1];
                    self.clauses.push(Clause {
                        lits: analysis.learnt,
                    });
                    self.watches[w0.inverted().index()].push(Watch {
                        clause: new_ref,
                        blocker: w1,
                    });
                    self.watches[w1.inverted().index()].push(Watch {
                        clause: new_ref,
                        blocker: w0,
                    });
                    let ok = self.enqueue(w0, Some(new_ref));
                    debug_assert!(ok);
                }
                self.decay_activities();
            } else {
                if conflicts_since_restart >= restart_limit {
                    self.backtrack(0);
                    conflicts_since_restart = 0;
                    restart_idx = restart_idx.saturating_add(1);
                    restart_limit = luby(restart_idx).saturating_mul(LUBY_RESTART_UNIT);
                }
                match self.pick_branch_lit() {
                    Some(decision) => {
                        self.trail_lim.push(self.trail.len());
                        let ok = self.enqueue(decision, None);
                        debug_assert!(ok);
                    }
                    None => {
                        let model: Vec<bool> =
                            self.assigns.iter().map(|&v| v == Val::True).collect();
                        return SatOutcome::Sat(model);
                    }
                }
            }
        }
    }
}

/// 0-indexed Luby universal restart sequence (`luby(0) = 1, 1, 2, 1, 1, 2, 4, ...`).
fn luby(mut i: usize) -> usize {
    let mut size = 1usize;
    let mut seq = 0usize;
    while size < i + 1 {
        seq += 1;
        size = size.saturating_mul(2).saturating_add(1);
    }
    while size - 1 != i {
        size = (size - 1) >> 1;
        seq -= 1;
        if i >= size {
            i -= size;
        }
    }
    1usize << seq.min(LUBY_MAX_SHIFT)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cdcl_solves_pigeonhole_unsat() {
        // 3 pigeons into 2 holes: unsatisfiable.
        let mut sat = CdclSolver::new(SatBudget::default());
        let mut p = [[Lit::FALSE; 2]; 3];
        for row in &mut p {
            for cell in row.iter_mut() {
                *cell = sat.new_lit().unwrap();
            }
        }
        for row in &p {
            sat.add_clause(&[row[0], row[1]]).unwrap();
        }
        for h in 0..2 {
            for i in 0..3 {
                for j in (i + 1)..3 {
                    sat.add_clause(&[p[i][h].inverted(), p[j][h].inverted()])
                        .unwrap();
                }
            }
        }
        assert!(matches!(sat.solve(), SatOutcome::Unsat));
    }

    #[test]
    fn cdcl_mk_iff_tracks_equivalence() {
        let mut sat = CdclSolver::new(SatBudget::default());
        let a = sat.new_lit().unwrap();
        let b = sat.new_lit().unwrap();
        let eq = sat.mk_iff(a, b).unwrap();
        sat.add_clause(&[eq]).unwrap();
        sat.add_clause(&[a]).unwrap();
        sat.add_clause(&[b.inverted()]).unwrap();
        assert!(matches!(sat.solve(), SatOutcome::Unsat));
    }
}
