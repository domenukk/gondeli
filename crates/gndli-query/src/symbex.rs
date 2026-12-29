//! Bounded concolic symbolic execution over [`MidFunc`] with byte-accurate [`SymMem`]
//! and concrete `F1 -> F2 -> F3` finding promotion via `gndli-emu`.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use gndli_core::{Address, BlockId, FastMap, FastSet, ProgramView, new_fast_map, new_fast_set};
use gndli_ir::{
    CallTarget, CastKind, EffectId, EffectOp, ExprId, MidFunc, PureExpr, Terminator, UnaryOp,
    ValueId, mask_u128,
};
use serde::{Deserialize, Serialize};

use crate::error::QueryError;
use crate::simprocs::{
    CallDispatchArgs, HeapFault, SimHeapState, SimProcRegistry, dispatch_call_effect,
};
use crate::smt::{
    DEFAULT_MAX_EXPR_NODES, SolverBackend, SolverResult, SymArena, SymBinaryOp, SymExprId,
    SymSolver, SymUnaryOp,
};
use crate::symbex_mem::{
    CallFrame, bind_caller_returns, build_callee_env, build_root_env, map_binary_op,
};
pub(crate) use crate::symbex_mem::{ReadEnv, SeededExploreCtx};
pub use crate::symbex_mem::{SymMem, promote_finding_with_emu};

/// Synthetic base address assigned to promoted stack slots during symbolic execution.
const SYM_STACK_BASE: u64 = 0x7fff_0000_0000;

/// Hard upper bound on bounded inter-procedural call-inlining depth.
pub const MAX_INTERPROC_CALL_DEPTH: usize = 2;

/// Maximum basic blocks permitted inside a helper function eligible for inter-procedural inlining.
const MAX_INLINE_CALLEE_BLOCKS: usize = 32;

/// Configuration bounds governing [`ConcolicEngine`] exploration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConcolicConfig {
    /// Maximum execution paths explored (default `256`).
    pub max_paths: usize,
    /// Maximum basic-block transitions per path (default `64`).
    pub max_depth: usize,
    /// Maximum traversals of any single CFG edge `(src, dst)` per path (default `8`).
    pub max_loop_unroll: usize,
    /// Maximum [`SymArena`] expression nodes (default `16_384`).
    pub max_expr_nodes: usize,
    /// Per-query SMT solver timeout in milliseconds (default `500`).
    pub solver_timeout_ms: u64,
    /// When `true`, query `solver` eagerly to prune infeasible branch arms.
    pub prune_infeasible_branches: bool,
    /// Maximum inter-procedural helper call-inlining depth (default `0`, capped at `2`).
    pub max_call_depth: usize,
}

impl Default for ConcolicConfig {
    fn default() -> Self {
        Self {
            max_paths: 256,
            max_depth: 64,
            max_loop_unroll: 8,
            max_expr_nodes: DEFAULT_MAX_EXPR_NODES,
            solver_timeout_ms: 500,
            prune_infeasible_branches: false,
            max_call_depth: 0,
        }
    }
}

/// Goal predicate passed to [`ConcolicEngine::explore`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SymTarget {
    /// Reach the entry of basic block `BlockId`.
    Block(BlockId),
    /// Reach an instruction/effect or block covering guest [`Address`].
    Site(Address),
    /// Reach a specific [`EffectId`].
    Effect(EffectId),
    /// Reach any `Terminator::Return`.
    Return,
}

/// Concrete verified witness satisfying the path condition to [`SymTarget`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Witness {
    /// Target reached by this path.
    pub target: SymTarget,
    /// Concrete input assignment (`param_0 -> ...`).
    pub model: BTreeMap<String, u128>,
    /// Ordered basic blocks along the witnessing path.
    pub path_blocks: Vec<BlockId>,
    /// Number of path constraints satisfied by `model`.
    pub path_constraints: usize,
}

/// Cumulative solver query counters for a concolic exploration run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SolverStats {
    /// Total calls to [`SymSolver::check_sat`].
    pub queries: usize,
    /// Number of `Sat` answers.
    pub sat: usize,
    /// Number of `Unsat` answers.
    pub unsat: usize,
    /// Number of `Unknown` answers.
    pub unknown: usize,
}

/// Summary of one symbolic execution path terminating at `Return`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PathSummary {
    /// Path constraints (all must hold simultaneously).
    pub path_condition: Vec<SymExprId>,
    /// Optional return value expression.
    pub ret_val: Option<SymExprId>,
    /// Sequence of observed symbolic memory stores `(addr, val, size)`.
    pub stores: Vec<(SymExprId, SymExprId, u32)>,
    /// Sequence of observed calls `(direct_target, args)`.
    pub calls: Vec<(Option<Address>, Vec<SymExprId>)>,
    /// `true` when every operation along the path was faithfully modeled (no opaque stubs).
    pub complete: bool,
    /// Reason when `complete == false`.
    pub incomplete_reason: Option<String>,
}

/// Report returned by [`ConcolicEngine::explore`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConcolicReport {
    /// Total path states popped and processed.
    pub paths_explored: usize,
    /// `true` if exploration terminated early due to any configured cap.
    pub budget_exhausted: bool,
    /// Human-readable reason when `budget_exhausted == true`.
    pub exhausted_reason: Option<String>,
    /// Concrete witnesses reaching the requested target.
    pub witnesses: Vec<Witness>,
    /// Cumulative solver statistics.
    pub solver_stats: SolverStats,
    /// Heap misuse faults (`DoubleFree`/`InvalidFree`) observed by `SimProcedure` `free` calls.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub heap_faults: Vec<HeapFault>,
}

#[derive(Clone)]
struct ExecState {
    func_addr: Option<Address>,
    bb: BlockId,
    prev_bb: Option<BlockId>,
    eff_idx: usize,
    env: FastMap<ValueId, SymExprId>,
    mem: SymMem,
    heap: SimHeapState,
    pc: Vec<SymExprId>,
    edge_counts: FastMap<(BlockId, BlockId), usize>,
    call_stack: Vec<CallFrame>,
    trace: Vec<BlockId>,
    stores: Vec<(SymExprId, SymExprId, u32)>,
    calls: Vec<(Option<Address>, Vec<SymExprId>)>,
    complete: bool,
    incomplete_reason: Option<String>,
}

/// Bounded deterministic symbolic / concolic execution engine over [`MidFunc`].
#[derive(Clone, Debug)]
pub struct ConcolicEngine {
    config: ConcolicConfig,
    simprocs_enabled: bool,
    custom_simprocs: Option<Arc<SimProcRegistry>>,
}

impl Default for ConcolicEngine {
    fn default() -> Self {
        Self::new(ConcolicConfig::default())
    }
}

impl ConcolicEngine {
    /// Construct a new engine with `config` (core libc `SimProcedure` summaries enabled).
    #[must_use]
    pub const fn new(config: ConcolicConfig) -> Self {
        Self {
            config,
            simprocs_enabled: true,
            custom_simprocs: None,
        }
    }

    /// Attach a custom [`SimProcRegistry`] replacing the default core libc summaries.
    #[must_use]
    pub fn with_simprocs(mut self, registry: Arc<SimProcRegistry>) -> Self {
        self.simprocs_enabled = true;
        self.custom_simprocs = Some(registry);
        self
    }

    /// Disable automatic `SimProcedure` summarization so all non-inlined calls stay opaque.
    #[must_use]
    pub fn without_simprocs(mut self) -> Self {
        self.simprocs_enabled = false;
        self.custom_simprocs = None;
        self
    }

    /// Explore `func` using the specified [`SolverBackend`] (falling back to pure-Rust if missing).
    pub fn explore_with_backend(
        &self,
        func: &MidFunc,
        view: Option<&ProgramView>,
        target: SymTarget,
        backend: SolverBackend,
    ) -> Result<ConcolicReport, QueryError> {
        let solver = backend.build_solver();
        self.explore_with_view(func, view, target, solver.as_ref())
    }

    /// Explore `func` using [`SolverBackend::Auto`] (built-in pure-Rust whenever `z3` is absent).
    pub fn explore_auto(
        &self,
        func: &MidFunc,
        view: Option<&ProgramView>,
        target: SymTarget,
    ) -> Result<ConcolicReport, QueryError> {
        self.explore_with_backend(func, view, target, SolverBackend::Auto)
    }

    /// Borrow the active [`ConcolicConfig`].
    #[must_use]
    pub const fn config(&self) -> &ConcolicConfig {
        &self.config
    }

    /// Explore `func` seeking concrete witnesses reaching `target`.
    pub fn explore(
        &self,
        func: &MidFunc,
        target: SymTarget,
        solver: &dyn SymSolver,
    ) -> Result<ConcolicReport, QueryError> {
        self.explore_with_view(func, None, target, solver)
    }

    /// Explore `func` with optional [`ProgramView`] read-only memory fallback.
    pub fn explore_with_view(
        &self,
        func: &MidFunc,
        view: Option<&ProgramView>,
        target: SymTarget,
        solver: &dyn SymSolver,
    ) -> Result<ConcolicReport, QueryError> {
        let empty = BTreeMap::new();
        self.explore_interproc(func, view, &empty, target, solver)
    }

    /// Explore `func` with optional [`ProgramView`] fallback and bounded inter-procedural
    /// inlining of direct calls found in `callees` (depth `<= config.max_call_depth.min(2)`).
    pub fn explore_interproc(
        &self,
        func: &MidFunc,
        view: Option<&ProgramView>,
        callees: &BTreeMap<Address, &MidFunc>,
        target: SymTarget,
        solver: &dyn SymSolver,
    ) -> Result<ConcolicReport, QueryError> {
        let mut arena = SymArena::new(self.config.max_expr_nodes);
        let ctx = SeededExploreCtx::plain(view, callees);
        let (report, _summaries) =
            self.run_inner_seeded(func, ctx, &mut arena, Some(target), solver)?;
        Ok(report)
    }

    /// Extract bounded path summaries for `func` into a caller-supplied [`SymArena`] (used by
    /// `verify_f2` so original and candidate functions share expression IDs and parameter names).
    pub fn summarize_paths(
        &self,
        func: &MidFunc,
        arena: &mut SymArena,
        solver: &dyn SymSolver,
    ) -> Result<(Vec<PathSummary>, ConcolicReport), QueryError> {
        let empty = BTreeMap::new();
        let ctx = SeededExploreCtx::plain(None, &empty);
        let (report, summaries) = self.run_inner_seeded(func, ctx, arena, None, solver)?;
        Ok((summaries, report))
    }

    pub(crate) fn explore_seeded(
        &self,
        func: &MidFunc,
        ctx: SeededExploreCtx<'_>,
        arena: &mut SymArena,
        target: SymTarget,
        solver: &dyn SymSolver,
    ) -> Result<ConcolicReport, QueryError> {
        Ok(self
            .run_inner_seeded(func, ctx, arena, Some(target), solver)?
            .0)
    }

    fn run_inner_seeded(
        &self,
        root_func: &MidFunc,
        ctx: SeededExploreCtx<'_>,
        arena: &mut SymArena,
        target: Option<SymTarget>,
        solver: &dyn SymSolver,
    ) -> Result<(ConcolicReport, Vec<PathSummary>), QueryError> {
        let default_reg = (self.simprocs_enabled && self.custom_simprocs.is_none())
            .then(SimProcRegistry::default);
        let simprocs = if self.simprocs_enabled {
            self.custom_simprocs.as_deref().or(default_reg.as_ref())
        } else {
            None
        };
        let read_env = ReadEnv {
            view: ctx.view,
            fallback: ctx.mem_fallback,
            simprocs,
        };
        let callees = ctx.callees;
        let init_env = ctx.init_env;
        let init_mem = ctx.init_mem;
        let mut report = ConcolicReport {
            paths_explored: 0,
            budget_exhausted: false,
            exhausted_reason: None,
            witnesses: Vec::new(),
            solver_stats: SolverStats::default(),
            heap_faults: Vec::new(),
        };
        let mut summaries = Vec::new();
        if !root_func.blocks.contains_key(&root_func.entry) {
            report.budget_exhausted = true;
            report.exhausted_reason = Some(format!("missing entry block {}", root_func.entry));
            return Ok((report, summaries));
        }
        let max_call_depth = self.config.max_call_depth.min(MAX_INTERPROC_CALL_DEPTH);

        let mut init_state = match self.initial_state(root_func, arena) {
            Ok(s) => s,
            Err(QueryError::BudgetExhausted { kind, .. }) => {
                report.budget_exhausted = true;
                report.exhausted_reason = Some(kind);
                return Ok((report, summaries));
            }
            Err(err) => return Err(err),
        };
        if let Some(env_overrides) = init_env {
            for (vid, sym) in env_overrides {
                init_state.env.insert(vid, sym);
            }
        }
        if let Some(mem) = init_mem {
            init_state.mem = mem;
        }
        let mut fresh_counter = 0u32;
        let mut queue: VecDeque<ExecState> = VecDeque::new();
        let mut seen_models: FastSet<BTreeMap<String, u128>> = new_fast_set();
        queue.push_back(init_state);

        while let Some(mut st) = queue.pop_front() {
            if report.paths_explored >= self.config.max_paths {
                report.budget_exhausted = true;
                report.exhausted_reason = Some("max_paths".to_string());
                break;
            }
            report.paths_explored += 1;
            let func = match st.func_addr {
                Some(addr) => match callees.get(&addr) {
                    Some(f) => *f,
                    None => continue,
                },
                None => root_func,
            };
            let at_root = st.call_stack.is_empty();
            let resuming = st.eff_idx > 0;
            if !resuming {
                st.trace.push(st.bb);
            }

            let Some(block) = func.blocks.get(&st.bb) else {
                report.budget_exhausted = true;
                report.exhausted_reason = Some(format!("missing successor block {}", st.bb));
                continue;
            };

            // Check block-entry target.
            if !resuming && let Some(tgt) = target {
                let hit_block = match tgt {
                    SymTarget::Block(b) => at_root && b == st.bb,
                    SymTarget::Site(addr) => block.origin_range.contains(addr),
                    _ => false,
                };
                if hit_block {
                    self.try_record_witness(arena, tgt, &st, solver, &mut report, &mut seen_models);
                }
            }

            // Evaluate phi nodes simultaneously against `st.prev_bb`.
            if !resuming && let Some(prev) = st.prev_bb {
                let mut phi_updates = Vec::with_capacity(block.phis.len());
                for phi in &block.phis {
                    if let Some(&(_, inc_val)) = phi.incoming.iter().find(|&&(p, _)| p == prev)
                        && let Some(&sym) = st.env.get(&inc_val)
                    {
                        phi_updates.push((phi.dst, sym));
                    } else {
                        let bits = func.values.get(phi.dst.index()).map_or(64, |v| v.bits);
                        let name = format!("phi_{}_{}", phi.dst.0, fresh_counter);
                        fresh_counter = fresh_counter.saturating_add(1);
                        let sym = arena.var(name, bits)?;
                        phi_updates.push((phi.dst, sym));
                        st.complete = false;
                        st.incomplete_reason = Some("unresolved phi input".to_string());
                    }
                }
                for (dst, sym) in phi_updates {
                    st.env.insert(dst, sym);
                }
            }

            // Execute block effects sequentially (resuming after an inlined call when `eff_idx > 0`).
            let mut expr_budget_hit = false;
            let mut inlined_call = false;
            let start_idx = st.eff_idx;
            st.eff_idx = 0;
            for (rel_idx, &eid) in block.effects[start_idx..].iter().enumerate() {
                let abs_idx = start_idx + rel_idx;
                let Some(eff) = func.effects.get(eid.index()) else {
                    continue;
                };
                if let Some(tgt) = target {
                    let hit_eff = match tgt {
                        SymTarget::Effect(id) => at_root && id == eid,
                        SymTarget::Site(addr) => func
                            .origin_addrs
                            .get(eid.index())
                            .copied()
                            .flatten()
                            .is_some_and(|a| a == addr),
                        _ => false,
                    };
                    if hit_eff {
                        self.try_record_witness(
                            arena,
                            tgt,
                            &st,
                            solver,
                            &mut report,
                            &mut seen_models,
                        );
                    }
                }
                if let EffectOp::Call {
                    target: CallTarget::Direct(c_addr),
                    args,
                    rets,
                    ..
                } = eff
                    && st.call_stack.len() < max_call_depth
                    && let Some(&callee) = callees.get(c_addr)
                    && callee.entry_addr != root_func.entry_addr
                    && !st
                        .call_stack
                        .iter()
                        .any(|fr| fr.caller_addr == Some(*c_addr))
                    && st.func_addr != Some(*c_addr)
                    && callee.blocks.contains_key(&callee.entry)
                    && callee.blocks.len() <= MAX_INLINE_CALLEE_BLOCKS
                {
                    match enter_callee(
                        func,
                        *c_addr,
                        callee,
                        args,
                        rets,
                        abs_idx + 1,
                        arena,
                        &mut st,
                        &mut fresh_counter,
                    ) {
                        Ok(()) => {
                            inlined_call = true;
                            break;
                        }
                        Err(QueryError::BudgetExhausted { kind, .. }) => {
                            report.budget_exhausted = true;
                            report.exhausted_reason = Some(kind);
                            expr_budget_hit = true;
                            break;
                        }
                        Err(err) => return Err(err),
                    }
                }
                match step_effect(
                    func,
                    &read_env,
                    eid,
                    eff,
                    arena,
                    &mut st,
                    &mut fresh_counter,
                ) {
                    Ok(()) => {
                        if let Some(fault) = st.heap.take_last_fault() {
                            report.heap_faults.push(fault);
                        }
                    }
                    Err(QueryError::BudgetExhausted { kind, .. }) => {
                        report.budget_exhausted = true;
                        report.exhausted_reason = Some(kind);
                        expr_budget_hit = true;
                        break;
                    }
                    Err(err) => return Err(err),
                }
            }
            if expr_budget_hit {
                break;
            }
            if inlined_call {
                queue.push_front(st);
                continue;
            }

            // Evaluate terminator.
            match &block.term {
                Terminator::Return(vals) => {
                    let ret_val = if let Some(&rv) = vals.first() {
                        match lower_expr(func, rv, arena, &mut st, &mut fresh_counter) {
                            Ok(s) => Some(s),
                            Err(QueryError::BudgetExhausted { kind, .. }) => {
                                report.budget_exhausted = true;
                                report.exhausted_reason = Some(kind);
                                break;
                            }
                            Err(err) => return Err(err),
                        }
                    } else if let Some(&rv) = func.returns.first() {
                        st.env.get(&rv).copied()
                    } else {
                        None
                    };
                    if let Some(frame) = st.call_stack.pop() {
                        let caller = frame
                            .caller_addr
                            .and_then(|a| callees.get(&a).copied())
                            .unwrap_or(root_func);
                        match leave_callee(
                            caller,
                            frame,
                            ret_val,
                            arena,
                            &mut st,
                            &mut fresh_counter,
                        ) {
                            Ok(()) => {
                                queue.push_front(st);
                                continue;
                            }
                            Err(QueryError::BudgetExhausted { kind, .. }) => {
                                report.budget_exhausted = true;
                                report.exhausted_reason = Some(kind);
                                break;
                            }
                            Err(err) => return Err(err),
                        }
                    }
                    if target == Some(SymTarget::Return) {
                        self.try_record_witness(
                            arena,
                            SymTarget::Return,
                            &st,
                            solver,
                            &mut report,
                            &mut seen_models,
                        );
                    }
                    if target.is_none() {
                        summaries.push(PathSummary {
                            path_condition: st.pc,
                            ret_val,
                            stores: st.stores,
                            calls: st.calls,
                            complete: st.complete,
                            incomplete_reason: st.incomplete_reason,
                        });
                    }
                }
                Terminator::Jump(dst) => {
                    self.enqueue_edge(st, *dst, None, arena, solver, &mut queue, &mut report);
                }
                Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb,
                } => {
                    let c_sym = match lower_expr(func, *cond, arena, &mut st, &mut fresh_counter) {
                        Ok(s) => s,
                        Err(QueryError::BudgetExhausted { kind, .. }) => {
                            report.budget_exhausted = true;
                            report.exhausted_reason = Some(kind);
                            break;
                        }
                        Err(err) => return Err(err),
                    };
                    let not_c = match arena.unary(SymUnaryOp::BoolNot, c_sym) {
                        Ok(s) => s,
                        Err(QueryError::BudgetExhausted { kind, .. }) => {
                            report.budget_exhausted = true;
                            report.exhausted_reason = Some(kind);
                            break;
                        }
                        Err(err) => return Err(err),
                    };
                    if arena.as_const(c_sym).is_none_or(|(_, v)| v != 0) {
                        self.enqueue_edge(
                            st.clone(),
                            *then_bb,
                            Some(c_sym),
                            arena,
                            solver,
                            &mut queue,
                            &mut report,
                        );
                    }
                    if arena.as_const(c_sym).is_none_or(|(_, v)| v == 0) {
                        self.enqueue_edge(
                            st,
                            *else_bb,
                            Some(not_c),
                            arena,
                            solver,
                            &mut queue,
                            &mut report,
                        );
                    }
                }
                Terminator::Switch {
                    val,
                    cases,
                    default,
                } => {
                    let v_sym = match lower_expr(func, *val, arena, &mut st, &mut fresh_counter) {
                        Ok(s) => s,
                        Err(QueryError::BudgetExhausted { kind, .. }) => {
                            report.budget_exhausted = true;
                            report.exhausted_reason = Some(kind);
                            break;
                        }
                        Err(err) => return Err(err),
                    };
                    let vw = arena.bits(v_sym);
                    let mut default_st = st.clone();
                    let mut def_possible = true;
                    for (&k, &dst) in cases {
                        let k_const = match arena.bv_const(vw, k) {
                            Ok(s) => s,
                            Err(QueryError::BudgetExhausted { kind, .. }) => {
                                report.budget_exhausted = true;
                                report.exhausted_reason = Some(kind);
                                expr_budget_hit = true;
                                break;
                            }
                            Err(err) => return Err(err),
                        };
                        let eq = match arena.binary(SymBinaryOp::Eq, v_sym, k_const) {
                            Ok(s) => s,
                            Err(QueryError::BudgetExhausted { kind, .. }) => {
                                report.budget_exhausted = true;
                                report.exhausted_reason = Some(kind);
                                expr_budget_hit = true;
                                break;
                            }
                            Err(err) => return Err(err),
                        };
                        if arena.as_const(eq).is_none_or(|(_, v)| v != 0) {
                            self.enqueue_edge(
                                st.clone(),
                                dst,
                                Some(eq),
                                arena,
                                solver,
                                &mut queue,
                                &mut report,
                            );
                        }
                        if arena.as_const(eq).is_some_and(|(_, v)| v != 0) {
                            def_possible = false;
                        } else {
                            match arena.binary(SymBinaryOp::Ne, v_sym, k_const) {
                                Ok(ne) => default_st.pc.push(ne),
                                Err(QueryError::BudgetExhausted { kind, .. }) => {
                                    report.budget_exhausted = true;
                                    report.exhausted_reason = Some(kind);
                                    expr_budget_hit = true;
                                    break;
                                }
                                Err(err) => return Err(err),
                            }
                        }
                    }
                    if expr_budget_hit {
                        break;
                    }
                    if def_possible {
                        self.enqueue_edge(
                            default_st,
                            *default,
                            None,
                            arena,
                            solver,
                            &mut queue,
                            &mut report,
                        );
                    }
                }
                Terminator::Indirect(_) | Terminator::Trap(_) => {
                    if target.is_none() {
                        report.budget_exhausted = true;
                        report.exhausted_reason = Some("indirect or trap terminator".to_string());
                    }
                }
            }
        }

        Ok((report, summaries))
    }

    fn initial_state(&self, func: &MidFunc, arena: &mut SymArena) -> Result<ExecState, QueryError> {
        let env = build_root_env(func, SYM_STACK_BASE, arena)?;
        Ok(ExecState {
            func_addr: None,
            bb: func.entry,
            prev_bb: None,
            eff_idx: 0,
            env,
            mem: SymMem::new(func.big_endian),
            heap: SimHeapState::new(),
            pc: Vec::new(),
            edge_counts: new_fast_map(),
            call_stack: Vec::new(),
            trace: Vec::new(),
            stores: Vec::new(),
            calls: Vec::new(),
            complete: true,
            incomplete_reason: None,
        })
    }

    #[allow(clippy::too_many_arguments)] // HYGIENE: internal BFS transition helper avoids extra wrapper struct
    fn enqueue_edge(
        &self,
        mut st: ExecState,
        dst: BlockId,
        guard: Option<SymExprId>,
        arena: &SymArena,
        solver: &dyn SymSolver,
        queue: &mut VecDeque<ExecState>,
        report: &mut ConcolicReport,
    ) {
        if st.trace.len() >= self.config.max_depth {
            report.budget_exhausted = true;
            report.exhausted_reason = Some("max_depth".to_string());
            return;
        }
        let edge = (st.bb, dst);
        let cnt = st.edge_counts.entry(edge).or_insert(0);
        if *cnt >= self.config.max_loop_unroll {
            report.budget_exhausted = true;
            report.exhausted_reason = Some("max_loop_unroll".to_string());
            return;
        }
        *cnt += 1;
        if let Some(g) = guard {
            if arena.as_const(g).is_some_and(|(_, v)| v == 0) {
                return;
            }
            if arena.as_const(g).is_none() {
                st.pc.push(g);
                if self.config.prune_infeasible_branches {
                    report.solver_stats.queries += 1;
                    match solver.check_sat(arena, &st.pc, self.config.solver_timeout_ms) {
                        SolverResult::Unsat => {
                            report.solver_stats.unsat += 1;
                            return;
                        }
                        SolverResult::Sat(_) => report.solver_stats.sat += 1,
                        SolverResult::Unknown(_) => report.solver_stats.unknown += 1,
                    }
                }
            }
        }
        st.prev_bb = Some(st.bb);
        st.bb = dst;
        queue.push_back(st);
    }

    fn try_record_witness(
        &self,
        arena: &SymArena,
        target: SymTarget,
        st: &ExecState,
        solver: &dyn SymSolver,
        report: &mut ConcolicReport,
        seen_models: &mut FastSet<BTreeMap<String, u128>>,
    ) {
        report.solver_stats.queries += 1;
        match solver.check_sat(arena, &st.pc, self.config.solver_timeout_ms) {
            SolverResult::Sat(model) => {
                report.solver_stats.sat += 1;
                if seen_models.insert(model.clone()) {
                    report.witnesses.push(Witness {
                        target,
                        model,
                        path_blocks: st.trace.clone(),
                        path_constraints: st.pc.len(),
                    });
                }
            }
            SolverResult::Unsat => report.solver_stats.unsat += 1,
            SolverResult::Unknown(_) => report.solver_stats.unknown += 1,
        }
    }
}

fn step_effect(
    func: &MidFunc,
    read_env: &ReadEnv<'_>,
    eid: EffectId,
    eff: &EffectOp,
    arena: &mut SymArena,
    st: &mut ExecState,
    fresh: &mut u32,
) -> Result<(), QueryError> {
    match eff {
        EffectOp::Nop => {}
        EffectOp::Assign { dst, expr } => {
            let v = lower_expr(func, *expr, arena, st, fresh)?;
            st.env.insert(*dst, v);
        }
        EffectOp::StoreSlot {
            slot,
            offset,
            size,
            val,
        } => {
            let v = lower_expr(func, *val, arena, st, fresh)?;
            st.mem.store_slot(arena, *slot, *offset, *size, v)?;
        }
        EffectOp::LoadSlot {
            dst,
            slot,
            offset,
            size,
        } => {
            let bits = func
                .values
                .get(dst.index())
                .map_or((*size * 8) as u16, |v| v.bits);
            let loaded = match st.mem.load_slot(arena, *slot, *offset, *size)? {
                Some(v) => arena.zext(bits, v)?,
                None => {
                    let name = format!("slot_{}_{}_{}", slot.0, offset, *fresh);
                    *fresh = fresh.saturating_add(1);
                    st.complete = false;
                    st.incomplete_reason = Some("uninitialized stack slot read".to_string());
                    arena.var(name, bits)?
                }
            };
            st.env.insert(*dst, loaded);
        }
        EffectOp::Store {
            space,
            addr,
            val,
            size,
            ..
        } => {
            let a = lower_expr(func, *addr, arena, st, fresh)?;
            let v = lower_expr(func, *val, arena, st, fresh)?;
            if let Some((_, c_addr)) = arena.as_const(a) {
                st.mem.store(arena, *space, c_addr as u64, *size, v)?;
            } else {
                st.mem.store_sym(arena, *space, a, *size, v)?;
            }
            st.stores.push((a, v, *size));
        }
        EffectOp::Load {
            dst,
            space,
            addr,
            size,
            ..
        } => {
            let a = lower_expr(func, *addr, arena, st, fresh)?;
            let bits = func
                .values
                .get(dst.index())
                .map_or((*size * 8) as u16, |v| v.bits);
            let loaded = if let Some((_, c_addr)) = arena.as_const(a) {
                st.mem.load_with_fallback(
                    arena,
                    read_env.view,
                    read_env.fallback,
                    *space,
                    c_addr as u64,
                    *size,
                )?
            } else {
                Some(st.mem.load_sym(arena, *space, a, *size)?)
            };
            let val = match loaded {
                Some(v) => arena.zext(bits, v)?,
                None => {
                    let name = format!("mem_{}_{}", eid.0, *fresh);
                    *fresh = fresh.saturating_add(1);
                    st.complete = false;
                    st.incomplete_reason = Some("symbolic or unmapped memory read".to_string());
                    arena.var(name, bits)?
                }
            };
            st.env.insert(*dst, val);
        }
        EffectOp::Call {
            target, args, rets, ..
        } => {
            let mut sym_args = Vec::with_capacity(args.len());
            for &a in args {
                sym_args.push(lower_expr(func, a, arena, st, fresh)?);
            }
            dispatch_call_effect(CallDispatchArgs {
                func,
                eid,
                target,
                sym_args,
                rets,
                view: read_env.view,
                fallback: read_env.fallback,
                registry: read_env.simprocs,
                arena,
                mem: &mut st.mem,
                heap: &mut st.heap,
                pc: &mut st.pc,
                env: &mut st.env,
                calls: &mut st.calls,
                complete: &mut st.complete,
                incomplete_reason: &mut st.incomplete_reason,
                fresh,
            })?;
        }
        EffectOp::CallOther { dst, .. } => {
            if let Some(d) = dst {
                let bits = func.values.get(d.index()).map_or(64, |v| v.bits);
                let name = format!("userop_{}_{}", eid.0, *fresh);
                *fresh = fresh.saturating_add(1);
                let sym = arena.var(name, bits)?;
                st.env.insert(*d, sym);
            }
            st.complete = false;
            st.incomplete_reason = Some("uninterpreted callother".to_string());
        }
    }
    Ok(())
}

fn lower_expr(
    func: &MidFunc,
    root: ExprId,
    arena: &mut SymArena,
    st: &mut ExecState,
    fresh: &mut u32,
) -> Result<SymExprId, QueryError> {
    let mut cache: FastMap<ExprId, SymExprId> = new_fast_map();
    let mut stack: Vec<(ExprId, bool)> = vec![(root, false)];
    while let Some((id, ready)) = stack.pop() {
        if cache.contains_key(&id) {
            continue;
        }
        let Some(expr) = func.exprs.get(id.index()) else {
            let sym = arena.var(format!("oob_e{}_{}", id.0, *fresh), 64)?;
            *fresh = fresh.saturating_add(1);
            st.complete = false;
            st.incomplete_reason = Some("out-of-bounds expr id".to_string());
            cache.insert(id, sym);
            continue;
        };
        if !ready {
            stack.push((id, true));
            expr.for_each_child(|c| {
                if !cache.contains_key(&c) {
                    stack.push((c, false));
                }
            });
            continue;
        }
        let sym = match expr {
            PureExpr::Const { bits, value } => arena.bv_const(*bits, mask_u128(*value, *bits))?,
            PureExpr::Value(vid) => {
                if let Some(&existing) = st.env.get(vid) {
                    existing
                } else {
                    let bits = func.values.get(vid.index()).map_or(64, |v| v.bits);
                    let s = arena.var(format!("undef_v{}_{}", vid.0, *fresh), bits)?;
                    *fresh = fresh.saturating_add(1);
                    st.complete = false;
                    st.incomplete_reason = Some("undefined SSA value".to_string());
                    st.env.insert(*vid, s);
                    s
                }
            }
            PureExpr::AddrOf { bits, slot } => {
                let off = func
                    .slots
                    .get(slot.index())
                    .map_or(i64::from(slot.0) * 8, |s| s.stack_offset);
                let addr = SYM_STACK_BASE.wrapping_add(off as u64);
                arena.bv_const(*bits, u128::from(addr))?
            }
            PureExpr::GlobalAddr { bits, addr } => {
                arena.bv_const(*bits, u128::from(addr.offset))?
            }
            PureExpr::Unary { op, bits, arg } => {
                let a = cache[arg];
                match op {
                    UnaryOp::Neg => arena.unary(SymUnaryOp::Neg, a)?,
                    UnaryOp::BitNot => arena.unary(SymUnaryOp::BitNot, a)?,
                    UnaryOp::BoolNot => arena.unary(SymUnaryOp::BoolNot, a)?,
                    _ => {
                        let s = arena.var(format!("unop_{}_{}", id.0, *fresh), *bits)?;
                        *fresh = fresh.saturating_add(1);
                        st.complete = false;
                        st.incomplete_reason = Some(format!("unmodeled unary op {op:?}"));
                        s
                    }
                }
            }
            PureExpr::Binary { op, bits, lhs, rhs } => {
                let l = cache[lhs];
                let r = cache[rhs];
                if *op == gndli_ir::BinaryOp::BoolXor {
                    let zl = arena.bv_const(arena.bits(l), 0)?;
                    let zr = arena.bv_const(arena.bits(r), 0)?;
                    let lb = arena.binary(SymBinaryOp::Ne, l, zl)?;
                    let rb = arena.binary(SymBinaryOp::Ne, r, zr)?;
                    arena.binary(SymBinaryOp::Ne, lb, rb)?
                } else if let Some(sop) = map_binary_op(*op) {
                    arena.binary(sop, l, r)?
                } else {
                    let s = arena.var(format!("binop_{}_{}", id.0, *fresh), *bits)?;
                    *fresh = fresh.saturating_add(1);
                    st.complete = false;
                    st.incomplete_reason = Some(format!("unmodeled binary op {op:?}"));
                    s
                }
            }
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } => arena.ite(cache[cond], cache[then_val], cache[else_val])?,
            PureExpr::Extract { low_bit, bits, src } => {
                arena.extract(*low_bit, *bits, cache[src])?
            }
            PureExpr::Concat { hi, lo, .. } => arena.concat(cache[hi], cache[lo])?,
            PureExpr::Cast { bits, kind, src } => {
                let s = cache[src];
                match kind {
                    CastKind::ZExt
                    | CastKind::Bitcast
                    | CastKind::IntToPtr
                    | CastKind::PtrToInt => arena.zext(*bits, s)?,
                    CastKind::SExt => arena.sext(*bits, s)?,
                    CastKind::Trunc => arena.extract(0, *bits, s)?,
                    _ => {
                        let v = arena.var(format!("cast_{}_{}", id.0, *fresh), *bits)?;
                        *fresh = fresh.saturating_add(1);
                        st.complete = false;
                        st.incomplete_reason = Some(format!("unmodeled cast {kind:?}"));
                        v
                    }
                }
            }
            PureExpr::PtrSub { bits, base, offset } => {
                let b = arena.zext(*bits, cache[base])?;
                let c = arena.bv_const(*bits, i128::from(*offset) as u128)?;
                arena.binary(SymBinaryOp::Add, b, c)?
            }
            PureExpr::PtrAdd {
                bits,
                base,
                index,
                stride,
            } => {
                let b = arena.zext(*bits, cache[base])?;
                let idx = arena.zext(*bits, cache[index])?;
                let st_c = arena.bv_const(*bits, i128::from(*stride) as u128)?;
                let scaled = arena.binary(SymBinaryOp::Mul, idx, st_c)?;
                arena.binary(SymBinaryOp::Add, b, scaled)?
            }
            PureExpr::FieldAccess {
                bits,
                base,
                field_offset,
                ..
            } => {
                let b = arena.zext(*bits, cache[base])?;
                let off = arena.bv_const(*bits, u128::from(*field_offset))?;
                arena.binary(SymBinaryOp::Add, b, off)?
            }
            PureExpr::Insert {
                low_bit,
                bits,
                dst,
                src,
            } => {
                let d = arena.zext(*bits, cache[dst])?;
                let s_raw = cache[src];
                let sw = arena.bits(s_raw).min(bits.saturating_sub(*low_bit));
                let extracted = arena.extract(0, sw, s_raw)?;
                let s = arena.zext(*bits, extracted)?;
                let mask = arena.bv_const(
                    *bits,
                    !(gndli_ir::bit_mask(sw).wrapping_shl(u32::from(*low_bit))),
                )?;
                let cleared = arena.binary(SymBinaryOp::BitAnd, d, mask)?;
                let shift = arena.bv_const(*bits, u128::from(*low_bit))?;
                let shifted = arena.binary(SymBinaryOp::Shl, s, shift)?;
                arena.binary(SymBinaryOp::BitOr, cleared, shifted)?
            }
            PureExpr::Unknown { bits, reason } => {
                let s = arena.var(format!("unk_{}_{}", id.0, *fresh), *bits)?;
                *fresh = fresh.saturating_add(1);
                st.complete = false;
                st.incomplete_reason = Some(reason.clone());
                s
            }
        };
        cache.insert(id, sym);
    }
    Ok(cache[&root])
}

#[allow(clippy::too_many_arguments)] // HYGIENE: internal inter-procedural call-frame push helper
fn enter_callee(
    caller: &MidFunc,
    callee_addr: Address,
    callee: &MidFunc,
    args: &[ExprId],
    rets: &[ValueId],
    resume_eff_idx: usize,
    arena: &mut SymArena,
    st: &mut ExecState,
    fresh: &mut u32,
) -> Result<(), QueryError> {
    let mut sym_args = Vec::with_capacity(args.len());
    for &a in args {
        sym_args.push(lower_expr(caller, a, arena, st, fresh)?);
    }
    st.calls.push((Some(callee_addr), sym_args.clone()));
    let depth = (st.call_stack.len() as u64).saturating_add(1);
    let sp_base = SYM_STACK_BASE.wrapping_sub(depth.saturating_mul(0x1000));
    let new_env = build_callee_env(callee, &sym_args, sp_base, arena, fresh)?;
    let frame = CallFrame {
        caller_addr: st.func_addr,
        resume_bb: st.bb,
        resume_eff_idx,
        saved_env: core::mem::replace(&mut st.env, new_env),
        saved_rets: rets.to_vec(),
        saved_slots: st.mem.take_slots(),
        saved_edges: core::mem::take(&mut st.edge_counts),
    };
    st.call_stack.push(frame);
    st.func_addr = Some(callee_addr);
    st.bb = callee.entry;
    st.prev_bb = None;
    st.eff_idx = 0;
    Ok(())
}

fn leave_callee(
    caller: &MidFunc,
    frame: CallFrame,
    ret_val: Option<SymExprId>,
    arena: &mut SymArena,
    st: &mut ExecState,
    fresh: &mut u32,
) -> Result<(), QueryError> {
    st.func_addr = frame.caller_addr;
    st.bb = frame.resume_bb;
    st.prev_bb = None;
    st.eff_idx = frame.resume_eff_idx;
    st.env = frame.saved_env;
    st.mem.restore_slots(frame.saved_slots);
    st.edge_counts = frame.saved_edges;
    bind_caller_returns(caller, frame.saved_rets, ret_val, arena, &mut st.env, fresh)
}
