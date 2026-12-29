//! F2 bounded symbolic equivalence and F3 differential execution with shrinking.

use std::collections::BTreeMap;

use gndli_core::Address;
use gndli_ir::MidFunc;
use serde::{Deserialize, Serialize};

use crate::error::QueryError;
use crate::smt::{SolverBackend, SolverResult, SymArena, SymBinaryOp, SymSolver};
use crate::symbex::{ConcolicConfig, ConcolicEngine, PathSummary};
use crate::verify::{Counterexample, Rung, RungOutcome, RungStatus};

/// **F2:** Bounded symbolic equivalence using an explicit [`SolverBackend`] (falling back to the
/// built-in pure-Rust bit-blasting CDCL solver whenever external solvers are unavailable).
// PUBLIC-SDK: backend-selecting wrapper around `verify_f2` for host and `wasm32` callers.
#[must_use]
pub fn verify_f2_with_backend(
    orig_mid: &MidFunc,
    cand_mid: &MidFunc,
    backend: SolverBackend,
    cfg: &ConcolicConfig,
) -> RungOutcome {
    let solver = backend.build_solver();
    verify_f2(orig_mid, cand_mid, solver.as_ref(), cfg)
}

/// **F2:** Bounded symbolic equivalence using [`SolverBackend::Auto`] (pure-Rust out of the box
/// whenever external `z3` is absent or on `wasm32`).
// PUBLIC-SDK: zero-config equivalence checking wrapper around `verify_f2`.
#[must_use]
pub fn verify_f2_auto(orig_mid: &MidFunc, cand_mid: &MidFunc, cfg: &ConcolicConfig) -> RungOutcome {
    verify_f2_with_backend(orig_mid, cand_mid, SolverBackend::Auto, cfg)
}

/// **F2:** Bounded symbolic equivalence between `orig_mid` and `cand_mid`.
///
/// Extracts path summaries for both functions into a shared [`SymArena`] and checks whether any
/// satisfiable overlapping path pair differs on return value, observable call sequence, or
/// observable store sequence. Returns `Pass` **only** when every path is completely explored and
/// all path pairs are proved `Unsat` for divergence.
pub fn verify_f2(
    orig_mid: &MidFunc,
    cand_mid: &MidFunc,
    solver: &dyn SymSolver,
    cfg: &ConcolicConfig,
) -> RungOutcome {
    if orig_mid.params.len() != cand_mid.params.len() {
        return RungOutcome {
            rung: Rung::F2,
            status: RungStatus::Fail {
                reason: format!(
                    "parameter count mismatch: orig={}, cand={}",
                    orig_mid.params.len(),
                    cand_mid.params.len()
                ),
                counterexample: None,
            },
            score_bps: None,
        };
    }
    for (idx, (&op, &cp)) in orig_mid.params.iter().zip(&cand_mid.params).enumerate() {
        let ow = orig_mid.values.get(op.index()).map(|v| v.bits);
        let cw = cand_mid.values.get(cp.index()).map(|v| v.bits);
        if ow != cw {
            return RungOutcome {
                rung: Rung::F2,
                status: RungStatus::Inconclusive {
                    reason: format!("param_{idx} width mismatch: orig={ow:?}, cand={cw:?}"),
                },
                score_bps: None,
            };
        }
    }

    let mut arena = SymArena::new(cfg.max_expr_nodes);
    let engine = ConcolicEngine::new(cfg.clone());
    let (orig_paths, orig_rep) = match engine.summarize_paths(orig_mid, &mut arena, solver) {
        Ok(r) => r,
        Err(err) => {
            return RungOutcome {
                rung: Rung::F2,
                status: RungStatus::Inconclusive {
                    reason: format!("orig symbolic summary failed: {err}"),
                },
                score_bps: None,
            };
        }
    };
    let (cand_paths, cand_rep) = match engine.summarize_paths(cand_mid, &mut arena, solver) {
        Ok(r) => r,
        Err(err) => {
            return RungOutcome {
                rung: Rung::F2,
                status: RungStatus::Inconclusive {
                    reason: format!("cand symbolic summary failed: {err}"),
                },
                score_bps: None,
            };
        }
    };

    let mut incomplete_reasons = Vec::new();
    if orig_rep.budget_exhausted {
        incomplete_reasons.push(format!(
            "orig truncated ({})",
            orig_rep.exhausted_reason.as_deref().unwrap_or("budget")
        ));
    }
    if cand_rep.budget_exhausted {
        incomplete_reasons.push(format!(
            "cand truncated ({})",
            cand_rep.exhausted_reason.as_deref().unwrap_or("budget")
        ));
    }

    for po in &orig_paths {
        if !po.complete {
            incomplete_reasons.push(format!(
                "orig path incomplete ({})",
                po.incomplete_reason.as_deref().unwrap_or("unmodeled")
            ));
        }
    }
    for pc in &cand_paths {
        if !pc.complete {
            incomplete_reasons.push(format!(
                "cand path incomplete ({})",
                pc.incomplete_reason.as_deref().unwrap_or("unmodeled")
            ));
        }
    }

    let mut pairs_checked = 0usize;
    let mut unknown_reason: Option<String> = None;

    for po in &orig_paths {
        if !po.complete {
            continue;
        }
        for pc in &cand_paths {
            if !pc.complete {
                continue;
            }
            let mut combined =
                Vec::with_capacity(po.path_condition.len() + pc.path_condition.len() + 1);
            combined.extend_from_slice(&po.path_condition);
            combined.extend_from_slice(&pc.path_condition);

            pairs_checked += 1;
            match check_path_pair(&mut arena, &combined, po, pc, solver, cfg.solver_timeout_ms) {
                PairCheck::Equal => {}
                PairCheck::Diverged(reason, cx) => {
                    return RungOutcome {
                        rung: Rung::F2,
                        status: RungStatus::Fail {
                            reason,
                            counterexample: Some(cx),
                        },
                        score_bps: None,
                    };
                }
                PairCheck::Unknown(msg) => {
                    if unknown_reason.is_none() {
                        unknown_reason = Some(msg);
                    }
                }
            }
        }
    }

    if !incomplete_reasons.is_empty() {
        incomplete_reasons.sort();
        incomplete_reasons.dedup();
        return RungOutcome {
            rung: Rung::F2,
            status: RungStatus::Inconclusive {
                reason: incomplete_reasons.join("; "),
            },
            score_bps: None,
        };
    }
    if let Some(msg) = unknown_reason {
        return RungOutcome {
            rung: Rung::F2,
            status: RungStatus::Inconclusive {
                reason: format!("solver returned unknown: {msg}"),
            },
            score_bps: None,
        };
    }
    if orig_paths.is_empty() || cand_paths.is_empty() || pairs_checked == 0 {
        return RungOutcome {
            rung: Rung::F2,
            status: RungStatus::Inconclusive {
                reason: format!(
                    "no complete path pairs checked (orig={}, cand={}, pairs={pairs_checked})",
                    orig_paths.len(),
                    cand_paths.len()
                ),
            },
            score_bps: None,
        };
    }

    RungOutcome {
        rung: Rung::F2,
        status: RungStatus::Pass {
            detail: format!("all {pairs_checked} complete path pair(s) symbolically equivalent"),
        },
        score_bps: Some(10_000),
    }
}

enum PairCheck {
    Equal,
    Diverged(String, Counterexample),
    Unknown(String),
}

fn check_path_pair(
    arena: &mut SymArena,
    combined_pc: &[crate::smt::SymExprId],
    po: &PathSummary,
    pc: &PathSummary,
    solver: &dyn SymSolver,
    timeout_ms: u64,
) -> PairCheck {
    // Compare return values.
    match (po.ret_val, pc.ret_val) {
        (Some(ro), Some(rc)) => {
            if arena.bits(ro) != arena.bits(rc) {
                return PairCheck::Unknown(format!(
                    "return bit-width mismatch: orig={}, cand={}",
                    arena.bits(ro),
                    arena.bits(rc)
                ));
            }
            let diff = match arena.binary(SymBinaryOp::Ne, ro, rc) {
                Ok(d) => d,
                Err(err) => return PairCheck::Unknown(err.to_string()),
            };
            let mut q = combined_pc.to_vec();
            q.push(diff);
            match solver.check_sat(arena, &q, timeout_ms) {
                SolverResult::Unsat => {}
                SolverResult::Sat(model) => {
                    let ov = arena.eval(ro, &model);
                    let cv = arena.eval(rc, &model);
                    return PairCheck::Diverged(
                        "return value differs on satisfiable path".to_string(),
                        Counterexample {
                            inputs: model,
                            stdin: Vec::new(),
                            orig_summary: format!("ret={ov:?}"),
                            cand_summary: format!("ret={cv:?}"),
                            shrink_steps: 0,
                        },
                    );
                }
                SolverResult::Unknown(msg) => return PairCheck::Unknown(msg),
            }
        }
        (None, None) => {}
        (ro, rc) => match solver.check_sat(arena, combined_pc, timeout_ms) {
            SolverResult::Unsat => return PairCheck::Equal,
            SolverResult::Sat(model) => {
                return PairCheck::Diverged(
                    "return presence mismatch".to_string(),
                    Counterexample {
                        inputs: model,
                        stdin: Vec::new(),
                        orig_summary: format!("has_ret={}", ro.is_some()),
                        cand_summary: format!("has_ret={}", rc.is_some()),
                        shrink_steps: 0,
                    },
                );
            }
            SolverResult::Unknown(msg) => return PairCheck::Unknown(msg),
        },
    }

    // Compare store count and each stored `(addr, val, size)`.
    if po.stores.len() != pc.stores.len() {
        match solver.check_sat(arena, combined_pc, timeout_ms) {
            SolverResult::Unsat => return PairCheck::Equal,
            SolverResult::Sat(model) => {
                return PairCheck::Diverged(
                    "store count mismatch".to_string(),
                    Counterexample {
                        inputs: model,
                        stdin: Vec::new(),
                        orig_summary: format!("stores={}", po.stores.len()),
                        cand_summary: format!("stores={}", pc.stores.len()),
                        shrink_steps: 0,
                    },
                );
            }
            SolverResult::Unknown(msg) => return PairCheck::Unknown(msg),
        }
    }
    for (idx, (&(ao, vo, so), &(ac, vc, sc))) in po.stores.iter().zip(&pc.stores).enumerate() {
        if so != sc {
            return match solver.check_sat(arena, combined_pc, timeout_ms) {
                SolverResult::Sat(model) => PairCheck::Diverged(
                    format!("store[{idx}] width mismatch: {so} vs {sc}"),
                    Counterexample {
                        inputs: model,
                        stdin: Vec::new(),
                        orig_summary: format!("size={so}"),
                        cand_summary: format!("size={sc}"),
                        shrink_steps: 0,
                    },
                ),
                SolverResult::Unsat => PairCheck::Equal,
                SolverResult::Unknown(msg) => PairCheck::Unknown(msg),
            };
        }
        let ne_a = match arena.binary(SymBinaryOp::Ne, ao, ac) {
            Ok(d) => d,
            Err(err) => return PairCheck::Unknown(err.to_string()),
        };
        let ne_v = match arena.binary(SymBinaryOp::Ne, vo, vc) {
            Ok(d) => d,
            Err(err) => return PairCheck::Unknown(err.to_string()),
        };
        let any_diff = match arena.binary(SymBinaryOp::BoolOr, ne_a, ne_v) {
            Ok(d) => d,
            Err(err) => return PairCheck::Unknown(err.to_string()),
        };
        let mut q = combined_pc.to_vec();
        q.push(any_diff);
        match solver.check_sat(arena, &q, timeout_ms) {
            SolverResult::Unsat => {}
            SolverResult::Sat(model) => {
                let oa = arena.eval(ao, &model);
                let ov = arena.eval(vo, &model);
                let ca = arena.eval(ac, &model);
                let cv = arena.eval(vc, &model);
                return PairCheck::Diverged(
                    format!("store[{idx}] address or value differs"),
                    Counterexample {
                        inputs: model,
                        stdin: Vec::new(),
                        orig_summary: format!("store[{idx}] addr={oa:?} val={ov:?}"),
                        cand_summary: format!("store[{idx}] addr={ca:?} val={cv:?}"),
                        shrink_steps: 0,
                    },
                );
            }
            SolverResult::Unknown(msg) => return PairCheck::Unknown(msg),
        }
    }

    PairCheck::Equal
}

/// Single test vector fed to [`verify_f3`] (missing fields default to empty).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct DiffInput {
    /// Named integer/register arguments (e.g. `"arg0" -> 42`).
    pub args: BTreeMap<String, u128>,
    /// Optional raw stdin byte buffer.
    pub stdin: Vec<u8>,
}

/// Observable execution trace returned by each runner in [`verify_f3`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffTrace {
    /// Optional return register value.
    pub ret: Option<u128>,
    /// Observable memory writes `(addr, bytes)`.
    pub mem_writes: Vec<(Address, Vec<u8>)>,
    /// Captured stdout bytes.
    pub stdout: Vec<u8>,
    /// Captured syscall sequence `(syscall_num, ret_val)`.
    pub syscalls: Vec<(u64, u64)>,
    /// Optional process exit status.
    pub exit_code: Option<i32>,
}

/// **F3:** Differential execution comparing `orig_fn` against `cand_fn` across `inputs`.
///
/// Any diverging input is deterministically shrunk (binary search on integer args toward `0`,
/// plus prefix/element reduction on `stdin`) to yield a minimal counterexample.
pub fn verify_f3<FO, FC>(
    orig_fn: FO,
    cand_fn: FC,
    inputs: &[DiffInput],
    max_insns: u64,
) -> RungOutcome
where
    FO: Fn(&DiffInput, u64) -> Result<DiffTrace, QueryError>,
    FC: Fn(&DiffInput, u64) -> Result<DiffTrace, QueryError>,
{
    if inputs.is_empty() {
        return RungOutcome {
            rung: Rung::F3,
            status: RungStatus::Inconclusive {
                reason: "no differential inputs provided".to_string(),
            },
            score_bps: None,
        };
    }
    for input in inputs {
        let orig_res = orig_fn(input, max_insns);
        let cand_res = cand_fn(input, max_insns);
        match (orig_res, cand_res) {
            (Ok(ot), Ok(ct)) => {
                if ot != ct {
                    let (shrunk, so, sc, steps) =
                        shrink_counterexample(&orig_fn, &cand_fn, input, ot, ct, max_insns);
                    let reason = describe_trace_diff(&so, &sc);
                    return RungOutcome {
                        rung: Rung::F3,
                        status: RungStatus::Fail {
                            reason,
                            counterexample: Some(Counterexample {
                                inputs: shrunk.args,
                                stdin: shrunk.stdin,
                                orig_summary: format!("{so:?}"),
                                cand_summary: format!("{sc:?}"),
                                shrink_steps: steps,
                            }),
                        },
                        score_bps: None,
                    };
                }
            }
            (Err(e1), Err(e2)) => {
                return RungOutcome {
                    rung: Rung::F3,
                    status: RungStatus::Inconclusive {
                        reason: format!("both runners errored: orig={e1}; cand={e2}"),
                    },
                    score_bps: None,
                };
            }
            (Err(e), Ok(ct)) => {
                return RungOutcome {
                    rung: Rung::F3,
                    status: RungStatus::Fail {
                        reason: format!("orig runner errored while cand succeeded: {e}"),
                        counterexample: Some(Counterexample {
                            inputs: input.args.clone(),
                            stdin: input.stdin.clone(),
                            orig_summary: format!("err={e}"),
                            cand_summary: format!("{ct:?}"),
                            shrink_steps: 0,
                        }),
                    },
                    score_bps: None,
                };
            }
            (Ok(ot), Err(e)) => {
                return RungOutcome {
                    rung: Rung::F3,
                    status: RungStatus::Fail {
                        reason: format!("cand runner errored while orig succeeded: {e}"),
                        counterexample: Some(Counterexample {
                            inputs: input.args.clone(),
                            stdin: input.stdin.clone(),
                            orig_summary: format!("{ot:?}"),
                            cand_summary: format!("err={e}"),
                            shrink_steps: 0,
                        }),
                    },
                    score_bps: None,
                };
            }
        }
    }
    RungOutcome {
        rung: Rung::F3,
        status: RungStatus::Pass {
            detail: format!("all {} differential input(s) matched", inputs.len()),
        },
        score_bps: Some(10_000),
    }
}

fn describe_trace_diff(a: &DiffTrace, b: &DiffTrace) -> String {
    let mut parts = Vec::new();
    if a.ret != b.ret {
        parts.push(format!("ret {:?} != {:?}", a.ret, b.ret));
    }
    if a.mem_writes != b.mem_writes {
        parts.push("memory writes differ".to_string());
    }
    if a.stdout != b.stdout {
        parts.push("stdout differs".to_string());
    }
    if a.syscalls != b.syscalls {
        parts.push("syscall trace differs".to_string());
    }
    if a.exit_code != b.exit_code {
        parts.push(format!("exit_code {:?} != {:?}", a.exit_code, b.exit_code));
    }
    if parts.is_empty() {
        "trace diverged".to_string()
    } else {
        parts.join("; ")
    }
}

fn shrink_counterexample<FO, FC>(
    orig_fn: &FO,
    cand_fn: &FC,
    initial: &DiffInput,
    mut best_orig: DiffTrace,
    mut best_cand: DiffTrace,
    max_insns: u64,
) -> (DiffInput, DiffTrace, DiffTrace, usize)
where
    FO: Fn(&DiffInput, u64) -> Result<DiffTrace, QueryError>,
    FC: Fn(&DiffInput, u64) -> Result<DiffTrace, QueryError>,
{
    let mut best = initial.clone();
    let mut steps = 0usize;
    let keys: Vec<String> = best.args.keys().cloned().collect();

    let test_cand =
        |cand: &DiffInput, bo: &mut DiffTrace, bc: &mut DiffTrace, st: &mut usize| -> bool {
            if let (Ok(o), Ok(c)) = (orig_fn(cand, max_insns), cand_fn(cand, max_insns))
                && o != c
            {
                *bo = o;
                *bc = c;
                *st += 1;
                return true;
            }
            false
        };

    for key in &keys {
        let cur = best.args[key];
        if cur == 0 {
            continue;
        }
        // Try 0 directly first.
        let mut probe = best.clone();
        probe.args.insert(key.clone(), 0);
        if test_cand(&probe, &mut best_orig, &mut best_cand, &mut steps) {
            best = probe;
            continue;
        }
        // Binary search in `[0, cur]` toward the smallest failing value.
        let mut lo = 0u128;
        let mut hi = cur;
        let mut budget = 128usize;
        while lo + 1 < hi && budget > 0 {
            budget -= 1;
            let mid = lo + (hi - lo) / 2;
            let mut p = best.clone();
            p.args.insert(key.clone(), mid);
            if test_cand(&p, &mut best_orig, &mut best_cand, &mut steps) {
                hi = mid;
                best = p;
            } else {
                lo = mid;
            }
        }
        // Also try `hi - 1` once if not yet tested.
        if hi > 1 {
            let mut p = best.clone();
            p.args.insert(key.clone(), hi - 1);
            if test_cand(&p, &mut best_orig, &mut best_cand, &mut steps) {
                best = p;
            }
        }
    }

    // Shrink `stdin` by binary-searching its prefix length.
    if !best.stdin.is_empty() {
        let mut lo = 0usize;
        let mut hi = best.stdin.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let mut p = best.clone();
            p.stdin.truncate(mid);
            if test_cand(&p, &mut best_orig, &mut best_cand, &mut steps) {
                hi = mid;
                best = p;
            } else {
                lo = mid + 1;
            }
        }
    }

    (best, best_orig, best_cand, steps)
}
