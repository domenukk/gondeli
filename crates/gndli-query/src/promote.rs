//! General clean-room [`SinkOracle`] definitions and `F1 -> F2 -> F3` CWE finding promotion.
//!
//! A finding is promoted to [`FindingFidelity::F3`] **only** when concrete execution in
//! `gndli-emu` (with [`crate::plt_stubs::PltStubHandler`] + `AsanLite`) triggers a matching [`SinkOracle`]
//! condition or a real `EmuExit::SanitizerTrap` — mere reachability stays `F1`/`F2`!

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{Address, ProgramView};
use gndli_emu::{Emulator, SanitizerKind};
use gndli_ir::MidFunc;
use gndli_sleigh::CompiledIsa;

use crate::cwe::{Finding, FindingFidelity};
use crate::error::QueryError;
use crate::plt_stubs::{PltTrace, format_arg_index};
pub use crate::promote_probe::{
    ProbeArg, ProbeInput, ProbeOutcome, PromotionConfig, PromotionResult,
    contains_format_specifier, contains_shell_metachar,
};
use crate::promote_probe::{
    ProbeHarness, apply_feedback, build_candidate_probes, collect_arith_bps, infer_slot_spans,
    truncate_preview,
};
use crate::smt::SymSolver;
use crate::symbex::{ConcolicConfig, ConcolicEngine, SymTarget, Witness};

/// Predicate distinguishing a true concrete vulnerability trigger from benign sink reachability.
pub trait SinkOracle: Send + Sync {
    /// Inspect post-execution emulator state, [`PltTrace`], and `finding`.
    /// Return `Some(reason)` **only** when a concrete violation occurred (never for mere reach).
    fn check(&self, emu: &Emulator, trace: &PltTrace, finding: &Finding) -> Option<String>;
}

/// Oracle for `CWE-121` (stack-based buffer overflow): detects `memcpy`/`memmove`/`strcpy`/
/// `strncpy`/`strcat`/`sprintf`/`gets` writes exceeding the target stack slot or saved FP/RA.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cwe121Oracle;

impl SinkOracle for Cwe121Oracle {
    fn check(&self, _emu: &Emulator, trace: &PltTrace, _finding: &Finding) -> Option<String> {
        for ev in &trace.events {
            let Some(slot_sz) = ev.stack_slot_hint else {
                continue;
            };
            if slot_sz == 0 {
                continue;
            }
            let write_len = match ev.callee.as_str() {
                "memcpy" | "memmove" | "strncpy" | "strncat" => ev.args.get(2).copied(),
                "strcpy" | "strcat" => ev.str_args.get(&1).map(|s| s.len() as u64 + 1),
                "sprintf" | "vsprintf" | "gets" => ev.str_args.get(&0).map(|s| s.len() as u64 + 1),
                _ => None,
            };
            if let Some(n) = write_len
                && n > slot_sz
            {
                let dst = ev.args.first().copied().unwrap_or(0);
                return Some(format!(
                    "stack buffer write via `{}` of {n} byte(s) to {dst:#x} exceeds slot/frame bound {slot_sz} byte(s)",
                    ev.callee
                ));
            }
        }
        None
    }
}

/// Oracle for `CWE-190` (integer overflow/wraparound): detects widened arithmetic exceeding
/// the target bit-width (`u32::MAX`/`u64::MAX`) or overflowing `calloc(n, m)`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cwe190Oracle;

impl SinkOracle for Cwe190Oracle {
    fn check(&self, emu: &Emulator, trace: &PltTrace, _finding: &Finding) -> Option<String> {
        if let Some(ov) = trace
            .overflows
            .iter()
            .find(|o| o.full != o.truncated || o.op == "shl")
        {
            return Some(format!(
                "integer overflow in `{}` at {} ({}-bit): {} op {} = {} wraps to {}",
                ov.op, ov.addr, ov.width_bits, ov.lhs, ov.rhs, ov.full, ov.truncated
            ));
        }
        let max_size: u128 = if emu.isa_info().addr_bits <= 32 {
            u128::from(u32::MAX)
        } else {
            u128::from(u64::MAX)
        };
        for ev in &trace.events {
            if ev.callee == "calloc" {
                let a = u128::from(ev.args.first().copied().unwrap_or(0));
                let b = u128::from(ev.args.get(1).copied().unwrap_or(0));
                if a.saturating_mul(b) > max_size {
                    return Some(format!("calloc({a}, {b}) product overflows {max_size}"));
                }
            }
        }
        None
    }
}

/// Oracle for `CWE-134` (externally controlled format string): detects `printf`-family calls
/// whose format-string pointer is writable/non-RO (or tainted) AND contains a `%` specifier.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cwe134Oracle;

impl SinkOracle for Cwe134Oracle {
    fn check(&self, _emu: &Emulator, trace: &PltTrace, _finding: &Finding) -> Option<String> {
        for ev in &trace.events {
            let Some(fmt_idx) = format_arg_index(&ev.callee, ev.is_fortified) else {
                continue;
            };
            let fmt_ptr = ev.args.get(fmt_idx).copied().unwrap_or(0);
            if fmt_ptr == 0 {
                continue;
            }
            let Some(fmt) = ev.str_args.get(&fmt_idx) else {
                continue;
            };
            let non_ro = !trace.is_readonly(fmt_ptr);
            let tainted = trace.is_tainted(fmt_ptr);
            if (non_ro || tainted) && contains_format_specifier(fmt) {
                return Some(format!(
                    "non-constant format string `{}` ({fmt_ptr:#x}) passed to `{}`",
                    truncate_preview(fmt, 48),
                    ev.callee
                ));
            }
        }
        None
    }
}

/// Oracle for `CWE-416` (use-after-free / double-free): fires strictly on `AsanLite`
/// `AsanUseAfterFree` or `AsanDoubleFree` traps.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cwe416Oracle;

impl SinkOracle for Cwe416Oracle {
    fn check(&self, _emu: &Emulator, trace: &PltTrace, _finding: &Finding) -> Option<String> {
        if let Some((kind, addr, ref detail)) = trace.sanitizer_trap
            && matches!(
                kind,
                SanitizerKind::AsanUseAfterFree | SanitizerKind::AsanDoubleFree
            )
        {
            return Some(format!("sanitizer trap `{kind}` at {addr:#x}: {detail}"));
        }
        None
    }
}

/// Oracle for `CWE-078` (OS command injection): detects virtual `system`/`popen`/`exec*`
/// calls whose command buffer is tainted/writable and contains shell metacharacters.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cwe078Oracle;

impl SinkOracle for Cwe078Oracle {
    fn check(&self, _emu: &Emulator, trace: &PltTrace, _finding: &Finding) -> Option<String> {
        for ev in &trace.events {
            if !matches!(
                ev.callee.as_str(),
                "system" | "popen" | "execve" | "execl" | "execlp" | "execvp"
            ) {
                continue;
            }
            let cmd_ptr = ev.args.first().copied().unwrap_or(0);
            if cmd_ptr == 0 {
                continue;
            }
            let Some(cmd) = ev.str_args.get(&0) else {
                continue;
            };
            let controlled = if trace.tainted_ranges.is_empty() {
                !trace.is_readonly(cmd_ptr)
            } else {
                trace.is_tainted(cmd_ptr)
            };
            if controlled && contains_shell_metachar(cmd) {
                return Some(format!(
                    "tainted shell command `{}` passed to virtual `{}`",
                    truncate_preview(cmd, 64),
                    ev.callee
                ));
            }
        }
        None
    }
}

/// Return the built-in [`SinkOracle`] corresponding to `finding`'s rule/CWE, if supported.
#[must_use]
pub fn default_oracle_for_finding(finding: &Finding) -> Option<Box<dyn SinkOracle>> {
    let key = finding.cwe.as_deref().unwrap_or(finding.rule_id.as_str());
    match key {
        "CWE-121" => Some(Box::new(Cwe121Oracle)),
        "CWE-190" => Some(Box::new(Cwe190Oracle)),
        "CWE-134" => Some(Box::new(Cwe134Oracle)),
        "CWE-416" => Some(Box::new(Cwe416Oracle)),
        "CWE-078" => Some(Box::new(Cwe078Oracle)),
        _ => None,
    }
}

/// Execute a single concrete [`ProbeInput`] against `func` in `view` with
/// [`crate::plt_stubs::PltStubHandler`] + `AsanLite` and evaluate `oracle` (useful for
/// safe-input negative verification tests).
#[allow(clippy::too_many_arguments)] // HYGIENE: explicit test/verification probe helper
pub fn evaluate_probe(
    view: &ProgramView,
    isa: &CompiledIsa,
    func: &MidFunc,
    finding: &Finding,
    input: &ProbeInput,
    oracle: &dyn SinkOracle,
    max_insns: u64,
    enable_asan: bool,
) -> Result<ProbeOutcome, QueryError> {
    let mut harness = ProbeHarness::new(view, isa, enable_asan)?;
    let slot_spans = infer_slot_spans(func);
    let arith_bps = if finding.rule_id == "CWE-190" {
        collect_arith_bps(func, finding.site_addr)
    } else {
        BTreeSet::new()
    };
    let (exit, model, argv_used, env_used) =
        harness.run_once(func.entry_addr, &slot_spans, &arith_bps, input, max_insns)?;
    let oracle_reason = oracle.check(&harness.emu, harness.stubs.trace(), finding);
    Ok(ProbeOutcome {
        exit,
        oracle_reason,
        trace_events: harness.stubs.trace().events.len(),
        model,
        env_used,
        argv_used,
    })
}

/// Attempt to promote a batch of static [`Finding`]s from `F1` to `F2`/`F3` using bounded
/// concolic solving (`solver`), CWE-class seed probes, CmpLog/`getenv` feedback, and concrete
/// execution in `gndli-emu` with [`crate::plt_stubs::PltStubHandler`] + `AsanLite`.
///
/// Findings whose oracle never fires strictly remain `F1` (or `F2` if an SMT witness reached
/// `site_addr`) — **never** `F3`.
#[must_use]
pub fn promote_cwe_findings(
    view: &ProgramView,
    isa: &CompiledIsa,
    funcs: &[&MidFunc],
    findings: &[Finding],
    solver: &dyn SymSolver,
    cfg: &PromotionConfig,
) -> Vec<PromotionResult> {
    let func_map: BTreeMap<Address, &MidFunc> = funcs.iter().map(|&f| (f.entry_addr, f)).collect();
    let has_promotable = findings
        .iter()
        .any(|f| default_oracle_for_finding(f).is_some() && func_map.contains_key(&f.func_addr));
    let mut harness_err: Option<String> = None;
    let mut harness = if has_promotable {
        match ProbeHarness::new(view, isa, cfg.enable_asan) {
            Ok(h) => Some(h),
            Err(err) => {
                harness_err = Some(err.to_string());
                None
            }
        }
    } else {
        None
    };

    let mut results = Vec::with_capacity(findings.len());
    for finding in findings {
        let Some(oracle) = default_oracle_for_finding(finding) else {
            results.push(unchanged_result(finding));
            continue;
        };
        let Some(&func) = func_map.get(&finding.func_addr) else {
            results.push(unchanged_result(finding));
            continue;
        };
        let Some(ref mut h) = harness else {
            let mut res = unchanged_result(finding);
            if let Some(ref msg) = harness_err {
                res.finding
                    .evidence
                    .push(format!("emu:harness_unavailable({msg})"));
            }
            results.push(res);
            continue;
        };
        results.push(promote_one(
            h,
            view,
            func,
            &func_map,
            finding,
            oracle.as_ref(),
            solver,
            cfg,
        ));
    }
    results
}

fn unchanged_result(finding: &Finding) -> PromotionResult {
    PromotionResult {
        finding: finding.clone(),
        witness: None,
        oracle_reason: None,
        probes_run: 0,
        trace_events: 0,
        env_used: BTreeMap::new(),
        argv_used: Vec::new(),
    }
}

#[allow(clippy::too_many_arguments)] // HYGIENE: internal per-finding promotion driver
fn promote_one(
    harness: &mut ProbeHarness,
    view: &ProgramView,
    func: &MidFunc,
    func_map: &BTreeMap<Address, &MidFunc>,
    finding: &Finding,
    oracle: &dyn SinkOracle,
    solver: &dyn SymSolver,
    cfg: &PromotionConfig,
) -> PromotionResult {
    let mut updated = finding.clone();
    let mut f2_witness: Option<Witness> = None;

    if cfg.enable_concolic {
        let ccfg = ConcolicConfig {
            max_paths: 128,
            max_depth: 64,
            max_loop_unroll: 8,
            solver_timeout_ms: cfg.solver_timeout_ms,
            prune_infeasible_branches: false,
            max_call_depth: cfg.max_call_depth,
            ..ConcolicConfig::default()
        };
        let engine = ConcolicEngine::new(ccfg);
        if let Ok(rep) = engine.explore_interproc(
            func,
            Some(view),
            func_map,
            SymTarget::Site(finding.site_addr),
            solver,
        ) && let Some(w) = rep.witnesses.into_iter().next()
        {
            if updated.fidelity < FindingFidelity::F2 {
                updated.fidelity = FindingFidelity::F2;
            }
            updated.evidence.push(format!(
                "smt:witness({} constraints, model={:?})",
                w.path_constraints, w.model
            ));
            f2_witness = Some(w);
        }
    }

    let slot_spans = infer_slot_spans(func);
    let arith_bps = if finding.rule_id == "CWE-190" {
        collect_arith_bps(func, finding.site_addr)
    } else {
        BTreeSet::new()
    };
    let seeds = build_candidate_probes(
        view,
        func,
        &finding.rule_id,
        f2_witness.as_ref(),
        solver,
        cfg.solver_timeout_ms,
        &cfg.env,
    );
    let mut probes_run = 0usize;
    let mut last_events = 0usize;

    'outer: for seed in seeds.into_iter().take(cfg.max_probes_per_finding) {
        let mut cur = seed;
        let mut env_sentinels: BTreeMap<String, String> = BTreeMap::new();
        for _round in 0..cfg.max_feedback_rounds.max(1) {
            probes_run += 1;
            let Ok((_exit, model, argv_used, env_used)) = harness.run_once(
                func.entry_addr,
                &slot_spans,
                &arith_bps,
                &cur,
                cfg.max_insns,
            ) else {
                break;
            };
            last_events = harness.stubs.trace().events.len();
            if let Some(reason) = oracle.check(&harness.emu, harness.stubs.trace(), finding) {
                if updated.fidelity < FindingFidelity::F3 {
                    updated.fidelity = FindingFidelity::F3;
                }
                updated.evidence.push(format!("oracle:{}", reason));
                if !argv_used.is_empty() {
                    updated.evidence.push(format!("witness:argv={argv_used:?}"));
                }
                if !env_used.is_empty() {
                    updated.evidence.push(format!("witness:env={env_used:?}"));
                }
                let witness = Witness {
                    target: SymTarget::Site(finding.site_addr),
                    model,
                    path_blocks: f2_witness
                        .as_ref()
                        .map_or_else(Vec::new, |w| w.path_blocks.clone()),
                    path_constraints: f2_witness.as_ref().map_or(0, |w| w.path_constraints),
                };
                return PromotionResult {
                    finding: updated,
                    witness: Some(witness),
                    oracle_reason: Some(reason),
                    probes_run,
                    trace_events: last_events,
                    env_used,
                    argv_used,
                };
            }
            if !apply_feedback(&mut cur, &harness.stubs, &mut env_sentinels) {
                continue 'outer;
            }
        }
    }

    PromotionResult {
        finding: updated,
        witness: f2_witness,
        oracle_reason: None,
        probes_run,
        trace_events: last_events,
        env_used: BTreeMap::new(),
        argv_used: Vec::new(),
    }
}
