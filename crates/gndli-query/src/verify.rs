//! F0–F5 decompilation, equivalence, and anti-gaming verifier.
//!
//! Aligned with `docs/HILLCLIMB.md` §2 and `docs/research/static_decompiler_audit.md` §6.6:
//! - [`RungStatus::is_verified`] returns `true` **only** for [`RungStatus::Pass`] — never
//!   for [`RungStatus::Inconclusive`].
//! - F0 exemptions must be grounded strictly in [`ProgramView`] facts.
//! - F2 returns `Inconclusive` whenever symbolic exploration hits a budget or encounters an
//!   unmodeled operation without first finding a concrete counterexample.
//! - F3 shrinks any failing differential counterexample via deterministic binary search.

use core::fmt;
use core::fmt::Write as _;
use std::collections::BTreeMap;

use gndli_core::{
    Address, FastMap, FastSet, FuncId, Perms, ProgramView, ProvenanceKind, RevisionId, SymbolKind,
    new_fast_map, new_fast_set,
};
use gndli_decomp::{ExemptionKind, F0Accounting, F0Status, classify_exemption, sanitize_c_ident};
use gndli_emu::{EmuSnapshot, Emulator, TtdCursor, TtdLog, TtdSession};
use gndli_ir::{CallTarget, EffectOp, MidFunc, PureExpr, Terminator};
use serde::{Deserialize, Serialize};

use crate::error::QueryError;
pub use crate::verify_equiv::{
    DiffInput, DiffTrace, verify_f2, verify_f2_auto, verify_f2_with_backend, verify_f3,
};
pub use crate::verify_recomp::{
    BuildProfile, DiffCaseVerdict, DiffOracleCase, ExternalOracle, GONDELI_ELF_NOTE_NAME,
    GONDELI_ELF_NOTE_TYPE, MAX_ELF_NOTE_BYTES, MAX_MMIO_EVENTS, MmioRecordEvent, MmioRecorder,
    QemuOracleCase, QemuOracleResult, RecompProvenance, VerifyRecompReport,
    decode_gondeli_elf_note, encode_gondeli_elf_note, fail_closed_if_unverified,
};
#[cfg(not(target_arch = "wasm32"))]
pub use crate::verify_recomp::{
    QemuCliOracle, VerifyRecompConfig, VerifyRecompEngine, VerifyRecompInputs,
};

/// Verification ladder rung (`F0` lowest .. `F5` highest).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Rung {
    /// Complete symbol accounting (every non-exempt function exported; exemptions grounded).
    F0,
    /// Structural similarity score in basis points (`0..=10_000`).
    F1,
    /// Bounded symbolic effect equivalence.
    F2,
    /// Differential execution with deterministic counterexample shrinking.
    F3,
    /// Whole-program parity and deterministic TTD replay verification.
    F4,
    /// Pinned-address cross-target relink span & overlap verification.
    F5,
}

impl fmt::Display for Rung {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::F0 => "F0",
            Self::F1 => "F1",
            Self::F2 => "F2",
            Self::F3 => "F3",
            Self::F4 => "F4",
            Self::F5 => "F5",
        };
        f.write_str(s)
    }
}

/// Concrete counterexample witnessing a failure on `F2` or `F3`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Counterexample {
    /// Input variable/argument values that trigger the divergence (shrunk on `F3`).
    pub inputs: BTreeMap<String, u128>,
    /// Optional shrunk raw stdin bytes (for `F3`).
    pub stdin: Vec<u8>,
    /// Summary of the original behavior.
    pub orig_summary: String,
    /// Summary of the candidate behavior.
    pub cand_summary: String,
    /// Number of successful delta-shrinking steps applied.
    pub shrink_steps: usize,
}

/// Result status for a single [`Rung`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RungStatus {
    /// Rung verified with no counterexample or unmodeled truncation.
    Pass {
        /// Short machine-derived summary.
        detail: String,
    },
    /// Rung refuted (with optional concrete counterexample).
    Fail {
        /// Explanation of the violation or divergence.
        reason: String,
        /// Optional concrete counterexample.
        counterexample: Option<Counterexample>,
    },
    /// Rung could not be proved or refuted (counts strictly as **unverified**).
    Inconclusive {
        /// Reason verification stopped short of a proof.
        reason: String,
    },
}

impl RungStatus {
    /// Return `true` **only** when `self` is [`RungStatus::Pass`] — never `Inconclusive`.
    #[must_use]
    pub const fn is_verified(&self) -> bool {
        matches!(self, Self::Pass { .. })
    }

    /// Return `true` when `self` is [`RungStatus::Fail`].
    #[must_use]
    pub const fn is_fail(&self) -> bool {
        matches!(self, Self::Fail { .. })
    }

    /// Return `true` when `self` is [`RungStatus::Inconclusive`].
    #[must_use]
    pub const fn is_inconclusive(&self) -> bool {
        matches!(self, Self::Inconclusive { .. })
    }
}

/// Outcome of evaluating one [`Rung`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RungOutcome {
    /// Evaluated rung.
    pub rung: Rung,
    /// Verification status.
    pub status: RungStatus,
    /// Optional normalized score in basis points (`0..=10_000`, populated on `F1`).
    pub score_bps: Option<u16>,
}

/// Revision-keyed, BLAKE3-authenticated verification report across F0–F5.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifyReport {
    /// `ProgramDb` revision against which verification was executed.
    pub revision: RevisionId,
    /// Human-readable subject identifier (function name or binary label).
    pub subject: String,
    /// Outcomes sorted canonically by [`Rung`].
    pub outcomes: Vec<RungOutcome>,
    /// Canonical 256-bit BLAKE3 digest of `(revision, subject, outcomes)`.
    pub digest: [u8; 32],
}

impl VerifyReport {
    /// Construct a new [`VerifyReport`] with canonically sorted outcomes and computed digest.
    #[must_use]
    pub fn new(
        revision: RevisionId,
        subject: impl Into<String>,
        mut outcomes: Vec<RungOutcome>,
    ) -> Self {
        outcomes.sort_by_key(|o| o.rung);
        let subject = subject.into();
        let mut report = Self {
            revision,
            subject,
            outcomes,
            digest: [0u8; 32],
        };
        report.digest = report.compute_digest();
        report
    }

    /// Return the highest [`Rung`] whose status is [`RungStatus::Pass`].
    #[must_use]
    pub fn highest_passed_rung(&self) -> Option<Rung> {
        self.outcomes
            .iter()
            .filter(|o| o.status.is_verified())
            .map(|o| o.rung)
            .max()
    }

    /// Recompute the deterministic BLAKE3 digest of this report.
    #[must_use]
    pub fn compute_digest(&self) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(b"gndli-query::VerifyReport::v1\0");
        h.update(&self.revision.seq.to_le_bytes());
        h.update(&self.revision.digest);
        h.update(&(self.subject.len() as u64).to_le_bytes());
        h.update(self.subject.as_bytes());
        match postcard::to_allocvec(&self.outcomes) {
            Ok(bytes) => {
                h.update(&bytes);
            }
            Err(err) => {
                h.update(b"ERR:");
                h.update(err.to_string().as_bytes());
            }
        }
        *h.finalize().as_bytes()
    }
}

/// **F0:** Verify that every function in `view` is accounted for in `accounting`, every
/// non-exempt function maps to a unique non-empty exported symbol, and every exemption
/// ([`ExemptionKind`]) is grounded strictly in [`ProgramView`] facts.
#[must_use]
pub fn verify_f0(view: &ProgramView, accounting: &F0Accounting) -> RungOutcome {
    let mut violations: Vec<String> = Vec::new();
    let mut exported_syms: FastMap<&str, FuncId> = new_fast_map();
    let mut real_ids: FastSet<FuncId> = new_fast_set();

    for func in view.functions() {
        let _ins = real_ids.insert(func.id);
        let Some(entry) = accounting.entries.get(&func.id) else {
            violations.push(format!(
                "missing function {} `{}` at {}",
                func.id, func.name, func.entry
            ));
            continue;
        };
        if entry.entry != func.entry {
            violations.push(format!(
                "entry address mismatch for {}: expected {}, got {}",
                func.id, func.entry, entry.entry
            ));
        }
        match &entry.status {
            F0Status::Exported { symbol } => {
                if symbol.trim().is_empty() {
                    violations.push(format!("empty exported symbol for {}", func.id));
                } else if let Some(&prev) = exported_syms.get(symbol.as_str()) {
                    violations.push(format!(
                        "duplicate exported symbol `{symbol}` shared by {prev} and {}",
                        func.id
                    ));
                } else {
                    exported_syms.insert(symbol.as_str(), func.id);
                }
            }
            F0Status::Exempt { kind, evidence } => {
                if evidence.trim().is_empty() {
                    violations.push(format!("empty exemption evidence for {}", func.id));
                }
                let grounded = match kind {
                    ExemptionKind::Thunk => func.is_thunk && func.size.is_none_or(|s| s <= 32),
                    ExemptionKind::External => {
                        view.symbols_at(func.entry)
                            .iter()
                            .any(|s| s.kind == SymbolKind::Import)
                            || view.segment_at(func.entry).is_none()
                    }
                    ExemptionKind::LibraryFid => {
                        func.provenance.kind == ProvenanceKind::SignatureMatch
                    }
                    ExemptionKind::DeadCode => func.size == Some(0),
                    ExemptionKind::DataInCode => {
                        let is_mapping = matches!(func.name.as_str(), "$a" | "$t" | "$d" | "$x")
                            || func.name.starts_with("$a.")
                            || func.name.starts_with("$t.")
                            || func.name.starts_with("$d.")
                            || func.name.starts_with("$x.");
                        let non_exec = view
                            .segment_at(func.entry)
                            .is_some_and(|seg| !seg.perms.contains(Perms::EXECUTE));
                        is_mapping || non_exec
                    }
                    ExemptionKind::CompilerRuntime => {
                        matches!(
                            classify_exemption(func, view),
                            Some((ExemptionKind::CompilerRuntime, _))
                        )
                    }
                };
                if !grounded {
                    violations.push(format!(
                        "ungrounded {kind:?} exemption for {} `{}` at {}",
                        func.id, func.name, func.entry
                    ));
                }
            }
        }
    }

    for &fid in accounting.entries.keys() {
        if !real_ids.contains(&fid) {
            violations.push(format!("phantom accounting entry for unknown {fid}"));
        }
    }

    let status = if violations.is_empty() {
        RungStatus::Pass {
            detail: format!(
                "{} functions accounted ({} exported, {} exempt)",
                accounting.entries.len(),
                accounting.exported_count(),
                accounting.exempt_count()
            ),
        }
    } else {
        RungStatus::Fail {
            reason: violations.join("; "),
            counterexample: None,
        }
    };
    RungOutcome {
        rung: Rung::F0,
        status,
        score_bps: Some(if violations.is_empty() { 10_000 } else { 0 }),
    }
}

/// **F1:** Compute normalized structural similarity between `orig_mid` and `cand_mid` in basis
/// points (`0..=10_000`), comparing blocks, edges, call-edge multisets, load/store widths,
/// and constant multisets.
#[must_use]
pub fn verify_f1(orig_mid: &MidFunc, cand_mid: &MidFunc) -> RungOutcome {
    verify_f1_with_threshold(orig_mid, cand_mid, 0)
}

/// Variant of [`verify_f1`] failing when the structural similarity falls strictly below `min_bps`.
#[must_use]
pub fn verify_f1_with_threshold(
    orig_mid: &MidFunc,
    cand_mid: &MidFunc,
    min_bps: u16,
) -> RungOutcome {
    if orig_mid.blocks.is_empty() && cand_mid.blocks.is_empty() {
        return RungOutcome {
            rung: Rung::F1,
            status: RungStatus::Inconclusive {
                reason: "both functions contain zero blocks".to_string(),
            },
            score_bps: None,
        };
    }
    let f_orig = StructuralProfile::from_mid(orig_mid);
    let f_cand = StructuralProfile::from_mid(cand_mid);

    let s_blocks = scalar_dice_bps(f_orig.blocks, f_cand.blocks);
    let s_edges = scalar_dice_bps(f_orig.edges, f_cand.edges);
    let s_calls = multiset_dice_bps(&f_orig.calls, &f_cand.calls);
    let s_mem = multiset_dice_bps(&f_orig.mem_widths, &f_cand.mem_widths);
    let s_consts = multiset_dice_bps(&f_orig.consts, &f_cand.consts);
    let s_ops = multiset_dice_bps(&f_orig.op_tags, &f_cand.op_tags);

    let score = ((u32::from(s_blocks) * 15
        + u32::from(s_edges) * 15
        + u32::from(s_calls) * 20
        + u32::from(s_mem) * 15
        + u32::from(s_consts) * 20
        + u32::from(s_ops) * 15)
        / 100) as u16;

    let status = if score >= min_bps {
        RungStatus::Pass {
            detail: format!(
                "structural similarity {score}/10000 bps (blocks={s_blocks}, edges={s_edges}, calls={s_calls}, mem={s_mem}, consts={s_consts}, ops={s_ops})"
            ),
        }
    } else {
        RungStatus::Fail {
            reason: format!("structural similarity {score} bps < threshold {min_bps} bps"),
            counterexample: None,
        }
    };
    RungOutcome {
        rung: Rung::F1,
        status,
        score_bps: Some(score),
    }
}

struct StructuralProfile {
    blocks: usize,
    edges: usize,
    calls: FastMap<Option<u64>, usize>,
    mem_widths: FastMap<(bool, u32), usize>,
    consts: FastMap<(u16, u128), usize>,
    op_tags: FastMap<&'static str, usize>,
}

impl StructuralProfile {
    fn from_mid(mid: &MidFunc) -> Self {
        let mut p = Self {
            blocks: mid.blocks.len(),
            edges: 0,
            calls: new_fast_map(),
            mem_widths: new_fast_map(),
            consts: new_fast_map(),
            op_tags: new_fast_map(),
        };
        for block in mid.blocks.values() {
            match &block.term {
                Terminator::Jump(_) => p.edges += 1,
                Terminator::Branch { .. } => p.edges += 2,
                Terminator::Switch { cases, .. } => p.edges += cases.len() + 1,
                _ => {}
            }
            for &eid in &block.effects {
                let Some(eff) = mid.effects.get(eid.index()) else {
                    continue;
                };
                match eff {
                    EffectOp::Call { target, .. } => {
                        let key = match target {
                            CallTarget::Direct(a) => Some(a.offset),
                            CallTarget::Indirect(_) => None,
                        };
                        *p.calls.entry(key).or_insert(0) += 1;
                        *p.op_tags.entry("call").or_insert(0) += 1;
                    }
                    EffectOp::Load { size, .. } | EffectOp::LoadSlot { size, .. } => {
                        *p.mem_widths.entry((false, *size)).or_insert(0) += 1;
                        *p.op_tags.entry("load").or_insert(0) += 1;
                    }
                    EffectOp::Store { size, .. } | EffectOp::StoreSlot { size, .. } => {
                        *p.mem_widths.entry((true, *size)).or_insert(0) += 1;
                        *p.op_tags.entry("store").or_insert(0) += 1;
                    }
                    EffectOp::Assign { expr, .. } => {
                        let tag = match mid.exprs.get(expr.index()) {
                            Some(PureExpr::Binary { op, .. }) => format_bin_tag(*op),
                            Some(PureExpr::Unary { .. }) => "unary",
                            Some(PureExpr::Const { .. }) => "const",
                            Some(PureExpr::Cast { .. }) => "cast",
                            _ => "assign",
                        };
                        *p.op_tags.entry(tag).or_insert(0) += 1;
                    }
                    EffectOp::CallOther { .. } => {
                        *p.op_tags.entry("callother").or_insert(0) += 1;
                    }
                    EffectOp::Nop => {}
                }
            }
        }
        for expr in &mid.exprs {
            if let PureExpr::Const { bits, value } = expr {
                *p.consts.entry((*bits, *value)).or_insert(0) += 1;
            }
        }
        p
    }
}

const fn format_bin_tag(op: gndli_ir::BinaryOp) -> &'static str {
    use gndli_ir::BinaryOp as B;
    match op {
        B::Add => "add",
        B::Sub => "sub",
        B::Mul => "mul",
        B::UDiv | B::SDiv => "div",
        B::URem | B::SRem => "rem",
        B::BitAnd => "and",
        B::BitOr => "or",
        B::BitXor => "xor",
        B::Shl => "shl",
        B::LShr | B::AShr => "shr",
        _ => "bin",
    }
}

fn scalar_dice_bps(a: usize, b: usize) -> u16 {
    if a == 0 && b == 0 {
        return 10_000;
    }
    ((2 * a.min(b) * 10_000) / (a + b)) as u16
}

fn multiset_dice_bps<K: Eq + core::hash::Hash>(
    a: &FastMap<K, usize>,
    b: &FastMap<K, usize>,
) -> u16 {
    let total_a: usize = a.values().sum();
    let total_b: usize = b.values().sum();
    if total_a == 0 && total_b == 0 {
        return 10_000;
    }
    let mut overlap = 0usize;
    for (k, &ca) in a {
        if let Some(&cb) = b.get(k) {
            overlap += ca.min(cb);
        }
    }
    ((2 * overlap * 10_000) / (total_a + total_b)) as u16
}

/// Captured deterministic TTD run summary compared by [`verify_f4`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtdParityRun {
    /// BLAKE3-authenticated bytes emitted by [`TtdLog::to_bytes`].
    pub log_bytes: Vec<u8>,
    /// Final emulator `state_digest()` at `target_icount`.
    pub final_digest: [u8; 32],
    /// Retired instruction count at the end of the run.
    pub target_icount: u64,
    /// Captured stdout bytes.
    pub stdout: Vec<u8>,
    /// Process exit code.
    pub exit_code: i32,
}

/// **F4:** Verify whole-program parity and authenticated TTD log integrity between two runs.
#[must_use]
pub fn verify_f4(orig_ttd: &TtdParityRun, cand_ttd: &TtdParityRun) -> RungOutcome {
    let orig_log = match TtdLog::from_bytes(&orig_ttd.log_bytes) {
        Ok(l) => l,
        Err(err) => {
            return RungOutcome {
                rung: Rung::F4,
                status: RungStatus::Fail {
                    reason: format!("orig TTD log corrupt: {err}"),
                    counterexample: None,
                },
                score_bps: None,
            };
        }
    };
    let cand_log = match TtdLog::from_bytes(&cand_ttd.log_bytes) {
        Ok(l) => l,
        Err(err) => {
            return RungOutcome {
                rung: Rung::F4,
                status: RungStatus::Fail {
                    reason: format!("cand TTD log corrupt: {err}"),
                    counterexample: None,
                },
                score_bps: None,
            };
        }
    };
    if orig_ttd.exit_code != cand_ttd.exit_code {
        return RungOutcome {
            rung: Rung::F4,
            status: RungStatus::Fail {
                reason: format!(
                    "exit_code mismatch: orig={}, cand={}",
                    orig_ttd.exit_code, cand_ttd.exit_code
                ),
                counterexample: None,
            },
            score_bps: None,
        };
    }
    if orig_ttd.stdout != cand_ttd.stdout {
        return RungOutcome {
            rung: Rung::F4,
            status: RungStatus::Fail {
                reason: "stdout mismatch between original and candidate TTD runs".to_string(),
                counterexample: None,
            },
            score_bps: None,
        };
    }
    if orig_log.events() != cand_log.events() {
        return RungOutcome {
            rung: Rung::F4,
            status: RungStatus::Fail {
                reason: format!(
                    "TTD non-deterministic event log diverged (orig={} events, cand={} events)",
                    orig_log.len(),
                    cand_log.len()
                ),
                counterexample: None,
            },
            score_bps: None,
        };
    }
    if orig_ttd.final_digest != cand_ttd.final_digest {
        return RungOutcome {
            rung: Rung::F4,
            status: RungStatus::Fail {
                reason: "final architectural state digest diverged under TTD replay".to_string(),
                counterexample: None,
            },
            score_bps: None,
        };
    }
    RungOutcome {
        rung: Rung::F4,
        status: RungStatus::Pass {
            detail: format!(
                "TTD parity verified ({} event(s), icount={}/{})",
                orig_log.len(),
                orig_ttd.target_icount,
                cand_ttd.target_icount
            ),
        },
        score_bps: Some(10_000),
    }
}

/// Live **F4** replay helper: record `max_insns` from `initial` via [`TtdSession`], seek back to
/// `min_cursor`, replay to `max_cursor`, and assert bit-exact `state_digest()` equality.
pub fn verify_f4_replay(
    emu: &mut Emulator,
    initial: &EmuSnapshot,
    max_insns: u64,
    checkpoint_interval: u64,
) -> Result<(RungOutcome, [u8; 32], TtdLog), QueryError> {
    emu.restore(initial);
    let mut session = TtdSession::new(initial.clone(), checkpoint_interval);
    let _exit = session.record_run(emu, max_insns);
    let recorded_digest = emu.state_digest();
    let target = session.max_cursor();
    let start: TtdCursor = session.min_cursor();

    let _s0 = session.seek(emu, start)?;
    let _s1 = session.seek(emu, target)?;
    let replayed_digest = emu.state_digest();
    let log = session.log().clone();
    emu.restore(initial);

    let outcome = if recorded_digest == replayed_digest {
        RungOutcome {
            rung: Rung::F4,
            status: RungStatus::Pass {
                detail: format!(
                    "deterministic TTD replay matched at icount={} ({} events)",
                    target.icount,
                    log.len()
                ),
            },
            score_bps: Some(10_000),
        }
    } else {
        RungOutcome {
            rung: Rung::F4,
            status: RungStatus::Fail {
                reason: "TTD replayed state digest mismatch".to_string(),
                counterexample: None,
            },
            score_bps: None,
        }
    };
    Ok((outcome, recorded_digest, log))
}

/// Pinned function/section byte span verified by [`verify_f5`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct PinnedSpan {
    /// Function or section symbol name.
    pub name: String,
    /// Pinned base virtual address.
    pub addr: Address,
    /// Span length in bytes.
    pub size: u64,
}

/// Relink size summary and generated GNU `ld` linker script snippet from [`verify_f5`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RelinkPlan {
    /// GNU `ld`-compatible `SECTIONS` block pinning each candidate span.
    pub linker_script: String,
    /// Sum of original span sizes.
    pub total_orig_bytes: u64,
    /// Sum of candidate span sizes.
    pub total_cand_bytes: u64,
}

/// **F5:** Verify every pinned candidate span fits inside its original span (`cand.size <= orig.size`)
/// without overflow or inter-span overlap, and emit a deterministic linker script snippet.
#[must_use]
pub fn verify_f5(
    orig_spans: &[PinnedSpan],
    cand_spans: &[PinnedSpan],
) -> (RungOutcome, RelinkPlan) {
    let mut matched_cand_indices: FastSet<usize> = new_fast_set();
    let mut cand_by_name: FastMap<&str, (usize, &PinnedSpan)> = new_fast_map();
    let mut cand_by_addr: FastMap<Address, (usize, &PinnedSpan)> = new_fast_map();
    let mut violations = Vec::new();
    let mut placed: Vec<(Address, u64, &str)> = Vec::new();
    let mut total_cand = 0u64;

    for (idx, c) in cand_spans.iter().enumerate() {
        total_cand = total_cand.saturating_add(c.size);
        if cand_by_name.insert(c.name.as_str(), (idx, c)).is_some() {
            violations.push(format!("duplicate candidate span `{}`", c.name));
        }
        let _prev = cand_by_addr.insert(c.addr, (idx, c));
        match c.addr.offset.checked_add(c.size) {
            Some(end) => placed.push((c.addr, end, c.name.as_str())),
            None => violations.push(format!("span `{}` overflows u64 address range", c.name)),
        }
    }

    let mut total_orig = 0u64;
    let mut sorted_orig: Vec<&PinnedSpan> = orig_spans.iter().collect();
    sorted_orig.sort_by(|a, b| a.addr.cmp(&b.addr).then_with(|| a.name.cmp(&b.name)));

    for o in &sorted_orig {
        total_orig = total_orig.saturating_add(o.size);
        let Some(&(c_idx, c)) = cand_by_name
            .get(o.name.as_str())
            .or_else(|| cand_by_addr.get(&o.addr))
        else {
            violations.push(format!(
                "missing candidate span for `{}` at {}",
                o.name, o.addr
            ));
            continue;
        };
        let _ins = matched_cand_indices.insert(c_idx);
        if c.addr != o.addr {
            violations.push(format!(
                "span `{}` address mismatch: expected {}, got {}",
                o.name, o.addr, c.addr
            ));
        }
        if c.size > o.size {
            violations.push(format!(
                "span `{}` exceeds pinned budget: {} > {} bytes (+{} bytes)",
                o.name,
                c.size,
                o.size,
                c.size - o.size
            ));
        }
    }

    for (idx, c) in cand_spans.iter().enumerate() {
        if !matched_cand_indices.contains(&idx) {
            violations.push(format!(
                "unreferenced extra candidate span `{}` at {} ({} bytes)",
                c.name, c.addr, c.size
            ));
        }
    }

    // Check pairwise overlaps among placed spans in the same address space.
    placed.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for pair in placed.windows(2) {
        let (a_addr, a_end, a_name) = pair[0];
        let (b_addr, b_end, b_name) = pair[1];
        if a_addr.space == b_addr.space
            && a_addr.offset < a_end
            && b_addr.offset < b_end
            && b_addr.offset < a_end
        {
            violations.push(format!(
                "candidate spans `{a_name}` and `{b_name}` overlap at {}",
                b_addr
            ));
        }
    }

    let mut script = String::from(
        "/* Auto-generated by gndli-query F5 pinned relink verifier */\nSECTIONS\n{\n",
    );
    for o in &sorted_orig {
        let sym = sanitize_c_ident(&o.name, &format!("fn_{:x}", o.addr.offset));
        let _w = writeln!(
            script,
            "  .text.{sym} {:#x} : {{ KEEP(*(.text.{sym})) }} /* max {} bytes */",
            o.addr.offset, o.size
        );
    }
    script.push_str("}\n");

    let status = if violations.is_empty() {
        RungStatus::Pass {
            detail: format!(
                "{} pinned span(s) fit ({total_cand}/{total_orig} bytes)",
                sorted_orig.len()
            ),
        }
    } else {
        RungStatus::Fail {
            reason: violations.join("; "),
            counterexample: None,
        }
    };
    (
        RungOutcome {
            rung: Rung::F5,
            status,
            score_bps: Some(if violations.is_empty() { 10_000 } else { 0 }),
        },
        RelinkPlan {
            linker_script: script,
            total_orig_bytes: total_orig,
            total_cand_bytes: total_cand,
        },
    )
}
