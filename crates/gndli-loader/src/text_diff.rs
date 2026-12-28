// SPDX-License-Identifier: MIT OR Apache-2.0
//! Shared deterministic unified text-diff helpers and unified [`ProgramDiffSummary`] primitives
//! reused by both `BinDiff` / `BSim` and `jj` revision-diff workflows.
//!
//! Unconditionally available without feature gates, `#![forbid(unsafe_code)]`, and
//! `wasm32-unknown-unknown`-clean.

use core::fmt::Write as _;
use std::collections::BTreeMap;

use gndli_core::{Address, Confidence, Function, ProgramView, ProvenanceKind};
use serde::{Deserialize, Serialize};

use crate::bsim::{BsimDiffReport, CascadeStage};
use crate::bsim_auto::analyze_struct_drift;
use crate::bsim_drift::types_optionally_equal;
use crate::diff::{BinaryDiff, DiffMatchKind};
use crate::migrate::{MigrationPlan, MigrationStatus};

/// Canonical provenance authority rank shared by migration and VCS merge precedence
/// (`User > Agent > DynamicTrace > StaticAnalysis > SignatureMatch > Disassembler > Loader`).
#[must_use]
pub const fn provenance_kind_rank(kind: ProvenanceKind) -> u8 {
    match kind {
        ProvenanceKind::User => 7,
        ProvenanceKind::Agent => 6,
        ProvenanceKind::DynamicTrace => 5,
        ProvenanceKind::StaticAnalysis => 4,
        ProvenanceKind::SignatureMatch => 3,
        ProvenanceKind::Disassembler => 2,
        ProvenanceKind::Loader => 1,
    }
}

/// Default number of unchanged context lines surrounding each unified-diff hunk.
pub const DEFAULT_DIFF_CONTEXT_LINES: usize = 3;

/// Maximum `trimmed_a * trimmed_b` DP table cell count used for exact LCS alignment before
/// falling back to a single replace hunk over the trimmed changed span.
pub const MAX_LCS_CELLS: usize = 2_000_000;

/// Matcher strategy that paired functions across two program snapshots or revisions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiffMatcher {
    /// Exact [`Address`] equality (preserving [`gndli_core::AddressSpaceId`]), used when comparing
    /// two VCS revisions of the same binary.
    Address,
    /// Fast 4-pass binary matcher ([`crate::diff_programs`]).
    BsimFast,
    /// Full 17-stage `BinDiff` / `BSim` cascade ([`crate::diff_programs_bsim`]).
    BsimFull,
}

/// Unified epistemic function status shared between binary-vs-binary diffs and VCS revision diffs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FunctionStatus {
    /// Identical bytes and metadata; remains closed.
    IdenticalClosed,
    /// Identical bytes and contract; only metadata (name/comment/annotation) changed.
    MetadataOnly,
    /// Bytes or own contract changed, or paired via a non-exact matching stage.
    ModifiedWithPrior,
    /// Own bytes unchanged, but a callee contract or drifted struct changed.
    CallerReopenOnContractChange,
    /// Present only in program or revision `B`.
    NetNew,
    /// Present only in program or revision `A`.
    Removed,
}

impl From<MigrationStatus> for FunctionStatus {
    fn from(status: MigrationStatus) -> Self {
        match status {
            MigrationStatus::IdenticalClosed => Self::IdenticalClosed,
            MigrationStatus::ModifiedWithPrior => Self::ModifiedWithPrior,
            MigrationStatus::NetNew => Self::NetNew,
            MigrationStatus::CallerReopenOnContractChange => Self::CallerReopenOnContractChange,
        }
    }
}

/// Unified diff rendering for one function's text representation (disasm, Mid-IR, C, or Rust).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionTextDiff {
    /// Entry address in program/revision `A`, if present.
    pub addr_a: Option<Address>,
    /// Entry address in program/revision `B`, if present.
    pub addr_b: Option<Address>,
    /// Function name in program/revision `A`, if present.
    pub name_a: Option<String>,
    /// Function name in program/revision `B`, if present.
    pub name_b: Option<String>,
    /// Representation kind tag (e.g. `"disasm"`, `"ir"`, `"c"`, `"rust"`).
    pub kind: String,
    /// Unified `@@` hunk diff produced by [`unified_line_diff`].
    pub unified_diff: String,
}

/// Canonical compact diff summary shared by `BinDiff` (`fast`/`bsim`), migration plans, and `jj`
/// revision-vs-revision diffs.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProgramDiffSummary {
    /// Display label for program or revision `A`.
    pub label_a: String,
    /// Display label for program or revision `B`.
    pub label_b: String,
    /// Matcher strategy used to pair functions.
    pub matcher: Option<DiffMatcher>,
    /// Overall similarity score in basis points (`0..=10_000`).
    pub similarity_bps: u16,
    /// Number of matched function pairs.
    pub matched_functions: usize,
    /// Number of functions present only in `A` (unmatched/removed).
    pub unmatched_a: usize,
    /// Number of functions present only in `B` (unmatched/added).
    pub unmatched_b: usize,
    /// Number of matched functions whose names differ between `A` and `B`.
    pub renamed_functions: usize,
    /// Number of matched functions whose signature, calling convention, or `noreturn` differs.
    pub retyped_functions: usize,
    /// Counts grouped by [`FunctionStatus`].
    pub status_counts: BTreeMap<FunctionStatus, usize>,
    /// Count of shared named structs with non-invariant layout drift.
    pub struct_drift_count: usize,
    /// Count of shared named structs classified as invariant.
    pub invariant_struct_count: usize,
    /// Stage names whose candidate pairing was capped for scalability.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub truncated_stages: Vec<String>,
}

impl ProgramDiffSummary {
    /// Build a [`ProgramDiffSummary`] from a fast [`BinaryDiff`].
    #[must_use]
    pub fn from_binary_diff(
        label_a: impl Into<String>,
        label_b: impl Into<String>,
        diff: &BinaryDiff,
    ) -> Self {
        let mut status_counts: BTreeMap<FunctionStatus, usize> = BTreeMap::new();
        let mut renamed_functions = 0usize;
        for m in &diff.matched {
            if m.name_a != m.name_b {
                renamed_functions += 1;
            }
            let status = match m.kind {
                DiffMatchKind::ExactBytes if m.name_a == m.name_b => {
                    FunctionStatus::IdenticalClosed
                }
                DiffMatchKind::ExactBytes => FunctionStatus::MetadataOnly,
                DiffMatchKind::ExactName
                | DiffMatchKind::FidStructural
                | DiffMatchKind::CfgSimilarity => FunctionStatus::ModifiedWithPrior,
            };
            *status_counts.entry(status).or_insert(0) += 1;
        }
        if !diff.unmatched_a.is_empty() {
            let _prev = status_counts.insert(FunctionStatus::Removed, diff.unmatched_a.len());
        }
        if !diff.unmatched_b.is_empty() {
            let _prev = status_counts.insert(FunctionStatus::NetNew, diff.unmatched_b.len());
        }
        let truncated_stages = diff
            .truncated_stages
            .iter()
            .map(|stage| format!("{stage:?}"))
            .collect();
        Self {
            label_a: label_a.into(),
            label_b: label_b.into(),
            matcher: Some(DiffMatcher::BsimFast),
            similarity_bps: diff.similarity_bps,
            matched_functions: diff.matched.len(),
            unmatched_a: diff.unmatched_a.len(),
            unmatched_b: diff.unmatched_b.len(),
            renamed_functions,
            retyped_functions: 0,
            status_counts,
            struct_drift_count: 0,
            invariant_struct_count: 0,
            truncated_stages,
        }
    }

    /// Build a [`ProgramDiffSummary`] from a full [`BsimDiffReport`].
    #[must_use]
    pub fn from_bsim_report(
        label_a: impl Into<String>,
        label_b: impl Into<String>,
        report: &BsimDiffReport,
    ) -> Self {
        let mut status_counts: BTreeMap<FunctionStatus, usize> = BTreeMap::new();
        let mut renamed_functions = 0usize;
        for m in &report.cascade.matched {
            if m.name_a != m.name_b {
                renamed_functions += 1;
            }
            let exact = matches!(m.stage, CascadeStage::ExactHash | CascadeStage::MaskedHash);
            let status = if exact && m.name_a == m.name_b {
                FunctionStatus::IdenticalClosed
            } else if exact {
                FunctionStatus::MetadataOnly
            } else {
                FunctionStatus::ModifiedWithPrior
            };
            *status_counts.entry(status).or_insert(0) += 1;
        }
        if !report.cascade.unmatched_a.is_empty() {
            let _prev =
                status_counts.insert(FunctionStatus::Removed, report.cascade.unmatched_a.len());
        }
        if !report.cascade.unmatched_b.is_empty() {
            let _prev =
                status_counts.insert(FunctionStatus::NetNew, report.cascade.unmatched_b.len());
        }
        let truncated_stages = report
            .cascade
            .truncated_stages
            .iter()
            .map(|stage| format!("{stage:?}"))
            .collect();
        Self {
            label_a: label_a.into(),
            label_b: label_b.into(),
            matcher: Some(DiffMatcher::BsimFull),
            similarity_bps: report.cascade.similarity_bps,
            matched_functions: report.cascade.matched.len(),
            unmatched_a: report.cascade.unmatched_a.len(),
            unmatched_b: report.cascade.unmatched_b.len(),
            renamed_functions,
            retyped_functions: 0,
            status_counts,
            struct_drift_count: report.struct_drifts.len(),
            invariant_struct_count: report.invariant_struct_count,
            truncated_stages,
        }
    }

    /// Build a [`ProgramDiffSummary`] from a [`MigrationPlan`].
    #[must_use]
    pub fn from_migration_plan(
        label_a: impl Into<String>,
        label_b: impl Into<String>,
        plan: &MigrationPlan,
        invariant_struct_count: usize,
    ) -> Self {
        let mut status_counts: BTreeMap<FunctionStatus, usize> = BTreeMap::new();
        let mut matched_functions = 0usize;
        let mut unmatched_b = 0usize;
        let mut renamed_functions = 0usize;
        let mut retyped_functions = 0usize;
        for entry in &plan.entries {
            if let Some(name_a) = &entry.name_a {
                matched_functions += 1;
                if name_a != &entry.name_b {
                    renamed_functions += 1;
                }
            } else {
                unmatched_b += 1;
            }
            if entry.contract_changed {
                retyped_functions += 1;
            }
            let status = FunctionStatus::from(entry.status);
            *status_counts.entry(status).or_insert(0) += 1;
        }
        if !plan.unmatched_a.is_empty() {
            let _prev = status_counts.insert(FunctionStatus::Removed, plan.unmatched_a.len());
        }
        Self {
            label_a: label_a.into(),
            label_b: label_b.into(),
            matcher: Some(DiffMatcher::BsimFull),
            similarity_bps: plan.similarity_bps,
            matched_functions,
            unmatched_a: plan.unmatched_a.len(),
            unmatched_b,
            renamed_functions,
            retyped_functions,
            status_counts,
            struct_drift_count: plan.struct_drifts.len(),
            invariant_struct_count,
            truncated_stages: Vec::new(),
        }
    }

    /// Build a [`ProgramDiffSummary`] by pairing functions at identical [`Address`] (preserving
    /// [`gndli_core::AddressSpaceId`]), checking structural type equality and struct drift.
    ///
    /// Designed for `jj` revision-vs-revision diffs of the same underlying binary.
    #[must_use]
    pub fn from_views_by_address(
        label_a: impl Into<String>,
        label_b: impl Into<String>,
        a: &ProgramView,
        b: &ProgramView,
    ) -> Self {
        let mut by_addr_a: BTreeMap<Address, &Function> = BTreeMap::new();
        for func in a.functions() {
            let _prev = by_addr_a.entry(func.entry).or_insert(func);
        }
        let mut by_addr_b: BTreeMap<Address, &Function> = BTreeMap::new();
        for func in b.functions() {
            let _prev = by_addr_b.entry(func.entry).or_insert(func);
        }

        let mut matched_functions = 0usize;
        let mut unmatched_a = 0usize;
        let mut renamed_functions = 0usize;
        let mut retyped_functions = 0usize;
        let mut status_counts: BTreeMap<FunctionStatus, usize> = BTreeMap::new();

        for (addr, fa) in &by_addr_a {
            let Some(fb) = by_addr_b.get(addr) else {
                unmatched_a += 1;
                continue;
            };
            matched_functions += 1;
            let renamed = fa.name != fb.name;
            let sig_same = types_optionally_equal(a.types(), fa.signature, b.types(), fb.signature);
            let retyped =
                !sig_same || fa.calling_conv != fb.calling_conv || fa.is_noreturn != fb.is_noreturn;
            if renamed {
                renamed_functions += 1;
            }
            if retyped {
                retyped_functions += 1;
            }
            let status = if retyped || fa.size != fb.size {
                FunctionStatus::ModifiedWithPrior
            } else if renamed {
                FunctionStatus::MetadataOnly
            } else {
                FunctionStatus::IdenticalClosed
            };
            *status_counts.entry(status).or_insert(0) += 1;
        }
        let unmatched_b = by_addr_b.len().saturating_sub(matched_functions);
        if unmatched_a > 0 {
            let _prev = status_counts.insert(FunctionStatus::Removed, unmatched_a);
        }
        if unmatched_b > 0 {
            let _prev = status_counts.insert(FunctionStatus::NetNew, unmatched_b);
        }

        let (drifts, invariant_struct_count) = analyze_struct_drift(a, b);
        let denom = by_addr_a.len().max(by_addr_b.len());
        let similarity_bps = if denom == 0 {
            Confidence::MAX_BPS
        } else {
            let scaled = (matched_functions as u64) * u64::from(Confidence::MAX_BPS) / denom as u64;
            u16::try_from(scaled).unwrap_or(Confidence::MAX_BPS)
        };

        Self {
            label_a: label_a.into(),
            label_b: label_b.into(),
            matcher: Some(DiffMatcher::Address),
            similarity_bps,
            matched_functions,
            unmatched_a,
            unmatched_b,
            renamed_functions,
            retyped_functions,
            status_counts,
            struct_drift_count: drifts.len(),
            invariant_struct_count,
            truncated_stages: Vec::new(),
        }
    }

    /// Render a concise deterministic single-block text summary suitable for CLI or MCP output.
    #[must_use]
    pub fn format_text(&self) -> String {
        let mut out = String::new();
        let _w = writeln!(
            out,
            "{} -> {}: {}.{:02}% similar ({} matched, +{} added, -{} removed, {} renamed, {} retyped, {} drifted struct(s))",
            self.label_a,
            self.label_b,
            self.similarity_bps / 100,
            self.similarity_bps % 100,
            self.matched_functions,
            self.unmatched_b,
            self.unmatched_a,
            self.renamed_functions,
            self.retyped_functions,
            self.struct_drift_count,
        );
        if !self.truncated_stages.is_empty() {
            let _w = writeln!(
                out,
                "truncated stages: {}",
                self.truncated_stages.join(", ")
            );
        }
        out
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DiffOp {
    Equal,
    Delete,
    Insert,
}

#[derive(Clone, Copy)]
struct DiffLine<'a> {
    op: DiffOp,
    text: &'a str,
    line_a: usize,
    line_b: usize,
}

/// Produce a canonical deterministic unified line diff between `a` and `b` with
/// [`DEFAULT_DIFF_CONTEXT_LINES`] (3) lines of context and standard `@@ -a,b +c,d @@` hunk
/// headers.
///
/// Returns an empty string when `a == b`. Common leading and trailing lines are stripped before
/// LCS alignment, and if the remaining middle slice exceeds [`MAX_LCS_CELLS`], a single replace
/// hunk is emitted so memory and runtime stay strictly bounded.
#[must_use]
pub fn unified_line_diff(a: &str, b: &str, label_a: &str, label_b: &str) -> String {
    unified_hunk_diff(a, b, label_a, label_b, DEFAULT_DIFF_CONTEXT_LINES)
}

/// Variant of [`unified_line_diff`] allowing an explicit surrounding `context_lines` count.
#[must_use]
pub fn unified_hunk_diff(
    a: &str,
    b: &str,
    label_a: &str,
    label_b: &str,
    context_lines: usize,
) -> String {
    if a == b {
        return String::new();
    }
    let la: Vec<&str> = a.lines().collect();
    let lb: Vec<&str> = b.lines().collect();
    let mut out = format!("--- {label_a}\n+++ {label_b}\n");

    let mut prefix = 0usize;
    let min_len = la.len().min(lb.len());
    while prefix < min_len && la[prefix] == lb[prefix] {
        prefix += 1;
    }
    if prefix == la.len() && prefix == lb.len() {
        return String::new();
    }
    let mut suffix = 0usize;
    while suffix < (la.len() - prefix).min(lb.len() - prefix)
        && la[la.len() - 1 - suffix] == lb[lb.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let mid_a = &la[prefix..la.len() - suffix];
    let mid_b = &lb[prefix..lb.len() - suffix];

    let mut ops: Vec<DiffLine<'_>> = Vec::with_capacity(la.len() + lb.len());
    for (idx, &line) in la.iter().enumerate().take(prefix) {
        ops.push(DiffLine {
            op: DiffOp::Equal,
            text: line,
            line_a: idx + 1,
            line_b: idx + 1,
        });
    }

    if mid_a.len().saturating_mul(mid_b.len()) > MAX_LCS_CELLS {
        for (off, &line) in mid_a.iter().enumerate() {
            ops.push(DiffLine {
                op: DiffOp::Delete,
                text: line,
                line_a: prefix + off + 1,
                line_b: prefix,
            });
        }
        for (off, &line) in mid_b.iter().enumerate() {
            ops.push(DiffLine {
                op: DiffOp::Insert,
                text: line,
                line_a: prefix + mid_a.len(),
                line_b: prefix + off + 1,
            });
        }
    } else {
        append_lcs_ops(mid_a, mid_b, prefix, &mut ops);
    }

    let tail_a = la.len() - suffix;
    let tail_b = lb.len() - suffix;
    for off in 0..suffix {
        ops.push(DiffLine {
            op: DiffOp::Equal,
            text: la[tail_a + off],
            line_a: tail_a + off + 1,
            line_b: tail_b + off + 1,
        });
    }

    emit_hunks(&ops, context_lines, &mut out);
    out
}

fn append_lcs_ops<'a>(
    mid_a: &[&'a str],
    mid_b: &[&'a str],
    prefix: usize,
    out: &mut Vec<DiffLine<'a>>,
) {
    let n = mid_a.len();
    let m = mid_b.len();
    let stride = m + 1;
    let mut dp = vec![0u32; (n + 1) * stride];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            dp[i * stride + j] = if mid_a[i] == mid_b[j] {
                dp[(i + 1) * stride + (j + 1)] + 1
            } else {
                dp[(i + 1) * stride + j].max(dp[i * stride + (j + 1)])
            };
        }
    }
    let mut i = 0usize;
    let mut j = 0usize;
    while i < n || j < m {
        if i < n && j < m && mid_a[i] == mid_b[j] {
            out.push(DiffLine {
                op: DiffOp::Equal,
                text: mid_a[i],
                line_a: prefix + i + 1,
                line_b: prefix + j + 1,
            });
            i += 1;
            j += 1;
        } else if i < n && (j == m || dp[(i + 1) * stride + j] >= dp[i * stride + (j + 1)]) {
            out.push(DiffLine {
                op: DiffOp::Delete,
                text: mid_a[i],
                line_a: prefix + i + 1,
                line_b: prefix + j,
            });
            i += 1;
        } else {
            out.push(DiffLine {
                op: DiffOp::Insert,
                text: mid_b[j],
                line_a: prefix + i,
                line_b: prefix + j + 1,
            });
            j += 1;
        }
    }
}

#[derive(Clone, Copy)]
struct HunkRange {
    start: usize,
    end: usize,
}

fn emit_hunks(ops: &[DiffLine<'_>], context: usize, out: &mut String) {
    let mut ranges: Vec<HunkRange> = Vec::new();
    let mut idx = 0usize;
    while idx < ops.len() {
        if ops[idx].op == DiffOp::Equal {
            idx += 1;
            continue;
        }
        let mut change_end = idx + 1;
        while change_end < ops.len() && ops[change_end].op != DiffOp::Equal {
            change_end += 1;
        }
        let start = idx.saturating_sub(context);
        let end = change_end.saturating_add(context).min(ops.len());
        if let Some(prev) = ranges.last_mut()
            && start <= prev.end
        {
            prev.end = end;
        } else {
            ranges.push(HunkRange { start, end });
        }
        idx = change_end;
    }

    for range in ranges {
        let slice = &ops[range.start..range.end];
        let count_a = slice.iter().filter(|l| l.op != DiffOp::Insert).count();
        let count_b = slice.iter().filter(|l| l.op != DiffOp::Delete).count();
        let start_a = if count_a == 0 {
            slice.first().map_or(0, |l| l.line_a)
        } else {
            slice
                .iter()
                .find(|l| l.op != DiffOp::Insert)
                .map_or(1, |l| l.line_a)
        };
        let start_b = if count_b == 0 {
            slice.first().map_or(0, |l| l.line_b)
        } else {
            slice
                .iter()
                .find(|l| l.op != DiffOp::Delete)
                .map_or(1, |l| l.line_b)
        };
        let _w = writeln!(out, "@@ -{start_a},{count_a} +{start_b},{count_b} @@");
        for line in slice {
            let sigil = match line.op {
                DiffOp::Equal => ' ',
                DiffOp::Delete => '-',
                DiffOp::Insert => '+',
            };
            out.push(sigil);
            out.push_str(line.text);
            out.push('\n');
        }
    }
}
