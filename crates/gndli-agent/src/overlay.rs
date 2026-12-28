//! Bidirectional source overlay combining decompiled `SourceMap` spans with `ProgramView`
//! annotations, TTD execution hit counts, and `gndli-query` security findings.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{Address, ProgramView, ProvenanceKind};
use gndli_decomp::SourceMap;
use gndli_query::Finding;
use serde::{Deserialize, Serialize};

/// Comment or annotation attached to a guest address displayed on an [`OverlayLine`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverlayComment {
    /// Guest address carrying the annotation.
    pub addr: Address,
    /// Annotation namespace/key (e.g., `"comment"`, `"dwarf.line"`).
    pub key: String,
    /// Annotation text body.
    pub text: String,
    /// Provenance category of the annotation.
    pub provenance: ProvenanceKind,
}

/// Line-level `v1 -> v2` diff status attached to an [`OverlayLine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiffMarker {
    /// Line is newly present compared to the baseline.
    Added,
    /// Line text was altered at this position compared to the baseline.
    Modified,
    /// Line is identical to the baseline.
    Unchanged,
    /// Placeholder marker representing a removed baseline line.
    Removed,
}

/// Dynamic watchpoint / memory value badge attached to an [`OverlayLine`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchBadge {
    /// Human-readable watch expression or variable label.
    pub label: String,
    /// Guest address associated with the badge.
    pub addr: Address,
    /// Formatted hexadecimal observed value.
    pub value_hex: String,
    /// Observed width in bytes.
    pub size: u8,
}

/// Single 1-based line of decompiled source enriched with addresses, TTD hits, findings, and comments.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverlayLine {
    /// 1-based source line number.
    pub line: u32,
    /// Raw emitted source text for this line (without trailing newline).
    pub text: String,
    /// Deduplicated, sorted guest addresses mapped to this line.
    pub addrs: Vec<Address>,
    /// Summed TTD/dynamic execution hit count across `addrs`.
    pub ttd_hits: u64,
    /// `gndli-query` findings whose `site_addr` falls in `addrs`.
    pub findings: Vec<Finding>,
    /// `ProgramView` annotations attached to addresses in `addrs`.
    pub comments: Vec<OverlayComment>,
    /// Optional line-level `v1 -> v2` diff marker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diff_marker: Option<DiffMarker>,
    /// Optional dynamic watch badges matched to `addrs`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub watch_badges: Vec<WatchBadge>,
    /// Optional TTD register snapshot values (`reg_name -> hex`) observed at `addrs`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub ttd_regs: BTreeMap<String, String>,
}

/// Complete bidirectional line <-> address overlay for a decompiled function.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceOverlay {
    /// Entry address of the function.
    pub func_entry: Address,
    /// Function name.
    pub func_name: String,
    /// Ordered 1-based overlay lines.
    pub lines: Vec<OverlayLine>,
    /// Reverse lookup mapping each guest [`Address`] to sorted, deduplicated 1-based line numbers.
    #[serde(skip)]
    pub addr_to_lines: BTreeMap<Address, Vec<u32>>,
}

impl SourceOverlay {
    /// Build a deterministic [`SourceOverlay`] from emitted source text, its [`SourceMap`],
    /// `view` annotations, per-address dynamic/TTD execution hit counts, and `findings`.
    #[must_use]
    pub fn build(
        func_entry: Address,
        func_name: impl Into<String>,
        code: &str,
        source_map: &SourceMap,
        view: &ProgramView,
        ttd_hits: &BTreeMap<Address, u64>,
        findings: &[Finding],
    ) -> Self {
        let raw_lines: Vec<&str> = code.lines().collect();
        let line_count = raw_lines.len().max(1);

        // Compute byte start offsets of each 1-based line for multi-line span attribution.
        let mut line_starts = Vec::with_capacity(line_count);
        let mut pos = 0usize;
        for chunk in code.split('\n') {
            line_starts.push(pos);
            pos = pos.saturating_add(chunk.len() + 1);
        }

        let mut line_addrs: gndli_core::FastMap<u32, gndli_core::FastSet<Address>> =
            gndli_core::new_fast_map();
        for span in &source_map.spans {
            if span.line == 0 {
                continue;
            }
            let start_line = span.line.min(line_count as u32);
            let _ins = line_addrs.entry(start_line).or_default().insert(span.addr);
            // If the span covers multiple lines inside `code`, associate only the starting line
            // when it's a block-level container (keeps statement-level line<->addr crisp), unless
            // byte_end falls on the next line's continuation.
            if span.byte_end > span.byte_start && span.byte_end <= code.len() {
                let end_idx = line_starts
                    .partition_point(|&s| s < span.byte_end)
                    .saturating_sub(1);
                let end_line = ((end_idx + 1) as u32).min(line_count as u32);
                if end_line == start_line.saturating_add(1) {
                    let _ins2 = line_addrs.entry(end_line).or_default().insert(span.addr);
                }
            }
        }

        let mut findings_by_addr: gndli_core::FastMap<Address, Vec<Finding>> =
            gndli_core::new_fast_map();
        for f in findings {
            findings_by_addr
                .entry(f.site_addr)
                .or_default()
                .push(f.clone());
        }

        let mut addr_to_lines_set: BTreeMap<Address, BTreeSet<u32>> = BTreeMap::new();
        let mut lines = Vec::with_capacity(raw_lines.len());

        for (idx, text) in raw_lines.into_iter().enumerate() {
            let line_no = (idx + 1) as u32;
            let mut addrs: Vec<Address> = line_addrs
                .remove(&line_no)
                .map_or_else(Vec::new, |s| s.into_iter().collect());
            addrs.sort();
            let mut hits = 0u64;
            let mut line_findings = Vec::new();
            let mut seen_finding_ids = gndli_core::new_fast_set();
            let mut comments = Vec::new();

            for &addr in &addrs {
                let _ins = addr_to_lines_set.entry(addr).or_default().insert(line_no);
                hits = hits.saturating_add(ttd_hits.get(&addr).copied().unwrap_or(0));
                if let Some(fs) = findings_by_addr.get(&addr) {
                    for f in fs {
                        if seen_finding_ids.insert(f.id.clone()) {
                            line_findings.push(f.clone());
                        }
                    }
                }
                for ann in view.annotations_at(addr) {
                    comments.push(OverlayComment {
                        addr: ann.addr,
                        key: ann.key.clone(),
                        text: ann.text.clone(),
                        provenance: ann.provenance.kind,
                    });
                }
            }

            lines.push(OverlayLine {
                line: line_no,
                text: text.to_string(),
                addrs,
                ttd_hits: hits,
                findings: line_findings,
                comments,
                diff_marker: None,
                watch_badges: Vec::new(),
                ttd_regs: BTreeMap::new(),
            });
        }

        let addr_to_lines = addr_to_lines_set
            .into_iter()
            .map(|(a, s)| (a, s.into_iter().collect()))
            .collect();

        Self {
            func_entry,
            func_name: func_name.into(),
            lines,
            addr_to_lines,
        }
    }

    /// Look up the enriched [`OverlayLine`] for 1-based line number `line`.
    #[must_use]
    pub fn line_info(&self, line: u32) -> Option<&OverlayLine> {
        let zero_based = line.checked_sub(1)?;
        let idx = match usize::try_from(zero_based) {
            Ok(i) => i,
            Err(_err) => return None,
        };
        self.lines.get(idx)
    }

    /// Return the sorted, deduplicated 1-based line numbers associated with `addr`.
    #[must_use]
    pub fn lines_for_addr(&self, addr: Address) -> &[u32] {
        self.addr_to_lines.get(&addr).map_or(&[], Vec::as_slice)
    }

    /// Return the sorted, deduplicated guest addresses associated with 1-based `line`.
    #[must_use]
    pub fn addrs_for_line(&self, line: u32) -> &[Address] {
        self.line_info(line).map_or(&[], |l| l.addrs.as_slice())
    }

    /// Annotate each line with deterministic `v1 -> v2` [`DiffMarker`] status against `previous_code`
    /// using exact LCS alignment (bounded at `2_048` lines per side, falling back to positional
    /// comparison above that threshold to avoid quadratic memory blowup).
    pub fn apply_line_diff(&mut self, previous_code: &str) {
        let prev: Vec<&str> = previous_code.lines().collect();
        let cur: Vec<&str> = self.lines.iter().map(|l| l.text.as_str()).collect();
        let n = prev.len();
        let m = cur.len();
        if n == 0 {
            for line in &mut self.lines {
                line.diff_marker = Some(DiffMarker::Added);
            }
            return;
        }
        if n > 2_048 || m > 2_048 {
            for (i, line) in self.lines.iter_mut().enumerate() {
                line.diff_marker = Some(match prev.get(i) {
                    Some(&p) if p == line.text => DiffMarker::Unchanged,
                    Some(_) => DiffMarker::Modified,
                    None => DiffMarker::Added,
                });
            }
            return;
        }
        let stride = m + 1;
        let mut dp = vec![0u32; (n + 1) * stride];
        for i in (0..n).rev() {
            for j in (0..m).rev() {
                dp[i * stride + j] = if prev[i] == cur[j] {
                    dp[(i + 1) * stride + (j + 1)] + 1
                } else {
                    dp[(i + 1) * stride + j].max(dp[i * stride + (j + 1)])
                };
            }
        }
        let mut markers = vec![DiffMarker::Added; m];
        let mut i = 0usize;
        let mut j = 0usize;
        while i < n && j < m {
            if prev[i] == cur[j] {
                markers[j] = DiffMarker::Unchanged;
                i += 1;
                j += 1;
            } else if dp[(i + 1) * stride + j] >= dp[i * stride + (j + 1)] {
                // Baseline line `prev[i]` deleted; if `cur[j]` also isn't matched next, mark modified.
                if dp[(i + 1) * stride + j] == dp[i * stride + (j + 1)] {
                    markers[j] = DiffMarker::Modified;
                    j += 1;
                }
                i += 1;
            } else {
                markers[j] = DiffMarker::Added;
                j += 1;
            }
        }
        for (line, marker) in self.lines.iter_mut().zip(markers) {
            line.diff_marker = Some(marker);
        }
    }

    /// Attach dynamic [`WatchBadge`]s to every line whose `addrs` include `badge.addr`.
    pub fn attach_watch_badges(&mut self, badges: &[WatchBadge]) {
        for badge in badges {
            for line in &mut self.lines {
                if line.addrs.contains(&badge.addr) {
                    line.watch_badges.push(badge.clone());
                }
            }
        }
    }

    /// Attach TTD register snapshots (`addr -> (reg_name -> value)`) onto matching lines.
    pub fn attach_ttd_reg_snapshots(
        &mut self,
        snapshots: &BTreeMap<Address, BTreeMap<String, u128>>,
    ) {
        for line in &mut self.lines {
            for addr in &line.addrs {
                if let Some(regs) = snapshots.get(addr) {
                    for (name, val) in regs {
                        let _p = line.ttd_regs.insert(name.clone(), format!("0x{val:x}"));
                    }
                }
            }
        }
    }
}
