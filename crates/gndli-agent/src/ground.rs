//! Bug-finding identifier grounding helpers.
//!
//! Verifies that backticked C/Rust identifiers cited in a finding note actually appear as
//! whole-word identifier tokens inside the decompiled C11 or Rust output before emission.

use std::collections::BTreeSet;

use gndli_core::{FastSet, new_fast_set};
use gndli_query::Finding;
use serde::{Deserialize, Serialize};

/// Check every backticked identifier in `note` against the identifier tokens present in `code`,
/// returning the deterministically sorted, deduplicated list of **ungrounded** (missing)
/// identifiers.
///
/// An empty return vector means every backticked identifier in `note` is present in `code`.
/// Non-identifier backtick spans (e.g. hex literals like `` `0x1000` ``, numeric constants,
/// empty spans, or multi-token phrases containing whitespace/operators) are skipped. A single
/// trailing `()` (e.g. `` `memcpy()` ``) is stripped before matching.
#[must_use]
pub fn ground_finding_identifiers(code: &str, note: &str) -> Vec<String> {
    let cited = extract_backticked_identifiers(note);
    if cited.is_empty() {
        return Vec::new();
    }
    let defined = extract_code_identifiers(code);
    let mut missing: Vec<String> = cited
        .into_iter()
        .filter(|ident| !defined.contains(ident))
        .collect();
    missing.sort();
    missing
}

fn extract_backticked_identifiers(note: &str) -> FastSet<String> {
    let mut out = new_fast_set();
    let bytes = note.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'`' {
            let start = i + 1;
            if let Some(rel_end) = bytes[start..].iter().position(|&b| b == b'`') {
                let raw = note[start..start + rel_end].trim();
                let candidate = raw.strip_suffix("()").unwrap_or(raw).trim();
                if is_ident(candidate) {
                    let _ins = out.insert(candidate.to_string());
                }
                i = start + rel_end + 1;
                continue;
            }
            break;
        }
        i += 1;
    }
    out
}

fn extract_code_identifiers(code: &str) -> FastSet<String> {
    let mut out = new_fast_set();
    let bytes = code.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if is_ident_start(bytes[i]) {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident_continue(bytes[i]) {
                i += 1;
            }
            let _ins = out.insert(code[start..i].to_string());
        } else {
            i += 1;
        }
    }
    out
}

fn is_ident(s: &str) -> bool {
    let bytes = s.as_bytes();
    !bytes.is_empty()
        && is_ident_start(bytes[0])
        && bytes[1..].iter().all(|&b| is_ident_continue(b))
}

const fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

const fn is_ident_continue(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Default Jaccard similarity threshold for [`deduplicate_findings`] (`0.6`).
pub const DEFAULT_FINDING_JACCARD_THRESHOLD: f64 = 0.6;

/// Summary returned by [`deduplicate_findings`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FindingDedupReport {
    /// Retained deduplicated findings (ordered by highest fidelity, highest severity, then id).
    pub kept: Vec<Finding>,
    /// Number of duplicate findings suppressed.
    pub dropped_count: usize,
    /// Mapping from kept finding index to suppressed duplicate finding IDs.
    pub merged_ids: Vec<(String, Vec<String>)>,
}

/// Extract deterministic normalized lowercase tokens for a [`Finding`].
#[must_use]
pub fn finding_tokens(finding: &Finding) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut push_words = |text: &str| {
        let mut cur = String::new();
        for ch in text.chars() {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                cur.push(ch.to_ascii_lowercase());
            } else if !cur.is_empty() {
                let _ins = out.insert(std::mem::take(&mut cur));
            }
        }
        if !cur.is_empty() {
            let _ins = out.insert(cur);
        }
    };
    push_words(&finding.rule_id);
    if let Some(ref cwe) = finding.cwe {
        push_words(cwe);
    }
    push_words(&finding.title);
    push_words(&finding.message);
    for ev in &finding.evidence {
        push_words(ev);
    }
    let _f = out.insert(format!("fn_{:x}", finding.func_addr.offset));
    let _s = out.insert(format!("site_{:x}", finding.site_addr.offset));
    out
}

/// Compute exact Jaccard similarity `|A ∩ B| / |A ∪ B|` in `[0.0, 1.0]` (`1.0` for two empty sets).
#[must_use]
pub fn jaccard_similarity(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let inter = a.intersection(b).count();
    let union = a.len() + b.len() - inter;
    (inter as f64) / (union as f64)
}

/// Deduplicate findings whose Jaccard similarity on normalized tokens is `>= threshold`
/// (and that share the same `cwe` or `rule_id`), preserving the highest-fidelity /
/// highest-severity representative deterministically.
#[must_use]
pub fn deduplicate_findings(mut findings: Vec<Finding>, threshold: f64) -> FindingDedupReport {
    let thresh = if threshold.is_finite() {
        threshold.clamp(0.0, 1.0)
    } else {
        DEFAULT_FINDING_JACCARD_THRESHOLD
    };
    findings.sort_by(|a, b| {
        b.fidelity
            .cmp(&a.fidelity)
            .then_with(|| b.severity.cmp(&a.severity))
            .then_with(|| a.id.cmp(&b.id))
    });
    let mut kept: Vec<Finding> = Vec::with_capacity(findings.len());
    let mut kept_tokens: Vec<BTreeSet<String>> = Vec::with_capacity(findings.len());
    let mut merged: Vec<Vec<String>> = Vec::new();
    let mut dropped_count = 0usize;

    for f in findings {
        let toks = finding_tokens(&f);
        let mut dup_of = None;
        for (idx, prev) in kept.iter().enumerate() {
            let same_family = (f.cwe.is_some() && f.cwe == prev.cwe) || f.rule_id == prev.rule_id;
            if same_family && jaccard_similarity(&toks, &kept_tokens[idx]) >= thresh {
                dup_of = Some(idx);
                break;
            }
        }
        if let Some(idx) = dup_of {
            dropped_count += 1;
            merged[idx].push(f.id);
        } else {
            kept.push(f);
            kept_tokens.push(toks);
            merged.push(Vec::new());
        }
    }

    let merged_ids = kept
        .iter()
        .zip(merged)
        .filter(|(_, dups)| !dups.is_empty())
        .map(|(k, dups)| (k.id.clone(), dups))
        .collect();
    FindingDedupReport {
        kept,
        dropped_count,
        merged_ids,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grounds_present_and_reports_missing_identifiers() {
        let code =
            "void copy_buf(uint8_t *dst, const uint8_t *src, size_t n) { memcpy(dst, src, n); }";
        let ok_note = "Call to `memcpy()` using `dst` and `n` at `0x401000` (`40` bytes).";
        assert!(ground_finding_identifiers(code, ok_note).is_empty());

        let bad_note =
            "Overflow via `memcpy` into `phantom_buf` (also `phantom_buf` and `copy` partial).";
        assert_eq!(
            ground_finding_identifiers(code, bad_note),
            vec!["copy".to_string(), "phantom_buf".to_string()]
        );
    }

    #[test]
    fn ignores_non_identifiers_and_unclosed_backtick() {
        let code = "fn gndli_main(arg0: u64) -> u64 { arg0 }";
        let note = "See `0x10`, `a + b`, ``, `gndli_main()`, and trailing `unclosed";
        assert!(ground_finding_identifiers(code, note).is_empty());
    }
}
