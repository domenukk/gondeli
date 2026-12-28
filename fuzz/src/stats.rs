// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic nonparametric statistical comparisons for fuzzing ablations.
//!
//! Implements tie-corrected Mann-Whitney U (two-sided exact dynamic-programming p-value
//! when `n1 * n2 <= 4096` and untied; continuity-corrected normal approximation otherwise)
//! and Vargha-Delaney `A12` stochastic superiority with standard effect-size thresholds
//! (Vargha & Delaney, 2000).

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::config::FuzzError;
use crate::harness::FuzzReport;

/// Maximum `n1 * n2` product for exact untied Mann-Whitney U p-value computation.
const EXACT_PRODUCT_LIMIT: usize = 4_096;

/// Maximum `n1 + n2` total sample size for exact untied Mann-Whitney U DP (prevents
/// pathological `n1 = 4096, n2 = 1` memory/time blowups; larger samples use the
/// continuity-corrected normal approximation).
const EXACT_SUM_LIMIT: usize = 128;

/// Qualitative effect-size magnitude for Vargha-Delaney `A12` (`|A12 - 0.5|`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EffectMagnitude {
    /// `|A12 - 0.5| < 0.06` (`0.44 < A12 < 0.56`).
    Negligible,
    /// `0.06 <= |A12 - 0.5| < 0.14`.
    Small,
    /// `0.14 <= |A12 - 0.5| < 0.21`.
    Medium,
    /// `|A12 - 0.5| >= 0.21` (`A12 <= 0.29` or `A12 >= 0.71`).
    Large,
}

impl EffectMagnitude {
    /// Classify a Vargha-Delaney `A12` score in `[0.0, 1.0]`.
    #[must_use]
    pub fn from_a12(a12: f64) -> Self {
        let delta = (a12 - 0.5).abs();
        if delta < 0.06 {
            Self::Negligible
        } else if delta < 0.14 {
            Self::Small
        } else if delta < 0.21 {
            Self::Medium
        } else {
            Self::Large
        }
    }

    /// Return the canonical lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Negligible => "negligible",
            Self::Small => "small",
            Self::Medium => "medium",
            Self::Large => "large",
        }
    }
}

/// Five-number summary plus arithmetic mean and interquartile range for one sample.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SampleSummary {
    /// Sample count (`>= 1`).
    pub n: usize,
    /// Minimum observed value.
    pub min: f64,
    /// First quartile (25th percentile, linear interpolation).
    pub q1: f64,
    /// Median (50th percentile).
    pub median: f64,
    /// Third quartile (75th percentile, linear interpolation).
    pub q3: f64,
    /// Interquartile range (`q3 - q1`).
    pub iqr: f64,
    /// Maximum observed value.
    pub max: f64,
    /// Arithmetic mean.
    pub mean: f64,
}

/// Result of comparing two independent samples (`A` vs `B`) on a single metric.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ComparisonSummary {
    /// Metric identifier (e.g. `"unique_edges"`).
    pub metric: String,
    /// Label of sample `A` (baseline).
    pub label_a: String,
    /// Label of sample `B` (variant).
    pub label_b: String,
    /// Descriptive statistics for sample `A`.
    pub summary_a: SampleSummary,
    /// Descriptive statistics for sample `B`.
    pub summary_b: SampleSummary,
    /// Mann-Whitney `U` statistic for sample `A` (`0 ..= n_a * n_b`).
    pub u_a: f64,
    /// Mann-Whitney `U` statistic for sample `B` (`n_a * n_b - u_a`).
    pub u_b: f64,
    /// Two-sided `min(u_a, u_b)`.
    pub u_stat: f64,
    /// Tie- and continuity-corrected signed `z`-score (positive when `A > B`).
    pub z_score: f64,
    /// Two-sided p-value in `[0.0, 1.0]`.
    pub p_value: f64,
    /// `true` when `p_value` came from exact DP rather than normal approximation.
    pub exact_p: bool,
    /// Vargha-Delaney `A12` (`P(A > B) + 0.5 * P(A == B)`), in `[0.0, 1.0]`.
    pub a12: f64,
    /// Effect-size magnitude derived from `a12`.
    pub magnitude: EffectMagnitude,
    /// Number of tied rank groups (`group_size >= 2`) in the pooled sample.
    pub tied_groups: usize,
    /// Direction hint (`Some(label_a)` when `a12 > 0.5`, `Some(label_b)` when `a12 < 0.5`).
    pub higher_label: Option<String>,
}

/// Validate and sort a non-empty slice of finite `f64` samples.
fn validate_and_sort(samples: &[f64], label: &str) -> Result<Vec<f64>, FuzzError> {
    if samples.is_empty() {
        return Err(FuzzError::Config(format!(
            "comparison sample `{label}` must not be empty"
        )));
    }
    let mut out = Vec::with_capacity(samples.len());
    for (idx, &v) in samples.iter().enumerate() {
        if !v.is_finite() {
            return Err(FuzzError::Config(format!(
                "comparison sample `{label}`[{idx}] is not finite ({v})"
            )));
        }
        // Normalize -0.0 to +0.0 for deterministic tie grouping.
        out.push(if v == 0.0 { 0.0 } else { v });
    }
    out.sort_by(f64::total_cmp);
    Ok(out)
}

fn quantile_sorted(sorted: &[f64], p: f64) -> f64 {
    debug_assert!(!sorted.is_empty());
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = p.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

/// Compute a [`SampleSummary`] for a non-empty slice of finite `f64` values.
pub fn summarize_sample(samples: &[f64]) -> Result<SampleSummary, FuzzError> {
    let sorted = validate_and_sort(samples, "sample")?;
    Ok(summarize_sorted(&sorted))
}

fn summarize_sorted(sorted: &[f64]) -> SampleSummary {
    let n = sorted.len();
    let sum: f64 = sorted.iter().copied().sum();
    let q1 = quantile_sorted(sorted, 0.25);
    let median = quantile_sorted(sorted, 0.50);
    let q3 = quantile_sorted(sorted, 0.75);
    SampleSummary {
        n,
        min: sorted[0],
        q1,
        median,
        q3,
        iqr: q3 - q1,
        max: sorted[n - 1],
        mean: sum / (n as f64),
    }
}

/// Run a two-sided Mann-Whitney U test and compute Vargha-Delaney `A12` for unlabeled samples.
pub fn mann_whitney_u(a: &[f64], b: &[f64]) -> Result<ComparisonSummary, FuzzError> {
    compare_named("metric", "baseline", a, "variant", b)
}

/// Run a two-sided Mann-Whitney U test and compute Vargha-Delaney `A12` for named samples.
pub fn compare_named(
    metric: impl Into<String>,
    label_a: impl Into<String>,
    a: &[f64],
    label_b: impl Into<String>,
    b: &[f64],
) -> Result<ComparisonSummary, FuzzError> {
    let metric = metric.into();
    let label_a = label_a.into();
    let label_b = label_b.into();
    let sorted_a = validate_and_sort(a, &label_a)?;
    let sorted_b = validate_and_sort(b, &label_b)?;
    let summary_a = summarize_sorted(&sorted_a);
    let summary_b = summarize_sorted(&sorted_b);

    let n1 = sorted_a.len();
    let n2 = sorted_b.len();
    let n_total = n1 + n2;

    // Merge pooled values tagged with group (`true` = A, `false` = B).
    let mut pooled: Vec<(f64, bool)> = Vec::with_capacity(n_total);
    for &v in &sorted_a {
        pooled.push((v, true));
    }
    for &v in &sorted_b {
        pooled.push((v, false));
    }
    pooled.sort_by(|x, y| x.0.total_cmp(&y.0));

    let mut rank_sum_a = 0.0f64;
    let mut tie_term = 0.0f64;
    let mut tied_groups = 0usize;
    let mut i = 0usize;
    while i < n_total {
        let mut j = i + 1;
        while j < n_total && pooled[j].0.total_cmp(&pooled[i].0).is_eq() {
            j += 1;
        }
        let group_len = j - i;
        if group_len > 1 {
            tied_groups += 1;
            let t = group_len as f64;
            tie_term += t * t * t - t;
        }
        // 1-based midrank for indices [i, j): ((i + 1) + j) / 2.0.
        let midrank = ((i + 1 + j) as f64) * 0.5;
        for &(_, is_a) in &pooled[i..j] {
            if is_a {
                rank_sum_a += midrank;
            }
        }
        i = j;
    }

    let n1_f = n1 as f64;
    let n2_f = n2 as f64;
    let prod = n1_f * n2_f;
    let u_a = (rank_sum_a - n1_f * (n1_f + 1.0) * 0.5).clamp(0.0, prod);
    let u_b = (prod - u_a).clamp(0.0, prod);
    let u_stat = u_a.min(u_b);
    let a12 = (u_a / prod).clamp(0.0, 1.0);
    let magnitude = EffectMagnitude::from_a12(a12);

    let mu = prod * 0.5;
    let n_f = n_total as f64;
    let denom = n_f * (n_f - 1.0);
    let tie_corr = if denom > 0.0 { tie_term / denom } else { 0.0 };
    let variance = (prod / 12.0) * ((n_f + 1.0) - tie_corr);

    let z_score = if variance <= 1e-18 {
        0.0
    } else {
        let diff = u_a - mu;
        let corrected = if diff.abs() <= 0.5 {
            0.0
        } else {
            diff - 0.5 * diff.signum()
        };
        corrected / variance.sqrt()
    };

    let normal_approx = || {
        if variance <= 1e-18 {
            1.0
        } else {
            erfc_approx(z_score.abs() / std::f64::consts::SQRT_2).clamp(0.0, 1.0)
        }
    };
    let (p_value, exact_p) = if tied_groups == 0
        && n1.saturating_mul(n2) <= EXACT_PRODUCT_LIMIT
        && n1.saturating_add(n2) <= EXACT_SUM_LIMIT
    {
        match exact_two_sided_p(n1, n2, u_stat.round() as usize) {
            Some(p) => (p, true),
            None => (normal_approx(), false),
        }
    } else {
        (normal_approx(), false)
    };

    let higher_label = if (a12 - 0.5).abs() <= 1e-15 {
        None
    } else if a12 > 0.5 {
        Some(label_a.clone())
    } else {
        Some(label_b.clone())
    };

    Ok(ComparisonSummary {
        metric,
        label_a,
        label_b,
        summary_a,
        summary_b,
        u_a,
        u_b,
        u_stat,
        z_score,
        p_value,
        exact_p,
        a12,
        magnitude,
        tied_groups,
        higher_label,
    })
}

/// Exact two-sided Mann-Whitney U p-value for untied samples of sizes `n1`, `n2`.
///
/// Uses two reused flat buffers tracking only inversion counts `0..=u_min` with `a <= b`.
/// Returns `None` if `C(n1 + n2, n1)` or DP counts overflow `f64` so callers fall back to
/// the continuity-corrected normal approximation.
fn exact_two_sided_p(n1: usize, n2: usize, u_min: usize) -> Option<f64> {
    let max_u = n1.checked_mul(n2)?;
    if u_min.saturating_mul(2) >= max_u {
        return Some(1.0);
    }
    let (a, b) = if n1 <= n2 { (n1, n2) } else { (n2, n1) };
    let total_ways = binom_f64(a + b, a)?;
    let u_cap = u_min.min(max_u);
    let stride = u_cap + 1;
    let buf_len = (a + 1).checked_mul(stride)?;
    let mut cur = vec![0.0f64; buf_len];
    let mut next = vec![0.0f64; buf_len];
    cur[0] = 1.0;

    for total in 1..=(a + b) {
        next.fill(0.0);
        let k_min = total.saturating_sub(b);
        let k_max = total.min(a);
        for k in k_min..=k_max {
            let m = total - k;
            let dst_off = k * stride;
            if m > 0 {
                let src_off = k * stride;
                for u in 0..=u_cap {
                    next[dst_off + u] += cur[src_off + u];
                }
            }
            if k > 0 && m <= u_cap {
                let src_off = (k - 1) * stride;
                for u in m..=u_cap {
                    next[dst_off + u] += cur[src_off + u - m];
                }
            }
        }
        std::mem::swap(&mut cur, &mut next);
    }
    let row = &cur[a * stride..(a + 1) * stride];
    let tail: f64 = row.iter().copied().sum();
    if !tail.is_finite() {
        return None;
    }
    Some(((2.0 * tail) / total_ways).clamp(0.0, 1.0))
}

fn binom_f64(n: usize, k: usize) -> Option<f64> {
    let r = k.min(n - k);
    let mut acc = 1.0f64;
    for i in 1..=r {
        acc = (acc * ((n - r + i) as f64)) / (i as f64);
        if !acc.is_finite() {
            return None;
        }
    }
    if acc > 0.0 { Some(acc) } else { None }
}

/// Complementary error function `erfc(x)` for `x >= 0` (Abramowitz & Stegun 7.1.26, `|err| < 1.5e-7`).
fn erfc_approx(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let r = poly * (-z * z).exp();
    if x >= 0.0 { r } else { 2.0 - r }
}

/// Named collection of multi-seed [`FuzzReport`]s for ablation comparison.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AblationSeries {
    /// Human-readable configuration name (e.g. `"baseline"`, `"no_cmplog"`).
    pub name: String,
    /// Reports collected across independent deterministic seeds.
    pub reports: Vec<FuzzReport>,
}

/// Compare two multi-seed [`FuzzReport`] series across standard fuzzing metrics.
pub fn compare_ablation_reports(
    baseline_name: &str,
    baseline: &[FuzzReport],
    variant_name: &str,
    variant: &[FuzzReport],
) -> Result<Vec<ComparisonSummary>, FuzzError> {
    type MetricSpec = (&'static str, fn(&FuzzReport) -> f64);
    let specs: &[MetricSpec] = &[
        ("unique_edges", |r| r.unique_edges as f64),
        ("executions", |r| r.executions as f64),
        ("crashes", |r| r.crashes as f64),
        ("corpus_size", |r| r.corpus_size as f64),
        ("median_restore_ns", |r| r.median_restore_ns as f64),
        ("elapsed_ms", |r| r.elapsed_ms as f64),
    ];
    let mut out = Vec::with_capacity(specs.len());
    for &(metric, extract) in specs {
        let a: Vec<f64> = baseline.iter().map(extract).collect();
        let b: Vec<f64> = variant.iter().map(extract).collect();
        out.push(compare_named(metric, baseline_name, &a, variant_name, &b)?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_and_separated_samples() {
        let same = mann_whitney_u(&[10.0, 20.0, 30.0], &[10.0, 20.0, 30.0]).expect("same");
        assert!((same.a12 - 0.5).abs() < 1e-12);
        assert_eq!(same.magnitude, EffectMagnitude::Negligible);
        assert!((same.p_value - 1.0).abs() < 1e-12);
        assert_eq!(same.tied_groups, 3);
        assert_eq!(same.higher_label, None);

        // 4 vs 4 completely separated: C(8,4) = 70, two-sided exact p = 2/70.
        let sep =
            mann_whitney_u(&[100.0, 101.0, 102.0, 103.0], &[1.0, 2.0, 3.0, 4.0]).expect("sep");
        assert!(sep.exact_p);
        assert!((sep.a12 - 1.0).abs() < 1e-12);
        assert_eq!(sep.magnitude, EffectMagnitude::Large);
        assert!((sep.u_stat - 0.0).abs() < 1e-12);
        assert!((sep.p_value - (2.0 / 70.0)).abs() < 1e-12);
        assert_eq!(sep.higher_label.as_deref(), Some("baseline"));

        // Reversed: A12 = 0.0.
        let rev =
            mann_whitney_u(&[1.0, 2.0, 3.0, 4.0], &[100.0, 101.0, 102.0, 103.0]).expect("rev");
        assert!((rev.a12 - 0.0).abs() < 1e-12);
        assert_eq!(rev.higher_label.as_deref(), Some("variant"));
    }

    #[test]
    fn exact_p_matches_known_u_table_and_rejects_bad_inputs() {
        // 3 vs 3 with U = 1: C(6,3) = 20, count(U=0)=1, count(U=1)=1 -> tail=2 -> p = 4/20 = 0.2.
        let r = mann_whitney_u(&[1.0, 2.0, 4.0], &[3.0, 5.0, 6.0]).expect("u1");
        assert!(r.exact_p);
        assert!((r.u_a - 1.0).abs() < 1e-12);
        assert!((r.p_value - 0.2).abs() < 1e-12);
        assert!((r.a12 - (1.0 / 9.0)).abs() < 1e-12);

        // Reject empty and non-finite.
        assert!(mann_whitney_u(&[], &[1.0]).is_err());
        assert!(mann_whitney_u(&[1.0], &[]).is_err());
        assert!(mann_whitney_u(&[f64::NAN], &[1.0]).is_err());
        assert!(mann_whitney_u(&[1.0], &[f64::INFINITY]).is_err());
    }

    #[test]
    fn compare_ablation_reports_emits_all_metrics() {
        let base: Vec<FuzzReport> = [100usize, 105, 110, 108]
            .into_iter()
            .map(|edges| FuzzReport {
                executions: 10_000,
                unique_edges: edges,
                crashes: 1,
                median_restore_ns: 5_000,
                ..FuzzReport::default()
            })
            .collect();
        let no_cmp: Vec<FuzzReport> = [40usize, 42, 45, 41]
            .into_iter()
            .map(|edges| FuzzReport {
                executions: 10_000,
                unique_edges: edges,
                crashes: 0,
                median_restore_ns: 5_000,
                ..FuzzReport::default()
            })
            .collect();
        let rows = compare_ablation_reports("baseline", &base, "no_cmplog", &no_cmp).expect("cmp");
        assert_eq!(rows.len(), 6);
        let edges_row = &rows[0];
        assert_eq!(edges_row.metric, "unique_edges");
        assert!((edges_row.a12 - 1.0).abs() < 1e-12);
        assert_eq!(edges_row.magnitude, EffectMagnitude::Large);
        assert!((edges_row.summary_a.median - 106.5).abs() < 1e-12);
    }

    #[test]
    fn skewed_large_sample_uses_normal_approx_without_blowup() {
        let big: Vec<f64> = (1..=4_096).map(|v| v as f64).collect();
        let res = mann_whitney_u(&big, &[0.0]).expect("skewed 4096x1");
        assert!(!res.exact_p);
        assert!(res.p_value.is_finite() && (0.0..=1.0).contains(&res.p_value));
        assert!((res.a12 - 1.0).abs() < 1e-12);
    }
}
