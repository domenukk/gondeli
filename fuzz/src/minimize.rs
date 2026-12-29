// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic corpus minimization (`cmin`) and single-input testcase minimization (`tmin`).
//!
//! Avoids pulling C++ `z3` into `fuzz/` by running deterministic greedy weighted set-cover
//! over `(edge_index, hitcount_bucket)` tuples for `cmin`, and binary chunk deletion +
//! zero-fill + byte-shrinking for `tmin` while strictly preserving a caller predicate.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use gndli_emu::Emulator;
use gndli_system::fuzz::{
    DEFAULT_COVERAGE_MAP_SIZE, FuzzDriver, FuzzOutcome, FuzzRunResult, InputTarget,
};
use serde::{Deserialize, Serialize};

use crate::config::FuzzError;
use crate::harness::IterationReset;

/// Canonical AFL-style 8-bit hitcount bucket (`0` -> unhit, `1..=8` buckets).
#[must_use]
pub const fn hitcount_bucket(count: u8) -> u8 {
    match count {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        4..=7 => 4,
        8..=15 => 5,
        16..=31 => 6,
        32..=127 => 7,
        128..=255 => 8,
    }
}

/// Extract deterministic `(edge_index, hitcount_bucket)` tuples from an 8-bit coverage map.
#[must_use]
pub fn extract_coverage_tuples(map: &[u8]) -> BTreeSet<(usize, u8)> {
    let mut out = BTreeSet::new();
    for (idx, &raw) in map.iter().enumerate() {
        let bucket = hitcount_bucket(raw);
        if bucket != 0 {
            let _ins = out.insert((idx, bucket));
        }
    }
    out
}

/// Summary returned by [`cmin_corpus`] and [`cmin_on_emulator`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CminReport {
    /// Total candidate inputs inspected.
    pub input_count: usize,
    /// Number of inputs retained in the minimized set.
    pub kept_count: usize,
    /// Zero-based indices into the original input slice (in greedy selection order).
    pub kept_indices: Vec<usize>,
    /// Retained minimized inputs (matching `kept_indices`).
    pub kept_inputs: Vec<Vec<u8>>,
    /// Total distinct `(edge_index, hitcount_bucket)` tuples covered by all inputs.
    pub total_tuples: usize,
    /// Distinct tuples covered by `kept_inputs` (always equals `total_tuples`).
    pub covered_tuples: usize,
}

/// Deterministic greedy set-cover corpus minimization (`cmin`).
///
/// Repeatedly picks the input maximizing newly covered tuples; ties break strictly by
/// shortest byte length, then lowest BLAKE3 digest, then lowest original index.
pub fn cmin_corpus<F>(inputs: &[Vec<u8>], mut observe: F) -> Result<CminReport, FuzzError>
where
    F: FnMut(&[u8]) -> Result<BTreeSet<(usize, u8)>, FuzzError>,
{
    let mut per_input: Vec<BTreeSet<(usize, u8)>> = Vec::with_capacity(inputs.len());
    let mut hashes: Vec<[u8; 32]> = Vec::with_capacity(inputs.len());
    let mut universe: BTreeSet<(usize, u8)> = BTreeSet::new();

    for inp in inputs {
        let tuples = observe(inp)?;
        for &t in &tuples {
            let _ins = universe.insert(t);
        }
        per_input.push(tuples);
        hashes.push(*blake3::hash(inp).as_bytes());
    }

    let mut remaining = universe.clone();
    let mut used = vec![false; inputs.len()];
    let mut kept_indices = Vec::new();
    let mut kept_inputs = Vec::new();

    while !remaining.is_empty() {
        let mut best: Option<(usize, usize)> = None;
        for idx in 0..inputs.len() {
            if used[idx] {
                continue;
            }
            let gain = per_input[idx].intersection(&remaining).count();
            if gain == 0 {
                continue;
            }
            let is_better = match best {
                None => true,
                Some((best_idx, best_gain)) => {
                    gain > best_gain
                        || (gain == best_gain
                            && (inputs[idx].len(), hashes[idx], idx)
                                < (inputs[best_idx].len(), hashes[best_idx], best_idx))
                }
            };
            if is_better {
                best = Some((idx, gain));
            }
        }
        let Some((pick, _gain)) = best else {
            break;
        };
        used[pick] = true;
        for t in &per_input[pick] {
            let _rem = remaining.remove(t);
        }
        kept_indices.push(pick);
        kept_inputs.push(inputs[pick].clone());
    }

    let total_tuples = universe.len();
    let covered_tuples = total_tuples.saturating_sub(remaining.len());
    Ok(CminReport {
        input_count: inputs.len(),
        kept_count: kept_indices.len(),
        kept_indices,
        kept_inputs,
        total_tuples,
        covered_tuples,
    })
}

fn run_one_with_reset<'r>(
    driver: &mut FuzzDriver,
    emu: &mut Emulator,
    input: &[u8],
    reset: &mut Option<&mut (dyn IterationReset + 'r)>,
) -> Result<FuzzRunResult, FuzzError> {
    let run_res = driver.run_one(emu, input);
    let restore_res = match reset.as_deref_mut() {
        Some(hook) => hook.restore_baseline(),
        None => Ok(()),
    };
    match run_res {
        Ok(res) => restore_res.map(|()| res),
        Err(run_err) => match restore_res {
            Ok(()) => Err(run_err.into()),
            Err(restore_err) => Err(FuzzError::Snapshot(format!(
                "{run_err}; restore also failed: {restore_err}"
            ))),
        },
    }
}

/// Minimize `inputs` against a live [`Emulator`] using [`FuzzDriver`]'s 8-bit coverage map.
pub fn cmin_on_emulator(
    emu: &mut Emulator,
    target: InputTarget,
    max_insns: u64,
    inputs: &[Vec<u8>],
) -> Result<CminReport, FuzzError> {
    cmin_on_emulator_with_reset(emu, target, max_insns, inputs, None)
}

pub(crate) fn cmin_on_emulator_with_reset<'r>(
    emu: &mut Emulator,
    target: InputTarget,
    max_insns: u64,
    inputs: &[Vec<u8>],
    mut reset: Option<&mut (dyn IterationReset + 'r)>,
) -> Result<CminReport, FuzzError> {
    let mut driver =
        FuzzDriver::from_emulator(emu, target, max_insns.max(1), DEFAULT_COVERAGE_MAP_SIZE, 0);
    cmin_corpus(inputs, |data| {
        let _res = run_one_with_reset(&mut driver, emu, data, &mut reset)?;
        Ok(extract_coverage_tuples(&driver.last_coverage_map()))
    })
}

/// Summary returned by [`tmin_input`] and [`tmin_crash_on_emulator`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TminReport {
    /// Original byte length.
    pub original_len: usize,
    /// Minimized byte length (`<= original_len`).
    pub minimized_len: usize,
    /// Number of candidate predicate evaluations performed.
    pub trials: usize,
    /// Number of bytes replaced with `0x00` during normalization.
    pub bytes_zeroed: usize,
    /// Minimized byte payload satisfying the predicate.
    pub minimized: Vec<u8>,
}

/// Deterministic single-input testcase minimization (`tmin`).
///
/// Phase 1: binary chunk deletion (ddmin-style, starting at `len / 2` down to `1`).
/// Phase 2: replace individual non-zero bytes with `0x00` when the predicate still holds.
/// Stops early once `trials >= max_iters`.
pub fn tmin_input<F>(
    input: &[u8],
    max_iters: usize,
    mut preserves: F,
) -> Result<TminReport, FuzzError>
where
    F: FnMut(&[u8]) -> Result<bool, FuzzError>,
{
    let budget = max_iters.max(1);
    let mut trials = 1usize;
    if !preserves(input)? {
        return Err(FuzzError::Config(
            "tmin initial input does not satisfy the target predicate".to_string(),
        ));
    }
    let original_len = input.len();
    let mut best = input.to_vec();

    // Phase 1: chunk deletion (largest power-of-two chunk down to 1).
    let mut chunk = (best.len() / 2).max(1);
    while best.len() > 1 && trials < budget {
        let mut pos = 0usize;
        let mut reduced = false;
        while pos < best.len() && trials < budget {
            let end = pos.saturating_add(chunk).min(best.len());
            let mut cand = Vec::with_capacity(best.len() - (end - pos));
            cand.extend_from_slice(&best[..pos]);
            cand.extend_from_slice(&best[end..]);
            trials += 1;
            if preserves(&cand)? {
                best = cand;
                reduced = true;
                if best.is_empty() {
                    break;
                }
            } else {
                pos += chunk;
            }
        }
        if !reduced {
            if chunk == 1 {
                break;
            }
            chunk = (chunk / 2).max(1);
        } else if chunk > best.len() {
            chunk = (best.len() / 2).max(1);
        }
    }

    // Try emptying a 1-byte input if allowed.
    if best.len() == 1 && trials < budget {
        trials += 1;
        if preserves(&[])? {
            best.clear();
        }
    }

    // Phase 2: normalize non-zero bytes to `0x00` for readability.
    let mut bytes_zeroed = 0usize;
    for idx in 0..best.len() {
        if trials >= budget {
            break;
        }
        if best[idx] == 0 {
            continue;
        }
        let saved = best[idx];
        best[idx] = 0;
        trials += 1;
        if preserves(&best)? {
            bytes_zeroed += 1;
        } else {
            best[idx] = saved;
        }
    }

    Ok(TminReport {
        original_len,
        minimized_len: best.len(),
        trials,
        bytes_zeroed,
        minimized: best,
    })
}

/// Minimize a crashing input against a live [`Emulator`], preserving the exact crashing
/// outcome discriminant and faulting address.
pub fn tmin_crash_on_emulator(
    emu: &mut Emulator,
    target: InputTarget,
    max_insns: u64,
    input: &[u8],
    max_iters: usize,
) -> Result<TminReport, FuzzError> {
    tmin_crash_on_emulator_with_reset(emu, target, max_insns, input, max_iters, None)
}

pub(crate) fn tmin_crash_on_emulator_with_reset<'r>(
    emu: &mut Emulator,
    target: InputTarget,
    max_insns: u64,
    input: &[u8],
    max_iters: usize,
    mut reset: Option<&mut (dyn IterationReset + 'r)>,
) -> Result<TminReport, FuzzError> {
    let mut driver =
        FuzzDriver::from_emulator(emu, target, max_insns.max(1), DEFAULT_COVERAGE_MAP_SIZE, 0);
    let initial = run_one_with_reset(&mut driver, emu, input, &mut reset)?.outcome;
    let target_key = crash_key(&initial).ok_or_else(|| {
        FuzzError::Config(format!(
            "tmin_crash_on_emulator expected crashing input, got {initial:?}"
        ))
    })?;
    tmin_input(input, max_iters, |cand| {
        let out = run_one_with_reset(&mut driver, emu, cand, &mut reset)?.outcome;
        Ok(crash_key(&out) == Some(target_key))
    })
}

fn crash_key(outcome: &FuzzOutcome) -> Option<(&'static str, u64)> {
    match outcome {
        FuzzOutcome::Crash { addr, .. } => Some(("crash", *addr)),
        FuzzOutcome::Sanitizer { addr, .. } => Some(("sanitizer", *addr)),
        FuzzOutcome::Ok
        | FuzzOutcome::Halted
        | FuzzOutcome::Timeout
        | FuzzOutcome::Unmodeled { .. } => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cmin_selects_minimal_deterministic_cover() {
        let inputs = vec![
            b"AAAA_redundant_long".to_vec(),
            b"AB".to_vec(),
            b"B".to_vec(),
            b"CD".to_vec(),
        ];
        let rep = cmin_corpus(&inputs, |data| {
            let mut s = BTreeSet::new();
            for &b in data {
                if matches!(b, b'A'..=b'D') {
                    let _i = s.insert((usize::from(b), 1));
                }
            }
            Ok(s)
        })
        .expect("cmin");
        assert_eq!(rep.total_tuples, 4);
        assert_eq!(rep.covered_tuples, 4);
        assert_eq!(rep.kept_count, 2);
        let mut sorted = rep.kept_inputs.clone();
        sorted.sort();
        assert_eq!(sorted, vec![b"AB".to_vec(), b"CD".to_vec()]);
    }

    #[test]
    fn tmin_shrinks_and_normalizes_while_preserving_predicate() {
        let orig = b"xxxxMAGICyyyyZZZZ";
        let rep = tmin_input(orig, 512, |data| Ok(data.windows(2).any(|w| w == b"G!"))).is_err();
        assert!(rep);

        let rep2 = tmin_input(b"xxxxG!yyyy", 512, |data| {
            Ok(data.windows(2).any(|w| w == b"G!"))
        })
        .expect("tmin");
        assert_eq!(rep2.minimized, b"G!");
        assert_eq!(rep2.minimized_len, 2);

        let rep3 = tmin_input(b"aG!", 512, |data| {
            Ok(data.len() >= 3 && &data[1..3] == b"G!")
        })
        .expect("tmin zero");
        assert_eq!(rep3.minimized, b"\0G!");
        assert_eq!(rep3.bytes_zeroed, 1);
    }
}
