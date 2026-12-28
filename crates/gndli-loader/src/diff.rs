//! Deterministic multi-pass binary diffing across [`gndli_core::ProgramView`] snapshots.

use std::collections::BTreeMap;

use gndli_core::{
    Address, Confidence, FastMap, FastSet, FuncId, Function, ProgramView,
    new_fast_map_with_capacity, new_fast_set_with_capacity,
};
use serde::{Deserialize, Serialize};

use crate::bsim_auto::extract_opcode_tokens;
use crate::bsim_lifted::is_placeholder_name;
use crate::fid::{FunctionSig, FunctionSigInput, StructuralKey};
use crate::text_diff::ProgramDiffSummary;

/// Maximum byte length hashed for a single function by [`compute_byte_signatures`].
const MAX_FUNC_SIG_BYTES: u64 = 1024 * 1024;

/// Minimum CFG/size similarity score (in basis points) accepted in the greedy fallback pass.
const MIN_CFG_SIMILARITY_BPS: u16 = 5_000;

/// Minimum opcode-class token count required for automatic Layer-0 Pass-3 structural matching.
const MIN_AUTO_STRUCTURAL_TOKENS: usize = 4;

/// Maximum `|rem_a| * |rem_b|` product evaluated exhaustively in [`match_by_similarity`].
const MAX_FAST_SIM_EXACT_PAIRS: usize = 250_000;

/// Hard upper bound on total candidate pair evaluations in [`match_by_similarity`].
const MAX_FAST_SIM_PAIRS_TOTAL: usize = 500_000;

/// Maximum candidate pairs examined per function in `A` when windowed matching is active.
const MAX_FAST_SIM_WINDOW_PER_FUNC: usize = 64;

/// Hard upper bound on retained scored candidate pairs in [`match_by_similarity`].
const MAX_FAST_SIM_CANDIDATES: usize = 100_000;

/// Minimum function byte length considered by size-only similarity matching.
const MIN_SIZE_ONLY_BYTES: u64 = 8;

/// Denominator for size-window lower bound (`MIN_CFG_SIMILARITY_BPS / 10_000 = 1/2`).
const FAST_SIM_SIZE_RATIO_DEN: u64 = 2;

/// Pass that produced a [`FunctionMatch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DiffMatchKind {
    /// Identical normalized/masked function byte digest and byte length.
    ExactBytes,
    /// Identical non-generic function name (unique within both unmatched pools).
    ExactName,
    /// Identical [`FunctionSig`] structural key (length, mnemonic digest, CFG edge digest).
    FidStructural,
    /// Greedy bipartite match based on CFG/call/string-ref/size similarity.
    CfgSimilarity,
}

/// Pair of matched functions between program `A` and program `B`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FunctionMatch {
    /// Function identifier in program `A`.
    pub func_a: FuncId,
    /// Entry address in program `A`.
    pub addr_a: Address,
    /// Function name in program `A`.
    pub name_a: String,
    /// Function identifier in program `B`.
    pub func_b: FuncId,
    /// Entry address in program `B`.
    pub addr_b: Address,
    /// Function name in program `B`.
    pub name_b: String,
    /// Matching pass that paired the two functions.
    pub kind: DiffMatchKind,
    /// Match confidence in basis points (`0..=10_000`).
    pub confidence: Confidence,
}

/// Result of comparing two [`ProgramView`] snapshots with [`diff_programs`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BinaryDiff {
    /// Deterministically ordered list of matched function pairs.
    pub matched: Vec<FunctionMatch>,
    /// Functions present in `A` with no match in `B`, sorted by ascending [`FuncId`].
    pub unmatched_a: Vec<FuncId>,
    /// Functions present in `B` with no match in `A`, sorted by ascending [`FuncId`].
    pub unmatched_b: Vec<FuncId>,
    /// Overall similarity score in basis points (`0..=10_000`), computed as the confidence-weighted
    /// match coverage over `max(|A|, |B|)` (`10_000` when both programs have zero functions).
    pub similarity_bps: u16,
    /// Ordered list of passes whose candidate pairing was capped to prevent quadratic blow-up.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub truncated_stages: Vec<DiffMatchKind>,
}

impl BinaryDiff {
    /// Build a unified [`ProgramDiffSummary`] describing this fast diff result.
    #[must_use]
    pub fn summary(&self, label_a: &str, label_b: &str) -> ProgramDiffSummary {
        ProgramDiffSummary::from_binary_diff(label_a, label_b, self)
    }
}

/// Compute bytes-only [`FunctionSig`]s for all functions in `view` with a non-zero size whose
/// bytes can be read from memory (skipping functions larger than 1 MiB or unmapped).
#[must_use]
pub fn compute_byte_signatures(view: &ProgramView) -> BTreeMap<FuncId, FunctionSig> {
    let mut sigs = BTreeMap::new();
    for func in view.functions() {
        let Some(size) = func.size else {
            continue;
        };
        if size == 0 || size > MAX_FUNC_SIG_BYTES {
            continue;
        }
        let Ok(len) = usize::try_from(size) else {
            continue;
        };
        if let Ok(bytes) = view.read_bytes(func.entry, len) {
            let _prev = sigs.insert(func.id, FunctionSig::from_bytes(&bytes, &[]));
        }
    }
    sigs
}

/// Compute fast Layer-0 [`FunctionSig`]s combining exact unmasked bytes with lightweight
/// opcode-class mnemonic tokens (when at least 4 tokens are extracted) so Pass 3
/// (`FidStructural`) of [`diff_programs`] runs without requiring a SLEIGH lifter.
#[must_use]
pub fn compute_fast_signatures(view: &ProgramView) -> BTreeMap<FuncId, FunctionSig> {
    let mut sigs = BTreeMap::new();
    let arch = view.arch();
    let endian = view.endian();
    for func in view.functions() {
        let Some(size) = func.size else {
            continue;
        };
        if size == 0 || size > MAX_FUNC_SIG_BYTES {
            continue;
        }
        let Ok(len) = usize::try_from(size) else {
            continue;
        };
        if let Ok(bytes) = view.read_bytes(func.entry, len) {
            let tokens = extract_opcode_tokens(arch, endian, &bytes, &[]);
            let sig = if tokens.len() >= MIN_AUTO_STRUCTURAL_TOKENS {
                let refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
                FunctionSig::compute(&FunctionSigInput {
                    bytes: &bytes,
                    mask_rules: &[],
                    mnemonics: &refs,
                    ..FunctionSigInput::default()
                })
            } else {
                FunctionSig::from_bytes(&bytes, &[])
            };
            let _prev = sigs.insert(func.id, sig);
        }
    }
    sigs
}

/// Deterministically match functions in `a` against functions in `b` using four ordered passes:
///
/// 1. **Exact bytes** (`(byte_len, exact_bytes_hash)` with `byte_len > 0`).
/// 2. **Exact name** (non-empty, non-placeholder names unique in each remaining unmatched pool).
/// 3. **FID structural** (`StructuralKey` when `has_mnemonics()` is true).
/// 4. **Greedy bipartite CFG/size similarity** (scored on byte length, structural length,
///    call-target count, string-ref count, and CFG/mnemonic digest agreement).
#[must_use]
pub fn diff_programs(
    a: &ProgramView,
    b: &ProgramView,
    sigs_a: &BTreeMap<FuncId, FunctionSig>,
    sigs_b: &BTreeMap<FuncId, FunctionSig>,
) -> BinaryDiff {
    let mut funcs_a: FastMap<FuncId, &Function> = new_fast_map_with_capacity(sigs_a.len().max(16));
    for f in a.functions() {
        let _p = funcs_a.insert(f.id, f);
    }
    let mut funcs_b: FastMap<FuncId, &Function> = new_fast_map_with_capacity(sigs_b.len().max(16));
    for f in b.functions() {
        let _p = funcs_b.insert(f.id, f);
    }

    let mut matched = Vec::new();
    let cap = funcs_a.len().min(funcs_b.len());
    let mut used_a: FastSet<FuncId> = new_fast_set_with_capacity(cap);
    let mut used_b: FastSet<FuncId> = new_fast_set_with_capacity(cap);

    // Pass 1: exact bytes (unique keys first at 10_000 bps, then remaining multi-bucket hits at
    // 9_200 bps paired in deterministic ascending `(entry, id)` order, preferring same-name).
    match_by_exact_bytes(
        &funcs_a,
        &funcs_b,
        sigs_a,
        sigs_b,
        &mut used_a,
        &mut used_b,
        &mut matched,
    );

    // Pass 2: exact non-generic function name (unique in both unmatched pools).
    match_by_exact_name(&funcs_a, &funcs_b, &mut used_a, &mut used_b, &mut matched);

    // Pass 3: FID structural key (uses caller mnemonics, falling back to Layer-0 opcode-class
    // tokens on same-ISA byte-only signatures so Pass 3 is never dead in Fast mode).
    match_by_structural(
        StructuralCtx {
            view_a: a,
            view_b: b,
            funcs_a: &funcs_a,
            funcs_b: &funcs_b,
            sigs_a,
            sigs_b,
        },
        &mut BucketState {
            used_a: &mut used_a,
            used_b: &mut used_b,
            matched: &mut matched,
        },
    );

    // Pass 4: bounded greedy bipartite CFG/size similarity over remaining unmatched functions.
    let mut truncated_stages = Vec::new();
    if match_by_similarity(
        &funcs_a,
        &funcs_b,
        sigs_a,
        sigs_b,
        &mut used_a,
        &mut used_b,
        &mut matched,
    ) {
        truncated_stages.push(DiffMatchKind::CfgSimilarity);
    }

    matched.sort_by(|x, y| {
        x.kind
            .cmp(&y.kind)
            .then_with(|| y.confidence.cmp(&x.confidence))
            .then_with(|| x.addr_a.cmp(&y.addr_a))
            .then_with(|| x.func_a.cmp(&y.func_a))
            .then_with(|| x.addr_b.cmp(&y.addr_b))
            .then_with(|| x.func_b.cmp(&y.func_b))
    });

    let mut unmatched_a: Vec<FuncId> = funcs_a
        .keys()
        .copied()
        .filter(|id| !used_a.contains(id))
        .collect();
    let mut unmatched_b: Vec<FuncId> = funcs_b
        .keys()
        .copied()
        .filter(|id| !used_b.contains(id))
        .collect();
    unmatched_a.sort_unstable();
    unmatched_b.sort_unstable();

    let denom = funcs_a.len().max(funcs_b.len());
    let similarity_bps = if denom == 0 {
        Confidence::MAX_BPS
    } else {
        let weighted: u64 = matched.iter().map(|m| u64::from(m.confidence.bps())).sum();
        let avg = weighted / (denom as u64);
        u16::try_from(avg)
            .unwrap_or(Confidence::MAX_BPS)
            .min(Confidence::MAX_BPS)
    };

    BinaryDiff {
        matched,
        unmatched_a,
        unmatched_b,
        similarity_bps,
        truncated_stages,
    }
}

fn push_match(
    fa: &Function,
    fb: &Function,
    kind: DiffMatchKind,
    bps: u16,
    used_a: &mut FastSet<FuncId>,
    used_b: &mut FastSet<FuncId>,
    matched: &mut Vec<FunctionMatch>,
) {
    if used_a.contains(&fa.id) || used_b.contains(&fb.id) {
        return;
    }
    let _ins_a = used_a.insert(fa.id);
    let _ins_b = used_b.insert(fb.id);
    matched.push(FunctionMatch {
        func_a: fa.id,
        addr_a: fa.entry,
        name_a: fa.name.clone(),
        func_b: fb.id,
        addr_b: fb.entry,
        name_b: fb.name.clone(),
        kind,
        confidence: Confidence::new_clamped(bps),
    });
}

fn match_by_exact_bytes(
    funcs_a: &FastMap<FuncId, &Function>,
    funcs_b: &FastMap<FuncId, &Function>,
    sigs_a: &BTreeMap<FuncId, FunctionSig>,
    sigs_b: &BTreeMap<FuncId, FunctionSig>,
    used_a: &mut FastSet<FuncId>,
    used_b: &mut FastSet<FuncId>,
    matched: &mut Vec<FunctionMatch>,
) {
    let mut bucket_a: BTreeMap<(u32, [u8; 32]), Vec<FuncId>> = BTreeMap::new();
    let mut bucket_b: BTreeMap<(u32, [u8; 32]), Vec<FuncId>> = BTreeMap::new();

    for (&id, sig) in sigs_a {
        if sig.byte_len > 0 && funcs_a.contains_key(&id) {
            bucket_a
                .entry((sig.byte_len, sig.exact_bytes_hash))
                .or_default()
                .push(id);
        }
    }
    for (&id, sig) in sigs_b {
        if sig.byte_len > 0 && funcs_b.contains_key(&id) {
            bucket_b
                .entry((sig.byte_len, sig.exact_bytes_hash))
                .or_default()
                .push(id);
        }
    }

    for (key, ids_a) in bucket_a {
        let Some(ids_b) = bucket_b.get(&key) else {
            continue;
        };
        let unique = ids_a.len() == 1 && ids_b.len() == 1;
        let bps = if unique { 10_000 } else { 9_200 };
        pair_bucket(
            &ids_a,
            ids_b,
            funcs_a,
            funcs_b,
            BucketPairParams {
                kind: DiffMatchKind::ExactBytes,
                bps,
            },
            &mut BucketState {
                used_a,
                used_b,
                matched,
            },
        );
    }
}

fn match_by_exact_name(
    funcs_a: &FastMap<FuncId, &Function>,
    funcs_b: &FastMap<FuncId, &Function>,
    used_a: &mut FastSet<FuncId>,
    used_b: &mut FastSet<FuncId>,
    matched: &mut Vec<FunctionMatch>,
) {
    let mut names_a: BTreeMap<&str, Vec<FuncId>> = BTreeMap::new();
    let mut names_b: BTreeMap<&str, Vec<FuncId>> = BTreeMap::new();

    for (&id, func) in funcs_a {
        if !used_a.contains(&id) && !is_placeholder_name(&func.name) {
            names_a.entry(func.name.as_str()).or_default().push(id);
        }
    }
    for (&id, func) in funcs_b {
        if !used_b.contains(&id) && !is_placeholder_name(&func.name) {
            names_b.entry(func.name.as_str()).or_default().push(id);
        }
    }

    for (name, ids_a) in names_a {
        let Some(ids_b) = names_b.get(name) else {
            continue;
        };
        if ids_a.len() == 1
            && ids_b.len() == 1
            && let (Some(&fa), Some(&fb)) = (funcs_a.get(&ids_a[0]), funcs_b.get(&ids_b[0]))
        {
            push_match(
                fa,
                fb,
                DiffMatchKind::ExactName,
                9_500,
                used_a,
                used_b,
                matched,
            );
        }
    }
}

fn fallback_structural_key(view: &ProgramView, func: &Function) -> Option<StructuralKey> {
    let size = func.size.filter(|&s| s > 0 && s <= MAX_FUNC_SIG_BYTES)?;
    let Ok(len) = usize::try_from(size) else {
        return None;
    };
    let Ok(bytes) = view.read_bytes(func.entry, len) else {
        return None;
    };
    let tokens = extract_opcode_tokens(view.arch(), view.endian(), &bytes, &[]);
    if tokens.len() < MIN_AUTO_STRUCTURAL_TOKENS {
        return None;
    }
    let refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let sig = FunctionSig::compute(&FunctionSigInput {
        bytes: &[],
        mask_rules: &[],
        mnemonics: &refs,
        ..FunctionSigInput::default()
    });
    Some(sig.structural_key())
}

#[derive(Clone, Copy)]
struct StructuralCtx<'a> {
    view_a: &'a ProgramView,
    view_b: &'a ProgramView,
    funcs_a: &'a FastMap<FuncId, &'a Function>,
    funcs_b: &'a FastMap<FuncId, &'a Function>,
    sigs_a: &'a BTreeMap<FuncId, FunctionSig>,
    sigs_b: &'a BTreeMap<FuncId, FunctionSig>,
}

fn match_by_structural(ctx: StructuralCtx<'_>, state: &mut BucketState<'_>) {
    let allow_auto = ctx.view_a.arch() == ctx.view_b.arch();
    let mut bucket_a: BTreeMap<StructuralKey, Vec<FuncId>> = BTreeMap::new();
    let mut bucket_b: BTreeMap<StructuralKey, Vec<FuncId>> = BTreeMap::new();

    for (&id, sig) in ctx.sigs_a {
        if state.used_a.contains(&id) {
            continue;
        }
        let Some(&func) = ctx.funcs_a.get(&id) else {
            continue;
        };
        let key = if sig.has_mnemonics() {
            Some(sig.structural_key())
        } else if allow_auto {
            fallback_structural_key(ctx.view_a, func)
        } else {
            None
        };
        if let Some(k) = key {
            bucket_a.entry(k).or_default().push(id);
        }
    }
    for (&id, sig) in ctx.sigs_b {
        if state.used_b.contains(&id) {
            continue;
        }
        let Some(&func) = ctx.funcs_b.get(&id) else {
            continue;
        };
        let key = if sig.has_mnemonics() {
            Some(sig.structural_key())
        } else if allow_auto {
            fallback_structural_key(ctx.view_b, func)
        } else {
            None
        };
        if let Some(k) = key {
            bucket_b.entry(k).or_default().push(id);
        }
    }

    for (key, ids_a) in bucket_a {
        let Some(ids_b) = bucket_b.get(&key) else {
            continue;
        };
        let unique = ids_a.len() == 1 && ids_b.len() == 1;
        let bps = if unique { 8_500 } else { 7_500 };
        pair_bucket(
            &ids_a,
            ids_b,
            ctx.funcs_a,
            ctx.funcs_b,
            BucketPairParams {
                kind: DiffMatchKind::FidStructural,
                bps,
            },
            state,
        );
    }
}

#[derive(Clone, Copy)]
struct BucketPairParams {
    kind: DiffMatchKind,
    bps: u16,
}

struct BucketState<'a> {
    used_a: &'a mut FastSet<FuncId>,
    used_b: &'a mut FastSet<FuncId>,
    matched: &'a mut Vec<FunctionMatch>,
}

fn pair_bucket(
    ids_a: &[FuncId],
    ids_b: &[FuncId],
    funcs_a: &FastMap<FuncId, &Function>,
    funcs_b: &FastMap<FuncId, &Function>,
    params: BucketPairParams,
    state: &mut BucketState<'_>,
) {
    let used_a = &mut *state.used_a;
    let used_b = &mut *state.used_b;
    let matched = &mut *state.matched;
    // First pair identical non-generic names inside the same bucket using an O(B) name index.
    let mut by_name_b: FastMap<&str, Vec<FuncId>> = new_fast_map_with_capacity(ids_b.len());
    for &id_b in ids_b {
        if used_b.contains(&id_b) {
            continue;
        }
        if let Some(&fb) = funcs_b.get(&id_b)
            && !is_placeholder_name(&fb.name)
        {
            by_name_b.entry(fb.name.as_str()).or_default().push(id_b);
        }
    }
    let mut name_cursors: FastMap<&str, usize> = new_fast_map_with_capacity(by_name_b.len());
    for &id_a in ids_a {
        if used_a.contains(&id_a) {
            continue;
        }
        let Some(&fa) = funcs_a.get(&id_a) else {
            continue;
        };
        if is_placeholder_name(&fa.name) {
            continue;
        }
        let Some(list_b) = by_name_b.get(fa.name.as_str()) else {
            continue;
        };
        let cursor = name_cursors.entry(fa.name.as_str()).or_insert(0);
        while let Some(&id_b) = list_b.get(*cursor) {
            *cursor += 1;
            if used_b.contains(&id_b) {
                continue;
            }
            if let Some(&fb) = funcs_b.get(&id_b) {
                push_match(fa, fb, params.kind, params.bps, used_a, used_b, matched);
                break;
            }
        }
    }

    // Then pair remaining entries in deterministic sorted `(entry, id)` order.
    let mut rem_a: Vec<FuncId> = ids_a
        .iter()
        .copied()
        .filter(|id| !used_a.contains(id))
        .collect();
    let mut rem_b: Vec<FuncId> = ids_b
        .iter()
        .copied()
        .filter(|id| !used_b.contains(id))
        .collect();
    rem_a.sort_by_key(|id| (funcs_a.get(id).map(|f| f.entry), *id));
    rem_b.sort_by_key(|id| (funcs_b.get(id).map(|f| f.entry), *id));

    for (id_a, id_b) in rem_a.into_iter().zip(rem_b) {
        if let (Some(&fa), Some(&fb)) = (funcs_a.get(&id_a), funcs_b.get(&id_b)) {
            push_match(fa, fb, params.kind, params.bps, used_a, used_b, matched);
        }
    }
}

#[derive(Clone, Copy)]
struct IndexedFunc<'a> {
    size_key: u64,
    func: &'a Function,
}

#[derive(Clone, Copy)]
struct SimilarityCandidate {
    score: u16,
    func_a: FuncId,
    func_b: FuncId,
}

fn effective_size_key(func: &Function, sig: Option<&FunctionSig>) -> u64 {
    if let Some(s) = sig
        && s.byte_len > 0
    {
        return u64::from(s.byte_len);
    }
    func.size.unwrap_or(0)
}

fn match_by_similarity(
    funcs_a: &FastMap<FuncId, &Function>,
    funcs_b: &FastMap<FuncId, &Function>,
    sigs_a: &BTreeMap<FuncId, FunctionSig>,
    sigs_b: &BTreeMap<FuncId, FunctionSig>,
    used_a: &mut FastSet<FuncId>,
    used_b: &mut FastSet<FuncId>,
    matched: &mut Vec<FunctionMatch>,
) -> bool {
    let mut rem_a: Vec<IndexedFunc<'_>> = funcs_a
        .iter()
        .filter(|(id, _)| !used_a.contains(*id))
        .map(|(id, &func)| IndexedFunc {
            size_key: effective_size_key(func, sigs_a.get(id)),
            func,
        })
        .collect();
    let mut rem_b: Vec<IndexedFunc<'_>> = funcs_b
        .iter()
        .filter(|(id, _)| !used_b.contains(*id))
        .map(|(id, &func)| IndexedFunc {
            size_key: effective_size_key(func, sigs_b.get(id)),
            func,
        })
        .collect();

    if rem_a.is_empty() || rem_b.is_empty() {
        return false;
    }

    rem_a.sort_unstable_by(|x, y| {
        x.size_key
            .cmp(&y.size_key)
            .then_with(|| x.func.entry.cmp(&y.func.entry))
            .then_with(|| x.func.id.cmp(&y.func.id))
    });
    rem_b.sort_unstable_by(|x, y| {
        x.size_key
            .cmp(&y.size_key)
            .then_with(|| x.func.entry.cmp(&y.func.entry))
            .then_with(|| x.func.id.cmp(&y.func.id))
    });

    let exact_mode = rem_a.len().saturating_mul(rem_b.len()) <= MAX_FAST_SIM_EXACT_PAIRS;
    let mut truncated = false;
    let mut pairs_checked = 0usize;
    let mut candidates: Vec<SimilarityCandidate> = Vec::new();

    'outer: for item_a in &rem_a {
        let fa = item_a.func;
        let sa = sigs_a.get(&fa.id);
        let (win_lo, win_hi) = if exact_mode {
            (0usize, rem_b.len())
        } else {
            let min_sz = item_a.size_key / FAST_SIM_SIZE_RATIO_DEN;
            let max_sz = item_a.size_key.saturating_mul(FAST_SIM_SIZE_RATIO_DEN);
            let lo = rem_b.partition_point(|x| x.size_key < min_sz);
            let hi = rem_b.partition_point(|x| x.size_key <= max_sz);
            let span = hi.saturating_sub(lo);
            if span > MAX_FAST_SIM_WINDOW_PER_FUNC {
                truncated = true;
                let mid = rem_b.partition_point(|x| x.size_key < item_a.size_key);
                let half = MAX_FAST_SIM_WINDOW_PER_FUNC / 2;
                let start = mid
                    .saturating_sub(half)
                    .max(lo)
                    .min(hi - MAX_FAST_SIM_WINDOW_PER_FUNC);
                (start, start + MAX_FAST_SIM_WINDOW_PER_FUNC)
            } else {
                (lo, hi)
            }
        };

        for item_b in &rem_b[win_lo..win_hi] {
            if !exact_mode && pairs_checked >= MAX_FAST_SIM_PAIRS_TOTAL {
                truncated = true;
                break 'outer;
            }
            pairs_checked += 1;
            let fb = item_b.func;
            let sb = sigs_b.get(&fb.id);
            let score = pair_similarity_bps(fa, sa, fb, sb);
            if score >= MIN_CFG_SIMILARITY_BPS {
                if !exact_mode && candidates.len() >= MAX_FAST_SIM_CANDIDATES {
                    truncated = true;
                    break 'outer;
                }
                candidates.push(SimilarityCandidate {
                    score,
                    func_a: fa.id,
                    func_b: fb.id,
                });
            }
        }
    }

    candidates.sort_by(|x, y| {
        y.score
            .cmp(&x.score)
            .then_with(|| funcs_a[&x.func_a].entry.cmp(&funcs_a[&y.func_a].entry))
            .then_with(|| x.func_a.cmp(&y.func_a))
            .then_with(|| funcs_b[&x.func_b].entry.cmp(&funcs_b[&y.func_b].entry))
            .then_with(|| x.func_b.cmp(&y.func_b))
    });

    for cand in candidates {
        if used_a.contains(&cand.func_a) || used_b.contains(&cand.func_b) {
            continue;
        }
        if let (Some(&fa), Some(&fb)) = (funcs_a.get(&cand.func_a), funcs_b.get(&cand.func_b)) {
            push_match(
                fa,
                fb,
                DiffMatchKind::CfgSimilarity,
                cand.score,
                used_a,
                used_b,
                matched,
            );
        }
    }
    truncated
}

fn ratio_bps(a: u64, b: u64) -> u64 {
    a.min(b)
        .saturating_mul(10_000)
        .checked_div(a.max(b))
        .unwrap_or(10_000)
}

fn pair_similarity_bps(
    fa: &Function,
    sa: Option<&FunctionSig>,
    fb: &Function,
    sb: Option<&FunctionSig>,
) -> u16 {
    let mut weighted_sum = 0u64;
    let mut total_weight = 0u64;

    if let (Some(sa), Some(sb)) = (sa, sb) {
        if sa.has_mnemonics() && sb.has_mnemonics() {
            let mnem = if sa.mnemonic_digest == sb.mnemonic_digest {
                10_000
            } else {
                0
            };
            weighted_sum += mnem * 25;
            total_weight += 25;

            weighted_sum +=
                ratio_bps(u64::from(sa.structural_len), u64::from(sb.structural_len)) * 20;
            total_weight += 20;
        }
        if sa.cfg_edge_digest != [0u8; 32] && sb.cfg_edge_digest != [0u8; 32] {
            let cfg = if sa.cfg_edge_digest == sb.cfg_edge_digest {
                10_000
            } else {
                2_000
            };
            weighted_sum += cfg * 20;
            total_weight += 20;
        }
        if sa.call_target_count > 0 || sb.call_target_count > 0 {
            weighted_sum += ratio_bps(
                u64::from(sa.call_target_count),
                u64::from(sb.call_target_count),
            ) * 15;
            total_weight += 15;
        }
        if sa.string_ref_count > 0 || sb.string_ref_count > 0 {
            weighted_sum += ratio_bps(
                u64::from(sa.string_ref_count),
                u64::from(sb.string_ref_count),
            ) * 10;
            total_weight += 10;
        }
        if sa.byte_len > 0 && sb.byte_len > 0 {
            weighted_sum += ratio_bps(u64::from(sa.byte_len), u64::from(sb.byte_len)) * 10;
            total_weight += 10;
        }
    } else if let (Some(len_a), Some(len_b)) = (fa.size, fb.size)
        && len_a >= MIN_SIZE_ONLY_BYTES
        && len_b >= MIN_SIZE_ONLY_BYTES
    {
        weighted_sum += ratio_bps(len_a, len_b) * 10;
        total_weight += 10;
    }

    if total_weight == 0 {
        return 0;
    }
    let raw = (weighted_sum / total_weight).min(8_000);
    // Size-only fallback caps lower than full structural/CFG comparison.
    let cap = if total_weight <= 10 { 6_500 } else { 8_000 };
    u16::try_from(raw.min(cap)).unwrap_or(cap as u16)
}
