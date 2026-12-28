// SPDX-License-Identifier: MIT OR Apache-2.0
//! Extended function-level matching stages for the 17-stage `BinDiff` / `BSim` cascade.
//!
//! Covers stages 5–7 (`FidStructural`, `MdIndex`, `CfgEdgeHash`) and 10–12
//! (`DuplicateHashContext`, `CallSequence`, `RelaxedCallGraph`). All stages are strictly
//! deterministic (`BTreeMap`/`BTreeSet`), require concrete structural or anchor evidence, and
//! never emit blind heuristics.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::FuncId;

use crate::bsim::{CascadeStage, CascadeState, FunctionFeatures};
use crate::fid::{FunctionSig, StructuralKey};

const MIN_RELAXED_RATIO_BPS: u64 = 5_000;
const MIN_BSIM_COMPAT_BPS: u16 = 5_000;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct MdIndexKey {
    md_index: u64,
    block_count: u32,
    edge_count: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct CfgEdgeKey {
    block_count: u32,
    edge_count: u32,
    cfg_edge_digest: [u8; 32],
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct DuplicateContextKey {
    byte_len: u32,
    bytes_hash: [u8; 32],
    matched_callers: BTreeSet<FuncId>,
    matched_callees: BTreeSet<FuncId>,
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct NeighborhoodKey {
    matched_callers: BTreeSet<FuncId>,
    matched_callees: BTreeSet<FuncId>,
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct PairCand {
    func_a: FuncId,
    func_b: FuncId,
}

fn sorted_free_a(st: &CascadeState<'_>) -> Vec<FuncId> {
    let mut ids: Vec<FuncId> = st
        .funcs_a
        .keys()
        .copied()
        .filter(|&id| st.is_free_a(id))
        .collect();
    ids.sort_unstable();
    ids
}

fn sorted_free_b(st: &CascadeState<'_>) -> Vec<FuncId> {
    let mut ids: Vec<FuncId> = st
        .funcs_b
        .keys()
        .copied()
        .filter(|&id| st.is_free_b(id))
        .collect();
    ids.sort_unstable();
    ids
}

fn match_unique_func_key<K: Ord>(
    st: &mut CascadeState<'_>,
    stage: CascadeStage,
    bps: u16,
    key_a: impl Fn(&CascadeState<'_>, FuncId) -> Option<K>,
    key_b: impl Fn(&CascadeState<'_>, FuncId) -> Option<K>,
) {
    let mut ba: BTreeMap<K, Vec<FuncId>> = BTreeMap::new();
    let mut bb: BTreeMap<K, Vec<FuncId>> = BTreeMap::new();
    for id in sorted_free_a(st) {
        if let Some(k) = key_a(st, id) {
            ba.entry(k).or_default().push(id);
        }
    }
    for id in sorted_free_b(st) {
        if let Some(k) = key_b(st, id) {
            bb.entry(k).or_default().push(id);
        }
    }
    for (k, la) in ba {
        if la.len() == 1
            && let Some(lb) = bb.get(&k)
            && lb.len() == 1
        {
            let _ok = st.pair(la[0], lb[0], stage, bps);
        }
    }
}

/// Stage 5: unique [`FunctionSig::structural_key`] across unmatched functions with mnemonics.
pub(crate) fn stage_match_fid_structural(
    st: &mut CascadeState<'_>,
    exact_a: &BTreeMap<FuncId, FunctionSig>,
    exact_b: &BTreeMap<FuncId, FunctionSig>,
    masked_a: &BTreeMap<FuncId, FunctionSig>,
    masked_b: &BTreeMap<FuncId, FunctionSig>,
) {
    let extract = |id: FuncId,
                   feats: &BTreeMap<FuncId, FunctionFeatures>,
                   masked: &BTreeMap<FuncId, FunctionSig>,
                   exact: &BTreeMap<FuncId, FunctionSig>|
     -> Option<StructuralKey> {
        let sig = feats
            .get(&id)
            .and_then(|f| f.sig.as_ref())
            .or_else(|| masked.get(&id))
            .or_else(|| exact.get(&id))?;
        if sig.has_mnemonics() {
            Some(sig.structural_key())
        } else {
            None
        }
    };
    match_unique_func_key(
        st,
        CascadeStage::FidStructural,
        9_150,
        |s, id| extract(id, s.feat_a, masked_a, exact_a),
        |s, id| extract(id, s.feat_b, masked_b, exact_b),
    );
}

/// Stage 6: unique topological `(md_index, block_count, edge_count)` fingerprint.
pub(crate) fn stage_match_md_index(st: &mut CascadeState<'_>) {
    let extract = |feats: &BTreeMap<FuncId, FunctionFeatures>, id: FuncId| -> Option<MdIndexKey> {
        let f = feats.get(&id)?;
        let md_index = f.md_index.filter(|&v| v != 0)?;
        Some(MdIndexKey {
            md_index,
            block_count: f.block_count,
            edge_count: f.edge_count,
        })
    };
    match_unique_func_key(
        st,
        CascadeStage::MdIndex,
        9_120,
        |s, id| extract(s.feat_a, id),
        |s, id| extract(s.feat_b, id),
    );
}

/// Stage 7: unique `(block_count, edge_count, cfg_edge_digest)` when a non-zero CFG digest exists.
pub(crate) fn stage_match_cfg_edge_hash(st: &mut CascadeState<'_>) {
    let extract = |feats: &BTreeMap<FuncId, FunctionFeatures>, id: FuncId| -> Option<CfgEdgeKey> {
        let f = feats.get(&id)?;
        let sig = f.sig.as_ref()?;
        if sig.cfg_edge_digest == [0u8; 32] {
            return None;
        }
        Some(CfgEdgeKey {
            block_count: f.block_count,
            edge_count: f.edge_count,
            cfg_edge_digest: sig.cfg_edge_digest,
        })
    };
    match_unique_func_key(
        st,
        CascadeStage::CfgEdgeHash,
        9_100,
        |s, id| extract(s.feat_a, id),
        |s, id| extract(s.feat_b, id),
    );
}

fn matched_neighbors_in_b(
    st: &CascadeState<'_>,
    id: FuncId,
    is_a: bool,
) -> (BTreeSet<FuncId>, BTreeSet<FuncId>) {
    let Some(feat) = (if is_a {
        st.feat_a.get(&id)
    } else {
        st.feat_b.get(&id)
    }) else {
        return (BTreeSet::new(), BTreeSet::new());
    };
    let map_id = |nid: FuncId| -> Option<FuncId> {
        if is_a {
            st.a_to_b.get(&nid).copied()
        } else if st.b_to_a.contains_key(&nid) {
            Some(nid)
        } else {
            None
        }
    };
    let callers: BTreeSet<FuncId> = feat.callers.iter().filter_map(|&n| map_id(n)).collect();
    let callees: BTreeSet<FuncId> = feat.callees.iter().filter_map(|&n| map_id(n)).collect();
    (callers, callees)
}

/// Stage 10: disambiguate duplicate exact/masked byte-hash buckets via unique non-empty matched
/// caller/callee anchor context.
pub(crate) fn stage_duplicate_hash_context(
    st: &mut CascadeState<'_>,
    sigs_a: &BTreeMap<FuncId, FunctionSig>,
    sigs_b: &BTreeMap<FuncId, FunctionSig>,
    bps: u16,
) {
    let mut ba: BTreeMap<DuplicateContextKey, Vec<FuncId>> = BTreeMap::new();
    let mut bb: BTreeMap<DuplicateContextKey, Vec<FuncId>> = BTreeMap::new();
    for id in sorted_free_a(st) {
        let Some(sig) = sigs_a.get(&id).filter(|s| s.byte_len > 0) else {
            continue;
        };
        let (matched_callers, matched_callees) = matched_neighbors_in_b(st, id, true);
        if matched_callers.is_empty() && matched_callees.is_empty() {
            continue;
        }
        ba.entry(DuplicateContextKey {
            byte_len: sig.byte_len,
            bytes_hash: sig.exact_bytes_hash,
            matched_callers,
            matched_callees,
        })
        .or_default()
        .push(id);
    }
    for id in sorted_free_b(st) {
        let Some(sig) = sigs_b.get(&id).filter(|s| s.byte_len > 0) else {
            continue;
        };
        let (matched_callers, matched_callees) = matched_neighbors_in_b(st, id, false);
        if matched_callers.is_empty() && matched_callees.is_empty() {
            continue;
        }
        bb.entry(DuplicateContextKey {
            byte_len: sig.byte_len,
            bytes_hash: sig.exact_bytes_hash,
            matched_callers,
            matched_callees,
        })
        .or_default()
        .push(id);
    }
    for (key, la) in ba {
        if la.len() == 1
            && let Some(lb) = bb.get(&key)
            && lb.len() == 1
        {
            let _ok = st.pair(la[0], lb[0], CascadeStage::DuplicateHashContext, bps);
        }
    }
}

/// Stage 11: unique explicit `call_seq_hash` or unique ordered matched-callee anchor tuple
/// (length `>= 2`).
pub(crate) fn stage_match_call_sequence(st: &mut CascadeState<'_>) {
    match_unique_func_key(
        st,
        CascadeStage::CallSequence,
        8_900,
        |s, id| s.feat_a.get(&id).and_then(|f| f.call_seq_hash),
        |s, id| s.feat_b.get(&id).and_then(|f| f.call_seq_hash),
    );
    let seq_key = |s: &CascadeState<'_>, id: FuncId, is_a: bool| -> Option<Vec<FuncId>> {
        let feat = if is_a {
            s.feat_a.get(&id)?
        } else {
            s.feat_b.get(&id)?
        };
        let seq: Vec<FuncId> = feat
            .callees
            .iter()
            .filter_map(|&cid| {
                if is_a {
                    s.a_to_b.get(&cid).copied()
                } else if s.b_to_a.contains_key(&cid) {
                    Some(cid)
                } else {
                    None
                }
            })
            .collect();
        (seq.len() >= 2).then_some(seq)
    };
    match_unique_func_key(
        st,
        CascadeStage::CallSequence,
        8_880,
        |s, id| seq_key(s, id, true),
        |s, id| seq_key(s, id, false),
    );
}

fn ratio_bps(a: u32, b: u32) -> u64 {
    if a == 0 && b == 0 {
        return 10_000;
    }
    u64::from(a.min(b)).saturating_mul(10_000) / u64::from(a.max(b))
}

fn shape_compatible(st: &CascadeState<'_>, ia: FuncId, ib: FuncId) -> bool {
    let (Some(fa), Some(fb)) = (st.feat_a.get(&ia), st.feat_b.get(&ib)) else {
        return false;
    };
    if fa.block_count > 0
        && fb.block_count > 0
        && ratio_bps(fa.block_count, fb.block_count) < MIN_RELAXED_RATIO_BPS
    {
        return false;
    }
    if fa.edge_count > 0
        && fb.edge_count > 0
        && ratio_bps(fa.edge_count, fb.edge_count) < MIN_RELAXED_RATIO_BPS
    {
        return false;
    }
    if fa.loop_count > 0 && fb.loop_count > 0 && fa.loop_count != fb.loop_count {
        return false;
    }
    if let (Some(va), Some(vb)) = (&fa.bsim, &fb.bsim)
        && !va.is_zero()
        && !vb.is_zero()
        && va.cosine_bps(vb) < MIN_BSIM_COMPAT_BPS
    {
        return false;
    }
    true
}

/// Stage 12: unique combined `(matched_callers, matched_callees)` set of total size `>= 2` with
/// compatible CFG shape (`block_count`, `edge_count`, `loop_count`) and non-contradicting `BSim`.
pub(crate) fn stage_relaxed_callgraph(st: &mut CascadeState<'_>) {
    let mut ba: BTreeMap<NeighborhoodKey, Vec<FuncId>> = BTreeMap::new();
    let mut bb: BTreeMap<NeighborhoodKey, Vec<FuncId>> = BTreeMap::new();
    for id in sorted_free_a(st) {
        let (matched_callers, matched_callees) = matched_neighbors_in_b(st, id, true);
        if matched_callers.len().saturating_add(matched_callees.len()) >= 2 {
            ba.entry(NeighborhoodKey {
                matched_callers,
                matched_callees,
            })
            .or_default()
            .push(id);
        }
    }
    for id in sorted_free_b(st) {
        let (matched_callers, matched_callees) = matched_neighbors_in_b(st, id, false);
        if matched_callers.len().saturating_add(matched_callees.len()) >= 2 {
            bb.entry(NeighborhoodKey {
                matched_callers,
                matched_callees,
            })
            .or_default()
            .push(id);
        }
    }
    let mut pairs = Vec::new();
    for (key, la) in ba {
        if la.len() == 1
            && let Some(lb) = bb.get(&key)
            && lb.len() == 1
            && shape_compatible(st, la[0], lb[0])
        {
            pairs.push(PairCand {
                func_a: la[0],
                func_b: lb[0],
            });
        }
    }
    pairs.sort();
    for p in pairs {
        let _ok = st.pair(p.func_a, p.func_b, CascadeStage::RelaxedCallGraph, 8_850);
    }
}
