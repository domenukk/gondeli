// SPDX-License-Identifier: MIT OR Apache-2.0
//! Extended basic-block matching stages for the 18-stage [`crate::diff_basic_blocks`] cascade.
//!
//! Strictly deterministic (`BTreeMap`/`BTreeSet`), `#![forbid(unsafe_code)]`, and
//! `wasm32-unknown-unknown`-clean.

use std::collections::BTreeSet;

use crate::bsim_spp::{BlockMatchStage, BlockState, match_unique_key};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct MaskedBytesKey {
    byte_len: u32,
    hash: [u8; 32],
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct MnemonicSeqKey {
    len: u32,
    digest: [u8; 32],
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct SelfLoopKey {
    pred_count: usize,
    succ_count: usize,
    spp_count: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct MdBlockKey {
    md_index: u64,
    pred_count: usize,
    succ_count: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct LoopHeaderKey {
    loop_depth: u16,
    pred_count: usize,
    succ_count: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct IdomKey {
    mapped_idom: u64,
    pred_count: usize,
    succ_count: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct BranchEdgeSlot {
    mapped_pred: u64,
    edge_kind: u8,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct LengthDegreeKey {
    byte_len: u32,
    mnem_len: usize,
    pred_count: usize,
    succ_count: usize,
}

fn mnemonic_sequence_digest(mnemonics: &[String]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    let _d = hasher.update(b"gndli::bb_mnem::v1\0");
    for m in mnemonics {
        let lower = m.to_ascii_lowercase();
        let _h1 = hasher.update(&(lower.len() as u32).to_le_bytes());
        let _h2 = hasher.update(lower.as_bytes());
    }
    *hasher.finalize().as_bytes()
}

fn map_block_to_b(st: &BlockState<'_>, id: u64, is_a: bool) -> Option<u64> {
    if is_a {
        st.a_to_b.get(&id).copied()
    } else if st.used_b.contains(&id) {
        Some(id)
    } else {
        None
    }
}

fn has_matched_neighbor(st: &BlockState<'_>, id: u64, is_a: bool) -> bool {
    let blk = if is_a { st.map_a[&id] } else { st.map_b[&id] };
    blk.preds
        .iter()
        .chain(blk.succs.iter())
        .any(|&n| map_block_to_b(st, n, is_a).is_some())
}

/// Stage 2: unique `(byte_len, masked_bytes_hash)`.
pub(crate) fn stage_masked_bytes(st: &mut BlockState<'_>, ids_a: &[u64], ids_b: &[u64]) {
    match_unique_key(
        st,
        ids_a,
        ids_b,
        BlockMatchStage::MaskedBytes,
        9_800,
        |s, id, is_a| {
            let blk = if is_a { s.map_a[&id] } else { s.map_b[&id] };
            let hash = (blk.byte_len > 0)
                .then_some(blk.masked_bytes_hash)
                .flatten()?;
            Some(MaskedBytesKey {
                byte_len: blk.byte_len,
                hash,
            })
        },
    );
}

/// Stage 3: unique ordered lowercase mnemonic sequence digest (`mnemonics.len() >= 2`).
pub(crate) fn stage_mnemonic_sequence(st: &mut BlockState<'_>, ids_a: &[u64], ids_b: &[u64]) {
    match_unique_key(
        st,
        ids_a,
        ids_b,
        BlockMatchStage::MnemonicSequence,
        9_650,
        |s, id, is_a| {
            let blk = if is_a { s.map_a[&id] } else { s.map_b[&id] };
            let len = u32::try_from(blk.mnemonics.len()).unwrap_or(u32::MAX);
            (blk.mnemonics.len() >= 2).then(|| MnemonicSeqKey {
                len,
                digest: mnemonic_sequence_digest(&blk.mnemonics),
            })
        },
    );
}

/// Stage 6: unique self-loop block (`succs.contains(&id)`) keyed by degree & `SPP` token count.
pub(crate) fn stage_self_loop(st: &mut BlockState<'_>, ids_a: &[u64], ids_b: &[u64]) {
    match_unique_key(
        st,
        ids_a,
        ids_b,
        BlockMatchStage::SelfLoop,
        8_950,
        |s, id, is_a| {
            let blk = if is_a { s.map_a[&id] } else { s.map_b[&id] };
            let spp = if is_a { s.spp_a[&id] } else { s.spp_b[&id] };
            blk.succs.contains(&id).then_some(SelfLoopKey {
                pred_count: blk.preds.len(),
                succ_count: blk.succs.len(),
                spp_count: spp.count,
            })
        },
    );
}

/// Stage 7: unique sorted `callees` set match (`callees.len() >= 2`).
pub(crate) fn stage_call_target_unique(st: &mut BlockState<'_>, ids_a: &[u64], ids_b: &[u64]) {
    match_unique_key(
        st,
        ids_a,
        ids_b,
        BlockMatchStage::CallTargetUnique,
        8_900,
        |s, id, is_a| {
            let blk = if is_a { s.map_a[&id] } else { s.map_b[&id] };
            (blk.callees.len() >= 2).then(|| blk.callees.iter().cloned().collect::<Vec<String>>())
        },
    );
}

/// Stage 8: unique sorted `string_refs` set match (`string_refs.len() >= 2`).
pub(crate) fn stage_string_unique(st: &mut BlockState<'_>, ids_a: &[u64], ids_b: &[u64]) {
    match_unique_key(
        st,
        ids_a,
        ids_b,
        BlockMatchStage::StringUnique,
        8_850,
        |s, id, is_a| {
            let blk = if is_a { s.map_a[&id] } else { s.map_b[&id] };
            (blk.string_refs.len() >= 2)
                .then(|| blk.string_refs.iter().cloned().collect::<Vec<String>>())
        },
    );
}

/// Stage 9: unique sorted `constants` set match (`constants.len() >= 2`).
pub(crate) fn stage_constant_unique(st: &mut BlockState<'_>, ids_a: &[u64], ids_b: &[u64]) {
    match_unique_key(
        st,
        ids_a,
        ids_b,
        BlockMatchStage::ConstantUnique,
        8_800,
        |s, id, is_a| {
            let blk = if is_a { s.map_a[&id] } else { s.map_b[&id] };
            (blk.constants.len() >= 2).then(|| blk.constants.iter().copied().collect::<Vec<u64>>())
        },
    );
}

/// Stages 11–12: unique top-down or bottom-up topological MD-index + degree match.
pub(crate) fn stage_md_index(
    st: &mut BlockState<'_>,
    ids_a: &[u64],
    ids_b: &[u64],
    top_down: bool,
) {
    let (stage, bps) = if top_down {
        (BlockMatchStage::MdIndexTopDown, 8_550)
    } else {
        (BlockMatchStage::MdIndexBottomUp, 8_500)
    };
    match_unique_key(st, ids_a, ids_b, stage, bps, |s, id, is_a| {
        let blk = if is_a { s.map_a[&id] } else { s.map_b[&id] };
        let md = if top_down {
            blk.md_index_top_down
        } else {
            blk.md_index_bottom_up
        }
        .filter(|&v| v != 0)?;
        Some(MdBlockKey {
            md_index: md,
            pred_count: blk.preds.len(),
            succ_count: blk.succs.len(),
        })
    });
}

/// Stage 13: unique loop-header block at matching `(loop_depth, preds, succs)` (`loop_depth > 0`).
pub(crate) fn stage_loop_header(st: &mut BlockState<'_>, ids_a: &[u64], ids_b: &[u64]) {
    match_unique_key(
        st,
        ids_a,
        ids_b,
        BlockMatchStage::LoopHeader,
        8_450,
        |s, id, is_a| {
            let blk = if is_a { s.map_a[&id] } else { s.map_b[&id] };
            (blk.is_loop_header && blk.loop_depth > 0).then_some(LoopHeaderKey {
                loop_depth: blk.loop_depth,
                pred_count: blk.preds.len(),
                succ_count: blk.succs.len(),
            })
        },
    );
}

/// Stage 14: unique unmatched block whose immediate dominator is already matched.
pub(crate) fn stage_dominator_tree(st: &mut BlockState<'_>, ids_a: &[u64], ids_b: &[u64]) {
    match_unique_key(
        st,
        ids_a,
        ids_b,
        BlockMatchStage::DominatorTree,
        8_400,
        |s, id, is_a| {
            let blk = if is_a { s.map_a[&id] } else { s.map_b[&id] };
            let idom = blk.idom.filter(|&d| d != id)?;
            let mapped_idom = map_block_to_b(s, idom, is_a)?;
            Some(IdomKey {
                mapped_idom,
                pred_count: blk.preds.len(),
                succ_count: blk.succs.len(),
            })
        },
    );
}

/// Stage 15: unique incoming typed branch-edge signature from already-matched predecessors.
pub(crate) fn stage_branch_edge_kind(st: &mut BlockState<'_>, ids_a: &[u64], ids_b: &[u64]) {
    match_unique_key(
        st,
        ids_a,
        ids_b,
        BlockMatchStage::BranchEdgeKind,
        8_350,
        |s, id, is_a| {
            let blk = if is_a { s.map_a[&id] } else { s.map_b[&id] };
            let mut slots: BTreeSet<BranchEdgeSlot> = BTreeSet::new();
            for &pred_id in &blk.preds {
                let Some(mapped_pred) = map_block_to_b(s, pred_id, is_a) else {
                    continue;
                };
                let Some(pred_blk) = (if is_a {
                    s.map_a.get(&pred_id)
                } else {
                    s.map_b.get(&pred_id)
                }) else {
                    continue;
                };
                if pred_blk.edge_kinds.len() != pred_blk.succs.len() {
                    continue;
                }
                for (idx, &succ) in pred_blk.succs.iter().enumerate() {
                    if succ == id && pred_blk.edge_kinds[idx] != 0 {
                        let _ins = slots.insert(BranchEdgeSlot {
                            mapped_pred,
                            edge_kind: pred_blk.edge_kinds[idx],
                        });
                    }
                }
            }
            (!slots.is_empty()).then(|| slots.into_iter().collect::<Vec<BranchEdgeSlot>>())
        },
    );
}

/// Stage 17: unique `(byte_len, mnemonics.len(), preds.len(), succs.len())` with `byte_len > 0`,
/// `mnemonics.len() >= 2`, and at least one already-matched CFG neighbor.
pub(crate) fn stage_length_and_degree(st: &mut BlockState<'_>, ids_a: &[u64], ids_b: &[u64]) {
    match_unique_key(
        st,
        ids_a,
        ids_b,
        BlockMatchStage::LengthAndDegree,
        7_700,
        |s, id, is_a| {
            let blk = if is_a { s.map_a[&id] } else { s.map_b[&id] };
            if blk.byte_len == 0 || blk.mnemonics.len() < 2 || !has_matched_neighbor(s, id, is_a) {
                return None;
            }
            Some(LengthDegreeKey {
                byte_len: blk.byte_len,
                mnem_len: blk.mnemonics.len(),
                pred_count: blk.preds.len(),
                succ_count: blk.succs.len(),
            })
        },
    );
}
