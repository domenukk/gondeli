// SPDX-License-Identifier: MIT OR Apache-2.0
//! Caller-supplied lifted feature types and deterministic merge helpers for [`crate::bsim`].
//!
//! Strictly deterministic (`BTreeMap`/`BTreeSet`), `#![forbid(unsafe_code)]`, and
//! `wasm32-unknown-unknown`-clean.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use gndli_core::{
    Address, FastMap, FastSet, FuncId, Function, ProgramView, new_fast_map,
    new_fast_map_with_capacity, new_fast_set,
};
use serde::{Deserialize, Serialize};

use crate::bsim::{
    BasicBlockFeatures, BlockDiffReport, BlockMatchStage, BsimVector, FunctionFeatures, SppHash,
};
use crate::bsim_auto::MAX_AUTO_FUNC_BYTES;
use crate::fid::{FunctionSig, FunctionSigInput};

/// Minimum non-placeholder callee names required to emit a cross-binary [`compute_call_seq_hash`].
const MIN_CALL_SEQ_LEN: usize = 2;

/// Domain separator prefixed to every [`compute_call_seq_hash`] BLAKE3 digest.
const CALL_SEQ_DOMAIN: &[u8] = b"gndli-loader::bsim::call_seq::v1\0";

/// Domain separator prefixed to every [`compute_cfg_edge_hash`] BLAKE3 digest.
const CFG_EDGE_HASH_DOMAIN: &[u8] = b"gndli-loader::bsim::cfg_edge_hash::v1\0";

/// FNV-1a 64-bit offset basis used for deterministic topological MD-index hashing.
const FNV64_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

/// FNV-1a 64-bit prime multiplier.
const FNV64_PRIME: u64 = 0x0100_0000_01b3;

/// Default outgoing edge-kind tag for a single fallthrough/unconditional edge.
const EDGE_KIND_FALLTHROUGH: u8 = 1;

/// Default outgoing edge-kind tag for the first successor of a conditional branch.
const EDGE_KIND_BRANCH_TRUE: u8 = 2;

/// Default outgoing edge-kind tag for the second successor of a conditional branch.
const EDGE_KIND_BRANCH_FALSE: u8 = 3;

/// Default outgoing edge-kind tag for multi-way switch edges (`succs.len() >= 3`).
const EDGE_KIND_SWITCH: u8 = 4;

/// Maximum iterative dominator refinement sweeps before terminating on malformed graphs.
const MAX_DOM_ITERS: usize = 256;

/// Optional caller-supplied lifted features for a single function, keyed by `Function::entry.offset`
/// in [`crate::diff_programs_bsim_with_features`].
///
/// Because `gndli-loader` sits at Layer 0 (without `gndli-lift` or `gndli-sleigh`), callers in
/// higher layers can supply intra-procedural CFG fingerprints, ordered call sequences, and scalar
/// constants derived from lifted P-code/IR directly into the 17-stage [`crate::bindiff_cascade`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiftedFunctionFeatures {
    /// Optional topological MD-index fingerprint of the function's CFG (`0` treated as absent).
    #[serde(default)]
    pub md_index: Option<u64>,
    /// Optional 32-byte CFG edge digest merged into [`FunctionSig::cfg_edge_digest`] (all-zero
    /// digest treated as absent).
    #[serde(default)]
    pub cfg_edge_hash: Option<[u8; 32]>,
    /// Lifted basic-block count (`0` if unknown).
    #[serde(default)]
    pub block_count: u32,
    /// Lifted intra-procedural CFG edge count (`0` if unknown).
    #[serde(default)]
    pub edge_count: u32,
    /// Lifted natural loop count (`0` if unknown).
    #[serde(default)]
    pub loop_count: u32,
    /// Ordered callee symbol names invoked by this function.
    ///
    /// Non-placeholder entries are added to `callee_names` and, when `call_seq_hash` is `None`
    /// and at least two non-placeholder names are present, hashed via [`compute_call_seq_hash`].
    #[serde(default)]
    pub call_sequence: Vec<String>,
    /// Optional explicit BLAKE3 digest over the function's ordered callee sequence (takes
    /// precedence over [`Self::call_sequence`]).
    #[serde(default)]
    pub call_seq_hash: Option<[u8; 32]>,
    /// Distinct scalar constants extracted from lifted instructions or IR.
    #[serde(default)]
    pub constants: BTreeSet<u64>,
    /// Distinct string literals referenced by the function.
    #[serde(default)]
    pub string_refs: BTreeSet<String>,
    /// Optional ordered P-code opcodes or instruction mnemonics.
    #[serde(default)]
    pub mnemonics: Vec<String>,
    /// Optional precomputed cross-arch [`BsimVector`].
    #[serde(default)]
    pub bsim: Option<BsimVector>,
    /// Optional precomputed [`SppHash`] (derived from `mnemonics` when `None` and `mnemonics`
    /// is non-empty).
    #[serde(default)]
    pub spp: Option<SppHash>,
    /// Optional precomputed [`FunctionSig`] (when `cfg_edge_hash` is also supplied and non-zero,
    /// it overrides `sig.cfg_edge_digest`).
    #[serde(default)]
    pub sig: Option<FunctionSig>,
}

/// Compute the canonical domain-separated BLAKE3 digest over an ordered sequence of callee symbol
/// names (suitable for [`FunctionFeatures::call_seq_hash`]).
///
/// Each entry is canonicalized (demangled when recognized, otherwise stripped of import/PLT/
/// version wrappers and a single leading `_`) and placeholder names (`sub_*`, `fun_*`, `FUN_*`,
/// `entry_*`, empty) are skipped. Returns `None` when fewer than two non-placeholder callees remain.
#[must_use]
pub fn compute_call_seq_hash<S: AsRef<str>>(callee_names: &[S]) -> Option<[u8; 32]> {
    let canonical: Vec<String> = callee_names
        .iter()
        .filter_map(|s| canonical_callee_name(s.as_ref()))
        .collect();
    if canonical.len() < MIN_CALL_SEQ_LEN {
        return None;
    }
    let mut hasher = blake3::Hasher::new();
    let _d = hasher.update(CALL_SEQ_DOMAIN);
    let _n = hasher.update(&(canonical.len() as u64).to_le_bytes());
    for name in &canonical {
        let len = u32::try_from(name.len()).unwrap_or(u32::MAX);
        let _l = hasher.update(&len.to_le_bytes());
        let _b = hasher.update(name.as_bytes());
    }
    Some(*hasher.finalize().as_bytes())
}

/// Return `true` when `name` is an empty string, an auto-generated placeholder (`sub_*`,
/// `fun_*`, `FUN_*`, `entry_*`), or a raw hexadecimal address literal (`0x...` / `0X...`).
#[must_use]
pub fn is_placeholder_name(name: &str) -> bool {
    name.is_empty()
        || name.starts_with("sub_")
        || name.starts_with("fun_")
        || name.starts_with("FUN_")
        || name.starts_with("entry_")
        || is_hex_address_literal(name)
}

fn is_hex_address_literal(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("0x").or_else(|| name.strip_prefix("0X")) else {
        return false;
    };
    !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_hexdigit())
}

fn canonical_callee_name(name: &str) -> Option<String> {
    if is_placeholder_name(name) {
        return None;
    }
    if let Some(dem) = crate::seeders::demangle_symbol(name) {
        return (!is_placeholder_name(&dem.demangled)).then_some(dem.demangled);
    }
    let norm = crate::type_archive::normalize_symbol_for_lookup(name);
    (!is_placeholder_name(norm)).then(|| norm.to_string())
}

pub(crate) fn merge_lifted_features(
    view: &ProgramView,
    base: &mut BTreeMap<FuncId, FunctionFeatures>,
    lifted_by_entry: &BTreeMap<u64, LiftedFunctionFeatures>,
) {
    if lifted_by_entry.is_empty() {
        return;
    }
    for func in view.functions() {
        let Some(lifted) = lifted_by_entry.get(&func.entry.offset) else {
            continue;
        };
        let dst = base.entry(func.id).or_default();
        if let Some(md) = lifted.md_index.filter(|&v| v != 0) {
            dst.md_index = Some(md);
        }
        if lifted.block_count > 0 {
            dst.block_count = lifted.block_count;
        }
        if lifted.edge_count > 0 {
            dst.edge_count = lifted.edge_count;
        }
        if lifted.loop_count > 0 {
            dst.loop_count = lifted.loop_count;
        }
        for name in &lifted.call_sequence {
            if !is_placeholder_name(name) {
                let _ins = dst.callee_names.insert(name.clone());
            }
        }
        if let Some(hash) = lifted.call_seq_hash {
            dst.call_seq_hash = Some(hash);
        } else if let Some(hash) = compute_call_seq_hash(&lifted.call_sequence) {
            dst.call_seq_hash = Some(hash);
        }
        dst.constants.extend(lifted.constants.iter().copied());
        dst.string_refs.extend(lifted.string_refs.iter().cloned());
        if lifted.bsim.is_some() {
            dst.bsim = lifted.bsim.clone();
        } else if !lifted.mnemonics.is_empty() {
            let mnem_refs: Vec<&str> = lifted.mnemonics.iter().map(String::as_str).collect();
            let call_refs: Vec<&str> = dst.callee_names.iter().map(String::as_str).collect();
            let const_vals: Vec<u64> = dst.constants.iter().copied().collect();
            let str_refs: Vec<&str> = dst.string_refs.iter().map(String::as_str).collect();
            let vec = BsimVector::from_features(&mnem_refs, &call_refs, &const_vals, &str_refs);
            if !vec.is_zero() {
                dst.bsim = Some(vec);
            }
        }
        if lifted.spp.is_some() {
            dst.spp = lifted.spp;
        } else if !lifted.mnemonics.is_empty() {
            let spp = SppHash::from_tokens(&lifted.mnemonics);
            if !spp.is_empty() {
                dst.spp = Some(spp);
            }
        }
        let non_zero_cfg = lifted.cfg_edge_hash.filter(|h| *h != [0u8; 32]);
        if let Some(ref explicit_sig) = lifted.sig {
            let mut sig = explicit_sig.clone();
            if let Some(cfg_hash) = non_zero_cfg {
                sig.cfg_edge_digest = cfg_hash;
            }
            dst.sig = Some(sig);
        } else if non_zero_cfg.is_some() || !lifted.mnemonics.is_empty() {
            let mut sig = build_func_sig_for_merge(view, func, dst, &lifted.mnemonics);
            if let Some(cfg_hash) = non_zero_cfg {
                sig.cfg_edge_digest = cfg_hash;
            }
            dst.sig = Some(sig);
        }
    }
}

fn build_func_sig_for_merge(
    view: &ProgramView,
    func: &Function,
    dst: &FunctionFeatures,
    mnemonics: &[String],
) -> FunctionSig {
    if mnemonics.is_empty()
        && let Some(ref existing) = dst.sig
    {
        return existing.clone();
    }
    let bytes = func
        .size
        .filter(|&sz| sz > 0 && sz <= MAX_AUTO_FUNC_BYTES)
        .and_then(|sz| {
            let Ok(len) = usize::try_from(sz) else {
                return None;
            };
            let Ok(buf) = view.read_bytes(func.entry, len) else {
                return None;
            };
            Some(buf)
        })
        .unwrap_or_default();
    let mnem_refs: Vec<&str> = mnemonics.iter().map(String::as_str).collect();
    let mut sig = FunctionSig::compute(&FunctionSigInput {
        bytes: &bytes,
        mask_rules: &dst.mask_rules,
        mnemonics: &mnem_refs,
        cfg_edge_counts: &[],
        call_target_count: u32::try_from(dst.callees.len()).unwrap_or(u32::MAX),
        string_ref_count: u32::try_from(dst.string_refs.len()).unwrap_or(u32::MAX),
    });
    if let Some(ref existing) = dst.sig
        && existing.cfg_edge_digest != [0u8; 32]
    {
        sig.cfg_edge_digest = existing.cfg_edge_digest;
    }
    sig
}

pub(crate) fn merge_feature_maps(
    base: &mut BTreeMap<FuncId, FunctionFeatures>,
    extra: &BTreeMap<FuncId, FunctionFeatures>,
) {
    for (&id, src) in extra {
        let dst = base.entry(id).or_default();
        if src.sig.is_some() {
            dst.sig = src.sig.clone();
        }
        if src.bsim.is_some() {
            dst.bsim = src.bsim.clone();
        }
        if src.block_count > 0 {
            dst.block_count = src.block_count;
        }
        if src.edge_count > 0 {
            dst.edge_count = src.edge_count;
        }
        if src.loop_count > 0 {
            dst.loop_count = src.loop_count;
        }
        if let Some(md) = src.md_index.filter(|&v| v != 0) {
            dst.md_index = Some(md);
        }
        if src.call_seq_hash.is_some() {
            dst.call_seq_hash = src.call_seq_hash;
        }
        if src.demangled_name.is_some() {
            dst.demangled_name = src.demangled_name.clone();
        }
        if src.spp.is_some() {
            dst.spp = src.spp;
        }
        dst.callee_names.extend(
            src.callee_names
                .iter()
                .filter(|name| !is_placeholder_name(name))
                .cloned(),
        );
        if !src.mask_rules.is_empty() {
            dst.mask_rules.extend(src.mask_rules.iter().cloned());
            dst.mask_rules.sort();
            dst.mask_rules.dedup();
        }
        if !src.callees.is_empty() {
            let mut seen: BTreeSet<FuncId> = BTreeSet::new();
            let mut merged = Vec::with_capacity(src.callees.len() + dst.callees.len());
            for &cid in src.callees.iter().chain(dst.callees.iter()) {
                if seen.insert(cid) {
                    merged.push(cid);
                }
            }
            dst.callees = merged;
        }
        if !src.callers.is_empty() {
            let mut set: BTreeSet<FuncId> = dst.callers.iter().copied().collect();
            set.extend(src.callers.iter().copied());
            dst.callers = set.into_iter().collect();
        }
        dst.string_refs.extend(src.string_refs.iter().cloned());
        dst.constants.extend(src.constants.iter().copied());
    }
}

/// Matched basic-block span used to relocate interior annotations during migration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockSpanMapping {
    /// Starting address of the matched block in the old function.
    pub addr_a: Address,
    /// Starting address of the matched block in the new function.
    pub addr_b: Address,
    /// Byte length of the matched block span.
    pub len: u64,
}

/// Extract exact/masked-byte [`BlockSpanMapping`]s from a [`BlockDiffReport`] for relocating
/// interior annotations across a `ModifiedWithPrior` function.
#[must_use]
pub fn block_span_mappings_from_diff(
    report: &BlockDiffReport,
    blocks_a: &[BasicBlockFeatures],
) -> Vec<BlockSpanMapping> {
    let mut len_by_id: FastMap<u64, u64> = new_fast_map();
    for blk in blocks_a {
        if blk.byte_len > 0 {
            let _prev = len_by_id.insert(blk.id, u64::from(blk.byte_len));
        }
    }
    report
        .matched
        .iter()
        .filter(|m| {
            matches!(
                m.stage,
                BlockMatchStage::ExactBytes | BlockMatchStage::MaskedBytes
            )
        })
        .filter_map(|m| {
            let len = *len_by_id.get(&m.block_a)?;
            Some(BlockSpanMapping {
                addr_a: m.addr_a,
                addr_b: m.addr_b,
                len,
            })
        })
        .collect()
}

/// Populate derived structural fields on caller-supplied [`BasicBlockFeatures`] (for example when
/// converting a lifted P-Code CFG before calling [`crate::diff_basic_blocks`]) so downstream
/// basic-block stages are not starved of CFG topology metadata.
///
/// Specifically:
/// - strips placeholder names (including raw `"0x..."` addresses) from `callees`;
/// - fills `edge_kinds` with deterministic fallthrough/branch/switch defaults when empty;
/// - computes `spp` from `mnemonics` when `None`;
/// - computes iterative Cooper-Harvey-Kennedy `idom` (immediate dominator) when `None`;
/// - detects natural loops via dominator back-edges, updating `is_loop_header` and `loop_depth`;
/// - computes non-zero topological `md_index_top_down` and `md_index_bottom_up` when `None`.
pub fn enrich_basic_block_features(blocks: &mut [BasicBlockFeatures]) {
    if blocks.is_empty() {
        return;
    }
    for blk in blocks.iter_mut() {
        blk.callees.retain(|name| !is_placeholder_name(name));
        if blk.edge_kinds.is_empty() && !blk.succs.is_empty() {
            blk.edge_kinds = default_edge_kinds(blk.succs.len());
        }
        if blk.spp.is_none() && !blk.mnemonics.is_empty() {
            let spp = SppHash::from_tokens(&blk.mnemonics);
            if !spp.is_empty() {
                blk.spp = Some(spp);
            }
        }
    }

    let n = blocks.len();
    let mut id_to_idx: FastMap<u64, usize> = new_fast_map_with_capacity(n);
    for (idx, blk) in blocks.iter().enumerate() {
        let _prev = id_to_idx.entry(blk.id).or_insert(idx);
    }

    let entry_idx = find_entry_index(blocks);
    let rpo = compute_rpo(blocks, &id_to_idx, entry_idx);
    let mut rpo_num: Vec<Option<usize>> = vec![None; n];
    for (pos, &blk_idx) in rpo.iter().enumerate() {
        rpo_num[blk_idx] = Some(pos);
    }

    let idoms = compute_idoms(blocks, &id_to_idx, entry_idx, &rpo, &rpo_num);
    let resolved_idoms: Vec<Option<u64>> = (0..n)
        .map(|idx| {
            if idx == entry_idx {
                None
            } else {
                idoms[idx].map(|dom_idx| blocks[dom_idx].id)
            }
        })
        .collect();
    for (idx, blk) in blocks.iter_mut().enumerate() {
        if blk.idom.is_none() {
            blk.idom = resolved_idoms[idx];
        }
    }

    let (headers, depths) = compute_natural_loops(blocks, &id_to_idx, &idoms);
    let top_dist = bfs_distances_forward(blocks, &id_to_idx);
    let bot_dist = bfs_distances_backward(blocks, &id_to_idx);

    let mut top_md = vec![0u64; n];
    let mut bot_md = vec![0u64; n];
    for (idx, blk) in blocks.iter().enumerate() {
        let mut pred_ranks: Vec<u32> = blk
            .preds
            .iter()
            .filter_map(|pid| id_to_idx.get(pid).and_then(|&pi| top_dist[pi]))
            .collect();
        pred_ranks.sort_unstable();
        top_md[idx] = hash_block_md(
            b"td:",
            top_dist[idx].unwrap_or(u32::MAX),
            blk.preds.len(),
            blk.succs.len(),
            &pred_ranks,
        );

        let mut succ_ranks: Vec<u32> = blk
            .succs
            .iter()
            .filter_map(|sid| id_to_idx.get(sid).and_then(|&si| bot_dist[si]))
            .collect();
        succ_ranks.sort_unstable();
        bot_md[idx] = hash_block_md(
            b"bu:",
            bot_dist[idx].unwrap_or(u32::MAX),
            blk.preds.len(),
            blk.succs.len(),
            &succ_ranks,
        );
    }

    for (idx, blk) in blocks.iter_mut().enumerate() {
        if headers[idx] {
            blk.is_loop_header = true;
        }
        if depths[idx] > blk.loop_depth {
            blk.loop_depth = depths[idx];
        }
        if blk.md_index_top_down.is_none() || blk.md_index_top_down == Some(0) {
            blk.md_index_top_down = Some(top_md[idx]);
        }
        if blk.md_index_bottom_up.is_none() || blk.md_index_bottom_up == Some(0) {
            blk.md_index_bottom_up = Some(bot_md[idx]);
        }
    }
}

/// Compute a deterministic, address-independent topological MD-index over `blocks` by summing
/// per-edge hashes of `(src_top, src_bot, src_in, src_out, dst_top, dst_bot, dst_in, dst_out)`.
///
/// Returns `None` when `blocks` is empty or contains no intra-procedural edges.
#[must_use]
pub fn compute_topological_md_index(blocks: &[BasicBlockFeatures]) -> Option<u64> {
    if blocks.is_empty() {
        return None;
    }
    let mut id_to_idx: FastMap<u64, usize> = new_fast_map_with_capacity(blocks.len());
    for (idx, blk) in blocks.iter().enumerate() {
        let _prev = id_to_idx.entry(blk.id).or_insert(idx);
    }
    let top_dist = bfs_distances_forward(blocks, &id_to_idx);
    let bot_dist = bfs_distances_backward(blocks, &id_to_idx);

    let mut acc = 0u64;
    let mut edge_count = 0usize;
    for (src_idx, src) in blocks.iter().enumerate() {
        for sid in &src.succs {
            let Some(&dst_idx) = id_to_idx.get(sid) else {
                continue;
            };
            let dst = &blocks[dst_idx];
            let mut h = fnv64_mix(FNV64_OFFSET, b"md_edge:");
            h = fnv64_u32(h, top_dist[src_idx].unwrap_or(u32::MAX));
            h = fnv64_u32(h, bot_dist[src_idx].unwrap_or(u32::MAX));
            h = fnv64_u32(h, u32::try_from(src.preds.len()).unwrap_or(u32::MAX));
            h = fnv64_u32(h, u32::try_from(src.succs.len()).unwrap_or(u32::MAX));
            h = fnv64_u32(h, top_dist[dst_idx].unwrap_or(u32::MAX));
            h = fnv64_u32(h, bot_dist[dst_idx].unwrap_or(u32::MAX));
            h = fnv64_u32(h, u32::try_from(dst.preds.len()).unwrap_or(u32::MAX));
            h = fnv64_u32(h, u32::try_from(dst.succs.len()).unwrap_or(u32::MAX));
            acc = acc.wrapping_add(h);
            edge_count += 1;
        }
    }
    if edge_count == 0 {
        None
    } else {
        Some(acc.max(1))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct CanonicalCfgEdge {
    src_rpo: u32,
    dst_rpo: u32,
    kind: u8,
}

/// Compute a deterministic, offset-independent BLAKE3 digest of the intra-procedural CFG edges
/// indexed by reverse-postorder rank and edge kind.
///
/// Returns `None` when `blocks` contains no reachable intra-procedural edges.
#[must_use]
pub fn compute_cfg_edge_hash(blocks: &[BasicBlockFeatures]) -> Option<[u8; 32]> {
    if blocks.is_empty() {
        return None;
    }
    let mut id_to_idx: FastMap<u64, usize> = new_fast_map_with_capacity(blocks.len());
    for (idx, blk) in blocks.iter().enumerate() {
        let _prev = id_to_idx.entry(blk.id).or_insert(idx);
    }
    let entry_idx = find_entry_index(blocks);
    let rpo = compute_rpo(blocks, &id_to_idx, entry_idx);
    let mut rpo_num: Vec<Option<u32>> = vec![None; blocks.len()];
    for (pos, &blk_idx) in rpo.iter().enumerate() {
        rpo_num[blk_idx] = Some(u32::try_from(pos).unwrap_or(u32::MAX));
    }

    let mut edges = Vec::new();
    for (src_idx, src) in blocks.iter().enumerate() {
        let Some(src_rpo) = rpo_num[src_idx] else {
            continue;
        };
        let fallback_kinds = default_edge_kinds(src.succs.len());
        for (pos, sid) in src.succs.iter().enumerate() {
            let Some(&dst_idx) = id_to_idx.get(sid) else {
                continue;
            };
            let Some(dst_rpo) = rpo_num[dst_idx] else {
                continue;
            };
            let kind = src
                .edge_kinds
                .get(pos)
                .copied()
                .filter(|&k| k != 0)
                .unwrap_or(fallback_kinds[pos]);
            edges.push(CanonicalCfgEdge {
                src_rpo,
                dst_rpo,
                kind,
            });
        }
    }
    if edges.is_empty() {
        return None;
    }
    edges.sort_unstable();
    let mut hasher = blake3::Hasher::new();
    let _d = hasher.update(CFG_EDGE_HASH_DOMAIN);
    let _n = hasher.update(&(edges.len() as u64).to_le_bytes());
    for edge in edges {
        let _s = hasher.update(&edge.src_rpo.to_le_bytes());
        let _t = hasher.update(&edge.dst_rpo.to_le_bytes());
        let _k = hasher.update(&[edge.kind]);
    }
    Some(*hasher.finalize().as_bytes())
}

fn default_edge_kinds(succ_count: usize) -> Vec<u8> {
    match succ_count {
        0 => Vec::new(),
        1 => vec![EDGE_KIND_FALLTHROUGH],
        2 => vec![EDGE_KIND_BRANCH_TRUE, EDGE_KIND_BRANCH_FALSE],
        n => vec![EDGE_KIND_SWITCH; n],
    }
}

fn find_entry_index(blocks: &[BasicBlockFeatures]) -> usize {
    blocks
        .iter()
        .enumerate()
        .filter(|(_, b)| b.is_entry)
        .min_by_key(|(_, b)| (b.addr, b.id))
        .map_or(0, |(idx, _)| idx)
}

#[derive(Clone, Copy)]
struct DfsFrame {
    node: usize,
    next_edge: usize,
}

fn compute_rpo(
    blocks: &[BasicBlockFeatures],
    id_to_idx: &FastMap<u64, usize>,
    entry_idx: usize,
) -> Vec<usize> {
    let mut visited = vec![false; blocks.len()];
    let mut postorder = Vec::with_capacity(blocks.len());
    visited[entry_idx] = true;
    let mut stack = vec![DfsFrame {
        node: entry_idx,
        next_edge: 0,
    }];
    while let Some(top) = stack.last_mut() {
        let cur = top.node;
        let succs = &blocks[cur].succs;
        if top.next_edge < succs.len() {
            let sid = succs[top.next_edge];
            top.next_edge += 1;
            if let Some(&nxt) = id_to_idx.get(&sid)
                && !visited[nxt]
            {
                visited[nxt] = true;
                stack.push(DfsFrame {
                    node: nxt,
                    next_edge: 0,
                });
            }
        } else {
            let _popped = stack.pop();
            postorder.push(cur);
        }
    }
    postorder.reverse();
    postorder
}

fn compute_idoms(
    blocks: &[BasicBlockFeatures],
    id_to_idx: &FastMap<u64, usize>,
    entry_idx: usize,
    rpo: &[usize],
    rpo_num: &[Option<usize>],
) -> Vec<Option<usize>> {
    let mut idoms: Vec<Option<usize>> = vec![None; blocks.len()];
    idoms[entry_idx] = Some(entry_idx);
    for _iter in 0..MAX_DOM_ITERS {
        let mut changed = false;
        for &b in rpo {
            if b == entry_idx {
                continue;
            }
            let mut new_idom: Option<usize> = None;
            for pid in &blocks[b].preds {
                let Some(&p) = id_to_idx.get(pid) else {
                    continue;
                };
                if idoms[p].is_none() {
                    continue;
                }
                new_idom = match new_idom {
                    None => Some(p),
                    Some(cur) => Some(intersect_doms(p, cur, &idoms, rpo_num)),
                };
            }
            if new_idom.is_some() && idoms[b] != new_idom {
                idoms[b] = new_idom;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    idoms
}

fn intersect_doms(
    mut a: usize,
    mut b: usize,
    idoms: &[Option<usize>],
    rpo_num: &[Option<usize>],
) -> usize {
    let limit = idoms.len().saturating_add(1);
    for _step in 0..limit {
        if a == b {
            return a;
        }
        let ra = rpo_num[a].unwrap_or(usize::MAX);
        let rb = rpo_num[b].unwrap_or(usize::MAX);
        if ra > rb {
            let Some(next) = idoms[a] else {
                break;
            };
            a = next;
        } else {
            let Some(next) = idoms[b] else {
                break;
            };
            b = next;
        }
    }
    a
}

fn dominates(header: usize, node: usize, idoms: &[Option<usize>]) -> bool {
    let mut cur = Some(node);
    let mut seen: FastSet<usize> = new_fast_set();
    while let Some(v) = cur {
        if v == header {
            return true;
        }
        if !seen.insert(v) {
            break;
        }
        let parent = idoms[v];
        if parent == Some(v) {
            break;
        }
        cur = parent;
    }
    false
}

fn compute_natural_loops(
    blocks: &[BasicBlockFeatures],
    id_to_idx: &FastMap<u64, usize>,
    idoms: &[Option<usize>],
) -> (Vec<bool>, Vec<u16>) {
    let n = blocks.len();
    let mut headers = vec![false; n];
    let mut loop_bodies: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for (u, blk) in blocks.iter().enumerate() {
        if idoms[u].is_none() {
            continue;
        }
        for sid in &blk.succs {
            let Some(&h) = id_to_idx.get(sid) else {
                continue;
            };
            if dominates(h, u, idoms) {
                headers[h] = true;
                let body = loop_bodies.entry(h).or_default();
                let _ins_h = body.insert(h);
                if body.insert(u) {
                    let mut work = vec![u];
                    while let Some(cur) = work.pop() {
                        for pid in &blocks[cur].preds {
                            if let Some(&p) = id_to_idx.get(pid)
                                && idoms[p].is_some()
                                && body.insert(p)
                            {
                                work.push(p);
                            }
                        }
                    }
                }
            }
        }
    }
    let mut depths = vec![0u16; n];
    for body in loop_bodies.values() {
        for &node in body {
            depths[node] = depths[node].saturating_add(1);
        }
    }
    (headers, depths)
}

fn bfs_distances_forward(
    blocks: &[BasicBlockFeatures],
    id_to_idx: &FastMap<u64, usize>,
) -> Vec<Option<u32>> {
    let mut dist: Vec<Option<u32>> = vec![None; blocks.len()];
    let mut queue = VecDeque::new();
    for (idx, blk) in blocks.iter().enumerate() {
        if blk.is_entry || blk.preds.is_empty() {
            dist[idx] = Some(0);
            queue.push_back(idx);
        }
    }
    if queue.is_empty() && !blocks.is_empty() {
        dist[0] = Some(0);
        queue.push_back(0);
    }
    while let Some(cur) = queue.pop_front() {
        let next_d = dist[cur].unwrap_or(0).saturating_add(1);
        for sid in &blocks[cur].succs {
            if let Some(&nxt) = id_to_idx.get(sid)
                && dist[nxt].is_none()
            {
                dist[nxt] = Some(next_d);
                queue.push_back(nxt);
            }
        }
    }
    dist
}

fn bfs_distances_backward(
    blocks: &[BasicBlockFeatures],
    id_to_idx: &FastMap<u64, usize>,
) -> Vec<Option<u32>> {
    let mut dist: Vec<Option<u32>> = vec![None; blocks.len()];
    let mut queue = VecDeque::new();
    for (idx, blk) in blocks.iter().enumerate() {
        if blk.is_exit || blk.succs.is_empty() {
            dist[idx] = Some(0);
            queue.push_back(idx);
        }
    }
    while let Some(cur) = queue.pop_front() {
        let next_d = dist[cur].unwrap_or(0).saturating_add(1);
        for pid in &blocks[cur].preds {
            if let Some(&nxt) = id_to_idx.get(pid)
                && dist[nxt].is_none()
            {
                dist[nxt] = Some(next_d);
                queue.push_back(nxt);
            }
        }
    }
    dist
}

fn hash_block_md(
    domain: &[u8],
    rank: u32,
    in_deg: usize,
    out_deg: usize,
    neighbor_ranks: &[u32],
) -> u64 {
    let mut h = fnv64_mix(FNV64_OFFSET, domain);
    h = fnv64_u32(h, rank);
    h = fnv64_u32(h, u32::try_from(in_deg).unwrap_or(u32::MAX));
    h = fnv64_u32(h, u32::try_from(out_deg).unwrap_or(u32::MAX));
    for &nr in neighbor_ranks {
        h = fnv64_u32(h, nr);
    }
    h.max(1)
}

fn fnv64_u32(hash: u64, val: u32) -> u64 {
    fnv64_mix(hash, &val.to_le_bytes())
}

fn fnv64_mix(mut hash: u64, data: &[u8]) -> u64 {
    for &b in data {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV64_PRIME);
    }
    hash
}
