//! Cross-architecture P-code / mnemonic Small Primes Product (`SPP`) hashing and basic-block-level
//! `BinDiff` matching cascade ([`diff_basic_blocks`]).
//!
//! Uses [`gndli_core::FastMap`] / [`gndli_core::FastSet`] on internal hot-path membership tables
//! while sorting all outputs and tie-breakers deterministically. `#![forbid(unsafe_code)]` and
//! `wasm32-unknown-unknown`-clean.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{
    Address, Confidence, FastMap, FastSet, new_fast_map_with_capacity, new_fast_set_with_capacity,
};
use serde::{Deserialize, Serialize};

/// First 128 odd primes (all coprime to `2^64` so wrapping multiplication forms a group unit and
/// never collapses to zero).
const ODD_PRIMES: [u64; 128] = [
    3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
    101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193,
    197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307,
    311, 313, 317, 331, 337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397, 401, 409, 419, 421,
    431, 433, 439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 503, 509, 521, 523, 541, 547,
    557, 563, 569, 571, 577, 587, 593, 599, 601, 607, 613, 617, 619, 631, 641, 643, 647, 653, 659,
    661, 673, 677, 683, 691, 701, 709, 719, 727,
];

const MAX_BB_PROPAGATION_ROUNDS: usize = 16;
const MIN_BB_STR_CONST_BPS: u16 = 6_000;
const MIN_BB_GREEDY_BPS: u16 = 5_000;
const MAX_BB_EXACT_PAIRS: usize = 100_000;
const MAX_BB_PAIRS_TOTAL: usize = 250_000;
const MAX_BB_CANDIDATES: usize = 50_000;
const MAX_BB_WINDOW_PER_BLOCK: usize = 64;
const MAX_BB_JACCARD_DOC_FREQ: usize = 128;

/// Order-independent (commutative) Small Primes Product (`SPP`) multiset fingerprint over
/// normalized P-code opcodes or instruction mnemonics.
///
/// Multiplication wraps modulo `2^64` using odd primes from `ODD_PRIMES`, so reordering
/// independent instructions (e.g., compiler instruction scheduling) preserves the fingerprint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SppHash {
    /// Wrapping 64-bit product of per-token odd primes (`1` for empty multiset).
    pub product: u64,
    /// Number of folded tokens (`0` for empty multiset).
    pub count: u32,
}

impl Default for SppHash {
    fn default() -> Self {
        Self::empty()
    }
}

impl SppHash {
    /// Return the identity [`SppHash`] representing an empty token multiset.
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            product: 1,
            count: 0,
        }
    }

    /// Return `true` when zero tokens have been folded.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.count == 0
    }

    /// Fold a single normalized ASCII-lowercase opcode or mnemonic token into `self`.
    #[inline]
    pub fn push(&mut self, token: &str) {
        if token.is_empty() {
            return;
        }
        let prime = token_to_prime(token);
        self.product = self.product.wrapping_mul(prime);
        self.count = self.count.saturating_add(1);
    }

    /// Compute an [`SppHash`] from a slice of opcode/mnemonic tokens.
    #[must_use]
    pub fn from_tokens<S: AsRef<str>>(tokens: &[S]) -> Self {
        let mut acc = Self::empty();
        for tok in tokens {
            acc.push(tok.as_ref());
        }
        acc
    }

    /// Combine two [`SppHash`] fingerprints (union of their token multisets).
    #[inline]
    #[must_use]
    pub const fn combine(self, other: Self) -> Self {
        Self {
            product: self.product.wrapping_mul(other.product),
            count: self.count.saturating_add(other.count),
        }
    }
}

/// Convenience helper computing the 64-bit wrapping Small Primes Product for `tokens`.
#[must_use]
pub fn spp_hash<S: AsRef<str>>(tokens: &[S]) -> u64 {
    SppHash::from_tokens(tokens).product
}

fn token_to_prime(token: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in b"gndli::spp::v1:" {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    for &b in token.as_bytes() {
        h ^= u64::from(b.to_ascii_lowercase());
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    ODD_PRIMES[(h as usize) % ODD_PRIMES.len()]
}

// ---------------------------------------------------------------------------
// Basic-block-level matching cascade
// ---------------------------------------------------------------------------

/// Per-basic-block feature bundle supplied to [`diff_basic_blocks`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BasicBlockFeatures {
    /// Block identifier (unique within its function).
    pub id: u64,
    /// Starting address of the basic block.
    pub addr: Address,
    /// Byte length of the block (`0` if unknown).
    pub byte_len: u32,
    /// Optional exact/masked BLAKE3 digest of the block's instruction bytes.
    pub bytes_hash: Option<[u8; 32]>,
    /// Ordered P-code opcodes or instruction mnemonics in this block.
    pub mnemonics: Vec<String>,
    /// Optional precomputed [`SppHash`] (derived automatically from `mnemonics` when `None`).
    pub spp: Option<SppHash>,
    /// Predecessor block identifiers within the same function.
    pub preds: Vec<u64>,
    /// Successor block identifiers within the same function.
    pub succs: Vec<u64>,
    /// Distinct string literals referenced inside the block.
    pub string_refs: BTreeSet<String>,
    /// Distinct scalar constants referenced inside the block.
    pub constants: BTreeSet<u64>,
    /// Distinct callee names invoked inside the block.
    pub callees: BTreeSet<String>,
    /// `true` when this is the function entry block.
    pub is_entry: bool,
    /// `true` when this block ends in a return/exit terminator.
    pub is_exit: bool,
    /// Optional displacement/relocation-masked BLAKE3 digest of the block's instruction bytes.
    #[serde(default)]
    pub masked_bytes_hash: Option<[u8; 32]>,
    /// Optional top-down topological MD-index for this block (`0` treated as absent).
    #[serde(default)]
    pub md_index_top_down: Option<u64>,
    /// Optional bottom-up topological MD-index for this block (`0` treated as absent).
    #[serde(default)]
    pub md_index_bottom_up: Option<u64>,
    /// Optional immediate dominator block identifier within the same function.
    #[serde(default)]
    pub idom: Option<u64>,
    /// Natural loop nesting depth (`0` for non-loop blocks or unknown).
    #[serde(default)]
    pub loop_depth: u16,
    /// `true` when this block is the header of a natural loop.
    #[serde(default)]
    pub is_loop_header: bool,
    /// Optional outgoing edge-kind tags aligned with `succs` (non-zero: e.g., `1=fallthrough`,
    /// `2=branch_true`, `3=branch_false`, `4=switch`).
    #[serde(default)]
    pub edge_kinds: Vec<u8>,
}

impl BasicBlockFeatures {
    /// Return the explicit [`Self::spp`] or compute it from [`Self::mnemonics`].
    #[must_use]
    pub fn effective_spp(&self) -> SppHash {
        self.spp
            .unwrap_or_else(|| SppHash::from_tokens(&self.mnemonics))
    }
}

/// Matching stage inside the 18-stage [`diff_basic_blocks`] cascade that paired two basic blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockMatchStage {
    /// Unique exact `(byte_len, bytes_hash)` match.
    ExactBytes,
    /// Unique displacement-masked `(byte_len, masked_bytes_hash)` match.
    MaskedBytes,
    /// Unique ordered lowercase mnemonic sequence BLAKE3 digest (`len >= 2`).
    MnemonicSequence,
    /// Unique commutative [`SppHash`] `(count, product)` match (`count >= 2`).
    SppUnique,
    /// Unique function entry or unique exit block pairing.
    EntryExit,
    /// Unique self-loop block (`succs.contains(&id)`) with matching degree and token count.
    SelfLoop,
    /// Unique sorted callee-name set match (`len >= 2`).
    CallTargetUnique,
    /// Unique sorted string-reference set match (`len >= 2`).
    StringUnique,
    /// Unique sorted scalar-constant set match (`len >= 2`).
    ConstantUnique,
    /// Shared string-reference and/or scalar-constant Jaccard similarity.
    StringConstant,
    /// Unique top-down topological MD-index and CFG degree match.
    MdIndexTopDown,
    /// Unique bottom-up topological MD-index and CFG degree match.
    MdIndexBottomUp,
    /// Unique natural loop header at matching `(loop_depth, in_degree, out_degree)`.
    LoopHeader,
    /// Unique unmatched block under an already-matched immediate dominator.
    DominatorTree,
    /// Unique incoming typed branch-edge signature from already-matched predecessors.
    BranchEdgeKind,
    /// Fixed-point unique predecessor/successor propagation from already matched blocks.
    CfgPropagation,
    /// Unique `(byte_len, mnemonics, preds, succs)` shape adjacent to an already-matched block.
    LengthAndDegree,
    /// Greedy bipartite fallback combining CFG degree, byte/mnemonic length, callees, and `SPP`.
    GreedySimilarity,
}

impl BlockMatchStage {
    /// Total number of stages in the basic-block [`diff_basic_blocks`] cascade.
    pub const COUNT: usize = 18;

    /// Ordered array containing all 18 [`BlockMatchStage`] variants in execution order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::ExactBytes,
        Self::MaskedBytes,
        Self::MnemonicSequence,
        Self::SppUnique,
        Self::EntryExit,
        Self::SelfLoop,
        Self::CallTargetUnique,
        Self::StringUnique,
        Self::ConstantUnique,
        Self::StringConstant,
        Self::MdIndexTopDown,
        Self::MdIndexBottomUp,
        Self::LoopHeader,
        Self::DominatorTree,
        Self::BranchEdgeKind,
        Self::CfgPropagation,
        Self::LengthAndDegree,
        Self::GreedySimilarity,
    ];
}

/// Single matched pair of basic blocks produced by [`diff_basic_blocks`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BlockMatch {
    /// Block identifier in function `A`.
    pub block_a: u64,
    /// Starting address in function `A`.
    pub addr_a: Address,
    /// Block identifier in function `B`.
    pub block_b: u64,
    /// Starting address in function `B`.
    pub addr_b: Address,
    /// Stage that paired the blocks.
    pub stage: BlockMatchStage,
    /// Match confidence in basis points (`0..=10_000`).
    pub confidence: Confidence,
}

/// Result returned by [`diff_basic_blocks`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlockDiffReport {
    /// Deterministically sorted list of matched basic-block pairs.
    pub matched: Vec<BlockMatch>,
    /// Unmatched block IDs in function `A`, sorted ascending.
    pub unmatched_a: Vec<u64>,
    /// Unmatched block IDs in function `B`, sorted ascending.
    pub unmatched_b: Vec<u64>,
    /// Confidence-weighted similarity in basis points (`0..=10_000`).
    pub similarity_bps: u16,
    /// Count of matches per [`BlockMatchStage`].
    pub stage_counts: BTreeMap<BlockMatchStage, usize>,
    /// Ordered list of basic-block stages whose candidate pairing was capped to bound runtime.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub truncated_stages: Vec<BlockMatchStage>,
}

pub(crate) struct BlockState<'a> {
    pub(crate) map_a: FastMap<u64, &'a BasicBlockFeatures>,
    pub(crate) map_b: FastMap<u64, &'a BasicBlockFeatures>,
    pub(crate) spp_a: FastMap<u64, SppHash>,
    pub(crate) spp_b: FastMap<u64, SppHash>,
    pub(crate) a_to_b: FastMap<u64, u64>,
    pub(crate) used_b: FastSet<u64>,
    pub(crate) matched: Vec<BlockMatch>,
    pub(crate) truncated_stages: BTreeSet<BlockMatchStage>,
}

impl<'a> BlockState<'a> {
    fn new(a: &'a [BasicBlockFeatures], b: &'a [BasicBlockFeatures]) -> Self {
        let mut map_a = new_fast_map_with_capacity(a.len());
        let mut spp_a = new_fast_map_with_capacity(a.len());
        for blk in a {
            let _p = map_a.insert(blk.id, blk);
            let _s = spp_a.insert(blk.id, blk.effective_spp());
        }
        let mut map_b = new_fast_map_with_capacity(b.len());
        let mut spp_b = new_fast_map_with_capacity(b.len());
        for blk in b {
            let _p = map_b.insert(blk.id, blk);
            let _s = spp_b.insert(blk.id, blk.effective_spp());
        }
        Self {
            map_a,
            map_b,
            spp_a,
            spp_b,
            a_to_b: new_fast_map_with_capacity(a.len().min(b.len())),
            used_b: new_fast_set_with_capacity(a.len().min(b.len())),
            matched: Vec::new(),
            truncated_stages: BTreeSet::new(),
        }
    }

    fn mark_truncated(&mut self, stage: BlockMatchStage) {
        let _ins = self.truncated_stages.insert(stage);
    }

    fn is_free_a(&self, id: u64) -> bool {
        !self.a_to_b.contains_key(&id)
    }

    fn is_free_b(&self, id: u64) -> bool {
        !self.used_b.contains(&id)
    }

    fn pair(&mut self, id_a: u64, id_b: u64, stage: BlockMatchStage, bps: u16) -> bool {
        if !self.is_free_a(id_a) || !self.is_free_b(id_b) {
            return false;
        }
        let (Some(&ba), Some(&bb)) = (self.map_a.get(&id_a), self.map_b.get(&id_b)) else {
            return false;
        };
        let _p = self.a_to_b.insert(id_a, id_b);
        let _u = self.used_b.insert(id_b);
        self.matched.push(BlockMatch {
            block_a: id_a,
            addr_a: ba.addr,
            block_b: id_b,
            addr_b: bb.addr,
            stage,
            confidence: Confidence::new_clamped(bps),
        });
        true
    }
}

/// Run the deterministic 18-stage basic-block matching cascade across two functions' CFGs
/// (see [`BlockMatchStage::ALL`] for the ordered stages).
#[must_use]
pub fn diff_basic_blocks(
    blocks_a: &[BasicBlockFeatures],
    blocks_b: &[BasicBlockFeatures],
) -> BlockDiffReport {
    let mut st = BlockState::new(blocks_a, blocks_b);
    let mut ids_a: Vec<u64> = st.map_a.keys().copied().collect();
    let mut ids_b: Vec<u64> = st.map_b.keys().copied().collect();
    ids_a.sort_unstable();
    ids_b.sort_unstable();

    // Stage 1: unique exact bytes.
    match_unique_key(
        &mut st,
        &ids_a,
        &ids_b,
        BlockMatchStage::ExactBytes,
        10_000,
        |s, id, is_a| {
            let blk = if is_a { s.map_a[&id] } else { s.map_b[&id] };
            (blk.byte_len > 0)
                .then_some(blk.bytes_hash.map(|h| (blk.byte_len, h)))
                .flatten()
        },
    );

    // Stages 2–3: masked bytes and ordered mnemonic sequence.
    crate::bsim_bb_stages::stage_masked_bytes(&mut st, &ids_a, &ids_b);
    crate::bsim_bb_stages::stage_mnemonic_sequence(&mut st, &ids_a, &ids_b);

    // Stage 4: unique SPP multiset hash (requires at least 2 tokens to avoid trivial 1-op collisions).
    match_unique_key(
        &mut st,
        &ids_a,
        &ids_b,
        BlockMatchStage::SppUnique,
        9_500,
        |s, id, is_a| {
            let spp = if is_a { s.spp_a[&id] } else { s.spp_b[&id] };
            (spp.count >= 2).then_some((spp.count, spp.product))
        },
    );

    // Stage 3: unique entry and unique exit blocks.
    let entries_a: Vec<u64> = ids_a
        .iter()
        .copied()
        .filter(|&id| st.is_free_a(id) && st.map_a[&id].is_entry)
        .collect();
    let entries_b: Vec<u64> = ids_b
        .iter()
        .copied()
        .filter(|&id| st.is_free_b(id) && st.map_b[&id].is_entry)
        .collect();
    if entries_a.len() == 1 && entries_b.len() == 1 {
        let _ok = st.pair(
            entries_a[0],
            entries_b[0],
            BlockMatchStage::EntryExit,
            9_000,
        );
    }
    let exits_a: Vec<u64> = ids_a
        .iter()
        .copied()
        .filter(|&id| st.is_free_a(id) && st.map_a[&id].is_exit)
        .collect();
    let exits_b: Vec<u64> = ids_b
        .iter()
        .copied()
        .filter(|&id| st.is_free_b(id) && st.map_b[&id].is_exit)
        .collect();
    if exits_a.len() == 1 && exits_b.len() == 1 {
        let _ok = st.pair(exits_a[0], exits_b[0], BlockMatchStage::EntryExit, 8_500);
    }

    // Stages 6–9: self-loop, unique multi-callee, multi-string, and multi-constant sets.
    crate::bsim_bb_stages::stage_self_loop(&mut st, &ids_a, &ids_b);
    crate::bsim_bb_stages::stage_call_target_unique(&mut st, &ids_a, &ids_b);
    crate::bsim_bb_stages::stage_string_unique(&mut st, &ids_a, &ids_b);
    crate::bsim_bb_stages::stage_constant_unique(&mut st, &ids_a, &ids_b);

    // Stage 10: string-reference & constant Jaccard similarity.
    stage_bb_string_const(&mut st, &ids_a, &ids_b);

    // Stages 11–15: MD-index top-down/bottom-up, loop header, dominator tree, branch edge kind.
    crate::bsim_bb_stages::stage_md_index(&mut st, &ids_a, &ids_b, true);
    crate::bsim_bb_stages::stage_md_index(&mut st, &ids_a, &ids_b, false);
    crate::bsim_bb_stages::stage_loop_header(&mut st, &ids_a, &ids_b);
    crate::bsim_bb_stages::stage_dominator_tree(&mut st, &ids_a, &ids_b);
    crate::bsim_bb_stages::stage_branch_edge_kind(&mut st, &ids_a, &ids_b);

    // Stage 16: fixed-point CFG predecessor/successor propagation.
    stage_bb_cfg_prop(&mut st);

    // Stage 17: unique length & degree adjacent to a matched neighbor.
    crate::bsim_bb_stages::stage_length_and_degree(&mut st, &ids_a, &ids_b);

    // Stage 18: greedy bipartite fallback.
    stage_bb_greedy(&mut st, &ids_a, &ids_b);

    st.matched.sort_by(|x, y| {
        x.stage
            .cmp(&y.stage)
            .then_with(|| y.confidence.cmp(&x.confidence))
            .then_with(|| x.addr_a.cmp(&y.addr_a))
            .then_with(|| x.block_a.cmp(&y.block_a))
            .then_with(|| x.block_b.cmp(&y.block_b))
    });

    let mut stage_counts: BTreeMap<BlockMatchStage, usize> = BTreeMap::new();
    for m in &st.matched {
        *stage_counts.entry(m.stage).or_insert(0) += 1;
    }
    let unmatched_a: Vec<u64> = ids_a.into_iter().filter(|&id| st.is_free_a(id)).collect();
    let unmatched_b: Vec<u64> = ids_b.into_iter().filter(|&id| st.is_free_b(id)).collect();
    let denom = st.map_a.len().max(st.map_b.len());
    let similarity_bps = if denom == 0 {
        Confidence::MAX_BPS
    } else {
        let weighted: u64 = st
            .matched
            .iter()
            .map(|m| u64::from(m.confidence.bps()))
            .sum();
        u16::try_from((weighted / denom as u64).min(u64::from(Confidence::MAX_BPS)))
            .unwrap_or(Confidence::MAX_BPS)
    };

    BlockDiffReport {
        matched: st.matched,
        unmatched_a,
        unmatched_b,
        similarity_bps,
        stage_counts,
        truncated_stages: st.truncated_stages.into_iter().collect(),
    }
}

pub(crate) fn match_unique_key<K: Ord>(
    st: &mut BlockState<'_>,
    ids_a: &[u64],
    ids_b: &[u64],
    stage: BlockMatchStage,
    bps: u16,
    key_fn: impl Fn(&BlockState<'_>, u64, bool) -> Option<K>,
) {
    let mut ba: BTreeMap<K, Vec<u64>> = BTreeMap::new();
    let mut bb: BTreeMap<K, Vec<u64>> = BTreeMap::new();
    for &id in ids_a {
        if st.is_free_a(id)
            && let Some(k) = key_fn(st, id, true)
        {
            ba.entry(k).or_default().push(id);
        }
    }
    for &id in ids_b {
        if st.is_free_b(id)
            && let Some(k) = key_fn(st, id, false)
        {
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

fn set_jaccard_bps<T: Ord>(a: &BTreeSet<T>, b: &BTreeSet<T>) -> u64 {
    if a.is_empty() && b.is_empty() {
        return 0;
    }
    let inter = a.intersection(b).count() as u64;
    let union = (a.len() + b.len()) as u64 - inter;
    inter
        .saturating_mul(10_000)
        .checked_div(union)
        .map_or(0, |v| v.min(10_000))
}

#[derive(Clone, Copy)]
struct BbScoredPair {
    score: u16,
    block_a: u64,
    block_b: u64,
}

fn apply_bb_scored_pairs(
    st: &mut BlockState<'_>,
    mut cands: Vec<BbScoredPair>,
    stage: BlockMatchStage,
    max_conf: u16,
) {
    cands.sort_by(|x, y| {
        y.score
            .cmp(&x.score)
            .then_with(|| x.block_a.cmp(&y.block_a))
            .then_with(|| x.block_b.cmp(&y.block_b))
    });
    for cand in cands {
        if st.is_free_a(cand.block_a) && st.is_free_b(cand.block_b) {
            let _ok = st.pair(cand.block_a, cand.block_b, stage, cand.score.min(max_conf));
        }
    }
}

fn stage_bb_string_const(st: &mut BlockState<'_>, ids_a: &[u64], ids_b: &[u64]) {
    let rem_a: Vec<u64> = ids_a
        .iter()
        .copied()
        .filter(|&id| {
            st.is_free_a(id)
                && (!st.map_a[&id].string_refs.is_empty() || !st.map_a[&id].constants.is_empty())
        })
        .collect();
    let rem_b: Vec<u64> = ids_b
        .iter()
        .copied()
        .filter(|&id| {
            st.is_free_b(id)
                && (!st.map_b[&id].string_refs.is_empty() || !st.map_b[&id].constants.is_empty())
        })
        .collect();
    if rem_a.is_empty() || rem_b.is_empty() {
        return;
    }

    let exact_mode = rem_a.len().saturating_mul(rem_b.len()) <= MAX_BB_EXACT_PAIRS;
    let mut inv_str: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    let mut inv_const: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for (idx_b, &ib) in rem_b.iter().enumerate() {
        let bb = st.map_b[&ib];
        for s in &bb.string_refs {
            inv_str.entry(s.as_str()).or_default().push(idx_b);
        }
        for &c in &bb.constants {
            inv_const.entry(c).or_default().push(idx_b);
        }
    }

    let mut truncated = false;
    let mut pairs_checked = 0usize;
    let mut cands: Vec<BbScoredPair> = Vec::new();
    let mut touched_b: BTreeSet<usize> = BTreeSet::new();

    'outer: for &ia in &rem_a {
        let ba = st.map_a[&ia];
        touched_b.clear();
        for s in &ba.string_refs {
            let Some(postings) = inv_str.get(s.as_str()) else {
                continue;
            };
            if !exact_mode && postings.len() > MAX_BB_JACCARD_DOC_FREQ {
                truncated = true;
                continue;
            }
            for &idx_b in postings {
                let _ins = touched_b.insert(idx_b);
            }
        }
        for &c in &ba.constants {
            let Some(postings) = inv_const.get(&c) else {
                continue;
            };
            if !exact_mode && postings.len() > MAX_BB_JACCARD_DOC_FREQ {
                truncated = true;
                continue;
            }
            for &idx_b in postings {
                let _ins = touched_b.insert(idx_b);
            }
        }
        for &idx_b in &touched_b {
            if !exact_mode && pairs_checked >= MAX_BB_PAIRS_TOTAL {
                truncated = true;
                break 'outer;
            }
            pairs_checked += 1;
            let ib = rem_b[idx_b];
            let bb = st.map_b[&ib];
            let mut sum = 0u64;
            let mut w = 0u64;
            if !ba.string_refs.is_empty() || !bb.string_refs.is_empty() {
                sum += set_jaccard_bps(&ba.string_refs, &bb.string_refs) * 60;
                w += 60;
            }
            if !ba.constants.is_empty() || !bb.constants.is_empty() {
                sum += set_jaccard_bps(&ba.constants, &bb.constants) * 40;
                w += 40;
            }
            if let Some(avg) = sum.checked_div(w) {
                let score = avg.min(10_000) as u16;
                if score >= MIN_BB_STR_CONST_BPS {
                    if !exact_mode && cands.len() >= MAX_BB_CANDIDATES {
                        truncated = true;
                        break 'outer;
                    }
                    cands.push(BbScoredPair {
                        score,
                        block_a: ia,
                        block_b: ib,
                    });
                }
            }
        }
    }
    if truncated {
        st.mark_truncated(BlockMatchStage::StringConstant);
    }
    apply_bb_scored_pairs(st, cands, BlockMatchStage::StringConstant, 8_600);
}

fn stage_bb_cfg_prop(st: &mut BlockState<'_>) {
    for round in 0..MAX_BB_PROPAGATION_ROUNDS {
        let mut anchors: Vec<(u64, u64)> = st.a_to_b.iter().map(|(&a, &b)| (a, b)).collect();
        anchors.sort_unstable();
        let bps = 8_800u16.saturating_sub((round as u16) * 100).max(7_800);
        let mut added = 0usize;
        for (aa, ab) in anchors {
            for forward in [true, false] {
                let na = unique_free_neighbor(st, aa, true, forward);
                let nb = unique_free_neighbor(st, ab, false, forward);
                if let (Some(ua), Some(ub)) = (na, nb)
                    && st.pair(ua, ub, BlockMatchStage::CfgPropagation, bps)
                {
                    added += 1;
                }
            }
        }
        if added == 0 {
            break;
        }
    }
}

fn unique_free_neighbor(st: &BlockState<'_>, id: u64, is_a: bool, forward: bool) -> Option<u64> {
    let blk = if is_a {
        st.map_a.get(&id)?
    } else {
        st.map_b.get(&id)?
    };
    let list = if forward { &blk.succs } else { &blk.preds };
    let mut only: Option<u64> = None;
    for &n in list {
        let free = if is_a {
            st.map_a.contains_key(&n) && st.is_free_a(n)
        } else {
            st.map_b.contains_key(&n) && st.is_free_b(n)
        };
        if !free {
            continue;
        }
        match only {
            None => only = Some(n),
            Some(prev) if prev == n => {}
            Some(_) => return None,
        }
    }
    only
}

fn ratio_bps(a: u64, b: u64) -> u64 {
    if a == 0 && b == 0 {
        return 10_000;
    }
    a.min(b).saturating_mul(10_000) / a.max(b)
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct SizedBlock {
    byte_len: u32,
    mnem_len: usize,
    degree: usize,
    id: u64,
}

fn stage_bb_greedy(st: &mut BlockState<'_>, ids_a: &[u64], ids_b: &[u64]) {
    let mut rem_a: Vec<SizedBlock> = ids_a
        .iter()
        .copied()
        .filter(|&id| st.is_free_a(id))
        .map(|id| {
            let blk = st.map_a[&id];
            SizedBlock {
                byte_len: blk.byte_len,
                mnem_len: blk.mnemonics.len(),
                degree: blk.preds.len().saturating_add(blk.succs.len()),
                id,
            }
        })
        .collect();
    let mut rem_b: Vec<SizedBlock> = ids_b
        .iter()
        .copied()
        .filter(|&id| st.is_free_b(id))
        .map(|id| {
            let blk = st.map_b[&id];
            SizedBlock {
                byte_len: blk.byte_len,
                mnem_len: blk.mnemonics.len(),
                degree: blk.preds.len().saturating_add(blk.succs.len()),
                id,
            }
        })
        .collect();
    if rem_a.is_empty() || rem_b.is_empty() {
        return;
    }
    rem_a.sort_unstable();
    rem_b.sort_unstable();

    let exact_mode = rem_a.len().saturating_mul(rem_b.len()) <= MAX_BB_EXACT_PAIRS;
    let mut truncated = false;
    let mut pairs_checked = 0usize;
    let mut cands: Vec<BbScoredPair> = Vec::new();

    'outer: for item_a in &rem_a {
        let ia = item_a.id;
        let ba = st.map_a[&ia];
        let sa = st.spp_a[&ia];
        let (win_lo, win_hi) = if exact_mode || rem_b.len() <= MAX_BB_WINDOW_PER_BLOCK {
            (0usize, rem_b.len())
        } else {
            truncated = true;
            let mid = rem_b.partition_point(|x| {
                (x.byte_len, x.mnem_len, x.degree)
                    < (item_a.byte_len, item_a.mnem_len, item_a.degree)
            });
            let half = MAX_BB_WINDOW_PER_BLOCK / 2;
            let start = mid
                .saturating_sub(half)
                .min(rem_b.len() - MAX_BB_WINDOW_PER_BLOCK);
            (start, start + MAX_BB_WINDOW_PER_BLOCK)
        };
        for item_b in &rem_b[win_lo..win_hi] {
            if !exact_mode && pairs_checked >= MAX_BB_PAIRS_TOTAL {
                truncated = true;
                break 'outer;
            }
            pairs_checked += 1;
            let ib = item_b.id;
            let bb = st.map_b[&ib];
            let sb = st.spp_b[&ib];
            let mut sum = 0u64;
            let mut w = 0u64;
            if !sa.is_empty() && !sb.is_empty() {
                sum += if sa == sb {
                    10_000
                } else {
                    ratio_bps(u64::from(sa.count), u64::from(sb.count)) / 2
                } * 30;
                w += 30;
            }
            if ba.byte_len > 0 || bb.byte_len > 0 {
                sum += ratio_bps(u64::from(ba.byte_len), u64::from(bb.byte_len)) * 20;
                w += 20;
            }
            if !ba.preds.is_empty() || !bb.preds.is_empty() {
                sum += ratio_bps(ba.preds.len() as u64, bb.preds.len() as u64) * 15;
                w += 15;
            }
            if !ba.succs.is_empty() || !bb.succs.is_empty() {
                sum += ratio_bps(ba.succs.len() as u64, bb.succs.len() as u64) * 15;
                w += 15;
            }
            if !ba.callees.is_empty() || !bb.callees.is_empty() {
                sum += set_jaccard_bps(&ba.callees, &bb.callees) * 20;
                w += 20;
            }
            if let Some(avg) = sum.checked_div(w) {
                let score = avg.min(10_000) as u16;
                if score >= MIN_BB_GREEDY_BPS {
                    if !exact_mode && cands.len() >= MAX_BB_CANDIDATES {
                        truncated = true;
                        break 'outer;
                    }
                    cands.push(BbScoredPair {
                        score,
                        block_a: ia,
                        block_b: ib,
                    });
                }
            }
        }
    }
    if truncated {
        st.mark_truncated(BlockMatchStage::GreedySimilarity);
    }
    apply_bb_scored_pairs(st, cands, BlockMatchStage::GreedySimilarity, 7_500);
}
