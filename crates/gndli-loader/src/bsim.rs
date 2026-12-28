//! Multi-stage `BinDiff` / `BSim` matching cascade (re-exporting [`BsimVector`] and
//! [`StructDriftAnalyzer`]).
//!
//! Strictly deterministic, `#![forbid(unsafe_code)]`, and `wasm32-unknown-unknown`-clean.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{
    Address, Confidence, FastMap, FuncId, Function, ProgramView, new_fast_map_with_capacity,
};
use serde::{Deserialize, Serialize};

pub use crate::bsim_auto::{
    BsimDiffOptions, BsimDiffReport, DiffMode, DiffOutcome, StructDriftEntry, analyze_struct_drift,
    diff_programs_bsim, diff_programs_bsim_with_features, diff_programs_with_mode,
    diff_programs_with_mode_and_options, extract_program_features,
};
pub use crate::bsim_drift::{
    BSIM_DIMS, BsimVector, StructDrift, StructDriftAnalyzer, types_optionally_equal,
    types_structurally_equal,
};
pub use crate::bsim_lifted::{
    LiftedFunctionFeatures, compute_call_seq_hash, compute_cfg_edge_hash,
    compute_topological_md_index, enrich_basic_block_features, is_placeholder_name,
};
pub use crate::bsim_spp::{
    BasicBlockFeatures, BlockDiffReport, BlockMatch, BlockMatchStage, SppHash, diff_basic_blocks,
    spp_hash,
};
use crate::fid::{FidIndex, FunctionSig, MaskRule};

const MAX_CG_PROPAGATION_ROUNDS: usize = 16;
const MIN_COMPOSITE_BPS: u16 = 5_000;
const MIN_STRING_JACCARD_BPS: u16 = 6_000;
const MIN_CONST_JACCARD_BPS: u16 = 7_000;
const MIN_CALLEE_JACCARD_BPS: u16 = 7_000;
const MIN_GREEDY_BPS: u16 = 7_500;
const MIN_SPP_TOKENS: u32 = 4;
const MAX_STAGE_EXACT_PAIRS: usize = 250_000;
const MAX_STAGE_PAIRS_TOTAL: usize = 500_000;
const MAX_STAGE_CANDIDATES: usize = 100_000;
const MAX_STAGE_WINDOW_PER_FUNC: usize = 64;
const MAX_JACCARD_DOC_FREQ: usize = 128;
const MIN_GREEDY_FUNC_BYTES: u64 = 16;
const MIN_GREEDY_SIZE_RATIO_NUM: u64 = 4;
const MIN_GREEDY_SIZE_RATIO_DEN: u64 = 5;
const BPS_SCALE: u64 = 10_000;

/// Optional rich per-function feature bundle supplied to [`bindiff_cascade`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionFeatures {
    /// Raw or masked [`FunctionSig`] (if already computed; raw bytes are hashed automatically).
    pub sig: Option<FunctionSig>,
    /// Optional mask rules applied to function bytes to produce a displacement-masked hash.
    pub mask_rules: Vec<MaskRule>,
    /// Optional precomputed cross-arch [`BsimVector`].
    pub bsim: Option<BsimVector>,
    /// Outgoing callee function identifiers (within the same program).
    pub callees: Vec<FuncId>,
    /// Incoming caller function identifiers (within the same program).
    pub callers: Vec<FuncId>,
    /// Distinct string literals referenced by the function.
    pub string_refs: BTreeSet<String>,
    /// Distinct scalar constants referenced by the function.
    pub constants: BTreeSet<u64>,
    /// Basic-block count (`0` if unknown).
    pub block_count: u32,
    /// Optional pre-demangled display name (populated automatically if `None`).
    pub demangled_name: Option<String>,
    /// Optional commutative cross-arch Small Primes Product (`SPP`) opcode multiset hash.
    #[serde(default)]
    pub spp: Option<SppHash>,
    /// Distinct non-placeholder callee symbol names invoked by this function.
    #[serde(default)]
    pub callee_names: BTreeSet<String>,
    /// Intra-procedural CFG edge count (`0` if unknown).
    #[serde(default)]
    pub edge_count: u32,
    /// Detected natural loop count (`0` if unknown).
    #[serde(default)]
    pub loop_count: u32,
    /// Optional topological MD-index fingerprint of the function's CFG (`0` treated as absent).
    #[serde(default)]
    pub md_index: Option<u64>,
    /// Optional BLAKE3 digest over the function's ordered callee sequence.
    #[serde(default)]
    pub call_seq_hash: Option<[u8; 32]>,
}

/// Matching stage inside the 17-stage [`bindiff_cascade`] that paired two functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CascadeStage {
    /// Exact unmasked function byte digest and length.
    ExactHash,
    /// Masked (relocation/displacement-normalized) byte digest and length.
    MaskedHash,
    /// Exact or demangled non-placeholder function name (unique in unmatched pools).
    Name,
    /// Identical unique [`FidIndex`] hit in both programs.
    FidMatch,
    /// Unique [`crate::fid::StructuralKey`] (instruction length, mnemonic & CFG digests).
    FidStructural,
    /// Unique topological MD-index + `(block_count, edge_count)` fingerprint.
    MdIndex,
    /// Unique `(block_count, edge_count, cfg_edge_digest)` when a non-zero CFG digest exists.
    CfgEdgeHash,
    /// Unique commutative Small Primes Product (`SPP`) opcode multiset hash.
    Spp,
    /// Unique call-graph caller/callee propagation fixpoint from already matched anchors.
    CallGraphPropagation,
    /// Duplicate exact/masked byte-hash bucket disambiguated by matched caller/callee anchors.
    DuplicateHashContext,
    /// Unique ordered call-sequence digest or matched-callee anchor tuple (`len >= 2`).
    CallSequence,
    /// Unique combined matched `(callers, callees)` set (`size >= 2`) with compatible CFG shape.
    RelaxedCallGraph,
    /// Shared string-reference set Jaccard similarity.
    StringJaccard,
    /// Shared constant-set Jaccard similarity.
    ConstantJaccard,
    /// Shared non-placeholder callee-name set Jaccard similarity.
    CalleeNames,
    /// Composite bipartite matcher combining caller/callee degree, block count, and [`BsimVector`] cosine.
    BsimComposite,
    /// Conservative greedy bipartite fallback on byte size, degree, and block-count shape.
    GreedyFallback,
}

impl CascadeStage {
    /// Total number of stages in the function-level [`bindiff_cascade`].
    pub const COUNT: usize = 17;

    /// Ordered array containing all 17 [`CascadeStage`] variants in execution order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::ExactHash,
        Self::MaskedHash,
        Self::Name,
        Self::FidMatch,
        Self::FidStructural,
        Self::MdIndex,
        Self::CfgEdgeHash,
        Self::Spp,
        Self::CallGraphPropagation,
        Self::DuplicateHashContext,
        Self::CallSequence,
        Self::RelaxedCallGraph,
        Self::StringJaccard,
        Self::ConstantJaccard,
        Self::CalleeNames,
        Self::BsimComposite,
        Self::GreedyFallback,
    ];
}

/// Single matched function pair produced by [`bindiff_cascade`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CascadeMatch {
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
    /// Cascade stage that paired the functions.
    pub stage: CascadeStage,
    /// Match confidence in basis points (`0..=10_000`).
    pub confidence: Confidence,
    /// Optional [`BsimVector`] cosine similarity in basis points (`0..=10_000`).
    pub bsim_cosine_bps: Option<u16>,
}

/// Result returned by [`bindiff_cascade`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffReport {
    /// Deterministically sorted list of matched function pairs.
    pub matched: Vec<CascadeMatch>,
    /// Unmatched functions in program `A`, sorted ascending.
    pub unmatched_a: Vec<FuncId>,
    /// Unmatched functions in program `B`, sorted ascending.
    pub unmatched_b: Vec<FuncId>,
    /// Overall similarity in basis points (`0..=10_000`).
    pub similarity_bps: u16,
    /// Count of matches produced per [`CascadeStage`].
    pub stage_counts: BTreeMap<CascadeStage, usize>,
    /// Ordered list of stages whose candidate pairing was capped to bound runtime and memory.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub truncated_stages: Vec<CascadeStage>,
}

/// Input bundle for one side of [`bindiff_cascade`].
pub struct CascadeInput<'a> {
    /// Snapshot of the program being compared.
    pub view: &'a ProgramView,
    /// Optional per-function rich features keyed by [`FuncId`].
    pub features: &'a BTreeMap<FuncId, FunctionFeatures>,
}

pub(crate) struct CascadeState<'a> {
    pub(crate) funcs_a: FastMap<FuncId, &'a Function>,
    pub(crate) funcs_b: FastMap<FuncId, &'a Function>,
    pub(crate) feat_a: &'a BTreeMap<FuncId, FunctionFeatures>,
    pub(crate) feat_b: &'a BTreeMap<FuncId, FunctionFeatures>,
    pub(crate) a_to_b: FastMap<FuncId, FuncId>,
    pub(crate) b_to_a: FastMap<FuncId, FuncId>,
    pub(crate) matched: Vec<CascadeMatch>,
    pub(crate) truncated_stages: BTreeSet<CascadeStage>,
}

impl<'a> CascadeState<'a> {
    fn new(a: &'a CascadeInput<'a>, b: &'a CascadeInput<'a>) -> Self {
        let mut funcs_a = new_fast_map_with_capacity(a.features.len().max(16));
        for f in a.view.functions() {
            let _p = funcs_a.insert(f.id, f);
        }
        let mut funcs_b = new_fast_map_with_capacity(b.features.len().max(16));
        for f in b.view.functions() {
            let _p = funcs_b.insert(f.id, f);
        }
        let cap = funcs_a.len().min(funcs_b.len());
        Self {
            funcs_a,
            funcs_b,
            feat_a: a.features,
            feat_b: b.features,
            a_to_b: new_fast_map_with_capacity(cap),
            b_to_a: new_fast_map_with_capacity(cap),
            matched: Vec::new(),
            truncated_stages: BTreeSet::new(),
        }
    }

    fn mark_truncated(&mut self, stage: CascadeStage) {
        let _ins = self.truncated_stages.insert(stage);
    }

    pub(crate) fn is_free_a(&self, id: FuncId) -> bool {
        !self.a_to_b.contains_key(&id)
    }

    pub(crate) fn is_free_b(&self, id: FuncId) -> bool {
        !self.b_to_a.contains_key(&id)
    }

    pub(crate) fn pair(
        &mut self,
        id_a: FuncId,
        id_b: FuncId,
        stage: CascadeStage,
        bps: u16,
    ) -> bool {
        if !self.is_free_a(id_a) || !self.is_free_b(id_b) {
            return false;
        }
        let (Some(&fa), Some(&fb)) = (self.funcs_a.get(&id_a), self.funcs_b.get(&id_b)) else {
            return false;
        };
        let bsim_cosine_bps = match (
            self.feat_a.get(&id_a).and_then(|f| f.bsim.as_ref()),
            self.feat_b.get(&id_b).and_then(|f| f.bsim.as_ref()),
        ) {
            (Some(va), Some(vb)) if !va.is_zero() && !vb.is_zero() => Some(va.cosine_bps(vb)),
            _ => None,
        };
        let _pa = self.a_to_b.insert(id_a, id_b);
        let _pb = self.b_to_a.insert(id_b, id_a);
        self.matched.push(CascadeMatch {
            func_a: id_a,
            addr_a: fa.entry,
            name_a: fa.name.clone(),
            func_b: id_b,
            addr_b: fb.entry,
            name_b: fb.name.clone(),
            stage,
            confidence: Confidence::new_clamped(bps),
            bsim_cosine_bps,
        });
        true
    }
}

/// Run the 17-stage `BinDiff` / `BSim` matching cascade across `a` and `b`
/// (see [`CascadeStage::ALL`] for the ordered stages).
#[must_use]
pub fn bindiff_cascade(
    a: &CascadeInput<'_>,
    b: &CascadeInput<'_>,
    fid: Option<&FidIndex>,
) -> DiffReport {
    let mut st = CascadeState::new(a, b);
    let exact_a = crate::diff::compute_byte_signatures(a.view);
    let exact_b = crate::diff::compute_byte_signatures(b.view);
    match_unique_hash(&mut st, &exact_a, &exact_b, CascadeStage::ExactHash, 10_000);
    let masked_a = compute_masked_sigs(a.view, a.features);
    let masked_b = compute_masked_sigs(b.view, b.features);
    match_unique_hash(
        &mut st,
        &masked_a,
        &masked_b,
        CascadeStage::MaskedHash,
        9_700,
    );
    stage_match_names(&mut st);
    if let Some(index) = fid {
        stage_match_fid(&mut st, index, &exact_a, &exact_b, &masked_a, &masked_b);
    }
    crate::bsim_stages::stage_match_fid_structural(
        &mut st, &exact_a, &exact_b, &masked_a, &masked_b,
    );
    crate::bsim_stages::stage_match_md_index(&mut st);
    crate::bsim_stages::stage_match_cfg_edge_hash(&mut st);
    stage_match_spp(&mut st);
    stage_callgraph_propagation(&mut st);
    crate::bsim_stages::stage_duplicate_hash_context(&mut st, &exact_a, &exact_b, 8_950);
    crate::bsim_stages::stage_duplicate_hash_context(&mut st, &masked_a, &masked_b, 8_920);
    crate::bsim_stages::stage_match_call_sequence(&mut st);
    crate::bsim_stages::stage_relaxed_callgraph(&mut st);

    // Stage 13: string-reference Jaccard (inverted-index bounded).
    stage_set_jaccard(
        &mut st,
        CascadeStage::StringJaccard,
        MIN_STRING_JACCARD_BPS,
        |f| &f.string_refs,
        8_800,
    );

    // Stage 14: constant-set Jaccard (inverted-index bounded).
    stage_set_jaccard(
        &mut st,
        CascadeStage::ConstantJaccard,
        MIN_CONST_JACCARD_BPS,
        |f| &f.constants,
        8_200,
    );

    // Stage 15: callee-name Jaccard (inverted-index bounded).
    stage_set_jaccard(
        &mut st,
        CascadeStage::CalleeNames,
        MIN_CALLEE_JACCARD_BPS,
        |f| &f.callee_names,
        8_100,
    );

    // Stage 10: composite degree + BSim cosine greedy bipartite matcher.
    stage_bsim_composite(&mut st);

    // Stage 11: conservative greedy size/degree/block-count fallback.
    stage_greedy_fallback(&mut st);

    st.matched.sort_by(|x, y| {
        x.stage
            .cmp(&y.stage)
            .then_with(|| y.confidence.cmp(&x.confidence))
            .then_with(|| x.addr_a.cmp(&y.addr_a))
            .then_with(|| x.func_a.cmp(&y.func_a))
    });

    let mut stage_counts: BTreeMap<CascadeStage, usize> = BTreeMap::new();
    for m in &st.matched {
        *stage_counts.entry(m.stage).or_insert(0) += 1;
    }
    let mut unmatched_a: Vec<FuncId> = st
        .funcs_a
        .keys()
        .copied()
        .filter(|id| st.is_free_a(*id))
        .collect();
    let mut unmatched_b: Vec<FuncId> = st
        .funcs_b
        .keys()
        .copied()
        .filter(|id| st.is_free_b(*id))
        .collect();
    unmatched_a.sort_unstable();
    unmatched_b.sort_unstable();
    let denom = st.funcs_a.len().max(st.funcs_b.len());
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

    DiffReport {
        matched: st.matched,
        unmatched_a,
        unmatched_b,
        similarity_bps,
        stage_counts,
        truncated_stages: st.truncated_stages.into_iter().collect(),
    }
}

fn compute_masked_sigs(
    view: &ProgramView,
    features: &BTreeMap<FuncId, FunctionFeatures>,
) -> BTreeMap<FuncId, FunctionSig> {
    let mut out = BTreeMap::new();
    for (&id, feat) in features {
        if let Some(sig) = &feat.sig {
            out.insert(id, sig.clone());
            continue;
        }
        if feat.mask_rules.is_empty() {
            continue;
        }
        let Some(func) = view.function(id) else {
            continue;
        };
        let Some(size) = func.size else {
            continue;
        };
        let Ok(len) = usize::try_from(size) else {
            continue;
        };
        if len > 0
            && len <= 1024 * 1024
            && let Ok(bytes) = view.read_bytes(func.entry, len)
        {
            out.insert(id, FunctionSig::from_bytes(&bytes, &feat.mask_rules));
        }
    }
    out
}

fn match_unique_hash(
    st: &mut CascadeState<'_>,
    sigs_a: &BTreeMap<FuncId, FunctionSig>,
    sigs_b: &BTreeMap<FuncId, FunctionSig>,
    stage: CascadeStage,
    bps: u16,
) {
    let mut ba: BTreeMap<(u32, [u8; 32]), Vec<FuncId>> = BTreeMap::new();
    let mut bb: BTreeMap<(u32, [u8; 32]), Vec<FuncId>> = BTreeMap::new();
    for (&id, sig) in sigs_a {
        if st.is_free_a(id) && st.funcs_a.contains_key(&id) && sig.byte_len > 0 {
            ba.entry((sig.byte_len, sig.exact_bytes_hash))
                .or_default()
                .push(id);
        }
    }
    for (&id, sig) in sigs_b {
        if st.is_free_b(id) && st.funcs_b.contains_key(&id) && sig.byte_len > 0 {
            bb.entry((sig.byte_len, sig.exact_bytes_hash))
                .or_default()
                .push(id);
        }
    }
    for (key, ids_a) in ba {
        if ids_a.len() == 1
            && let Some(ids_b) = bb.get(&key)
            && ids_b.len() == 1
        {
            st.pair(ids_a[0], ids_b[0], stage, bps);
        }
    }
}

fn canonical_name(func: &Function, feat: Option<&FunctionFeatures>) -> Option<String> {
    if let Some(dem) = feat.and_then(|f| f.demangled_name.as_deref())
        && !is_placeholder_name(dem)
    {
        return Some(dem.to_string());
    }
    if is_placeholder_name(&func.name) {
        return None;
    }
    if let Some(dem) = crate::seeders::demangle_symbol(&func.name) {
        return Some(dem.demangled);
    }
    Some(func.name.clone())
}

fn stage_match_names(st: &mut CascadeState<'_>) {
    let mut na: BTreeMap<String, Vec<FuncId>> = BTreeMap::new();
    let mut nb: BTreeMap<String, Vec<FuncId>> = BTreeMap::new();
    for (&id, &func) in &st.funcs_a {
        if st.is_free_a(id)
            && let Some(name) = canonical_name(func, st.feat_a.get(&id))
        {
            na.entry(name).or_default().push(id);
        }
    }
    for (&id, &func) in &st.funcs_b {
        if st.is_free_b(id)
            && let Some(name) = canonical_name(func, st.feat_b.get(&id))
        {
            nb.entry(name).or_default().push(id);
        }
    }
    for (name, ids_a) in na {
        if ids_a.len() == 1
            && let Some(ids_b) = nb.get(&name)
            && ids_b.len() == 1
        {
            st.pair(ids_a[0], ids_b[0], CascadeStage::Name, 9_500);
        }
    }
}

fn stage_match_fid(
    st: &mut CascadeState<'_>,
    index: &FidIndex,
    exact_a: &BTreeMap<FuncId, FunctionSig>,
    exact_b: &BTreeMap<FuncId, FunctionSig>,
    masked_a: &BTreeMap<FuncId, FunctionSig>,
    masked_b: &BTreeMap<FuncId, FunctionSig>,
) {
    let resolve = |id: FuncId,
                   exact: &BTreeMap<FuncId, FunctionSig>,
                   masked: &BTreeMap<FuncId, FunctionSig>|
     -> Option<String> {
        let sig = masked.get(&id).or_else(|| exact.get(&id))?;
        let hits = index.lookup(sig);
        if hits.len() == 1 && hits[0].confidence.bps() >= 8_000 {
            Some(hits[0].entry.name.clone())
        } else {
            None
        }
    };
    let mut fa: BTreeMap<String, Vec<FuncId>> = BTreeMap::new();
    let mut fb: BTreeMap<String, Vec<FuncId>> = BTreeMap::new();
    for &id in st.funcs_a.keys() {
        if st.is_free_a(id)
            && let Some(label) = resolve(id, exact_a, masked_a)
        {
            fa.entry(label).or_default().push(id);
        }
    }
    for &id in st.funcs_b.keys() {
        if st.is_free_b(id)
            && let Some(label) = resolve(id, exact_b, masked_b)
        {
            fb.entry(label).or_default().push(id);
        }
    }
    for (label, ids_a) in fa {
        if ids_a.len() == 1
            && let Some(ids_b) = fb.get(&label)
            && ids_b.len() == 1
        {
            st.pair(ids_a[0], ids_b[0], CascadeStage::FidMatch, 9_200);
        }
    }
}

fn stage_match_spp(st: &mut CascadeState<'_>) {
    let mut ba: BTreeMap<(u32, u64), Vec<FuncId>> = BTreeMap::new();
    let mut bb: BTreeMap<(u32, u64), Vec<FuncId>> = BTreeMap::new();
    for (&id, feat) in st.feat_a {
        if st.is_free_a(id)
            && st.funcs_a.contains_key(&id)
            && let Some(spp) = feat.spp
            && spp.count >= MIN_SPP_TOKENS
        {
            ba.entry((spp.count, spp.product)).or_default().push(id);
        }
    }
    for (&id, feat) in st.feat_b {
        if st.is_free_b(id)
            && st.funcs_b.contains_key(&id)
            && let Some(spp) = feat.spp
            && spp.count >= MIN_SPP_TOKENS
        {
            bb.entry((spp.count, spp.product)).or_default().push(id);
        }
    }
    for (key, ids_a) in ba {
        if ids_a.len() == 1
            && let Some(ids_b) = bb.get(&key)
            && ids_b.len() == 1
        {
            let _ok = st.pair(ids_a[0], ids_b[0], CascadeStage::Spp, 9_050);
        }
    }
}

fn stage_callgraph_propagation(st: &mut CascadeState<'_>) {
    for round in 0..MAX_CG_PROPAGATION_ROUNDS {
        let mut newly_paired = 0usize;
        let mut anchors: Vec<(FuncId, FuncId)> = st.a_to_b.iter().map(|(&a, &b)| (a, b)).collect();
        anchors.sort_unstable();
        let bps = 9_000u16.saturating_sub((round as u16) * 100).max(8_000);
        for (anc_a, anc_b) in anchors {
            // Forward (callees): if anchor has exactly 1 unmatched callee on both sides, pair them.
            let un_callees_a = unmatched_neighbors(st.feat_a.get(&anc_a), true, |id| {
                st.funcs_a.contains_key(&id) && st.is_free_a(id)
            });
            let un_callees_b = unmatched_neighbors(st.feat_b.get(&anc_b), true, |id| {
                st.funcs_b.contains_key(&id) && st.is_free_b(id)
            });
            if un_callees_a.len() == 1
                && un_callees_b.len() == 1
                && st.pair(
                    un_callees_a[0],
                    un_callees_b[0],
                    CascadeStage::CallGraphPropagation,
                    bps,
                )
            {
                newly_paired += 1;
            }
            // Backward (callers): if anchor has exactly 1 unmatched caller on both sides, pair them.
            let un_callers_a = unmatched_neighbors(st.feat_a.get(&anc_a), false, |id| {
                st.funcs_a.contains_key(&id) && st.is_free_a(id)
            });
            let un_callers_b = unmatched_neighbors(st.feat_b.get(&anc_b), false, |id| {
                st.funcs_b.contains_key(&id) && st.is_free_b(id)
            });
            if un_callers_a.len() == 1
                && un_callers_b.len() == 1
                && st.pair(
                    un_callers_a[0],
                    un_callers_b[0],
                    CascadeStage::CallGraphPropagation,
                    bps,
                )
            {
                newly_paired += 1;
            }
        }
        if newly_paired == 0 {
            break;
        }
    }
}

fn unmatched_neighbors(
    feat: Option<&FunctionFeatures>,
    callees: bool,
    keep: impl Fn(FuncId) -> bool,
) -> Vec<FuncId> {
    let Some(feat) = feat else {
        return Vec::new();
    };
    let slice = if callees {
        &feat.callees
    } else {
        &feat.callers
    };
    let mut set = BTreeSet::new();
    for &id in slice {
        if keep(id) {
            set.insert(id);
        }
    }
    set.into_iter().collect()
}

fn jaccard_bps<T: Ord>(a: &BTreeSet<T>, b: &BTreeSet<T>) -> u16 {
    if a.is_empty() && b.is_empty() {
        return 0;
    }
    let inter = a.intersection(b).count() as u64;
    let union = (a.len() + b.len()) as u64 - inter;
    if union == 0 {
        return 0;
    }
    u16::try_from((inter * 10_000 / union).min(10_000)).unwrap_or(10_000)
}

#[derive(Clone, Copy)]
struct ScoredPair {
    score: u16,
    func_a: FuncId,
    func_b: FuncId,
}

#[derive(Clone, Copy)]
struct JaccardHit {
    idx_b: usize,
    overlap: u64,
}

fn apply_scored_pairs(
    st: &mut CascadeState<'_>,
    mut cands: Vec<ScoredPair>,
    stage: CascadeStage,
    max_conf: u16,
) {
    cands.sort_by(|x, y| {
        y.score
            .cmp(&x.score)
            .then_with(|| x.func_a.cmp(&y.func_a))
            .then_with(|| x.func_b.cmp(&y.func_b))
    });
    for cand in cands {
        if st.is_free_a(cand.func_a) && st.is_free_b(cand.func_b) {
            let _ok = st.pair(cand.func_a, cand.func_b, stage, cand.score.min(max_conf));
        }
    }
}

fn stage_set_jaccard<T: Ord>(
    st: &mut CascadeState<'_>,
    stage: CascadeStage,
    min_bps: u16,
    set_fn: impl Fn(&FunctionFeatures) -> &BTreeSet<T>,
    max_conf: u16,
) {
    let mut rem_a: Vec<FuncId> = st
        .funcs_a
        .keys()
        .copied()
        .filter(|id| st.is_free_a(*id) && st.feat_a.get(id).is_some_and(|f| !set_fn(f).is_empty()))
        .collect();
    let mut rem_b: Vec<FuncId> = st
        .funcs_b
        .keys()
        .copied()
        .filter(|id| st.is_free_b(*id) && st.feat_b.get(id).is_some_and(|f| !set_fn(f).is_empty()))
        .collect();
    if rem_a.is_empty() || rem_b.is_empty() {
        return;
    }
    rem_a.sort_unstable();
    rem_b.sort_unstable();

    let exact_mode = rem_a.len().saturating_mul(rem_b.len()) <= MAX_STAGE_EXACT_PAIRS;
    let mut inv_b: BTreeMap<&T, Vec<usize>> = BTreeMap::new();
    for (idx_b, &ib) in rem_b.iter().enumerate() {
        for tok in set_fn(&st.feat_b[&ib]) {
            inv_b.entry(tok).or_default().push(idx_b);
        }
    }

    let mut truncated = false;
    let mut pairs_checked = 0usize;
    let mut cands: Vec<ScoredPair> = Vec::new();
    let mut hits: FastMap<usize, u64> = new_fast_map_with_capacity(64);
    let mut hit_list: Vec<JaccardHit> = Vec::new();

    'outer: for &ia in &rem_a {
        let set_a = set_fn(&st.feat_a[&ia]);
        hits.clear();
        let mut skipped_stop_token = false;
        for tok in set_a {
            let Some(postings) = inv_b.get(tok) else {
                continue;
            };
            if !exact_mode && postings.len() > MAX_JACCARD_DOC_FREQ {
                skipped_stop_token = true;
                truncated = true;
                continue;
            }
            for &idx_b in postings {
                if !exact_mode && pairs_checked >= MAX_STAGE_PAIRS_TOTAL {
                    truncated = true;
                    break 'outer;
                }
                pairs_checked += 1;
                *hits.entry(idx_b).or_insert(0) += 1;
            }
        }
        hit_list.clear();
        for (&idx_b, &overlap) in &hits {
            hit_list.push(JaccardHit { idx_b, overlap });
        }
        hit_list.sort_unstable_by_key(|h| h.idx_b);
        for hit in &hit_list {
            let ib = rem_b[hit.idx_b];
            let set_b = set_fn(&st.feat_b[&ib]);
            let score = if skipped_stop_token {
                jaccard_bps(set_a, set_b)
            } else {
                let union = (set_a.len() + set_b.len()) as u64 - hit.overlap;
                hit.overlap
                    .saturating_mul(BPS_SCALE)
                    .checked_div(union)
                    .map_or(0, |v| {
                        u16::try_from(v.min(BPS_SCALE)).unwrap_or(Confidence::MAX_BPS)
                    })
            };
            if score >= min_bps {
                if !exact_mode && cands.len() >= MAX_STAGE_CANDIDATES {
                    truncated = true;
                    break 'outer;
                }
                cands.push(ScoredPair {
                    score,
                    func_a: ia,
                    func_b: ib,
                });
            }
        }
    }

    if truncated {
        st.mark_truncated(stage);
    }
    apply_scored_pairs(st, cands, stage, max_conf);
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct CompositeKey {
    dominant_bin: u8,
    degree_sum: usize,
    block_count: u32,
    id: FuncId,
}

fn dominant_bsim_bin(vec: Option<&BsimVector>) -> u8 {
    let Some(v) = vec else {
        return BSIM_DIMS as u8;
    };
    let mut best_idx = BSIM_DIMS;
    let mut best_val = 0u32;
    for (idx, &val) in v.bins.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx as u8
}

fn stage_bsim_composite(st: &mut CascadeState<'_>) {
    let mut rem_a: Vec<CompositeKey> = st
        .funcs_a
        .keys()
        .copied()
        .filter(|id| st.is_free_a(*id))
        .filter_map(|id| {
            let f = st.feat_a.get(&id)?;
            Some(CompositeKey {
                dominant_bin: dominant_bsim_bin(f.bsim.as_ref()),
                degree_sum: f.callers.len().saturating_add(f.callees.len()),
                block_count: f.block_count,
                id,
            })
        })
        .collect();
    let mut rem_b: Vec<CompositeKey> = st
        .funcs_b
        .keys()
        .copied()
        .filter(|id| st.is_free_b(*id))
        .filter_map(|id| {
            let f = st.feat_b.get(&id)?;
            Some(CompositeKey {
                dominant_bin: dominant_bsim_bin(f.bsim.as_ref()),
                degree_sum: f.callers.len().saturating_add(f.callees.len()),
                block_count: f.block_count,
                id,
            })
        })
        .collect();
    if rem_a.is_empty() || rem_b.is_empty() {
        return;
    }
    rem_a.sort_unstable();
    rem_b.sort_unstable();

    let exact_mode = rem_a.len().saturating_mul(rem_b.len()) <= MAX_STAGE_EXACT_PAIRS;
    let mut truncated = false;
    let mut pairs_checked = 0usize;
    let mut cands: Vec<ScoredPair> = Vec::new();

    'outer: for ka in &rem_a {
        let fa = &st.feat_a[&ka.id];
        let (win_lo, win_hi) = if exact_mode {
            (0usize, rem_b.len())
        } else {
            let lo = rem_b.partition_point(|kb| kb.dominant_bin < ka.dominant_bin);
            let hi = rem_b.partition_point(|kb| kb.dominant_bin <= ka.dominant_bin);
            let bucket_span = hi.saturating_sub(lo);
            if bucket_span < rem_b.len() || bucket_span > MAX_STAGE_WINDOW_PER_FUNC {
                truncated = true;
            }
            if bucket_span > MAX_STAGE_WINDOW_PER_FUNC {
                let mid = lo
                    + rem_b[lo..hi].partition_point(|kb| {
                        (kb.degree_sum, kb.block_count) < (ka.degree_sum, ka.block_count)
                    });
                let half = MAX_STAGE_WINDOW_PER_FUNC / 2;
                let start = mid
                    .saturating_sub(half)
                    .max(lo)
                    .min(hi - MAX_STAGE_WINDOW_PER_FUNC);
                (start, start + MAX_STAGE_WINDOW_PER_FUNC)
            } else {
                (lo, hi)
            }
        };

        for kb in &rem_b[win_lo..win_hi] {
            if !exact_mode && pairs_checked >= MAX_STAGE_PAIRS_TOTAL {
                truncated = true;
                break 'outer;
            }
            pairs_checked += 1;
            let fb = &st.feat_b[&kb.id];
            let score = composite_score_bps(fa, fb);
            if score >= MIN_COMPOSITE_BPS {
                if !exact_mode && cands.len() >= MAX_STAGE_CANDIDATES {
                    truncated = true;
                    break 'outer;
                }
                cands.push(ScoredPair {
                    score,
                    func_a: ka.id,
                    func_b: kb.id,
                });
            }
        }
    }

    if truncated {
        st.mark_truncated(CascadeStage::BsimComposite);
    }
    apply_scored_pairs(st, cands, CascadeStage::BsimComposite, 8_000);
}

fn ratio_bps(a: usize, b: usize) -> u64 {
    if a == 0 && b == 0 {
        return 10_000;
    }
    (a.min(b) as u64) * 10_000 / (a.max(b) as u64)
}

fn composite_score_bps(a: &FunctionFeatures, b: &FunctionFeatures) -> u16 {
    let mut sum = 0u64;
    let mut weight = 0u64;

    if let (Some(va), Some(vb)) = (&a.bsim, &b.bsim)
        && !va.is_zero()
        && !vb.is_zero()
    {
        sum += u64::from(va.cosine_bps(vb)) * 60;
        weight += 60;
    }
    if !a.callers.is_empty() || !b.callers.is_empty() {
        sum += ratio_bps(a.callers.len(), b.callers.len()) * 15;
        weight += 15;
    }
    if !a.callees.is_empty() || !b.callees.is_empty() {
        sum += ratio_bps(a.callees.len(), b.callees.len()) * 15;
        weight += 15;
    }
    if a.block_count > 0 || b.block_count > 0 {
        sum += ratio_bps(a.block_count as usize, b.block_count as usize) * 10;
        weight += 10;
    }
    if !a.callee_names.is_empty() || !b.callee_names.is_empty() {
        sum += u64::from(jaccard_bps(&a.callee_names, &b.callee_names)) * 15;
        weight += 15;
    }
    if weight == 0 {
        return 0;
    }
    u16::try_from((sum / weight).min(10_000)).unwrap_or(10_000)
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct SizedFunc {
    size: u64,
    id: FuncId,
}

fn stage_greedy_fallback(st: &mut CascadeState<'_>) {
    let mut rem_a: Vec<SizedFunc> = st
        .funcs_a
        .iter()
        .filter(|(id, _)| st.is_free_a(**id))
        .filter_map(|(&id, func)| {
            let size = func.size.filter(|&s| s >= MIN_GREEDY_FUNC_BYTES)?;
            Some(SizedFunc { size, id })
        })
        .collect();
    let mut rem_b: Vec<SizedFunc> = st
        .funcs_b
        .iter()
        .filter(|(id, _)| st.is_free_b(**id))
        .filter_map(|(&id, func)| {
            let size = func.size.filter(|&s| s >= MIN_GREEDY_FUNC_BYTES)?;
            Some(SizedFunc { size, id })
        })
        .collect();
    if rem_a.is_empty() || rem_b.is_empty() {
        return;
    }
    rem_a.sort_unstable();
    rem_b.sort_unstable();

    let exact_mode = rem_a.len().saturating_mul(rem_b.len()) <= MAX_STAGE_EXACT_PAIRS;
    let mut truncated = false;
    let mut pairs_checked = 0usize;
    let mut cands: Vec<ScoredPair> = Vec::new();

    'outer: for item_a in &rem_a {
        let sa = item_a.size;
        let ia = item_a.id;
        let fa = st.feat_a.get(&ia);
        let min_sb = sa
            .saturating_mul(MIN_GREEDY_SIZE_RATIO_NUM)
            .div_ceil(MIN_GREEDY_SIZE_RATIO_DEN);
        let max_sb = sa.saturating_mul(MIN_GREEDY_SIZE_RATIO_DEN) / MIN_GREEDY_SIZE_RATIO_NUM;
        let lo = rem_b.partition_point(|x| x.size < min_sb);
        let hi = rem_b.partition_point(|x| x.size <= max_sb);
        let span = hi.saturating_sub(lo);
        let (win_lo, win_hi) = if !exact_mode && span > MAX_STAGE_WINDOW_PER_FUNC {
            truncated = true;
            let mid = rem_b.partition_point(|x| x.size < sa);
            let half = MAX_STAGE_WINDOW_PER_FUNC / 2;
            let start = mid
                .saturating_sub(half)
                .max(lo)
                .min(hi - MAX_STAGE_WINDOW_PER_FUNC);
            (start, start + MAX_STAGE_WINDOW_PER_FUNC)
        } else {
            (lo, hi)
        };

        for item_b in &rem_b[win_lo..win_hi] {
            if !exact_mode && pairs_checked >= MAX_STAGE_PAIRS_TOTAL {
                truncated = true;
                break 'outer;
            }
            pairs_checked += 1;
            let sb = item_b.size;
            let ib = item_b.id;
            let size_ratio = sa.min(sb).saturating_mul(BPS_SCALE) / sa.max(sb);
            if size_ratio < 8_000 {
                continue;
            }
            // Skip pairs whose non-zero BSimVectors actively disagreed below threshold.
            let fb = st.feat_b.get(&ib);
            if let (Some(va), Some(vb)) = (
                fa.and_then(|f| f.bsim.as_ref()),
                fb.and_then(|f| f.bsim.as_ref()),
            ) && !va.is_zero()
                && !vb.is_zero()
                && va.cosine_bps(vb) < MIN_COMPOSITE_BPS
            {
                continue;
            }
            let mut sum = size_ratio * 60;
            let mut weight = 60u64;
            if let (Some(fa), Some(fb)) = (fa, fb) {
                if !fa.callers.is_empty() || !fb.callers.is_empty() {
                    sum += ratio_bps(fa.callers.len(), fb.callers.len()) * 20;
                    weight += 20;
                }
                if !fa.callees.is_empty() || !fb.callees.is_empty() {
                    sum += ratio_bps(fa.callees.len(), fb.callees.len()) * 20;
                    weight += 20;
                }
                if fa.block_count > 0 || fb.block_count > 0 {
                    sum += ratio_bps(fa.block_count as usize, fb.block_count as usize) * 20;
                    weight += 20;
                }
            }
            let score = (sum / weight).min(BPS_SCALE) as u16;
            if score >= MIN_GREEDY_BPS {
                if !exact_mode && cands.len() >= MAX_STAGE_CANDIDATES {
                    truncated = true;
                    break 'outer;
                }
                cands.push(ScoredPair {
                    score,
                    func_a: ia,
                    func_b: ib,
                });
            }
        }
    }

    if truncated {
        st.mark_truncated(CascadeStage::GreedyFallback);
    }
    apply_scored_pairs(st, cands, CascadeStage::GreedyFallback, 6_800);
}
