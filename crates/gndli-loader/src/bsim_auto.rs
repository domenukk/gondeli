//! Automatic `BSim` feature extraction, mode-dispatched diffing, and struct-drift reporting.
//!
//! Strictly deterministic (`BTreeMap`/`BTreeSet`), `#![forbid(unsafe_code)]`, and
//! `wasm32-unknown-unknown`-clean.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{
    Address, ArchId, Endianness, FastMap, FuncId, Function, Perms, ProgramView, Relocation, Symbol,
    SymbolId, SymbolKind, TypeDef, TypeId, new_fast_map_with_capacity,
};
use serde::{Deserialize, Serialize};

use crate::bsim::{
    BsimVector, CascadeInput, CascadeStage, DiffReport, FunctionFeatures, SppHash, StructDrift,
    StructDriftAnalyzer, bindiff_cascade,
};
use crate::bsim_lifted::{
    LiftedFunctionFeatures, compute_call_seq_hash, is_placeholder_name, merge_feature_maps,
    merge_lifted_features,
};
use crate::diff::{
    BinaryDiff, DiffMatchKind, FunctionMatch, compute_fast_signatures, diff_programs,
};
use crate::fid::{FidIndex, MaskRule, apply_mask_rules};
use crate::text_diff::ProgramDiffSummary;

/// Maximum function byte length inspected during automatic feature extraction (1 MiB).
pub(crate) const MAX_AUTO_FUNC_BYTES: u64 = 1024 * 1024;

/// Maximum opcode-class tokens sampled per function for automatic [`BsimVector`] construction.
const MAX_AUTO_BSIM_TOKENS: usize = 4_096;

/// Maximum byte length read when resolving a referenced ASCII string literal.
const MAX_AUTO_STRING_LEN: usize = 256;

/// Minimum printable ASCII string length recorded as a string-reference feature.
const MIN_AUTO_STRING_LEN: usize = 4;

/// Maximum distinct relocation-backed scalar constants recorded per function automatically.
const MAX_AUTO_CONSTANTS: usize = 1_024;

/// Diffing engine selection for [`diff_programs_with_mode`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum DiffMode {
    /// Fast 4-pass matcher ([`diff_programs`]).
    #[default]
    Fast,
    /// Full 17-stage `BinDiff` / `BSim` cascade with automatic feature extraction and
    /// [`StructDriftAnalyzer`].
    Bsim,
}

impl DiffMode {
    /// Return the canonical lowercase mode label (`"fast"` or `"bsim"`).
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Bsim => "bsim",
        }
    }

    /// Parse `"fast"` or `"bsim"` (case-insensitive).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fast" => Some(Self::Fast),
            "bsim" => Some(Self::Bsim),
            _ => None,
        }
    }
}

/// Optional pre-lifted features and FID index supplied to [`diff_programs_bsim`].
///
/// Any caller-supplied features are merged with features automatically extracted from each
/// [`ProgramView`], with caller-supplied `sig`, `bsim`, `spp`, `md_index`, `call_seq_hash`,
/// `block_count`, `edge_count`, `loop_count`, and `demangled_name` taking precedence when present
/// (and `callees`, `callers`, `callee_names`, `mask_rules`, `string_refs`, and `constants` merged).
#[derive(Default)]
pub struct BsimDiffOptions<'a> {
    /// Optional pre-lifted features for program `A`.
    pub features_a: Option<&'a BTreeMap<FuncId, FunctionFeatures>>,
    /// Optional pre-lifted features for program `B`.
    pub features_b: Option<&'a BTreeMap<FuncId, FunctionFeatures>>,
    /// Optional [`FidIndex`] queried during stage 4 (`FidMatch`).
    pub fid: Option<&'a FidIndex>,
}

impl<'a> BsimDiffOptions<'a> {
    /// Attach a [`FidIndex`] for stage 4 (`FidMatch`).
    #[must_use]
    pub const fn with_fid(mut self, fid: &'a FidIndex) -> Self {
        self.fid = Some(fid);
        self
    }

    /// Attach optional pre-lifted features for both programs.
    #[must_use]
    pub const fn with_features(
        mut self,
        features_a: Option<&'a BTreeMap<FuncId, FunctionFeatures>>,
        features_b: Option<&'a BTreeMap<FuncId, FunctionFeatures>>,
    ) -> Self {
        self.features_a = features_a;
        self.features_b = features_b;
        self
    }
}

/// Layout-drift classification for a named struct shared between program `A` and program `B`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StructDriftEntry {
    /// Shared struct tag name.
    pub name: String,
    /// Type identifier in program `A`.
    pub type_a: TypeId,
    /// Type identifier in program `B`.
    pub type_b: TypeId,
    /// Classified layout change (non-[`StructDrift::Invariant`]).
    pub drift: StructDrift,
}

/// Combined output of [`diff_programs_bsim`]: 17-stage `BSim` cascade plus struct drift.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BsimDiffReport {
    /// Result of [`bindiff_cascade`].
    pub cascade: DiffReport,
    /// Named structs whose layout changed between `A` and `B`, sorted by ascending name.
    pub struct_drifts: Vec<StructDriftEntry>,
    /// Number of shared named structs classified as [`StructDrift::Invariant`].
    pub invariant_struct_count: usize,
}

impl BsimDiffReport {
    /// Project this report into a compatibility [`BinaryDiff`] (mapping cascade stages to
    /// [`DiffMatchKind`]).
    #[must_use]
    pub fn to_binary_diff(&self) -> BinaryDiff {
        let matched = self
            .cascade
            .matched
            .iter()
            .map(|m| FunctionMatch {
                func_a: m.func_a,
                addr_a: m.addr_a,
                name_a: m.name_a.clone(),
                func_b: m.func_b,
                addr_b: m.addr_b,
                name_b: m.name_b.clone(),
                kind: stage_to_match_kind(m.stage),
                confidence: m.confidence,
            })
            .collect();
        let truncated_stages: Vec<DiffMatchKind> = self
            .cascade
            .truncated_stages
            .iter()
            .map(|&stage| stage_to_match_kind(stage))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        BinaryDiff {
            matched,
            unmatched_a: self.cascade.unmatched_a.clone(),
            unmatched_b: self.cascade.unmatched_b.clone(),
            similarity_bps: self.cascade.similarity_bps,
            truncated_stages,
        }
    }

    /// Build a unified [`ProgramDiffSummary`] describing this report.
    #[must_use]
    pub fn summary(&self, label_a: &str, label_b: &str) -> ProgramDiffSummary {
        ProgramDiffSummary::from_bsim_report(label_a, label_b, self)
    }
}

/// Unified return type produced by [`diff_programs_with_mode`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum DiffOutcome {
    /// Fast 4-pass diff result.
    Fast(BinaryDiff),
    /// Full `BSim` cascade + struct-drift result.
    Bsim(BsimDiffReport),
}

impl DiffOutcome {
    /// Return the [`DiffMode`] that produced this outcome.
    #[must_use]
    pub const fn mode(&self) -> DiffMode {
        match self {
            Self::Fast(_) => DiffMode::Fast,
            Self::Bsim(_) => DiffMode::Bsim,
        }
    }

    /// Return overall similarity in basis points (`0..=10_000`).
    #[must_use]
    pub const fn similarity_bps(&self) -> u16 {
        match self {
            Self::Fast(d) => d.similarity_bps,
            Self::Bsim(r) => r.cascade.similarity_bps,
        }
    }

    /// Return the number of matched function pairs.
    #[must_use]
    pub fn matched_count(&self) -> usize {
        match self {
            Self::Fast(d) => d.matched.len(),
            Self::Bsim(r) => r.cascade.matched.len(),
        }
    }

    /// Convert to a [`BinaryDiff`] regardless of the selected mode.
    #[must_use]
    pub fn to_binary_diff(&self) -> BinaryDiff {
        match self {
            Self::Fast(d) => d.clone(),
            Self::Bsim(r) => r.to_binary_diff(),
        }
    }
}

const fn stage_to_match_kind(stage: CascadeStage) -> DiffMatchKind {
    match stage {
        CascadeStage::ExactHash | CascadeStage::MaskedHash | CascadeStage::DuplicateHashContext => {
            DiffMatchKind::ExactBytes
        }
        CascadeStage::Name => DiffMatchKind::ExactName,
        CascadeStage::FidMatch
        | CascadeStage::FidStructural
        | CascadeStage::MdIndex
        | CascadeStage::CfgEdgeHash
        | CascadeStage::Spp => DiffMatchKind::FidStructural,
        CascadeStage::CallGraphPropagation
        | CascadeStage::CallSequence
        | CascadeStage::RelaxedCallGraph
        | CascadeStage::StringJaccard
        | CascadeStage::ConstantJaccard
        | CascadeStage::CalleeNames
        | CascadeStage::BsimComposite
        | CascadeStage::GreedyFallback => DiffMatchKind::CfgSimilarity,
    }
}

/// Compare two [`ProgramView`] snapshots using [`DiffMode::Fast`] or [`DiffMode::Bsim`].
#[must_use]
pub fn diff_programs_with_mode(a: &ProgramView, b: &ProgramView, mode: DiffMode) -> DiffOutcome {
    diff_programs_with_mode_and_options(a, b, mode, &BsimDiffOptions::default())
}

/// Variant of [`diff_programs_with_mode`] accepting optional pre-lifted features and a
/// [`FidIndex`] (used when `mode == DiffMode::Bsim`).
#[must_use]
pub fn diff_programs_with_mode_and_options(
    a: &ProgramView,
    b: &ProgramView,
    mode: DiffMode,
    opts: &BsimDiffOptions<'_>,
) -> DiffOutcome {
    match mode {
        DiffMode::Fast => {
            let sigs_a = compute_fast_signatures(a);
            let sigs_b = compute_fast_signatures(b);
            DiffOutcome::Fast(diff_programs(a, b, &sigs_a, &sigs_b))
        }
        DiffMode::Bsim => DiffOutcome::Bsim(diff_programs_bsim(a, b, opts)),
    }
}

/// Automatically build structural/[`BsimVector`] features from `a` and `b` (merging any optional
/// pre-lifted features in `opts`), run the 17-stage [`bindiff_cascade`], and analyze shared named
/// struct layout drift via [`StructDriftAnalyzer`].
#[must_use]
pub fn diff_programs_bsim(
    a: &ProgramView,
    b: &ProgramView,
    opts: &BsimDiffOptions<'_>,
) -> BsimDiffReport {
    let empty: BTreeMap<u64, LiftedFunctionFeatures> = BTreeMap::new();
    diff_programs_bsim_with_features(a, b, &empty, &empty, opts)
}

/// Variant of [`diff_programs_bsim`] that also merges caller-supplied [`LiftedFunctionFeatures`]
/// keyed by `Function::entry.offset` on top of automatically extracted features (and any
/// `opts.features_a` / `opts.features_b` entries).
#[must_use]
pub fn diff_programs_bsim_with_features(
    a: &ProgramView,
    b: &ProgramView,
    lifted_a: &BTreeMap<u64, LiftedFunctionFeatures>,
    lifted_b: &BTreeMap<u64, LiftedFunctionFeatures>,
    opts: &BsimDiffOptions<'_>,
) -> BsimDiffReport {
    let mut feat_a = extract_program_features(a);
    let mut feat_b = extract_program_features(b);
    if let Some(extra) = opts.features_a {
        merge_feature_maps(&mut feat_a, extra);
    }
    if let Some(extra) = opts.features_b {
        merge_feature_maps(&mut feat_b, extra);
    }
    merge_lifted_features(a, &mut feat_a, lifted_a);
    merge_lifted_features(b, &mut feat_b, lifted_b);
    let input_a = CascadeInput {
        view: a,
        features: &feat_a,
    };
    let input_b = CascadeInput {
        view: b,
        features: &feat_b,
    };
    let cascade = bindiff_cascade(&input_a, &input_b, opts.fid);
    let (struct_drifts, invariant_struct_count) = analyze_struct_drift(a, b);
    BsimDiffReport {
        cascade,
        struct_drifts,
        invariant_struct_count,
    }
}

/// Compare all shared non-empty named `TypeDef::Struct` entries between `a` and `b`.
///
/// Returns `(drifted_entries, invariant_count)` in deterministic ascending struct-name order.
#[must_use]
pub fn analyze_struct_drift(a: &ProgramView, b: &ProgramView) -> (Vec<StructDriftEntry>, usize) {
    let structs_a = collect_named_structs(a);
    let structs_b = collect_named_structs(b);
    let mut drifts = Vec::new();
    let mut invariant = 0usize;
    for (name, id_a) in structs_a {
        let Some(&id_b) = structs_b.get(&name) else {
            continue;
        };
        let drift = StructDriftAnalyzer::compare_in_stores(a.types(), id_a, b.types(), id_b);
        if matches!(drift, StructDrift::Invariant) {
            invariant += 1;
        } else {
            drifts.push(StructDriftEntry {
                name,
                type_a: id_a,
                type_b: id_b,
                drift,
            });
        }
    }
    (drifts, invariant)
}

fn collect_named_structs(view: &ProgramView) -> BTreeMap<String, TypeId> {
    let mut map = BTreeMap::new();
    for (id, def) in view.types().iter() {
        if let TypeDef::Struct { name, .. } = def
            && !name.is_empty()
        {
            let _existing = map.entry(name.clone()).or_insert(id);
        }
    }
    map
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct OrderedCall<'a> {
    offset: u64,
    callee: Option<FuncId>,
    name: &'a str,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RoSymHint {
    Scalar(u64),
    Aggregate,
    NonData,
}

/// Automatically extract deterministic Layer-0 [`FunctionFeatures`] (relocation/call mask rules,
/// call-site-ordered direct/indirect/import call-graph edges and `call_seq_hash`, relocation-backed
/// string literals and read-only scalar constants, `SppHash`, and opcode-class [`BsimVector`]
/// histograms) from `view` without invoking a SLEIGH lifter.
///
/// [`ProgramView`] does not store intra-procedural basic blocks or CFG edges, so `md_index`,
/// `FunctionSig::cfg_edge_digest`, `block_count`, `edge_count`, and `loop_count` remain `None`/`0`
/// unless supplied by the caller via [`BsimDiffOptions`] or [`diff_programs_bsim_with_features`].
#[must_use]
pub fn extract_program_features(view: &ProgramView) -> BTreeMap<FuncId, FunctionFeatures> {
    let funcs: Vec<&Function> = view.functions().collect();
    if funcs.is_empty() {
        return BTreeMap::new();
    }

    let mut entry_to_id: FastMap<Address, FuncId> = new_fast_map_with_capacity(funcs.len());
    let mut id_to_name: FastMap<FuncId, &str> = new_fast_map_with_capacity(funcs.len());
    for f in &funcs {
        let _prev = entry_to_id.entry(f.entry).or_insert(f.id);
        let _prev = id_to_name.insert(f.id, f.name.as_str());
    }

    let syms: Vec<&Symbol> = view.symbols().collect();
    let mut sym_by_id: FastMap<SymbolId, &Symbol> = new_fast_map_with_capacity(syms.len());
    let mut ro_sym_hints: FastMap<Address, RoSymHint> = new_fast_map_with_capacity(syms.len());
    for &sym in &syms {
        let _prev = sym_by_id.insert(sym.id, sym);
        record_ro_sym_hint(view, sym, &mut ro_sym_hints);
    }

    let relocs: Vec<&Relocation> = view.relocations().collect();
    let indirect: Vec<(Address, Address)> = view.indirect_edges().map(|e| (e.from, e.to)).collect();
    let arch = view.arch();
    let endian = view.endian();

    let mut features: BTreeMap<FuncId, FunctionFeatures> = BTreeMap::new();
    let mut ordered_callees: BTreeMap<FuncId, Vec<FuncId>> = BTreeMap::new();
    let mut caller_sets: BTreeMap<FuncId, BTreeSet<FuncId>> = BTreeMap::new();

    for f in &funcs {
        let mut feat = FunctionFeatures::default();
        if let Some(dem) = crate::seeders::demangle_symbol(&f.name) {
            feat.demangled_name = Some(dem.demangled);
        }

        let Some(size) = f.size else {
            let _prev = features.insert(f.id, feat);
            continue;
        };
        if size == 0 || size > MAX_AUTO_FUNC_BYTES {
            let _prev = features.insert(f.id, feat);
            continue;
        }
        let Ok(len) = usize::try_from(size) else {
            let _prev = features.insert(f.id, feat);
            continue;
        };
        let end_off = f.entry.offset.saturating_add(size);

        let mut call_sites: Vec<OrderedCall<'_>> = Vec::new();
        let mut reloc_call_offsets: BTreeSet<usize> = BTreeSet::new();

        // 1. Collect relocations inside `[entry, entry + size)`.
        let r_start = relocs.partition_point(|r| r.addr < f.entry);
        let mut reloc_mask = vec![false; len];
        for reloc in &relocs[r_start..] {
            if reloc.addr.space != f.entry.space || reloc.addr.offset >= end_off {
                break;
            }
            let rel_off = (reloc.addr.offset - f.entry.offset) as usize;
            let rlen = usize::from(reloc.size);
            let capped = if rlen > 0 && rel_off < len {
                let c = rlen.min(len - rel_off);
                feat.mask_rules
                    .push(MaskRule::zero_bytes(&reloc.kind, rel_off, c));
                for slot in &mut reloc_mask[rel_off..rel_off + c] {
                    *slot = true;
                }
                c
            } else {
                0
            };
            let target_sym = reloc
                .target_symbol
                .and_then(|sid| sym_by_id.get(&sid).copied());
            if let Some(target) = reloc.target_addr
                && let Some(&callee_id) = entry_to_id.get(&target)
            {
                let name = id_to_name.get(&callee_id).copied().unwrap_or("");
                call_sites.push(OrderedCall {
                    offset: reloc.addr.offset,
                    callee: Some(callee_id),
                    name,
                });
                reloc_call_offsets.extend(rel_off..rel_off + capped);
            } else if let Some(sym) = target_sym
                && matches!(sym.kind, SymbolKind::Import | SymbolKind::Function)
            {
                let callee = (sym.kind == SymbolKind::Function || sym.addr.offset != 0)
                    .then(|| entry_to_id.get(&sym.addr).copied())
                    .flatten();
                call_sites.push(OrderedCall {
                    offset: reloc.addr.offset,
                    callee,
                    name: sym.name.as_str(),
                });
                reloc_call_offsets.extend(rel_off..rel_off + capped);
            } else {
                let data_addr = reloc.target_addr.or_else(|| {
                    target_sym
                        .filter(|s| s.kind == SymbolKind::Data)
                        .map(|s| s.addr)
                });
                if let Some(addr) = data_addr {
                    if let Some(s) = read_ascii_string_at(view, addr) {
                        let _ins = feat.string_refs.insert(s);
                    } else if feat.constants.len() < MAX_AUTO_CONSTANTS
                        && let Some(val) = read_ro_constant_at(view, addr, &ro_sym_hints)
                    {
                        let _ins = feat.constants.insert(val);
                    }
                }
            }
        }

        // 2. Collect resolved indirect edges originating inside `[entry, entry + size)`.
        let e_start = indirect.partition_point(|(src, _)| *src < f.entry);
        for &(src, dst) in &indirect[e_start..] {
            if src.space != f.entry.space || src.offset >= end_off {
                break;
            }
            if let Some(&callee_id) = entry_to_id.get(&dst) {
                let name = id_to_name.get(&callee_id).copied().unwrap_or("");
                call_sites.push(OrderedCall {
                    offset: src.offset,
                    callee: Some(callee_id),
                    name,
                });
            }
        }

        // 3. Scan raw bytes for direct PC-relative calls to known functions.
        let bytes_opt = view.read_bytes(f.entry, len);
        if let Ok(ref bytes) = bytes_opt {
            scan_direct_calls(
                &CallScanCtx {
                    arch,
                    endian,
                    entry: f.entry,
                    bytes,
                    entry_to_id: &entry_to_id,
                    id_to_name: &id_to_name,
                    reloc_call_offsets: &reloc_call_offsets,
                },
                &mut call_sites,
                &mut feat.mask_rules,
                &mut reloc_mask,
            );
        }

        // 4. Finalize deterministic call-site-ordered callees, callee names, and call_seq_hash.
        call_sites.sort_unstable();
        call_sites.dedup();
        let mut seen_callees: BTreeSet<FuncId> = BTreeSet::new();
        let mut func_callees: Vec<FuncId> = Vec::new();
        let mut seq_names: Vec<&str> = Vec::new();
        for site in &call_sites {
            if let Some(cid) = site.callee
                && seen_callees.insert(cid)
            {
                func_callees.push(cid);
            }
            if !is_placeholder_name(site.name) {
                let _ins = feat.callee_names.insert(site.name.to_string());
                seq_names.push(site.name);
            }
        }
        feat.call_seq_hash = compute_call_seq_hash(&seq_names);
        if !func_callees.is_empty() {
            let _prev = ordered_callees.insert(f.id, func_callees);
        }

        // 5. Build opcode-class BSimVector and SppHash when function bytes are readable.
        if let Ok(ref bytes) = bytes_opt {
            let masked = apply_mask_rules(bytes, &feat.mask_rules);
            let tokens = extract_opcode_tokens(arch, endian, &masked, &reloc_mask);
            let call_names: Vec<&str> = feat.callee_names.iter().map(String::as_str).collect();
            let strings: Vec<&str> = feat.string_refs.iter().map(String::as_str).collect();
            let constants: Vec<u64> = feat.constants.iter().copied().collect();
            let tok_refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
            let vec = BsimVector::from_features(&tok_refs, &call_names, &constants, &strings);
            if !vec.is_zero() {
                feat.bsim = Some(vec);
            }
            let spp = SppHash::from_tokens(&tok_refs);
            if !spp.is_empty() {
                feat.spp = Some(spp);
            }
        }

        let _prev = features.insert(f.id, feat);
    }

    // Populate symmetric caller/callee lists deterministically (preserving call-site order for
    // callees so stage 11 `CallSequence` is independent of `FuncId` numbering).
    for (caller, callees) in &ordered_callees {
        for &callee in callees {
            let _ins = caller_sets.entry(callee).or_default().insert(*caller);
        }
    }
    for (id, feat) in &mut features {
        if let Some(callees) = ordered_callees.remove(id) {
            feat.callees = callees;
        }
        if let Some(callers) = caller_sets.get(id) {
            feat.callers = callers.iter().copied().collect();
        }
    }

    features
}

fn record_ro_sym_hint(view: &ProgramView, sym: &Symbol, hints: &mut FastMap<Address, RoSymHint>) {
    let hint = match sym.kind {
        SymbolKind::Data => {
            let sz = if sym.size > 0 {
                Some(sym.size)
            } else {
                sym.ty
                    .and_then(|tid| view.types().size_of(tid).unwrap_or_default())
            };
            match sz {
                Some(w @ (1 | 2 | 4 | 8)) => Some(RoSymHint::Scalar(w)),
                Some(w) if w > 8 => Some(RoSymHint::Aggregate),
                _ => None,
            }
        }
        SymbolKind::Function | SymbolKind::Import | SymbolKind::Mapping => Some(RoSymHint::NonData),
        SymbolKind::Export | SymbolKind::Label | SymbolKind::Section | SymbolKind::Unknown => None,
    };
    let Some(new_hint) = hint else {
        return;
    };
    match hints.get(&sym.addr).copied() {
        Some(RoSymHint::NonData) => {}
        Some(RoSymHint::Scalar(_)) if matches!(new_hint, RoSymHint::Aggregate) => {}
        _ => {
            let _prev = hints.insert(sym.addr, new_hint);
        }
    }
}

const fn is_informative_constant(val: u64) -> bool {
    val > 0xff && val != u16::MAX as u64 && val != u32::MAX as u64 && val != u64::MAX
}

fn read_ro_constant_at(
    view: &ProgramView,
    addr: Address,
    hints: &FastMap<Address, RoSymHint>,
) -> Option<u64> {
    let perms = view.permissions_at(addr)?;
    if !perms.contains(Perms::READ)
        || perms.contains(Perms::WRITE)
        || perms.contains(Perms::EXECUTE)
    {
        return None;
    }
    let seg = view.segment_at(addr)?;
    let avail = seg.range.end.saturating_sub(addr.offset);
    let width = match hints.get(&addr).copied() {
        Some(RoSymHint::Scalar(w)) => w,
        Some(RoSymHint::Aggregate | RoSymHint::NonData) => return None,
        None if avail >= 8 && addr.offset.is_multiple_of(8) => 8,
        None if avail >= 4 && addr.offset.is_multiple_of(4) => 4,
        None => return None,
    };
    let raw = match width {
        1 => view.read_u8(addr).map(u64::from),
        2 => view.read_u16(addr).map(u64::from),
        4 => view.read_u32(addr).map(u64::from),
        8 => view.read_u64(addr),
        _ => return None,
    };
    let Ok(val) = raw else {
        return None;
    };
    if !is_informative_constant(val) {
        return None;
    }
    if view.segment_at(Address::new(addr.space, val)).is_some() {
        return None;
    }
    Some(val)
}

fn read_ascii_string_at(view: &ProgramView, addr: Address) -> Option<String> {
    let perms = view.permissions_at(addr)?;
    if !perms.contains(Perms::READ) || perms.contains(Perms::EXECUTE) {
        return None;
    }
    let seg = view.segment_at(addr)?;
    let avail = seg.range.end.saturating_sub(addr.offset);
    let read_len = usize::try_from(avail.min(MAX_AUTO_STRING_LEN as u64)).unwrap_or(0);
    if read_len < MIN_AUTO_STRING_LEN {
        return None;
    }
    let Ok(buf) = view.read_bytes(addr, read_len) else {
        return None;
    };
    let nul = buf.iter().position(|&b| b == 0)?;
    if nul < MIN_AUTO_STRING_LEN {
        return None;
    }
    let slice = &buf[..nul];
    if !slice
        .iter()
        .all(|&b| (0x20..=0x7e).contains(&b) || matches!(b, b'\t' | b'\n' | b'\r'))
    {
        return None;
    }
    let Ok(text) = core::str::from_utf8(slice) else {
        return None;
    };
    Some(text.to_string())
}

struct CallScanCtx<'a> {
    arch: ArchId,
    endian: Endianness,
    entry: Address,
    bytes: &'a [u8],
    entry_to_id: &'a FastMap<Address, FuncId>,
    id_to_name: &'a FastMap<FuncId, &'a str>,
    reloc_call_offsets: &'a BTreeSet<usize>,
}

fn push_direct_call<'a>(
    ctx: &CallScanCtx<'a>,
    call_sites: &mut Vec<OrderedCall<'a>>,
    site_off: usize,
    operand_end: usize,
    cid: FuncId,
) {
    if (site_off..operand_end).any(|o| ctx.reloc_call_offsets.contains(&o)) {
        return;
    }
    let name = ctx.id_to_name.get(&cid).copied().unwrap_or("");
    call_sites.push(OrderedCall {
        offset: ctx.entry.offset.wrapping_add(site_off as u64),
        callee: Some(cid),
        name,
    });
}

fn scan_direct_calls<'a>(
    ctx: &CallScanCtx<'a>,
    call_sites: &mut Vec<OrderedCall<'a>>,
    mask_rules: &mut Vec<MaskRule>,
    reloc_mask: &mut [bool],
) {
    let bytes = ctx.bytes;
    let space = ctx.entry.space;
    match ctx.arch {
        ArchId::X86 | ArchId::X86_64 => {
            let mut i = 0usize;
            while i + 5 <= bytes.len() {
                if bytes[i] == 0xe8 && !reloc_mask[i] {
                    let rel = i32::from_le_bytes([
                        bytes[i + 1],
                        bytes[i + 2],
                        bytes[i + 3],
                        bytes[i + 4],
                    ]);
                    let next_pc = ctx.entry.offset.wrapping_add((i + 5) as u64);
                    let mut target = next_pc.wrapping_add(i64::from(rel) as u64);
                    if ctx.arch == ArchId::X86 {
                        target &= u64::from(u32::MAX);
                    }
                    if let Some(&cid) = ctx.entry_to_id.get(&Address::new(space, target)) {
                        push_direct_call(ctx, call_sites, i, i + 5, cid);
                        mask_rules.push(MaskRule::zero_bytes("x86_call_rel32", i + 1, 4));
                        reloc_mask[i + 1..i + 5].fill(true);
                        i += 5;
                        continue;
                    }
                }
                i += 1;
            }
        }
        ArchId::Aarch64 => {
            let mut i = 0usize;
            while i + 4 <= bytes.len() {
                let w = ctx
                    .endian
                    .read_u32([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
                if (w & 0xfc00_0000) == 0x9400_0000 {
                    let disp = ((w << 6) as i32 >> 4) as i64;
                    let pc = ctx.entry.offset.wrapping_add(i as u64);
                    let target = pc.wrapping_add(disp as u64);
                    if let Some(&cid) = ctx.entry_to_id.get(&Address::new(space, target)) {
                        push_direct_call(ctx, call_sites, i, i + 4, cid);
                        if ctx.endian == Endianness::Little {
                            mask_rules.push(MaskRule::zero_bytes("a64_bl_lo", i, 3));
                            mask_rules.push(MaskRule::keep_bits("a64_bl_hi", i + 3, 1, 0xfc));
                        } else {
                            mask_rules.push(MaskRule::keep_bits("a64_bl_hi", i, 1, 0xfc));
                            mask_rules.push(MaskRule::zero_bytes("a64_bl_lo", i + 1, 3));
                        }
                    }
                }
                i += 4;
            }
        }
        ArchId::Arm => {
            let mut i = 0usize;
            while i + 4 <= bytes.len() {
                let w = ctx
                    .endian
                    .read_u32([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
                // `bl <imm24>` (cond != 0xf, bits 27..24 == 0b1011).
                if (w >> 28) != 0xf && (w & 0x0f00_0000) == 0x0b00_0000 {
                    let disp = ((w << 8) as i32 >> 6) as i64;
                    let pc = ctx.entry.offset.wrapping_add(i as u64).wrapping_add(8);
                    let target = pc.wrapping_add(disp as u64) & u64::from(u32::MAX);
                    if let Some(&cid) = ctx.entry_to_id.get(&Address::new(space, target)) {
                        push_direct_call(ctx, call_sites, i, i + 4, cid);
                        if ctx.endian == Endianness::Little {
                            mask_rules.push(MaskRule::zero_bytes("arm_bl_imm24", i, 3));
                        } else {
                            mask_rules.push(MaskRule::zero_bytes("arm_bl_imm24", i + 1, 3));
                        }
                    }
                }
                i += 4;
            }
        }
        ArchId::Riscv32 | ArchId::Riscv64 => {
            let mut i = 0usize;
            while i + 4 <= bytes.len() {
                let w = ctx
                    .endian
                    .read_u32([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
                if (w & 0x0000_0fff) == 0x0000_00ef {
                    let disp = decode_riscv_j_imm(w);
                    let pc = ctx.entry.offset.wrapping_add(i as u64);
                    let mut target = pc.wrapping_add(disp as u64);
                    if ctx.arch == ArchId::Riscv32 {
                        target &= u64::from(u32::MAX);
                    }
                    if let Some(&cid) = ctx.entry_to_id.get(&Address::new(space, target)) {
                        push_direct_call(ctx, call_sites, i, i + 4, cid);
                        if ctx.endian == Endianness::Little {
                            mask_rules.push(MaskRule::keep_bits("rv_jal_lo", i + 1, 1, 0x0f));
                            mask_rules.push(MaskRule::zero_bytes("rv_jal_hi", i + 2, 2));
                        }
                    }
                }
                i += 2;
            }
        }
        ArchId::Thumb | ArchId::Mips32 | ArchId::Mips64 | ArchId::Custom(_) => {}
    }
}

fn decode_riscv_j_imm(w: u32) -> i64 {
    let b20 = (w >> 31) & 1;
    let b10_1 = (w >> 21) & 0x3ff;
    let b11 = (w >> 20) & 1;
    let b19_12 = (w >> 12) & 0xff;
    let raw = (b20 << 20) | (b19_12 << 12) | (b11 << 11) | (b10_1 << 1);
    let signed = ((raw << 11) as i32) >> 11;
    i64::from(signed)
}

pub(crate) fn extract_opcode_tokens(
    arch: ArchId,
    endian: Endianness,
    masked: &[u8],
    reloc_mask: &[bool],
) -> Vec<String> {
    let mut tokens = Vec::new();
    match arch {
        ArchId::Aarch64 => {
            for (idx, chunk) in masked.as_chunks::<4>().0.iter().enumerate() {
                if tokens.len() >= MAX_AUTO_BSIM_TOKENS {
                    break;
                }
                let base = idx * 4;
                if reloc_mask
                    .get(base..base + 4)
                    .is_some_and(|m| m.iter().all(|&x| x))
                {
                    continue;
                }
                let w = endian.read_u32(*chunk);
                let op = (w >> 25) & 0x7f;
                tokens.push(format!("a{op:02x}"));
            }
        }
        ArchId::Arm => {
            for (idx, chunk) in masked.as_chunks::<4>().0.iter().enumerate() {
                if tokens.len() >= MAX_AUTO_BSIM_TOKENS {
                    break;
                }
                let base = idx * 4;
                if reloc_mask
                    .get(base..base + 4)
                    .is_some_and(|m| m.iter().all(|&x| x))
                {
                    continue;
                }
                let w = endian.read_u32(*chunk);
                let op = (w >> 20) & 0xff;
                tokens.push(format!("r{op:02x}"));
            }
        }
        ArchId::Riscv32 | ArchId::Riscv64 => {
            let mut i = 0usize;
            while i + 2 <= masked.len() && tokens.len() < MAX_AUTO_BSIM_TOKENS {
                let b0 = masked[i];
                if (b0 & 0b11) != 0b11 {
                    // 16-bit compressed (RVC) instruction.
                    let h = endian.read_u16([masked[i], masked[i + 1]]);
                    let op = h & 0x3;
                    let f3 = (h >> 13) & 0x7;
                    tokens.push(format!("vc{op}_{f3}"));
                    i += 2;
                } else if i + 4 <= masked.len() {
                    let w =
                        endian.read_u32([masked[i], masked[i + 1], masked[i + 2], masked[i + 3]]);
                    let op = w & 0x7f;
                    let f3 = (w >> 12) & 0x7;
                    tokens.push(format!("v{op:02x}_{f3}"));
                    i += 4;
                } else {
                    break;
                }
            }
        }
        ArchId::Mips32 | ArchId::Mips64 => {
            for chunk in masked.as_chunks::<4>().0 {
                if tokens.len() >= MAX_AUTO_BSIM_TOKENS {
                    break;
                }
                let w = endian.read_u32(*chunk);
                let op = (w >> 26) & 0x3f;
                let sub = if op == 0 { w & 0x3f } else { 0 };
                tokens.push(format!("m{op:02x}_{sub:02x}"));
            }
        }
        ArchId::Thumb => {
            for chunk in masked.as_chunks::<2>().0 {
                if tokens.len() >= MAX_AUTO_BSIM_TOKENS {
                    break;
                }
                let h = endian.read_u16(*chunk);
                let op = (h >> 10) & 0x3f;
                tokens.push(format!("t{op:02x}"));
            }
        }
        ArchId::X86 | ArchId::X86_64 | ArchId::Custom(_) => {
            let mut i = 0usize;
            while i < masked.len() && tokens.len() < MAX_AUTO_BSIM_TOKENS {
                if reloc_mask.get(i).copied().unwrap_or(false) {
                    i += 1;
                    continue;
                }
                let mut b = masked[i];
                if arch == ArchId::X86_64 && (0x40..=0x4f).contains(&b) && i + 1 < masked.len() {
                    i += 1;
                    b = masked[i];
                }
                if b == 0x0f && i + 1 < masked.len() {
                    let b2 = masked[i + 1];
                    tokens.push(format!("x0f{b2:02x}"));
                    i += 2;
                } else {
                    tokens.push(format!("x{b:02x}"));
                    i += 1;
                }
            }
        }
    }
    tokens
}
