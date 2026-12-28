//! Deterministic Function ID (FID) signatures and searchable index.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{Confidence, FuncId, ProgramView};
use serde::{Deserialize, Serialize};

use crate::bsim::BsimDiffOptions;
use crate::bsim_lifted::is_placeholder_name;
use crate::seeders::{LibraryDemarcation, demarcate_library_functions};

const EXACT_BYTES_DOMAIN: &[u8] = b"gndli-loader::fid::bytes::v1\0";
const MNEMONIC_DOMAIN: &[u8] = b"gndli-loader::fid::mnemonics::v1\0";
const CFG_EDGE_DOMAIN: &[u8] = b"gndli-loader::fid::cfg_edges::v1\0";
const MAX_FID_INDEX_FUNC_BYTES: u64 = 1024 * 1024;

/// Rule specifying byte ranges within a normalized instruction stream to zero out before hashing
/// (e.g., PC-relative displacements, absolute addresses, or immediate operands).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MaskRule {
    /// Human-readable rule label (e.g., `"x86_64_disp32"`).
    pub label: String,
    /// Starting byte offset relative to the beginning of the instruction or function stream.
    pub offset: usize,
    /// Number of bytes to mask out (`0` is a no-op).
    pub len: usize,
    /// Bitmask applied with bitwise AND to each masked byte (`0x00` clears the entire byte).
    pub keep_mask: u8,
}

impl MaskRule {
    /// Create a rule that completely clears `len` bytes starting at `offset`.
    #[must_use]
    pub fn zero_bytes(label: impl Into<String>, offset: usize, len: usize) -> Self {
        Self {
            label: label.into(),
            offset,
            len,
            keep_mask: 0x00,
        }
    }

    /// Create a rule that preserves only bits set in `keep_mask` for `len` bytes starting at `offset`.
    #[must_use]
    pub fn keep_bits(label: impl Into<String>, offset: usize, len: usize, keep_mask: u8) -> Self {
        Self {
            label: label.into(),
            offset,
            len,
            keep_mask,
        }
    }

    /// Apply this mask rule in place to `buf`, safely ignoring offsets beyond `buf.len()`.
    pub fn apply(&self, buf: &mut [u8]) {
        if self.len == 0 || self.offset >= buf.len() {
            return;
        }
        let end = self.offset.saturating_add(self.len).min(buf.len());
        for byte in &mut buf[self.offset..end] {
            *byte &= self.keep_mask;
        }
    }
}

/// Apply all `rules` to a copy of `bytes` and return the masked byte buffer.
#[must_use]
pub fn apply_mask_rules(bytes: &[u8], rules: &[MaskRule]) -> Vec<u8> {
    let mut masked = bytes.to_vec();
    for rule in rules {
        rule.apply(&mut masked);
    }
    masked
}

/// Inputs used to construct a [`FunctionSig`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FunctionSigInput<'a> {
    /// Raw or pre-normalized instruction bytes for the function.
    pub bytes: &'a [u8],
    /// Mask rules applied to `bytes` before computing `exact_bytes_hash`.
    pub mask_rules: &'a [MaskRule],
    /// Ordered sequence of instruction mnemonics or opcode-class tags.
    pub mnemonics: &'a [&'a str],
    /// Canonical CFG edge counts (e.g., sorted pairs `(edge_kind_tag, count)`).
    pub cfg_edge_counts: &'a [(u16, u32)],
    /// Number of call instructions / outgoing call targets.
    pub call_target_count: u32,
    /// Number of referenced string literals.
    pub string_ref_count: u32,
}

/// Deterministic fingerprint of a single function combining exact masked bytes and structure.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FunctionSig {
    /// BLAKE3 digest of the normalized/masked function bytes.
    pub exact_bytes_hash: [u8; 32],
    /// Total byte length of the hashed function bytes.
    pub byte_len: u32,
    /// Structural length (instruction count from `mnemonics`, or `0` if only bytes were provided).
    pub structural_len: u32,
    /// BLAKE3 digest of the ordered mnemonic / opcode-class sequence (all zeros if empty).
    pub mnemonic_digest: [u8; 32],
    /// BLAKE3 digest of the sorted CFG edge-count histogram (all zeros if empty).
    pub cfg_edge_digest: [u8; 32],
    /// Number of call sites / outgoing call targets.
    pub call_target_count: u32,
    /// Number of referenced string literals.
    pub string_ref_count: u32,
}

impl FunctionSig {
    /// Build a [`FunctionSig`] from `input`.
    #[must_use]
    pub fn compute(input: &FunctionSigInput<'_>) -> Self {
        let masked = apply_mask_rules(input.bytes, input.mask_rules);
        let exact_bytes_hash = hash_with_domain(EXACT_BYTES_DOMAIN, &masked);
        let mnemonic_digest = hash_mnemonics(input.mnemonics);
        let cfg_edge_digest = hash_cfg_edges(input.cfg_edge_counts);
        let byte_len = u32::try_from(masked.len()).unwrap_or(u32::MAX);
        let structural_len = u32::try_from(input.mnemonics.len()).unwrap_or(u32::MAX);
        Self {
            exact_bytes_hash,
            byte_len,
            structural_len,
            mnemonic_digest,
            cfg_edge_digest,
            call_target_count: input.call_target_count,
            string_ref_count: input.string_ref_count,
        }
    }

    /// Convenience constructor for a bytes-only signature (with optional mask rules).
    #[must_use]
    pub fn from_bytes(bytes: &[u8], mask_rules: &[MaskRule]) -> Self {
        Self::compute(&FunctionSigInput {
            bytes,
            mask_rules,
            ..FunctionSigInput::default()
        })
    }

    /// Return `true` when `mnemonic_digest` was populated from at least one mnemonic.
    #[must_use]
    pub const fn has_mnemonics(&self) -> bool {
        self.structural_len > 0
    }

    /// Return the structural lookup key shared by functions with identical mnemonic sequences,
    /// CFG edge histograms, and structural lengths.
    #[must_use]
    pub const fn structural_key(&self) -> StructuralKey {
        StructuralKey {
            structural_len: self.structural_len,
            mnemonic_digest: self.mnemonic_digest,
            cfg_edge_digest: self.cfg_edge_digest,
        }
    }
}

/// Composite key used for deterministic structural lookup in [`FidIndex`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct StructuralKey {
    /// Instruction / structural element count.
    pub structural_len: u32,
    /// Digest of ordered mnemonics / opcode classes.
    pub mnemonic_digest: [u8; 32],
    /// Digest of sorted CFG edge-count histogram.
    pub cfg_edge_digest: [u8; 32],
}

fn hash_with_domain(domain: &[u8], data: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(domain);
    hasher.update(&(data.len() as u64).to_le_bytes());
    hasher.update(data);
    *hasher.finalize().as_bytes()
}

fn hash_mnemonics(mnemonics: &[&str]) -> [u8; 32] {
    if mnemonics.is_empty() {
        return [0u8; 32];
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update(MNEMONIC_DOMAIN);
    hasher.update(&(mnemonics.len() as u64).to_le_bytes());
    for mnem in mnemonics {
        hasher.update(&(mnem.len() as u32).to_le_bytes());
        hasher.update(mnem.as_bytes());
    }
    *hasher.finalize().as_bytes()
}

fn hash_cfg_edges(edges: &[(u16, u32)]) -> [u8; 32] {
    if edges.is_empty() {
        return [0u8; 32];
    }
    let mut counts: BTreeMap<u16, u64> = BTreeMap::new();
    for &(kind, count) in edges {
        *counts.entry(kind).or_insert(0) += u64::from(count);
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update(CFG_EDGE_DOMAIN);
    hasher.update(&(counts.len() as u64).to_le_bytes());
    for (kind, count) in counts {
        hasher.update(&kind.to_le_bytes());
        hasher.update(&count.to_le_bytes());
    }
    *hasher.finalize().as_bytes()
}

/// Named library/reference entry stored inside a [`FidIndex`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FidEntry {
    /// Canonical function name (e.g., `"memcpy"`).
    pub name: String,
    /// Optional originating library or package name (e.g., `"glibc-2.39"`).
    pub library: Option<String>,
    /// Optional architecture tag (e.g., `"x86_64"`).
    pub arch: Option<String>,
    /// Function signature fingerprint.
    pub sig: FunctionSig,
}

/// How a [`FidMatch`] was produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum FidMatchKind {
    /// Exact match on `exact_bytes_hash` and `byte_len`.
    Exact,
    /// Structural match on mnemonic/CFG digest and structural metadata.
    Structural,
}

/// Single lookup hit returned by [`FidIndex::lookup`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FidMatch {
    /// Matched entry metadata and signature.
    pub entry: FidEntry,
    /// Match classification.
    pub kind: FidMatchKind,
    /// Confidence score in basis points (`0..=10_000`).
    pub confidence: Confidence,
}

/// Deterministic, `serde`-serializable Function ID index backed strictly by `BTreeMap`.
///
/// Serializes as a flat canonically sorted `Vec<FidEntry>` so both binary (`postcard`) and text
/// (`serde_json`) formats roundtrip cleanly without non-string map keys.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(from = "Vec<FidEntry>")]
pub struct FidIndex {
    entries: Vec<FidEntry>,
    by_exact: BTreeMap<(u32, [u8; 32]), Vec<usize>>,
    by_structural: BTreeMap<StructuralKey, Vec<usize>>,
}

impl serde::Serialize for FidIndex {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(&self.entries)
    }
}

impl From<Vec<FidEntry>> for FidIndex {
    fn from(mut entries: Vec<FidEntry>) -> Self {
        entries.sort();
        entries.dedup();
        let mut index = Self::new();
        for entry in entries {
            index.insert_unique(entry);
        }
        index
    }
}

impl FidIndex {
    /// Create an empty [`FidIndex`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
            by_exact: BTreeMap::new(),
            by_structural: BTreeMap::new(),
        }
    }

    /// Build a [`FidIndex`] populated from all named, non-placeholder functions in `view` with
    /// readable bytes (applying relocation zero-masks automatically).
    #[must_use]
    pub fn from_program_view(view: &ProgramView, library: Option<&str>) -> Self {
        let mut index = Self::new();
        let _inserted = index.insert_from_view(view, library);
        index
    }

    /// Insert signatures for all named, non-placeholder functions in `view` (applying relocation
    /// zero-masks automatically) and return the number of newly inserted entries.
    pub fn insert_from_view(&mut self, view: &ProgramView, library: Option<&str>) -> usize {
        let before = self.entries.len();
        let relocs: Vec<_> = view.relocations().collect();
        let mut funcs: Vec<_> = view.functions().collect();
        funcs.sort_by_key(|f| (f.entry, f.id));
        let lib_owned = library.map(str::to_string);
        let arch_owned = Some(view.arch().to_string());

        for func in funcs {
            if is_placeholder_name(&func.name) {
                continue;
            }
            let Some(size) = func
                .size
                .filter(|&s| s > 0 && s <= MAX_FID_INDEX_FUNC_BYTES)
            else {
                continue;
            };
            let Ok(len) = usize::try_from(size) else {
                continue;
            };
            let Ok(bytes) = view.read_bytes(func.entry, len) else {
                continue;
            };
            let mut rules = Vec::new();
            let end_off = func.entry.offset.saturating_add(size);
            let r_start = relocs.partition_point(|r| r.addr < func.entry);
            for reloc in &relocs[r_start..] {
                if reloc.addr.space != func.entry.space || reloc.addr.offset >= end_off {
                    break;
                }
                let rlen = usize::from(reloc.size);
                if rlen > 0 {
                    let rel_off = (reloc.addr.offset - func.entry.offset) as usize;
                    let capped = rlen.min(len.saturating_sub(rel_off));
                    if capped > 0 {
                        rules.push(MaskRule::zero_bytes(&reloc.kind, rel_off, capped));
                    }
                }
            }
            self.insert(FidEntry {
                name: func.name.clone(),
                library: lib_owned.clone(),
                arch: arch_owned.clone(),
                sig: FunctionSig::from_bytes(&bytes, &rules),
            });
        }
        self.entries.len().saturating_sub(before)
    }

    /// Merge all entries from `other` into `self`, deduplicating exact duplicates.
    pub fn merge(&mut self, other: &Self) {
        for entry in &other.entries {
            self.insert(entry.clone());
        }
    }

    /// Construct [`BsimDiffOptions`] wired with `self` as the [`BsimDiffOptions::fid`] index.
    #[must_use]
    pub const fn as_bsim_options(&self) -> BsimDiffOptions<'_> {
        BsimDiffOptions {
            features_a: None,
            features_b: None,
            fid: Some(self),
        }
    }

    /// Demarcate library functions inside `view` using `self` and relocation masks only.
    #[must_use]
    pub fn demarcate_program(
        &self,
        view: &ProgramView,
        min_confidence_bps: u16,
    ) -> LibraryDemarcation {
        let empty: BTreeMap<FuncId, Vec<MaskRule>> = BTreeMap::new();
        demarcate_library_functions(view, self, &empty, min_confidence_bps)
    }

    /// Demarcate library functions inside `view` using `self` plus caller-supplied `masks`.
    #[must_use]
    pub fn demarcate_program_with_masks(
        &self,
        view: &ProgramView,
        masks: &BTreeMap<FuncId, Vec<MaskRule>>,
        min_confidence_bps: u16,
    ) -> LibraryDemarcation {
        demarcate_library_functions(view, self, masks, min_confidence_bps)
    }

    /// Look up all entries whose `exact_bytes_hash` matches `digest` (regardless of byte length).
    #[must_use]
    pub fn lookup_exact_hash(&self, digest: &[u8; 32]) -> Vec<&FidEntry> {
        let mut hits: Vec<&FidEntry> = self
            .entries
            .iter()
            .filter(|entry| &entry.sig.exact_bytes_hash == digest)
            .collect();
        hits.sort();
        hits
    }

    /// Return the number of stored [`FidEntry`] records.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.entries.len()
    }

    /// Return `true` when the index contains no entries.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterate over all entries in insertion/canonical order.
    pub fn entries(&self) -> &[FidEntry] {
        &self.entries
    }

    /// Insert `entry` into the index (ignoring exact duplicates).
    pub fn insert(&mut self, entry: FidEntry) {
        if let Some(bucket) = self
            .by_exact
            .get(&(entry.sig.byte_len, entry.sig.exact_bytes_hash))
            && bucket.iter().any(|&idx| self.entries[idx] == entry)
        {
            return;
        }
        self.insert_unique(entry);
    }

    fn insert_unique(&mut self, entry: FidEntry) {
        let idx = self.entries.len();
        let exact_key = (entry.sig.byte_len, entry.sig.exact_bytes_hash);
        self.by_exact.entry(exact_key).or_default().push(idx);
        if entry.sig.has_mnemonics() {
            self.by_structural
                .entry(entry.sig.structural_key())
                .or_default()
                .push(idx);
        }
        self.entries.push(entry);
    }

    /// Look up all exact byte-hash matches for `query`.
    #[must_use]
    pub fn lookup_exact(&self, query: &FunctionSig) -> Vec<&FidEntry> {
        let Some(indices) = self.by_exact.get(&(query.byte_len, query.exact_bytes_hash)) else {
            return Vec::new();
        };
        let mut hits: Vec<&FidEntry> = indices.iter().map(|&idx| &self.entries[idx]).collect();
        hits.sort();
        hits
    }

    /// Look up all structural matches for `query` (requires `query.has_mnemonics()`).
    #[must_use]
    pub fn lookup_structural(&self, query: &FunctionSig) -> Vec<&FidEntry> {
        if !query.has_mnemonics() {
            return Vec::new();
        }
        let Some(indices) = self.by_structural.get(&query.structural_key()) else {
            return Vec::new();
        };
        let mut hits: Vec<&FidEntry> = indices.iter().map(|&idx| &self.entries[idx]).collect();
        hits.sort();
        hits
    }

    /// Perform exact followed by structural lookup, returning deduplicated ranked matches.
    ///
    /// Exact matches receive `9_800` bps when unique (slightly lower on collisions or very short
    /// stubs); structural matches receive up to `8_500` bps weighted by call/string-ref agreement
    /// and structural length.
    #[must_use]
    pub fn lookup(&self, query: &FunctionSig) -> Vec<FidMatch> {
        let mut out = Vec::new();
        let mut seen: BTreeSet<usize> = BTreeSet::new();

        if let Some(indices) = self.by_exact.get(&(query.byte_len, query.exact_bytes_hash)) {
            let unique = indices.len() == 1;
            let len_penalty = if query.byte_len < 8 {
                2_000u16
            } else if query.byte_len < 16 {
                800u16
            } else {
                0u16
            };
            let collision_penalty = if unique { 0u16 } else { 1_500u16 };
            let bps = 9_800u16
                .saturating_sub(len_penalty)
                .saturating_sub(collision_penalty);
            for &idx in indices {
                if seen.insert(idx) {
                    out.push(FidMatch {
                        entry: self.entries[idx].clone(),
                        kind: FidMatchKind::Exact,
                        confidence: Confidence::new_clamped(bps),
                    });
                }
            }
        }

        if query.has_mnemonics()
            && let Some(indices) = self.by_structural.get(&query.structural_key())
        {
            let collision_penalty = if indices.len() == 1 { 0u16 } else { 1_200u16 };
            for &idx in indices {
                if !seen.insert(idx) {
                    continue;
                }
                let entry = &self.entries[idx];
                let mut bps = 6_500u16;
                if query.structural_len >= 8 {
                    bps = bps.saturating_add(800);
                }
                if entry.sig.call_target_count == query.call_target_count {
                    bps = bps.saturating_add(600);
                }
                if entry.sig.string_ref_count == query.string_ref_count {
                    bps = bps.saturating_add(600);
                }
                bps = bps.saturating_sub(collision_penalty).min(8_500);
                out.push(FidMatch {
                    entry: entry.clone(),
                    kind: FidMatchKind::Structural,
                    confidence: Confidence::new_clamped(bps),
                });
            }
        }

        out.sort_by(|a, b| {
            b.confidence
                .cmp(&a.confidence)
                .then_with(|| a.kind.cmp(&b.kind))
                .then_with(|| a.entry.cmp(&b.entry))
        });
        out
    }
}
