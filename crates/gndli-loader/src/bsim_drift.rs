//! Cross-architecture [`BsimVector`] feature histogram and [`StructDriftAnalyzer`].

use std::collections::BTreeSet;

use gndli_core::{
    FastMap, FastSet, FieldDef, TypeDef, TypeId, TypeStore, new_fast_map, new_fast_set,
};
use serde::{Deserialize, Serialize};

/// Number of fixed hash-bucket dimensions in a [`BsimVector`] feature histogram.
pub const BSIM_DIMS: usize = 64;

/// Fixed-dimension hashed cross-architecture feature histogram for a single function.
///
/// Buckets `0..16` accumulate normalized P-Code/mnemonic class unigrams; `16..32` accumulate
/// opcode bigrams; `32..48` accumulate call-target/string-ref/immediate shingles; `48..64`
/// accumulate structural CFG and mnemonic trigrams.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BsimVector {
    /// Non-negative signed feature weights across [`BSIM_DIMS`] buckets.
    pub bins: Vec<u32>,
}

impl Default for BsimVector {
    fn default() -> Self {
        Self::zero()
    }
}

impl BsimVector {
    /// Return an all-zero [`BsimVector`].
    #[must_use]
    pub fn zero() -> Self {
        Self {
            bins: vec![0u32; BSIM_DIMS],
        }
    }

    /// Build a [`BsimVector`] from normalized P-Code/mnemonic tokens, call target names/tags,
    /// scalar constants, and optional string literals.
    #[must_use]
    pub fn from_features(
        mnemonics: &[&str],
        calls: &[&str],
        constants: &[u64],
        strings: &[&str],
    ) -> Self {
        let mut bins = vec![0u32; BSIM_DIMS];
        let bump = |bins: &mut [u32], bucket: usize, weight: u32| {
            bins[bucket] = bins[bucket].saturating_add(weight);
        };

        // 0..16: opcode/mnemonic unigrams (normalized to lowercase ASCII).
        let norm: Vec<String> = mnemonics.iter().map(|m| m.to_ascii_lowercase()).collect();
        for tok in &norm {
            let h = fnv1a_64(b"u:", tok.as_bytes());
            bump(&mut bins, (h as usize) % 16, 2);
        }

        // 16..32: opcode bigrams.
        for pair in norm.windows(2) {
            let mut h = fnv1a_64(b"b:", pair[0].as_bytes());
            h = fnv1a_64_mix(h, b":");
            h = fnv1a_64_mix(h, pair[1].as_bytes());
            bump(&mut bins, 16 + (h as usize) % 16, 3);
        }

        // 32..48: calls, constants (ignoring trivial 0/1/-1), and string refs.
        for &call in calls {
            let h = fnv1a_64(b"c:", call.as_bytes());
            bump(&mut bins, 32 + (h as usize) % 16, 4);
        }
        for &val in constants {
            if val <= 1 || val == u64::MAX {
                continue;
            }
            let h = fnv1a_64(b"k:", &val.to_le_bytes());
            bump(&mut bins, 32 + (h as usize) % 16, 3);
        }
        for &s in strings {
            if s.is_empty() {
                continue;
            }
            let h = fnv1a_64(b"s:", s.as_bytes());
            bump(&mut bins, 32 + (h as usize) % 16, 5);
        }

        // 48..64: opcode trigrams + bucketed length descriptor.
        for tri in norm.windows(3) {
            let mut h = fnv1a_64(b"t:", tri[0].as_bytes());
            h = fnv1a_64_mix(h, b":");
            h = fnv1a_64_mix(h, tri[1].as_bytes());
            h = fnv1a_64_mix(h, b":");
            h = fnv1a_64_mix(h, tri[2].as_bytes());
            bump(&mut bins, 48 + (h as usize) % 16, 3);
        }
        if !norm.is_empty() {
            let log_len = (usize::BITS - norm.len().leading_zeros()) as usize;
            bump(&mut bins, 48 + (log_len % 16), 2);
        }

        Self { bins }
    }

    /// Return `true` when all histogram bins are zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.bins.iter().all(|&v| v == 0)
    }

    /// Compute the deterministic integer-scaled cosine similarity in basis points (`0..=10_000`).
    ///
    /// Returns `0` when either vector is all-zero.
    #[must_use]
    pub fn cosine_bps(&self, other: &Self) -> u16 {
        let len = self.bins.len().min(other.bins.len());
        let mut dot = 0u128;
        let mut norm_a = 0u128;
        let mut norm_b = 0u128;
        for i in 0..len {
            let a = u128::from(self.bins[i]);
            let b = u128::from(other.bins[i]);
            dot = dot.saturating_add(a * b);
            norm_a = norm_a.saturating_add(a * a);
            norm_b = norm_b.saturating_add(b * b);
        }
        if dot == 0 || norm_a == 0 || norm_b == 0 {
            return 0;
        }
        let denom_sq = norm_a.saturating_mul(norm_b);
        let denom = isqrt_u128(denom_sq);
        if denom == 0 {
            return 0;
        }
        let scaled = dot.saturating_mul(10_000) / denom;
        u16::try_from(scaled.min(10_000)).unwrap_or(10_000)
    }
}

fn fnv1a_64(domain: &[u8], data: &[u8]) -> u64 {
    let h = fnv1a_64_mix(0xcbf2_9ce4_8422_2325, domain);
    fnv1a_64_mix(h, data)
}

fn fnv1a_64_mix(mut hash: u64, data: &[u8]) -> u64 {
    for &b in data {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = 1u128 << (128 - n.leading_zeros()).div_ceil(2);
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

// ---------------------------------------------------------------------------
// StructDriftAnalyzer
// ---------------------------------------------------------------------------

/// Classification of layout changes between two [`TypeDef::Struct`] definitions.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StructDrift {
    /// Identical field names, offsets, and total size.
    Invariant,
    /// Existing fields kept their exact offsets and names; new fields were appended at the end.
    Extended {
        /// Names (or offset labels) of newly appended fields.
        added_fields: Vec<String>,
    },
    /// A contiguous suffix of fields shifted by a uniform non-zero byte delta starting at `pivot_offset`.
    LayoutShifted {
        /// Byte offset in `old_type` where the uniform shift begins.
        pivot_offset: u64,
        /// Signed byte delta applied to every shifted field (`new_offset - old_offset`).
        delta_bytes: i64,
        /// Names of fields that moved by `delta_bytes`.
        shifted_fields: Vec<String>,
    },
    /// Non-uniform structural or type modification (or non-struct input).
    Changed {
        /// Concise deterministic summary of the difference.
        summary: String,
    },
}

/// Analyzer comparing two [`TypeDef`] definitions for ABI/layout drift across binary versions.
pub struct StructDriftAnalyzer;

impl StructDriftAnalyzer {
    /// Compare `old_type` against `new_type` and classify their layout drift.
    #[must_use]
    pub fn compare(old_type: &TypeDef, new_type: &TypeDef) -> StructDrift {
        let (
            TypeDef::Struct {
                fields: old_fields,
                size: old_size,
                ..
            },
            TypeDef::Struct {
                fields: new_fields,
                size: new_size,
                ..
            },
        ) = (old_type, new_type)
        else {
            if old_type == new_type {
                return StructDrift::Invariant;
            }
            return StructDrift::Changed {
                summary: "non-struct type definitions differ".to_string(),
            };
        };

        let mut old_sorted: Vec<&FieldDef> = old_fields.iter().collect();
        let mut new_sorted: Vec<&FieldDef> = new_fields.iter().collect();
        old_sorted.sort_by_key(|f| (f.offset, f.name.as_str()));
        new_sorted.sort_by_key(|f| (f.offset, f.name.as_str()));

        let same_field_sig = |a: &FieldDef, b: &FieldDef| a.name == b.name && a.ty == b.ty;

        // Check exact prefix match by (offset, name, ty).
        let mut prefix = 0usize;
        while prefix < old_sorted.len()
            && prefix < new_sorted.len()
            && old_sorted[prefix].offset == new_sorted[prefix].offset
            && same_field_sig(old_sorted[prefix], new_sorted[prefix])
        {
            prefix += 1;
        }

        if prefix == old_sorted.len() && prefix == new_sorted.len() {
            if old_size == new_size {
                return StructDrift::Invariant;
            }
            return StructDrift::Changed {
                summary: format!(
                    "struct size changed from {old_size} to {new_size} bytes with identical fields"
                ),
            };
        }

        // Append-only extension: all old fields intact at identical offsets, new fields follow.
        if prefix == old_sorted.len() && new_sorted.len() > old_sorted.len() {
            let added_fields: Vec<String> = new_sorted[prefix..]
                .iter()
                .map(|f| {
                    if f.name.is_empty() {
                        format!("field_{:#x}", f.offset)
                    } else {
                        f.name.clone()
                    }
                })
                .collect();
            return StructDrift::Extended { added_fields };
        }

        // Uniform suffix shift: match remaining named fields by name + type and check constant delta.
        let new_by_name: FastMap<&str, &FieldDef> = new_sorted[prefix..]
            .iter()
            .filter(|f| !f.name.is_empty())
            .map(|&f| (f.name.as_str(), f))
            .collect();
        let mut shifted_fields = Vec::new();
        let mut pivot_offset: Option<u64> = None;
        let mut delta: Option<i64> = None;
        let mut uniform = true;

        for &of in &old_sorted[prefix..] {
            if of.name.is_empty() {
                continue;
            }
            let Some(&nf) = new_by_name.get(of.name.as_str()) else {
                continue;
            };
            if of.ty != nf.ty {
                uniform = false;
                break;
            }
            let d = (nf.offset as i128) - (of.offset as i128);
            let Ok(d64) = i64::try_from(d) else {
                uniform = false;
                break;
            };
            if d64 == 0 {
                continue;
            }
            match delta {
                None => {
                    delta = Some(d64);
                    pivot_offset = Some(of.offset);
                    shifted_fields.push(of.name.clone());
                }
                Some(prev) if prev == d64 => {
                    shifted_fields.push(of.name.clone());
                }
                Some(_) => {
                    uniform = false;
                    break;
                }
            }
        }

        if uniform
            && let (Some(pivot), Some(delta_bytes)) = (pivot_offset, delta)
            && !shifted_fields.is_empty()
        {
            return StructDrift::LayoutShifted {
                pivot_offset: pivot,
                delta_bytes,
                shifted_fields,
            };
        }

        StructDrift::Changed {
            summary: format!(
                "old={} fields ({old_size} B), new={} fields ({new_size} B); {} leading field(s) unchanged",
                old_sorted.len(),
                new_sorted.len(),
                prefix
            ),
        }
    }

    /// Compare `old_id` (in `old_store`) against `new_id` (in `new_store`), normalizing
    /// referenced [`TypeId`]s structurally so differing ID numbering across snapshots never
    /// triggers spurious drift reports. Handles recursive pointer cycles safely.
    #[must_use]
    pub fn compare_in_stores(
        old_store: &TypeStore,
        old_id: TypeId,
        new_store: &TypeStore,
        new_id: TypeId,
    ) -> StructDrift {
        let (Some(old_def), Some(new_def)) = (old_store.get(old_id), new_store.get(new_id)) else {
            return StructDrift::Changed {
                summary: "one or both type identifiers are missing from their store".to_string(),
            };
        };
        if !matches!(old_def, TypeDef::Struct { .. }) || !matches!(new_def, TypeDef::Struct { .. })
        {
            return if types_structurally_equal(old_store, old_id, new_store, new_id) {
                StructDrift::Invariant
            } else {
                StructDrift::Changed {
                    summary: "non-struct type definitions differ".to_string(),
                }
            };
        }
        let mut canon = CanonicalTypeIds::default();
        let (Some(old_norm), Some(new_norm)) = (
            normalize_top_def(old_store, 0, old_id, old_def, &mut canon),
            normalize_top_def(new_store, 1, new_id, new_def, &mut canon),
        ) else {
            return StructDrift::Changed {
                summary: "type canonicalization depth or visit budget exceeded".to_string(),
            };
        };
        Self::compare(&old_norm, &new_norm)
    }
}

/// Return `true` when `id_a` in `store_a` and `id_b` in `store_b` denote structurally equivalent
/// type definitions (ignoring differing [`TypeId`] numbering; safe on recursive aggregates).
#[must_use]
pub fn types_structurally_equal(
    store_a: &TypeStore,
    id_a: TypeId,
    store_b: &TypeStore,
    id_b: TypeId,
) -> bool {
    let mut canon = CanonicalTypeIds::default();
    let da = canon.canonical_digest_root(store_a, 0, id_a);
    let db = canon.canonical_digest_root(store_b, 1, id_b);
    match (da, db) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

/// Return `true` when optional type identifiers `a` and `b` are either both `None` or both
/// `Some` and structurally equivalent across `store_a` and `store_b`.
#[must_use]
pub fn types_optionally_equal(
    store_a: &TypeStore,
    id_a: Option<TypeId>,
    store_b: &TypeStore,
    id_b: Option<TypeId>,
) -> bool {
    match (id_a, id_b) {
        (None, None) => true,
        (Some(a), Some(b)) => types_structurally_equal(store_a, a, store_b, b),
        (Some(_), None) | (None, Some(_)) => false,
    }
}

/// Compute a deterministic structural canonical digest map for all types in `store` (ignoring
/// [`TypeId`] numbering; cycle-safe and bounded against exponential diamond DAGs).
#[must_use]
pub(crate) fn canonical_type_digests(store: &TypeStore) -> FastMap<TypeId, [u8; 32]> {
    let mut canon = CanonicalTypeIds::default();
    let mut out = new_fast_map();
    for (id, _def) in store.iter() {
        canon.visits = 0;
        if let Some(digest) = canon.canonical_digest_root(store, 0, id) {
            let _prev = out.insert(id, digest);
        }
    }
    out
}

/// Collect all non-empty named `TypeDef::Struct` names transitively reachable from `root`
/// inside `store` (cycle-safe).
#[must_use]
pub(crate) fn referenced_struct_names(store: &TypeStore, root: TypeId) -> BTreeSet<String> {
    let mut visited = new_fast_set();
    let mut names = BTreeSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        let Some(def) = store.get(id) else {
            continue;
        };
        if let TypeDef::Struct { name, .. } | TypeDef::Opaque { name } = def
            && !name.is_empty()
        {
            let _inserted = names.insert(name.clone());
        }
        for dep in TypeStore::referenced_ids(def) {
            stack.push(dep);
        }
    }
    names
}

const MAX_CANON_DEPTH: usize = 256;
const MAX_CANON_VISITS: usize = 100_000;

#[derive(Default)]
struct CanonicalTypeIds {
    next_id: u64,
    keys: FastMap<[u8; 32], TypeId>,
    memo: FastMap<(u8, TypeId), [u8; 32]>,
    visits: usize,
}

impl CanonicalTypeIds {
    fn intern_hash(&mut self, digest: [u8; 32]) -> TypeId {
        if let Some(&id) = self.keys.get(&digest) {
            return id;
        }
        self.next_id = self.next_id.saturating_add(1);
        let id = TypeId(self.next_id);
        let _prev = self.keys.insert(digest, id);
        id
    }

    fn canonical_digest_root(
        &mut self,
        store: &TypeStore,
        store_tag: u8,
        id: TypeId,
    ) -> Option<[u8; 32]> {
        let mut visiting = new_fast_set();
        self.canonical_digest(store, store_tag, id, &mut visiting)
            .map(|(digest, _hit_cycle)| digest)
    }

    fn canonical_digest(
        &mut self,
        store: &TypeStore,
        store_tag: u8,
        id: TypeId,
        visiting: &mut FastSet<TypeId>,
    ) -> Option<([u8; 32], bool)> {
        let def = store.get(id)?;
        if visiting.contains(&id) {
            let mut h = blake3::Hasher::new();
            let _h = h.update(b"gndli::canon::cycle\0");
            match def {
                TypeDef::Struct { name, .. } => {
                    let _h = h.update(b"s:");
                    let _h = h.update(name.as_bytes());
                }
                TypeDef::Union { name, .. } => {
                    let _h = h.update(b"u:");
                    let _h = h.update(name.as_bytes());
                }
                TypeDef::Typedef { name, .. } => {
                    let _h = h.update(b"t:");
                    let _h = h.update(name.as_bytes());
                }
                _ => {
                    let _h = h.update(b"o");
                }
            }
            return Some((*h.finalize().as_bytes(), true));
        }
        if let Some(&cached) = self.memo.get(&(store_tag, id)) {
            return Some((cached, false));
        }
        if visiting.len() >= MAX_CANON_DEPTH || self.visits >= MAX_CANON_VISITS {
            return None;
        }
        self.visits += 1;
        let _ins = visiting.insert(id);

        let mut hit_cycle = false;
        let mut h = blake3::Hasher::new();
        let _h = h.update(b"gndli::canon::type\0");
        match def {
            TypeDef::Void => {
                let _h = h.update(&[0]);
            }
            TypeDef::Bool => {
                let _h = h.update(&[1]);
            }
            TypeDef::Int { bits, signed } => {
                let _h = h.update(&[2, u8::from(*signed)]);
                let _h = h.update(&bits.to_le_bytes());
            }
            TypeDef::Float { bits } => {
                let _h = h.update(&[3]);
                let _h = h.update(&bits.to_le_bytes());
            }
            TypeDef::Pointer { pointee, size } => {
                let (p, cyc) = self.canonical_digest(store, store_tag, *pointee, visiting)?;
                hit_cycle |= cyc;
                let _h = h.update(&[4]);
                let _h = h.update(&size.to_le_bytes());
                let _h = h.update(&p);
            }
            TypeDef::Array { elem, len } => {
                let (e, cyc) = self.canonical_digest(store, store_tag, *elem, visiting)?;
                hit_cycle |= cyc;
                let _h = h.update(&[5]);
                let _h = h.update(&len.to_le_bytes());
                let _h = h.update(&e);
            }
            TypeDef::Struct {
                name,
                fields,
                size,
                align,
                is_packed,
            } => {
                let _h = h.update(&[6, u8::from(*is_packed)]);
                let _h = h.update(&(name.len() as u64).to_le_bytes());
                let _h = h.update(name.as_bytes());
                let _h = h.update(&size.to_le_bytes());
                let _h = h.update(&align.to_le_bytes());
                let _h = h.update(&(fields.len() as u64).to_le_bytes());
                for f in fields {
                    let (ft, cyc) = self.canonical_digest(store, store_tag, f.ty, visiting)?;
                    hit_cycle |= cyc;
                    let _h = h.update(&(f.name.len() as u64).to_le_bytes());
                    let _h = h.update(f.name.as_bytes());
                    let _h = h.update(&f.offset.to_le_bytes());
                    let _h = h.update(&ft);
                }
            }
            TypeDef::Union {
                name,
                fields,
                size,
                align,
            } => {
                let _h = h.update(&[7]);
                let _h = h.update(&(name.len() as u64).to_le_bytes());
                let _h = h.update(name.as_bytes());
                let _h = h.update(&size.to_le_bytes());
                let _h = h.update(&align.to_le_bytes());
                let _h = h.update(&(fields.len() as u64).to_le_bytes());
                for f in fields {
                    let (ft, cyc) = self.canonical_digest(store, store_tag, f.ty, visiting)?;
                    hit_cycle |= cyc;
                    let _h = h.update(&(f.name.len() as u64).to_le_bytes());
                    let _h = h.update(f.name.as_bytes());
                    let _h = h.update(&f.offset.to_le_bytes());
                    let _h = h.update(&ft);
                }
            }
            TypeDef::Enum {
                name,
                repr_bits,
                signed,
                variants,
            } => {
                let _h = h.update(&[8, u8::from(*signed)]);
                let _h = h.update(&(name.len() as u64).to_le_bytes());
                let _h = h.update(name.as_bytes());
                let _h = h.update(&repr_bits.to_le_bytes());
                let _h = h.update(&(variants.len() as u64).to_le_bytes());
                for (vname, val) in variants {
                    let _h = h.update(&(vname.len() as u64).to_le_bytes());
                    let _h = h.update(vname.as_bytes());
                    let _h = h.update(&val.to_le_bytes());
                }
            }
            TypeDef::FuncProto {
                ret,
                params,
                variadic,
                calling_conv,
            } => {
                let (r, cyc) = self.canonical_digest(store, store_tag, *ret, visiting)?;
                hit_cycle |= cyc;
                let _h = h.update(&[9, u8::from(*variadic)]);
                let _h = h.update(&r);
                if let Some(cc) = calling_conv {
                    let _h = h.update(&[1]);
                    let _h = h.update(&(cc.len() as u64).to_le_bytes());
                    let _h = h.update(cc.as_bytes());
                } else {
                    let _h = h.update(&[0]);
                }
                let _h = h.update(&(params.len() as u64).to_le_bytes());
                for p in params {
                    let (pt, pcyc) = self.canonical_digest(store, store_tag, p.ty, visiting)?;
                    hit_cycle |= pcyc;
                    let _h = h.update(&pt);
                }
            }
            TypeDef::Typedef { name, target } => {
                let (t, cyc) = self.canonical_digest(store, store_tag, *target, visiting)?;
                hit_cycle |= cyc;
                let _h = h.update(&[10]);
                let _h = h.update(&(name.len() as u64).to_le_bytes());
                let _h = h.update(name.as_bytes());
                let _h = h.update(&t);
            }
            TypeDef::Opaque { name } => {
                let _h = h.update(&[11]);
                let _h = h.update(&(name.len() as u64).to_le_bytes());
                let _h = h.update(name.as_bytes());
            }
        }
        let _removed = visiting.remove(&id);
        let digest = *h.finalize().as_bytes();
        // Memoize strictly cycle-free subtrees so mutually recursive `A <-> B` digests never
        // depend on traversal order across roots while preserving O(V + E) DAG memoization.
        if !hit_cycle {
            let _cached = self.memo.insert((store_tag, id), digest);
        }
        Some((digest, hit_cycle))
    }
}

fn normalize_top_def(
    store: &TypeStore,
    store_tag: u8,
    top_id: TypeId,
    def: &TypeDef,
    canon: &mut CanonicalTypeIds,
) -> Option<TypeDef> {
    match def {
        TypeDef::Struct {
            name,
            fields,
            size,
            align,
            is_packed,
        } => {
            let mut norm_fields = Vec::with_capacity(fields.len());
            for f in fields {
                let mut visiting = new_fast_set();
                let _ins = visiting.insert(top_id);
                let (digest, _cyc) =
                    canon.canonical_digest(store, store_tag, f.ty, &mut visiting)?;
                let ty = canon.intern_hash(digest);
                norm_fields.push(FieldDef {
                    name: f.name.clone(),
                    offset: f.offset,
                    ty,
                });
            }
            Some(TypeDef::Struct {
                name: name.clone(),
                fields: norm_fields,
                size: *size,
                align: *align,
                is_packed: *is_packed,
            })
        }
        other => Some(other.clone()),
    }
}
