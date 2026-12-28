// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic content-derived RFC 9562 UUIDv8 generation for [`gndli_core::TypeDef`] graphs
//! (handling self-referential and mutually recursive cycles via canonical spanning-tree DFS) and
//! `O((V + E) log V)` Kahn topological sorting using strictly ordered collections.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use gndli_core::{TypeDef, TypeId, TypeStore};
use uuid::Builder;

use crate::vcs::layout_schema::ShardTypeDef;

const TYPE_UID_DOMAIN: &[u8] = b"gndli::type_uid::v1\0";
const TYPE_UID_FALLBACK_DOMAIN: &[u8] = b"gndli::type_uid::id_fallback::v1\0";
const TYPE_UID_DUP_DOMAIN: &[u8] = b"gndli::type_uid::dup::v1\0";

/// Result of [`kahn_topo_order`].
pub(crate) struct TopoOrder<K> {
    /// Nodes ordered so every dependency precedes its dependents.
    pub(crate) ordered: Vec<K>,
    /// Nodes left unresolved due to a cycle or missing (non-pre-resolved) dependency, sorted.
    pub(crate) residual: Vec<K>,
}

/// Deterministic `O((V + E) log V)` Kahn topological sort over `nodes` backed solely by
/// [`BTreeMap`], [`BTreeSet`], and [`VecDeque`].
///
/// Dependencies outside `nodes` are treated as satisfied when `is_pre_resolved` returns `true`,
/// and as unresolvable (keeping the dependent in `residual`) when `false`. Duplicate edges
/// between the same pair are collapsed.
pub(crate) fn kahn_topo_order<K>(
    nodes: &[K],
    deps_of: impl Fn(&K) -> Vec<K>,
    is_pre_resolved: impl Fn(&K) -> bool,
) -> TopoOrder<K>
where
    K: Ord + Clone,
{
    let node_set: BTreeSet<K> = nodes.iter().cloned().collect();
    let mut in_deg: BTreeMap<K, usize> = BTreeMap::new();
    let mut dependents: BTreeMap<K, Vec<K>> = BTreeMap::new();

    for node in &node_set {
        let mut deg = 0usize;
        let mut seen_deps: BTreeSet<K> = BTreeSet::new();
        for dep in deps_of(node) {
            if !seen_deps.insert(dep.clone()) || is_pre_resolved(&dep) {
                continue;
            }
            deg += 1;
            if node_set.contains(&dep) {
                dependents.entry(dep).or_default().push(node.clone());
            }
        }
        let _prev = in_deg.insert(node.clone(), deg);
    }

    let mut queue: VecDeque<K> = in_deg
        .iter()
        .filter(|&(_, &deg)| deg == 0)
        .map(|(k, _)| k.clone())
        .collect();
    let mut ordered = Vec::with_capacity(node_set.len());

    while let Some(cur) = queue.pop_front() {
        ordered.push(cur.clone());
        if let Some(children) = dependents.get(&cur) {
            for nxt in children {
                if let Some(deg) = in_deg.get_mut(nxt) {
                    *deg = deg.saturating_sub(1);
                    if *deg == 0 {
                        queue.push_back(nxt.clone());
                    }
                }
            }
        }
    }

    let residual: Vec<K> = in_deg
        .into_iter()
        .filter(|&(_, deg)| deg > 0)
        .map(|(k, _)| k)
        .collect();

    TopoOrder { ordered, residual }
}

/// Return direct [`TypeId`] dependencies of a non-aggregate [`TypeDef`] (structs, unions, and
/// opaques are pre-declared during two-phase decoding and return empty).
pub(crate) fn non_agg_type_deps(def: &TypeDef) -> Vec<TypeId> {
    match def {
        TypeDef::Pointer { pointee, .. } => vec![*pointee],
        TypeDef::Array { elem, .. } => vec![*elem],
        TypeDef::Typedef { target, .. } => vec![*target],
        TypeDef::FuncProto { ret, params, .. } => {
            let mut out = Vec::with_capacity(params.len() + 1);
            out.push(*ret);
            for p in params {
                out.push(p.ty);
            }
            out
        }
        TypeDef::Void
        | TypeDef::Bool
        | TypeDef::Int { .. }
        | TypeDef::Float { .. }
        | TypeDef::Enum { .. }
        | TypeDef::Struct { .. }
        | TypeDef::Union { .. }
        | TypeDef::Opaque { .. } => Vec::new(),
    }
}

/// Return direct type-UID dependencies of a non-aggregate [`ShardTypeDef`].
pub(crate) fn non_agg_shard_type_deps(def: &ShardTypeDef) -> Vec<&str> {
    match def {
        ShardTypeDef::Pointer { pointee_uid, .. } => vec![pointee_uid.as_str()],
        ShardTypeDef::Array { elem_uid, .. } => vec![elem_uid.as_str()],
        ShardTypeDef::Typedef { target_uid, .. } => vec![target_uid.as_str()],
        ShardTypeDef::FuncProto {
            ret_uid, params, ..
        } => {
            let mut out = Vec::with_capacity(params.len() + 1);
            out.push(ret_uid.as_str());
            for p in params {
                out.push(p.type_uid.as_str());
            }
            out
        }
        ShardTypeDef::Void
        | ShardTypeDef::Bool
        | ShardTypeDef::Int { .. }
        | ShardTypeDef::Float { .. }
        | ShardTypeDef::Enum { .. }
        | ShardTypeDef::Struct { .. }
        | ShardTypeDef::Union { .. }
        | ShardTypeDef::Opaque { .. } => Vec::new(),
    }
}

fn all_type_deps(def: &TypeDef) -> Vec<TypeId> {
    match def {
        TypeDef::Struct { fields, .. } | TypeDef::Union { fields, .. } => {
            fields.iter().map(|f| f.ty).collect()
        }
        other => non_agg_type_deps(other),
    }
}

fn digest_to_uuid_v8(digest: &[u8; 32]) -> String {
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    Builder::from_custom_bytes(bytes).into_uuid().to_string()
}

/// Deterministic RFC 9562 UUIDv8 fallback keyed strictly by numeric `TypeId` when a caller lacks
/// access to the enclosing [`TypeStore`].
pub(crate) fn id_fallback_uid(id: TypeId) -> String {
    let mut h = blake3::Hasher::new();
    let _a = h.update(TYPE_UID_FALLBACK_DOMAIN);
    let _b = h.update(&id.0.to_le_bytes());
    digest_to_uuid_v8(h.finalize().as_bytes())
}

fn disambiguate_uid(base_digest: &[u8; 32], used: &BTreeSet<String>) -> String {
    let first = digest_to_uuid_v8(base_digest);
    if !used.contains(&first) {
        return first;
    }
    let mut salt = 1u64;
    loop {
        let mut h = blake3::Hasher::new();
        let _a = h.update(TYPE_UID_DUP_DOMAIN);
        let _b = h.update(base_digest);
        let _c = h.update(&salt.to_le_bytes());
        let cand = digest_to_uuid_v8(h.finalize().as_bytes());
        if !used.contains(&cand) {
            return cand;
        }
        salt = salt.wrapping_add(1);
    }
}

enum HashStep<'a> {
    Node(TypeId),
    Str(&'a str),
    OptStr(Option<&'a str>),
    U8(u8),
    U32(u32),
    U64(u64),
    I128(i128),
}

fn hash_str(h: &mut blake3::Hasher, s: &str) {
    let _a = h.update(&(s.len() as u64).to_le_bytes());
    let _b = h.update(s.as_bytes());
}

fn hash_type_graph(
    root: TypeId,
    types: &TypeStore,
    closed: &BTreeMap<TypeId, [u8; 32]>,
) -> [u8; 32] {
    if let Some(&digest) = closed.get(&root) {
        return digest;
    }
    let mut h = blake3::Hasher::new();
    let _d = h.update(TYPE_UID_DOMAIN);
    let mut seen: BTreeMap<TypeId, u32> = BTreeMap::new();
    let mut stack = vec![HashStep::Node(root)];

    while let Some(step) = stack.pop() {
        match step {
            HashStep::Str(s) => hash_str(&mut h, s),
            HashStep::OptStr(Some(s)) => {
                let _t = h.update(&[1]);
                hash_str(&mut h, s);
            }
            HashStep::OptStr(None) => {
                let _t = h.update(&[0]);
            }
            HashStep::U8(v) => {
                let _t = h.update(&[v]);
            }
            HashStep::U32(v) => {
                let _t = h.update(&v.to_le_bytes());
            }
            HashStep::U64(v) => {
                let _t = h.update(&v.to_le_bytes());
            }
            HashStep::I128(v) => {
                let _t = h.update(&v.to_le_bytes());
            }
            HashStep::Node(cur) => {
                if let Some(d) = closed.get(&cur) {
                    let _t = h.update(&[0x02]);
                    let _b = h.update(d);
                    continue;
                }
                if let Some(&ord) = seen.get(&cur) {
                    let _t = h.update(&[0x00]);
                    let _b = h.update(&ord.to_le_bytes());
                    continue;
                }
                let ord = u32::try_from(seen.len()).unwrap_or(u32::MAX);
                let _ins = seen.insert(cur, ord);
                let _t = h.update(&[0x01]);
                let Some(def) = types.get(cur) else {
                    let _m = h.update(&[0x03]);
                    let _id = h.update(&cur.0.to_le_bytes());
                    continue;
                };
                push_type_def_steps(def, &mut stack);
            }
        }
    }
    *h.finalize().as_bytes()
}

fn push_type_def_steps<'a>(def: &'a TypeDef, stack: &mut Vec<HashStep<'a>>) {
    let start = stack.len();
    match def {
        TypeDef::Void => stack.push(HashStep::U8(1)),
        TypeDef::Bool => stack.push(HashStep::U8(2)),
        TypeDef::Int { bits, signed } => {
            stack.push(HashStep::U8(3));
            stack.push(HashStep::U32(*bits));
            stack.push(HashStep::U8(u8::from(*signed)));
        }
        TypeDef::Float { bits } => {
            stack.push(HashStep::U8(4));
            stack.push(HashStep::U32(*bits));
        }
        TypeDef::Pointer { pointee, size } => {
            stack.push(HashStep::U8(5));
            stack.push(HashStep::U32(*size));
            stack.push(HashStep::Node(*pointee));
        }
        TypeDef::Array { elem, len } => {
            stack.push(HashStep::U8(6));
            stack.push(HashStep::U64(*len));
            stack.push(HashStep::Node(*elem));
        }
        TypeDef::Struct {
            name,
            fields,
            size,
            align,
            is_packed,
        } => {
            stack.push(HashStep::U8(7));
            stack.push(HashStep::Str(name.as_str()));
            stack.push(HashStep::U64(*size));
            stack.push(HashStep::U32(*align));
            stack.push(HashStep::U8(u8::from(*is_packed)));
            stack.push(HashStep::U64(fields.len() as u64));
            for f in fields {
                stack.push(HashStep::Str(f.name.as_str()));
                stack.push(HashStep::U64(f.offset));
                stack.push(HashStep::Node(f.ty));
            }
        }
        TypeDef::Union {
            name,
            fields,
            size,
            align,
        } => {
            stack.push(HashStep::U8(8));
            stack.push(HashStep::Str(name.as_str()));
            stack.push(HashStep::U64(*size));
            stack.push(HashStep::U32(*align));
            stack.push(HashStep::U64(fields.len() as u64));
            for f in fields {
                stack.push(HashStep::Str(f.name.as_str()));
                stack.push(HashStep::U64(f.offset));
                stack.push(HashStep::Node(f.ty));
            }
        }
        TypeDef::Enum {
            name,
            repr_bits,
            signed,
            variants,
        } => {
            stack.push(HashStep::U8(9));
            stack.push(HashStep::Str(name.as_str()));
            stack.push(HashStep::U32(*repr_bits));
            stack.push(HashStep::U8(u8::from(*signed)));
            stack.push(HashStep::U64(variants.len() as u64));
            for (vname, val) in variants {
                stack.push(HashStep::Str(vname.as_str()));
                stack.push(HashStep::I128(*val));
            }
        }
        TypeDef::FuncProto {
            ret,
            params,
            variadic,
            calling_conv,
        } => {
            stack.push(HashStep::U8(10));
            stack.push(HashStep::Node(*ret));
            stack.push(HashStep::U64(params.len() as u64));
            for p in params {
                stack.push(HashStep::OptStr(p.name.as_deref()));
                stack.push(HashStep::Node(p.ty));
            }
            stack.push(HashStep::U8(u8::from(*variadic)));
            stack.push(HashStep::OptStr(calling_conv.as_deref()));
        }
        TypeDef::Typedef { name, target } => {
            stack.push(HashStep::U8(11));
            stack.push(HashStep::Str(name.as_str()));
            stack.push(HashStep::Node(*target));
        }
        TypeDef::Opaque { name } => {
            stack.push(HashStep::U8(12));
            stack.push(HashStep::Str(name.as_str()));
        }
    }
    stack[start..].reverse();
}

fn compute_closed_digests(types: &TypeStore) -> BTreeMap<TypeId, [u8; 32]> {
    let nodes: Vec<TypeId> = types.iter().map(|(id, _)| id).collect();
    let order = kahn_topo_order(
        &nodes,
        |&id| types.get(id).map_or_else(Vec::new, all_type_deps),
        |dep| !types.contains(*dep),
    );
    let mut closed = BTreeMap::new();
    for id in order.ordered {
        let digest = hash_type_graph(id, types, &closed);
        let _prev = closed.insert(id, digest);
    }
    closed
}

/// Compute the deterministic RFC 9562 UUIDv8 string for `id` inside `types` without mutating any
/// map (falls back to [`id_fallback_uid`] if `id` is absent from `types`).
pub(crate) fn compute_content_uid(id: TypeId, types: &TypeStore) -> String {
    if !types.contains(id) {
        return id_fallback_uid(id);
    }
    let closed = compute_closed_digests(types);
    let digest = hash_type_graph(id, types, &closed);
    digest_to_uuid_v8(&digest)
}

/// Return the existing UID for `id`, or assign a collision-free deterministic RFC 9562 UUIDv8
/// derived from `id`'s canonical representation inside `types`.
pub(crate) fn assign_single_uid(
    id_to_uid: &mut BTreeMap<String, String>,
    id: TypeId,
    types: &TypeStore,
) -> String {
    let key = id.0.to_string();
    if let Some(existing) = id_to_uid.get(&key) {
        return existing.clone();
    }
    let used: BTreeSet<String> = id_to_uid.values().cloned().collect();
    let uid = if types.contains(id) {
        let closed = compute_closed_digests(types);
        let digest = hash_type_graph(id, types, &closed);
        disambiguate_uid(&digest, &used)
    } else {
        let fallback = id_fallback_uid(id);
        if !used.contains(&fallback) {
            fallback
        } else {
            let mut h = blake3::Hasher::new();
            let _a = h.update(TYPE_UID_FALLBACK_DOMAIN);
            let _b = h.update(&id.0.to_le_bytes());
            disambiguate_uid(h.finalize().as_bytes(), &used)
        }
    };
    let _prev = id_to_uid.insert(key, uid.clone());
    uid
}

/// Prune inactive entries from `id_to_uid` and assign deterministic collision-free RFC 9562
/// UUIDv8s for every unmapped `TypeId` in `types` (sharing one acyclic digest pass).
pub(crate) fn assign_all_uids(id_to_uid: &mut BTreeMap<String, String>, types: &TypeStore) {
    let mut active_ids = BTreeSet::new();
    let mut missing = Vec::new();
    for (id, _def) in types.iter() {
        let key = id.0.to_string();
        if !id_to_uid.contains_key(&key) {
            missing.push(id);
        }
        let _ins = active_ids.insert(key);
    }
    id_to_uid.retain(|k, _| active_ids.contains(k));
    if missing.is_empty() {
        return;
    }
    let closed = compute_closed_digests(types);
    let mut used: BTreeSet<String> = id_to_uid.values().cloned().collect();
    for id in missing {
        let digest = hash_type_graph(id, types, &closed);
        let uid = disambiguate_uid(&digest, &used);
        let _ins = used.insert(uid.clone());
        let _prev = id_to_uid.insert(id.0.to_string(), uid);
    }
}
