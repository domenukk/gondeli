//! Semantic 3-way TOML shard merge driver (comparing `Provenance` kind rank first, then
//! `Confidence`; retaining first-class typed [`SemanticConflict`] records on all equal-rank ties
//! rather than performing silent timestamp last-write-wins).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::AgentError;
use crate::vcs::layout::{ShardTree, parse_shard_toml, render_shard_toml};
use crate::vcs::{MAX_SHARD_BYTES, atomic_write_file, hex32, read_file_bounded, vcs_err};

/// Semantic category of a [`SemanticConflict`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConflictKind {
    /// Both sides added the same key with differing values.
    AddAdd,
    /// Both sides modified the same key to differing values.
    ModifyModify,
    /// One side modified the key while the other deleted it.
    ModifyDelete,
    /// Conflicting edit to a whole non-shard file (e.g., `soc_topology.toml`, `manifest.toml`).
    FileConflict,
}

/// First-class typed record retained in `.gndli/conflicts.toml` when a 3-way merge cannot
/// unambiguously choose a winner — ensuring no analyst work is ever silently lost.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SemanticConflict {
    /// Deterministic conflict identifier (`blake3(path|key)[..16]`).
    pub id: String,
    /// Tracked relative path (e.g., `"targets/ap/shards/functions/0a1.toml"`).
    pub path: String,
    /// Optional target identifier extracted from `path`.
    #[serde(default)]
    pub target_id: Option<String>,
    /// Shard kind (e.g., `"functions"`, `"types"`, `"comments"`) or `"file"`.
    pub shard_kind: String,
    /// Canonical table key inside the shard (empty for whole-file conflicts).
    pub key: String,
    /// Conflict classification.
    pub kind: ConflictKind,
    /// Serialized TOML value on the common ancestor (`None` for `AddAdd`).
    #[serde(default)]
    pub base: Option<String>,
    /// Serialized TOML value on the left side (`None` if deleted on left).
    #[serde(default)]
    pub left: Option<String>,
    /// Serialized TOML value on the right side (`None` if deleted on right).
    #[serde(default)]
    pub right: Option<String>,
    /// Human-readable reason explaining why automatic resolution stopped.
    pub reason: String,
}

/// Record of an entry automatically resolved by provenance precedence during a 3-way merge.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoResolvedEntry {
    /// Tracked relative path.
    pub path: String,
    /// Canonical key inside the shard.
    pub key: String,
    /// Winning side (`"left"` or `"right"`).
    pub winner: String,
    /// Short explanation of why the winner was selected.
    pub reason: String,
}

/// Choice applied when resolving a [`SemanticConflict`] via [`resolve_conflict_in_tree`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConflictChoice {
    /// Keep the left side's value (or delete if left deleted).
    Ours,
    /// Keep the right side's value (or delete if right deleted).
    Theirs,
    /// Restore the common ancestor's value (or delete if `AddAdd`).
    Base,
    /// Replace with explicit custom TOML value snippet.
    Custom(String),
}

/// Output of [`merge_shard_trees`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MergeOutcome {
    /// Merged tracked file tree (`rel_path -> bytes`).
    pub merged: ShardTree,
    /// Count of disjoint keys auto-merged cleanly without conflict.
    pub disjoint_merged: usize,
    /// Same-key changes auto-resolved by strict `(kind_rank, confidence_bps)` provenance ordering.
    pub auto_resolved: Vec<AutoResolvedEntry>,
    /// Unresolved ties retained as first-class [`SemanticConflict`] records.
    pub conflicts: Vec<SemanticConflict>,
}

/// Wrapper persisted at `.gndli/conflicts.toml`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ConflictStore {
    #[serde(default)]
    pub(crate) conflicts: Vec<SemanticConflict>,
}

/// Merge `incoming` conflicts into `existing` without dropping prior unresolved entries,
/// deduplicating on matching `id` or `(path, key)` (keeping the fresher `incoming` record) and
/// returning the result in deterministic `(path, key, id)` order.
pub(crate) fn merge_conflicts(
    existing: Vec<SemanticConflict>,
    incoming: &[SemanticConflict],
) -> Vec<SemanticConflict> {
    let mut by_id: BTreeMap<String, SemanticConflict> = BTreeMap::new();
    for conflict in existing {
        let _prev = by_id.insert(conflict.id.clone(), conflict);
    }
    for conflict in incoming {
        by_id.retain(|_, prev| {
            prev.id != conflict.id && (prev.path != conflict.path || prev.key != conflict.key)
        });
        let _prev = by_id.insert(conflict.id.clone(), conflict.clone());
    }
    let mut merged: Vec<SemanticConflict> = by_id.into_values().collect();
    merged.sort_by(|a, b| {
        a.path
            .cmp(&b.path)
            .then_with(|| a.key.cmp(&b.key))
            .then_with(|| a.id.cmp(&b.id))
    });
    merged
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct EntryRank {
    kind_rank: u8,
    confidence_bps: u16,
}

fn provenance_kind_rank(kind: &str) -> u8 {
    let parsed = match kind {
        "User" | "user" => Some(gndli_core::ProvenanceKind::User),
        "Agent" | "agent" => Some(gndli_core::ProvenanceKind::Agent),
        "DynamicTrace" | "dynamic_trace" | "dynamic" => {
            Some(gndli_core::ProvenanceKind::DynamicTrace)
        }
        "StaticAnalysis" | "static_analysis" | "static" => {
            Some(gndli_core::ProvenanceKind::StaticAnalysis)
        }
        "SignatureMatch" | "signature_match" | "signature" => {
            Some(gndli_core::ProvenanceKind::SignatureMatch)
        }
        "Disassembler" | "disassembler" => Some(gndli_core::ProvenanceKind::Disassembler),
        "Loader" | "loader" => Some(gndli_core::ProvenanceKind::Loader),
        _ => None,
    };
    parsed.map_or(0, gndli_loader::provenance_kind_rank)
}

/// Extract `(kind_rank, confidence_bps)` from a shard TOML table entry (`User` > `Agent` >
/// `DynamicTrace` > `StaticAnalysis` > `SignatureMatch` > `Disassembler` > `Loader` regardless of
/// confidence; timestamps are intentionally excluded so equal-rank edits never silently LWW).
fn entry_rank(val: &toml::Value) -> Option<EntryRank> {
    let prov = val.get("provenance")?;
    let kind_str = prov.get("kind").and_then(toml::Value::as_str)?;
    let kind_rank = provenance_kind_rank(kind_str);
    if kind_rank == 0 {
        return None;
    }
    let confidence_bps = match prov
        .get("confidence_bps")
        .and_then(toml::Value::as_integer)
        .map(u16::try_from)
    {
        Some(Ok(v)) => v,
        _ => return None,
    };
    Some(EntryRank {
        kind_rank,
        confidence_bps,
    })
}

fn conflict_id(path: &str, key: &str) -> String {
    let mut h = blake3::Hasher::new();
    let _a = h.update(path.as_bytes());
    let _b = h.update(&[0]);
    let _c = h.update(key.as_bytes());
    hex32(h.finalize().as_bytes())[..16].to_owned()
}

fn target_and_kind(path: &str) -> (Option<String>, String) {
    let parts: Vec<&str> = path.split('/').collect();
    if parts.len() == 5 && parts[0] == "targets" && parts[2] == "shards" {
        (Some(parts[1].to_owned()), parts[3].to_owned())
    } else if parts.len() >= 2 && parts[0] == "targets" {
        (Some(parts[1].to_owned()), "file".to_owned())
    } else {
        (None, "file".to_owned())
    }
}

fn is_shard_path(path: &str) -> bool {
    let parts: Vec<&str> = path.split('/').collect();
    parts.len() == 5 && parts[0] == "targets" && parts[2] == "shards" && path.ends_with(".toml")
}

fn val_to_string(v: Option<&toml::Value>) -> Option<String> {
    let val = v?;
    match toml::to_string_pretty(val) {
        Ok(s) => Some(s),
        Err(err) => Some(format!("# unserializable: {err}\n{val}")),
    }
}

/// Perform a deterministic semantic 3-way merge of `base`, `left`, and `right` [`ShardTree`]s.
///
/// Disjoint paths and disjoint canonical table keys inside the same shard auto-merge cleanly.
/// Same-key conflicts inside `targets/*/shards/*/*.toml` compare `(kind_rank, confidence_bps)`
/// when both sides carry recognized provenance; all equal-rank ties (including human ties with
/// different timestamps, as well as `ModifyDelete` conflicts) are retained as [`SemanticConflict`]
/// records with `left` kept in `merged` so nothing is silently lost.
pub fn merge_shard_trees(
    base: &ShardTree,
    left: &ShardTree,
    right: &ShardTree,
) -> Result<MergeOutcome, AgentError> {
    let mut all_paths: BTreeSet<&str> = BTreeSet::new();
    for k in base.keys().chain(left.keys()).chain(right.keys()) {
        let _ins = all_paths.insert(k.as_str());
    }

    let mut outcome = MergeOutcome::default();
    for path in all_paths {
        let b = base.get(path);
        let l = left.get(path);
        let r = right.get(path);

        if l == r {
            if let Some(bytes) = l {
                let _p = outcome.merged.insert(path.to_owned(), bytes.clone());
            }
            continue;
        }
        if l == b {
            if let Some(bytes) = r {
                let _p = outcome.merged.insert(path.to_owned(), bytes.clone());
            }
            outcome.disjoint_merged += 1;
            continue;
        }
        if r == b {
            if let Some(bytes) = l {
                let _p = outcome.merged.insert(path.to_owned(), bytes.clone());
            }
            outcome.disjoint_merged += 1;
            continue;
        }

        // Both sides changed `path`.
        if is_shard_path(path) {
            merge_single_shard(path, b, l, r, &mut outcome)?;
        } else if path.ends_with("/type_uids.toml") {
            merge_type_uids(path, b, l, r, &mut outcome)?;
        } else if path.ends_with("/manifest.toml") {
            merge_manifest(path, b, l, r, &mut outcome);
        } else {
            // Whole-file conflict (e.g., `soc_topology.toml`).
            let (target_id, shard_kind) = target_and_kind(path);
            let kind = match (b, l, r) {
                (None, Some(_), Some(_)) => ConflictKind::AddAdd,
                (Some(_), Some(_), Some(_)) => ConflictKind::FileConflict,
                _ => ConflictKind::ModifyDelete,
            };
            outcome.conflicts.push(SemanticConflict {
                id: conflict_id(path, ""),
                path: path.to_owned(),
                target_id,
                shard_kind,
                key: String::new(),
                kind,
                base: b.map(|x| String::from_utf8_lossy(x).into_owned()),
                left: l.map(|x| String::from_utf8_lossy(x).into_owned()),
                right: r.map(|x| String::from_utf8_lossy(x).into_owned()),
                reason: "both sides modified non-shard file differently".to_owned(),
            });
            if let Some(bytes) = l {
                let _p = outcome.merged.insert(path.to_owned(), bytes.clone());
            }
        }
    }
    Ok(outcome)
}

fn merge_single_shard(
    path: &str,
    b: Option<&Vec<u8>>,
    l: Option<&Vec<u8>>,
    r: Option<&Vec<u8>>,
    outcome: &mut MergeOutcome,
) -> Result<(), AgentError> {
    let bm = match b {
        Some(bytes) => parse_shard_toml(bytes, path)?,
        None => BTreeMap::new(),
    };
    let lm = match l {
        Some(bytes) => parse_shard_toml(bytes, path)?,
        None => BTreeMap::new(),
    };
    let rm = match r {
        Some(bytes) => parse_shard_toml(bytes, path)?,
        None => BTreeMap::new(),
    };
    let mut keys: BTreeSet<&str> = BTreeSet::new();
    for k in bm.keys().chain(lm.keys()).chain(rm.keys()) {
        let _ins = keys.insert(k.as_str());
    }
    let (target_id, shard_kind) = target_and_kind(path);
    let mut out_map: BTreeMap<String, toml::Value> = BTreeMap::new();

    for key in keys {
        let bv = bm.get(key);
        let lv = lm.get(key);
        let rv = rm.get(key);
        let bs = bv.map(strip_volatile);
        let ls = lv.map(strip_volatile);
        let rs = rv.map(strip_volatile);
        if ls == rs {
            if let Some(v) = lv {
                let _p = out_map.insert(key.to_owned(), v.clone());
            }
            continue;
        }
        if ls == bs {
            if let Some(v) = rv {
                let _p = out_map.insert(key.to_owned(), v.clone());
            }
            outcome.disjoint_merged += 1;
            continue;
        }
        if rs == bs {
            if let Some(v) = lv {
                let _p = out_map.insert(key.to_owned(), v.clone());
            }
            outcome.disjoint_merged += 1;
            continue;
        }

        // True concurrent edit on the same canonical key (all three differ semantically).
        match (bv, lv, rv) {
            (_, Some(l_val), Some(r_val)) => {
                if let (Some(lr), Some(rr)) = (entry_rank(l_val), entry_rank(r_val))
                    && lr != rr
                {
                    let (winner_name, winner_val) = if lr > rr {
                        ("left", l_val)
                    } else {
                        ("right", r_val)
                    };
                    let _p = out_map.insert(key.to_owned(), winner_val.clone());
                    outcome.auto_resolved.push(AutoResolvedEntry {
                        path: path.to_owned(),
                        key: key.to_owned(),
                        winner: winner_name.to_owned(),
                        reason: format!(
                            "provenance rank left=({}, {}) vs right=({}, {}) (kind, confidence_bps)",
                            lr.kind_rank, lr.confidence_bps, rr.kind_rank, rr.confidence_bps
                        ),
                    });
                    continue;
                }
                let kind = if bv.is_none() {
                    ConflictKind::AddAdd
                } else {
                    ConflictKind::ModifyModify
                };
                outcome.conflicts.push(SemanticConflict {
                    id: conflict_id(path, key),
                    path: path.to_owned(),
                    target_id: target_id.clone(),
                    shard_kind: shard_kind.clone(),
                    key: key.to_owned(),
                    kind,
                    base: val_to_string(bv),
                    left: val_to_string(Some(l_val)),
                    right: val_to_string(Some(r_val)),
                    reason: "equal provenance rank (kind, confidence_bps) tie (or missing provenance metadata)"
                        .to_owned(),
                });
                let _p = out_map.insert(key.to_owned(), l_val.clone());
            }
            _ => {
                outcome.conflicts.push(SemanticConflict {
                    id: conflict_id(path, key),
                    path: path.to_owned(),
                    target_id: target_id.clone(),
                    shard_kind: shard_kind.clone(),
                    key: key.to_owned(),
                    kind: ConflictKind::ModifyDelete,
                    base: val_to_string(bv),
                    left: val_to_string(lv),
                    right: val_to_string(rv),
                    reason: "one side modified and the other deleted the entry".to_owned(),
                });
                if let Some(v) = lv.or(rv) {
                    let _p = out_map.insert(key.to_owned(), v.clone());
                }
            }
        }
    }

    if !out_map.is_empty() {
        let body = render_shard_toml(&out_map)?;
        let _p = outcome.merged.insert(path.to_owned(), body.into_bytes());
    }
    Ok(())
}

pub(crate) fn strip_volatile(val: &toml::Value) -> toml::Value {
    let mut cloned = val.clone();
    if let Some(tbl) = cloned.as_table_mut() {
        let _r1 = tbl.remove("id");
        if let Some(prov) = tbl
            .get_mut("provenance")
            .and_then(toml::Value::as_table_mut)
        {
            let _r2 = prov.remove("revision");
            let _r3 = prov.remove("timestamp_ms");
        }
    }
    cloned
}

fn merge_type_uids(
    path: &str,
    b: Option<&Vec<u8>>,
    l: Option<&Vec<u8>>,
    r: Option<&Vec<u8>>,
    outcome: &mut MergeOutcome,
) -> Result<(), AgentError> {
    let parse_u = |raw: Option<&Vec<u8>>| -> Result<BTreeMap<String, String>, AgentError> {
        let Some(bytes) = raw else {
            return Ok(BTreeMap::new());
        };
        let t = core::str::from_utf8(bytes)
            .map_err(|err| vcs_err(format!("non-UTF-8 `{path}`: {err}")))?;
        let mut m: crate::vcs::layout::TypeUidMap =
            toml::from_str(t).map_err(|err| vcs_err(format!("invalid `{path}`: {err}")))?;
        let _repaired = crate::vcs::layout::canonicalize_type_uid_map(&mut m)?;
        Ok(m.id_to_uid)
    };
    let bm = parse_u(b)?;
    let lm = parse_u(l)?;
    let rm = parse_u(r)?;
    let mut merged = lm.clone();
    let mut max_id: u64 = 0;
    for k in merged.keys() {
        if let Ok(v) = k.parse::<u64>() {
            max_id = max_id.max(v);
        }
    }
    let mut existing_uids: BTreeSet<String> = merged.values().cloned().collect();
    let mut r_entries: Vec<(String, String)> = rm.into_iter().collect();
    r_entries.sort_by(
        |(ka, _), (kb, _)| match (ka.parse::<u64>(), kb.parse::<u64>()) {
            (Ok(a), Ok(b)) => a.cmp(&b).then_with(|| ka.cmp(kb)),
            (Ok(_), Err(_)) => std::cmp::Ordering::Less,
            (Err(_), Ok(_)) => std::cmp::Ordering::Greater,
            (Err(_), Err(_)) => ka.cmp(kb),
        },
    );
    // Pass 1: preserve non-colliding keys first so colliding keys cannot steal or overwrite them.
    let mut colliding: Vec<String> = Vec::new();
    for (k, uid) in r_entries {
        if existing_uids.contains(&uid) || bm.get(&k).is_some_and(|bu| bu == &uid) {
            continue;
        }
        let _ins = existing_uids.insert(uid.clone());
        match merged.entry(k) {
            std::collections::btree_map::Entry::Vacant(slot) => {
                if let Ok(v) = slot.key().parse::<u64>() {
                    max_id = max_id.max(v);
                }
                let _ref = slot.insert(uid);
            }
            std::collections::btree_map::Entry::Occupied(_) => {
                colliding.push(uid);
            }
        }
    }
    // Pass 2: assign fresh monotonic keys above `max_id` for colliding right-hand entries.
    for uid in colliding {
        loop {
            max_id = max_id
                .checked_add(1)
                .ok_or_else(|| vcs_err(format!("TypeId overflow merging `{path}`")))?;
            if let std::collections::btree_map::Entry::Vacant(slot) =
                merged.entry(max_id.to_string())
            {
                let _ref = slot.insert(uid);
                break;
            }
        }
    }
    let map = crate::vcs::layout::TypeUidMap { id_to_uid: merged };
    let body = toml::to_string_pretty(&map)
        .map_err(|err| vcs_err(format!("serialize `{path}`: {err}")))?;
    let _p = outcome.merged.insert(path.to_owned(), body.into_bytes());
    outcome.disjoint_merged += 1;
    Ok(())
}

fn merge_manifest(
    path: &str,
    b: Option<&Vec<u8>>,
    l: Option<&Vec<u8>>,
    r: Option<&Vec<u8>>,
    outcome: &mut MergeOutcome,
) {
    let push_conflict = |outcome: &mut MergeOutcome, kind: ConflictKind, reason: String| {
        let (target_id, shard_kind) = target_and_kind(path);
        outcome.conflicts.push(SemanticConflict {
            id: conflict_id(path, ""),
            path: path.to_owned(),
            target_id,
            shard_kind,
            key: String::new(),
            kind,
            base: b.map(|x| String::from_utf8_lossy(x).into_owned()),
            left: l.map(|x| String::from_utf8_lossy(x).into_owned()),
            right: r.map(|x| String::from_utf8_lossy(x).into_owned()),
            reason,
        });
    };
    let chosen = match (l, r) {
        (Some(lb), Some(rb)) => {
            if let (Ok(ls), Ok(rs)) = (core::str::from_utf8(lb), core::str::from_utf8(rb))
                && let (Ok(a), Ok(b_man)) = (
                    toml::from_str::<crate::vcs::layout::TargetManifest>(ls),
                    toml::from_str::<crate::vcs::layout::TargetManifest>(rs),
                )
            {
                if a.arch != b_man.arch
                    || a.endian != b_man.endian
                    || a.blob_digest != b_man.blob_digest
                {
                    let kind = if b.is_some() {
                        ConflictKind::FileConflict
                    } else {
                        ConflictKind::AddAdd
                    };
                    push_conflict(
                        outcome,
                        kind,
                        format!(
                            "conflicting target manifest identity (arch {:?} vs {:?}, endian {:?} vs {:?}, blob_digest {:?} vs {:?})",
                            a.arch,
                            b_man.arch,
                            a.endian,
                            b_man.endian,
                            a.blob_digest,
                            b_man.blob_digest
                        ),
                    );
                    let _p = outcome.merged.insert(path.to_owned(), lb.clone());
                    return;
                }
                if (b_man.revision_seq, b_man.updated_ms) > (a.revision_seq, a.updated_ms) {
                    rb
                } else {
                    lb
                }
            } else {
                push_conflict(
                    outcome,
                    ConflictKind::FileConflict,
                    "unable to parse manifest.toml on one or both sides".to_owned(),
                );
                let _p = outcome.merged.insert(path.to_owned(), lb.clone());
                return;
            }
        }
        (Some(lb), None) => lb,
        (None, Some(rb)) => rb,
        (None, None) => return,
    };
    let _p = outcome.merged.insert(path.to_owned(), chosen.clone());
    outcome.disjoint_merged += 1;
}

/// Convert a `serde_json::Value` into a `toml::Value` (rejecting JSON `null` values).
// HYGIENE: compat wrapper removed in w13-mcp-typed
pub fn json_value_to_toml(val: &serde_json::Value) -> Result<toml::Value, AgentError> {
    match val {
        // HYGIENE: compat wrapper removed in w13-mcp-typed
        serde_json::Value::Null => Err(vcs_err(
            "TOML does not support JSON `null` in custom conflict resolution (omit absent fields instead)",
        )),
        // HYGIENE: compat wrapper removed in w13-mcp-typed
        serde_json::Value::Bool(b) => Ok(toml::Value::Boolean(*b)),
        // HYGIENE: compat wrapper removed in w13-mcp-typed
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(toml::Value::Integer(i))
            } else if let Some(u) = n.as_u64() {
                i64::try_from(u)
                    .map(toml::Value::Integer)
                    .map_err(|err| vcs_err(format!("integer `{u}` exceeds TOML i64: {err}")))
            } else if let Some(f) = n.as_f64() {
                if f.is_finite() {
                    Ok(toml::Value::Float(f))
                } else {
                    Err(vcs_err("non-finite float in custom conflict resolution"))
                }
            } else {
                Err(vcs_err(format!("unsupported JSON number `{n}`")))
            }
        }
        // HYGIENE: compat wrapper removed in w13-mcp-typed
        serde_json::Value::String(s) => Ok(toml::Value::String(s.clone())),
        // HYGIENE: compat wrapper removed in w13-mcp-typed
        serde_json::Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(json_value_to_toml(item)?);
            }
            Ok(toml::Value::Array(out))
        }
        // HYGIENE: compat wrapper removed in w13-mcp-typed
        serde_json::Value::Object(map) => {
            let mut tbl = toml::map::Map::new();
            for (k, v) in map {
                if v.is_null() {
                    continue;
                }
                let _p = tbl.insert(k.clone(), json_value_to_toml(v)?);
            }
            Ok(toml::Value::Table(tbl))
        }
    }
}

/// Apply `choice` for `conflict` directly onto `tree`.
pub fn resolve_conflict_in_tree(
    tree: &mut ShardTree,
    conflict: &SemanticConflict,
    choice: &ConflictChoice,
) -> Result<(), AgentError> {
    let chosen_text: Option<&str> = match choice {
        ConflictChoice::Ours => conflict.left.as_deref(),
        ConflictChoice::Theirs => conflict.right.as_deref(),
        ConflictChoice::Base => conflict.base.as_deref(),
        ConflictChoice::Custom(s) => Some(s.as_str()),
    };
    if is_shard_path(&conflict.path) && !conflict.key.is_empty() {
        let mut map = match tree.get(&conflict.path) {
            Some(bytes) => parse_shard_toml(bytes, &conflict.path)?,
            None => BTreeMap::new(),
        };
        if let Some(txt) = chosen_text {
            let val: toml::Value = toml::from_str(txt)
                .map_err(|err| vcs_err(format!("invalid conflict resolution TOML: {err}")))?;
            let _p = map.insert(conflict.key.clone(), val);
        } else {
            let _rm = map.remove(&conflict.key);
        }
        if map.is_empty() {
            let _rm = tree.remove(&conflict.path);
        } else {
            let body = render_shard_toml(&map)?;
            let _p = tree.insert(conflict.path.clone(), body.into_bytes());
        }
    } else if let Some(txt) = chosen_text {
        let _p = tree.insert(conflict.path.clone(), txt.as_bytes().to_vec());
    } else {
        let _rm = tree.remove(&conflict.path);
    }
    Ok(())
}

/// Standalone file-level semantic merge driver (`gndli project vcs merge-driver`).
///
/// Returns the unresolved [`SemanticConflict`]s (empty when cleanly merged).
pub fn merge_driver_files(
    base_path: &Path,
    left_path: &Path,
    right_path: &Path,
    out_path: &Path,
) -> Result<Vec<SemanticConflict>, AgentError> {
    let synth = "targets/default/shards/comments/000.toml".to_owned();
    let mut base = ShardTree::new();
    let mut left = ShardTree::new();
    let mut right = ShardTree::new();
    let _pb = base.insert(
        synth.clone(),
        read_file_bounded(base_path, MAX_SHARD_BYTES)?,
    );
    let _pl = left.insert(
        synth.clone(),
        read_file_bounded(left_path, MAX_SHARD_BYTES)?,
    );
    let _pr = right.insert(
        synth.clone(),
        read_file_bounded(right_path, MAX_SHARD_BYTES)?,
    );
    let outcome = merge_shard_trees(&base, &left, &right)?;
    let out_bytes = outcome.merged.get(&synth).cloned().unwrap_or_default();
    atomic_write_file(out_path, &out_bytes)?;
    Ok(outcome.conflicts)
}
