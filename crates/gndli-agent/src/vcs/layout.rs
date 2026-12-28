//! On-disk TOML shard layout, deterministic RFC 9562 UUIDv8 type-ID mapping, and BLAKE3 CAS blob
//! store.
//!
//! Layout under `<project_root>`:
//! - `soc_topology.toml` — validated [`gndli_core::SocTopology`]
//! - `blobs/<b3_2hex>/<blake3>` — out-of-band content-addressed raw binary store (untracked by `jj`)
//! - `targets/<target_id>/manifest.toml` — [`TargetManifest`]
//! - `targets/<target_id>/type_uids.toml` — stable UUID <-> [`TypeId`] mapping
//! - `targets/<target_id>/shards/<kind>/<bucket_3hex>.toml` — `<= 1,024` lazy sparse shards
//!   (`blake3(key) & 0x3ff`), emitted as sorted, blank-line-separated TOML tables keyed by stable
//!   canonical IDs (`Address`, `SymbolId`, UUIDv8, etc.).

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use gndli_core::{
    AddrRange, Address, AddressSpaceId, Annotation, FieldDef, Function, Perms, ProgramDb,
    ProgramView, Segment, Symbol, SymbolId, TargetId, TypeDef, TypeId,
};
use serde::Serialize;

use crate::error::AgentError;
use crate::vcs::layout_extra::{
    SymbolImportMap, export_extra_shards, import_extra_shards, open_db_with_spaces,
};
use crate::vcs::layout_schema::{
    ShardAnnotation, ShardFunction, ShardProvenance, ShardSegment, ShardSymbol, ShardType,
    ShardTypeDef, ShardXref, encode_type_def, try_decode_non_agg,
};
pub use crate::vcs::layout_schema::{ShardTree, TargetManifest, TypeUidMap};
use crate::vcs::merge::strip_volatile;
use crate::vcs::type_uid::{kahn_topo_order, non_agg_shard_type_deps};
use crate::vcs::{
    MAX_BLOB_BYTES, MAX_SHARD_BYTES, atomic_write_file, atomic_write_file_no_dir_sync, hex32,
    parse_hex32, read_file_bounded, sync_dir_best_effort, vcs_err,
};

/// Maximum number of sparse hash buckets per shard kind (`0x000..=0x3ff`).
pub const MAX_SHARD_BUCKETS: usize = 1_024;

/// Canonical shard kind directory names under `targets/<target_id>/shards/`.
pub const SHARD_KINDS: &[&str] = &[
    "functions",
    "symbols",
    "types",
    "comments",
    "bookmarks",
    "segments",
    "xrefs",
    "alloc_detect",
    "spaces",
    "relocations",
    "context_paints",
    "call_fixups",
];

/// In-memory sparse shard buckets grouped by `(kind, bucket_3hex)`.
pub(crate) type ShardBuckets = BTreeMap<(&'static str, String), BTreeMap<String, toml::Value>>;

/// Maximum inline segment byte length before offloading uncovered segments to CAS.
const MAX_INLINE_SEGMENT_BYTES: usize = 256 * 1024;

/// Compute the 3-hex-digit sparse shard bucket (`"000"..="3ff"`) for `canonical_key`.
#[must_use]
pub fn shard_bucket_hex(canonical_key: &str) -> String {
    let h = blake3::hash(canonical_key.as_bytes());
    let b = h.as_bytes();
    let idx = (u16::from_le_bytes([b[0], b[1]]) as usize) & (MAX_SHARD_BUCKETS - 1);
    format!("{idx:03x}")
}

/// Canonical CAS file path `blobs/<b3_2hex>/<blake3>` for a validated 64-hex digest.
pub(crate) fn blob_cas_path(project_root: &Path, digest_hex: &str) -> Result<PathBuf, AgentError> {
    if parse_hex32(digest_hex).is_none() || digest_hex.bytes().any(|b| b.is_ascii_uppercase()) {
        return Err(vcs_err(format!(
            "invalid lowercase BLAKE3 digest `{digest_hex}`"
        )));
    }
    Ok(project_root
        .join("blobs")
        .join(&digest_hex[..2])
        .join(digest_hex))
}

/// Atomically store `bytes` in `blobs/<b3_2hex>/<blake3>`, returning the 64-hex BLAKE3 digest.
pub fn store_blob_cas(project_root: &Path, bytes: &[u8]) -> Result<String, AgentError> {
    if (bytes.len() as u64) > MAX_BLOB_BYTES {
        return Err(vcs_err(format!(
            "blob length {} exceeds MAX_BLOB_BYTES ({MAX_BLOB_BYTES})",
            bytes.len()
        )));
    }
    let digest = hex32(blake3::hash(bytes).as_bytes());
    let path = blob_cas_path(project_root, &digest)?;
    if path.is_file() {
        verify_blob_cas(project_root, &digest)?;
        return Ok(digest);
    }
    atomic_write_file(&path, bytes)?;
    Ok(digest)
}

/// Verify that the CAS blob at `blobs/<b3_2hex>/<digest_hex>` exists, is not a symlink, and
/// hashes to `digest_hex`.
pub fn verify_blob_cas(project_root: &Path, digest_hex: &str) -> Result<u64, AgentError> {
    let path = blob_cas_path(project_root, digest_hex)?;
    let bytes = read_file_bounded(&path, MAX_BLOB_BYTES)?;
    let actual = hex32(blake3::hash(&bytes).as_bytes());
    if actual != digest_hex {
        return Err(vcs_err(format!(
            "CAS blob corruption at `{}`: expected {digest_hex}, got {actual}",
            path.display()
        )));
    }
    Ok(bytes.len() as u64)
}

/// Render a sorted map of `(canonical_key -> TOML table value)` as deterministic,
/// blank-line-separated TOML tables so concurrent disjoint edits auto-merge cleanly.
pub(crate) fn render_shard_toml(
    entries: &BTreeMap<String, toml::Value>,
) -> Result<String, AgentError> {
    let mut blocks = Vec::with_capacity(entries.len());
    for (key, val) in entries {
        let mut single = toml::map::Map::new();
        let _p = single.insert(key.clone(), val.clone());
        let rendered = toml::to_string_pretty(&single)
            .map_err(|err| vcs_err(format!("serialize shard entry `{key}`: {err}")))?;
        blocks.push(rendered.trim_end().to_owned());
    }
    if blocks.is_empty() {
        Ok(String::new())
    } else {
        let mut out = blocks.join("\n\n");
        out.push('\n');
        Ok(out)
    }
}

/// Parse a shard TOML file into a sorted `(canonical_key -> toml::Value)` map.
pub(crate) fn parse_shard_toml(
    bytes: &[u8],
    label: &str,
) -> Result<BTreeMap<String, toml::Value>, AgentError> {
    let text = core::str::from_utf8(bytes)
        .map_err(|err| vcs_err(format!("non-UTF-8 TOML in `{label}`: {err}")))?;
    if text.trim().is_empty() {
        return Ok(BTreeMap::new());
    }
    let tbl: toml::Table =
        toml::from_str(text).map_err(|err| vcs_err(format!("invalid TOML in `{label}`: {err}")))?;
    Ok(tbl.into_iter().collect())
}

pub(crate) fn fmt_addr_key(addr: Address) -> String {
    format!("s{}:{:016x}", addr.space.0, addr.offset)
}

pub(crate) fn parse_u64_hex(s: &str) -> Result<u64, AgentError> {
    let body = s.strip_prefix("0x").unwrap_or(s);
    u64::from_str_radix(body, 16).map_err(|err| vcs_err(format!("invalid hex `{s}`: {err}")))
}

pub(crate) fn insert_bucket<T: Serialize>(
    buckets: &mut ShardBuckets,
    kind: &'static str,
    key: String,
    rec: &T,
) -> Result<(), AgentError> {
    let bucket = shard_bucket_hex(&key);
    let val = toml::Value::try_from(rec)
        .map_err(|err| vcs_err(format!("convert {kind}/{key} to TOML: {err}")))?;
    let _p = buckets.entry((kind, bucket)).or_default().insert(key, val);
    Ok(())
}

/// Export `view` into an in-memory [`ShardTree`] map for `target_id` (and updated [`TypeUidMap`]).
pub(crate) fn serialize_program_to_tree(
    target_id: &TargetId,
    view: &ProgramView,
    uid_map: &mut TypeUidMap,
    blob_info: Option<(&str, u64)>,
    blob_bytes: Option<&[u8]>,
    cas_root: Option<&Path>,
    timestamp_ms: u64,
) -> Result<ShardTree, AgentError> {
    let tid = target_id.as_str();
    let prefix = format!("targets/{tid}");

    // Prune inactive IDs and pre-assign deterministic content-derived UUIDv8s for all types.
    uid_map.assign_all_for_store(view.types());

    let mut buckets: ShardBuckets = BTreeMap::new();

    for (id, def) in view.types().iter() {
        let uid = uid_map.get_or_assign(id);
        let (name, sdef) = encode_type_def(def, uid_map)?;
        let rec = ShardType {
            uid: uid.clone(),
            name,
            def: sdef,
        };
        insert_bucket(&mut buckets, "types", uid, &rec)?;
    }

    for f in view.functions() {
        let sig_uid = f.signature.map(|sid| uid_map.get_or_assign(sid));
        let key = fmt_addr_key(f.entry);
        let rec = ShardFunction {
            id: f.id.0,
            space: f.entry.space.0,
            entry: format!("{:#x}", f.entry.offset),
            name: f.name.clone(),
            size: f.size,
            signature_uid: sig_uid,
            is_noreturn: f.is_noreturn,
            is_thunk: f.is_thunk,
            calling_conv: f.calling_conv.clone(),
            provenance: ShardProvenance::from_core(&f.provenance, timestamp_ms),
        };
        insert_bucket(&mut buckets, "functions", key, &rec)?;
    }

    let mut sym_key_by_id: BTreeMap<SymbolId, String> = BTreeMap::new();
    for s in view.symbols() {
        let t_uid = s.ty.map(|tid_val| uid_map.get_or_assign(tid_val));
        let key = format!("{}#{}", fmt_addr_key(s.addr), s.id.0);
        let _prev = sym_key_by_id.insert(s.id, key.clone());
        let rec = ShardSymbol {
            id: s.id.0,
            space: s.addr.space.0,
            addr: format!("{:#x}", s.addr.offset),
            name: s.name.clone(),
            size: s.size,
            kind: s.kind,
            type_uid: t_uid,
            provenance: ShardProvenance::from_core(&s.provenance, timestamp_ms),
        };
        insert_bucket(&mut buckets, "symbols", key, &rec)?;
    }

    for ann in view.annotations() {
        let kind = if ann.key == "bookmark" || ann.key.starts_with("bookmark.") {
            "bookmarks"
        } else if ann.key.starts_with("alloc_detect::") || ann.key.starts_with("alloc_detect.") {
            "alloc_detect"
        } else {
            "comments"
        };
        let key = format!("{}|{}", fmt_addr_key(ann.addr), ann.key);
        let rec = ShardAnnotation {
            space: ann.addr.space.0,
            addr: format!("{:#x}", ann.addr.offset),
            key: ann.key.clone(),
            text: ann.text.clone(),
            provenance: ShardProvenance::from_core(&ann.provenance, timestamp_ms),
        };
        insert_bucket(&mut buckets, kind, key, &rec)?;
    }

    for seg in view.segments() {
        let key = fmt_addr_key(seg.range.start_addr());
        let covered_by_blob = match (blob_bytes, seg.file_offset) {
            (Some(blob), Some(fo)) => match usize::try_from(fo) {
                Ok(start) => match start.checked_add(seg.bytes.len()) {
                    Some(end) => blob
                        .get(start..end)
                        .is_some_and(|slice| slice == seg.bytes.as_ref()),
                    None => false,
                },
                Err(_overflow) => false,
            },
            _ => false,
        };
        let (bytes_hex, bytes_digest) = if covered_by_blob || seg.bytes.is_empty() {
            (None, None)
        } else if seg.bytes.len() <= MAX_INLINE_SEGMENT_BYTES {
            (Some(crate::codec::encode_hex(&seg.bytes)), None)
        } else if let Some(root) = cas_root {
            let digest = store_blob_cas(root, &seg.bytes)?;
            (None, Some(digest))
        } else {
            return Err(vcs_err(format!(
                "segment `{}` ({} B) exceeds inline limit ({MAX_INLINE_SEGMENT_BYTES} B) and has no CAS root or backing blob",
                seg.name,
                seg.bytes.len()
            )));
        };
        let rec = ShardSegment {
            name: seg.name.clone(),
            space: seg.range.space.0,
            start: format!("{:#x}", seg.range.start),
            end: format!("{:#x}", seg.range.end),
            perms: seg.perms.bits(),
            file_offset: seg.file_offset,
            zero_fill: seg.zero_fill,
            bytes_hex,
            bytes_digest,
            bytes_len: seg.bytes.len() as u64,
            provenance: ShardProvenance::from_core(&seg.provenance, timestamp_ms),
        };
        insert_bucket(&mut buckets, "segments", key, &rec)?;
    }

    for edge in view.indirect_edges() {
        let key = format!("{}->{}", fmt_addr_key(edge.from), fmt_addr_key(edge.to));
        let rec = ShardXref {
            from_space: edge.from.space.0,
            from: format!("{:#x}", edge.from.offset),
            to_space: edge.to.space.0,
            to: format!("{:#x}", edge.to.offset),
            provenance: ShardProvenance::from_core(&edge.provenance, timestamp_ms),
        };
        insert_bucket(&mut buckets, "xrefs", key, &rec)?;
    }

    export_extra_shards(view, &mut buckets, &sym_key_by_id, timestamp_ms)?;

    let rev = view.revision();
    let manifest = TargetManifest {
        target_id: tid.to_owned(),
        schema_version: 1,
        arch: view.arch(),
        endian: view.endian(),
        revision_seq: rev.seq,
        revision_digest: rev.digest_hex(),
        blob_digest: blob_info.map(|(d, _)| d.to_owned()),
        blob_len: blob_info.map(|(_, l)| l),
        updated_ms: timestamp_ms,
    };

    let mut tree = ShardTree::new();
    let man_toml = toml::to_string_pretty(&manifest)
        .map_err(|err| vcs_err(format!("serialize manifest: {err}")))?;
    let _p = tree.insert(format!("{prefix}/manifest.toml"), man_toml.into_bytes());
    let uid_toml = toml::to_string_pretty(uid_map)
        .map_err(|err| vcs_err(format!("serialize type_uids: {err}")))?;
    let _p = tree.insert(format!("{prefix}/type_uids.toml"), uid_toml.into_bytes());
    for ((kind, bucket), entries) in buckets {
        let body = render_shard_toml(&entries)?;
        let _p = tree.insert(
            format!("{prefix}/shards/{kind}/{bucket}.toml"),
            body.into_bytes(),
        );
    }
    Ok(tree)
}

fn preserve_entry_timestamps(
    existing_bytes: &[u8],
    new_bytes: &[u8],
    label: &str,
) -> Result<Vec<u8>, AgentError> {
    let existing = parse_shard_toml(existing_bytes, label)?;
    let mut updated = parse_shard_toml(new_bytes, label)?;
    let mut changed_any = false;
    for (k, new_val) in &mut updated {
        if let Some(old_val) = existing.get(k)
            && strip_volatile(old_val) == strip_volatile(new_val)
            && let Some(old_ts) = old_val
                .get("provenance")
                .and_then(|p| p.get("timestamp_ms"))
                .cloned()
            && let Some(new_prov) = new_val
                .get_mut("provenance")
                .and_then(toml::Value::as_table_mut)
            && new_prov.get("timestamp_ms") != Some(&old_ts)
        {
            let _p = new_prov.insert("timestamp_ms".to_owned(), old_ts);
            changed_any = true;
        }
    }
    if !changed_any {
        return Ok(new_bytes.to_vec());
    }
    Ok(render_shard_toml(&updated)?.into_bytes())
}

/// Atomically write all dirty shards for `target_id` under `project_root/targets/<target_id>/`
/// and remove any stale shard files that became empty.
///
/// Preserves existing on-disk `provenance.timestamp_ms` for semantically unchanged entries (so
/// untouched entries never churn or overwrite concurrent edits), and carries forward the existing
/// `manifest.toml` `(blob_digest, blob_len)` whenever `raw_blob` is `None`.
pub fn export_program_to_dir(
    project_root: &Path,
    target_id: &TargetId,
    view: &ProgramView,
    raw_blob: Option<&[u8]>,
    timestamp_ms: u64,
) -> Result<TargetManifest, AgentError> {
    let tid = target_id.as_str();
    let target_dir = project_root.join("targets").join(tid);
    let uid_path = target_dir.join("type_uids.toml");
    let mut uid_map = if uid_path.is_file() {
        let bytes = read_file_bounded(&uid_path, MAX_SHARD_BYTES)?;
        let text = core::str::from_utf8(&bytes)
            .map_err(|err| vcs_err(format!("non-UTF-8 type_uids.toml: {err}")))?;
        toml::from_str(text).map_err(|err| vcs_err(format!("invalid type_uids.toml: {err}")))?
    } else {
        TypeUidMap::default()
    };

    let man_rel = format!("targets/{tid}/manifest.toml");
    let man_path = project_root.join(&man_rel);
    let existing_manifest: Option<TargetManifest> = if man_path.is_file() {
        let bytes = read_file_bounded(&man_path, MAX_SHARD_BYTES)?;
        let text = core::str::from_utf8(&bytes)
            .map_err(|err| vcs_err(format!("non-UTF-8 existing manifest.toml: {err}")))?;
        Some(
            toml::from_str(text)
                .map_err(|err| vcs_err(format!("invalid existing manifest.toml: {err}")))?,
        )
    } else {
        None
    };

    let mut cas_blob_owned: Option<Vec<u8>> = None;
    let blob_info_owned = match raw_blob {
        Some(bytes) => {
            let d = store_blob_cas(project_root, bytes)?;
            Some((d, bytes.len() as u64))
        }
        None => {
            if let Some(m) = existing_manifest.as_ref()
                && let Some(ref d) = m.blob_digest
            {
                if let Ok(p) = blob_cas_path(project_root, d)
                    && p.is_file()
                    && let Ok(data) = read_file_bounded(&p, MAX_BLOB_BYTES)
                    && hex32(blake3::hash(&data).as_bytes()) == *d
                {
                    cas_blob_owned = Some(data);
                }
                Some((d.clone(), m.blob_len.unwrap_or(0)))
            } else {
                None
            }
        }
    };
    let blob_ref = blob_info_owned.as_ref().map(|(d, l)| (d.as_str(), *l));
    let blob_slice = raw_blob.or(cas_blob_owned.as_deref());
    let mut tree = serialize_program_to_tree(
        target_id,
        view,
        &mut uid_map,
        blob_ref,
        blob_slice,
        Some(project_root),
        timestamp_ms,
    )?;

    if let Some(ref prev_man) = existing_manifest
        && let Some(new_man_bytes) = tree.get(&man_rel)
        && let Ok(text) = core::str::from_utf8(new_man_bytes)
        && let Ok(new_man) = toml::from_str::<TargetManifest>(text)
        && prev_man.same_content(&new_man)
    {
        let prev_toml = toml::to_string_pretty(prev_man)
            .map_err(|err| vcs_err(format!("serialize existing manifest: {err}")))?;
        let _p = tree.insert(man_rel.clone(), prev_toml.into_bytes());
    }

    let desired: BTreeSet<PathBuf> = tree.keys().map(|rel| project_root.join(rel)).collect();
    let shards_root = target_dir.join("shards");
    if shards_root.is_dir() {
        let mut stack = vec![shards_root];
        while let Some(cur) = stack.pop() {
            for entry in fs::read_dir(&cur)? {
                let entry = entry?;
                let p = entry.path();
                let ft = entry.file_type()?;
                if ft.is_dir() {
                    stack.push(p);
                } else if ft.is_file() && !desired.contains(&p) {
                    fs::remove_file(&p)?;
                }
            }
        }
    }

    let mut dirs_to_sync: BTreeSet<PathBuf> = BTreeSet::new();
    for (rel, bytes) in &tree {
        let dest = project_root.join(rel);
        let is_shard = rel.contains("/shards/") && rel.ends_with(".toml");
        if dest.is_file() {
            let existing = read_file_bounded(&dest, MAX_SHARD_BYTES)?;
            if existing == *bytes {
                continue;
            }
            let final_bytes = if is_shard {
                preserve_entry_timestamps(&existing, bytes, rel)?
            } else {
                bytes.clone()
            };
            if existing != final_bytes {
                let _ins = dirs_to_sync.insert(atomic_write_file_no_dir_sync(&dest, &final_bytes)?);
            }
        } else {
            let _ins = dirs_to_sync.insert(atomic_write_file_no_dir_sync(&dest, bytes)?);
        }
    }
    for dir in dirs_to_sync {
        sync_dir_best_effort(&dir)?;
    }

    let man_bytes = tree
        .get(&man_rel)
        .ok_or_else(|| vcs_err("missing manifest in exported tree"))?;
    let man_text =
        core::str::from_utf8(man_bytes).map_err(|err| vcs_err(format!("manifest UTF-8: {err}")))?;
    toml::from_str(man_text).map_err(|err| vcs_err(format!("parse manifest: {err}")))
}

/// Deterministically canonicalize a [`TypeUidMap`], normalizing leading-zero decimal keys (e.g.,
/// `"02"` -> `"2"`), deduplicating any UID mapped to multiple [`TypeId`]s (keeping the lowest ID),
/// and reassigning fresh monotonic IDs for any colliding numeric keys. Returns the number of
/// repaired entries (`0` when already canonical).
pub(crate) fn canonicalize_type_uid_map(map: &mut TypeUidMap) -> Result<usize, AgentError> {
    struct ParsedUidEntry {
        raw_key: String,
        id: u64,
        uid: String,
    }
    let mut entries = Vec::with_capacity(map.id_to_uid.len());
    for (k, uid) in &map.id_to_uid {
        let id: u64 = k
            .parse()
            .map_err(|err| vcs_err(format!("invalid TypeId key `{k}` in type_uids.toml: {err}")))?;
        entries.push(ParsedUidEntry {
            raw_key: k.clone(),
            id,
            uid: uid.clone(),
        });
    }
    entries.sort_by(|a, b| {
        a.id.cmp(&b.id)
            .then_with(|| a.raw_key.cmp(&b.raw_key))
            .then_with(|| a.uid.cmp(&b.uid))
    });
    let mut clean: BTreeMap<u64, String> = BTreeMap::new();
    let mut seen_uids: BTreeSet<String> = BTreeSet::new();
    let mut colliding: Vec<String> = Vec::new();
    let mut repairs = 0usize;
    let mut max_id = 0u64;
    for e in entries {
        if e.id != 0 && e.raw_key != e.id.to_string() {
            repairs += 1;
        }
        if !seen_uids.insert(e.uid.clone()) {
            repairs += 1;
            continue;
        }
        if e.id == 0 || clean.contains_key(&e.id) {
            repairs += 1;
            colliding.push(e.uid);
        } else {
            max_id = max_id.max(e.id);
            let _prev = clean.insert(e.id, e.uid);
        }
    }
    for uid in colliding {
        loop {
            max_id = max_id
                .checked_add(1)
                .ok_or_else(|| vcs_err("TypeId overflow while repairing type_uids.toml"))?;
            if let std::collections::btree_map::Entry::Vacant(slot) = clean.entry(max_id) {
                let _ref = slot.insert(uid);
                break;
            }
        }
    }
    if repairs > 0 {
        map.id_to_uid = clean
            .into_iter()
            .map(|(id, uid)| (id.to_string(), uid))
            .collect();
    }
    Ok(repairs)
}

/// Canonicalize `targets/<target_id>/type_uids.toml` on disk if it contains duplicate or
/// non-canonical [`TypeId`] entries. Returns the number of repaired entries.
pub(crate) fn repair_type_uids_on_disk(
    project_root: &Path,
    target_id: &TargetId,
) -> Result<usize, AgentError> {
    let uid_path = project_root
        .join("targets")
        .join(target_id.as_str())
        .join("type_uids.toml");
    if !uid_path.is_file() {
        return Ok(0);
    }
    let bytes = read_file_bounded(&uid_path, MAX_SHARD_BYTES)?;
    let text = core::str::from_utf8(&bytes)
        .map_err(|err| vcs_err(format!("non-UTF-8 type_uids.toml: {err}")))?;
    let mut map: TypeUidMap =
        toml::from_str(text).map_err(|err| vcs_err(format!("invalid type_uids.toml: {err}")))?;
    let repairs = canonicalize_type_uid_map(&mut map)?;
    if repairs > 0 {
        let rendered = toml::to_string_pretty(&map)
            .map_err(|err| vcs_err(format!("serialize type_uids.toml: {err}")))?;
        atomic_write_file(&uid_path, rendered.as_bytes())?;
    }
    Ok(repairs)
}

/// Collect and parse every TOML shard file belonging to `kind` under `prefix/shards/<kind>/`.
pub(crate) fn collect_shard_kind(
    tree: &ShardTree,
    prefix: &str,
    kind: &str,
) -> Result<BTreeMap<String, toml::Value>, AgentError> {
    let kp = format!("{prefix}/shards/{kind}/");
    let mut out = BTreeMap::new();
    for (rel, bytes) in tree.range(kp.clone()..) {
        if !rel.starts_with(&kp) {
            break;
        }
        if !rel.ends_with(".toml") {
            continue;
        }
        for (k, v) in parse_shard_toml(bytes, rel)? {
            let _p = out.insert(k, v);
        }
    }
    Ok(out)
}

/// Reconstruct a [`ProgramDb`] for `target_id` from an in-memory [`ShardTree`] (and optional CAS
/// blob store at `project_root/blobs/`).
pub(crate) fn deserialize_tree_to_program(
    tree: &ShardTree,
    target_id: &str,
    project_root: Option<&Path>,
) -> Result<(ProgramDb, TargetManifest), AgentError> {
    deserialize_tree_to_program_with_options(tree, target_id, project_root, false)
}

/// Reconstruct a [`ProgramDb`] for `target_id` from an in-memory [`ShardTree`].
///
/// When `metadata_only` is `true`, segments whose backing CAS `blobs/` file is absent are loaded
/// with empty placeholder byte payloads so Layer 1/2 semantic diffs succeed on machines without
/// untracked raw binaries.
pub(crate) fn deserialize_tree_to_program_with_options(
    tree: &ShardTree,
    target_id: &str,
    project_root: Option<&Path>,
    metadata_only: bool,
) -> Result<(ProgramDb, TargetManifest), AgentError> {
    let prefix = format!("targets/{target_id}");
    let man_bytes = tree
        .get(&format!("{prefix}/manifest.toml"))
        .ok_or_else(|| vcs_err(format!("target `{target_id}` missing manifest.toml")))?;
    let man_text =
        core::str::from_utf8(man_bytes).map_err(|err| vcs_err(format!("manifest UTF-8: {err}")))?;
    let manifest: TargetManifest =
        toml::from_str(man_text).map_err(|err| vcs_err(format!("parse manifest: {err}")))?;

    let blob_bytes: Option<Vec<u8>> = if metadata_only {
        None
    } else {
        match (&manifest.blob_digest, project_root) {
            (Some(digest), Some(root)) => {
                let p = blob_cas_path(root, digest)?;
                if p.is_file() {
                    let data = read_file_bounded(&p, MAX_BLOB_BYTES)?;
                    if hex32(blake3::hash(&data).as_bytes()) != *digest {
                        return Err(vcs_err(format!("CAS blob digest mismatch for {digest}")));
                    }
                    Some(data)
                } else {
                    None
                }
            }
            _ => None,
        }
    };

    let collect_kind = |kind: &str| collect_shard_kind(tree, &prefix, kind);

    let mut db = open_db_with_spaces(tree, &prefix, manifest.arch, manifest.endian)?;
    let mut tx = db.begin();

    // 1. Segments.
    for (k, v) in collect_kind("segments")? {
        let rec: ShardSegment = v
            .try_into()
            .map_err(|err| vcs_err(format!("decode segment `{k}`: {err}")))?;
        let start = parse_u64_hex(&rec.start)?;
        let end = parse_u64_hex(&rec.end)?;
        let range = AddrRange::new(AddressSpaceId(rec.space), start, end)?;
        let bytes = if let Some(ref hex) = rec.bytes_hex {
            crate::codec::decode_hex(hex)?
        } else if let Some(ref digest) = rec.bytes_digest {
            if metadata_only {
                Vec::new()
            } else {
                let root = project_root.ok_or_else(|| {
                    vcs_err(format!(
                        "segment `{}` requires CAS root to read blob {digest}",
                        rec.name
                    ))
                })?;
                let p = blob_cas_path(root, digest)?;
                let data = read_file_bounded(&p, MAX_BLOB_BYTES)?;
                if hex32(blake3::hash(&data).as_bytes()) != *digest {
                    return Err(vcs_err(format!(
                        "segment `{}` CAS blob digest mismatch for {digest}",
                        rec.name
                    )));
                }
                data
            }
        } else if let (Some(fo), Some(blob)) = (rec.file_offset, blob_bytes.as_deref()) {
            let s = usize::try_from(fo).unwrap_or(usize::MAX);
            let len = usize::try_from(rec.bytes_len).unwrap_or(0);
            if s.checked_add(len).is_some_and(|e| e <= blob.len()) {
                blob[s..s + len].to_vec()
            } else {
                return Err(vcs_err(format!(
                    "segment `{}` range [{fo}..+{len}] exceeds backing blob ({} B)",
                    rec.name,
                    blob.len()
                )));
            }
        } else if rec.bytes_len == 0 || rec.zero_fill || metadata_only {
            Vec::new()
        } else {
            return Err(vcs_err(format!(
                "segment `{}` ({} B) has no inline bytes, CAS digest, or backing blob",
                rec.name, rec.bytes_len
            )));
        };
        let perms = Perms::from_bits_truncate(rec.perms);
        let seg = Segment::new(
            range,
            perms,
            rec.name,
            rec.file_offset,
            rec.zero_fill,
            bytes,
            rec.provenance.to_core()?,
        )?;
        tx.add_segment(seg)?;
    }

    // 2. Types (cycle-safe two-phase decoding preserving persisted `TypeId`s from `type_uids.toml`).
    let mut persisted_uid_to_id: BTreeMap<String, TypeId> = BTreeMap::new();
    let mut reserved_ids: BTreeSet<TypeId> = BTreeSet::new();
    if let Some(uid_bytes) = tree.get(&format!("{prefix}/type_uids.toml")) {
        let text = core::str::from_utf8(uid_bytes)
            .map_err(|err| vcs_err(format!("non-UTF-8 type_uids.toml: {err}")))?;
        let map: TypeUidMap = toml::from_str(text)
            .map_err(|err| vcs_err(format!("invalid type_uids.toml: {err}")))?;
        let mut parsed: Vec<(u64, &str)> = Vec::with_capacity(map.id_to_uid.len());
        for (k, uid) in &map.id_to_uid {
            let id_num: u64 = k.parse().map_err(|err| {
                vcs_err(format!("invalid TypeId key `{k}` in type_uids.toml: {err}"))
            })?;
            if id_num == 0 {
                return Err(vcs_err("reserved TypeId `0` in type_uids.toml"));
            }
            parsed.push((id_num, uid.as_str()));
        }
        parsed.sort_unstable_by_key(|&(id_num, _)| id_num);
        for (id_num, uid) in parsed {
            let tid = TypeId(id_num);
            if let Some(prev) = persisted_uid_to_id.insert(uid.to_owned(), tid) {
                if prev != tid {
                    return Err(vcs_err(format!(
                        "duplicate type UID `{uid}` mapped to both {prev:?} and {tid:?} in type_uids.toml"
                    )));
                }
            } else if !reserved_ids.insert(tid) {
                return Err(vcs_err(format!(
                    "duplicate numeric {tid:?} mapped to multiple UIDs in type_uids.toml"
                )));
            }
        }
    }
    let mut next_free_cursor: u64 = 1;
    let alloc_type_id = |uid: &str,
                         reserved: &mut BTreeSet<TypeId>,
                         cursor: &mut u64|
     -> Result<TypeId, AgentError> {
        if let Some(&tid) = persisted_uid_to_id.get(uid) {
            return Ok(tid);
        }
        loop {
            let cand = TypeId(*cursor);
            *cursor = cursor
                .checked_add(1)
                .ok_or_else(|| vcs_err("TypeId space exhausted during deserialization"))?;
            if cand.0 != 0 && reserved.insert(cand) {
                return Ok(cand);
            }
        }
    };

    let mut raw_types: BTreeMap<String, ShardType> = BTreeMap::new();
    for (k, v) in collect_kind("types")? {
        let rec: ShardType = v
            .try_into()
            .map_err(|err| vcs_err(format!("decode type `{k}`: {err}")))?;
        let _p = raw_types.insert(rec.uid.clone(), rec);
    }
    let mut uid_to_id: BTreeMap<String, TypeId> = BTreeMap::new();
    for (uid, rec) in &raw_types {
        match &rec.def {
            ShardTypeDef::Struct { name, .. }
            | ShardTypeDef::Opaque { name }
            | ShardTypeDef::Union { name, .. } => {
                let slot = alloc_type_id(uid, &mut reserved_ids, &mut next_free_cursor)?;
                tx.put_type_with_id(slot, TypeDef::Opaque { name: name.clone() })?;
                let _p = uid_to_id.insert(uid.clone(), slot);
            }
            _ => {}
        }
    }
    // Resolve non-aggregate types in deterministic `O((T + E) log T)` Kahn topological order
    // (all structs/unions/opaques are pre-declared above).
    let pending_uids: Vec<&str> = raw_types
        .keys()
        .filter(|uid| !uid_to_id.contains_key(uid.as_str()))
        .map(String::as_str)
        .collect();
    let order = kahn_topo_order(
        &pending_uids,
        |uid| {
            raw_types
                .get(*uid)
                .map_or_else(Vec::new, |rec| non_agg_shard_type_deps(&rec.def))
        },
        |uid| uid_to_id.contains_key(*uid),
    );
    for uid in order.ordered {
        if let Some(rec) = raw_types.get(uid)
            && let Some(def) = try_decode_non_agg(&rec.def, &uid_to_id)?
        {
            let id = alloc_type_id(uid, &mut reserved_ids, &mut next_free_cursor)?;
            tx.put_type_with_id(id, def)?;
            let _p = uid_to_id.insert(uid.to_owned(), id);
        }
    }
    for (uid, rec) in &raw_types {
        let Some(&slot) = uid_to_id.get(uid) else {
            return Err(vcs_err(format!(
                "unresolved or dangling type UID `{uid}` in target `{target_id}`"
            )));
        };
        match &rec.def {
            ShardTypeDef::Struct {
                fields,
                size,
                align,
                is_packed,
                ..
            } => {
                let mut fdefs = Vec::with_capacity(fields.len());
                for f in fields {
                    let &fty = uid_to_id.get(&f.type_uid).ok_or_else(|| {
                        vcs_err(format!(
                            "dangling field type UID `{}` in `{uid}`",
                            f.type_uid
                        ))
                    })?;
                    fdefs.push(FieldDef {
                        name: f.name.clone(),
                        offset: f.offset,
                        ty: fty,
                    });
                }
                tx.define_struct(slot, fdefs, *size, *align, *is_packed)?;
            }
            ShardTypeDef::Union {
                fields,
                size,
                align,
                ..
            } => {
                let mut fdefs = Vec::with_capacity(fields.len());
                for f in fields {
                    let &fty = uid_to_id.get(&f.type_uid).ok_or_else(|| {
                        vcs_err(format!(
                            "dangling field type UID `{}` in `{uid}`",
                            f.type_uid
                        ))
                    })?;
                    fdefs.push(FieldDef {
                        name: f.name.clone(),
                        offset: f.offset,
                        ty: fty,
                    });
                }
                tx.define_union(slot, fdefs, *size, *align)?;
            }
            _ => {}
        }
    }

    // 3. Functions (pre-reserve distinct non-zero `FuncId`s so concurrent multi-user additions at
    //    distinct entry addresses with the same numeric `FuncId` never overwrite one another).
    let mut raw_funcs: Vec<(String, ShardFunction)> = Vec::new();
    let mut reserved_func_ids: BTreeSet<u64> = BTreeSet::new();
    for (k, v) in collect_kind("functions")? {
        let rec: ShardFunction = v
            .try_into()
            .map_err(|err| vcs_err(format!("decode function `{k}`: {err}")))?;
        if rec.id != 0 {
            let _ins = reserved_func_ids.insert(rec.id);
        }
        raw_funcs.push((k, rec));
    }
    let mut assigned_func_ids: BTreeSet<u64> = BTreeSet::new();
    let mut next_func_cursor = 1u64;
    for (k, rec) in raw_funcs {
        let entry = Address::new(AddressSpaceId(rec.space), parse_u64_hex(&rec.entry)?);
        let sig = match rec.signature_uid {
            Some(ref uid) => Some(*uid_to_id.get(uid).ok_or_else(|| {
                vcs_err(format!("dangling signature UID `{uid}` on function `{k}`"))
            })?),
            None => None,
        };
        let fid_raw = if rec.id != 0 && assigned_func_ids.insert(rec.id) {
            rec.id
        } else {
            loop {
                let cand = next_func_cursor;
                next_func_cursor = next_func_cursor
                    .checked_add(1)
                    .ok_or_else(|| vcs_err("FuncId space exhausted during deserialization"))?;
                if reserved_func_ids.insert(cand) && assigned_func_ids.insert(cand) {
                    break cand;
                }
            }
        };
        let func = Function::new(
            gndli_core::FuncId(fid_raw),
            entry,
            rec.name,
            rec.provenance.to_core()?,
        )
        .with_size(rec.size)
        .with_signature(sig)
        .with_noreturn(rec.is_noreturn)
        .with_thunk(rec.is_thunk)
        .with_calling_conv(rec.calling_conv);
        tx.put_function(func)?;
    }

    // 4. Symbols (same collision-safe `SymbolId` assignment across concurrent users).
    let mut raw_syms: Vec<(String, ShardSymbol)> = Vec::new();
    let mut reserved_sym_ids: BTreeSet<u64> = BTreeSet::new();
    for (k, v) in collect_kind("symbols")? {
        let rec: ShardSymbol = v
            .try_into()
            .map_err(|err| vcs_err(format!("decode symbol `{k}`: {err}")))?;
        if rec.id != 0 {
            let _ins = reserved_sym_ids.insert(rec.id);
        }
        raw_syms.push((k, rec));
    }
    let mut assigned_sym_ids: BTreeSet<u64> = BTreeSet::new();
    let mut sym_import_map = SymbolImportMap::default();
    let mut next_sym_cursor = 1u64;
    for (k, rec) in raw_syms {
        let addr = Address::new(AddressSpaceId(rec.space), parse_u64_hex(&rec.addr)?);
        let ty =
            match rec.type_uid {
                Some(ref uid) => Some(*uid_to_id.get(uid).ok_or_else(|| {
                    vcs_err(format!("dangling type UID `{uid}` on symbol `{k}`"))
                })?),
                None => None,
            };
        let sid_raw = if rec.id != 0 && assigned_sym_ids.insert(rec.id) {
            rec.id
        } else {
            loop {
                let cand = next_sym_cursor;
                next_sym_cursor = next_sym_cursor
                    .checked_add(1)
                    .ok_or_else(|| vcs_err("SymbolId space exhausted during deserialization"))?;
                if reserved_sym_ids.insert(cand) && assigned_sym_ids.insert(cand) {
                    break cand;
                }
            }
        };
        let sym_id = SymbolId(sid_raw);
        let _pk = sym_import_map.key_to_id.insert(k, sym_id);
        if rec.id != 0 {
            let _pi = sym_import_map.id_remap.entry(rec.id).or_insert(sym_id);
        }
        let sym = Symbol {
            id: sym_id,
            name: rec.name,
            addr,
            size: rec.size,
            kind: rec.kind,
            ty,
            provenance: rec.provenance.to_core()?,
        };
        tx.put_symbol(sym)?;
    }

    // 5. Annotations (`comments`, `bookmarks`, `alloc_detect`).
    for kind in ["comments", "bookmarks", "alloc_detect"] {
        for (k, v) in collect_kind(kind)? {
            let rec: ShardAnnotation = v
                .try_into()
                .map_err(|err| vcs_err(format!("decode annotation `{k}`: {err}")))?;
            let addr = Address::new(AddressSpaceId(rec.space), parse_u64_hex(&rec.addr)?);
            tx.put_annotation(Annotation {
                addr,
                key: rec.key,
                text: rec.text,
                provenance: rec.provenance.to_core()?,
            })?;
        }
    }

    // 6. Xrefs (indirect edges).
    for (k, v) in collect_kind("xrefs")? {
        let rec: ShardXref = v
            .try_into()
            .map_err(|err| vcs_err(format!("decode xref `{k}`: {err}")))?;
        let from = Address::new(AddressSpaceId(rec.from_space), parse_u64_hex(&rec.from)?);
        let to = Address::new(AddressSpaceId(rec.to_space), parse_u64_hex(&rec.to)?);
        tx.put_indirect_edge(gndli_core::IndirectEdge {
            from,
            to,
            provenance: rec.provenance.to_core()?,
        })?;
    }

    // 7. Optional relocations, context paints, and call fixups (absent in older repositories).
    import_extra_shards(tree, &prefix, &sym_import_map, &mut tx)?;

    let _rev = tx.commit()?;
    Ok((db, manifest))
}

/// Read all tracked files for `target_id` from `project_root` and reconstruct its [`ProgramDb`].
pub fn import_dir_to_program(
    project_root: &Path,
    target_id: &TargetId,
) -> Result<(ProgramDb, TargetManifest), AgentError> {
    let tid = target_id.as_str();
    let target_dir = project_root.join("targets").join(tid);
    let mut tree = ShardTree::new();
    let mut stack = vec![target_dir];
    while let Some(cur) = stack.pop() {
        if !cur.is_dir() {
            continue;
        }
        for entry in fs::read_dir(&cur)? {
            let entry = entry?;
            let p = entry.path();
            let ft = entry.file_type()?;
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                stack.push(p);
            } else if ft.is_file() && p.extension().and_then(|e| e.to_str()) == Some("toml") {
                let rel = p
                    .strip_prefix(project_root)
                    .map_err(|err| vcs_err(format!("strip_prefix: {err}")))?
                    .to_str()
                    .ok_or_else(|| vcs_err("non-UTF-8 path"))?
                    .replace('\\', "/");
                let _pr = tree.insert(rel, read_file_bounded(&p, MAX_SHARD_BYTES)?);
            }
        }
    }
    deserialize_tree_to_program(&tree, tid, Some(project_root))
}

/// Read all tracked files (`soc_topology.toml` + `targets/**/*.toml`) from `root`.
pub(crate) fn read_tracked_tree(root: &Path) -> Result<ShardTree, AgentError> {
    let mut tree = ShardTree::new();
    let topo = root.join("soc_topology.toml");
    if topo.is_file() {
        let _p = tree.insert(
            "soc_topology.toml".to_owned(),
            read_file_bounded(&topo, MAX_SHARD_BYTES)?,
        );
    }
    let targets = root.join("targets");
    if targets.is_dir() {
        let mut stack = vec![targets];
        while let Some(cur) = stack.pop() {
            for entry in fs::read_dir(&cur)? {
                let entry = entry?;
                let p = entry.path();
                let ft = entry.file_type()?;
                if ft.is_symlink() {
                    continue;
                }
                if ft.is_dir() {
                    stack.push(p);
                } else if ft.is_file() && p.extension().and_then(|e| e.to_str()) == Some("toml") {
                    let rel = p
                        .strip_prefix(root)
                        .map_err(|err| vcs_err(format!("strip_prefix: {err}")))?
                        .to_str()
                        .ok_or_else(|| vcs_err("non-UTF-8 path"))?
                        .replace('\\', "/");
                    let _pr = tree.insert(rel, read_file_bounded(&p, MAX_SHARD_BYTES)?);
                }
            }
        }
    }
    Ok(tree)
}
