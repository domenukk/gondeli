//! Disposable local `.gndli/index.redb` MVCC cache & per-commit CAS ref index.
//!
//! May be deleted at any time and deterministically rebuilt from the on-disk TOML shards of the
//! active `jj` commit.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use redb::{Database, ReadableDatabase, ReadableTable, TableDefinition, WriteTransaction};
use serde::{Deserialize, Serialize};

use crate::error::AgentError;
use crate::vcs::{
    MAX_SHARD_BYTES, TempPathGuard, create_temp_file_exclusive, hex32, read_file_bounded,
    reject_symlink, sync_dir_best_effort, vcs_err,
};

const SCHEMA_VERSION: &str = "1";
const META: TableDefinition<&str, &str> = TableDefinition::new("meta");
const SHARD_DIGESTS: TableDefinition<&str, &str> = TableDefinition::new("shard_digests");
const ENTRIES: TableDefinition<&str, &str> = TableDefinition::new("entries");
const BY_NAME: TableDefinition<&str, &str> = TableDefinition::new("by_name");
const CAS_REFS: TableDefinition<&str, &str> = TableDefinition::new("cas_refs");

fn rerr(err: impl std::fmt::Display) -> AgentError {
    vcs_err(format!("redb index: {err}"))
}

fn ensure_not_symlink_or_dir(path: &Path) -> Result<(), AgentError> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            Err(vcs_err("refusing to overwrite symlink index.redb"))
        }
        Ok(meta) if meta.is_dir() => Err(vcs_err("refusing to overwrite directory index.redb")),
        Ok(_) => Ok(()),
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
        Err(err) => Err(AgentError::Io(err)),
    }
}

struct BuiltIndexTables {
    meta: BTreeMap<String, String>,
    shard_digests: BTreeMap<String, String>,
    entries: BTreeMap<String, String>,
    by_name: BTreeMap<String, String>,
    cas_refs: BTreeMap<String, String>,
    shard_count: usize,
}

fn hash_sorted_table(hasher: &mut blake3::Hasher, label: &str, rows: &BTreeMap<String, String>) {
    let _hl = hasher.update(label.as_bytes());
    let _h0 = hasher.update(&[0]);
    let _hc = hasher.update(&(rows.len() as u64).to_le_bytes());
    for (k, v) in rows {
        let _hk1 = hasher.update(&(k.len() as u64).to_le_bytes());
        let _hk2 = hasher.update(k.as_bytes());
        let _hv1 = hasher.update(&(v.len() as u64).to_le_bytes());
        let _hv2 = hasher.update(v.as_bytes());
    }
}

fn write_sorted_table(
    write_txn: &WriteTransaction,
    def: TableDefinition<&str, &str>,
    rows: &BTreeMap<String, String>,
) -> Result<(), AgentError> {
    let mut tbl = write_txn.open_table(def).map_err(rerr)?;
    for (k, v) in rows {
        let _prev = tbl.insert(k.as_str(), v.as_str()).map_err(rerr)?;
    }
    Ok(())
}

fn build_index_tables(
    tree: &BTreeMap<String, Vec<u8>>,
    head_commit: &str,
) -> Result<BuiltIndexTables, AgentError> {
    let mut meta = BTreeMap::new();
    let _p1 = meta.insert("schema_version".to_owned(), SCHEMA_VERSION.to_owned());
    let _p2 = meta.insert("head_commit".to_owned(), head_commit.to_owned());
    let mut shard_digests = BTreeMap::new();
    let mut entries = BTreeMap::new();
    let mut by_name = BTreeMap::new();
    let mut cas_refs = BTreeMap::new();
    let mut shard_count = 0usize;

    for (rel, bytes) in tree {
        let digest = blake3::hash(bytes);
        let d_hex = hex32(digest.as_bytes());
        let _pd = shard_digests.insert(rel.clone(), d_hex);

        let parts: Vec<&str> = rel.split('/').collect();
        if parts.len() == 3 && parts[0] == "targets" && parts[2] == "manifest.toml" {
            let target_id = parts[1];
            if let Ok(text) = core::str::from_utf8(bytes)
                && let Ok(val) = toml::from_str::<toml::Value>(text)
                && let Some(blob) = val.get("blob_digest").and_then(toml::Value::as_str)
                && !blob.is_empty()
            {
                let cas_key = format!("{head_commit}:{target_id}");
                let _pc = cas_refs.insert(cas_key, blob.to_owned());
            }
        } else if parts.len() == 5
            && parts[0] == "targets"
            && parts[2] == "shards"
            && rel.ends_with(".toml")
        {
            shard_count += 1;
            let target_id = parts[1];
            let kind = parts[3];
            let text = core::str::from_utf8(bytes)
                .map_err(|err| vcs_err(format!("non-UTF-8 shard `{rel}`: {err}")))?;
            let table: toml::Table = toml::from_str(text)
                .map_err(|err| vcs_err(format!("invalid TOML shard `{rel}`: {err}")))?;
            for (k, v) in &table {
                let ekey = format!("{target_id}:{kind}:{k}");
                let rendered = toml::to_string(v).unwrap_or_default();
                let _pe = entries.insert(ekey.clone(), rendered);
                if let Some(name) = v.get("name").and_then(toml::Value::as_str)
                    && !name.is_empty()
                {
                    let nkey = format!("{target_id}:{name}:{k}");
                    let _pn = by_name.insert(nkey, ekey);
                }
            }
        }
    }

    Ok(BuiltIndexTables {
        meta,
        shard_digests,
        entries,
        by_name,
        cas_refs,
        shard_count,
    })
}

/// Statistics produced by [`ProjectIndexCache::rebuild_from_root`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexStats {
    /// `jj` commit ID recorded in `meta.head_commit`.
    pub head_commit: String,
    /// Number of shard files hashed and indexed.
    pub shard_count: usize,
    /// Number of individual shard table entries indexed.
    pub entry_count: usize,
    /// Number of `(commit, target) -> blob_digest` CAS references recorded.
    pub cas_ref_count: usize,
    /// Canonical BLAKE3 digest over every sorted `(table, key, value)` row in the rebuilt cache.
    pub digest_hex: String,
}

/// Disposable `redb`-backed MVCC query cache stored at `<project>/.gndli/index.redb`.
pub struct ProjectIndexCache {
    path: PathBuf,
}

impl ProjectIndexCache {
    /// Bind to `<path>` (does not create or open the file until a method is called).
    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// Return the underlying `.redb` file path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Delete any existing index file and deterministically rebuild it from the tracked TOML
    /// shards (`soc_topology.toml` + `targets/**`) under `project_root`.
    pub fn rebuild_from_root(
        &self,
        project_root: &Path,
        head_commit: &str,
    ) -> Result<IndexStats, AgentError> {
        let mut tracked: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        let topo_path = project_root.join("soc_topology.toml");
        if topo_path.is_file() {
            let bytes = read_file_bounded(&topo_path, MAX_SHARD_BYTES)?;
            let _prev = tracked.insert("soc_topology.toml".to_owned(), bytes);
        }
        let targets_dir = project_root.join("targets");
        if targets_dir.is_dir() {
            collect_toml_files(&targets_dir, project_root, &mut tracked)?;
        }
        self.rebuild_from_tree(&tracked, head_commit)
    }

    /// Atomically rebuild the index file from an in-memory `ShardTree` (`rel_path -> TOML bytes`)
    /// into a unique sibling temporary file and swap it over `self.path`.
    ///
    /// Computes the canonical digest directly from the sorted in-memory rows without reopening or
    /// rescanning the freshly written `redb` database.
    pub fn rebuild_from_tree(
        &self,
        tree: &BTreeMap<String, Vec<u8>>,
        head_commit: &str,
    ) -> Result<IndexStats, AgentError> {
        let parent = match self.path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
            _ => PathBuf::from("."),
        };
        reject_symlink(&parent, "write index.redb inside")?;
        ensure_not_symlink_or_dir(&self.path)?;

        // Parse and validate every shard before touching disk so an invalid tree leaves any
        // previous index intact.
        let built = build_index_tables(tree, head_commit)?;

        let stem = self
            .path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("index.redb");
        let tmp = create_temp_file_exclusive(&parent, stem)?;
        let tmp_path = tmp.path.clone();
        drop(tmp.file);
        let mut guard = TempPathGuard::file(tmp_path.clone());

        let db = Database::create(&tmp_path).map_err(rerr)?;
        let write_txn = db.begin_write().map_err(rerr)?;
        write_sorted_table(&write_txn, META, &built.meta)?;
        write_sorted_table(&write_txn, SHARD_DIGESTS, &built.shard_digests)?;
        write_sorted_table(&write_txn, ENTRIES, &built.entries)?;
        write_sorted_table(&write_txn, BY_NAME, &built.by_name)?;
        write_sorted_table(&write_txn, CAS_REFS, &built.cas_refs)?;
        write_txn.commit().map_err(rerr)?;
        db.close().map_err(rerr)?;

        ensure_not_symlink_or_dir(&self.path)?;
        fs::rename(&tmp_path, &self.path)?;
        guard.disarm();
        sync_dir_best_effort(&parent)?;

        let mut hasher = blake3::Hasher::new();
        let _h = hasher.update(b"gndli::index_redb::v1\0");
        hash_sorted_table(&mut hasher, "meta", &built.meta);
        hash_sorted_table(&mut hasher, "shard_digests", &built.shard_digests);
        hash_sorted_table(&mut hasher, "entries", &built.entries);
        hash_sorted_table(&mut hasher, "by_name", &built.by_name);
        hash_sorted_table(&mut hasher, "cas_refs", &built.cas_refs);

        Ok(IndexStats {
            head_commit: head_commit.to_owned(),
            shard_count: built.shard_count,
            entry_count: built.entries.len(),
            cas_ref_count: built.cas_refs.len(),
            digest_hex: hex32(hasher.finalize().as_bytes()),
        })
    }

    /// Compute a canonical BLAKE3 digest across every sorted `(table, key, value)` entry stored in
    /// the database (independent of `redb` internal B-tree page allocation order).
    pub fn canonical_digest(&self) -> Result<String, AgentError> {
        let db = Database::open(&self.path).map_err(rerr)?;
        let read_txn = db.begin_read().map_err(rerr)?;
        let mut hasher = blake3::Hasher::new();
        let _h = hasher.update(b"gndli::index_redb::v1\0");
        for (label, def) in [
            ("meta", META),
            ("shard_digests", SHARD_DIGESTS),
            ("entries", ENTRIES),
            ("by_name", BY_NAME),
            ("cas_refs", CAS_REFS),
        ] {
            let tbl = read_txn.open_table(def).map_err(rerr)?;
            let mut rows: BTreeMap<String, String> = BTreeMap::new();
            for item in tbl.iter().map_err(rerr)? {
                let (k, v) = item.map_err(rerr)?;
                let _p = rows.insert(k.value().to_owned(), v.value().to_owned());
            }
            hash_sorted_table(&mut hasher, label, &rows);
        }
        Ok(hex32(hasher.finalize().as_bytes()))
    }

    /// Return the recorded `head_commit` string, if present.
    pub fn head_commit(&self) -> Result<Option<String>, AgentError> {
        if !self.path.is_file() {
            return Ok(None);
        }
        let db = Database::open(&self.path).map_err(rerr)?;
        let read_txn = db.begin_read().map_err(rerr)?;
        let tbl = read_txn.open_table(META).map_err(rerr)?;
        Ok(tbl
            .get("head_commit")
            .map_err(rerr)?
            .map(|g| g.value().to_owned()))
    }

    /// Look up indexed entry keys matching `name` inside `target_id`.
    pub fn lookup_by_name(&self, target_id: &str, name: &str) -> Result<Vec<String>, AgentError> {
        let db = Database::open(&self.path).map_err(rerr)?;
        let read_txn = db.begin_read().map_err(rerr)?;
        let tbl = read_txn.open_table(BY_NAME).map_err(rerr)?;
        let prefix = format!("{target_id}:{name}:");
        let mut out = Vec::new();
        for item in tbl.range(prefix.as_str()..).map_err(rerr)? {
            let (k, v) = item.map_err(rerr)?;
            if !k.value().starts_with(&prefix) {
                break;
            }
            out.push(v.value().to_owned());
        }
        out.sort();
        Ok(out)
    }

    /// Look up a shard entry's serialized TOML snippet by composite key `"<target>:<kind>:<key>"`.
    pub fn lookup_entry(&self, composite_key: &str) -> Result<Option<String>, AgentError> {
        let db = Database::open(&self.path).map_err(rerr)?;
        let read_txn = db.begin_read().map_err(rerr)?;
        let tbl = read_txn.open_table(ENTRIES).map_err(rerr)?;
        Ok(tbl
            .get(composite_key)
            .map_err(rerr)?
            .map(|g| g.value().to_owned()))
    }
}

fn collect_toml_files(
    dir: &Path,
    root: &Path,
    out: &mut BTreeMap<String, Vec<u8>>,
) -> Result<(), AgentError> {
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let mut entries: Vec<_> = fs::read_dir(&cur)?.collect::<Result<Vec<_>, _>>()?;
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let path = entry.path();
            let ft = entry.file_type()?;
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                stack.push(path);
            } else if ft.is_file() && path.extension().and_then(|e| e.to_str()) == Some("toml") {
                let rel = path
                    .strip_prefix(root)
                    .map_err(|err| vcs_err(format!("strip_prefix: {err}")))?;
                let rel_str = rel
                    .to_str()
                    .ok_or_else(|| vcs_err("non-UTF-8 path in project tree"))?
                    .replace('\\', "/");
                let bytes = read_file_bounded(&path, MAX_SHARD_BYTES)?;
                let _prev = out.insert(rel_str, bytes);
            }
        }
    }
    Ok(())
}
