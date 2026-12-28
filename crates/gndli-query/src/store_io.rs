//! Versioned, deterministic, BLAKE3-authenticated persistence for [`FactStore`] and incremental
//! cross-binary [`FleetIndex`] caches.
//!
//! Wire format (both [`FactStore`] and [`FleetManifest`]):
//! - `8` bytes magic (`b"GNDLIFST"` for `FactStore`, `b"GNDLIFLT"` for `FleetManifest`)
//! - `2` bytes little-endian format version (`STORE_FORMAT_VERSION = 1`)
//! - `2` bytes little-endian reserved (`0`, non-zero rejected)
//! - `4` bytes little-endian flags (`0`, non-zero rejected)
//! - `32` bytes BLAKE3 checksum of `(magic || version || reserved || flags || payload_len || payload)`
//! - `8` bytes little-endian `payload_len`
//! - `postcard`-encoded canonical payload
//!
//! Decoding is fail-closed: truncated, oversized, bad-magic, unsupported-version, non-zero
//! reserved/flags, trailing-byte, checksum-mismatched, duplicate-key, or out-of-order payloads
//! always return `Err(QueryError::CodecError(..))` with zero silent fallback.
//!
//! Byte codecs work unconditionally on `wasm32-unknown-unknown`; filesystem helpers and the
//! directory-backed [`FleetIndex`] are gated behind `#[cfg(not(target_arch = "wasm32"))]`.

use core::cmp::Ordering;
#[cfg(not(target_arch = "wasm32"))]
use core::fmt::Write as _;
use std::collections::{BTreeMap, BTreeSet};
#[cfg(not(target_arch = "wasm32"))]
use std::fs::{self, File};
#[cfg(not(target_arch = "wasm32"))]
use std::io::Read as _;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use gndli_core::RevisionId;
use serde::{Deserialize, Serialize};

use crate::datalog::FactStore;
use crate::error::QueryError;
use crate::value::Tuple;

/// Magic header bytes identifying a serialized [`FactStore`].
pub const FACT_STORE_MAGIC: &[u8; 8] = b"GNDLIFST";

/// Magic header bytes identifying a serialized [`FleetManifest`].
pub const FLEET_MANIFEST_MAGIC: &[u8; 8] = b"GNDLIFLT";

/// Current binary framing format version.
pub const STORE_FORMAT_VERSION: u16 = 1;

/// Default maximum accepted total encoded byte size (`256 MiB`) for [`FactStore`] and
/// [`FleetManifest`] frames.
pub const DEFAULT_MAX_STORE_BYTES: usize = 256 * 1024 * 1024;

/// Fixed byte length of the authenticated frame header.
const HEADER_LEN: usize = 8 + 2 + 2 + 4 + 32 + 8;

/// Manifest filename inside a [`FleetIndex`] directory.
#[cfg(not(target_arch = "wasm32"))]
const MANIFEST_FILENAME: &str = "manifest.gfi";

/// Subdirectory inside a [`FleetIndex`] storing content-addressed [`FactStore`] blobs.
#[cfg(not(target_arch = "wasm32"))]
const STORES_DIRNAME: &str = "stores";

#[cfg(not(target_arch = "wasm32"))]
static NEXT_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Serialize)]
struct FactStoreWireRef<'a> {
    revision: RevisionId,
    relations: Vec<(&'a str, Vec<&'a Tuple>)>,
}

#[derive(Deserialize)]
struct FactStoreWireOwned {
    revision: RevisionId,
    relations: Vec<(String, Vec<Tuple>)>,
}

#[derive(Serialize)]
struct FleetManifestWireRef<'a> {
    entries: Vec<&'a FleetEntryMeta>,
}

#[derive(Deserialize)]
struct FleetManifestWireOwned {
    entries: Vec<FleetEntryMeta>,
}

impl FactStore {
    /// Encode this [`FactStore`] into a canonical, versioned, BLAKE3-authenticated byte vector.
    ///
    /// Returns [`QueryError::CodecError`] if the encoded frame exceeds [`DEFAULT_MAX_STORE_BYTES`].
    pub fn to_bytes(&self) -> Result<Vec<u8>, QueryError> {
        self.to_bytes_with_limit(DEFAULT_MAX_STORE_BYTES)
    }

    /// Encode this [`FactStore`] enforcing a custom maximum total frame size `max_bytes`.
    pub fn to_bytes_with_limit(&self, max_bytes: usize) -> Result<Vec<u8>, QueryError> {
        let relations: Vec<(&str, Vec<&Tuple>)> = self
            .relations()
            .iter()
            .map(|(name, tuples)| (name.as_str(), tuples.iter().collect()))
            .collect();
        let wire = FactStoreWireRef {
            revision: self.revision(),
            relations,
        };
        let payload = postcard::to_allocvec(&wire)
            .map_err(|err| QueryError::CodecError(format!("serialize FactStore: {err}")))?;
        encode_frame(FACT_STORE_MAGIC, &payload, max_bytes)
    }

    /// Decode and verify a [`FactStore`] encoded by [`Self::to_bytes`], enforcing
    /// [`DEFAULT_MAX_STORE_BYTES`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, QueryError> {
        Self::from_bytes_with_limit(bytes, DEFAULT_MAX_STORE_BYTES)
    }

    /// Decode and verify a [`FactStore`] enforcing a custom maximum total frame size `max_bytes`.
    pub fn from_bytes_with_limit(bytes: &[u8], max_bytes: usize) -> Result<Self, QueryError> {
        let payload = decode_frame(FACT_STORE_MAGIC, bytes, max_bytes)?;
        let (wire, trailing): (FactStoreWireOwned, &[u8]) = postcard::take_from_bytes(payload)
            .map_err(|err| QueryError::CodecError(format!("deserialize FactStore: {err}")))?;
        if !trailing.is_empty() {
            return Err(QueryError::CodecError(format!(
                "FactStore payload has {} trailing byte(s)",
                trailing.len()
            )));
        }

        let mut relations: BTreeMap<String, BTreeSet<Tuple>> = BTreeMap::new();
        for (name, raw_tuples) in wire.relations {
            if let Some(prev) = relations.keys().next_back()
                && prev.as_str() >= name.as_str()
            {
                return Err(QueryError::CodecError(format!(
                    "non-canonical or duplicate FactStore relation `{name}`"
                )));
            }
            let mut set: BTreeSet<Tuple> = BTreeSet::new();
            let mut expected_arity: Option<usize> = None;
            for tuple in raw_tuples {
                if let Some(arity) = expected_arity {
                    if tuple.len() != arity {
                        return Err(QueryError::ArityMismatch {
                            relation: name,
                            expected: arity,
                            actual: tuple.len(),
                        });
                    }
                } else {
                    expected_arity = Some(tuple.len());
                }
                if let Some(prev) = set.last()
                    && prev.cmp(&tuple) != Ordering::Less
                {
                    return Err(QueryError::CodecError(format!(
                        "non-canonical or duplicate tuple in FactStore relation `{name}`"
                    )));
                }
                let _inserted = set.insert(tuple);
            }
            let _prev = relations.insert(name, set);
        }
        Ok(Self::from_parts(wire.revision, relations))
    }

    /// Atomically serialize and write this [`FactStore`] to `path`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn save_to_path(&self, path: impl AsRef<Path>) -> Result<(), QueryError> {
        let bytes = self.to_bytes()?;
        atomic_write(path.as_ref(), &bytes)
    }

    /// Read, verify, and decode a [`FactStore`] from `path` (capped at [`DEFAULT_MAX_STORE_BYTES`]).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self, QueryError> {
        Self::load_from_path_with_limit(path, DEFAULT_MAX_STORE_BYTES)
    }

    /// Read, verify, and decode a [`FactStore`] from `path` with an explicit byte cap.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn load_from_path_with_limit(
        path: impl AsRef<Path>,
        max_bytes: usize,
    ) -> Result<Self, QueryError> {
        let bytes = read_bounded(path.as_ref(), max_bytes)?;
        Self::from_bytes_with_limit(&bytes, max_bytes)
    }
}

/// Metadata tracking a single cached binary inside a [`FleetManifest`] / [`FleetIndex`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FleetEntryMeta {
    /// Stable target label (e.g. relative path or binary name). Never used as a filesystem path.
    pub label: String,
    /// Content digest identifying the analyzed binary (and optionally the ISA `spec_digest`).
    pub binary_digest: [u8; 32],
    /// Canonical [`FactStore::digest`] of the cached fact store blob.
    pub fact_digest: [u8; 32],
    /// Total tuple count recorded in the cached [`FactStore`].
    pub fact_count: usize,
    /// [`RevisionId`] recorded inside the cached [`FactStore`].
    pub revision: RevisionId,
}

/// Serializable, deterministic manifest mapping target labels to [`FleetEntryMeta`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FleetManifest {
    /// Entries ordered deterministically by label.
    pub entries: BTreeMap<String, FleetEntryMeta>,
}

impl FleetManifest {
    /// Encode this manifest into a canonical, versioned, BLAKE3-authenticated byte vector.
    pub fn to_bytes(&self) -> Result<Vec<u8>, QueryError> {
        self.to_bytes_with_limit(DEFAULT_MAX_STORE_BYTES)
    }

    /// Encode this manifest enforcing a custom maximum total frame size `max_bytes`.
    pub fn to_bytes_with_limit(&self, max_bytes: usize) -> Result<Vec<u8>, QueryError> {
        let mut entries = Vec::with_capacity(self.entries.len());
        for (key, entry) in &self.entries {
            if key != &entry.label {
                return Err(QueryError::CodecError(format!(
                    "FleetManifest key `{key}` does not match entry label `{}`",
                    entry.label
                )));
            }
            entries.push(entry);
        }
        let wire = FleetManifestWireRef { entries };
        let payload = postcard::to_allocvec(&wire)
            .map_err(|err| QueryError::CodecError(format!("serialize FleetManifest: {err}")))?;
        encode_frame(FLEET_MANIFEST_MAGIC, &payload, max_bytes)
    }

    /// Decode and verify a manifest encoded by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, QueryError> {
        Self::from_bytes_with_limit(bytes, DEFAULT_MAX_STORE_BYTES)
    }

    /// Decode and verify a manifest enforcing a custom maximum total frame size `max_bytes`.
    pub fn from_bytes_with_limit(bytes: &[u8], max_bytes: usize) -> Result<Self, QueryError> {
        let payload = decode_frame(FLEET_MANIFEST_MAGIC, bytes, max_bytes)?;
        let (wire, trailing): (FleetManifestWireOwned, &[u8]) = postcard::take_from_bytes(payload)
            .map_err(|err| QueryError::CodecError(format!("deserialize FleetManifest: {err}")))?;
        if !trailing.is_empty() {
            return Err(QueryError::CodecError(format!(
                "FleetManifest payload has {} trailing byte(s)",
                trailing.len()
            )));
        }
        let mut entries: BTreeMap<String, FleetEntryMeta> = BTreeMap::new();
        for entry in wire.entries {
            if let Some(prev) = entries.keys().next_back()
                && prev.as_str() >= entry.label.as_str()
            {
                return Err(QueryError::CodecError(format!(
                    "non-canonical or duplicate FleetManifest label `{}`",
                    entry.label
                )));
            }
            let key = entry.label.clone();
            let _prev = entries.insert(key, entry);
        }
        Ok(Self { entries })
    }

    /// Compute a canonical 256-bit BLAKE3 digest over all manifest entries.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"gndli-query::FleetManifest::v1\0");
        hasher.update(&(self.entries.len() as u64).to_le_bytes());
        for entry in self.entries.values() {
            hasher.update(&(entry.label.len() as u64).to_le_bytes());
            hasher.update(entry.label.as_bytes());
            hasher.update(&entry.binary_digest);
            hasher.update(&entry.fact_digest);
            hasher.update(&(entry.fact_count as u64).to_le_bytes());
            hasher.update(&entry.revision.seq.to_le_bytes());
            hasher.update(&entry.revision.digest);
        }
        *hasher.finalize().as_bytes()
    }
}

/// Compute a domain-separated BLAKE3 digest of raw binary bytes for [`FleetIndex`] keying.
#[must_use]
pub fn compute_binary_digest(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"gndli-query::binary::v1\0");
    hasher.update(bytes);
    *hasher.finalize().as_bytes()
}

/// Compute a domain-separated BLAKE3 digest combining raw binary bytes and an ISA `spec_digest`
/// so cached fleet facts automatically invalidate across SLEIGH/`.sla` upgrades.
#[must_use]
pub fn compute_binary_digest_with_spec(bytes: &[u8], spec_digest: [u8; 32]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"gndli-query::binary+spec::v1\0");
    hasher.update(&spec_digest);
    hasher.update(bytes);
    *hasher.finalize().as_bytes()
}

/// Incremental, content-addressed, directory-backed cross-binary [`FactStore`] cache.
///
/// Each binary's facts are stored under `<root>/stores/<fact_digest_hex>.gfs` and indexed by
/// `<root>/manifest.gfi`. Unchanged binaries (matching `binary_digest`) are reloaded directly
/// after verifying both frame BLAKE3 checksum and [`FactStore::digest`].
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug)]
pub struct FleetIndex {
    root: PathBuf,
    manifest: FleetManifest,
    max_store_bytes: usize,
    read_only: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl FleetIndex {
    /// Open an existing [`FleetIndex`] at `dir` or initialize an empty one if absent.
    ///
    /// Treats only a genuinely absent `manifest.gfi` (`ErrorKind::NotFound`, not a dangling
    /// symlink or `EACCES`/`ENOTDIR`) as empty; corrupt/truncated/oversized files fail loudly.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, QueryError> {
        let root = dir.as_ref().to_path_buf();
        let manifest_path = root.join(MANIFEST_FILENAME);
        let manifest = match read_bounded_if_exists(&manifest_path, DEFAULT_MAX_STORE_BYTES)? {
            Some(bytes) => FleetManifest::from_bytes_with_limit(&bytes, DEFAULT_MAX_STORE_BYTES)?,
            None => FleetManifest::default(),
        };
        Ok(Self {
            root,
            manifest,
            max_store_bytes: DEFAULT_MAX_STORE_BYTES,
            read_only: false,
        })
    }

    /// Open an existing [`FleetIndex`] strictly read-only (fails if `manifest.gfi` is missing;
    /// mutating operations return `Err(QueryError::CodecError(..))`).
    pub fn open_readonly(dir: impl AsRef<Path>) -> Result<Self, QueryError> {
        let root = dir.as_ref().to_path_buf();
        let manifest_path = root.join(MANIFEST_FILENAME);
        let bytes = read_bounded(&manifest_path, DEFAULT_MAX_STORE_BYTES)?;
        let manifest = FleetManifest::from_bytes_with_limit(&bytes, DEFAULT_MAX_STORE_BYTES)?;
        Ok(Self {
            root,
            manifest,
            max_store_bytes: DEFAULT_MAX_STORE_BYTES,
            read_only: true,
        })
    }

    /// Return `true` if this index was opened via [`Self::open_readonly`].
    #[must_use]
    pub const fn is_read_only(&self) -> bool {
        self.read_only
    }

    fn ensure_writable(&self) -> Result<(), QueryError> {
        if self.read_only {
            return Err(QueryError::CodecError(
                "FleetIndex was opened read-only".to_string(),
            ));
        }
        Ok(())
    }

    /// Override the maximum encoded byte size enforced on subsequent reads and writes.
    #[must_use]
    pub const fn with_max_store_bytes(mut self, max_bytes: usize) -> Self {
        self.max_store_bytes = max_bytes;
        self
    }

    /// Borrow the root directory path.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Borrow the deterministic map of indexed binary entries.
    #[must_use]
    pub const fn entries(&self) -> &BTreeMap<String, FleetEntryMeta> {
        &self.manifest.entries
    }

    /// Borrow the underlying [`FleetManifest`].
    #[must_use]
    pub const fn manifest(&self) -> &FleetManifest {
        &self.manifest
    }

    /// Number of tracked targets in the manifest.
    #[must_use]
    pub fn len(&self) -> usize {
        self.manifest.entries.len()
    }

    /// Return `true` if no targets are currently recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.manifest.entries.is_empty()
    }

    /// Compute the canonical 256-bit BLAKE3 digest of the manifest.
    #[must_use]
    pub fn manifest_digest(&self) -> [u8; 32] {
        self.manifest.digest()
    }

    fn blob_path(&self, fact_digest: &[u8; 32]) -> PathBuf {
        self.root
            .join(STORES_DIRNAME)
            .join(format!("{}.gfs", encode_hex(fact_digest)))
    }

    fn load_verified_blob(&self, meta: &FleetEntryMeta) -> Result<FactStore, QueryError> {
        let path = self.blob_path(&meta.fact_digest);
        let store = FactStore::load_from_path_with_limit(&path, self.max_store_bytes)?;
        let actual_digest = store.digest();
        if actual_digest != meta.fact_digest {
            return Err(QueryError::CodecError(format!(
                "FleetIndex blob digest mismatch for `{}`: expected {}, got {}",
                meta.label,
                encode_hex(&meta.fact_digest),
                encode_hex(&actual_digest)
            )));
        }
        let actual_count = store.len();
        if actual_count != meta.fact_count {
            return Err(QueryError::CodecError(format!(
                "FleetIndex blob fact count mismatch for `{}`: expected {}, got {actual_count}",
                meta.label, meta.fact_count
            )));
        }
        Ok(store)
    }

    /// Return `Ok(Some(store))` if `label` is indexed with the exact `binary_digest`, verifying
    /// the stored blob's checksum, canonical [`FactStore::digest`], and tuple count.
    pub fn get_if_fresh(
        &self,
        label: &str,
        binary_digest: [u8; 32],
    ) -> Result<Option<FactStore>, QueryError> {
        let Some(meta) = self.manifest.entries.get(label) else {
            return Ok(None);
        };
        if meta.binary_digest != binary_digest {
            return Ok(None);
        }
        self.load_verified_blob(meta).map(Some)
    }

    /// Store `store` under `label` keyed by `binary_digest`, deduplicating identical blobs by
    /// content digest. Call [`Self::save`] to persist the updated manifest atomically.
    pub fn put(
        &mut self,
        label: impl Into<String>,
        binary_digest: [u8; 32],
        store: &FactStore,
    ) -> Result<FleetEntryMeta, QueryError> {
        self.ensure_writable()?;
        let label = label.into();
        let fact_digest = store.digest();
        let encoded = store.to_bytes_with_limit(self.max_store_bytes)?;
        let blob_path = self.blob_path(&fact_digest);
        let already_valid = match fs::symlink_metadata(&blob_path) {
            Ok(meta) => {
                if !meta.file_type().is_file() {
                    return Err(QueryError::CodecError(format!(
                        "FleetIndex blob path {} is not a regular file",
                        blob_path.display()
                    )));
                }
                meta.len() == encoded.len() as u64
                    && match read_bounded(&blob_path, self.max_store_bytes) {
                        Ok(existing) => existing == encoded,
                        Err(_err) => false,
                    }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => false,
            Err(err) => {
                return Err(QueryError::CodecError(format!(
                    "stat blob {}: {err}",
                    blob_path.display()
                )));
            }
        };
        if !already_valid {
            atomic_write(&blob_path, &encoded)?;
        }
        let meta = FleetEntryMeta {
            label: label.clone(),
            binary_digest,
            fact_digest,
            fact_count: store.len(),
            revision: store.revision(),
        };
        let _prev = self.manifest.entries.insert(label, meta.clone());
        Ok(meta)
    }

    /// Load `label` from cache if its `binary_digest` matches; otherwise invoke `extract`, persist
    /// the new store blob, update the in-memory manifest, and return `(store, was_cache_hit)`.
    pub fn get_or_extract<F>(
        &mut self,
        label: &str,
        binary_digest: [u8; 32],
        extract: F,
    ) -> Result<(FactStore, bool), QueryError>
    where
        F: FnOnce() -> Result<FactStore, QueryError>,
    {
        if let Some(cached) = self.get_if_fresh(label, binary_digest)? {
            return Ok((cached, true));
        }
        self.ensure_writable()?;
        let fresh = extract()?;
        let _meta = self.put(label, binary_digest, &fresh)?;
        Ok((fresh, false))
    }

    /// Remove `label` from the in-memory manifest (returns `true` if it was present; no-op
    /// returning `false` when opened read-only — see [`Self::try_remove`]).
    /// Call [`Self::save`] and optionally [`Self::prune_unreferenced`] to flush and reclaim disk.
    pub fn remove(&mut self, label: &str) -> bool {
        if self.read_only {
            return false;
        }
        self.manifest.entries.remove(label).is_some()
    }

    /// Fallible variant of [`Self::remove`] returning an error if opened read-only.
    pub fn try_remove(&mut self, label: &str) -> Result<bool, QueryError> {
        self.ensure_writable()?;
        Ok(self.manifest.entries.remove(label).is_some())
    }

    /// Atomically persist the manifest to `<root>/manifest.gfi`.
    pub fn save(&self) -> Result<(), QueryError> {
        self.ensure_writable()?;
        let encoded = self.manifest.to_bytes_with_limit(self.max_store_bytes)?;
        atomic_write(&self.root.join(MANIFEST_FILENAME), &encoded)
    }

    /// Load and verify every [`FactStore`] currently in the manifest, sorted by target label.
    pub fn load_all(&self) -> Result<Vec<(String, FactStore)>, QueryError> {
        let mut out = Vec::with_capacity(self.manifest.entries.len());
        for meta in self.manifest.entries.values() {
            let store = self.load_verified_blob(meta)?;
            out.push((meta.label.clone(), store));
        }
        Ok(out)
    }

    /// Delete any `*.gfs` blob files inside `<root>/stores/` not referenced by the current
    /// manifest. Returns the number of removed files.
    pub fn prune_unreferenced(&self) -> Result<usize, QueryError> {
        self.ensure_writable()?;
        let stores_dir = self.root.join(STORES_DIRNAME);
        if !stores_dir.is_dir() {
            return Ok(0);
        }
        let live: BTreeSet<String> = self
            .manifest
            .entries
            .values()
            .map(|m| format!("{}.gfs", encode_hex(&m.fact_digest)))
            .collect();
        let mut removed = 0usize;
        let entries = fs::read_dir(&stores_dir)
            .map_err(|err| QueryError::CodecError(format!("read stores dir: {err}")))?;
        for entry in entries {
            let entry =
                entry.map_err(|err| QueryError::CodecError(format!("read dir entry: {err}")))?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("gfs") {
                continue;
            }
            let keep = path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|name| live.contains(name));
            if !keep {
                fs::remove_file(&path).map_err(|err| {
                    QueryError::CodecError(format!(
                        "remove orphaned blob {}: {err}",
                        path.display()
                    ))
                })?;
                removed += 1;
            }
        }
        Ok(removed)
    }
}

fn encode_frame(magic: &[u8; 8], payload: &[u8], max_bytes: usize) -> Result<Vec<u8>, QueryError> {
    let total = HEADER_LEN
        .checked_add(payload.len())
        .ok_or_else(|| QueryError::CodecError("encoded frame length overflow".to_string()))?;
    if total > max_bytes {
        return Err(QueryError::CodecError(format!(
            "encoded frame size {total} exceeds limit {max_bytes}"
        )));
    }
    let payload_len = payload.len() as u64;
    let checksum = compute_frame_checksum(magic, STORE_FORMAT_VERSION, 0, 0, payload_len, payload);
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(magic);
    out.extend_from_slice(&STORE_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&checksum);
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(payload);
    Ok(out)
}

fn decode_frame<'a>(
    expected_magic: &[u8; 8],
    bytes: &'a [u8],
    max_bytes: usize,
) -> Result<&'a [u8], QueryError> {
    if bytes.len() > max_bytes {
        return Err(QueryError::CodecError(format!(
            "frame size {} exceeds limit {max_bytes}",
            bytes.len()
        )));
    }
    if bytes.len() < HEADER_LEN {
        return Err(QueryError::CodecError(format!(
            "truncated frame: {} byte(s) (need at least {HEADER_LEN})",
            bytes.len()
        )));
    }
    if &bytes[0..8] != expected_magic {
        return Err(QueryError::CodecError(
            "invalid frame magic header".to_string(),
        ));
    }
    let version = u16::from_le_bytes([bytes[8], bytes[9]]);
    if version != STORE_FORMAT_VERSION {
        return Err(QueryError::CodecError(format!(
            "unsupported frame version {version} (expected {STORE_FORMAT_VERSION})"
        )));
    }
    let reserved = u16::from_le_bytes([bytes[10], bytes[11]]);
    if reserved != 0 {
        return Err(QueryError::CodecError(format!(
            "non-zero reserved header bytes: {reserved:#06x}"
        )));
    }
    let flags = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    if flags != 0 {
        return Err(QueryError::CodecError(format!(
            "unsupported non-zero frame flags: {flags:#010x}"
        )));
    }
    let expected_hash = &bytes[16..48];
    let payload_len = u64::from_le_bytes([
        bytes[48], bytes[49], bytes[50], bytes[51], bytes[52], bytes[53], bytes[54], bytes[55],
    ]);
    let max_payload = max_bytes.saturating_sub(HEADER_LEN) as u64;
    if payload_len > max_payload {
        return Err(QueryError::CodecError(format!(
            "frame payload length {payload_len} exceeds limit {max_payload}"
        )));
    }
    let payload = &bytes[HEADER_LEN..];
    if payload.len() as u64 != payload_len {
        return Err(QueryError::CodecError(format!(
            "frame payload length mismatch: header declares {payload_len}, actual {}",
            payload.len()
        )));
    }
    let actual_hash = compute_frame_checksum(
        expected_magic,
        version,
        reserved,
        flags,
        payload_len,
        payload,
    );
    if actual_hash.as_slice() != expected_hash {
        return Err(QueryError::CodecError(
            "frame BLAKE3 checksum mismatch (corrupted data)".to_string(),
        ));
    }
    Ok(payload)
}

fn compute_frame_checksum(
    magic: &[u8; 8],
    version: u16,
    reserved: u16,
    flags: u32,
    payload_len: u64,
    payload: &[u8],
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(magic);
    hasher.update(&version.to_le_bytes());
    hasher.update(&reserved.to_le_bytes());
    hasher.update(&flags.to_le_bytes());
    hasher.update(&payload_len.to_le_bytes());
    hasher.update(payload);
    *hasher.finalize().as_bytes()
}

#[cfg(not(target_arch = "wasm32"))]
fn encode_hex(bytes: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for b in bytes {
        let _w = write!(out, "{b:02x}");
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
fn read_bounded_if_exists(path: &Path, max_bytes: usize) -> Result<Option<Vec<u8>>, QueryError> {
    match File::open(path) {
        Ok(file) => read_bounded_file(file, path, max_bytes).map(Some),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            if let Ok(meta) = fs::symlink_metadata(path)
                && meta.file_type().is_symlink()
            {
                return Err(QueryError::CodecError(format!(
                    "dangling symlink at {}",
                    path.display()
                )));
            }
            Ok(None)
        }
        Err(err) => Err(QueryError::CodecError(format!(
            "open {}: {err}",
            path.display()
        ))),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn read_bounded(path: &Path, max_bytes: usize) -> Result<Vec<u8>, QueryError> {
    let file = File::open(path)
        .map_err(|err| QueryError::CodecError(format!("open {}: {err}", path.display())))?;
    read_bounded_file(file, path, max_bytes)
}

#[cfg(not(target_arch = "wasm32"))]
fn read_bounded_file(file: File, path: &Path, max_bytes: usize) -> Result<Vec<u8>, QueryError> {
    let meta = file
        .metadata()
        .map_err(|err| QueryError::CodecError(format!("stat {}: {err}", path.display())))?;
    if meta.len() > max_bytes as u64 {
        return Err(QueryError::CodecError(format!(
            "file {} size {} exceeds limit {max_bytes}",
            path.display(),
            meta.len()
        )));
    }
    let cap = usize::try_from(meta.len()).unwrap_or(0).min(1024 * 1024);
    let mut buf = Vec::with_capacity(cap);
    let limit = (max_bytes as u64).saturating_add(1);
    let _read = file
        .take(limit)
        .read_to_end(&mut buf)
        .map_err(|err| QueryError::CodecError(format!("read {}: {err}", path.display())))?;
    if buf.len() > max_bytes {
        return Err(QueryError::CodecError(format!(
            "file {} grew past limit {max_bytes} bytes while reading",
            path.display()
        )));
    }
    Ok(buf)
}

#[cfg(not(target_arch = "wasm32"))]
fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), QueryError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| {
            QueryError::CodecError(format!("create dir {}: {err}", parent.display()))
        })?;
    }
    let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("store");
    let seq = NEXT_TMP_SEQ.fetch_add(1, AtomicOrdering::Relaxed);
    let tmp_path = path.with_file_name(format!(".{file_name}.{}.{seq}.tmp", std::process::id()));
    if let Err(err) = fs::write(&tmp_path, bytes) {
        let _cleanup = fs::remove_file(&tmp_path);
        return Err(QueryError::CodecError(format!(
            "write temp {}: {err}",
            tmp_path.display()
        )));
    }
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _cleanup = fs::remove_file(&tmp_path);
        return Err(QueryError::CodecError(format!(
            "rename {} -> {}: {err}",
            tmp_path.display(),
            path.display()
        )));
    }
    Ok(())
}
