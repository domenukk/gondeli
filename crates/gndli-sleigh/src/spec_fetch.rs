// SPDX-License-Identifier: MIT OR Apache-2.0
//! BLAKE3-pinned SLEIGH specification archive/directory verifier and installer.
//!
//! All manifest parsing, digest verification, and in-memory archive extraction (`raw`, `tar`,
//! `tar.gz`, and `zip` with Stored/Deflate) are 100% pure Rust, `#![forbid(unsafe_code)]`,
//! `wasm32-unknown-unknown`-clean, and add zero external crate dependencies (reusing `blake3`,
//! `flate2`, `serde`, and `gndli_core`).
//!
//! Host filesystem helpers are gated on `not(target_arch = "wasm32")`, reject symlinks and
//! path traversal, verify digests before writing, and commit files atomically via temp renames.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;

use flate2::Crc;
use flate2::read::{DeflateDecoder, GzDecoder};
use gndli_core::{decode_hex, encode_hex};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Current textual manifest schema version.
// PUBLIC-SDK: exported for callers authoring or validating spec manifests.
pub const SPEC_MANIFEST_VERSION: u32 = 1;
/// Domain-separation prefix for deterministic tree BLAKE3 digests (matches `gndli spec install`).
// PUBLIC-SDK: shared canonical spec-tree digest domain separator.
pub const SPEC_TREE_HASH_DOMAIN: &[u8] = b"gndli::spec_tree::v1\0";
/// Default maximum number of regular files extracted or verified in one operation.
pub const DEFAULT_SPEC_MAX_FILES: usize = 16_384;
/// Default maximum byte length of any single spec file (`128 MiB`).
pub const DEFAULT_SPEC_MAX_FILE_BYTES: usize = 128 * 1024 * 1024;
/// Default maximum cumulative decompressed spec bytes (`1 GiB`).
pub const DEFAULT_SPEC_MAX_TOTAL_BYTES: usize = 1024 * 1024 * 1024;
/// Default maximum directory nesting depth.
pub const DEFAULT_SPEC_MAX_DEPTH: usize = 16;
const MAX_SPEC_PATH_BYTES: usize = 512;
const BLAKE3_LEN: usize = 32;
const BLAKE3_HEX_LEN: usize = 64;
const TAR_BLOCK_LEN: usize = 512;
const TAR_MAGIC_OFF: usize = 257;
const TAR_CHKSUM_OFF: usize = 148;
const TAR_CHKSUM_LEN: usize = 8;
const TAR_HEADER_OVERHEAD_CAP: usize = 16 * 1024 * 1024;
const MAX_TAR_META_BYTES: usize = 64 * 1024;
const ZIP_LOCAL_SIG: &[u8; 4] = b"PK\x03\x04";
const ZIP_CD_SIG: &[u8; 4] = b"PK\x01\x02";
const ZIP_EOCD_SIG: &[u8; 4] = b"PK\x05\x06";
const ZIP_EOCD_MIN_LEN: usize = 22;
const ZIP_EOCD_MAX_COMMENT: usize = 65_535;
const ZIP_CD_MIN_LEN: usize = 46;
const ZIP_LOCAL_MIN_LEN: usize = 30;
const ZIP_METHOD_STORED: u16 = 0;
const ZIP_METHOD_DEFLATE: u16 = 8;
const ZIP_FLAG_ENCRYPTED: u16 = 0x0001;
const ZIP_HOST_UNIX: u16 = 3;
const ZIP_HOST_OSX: u16 = 19;
const POSIX_MODE_TYPE_MASK: u32 = 0o170_000;
const POSIX_MODE_SYMLINK: u32 = 0o120_000;
const GZIP_MAGIC: &[u8; 2] = &[0x1f, 0x8b];
#[cfg(not(target_arch = "wasm32"))]
const MAX_INSTALL_TMP_ATTEMPTS: u32 = 128;

/// Errors returned by [`crate::spec_fetch`] manifest, archive, and filesystem operations.
// PUBLIC-SDK: typed error enum for BLAKE3-pinned spec verification and installation.
#[derive(Debug, Error)]
pub enum SpecFetchError {
    /// Caller supplied neither a pinned bundle BLAKE3 digest nor a [`SpecManifest`].
    #[error("refusing unpinned spec bundle: supply expected_bundle_blake3 or a SpecManifest")]
    UnpinnedBundle,
    /// Supplied BLAKE3 hex string was malformed (must be 64 hex characters).
    #[error("invalid BLAKE3 digest `{0}` (expected 64 hexadecimal characters)")]
    InvalidDigest(String),
    /// Computed BLAKE3 digest differed from the pinned expectation.
    #[error("BLAKE3 digest mismatch for `{subject}`: expected {expected}, got {actual}")]
    DigestMismatch {
        /// File path or bundle label.
        subject: String,
        /// Expected lowercase 64-char hex digest.
        expected: String,
        /// Actual computed lowercase 64-char hex digest.
        actual: String,
    },
    /// Manifest text could not be parsed or violated structural invariants.
    #[error("invalid spec manifest: {0}")]
    InvalidManifest(String),
    /// Archive bytes were malformed, truncated, or used an unsupported feature.
    #[error("invalid spec archive: {0}")]
    InvalidArchive(String),
    /// Entry path attempted traversal, contained forbidden characters, or exceeded depth/length.
    #[error("unsafe spec path `{path}`: {reason}")]
    UnsafePath {
        /// Offending path string.
        path: String,
        /// Validation failure reason.
        reason: String,
    },
    /// Archive or directory violated configured [`SpecFetchLimits`] (bomb guard).
    #[error("spec bundle limit exceeded: {0}")]
    LimitExceeded(String),
    /// Extracted/on-disk file set did not match the pinned [`SpecManifest`].
    #[error("spec manifest verification failed: {0}")]
    VerificationFailed(String),
    /// Host filesystem symlink, non-regular file, or I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

fn req_arch(ok: bool, msg: &str) -> Result<(), SpecFetchError> {
    if ok { Ok(()) } else { Err(arch_err(msg)) }
}

fn ensure_ok(ok: bool, err: impl FnOnce() -> SpecFetchError) -> Result<(), SpecFetchError> {
    if ok { Ok(()) } else { Err(err()) }
}

fn arch_err(msg: impl Into<String>) -> SpecFetchError {
    SpecFetchError::InvalidArchive(msg.into())
}

fn man_err(msg: impl Into<String>) -> SpecFetchError {
    SpecFetchError::InvalidManifest(msg.into())
}

fn verify_err(msg: impl Into<String>) -> SpecFetchError {
    SpecFetchError::VerificationFailed(msg.into())
}

fn limit_err(msg: impl Into<String>) -> SpecFetchError {
    SpecFetchError::LimitExceeded(msg.into())
}

fn unsafe_path(path: impl Into<String>, reason: &str) -> SpecFetchError {
    SpecFetchError::UnsafePath {
        path: path.into(),
        reason: reason.to_string(),
    }
}

fn verify_file_map(
    files: &BTreeMap<String, Vec<u8>>,
    manifest: Option<&SpecManifest>,
) -> Result<String, SpecFetchError> {
    let mut actual = BTreeMap::new();
    let mut list = Vec::with_capacity(files.len());
    for (path, data) in files {
        let e = SpecManifestEntry {
            path: path.clone(),
            size: data.len() as u64,
            blake3: blake3_hex(data),
        };
        let _p = actual.insert(path.clone(), e.clone());
        list.push(e);
    }
    let tree = encode_hex(&compute_tree_blake3(&list)?);
    if let Some(m) = manifest {
        ensure_ok(m.version == SPEC_MANIFEST_VERSION, || {
            man_err(format!("unsupported version {}", m.version))
        })?;
        verify_entries_against_manifest(&actual, m)?;
        let expected = encode_hex(&parse_blake3_digest(&m.tree_blake3)?);
        if tree != expected {
            return Err(SpecFetchError::DigestMismatch {
                subject: "tree_blake3".into(),
                expected,
                actual: tree,
            });
        }
    }
    Ok(tree)
}

/// Detected container format of a specification bundle byte slice.
// PUBLIC-SDK: returned by `detect_bundle_format` and recorded in `VerifiedSpecBundle`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecBundleFormat {
    /// Unrecognized single raw file (must be verified via `verify_single_file_bytes`).
    RawFile,
    /// Uncompressed POSIX `ustar` tar archive.
    Tar,
    /// Gzip-compressed `tar.gz` archive.
    TarGz,
    /// ZIP archive (Stored or Deflate entries).
    Zip,
}

/// Strict extraction and directory-walk resource bounds.
// PUBLIC-SDK: configures bomb guards for `extract_and_verify_bundle_bytes` and installers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecFetchLimits {
    /// Maximum number of regular files.
    pub max_files: usize,
    /// Maximum size in bytes of any single file.
    pub max_file_bytes: usize,
    /// Maximum cumulative uncompressed byte size across all files.
    pub max_total_bytes: usize,
    /// Maximum relative directory depth (`0` = root files only).
    pub max_depth: usize,
}

impl Default for SpecFetchLimits {
    fn default() -> Self {
        Self {
            max_files: DEFAULT_SPEC_MAX_FILES,
            max_file_bytes: DEFAULT_SPEC_MAX_FILE_BYTES,
            max_total_bytes: DEFAULT_SPEC_MAX_TOTAL_BYTES,
            max_depth: DEFAULT_SPEC_MAX_DEPTH,
        }
    }
}

/// Single pinned regular file entry inside a [`SpecManifest`].
// PUBLIC-SDK: element of `SpecManifest::entries`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SpecManifestEntry {
    /// Normalized forward-slash relative path (e.g. `"x86/data/languages/x86-64.sla"`).
    pub path: String,
    /// Exact byte length of the file.
    pub size: u64,
    /// Lowercase 64-character hexadecimal BLAKE3 digest of the file bytes.
    pub blake3: String,
}

/// Pinned deterministic manifest describing an entire SLEIGH specification tree.
// PUBLIC-SDK: verified against archives and on-disk directories by `spec_fetch`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecManifest {
    /// Schema version (must equal [`SPEC_MANIFEST_VERSION`]).
    pub version: u32,
    /// Release label (e.g. `"ghidra-12.2_PUBLIC"`).
    pub release: String,
    /// Lowercase 64-character hexadecimal domain-separated BLAKE3 tree digest.
    pub tree_blake3: String,
    /// Sorted, duplicate-free file entries.
    pub entries: Vec<SpecManifestEntry>,
}

/// In-memory verified specification bundle (`wasm32`-clean).
// PUBLIC-SDK: returned by `extract_and_verify_bundle_bytes`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedSpecBundle {
    /// Detected archive format.
    pub format: SpecBundleFormat,
    /// Lowercase 64-character hex BLAKE3 digest of the raw input archive bytes.
    pub bundle_blake3: String,
    /// Lowercase 64-character hex domain-separated tree BLAKE3 digest of `files`.
    pub tree_blake3: String,
    /// Extracted, verified files keyed by normalized POSIX relative path.
    pub files: BTreeMap<String, Vec<u8>>,
}

/// Summary returned by on-disk directory verification.
// PUBLIC-SDK: returned by `verify_spec_dir` on host platforms.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecVerifyReport {
    /// Number of regular files verified.
    pub files_verified: usize,
    /// Total verified byte count.
    pub total_bytes: u64,
    /// Computed tree BLAKE3 digest (matches `manifest.tree_blake3`).
    pub tree_blake3: String,
}

/// Summary returned by host bundle/directory installation.
// PUBLIC-SDK: returned by `install_spec_bundle`, `install_spec_bundle_bytes`, and `install_spec_dir`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecInstallReport {
    /// Optional raw bundle BLAKE3 digest (set for archive installs, `None` for directory installs).
    pub bundle_blake3: Option<String>,
    /// Computed and verified tree BLAKE3 digest.
    pub tree_blake3: String,
    /// Number of files newly written.
    pub files_installed: usize,
    /// Number of files already present with matching BLAKE3 digest and skipped.
    pub files_skipped: usize,
    /// Total bytes across all installed + skipped files.
    pub total_bytes: u64,
}

/// Parse a 64-character hexadecimal BLAKE3 digest string into raw bytes.
// PUBLIC-SDK: shared digest parser helper.
pub fn parse_blake3_digest(hex: &str) -> Result<[u8; BLAKE3_LEN], SpecFetchError> {
    let trimmed = hex.trim();
    if trimmed.len() != BLAKE3_HEX_LEN {
        return Err(SpecFetchError::InvalidDigest(trimmed.to_string()));
    }
    let decoded =
        decode_hex(trimmed).map_err(|_err| SpecFetchError::InvalidDigest(trimmed.to_string()))?;
    <[u8; BLAKE3_LEN]>::try_from(decoded.as_slice())
        .map_err(|_err| SpecFetchError::InvalidDigest(trimmed.to_string()))
}

/// Compute the lowercase 64-character hex BLAKE3 digest of `bytes`.
// PUBLIC-SDK: convenience BLAKE3 hex digest helper.
#[must_use]
pub fn blake3_hex(bytes: &[u8]) -> String {
    encode_hex(blake3::hash(bytes).as_bytes())
}

/// Verify a single raw file slice against a pinned 64-character hex BLAKE3 digest.
// PUBLIC-SDK: `wasm32`-clean single-file BLAKE3 pin verifier.
pub fn verify_single_file_bytes(
    bytes: &[u8],
    expected_blake3: &str,
    subject: &str,
) -> Result<String, SpecFetchError> {
    let expected = parse_blake3_digest(expected_blake3)?;
    let actual_bytes = *blake3::hash(bytes).as_bytes();
    let expected_hex = encode_hex(&expected);
    let actual_hex = encode_hex(&actual_bytes);
    if !constant_time_eq(&expected, &actual_bytes) {
        return Err(SpecFetchError::DigestMismatch {
            subject: subject.to_string(),
            expected: expected_hex,
            actual: actual_hex,
        });
    }
    Ok(actual_hex)
}

fn constant_time_eq(a: &[u8; BLAKE3_LEN], b: &[u8; BLAKE3_LEN]) -> bool {
    a.iter().zip(b).fold(0u8, |acc, (&x, &y)| acc | (x ^ y)) == 0
}

/// Detect the container format of `bytes` from its magic header.
// PUBLIC-SDK: sniffs `tar`, `tar.gz`, `zip`, or `raw_file`.
#[must_use]
pub fn detect_bundle_format(bytes: &[u8]) -> SpecBundleFormat {
    if bytes.starts_with(ZIP_LOCAL_SIG) || bytes.starts_with(ZIP_EOCD_SIG) {
        return SpecBundleFormat::Zip;
    }
    if bytes.starts_with(GZIP_MAGIC) {
        return SpecBundleFormat::TarGz;
    }
    if bytes.len() >= TAR_BLOCK_LEN
        && bytes
            .get(TAR_MAGIC_OFF..TAR_MAGIC_OFF + 5)
            .is_some_and(|m| m == b"ustar")
    {
        return SpecBundleFormat::Tar;
    }
    SpecBundleFormat::RawFile
}

/// Normalize and validate a relative POSIX entry path, rejecting traversal and unsafe characters.
pub(crate) fn normalize_rel_path(raw: &str, max_depth: usize) -> Result<String, SpecFetchError> {
    let rej = |r: &str| unsafe_path(raw, r);
    ensure_ok(!raw.is_empty() && raw.len() <= MAX_SPEC_PATH_BYTES, || {
        rej("bad path length")
    })?;
    ensure_ok(
        !raw.contains('\\') && !raw.chars().any(char::is_control),
        || rej("unsafe char"),
    )?;
    ensure_ok(!raw.starts_with('/'), || rej("absolute path disallowed"))?;
    let mut parts = Vec::new();
    for seg in raw.trim_end_matches('/').split('/') {
        if seg == "." {
            continue;
        }
        ensure_ok(!seg.is_empty() && seg != "..", || {
            rej("invalid path component")
        })?;
        let has_drive = parts.is_empty() && seg.len() >= 2 && seg.as_bytes()[1] == b':';
        ensure_ok(!has_drive, || rej("drive prefix disallowed"))?;
        parts.push(seg);
    }
    ensure_ok(!parts.is_empty(), || rej("empty normalized path"))?;
    ensure_ok(parts.len() - 1 <= max_depth, || rej("exceeds max_depth"))?;
    Ok(parts.join("/"))
}

/// Compute the canonical domain-separated BLAKE3 tree digest over `entries` (sorted by `path`).
// PUBLIC-SDK: computes `SPEC_TREE_HASH_DOMAIN` tree digest matching `gndli spec install`.
pub fn compute_tree_blake3(
    entries: &[SpecManifestEntry],
) -> Result<[u8; BLAKE3_LEN], SpecFetchError> {
    let mut ordered: Vec<&SpecManifestEntry> = entries.iter().collect();
    ordered.sort_by(|a, b| a.path.cmp(&b.path));
    let mut hasher = blake3::Hasher::new();
    let _d = hasher.update(SPEC_TREE_HASH_DOMAIN);
    for entry in ordered {
        let digest = parse_blake3_digest(&entry.blake3)?;
        let _pl = hasher.update(&(entry.path.len() as u64).to_le_bytes());
        let _pb = hasher.update(entry.path.as_bytes());
        let _fl = hasher.update(&entry.size.to_le_bytes());
        let _fh = hasher.update(&digest);
    }
    Ok(*hasher.finalize().as_bytes())
}

/// Construct a deterministic [`SpecManifest`] from an in-memory map of normalized file bytes.
// PUBLIC-SDK: creates pinned manifests for spec archives or tests.
pub fn build_spec_manifest(
    release: impl Into<String>,
    files: &BTreeMap<String, Vec<u8>>,
) -> Result<SpecManifest, SpecFetchError> {
    let release = release.into();
    ensure_ok(
        !release.is_empty() && !release.contains(['\n', '\r']),
        || man_err("release must be non-empty single-line text"),
    )?;
    let mut entries = Vec::with_capacity(files.len());
    let mut seen = BTreeSet::new();
    for (raw_path, data) in files {
        let path = normalize_rel_path(raw_path, DEFAULT_SPEC_MAX_DEPTH)?;
        if !seen.insert(path.clone()) {
            return Err(man_err(format!("duplicate normalized path `{path}`")));
        }
        entries.push(SpecManifestEntry {
            path,
            size: data.len() as u64,
            blake3: blake3_hex(data),
        });
    }
    entries.sort_by(|a, b| a.path.cmp(&b.path));
    let tree = compute_tree_blake3(&entries)?;
    Ok(SpecManifest {
        version: SPEC_MANIFEST_VERSION,
        release,
        tree_blake3: encode_hex(&tree),
        entries,
    })
}

/// Serialize a [`SpecManifest`] into its canonical deterministic line-oriented text format.
// PUBLIC-SDK: emits canonical pinned manifest files without external parser crates.
#[must_use]
pub fn format_spec_manifest(manifest: &SpecManifest) -> String {
    let mut out = format!(
        "version = {}\nrelease = {}\ntree_blake3 = {}\n",
        manifest.version, manifest.release, manifest.tree_blake3
    );
    for e in &manifest.entries {
        out.push_str(&format!("file {} {} {}\n", e.blake3, e.size, e.path));
    }
    out
}

/// Parse and verify a canonical [`SpecManifest`] text document (including `tree_blake3`).
// PUBLIC-SDK: parses and self-checks canonical manifest files.
pub fn parse_spec_manifest(text: &str) -> Result<SpecManifest, SpecFetchError> {
    let mut version: Option<u32> = None;
    let mut release: Option<String> = None;
    let mut tree_blake3: Option<String> = None;
    let mut entries = Vec::new();
    let mut seen = BTreeSet::new();

    for (idx, raw_line) in text.lines().enumerate() {
        let lineno = idx + 1;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("version = ") {
            let v: u32 = rest
                .trim()
                .parse()
                .map_err(|_e| man_err(format!("line {lineno}: invalid version")))?;
            ensure_ok(v == SPEC_MANIFEST_VERSION, || {
                man_err(format!("unsupported version {v}"))
            })?;
            version = Some(v);
        } else if let Some(rest) = line.strip_prefix("release = ") {
            let r = rest.trim();
            ensure_ok(!r.is_empty(), || {
                man_err(format!("line {lineno}: empty release"))
            })?;
            release = Some(r.to_string());
        } else if let Some(rest) = line.strip_prefix("tree_blake3 = ") {
            tree_blake3 = Some(encode_hex(&parse_blake3_digest(rest.trim())?));
        } else if let Some(rest) = line.strip_prefix("file ") {
            let mut parts = rest.splitn(3, ' ');
            let (Some(hex), Some(sz_str), Some(raw_path)) =
                (parts.next(), parts.next(), parts.next())
            else {
                return Err(man_err(format!("line {lineno}: malformed file line")));
            };
            let digest = parse_blake3_digest(hex)?;
            let size: u64 = sz_str
                .parse()
                .map_err(|_e| man_err(format!("line {lineno}: invalid size")))?;
            let path = normalize_rel_path(raw_path, DEFAULT_SPEC_MAX_DEPTH)?;
            ensure_ok(seen.insert(path.clone()), || {
                man_err(format!("line {lineno}: duplicate path `{path}`"))
            })?;
            entries.push(SpecManifestEntry {
                path,
                size,
                blake3: encode_hex(&digest),
            });
        } else {
            return Err(man_err(format!("line {lineno}: unrecognized directive")));
        }
    }

    let version = version.ok_or_else(|| man_err("missing `version = 1` header"))?;
    let release = release.ok_or_else(|| man_err("missing `release` header"))?;
    let declared_tree = tree_blake3.ok_or_else(|| man_err("missing `tree_blake3` header"))?;
    entries.sort_by(|a, b| a.path.cmp(&b.path));
    let expected_tree = encode_hex(&compute_tree_blake3(&entries)?);
    if declared_tree != expected_tree {
        return Err(SpecFetchError::DigestMismatch {
            subject: "manifest tree_blake3".to_string(),
            expected: declared_tree,
            actual: expected_tree,
        });
    }
    Ok(SpecManifest {
        version,
        release,
        tree_blake3: declared_tree,
        entries,
    })
}

fn verify_entries_against_manifest(
    actual: &BTreeMap<String, SpecManifestEntry>,
    manifest: &SpecManifest,
) -> Result<(), SpecFetchError> {
    let mut expected_paths = BTreeSet::new();
    for exp in &manifest.entries {
        let _ins = expected_paths.insert(exp.path.as_str());
        let act = actual
            .get(&exp.path)
            .ok_or_else(|| verify_err(format!("missing pinned spec file `{}`", exp.path)))?;
        if act.size != exp.size {
            return Err(verify_err(format!("size mismatch for `{}`", exp.path)));
        }
        let (eb, ab) = (
            parse_blake3_digest(&exp.blake3)?,
            parse_blake3_digest(&act.blake3)?,
        );
        if !constant_time_eq(&eb, &ab) {
            return Err(SpecFetchError::DigestMismatch {
                subject: exp.path.clone(),
                expected: encode_hex(&eb),
                actual: encode_hex(&ab),
            });
        }
    }
    for path in actual.keys() {
        if !expected_paths.contains(path.as_str()) {
            return Err(verify_err(format!("unexpected unpinned file `{path}`")));
        }
    }
    Ok(())
}

/// Extract and BLAKE3-verify a `tar`/`tar.gz`/`zip` bundle in memory (refuses unpinned inputs).
// PUBLIC-SDK: `wasm32`-clean archive extraction and BLAKE3 pin verification entry point.
pub fn extract_and_verify_bundle_bytes(
    bytes: &[u8],
    expected_bundle_blake3: Option<&str>,
    manifest: Option<&SpecManifest>,
    limits: &SpecFetchLimits,
) -> Result<VerifiedSpecBundle, SpecFetchError> {
    if expected_bundle_blake3.is_none() && manifest.is_none() {
        return Err(SpecFetchError::UnpinnedBundle);
    }
    let bundle_blake3 = match expected_bundle_blake3 {
        Some(pin) => verify_single_file_bytes(bytes, pin, "spec bundle")?,
        None => blake3_hex(bytes),
    };
    let format = detect_bundle_format(bytes);
    let files = match format {
        SpecBundleFormat::Tar => extract_tar_bytes(bytes, limits)?,
        SpecBundleFormat::TarGz => {
            let cap = limits
                .max_total_bytes
                .saturating_add(TAR_HEADER_OVERHEAD_CAP);
            let tar_bytes = read_bounded(GzDecoder::new(bytes), cap, "tar.gz stream")?;
            extract_tar_bytes(&tar_bytes, limits)?
        }
        SpecBundleFormat::Zip => extract_zip_bytes(bytes, limits)?,
        SpecBundleFormat::RawFile => {
            return Err(arch_err(
                "raw single file is not a tar/tar.gz/zip archive (use verify_single_file_bytes)"
                    .to_string(),
            ));
        }
    };
    let tree_blake3 = verify_file_map(&files, manifest)?;
    Ok(VerifiedSpecBundle {
        format,
        bundle_blake3,
        tree_blake3,
        files,
    })
}

fn read_bounded<R: Read>(
    mut reader: R,
    max_bytes: usize,
    label: &str,
) -> Result<Vec<u8>, SpecFetchError> {
    let mut out = Vec::new();
    let mut limited = (&mut reader).take((max_bytes as u64).saturating_add(1));
    limited.read_to_end(&mut out)?;
    if out.len() > max_bytes {
        return Err(limit_err(format!(
            "{label} exceeds maximum size of {max_bytes} bytes"
        )));
    }
    Ok(out)
}

fn check_entry_limits(
    files: &BTreeMap<String, Vec<u8>>,
    rel: &str,
    size: usize,
    total_bytes: &mut usize,
    limits: &SpecFetchLimits,
    kind: &str,
) -> Result<(), SpecFetchError> {
    if size > limits.max_file_bytes {
        return Err(limit_err(format!("{kind} `{rel}` exceeds max_file_bytes")));
    }
    if files.len() >= limits.max_files {
        return Err(limit_err(format!("{kind} exceeds max_files")));
    }
    req_arch(!files.contains_key(rel), &format!("dup {kind} `{rel}`"))?;
    *total_bytes = total_bytes.saturating_add(size);
    if *total_bytes > limits.max_total_bytes {
        return Err(limit_err(format!("{kind} exceeds max_total_bytes")));
    }
    Ok(())
}

fn parse_tar_octal(field: &[u8]) -> Result<u64, SpecFetchError> {
    if field.first().copied() == Some(0x80) {
        let mut val = 0u64;
        for &b in &field[1..] {
            val = val
                .checked_mul(256)
                .and_then(|v| v.checked_add(u64::from(b)))
                .ok_or_else(|| limit_err("tar base-256 size overflow"))?;
        }
        return Ok(val);
    }
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    let text = core::str::from_utf8(&field[..end])
        .map_err(|_err| arch_err("non-UTF-8 tar numeric field"))?
        .trim();
    if text.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(text, 8)
        .map_err(|_err| arch_err(format!("invalid octal tar field `{text}`")))
}

fn verify_tar_checksum(hdr: &[u8; TAR_BLOCK_LEN]) -> Result<(), SpecFetchError> {
    let expected = parse_tar_octal(&hdr[TAR_CHKSUM_OFF..TAR_CHKSUM_OFF + TAR_CHKSUM_LEN])?;
    let mut unsigned_sum = 0u64;
    let mut signed_sum = 0i64;
    for (i, &b) in hdr.iter().enumerate() {
        let effective = if (TAR_CHKSUM_OFF..TAR_CHKSUM_OFF + TAR_CHKSUM_LEN).contains(&i) {
            b' '
        } else {
            b
        };
        unsigned_sum += u64::from(effective);
        signed_sum += i64::from(effective as i8);
    }
    if unsigned_sum == expected || (signed_sum >= 0 && signed_sum as u64 == expected) {
        Ok(())
    } else {
        Err(arch_err(format!(
            "tar header checksum mismatch (expected {expected:#o}, got {unsigned_sum:#o})"
        )))
    }
}

fn read_tar_cstr(field: &[u8]) -> Result<&str, SpecFetchError> {
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    core::str::from_utf8(&field[..end]).map_err(|_err| arch_err("non-UTF-8 tar path field"))
}

fn extract_tar_bytes(
    bytes: &[u8],
    limits: &SpecFetchLimits,
) -> Result<BTreeMap<String, Vec<u8>>, SpecFetchError> {
    let mut files = BTreeMap::new();
    let mut cursor = 0usize;
    let mut total_bytes = 0usize;
    let mut next_long_name: Option<String> = None;

    while cursor + TAR_BLOCK_LEN <= bytes.len() {
        let Ok(hdr) = <&[u8; TAR_BLOCK_LEN]>::try_from(&bytes[cursor..cursor + TAR_BLOCK_LEN])
        else {
            break;
        };
        cursor += TAR_BLOCK_LEN;
        if hdr.iter().all(|&b| b == 0) {
            break;
        }
        verify_tar_checksum(hdr)?;
        let (size_u64, typeflag) = (parse_tar_octal(&hdr[124..136])?, hdr[156]);
        let size = usize::try_from(size_u64).map_err(|_e| limit_err("tar size overflow"))?;
        let padded = size
            .checked_add(TAR_BLOCK_LEN - 1)
            .map(|v| v & !(TAR_BLOCK_LEN - 1))
            .ok_or_else(|| limit_err("tar padded size overflow"))?;
        let data_end = cursor
            .checked_add(size)
            .ok_or_else(|| arch_err("tar offset overflow"))?;
        let next_cursor = cursor
            .checked_add(padded)
            .ok_or_else(|| arch_err("tar cursor overflow"))?;
        req_arch(data_end <= bytes.len(), "truncated tar entry")?;
        let payload = &bytes[cursor..data_end];
        cursor = next_cursor;
        match typeflag {
            b'L' => {
                ensure_ok(size <= MAX_TAR_META_BYTES, || {
                    limit_err("tar longname too large")
                })?;
                next_long_name = Some(read_tar_cstr(payload)?.to_string());
                continue;
            }
            b'x' | b'g' => {
                ensure_ok(size <= MAX_TAR_META_BYTES, || {
                    limit_err("PAX header too large")
                })?;
                if typeflag == b'x'
                    && let Some(pp) = parse_pax_path(payload)
                {
                    next_long_name = Some(pp);
                }
                continue;
            }
            b'5' => {
                let _drop = next_long_name.take();
                continue;
            }
            b'0' | b'\0' => {}
            b'1' | b'2' => return Err(arch_err("tar symlink/hardlink disallowed")),
            other => return Err(arch_err(format!("unsupported tar typeflag {other:#04x}"))),
        }

        let raw_name = if let Some(override_name) = next_long_name.take() {
            override_name
        } else {
            let name = read_tar_cstr(&hdr[0..100])?;
            let prefix = read_tar_cstr(&hdr[345..500])?;
            if prefix.is_empty() {
                name.to_string()
            } else {
                format!("{prefix}/{name}")
            }
        };
        if raw_name.ends_with('/') {
            continue;
        }
        let rel = normalize_rel_path(&raw_name, limits.max_depth)?;
        check_entry_limits(&files, &rel, size, &mut total_bytes, limits, "tar")?;
        let _prev = files.insert(rel, payload.to_vec());
    }
    Ok(files)
}

fn parse_pax_path(payload: &[u8]) -> Option<String> {
    let mut pos = 0usize;
    while pos < payload.len() {
        let sp = payload[pos..].iter().position(|&b| b == b' ')?;
        let len_str = core::str::from_utf8(&payload[pos..pos + sp]).map_or("", |s| s);
        let rec_len: usize = match len_str.parse() {
            Ok(v) if v > sp + 1 => v,
            _ => return None,
        };
        let end = pos.checked_add(rec_len)?;
        if end > payload.len() {
            return None;
        }
        let body = &payload[pos + sp + 1..end];
        let trimmed = body.strip_suffix(b"\n").unwrap_or(body);
        if let Some(rest) = trimmed.strip_prefix(b"path=") {
            return match core::str::from_utf8(rest) {
                Ok(s) => Some(s.to_string()),
                Err(_err) => None,
            };
        }
        pos = end;
    }
    None
}

fn le16(b: &[u8], off: usize) -> Result<u16, SpecFetchError> {
    b.get(off..off + 2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
        .ok_or_else(|| arch_err("ZIP EOF"))
}

fn le32(b: &[u8], off: usize) -> Result<u32, SpecFetchError> {
    b.get(off..off + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or_else(|| arch_err("ZIP EOF"))
}

fn extract_zip_bytes(
    bytes: &[u8],
    limits: &SpecFetchLimits,
) -> Result<BTreeMap<String, Vec<u8>>, SpecFetchError> {
    req_arch(bytes.len() >= ZIP_EOCD_MIN_LEN, "ZIP too small for EOCD")?;
    let search_start = bytes
        .len()
        .saturating_sub(ZIP_EOCD_MIN_LEN + ZIP_EOCD_MAX_COMMENT);
    let eocd = (search_start..=bytes.len() - ZIP_EOCD_MIN_LEN)
        .rev()
        .find(|&pos| {
            bytes.get(pos..pos + 4) == Some(ZIP_EOCD_SIG.as_slice())
                && le16(bytes, pos + 20)
                    .is_ok_and(|cl| pos + ZIP_EOCD_MIN_LEN + usize::from(cl) == bytes.len())
        })
        .ok_or_else(|| arch_err("ZIP EOCD not found"))?;
    let (entry_count, cd_size, cd_off) = (
        le16(bytes, eocd + 10)?,
        le32(bytes, eocd + 12)?,
        le32(bytes, eocd + 16)?,
    );
    req_arch(
        entry_count != u16::MAX && cd_size != u32::MAX && cd_off != u32::MAX,
        "ZIP64 unsupported",
    )?;
    let cd_start = cd_off as usize;
    let cd_end = cd_start
        .checked_add(cd_size as usize)
        .filter(|&e| e <= eocd)
        .ok_or_else(|| arch_err("ZIP central directory out of bounds"))?;

    let (mut files, mut total_bytes, mut cursor) = (BTreeMap::new(), 0usize, cd_start);
    for _ in 0..usize::from(entry_count) {
        req_arch(
            cursor + ZIP_CD_MIN_LEN <= cd_end
                && bytes.get(cursor..cursor + 4) == Some(ZIP_CD_SIG.as_slice()),
            "invalid ZIP CD entry",
        )?;
        let ver_made = le16(bytes, cursor + 4)?;
        let flags = le16(bytes, cursor + 8)?;
        let method = le16(bytes, cursor + 10)?;
        let expected_crc = le32(bytes, cursor + 16)?;
        let comp_size = le32(bytes, cursor + 20)? as usize;
        let uncomp_size = le32(bytes, cursor + 24)? as usize;
        let name_len = usize::from(le16(bytes, cursor + 28)?);
        let extra_len = usize::from(le16(bytes, cursor + 30)?);
        let comment_len = usize::from(le16(bytes, cursor + 32)?);
        let ext_attr = le32(bytes, cursor + 38)?;
        let local_off = le32(bytes, cursor + 42)? as usize;
        req_arch(
            (flags & ZIP_FLAG_ENCRYPTED) == 0,
            "encrypted ZIP unsupported",
        )?;
        let is_sym = matches!(ver_made >> 8, ZIP_HOST_UNIX | ZIP_HOST_OSX)
            && ((ext_attr >> 16) & POSIX_MODE_TYPE_MASK) == POSIX_MODE_SYMLINK;
        req_arch(!is_sym, "ZIP symlink disallowed")?;
        let name_end = cursor + ZIP_CD_MIN_LEN + name_len;
        req_arch(
            name_end + extra_len + comment_len <= cd_end,
            "truncated ZIP CD",
        )?;
        let raw_name = core::str::from_utf8(&bytes[cursor + ZIP_CD_MIN_LEN..name_end])
            .map_err(|_e| arch_err("non-UTF-8 ZIP path"))?;
        cursor = name_end + extra_len + comment_len;
        if raw_name.ends_with('/') {
            continue;
        }
        let rel = normalize_rel_path(raw_name, limits.max_depth)?;
        check_entry_limits(&files, &rel, uncomp_size, &mut total_bytes, limits, "ZIP")?;
        req_arch(
            local_off.saturating_add(ZIP_LOCAL_MIN_LEN) <= cd_start
                && bytes.get(local_off..local_off + 4) == Some(ZIP_LOCAL_SIG.as_slice()),
            "invalid ZIP local header",
        )?;
        let data_start = local_off
            .checked_add(ZIP_LOCAL_MIN_LEN)
            .and_then(|v| v.checked_add(usize::from(le16(bytes, local_off + 26).unwrap_or(0))))
            .and_then(|v| v.checked_add(usize::from(le16(bytes, local_off + 28).unwrap_or(0))))
            .ok_or_else(|| arch_err("ZIP local offset overflow"))?;
        let data_end = data_start
            .checked_add(comp_size)
            .filter(|&e| e <= cd_start)
            .ok_or_else(|| arch_err("ZIP data out of bounds"))?;
        let comp = &bytes[data_start..data_end];
        let data = match method {
            ZIP_METHOD_STORED => {
                req_arch(comp.len() == uncomp_size, "ZIP stored size mismatch")?;
                comp.to_vec()
            }
            ZIP_METHOD_DEFLATE => {
                let dec = read_bounded(
                    DeflateDecoder::new(comp),
                    uncomp_size.min(limits.max_file_bytes),
                    &rel,
                )?;
                ensure_ok(dec.len() == uncomp_size, || {
                    arch_err(format!("ZIP `{rel}` length mismatch"))
                })?;
                dec
            }
            other => return Err(arch_err(format!("unsupported ZIP method {other}"))),
        };
        let mut crc = Crc::new();
        crc.update(&data);
        ensure_ok(crc.sum() == expected_crc, || {
            arch_err(format!("ZIP `{rel}` CRC-32 mismatch"))
        })?;
        let _prev = files.insert(rel, data);
    }
    Ok(files)
}

#[cfg(not(target_arch = "wasm32"))]
mod host {
    use std::collections::BTreeMap;
    use std::fs::{self, OpenOptions};
    use std::io::{ErrorKind, Write};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::{
        MAX_INSTALL_TMP_ATTEMPTS, SpecFetchError, SpecFetchLimits, SpecInstallReport, SpecManifest,
        SpecVerifyReport, check_entry_limits, ensure_ok, extract_and_verify_bundle_bytes,
        limit_err, normalize_rel_path, read_bounded, unsafe_path, verify_file_map,
    };

    static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    fn upath(p: &Path, r: &str) -> SpecFetchError {
        unsafe_path(p.display().to_string(), r)
    }

    #[cfg(target_os = "macos")]
    fn is_trusted_root_symlink(path: &Path) -> bool {
        let Ok(rel) = path.strip_prefix("/") else {
            return false;
        };
        let Some(name) = rel.to_str().filter(|n| matches!(*n, "tmp" | "var" | "etc")) else {
            return false;
        };
        let Ok(target) = fs::read_link(path) else {
            return false;
        };
        let expected_rel = format!("private/{name}");
        let expected_abs = format!("/private/{name}");
        if target != Path::new(&expected_rel) && target != Path::new(&expected_abs) {
            return false;
        }
        let is_real_dir = |p: &str| {
            fs::symlink_metadata(p).is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir())
        };
        is_real_dir("/private") && is_real_dir(&expected_abs)
    }

    #[cfg(not(target_os = "macos"))]
    fn is_trusted_root_symlink(_path: &Path) -> bool {
        false
    }

    fn reject_symlink(path: &Path) -> Result<fs::Metadata, SpecFetchError> {
        let meta = fs::symlink_metadata(path)?;
        ensure_ok(!meta.file_type().is_symlink(), || {
            upath(path, "symlink disallowed")
        })?;
        Ok(meta)
    }

    fn read_regular_bounded(
        path: &Path,
        max_bytes: usize,
        label: &str,
    ) -> Result<Vec<u8>, SpecFetchError> {
        let meta = reject_symlink(path)?;
        ensure_ok(meta.is_file(), || upath(path, "must be a regular file"))?;
        ensure_ok(meta.len() <= max_bytes as u64, || {
            limit_err(format!("{label} exceeds max size ({max_bytes})"))
        })?;
        let file = fs::File::open(path)?;
        ensure_ok(file.metadata()?.is_file(), || {
            upath(path, "must be a regular file")
        })?;
        read_bounded(file, max_bytes, label)
    }

    fn ensure_dir_no_symlink(dir: &Path) -> Result<(), SpecFetchError> {
        let mut cur = PathBuf::new();
        for comp in dir.components() {
            cur.push(comp);
            match fs::symlink_metadata(&cur) {
                Ok(meta) if meta.file_type().is_symlink() && is_trusted_root_symlink(&cur) => {}
                Ok(meta) => {
                    ensure_ok(!meta.file_type().is_symlink(), || {
                        upath(&cur, "symlink dir")
                    })?;
                    ensure_ok(meta.is_dir(), || upath(&cur, "not a directory"))?;
                }
                Err(err) if err.kind() == ErrorKind::NotFound => fs::create_dir(&cur)?,
                Err(err) => return Err(SpecFetchError::Io(err)),
            }
        }
        Ok(())
    }

    fn write_atomic_no_symlink(dest: &Path, data: &[u8]) -> Result<bool, SpecFetchError> {
        match fs::symlink_metadata(dest) {
            Ok(meta) => {
                let ok = !meta.file_type().is_symlink() && meta.is_file();
                ensure_ok(ok, || upath(dest, "non-regular dest"))?;
                if meta.len() == data.len() as u64 {
                    let existing = read_regular_bounded(dest, data.len(), "existing spec file")?;
                    if blake3::hash(&existing) == blake3::hash(data) {
                        return Ok(false);
                    }
                }
            }
            Err(err) if err.kind() == ErrorKind::NotFound => {}
            Err(err) => return Err(SpecFetchError::Io(err)),
        }
        let parent = dest
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        ensure_dir_no_symlink(parent)?;
        let pid = std::process::id();
        for _ in 0..MAX_INSTALL_TMP_ATTEMPTS {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let cand = parent.join(format!(".gndli-spec-{pid}-{seq}.tmp"));
            match OpenOptions::new().write(true).create_new(true).open(&cand) {
                Ok(mut f) => {
                    let res = f.write_all(data).and_then(|()| f.sync_data());
                    drop(f);
                    if let Err(err) = res.and_then(|()| fs::rename(&cand, dest)) {
                        let _rm = fs::remove_file(&cand);
                        return Err(SpecFetchError::Io(err));
                    }
                    return Ok(true);
                }
                Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(SpecFetchError::Io(err)),
            }
        }
        Err(SpecFetchError::Io(std::io::Error::new(
            ErrorKind::AlreadyExists,
            "temp names exhausted",
        )))
    }

    fn collect_dir_files(
        dir: &Path,
        prefix: &str,
        depth: usize,
        limits: &SpecFetchLimits,
        total_bytes: &mut usize,
        out: &mut BTreeMap<String, Vec<u8>>,
    ) -> Result<(), SpecFetchError> {
        ensure_ok(depth <= limits.max_depth, || {
            limit_err("directory depth exceeds max_depth")
        })?;
        let mut items = fs::read_dir(dir)?.collect::<Result<Vec<_>, _>>()?;
        items.sort_by_key(fs::DirEntry::file_name);
        for entry in items {
            let name_os = entry.file_name();
            let full = entry.path();
            let Some(name) = name_os.to_str() else {
                return Err(upath(&full, "non-UTF-8 name"));
            };
            let meta = reject_symlink(&full)?;
            let raw_rel = if prefix.is_empty() {
                name.to_string()
            } else {
                format!("{prefix}/{name}")
            };
            if meta.is_dir() {
                collect_dir_files(&full, &raw_rel, depth + 1, limits, total_bytes, out)?;
            } else if meta.is_file() {
                let rel = normalize_rel_path(&raw_rel, limits.max_depth)?;
                let data = read_regular_bounded(&full, limits.max_file_bytes, &rel)?;
                check_entry_limits(out, &rel, data.len(), total_bytes, limits, "dir")?;
                let _prev = out.insert(rel, data);
            } else {
                return Err(upath(&full, "non-regular file disallowed"));
            }
        }
        Ok(())
    }

    fn write_verified_tree(
        files: &BTreeMap<String, Vec<u8>>,
        dest_dir: &Path,
        bundle_blake3: Option<String>,
        tree_blake3: String,
    ) -> Result<SpecInstallReport, SpecFetchError> {
        ensure_dir_no_symlink(dest_dir)?;
        let (mut installed, mut skipped, mut total_bytes) = (0usize, 0usize, 0u64);
        for (rel, data) in files {
            let mut target = dest_dir.to_path_buf();
            rel.split('/').for_each(|seg| target.push(seg));
            if write_atomic_no_symlink(&target, data)? {
                installed += 1;
            } else {
                skipped += 1;
            }
            total_bytes = total_bytes.saturating_add(data.len() as u64);
        }
        Ok(SpecInstallReport {
            bundle_blake3,
            tree_blake3,
            files_installed: installed,
            files_skipped: skipped,
            total_bytes,
        })
    }

    struct VerifiedDir {
        files: BTreeMap<String, Vec<u8>>,
        total_bytes: u64,
        tree_blake3: String,
    }

    fn load_and_verify_dir(
        dir: &Path,
        manifest: &SpecManifest,
        limits: &SpecFetchLimits,
    ) -> Result<VerifiedDir, SpecFetchError> {
        let meta = reject_symlink(dir)?;
        if !meta.is_dir() {
            return Err(upath(dir, "path is not a directory"));
        }
        let mut files = BTreeMap::new();
        let mut total_bytes = 0usize;
        collect_dir_files(dir, "", 0, limits, &mut total_bytes, &mut files)?;
        let tree_blake3 = verify_file_map(&files, Some(manifest))?;
        Ok(VerifiedDir {
            files,
            total_bytes: total_bytes as u64,
            tree_blake3,
        })
    }

    /// Verify an on-disk specification directory strictly against `manifest` (no symlinks).
    // PUBLIC-SDK: host directory verifier for `gndli spec fetch` / `spec verify`.
    pub fn verify_spec_dir(
        dir: &Path,
        manifest: &SpecManifest,
        limits: &SpecFetchLimits,
    ) -> Result<SpecVerifyReport, SpecFetchError> {
        let v = load_and_verify_dir(dir, manifest, limits)?;
        Ok(SpecVerifyReport {
            files_verified: v.files.len(),
            total_bytes: v.total_bytes,
            tree_blake3: v.tree_blake3,
        })
    }

    /// Extract, verify, and atomically install a `tar`/`tar.gz`/`zip` bundle into `dest_dir`.
    // PUBLIC-SDK: installs verified spec bundle bytes into a local spec directory.
    pub fn install_spec_bundle_bytes(
        bytes: &[u8],
        dest_dir: &Path,
        expected_bundle_blake3: Option<&str>,
        manifest: Option<&SpecManifest>,
        limits: &SpecFetchLimits,
    ) -> Result<SpecInstallReport, SpecFetchError> {
        let v = extract_and_verify_bundle_bytes(bytes, expected_bundle_blake3, manifest, limits)?;
        write_verified_tree(&v.files, dest_dir, Some(v.bundle_blake3), v.tree_blake3)
    }

    /// Read, verify, and atomically install a local `tar`/`tar.gz`/`zip` bundle into `dest_dir`.
    // PUBLIC-SDK: primary host archive installer for `gndli spec fetch`.
    pub fn install_spec_bundle(
        bundle_path: &Path,
        dest_dir: &Path,
        expected_bundle_blake3: Option<&str>,
        manifest: Option<&SpecManifest>,
        limits: &SpecFetchLimits,
    ) -> Result<SpecInstallReport, SpecFetchError> {
        let max_bundle = limits
            .max_total_bytes
            .saturating_add(super::TAR_HEADER_OVERHEAD_CAP);
        let bytes = read_regular_bounded(bundle_path, max_bundle, "bundle file")?;
        install_spec_bundle_bytes(&bytes, dest_dir, expected_bundle_blake3, manifest, limits)
    }

    /// Verify a source directory against `manifest` and atomically install into `dest_dir`.
    // PUBLIC-SDK: verified local directory installer for `gndli spec fetch`.
    pub fn install_spec_dir(
        src_dir: &Path,
        dest_dir: &Path,
        manifest: &SpecManifest,
        limits: &SpecFetchLimits,
    ) -> Result<SpecInstallReport, SpecFetchError> {
        let v = load_and_verify_dir(src_dir, manifest, limits)?;
        write_verified_tree(&v.files, dest_dir, None, v.tree_blake3)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use host::{install_spec_bundle, install_spec_bundle_bytes, install_spec_dir, verify_spec_dir};
