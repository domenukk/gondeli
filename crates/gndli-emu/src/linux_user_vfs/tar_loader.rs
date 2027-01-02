// SPDX-License-Identifier: MIT OR Apache-2.0
//! Portable `.tar`, `.tar.gz`/`.tgz`, and OCI/Docker image tarball loader backed by
//! off-the-shelf `tar` and `flate2` crates.
//!
//! Security invariants enforced unconditionally on every entry:
//! - Rejects `..` path components and raw leading `/` paths (`VfsError::PathTraversal`).
//! - Rejects relative symlinks that climb above `/` and rejects any entry traversing an
//!   already-extracted symlink component (`VfsError::SymlinkEscape`).
//! - Enforces `max_bytes` via streaming bounded reads (`.take(remaining + 1)`) BEFORE
//!   allocating full buffers, neutralizing gzip/tar bombs cleanly with `VfsError::QuotaExceeded`.
//! - Unpacks OCI / Docker image manifest layers in order and applies `.wh.<name>` and
//!   `.wh..wh..opq` whiteouts cleanly.

use std::collections::BTreeMap;
use std::io::{Cursor, Read};
use std::path::Path;

use flate2::read::GzDecoder;
use serde::Deserialize;
use tar::{Archive, EntryType};

use super::{CowVfs, RootfsLoadReport, VfsError, VfsNodeKind, normalize_vfs_path};

/// Gzip magic header bytes (`RFC 1952`).
const GZIP_MAGIC: [u8; 2] = [0x1f, 0x8b];
/// Maximum archive entries processed across all layers (anti-inode-bomb cap).
const MAX_TAR_ENTRIES: usize = 100_000;
/// Maximum raw compressed/uncompressed tarball file size read from disk (`512 MiB`).
#[cfg(not(target_arch = "wasm32"))]
const MAX_HOST_TARBALL_BYTES: u64 = 512 * 1024 * 1024;
/// Maximum size of one OCI JSON metadata file (`manifest.json`, `index.json`, image config).
const MAX_OCI_JSON_BYTES: usize = 4 * 1024 * 1024;
/// OCI opaque directory whiteout marker filename.
const OCI_OPAQUE_WHITEOUT: &str = ".wh..wh..opq";
/// OCI single-entry whiteout filename prefix.
const OCI_WHITEOUT_PREFIX: &str = ".wh.";
/// Default file mode when a tar header omits mode bits.
const DEFAULT_TAR_FILE_MODE: u32 = 0o644;
/// Default directory mode when a tar header omits mode bits.
const DEFAULT_TAR_DIR_MODE: u32 = 0o755;

/// Docker `docker save` `manifest.json` entry.
#[derive(Debug, Deserialize)]
struct DockerManifestItem {
    #[serde(rename = "Config")]
    config: Option<String>,
    #[serde(rename = "Layers")]
    layers: Vec<String>,
}

/// OCI Image Layout `index.json`.
#[derive(Debug, Deserialize)]
struct OciIndex {
    manifests: Vec<OciDescriptor>,
}

/// OCI content descriptor.
#[derive(Debug, Deserialize)]
struct OciDescriptor {
    digest: String,
    #[serde(rename = "mediaType", default)]
    _media_type: String,
}

/// OCI image manifest JSON.
#[derive(Debug, Deserialize)]
struct OciManifest {
    config: Option<OciDescriptor>,
    layers: Vec<OciDescriptor>,
}

/// OCI / Docker image config JSON (`config` sub-object).
#[derive(Debug, Deserialize)]
struct ImageConfigWrapper {
    config: Option<ImageRuntimeConfig>,
}

/// Subset of OCI / Docker runtime config exposed in [`RootfsLoadReport`].
#[derive(Debug, Deserialize)]
struct ImageRuntimeConfig {
    #[serde(rename = "Entrypoint", default)]
    entrypoint: Option<Vec<String>>,
    #[serde(rename = "Cmd", default)]
    cmd: Option<Vec<String>>,
    #[serde(rename = "Env", default)]
    env: Option<Vec<String>>,
    #[serde(rename = "WorkingDir", default)]
    working_dir: Option<String>,
}

/// Load a `.tar`, `.tar.gz`/`.tgz`, or OCI/Docker image tarball from raw `bytes` into a new
/// bounded [`CowVfs`] (capped at `max_bytes`), synthesizing `/dev/{null,zero,urandom,tty}`.
///
/// # Errors
///
/// Returns [`VfsError`] on path traversal (`..` or absolute path), symlink escape, quota
/// overflow, or corrupt tar/gzip/OCI metadata.
pub fn load_rootfs_tar(
    bytes: &[u8],
    max_bytes: usize,
) -> Result<(CowVfs, RootfsLoadReport), VfsError> {
    let mut vfs = CowVfs::new(max_bytes);
    let mut report = RootfsLoadReport::default();
    let mut entry_count = 0usize;

    // First inspect whether the outer archive is an OCI / Docker multi-layer tarball.
    if let Some(oci_bundle) = try_read_oci_bundle(bytes, max_bytes)? {
        unpack_oci_bundle(&oci_bundle, &mut vfs, &mut report, &mut entry_count)?;
    } else {
        unpack_tar_layer(bytes, &mut vfs, &mut report, &mut entry_count, false)?;
        report.layers_unpacked = 1;
    }

    vfs.ensure_standard_devices();
    report.total_bytes = vfs.used_bytes();
    Ok((vfs, report))
}

/// Load a `.tar`, `.tar.gz`/`.tgz`, or OCI/Docker image tarball from host file `path`.
///
/// On `wasm32-unknown-unknown`, always fails closed with [`VfsError::UnsupportedTarget`].
///
/// # Errors
///
/// Propagates host read failures as [`VfsError::Io`] and archive validation errors from
/// [`load_rootfs_tar`].
pub fn load_rootfs_tar_path(
    path: &Path,
    max_bytes: usize,
) -> Result<(CowVfs, RootfsLoadReport), VfsError> {
    #[cfg(target_arch = "wasm32")]
    {
        let _unused = (path, max_bytes);
        Err(VfsError::UnsupportedTarget)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let file = std::fs::File::open(path).map_err(|e| VfsError::Io(e.to_string()))?;
        let meta = file.metadata().map_err(|e| VfsError::Io(e.to_string()))?;
        if !meta.is_file() {
            return Err(VfsError::Io(format!(
                "`{}` is not a regular file",
                path.display()
            )));
        }
        let mut raw = Vec::new();
        let cap = MAX_HOST_TARBALL_BYTES;
        let read = file
            .take(cap + 1)
            .read_to_end(&mut raw)
            .map_err(|e| VfsError::Io(e.to_string()))?;
        if read as u64 > cap {
            return Err(VfsError::QuotaExceeded {
                limit: cap as usize,
                attempted: read,
            });
        }
        load_rootfs_tar(&raw, max_bytes)
    }
}

struct OciBundle {
    files: BTreeMap<String, Vec<u8>>,
    kind: OciBundleKind,
}

enum OciBundleKind {
    DockerManifest,
    OciLayout,
}

fn is_gzip(bytes: &[u8]) -> bool {
    bytes.len() >= 2 && bytes[0] == GZIP_MAGIC[0] && bytes[1] == GZIP_MAGIC[1]
}

/// Sentinel error message used by [`BoundedStream`] so callers map stream overflow to
/// [`VfsError::QuotaExceeded`].
const STREAM_QUOTA_SENTINEL: &str = "gndli_vfs_stream_quota_exceeded";

/// `Read` adapter capping total decompressed bytes read from a gzip/tar stream (anti-bomb).
struct BoundedStream<R> {
    inner: R,
    read: usize,
    limit: usize,
}

impl<R> BoundedStream<R> {
    const fn new(inner: R, limit: usize) -> Self {
        Self {
            inner,
            read: 0,
            limit,
        }
    }
}

impl<R: Read> Read for BoundedStream<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.read = self.read.saturating_add(n);
        if self.read > self.limit {
            return Err(std::io::Error::other(STREAM_QUOTA_SENTINEL));
        }
        Ok(n)
    }
}

fn map_archive_io_err(err: &std::io::Error, max_bytes: usize) -> VfsError {
    if err.to_string().contains(STREAM_QUOTA_SENTINEL) {
        VfsError::QuotaExceeded {
            limit: max_bytes,
            attempted: max_bytes.saturating_add(1),
        }
    } else {
        VfsError::InvalidArchive(err.to_string())
    }
}

fn stream_ceiling(max_bytes: usize) -> usize {
    // Allow generous tar header framing overhead (~2x + 4 MiB) while catching huge gzip bombs.
    max_bytes.saturating_mul(2).saturating_add(4 * 1024 * 1024)
}

fn read_bounded<R: Read>(
    reader: R,
    limit: usize,
    base_used: usize,
    total_limit: usize,
) -> Result<Vec<u8>, VfsError> {
    let mut buf = Vec::new();
    let take_cap = (limit as u64).saturating_add(1);
    reader
        .take(take_cap)
        .read_to_end(&mut buf)
        .map_err(|e| map_archive_io_err(&e, total_limit))?;
    if buf.len() > limit {
        return Err(VfsError::QuotaExceeded {
            limit: total_limit,
            attempted: base_used.saturating_add(buf.len()),
        });
    }
    Ok(buf)
}

/// Detect whether `bytes` is a Docker `manifest.json` or OCI `index.json` + `oci-layout` archive.
fn try_read_oci_bundle(bytes: &[u8], max_bytes: usize) -> Result<Option<OciBundle>, VfsError> {
    let ceiling = stream_ceiling(max_bytes);
    let has_docker_or_oci = if is_gzip(bytes) {
        probe_oci_markers(
            BoundedStream::new(GzDecoder::new(Cursor::new(bytes)), ceiling),
            max_bytes,
        )?
    } else {
        probe_oci_markers(Cursor::new(bytes), max_bytes)?
    };
    let Some(kind) = has_docker_or_oci else {
        return Ok(None);
    };
    // Allow reading the raw outer container layers bounded by max(max_bytes * 2, 16 MiB)
    // so compressed layer tarballs can be unpacked while enforcing `max_bytes` on the final VFS.
    let bundle_cap = max_bytes.saturating_mul(2).max(16 * 1024 * 1024);
    let files = if is_gzip(bytes) {
        extract_outer_oci_files(
            BoundedStream::new(GzDecoder::new(Cursor::new(bytes)), ceiling),
            bundle_cap,
            max_bytes,
        )?
    } else {
        extract_outer_oci_files(Cursor::new(bytes), bundle_cap, max_bytes)?
    };
    Ok(Some(OciBundle { files, kind }))
}

fn probe_oci_markers<R: Read>(
    reader: R,
    max_bytes: usize,
) -> Result<Option<OciBundleKind>, VfsError> {
    let mut archive = Archive::new(reader);
    let entries = archive
        .entries()
        .map_err(|e| map_archive_io_err(&e, max_bytes))?;
    let mut saw_manifest = false;
    let mut saw_index = false;
    let mut saw_oci_layout = false;
    let mut seen = 0usize;
    for entry_res in entries {
        seen += 1;
        if seen > MAX_TAR_ENTRIES {
            return Err(VfsError::InvalidArchive(
                "archive exceeds maximum entry count".to_string(),
            ));
        }
        let entry = entry_res.map_err(|e| map_archive_io_err(&e, max_bytes))?;
        let raw_path = entry_raw_path(&entry)?;
        let clean = raw_path.trim_start_matches("./");
        if clean == "manifest.json" {
            saw_manifest = true;
        } else if clean == "index.json" {
            saw_index = true;
        } else if clean == "oci-layout" {
            saw_oci_layout = true;
        }
    }
    if saw_oci_layout && saw_index {
        Ok(Some(OciBundleKind::OciLayout))
    } else if saw_manifest {
        Ok(Some(OciBundleKind::DockerManifest))
    } else {
        Ok(None)
    }
}

fn extract_outer_oci_files<R: Read>(
    reader: R,
    bundle_cap: usize,
    vfs_limit: usize,
) -> Result<BTreeMap<String, Vec<u8>>, VfsError> {
    let mut archive = Archive::new(reader);
    let entries = archive
        .entries()
        .map_err(|e| map_archive_io_err(&e, vfs_limit))?;
    let mut out = BTreeMap::new();
    let mut total = 0usize;
    let mut seen = 0usize;
    for entry_res in entries {
        seen += 1;
        if seen > MAX_TAR_ENTRIES {
            return Err(VfsError::InvalidArchive(
                "OCI archive exceeds maximum entry count".to_string(),
            ));
        }
        let entry = entry_res.map_err(|e| map_archive_io_err(&e, vfs_limit))?;
        if entry.header().entry_type() != EntryType::Regular {
            continue;
        }
        let raw_path = entry_raw_path(&entry)?;
        let validated = validate_archive_rel_path(&raw_path)?;
        let clean = validated.trim_start_matches('/').to_string();
        let rem = bundle_cap.saturating_sub(total);
        let data = read_bounded(entry, rem, total, vfs_limit)?;
        total = total.saturating_add(data.len());
        let _prev = out.insert(clean, data);
    }
    Ok(out)
}

fn unpack_oci_bundle(
    bundle: &OciBundle,
    vfs: &mut CowVfs,
    report: &mut RootfsLoadReport,
    entry_count: &mut usize,
) -> Result<(), VfsError> {
    let (config_bytes, layer_paths): (Option<&[u8]>, Vec<String>) =
        match bundle.kind {
            OciBundleKind::DockerManifest => {
                let raw = bundle.files.get("manifest.json").ok_or_else(|| {
                    VfsError::InvalidOciManifest("missing manifest.json".to_string())
                })?;
                if raw.len() > MAX_OCI_JSON_BYTES {
                    return Err(VfsError::InvalidOciManifest(
                        "manifest.json exceeds size cap".to_string(),
                    ));
                }
                let manifests: Vec<DockerManifestItem> = serde_json::from_slice(raw)
                    .map_err(|e| VfsError::InvalidOciManifest(e.to_string()))?;
                let first = manifests.into_iter().next().ok_or_else(|| {
                    VfsError::InvalidOciManifest("empty manifest.json".to_string())
                })?;
                let cfg = first
                    .config
                    .as_deref()
                    .and_then(|c| bundle.files.get(c.trim_start_matches("./")))
                    .map(Vec::as_slice);
                (cfg, first.layers)
            }
            OciBundleKind::OciLayout => {
                let idx_raw = bundle.files.get("index.json").ok_or_else(|| {
                    VfsError::InvalidOciManifest("missing index.json".to_string())
                })?;
                if idx_raw.len() > MAX_OCI_JSON_BYTES {
                    return Err(VfsError::InvalidOciManifest(
                        "index.json exceeds size cap".to_string(),
                    ));
                }
                let idx: OciIndex = serde_json::from_slice(idx_raw)
                    .map_err(|e| VfsError::InvalidOciManifest(e.to_string()))?;
                let first =
                    idx.manifests.into_iter().next().ok_or_else(|| {
                        VfsError::InvalidOciManifest("empty index.json".to_string())
                    })?;
                let manifest_path = digest_to_blob_path(&first.digest)?;
                let manifest_raw = bundle.files.get(&manifest_path).ok_or_else(|| {
                    VfsError::InvalidOciManifest(format!("missing manifest blob `{manifest_path}`"))
                })?;
                if manifest_raw.len() > MAX_OCI_JSON_BYTES {
                    return Err(VfsError::InvalidOciManifest(
                        "OCI manifest blob exceeds size cap".to_string(),
                    ));
                }
                let manifest: OciManifest = serde_json::from_slice(manifest_raw)
                    .map_err(|e| VfsError::InvalidOciManifest(e.to_string()))?;
                let cfg = match manifest.config {
                    Some(ref desc) => {
                        let p = digest_to_blob_path(&desc.digest)?;
                        bundle.files.get(&p).map(Vec::as_slice)
                    }
                    None => None,
                };
                let mut layers = Vec::with_capacity(manifest.layers.len());
                for desc in &manifest.layers {
                    layers.push(digest_to_blob_path(&desc.digest)?);
                }
                (cfg, layers)
            }
        };

    if let Some(cfg_raw) = config_bytes
        && cfg_raw.len() <= MAX_OCI_JSON_BYTES
        && let Ok(wrapper) = serde_json::from_slice::<ImageConfigWrapper>(cfg_raw)
        && let Some(rt) = wrapper.config
    {
        report.oci_entrypoint = rt.entrypoint.unwrap_or_default();
        report.oci_cmd = rt.cmd.unwrap_or_default();
        report.oci_env = rt.env.unwrap_or_default();
        report.oci_workdir = rt.working_dir.filter(|w| !w.is_empty());
    }

    for layer_rel in layer_paths {
        let key = layer_rel.trim_start_matches("./");
        let layer_bytes = bundle.files.get(key).ok_or_else(|| {
            VfsError::InvalidOciManifest(format!("missing layer archive `{key}`"))
        })?;
        unpack_tar_layer(layer_bytes, vfs, report, entry_count, true)?;
        report.layers_unpacked += 1;
    }
    Ok(())
}

fn digest_to_blob_path(digest: &str) -> Result<String, VfsError> {
    let Some((algo, hex)) = digest.split_once(':') else {
        return Err(VfsError::InvalidOciManifest(format!(
            "malformed OCI digest `{digest}`"
        )));
    };
    if algo.is_empty()
        || hex.is_empty()
        || !algo.chars().all(|c| c.is_ascii_alphanumeric())
        || !hex.chars().all(|c| c.is_ascii_hexdigit())
    {
        return Err(VfsError::InvalidOciManifest(format!(
            "invalid OCI digest `{digest}`"
        )));
    }
    Ok(format!("blobs/{algo}/{hex}"))
}

fn unpack_tar_layer(
    bytes: &[u8],
    vfs: &mut CowVfs,
    report: &mut RootfsLoadReport,
    entry_count: &mut usize,
    apply_whiteouts: bool,
) -> Result<(), VfsError> {
    if is_gzip(bytes) {
        let ceiling = stream_ceiling(vfs.max_bytes());
        unpack_tar_stream(
            BoundedStream::new(GzDecoder::new(Cursor::new(bytes)), ceiling),
            vfs,
            report,
            entry_count,
            apply_whiteouts,
        )
    } else {
        unpack_tar_stream(
            Cursor::new(bytes),
            vfs,
            report,
            entry_count,
            apply_whiteouts,
        )
    }
}

fn unpack_tar_stream<R: Read>(
    reader: R,
    vfs: &mut CowVfs,
    report: &mut RootfsLoadReport,
    entry_count: &mut usize,
    apply_whiteouts: bool,
) -> Result<(), VfsError> {
    let max_bytes = vfs.max_bytes();
    let mut archive = Archive::new(reader);
    let entries = archive
        .entries()
        .map_err(|e| map_archive_io_err(&e, max_bytes))?;

    for entry_res in entries {
        *entry_count += 1;
        if *entry_count > MAX_TAR_ENTRIES {
            return Err(VfsError::InvalidArchive(
                "archive exceeds maximum entry count".to_string(),
            ));
        }
        let entry = entry_res.map_err(|e| map_archive_io_err(&e, max_bytes))?;
        let raw_path = entry_raw_path(&entry)?;
        if raw_path.is_empty() || raw_path == "." || raw_path == "./" {
            continue;
        }
        let guest_path = validate_archive_rel_path(&raw_path)?;
        ensure_no_symlink_ancestor(vfs, &guest_path)?;

        let etype = entry.header().entry_type();
        let mode = entry.header().mode().unwrap_or(match etype {
            EntryType::Directory => DEFAULT_TAR_DIR_MODE,
            _ => DEFAULT_TAR_FILE_MODE,
        });

        if apply_whiteouts && handle_oci_whiteout(vfs, &guest_path, report)? {
            continue;
        }

        match etype {
            EntryType::Directory => {
                vfs.insert_dir(&guest_path, mode)?;
                report.dirs_loaded += 1;
            }
            EntryType::Regular | EntryType::Continuous => {
                let declared = entry.header().size().unwrap_or(0);
                let old_cost = vfs.node_entry_cost(&guest_path);
                let base_used = vfs.used_bytes().saturating_sub(old_cost);
                let remaining = vfs.max_bytes().saturating_sub(base_used);
                if declared > remaining as u64 {
                    return Err(VfsError::QuotaExceeded {
                        limit: vfs.max_bytes(),
                        attempted: base_used
                            .saturating_add(usize::try_from(declared).unwrap_or(usize::MAX)),
                    });
                }
                let data = read_bounded(entry, remaining, base_used, vfs.max_bytes())?;
                vfs.insert_file(&guest_path, data, mode)?;
                report.files_loaded += 1;
            }
            EntryType::Symlink => {
                let link_target = entry_link_name(&entry)?;
                validate_symlink_target(&guest_path, &link_target)?;
                vfs.insert_symlink(&guest_path, &link_target)?;
                report.symlinks_loaded += 1;
            }
            EntryType::Link => {
                // Hard link: resolve target within already-unpacked VFS and duplicate contents
                // safely under quota accounting (never linking to host!).
                let raw_target = entry_link_name(&entry)?;
                let target_guest = validate_archive_rel_path(&raw_target)?;
                let target_data = vfs.read_file(&target_guest).ok_or_else(|| {
                    VfsError::InvalidArchive(format!(
                        "hard link `{guest_path}` references missing target `{target_guest}`"
                    ))
                })?;
                vfs.insert_file(&guest_path, target_data, mode)?;
                report.files_loaded += 1;
            }
            EntryType::XHeader
            | EntryType::XGlobalHeader
            | EntryType::GNULongName
            | EntryType::GNULongLink => {}
            _ => {
                // Device nodes, FIFOs, etc. in untrusted tarballs are safely ignored
                // (`/dev/{null,zero,urandom,tty}` are synthesized explicitly by CowVfs).
            }
        }
    }
    Ok(())
}

fn handle_oci_whiteout(
    vfs: &mut CowVfs,
    guest_path: &str,
    report: &mut RootfsLoadReport,
) -> Result<bool, VfsError> {
    let (parent, name) = match guest_path.rsplit_once('/') {
        Some(("", n)) => ("/", n),
        Some((p, n)) => (p, n),
        None => ("/", guest_path),
    };
    if name == OCI_OPAQUE_WHITEOUT {
        vfs.apply_opaque_dir(parent);
        report.whiteouts_applied += 1;
        return Ok(true);
    }
    if let Some(target_name) = name.strip_prefix(OCI_WHITEOUT_PREFIX) {
        if target_name.is_empty() || target_name.contains('/') || matches!(target_name, "." | "..")
        {
            return Err(VfsError::PathTraversal {
                path: guest_path.to_string(),
            });
        }
        let target = if parent == "/" {
            format!("/{target_name}")
        } else {
            format!("{parent}/{target_name}")
        };
        vfs.apply_whiteout(&target, false)
            .map_err(|_errno| VfsError::QuotaExceeded {
                limit: vfs.max_bytes(),
                attempted: vfs.max_bytes().saturating_add(1),
            })?;
        report.whiteouts_applied += 1;
        return Ok(true);
    }
    Ok(false)
}

fn entry_raw_path<R: Read>(entry: &tar::Entry<'_, R>) -> Result<String, VfsError> {
    let raw = entry.path_bytes().iter().copied().collect::<Vec<u8>>();
    String::from_utf8(raw).map_err(|e| VfsError::InvalidArchive(format!("non-UTF-8 path: {e}")))
}

fn entry_link_name<R: Read>(entry: &tar::Entry<'_, R>) -> Result<String, VfsError> {
    let raw = entry
        .link_name_bytes()
        .ok_or_else(|| VfsError::InvalidArchive("symlink entry missing link target".to_string()))?;
    String::from_utf8(raw.into_owned())
        .map_err(|e| VfsError::InvalidArchive(format!("non-UTF-8 symlink target: {e}")))
}

/// Validate a tar archive path, strictly rejecting absolute leading `/` paths, `..` traversal,
/// NUL bytes, and Windows backslashes, and returning its normalized guest path (`/a/b`).
fn validate_archive_rel_path(raw: &str) -> Result<String, VfsError> {
    if raw.starts_with('/') || raw.contains('\0') || raw.contains('\\') {
        return Err(VfsError::PathTraversal {
            path: raw.to_string(),
        });
    }
    let mut parts = Vec::new();
    for comp in raw.split('/') {
        match comp {
            "" | "." => {}
            ".." => {
                return Err(VfsError::PathTraversal {
                    path: raw.to_string(),
                });
            }
            other => parts.push(other),
        }
    }
    if parts.is_empty() {
        return Ok("/".to_string());
    }
    let mut out = String::from("/");
    out.push_str(&parts.join("/"));
    Ok(out)
}

/// Verify no ancestor directory component of `guest_path` is an already-extracted symlink
/// (defeats classic `symlink -> /etc` followed by `symlink/pwn` tar-slip attacks).
fn ensure_no_symlink_ancestor(vfs: &CowVfs, guest_path: &str) -> Result<(), VfsError> {
    let parts: Vec<&str> = guest_path.split('/').filter(|s| !s.is_empty()).collect();
    let mut cur = String::new();
    for comp in parts.iter().take(parts.len().saturating_sub(1)) {
        cur.push('/');
        cur.push_str(comp);
        if let Some(node) = vfs.nodes.get(&cur)
            && let VfsNodeKind::Symlink(ref target) = node.kind
        {
            return Err(VfsError::SymlinkEscape {
                path: guest_path.to_string(),
                target: target.clone(),
            });
        }
    }
    Ok(())
}

/// Reject relative symlinks whose `..` hops climb above the VFS root `/` (or contain NULs).
///
/// Absolute symlinks (like `/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2`) are normal inside Linux
/// rootfs archives and are strictly confined inside `CowVfs` at resolution time; however, any
/// absolute symlink containing `..` traversal is rejected.
fn validate_symlink_target(guest_path: &str, target: &str) -> Result<(), VfsError> {
    if target.is_empty() || target.contains('\0') {
        return Err(VfsError::SymlinkEscape {
            path: guest_path.to_string(),
            target: target.to_string(),
        });
    }
    let norm = normalize_vfs_path(guest_path);
    let parent_depth = norm
        .split('/')
        .filter(|s| !s.is_empty())
        .count()
        .saturating_sub(1);
    let mut depth: isize = if target.starts_with('/') {
        0
    } else {
        parent_depth as isize
    };
    for comp in target.split('/') {
        match comp {
            "" | "." => {}
            ".." => {
                depth -= 1;
                if depth < 0 {
                    return Err(VfsError::SymlinkEscape {
                        path: guest_path.to_string(),
                        target: target.to_string(),
                    });
                }
            }
            _ => depth += 1,
        }
    }
    Ok(())
}
