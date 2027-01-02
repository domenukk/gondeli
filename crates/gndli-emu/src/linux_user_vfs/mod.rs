// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounded in-memory Copy-on-Write VFS overlay (`CowVfs`) and OCI / rootfs tarball loader.
//!
//! Strictly `#![forbid(unsafe_code)]`, 100% deterministic (`BTreeMap`/`BTreeSet`), and
//! `wasm32`-clean. Supports full writable POSIX mutations (`write`, `openat(O_CREAT|O_TRUNC|O_APPEND)`,
//! `rename`/`renameat`/`renameat2`, `mkdir`/`mkdirat`, `rmdir`, `unlink`/`unlinkat`,
//! `chmod`/`fchmod`/`fchmodat`, `truncate`/`ftruncate`, `symlink`/`symlinkat`, `readlink`,
//! `utimensat`) with strict `max_vfs_bytes` quota accounting and ZERO host disk writes.

pub mod tar_loader;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

pub use tar_loader::{load_rootfs_tar, load_rootfs_tar_path};

use crate::linux_user_stat::{MODE_DIR_PERMS, MODE_FILE_PERMS};

/// Maximum symbolic-link expansions permitted during one VFS path resolution (`SYMLOOP_MAX`).
const MAX_SYMLINK_HOPS: usize = 40;
/// Synthetic character device mode (`S_IFCHR | 0o666`).
pub(crate) const MODE_CHARDEV: u32 = 0o020_666;
/// Default permissions for `/tmp` (`0o1777`).
const MODE_TMP_DIR: u32 = 0o1777;
/// Default symlink permission bits (`0o777`).
pub(crate) const MODE_SYMLINK_PERMS: u32 = 0o777;
/// Fixed metadata accounting overhead per stored inode or whiteout entry (prevents inode/path DoS).
pub(crate) const VFS_INODE_OVERHEAD_BYTES: usize = 64;

const ENOENT: i64 = -2;
const EEXIST: i64 = -17;
const ENOTDIR: i64 = -20;
const EISDIR: i64 = -21;
const EINVAL: i64 = -22;
const ENOSPC: i64 = -28;
const ENOTEMPTY: i64 = -39;
const ELOOP: i64 = -40;

/// Linux `RENAME_NOREPLACE` flag for `renameat2`.
pub(crate) const RENAME_NOREPLACE: u64 = 1;
/// Linux `RENAME_EXCHANGE` flag for `renameat2`.
pub(crate) const RENAME_EXCHANGE: u64 = 2;

/// Typed errors produced when loading or mutating [`CowVfs`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum VfsError {
    /// Archive or caller path contained `..` traversal or a disallowed leading `/`.
    #[error("path traversal rejected: `{path}`")]
    PathTraversal {
        /// Offending archive or guest path.
        path: String,
    },
    /// Symlink target escaped the VFS root or a subsequent archive entry traversed a symlink.
    #[error("symlink escape rejected at `{path}` -> `{target}`")]
    SymlinkEscape {
        /// Archive path of the offending link or traversed path.
        path: String,
        /// Escaping symlink target.
        target: String,
    },
    /// Operation would exceed the configured `max_bytes` VFS memory cap.
    #[error("VFS byte quota exceeded (limit {limit} bytes, attempted {attempted} bytes)")]
    QuotaExceeded {
        /// Configured byte cap.
        limit: usize,
        /// Total bytes required by the attempted operation.
        attempted: usize,
    },
    /// Archive bytes could not be decoded as tar or gzip-compressed tar.
    #[error("invalid tar archive: {0}")]
    InvalidArchive(String),
    /// OCI or Docker image manifest / layer metadata was malformed.
    #[error("invalid OCI image manifest: {0}")]
    InvalidOciManifest(String),
    /// Host I/O error reading a tarball path.
    #[error("I/O error loading rootfs: {0}")]
    Io(String),
    /// Host path loading is unavailable on `wasm32`.
    #[error("loading rootfs from host path is unsupported on wasm32")]
    UnsupportedTarget,
}

/// Summary returned by [`load_rootfs_tar`] and [`load_rootfs_tar_path`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RootfsLoadReport {
    /// Regular files unpacked into the VFS.
    pub files_loaded: usize,
    /// Directories created in the VFS.
    pub dirs_loaded: usize,
    /// Symbolic links created in the VFS.
    pub symlinks_loaded: usize,
    /// OCI `.wh.*` / `.wh..wh..opq` whiteouts applied across layers.
    pub whiteouts_applied: usize,
    /// Number of tar layers unpacked (`1` for plain rootfs tarballs, `>= 1` for OCI images).
    pub layers_unpacked: usize,
    /// Total accounted payload bytes stored in the resulting [`CowVfs`].
    pub total_bytes: usize,
    /// OCI image `Entrypoint`, if present in image config JSON.
    pub oci_entrypoint: Vec<String>,
    /// OCI image `Cmd`, if present in image config JSON.
    pub oci_cmd: Vec<String>,
    /// OCI image `Env` entries (`KEY=VAL`), if present in image config JSON.
    pub oci_env: Vec<String>,
    /// OCI image `WorkingDir`, if present in image config JSON.
    pub oci_workdir: Option<String>,
}

/// Standard virtual character devices synthesized automatically under `/dev`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DevKind {
    /// `/dev/null` — reads EOF, discards writes.
    Null,
    /// `/dev/zero` — reads zero bytes, discards writes.
    Zero,
    /// `/dev/urandom` — reads deterministic/TTD PRNG bytes, discards writes.
    Urandom,
    /// `/dev/tty` — controlling terminal (supports TTY `ioctl`s and stdio routing).
    Tty,
}

/// Nanosecond-precision timestamps stored per `VfsNode` for `utimensat`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VfsTimes {
    /// Access time seconds.
    pub atime_sec: i64,
    /// Access time nanoseconds.
    pub atime_nsec: i64,
    /// Modification time seconds.
    pub mtime_sec: i64,
    /// Modification time nanoseconds.
    pub mtime_nsec: i64,
}

/// Kind and payload of one entry inside [`CowVfs`].
#[derive(Clone, Debug)]
pub(crate) enum VfsNodeKind {
    File(Arc<Vec<u8>>),
    Dir,
    Symlink(String),
    CharDev(DevKind),
}

/// One inode stored inside [`CowVfs`].
#[derive(Clone, Debug)]
pub(crate) struct VfsNode {
    pub kind: VfsNodeKind,
    pub mode: u32,
    pub times: VfsTimes,
}

impl VfsNode {
    pub fn byte_cost(&self) -> usize {
        match &self.kind {
            VfsNodeKind::File(data) => data.len(),
            VfsNodeKind::Symlink(target) => target.len(),
            VfsNodeKind::Dir | VfsNodeKind::CharDev(_) => 0,
        }
    }
}

/// One resolved VFS path entry.
#[derive(Clone, Debug)]
pub(crate) struct ResolvedVfsNode {
    pub path: String,
    pub node: VfsNode,
}

/// Bounded in-memory Copy-on-Write virtual filesystem overlay.
#[derive(Clone, Debug)]
pub struct CowVfs {
    pub(crate) nodes: BTreeMap<String, VfsNode>,
    pub(crate) whiteouts: BTreeSet<String>,
    used_bytes: usize,
    max_bytes: usize,
}

impl Default for CowVfs {
    fn default() -> Self {
        Self::new(crate::linux_user_limits::DEFAULT_MAX_VFS_BYTES)
    }
}

impl CowVfs {
    /// Create a new empty [`CowVfs`] bounded to `max_bytes`, pre-populated with `/`, `/tmp`,
    /// and standard `/dev/{null,zero,urandom,tty}` character device nodes.
    #[must_use]
    pub fn new(max_bytes: usize) -> Self {
        let mut vfs = Self {
            nodes: BTreeMap::new(),
            whiteouts: BTreeSet::new(),
            used_bytes: 0,
            max_bytes,
        };
        let _root = vfs.nodes.insert(
            "/".to_string(),
            VfsNode {
                kind: VfsNodeKind::Dir,
                mode: MODE_DIR_PERMS,
                times: VfsTimes::default(),
            },
        );
        vfs.ensure_standard_devices();
        vfs
    }

    /// Return the configured byte quota ceiling.
    #[must_use]
    pub const fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    /// Update the configured byte quota ceiling.
    pub fn set_max_bytes(&mut self, max_bytes: usize) {
        self.max_bytes = max_bytes;
    }

    /// Return total accounted payload bytes currently stored in this VFS.
    #[must_use]
    pub const fn used_bytes(&self) -> usize {
        self.used_bytes
    }

    /// Ensure `/`, `/tmp`, `/dev`, and `/dev/{null,zero,urandom,tty}` exist in the overlay.
    pub fn ensure_standard_devices(&mut self) {
        for (dir, mode) in [
            ("/", MODE_DIR_PERMS),
            ("/dev", MODE_DIR_PERMS),
            ("/tmp", MODE_TMP_DIR),
        ] {
            let _rem = self.whiteouts.remove(dir);
            let _ent = self.nodes.entry(dir.to_string()).or_insert(VfsNode {
                kind: VfsNodeKind::Dir,
                mode,
                times: VfsTimes::default(),
            });
        }
        for (path, dev) in [
            ("/dev/null", DevKind::Null),
            ("/dev/zero", DevKind::Zero),
            ("/dev/urandom", DevKind::Urandom),
            ("/dev/tty", DevKind::Tty),
        ] {
            let _rem = self.whiteouts.remove(path);
            let _ent = self.nodes.entry(path.to_string()).or_insert(VfsNode {
                kind: VfsNodeKind::CharDev(dev),
                mode: MODE_CHARDEV,
                times: VfsTimes::default(),
            });
        }
    }

    /// Insert or replace a regular file at `path`, creating parent directories as needed.
    ///
    /// # Errors
    ///
    /// Returns [`VfsError::QuotaExceeded`] if adding `bytes` plus inode/path metadata would exceed
    /// [`Self::max_bytes`].
    pub fn insert_file(&mut self, path: &str, bytes: Vec<u8>, mode: u32) -> Result<(), VfsError> {
        let norm = normalize_vfs_path(path);
        let (freed, added) = self.upsert_quota_delta(&norm, bytes.len());
        self.check_quota_change(freed, added)?;
        self.ensure_parent_dirs(&norm);
        let _rem = self.whiteouts.remove(&norm);
        self.apply_quota_change(freed, added);
        let _prev = self.nodes.insert(
            norm,
            VfsNode {
                kind: VfsNodeKind::File(Arc::new(bytes)),
                mode: mode & 0o7777,
                times: VfsTimes::default(),
            },
        );
        Ok(())
    }

    /// Insert or update a directory at `path`, creating missing parent directories (enforcing quota).
    ///
    /// # Errors
    ///
    /// Returns [`VfsError::QuotaExceeded`] if adding the directory metadata exceeds [`Self::max_bytes`].
    pub fn insert_dir(&mut self, path: &str, mode: u32) -> Result<(), VfsError> {
        let norm = normalize_vfs_path(path);
        let (freed, added) = self.upsert_quota_delta(&norm, 0);
        self.check_quota_change(freed, added)?;
        self.ensure_parent_dirs(&norm);
        let _rem = self.whiteouts.remove(&norm);
        self.apply_quota_change(freed, added);
        let _prev = self.nodes.insert(
            norm,
            VfsNode {
                kind: VfsNodeKind::Dir,
                mode: mode & 0o7777,
                times: VfsTimes::default(),
            },
        );
        Ok(())
    }

    /// Insert or replace a symbolic link at `path` pointing to `target`.
    ///
    /// # Errors
    ///
    /// Returns [`VfsError::QuotaExceeded`] if storing `target` plus metadata exceeds [`Self::max_bytes`].
    pub fn insert_symlink(&mut self, path: &str, target: &str) -> Result<(), VfsError> {
        let norm = normalize_vfs_path(path);
        let (freed, added) = self.upsert_quota_delta(&norm, target.len());
        self.check_quota_change(freed, added)?;
        self.ensure_parent_dirs(&norm);
        let _rem = self.whiteouts.remove(&norm);
        self.apply_quota_change(freed, added);
        let _prev = self.nodes.insert(
            norm,
            VfsNode {
                kind: VfsNodeKind::Symlink(target.to_string()),
                mode: MODE_SYMLINK_PERMS,
                times: VfsTimes::default(),
            },
        );
        Ok(())
    }

    /// Read a regular file at `path` (following symbolic links inside the VFS).
    #[must_use]
    pub fn read_file(&self, path: &str) -> Option<Vec<u8>> {
        let resolved = match self.resolve(path, true) {
            Ok(Some(r)) => r,
            Ok(None) => return None,
            Err(_errno) => return None,
        };
        match resolved.node.kind {
            VfsNodeKind::File(data) => Some(data.as_ref().clone()),
            _ => None,
        }
    }

    /// Return `true` when `path` currently resolves to an existing node inside the VFS.
    #[must_use]
    pub fn exists(&self, path: &str) -> bool {
        matches!(self.resolve(path, false), Ok(Some(_)))
    }

    /// Return `true` if `path` or any ancestor of `path` has been whited out (deleted).
    pub(crate) fn is_whited_out(&self, abs_path: &str) -> bool {
        let norm = normalize_vfs_path(abs_path);
        if self.whiteouts.contains(&norm) {
            return true;
        }
        let mut cur = norm.as_str();
        while let Some(pos) = cur.rfind('/') {
            if pos == 0 {
                break;
            }
            cur = &cur[..pos];
            if self.whiteouts.contains(cur) {
                return true;
            }
        }
        false
    }

    /// Apply a whiteout removing `path` and all descendants beneath it (for OCI layers or unlink).
    pub(crate) fn apply_whiteout(
        &mut self,
        abs_path: &str,
        record_tombstone: bool,
    ) -> Result<(), i64> {
        let norm = normalize_vfs_path(abs_path);
        if norm == "/" {
            return Ok(());
        }
        let prefix = format!("{norm}/");
        let keys: Vec<String> = self
            .nodes
            .keys()
            .filter(|k| k.as_str() == norm.as_str() || k.starts_with(&prefix))
            .cloned()
            .collect();
        let freed: usize = keys
            .iter()
            .filter_map(|k| self.nodes.get(k).map(|n| entry_cost(k, n.byte_cost())))
            .fold(0usize, usize::saturating_add);
        let added = if record_tombstone && !self.whiteouts.contains(&norm) {
            whiteout_cost(&norm)
        } else {
            0
        };
        self.check_quota_change(freed, added)
            .map_err(|_err| ENOSPC)?;
        for key in keys {
            let _old = self.nodes.remove(&key);
        }
        if record_tombstone {
            let _ins = self.whiteouts.insert(norm);
        }
        self.apply_quota_change(freed, added);
        Ok(())
    }

    /// Apply an OCI opaque directory whiteout (`.wh..wh..opq`) clearing all children of `dir`.
    pub(crate) fn apply_opaque_dir(&mut self, dir: &str) {
        let norm = normalize_vfs_path(dir);
        let prefix = if norm == "/" {
            "/".to_string()
        } else {
            format!("{norm}/")
        };
        let keys: Vec<String> = self
            .nodes
            .keys()
            .filter(|k| k.starts_with(&prefix) && k.as_str() != norm.as_str())
            .cloned()
            .collect();
        for key in keys {
            if let Some(old) = self.nodes.remove(&key) {
                self.used_bytes = self
                    .used_bytes
                    .saturating_sub(entry_cost(&key, old.byte_cost()));
            }
        }
    }

    /// Resolve `abs_path` inside `CowVfs` alone (expanding symlinks up to `MAX_SYMLINK_HOPS`).
    ///
    /// Returns `Ok(None)` when the path does not exist in `CowVfs` (callers may then check a
    /// read-only lower host sysroot unless [`Self::is_whited_out`] is true).
    pub(crate) fn resolve(
        &self,
        abs_path: &str,
        follow_final: bool,
    ) -> Result<Option<ResolvedVfsNode>, i64> {
        let mut stack: Vec<String> = Vec::new();
        let mut pending: Vec<String> = abs_path
            .split('/')
            .filter(|c| !c.is_empty() && *c != ".")
            .map(str::to_string)
            .collect();
        pending.reverse();
        let mut hops = 0usize;

        while let Some(comp) = pending.pop() {
            if comp == ".." {
                let _popped = stack.pop();
                continue;
            }
            let is_last = pending.is_empty();
            stack.push(comp);
            let cur = join_stack(&stack);
            match self.nodes.get(&cur) {
                None => {
                    return Ok(None);
                }
                Some(node) => match &node.kind {
                    VfsNodeKind::Symlink(target) if !is_last || follow_final => {
                        hops += 1;
                        if hops > MAX_SYMLINK_HOPS {
                            return Err(ELOOP);
                        }
                        let _popped = stack.pop();
                        if target.starts_with('/') {
                            stack.clear();
                        }
                        let mut expanded: Vec<String> = target
                            .split('/')
                            .filter(|c| !c.is_empty() && *c != ".")
                            .map(str::to_string)
                            .collect();
                        expanded.reverse();
                        pending.extend(expanded);
                    }
                    VfsNodeKind::Dir => {
                        if is_last {
                            return Ok(Some(ResolvedVfsNode {
                                path: cur,
                                node: node.clone(),
                            }));
                        }
                    }
                    _ => {
                        if !is_last {
                            return Err(ENOTDIR);
                        }
                        return Ok(Some(ResolvedVfsNode {
                            path: cur,
                            node: node.clone(),
                        }));
                    }
                },
            }
        }
        let cur = join_stack(&stack);
        Ok(self
            .nodes
            .get(&cur)
            .cloned()
            .map(|node| ResolvedVfsNode { path: cur, node }))
    }

    /// Resolve the parent directory of `abs_path` and return `(parent_path, final_name)`.
    pub(crate) fn resolve_parent(&self, abs_path: &str) -> Result<(String, String), i64> {
        let norm = normalize_vfs_path(abs_path);
        if norm == "/" {
            return Err(EINVAL);
        }
        let (parent_raw, name) = match norm.rsplit_once('/') {
            Some(("", n)) => ("/", n),
            Some((p, n)) => (p, n),
            None => ("/", norm.as_str()),
        };
        if name.is_empty() {
            return Err(EINVAL);
        }
        match self.resolve(parent_raw, true)? {
            Some(ResolvedVfsNode {
                path,
                node:
                    VfsNode {
                        kind: VfsNodeKind::Dir,
                        ..
                    },
            }) => Ok((path, name.to_string())),
            Some(_) => Err(ENOTDIR),
            None => Err(ENOENT),
        }
    }

    /// Reserve additional bytes in the VFS quota (returns `ENOSPC` on overflow).
    pub(crate) fn reserve_quota(&mut self, delta: usize) -> Result<(), i64> {
        let next = self.used_bytes.checked_add(delta).ok_or(ENOSPC)?;
        if next > self.max_bytes {
            return Err(ENOSPC);
        }
        self.used_bytes = next;
        Ok(())
    }

    /// Release bytes back into the VFS quota.
    pub(crate) fn release_quota(&mut self, delta: usize) {
        self.used_bytes = self.used_bytes.saturating_sub(delta);
    }

    /// Replace the contents of a regular file (copy-up or create) enforcing quota.
    pub(crate) fn put_file_bytes(
        &mut self,
        abs_path: &str,
        bytes: Vec<u8>,
        mode: Option<u32>,
    ) -> Result<(), i64> {
        let norm = normalize_vfs_path(abs_path);
        let (freed, added) = self.upsert_quota_delta(&norm, bytes.len());
        self.check_quota_change(freed, added)
            .map_err(|_err| ENOSPC)?;
        let keep_mode = mode
            .or_else(|| self.nodes.get(&norm).map(|n| n.mode))
            .unwrap_or(MODE_FILE_PERMS);
        let keep_times = self.nodes.get(&norm).map(|n| n.times).unwrap_or_default();
        self.ensure_parent_dirs(&norm);
        let _rem = self.whiteouts.remove(&norm);
        self.apply_quota_change(freed, added);
        let _prev = self.nodes.insert(
            norm,
            VfsNode {
                kind: VfsNodeKind::File(Arc::new(bytes)),
                mode: keep_mode & 0o7777,
                times: keep_times,
            },
        );
        Ok(())
    }

    /// Truncate or zero-extend an existing regular file at `abs_path` to `new_len`.
    pub(crate) fn truncate_file(&mut self, abs_path: &str, new_len: usize) -> Result<(), i64> {
        let norm = normalize_vfs_path(abs_path);
        let Some(node) = self.nodes.get(&norm) else {
            return Err(ENOENT);
        };
        let VfsNodeKind::File(ref data) = node.kind else {
            return Err(EISDIR);
        };
        let old_len = data.len();
        self.check_quota_change(old_cost_of(old_len), new_len)
            .map_err(|_err| ENOSPC)?;
        self.apply_quota_change(old_len, new_len);
        if let Some(VfsNode {
            kind: VfsNodeKind::File(arc),
            ..
        }) = self.nodes.get_mut(&norm)
        {
            Arc::make_mut(arc).resize(new_len, 0);
        }
        Ok(())
    }

    /// Create directory at `abs_path` (`mkdir`/`mkdirat` semantics: parent must exist).
    pub(crate) fn mkdir(
        &mut self,
        abs_path: &str,
        mode: u32,
        exists_in_lower: bool,
    ) -> Result<(), i64> {
        let (parent, name) = self.resolve_parent(abs_path)?;
        let full = child_path(&parent, &name);
        if self.nodes.contains_key(&full) || (exists_in_lower && !self.is_whited_out(&full)) {
            return Err(EEXIST);
        }
        let freed = if self.whiteouts.contains(&full) {
            whiteout_cost(&full)
        } else {
            0
        };
        let added = entry_cost(&full, 0);
        self.check_quota_change(freed, added)
            .map_err(|_err| ENOSPC)?;
        let _rem = self.whiteouts.remove(&full);
        self.apply_quota_change(freed, added);
        let _prev = self.nodes.insert(
            full,
            VfsNode {
                kind: VfsNodeKind::Dir,
                mode: mode & 0o7777,
                times: VfsTimes::default(),
            },
        );
        Ok(())
    }

    /// Remove an empty directory at `abs_path`.
    pub(crate) fn rmdir(&mut self, abs_path: &str, lower_children_empty: bool) -> Result<(), i64> {
        let norm = normalize_vfs_path(abs_path);
        if norm == "/" {
            return Err(EINVAL);
        }
        if let Some(node) = self.nodes.get(&norm)
            && !matches!(node.kind, VfsNodeKind::Dir)
        {
            return Err(ENOTDIR);
        }
        if !lower_children_empty || self.has_direct_children(&norm) {
            return Err(ENOTEMPTY);
        }
        self.apply_whiteout(&norm, true)
    }

    /// Remove a non-directory entry at `abs_path`.
    pub(crate) fn unlink(&mut self, abs_path: &str) -> Result<(), i64> {
        let norm = normalize_vfs_path(abs_path);
        if let Some(node) = self.nodes.get(&norm)
            && matches!(node.kind, VfsNodeKind::Dir)
        {
            return Err(EISDIR);
        }
        self.apply_whiteout(&norm, true)
    }

    /// Rename `old_abs` to `new_abs` supporting `RENAME_NOREPLACE` and `RENAME_EXCHANGE`.
    pub(crate) fn rename(&mut self, old_abs: &str, new_abs: &str, flags: u64) -> Result<(), i64> {
        let old_norm = normalize_vfs_path(old_abs);
        let new_norm = normalize_vfs_path(new_abs);
        if old_norm == "/" || new_norm == "/" {
            return Err(EINVAL);
        }
        if old_norm == new_norm {
            return Ok(());
        }
        if !self.nodes.contains_key(&old_norm) {
            return Err(ENOENT);
        }
        let target_exists = self.nodes.contains_key(&new_norm);
        if flags & RENAME_NOREPLACE != 0 && target_exists {
            return Err(EEXIST);
        }
        if flags & RENAME_EXCHANGE != 0 {
            if !target_exists {
                return Err(ENOENT);
            }
            let a = self.nodes.remove(&old_norm).ok_or(ENOENT)?;
            let b = self.nodes.remove(&new_norm).ok_or(ENOENT)?;
            let _ra = self.nodes.insert(new_norm, a);
            let _rb = self.nodes.insert(old_norm, b);
            return Ok(());
        }
        if new_norm.starts_with(&format!("{old_norm}/")) {
            return Err(EINVAL);
        }
        if let Some(dst_node) = self.nodes.get(&new_norm) {
            let src_is_dir = matches!(
                self.nodes.get(&old_norm).map(|n| &n.kind),
                Some(VfsNodeKind::Dir)
            );
            let dst_is_dir = matches!(dst_node.kind, VfsNodeKind::Dir);
            if src_is_dir && !dst_is_dir {
                return Err(ENOTDIR);
            }
            if !src_is_dir && dst_is_dir {
                return Err(EISDIR);
            }
            if dst_is_dir && self.has_direct_children(&new_norm) {
                return Err(ENOTEMPTY);
            }
        }
        let old_prefix = format!("{old_norm}/");
        let moving_keys: Vec<String> = self
            .nodes
            .keys()
            .filter(|k| k.as_str() == old_norm.as_str() || k.starts_with(&old_prefix))
            .cloned()
            .collect();
        // Pre-validate quota delta (key length delta + tombstone for `old_norm` - overwritten dst).
        let new_prefix = format!("{new_norm}/");
        let mut freed: usize = self
            .nodes
            .iter()
            .filter(|(k, _)| k.as_str() == new_norm.as_str() || k.starts_with(&new_prefix))
            .map(|(k, n)| entry_cost(k, n.byte_cost()))
            .fold(0usize, usize::saturating_add);
        let mut added: usize = if self.whiteouts.contains(&old_norm) {
            0
        } else {
            whiteout_cost(&old_norm)
        };
        for key in &moving_keys {
            let suffix = key.strip_prefix(&old_norm).unwrap_or("");
            let dst_key = format!("{new_norm}{suffix}");
            freed = freed.saturating_add(key.len());
            added = added.saturating_add(dst_key.len());
            if self.whiteouts.contains(&dst_key) {
                freed = freed.saturating_add(whiteout_cost(&dst_key));
            }
        }
        self.check_quota_change(freed, added)
            .map_err(|_err| ENOSPC)?;
        let dst_keys: Vec<String> = self
            .nodes
            .keys()
            .filter(|k| k.as_str() == new_norm.as_str() || k.starts_with(&new_prefix))
            .cloned()
            .collect();
        for k in dst_keys {
            let _old = self.nodes.remove(&k);
        }
        let mut moved = Vec::with_capacity(moving_keys.len());
        for key in moving_keys {
            if let Some(node) = self.nodes.remove(&key) {
                let suffix = key.strip_prefix(&old_norm).unwrap_or("");
                moved.push((format!("{new_norm}{suffix}"), node));
            }
        }
        let _w = self.whiteouts.insert(old_norm);
        for (dst_key, node) in moved {
            let _rem = self.whiteouts.remove(&dst_key);
            let _ins = self.nodes.insert(dst_key, node);
        }
        self.apply_quota_change(freed, added);
        Ok(())
    }

    /// Update permission bits on `abs_path`.
    pub(crate) fn chmod(&mut self, abs_path: &str, mode: u32) -> Result<(), i64> {
        let norm = normalize_vfs_path(abs_path);
        let node = self.nodes.get_mut(&norm).ok_or(ENOENT)?;
        node.mode = mode & 0o7777;
        Ok(())
    }

    /// Update timestamps on `abs_path`.
    pub(crate) fn utimens(&mut self, abs_path: &str, times: VfsTimes) -> Result<(), i64> {
        let norm = normalize_vfs_path(abs_path);
        let node = self.nodes.get_mut(&norm).ok_or(ENOENT)?;
        node.times = times;
        Ok(())
    }

    /// List direct children of directory `dir_abs` inside `CowVfs`.
    pub(crate) fn direct_children(&self, dir_abs: &str) -> BTreeMap<String, &VfsNode> {
        let norm = normalize_vfs_path(dir_abs);
        let prefix = if norm == "/" {
            "/".to_string()
        } else {
            format!("{norm}/")
        };
        let mut out = BTreeMap::new();
        for (key, node) in &self.nodes {
            let Some(rest) = key.strip_prefix(&prefix) else {
                continue;
            };
            if rest.is_empty() || rest.contains('/') {
                continue;
            }
            let _prev = out.insert(rest.to_string(), node);
        }
        out
    }

    fn has_direct_children(&self, dir_norm: &str) -> bool {
        let prefix = if dir_norm == "/" {
            "/".to_string()
        } else {
            format!("{dir_norm}/")
        };
        self.nodes
            .keys()
            .any(|k| k.starts_with(&prefix) && k.len() > prefix.len())
    }

    pub(crate) fn node_entry_cost(&self, abs_path: &str) -> usize {
        let norm = normalize_vfs_path(abs_path);
        self.nodes
            .get(&norm)
            .map_or(0, |n| entry_cost(&norm, n.byte_cost()))
    }

    fn upsert_quota_delta(&self, norm: &str, payload_len: usize) -> (usize, usize) {
        let mut freed = self
            .nodes
            .get(norm)
            .map_or(0, |n| entry_cost(norm, n.byte_cost()));
        if self.whiteouts.contains(norm) {
            freed = freed.saturating_add(whiteout_cost(norm));
        }
        let mut added = entry_cost(norm, payload_len);
        let mut cur = String::new();
        let parts: Vec<&str> = norm.split('/').filter(|s| !s.is_empty()).collect();
        for part in parts.iter().take(parts.len().saturating_sub(1)) {
            cur.push('/');
            cur.push_str(part);
            if self.whiteouts.contains(&cur) {
                freed = freed.saturating_add(whiteout_cost(&cur));
            }
            if !self.nodes.contains_key(&cur) {
                added = added.saturating_add(entry_cost(&cur, 0));
            }
        }
        (freed, added)
    }

    fn ensure_parent_dirs(&mut self, norm: &str) {
        let mut cur = String::new();
        let parts: Vec<&str> = norm.split('/').filter(|s| !s.is_empty()).collect();
        for part in parts.iter().take(parts.len().saturating_sub(1)) {
            cur.push('/');
            cur.push_str(part);
            let _rem = self.whiteouts.remove(&cur);
            let _ent = self.nodes.entry(cur.clone()).or_insert(VfsNode {
                kind: VfsNodeKind::Dir,
                mode: MODE_DIR_PERMS,
                times: VfsTimes::default(),
            });
        }
    }

    fn check_quota_change(&self, old_cost: usize, new_cost: usize) -> Result<(), VfsError> {
        let base = self.used_bytes.saturating_sub(old_cost);
        let attempted = base.checked_add(new_cost).ok_or(VfsError::QuotaExceeded {
            limit: self.max_bytes,
            attempted: usize::MAX,
        })?;
        if attempted > self.max_bytes {
            return Err(VfsError::QuotaExceeded {
                limit: self.max_bytes,
                attempted,
            });
        }
        Ok(())
    }

    fn apply_quota_change(&mut self, old_cost: usize, new_cost: usize) {
        self.used_bytes = self
            .used_bytes
            .saturating_sub(old_cost)
            .saturating_add(new_cost);
    }
}

const fn old_cost_of(len: usize) -> usize {
    len
}

const fn entry_cost(path: &str, payload_len: usize) -> usize {
    path.len()
        .saturating_add(VFS_INODE_OVERHEAD_BYTES)
        .saturating_add(payload_len)
}

const fn whiteout_cost(path: &str) -> usize {
    path.len().saturating_add(VFS_INODE_OVERHEAD_BYTES)
}

/// Lexically normalize a guest path inside `CowVfs` (`..` clamps at `/`).
pub(crate) fn normalize_vfs_path(path: &str) -> String {
    let mut stack: Vec<&str> = Vec::new();
    for comp in path.split('/') {
        match comp {
            "" | "." => {}
            ".." => {
                let _popped = stack.pop();
            }
            other => stack.push(other),
        }
    }
    let mut out = String::from("/");
    out.push_str(&stack.join("/"));
    out
}

fn join_stack(stack: &[String]) -> String {
    let mut out = String::from("/");
    out.push_str(&stack.join("/"));
    out
}

fn child_path(parent: &str, name: &str) -> String {
    if parent == "/" {
        format!("/{name}")
    } else {
        format!("{parent}/{name}")
    }
}
