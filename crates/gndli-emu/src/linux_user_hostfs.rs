// SPDX-License-Identifier: MIT OR Apache-2.0
//! Confined chroot-style host filesystem access for [`crate::linux_user::LinuxUserEnv`].
//!
//! Only compiled on non-`wasm32` targets and implemented strictly with portable `std::fs`
//! (no OS-specific `cfg`), so the same `--sysroot` semantics hold on Linux, macOS, and Windows.
//!
//! Guest paths are resolved component by component beneath the canonicalized sysroot:
//! `..` never climbs above the sysroot root, symbolic links are re-rooted inside the sysroot
//! (absolute targets restart at the sysroot root, relative targets resolve in place), loops
//! fail with `ELOOP`, and every resolved host path is finally re-canonicalized and verified to
//! remain beneath the canonical sysroot prefix (`EACCES` otherwise).

use std::fs;
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::linux_user_config::LinuxUserConfigError;

const ENOENT: i64 = -2;
const EIO: i64 = -5;
const EACCES: i64 = -13;
const EEXIST: i64 = -17;
const ENOTDIR: i64 = -20;
const EISDIR: i64 = -21;
const EFBIG: i64 = -27;
const ENAMETOOLONG: i64 = -36;
pub(crate) const ELOOP: i64 = -40;

/// Linux `SYMLOOP_MAX` (maximum symbolic-link expansions per lookup).
const MAX_SYMLINK_HOPS: usize = 40;
/// Linux `NAME_MAX`.
const MAX_NAME_LEN: usize = 255;
/// Maximum host file size buffered into a guest file descriptor.
pub(crate) const MAX_HOST_FILE_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum directory entries listed for one guest directory descriptor.
const MAX_DIR_ENTRIES: usize = 65_536;

/// Host metadata of one resolved path (symbolic links are never followed here).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HostNodeKind {
    File,
    Dir,
    Symlink,
}

/// One resolved guest path inside the sysroot.
#[derive(Clone, Debug)]
pub(crate) struct HostNode {
    pub host_path: PathBuf,
    pub guest_path: String,
    pub kind: Option<HostNodeKind>,
    pub len: u64,
}

/// One host directory entry exposed through `getdents64`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HostDirEntry {
    pub name: String,
    pub kind: HostNodeKind,
}

/// Canonicalized sysroot confining every guest path lookup.
#[derive(Clone, Debug)]
pub(crate) struct ConfinedRoot {
    root: PathBuf,
    writable: bool,
}

impl ConfinedRoot {
    /// Canonicalize `path` and verify it is a directory.
    pub fn new(path: &Path, writable: bool) -> Result<Self, LinuxUserConfigError> {
        let invalid = |reason: String| LinuxUserConfigError::InvalidSysroot {
            path: path.display().to_string(),
            reason,
        };
        let root = fs::canonicalize(path).map_err(|e| invalid(e.to_string()))?;
        let meta = fs::metadata(&root).map_err(|e| invalid(e.to_string()))?;
        if !meta.is_dir() {
            return Err(invalid("not a directory".to_string()));
        }
        Ok(Self { root, writable })
    }

    /// Return `true` when guest writes may reach the host.
    pub const fn writable(&self) -> bool {
        self.writable
    }

    /// Resolve absolute guest path `guest` inside the sysroot.
    ///
    /// Intermediate symbolic links are always expanded; the final component is expanded only
    /// when `follow_final` is set. A missing final component yields `kind == None` (so callers
    /// can implement `O_CREAT`); a missing intermediate component yields `ENOENT`.
    pub fn resolve(&self, guest: &str, follow_final: bool) -> Result<HostNode, i64> {
        let mut stack: Vec<String> = Vec::new();
        let mut pending: Vec<String> = split_components(guest)?;
        pending.reverse();
        let mut hops = 0usize;
        while let Some(comp) = pending.pop() {
            if comp == ".." {
                let _parent = stack.pop();
                continue;
            }
            let is_last = pending.is_empty();
            let candidate = self.host_path_of(&stack).join(&comp);
            match fs::symlink_metadata(&candidate) {
                Err(err) if err.kind() == ErrorKind::NotFound => {
                    if is_last {
                        stack.push(comp);
                        return self.finish(stack, None, 0, false);
                    }
                    return Err(ENOENT);
                }
                Err(err) => return Err(map_io_error(&err)),
                Ok(meta) if meta.file_type().is_symlink() && (!is_last || follow_final) => {
                    hops += 1;
                    if hops > MAX_SYMLINK_HOPS {
                        return Err(ELOOP);
                    }
                    let target = fs::read_link(&candidate).map_err(|e| map_io_error(&e))?;
                    let target = target.to_str().ok_or(ENOENT)?;
                    if target.starts_with('/') {
                        stack.clear();
                    }
                    let mut expanded = split_components(target)?;
                    expanded.reverse();
                    pending.extend(expanded);
                }
                Ok(meta) => {
                    let kind = if meta.file_type().is_symlink() {
                        HostNodeKind::Symlink
                    } else if meta.is_dir() {
                        HostNodeKind::Dir
                    } else {
                        HostNodeKind::File
                    };
                    if !is_last && kind != HostNodeKind::Dir {
                        return Err(ENOTDIR);
                    }
                    stack.push(comp);
                    if is_last {
                        return self.finish(stack, Some(kind), meta.len(), true);
                    }
                }
            }
        }
        let meta = fs::metadata(&self.root).map_err(|e| map_io_error(&e))?;
        self.finish(stack, Some(HostNodeKind::Dir), meta.len(), true)
    }

    fn host_path_of(&self, stack: &[String]) -> PathBuf {
        let mut path = self.root.clone();
        for comp in stack {
            path.push(comp);
        }
        path
    }

    fn finish(
        &self,
        stack: Vec<String>,
        kind: Option<HostNodeKind>,
        len: u64,
        exists: bool,
    ) -> Result<HostNode, i64> {
        let host_path = self.host_path_of(&stack);
        // Defense in depth: re-canonicalize the deepest existing ancestor (never following a
        // final symlink) and require it to stay beneath the canonical sysroot.
        let probe = if exists && kind != Some(HostNodeKind::Symlink) {
            host_path.clone()
        } else {
            host_path
                .parent()
                .map_or_else(|| self.root.clone(), Path::to_path_buf)
        };
        let canon = fs::canonicalize(&probe).map_err(|e| map_io_error(&e))?;
        if !canon.starts_with(&self.root) {
            return Err(EACCES);
        }
        let mut guest_path = String::from("/");
        guest_path.push_str(&stack.join("/"));
        Ok(HostNode {
            host_path,
            guest_path,
            kind,
            len,
        })
    }

    /// Read the full contents of a resolved regular file (bounded).
    pub fn read_file(&self, node: &HostNode) -> Result<Vec<u8>, i64> {
        match node.kind {
            Some(HostNodeKind::File) => {}
            Some(HostNodeKind::Dir) => return Err(EISDIR),
            Some(HostNodeKind::Symlink) => return Err(ELOOP),
            None => return Err(ENOENT),
        }
        let file = fs::File::open(&node.host_path).map_err(|e| map_io_error(&e))?;
        let mut data = Vec::new();
        let read = file
            .take(MAX_HOST_FILE_BYTES + 1)
            .read_to_end(&mut data)
            .map_err(|e| map_io_error(&e))?;
        if read as u64 > MAX_HOST_FILE_BYTES {
            return Err(EFBIG);
        }
        Ok(data)
    }

    /// List a resolved directory's entries sorted by name (bounded).
    pub fn list_dir(&self, node: &HostNode) -> Result<Vec<HostDirEntry>, i64> {
        if node.kind != Some(HostNodeKind::Dir) {
            return Err(ENOTDIR);
        }
        let mut out = Vec::new();
        for entry in fs::read_dir(&node.host_path).map_err(|e| map_io_error(&e))? {
            let entry = entry.map_err(|e| map_io_error(&e))?;
            let Ok(name) = entry.file_name().into_string() else {
                continue;
            };
            let ft = entry.file_type().map_err(|e| map_io_error(&e))?;
            let kind = if ft.is_symlink() {
                HostNodeKind::Symlink
            } else if ft.is_dir() {
                HostNodeKind::Dir
            } else {
                HostNodeKind::File
            };
            out.push(HostDirEntry { name, kind });
            if out.len() >= MAX_DIR_ENTRIES {
                break;
            }
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(out)
    }

    /// Read the raw target of a resolved symbolic link.
    pub fn read_link(&self, node: &HostNode) -> Result<String, i64> {
        if node.kind != Some(HostNodeKind::Symlink) {
            return Err(crate::linux_user::EINVAL);
        }
        let target = fs::read_link(&node.host_path).map_err(|e| map_io_error(&e))?;
        target.to_str().map(str::to_string).ok_or(EIO)
    }

    /// Create (`O_CREAT`) and/or truncate (`O_TRUNC`) a resolved node for writing.
    pub fn prepare_write(
        &self,
        node: &HostNode,
        create: bool,
        exclusive: bool,
        truncate: bool,
    ) -> Result<(), i64> {
        if !self.writable {
            return Err(crate::linux_user_fs::EROFS);
        }
        match node.kind {
            Some(HostNodeKind::Dir) => return Err(EISDIR),
            Some(_) if exclusive => return Err(EEXIST),
            None if !create => return Err(ENOENT),
            _ => {}
        }
        let mut opts = fs::OpenOptions::new();
        let _o = opts.write(true).create(create).truncate(truncate);
        let _file = opts.open(&node.host_path).map_err(|e| map_io_error(&e))?;
        Ok(())
    }

    /// Write `data` at byte offset `pos` of a resolved writable host file.
    pub fn write_at(&self, host_path: &Path, pos: u64, data: &[u8]) -> Result<usize, i64> {
        if !self.writable {
            return Err(crate::linux_user_fs::EROFS);
        }
        let mut file = fs::OpenOptions::new()
            .write(true)
            .open(host_path)
            .map_err(|e| map_io_error(&e))?;
        let _at = file
            .seek(SeekFrom::Start(pos))
            .map_err(|e| map_io_error(&e))?;
        file.write_all(data).map_err(|e| map_io_error(&e))?;
        Ok(data.len())
    }

    /// Create a confined directory inside a writable host sysroot.
    pub fn mkdir(&self, guest: &str) -> Result<(), i64> {
        if !self.writable {
            return Err(crate::linux_user_fs::EROFS);
        }
        let node = self.resolve(guest, false)?;
        if node.kind.is_some() {
            return Err(EEXIST);
        }
        fs::create_dir(&node.host_path).map_err(|e| map_io_error(&e))
    }

    /// Remove an empty confined directory inside a writable host sysroot.
    pub fn rmdir(&self, guest: &str) -> Result<(), i64> {
        if !self.writable {
            return Err(crate::linux_user_fs::EROFS);
        }
        let node = self.resolve(guest, false)?;
        match node.kind {
            None => Err(ENOENT),
            Some(HostNodeKind::Dir) => {
                if node.host_path == self.root {
                    return Err(crate::linux_user::EINVAL);
                }
                fs::remove_dir(&node.host_path).map_err(|e| map_io_error(&e))
            }
            Some(_) => Err(ENOTDIR),
        }
    }

    /// Remove a confined non-directory entry (file or symlink) inside a writable host sysroot.
    pub fn unlink(&self, guest: &str) -> Result<(), i64> {
        if !self.writable {
            return Err(crate::linux_user_fs::EROFS);
        }
        let node = self.resolve(guest, false)?;
        match node.kind {
            None => Err(ENOENT),
            Some(HostNodeKind::Dir) => Err(EISDIR),
            Some(HostNodeKind::File | HostNodeKind::Symlink) => {
                fs::remove_file(&node.host_path).map_err(|e| map_io_error(&e))
            }
        }
    }

    /// Rename `old_guest` to `new_guest`, both strictly confined inside the writable sysroot.
    pub fn rename(&self, old_guest: &str, new_guest: &str, noreplace: bool) -> Result<(), i64> {
        if !self.writable {
            return Err(crate::linux_user_fs::EROFS);
        }
        let src = self.resolve(old_guest, false)?;
        if src.kind.is_none() {
            return Err(ENOENT);
        }
        if src.host_path == self.root {
            return Err(crate::linux_user::EINVAL);
        }
        let dst = self.resolve(new_guest, false)?;
        if noreplace && dst.kind.is_some() {
            return Err(EEXIST);
        }
        if dst.host_path == self.root {
            return Err(crate::linux_user::EINVAL);
        }
        fs::rename(&src.host_path, &dst.host_path).map_err(|e| map_io_error(&e))
    }

    /// Truncate a confined regular file inside a writable host sysroot.
    pub fn truncate(&self, guest: &str, len: u64) -> Result<(), i64> {
        if !self.writable {
            return Err(crate::linux_user_fs::EROFS);
        }
        if len > MAX_HOST_FILE_BYTES {
            return Err(EFBIG);
        }
        let node = self.resolve(guest, true)?;
        match node.kind {
            None => Err(ENOENT),
            Some(HostNodeKind::Dir) => Err(EISDIR),
            Some(HostNodeKind::Symlink) => Err(ELOOP),
            Some(HostNodeKind::File) => {
                let file = fs::OpenOptions::new()
                    .write(true)
                    .open(&node.host_path)
                    .map_err(|e| map_io_error(&e))?;
                file.set_len(len).map_err(|e| map_io_error(&e))
            }
        }
    }

    /// Truncate an already-resolved writable host file by host path.
    pub fn truncate_path(&self, host_path: &Path, len: u64) -> Result<(), i64> {
        if !self.writable {
            return Err(crate::linux_user_fs::EROFS);
        }
        if len > MAX_HOST_FILE_BYTES {
            return Err(EFBIG);
        }
        let file = fs::OpenOptions::new()
            .write(true)
            .open(host_path)
            .map_err(|e| map_io_error(&e))?;
        file.set_len(len).map_err(|e| map_io_error(&e))
    }

    /// Create a confined symbolic link inside a writable host sysroot (Unix only).
    pub fn symlink(&self, target: &str, link_guest: &str) -> Result<(), i64> {
        if !self.writable {
            return Err(crate::linux_user_fs::EROFS);
        }
        if target.contains('\0') {
            return Err(crate::linux_user::EINVAL);
        }
        let node = self.resolve(link_guest, false)?;
        if node.kind.is_some() {
            return Err(EEXIST);
        }
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(target, &node.host_path).map_err(|e| map_io_error(&e))
        }
        #[cfg(not(unix))]
        {
            let _unused = target;
            Err(crate::linux_user_fs::EROFS)
        }
    }
}

/// Split a guest path into components, dropping empty and `.` components.
fn split_components(path: &str) -> Result<Vec<String>, i64> {
    let mut out = Vec::new();
    for comp in path.split('/') {
        if comp.is_empty() || comp == "." {
            continue;
        }
        if comp.len() > MAX_NAME_LEN {
            return Err(ENAMETOOLONG);
        }
        // Host path separators or drive/stream syntax inside one guest component could
        // re-split on non-POSIX hosts; refuse them outright.
        if comp.contains('\\') || comp.contains('\0') || (cfg!(windows) && comp.contains(':')) {
            return Err(ENOENT);
        }
        out.push(comp.to_string());
    }
    Ok(out)
}

fn map_io_error(err: &std::io::Error) -> i64 {
    match err.kind() {
        ErrorKind::NotFound => ENOENT,
        ErrorKind::PermissionDenied => EACCES,
        ErrorKind::AlreadyExists => EEXIST,
        ErrorKind::NotADirectory => ENOTDIR,
        ErrorKind::IsADirectory => EISDIR,
        _ => EIO,
    }
}
