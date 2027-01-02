// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room VirtIO 1.x 9P2000.L filesystem device (`virtio-9p`, device ID `9`).
//!
//! Implements 9P2000.L (`Tversion`, `Tattach`, `Twalk`, `Tlopen`, `Tread`, `Twrite`, `Tgetattr`,
//! `Treaddir`, `Tlcreate`/`Tcreate`, `Tmkdir`, `Tunlinkat`, `Tclunk`, `Tstatfs`) backed by a
//! `wasm32`-clean in-memory VFS ([`Mem9pFs`]) or a strictly symlink-jailed host directory
//! ([`HostDir9pFs`], `O_NOFOLLOW`, rejecting `..`/symlink escapes and honoring read-only mode).

#![forbid(unsafe_code)]

use core::any::Any;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::bus::BusError;
use crate::mmu::PhysMem;
use crate::periph::virtio::{VIRTIO_F_VERSION_1, VirtioDevice, VirtqChain};

/// VirtIO device ID for 9P filesystem transport (`virtio-9p`).
pub const VIRTIO_DEV_9P: u32 = 9;
/// VirtIO specification alias for `VIRTIO_DEV_9P` (`9`).
// PUBLIC-SDK: VirtIO 1.x specification device ID alias for 9P.
pub const VIRTIO_ID_9P: u32 = VIRTIO_DEV_9P;
/// Feature bit 0: device exposes a mount tag in config space (`VIRTIO_9P_F_MOUNT_TAG`).
pub const VIRTIO_9P_F_MOUNT_TAG: u64 = 1 << 0;
/// Supported 9P2000.L protocol version string.
pub const P9_VERSION_2000L: &str = "9P2000.L";
/// Default negotiated maximum 9P message size (`64 KiB`).
pub const P9_DEFAULT_MSIZE: u32 = 65_536;
/// Upper bound on negotiated 9P message size (`1 MiB`).
pub const P9_MAX_MSIZE: u32 = 1024 * 1024;
/// 9P2000.L error response (`Rlerror`).
pub const P9_RLERROR: u8 = 7;
/// 9P2000.L `Tstatfs` request (`Rstatfs = 9`).
pub const P9_TSTATFS: u8 = 8;
/// 9P2000.L `Tlopen` request (`Rlopen = 13`).
pub const P9_TLOPEN: u8 = 12;
/// 9P2000.L `Tlcreate` request (`Rlcreate = 15`).
pub const P9_TLCREATE: u8 = 14;
/// 9P2000.L `Tgetattr` request (`Rgetattr = 25`).
pub const P9_TGETATTR: u8 = 24;
/// 9P2000.L `Treaddir` request (`Rreaddir = 41`).
pub const P9_TREADDIR: u8 = 40;
/// 9P2000.L `Tmkdir` request (`Rmkdir = 73`).
pub const P9_TMKDIR: u8 = 72;
/// 9P2000.L `Tunlinkat` request (`Runlinkat = 77`).
pub const P9_TUNLINKAT: u8 = 76;
/// 9P `Tversion` request (`Rversion = 101`).
pub const P9_TVERSION: u8 = 100;
/// 9P `Tattach` request (`Rattach = 105`).
pub const P9_TATTACH: u8 = 104;
/// 9P `Twalk` request (`Rwalk = 111`).
pub const P9_TWALK: u8 = 110;
/// 9P `Tcreate` request (`Rcreate = 115`).
pub const P9_TCREATE: u8 = 114;
/// 9P `Tread` request (`Rread = 117`).
pub const P9_TREAD: u8 = 116;
/// 9P `Twrite` request (`Rwrite = 119`).
pub const P9_TWRITE: u8 = 118;
/// 9P `Tclunk` request (`Rclunk = 121`).
pub const P9_TCLUNK: u8 = 120;
/// Compute the 9P2000.L response opcode (`R* = T* + 1`) for a request opcode.
#[must_use]
pub const fn p9_resp_type(req_type: u8) -> u8 {
    req_type.wrapping_add(1)
}

/// Qid type flag for directories (`QTDIR`).
pub const P9_QTDIR: u8 = 0x80;
/// Qid type flag for regular files (`QTFILE`).
pub const P9_QTFILE: u8 = 0x00;

/// Linux errno `ENOENT`.
pub const P9_ENOENT: u32 = 2;
/// Linux errno `EIO`.
pub const P9_EIO: u32 = 5;
/// Linux errno `EBADF`.
pub const P9_EBADF: u32 = 9;
/// Linux errno `EACCES`.
pub const P9_EACCES: u32 = 13;
/// Linux errno `EEXIST`.
pub const P9_EEXIST: u32 = 17;
/// Linux errno `ENOTDIR`.
pub const P9_ENOTDIR: u32 = 20;
/// Linux errno `EISDIR`.
pub const P9_EISDIR: u32 = 21;
/// Linux errno `EINVAL`.
pub const P9_EINVAL: u32 = 22;
/// Linux errno `ENOSPC`.
pub const P9_ENOSPC: u32 = 28;
/// Linux errno `EROFS`.
pub const P9_EROFS: u32 = 30;
/// Linux errno `ENOTEMPTY`.
pub const P9_ENOTEMPTY: u32 = 39;
/// Linux errno `ELOOP`.
pub const P9_ELOOP: u32 = 40;
/// Linux errno `EOPNOTSUPP`.
pub const P9_EOPNOTSUPP: u32 = 95;

/// `Tlopen` / `Tlcreate` access mode: read-only (`O_RDONLY`).
// PUBLIC-SDK: 9P2000.L POSIX open read-only mode constant.
pub const P9_O_RDONLY: u32 = 0;
/// `Tlopen` / `Tlcreate` access mode: write-only (`O_WRONLY`).
pub const P9_O_WRONLY: u32 = 1;
/// `Tlopen` / `Tlcreate` access mode: read-write (`O_RDWR`).
pub const P9_O_RDWR: u32 = 2;
/// `Tlopen` flag: create if missing (`O_CREAT`).
pub const P9_O_CREAT: u32 = 0o100;
/// `Tlopen` flag: truncate on open (`O_TRUNC`).
pub const P9_O_TRUNC: u32 = 0o1000;
/// `Tunlinkat` flag: remove directory (`AT_REMOVEDIR`).
pub const P9_AT_REMOVEDIR: u32 = 0x200;

const S_IFDIR: u32 = 0o040_000;
const S_IFREG: u32 = 0o100_000;
const DT_DIR: u8 = 4;
const DT_REG: u8 = 8;
const MAX_FIDS: usize = 4096;
const MAX_MEM_FS_BYTES: usize = 16 * 1024 * 1024;
const MAX_MEM_FS_NODES: usize = 4096;
const MAX_TAG_LEN: usize = 256;

/// 13-byte 9P unique file identifier (`qid`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct P9Qid {
    /// File type (`P9_QTDIR` or `P9_QTFILE`).
    pub qtype: u8,
    /// Monotonic file version.
    pub version: u32,
    /// Unique inode / path identifier.
    pub path: u64,
}

impl P9Qid {
    fn write_to(self, out: &mut Vec<u8>) {
        out.push(self.qtype);
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&self.path.to_le_bytes());
    }
}

/// File metadata returned by `Tgetattr`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct P9Attr {
    /// Associated 9P Qid.
    pub qid: P9Qid,
    /// POSIX mode bits (`S_IFDIR` / `S_IFREG` | permissions).
    pub mode: u32,
    /// Link count.
    pub nlink: u64,
    /// Byte length.
    pub size: u64,
}

/// Single directory entry returned by `Treaddir`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct P9DirEntry {
    /// Entry Qid.
    pub qid: P9Qid,
    /// POSIX `d_type` (`4` = dir, `8` = regular file).
    pub dtype: u8,
    /// Entry filename.
    pub name: String,
}

/// Filesystem statistics returned by `Tstatfs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct P9StatFs {
    /// Filesystem magic (`0x0102_1997` for V9FS).
    pub fs_type: u32,
    /// Optimal transfer block size.
    pub bsize: u32,
    /// Total data blocks.
    pub blocks: u64,
    /// Free blocks.
    pub bfree: u64,
    /// Available blocks for unprivileged users.
    pub bavail: u64,
    /// Total file nodes.
    pub files: u64,
    /// Free file nodes.
    pub ffree: u64,
    /// Maximum filename length.
    pub namelen: u32,
}

/// Pluggable 9P2000.L storage backend.
pub trait NinePBackend: core::fmt::Debug + Send + Sync + Any {
    /// Return `true` if mutations are disallowed (`EROFS`).
    fn is_read_only(&self) -> bool;
    /// Resolve `rel` and return its [`P9Qid`].
    fn qid(&self, rel: &[String]) -> Result<P9Qid, u32>;
    /// Return [`P9Attr`] for `rel`.
    fn getattr(&self, rel: &[String]) -> Result<P9Attr, u32>;
    /// List directory entries inside `rel`.
    fn readdir(&self, rel: &[String]) -> Result<Vec<P9DirEntry>, u32>;
    /// Open `rel` with Linux `flags` (`P9_O_*`), returning its [`P9Qid`].
    fn open(&mut self, rel: &[String], flags: u32) -> Result<P9Qid, u32>;
    /// Read up to `count` bytes from `rel` starting at `offset`.
    fn read(&self, rel: &[String], offset: u64, count: u32) -> Result<Vec<u8>, u32>;
    /// Write `data` into `rel` at `offset`, returning bytes written.
    fn write(&mut self, rel: &[String], offset: u64, data: &[u8]) -> Result<u32, u32>;
    /// Create a regular file `name` inside `parent` with `flags` and `mode`.
    fn create(
        &mut self,
        parent: &[String],
        name: &str,
        flags: u32,
        mode: u32,
    ) -> Result<P9Qid, u32>;
    /// Create a subdirectory `name` inside `parent` with `mode`.
    fn mkdir(&mut self, parent: &[String], name: &str, mode: u32) -> Result<P9Qid, u32>;
    /// Remove file or empty directory `name` inside `parent`.
    fn unlinkat(&mut self, parent: &[String], name: &str, flags: u32) -> Result<(), u32>;
    /// Return filesystem statistics.
    fn statfs(&self) -> Result<P9StatFs, u32>;
    /// Optional serialized backend state for deterministic snapshots.
    fn snapshot_backend(&self) -> Result<Option<Vec<u8>>, BusError>;
    /// Restore backend state previously returned by [`Self::snapshot_backend`].
    fn restore_backend(&mut self, data: &[u8]) -> Result<(), BusError>;
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum MemNode {
    Dir { ino: u64, mode: u32 },
    File { ino: u64, mode: u32, data: Vec<u8> },
}

impl MemNode {
    const fn dir(ino: u64, perm: u32) -> Self {
        Self::Dir {
            ino,
            mode: S_IFDIR | perm,
        }
    }
    const fn file(ino: u64, perm: u32, data: Vec<u8>) -> Self {
        Self::File {
            ino,
            mode: S_IFREG | perm,
            data,
        }
    }
    const fn qid(&self) -> P9Qid {
        let (qtype, path) = match *self {
            Self::Dir { ino, .. } => (P9_QTDIR, ino),
            Self::File { ino, .. } => (P9_QTFILE, ino),
        };
        P9Qid {
            qtype,
            version: 0,
            path,
        }
    }
}

/// Deterministic `wasm32`-clean in-memory 9P2000.L filesystem backed by a `BTreeMap`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mem9pFs {
    read_only: bool,
    next_ino: u64,
    total_bytes: usize,
    nodes: BTreeMap<Vec<String>, MemNode>,
}

impl Default for Mem9pFs {
    fn default() -> Self {
        Self::new(false)
    }
}

impl Mem9pFs {
    /// Construct an empty in-memory VFS with root directory `/`.
    #[must_use]
    pub fn new(read_only: bool) -> Self {
        let mut nodes = BTreeMap::new();
        nodes.insert(Vec::new(), MemNode::dir(1, 0o755));
        Self {
            read_only,
            next_ino: 2,
            total_bytes: 0,
            nodes,
        }
    }
    /// Toggle read-only mode.
    pub const fn set_read_only(&mut self, read_only: bool) {
        self.read_only = read_only;
    }
    /// Populate a directory path (creating intermediate directories as needed).
    pub fn add_dir(&mut self, path: &str) -> Result<(), u32> {
        let mut cur = Vec::new();
        for seg in path.split('/').filter(|s| !s.is_empty()) {
            validate_component(seg)?;
            cur.push(seg.to_string());
            if !self.nodes.contains_key(&cur) {
                let n = MemNode::dir(self.alloc_ino(), 0o755);
                self.nodes.insert(cur.clone(), n);
            }
        }
        Ok(())
    }
    /// Populate a regular file at `path` with `content` (creating parent directories as needed).
    pub fn add_file(&mut self, path: &str, content: impl Into<Vec<u8>>) -> Result<(), u32> {
        let segs: Vec<String> = path
            .split('/')
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect();
        if segs.is_empty() {
            return Err(P9_EINVAL);
        }
        segs.iter().try_for_each(|s| validate_component(s))?;
        if segs.len() > 1 {
            self.add_dir(&segs[..segs.len() - 1].join("/"))?;
        }
        let data = content.into();
        let prev = match self.nodes.get(&segs) {
            Some(MemNode::File { data, .. }) => data.len(),
            _ => 0,
        };
        let next = self
            .total_bytes
            .saturating_sub(prev)
            .saturating_add(data.len());
        if next > MAX_MEM_FS_BYTES || self.nodes.len() >= MAX_MEM_FS_NODES {
            return Err(P9_ENOSPC);
        }
        self.total_bytes = next;
        let n = MemNode::file(self.alloc_ino(), 0o644, data);
        self.nodes.insert(segs, n);
        Ok(())
    }
    fn alloc_ino(&mut self) -> u64 {
        let id = self.next_ino;
        self.next_ino = self.next_ino.saturating_add(1);
        id
    }
    fn insert_child(
        &mut self,
        parent: &[String],
        name: &str,
        dir: bool,
        mode: u32,
    ) -> Result<P9Qid, u32> {
        if self.read_only {
            return Err(P9_EROFS);
        }
        validate_component(name)?;
        if !matches!(self.nodes.get(parent), Some(MemNode::Dir { .. })) {
            return Err(P9_ENOTDIR);
        }
        let mut key = parent.to_vec();
        key.push(name.to_string());
        if self.nodes.contains_key(&key) {
            return Err(P9_EEXIST);
        }
        if self.nodes.len() >= MAX_MEM_FS_NODES {
            return Err(P9_ENOSPC);
        }
        let (ino, perm) = (self.alloc_ino(), mode & 0o777);
        let node = if dir {
            MemNode::dir(ino, perm)
        } else {
            MemNode::file(ino, perm, Vec::new())
        };
        let qid = node.qid();
        self.nodes.insert(key, node);
        Ok(qid)
    }
    fn is_dir_empty(&self, key: &[String]) -> bool {
        !self
            .nodes
            .keys()
            .any(|p| p.len() > key.len() && p.starts_with(key))
    }
}

impl NinePBackend for Mem9pFs {
    fn is_read_only(&self) -> bool {
        self.read_only
    }
    fn qid(&self, rel: &[String]) -> Result<P9Qid, u32> {
        self.nodes.get(rel).map(MemNode::qid).ok_or(P9_ENOENT)
    }
    fn getattr(&self, rel: &[String]) -> Result<P9Attr, u32> {
        let (q, m, s, nl) = match self.nodes.get(rel).ok_or(P9_ENOENT)? {
            n @ MemNode::Dir { mode, .. } => (n.qid(), *mode, 0u64, 2u64),
            n @ MemNode::File { mode, data, .. } => (n.qid(), *mode, data.len() as u64, 1u64),
        };
        Ok(P9Attr {
            qid: q,
            mode: m,
            nlink: nl,
            size: s,
        })
    }
    fn readdir(&self, rel: &[String]) -> Result<Vec<P9DirEntry>, u32> {
        match self.nodes.get(rel) {
            Some(MemNode::Dir { .. }) => {}
            Some(MemNode::File { .. }) => return Err(P9_ENOTDIR),
            None => return Err(P9_ENOENT),
        }
        Ok(self
            .nodes
            .iter()
            .filter(|(p, _)| p.len() == rel.len() + 1 && p[..rel.len()] == *rel)
            .map(|(p, n)| {
                let dtype = if matches!(n, MemNode::Dir { .. }) {
                    DT_DIR
                } else {
                    DT_REG
                };
                P9DirEntry {
                    qid: n.qid(),
                    dtype,
                    name: p[rel.len()].clone(),
                }
            })
            .collect())
    }
    fn open(&mut self, rel: &[String], flags: u32) -> Result<P9Qid, u32> {
        let wants_w = open_wants_write(flags);
        if wants_w && self.read_only {
            return Err(P9_EROFS);
        }
        let node = self.nodes.get_mut(rel).ok_or(P9_ENOENT)?;
        if wants_w && matches!(node, MemNode::Dir { .. }) {
            return Err(P9_EISDIR);
        }
        if (flags & P9_O_TRUNC) != 0
            && let MemNode::File { data, .. } = node
        {
            self.total_bytes = self.total_bytes.saturating_sub(data.len());
            data.clear();
        }
        Ok(node.qid())
    }
    fn read(&self, rel: &[String], offset: u64, count: u32) -> Result<Vec<u8>, u32> {
        match self.nodes.get(rel) {
            Some(MemNode::File { data, .. }) => {
                let off = usize::try_from(offset).unwrap_or(usize::MAX);
                if off >= data.len() {
                    return Ok(Vec::new());
                }
                Ok(data[off..off.saturating_add(count as usize).min(data.len())].to_vec())
            }
            Some(MemNode::Dir { .. }) => Err(P9_EISDIR),
            None => Err(P9_ENOENT),
        }
    }
    fn write(&mut self, rel: &[String], offset: u64, payload: &[u8]) -> Result<u32, u32> {
        if self.read_only {
            return Err(P9_EROFS);
        }
        let off = usize::try_from(offset).map_err(|_| P9_EINVAL)?;
        let end = off.checked_add(payload.len()).ok_or(P9_ENOSPC)?;
        let MemNode::File { data, .. } = self.nodes.get_mut(rel).ok_or(P9_ENOENT)? else {
            return Err(P9_EISDIR);
        };
        let extra = end.saturating_sub(data.len());
        if self.total_bytes.saturating_add(extra) > MAX_MEM_FS_BYTES {
            return Err(P9_ENOSPC);
        }
        if end > data.len() {
            data.resize(end, 0);
            self.total_bytes = self.total_bytes.saturating_add(extra);
        }
        data[off..end].copy_from_slice(payload);
        Ok(payload.len() as u32)
    }
    fn create(&mut self, parent: &[String], name: &str, _f: u32, mode: u32) -> Result<P9Qid, u32> {
        self.insert_child(parent, name, false, mode)
    }
    fn mkdir(&mut self, parent: &[String], name: &str, mode: u32) -> Result<P9Qid, u32> {
        self.insert_child(parent, name, true, mode)
    }
    fn unlinkat(&mut self, parent: &[String], name: &str, flags: u32) -> Result<(), u32> {
        if self.read_only {
            return Err(P9_EROFS);
        }
        validate_component(name)?;
        let mut key = parent.to_vec();
        key.push(name.to_string());
        let is_dir = matches!(self.nodes.get(&key).ok_or(P9_ENOENT)?, MemNode::Dir { .. });
        if is_dir != ((flags & P9_AT_REMOVEDIR) != 0) {
            return Err(if is_dir { P9_EISDIR } else { P9_ENOTDIR });
        }
        if is_dir && !self.is_dir_empty(&key) {
            return Err(P9_ENOTEMPTY);
        }
        if let Some(MemNode::File { data, .. }) = self.nodes.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(data.len());
        }
        Ok(())
    }
    fn statfs(&self) -> Result<P9StatFs, u32> {
        let total = (MAX_MEM_FS_BYTES / 4096) as u64;
        let free = total.saturating_sub(self.total_bytes.div_ceil(4096) as u64);
        let ffree = MAX_MEM_FS_NODES.saturating_sub(self.nodes.len()) as u64;
        Ok(make_statfs(total, free, MAX_MEM_FS_NODES as u64, ffree))
    }
    fn snapshot_backend(&self) -> Result<Option<Vec<u8>>, BusError> {
        postcard::to_allocvec(self)
            .map(Some)
            .map_err(|e| snap_err(e.to_string()))
    }
    fn restore_backend(&mut self, data: &[u8]) -> Result<(), BusError> {
        let (mut d, rem): (Self, &[u8]) = postcard::take_from_bytes(data).map_err(snap_pe)?;
        let ok_root = matches!(d.nodes.get(&Vec::new()), Some(MemNode::Dir { .. }));
        let ok_p = d
            .nodes
            .keys()
            .all(|p| p.iter().all(|s| validate_component(s).is_ok()));
        let sum = d.nodes.values().try_fold(0usize, |a, n| match n {
            MemNode::File { data, .. } => a.checked_add(data.len()),
            MemNode::Dir { .. } => Some(a),
        });
        if !rem.is_empty() || !ok_root || !ok_p || d.nodes.len() > MAX_MEM_FS_NODES {
            return Err(snap_err("invalid Mem9pFs snapshot"));
        }
        let Some(total) = sum.filter(|&b| b <= MAX_MEM_FS_BYTES) else {
            return Err(snap_err("Mem9pFs snapshot exceeds byte limit"));
        };
        d.total_bytes = total;
        *self = d;
        Ok(())
    }
}

#[cfg(all(not(target_arch = "wasm32"), unix))]
const fn o_nofollow_flag() -> i32 {
    if cfg!(all(
        target_os = "linux",
        any(target_arch = "aarch64", target_arch = "arm")
    )) {
        0x10000
    } else if cfg!(target_os = "linux") {
        0x20000
    } else if cfg!(any(target_os = "macos", target_os = "freebsd")) {
        0x0100
    } else {
        0
    }
}

/// Strictly symlink-jailed host-directory backend for [`Virtio9p`] (`not(target_arch = "wasm32")`).
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug)]
pub struct HostDir9pFs {
    root: std::path::PathBuf,
    read_only: bool,
}

#[cfg(not(target_arch = "wasm32"))]
impl HostDir9pFs {
    /// Open and canonicalize `root` as a jailed 9P2000.L directory tree.
    pub fn new(root: impl AsRef<std::path::Path>, read_only: bool) -> std::io::Result<Self> {
        let root = std::fs::canonicalize(root)?;
        if !root.is_dir() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotADirectory,
                "not a dir",
            ));
        }
        Ok(Self { root, read_only })
    }
    /// Return the canonicalized host root directory path.
    #[must_use]
    pub fn root(&self) -> &std::path::Path {
        &self.root
    }
    fn resolve_jailed(
        &self,
        rel: &[String],
    ) -> Result<(std::path::PathBuf, std::fs::Metadata), u32> {
        let mut cur = self.root.clone();
        for seg in rel {
            validate_component(seg)?;
            cur.push(seg);
            if std::fs::symlink_metadata(&cur)
                .map_err(io_err_to_p9)?
                .file_type()
                .is_symlink()
            {
                return Err(P9_ELOOP);
            }
        }
        let canon = std::fs::canonicalize(&cur).map_err(io_err_to_p9)?;
        if !canon.starts_with(&self.root) {
            return Err(P9_EACCES);
        }
        Ok((
            canon.clone(),
            std::fs::symlink_metadata(&canon).map_err(io_err_to_p9)?,
        ))
    }
    fn resolve_new_child(&self, parent: &[String], name: &str) -> Result<std::path::PathBuf, u32> {
        if self.read_only {
            return Err(P9_EROFS);
        }
        validate_component(name)?;
        let (dir, meta) = self.resolve_jailed(parent)?;
        if !meta.is_dir() {
            return Err(P9_ENOTDIR);
        }
        let target = dir.join(name);
        if let Ok(m) = std::fs::symlink_metadata(&target) {
            return Err(if m.file_type().is_symlink() {
                P9_ELOOP
            } else {
                P9_EEXIST
            });
        }
        Ok(target)
    }
    fn open_nofollow(
        &self,
        path: &std::path::Path,
        r: bool,
        w: bool,
        cn: bool,
        tr: bool,
    ) -> Result<std::fs::File, u32> {
        let mut opts = std::fs::OpenOptions::new();
        opts.read(r).write(w).create_new(cn).truncate(tr);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.custom_flags(o_nofollow_flag());
        }
        opts.open(path).map_err(io_err_to_p9)
    }
    fn open_file_at(&self, rel: &[String], offset: u64, write: bool) -> Result<std::fs::File, u32> {
        use std::io::{Seek, SeekFrom};
        let (path, meta) = self.resolve_jailed(rel)?;
        if meta.is_dir() {
            return Err(P9_EISDIR);
        }
        let mut f = self.open_nofollow(&path, !write, write, false, false)?;
        f.seek(SeekFrom::Start(offset)).map_err(io_err_to_p9)?;
        Ok(f)
    }
    fn qid_of(path: &std::path::Path) -> Result<P9Qid, u32> {
        let meta = std::fs::symlink_metadata(path).map_err(io_err_to_p9)?;
        Ok(meta_to_qid(path, &meta))
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn meta_to_qid(path: &std::path::Path, meta: &std::fs::Metadata) -> P9Qid {
    let hash = blake3::hash(path.to_string_lossy().as_bytes());
    let mut id = [0u8; 8];
    id.copy_from_slice(&hash.as_bytes()[..8]);
    P9Qid {
        qtype: if meta.is_dir() { P9_QTDIR } else { P9_QTFILE },
        version: 0,
        path: u64::from_le_bytes(id),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn io_err_to_p9(err: std::io::Error) -> u32 {
    match (err.kind(), err.raw_os_error()) {
        (std::io::ErrorKind::NotFound, _) => P9_ENOENT,
        (std::io::ErrorKind::PermissionDenied, _) => P9_EACCES,
        (std::io::ErrorKind::AlreadyExists, _) => P9_EEXIST,
        (std::io::ErrorKind::InvalidInput, _) => P9_EINVAL,
        (_, Some(40 | 62)) => P9_ELOOP,
        (_, Some(21)) => P9_EISDIR,
        (_, Some(20)) => P9_ENOTDIR,
        (_, Some(39 | 66)) => P9_ENOTEMPTY,
        _ => P9_EIO,
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl NinePBackend for HostDir9pFs {
    fn is_read_only(&self) -> bool {
        self.read_only
    }
    fn qid(&self, rel: &[String]) -> Result<P9Qid, u32> {
        let (path, meta) = self.resolve_jailed(rel)?;
        Ok(meta_to_qid(&path, &meta))
    }
    fn getattr(&self, rel: &[String]) -> Result<P9Attr, u32> {
        let (path, meta) = self.resolve_jailed(rel)?;
        let (mode, nlink, size) = if meta.is_dir() {
            (S_IFDIR | 0o755, 2, 0)
        } else {
            (S_IFREG | 0o644, 1, meta.len())
        };
        Ok(P9Attr {
            qid: meta_to_qid(&path, &meta),
            mode,
            nlink,
            size,
        })
    }
    fn readdir(&self, rel: &[String]) -> Result<Vec<P9DirEntry>, u32> {
        let (path, meta) = self.resolve_jailed(rel)?;
        if !meta.is_dir() {
            return Err(P9_ENOTDIR);
        }
        let mut out = Vec::new();
        for ent in std::fs::read_dir(&path).map_err(io_err_to_p9)? {
            let ent = ent.map_err(io_err_to_p9)?;
            let em = std::fs::symlink_metadata(ent.path()).map_err(io_err_to_p9)?;
            if !em.file_type().is_symlink()
                && let Ok(name) = ent.file_name().into_string()
            {
                out.push(P9DirEntry {
                    qid: meta_to_qid(&ent.path(), &em),
                    dtype: if em.is_dir() { DT_DIR } else { DT_REG },
                    name,
                });
            }
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(out)
    }
    fn open(&mut self, rel: &[String], flags: u32) -> Result<P9Qid, u32> {
        let w = open_wants_write(flags);
        if w && self.read_only {
            return Err(P9_EROFS);
        }
        let (path, meta) = self.resolve_jailed(rel)?;
        let qid = meta_to_qid(&path, &meta);
        if meta.is_dir() {
            return if w { Err(P9_EISDIR) } else { Ok(qid) };
        }
        let _f = self.open_nofollow(
            &path,
            (flags & 3) != P9_O_WRONLY,
            w,
            false,
            (flags & P9_O_TRUNC) != 0,
        )?;
        Ok(qid)
    }
    fn read(&self, rel: &[String], offset: u64, count: u32) -> Result<Vec<u8>, u32> {
        use std::io::Read;
        let mut f = self.open_file_at(rel, offset, false)?;
        let mut buf = vec![0u8; (count as usize).min(P9_MAX_MSIZE as usize)];
        let n = f.read(&mut buf).map_err(io_err_to_p9)?;
        buf.truncate(n);
        Ok(buf)
    }
    fn write(&mut self, rel: &[String], offset: u64, data: &[u8]) -> Result<u32, u32> {
        use std::io::Write;
        if self.read_only {
            return Err(P9_EROFS);
        }
        let end = offset.checked_add(data.len() as u64);
        if end.is_none_or(|e| e > MAX_MEM_FS_BYTES as u64) {
            return Err(P9_ENOSPC);
        }
        let mut f = self.open_file_at(rel, offset, true)?;
        f.write_all(data).map_err(io_err_to_p9)?;
        Ok(data.len() as u32)
    }
    fn create(&mut self, parent: &[String], name: &str, _f: u32, _m: u32) -> Result<P9Qid, u32> {
        let target = self.resolve_new_child(parent, name)?;
        let _f = self.open_nofollow(&target, true, true, true, false)?;
        Self::qid_of(&target)
    }
    fn mkdir(&mut self, parent: &[String], name: &str, _mode: u32) -> Result<P9Qid, u32> {
        let target = self.resolve_new_child(parent, name)?;
        std::fs::create_dir(&target).map_err(io_err_to_p9)?;
        Self::qid_of(&target)
    }
    fn unlinkat(&mut self, parent: &[String], name: &str, flags: u32) -> Result<(), u32> {
        if self.read_only {
            return Err(P9_EROFS);
        }
        validate_component(name)?;
        let (dir, _) = self.resolve_jailed(parent)?;
        let target = dir.join(name);
        let meta = std::fs::symlink_metadata(&target).map_err(io_err_to_p9)?;
        if meta.file_type().is_symlink() {
            return Err(P9_ELOOP);
        }
        if (flags & P9_AT_REMOVEDIR) != 0 {
            std::fs::remove_dir(&target).map_err(io_err_to_p9)
        } else if meta.is_dir() {
            Err(P9_EISDIR)
        } else {
            std::fs::remove_file(&target).map_err(io_err_to_p9)
        }
    }
    fn statfs(&self) -> Result<P9StatFs, u32> {
        Ok(make_statfs(1024 * 1024, 512 * 1024, 65_536, 32_768))
    }
    fn snapshot_backend(&self) -> Result<Option<Vec<u8>>, BusError> {
        Ok(None)
    }
    fn restore_backend(&mut self, _data: &[u8]) -> Result<(), BusError> {
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
struct Virtio9pSnapshot {
    mount_tag: String,
    msize: u32,
    fids: BTreeMap<u32, Vec<String>>,
    requests_handled: u64,
    backend_state: Option<Vec<u8>>,
}

/// Clean-room VirtIO 1.x MMIO v2 9P2000.L device (`virtio-9p`, device ID `9`).
// PUBLIC-SDK: Clean-room VirtIO 1.x MMIO v2 9P2000.L filesystem device.
#[derive(Debug)]
pub struct Virtio9p {
    mount_tag: String,
    msize: u32,
    fids: BTreeMap<u32, Vec<String>>,
    requests_handled: u64,
    backend: Box<dyn NinePBackend>,
}

impl Virtio9p {
    /// Construct a [`Virtio9p`] device with `mount_tag` and `backend`.
    #[must_use]
    pub fn new(mount_tag: impl Into<String>, backend: Box<dyn NinePBackend>) -> Self {
        let mut tag = mount_tag.into();
        let end = tag.floor_char_boundary(MAX_TAG_LEN);
        tag.truncate(end);
        Self {
            mount_tag: tag,
            msize: P9_DEFAULT_MSIZE,
            fids: BTreeMap::new(),
            requests_handled: 0,
            backend,
        }
    }
    /// Construct a [`Virtio9p`] device backed by an in-memory [`Mem9pFs`].
    #[must_use]
    pub fn in_memory(mount_tag: impl Into<String>, fs: Mem9pFs) -> Self {
        Self::new(mount_tag, Box::new(fs))
    }
    /// Construct a [`Virtio9p`] device backed by a symlink-jailed [`HostDir9pFs`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn host_dir(
        mount_tag: impl Into<String>,
        root: impl AsRef<std::path::Path>,
        ro: bool,
    ) -> std::io::Result<Self> {
        Ok(Self::new(mount_tag, Box::new(HostDir9pFs::new(root, ro)?)))
    }
    /// Return the configured mount tag string.
    #[must_use]
    pub fn mount_tag(&self) -> &str {
        &self.mount_tag
    }
    /// Return the negotiated maximum 9P message size.
    #[must_use]
    pub const fn msize(&self) -> u32 {
        self.msize
    }
    /// Return total 9P requests handled.
    #[must_use]
    pub const fn requests_handled(&self) -> u64 {
        self.requests_handled
    }
    /// Process a raw 9P2000.L request message and return the encoded response message.
    pub fn handle_request(&mut self, req: &[u8]) -> Vec<u8> {
        if req.len() < 7 {
            return frame_p9(P9_RLERROR, 0, &P9_EINVAL.to_le_bytes());
        }
        let size = u32::from_le_bytes([req[0], req[1], req[2], req[3]]) as usize;
        let (msg_type, tag) = (req[4], u16::from_le_bytes([req[5], req[6]]));
        if size < 7 || size > req.len() {
            return frame_p9(P9_RLERROR, tag, &P9_EINVAL.to_le_bytes());
        }
        self.requests_handled = self.requests_handled.saturating_add(1);
        match self.dispatch(msg_type, tag, &req[7..size]) {
            Ok(resp) => resp,
            Err(errno) => frame_p9(P9_RLERROR, tag, &errno.to_le_bytes()),
        }
    }

    fn put_fid(&mut self, fid: u32, path: Vec<String>) -> Result<(), u32> {
        if self.fids.len() >= MAX_FIDS && !self.fids.contains_key(&fid) {
            return Err(P9_ENOSPC);
        }
        self.fids.insert(fid, path);
        Ok(())
    }
    fn fid_path(&self, fid: u32) -> Result<Vec<String>, u32> {
        self.fids.get(&fid).cloned().ok_or(P9_EBADF)
    }
    fn dispatch(&mut self, msg_type: u8, tag: u16, body: &[u8]) -> Result<Vec<u8>, u32> {
        let mut r = Reader { buf: body, pos: 0 };
        let mut p = Vec::new();
        match msg_type {
            P9_TVERSION => {
                let (req_msize, ver) = (r.u32()?, r.str()?);
                self.fids.clear();
                self.msize = req_msize.clamp(256, P9_MAX_MSIZE);
                put32(&mut p, self.msize);
                write_p9_str(
                    &mut p,
                    if ver == P9_VERSION_2000L {
                        &ver
                    } else {
                        "unknown"
                    },
                );
            }
            P9_TATTACH => {
                let (fid, _, _, _) = (r.u32()?, r.u32()?, r.str()?, r.str()?);
                let qid = self.backend.qid(&[])?;
                self.put_fid(fid, Vec::new())?;
                qid.write_to(&mut p);
            }
            P9_TWALK => {
                let (fid, newfid, nwname) = (r.u32()?, r.u32()?, r.u16()? as usize);
                if nwname > 16 {
                    return Err(P9_EINVAL);
                }
                let mut cur = self.fid_path(fid)?;
                let mut qids = Vec::with_capacity(nwname);
                for _ in 0..nwname {
                    let name = r.str()?;
                    if name == ".." {
                        cur.pop().ok_or(P9_EACCES)?;
                    } else if name != "." {
                        validate_component(&name)?;
                        cur.push(name);
                    }
                    qids.push(self.backend.qid(&cur)?);
                }
                self.put_fid(newfid, cur)?;
                p.extend_from_slice(&(qids.len() as u16).to_le_bytes());
                for q in qids {
                    q.write_to(&mut p);
                }
            }
            P9_TLOPEN => {
                let (fid, flags) = (r.u32()?, r.u32()?);
                let path = self.fids.get(&fid).ok_or(P9_EBADF)?.clone();
                self.backend.open(&path, flags)?.write_to(&mut p);
                put32(&mut p, 4096);
            }
            P9_TLCREATE | P9_TCREATE => {
                let (fid, name) = (r.u32()?, r.str()?);
                let (flags, mode) = if msg_type == P9_TLCREATE {
                    let (f, m, _) = (r.u32()?, r.u32()?, r.u32()?);
                    (f, m)
                } else {
                    let (perm, m) = (r.u32()?, u32::from(r.u8()?));
                    (m, perm)
                };
                let parent = self.fid_path(fid)?;
                self.backend
                    .create(&parent, &name, flags, mode)?
                    .write_to(&mut p);
                if let Some(path) = self.fids.get_mut(&fid) {
                    path.push(name);
                }
                put32(&mut p, 4096);
            }
            P9_TREAD => {
                let (fid, off) = (r.u32()?, r.u64()?);
                let cnt = r.u32()?.min(self.msize.saturating_sub(11));
                let data = self.backend.read(&self.fid_path(fid)?, off, cnt)?;
                put32(&mut p, data.len() as u32);
                p.extend_from_slice(&data);
            }
            P9_TWRITE => {
                let (fid, off, cnt) = (r.u32()?, r.u64()?, r.u32()? as usize);
                let data = r.bytes(cnt)?;
                put32(&mut p, self.backend.write(&self.fid_path(fid)?, off, data)?);
            }
            P9_TGETATTR => {
                let (fid, mask) = (r.u32()?, r.u64()?);
                let a = self.backend.getattr(&self.fid_path(fid)?)?;
                put64(&mut p, mask & 0x07ff);
                a.qid.write_to(&mut p);
                [a.mode, 0, 0].iter().for_each(|&v| put32(&mut p, v));
                [a.nlink, 0, a.size, 4096, a.size.div_ceil(512)]
                    .iter()
                    .for_each(|&v| put64(&mut p, v));
                p.extend_from_slice(&[0u8; 80]);
            }
            P9_TREADDIR => {
                let (fid, off) = (r.u32()?, usize::try_from(r.u64()?).unwrap_or(usize::MAX));
                let cnt = (r.u32()? as usize).min(self.msize.saturating_sub(11) as usize);
                let entries = self.backend.readdir(&self.fid_path(fid)?)?;
                let mut dir = Vec::new();
                for (idx, ent) in entries.iter().enumerate().skip(off) {
                    if dir.len() + 24 + ent.name.len() > cnt {
                        break;
                    }
                    ent.qid.write_to(&mut dir);
                    put64(&mut dir, (idx + 1) as u64);
                    dir.push(ent.dtype);
                    write_p9_str(&mut dir, &ent.name);
                }
                put32(&mut p, dir.len() as u32);
                p.extend_from_slice(&dir);
            }
            P9_TMKDIR => {
                let (dfid, name, mode, _) = (r.u32()?, r.str()?, r.u32()?, r.u32()?);
                self.backend
                    .mkdir(&self.fid_path(dfid)?, &name, mode)?
                    .write_to(&mut p);
            }
            P9_TUNLINKAT => {
                let (dfid, name, flags) = (r.u32()?, r.str()?, r.u32()?);
                self.backend.unlinkat(&self.fid_path(dfid)?, &name, flags)?;
            }
            P9_TCLUNK => {
                let _rem = self.fids.remove(&r.u32()?);
            }
            P9_TSTATFS => {
                let _fid = r.u32()?;
                let st = self.backend.statfs()?;
                [st.fs_type, st.bsize]
                    .iter()
                    .for_each(|&v| put32(&mut p, v));
                [st.blocks, st.bfree, st.bavail, st.files, st.ffree, 0]
                    .iter()
                    .for_each(|&v| put64(&mut p, v));
                put32(&mut p, st.namelen);
            }
            _ => return Err(P9_EOPNOTSUPP),
        }
        Ok(frame_p9(p9_resp_type(msg_type), tag, &p))
    }
}

impl VirtioDevice for Virtio9p {
    fn device_id(&self) -> u32 {
        VIRTIO_DEV_9P
    }
    fn device_features(&self) -> u64 {
        VIRTIO_F_VERSION_1 | VIRTIO_9P_F_MOUNT_TAG
    }
    fn num_queues(&self) -> usize {
        1
    }
    fn read_config(&self, offset: u64, buf: &mut [u8]) -> Result<(), BusError> {
        let tb = self.mount_tag.as_bytes();
        let mut cfg = Vec::with_capacity(2 + tb.len());
        cfg.extend_from_slice(&(tb.len() as u16).to_le_bytes());
        cfg.extend_from_slice(tb);
        let base = usize::try_from(offset).unwrap_or(usize::MAX);
        for (i, slot) in buf.iter_mut().enumerate() {
            *slot = base
                .checked_add(i)
                .and_then(|k| cfg.get(k))
                .copied()
                .unwrap_or(0);
        }
        Ok(())
    }
    fn process_chain(
        &mut self,
        queue_idx: usize,
        chain: &VirtqChain,
        mem: &mut dyn PhysMem,
    ) -> Result<u32, BusError> {
        if queue_idx != 0 {
            return Err(BusError::DeviceFault {
                component: "virtio-9p".to_string(),
                msg: format!("unexpected queue {queue_idx}"),
            });
        }
        let req = chain.read_all(mem, "virtio-9p")?;
        let resp = self.handle_request(&req);
        Ok(chain.write_bytes(mem, &resp, "virtio-9p")? as u32)
    }
    fn reset(&mut self) {
        self.msize = P9_DEFAULT_MSIZE;
        self.fids.clear();
        self.requests_handled = 0;
    }
    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        let snap = Virtio9pSnapshot {
            mount_tag: self.mount_tag.clone(),
            msize: self.msize,
            fids: self.fids.clone(),
            requests_handled: self.requests_handled,
            backend_state: self.backend.snapshot_backend()?,
        };
        postcard::to_allocvec(&snap).map_err(snap_pe)
    }
    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        let (s, rem): (Virtio9pSnapshot, &[u8]) =
            postcard::take_from_bytes(data).map_err(snap_pe)?;
        if !rem.is_empty()
            || s.mount_tag.len() > MAX_TAG_LEN
            || s.fids.len() > MAX_FIDS
            || !(256..=P9_MAX_MSIZE).contains(&s.msize)
        {
            return Err(snap_err("invalid virtio-9p snapshot"));
        }
        if let Some(bs) = &s.backend_state {
            self.backend.restore_backend(bs)?;
        }
        (self.mount_tag, self.msize, self.fids, self.requests_handled) =
            (s.mount_tag, s.msize, s.fids, s.requests_handled);
        Ok(())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

const fn make_statfs(blocks: u64, free: u64, files: u64, ffree: u64) -> P9StatFs {
    P9StatFs {
        fs_type: 0x0102_1997,
        bsize: 4096,
        blocks,
        bfree: free,
        bavail: free,
        files,
        ffree,
        namelen: 255,
    }
}
fn snap_err(msg: impl Into<String>) -> BusError {
    BusError::SnapshotCorrupt {
        component: "virtio-9p".into(),
        msg: msg.into(),
    }
}
fn snap_pe(e: postcard::Error) -> BusError {
    snap_err(e.to_string())
}
fn validate_component(seg: &str) -> Result<(), u32> {
    if seg.is_empty() || seg == "." || seg == ".." || seg.contains(['/', '\\', '\0']) {
        return Err(P9_EACCES);
    }
    Ok(())
}
const fn open_wants_write(flags: u32) -> bool {
    let acc = flags & 0x3;
    acc == P9_O_WRONLY || acc == P9_O_RDWR || (flags & (P9_O_CREAT | P9_O_TRUNC)) != 0
}
fn frame_p9(msg_type: u8, tag: u16, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(7 + payload.len());
    out.extend_from_slice(&((7 + payload.len()) as u32).to_le_bytes());
    out.push(msg_type);
    out.extend_from_slice(&tag.to_le_bytes());
    out.extend_from_slice(payload);
    out
}
fn put32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn write_p9_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u16).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}
impl<'a> Reader<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], u32> {
        let end = self.pos.checked_add(n).ok_or(P9_EINVAL)?;
        if end > self.buf.len() {
            return Err(P9_EINVAL);
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn arr<const N: usize>(&mut self) -> Result<[u8; N], u32> {
        let mut out = [0u8; N];
        out.copy_from_slice(self.bytes(N)?);
        Ok(out)
    }
    fn u8(&mut self) -> Result<u8, u32> {
        Ok(self.arr::<1>()?[0])
    }
    fn u16(&mut self) -> Result<u16, u32> {
        Ok(u16::from_le_bytes(self.arr()?))
    }
    fn u32(&mut self) -> Result<u32, u32> {
        Ok(u32::from_le_bytes(self.arr()?))
    }
    fn u64(&mut self) -> Result<u64, u32> {
        Ok(u64::from_le_bytes(self.arr()?))
    }
    fn str(&mut self) -> Result<String, u32> {
        let n = self.u16()? as usize;
        String::from_utf8(self.bytes(n)?.to_vec()).map_err(|_| P9_EINVAL)
    }
}
