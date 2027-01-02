// SPDX-License-Identifier: MIT OR Apache-2.0
//! Guest file-descriptor table and path-based syscalls (`openat`, `read`, `pread64`, `write`,
//! `close`, `fstat`, `newfstatat`, `statx`, `lseek`, `faccessat`, `readlinkat`, `getdents64`)
//! for [`LinuxUserEnv`].
//!
//! Files are consulted in priority order:
//! 1. mounted bounded in-memory [`CowVfs`] overlay (with whiteouts hiding lower layers);
//! 2. in-memory read-only files registered with [`LinuxUserEnv::register_guest_file`];
//! 3. confined host sysroot (`ConfinedRoot`, non-`wasm32`, opt-in via [`LinuxUserConfig`]).

use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, ArchId};
use gndli_sleigh::IsaInfo;

use crate::linux_abi_ext::ExtLinuxAbi;
use crate::linux_user::{EBADF, EFAULT, EINVAL, LinuxUserEnv};
#[cfg(not(target_arch = "wasm32"))]
use crate::linux_user_hostfs::{ConfinedRoot, HostNodeKind};
use crate::linux_user_stat::{
    MODE_DIR_PERMS, MODE_FILE_PERMS, S_IFDIR, S_IFLNK_PORTABLE, S_IFREG, StatInfo, guest_inode,
    write_guest_stat, write_guest_statx,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::linux_user_stat::{MODE_LINK_PERMS, S_IFLNK};
use crate::linux_user_syscalls::SysOp;
use crate::linux_user_vfs::{
    CowVfs, DevKind, MODE_CHARDEV, MODE_SYMLINK_PERMS, VfsNodeKind, normalize_vfs_path,
};
use crate::mem::SoftMmu;

const ENOENT: i64 = -2;
const ENOTDIR: i64 = -20;
const EISDIR: i64 = -21;
const EMFILE: i64 = -24;
const EFBIG: i64 = -27;
const ESPIPE: i64 = -29;
const ERANGE: i64 = -34;
const ENAMETOOLONG: i64 = -36;
const ELOOP: i64 = -40;

/// Largest guest file size a writable descriptor may grow to.
pub(crate) const MAX_GUEST_FILE_BYTES: u64 = 256 * 1024 * 1024;
/// Read-only filesystem errno (negated).
pub(crate) const EROFS: i64 = -30;
/// `AT_FDCWD` sentinel directory descriptor.
pub(crate) const AT_FDCWD: i32 = -100;
const AT_SYMLINK_NOFOLLOW: u64 = 0x100;
const AT_EMPTY_PATH: u64 = 0x1000;
const W_OK: u64 = 2;
const SEEK_SET: u64 = 0;
const SEEK_CUR: u64 = 1;
const SEEK_END: u64 = 2;
const DT_CHR: u8 = 2;
const DT_DIR: u8 = 4;
const DT_REG: u8 = 8;
const DT_LNK: u8 = 10;
const DIRENT64_HEADER: usize = 19;
const DIRENT64_OFF_OFF: usize = 8;
const DIRENT64_RECLEN_OFF: usize = 16;
const DIRENT64_TYPE_OFF: usize = 18;
const DIRENT64_ALIGN: usize = 8;
const MAX_PATH_LEN: usize = 4096;
const MAX_FS_IO_CHUNK: usize = 16 * 1024 * 1024;
/// Generic (`x86`/asm-generic) `MAP_ANONYMOUS` bit expected by the shared mmap core.
pub(crate) const MAP_ANONYMOUS_GENERIC: u64 = 0x20;
const MAP_ANONYMOUS_MIPS: u64 = 0x800;

/// Translate ABI-specific `mmap` flags into the generic encoding used by the shared core.
pub(crate) fn normalize_mmap_flags(isa: &IsaInfo, flags: u64) -> u64 {
    match ExtLinuxAbi::detect(isa) {
        Some(ExtLinuxAbi::MipsO32 | ExtLinuxAbi::MipsN64) if flags & MAP_ANONYMOUS_MIPS != 0 => {
            (flags & !MAP_ANONYMOUS_MIPS) | MAP_ANONYMOUS_GENERIC
        }
        _ => flags,
    }
}

/// One `getdents64` directory entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DirEntryInfo {
    pub name: String,
    pub d_type: u8,
    pub ino: u64,
}

/// Contents backing one open guest descriptor.
#[derive(Clone, Debug)]
pub(crate) enum NodeData {
    File(Arc<Vec<u8>>),
    Dir(Vec<DirEntryInfo>),
    CharDev(DevKind),
}

/// One open guest file descriptor.
#[derive(Clone, Debug)]
pub(crate) struct GuestFile {
    pub guest_path: String,
    pub data: NodeData,
    pub pos: u64,
    pub stat: StatInfo,
    pub readable: bool,
    pub writable: bool,
    pub append: bool,
    /// `true` when mutations write to the mounted [`CowVfs`] overlay.
    pub cow_backed: bool,
    /// Host path backing a writable sysroot descriptor (when `CowVfs` is not mounted).
    #[cfg(not(target_arch = "wasm32"))]
    pub host_path: Option<PathBuf>,
}

/// Guest filesystem state: open descriptors, CoW overlay, virtual files, and optional sysroot.
#[derive(Clone, Debug, Default)]
pub(crate) struct GuestFs {
    pub files: BTreeMap<i32, GuestFile>,
    pub cow_vfs: Option<CowVfs>,
    pub virtual_files: BTreeMap<String, Arc<Vec<u8>>>,
    #[cfg(not(target_arch = "wasm32"))]
    pub host: Option<ConfinedRoot>,
}

struct StatPathReq {
    dirfd: i32,
    path_addr: u64,
    buf: u64,
    nofollow: bool,
    is64: bool,
}

pub(crate) enum Lookup {
    CowFile {
        path: String,
        data: Arc<Vec<u8>>,
        mode: u32,
    },
    CowDir {
        path: String,
        entries: Vec<DirEntryInfo>,
        mode: u32,
    },
    CowSymlink {
        path: String,
        target: String,
    },
    CowCharDev {
        path: String,
        dev: DevKind,
    },
    Virtual {
        path: String,
        data: Arc<Vec<u8>>,
    },
    VirtualDir {
        path: String,
        entries: Vec<DirEntryInfo>,
    },
    #[cfg(not(target_arch = "wasm32"))]
    Host(crate::linux_user_hostfs::HostNode),
}

/// Lexically normalize an absolute guest path (`..` clamps at `/`).
pub(crate) fn normalize_guest_path(path: &str) -> String {
    normalize_vfs_path(path)
}

impl GuestFs {
    /// Return `true` when any file source (`CowVfs`, virtual files, or host sysroot) is active.
    pub fn has_sources(&self) -> bool {
        if self.cow_vfs.is_some() {
            return true;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if self.host.is_some() {
            return true;
        }
        !self.virtual_files.is_empty()
    }

    fn virtual_dir_entries(&self, norm: &str) -> Option<Vec<DirEntryInfo>> {
        let prefix = if norm == "/" {
            String::from("/")
        } else {
            format!("{norm}/")
        };
        let mut children: BTreeMap<String, u8> = BTreeMap::new();
        for key in self.virtual_files.keys() {
            let Some(rest) = key.strip_prefix(&prefix) else {
                continue;
            };
            let (name, d_type) = match rest.split_once('/') {
                Some((dir, _)) => (dir, DT_DIR),
                None => (rest, DT_REG),
            };
            if !name.is_empty() {
                let _prev = children.insert(name.to_string(), d_type);
            }
        }
        if children.is_empty() {
            return None;
        }
        Some(
            children
                .into_iter()
                .map(|(name, d_type)| DirEntryInfo {
                    ino: guest_inode(&format!("{prefix}{name}")),
                    name,
                    d_type,
                })
                .collect(),
        )
    }

    /// Merge direct children of `dir_norm` from `CowVfs` (upper), `virtual_files`, and lower
    /// `ConfinedRoot` (excluding any entries whited out in `CowVfs`).
    fn merged_cow_dir_entries(&self, dir_norm: &str) -> Vec<DirEntryInfo> {
        let mut merged: BTreeMap<String, u8> = BTreeMap::new();
        let prefix = if dir_norm == "/" {
            "/".to_string()
        } else {
            format!("{dir_norm}/")
        };
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref root) = self.host
            && let Ok(node) = root.resolve(dir_norm, true)
            && node.kind == Some(HostNodeKind::Dir)
            && let Ok(entries) = root.list_dir(&node)
        {
            for entry in entries {
                let child_path = format!("{prefix}{}", entry.name);
                if self
                    .cow_vfs
                    .as_ref()
                    .is_some_and(|v| v.is_whited_out(&child_path))
                {
                    continue;
                }
                let d_type = match entry.kind {
                    HostNodeKind::Dir => DT_DIR,
                    HostNodeKind::File => DT_REG,
                    HostNodeKind::Symlink => DT_LNK,
                };
                let _prev = merged.insert(entry.name, d_type);
            }
        }
        if let Some(ventries) = self.virtual_dir_entries(dir_norm) {
            for entry in ventries {
                let child_path = format!("{prefix}{}", entry.name);
                if !self
                    .cow_vfs
                    .as_ref()
                    .is_some_and(|v| v.is_whited_out(&child_path))
                {
                    let _prev = merged.insert(entry.name, entry.d_type);
                }
            }
        }
        if let Some(ref vfs) = self.cow_vfs {
            for (name, node) in vfs.direct_children(dir_norm) {
                let d_type = match node.kind {
                    VfsNodeKind::Dir => DT_DIR,
                    VfsNodeKind::File(_) => DT_REG,
                    VfsNodeKind::Symlink(_) => DT_LNK,
                    VfsNodeKind::CharDev(_) => DT_CHR,
                };
                let _prev = merged.insert(name, d_type);
            }
        }
        merged
            .into_iter()
            .map(|(name, d_type)| DirEntryInfo {
                ino: guest_inode(&format!("{prefix}{name}")),
                name,
                d_type,
            })
            .collect()
    }

    pub(crate) fn lookup(&self, abs: &str, follow_final: bool) -> Result<Lookup, i64> {
        let norm = normalize_guest_path(abs);
        if let Some(ref vfs) = self.cow_vfs {
            if let Some(resolved) = vfs.resolve(&norm, follow_final)? {
                return Ok(match resolved.node.kind {
                    VfsNodeKind::File(data) => Lookup::CowFile {
                        path: resolved.path,
                        data,
                        mode: resolved.node.mode,
                    },
                    VfsNodeKind::Dir => Lookup::CowDir {
                        entries: self.merged_cow_dir_entries(&resolved.path),
                        path: resolved.path,
                        mode: resolved.node.mode,
                    },
                    VfsNodeKind::Symlink(target) => Lookup::CowSymlink {
                        path: resolved.path,
                        target,
                    },
                    VfsNodeKind::CharDev(dev) => Lookup::CowCharDev {
                        path: resolved.path,
                        dev,
                    },
                });
            }
            if vfs.is_whited_out(&norm) {
                return Err(ENOENT);
            }
        }
        if let Some(data) = self.virtual_files.get(&norm) {
            return Ok(Lookup::Virtual {
                path: norm,
                data: Arc::clone(data),
            });
        }
        if let Some(entries) = self.virtual_dir_entries(&norm) {
            return Ok(Lookup::VirtualDir {
                path: norm,
                entries,
            });
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(root) = &self.host {
            return root.resolve(&norm, follow_final).map(Lookup::Host);
        }
        let _follow = follow_final;
        Err(ENOENT)
    }

    /// Check whether `abs` resolves to an existing directory (for `chdir`).
    pub fn lookup_is_dir(&self, abs: &str) -> Result<String, i64> {
        match self.lookup(abs, true)? {
            Lookup::CowDir { path, .. } | Lookup::VirtualDir { path, .. } => Ok(path),
            #[cfg(not(target_arch = "wasm32"))]
            Lookup::Host(node) if node.kind == Some(HostNodeKind::Dir) => Ok(node.guest_path),
            #[cfg(not(target_arch = "wasm32"))]
            Lookup::Host(node) if node.kind.is_none() => Err(ENOENT),
            _ => Err(ENOTDIR),
        }
    }

    /// Read the whole contents of the file at absolute guest path `abs` (for `execve`, `#!`,
    /// `PT_INTERP`, and `read_guest_file`).
    pub fn read_whole_file(&self, abs: &str) -> Result<Vec<u8>, i64> {
        match self.lookup(abs, true)? {
            Lookup::CowFile { data, .. } | Lookup::Virtual { data, .. } => {
                Ok(data.as_ref().clone())
            }
            Lookup::CowDir { .. } | Lookup::VirtualDir { .. } => Err(EISDIR),
            Lookup::CowSymlink { .. } => Err(ELOOP),
            Lookup::CowCharDev { .. } => Err(crate::linux_user::EINVAL),
            #[cfg(not(target_arch = "wasm32"))]
            Lookup::Host(node) => self.host.as_ref().ok_or(ENOENT)?.read_file(&node),
        }
    }
}

pub(crate) fn make_stat(path: &str, mode: u32, size: u64, uid: u32, gid: u32) -> StatInfo {
    StatInfo {
        ino: guest_inode(path),
        mode,
        nlink: if mode & S_IFDIR != 0 { 2 } else { 1 },
        uid: u64::from(uid),
        gid: u64::from(gid),
        size,
    }
}

pub(crate) fn stat_of_lookup(lookup: &Lookup, uid: u32, gid: u32) -> Option<StatInfo> {
    Some(match lookup {
        Lookup::CowFile { path, data, mode } => make_stat(
            path,
            S_IFREG | (*mode & 0o7777),
            data.len() as u64,
            uid,
            gid,
        ),
        Lookup::CowDir { path, mode, .. } => {
            make_stat(path, S_IFDIR | (*mode & 0o7777), 0, uid, gid)
        }
        Lookup::CowSymlink { path, target } => make_stat(
            path,
            S_IFLNK_PORTABLE | MODE_SYMLINK_PERMS,
            target.len() as u64,
            uid,
            gid,
        ),
        Lookup::CowCharDev { path, .. } => make_stat(path, MODE_CHARDEV, 0, uid, gid),
        Lookup::Virtual { path, data } => {
            make_stat(path, S_IFREG | MODE_FILE_PERMS, data.len() as u64, uid, gid)
        }
        Lookup::VirtualDir { path, .. } => make_stat(path, S_IFDIR | MODE_DIR_PERMS, 0, uid, gid),
        #[cfg(not(target_arch = "wasm32"))]
        Lookup::Host(node) => {
            let mode = match node.kind? {
                HostNodeKind::File => S_IFREG | MODE_FILE_PERMS,
                HostNodeKind::Dir => S_IFDIR | MODE_DIR_PERMS,
                HostNodeKind::Symlink => S_IFLNK | MODE_LINK_PERMS,
            };
            make_stat(&node.guest_path, mode, node.len, uid, gid)
        }
    })
}

/// Read a NUL-terminated guest path string (`PATH_MAX` bounded).
pub(crate) fn read_guest_path(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    addr: u64,
) -> Result<String, i64> {
    if addr == 0 {
        return Err(EFAULT);
    }
    let mut out = Vec::new();
    loop {
        let mut b = [0u8; 1];
        let at = addr.checked_add(out.len() as u64).ok_or(EFAULT)?;
        mmu.read_bytes(Address::new(space, at), &mut b)
            .map_err(|_fault| EFAULT)?;
        if b[0] == 0 {
            break;
        }
        out.push(b[0]);
        if out.len() >= MAX_PATH_LEN {
            return Err(ENAMETOOLONG);
        }
    }
    String::from_utf8(out).map_err(|_utf8| ENOENT)
}

impl LinuxUserEnv {
    pub(crate) fn guest_abs_path(&self, dirfd: i32, path: &str) -> Result<String, i64> {
        if path.starts_with('/') {
            return Ok(path.to_string());
        }
        if dirfd == AT_FDCWD {
            return if self.cwd == "/" {
                Ok(format!("/{path}"))
            } else {
                Ok(format!("{}/{path}", self.cwd))
            };
        }
        let file = self.fs.files.get(&dirfd).ok_or(EBADF)?;
        match file.data {
            NodeData::Dir(_) => Ok(format!("{}/{path}", file.guest_path)),
            NodeData::File(_) | NodeData::CharDev(_) => Err(ENOTDIR),
        }
    }

    pub(crate) fn alloc_guest_fd(&mut self, file: GuestFile, cloexec: bool, nonblock: bool) -> i64 {
        let Some(fd) = self.alloc_fd_number() else {
            return EMFILE;
        };
        let _prev = self.fs.files.insert(fd, file);
        if cloexec {
            self.set_fd_cloexec(fd, true);
        }
        if nonblock {
            self.set_fd_nonblock(fd, true);
        }
        i64::from(fd)
    }

    /// Dispatch path- and descriptor-based filesystem syscalls.
    pub(crate) fn handle_fs_syscall(
        &mut self,
        op: SysOp,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        args: &[u64; 6],
        icount: u64,
    ) -> Option<i64> {
        if let Some(ret) = self.handle_fs_mutation_syscall(op, mmu, isa, args, icount) {
            return Some(ret);
        }
        let space = isa.default_space;
        let fd0 = args[0] as i32;
        let ret = match op {
            SysOp::Open => self.sys_openat(mmu, isa, AT_FDCWD, args[0], args[1], args[2]),
            SysOp::Openat => self.sys_openat(mmu, isa, fd0, args[1], args[2], args[3]),
            SysOp::Stat | SysOp::Lstat | SysOp::Stat64 | SysOp::Lstat64 => {
                let nofollow = matches!(op, SysOp::Lstat | SysOp::Lstat64);
                let is64 = matches!(op, SysOp::Stat64 | SysOp::Lstat64);
                self.sys_stat_path(
                    mmu,
                    isa,
                    StatPathReq {
                        dirfd: AT_FDCWD,
                        path_addr: args[0],
                        buf: args[1],
                        nofollow,
                        is64,
                    },
                )
            }
            SysOp::Newfstatat | SysOp::Fstatat64 => {
                let is64 = matches!(op, SysOp::Fstatat64);
                let flags = args[3];
                if flags & AT_EMPTY_PATH != 0 && is_empty_path(mmu, space, args[1]) {
                    self.sys_fstat(mmu, isa, fd0, args[2], is64, true)
                } else {
                    let nofollow = flags & AT_SYMLINK_NOFOLLOW != 0;
                    self.sys_stat_path(
                        mmu,
                        isa,
                        StatPathReq {
                            dirfd: fd0,
                            path_addr: args[1],
                            buf: args[2],
                            nofollow,
                            is64,
                        },
                    )
                }
            }
            SysOp::Fstat => self.sys_fstat(mmu, isa, fd0, args[1], false, false),
            SysOp::Fstat64 => self.sys_fstat(mmu, isa, fd0, args[1], true, false),
            SysOp::Statx => self.sys_statx(mmu, isa, args),
            SysOp::Pread64 => {
                let offset = pread_offset(isa, args);
                self.sys_pread(mmu, space, fd0, args[1], args[2], offset)
            }
            SysOp::Lseek => {
                let offset = if isa.addr_bits <= 32 {
                    i64::from(args[1] as u32 as i32) as u64
                } else {
                    args[1]
                };
                self.sys_lseek(fd0, offset, args[2])
            }
            SysOp::Llseek => self.sys_llseek(mmu, isa, fd0, args),
            SysOp::Access => self.sys_faccessat(mmu, space, AT_FDCWD, args[0], args[1]),
            SysOp::Faccessat | SysOp::Faccessat2 => {
                self.sys_faccessat(mmu, space, fd0, args[1], args[2])
            }
            SysOp::Readlink => self.sys_readlinkat(mmu, space, AT_FDCWD, args[0], args[1], args[2]),
            SysOp::Readlinkat => self.sys_readlinkat(mmu, space, fd0, args[1], args[2], args[3]),
            SysOp::Getdents64 => self.sys_getdents64(mmu, isa, fd0, args[1], args[2]),
            SysOp::Getcwd => write_cwd(mmu, space, &self.cwd, args[0], args[1]),
            SysOp::Dup => self.sys_dup_any(fd0, None, 0, false, true),
            SysOp::Dup2 => self.sys_dup_any(fd0, Some(args[1] as i32), 0, false, true),
            SysOp::Dup3 => self.sys_dup3(fd0, args[1] as i32, args[2]),
            _ => return None,
        };
        Some(ret)
    }

    fn sys_stat_path(&self, mmu: &mut SoftMmu, isa: &IsaInfo, req: StatPathReq) -> i64 {
        match self.stat_path(
            mmu,
            isa.default_space,
            req.dirfd,
            req.path_addr,
            req.nofollow,
        ) {
            Ok(info) => write_guest_stat(mmu, isa, req.buf, &info, req.is64),
            Err(e) => e,
        }
    }

    fn stat_path(
        &self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        dirfd: i32,
        path_addr: u64,
        nofollow: bool,
    ) -> Result<StatInfo, i64> {
        let path = read_guest_path(mmu, space, path_addr)?;
        if path.is_empty() {
            return Err(ENOENT);
        }
        let abs = self.guest_abs_path(dirfd, &path)?;
        let lookup = self.fs.lookup(&abs, !nofollow)?;
        stat_of_lookup(&lookup, self.uid, self.gid).ok_or(ENOENT)
    }

    fn sys_fstat(
        &self,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        fd: i32,
        buf: u64,
        is64: bool,
        via_fstatat: bool,
    ) -> i64 {
        if let Some(file) = self.fs.files.get(&fd) {
            return write_guest_stat(mmu, isa, buf, &file.stat, is64);
        }
        if let Some(crate::linux_user_special_fds::SpecialFd::MemFd(h)) =
            self.special_fds.fds.get(&fd)
        {
            let size = self
                .special_fds
                .memfds
                .get(&h.id)
                .map_or(0, |b| b.data.len() as u64);
            let info = make_stat(
                &format!("/memfd:{}", h.id),
                S_IFREG | MODE_FILE_PERMS,
                size,
                self.uid,
                self.gid,
            );
            return write_guest_stat(mmu, isa, buf, &info, is64);
        }
        let space = isa.default_space;
        if via_fstatat {
            let args = [fd as u64, 0, buf, AT_EMPTY_PATH, 0, 0];
            return crate::linux_user_helpers::handle_newfstatat(
                mmu, space, isa.arch, isa.endian, &args, is64,
            );
        }
        crate::linux_user_helpers::write_stdio_stat(mmu, space, isa.arch, isa.endian, fd, buf, is64)
    }

    fn sys_statx(&self, mmu: &mut SoftMmu, isa: &IsaInfo, args: &[u64; 6]) -> i64 {
        let space = isa.default_space;
        let dirfd = args[0] as i32;
        let flags = args[2];
        let buf = args[4];
        let info = if flags & AT_EMPTY_PATH != 0 && is_empty_path(mmu, space, args[1]) {
            match self.fs.files.get(&dirfd) {
                Some(file) => file.stat,
                None => {
                    return crate::linux_user_helpers::handle_statx(mmu, space, isa.endian, args);
                }
            }
        } else {
            match self.stat_path(mmu, space, dirfd, args[1], flags & AT_SYMLINK_NOFOLLOW != 0) {
                Ok(info) => info,
                Err(e) => return e,
            }
        };
        write_guest_statx(mmu, isa, buf, &info)
    }

    fn sys_pread(
        &self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        fd: i32,
        buf: u64,
        count: u64,
        offset: u64,
    ) -> i64 {
        if let Some(crate::linux_user_special_fds::SpecialFd::MemFd(h)) =
            self.special_fds.fds.get(&fd)
        {
            return match self.special_fds.memfds.get(&h.id) {
                Some(b) => copy_out(mmu, space, buf, &b.data, offset, count),
                None => EBADF,
            };
        }
        let Some(file) = self.fs.files.get(&fd) else {
            return if (0..=2).contains(&fd) { ESPIPE } else { EBADF };
        };
        if !file.readable {
            return EBADF;
        }
        match &file.data {
            NodeData::Dir(_) => EISDIR,
            NodeData::CharDev(_) => ESPIPE,
            NodeData::File(data) => copy_out(mmu, space, buf, data, offset, count),
        }
    }

    /// Read from an open guest file or `/dev/*` character device.
    pub(crate) fn guest_file_read(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        fd: i32,
        buf: u64,
        count: u64,
        icount: u64,
    ) -> Option<i64> {
        let dev_kind = match self.fs.files.get(&fd)? {
            GuestFile {
                readable: false, ..
            } => return Some(EBADF),
            GuestFile {
                data: NodeData::CharDev(dev),
                ..
            } => Some(*dev),
            _ => None,
        };
        if let Some(dev) = dev_kind {
            let want = usize::try_from(count)
                .unwrap_or(MAX_FS_IO_CHUNK)
                .min(MAX_FS_IO_CHUNK);
            return Some(match dev {
                DevKind::Null => 0,
                DevKind::Zero => {
                    let zeros = vec![0u8; want];
                    if mmu.write_bytes(Address::new(space, buf), &zeros).is_err() {
                        EFAULT
                    } else {
                        want as i64
                    }
                }
                DevKind::Urandom => {
                    let mut tmp = vec![0u8; want];
                    for chunk in tmp.chunks_mut(8) {
                        self.rng_state =
                            crate::overlay_handlers::splitmix64(self.rng_state ^ icount);
                        let bytes = self.rng_state.to_le_bytes();
                        chunk.copy_from_slice(&bytes[..chunk.len()]);
                    }
                    if mmu.write_bytes(Address::new(space, buf), &tmp).is_err() {
                        EFAULT
                    } else {
                        want as i64
                    }
                }
                DevKind::Tty => self.read_stdin_into(mmu, space, buf, want),
            });
        }
        let file = self.fs.files.get_mut(&fd)?;
        let NodeData::File(data) = &file.data else {
            return Some(EISDIR);
        };
        let n = copy_out(mmu, space, buf, data, file.pos, count);
        if n > 0 {
            file.pos = file.pos.saturating_add(n as u64);
        }
        Some(n)
    }

    /// Write to an open guest file or `/dev/*` device at its current cursor.
    pub(crate) fn guest_file_write(&mut self, fd: i32, data: &[u8]) -> Option<i64> {
        let pos = {
            let file = self.fs.files.get(&fd)?;
            if !file.writable {
                return Some(EBADF);
            }
            match &file.data {
                NodeData::CharDev(DevKind::Null | DevKind::Zero | DevKind::Urandom) => {
                    return Some(data.len() as i64);
                }
                NodeData::CharDev(DevKind::Tty) => {
                    return Some(match self.write_to_stdout_checked(data) {
                        Ok(n) => n,
                        Err(_trap) => EFBIG,
                    });
                }
                NodeData::Dir(_) => return Some(EISDIR),
                NodeData::File(content) => {
                    if file.append {
                        content.len() as u64
                    } else {
                        file.pos
                    }
                }
            }
        };
        let written = self.guest_file_write_at(fd, pos, data)?;
        if written >= 0
            && let Some(file) = self.fs.files.get_mut(&fd)
        {
            file.pos = pos.saturating_add(written as u64);
        }
        Some(written)
    }

    /// Write to an open guest file at explicit byte offset `pos` (shared by `write` and `pwrite64`).
    pub(crate) fn guest_file_write_at(&mut self, fd: i32, pos: u64, data: &[u8]) -> Option<i64> {
        let (guest_path, cow_backed, current_bytes) = {
            let file = self.fs.files.get(&fd)?;
            if !file.writable {
                return Some(EBADF);
            }
            let NodeData::File(content) = &file.data else {
                return Some(EISDIR);
            };
            if pos.saturating_add(data.len() as u64) > MAX_GUEST_FILE_BYTES {
                return Some(EFBIG);
            }
            (
                file.guest_path.clone(),
                file.cow_backed,
                Arc::clone(content),
            )
        };
        let Ok(start) = usize::try_from(pos) else {
            return Some(EFBIG);
        };
        let end = start.saturating_add(data.len());
        if cow_backed && let Some(ref mut vfs) = self.fs.cow_vfs {
            let mut updated = current_bytes.as_ref().clone();
            if updated.len() < end {
                updated.resize(end, 0);
            }
            updated[start..end].copy_from_slice(data);
            if let Err(e) = vfs.put_file_bytes(&guest_path, updated.clone(), None) {
                return Some(e);
            }
            if let Some(file) = self.fs.files.get_mut(&fd) {
                file.stat.size = updated.len() as u64;
                file.data = NodeData::File(Arc::new(updated));
            }
            return Some(data.len() as i64);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(file) = self.fs.files.get(&fd)
            && let (Some(root), Some(host_path)) = (self.fs.host.as_ref(), file.host_path.as_ref())
            && let Err(e) = root.write_at(host_path, pos, data)
        {
            return Some(e);
        }
        if let Some(file) = self.fs.files.get_mut(&fd)
            && let NodeData::File(ref mut content) = file.data
        {
            let buf = Arc::make_mut(content);
            if buf.len() < end {
                buf.resize(end, 0);
            }
            buf[start..end].copy_from_slice(data);
            file.stat.size = buf.len() as u64;
        }
        Some(data.len() as i64)
    }

    fn sys_lseek(&mut self, fd: i32, offset: u64, whence: u64) -> i64 {
        if let Some(ret) = self.memfd_lseek(fd, offset as i64, whence) {
            return ret;
        }
        let Some(file) = self.fs.files.get_mut(&fd) else {
            return if (0..=2).contains(&fd)
                || self.pipe_fds.contains(&fd)
                || self.net.is_socket_fd(fd)
            {
                ESPIPE
            } else {
                EBADF
            };
        };
        let len = match &file.data {
            NodeData::File(data) => data.len() as i64,
            NodeData::Dir(entries) => entries.len() as i64,
            NodeData::CharDev(_) => return ESPIPE,
        };
        let base = match whence {
            SEEK_SET => 0,
            SEEK_CUR => file.pos as i64,
            SEEK_END => len,
            _ => return EINVAL,
        };
        match base.checked_add(offset as i64) {
            Some(new_pos) if new_pos >= 0 => {
                file.pos = new_pos as u64;
                new_pos
            }
            _ => EINVAL,
        }
    }

    fn sys_llseek(&mut self, mmu: &mut SoftMmu, isa: &IsaInfo, fd: i32, args: &[u64; 6]) -> i64 {
        let offset = ((args[1] & u64::from(u32::MAX)) << 32) | (args[2] & u64::from(u32::MAX));
        let result_ptr = args[3];
        let res = self.sys_lseek(fd, offset, args[4]);
        if res < 0 {
            return res;
        }
        let dst = Address::new(isa.default_space, result_ptr);
        if mmu
            .write_int(dst, u128::from(res as u64), 8, isa.endian)
            .is_err()
        {
            EFAULT
        } else {
            0
        }
    }

    fn sys_faccessat(
        &self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        dirfd: i32,
        path_addr: u64,
        mode: u64,
    ) -> i64 {
        let info = match self.stat_path(mmu, space, dirfd, path_addr, false) {
            Ok(info) => info,
            Err(e) => return e,
        };
        if mode & W_OK != 0 && self.fs.cow_vfs.is_none() && !self.host_fs_writable() {
            return EROFS;
        }
        let _mode = info.mode;
        0
    }

    pub(crate) fn host_fs_writable(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(root) = &self.fs.host {
            return root.writable();
        }
        false
    }

    fn sys_readlinkat(
        &self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        dirfd: i32,
        path_addr: u64,
        buf: u64,
        bufsiz: u64,
    ) -> i64 {
        let target = match self.readlink_target(mmu, space, dirfd, path_addr) {
            Ok(t) => t,
            Err(e) => return e,
        };
        let Ok(cap) = usize::try_from(bufsiz) else {
            return EINVAL;
        };
        if cap == 0 {
            return EINVAL;
        }
        let bytes = &target.as_bytes()[..target.len().min(cap)];
        if mmu.write_bytes(Address::new(space, buf), bytes).is_err() {
            EFAULT
        } else {
            bytes.len() as i64
        }
    }

    fn readlink_target(
        &self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        dirfd: i32,
        path_addr: u64,
    ) -> Result<String, i64> {
        let path = read_guest_path(mmu, space, path_addr)?;
        if path.is_empty() {
            return Err(ENOENT);
        }
        let abs = self.guest_abs_path(dirfd, &path)?;
        match self.fs.lookup(&abs, false)? {
            Lookup::CowSymlink { target, .. } => Ok(target),
            Lookup::CowFile { .. }
            | Lookup::CowDir { .. }
            | Lookup::CowCharDev { .. }
            | Lookup::Virtual { .. }
            | Lookup::VirtualDir { .. } => Err(EINVAL),
            #[cfg(not(target_arch = "wasm32"))]
            Lookup::Host(node) => {
                if node.kind.is_none() {
                    return Err(ENOENT);
                }
                self.fs.host.as_ref().ok_or(ENOENT)?.read_link(&node)
            }
        }
    }

    fn sys_getdents64(
        &mut self,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        fd: i32,
        dirp: u64,
        count: u64,
    ) -> i64 {
        let Some(file) = self.fs.files.get_mut(&fd) else {
            return EBADF;
        };
        let NodeData::Dir(entries) = &file.data else {
            return ENOTDIR;
        };
        let cap = usize::try_from(count)
            .unwrap_or(usize::MAX)
            .min(MAX_FS_IO_CHUNK);
        let mut out: Vec<u8> = Vec::new();
        let mut idx = usize::try_from(file.pos).unwrap_or(usize::MAX);
        let dot = [
            DirEntryInfo {
                name: ".".to_string(),
                d_type: DT_DIR,
                ino: file.stat.ino,
            },
            DirEntryInfo {
                name: "..".to_string(),
                d_type: DT_DIR,
                ino: guest_inode(&normalize_guest_path(&format!("{}/..", file.guest_path))),
            },
        ];
        loop {
            let entry = match idx {
                0 | 1 => &dot[idx],
                n => match entries.get(n - dot.len()) {
                    Some(e) => e,
                    None => break,
                },
            };
            let reclen = (DIRENT64_HEADER + entry.name.len() + 1).next_multiple_of(DIRENT64_ALIGN);
            if out.len() + reclen > cap {
                if out.is_empty() {
                    return EINVAL;
                }
                break;
            }
            let start = out.len();
            out.resize(start + reclen, 0);
            let rec = &mut out[start..];
            encode_dirent(rec, entry, (idx + 1) as u64, reclen, isa);
            idx += 1;
        }
        if !out.is_empty()
            && mmu
                .write_bytes(Address::new(isa.default_space, dirp), &out)
                .is_err()
        {
            return EFAULT;
        }
        file.pos = idx as u64;
        out.len() as i64
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn host_dir_entries(
    dir_guest: &str,
    entries: Vec<crate::linux_user_hostfs::HostDirEntry>,
) -> Vec<DirEntryInfo> {
    entries
        .into_iter()
        .map(|e| DirEntryInfo {
            ino: guest_inode(&normalize_guest_path(&format!("{dir_guest}/{}", e.name))),
            d_type: match e.kind {
                HostNodeKind::Dir => DT_DIR,
                HostNodeKind::File => DT_REG,
                HostNodeKind::Symlink => DT_LNK,
            },
            name: e.name,
        })
        .collect()
}

fn encode_dirent(
    rec: &mut [u8],
    entry: &DirEntryInfo,
    next_off: u64,
    reclen: usize,
    isa: &IsaInfo,
) {
    let le = matches!(isa.endian, gndli_core::Endianness::Little);
    let w64 = |v: u64| if le { v.to_le_bytes() } else { v.to_be_bytes() };
    let reclen16 = u16::try_from(reclen).unwrap_or(u16::MAX);
    rec[..DIRENT64_OFF_OFF].copy_from_slice(&w64(entry.ino));
    rec[DIRENT64_OFF_OFF..DIRENT64_RECLEN_OFF].copy_from_slice(&w64(next_off));
    let rl = if le {
        reclen16.to_le_bytes()
    } else {
        reclen16.to_be_bytes()
    };
    rec[DIRENT64_RECLEN_OFF..DIRENT64_TYPE_OFF].copy_from_slice(&rl);
    rec[DIRENT64_TYPE_OFF] = entry.d_type;
    let name = entry.name.as_bytes();
    rec[DIRENT64_HEADER..DIRENT64_HEADER + name.len()].copy_from_slice(name);
}

fn copy_out(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    buf: u64,
    data: &[u8],
    offset: u64,
    count: u64,
) -> i64 {
    let Ok(start) = usize::try_from(offset) else {
        return 0;
    };
    if start >= data.len() {
        return 0;
    }
    let want = usize::try_from(count)
        .unwrap_or(usize::MAX)
        .min(MAX_FS_IO_CHUNK);
    let end = start.saturating_add(want).min(data.len());
    if mmu
        .write_bytes(Address::new(space, buf), &data[start..end])
        .is_err()
    {
        return EFAULT;
    }
    (end - start) as i64
}

fn is_empty_path(mmu: &mut SoftMmu, space: AddressSpaceId, addr: u64) -> bool {
    if addr == 0 {
        return true;
    }
    let mut b = [1u8; 1];
    mmu.read_bytes(Address::new(space, addr), &mut b).is_ok() && b[0] == 0
}

fn write_cwd(mmu: &mut SoftMmu, space: AddressSpaceId, cwd: &str, buf: u64, size: u64) -> i64 {
    let mut bytes = cwd.as_bytes().to_vec();
    bytes.push(0);
    if size < bytes.len() as u64 {
        return ERANGE;
    }
    if mmu.write_bytes(Address::new(space, buf), &bytes).is_err() {
        EFAULT
    } else {
        bytes.len() as i64
    }
}

/// Extract the 64-bit file offset of `pread64` / `pwrite64` for the ISA's argument convention.
pub(crate) fn pread_offset(isa: &IsaInfo, args: &[u64; 6]) -> u64 {
    let lo32 = |v: u64| v & u64::from(u32::MAX);
    let pair = |lo: u64, hi: u64| (lo32(hi) << u32::BITS) | lo32(lo);
    let big_endian = isa.endian == gndli_core::Endianness::Big;
    let aligned_pair = || {
        if big_endian {
            pair(args[5], args[4])
        } else {
            pair(args[4], args[5])
        }
    };
    match ExtLinuxAbi::detect(isa) {
        Some(ExtLinuxAbi::I386) => pair(args[3], args[4]),
        Some(ExtLinuxAbi::MipsO32) => aligned_pair(),
        Some(_) => args[3],
        None if matches!(isa.arch, ArchId::Arm | ArchId::Thumb) => aligned_pair(),
        None => args[3],
    }
}
