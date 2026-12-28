// SPDX-License-Identifier: MIT OR Apache-2.0
//! Guest file-descriptor table and path-based syscalls (`openat`, `read`, `pread64`, `write`,
//! `close`, `fstat`, `newfstatat`, `statx`, `lseek`, `faccessat`, `readlinkat`, `getdents64`,
//! file-backed `mmap`) for [`LinuxUserEnv`].
//!
//! Files come from two sources, consulted in order:
//! 1. in-memory guest files registered with [`LinuxUserEnv::register_guest_file`] (hermetic,
//!    available on every target including `wasm32`);
//! 2. the confined host sysroot (only on non-`wasm32` targets and only when explicitly enabled
//!    via [`crate::linux_user_config::LinuxUserConfig`]).
//!
//! Without either source every path lookup fails closed with `ENOENT`, preserving the
//! historical hermetic behaviour.

use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, ArchId};
use gndli_sleigh::IsaInfo;

use crate::linux_abi_ext::ExtLinuxAbi;
use crate::linux_user::{EBADF, EFAULT, EINVAL, LinuxUserEnv, SysOp};
#[cfg(not(target_arch = "wasm32"))]
use crate::linux_user_hostfs::{ConfinedRoot, HostNodeKind};
use crate::linux_user_stat::{
    MODE_DIR_PERMS, MODE_FILE_PERMS, S_IFDIR, S_IFREG, StatInfo, guest_inode, write_guest_stat,
    write_guest_statx,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::linux_user_stat::{MODE_LINK_PERMS, S_IFLNK};
use crate::mem::SoftMmu;

const ENOENT: i64 = -2;
const EEXIST: i64 = -17;
const ENOTDIR: i64 = -20;
const EISDIR: i64 = -21;
const ESPIPE: i64 = -29;
const ENAMETOOLONG: i64 = -36;
const ENOSYS: i64 = -38;
const ERANGE: i64 = -34;
/// Read-only filesystem errno (negated).
pub(crate) const EROFS: i64 = -30;
/// `AT_FDCWD` sentinel directory descriptor.
pub(crate) const AT_FDCWD: i32 = -100;
const AT_SYMLINK_NOFOLLOW: u64 = 0x100;
const AT_EMPTY_PATH: u64 = 0x1000;
const O_ACCMODE: u64 = 3;
const O_WRONLY: u64 = 1;
const W_OK: u64 = 2;
const SEEK_SET: u64 = 0;
const SEEK_CUR: u64 = 1;
const SEEK_END: u64 = 2;
const DT_DIR: u8 = 4;
const DT_REG: u8 = 8;
#[cfg(not(target_arch = "wasm32"))]
const DT_LNK: u8 = 10;
/// Fixed `linux_dirent64` header bytes (`d_ino`, `d_off`, `d_reclen`, `d_type`).
const DIRENT64_HEADER: usize = 19;
/// `linux_dirent64.d_off` offset.
const DIRENT64_OFF_OFF: usize = 8;
/// `linux_dirent64.d_reclen` offset.
const DIRENT64_RECLEN_OFF: usize = 16;
/// `linux_dirent64.d_type` offset.
const DIRENT64_TYPE_OFF: usize = 18;
const DIRENT64_ALIGN: usize = 8;
/// Linux `PATH_MAX`.
const MAX_PATH_LEN: usize = 4096;
/// Maximum bytes moved by one `read`/`pread64`/`getdents64` call.
const MAX_FS_IO_CHUNK: usize = 16 * 1024 * 1024;
/// Guest page size used to scale `mmap2` page offsets.
const MMAP2_PAGE_SHIFT: u32 = 12;
/// Generic (`x86`/asm-generic) `MAP_ANONYMOUS` bit expected by the shared mmap core.
pub(crate) const MAP_ANONYMOUS_GENERIC: u64 = 0x20;
/// MIPS `MAP_ANONYMOUS` bit.
const MAP_ANONYMOUS_MIPS: u64 = 0x800;
const PROT_MASK: u64 = 7;

/// ABI-specific `open(2)` flag bits.
#[derive(Clone, Copy, Debug)]
struct OpenFlagBits {
    creat: u64,
    excl: u64,
    trunc: u64,
    append: u64,
    directory: u64,
    nofollow: u64,
}

const OPEN_GENERIC: OpenFlagBits = OpenFlagBits {
    creat: 0x40,
    excl: 0x80,
    trunc: 0x200,
    append: 0x400,
    directory: 0x1_0000,
    nofollow: 0x2_0000,
};

const OPEN_ARM_PPC: OpenFlagBits = OpenFlagBits {
    directory: 0x4000,
    nofollow: 0x8000,
    ..OPEN_GENERIC
};

const OPEN_MIPS: OpenFlagBits = OpenFlagBits {
    creat: 0x100,
    excl: 0x400,
    trunc: 0x200,
    append: 0x8,
    directory: 0x1_0000,
    nofollow: 0x2_0000,
};

fn open_flag_bits(isa: &IsaInfo) -> OpenFlagBits {
    match ExtLinuxAbi::detect(isa) {
        Some(ExtLinuxAbi::MipsO32 | ExtLinuxAbi::MipsN64) => OPEN_MIPS,
        Some(ExtLinuxAbi::Ppc64) => OPEN_ARM_PPC,
        Some(_) => OPEN_GENERIC,
        None => match isa.arch {
            ArchId::Arm | ArchId::Thumb | ArchId::Aarch64 => OPEN_ARM_PPC,
            _ => OPEN_GENERIC,
        },
    }
}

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
}

/// One open guest file descriptor (`fd >= 3`).
#[derive(Clone, Debug)]
pub(crate) struct GuestFile {
    pub guest_path: String,
    pub data: NodeData,
    pub pos: u64,
    pub stat: StatInfo,
    pub readable: bool,
    pub writable: bool,
    pub append: bool,
    /// Host path backing a writable sysroot descriptor.
    #[cfg(not(target_arch = "wasm32"))]
    pub host_path: Option<PathBuf>,
}

/// Guest filesystem state: open descriptors, in-memory files, and the optional sysroot.
#[derive(Clone, Debug, Default)]
pub(crate) struct GuestFs {
    pub files: BTreeMap<i32, GuestFile>,
    pub virtual_files: BTreeMap<String, Arc<Vec<u8>>>,
    #[cfg(not(target_arch = "wasm32"))]
    pub host: Option<ConfinedRoot>,
}

/// Result of resolving one guest path.
enum Lookup {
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
    let mut stack: Vec<&str> = Vec::new();
    for comp in path.split('/') {
        match comp {
            "" | "." => {}
            ".." => {
                let _parent = stack.pop();
            }
            other => stack.push(other),
        }
    }
    let mut out = String::from("/");
    out.push_str(&stack.join("/"));
    out
}

impl GuestFs {
    /// Return `true` when any file source (in-memory or host sysroot) is configured.
    pub fn has_sources(&self) -> bool {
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

    fn lookup(&self, abs: &str, follow_final: bool) -> Result<Lookup, i64> {
        let norm = normalize_guest_path(abs);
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

    /// Read the whole contents of the file at absolute guest path `abs` (for `execve` and the
    /// `PT_INTERP` loader).
    pub fn read_whole_file(&self, abs: &str) -> Result<Vec<u8>, i64> {
        match self.lookup(abs, true)? {
            Lookup::Virtual { data, .. } => Ok(data.as_ref().clone()),
            Lookup::VirtualDir { .. } => Err(EISDIR),
            #[cfg(not(target_arch = "wasm32"))]
            Lookup::Host(node) => self.host.as_ref().ok_or(ENOENT)?.read_file(&node),
        }
    }
}

/// Build guest metadata for `path` (directories report two links, everything else one).
fn make_stat(path: &str, mode: u32, size: u64, uid: u32, gid: u32) -> StatInfo {
    StatInfo {
        ino: guest_inode(path),
        mode,
        nlink: if mode & S_IFDIR != 0 { 2 } else { 1 },
        uid: u64::from(uid),
        gid: u64::from(gid),
        size,
    }
}

fn stat_of_lookup(lookup: &Lookup, uid: u32, gid: u32) -> Option<StatInfo> {
    Some(match lookup {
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
    fn guest_abs_path(&self, dirfd: i32, path: &str) -> Result<String, i64> {
        if path.starts_with('/') {
            return Ok(path.to_string());
        }
        if dirfd == AT_FDCWD {
            return Ok(format!("/{path}"));
        }
        let file = self.fs.files.get(&dirfd).ok_or(EBADF)?;
        match file.data {
            NodeData::Dir(_) => Ok(format!("{}/{path}", file.guest_path)),
            NodeData::File(_) => Err(ENOTDIR),
        }
    }

    fn alloc_guest_fd(&mut self, file: GuestFile) -> i64 {
        let fd = self.next_fd;
        self.next_fd = self.next_fd.saturating_add(1);
        let _prev = self.fs.files.insert(fd, file);
        i64::from(fd)
    }

    /// Dispatch path- and descriptor-based filesystem syscalls. Returns `None` when `op` is not
    /// a filesystem operation handled here.
    pub(crate) fn handle_fs_syscall(
        &mut self,
        op: SysOp,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        args: &[u64; 6],
    ) -> Option<i64> {
        let space = isa.default_space;
        let fd0 = args[0] as i32;
        let ret = match op {
            SysOp::Open => self.sys_openat(mmu, isa, AT_FDCWD, args[0], args[1]),
            SysOp::Openat => self.sys_openat(mmu, isa, fd0, args[1], args[2]),
            SysOp::Stat | SysOp::Lstat | SysOp::Stat64 | SysOp::Lstat64 => {
                let nofollow = matches!(op, SysOp::Lstat | SysOp::Lstat64);
                let is64 = matches!(op, SysOp::Stat64 | SysOp::Lstat64);
                self.sys_stat_path(mmu, isa, AT_FDCWD, args[0], args[1], nofollow, is64)
            }
            SysOp::Newfstatat | SysOp::Fstatat64 => {
                let is64 = matches!(op, SysOp::Fstatat64);
                let flags = args[3];
                if flags & AT_EMPTY_PATH != 0 && is_empty_path(mmu, space, args[1]) {
                    self.sys_fstat(mmu, isa, fd0, args[2], is64, true)
                } else {
                    let nofollow = flags & AT_SYMLINK_NOFOLLOW != 0;
                    self.sys_stat_path(mmu, isa, fd0, args[1], args[2], nofollow, is64)
                }
            }
            SysOp::Fstat => self.sys_fstat(mmu, isa, fd0, args[1], false, false),
            SysOp::Fstat64 => self.sys_fstat(mmu, isa, fd0, args[1], true, false),
            SysOp::Statx => self.sys_statx(mmu, isa, args),
            SysOp::Pread64 => self.sys_pread(mmu, space, fd0, args[1], args[2], args[3]),
            SysOp::Lseek => self.sys_lseek(fd0, args[1], args[2]),
            SysOp::Llseek => self.sys_llseek(mmu, isa, fd0, args),
            SysOp::Access => self.sys_faccessat(mmu, space, AT_FDCWD, args[0], args[1]),
            SysOp::Faccessat | SysOp::Faccessat2 => {
                self.sys_faccessat(mmu, space, fd0, args[1], args[2])
            }
            SysOp::Readlink => self.sys_readlinkat(mmu, space, AT_FDCWD, args[0], args[1], args[2]),
            SysOp::Readlinkat => self.sys_readlinkat(mmu, space, fd0, args[1], args[2], args[3]),
            SysOp::Getdents64 => self.sys_getdents64(mmu, isa, fd0, args[1], args[2]),
            SysOp::Getcwd => write_cwd(mmu, space, args[0], args[1]),
            SysOp::Dup => self.sys_dup(fd0, None),
            SysOp::Dup3 => self.sys_dup(fd0, Some(args[1] as i32)),
            _ => return None,
        };
        Some(ret)
    }

    fn sys_openat(
        &mut self,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        dirfd: i32,
        path_addr: u64,
        flags: u64,
    ) -> i64 {
        let path = match read_guest_path(mmu, isa.default_space, path_addr) {
            Ok(p) if p.is_empty() => return ENOENT,
            Ok(p) => p,
            Err(e) => return e,
        };
        let abs = match self.guest_abs_path(dirfd, &path) {
            Ok(a) => a,
            Err(e) => return e,
        };
        let bits = open_flag_bits(isa);
        let acc = flags & O_ACCMODE;
        let want_write = acc != 0;
        let lookup = match self.fs.lookup(&abs, flags & bits.nofollow == 0) {
            Ok(l) => l,
            Err(e) => return e,
        };
        let Some(stat) = stat_of_lookup(&lookup, self.uid, self.gid) else {
            return self.open_missing_host(lookup, flags, bits);
        };
        let wants_dir = flags & bits.directory != 0;
        let is_dir = stat.mode & S_IFDIR != 0;
        if wants_dir && !is_dir {
            return ENOTDIR;
        }
        if is_dir && want_write {
            return EISDIR;
        }
        let mut file = GuestFile {
            guest_path: String::new(),
            data: NodeData::File(Arc::new(Vec::new())),
            pos: 0,
            stat,
            readable: acc != O_WRONLY,
            writable: want_write,
            append: flags & bits.append != 0,
            #[cfg(not(target_arch = "wasm32"))]
            host_path: None,
        };
        match lookup {
            Lookup::Virtual { path, data } => {
                if want_write || flags & bits.trunc != 0 {
                    return EROFS;
                }
                if flags & bits.creat != 0 && flags & bits.excl != 0 {
                    return EEXIST;
                }
                file.guest_path = path;
                file.data = NodeData::File(data);
            }
            Lookup::VirtualDir { path, entries } => {
                file.guest_path = path;
                file.data = NodeData::Dir(entries);
            }
            #[cfg(not(target_arch = "wasm32"))]
            Lookup::Host(node) => {
                let Some(root) = self.fs.host.as_ref() else {
                    return ENOENT;
                };
                if node.kind == Some(HostNodeKind::Symlink) {
                    return crate::linux_user_hostfs::ELOOP;
                }
                let trunc = flags & bits.trunc != 0;
                let create = flags & bits.creat != 0;
                if want_write
                    && let Err(e) =
                        root.prepare_write(&node, create, create && flags & bits.excl != 0, trunc)
                {
                    return e;
                }
                file.data = if is_dir {
                    match root.list_dir(&node) {
                        Ok(entries) => NodeData::Dir(host_dir_entries(&node.guest_path, entries)),
                        Err(e) => return e,
                    }
                } else if want_write && trunc {
                    file.stat.size = 0;
                    NodeData::File(Arc::new(Vec::new()))
                } else {
                    match root.read_file(&node) {
                        Ok(bytes) => NodeData::File(Arc::new(bytes)),
                        Err(e) => return e,
                    }
                };
                file.guest_path = node.guest_path;
                file.host_path = want_write.then_some(node.host_path);
            }
        }
        self.alloc_guest_fd(file)
    }

    /// Handle `open(O_CREAT)` of a host path whose final component does not exist yet.
    fn open_missing_host(&mut self, lookup: Lookup, flags: u64, bits: OpenFlagBits) -> i64 {
        #[cfg(not(target_arch = "wasm32"))]
        if let Lookup::Host(node) = lookup {
            if flags & bits.creat == 0 {
                return ENOENT;
            }
            let Some(root) = self.fs.host.as_ref() else {
                return ENOENT;
            };
            if let Err(e) = root.prepare_write(&node, true, false, true) {
                return e;
            }
            let file = GuestFile {
                stat: make_stat(
                    &node.guest_path,
                    S_IFREG | MODE_FILE_PERMS,
                    0,
                    self.uid,
                    self.gid,
                ),
                guest_path: node.guest_path,
                data: NodeData::File(Arc::new(Vec::new())),
                pos: 0,
                readable: flags & O_ACCMODE != O_WRONLY,
                writable: true,
                append: flags & bits.append != 0,
                host_path: Some(node.host_path),
            };
            return self.alloc_guest_fd(file);
        }
        let _unused = (lookup, flags, bits);
        ENOENT
    }

    // HYGIENE: mirrors Linux fstatat(dirfd, path, buf, flags) plus the target stat flavour
    #[expect(clippy::too_many_arguments)]
    fn sys_stat_path(
        &self,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        dirfd: i32,
        path_addr: u64,
        buf: u64,
        nofollow: bool,
        is64: bool,
    ) -> i64 {
        match self.stat_path(mmu, isa.default_space, dirfd, path_addr, nofollow) {
            Ok(info) => write_guest_stat(mmu, isa, buf, &info, is64),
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
        let Some(file) = self.fs.files.get(&fd) else {
            return if (0..=2).contains(&fd) { ESPIPE } else { EBADF };
        };
        if !file.readable {
            return EBADF;
        }
        match &file.data {
            NodeData::Dir(_) => EISDIR,
            NodeData::File(data) => copy_out(mmu, space, buf, data, offset, count),
        }
    }

    /// Read from an open guest file at its cursor. Returns `None` when `fd` is not a guest file.
    pub(crate) fn guest_file_read(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        fd: i32,
        buf: u64,
        count: u64,
    ) -> Option<i64> {
        let file = self.fs.files.get_mut(&fd)?;
        if !file.readable {
            return Some(EBADF);
        }
        let NodeData::File(data) = &file.data else {
            return Some(EISDIR);
        };
        let n = copy_out(mmu, space, buf, data, file.pos, count);
        if n > 0 {
            file.pos = file.pos.saturating_add(n as u64);
        }
        Some(n)
    }

    /// Write to an open guest file at its cursor. Returns `None` when `fd` is not a guest file.
    pub(crate) fn guest_file_write(&mut self, fd: i32, data: &[u8]) -> Option<i64> {
        let file = self.fs.files.get_mut(&fd)?;
        if !file.writable {
            return Some(EBADF);
        }
        let NodeData::File(content) = &mut file.data else {
            return Some(EISDIR);
        };
        if file.append {
            file.pos = content.len() as u64;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let (Some(root), Some(host_path)) = (self.fs.host.as_ref(), file.host_path.as_ref())
            && let Err(e) = root.write_at(host_path, file.pos, data)
        {
            return Some(e);
        }
        let Ok(start) = usize::try_from(file.pos) else {
            return Some(EINVAL);
        };
        let buf = Arc::make_mut(content);
        let end = start.saturating_add(data.len());
        if buf.len() < end {
            buf.resize(end, 0);
        }
        buf[start..end].copy_from_slice(data);
        file.pos = end as u64;
        file.stat.size = buf.len() as u64;
        Some(data.len() as i64)
    }

    /// Drop guest descriptor `fd` (no-op for non-guest descriptors).
    pub(crate) fn guest_file_close(&mut self, fd: i32) {
        let _closed = self.fs.files.remove(&fd);
    }

    fn sys_lseek(&mut self, fd: i32, offset: u64, whence: u64) -> i64 {
        let Some(file) = self.fs.files.get_mut(&fd) else {
            return if (0..=2).contains(&fd) || self.pipe_fds.contains(&fd) {
                ESPIPE
            } else {
                EBADF
            };
        };
        let len = match &file.data {
            NodeData::File(data) => data.len() as i64,
            NodeData::Dir(entries) => entries.len() as i64,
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
        if mode & W_OK != 0 && !self.host_fs_writable() {
            return EROFS;
        }
        let _mode = info.mode;
        0
    }

    fn host_fs_writable(&self) -> bool {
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
            Lookup::Virtual { .. } | Lookup::VirtualDir { .. } => Err(EINVAL),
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

    fn sys_dup(&mut self, fd: i32, target: Option<i32>) -> i64 {
        let Some(file) = self.fs.files.get(&fd).cloned() else {
            return ENOSYS;
        };
        match target {
            None => self.alloc_guest_fd(file),
            Some(new_fd) if new_fd == fd => EINVAL,
            Some(new_fd) if new_fd < 0 => EBADF,
            Some(new_fd) => {
                let _prev = self.fs.files.insert(new_fd, file);
                i64::from(new_fd)
            }
        }
    }

    /// Map a file-backed `mmap`/`mmap2` of guest descriptor `fd`. Returns `None` when `fd` is not
    /// a guest file (so the caller falls back to the anonymous-only core).
    pub(crate) fn guest_file_mmap(
        &mut self,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        args: &[u64; 6],
        flags: u64,
        is_mmap2: bool,
    ) -> Option<i64> {
        let fd = args[4] as i32;
        let file = self.fs.files.get(&fd)?;
        let NodeData::File(data) = &file.data else {
            return Some(crate::linux_user_helpers::ENODEV);
        };
        let data = Arc::clone(data);
        let offset = if is_mmap2 {
            args[5].checked_shl(MMAP2_PAGE_SHIFT).unwrap_or(u64::MAX)
        } else {
            args[5]
        };
        let ret = crate::linux_user_helpers::handle_mmap(
            mmu,
            isa.default_space,
            isa.addr_bits,
            args[0],
            args[1],
            args[2],
            flags | MAP_ANONYMOUS_GENERIC,
            u64::MAX,
            0,
            &mut self.mmap_next,
            &mut self.mmap_high_next,
            &mut self.reserved,
        );
        if ret < 0 || args[2] & PROT_MASK == 0 {
            return Some(ret);
        }
        let base = ret as u64;
        let Ok(start) = usize::try_from(offset) else {
            return Some(ret);
        };
        if start < data.len() {
            let len = usize::try_from(args[1]).unwrap_or(usize::MAX);
            let end = start.saturating_add(len).min(data.len());
            if mmu
                .write_bytes_raw(
                    Address::new(isa.default_space, base),
                    &data[start..end],
                    true,
                )
                .is_err()
            {
                return Some(EFAULT);
            }
            mmu.record_code_space_invalidation(isa.default_space);
        }
        Some(ret)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn host_dir_entries(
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

fn write_cwd(mmu: &mut SoftMmu, space: AddressSpaceId, buf: u64, size: u64) -> i64 {
    const CWD: &[u8] = b"/\0";
    if size < CWD.len() as u64 {
        return ERANGE;
    }
    if mmu.write_bytes(Address::new(space, buf), CWD).is_err() {
        EFAULT
    } else {
        CWD.len() as i64
    }
}
