// SPDX-License-Identifier: MIT OR Apache-2.0
//! Writable filesystem mutation syscalls (`mkdir`/`mkdirat`, `rmdir`, `unlink`/`unlinkat`,
//! `rename`/`renameat`/`renameat2`, `chmod`/`fchmod`/`fchmodat`, `truncate`/`ftruncate`,
//! `symlink`/`symlinkat`, `utimensat`, `chdir`/`fchdir`, `pwrite64`) for [`LinuxUserEnv`].
//!
//! Routing discipline:
//! 1. When a [`crate::CowVfs`] overlay is mounted, EVERY mutation executes strictly in memory
//!    inside `CowVfs` (enforcing `max_vfs_bytes` -> `ENOSPC`) with ZERO host disk writes,
//!    performing copy-up from any read-only lower sysroot on demand.
//! 2. When no `CowVfs` is mounted and `HostFsMode::SysrootReadWrite` is explicitly enabled,
//!    mutations execute strictly inside the canonicalized `ConfinedRoot` (zero symlink/`..` escape).
//! 3. Otherwise (hermetic default or read-only sysroot without `CowVfs`), writes fail closed
//!    with `EROFS`.

use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId};
use gndli_sleigh::IsaInfo;

use crate::linux_user::{EBADF, EFAULT, EINVAL, LinuxUserEnv};
use crate::linux_user_fs::{
    AT_FDCWD, EROFS, MAX_GUEST_FILE_BYTES, NodeData, pread_offset, read_guest_path,
};
use crate::linux_user_syscalls::SysOp;
use crate::linux_user_vfs::{
    RENAME_EXCHANGE, RENAME_NOREPLACE, VfsNodeKind, VfsTimes, normalize_vfs_path,
};
use crate::mem::SoftMmu;

const ENOENT: i64 = -2;
const EEXIST: i64 = -17;
const ENOTDIR: i64 = -20;
const EFBIG: i64 = -27;
const ENOSPC: i64 = -28;

struct RenameReq {
    old_dirfd: i32,
    old_addr: u64,
    new_dirfd: i32,
    new_addr: u64,
    flags: u64,
}
const AT_REMOVEDIR: u64 = 0x200;
const UTIME_NOW: i64 = 0x3fff_ffff;
const UTIME_OMIT: i64 = 0x3fff_fffe;
const MAX_PWRITE_CHUNK: usize = 16 * 1024 * 1024;

impl LinuxUserEnv {
    /// Dispatch writable / directory-mutating filesystem syscalls. Returns `None` if `op` is
    /// not handled here.
    pub(crate) fn handle_fs_mutation_syscall(
        &mut self,
        op: SysOp,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        args: &[u64; 6],
        icount: u64,
    ) -> Option<i64> {
        let space = isa.default_space;
        let ret = match op {
            SysOp::Mkdir => self.sys_mkdirat(mmu, space, AT_FDCWD, args[0], args[1]),
            SysOp::Mkdirat => self.sys_mkdirat(mmu, space, args[0] as i32, args[1], args[2]),
            SysOp::Rmdir => self.sys_unlinkat(mmu, space, AT_FDCWD, args[0], AT_REMOVEDIR),
            SysOp::Unlink => self.sys_unlinkat(mmu, space, AT_FDCWD, args[0], 0),
            SysOp::Unlinkat => self.sys_unlinkat(mmu, space, args[0] as i32, args[1], args[2]),
            SysOp::Rename => self.sys_renameat2(
                mmu,
                space,
                RenameReq {
                    old_dirfd: AT_FDCWD,
                    old_addr: args[0],
                    new_dirfd: AT_FDCWD,
                    new_addr: args[1],
                    flags: 0,
                },
            ),
            SysOp::Renameat => self.sys_renameat2(
                mmu,
                space,
                RenameReq {
                    old_dirfd: args[0] as i32,
                    old_addr: args[1],
                    new_dirfd: args[2] as i32,
                    new_addr: args[3],
                    flags: 0,
                },
            ),
            SysOp::Renameat2 => self.sys_renameat2(
                mmu,
                space,
                RenameReq {
                    old_dirfd: args[0] as i32,
                    old_addr: args[1],
                    new_dirfd: args[2] as i32,
                    new_addr: args[3],
                    flags: args[4],
                },
            ),
            SysOp::Chmod => self.sys_fchmodat(mmu, space, AT_FDCWD, args[0], args[1]),
            SysOp::Fchmod => self.sys_fchmod(args[0] as i32, args[1]),
            SysOp::Fchmodat => self.sys_fchmodat(mmu, space, args[0] as i32, args[1], args[2]),
            SysOp::Truncate => self.sys_truncate(mmu, space, args[0], args[1]),
            SysOp::Ftruncate => self.sys_ftruncate(args[0] as i32, args[1]),
            SysOp::Symlink => self.sys_symlinkat(mmu, space, args[0], AT_FDCWD, args[1]),
            SysOp::Symlinkat => self.sys_symlinkat(mmu, space, args[0], args[1] as i32, args[2]),
            SysOp::Utimensat => self.sys_utimensat(mmu, isa, args, icount),
            SysOp::Chdir => self.sys_chdir(mmu, space, args[0]),
            SysOp::Fchdir => self.sys_fchdir(args[0] as i32),
            SysOp::Pwrite64 => {
                let offset = pread_offset(isa, args);
                self.sys_pwrite64(mmu, space, args[0] as i32, args[1], args[2], offset)
            }
            _ => return None,
        };
        Some(ret)
    }

    /// Ensure an existing node from the read-only lower host sysroot (or virtual_files) is copied
    /// up into `CowVfs` so mutations apply strictly in memory.
    pub(crate) fn cow_copy_up_if_needed(&mut self, abs_path: &str) -> Result<(), i64> {
        let norm = normalize_vfs_path(abs_path);
        let Some(ref vfs) = self.fs.cow_vfs else {
            return Err(EROFS);
        };
        if vfs.nodes.contains_key(&norm) {
            return Ok(());
        }
        if vfs.is_whited_out(&norm) {
            return Err(ENOENT);
        }
        if let Some(vdata) = self.fs.virtual_files.get(&norm).cloned() {
            if let Some(ref mut vfs) = self.fs.cow_vfs {
                vfs.put_file_bytes(&norm, vdata.as_ref().clone(), None)?;
            }
            return Ok(());
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref root) = self.fs.host {
            let node = root.resolve(&norm, false)?;
            match node.kind {
                Some(crate::linux_user_hostfs::HostNodeKind::File) => {
                    let data = root.read_file(&node)?;
                    if let Some(ref mut vfs) = self.fs.cow_vfs {
                        vfs.put_file_bytes(&norm, data, None)?;
                    }
                    return Ok(());
                }
                Some(crate::linux_user_hostfs::HostNodeKind::Dir) => {
                    if let Some(ref mut vfs) = self.fs.cow_vfs {
                        vfs.insert_dir(&norm, 0o755).map_err(|_err| ENOSPC)?;
                    }
                    return Ok(());
                }
                Some(crate::linux_user_hostfs::HostNodeKind::Symlink) => {
                    let target = root.read_link(&node)?;
                    if let Some(ref mut vfs) = self.fs.cow_vfs {
                        vfs.insert_symlink(&norm, &target).map_err(|_err| ENOSPC)?;
                    }
                    return Ok(());
                }
                None => return Err(ENOENT),
            }
        }
        Err(ENOENT)
    }

    fn lower_exists(&self, abs_path: &str) -> bool {
        let norm = normalize_vfs_path(abs_path);
        if self.fs.virtual_files.contains_key(&norm) {
            return true;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref root) = self.fs.host
            && let Ok(node) = root.resolve(&norm, false)
        {
            return node.kind.is_some();
        }
        false
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn lower_dir_is_empty(&self, abs_path: &str) -> bool {
        let norm = normalize_vfs_path(abs_path);
        if let Some(ref root) = self.fs.host
            && let Ok(node) = root.resolve(&norm, false)
            && node.kind == Some(crate::linux_user_hostfs::HostNodeKind::Dir)
            && let Ok(entries) = root.list_dir(&node)
        {
            let Some(ref vfs) = self.fs.cow_vfs else {
                return entries.is_empty();
            };
            return entries.iter().all(|e| {
                let child = if norm == "/" {
                    format!("/{}", e.name)
                } else {
                    format!("{norm}/{}", e.name)
                };
                vfs.is_whited_out(&child)
            });
        }
        true
    }

    #[cfg(target_arch = "wasm32")]
    fn lower_dir_is_empty(&self, _abs_path: &str) -> bool {
        true
    }

    fn sys_mkdirat(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        dirfd: i32,
        path_addr: u64,
        mode: u64,
    ) -> i64 {
        let path = match read_guest_path(mmu, space, path_addr) {
            Ok(p) if p.is_empty() => return ENOENT,
            Ok(p) => p,
            Err(e) => return e,
        };
        let abs = match self.guest_abs_path(dirfd, &path) {
            Ok(a) => a,
            Err(e) => return e,
        };
        if self.fs.cow_vfs.is_some() {
            let norm = normalize_vfs_path(&abs);
            let parent = parent_of(&norm);
            if parent != "/" && self.lower_exists(&parent) {
                let copied = self.cow_copy_up_if_needed(&parent);
                if let Err(err) = copied {
                    return err;
                }
            }
            let lower_hit = self.lower_exists(&norm);
            let Some(ref mut vfs) = self.fs.cow_vfs else {
                return EROFS;
            };
            return match vfs.mkdir(&norm, mode as u32, lower_hit) {
                Ok(()) => 0,
                Err(e) => e,
            };
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref root) = self.fs.host {
            return match root.mkdir(&abs) {
                Ok(()) => 0,
                Err(e) => e,
            };
        }
        EROFS
    }

    fn sys_unlinkat(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        dirfd: i32,
        path_addr: u64,
        flags: u64,
    ) -> i64 {
        if flags & !AT_REMOVEDIR != 0 {
            return EINVAL;
        }
        let path = match read_guest_path(mmu, space, path_addr) {
            Ok(p) if p.is_empty() => return ENOENT,
            Ok(p) => p,
            Err(e) => return e,
        };
        let abs = match self.guest_abs_path(dirfd, &path) {
            Ok(a) => a,
            Err(e) => return e,
        };
        let remove_dir = (flags & AT_REMOVEDIR) != 0;
        if self.fs.cow_vfs.is_some() {
            let norm = normalize_vfs_path(&abs);
            if let Err(e) = self.cow_copy_up_if_needed(&norm) {
                return e;
            }
            if remove_dir {
                let lower_empty = self.lower_dir_is_empty(&norm);
                let Some(ref mut vfs) = self.fs.cow_vfs else {
                    return EROFS;
                };
                return match vfs.rmdir(&norm, lower_empty) {
                    Ok(()) => 0,
                    Err(e) => e,
                };
            }
            let Some(ref mut vfs) = self.fs.cow_vfs else {
                return EROFS;
            };
            return match vfs.unlink(&norm) {
                Ok(()) => 0,
                Err(e) => e,
            };
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref root) = self.fs.host {
            let res = if remove_dir {
                root.rmdir(&abs)
            } else {
                root.unlink(&abs)
            };
            return match res {
                Ok(()) => 0,
                Err(e) => e,
            };
        }
        EROFS
    }

    fn sys_renameat2(&mut self, mmu: &mut SoftMmu, space: AddressSpaceId, req: RenameReq) -> i64 {
        let RenameReq {
            old_dirfd,
            old_addr,
            new_dirfd,
            new_addr,
            flags,
        } = req;
        if flags & !(RENAME_NOREPLACE | RENAME_EXCHANGE) != 0 {
            return EINVAL;
        }
        let old_p = match read_guest_path(mmu, space, old_addr) {
            Ok(p) if p.is_empty() => return ENOENT,
            Ok(p) => p,
            Err(e) => return e,
        };
        let new_p = match read_guest_path(mmu, space, new_addr) {
            Ok(p) if p.is_empty() => return ENOENT,
            Ok(p) => p,
            Err(e) => return e,
        };
        let old_abs = match self.guest_abs_path(old_dirfd, &old_p) {
            Ok(a) => a,
            Err(e) => return e,
        };
        let new_abs = match self.guest_abs_path(new_dirfd, &new_p) {
            Ok(a) => a,
            Err(e) => return e,
        };
        if self.fs.cow_vfs.is_some() {
            let old_norm = normalize_vfs_path(&old_abs);
            let new_norm = normalize_vfs_path(&new_abs);
            if let Err(e) = self.cow_copy_up_if_needed(&old_norm) {
                return e;
            }
            if self.lower_exists(&new_norm) {
                let copied = self.cow_copy_up_if_needed(&new_norm);
                if let Err(err) = copied {
                    return err;
                }
            }
            let new_parent = parent_of(&new_norm);
            if new_parent != "/" && self.lower_exists(&new_parent) {
                let copied = self.cow_copy_up_if_needed(&new_parent);
                if let Err(err) = copied {
                    return err;
                }
            }
            let Some(ref mut vfs) = self.fs.cow_vfs else {
                return EROFS;
            };
            match vfs.resolve(&new_parent, true) {
                Ok(Some(resolved))
                    if matches!(resolved.node.kind, crate::linux_user_vfs::VfsNodeKind::Dir) => {}
                Ok(Some(_)) => return ENOTDIR,
                Ok(None) => return ENOENT,
                Err(e) => return e,
            }
            return match vfs.rename(&old_norm, &new_norm, flags) {
                Ok(()) => 0,
                Err(e) => e,
            };
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref root) = self.fs.host {
            if flags & RENAME_EXCHANGE != 0 {
                return EINVAL;
            }
            return match root.rename(&old_abs, &new_abs, flags & RENAME_NOREPLACE != 0) {
                Ok(()) => 0,
                Err(e) => e,
            };
        }
        EROFS
    }

    fn sys_fchmodat(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        dirfd: i32,
        path_addr: u64,
        mode: u64,
    ) -> i64 {
        let path = match read_guest_path(mmu, space, path_addr) {
            Ok(p) if p.is_empty() => return ENOENT,
            Ok(p) => p,
            Err(e) => return e,
        };
        let abs = match self.guest_abs_path(dirfd, &path) {
            Ok(a) => a,
            Err(e) => return e,
        };
        if self.fs.cow_vfs.is_some() {
            let norm = normalize_vfs_path(&abs);
            if let Err(e) = self.cow_copy_up_if_needed(&norm) {
                return e;
            }
            let Some(ref mut vfs) = self.fs.cow_vfs else {
                return EROFS;
            };
            return match vfs.chmod(&norm, mode as u32) {
                Ok(()) => 0,
                Err(e) => e,
            };
        }
        if self.host_fs_writable() { 0 } else { EROFS }
    }

    fn sys_fchmod(&mut self, fd: i32, mode: u64) -> i64 {
        let host_writable = self.host_fs_writable();
        let Some(file) = self.fs.files.get_mut(&fd) else {
            return EBADF;
        };
        let guest_path = file.guest_path.clone();
        if self.fs.cow_vfs.is_some() {
            file.stat.mode = (file.stat.mode & !0o7777) | ((mode as u32) & 0o7777);
            if let Some(ref mut vfs) = self.fs.cow_vfs
                && let Err(err) = vfs.chmod(&guest_path, mode as u32)
            {
                return err;
            }
            return 0;
        }
        if host_writable {
            file.stat.mode = (file.stat.mode & !0o7777) | ((mode as u32) & 0o7777);
            0
        } else {
            EROFS
        }
    }

    fn sys_truncate(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        path_addr: u64,
        len: u64,
    ) -> i64 {
        let path = match read_guest_path(mmu, space, path_addr) {
            Ok(p) if p.is_empty() => return ENOENT,
            Ok(p) => p,
            Err(e) => return e,
        };
        let abs = match self.guest_abs_path(AT_FDCWD, &path) {
            Ok(a) => a,
            Err(e) => return e,
        };
        if (len as i64) < 0 {
            return EINVAL;
        }
        if len > MAX_GUEST_FILE_BYTES {
            return EFBIG;
        }
        if self.fs.cow_vfs.is_some() {
            let norm = normalize_vfs_path(&abs);
            if let Err(e) = self.cow_copy_up_if_needed(&norm) {
                return e;
            }
            let Ok(new_len) = usize::try_from(len) else {
                return EFBIG;
            };
            let Some(ref mut vfs) = self.fs.cow_vfs else {
                return EROFS;
            };
            return match vfs.truncate_file(&norm, new_len) {
                Ok(()) => 0,
                Err(e) => e,
            };
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref root) = self.fs.host {
            return match root.truncate(&abs, len) {
                Ok(()) => 0,
                Err(e) => e,
            };
        }
        EROFS
    }

    fn sys_ftruncate(&mut self, fd: i32, len: u64) -> i64 {
        if (len as i64) < 0 {
            return EINVAL;
        }
        if let Some(ret) = self.memfd_ftruncate(fd, len) {
            return ret;
        }
        if len > MAX_GUEST_FILE_BYTES {
            return EFBIG;
        }
        let Some(file) = self.fs.files.get(&fd) else {
            return EBADF;
        };
        if !file.writable {
            return EINVAL;
        }
        let guest_path = file.guest_path.clone();
        #[cfg(not(target_arch = "wasm32"))]
        let host_path = file.host_path.clone();
        let Ok(target_len) = usize::try_from(len) else {
            return EFBIG;
        };
        if self.fs.cow_vfs.is_some() {
            if let Some(ref mut vfs) = self.fs.cow_vfs
                && let Err(e) = vfs.truncate_file(&guest_path, target_len)
            {
                return e;
            }
            if let Some(f) = self.fs.files.get_mut(&fd)
                && let NodeData::File(ref mut data) = f.data
            {
                Arc::make_mut(data).resize(target_len, 0);
                f.stat.size = len;
            }
            return 0;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let (Some(root), Some(hp)) = (self.fs.host.as_ref(), host_path.as_ref()) {
            if let Err(e) = root.truncate_path(hp, len) {
                return e;
            }
            if let Some(f) = self.fs.files.get_mut(&fd)
                && let NodeData::File(ref mut data) = f.data
            {
                Arc::make_mut(data).resize(target_len, 0);
                f.stat.size = len;
            }
            return 0;
        }
        EROFS
    }

    fn sys_symlinkat(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        target_addr: u64,
        newdirfd: i32,
        linkpath_addr: u64,
    ) -> i64 {
        let target = match read_guest_path(mmu, space, target_addr) {
            Ok(t) if t.is_empty() => return ENOENT,
            Ok(t) => t,
            Err(e) => return e,
        };
        let linkpath = match read_guest_path(mmu, space, linkpath_addr) {
            Ok(p) if p.is_empty() => return ENOENT,
            Ok(p) => p,
            Err(e) => return e,
        };
        let abs = match self.guest_abs_path(newdirfd, &linkpath) {
            Ok(a) => a,
            Err(e) => return e,
        };
        if self.fs.cow_vfs.is_some() {
            let norm = normalize_vfs_path(&abs);
            let parent = parent_of(&norm);
            if parent != "/" && self.lower_exists(&parent) {
                let copied = self.cow_copy_up_if_needed(&parent);
                if let Err(err) = copied {
                    return err;
                }
            }
            let lower_hit = self.lower_exists(&norm);
            let Some(ref mut vfs) = self.fs.cow_vfs else {
                return EROFS;
            };
            if vfs.nodes.contains_key(&norm) || (lower_hit && !vfs.is_whited_out(&norm)) {
                return EEXIST;
            }
            return match vfs.insert_symlink(&norm, &target) {
                Ok(()) => 0,
                Err(_err) => ENOSPC,
            };
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ref root) = self.fs.host {
            return match root.symlink(&target, &abs) {
                Ok(()) => 0,
                Err(e) => e,
            };
        }
        EROFS
    }

    fn sys_utimensat(
        &mut self,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        args: &[u64; 6],
        icount: u64,
    ) -> i64 {
        let space = isa.default_space;
        let dirfd = args[0] as i32;
        let path_addr = args[1];
        let times_addr = args[2];
        let abs = if path_addr == 0 {
            let Some(file) = self.fs.files.get(&dirfd) else {
                return EBADF;
            };
            file.guest_path.clone()
        } else {
            let path = match read_guest_path(mmu, space, path_addr) {
                Ok(p) if p.is_empty() => return ENOENT,
                Ok(p) => p,
                Err(e) => return e,
            };
            match self.guest_abs_path(dirfd, &path) {
                Ok(a) => a,
                Err(e) => return e,
            }
        };
        let now_ns = self.current_clock_ns(icount);
        let now_sec = (now_ns / 1_000_000_000) as i64;
        let now_nsec = (now_ns % 1_000_000_000) as i64;
        let mut new_times = VfsTimes {
            atime_sec: now_sec,
            atime_nsec: now_nsec,
            mtime_sec: now_sec,
            mtime_nsec: now_nsec,
        };
        if times_addr != 0 {
            let word = if isa.addr_bits <= 32 { 4 } else { 8 };
            let read_w = |mmu: &mut SoftMmu, off: u64| -> Result<i64, i64> {
                let raw = mmu
                    .read_int(
                        Address::new(space, times_addr.wrapping_add(off)),
                        word,
                        isa.endian,
                    )
                    .map_err(|_fault| EFAULT)?;
                Ok(if word <= 4 {
                    i64::from(raw as u32 as i32)
                } else {
                    raw as i64
                })
            };
            let w = word as u64;
            let (Ok(a_s), Ok(a_ns), Ok(m_s), Ok(m_ns)) = (
                read_w(mmu, 0),
                read_w(mmu, w),
                read_w(mmu, w * 2),
                read_w(mmu, w * 3),
            ) else {
                return EFAULT;
            };
            if a_ns != UTIME_NOW && a_ns != UTIME_OMIT {
                new_times.atime_sec = a_s;
                new_times.atime_nsec = a_ns;
            }
            if m_ns != UTIME_NOW && m_ns != UTIME_OMIT {
                new_times.mtime_sec = m_s;
                new_times.mtime_nsec = m_ns;
            }
        }
        if self.fs.cow_vfs.is_some() {
            let norm = normalize_vfs_path(&abs);
            if let Err(e) = self.cow_copy_up_if_needed(&norm) {
                return e;
            }
            let Some(ref mut vfs) = self.fs.cow_vfs else {
                return EROFS;
            };
            return match vfs.utimens(&norm, new_times) {
                Ok(()) => 0,
                Err(e) => e,
            };
        }
        if self.host_fs_writable() { 0 } else { EROFS }
    }

    fn sys_chdir(&mut self, mmu: &mut SoftMmu, space: AddressSpaceId, path_addr: u64) -> i64 {
        let path = match read_guest_path(mmu, space, path_addr) {
            Ok(p) if p.is_empty() => return ENOENT,
            Ok(p) => p,
            Err(e) => return e,
        };
        let abs = match self.guest_abs_path(AT_FDCWD, &path) {
            Ok(a) => a,
            Err(e) => return e,
        };
        let norm = normalize_vfs_path(&abs);
        if norm == "/" {
            self.cwd = norm;
            return 0;
        }
        if let Some(ref vfs) = self.fs.cow_vfs {
            match vfs.resolve(&norm, true) {
                Ok(Some(resolved)) => {
                    return if matches!(resolved.node.kind, VfsNodeKind::Dir) {
                        self.cwd = resolved.path;
                        0
                    } else {
                        ENOTDIR
                    };
                }
                Err(e) => return e,
                Ok(None) if vfs.is_whited_out(&norm) => return ENOENT,
                Ok(None) => {}
            }
        }
        match self.fs.lookup_is_dir(&norm) {
            Ok(resolved_path) => {
                self.cwd = resolved_path;
                0
            }
            Err(e) => e,
        }
    }

    fn sys_fchdir(&mut self, fd: i32) -> i64 {
        let Some(file) = self.fs.files.get(&fd) else {
            return EBADF;
        };
        match file.data {
            NodeData::Dir(_) => {
                self.cwd = file.guest_path.clone();
                0
            }
            NodeData::File(_) | NodeData::CharDev(_) => ENOTDIR,
        }
    }

    fn sys_pwrite64(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        fd: i32,
        buf_addr: u64,
        raw_count: u64,
        offset: u64,
    ) -> i64 {
        let count = usize::try_from(raw_count)
            .unwrap_or(MAX_PWRITE_CHUNK)
            .min(MAX_PWRITE_CHUNK);
        let mut data = vec![0u8; count];
        if count > 0
            && mmu
                .read_bytes(Address::new(space, buf_addr), &mut data)
                .is_err()
        {
            return EFAULT;
        }
        self.guest_file_write_at(fd, offset, &data).unwrap_or(EBADF)
    }
}

fn parent_of(norm: &str) -> String {
    match norm.rsplit_once('/') {
        Some(("", _)) | None => "/".to_string(),
        Some((p, _)) => p.to_string(),
    }
}
