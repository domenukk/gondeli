// SPDX-License-Identifier: MIT OR Apache-2.0
//! XNU BSD syscall implementations for [`DarwinUserEnv`] (`arm64` & `x86_64`).
//!
//! File operations strictly enforce [`crate::HostFsPolicy`] confinement via virtual guest files
//! and optional `ConfinedRoot`.

use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, ArchId, Endianness};
use gndli_sleigh::IsaInfo;

use crate::darwin_user::{
    BsdOutcome, DarwinFile, DarwinUserEnv, MAX_DARWIN_FILE_BYTES, MAX_DARWIN_IO_CHUNK,
    MAX_DARWIN_VM_BYTES,
};
use crate::error::EmuExit;
use crate::linux_user_fs::{normalize_guest_path, read_guest_path};
#[cfg(not(target_arch = "wasm32"))]
use crate::linux_user_hostfs::HostNodeKind;
use crate::linux_user_stack::align_up;
use crate::linux_user_stat::guest_inode;
use crate::mem::{PAGE_MASK, PAGE_SIZE, PagePerm, SoftMmu};
use crate::overlay_handlers::NondetSource;
use crate::state::CpuState;

// Darwin BSD positive errno values.
const ENOENT: u64 = 2;
const EIO: u64 = 5;
const EBADF: u64 = 9;
const ENOMEM: u64 = 12;
const EACCES: u64 = 13;
const EFAULT: u64 = 14;
const EEXIST: u64 = 17;
const ENOTDIR: u64 = 20;
const EISDIR: u64 = 21;
const EINVAL: u64 = 22;
const EMFILE: u64 = 24;
const ENOTTY: u64 = 25;
const EFBIG: u64 = 27;
const ESPIPE: u64 = 29;
const EROFS: u64 = 30;
const ELOOP: u64 = 62;
const ENOSYS: u64 = 78;

/// Maximum open guest file descriptors per [`DarwinUserEnv`] instance.
const MAX_DARWIN_OPEN_FILES: usize = 4_096;

// Darwin BSD syscall numbers.
/// `exit(int rval)`
pub const SYS_EXIT: u64 = 1;
/// `read(int fd, void *buf, size_t nbyte)`
pub const SYS_READ: u64 = 3;
/// `write(int fd, const void *buf, size_t nbyte)`
pub const SYS_WRITE: u64 = 4;
/// `open(const char *path, int flags, mode_t mode)`
pub const SYS_OPEN: u64 = 5;
/// `close(int fd)`
pub const SYS_CLOSE: u64 = 6;
/// `getpid(void)`
pub const SYS_GETPID: u64 = 20;
/// `getuid(void)`
pub const SYS_GETUID: u64 = 24;
/// `geteuid(void)`
pub const SYS_GETEUID: u64 = 25;
/// `access(const char *path, int mode)`
pub const SYS_ACCESS: u64 = 33;
/// `ioctl(int fd, unsigned long req, ...)`
pub const SYS_IOCTL: u64 = 54;
/// `munmap(void *addr, size_t len)`
pub const SYS_MUNMAP: u64 = 73;
/// `mprotect(void *addr, size_t len, int prot)`
pub const SYS_MPROTECT: u64 = 74;
/// `fcntl(int fd, int cmd, ...)`
pub const SYS_FCNTL: u64 = 92;
/// `gettimeofday(struct timeval *tp, struct timezone *tzp)`
pub const SYS_GETTIMEOFDAY: u64 = 116;
/// `csops(pid_t pid, unsigned int ops, void *useraddr, size_t usersize)`
pub const SYS_CSOPS: u64 = 169;
/// `mmap(void *addr, size_t len, int prot, int flags, int fd, off_t pos)`
pub const SYS_MMAP: u64 = 197;
/// `lseek(int fd, off_t offset, int whence)`
pub const SYS_LSEEK: u64 = 199;
/// `sysctl(int *name, u_int namelen, void *oldp, size_t *oldlenp, void *newp, size_t newlen)`
pub const SYS_SYSCTL: u64 = 202;
/// `sysctlbyname(const char *name, size_t namelen, void *oldp, size_t *oldlenp, void *newp, size_t newlen)`
pub const SYS_SYSCTLBYNAME: u64 = 274;
/// `issetugid(void)`
pub const SYS_ISSETUGID: u64 = 327;
/// `stat64(const char *path, struct stat64 *ub)`
pub const SYS_STAT64: u64 = 338;
/// `fstat64(int fd, struct stat64 *ub)`
pub const SYS_FSTAT64: u64 = 339;
/// `bsdthread_register(...)`
pub const SYS_BSDTHREAD_REGISTER: u64 = 366;
/// `read_nocancel`
pub const SYS_READ_NOCANCEL: u64 = 396;
/// `write_nocancel`
pub const SYS_WRITE_NOCANCEL: u64 = 397;
/// `open_nocancel`
pub const SYS_OPEN_NOCANCEL: u64 = 398;
/// `close_nocancel`
pub const SYS_CLOSE_NOCANCEL: u64 = 399;
/// `getentropy(void *buf, size_t buflen)`
pub const SYS_GETENTROPY: u64 = 500;

// Darwin open(2) flags (distinct from Linux).
const O_ACCMODE: u64 = 0x0003;
const O_WRONLY: u64 = 0x0001;
const O_APPEND: u64 = 0x0008;
#[cfg(not(target_arch = "wasm32"))]
const O_NOFOLLOW: u64 = 0x0100;
const O_CREAT: u64 = 0x0200;
const O_TRUNC: u64 = 0x0400;
const O_EXCL: u64 = 0x0800;
const O_DIRECTORY: u64 = 0x0010_0000;
const O_CLOEXEC: u64 = 0x0100_0000;

// Darwin mmap(2) flags.
const MAP_FIXED: u64 = 0x0010;
const MAP_ANON: u64 = 0x1000;
const PROT_READ: u64 = 1;
const PROT_WRITE: u64 = 2;
const PROT_EXEC: u64 = 4;

// Darwin fcntl(2) commands.
const F_DUPFD: u64 = 0;
const F_GETFD: u64 = 1;
const F_SETFD: u64 = 2;
const F_GETFL: u64 = 3;
const F_SETFL: u64 = 4;
const F_DUPFD_CLOEXEC: u64 = 67;

// Darwin sysctl MIB constants.
const CTL_KERN: i32 = 1;
const CTL_HW: i32 = 6;
const KERN_OSTYPE: i32 = 1;
const KERN_OSRELEASE: i32 = 2;
const KERN_VERSION: i32 = 4;
const KERN_HOSTNAME: i32 = 10;
const KERN_OSVERSION: i32 = 65;
const HW_MACHINE: i32 = 1;
const HW_NCPU: i32 = 3;
const HW_PAGESIZE: i32 = 7;
const HW_MEMSIZE: i32 = 24;
const HW_AVAILCPU: i32 = 25;

/// Deterministic epoch seconds for `gettimeofday`: 2026-01-01T00:00:00Z.
const EPOCH_2026_SECS: u64 = 1_767_225_600;
/// Size of Darwin `struct stat64` (144 bytes on both arm64 and x86_64).
const DARWIN_STAT64_BYTES: usize = 144;
const S_IFDIR: u16 = 0o040_000;
const S_IFCHR: u16 = 0o020_000;
const S_IFREG: u16 = 0o100_000;

/// Dispatch an XNU BSD syscall.
pub(crate) fn dispatch_bsd(
    env: &mut DarwinUserEnv,
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    num: u64,
    args: &[u64; 6],
    nondet: Option<&mut dyn NondetSource>,
) -> Result<BsdOutcome, EmuExit> {
    let space = isa.default_space;
    match num {
        SYS_EXIT => Ok(BsdOutcome::Exit(args[0] as i32)),
        SYS_READ | SYS_READ_NOCANCEL => {
            Ok(bsd_read(env, mmu, space, args[0] as i32, args[1], args[2]))
        }
        SYS_WRITE | SYS_WRITE_NOCANCEL => {
            Ok(bsd_write(env, mmu, space, args[0] as i32, args[1], args[2]))
        }
        SYS_OPEN | SYS_OPEN_NOCANCEL => Ok(bsd_open(env, mmu, space, args[0], args[1])),
        SYS_CLOSE | SYS_CLOSE_NOCANCEL => {
            let fd = args[0] as i32;
            if (0..=2).contains(&fd) || env.files.remove(&fd).is_some() {
                Ok(BsdOutcome::Ok(0, None))
            } else {
                Ok(BsdOutcome::Err(EBADF))
            }
        }
        SYS_GETPID => Ok(BsdOutcome::Ok(u64::from(env.pid), None)),
        SYS_GETUID | SYS_GETEUID => Ok(BsdOutcome::Ok(u64::from(env.uid), None)),
        SYS_ACCESS => Ok(bsd_access(env, mmu, space, args[0], args[1])),
        SYS_IOCTL => Ok(BsdOutcome::Err(ENOTTY)),
        SYS_MUNMAP => {
            if args[1] == 0 || args[1] > MAX_DARWIN_VM_BYTES || (args[0] & PAGE_MASK) != 0 {
                return Ok(BsdOutcome::Err(EINVAL));
            }
            let len = align_up(args[1], PAGE_SIZE as u64);
            if mmu.unmap_range(Address::new(space, args[0]), len).is_err() {
                return Ok(BsdOutcome::Err(EINVAL));
            }
            Ok(BsdOutcome::Ok(0, None))
        }
        SYS_MPROTECT => {
            if args[1] == 0 || args[1] > MAX_DARWIN_VM_BYTES || (args[0] & PAGE_MASK) != 0 {
                return Ok(BsdOutcome::Err(EINVAL));
            }
            let len = align_up(args[1], PAGE_SIZE as u64);
            let perm = prot_to_perm(args[2]);
            if mmu
                .protect_range(Address::new(space, args[0]), len, perm)
                .is_err()
            {
                return Ok(BsdOutcome::Err(ENOMEM));
            }
            Ok(BsdOutcome::Ok(0, None))
        }
        SYS_FCNTL => Ok(bsd_fcntl(env, args[0] as i32, args[1], args[2])),
        SYS_GETTIMEOFDAY => Ok(bsd_gettimeofday(cpu, mmu, space, args[0])),
        SYS_CSOPS => Ok(bsd_csops(mmu, space, args[1], args[2], args[3])),
        SYS_MMAP => Ok(bsd_mmap(env, mmu, space, args)),
        SYS_LSEEK => Ok(bsd_lseek(env, args[0] as i32, args[1] as i64, args[2])),
        SYS_SYSCTL => Ok(bsd_sysctl(mmu, space, isa.arch, args)),
        SYS_SYSCTLBYNAME => Ok(bsd_sysctlbyname(mmu, space, isa.arch, args)),
        SYS_ISSETUGID => Ok(BsdOutcome::Ok(0, None)),
        SYS_STAT64 => Ok(bsd_stat64(env, mmu, space, args[0], args[1])),
        SYS_FSTAT64 => Ok(bsd_fstat64(env, mmu, space, args[0] as i32, args[1])),
        SYS_BSDTHREAD_REGISTER => Ok(BsdOutcome::Ok(0x4000_0000, None)),
        SYS_GETENTROPY => {
            let buf_addr = args[0];
            let count = args[1] as usize;
            if count > 256 {
                return Ok(BsdOutcome::Err(EIO));
            }
            let mut tmp = vec![0u8; count];
            env.next_rand_bytes(cpu.icount, &mut tmp, nondet)?;
            if count > 0
                && mmu
                    .write_bytes(Address::new(space, buf_addr), &tmp)
                    .is_err()
            {
                return Ok(BsdOutcome::Err(EFAULT));
            }
            Ok(BsdOutcome::Ok(0, None))
        }
        _ => Ok(BsdOutcome::Err(ENOSYS)),
    }
}

fn prot_to_perm(prot: u64) -> PagePerm {
    let mut bits = PagePerm::MAP.bits() | PagePerm::INIT.bits();
    if prot & PROT_READ != 0 {
        bits |= PagePerm::READ.bits();
    }
    if prot & PROT_WRITE != 0 {
        bits |= PagePerm::WRITE.bits();
    }
    if prot & PROT_EXEC != 0 {
        bits |= PagePerm::EXEC.bits();
    }
    PagePerm::from_bits_retain(bits)
}

fn map_hostfs_errno(neg_errno: i64) -> u64 {
    match -neg_errno {
        2 => ENOENT,
        13 => EACCES,
        17 => EEXIST,
        20 => ENOTDIR,
        21 => EISDIR,
        27 => EFBIG,
        30 => EROFS,
        40 => ELOOP,
        _ => EIO,
    }
}

fn bsd_read(
    env: &mut DarwinUserEnv,
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    fd: i32,
    buf_addr: u64,
    count: u64,
) -> BsdOutcome {
    let max_len = (count as usize).min(MAX_DARWIN_IO_CHUNK);
    if fd == 0 {
        let data = env.read_stdin(max_len);
        if !data.is_empty()
            && mmu
                .write_bytes(Address::new(space, buf_addr), &data)
                .is_err()
        {
            return BsdOutcome::Err(EFAULT);
        }
        return BsdOutcome::Ok(data.len() as u64, None);
    }
    let Some(file) = env.files.get_mut(&fd) else {
        return BsdOutcome::Err(EBADF);
    };
    if !file.readable {
        return BsdOutcome::Err(EBADF);
    }
    if file.is_dir {
        return BsdOutcome::Err(EISDIR);
    }
    let start = usize::try_from(file.pos).unwrap_or(usize::MAX);
    if start >= file.data.len() || max_len == 0 {
        return BsdOutcome::Ok(0, None);
    }
    let end = start.saturating_add(max_len).min(file.data.len());
    let chunk = &file.data[start..end];
    if mmu
        .write_bytes(Address::new(space, buf_addr), chunk)
        .is_err()
    {
        return BsdOutcome::Err(EFAULT);
    }
    file.pos = end as u64;
    BsdOutcome::Ok(chunk.len() as u64, None)
}

fn bsd_write(
    env: &mut DarwinUserEnv,
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    fd: i32,
    buf_addr: u64,
    count: u64,
) -> BsdOutcome {
    let n = (count as usize).min(MAX_DARWIN_IO_CHUNK);
    let mut data = vec![0u8; n];
    if n > 0
        && mmu
            .read_bytes(Address::new(space, buf_addr), &mut data)
            .is_err()
    {
        return BsdOutcome::Err(EFAULT);
    }
    match fd {
        1 => {
            env.write_stdout(&data);
            BsdOutcome::Ok(n as u64, None)
        }
        2 => {
            env.write_stderr(&data);
            BsdOutcome::Ok(n as u64, None)
        }
        _ => {
            let Some(file) = env.files.get_mut(&fd) else {
                return BsdOutcome::Err(EBADF);
            };
            if !file.writable {
                return BsdOutcome::Err(EBADF);
            }
            if file.is_dir {
                return BsdOutcome::Err(EISDIR);
            }
            if file.append {
                file.pos = file.data.len() as u64;
            }
            if file.pos.saturating_add(data.len() as u64) > MAX_DARWIN_FILE_BYTES {
                return BsdOutcome::Err(EFBIG);
            }
            let Ok(start) = usize::try_from(file.pos) else {
                return BsdOutcome::Err(EFBIG);
            };
            #[cfg(not(target_arch = "wasm32"))]
            if let (Some(root), Some(host_path)) = (env.host_root.as_ref(), file.host_path.as_ref())
                && let Err(e) = root.write_at(host_path, file.pos, &data)
            {
                return BsdOutcome::Err(map_hostfs_errno(e));
            }
            let buf = Arc::make_mut(&mut file.data);
            let end = start.saturating_add(data.len());
            if buf.len() < end {
                buf.resize(end, 0);
            }
            buf[start..end].copy_from_slice(&data);
            file.pos = end as u64;
            BsdOutcome::Ok(data.len() as u64, None)
        }
    }
}

fn bsd_open(
    env: &mut DarwinUserEnv,
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    path_addr: u64,
    flags: u64,
) -> BsdOutcome {
    let raw = match read_guest_path(mmu, space, path_addr) {
        Ok(p) if !p.is_empty() => p,
        Ok(_) => return BsdOutcome::Err(ENOENT),
        Err(e) => return BsdOutcome::Err(map_hostfs_errno(e)),
    };
    let abs = if raw.starts_with('/') {
        raw
    } else {
        format!("/{raw}")
    };
    let norm = normalize_guest_path(&abs);
    let acc = flags & O_ACCMODE;
    let want_read = acc != O_WRONLY;
    let want_write = acc != 0;
    let want_dir = (flags & O_DIRECTORY) != 0;

    if let Some(data) = env.virtual_files.get(&norm).cloned() {
        if want_dir {
            return BsdOutcome::Err(ENOTDIR);
        }
        if want_write || (flags & O_TRUNC) != 0 {
            return BsdOutcome::Err(EROFS);
        }
        if (flags & O_CREAT) != 0 && (flags & O_EXCL) != 0 {
            return BsdOutcome::Err(EEXIST);
        }
        let Some(fd) = alloc_fd(
            env,
            DarwinFile {
                guest_path: norm,
                data,
                pos: 0,
                readable: want_read,
                writable: false,
                append: (flags & O_APPEND) != 0,
                is_dir: false,
                cloexec: (flags & O_CLOEXEC) != 0,
                #[cfg(not(target_arch = "wasm32"))]
                host_path: None,
            },
        ) else {
            return BsdOutcome::Err(EMFILE);
        };
        return BsdOutcome::Ok(fd as u64, None);
    }

    #[cfg(not(target_arch = "wasm32"))]
    if let Some(root) = env.host_root.clone() {
        let follow = (flags & O_NOFOLLOW) == 0;
        let node = match root.resolve(&norm, follow) {
            Ok(n) => n,
            Err(e) => return BsdOutcome::Err(map_hostfs_errno(e)),
        };
        let create = (flags & O_CREAT) != 0;
        let excl = create && (flags & O_EXCL) != 0;
        let trunc = (flags & O_TRUNC) != 0;
        let is_dir = node.kind == Some(HostNodeKind::Dir);
        if excl && node.kind.is_some() {
            return BsdOutcome::Err(EEXIST);
        }
        if node.kind.is_none() && !create {
            return BsdOutcome::Err(ENOENT);
        }
        if want_dir && !is_dir {
            return BsdOutcome::Err(ENOTDIR);
        }
        if is_dir && want_write {
            return BsdOutcome::Err(EISDIR);
        }
        if (want_write || (node.kind.is_none() && create) || trunc)
            && let Err(e) = root.prepare_write(&node, create, excl, trunc)
        {
            return BsdOutcome::Err(map_hostfs_errno(e));
        }
        let bytes = if is_dir || trunc || node.kind.is_none() {
            Vec::new()
        } else {
            match root.read_file(&node) {
                Ok(b) => b,
                Err(e) => return BsdOutcome::Err(map_hostfs_errno(e)),
            }
        };
        let Some(fd) = alloc_fd(
            env,
            DarwinFile {
                guest_path: node.guest_path,
                data: Arc::new(bytes),
                pos: 0,
                readable: want_read,
                writable: want_write,
                append: (flags & O_APPEND) != 0,
                is_dir,
                cloexec: (flags & O_CLOEXEC) != 0,
                host_path: want_write.then_some(node.host_path),
            },
        ) else {
            return BsdOutcome::Err(EMFILE);
        };
        return BsdOutcome::Ok(fd as u64, None);
    }

    BsdOutcome::Err(ENOENT)
}

fn alloc_fd(env: &mut DarwinUserEnv, file: DarwinFile) -> Option<i32> {
    if env.files.len() >= MAX_DARWIN_OPEN_FILES {
        return None;
    }
    let mut cand = env.next_fd.max(3);
    while env.files.contains_key(&cand) {
        cand = cand.checked_add(1)?;
    }
    env.next_fd = cand.saturating_add(1);
    let _prev = env.files.insert(cand, file);
    Some(cand)
}

fn bsd_access(
    env: &DarwinUserEnv,
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    path_addr: u64,
    mode: u64,
) -> BsdOutcome {
    let raw = match read_guest_path(mmu, space, path_addr) {
        Ok(p) if !p.is_empty() => p,
        Ok(_) => return BsdOutcome::Err(ENOENT),
        Err(e) => return BsdOutcome::Err(map_hostfs_errno(e)),
    };
    let norm = normalize_guest_path(&if raw.starts_with('/') {
        raw
    } else {
        format!("/{raw}")
    });
    if env.virtual_files.contains_key(&norm) {
        if (mode & 2) != 0 {
            return BsdOutcome::Err(EROFS);
        }
        return BsdOutcome::Ok(0, None);
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(root) = env.host_root.as_ref() {
        return match root.resolve(&norm, true) {
            Ok(n) if n.kind.is_some() => {
                if (mode & 2) != 0 && !root.writable() {
                    BsdOutcome::Err(EROFS)
                } else {
                    BsdOutcome::Ok(0, None)
                }
            }
            Ok(_) => BsdOutcome::Err(ENOENT),
            Err(e) => BsdOutcome::Err(map_hostfs_errno(e)),
        };
    }
    BsdOutcome::Err(ENOENT)
}

fn bsd_fcntl(env: &mut DarwinUserEnv, fd: i32, cmd: u64, arg: u64) -> BsdOutcome {
    match cmd {
        F_GETFD => {
            if (0..=2).contains(&fd) {
                BsdOutcome::Ok(0, None)
            } else if let Some(f) = env.files.get(&fd) {
                BsdOutcome::Ok(u64::from(f.cloexec), None)
            } else {
                BsdOutcome::Err(EBADF)
            }
        }
        F_SETFD => {
            if let Some(f) = env.files.get_mut(&fd) {
                f.cloexec = (arg & 1) != 0;
                BsdOutcome::Ok(0, None)
            } else if (0..=2).contains(&fd) {
                BsdOutcome::Ok(0, None)
            } else {
                BsdOutcome::Err(EBADF)
            }
        }
        F_GETFL => match fd {
            0 => BsdOutcome::Ok(0, None),
            1 | 2 => BsdOutcome::Ok(O_WRONLY, None),
            _ => match env.files.get(&fd) {
                Some(f) => {
                    let mode = match (f.readable, f.writable) {
                        (true, true) => 2,
                        (false, true) => 1,
                        _ => 0,
                    };
                    BsdOutcome::Ok(mode, None)
                }
                None => BsdOutcome::Err(EBADF),
            },
        },
        F_SETFL => BsdOutcome::Ok(0, None),
        F_DUPFD | F_DUPFD_CLOEXEC => {
            let Some(mut cloned) = env.files.get(&fd).cloned() else {
                return BsdOutcome::Err(EBADF);
            };
            let min_fd = arg as i32;
            if min_fd < 0 {
                return BsdOutcome::Err(EINVAL);
            }
            if env.files.len() >= MAX_DARWIN_OPEN_FILES {
                return BsdOutcome::Err(EMFILE);
            }
            if cmd == F_DUPFD_CLOEXEC {
                cloned.cloexec = true;
            }
            let mut cand = min_fd.max(3);
            while env.files.contains_key(&cand) {
                let Some(next) = cand.checked_add(1) else {
                    return BsdOutcome::Err(EMFILE);
                };
                cand = next;
            }
            if let Some(next) = cand.checked_add(1) {
                env.next_fd = env.next_fd.max(next);
            }
            let _prev = env.files.insert(cand, cloned);
            BsdOutcome::Ok(cand as u64, None)
        }
        _ => BsdOutcome::Err(EINVAL),
    }
}

fn bsd_gettimeofday(
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    tp_addr: u64,
) -> BsdOutcome {
    let total_us = cpu.icount;
    let tv_sec = EPOCH_2026_SECS.saturating_add(total_us / 1_000_000);
    let tv_usec = (total_us % 1_000_000) as u32;
    if tp_addr != 0 {
        let mut raw = [0u8; 16];
        raw[0..8].copy_from_slice(&tv_sec.to_le_bytes());
        raw[8..12].copy_from_slice(&tv_usec.to_le_bytes());
        if mmu.write_bytes(Address::new(space, tp_addr), &raw).is_err() {
            return BsdOutcome::Err(EFAULT);
        }
        return BsdOutcome::Ok(0, None);
    }
    BsdOutcome::Ok(tv_sec, Some(u64::from(tv_usec)))
}

fn bsd_csops(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    ops: u64,
    useraddr: u64,
    usersize: u64,
) -> BsdOutcome {
    // CS_OPS_STATUS (0): report CS_VALID (1).
    if ops == 0 && useraddr != 0 && usersize >= 4 {
        let cs_valid = 1u32;
        if mmu
            .write_int(
                Address::new(space, useraddr),
                u128::from(cs_valid),
                4,
                Endianness::Little,
            )
            .is_err()
        {
            return BsdOutcome::Err(EFAULT);
        }
    }
    BsdOutcome::Ok(0, None)
}

fn bsd_mmap(
    env: &mut DarwinUserEnv,
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    args: &[u64; 6],
) -> BsdOutcome {
    let hint = args[0];
    let len = args[1];
    let prot = args[2];
    let flags = args[3];
    let fd = args[4] as i32;
    let offset = args[5];
    if len == 0 || len > MAX_DARWIN_VM_BYTES || (offset & PAGE_MASK) != 0 {
        return BsdOutcome::Err(EINVAL);
    }
    let fixed = (flags & MAP_FIXED) != 0;
    let is_anon = (flags & MAP_ANON) != 0 || fd == -1;
    let file_backing = if is_anon {
        None
    } else {
        let Some(file) = env.files.get(&fd) else {
            return BsdOutcome::Err(EBADF);
        };
        if !file.readable {
            return BsdOutcome::Err(EACCES);
        }
        Some(Arc::clone(&file.data))
    };
    let perm = prot_to_perm(prot);
    let Some(base) = env.alloc_anonymous_pages(mmu, space, hint, len, perm, fixed) else {
        return BsdOutcome::Err(ENOMEM);
    };
    if let Some(data) = file_backing {
        let start = usize::try_from(offset).unwrap_or(usize::MAX);
        if start < data.len() {
            let take = (len as usize).min(data.len() - start);
            if mmu
                .write_bytes_raw(Address::new(space, base), &data[start..start + take], true)
                .is_err()
            {
                return BsdOutcome::Err(EFAULT);
            }
            mmu.record_code_space_invalidation(space);
        }
    }
    BsdOutcome::Ok(base, None)
}

fn bsd_lseek(env: &mut DarwinUserEnv, fd: i32, offset: i64, whence: u64) -> BsdOutcome {
    if (0..=2).contains(&fd) {
        return BsdOutcome::Err(ESPIPE);
    }
    let Some(file) = env.files.get_mut(&fd) else {
        return BsdOutcome::Err(EBADF);
    };
    let base: i64 = match whence {
        0 => 0,
        1 => file.pos as i64,
        2 => file.data.len() as i64,
        _ => return BsdOutcome::Err(EINVAL),
    };
    match base.checked_add(offset) {
        Some(next) if next >= 0 => {
            file.pos = next as u64;
            BsdOutcome::Ok(file.pos, None)
        }
        _ => BsdOutcome::Err(EINVAL),
    }
}

enum SysctlValue {
    Str(&'static str),
    U32(u32),
    U64(u64),
}

fn write_sysctl_value(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    oldp: u64,
    oldlenp: u64,
    val: SysctlValue,
) -> BsdOutcome {
    let bytes: Vec<u8> = match val {
        SysctlValue::Str(s) => {
            let mut v = s.as_bytes().to_vec();
            v.push(0);
            v
        }
        SysctlValue::U32(n) => n.to_le_bytes().to_vec(),
        SysctlValue::U64(n) => n.to_le_bytes().to_vec(),
    };
    if oldlenp == 0 {
        return BsdOutcome::Err(EINVAL);
    }
    let Ok(cap) = mmu
        .read_int(Address::new(space, oldlenp), 8, Endianness::Little)
        .map(|v| v as usize)
    else {
        return BsdOutcome::Err(EFAULT);
    };
    if mmu
        .write_int(
            Address::new(space, oldlenp),
            u128::from(bytes.len() as u64),
            8,
            Endianness::Little,
        )
        .is_err()
    {
        return BsdOutcome::Err(EFAULT);
    }
    if oldp == 0 {
        return BsdOutcome::Ok(0, None);
    }
    if cap < bytes.len() {
        return BsdOutcome::Err(ENOMEM);
    }
    if mmu.write_bytes(Address::new(space, oldp), &bytes).is_err() {
        return BsdOutcome::Err(EFAULT);
    }
    BsdOutcome::Ok(0, None)
}

fn bsd_sysctl(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    arch: ArchId,
    args: &[u64; 6],
) -> BsdOutcome {
    let name_ptr = args[0];
    let namelen = args[1] as usize;
    let oldp = args[2];
    let oldlenp = args[3];
    if name_ptr == 0 || !(2..=12).contains(&namelen) {
        return BsdOutcome::Err(EINVAL);
    }
    let mut mib = [0i32; 2];
    for (i, slot) in mib.iter_mut().enumerate() {
        let Ok(v) = mmu
            .read_int(
                Address::new(space, name_ptr + (i as u64) * 4),
                4,
                Endianness::Little,
            )
            .map(|x| x as u32 as i32)
        else {
            return BsdOutcome::Err(EFAULT);
        };
        *slot = v;
    }
    let machine = match arch {
        ArchId::Aarch64 => "arm64",
        _ => "x86_64",
    };
    let val = match (mib[0], mib[1]) {
        (CTL_KERN, KERN_OSTYPE) => SysctlValue::Str("Darwin"),
        (CTL_KERN, KERN_OSRELEASE) => SysctlValue::Str("23.0.0"),
        (CTL_KERN, KERN_VERSION) => SysctlValue::Str("Darwin Kernel Version 23.0.0"),
        (CTL_KERN, KERN_HOSTNAME) => SysctlValue::Str("gondeli"),
        (CTL_KERN, KERN_OSVERSION) => SysctlValue::Str("23A344"),
        (CTL_HW, HW_MACHINE) => SysctlValue::Str(machine),
        (CTL_HW, HW_NCPU | HW_AVAILCPU) => SysctlValue::U32(1),
        (CTL_HW, HW_PAGESIZE) => SysctlValue::U32(PAGE_SIZE as u32),
        (CTL_HW, HW_MEMSIZE) => SysctlValue::U64(4 * 1024 * 1024 * 1024),
        _ => return BsdOutcome::Err(ENOENT),
    };
    write_sysctl_value(mmu, space, oldp, oldlenp, val)
}

fn bsd_sysctlbyname(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    arch: ArchId,
    args: &[u64; 6],
) -> BsdOutcome {
    let name_ptr = args[0];
    let oldp = args[2];
    let oldlenp = args[3];
    let Ok(name) = read_guest_path(mmu, space, name_ptr) else {
        return BsdOutcome::Err(EFAULT);
    };
    let machine = match arch {
        ArchId::Aarch64 => "arm64",
        _ => "x86_64",
    };
    let val = match name.as_str() {
        "kern.ostype" => SysctlValue::Str("Darwin"),
        "kern.osrelease" => SysctlValue::Str("23.0.0"),
        "kern.version" => SysctlValue::Str("Darwin Kernel Version 23.0.0"),
        "kern.hostname" => SysctlValue::Str("gondeli"),
        "kern.osversion" => SysctlValue::Str("23A344"),
        "hw.machine" => SysctlValue::Str(machine),
        "hw.ncpu" | "hw.activecpu" | "hw.logicalcpu" | "hw.physicalcpu" => SysctlValue::U32(1),
        "hw.pagesize" => SysctlValue::U32(PAGE_SIZE as u32),
        "hw.memsize" => SysctlValue::U64(4 * 1024 * 1024 * 1024),
        _ => return BsdOutcome::Err(ENOENT),
    };
    write_sysctl_value(mmu, space, oldp, oldlenp, val)
}

struct StatFields {
    ino: u64,
    mode: u16,
    size: u64,
}

fn write_stat64(
    env: &DarwinUserEnv,
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    buf_addr: u64,
    st: StatFields,
) -> BsdOutcome {
    if buf_addr == 0 {
        return BsdOutcome::Err(EFAULT);
    }
    let mut raw = [0u8; DARWIN_STAT64_BYTES];
    // Darwin struct stat64 (arm64 / x86_64):
    // +0: st_dev (i32), +4: st_mode (u16), +6: st_nlink (u16), +8: st_ino (u64),
    // +16: st_uid (u32), +20: st_gid (u32), +96: st_size (i64), +104: st_blocks (i64),
    // +112: st_blksize (i32).
    raw[0..4].copy_from_slice(&1u32.to_le_bytes());
    raw[4..6].copy_from_slice(&st.mode.to_le_bytes());
    let nlink: u16 = if (st.mode & S_IFDIR) == S_IFDIR { 2 } else { 1 };
    raw[6..8].copy_from_slice(&nlink.to_le_bytes());
    raw[8..16].copy_from_slice(&st.ino.to_le_bytes());
    raw[16..20].copy_from_slice(&env.uid.to_le_bytes());
    raw[20..24].copy_from_slice(&env.gid.to_le_bytes());
    raw[96..104].copy_from_slice(&st.size.to_le_bytes());
    let blocks = st.size.div_ceil(512);
    raw[104..112].copy_from_slice(&blocks.to_le_bytes());
    raw[112..116].copy_from_slice(&(PAGE_SIZE as u32).to_le_bytes());
    if mmu
        .write_bytes(Address::new(space, buf_addr), &raw)
        .is_err()
    {
        return BsdOutcome::Err(EFAULT);
    }
    BsdOutcome::Ok(0, None)
}

fn bsd_stat64(
    env: &DarwinUserEnv,
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    path_addr: u64,
    buf_addr: u64,
) -> BsdOutcome {
    let raw = match read_guest_path(mmu, space, path_addr) {
        Ok(p) if !p.is_empty() => p,
        Ok(_) => return BsdOutcome::Err(ENOENT),
        Err(e) => return BsdOutcome::Err(map_hostfs_errno(e)),
    };
    let norm = normalize_guest_path(&if raw.starts_with('/') {
        raw
    } else {
        format!("/{raw}")
    });
    if let Some(data) = env.virtual_files.get(&norm) {
        return write_stat64(
            env,
            mmu,
            space,
            buf_addr,
            StatFields {
                ino: guest_inode(&norm),
                mode: S_IFREG | 0o644,
                size: data.len() as u64,
            },
        );
    }
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(root) = env.host_root.as_ref() {
        return match root.resolve(&norm, true) {
            Ok(n) => {
                let Some(kind) = n.kind else {
                    return BsdOutcome::Err(ENOENT);
                };
                let mode = match kind {
                    HostNodeKind::Dir => S_IFDIR | 0o755,
                    HostNodeKind::File | HostNodeKind::Symlink => S_IFREG | 0o644,
                };
                write_stat64(
                    env,
                    mmu,
                    space,
                    buf_addr,
                    StatFields {
                        ino: guest_inode(&n.guest_path),
                        mode,
                        size: n.len,
                    },
                )
            }
            Err(e) => BsdOutcome::Err(map_hostfs_errno(e)),
        };
    }
    BsdOutcome::Err(ENOENT)
}

fn bsd_fstat64(
    env: &DarwinUserEnv,
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    fd: i32,
    buf_addr: u64,
) -> BsdOutcome {
    if (0..=2).contains(&fd) {
        return write_stat64(
            env,
            mmu,
            space,
            buf_addr,
            StatFields {
                ino: (fd as u64) + 1,
                mode: S_IFCHR | 0o620,
                size: 0,
            },
        );
    }
    let Some(file) = env.files.get(&fd) else {
        return BsdOutcome::Err(EBADF);
    };
    let mode = if file.is_dir {
        S_IFDIR | 0o755
    } else {
        S_IFREG | 0o644
    };
    write_stat64(
        env,
        mmu,
        space,
        buf_addr,
        StatFields {
            ino: guest_inode(&file.guest_path),
            mode,
            size: file.data.len() as u64,
        },
    )
}
