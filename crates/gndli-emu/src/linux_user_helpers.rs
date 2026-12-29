//! Auxiliary Linux syscall helpers (`stat`, `statx`, `poll`/`ppoll`, `ugetrlimit`,
//! `riscv_hwprobe`) and `auxv` constants for [`crate::linux_user`].

use gndli_core::{Address, AddressSpaceId, ArchId, Endianness};

use crate::mem::SoftMmu;

const EBADF: i64 = -9;
const ENOMEM: i64 = -12;
const EFAULT: i64 = -14;
pub(crate) const ENODEV: i64 = -19;
const EINVAL: i64 = -22;
const ENOENT: i64 = -2;
const ENOSYS: i64 = -38;

const MAX_COMMIT_MMAP: u64 = 256 * 1024 * 1024;
/// Maximum page-aligned skips the anonymous `mmap` cursor takes past occupied ranges.
const MAX_MMAP_CURSOR_PROBES: usize = 4096;

const AT_EMPTY_PATH: u64 = 0x1000;
const POLLIN: u16 = 0x0001;
const POLLOUT: u16 = 0x0004;
const POLLNVAL: u16 = 0x0020;
const S_IFCHR_MODE: u128 = 0o020_620;
const STATX_BASIC_STATS: u32 = 0x0000_07ff;
const RISCV_HWPROBE_KEY_BASE_BEHAVIOR: i64 = 3;
const RISCV_HWPROBE_KEY_IMA_EXT_0: i64 = 4;
const RISCV_HWPROBE_KEY_ZICBOZ_BLOCK_SIZE: i64 = 6;
const RISCV_HWPROBE_IMA_C: u64 = 1 << 1;
const RISCV_HWPROBE_IMA_V: u64 = 1 << 2;
const RISCV_HWPROBE_EXT_ZBA: u64 = 1 << 3;
const RISCV_HWPROBE_EXT_ZBB: u64 = 1 << 4;
const RISCV_HWPROBE_EXT_ZBS: u64 = 1 << 5;
const RISCV_HWPROBE_EXT_ZICBOZ: u64 = 1 << 6;
const RISCV_HWPROBE_EXT_ZICOND: u64 = 1 << 35;
const RISCV_HWPROBE_EXT_ZCB: u64 = 1 << 44;
const RISCV_HWPROBE_MODELED_EXT_0: u64 = RISCV_HWPROBE_IMA_C
    | RISCV_HWPROBE_IMA_V
    | RISCV_HWPROBE_EXT_ZBA
    | RISCV_HWPROBE_EXT_ZBB
    | RISCV_HWPROBE_EXT_ZBS
    | RISCV_HWPROBE_EXT_ZICBOZ
    | RISCV_HWPROBE_EXT_ZICOND
    | RISCV_HWPROBE_EXT_ZCB;
const RISCV_ZICBOZ_BLOCK_BYTES: u64 = 64;

/// Write an architecture-sized `struct stat` (or 32-bit `struct stat64` when `is_stat64`)
/// representing a character device (`S_IFCHR | 0o620`) for `fd in 0..=2`.
pub(crate) fn write_stdio_stat(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    arch: ArchId,
    endian: Endianness,
    fd: i32,
    stat_buf: u64,
    is_stat64: bool,
) -> i64 {
    if !(0..=2).contains(&fd) {
        return EBADF;
    }
    let (size, mode_off, mode_len, blksize_off): (usize, u64, usize, Option<u64>) = match arch {
        ArchId::X86_64 => (144, 24, 4, Some(56)),
        ArchId::Aarch64 | ArchId::Riscv64 => (128, 16, 4, Some(56)),
        ArchId::Arm | ArchId::Thumb if is_stat64 => (104, 16, 4, Some(56)),
        // Linux ARM EABI `sys_newfstat` `struct stat` (64 bytes, `u16 st_mode` at offset 8).
        ArchId::Arm | ArchId::Thumb => (64, 8, 2, None),
        _ => (128, 16, 4, Some(56)),
    };
    let zeros = [0u8; 144];
    if mmu
        .write_bytes(Address::new(space, stat_buf), &zeros[..size])
        .is_err()
    {
        return EFAULT;
    }
    if mmu
        .write_int(
            Address::new(space, stat_buf + mode_off),
            S_IFCHR_MODE,
            mode_len,
            endian,
        )
        .is_err()
    {
        return EFAULT;
    }
    if let Some(boff) = blksize_off
        && mmu
            .write_int(Address::new(space, stat_buf + boff), 4096, 4, endian)
            .is_err()
    {
        return EFAULT;
    }
    0
}

/// Handle `newfstatat` / `fstatat64` (supports `AT_EMPTY_PATH` on `fd in 0..=2`).
pub(crate) fn handle_newfstatat(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    arch: ArchId,
    endian: Endianness,
    args: &[u64; 6],
    is_stat64: bool,
) -> i64 {
    let dirfd = args[0] as i32;
    let pathname = args[1];
    let stat_buf = args[2];
    let flags = args[3];
    if (flags & AT_EMPTY_PATH) != 0 && is_empty_cstr(mmu, space, pathname) {
        return write_stdio_stat(mmu, space, arch, endian, dirfd, stat_buf, is_stat64);
    }
    ENOENT
}

/// Handle `statx(dirfd, pathname, flags, mask, statxbuf)` for `fd in 0..=2`.
pub(crate) fn handle_statx(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    endian: Endianness,
    args: &[u64; 6],
) -> i64 {
    let dirfd = args[0] as i32;
    let pathname = args[1];
    let flags = args[2];
    let statxbuf = args[4];
    if (flags & AT_EMPTY_PATH) == 0 || !is_empty_cstr(mmu, space, pathname) {
        return ENOENT;
    }
    if !(0..=2).contains(&dirfd) {
        return ENOSYS;
    }
    let zeros = [0u8; 256];
    if mmu
        .write_bytes(Address::new(space, statxbuf), &zeros)
        .is_err()
    {
        return EFAULT;
    }
    let ok_mask = mmu.write_int(
        Address::new(space, statxbuf),
        u128::from(STATX_BASIC_STATS),
        4,
        endian,
    );
    let ok_blk = mmu.write_int(Address::new(space, statxbuf + 4), 4096, 4, endian);
    let ok_mode = mmu.write_int(Address::new(space, statxbuf + 28), S_IFCHR_MODE, 2, endian);
    if ok_mask.is_ok() && ok_blk.is_ok() && ok_mode.is_ok() {
        0
    } else {
        EFAULT
    }
}

/// Handle `poll` / `ppoll`: report `events & (POLLIN|POLLOUT)` for `fd in 0..=2`,
/// `0` for `fd < 0`, and `POLLNVAL` for other descriptors.
pub(crate) fn handle_poll(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    endian: Endianness,
    fds_addr: u64,
    nfds: u64,
) -> i64 {
    let count = nfds.min(1024);
    let mut ready = 0i64;
    for i in 0..count {
        let entry = fds_addr.wrapping_add(i * 8);
        let Ok(fd_raw) = mmu.read_int(Address::new(space, entry), 4, endian) else {
            return EFAULT;
        };
        let Ok(ev_raw) = mmu.read_int(Address::new(space, entry + 4), 2, endian) else {
            return EFAULT;
        };
        let fd = fd_raw as i32;
        let events = ev_raw as u16;
        let revents = if (0..=2).contains(&fd) {
            events & (POLLIN | POLLOUT)
        } else if fd < 0 {
            0
        } else {
            POLLNVAL
        };
        if mmu
            .write_int(
                Address::new(space, entry + 6),
                u128::from(revents),
                2,
                endian,
            )
            .is_err()
        {
            return EFAULT;
        }
        if revents != 0 {
            ready += 1;
        }
    }
    ready
}

/// Default soft resource limit reported by `getrlimit`/`ugetrlimit` (8 MiB stack).
const DEFAULT_SOFT_RLIMIT: u128 = 8 * 1024 * 1024;

/// Handle `ugetrlimit`/`getrlimit(resource, rlim)` for a `struct rlimit` of two `word`-byte
/// fields: writes an `8 MiB` soft limit and `rlim_infinity` as the hard limit.
pub(crate) fn handle_ugetrlimit(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    endian: Endianness,
    rlim_addr: u64,
    word: usize,
    rlim_infinity: u64,
) -> i64 {
    if rlim_addr == 0 {
        return EFAULT;
    }
    let ok1 = mmu.write_int(
        Address::new(space, rlim_addr),
        DEFAULT_SOFT_RLIMIT,
        word,
        endian,
    );
    let ok2 = mmu.write_int(
        Address::new(space, rlim_addr.wrapping_add(word as u64)),
        u128::from(rlim_infinity),
        word,
        endian,
    );
    if ok1.is_ok() && ok2.is_ok() {
        0
    } else {
        EFAULT
    }
}

/// Handle `riscv_hwprobe(pairs, pair_count, cpusetsize, cpus, flags)`.
pub(crate) fn handle_riscv_hwprobe(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    endian: Endianness,
    pairs_addr: u64,
    pair_count: u64,
) -> i64 {
    let count = pair_count.min(256);
    for i in 0..count {
        let entry = pairs_addr.wrapping_add(i * 16);
        let Ok(key_raw) = mmu.read_int(Address::new(space, entry), 8, endian) else {
            return EFAULT;
        };
        let key = key_raw as i64;
        let (out_key, out_val): (i64, u64) = match key {
            RISCV_HWPROBE_KEY_BASE_BEHAVIOR => (key, 1), // RISCV_HWPROBE_BASE_BEHAVIOR_IMA
            RISCV_HWPROBE_KEY_IMA_EXT_0 => (key, RISCV_HWPROBE_MODELED_EXT_0),
            RISCV_HWPROBE_KEY_ZICBOZ_BLOCK_SIZE => (key, RISCV_ZICBOZ_BLOCK_BYTES),
            _ => (-1, 0),
        };
        let ok1 = mmu.write_int(
            Address::new(space, entry),
            u128::from(out_key as u64),
            8,
            endian,
        );
        let ok2 = mmu.write_int(
            Address::new(space, entry + 8),
            u128::from(out_val),
            8,
            endian,
        );
        if ok1.is_err() || ok2.is_err() {
            return EFAULT;
        }
    }
    0
}

fn is_empty_cstr(mmu: &mut SoftMmu, space: AddressSpaceId, addr: u64) -> bool {
    if addr == 0 {
        return true;
    }
    let mut b = [1u8; 1];
    mmu.read_bytes(Address::new(space, addr), &mut b).is_ok() && b[0] == 0
}

/// Handle `fcntl(fd, cmd, arg)` (`F_GETFL=3` reports `O_WRONLY` for stdout/stderr, `O_RDONLY`
/// for stdin; `F_GETFD`/`F_SETFD`/`F_SETFL` return `0`).
pub(crate) const fn handle_fcntl(fd: i32, cmd: u64) -> i64 {
    if fd < 0 {
        return EBADF;
    }
    match cmd {
        3 if fd == 1 || fd == 2 => 1, // O_WRONLY
        _ => 0,
    }
}

/// Handle `mmap` / `mmap2` with lazy `PROT_NONE` virtual reservations (up to 1 TiB on 64-bit).
///
/// Rejects file-backed mappings (missing `MAP_ANONYMOUS`) fail-closed, verifies non-`MAP_FIXED`
/// hints do not overlap existing committed `SoftMmu` pages, and avoids colliding with the
/// default 32-bit stack region.
// HYGIENE: mirrors Linux mmap syscall ABI alongside allocator cursors and reservation set
#[expect(clippy::too_many_arguments)]
pub(crate) fn handle_mmap(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    addr_bits: u32,
    hint: u64,
    raw_len: u64,
    prot: u64,
    flags: u64,
    fd: u64,
    _offset: u64,
    mmap_next: &mut u64,
    mmap_high_next: &mut u64,
    reserved: &mut crate::linux_user_threads::ReservationSet,
) -> i64 {
    use crate::linux_user::DEFAULT_STACK_TOP;
    use crate::linux_user_threads::{HIGH_MMAP_LIMIT_64, MAX_PROT_NONE_RESERVATION};
    use crate::mem::{PAGE_MASK, PAGE_SIZE, PagePerm};

    const MAP_FIXED: u64 = 0x10;
    const MAP_ANONYMOUS: u64 = 0x20;
    if raw_len == 0 {
        return EINVAL;
    }
    if (flags & MAP_ANONYMOUS) == 0 {
        let fd_i32 = fd as i32;
        return if fd_i32 < 0 { EBADF } else { ENODEV };
    }
    let page = PAGE_SIZE as u64;
    let Some(len) = align_up_checked(raw_len, page) else {
        return ENOMEM;
    };
    let map_fixed = (flags & MAP_FIXED) != 0;
    let is_prot_none = (prot & 7) == 0;
    let is_64 = addr_bits >= 64;
    let max_len = if is_prot_none && is_64 {
        MAX_PROT_NONE_RESERVATION
    } else {
        MAX_COMMIT_MMAP
    };
    if len > max_len {
        return ENOMEM;
    }
    let align = if is_64 && len >= 2 * 1024 * 1024 {
        2 * 1024 * 1024
    } else {
        page
    };
    let stack_guard_lo = DEFAULT_STACK_TOP.saturating_sub(16 * 1024 * 1024);
    let stack_guard_hi = DEFAULT_STACK_TOP.saturating_add(1024 * 1024);
    let range_free =
        |b: u64, e: u64, mmu: &SoftMmu, res: &crate::linux_user_threads::ReservationSet| {
            !res.overlaps(b, e) && !mmu.has_any_mapped_in_range(space, b, e)
        };
    let base = if map_fixed {
        if hint == 0 || (hint & PAGE_MASK) != 0 {
            return EINVAL;
        }
        hint
    } else if is_64
        && hint >= 0x0001_0000_0000
        && hint
            .checked_add(len)
            .is_some_and(|e| e <= HIGH_MMAP_LIMIT_64 && range_free(hint, e, mmu, reserved))
        && (hint & PAGE_MASK) == 0
    {
        hint
    } else if is_64 && (is_prot_none || mmap_next.saturating_add(len) >= stack_guard_lo) {
        let Some(b) = align_up_checked(*mmap_high_next, align) else {
            return ENOMEM;
        };
        let Some(e) = b.checked_add(len) else {
            return ENOMEM;
        };
        if e > HIGH_MMAP_LIMIT_64 {
            return ENOMEM;
        }
        *mmap_high_next = e;
        b
    } else {
        let Some(mut b) = align_up_checked(*mmap_next, page) else {
            return ENOMEM;
        };
        let Some(mut e) = b.checked_add(len) else {
            return ENOMEM;
        };
        if !is_64 && b < stack_guard_hi && e > stack_guard_lo {
            let Some(jumped) = align_up_checked(stack_guard_hi, page) else {
                return ENOMEM;
            };
            let Some(je) = jumped.checked_add(len) else {
                return ENOMEM;
            };
            b = jumped;
            e = je;
        }
        // Never hand out pages that already back an image or an earlier fixed mapping.
        let mut probes = 0usize;
        while !range_free(b, e, mmu, reserved) {
            probes += 1;
            let Some(nb) = align_up_checked(e, page) else {
                return ENOMEM;
            };
            let Some(ne) = nb.checked_add(len) else {
                return ENOMEM;
            };
            if probes > MAX_MMAP_CURSOR_PROBES {
                return ENOMEM;
            }
            b = nb;
            e = ne;
        }
        if !is_64 && e > 0xf000_0000 {
            return ENOMEM;
        }
        *mmap_next = e;
        b
    };
    let Some(end) = base.checked_add(len) else {
        return ENOMEM;
    };
    if is_prot_none {
        let (_prev_res, unres) = reserved.subtract(base, end);
        if map_fixed {
            for (lo, hi) in unres {
                let span = hi - lo;
                if span <= MAX_COMMIT_MMAP
                    && mmu.unmap_range(Address::new(space, lo), span).is_err()
                {
                    return ENOMEM;
                }
            }
        }
        reserved.insert(base, end);
        return base as i64;
    }
    let (_was_res, _other) = reserved.subtract(base, end);
    let mut bits = PagePerm::MAP.bits() | PagePerm::INIT.bits();
    if (prot & 1) != 0 {
        bits |= PagePerm::READ.bits();
    }
    if (prot & 2) != 0 {
        bits |= PagePerm::WRITE.bits();
    }
    if (prot & 4) != 0 {
        bits |= PagePerm::EXEC.bits();
    }
    let perm = PagePerm::from_bits_retain(bits);
    match mmu.map_range(Address::new(space, base), len, perm) {
        Ok(()) => base as i64,
        Err(_err) => ENOMEM,
    }
}

/// Handle `munmap(base, len)` without spinning over unmaterialized `PROT_NONE` reservations.
pub(crate) fn handle_munmap(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    base: u64,
    raw_len: u64,
    reserved: &mut crate::linux_user_threads::ReservationSet,
) -> i64 {
    use crate::mem::PAGE_SIZE;
    let Some(len) = align_up_checked(raw_len, PAGE_SIZE as u64) else {
        return EINVAL;
    };
    if len == 0 {
        return 0;
    }
    let Some(end) = base.checked_add(len) else {
        return EINVAL;
    };
    let (_dropped_res, mapped_parts) = reserved.subtract(base, end);
    for (lo, hi) in mapped_parts {
        let span = hi - lo;
        if span <= MAX_COMMIT_MMAP {
            if mmu.unmap_range(Address::new(space, lo), span).is_err() {
                return EINVAL;
            }
        } else {
            for pfn in mmu.mapped_pfns_in_range(space, lo, hi) {
                let p_start = (pfn << crate::mem::PAGE_SHIFT).max(lo);
                let p_end = (pfn << crate::mem::PAGE_SHIFT)
                    .saturating_add(PAGE_SIZE as u64)
                    .min(hi);
                if p_end > p_start
                    && mmu
                        .unmap_range(Address::new(space, p_start), p_end - p_start)
                        .is_err()
                {
                    return EINVAL;
                }
            }
        }
    }
    0
}

/// Handle `mprotect(base, len, prot)`, materializing previously reserved `PROT_NONE` subranges.
pub(crate) fn handle_mprotect(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    base: u64,
    raw_len: u64,
    prot: u64,
    reserved: &mut crate::linux_user_threads::ReservationSet,
) -> i64 {
    use crate::mem::{PAGE_SIZE, PagePerm};
    let Some(len) = align_up_checked(raw_len, PAGE_SIZE as u64) else {
        return EINVAL;
    };
    if len == 0 {
        return 0;
    }
    let Some(end) = base.checked_add(len) else {
        return EINVAL;
    };
    let is_prot_none = (prot & 7) == 0;
    if is_prot_none {
        let (_already, mapped_parts) = reserved.subtract(base, end);
        for (lo, hi) in mapped_parts {
            let span = hi - lo;
            if span <= MAX_COMMIT_MMAP
                && mmu
                    .protect_range(Address::new(space, lo), span, PagePerm::empty())
                    .is_err()
            {
                return EINVAL;
            }
        }
        if len > MAX_COMMIT_MMAP {
            reserved.insert(base, end);
        }
        return 0;
    }
    let mut bits = PagePerm::MAP.bits();
    if (prot & 1) != 0 {
        bits |= PagePerm::READ.bits();
    }
    if (prot & 2) != 0 {
        bits |= PagePerm::WRITE.bits();
    }
    if (prot & 4) != 0 {
        bits |= PagePerm::EXEC.bits();
    }
    let perm = PagePerm::from_bits_retain(bits);
    let (res_parts, mapped_parts) = reserved.subtract(base, end);
    for (lo, hi) in res_parts {
        let span = hi - lo;
        if span > MAX_COMMIT_MMAP
            || mmu
                .map_range(Address::new(space, lo), span, perm | PagePerm::INIT)
                .is_err()
        {
            return ENOMEM;
        }
    }
    for (lo, hi) in mapped_parts {
        let span = hi - lo;
        if span <= MAX_COMMIT_MMAP
            && mmu
                .protect_range(Address::new(space, lo), span, perm)
                .is_err()
        {
            return EINVAL;
        }
    }
    0
}

#[inline]
const fn align_up_checked(val: u64, align: u64) -> Option<u64> {
    if align <= 1 {
        return Some(val);
    }
    let rem = val % align;
    if rem == 0 {
        Some(val)
    } else {
        val.checked_add(align - rem)
    }
}

/// Normalize a raw architecture-specific Linux syscall number into [`crate::linux_user::SysOp`].
pub(crate) const fn decode_syscall_num(arch: ArchId, num: u64) -> crate::linux_user::SysOp {
    use crate::linux_user::SysOp;
    match arch {
        ArchId::X86_64 => match num {
            0 => SysOp::Read,
            1 => SysOp::Write,
            2 => SysOp::Open,
            3 => SysOp::Close,
            4 => SysOp::Stat,
            5 => SysOp::Fstat,
            6 => SysOp::Lstat,
            7 => SysOp::Poll,
            8 => SysOp::Lseek,
            9 => SysOp::Mmap,
            10 => SysOp::Mprotect,
            11 => SysOp::Munmap,
            12 => SysOp::Brk,
            13 => SysOp::RtSigaction,
            14 => SysOp::RtSigprocmask,
            15 => SysOp::RtSigreturn,
            16 => SysOp::Ioctl,
            17 => SysOp::Pread64,
            20 => SysOp::Writev,
            21 => SysOp::Access,
            22 => SysOp::Pipe,
            24 => SysOp::SchedYield,
            28 => SysOp::Madvise,
            32 => SysOp::Dup,
            35 => SysOp::Nanosleep,
            39 => SysOp::Getpid,
            56 => SysOp::Clone,
            57 => SysOp::Fork,
            58 => SysOp::Vfork,
            59 => SysOp::Execve,
            60 => SysOp::Exit,
            61 => SysOp::Wait4,
            63 => SysOp::Uname,
            72 => SysOp::Fcntl,
            79 => SysOp::Getcwd,
            89 => SysOp::Readlink,
            102 => SysOp::Getuid,
            104 => SysOp::Getgid,
            107 => SysOp::Geteuid,
            108 => SysOp::Getegid,
            110 => SysOp::Getppid,
            131 => SysOp::Sigaltstack,
            157 => SysOp::Prctl,
            158 => SysOp::ArchPrctl,
            186 => SysOp::Gettid,
            202 => SysOp::Futex,
            204 => SysOp::SchedGetaffinity,
            217 => SysOp::Getdents64,
            218 => SysOp::SetTidAddress,
            228 => SysOp::ClockGettime,
            230 => SysOp::Nanosleep,
            231 => SysOp::ExitGroup,
            232 => SysOp::EpollWait,
            233 => SysOp::EpollCtl,
            234 => SysOp::Tgkill,
            257 => SysOp::Openat,
            262 => SysOp::Newfstatat,
            267 => SysOp::Readlinkat,
            269 => SysOp::Faccessat,
            271 => SysOp::Ppoll,
            273 => SysOp::SetRobustList,
            281 => SysOp::EpollWait,
            291 => SysOp::EpollCreate1,
            292 => SysOp::Dup3,
            293 => SysOp::Pipe2,
            302 => SysOp::Prlimit64,
            318 => SysOp::Getrandom,
            332 => SysOp::Statx,
            334 => SysOp::Rseq,
            439 => SysOp::Faccessat2,
            _ => SysOp::Unknown,
        },
        ArchId::Aarch64 | ArchId::Riscv64 => match num {
            17 => SysOp::Getcwd,
            20 => SysOp::EpollCreate1,
            21 => SysOp::EpollCtl,
            22 => SysOp::EpollWait,
            23 => SysOp::Dup,
            24 => SysOp::Dup3,
            25 => SysOp::Fcntl,
            29 => SysOp::Ioctl,
            48 => SysOp::Faccessat,
            56 => SysOp::Openat,
            57 => SysOp::Close,
            59 => SysOp::Pipe2,
            61 => SysOp::Getdents64,
            62 => SysOp::Lseek,
            63 => SysOp::Read,
            64 => SysOp::Write,
            66 => SysOp::Writev,
            67 => SysOp::Pread64,
            73 => SysOp::Ppoll,
            78 => SysOp::Readlinkat,
            79 => SysOp::Newfstatat,
            80 => SysOp::Fstat,
            93 => SysOp::Exit,
            94 => SysOp::ExitGroup,
            96 => SysOp::SetTidAddress,
            98 => SysOp::Futex,
            99 => SysOp::SetRobustList,
            101 => SysOp::Nanosleep,
            113 => SysOp::ClockGettime,
            115 => SysOp::Nanosleep,
            123 => SysOp::SchedGetaffinity,
            124 => SysOp::SchedYield,
            131 => SysOp::Tgkill,
            132 => SysOp::Sigaltstack,
            134 => SysOp::RtSigaction,
            135 => SysOp::RtSigprocmask,
            139 => SysOp::RtSigreturn,
            160 => SysOp::Uname,
            167 => SysOp::Prctl,
            172 => SysOp::Getpid,
            173 => SysOp::Getppid,
            174 => SysOp::Getuid,
            175 => SysOp::Geteuid,
            176 => SysOp::Getgid,
            177 => SysOp::Getegid,
            178 => SysOp::Gettid,
            214 => SysOp::Brk,
            215 => SysOp::Munmap,
            220 => SysOp::Clone,
            221 => SysOp::Execve,
            222 => SysOp::Mmap,
            226 => SysOp::Mprotect,
            233 => SysOp::Madvise,
            258 if matches!(arch, ArchId::Riscv64) => SysOp::RiscvHwprobe,
            260 => SysOp::Wait4,
            261 => SysOp::Prlimit64,
            278 => SysOp::Getrandom,
            291 => SysOp::Statx,
            293 => SysOp::Rseq,
            439 => SysOp::Faccessat2,
            _ => SysOp::Unknown,
        },
        ArchId::Arm | ArchId::Thumb => match num {
            1 => SysOp::Exit,
            2 => SysOp::Fork,
            3 => SysOp::Read,
            4 => SysOp::Write,
            5 => SysOp::Open,
            6 => SysOp::Close,
            11 => SysOp::Execve,
            19 => SysOp::Lseek,
            20 => SysOp::Getpid,
            24 | 199 => SysOp::Getuid,
            33 => SysOp::Access,
            41 => SysOp::Dup,
            42 => SysOp::Pipe,
            45 => SysOp::Brk,
            47 | 200 => SysOp::Getgid,
            49 | 201 => SysOp::Geteuid,
            50 | 202 => SysOp::Getegid,
            54 => SysOp::Ioctl,
            55 | 221 => SysOp::Fcntl,
            64 => SysOp::Getppid,
            85 => SysOp::Readlink,
            91 => SysOp::Munmap,
            106 => SysOp::Stat,
            107 => SysOp::Lstat,
            108 => SysOp::Fstat,
            114 => SysOp::Wait4,
            120 => SysOp::Clone,
            122 => SysOp::Uname,
            125 => SysOp::Mprotect,
            140 => SysOp::Llseek,
            146 => SysOp::Writev,
            158 => SysOp::SchedYield,
            162 => SysOp::Nanosleep,
            168 => SysOp::Poll,
            172 => SysOp::Prctl,
            173 => SysOp::RtSigreturn,
            174 => SysOp::RtSigaction,
            175 => SysOp::RtSigprocmask,
            180 => SysOp::Pread64,
            183 => SysOp::Getcwd,
            186 => SysOp::Sigaltstack,
            190 => SysOp::Vfork,
            191 => SysOp::Ugetrlimit,
            192 => SysOp::Mmap2,
            195 => SysOp::Stat64,
            196 => SysOp::Lstat64,
            197 => SysOp::Fstat64,
            217 => SysOp::Getdents64,
            220 => SysOp::Madvise,
            224 => SysOp::Gettid,
            240 => SysOp::Futex,
            242 => SysOp::SchedGetaffinity,
            248 => SysOp::ExitGroup,
            251 => SysOp::EpollCtl,
            252 => SysOp::EpollWait,
            256 => SysOp::SetTidAddress,
            263 => SysOp::ClockGettime,
            265 => SysOp::Nanosleep,
            268 => SysOp::Tgkill,
            322 => SysOp::Openat,
            327 => SysOp::Fstatat64,
            332 => SysOp::Readlinkat,
            334 => SysOp::Faccessat,
            336 => SysOp::Ppoll,
            338 => SysOp::SetRobustList,
            346 => SysOp::EpollWait,
            357 => SysOp::EpollCreate1,
            358 => SysOp::Dup3,
            359 => SysOp::Pipe2,
            369 => SysOp::Prlimit64,
            384 => SysOp::Getrandom,
            397 => SysOp::Statx,
            398 => SysOp::Rseq,
            403 => SysOp::ClockGettime64,
            407 => SysOp::Nanosleep,
            422 => SysOp::Futex,
            439 => SysOp::Faccessat2,
            0x000f_0002 => SysOp::Cacheflush,
            0x000f_0005 => SysOp::ArmSetTls,
            _ => SysOp::Unknown,
        },
        _ => SysOp::Unknown,
    }
}
