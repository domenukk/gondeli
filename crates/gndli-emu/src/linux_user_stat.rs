// SPDX-License-Identifier: MIT OR Apache-2.0
//! Per-ABI Linux `struct stat` / `struct stat64` / `struct statx` encoders for guest files.
//!
//! Layout offsets follow the Linux UAPI headers for each supported user ABI so dynamically
//! linked guests (`ld.so`, `libc`) observe kernel-identical metadata for confined host files
//! and in-memory guest files. All fields not modelled (timestamps, device numbers) are
//! deterministic.

use gndli_core::{Address, AddressSpaceId, ArchId, Endianness};
use gndli_sleigh::IsaInfo;

use crate::linux_abi_ext::ExtLinuxAbi;
use crate::mem::SoftMmu;

const EFAULT: i64 = -14;

/// `S_IFREG` file-type bits.
pub(crate) const S_IFREG: u32 = 0o100_000;
/// `S_IFDIR` file-type bits.
pub(crate) const S_IFDIR: u32 = 0o040_000;
/// `S_IFLNK` file-type bits (portable, also available on `wasm32` for `CowVfs`).
pub(crate) const S_IFLNK_PORTABLE: u32 = 0o120_000;
/// `S_IFLNK` file-type bits.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const S_IFLNK: u32 = S_IFLNK_PORTABLE;
/// Default permission bits reported for regular files.
pub(crate) const MODE_FILE_PERMS: u32 = 0o755;
/// Default permission bits reported for directories.
pub(crate) const MODE_DIR_PERMS: u32 = 0o755;
/// Default permission bits reported for symbolic links.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const MODE_LINK_PERMS: u32 = 0o777;
/// Reported preferred I/O block size.
pub(crate) const STAT_BLKSIZE: u64 = 4096;
/// `st_blocks` unit size in bytes.
const STAT_BLOCK_UNIT: u64 = 512;
/// Deterministic synthetic device number for all guest files.
pub(crate) const GUEST_FS_DEV: u64 = 0x0801;
/// `statx` mask advertising `STATX_BASIC_STATS`.
const STATX_BASIC_STATS: u64 = 0x0000_07ff;
/// Size of `struct statx`.
const STATX_SIZE: usize = 256;
/// Bits of the minor number in the legacy `dev_t` encoding of [`GUEST_FS_DEV`].
const DEV_MINOR_BITS: u32 = 8;
/// Mask of the minor number in the legacy `dev_t` encoding of [`GUEST_FS_DEV`].
const DEV_MINOR_MASK: u64 = 0xff;
const STATX_MASK: Field = f(0, 4);
const STATX_BLKSIZE: Field = f(4, 4);
const STATX_NLINK: Field = f(16, 4);
const STATX_UID: Field = f(20, 4);
const STATX_GID: Field = f(24, 4);
const STATX_MODE: Field = f(28, 2);
const STATX_INO: Field = f(32, 8);
const STATX_SIZE_FIELD: Field = f(40, 8);
const STATX_BLOCKS: Field = f(48, 8);
const STATX_DEV_MAJOR: Field = f(136, 4);
const STATX_DEV_MINOR: Field = f(140, 4);

/// Normalized file metadata written into guest `stat` structures.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StatInfo {
    pub ino: u64,
    pub mode: u32,
    pub nlink: u64,
    pub uid: u64,
    pub gid: u64,
    pub size: u64,
}

impl StatInfo {
    const fn blocks(&self) -> u64 {
        self.size.div_ceil(STAT_BLOCK_UNIT)
    }
}

/// One field placement inside a guest `stat` structure.
#[derive(Clone, Copy, Debug)]
struct Field {
    off: u64,
    width: usize,
}

const fn f(off: u64, width: usize) -> Field {
    Field { off, width }
}

/// Complete field placement for one `struct stat` flavour.
#[derive(Clone, Copy, Debug)]
struct StatLayout {
    size: usize,
    dev: Field,
    ino: Field,
    mode: Field,
    nlink: Field,
    uid: Field,
    gid: Field,
    size_field: Field,
    blksize: Field,
    blocks: Field,
    ino64: Option<Field>,
}

/// `x86_64` and `ppc64` `struct stat` (144 bytes).
const LAYOUT_X86_64: StatLayout = StatLayout {
    size: 144,
    dev: f(0, 8),
    ino: f(8, 8),
    nlink: f(16, 8),
    mode: f(24, 4),
    uid: f(28, 4),
    gid: f(32, 4),
    size_field: f(48, 8),
    blksize: f(56, 8),
    blocks: f(64, 8),
    ino64: None,
};

/// asm-generic `struct stat` (`aarch64`, `riscv64`, `loongarch64`; 128 bytes).
const LAYOUT_GENERIC64: StatLayout = StatLayout {
    size: 128,
    dev: f(0, 8),
    ino: f(8, 8),
    mode: f(16, 4),
    nlink: f(20, 4),
    uid: f(24, 4),
    gid: f(28, 4),
    size_field: f(48, 8),
    blksize: f(56, 4),
    blocks: f(64, 8),
    ino64: None,
};

/// ARM EABI `struct stat64` (104 bytes, 8-byte aligned `long long`).
const LAYOUT_ARM_STAT64: StatLayout = StatLayout {
    size: 104,
    dev: f(0, 8),
    ino: f(12, 4),
    mode: f(16, 4),
    nlink: f(20, 4),
    uid: f(24, 4),
    gid: f(28, 4),
    size_field: f(48, 8),
    blksize: f(56, 4),
    blocks: f(64, 8),
    ino64: Some(f(96, 8)),
};

/// i386 packed `struct stat64` (96 bytes).
const LAYOUT_I386_STAT64: StatLayout = StatLayout {
    size: 96,
    dev: f(0, 8),
    ino: f(12, 4),
    mode: f(16, 4),
    nlink: f(20, 4),
    uid: f(24, 4),
    gid: f(28, 4),
    size_field: f(44, 8),
    blksize: f(52, 4),
    blocks: f(56, 8),
    ino64: Some(f(88, 8)),
};

/// Legacy 32-bit `struct stat` shared by ARM and i386 (64 bytes, 16-bit ids).
const LAYOUT_OLD32: StatLayout = StatLayout {
    size: 64,
    dev: f(0, 4),
    ino: f(4, 4),
    mode: f(8, 2),
    nlink: f(10, 2),
    uid: f(12, 2),
    gid: f(14, 2),
    size_field: f(20, 4),
    blksize: f(24, 4),
    blocks: f(28, 4),
    ino64: None,
};

/// MIPS N64 `struct stat` and O32 `struct stat64` (identical offsets, 104 bytes).
const LAYOUT_MIPS64: StatLayout = StatLayout {
    size: 104,
    dev: f(0, 4),
    ino: f(16, 8),
    mode: f(24, 4),
    nlink: f(28, 4),
    uid: f(32, 4),
    gid: f(36, 4),
    size_field: f(56, 8),
    blksize: f(88, 4),
    blocks: f(96, 8),
    ino64: None,
};

/// MIPS O32 legacy `struct stat` (144 bytes).
const LAYOUT_MIPS_O32_OLD: StatLayout = StatLayout {
    size: 144,
    dev: f(0, 4),
    ino: f(16, 4),
    mode: f(20, 4),
    nlink: f(24, 4),
    uid: f(28, 4),
    gid: f(32, 4),
    size_field: f(48, 4),
    blksize: f(80, 4),
    blocks: f(84, 4),
    ino64: None,
};

fn layout_for(isa: &IsaInfo, is_stat64: bool) -> StatLayout {
    if let Some(ext) = ExtLinuxAbi::detect(isa) {
        return match ext {
            ExtLinuxAbi::I386 if is_stat64 => LAYOUT_I386_STAT64,
            ExtLinuxAbi::I386 => LAYOUT_OLD32,
            ExtLinuxAbi::MipsO32 if !is_stat64 => LAYOUT_MIPS_O32_OLD,
            ExtLinuxAbi::MipsO32 | ExtLinuxAbi::MipsN64 => LAYOUT_MIPS64,
            ExtLinuxAbi::Ppc64 => LAYOUT_X86_64,
            ExtLinuxAbi::LoongArch64 => LAYOUT_GENERIC64,
        };
    }
    match isa.arch {
        ArchId::X86_64 => LAYOUT_X86_64,
        ArchId::Arm | ArchId::Thumb if is_stat64 => LAYOUT_ARM_STAT64,
        ArchId::Arm | ArchId::Thumb => LAYOUT_OLD32,
        _ => LAYOUT_GENERIC64,
    }
}

fn put(buf: &mut [u8], field: Field, val: u64, endian: Endianness) {
    let Ok(start) = usize::try_from(field.off) else {
        return;
    };
    let Some(dst) = buf.get_mut(start..start + field.width) else {
        return;
    };
    let full = match endian {
        Endianness::Little => val.to_le_bytes(),
        Endianness::Big => val.to_be_bytes(),
    };
    match endian {
        Endianness::Little => dst.copy_from_slice(&full[..field.width]),
        Endianness::Big => dst.copy_from_slice(&full[full.len() - field.width..]),
    }
}

/// Encode `info` as the ISA's `struct stat` (or `struct stat64` when `is_stat64`) at `addr`.
pub(crate) fn write_guest_stat(
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    addr: u64,
    info: &StatInfo,
    is_stat64: bool,
) -> i64 {
    let layout = layout_for(isa, is_stat64);
    let endian = isa.endian;
    let mut buf = vec![0u8; layout.size];
    put(&mut buf, layout.dev, GUEST_FS_DEV, endian);
    put(&mut buf, layout.ino, info.ino, endian);
    put(&mut buf, layout.mode, u64::from(info.mode), endian);
    put(&mut buf, layout.nlink, info.nlink, endian);
    put(&mut buf, layout.uid, info.uid, endian);
    put(&mut buf, layout.gid, info.gid, endian);
    put(&mut buf, layout.size_field, info.size, endian);
    put(&mut buf, layout.blksize, STAT_BLKSIZE, endian);
    put(&mut buf, layout.blocks, info.blocks(), endian);
    if let Some(ino64) = layout.ino64 {
        put(&mut buf, ino64, info.ino, endian);
    }
    write_buf(mmu, isa.default_space, addr, &buf)
}

/// Encode `info` as an architecture-independent `struct statx` at `addr`.
pub(crate) fn write_guest_statx(
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    addr: u64,
    info: &StatInfo,
) -> i64 {
    let endian = isa.endian;
    let mut buf = vec![0u8; STATX_SIZE];
    put(&mut buf, STATX_MASK, STATX_BASIC_STATS, endian);
    put(&mut buf, STATX_BLKSIZE, STAT_BLKSIZE, endian);
    put(&mut buf, STATX_NLINK, info.nlink, endian);
    put(&mut buf, STATX_UID, info.uid, endian);
    put(&mut buf, STATX_GID, info.gid, endian);
    put(&mut buf, STATX_MODE, u64::from(info.mode), endian);
    put(&mut buf, STATX_INO, info.ino, endian);
    put(&mut buf, STATX_SIZE_FIELD, info.size, endian);
    put(&mut buf, STATX_BLOCKS, info.blocks(), endian);
    put(
        &mut buf,
        STATX_DEV_MAJOR,
        GUEST_FS_DEV >> DEV_MINOR_BITS,
        endian,
    );
    put(
        &mut buf,
        STATX_DEV_MINOR,
        GUEST_FS_DEV & DEV_MINOR_MASK,
        endian,
    );
    write_buf(mmu, isa.default_space, addr, &buf)
}

fn write_buf(mmu: &mut SoftMmu, space: AddressSpaceId, addr: u64, buf: &[u8]) -> i64 {
    if mmu.write_bytes(Address::new(space, addr), buf).is_err() {
        EFAULT
    } else {
        0
    }
}

/// Deterministic inode number derived from a normalized guest path.
pub(crate) fn guest_inode(guest_path: &str) -> u64 {
    let digest = blake3::hash(guest_path.as_bytes());
    let mut raw = [0u8; 8];
    raw.copy_from_slice(&digest.as_bytes()[..8]);
    u64::from_le_bytes(raw) | 1
}
