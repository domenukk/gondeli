// SPDX-License-Identifier: MIT OR Apache-2.0
//! `open`/`openat` path-opening, `CowVfs` copy-up/create, and ABI-specific `O_*` flag decoding
//! for [`LinuxUserEnv`].

use std::sync::Arc;

use gndli_core::ArchId;
use gndli_sleigh::IsaInfo;

use crate::linux_abi_ext::ExtLinuxAbi;
use crate::linux_user::LinuxUserEnv;
#[cfg(not(target_arch = "wasm32"))]
use crate::linux_user_fs::host_dir_entries;
use crate::linux_user_fs::{
    EROFS, GuestFile, Lookup, NodeData, make_stat, read_guest_path, stat_of_lookup,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::linux_user_hostfs::HostNodeKind;
use crate::linux_user_stat::{MODE_FILE_PERMS, S_IFDIR, S_IFREG};
use crate::linux_user_vfs::normalize_vfs_path;
use crate::mem::SoftMmu;

const ENOENT: i64 = -2;
const EEXIST: i64 = -17;
const ENOTDIR: i64 = -20;
const EISDIR: i64 = -21;
const ELOOP: i64 = -40;
const O_ACCMODE: u64 = 3;
const O_WRONLY: u64 = 1;

/// ABI-specific `open(2)` flag bits.
#[derive(Clone, Copy, Debug)]
struct OpenFlagBits {
    creat: u64,
    excl: u64,
    trunc: u64,
    append: u64,
    nonblock: u64,
    directory: u64,
    nofollow: u64,
    cloexec: u64,
}

const OPEN_GENERIC: OpenFlagBits = OpenFlagBits {
    creat: 0x40,
    excl: 0x80,
    trunc: 0x200,
    append: 0x400,
    nonblock: 0x800,
    directory: 0x1_0000,
    nofollow: 0x2_0000,
    cloexec: 0x8_0000,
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
    nonblock: 0x80,
    directory: 0x1_0000,
    nofollow: 0x2_0000,
    cloexec: 0x8_0000,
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

impl LinuxUserEnv {
    pub(crate) fn sys_openat(
        &mut self,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        dirfd: i32,
        path_addr: u64,
        flags: u64,
        mode: u64,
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
        let create = (flags & bits.creat) != 0;
        let excl = create && (flags & bits.excl) != 0;
        let trunc = (flags & bits.trunc) != 0;
        let cloexec = (flags & bits.cloexec) != 0;
        let nonblock = (flags & bits.nonblock) != 0;
        let follow_final = (flags & bits.nofollow) == 0;

        let lookup = match self.fs.lookup(&abs, follow_final) {
            Ok(l) => l,
            Err(ENOENT) if create && self.fs.cow_vfs.is_some() => {
                return self.create_in_cow_vfs(&abs, flags, mode, bits);
            }
            Err(e) => return e,
        };
        let Some(stat) = stat_of_lookup(&lookup, self.uid, self.gid) else {
            if self.fs.cow_vfs.is_some() {
                if create {
                    return self.create_in_cow_vfs(&abs, flags, mode, bits);
                }
                return ENOENT;
            }
            return self.open_missing_host(lookup, flags, bits);
        };
        if excl {
            return EEXIST;
        }
        let wants_dir = (flags & bits.directory) != 0;
        let is_dir = (stat.mode & S_IFDIR) != 0;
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
            append: (flags & bits.append) != 0,
            cow_backed: false,
            #[cfg(not(target_arch = "wasm32"))]
            host_path: None,
        };
        match lookup {
            Lookup::CowSymlink { .. } => return ELOOP,
            Lookup::CowCharDev { path, dev } => {
                file.guest_path = path;
                file.data = NodeData::CharDev(dev);
                file.cow_backed = true;
            }
            Lookup::CowDir { path, entries, .. } => {
                file.guest_path = path;
                file.data = NodeData::Dir(entries);
                file.cow_backed = true;
            }
            Lookup::CowFile { path, data, .. } => {
                if want_write && trunc {
                    if let Some(ref mut vfs) = self.fs.cow_vfs
                        && let Err(e) = vfs.truncate_file(&path, 0)
                    {
                        return e;
                    }
                    file.stat.size = 0;
                    file.data = NodeData::File(Arc::new(Vec::new()));
                } else {
                    file.data = NodeData::File(data);
                }
                file.guest_path = path;
                file.cow_backed = true;
            }
            Lookup::Virtual { path, data } => {
                if want_write || trunc {
                    if self.fs.cow_vfs.is_some() {
                        let initial = if trunc {
                            Vec::new()
                        } else {
                            data.as_ref().clone()
                        };
                        if let Some(ref mut vfs) = self.fs.cow_vfs
                            && let Err(e) = vfs.put_file_bytes(&path, initial.clone(), None)
                        {
                            return e;
                        }
                        file.stat.size = initial.len() as u64;
                        file.data = NodeData::File(Arc::new(initial));
                        file.guest_path = path;
                        file.cow_backed = true;
                    } else {
                        return EROFS;
                    }
                } else {
                    file.guest_path = path;
                    file.data = NodeData::File(data);
                }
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
                if want_write && self.fs.cow_vfs.is_some() {
                    let initial = if trunc {
                        Vec::new()
                    } else {
                        match root.read_file(&node) {
                            Ok(bytes) => bytes,
                            Err(e) => return e,
                        }
                    };
                    if let Some(ref mut vfs) = self.fs.cow_vfs
                        && let Err(e) = vfs.put_file_bytes(&node.guest_path, initial.clone(), None)
                    {
                        return e;
                    }
                    file.stat.size = initial.len() as u64;
                    file.data = NodeData::File(Arc::new(initial));
                    file.guest_path = node.guest_path;
                    file.cow_backed = true;
                } else {
                    if want_write && let Err(e) = root.prepare_write(&node, create, excl, trunc) {
                        return e;
                    }
                    file.data = if is_dir {
                        match root.list_dir(&node) {
                            Ok(entries) => {
                                NodeData::Dir(host_dir_entries(&node.guest_path, entries))
                            }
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
        }
        self.alloc_guest_fd(file, cloexec, nonblock)
    }

    fn create_in_cow_vfs(&mut self, abs: &str, flags: u64, mode: u64, bits: OpenFlagBits) -> i64 {
        let norm = normalize_vfs_path(abs);
        let parent = match norm.rsplit_once('/') {
            Some(("", _)) | None => "/".to_string(),
            Some((p, _)) => p.to_string(),
        };
        if parent != "/" {
            match self.fs.lookup_is_dir(&parent) {
                Ok(_) => {}
                Err(e) => return e,
            }
        }
        let file_mode = if mode == 0 {
            MODE_FILE_PERMS
        } else {
            (mode as u32) & 0o7777
        };
        if let Some(ref mut vfs) = self.fs.cow_vfs
            && let Err(e) = vfs.put_file_bytes(&norm, Vec::new(), Some(file_mode))
        {
            return e;
        }
        let file = GuestFile {
            stat: make_stat(&norm, S_IFREG | file_mode, 0, self.uid, self.gid),
            guest_path: norm,
            data: NodeData::File(Arc::new(Vec::new())),
            pos: 0,
            readable: (flags & O_ACCMODE) != O_WRONLY,
            writable: (flags & O_ACCMODE) != 0,
            append: (flags & bits.append) != 0,
            cow_backed: true,
            #[cfg(not(target_arch = "wasm32"))]
            host_path: None,
        };
        self.alloc_guest_fd(
            file,
            (flags & bits.cloexec) != 0,
            (flags & bits.nonblock) != 0,
        )
    }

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
                cow_backed: false,
                host_path: Some(node.host_path),
            };
            return self.alloc_guest_fd(
                file,
                (flags & bits.cloexec) != 0,
                (flags & bits.nonblock) != 0,
            );
        }
        let _unused = (lookup, flags, bits);
        ENOENT
    }
}
