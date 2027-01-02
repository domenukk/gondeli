// SPDX-License-Identifier: MIT OR Apache-2.0
//! File-backed `mmap`/`mmap2`/i386 `old_mmap`, `MAP_SHARED` writeback (`msync`, `munmap`,
//! process exit), `memfd` mapping, and `max_ram_bytes` enforcement for [`LinuxUserEnv`].

#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId};
use gndli_sleigh::IsaInfo;

use crate::linux_user::{EFAULT, EINVAL, LinuxUserEnv};
use crate::linux_user_fs::{MAP_ANONYMOUS_GENERIC, NodeData};
use crate::linux_user_special_fds::{F_SEAL_WRITE, SpecialFd};
use crate::mem::{PAGE_MASK, PAGE_SIZE, PagePerm, SoftMmu};

const EACCES: i64 = -13;
const ENOMEM: i64 = -12;
const PROT_READ: u64 = 1;
const PROT_WRITE: u64 = 2;
const PROT_MASK: u64 = 7;
const MAP_SHARED: u64 = 0x01;
const MS_ASYNC: u64 = 1;
const MS_INVALIDATE: u64 = 2;
const MS_SYNC: u64 = 4;
const MS_VALID_MASK: u64 = MS_ASYNC | MS_INVALIDATE | MS_SYNC;

/// Backing target for a writable `MAP_SHARED` file or `memfd` mapping.
#[derive(Clone, Debug)]
pub(crate) enum SharedBacking {
    CowVfs {
        guest_path: String,
    },
    #[cfg(not(target_arch = "wasm32"))]
    HostFile {
        host_path: PathBuf,
        guest_path: String,
    },
    MemFd {
        id: u64,
    },
}

/// Active writable `MAP_SHARED` mapping written back on `msync`, `munmap`, and process exit.
#[derive(Clone, Debug)]
pub(crate) struct SharedMapping {
    pub space: AddressSpaceId,
    pub start: u64,
    pub len: u64,
    pub file_offset: u64,
    pub backing: SharedBacking,
}

impl LinuxUserEnv {
    /// Check whether adding `extra_bytes` of mapped pages would exceed `limits.max_ram_bytes`.
    pub(crate) fn check_ram_budget(&self, mmu: &SoftMmu, extra_bytes: u64) -> Result<(), i64> {
        let Some(limit) = self.limits.max_ram_bytes else {
            return Ok(());
        };
        let current = (mmu.mapped_page_count() as u64).saturating_mul(PAGE_SIZE as u64);
        let projected = current.saturating_add(extra_bytes);
        if projected > limit {
            return Err(ENOMEM);
        }
        Ok(())
    }

    /// Map a file-backed `mmap`/`mmap2` of guest descriptor `args[4]` (regular file or `memfd`).
    /// Returns `None` when the descriptor is not a mappable guest file.
    pub(crate) fn guest_file_mmap(
        &mut self,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        args: &[u64; 6],
        flags: u64,
        is_mmap2: bool,
    ) -> Option<i64> {
        let fd = args[4] as i32;
        let prot = args[2];
        let is_shared_write = (flags & MAP_SHARED != 0) && (prot & PROT_WRITE != 0);

        let (data, shared_backing) = if let Some(file) = self.fs.files.get(&fd) {
            let NodeData::File(data) = &file.data else {
                return Some(crate::linux_user_helpers::ENODEV);
            };
            if !file.readable || (is_shared_write && !file.writable) {
                return Some(EACCES);
            }
            let backing = if is_shared_write {
                if self.fs.cow_vfs.is_some() {
                    Some(SharedBacking::CowVfs {
                        guest_path: file.guest_path.clone(),
                    })
                } else {
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        file.host_path.as_ref().map(|hp| SharedBacking::HostFile {
                            host_path: hp.clone(),
                            guest_path: file.guest_path.clone(),
                        })
                    }
                    #[cfg(target_arch = "wasm32")]
                    {
                        None
                    }
                }
            } else {
                None
            };
            (Arc::clone(data), backing)
        } else if let Some(SpecialFd::MemFd(handle)) = self.special_fds.fds.get(&fd) {
            let handle = *handle;
            let Some(backing) = self.special_fds.memfds.get(&handle.id) else {
                return Some(crate::linux_user::EBADF);
            };
            if is_shared_write && (backing.seals & F_SEAL_WRITE != 0) {
                return Some(EACCES);
            }
            let sb = is_shared_write.then_some(SharedBacking::MemFd { id: handle.id });
            (Arc::clone(&backing.data), sb)
        } else {
            return None;
        };

        let offset = if is_mmap2 {
            match args[5].checked_mul(PAGE_SIZE as u64) {
                Some(bytes) => bytes,
                None => return Some(EINVAL),
            }
        } else {
            args[5]
        };
        if offset & PAGE_MASK != 0 {
            return Some(EINVAL);
        }
        let prot_none = prot & PROT_MASK == 0;
        let Some(commit_len) = crate::linux_user_stack::align_up_checked(args[1], PAGE_SIZE as u64)
        else {
            return Some(ENOMEM);
        };
        if !prot_none && let Err(e) = self.check_ram_budget(mmu, commit_len) {
            return Some(e);
        }
        let commit_prot = if prot_none { PROT_READ } else { prot };
        let ret = crate::linux_user_helpers::handle_mmap(
            mmu,
            isa.default_space,
            isa.addr_bits,
            args[0],
            args[1],
            commit_prot,
            flags | MAP_ANONYMOUS_GENERIC,
            u64::MAX,
            0,
            &mut self.mmap_next,
            &mut self.mmap_high_next,
            &mut self.reserved,
        );
        if ret < 0 {
            return Some(ret);
        }
        let base_addr = ret as u64;
        let base = Address::new(isa.default_space, base_addr);
        let start = usize::try_from(offset).unwrap_or(usize::MAX);
        if start < data.len() {
            let len = usize::try_from(args[1]).unwrap_or(usize::MAX);
            let end = start.saturating_add(len).min(data.len());
            if mmu.write_bytes_raw(base, &data[start..end], true).is_err() {
                return Some(EFAULT);
            }
            mmu.record_code_space_invalidation(isa.default_space);
        }
        if prot_none
            && mmu
                .protect_range(base, commit_len, PagePerm::empty())
                .is_err()
        {
            return Some(EFAULT);
        }
        if let Some(backing) = shared_backing {
            self.shared_maps.push(SharedMapping {
                space: isa.default_space,
                start: base_addr,
                len: args[1],
                file_offset: offset,
                backing,
            });
        }
        Some(ret)
    }

    /// Handle `msync(addr, len, flags)`: flush all overlapping `MAP_SHARED` mappings.
    pub(crate) fn sys_msync(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        addr: u64,
        len: u64,
        flags: u64,
    ) -> i64 {
        if (addr & PAGE_MASK) != 0 || (flags & !MS_VALID_MASK) != 0 {
            return EINVAL;
        }
        if (flags & MS_ASYNC) != 0 && (flags & MS_SYNC) != 0 {
            return EINVAL;
        }
        if len == 0 {
            return 0;
        }
        let Some(aligned) = crate::linux_user_stack::align_up_checked(len, PAGE_SIZE as u64) else {
            return ENOMEM;
        };
        let Some(end) = addr.checked_add(aligned) else {
            return ENOMEM;
        };
        if let Err(e) = self.flush_shared_range(mmu, space, addr, end, false) {
            return e;
        }
        0
    }

    /// Write back any `MAP_SHARED` mappings overlapping `[range_lo, range_hi)` and optionally
    /// prune unmapped regions (`remove_unmapped == true` for `munmap`).
    pub(crate) fn flush_shared_range(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        range_lo: u64,
        range_hi: u64,
        remove_unmapped: bool,
    ) -> Result<(), i64> {
        let mappings = self.shared_maps.clone();
        for map in &mappings {
            if map.space != space {
                continue;
            }
            let map_hi = map.start.saturating_add(map.len);
            let lo = map.start.max(range_lo);
            let hi = map_hi.min(range_hi);
            if lo >= hi {
                continue;
            }
            let slice_len = usize::try_from(hi - lo).unwrap_or(0);
            if slice_len == 0 {
                continue;
            }
            let mut buf = vec![0u8; slice_len];
            if mmu.read_bytes(Address::new(space, lo), &mut buf).is_err() {
                continue;
            }
            let file_pos = map.file_offset.saturating_add(lo - map.start);
            self.writeback_shared_slice(&map.backing, file_pos, &buf)?;
        }
        if remove_unmapped {
            self.shared_maps.retain(|map| {
                if map.space != space {
                    return true;
                }
                let map_hi = map.start.saturating_add(map.len);
                map_hi <= range_lo || map.start >= range_hi
            });
        }
        Ok(())
    }

    /// Flush all active `MAP_SHARED` mappings (called on process exit).
    pub(crate) fn flush_all_shared_mappings(&mut self, mmu: &mut SoftMmu) {
        let mappings = self.shared_maps.clone();
        for map in &mappings {
            let slice_len = usize::try_from(map.len).unwrap_or(0);
            if slice_len == 0 {
                continue;
            }
            let mut buf = vec![0u8; slice_len];
            if mmu
                .read_bytes(Address::new(map.space, map.start), &mut buf)
                .is_err()
            {
                continue;
            }
            if self
                .writeback_shared_slice(&map.backing, map.file_offset, &buf)
                .is_err()
            {
                // Best-effort exit flush; preserve remaining mappings on individual failure.
                continue;
            }
        }
    }

    fn writeback_shared_slice(
        &mut self,
        backing: &SharedBacking,
        file_pos: u64,
        data: &[u8],
    ) -> Result<(), i64> {
        let Ok(start) = usize::try_from(file_pos) else {
            return Err(EINVAL);
        };
        match backing {
            SharedBacking::CowVfs { guest_path } => {
                let mut existing = self
                    .fs
                    .cow_vfs
                    .as_ref()
                    .and_then(|v| v.read_file(guest_path))
                    .unwrap_or_default();
                // Per POSIX mmap(2), MAP_SHARED writeback never extends past existing EOF.
                let copy_len = data.len().min(existing.len().saturating_sub(start));
                if copy_len == 0 {
                    return Ok(());
                }
                existing[start..start + copy_len].copy_from_slice(&data[..copy_len]);
                if let Some(ref mut vfs) = self.fs.cow_vfs {
                    vfs.put_file_bytes(guest_path, existing.clone(), None)?;
                }
                // Sync any open file descriptors pointing at the same guest path.
                for file in self.fs.files.values_mut() {
                    if file.guest_path == *guest_path
                        && let NodeData::File(ref mut arc) = file.data
                    {
                        *arc = Arc::new(existing.clone());
                        file.stat.size = existing.len() as u64;
                    }
                }
                Ok(())
            }
            #[cfg(not(target_arch = "wasm32"))]
            SharedBacking::HostFile {
                host_path,
                guest_path,
            } => {
                let cur_len = match std::fs::metadata(host_path) {
                    Ok(meta) => usize::try_from(meta.len()).unwrap_or(0),
                    Err(_err) => return Ok(()),
                };
                let copy_len = data.len().min(cur_len.saturating_sub(start));
                if copy_len == 0 {
                    return Ok(());
                }
                if let Some(ref root) = self.fs.host {
                    let _written = root.write_at(host_path, file_pos, &data[..copy_len])?;
                }
                let end = start + copy_len;
                for file in self.fs.files.values_mut() {
                    if file.guest_path == *guest_path
                        && let NodeData::File(ref mut arc) = file.data
                    {
                        let buf = Arc::make_mut(arc);
                        if buf.len() >= end {
                            buf[start..end].copy_from_slice(&data[..copy_len]);
                        }
                    }
                }
                Ok(())
            }
            SharedBacking::MemFd { id } => {
                if let Some(memfd) = self.special_fds.memfds.get_mut(id) {
                    let copy_len = data.len().min(memfd.data.len().saturating_sub(start));
                    if copy_len > 0 {
                        let buf = Arc::make_mut(&mut memfd.data);
                        buf[start..start + copy_len].copy_from_slice(&data[..copy_len]);
                    }
                }
                Ok(())
            }
        }
    }
}
