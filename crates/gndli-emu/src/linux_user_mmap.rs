// SPDX-License-Identifier: MIT OR Apache-2.0
//! File-backed `mmap`/`mmap2`/i386 `old_mmap` of guest file descriptors for
//! [`LinuxUserEnv`] (the `ld.so` shared-library loading path).
//!
//! Mappings are private copies of the descriptor's contents taken at map time: the target
//! range is committed through the shared anonymous `mmap` core (so placement, reservations,
//! and `MAP_FIXED` semantics are identical), then populated with the file bytes. Kernel
//! permission rules are enforced: offsets must be page aligned (`EINVAL`), the descriptor must
//! be readable (`EACCES`), and a writable `MAP_SHARED` mapping requires a writable descriptor
//! (`EACCES`). Writable shared mappings of writable descriptors are not written back.

use std::sync::Arc;

use gndli_core::Address;
use gndli_sleigh::IsaInfo;

use crate::linux_user::{EFAULT, EINVAL, LinuxUserEnv};
use crate::linux_user_fs::{MAP_ANONYMOUS_GENERIC, NodeData};
use crate::mem::{PAGE_MASK, PAGE_SIZE, PagePerm, SoftMmu};

const EACCES: i64 = -13;
/// `PROT_READ` bit.
const PROT_READ: u64 = 1;
/// `PROT_WRITE` bit.
const PROT_WRITE: u64 = 2;
/// Mask of the `PROT_READ | PROT_WRITE | PROT_EXEC` bits.
const PROT_MASK: u64 = 7;
/// `MAP_SHARED` bit (identical on every supported ABI).
const MAP_SHARED: u64 = 0x01;

impl LinuxUserEnv {
    /// Map a file-backed `mmap`/`mmap2` of guest descriptor `args[4]`. Returns `None` when the
    /// descriptor is not a guest file (so the caller falls back to the anonymous-only core).
    ///
    /// `flags` must already be normalized to the generic encoding; `is_mmap2` scales the
    /// offset argument from 4 KiB pages to bytes.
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
        let prot = args[2];
        if !file.readable || (flags & MAP_SHARED != 0 && prot & PROT_WRITE != 0 && !file.writable) {
            return Some(EACCES);
        }
        let data = Arc::clone(data);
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
        // `PROT_NONE` file mappings are committed readable so their contents survive a later
        // `mprotect`, then downgraded to no access below.
        let prot_none = prot & PROT_MASK == 0;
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
        let base = Address::new(isa.default_space, ret as u64);
        let start = usize::try_from(offset).unwrap_or(usize::MAX);
        if start < data.len() {
            let len = usize::try_from(args[1]).unwrap_or(usize::MAX);
            let end = start.saturating_add(len).min(data.len());
            if mmu.write_bytes_raw(base, &data[start..end], true).is_err() {
                return Some(EFAULT);
            }
            mmu.record_code_space_invalidation(isa.default_space);
        }
        if prot_none {
            let len = args[1].next_multiple_of(PAGE_SIZE as u64);
            if mmu.protect_range(base, len, PagePerm::empty()).is_err() {
                return Some(EFAULT);
            }
        }
        Some(ret)
    }
}
