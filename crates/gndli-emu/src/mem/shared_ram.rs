// SPDX-License-Identifier: MIT OR Apache-2.0
//! Coherent sparse `SharedRamRegion` for SMP and multi-chip clusters.
//!
//! Backed by cache-line-striped reader-writer gates ([`super::shared_ram_gate::CacheLineGate`])
//! over `4 KiB` atomic pages ([`super::shared_ram_gate::AtomicPageData`]) and a deterministic
//! sparse `BTreeMap<u64, SharedPageEntry>` directory. Untouched pages in `[0, size)` are not
//! materialized so multi-GB regions remain zero-cost until written or individually protected.
//!
//! Single-cache-line loads, single-word stores, and single-word CAS on warm writable pages touch
//! only their own 64-byte-aligned gate in shared mode and `AtomicU64` data words (zero global
//! `RwLock` contention, zero `BTreeMap` lookup, and zero `data_version` bouncing).
//!
//! Shared-RAM pages are **never** inserted into `SoftMmu`'s per-CPU `read_tlb`, `write_tlb`,
//! `exec_tlb`, `resolve_wasm_tlb_page`, or JIT `NativeTlb` so peer cores executing concurrently
//! on separate OS threads can never race on a raw pointer.

use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

use gndli_core::{Address, AddressSpaceId, Endianness};
use serde::{Deserialize, Serialize};

use super::dirty::DirtyRestoreReport;
pub(super) use super::shared_ram_dir::{
    SharedPageEntry, SharedPageSlot, SharedRamDir, check_bounds_size, check_read_byte,
    copy_range_out_relaxed,
};
use super::shared_ram_gate::{
    AllGatesGuard, CACHE_LINE_BYTES, CacheLineGate, GateBacking, GateCache, GateDataEntry,
    NUM_GATES, PaddedAtomicU64, fits_single_line, fits_single_word, gate_index, lock_mutex,
    read_lock, summary_is_fast_writable, write_lock,
};
use super::{PAGE_MASK, PAGE_SHIFT, PagePerm};
use crate::error::{EmuError, MemAccessFault};

/// Monotonic generator for [`SharedRamRegion::id`].
static NEXT_SHARED_RAM_ID: AtomicU64 = AtomicU64::new(1);

/// Aggregated coherence epochs returned by [`SharedRamRegion::epochs`] and
/// [`super::SoftMmu::shared_ram_epochs`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SharedRamEpochs {
    /// Monotonic structural version bumped on map, unmap, protect, restore, or attach/detach.
    pub data_version: u64,
    /// Monotonic self-modifying-code epoch bumped whenever a write, map, unmap, protect stripping
    /// `EXEC`, or restore touches a page carrying [`PagePerm::IN_CODE_CACHE`].
    pub smc_epoch: u64,
}

/// Outcome of [`SharedRamRegion::compare_exchange_u32`],
/// [`SharedRamRegion::compare_exchange_u64`], or [`SharedRamRegion::compare_exchange_u128`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SharedCasResult<T> {
    /// `true` when the memory word matched `expected` and was atomically replaced with `new`.
    pub succeeded: bool,
    /// Value observed in memory immediately before the conditional write.
    pub previous: T,
}

/// One [`SharedRamRegion`] attached into a [`super::SoftMmu`] address space at `[base, end)`.
#[derive(Clone, Debug)]
pub struct SharedRamAttachment {
    /// Target address space in [`super::SoftMmu`].
    pub space: AddressSpaceId,
    /// Inclusive starting byte offset.
    pub base: u64,
    /// Exclusive ending byte offset (`base + region.size()`).
    pub end: u64,
    /// Shared backing region handle.
    pub region: SharedRamRegion,
}

impl SharedRamAttachment {
    /// Return the attached byte length (`end - base`).
    #[inline]
    #[must_use]
    pub const fn len(&self) -> u64 {
        self.end - self.base
    }

    /// Return `true` when `len() == 0`.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.base == self.end
    }

    /// Return `true` when `addr` in `space` falls inside `[self.base, self.end)`.
    #[inline]
    #[must_use]
    pub const fn contains(&self, space: AddressSpaceId, addr: u64) -> bool {
        self.space.0 == space.0 && addr >= self.base && addr < self.end
    }

    #[inline]
    pub(super) const fn overlaps(&self, space: AddressSpaceId, start: u64, len: u64) -> bool {
        if self.space.0 != space.0 || len == 0 || self.base == self.end {
            return false;
        }
        let end = (start as u128) + (len as u128);
        (start as u128) < (self.end as u128) && (self.base as u128) < end
    }
}

/// Address-space anchor used for accurate fault reporting on attached [`SharedRamRegion`] calls.
#[derive(Clone, Copy, Debug)]
pub(super) struct FaultOrigin {
    pub(super) space: AddressSpaceId,
    pub(super) base: u64,
}

impl FaultOrigin {
    pub(super) const DETACHED: Self = Self {
        space: AddressSpaceId(0),
        base: 0,
    };

    #[inline]
    pub(super) const fn addr(self, offset: u64) -> Address {
        Address::new(self.space, self.base.saturating_add(offset))
    }
}

/// Relative byte span modified on a page carrying [`PagePerm::IN_CODE_CACHE`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SharedSmcSpan {
    pub(super) start: u64,
    pub(super) end: u64,
}

/// Flags passed to [`SharedRamRegion::set_watchpoint_at`].
#[derive(Clone, Copy, Debug)]
pub(super) struct WatchpointOp {
    pub(super) read: bool,
    pub(super) write: bool,
    pub(super) enabled: bool,
}

#[derive(Debug)]
pub(super) struct SharedRamState {
    data_version: PaddedAtomicU64,
    smc_epoch: PaddedAtomicU64,
    structural: Mutex<()>,
    pub(super) gates: [CacheLineGate; NUM_GATES],
    pub(super) dir: RwLock<SharedRamDir>,
}

/// Exclusive lock guard ordered for LIFO release (`dir` -> `gates` -> `structural`).
pub(super) struct ExclusiveRegionGuard<'a> {
    pub(super) dir: RwLockWriteGuard<'a, SharedRamDir>,
    pub(super) gates: AllGatesGuard<'a>,
    _structural: MutexGuard<'a, ()>,
}

/// Consistent snapshot-read lock guard blocking all gate writers in LIFO order.
pub(super) struct ConsistentReadGuard<'a> {
    pub(super) dir: RwLockReadGuard<'a, SharedRamDir>,
    _gates: AllGatesGuard<'a>,
    _structural: MutexGuard<'a, ()>,
}

/// Direct raw-page metadata yielded by [`SharedRamDirectGuard::page_ptr`] on little-endian hosts.
#[derive(Clone, Copy, Debug)]
pub struct SharedDirectPage {
    /// Pointer to the `4 KiB` backing data buffer (valid only while the guard is held).
    pub host_data: *mut u8,
    /// `true` when every byte on the page has `MAP | READ` and no `READ_WATCH`.
    pub readable: bool,
    /// `true` when every byte on the page is exclusively materialized (`mutable_gen == write_gen`),
    /// `MAP | WRITE | INIT`, not dirty-logged, and free of `WRITE_WATCH | IN_CODE_CACHE`.
    pub writable: bool,
}

/// Non-blocking exclusive access guard allowing a single-threaded cooperative JIT execution slice
/// to dereference materialized `4 KiB` backing pages of a [`SharedRamRegion`] without per-access
/// gate locking or data races.
///
/// Drop order matches `ConsistentReadGuard` (`dir` -> `gates` -> `structural`).
pub struct SharedRamDirectGuard<'a> {
    dir: RwLockReadGuard<'a, SharedRamDir>,
    _gates: AllGatesGuard<'a>,
    _structural: MutexGuard<'a, ()>,
}

impl SharedRamDirectGuard<'_> {
    /// Return the region's current direct-TLB coherence epoch while holding this exclusive guard.
    #[inline]
    #[must_use]
    pub fn tlb_epoch(&self) -> u64 {
        self.dir.tlb_epoch
    }

    /// Resolve a materialized `4 KiB` page at byte `offset` for direct JIT TLB installation.
    #[inline]
    #[must_use]
    pub fn page_ptr(&self, offset: u64, check_uninit: bool) -> Option<SharedDirectPage> {
        let pfn = offset >> PAGE_SHIFT;
        let Some(SharedPageEntry::Data(slot)) = self.dir.pages.get(&pfn) else {
            return None;
        };
        let mut read_req = (PagePerm::MAP | PagePerm::READ).bits();
        if check_uninit {
            read_req |= PagePerm::INIT.bits();
        }
        let readable = (slot.summary.and & read_req) == read_req
            && (slot.summary.or & PagePerm::READ_WATCH.bits()) == 0;
        let writable = !check_uninit
            && !self.dir.dirty_active
            && slot.mutable_gen != 0
            && slot.mutable_gen == self.dir.write_gen
            && summary_is_fast_writable(slot.summary);
        if !readable && !writable {
            return None;
        }
        Some(SharedDirectPage {
            host_data: slot.page.data_mut_ptr(),
            readable,
            writable,
        })
    }
}

/// Coherent, thread-safe, sparse 4 KiB-paged shared RAM region for SMP and multi-chip clusters.
///
/// Cloning yields a second handle referencing the same backing memory and coherence epochs.
#[derive(Clone, Debug)]
pub struct SharedRamRegion {
    id: u64,
    size: u64,
    pub(super) state: Arc<SharedRamState>,
}

/// Immutable copy-on-write snapshot of a [`SharedRamRegion`].
#[derive(Clone, Debug)]
pub struct SharedRamSnapshot {
    pub(super) size: u64,
    pub(super) default_perm: PagePerm,
    pub(super) pages: BTreeMap<u64, SharedPageEntry>,
    pub(super) code_pages: BTreeSet<u64>,
}

impl SharedRamRegion {
    /// Create a sparse shared RAM region of `size` bytes with default permissions
    /// `PagePerm::RWX | PagePerm::INIT`.
    #[must_use]
    pub fn new(size: u64) -> Self {
        Self::with_perm(size, PagePerm::RWX | PagePerm::INIT)
    }

    /// Create a sparse shared RAM region of `size` bytes with explicit default page permissions
    /// (stripping host-only [`PagePerm::IN_CODE_CACHE`]).
    #[must_use]
    pub fn with_perm(size: u64, default_perm: PagePerm) -> Self {
        let id = NEXT_SHARED_RAM_ID.fetch_add(1, Ordering::Relaxed);
        let default_perm = default_perm - PagePerm::IN_CODE_CACHE;
        Self {
            id,
            size,
            state: Arc::new(SharedRamState {
                data_version: PaddedAtomicU64::new(0),
                smc_epoch: PaddedAtomicU64::new(0),
                structural: Mutex::new(()),
                gates: core::array::from_fn(|_| CacheLineGate::new()),
                dir: RwLock::new(SharedRamDir {
                    size,
                    default_perm,
                    write_gen: 1,
                    tlb_epoch: 0,
                    pages: BTreeMap::new(),
                    code_pages: BTreeSet::new(),
                    dirty_active: false,
                    dirty_evicted_code: false,
                    dirty_prev: BTreeMap::new(),
                }),
            }),
        }
    }

    pub(super) fn lock_exclusive(&self) -> ExclusiveRegionGuard<'_> {
        let structural = lock_mutex(&self.state.structural);
        let gates = AllGatesGuard::lock_all(&self.state.gates);
        let dir = write_lock(&self.state.dir);
        ExclusiveRegionGuard {
            dir,
            gates,
            _structural: structural,
        }
    }

    /// Attempt to acquire a non-blocking exclusive direct-access guard on little-endian hosts.
    ///
    /// Returns `None` immediately when any peer thread holds a gate or structural lock so
    /// concurrent multi-threaded callers fall back to the striped-gate path without blocking.
    #[must_use]
    pub fn try_lock_direct(&self) -> Option<SharedRamDirectGuard<'_>> {
        if !cfg!(target_endian = "little") {
            return None;
        }
        let structural = match self.state.structural.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        };
        let gates = AllGatesGuard::try_lock_all(&self.state.gates)?;
        let dir = match self.state.dir.try_read() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        };
        Some(SharedRamDirectGuard {
            dir,
            _gates: gates,
            _structural: structural,
        })
    }

    pub(super) fn lock_consistent_read(&self) -> ConsistentReadGuard<'_> {
        let structural = lock_mutex(&self.state.structural);
        let gates = AllGatesGuard::lock_all(&self.state.gates);
        let dir = read_lock(&self.state.dir);
        ConsistentReadGuard {
            dir,
            _gates: gates,
            _structural: structural,
        }
    }

    pub(super) fn read_dir(&self) -> RwLockReadGuard<'_, SharedRamDir> {
        read_lock(&self.state.dir)
    }

    /// Return the unique monotonic identifier of this shared RAM region.
    #[inline]
    #[must_use]
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// Return the fixed capacity of this region in bytes.
    #[inline]
    #[must_use]
    pub const fn size(&self) -> u64 {
        self.size
    }

    /// Return the default [`PagePerm`] applied to unmaterialized pages in this region.
    #[must_use]
    pub fn default_perm(&self) -> PagePerm {
        self.read_dir().default_perm
    }

    /// Return the number of materialized 4 KiB backing pages currently allocated.
    #[must_use]
    pub fn materialized_page_count(&self) -> usize {
        self.read_dir()
            .pages
            .values()
            .filter(|e| matches!(e, SharedPageEntry::Data(_)))
            .count()
    }

    /// Return the current direct-TLB coherence epoch (bumped on page materialization, CoW,
    /// permission/watchpoint/code-bit mutations, dirty-log toggles, snapshots, and restores).
    #[inline]
    #[must_use]
    pub fn tlb_epoch(&self) -> u64 {
        self.read_dir().tlb_epoch
    }

    /// Return the current atomic structural `data_version`.
    #[inline]
    #[must_use]
    pub fn data_version(&self) -> u64 {
        self.state.data_version.load(Ordering::Acquire)
    }

    /// Return the current atomic self-modifying-code `smc_epoch`.
    #[inline]
    #[must_use]
    pub fn smc_epoch(&self) -> u64 {
        self.state.smc_epoch.load(Ordering::Acquire)
    }

    /// Return both coherence epochs atomically as [`SharedRamEpochs`].
    #[inline]
    #[must_use]
    pub fn epochs(&self) -> SharedRamEpochs {
        SharedRamEpochs {
            data_version: self.state.data_version.load(Ordering::Acquire),
            smc_epoch: self.state.smc_epoch.load(Ordering::Acquire),
        }
    }

    #[inline]
    pub(super) fn bump_data_version(&self) {
        let _prev = self.state.data_version.fetch_add(1, Ordering::SeqCst);
    }

    #[inline]
    pub(super) fn bump_smc_epoch(&self) {
        let _prev = self.state.smc_epoch.fetch_add(1, Ordering::SeqCst);
    }

    #[inline]
    pub(super) fn note_smc(&self, dir: &mut SharedRamDir) {
        if dir.dirty_active {
            dir.dirty_evicted_code = true;
        }
        self.bump_smc_epoch();
    }

    /// Read `buf.len()` bytes starting at `offset`, checking `MAP | READ` and `READ_WATCH`.
    pub fn read_bytes(&self, offset: u64, buf: &mut [u8]) -> Result<(), MemAccessFault> {
        self.read_bytes_at(FaultOrigin::DETACHED, offset, buf, false, true)
    }

    pub(super) fn read_bytes_at(
        &self,
        origin: FaultOrigin,
        offset: u64,
        buf: &mut [u8],
        check_uninit: bool,
        check_watch: bool,
    ) -> Result<(), MemAccessFault> {
        let mut req = (PagePerm::MAP | PagePerm::READ).bits();
        if check_uninit {
            req |= PagePerm::INIT.bits();
        }
        self.read_bytes_checked_at(origin, offset, buf, req, check_watch)
    }

    /// Read `buf.len()` bytes bypassing `READ` permissions and watchpoints (still requires `MAP`
    /// and bounds `offset + buf.len() <= size`).
    pub fn read_bytes_raw(&self, offset: u64, buf: &mut [u8]) -> Result<(), MemAccessFault> {
        self.read_bytes_raw_at(FaultOrigin::DETACHED, offset, buf)
    }

    pub(super) fn read_bytes_raw_at(
        &self,
        origin: FaultOrigin,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<(), MemAccessFault> {
        self.read_bytes_checked_at(origin, offset, buf, PagePerm::MAP.bits(), false)
    }

    fn read_bytes_checked_at(
        &self,
        origin: FaultOrigin,
        offset: u64,
        buf: &mut [u8],
        req: u8,
        check_watch: bool,
    ) -> Result<(), MemAccessFault> {
        if buf.is_empty() {
            return Ok(());
        }
        let _end = check_bounds_size(self.size, origin, offset, buf.len() as u64)?;
        let watch = if check_watch {
            PagePerm::READ_WATCH.bits()
        } else {
            0
        };
        if fits_single_line(offset, buf.len()) {
            let pfn = offset >> PAGE_SHIFT;
            let off = (offset & PAGE_MASK) as usize;
            let gidx = gate_index(offset);
            {
                let guard = read_lock(&self.state.gates[gidx].lock);
                if let Some(backing) = guard.get(pfn) {
                    return read_from_backing(backing, origin, offset, off, buf, req, watch);
                }
            }
            let mut wguard = write_lock(&self.state.gates[gidx].lock);
            if let Some(backing) = wguard.get(pfn) {
                return read_from_backing(backing, origin, offset, off, buf, req, watch);
            }
            let backing = self.read_dir().make_gate_backing(pfn);
            wguard.insert(pfn, backing);
            if let Some(cached) = wguard.get(pfn) {
                return read_from_backing(cached, origin, offset, off, buf, req, watch);
            }
        }
        let guard = self.lock_consistent_read();
        guard
            .dir
            .validate_read(origin, offset, buf.len(), req, check_watch)?;
        copy_range_out_relaxed(&guard.dir, offset, buf);
        Ok(())
    }

    pub(super) fn validate_mapped_at(
        &self,
        origin: FaultOrigin,
        offset: u64,
        len: usize,
    ) -> Result<(), MemAccessFault> {
        let dir = self.read_dir();
        let _end = dir.check_bounds(origin, offset, len as u64)?;
        dir.validate_read(origin, offset, len, PagePerm::MAP.bits(), false)
    }

    pub(super) fn validate_write_at(
        &self,
        origin: FaultOrigin,
        offset: u64,
        len: usize,
    ) -> Result<(), MemAccessFault> {
        let dir = self.read_dir();
        let _end = dir.check_bounds(origin, offset, len as u64)?;
        dir.validate_write(origin, offset, len)
    }

    /// Try to commit `data` directly through a single cache-line gate when the target page is
    /// already exclusively materialized, `MAP | WRITE | INIT`, and free of watchpoints/code bits.
    #[inline]
    fn try_fast_write(&self, offset: u64, data: &[u8]) -> bool {
        if !fits_single_line(offset, data.len()) {
            return false;
        }
        let pfn = offset >> PAGE_SHIFT;
        let off = (offset & PAGE_MASK) as usize;
        let gidx = gate_index(offset);
        if fits_single_word(offset, data.len()) {
            let cached_non_fast = {
                let guard = read_lock(&self.state.gates[gidx].lock);
                match guard.get(pfn) {
                    Some(GateBacking::Data(entry)) if entry.fast_writable => {
                        entry.page.write_in_word_atomic(off, data);
                        return true;
                    }
                    Some(_) => true,
                    None => false,
                }
            };
            if cached_non_fast {
                return false;
            }
            let mut wguard = write_lock(&self.state.gates[gidx].lock);
            match wguard.get(pfn) {
                Some(GateBacking::Data(entry)) if entry.fast_writable => {
                    entry.page.write_in_word_atomic(off, data);
                    return true;
                }
                Some(_) => return false,
                None => {}
            }
            let Some(backing) = self.read_dir().make_fast_write_backing(pfn) else {
                return false;
            };
            if let GateBacking::Data(ref entry) = backing {
                entry.page.write_in_word_atomic(off, data);
            }
            wguard.insert(pfn, backing);
            return true;
        }
        let mut wguard = write_lock(&self.state.gates[gidx].lock);
        match wguard.get(pfn) {
            Some(GateBacking::Data(entry)) if entry.fast_writable => {
                entry
                    .page
                    .write_slice_exclusive(off, data, Ordering::Release);
                return true;
            }
            Some(_) => return false,
            None => {}
        }
        let Some(backing) = self.read_dir().make_fast_write_backing(pfn) else {
            return false;
        };
        if let GateBacking::Data(ref entry) = backing {
            entry
                .page
                .write_slice_exclusive(off, data, Ordering::Release);
        }
        wguard.insert(pfn, backing);
        true
    }

    /// Atomically validate and write `data` starting at `offset`, checking `MAP | WRITE` and
    /// `WRITE_WATCH`, setting `INIT`, and bumping `smc_epoch` if any byte carrying
    /// [`PagePerm::IN_CODE_CACHE`] changed value.
    pub fn write_bytes(&self, offset: u64, data: &[u8]) -> Result<(), MemAccessFault> {
        let _smc = self.write_bytes_at(FaultOrigin::DETACHED, offset, data)?;
        Ok(())
    }

    pub(super) fn write_bytes_at(
        &self,
        origin: FaultOrigin,
        offset: u64,
        data: &[u8],
    ) -> Result<Option<SharedSmcSpan>, MemAccessFault> {
        if data.is_empty() {
            return Ok(None);
        }
        let _end = check_bounds_size(self.size, origin, offset, data.len() as u64)?;
        if self.try_fast_write(offset, data) {
            return Ok(None);
        }
        let mut ex = self.lock_exclusive();
        ex.dir.validate_write(origin, offset, data.len())?;
        let smc = ex
            .dir
            .apply_write_unchecked(&mut ex.gates, offset, data, true);
        if smc.is_some() {
            self.note_smc(&mut ex.dir);
        }
        Ok(smc)
    }

    /// Write raw bytes bypassing `WRITE` permission and watchpoints, marking written bytes
    /// `INIT` and bumping `smc_epoch` if any `IN_CODE_CACHE` byte changed value.
    pub fn write_bytes_raw(&self, offset: u64, data: &[u8]) -> Result<(), MemAccessFault> {
        let _smc = self.write_bytes_raw_at(FaultOrigin::DETACHED, offset, data, true, false)?;
        Ok(())
    }

    pub(super) fn write_bytes_raw_at(
        &self,
        origin: FaultOrigin,
        offset: u64,
        data: &[u8],
        mark_init: bool,
        require_map: bool,
    ) -> Result<Option<SharedSmcSpan>, MemAccessFault> {
        if data.is_empty() {
            return Ok(None);
        }
        let _end = check_bounds_size(self.size, origin, offset, data.len() as u64)?;
        if self.try_fast_write(offset, data) {
            return Ok(None);
        }
        let mut ex = self.lock_exclusive();
        if require_map {
            ex.dir
                .validate_read(origin, offset, data.len(), PagePerm::MAP.bits(), false)?;
        }
        let smc = ex
            .dir
            .apply_write_unchecked(&mut ex.gates, offset, data, mark_init);
        if smc.is_some() {
            self.note_smc(&mut ex.dir);
        }
        Ok(smc)
    }

    fn try_fast_cas<const N: usize>(
        &self,
        offset: u64,
        expected: [u8; N],
        new: [u8; N],
    ) -> Option<SharedCasResult<[u8; N]>> {
        if N == 0 {
            return None;
        }
        let req_r = (PagePerm::MAP | PagePerm::READ).bits();
        let watch_r = PagePerm::READ_WATCH.bits();
        let pfn = offset >> PAGE_SHIFT;
        let off = (offset & PAGE_MASK) as usize;
        if !fits_single_word(offset, N) {
            return self.try_fast_cas_gated(offset, expected, new);
        }
        let gidx = gate_index(offset);
        let run = |entry: &GateDataEntry| -> Option<SharedCasResult<[u8; N]>> {
            if !entry.fast_writable
                || (entry.summary.and & req_r) != req_r
                || (entry.summary.or & watch_r) != 0
            {
                return None;
            }
            let out = entry.page.compare_exchange_in_word(off, &expected, &new);
            let mut previous = [0u8; N];
            previous.copy_from_slice(&out.previous[..N]);
            Some(SharedCasResult {
                succeeded: out.succeeded,
                previous,
            })
        };
        let cached_non_fast = {
            let guard = read_lock(&self.state.gates[gidx].lock);
            match guard.get(pfn) {
                Some(GateBacking::Data(entry)) => {
                    if let Some(res) = run(entry) {
                        return Some(res);
                    }
                    true
                }
                Some(GateBacking::Zero(_)) => true,
                None => false,
            }
        };
        if cached_non_fast {
            return None;
        }
        let mut wguard = write_lock(&self.state.gates[gidx].lock);
        match wguard.get(pfn) {
            Some(GateBacking::Data(entry)) => return run(entry),
            Some(GateBacking::Zero(_)) => return None,
            None => {}
        }
        let backing = self.read_dir().make_fast_write_backing(pfn)?;
        let res = match &backing {
            GateBacking::Data(entry) => run(entry),
            GateBacking::Zero(_) => None,
        };
        wguard.insert(pfn, backing);
        res
    }

    fn try_fast_cas_gated<const N: usize>(
        &self,
        offset: u64,
        expected: [u8; N],
        new: [u8; N],
    ) -> Option<SharedCasResult<[u8; N]>> {
        if N > CACHE_LINE_BYTES {
            return None;
        }
        let pfn = offset >> PAGE_SHIFT;
        let last = offset + (N as u64) - 1;
        if (last >> PAGE_SHIFT) != pfn {
            return None;
        }
        let off = (offset & PAGE_MASK) as usize;
        let req_r = (PagePerm::MAP | PagePerm::READ).bits();
        let watch_r = PagePerm::READ_WATCH.bits();
        let exec_cas = |wguard: &mut RwLockWriteGuard<'_, GateCache>| {
            if wguard.get(pfn).is_none() {
                let backing = self.read_dir().make_fast_write_backing(pfn)?;
                wguard.insert(pfn, backing);
            }
            let Some(GateBacking::Data(entry)) = wguard.get(pfn) else {
                return None;
            };
            if !entry.fast_writable
                || (entry.summary.and & req_r) != req_r
                || (entry.summary.or & watch_r) != 0
            {
                return None;
            }
            let mut previous = [0u8; N];
            // Leading SeqCst fence orders this gated CAS after prior cross-width SeqCst RMWs on
            // weakly ordered hosts (e.g. AArch64 Dekker ordering against `compare_exchange_u64`).
            core::sync::atomic::fence(Ordering::SeqCst);
            entry.page.copy_out_acquire(off, &mut previous);
            if previous != expected {
                core::sync::atomic::fence(Ordering::SeqCst);
                return Some(SharedCasResult {
                    succeeded: false,
                    previous,
                });
            }
            entry
                .page
                .write_slice_exclusive(off, &new, Ordering::Release);
            core::sync::atomic::fence(Ordering::SeqCst);
            Some(SharedCasResult {
                succeeded: true,
                previous,
            })
        };
        let g0 = gate_index(offset);
        let g1 = gate_index(last);
        if g0 == g1 {
            let mut w0 = write_lock(&self.state.gates[g0].lock);
            return exec_cas(&mut w0);
        }
        let lo = g0.min(g1);
        let hi = g0.max(g1);
        // Acquire in strictly ascending gate index order to preserve the global lock DAG.
        let mut w_lo = write_lock(&self.state.gates[lo].lock);
        let w_hi = write_lock(&self.state.gates[hi].lock);
        let res = exec_cas(&mut w_lo);
        drop(w_hi);
        res
    }

    fn compare_exchange_bytes<const N: usize>(
        &self,
        offset: u64,
        expected: [u8; N],
        new: [u8; N],
    ) -> Result<SharedCasResult<[u8; N]>, MemAccessFault> {
        let origin = FaultOrigin::DETACHED;
        let _end = check_bounds_size(self.size, origin, offset, N as u64)?;
        if let Some(res) = self.try_fast_cas(offset, expected, new) {
            return Ok(res);
        }
        let mut ex = self.lock_exclusive();
        ex.dir.validate_read(
            origin,
            offset,
            N,
            (PagePerm::MAP | PagePerm::READ).bits(),
            true,
        )?;
        ex.dir.validate_write(origin, offset, N)?;
        let mut prev = [0u8; N];
        copy_range_out_relaxed(&ex.dir, offset, &mut prev);
        if prev != expected {
            return Ok(SharedCasResult {
                succeeded: false,
                previous: prev,
            });
        }
        if ex
            .dir
            .apply_write_unchecked(&mut ex.gates, offset, &new, true)
            .is_some()
        {
            self.note_smc(&mut ex.dir);
        }
        Ok(SharedCasResult {
            succeeded: true,
            previous: prev,
        })
    }

    /// Atomically compare-and-exchange a 32-bit word at `offset` in `endian` byte order.
    pub fn compare_exchange_u32(
        &self,
        offset: u64,
        expected: u32,
        new: u32,
        endian: Endianness,
    ) -> Result<SharedCasResult<u32>, MemAccessFault> {
        let (exp_b, new_b) = match endian {
            Endianness::Little => (expected.to_le_bytes(), new.to_le_bytes()),
            Endianness::Big => (expected.to_be_bytes(), new.to_be_bytes()),
        };
        let res = self.compare_exchange_bytes(offset, exp_b, new_b)?;
        let previous = match endian {
            Endianness::Little => u32::from_le_bytes(res.previous),
            Endianness::Big => u32::from_be_bytes(res.previous),
        };
        Ok(SharedCasResult {
            succeeded: res.succeeded,
            previous,
        })
    }

    /// Atomically compare-and-exchange a 64-bit word at `offset` in `endian` byte order.
    pub fn compare_exchange_u64(
        &self,
        offset: u64,
        expected: u64,
        new: u64,
        endian: Endianness,
    ) -> Result<SharedCasResult<u64>, MemAccessFault> {
        let (exp_b, new_b) = match endian {
            Endianness::Little => (expected.to_le_bytes(), new.to_le_bytes()),
            Endianness::Big => (expected.to_be_bytes(), new.to_be_bytes()),
        };
        let res = self.compare_exchange_bytes(offset, exp_b, new_b)?;
        let previous = match endian {
            Endianness::Little => u64::from_le_bytes(res.previous),
            Endianness::Big => u64::from_be_bytes(res.previous),
        };
        Ok(SharedCasResult {
            succeeded: res.succeeded,
            previous,
        })
    }

    /// Atomically compare-and-exchange a 128-bit word at `offset` in `endian` byte order.
    pub fn compare_exchange_u128(
        &self,
        offset: u64,
        expected: u128,
        new: u128,
        endian: Endianness,
    ) -> Result<SharedCasResult<u128>, MemAccessFault> {
        let (exp_b, new_b) = match endian {
            Endianness::Little => (expected.to_le_bytes(), new.to_le_bytes()),
            Endianness::Big => (expected.to_be_bytes(), new.to_be_bytes()),
        };
        let res = self.compare_exchange_bytes(offset, exp_b, new_b)?;
        let previous = match endian {
            Endianness::Little => u128::from_le_bytes(res.previous),
            Endianness::Big => u128::from_be_bytes(res.previous),
        };
        Ok(SharedCasResult {
            succeeded: res.succeeded,
            previous,
        })
    }

    /// Begin recording per-page mutations for subsequent [`Self::restore_dirty_report`].
    pub fn begin_dirty_log(&self) {
        let mut ex = self.lock_exclusive();
        ex.dir.dirty_prev.clear();
        ex.dir.dirty_evicted_code = false;
        ex.dir.dirty_active = true;
        ex.dir.advance_write_gen();
        ex.gates.clear_all();
    }

    /// Stop recording per-page mutations without discarding captured entries.
    pub fn stop_dirty_log(&self) {
        let mut ex = self.lock_exclusive();
        ex.dir.dirty_active = false;
        ex.dir.bump_tlb_epoch();
    }

    /// Restore every page modified since [`Self::begin_dirty_log`], keeping the log active
    /// (empty) when `keep_active` is `true`.
    pub fn restore_dirty_report(&self, keep_active: bool) -> DirtyRestoreReport {
        let mut ex = self.lock_exclusive();
        let entries = core::mem::take(&mut ex.dir.dirty_prev);
        let mut touched_code_page = ex.dir.dirty_evicted_code;
        ex.dir.dirty_evicted_code = false;
        ex.dir.dirty_active = keep_active;
        let pages_restored = entries.len();
        for (pfn, prev) in entries {
            if ex
                .dir
                .pages
                .get(&pfn)
                .is_some_and(SharedPageEntry::has_code)
            {
                touched_code_page = true;
            }
            match prev {
                Some(entry) => {
                    if entry.has_code() {
                        touched_code_page = true;
                        let _ic = ex.dir.code_pages.insert(pfn);
                    } else {
                        let _rc = ex.dir.code_pages.remove(&pfn);
                    }
                    let _old = ex.dir.pages.insert(pfn, entry.clone_frozen());
                }
                None => {
                    let _old = ex.dir.pages.remove(&pfn);
                    let _rc = ex.dir.code_pages.remove(&pfn);
                }
            }
        }
        if pages_restored > 0 || keep_active {
            ex.dir.advance_write_gen();
            ex.gates.clear_all();
        } else {
            ex.dir.bump_tlb_epoch();
        }
        if pages_restored > 0 {
            self.bump_data_version();
        }
        if touched_code_page {
            self.bump_smc_epoch();
        }
        DirtyRestoreReport {
            pages_restored,
            touched_code_page,
        }
    }

    /// Capture an immutable copy-on-write [`SharedRamSnapshot`] of this region.
    #[must_use]
    pub fn snapshot(&self) -> SharedRamSnapshot {
        let mut ex = self.lock_exclusive();
        ex.dir.advance_write_gen();
        ex.gates.clear_all();
        let pages = ex
            .dir
            .pages
            .iter()
            .map(|(&pfn, entry)| (pfn, entry.clone_frozen()))
            .collect();
        SharedRamSnapshot {
            size: ex.dir.size,
            default_perm: ex.dir.default_perm,
            pages,
            code_pages: ex.dir.code_pages.clone(),
        }
    }

    /// Atomically restore this region's contents and default permissions from `snap`.
    ///
    /// Returns [`EmuError::InvalidConfig`] if `snap.size() != self.size()`.
    pub fn restore(&self, snap: &SharedRamSnapshot) -> Result<(), EmuError> {
        if snap.size != self.size {
            return Err(EmuError::InvalidConfig(format!(
                "shared RAM snapshot size {} != region size {}",
                snap.size, self.size
            )));
        }
        let mut ex = self.lock_exclusive();
        let code_bit = PagePerm::IN_CODE_CACHE.bits();
        let touched_code = !ex.dir.code_pages.is_empty()
            || !snap.code_pages.is_empty()
            || ((ex.dir.default_bits() | snap.default_perm.bits()) & code_bit) != 0;
        ex.dir.default_perm = snap.default_perm;
        ex.dir.pages = snap
            .pages
            .iter()
            .map(|(&pfn, entry)| (pfn, entry.clone_frozen()))
            .collect();
        ex.dir.code_pages = snap.code_pages.clone();
        ex.dir.dirty_prev.clear();
        ex.dir.dirty_evicted_code = false;
        ex.dir.advance_write_gen();
        ex.gates.clear_all();
        self.bump_data_version();
        if touched_code {
            self.bump_smc_epoch();
        }
        Ok(())
    }

    /// Compute a canonical 256-bit BLAKE3 digest masking `IN_CODE_CACHE` and watchpoint bits
    /// and skipping all-zero default-permission pages.
    #[must_use]
    pub fn content_digest(&self) -> [u8; 32] {
        let guard = self.lock_consistent_read();
        super::shared_ram_codec::compute_shared_digest(
            guard.dir.size,
            guard.dir.default_perm,
            &guard.dir.pages,
        )
    }
}

#[inline]
fn read_from_backing(
    backing: &GateBacking,
    origin: FaultOrigin,
    offset: u64,
    off: usize,
    buf: &mut [u8],
    req: u8,
    watch: u8,
) -> Result<(), MemAccessFault> {
    match backing {
        GateBacking::Zero(p) => {
            check_read_byte(origin, offset, *p, req, watch)?;
            buf.fill(0);
            Ok(())
        }
        GateBacking::Data(entry) => {
            if (entry.summary.and & req) != req || (entry.summary.or & watch) != 0 {
                for i in 0..buf.len() {
                    check_read_byte(
                        origin,
                        offset + i as u64,
                        entry.page.perm[off + i],
                        req,
                        watch,
                    )?;
                }
            }
            entry.page.copy_out_acquire(off, buf);
            Ok(())
        }
    }
}
