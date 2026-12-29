//! Byte-permissioned SoftMMU with 2-level radix CoW snapshots, split R/W TLB, and SMC detection.
//!
//! Layout and CoW semantics follow `docs/research/dynamic_emu_jit_audit.md` §5.1:
//! - [`PageData`] is `#[repr(C, align(64))]` packing `data: [u8; 4096]` immediately followed
//!   by `perm: [u8; 4096]` so JITs can inspect permissions inline at `host_addr + 4096`.
//! - Per-space memory uses a 2-level radix tree (`FastMap<u64, Arc<L1Chunk>>` where each
//!   `L1Chunk` covers `1024` 4 KiB pages = `4 MiB`). Taking a [`MemSnapshot`] clones only
//!   the L1 directory (`O(RAM / 4 MiB)`) and flushes the write TLB.
//! - Optional [`DirtyLog`] records `(space, pfn, prev_page, prev_and, prev_or)` once per
//!   modified page for `O(dirty_pages)` [`SoftMmu::restore_dirty`].
//! - Writes touching bytes marked [`PagePerm::IN_CODE_CACHE`] emit `smc_events` **only**
//!   when `new_byte != old_byte` (idempotent writes never trigger spurious SMC).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bitflags::bitflags;
use gndli_core::{AddrRange, Address, AddressSpaceId, FastMap, MmuMode, Perms, new_fast_map};
use serde::{Deserialize, Serialize};

mod access;
mod dirty;
mod mapping;
mod shared_ram;
mod shared_ram_codec;
mod shared_ram_dir;
mod shared_ram_gate;
mod shared_ram_ops;
mod shared_route;
mod tlb;
mod translate;

pub use dirty::{DirtyLog, DirtyRestoreReport};
use mapping::{checked_end, classify_read_fault};
pub use shared_ram::{
    SharedCasResult, SharedDirectPage, SharedRamAttachment, SharedRamDirectGuard, SharedRamEpochs,
    SharedRamRegion, SharedRamSnapshot,
};
pub use tlb::WasmTlbPage;
use tlb::{ReadTlbEntry, TlbMeta, WriteTlbEntry};

pub use translate::{
    MTE_GRANULE_SHIFT, MTE_GRANULE_SIZE, PhysReadCallback, PhysWriteCallback, VaAccess,
    VaTranslation, VaTranslator, mte_ptr_tag, mte_strip_tag, mte_tag_ptr,
};

use crate::error::{EmuError, MemAccessFault};

/// Log2 of [`PAGE_SIZE`] (`4096` bytes).
pub const PAGE_SHIFT: u32 = 12;

/// Guest page size in bytes (`4 KiB`).
pub const PAGE_SIZE: usize = 1 << PAGE_SHIFT;

/// Offset mask within a single guest page (`0xfff`).
pub const PAGE_MASK: u64 = (PAGE_SIZE as u64) - 1;

/// Log2 of [`L1_ENTRIES`] (`1024` pages = `4 MiB` per L1 chunk).
pub const L1_SHIFT: u32 = 10;

/// Number of 4 KiB pages stored per L1 radix chunk (`4 MiB`).
pub const L1_ENTRIES: usize = 1 << L1_SHIFT;

/// Index mask within an L1 radix chunk.
const L1_MASK: u64 = (L1_ENTRIES as u64) - 1;

/// Default number of entries in each direct-mapped split read/write TLB.
pub const DEFAULT_TLB_ENTRIES: usize = 2_048;

/// Bitmask of permissions tracked per L1 chunk summary.
const DIRTY_WORDS: usize = L1_ENTRIES / 64;

/// Maximum number of exclusively-owned `8 KiB` [`PageData`] buffers retained for reuse after
/// dirty-log restoration (`256 * 8 KiB = 2 MiB` cap), avoiding allocator `brk` trim thrash on
/// repeated `>= 128 KiB` dirty-page restores.
pub(super) const MAX_PAGE_POOL: usize = 256;

#[cfg(not(target_arch = "wasm32"))]
const SNAP_MAGIC: &[u8; 8] = b"GNDLIMEM";
#[cfg(not(target_arch = "wasm32"))]
const SNAP_VERSION: u32 = 2;

bitflags! {
    /// Per-byte permission and instrumentation flags stored inside [`PageData::perm`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
    pub struct PagePerm: u8 {
        /// Byte has been written/initialized (used by MSan-lite when `check_uninit` is enabled).
        const INIT = 1 << 0;
        /// Byte is readable.
        const READ = 1 << 1;
        /// Byte is writable.
        const WRITE = 1 << 2;
        /// Byte is executable.
        const EXEC = 1 << 3;
        /// Byte belongs to a mapped region.
        const MAP = 1 << 4;
        /// Reading this byte raises a read watchpoint.
        const READ_WATCH = 1 << 5;
        /// Writing this byte raises a write watchpoint.
        const WRITE_WATCH = 1 << 6;
        /// Byte is currently cached/lifted as executable code (SMC detection).
        const IN_CODE_CACHE = 1 << 7;
        /// Convenience: `MAP | READ`.
        const R = Self::MAP.bits() | Self::READ.bits();
        /// Convenience: `MAP | READ | WRITE`.
        const RW = Self::MAP.bits() | Self::READ.bits() | Self::WRITE.bits();
        /// Convenience: `MAP | READ | EXEC`.
        const RX = Self::MAP.bits() | Self::READ.bits() | Self::EXEC.bits();
        /// Convenience: `MAP | READ | WRITE | EXEC`.
        const RWX = Self::MAP.bits() | Self::READ.bits() | Self::WRITE.bits() | Self::EXEC.bits();
    }
}

impl PagePerm {
    /// Convert [`gndli_core::Perms`] into mapped [`PagePerm`] bits (without `INIT`).
    #[must_use]
    pub const fn from_core(perms: Perms) -> Self {
        let mut bits = Self::MAP.bits();
        if perms.contains(Perms::READ) {
            bits |= Self::READ.bits();
        }
        if perms.contains(Perms::WRITE) {
            bits |= Self::WRITE.bits();
        }
        if perms.contains(Perms::EXECUTE) {
            bits |= Self::EXEC.bits();
        }
        Self::from_bits_retain(bits)
    }
}

/// Paired 4 KiB data and 4 KiB byte-permission page (`8 KiB` total, 64-byte aligned).
#[repr(C, align(64))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PageData {
    /// Guest payload bytes.
    pub data: [u8; PAGE_SIZE],
    /// Per-byte [`PagePerm`] bitflags (`host_addr + 4096` for inline JIT checks).
    pub perm: [u8; PAGE_SIZE],
}

impl PageData {
    /// Allocate a zero-filled page with uniform byte permission `perm`.
    #[must_use]
    pub fn new_uniform(perm: PagePerm) -> Self {
        Self {
            data: [0u8; PAGE_SIZE],
            perm: [perm.bits(); PAGE_SIZE],
        }
    }

    /// Borrow the raw 4 KiB data slice.
    #[must_use]
    pub const fn data_slice(&self) -> &[u8; PAGE_SIZE] {
        &self.data
    }

    /// Borrow the raw 4 KiB permission slice.
    #[must_use]
    pub const fn perm_slice(&self) -> &[u8; PAGE_SIZE] {
        &self.perm
    }

    /// Compute exact `(bitwise_and, bitwise_or)` summary across all 4096 permission bytes.
    #[must_use]
    pub fn perm_summary(&self) -> (u8, u8) {
        let mut and = 0xffu8;
        let mut or = 0x00u8;
        for &b in &self.perm {
            and &= b;
            or |= b;
        }
        (and, or)
    }
}

/// Single L1 radix chunk covering `1,024` contiguous 4 KiB pages (`4 MiB`).
#[derive(Clone, Debug)]
struct L1Chunk {
    pages: Box<[Option<Arc<PageData>>]>,
    /// Conservative bitwise AND of all 4096 `perm` bytes per page slot.
    uniform_and: Box<[u8]>,
    /// Conservative bitwise OR of all 4096 `perm` bytes per page slot.
    uniform_or: Box<[u8]>,
    /// Number of `Some(_)` pages in this chunk.
    present: u16,
}

impl L1Chunk {
    fn new_empty() -> Self {
        Self {
            pages: vec![None; L1_ENTRIES].into_boxed_slice(),
            uniform_and: vec![0u8; L1_ENTRIES].into_boxed_slice(),
            uniform_or: vec![0u8; L1_ENTRIES].into_boxed_slice(),
            present: 0,
        }
    }

    fn set_page(&mut self, idx: usize, page: Option<Arc<PageData>>, and: u8, or: u8) {
        let _prev = self.replace_page(idx, page, and, or);
    }

    pub(super) fn replace_page(
        &mut self,
        idx: usize,
        page: Option<Arc<PageData>>,
        and: u8,
        or: u8,
    ) -> Option<Arc<PageData>> {
        let prev = std::mem::replace(&mut self.pages[idx], page);
        self.uniform_and[idx] = and;
        self.uniform_or[idx] = or;
        match (prev.is_some(), self.pages[idx].is_some()) {
            (false, true) => self.present += 1,
            (true, false) => self.present -= 1,
            _ => {}
        }
        prev
    }
}

/// Per-address-space 2-level radix page directory.
#[derive(Clone, Debug)]
struct SpaceMem {
    chunks: FastMap<u64, Arc<L1Chunk>>,
}

impl Default for SpaceMem {
    fn default() -> Self {
        Self {
            chunks: new_fast_map(),
        }
    }
}

impl SpaceMem {
    fn get_page_slot(&self, pfn: u64) -> Option<(&Arc<PageData>, u8, u8)> {
        let l1 = pfn >> L1_SHIFT;
        let l2 = (pfn & L1_MASK) as usize;
        let chunk = self.chunks.get(&l1)?;
        let page = chunk.pages[l2].as_ref()?;
        Some((page, chunk.uniform_and[l2], chunk.uniform_or[l2]))
    }

    fn page_count(&self) -> usize {
        self.chunks.values().map(|c| usize::from(c.present)).sum()
    }
}

/// Immutable, `O(RAM / 4 MiB)` copy-on-write snapshot of [`SoftMmu`].
#[derive(Clone, Debug)]
pub struct MemSnapshot {
    spaces: BTreeMap<AddressSpaceId, SpaceMem>,
    check_uninit: bool,
    strict_wx: bool,
    paging_enabled: bool,
    mmu_mode: MmuMode,
    mte_enabled: bool,
    mte_tags: BTreeMap<(AddressSpaceId, u64), u8>,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Serialize, Deserialize)]
struct SerializedSnapshotV1 {
    check_uninit: bool,
    strict_wx: bool,
    pages: Vec<(AddressSpaceId, u64, Vec<u8>, Vec<u8>)>,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Serialize, Deserialize)]
struct SerializedSnapshot {
    check_uninit: bool,
    strict_wx: bool,
    mmu_mode: u8,
    pages: Vec<(AddressSpaceId, u64, Vec<u8>, Vec<u8>)>,
}

impl MemSnapshot {
    /// Return the total number of materialized 4 KiB pages captured by this snapshot.
    #[must_use]
    pub fn page_count(&self) -> usize {
        self.spaces.values().map(SpaceMem::page_count).sum()
    }
}

/// Inline undo record capturing up to `PAGE_SIZE` bytes of prior data and permission state
/// within a single page for instruction-atomic fault rollback.
#[derive(Clone, Debug)]
pub struct MemUndoChunk {
    pub(super) space: AddressSpaceId,
    pub(super) pfn: u64,
    pub(super) offset: u16,
    pub(super) len: u16,
    pub(super) data: Vec<u8>,
    pub(super) perm: Vec<u8>,
}

/// Monotonic per-process identifier generator so JIT native TLBs never alias distinct
/// `SoftMmu` instances (even after drop-and-reuse at the same address with equal `tlb_epoch`).
static NEXT_MMU_ID: AtomicU64 = AtomicU64::new(1);

fn next_mmu_id() -> u64 {
    NEXT_MMU_ID.fetch_add(1, Ordering::Relaxed)
}

#[inline]
pub(super) fn recycle_page(pool: &mut Vec<Arc<PageData>>, page: Arc<PageData>) {
    if pool.len() < MAX_PAGE_POOL && Arc::strong_count(&page) == 1 && Arc::weak_count(&page) == 0 {
        pool.push(page);
    }
}

#[inline]
pub(super) fn cow_make_mut_page<'a>(
    pool: &mut Vec<Arc<PageData>>,
    page_arc: &'a mut Arc<PageData>,
    tlb_epoch: &mut u64,
) -> &'a mut PageData {
    if Arc::strong_count(page_arc) > 1 {
        *tlb_epoch = tlb_epoch.wrapping_add(1).max(1);
        if let Some(mut recycled) = pool.pop()
            && let Some(dst) = Arc::get_mut(&mut recycled)
        {
            dst.data.copy_from_slice(&page_arc.data);
            dst.perm.copy_from_slice(&page_arc.perm);
            *page_arc = recycled;
        }
    }
    Arc::make_mut(page_arc)
}

#[inline]
pub(super) fn alloc_zero_page(pool: &mut Vec<Arc<PageData>>, perm: PagePerm) -> Arc<PageData> {
    if let Some(mut recycled) = pool.pop()
        && let Some(dst) = Arc::get_mut(&mut recycled)
    {
        dst.data.fill(0);
        dst.perm.fill(perm.bits());
        return recycled;
    }
    Arc::new(PageData::new_uniform(perm))
}

/// Result of [`SoftMmu::fast_page_read_rw`], pairing a readable page with an exclusivity hint.
#[derive(Clone, Copy, Debug)]
pub struct FastReadPage<'a> {
    /// Borrowed `4 KiB` guest page backing data and permissions.
    pub page: &'a PageData,
    /// `true` when both the enclosing `L1Chunk` and `PageData` are uniquely owned and writable
    /// without CoW break, dirty-log recording, or an extra page-table walk.
    pub also_writable: bool,
}

/// Split-TLB, byte-permissioned, CoW-snapshotting SoftMMU.
pub struct SoftMmu {
    instance_id: u64,
    spaces: BTreeMap<AddressSpaceId, SpaceMem>,
    read_tlb: Box<[ReadTlbEntry]>,
    write_tlb: Box<[WriteTlbEntry]>,
    tlb_meta: TlbMeta,
    tlb_mask: usize,
    tlb_epoch: u64,
    mode_switch_bumps: u64,
    mmu_mode: MmuMode,
    active_mmu_modes: u16,
    has_paged_tlb: bool,
    check_uninit: bool,
    strict_wx: bool,
    paging_enabled: bool,
    translator: Option<Arc<dyn VaTranslator>>,
    mte_enabled: bool,
    mte_tags: BTreeMap<(AddressSpaceId, u64), u8>,
    dirty_log: DirtyLog,
    smc_events: Vec<AddrRange>,
    zero_pages: FastMap<u8, Arc<PageData>>,
    page_pool: Vec<Arc<PageData>>,
    shared_ram: Vec<SharedRamAttachment>,
    shared_attach_epoch: u64,
    shared_retired_data_version: u64,
    shared_retired_smc_epoch: u64,
    seen_shared_smc_epoch: u64,
    mark_shared_code_on_fetch: bool,
}

impl std::fmt::Debug for SoftMmu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SoftMmu")
            .field("instance_id", &self.instance_id)
            .field("tlb_epoch", &self.tlb_epoch)
            .field("mmu_mode", &self.mmu_mode)
            .field("check_uninit", &self.check_uninit)
            .field("strict_wx", &self.strict_wx)
            .field("paging_enabled", &self.paging_enabled)
            .field("has_translator", &self.translator.is_some())
            .field("mte_enabled", &self.mte_enabled)
            .field("mapped_pages", &self.mapped_page_count())
            .finish_non_exhaustive()
    }
}

impl Clone for SoftMmu {
    fn clone(&self) -> Self {
        Self {
            instance_id: next_mmu_id(),
            spaces: self.spaces.clone(),
            read_tlb: self.read_tlb.clone(),
            write_tlb: self.write_tlb.clone(),
            tlb_meta: self.tlb_meta.clone(),
            tlb_mask: self.tlb_mask,
            tlb_epoch: 1,
            mode_switch_bumps: 0,
            mmu_mode: self.mmu_mode,
            active_mmu_modes: self.active_mmu_modes,
            has_paged_tlb: self.has_paged_tlb,
            check_uninit: self.check_uninit,
            strict_wx: self.strict_wx,
            paging_enabled: self.paging_enabled,
            translator: self.translator.as_ref().map(Arc::clone),
            mte_enabled: self.mte_enabled,
            mte_tags: self.mte_tags.clone(),
            dirty_log: self.dirty_log.clone(),
            smc_events: self.smc_events.clone(),
            zero_pages: self.zero_pages.clone(),
            page_pool: Vec::new(),
            shared_ram: self.shared_ram.clone(),
            shared_attach_epoch: self.shared_attach_epoch,
            shared_retired_data_version: self.shared_retired_data_version,
            shared_retired_smc_epoch: self.shared_retired_smc_epoch,
            seen_shared_smc_epoch: self.seen_shared_smc_epoch,
            mark_shared_code_on_fetch: false,
        }
    }
}

impl Default for SoftMmu {
    fn default() -> Self {
        Self::new()
    }
}

impl SoftMmu {
    /// Create an empty `SoftMmu` with [`DEFAULT_TLB_ENTRIES`] (`2,048`) split R/W TLB slots.
    #[must_use]
    pub fn new() -> Self {
        Self::with_tlb_entries(DEFAULT_TLB_ENTRIES)
            .expect("DEFAULT_TLB_ENTRIES is a valid power of two")
    }

    /// Create an empty `SoftMmu` with `tlb_entries` (must be a power of two in `16..=65_536`).
    pub fn with_tlb_entries(tlb_entries: usize) -> Result<Self, EmuError> {
        if !tlb_entries.is_power_of_two() || !(16..=65_536).contains(&tlb_entries) {
            return Err(EmuError::InvalidConfig(format!(
                "tlb_entries ({tlb_entries}) must be a power of two in 16..=65536"
            )));
        }
        Ok(Self {
            instance_id: next_mmu_id(),
            spaces: BTreeMap::new(),
            read_tlb: vec![ReadTlbEntry::default(); tlb_entries].into_boxed_slice(),
            write_tlb: vec![WriteTlbEntry::default(); tlb_entries].into_boxed_slice(),
            tlb_meta: TlbMeta::new(tlb_entries),
            tlb_mask: tlb_entries - 1,
            tlb_epoch: 1,
            mode_switch_bumps: 0,
            mmu_mode: MmuMode::USER,
            active_mmu_modes: 1u16 << MmuMode::USER.0,
            has_paged_tlb: false,
            check_uninit: false,
            strict_wx: false,
            paging_enabled: false,
            translator: None,
            mte_enabled: false,
            mte_tags: BTreeMap::new(),
            dirty_log: DirtyLog::new(),
            smc_events: Vec::new(),
            zero_pages: new_fast_map(),
            page_pool: Vec::new(),
            shared_ram: Vec::new(),
            shared_attach_epoch: 0,
            shared_retired_data_version: 0,
            shared_retired_smc_epoch: 0,
            seen_shared_smc_epoch: 0,
            mark_shared_code_on_fetch: false,
        })
    }

    /// Return the configured split TLB entry count (per read/write table).
    #[must_use]
    pub const fn tlb_entries(&self) -> usize {
        self.tlb_mask + 1
    }

    /// Return the unique monotonic identifier of this `SoftMmu` instance.
    ///
    /// External JIT TLBs should key cached entries on `(instance_id(), tlb_epoch())`.
    #[must_use]
    pub const fn instance_id(&self) -> u64 {
        self.instance_id
    }

    /// Return the monotonically increasing TLB invalidation epoch.
    ///
    /// Bumped on snapshot, restore, CoW page break, map, unmap, protect, `mark_code_range`,
    /// watchpoint, `check_uninit` change, and undo rollback.
    #[must_use]
    pub const fn tlb_epoch(&self) -> u64 {
        self.tlb_epoch
    }

    /// Monotonic TLB invalidation epoch that excludes pure [`Self::set_mmu_mode`] switches.
    ///
    /// Mode-partitioned external JIT TLBs (such as `gndli-jit`'s per-`MmuMode` `NativeTlb`) can
    /// key each mode's bank on `(instance_id(), data_tlb_epoch())` so switching privilege modes
    /// keeps sibling banks warm while still invalidating on every CoW break, map/protect change,
    /// or TLB flush.
    #[must_use]
    pub const fn data_tlb_epoch(&self) -> u64 {
        self.tlb_epoch.wrapping_sub(self.mode_switch_bumps)
    }

    /// Return whether MSan-lite uninitialized-byte checking (`PagePerm::INIT`) is enabled.
    #[must_use]
    pub const fn check_uninit(&self) -> bool {
        self.check_uninit
    }

    /// Enable or disable MSan-lite uninitialized-byte checking.
    pub fn set_check_uninit(&mut self, enabled: bool) {
        if self.check_uninit != enabled {
            self.check_uninit = enabled;
            self.flush_tlb_all();
        }
    }

    /// Return whether strict `W^X` enforcement is enabled on map/protect operations.
    #[must_use]
    pub const fn strict_wx(&self) -> bool {
        self.strict_wx
    }

    /// Enable or disable strict `W^X` enforcement.
    pub fn set_strict_wx(&mut self, enabled: bool) {
        self.strict_wx = enabled;
    }

    /// Return `true` when live virtual-to-physical translation is currently enabled.
    #[must_use]
    pub const fn paging_enabled(&self) -> bool {
        self.paging_enabled
    }

    /// Enable or disable live virtual-to-physical translation and flush all TLBs on change.
    pub fn set_paging_enabled(&mut self, enabled: bool) {
        let eff = enabled && self.translator.is_some();
        if self.paging_enabled != eff {
            self.paging_enabled = eff;
            self.flush_tlb_all();
        }
    }

    /// Attach or detach a live [`VaTranslator`], synchronizing `paging_enabled` and flushing TLBs.
    pub fn set_translator(&mut self, translator: Option<Arc<dyn VaTranslator>>) {
        self.paging_enabled = translator.as_ref().is_some_and(|t| t.is_enabled());
        self.translator = translator;
        self.flush_tlb_all();
    }

    /// Flush both read and write TLBs and bump [`Self::tlb_epoch`] (alias for [`Self::flush_tlb_all`]).
    pub fn flush_all_tlbs(&mut self) {
        self.flush_tlb_all();
    }

    /// Return `true` when MTE-lite pointer tag checking is enabled.
    #[must_use]
    pub const fn mte_enabled(&self) -> bool {
        self.mte_enabled
    }

    /// Enable or disable MTE-lite pointer tag checking (flushes TLBs on change).
    pub fn set_mte_enabled(&mut self, enabled: bool) {
        if self.mte_enabled != enabled {
            self.mte_enabled = enabled;
            self.flush_tlb_all();
        }
    }

    /// Assign 4-bit MTE-lite allocation `tag` (`0..=15`) to every 16-byte granule overlapping
    /// `[addr, addr + len)` (stripping any top-byte pointer tag).
    pub fn set_granule_tag(&mut self, addr: Address, len: u64, tag: u8) {
        if len == 0 {
            return;
        }
        let base = mte_strip_tag(addr.offset);
        let end = base.saturating_add(len);
        let masked = tag & 0x0f;
        let first = base >> MTE_GRANULE_SHIFT;
        let last = end.saturating_sub(1) >> MTE_GRANULE_SHIFT;
        for g in first..=last {
            if masked == 0 {
                let _rem = self.mte_tags.remove(&(addr.space, g));
            } else {
                let _prev = self.mte_tags.insert((addr.space, g), masked);
            }
        }
    }

    /// Return the 4-bit MTE-lite allocation tag (`0..=15`) for the 16-byte granule holding `addr`.
    #[must_use]
    pub fn get_granule_tag(&self, addr: Address) -> u8 {
        let g = mte_strip_tag(addr.offset) >> MTE_GRANULE_SHIFT;
        self.mte_tags.get(&(addr.space, g)).copied().unwrap_or(0)
    }

    /// Return the total number of materialized 4 KiB pages across all address spaces.
    #[must_use]
    pub fn mapped_page_count(&self) -> usize {
        self.spaces.values().map(SpaceMem::page_count).sum()
    }

    /// Return `true` if any self-modifying code events are queued.
    #[must_use]
    pub fn has_smc_events(&self) -> bool {
        !self.smc_events.is_empty()
    }

    /// Return the current number of queued SMC events.
    #[must_use]
    pub fn smc_event_count(&self) -> usize {
        self.smc_events.len()
    }

    /// Borrow all currently queued SMC events without draining them.
    #[must_use]
    pub fn smc_events(&self) -> &[AddrRange] {
        &self.smc_events
    }

    /// Truncate queued SMC events back to `len` (used during fault rollback).
    pub fn truncate_smc_events(&mut self, len: usize) {
        self.smc_events.truncate(len);
    }

    /// Drain and return all queued self-modifying code address ranges.
    pub fn drain_smc_events(&mut self) -> Vec<AddrRange> {
        let events = std::mem::take(&mut self.smc_events);
        if !events.is_empty() && self.dirty_log.active {
            self.dirty_log.evicted_code_page = true;
        }
        events
    }

    /// Capture an `O(RAM / 4 MiB)` copy-on-write snapshot, flushing the write TLB while
    /// keeping the read TLB hot.
    pub fn snapshot(&mut self) -> MemSnapshot {
        self.flush_write_tlb();
        MemSnapshot {
            spaces: self.spaces.clone(),
            check_uninit: self.check_uninit,
            strict_wx: self.strict_wx,
            paging_enabled: self.paging_enabled,
            mmu_mode: self.mmu_mode,
            mte_enabled: self.mte_enabled,
            mte_tags: self.mte_tags.clone(),
        }
    }

    /// Restore memory contents and policy flags from `snap`.
    pub fn restore(&mut self, snap: &MemSnapshot) {
        self.spaces = snap.spaces.clone();
        self.check_uninit = snap.check_uninit;
        self.strict_wx = snap.strict_wx;
        self.paging_enabled = snap.paging_enabled && self.translator.is_some();
        self.mmu_mode = snap.mmu_mode;
        self.mte_enabled = snap.mte_enabled;
        self.mte_tags = snap.mte_tags.clone();
        self.dirty_log.clear();
        self.smc_events.clear();
        self.flush_tlb_all();
    }

    /// Restore non-page policy metadata (`check_uninit`, `strict_wx`, `mte_enabled`, `mte_tags`)
    /// from `snap` with zero allocations or TLB flushes when unchanged (used by
    /// `Emulator::restore_dirty_from`).
    pub(crate) fn restore_metadata_from(&mut self, snap: &MemSnapshot) {
        let mut flush = false;
        if self.check_uninit != snap.check_uninit {
            self.check_uninit = snap.check_uninit;
            flush = true;
        }
        if self.strict_wx != snap.strict_wx {
            self.strict_wx = snap.strict_wx;
        }
        if self.mte_enabled != snap.mte_enabled {
            self.mte_enabled = snap.mte_enabled;
            flush = true;
        }
        if (!self.mte_tags.is_empty() || !snap.mte_tags.is_empty())
            && self.mte_tags != snap.mte_tags
        {
            self.mte_tags.clone_from(&snap.mte_tags);
        }
        if flush {
            self.flush_tlb_all();
        }
    }
}
