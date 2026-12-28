//! Clean-room drop-in heap allocator (`Redzone`, `GuardPage`, `GuardPageUnderflow`, `Native`)
//! with coalescing freelist, bounded FIFO quarantine, poison bytes, and fast `mem*`/`str*` helpers.
//!
//! Strictly `#![forbid(unsafe_code)]`, deterministic (`BTreeMap`/`VecDeque`), and
//! `wasm32-unknown-unknown`-compatible.

use std::collections::{BTreeMap, VecDeque};

use gndli_core::{Address, AddressSpaceId};
use serde::{Deserialize, Serialize};

use crate::error::{EmuExit, MemAccessFault, MemFaultKind, SanitizerKind};
use crate::mem::{PAGE_MASK, PAGE_SIZE, PagePerm, SoftMmu};

/// Poison byte written into freshly allocated (uninitialized) `malloc`/`realloc` payloads.
pub const POISON_UNINIT: u8 = 0xbe;

/// Poison byte written into freed payloads before entering quarantine.
pub const POISON_FREED: u8 = 0xfe;

/// Poison byte written into leading/trailing redzones and guard-page slack bytes.
pub const POISON_REDZONE: u8 = 0xfa;

/// Default redzone padding in bytes on each side of a `Redzone`-mode allocation.
pub const DEFAULT_DROPIN_REDZONE: u64 = 16;

/// Default bounded FIFO quarantine depth (number of freed allocations retained before reuse).
pub const DEFAULT_DROPIN_QUARANTINE: usize = 256;

/// Default bounded FIFO quarantine total payload+raw byte cap (`16 MiB`).
pub const DEFAULT_DROPIN_QUARANTINE_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum byte length accepted by a single fast `mem*`/`str*` helper call (`256 MiB`).
pub const MAX_FAST_MEM_OP: u64 = 256 * 1024 * 1024;

/// Isolation policy used by [`DropInAllocator`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DropInAllocatorMode {
    /// Tight coalescing allocator with no redzones or guard pages.
    Native,
    /// Leading and trailing byte-granular redzones (`0xFA`) with no R/W/X permissions,
    /// poison fill (`0xBE` uninit, `0xFE` freed), and FIFO quarantine.
    #[default]
    Redzone,
    /// Right-aligned allocation backed immediately by a `PagePerm::empty()` trailing guard page
    /// (plus `PagePerm::empty()` slack bytes for exact `+0` OOB detection).
    GuardPage,
    /// Left-aligned allocation placed immediately after a `PagePerm::empty()` leading guard page
    /// (plus `PagePerm::empty()` trailing slack bytes for exact `-1` underflow detection).
    GuardPageUnderflow,
}

/// Configuration knobs for [`DropInAllocator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DropInAllocatorConfig {
    /// Isolation mode.
    pub mode: DropInAllocatorMode,
    /// Minimum redzone padding in bytes on each side in [`DropInAllocatorMode::Redzone`].
    pub redzone: u64,
    /// Maximum number of freed chunks held in FIFO quarantine before coalescing back to the freelist.
    pub quarantine_limit: usize,
    /// Maximum total raw bytes held in FIFO quarantine before evicting the oldest chunk.
    pub quarantine_bytes_limit: u64,
    /// Fill freshly allocated payloads with [`POISON_UNINIT`] (`0xBE`) and freed payloads with
    /// [`POISON_FREED`] (`0xFE`).
    pub poison: bool,
}

impl Default for DropInAllocatorConfig {
    fn default() -> Self {
        Self {
            mode: DropInAllocatorMode::Redzone,
            redzone: DEFAULT_DROPIN_REDZONE,
            quarantine_limit: DEFAULT_DROPIN_QUARANTINE,
            quarantine_bytes_limit: DEFAULT_DROPIN_QUARANTINE_BYTES,
            poison: true,
        }
    }
}

/// Metadata tracking one live or quarantined allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct DropInChunk {
    raw_start: u64,
    raw_end: u64,
    user_ptr: u64,
    user_size: u64,
}

/// Coalescing, quarantine-backed drop-in guest heap allocator operating on [`SoftMmu`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DropInAllocator {
    space: AddressSpaceId,
    base: u64,
    limit: u64,
    config: DropInAllocatorConfig,
    /// Free raw intervals keyed by start address -> byte length (strictly disjoint & coalesced).
    free_list: BTreeMap<u64, u64>,
    live: BTreeMap<u64, DropInChunk>,
    quarantine: VecDeque<DropInChunk>,
    quarantined_by_ptr: BTreeMap<u64, DropInChunk>,
    quarantine_bytes: u64,
}

impl DropInAllocator {
    /// Create a new drop-in allocator managing `[base, base + size)` in `space` using `mode`.
    #[must_use]
    pub fn new(space: AddressSpaceId, base: u64, size: u64, mode: DropInAllocatorMode) -> Self {
        let cfg = match mode {
            DropInAllocatorMode::Native => DropInAllocatorConfig {
                mode,
                redzone: 0,
                quarantine_limit: 0,
                quarantine_bytes_limit: 0,
                poison: false,
            },
            DropInAllocatorMode::Redzone
            | DropInAllocatorMode::GuardPage
            | DropInAllocatorMode::GuardPageUnderflow => DropInAllocatorConfig {
                mode,
                ..DropInAllocatorConfig::default()
            },
        };
        Self::with_config(space, base, size, cfg)
    }

    /// Create a new drop-in allocator with explicit [`DropInAllocatorConfig`].
    #[must_use]
    pub fn with_config(
        space: AddressSpaceId,
        base: u64,
        size: u64,
        mut config: DropInAllocatorConfig,
    ) -> Self {
        if config.mode == DropInAllocatorMode::Redzone {
            config.redzone = config.redzone.max(8);
        }
        let aligned_base = align_up_u64(base, PAGE_SIZE as u64).unwrap_or(base);
        let raw_limit = base.saturating_add(size);
        let limit = raw_limit & !PAGE_MASK;
        let mut free_list = BTreeMap::new();
        if limit > aligned_base {
            free_list.insert(aligned_base, limit - aligned_base);
        }
        Self {
            space,
            base: aligned_base,
            limit: limit.max(aligned_base),
            config,
            free_list,
            live: BTreeMap::new(),
            quarantine: VecDeque::new(),
            quarantined_by_ptr: BTreeMap::new(),
            quarantine_bytes: 0,
        }
    }

    /// Return the configured [`DropInAllocatorMode`].
    #[must_use]
    pub const fn mode(&self) -> DropInAllocatorMode {
        self.config.mode
    }

    /// Return the active [`DropInAllocatorConfig`].
    #[must_use]
    pub const fn config(&self) -> &DropInAllocatorConfig {
        &self.config
    }

    /// Return the managed address space.
    #[must_use]
    pub const fn space(&self) -> AddressSpaceId {
        self.space
    }

    /// Return the page-aligned heap base address.
    #[must_use]
    pub const fn base(&self) -> u64 {
        self.base
    }

    /// Return the exclusive heap upper bound.
    #[must_use]
    pub const fn limit(&self) -> u64 {
        self.limit
    }

    /// Return the number of currently live allocations.
    #[must_use]
    pub fn live_count(&self) -> usize {
        self.live.len()
    }

    /// Return the number of currently quarantined (freed) allocations.
    #[must_use]
    pub fn quarantine_count(&self) -> usize {
        self.quarantine.len()
    }

    /// Return the total raw bytes currently retained in FIFO quarantine.
    #[must_use]
    pub const fn quarantine_bytes(&self) -> u64 {
        self.quarantine_bytes
    }

    /// Return the number of coalesced free intervals on the freelist.
    #[must_use]
    pub fn free_block_count(&self) -> usize {
        self.free_list.len()
    }

    /// Return total bytes currently available on the freelist.
    #[must_use]
    pub fn free_bytes(&self) -> u64 {
        self.free_list.values().copied().sum()
    }

    /// Return `true` if `ptr` is the start of a currently live allocation.
    #[must_use]
    pub fn is_live(&self, ptr: u64) -> bool {
        self.live.contains_key(&ptr)
    }

    /// Return the requested payload size of a currently live allocation, if any.
    #[must_use]
    pub fn allocation_size(&self, ptr: u64) -> Option<u64> {
        self.live.get(&ptr).map(|c| c.user_size)
    }

    /// Return all currently live `(user_ptr, user_size)` allocations sorted by ascending address.
    #[must_use]
    pub fn live_allocations(&self) -> Vec<(u64, u64)> {
        self.live
            .values()
            .map(|c| (c.user_ptr, c.user_size))
            .collect()
    }

    /// Evict all quarantined chunks immediately, returning and coalescing their regions on the freelist.
    pub fn flush_quarantine(&mut self) -> usize {
        let mut evicted = 0usize;
        while let Some(chunk) = self.quarantine.pop_front() {
            let _removed = self.quarantined_by_ptr.remove(&chunk.user_ptr);
            let len = chunk.raw_end.saturating_sub(chunk.raw_start);
            self.quarantine_bytes = self.quarantine_bytes.saturating_sub(len);
            self.free_list_insert_coalesce(chunk.raw_start, len);
            evicted += 1;
        }
        evicted
    }

    /// Allocate `size` bytes with default alignment (`16` bytes, or `1` when `size == 0` in guard mode).
    pub fn malloc(&mut self, mmu: &mut SoftMmu, size: u64) -> Result<u64, EmuExit> {
        self.alloc_inner(mmu, size, 16, false)
    }

    /// Allocate and zero-initialize `nmemb * size` bytes, returning `Err` on overflow or OOM.
    pub fn calloc(&mut self, mmu: &mut SoftMmu, nmemb: u64, size: u64) -> Result<u64, EmuExit> {
        let total = nmemb
            .checked_mul(size)
            .ok_or_else(|| EmuExit::HostTrap("drop-in calloc size overflow".to_string()))?;
        self.alloc_inner(mmu, total, 16, true)
    }

    /// Allocate `size` bytes aligned to `align` (must be a non-zero power of two).
    pub fn aligned_alloc(
        &mut self,
        mmu: &mut SoftMmu,
        align: u64,
        size: u64,
    ) -> Result<u64, EmuExit> {
        if !align.is_power_of_two() {
            return Err(EmuExit::HostTrap(format!(
                "drop-in aligned_alloc alignment ({align}) must be a power of two"
            )));
        }
        self.alloc_inner(mmu, size, align, false)
    }

    /// Resize `ptr` to `new_size` bytes.
    ///
    /// - `ptr == 0` behaves as [`Self::malloc`].
    /// - `new_size == 0` frees `ptr` and returns `0`.
    pub fn realloc(
        &mut self,
        mmu: &mut SoftMmu,
        ptr: u64,
        new_size: u64,
        pc: Address,
    ) -> Result<u64, EmuExit> {
        if ptr == 0 {
            return self.malloc(mmu, new_size);
        }
        if new_size == 0 {
            self.free(mmu, ptr, pc)?;
            return Ok(0);
        }
        let Some(&old_chunk) = self.live.get(&ptr) else {
            return Err(self.invalid_free_trap(ptr, pc));
        };
        let new_ptr = self.alloc_inner(mmu, new_size, 16, false)?;
        let copy_len = old_chunk.user_size.min(new_size);
        if copy_len > 0 {
            copy_payload_preserving_init(mmu, self.space, new_ptr, ptr, copy_len)
                .map_err(MemAccessFault::into_emu_exit)?;
        }
        self.free(mmu, ptr, pc)?;
        Ok(new_ptr)
    }

    /// Free `ptr`, poisoning its payload bytes with [`POISON_FREED`] (`0xFE`), revoking all
    /// guest permissions (`PagePerm::empty()`), and pushing it into FIFO quarantine (or directly
    /// coalescing it back into the freelist when `quarantine_limit == 0`).
    pub fn free(&mut self, mmu: &mut SoftMmu, ptr: u64, pc: Address) -> Result<(), EmuExit> {
        if ptr == 0 {
            return Ok(());
        }
        let Some(chunk) = self.live.remove(&ptr) else {
            return Err(self.invalid_free_trap(ptr, pc));
        };
        if chunk.user_size > 0 {
            let user_addr = Address::new(self.space, chunk.user_ptr);
            if self.config.poison {
                fill_raw_pattern(mmu, user_addr, chunk.user_size, POISON_FREED, false)
                    .map_err(MemAccessFault::into_emu_exit)?;
            }
            mmu.protect_range(user_addr, chunk.user_size, PagePerm::empty())
                .map_err(MemAccessFault::into_emu_exit)?;
        }
        let raw_len = chunk.raw_end.saturating_sub(chunk.raw_start);
        if self.config.quarantine_limit == 0 || self.config.quarantine_bytes_limit == 0 {
            self.free_list_insert_coalesce(chunk.raw_start, raw_len);
            return Ok(());
        }
        self.quarantined_by_ptr.insert(chunk.user_ptr, chunk);
        self.quarantine.push_back(chunk);
        self.quarantine_bytes = self.quarantine_bytes.saturating_add(raw_len);
        while self.quarantine.len() > self.config.quarantine_limit
            || (self.quarantine_bytes > self.config.quarantine_bytes_limit
                && self.quarantine.len() > 1)
        {
            if let Some(evicted) = self.quarantine.pop_front() {
                let _removed = self.quarantined_by_ptr.remove(&evicted.user_ptr);
                let elen = evicted.raw_end.saturating_sub(evicted.raw_start);
                self.quarantine_bytes = self.quarantine_bytes.saturating_sub(elen);
                self.free_list_insert_coalesce(evicted.raw_start, elen);
            }
        }
        Ok(())
    }

    /// Classify a faulting address `addr` as UAF or heap OOB if it falls inside a tracked
    /// quarantined chunk or a live allocation's redzone / guard page.
    #[must_use]
    pub fn classify_fault(&self, addr: Address) -> Option<(SanitizerKind, String)> {
        if addr.space != self.space {
            return None;
        }
        let off = addr.offset;
        if let Some((_, chunk)) = self.quarantined_by_ptr.range(..=off).next_back()
            && off >= chunk.user_ptr
            && off < chunk.user_ptr.saturating_add(chunk.user_size)
        {
            return Some((
                SanitizerKind::AsanUseAfterFree,
                format!(
                    "use-after-free at {off:#x} (offset {} inside freed {}-byte block at {:#x})",
                    off - chunk.user_ptr,
                    chunk.user_size,
                    chunk.user_ptr
                ),
            ));
        }
        if let Some((_, chunk)) = self.live.range(..=off).next_back()
            && off >= chunk.raw_start
            && off < chunk.raw_end
        {
            let user_end = chunk.user_ptr.saturating_add(chunk.user_size);
            if off >= user_end {
                return Some((
                    SanitizerKind::AsanOutOfBounds,
                    format!(
                        "heap-buffer-overflow at {off:#x} ({} byte(s) right of {}-byte block at {:#x})",
                        off - user_end,
                        chunk.user_size,
                        chunk.user_ptr
                    ),
                ));
            }
        }
        if let Some((_, chunk)) = self.live.range(off..).next()
            && off >= chunk.raw_start
            && off < chunk.user_ptr
        {
            return Some((
                SanitizerKind::AsanOutOfBounds,
                format!(
                    "heap-buffer-underflow at {off:#x} ({} byte(s) left of {}-byte block at {:#x})",
                    chunk.user_ptr - off,
                    chunk.user_size,
                    chunk.user_ptr
                ),
            ));
        }
        None
    }

    fn alloc_inner(
        &mut self,
        mmu: &mut SoftMmu,
        size: u64,
        align: u64,
        zero: bool,
    ) -> Result<u64, EmuExit> {
        let page = PAGE_SIZE as u64;
        let chunk = match self.config.mode {
            DropInAllocatorMode::Native => {
                let eff_align = align.max(16);
                let body = size.max(1);
                let raw_len = align_up_u64(body, 16)
                    .ok_or_else(|| EmuExit::HostTrap("drop-in alloc size overflow".to_string()))?;
                let raw_start = self
                    .free_list_alloc(raw_len, eff_align)
                    .ok_or_else(|| EmuExit::HostTrap("drop-in heap exhausted".to_string()))?;
                DropInChunk {
                    raw_start,
                    raw_end: raw_start + raw_len,
                    user_ptr: raw_start,
                    user_size: size,
                }
            }
            DropInAllocatorMode::Redzone => {
                let eff_align = align.max(16);
                let rz = self.config.redzone;
                let lead = align_up_u64(rz, eff_align)
                    .ok_or_else(|| EmuExit::HostTrap("drop-in redzone overflow".to_string()))?;
                let body_plus_trail = size
                    .checked_add(rz.max(1))
                    .and_then(|v| align_up_u64(v, 16))
                    .ok_or_else(|| EmuExit::HostTrap("drop-in alloc size overflow".to_string()))?;
                let raw_len = lead
                    .checked_add(body_plus_trail)
                    .ok_or_else(|| EmuExit::HostTrap("drop-in alloc size overflow".to_string()))?;
                let raw_start = self
                    .free_list_alloc(raw_len, eff_align)
                    .ok_or_else(|| EmuExit::HostTrap("drop-in heap exhausted".to_string()))?;
                DropInChunk {
                    raw_start,
                    raw_end: raw_start + raw_len,
                    user_ptr: raw_start + lead,
                    user_size: size,
                }
            }
            DropInAllocatorMode::GuardPage => {
                let eff_align = align.max(1);
                let min_span = size
                    .max(1)
                    .checked_add(eff_align.saturating_sub(1))
                    .ok_or_else(|| EmuExit::HostTrap("drop-in guard size overflow".to_string()))?;
                let payload_bytes = align_up_u64(min_span, page)
                    .ok_or_else(|| EmuExit::HostTrap("drop-in guard size overflow".to_string()))?;
                let raw_len = payload_bytes
                    .checked_add(page)
                    .ok_or_else(|| EmuExit::HostTrap("drop-in guard size overflow".to_string()))?;
                let slot_align = eff_align.max(page);
                let raw_start = self
                    .free_list_alloc(raw_len, slot_align)
                    .ok_or_else(|| EmuExit::HostTrap("drop-in heap exhausted".to_string()))?;
                let guard_after = raw_start + payload_bytes;
                let user_ptr = (guard_after - size) & !(eff_align - 1);
                DropInChunk {
                    raw_start,
                    raw_end: guard_after + page,
                    user_ptr,
                    user_size: size,
                }
            }
            DropInAllocatorMode::GuardPageUnderflow => {
                let eff_align = align.max(1);
                let payload_bytes = align_up_u64(size.max(1), page)
                    .ok_or_else(|| EmuExit::HostTrap("drop-in guard size overflow".to_string()))?;
                let lead_bytes = align_up_u64(page, eff_align)
                    .ok_or_else(|| EmuExit::HostTrap("drop-in guard size overflow".to_string()))?;
                let raw_len = lead_bytes
                    .checked_add(payload_bytes)
                    .ok_or_else(|| EmuExit::HostTrap("drop-in guard size overflow".to_string()))?;
                let slot_align = eff_align.max(page);
                let raw_start = self
                    .free_list_alloc(raw_len, slot_align)
                    .ok_or_else(|| EmuExit::HostTrap("drop-in heap exhausted".to_string()))?;
                DropInChunk {
                    raw_start,
                    raw_end: raw_start + raw_len,
                    user_ptr: raw_start + lead_bytes,
                    user_size: size,
                }
            }
        };

        if let Err(err) = self.setup_chunk_pages(mmu, chunk, zero) {
            self.free_list_insert_coalesce(chunk.raw_start, chunk.raw_end - chunk.raw_start);
            return Err(err);
        }

        self.live.insert(chunk.user_ptr, chunk);
        Ok(chunk.user_ptr)
    }

    fn setup_chunk_pages(
        &self,
        mmu: &mut SoftMmu,
        chunk: DropInChunk,
        zero: bool,
    ) -> Result<(), EmuExit> {
        let page = PAGE_SIZE as u64;
        let raw_len = chunk.raw_end - chunk.raw_start;
        // Establish guard/redzone regions first with `PagePerm::empty()` (no R/W/X).
        if chunk.user_ptr > chunk.raw_start {
            let lead_len = chunk.user_ptr - chunk.raw_start;
            let lead_addr = Address::new(self.space, chunk.raw_start);
            mmu.map_range(lead_addr, lead_len, PagePerm::empty())
                .map_err(MemAccessFault::into_emu_exit)?;
            if self.config.poison {
                let poison_len = if self.config.mode == DropInAllocatorMode::Redzone {
                    lead_len
                } else {
                    lead_len.min(page)
                };
                fill_raw_pattern(
                    mmu,
                    Address::new(self.space, chunk.user_ptr - poison_len),
                    poison_len,
                    POISON_REDZONE,
                    false,
                )
                .map_err(MemAccessFault::into_emu_exit)?;
            }
        }
        let user_end = chunk.user_ptr + chunk.user_size;
        if chunk.raw_end > user_end {
            let trail_len = chunk.raw_end - user_end;
            let trail_addr = Address::new(self.space, user_end);
            mmu.map_range(trail_addr, trail_len, PagePerm::empty())
                .map_err(MemAccessFault::into_emu_exit)?;
            if self.config.poison && self.config.mode == DropInAllocatorMode::Redzone {
                fill_raw_pattern(mmu, trail_addr, trail_len, POISON_REDZONE, false)
                    .map_err(MemAccessFault::into_emu_exit)?;
            } else if self.config.poison {
                let slack = (trail_len).min(page);
                fill_raw_pattern(mmu, trail_addr, slack, POISON_REDZONE, false)
                    .map_err(MemAccessFault::into_emu_exit)?;
            }
        }

        // Map user payload RW (INIT only when zeroed by `calloc`, preserving MSan checking on `malloc`).
        if chunk.user_size > 0 {
            let user_addr = Address::new(self.space, chunk.user_ptr);
            let perm = if zero {
                PagePerm::RW | PagePerm::INIT
            } else {
                PagePerm::RW
            };
            mmu.map_range(user_addr, chunk.user_size, perm)
                .map_err(MemAccessFault::into_emu_exit)?;
            if !zero && self.config.poison {
                fill_raw_pattern(mmu, user_addr, chunk.user_size, POISON_UNINIT, false)
                    .map_err(MemAccessFault::into_emu_exit)?;
            }
        } else if self.config.mode == DropInAllocatorMode::Native && raw_len > 0 {
            mmu.map_range(
                Address::new(self.space, chunk.raw_start),
                raw_len,
                PagePerm::empty(),
            )
            .map_err(MemAccessFault::into_emu_exit)?;
        }
        Ok(())
    }

    fn invalid_free_trap(&self, ptr: u64, pc: Address) -> EmuExit {
        if self.quarantined_by_ptr.contains_key(&ptr) {
            EmuExit::SanitizerTrap {
                kind: SanitizerKind::AsanDoubleFree,
                addr: Address::new(self.space, ptr),
                detail: format!("double free of {ptr:#x} at {pc}"),
            }
        } else {
            EmuExit::SanitizerTrap {
                kind: SanitizerKind::AsanInvalidFree,
                addr: Address::new(self.space, ptr),
                detail: format!("free of untracked pointer {ptr:#x} at {pc}"),
            }
        }
    }

    fn free_list_alloc(&mut self, len: u64, align: u64) -> Option<u64> {
        let mut chosen: Option<(u64, u64, u64)> = None;
        for (&start, &blk_len) in &self.free_list {
            let end = start.checked_add(blk_len)?;
            let aligned = align_up_u64(start, align)?;
            let req_end = aligned.checked_add(len)?;
            if req_end <= end {
                chosen = Some((start, blk_len, aligned));
                break;
            }
        }
        let (start, blk_len, aligned) = chosen?;
        let _removed = self.free_list.remove(&start);
        let end = start + blk_len;
        if aligned > start {
            self.free_list.insert(start, aligned - start);
        }
        let after = aligned + len;
        if end > after {
            self.free_list.insert(after, end - after);
        }
        Some(aligned)
    }

    fn free_list_insert_coalesce(&mut self, mut start: u64, mut len: u64) {
        if len == 0 {
            return;
        }
        if let Some((&prev_start, &prev_len)) = self.free_list.range(..=start).next_back()
            && prev_start.saturating_add(prev_len) == start
        {
            let _removed = self.free_list.remove(&prev_start);
            start = prev_start;
            len = len.saturating_add(prev_len);
        }
        let end = start.saturating_add(len);
        if let Some(&next_len) = self.free_list.get(&end) {
            let _removed = self.free_list.remove(&end);
            len = len.saturating_add(next_len);
        }
        let _prev = self.free_list.insert(start, len);
    }
}

/// Fast chunked guest `memcpy(dst, src, n)` returning `dst`.
pub fn guest_memcpy(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    dst: u64,
    src: u64,
    n: u64,
) -> Result<u64, MemAccessFault> {
    if n == 0 || dst == src {
        return Ok(dst);
    }
    check_bulk_len(space, dst, n)?;
    let mut buf = [0u8; PAGE_SIZE];
    let mut done = 0u64;
    while done < n {
        let take = (n - done).min(PAGE_SIZE as u64) as usize;
        mmu.read_bytes(Address::new(space, src + done), &mut buf[..take])?;
        mmu.write_bytes(Address::new(space, dst + done), &buf[..take])?;
        done += take as u64;
    }
    Ok(dst)
}

/// Fast chunked overlap-safe guest `memmove(dst, src, n)` returning `dst`.
pub fn guest_memmove(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    dst: u64,
    src: u64,
    n: u64,
) -> Result<u64, MemAccessFault> {
    if n == 0 || dst == src {
        return Ok(dst);
    }
    check_bulk_len(space, dst, n)?;
    if dst > src && dst < src.saturating_add(n) {
        let mut buf = [0u8; PAGE_SIZE];
        let mut rem = n;
        while rem > 0 {
            let take = rem.min(PAGE_SIZE as u64) as usize;
            let off = rem - take as u64;
            mmu.read_bytes(Address::new(space, src + off), &mut buf[..take])?;
            mmu.write_bytes(Address::new(space, dst + off), &buf[..take])?;
            rem = off;
        }
        Ok(dst)
    } else {
        guest_memcpy(mmu, space, dst, src, n)
    }
}

/// Fast chunked guest `memset(dst, byte, n)` returning `dst`.
pub fn guest_memset(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    dst: u64,
    byte: u8,
    n: u64,
) -> Result<u64, MemAccessFault> {
    if n == 0 {
        return Ok(dst);
    }
    check_bulk_len(space, dst, n)?;
    let buf = [byte; PAGE_SIZE];
    let mut done = 0u64;
    while done < n {
        let take = (n - done).min(PAGE_SIZE as u64) as usize;
        mmu.write_bytes(Address::new(space, dst + done), &buf[..take])?;
        done += take as u64;
    }
    Ok(dst)
}

/// Fast chunked guest `memcmp(a, b, n)` returning `< 0`, `0`, or `> 0`.
pub fn guest_memcmp(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    a: u64,
    b: u64,
    n: u64,
) -> Result<i32, MemAccessFault> {
    if n == 0 || a == b {
        return Ok(0);
    }
    check_bulk_len(space, a, n)?;
    let mut ba = [0u8; PAGE_SIZE];
    let mut bb = [0u8; PAGE_SIZE];
    let mut done = 0u64;
    while done < n {
        let take = (n - done).min(PAGE_SIZE as u64) as usize;
        mmu.read_bytes(Address::new(space, a + done), &mut ba[..take])?;
        mmu.read_bytes(Address::new(space, b + done), &mut bb[..take])?;
        for i in 0..take {
            if ba[i] != bb[i] {
                return Ok(i32::from(ba[i]) - i32::from(bb[i]));
            }
        }
        done += take as u64;
    }
    Ok(0)
}

/// Fast guest `strlen(s)` scanning whole readable pages when safe and falling back to
/// single-byte checked reads near sub-page redzones.
pub fn guest_strlen(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    s: u64,
) -> Result<u64, MemAccessFault> {
    let mut len = 0u64;
    while len < MAX_FAST_MEM_OP {
        let cur = s.checked_add(len).ok_or(MemAccessFault::Fault {
            addr: Address::new(space, s),
            kind: MemFaultKind::AddressOverflow,
        })?;
        let pfn = cur >> 12;
        let off = (cur & PAGE_MASK) as usize;
        if let Some(page) = mmu.fast_page_read(space, pfn) {
            let slice = &page.data[off..];
            if let Some(pos) = slice.iter().position(|&b| b == 0) {
                return Ok(len + pos as u64);
            }
            len += slice.len() as u64;
        } else {
            let mut byte = [0u8; 1];
            mmu.read_bytes(Address::new(space, cur), &mut byte)?;
            if byte[0] == 0 {
                return Ok(len);
            }
            len += 1;
        }
    }
    Err(MemAccessFault::Fault {
        addr: Address::new(space, s),
        kind: MemFaultKind::AddressOverflow,
    })
}

/// Fast guest `strcmp(a, b)` returning `< 0`, `0`, or `> 0` (stops at the first differing byte
/// or NUL terminator without reading past sub-page redzones).
pub fn guest_strcmp(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    a: u64,
    b: u64,
) -> Result<i32, MemAccessFault> {
    let mut off = 0u64;
    while off < MAX_FAST_MEM_OP {
        let ca = a.checked_add(off).ok_or(MemAccessFault::Fault {
            addr: Address::new(space, a),
            kind: MemFaultKind::AddressOverflow,
        })?;
        let cb = b.checked_add(off).ok_or(MemAccessFault::Fault {
            addr: Address::new(space, b),
            kind: MemFaultKind::AddressOverflow,
        })?;
        if let (Some(pa), Some(pb)) = (
            mmu.fast_page_read(space, ca >> 12),
            mmu.fast_page_read(space, cb >> 12),
        ) {
            let oa = (ca & PAGE_MASK) as usize;
            let ob = (cb & PAGE_MASK) as usize;
            let span = (PAGE_SIZE - oa).min(PAGE_SIZE - ob);
            for i in 0..span {
                let x = pa.data[oa + i];
                let y = pb.data[ob + i];
                if x != y {
                    return Ok(i32::from(x) - i32::from(y));
                }
                if x == 0 {
                    return Ok(0);
                }
            }
            off += span as u64;
        } else {
            let mut x = [0u8; 1];
            let mut y = [0u8; 1];
            mmu.read_bytes(Address::new(space, ca), &mut x)?;
            mmu.read_bytes(Address::new(space, cb), &mut y)?;
            if x[0] != y[0] {
                return Ok(i32::from(x[0]) - i32::from(y[0]));
            }
            if x[0] == 0 {
                return Ok(0);
            }
            off += 1;
        }
    }
    Err(MemAccessFault::Fault {
        addr: Address::new(space, a),
        kind: MemFaultKind::AddressOverflow,
    })
}

/// Fast guest `strcpy(dst, src)` (copies trailing NUL) returning `dst`.
pub fn guest_strcpy(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    dst: u64,
    src: u64,
) -> Result<u64, MemAccessFault> {
    let len = guest_strlen(mmu, space, src)?;
    let total = len.checked_add(1).ok_or(MemAccessFault::Fault {
        addr: Address::new(space, src),
        kind: MemFaultKind::AddressOverflow,
    })?;
    guest_memcpy(mmu, space, dst, src, total)
}

fn check_bulk_len(space: AddressSpaceId, addr: u64, n: u64) -> Result<(), MemAccessFault> {
    if n > MAX_FAST_MEM_OP {
        return Err(MemAccessFault::Fault {
            addr: Address::new(space, addr),
            kind: MemFaultKind::InvalidSize,
        });
    }
    Ok(())
}

fn copy_payload_preserving_init(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    dst: u64,
    src: u64,
    len: u64,
) -> Result<(), MemAccessFault> {
    let init_bit = PagePerm::INIT.bits();
    let mut data_buf = [0u8; PAGE_SIZE];
    let mut init_buf = [false; PAGE_SIZE];
    let mut done = 0u64;
    while done < len {
        let cur_src = src + done;
        let off = (cur_src & PAGE_MASK) as usize;
        let take = ((len - done) as usize).min(PAGE_SIZE - off);
        mmu.read_phys_raw(Address::new(space, cur_src), &mut data_buf[..take])?;
        if let Some(perms) = mmu.page_perm_slice(space, cur_src >> 12) {
            for i in 0..take {
                init_buf[i] = (perms[off + i] & init_bit) != 0;
            }
        } else {
            init_buf[..take].fill(false);
        }
        let all_init = init_buf[..take].iter().all(|&b| b);
        mmu.write_bytes_raw(Address::new(space, dst + done), &data_buf[..take], all_init)?;
        if !all_init {
            let mut i = 0usize;
            while i < take {
                if !init_buf[i] {
                    i += 1;
                    continue;
                }
                let start = i;
                while i < take && init_buf[i] {
                    i += 1;
                }
                mmu.set_init_range(
                    Address::new(space, dst + done + start as u64),
                    (i - start) as u64,
                    true,
                )?;
            }
        }
        done += take as u64;
    }
    Ok(())
}

fn fill_raw_pattern(
    mmu: &mut SoftMmu,
    addr: Address,
    len: u64,
    byte: u8,
    mark_init: bool,
) -> Result<(), MemAccessFault> {
    let pat = [byte; PAGE_SIZE];
    let mut done = 0u64;
    while done < len {
        let take = (len - done).min(PAGE_SIZE as u64) as usize;
        mmu.write_bytes_raw(
            Address::new(addr.space, addr.offset + done),
            &pat[..take],
            mark_init,
        )?;
        done += take as u64;
    }
    Ok(())
}

#[inline]
const fn align_up_u64(val: u64, align: u64) -> Option<u64> {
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
