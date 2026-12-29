// SPDX-License-Identifier: MIT OR Apache-2.0
//! Cache-line-striped concurrency gates and atomic backing pages for [`super::SharedRamRegion`].
//!
//! Strictly `#![forbid(unsafe_code)]` and `wasm32`-clean. Lock ordering is always:
//! `structural_lock` -> `gates[0]` .. `gates[NUM_GATES - 1]` -> `dir`.
//! Single-cache-line fast reads, single-word fast writes, and aligned single-word CAS acquire
//! only `gates[g].read()` (zero cross-core lock bouncing across disjoint 64-byte cache lines and
//! zero `BTreeMap` lookup once the 4-slot per-gate cache is warm). Structural, snapshot, dirty-log,
//! SMC-arming, CoW, and cross-line operations acquire `structural_lock`, all `gates` in ascending
//! order, and then `dir`.

use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

use super::{PAGE_SIZE, PagePerm};

/// Number of cache-line-aligned striped concurrency gates per [`super::SharedRamRegion`].
pub(super) const NUM_GATES: usize = 64;

/// Log2 of the host cache-line stripe width (`64` bytes).
const CACHE_LINE_SHIFT: u32 = 6;

/// Byte width of one striped cache line (`64` bytes).
pub(super) const CACHE_LINE_BYTES: usize = 1 << CACHE_LINE_SHIFT;

/// Offset mask within a single 64-byte cache line.
const CACHE_LINE_MASK: u64 = (CACHE_LINE_BYTES as u64) - 1;

/// Bitmask mapping a mixed cache-line index into `0..NUM_GATES`.
const GATE_MASK: usize = NUM_GATES - 1;

/// Number of direct-mapped page entries cached inside each gate (power of two).
const GATE_CACHE_SLOTS: usize = 4;

/// Bitmask indexing into [`GateCache::slots`].
const GATE_CACHE_MASK: usize = GATE_CACHE_SLOTS - 1;

/// Byte width of one atomic backing word (`8` bytes).
const WORD_BYTES: usize = core::mem::size_of::<u64>();

/// Log2 of [`WORD_BYTES`] (`3`).
const WORD_SHIFT: usize = 3;

/// Offset mask within an 8-byte little-endian word (`7`).
const WORD_MASK: u64 = (WORD_BYTES as u64) - 1;

/// Number of `AtomicU64` words in one `4 KiB` guest page (`512`).
const PAGE_WORDS: usize = PAGE_SIZE / WORD_BYTES;

/// Bitmask of all bits in one byte (`8`).
const BITS_PER_BYTE: usize = 8;

/// Cache-line-padded `AtomicU64` preventing false sharing between coherence epochs and locks.
#[repr(align(64))]
#[derive(Debug)]
pub(super) struct PaddedAtomicU64 {
    value: AtomicU64,
}

impl PaddedAtomicU64 {
    #[inline]
    pub(super) const fn new(initial: u64) -> Self {
        Self {
            value: AtomicU64::new(initial),
        }
    }

    #[inline]
    pub(super) fn load(&self, order: Ordering) -> u64 {
        self.value.load(order)
    }

    #[inline]
    pub(super) fn fetch_add(&self, delta: u64, order: Ordering) -> u64 {
        self.value.fetch_add(delta, order)
    }
}

/// Conservative `(and, or)` bitwise summary across all `4096` permission bytes of a page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PermSummary {
    pub(super) and: u8,
    pub(super) or: u8,
}

impl PermSummary {
    #[inline]
    pub(super) const fn uniform(bits: u8) -> Self {
        Self {
            and: bits,
            or: bits,
        }
    }

    #[inline]
    pub(super) const fn has_code(self) -> bool {
        (self.or & PagePerm::IN_CODE_CACHE.bits()) != 0
    }
}

/// Result of a single-word compare-and-exchange against [`AtomicPageData`].
#[derive(Clone, Copy, Debug)]
pub(super) struct WordCasOutcome {
    pub(super) succeeded: bool,
    pub(super) previous: [u8; WORD_BYTES],
}

/// `4 KiB` atomic data + immutable-while-shared `4 KiB` byte-permission backing page.
///
/// Guest data bytes are stored packed as `512` little-endian `u64` words so aligned 64-bit
/// accesses compile to a single atomic load/store on 64-bit hosts while staying deterministic on
/// big-endian hosts. Permission bytes are only mutated while holding `all_gates` write locks (and
/// after clearing cached gate `Arc`s for this PFN) via `Arc::make_mut`.
#[repr(C, align(64))]
#[derive(Debug)]
pub(super) struct AtomicPageData {
    data: [AtomicU64; PAGE_WORDS],
    pub(super) perm: [u8; PAGE_SIZE],
}

impl Clone for AtomicPageData {
    fn clone(&self) -> Self {
        // Only invoked while holding all-gates write locks (CoW/slow path) or on immutable
        // frozen snapshot pages, so no concurrent writers exist.
        let data = core::array::from_fn(|i| AtomicU64::new(self.data[i].load(Ordering::Relaxed)));
        Self {
            data,
            perm: self.perm,
        }
    }
}

impl AtomicPageData {
    /// Allocate a zero-filled page with uniform byte permissions `perm`.
    pub(super) fn new_uniform(perm: PagePerm) -> Self {
        Self {
            data: [const { AtomicU64::new(0) }; PAGE_WORDS],
            perm: [perm.bits(); PAGE_SIZE],
        }
    }

    /// Return a mutable raw byte pointer covering the full `4 KiB` atomic payload array.
    ///
    /// Safe because `AtomicU64` wraps `UnsafeCell<u64>` (`#[repr(transparent)]`) and the caller
    /// enforces exclusive access via [`AllGatesGuard`] before dereferencing.
    #[inline]
    pub(super) fn data_mut_ptr(&self) -> *mut u8 {
        (&raw const self.data).cast::<u8>().cast_mut()
    }

    /// Compute the exact `(and, or)` permission summary across all `4096` bytes.
    pub(super) fn perm_summary(&self) -> PermSummary {
        let mut and = u8::MAX;
        let mut or = 0u8;
        for &b in &self.perm {
            and &= b;
            or |= b;
        }
        PermSummary { and, or }
    }

    /// Return `true` when every data byte is zero (only safe without concurrent writers).
    pub(super) fn is_all_zero_relaxed(&self) -> bool {
        self.data.iter().all(|w| w.load(Ordering::Relaxed) == 0)
    }

    /// Read a single data byte without synchronization (caller holds exclusive gates or snapshot).
    #[inline]
    pub(super) fn byte_relaxed(&self, off: usize) -> u8 {
        let word = self.data[off >> WORD_SHIFT].load(Ordering::Relaxed);
        let shift = (off & (WORD_BYTES - 1)) * BITS_PER_BYTE;
        ((word >> shift) & u64::from(u8::MAX)) as u8
    }

    /// Write a single data byte without synchronization (caller holds exclusive gates).
    #[inline]
    pub(super) fn write_byte_relaxed(&self, off: usize, val: u8) {
        let idx = off >> WORD_SHIFT;
        let shift = (off & (WORD_BYTES - 1)) * BITS_PER_BYTE;
        let mask = u64::from(u8::MAX) << shift;
        let old = self.data[idx].load(Ordering::Relaxed);
        let next = (old & !mask) | (u64::from(val) << shift);
        self.data[idx].store(next, Ordering::Relaxed);
    }

    /// Copy `dst.len()` bytes starting at `off` without concurrent writers.
    pub(super) fn copy_out_relaxed(&self, off: usize, dst: &mut [u8]) {
        self.copy_out_ordered(off, dst, Ordering::Relaxed);
    }

    /// Copy `dst.len()` bytes starting at `off` using `Ordering::Acquire` per `u64` word.
    #[inline]
    pub(super) fn copy_out_acquire(&self, off: usize, dst: &mut [u8]) {
        self.copy_out_ordered(off, dst, Ordering::Acquire);
    }

    #[inline]
    fn copy_out_ordered(&self, off: usize, dst: &mut [u8], order: Ordering) {
        if dst.len() == WORD_BYTES && (off & (WORD_BYTES - 1)) == 0 {
            let w = self.data[off >> WORD_SHIFT].load(order).to_le_bytes();
            dst.copy_from_slice(&w);
            return;
        }
        let mut cursor = off;
        let mut done = 0usize;
        while done < dst.len() {
            let lane = cursor & (WORD_BYTES - 1);
            let take = (dst.len() - done).min(WORD_BYTES - lane);
            let bytes = self.data[cursor >> WORD_SHIFT].load(order).to_le_bytes();
            dst[done..done + take].copy_from_slice(&bytes[lane..lane + take]);
            cursor += take;
            done += take;
        }
    }

    /// Atomically write `src` (`1..=8` bytes) wholly contained within one 8-byte word.
    #[inline]
    pub(super) fn write_in_word_atomic(&self, off: usize, src: &[u8]) {
        let idx = off >> WORD_SHIFT;
        let lane = off & (WORD_BYTES - 1);
        if lane == 0 && src.len() == WORD_BYTES {
            let arr = [
                src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7],
            ];
            self.data[idx].store(u64::from_le_bytes(arr), Ordering::Release);
            return;
        }
        let wb = word_mask_and_bits(lane, src);
        let mut cur = self.data[idx].load(Ordering::Acquire);
        loop {
            let next = (cur & !wb.mask) | wb.bits;
            match self.data[idx].compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_prev) => break,
                Err(observed) => cur = observed,
            }
        }
    }

    /// Write `src` starting at `off` while holding exclusive write access to the containing
    /// cache-line gate(s) (no concurrent readers or writers on the touched `u64` words).
    pub(super) fn write_slice_exclusive(&self, off: usize, src: &[u8], order: Ordering) {
        let mut cursor = off;
        let mut done = 0usize;
        while done < src.len() {
            let lane = cursor & (WORD_BYTES - 1);
            let take = (src.len() - done).min(WORD_BYTES - lane);
            let idx = cursor >> WORD_SHIFT;
            if lane == 0 && take == WORD_BYTES {
                let s = &src[done..done + WORD_BYTES];
                let arr = [s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]];
                self.data[idx].store(u64::from_le_bytes(arr), order);
            } else {
                let wb = word_mask_and_bits(lane, &src[done..done + take]);
                let old = self.data[idx].load(Ordering::Relaxed);
                self.data[idx].store((old & !wb.mask) | wb.bits, order);
            }
            cursor += take;
            done += take;
        }
    }

    /// Zero `count` bytes starting at `off` while holding all-gates write locks.
    pub(super) fn fill_zero_relaxed(&self, off: usize, count: usize) {
        let mut cursor = off;
        let end = off + count;
        while cursor < end {
            let lane = cursor & (WORD_BYTES - 1);
            let take = (end - cursor).min(WORD_BYTES - lane);
            let idx = cursor >> WORD_SHIFT;
            if lane == 0 && take == WORD_BYTES {
                self.data[idx].store(0, Ordering::Relaxed);
            } else {
                let mask = byte_span_mask(lane, take);
                let old = self.data[idx].load(Ordering::Relaxed);
                self.data[idx].store(old & !mask, Ordering::Relaxed);
            }
            cursor += take;
        }
    }

    /// Atomically compare-and-exchange `expected.len()` bytes (`<= 8`) wholly inside one `u64`.
    #[inline]
    pub(super) fn compare_exchange_in_word(
        &self,
        off: usize,
        expected: &[u8],
        new: &[u8],
    ) -> WordCasOutcome {
        let idx = off >> WORD_SHIFT;
        let lane = off & (WORD_BYTES - 1);
        let len = expected.len();
        if lane == 0 && len == WORD_BYTES {
            let exp_arr = [
                expected[0],
                expected[1],
                expected[2],
                expected[3],
                expected[4],
                expected[5],
                expected[6],
                expected[7],
            ];
            let new_arr = [
                new[0], new[1], new[2], new[3], new[4], new[5], new[6], new[7],
            ];
            match self.data[idx].compare_exchange(
                u64::from_le_bytes(exp_arr),
                u64::from_le_bytes(new_arr),
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(prev) => WordCasOutcome {
                    succeeded: true,
                    previous: prev.to_le_bytes(),
                },
                Err(prev) => WordCasOutcome {
                    succeeded: false,
                    previous: prev.to_le_bytes(),
                },
            }
        } else {
            let exp_wb = word_mask_and_bits(lane, expected);
            let new_wb = word_mask_and_bits(lane, new);
            let mut cur = self.data[idx].load(Ordering::SeqCst);
            loop {
                let mut previous = [0u8; WORD_BYTES];
                let cur_bytes = cur.to_le_bytes();
                previous[..len].copy_from_slice(&cur_bytes[lane..lane + len]);
                if (cur & exp_wb.mask) != exp_wb.bits {
                    return WordCasOutcome {
                        succeeded: false,
                        previous,
                    };
                }
                let target = (cur & !exp_wb.mask) | new_wb.bits;
                match self.data[idx].compare_exchange_weak(
                    cur,
                    target,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                ) {
                    Ok(_old) => {
                        return WordCasOutcome {
                            succeeded: true,
                            previous,
                        };
                    }
                    Err(observed) => cur = observed,
                }
            }
        }
    }
}

#[inline]
const fn byte_span_mask(lane: usize, len: usize) -> u64 {
    let shift = lane * BITS_PER_BYTE;
    if len == WORD_BYTES {
        u64::MAX
    } else {
        ((1u64 << (len * BITS_PER_BYTE)) - 1) << shift
    }
}

#[derive(Clone, Copy)]
struct WordMaskBits {
    mask: u64,
    bits: u64,
}

#[inline]
fn word_mask_and_bits(lane: usize, bytes: &[u8]) -> WordMaskBits {
    let mut raw = [0u8; WORD_BYTES];
    raw[lane..lane + bytes.len()].copy_from_slice(bytes);
    WordMaskBits {
        mask: byte_span_mask(lane, bytes.len()),
        bits: u64::from_le_bytes(raw),
    }
}

/// Cached materialized page metadata stored inside a [`CacheLineGate`].
#[derive(Debug)]
pub(super) struct GateDataEntry {
    pub(super) page: Arc<AtomicPageData>,
    pub(super) summary: PermSummary,
    pub(super) fast_writable: bool,
}

/// Cached page backing stored inside a [`CacheLineGate`] slot.
#[derive(Debug)]
pub(super) enum GateBacking {
    Zero(u8),
    Data(GateDataEntry),
}

#[derive(Debug)]
struct GateSlot {
    pfn: u64,
    backing: GateBacking,
}

/// Small direct-mapped per-gate cache avoiding global directory locks on repeated accesses.
#[derive(Debug)]
pub(super) struct GateCache {
    slots: [Option<GateSlot>; GATE_CACHE_SLOTS],
}

impl GateCache {
    pub(super) const fn new() -> Self {
        Self {
            slots: [const { None }; GATE_CACHE_SLOTS],
        }
    }

    #[inline]
    pub(super) fn get(&self, pfn: u64) -> Option<&GateBacking> {
        let slot = self.slots[(pfn as usize) & GATE_CACHE_MASK].as_ref()?;
        (slot.pfn == pfn).then_some(&slot.backing)
    }

    #[inline]
    pub(super) fn insert(&mut self, pfn: u64, backing: GateBacking) {
        self.slots[(pfn as usize) & GATE_CACHE_MASK] = Some(GateSlot { pfn, backing });
    }

    #[inline]
    pub(super) fn invalidate_pfn(&mut self, pfn: u64) {
        let idx = (pfn as usize) & GATE_CACHE_MASK;
        if self.slots[idx].as_ref().is_some_and(|s| s.pfn == pfn) {
            self.slots[idx] = None;
        }
    }

    pub(super) fn clear(&mut self) {
        for slot in &mut self.slots {
            *slot = None;
        }
    }
}

/// One 64-byte-aligned striped reader-writer gate protecting disjoint cache lines.
#[repr(align(64))]
#[derive(Debug)]
pub(super) struct CacheLineGate {
    pub(super) lock: RwLock<GateCache>,
}

impl CacheLineGate {
    pub(super) const fn new() -> Self {
        Self {
            lock: RwLock::new(GateCache::new()),
        }
    }
}

/// Write guards for all [`NUM_GATES`] gates acquired in strictly ascending index order.
pub(super) struct AllGatesGuard<'a> {
    guards: [Option<RwLockWriteGuard<'a, GateCache>>; NUM_GATES],
}

impl<'a> AllGatesGuard<'a> {
    pub(super) fn lock_all(gates: &'a [CacheLineGate; NUM_GATES]) -> Self {
        Self {
            guards: core::array::from_fn(|i| Some(write_lock(&gates[i].lock))),
        }
    }

    /// Attempt to acquire write locks on all [`NUM_GATES`] gates without blocking or heap alloc.
    pub(super) fn try_lock_all(gates: &'a [CacheLineGate; NUM_GATES]) -> Option<Self> {
        let mut guards: [Option<RwLockWriteGuard<'a, GateCache>>; NUM_GATES] =
            [const { None }; NUM_GATES];
        for (slot, gate) in guards.iter_mut().zip(gates.iter()) {
            match gate.lock.try_write() {
                Ok(guard) => *slot = Some(guard),
                Err(std::sync::TryLockError::Poisoned(poisoned)) => {
                    *slot = Some(poisoned.into_inner());
                }
                Err(std::sync::TryLockError::WouldBlock) => return None,
            }
        }
        Some(Self { guards })
    }

    pub(super) fn invalidate_pfn(&mut self, pfn: u64) {
        for g in self.guards.iter_mut().flatten() {
            g.invalidate_pfn(pfn);
        }
    }

    pub(super) fn clear_all(&mut self) {
        for g in self.guards.iter_mut().flatten() {
            g.clear();
        }
    }
}

/// Map a region byte offset to its striped gate index, mixing line and page bits so both
/// consecutive 64-byte cache lines and consecutive `4 KiB` pages spread across distinct gates.
#[inline]
pub(super) const fn gate_index(offset: u64) -> usize {
    let line = offset >> CACHE_LINE_SHIFT;
    ((line ^ (line >> CACHE_LINE_SHIFT) ^ (line >> (CACHE_LINE_SHIFT * 2))) as usize) & GATE_MASK
}

/// Return `true` when `[offset, offset + len)` (`len > 0`) fits inside one 64-byte cache line.
#[inline]
pub(super) const fn fits_single_line(offset: u64, len: usize) -> bool {
    len <= CACHE_LINE_BYTES && ((offset & CACHE_LINE_MASK) as usize) + len <= CACHE_LINE_BYTES
}

/// Return `true` when `[offset, offset + len)` fits inside one aligned 8-byte word.
#[inline]
pub(super) const fn fits_single_word(offset: u64, len: usize) -> bool {
    len <= WORD_BYTES && ((offset & WORD_MASK) as usize) + len <= WORD_BYTES
}

/// Return `true` when a page summary allows lock-free in-place data writes.
#[inline]
pub(super) const fn summary_is_fast_writable(summary: PermSummary) -> bool {
    let req = PagePerm::MAP.bits() | PagePerm::WRITE.bits() | PagePerm::INIT.bits();
    let slow = PagePerm::WRITE_WATCH.bits() | PagePerm::IN_CODE_CACHE.bits();
    (summary.and & req) == req && (summary.or & slow) == 0
}

#[inline]
pub(super) fn lock_mutex<T>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
    match lock.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

#[inline]
pub(super) fn read_lock<T>(lock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    match lock.read() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

#[inline]
pub(super) fn write_lock<T>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    match lock.write() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}
