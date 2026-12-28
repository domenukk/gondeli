// SPDX-License-Identifier: MIT OR Apache-2.0
//! Lock-free-friendly sparse 2-level radix shadow plane ([`AtomicShadowPlane`]).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

use gndli_core::{FastMap, ShadowTagMode, new_fast_map};
use serde::{Deserialize, Serialize};

use crate::error::EmuError;
use crate::mem::{L1_ENTRIES, L1_SHIFT, PAGE_MASK, PAGE_SHIFT, PAGE_SIZE};

/// Number of packed `AtomicU8` bytes backing one 4 KiB guest page in [`ShadowTagMode::BitExact`].
pub const BITEXACT_PAGE_BYTES: usize = PAGE_SIZE / 8;

/// Number of `AtomicU32` entries backing one 4 KiB guest page in `LabelU32` / `ConcolicSymId`.
pub const LABEL_PAGE_WORDS: usize = PAGE_SIZE;

const L1_MASK: u64 = (L1_ENTRIES as u64) - 1;

/// Result of [`AtomicShadowPlane::bitexact_page_mut`], distinguishing an unallocated clean page
/// from an exclusively owned bitmap and a page still referenced by an external `Arc` or `Weak`.
#[derive(Debug)]
pub enum BitExactPageSlot<'a> {
    /// Page has not been materialized yet (all `4,096` shadow bits are `0`).
    Unallocated,
    /// Exclusively owned `512`-byte bitmap (`Arc::get_mut` succeeded on both the enclosing chunk
    /// and the page `Arc`, so zero external strong or `Weak` handles exist).
    Exclusive(&'a mut [AtomicU8; BITEXACT_PAGE_BYTES]),
    /// Page is materialized but referenced by another strong or `Weak` handle (or the plane is not
    /// in [`ShadowTagMode::BitExact`] / a stripe lock was poisoned); callers must use atomics.
    Shared,
}

/// Backing storage for one materialized 4 KiB guest shadow page.
#[derive(Debug)]
enum ShadowPage {
    BitExact(Arc<[AtomicU8; BITEXACT_PAGE_BYTES]>),
    Label(Box<[AtomicU32; LABEL_PAGE_WORDS]>),
}

impl ShadowPage {
    fn new_bit_exact() -> Self {
        let vec: Vec<AtomicU8> = (0..BITEXACT_PAGE_BYTES).map(|_| AtomicU8::new(0)).collect();
        let boxed: Box<[AtomicU8; BITEXACT_PAGE_BYTES]> = vec
            .into_boxed_slice()
            .try_into()
            .expect("length equals BITEXACT_PAGE_BYTES");
        Self::BitExact(Arc::from(boxed))
    }

    fn new_label() -> Self {
        let vec: Vec<AtomicU32> = (0..LABEL_PAGE_WORDS).map(|_| AtomicU32::new(0)).collect();
        let boxed: Box<[AtomicU32; LABEL_PAGE_WORDS]> = vec
            .into_boxed_slice()
            .try_into()
            .expect("length equals LABEL_PAGE_WORDS");
        Self::Label(boxed)
    }

    #[inline]
    fn load(&self, off: usize) -> u32 {
        match self {
            Self::BitExact(bits) => {
                let byte = bits[off >> 3].load(Ordering::Relaxed);
                u32::from((byte >> (off & 7)) & 1)
            }
            Self::Label(words) => words[off].load(Ordering::Relaxed),
        }
    }

    #[inline]
    fn store(&self, off: usize, tag: u32) {
        match self {
            Self::BitExact(bits) => {
                let mask = 1u8 << (off & 7);
                if tag != 0 {
                    bits[off >> 3].fetch_or(mask, Ordering::Relaxed);
                } else {
                    bits[off >> 3].fetch_and(!mask, Ordering::Relaxed);
                }
            }
            Self::Label(words) => {
                words[off].store(tag, Ordering::Relaxed);
            }
        }
    }

    /// Read `count` (`1..=8`) consecutive `BitExact` bits within this page starting at `off`.
    #[inline]
    fn load_bitexact_span(&self, off: usize, count: usize) -> u64 {
        let Self::BitExact(bits) = self else {
            return 0;
        };
        let byte_idx = off >> 3;
        let bit_off = off & 7;
        let lo = u16::from(bits[byte_idx].load(Ordering::Relaxed));
        let combined = if bit_off + count > 8 {
            let hi = u16::from(bits[byte_idx + 1].load(Ordering::Relaxed));
            lo | (hi << 8)
        } else {
            lo
        };
        let keep = (1u64 << count) - 1;
        u64::from(combined >> bit_off) & keep
    }

    /// Write `count` (`1..=8`) consecutive `BitExact` bits within this page starting at `off`.
    #[inline]
    fn store_bitexact_span(&self, off: usize, count: usize, mask: u64) {
        let Self::BitExact(bits) = self else {
            return;
        };
        let byte_idx = off >> 3;
        let bit_off = off & 7;
        let keep = (1u16 << count) - 1;
        let shifted_keep = keep << bit_off;
        let shifted_val = ((mask as u16) & keep) << bit_off;
        update_atomic_byte(&bits[byte_idx], shifted_keep as u8, shifted_val as u8);
        if bit_off + count > 8 {
            update_atomic_byte(
                &bits[byte_idx + 1],
                (shifted_keep >> 8) as u8,
                (shifted_val >> 8) as u8,
            );
        }
    }

    fn store_span(&self, off: usize, count: usize, tag: u32) {
        match self {
            Self::BitExact(bits) => {
                let mut pos = off;
                let end = off + count;
                let set = tag != 0;
                while pos < end {
                    let byte_idx = pos >> 3;
                    let bit_off = pos & 7;
                    let take = (end - pos).min(8 - bit_off);
                    if bit_off == 0 && take == 8 {
                        bits[byte_idx].store(if set { 0xff } else { 0x00 }, Ordering::Relaxed);
                    } else {
                        let m = ((1u16 << take) - 1) as u8;
                        let shifted = m << bit_off;
                        if set {
                            bits[byte_idx].fetch_or(shifted, Ordering::Relaxed);
                        } else {
                            bits[byte_idx].fetch_and(!shifted, Ordering::Relaxed);
                        }
                    }
                    pos += take;
                }
            }
            Self::Label(words) => {
                for slot in &words[off..off + count] {
                    slot.store(tag, Ordering::Relaxed);
                }
            }
        }
    }

    fn load_span(&self, off: usize, dst: &mut [u32]) {
        match self {
            Self::BitExact(bits) => {
                for (i, slot) in dst.iter_mut().enumerate() {
                    let p = off + i;
                    let byte = bits[p >> 3].load(Ordering::Relaxed);
                    *slot = u32::from((byte >> (p & 7)) & 1);
                }
            }
            Self::Label(words) => {
                let len = dst.len();
                for (slot, src) in dst.iter_mut().zip(&words[off..off + len]) {
                    *slot = src.load(Ordering::Relaxed);
                }
            }
        }
    }

    fn snapshot(&self) -> Option<ShadowPageSnapshot> {
        match self {
            Self::BitExact(bits) => {
                let mut out = vec![0u8; BITEXACT_PAGE_BYTES];
                let mut any = false;
                for (dst, src) in out.iter_mut().zip(bits.iter()) {
                    let v = src.load(Ordering::Acquire);
                    *dst = v;
                    any |= v != 0;
                }
                any.then_some(ShadowPageSnapshot::BitExact(out))
            }
            Self::Label(words) => {
                let mut out = vec![0u32; LABEL_PAGE_WORDS];
                let mut any = false;
                for (dst, src) in out.iter_mut().zip(words.iter()) {
                    let v = src.load(Ordering::Acquire);
                    *dst = v;
                    any |= v != 0;
                }
                any.then_some(ShadowPageSnapshot::Label(out))
            }
        }
    }

    fn restore_from(&self, snap: &ShadowPageSnapshot) {
        match (self, snap) {
            (Self::BitExact(bits), ShadowPageSnapshot::BitExact(src)) => {
                for (dst, &v) in bits.iter().zip(src.iter()) {
                    dst.store(v, Ordering::Release);
                }
            }
            (Self::Label(words), ShadowPageSnapshot::Label(src)) => {
                for (dst, &v) in words.iter().zip(src.iter()) {
                    dst.store(v, Ordering::Release);
                }
            }
            _ => {}
        }
    }
}

#[inline]
fn update_atomic_byte(cell: &AtomicU8, mask: u8, val: u8) {
    if mask == 0xff {
        cell.store(val, Ordering::Relaxed);
    } else if val == mask {
        cell.fetch_or(mask, Ordering::Relaxed);
    } else if val == 0 {
        cell.fetch_and(!mask, Ordering::Relaxed);
    } else {
        let mut cur = cell.load(Ordering::Relaxed);
        loop {
            let next = (cur & !mask) | val;
            match cell.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }
}

/// One 4 MiB chunk (`1,024` 4 KiB pages) of lazily initialized [`ShadowPage`] slots.
#[derive(Debug)]
struct ShadowChunk {
    pages: Box<[OnceLock<ShadowPage>]>,
}

impl ShadowChunk {
    fn new() -> Self {
        let mut pages = Vec::with_capacity(L1_ENTRIES);
        for _ in 0..L1_ENTRIES {
            pages.push(OnceLock::new());
        }
        Self {
            pages: pages.into_boxed_slice(),
        }
    }
}

static NEXT_PLANE_GEN: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_plane_gen() -> u64 {
    loop {
        let g = NEXT_PLANE_GEN.fetch_add(1, Ordering::Relaxed);
        if g != 0 {
            return g;
        }
    }
}

/// Number of cache-line-aligned directory stripes in [`AtomicShadowPlane`] (power of two).
const NUM_SHADOW_STRIPES: usize = 64;

/// Bitmask indexing into [`AtomicShadowPlane`]'s striped directory.
const SHADOW_STRIPE_MASK: usize = NUM_SHADOW_STRIPES - 1;

/// Shift used to mix upper L1 chunk index bits across stripes.
const SHADOW_STRIPE_MIX_SHIFT: u32 = 6;

#[repr(align(64))]
#[derive(Debug)]
struct ShadowStripe {
    chunks: RwLock<FastMap<u64, Arc<ShadowChunk>>>,
}

impl ShadowStripe {
    fn new() -> Self {
        Self {
            chunks: RwLock::new(new_fast_map()),
        }
    }
}

fn new_shadow_stripes() -> Box<[ShadowStripe]> {
    (0..NUM_SHADOW_STRIPES)
        .map(|_| ShadowStripe::new())
        .collect::<Vec<_>>()
        .into_boxed_slice()
}

#[inline]
const fn shadow_stripe_index(l1: u64) -> usize {
    ((l1 ^ (l1 >> SHADOW_STRIPE_MIX_SHIFT) ^ (l1 >> (SHADOW_STRIPE_MIX_SHIFT * 2))) as usize)
        & SHADOW_STRIPE_MASK
}

/// Sparse 2-level radix shadow plane indexed by guest byte address (`pfn = addr >> 12`).
///
/// Uses 64 cache-line-aligned directory stripes initialized lazily so clean / `Off` planes
/// perform zero heap allocations. Whole-plane readers (`snapshot`, `allocated_chunks`) lock
/// stripes in strictly ascending order `0..64` for deadlock-free consistency.
#[derive(Debug)]
pub struct AtomicShadowPlane {
    mode: ShadowTagMode,
    /// Lazily initialized 64-way striped directory (zero heap allocations until first write).
    chunks: OnceLock<Box<[ShadowStripe]>>,
    allocated_pages: AtomicU64,
    /// Lazily assigned monotonic generation ID bumped on `clear`/`set_mode`/`restore`.
    generation: AtomicU64,
}

impl Default for AtomicShadowPlane {
    fn default() -> Self {
        Self::new(ShadowTagMode::Off)
    }
}

impl AtomicShadowPlane {
    /// Construct a new empty shadow plane operating in `mode` (zero heap allocations).
    #[must_use]
    pub const fn new(mode: ShadowTagMode) -> Self {
        Self {
            mode,
            chunks: OnceLock::new(),
            allocated_pages: AtomicU64::new(0),
            generation: AtomicU64::new(0),
        }
    }

    /// Return a monotonic non-zero generation token unique to this plane instance and bumped on
    /// every `clear`, `set_mode`, or `restore` (immune to `Arc` pointer reuse / ABA).
    #[inline]
    #[must_use]
    pub fn generation(&self) -> u64 {
        let cur = self.generation.load(Ordering::Acquire);
        if cur != 0 {
            return cur;
        }
        let fresh = next_plane_gen();
        match self
            .generation
            .compare_exchange(0, fresh, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => fresh,
            Err(existing) => existing,
        }
    }

    /// Return the configured [`ShadowTagMode`].
    #[must_use]
    pub const fn mode(&self) -> ShadowTagMode {
        self.mode
    }

    /// Return the number of materialized 4 KiB shadow pages (`0` in `Off` mode or when clean).
    #[must_use]
    pub fn allocated_pages(&self) -> u64 {
        self.allocated_pages.load(Ordering::Relaxed)
    }

    /// Return the number of allocated 4 MiB L1 radix chunks (`0` in `Off` mode or when clean).
    #[must_use]
    pub fn allocated_chunks(&self) -> usize {
        let Some(stripes) = self.chunks.get() else {
            return 0;
        };
        let guards: Vec<RwLockReadGuard<'_, FastMap<u64, Arc<ShadowChunk>>>> =
            stripes.iter().map(|s| read_lock(&s.chunks)).collect();
        guards.iter().map(|g| g.len()).sum()
    }

    /// Return total backing payload bytes allocated across all materialized pages.
    #[must_use]
    pub fn allocated_bytes(&self) -> u64 {
        let per_page = match self.mode {
            ShadowTagMode::Off => 0,
            ShadowTagMode::BitExact => BITEXACT_PAGE_BYTES as u64,
            ShadowTagMode::LabelU32 | ShadowTagMode::ConcolicSymId => {
                (LABEL_PAGE_WORDS * core::mem::size_of::<u32>()) as u64
            }
        };
        self.allocated_pages().saturating_mul(per_page)
    }

    #[inline]
    fn get_chunk(&self, l1: u64) -> Option<Arc<ShadowChunk>> {
        let stripes = self.chunks.get()?;
        read_lock(&stripes[shadow_stripe_index(l1)].chunks)
            .get(&l1)
            .map(Arc::clone)
    }

    #[inline]
    fn init_page<'a>(&self, chunk: &'a ShadowChunk, l2: usize) -> &'a ShadowPage {
        chunk.pages[l2].get_or_init(|| {
            self.allocated_pages.fetch_add(1, Ordering::Relaxed);
            match self.mode {
                ShadowTagMode::BitExact => ShadowPage::new_bit_exact(),
                ShadowTagMode::LabelU32 | ShadowTagMode::ConcolicSymId => ShadowPage::new_label(),
                ShadowTagMode::Off => ShadowPage::new_bit_exact(),
            }
        })
    }

    /// Read the shadow tag for guest byte `addr` (`0` when clean or in `Off` mode).
    #[inline]
    #[must_use]
    pub fn load(&self, addr: u64) -> u32 {
        if !self.mode.is_enabled() {
            return 0;
        }
        let pfn = addr >> PAGE_SHIFT;
        let Some(chunk) = self.get_chunk(pfn >> L1_SHIFT) else {
            return 0;
        };
        let Some(page) = chunk.pages[(pfn & L1_MASK) as usize].get() else {
            return 0;
        };
        page.load((addr & PAGE_MASK) as usize)
    }

    /// Store `tag` for guest byte `addr` (no-op in `Off` mode; never allocates when `tag == 0`).
    #[inline]
    pub fn store(&self, addr: u64, tag: u32) {
        if !self.mode.is_enabled() {
            return;
        }
        let pfn = addr >> PAGE_SHIFT;
        let l1 = pfn >> L1_SHIFT;
        let l2 = (pfn & L1_MASK) as usize;
        let off = (addr & PAGE_MASK) as usize;
        if tag == 0 {
            if let Some(chunk) = self.get_chunk(l1)
                && let Some(page) = chunk.pages[l2].get()
            {
                page.store(off, 0);
            }
            return;
        }
        let chunk = self.get_or_create_chunk(l1);
        self.init_page(&chunk, l2).store(off, tag);
    }

    /// Return a cloned [`Arc`] handle to the `512`-byte `BitExact` bitmap for `pfn`, or `None`
    /// if the plane is not in [`ShadowTagMode::BitExact`] or the page has not been materialized.
    #[must_use]
    pub fn bitexact_page_arc(&self, pfn: u64) -> Option<Arc<[AtomicU8; BITEXACT_PAGE_BYTES]>> {
        if self.mode != ShadowTagMode::BitExact {
            return None;
        }
        let chunk = self.get_chunk(pfn >> L1_SHIFT)?;
        match chunk.pages[(pfn & L1_MASK) as usize].get()? {
            ShadowPage::BitExact(arc) => Some(Arc::clone(arc)),
            ShadowPage::Label(_) => None,
        }
    }

    /// Return an exclusive mutable reference to the `512`-byte `BitExact` bitmap for `pfn` when
    /// neither the enclosing chunk nor the page `Arc` has any external strong or `Weak` handle.
    ///
    /// Uses [`Arc::get_mut`] directly (never a two-load `strong_count` / `weak_count` check), so
    /// concurrent [`std::sync::Weak::upgrade`] calls on another thread cannot race with
    /// non-atomic callers such as the inline `BitExact` JIT shadow TLB.
    #[must_use]
    pub fn bitexact_page_mut(&mut self, pfn: u64) -> BitExactPageSlot<'_> {
        if self.mode != ShadowTagMode::BitExact {
            return BitExactPageSlot::Shared;
        }
        let Some(stripes) = self.chunks.get_mut() else {
            return BitExactPageSlot::Unallocated;
        };
        let l1 = pfn >> L1_SHIFT;
        let l2 = (pfn & L1_MASK) as usize;
        let Ok(map) = stripes[shadow_stripe_index(l1)].chunks.get_mut() else {
            return BitExactPageSlot::Shared;
        };
        let Some(chunk_arc) = map.get_mut(&l1) else {
            return BitExactPageSlot::Unallocated;
        };
        let Some(chunk) = Arc::get_mut(chunk_arc) else {
            return BitExactPageSlot::Shared;
        };
        let Some(page) = chunk.pages[l2].get_mut() else {
            return BitExactPageSlot::Unallocated;
        };
        match page {
            ShadowPage::BitExact(arc) => match Arc::get_mut(arc) {
                Some(buf) => BitExactPageSlot::Exclusive(buf),
                None => BitExactPageSlot::Shared,
            },
            ShadowPage::Label(_) => BitExactPageSlot::Shared,
        }
    }

    /// Read up to 8 consecutive `BitExact` shadow bits starting at `addr` into an LSB-first mask.
    ///
    /// Resolves the backing radix chunk at most once per spanned 4 KiB page (1 `RwLock` on
    /// same-page accesses instead of 8).
    #[inline]
    #[must_use]
    pub fn bitexact_load_mask(&self, addr: u64, size: usize) -> u64 {
        if self.mode != ShadowTagMode::BitExact || size == 0 {
            return 0;
        }
        let n = size.min(8);
        let max_n = (u64::MAX - addr).min((n - 1) as u64) as usize + 1;
        let off = (addr & PAGE_MASK) as usize;
        let first = max_n.min(PAGE_SIZE - off);
        let mut mask = 0u64;
        let pfn = addr >> PAGE_SHIFT;
        if let Some(chunk) = self.get_chunk(pfn >> L1_SHIFT)
            && let Some(page) = chunk.pages[(pfn & L1_MASK) as usize].get()
        {
            mask = page.load_bitexact_span(off, first);
        }
        let rem = max_n - first;
        if rem > 0 {
            let next_pfn = pfn + 1;
            if let Some(chunk) = self.get_chunk(next_pfn >> L1_SHIFT)
                && let Some(page) = chunk.pages[(next_pfn & L1_MASK) as usize].get()
            {
                mask |= page.load_bitexact_span(0, rem) << first;
            }
        }
        mask
    }

    /// Write up to 8 consecutive `BitExact` shadow bits starting at `addr` from an LSB-first mask.
    ///
    /// Resolves the backing radix chunk at most once per spanned 4 KiB page and avoids
    /// materializing pages whose written sub-mask is all zeros.
    #[inline]
    pub fn bitexact_store_mask(&self, addr: u64, size: usize, mask: u64) {
        if self.mode != ShadowTagMode::BitExact || size == 0 {
            return;
        }
        let n = size.min(8);
        let max_n = (u64::MAX - addr).min((n - 1) as u64) as usize + 1;
        let off = (addr & PAGE_MASK) as usize;
        let first = max_n.min(PAGE_SIZE - off);
        let first_mask = mask & ((1u64 << first) - 1);
        let pfn = addr >> PAGE_SHIFT;
        self.store_bitexact_page_span(pfn, off, first, first_mask);
        let rem = max_n - first;
        if rem > 0 {
            let rem_mask = (mask >> first) & ((1u64 << rem) - 1);
            self.store_bitexact_page_span(pfn + 1, 0, rem, rem_mask);
        }
    }

    #[inline]
    fn store_bitexact_page_span(&self, pfn: u64, off: usize, count: usize, sub_mask: u64) {
        let l1 = pfn >> L1_SHIFT;
        let l2 = (pfn & L1_MASK) as usize;
        if sub_mask == 0 {
            if let Some(chunk) = self.get_chunk(l1)
                && let Some(page) = chunk.pages[l2].get()
            {
                page.store_bitexact_span(off, count, 0);
            }
            return;
        }
        let chunk = self.get_or_create_chunk(l1);
        self.init_page(&chunk, l2)
            .store_bitexact_span(off, count, sub_mask);
    }

    /// Fill `[addr, addr + len)` with uniform `tag`, resolving each spanned 4 KiB page once.
    pub fn store_range(&self, addr: u64, len: usize, tag: u32) {
        if !self.mode.is_enabled() || len == 0 {
            return;
        }
        let mut cur = addr;
        let mut rem = len;
        while rem > 0 {
            let pfn = cur >> PAGE_SHIFT;
            let l1 = pfn >> L1_SHIFT;
            let l2 = (pfn & L1_MASK) as usize;
            let off = (cur & PAGE_MASK) as usize;
            let take = rem.min(PAGE_SIZE - off);
            if tag == 0 {
                if let Some(chunk) = self.get_chunk(l1)
                    && let Some(page) = chunk.pages[l2].get()
                {
                    page.store_span(off, take, 0);
                }
            } else {
                let chunk = self.get_or_create_chunk(l1);
                self.init_page(&chunk, l2).store_span(off, take, tag);
            }
            rem -= take;
            let Some(next) = cur.checked_add(take as u64) else {
                break;
            };
            cur = next;
        }
    }

    /// Read `dst.len()` consecutive shadow tags starting at `addr` into `dst`.
    pub(crate) fn load_range_into(&self, addr: u64, dst: &mut [u32]) {
        dst.fill(0);
        if !self.mode.is_enabled() || dst.is_empty() {
            return;
        }
        let mut cur = addr;
        let mut done = 0usize;
        while done < dst.len() {
            let pfn = cur >> PAGE_SHIFT;
            let off = (cur & PAGE_MASK) as usize;
            let take = (dst.len() - done).min(PAGE_SIZE - off);
            if let Some(chunk) = self.get_chunk(pfn >> L1_SHIFT)
                && let Some(page) = chunk.pages[(pfn & L1_MASK) as usize].get()
            {
                page.load_span(off, &mut dst[done..done + take]);
            }
            done += take;
            let Some(next) = cur.checked_add(take as u64) else {
                break;
            };
            cur = next;
        }
    }

    /// Read `len` consecutive shadow tags starting at `addr`.
    #[must_use]
    pub fn load_range(&self, addr: u64, len: usize) -> Vec<u32> {
        let mut out = vec![0u32; len];
        self.load_range_into(addr, &mut out);
        out
    }

    /// Reset all stored shadow tags, dropping all allocated chunks and pages.
    pub fn clear(&mut self) {
        self.chunks = OnceLock::new();
        self.allocated_pages.store(0, Ordering::Relaxed);
        self.generation.store(next_plane_gen(), Ordering::Release);
    }

    /// Change the operating mode and drop all previously allocated pages.
    pub fn set_mode(&mut self, mode: ShadowTagMode) {
        self.mode = mode;
        self.clear();
    }

    /// Capture a deterministic snapshot containing only non-zero materialized pages.
    #[must_use]
    pub fn snapshot(&self) -> ShadowPlaneSnapshot {
        let mut pages = BTreeMap::new();
        if self.mode.is_enabled()
            && let Some(stripes) = self.chunks.get()
        {
            let guards: Vec<RwLockReadGuard<'_, FastMap<u64, Arc<ShadowChunk>>>> =
                stripes.iter().map(|s| read_lock(&s.chunks)).collect();
            for guard in &guards {
                for (&l1, chunk) in guard.iter() {
                    for (l2, slot) in chunk.pages.iter().enumerate() {
                        if let Some(page) = slot.get()
                            && let Some(ps) = page.snapshot()
                        {
                            let pfn = (l1 << L1_SHIFT) | (l2 as u64);
                            pages.insert(pfn, ps);
                        }
                    }
                }
            }
        }
        ShadowPlaneSnapshot {
            mode: self.mode,
            pages,
        }
    }

    /// Restore this plane's mode and contents from `snap`, validating every page's variant
    /// and byte/word length against `snap.mode` before mutating `self`.
    pub fn restore(&mut self, snap: &ShadowPlaneSnapshot) -> Result<(), EmuError> {
        validate_plane_snapshot(snap)?;
        let next = Self::new(snap.mode);
        for (&pfn, ps) in &snap.pages {
            let l1 = pfn >> L1_SHIFT;
            let l2 = (pfn & L1_MASK) as usize;
            let chunk = next.get_or_create_chunk(l1);
            next.init_page(&chunk, l2).restore_from(ps);
        }
        *self = next;
        Ok(())
    }

    fn get_or_create_chunk(&self, l1: u64) -> Arc<ShadowChunk> {
        let stripes = self.chunks.get_or_init(new_shadow_stripes);
        let lock = &stripes[shadow_stripe_index(l1)].chunks;
        {
            let guard = read_lock(lock);
            if let Some(existing) = guard.get(&l1) {
                return Arc::clone(existing);
            }
        }
        let mut guard = write_lock(lock);
        Arc::clone(
            guard
                .entry(l1)
                .or_insert_with(|| Arc::new(ShadowChunk::new())),
        )
    }
}

/// Serializable snapshot of one non-zero 4 KiB shadow page.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShadowPageSnapshot {
    /// Packed `512`-byte `BitExact` bitmap.
    BitExact(Vec<u8>),
    /// Full `4,096`-word `LabelU32` / `ConcolicSymId` array.
    Label(Vec<u32>),
}

/// Deterministic sparse snapshot of an [`AtomicShadowPlane`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShadowPlaneSnapshot {
    /// Mode active when the snapshot was taken.
    pub mode: ShadowTagMode,
    /// Non-zero pages keyed by guest PFN (`addr >> 12`).
    pub pages: BTreeMap<u64, ShadowPageSnapshot>,
}

fn validate_plane_snapshot(snap: &ShadowPlaneSnapshot) -> Result<(), EmuError> {
    if !snap.mode.is_enabled() {
        return if snap.pages.is_empty() {
            Ok(())
        } else {
            Err(EmuError::Codec(
                "shadow snapshot has pages in Off mode".to_string(),
            ))
        };
    }
    for (&pfn, ps) in &snap.pages {
        match (snap.mode, ps) {
            (ShadowTagMode::BitExact, ShadowPageSnapshot::BitExact(v))
                if v.len() == BITEXACT_PAGE_BYTES => {}
            (
                ShadowTagMode::LabelU32 | ShadowTagMode::ConcolicSymId,
                ShadowPageSnapshot::Label(v),
            ) if v.len() == LABEL_PAGE_WORDS => {}
            _ => {
                return Err(EmuError::Codec(format!(
                    "shadow snapshot page {pfn:#x} mismatched variant or length for mode {:?}",
                    snap.mode
                )));
            }
        }
    }
    Ok(())
}

fn read_lock<T>(lock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    match lock.read() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn write_lock<T>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    match lock.write() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}
