// SPDX-License-Identifier: MIT OR Apache-2.0
//! Cache-line-aligned seqlock 128 KiB 2-hash SplitMix64 Bloom filter and `O(log N)` span index
//! for zero-false-negative sanitizer fast-path rejection.

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};
use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard};

use crate::mem::PAGE_SHIFT;

/// Number of `AtomicU64` words backing [`SanitizerFastFilter`] (`16,384 * 8 = 128 KiB`).
pub const SANITIZER_FILTER_WORDS: usize = 16_384;

/// Total size in bytes of the [`SanitizerFastFilter`] Bloom bitset (`128 KiB`).
pub const SANITIZER_FILTER_BYTES: usize = SANITIZER_FILTER_WORDS * 8;

/// Total number of Bloom filter bits (`1,048,576 = 2^20`).
const BLOOM_BITS: u64 = (SANITIZER_FILTER_WORDS as u64) * 64;

/// Bit mask mapping a 64-bit hash into `0..BLOOM_BITS`.
const BLOOM_MASK: u64 = BLOOM_BITS - 1;

/// Maximum number of distinct 4 KiB pages probed inline before returning `true` conservatively
/// (`4,096` pages = `16 MiB`).
const MAX_INLINE_PROBE_PAGES: u64 = 4_096;

/// Half-open byte span `[addr, addr + len)` inserted into [`SanitizerFastFilter`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FilterSpan {
    /// Inclusive starting guest byte address.
    pub addr: u64,
    /// Span length in bytes.
    pub len: u64,
}

impl FilterSpan {
    /// Construct a new [`FilterSpan`].
    #[must_use]
    pub const fn new(addr: u64, len: u64) -> Self {
        Self { addr, len }
    }
}

/// Cache-line-aligned, 128 KiB (`16,384 × AtomicU64`) 2-hash SplitMix64 4 KiB-page Bloom filter
/// protected by an odd/even seqlock so concurrent readers never observe false negatives during
/// rebuilds or clears.
///
/// Protocol (following the C++11/Rust memory model for weakly ordered architectures):
/// - Writers serialize on `writer_lock`, advance `rebuild_seq` to an odd value (`Release`),
///   issue `fence(SeqCst)`, update the bitset and `min_page`/`max_page` (`Release`), issue
///   `fence(SeqCst)`, and advance `rebuild_seq` to the next even value (`Release`).
/// - Readers load `seq1 = rebuild_seq.load(Acquire)`. If odd, or if `!enabled`, they return
///   `true` (fail-closed). Otherwise they inspect `min_page`/`max_page` and the two Bloom bits
///   per 4 KiB page, and before ever returning `false`, execute `fence(Acquire)` and verify
///   `rebuild_seq.load(Acquire) == seq1`. If any bit/bound loaded came from a concurrent writer's
///   `Release` store after `seq1`, the `Acquire` fence synchronizes with that store and forces
///   the final `rebuild_seq` load to observe a value `!= seq1`, yielding `true`.
#[repr(align(64))]
pub struct SanitizerFastFilter {
    rebuild_seq: AtomicU64,
    enabled: AtomicBool,
    min_page: AtomicU64,
    max_page: AtomicU64,
    bits: Box<[AtomicU64]>,
    writer_lock: Mutex<()>,
}

impl core::fmt::Debug for SanitizerFastFilter {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SanitizerFastFilter")
            .field("rebuild_seq", &self.rebuild_seq.load(Ordering::Relaxed))
            .field("enabled", &self.enabled.load(Ordering::Relaxed))
            .field("min_page", &self.min_page.load(Ordering::Relaxed))
            .field("max_page", &self.max_page.load(Ordering::Relaxed))
            .field("words", &self.bits.len())
            .finish_non_exhaustive()
    }
}

impl Clone for SanitizerFastFilter {
    fn clone(&self) -> Self {
        let _guard = lock_writer(&self.writer_lock);
        let mut bits = Vec::with_capacity(SANITIZER_FILTER_WORDS);
        for word in &*self.bits {
            bits.push(AtomicU64::new(word.load(Ordering::Acquire)));
        }
        Self {
            rebuild_seq: AtomicU64::new(0),
            enabled: AtomicBool::new(self.enabled.load(Ordering::Acquire)),
            min_page: AtomicU64::new(self.min_page.load(Ordering::Acquire)),
            max_page: AtomicU64::new(self.max_page.load(Ordering::Acquire)),
            bits: bits.into_boxed_slice(),
            writer_lock: Mutex::new(()),
        }
    }
}

impl Default for SanitizerFastFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl SanitizerFastFilter {
    /// Create a new enabled, empty 128 KiB [`SanitizerFastFilter`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_enabled(true)
    }

    /// Create a new empty 128 KiB [`SanitizerFastFilter`] with explicit initial `enabled` state.
    ///
    /// When `enabled` is `false`, [`Self::may_need_check`] always returns `true` (fail-closed)
    /// until re-enabled.
    #[must_use]
    pub fn with_enabled(enabled: bool) -> Self {
        let mut bits = Vec::with_capacity(SANITIZER_FILTER_WORDS);
        bits.resize_with(SANITIZER_FILTER_WORDS, || AtomicU64::new(0));
        Self {
            rebuild_seq: AtomicU64::new(0),
            enabled: AtomicBool::new(enabled),
            min_page: AtomicU64::new(u64::MAX),
            max_page: AtomicU64::new(0),
            bits: bits.into_boxed_slice(),
            writer_lock: Mutex::new(()),
        }
    }

    /// Return the number of `AtomicU64` words in the backing Bloom filter (`16,384`).
    #[must_use]
    pub const fn word_count(&self) -> usize {
        SANITIZER_FILTER_WORDS
    }

    /// Return the size in bytes of the backing Bloom filter (`131,072` = `128 KiB`).
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        SANITIZER_FILTER_BYTES
    }

    /// Return whether fast-path filtering is currently enabled.
    #[inline]
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    /// Enable or disable fast-path filtering.
    ///
    /// When disabled (`false`), [`Self::may_need_check`] fails closed by returning `true` for
    /// every non-empty access.
    pub fn set_enabled(&self, enabled: bool) {
        let _guard = lock_writer(&self.writer_lock);
        let seq = self.begin_write();
        self.enabled.store(enabled, Ordering::Release);
        self.end_write(seq);
    }

    /// Return the current seqlock generation counter (even when quiescent, odd while rebuilding).
    #[inline]
    #[must_use]
    pub fn rebuild_seq(&self) -> u64 {
        self.rebuild_seq.load(Ordering::Acquire)
    }

    /// Return `true` if no pages are currently recorded in the filter bounds.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        let min_p = self.min_page.load(Ordering::Acquire);
        let max_p = self.max_page.load(Ordering::Acquire);
        min_p > max_p
    }

    /// Insert every 4 KiB page overlapping `[addr, addr + len)` into the Bloom filter.
    ///
    /// A zero-length span is a no-op. If `addr + len - 1` overflows `u64`, it is clamped to
    /// `u64::MAX`.
    pub fn insert_span(&self, addr: u64, len: u64) {
        if len == 0 {
            return;
        }
        let first_page = addr >> PAGE_SHIFT;
        let last_page = addr.saturating_add(len - 1) >> PAGE_SHIFT;
        let _guard = lock_writer(&self.writer_lock);
        let seq = self.begin_write();
        self.set_page_range_locked(first_page, last_page);
        let cur_min = self.min_page.load(Ordering::Relaxed);
        let cur_max = self.max_page.load(Ordering::Relaxed);
        if first_page < cur_min {
            self.min_page.store(first_page, Ordering::Release);
        }
        if last_page > cur_max {
            self.max_page.store(last_page, Ordering::Release);
        }
        self.end_write(seq);
    }

    /// Clear all Bloom filter bits and reset `min_page`/`max_page` to the empty sentinel.
    pub fn clear(&self) {
        let _guard = lock_writer(&self.writer_lock);
        let seq = self.begin_write();
        self.clear_locked();
        self.end_write(seq);
    }

    /// Atomically rebuild the Bloom filter from `spans` under the odd/even seqlock.
    ///
    /// Concurrent callers of [`Self::may_need_check`] never observe a false negative while a
    /// rebuild is in flight: they either see the pre-rebuild state or observe an odd/changed
    /// `rebuild_seq` and conservatively return `true`. Also marks the filter enabled.
    pub fn rebuild_from<I>(&self, spans: I)
    where
        I: IntoIterator<Item = FilterSpan>,
    {
        let _guard = lock_writer(&self.writer_lock);
        let seq = self.begin_write();
        self.clear_locked();
        let mut new_min = u64::MAX;
        let mut new_max = 0u64;
        for span in spans {
            if span.len == 0 {
                continue;
            }
            let first_page = span.addr >> PAGE_SHIFT;
            let last_page = span.addr.saturating_add(span.len - 1) >> PAGE_SHIFT;
            self.set_page_range_locked(first_page, last_page);
            if first_page < new_min {
                new_min = first_page;
            }
            if last_page > new_max {
                new_max = last_page;
            }
        }
        self.min_page.store(new_min, Ordering::Release);
        self.max_page.store(new_max, Ordering::Release);
        self.enabled.store(true, Ordering::Release);
        self.end_write(seq);
    }

    /// Return `false` **only** when `[addr, addr + len)` is provably disjoint from every page
    /// currently recorded in the filter (or `len == 0`).
    ///
    /// May return `true` due to Bloom-filter false positives, disabled state, address overflow,
    /// spans wider than `16 MiB`, or a concurrent rebuild/update.
    #[inline]
    #[must_use]
    pub fn may_need_check(&self, addr: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        let seq1 = self.rebuild_seq.load(Ordering::Acquire);
        if (seq1 & 1) != 0 || !self.enabled.load(Ordering::Acquire) {
            return true;
        }
        let Some(end_inc) = addr.checked_add(len - 1) else {
            return true;
        };
        let first_page = addr >> PAGE_SHIFT;
        let last_page = end_inc >> PAGE_SHIFT;
        let min_p = self.min_page.load(Ordering::Acquire);
        let max_p = self.max_page.load(Ordering::Acquire);
        if min_p > max_p || last_page < min_p || first_page > max_p {
            fence(Ordering::Acquire);
            return self.rebuild_seq.load(Ordering::Acquire) != seq1;
        }
        if last_page - first_page >= MAX_INLINE_PROBE_PAGES {
            return true;
        }
        for page in first_page..=last_page {
            let hash = bloom_pair(page);
            let w0 = self.bits[(hash.bit0 >> 6) as usize].load(Ordering::Relaxed);
            if (w0 & (1u64 << (hash.bit0 & 63))) != 0 {
                let w1 = self.bits[(hash.bit1 >> 6) as usize].load(Ordering::Relaxed);
                if (w1 & (1u64 << (hash.bit1 & 63))) != 0 {
                    return true;
                }
            }
        }
        fence(Ordering::Acquire);
        self.rebuild_seq.load(Ordering::Acquire) != seq1
    }

    fn begin_write(&self) -> u64 {
        let seq = self.rebuild_seq.load(Ordering::Relaxed);
        // Force odd parity so poison recovery after a panicking `rebuild_from` iterator can never
        // invert the odd/even seqlock invariant.
        let odd = seq.wrapping_add(1) | 1;
        self.rebuild_seq.store(odd, Ordering::Release);
        fence(Ordering::SeqCst);
        odd
    }

    fn end_write(&self, odd_seq: u64) {
        fence(Ordering::SeqCst);
        self.rebuild_seq
            .store(odd_seq.wrapping_add(1), Ordering::Release);
    }

    fn clear_locked(&self) {
        for word in &*self.bits {
            if word.load(Ordering::Relaxed) != 0 {
                word.store(0, Ordering::Release);
            }
        }
        self.min_page.store(u64::MAX, Ordering::Release);
        self.max_page.store(0, Ordering::Release);
    }

    fn set_page_range_locked(&self, first_page: u64, last_page: u64) {
        if last_page - first_page >= BLOOM_BITS {
            for word in &*self.bits {
                word.store(u64::MAX, Ordering::Release);
            }
            return;
        }
        for page in first_page..=last_page {
            let hash = bloom_pair(page);
            let idx0 = (hash.bit0 >> 6) as usize;
            let mask0 = 1u64 << (hash.bit0 & 63);
            let cur0 = self.bits[idx0].load(Ordering::Relaxed);
            if (cur0 & mask0) == 0 {
                self.bits[idx0].store(cur0 | mask0, Ordering::Release);
            }
            let idx1 = (hash.bit1 >> 6) as usize;
            let mask1 = 1u64 << (hash.bit1 & 63);
            let cur1 = self.bits[idx1].load(Ordering::Relaxed);
            if (cur1 & mask1) == 0 {
                self.bits[idx1].store(cur1 | mask1, Ordering::Release);
            }
        }
    }
}

struct BloomBits {
    bit0: u64,
    bit1: u64,
}

#[inline]
const fn splitmix64_mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
const fn bloom_pair(page: u64) -> BloomBits {
    let h0 = splitmix64_mix(page);
    let h1 = splitmix64_mix(h0 ^ 0xd1b5_4a32_d192_ed03);
    BloomBits {
        bit0: h0 & BLOOM_MASK,
        bit1: h1 & BLOOM_MASK,
    }
}

fn lock_writer(lock: &Mutex<()>) -> MutexGuard<'_, ()> {
    match lock.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// One stored half-open interval `[start, start + len)` with payload `value` inside [`SpanIndex`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpanEntry<T> {
    /// Inclusive starting byte offset.
    pub start: u64,
    /// Non-zero span length in bytes.
    pub len: u64,
    /// Caller-supplied metadata associated with this span.
    pub value: T,
}

impl<T> SpanEntry<T> {
    /// Return `true` if `self` overlaps the half-open query `[q_start, q_start + q_len)`.
    #[inline]
    #[must_use]
    pub const fn overlaps(&self, q_start: u64, q_len: u64) -> bool {
        if self.len == 0 || q_len == 0 {
            return false;
        }
        let self_end = (self.start as u128) + (self.len as u128);
        let q_end = (q_start as u128) + (q_len as u128);
        (self.start as u128) < q_end && (q_start as u128) < self_end
    }
}

/// Deterministic `O(log N)` interval index backed by [`BTreeMap`] with tracked `max_len`.
///
/// Supports duplicate start addresses and overflow-safe overlap queries.
#[derive(Clone, Debug)]
pub struct SpanIndex<T> {
    buckets: BTreeMap<u64, Vec<SpanEntry<T>>>,
    length_counts: BTreeMap<u64, usize>,
    max_len: u64,
    count: usize,
}

impl<T> Default for SpanIndex<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> SpanIndex<T> {
    /// Create an empty [`SpanIndex`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            buckets: BTreeMap::new(),
            length_counts: BTreeMap::new(),
            max_len: 0,
            count: 0,
        }
    }

    /// Return the total number of stored spans.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Return `true` if no spans are stored.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Return the maximum `len` among all currently stored spans (`0` when empty).
    #[must_use]
    pub const fn max_len(&self) -> u64 {
        self.max_len
    }

    /// Remove all stored spans.
    pub fn clear(&mut self) {
        self.buckets.clear();
        self.length_counts.clear();
        self.max_len = 0;
        self.count = 0;
    }

    /// Insert `[start, start + len)` mapped to `value`. Zero-length spans are ignored.
    pub fn insert(&mut self, start: u64, len: u64, value: T) {
        if len == 0 {
            return;
        }
        self.buckets
            .entry(start)
            .or_default()
            .push(SpanEntry { start, len, value });
        *self.length_counts.entry(len).or_insert(0) += 1;
        if len > self.max_len {
            self.max_len = len;
        }
        self.count += 1;
    }

    /// Remove and return the first stored entry matching `(start, len)`, updating `max_len`.
    pub fn remove(&mut self, start: u64, len: u64) -> Option<T> {
        let bucket = self.buckets.get_mut(&start)?;
        let pos = bucket.iter().position(|e| e.len == len)?;
        let removed = bucket.remove(pos);
        if bucket.is_empty() {
            let _empty = self.buckets.remove(&start);
        }
        self.count -= 1;
        if let Some(cnt) = self.length_counts.get_mut(&len) {
            if *cnt <= 1 {
                let _gone = self.length_counts.remove(&len);
                if len == self.max_len {
                    self.max_len = self.length_counts.keys().next_back().copied().unwrap_or(0);
                }
            } else {
                *cnt -= 1;
            }
        }
        Some(removed.value)
    }

    /// Return `true` if any stored span overlaps `[start, start + len)`.
    #[must_use]
    pub fn has_overlap(&self, start: u64, len: u64) -> bool {
        if self.count == 0 || len == 0 || self.max_len == 0 {
            return false;
        }
        let lo = start.saturating_sub(self.max_len - 1);
        let hi = start.saturating_add(len - 1);
        for (_, bucket) in self.buckets.range(lo..=hi) {
            if bucket.iter().any(|entry| entry.overlaps(start, len)) {
                return true;
            }
        }
        false
    }

    /// Return references to every stored span overlapping `[start, start + len)` in ascending
    /// start-address order.
    #[must_use]
    pub fn query_overlap(&self, start: u64, len: u64) -> Vec<&SpanEntry<T>> {
        let mut out = Vec::new();
        if self.count == 0 || len == 0 || self.max_len == 0 {
            return out;
        }
        let lo = start.saturating_sub(self.max_len - 1);
        let hi = start.saturating_add(len - 1);
        for (_, bucket) in self.buckets.range(lo..=hi) {
            for entry in bucket {
                if entry.overlaps(start, len) {
                    out.push(entry);
                }
            }
        }
        out
    }

    /// Return references to every stored span containing `addr`.
    #[must_use]
    pub fn query_point(&self, addr: u64) -> Vec<&SpanEntry<T>> {
        self.query_overlap(addr, 1)
    }

    /// Iterate over all stored entries in ascending start-address order.
    pub fn iter(&self) -> impl Iterator<Item = &SpanEntry<T>> {
        self.buckets.values().flat_map(|b| b.iter())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::align_of;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use std::thread;

    #[test]
    fn filter_alignment_and_basic_bounds() {
        assert_eq!(align_of::<SanitizerFastFilter>(), 64);
        let f = SanitizerFastFilter::new();
        assert_eq!(f.word_count(), 16_384);
        assert_eq!(f.byte_len(), 128 * 1024);
        assert!(f.is_empty());
        assert!(!f.may_need_check(0x1000, 8));
        assert!(!f.may_need_check(0, 0));

        f.insert_span(0x40_0000, 0x2500);
        assert!(!f.is_empty());
        assert!(f.may_need_check(0x40_0000, 1));
        assert!(f.may_need_check(0x40_1fff, 16));
        assert!(f.may_need_check(0x40_24ff, 1));
        assert!(!f.may_need_check(0x3f_f000, 4));
        assert!(!f.may_need_check(0x40_3000, 4));

        // Disabled filter fails closed (never produces false negatives).
        f.set_enabled(false);
        assert!(f.may_need_check(0x1000, 4));
        f.set_enabled(true);
        assert!(!f.may_need_check(0x1000, 4));

        f.clear();
        assert!(f.is_empty());
        assert!(!f.may_need_check(0x40_0000, 8));
    }

    #[test]
    fn filter_overflow_and_wide_span_fail_closed() {
        let f = SanitizerFastFilter::new();
        f.insert_span(0x1000, 4);
        assert!(f.may_need_check(u64::MAX - 4, 16));
        assert!(f.may_need_check(0, 64 * 1024 * 1024));
    }

    #[test]
    fn filter_four_thread_concurrent_rebuild_zero_false_negatives() {
        let filter = Arc::new(SanitizerFastFilter::new());
        let pinned_spans = [
            FilterSpan::new(0x0010_0000, 0x1000),
            FilterSpan::new(0x0020_3000, 0x2000),
            FilterSpan::new(0x1000_0000, 0x800),
            FilterSpan::new(0x7fff_0000, 0x3000),
        ];
        filter.rebuild_from(pinned_spans);

        let stop = Arc::new(AtomicBool::new(false));
        let mut handles = Vec::new();

        // 1 writer thread rebuilding continuously (always keeping `pinned_spans`).
        let wf = Arc::clone(&filter);
        let ws = Arc::clone(&stop);
        handles.push(thread::spawn(move || {
            for iter in 0u64..80 {
                let mut next = pinned_spans.to_vec();
                for k in 0u64..16 {
                    next.push(FilterSpan::new(0x2000_0000 + ((iter * 17 + k) << 12), 64));
                }
                wf.rebuild_from(next);
            }
            ws.store(true, Ordering::Release);
        }));

        // 3 reader threads asserting zero false negatives on every pinned span.
        for tid in 0u64..3 {
            let rf = Arc::clone(&filter);
            let rs = Arc::clone(&stop);
            handles.push(thread::spawn(move || {
                let mut checks = 0u64;
                while !rs.load(Ordering::Acquire) || checks < 2_000 {
                    for &span in &pinned_spans {
                        let probe_addr = span.addr + ((tid * 128 + checks) % span.len);
                        assert!(
                            rf.may_need_check(probe_addr, 1),
                            "false negative for pinned span {span:?} at {probe_addr:#x} (tid={tid}, iter={checks})"
                        );
                    }
                    checks += 1;
                }
            }));
        }

        for handle in handles {
            handle.join().expect("stress thread must not panic");
        }
        assert_eq!(filter.rebuild_seq() & 1, 0);
    }

    #[test]
    fn span_index_overlap_and_max_len_maintenance() {
        let mut idx: SpanIndex<u32> = SpanIndex::new();
        assert!(idx.is_empty());
        idx.insert(0x100, 0x40, 1);
        idx.insert(0x200, 0x1000, 2);
        idx.insert(0x200, 0x20, 3);
        idx.insert(0x500, 0x10, 4);
        assert_eq!(idx.len(), 4);
        assert_eq!(idx.max_len(), 0x1000);

        assert!(!idx.has_overlap(0x0, 0x100));
        assert!(idx.has_overlap(0xff, 2));
        let hits: Vec<u32> = idx
            .query_point(0x210)
            .into_iter()
            .map(|e| e.value)
            .collect();
        assert_eq!(hits, vec![2, 3]);
        let hits2: Vec<u32> = idx
            .query_overlap(0x505, 4)
            .into_iter()
            .map(|e| e.value)
            .collect();
        assert_eq!(hits2, vec![2, 4]);

        assert_eq!(idx.remove(0x200, 0x1000), Some(2));
        assert_eq!(idx.max_len(), 0x40);
        let hits3: Vec<u32> = idx
            .query_overlap(0x505, 4)
            .into_iter()
            .map(|e| e.value)
            .collect();
        assert_eq!(hits3, vec![4]);
        assert_eq!(idx.remove(0x200, 0x20), Some(3));
        assert_eq!(idx.remove(0x200, 0x20), None);
        idx.clear();
        assert!(idx.is_empty());
        assert_eq!(idx.max_len(), 0);
    }
}
