//! Content-addressed instruction lift caches with live-memory SMC verification.
//!
//! Lookups follow a two-level scheme `(spec_digest, addr, ctx) -> (bytes_len, bytes_hash, inst)`
//! so callers do not need to know an instruction's length before probing, while every hit still
//! verifies the exact byte length and BLAKE3 digest against live memory (eliminating stale hits
//! on self-modifying code and specification upgrades).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use gndli_core::{AddrRange, Address, FastMap, new_fast_map};
use gndli_sleigh::ContextState;

use crate::model::{LiftStats, LiftedInst};

/// Thread-safe cache mapping `(spec_digest, addr, context)` to verified [`LiftedInst`] entries.
pub trait LiftCache: Send + Sync {
    /// Look up a cached instruction and verify its length and BLAKE3 digest against live memory
    /// returned by `mem_peek(addr, bytes_len)`.
    fn get_verified(
        &self,
        spec_digest: [u8; 32],
        addr: Address,
        ctx: ContextState,
        mem_peek: &mut dyn FnMut(Address, usize) -> Option<Vec<u8>>,
    ) -> Option<LiftedInst>;

    /// Insert or replace a [`LiftedInst`] in the cache.
    fn put(&self, inst: LiftedInst);

    /// Invalidate every cached instruction whose byte span overlaps `range`.
    fn invalidate_range(&self, range: AddrRange);

    /// Remove all entries from the cache.
    fn invalidate_all(&self);

    /// Return a snapshot of cache counters.
    fn stats(&self) -> LiftStats;
}

impl<C: LiftCache + ?Sized> LiftCache for Arc<C> {
    fn get_verified(
        &self,
        spec_digest: [u8; 32],
        addr: Address,
        ctx: ContextState,
        mem_peek: &mut dyn FnMut(Address, usize) -> Option<Vec<u8>>,
    ) -> Option<LiftedInst> {
        (**self).get_verified(spec_digest, addr, ctx, mem_peek)
    }

    fn put(&self, inst: LiftedInst) {
        (**self).put(inst);
    }

    fn invalidate_range(&self, range: AddrRange) {
        (**self).invalidate_range(range);
    }

    fn invalidate_all(&self) {
        (**self).invalidate_all();
    }

    fn stats(&self) -> LiftStats {
        (**self).stats()
    }
}

/// No-op [`LiftCache`] that never retains entries (useful for tests and cold-lift benchmarks).
#[derive(Debug, Default)]
pub struct NullLiftCache {
    misses: AtomicU64,
    decoded_insns: AtomicU64,
    pcode_ops: AtomicU64,
}

impl NullLiftCache {
    /// Create a new [`NullLiftCache`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            misses: AtomicU64::new(0),
            decoded_insns: AtomicU64::new(0),
            pcode_ops: AtomicU64::new(0),
        }
    }
}

impl LiftCache for NullLiftCache {
    fn get_verified(
        &self,
        _spec_digest: [u8; 32],
        _addr: Address,
        _ctx: ContextState,
        _mem_peek: &mut dyn FnMut(Address, usize) -> Option<Vec<u8>>,
    ) -> Option<LiftedInst> {
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    fn put(&self, inst: LiftedInst) {
        self.decoded_insns.fetch_add(1, Ordering::Relaxed);
        self.pcode_ops
            .fetch_add(inst.decoded.ops.len() as u64, Ordering::Relaxed);
    }

    fn invalidate_range(&self, _range: AddrRange) {}

    fn invalidate_all(&self) {}

    fn stats(&self) -> LiftStats {
        LiftStats {
            cache_hits: 0,
            cache_misses: self.misses.load(Ordering::Relaxed),
            decoded_insns: self.decoded_insns.load(Ordering::Relaxed),
            pcode_ops: self.pcode_ops.load(Ordering::Relaxed),
            blocks: 0,
        }
    }
}

type LookupKey = ([u8; 32], Address, ContextState);

#[derive(Clone, Debug)]
struct LruEntry {
    seq: u64,
    bytes_len: u8,
    bytes_hash: [u8; 32],
    inst: LiftedInst,
}

#[derive(Debug)]
struct LruState {
    capacity: usize,
    next_seq: u64,
    max_entry_len: u8,
    entries: FastMap<LookupKey, LruEntry>,
    addr_index: BTreeSet<LookupKey>,
    order: BTreeMap<u64, LookupKey>,
    spec_counts: FastMap<[u8; 32], usize>,
    stats: LiftStats,
}

impl LruState {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            next_seq: 1,
            max_entry_len: 0,
            entries: new_fast_map(),
            addr_index: BTreeSet::new(),
            order: BTreeMap::new(),
            spec_counts: new_fast_map(),
            stats: LiftStats::default(),
        }
    }

    fn alloc_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        if let Some(next) = seq.checked_add(1) {
            self.next_seq = next;
            return seq;
        }
        // Re-index existing sequence numbers densely if `u64::MAX` is ever approached.
        let ordered: Vec<LookupKey> = self.order.values().copied().collect();
        self.order.clear();
        let mut cursor = 1u64;
        for key in ordered {
            if let Some(entry) = self.entries.get_mut(&key) {
                entry.seq = cursor;
                let _prev = self.order.insert(cursor, key);
                cursor += 1;
            }
        }
        self.next_seq = cursor + 1;
        cursor
    }

    fn remove_key(&mut self, key: &LookupKey) -> Option<LruEntry> {
        let entry = self.entries.remove(key)?;
        let _idx_removed = self.addr_index.remove(key);
        let _removed = self.order.remove(&entry.seq);
        if let Some(count) = self.spec_counts.get_mut(&key.0) {
            if *count <= 1 {
                let _dropped = self.spec_counts.remove(&key.0);
            } else {
                *count -= 1;
            }
        }
        Some(entry)
    }

    fn insert_entry(&mut self, inst: LiftedInst, count_stats: bool) {
        if count_stats {
            self.stats.decoded_insns = self.stats.decoded_insns.saturating_add(1);
            self.stats.pcode_ops = self
                .stats
                .pcode_ops
                .saturating_add(inst.decoded.ops.len() as u64);
        }
        let expected_span = inst.decoded.len.checked_add(inst.decoded.delay_slot_bytes);
        if self.capacity == 0 || inst.decoded.len == 0 || expected_span != Some(inst.key.bytes_len)
        {
            return;
        }
        let key = (inst.key.spec_digest, inst.key.addr, inst.key.context);
        let bytes_len = inst.key.bytes_len;
        let bytes_hash = inst.key.bytes_hash;
        let _old = self.remove_key(&key);
        while self.entries.len() >= self.capacity {
            let Some((_oldest_seq, oldest_key)) = self.order.pop_first() else {
                break;
            };
            let _evicted = self.entries.remove(&oldest_key);
            let _idx_evicted = self.addr_index.remove(&oldest_key);
            if let Some(count) = self.spec_counts.get_mut(&oldest_key.0) {
                if *count <= 1 {
                    let _dropped = self.spec_counts.remove(&oldest_key.0);
                } else {
                    *count -= 1;
                }
            }
        }
        let seq = self.alloc_seq();
        if bytes_len > self.max_entry_len {
            self.max_entry_len = bytes_len;
        }
        let _prev_order = self.order.insert(seq, key);
        let _prev_idx = self.addr_index.insert(key);
        let _prev_entry = self.entries.insert(
            key,
            LruEntry {
                seq,
                bytes_len,
                bytes_hash,
                inst,
            },
        );
        *self.spec_counts.entry(key.0).or_insert(0) += 1;
    }

    fn invalidate_range(&mut self, range: AddrRange) {
        if range.start >= range.end || self.entries.is_empty() {
            return;
        }
        let scan_start = range.start.saturating_sub(u64::from(self.max_entry_len));
        let lo_addr = Address::new(range.space, scan_start);
        let hi_addr = Address::new(range.space, range.end.saturating_sub(1));
        let mut specs: Vec<[u8; 32]> = self.spec_counts.keys().copied().collect();
        specs.sort_unstable();
        let mut to_remove = Vec::new();
        for spec in specs {
            let lo = (spec, lo_addr, ContextState::ZERO);
            let hi = (spec, hi_addr, ContextState::from_words([u32::MAX; 4]));
            for &key in self.addr_index.range(lo..=hi) {
                let Some(entry) = self.entries.get(&key) else {
                    continue;
                };
                let start = key.1.offset;
                let end = start.saturating_add(u64::from(entry.bytes_len));
                if start < range.end && end > range.start {
                    to_remove.push(key);
                }
            }
        }
        for key in to_remove {
            let _removed = self.remove_key(&key);
        }
        if self.entries.is_empty() {
            self.max_entry_len = 0;
        }
    }
}

fn lock_state(mutex: &Mutex<LruState>) -> MutexGuard<'_, LruState> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Deterministic, bounded, `Send + Sync` in-memory LRU lift cache (`wasm32`-compatible).
///
/// Eviction order is driven strictly by a monotonic `u64` sequence counter (never wall-clock
/// time or randomized hashing), producing identical cache residency across runs and targets.
#[derive(Debug)]
pub struct LruLiftCache {
    state: Mutex<LruState>,
}

impl LruLiftCache {
    /// Create a new bounded [`LruLiftCache`] holding at most `capacity` instructions.
    ///
    /// A `capacity` of `0` disables caching while still counting misses and decoded stats.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            state: Mutex::new(LruState::new(capacity)),
        }
    }

    /// Return the configured maximum number of cached instructions.
    #[must_use]
    pub fn capacity(&self) -> usize {
        lock_state(&self.state).capacity
    }

    /// Return the current number of cached instructions.
    #[must_use]
    pub fn len(&self) -> usize {
        lock_state(&self.state).entries.len()
    }

    /// Return `true` when the cache holds zero entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        lock_state(&self.state).entries.is_empty()
    }

    /// Reset all accumulated statistics counters to zero without clearing cached entries.
    pub fn reset_stats(&self) {
        lock_state(&self.state).stats = LiftStats::default();
    }
}

impl LiftCache for LruLiftCache {
    fn get_verified(
        &self,
        spec_digest: [u8; 32],
        addr: Address,
        ctx: ContextState,
        mem_peek: &mut dyn FnMut(Address, usize) -> Option<Vec<u8>>,
    ) -> Option<LiftedInst> {
        let key = (spec_digest, addr, ctx);
        let candidate = {
            let mut state = lock_state(&self.state);
            match state.entries.get(&key) {
                Some(entry) => (entry.bytes_len, entry.bytes_hash),
                None => {
                    state.stats.cache_misses = state.stats.cache_misses.saturating_add(1);
                    return None;
                }
            }
        };

        // Invoke `mem_peek` outside the mutex to prevent deadlock or poisoning on panic.
        let expected_len = usize::from(candidate.0);
        let verified = match mem_peek(addr, expected_len) {
            Some(bytes) if bytes.len() >= expected_len => {
                *blake3::hash(&bytes[..expected_len]).as_bytes() == candidate.1
            }
            _ => false,
        };

        let mut state = lock_state(&self.state);
        if verified {
            let still_matches = state
                .entries
                .get(&key)
                .is_some_and(|e| e.bytes_len == candidate.0 && e.bytes_hash == candidate.1);
            if still_matches {
                let new_seq = state.alloc_seq();
                if let Some(entry) = state.entries.get_mut(&key) {
                    let old_seq = entry.seq;
                    entry.seq = new_seq;
                    let inst = entry.inst.clone();
                    let _old = state.order.remove(&old_seq);
                    let _new = state.order.insert(new_seq, key);
                    state.stats.cache_hits = state.stats.cache_hits.saturating_add(1);
                    return Some(inst);
                }
            }
        } else {
            let is_same_stale = state
                .entries
                .get(&key)
                .is_some_and(|e| e.bytes_len == candidate.0 && e.bytes_hash == candidate.1);
            if is_same_stale {
                let _evicted = state.remove_key(&key);
            }
        }
        state.stats.cache_misses = state.stats.cache_misses.saturating_add(1);
        None
    }

    fn put(&self, inst: LiftedInst) {
        lock_state(&self.state).insert_entry(inst, true);
    }

    fn invalidate_range(&self, range: AddrRange) {
        lock_state(&self.state).invalidate_range(range);
    }

    fn invalidate_all(&self) {
        let mut state = lock_state(&self.state);
        state.entries.clear();
        state.addr_index.clear();
        state.order.clear();
        state.spec_counts.clear();
        state.max_entry_len = 0;
    }

    fn stats(&self) -> LiftStats {
        lock_state(&self.state).stats
    }
}
