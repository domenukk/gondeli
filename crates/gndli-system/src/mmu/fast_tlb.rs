// SPDX-License-Identifier: MIT OR Apache-2.0
//! O(1) direct-mapped `4 KiB` + 16-entry MRU superpage lookup cache layered in front of
//! deterministic `BTreeMap` architectural TLBs (`#![forbid(unsafe_code)]`, `wasm32`-clean).
//!
//! Purely a derived lookup acceleration structure: skipped during `serde` serialization and
//! always compares equal in `PartialEq`/`Eq` so architectural state equality and `postcard`
//! snapshot wire formats remain 100% unchanged.

#![forbid(unsafe_code)]

use crate::trust::SecurityState;

const FAST_4K_ENTRIES: usize = 512;
const FAST_4K_MASK: usize = FAST_4K_ENTRIES - 1;
const FAST_4K_OCC_WORDS: usize = FAST_4K_ENTRIES / 64;
const FAST_SUPER_ENTRIES: usize = 16;

/// Encode [`SecurityState`] into 18 collision-free tag bits.
#[inline]
pub(crate) const fn encode_sec_bits(sec: SecurityState) -> u64 {
    match sec {
        SecurityState::NonSecure => 0,
        SecurityState::Secure => 1,
        SecurityState::Root => 2,
        SecurityState::Realm => 3,
        SecurityState::TrustDomain(id) => 0x1_0000 | (id as u64),
    }
}

/// Pack AArch64 VMSAv8-64 `(security, vmid, use_s2, is_global, asid)` into a collision-free `u64`.
#[inline]
pub(crate) const fn a64_fast_ctx(
    sec: SecurityState,
    vmid: u16,
    use_s2: bool,
    is_global: bool,
    asid: u16,
) -> u64 {
    let asid_bits = if is_global { 0u64 } else { asid as u64 };
    asid_bits
        | ((is_global as u64) << 16)
        | ((use_s2 as u64) << 17)
        | ((vmid as u64) << 18)
        | (encode_sec_bits(sec) << 34)
}

/// Pack ARMv7 LPAE `(security, is_global, asid)` into a collision-free `u64`.
#[inline]
pub(crate) const fn lpae_fast_ctx(sec: SecurityState, is_global: bool, asid: u8) -> u64 {
    let asid_bits = if is_global { 0u64 } else { asid as u64 };
    asid_bits | ((is_global as u64) << 8) | (encode_sec_bits(sec) << 9)
}

#[derive(Clone, Copy, Debug)]
struct Fast4kSlot<T: Copy> {
    vpn: u64,
    ctx: u64,
    entry: T,
}

#[derive(Clone, Copy, Debug)]
struct FastSuperSlot<T: Copy> {
    va_base: u64,
    page_size: u64,
    ctx: u64,
    entry: T,
}

/// Fast O(1) + 16-entry MRU superpage cache backed by an authoritative `BTreeMap` TLB.
#[derive(Clone, Debug)]
pub(crate) struct FastTlbCache<T: Copy> {
    pages: Box<[Option<Fast4kSlot<T>>]>,
    occ: [u64; FAST_4K_OCC_WORDS],
    supers: [Option<FastSuperSlot<T>>; FAST_SUPER_ENTRIES],
    super_len: usize,
    /// `true` once any slot has been evicted (or after `serde` default-init) so callers know
    /// whether the authoritative `BTreeMap` TLB may contain entries absent from this cache.
    has_eviction: bool,
}

impl<T: Copy> Default for FastTlbCache<T> {
    fn default() -> Self {
        Self {
            pages: vec![None; FAST_4K_ENTRIES].into_boxed_slice(),
            occ: [0u64; FAST_4K_OCC_WORDS],
            supers: [None; FAST_SUPER_ENTRIES],
            super_len: 0,
            has_eviction: true,
        }
    }
}

impl<T: Copy> PartialEq for FastTlbCache<T> {
    #[inline]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl<T: Copy> Eq for FastTlbCache<T> {}

impl<T: Copy> FastTlbCache<T> {
    /// Construct an empty cache (complete with respect to an empty authoritative `BTreeMap`).
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            pages: vec![None; FAST_4K_ENTRIES].into_boxed_slice(),
            occ: [0u64; FAST_4K_OCC_WORDS],
            supers: [None; FAST_SUPER_ENTRIES],
            super_len: 0,
            has_eviction: false,
        }
    }

    /// Return `true` when no entry has been evicted since construction / last [`Self::clear_all`],
    /// guaranteeing that a cache miss implies the backing `BTreeMap` also misses.
    #[inline]
    pub(crate) const fn is_complete(&self) -> bool {
        !self.has_eviction
    }

    /// Mark the cache as incomplete with respect to the backing `BTreeMap` (used when clearing the
    /// fast cache after a partial `BTreeMap::retain` that left entries in the backing map).
    #[inline]
    pub(crate) fn mark_incomplete(&mut self) {
        self.has_eviction = true;
    }

    /// Probe superpages (with MRU move-to-front) and the direct-mapped `4 KiB` table for `va`
    /// matching either `cur_ctx` (non-global) or `global_ctx` (global).
    #[inline]
    pub(crate) fn lookup(&mut self, va: u64, cur_ctx: u64, global_ctx: u64) -> Option<T> {
        let slen = self.super_len;
        if slen > 0 {
            for i in 0..slen {
                if let Some(slot) = self.supers[i]
                    && (slot.ctx == cur_ctx || slot.ctx == global_ctx)
                    && va >= slot.va_base
                    && (va - slot.va_base) < slot.page_size
                {
                    if i > 0 {
                        self.supers.swap(0, i);
                    }
                    return Some(slot.entry);
                }
            }
        }
        let vpn = va >> 12;
        let idx = (vpn as usize) & FAST_4K_MASK;
        if let Some(slot) = self.pages[idx]
            && slot.vpn == vpn
            && (slot.ctx == cur_ctx || slot.ctx == global_ctx)
        {
            return Some(slot.entry);
        }
        None
    }

    /// Read-only probe without MRU promotion (used by `AT_*` / `&self` lookups).
    #[inline]
    pub(crate) fn lookup_ro(&self, va: u64, cur_ctx: u64, global_ctx: u64) -> Option<T> {
        for slot in self.supers[..self.super_len].iter().flatten() {
            if (slot.ctx == cur_ctx || slot.ctx == global_ctx)
                && va >= slot.va_base
                && (va - slot.va_base) < slot.page_size
            {
                return Some(slot.entry);
            }
        }
        let vpn = va >> 12;
        let idx = (vpn as usize) & FAST_4K_MASK;
        if let Some(slot) = self.pages[idx]
            && slot.vpn == vpn
            && (slot.ctx == cur_ctx || slot.ctx == global_ctx)
        {
            return Some(slot.entry);
        }
        None
    }

    /// Insert or update a translated entry (`page_size == 4096` into direct-mapped table,
    /// larger mappings into the 16-entry MRU superpage array).
    #[inline]
    pub(crate) fn insert(&mut self, va_base: u64, page_size: u64, ctx: u64, entry: T) {
        if page_size <= 4096 {
            let vpn = va_base >> 12;
            let idx = (vpn as usize) & FAST_4K_MASK;
            if let Some(old) = self.pages[idx]
                && (old.vpn != vpn || old.ctx != ctx)
            {
                self.has_eviction = true;
            }
            self.pages[idx] = Some(Fast4kSlot { vpn, ctx, entry });
            self.occ[idx >> 6] |= 1u64 << (idx & 63);
            return;
        }
        let new_slot = FastSuperSlot {
            va_base,
            page_size,
            ctx,
            entry,
        };
        let slen = self.super_len;
        for i in 0..slen {
            if let Some(s) = self.supers[i]
                && s.va_base == va_base
                && s.page_size == page_size
                && s.ctx == ctx
            {
                self.supers[i] = Some(new_slot);
                if i > 0 {
                    self.supers.swap(0, i);
                }
                return;
            }
        }
        let insert_at = if slen < FAST_SUPER_ENTRIES {
            self.super_len = slen + 1;
            slen
        } else {
            self.has_eviction = true;
            FAST_SUPER_ENTRIES - 1
        };
        // Shift down by 1 so the newest entry sits at index 0 (MRU).
        for j in (1..=insert_at).rev() {
            self.supers[j] = self.supers[j - 1];
        }
        self.supers[0] = Some(new_slot);
    }

    /// Clear all cached entries in `O(live)` time.
    #[inline]
    pub(crate) fn clear_all(&mut self) {
        for (w, word) in self.occ.iter_mut().enumerate() {
            let mut bits = *word;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                self.pages[(w << 6) | b] = None;
            }
            *word = 0;
        }
        for slot in &mut self.supers[..self.super_len] {
            *slot = None;
        }
        self.super_len = 0;
        self.has_eviction = false;
    }

    /// Invalidate any cached `4 KiB` or superpage entry covering `va`.
    #[inline]
    pub(crate) fn invalidate_va(&mut self, va: u64) {
        let vpn = va >> 12;
        let idx = (vpn as usize) & FAST_4K_MASK;
        if let Some(slot) = self.pages[idx]
            && slot.vpn == vpn
        {
            self.pages[idx] = None;
            self.occ[idx >> 6] &= !(1u64 << (idx & 63));
        }
        let mut i = 0usize;
        while i < self.super_len {
            if let Some(slot) = self.supers[i]
                && va >= slot.va_base
                && (va - slot.va_base) < slot.page_size
            {
                self.super_len -= 1;
                self.supers[i] = self.supers[self.super_len];
                self.supers[self.super_len] = None;
            } else {
                i += 1;
            }
        }
    }

    /// Retain only cached entries satisfying `keep(&entry)`.
    pub(crate) fn retain(&mut self, mut keep: impl FnMut(&T) -> bool) {
        for (w, word) in self.occ.iter_mut().enumerate() {
            let mut bits = *word;
            let mut next_word = bits;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let idx = (w << 6) | b;
                if let Some(slot) = self.pages[idx]
                    && !keep(&slot.entry)
                {
                    self.pages[idx] = None;
                    next_word &= !(1u64 << b);
                }
            }
            *word = next_word;
        }
        let mut i = 0usize;
        while i < self.super_len {
            if let Some(slot) = self.supers[i]
                && !keep(&slot.entry)
            {
                self.super_len -= 1;
                self.supers[i] = self.supers[self.super_len];
                self.supers[self.super_len] = None;
            } else {
                i += 1;
            }
        }
    }
}
