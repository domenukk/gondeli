//! Sound virtual-to-physical code-page tracking for data-only TLB flushes (`P2-12`).
//!
//! Tracks the backing `4 KiB` physical page frame (`phys_pfn`) observed for every guest virtual
//! code page (`va_pfn`) covered by a compiled native block, partitioned by [`MmuMode`].
//!
//! When a guest executes a global TLB shootdown (`sfence.vma`, `TLBI`, `invpcid`) or switches a
//! root page table (`satp`, `TTBR0`, `CR3`), [`CodePageTracker::revalidate_after_tlb_flush`]
//! validates every cached code page in the active [`MmuMode`] against
//! `SoftMmu::translate_exec_pfn_ro` (skipping contiguous hugepage spans in a single page-table
//! walk) and marks all other [`MmuMode`]s for lazy revalidation upon their next dispatch (since
//! `VaTranslator` adapters inspect the caller's active privilege/security context).
//!
//! Data-only flushes preserve 100% of compiled blocks, direct chains, and L1/Tier-2 state; any
//! executable page whose `VA -> PA` mapping or execute permission changed is invalidated and
//! unchained immediately before execution resumes.

#![cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]

use std::collections::BTreeMap;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
use gndli_core::AddressSpaceId;
use gndli_core::{FastSet, MmuMode, NB_MMU_MODES, new_fast_set};
use gndli_emu::Emulator;

use crate::abi::{CompactBlockKey, JitStats};
use crate::error::JitError;
use crate::helpers::NativeTlb;
use crate::runtime::JitCodeCache;
use crate::tiering::ExecTier;

const _: () = assert!(NB_MMU_MODES <= 16);

/// Mutable runtime handles passed to [`CodePageTracker`] revalidation helpers.
pub(crate) struct VerifyCtx<'a> {
    pub(crate) cache: &'a mut JitCodeCache,
    pub(crate) unsupported: &'a mut FastSet<(CompactBlockKey, ExecTier)>,
    pub(crate) stats: &'a mut JitStats,
}

/// One `(mmu_mode, va_pfn)` entry recorded in [`CodePageTracker`]'s reverse physical-page index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct TrackedVaPage {
    pub(crate) mmu_mode: u8,
    pub(crate) va_pfn: u64,
}

/// Per-`MmuMode` map of cached guest code `va_pfn -> phys_pfn` plus a reverse
/// `phys_pfn -> [(mmu_mode, va_pfn)]` index for selective TLB flushes and paging-mode SMC.
#[derive(Debug)]
pub(crate) struct CodePageTracker {
    by_mode: [BTreeMap<u64, u64>; NB_MMU_MODES],
    by_phys: BTreeMap<u64, Vec<TrackedVaPage>>,
    dirty_va_pages: [FastSet<u64>; NB_MMU_MODES],
    unverified_modes: u16,
    last_paging_enabled: Option<bool>,
}

impl Default for CodePageTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl CodePageTracker {
    /// Creates an empty tracker with no pending mode revalidations.
    pub(crate) fn new() -> Self {
        Self {
            by_mode: core::array::from_fn(|_| BTreeMap::new()),
            by_phys: BTreeMap::new(),
            dirty_va_pages: core::array::from_fn(|_| new_fast_set()),
            unverified_modes: 0,
            last_paging_enabled: None,
        }
    }

    /// Clears all tracked mappings, pending verification bits, and paging-state cache.
    pub(crate) fn clear(&mut self) {
        for map in &mut self.by_mode {
            map.clear();
        }
        self.by_phys.clear();
        for dirty in &mut self.dirty_va_pages {
            dirty.clear();
        }
        self.unverified_modes = 0;
        self.last_paging_enabled = None;
    }

    /// Clears tracked mappings after an automatic code-cache flush while keeping `paging_enabled`.
    pub(crate) fn clear_after_cache_flush(&mut self) {
        for map in &mut self.by_mode {
            map.clear();
        }
        self.by_phys.clear();
        for dirty in &mut self.dirty_va_pages {
            dirty.clear();
        }
        self.unverified_modes = 0;
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
    fn insert_mapping(&mut self, mode_idx: usize, va_pfn: u64, pa_pfn: u64) {
        let entry = TrackedVaPage {
            mmu_mode: mode_idx as u8,
            va_pfn,
        };
        if let Some(prev_pa) = self.by_mode[mode_idx].insert(va_pfn, pa_pfn) {
            if prev_pa == pa_pfn {
                return;
            }
            self.remove_reverse(prev_pa, entry);
        }
        let list = self.by_phys.entry(pa_pfn).or_default();
        if !list.contains(&entry) {
            list.push(entry);
        }
    }

    fn remove_mapping(&mut self, mode_idx: usize, va_pfn: u64) {
        if let Some(old_pa) = self.by_mode[mode_idx].remove(&va_pfn) {
            self.remove_reverse(
                old_pa,
                TrackedVaPage {
                    mmu_mode: mode_idx as u8,
                    va_pfn,
                },
            );
        }
    }

    fn remove_reverse(&mut self, pa_pfn: u64, entry: TrackedVaPage) {
        let empty = if let Some(list) = self.by_phys.get_mut(&pa_pfn) {
            if let Some(pos) = list.iter().position(|e| *e == entry) {
                let _removed = list.swap_remove(pos);
            }
            list.is_empty()
        } else {
            false
        };
        if empty {
            let _old = self.by_phys.remove(&pa_pfn);
        }
    }

    /// Returns all tracked `(mmu_mode, va_pfn)` pages backed by physical PFNs in
    /// `[first_pa_pfn, last_pa_pfn]` (sorted and deduplicated).
    pub(crate) fn lookup_phys_range(
        &self,
        first_pa_pfn: u64,
        last_pa_pfn: u64,
    ) -> Vec<TrackedVaPage> {
        let mut out = Vec::new();
        for (_pa, entries) in self.by_phys.range(first_pa_pfn..=last_pa_pfn) {
            out.extend_from_slice(entries);
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Returns `true` if any tracked virtual code page in any mode maps to `pa_pfn`.
    #[inline]
    #[must_use]
    pub(crate) fn has_phys_page(&self, pa_pfn: u64) -> bool {
        self.by_phys.contains_key(&pa_pfn)
    }

    /// Removes `va_pfn` in `mode_raw` from both forward and reverse tracking maps.
    pub(crate) fn remove_page_in_mode(&mut self, mode_raw: u8, va_pfn: u64) {
        let idx = mode_raw as usize;
        self.remove_mapping(idx, va_pfn);
        self.dirty_va_pages[idx].remove(&va_pfn);
        if self.by_mode[idx].is_empty() {
            self.unverified_modes &= !(1u16 << idx);
        }
    }

    /// Returns any previously recorded `va_pfn` in `mode` whose stored `phys_pfn` differs from
    /// `resolved` (catching an unannounced remap before installing a new block).
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
    pub(crate) fn find_remapped(&self, mode: MmuMode, resolved: &[(u64, u64)]) -> Vec<u64> {
        let map = &self.by_mode[mode.raw() as usize];
        let mut out = Vec::new();
        for &(va_pfn, pa_pfn) in resolved {
            if map.get(&va_pfn).is_some_and(|&prev| prev != pa_pfn) {
                out.push(va_pfn);
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Sets the pending-verification bit for every mode that currently tracks at least one page.
    fn mark_all_populated_unverified(&mut self) {
        for (idx, map) in self.by_mode.iter().enumerate() {
            if !map.is_empty() {
                self.unverified_modes |= 1u16 << idx;
            }
        }
    }

    /// Resolves `(va_pfn, phys_pfn)` into `out` (reusing its allocation) for every `4 KiB` page
    /// covered by `primary` and `extra`.
    ///
    /// Returns `Err(JitError::UnsupportedBlock)` if any page cannot be resolved for execution so
    /// an untracked block is never inserted into the cache.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
    pub(crate) fn resolve_ranges_into(
        emu: &Emulator,
        space: AddressSpaceId,
        entry_pc: u64,
        primary: (u64, u64),
        extra: &[(u64, u64)],
        out: &mut Vec<(u64, u64)>,
    ) -> Result<(), JitError> {
        let mmu = emu.mmu();
        let require_exec = emu.config().check_exec_perm;
        out.clear();
        let mut push_span = |start: u64, len: u64| -> Result<(), JitError> {
            let span = len.max(1);
            let first = start >> 12;
            let last = start.saturating_add(span).saturating_sub(1) >> 12;
            for va_pfn in first..=last {
                if out.iter().any(|&(vp, _)| vp == va_pfn) {
                    continue;
                }
                let (pa_pfn, _sz, executable) = mmu
                    .translate_exec_pfn_ro(space, va_pfn, false)
                    .map_err(|_| JitError::UnsupportedBlock {
                        pc: entry_pc,
                        reason: "code page translation unavailable",
                    })?;
                if require_exec && !executable {
                    return Err(JitError::UnsupportedBlock {
                        pc: entry_pc,
                        reason: "code page not executable",
                    });
                }
                out.push((va_pfn, pa_pfn));
            }
            Ok(())
        };
        push_span(primary.0, primary.1)?;
        for &(s, l) in extra {
            push_span(s, l)?;
        }
        Ok(())
    }

    /// Records previously resolved `(va_pfn, phys_pfn)` pairs for `mode`.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
    pub(crate) fn record_resolved(
        &mut self,
        mode: MmuMode,
        paging_enabled: bool,
        resolved: &[(u64, u64)],
    ) {
        self.last_paging_enabled = Some(paging_enabled);
        let mode_idx = mode.raw() as usize;
        for &(va_pfn, pa_pfn) in resolved {
            self.insert_mapping(mode_idx, va_pfn, pa_pfn);
        }
    }

    /// Drops tracked entries inside `[start, start + len)` for pages no longer present in `cache`.
    pub(crate) fn prune_range(&mut self, start: u64, len: u64, cache: &JitCodeCache) {
        if len == 0 {
            return;
        }
        let first = start >> 12;
        let last = start.saturating_add(len).saturating_sub(1) >> 12;
        // Unpaged SMC (`!paging_enabled()`) invalidates identity-mapped blocks in `[first, last]`
        // directly; mark any cached non-identity VA page in another `MmuMode` backed by those
        // physical PFNs as dirty so `verify_one_mode` invalidates it before that mode resumes.
        for (&pa_pfn, entries) in self.by_phys.range(first..=last) {
            for &entry in entries {
                if entry.va_pfn != pa_pfn {
                    let m = entry.mmu_mode as usize;
                    self.dirty_va_pages[m].insert(entry.va_pfn);
                    self.unverified_modes |= 1u16 << m;
                }
            }
        }
        for idx in 0..NB_MMU_MODES {
            if self.by_mode[idx].is_empty() {
                continue;
            }
            let to_remove: Vec<u64> = self.by_mode[idx]
                .range(first..=last)
                .map(|(&pfn, _)| pfn)
                .filter(|&pfn| !cache.has_page(pfn))
                .collect();
            for pfn in to_remove {
                self.remove_mapping(idx, pfn);
                self.dirty_va_pages[idx].remove(&pfn);
            }
            if self.by_mode[idx].is_empty() {
                self.unverified_modes &= !(1u16 << idx);
            }
        }
    }

    /// Fast-path guard executed before dispatching a compiled block in `active_mode`.
    ///
    /// Returns immediately in O(1) whenever `paging_enabled` is unchanged and `active_mode` has
    /// no pending revalidation.
    #[inline]
    pub(crate) fn ensure_mode_verified(
        &mut self,
        emu: &Emulator,
        active_mode: MmuMode,
        tlb: &mut NativeTlb,
        vctx: &mut VerifyCtx<'_>,
    ) -> Result<usize, JitError> {
        let cur_paging = emu.mmu().paging_enabled();
        let bit = 1u16 << active_mode.raw();
        if self.last_paging_enabled == Some(cur_paging) && (self.unverified_modes & bit) == 0 {
            return Ok(0);
        }
        self.verify_slow(emu, active_mode, cur_paging, tlb, vctx)
    }

    #[cold]
    #[inline(never)]
    fn verify_slow(
        &mut self,
        emu: &Emulator,
        active_mode: MmuMode,
        cur_paging: bool,
        tlb: &mut NativeTlb,
        vctx: &mut VerifyCtx<'_>,
    ) -> Result<usize, JitError> {
        if self.last_paging_enabled != Some(cur_paging) {
            tlb.invalidate_all();
            self.last_paging_enabled = Some(cur_paging);
            if vctx.cache.is_empty() {
                self.clear_after_cache_flush();
                return Ok(0);
            }
            self.mark_all_populated_unverified();
        }
        let bit = 1u16 << active_mode.raw();
        if (self.unverified_modes & bit) == 0 {
            return Ok(0);
        }
        self.verify_one_mode(emu, active_mode, cur_paging, vctx)
    }

    /// Revalidates cached code pages after a data/global TLB flush without discarding unchanged
    /// compiled blocks. Returns the number of stale compiled blocks invalidated.
    pub(crate) fn revalidate_after_tlb_flush(
        &mut self,
        emu: &Emulator,
        vctx: &mut VerifyCtx<'_>,
    ) -> Result<usize, JitError> {
        let cur_paging = emu.mmu().paging_enabled();
        self.last_paging_enabled = Some(cur_paging);
        if vctx.cache.is_empty() {
            self.clear_after_cache_flush();
            return Ok(0);
        }
        self.mark_all_populated_unverified();
        // Verify only the active `MmuMode` eagerly (even when `!cur_paging`, e.g. EL2 running
        // physical addresses while EL1 high-VA blocks live in another `MmuMode`); sibling modes
        // stay marked unverified and are revalidated lazily upon their next dispatch.
        let cur_mode = emu.mmu().current_mmu_mode();
        if (self.unverified_modes & (1u16 << cur_mode.raw())) == 0 {
            return Ok(0);
        }
        self.verify_one_mode(emu, cur_mode, cur_paging, vctx)
    }

    fn verify_one_mode(
        &mut self,
        emu: &Emulator,
        mode: MmuMode,
        cur_paging: bool,
        vctx: &mut VerifyCtx<'_>,
    ) -> Result<usize, JitError> {
        let mode_raw = mode.raw();
        let mode_idx = mode_raw as usize;
        self.unverified_modes &= !(1u16 << mode_raw);
        let dirty = core::mem::take(&mut self.dirty_va_pages[mode_idx]);
        if self.by_mode[mode_idx].is_empty() {
            return Ok(0);
        }
        let mmu = emu.mmu();
        let space = emu.isa_info().default_space;
        let require_exec = emu.config().check_exec_perm;
        let mut stale: Vec<u64> = Vec::new();

        if cur_paging && mmu.current_mmu_mode() != mode {
            // `VaTranslator` adapters inspect the active `(priv, security)` context; fail closed
            // when asked to validate a mode other than `emu.mmu().current_mmu_mode()`.
            stale.extend(self.by_mode[mode_idx].keys().copied());
        } else if !cur_paging {
            for (&va_pfn, &old_pa_pfn) in &self.by_mode[mode_idx] {
                if va_pfn != old_pa_pfn
                    || dirty.contains(&va_pfn)
                    || !mmu.is_phys_page_exec(space, va_pfn, require_exec)
                {
                    stale.push(va_pfn);
                }
            }
        } else {
            let mut span_va_base: u64 = 0;
            let mut span_pa_base: u64 = 0;
            let mut span_va_end: u64 = 0;
            for (&va_pfn, &old_pa_pfn) in &self.by_mode[mode_idx] {
                let ok = if dirty.contains(&va_pfn) {
                    false
                } else if va_pfn >= span_va_base && va_pfn < span_va_end {
                    let expected_pa = span_pa_base.wrapping_add(va_pfn - span_va_base);
                    expected_pa == old_pa_pfn
                        && mmu.is_phys_page_exec(space, old_pa_pfn, require_exec)
                } else {
                    match mmu.translate_exec_pfn_ro(space, va_pfn, true) {
                        Ok((pa_pfn, page_size, executable))
                            if (!require_exec || executable)
                                && pa_pfn == old_pa_pfn
                                && mmu.is_phys_page_exec(space, pa_pfn, require_exec) =>
                        {
                            if page_size > 4_096 && page_size.is_power_of_two() {
                                let pages = page_size >> 12;
                                let mask = pages - 1;
                                let vb = va_pfn & !mask;
                                let pb = pa_pfn & !mask;
                                if (va_pfn - vb) == (pa_pfn - pb) {
                                    span_va_base = vb;
                                    span_pa_base = pb;
                                    span_va_end = vb.saturating_add(pages);
                                }
                            }
                            true
                        }
                        _ => false,
                    }
                };
                if !ok {
                    stale.push(va_pfn);
                }
            }
        }

        if stale.is_empty() {
            let tracked = &self.by_mode[mode_idx];
            vctx.unsupported
                .retain(|(k, _)| k.mmu_mode != mode_raw || tracked.contains_key(&(k.pc >> 12)));
            return Ok(0);
        }
        // `stale` is strictly sorted because it was collected from a `BTreeMap`.
        for &pfn in &stale {
            self.remove_mapping(mode_idx, pfn);
        }
        let tracked = &self.by_mode[mode_idx];
        vctx.unsupported
            .retain(|(k, _)| k.mmu_mode != mode_raw || tracked.contains_key(&(k.pc >> 12)));
        let flushes_before = vctx.stats.flushes;
        let removed = vctx
            .cache
            .invalidate_pages_in_mode(mode_raw, &stale, vctx.stats)?;
        if vctx.stats.flushes != flushes_before {
            self.clear_after_cache_flush();
            vctx.unsupported.clear();
        }
        // `invalidate_pages_in_mode` already bumped `cache.epoch()`, lazily gating `vctx.l1`.
        Ok(removed)
    }
}
