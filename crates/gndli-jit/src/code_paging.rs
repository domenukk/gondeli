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
    pub(crate) ras: &'a mut crate::tier2_ras::ReturnAddressStack,
    pub(crate) stats: &'a mut JitStats,
}

/// One `(mmu_mode, va_pfn)` entry recorded in [`CodePageTracker`]'s reverse physical-page index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct TrackedVaPage {
    pub(crate) mmu_mode: u8,
    pub(crate) va_pfn: u64,
}

/// Resolved `(va_pfn, pa_pfn, is_huge)` entry recorded during block installation.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedCodePage {
    pub(crate) va_pfn: u64,
    pub(crate) pa_pfn: u64,
    pub(crate) is_huge: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TrackedPaPage {
    pa_pfn: u64,
    is_huge: bool,
}

/// Per-`MmuMode` map of cached guest code `va_pfn -> (phys_pfn, is_huge)` plus a reverse
/// `phys_pfn -> [(mmu_mode, va_pfn)]` index for selective TLB flushes and paging-mode SMC.
#[derive(Debug)]
pub(crate) struct CodePageTracker {
    by_mode: [BTreeMap<u64, TrackedPaPage>; NB_MMU_MODES],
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
    fn insert_mapping(&mut self, mode_idx: usize, va_pfn: u64, pa_pfn: u64, is_huge: bool) {
        let entry = TrackedVaPage {
            mmu_mode: mode_idx as u8,
            va_pfn,
        };
        let next = TrackedPaPage { pa_pfn, is_huge };
        if let Some(prev) = self.by_mode[mode_idx].insert(va_pfn, next) {
            if prev.pa_pfn == pa_pfn {
                if prev.is_huge
                    && !is_huge
                    && let Some(slot) = self.by_mode[mode_idx].get_mut(&va_pfn)
                {
                    slot.is_huge = true;
                }
                return;
            }
            self.remove_reverse(prev.pa_pfn, entry);
        }
        let list = self.by_phys.entry(pa_pfn).or_default();
        if !list.contains(&entry) {
            list.push(entry);
        }
    }

    fn remove_mapping(&mut self, mode_idx: usize, va_pfn: u64) {
        if let Some(old) = self.by_mode[mode_idx].remove(&va_pfn) {
            self.remove_reverse(
                old.pa_pfn,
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
    pub(crate) fn find_remapped(&self, mode: MmuMode, resolved: &[ResolvedCodePage]) -> Vec<u64> {
        let map = &self.by_mode[mode.raw() as usize];
        let mut out = Vec::new();
        for &r in resolved {
            if map
                .get(&r.va_pfn)
                .is_some_and(|prev| prev.pa_pfn != r.pa_pfn)
            {
                out.push(r.va_pfn);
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

    /// Resolves `(va_pfn, phys_pfn, is_huge)` into `out` (reusing its allocation) for every
    /// `4 KiB` page covered by `primary` and `extra`.
    ///
    /// Already-tracked pages validate via `SoftMmu.exec_tlb`; newly observed pages query the
    /// architectural translator (`bypass_tlb = true`) once so hugepage-backed entries are never
    /// misclassified as `4 KiB` pages.
    ///
    /// Returns `Err(JitError::UnsupportedBlock)` if any page cannot be resolved for execution so
    /// an untracked block is never inserted into the cache.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
    pub(crate) fn resolve_ranges_into(
        &self,
        emu: &Emulator,
        mode: MmuMode,
        space: AddressSpaceId,
        primary: (u64, u64),
        extra: &[(u64, u64)],
        out: &mut Vec<ResolvedCodePage>,
    ) -> Result<(), JitError> {
        let entry_pc = primary.0;
        let mmu = emu.mmu();
        let require_exec = emu.config().check_exec_perm;
        let tracked = &self.by_mode[mode.raw() as usize];
        out.clear();
        let mut push_span = |start: u64, len: u64| -> Result<(), JitError> {
            let span = len.max(1);
            let first = start >> 12;
            let last = start.saturating_add(span).saturating_sub(1) >> 12;
            for va_pfn in first..=last {
                if out.iter().any(|r| r.va_pfn == va_pfn) {
                    continue;
                }
                let prev = tracked.get(&va_pfn).copied();
                let (pa_pfn, sz, executable) = mmu
                    .translate_exec_pfn_ro(space, va_pfn, prev.is_none())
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
                let (final_pa, is_huge) = match prev {
                    Some(p) if p.pa_pfn == pa_pfn => (pa_pfn, p.is_huge || sz > 4_096),
                    Some(_) => {
                        let (pa2, sz2, exec2) = mmu
                            .translate_exec_pfn_ro(space, va_pfn, true)
                            .map_err(|_| JitError::UnsupportedBlock {
                                pc: entry_pc,
                                reason: "code page translation unavailable",
                            })?;
                        if require_exec && !exec2 {
                            return Err(JitError::UnsupportedBlock {
                                pc: entry_pc,
                                reason: "code page not executable",
                            });
                        }
                        (pa2, sz2 > 4_096)
                    }
                    None => (pa_pfn, sz > 4_096),
                };
                out.push(ResolvedCodePage {
                    va_pfn,
                    pa_pfn: final_pa,
                    is_huge,
                });
            }
            Ok(())
        };
        push_span(primary.0, primary.1)?;
        for &(s, l) in extra {
            push_span(s, l)?;
        }
        Ok(())
    }

    /// Records previously resolved `(va_pfn, phys_pfn, is_huge)` entries for `mode`.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
    pub(crate) fn record_resolved(
        &mut self,
        mode: MmuMode,
        paging_enabled: bool,
        resolved: &[ResolvedCodePage],
    ) {
        self.last_paging_enabled = Some(paging_enabled);
        let mode_idx = mode.raw() as usize;
        for &r in resolved {
            self.insert_mapping(mode_idx, r.va_pfn, r.pa_pfn, r.is_huge);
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
            for (&va_pfn, &tracked) in &self.by_mode[mode_idx] {
                if va_pfn != tracked.pa_pfn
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
            let mut newly_huge: Vec<u64> = Vec::new();
            for (&va_pfn, &tracked) in &self.by_mode[mode_idx] {
                let old_pa_pfn = tracked.pa_pfn;
                let ok = if dirty.contains(&va_pfn) {
                    false
                } else if va_pfn >= span_va_base && va_pfn < span_va_end {
                    let expected_pa = span_pa_base.wrapping_add(va_pfn - span_va_base);
                    expected_pa == old_pa_pfn
                        && mmu.is_phys_page_exec(space, old_pa_pfn, require_exec)
                } else {
                    // Non-huge 4 KiB pages cannot have unannounced hugepage siblings, and both
                    // `flush_all_tlbs()` and targeted `invalidate_vpn(va_pfn)` always evict
                    // `SoftMmu.exec_tlb`; hugepage entries always bypass `exec_tlb` to catch
                    // sibling sub-page remaps even when the architectural TLB was cleared.
                    match mmu.translate_exec_pfn_ro(space, va_pfn, tracked.is_huge) {
                        Ok((pa_pfn, page_size, executable))
                            if (!require_exec || executable)
                                && pa_pfn == old_pa_pfn
                                && mmu.is_phys_page_exec(space, pa_pfn, require_exec) =>
                        {
                            if page_size > 4_096 && page_size.is_power_of_two() {
                                if !tracked.is_huge {
                                    newly_huge.push(va_pfn);
                                }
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
            for vp in newly_huge {
                if let Some(slot) = self.by_mode[mode_idx].get_mut(&vp) {
                    slot.is_huge = true;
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
            vctx.ras.clear_all();
        } else if removed > 0 {
            vctx.ras.on_pages_invalidated();
        }
        // `invalidate_pages_in_mode` already bumped `cache.epoch()`, lazily gating `vctx.l1`.
        Ok(removed)
    }
}

#[cfg(feature = "cranelift")]
#[inline]
const fn sext_u64(val: u64, size: u8) -> i64 {
    let bits = (size as u32) * 8;
    if bits >= 64 {
        val as i64
    } else {
        ((val << (64 - bits)) as i64) >> (64 - bits)
    }
}

#[cfg(feature = "cranelift")]
pub(crate) fn eval_const_alu(
    op: gndli_sleigh::PcodeOp,
    l: u64,
    lsz: u8,
    r: Option<(u64, u8)>,
    dsz: u8,
) -> Option<u64> {
    use gndli_sleigh::PcodeOp;
    let dm = crate::pcode_opt::width_mask(dsz);
    let bits = u64::from(lsz) * 8;
    Some(match (op, r) {
        (PcodeOp::Copy | PcodeOp::IntZExt, None) => l & dm,
        (PcodeOp::IntSExt, None) => (sext_u64(l, lsz) as u64) & dm,
        (PcodeOp::IntNegate, None) => (!l) & dm,
        (PcodeOp::Int2Comp, None) => l.wrapping_neg() & dm,
        (PcodeOp::BoolNegate, None) => u64::from(l == 0),
        (PcodeOp::IntAdd, Some((rv, _))) => l.wrapping_add(rv) & dm,
        (PcodeOp::IntSub, Some((rv, _))) => l.wrapping_sub(rv) & dm,
        (PcodeOp::IntAnd, Some((rv, _))) => (l & rv) & dm,
        (PcodeOp::IntOr, Some((rv, _))) => (l | rv) & dm,
        (PcodeOp::IntXor, Some((rv, _))) => (l ^ rv) & dm,
        (PcodeOp::IntEqual, Some((rv, _))) => u64::from(l == rv),
        (PcodeOp::IntNotEqual, Some((rv, _))) => u64::from(l != rv),
        (PcodeOp::IntLess, Some((rv, _))) => u64::from(l < rv),
        (PcodeOp::IntLessEqual, Some((rv, _))) => u64::from(l <= rv),
        (PcodeOp::IntSLess, Some((rv, rsz))) => u64::from(sext_u64(l, lsz) < sext_u64(rv, rsz)),
        (PcodeOp::IntSLessEqual, Some((rv, rsz))) => {
            u64::from(sext_u64(l, lsz) <= sext_u64(rv, rsz))
        }
        (PcodeOp::BoolAnd, Some((rv, _))) => u64::from(l != 0 && rv != 0),
        (PcodeOp::BoolOr, Some((rv, _))) => u64::from(l != 0 || rv != 0),
        (PcodeOp::BoolXor, Some((rv, _))) => u64::from((l != 0) ^ (rv != 0)),
        (PcodeOp::IntLeft, Some((rv, _))) if rv < bits => (l << rv) & dm,
        (PcodeOp::IntRight, Some((rv, _))) if rv < bits => (l >> rv) & dm,
        (PcodeOp::IntSRight, Some((rv, _))) if rv < bits => ((sext_u64(l, lsz) >> rv) as u64) & dm,
        _ => return None,
    })
}

#[cfg(feature = "cranelift")]
#[derive(Default)]
struct UniqueLive {
    lo: u128,
    hi: Vec<u32>,
}

#[cfg(feature = "cranelift")]
impl UniqueLive {
    fn clear(&mut self) {
        self.lo = 0;
        self.hi.clear();
    }
    fn is_live(&self, off: u32, sz: u8) -> bool {
        (0..u32::from(sz)).any(|b| {
            let p = off.wrapping_add(b);
            if p < 128 {
                (self.lo & (1u128 << p)) != 0
            } else {
                self.hi.contains(&p)
            }
        })
    }
    fn mark_range(&mut self, off: u32, sz: u32) {
        for b in 0..sz {
            let p = off.wrapping_add(b);
            if p < 128 {
                self.lo |= 1u128 << p;
            } else if !self.hi.contains(&p) {
                self.hi.push(p);
            }
        }
    }
    fn mark(&mut self, op: crate::pcode_opt::OptOperand) {
        if let crate::pcode_opt::OptOperand::Unique { offset, size } = op {
            self.mark_range(offset, u32::from(size));
        }
    }
    fn kill(&mut self, d: crate::pcode_opt::OptDest) {
        if let crate::pcode_opt::OptDest::Unique { offset, size } = d {
            for b in 0..u32::from(size) {
                let p = offset.wrapping_add(b);
                if p < 128 {
                    self.lo &= !(1u128 << p);
                } else {
                    self.hi.retain(|&x| x != p);
                }
            }
        }
    }
}

/// Bit-exact algebraic simplification, constant propagation, accumulator folding (`push`/`pop`),
/// and dead-`Unique` elimination across straight-line instructions in an [`crate::pcode_opt::OptBlock`].
/// Every guest `Reg` write is preserved in place so trap/fault/digest semantics stay 100% exact.
#[cfg(feature = "cranelift")]
pub(crate) fn simplify_opt_block_algebra(opt: &mut crate::pcode_opt::OptBlock) {
    use crate::pcode_opt::{BranchTarget, OptDest, OptInstKind, OptOp, OptOperand, width_mask};
    use crate::tier1_cache::{op_touches_dest, opt_dest_overlaps, opt_op_overlaps_dest};
    use gndli_sleigh::PcodeOp;

    let (mut reg_consts, mut uniq_consts, mut uniq_alias, mut uniq_bools) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut out, mut keep, mut ulive) = (Vec::new(), Vec::new(), UniqueLive::default());
    let mut delta_ops: isize = 0;

    let inval = |rc: &mut Vec<(u32, u8, u64)>,
                 uc: &mut Vec<(u32, u8, u64)>,
                 ua: &mut Vec<(u32, u8, OptOperand)>,
                 ub: &mut Vec<(u32, u8)>,
                 d: OptDest| {
        match d {
            OptDest::Reg { offset, size } => {
                let end = offset.saturating_add(u32::from(size));
                rc.retain(|&(o, s, _)| !(o < end && offset < o.saturating_add(u32::from(s))));
            }
            OptDest::Unique { offset, size } => {
                let end = offset.saturating_add(u32::from(size));
                uc.retain(|&(o, s, _)| !(o < end && offset < o.saturating_add(u32::from(s))));
                ub.retain(|&(o, s)| !(o < end && offset < o.saturating_add(u32::from(s))));
            }
        }
        ua.retain(|&(o, s, src)| {
            !opt_dest_overlaps(OptDest::Unique { offset: o, size: s }, d)
                && !opt_op_overlaps_dest(src, d)
        });
    };

    for inst in &mut opt.insts {
        let OptInstKind::Ops { ops, .. } = &mut inst.kind else {
            reg_consts.clear();
            continue;
        };
        if ops.is_empty()
            || ops.iter().any(|op| {
                matches!(
                    op,
                    OptOp::Branch {
                        target: BranchTarget::IntraOp(_)
                    } | OptOp::CBranch {
                        target: BranchTarget::IntraOp(_),
                        ..
                    } | OptOp::BailIfNonZero { .. }
                        | OptOp::CallOtherInline { .. }
                        | OptOp::Float { .. }
                        | OptOp::FloatExt { .. }
                        | OptOp::VecFloat { .. }
                        | OptOp::RvvOp { .. }
                        | OptOp::AvxGather { .. }
                        | OptOp::VecInt { .. }
                        | OptOp::VecMem { .. }
                )
            })
        {
            reg_consts.clear();
            continue;
        }
        let orig_len = ops.len();
        uniq_consts.clear();
        uniq_alias.clear();
        uniq_bools.clear();
        out.clear();
        let mut pending_adj: Option<(usize, OptDest, PcodeOp, OptOperand, u64)> = None;

        for &raw_op in ops.iter() {
            let sub = |x: OptOperand, allow_c: bool| -> OptOperand {
                let mut cur = x;
                if let OptOperand::Unique { offset, size } = cur {
                    if allow_c
                        && let Some(&(_, _, v)) = uniq_consts
                            .iter()
                            .rev()
                            .find(|&&(o, s, _)| o == offset && s == size)
                    {
                        return OptOperand::Const { value: v, size };
                    }
                    if let Some(&(_, _, src)) = uniq_alias
                        .iter()
                        .rev()
                        .find(|&&(o, s, _)| o == offset && s == size)
                    {
                        cur = src;
                    }
                }
                if allow_c
                    && let OptOperand::Reg { offset, size } = cur
                    && let Some(&(_, _, v)) = reg_consts
                        .iter()
                        .rev()
                        .find(|&&(o, s, _)| o == offset && s == size)
                {
                    return OptOperand::Const { value: v, size };
                }
                cur
            };

            let op = match raw_op {
                OptOp::Alu {
                    op: k,
                    dst,
                    lhs,
                    rhs,
                } => crate::compile::simplify_alu_op(
                    k,
                    dst,
                    sub(lhs, true),
                    rhs.map(|r| sub(r, true)),
                    &uniq_bools,
                ),
                OptOp::SubPiece {
                    dst,
                    src,
                    byte_offset,
                } => {
                    let (ns, dsz) = (sub(src, true), dst.size());
                    if let OptOperand::Const { value, size } = ns {
                        let sh = u32::from(byte_offset) * 8;
                        let v = if sh < 64 {
                            ((value & width_mask(size)) >> sh) & width_mask(dsz)
                        } else {
                            0
                        };
                        OptOp::Alu {
                            op: PcodeOp::Copy,
                            dst,
                            lhs: OptOperand::Const {
                                value: v,
                                size: dsz,
                            },
                            rhs: None,
                        }
                    } else if byte_offset == 0 && ns.size() == dsz {
                        OptOp::Alu {
                            op: PcodeOp::Copy,
                            dst,
                            lhs: ns,
                            rhs: None,
                        }
                    } else {
                        OptOp::SubPiece {
                            dst,
                            src: ns,
                            byte_offset,
                        }
                    }
                }
                OptOp::LoadRam { dst, addr } => OptOp::LoadRam {
                    dst,
                    addr: sub(addr, true),
                },
                OptOp::LoadRamPair {
                    addr,
                    dst_lo,
                    dst_hi,
                } => OptOp::LoadRamPair {
                    addr: sub(addr, true),
                    dst_lo,
                    dst_hi,
                },
                OptOp::StoreRam { addr, val } => OptOp::StoreRam {
                    addr: sub(addr, true),
                    val: sub(val, true),
                },
                OptOp::StoreRamPair { addr, lo, hi } => OptOp::StoreRamPair {
                    addr: sub(addr, true),
                    lo: sub(lo, true),
                    hi: sub(hi, true),
                },
                OptOp::StoreRamSpan {
                    addr,
                    src_unique,
                    byte_len,
                } => OptOp::StoreRamSpan {
                    addr: sub(addr, true),
                    src_unique,
                    byte_len,
                },
                OptOp::ArmBranchInd {
                    target,
                    tmode,
                    tmode_bit,
                } => OptOp::ArmBranchInd {
                    target: sub(target, false),
                    tmode: sub(tmode, false),
                    tmode_bit,
                },
                OptOp::BranchInd { target } => OptOp::BranchInd {
                    target: sub(target, false),
                },
                OptOp::CBranch { target, cond } => OptOp::CBranch {
                    target,
                    cond: sub(cond, false),
                },
                other => other,
            };

            if let OptOp::Alu {
                op: PcodeOp::Copy,
                dst,
                lhs,
                rhs: None,
            } = op
                && lhs == dst.as_operand()
            {
                continue;
            }
            let mut folded_adj = false;
            if let OptOp::Alu {
                op: k @ (PcodeOp::IntAdd | PcodeOp::IntSub),
                dst,
                lhs,
                rhs: Some(OptOperand::Const { value, size }),
            } = op
                && dst.size() == size
                && lhs.size() == size
                && matches!(size, 4 | 8)
            {
                if let Some((p_idx, p_dst, p_op, p_base, p_k)) = pending_adj
                    && p_dst == dst
                    && lhs == dst.as_operand()
                    && p_op == k
                {
                    let nk = p_k.wrapping_add(value) & width_mask(size);
                    out[p_idx] = OptOp::Alu {
                        op: p_op,
                        dst,
                        lhs: p_base,
                        rhs: Some(OptOperand::Const { value: nk, size }),
                    };
                    pending_adj = Some((p_idx, p_dst, p_op, p_base, nk));
                    folded_adj = true;
                } else {
                    pending_adj = Some((out.len(), dst, k, lhs, value & width_mask(size)));
                }
            } else if let Some((_, p_dst, _, p_base, _)) = pending_adj {
                let (rd, wd) = op_touches_dest(op, p_dst);
                let base_w = match p_base {
                    OptOperand::Reg { offset, size } => {
                        op_touches_dest(op, OptDest::Reg { offset, size }).1
                    }
                    OptOperand::Unique { offset, size } => {
                        op_touches_dest(op, OptDest::Unique { offset, size }).1
                    }
                    OptOperand::Const { .. } => false,
                };
                if rd || wd || base_w || !matches!(op, OptOp::Alu { .. } | OptOp::SubPiece { .. }) {
                    pending_adj = None;
                }
            }
            match op {
                OptOp::Alu {
                    op: k,
                    dst,
                    lhs,
                    rhs,
                } => {
                    inval(
                        &mut reg_consts,
                        &mut uniq_consts,
                        &mut uniq_alias,
                        &mut uniq_bools,
                        dst,
                    );
                    if k == PcodeOp::Copy && rhs.is_none() {
                        match (dst, lhs) {
                            (OptDest::Reg { offset, size }, OptOperand::Const { value, .. }) => {
                                reg_consts.push((offset, size, value & width_mask(size)));
                            }
                            (OptDest::Unique { offset, size }, OptOperand::Const { value, .. }) => {
                                uniq_consts.push((offset, size, value & width_mask(size)));
                            }
                            (OptDest::Unique { offset, size }, src) if src.size() == size => {
                                uniq_alias.push((offset, size, src));
                            }
                            _ => {}
                        }
                    } else if let OptDest::Unique { offset, size } = dst
                        && matches!(
                            k,
                            PcodeOp::BoolAnd
                                | PcodeOp::BoolOr
                                | PcodeOp::BoolXor
                                | PcodeOp::BoolNegate
                                | PcodeOp::IntEqual
                                | PcodeOp::IntNotEqual
                                | PcodeOp::IntLess
                                | PcodeOp::IntLessEqual
                                | PcodeOp::IntSLess
                                | PcodeOp::IntSLessEqual
                                | PcodeOp::IntCarry
                                | PcodeOp::IntSCarry
                                | PcodeOp::IntSBorrow
                        )
                    {
                        uniq_bools.push((offset, size));
                    }
                }
                OptOp::SubPiece { dst, .. }
                | OptOp::LoadRam { dst, .. }
                | OptOp::LoadSpace { dst, .. }
                | OptOp::DivRem { dst, .. }
                | OptOp::UMulHi { dst, .. } => {
                    inval(
                        &mut reg_consts,
                        &mut uniq_consts,
                        &mut uniq_alias,
                        &mut uniq_bools,
                        dst,
                    );
                }
                OptOp::LoadRamPair { dst_lo, dst_hi, .. } => {
                    for d in [dst_lo, dst_hi] {
                        inval(
                            &mut reg_consts,
                            &mut uniq_consts,
                            &mut uniq_alias,
                            &mut uniq_bools,
                            d,
                        );
                    }
                }
                OptOp::StoreRam { .. }
                | OptOp::StoreRamPair { .. }
                | OptOp::StoreRamQuad { .. }
                | OptOp::StoreRamSpan { .. }
                | OptOp::StoreSpace { .. }
                | OptOp::ZeroCacheLine { .. } => {}
                _ => {
                    reg_consts.clear();
                    uniq_consts.clear();
                    uniq_alias.clear();
                    uniq_bools.clear();
                }
            }
            if !folded_adj {
                out.push(op);
            }
        }

        // Backward pass: fuse `PureOp u, ..; Copy dst, u` (when `u` is dead) & drop dead `Unique`s.
        ulive.clear();
        keep.clear();
        keep.resize(out.len(), true);
        for idx in (0..out.len()).rev() {
            let cur = out[idx];
            if let OptOp::Alu {
                op: PcodeOp::Copy,
                dst,
                lhs:
                    OptOperand::Unique {
                        offset: uo,
                        size: usz,
                    },
                rhs: None,
            } = cur
                && dst.size() == usz
                && idx > 0
                && !ulive.is_live(uo, usz)
                && let OptOp::Alu { dst: pd, .. } | OptOp::SubPiece { dst: pd, .. } =
                    &mut out[idx - 1]
                && *pd
                    == (OptDest::Unique {
                        offset: uo,
                        size: usz,
                    })
            {
                *pd = dst;
                keep[idx] = false;
                continue;
            }
            match cur {
                OptOp::Alu { dst, lhs, rhs, .. } => {
                    if let OptDest::Unique { offset, size } = dst
                        && !ulive.is_live(offset, size)
                    {
                        keep[idx] = false;
                        continue;
                    }
                    ulive.kill(dst);
                    ulive.mark(lhs);
                    if let Some(r) = rhs {
                        ulive.mark(r);
                    }
                }
                OptOp::SubPiece { dst, src, .. } => {
                    if let OptDest::Unique { offset, size } = dst
                        && !ulive.is_live(offset, size)
                    {
                        keep[idx] = false;
                        continue;
                    }
                    ulive.kill(dst);
                    ulive.mark(src);
                }
                OptOp::UMulHi { dst, lhs, rhs } | OptOp::DivRem { dst, lhs, rhs, .. } => {
                    ulive.kill(dst);
                    ulive.mark(lhs);
                    ulive.mark(rhs);
                }
                OptOp::LoadRam { dst, addr } | OptOp::LoadSpace { dst, addr, .. } => {
                    ulive.kill(dst);
                    ulive.mark(addr);
                }
                OptOp::LoadRamPair {
                    addr,
                    dst_lo,
                    dst_hi,
                } => {
                    ulive.kill(dst_lo);
                    ulive.kill(dst_hi);
                    ulive.mark(addr);
                }
                OptOp::StoreRam { addr, val } | OptOp::StoreSpace { addr, val, .. } => {
                    ulive.mark(addr);
                    ulive.mark(val);
                }
                OptOp::StoreRamPair { addr, lo, hi } => {
                    for o in [addr, lo, hi] {
                        ulive.mark(o);
                    }
                }
                OptOp::StoreRamQuad { addr, words } => {
                    ulive.mark(addr);
                    for w in words {
                        ulive.mark(w);
                    }
                }
                OptOp::StoreRamSpan {
                    addr,
                    src_unique,
                    byte_len,
                } => {
                    ulive.mark(addr);
                    ulive.mark_range(src_unique, u32::from(byte_len));
                }
                OptOp::ZeroCacheLine { addr }
                | OptOp::BranchInd { target: addr }
                | OptOp::CBranch { cond: addr, .. } => ulive.mark(addr),
                OptOp::ArmBranchInd { target, tmode, .. } => {
                    ulive.mark(target);
                    ulive.mark(tmode);
                }
                OptOp::UDiv128 {
                    dst_q,
                    dst_r,
                    lo,
                    hi,
                    div,
                }
                | OptOp::SDiv128 {
                    dst_q,
                    dst_r,
                    lo,
                    hi,
                    div,
                } => {
                    for d in [dst_q, dst_r] {
                        ulive.kill(d);
                    }
                    for o in [lo, hi, div] {
                        ulive.mark(o);
                    }
                }
                OptOp::CsrAccess { dst, val, .. } | OptOp::FastSysreg { dst, val, .. } => {
                    if let Some(d) = dst {
                        ulive.kill(d);
                    }
                    if let Some(v) = val {
                        ulive.mark(v);
                    }
                }
                _ => {}
            }
        }
        ops.clear();
        for (ri, &op) in out.iter().enumerate() {
            if keep[ri] {
                ops.push(op);
            }
        }
        delta_ops += ops.len() as isize - orig_len as isize;
    }

    opt.opt_op_count = (opt.opt_op_count as isize + delta_ops).max(0) as usize;
}
