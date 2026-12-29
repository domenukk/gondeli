//! Cache invalidation, TLB-flush revalidation, breakpoint control, Wasm compilation entry points,
//! and Tier-0 / SMC helpers split from `engine.rs` to keep every module strictly under `1,200` LOC.

use gndli_core::{AddrRange, Address};
use gndli_emu::{EmuExit, Emulator};
#[cfg(feature = "cit-runtime")]
use gndli_lift::BasicBlock;
#[cfg(feature = "cit-runtime")]
use gndli_sleigh::IsaInfo;

#[cfg(feature = "cit-runtime")]
use cit::BuiltWasmJitModule;

#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use crate::code_paging::VerifyCtx;
use crate::engine::JitEngine;
use crate::error::JitError;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use crate::l1::record_smc_eviction;
#[cfg(feature = "cit-runtime")]
use crate::wasm_jit::compile_block_to_wasm;

impl JitEngine {
    /// Invalidates all compiled blocks overlapping `[start, start + len)` (e.g. after guest SMC,
    /// external debugger patching, or a VA-range TLB shootdown including hugepage spans).
    ///
    /// # Errors
    /// Propagates [`JitError::Chain`] if unchaining fails.
    pub fn invalidate_range(&mut self, start: u64, len: u64) -> Result<usize, JitError> {
        #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
        {
            if len == 0 {
                return Ok(0);
            }
            self.pending_epoch_wrap_flush = false;
            self.tlb.invalidate_range(start, len);
            let fp = (start >> 12).saturating_sub(1);
            let lp = start.saturating_add(len).saturating_sub(1) >> 12;
            self.unsupported_keys
                .retain(|(k, _)| (k.pc >> 12) < fp || (k.pc >> 12) > lp);
            if let Some(cache) = &mut self.cache {
                let flushes_before = self.stats.flushes;
                let removed = cache.invalidate_range(start, len, &mut self.stats)?;
                if self.stats.flushes != flushes_before {
                    self.code_pages.clear_after_cache_flush();
                    self.unsupported_keys.clear();
                    self.l1.clear();
                    self.ibtc.clear();
                    self.t1_ibtc.clear();
                    self.any_float_compiled = false;
                } else {
                    self.code_pages.prune_range(start, len, cache);
                }
                Ok(removed)
            } else {
                Ok(0)
            }
        }
        #[cfg(not(all(feature = "cit-runtime", not(target_family = "wasm"))))]
        {
            let _ignored = (start, len);
            Ok(0)
        }
    }

    /// Flushes inline data TLBs after a guest TLB shootdown (`sfence.vma`, `TLBI`, `invpcid`) or
    /// root page-table switch (`satp`, `TTBR0`, `CR3`) **without** discarding compiled JIT blocks
    /// whose executable `VA -> PA` mappings are unchanged.
    ///
    /// Call **after** invalidating the architectural `VaTranslator` TLB and calling
    /// `emu.mmu_mut().flush_all_tlbs()` (and updating `paging_enabled` / `mmu_mode`). Any
    /// executable page in the active `MmuMode` whose physical mapping or execute permission
    /// changed is invalidated and unchained immediately; other `MmuMode`s are marked for lazy
    /// revalidation before their next dispatch. Falls back to [`Self::flush`] if `emu` differs
    /// from the last-bound `SoftMmu` instance or has pending SMC events.
    ///
    /// Returns the number of stale compiled blocks invalidated (`0` for pure data-only flushes).
    ///
    /// # Errors
    /// Propagates [`JitError::Chain`] if unchaining or fallback flush fails.
    pub fn flush_data_tlbs(&mut self, emu: &Emulator) -> Result<usize, JitError> {
        #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
        {
            self.tlb.invalidate_all();
            let mmu_id = emu.mmu().instance_id();
            if self.last_mmu_id.is_some_and(|id| id != mmu_id)
                || self.pending_epoch_wrap_flush
                || emu.mmu().has_smc_events()
            {
                return self.flush();
            }
            let Some(cache) = &mut self.cache else {
                return Ok(0);
            };
            let mut vctx = VerifyCtx {
                cache,
                unsupported: &mut self.unsupported_keys,
                stats: &mut self.stats,
            };
            self.code_pages.revalidate_after_tlb_flush(emu, &mut vctx)
        }
        #[cfg(not(all(feature = "cit-runtime", not(target_family = "wasm"))))]
        {
            let _ignored = emu;
            Ok(0)
        }
    }

    /// Flushes the entire compiled code cache via `cit::JitPageArena::code_cache_flush_chained`.
    ///
    /// # Errors
    /// Propagates [`JitError::Chain`] if unchaining fails.
    pub fn flush(&mut self) -> Result<usize, JitError> {
        self.controller.reset();
        #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
        {
            self.pending_epoch_wrap_flush = false;
            self.l1.clear();
            self.ibtc.clear();
            self.t1_ibtc.clear();
            self.any_float_compiled = false;
            self.tlb.invalidate_all();
            self.code_pages.clear();
            self.shadow_tlb.clear();
            self.unsupported_keys.clear();
            self.smc_pc_churn.clear();
            self.shadow_spec.clear();
            if let Some(cache) = &mut self.cache {
                cache.flush_all(&mut self.stats)
            } else {
                Ok(0)
            }
        }
        #[cfg(not(all(feature = "cit-runtime", not(target_family = "wasm"))))]
        {
            Ok(0)
        }
    }

    /// Arms a patchable breakpoint hook site on `addr` (invalidating interior-overlapping blocks).
    ///
    /// # Errors
    /// Propagates [`JitError::Chain`] if hook patching fails.
    pub fn enable_breakpoint(&mut self, addr: Address) -> Result<usize, JitError> {
        #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
        {
            self.ibtc.clear();
            self.t1_ibtc.clear();
            if let Some(cache) = &mut self.cache {
                cache.enable_breakpoint(addr.offset, &mut self.stats)
            } else {
                Ok(0)
            }
        }
        #[cfg(not(all(feature = "cit-runtime", not(target_family = "wasm"))))]
        {
            let _ignored = addr;
            Ok(0)
        }
    }

    /// Disarms a patchable breakpoint hook site on `addr`.
    ///
    /// # Errors
    /// Propagates [`JitError::Chain`] if hook patching fails.
    pub fn disable_breakpoint(&mut self, addr: Address) -> Result<usize, JitError> {
        #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
        {
            if let Some(cache) = &mut self.cache {
                cache.disable_breakpoint(addr.offset)
            } else {
                Ok(0)
            }
        }
        #[cfg(not(all(feature = "cit-runtime", not(target_family = "wasm"))))]
        {
            let _ignored = addr;
            Ok(0)
        }
    }

    /// Compiles `block` to a deterministic WebAssembly 2.0 binary module using
    /// `cit::wasm::WasmJitModuleBuilder`.
    ///
    /// # Errors
    /// Propagates [`compile_block_to_wasm`] errors.
    #[cfg(feature = "cit-runtime")]
    pub fn compile_wasm_block(
        &mut self,
        block: &BasicBlock,
        isa: &IsaInfo,
    ) -> Result<BuiltWasmJitModule, JitError> {
        let built = self.wasm.compile_block(block, isa)?;
        self.stats.wasm_compiles = self.stats.wasm_compiles.saturating_add(1);
        Ok(built)
    }

    /// Stateless convenience helper forwarding to [`compile_block_to_wasm`].
    ///
    /// # Errors
    /// Propagates [`compile_block_to_wasm`] errors.
    #[cfg(feature = "cit-runtime")]
    pub fn compile_wasm_module(
        block: &BasicBlock,
        isa: &IsaInfo,
    ) -> Result<BuiltWasmJitModule, JitError> {
        compile_block_to_wasm(block, isa)
    }

    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) fn step_tier0_bounded(
        &mut self,
        emu: &mut Emulator,
        remaining: &mut u64,
        cold_block: bool,
    ) -> Result<Option<EmuExit>, JitError> {
        let before = emu.icount();
        let exit = if cold_block {
            emu.step_cold_block_bounded(*remaining)
        } else {
            emu.step_insn_with_budget(*remaining)
        };
        let delta = emu.icount().saturating_sub(before);
        self.stats.tier0_insns = self.stats.tier0_insns.saturating_add(delta);
        self.drain_emu_smc(emu)?;
        *remaining = remaining.saturating_sub(delta.max(1));
        Ok((!matches!(exit, EmuExit::StepLimit)).then_some(exit))
    }

    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) fn reset_for_new_mmu(
        &mut self,
        emu: &Emulator,
        mmu_id: u64,
    ) -> Result<(), JitError> {
        self.controller.reset();
        self.l1.clear();
        self.ibtc.clear();
        self.t1_ibtc.clear();
        self.any_float_compiled = false;
        self.tlb.invalidate_all();
        self.code_pages.clear();
        self.shadow_tlb.clear();
        self.synced_emu_bps.clear();
        self.last_bp_epoch = None;
        self.unsupported_keys.clear();
        self.smc_pc_churn.clear();
        self.shadow_spec.clear();
        self.pending_epoch_wrap_flush = false;
        self.last_emu_mmu_mode = None;
        self.last_emu_shadow_mode = None;
        if let Some(cache) = &mut self.cache
            && !cache.is_empty()
        {
            let _flushed = cache.flush_all(&mut self.stats)?;
        }
        self.last_mmu_id = Some(mmu_id);
        self.last_shared_epochs = emu
            .mmu()
            .has_shared_ram()
            .then(|| emu.mmu().shared_ram_epochs());
        Ok(())
    }

    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) fn sync_fp_fast(&mut self, fp_fast: bool) -> Result<(), JitError> {
        if fp_fast != self.last_fp_fast {
            self.last_fp_fast = fp_fast;
            self.unsupported_keys.clear();
            if !fp_fast && self.any_float_compiled {
                self.l1.clear();
                self.ibtc.clear();
                self.t1_ibtc.clear();
                self.code_pages.clear_after_cache_flush();
                self.any_float_compiled = false;
                if let Some(cache) = &mut self.cache {
                    let _removed = cache.flush_all(&mut self.stats)?;
                }
            }
        }
        Ok(())
    }

    /// Synchronize cached TLB, L1 block table, and compiled code cache with any attached
    /// `SharedRamRegion` structural (`data_version`) or cross-core SMC (`smc_epoch`) updates.
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) fn sync_shared_ram_epochs(&mut self, emu: &Emulator) -> Result<(), JitError> {
        let now = emu
            .mmu()
            .has_shared_ram()
            .then(|| emu.mmu().shared_ram_epochs());
        if self.last_shared_epochs == now {
            return Ok(());
        }
        match (self.last_shared_epochs, now) {
            (Some(prev), Some(cur)) if prev.smc_epoch == cur.smc_epoch => {
                self.tlb.invalidate_all();
                self.l1.clear();
            }
            _ => {
                let _flushed = self.flush()?;
            }
        }
        self.last_shared_epochs = now;
        Ok(())
    }

    pub(crate) fn run_tier0_only(
        &mut self,
        emu: &mut Emulator,
        max_insns: u64,
    ) -> Result<EmuExit, JitError> {
        let before = emu.icount();
        let exit = emu.run(max_insns);
        let delta = emu.icount().saturating_sub(before);
        self.stats.tier0_insns = self.stats.tier0_insns.saturating_add(delta);
        self.drain_emu_smc(emu)?;
        Ok(exit)
    }

    pub(crate) fn drain_emu_smc(&mut self, emu: &mut Emulator) -> Result<(), JitError> {
        let events = emu.drain_smc_events();
        if events.is_empty() {
            return Ok(());
        }
        self.handle_smc_events_for_emu(emu, &events)
    }

    pub(crate) fn handle_smc_events_for_emu(
        &mut self,
        emu: &mut Emulator,
        events: &[AddrRange],
    ) -> Result<(), JitError> {
        if events.is_empty() {
            return Ok(());
        }
        if emu.mmu().paging_enabled() {
            return self.invalidate_paging_smc_events(emu, events);
        }
        for range in events {
            let len = range.end.saturating_sub(range.start);
            let _inv = self.invalidate_range_for_emu(emu, range.start, len)?;
        }
        Ok(())
    }

    fn invalidate_paging_smc_events(
        &mut self,
        emu: &mut Emulator,
        events: &[AddrRange],
    ) -> Result<(), JitError> {
        #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
        {
            const FULL_FLUSH_SPAN: u64 = 1u64 << 32;
            let default_space = emu.isa_info().default_space;
            let needs_full = events.iter().any(|r| {
                r.space == default_space && r.end.saturating_sub(r.start) >= FULL_FLUSH_SPAN
            });
            if needs_full {
                let _flushed = self.flush()?;
                if !emu.config().mark_executed_code && !emu.config().stop_on_smc {
                    emu.mmu_mut().clear_all_code_bits(default_space);
                }
                return Ok(());
            }
            const SUBPAGE_LIMIT: u64 = 16;
            const MAX_CLEAR_PAGES: usize = 256;
            const MAX_UNSUPPORTED_INSN_BYTES: u64 = 32;
            const PAGE_BYTES: u64 = 4_096;
            let mut by_mode_pfns: [Vec<u64>; gndli_core::NB_MMU_MODES] =
                core::array::from_fn(|_| Vec::new());
            let mut by_mode_ranges: [Vec<crate::runtime_inv::VaSpan>; gndli_core::NB_MMU_MODES] =
                core::array::from_fn(|_| Vec::new());
            let mut any_full_page = [false; gndli_core::NB_MMU_MODES];
            let mut touched_pa_pfns: Vec<u64> = Vec::new();
            let mut any_affected = false;
            for range in events {
                if range.space != default_space || range.end <= range.start {
                    continue;
                }
                let first_pa = range.start >> 12;
                let last_pa = range.end.saturating_sub(1) >> 12;
                let span_pages = last_pa - first_pa + 1;
                if span_pages <= SUBPAGE_LIMIT {
                    for pa_pfn in first_pa..=last_pa {
                        if touched_pa_pfns.len() < MAX_CLEAR_PAGES {
                            touched_pa_pfns.push(pa_pfn);
                        }
                        let lo_off = if pa_pfn == first_pa {
                            range.start & 0xfff
                        } else {
                            0
                        };
                        let hi_off = if pa_pfn == last_pa {
                            ((range.end - 1) & 0xfff) + 1
                        } else {
                            PAGE_BYTES
                        };
                        for tracked in self.code_pages.lookup_phys_range(pa_pfn, pa_pfn) {
                            let m = tracked.mmu_mode as usize;
                            let va_base = tracked.va_pfn << 12;
                            if let Some(end) = va_base.checked_add(hi_off) {
                                by_mode_ranges[m].push(crate::runtime_inv::VaSpan {
                                    start: va_base + lo_off,
                                    end,
                                });
                            } else {
                                // Top virtual page (`u64::MAX >> 12`) ending at `u64::MAX + 1`
                                // cannot be expressed as a half-open `u64` range; invalidate the
                                // whole page so byte `u64::MAX` is never skipped.
                                any_full_page[m] = true;
                            }
                            by_mode_pfns[m].push(tracked.va_pfn);
                            any_affected = true;
                        }
                    }
                } else {
                    for tracked in self.code_pages.lookup_phys_range(first_pa, last_pa) {
                        let m = tracked.mmu_mode as usize;
                        by_mode_pfns[m].push(tracked.va_pfn);
                        any_full_page[m] = true;
                        any_affected = true;
                    }
                    let cap = MAX_CLEAR_PAGES.saturating_sub(touched_pa_pfns.len()) as u64;
                    if span_pages <= cap {
                        touched_pa_pfns.extend(first_pa..=last_pa);
                    }
                }
            }
            if any_affected {
                self.tlb.invalidate_all();
                self.pending_epoch_wrap_flush = false;
                let flushes_before = self.stats.flushes;
                for mode_idx in 0..gndli_core::NB_MMU_MODES {
                    let pfns = &mut by_mode_pfns[mode_idx];
                    if pfns.is_empty() {
                        continue;
                    }
                    pfns.sort_unstable();
                    pfns.dedup();
                    let ranges = &by_mode_ranges[mode_idx];
                    let mode_raw = mode_idx as u8;
                    let use_subpage = !any_full_page[mode_idx] && !ranges.is_empty();
                    if use_subpage {
                        self.unsupported_keys.retain(|(k, _)| {
                            k.mmu_mode != mode_raw
                                || !ranges.iter().any(|span| {
                                    k.pc < span.end
                                        && k.pc.saturating_add(MAX_UNSUPPORTED_INSN_BYTES)
                                            > span.start
                                })
                        });
                    } else {
                        self.unsupported_keys.retain(|(k, _)| {
                            if k.mmu_mode != mode_raw {
                                return true;
                            }
                            let kp = k.pc >> 12;
                            pfns.binary_search(&kp).is_err()
                                && pfns.binary_search(&kp.saturating_add(1)).is_err()
                        });
                    }
                    if let Some(cache) = &mut self.cache {
                        let _removed = if use_subpage {
                            cache.invalidate_ranges_in_mode(mode_raw, ranges, &mut self.stats)?
                        } else {
                            cache.invalidate_pages_in_mode(mode_raw, pfns, &mut self.stats)?
                        };
                        if self.stats.flushes != flushes_before {
                            self.code_pages.clear_after_cache_flush();
                            self.unsupported_keys.clear();
                            self.l1.clear();
                            self.ibtc.clear();
                            self.t1_ibtc.clear();
                            self.any_float_compiled = false;
                            break;
                        }
                        for &pfn in pfns.iter() {
                            if !use_subpage || !cache.has_page_in_mode(mode_raw, pfn) {
                                self.code_pages.remove_page_in_mode(mode_raw, pfn);
                            }
                        }
                    } else {
                        for &pfn in pfns.iter() {
                            self.code_pages.remove_page_in_mode(mode_raw, pfn);
                        }
                    }
                }
            }
            if !emu.config().mark_executed_code
                && !emu.config().stop_on_smc
                && !touched_pa_pfns.is_empty()
            {
                touched_pa_pfns.sort_unstable();
                touched_pa_pfns.dedup();
                for pa_pfn in touched_pa_pfns {
                    if !self.code_pages.has_phys_page(pa_pfn) {
                        emu.mmu_mut().clear_code_phys_page(default_space, pa_pfn);
                    }
                }
            }
            Ok(())
        }
        #[cfg(not(all(feature = "cit-runtime", not(target_family = "wasm"))))]
        {
            let _ignored = (emu, events);
            Ok(())
        }
    }

    pub(crate) fn invalidate_range_for_emu(
        &mut self,
        emu: &mut Emulator,
        start: u64,
        len: u64,
    ) -> Result<usize, JitError> {
        #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
        {
            if len == 0 {
                return Ok(0);
            }
            if emu.mmu().paging_enabled() {
                return self.flush();
            }
            self.pending_epoch_wrap_flush = false;
            self.tlb.invalidate_range(start, len);
            let fp = (start >> 12).saturating_sub(1);
            let lp = start.saturating_add(len).saturating_sub(1) >> 12;
            self.unsupported_keys
                .retain(|(k, _)| (k.pc >> 12) < fp || (k.pc >> 12) > lp);
            let Some(cache) = &mut self.cache else {
                return Ok(0);
            };
            let flushes_before = self.stats.flushes;
            let (removed_pcs, uncovered) =
                cache.invalidate_range_collecting(start, len, &mut self.stats)?;
            if self.stats.flushes != flushes_before {
                self.code_pages.clear_after_cache_flush();
                self.unsupported_keys.clear();
                self.l1.clear();
                self.ibtc.clear();
                self.t1_ibtc.clear();
                self.any_float_compiled = false;
            } else {
                self.code_pages.prune_range(start, len, cache);
            }
            if !removed_pcs.is_empty() {
                record_smc_eviction(emu, &mut self.smc_pc_churn, &removed_pcs, &uncovered)?;
            }
            Ok(removed_pcs.len())
        }
        #[cfg(not(all(feature = "cit-runtime", not(target_family = "wasm"))))]
        {
            let _ignored = (emu, start, len);
            Ok(0)
        }
    }
}
