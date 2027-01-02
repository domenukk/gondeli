//! Cache invalidation, TLB-flush revalidation, breakpoint control, Wasm compilation entry points,
//! and Tier-0 / SMC helpers split from `engine.rs` to keep every module strictly under `1,200` LOC.

use std::path::Path;

#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use gndli_core::new_fast_map;
use gndli_core::{AddrRange, Address, MmuMode, ShadowTagMode};
use gndli_emu::{EmuExit, Emulator};
#[cfg(feature = "cit-runtime")]
use gndli_lift::BasicBlock;
#[cfg(feature = "cit-runtime")]
use gndli_sleigh::IsaInfo;

#[cfg(feature = "cit-runtime")]
use cit::BuiltWasmJitModule;

use crate::block_cache::{
    BlockCacheStats, PersistentBlockCache, PersistentBlockCacheConfig, SharedBlockCache,
};
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use crate::code_paging::VerifyCtx;
use crate::engine::JitEngine;
use crate::error::JitError;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use crate::l1::record_smc_eviction;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use crate::runtime::JitCodeCache;
#[cfg(feature = "cit-runtime")]
use crate::wasm_jit::compile_block_to_wasm;

impl core::fmt::Debug for JitEngine {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("JitEngine")
            .field("config", &self.config())
            .field("stats", self.stats())
            .finish_non_exhaustive()
    }
}

impl JitEngine {
    /// Returns the active MMU translation/privilege mode tagged into [`crate::CompactBlockKey`].
    #[inline]
    #[must_use]
    pub const fn mmu_mode(&self) -> MmuMode {
        self.mmu_mode
    }

    /// Switches the active MMU mode without flushing the compiled code cache.
    ///
    /// Preserves sibling per-`MmuMode` inline native TLB and IBTC banks so returning to a prior
    /// privilege mode keeps its translations warm while isolating each mode's bank.
    ///
    /// # Panics
    /// Panics if `mode.raw() as usize >= gndli_core::NB_MMU_MODES` (matching
    /// `SoftMmu::set_mmu_mode`).
    #[inline]
    pub fn set_mmu_mode(&mut self, mode: MmuMode) {
        assert!(
            mode.is_valid(),
            "invalid MmuMode {} (must be < {})",
            mode.raw(),
            gndli_core::NB_MMU_MODES
        );
        #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
        {
            self.mmu_mode_explicit = true;
        }
        if self.mmu_mode != mode {
            self.mmu_mode = mode;
        }
    }

    /// Returns the active intercept bitmask tagged into [`crate::CompactBlockKey`].
    #[inline]
    #[must_use]
    pub const fn intercept_mask(&self) -> u16 {
        self.intercept_mask
    }

    /// Updates the active intercept bitmask without flushing the compiled code cache.
    #[inline]
    pub fn set_intercept_mask(&mut self, mask: u16) {
        let fast_bit = if self.fast_sysregs_enabled {
            crate::abi::ENABLE_FAST_SYSREGS
        } else {
            0
        };
        self.intercept_mask = (mask & !crate::abi::ENABLE_FAST_SYSREGS) | fast_bit;
    }

    /// Returns the active `CALLOTHER` handler epoch tagged into [`crate::CompactBlockKey`].
    #[inline]
    #[must_use]
    pub const fn callother_epoch(&self) -> u32 {
        self.callother_epoch
    }

    /// Advances the `CALLOTHER` epoch without flushing the code cache (schedules a flush only if
    /// the 32-bit counter wraps back to `0`).
    #[inline]
    pub fn bump_callother_epoch(&mut self) -> u32 {
        let next = self.callother_epoch.wrapping_add(1);
        self.callother_epoch = next;
        #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
        if next == 0 {
            self.pending_epoch_wrap_flush = true;
        }
        next
    }

    /// Returns the active shadow-tag operating mode tagged into [`crate::CompactBlockKey`].
    #[inline]
    #[must_use]
    pub const fn shadow_mode(&self) -> ShadowTagMode {
        self.shadow_mode
    }

    /// Updates the active shadow-tag operating mode without flushing the compiled code cache.
    #[inline]
    pub fn set_shadow_mode(&mut self, mode: ShadowTagMode) {
        #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
        {
            self.shadow_mode_explicit = true;
        }
        self.shadow_mode = mode;
    }

    /// Returns the current register-shadow non-zero bitmask (`0` = all registers clean).
    #[inline]
    #[must_use]
    pub const fn shadow_nonzero_mask(&self) -> u64 {
        self.shadow_nonzero_mask
    }

    /// Sets the register-shadow non-zero bitmask consulted by the untainted fast path.
    #[inline]
    pub fn set_shadow_nonzero_mask(&mut self, mask: u64) {
        self.shadow_nonzero_mask = mask;
    }

    /// Convenience toggle setting `shadow_nonzero_mask` to `1` (`true`) or `0` (`false`).
    #[inline]
    pub fn set_shadow_active(&mut self, active: bool) {
        self.shadow_nonzero_mask = u64::from(active);
    }

    /// Returns the inline [`crate::FastSysregState`] snapshot when fast sysreg mirroring is enabled.
    #[inline]
    #[must_use]
    pub const fn fast_sysregs(&self) -> Option<&crate::FastSysregState> {
        if self.fast_sysregs_enabled {
            Some(&self.fast_sysregs)
        } else {
            None
        }
    }

    /// Returns a mutable reference to the inline [`crate::FastSysregState`] mirror and enables it.
    #[inline]
    pub fn fast_sysregs_mut(&mut self) -> &mut crate::FastSysregState {
        self.fast_sysregs_enabled = true;
        self.intercept_mask |= crate::abi::ENABLE_FAST_SYSREGS;
        &mut self.fast_sysregs
    }

    /// Enables (with `Some(state)`) or disables (`None`) inline [`crate::FastSysregState`]
    /// mirroring for subsequent JIT invocations.
    #[inline]
    pub fn set_fast_sysregs(&mut self, state: Option<crate::FastSysregState>) {
        match state {
            Some(s) => {
                self.fast_sysregs = s;
                self.fast_sysregs_enabled = true;
                self.intercept_mask |= crate::abi::ENABLE_FAST_SYSREGS;
            }
            None => {
                self.fast_sysregs.enable_mask = 0;
                self.fast_sysregs_enabled = false;
                self.intercept_mask &= !crate::abi::ENABLE_FAST_SYSREGS;
            }
        }
    }

    /// Invalidates inline data-TLB entries (both 4 KiB and hugepage banks) overlapping
    /// `[start, start + len)` without discarding compiled code blocks.
    ///
    /// Callers must only use this for pure data-page shootdowns (or pair it with
    /// [`Self::invalidate_range`] / [`Self::flush_data_tlbs`] when executable mappings changed).
    #[inline]
    pub fn invalidate_data_tlb_range(&mut self, start: u64, len: u64) {
        #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
        {
            self.tlb.invalidate_range(start, len);
        }
        #[cfg(all(feature = "cit-runtime", target_family = "wasm"))]
        {
            let _ignored = (start, len);
            self.wasm_exec.invalidate_all_tlb();
        }
        #[cfg(not(feature = "cit-runtime"))]
        {
            let _ignored = (start, len);
        }
    }

    /// Returns a shared reference to the native [`JitCodeCache`] when initialized.
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    #[inline]
    #[must_use]
    pub const fn code_cache(&self) -> Option<&JitCodeCache> {
        self.cache.as_ref()
    }

    /// Returns a mutable reference to the native [`JitCodeCache`] when initialized.
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    #[inline]
    pub fn code_cache_mut(&mut self) -> Option<&mut JitCodeCache> {
        self.cache.as_mut()
    }

    /// Audits `/proc/self/maps` via `cit::find_rwx_mappings()` and returns any `W`+`X` entries.
    ///
    /// Fails closed if the memory map cannot be read.
    #[inline]
    #[must_use]
    pub fn check_no_rwx(&self) -> Vec<String> {
        crate::check_no_rwx()
    }

    /// Enables persistent cross-run [`crate::OptBlock`] caching under `dir` with default bounds.
    ///
    /// On `wasm32`, this is a clean no-op.
    ///
    /// # Errors
    /// Returns [`JitError::Config`] if `dir` is a symlink or cannot be created.
    pub fn set_block_cache_dir(&mut self, dir: impl AsRef<Path>) -> Result<(), JitError> {
        self.set_block_cache_config(dir, PersistentBlockCacheConfig::default())
    }

    /// Enables persistent cross-run [`crate::OptBlock`] caching under `dir` with explicit bounds.
    ///
    /// # Errors
    /// Returns [`JitError::Config`] if `dir` is a symlink or cannot be created.
    pub fn set_block_cache_config(
        &mut self,
        dir: impl AsRef<Path>,
        config: PersistentBlockCacheConfig,
    ) -> Result<(), JitError> {
        self.block_cache = PersistentBlockCache::open(dir.as_ref(), config)?;
        Ok(())
    }

    /// Disables persistent block IR caching (flushing any dirty shards before dropping).
    pub fn disable_block_cache(&mut self) {
        self.block_cache = PersistentBlockCache::disabled();
        self.shared_block_cache = None;
    }

    /// Attach or detach a shared [`SharedBlockCache`] so homogeneous SMP [`JitEngine`] instances
    /// share lifted [`crate::OptBlock`] IR without duplicating SLEIGH decoding or P-Code lowering.
    pub fn set_shared_block_cache(&mut self, cache: Option<SharedBlockCache>) {
        self.shared_block_cache = cache;
    }

    /// Atomically flushes any newly cached [`crate::OptBlock`] shards to disk.
    ///
    /// # Errors
    /// Returns [`JitError::Config`] if writing or renaming a shard file fails.
    pub fn flush_block_cache(&mut self) -> Result<usize, JitError> {
        self.block_cache.flush()
    }

    /// Returns persistent block IR cache hit/miss/eviction/recovery statistics.
    #[inline]
    #[must_use]
    pub const fn block_cache_stats(&self) -> BlockCacheStats {
        self.block_cache.stats()
    }

    /// Enable or disable per-PC Tier-0 fallback profiling (`0` overhead on compiled hot paths).
    pub fn set_tier0_profile(&mut self, enable: bool) {
        #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
        {
            self.tier0_profile = enable.then(new_fast_map);
        }
        #[cfg(not(all(feature = "cit-runtime", not(target_family = "wasm"))))]
        {
            let _ignored = enable;
        }
    }

    /// Return the top `limit` `(pc, ctx_w0, count)` entries executed in Tier-0 while profiling.
    #[must_use]
    pub fn tier0_profile_top(&self, limit: usize) -> Vec<(u64, u32, u64)> {
        #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
        {
            let Some(ref map) = self.tier0_profile else {
                return Vec::new();
            };
            let mut entries: Vec<(u64, u32, u64)> =
                map.iter().map(|(&(pc, cw), &cnt)| (pc, cw, cnt)).collect();
            entries.sort_unstable_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
            entries.truncate(limit);
            entries
        }
        #[cfg(not(all(feature = "cit-runtime", not(target_family = "wasm"))))]
        {
            let _ignored = limit;
            Vec::new()
        }
    }

    /// Explain how Tier-2 lowering classifies the single instruction at `(addr, ctx_w0)`.
    #[must_use]
    pub fn diagnose_inst_lowering(&self, emu: &mut Emulator, addr: Address, ctx_w0: u32) -> String {
        #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
        {
            let mut ctx = emu.context();
            ctx.words[0] = ctx_w0;
            let Ok(dec) = emu.decode_at_shared(addr, ctx) else {
                return String::from("decode_failed");
            };
            let isa = emu.isa_info().clone();
            let inline_co = (self.intercept_mask() & crate::abi::INTERCEPT_CALLOTHER) == 0;
            let policy = crate::pcode_opt::LowerPolicy {
                inline_safe_callothers: inline_co,
                single_vcpu: self.config().single_vcpu,
                allow_wide_store: true,
                allow_tier2_ext: true,
                allow_float: self.last_fp_fast,
                allow_fp_ext: self.last_fp_fast,
                allow_fma: self.last_fp_fast,
                strict_fp: self.last_fp_strict,
                allow_callother_inline: inline_co,
                allow_csr_inline: true,
                allow_rvv_inline: inline_co,
                allow_avx_gather: true,
                elide_a64_fp_check: (self.intercept_mask() & crate::abi::INTERCEPT_A64_FP_CHECK)
                    == 0,
                allow_fast_sysregs: inline_co && self.fast_sysregs_enabled,
            };
            let span = u64::from(dec.len);
            let opt = crate::pcode_opt::optimize_decoded_with_policy(
                core::slice::from_ref(&dec),
                ctx,
                span,
                &isa,
                crate::pcode_opt::OptOptions::default(),
                policy,
            );
            let status =
                match opt {
                    None => String::from("opt=None"),
                    Some(ref blk) => match blk.insts.first() {
                        Some(i) => match &i.kind {
                            crate::pcode_opt::OptInstKind::Bailout { reason } => {
                                let ops_desc: Vec<String> = dec
                                    .ops
                                    .iter()
                                    .filter(|o| {
                                        matches!(
                                            o.op,
                                            gndli_sleigh::PcodeOp::CallOther
                                                | gndli_sleigh::PcodeOp::BranchInd
                                                | gndli_sleigh::PcodeOp::CallInd
                                                | gndli_sleigh::PcodeOp::Return
                                                | gndli_sleigh::PcodeOp::CBranch
                                        )
                                    })
                                    .map(|o| {
                                        if o.op == gndli_sleigh::PcodeOp::CallOther {
                                            let name = o
                                                .user_op
                                                .or_else(|| {
                                                    o.inputs.first().map(|v| {
                                                        gndli_sleigh::UserOpId(v.offset as u32)
                                                    })
                                                })
                                                .and_then(|u| isa.user_op_name(u))
                                                .unwrap_or("?");
                                            let arg1 = o
                                                .inputs
                                                .get(1)
                                                .map(|v| format!("{:#x}", v.offset))
                                                .unwrap_or_default();
                                            format!("CallOther({name},{arg1})")
                                        } else {
                                            format!("{:?}", o.op)
                                        }
                                    })
                                    .collect();
                                format!("BAIL({reason}) ops=[{}]", ops_desc.join(","))
                            }
                            crate::pcode_opt::OptInstKind::Ops { ops, .. } => {
                                let tag =
                                    if ops.iter().any(|o| {
                                        matches!(o, crate::pcode_opt::OptOp::AvxGather { .. })
                                    }) {
                                        ", avx_gather"
                                    } else if ops
                                        .iter()
                                        .any(|o| matches!(o, crate::pcode_opt::OptOp::RvvOp { .. }))
                                    {
                                        ", rvv_op"
                                    } else if ops.iter().any(|o| {
                                        matches!(o, crate::pcode_opt::OptOp::CsrAccess { .. })
                                    }) {
                                        ", csr"
                                    } else if ops.iter().any(|o| {
                                        matches!(o, crate::pcode_opt::OptOp::FastSysreg { .. })
                                    }) {
                                        ", fast_sysreg"
                                    } else if ops.iter().any(|o| {
                                        matches!(o, crate::pcode_opt::OptOp::CallOtherInline { .. })
                                    }) {
                                        ", callother_inline"
                                    } else {
                                        ""
                                    };
                                format!(
                                    "OK({} ops{tag}, next_ctx={:#x})",
                                    ops.len(),
                                    dec.next_context.words[0]
                                )
                            }
                        },
                        None => String::from("empty"),
                    },
                };
            format!("{} len={} -> {status}", dec.mnemonic, dec.len)
        }
        #[cfg(not(all(feature = "cit-runtime", not(target_family = "wasm"))))]
        {
            let _ignored = (emu, addr, ctx_w0);
            String::from("unavailable")
        }
    }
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
                    self.ras.clear_all();
                    self.any_float_compiled = false;
                    self.any_rvv_compiled = false;
                } else {
                    self.code_pages.prune_range(start, len, cache);
                    if removed > 0 {
                        self.ras.clear_ring();
                    }
                }
                Ok(removed)
            } else {
                Ok(0)
            }
        }
        #[cfg(all(feature = "cit-runtime", target_family = "wasm"))]
        {
            Ok(self.wasm_exec.invalidate_range(start, len, &mut self.stats))
        }
        #[cfg(not(feature = "cit-runtime"))]
        {
            let _ignored = (start, len);
            Ok(0)
        }
    }

    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    #[inline]
    pub(crate) fn invalidate_all_tlb(&mut self) {
        self.tlb.invalidate_all();
        self.shared_tlb_token = None;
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
            self.invalidate_all_tlb();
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
                ras: &mut self.ras,
                stats: &mut self.stats,
            };
            self.code_pages.revalidate_after_tlb_flush(emu, &mut vctx)
        }
        #[cfg(all(feature = "cit-runtime", target_family = "wasm"))]
        {
            self.wasm_exec.invalidate_all_tlb();
            let _ignored = emu;
            Ok(0)
        }
        #[cfg(not(feature = "cit-runtime"))]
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
            self.ras.clear_all();
            self.any_float_compiled = false;
            self.any_rvv_compiled = false;
            self.invalidate_all_tlb();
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
        #[cfg(all(feature = "cit-runtime", target_family = "wasm"))]
        {
            Ok(self.wasm_exec.flush_all(&mut self.stats))
        }
        #[cfg(not(feature = "cit-runtime"))]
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
            // Interior-PC breakpoints retire every covering block (not just `addr`), so let the
            // next `sync_domain` run a full `sites` refresh against the cache.
            self.ras.on_breakpoint_change(addr.offset);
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
        if let Some(ref mut prof) = self.tier0_profile {
            let key = (emu.pc().offset, emu.context().words[0]);
            *prof.entry(key).or_insert(0) += 1;
        }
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
        self.ras.clear_all();
        self.any_float_compiled = false;
        self.any_rvv_compiled = false;
        self.invalidate_all_tlb();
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
    pub(crate) fn sync_fp_fast(&mut self, fp_fast: bool, fp_strict: bool) -> Result<(), JitError> {
        let flush_float =
            (!fp_fast || (fp_strict && !self.last_fp_strict)) && self.any_float_compiled;
        if fp_fast != self.last_fp_fast || fp_strict != self.last_fp_strict {
            self.last_fp_fast = fp_fast;
            self.last_fp_strict = fp_strict;
            self.unsupported_keys.clear();
            if flush_float {
                self.l1.clear();
                self.ibtc.clear();
                self.t1_ibtc.clear();
                self.ras.clear_all();
                self.code_pages.clear_after_cache_flush();
                self.any_float_compiled = false;
                self.any_rvv_compiled = false;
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
                self.invalidate_all_tlb();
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
                self.invalidate_all_tlb();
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
                            self.ras.clear_all();
                            self.any_float_compiled = false;
                            self.any_rvv_compiled = false;
                            break;
                        }
                        self.ras.on_pages_invalidated();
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
            let before_epoch = cache.inv_epoch();
            let (removed_pcs, uncovered) =
                cache.invalidate_range_collecting(start, len, &mut self.stats)?;
            if self.stats.flushes != flushes_before {
                self.code_pages.clear_after_cache_flush();
                self.unsupported_keys.clear();
                self.l1.clear();
                self.ibtc.clear();
                self.t1_ibtc.clear();
                self.ras.clear_all();
                self.any_float_compiled = false;
                self.any_rvv_compiled = false;
            } else {
                self.code_pages.prune_range(start, len, cache);
                if !removed_pcs.is_empty() {
                    self.ras.on_pcs_invalidated(&removed_pcs);
                }
                self.ras
                    .advance_sites_epoch(before_epoch, cache.inv_epoch());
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

    /// Enables or disables the cross-block pinned-GPR `CallConv::Tail` ABI (5 hot guest GPRs
    /// carried in host argument registers across chained Tier-1/Tier-2 blocks).
    ///
    /// Off by default: interleaved same-load A/B runs of `eval/bench_realistic.py` measured a net
    /// ~2.6% total-time cost (compile overhead and live ranges outweigh the saved loads, except
    /// on a few register-bound loops such as `lz_codec`). Flushes the code cache when changed so
    /// no block compiled under the other ABI stays reachable.
    ///
    /// # Errors
    /// Propagates [`JitError::Chain`] if the code-cache flush fails.
    // PUBLIC-SDK: Embedders and tests opt into the pinned-GPR ABI per engine.
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub fn set_pinned_gpr_abi(&mut self, enabled: bool) -> Result<(), JitError> {
        if self.pinned_gpr_abi_enabled == enabled {
            return Ok(());
        }
        self.pinned_gpr_abi_enabled = enabled;
        self.cached_pinned_abi = None;
        self.flush().map(|_removed| ())
    }

    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) fn current_pinned_abi(&mut self, emu: &Emulator) -> crate::pinned_abi::PinnedGprAbi {
        if !self.pinned_gpr_abi_enabled {
            return crate::pinned_abi::PinnedGprAbi::NONE;
        }
        let digest = emu.spec_digest();
        if let Some((cached_digest, abi)) = self.cached_pinned_abi
            && cached_digest == digest
        {
            return abi;
        }
        let abi = crate::pinned_abi::PinnedGprAbi::for_isa(emu.isa_info());
        self.cached_pinned_abi = Some((digest, abi));
        abi
    }
}
