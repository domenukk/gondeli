//! Top-level [`JitEngine`] orchestrating `gndli_emu::Emulator` (Tier-0), Tier-1 `x86_64`
//! baseline, Tier-2 Cranelift `0.138`, `cit` code cache, direct chaining, promotion, SMC
//! invalidation, and the dynamic WebAssembly 2.0 JIT backend.

#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use core::ffi::c_void;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use std::time::Instant;

#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use gndli_core::{AddrRange, Address, FastMap, FastSet, new_fast_map, new_fast_set};
use gndli_core::{MmuMode, ShadowTagMode};
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use gndli_emu::SharedRamEpochs;
use gndli_emu::{EmuExit, Emulator};
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use gndli_sleigh::{ContextState, IsaInfo};

#[cfg(feature = "cit-runtime")]
use crate::abi::JitMmioHook;
use crate::abi::JitStats;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use crate::abi::{
    CompactBlockKey, JitContext, JitExitReason, SHADOW_MODE_BITEXACT_SPECIALIZED, ShadowJitFrame,
};
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use crate::code_paging::{CodePageTracker, VerifyCtx};
use crate::error::JitError;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use crate::helpers::{
    JIT_HELPERS, JitHostState, NativeShadowTlb, NativeTlb, SharedDirectState, SharedTlbToken,
    collect_shared_slots, helper_breakpoint_hook, helper_mem_load_pair, helper_mem_store_pair,
    helper_mem_store_quad, helper_mem_store_span, helper_sdiv128, helper_shadow_load,
    helper_shadow_store, helper_udiv128, helper_zero_cache_line, pa_helpers_ptr,
};
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use crate::l1::{
    BlockL1Cache, DEFAULT_L1_CACHE_SLOTS, L1Entry, ShadowSpecState, SpaceWordsizes,
    apply_smc_cooldown, compute_tier_slice_budget, invoke_jit_entry, pack_reg_shadow,
    sync_emu_breakpoints, sync_emu_mode, unpack_reg_shadow,
};
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use crate::runtime::JitCodeCache;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use crate::tier1_cache::Tier1Scratch;
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
use crate::tier2_cranelift::CraneliftCompiler;
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use crate::tier2_float::{MxcsrGuard, fp_config_allows_jit};
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use crate::tier2_ibtc::{IbtcDomain, IndirectBranchCache};
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
use crate::tiering::ExecTier;
use crate::tiering::{JitConfig, TierController};
#[cfg(feature = "cit-runtime")]
use crate::wasm_jit::WasmJitBackend;
#[cfg(all(feature = "cit-runtime", target_family = "wasm"))]
use crate::wasm_jit::exec::WasmJitExec;

/// Multi-tier JIT execution engine paired with a [`gndli_emu::Emulator`].
///
/// When both Tier-1 and Tier-2 are disabled (or on `wasm32` / `--no-default-features`),
/// [`JitEngine::run`] executes cleanly on the Tier-0 oracle interpreter.
pub struct JitEngine {
    config: JitConfig,
    pub(crate) stats: JitStats,
    pub(crate) controller: TierController,
    pub(crate) mmu_mode: MmuMode,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) mmu_mode_explicit: bool,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) last_emu_mmu_mode: Option<MmuMode>,
    pub(crate) intercept_mask: u16,
    pub(crate) callother_epoch: u32,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) pending_epoch_wrap_flush: bool,
    pub(crate) shadow_mode: ShadowTagMode,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) shadow_mode_explicit: bool,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) last_emu_shadow_mode: Option<ShadowTagMode>,
    pub(crate) shadow_nonzero_mask: u64,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) cache: Option<JitCodeCache>,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) l1: BlockL1Cache,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) ibtc: IndirectBranchCache,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) t1_ibtc: IndirectBranchCache,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) any_float_compiled: bool,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) last_fp_fast: bool,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) last_fp_strict: bool,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) tlb: NativeTlb,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) code_pages: CodePageTracker,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) shadow_tlb: NativeShadowTlb,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    reg_shadow_bits: Vec<u8>,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) last_mmu_id: Option<u64>,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) last_shared_epochs: Option<SharedRamEpochs>,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) shared_tlb_token: Option<SharedTlbToken>,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) synced_emu_bps: FastSet<u64>,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) last_bp_epoch: Option<u64>,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) unsupported_keys: FastSet<(CompactBlockKey, ExecTier)>,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) tier0_profile: Option<FastMap<(u64, u32), u64>>,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) smc_pc_churn: FastMap<u64, u32>,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    pub(crate) shadow_spec: ShadowSpecState,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    cached_space_wordsizes: SpaceWordsizes,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    cached_isa: Option<([u8; 32], IsaInfo)>,
    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    t1_scratch: Tier1Scratch,
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    cranelift: Option<CraneliftCompiler>,
    #[cfg(feature = "cit-runtime")]
    pub(crate) wasm: WasmJitBackend,
    #[cfg(all(feature = "cit-runtime", target_family = "wasm"))]
    pub(crate) wasm_exec: WasmJitExec,
}

impl JitEngine {
    /// Creates a new [`JitEngine`] from `config`.
    ///
    /// # Errors
    /// Returns [`JitError::Config`], [`JitError::Arena`], [`JitError::PcMap`], or
    /// [`JitError::CompileFailed`] if the native runtime or Cranelift ISA cannot be initialized.
    pub fn new(config: JitConfig) -> Result<Self, JitError> {
        config.validate()?;
        #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
        let cache = if config.enable_t1 || config.enable_t2 {
            let bp_fn = (helper_breakpoint_hook as *const ()).addr();
            Some(JitCodeCache::new(&config, Some(bp_fn))?)
        } else {
            None
        };
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        let cranelift = if config.enable_t2 {
            Some(CraneliftCompiler::new()?)
        } else {
            None
        };
        Ok(Self {
            config,
            stats: JitStats {
                host_simd_tier: crate::host_simd_tier_name(),
                ..JitStats::default()
            },
            controller: TierController::new(),
            mmu_mode: MmuMode::USER,
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            mmu_mode_explicit: false,
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            last_emu_mmu_mode: None,
            intercept_mask: 0,
            callother_epoch: 0,
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            pending_epoch_wrap_flush: false,
            shadow_mode: ShadowTagMode::Off,
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            shadow_mode_explicit: false,
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            last_emu_shadow_mode: None,
            shadow_nonzero_mask: 0,
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            cache,
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            l1: BlockL1Cache::new(DEFAULT_L1_CACHE_SLOTS),
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            ibtc: IndirectBranchCache::new(),
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            t1_ibtc: IndirectBranchCache::new(),
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            any_float_compiled: false,
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            last_fp_fast: false,
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            last_fp_strict: false,
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            tlb: NativeTlb::default(),
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            code_pages: CodePageTracker::new(),
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            shadow_tlb: NativeShadowTlb::default(),
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            reg_shadow_bits: Vec::new(),
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            last_mmu_id: None,
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            last_shared_epochs: None,
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            shared_tlb_token: None,
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            synced_emu_bps: new_fast_set(),
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            last_bp_epoch: None,
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            unsupported_keys: new_fast_set(),
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            tier0_profile: None,
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            smc_pc_churn: new_fast_map(),
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            shadow_spec: ShadowSpecState::default(),
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            cached_space_wordsizes: SpaceWordsizes::default(),
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            cached_isa: None,
            #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
            t1_scratch: Tier1Scratch::default(),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            cranelift,
            #[cfg(feature = "cit-runtime")]
            wasm: WasmJitBackend::new(),
            #[cfg(all(feature = "cit-runtime", target_family = "wasm"))]
            wasm_exec: WasmJitExec::new(),
        })
    }

    /// Creates a [`JitEngine`] with [`JitConfig::default()`].
    ///
    /// # Errors
    /// Same errors as [`Self::new`].
    pub fn with_defaults() -> Result<Self, JitError> {
        Self::new(JitConfig::default())
    }

    /// Returns the active [`JitConfig`].
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &JitConfig {
        &self.config
    }

    /// Returns a snapshot of cumulative execution and cache statistics.
    #[inline]
    #[must_use]
    pub const fn stats(&self) -> &JitStats {
        &self.stats
    }

    /// Executes up to `max_insns` guest instructions on `emu`, transparently tiering between
    /// Tier-0, Tier-1, and Tier-2 while preserving exact bit-for-bit architectural semantics.
    ///
    /// Note: callers that install a custom `UserOpHandler` directly via
    /// `Emulator::set_user_op_handler` (beyond `DefaultUserOpHandler` and `gndli_system`'s
    /// `SysUserOpHandler`) must set [`crate::INTERCEPT_CALLOTHER`] via [`Self::set_intercept_mask`]
    /// or call [`Self::bump_callother_epoch`] so custom userop callbacks are never bypassed by
    /// inline barrier/hint/`DC_ZVA` lowering.
    ///
    /// # Errors
    /// Returns [`JitError`] on unrecoverable JIT runtime/chaining/panic failures.
    pub fn run(&mut self, emu: &mut Emulator, max_insns: u64) -> Result<EmuExit, JitError> {
        #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
        {
            self.run_inner(emu, max_insns, None)
        }
        #[cfg(all(feature = "cit-runtime", target_family = "wasm"))]
        {
            self.run_wasm_inner(emu, max_insns, None)
        }
        #[cfg(not(feature = "cit-runtime"))]
        {
            if max_insns == 0 {
                return Ok(EmuExit::StepLimit);
            }
            if emu.cpu().halted {
                return Ok(EmuExit::Halted);
            }
            self.run_tier0_only(emu, max_insns)
        }
    }

    /// Variant of [`Self::run`] supplying an optional [`JitMmioHook`] for direct single-scalar
    /// MMIO servicing from inside JIT memory helpers.
    #[cfg(feature = "cit-runtime")]
    pub fn run_with_mmio<'m>(
        &mut self,
        emu: &mut Emulator,
        max_insns: u64,
        mmio: &mut (dyn JitMmioHook + 'm),
    ) -> Result<EmuExit, JitError> {
        #[cfg(not(target_family = "wasm"))]
        {
            self.run_inner(emu, max_insns, Some(mmio))
        }
        #[cfg(target_family = "wasm")]
        {
            self.run_wasm_inner(emu, max_insns, Some(mmio))
        }
    }

    #[cfg(all(feature = "cit-runtime", target_family = "wasm"))]
    fn run_wasm_inner<'m>(
        &mut self,
        emu: &mut Emulator,
        max_insns: u64,
        mmio: Option<&mut (dyn JitMmioHook + 'm)>,
    ) -> Result<EmuExit, JitError> {
        if max_insns == 0 {
            return Ok(EmuExit::StepLimit);
        }
        if emu.cpu().halted {
            return Ok(EmuExit::Halted);
        }
        if emu.config().sanitizers.shadow_call_stack {
            return self.run_tier0_only(emu, max_insns);
        }
        if let Some(exit) =
            self.wasm_exec
                .run(emu, max_insns, &self.config, mmio, &mut self.stats)?
        {
            return Ok(exit);
        }
        self.run_tier0_only(emu, max_insns)
    }

    #[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
    fn run_inner<'m>(
        &mut self,
        emu: &mut Emulator,
        max_insns: u64,
        mmio: Option<&mut (dyn JitMmioHook + 'm)>,
    ) -> Result<EmuExit, JitError> {
        if max_insns == 0 {
            return Ok(EmuExit::StepLimit);
        }
        if emu.cpu().halted {
            return Ok(EmuExit::Halted);
        }
        if emu.config().sanitizers.shadow_call_stack {
            return self.run_tier0_only(emu, max_insns);
        }
        if self.cache.is_some() {
            return self.run_native(emu, max_insns, mmio);
        }
        self.run_tier0_only(emu, max_insns)
    }
}

#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
impl JitEngine {
    fn run_native<'m>(
        &mut self,
        emu: &mut Emulator,
        max_insns: u64,
        mmio: Option<&mut (dyn JitMmioHook + 'm)>,
    ) -> Result<EmuExit, JitError> {
        let shared_slots = collect_shared_slots(emu.mmu(), self.config.single_vcpu);
        let mut shared_direct = SharedDirectState::new_lazy(shared_slots.as_slice());
        self.run_native_loop(emu, max_insns, mmio, &mut shared_direct)
    }

    fn run_native_loop<'m>(
        &mut self,
        emu: &mut Emulator,
        max_insns: u64,
        mut mmio: Option<&mut (dyn JitMmioHook + 'm)>,
        shared_direct: &mut SharedDirectState<'_>,
    ) -> Result<EmuExit, JitError> {
        let default_space = emu.isa_info().default_space;
        let spec_digest = emu.spec_digest();
        self.cached_space_wordsizes
            .refresh(spec_digest, emu.isa_info());

        // Scope cached native TLB and compiled blocks to the current `SoftMmu` instance ID so
        // reusing one `JitEngine` across distinct `Emulator`s (even with matching `tlb_epoch`)
        // never leaks stale host pointers or compiled code bytes.
        let mmu_id = emu.mmu().instance_id();
        if self.last_mmu_id != Some(mmu_id) || self.pending_epoch_wrap_flush {
            self.reset_for_new_mmu(emu, mmu_id)?;
            self.t1_scratch.a64_excl_exits.clear();
        } else if emu.mmu().has_shared_ram() || self.last_shared_epochs.is_some() {
            self.sync_shared_ram_epochs(emu)?;
        }

        // Drain any SMC events already recorded before entering the JIT loop.
        self.drain_emu_smc(emu)?;
        if let Some(cache) = &mut self.cache {
            cache.bind_current_thread();
        }

        let mut remaining = max_insns;

        while remaining > 0 {
            if !shared_direct.is_active()
                && (emu.mmu().has_shared_ram() || self.last_shared_epochs.is_some())
            {
                self.sync_shared_ram_epochs(emu)?;
            }
            let pc_addr = emu.pc();
            let cur_emu_mmu = emu.mmu_mode();
            sync_emu_mode(
                cur_emu_mmu,
                &mut self.last_emu_mmu_mode,
                &mut self.mmu_mode,
                &mut self.mmu_mode_explicit,
            );
            if let Some(cache) = &mut self.cache {
                if emu.mmu().paging_enabled() {
                    shared_direct.release();
                }
                let mut vctx = VerifyCtx {
                    cache,
                    unsupported: &mut self.unsupported_keys,
                    stats: &mut self.stats,
                };
                let _evicted = self.code_pages.ensure_mode_verified(
                    emu,
                    self.mmu_mode,
                    &mut self.tlb,
                    &mut vctx,
                )?;
            }
            let fp_cfg = emu.cpu().fp;
            self.sync_fp_fast(fp_config_allows_jit(fp_cfg), fp_cfg.strict_softfloat)?;

            let cur_emu_shadow = emu.shadow_mode();
            sync_emu_mode(
                cur_emu_shadow,
                &mut self.last_emu_shadow_mode,
                &mut self.shadow_mode,
                &mut self.shadow_mode_explicit,
            );

            let emu_shadow_mask = emu.reg_shadow_nonzero_mask();
            let emu_shadow_mem = emu.shadow().plane.allocated_pages() != 0;
            let eff_shadow_mask = self.shadow_nonzero_mask | emu_shadow_mask;
            let bitexact_tainted = self.shadow_mode == ShadowTagMode::BitExact
                && self.shadow_nonzero_mask == 0
                && (emu_shadow_mask != 0 || emu_shadow_mem);
            let shadow_inline =
                bitexact_tainted && cfg!(feature = "cranelift") && self.config.enable_t2;
            let shadow_tainted = self.shadow_mode.is_enabled()
                && !shadow_inline
                && (eff_shadow_mask != 0 || emu_shadow_mem);
            if shadow_tainted
                || emu.has_breakpoint(pc_addr)
                || emu.cpu().exclusive.valid
                || pc_addr.space != default_space
            {
                if shadow_tainted {
                    self.stats.bailouts = self.stats.bailouts.saturating_add(1);
                }
                // Delegate to Tier-0 so shadow propagation, `Emulator`'s `ignore_bp_once`,
                // exclusive monitor invalidation on overlapping stores, and non-default code
                // spaces stay exact.
                shared_direct.release();
                if let Some(exit) = self.step_tier0_bounded(emu, &mut remaining, false)? {
                    return Ok(exit);
                }
                continue;
            }

            let ctx_state = emu.context();
            let (key_shadow_mode, cap_shadow_warmup) = if shadow_inline {
                self.shadow_spec
                    .select(emu.shadow(), pc_addr.offset, emu_shadow_mask != 0)
            } else {
                (self.shadow_mode.as_u8(), false)
            };
            let key = CompactBlockKey::with_mode(
                pc_addr.offset,
                ctx_state,
                &spec_digest,
                self.callother_epoch,
                self.intercept_mask,
                self.mmu_mode.raw(),
                key_shadow_mode,
            );

            // Sync breakpoints added/removed on `emu` into the cache hook sites only when changed.
            let bp_epoch = emu.breakpoints_epoch();
            if self.last_bp_epoch != Some(bp_epoch) {
                if (!emu.breakpoints().is_empty() || !self.synced_emu_bps.is_empty())
                    && let Some(cache) = &mut self.cache
                    && sync_emu_breakpoints(
                        emu,
                        default_space,
                        cache,
                        &mut self.synced_emu_bps,
                        &mut self.stats,
                    )?
                {
                    self.ibtc.clear();
                    self.t1_ibtc.clear();
                }
                self.last_bp_epoch = Some(bp_epoch);
            }

            let (current_tier, pcode_ops, hits, mut cached_l1) = {
                let Some(cache) = &mut self.cache else {
                    shared_direct.release();
                    return self.run_tier0_only(emu, remaining);
                };
                let epoch = cache.inv_epoch();
                if let Some(entry) = self.l1.get_and_bump(epoch, &key) {
                    self.stats.l1_hits = self.stats.l1_hits.saturating_add(1);
                    self.stats.cache_hits = self.stats.cache_hits.saturating_add(1);
                    (entry.tier, entry.pcode_ops, entry.hits, Some(entry))
                } else {
                    self.stats.l1_misses = self.stats.l1_misses.saturating_add(1);
                    if let Some(blk) = cache.get(&key) {
                        self.stats.cache_hits = self.stats.cache_hits.saturating_add(1);
                        let (
                            tier,
                            cpt_handle,
                            insn_count,
                            pcode_ops,
                            min_regs_bytes,
                            min_unique_bytes,
                        ) = (
                            blk.tier,
                            blk.cpt_handle,
                            blk.insn_count,
                            blk.pcode_ops,
                            blk.min_regs_bytes,
                            blk.min_unique_bytes,
                        );
                        let hits = if tier == ExecTier::Tier2 {
                            u64::MAX
                        } else {
                            cache.record_hit(key, 1)
                        };
                        let entry = L1Entry {
                            cpt_handle,
                            tier,
                            insn_count,
                            pcode_ops,
                            min_regs_bytes,
                            min_unique_bytes,
                            hits,
                        };
                        self.l1.insert(epoch, key, entry);
                        (tier, pcode_ops, hits, Some(entry))
                    } else {
                        self.stats.cache_misses = self.stats.cache_misses.saturating_add(1);
                        let hits = cache.record_hit(key, 1);
                        (ExecTier::Tier0, 1, hits, None)
                    }
                }
            };

            let t1_avail = cfg!(any(target_arch = "x86_64", target_arch = "aarch64"));
            let t2_avail = {
                #[cfg(feature = "cranelift")]
                {
                    self.cranelift.is_some()
                }
                #[cfg(not(feature = "cranelift"))]
                {
                    false
                }
            };
            let (mut desired_tier, sample) = self.controller.target_tier(
                &self.config,
                hits,
                current_tier,
                pcode_ops,
                t1_avail,
                t2_avail,
            );
            if !self.smc_pc_churn.is_empty()
                && let Some(&churn) = self.smc_pc_churn.get(&pc_addr.offset)
            {
                desired_tier = apply_smc_cooldown(
                    desired_tier,
                    current_tier,
                    hits,
                    churn,
                    self.config.enable_t1 && t1_avail && !shadow_inline,
                );
            }
            if shadow_inline && desired_tier == ExecTier::Tier1 {
                desired_tier = if t2_avail {
                    ExecTier::Tier2
                } else {
                    current_tier
                };
            }

            // Compile or promote if desired tier exceeds currently cached tier.
            // Direct chaining links outgoing/incoming edges on install and invalidation, so no
            // per-exit `link_outgoing` scan is needed here.
            let is_unsupported =
                desired_tier > current_tier && self.unsupported_keys.contains(&(key, desired_tier));
            let mut just_failed_unsupported = is_unsupported;
            if desired_tier > current_tier && !is_unsupported {
                shared_direct.release();
                let shared_smc_before = emu.mmu().has_shared_ram().then(|| {
                    self.last_shared_epochs
                        .map_or_else(|| emu.mmu().shared_ram_epochs().smc_epoch, |e| e.smc_epoch)
                });
                if shared_smc_before.is_some() {
                    emu.mmu_mut().set_mark_shared_code_on_fetch(true);
                }
                let compile_res =
                    self.try_compile_and_install(emu, key, pc_addr, ctx_state, desired_tier);
                if shared_smc_before.is_some() {
                    emu.mmu_mut().set_mark_shared_code_on_fetch(false);
                }
                match compile_res {
                    Ok(()) => {
                        cached_l1 = None;
                    }
                    Err(JitError::UnsupportedBlock { .. }) => {
                        // Ineligible block (e.g. leading CallOther/Float/SIMD): remember so we
                        // never re-lift or re-compile it until invalidation/flush.
                        self.unsupported_keys.insert((key, desired_tier));
                        just_failed_unsupported = true;
                    }
                    Err(_other) => {
                        cached_l1 = None;
                    }
                }
                if let Some(before) = shared_smc_before
                    && emu.mmu().shared_ram_epochs().smc_epoch != before
                {
                    self.sync_shared_ram_epochs(emu)?;
                    continue;
                }
            }

            // Fetch entry function pointer (if cached and enough budget for the block).
            let dispatch = {
                let Some(cache) = &self.cache else {
                    shared_direct.release();
                    return self.run_tier0_only(emu, remaining);
                };
                let inv_epoch = cache.inv_epoch();
                let resolved = cached_l1
                    .and_then(|e| {
                        cache
                            .resolve_handle(e.cpt_handle, e.tier)
                            .map(|entry| (e, entry))
                    })
                    .or_else(|| {
                        let blk = cache.get(&key)?;
                        let entry = cache.resolve_handle(blk.cpt_handle, blk.tier)?;
                        let meta = L1Entry {
                            cpt_handle: blk.cpt_handle,
                            tier: blk.tier,
                            insn_count: blk.insn_count,
                            pcode_ops: blk.pcode_ops,
                            min_regs_bytes: blk.min_regs_bytes,
                            min_unique_bytes: blk.min_unique_bytes,
                            hits,
                        };
                        self.l1.insert(inv_epoch, key, meta);
                        Some((meta, entry))
                    });
                resolved.and_then(|(entry_meta, entry)| {
                    let needed = u64::from(entry_meta.insn_count);
                    if needed == 0 || remaining < needed {
                        return None;
                    }
                    Some((
                        entry,
                        entry_meta.tier,
                        needed,
                        cache.max_regs_bytes().max(entry_meta.min_regs_bytes),
                        cache.max_unique_bytes().max(entry_meta.min_unique_bytes),
                    ))
                })
            };

            let Some((entry_fn, tier, block_insns, min_regs, min_unique)) = dispatch else {
                let cold_block = current_tier == ExecTier::Tier0
                    && desired_tier == ExecTier::Tier0
                    && !just_failed_unsupported
                    && !self.shadow_mode.is_enabled();
                shared_direct.release();
                if let Some(exit) = self.step_tier0_bounded(emu, &mut remaining, cold_block)? {
                    return Ok(exit);
                }
                continue;
            };

            // Cap per-call budget when a Tier-1 block is approaching deterministic Tier-2 promotion
            // so even a self-chained tight loop returns to promote promptly.
            let mut slice_budget = compute_tier_slice_budget(
                &self.config,
                tier,
                hits,
                block_insns,
                remaining,
                t2_avail,
            );
            if cap_shadow_warmup {
                slice_budget = slice_budget.min(block_insns).max(1);
            }

            // IBTC stays enabled even when software breakpoints exist: `enable_breakpoint` arms
            // inline Tier-1 hook sites, invalidates Tier-2 entry and all interior-overlapping
            // blocks (bumping `inv_epoch`), and breakpoint PCs are never inserted into IBTC.
            let ibtc_enabled = matches!(tier, ExecTier::Tier1 | ExecTier::Tier2)
                && self.config.enable_chaining
                && !shadow_inline
                && !cap_shadow_warmup
                && self.shadow_mode == ShadowTagMode::Off;
            let (ibtc_ptr, t1_ibtc_ptr, ibtc_ctx_w0) = if ibtc_enabled
                && let Some(cache) = &self.cache
            {
                let domain = IbtcDomain {
                    cache_epoch: cache.inv_epoch(),
                    ctx: ctx_state,
                    mmu_mode: self.mmu_mode.raw(),
                    intercept_mask: self.intercept_mask,
                    callother_epoch: self.callother_epoch,
                    spec_digest,
                };
                let use_t1_ibtc = t1_avail
                    && self.config.enable_t1
                    && cfg!(any(target_arch = "x86_64", target_arch = "aarch64"));
                let is_arm_it = matches!(
                    emu.isa_info().arch,
                    gndli_core::ArchId::Arm | gndli_core::ArchId::Thumb
                ) && (ctx_state.words[0] & !1) != 0
                    && ctx_state.words[1..] == [0; 3];
                if is_arm_it {
                    let t1_prev = use_t1_ibtc
                        .then(|| self.t1_ibtc.preserved_ctx0_if_compatible(&domain))
                        .flatten();
                    let t2_prev = self.ibtc.preserved_ctx0_if_compatible(&domain);
                    match (t2_prev, t1_prev) {
                        (Some(p2), Some(p1)) if p2.ctx_w0 == p1.ctx_w0 => {
                            (p2.ptr.cast::<c_void>(), p1.ptr.cast::<c_void>(), p2.ctx_w0)
                        }
                        (Some(p2), _) => (p2.ptr.cast::<c_void>(), core::ptr::null(), p2.ctx_w0),
                        (None, Some(p1)) => (core::ptr::null(), p1.ptr.cast::<c_void>(), p1.ctx_w0),
                        (None, None) => {
                            self.ibtc.clear();
                            self.t1_ibtc.clear();
                            (core::ptr::null(), core::ptr::null(), 0)
                        }
                    }
                } else {
                    let entry_addr = (entry_fn as *const ()).addr();
                    let can_cache_pc = !cache.has_breakpoint(pc_addr.offset);
                    let t1_ptr = if use_t1_ibtc {
                        self.t1_ibtc.sync_domain(domain);
                        if can_cache_pc
                            && (tier == ExecTier::Tier1
                                || crate::runtime_inv::ALLOW_MIXED_TIER_CHAIN)
                        {
                            self.t1_ibtc.insert(pc_addr.offset, entry_addr);
                        }
                        self.t1_ibtc.as_ptr().cast::<c_void>()
                    } else {
                        core::ptr::null()
                    };
                    if tier == ExecTier::Tier2 {
                        self.ibtc.sync_domain(domain);
                        if can_cache_pc {
                            self.ibtc.insert(pc_addr.offset, entry_addr);
                        }
                        (
                            self.ibtc.as_ptr().cast::<c_void>(),
                            t1_ptr,
                            ctx_state.words[0],
                        )
                    } else {
                        (
                            self.ibtc.ptr_for_domain(&domain).cast::<c_void>(),
                            t1_ptr,
                            ctx_state.words[0],
                        )
                    }
                }
            } else {
                (core::ptr::null(), core::ptr::null(), 0)
            };
            let track_fp = self.any_float_compiled;
            let strict_fp = fp_cfg.strict_softfloat;
            let slice_was_full = slice_budget == remaining;
            let mmu_epoch = emu.mmu().data_tlb_epoch();
            // Acquire and validate cooperative `SharedRamRegion` leases *before* `sync_mmu` so any
            // contention, detachment, `tlb_epoch` change, or `shadow_inline` transition clears all
            // banks immediately before `raw_parts_mut()` hands raw TLB pointers to native JIT code.
            if !shadow_inline {
                let ok = shared_direct.ensure_acquired();
                let cur_token = shared_direct.token();
                if !ok {
                    let _cleared = shared_direct.take_epoch_changed();
                    self.invalidate_all_tlb();
                } else if let Some(prev) = self.shared_tlb_token {
                    if cur_token == Some(prev) {
                        shared_direct.tlb_populated = true;
                    } else {
                        self.invalidate_all_tlb();
                    }
                }
            } else {
                shared_direct.release();
                if self.shared_tlb_token.is_some() || shared_direct.tlb_populated {
                    shared_direct.tlb_populated = false;
                    self.invalidate_all_tlb();
                }
            }
            // Key the data-TLB bank on `SoftMmu`'s actual active mode (`cur_emu_mmu`), not an
            // explicit `JitEngine::set_mmu_mode` override, because `fast_page_{read,write}_rw`
            // translates under `emu.mmu().current_mmu_mode()` while `data_tlb_epoch()` ignores
            // pure mode switches.
            self.tlb.sync_mmu(mmu_id, mmu_epoch, cur_emu_mmu.raw());
            let tlb_parts = self.tlb.raw_parts_mut();
            let (tlb_r, tlb_w, tlb_rw, tlb_len, tlb_mask) = (
                tlb_parts.read,
                tlb_parts.write,
                tlb_parts.rw,
                tlb_parts.len,
                tlb_parts.mask,
            );
            debug_assert_eq!(tlb_mask, (crate::abi::DEFAULT_TLB_ENTRIES - 1) as u64);
            let (
                raw_reason,
                retired,
                next_pc,
                next_ctx_w0,
                pending_exit,
                smc_events,
                fp_raised,
                t0,
            ) = {
                let (regs, unique, mmu, shadow) =
                    emu.split_for_jit_with_shadow_mut(min_regs, min_unique);
                let (shadow_opt, stlb_ptr, spins_opt, shadow_excl, reg_sh_ptr) = if shadow_inline {
                    pack_reg_shadow(shadow, min_regs, &mut self.reg_shadow_bits);
                    let excl = self.shadow_tlb.sync(shadow);
                    let (sp, pins) = self.shadow_tlb.raw_parts_mut();
                    (
                        Some(shadow),
                        sp,
                        Some(pins),
                        excl,
                        self.reg_shadow_bits.as_mut_ptr(),
                    )
                } else {
                    (
                        None,
                        core::ptr::null_mut(),
                        None,
                        false,
                        core::ptr::null_mut(),
                    )
                };
                let mut host_state = JitHostState {
                    mmu,
                    shadow: shadow_opt,
                    shadow_tlb: stlb_ptr,
                    shadow_pins: spins_opt,
                    shadow_exclusive: shadow_excl,
                    default_space,
                    space_wordsizes: self.cached_space_wordsizes.as_slice(),
                    tlb_read: tlb_r,
                    tlb_write: tlb_w,
                    tlb_rw,
                    tlb_occ: tlb_parts.occ,
                    tlb_len,
                    allow_tlb: true,
                    shared_direct: &mut *shared_direct,
                    mmio: mmio.as_deref_mut(),
                    pending_exit: None,
                };
                let mut frame = ShadowJitFrame {
                    ctx: JitContext {
                        regs_ptr: regs.as_mut_ptr(),
                        regs_len: regs.len(),
                        unique_ptr: unique.as_mut_ptr(),
                        unique_len: unique.len(),
                        emu_ptr: (&raw mut host_state).cast::<c_void>(),
                        next_pc: pc_addr.offset,
                        next_ctx_w0: ctx_state.words[0],
                        exit_reason: 0,
                        insns_executed: 0,
                        icount_budget: slice_budget,
                        helper_table: &raw const JIT_HELPERS,
                        tlb_read: tlb_r.cast_const(),
                        tlb_write: tlb_w.cast_const(),
                        tlb_mask,
                        shadow_nonzero_mask: eff_shadow_mask,
                        tlb_rw: tlb_rw.cast_const(),
                    },
                    reg_shadow_bits: reg_sh_ptr,
                    shadow_tlb: stlb_ptr.cast_const(),
                    shadow_load: helper_shadow_load,
                    shadow_store: helper_shadow_store,
                    store_pair: helper_mem_store_pair,
                    zero_cache_line: helper_zero_cache_line,
                    load_pair: helper_mem_load_pair,
                    store_quad: helper_mem_store_quad,
                    store_span: helper_mem_store_span,
                    udiv128: helper_udiv128,
                    sdiv128: helper_sdiv128,
                    pa_helpers: pa_helpers_ptr(),
                    helper_ret: 0,
                    pair_hi: 0,
                    ibtc_ptr,
                    t1_ibtc_ptr,
                    ibtc_ctx_w0,
                };
                match tier {
                    ExecTier::Tier1 => self.stats.tier1_entries += 1,
                    ExecTier::Tier2 => self.stats.tier2_entries += 1,
                    _ => {}
                }
                let t0 = (sample.is_some() && !self.config.deterministic).then(Instant::now);
                let mxcsr = MxcsrGuard::enter(track_fp, strict_fp);
                // SAFETY: `entry_fn` is a live `ExecutableSlabSlot` verified via `CPT64`; `frame`
                // is `#[repr(C)]` with `ctx` at offset 0 and we pass `(&raw mut frame).cast()` to
                // preserve provenance across trailing shadow/helper fields; `regs`, `unique`,
                // `mmu`, `shadow`, `ibtc`, and `tlb` borrows are strictly disjoint.
                let raw = unsafe { invoke_jit_entry(entry_fn, tier, (&raw mut frame).cast()) };
                let raised = mxcsr.finish();
                let ret = frame.ctx.insns_executed;
                let npc = frame.ctx.next_pc;
                let ncw = frame.ctx.next_ctx_w0;
                let pex = host_state.pending_exit.take();
                let smc = host_state.mmu.drain_smc_events();
                if let Some(sh) = host_state.shadow {
                    unpack_reg_shadow(sh, min_regs, &self.reg_shadow_bits);
                }
                (raw, ret, npc, ncw, pex, smc, raised, t0)
            };
            if shared_direct.take_epoch_changed() {
                shared_direct.tlb_populated = false;
                self.invalidate_all_tlb();
            } else if shared_direct.tlb_populated {
                if let Some(tok) = shared_direct.token() {
                    self.shared_tlb_token = Some(tok);
                } else {
                    shared_direct.tlb_populated = false;
                    self.invalidate_all_tlb();
                }
            }
            if track_fp && strict_fp && !fp_raised.is_empty() {
                emu.cpu_mut().fp.flags |= fp_raised;
            }
            if shadow_inline {
                self.shadow_tlb
                    .record_alloc_pages(emu.shadow().plane.allocated_pages());
            }

            if let (Some(samp), Some(start)) = (sample, t0) {
                let nanos = i64::try_from(start.elapsed().as_nanos()).unwrap_or(i64::MAX);
                self.controller.record_sample(samp, nanos);
            }

            if retired > 0 {
                emu.add_icount(retired);
                remaining = remaining.saturating_sub(retired);
                match tier {
                    ExecTier::Tier1 => self.stats.tier1_insns += retired,
                    ExecTier::Tier2 => self.stats.tier2_insns += retired,
                    _ => {}
                }
                // Credit extra chained iterations toward `key`'s hit count so promotion fires.
                if tier == ExecTier::Tier1 {
                    let extra_iters = (retired / block_insns.max(1)).saturating_sub(1);
                    if extra_iters > 0
                        && let Some(cache) = &mut self.cache
                        && !self.l1.credit_hits(cache.inv_epoch(), &key, extra_iters)
                    {
                        let _h = cache.record_hit(key, extra_iters);
                    }
                }
            }

            let mut updated_ctx = ctx_state;
            updated_ctx.words[0] = next_ctx_w0;
            emu.set_context(updated_ctx);
            emu.set_pc(Address {
                space: default_space,
                offset: next_pc,
            });

            let mut first_smc: Option<AddrRange> = None;
            if !smc_events.is_empty() {
                first_smc = smc_events.first().copied();
                self.handle_smc_events_for_emu(emu, &smc_events)?;
            }

            match JitExitReason::from_u32(raw_reason) {
                JitExitReason::NextBlock | JitExitReason::BudgetExhausted => {
                    if JitExitReason::from_u32(raw_reason) == JitExitReason::BudgetExhausted
                        && remaining > 0
                    {
                        // Finish tiny residual quantum tails directly in Tier-0 so a grouped
                        // loop-budget exit does not compile throwaway interior blocks.
                        if slice_was_full && tier == ExecTier::Tier2 && remaining < 64 {
                            shared_direct.release();
                            return self.run_tier0_only(emu, remaining);
                        }
                        if retired == 0 {
                            shared_direct.release();
                            if let Some(exit) =
                                self.step_tier0_bounded(emu, &mut remaining, false)?
                            {
                                return Ok(exit);
                            }
                        }
                    }
                }
                JitExitReason::Smc => {
                    if emu.config().stop_on_smc
                        && let Some(range) = first_smc
                    {
                        return Ok(EmuExit::SelfModifyingCode { range });
                    }
                    // Otherwise cache is already invalidated above; re-fetch/re-lift at `next_pc`.
                }
                JitExitReason::BailoutToInterp => {
                    if key.shadow_mode == SHADOW_MODE_BITEXACT_SPECIALIZED {
                        if retired == 0 {
                            self.shadow_spec.disable(pc_addr.offset);
                            continue;
                        }
                        if next_pc != pc_addr.offset {
                            self.shadow_spec.disable(next_pc);
                        }
                    }
                    if retired > 0
                        && self.config.single_vcpu
                        && !self.t1_scratch.a64_excl_exits.is_empty()
                        && let Some((_, isa)) = &self.cached_isa
                    {
                        let _armed = self.t1_scratch.try_arm_a64_excl_early_exit(
                            emu,
                            isa,
                            self.mmu_mode.raw(),
                            default_space,
                            next_pc,
                            updated_ctx,
                        );
                    }
                    self.stats.bailouts = self.stats.bailouts.saturating_add(1);
                    if remaining > 0 {
                        shared_direct.release();
                        if let Some(exit) = self.step_tier0_bounded(emu, &mut remaining, false)? {
                            return Ok(exit);
                        }
                    }
                }
                JitExitReason::Breakpoint => {
                    if let Some(exit) = pending_exit {
                        return Ok(exit);
                    }
                    let bp_addr = Address {
                        space: default_space,
                        offset: next_pc,
                    };
                    if emu.has_breakpoint(bp_addr) {
                        shared_direct.release();
                        if let Some(exit) = self.step_tier0_bounded(emu, &mut remaining, false)? {
                            return Ok(exit);
                        }
                        continue;
                    }
                    return Ok(EmuExit::Breakpoint(bp_addr));
                }
                JitExitReason::Fault => {
                    if (emu.config().sanitizers.msan_uninit
                        || emu.config().sanitizers.asan_heap
                        || emu.has_alloc_router())
                        && remaining > 0
                    {
                        // Re-execute the rolled-back faulting instruction on Tier-0 so MSan/ASan
                        // report their exact `SanitizerTrap` payload.
                        shared_direct.release();
                        return self.step_tier0(emu);
                    }
                    let is_addr_overflow = matches!(
                        pending_exit,
                        Some(EmuExit::MemFault {
                            kind: gndli_emu::MemFaultKind::AddressOverflow,
                            ..
                        })
                    );
                    if (is_addr_overflow || emu.mmu().mte_enabled()) && remaining > 0 {
                        // Replay rolled-back wide/coalesced faults on Tier-0 so 64-bit post-inc
                        // pointer wraparound (`u64::MAX -> 0`), byte-0 fault precedence, MTE
                        // granule-crossing fault addresses, and TBI tag-carry match Tier-0.
                        shared_direct.release();
                        if let Some(exit) = self.step_tier0_bounded(emu, &mut remaining, false)? {
                            return Ok(exit);
                        }
                        continue;
                    }
                    if let Some(exit) = pending_exit {
                        return Ok(exit);
                    }
                    return Err(JitError::Internal(format!(
                        "JIT reported Fault at {next_pc:#x} without pending_exit"
                    )));
                }
                JitExitReason::Halt => return Ok(EmuExit::Halted),
                JitExitReason::Syscall => return Ok(EmuExit::HostTrap("syscall".to_string())),
                JitExitReason::Panic => {
                    return Err(JitError::Internal(format!(
                        "Rust runtime helper panicked during JIT execution near {next_pc:#x}"
                    )));
                }
            }
        }

        Ok(EmuExit::StepLimit)
    }

    pub(crate) fn step_tier0(&mut self, emu: &mut Emulator) -> Result<EmuExit, JitError> {
        let before = emu.icount();
        let exit = emu.step_insn();
        let delta = emu.icount().saturating_sub(before);
        self.stats.tier0_insns = self.stats.tier0_insns.saturating_add(delta);
        self.drain_emu_smc(emu)?;
        Ok(exit)
    }

    fn try_compile_and_install(
        &mut self,
        emu: &mut Emulator,
        key: CompactBlockKey,
        start: Address,
        ctx: ContextState,
        tier: ExecTier,
    ) -> Result<(), JitError> {
        let digest = emu.spec_digest();
        let refresh = self.cached_isa.as_ref().is_none_or(|(d, _)| *d != digest);
        if refresh {
            self.cached_isa = Some((digest, emu.isa_info().clone()));
        }
        let Some((_, isa)) = &self.cached_isa else {
            return Ok(());
        };
        let Some(cache) = &mut self.cache else {
            return Ok(());
        };
        let mut cc = crate::compile::CompileCtx {
            config: &self.config,
            stats: &mut self.stats,
            cache,
            l1: &mut self.l1,
            ibtc: &mut self.ibtc,
            t1_ibtc: &mut self.t1_ibtc,
            code_pages: &mut self.code_pages,
            unsupported: &mut self.unsupported_keys,
            t1_scratch: &mut self.t1_scratch,
            #[cfg(feature = "cranelift")]
            shadow_spec: &self.shadow_spec,
            #[cfg(feature = "cranelift")]
            reg_shadow_bits: &mut self.reg_shadow_bits,
            #[cfg(feature = "cranelift")]
            cranelift: self.cranelift.as_mut(),
            #[cfg(feature = "cranelift")]
            allow_float: self.last_fp_fast,
            #[cfg(feature = "cranelift")]
            strict_fp: self.last_fp_strict,
            #[cfg(feature = "cranelift")]
            any_float_compiled: &mut self.any_float_compiled,
        };
        crate::compile::compile_and_install(&mut cc, emu, isa, key, start, ctx, tier)
    }
}
