//! Native W^X code cache built solely on `domenukk/cit`.
//!
//! Owns `cit::JitPageArena`, `cit::QsbrDomain`, `cit::HostPcMap`, `cit::CodePointerTable64`,
//! `cit::ReverseChainList<ChainKey>`, `cit::ChainTargetTable`, deterministic `FastMap`/`BTreeMap`
//! indices (block key -> [`CompiledBlock`] and `4 KiB` guest page -> overlapping [`BlockKey`]s),
//! and the shared breakpoint hook trampoline.

#![cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use cit::{
    BranchPatchKind, ChainTargetTable, CodePointerHandle64, CodePointerTable64,
    DEFAULT_FLUSH_HIGH_WATER_BPS, DirectChainEdge, ExecutableSlabSlot, HostPcMap, JitPageArena,
    PatchableHookSite, PendingBranchPatch, QsbrDomain, ReverseChainList, SlabPoolClass,
    TrapSiteRecord, WxPatchMode, enable_hook_site, patch_branches_batched_with_qsbr,
};
use gndli_core::{FastMap, FastSet, new_fast_map, new_fast_set};
use gndli_sleigh::ContextState;

use crate::abi::{BlockKey, JitEntryFn, JitStats};
use crate::error::JitError;
use crate::l1::{build_bp_trampoline, register_perf_symbol, tier_function_kind};
use crate::runtime_inv::{
    ALLOW_MIXED_TIER_CHAIN, FallbackPcMap, PC_MAP_BATCH_FLUSH, PendingPcEntry,
    aligned_slab_capacity, host_page_size, validate_trap_sites,
};
use crate::tiering::{ExecTier, JitConfig};

/// Default capacity of the out-of-heap 64-bit forward-edge CFI [`CodePointerTable64`].
const DEFAULT_CPT_CAPACITY: usize = 65_536;

/// One patchable direct-branch exit embedded inside a compiled [`CompiledBlock`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChainExit {
    /// Target guest PC (same decoder context unless updated prior to dispatch).
    pub target_pc: u64,
    /// Byte offset inside the published slot of the 4-byte naturally aligned patch word.
    pub patch_offset: usize,
    /// Patch encoding (`X86Rel32`, `X86JccRel32`, or `Aarch64Branch26`).
    pub kind: BranchPatchKind,
    /// Byte offset inside the published slot of the unchained fallback exit stub.
    pub fallback_offset: usize,
    /// Currently linked successor block key, if this exit is patched live.
    pub linked_target: Option<BlockKey>,
}

/// Metadata and executable slot ownership for one compiled basic block.
#[derive(Debug)]
pub struct CompiledBlock {
    /// Cache key `(pc, ctx, spec_hash_lo)`.
    pub key: BlockKey,
    /// Compiled execution tier (`Tier1` or `Tier2`).
    pub tier: ExecTier,
    /// Exclusive guest byte span length (`>= 1`).
    pub byte_len: u64,
    /// Number of lowered guest instructions in the block (including any trailing bailout).
    pub insn_count: u16,
    /// Number of normalized P-Code ops (used by adaptive `CostDuel` band classification).
    pub pcode_ops: usize,
    /// Minimum required length of `JitContext::regs_ptr`.
    pub min_regs_bytes: usize,
    /// Minimum required length of `JitContext::unique_ptr`.
    pub min_unique_bytes: usize,
    /// Underlying W^X `cit` slab slot.
    pub slot: ExecutableSlabSlot,
    /// Forward-edge CFI handle inside [`JitCodeCache::cpt`].
    pub cpt_handle: CodePointerHandle64,
    /// Optional zero-overhead patchable breakpoint hook site at block entry.
    pub hook_site: Option<PatchableHookSite>,
    /// `true` when `hook_site` is currently patched live to the breakpoint trampoline.
    pub(crate) hook_armed: bool,
    /// Patchable direct-branch exits emitted at block tails.
    pub chain_exits: Vec<ChainExit>,
    /// Monotonic version counter bumped when promoting `T1 -> T2` so reverse edges migrate cleanly.
    pub chain_version: u32,
    /// Additional `(pc, byte_len)` guest code ranges covered by a multi-block superblock.
    pub extra_ranges: Vec<(u64, u64)>,
    /// `true` when non-empty trap sites were buffered/registered for this slot in `HostPcMap`.
    pub(crate) has_pc_map_entry: bool,
}

impl CompiledBlock {
    /// Returns the raw executable entry address of this compiled block.
    #[inline]
    #[must_use]
    pub fn rx_addr(&self) -> usize {
        self.slot.as_ptr().addr()
    }

    /// Returns `true` if `pc` lies inside any guest code range covered by this block.
    #[inline]
    #[must_use]
    pub fn covers_pc(&self, pc: u64) -> bool {
        let end = self.key.pc.saturating_add(self.byte_len);
        if pc >= self.key.pc && pc < end {
            return true;
        }
        self.extra_ranges
            .iter()
            .any(|&(r_pc, r_len)| pc >= r_pc && pc < r_pc.saturating_add(r_len.max(1)))
    }

    /// Returns `true` if any covered guest range overlaps `[start, end)`.
    #[inline]
    #[must_use]
    pub fn overlaps_range(&self, start: u64, end: u64) -> bool {
        let b_end = self.key.pc.saturating_add(self.byte_len);
        if self.key.pc < end && b_end > start {
            return true;
        }
        self.extra_ranges
            .iter()
            .any(|&(r_pc, r_len)| r_pc < end && r_pc.saturating_add(r_len.max(1)) > start)
    }
}

/// Key used inside [`ReverseChainList`] so promoting `B@T1 -> B@T2` keeps distinct versions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ChainKey {
    /// Logical guest block key.
    pub block: BlockKey,
    /// Slot version (`0` for initial compile, incremented on tier promotion).
    pub version: u32,
}

/// Retired slot metadata returned by [`JitCodeCache::insert_block_detailed`] on replacement.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ReplacedSlot {
    pub(crate) tier: ExecTier,
    pub(crate) rx_addr: usize,
}

/// Result returned by [`JitCodeCache::insert_block_detailed`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InsertBlockOutcome {
    pub(crate) promoted: bool,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
    pub(crate) replaced: Option<ReplacedSlot>,
}

/// `(invalidated_entry_pcs, strictly_uncovered_byte_ranges)` returned by `invalidate_range_collecting`.
pub(crate) type InvalidatedBlocks = (Vec<u64>, Vec<(u64, u64)>);

/// Native code cache managing W^X slabs, live chaining, `HostPcMap`, `QsbrDomain`, and CFI handles.
pub struct JitCodeCache {
    arena: JitPageArena,
    pub(crate) qsbr: QsbrDomain,
    pub(crate) pc_map: Option<HostPcMap>,
    pub(crate) fallback_pc_map: Option<FallbackPcMap>,
    pub(crate) pending_pc_map: Mutex<Vec<PendingPcEntry>>,
    pub(crate) cpt: CodePointerTable64,
    pub(crate) chains: ReverseChainList<ChainKey>,
    pub(crate) chain_table: Arc<ChainTargetTable>,
    pub(crate) blocks: FastMap<BlockKey, CompiledBlock>,
    pub(crate) page_index: BTreeMap<u64, FastSet<BlockKey>>,
    pub(crate) rx_to_key: FastMap<usize, BlockKey>,
    pub(crate) pending_incoming: FastMap<BlockKey, Vec<(BlockKey, usize)>>,
    pub(crate) exit_ctx_xor: FastMap<(BlockKey, usize), u32>,
    pub(crate) cross_ctx_targets: FastSet<BlockKey>,
    pub(crate) hit_counts: FastMap<BlockKey, u64>,
    pub(crate) breakpoints: FastSet<u64>,
    pub(crate) bp_trampoline: Option<ExecutableSlabSlot>,
    max_regs_bytes: usize,
    max_unique_bytes: usize,
    epoch: u64,
    inv_epoch: u64,
    insert_counter: u32,
    single_exec_certified: AtomicBool,
    enable_chaining: bool,
    enable_perf_map: bool,
    flush_high_water_bps: u32,
}

impl core::fmt::Debug for JitCodeCache {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("JitCodeCache")
            .field("active_blocks", &self.blocks.len())
            .field("epoch", &self.epoch)
            .field("max_regs_bytes", &self.max_regs_bytes)
            .field("max_unique_bytes", &self.max_unique_bytes)
            .field("has_pc_map", &self.has_host_pc_map())
            .finish_non_exhaustive()
    }
}

impl JitCodeCache {
    /// Constructs a new isolated [`JitCodeCache`] configured from `config`.
    ///
    /// # Errors
    /// Returns [`JitError::Config`], [`JitError::Arena`], or [`JitError::PcMap`] on failure.
    pub fn new(config: &JitConfig, bp_hook_fn: Option<usize>) -> Result<Self, JitError> {
        config.validate()?;
        let mode = if config.wx_strict {
            WxPatchMode::StrictSeal
        } else {
            WxPatchMode::PersistentRw
        };
        // Trim two runtime OS guard pages off power-of-two `slab_bytes` so `cit::slab_va_stride`
        // stays equal to `slab_bytes` on 4 KiB, 16 KiB (Apple Silicon), and 64 KiB hosts instead
        // of doubling the stride and wasting 50% of `arena_bytes`.
        let aligned_cap =
            aligned_slab_capacity(config.arena_bytes, config.slab_bytes, host_page_size());
        let arena = if aligned_cap != config.slab_bytes {
            match JitPageArena::with_va_window_slab_size_and_mode(
                config.arena_bytes,
                aligned_cap,
                mode,
            ) {
                Ok(a) => a,
                Err(_err) => JitPageArena::with_va_window_slab_size_and_mode(
                    config.arena_bytes,
                    config.slab_bytes,
                    mode,
                )
                .map_err(|err| JitError::Arena(err.to_string()))?,
            }
        } else {
            JitPageArena::with_va_window_slab_size_and_mode(
                config.arena_bytes,
                config.slab_bytes,
                mode,
            )
            .map_err(|err| JitError::Arena(err.to_string()))?
        };
        // Keep retired `DualVa` RW staging PTEs resident (no RWX; backing `shmem` is shared) so
        // late incoming-edge patches avoid thousands of `madvise(MADV_DONTNEED)` + minor faults.
        arena.set_release_retired_rw_ptes(false);

        let qsbr = QsbrDomain::new();
        arena.attach_qsbr(&qsbr);

        let (pc_map, fallback_pc_map) = if config.enable_host_pc_map {
            match arena.create_pc_map() {
                Some(Ok(map)) => {
                    map.attach_qsbr(qsbr.clone());
                    (Some(map), None)
                }
                Some(Err(err)) => return Err(JitError::PcMap(err.to_string())),
                // Standalone slab pools (Apple Silicon `MAP_JIT`, Windows) have no contiguous VA
                // window for `cit::HostPcMap`; maintain an equivalent portable index instead.
                None => (None, Some(FallbackPcMap::new())),
            }
        } else {
            (None, None)
        };

        let single_exec_certified = AtomicBool::new(false);
        if config.enable_single_executor_opt {
            // SAFETY: `JitCodeCache` owns this isolated `JitPageArena` and requires `&mut self` for
            // all compilation, patching, and dispatch (`JitEngine::run`). Any cross-thread `&mut`
            // handoff calls `bind_single_executor_thread()` before allocating or executing code.
            unsafe {
                arena.certify_single_executor_owner();
            }
            single_exec_certified.store(true, Ordering::Release);
        }

        let bp_trampoline = if Self::supports_live_patching() {
            match bp_hook_fn {
                Some(addr) => build_bp_trampoline(&arena, addr)?,
                None => None,
            }
        } else {
            None
        };
        let has_pc_map = pc_map.is_some() || fallback_pc_map.is_some();

        Ok(Self {
            arena,
            qsbr,
            pending_pc_map: Mutex::new(if has_pc_map {
                Vec::with_capacity(PC_MAP_BATCH_FLUSH)
            } else {
                Vec::new()
            }),
            pc_map,
            fallback_pc_map,
            cpt: CodePointerTable64::new(DEFAULT_CPT_CAPACITY),
            chains: ReverseChainList::new(),
            // Direct-only chaining leaves the indirect table empty; reserve 0 slots until wired.
            chain_table: Arc::new(ChainTargetTable::new(0, 0)),
            blocks: new_fast_map(),
            page_index: BTreeMap::new(),
            rx_to_key: new_fast_map(),
            pending_incoming: new_fast_map(),
            exit_ctx_xor: new_fast_map(),
            cross_ctx_targets: new_fast_set(),
            hit_counts: new_fast_map(),
            breakpoints: new_fast_set(),
            bp_trampoline,
            max_regs_bytes: 0,
            max_unique_bytes: 0,
            epoch: 1,
            inv_epoch: 1,
            insert_counter: 0,
            single_exec_certified,
            enable_chaining: config.enable_chaining,
            enable_perf_map: config.enable_perf_map,
            flush_high_water_bps: DEFAULT_FLUSH_HIGH_WATER_BPS,
        })
    }

    /// Rebinds single-executor arena ownership to the calling OS thread after an exclusive `&mut`
    /// handoff (no-op if already owned by the current thread or if optimization is disabled).
    #[inline]
    pub fn bind_current_thread(&mut self) {
        if self.single_exec_certified.load(Ordering::Acquire) {
            self.arena.bind_single_executor_thread();
        }
    }

    /// Overrides the flush high-water occupancy threshold in basis points (`1..=10_000`, default
    /// `DEFAULT_FLUSH_HIGH_WATER_BPS` = `9_000`).
    pub fn set_flush_high_water_bps(&mut self, bps: u32) {
        self.flush_high_water_bps = bps.clamp(1, 10_000);
    }

    /// Returns a shared reference to the underlying [`JitPageArena`].
    #[inline]
    #[must_use]
    pub const fn arena(&self) -> &JitPageArena {
        &self.arena
    }

    /// Returns a shared reference to the [`QsbrDomain`].
    #[inline]
    #[must_use]
    pub const fn qsbr(&self) -> &QsbrDomain {
        &self.qsbr
    }

    /// Returns a shared reference to the optional lock-free [`HostPcMap`].
    #[inline]
    #[must_use]
    pub const fn pc_map(&self) -> Option<&HostPcMap> {
        self.pc_map.as_ref()
    }

    /// Returns a shared reference to the forward-edge CFI [`CodePointerTable64`].
    #[inline]
    #[must_use]
    pub const fn cpt(&self) -> &CodePointerTable64 {
        &self.cpt
    }

    /// Returns the number of currently cached compiled blocks.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    /// Returns `true` when zero compiled blocks are cached.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Returns the current monotonic non-zero invalidation/flush/replacement epoch.
    #[inline]
    #[must_use]
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Returns the monotonic non-zero invalidation/flush epoch (not bumped on engine-managed
    /// `T1 -> T2` promotion when callers update L1 and evict the retired slot from IBTC).
    #[inline]
    #[must_use]
    pub(crate) const fn inv_epoch(&self) -> u64 {
        self.inv_epoch
    }

    #[inline]
    pub(crate) fn bump_epoch(&mut self) {
        let next = self.epoch.wrapping_add(1);
        self.epoch = if next == 0 { 1 } else { next };
    }

    #[inline]
    pub(crate) fn bump_inv_epoch(&mut self) {
        let next = self.inv_epoch.wrapping_add(1);
        self.inv_epoch = if next == 0 { 1 } else { next };
    }

    /// Returns the maximum `regs_ptr` byte length required by any currently cached block.
    #[inline]
    #[must_use]
    pub const fn max_regs_bytes(&self) -> usize {
        self.max_regs_bytes
    }

    /// Returns the maximum `unique_ptr` byte length required by any currently cached block.
    #[inline]
    #[must_use]
    pub const fn max_unique_bytes(&self) -> usize {
        self.max_unique_bytes
    }

    /// Returns the count of slots quarantined by `ReverseChainList` after failed unchains.
    #[inline]
    #[must_use]
    pub fn quarantined_count(&self) -> usize {
        self.chains.quarantined_count()
    }

    /// Looks up a compiled block by `key`.
    #[inline]
    #[must_use]
    pub fn get(&self, key: &BlockKey) -> Option<&CompiledBlock> {
        self.blocks.get(key)
    }

    /// Resolves `block`'s forward-edge CFI handle in [`CodePointerTable64`] to its typed entry
    /// function pointer, verifying both generation and tier [`cit::FunctionKind`].
    ///
    /// Callers invoking the returned [`JitEntryFn`] must pass a pointer to a live
    /// [`crate::abi::ShadowJitFrame`] at offset `0` (preserving provenance across its trailing
    /// fields, e.g. via [`crate::abi::ShadowJitFrame::as_ctx_ptr`]), not a bare
    /// [`crate::abi::JitContext`].
    #[inline]
    #[must_use]
    pub fn resolve_entry(&self, block: &CompiledBlock) -> Option<JitEntryFn> {
        self.resolve_handle(block.cpt_handle, block.tier)
    }

    /// Resolves an already-cached forward-edge CFI `handle` for `tier` to its typed entry pointer.
    #[inline]
    #[must_use]
    pub fn resolve_handle(
        &self,
        handle: CodePointerHandle64,
        tier: ExecTier,
    ) -> Option<JitEntryFn> {
        let expected = tier_function_kind(tier);
        let ptr = self.cpt.get_code_ptr_typed(handle, expected)?;
        if ptr.is_null() {
            return None;
        }
        // SAFETY: `ptr` was registered strictly from a live `ExecutableSlabSlot` produced by
        // `tier1_x86` or `tier2_cranelift` using the uniform `extern "C" fn(*mut JitContext) -> u32`
        // ABI, verified by `CodePointerTable64` generation + `FunctionKind`, and stays mapped until
        // after `block` is removed and a QSBR grace period finishes.
        let func: JitEntryFn = unsafe { core::mem::transmute::<*const u8, JitEntryFn>(ptr) };
        Some(func)
    }

    /// Increments and returns the execution hit count for `key`.
    pub fn record_hit(&mut self, key: BlockKey, delta: u64) -> u64 {
        let entry = self.hit_counts.entry(key).or_insert(0);
        *entry = entry.saturating_add(delta);
        *entry
    }

    /// Returns the current hit count for `key` (`0` if unseen).
    #[inline]
    #[must_use]
    pub fn hit_count(&self, key: &BlockKey) -> u64 {
        self.hit_counts.get(key).copied().unwrap_or(0)
    }

    /// Looks up the [`TrapSiteRecord`] covering raw executable host address `host_rx_addr`.
    #[inline]
    #[must_use]
    pub fn lookup_host_pc(&self, host_rx_addr: usize) -> Option<TrapSiteRecord> {
        if !self.has_host_pc_map() {
            return None;
        }
        if let Err(_err) = self.flush_pending_pc_map() {
            return None;
        }
        if let Some(map) = &self.pc_map {
            map.lookup(host_rx_addr)
        } else if let Some(fallback) = &self.fallback_pc_map {
            fallback.lookup(host_rx_addr)
        } else {
            None
        }
    }

    /// Checks whether the arena is at or above `flush_high_water_bps` (or full) and runs
    /// `code_cache_flush_chained` if so.
    ///
    /// # Errors
    /// Propagates [`JitError::Chain`] if unchaining fails.
    pub fn maybe_flush(&mut self, stats: &mut JitStats) -> Result<bool, JitError> {
        if self.arena.needs_flush(self.flush_high_water_bps) {
            self.flush_all(stats)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Publishes raw code via `init(rw_buf, rx_ptr)` into `class` with the [`cit::FunctionKind`] for
    /// `tier`, automatically flushing once if the arena reports exhaustion.
    ///
    /// # Errors
    /// Returns [`JitError::Arena`] or the error returned by `init`.
    pub fn alloc_slot<F, R>(
        &mut self,
        len: usize,
        tier: ExecTier,
        class: SlabPoolClass,
        stats: &mut JitStats,
        mut init: F,
    ) -> Result<(ExecutableSlabSlot, R), JitError>
    where
        F: FnMut(&mut [u8], *const u8) -> Result<R, JitError>,
    {
        self.bind_current_thread();
        let _flushed = self.maybe_flush(stats)?;
        let kind = tier_function_kind(tier);
        let mut out: Option<R> = None;
        let first = self
            .arena
            .try_alloc_exec_with_class(len, kind, class, |dst, rx| {
                let val = init(dst, rx)?;
                out = Some(val);
                Ok::<(), JitError>(())
            });
        match first {
            Ok(slot) => {
                let val = out.ok_or_else(|| {
                    JitError::Internal("slot initializer returned Ok without result".to_string())
                })?;
                Ok((slot, val))
            }
            Err(cit::InitError::Init(err)) => Err(err),
            Err(cit::InitError::Alloc(_first_err)) => {
                self.flush_all(stats)?;
                let mut retry_out: Option<R> = None;
                let second = self
                    .arena
                    .try_alloc_exec_with_class(len, kind, class, |dst, rx| {
                        let val = init(dst, rx)?;
                        retry_out = Some(val);
                        Ok::<(), JitError>(())
                    });
                match second {
                    Ok(slot) => {
                        let val = retry_out.ok_or_else(|| {
                            JitError::Internal(
                                "slot retry initializer returned Ok without result".to_string(),
                            )
                        })?;
                        Ok((slot, val))
                    }
                    Err(cit::InitError::Init(err)) => Err(err),
                    Err(cit::InitError::Alloc(err)) => Err(JitError::Arena(err.to_string())),
                }
            }
        }
    }

    /// Inserts or promotes a compiled block into the cache.
    ///
    /// When replacing an existing block for `spec.key` (e.g. `Tier-1 -> Tier-2` promotion),
    /// retargets all incoming direct and indirect edges via
    /// `ReverseChainList::retarget_edges_with_qsbr`, removes the old block's outgoing edges,
    /// revokes its CPT handle, removes its PC-map entry, and retires the old slot via QSBR.
    ///
    /// # Errors
    /// Returns [`JitError::Cpt`], [`JitError::PcMap`], or [`JitError::Chain`].
    pub fn insert_block(
        &mut self,
        spec: InsertBlockSpec,
        stats: &mut JitStats,
    ) -> Result<bool, JitError> {
        Ok(self.insert_block_internal(spec, stats, true)?.promoted)
    }

    /// Inserts or promotes a block without bumping `inv_epoch` on replacement (caller must refresh
    /// `BlockL1Cache` and evict `outcome.replaced` from `IBTC`/`t1_ibtc`).
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
    pub(crate) fn insert_block_detailed(
        &mut self,
        spec: InsertBlockSpec,
        stats: &mut JitStats,
    ) -> Result<InsertBlockOutcome, JitError> {
        self.insert_block_internal(spec, stats, false)
    }

    fn insert_block_internal(
        &mut self,
        spec: InsertBlockSpec,
        stats: &mut JitStats,
        bump_inv_on_replace: bool,
    ) -> Result<InsertBlockOutcome, JitError> {
        self.bind_current_thread();
        let kind = tier_function_kind(spec.tier);
        let new_rx = spec.slot.as_ptr().addr();
        let new_len = spec.slot.len();
        let new_handle = match self.cpt.try_register_code_typed(spec.slot.as_ptr(), kind) {
            Ok(h) => h,
            Err(_full) => {
                self.flush_all(stats)?;
                self.cpt
                    .try_register_code_typed(spec.slot.as_ptr(), kind)
                    .map_err(|err| JitError::Cpt(err.to_string()))?
            }
        };

        let has_pc_map_entry = self.has_host_pc_map() && !spec.trap_sites.is_empty();
        if has_pc_map_entry {
            if let Err(err) = validate_trap_sites(&spec.trap_sites, new_len) {
                let _revoked = self.cpt.revoke_handle(new_handle);
                return Err(err);
            }
            let guard = match self.pending_pc_map.get_mut() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.push(PendingPcEntry {
                rx: new_rx,
                len: new_len,
                sites: spec.trap_sites,
            });
            let should_flush = guard.len() >= PC_MAP_BATCH_FLUSH;
            if should_flush && let Err(err) = self.flush_pending_pc_map() {
                let _revoked = self.cpt.revoke_handle(new_handle);
                return Err(err);
            }
        }

        // Arm entry hook site immediately if a breakpoint is already set on `spec.key.pc` and
        // the host supports live W^X hook-site patching.
        let mut hook_armed = false;
        if self.breakpoints.contains(&spec.key.pc)
            && let (Some(site), Some(tramp)) = (spec.hook_site, &self.bp_trampoline)
        {
            match enable_hook_site(&spec.slot, site, tramp.as_ptr().addr(), Some(&self.qsbr)) {
                Ok(_out) => {
                    hook_armed = true;
                }
                Err(err) => {
                    if has_pc_map_entry && !self.take_pending_pc_map(new_rx) {
                        self.remove_pc_map_slot_now(new_rx);
                    }
                    let _revoked = self.cpt.revoke_handle(new_handle);
                    return Err(JitError::Chain(err.to_string()));
                }
            }
        }

        let prev = self.blocks.remove(&spec.key);
        let mut promoted = false;
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
        let mut replaced: Option<ReplacedSlot> = None;
        let next_version = if let Some(old) = prev {
            let old_rx = old.rx_addr();
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
            {
                replaced = Some(ReplacedSlot {
                    tier: old.tier,
                    rx_addr: old_rx,
                });
            }
            let old_ck = ChainKey {
                block: old.key,
                version: old.chain_version,
            };
            let new_ck = ChainKey {
                block: spec.key,
                version: old.chain_version.wrapping_add(1),
            };
            if old.tier == ExecTier::Tier1 && spec.tier == ExecTier::Tier2 {
                promoted = true;
            }
            // Reject mixed-tier cross-context retargeting (`T1 -> T2` or `T2 -> T1`): when a block
            // changes tier, unchain cross-context edges and re-queue only same-context or
            // matching-tier callers so `T1 -> T1` and `T2 -> T2` IBTC guards stay exact.
            let had_cross_ctx = old.tier != spec.tier && self.cross_ctx_targets.remove(&spec.key);
            let must_unchain_cross_tier =
                old.tier != spec.tier && (had_cross_ctx || !ALLOW_MIXED_TIER_CHAIN);
            if must_unchain_cross_tier {
                let (_report, sources) = self
                    .chains
                    .unchain_targets_returning_sources_with_qsbr(&[old_ck], Some(&self.qsbr))
                    .map_err(|uerr| JitError::Chain(uerr.to_string()))?;
                for src_rx in sources.direct_source_addrs {
                    if let Some(pred_key) = self.rx_to_key.get(&src_rx).copied()
                        && let Some(pred) = self.blocks.get_mut(&pred_key)
                    {
                        for (exit_idx, exit) in pred.chain_exits.iter_mut().enumerate() {
                            if exit.linked_target == Some(spec.key) {
                                exit.linked_target = None;
                                if pred.tier == spec.tier
                                    || (ALLOW_MIXED_TIER_CHAIN
                                        && pred_key.ctx_lo == spec.key.ctx_lo)
                                {
                                    let list = self.pending_incoming.entry(spec.key).or_default();
                                    if !list.contains(&(pred_key, exit_idx)) {
                                        list.push((pred_key, exit_idx));
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                // Retarget incoming edges B@old -> B@new; on failure fall back to unchaining.
                let _retarget = match self.chains.retarget_edges_with_qsbr(
                    &old_ck,
                    new_ck,
                    new_rx,
                    Some(&self.qsbr),
                ) {
                    Ok(report) => report,
                    Err(_err) => self
                        .chains
                        .unchain_target_with_qsbr(&old_ck, Some(&self.qsbr))
                        .map_err(|uerr| JitError::Chain(uerr.to_string()))?,
                };
            }
            // Remove old block's outgoing edges (including any self-edge migrated onto `new_ck`).
            let _removed_out = self
                .chains
                .remove_outgoing_edges(&[old_rx], &self.chain_table, &[]);
            self.remove_pending_from(old.key, &old.chain_exits);
            self.rx_to_key.remove(&old_rx);
            self.remove_block_pages(old.key, old.byte_len, &old.extra_ranges);
            let _revoked = self.cpt.revoke_handle(old.cpt_handle);
            self.retire_slot_and_pc_map(old.slot, old.has_pc_map_entry);
            self.bump_epoch();
            if bump_inv_on_replace {
                self.bump_inv_epoch();
            }
            new_ck.version
        } else {
            0
        };

        self.max_regs_bytes = self.max_regs_bytes.max(spec.min_regs_bytes);
        self.max_unique_bytes = self.max_unique_bytes.max(spec.min_unique_bytes);
        let primary_len = spec.byte_len.max(1);
        self.add_block_pages(spec.key, primary_len, &spec.extra_ranges);
        self.rx_to_key.insert(new_rx, spec.key);

        let key = spec.key;
        if self.enable_perf_map {
            register_perf_symbol(spec.slot.as_ptr(), new_len, spec.tier, key, stats);
        }
        let compiled = CompiledBlock {
            key,
            tier: spec.tier,
            byte_len: primary_len,
            insn_count: spec.insn_count,
            pcode_ops: spec.pcode_ops,
            min_regs_bytes: spec.min_regs_bytes,
            min_unique_bytes: spec.min_unique_bytes,
            slot: spec.slot,
            cpt_handle: new_handle,
            hook_site: spec.hook_site,
            hook_armed,
            chain_exits: spec.chain_exits,
            chain_version: next_version,
            extra_ranges: spec.extra_ranges,
            has_pc_map_entry,
        };
        self.blocks.insert(key, compiled);
        self.link_incoming(key, stats);
        self.insert_counter = self.insert_counter.wrapping_add(1);
        if (self.insert_counter & 127) == 0 {
            let _reclaimed = self.qsbr.try_reclaim();
        }
        stats.active_slots = self.blocks.len();
        if promoted {
            stats.promotions = stats.promotions.saturating_add(1);
        }
        Ok(InsertBlockOutcome {
            promoted,
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
            replaced,
        })
    }

    /// Records a non-zero `ctx.words[0]` XOR delta for direct chaining of `(src_key, exit_idx)`
    /// (used for cross-`IT`-context Tier-1 transitions such as Thumb-2 `IT` blocks).
    pub fn register_exit_ctx_delta(&mut self, src_key: BlockKey, exit_idx: usize, w0_xor: u32) {
        if w0_xor != 0 {
            self.exit_ctx_xor.insert((src_key, exit_idx), w0_xor);
        }
    }

    #[inline]
    fn resolve_exit_key(&self, src_key: BlockKey, exit_idx: usize, target_pc: u64) -> BlockKey {
        let xor = self
            .exit_ctx_xor
            .get(&(src_key, exit_idx))
            .copied()
            .unwrap_or(0);
        src_key.with_pc_and_ctx_w0_xor(target_pc, xor)
    }

    /// Attempts to link every unchained direct exit of `src_key` to matching compiled successors
    /// (including self-loops) when `enable_chaining` is `true`.
    pub fn link_outgoing(&mut self, src_key: BlockKey, stats: &mut JitStats) {
        if !self.enable_chaining || !Self::supports_live_patching() {
            return;
        }
        self.bind_current_thread();
        let Some(src) = self.blocks.get(&src_key) else {
            return;
        };
        let src_tier = src.tier;
        let src_slot = src.slot.clone();
        let src_rx = src.rx_addr();
        let mut to_link: Vec<(usize, BranchPatchKind, usize, usize, ChainKey, usize)> = Vec::new();
        let mut pending: Vec<(BlockKey, usize)> = Vec::new();
        for (exit_idx, exit) in src.chain_exits.iter().enumerate() {
            if exit.linked_target.is_some() {
                continue;
            }
            let dst_key = self.resolve_exit_key(src_key, exit_idx, exit.target_pc);
            let cross_ctx = dst_key.ctx_lo != src_key.ctx_lo;
            // Never direct-chain Tier-2 into a lower-tier (Tier-1) block: doing so starves the
            // callee's hit counter so it never promotes to Tier-2 and traps execution on Tier-1
            // bailouts. Allow cross-context direct chaining between matching native tiers
            // (`T1 -> T1` and `T2 -> T2`), both of which guard their inline IBTC on
            // `IBTC_CTX_W0 == entry_ctx_w0`.
            if let Some(dst) = self.blocks.get(&dst_key)
                && (dst.tier == src_tier || (ALLOW_MIXED_TIER_CHAIN && dst.tier > src_tier))
                && (!cross_ctx
                    || (src_tier == dst.tier
                        && matches!(src_tier, ExecTier::Tier1 | ExecTier::Tier2)))
            {
                let dst_ck = ChainKey {
                    block: dst_key,
                    version: dst.chain_version,
                };
                to_link.push((
                    exit_idx,
                    exit.kind,
                    exit.patch_offset,
                    src_rx.wrapping_add(exit.fallback_offset),
                    dst_ck,
                    dst.rx_addr(),
                ));
            } else {
                pending.push((dst_key, exit_idx));
            }
        }
        for (dst_key, exit_idx) in pending {
            let list = self.pending_incoming.entry(dst_key).or_default();
            if !list.contains(&(src_key, exit_idx)) {
                list.push((src_key, exit_idx));
            }
        }
        self.apply_edges(
            to_link
                .into_iter()
                .map(
                    |(exit_idx, kind, patch_offset, fallback_rx_addr, dst_ck, dst_rx)| {
                        PendingEdge {
                            src_key,
                            src_slot: src_slot.clone(),
                            exit_idx,
                            kind,
                            patch_offset,
                            fallback_rx_addr,
                            dst_ck,
                            dst_rx,
                        }
                    },
                )
                .collect(),
            stats,
        );
    }

    /// Patches every pending incoming exit targeting the newly inserted `dst_key`.
    pub fn link_incoming(&mut self, dst_key: BlockKey, stats: &mut JitStats) {
        if !self.enable_chaining || !Self::supports_live_patching() {
            return;
        }
        self.bind_current_thread();
        let Some(waiters) = self.pending_incoming.remove(&dst_key) else {
            return;
        };
        let Some(dst) = self.blocks.get(&dst_key) else {
            return;
        };
        let dst_tier = dst.tier;
        let dst_ck = ChainKey {
            block: dst_key,
            version: dst.chain_version,
        };
        let dst_rx = dst.rx_addr();
        let mut edges = Vec::with_capacity(waiters.len());
        let mut still_pending: Vec<(BlockKey, usize)> = Vec::new();
        for (src_key, exit_idx) in waiters {
            let Some(src) = self.blocks.get(&src_key) else {
                continue;
            };
            let Some(exit) = src.chain_exits.get(exit_idx) else {
                continue;
            };
            let expected_dst = self.resolve_exit_key(src_key, exit_idx, exit.target_pc);
            let cross_ctx = expected_dst.ctx_lo != src_key.ctx_lo;
            if exit.linked_target.is_some()
                || expected_dst != dst_key
                || (!cross_ctx && !src_key.same_execution_domain(dst_key))
            {
                continue;
            }
            if dst_tier < src.tier {
                still_pending.push((src_key, exit_idx));
                continue;
            }
            if !ALLOW_MIXED_TIER_CHAIN && dst_tier != src.tier {
                continue;
            }
            if cross_ctx
                && (src.tier != dst_tier || !matches!(src.tier, ExecTier::Tier1 | ExecTier::Tier2))
            {
                continue;
            }
            edges.push(PendingEdge {
                src_key,
                src_slot: src.slot.clone(),
                exit_idx,
                kind: exit.kind,
                patch_offset: exit.patch_offset,
                fallback_rx_addr: src.rx_addr().wrapping_add(exit.fallback_offset),
                dst_ck,
                dst_rx,
            });
        }
        if !still_pending.is_empty() {
            self.pending_incoming
                .entry(dst_key)
                .or_default()
                .extend(still_pending);
        }
        self.apply_edges(edges, stats);
    }

    fn apply_edges(&mut self, edges: Vec<PendingEdge>, stats: &mut JitStats) {
        if edges.is_empty() || !Self::supports_live_patching() {
            return;
        }
        if edges.len() >= 2 {
            let patches: Vec<PendingBranchPatch> = edges
                .iter()
                .map(|e| PendingBranchPatch {
                    source_slot: e.src_slot.clone(),
                    patch_offset: e.patch_offset,
                    kind: e.kind,
                    target_rx_addr: e.dst_rx,
                })
                .collect();
            if patch_branches_batched_with_qsbr(&patches, Some(&self.qsbr)).is_ok() {
                for edge in edges {
                    self.record_linked_exit(edge, stats);
                }
                return;
            }
        }
        for edge in edges {
            if edge
                .src_slot
                .patch_branch_atomic_with_qsbr(
                    edge.patch_offset,
                    edge.kind,
                    edge.dst_rx,
                    &self.qsbr,
                )
                .is_ok()
            {
                self.record_linked_exit(edge, stats);
            }
        }
    }

    fn record_linked_exit(&mut self, edge: PendingEdge, stats: &mut JitStats) {
        if edge.src_key.ctx_lo != edge.dst_ck.block.ctx_lo {
            self.cross_ctx_targets.insert(edge.dst_ck.block);
        }
        self.chains.register_direct_edge(
            edge.dst_ck,
            DirectChainEdge {
                source_slot: edge.src_slot,
                patch_offset: edge.patch_offset,
                kind: edge.kind,
                fallback_rx_addr: edge.fallback_rx_addr,
            },
        );
        if let Some(src_mut) = self.blocks.get_mut(&edge.src_key)
            && let Some(exit_mut) = src_mut.chain_exits.get_mut(edge.exit_idx)
        {
            exit_mut.linked_target = Some(edge.dst_ck.block);
        }
        stats.chain_links = stats.chain_links.saturating_add(1);
    }

    pub(crate) fn remove_pending_from(&mut self, src_key: BlockKey, exits: &[ChainExit]) {
        for (exit_idx, exit) in exits.iter().enumerate() {
            let dst_key = self.resolve_exit_key(src_key, exit_idx, exit.target_pc);
            self.exit_ctx_xor.remove(&(src_key, exit_idx));
            if exit.linked_target.is_some() {
                continue;
            }
            let empty = if let Some(list) = self.pending_incoming.get_mut(&dst_key) {
                list.retain(|&(k, _)| k != src_key);
                list.is_empty()
            } else {
                false
            };
            if empty {
                self.pending_incoming.remove(&dst_key);
            }
        }
    }

    /// Performs a full QSBR-coordinated code-cache flush via `JitPageArena::code_cache_flush_chained`.
    ///
    /// # Errors
    /// Propagates [`JitError::Chain`] if unchaining fails.
    pub fn flush_all(&mut self, stats: &mut JitStats) -> Result<usize, JitError> {
        self.bind_current_thread();
        self.bump_epoch();
        self.bump_inv_epoch();
        self.hit_counts.clear();
        self.cross_ctx_targets.clear();
        match self.pending_pc_map.get_mut() {
            Ok(g) => g.clear(),
            Err(poisoned) => poisoned.into_inner().clear(),
        }
        if self.blocks.is_empty() && self.pending_incoming.is_empty() {
            stats.flushes = stats.flushes.saturating_add(1);
            return Ok(0);
        }
        let all_blocks = core::mem::take(&mut self.blocks);
        self.page_index.clear();
        self.rx_to_key.clear();
        self.pending_incoming.clear();
        self.exit_ctx_xor.clear();
        self.max_regs_bytes = 0;
        self.max_unique_bytes = 0;
        if all_blocks.len() < 4_096 {
            for b in all_blocks.values() {
                let _revoked = self.cpt.revoke_handle(b.cpt_handle);
            }
        } else {
            let _revoked = self.cpt.revoke_all();
        }
        // `chain_table` has 0 slots (direct-only chaining).

        let slots: Vec<ExecutableSlabSlot> = all_blocks.into_values().map(|b| b.slot).collect();
        let retired = slots.len();
        let (_unchain, _flush) = self
            .arena
            .code_cache_flush_chained(&self.chains, slots, &self.qsbr, self.pc_map.as_ref())
            .map_err(|err| JitError::Chain(err.to_string()))?;
        if let Some(fallback) = &self.fallback_pc_map {
            fallback.clear();
        }
        let _reclaimed = self.qsbr.try_reclaim();
        stats.flushes = stats.flushes.saturating_add(1);
        stats.active_slots = 0;
        Ok(retired)
    }

    pub(crate) fn retire_slot_and_pc_map(&self, slot: ExecutableSlabSlot, has_pc_map_entry: bool) {
        let rx = slot.as_ptr().addr();
        slot.revoke_handle_only();
        if has_pc_map_entry && !self.take_pending_pc_map(rx) {
            if let Some(map) = self.pc_map.clone() {
                let _ep = self.qsbr.retire(move || {
                    let _removed = map.remove_slots(&[rx]);
                    drop(slot);
                });
                return;
            }
            if let Some(fallback) = self.fallback_pc_map.clone() {
                let _ep = self.qsbr.retire(move || {
                    let _removed = fallback.remove_slot(rx);
                    drop(slot);
                });
                return;
            }
        }
        let _ep = self.qsbr.retire_slot(slot);
    }

    /// Re-links all unchained exits of `src_key` if a successor was compiled at `target_pc` under
    /// `ctx` (helper for tests and dispatch loops).
    pub fn link_if_present(&mut self, src_key: BlockKey, stats: &mut JitStats) {
        self.link_outgoing(src_key, stats);
    }

    /// Returns whether `pc` is currently in the breakpoint set.
    #[inline]
    #[must_use]
    pub fn has_breakpoint(&self, pc: u64) -> bool {
        self.breakpoints.contains(&pc)
    }

    /// Looks up the current compiled block for `(pc, ctx, spec_digest)`.
    #[inline]
    #[must_use]
    pub fn lookup(
        &self,
        pc: u64,
        ctx: ContextState,
        spec_digest: &[u8; 32],
    ) -> Option<&CompiledBlock> {
        let key = BlockKey::new(pc, ctx, spec_digest);
        self.blocks.get(&key)
    }
}

impl Drop for JitCodeCache {
    fn drop(&mut self) {
        self.bind_current_thread();
        let _revoked = self.cpt.revoke_all();
        let all_blocks = core::mem::take(&mut self.blocks);
        let slots: Vec<ExecutableSlabSlot> = all_blocks.into_values().map(|b| b.slot).collect();
        self.page_index.clear();
        self.rx_to_key.clear();
        self.pending_incoming.clear();
        self.exit_ctx_xor.clear();
        self.hit_counts.clear();
        match self.pending_pc_map.get_mut() {
            Ok(g) => g.clear(),
            Err(poisoned) => poisoned.into_inner().clear(),
        }
        if let Err(err) = self.arena.code_cache_flush_chained(
            &self.chains,
            slots,
            &self.qsbr,
            self.pc_map.as_ref(),
        ) {
            // Quarantine was already applied by `code_cache_flush_chained`; drop remaining state
            // cleanly without panicking inside `Drop`.
            drop(err);
        }
        let _reclaimed = self.qsbr.try_reclaim();
        if let Some(fallback) = &self.fallback_pc_map {
            fallback.clear();
        }
        drop(self.bp_trampoline.take());
    }
}

/// Parameters passed to [`JitCodeCache::insert_block`].
#[derive(Debug)]
pub struct InsertBlockSpec {
    /// Context- and ISA-qualified cache key.
    pub key: BlockKey,
    /// Execution tier (`Tier1` or `Tier2`).
    pub tier: ExecTier,
    /// Guest byte length covered by the block.
    pub byte_len: u64,
    /// Lowered guest instruction count.
    pub insn_count: u16,
    /// Normalized P-Code op count.
    pub pcode_ops: usize,
    /// Minimum required `regs_ptr` length.
    pub min_regs_bytes: usize,
    /// Minimum required `unique_ptr` length.
    pub min_unique_bytes: usize,
    /// Allocated W^X slab slot.
    pub slot: ExecutableSlabSlot,
    /// Sorted trap-site records for `HostPcMap`.
    pub trap_sites: Vec<TrapSiteRecord>,
    /// Optional patchable entry hook site.
    pub hook_site: Option<PatchableHookSite>,
    /// Patchable direct-branch exits inside `slot`.
    pub chain_exits: Vec<ChainExit>,
    /// Additional `(pc, byte_len)` guest code ranges covered by a multi-block superblock.
    pub extra_ranges: Vec<(u64, u64)>,
}

struct PendingEdge {
    src_key: BlockKey,
    src_slot: ExecutableSlabSlot,
    exit_idx: usize,
    kind: BranchPatchKind,
    patch_offset: usize,
    fallback_rx_addr: usize,
    dst_ck: ChainKey,
    dst_rx: usize,
}
