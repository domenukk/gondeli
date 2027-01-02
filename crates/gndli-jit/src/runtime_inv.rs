//! Breakpoint hook patching, SMC/page invalidation, page-index maintenance, and batched
//! `HostPcMap` publication helpers split from `runtime.rs` to keep every source module strictly
//! under `1,200` LOC.

#![cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use cit::{BatchPcEntry, TrapSiteRecord};
use gndli_core::{FastSet, new_fast_set};

use crate::abi::{BlockKey, GUEST_PAGE_SIZE, JitStats};
use crate::error::JitError;
use crate::runtime::{ChainKey, CompiledBlock, InvalidatedBlocks, JitCodeCache, PendingEdge};
use crate::tiering::ExecTier;

/// Maximum number of buffered incoming direct-branch patches before flushing in a single
/// `patch_branches_batched_with_qsbr` call (amortizes `CPUID`/core-sync barriers across cold boot).
const DEFERRED_LINK_BATCH_MAX: usize = 64;

/// Whether direct `Tier1 <-> Tier2` tail chaining and promotion retargeting are ABI-compatible.
///
/// Unified across BOTH `x86_64` AND `aarch64` (Linux and `aarch64-apple-darwin`) because Tier-1
/// and Tier-2 both export Cranelift's `CallConv::Tail` pinned-GPR calling convention.
pub(crate) const ALLOW_MIXED_TIER_CHAIN: bool = true;

/// Returns the runtime host OS virtual-memory page size queried via `cit` (`sysconf(_SC_PAGESIZE)`
/// on Unix/macOS and `GetSystemInfo` on Windows; e.g. `4 KiB` on x86-64, `16 KiB` on Apple Silicon).
#[inline]
#[must_use]
pub(crate) fn host_page_size() -> usize {
    cit::ffi::page_size()
}

/// Computes a host-page-aligned slab payload capacity that avoids doubling `cit::slab_va_stride`
/// when `slab_bytes` is a power of two.
///
/// `cit` flanks every slab with two OS guard pages (`2 * host_page_bytes`) and rounds
/// `slab_capacity + 2 * host_page_bytes` up to a power of two. Trimming `2 * host_page_bytes`
/// off power-of-two `slab_bytes` (e.g. `256 KiB -> 248 KiB` on `4 KiB` pages, `224 KiB` on
/// `16 KiB` Apple Silicon pages, `128 KiB` on `64 KiB` pages) keeps `slab_stride == slab_bytes`
/// instead of wasting 50% of `arena_bytes`.
#[inline]
#[must_use]
pub(crate) const fn aligned_slab_capacity(
    arena_bytes: usize,
    slab_bytes: usize,
    host_page_bytes: usize,
) -> usize {
    if slab_bytes >= 64 * 1024
        && slab_bytes.is_power_of_two()
        && arena_bytes >= slab_bytes.saturating_mul(2)
        && host_page_bytes > 0
        && host_page_bytes.is_power_of_two()
    {
        let guards = host_page_bytes.saturating_mul(2);
        if guards <= slab_bytes / 2 {
            let trimmed = slab_bytes - guards;
            if trimmed >= host_page_bytes && trimmed.is_multiple_of(host_page_bytes) {
                return trimmed;
            }
        }
    }
    slab_bytes
}

#[derive(Clone, Debug)]
struct FallbackPcSlot {
    end: usize,
    sites: Vec<TrapSiteRecord>,
}

/// Portable host-PC -> [`TrapSiteRecord`] index used when `cit::JitPageArena::create_pc_map()`
/// returns `None` on targets without a contiguous `MAP_FIXED` VA reservation (Apple Silicon
/// `MAP_JIT` and Windows standalone slab pools).
#[derive(Clone, Debug, Default)]
pub(crate) struct FallbackPcMap {
    slots: Arc<Mutex<BTreeMap<usize, FallbackPcSlot>>>,
}

impl FallbackPcMap {
    #[inline]
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Validates and inserts a whole batch atomically (all-or-nothing) while draining `entries`.
    pub(crate) fn insert_batch_drain(
        &self,
        entries: &mut Vec<PendingPcEntry>,
    ) -> Result<(), JitError> {
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(entries.len());
        for entry in entries.iter() {
            if entry.len == 0 {
                entries.clear();
                return Err(JitError::PcMap("slot length must be non-zero".to_string()));
            }
            let Some(end) = entry.rx.checked_add(entry.len) else {
                entries.clear();
                return Err(JitError::PcMap("slot address range overflow".to_string()));
            };
            if let Err(err) = validate_trap_sites(&entry.sites, entry.len) {
                entries.clear();
                return Err(err);
            }
            ranges.push((entry.rx, end));
        }
        ranges.sort_unstable_by_key(|&(start, _)| start);
        for pair in ranges.windows(2) {
            if pair[0].1 > pair[1].0 {
                entries.clear();
                return Err(JitError::PcMap(
                    "overlapping slot ranges in fallback PC-map batch".to_string(),
                ));
            }
        }
        let mut map = match self.slots.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        for &(start, end) in &ranges {
            if let Some((&_prev_start, prev)) = map.range(..=start).next_back()
                && prev.end > start
            {
                entries.clear();
                return Err(JitError::PcMap(
                    "slot overlaps an existing fallback PC-map entry".to_string(),
                ));
            }
            if let Some((&next_start, _next)) = map.range(start..).next()
                && next_start < end
            {
                entries.clear();
                return Err(JitError::PcMap(
                    "slot overlaps a following fallback PC-map entry".to_string(),
                ));
            }
        }
        for entry in entries.drain(..) {
            map.insert(
                entry.rx,
                FallbackPcSlot {
                    end: entry.rx + entry.len,
                    sites: entry.sites,
                },
            );
        }
        Ok(())
    }

    /// Resolves `host_rx_addr` using the same `[start, end)` + `native_end_off` rule as
    /// `cit::HostPcMap::lookup`.
    #[must_use]
    pub(crate) fn lookup(&self, host_rx_addr: usize) -> Option<TrapSiteRecord> {
        let map = match self.slots.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let (&start, slot) = map.range(..=host_rx_addr).next_back()?;
        if host_rx_addr >= slot.end {
            return None;
        }
        let Ok(rel_off) = u32::try_from(host_rx_addr - start) else {
            return None;
        };
        let idx = slot
            .sites
            .partition_point(|site| site.native_end_off <= rel_off);
        slot.sites.get(idx).copied()
    }

    /// Removes the slot starting at `slot_rx_addr`; returns `true` if present.
    pub(crate) fn remove_slot(&self, slot_rx_addr: usize) -> bool {
        let mut map = match self.slots.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        map.remove(&slot_rx_addr).is_some()
    }

    /// Clears all published slot entries (used after a QSBR-synchronized cache flush).
    pub(crate) fn clear(&self) {
        let mut map = match self.slots.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        map.clear();
    }
}

/// Half-open virtual byte span `[start, end)` passed to [`JitCodeCache::invalidate_ranges_in_mode`].
#[derive(Clone, Copy)]
pub(crate) struct VaSpan {
    pub(crate) start: u64,
    pub(crate) end: u64,
}

/// Buffered trap-site metadata awaiting a batched `HostPcMap::insert_batch_with_recovery` swap.
pub(crate) struct PendingPcEntry {
    pub(crate) rx: usize,
    pub(crate) len: usize,
    pub(crate) sites: Vec<TrapSiteRecord>,
}

/// Number of buffered slots before flushing into `HostPcMap` in a single CoW snapshot swap per
/// touched slab (turns per-block `O(N)` snapshot copies into amortized `O(N / 64)`).
pub(crate) const PC_MAP_BATCH_FLUSH: usize = 64;

/// Validates `sites` ascending order and bounds against `slot_len` before buffering.
pub(crate) fn validate_trap_sites(
    sites: &[TrapSiteRecord],
    slot_len: usize,
) -> Result<(), JitError> {
    let mut prev = 0u32;
    let Ok(limit) = u32::try_from(slot_len) else {
        return Err(JitError::PcMap("slot length exceeds u32".to_string()));
    };
    for site in sites {
        if site.native_end_off <= prev || site.native_end_off > limit {
            return Err(JitError::PcMap(format!(
                "trap site native_end_off {} invalid for slot len {slot_len} (prev {prev})",
                site.native_end_off
            )));
        }
        prev = site.native_end_off;
    }
    Ok(())
}

impl JitCodeCache {
    /// Returns `true` when the host W^X staging model (`DualVa` on Linux/Android/FreeBSD/Windows
    /// or per-thread `MAP_JIT` `pthread_jit_write_protect_np` on Apple Silicon) supports live
    /// atomic direct-branch and hook-site patching without ever mapping RWX pages at rest.
    ///
    /// Returns `false` on Intel macOS (`mprotect` W^X) where live direct patching is unavailable
    /// and the runtime falls back cleanly to dispatcher/IBTC execution and invalidation breakpoints.
    #[inline]
    #[must_use]
    pub const fn supports_live_patching() -> bool {
        cfg!(any(
            target_os = "linux",
            target_os = "android",
            target_os = "freebsd",
            target_os = "windows",
            all(target_os = "macos", target_arch = "aarch64")
        ))
    }

    /// Returns `true` when `Tier1 -> Tier2` direct tail-chaining and promotion retargeting are
    /// ABI-compatible on this target (unified `CallConv::Tail` across both `x86_64` and `aarch64`).
    #[inline]
    #[must_use]
    pub const fn allows_mixed_tier_chaining() -> bool {
        ALLOW_MIXED_TIER_CHAIN
    }

    /// Returns `true` when host-PC trap-site indexing is active (either via lock-free
    /// `cit::HostPcMap` on contiguous VA windows or the portable fallback index on standalone slab
    /// pools such as Apple Silicon `MAP_JIT` and Windows).
    #[inline]
    #[must_use]
    pub const fn has_host_pc_map(&self) -> bool {
        self.pc_map.is_some() || self.fallback_pc_map.is_some()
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
        ctx: gndli_sleigh::ContextState,
        spec_digest: &[u8; 32],
    ) -> Option<&CompiledBlock> {
        let key = BlockKey::new(pc, ctx, spec_digest);
        self.blocks.get(&key)
    }

    /// Switches an empty cache into the portable fallback PC-map mode (matching Apple Silicon
    /// `MAP_JIT` / Windows standalone slab pools) for cross-platform unit testing.
    #[cfg(test)]
    pub(crate) fn enable_fallback_pc_map_for_test(&mut self) {
        self.pc_map = None;
        self.fallback_pc_map = Some(FallbackPcMap::new());
    }

    /// Clears the breakpoint hook trampoline to simulate targets without live hook-site patching
    /// (such as Apple Silicon `MAP_JIT`) during unit tests.
    #[cfg(test)]
    pub(crate) fn disable_bp_trampoline_for_test(&mut self) {
        drop(self.bp_trampoline.take());
    }

    /// Removes `rx` immediately from whichever host PC-map backend is active (rollback path).
    pub(crate) fn remove_pc_map_slot_now(&self, rx: usize) {
        if let Some(map) = &self.pc_map {
            let _removed = map.remove_slots(&[rx]);
        } else if let Some(fallback) = &self.fallback_pc_map {
            let _removed = fallback.remove_slot(rx);
        }
    }

    /// Flushes all buffered trap-site entries into `HostPcMap` (or the portable fallback index) in
    /// one batch (at most one CoW snapshot copy per touched slab on `HostPcMap`).
    pub(crate) fn flush_pending_pc_map(&self) -> Result<(), JitError> {
        if !self.has_host_pc_map() {
            return Ok(());
        }
        let mut guard = match self.pending_pc_map.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if guard.is_empty() {
            return Ok(());
        }
        if let Some(map) = &self.pc_map {
            let batch: Vec<BatchPcEntry<'_>> = guard
                .iter()
                .map(|e| BatchPcEntry {
                    slot_rx_addr: e.rx,
                    slot_len: e.len,
                    sites: &e.sites,
                    recovery_sites: &[],
                })
                .collect();
            let res = map.insert_batch_with_recovery(&batch);
            guard.clear();
            res.map_err(|err| JitError::PcMap(err.to_string()))
        } else if let Some(fallback) = &self.fallback_pc_map {
            fallback.insert_batch_drain(&mut guard)
        } else {
            guard.clear();
            Ok(())
        }
    }

    /// Removes `rx` from the pending `HostPcMap` buffer if it has not yet been flushed; returns
    /// `true` when removed (so the caller does not need to schedule `HostPcMap::remove_slots`).
    pub(crate) fn take_pending_pc_map(&self, rx: usize) -> bool {
        let mut guard = match self.pending_pc_map.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(pos) = guard.iter().position(|e| e.rx == rx) {
            let _removed = guard.swap_remove(pos);
            true
        } else {
            false
        }
    }

    /// Ensures the shared unchained exit-stub flush trampoline for `abi` is allocated in the
    /// code-cache arena and returns its raw executable address.
    #[inline]
    pub(crate) fn ensure_pinned_exit_tramp(
        &mut self,
        abi: crate::pinned_abi::PinnedGprAbi,
    ) -> Result<usize, JitError> {
        if let Some(slot) = self.pinned_exit_tramps.get(&abi) {
            return Ok(slot.as_ptr().addr());
        }
        self.bind_current_thread();
        let slot = crate::pinned_abi::build_pinned_exit_trampoline(self.arena(), abi)?;
        let addr = slot.as_ptr().addr();
        self.pinned_exit_tramps.insert(abi, slot);
        Ok(addr)
    }

    /// Resolves whether a soon-to-be-published block `src_key` at `src_tier` may pre-link an
    /// outgoing direct exit straight into its staging RW buffer (zero post-publish branch patch or
    /// core-sync barrier). Returns `Some((dst_key, dst_ck, rx_addr))` with `rx_addr == usize::MAX`
    /// for self-loops targeting `src_key` itself.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub(crate) fn prelink_target_rx(
        &self,
        src_key: BlockKey,
        src_tier: ExecTier,
        src_pinned_abi: crate::pinned_abi::PinnedAbiId,
        target_pc: u64,
        ctx_w0_xor: u32,
    ) -> Option<(BlockKey, ChainKey, usize)> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let _unused = (src_key, src_tier, src_pinned_abi, target_pc, ctx_w0_xor);
            None
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            if !self.enable_chaining || !Self::supports_live_patching() {
                return None;
            }
            let dst_key = src_key.with_pc_and_ctx_w0_xor(target_pc, ctx_w0_xor);
            let cross_ctx = ctx_w0_xor != 0;
            if dst_key == src_key {
                if self.breakpoints.contains(&dst_key.pc) {
                    return None;
                }
                let next_ver = self
                    .blocks
                    .get(&src_key)
                    .map_or(0, |b| b.chain_version.wrapping_add(1));
                return Some((
                    dst_key,
                    ChainKey {
                        block: dst_key,
                        version: next_ver,
                    },
                    usize::MAX,
                ));
            }
            let dst = self.blocks.get(&dst_key)?;
            if dst.pinned_abi == src_pinned_abi
                && (!self.breakpoints.contains(&dst_key.pc) || dst.hook_armed)
                && (dst.tier == src_tier || (ALLOW_MIXED_TIER_CHAIN && dst.tier > src_tier))
                && (!cross_ctx
                    || (src_tier == dst.tier
                        && matches!(src_tier, ExecTier::Tier1 | ExecTier::Tier2)))
            {
                Some((
                    dst_key,
                    ChainKey {
                        block: dst_key,
                        version: dst.chain_version,
                    },
                    dst.rx_addr(),
                ))
            } else {
                None
            }
        }
    }

    /// Registers already-prelinked outgoing exits of `src_key` in `ReverseChainList` (zero live
    /// patching) and queues any unlinked exits into `pending_incoming` (or links them on macOS).
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub(crate) fn finalize_prelinked_outgoing(
        &mut self,
        src_key: BlockKey,
        prelink_targets: &[Option<(BlockKey, ChainKey)>],
        stats: &mut JitStats,
    ) {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let _unused = prelink_targets;
            self.link_outgoing(src_key, stats);
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            if !self.enable_chaining || !Self::supports_live_patching() {
                return;
            }
            let Some(src) = self.blocks.get(&src_key) else {
                return;
            };
            let src_slot = &src.slot;
            let src_rx = src.rx_addr();
            for (exit_idx, exit) in src.chain_exits.iter().enumerate() {
                if let Some(dst_key) = exit.linked_target {
                    if let Some((meta_key, dst_ck)) =
                        prelink_targets.get(exit_idx).copied().flatten()
                        && meta_key == dst_key
                    {
                        if dst_key.ctx_lo != src_key.ctx_lo {
                            self.cross_ctx_targets.insert(dst_key);
                        }
                        self.chains.register_direct_edge(
                            dst_ck,
                            cit::DirectChainEdge {
                                source_slot: src_slot.clone(),
                                patch_offset: exit.patch_offset,
                                kind: exit.kind,
                                fallback_rx_addr: src_rx.wrapping_add(exit.fallback_offset),
                            },
                        );
                        stats.chain_links = stats.chain_links.saturating_add(1);
                    }
                } else {
                    let delta = self
                        .exit_ctx_xor
                        .get(&(src_key, exit_idx))
                        .copied()
                        .unwrap_or(0);
                    let dst_key = src_key.with_pc_and_ctx_w0_xor(exit.target_pc, delta);
                    let list = self.pending_incoming.entry(dst_key).or_default();
                    if !list.contains(&(src_key, exit_idx)) {
                        list.push((src_key, exit_idx));
                    }
                }
            }
        }
    }

    /// Returns `true` when batched incoming direct-branch patches are awaiting publication.
    #[inline]
    #[must_use]
    pub(crate) fn has_deferred_links(&self) -> bool {
        !self.deferred_incoming.is_empty()
    }

    /// Buffers ready incoming exits targeting `dst_key` and flushes in one batched patch once
    /// `DEFERRED_LINK_BATCH_MAX` edges accumulate.
    pub(crate) fn queue_incoming_deferred(&mut self, dst_key: BlockKey, stats: &mut JitStats) {
        if !self.enable_chaining || !Self::supports_live_patching() {
            return;
        }
        let Some(waiters) = self.pending_incoming.remove(&dst_key) else {
            return;
        };
        let Some(dst) = self.blocks.get(&dst_key) else {
            return;
        };
        if self.breakpoints.contains(&dst_key.pc) && !dst.hook_armed {
            return;
        }
        let dst_tier = dst.tier;
        let dst_ck = ChainKey {
            block: dst_key,
            version: dst.chain_version,
        };
        let dst_rx = dst.rx_addr();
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
                || src.pinned_abi != dst.pinned_abi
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
            self.deferred_incoming.push(PendingEdge {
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
        if self.deferred_incoming.len() >= DEFERRED_LINK_BATCH_MAX {
            self.flush_deferred_links(stats);
        }
    }

    /// Publishes all currently buffered incoming direct-branch patches in a single batched call.
    pub(crate) fn flush_deferred_links(&mut self, stats: &mut JitStats) {
        if self.deferred_incoming.is_empty() {
            return;
        }
        self.bind_current_thread();
        let raw = core::mem::take(&mut self.deferred_incoming);
        let mut live = Vec::with_capacity(raw.len());
        for edge in raw {
            let valid = self.blocks.get(&edge.src_key).is_some_and(|src| {
                src.rx_addr() == edge.src_slot.as_ptr().addr()
                    && src
                        .chain_exits
                        .get(edge.exit_idx)
                        .is_some_and(|e| e.linked_target.is_none())
            }) && self.blocks.get(&edge.dst_ck.block).is_some_and(|dst| {
                dst.rx_addr() == edge.dst_rx
                    && dst.chain_version == edge.dst_ck.version
                    && (!self.breakpoints.contains(&edge.dst_ck.block.pc) || dst.hook_armed)
            });
            if valid {
                live.push(edge);
            }
        }
        if !live.is_empty() {
            self.apply_edges(live, stats);
        }
    }

    /// Arms a breakpoint hook site on every compiled block starting at `pc`, and invalidates any
    /// compiled block that covers `pc` strictly in its interior (`block.pc < pc < block.end`).
    ///
    /// # Errors
    /// Returns [`JitError::Chain`] if live hook-site patching or unchaining fails.
    pub fn enable_breakpoint(&mut self, pc: u64, stats: &mut JitStats) -> Result<usize, JitError> {
        self.bind_current_thread();
        self.flush_deferred_links(stats);
        self.breakpoints.insert(pc);
        let page = pc / GUEST_PAGE_SIZE;
        let Some(keys) = self.page_index.get(&page).cloned() else {
            return Ok(0);
        };
        let mut armed = 0usize;
        let mut interior: Vec<BlockKey> = Vec::new();
        for key in keys {
            let Some(block) = self.blocks.get(&key) else {
                continue;
            };
            if block.key.pc == pc {
                let arm_target = match (block.hook_site, &self.bp_trampoline) {
                    (Some(site), Some(tramp)) => {
                        Some((block.slot.clone(), site, tramp.as_ptr().addr()))
                    }
                    _ => None,
                };
                if let Some((slot, site, tramp_rx)) = arm_target {
                    match crate::runtime_macos::patch_enable_hook(self, &slot, site, tramp_rx)? {
                        crate::runtime_macos::HookArmOutcome::Armed => {
                            if let Some(block_mut) = self.blocks.get_mut(&key) {
                                block_mut.hook_armed = true;
                            }
                            armed += 1;
                        }
                        crate::runtime_macos::HookArmOutcome::FallbackToInvalidate => {
                            // Live hook-site patching is unavailable (e.g. out-of-range standalone
                            // MAP_JIT trampoline): invalidate and unchain like Tier-2 so the
                            // dispatcher's `emu.has_breakpoint(pc)` check fires reliably.
                            interior.push(key);
                        }
                    }
                } else {
                    // Block lacks an inline hook site (e.g. Tier-2) or live hook patching is
                    // unavailable on this host; unchain and invalidate so chained predecessors
                    // cannot bypass the breakpoint.
                    interior.push(key);
                }
            } else if block.covers_pc(pc) {
                interior.push(key);
            }
        }
        if !interior.is_empty() {
            let _inv = self.invalidate_keys(&interior, stats)?;
        } else if armed > 0 {
            self.bump_inv_epoch();
        }
        Ok(armed)
    }

    /// Disarms the breakpoint hook site on every compiled block starting at `pc`.
    ///
    /// # Errors
    /// Returns [`JitError::Chain`] if live hook-site patching fails.
    pub fn disable_breakpoint(&mut self, pc: u64) -> Result<usize, JitError> {
        self.bind_current_thread();
        self.breakpoints.remove(&pc);
        let page = pc / GUEST_PAGE_SIZE;
        let Some(keys) = self.page_index.get(&page).cloned() else {
            return Ok(0);
        };
        let mut disarmed = 0usize;
        for key in keys {
            let disarm_target = self.blocks.get(&key).and_then(|block| {
                if block.key.pc == pc && block.hook_armed {
                    block.hook_site.map(|site| (block.slot.clone(), site))
                } else {
                    None
                }
            });
            if let Some((slot, site)) = disarm_target {
                crate::runtime_macos::patch_disable_hook(self, &slot, site)?;
                if let Some(block_mut) = self.blocks.get_mut(&key) {
                    block_mut.hook_armed = false;
                }
                disarmed += 1;
            }
        }
        Ok(disarmed)
    }

    /// Returns `true` if any currently cached block covers bytes on the `4 KiB` page `pfn`.
    #[inline]
    #[must_use]
    pub(crate) fn has_page(&self, pfn: u64) -> bool {
        self.page_index.contains_key(&pfn)
    }

    /// Returns `true` if any cached block in `mmu_mode` covers bytes on the `4 KiB` page `pfn`.
    #[inline]
    #[must_use]
    pub(crate) fn has_page_in_mode(&self, mmu_mode: u8, pfn: u64) -> bool {
        self.page_index
            .get(&pfn)
            .is_some_and(|keys| keys.iter().any(|k| k.mmu_mode == mmu_mode))
    }

    /// Invalidates all cached blocks in `mmu_mode` overlapping any `[start, end)` virtual byte span.
    pub(crate) fn invalidate_ranges_in_mode(
        &mut self,
        mmu_mode: u8,
        ranges: &[VaSpan],
        stats: &mut JitStats,
    ) -> Result<usize, JitError> {
        if ranges.is_empty() || self.blocks.is_empty() {
            return Ok(0);
        }
        let mut affected: FastSet<BlockKey> = new_fast_set();
        for &span in ranges {
            let VaSpan { start, end } = span;
            if end <= start {
                continue;
            }
            let first_page = start / GUEST_PAGE_SIZE;
            let last_page = end.saturating_sub(1) / GUEST_PAGE_SIZE;
            for (_page, keys) in self.page_index.range(first_page..=last_page) {
                for &key in keys {
                    if key.mmu_mode == mmu_mode
                        && let Some(block) = self.blocks.get(&key)
                        && block.overlaps_range(start, end)
                    {
                        affected.insert(key);
                    }
                }
            }
        }
        if affected.is_empty() {
            return Ok(0);
        }
        let mut keys_vec: Vec<BlockKey> = affected.into_iter().collect();
        keys_vec.sort_unstable();
        self.invalidate_keys(&keys_vec, stats)
    }

    /// Invalidates all cached blocks in `mmu_mode` touching any `4 KiB` page in `pfns`.
    pub(crate) fn invalidate_pages_in_mode(
        &mut self,
        mmu_mode: u8,
        pfns: &[u64],
        stats: &mut JitStats,
    ) -> Result<usize, JitError> {
        if pfns.is_empty() || self.blocks.is_empty() {
            return Ok(0);
        }
        let mut affected: FastSet<BlockKey> = new_fast_set();
        for &pfn in pfns {
            if let Some(keys) = self.page_index.get(&pfn) {
                for &key in keys {
                    if key.mmu_mode == mmu_mode {
                        affected.insert(key);
                    }
                }
            }
        }
        if affected.is_empty() {
            return Ok(0);
        }
        let mut keys_vec: Vec<BlockKey> = affected.into_iter().collect();
        keys_vec.sort_unstable();
        self.invalidate_keys(&keys_vec, stats)
    }

    /// Executes the 6-step SMC invalidation protocol for all compiled blocks overlapping
    /// `[start, start + len)` (indexed by guest VA page; under live paging `JitEngine` performs a
    /// full flush on SMC so aliased VAs sharing a physical code page are also invalidated).
    ///
    /// Returns the number of invalidated blocks.
    ///
    /// # Errors
    /// Propagates [`JitError::Chain`] if unchaining fails (slots are safely quarantined).
    pub fn invalidate_range(
        &mut self,
        start: u64,
        len: u64,
        stats: &mut JitStats,
    ) -> Result<usize, JitError> {
        Ok(self.invalidate_range_collecting(start, len, stats)?.0.len())
    }

    /// Invalidates all compiled blocks overlapping `[start, start + len)`, returning the
    /// invalidated entry PCs and the strictly uncovered `(start, len)` guest byte ranges that no
    /// remaining cached block spans.
    pub(crate) fn invalidate_range_collecting(
        &mut self,
        start: u64,
        len: u64,
        stats: &mut JitStats,
    ) -> Result<InvalidatedBlocks, JitError> {
        if len == 0 || self.blocks.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let end = start.saturating_add(len);
        let first_page = start / GUEST_PAGE_SIZE;
        let last_page = end.saturating_sub(1) / GUEST_PAGE_SIZE;
        let mut affected: FastSet<BlockKey> = new_fast_set();
        for (_page, keys) in self.page_index.range(first_page..=last_page) {
            for &key in keys {
                if let Some(block) = self.blocks.get(&key)
                    && block.overlaps_range(start, end)
                {
                    affected.insert(key);
                }
            }
        }
        if affected.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut keys_vec: Vec<BlockKey> = affected.into_iter().collect();
        keys_vec.sort_unstable();
        let mut removed_pcs = Vec::with_capacity(keys_vec.len());
        let mut removed_ranges = Vec::with_capacity(keys_vec.len());
        for key in &keys_vec {
            if let Some(b) = self.blocks.get(key) {
                removed_pcs.push(b.key.pc);
                removed_ranges.push((b.key.pc, b.byte_len));
                removed_ranges.extend_from_slice(&b.extra_ranges);
            }
        }
        let _count = self.invalidate_keys(&keys_vec, stats)?;
        let mut live_ranges = Vec::new();
        let mut live_seen: FastSet<BlockKey> = new_fast_set();
        for &(rs, rl) in &removed_ranges {
            let re = rs.saturating_add(rl.max(1));
            let fp = rs / GUEST_PAGE_SIZE;
            let lp = re.saturating_sub(1) / GUEST_PAGE_SIZE;
            for (_p, keys) in self.page_index.range(fp..=lp) {
                for &k in keys {
                    if live_seen.insert(k)
                        && let Some(b) = self.blocks.get(&k)
                    {
                        live_ranges.push((b.key.pc, b.byte_len));
                        live_ranges.extend_from_slice(&b.extra_ranges);
                    }
                }
            }
        }
        let uncovered = crate::l1::subtract_covered_ranges(&removed_ranges, &live_ranges);
        Ok((removed_pcs, uncovered))
    }

    pub(crate) fn invalidate_keys(
        &mut self,
        keys: &[BlockKey],
        stats: &mut JitStats,
    ) -> Result<usize, JitError> {
        if keys.is_empty() {
            return Ok(0);
        }
        self.bind_current_thread();
        if !self.deferred_incoming.is_empty() {
            let inv_set: FastSet<BlockKey> = keys.iter().copied().collect();
            let old_def = core::mem::take(&mut self.deferred_incoming);
            let mut keep = Vec::with_capacity(old_def.len());
            for edge in old_def {
                let src_dead = inv_set.contains(&edge.src_key);
                let dst_dead = inv_set.contains(&edge.dst_ck.block);
                if src_dead {
                    continue;
                }
                if dst_dead {
                    let list = self.pending_incoming.entry(edge.dst_ck.block).or_default();
                    if !list.contains(&(edge.src_key, edge.exit_idx)) {
                        list.push((edge.src_key, edge.exit_idx));
                    }
                    continue;
                }
                keep.push(edge);
            }
            self.deferred_incoming = keep;
        }
        // Step 2: bump invalidation epoch (both public `epoch` and L1/IBTC `inv_epoch`).
        self.bump_epoch();
        self.bump_inv_epoch();

        let mut chain_keys: Vec<ChainKey> = Vec::with_capacity(keys.len());
        for key in keys {
            if let Some(block) = self.blocks.get(key) {
                chain_keys.push(ChainKey {
                    block: *key,
                    version: block.chain_version,
                });
            }
        }
        if chain_keys.is_empty() {
            return Ok(0);
        }

        // Step 3: unchain all incoming direct & indirect edges before retiring any slot.
        let unchain_res = crate::runtime_macos::unchain_targets_sources(self, &chain_keys);

        let mut removed_blocks: Vec<CompiledBlock> = Vec::with_capacity(keys.len());
        let mut removed_rx: Vec<usize> = Vec::with_capacity(keys.len());
        for key in keys {
            if let Some(block) = self.blocks.remove(key) {
                let rx = block.rx_addr();
                self.remove_block_pages(block.key, block.byte_len, &block.extra_ranges);
                self.remove_pending_from(block.key, &block.chain_exits);
                self.rx_to_key.remove(&rx);
                self.hit_counts.remove(key);
                self.cross_ctx_targets.remove(key);
                let _revoked = self.cpt.revoke_handle(block.cpt_handle);
                removed_rx.push(rx);
                removed_blocks.push(block);
            }
        }
        let count = removed_blocks.len();
        stats.smc_invalidations = stats.smc_invalidations.saturating_add(count as u64);
        stats.active_slots = self.blocks.len();

        // Remove outgoing edges emitted by the invalidated blocks.
        crate::runtime_macos::remove_outgoing_sources(self, &removed_rx);

        match unchain_res {
            Ok(sources) => {
                // Clear `linked_target` strictly on exits targeting an invalidated key so still-live
                // edges to other blocks never get double-registered in `ReverseChainList`.
                let invalidated_set: FastSet<BlockKey> = keys.iter().copied().collect();
                let mut re_pending: Vec<(BlockKey, BlockKey, usize)> = Vec::new();
                for src_rx in sources {
                    if let Some(pred_key) = self.rx_to_key.get(&src_rx).copied()
                        && let Some(pred) = self.blocks.get_mut(&pred_key)
                    {
                        for (exit_idx, exit) in pred.chain_exits.iter_mut().enumerate() {
                            if let Some(target) = exit.linked_target
                                && invalidated_set.contains(&target)
                            {
                                exit.linked_target = None;
                                re_pending.push((target, pred_key, exit_idx));
                            }
                        }
                    }
                }
                for (target, pred_key, exit_idx) in re_pending {
                    let list = self.pending_incoming.entry(target).or_default();
                    if !list.contains(&(pred_key, exit_idx)) {
                        list.push((pred_key, exit_idx));
                    }
                }
                // Steps 4 & 5: defer PC-map removal & retire slots via QSBR, then reclaim if idle.
                for block in removed_blocks {
                    self.retire_slot_and_pc_map(block.slot, block.has_pc_map_entry);
                }
                let _reclaimed = self.qsbr.try_reclaim();
                // Step 6: flush if occupancy crossed high-water mark.
                let _flushed = self.maybe_flush(stats)?;
                Ok(count)
            }
            Err(err) => {
                // Unchain failed: quarantine slots via `runtime_macos::quarantine_unchain_failed_slot`
                // so unpatched incoming direct branches can never UAF into scrubbed memory.
                for block in removed_blocks {
                    let ck = ChainKey {
                        block: block.key,
                        version: block.chain_version,
                    };
                    crate::runtime_macos::quarantine_unchain_failed_slot(self, ck, block.slot);
                }
                Err(err)
            }
        }
    }

    pub(crate) fn add_block_pages(&mut self, key: BlockKey, byte_len: u64, extra: &[(u64, u64)]) {
        self.add_range_to_page_index(key, key.pc, byte_len);
        for &(r_pc, r_len) in extra {
            self.add_range_to_page_index(key, r_pc, r_len);
        }
    }

    pub(crate) fn remove_block_pages(
        &mut self,
        key: BlockKey,
        byte_len: u64,
        extra: &[(u64, u64)],
    ) {
        self.remove_range_from_page_index(key, key.pc, byte_len);
        for &(r_pc, r_len) in extra {
            self.remove_range_from_page_index(key, r_pc, r_len);
        }
    }

    fn add_range_to_page_index(&mut self, key: BlockKey, start: u64, byte_len: u64) {
        let span = byte_len.max(1);
        let end = start.saturating_add(span);
        let first_page = start / GUEST_PAGE_SIZE;
        let last_page = end.saturating_sub(1) / GUEST_PAGE_SIZE;
        for page in first_page..=last_page {
            self.page_index.entry(page).or_default().insert(key);
        }
    }

    fn remove_range_from_page_index(&mut self, key: BlockKey, start: u64, byte_len: u64) {
        let span = byte_len.max(1);
        let end = start.saturating_add(span);
        let first_page = start / GUEST_PAGE_SIZE;
        let last_page = end.saturating_sub(1) / GUEST_PAGE_SIZE;
        for page in first_page..=last_page {
            let empty = if let Some(set) = self.page_index.get_mut(&page) {
                set.remove(&key);
                set.is_empty()
            } else {
                false
            };
            if empty {
                self.page_index.remove(&page);
            }
        }
    }
}
