//! Breakpoint hook patching, SMC/page invalidation, page-index maintenance, and batched
//! `HostPcMap` publication helpers split from `runtime.rs` to keep every source module strictly
//! under `1,200` LOC.

#![cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]

use cit::{BatchPcEntry, TrapSiteRecord, disable_hook_site, enable_hook_site};
use gndli_core::{FastSet, new_fast_set};

use crate::abi::{BlockKey, GUEST_PAGE_SIZE, JitStats};
use crate::error::JitError;
use crate::runtime::{ChainKey, CompiledBlock, InvalidatedBlocks, JitCodeCache};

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
    /// Flushes all buffered trap-site entries into `HostPcMap` via a single
    /// `insert_batch_with_recovery` call (at most one CoW snapshot copy per touched slab).
    pub(crate) fn flush_pending_pc_map(&self) -> Result<(), JitError> {
        let Some(map) = &self.pc_map else {
            return Ok(());
        };
        let mut guard = match self.pending_pc_map.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if guard.is_empty() {
            return Ok(());
        }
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

    /// Arms a breakpoint hook site on every compiled block starting at `pc`, and invalidates any
    /// compiled block that covers `pc` strictly in its interior (`block.pc < pc < block.end`).
    ///
    /// # Errors
    /// Returns [`JitError::Chain`] if live hook-site patching or unchaining fails.
    pub fn enable_breakpoint(&mut self, pc: u64, stats: &mut JitStats) -> Result<usize, JitError> {
        self.bind_current_thread();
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
                if let (Some(site), Some(tramp)) = (block.hook_site, &self.bp_trampoline) {
                    let _out = enable_hook_site(
                        &block.slot,
                        site,
                        tramp.as_ptr().addr(),
                        Some(&self.qsbr),
                    )
                    .map_err(|err| JitError::Chain(err.to_string()))?;
                    armed += 1;
                } else {
                    // Block lacks an inline hook site (e.g. Tier-2); unchain and invalidate so
                    // chained predecessors cannot bypass the breakpoint.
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
            if let Some(block) = self.blocks.get(&key)
                && block.key.pc == pc
                && let Some(site) = block.hook_site
            {
                let _out = disable_hook_site(&block.slot, site, Some(&self.qsbr))
                    .map_err(|err| JitError::Chain(err.to_string()))?;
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
        let unchain_res = self
            .chains
            .unchain_targets_returning_sources_with_qsbr(&chain_keys, Some(&self.qsbr));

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
        let _removed_out = self
            .chains
            .remove_outgoing_edges(&removed_rx, &self.chain_table, &[]);

        match unchain_res {
            Ok((_report, sources)) => {
                // Clear `linked_target` strictly on exits targeting an invalidated key so still-live
                // edges to other blocks never get double-registered in `ReverseChainList`.
                let invalidated_set: FastSet<BlockKey> = keys.iter().copied().collect();
                let mut re_pending: Vec<(BlockKey, BlockKey, usize)> = Vec::new();
                for src_rx in sources.direct_source_addrs {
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
                // Unchain failed: quarantine slots via `unchain_and_retire` / `revoke_handle_only`
                // so unpatched incoming direct branches can never UAF into scrubbed memory.
                for block in removed_blocks {
                    let ck = ChainKey {
                        block: block.key,
                        version: block.chain_version,
                    };
                    let _quar = self.chains.unchain_and_retire(&ck, block.slot, &self.qsbr);
                }
                Err(JitError::Chain(err.to_string()))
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
