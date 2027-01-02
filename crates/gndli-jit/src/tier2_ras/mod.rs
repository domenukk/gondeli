// SPDX-License-Identifier: MIT OR Apache-2.0
//! Fixed-size circular inline Return Address Stack (`RAS`) scoped strictly to [`IbtcDomain`]
//! for zero-hash `CALL -> RETURN` tail-call prediction across Tier-2 (x86-64 + AArch64) and
//! Tier-1 native JIT code.
//!
//! ## Soundness Invariants
//! 1. **Domain isolation**: The 32-entry ring (`512 B`, L1d-resident) is cleared whenever
//!    [`IbtcDomain`] changes (cache epoch, decoder context including ARM `TMode`/`IT`, `MmuMode`,
//!    `intercept_mask`, `callother_epoch`, or ISA `spec_digest`), or whenever shadow mode != `Off`
//!    or chaining is disabled (`ras_ptr = null`).
//! 2. **Zero dangling pointers**: Every per-callsite `sites[site_id]` slot maps a callsite's
//!    return-target [`CompactBlockKey`] to its live native entry address (`0` when absent,
//!    invalidated, or breakpoint-covered). Block invalidation, cache flush, and breakpoint changes
//!    zero affected `sites` slots AND clear the 32-entry ring. Tier promotion (`T1 -> T2`) updates
//!    `sites[site_id]` and rewrites matching entries in the 32-entry ring (or clears them on ABI
//!    mismatch) before the retired slot is freed via QSBR.
//! 3. **Exact verification on return**: Every inline `RETURN` checks BOTH
//!    `ring[top].return_pc == runtime_target_pc` AND `ring[top].entry_ptr != 0` (plus
//!    `IBTC_CTX_W0 == target_ctx_w0` and `new_budget > 0` and `smc == 0`) before tail-calling;
//!    mismatched returns (`setjmp`/`longjmp`, exceptions, tail calls, ROP, or wrap-around depth
//!    `> 32`) fall cleanly into IBTC -> Rust dispatch with zero corruption.

#![cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]

use gndli_core::{ArchId, FastMap, new_fast_map};
use gndli_sleigh::{DecodedInst, IsaInfo, PcodeOp};

use crate::abi::{CompactBlockKey, RAS_ENTRIES, RAS_MASK, RasEntry};
use crate::tier2_ibtc::IbtcDomain;

/// Maximum per-callsite return-target slots allocated per [`JitEngine`] (`4096 * 8 B = 32 KiB`,
/// lazily allocated with a fixed base address so `ras_sites_ptr` never moves while blocks are live).
pub(crate) const RAS_MAX_SITES: usize = 4_096;

/// Architectural classification of a block-terminating instruction for inline RAS push/pop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RasInstKind {
    /// Direct `CALL` instruction pushing its constant `fallthrough_pc` onto the RAS.
    Call { fallthrough_pc: u64 },
    /// Indirect `CALL` instruction (`call *reg`, `blr`, `blx`, `jalr ra, rs1`) pushing `fallthrough_pc`.
    CallInd { fallthrough_pc: u64 },
    /// Architectural `RETURN` instruction (`ret`, `br x30`, `jalr x0, ra`, `bx lr`, `pop {..,pc}`).
    Return,
}

/// Compile-time RAS hint attached to a specific guest instruction PC inside a block or superblock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RasSiteHint {
    /// Direct `CALL` site assigned `site_id` inside [`ReturnAddressStack::sites`].
    Call { fallthrough_pc: u64, site_id: u32 },
    /// Indirect `CALL` site assigned `site_id` inside [`ReturnAddressStack::sites`].
    CallInd { fallthrough_pc: u64, site_id: u32 },
    /// Architectural `RETURN` site that probes the inline RAS before IBTC.
    Return,
}

/// Classifies a single decoded guest instruction as a `CALL`, indirect `CALL`, or `RETURN`.
///
/// Conservative on calls (only emits `Call`/`CallInd` when `delay_slot_bytes == 0` and
/// `next_context == entry_ctx` so delay-slot/mode-changing calls fall cleanly to IBTC).
#[must_use]
pub(crate) fn classify_ras_inst(
    dec: &DecodedInst,
    isa: &IsaInfo,
    entry_ctx: gndli_sleigh::ContextState,
    addr_mask: u64,
) -> Option<RasInstKind> {
    if dec.delay_slot_bytes != 0 || !dec.context_commits.is_empty() {
        return None;
    }
    let fallthrough_pc = dec.fallthrough_addr().offset & addr_mask;
    for op in &dec.ops {
        match op.op {
            PcodeOp::Call => {
                if dec.next_context == entry_ctx {
                    return Some(RasInstKind::Call { fallthrough_pc });
                }
                return None;
            }
            PcodeOp::CallInd => {
                if dec.next_context == entry_ctx {
                    return Some(RasInstKind::CallInd { fallthrough_pc });
                }
                return None;
            }
            PcodeOp::Return => return Some(RasInstKind::Return),
            _ => {}
        }
    }
    // Fallback classification for ISAs/variants where SLEIGH lowers returns as `BranchInd`
    // (e.g. AArch64 `br x30`, RISC-V `jalr x0, ra`, ARM `bx lr` / `pop {..., pc}`).
    let has_branch_ind = dec.ops.iter().any(|op| op.op == PcodeOp::BranchInd);
    if !has_branch_ind {
        return None;
    }
    let mnem = dec.mnemonic.as_str();
    match isa.arch {
        ArchId::Aarch64 => {
            if mnem.eq_ignore_ascii_case("ret") {
                return Some(RasInstKind::Return);
            }
            if mnem.eq_ignore_ascii_case("br")
                && let Some(lr) = isa
                    .registers
                    .by_name("x30")
                    .or_else(|| isa.registers.by_name("lr"))
                && dec.ops.iter().any(|op| {
                    op.op == PcodeOp::BranchInd
                        && op
                            .inputs
                            .first()
                            .is_some_and(|v| v.space == isa.register_space && v.offset == lr.offset)
                })
            {
                return Some(RasInstKind::Return);
            }
        }
        ArchId::Riscv64 | ArchId::Riscv32 => {
            if mnem.eq_ignore_ascii_case("ret") || mnem.eq_ignore_ascii_case("c.jr") {
                if let Some(ra) = isa
                    .registers
                    .by_name("ra")
                    .or_else(|| isa.registers.by_name("x1"))
                    && dec.ops.iter().any(|op| {
                        op.inputs
                            .iter()
                            .any(|v| v.space == isa.register_space && v.offset == ra.offset)
                    })
                {
                    return Some(RasInstKind::Return);
                }
            } else if mnem.eq_ignore_ascii_case("jalr")
                && let Some(ra) = isa
                    .registers
                    .by_name("ra")
                    .or_else(|| isa.registers.by_name("x1"))
                && dec.ops.iter().any(|op| {
                    op.inputs
                        .iter()
                        .any(|v| v.space == isa.register_space && v.offset == ra.offset)
                })
            {
                return Some(RasInstKind::Return);
            }
        }
        ArchId::Arm | ArchId::Thumb => {
            if mnem.eq_ignore_ascii_case("bx")
                || mnem.eq_ignore_ascii_case("pop")
                || mnem.eq_ignore_ascii_case("ldmia")
                || mnem.eq_ignore_ascii_case("ldm")
            {
                return Some(RasInstKind::Return);
            }
        }
        ArchId::X86_64 | ArchId::X86
            if mnem.eq_ignore_ascii_case("ret") || mnem.eq_ignore_ascii_case("retq") =>
        {
            return Some(RasInstKind::Return);
        }
        _ => {}
    }
    None
}

/// Raw pointers and mask handed to `ShadowJitFrame` for one synchronous JIT invocation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RasRawParts {
    pub(crate) ring_ptr: *mut RasEntry,
    pub(crate) sites_ptr: *const usize,
    pub(crate) mask: u32,
    pub(crate) top: u32,
}

/// Owned per-engine inline Return Address Stack (`512 B` ring + lazily allocated `sites` table).
pub(crate) struct ReturnAddressStack {
    ring: Box<[RasEntry; RAS_ENTRIES]>,
    top: u32,
    domain: Option<IbtcDomain>,
    sites_inv_epoch: u64,
    sites: Option<Box<[usize]>>,
    next_site: u32,
    by_target: FastMap<CompactBlockKey, Vec<u32>>,
    by_owner: FastMap<CompactBlockKey, Vec<(CompactBlockKey, u32)>>,
    by_page: FastMap<u64, Vec<(u64, u32)>>,
    /// Recycled callsite ids (detached owners / failed compiles), reused before `next_site`.
    free_sites: Vec<u32>,
}

impl Default for ReturnAddressStack {
    fn default() -> Self {
        Self::new()
    }
}

impl ReturnAddressStack {
    /// Creates an empty [`ReturnAddressStack`] without allocating the `sites` table until the
    /// first compiled callsite registers.
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            ring: Box::new([RasEntry::EMPTY; RAS_ENTRIES]),
            top: 0,
            domain: None,
            sites_inv_epoch: 0,
            sites: None,
            next_site: 0,
            by_target: new_fast_map(),
            by_owner: new_fast_map(),
            by_page: new_fast_map(),
            free_sites: Vec::new(),
        }
    }

    /// Ensures the active execution domain matches `domain`, clearing the 32-entry ring whenever
    /// any domain field changed and re-validating every live `sites` slot against `cache` whenever
    /// `cache.inv_epoch()` advanced (e.g. after an unindexed invalidation or breakpoint removal).
    #[inline]
    pub(crate) fn sync_domain(
        &mut self,
        domain: IbtcDomain,
        cache: &crate::runtime::JitCodeCache,
        active_abi: crate::pinned_abi::PinnedAbiId,
        prefer_t2: bool,
    ) {
        if self.domain.as_ref() == Some(&domain) && self.sites_inv_epoch == domain.cache_epoch {
            return;
        }
        self.sync_domain_slow(domain, cache, active_abi, prefer_t2);
    }

    #[cold]
    #[inline(never)]
    fn sync_domain_slow(
        &mut self,
        domain: IbtcDomain,
        cache: &crate::runtime::JitCodeCache,
        active_abi: crate::pinned_abi::PinnedAbiId,
        prefer_t2: bool,
    ) {
        if self.domain.as_ref() != Some(&domain) {
            self.clear_ring();
            self.domain = Some(domain);
        }
        if self.sites_inv_epoch != domain.cache_epoch {
            self.refresh_sites_from_cache(cache, active_abi, prefer_t2, domain.cache_epoch);
        }
    }

    /// Re-validates every callsite target pointer in `sites` against `cache` (zeroing any target
    /// that was invalidated, breakpoint-covered, or mismatched in `PinnedAbiId`).
    fn refresh_sites_from_cache(
        &mut self,
        cache: &crate::runtime::JitCodeCache,
        active_abi: crate::pinned_abi::PinnedAbiId,
        prefer_t2: bool,
        inv_epoch: u64,
    ) {
        self.clear_ring();
        self.sites_inv_epoch = inv_epoch;
        if self.next_site == 0 {
            return;
        }
        let Some(sites) = &mut self.sites else {
            return;
        };
        let used = (self.next_site as usize).min(sites.len());
        sites[..used].fill(0);
        for (target_key, ids) in &self.by_target {
            let rx = cache
                .get(target_key)
                .filter(|b| {
                    b.pinned_abi == active_abi
                        && (!prefer_t2 || b.tier == crate::tiering::ExecTier::Tier2)
                        && !cache.has_breakpoint(target_key.pc)
                })
                .map_or(0, crate::runtime::CompiledBlock::rx_addr);
            if rx != 0 {
                for &id in ids {
                    if let Some(slot) = sites.get_mut(id as usize) {
                        *slot = rx;
                    }
                }
            }
        }
    }

    /// Advances `sites_inv_epoch` after a precise partial invalidation already zeroed every
    /// affected `sites` slot, avoiding an `O(total_callsites)` rescan on the next JIT entry.
    #[inline]
    pub(crate) fn advance_sites_epoch(&mut self, before_epoch: u64, after_epoch: u64) {
        if self.sites_inv_epoch == before_epoch {
            self.sites_inv_epoch = after_epoch;
        }
    }

    /// Clears all 32 ring entries and resets `top` to `0` (retaining `sites` mappings).
    #[inline]
    pub(crate) fn clear_ring(&mut self) {
        self.ring.fill(RasEntry::EMPTY);
        self.top = 0;
    }

    /// Clears both the 32-entry ring AND all per-callsite `sites` mappings (used on full flush,
    /// MMU reset, or FP/SMC global invalidation when no compiled blocks survive).
    pub(crate) fn clear_all(&mut self) {
        self.clear_ring();
        self.domain = None;
        self.sites_inv_epoch = 0;
        if let Some(sites) = &mut self.sites {
            let used = (self.next_site as usize).min(sites.len());
            sites[..used].fill(0);
        }
        self.next_site = 0;
        self.by_target.clear();
        self.by_owner.clear();
        self.by_page.clear();
        self.free_sites.clear();
    }

    /// Resets RAS state after an arena flush triggered mid-compile while preserving the `site_id`s
    /// already baked into the just-installed `owner_key` block so they can never alias future ids.
    pub(crate) fn reset_after_alloc_flush(
        &mut self,
        owner_key: CompactBlockKey,
        new_sites: &[(CompactBlockKey, u32)],
        cache: &crate::runtime::JitCodeCache,
        active_abi: crate::pinned_abi::PinnedAbiId,
        prefer_t2: bool,
    ) {
        self.clear_all();
        if new_sites.is_empty() {
            return;
        }
        let max_next = new_sites
            .iter()
            .map(|&(_, id)| id.saturating_add(1))
            .max()
            .unwrap_or(0);
        self.next_site = max_next.min(RAS_MAX_SITES as u32);
        let sites = self
            .sites
            .get_or_insert_with(|| vec![0usize; RAS_MAX_SITES].into_boxed_slice());
        for &(target_key, site_id) in new_sites {
            let rx = cache
                .get(&target_key)
                .filter(|b| {
                    b.pinned_abi == active_abi
                        && (!prefer_t2 || b.tier == crate::tiering::ExecTier::Tier2)
                        && !cache.has_breakpoint(target_key.pc)
                })
                .map_or(0, crate::runtime::CompiledBlock::rx_addr);
            if let Some(slot) = sites.get_mut(site_id as usize) {
                *slot = rx;
            }
            self.by_target.entry(target_key).or_default().push(site_id);
            self.by_page
                .entry(target_key.pc >> 12)
                .or_default()
                .push((target_key.pc, site_id));
        }
        self.by_owner.insert(owner_key, new_sites.to_vec());
        self.sites_inv_epoch = cache.inv_epoch();
    }

    /// Allocates a fresh callsite `site_id` inside [`Self::sites`] initialized to
    /// `current_target_rx`, without modifying `by_owner`/`by_target` yet (call
    /// [`Self::commit_owner_sites`] once the compiled block is actually installed).
    ///
    /// Recycled ids are only ever produced by [`Self::detach_owner`] (after the owning block was
    /// replaced and unlinked) or [`Self::release_reserved`] (compile failed before install), so
    /// no live native code can still push a recycled id.
    pub(crate) fn reserve_callsite(&mut self, current_target_rx: usize) -> Option<u32> {
        let site_id = if let Some(id) = self.free_sites.pop() {
            id
        } else if (self.next_site as usize) < RAS_MAX_SITES {
            let id = self.next_site;
            self.next_site += 1;
            id
        } else {
            return None;
        };
        let sites = self
            .sites
            .get_or_insert_with(|| vec![0usize; RAS_MAX_SITES].into_boxed_slice());
        sites[site_id as usize] = current_target_rx;
        Some(site_id)
    }

    /// Returns callsite ids reserved for a block whose compilation or installation failed.
    pub(crate) fn release_reserved(&mut self, reserved: &[(CompactBlockKey, u32)]) {
        for &(_, site_id) in reserved {
            if let Some(slot) = self
                .sites
                .as_mut()
                .and_then(|s| s.get_mut(site_id as usize))
            {
                *slot = 0;
            }
            self.free_sites.push(site_id);
        }
    }

    /// Commits `new_sites` for `owner_key` after `owner_key` is installed, detaching any prior
    /// callsite slots owned by a replaced version of `owner_key`.
    ///
    /// Re-resolves every committed slot against `cache` because evictions between reservation
    /// and install (e.g. `evict_remapped_before_install`) may have retired the reserved target.
    pub(crate) fn commit_owner_sites(
        &mut self,
        owner_key: CompactBlockKey,
        new_sites: Vec<(CompactBlockKey, u32)>,
        cache: &crate::runtime::JitCodeCache,
        active_abi: crate::pinned_abi::PinnedAbiId,
        prefer_t2: bool,
    ) {
        self.detach_owner(owner_key);
        if new_sites.is_empty() {
            return;
        }
        for &(target_key, site_id) in &new_sites {
            let rx = cache
                .get(&target_key)
                .filter(|b| {
                    b.pinned_abi == active_abi
                        && (!prefer_t2 || b.tier == crate::tiering::ExecTier::Tier2)
                        && !cache.has_breakpoint(target_key.pc)
                })
                .map_or(0, crate::runtime::CompiledBlock::rx_addr);
            if let Some(slot) = self
                .sites
                .as_mut()
                .and_then(|s| s.get_mut(site_id as usize))
            {
                *slot = rx;
            }
            self.by_target.entry(target_key).or_default().push(site_id);
            self.by_page
                .entry(target_key.pc >> 12)
                .or_default()
                .push((target_key.pc, site_id));
        }
        self.by_owner.insert(owner_key, new_sites);
    }

    /// Allocates and immediately commits a callsite slot for `owner_key -> return_key`
    /// (convenience helper for tests).
    #[cfg(test)]
    pub(crate) fn alloc_callsite(
        &mut self,
        owner_key: CompactBlockKey,
        return_key: CompactBlockKey,
        current_target_rx: usize,
    ) -> Option<u32> {
        let site_id = self.reserve_callsite(current_target_rx)?;
        self.by_target.entry(return_key).or_default().push(site_id);
        self.by_page
            .entry(return_key.pc >> 12)
            .or_default()
            .push((return_key.pc, site_id));
        self.by_owner
            .entry(owner_key)
            .or_default()
            .push((return_key, site_id));
        Some(site_id)
    }

    /// Updates all callsites waiting on `key` when a block is installed or promoted, and updates
    /// (or clears) any active ring slots referencing `replaced_rx`.
    pub(crate) fn on_block_installed(
        &mut self,
        key: CompactBlockKey,
        new_rx: usize,
        has_breakpoint: bool,
        replaced_rx: Option<usize>,
    ) {
        let effective_rx = if has_breakpoint { 0 } else { new_rx };
        if let Some(sites) = &mut self.sites
            && let Some(ids) = self.by_target.get(&key)
        {
            for &id in ids {
                if let Some(slot) = sites.get_mut(id as usize) {
                    *slot = effective_rx;
                }
            }
        }
        if has_breakpoint {
            self.clear_ring();
        } else if let Some(old_rx) = replaced_rx {
            for entry in self.ring.iter_mut() {
                if entry.entry_ptr == old_rx {
                    if entry.return_pc == key.pc {
                        entry.entry_ptr = effective_rx;
                    } else {
                        *entry = RasEntry::EMPTY;
                    }
                }
            }
        }
    }

    /// Detaches old callsites owned by `owner_key` when `owner_key` is replaced (e.g. `T1 -> T2`
    /// promotion) so retired code cannot keep dead reverse-index entries.
    pub(crate) fn detach_owner(&mut self, owner_key: CompactBlockKey) {
        let Some(owned) = self.by_owner.remove(&owner_key) else {
            return;
        };
        self.free_sites.extend(owned.iter().map(|&(_, id)| id));
        if let Some(sites) = &mut self.sites {
            for &(target_key, site_id) in &owned {
                if let Some(slot) = sites.get_mut(site_id as usize) {
                    *slot = 0;
                }
                if let Some(ids) = self.by_target.get_mut(&target_key) {
                    ids.retain(|&id| id != site_id);
                    if ids.is_empty() {
                        self.by_target.remove(&target_key);
                    }
                }
                let pfn = target_key.pc >> 12;
                if let Some(entries) = self.by_page.get_mut(&pfn) {
                    entries.retain(|&(_, id)| id != site_id);
                    if entries.is_empty() {
                        self.by_page.remove(&pfn);
                    }
                }
            }
        }
    }

    /// Clears the 32-entry ring after a page-granular invalidation. `sites` are deliberately left
    /// for the next [`Self::sync_domain`] full refresh: page invalidations also retire superblocks
    /// keyed on other pages via their `extra_ranges`, so only a cache lookup per target is exact.
    pub(crate) fn on_pages_invalidated(&mut self) {
        self.clear_ring();
    }

    /// Clears all sites targeting any invalidated PC in `removed_pcs` and clears the 32-entry
    /// ring so no invalidated slot address can ever be jumped to.
    pub(crate) fn on_pcs_invalidated(&mut self, removed_pcs: &[u64]) {
        if removed_pcs.is_empty() {
            return;
        }
        self.clear_ring();
        let Some(sites) = &mut self.sites else {
            return;
        };
        for &pc in removed_pcs {
            if let Some(entries) = self.by_page.get(&(pc >> 12)) {
                for &(entry_pc, id) in entries {
                    if entry_pc == pc
                        && let Some(slot) = sites.get_mut(id as usize)
                    {
                        *slot = 0;
                    }
                }
            }
        }
    }

    /// Zeroes all callsite targets matching breakpoint `pc` and clears the 32-entry ring.
    pub(crate) fn on_breakpoint_change(&mut self, bp_pc: u64) {
        self.on_pcs_invalidated(&[bp_pc]);
    }

    /// Writes back the updated circular top index returned from a synchronous JIT invocation.
    #[inline]
    pub(crate) fn set_top(&mut self, top: u32) {
        self.top = top & RAS_MASK;
    }

    /// Returns raw pointers for populating `JitFrameExt` / `ShadowJitFrame` during one synchronous
    /// JIT invocation (null pointers when `sites` has not been allocated or domain is unset).
    #[inline]
    pub(crate) fn raw_parts_mut(&mut self) -> RasRawParts {
        let Some(sites) = &self.sites else {
            return RasRawParts {
                ring_ptr: core::ptr::null_mut(),
                sites_ptr: core::ptr::null(),
                mask: 0,
                top: 0,
            };
        };
        if self.domain.is_none() {
            return RasRawParts {
                ring_ptr: core::ptr::null_mut(),
                sites_ptr: core::ptr::null(),
                mask: 0,
                top: 0,
            };
        }
        RasRawParts {
            ring_ptr: self.ring.as_mut_ptr(),
            sites_ptr: sites.as_ptr(),
            mask: RAS_MASK,
            top: self.top & RAS_MASK,
        }
    }
}

/// Shared code-cache / RAS handles threaded through `collect_*_ras_hints`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
pub(crate) struct RasCollectCtx<'a> {
    pub(crate) cache: &'a crate::runtime::JitCodeCache,
    pub(crate) ras: &'a mut ReturnAddressStack,
    pub(crate) active_abi: crate::pinned_abi::PinnedAbiId,
    /// When `true` (Tier-2 enabled), only Tier-2 return targets seed `sites` so RAS tail-calls
    /// never pin a promotable Tier-1 callee.
    pub(crate) prefer_t2: bool,
}

/// Collects compile-time [`RasSiteHint`]s for all unconditional `CALL`, `CALLIND`, and `RETURN`
/// terminators across `sb`, reserving per-callsite slots in `ras` (committed only after install).
#[cfg(feature = "cranelift")]
pub(crate) fn collect_superblock_ras_hints(
    emu: &mut gndli_emu::Emulator,
    isa: &IsaInfo,
    space: gndli_core::AddressSpaceId,
    owner_key: CompactBlockKey,
    sb: &crate::superblock::SuperBlock,
    rc: RasCollectCtx<'_>,
) -> (FastMap<u64, RasSiteHint>, Vec<(CompactBlockKey, u32)>) {
    let RasCollectCtx {
        cache,
        ras,
        active_abi,
        prefer_t2,
    } = rc;
    use crate::pcode_opt::{OptInstKind, OptOp};

    let mut hints = new_fast_map();
    let mut new_sites = Vec::new();
    for node in &sb.nodes {
        let Some(last) = node.opt.insts.last() else {
            continue;
        };
        let OptInstKind::Ops { ops, .. } = &last.kind else {
            continue;
        };
        let is_uncond_xfer = matches!(
            ops.last(),
            Some(OptOp::Branch { .. } | OptOp::BranchInd { .. } | OptOp::ArmBranchInd { .. })
        ) && !ops.iter().any(|op| matches!(op, OptOp::CBranch { .. }));
        if !is_uncond_xfer || hints.contains_key(&last.pc) {
            continue;
        }
        let Ok(dec) =
            emu.decode_at_shared(gndli_core::Address::new(space, last.pc), node.opt.entry_ctx)
        else {
            continue;
        };
        let Some(kind) = classify_ras_inst(&dec, isa, node.opt.entry_ctx, sb.addr_mask) else {
            continue;
        };
        match kind {
            RasInstKind::Call { fallthrough_pc } | RasInstKind::CallInd { fallthrough_pc } => {
                let ctx_xor = node.opt.entry_ctx.words[0] ^ (owner_key.ctx_lo as u32);
                let ret_key = owner_key.with_pc_and_ctx_w0_xor(fallthrough_pc, ctx_xor);
                let current_rx = cache
                    .get(&ret_key)
                    .filter(|b| {
                        b.pinned_abi == active_abi
                            && (!prefer_t2 || b.tier == crate::tiering::ExecTier::Tier2)
                            && !cache.has_breakpoint(ret_key.pc)
                    })
                    .map_or(0, crate::runtime::CompiledBlock::rx_addr);
                if let Some(site_id) = ras.reserve_callsite(current_rx) {
                    new_sites.push((ret_key, site_id));
                    let hint = match kind {
                        RasInstKind::Call { .. } => RasSiteHint::Call {
                            fallthrough_pc,
                            site_id,
                        },
                        RasInstKind::CallInd { .. } => RasSiteHint::CallInd {
                            fallthrough_pc,
                            site_id,
                        },
                        RasInstKind::Return => RasSiteHint::Return,
                    };
                    hints.insert(last.pc, hint);
                }
            }
            RasInstKind::Return => {
                hints.insert(last.pc, RasSiteHint::Return);
            }
        }
    }
    (hints, new_sites)
}

/// Emits a zero-branch-on-hit inline RAS push before a guest `CALL` or `CALLIND` exit in Tier-2
/// Cranelift IR.
///
/// No-op at runtime whenever `ShadowJitFrame::ras_ptr` is null (shadow mode, breakpoints, ARM IT,
/// or chaining disabled).
#[cfg(feature = "cranelift")]
pub(crate) fn emit_tier2_ras_push(
    b: &mut cranelift_frontend::FunctionBuilder<'_>,
    env: &crate::tier2_emit::LowerEnv,
    fallthrough_pc: u64,
    site_id: u32,
) {
    use cranelift_codegen::ir::condcodes::IntCC;
    use cranelift_codegen::ir::{InstBuilder, types};

    use crate::abi::{ras_off, shadow_frame_off};

    let ras_ptr = b.ins().load(
        env.ptr_ty,
        env.flags.vm_ro,
        env.ctx_ptr,
        shadow_frame_off::RAS_PTR as i32,
    );
    let is_null = b.ins().icmp_imm_s(IntCC::Equal, ras_ptr, 0);
    let push_blk = b.create_block();
    let done_blk = b.create_block();
    {
        let ctx_chk_blk = b.create_block();
        b.ins().brif(is_null, done_blk, &[], ctx_chk_blk, &[]);
        b.switch_to_block(ctx_chk_blk);
        let cur_ibtc_ctx = b.ins().load(
            types::I32,
            env.flags.vm_ro,
            env.ctx_ptr,
            shadow_frame_off::IBTC_CTX_W0 as i32,
        );
        let ctx_ok = b
            .ins()
            .icmp_imm_s(IntCC::Equal, cur_ibtc_ctx, i64::from(env.entry_ctx_w0));
        b.ins().brif(ctx_ok, push_blk, &[], done_blk, &[]);
    }

    b.switch_to_block(push_blk);
    let sites_ptr = b.ins().load(
        env.ptr_ty,
        env.flags.vm_ro,
        env.ctx_ptr,
        shadow_frame_off::RAS_SITES_PTR as i32,
    );
    let site_byte_off = (site_id as usize).saturating_mul(core::mem::size_of::<usize>()) as i32;
    let entry_ptr = b
        .ins()
        .load(env.ptr_ty, env.flags.tlb, sites_ptr, site_byte_off);
    let old_top = b.ins().load(
        types::I32,
        env.flags.vm,
        env.ctx_ptr,
        shadow_frame_off::RAS_TOP as i32,
    );
    let inc = b.ins().iadd_imm_s(old_top, 1);
    let new_top = b.ins().band_imm_s(inc, i64::from(RAS_MASK));
    b.ins().store(
        env.flags.vm,
        new_top,
        env.ctx_ptr,
        shadow_frame_off::RAS_TOP as i32,
    );
    let top_ext = if env.ptr_ty == types::I64 {
        b.ins().uextend(types::I64, new_top)
    } else {
        new_top
    };
    let slot_off = b.ins().ishl_imm_s(top_ext, i64::from(ras_off::ENTRY_SHIFT));
    let slot_ptr = b.ins().iadd(ras_ptr, slot_off);
    let ret_pc = b.ins().iconst(types::I64, fallthrough_pc as i64);
    b.ins()
        .store(env.flags.tlb, ret_pc, slot_ptr, ras_off::RETURN_PC as i32);
    b.ins().store(
        env.flags.tlb,
        entry_ptr,
        slot_ptr,
        ras_off::ENTRY_PTR as i32,
    );
    b.ins().jump(done_blk, &[]);

    b.switch_to_block(done_blk);
}

/// Emits an inline RAS pop + compare + direct `CallConv::Tail` jump on guest `RETURN` in Tier-2.
///
/// Expects `IBTC_CTX_W0 == next_ctx_w0`, `new_budget > 0`, and `smc == 0` to already be verified
/// by the caller, and non-ABI pinned buckets to already be flushed. On RAS hit (`slot.return_pc ==
/// pc_val && slot.entry_ptr != 0`), decrements `ras_top` and tail-calls directly with `tail_args`;
/// on miss, jumps cleanly to `ibtc_blk` without corrupting execution.
#[cfg(feature = "cranelift")]
pub(crate) fn emit_tier2_ras_probe(
    b: &mut cranelift_frontend::FunctionBuilder<'_>,
    env: &crate::tier2_emit::LowerEnv,
    tail_sig: cranelift_codegen::ir::SigRef,
    pc_val: cranelift_codegen::ir::Value,
    tail_args: &[cranelift_codegen::ir::Value],
    ibtc_blk: cranelift_codegen::ir::Block,
) {
    use cranelift_codegen::ir::condcodes::IntCC;
    use cranelift_codegen::ir::{InstBuilder, types};

    use crate::abi::{ras_off, shadow_frame_off};

    let ras_ptr = b.ins().load(
        env.ptr_ty,
        env.flags.vm_ro,
        env.ctx_ptr,
        shadow_frame_off::RAS_PTR as i32,
    );
    let is_null = b.ins().icmp_imm_s(IntCC::Equal, ras_ptr, 0);
    let check_blk = b.create_block();
    b.ins().brif(is_null, ibtc_blk, &[], check_blk, &[]);

    b.switch_to_block(check_blk);
    let top = b.ins().load(
        types::I32,
        env.flags.vm,
        env.ctx_ptr,
        shadow_frame_off::RAS_TOP as i32,
    );
    let top_ext = if env.ptr_ty == types::I64 {
        b.ins().uextend(types::I64, top)
    } else {
        top
    };
    let slot_off = b.ins().ishl_imm_s(top_ext, i64::from(ras_off::ENTRY_SHIFT));
    let slot_ptr = b.ins().iadd(ras_ptr, slot_off);
    let pred_pc = b.ins().load(
        types::I64,
        env.flags.tlb,
        slot_ptr,
        ras_off::RETURN_PC as i32,
    );
    let pc_match = b.ins().icmp(IntCC::Equal, pred_pc, pc_val);
    let match_blk = b.create_block();
    b.ins().brif(pc_match, match_blk, &[], ibtc_blk, &[]);

    b.switch_to_block(match_blk);
    // Return PC matched: pop `ras_top` (even if `entry_ptr == 0` during warmup so outer call frames
    // remain aligned) and tail-call directly when `entry_ptr != 0`.
    let dec = b.ins().iadd_imm_s(top, -1);
    let next_top = b.ins().band_imm_s(dec, i64::from(RAS_MASK));
    b.ins().store(
        env.flags.vm,
        next_top,
        env.ctx_ptr,
        shadow_frame_off::RAS_TOP as i32,
    );
    let entry_ptr = b.ins().load(
        env.ptr_ty,
        env.flags.tlb,
        slot_ptr,
        ras_off::ENTRY_PTR as i32,
    );
    let entry_zero = b.ins().icmp_imm_s(IntCC::Equal, entry_ptr, 0);
    let call_blk = b.create_block();
    b.ins().brif(entry_zero, ibtc_blk, &[], call_blk, &[]);

    b.switch_to_block(call_blk);
    b.ins().return_call_indirect(tail_sig, entry_ptr, tail_args);
}

/// Collects compile-time [`RasSiteHint`]s for the trailing unconditional `CALL`, `CALLIND`, or
/// `RETURN` terminator of a single Tier-1 [`crate::pcode_opt::OptBlock`].
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) fn collect_opt_block_ras_hints(
    emu: &mut gndli_emu::Emulator,
    isa: &IsaInfo,
    space: gndli_core::AddressSpaceId,
    owner_key: CompactBlockKey,
    opt: &crate::pcode_opt::OptBlock,
    rc: RasCollectCtx<'_>,
) -> (FastMap<u64, RasSiteHint>, Vec<(CompactBlockKey, u32)>) {
    let RasCollectCtx {
        cache,
        ras,
        active_abi,
        prefer_t2,
    } = rc;
    use crate::pcode_opt::{OptInstKind, OptOp};

    let mut hints = new_fast_map();
    let mut new_sites = Vec::new();
    let Some(last) = opt.insts.last() else {
        return (hints, new_sites);
    };
    let OptInstKind::Ops { ops, .. } = &last.kind else {
        return (hints, new_sites);
    };
    let is_uncond_xfer = matches!(
        ops.last(),
        Some(OptOp::Branch { .. } | OptOp::BranchInd { .. } | OptOp::ArmBranchInd { .. })
    ) && !ops.iter().any(|op| matches!(op, OptOp::CBranch { .. }));
    if !is_uncond_xfer {
        return (hints, new_sites);
    }
    let Ok(dec) = emu.decode_at_shared(gndli_core::Address::new(space, last.pc), opt.entry_ctx)
    else {
        return (hints, new_sites);
    };
    let Some(kind) = classify_ras_inst(&dec, isa, opt.entry_ctx, opt.addr_mask) else {
        return (hints, new_sites);
    };
    match kind {
        RasInstKind::Call { fallthrough_pc } | RasInstKind::CallInd { fallthrough_pc } => {
            let ctx_xor = opt.entry_ctx.words[0] ^ (owner_key.ctx_lo as u32);
            let ret_key = owner_key.with_pc_and_ctx_w0_xor(fallthrough_pc, ctx_xor);
            let current_rx = cache
                .get(&ret_key)
                .filter(|b| {
                    b.pinned_abi == active_abi
                        && (!prefer_t2 || b.tier == crate::tiering::ExecTier::Tier2)
                        && !cache.has_breakpoint(ret_key.pc)
                })
                .map_or(0, crate::runtime::CompiledBlock::rx_addr);
            if let Some(site_id) = ras.reserve_callsite(current_rx) {
                new_sites.push((ret_key, site_id));
                let hint = match kind {
                    RasInstKind::Call { .. } => RasSiteHint::Call {
                        fallthrough_pc,
                        site_id,
                    },
                    RasInstKind::CallInd { .. } => RasSiteHint::CallInd {
                        fallthrough_pc,
                        site_id,
                    },
                    RasInstKind::Return => RasSiteHint::Return,
                };
                hints.insert(last.pc, hint);
            }
        }
        RasInstKind::Return => {
            hints.insert(last.pc, RasSiteHint::Return);
        }
    }
    (hints, new_sites)
}

/// Emits an inline RAS push before a Tier-1 `x86_64` `CALL` or `CALLIND` exit.
///
/// Uses `Rdx, Rcx, R8, R9` as scratch; preserves `Rax`, `R12..R15`, `Rbx`.
#[cfg(target_arch = "x86_64")]
pub(crate) fn emit_tier1_x86_ras_push(
    asm: &mut crate::x86_asm::X64Asm,
    fallthrough_pc: u64,
    site_id: u32,
    check_ctx_w0: Option<u32>,
) {
    use crate::abi::{ras_off, shadow_frame_off};
    use crate::x86_asm::{Cc, Reg};

    let done_lbl = asm.new_label();
    asm.load_u(Reg::Rdx, Reg::R12, shadow_frame_off::RAS_PTR as i32, 8);
    asm.test_rr(Reg::Rdx, Reg::Rdx);
    asm.jcc(Cc::E, done_lbl);
    if let Some(want_ctx) = check_ctx_w0 {
        asm.cmp_m32_imm(
            Reg::R12,
            shadow_frame_off::IBTC_CTX_W0 as i32,
            want_ctx as i32,
        );
        asm.jcc(Cc::Ne, done_lbl);
    }
    asm.load_u(Reg::R8, Reg::R12, shadow_frame_off::RAS_SITES_PTR as i32, 8);
    let site_off = (site_id as usize).saturating_mul(core::mem::size_of::<usize>()) as i32;
    asm.load_u(Reg::R8, Reg::R8, site_off, 8);
    asm.load_u(Reg::Rcx, Reg::R12, shadow_frame_off::RAS_TOP as i32, 4);
    asm.add_ri(Reg::Rcx, 1);
    asm.and_ri(Reg::Rcx, RAS_MASK as i32);
    asm.store_u(Reg::R12, shadow_frame_off::RAS_TOP as i32, Reg::Rcx, 4);
    asm.shl_imm(Reg::Rcx, ras_off::ENTRY_SHIFT);
    asm.add_rr(Reg::Rdx, Reg::Rcx);
    asm.mov_ri64(Reg::R9, fallthrough_pc);
    asm.store_u(Reg::Rdx, ras_off::RETURN_PC as i32, Reg::R9, 8);
    asm.store_u(Reg::Rdx, ras_off::ENTRY_PTR as i32, Reg::R8, 8);
    asm.bind(done_lbl);
}

/// Emits an inline RAS probe + `CallConv::Tail` jump on Tier-1 `x86_64` `RETURN` (before IBTC).
///
/// Expects `Rax` to hold masked target PC and `SMC == 0`, `ICOUNT_BUDGET > 0`, `IBTC_CTX_W0`
/// already checked. Falls through to `ibtc_lbl` on miss.
#[cfg(target_arch = "x86_64")]
pub(crate) fn emit_tier1_x86_ras_probe(
    asm: &mut crate::x86_asm::X64Asm,
    pinned_abi: crate::pinned_abi::PinnedGprAbi,
    pin_offs: [i32; 3],
    ibtc_lbl: crate::x86_asm::Label,
) {
    use crate::abi::{ras_off, shadow_frame_off};
    use crate::x86_asm::{Cc, Reg};

    asm.load_u(Reg::Rdx, Reg::R12, shadow_frame_off::RAS_PTR as i32, 8);
    asm.test_rr(Reg::Rdx, Reg::Rdx);
    asm.jcc(Cc::E, ibtc_lbl);
    asm.load_u(Reg::Rcx, Reg::R12, shadow_frame_off::RAS_TOP as i32, 4);
    asm.mov_rr(Reg::R8, Reg::Rcx);
    asm.shl_imm(Reg::R8, ras_off::ENTRY_SHIFT);
    asm.add_rr(Reg::R8, Reg::Rdx);
    asm.cmp_m64_r(Reg::R8, ras_off::RETURN_PC as i32, Reg::Rax);
    asm.jcc(Cc::Ne, ibtc_lbl);
    asm.sub_ri(Reg::Rcx, 1);
    asm.and_ri(Reg::Rcx, RAS_MASK as i32);
    asm.store_u(Reg::R12, shadow_frame_off::RAS_TOP as i32, Reg::Rcx, 4);
    asm.load_u(Reg::R10, Reg::R8, ras_off::ENTRY_PTR as i32, 8);
    asm.test_rr(Reg::R10, Reg::R10);
    asm.jcc(Cc::E, ibtc_lbl);
    crate::pinned_abi::emit_x86_pinned_tail_args(asm, pinned_abi, pin_offs);
    crate::tier1_x86::emit_epilogue_pops(asm);
    asm.jmp_r(Reg::R10);
}

/// Emits an inline RAS push before a Tier-1 `aarch64` `CALL` or `CALLIND` exit.
///
/// Uses `SCR_A..SCR_E` (`X9..X13`) as scratch; preserves `X1` (`pc_reg`) and `X19..X28`.
pub(crate) fn emit_tier1_a64_ras_push(
    asm: &mut crate::a64_asm::A64Asm,
    fallthrough_pc: u64,
    site_id: u32,
    check_ctx_w0: Option<u32>,
) {
    use crate::a64_asm::{Cond, MemWidth};
    use crate::abi::{ras_off, shadow_frame_off};
    use crate::tier1_a64::{
        REG_CTX, SCR_A, SCR_B, SCR_C, SCR_D, SCR_E, emit_cmp_u64, emit_load_off,
    };

    let done_lbl = asm.new_label();
    asm.ldr_u(
        SCR_A,
        REG_CTX,
        shadow_frame_off::RAS_PTR as u32,
        MemWidth::B8,
    );
    asm.cbz(SCR_A, done_lbl);
    if let Some(want_ctx) = check_ctx_w0 {
        asm.ldr_u(
            SCR_B,
            REG_CTX,
            shadow_frame_off::IBTC_CTX_W0 as u32,
            MemWidth::B4,
        );
        emit_cmp_u64(asm, SCR_B, u64::from(want_ctx), SCR_C);
        asm.b_cond(Cond::Ne, done_lbl);
    }
    asm.ldr_u(
        SCR_B,
        REG_CTX,
        shadow_frame_off::RAS_SITES_PTR as u32,
        MemWidth::B8,
    );
    let site_off = (site_id as usize).saturating_mul(core::mem::size_of::<usize>()) as u32;
    emit_load_off(asm, SCR_C, SCR_B, site_off, MemWidth::B8);
    asm.ldr_u(
        SCR_D,
        REG_CTX,
        shadow_frame_off::RAS_TOP as u32,
        MemWidth::B4,
    );
    asm.add_imm(SCR_D, SCR_D, 1, false);
    if !asm.try_and_imm(SCR_D, SCR_D, u64::from(RAS_MASK)) {
        asm.mov_imm64(SCR_E, u64::from(RAS_MASK));
        asm.and(SCR_D, SCR_D, SCR_E);
    }
    asm.str_u(
        SCR_D,
        REG_CTX,
        shadow_frame_off::RAS_TOP as u32,
        MemWidth::B4,
    );
    asm.lsl_imm(SCR_D, SCR_D, ras_off::ENTRY_SHIFT);
    asm.add(SCR_A, SCR_A, SCR_D);
    asm.mov_imm64(SCR_E, fallthrough_pc);
    asm.stp(SCR_E, SCR_C, SCR_A, 0);
    asm.bind(done_lbl);
}

/// Emits an inline RAS probe + `CallConv::Tail` jump on Tier-1 `aarch64` `RETURN` (before IBTC).
pub(crate) fn emit_tier1_a64_ras_probe(
    asm: &mut crate::a64_asm::A64Asm,
    pc_reg: crate::a64_asm::Reg64,
    pin: crate::pinned_abi::A64PinCtx,
    frame_bytes: i32,
    ibtc_lbl: crate::a64_asm::Label,
) {
    use crate::a64_asm::{Cond, MemWidth, Reg64};
    use crate::abi::{ras_off, shadow_frame_off};
    use crate::tier1_a64::{REG_CTX, SCR_A, SCR_B, SCR_C, SCR_D, SCR_E, emit_restore_frame};

    asm.ldr_u(
        SCR_A,
        REG_CTX,
        shadow_frame_off::RAS_PTR as u32,
        MemWidth::B8,
    );
    asm.cbz(SCR_A, ibtc_lbl);
    asm.ldr_u(
        SCR_B,
        REG_CTX,
        shadow_frame_off::RAS_TOP as u32,
        MemWidth::B4,
    );
    asm.lsl_imm(SCR_C, SCR_B, ras_off::ENTRY_SHIFT);
    asm.add(SCR_A, SCR_A, SCR_C);
    asm.ldp(SCR_D, Reg64::X16, SCR_A, 0);
    asm.cmp(SCR_D, pc_reg);
    asm.b_cond(Cond::Ne, ibtc_lbl);
    asm.sub_imm(SCR_B, SCR_B, 1, false);
    if !asm.try_and_imm(SCR_B, SCR_B, u64::from(RAS_MASK)) {
        asm.mov_imm64(SCR_E, u64::from(RAS_MASK));
        asm.and(SCR_B, SCR_B, SCR_E);
    }
    asm.str_u(
        SCR_B,
        REG_CTX,
        shadow_frame_off::RAS_TOP as u32,
        MemWidth::B4,
    );
    asm.cbz(Reg64::X16, ibtc_lbl);
    crate::pinned_abi::emit_a64_flush_extra_only(asm, pin);
    asm.mov(Reg64::X2, REG_CTX);
    if pin.abi.is_active() {
        let arg_regs = [Reg64::X3, Reg64::X4, Reg64::X5, Reg64::X6, Reg64::X7];
        for (i, &dst) in arg_regs.iter().enumerate() {
            asm.mov(dst, crate::pinned_abi::A64_PIN_REGS[i]);
        }
    }
    emit_restore_frame(asm, frame_bytes, pin.abi.is_active());
    asm.br(Reg64::X16);
}

#[cfg(test)]
mod tests;
