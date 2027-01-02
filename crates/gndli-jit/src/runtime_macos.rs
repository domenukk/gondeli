// SPDX-License-Identifier: MIT OR Apache-2.0
//! Apple Silicon (`aarch64-apple-darwin`) `MAP_JIT` live branch chaining and breakpoint hook
//! patching with RAII `pthread_jit_write_protect_np` guards, `±128 MiB` `B`/`BL imm26` range
//! validation, atomic 32-bit instruction updates, and `sys_icache_invalidate`.
//!
//! `cit` 0.1.0 rejects `DualVa` live patching on single-VA `MAP_JIT` slabs (`rx_ptr == rw_ptr`).
//! This module provides an isolated, panic-safe reverse-chain registry (`MacOsChainRegistry`) and
//! hook-site patcher so Apple Silicon enjoys zero-RWX direct `B imm26` chaining and live `BL imm26`
//! breakpoints while gracefully skipping out-of-range (`> ±128 MiB`) standalone slab pairs.

#![cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use core::ffi::c_void;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use core::marker::PhantomData;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use core::sync::atomic::{AtomicU32, Ordering};

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use cit::BranchPatchKind;
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
use cit::HookSiteKind;
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
use cit::{
    AllocError, ChainError, DirectChainEdge, PendingBranchPatch, RelocError, disable_hook_site,
    enable_hook_site, patch_branches_batched_with_qsbr,
};
use cit::{ExecutableSlabSlot, PatchableHookSite, QsbrDomain};
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
use gndli_core::{FastMap, new_fast_map};

use crate::abi::JitStats;
use crate::error::JitError;
use crate::runtime::{ChainKey, JitCodeCache, PendingEdge};

/// Canonical AArch64 `NOP` encoding (`0xD503_201F`).
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
pub(crate) const AARCH64_NOP_WORD: u32 = 0xD503_201F;

/// AArch64 unconditional branch `B imm26` base opcode.
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
const AARCH64_B_OPCODE: u32 = 0x1400_0000;

/// AArch64 branch-with-link `BL imm26` base opcode.
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
const AARCH64_BL_OPCODE: u32 = 0x9400_0000;

/// Minimum signed byte displacement representable by AArch64 `B`/`BL imm26` (`-128 MiB`).
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
pub(crate) const AARCH64_IMM26_MIN: i64 = -(1i64 << 27);

/// Maximum signed byte displacement representable by AArch64 `B`/`BL imm26` (`+128 MiB - 4`).
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
pub(crate) const AARCH64_IMM26_MAX: i64 = (1i64 << 27) - 4;

/// Returns `true` when `patch_rx` and `target_rx` are 4-byte aligned and `target_rx - patch_rx`
/// lies within AArch64 `B`/`BL imm26` reach (`[-128 MiB, +128 MiB - 4]`).
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
#[inline]
#[must_use]
pub(crate) const fn is_within_a64_imm26(patch_rx: usize, target_rx: usize) -> bool {
    if (patch_rx & 3) != 0 || (target_rx & 3) != 0 {
        return false;
    }
    let delta = (target_rx as i128) - (patch_rx as i128);
    (delta & 3) == 0 && delta >= (AARCH64_IMM26_MIN as i128) && delta <= (AARCH64_IMM26_MAX as i128)
}

/// Encodes an AArch64 `B imm26` word branching from `patch_rx` to `target_rx`, returning `None`
/// if misaligned or outside `±128 MiB`.
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
#[inline]
#[must_use]
pub(crate) const fn encode_a64_b_imm26(patch_rx: usize, target_rx: usize) -> Option<u32> {
    if !is_within_a64_imm26(patch_rx, target_rx) {
        return None;
    }
    let delta = ((target_rx as i128) - (patch_rx as i128)) as i64;
    let imm26 = ((delta >> 2) as u32) & 0x03FF_FFFF;
    Some(AARCH64_B_OPCODE | imm26)
}

/// Encodes an AArch64 `BL imm26` word calling `target_rx` from `patch_rx`, returning `None` if
/// misaligned or outside `±128 MiB`.
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
#[inline]
#[must_use]
pub(crate) const fn encode_a64_bl_imm26(patch_rx: usize, target_rx: usize) -> Option<u32> {
    if !is_within_a64_imm26(patch_rx, target_rx) {
        return None;
    }
    let delta = ((target_rx as i128) - (patch_rx as i128)) as i64;
    let imm26 = ((delta >> 2) as u32) & 0x03FF_FFFF;
    Some(AARCH64_BL_OPCODE | imm26)
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
unsafe extern "C" {
    fn pthread_jit_write_protect_np(enabled: i32);
    fn sys_icache_invalidate(start: *mut c_void, len: usize);
}

/// Panic-safe RAII guard switching the calling thread's Apple Silicon `MAP_JIT` APRR/SPRR
/// permission from execute-only (`1`) to write-only (`0`) and unconditionally restoring
/// execute-only (`1`) on `Drop`, preserving `0` RWX pages at rest.
///
/// `!Send + !Sync` because `pthread_jit_write_protect_np` is strictly per-thread state.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) struct MapJitWriteGuard {
    _not_send_sync: PhantomData<*mut ()>,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
impl MapJitWriteGuard {
    /// Temporarily disables JIT write-protection on the calling thread (`RW`, non-executable)
    /// until the returned guard is dropped.
    #[inline]
    pub(crate) fn enter() -> Self {
        // SAFETY: `pthread_jit_write_protect_np(0)` is Apple's documented per-thread API for
        // switching `MAP_JIT` pages from RX to RW (never RWX); `Drop` unconditionally restores
        // `pthread_jit_write_protect_np(1)` even across panics.
        unsafe {
            pthread_jit_write_protect_np(0);
        }
        Self {
            _not_send_sync: PhantomData,
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
impl Drop for MapJitWriteGuard {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: Restores the calling thread's `MAP_JIT` permission back to RX (non-writable).
        unsafe {
            pthread_jit_write_protect_np(1);
        }
    }
}

/// Patch descriptor carrying a validated pointer to a 4-byte aligned instruction word inside a
/// live `MAP_JIT` slot together with the new little-endian AArch64 instruction encoding.
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WordPatch {
    pub(crate) ptr: *mut u32,
    pub(crate) word: u32,
}

/// Abstraction over atomic 32-bit instruction patching + icache invalidation (real Apple Silicon
/// `MAP_JIT` backend on `aarch64-apple-darwin`, mock recorder in cross-platform unit tests).
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
pub(crate) trait A64WordPatcher {
    /// Atomically applies all validated `(ptr, word)` patches under a single W^X toggle and
    /// invalidates the instruction cache for every patched address.
    fn patch_words(&mut self, patches: &[WordPatch]) -> Result<(), JitError>;
}

/// Real Apple Silicon `MAP_JIT` word patcher using [`MapJitWriteGuard`], `AtomicU32` Release
/// stores, and `sys_icache_invalidate`.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[derive(Debug, Default)]
pub(crate) struct MapJitPatcher;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
impl A64WordPatcher for MapJitPatcher {
    fn patch_words(&mut self, patches: &[WordPatch]) -> Result<(), JitError> {
        if patches.is_empty() {
            return Ok(());
        }
        for p in patches {
            if p.ptr.is_null() || (p.ptr.addr() & 3) != 0 {
                return Err(JitError::Chain(
                    "MAP_JIT patch target pointer null or misaligned".to_string(),
                ));
            }
        }
        {
            let _guard = MapJitWriteGuard::enter();
            for p in patches {
                // SAFETY: Every `p.ptr` originates from a live `ExecutableSlabSlot`'s `MAP_JIT`
                // mapping, is validated non-null and 4-byte aligned above, and `_guard` holds
                // per-thread RW access via `pthread_jit_write_protect_np(0)`.
                unsafe {
                    AtomicU32::from_ptr(p.ptr).store(p.word.to_le(), Ordering::Release);
                }
            }
        }
        // `_guard` dropped: `pthread_jit_write_protect_np(1)` restored strict RX before icache
        // invalidation so zero pages are writable+executable at rest.
        for p in patches {
            // SAFETY: `p.ptr` points to a 4-byte instruction inside a live `MAP_JIT` slab.
            unsafe {
                sys_icache_invalidate(p.ptr.cast::<c_void>(), 4);
            }
        }
        Ok(())
    }
}

/// Raw `B imm26` patch-word address inside a live `MAP_JIT` slot, kept `Send`/`Sync` so
/// `JitCodeCache` (and thus `JitEngine`) stays movable across threads on macOS.
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PatchPtr(pub(crate) *mut u32);

// SAFETY: `PatchPtr` is only dereferenced by `A64WordPatcher` while the owning
// `MacOsDirectEdge::_source_handle` keeps the slot mapped and while `JitCodeCache` is exclusively
// borrowed (`&mut`), so moving or sharing the address value itself across threads is sound.
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
unsafe impl Send for PatchPtr {}
// SAFETY: see `Send` above; `&PatchPtr` only exposes the copyable address value.
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
unsafe impl Sync for PatchPtr {}

#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
impl PatchPtr {
    /// Returns the numeric address of the patch word.
    #[inline]
    pub(crate) fn addr(self) -> usize {
        self.0.addr()
    }
}

/// One registered incoming direct branch edge tracked by [`MacOsChainRegistry`].
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
#[derive(Clone, Debug)]
pub(crate) struct MacOsDirectEdge<H> {
    /// Owning handle keeping the source slab mapped until the edge is removed or unchained.
    pub(crate) _source_handle: H,
    /// Base RX address of the source slot (used to identify predecessors on invalidation).
    pub(crate) source_rx: usize,
    /// Pointer to the 4-byte aligned `B imm26` instruction word inside the source slot.
    pub(crate) patch_ptr: PatchPtr,
    /// RX address of the unchained fallback exit stub inside the same source slot.
    pub(crate) fallback_rx: usize,
}

/// Reverse-edge registry + live `B imm26` / `BL imm26` patcher for single-VA `MAP_JIT` slabs.
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
#[derive(Debug)]
pub(crate) struct MacOsChainRegistry<H, P> {
    incoming: FastMap<ChainKey, Vec<MacOsDirectEdge<H>>>,
    quarantined_slots: Vec<H>,
    patcher: P,
}

#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
impl<H: Clone, P: A64WordPatcher> MacOsChainRegistry<H, P> {
    #[must_use]
    pub(crate) fn new(patcher: P) -> Self {
        Self {
            incoming: new_fast_map(),
            quarantined_slots: Vec::new(),
            patcher,
        }
    }

    /// Patches a single direct branch edge `patch_ptr -> target_rx` if within `±128 MiB`,
    /// returning `Ok(true)` when linked or `Ok(false)` when gracefully skipped (out of range).
    #[cfg(test)]
    pub(crate) fn link_edge(
        &mut self,
        dst_ck: ChainKey,
        edge: MacOsDirectEdge<H>,
        target_rx: usize,
    ) -> Result<bool, JitError> {
        let patch_rx = edge.patch_ptr.addr();
        let Some(word) = encode_a64_b_imm26(patch_rx, target_rx) else {
            return Ok(false);
        };
        self.patcher.patch_words(&[WordPatch {
            ptr: edge.patch_ptr.0,
            word,
        }])?;
        self.incoming.entry(dst_ck).or_default().push(edge);
        Ok(true)
    }

    /// Patches a batch of candidate edges under a single W^X toggle, skipping any out-of-range
    /// standalone slab pairs and returning a parallel `Vec<bool>` of which edges were linked.
    pub(crate) fn link_edges_batch(
        &mut self,
        candidates: Vec<(ChainKey, MacOsDirectEdge<H>, usize)>,
    ) -> Result<Vec<bool>, JitError> {
        let mut linked = vec![false; candidates.len()];
        let mut patches = Vec::with_capacity(candidates.len());
        let mut accepted = Vec::with_capacity(candidates.len());
        for (idx, (dst_ck, edge, target_rx)) in candidates.into_iter().enumerate() {
            if let Some(word) = encode_a64_b_imm26(edge.patch_ptr.addr(), target_rx) {
                patches.push(WordPatch {
                    ptr: edge.patch_ptr.0,
                    word,
                });
                accepted.push((idx, dst_ck, edge));
            }
        }
        if patches.is_empty() {
            return Ok(linked);
        }
        self.patcher.patch_words(&patches)?;
        for (idx, dst_ck, edge) in accepted {
            self.incoming.entry(dst_ck).or_default().push(edge);
            linked[idx] = true;
        }
        Ok(linked)
    }

    /// Unchains all incoming edges targeting any key in `targets`, restoring each branch to its
    /// local `fallback_rx` stub and returning the distinct predecessor `source_rx` addresses.
    ///
    /// Edge registrations remain intact if patching fails so subsequent quarantine/flush passes
    /// still know which predecessors require unchaining.
    pub(crate) fn unchain_targets(&mut self, targets: &[ChainKey]) -> Result<Vec<usize>, JitError> {
        let mut patches = Vec::new();
        let mut sources = Vec::new();
        for ck in targets {
            if let Some(edges) = self.incoming.get(ck) {
                for edge in edges {
                    let word = encode_a64_b_imm26(edge.patch_ptr.addr(), edge.fallback_rx)
                        .ok_or_else(|| {
                            JitError::Chain(
                                "MAP_JIT fallback stub out of B imm26 reach".to_string(),
                            )
                        })?;
                    patches.push(WordPatch {
                        ptr: edge.patch_ptr.0,
                        word,
                    });
                    sources.push(edge.source_rx);
                }
            }
        }
        if !patches.is_empty() {
            self.patcher.patch_words(&patches)?;
        }
        for ck in targets {
            let _removed = self.incoming.remove(ck);
        }
        sources.sort_unstable();
        sources.dedup();
        Ok(sources)
    }

    /// Retargets all incoming edges from `old_ck` to `(new_ck, new_rx)`. Any predecessor whose
    /// `patch_ptr` is `> ±128 MiB` from `new_rx` is gracefully unchained back to its local
    /// `fallback_rx` stub instead of failing.
    pub(crate) fn retarget_target(
        &mut self,
        old_ck: ChainKey,
        new_ck: ChainKey,
        new_rx: usize,
    ) -> Result<(), JitError> {
        let Some(edges) = self.incoming.get(&old_ck) else {
            return Ok(());
        };
        let mut patches = Vec::with_capacity(edges.len());
        let mut keep_flags = Vec::with_capacity(edges.len());
        for edge in edges {
            if let Some(word) = encode_a64_b_imm26(edge.patch_ptr.addr(), new_rx) {
                patches.push(WordPatch {
                    ptr: edge.patch_ptr.0,
                    word,
                });
                keep_flags.push(true);
            } else {
                let fb_word = encode_a64_b_imm26(edge.patch_ptr.addr(), edge.fallback_rx)
                    .ok_or_else(|| {
                        JitError::Chain(
                            "MAP_JIT fallback stub out of B imm26 reach on retarget".to_string(),
                        )
                    })?;
                patches.push(WordPatch {
                    ptr: edge.patch_ptr.0,
                    word: fb_word,
                });
                keep_flags.push(false);
            }
        }
        if !patches.is_empty() {
            self.patcher.patch_words(&patches)?;
        }
        if let Some(edges) = self.incoming.remove(&old_ck) {
            let migrated: Vec<MacOsDirectEdge<H>> = edges
                .into_iter()
                .zip(keep_flags)
                .filter_map(|(edge, keep)| keep.then_some(edge))
                .collect();
            if !migrated.is_empty() {
                self.incoming.entry(new_ck).or_default().extend(migrated);
            }
        }
        Ok(())
    }

    /// Retains `slot` in quarantine so it is never reclaimed or scrubbed while unpatched incoming
    /// `B imm26` edges may still branch into it.
    pub(crate) fn quarantine_slot(&mut self, slot: H) {
        self.quarantined_slots.push(slot);
    }

    /// Drains previously quarantined slots once [`Self::unchain_all`] + QSBR grace period
    /// guarantees zero live incoming edges remain.
    pub(crate) fn take_quarantined(&mut self) -> Vec<H> {
        core::mem::take(&mut self.quarantined_slots)
    }

    #[cfg(test)]
    pub(crate) fn quarantined_len(&self) -> usize {
        self.quarantined_slots.len()
    }

    #[cfg(test)]
    pub(crate) fn has_incoming(&self, ck: &ChainKey) -> bool {
        self.incoming.contains_key(ck)
    }

    /// Removes all outgoing edge registrations belonging to any removed source block RX address.
    pub(crate) fn remove_outgoing(&mut self, removed_source_rx: &[usize]) {
        if removed_source_rx.is_empty() {
            return;
        }
        self.incoming.retain(|_, edges| {
            edges.retain(|e| !removed_source_rx.contains(&e.source_rx));
            !edges.is_empty()
        });
    }

    /// Unchains every registered direct edge across the entire cache (used before full flush/Drop).
    pub(crate) fn unchain_all(&mut self) -> Result<(), JitError> {
        let keys: Vec<ChainKey> = self.incoming.keys().copied().collect();
        let _sources = self.unchain_targets(&keys)?;
        Ok(())
    }

    /// Arms a breakpoint hook site (`NOP -> BL imm26` targeting `tramp_rx`). Returns `Ok(false)`
    /// when `tramp_rx` lies outside `±128 MiB` so the caller can fall back to invalidation.
    pub(crate) fn enable_hook(
        &mut self,
        slot_ptr: *const u8,
        slot_len: usize,
        site: PatchableHookSite,
        tramp_rx: usize,
    ) -> Result<bool, JitError> {
        if site.kind != HookSiteKind::Aarch64BlImm26 || site.patch_offset + 4 > slot_len {
            return Ok(false);
        }
        // SAFETY: `site.patch_offset + 4 <= slot_len` validated above; pointer provenance stays
        // within the live `ExecutableSlabSlot`.
        let word_ptr = unsafe { slot_ptr.add(site.patch_offset).cast_mut().cast::<u32>() };
        let Some(word) = encode_a64_bl_imm26(word_ptr.addr(), tramp_rx) else {
            return Ok(false);
        };
        self.patcher.patch_words(&[WordPatch {
            ptr: word_ptr,
            word,
        }])?;
        Ok(true)
    }

    /// Disarms a breakpoint hook site (`BL imm26 -> NOP`).
    pub(crate) fn disable_hook(
        &mut self,
        slot_ptr: *const u8,
        slot_len: usize,
        site: PatchableHookSite,
    ) -> Result<(), JitError> {
        if site.kind != HookSiteKind::Aarch64BlImm26 || site.patch_offset + 4 > slot_len {
            return Err(JitError::Chain(
                "invalid MAP_JIT AArch64 hook site".to_string(),
            ));
        }
        // SAFETY: `site.patch_offset + 4 <= slot_len` validated above; pointer provenance stays
        // within the live `ExecutableSlabSlot`.
        let word_ptr = unsafe { slot_ptr.add(site.patch_offset).cast_mut().cast::<u32>() };
        self.patcher.patch_words(&[WordPatch {
            ptr: word_ptr,
            word: AARCH64_NOP_WORD,
        }])
    }
}

/// Outcome of attempting to arm a breakpoint hook site via [`patch_enable_hook`].
pub(crate) enum HookArmOutcome {
    /// Hook patched live (`NOP -> CALL/BL`).
    Armed,
    /// Hook cannot be patched live (out-of-range trampoline or unsupported target); caller should
    /// fall back to invalidation/dispatcher breakpoint checks.
    FallbackToInvalidate,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[inline]
fn sync_qsbr(qsbr: &QsbrDomain) {
    if !qsbr.can_skip_cross_core_sync() {
        let _reclaimed = qsbr.wait_for_grace_period();
    }
}

/// Arms `site` in `slot` targeting `tramp_rx` using `MAP_JIT` on `aarch64-apple-darwin` and
/// `cit::enable_hook_site` elsewhere.
pub(crate) fn patch_enable_hook(
    cache: &mut JitCodeCache,
    slot: &ExecutableSlabSlot,
    site: PatchableHookSite,
    tramp_rx: usize,
) -> Result<HookArmOutcome, JitError> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let armed = cache
            .macos_chains
            .enable_hook(slot.as_ptr(), slot.len(), site, tramp_rx)?;
        if armed {
            sync_qsbr(&cache.qsbr);
            Ok(HookArmOutcome::Armed)
        } else {
            Ok(HookArmOutcome::FallbackToInvalidate)
        }
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    match enable_hook_site(slot, site, tramp_rx, Some(&cache.qsbr)) {
        Ok(_out) => Ok(HookArmOutcome::Armed),
        Err(
            ChainError::Alloc(AllocError::Unsupported(_))
            | ChainError::Reloc(RelocError::RangeOverflow { .. }),
        ) => Ok(HookArmOutcome::FallbackToInvalidate),
        Err(err) => Err(JitError::Chain(err.to_string())),
    }
}

/// Disarms `site` in `slot` using `MAP_JIT` on `aarch64-apple-darwin` and `cit::disable_hook_site`
/// elsewhere.
pub(crate) fn patch_disable_hook(
    cache: &mut JitCodeCache,
    slot: &ExecutableSlabSlot,
    site: PatchableHookSite,
) -> Result<(), JitError> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        cache
            .macos_chains
            .disable_hook(slot.as_ptr(), slot.len(), site)?;
        sync_qsbr(&cache.qsbr);
        Ok(())
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        let _out = disable_hook_site(slot, site, Some(&cache.qsbr))
            .map_err(|err| JitError::Chain(err.to_string()))?;
        Ok(())
    }
}

/// Applies pending direct-branch edges using `MAP_JIT` on `aarch64-apple-darwin` (gracefully
/// skipping out-of-range slab pairs) and `cit` elsewhere.
pub(crate) fn apply_direct_edges(
    cache: &mut JitCodeCache,
    edges: Vec<PendingEdge>,
    stats: &mut JitStats,
) {
    if edges.is_empty() || !JitCodeCache::supports_live_patching() {
        return;
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let mut valid_edges = Vec::with_capacity(edges.len());
        let mut candidates = Vec::with_capacity(edges.len());
        for edge in edges {
            if edge.kind != BranchPatchKind::Aarch64Branch26
                || edge.patch_offset + 4 > edge.src_slot.len()
            {
                continue;
            }
            // SAFETY: `edge.patch_offset + 4 <= edge.src_slot.len()` verified above.
            let patch_ptr = unsafe {
                edge.src_slot
                    .as_ptr()
                    .add(edge.patch_offset)
                    .cast_mut()
                    .cast::<u32>()
            };
            let direct = MacOsDirectEdge {
                _source_handle: edge.src_slot.clone(),
                source_rx: edge.src_slot.as_ptr().addr(),
                patch_ptr: PatchPtr(patch_ptr),
                fallback_rx: edge.fallback_rx_addr,
            };
            candidates.push((edge.dst_ck, direct, edge.dst_rx));
            valid_edges.push(edge);
        }
        if let Ok(linked) = cache.macos_chains.link_edges_batch(candidates) {
            let mut any_linked = false;
            for (edge, was_linked) in valid_edges.into_iter().zip(linked) {
                if was_linked {
                    any_linked = true;
                    if edge.src_key.ctx_lo != edge.dst_ck.block.ctx_lo {
                        cache.cross_ctx_targets.insert(edge.dst_ck.block);
                    }
                    if let Some(src_mut) = cache.blocks.get_mut(&edge.src_key)
                        && let Some(exit_mut) = src_mut.chain_exits.get_mut(edge.exit_idx)
                    {
                        exit_mut.linked_target = Some(edge.dst_ck.block);
                    }
                    stats.chain_links = stats.chain_links.saturating_add(1);
                }
            }
            if any_linked {
                sync_qsbr(&cache.qsbr);
            }
        }
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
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
            if patch_branches_batched_with_qsbr(&patches, Some(&cache.qsbr)).is_ok() {
                for edge in edges {
                    record_cit_linked_exit(cache, edge, stats);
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
                    &cache.qsbr,
                )
                .is_ok()
            {
                record_cit_linked_exit(cache, edge, stats);
            }
        }
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn record_cit_linked_exit(cache: &mut JitCodeCache, edge: PendingEdge, stats: &mut JitStats) {
    if edge.src_key.ctx_lo != edge.dst_ck.block.ctx_lo {
        cache.cross_ctx_targets.insert(edge.dst_ck.block);
    }
    cache.chains.register_direct_edge(
        edge.dst_ck,
        DirectChainEdge {
            source_slot: edge.src_slot,
            patch_offset: edge.patch_offset,
            kind: edge.kind,
            fallback_rx_addr: edge.fallback_rx_addr,
        },
    );
    if let Some(src_mut) = cache.blocks.get_mut(&edge.src_key)
        && let Some(exit_mut) = src_mut.chain_exits.get_mut(edge.exit_idx)
    {
        exit_mut.linked_target = Some(edge.dst_ck.block);
    }
    stats.chain_links = stats.chain_links.saturating_add(1);
}

/// Unchains all incoming direct edges targeting `chain_keys` and returns distinct predecessor RX
/// addresses.
pub(crate) fn unchain_targets_sources(
    cache: &mut JitCodeCache,
    chain_keys: &[ChainKey],
) -> Result<Vec<usize>, JitError> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let sources = cache.macos_chains.unchain_targets(chain_keys)?;
        if !sources.is_empty() {
            sync_qsbr(&cache.qsbr);
        }
        Ok(sources)
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        let (_report, sources) = cache
            .chains
            .unchain_targets_returning_sources_with_qsbr(chain_keys, Some(&cache.qsbr))
            .map_err(|err| JitError::Chain(err.to_string()))?;
        Ok(sources.direct_source_addrs)
    }
}

/// Retargets all incoming edges from `old_ck` to `(new_ck, new_rx)` (falling back to unchaining
/// on range overflow or failure).
pub(crate) fn retarget_or_unchain_target(
    cache: &mut JitCodeCache,
    old_ck: ChainKey,
    new_ck: ChainKey,
    new_rx: usize,
) -> Result<(), JitError> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        cache.macos_chains.retarget_target(old_ck, new_ck, new_rx)?;
        sync_qsbr(&cache.qsbr);
        Ok(())
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        let _retarget =
            match cache
                .chains
                .retarget_edges_with_qsbr(&old_ck, new_ck, new_rx, Some(&cache.qsbr))
            {
                Ok(report) => report,
                Err(_err) => cache
                    .chains
                    .unchain_target_with_qsbr(&old_ck, Some(&cache.qsbr))
                    .map_err(|uerr| JitError::Chain(uerr.to_string()))?,
            };
        Ok(())
    }
}

/// Removes outgoing edge registrations emitted by any block in `removed_rx`.
pub(crate) fn remove_outgoing_sources(cache: &mut JitCodeCache, removed_rx: &[usize]) {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        cache.macos_chains.remove_outgoing(removed_rx);
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        let _removed = cache
            .chains
            .remove_outgoing_edges(removed_rx, &cache.chain_table, &[]);
    }
}

/// Quarantines `slot` after an unchain failure so unpatched incoming direct branches can never
/// UAF into scrubbed or reclaimed code memory.
///
/// On `aarch64-apple-darwin`, direct edges live in `cache.macos_chains` (not `cache.chains`), so
/// we revoke the slot's CFI handle and retain it inside `cache.macos_chains` until a subsequent
/// full [`flush_macos_chains`] succeeds (or the cache is dropped).
pub(crate) fn quarantine_unchain_failed_slot(
    cache: &mut JitCodeCache,
    ck: ChainKey,
    slot: ExecutableSlabSlot,
) {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let _ck = ck;
        slot.revoke_handle_only();
        cache.macos_chains.quarantine_slot(slot);
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        let _quar = cache.chains.unchain_and_retire(&ck, slot, &cache.qsbr);
    }
}

/// Unchains all macOS `MAP_JIT` edges before `code_cache_flush_chained` (no-op on non-macOS).
/// Once `unchain_all()` and a QSBR grace period succeed, any previously quarantined slots are
/// safely retired via `qsbr`.
pub(crate) fn flush_macos_chains(
    cache: &mut JitCodeCache,
    qsbr: &QsbrDomain,
) -> Result<(), JitError> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        cache.macos_chains.unchain_all()?;
        sync_qsbr(qsbr);
        for slot in cache.macos_chains.take_quarantined() {
            let _ep = qsbr.retire_slot(slot);
        }
        Ok(())
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        let _ignored = (cache, qsbr);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::BlockKey;
    use gndli_sleigh::ContextState;

    #[derive(Default)]
    struct MockPatcher {
        batches: Vec<Vec<(usize, u32)>>,
        mem: FastMap<usize, u32>,
        fail_next: bool,
    }

    impl A64WordPatcher for MockPatcher {
        fn patch_words(&mut self, patches: &[WordPatch]) -> Result<(), JitError> {
            if self.fail_next {
                self.fail_next = false;
                return Err(JitError::Chain(
                    "simulated MAP_JIT patch failure".to_string(),
                ));
            }
            let mut batch = Vec::with_capacity(patches.len());
            for p in patches {
                let addr = p.ptr.addr();
                self.mem.insert(addr, p.word);
                batch.push((addr, p.word));
            }
            self.batches.push(batch);
            Ok(())
        }
    }

    fn ck(pc: u64, version: u32) -> ChainKey {
        ChainKey {
            block: BlockKey::new(pc, ContextState::default(), &[0xAB; 32]),
            version,
        }
    }

    #[test]
    fn a64_imm26_exact_boundaries_and_alignment() {
        let base: usize = 0x1_0000_0000;
        // Exact +128 MiB - 4 and -128 MiB bounds succeed; one word further fails.
        assert!(is_within_a64_imm26(base, base + 0x07FF_FFFC));
        assert!(!is_within_a64_imm26(base, base + 0x0800_0000));
        assert!(is_within_a64_imm26(base, base - 0x0800_0000));
        assert!(!is_within_a64_imm26(base, base - 0x0800_0004));
        // Misaligned patch or target rejected.
        assert!(!is_within_a64_imm26(base + 2, base + 8));
        assert!(!is_within_a64_imm26(base, base + 6));

        // Verify exact B and BL encodings for +16 bytes (imm26 = +4) and -16 bytes (imm26 = -4).
        assert_eq!(encode_a64_b_imm26(base, base + 16), Some(0x1400_0004));
        assert_eq!(encode_a64_b_imm26(base, base - 16), Some(0x17FF_FFFC));
        assert_eq!(encode_a64_bl_imm26(base, base + 16), Some(0x9400_0004));
        assert_eq!(encode_a64_bl_imm26(base, base - 16), Some(0x97FF_FFFC));
        assert_eq!(encode_a64_b_imm26(base, base + 0x0800_0000), None);
        assert_eq!(encode_a64_bl_imm26(base, base - 0x0800_0004), None);
    }

    #[test]
    fn macos_chain_registry_links_skips_oor_retargets_and_unchains() {
        let mut reg: MacOsChainRegistry<u32, MockPatcher> =
            MacOsChainRegistry::new(MockPatcher::default());
        let src_rx: usize = 0x2_0000_0000;
        let patch1 = (src_rx + 0x40) as *mut u32;
        let fb1 = src_rx + 0x44;
        let patch2 = (src_rx + 0x80) as *mut u32;
        let fb2 = src_rx + 0x84;
        let dst_in_range: usize = src_rx + 0x1000;
        let dst_oor: usize = src_rx + 0x2000_0000; // +512 MiB (> 128 MiB)

        // Batched link: edge 0 succeeds, edge 1 gracefully skipped (out of range).
        let linked = reg
            .link_edges_batch(vec![
                (
                    ck(0x1000, 0),
                    MacOsDirectEdge {
                        _source_handle: 1,
                        source_rx: src_rx,
                        patch_ptr: PatchPtr(patch1),
                        fallback_rx: fb1,
                    },
                    dst_in_range,
                ),
                (
                    ck(0x2000, 0),
                    MacOsDirectEdge {
                        _source_handle: 1,
                        source_rx: src_rx,
                        patch_ptr: PatchPtr(patch2),
                        fallback_rx: fb2,
                    },
                    dst_oor,
                ),
            ])
            .expect("batch");
        assert_eq!(linked, vec![true, false]);
        assert_eq!(
            reg.patcher.mem.get(&patch1.addr()).copied(),
            encode_a64_b_imm26(patch1.addr(), dst_in_range)
        );
        assert!(!reg.patcher.mem.contains_key(&patch2.addr()));

        // Retarget within range updates B imm26 directly.
        let dst_v1 = src_rx + 0x2000;
        reg.retarget_target(ck(0x1000, 0), ck(0x1000, 1), dst_v1)
            .expect("retarget in range");
        assert_eq!(
            reg.patcher.mem.get(&patch1.addr()).copied(),
            encode_a64_b_imm26(patch1.addr(), dst_v1)
        );

        // Retarget out of range gracefully unchains back to local fallback stub.
        reg.retarget_target(ck(0x1000, 1), ck(0x1000, 2), dst_oor)
            .expect("retarget oor -> fallback");
        assert_eq!(
            reg.patcher.mem.get(&patch1.addr()).copied(),
            encode_a64_b_imm26(patch1.addr(), fb1)
        );

        // Re-link and verify unchain_targets returns predecessor source_rx and restores fallback.
        assert!(
            reg.link_edge(
                ck(0x1000, 2),
                MacOsDirectEdge {
                    _source_handle: 1,
                    source_rx: src_rx,
                    patch_ptr: PatchPtr(patch1),
                    fallback_rx: fb1,
                },
                dst_v1,
            )
            .expect("relink")
        );
        let sources = reg.unchain_targets(&[ck(0x1000, 2)]).expect("unchain");
        assert_eq!(sources, vec![src_rx]);
        assert_eq!(
            reg.patcher.mem.get(&patch1.addr()).copied(),
            encode_a64_b_imm26(patch1.addr(), fb1)
        );

        // Verify remove_outgoing drops dead source edges and unchain_all restores remaining edges.
        assert!(
            reg.link_edge(
                ck(0x3000, 0),
                MacOsDirectEdge {
                    _source_handle: 2,
                    source_rx: src_rx,
                    patch_ptr: PatchPtr(patch1),
                    fallback_rx: fb1,
                },
                dst_v1,
            )
            .expect("link 3000")
        );
        assert!(
            reg.link_edge(
                ck(0x4000, 0),
                MacOsDirectEdge {
                    _source_handle: 3,
                    source_rx: src_rx + 0x100,
                    patch_ptr: PatchPtr(patch2),
                    fallback_rx: fb2,
                },
                dst_v1,
            )
            .expect("link 4000")
        );
        reg.remove_outgoing(&[src_rx]);
        reg.unchain_all().expect("unchain_all");
        assert_eq!(
            reg.patcher.mem.get(&patch2.addr()).copied(),
            encode_a64_b_imm26(patch2.addr(), fb2)
        );
    }

    #[test]
    fn macos_hook_arm_disarm_and_oor_fallback() {
        let mut reg: MacOsChainRegistry<u32, MockPatcher> =
            MacOsChainRegistry::new(MockPatcher::default());
        let slot_base = 0x3_0000_0000usize as *const u8;
        let site = PatchableHookSite {
            patch_offset: 8,
            len: 4,
            kind: HookSiteKind::Aarch64BlImm26,
        };
        let tramp_ok = 0x3_0001_0000usize;
        let tramp_oor = 0x3_2000_0000usize;

        assert!(
            !reg.enable_hook(slot_base, 64, site, tramp_oor)
                .expect("oor")
        );
        assert!(reg.enable_hook(slot_base, 64, site, tramp_ok).expect("arm"));
        let hook_addr = slot_base.addr() + 8;
        assert_eq!(
            reg.patcher.mem.get(&hook_addr).copied(),
            encode_a64_bl_imm26(hook_addr, tramp_ok)
        );

        reg.disable_hook(slot_base, 64, site).expect("disarm");
        assert_eq!(
            reg.patcher.mem.get(&hook_addr).copied(),
            Some(AARCH64_NOP_WORD)
        );
    }

    #[test]
    fn macos_unchain_error_preserves_edges_and_quarantines_slots() {
        let mut reg: MacOsChainRegistry<u32, MockPatcher> =
            MacOsChainRegistry::new(MockPatcher::default());
        let src_rx: usize = 0x4_0000_0000;
        let patch_ptr = (src_rx + 0x20) as *mut u32;
        let fallback_rx = src_rx + 0x24;
        let dst_rx = src_rx + 0x1000;
        let target_ck = ck(0x9000, 0);

        assert!(
            reg.link_edge(
                target_ck,
                MacOsDirectEdge {
                    _source_handle: 10,
                    source_rx: src_rx,
                    patch_ptr: PatchPtr(patch_ptr),
                    fallback_rx,
                },
                dst_rx,
            )
            .expect("link")
        );
        let linked_word = encode_a64_b_imm26(patch_ptr.addr(), dst_rx);
        assert_eq!(reg.patcher.mem.get(&patch_ptr.addr()).copied(), linked_word);

        // Simulate unchain failure: edge registration stays intact and slot is quarantined.
        reg.patcher.fail_next = true;
        assert!(reg.unchain_targets(&[target_ck]).is_err());
        assert!(reg.has_incoming(&target_ck));
        assert_eq!(reg.patcher.mem.get(&patch_ptr.addr()).copied(), linked_word);
        reg.quarantine_slot(42);
        assert_eq!(reg.quarantined_len(), 1);

        // Once the patcher succeeds during flush (`unchain_all`), the preserved edge is patched
        // back to `fallback_rx` and the quarantined slot can be drained for QSBR retirement.
        reg.unchain_all().expect("flush unchain_all");
        assert!(!reg.has_incoming(&target_ck));
        assert_eq!(
            reg.patcher.mem.get(&patch_ptr.addr()).copied(),
            encode_a64_b_imm26(patch_ptr.addr(), fallback_rx)
        );
        assert_eq!(reg.take_quarantined(), vec![42]);
        assert_eq!(reg.quarantined_len(), 0);
    }
}
