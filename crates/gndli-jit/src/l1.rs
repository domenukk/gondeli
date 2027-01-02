//! Per-vCPU `cit::DynamicL1Cache` front cache, `cit::perf_map` registration, and the shared
//! breakpoint hook trampoline for native execution.

#![cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]

use core::cell::Cell;
use core::hash::{Hash, Hasher};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
use std::sync::Arc;

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use cit::SlabPoolClass;
use cit::{CodePointerHandle64, DynamicL1Cache, ExecutableSlabSlot, FunctionKind, JitPageArena};
use gndli_core::{Address, AddressSpaceId, FastHasher};
use gndli_emu::Emulator;
use gndli_sleigh::{ContextState, DecodedInst, IsaInfo, PcodeInst, PcodeOp};

use crate::abi::{CompactBlockKey, JitStats};
use crate::error::JitError;
use crate::tiering::ExecTier;

/// Default slot count (power of two) for the per-vCPU 2-way set-associative [`BlockL1Cache`].
pub(crate) const DEFAULT_L1_CACHE_SLOTS: usize = 2_048;

/// Copyable metadata returned from [`BlockL1Cache`] lookups (CFI handle, never a raw ptr).
#[derive(Clone, Copy, Debug)]
pub(crate) struct L1Entry {
    pub(crate) cpt_handle: CodePointerHandle64,
    pub(crate) tier: ExecTier,
    pub(crate) pinned_abi: crate::pinned_abi::PinnedAbiId,
    pub(crate) insn_count: u16,
    pub(crate) pcode_ops: usize,
    pub(crate) min_regs_bytes: usize,
    pub(crate) min_unique_bytes: usize,
    pub(crate) hits: u64,
}

#[derive(Debug)]
struct L1Slot {
    cpt_handle: CodePointerHandle64,
    tier: ExecTier,
    pinned_abi: crate::pinned_abi::PinnedAbiId,
    insn_count: u16,
    pcode_ops: usize,
    min_regs_bytes: usize,
    min_unique_bytes: usize,
    hits: Cell<u64>,
}

impl L1Slot {
    #[inline]
    fn from_entry(e: L1Entry) -> Self {
        Self {
            cpt_handle: e.cpt_handle,
            tier: e.tier,
            pinned_abi: e.pinned_abi,
            insn_count: e.insn_count,
            pcode_ops: e.pcode_ops,
            min_regs_bytes: e.min_regs_bytes,
            min_unique_bytes: e.min_unique_bytes,
            hits: Cell::new(e.hits),
        }
    }

    #[inline]
    fn snapshot(&self, hits: u64) -> L1Entry {
        L1Entry {
            cpt_handle: self.cpt_handle,
            tier: self.tier,
            pinned_abi: self.pinned_abi,
            insn_count: self.insn_count,
            pcode_ops: self.pcode_ops,
            min_regs_bytes: self.min_regs_bytes,
            min_unique_bytes: self.min_unique_bytes,
            hits,
        }
    }
}

/// Epoch-gated, deterministic `O(1)` per-vCPU front cache wrapping `cit::DynamicL1Cache`.
#[derive(Debug)]
pub(crate) struct BlockL1Cache {
    inner: DynamicL1Cache<CompactBlockKey, L1Slot>,
    last_epoch: u64,
}

impl BlockL1Cache {
    /// Creates an empty front cache with at least `min_slots` slots (rounded to a power of two).
    #[must_use]
    pub(crate) fn new(min_slots: usize) -> Self {
        Self {
            inner: DynamicL1Cache::new(min_slots),
            last_epoch: 0,
        }
    }

    /// Looks up `key` at `epoch` (`>= 1`), atomically (single-thread `Cell`) incrementing its
    /// cached hit counter without hashing the backing `FastMap`, returning `None` on miss.
    #[inline]
    #[must_use]
    pub(crate) fn get_and_bump(&self, epoch: u64, key: &CompactBlockKey) -> Option<L1Entry> {
        if epoch == 0 {
            return None;
        }
        let hash = hash_block_key(key);
        let slot = self.inner.get_ref_in_epoch(epoch, hash, |k| k == key)?;
        let next = slot.hits.get().saturating_add(1);
        slot.hits.set(next);
        Some(slot.snapshot(next))
    }

    /// Adds `extra` chained-iteration hits to `key`'s cached L1 counter if resident at `epoch`.
    #[inline]
    pub(crate) fn credit_hits(&self, epoch: u64, key: &CompactBlockKey, extra: u64) -> bool {
        if epoch == 0 {
            return false;
        }
        let hash = hash_block_key(key);
        if let Some(slot) = self.inner.get_ref_in_epoch(epoch, hash, |k| k == key) {
            slot.hits.set(slot.hits.get().saturating_add(extra));
            true
        } else {
            false
        }
    }

    /// Inserts `entry` for `key` at `epoch`, clearing stale entries if the epoch wrapped around.
    #[inline]
    pub(crate) fn insert(&mut self, epoch: u64, key: CompactBlockKey, entry: L1Entry) {
        if epoch == 0 || epoch < self.last_epoch {
            self.inner.clear();
        }
        if epoch == 0 {
            return;
        }
        self.last_epoch = epoch;
        self.inner
            .insert_in_epoch(epoch, hash_block_key(&key), key, L1Slot::from_entry(entry));
    }

    /// Drops every entry and resets epoch tracking.
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.inner.clear();
        self.last_epoch = 0;
    }
}

#[inline]
fn hash_block_key(key: &CompactBlockKey) -> u64 {
    let mut hasher = FastHasher::default();
    key.hash(&mut hasher);
    hasher.finish()
}

/// Registers a compiled native block in `/tmp/perf-<pid>.map` via `cit::perf_map`, counting both
/// successes and errors on `stats` without printing or panicking.
pub(crate) fn register_perf_symbol(
    rx_ptr: *const u8,
    len: usize,
    tier: ExecTier,
    key: CompactBlockKey,
    stats: &mut JitStats,
) {
    let tag = match tier {
        ExecTier::Tier0 => "t0",
        ExecTier::Tier1 => "t1",
        ExecTier::Tier2 => "t2",
        ExecTier::Wasm => "wasm",
    };
    let name = format!(
        "gndli_{tag}_{:#x}_m{}_i{:#x}_s{}",
        key.pc, key.mmu_mode, key.intercept_mask, key.shadow_mode
    );
    match cit::perf_map::register_perf_map_symbol(rx_ptr, len, &name) {
        Ok(()) => {
            stats.perf_map_symbols = stats.perf_map_symbols.saturating_add(1);
        }
        Err(err) => {
            let _kind = err.kind();
            stats.perf_map_errors = stats.perf_map_errors.saturating_add(1);
        }
    }
}

#[inline]
pub(crate) const fn tier_function_kind(tier: ExecTier) -> FunctionKind {
    match tier {
        ExecTier::Tier1 => FunctionKind::User0,
        ExecTier::Tier2 => FunctionKind::User1,
        ExecTier::Wasm => FunctionKind::User2,
        ExecTier::Tier0 => FunctionKind::RuntimeHelper,
    }
}

/// Allocates the shared trampoline that transfers a patchable entry hook site to `hook_addr`.
#[cfg(target_arch = "x86_64")]
pub(crate) fn build_bp_trampoline(
    arena: &JitPageArena,
    hook_addr: usize,
) -> Result<Option<ExecutableSlabSlot>, JitError> {
    let mut asm = crate::x86_asm::X64Asm::with_capacity(16);
    asm.mov_ri64(crate::x86_asm::Reg::Rax, hook_addr as u64);
    asm.jmp_r(crate::x86_asm::Reg::Rax);
    let bytes = asm
        .finish()
        .map_err(|reason| JitError::Arena(reason.to_string()))?;
    let slot = arena
        .alloc_exec_typed_in_class(&bytes, FunctionKind::RuntimeHelper, SlabPoolClass::Cold)
        .map_err(|err| JitError::Arena(err.to_string()))?;
    Ok(Some(slot))
}

/// Allocates the shared AArch64 trampoline that transfers a patchable entry hook site (`BL`)
/// to `hook_addr` and records the returned exit reason in `JitContext::exit_reason`.
#[cfg(target_arch = "aarch64")]
pub(crate) fn build_bp_trampoline(
    arena: &JitPageArena,
    hook_addr: usize,
) -> Result<Option<ExecutableSlabSlot>, JitError> {
    let bytes = crate::tier1_a64::encode_bp_trampoline(hook_addr as u64)?;
    let slot = arena
        .alloc_exec_typed_in_class(&bytes, FunctionKind::RuntimeHelper, SlabPoolClass::Cold)
        .map_err(|err| JitError::Arena(err.to_string()))?;
    Ok(Some(slot))
}

/// Trampoline stub on host architectures without inline Tier-1 breakpoint hook sites.
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(crate) fn build_bp_trampoline(
    _arena: &JitPageArena,
    _hook_addr: usize,
) -> Result<Option<ExecutableSlabSlot>, JitError> {
    Ok(None)
}

/// Lifts a single straight-line guest basic block starting at `(start, start_ctx)` directly
/// from `Emulator`'s verified shared decode cache into `insts` (reusing its allocation across
/// compiles, zero `DecodedInst` clones, zero duplicate fetches), permitting bounded lookahead
/// across up to 2 early-exit `CBranch`es between paired exclusive loads and stores.
#[cfg(feature = "cranelift")]
pub(crate) fn lift_shared_block_into(
    emu: &mut Emulator,
    start: Address,
    start_ctx: ContextState,
    max_insns: usize,
    insts: &mut Vec<Arc<DecodedInst>>,
) -> Result<u64, JitError> {
    lift_shared_block_with_opts(emu, start, start_ctx, max_insns, false, insts)
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
pub(crate) fn lift_shared_block_with_opts(
    emu: &mut Emulator,
    start: Address,
    start_ctx: ContextState,
    max_insns: usize,
    allow_arm_excl: bool,
    insts: &mut Vec<Arc<DecodedInst>>,
) -> Result<u64, JitError> {
    const MAX_EXCL_LOOKAHEAD: u8 = 12;
    const MAX_EXCL_CBRANCHES: u8 = 2;

    let const_space = emu.isa_info().const_space;
    let arch = emu.isa_info().arch;
    let is_arm_arch = matches!(arch, gndli_core::ArchId::Arm | gndli_core::ArchId::Thumb);
    let track_excl = matches!(
        arch,
        gndli_core::ArchId::Aarch64 | gndli_core::ArchId::Riscv64
    ) || (allow_arm_excl && is_arm_arch);
    insts.clear();
    let mut cur_addr = start;
    let mut cur_ctx = start_ctx;
    let mut open_excl_rem: u8 = 0;
    let mut open_excl_cbranches: u8 = 0;
    let mut first_cbranch_idx: Option<usize> = None;
    let mut earliest_fwd_exit: Option<u64> = None;

    let limit = max_insns.max(1);
    while insts.len() < limit {
        if !insts.is_empty() && emu.has_breakpoint(cur_addr) {
            break;
        }
        if earliest_fwd_exit.is_some_and(|t| cur_addr.offset == t) {
            break;
        }
        let decoded = match emu.decode_at_shared(cur_addr, cur_ctx) {
            Ok(d) => d,
            Err(_exit) if !insts.is_empty() => break,
            Err(_exit) => {
                return Err(JitError::UnsupportedBlock {
                    pc: start.offset,
                    reason: "decode failed at block entry",
                });
            }
        };
        let span = usize::from(decoded.len).saturating_add(usize::from(decoded.delay_slot_bytes));
        if span == 0 || span > 32 || cur_addr.offset.checked_add(span as u64).is_none() {
            break;
        }
        let next_addr = decoded.fallthrough_addr();
        let next_ctx = decoded.next_context;
        let is_term = decoded_terminates_block(&decoded, const_space);

        if track_excl {
            if is_arm_arch
                && open_excl_rem > 0
                && !is_term
                && decoded.mnemonic.eq_ignore_ascii_case("it")
                && next_ctx != start_ctx
                && insts.len() + 2 <= limit
                && !emu.has_breakpoint(next_addr)
                && let Ok(st_dec) = emu.decode_at_shared(next_addr, next_ctx)
                && is_excl_store_mnemonic(arch, &st_dec.mnemonic)
                && st_dec.next_context == start_ctx
                && !decoded_terminates_block(&st_dec, const_space)
            {
                let st_next = st_dec.fallthrough_addr();
                insts.push(decoded);
                insts.push(st_dec);
                cur_addr = st_next;
                cur_ctx = start_ctx;
                open_excl_rem = 0;
                first_cbranch_idx = None;
                continue;
            }
            if is_excl_store_mnemonic(arch, &decoded.mnemonic) {
                insts.push(decoded);
                cur_addr = next_addr;
                cur_ctx = next_ctx;
                open_excl_rem = 0;
                first_cbranch_idx = None;
                if is_term || next_ctx != start_ctx {
                    break;
                }
                continue;
            }
            if is_excl_load_mnemonic(arch, &decoded.mnemonic) {
                if open_excl_rem > 0 && first_cbranch_idx.is_some() {
                    break;
                }
                open_excl_rem = MAX_EXCL_LOOKAHEAD;
                open_excl_cbranches = 0;
                first_cbranch_idx = None;
            }
        }

        if is_term {
            let allow_early_exit = !is_arm_arch
                && open_excl_rem > 0
                && open_excl_cbranches < MAX_EXCL_CBRANCHES
                && next_ctx == start_ctx;
            let early_target = allow_early_exit
                .then(|| early_exit_cbranch_target(&decoded, const_space))
                .flatten();
            let decoded_pc = decoded.addr.offset;
            insts.push(decoded);
            cur_addr = next_addr;
            cur_ctx = next_ctx;
            if let Some(target_pc) = early_target {
                if first_cbranch_idx.is_none() {
                    first_cbranch_idx = Some(insts.len() - 1);
                }
                open_excl_cbranches += 1;
                if target_pc > decoded_pc {
                    earliest_fwd_exit =
                        Some(earliest_fwd_exit.map_or(target_pc, |e| e.min(target_pc)));
                }
                open_excl_rem = open_excl_rem.saturating_sub(1);
                if open_excl_rem == 0 {
                    break;
                }
                continue;
            }
            break;
        }

        insts.push(decoded);
        cur_addr = next_addr;
        cur_ctx = next_ctx;
        if next_ctx != start_ctx {
            break;
        }
        if open_excl_rem > 0 {
            open_excl_rem -= 1;
            if open_excl_rem == 0 && first_cbranch_idx.is_some() {
                break;
            }
        }
    }

    // Never keep speculative mid-block `CBranch`es when no matching exclusive store closed them.
    if let Some(cut) = first_cbranch_idx {
        insts.truncate(cut + 1);
    }

    let Some(last) = insts.last() else {
        return Err(JitError::UnsupportedBlock {
            pc: start.offset,
            reason: "empty lifted block",
        });
    };
    let end_off = last.fallthrough_addr().offset;
    Ok(end_off.saturating_sub(start.offset))
}

/// Lifts a single straight-line guest basic block starting at `(start, start_ctx)` directly
/// from `Emulator`'s verified shared decode cache.
#[cfg(feature = "cranelift")]
pub(crate) fn lift_shared_block(
    emu: &mut Emulator,
    start: Address,
    start_ctx: ContextState,
    max_insns: usize,
) -> Result<(Vec<Arc<DecodedInst>>, u64), JitError> {
    let mut insts = Vec::with_capacity(8);
    let span = lift_shared_block_into(emu, start, start_ctx, max_insns, &mut insts)?;
    Ok((insts, span))
}

/// Applies deterministic exponential-backoff compilation cooldown for PCs recently invalidated
/// by self-modifying code so rapid patch-and-execute-once sites stay in Tier-0 while self-unpacking
/// payloads still promote promptly once mutation stops.
#[inline]
#[must_use]
pub(crate) fn apply_smc_cooldown(
    desired: ExecTier,
    current: ExecTier,
    hits: u64,
    churn: u32,
    allow_t1: bool,
) -> ExecTier {
    if churn == 0 || desired <= current {
        return desired;
    }
    let shift = churn.saturating_sub(1).saturating_mul(2).min(10);
    let min_t1 = 8u64 << shift.min(8);
    // Tier-2 Cranelift compiles are ~100x heavier than Tier-0/Tier-1 on actively-patched SMC
    // sites, so hold Tier-2 back until mutation settles while hot unpacked loops still promote.
    let min_t2 = 256u64 << shift;
    match desired {
        ExecTier::Tier2 if hits < min_t2 => {
            if allow_t1 && hits >= min_t1 {
                current.max(ExecTier::Tier1)
            } else {
                current
            }
        }
        ExecTier::Tier1 if hits < min_t1 => current,
        _ => desired,
    }
}

/// Returns the sub-ranges of `targets` (`(start, len)`) not overlapped by any range in `covered`.
#[must_use]
pub(crate) fn subtract_covered_ranges(
    targets: &[(u64, u64)],
    covered: &[(u64, u64)],
) -> Vec<(u64, u64)> {
    let mut out = Vec::with_capacity(targets.len());
    for &(ts, tl) in targets {
        let te = ts.saturating_add(tl);
        if te <= ts {
            continue;
        }
        let mut frags = vec![(ts, te)];
        for &(cs, cl) in covered {
            let ce = cs.saturating_add(cl);
            if ce <= cs || ce <= ts || cs >= te {
                continue;
            }
            let mut next = Vec::with_capacity(frags.len() + 1);
            for (fs, fe) in frags {
                if ce <= fs || cs >= fe {
                    next.push((fs, fe));
                } else {
                    if cs > fs {
                        next.push((fs, cs));
                    }
                    if ce < fe {
                        next.push((ce, fe));
                    }
                }
            }
            frags = next;
            if frags.is_empty() {
                break;
            }
        }
        for (fs, fe) in frags {
            out.push((fs, fe - fs));
        }
    }
    out
}

/// Records invalidated PCs into `churn` (bounded at 4,096 entries) and clears `IN_CODE_CACHE`
/// on strictly `uncovered` byte ranges when `emu` does not require unconditional SMC tracking.
pub(crate) fn record_smc_eviction(
    emu: &mut Emulator,
    churn: &mut gndli_core::FastMap<u64, u32>,
    removed_pcs: &[u64],
    uncovered: &[(u64, u64)],
) -> Result<(), JitError> {
    if churn.len() >= 4_096 {
        churn.clear();
    }
    for &pc in removed_pcs {
        let c = churn.entry(pc).or_insert(0);
        *c = c.saturating_add(1);
    }
    if !emu.config().mark_executed_code && !emu.config().stop_on_smc {
        let sp = emu.isa_info().default_space;
        for &(r_pc, r_len) in uncovered {
            emu.mmu_mut()
                .clear_code_range(Address::new(sp, r_pc), r_len)
                .map_err(|err| JitError::Emulator(format!("clear_code_range failed: {err:?}")))?;
        }
    }
    Ok(())
}

/// Packs `shadow.reg_shadow[..min_regs]` into LSB-first 1-bit-per-byte `bits` (with 1 trailing
/// slack byte so unaligned 16-bit helper loads stay strictly in bounds).
pub(crate) fn pack_reg_shadow(
    shadow: &gndli_emu::ShadowState,
    min_regs: usize,
    bits: &mut Vec<u8>,
) {
    let byte_len = min_regs.div_ceil(8).saturating_add(1);
    bits.resize(byte_len, 0);
    bits.fill(0);
    let n = min_regs.min(shadow.reg_shadow.len());
    for (i, &tag) in shadow.reg_shadow[..n].iter().enumerate() {
        if tag != 0 {
            bits[i >> 3] |= 1u8 << (i & 7);
        }
    }
}

/// Unpacks `bits` back into `shadow.reg_shadow[..min_regs]` and refreshes `reg_shadow_nonzero_mask`.
pub(crate) fn unpack_reg_shadow(shadow: &mut gndli_emu::ShadowState, min_regs: usize, bits: &[u8]) {
    let used_bytes = min_regs.div_ceil(8);
    let highest_nz = bits
        .get(..used_bytes)
        .and_then(|s| s.iter().rposition(|&b| b != 0));
    if let Some(hi) = highest_nz {
        let need = ((hi + 1) * 8).min(min_regs);
        if shadow.reg_shadow.len() < need {
            shadow.reg_shadow.resize(need, 0);
        }
    }
    let n = min_regs.min(shadow.reg_shadow.len());
    for (i, slot) in shadow.reg_shadow[..n].iter_mut().enumerate() {
        *slot = u32::from(((bits[i >> 3] >> (i & 7)) & 1) != 0);
    }
    shadow.recompute_reg_mask();
}

pub(crate) use crate::pinned_abi::invoke_jit_entry;

/// Synchronizes `emu`'s default-space software breakpoints into `cache`'s patchable hook sites,
/// returning `true` when any breakpoint was added or removed.
pub(crate) fn sync_emu_breakpoints(
    emu: &Emulator,
    default_space: AddressSpaceId,
    cache: &mut crate::runtime::JitCodeCache,
    synced: &mut gndli_core::FastSet<u64>,
    stats: &mut JitStats,
) -> Result<bool, JitError> {
    if emu.breakpoints().is_empty() && synced.is_empty() {
        return Ok(false);
    }
    let cur_bps: gndli_core::FastSet<u64> = emu
        .breakpoints()
        .iter()
        .filter(|a| a.space == default_space)
        .map(|a| a.offset)
        .collect();
    let mut changed = false;
    for &bp_pc in &cur_bps {
        if synced.insert(bp_pc) {
            changed = true;
            if !cache.has_breakpoint(bp_pc) {
                let _armed = cache.enable_breakpoint(bp_pc, stats)?;
            }
        }
    }
    let removed: Vec<u64> = synced.difference(&cur_bps).copied().collect();
    for bp_pc in removed {
        synced.remove(&bp_pc);
        changed = true;
        let _disarmed = cache.disable_breakpoint(bp_pc)?;
    }
    Ok(changed)
}

/// Selects the inline `BitExact` block-key discriminant matching `shadow.reg_shadow` uniformity
/// (`0x83` = 8-byte-uniform, `0x82` = 4-byte-uniform, `0x81` = general byte-exact).
#[inline]
#[must_use]
pub(crate) fn select_bitexact_key_mode(shadow: &gndli_emu::ShadowState) -> u8 {
    let rs = &shadow.reg_shadow;
    let is_u8 = rs
        .chunks(8)
        .all(|c| c.iter().all(|&x| x == 0) || (c.len() == 8 && c.iter().all(|&x| x != 0)));
    if is_u8 {
        crate::abi::SHADOW_MODE_BITEXACT_UNIFORM8
    } else if rs
        .chunks(4)
        .all(|c| c.iter().all(|&x| x == 0) || (c.len() == 4 && c.iter().all(|&x| x != 0)))
    {
        crate::abi::SHADOW_MODE_BITEXACT_UNIFORM4
    } else {
        crate::abi::SHADOW_MODE_BITEXACT_INLINE
    }
}

/// Caps a Tier-1 entry's instruction budget so self-chained loops return promptly to promote.
#[inline]
#[must_use]
pub(crate) fn compute_tier_slice_budget(
    config: &crate::tiering::JitConfig,
    tier: ExecTier,
    hits: u64,
    block_insns: u64,
    remaining: u64,
    t2_avail: bool,
) -> u64 {
    if tier == ExecTier::Tier1 && config.enable_t2 && t2_avail {
        let t2_thresh = match config.policy {
            crate::tiering::TierPolicy::Deterministic { t2_threshold, .. } => t2_threshold,
            crate::tiering::TierPolicy::Adaptive { t2_min_hits, .. } => t2_min_hits,
        };
        if hits < t2_thresh {
            let needed_iters = t2_thresh - hits;
            let cap = needed_iters.saturating_mul(block_insns.max(1));
            return remaining.min(cap).max(block_insns);
        }
    }
    remaining
}

#[derive(Default)]
pub(crate) struct SpaceWordsizes {
    digest: [u8; 32],
    entries: Vec<(AddressSpaceId, u32)>,
    ready: bool,
}

impl SpaceWordsizes {
    pub(crate) fn refresh(&mut self, digest: [u8; 32], info: &gndli_sleigh::IsaInfo) {
        if self.ready && self.digest == digest {
            return;
        }
        self.digest = digest;
        self.entries.clear();
        self.entries
            .extend(info.spaces.iter().map(|s| (s.id, s.wordsize)));
        self.ready = true;
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[(AddressSpaceId, u32)] {
        &self.entries
    }
}

#[derive(Default)]
pub(crate) struct ShadowSpecState {
    disabled: gndli_core::FastSet<u64>,
    warmup: gndli_core::FastMap<u64, u8>,
}

impl ShadowSpecState {
    pub(crate) fn clear(&mut self) {
        self.disabled.clear();
        self.warmup.clear();
    }

    #[cfg(feature = "cranelift")]
    pub(crate) fn is_disabled(&self, pc: u64) -> bool {
        self.disabled.contains(&pc)
    }

    pub(crate) fn disable(&mut self, pc: u64) {
        self.disabled.insert(pc);
        self.warmup.remove(&pc);
    }

    /// Returns `1` while warming up a `0x81..=0x83` block for a PC with actively tainted
    /// registers that will promote to `0x84`, and `default_max` otherwise.
    #[cfg(feature = "cranelift")]
    #[inline]
    pub(crate) fn warmup_max_blocks(
        &self,
        pc: u64,
        shadow_mode: u8,
        reg_mask_nz: bool,
        default_max: usize,
    ) -> usize {
        if reg_mask_nz
            && (crate::abi::SHADOW_MODE_BITEXACT_INLINE
                ..crate::abi::SHADOW_MODE_BITEXACT_SPECIALIZED)
                .contains(&shadow_mode)
            && !self.is_disabled(pc)
        {
            1
        } else {
            default_max
        }
    }

    /// Returns `(key_shadow_mode, cap_single_block)`.
    ///
    /// Executes brief single-block Tier-2 iterations in the generic `0x82..=0x83` mode before
    /// promoting `pc` to `0x84` so nested loop-carried accumulators reach steady-state shadow
    /// with zero Tier-0 warm-up instructions.
    pub(crate) fn select(
        &mut self,
        shadow: &gndli_emu::ShadowState,
        pc: u64,
        reg_mask_nz: bool,
    ) -> (u8, bool) {
        if !reg_mask_nz || self.disabled.contains(&pc) {
            return (select_bitexact_key_mode(shadow), false);
        }
        let count = self.warmup.entry(pc).or_insert(0);
        if *count < 4 {
            *count += 1;
            (select_bitexact_key_mode(shadow), true)
        } else {
            (crate::abi::SHADOW_MODE_BITEXACT_SPECIALIZED, false)
        }
    }
}

#[inline]
pub(crate) fn sync_emu_mode<T: Copy + PartialEq>(
    cur: T,
    last: &mut Option<T>,
    active: &mut T,
    explicit: &mut bool,
) {
    if last.is_some_and(|p| p != cur) || (last.is_none() && !*explicit) {
        *active = cur;
        *explicit = false;
    }
    *last = Some(cur);
}

#[cfg(feature = "cranelift")]
pub(crate) fn tier2_into_chain_exits(
    resolved: Vec<crate::tier2_stubs::Tier2ChainExit>,
) -> Vec<crate::runtime::ChainExit> {
    resolved
        .into_iter()
        .map(|e| crate::runtime::ChainExit {
            target_pc: e.target_pc,
            patch_offset: e.patch_offset,
            kind: e.kind,
            fallback_offset: e.fallback_offset,
            linked_target: None,
        })
        .collect()
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
#[inline]
fn starts_with_ci(s: &str, prefix: &str) -> bool {
    s.len() >= prefix.len()
        && s.is_char_boundary(prefix.len())
        && s[..prefix.len()].eq_ignore_ascii_case(prefix)
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
fn is_excl_load_mnemonic(arch: gndli_core::ArchId, mnem: &str) -> bool {
    match arch {
        gndli_core::ArchId::Aarch64 => {
            mnem.eq_ignore_ascii_case("ldxr")
                || mnem.eq_ignore_ascii_case("ldaxr")
                || mnem.eq_ignore_ascii_case("ldxrb")
                || mnem.eq_ignore_ascii_case("ldaxrb")
                || mnem.eq_ignore_ascii_case("ldxrh")
                || mnem.eq_ignore_ascii_case("ldaxrh")
                || mnem.eq_ignore_ascii_case("ldxp")
                || mnem.eq_ignore_ascii_case("ldaxp")
        }
        gndli_core::ArchId::Riscv64 => starts_with_ci(mnem, "lr.w") || starts_with_ci(mnem, "lr.d"),
        gndli_core::ArchId::Arm | gndli_core::ArchId::Thumb => {
            mnem.eq_ignore_ascii_case("ldrex")
                || mnem.eq_ignore_ascii_case("ldrexb")
                || mnem.eq_ignore_ascii_case("ldrexh")
        }
        _ => false,
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
fn is_excl_store_mnemonic(arch: gndli_core::ArchId, mnem: &str) -> bool {
    match arch {
        gndli_core::ArchId::Aarch64 => {
            mnem.eq_ignore_ascii_case("stxr")
                || mnem.eq_ignore_ascii_case("stlxr")
                || mnem.eq_ignore_ascii_case("stxrb")
                || mnem.eq_ignore_ascii_case("stlxrb")
                || mnem.eq_ignore_ascii_case("stxrh")
                || mnem.eq_ignore_ascii_case("stlxrh")
                || mnem.eq_ignore_ascii_case("stxp")
                || mnem.eq_ignore_ascii_case("stlxp")
        }
        gndli_core::ArchId::Riscv64 => starts_with_ci(mnem, "sc.w") || starts_with_ci(mnem, "sc.d"),
        gndli_core::ArchId::Arm | gndli_core::ArchId::Thumb => {
            let base = mnem.split('.').next().unwrap_or(mnem);
            base.eq_ignore_ascii_case("strex")
                || base.eq_ignore_ascii_case("strexb")
                || base.eq_ignore_ascii_case("strexh")
        }
        _ => false,
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
fn early_exit_cbranch_target(
    decoded: &gndli_sleigh::DecodedInst,
    const_space: AddressSpaceId,
) -> Option<u64> {
    if decoded.delay_slot_bytes != 0 || !decoded.context_commits.is_empty() {
        return None;
    }
    let op_count = decoded.ops.len();
    let inst_next = decoded.fallthrough_addr().offset;
    let mut ext_target: Option<u64> = None;
    for (idx, op) in decoded.ops.iter().enumerate() {
        match op.op {
            PcodeOp::Load
            | PcodeOp::Store
            | PcodeOp::CallOther
            | PcodeOp::Call
            | PcodeOp::CallInd
            | PcodeOp::BranchInd
            | PcodeOp::Return => return None,
            PcodeOp::Branch => {
                let target = op.inputs.first()?;
                let intra = target.space == const_space
                    || (idx + 1 < op_count
                        && target.space == decoded.addr.space
                        && target.offset == inst_next);
                if !intra {
                    return None;
                }
            }
            PcodeOp::CBranch => {
                let target = op.inputs.first()?;
                let intra = target.space == const_space
                    || (idx + 1 < op_count
                        && target.space == decoded.addr.space
                        && target.offset == inst_next);
                if !intra {
                    if idx + 1 != op_count
                        || target.space != decoded.addr.space
                        || target.offset == decoded.addr.offset
                        || ext_target.is_some()
                    {
                        return None;
                    }
                    ext_target = Some(target.offset);
                }
            }
            _ => {}
        }
    }
    ext_target
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
fn decoded_terminates_block(
    decoded: &gndli_sleigh::DecodedInst,
    const_space: AddressSpaceId,
) -> bool {
    if decoded.delay_slot_bytes != 0 || !decoded.context_commits.is_empty() {
        return true;
    }
    let inst_next = decoded.fallthrough_addr().offset;
    let op_count = decoded.ops.len();
    for (idx, op) in decoded.ops.iter().enumerate() {
        match op.op {
            PcodeOp::Call | PcodeOp::CallInd | PcodeOp::BranchInd | PcodeOp::Return => return true,
            PcodeOp::Branch | PcodeOp::CBranch => {
                if let Some(target) = op.inputs.first() {
                    if target.space == const_space {
                        continue;
                    }
                    // Allow mid-instruction `goto inst_next` (e.g. x86 `cmovcc`, ARM `IT`).
                    if idx + 1 < op_count
                        && target.space == decoded.addr.space
                        && target.offset == inst_next
                    {
                        continue;
                    }
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

pub(crate) fn is_arm_excl_store_mnem(mnem: &str, is_it_pred: bool) -> bool {
    let base = if is_it_pred {
        let Some((b, cond)) = mnem.split_once('.') else {
            return false;
        };
        if cond.is_empty() {
            return false;
        }
        b
    } else {
        mnem
    };
    base.eq_ignore_ascii_case("strex")
        || base.eq_ignore_ascii_case("strexb")
        || base.eq_ignore_ascii_case("strexh")
}

pub(crate) fn is_callother_named(op: &PcodeInst, isa: &IsaInfo, want: &str) -> bool {
    if op.op != PcodeOp::CallOther {
        return false;
    }
    let uid = op.user_op.or_else(|| {
        op.inputs
            .first()
            .map(|v| gndli_sleigh::UserOpId(v.offset as u32))
    });
    uid.and_then(|u| isa.user_op_name(u)) == Some(want)
}

fn resolve_arm_addr_vn(
    vn: gndli_core::Varnode,
    isa: &IsaInfo,
    aliases: &[(gndli_core::Varnode, u64, u32)],
) -> Option<(u64, u32)> {
    if vn.space == isa.register_space && vn.size == 4 {
        return Some((vn.offset, 0));
    }
    aliases
        .iter()
        .rev()
        .find(|&&(k, _, _)| k == vn)
        .map(|&(_, rn, imm)| (rn, imm))
}

fn track_arm_addr_op(
    op: &PcodeInst,
    isa: &IsaInfo,
    aliases: &mut Vec<(gndli_core::Varnode, u64, u32)>,
) {
    let Some(out) = op.output else {
        return;
    };
    if out.space != isa.unique_space || out.size != 4 {
        return;
    }
    match op.op {
        PcodeOp::Copy => {
            if let Some(&inp) = op.inputs.first()
                && let Some((rn, imm)) = resolve_arm_addr_vn(inp, isa, aliases)
            {
                aliases.push((out, rn, imm));
            }
        }
        PcodeOp::IntAdd => {
            if let (Some(&a), Some(&b)) = (op.inputs.first(), op.inputs.get(1)) {
                if b.space == isa.const_space
                    && let Some((rn, imm)) = resolve_arm_addr_vn(a, isa, aliases)
                {
                    aliases.push((out, rn, imm.wrapping_add(b.offset as u32)));
                } else if a.space == isa.const_space
                    && let Some((rn, imm)) = resolve_arm_addr_vn(b, isa, aliases)
                {
                    aliases.push((out, rn, imm.wrapping_add(a.offset as u32)));
                }
            }
        }
        _ => {}
    }
}

pub(crate) fn reg_overlaps_u32(
    vn: gndli_core::Varnode,
    reg_space: AddressSpaceId,
    rn_off: u64,
) -> bool {
    vn.space == reg_space
        && vn.offset < rn_off.saturating_add(4)
        && rn_off < vn.offset.saturating_add(u64::from(vn.size))
}

pub(crate) fn arm_excl_load_info(dec: &DecodedInst, isa: &IsaInfo) -> Option<(u64, u32, u32)> {
    let is_ld = dec.mnemonic.eq_ignore_ascii_case("ldrex")
        || dec.mnemonic.eq_ignore_ascii_case("ldrexb")
        || dec.mnemonic.eq_ignore_ascii_case("ldrexh");
    if !is_ld || dec.delay_slot_bytes != 0 || !dec.context_commits.is_empty() {
        return None;
    }
    let (mut aliases, mut excl_addr, mut load_info) = (Vec::new(), None, None);
    for op in &dec.ops {
        track_arm_addr_op(op, isa, &mut aliases);
        match op.op {
            PcodeOp::CallOther => {
                if !is_callother_named(op, isa, "ExclusiveAccess") || excl_addr.is_some() {
                    return None;
                }
                excl_addr = Some(resolve_arm_addr_vn(*op.inputs.get(1)?, isa, &aliases)?);
            }
            PcodeOp::Load => {
                let out = op.output?;
                if load_info.is_some()
                    || op.target_space != Some(isa.default_space)
                    || !matches!(out.size, 1 | 2 | 4)
                {
                    return None;
                }
                let (rn, imm) = resolve_arm_addr_vn(*op.inputs.get(1)?, isa, &aliases)?;
                load_info = Some((rn, imm, out.size));
            }
            PcodeOp::Store
            | PcodeOp::Branch
            | PcodeOp::CBranch
            | PcodeOp::Call
            | PcodeOp::CallInd
            | PcodeOp::BranchInd
            | PcodeOp::Return => return None,
            _ => {}
        }
    }
    let (rn, imm, load_bytes) = load_info?;
    if excl_addr != Some((rn, imm))
        || dec.ops.iter().any(|op| {
            op.output
                .is_some_and(|o| reg_overlaps_u32(o, isa.register_space, rn))
        })
    {
        return None;
    }
    Some((rn, imm, load_bytes))
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(crate) fn arm_excl_store_match(
    dec: &DecodedInst,
    isa: &IsaInfo,
    rn_off: u64,
    imm: u32,
    load_bytes: u32,
    is_it_pred: bool,
) -> Option<(Option<usize>, usize, usize)> {
    if !is_arm_excl_store_mnem(&dec.mnemonic, is_it_pred)
        || dec.delay_slot_bytes != 0
        || !dec.context_commits.is_empty()
    {
        return None;
    }
    let inst_next = dec.fallthrough_addr().offset & 0xffff_ffff;
    let is_skip = |op: &PcodeInst| -> bool {
        op.op == PcodeOp::CBranch
            && op
                .inputs
                .first()
                .is_some_and(|t| t.space == dec.addr.space && (t.offset & 0xffff_ffff) == inst_next)
    };
    let (it_cb_idx, body_start) = if is_it_pred {
        let pos = dec.ops.iter().position(is_skip)?;
        if dec.ops[..pos].iter().any(|op| {
            crate::tier1_cache::is_arm_excl_disallowed_op(op.op)
                || op.output.is_some_and(|o| o.space == isa.register_space)
        }) {
            return None;
        }
        (Some(pos), pos + 1)
    } else {
        (None, 0)
    };
    let (mut aliases, mut has_ex, mut not_acc_vn, mut fail_cb_idx, mut store_cnt) =
        (Vec::new(), None, None, None, 0usize);
    for (rel_idx, op) in dec.ops[body_start..].iter().enumerate() {
        let idx = body_start + rel_idx;
        track_arm_addr_op(op, isa, &mut aliases);
        match op.op {
            PcodeOp::CallOther => {
                if !is_callother_named(op, isa, "hasExclusiveAccess") || has_ex.is_some() {
                    return None;
                }
                let out = op.output?;
                if resolve_arm_addr_vn(*op.inputs.get(1)?, isa, &aliases) != Some((rn_off, imm)) {
                    return None;
                }
                has_ex = Some((idx, out));
            }
            PcodeOp::BoolNegate => {
                if let (Some(out), Some(&inp), Some((_, acc))) =
                    (op.output, op.inputs.first(), has_ex)
                    && inp == acc
                {
                    not_acc_vn = Some(out);
                }
            }
            PcodeOp::IntEqual => {
                if let (Some(out), Some(&a), Some(&b), Some((_, acc))) =
                    (op.output, op.inputs.first(), op.inputs.get(1), has_ex)
                    && ((a == acc && b.space == isa.const_space && b.offset == 0)
                        || (b == acc && a.space == isa.const_space && a.offset == 0))
                {
                    not_acc_vn = Some(out);
                }
            }
            PcodeOp::CBranch => {
                if fail_cb_idx.is_some() || !is_skip(op) || op.inputs.get(1).copied() != not_acc_vn
                {
                    return None;
                }
                fail_cb_idx = Some(idx);
            }
            PcodeOp::Store => {
                let (&ptr, &val) = (op.inputs.get(1)?, op.inputs.get(2)?);
                if fail_cb_idx.is_none()
                    || op.target_space != Some(isa.default_space)
                    || ptr.space != isa.unique_space
                    || val.size != load_bytes
                    || resolve_arm_addr_vn(ptr, isa, &aliases) != Some((rn_off, imm))
                {
                    return None;
                }
                store_cnt += 1;
            }
            PcodeOp::Load
            | PcodeOp::Branch
            | PcodeOp::Call
            | PcodeOp::CallInd
            | PcodeOp::BranchInd
            | PcodeOp::Return => return None,
            _ => {}
        }
    }
    let (has_ex_idx, _) = has_ex?;
    (store_cnt == 1).then_some((it_cb_idx, has_ex_idx, fail_cb_idx?))
}
