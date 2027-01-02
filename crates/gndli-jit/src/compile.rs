//! Native Tier-1 / Tier-2 compilation and code-cache installation helpers split from `engine.rs`
//! to keep every source module strictly under `1,200` LOC.

#![cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
use cit::SlabPoolClass;
use gndli_core::{Address, FastSet, MmuMode};
use gndli_emu::Emulator;
use gndli_sleigh::{ContextState, IsaInfo};

use crate::abi::{CompactBlockKey, JitStats};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
use crate::abi::{INTERCEPT_A64_FP_CHECK, INTERCEPT_CALLOTHER};
#[cfg(feature = "cranelift")]
use crate::abi::{SHADOW_MODE_BITEXACT_INLINE, SHADOW_MODE_BITEXACT_SPECIALIZED};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::block_cache::{BlockLookupKey, MAX_CACHED_BLOCK_BYTES, encode_arch_flags};
use crate::block_cache::{PersistentBlockCache, SharedBlockCache};
use crate::code_paging::CodePageTracker;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
use crate::compile_coalesce::coalesce_32bit_le_loads_opt_block;
use crate::error::JitError;
use crate::l1::BlockL1Cache;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
use crate::l1::L1Entry;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::l1::lift_shared_block_with_opts;
#[cfg(feature = "cranelift")]
use crate::l1::{ShadowSpecState, pack_reg_shadow};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
use crate::pcode_opt::LowerPolicy;
use crate::runtime::JitCodeCache;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
use crate::runtime::{InsertBlockOutcome, InsertBlockSpec};
#[cfg(target_arch = "aarch64")]
use crate::tier1_a64::{compile_tier1_scratch_opt, finalize_tier1_relocs_slice};
use crate::tier1_cache::Tier1Scratch;
#[cfg(target_arch = "x86_64")]
use crate::tier1_x86::{compile_tier1_scratch_opt, finalize_tier1_relocs_slice};
#[cfg(feature = "cranelift")]
use crate::tier2_cranelift::{CraneliftCompiler, finalize_tier2_relocs};
use crate::tier2_ibtc::IndirectBranchCache;
use crate::tier2_ras::ReturnAddressStack;
use crate::tiering::{ExecTier, JitConfig};

/// Whether Tier-1 compiles with [`crate::pinned_abi::PinnedGprAbi`] (unified `CallConv::Tail`
/// across BOTH `x86_64` and `aarch64` Linux & macOS for zero-cost `T1 <-> T2` chaining/IBTC/RAS).
pub(crate) const TIER1_USES_PINNED_ABI: bool = cfg!(any(not(target_arch = "aarch64"), unix));

/// Returns `true` when Tier-2 `CallConv::Tail` code can actually be produced, so RAS `sites`
/// and the Tier-2 IBTC should only ever target Tier-2 blocks (never a promotable Tier-1 block).
pub(crate) fn ras_prefer_t2_for(config: &JitConfig, has_cranelift: bool) -> bool {
    #[cfg(feature = "cranelift")]
    {
        config.enable_t2 && has_cranelift && crate::tier2_stubs::HAS_TAIL_CHAIN
    }
    #[cfg(not(feature = "cranelift"))]
    {
        let _cfg = config;
        let _has_cranelift = has_cranelift;
        false
    }
}

/// Mutable handles borrowed from `JitEngine` while compiling and installing a single block.
pub(crate) struct CompileCtx<'a> {
    pub(crate) config: &'a JitConfig,
    pub(crate) stats: &'a mut JitStats,
    pub(crate) cache: &'a mut JitCodeCache,
    pub(crate) l1: &'a mut BlockL1Cache,
    pub(crate) ibtc: &'a mut IndirectBranchCache,
    pub(crate) t1_ibtc: &'a mut IndirectBranchCache,
    pub(crate) ras: &'a mut ReturnAddressStack,
    pub(crate) pinned_abi: crate::pinned_abi::PinnedGprAbi,
    pub(crate) code_pages: &'a mut CodePageTracker,
    pub(crate) unsupported: &'a mut FastSet<(CompactBlockKey, ExecTier)>,
    pub(crate) t1_scratch: &'a mut Tier1Scratch,
    pub(crate) block_cache: &'a mut PersistentBlockCache,
    pub(crate) shared_block_cache: Option<&'a SharedBlockCache>,
    pub(crate) spec_digest: [u8; 32],
    pub(crate) explicit_mmu_mode: bool,
    /// Tier-2 `CallConv::Tail` code can actually be produced (`enable_t2`, Cranelift present,
    /// and tail chaining supported): RAS/IBTC then target only Tier-2 blocks.
    pub(crate) ras_prefer_t2: bool,
    #[cfg(feature = "cranelift")]
    pub(crate) shadow_spec: &'a ShadowSpecState,
    #[cfg(feature = "cranelift")]
    pub(crate) reg_shadow_bits: &'a mut Vec<u8>,
    #[cfg(feature = "cranelift")]
    pub(crate) cranelift: Option<&'a mut CraneliftCompiler>,
    #[cfg(feature = "cranelift")]
    pub(crate) allow_float: bool,
    #[cfg(feature = "cranelift")]
    pub(crate) strict_fp: bool,
    #[cfg(feature = "cranelift")]
    pub(crate) any_float_compiled: &'a mut bool,
    #[cfg(feature = "cranelift")]
    pub(crate) any_rvv_compiled: &'a mut bool,
}

/// Compiles and installs the block at `(start, ctx)` for `tier`, recording its resolved
/// `VA -> PA` code-page mappings for sound selective TLB flushes.
pub(crate) fn compile_and_install(
    cc: &mut CompileCtx<'_>,
    emu: &mut Emulator,
    isa: &IsaInfo,
    key: CompactBlockKey,
    start: Address,
    ctx: ContextState,
    tier: ExecTier,
) -> Result<(), JitError> {
    let mode = MmuMode(key.mmu_mode);
    let paging = emu.mmu().paging_enabled();
    if paging && mode != emu.mmu().current_mmu_mode() {
        return Err(JitError::UnsupportedBlock {
            pc: start.offset,
            reason: "explicit mmu_mode differs from SoftMmu active mode under paging",
        });
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift")))]
    {
        let _config = cc.config;
        let _stats = &*cc.stats;
        let _cache = &*cc.cache;
        let _l1 = &*cc.l1;
        let _ibtc = &*cc.ibtc;
        let _t1_ibtc = &*cc.t1_ibtc;
        let _ras = &*cc.ras;
        let _pinned_abi = cc.pinned_abi;
        let _code_pages = &*cc.code_pages;
        let _unsupported = &*cc.unsupported;
        let _t1_scratch = &*cc.t1_scratch;
        let _block_cache = &*cc.block_cache;
        let _spec_digest = cc.spec_digest;
        let _explicit_mmu_mode = cc.explicit_mmu_mode;
        let _ras_prefer_t2 = cc.ras_prefer_t2;
        let _isa = isa;
        let _ctx = ctx;
        let _tier = tier;
        Ok(())
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
    let inline_callother = (key.intercept_mask & INTERCEPT_CALLOTHER) == 0;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
    let elide_a64_fp_check = (key.intercept_mask & INTERCEPT_A64_FP_CHECK) == 0;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
    let allow_fast_sysregs =
        inline_callother && (key.intercept_mask & crate::abi::ENABLE_FAST_SYSREGS) != 0;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
    match tier {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        ExecTier::Tier1 => {
            let policy = LowerPolicy {
                inline_safe_callothers: inline_callother,
                single_vcpu: cc.config.single_vcpu,
                allow_wide_store: true,
                allow_tier2_ext: true,
                allow_float: false,
                allow_fp_ext: false,
                allow_fma: false,
                strict_fp: false,
                allow_callother_inline: inline_callother,
                allow_csr_inline: true,
                allow_rvv_inline: false,
                allow_avx_gather: false,
                elide_a64_fp_check,
                allow_fast_sysregs: allow_fast_sysregs && key.shadow_mode == 0,
            };
            let tier1_abi = if TIER1_USES_PINNED_ABI && key.shadow_mode == 0 {
                cc.pinned_abi
            } else {
                crate::pinned_abi::PinnedGprAbi::NONE
            };
            let huge_shift = if !paging {
                0
            } else if matches!(
                isa.arch,
                gndli_core::ArchId::Arm | gndli_core::ArchId::Thumb
            ) {
                crate::abi::SECTION_PAGE_SHIFT as u8
            } else {
                crate::abi::HUGE_PAGE_SHIFT as u8
            };
            let cache_enabled = cc.shared_block_cache.as_ref().is_some_and(|sc| {
                sc.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .is_enabled()
            }) || cc.block_cache.is_enabled();
            let lookup_key = cache_enabled.then(|| BlockLookupKey {
                spec_digest: cc.spec_digest,
                entry_pc: start.offset,
                entry_ctx: ctx,
                arch_flags: encode_arch_flags(isa, cc.config.max_block_insns, policy),
            });
            let cached_opt = lookup_key.as_ref().and_then(|lk| {
                let opt = if let Some(sc) = cc.shared_block_cache {
                    let mut guard = sc.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    guard.lookup_with_fetcher(lk, |buf| {
                        emu.mmu()
                            .fetch_bytes(start, buf, true)
                            .is_ok_and(|got| got == buf.len())
                    })?
                } else {
                    cc.block_cache.lookup_with_fetcher(lk, |buf| {
                        emu.mmu()
                            .fetch_bytes(start, buf, true)
                            .is_ok_and(|got| got == buf.len())
                    })?
                };
                if opt
                    .insts
                    .iter()
                    .skip(1)
                    .any(|i| emu.has_breakpoint(Address::new(start.space, i.pc)))
                {
                    return None;
                }
                if paging {
                    let mut rem = opt.byte_len;
                    let mut cursor = start.offset;
                    let mut scratch_buf = [0u8; 64];
                    while rem > 0 {
                        let take = (rem as usize).min(scratch_buf.len());
                        if !emu
                            .mmu_mut()
                            .fetch_bytes_mut(
                                Address::new(start.space, cursor),
                                &mut scratch_buf[..take],
                                true,
                            )
                            .is_ok_and(|got| got == take)
                        {
                            return None;
                        }
                        cursor = cursor.wrapping_add(take as u64);
                        rem -= take as u64;
                    }
                }
                Some(opt)
            });

            let (span, meta, from_disk_cache, fresh_opt, skip_disk_cache, new_ras_sites) =
                if let Some(opt) = cached_opt {
                    let span = opt.byte_len;
                    let (ras_hints, new_sites) =
                        if key.shadow_mode == 0 && cc.config.enable_chaining && !paging {
                            crate::tier2_ras::collect_opt_block_ras_hints(
                                emu,
                                isa,
                                start.space,
                                key,
                                &opt,
                                crate::tier2_ras::RasCollectCtx {
                                    cache: cc.cache,
                                    ras: cc.ras,
                                    active_abi: tier1_abi.id,
                                    prefer_t2: cc.ras_prefer_t2,
                                },
                            )
                        } else {
                            (gndli_core::new_fast_map(), Vec::new())
                        };
                    let meta = match compile_tier1_scratch_opt(
                        cc.t1_scratch,
                        &opt,
                        cc.config.enable_host_pc_map,
                        tier1_abi,
                        &ras_hints,
                        huge_shift,
                    ) {
                        Ok(meta) => meta,
                        Err(err) => {
                            cc.ras.release_reserved(&new_sites);
                            return Err(err);
                        }
                    };
                    (span, meta, true, None, false, new_sites)
                } else {
                    let allow_arm_excl = policy.single_vcpu && policy.inline_safe_callothers;
                    let span = lift_shared_block_with_opts(
                        emu,
                        start,
                        ctx,
                        cc.config.max_block_insns,
                        allow_arm_excl,
                        &mut cc.t1_scratch.insts,
                    )?;
                    let stripped_priv = if !cc.explicit_mmu_mode
                        && policy.inline_safe_callothers
                        && matches!(key.mmu_mode, 1 | 2)
                    {
                        strip_provably_noop_priv_checks(&mut cc.t1_scratch.insts, isa, key.mmu_mode)
                    } else {
                        false
                    };
                    let has_arm_excl =
                        allow_arm_excl && cc.t1_scratch.rewrite_paired_arm_excl(ctx, isa);
                    let mut opt = crate::pcode_opt::optimize_decoded_with_policy(
                        &cc.t1_scratch.insts,
                        ctx,
                        span,
                        isa,
                        crate::pcode_opt::OptOptions::default(),
                        policy,
                    )
                    .ok_or(JitError::UnsupportedBlock {
                        pc: start.offset,
                        reason: "block ineligible for tier1",
                    })?;
                    if has_arm_excl && !cc.t1_scratch.patch_arm_it_strex_opt(key.mmu_mode, &mut opt)
                    {
                        return Err(JitError::UnsupportedBlock {
                            pc: start.offset,
                            reason: "paired ARM IT strex ineligible for tier1",
                        });
                    }
                    if isa.endian == gndli_core::Endianness::Little && opt.addr_mask == 0xffff_ffff
                    {
                        coalesce_32bit_le_loads_opt_block(&mut opt, policy.allow_wide_store);
                    }
                    let (ras_hints, new_sites) =
                        if key.shadow_mode == 0 && cc.config.enable_chaining && !paging {
                            crate::tier2_ras::collect_opt_block_ras_hints(
                                emu,
                                isa,
                                start.space,
                                key,
                                &opt,
                                crate::tier2_ras::RasCollectCtx {
                                    cache: cc.cache,
                                    ras: cc.ras,
                                    active_abi: tier1_abi.id,
                                    prefer_t2: cc.ras_prefer_t2,
                                },
                            )
                        } else {
                            (gndli_core::new_fast_map(), Vec::new())
                        };
                    let meta = match compile_tier1_scratch_opt(
                        cc.t1_scratch,
                        &opt,
                        cc.config.enable_host_pc_map,
                        tier1_abi,
                        &ras_hints,
                        huge_shift,
                    ) {
                        Ok(meta) => meta,
                        Err(err) => {
                            cc.ras.release_reserved(&new_sites);
                            return Err(err);
                        }
                    };
                    (
                        span,
                        meta,
                        false,
                        Some(opt),
                        stripped_priv || has_arm_excl,
                        new_sites,
                    )
                };
            release_on_err(
                cc.ras,
                &new_ras_sites,
                cc.code_pages.resolve_ranges_into(
                    emu,
                    mode,
                    start.space,
                    (key.pc, span),
                    &[],
                    &mut cc.t1_scratch.resolved_pages,
                ),
            )?;
            let flushes_before = cc.stats.flushes;
            let evicted = evict_remapped_before_install(cc, mode);
            release_on_err(cc.ras, &new_ras_sites, evicted)?;
            cc.t1_scratch.prelink_rx.clear();
            cc.t1_scratch.prelink_targets.clear();
            let t1_abi_id = tier1_abi.id;
            for pe in &cc.t1_scratch.pending_exits {
                if let Some((dst_key, dst_ck, rx_addr)) = cc.cache.prelink_target_rx(
                    key,
                    ExecTier::Tier1,
                    t1_abi_id,
                    pe.target_pc,
                    pe.target_ctx_w0_xor,
                ) {
                    cc.t1_scratch.prelink_rx.push(Some(rx_addr));
                    cc.t1_scratch.prelink_targets.push(Some((dst_key, dst_ck)));
                } else {
                    cc.t1_scratch.prelink_rx.push(None);
                    cc.t1_scratch.prelink_targets.push(None);
                }
            }
            let code = cc.t1_scratch.asm.code();
            let pending_exits = &cc.t1_scratch.pending_exits;
            let prelink_rx = &cc.t1_scratch.prelink_rx;
            let (slot, resolved_exits, alloc_flushed) = release_on_err(
                cc.ras,
                &new_ras_sites,
                cc.cache.alloc_slot_checked(
                    code.len(),
                    ExecTier::Tier1,
                    SlabPoolClass::Hot,
                    cc.stats,
                    |dst, rx, flushed| {
                        let targets = if flushed { &[] } else { prelink_rx.as_slice() };
                        finalize_tier1_relocs_slice(dst, rx, code, pending_exits, targets)
                    },
                ),
            )?;
            if alloc_flushed {
                cc.t1_scratch.prelink_targets.clear();
            }
            let ctx_deltas: Vec<(usize, u32)> = resolved_exits
                .iter()
                .enumerate()
                .filter_map(|(i, e)| (e.target_ctx_w0_xor != 0).then_some((i, e.target_ctx_w0_xor)))
                .collect();
            let prelink_targets = &cc.t1_scratch.prelink_targets;
            let chain_exits: Vec<crate::runtime::ChainExit> = resolved_exits
                .into_iter()
                .enumerate()
                .map(|(i, e)| crate::runtime::ChainExit {
                    target_pc: e.target_pc,
                    patch_offset: e.patch_offset,
                    kind: e.kind,
                    fallback_offset: e.fallback_offset,
                    linked_target: if e.prelinked {
                        prelink_targets.get(i).copied().flatten().map(|(k, _)| k)
                    } else {
                        None
                    },
                })
                .collect();
            let spec = InsertBlockSpec {
                key,
                tier: ExecTier::Tier1,
                byte_len: span,
                insn_count: meta.insn_count,
                pcode_ops: meta.opt_op_count,
                min_regs_bytes: meta.min_regs_bytes,
                min_unique_bytes: meta.min_unique_bytes,
                slot,
                trap_sites: if cc.config.enable_host_pc_map {
                    core::mem::take(&mut cc.t1_scratch.trap_sites)
                } else {
                    Vec::new()
                },
                hook_site: Some(meta.hook_site),
                chain_exits,
                extra_ranges: Vec::new(),
            };
            let outcome = release_on_err(
                cc.ras,
                &new_ras_sites,
                cc.cache.insert_block_detailed(spec, t1_abi_id, cc.stats),
            )?;
            sync_after_install(cc, key, outcome, flushes_before, new_ras_sites);
            let mut has_a64_excl = false;
            if !from_disk_cache && cc.config.single_vcpu && isa.arch == gndli_core::ArchId::Aarch64
            {
                cc.t1_scratch.record_a64_excl_exits(
                    key.mmu_mode,
                    usize::from(meta.insn_count),
                    isa,
                );
                has_a64_excl = !cc.t1_scratch.a64_excl_tmp.is_empty();
            }
            if let (Some(lk), Some(opt)) = (lookup_key.as_ref(), fresh_opt.as_ref())
                && !has_a64_excl
                && !skip_disk_cache
                && span > 0
                && (span as usize) <= MAX_CACHED_BLOCK_BYTES
                && !emu.has_breakpoint(Address::new(start.space, opt.fallthrough_pc))
            {
                let mut code_bytes = vec![0u8; span as usize];
                if emu
                    .mmu()
                    .fetch_bytes(start, &mut code_bytes, true)
                    .is_ok_and(|got| got == code_bytes.len())
                {
                    if let Some(sc) = cc.shared_block_cache {
                        sc.lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .insert(lk, &code_bytes, opt);
                    } else {
                        cc.block_cache.insert(lk, &code_bytes, opt);
                    }
                }
            }
            cc.code_pages
                .record_resolved(mode, paging, &cc.t1_scratch.resolved_pages);
            if let Err(err) = emu.mmu_mut().mark_code_range(start, span) {
                return Err(JitError::Emulator(format!(
                    "mark_code_range failed: {err:?}"
                )));
            }
            for (exit_idx, delta) in ctx_deltas {
                cc.cache.register_exit_ctx_delta(key, exit_idx, delta);
            }
            cc.cache
                .finalize_prelinked_outgoing(key, &cc.t1_scratch.prelink_targets, cc.stats);
            cc.stats.tier1_compiles = cc.stats.tier1_compiles.saturating_add(1);
            Ok(())
        }
        #[cfg(feature = "cranelift")]
        ExecTier::Tier2 => {
            let Some(compiler_ref) = cc.cranelift.as_deref() else {
                return Ok(());
            };
            let host_has_fma = compiler_ref.host_fp_caps().has_fma;
            let shadow_inline = (SHADOW_MODE_BITEXACT_INLINE..=SHADOW_MODE_BITEXACT_SPECIALIZED)
                .contains(&key.shadow_mode);
            let def_sb = crate::superblock::SuperBlockConfig::default();
            let sb_cfg = crate::superblock::SuperBlockConfig {
                max_insns: cc.config.max_block_insns,
                max_blocks: cc.shadow_spec.warmup_max_blocks(
                    key.pc,
                    key.shadow_mode,
                    emu.reg_shadow_nonzero_mask() != 0,
                    def_sb.max_blocks,
                ),
                policy: LowerPolicy {
                    inline_safe_callothers: inline_callother,
                    single_vcpu: cc.config.single_vcpu,
                    allow_wide_store: !shadow_inline,
                    allow_tier2_ext: !shadow_inline,
                    allow_float: !shadow_inline && cc.allow_float,
                    allow_fp_ext: !shadow_inline && cc.allow_float,
                    allow_fma: !shadow_inline && cc.allow_float && host_has_fma,
                    strict_fp: cc.strict_fp,
                    allow_callother_inline: inline_callother && !shadow_inline,
                    allow_csr_inline: !shadow_inline,
                    allow_rvv_inline: inline_callother && !shadow_inline,
                    allow_avx_gather: !shadow_inline,
                    elide_a64_fp_check,
                    allow_fast_sysregs: allow_fast_sysregs && !shadow_inline,
                },
            };
            const MAX_HEAL_TARGET_OPS: usize = 160;
            let cache_ref = &*cc.cache;
            let mut sb = crate::superblock::trace_superblock_with_filter(
                emu,
                start,
                ctx,
                isa,
                sb_cfg,
                |pc| {
                    let mut tk = key;
                    tk.pc = pc;
                    match cache_ref.get(&tk) {
                        Some(b) if b.tier == ExecTier::Tier2 => {
                            if b.covers_pc(key.pc) || b.pcode_ops > MAX_HEAL_TARGET_OPS {
                                crate::superblock::TargetFilter::SkipHard
                            } else {
                                crate::superblock::TargetFilter::SkipHealable
                            }
                        }
                        _ => crate::superblock::TargetFilter::Allow,
                    }
                },
            )?;
            // When direct Tier-2 (`!enable_t1`) traces a purely acyclic multi-block region,
            // truncate in-place to node 0 (zero re-trace cost) so cold prologues and one-shot
            // setup paths never waste Cranelift compile time on dead branches or duplicated tails.
            if !cc.config.enable_t1
                && !shadow_inline
                && sb.nodes.len() > 1
                && sb.nodes.iter().all(|n| n.loop_weight == 1)
            {
                truncate_acyclic_superblock_to_entry(&mut sb);
            }
            if !shadow_inline {
                let do_32le =
                    isa.endian == gndli_core::Endianness::Little && sb.addr_mask == 0xffff_ffff;
                optimize_superblock_post_trace(&mut sb, do_32le, sb_cfg.policy.allow_wide_store);
            }
            let sb_has_float = sb.has_float;
            let sb_has_rvv = sb.has_rvv;
            if shadow_inline && !crate::tier2_shadow::superblock_supports_inline_shadow(&sb) {
                return Err(JitError::UnsupportedBlock {
                    pc: start.offset,
                    reason: "block ineligible for inline BitExact shadow",
                });
            }
            let entry_sh = if key.shadow_mode == SHADOW_MODE_BITEXACT_SPECIALIZED {
                let n = emu.shadow().reg_shadow.len();
                pack_reg_shadow(emu.shadow(), n, cc.reg_shadow_bits);
                Some(cc.reg_shadow_bits.as_slice())
            } else {
                None
            };
            let tier2_abi = if key.shadow_mode == 0 {
                cc.pinned_abi
            } else {
                crate::pinned_abi::PinnedGprAbi::NONE
            };
            let (ras_hints, new_ras_sites) =
                if key.shadow_mode == 0 && cc.config.enable_chaining && !paging {
                    crate::tier2_ras::collect_superblock_ras_hints(
                        emu,
                        isa,
                        start.space,
                        key,
                        &sb,
                        crate::tier2_ras::RasCollectCtx {
                            cache: cc.cache,
                            ras: cc.ras,
                            active_abi: tier2_abi.id,
                            prefer_t2: cc.ras_prefer_t2,
                        },
                    )
                } else {
                    (gndli_core::new_fast_map(), Vec::new())
                };
            let Some(compiler) = cc.cranelift.as_deref_mut() else {
                cc.ras.release_reserved(&new_ras_sites);
                return Ok(());
            };
            compiler.set_enable_huge_tlb(paging);
            let artifact = match compiler.compile_superblock(
                &sb,
                key.shadow_mode,
                entry_sh,
                cc.config.enable_host_pc_map,
                tier2_abi,
                ras_hints,
            ) {
                Ok(artifact) => artifact,
                Err(err) => {
                    cc.ras.release_reserved(&new_ras_sites);
                    return Err(err);
                }
            };
            let installed_abi = if artifact.uses_pinned_abi {
                tier2_abi.id
            } else {
                crate::pinned_abi::PinnedAbiId::None
            };
            let extra_ranges: Vec<(u64, u64)> = artifact
                .covered_ranges
                .iter()
                .copied()
                .filter(|&(r_pc, r_len)| !(r_pc == key.pc && r_len == artifact.primary_byte_len))
                .collect();
            release_on_err(
                cc.ras,
                &new_ras_sites,
                cc.code_pages.resolve_ranges_into(
                    emu,
                    mode,
                    start.space,
                    (key.pc, artifact.primary_byte_len),
                    &extra_ranges,
                    &mut cc.t1_scratch.resolved_pages,
                ),
            )?;
            let flushes_before = cc.stats.flushes;
            let evicted = evict_remapped_before_install(cc, mode);
            release_on_err(cc.ras, &new_ras_sites, evicted)?;
            let (slot, resolved_exits) = release_on_err(
                cc.ras,
                &new_ras_sites,
                cc.cache.alloc_slot(
                    artifact.total_len(),
                    ExecTier::Tier2,
                    SlabPoolClass::Hot,
                    cc.stats,
                    |dst, rx| finalize_tier2_relocs(dst, rx, &artifact),
                ),
            )?;
            let ctx_deltas: Vec<(usize, u32)> = resolved_exits
                .iter()
                .enumerate()
                .filter_map(|(i, e)| (e.target_ctx_w0_xor != 0).then_some((i, e.target_ctx_w0_xor)))
                .collect();
            let chain_exits = crate::l1::tier2_into_chain_exits(resolved_exits);
            let covered_ranges = artifact.covered_ranges;
            let spec = InsertBlockSpec {
                key,
                tier: ExecTier::Tier2,
                byte_len: artifact.primary_byte_len,
                insn_count: artifact.insn_count,
                pcode_ops: artifact.opt_op_count,
                min_regs_bytes: artifact.min_regs_bytes,
                min_unique_bytes: artifact.min_unique_bytes,
                slot,
                trap_sites: artifact.trap_sites,
                hook_site: None,
                chain_exits,
                extra_ranges,
            };
            let outcome = release_on_err(
                cc.ras,
                &new_ras_sites,
                cc.cache
                    .insert_block_detailed(spec, installed_abi, cc.stats),
            )?;
            sync_after_install(cc, key, outcome, flushes_before, new_ras_sites);
            if cc.config.single_vcpu && isa.arch == gndli_core::ArchId::Aarch64 {
                record_superblock_a64_excl_exits(
                    emu,
                    isa,
                    start.space,
                    ctx,
                    key.mmu_mode,
                    &sb,
                    cc.t1_scratch,
                );
            }
            if sb_has_float {
                *cc.any_float_compiled = true;
            }
            if sb_has_rvv {
                *cc.any_rvv_compiled = true;
            }
            cc.code_pages
                .record_resolved(mode, paging, &cc.t1_scratch.resolved_pages);
            for (r_pc, r_len) in covered_ranges {
                let r_addr = Address::new(start.space, r_pc);
                if let Err(err) = emu.mmu_mut().mark_code_range(r_addr, r_len) {
                    return Err(JitError::Emulator(format!(
                        "mark_code_range failed: {err:?}"
                    )));
                }
            }
            for (exit_idx, delta) in ctx_deltas {
                cc.cache.register_exit_ctx_delta(key, exit_idx, delta);
            }
            cc.cache.link_outgoing(key, cc.stats);
            cc.stats.tier2_compiles = cc.stats.tier2_compiles.saturating_add(1);
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Returns RAS callsite ids reserved for a block whose installation failed, then propagates `res`.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
fn release_on_err<T>(
    ras: &mut ReturnAddressStack,
    reserved: &[(CompactBlockKey, u32)],
    res: Result<T, JitError>,
) -> Result<T, JitError> {
    if res.is_err() {
        ras.release_reserved(reserved);
    }
    res
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
fn sync_after_install(
    cc: &mut CompileCtx<'_>,
    key: CompactBlockKey,
    outcome: InsertBlockOutcome,
    flushes_before: u64,
    new_ras_sites: Vec<(CompactBlockKey, u32)>,
) {
    let active_ras_abi = cc.pinned_abi.id;
    if cc.stats.flushes != flushes_before {
        cc.code_pages.clear_after_cache_flush();
        cc.unsupported.clear();
        cc.l1.clear();
        cc.ibtc.clear();
        cc.t1_ibtc.clear();
        cc.ras.reset_after_alloc_flush(
            key,
            &new_ras_sites,
            cc.cache,
            active_ras_abi,
            cc.ras_prefer_t2,
        );
        cc.t1_scratch.a64_excl_exits.clear();
        cc.t1_scratch.arm_excl_exits.clear();
        #[cfg(feature = "cranelift")]
        {
            *cc.any_float_compiled = false;
            *cc.any_rvv_compiled = false;
        }
        return;
    }
    cc.ras.commit_owner_sites(
        key,
        new_ras_sites,
        cc.cache,
        active_ras_abi,
        cc.ras_prefer_t2,
    );
    let replaced_rx = outcome.replaced.map(|old| old.rx_addr);
    if let Some(blk) = cc.cache.get(&key) {
        let ras_rx = if blk.pinned_abi == active_ras_abi
            && (blk.tier == ExecTier::Tier2 || !cc.ras_prefer_t2)
        {
            blk.rx_addr()
        } else {
            0
        };
        cc.ras
            .on_block_installed(key, ras_rx, cc.cache.has_breakpoint(key.pc), replaced_rx);
    }
    if let Some(old) = outcome.replaced {
        #[cfg(feature = "cranelift")]
        if old.tier == ExecTier::Tier2 {
            cc.ibtc.evict_rx(key.pc, old.rx_addr);
        }
        #[cfg(any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", feature = "cranelift")
        ))]
        cc.t1_ibtc.evict_rx(key.pc, old.rx_addr);
        #[cfg(all(target_arch = "aarch64", not(feature = "cranelift")))]
        {
            let _old_tier = old.tier;
            let _old_rx = old.rx_addr;
            cc.t1_ibtc.clear();
        }
        #[cfg(all(
            not(target_arch = "x86_64"),
            not(target_arch = "aarch64"),
            not(feature = "cranelift")
        ))]
        {
            let _old_tier = old.tier;
            let _old_rx = old.rx_addr;
        }
        if let Some(blk) = cc.cache.get(&key) {
            let hits = if blk.tier == ExecTier::Tier2 {
                u64::MAX
            } else {
                cc.cache.hit_count(&key)
            };
            cc.l1.insert(
                cc.cache.inv_epoch(),
                key,
                L1Entry {
                    cpt_handle: blk.cpt_handle,
                    tier: blk.tier,
                    pinned_abi: blk.pinned_abi,
                    insn_count: blk.insn_count,
                    pcode_ops: blk.pcode_ops,
                    min_regs_bytes: blk.min_regs_bytes,
                    min_unique_bytes: blk.min_unique_bytes,
                    hits,
                },
            );
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
fn evict_remapped_before_install(cc: &mut CompileCtx<'_>, mode: MmuMode) -> Result<(), JitError> {
    let remapped = cc
        .code_pages
        .find_remapped(mode, &cc.t1_scratch.resolved_pages);
    if remapped.is_empty() {
        return Ok(());
    }
    let flushes_before = cc.stats.flushes;
    let removed = cc
        .cache
        .invalidate_pages_in_mode(mode.raw(), &remapped, cc.stats)?;
    if cc.stats.flushes != flushes_before {
        cc.code_pages.clear_after_cache_flush();
        cc.unsupported.clear();
        // RAS ids already baked into the in-flight block are reseeded by `sync_after_install`
        // (`reset_after_alloc_flush`); the flush bumps `inv_epoch`, forcing a full refresh.
        cc.ras.clear_ring();
        cc.t1_scratch.a64_excl_exits.clear();
        cc.t1_scratch.arm_excl_exits.clear();
        #[cfg(feature = "cranelift")]
        {
            *cc.any_float_compiled = false;
            *cc.any_rvv_compiled = false;
        }
    } else {
        let mode_raw = mode.raw();
        for &pfn in &remapped {
            cc.code_pages.remove_page_in_mode(mode_raw, pfn);
        }
        cc.unsupported.retain(|(k, _)| {
            k.mmu_mode != mode_raw || remapped.binary_search(&(k.pc >> 12)).is_err()
        });
        if removed > 0 {
            cc.l1.clear();
            cc.ras.on_pages_invalidated();
        }
    }
    Ok(())
}

#[cfg(feature = "cranelift")]
fn record_superblock_a64_excl_exits(
    emu: &mut Emulator,
    isa: &IsaInfo,
    space: gndli_core::AddressSpaceId,
    ctx: ContextState,
    mmu_mode: u8,
    sb: &crate::superblock::SuperBlock,
    scratch: &mut Tier1Scratch,
) {
    use crate::pcode_opt::{OptInstKind, OptOp};
    for node in &sb.nodes {
        let n = node.opt.insts.len();
        if n < 2 {
            continue;
        }
        let has_mid_bail = node.opt.insts[..n - 1].iter().any(|inst| {
            matches!(
                &inst.kind,
                OptInstKind::Ops { ops, .. }
                    if matches!(ops.last(), Some(OptOp::BailIfNonZero { .. }))
            )
        });
        if !has_mid_bail {
            continue;
        }
        scratch.insts.clear();
        let mut ok = true;
        for inst in &node.opt.insts {
            if let Ok(dec) = emu.decode_at_shared(Address::new(space, inst.pc), ctx) {
                scratch.insts.push(dec);
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            scratch.record_a64_excl_exits(mmu_mode, scratch.insts.len(), isa);
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const A64_PRIV_CHECK_NAME: &str = "__gndli_a64_priv_check";
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const PRIV_CHECK_NAME: &str = "__gndli_priv_check";

/// Returns `true` when `op` is a leading synthetic `__gndli_a64_priv_check` or
/// `__gndli_priv_check` `CallOther` that is guaranteed never to violate any `PrivGuard` at
/// `mmu_mode` (`1` = `NonSecure` EL1/S/SVC, `2` = `NonSecure` EL2/HS).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn is_provably_noop_priv_check(op: &gndli_sleigh::PcodeInst, isa: &IsaInfo, mmu_mode: u8) -> bool {
    if op.op != gndli_sleigh::PcodeOp::CallOther
        || op.output.is_some()
        || !matches!(mmu_mode, 1 | 2)
    {
        return false;
    }
    let uid = op.user_op.or_else(|| {
        op.inputs
            .first()
            .map(|v| gndli_sleigh::UserOpId(v.offset as u32))
    });
    let Some(name) = uid.and_then(|u| isa.user_op_name(u)) else {
        return false;
    };
    let Some(meta_vn) = op.inputs.get(1) else {
        return false;
    };
    if meta_vn.space != isa.const_space {
        return false;
    }
    let meta = meta_vn.offset;
    if name == A64_PRIV_CHECK_NAME {
        let min_no_cnt = (meta & 0xff) as u8;
        let min_with_cnt = ((meta >> 8) & 0xff) as u8;
        if mmu_mode == 1 {
            min_no_cnt <= 1 && min_with_cnt <= 1 && (meta & ((1 << 16) | (1 << 17))) == 0
        } else {
            min_no_cnt <= 2 && min_with_cnt <= 2
        }
    } else if name == PRIV_CHECK_NAME {
        let bit = 1u64 << mmu_mode;
        let deny_no_cnt = meta & 0x0f;
        let deny_with_cnt = (meta >> 4) & 0x0f;
        if (deny_no_cnt & bit) != 0 || (deny_with_cnt & bit) != 0 {
            return false;
        }
        !(mmu_mode == 1 && (meta & ((1 << 8) | (1 << 9))) != 0)
    } else {
        false
    }
}

/// Replaces any `DecodedInst` in `insts` whose leading op is a provably-no-op privilege check
/// with a cloned copy omitting index `0` (never mutating `Emulator`'s shared decode cache).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn strip_provably_noop_priv_checks(
    insts: &mut [std::sync::Arc<gndli_sleigh::DecodedInst>],
    isa: &IsaInfo,
    mmu_mode: u8,
) -> bool {
    let mut stripped = false;
    for slot in insts.iter_mut() {
        if slot
            .ops
            .first()
            .is_some_and(|op| is_provably_noop_priv_check(op, isa, mmu_mode))
        {
            let mut cloned = (**slot).clone();
            let _removed = cloned.ops.remove(0);
            *slot = std::sync::Arc::new(cloned);
            stripped = true;
        }
    }
    stripped
}

#[cfg(feature = "cranelift")]
fn truncate_acyclic_superblock_to_entry(sb: &mut crate::superblock::SuperBlock) {
    use crate::pcode_opt::{OptInstKind, OptOp};

    // Keep the unconditional single-path spine `0 -> 1 -> ... -> keep - 1` (stopping at the
    // first conditional branch or non-linear edge) so straight-line startup/call stubs compile
    // as one function without pulling in untaken branch arms.
    let mut keep = 1usize;
    while keep < sb.nodes.len() {
        let prev = &sb.nodes[keep - 1];
        let ends_cbranch = prev.opt.insts.last().is_some_and(|i| {
            matches!(
                &i.kind,
                OptInstKind::Ops { ops, .. }
                    if ops.iter().any(|op| matches!(op, OptOp::CBranch { .. }))
            )
        });
        if ends_cbranch || prev.succs.as_slice() != [keep] || sb.nodes[keep].in_edge_count != 1 {
            break;
        }
        keep += 1;
    }
    if keep == sb.nodes.len() {
        return;
    }
    sb.nodes.truncate(keep);
    sb.rpo.clear();
    let mut total_ops = 0usize;
    let mut min_regs = 0usize;
    let mut min_uniq = 0usize;
    let mut ranges = Vec::with_capacity(keep);
    let mut flags = crate::tier2_mem_ext::SbOpFlags::default();
    for (idx, n) in sb.nodes.iter_mut().enumerate() {
        sb.rpo.push(idx);
        if idx + 1 == keep {
            n.succs.clear();
        }
        n.in_edge_count = 1;
        n.rpo_pos = idx;
        n.hoist_forward_budget = false;
        n.entry_budget = n.opt.insts.len() as u64;
        total_ops = total_ops.saturating_add(n.opt.opt_op_count);
        min_regs = min_regs.max(n.opt.min_regs_bytes);
        min_uniq = min_uniq.max(n.opt.min_unique_bytes);
        ranges.push((n.opt.entry_pc, n.opt.byte_len));
        for inst in &n.opt.insts {
            if let OptInstKind::Ops { ops, .. } = &inst.kind {
                flags.scan_ops(ops);
            }
        }
    }
    sb.total_opt_ops = total_ops;
    sb.min_regs_bytes = min_regs;
    sb.min_unique_bytes = min_uniq;
    sb.primary_byte_len = sb.nodes[0].opt.byte_len;
    sb.covered_ranges = crate::tier2_mem_ext::merge_covered_ranges(ranges);
    sb.has_load_ram = flags.has_load_ram;
    sb.has_store_ram = flags.has_store_ram;
    sb.has_float = flags.has_float;
    sb.has_callother_inline = flags.has_callother_inline;
    sb.has_rvv = flags.has_rvv;
    sb.needs_unique_ptr |= flags.needs_unique_ptr;
}

#[cfg(feature = "cranelift")]
fn optimize_superblock_post_trace(
    sb: &mut crate::superblock::SuperBlock,
    do_32le: bool,
    allow_wide_pair: bool,
) {
    let mut total_ops = 0usize;
    let mut min_uniq = sb.min_unique_bytes;
    for node in &mut sb.nodes {
        if do_32le {
            coalesce_32bit_le_loads_opt_block(&mut node.opt, allow_wide_pair);
            if node.loop_weight == 1 {
                crate::code_paging::simplify_opt_block_algebra(&mut node.opt);
            }
        }
        total_ops = total_ops.saturating_add(node.opt.opt_op_count);
        min_uniq = min_uniq.max(node.opt.min_unique_bytes);
    }
    sb.total_opt_ops = total_ops;
    sb.min_unique_bytes = min_uniq;
}

#[cfg(feature = "cranelift")]
pub(crate) use crate::tier2_lower_helpers::simplify_alu_op;
