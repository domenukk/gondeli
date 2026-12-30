//! Native Tier-1 / Tier-2 compilation and code-cache installation helpers split from `engine.rs`
//! to keep every source module strictly under `1,200` LOC.

#![cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
use cit::SlabPoolClass;
use gndli_core::{Address, FastSet, MmuMode};
use gndli_emu::Emulator;
use gndli_sleigh::{ContextState, IsaInfo};

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
use crate::abi::INTERCEPT_CALLOTHER;
use crate::abi::{CompactBlockKey, JitStats};
#[cfg(feature = "cranelift")]
use crate::abi::{SHADOW_MODE_BITEXACT_INLINE, SHADOW_MODE_BITEXACT_SPECIALIZED};
use crate::code_paging::CodePageTracker;
use crate::error::JitError;
use crate::l1::BlockL1Cache;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
use crate::l1::L1Entry;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use crate::l1::lift_shared_block_into;
#[cfg(feature = "cranelift")]
use crate::l1::{ShadowSpecState, pack_reg_shadow};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
use crate::pcode_opt::LowerPolicy;
use crate::runtime::JitCodeCache;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
use crate::runtime::{InsertBlockOutcome, InsertBlockSpec};
#[cfg(target_arch = "aarch64")]
use crate::tier1_a64::{compile_tier1_scratch_insts, finalize_tier1_relocs_slice};
use crate::tier1_cache::Tier1Scratch;
#[cfg(target_arch = "x86_64")]
use crate::tier1_x86::{compile_tier1_scratch_insts, finalize_tier1_relocs_slice};
#[cfg(feature = "cranelift")]
use crate::tier2_cranelift::{CraneliftCompiler, finalize_tier2_relocs};
use crate::tier2_ibtc::IndirectBranchCache;
use crate::tiering::{ExecTier, JitConfig};

/// Mutable handles borrowed from `JitEngine` while compiling and installing a single block.
pub(crate) struct CompileCtx<'a> {
    pub(crate) config: &'a JitConfig,
    pub(crate) stats: &'a mut JitStats,
    pub(crate) cache: &'a mut JitCodeCache,
    pub(crate) l1: &'a mut BlockL1Cache,
    pub(crate) ibtc: &'a mut IndirectBranchCache,
    pub(crate) t1_ibtc: &'a mut IndirectBranchCache,
    pub(crate) code_pages: &'a mut CodePageTracker,
    pub(crate) unsupported: &'a mut FastSet<(CompactBlockKey, ExecTier)>,
    pub(crate) t1_scratch: &'a mut Tier1Scratch,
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
        let _code_pages = &*cc.code_pages;
        let _unsupported = &*cc.unsupported;
        let _t1_scratch = &*cc.t1_scratch;
        let _isa = isa;
        let _ctx = ctx;
        let _tier = tier;
        Ok(())
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
    let inline_callother = (key.intercept_mask & INTERCEPT_CALLOTHER) == 0;
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
    match tier {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        ExecTier::Tier1 => {
            let span = lift_shared_block_into(
                emu,
                start,
                ctx,
                cc.config.max_block_insns,
                &mut cc.t1_scratch.insts,
            )?;
            let policy = LowerPolicy {
                inline_safe_callothers: inline_callother,
                single_vcpu: cc.config.single_vcpu,
                allow_wide_store: true,
                allow_tier2_ext: true,
                allow_float: false,
                allow_fp_ext: false,
                allow_fma: false,
                strict_fp: false,
            };
            let meta = compile_tier1_scratch_insts(
                cc.t1_scratch,
                ctx,
                span,
                isa,
                policy,
                cc.config.enable_host_pc_map,
            )?;
            CodePageTracker::resolve_ranges_into(
                emu,
                start.space,
                start.offset,
                (key.pc, span),
                &[],
                &mut cc.t1_scratch.resolved_pages,
            )?;
            evict_remapped_before_install(cc, mode)?;
            let flushes_before = cc.stats.flushes;
            let code = cc.t1_scratch.asm.code();
            let pending_exits = &cc.t1_scratch.pending_exits;
            let (slot, resolved_exits) = cc.cache.alloc_slot(
                code.len(),
                ExecTier::Tier1,
                SlabPoolClass::Cold,
                cc.stats,
                |dst, rx| finalize_tier1_relocs_slice(dst, rx, code, pending_exits),
            )?;
            let ctx_deltas: Vec<(usize, u32)> = resolved_exits
                .iter()
                .enumerate()
                .filter_map(|(i, e)| (e.target_ctx_w0_xor != 0).then_some((i, e.target_ctx_w0_xor)))
                .collect();
            let chain_exits = crate::l1::into_chain_exits(resolved_exits);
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
            let outcome = cc.cache.insert_block_detailed(spec, cc.stats)?;
            sync_after_install(cc, key, outcome, flushes_before);
            if cc.config.single_vcpu && isa.arch == gndli_core::ArchId::Aarch64 {
                cc.t1_scratch.record_a64_excl_exits(
                    key.mmu_mode,
                    usize::from(meta.insn_count),
                    isa,
                );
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
            cc.cache.link_outgoing(key, cc.stats);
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
                },
            };
            const MAX_HEAL_TARGET_OPS: usize = 160;
            let cache_ref = &*cc.cache;
            let sb = crate::superblock::trace_superblock_with_filter(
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
            let sb_has_float = sb.has_float;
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
            let Some(compiler) = cc.cranelift.as_deref_mut() else {
                return Ok(());
            };
            let artifact = compiler.compile_superblock(
                &sb,
                key.shadow_mode,
                entry_sh,
                cc.config.enable_host_pc_map,
            )?;
            let extra_ranges: Vec<(u64, u64)> = artifact
                .covered_ranges
                .iter()
                .copied()
                .filter(|&(r_pc, r_len)| !(r_pc == key.pc && r_len == artifact.primary_byte_len))
                .collect();
            CodePageTracker::resolve_ranges_into(
                emu,
                start.space,
                start.offset,
                (key.pc, artifact.primary_byte_len),
                &extra_ranges,
                &mut cc.t1_scratch.resolved_pages,
            )?;
            evict_remapped_before_install(cc, mode)?;
            let flushes_before = cc.stats.flushes;
            let (slot, resolved_exits) = cc.cache.alloc_slot(
                artifact.total_len(),
                ExecTier::Tier2,
                SlabPoolClass::Hot,
                cc.stats,
                |dst, rx| finalize_tier2_relocs(dst, rx, &artifact),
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
            let outcome = cc.cache.insert_block_detailed(spec, cc.stats)?;
            sync_after_install(cc, key, outcome, flushes_before);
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

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
fn sync_after_install(
    cc: &mut CompileCtx<'_>,
    key: CompactBlockKey,
    outcome: InsertBlockOutcome,
    flushes_before: u64,
) {
    if cc.stats.flushes != flushes_before {
        cc.code_pages.clear_after_cache_flush();
        cc.unsupported.clear();
        cc.l1.clear();
        cc.ibtc.clear();
        cc.t1_ibtc.clear();
        cc.t1_scratch.a64_excl_exits.clear();
        #[cfg(feature = "cranelift")]
        {
            *cc.any_float_compiled = false;
        }
        return;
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
        cc.t1_scratch.a64_excl_exits.clear();
        #[cfg(feature = "cranelift")]
        {
            *cc.any_float_compiled = false;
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
