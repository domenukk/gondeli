// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounded deterministic BFS superblock tracing and host-ready Wasm compilation unit builders.

#![cfg(feature = "cit-runtime")]

use std::collections::{BTreeSet, VecDeque};
use std::sync::Arc;

use cit::wasm::BuiltWasmJitModule;
use gndli_core::{Address, AddressSpaceId, Endianness};
use gndli_emu::Emulator;
use gndli_lift::BasicBlock;
use gndli_sleigh::{ContextState, DecodedInst, IsaInfo, PcodeOp};

use crate::error::JitError;
use crate::pcode_opt::{
    LowerPolicy, OptBlock, OptInstKind, OptOp, OptOptions, optimize_block,
    optimize_decoded_with_policy,
};

use super::emit::EmitInternalOpts;
use super::pin::is_inst_supported;
use super::{BuiltUnitModule, WasmCompileOptions, build_wasm_unit_module};

const MAX_BLOCKS_CAP: usize = 32;
const MAX_INSNS_CAP: usize = 256;
const MAX_TRACE_DISTANCE: u64 = 1024 * 1024;
const MAX_INST_SPAN: usize = 64;
const MAX_INLINE_LEAF_CALL_INSNS: usize = 16;

/// Contiguous guest virtual-address byte range covered by a compiled Wasm unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WasmCodeRange {
    /// Start guest PC of the covered byte range (inclusive).
    pub start: u64,
    /// Length in bytes of the covered byte range.
    pub len: u64,
}

/// Host-ready compiled WebAssembly JIT unit (single block, self-loop, or superblock).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WasmCompiledUnit {
    /// Entry guest PC (`blocks[0].entry_pc`).
    pub entry_pc: u64,
    /// Low 32-bit word of the entry decoder context (`blocks[0].entry_ctx.words[0]`).
    pub ctx_w0: u32,
    /// Deterministic WebAssembly 2.0 binary module exporting `run(regs_base, ctx_base) -> i32`.
    pub wasm_bytes: Vec<u8>,
    /// Total compiled guest instruction count across all included blocks.
    pub insn_count: u32,
    /// Minimum required byte length of the guest register buffer at `regs_base`.
    pub min_regs_bytes: u32,
    /// Minimum required byte length of the `unique` scratch buffer at `ctx.unique_base`.
    pub min_unique_bytes: u32,
    /// Sorted, merged guest code byte ranges covered by the compiled instructions.
    pub covered_ranges: Vec<WasmCodeRange>,
    /// Sorted, deduplicated external direct-branch and fall-through target PCs.
    pub exit_targets: Vec<u64>,
    /// Number of basic blocks compiled into this unit (`1..=16`).
    pub block_count: u32,
    /// `true` when at least one in-Wasm backward edge (`k <= i`, including `0 -> 0`) was emitted.
    pub has_self_loop: bool,
    /// `true` when the emitted module reads `wasm_ctx_off::TLB_BASE` (`SIZE_WITH_TLB` required).
    pub uses_tlb: bool,
}

struct TracedBlock {
    start: u64,
    end: u64,
    insts: Vec<Arc<DecodedInst>>,
}

struct InteriorSplit {
    block_idx: usize,
    inst_idx: usize,
}

struct TraceMeta {
    default_space: AddressSpaceId,
    const_space: AddressSpaceId,
    addr_mask: u64,
    entry_pc: u64,
    start_ctx: ContextState,
}

/// Compiles a pre-optimized slice of basic blocks into a single deterministic `.wasm` module.
///
/// `blocks[0]` is always the entry block. Subsequent blocks are deduplicated by `entry_pc` (first
/// wins) and skipped if empty, mismatched in `entry_ctx.words[0]` or `addr_mask`, or beyond the
/// clamped `max_superblock_blocks` (`1..=16`) / `max_superblock_insns` (`1..=128`) bounds.
///
/// # Errors
/// Returns [`JitError::UnsupportedBlock`] if `blocks` is empty or `blocks[0].insts` is empty,
/// [`JitError::InvalidBlock`] if any instruction index is out of range, or [`JitError::WasmBuild`]
/// if module encoding fails.
pub fn compile_opt_superblock_to_wasm(
    blocks: &[OptBlock],
    opts: WasmCompileOptions,
) -> Result<BuiltWasmJitModule, JitError> {
    let selected = select_opt_blocks(blocks, opts)?;
    let built = build_wasm_unit_module(&selected, opts, EmitInternalOpts::default())?;
    Ok(built.module)
}

/// Optimizes and compiles a slice of [`BasicBlock`]s into a single deterministic `.wasm` module.
///
/// # Errors
/// Returns [`JitError::UnsupportedBlock`] if `blocks` is empty or `blocks[0]` cannot be normalized
/// (e.g. empty or big-endian), [`JitError::InvalidBlock`] if any instruction index is out of range,
/// or [`JitError::WasmBuild`] if module encoding fails.
pub fn compile_superblock_to_wasm(
    blocks: &[BasicBlock],
    isa: &IsaInfo,
    opts: WasmCompileOptions,
) -> Result<BuiltWasmJitModule, JitError> {
    let Some(first) = blocks.first() else {
        return Err(JitError::UnsupportedBlock {
            pc: 0,
            reason: "empty superblock",
        });
    };
    let entry_pc = first.insts.first().map_or(0, |i| i.decoded.addr.offset);
    let opt_cfg = OptOptions::default();
    let max_blocks = opts.max_superblock_blocks.clamp(1, MAX_BLOCKS_CAP);
    let mut optimized = Vec::with_capacity(blocks.len().min(max_blocks));
    for (idx, block) in blocks.iter().enumerate() {
        if let Some(opt) = optimize_block(block, isa, opt_cfg) {
            optimized.push(opt);
        } else if idx == 0 {
            return Err(JitError::UnsupportedBlock {
                pc: entry_pc,
                reason: "block ineligible for wasm jit",
            });
        }
    }
    compile_opt_superblock_to_wasm(&optimized, opts)
}

/// Compiles a pre-optimized slice of basic blocks into a host-ready [`WasmCompiledUnit`] carrying
/// merged `covered_ranges`, deduplicated `exit_targets`, and buffer sizing metadata.
///
/// # Errors
/// Returns [`JitError::UnsupportedBlock`] if `blocks` is empty or `blocks[0].insts` is empty,
/// [`JitError::InvalidBlock`] if any instruction index is out of range, or [`JitError::WasmBuild`]
/// if module encoding fails.
// PUBLIC-SDK: Re-exported by `gndli_jit` for external Wasm JIT host callers and integration tests.
pub fn compile_opt_unit_for_host(
    blocks: &[OptBlock],
    opts: WasmCompileOptions,
) -> Result<WasmCompiledUnit, JitError> {
    let selected = select_opt_blocks(blocks, opts)?;
    let built = build_wasm_unit_module(&selected, opts, EmitInternalOpts::default())?;
    Ok(assemble_compiled_unit(&selected, built, opts.enable_tlb))
}

/// Compiled host module pairing the `cit` [`BuiltWasmJitModule`] (ready for
/// `WasmJitArena::publish`) with its decoded [`WasmCompiledUnit`] metadata.
#[cfg(target_family = "wasm")]
pub(crate) struct CompiledHostModule {
    pub(crate) module: BuiltWasmJitModule,
    pub(crate) unit: WasmCompiledUnit,
}

/// Traces up to `opts.max_superblock_blocks` / `opts.max_superblock_insns` starting at
/// `(entry_pc, ctx_w0)` via deterministic BFS over `emu`'s shared decode cache (stopping at
/// breakpoints, indirect branches, calls/returns, context changes, and decode failures) and
/// compiles the resulting unit into a host-ready [`WasmCompiledUnit`].
///
/// Works identically on native hosts and `wasm32-unknown-unknown`.
///
/// # Errors
/// Returns [`JitError::UnsupportedBlock`] if the ISA is big-endian, a breakpoint is set at
/// `entry_pc`, decoding fails at `entry_pc`, or the leading instruction is unsupported by the Wasm
/// backend; propagates [`JitError::WasmBuild`] on module encoding failure.
pub fn compile_block_for_host(
    emu: &mut Emulator,
    entry_pc: u64,
    ctx_w0: u32,
    opts: WasmCompileOptions,
) -> Result<WasmCompiledUnit, JitError> {
    let (selected_meta, built) = compile_traced_unit(emu, entry_pc, ctx_w0, opts, false)?;
    Ok(finalize_compiled_unit(
        selected_meta,
        built,
        opts.enable_tlb,
    ))
}

#[cfg(target_family = "wasm")]
pub(crate) fn compile_built_unit_for_host(
    emu: &mut Emulator,
    entry_pc: u64,
    ctx_w0: u32,
    opts: WasmCompileOptions,
) -> Result<CompiledHostModule, JitError> {
    let (selected_meta, built) = compile_traced_unit(emu, entry_pc, ctx_w0, opts, true)?;
    let module = built.module.clone();
    let unit = finalize_compiled_unit(selected_meta, built, opts.enable_tlb);
    Ok(CompiledHostModule { module, unit })
}

struct SelectedUnitMeta {
    entry_pc: u64,
    ctx_w0: u32,
    insn_count: u32,
    min_regs_bytes: u32,
    min_unique_bytes: u32,
    covered_ranges: Vec<WasmCodeRange>,
    block_count: u32,
}

fn collect_selected_meta(selected: &[&OptBlock]) -> SelectedUnitMeta {
    let first = selected[0];
    let mut insn_count = 0usize;
    let mut min_regs_bytes = 0usize;
    let mut min_unique_bytes = 0usize;
    let mut raw_ranges = Vec::new();
    for blk in selected {
        insn_count = insn_count.saturating_add(blk.insts.len());
        min_regs_bytes = min_regs_bytes.max(blk.min_regs_bytes);
        min_unique_bytes = min_unique_bytes.max(blk.min_unique_bytes);
        for inst in &blk.insts {
            let len = inst.fallthrough_pc.wrapping_sub(inst.pc) & blk.addr_mask;
            if len > 0 {
                raw_ranges.push(WasmCodeRange {
                    start: inst.pc,
                    len,
                });
            }
        }
    }
    SelectedUnitMeta {
        entry_pc: first.entry_pc,
        ctx_w0: first.entry_ctx.words[0],
        insn_count: u32::try_from(insn_count).unwrap_or(u32::MAX),
        min_regs_bytes: u32::try_from(min_regs_bytes).unwrap_or(u32::MAX),
        min_unique_bytes: u32::try_from(min_unique_bytes).unwrap_or(u32::MAX),
        covered_ranges: merge_code_ranges(raw_ranges),
        block_count: selected.len() as u32,
    }
}

fn finalize_compiled_unit(
    meta: SelectedUnitMeta,
    built: BuiltUnitModule,
    uses_tlb: bool,
) -> WasmCompiledUnit {
    WasmCompiledUnit {
        entry_pc: meta.entry_pc,
        ctx_w0: meta.ctx_w0,
        wasm_bytes: built.module.wasm_bytes,
        insn_count: meta.insn_count,
        min_regs_bytes: meta.min_regs_bytes,
        min_unique_bytes: meta.min_unique_bytes,
        covered_ranges: meta.covered_ranges,
        exit_targets: built.exit_targets,
        block_count: meta.block_count,
        has_self_loop: built.has_self_loop,
        uses_tlb,
    }
}

fn compile_traced_unit(
    emu: &mut Emulator,
    entry_pc: u64,
    ctx_w0: u32,
    opts: WasmCompileOptions,
    assume_tlb_non_null: bool,
) -> Result<(SelectedUnitMeta, BuiltUnitModule), JitError> {
    let info = emu.isa_info();
    let default_space = info.default_space;
    let const_space = info.const_space;
    let addr_bits = info.addr_bits;
    let endian = info.endian;
    if endian != Endianness::Little {
        return Err(JitError::UnsupportedBlock {
            pc: entry_pc,
            reason: "big-endian isa unsupported by wasm jit",
        });
    }
    let addr_mask = if addr_bits >= 64 {
        u64::MAX
    } else if addr_bits == 0 {
        return Err(JitError::UnsupportedBlock {
            pc: entry_pc,
            reason: "invalid isa address width",
        });
    } else {
        (1u64 << addr_bits) - 1
    };
    let masked_entry = entry_pc & addr_mask;
    let start_addr = Address::new(default_space, masked_entry);
    if emu.has_breakpoint(start_addr) {
        return Err(JitError::UnsupportedBlock {
            pc: masked_entry,
            reason: "breakpoint at block entry",
        });
    }

    let mut start_ctx = emu.context();
    start_ctx.words[0] = ctx_w0;
    let meta = TraceMeta {
        default_space,
        const_space,
        addr_mask,
        entry_pc: masked_entry,
        start_ctx,
    };

    let (traced, call_return_pcs) = trace_blocks_bfs(emu, &meta, opts)?;
    let fp_cfg = emu.cpu().fp;
    let strict_fp = fp_cfg.strict_softfloat && opts.strict_fp;
    let fp_allowed = matches!(
        fp_cfg.rounding_mode,
        gndli_emu::RoundingMode::NearestTiesToEven
    ) && !fp_cfg.ftz
        && !fp_cfg.daz
        && !fp_cfg.default_nan
        && !strict_fp;
    let mut emit_opts = opts;
    emit_opts.strict_fp = strict_fp;
    let isa = emu.isa_info();
    let opt_cfg = OptOptions::default();
    let policy = if emit_opts.enable_extensions {
        LowerPolicy {
            inline_safe_callothers: true,
            single_vcpu: true,
            allow_wide_store: emit_opts.enable_tlb,
            allow_tier2_ext: true,
            allow_float: fp_allowed,
            allow_fp_ext: fp_allowed,
            allow_fma: false,
            strict_fp,
            allow_callother_inline: false,
            allow_csr_inline: false,
            allow_rvv_inline: false,
            allow_avx_gather: false,
            elide_a64_fp_check: false,
            allow_fast_sysregs: false,
        }
    } else {
        LowerPolicy::default()
    };
    let mut opt_blocks = Vec::with_capacity(traced.len());
    for (idx, blk) in traced.iter().enumerate() {
        let span = blk.end.wrapping_sub(blk.start) & addr_mask;
        let mut opt =
            optimize_decoded_with_policy(&blk.insts, start_ctx, span, isa, opt_cfg, policy);
        // If `allow_fp_ext` packed a scalar-compatible SSE/NEON instruction into an unsupported
        // `VecFloat`/`FloatExt` op, fall back to `allow_fp_ext: false` when that keeps more
        // leading supported instructions.
        if policy.allow_fp_ext && opt.as_ref().is_some_and(has_unsupported_vec_or_fp_ext) {
            let fb_policy = LowerPolicy {
                allow_fp_ext: false,
                ..policy
            };
            if let Some(fb) =
                optimize_decoded_with_policy(&blk.insts, start_ctx, span, isa, opt_cfg, fb_policy)
                && count_leading_supported(&fb) > opt.as_ref().map_or(0, count_leading_supported)
            {
                opt = Some(fb);
            }
        }
        let Some(opt) = opt else {
            if idx == 0 {
                return Err(JitError::UnsupportedBlock {
                    pc: masked_entry,
                    reason: "block ineligible for wasm jit",
                });
            }
            continue;
        };
        let entry_ok = opt
            .insts
            .first()
            .is_some_and(|i| is_inst_supported(&i.kind));
        if !entry_ok {
            if idx == 0 {
                return Err(JitError::UnsupportedBlock {
                    pc: masked_entry,
                    reason: "leading instruction unsupported by wasm jit",
                });
            }
            continue;
        }
        opt_blocks.push(opt);
    }
    let selected = select_opt_blocks(&opt_blocks, emit_opts)?;
    let meta = collect_selected_meta(&selected);
    let internal = EmitInternalOpts {
        assume_tlb_non_null,
        call_return_pcs: &call_return_pcs,
    };
    let built = build_wasm_unit_module(&selected, emit_opts, internal)?;
    Ok((meta, built))
}

fn has_unsupported_vec_or_fp_ext(opt: &OptBlock) -> bool {
    opt.insts.iter().any(|inst| {
        let OptInstKind::Ops { ops, .. } = &inst.kind else {
            return false;
        };
        ops.iter().any(|op| {
            matches!(op, OptOp::VecFloat { .. })
                || matches!(
                    op,
                    OptOp::FloatExt { kind, b, .. }
                        if !(super::float::is_float_ext_supported(*kind) && b.is_some())
                )
        })
    })
}

fn count_leading_supported(opt: &OptBlock) -> usize {
    opt.insts
        .iter()
        .take_while(|i| is_inst_supported(&i.kind))
        .count()
}

fn select_opt_blocks(
    blocks: &[OptBlock],
    opts: WasmCompileOptions,
) -> Result<Vec<&OptBlock>, JitError> {
    let Some(first) = blocks.first() else {
        return Err(JitError::UnsupportedBlock {
            pc: 0,
            reason: "empty superblock",
        });
    };
    if first.insts.is_empty() {
        return Err(JitError::UnsupportedBlock {
            pc: first.entry_pc,
            reason: "empty optimized block",
        });
    }
    let max_blocks = opts.max_superblock_blocks.clamp(1, MAX_BLOCKS_CAP);
    let max_insns = opts.max_superblock_insns.clamp(1, MAX_INSNS_CAP);
    let entry_w0 = first.entry_ctx.words[0];
    let addr_mask = first.addr_mask;

    let mut selected = Vec::with_capacity(blocks.len().min(max_blocks));
    let mut seen = BTreeSet::new();
    selected.push(first);
    seen.insert(first.entry_pc);
    let mut total_insns = first.insts.len();

    for blk in blocks.iter().skip(1) {
        if selected.len() >= max_blocks {
            break;
        }
        if blk.insts.is_empty()
            || blk.entry_ctx.words[0] != entry_w0
            || blk.addr_mask != addr_mask
            || !seen.insert(blk.entry_pc)
        {
            continue;
        }
        if total_insns.saturating_add(blk.insts.len()) > max_insns {
            continue;
        }
        total_insns = total_insns.saturating_add(blk.insts.len());
        selected.push(blk);
    }

    for blk in &selected {
        for inst in &blk.insts {
            if usize::from(inst.insn_index) >= blk.insts.len() {
                return Err(JitError::InvalidBlock {
                    pc: blk.entry_pc,
                    detail: format!(
                        "instruction index {} out of range for block of length {}",
                        inst.insn_index,
                        blk.insts.len()
                    ),
                });
            }
        }
    }
    Ok(selected)
}

fn assemble_compiled_unit(
    selected: &[&OptBlock],
    built: BuiltUnitModule,
    uses_tlb: bool,
) -> WasmCompiledUnit {
    let first = selected[0];
    let mut insn_count = 0usize;
    let mut min_regs_bytes = 0usize;
    let mut min_unique_bytes = 0usize;
    let mut raw_ranges = Vec::new();

    for blk in selected {
        insn_count = insn_count.saturating_add(blk.insts.len());
        min_regs_bytes = min_regs_bytes.max(blk.min_regs_bytes);
        min_unique_bytes = min_unique_bytes.max(blk.min_unique_bytes);
        for inst in &blk.insts {
            let len = inst.fallthrough_pc.wrapping_sub(inst.pc) & blk.addr_mask;
            if len > 0 {
                raw_ranges.push(WasmCodeRange {
                    start: inst.pc,
                    len,
                });
            }
        }
    }

    WasmCompiledUnit {
        entry_pc: first.entry_pc,
        ctx_w0: first.entry_ctx.words[0],
        wasm_bytes: built.module.wasm_bytes,
        insn_count: u32::try_from(insn_count).unwrap_or(u32::MAX),
        min_regs_bytes: u32::try_from(min_regs_bytes).unwrap_or(u32::MAX),
        min_unique_bytes: u32::try_from(min_unique_bytes).unwrap_or(u32::MAX),
        covered_ranges: merge_code_ranges(raw_ranges),
        exit_targets: built.exit_targets,
        block_count: selected.len() as u32,
        has_self_loop: built.has_self_loop,
        uses_tlb,
    }
}

fn merge_code_ranges(mut ranges: Vec<WasmCodeRange>) -> Vec<WasmCodeRange> {
    ranges.retain(|r| r.len > 0);
    ranges.sort_unstable_by(|a, b| a.start.cmp(&b.start).then(a.len.cmp(&b.len)));
    let mut merged: Vec<WasmCodeRange> = Vec::with_capacity(ranges.len());
    for range in ranges {
        if let Some(last) = merged.last_mut() {
            let last_end = u128::from(last.start) + u128::from(last.len);
            let cur_start = u128::from(range.start);
            if cur_start <= last_end {
                let cur_end = cur_start + u128::from(range.len);
                if cur_end > last_end {
                    let new_len = cur_end - u128::from(last.start);
                    last.len = u64::try_from(new_len).unwrap_or(u64::MAX);
                }
                continue;
            }
        }
        merged.push(range);
    }
    merged
}

fn trace_blocks_bfs(
    emu: &mut Emulator,
    meta: &TraceMeta,
    opts: WasmCompileOptions,
) -> Result<(Vec<TracedBlock>, Vec<u64>), JitError> {
    let max_blocks = opts.max_superblock_blocks.clamp(1, MAX_BLOCKS_CAP);
    let max_insns = opts.max_superblock_insns.clamp(1, MAX_INSNS_CAP);

    let entry_blk = lift_traced_block(emu, meta, meta.entry_pc, max_insns)?;
    let mut total_insns = entry_blk.insts.len();
    let mut blocks = Vec::with_capacity(max_blocks);
    let mut seen = BTreeSet::new();
    let mut call_returns = BTreeSet::new();
    let mut queue = VecDeque::new();
    seen.insert(meta.entry_pc);
    enqueue_targets(emu, &entry_blk, meta, &seen, &mut queue, &mut call_returns);
    blocks.push(entry_blk);

    while blocks.len() < max_blocks {
        let Some(target_pc) = queue.pop_front() else {
            break;
        };
        if seen.contains(&target_pc) {
            continue;
        }
        if let Some(split) = find_interior_inst(&blocks, target_pc, meta.addr_mask) {
            let tail_insts = blocks[split.block_idx].insts.split_off(split.inst_idx);
            let tail_end = blocks[split.block_idx].end;
            blocks[split.block_idx].end = target_pc;
            blocks.push(TracedBlock {
                start: target_pc,
                end: tail_end,
                insts: tail_insts,
            });
            seen.insert(target_pc);
            continue;
        }
        if total_insns >= max_insns {
            continue;
        }
        let target_addr = Address::new(meta.default_space, target_pc);
        if emu.has_breakpoint(target_addr) {
            seen.insert(target_pc);
            continue;
        }
        let budget = max_insns - total_insns;
        let Ok(mut blk) = lift_traced_block(emu, meta, target_pc, budget) else {
            seen.insert(target_pc);
            continue;
        };
        if let Some(cut) = blk.insts.iter().enumerate().skip(1).find_map(|(k, dec)| {
            seen.contains(&(dec.addr.offset & meta.addr_mask))
                .then_some(k)
        }) {
            blk.end = blk.insts[cut].addr.offset & meta.addr_mask;
            blk.insts.truncate(cut);
        }
        if blk.insts.is_empty() || blk.insts.len() > budget {
            seen.insert(target_pc);
            continue;
        }
        total_insns = total_insns.saturating_add(blk.insts.len());
        seen.insert(target_pc);
        enqueue_targets(emu, &blk, meta, &seen, &mut queue, &mut call_returns);
        blocks.push(blk);
    }
    let ret_pcs: Vec<u64> = call_returns.into_iter().collect();
    Ok((blocks, ret_pcs))
}

fn lift_traced_block(
    emu: &mut Emulator,
    meta: &TraceMeta,
    start_pc: u64,
    max_insns: usize,
) -> Result<TracedBlock, JitError> {
    let mut insts: Vec<Arc<DecodedInst>> = Vec::with_capacity(8);
    let mut cur_pc = start_pc;
    let mut cur_ctx = meta.start_ctx;

    for _ in 0..max_insns.max(1) {
        let cur_addr = Address::new(meta.default_space, cur_pc);
        if emu.has_breakpoint(cur_addr) {
            break;
        }
        let decoded = match emu.decode_at_shared(cur_addr, cur_ctx) {
            Ok(d) => d,
            Err(_exit) if !insts.is_empty() => break,
            Err(_exit) => {
                return Err(JitError::UnsupportedBlock {
                    pc: start_pc,
                    reason: "decode failed at block entry",
                });
            }
        };
        let span = usize::from(decoded.len).saturating_add(usize::from(decoded.delay_slot_bytes));
        if span == 0 || span > MAX_INST_SPAN {
            break;
        }
        let next_pc = decoded.fallthrough_addr().offset & meta.addr_mask;
        let next_ctx = decoded.next_context;
        let is_term = decoded_terminates_block(&decoded, meta.const_space);
        insts.push(decoded);
        cur_pc = next_pc;
        cur_ctx = next_ctx;
        if is_term || next_ctx != meta.start_ctx {
            break;
        }
    }

    let Some(last) = insts.last() else {
        return Err(JitError::UnsupportedBlock {
            pc: start_pc,
            reason: "empty lifted block",
        });
    };
    let end = last.fallthrough_addr().offset & meta.addr_mask;
    Ok(TracedBlock {
        start: start_pc,
        end,
        insts,
    })
}

fn find_interior_inst(
    blocks: &[TracedBlock],
    target_pc: u64,
    addr_mask: u64,
) -> Option<InteriorSplit> {
    for (block_idx, blk) in blocks.iter().enumerate() {
        for (inst_idx, dec) in blk.insts.iter().enumerate().skip(1) {
            if (dec.addr.offset & addr_mask) == target_pc {
                return Some(InteriorSplit {
                    block_idx,
                    inst_idx,
                });
            }
        }
    }
    None
}

fn is_small_leaf_callee(emu: &mut Emulator, meta: &TraceMeta, target_pc: u64) -> bool {
    let target_addr = Address::new(meta.default_space, target_pc);
    if emu.has_breakpoint(target_addr) {
        return false;
    }
    let Ok(blk) = lift_traced_block(emu, meta, target_pc, MAX_INLINE_LEAF_CALL_INSNS + 1) else {
        return false;
    };
    if blk.insts.is_empty() || blk.insts.len() > MAX_INLINE_LEAF_CALL_INSNS {
        return false;
    }
    let Some(last) = blk.insts.last() else {
        return false;
    };
    last.next_context == meta.start_ctx
        && last.delay_slot_bytes == 0
        && last
            .ops
            .iter()
            .any(|op| matches!(op.op, PcodeOp::Return | PcodeOp::BranchInd))
}

fn enqueue_targets(
    emu: &mut Emulator,
    blk: &TracedBlock,
    meta: &TraceMeta,
    seen: &BTreeSet<u64>,
    queue: &mut VecDeque<u64>,
    call_returns: &mut BTreeSet<u64>,
) {
    let Some(dec) = blk.insts.last() else {
        return;
    };
    if dec.next_context != meta.start_ctx || dec.delay_slot_bytes != 0 {
        return;
    }
    if dec.ops.iter().any(|op| {
        matches!(
            op.op,
            PcodeOp::CallInd | PcodeOp::Return | PcodeOp::BranchInd
        )
    }) {
        return;
    }
    let mut push = |pc: u64| {
        let masked = pc & meta.addr_mask;
        if !seen.contains(&masked) && masked.abs_diff(meta.entry_pc) <= MAX_TRACE_DISTANCE {
            queue.push_back(masked);
        }
    };
    let mut uncond_ext = false;
    let mut saw_intra_fallthrough = false;
    let inst_next = dec.fallthrough_addr().offset & meta.addr_mask;
    let op_count = dec.ops.len();
    for (idx, op) in dec.ops.iter().enumerate() {
        if op.op == PcodeOp::Call
            && let Some(target) = op.inputs.first()
            && target.space == dec.addr.space
        {
            let callee = target.offset & meta.addr_mask;
            // Only trace small single-block leaf callees so multi-block functions are not
            // duplicated across every caller superblock.
            if callee.abs_diff(meta.entry_pc) <= MAX_TRACE_DISTANCE
                && inst_next.abs_diff(meta.entry_pc) <= MAX_TRACE_DISTANCE
                && is_small_leaf_callee(emu, meta, callee)
            {
                call_returns.insert(inst_next);
                push(inst_next);
                push(callee);
            }
            uncond_ext = true;
            continue;
        }
        if matches!(op.op, PcodeOp::Branch | PcodeOp::CBranch)
            && let Some(target) = op.inputs.first()
        {
            if target.space == meta.const_space {
                let bits = target.size.clamp(1, 8) * 8;
                let delta = if bits == 64 {
                    target.offset as i64
                } else {
                    let shift = 64 - bits;
                    ((target.offset << shift) as i64) >> shift
                };
                if i128::from(idx as u64) + i128::from(delta) == i128::from(op_count as u64) {
                    saw_intra_fallthrough = true;
                }
                continue;
            }
            if target.space == dec.addr.space {
                if idx + 1 < op_count && (target.offset & meta.addr_mask) == inst_next {
                    saw_intra_fallthrough = true;
                    continue;
                }
                push(target.offset);
                if op.op == PcodeOp::Branch && idx + 1 == op_count && !saw_intra_fallthrough {
                    uncond_ext = true;
                }
            }
        }
    }
    if !uncond_ext {
        push(inst_next);
    }
}

fn decoded_terminates_block(decoded: &DecodedInst, const_space: AddressSpaceId) -> bool {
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
