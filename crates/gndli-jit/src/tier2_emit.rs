//! Cranelift IR emission helpers, disjoint `AliasRegion` setup, host-tuned 8-byte-bucket
//! `PinnedRegs`, per-instruction `UniqueVars`, fallback overlap-safe `RegCache`, and Tier-2
//! superblock transfer/exit lowering (`J1`/`J2`/`J4`).

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use std::borrow::Cow;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    AliasRegionData, Block as ClifBlock, FuncRef, InstBuilder, MemFlagsData, SigRef, Value, types,
};
use cranelift_frontend::{FunctionBuilder, Variable};
use gndli_core::{FastMap, FastSet, new_fast_map, new_fast_set};

use crate::abi::{JitExitReason, ctx_off};
use crate::pcode_opt::{OptDest, OptInst, OptInstKind, OptOp, OptOperand, width_mask};
use crate::superblock::SuperBlock;
use crate::tier2_alu::mask_val;
use crate::tier2_lazy::LazyFlags;
use crate::tier2_mem::{AddrBases, CachedTlbEntry, MruTlb, invalidate_cached_reg};
use crate::tier2_shadow::ShadowEnv;

/// Maximum number of 8-byte-aligned register qword buckets promoted to whole-function SSA
/// `Variable`s, tuned per host ISA to avoid Cranelift register spills (`J4`).
#[cfg(target_arch = "aarch64")]
pub(crate) const MAX_PINNED_QWORDS: usize = 20;
/// Maximum number of 4-byte-aligned register dword buckets pinned for 32-bit guest ISAs.
#[cfg(target_arch = "aarch64")]
pub(crate) const MAX_PINNED_DWORDS: usize = 20;
/// Maximum number of 8-byte-aligned register qword buckets promoted to whole-function SSA
/// `Variable`s, tuned per host ISA to avoid Cranelift register spills (`J4`).
#[cfg(not(target_arch = "aarch64"))]
pub(crate) const MAX_PINNED_QWORDS: usize = 8;
/// Maximum number of 4-byte-aligned register dword buckets pinned for 32-bit guest ISAs so
/// independent GPRs (`r0..r15`) never share a packed 64-bit bucket with shift/mask chains.
#[cfg(not(target_arch = "aarch64"))]
pub(crate) const MAX_PINNED_DWORDS: usize = 10;

/// Five disjoint Cranelift `AliasRegion` `MemFlagsData` descriptors.
#[derive(Clone, Copy)]
pub(crate) struct RegionFlags {
    pub(crate) vm: MemFlagsData,
    /// Read-only `JitContext` fields (`regs_ptr`, `unique_ptr`, `helper_table`, `tlb_read/write`)
    /// so Cranelift can hoist or rematerialize them without stealing hot-loop registers.
    pub(crate) vm_ro: MemFlagsData,
    pub(crate) regs: MemFlagsData,
    pub(crate) unique: MemFlagsData,
    pub(crate) tlb: MemFlagsData,
    pub(crate) mem: MemFlagsData,
}

#[derive(Clone, Copy)]
pub(crate) struct HelperSigs {
    pub(crate) mem_load: SigRef,
    pub(crate) mem_store: SigRef,
    pub(crate) space_load: SigRef,
    pub(crate) space_store: SigRef,
    pub(crate) store_pair: SigRef,
    pub(crate) zero_cache_line: SigRef,
    pub(crate) load_pair: SigRef,
    pub(crate) store_quad: SigRef,
    pub(crate) store_span: SigRef,
    pub(crate) udiv128: SigRef,
}

/// One 8-byte-aligned guest register qword bucket pinned to a Cranelift SSA `Variable` across
/// the entire superblock (and across internal loop back-edges).
#[derive(Clone, Copy)]
pub(crate) struct PinnedBucket {
    pub(crate) var: Variable,
    /// When `true`, writes in `loop_weight == 1` nodes also store straight through to `regs_ptr`
    /// so the bucket is omitted from `pinned_written` and never forces cold-exit reloads inside
    /// inner loops (e.g. prologue-initialized loop bounds/pointers).
    pub(crate) write_through: bool,
}

/// Static plan of 8-byte-aligned register qwords eligible for whole-function SSA pinning.
pub(crate) struct PinPlan {
    /// Sorted list of `(bucket_index, written)` pairs (`bucket_index = byte_offset >> pin_shift`).
    pub(crate) buckets: Vec<(u32, bool)>,
    /// Subset of `buckets` written strictly outside loops (`loop_weight == 1`) that write through
    /// to `regs_ptr` on store instead of flushing on every cold exit.
    pub(crate) write_through: FastSet<u32>,
    /// Log2 byte width of each pinned bucket (`2` for 32-bit guest ISAs, `3` for 64-bit).
    pub(crate) pin_shift: u8,
    /// Minimum `regs_ptr` byte length required to safely load/store every pinned bucket.
    pub(crate) min_regs_bytes: usize,
}

#[cfg(test)]
pub(crate) fn compute_pin_plan_superblock(sb: &SuperBlock) -> PinPlan {
    compute_pin_plan_superblock_ext(sb, false)
}

/// Selects up to [`MAX_PINNED_QWORDS`] (64-bit ISA) or [`MAX_PINNED_DWORDS`] (32-bit ISA)
/// aligned register buckets across `sb`, prioritizing most-frequently accessed non-flag buckets
/// first (`J4`), skipping buckets straddled by wider or unaligned register accesses, and
/// optionally skipping single-use buckets (`cnt <= 1`) inside acyclic superblocks where
/// `RegCache` already avoids redundant spills.
pub(crate) fn compute_pin_plan_superblock_ext(sb: &SuperBlock, skip_acyclic_once: bool) -> PinPlan {
    let pin_shift: u8 = if sb.addr_mask <= 0xFFFF_FFFF { 2 } else { 3 };
    let bucket_bytes = 1u32 << pin_shift;
    let lane_mask = bucket_bytes - 1;
    let max_buckets = if pin_shift == 2 {
        MAX_PINNED_DWORDS
    } else {
        MAX_PINNED_QWORDS
    };
    let flag_buckets: FastSet<u32> = sb.flag_bytes.iter().map(|&b| b >> pin_shift).collect();
    let mut flag_written_buckets: FastSet<u32> = new_fast_set();
    let mut loop_written_buckets: FastSet<u32> = new_fast_set();
    let mut counts: FastMap<u32, (usize, bool)> = new_fast_map();
    let mut subword_write_lanes: FastMap<u32, u8> = new_fast_map();
    let mut excluded: FastSet<u32> = new_fast_set();
    let mut record = |offset: u32, size: u8, is_write: bool, weight: usize| {
        let lane = offset & lane_mask;
        let q = offset >> pin_shift;
        if lane.saturating_add(u32::from(size)) > bucket_bytes {
            let last_q = offset.saturating_add(u32::from(size.saturating_sub(1))) >> pin_shift;
            for bq in q..=last_q {
                excluded.insert(bq);
            }
        } else if size == 1 && sb.flag_bytes.contains(&offset) {
            if is_write {
                flag_written_buckets.insert(q);
            }
        } else {
            if is_write && matches!(size, 1 | 2) {
                let mask = subword_write_lanes.entry(q).or_insert(0);
                *mask |= 1u8 << lane;
                // Exclude buckets updated across 3+ distinct byte/halfword lanes (e.g. SIMD
                // `paddb`/`packuswb`/`mla.16b`/`punpcklwd`): packing many sub-dword RMW lanes
                // into one pinned 64-bit SSA variable builds deep `band`/`bor`/`ishl` chains
                // that blow up Cranelift's e-graph; `RegCache` tracks each lane independently.
                if mask.count_ones() >= 3 {
                    excluded.insert(q);
                }
            }
            let entry = counts.entry(q).or_insert((0, false));
            entry.0 = entry.0.saturating_add(weight);
            entry.1 |= is_write;
            if is_write && weight > 1 {
                loop_written_buckets.insert(q);
            }
        }
    };

    for node in &sb.nodes {
        let weight = node.loop_weight;
        for inst in &node.opt.insts {
            let OptInstKind::Ops {
                ops, undo_slots, ..
            } = &inst.kind
            else {
                continue;
            };
            for slot in undo_slots {
                record(slot.reg_offset, slot.size, false, weight);
            }
            for &op in ops {
                visit_op_regs(op, &mut |off, sz, w| record(off, sz, w, weight));
            }
        }
    }

    let max_cnt = counts.values().map(|&(c, _)| c).max().unwrap_or(0);
    let is_acyclic = sb.nodes.iter().all(|n| n.loop_weight == 1);
    let min_cnt = if skip_acyclic_once && is_acyclic {
        2
    } else {
        0
    };
    let prune_outer = cfg!(not(target_arch = "aarch64"))
        && sb.has_load_ram
        && sb.has_store_ram
        && sb.flag_bytes.is_empty()
        && max_cnt >= 256;
    let mut ranked: Vec<(bool, usize, u32, bool)> = counts
        .into_iter()
        .filter(|(q, (cnt, _))| {
            !excluded.contains(q)
                && *cnt >= min_cnt
                && q.saturating_mul(bucket_bytes) <= (i32::MAX as u32) - bucket_bytes
                && (!prune_outer || cnt.saturating_mul(8) >= max_cnt)
        })
        .map(|(q, (cnt, w))| (!flag_buckets.contains(&q), cnt, q, w))
        .collect();
    // Non-flag buckets first, descending frequency, ascending bucket index tie-break.
    ranked.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    ranked.truncate(max_buckets);

    let mut buckets = Vec::with_capacity(ranked.len());
    let mut write_through = new_fast_set();
    let mut min_regs_bytes = sb.min_regs_bytes;
    let bb_usize = bucket_bytes as usize;
    for (_non_flag, _cnt, q, written) in ranked {
        let is_written = written || flag_written_buckets.contains(&q);
        if skip_acyclic_once
            && !is_acyclic
            && !sb.has_store_ram
            && written
            && !loop_written_buckets.contains(&q)
            && !flag_buckets.contains(&q)
            && !flag_written_buckets.contains(&q)
        {
            write_through.insert(q);
        }
        buckets.push((q, is_written));
        let end = (q as usize)
            .saturating_mul(bb_usize)
            .saturating_add(bb_usize);
        min_regs_bytes = min_regs_bytes.max(end);
    }
    buckets.sort_unstable_by_key(|&(q, _)| q);
    PinPlan {
        buckets,
        write_through,
        pin_shift,
        min_regs_bytes,
    }
}

fn visit_op_regs(op: OptOp, record: &mut impl FnMut(u32, u8, bool)) {
    match op {
        OptOp::Alu { dst, lhs, rhs, .. } => {
            if let OptOperand::Reg { offset, size } = lhs {
                record(offset, size, false);
            }
            if let Some(OptOperand::Reg { offset, size }) = rhs {
                record(offset, size, false);
            }
            if let OptDest::Reg { offset, size } = dst {
                record(offset, size, true);
            }
        }
        OptOp::SubPiece { dst, src, .. } => {
            if let OptOperand::Reg { offset, size } = src {
                record(offset, size, false);
            }
            if let OptDest::Reg { offset, size } = dst {
                record(offset, size, true);
            }
        }
        OptOp::LoadRam { dst, addr } | OptOp::LoadSpace { dst, addr, .. } => {
            if let OptOperand::Reg { offset, size } = addr {
                record(offset, size, false);
            }
            if let OptDest::Reg { offset, size } = dst {
                record(offset, size, true);
            }
        }
        OptOp::StoreRam { addr, val } | OptOp::StoreSpace { addr, val, .. } => {
            if let OptOperand::Reg { offset, size } = addr {
                record(offset, size, false);
            }
            if let OptOperand::Reg { offset, size } = val {
                record(offset, size, false);
            }
        }
        OptOp::StoreRamPair { addr, lo, hi } => {
            for op in [addr, lo, hi] {
                if let OptOperand::Reg { offset, size } = op {
                    record(offset, size, false);
                }
            }
        }
        OptOp::LoadRamPair {
            addr,
            dst_lo,
            dst_hi,
        } => {
            if let OptOperand::Reg { offset, size } = addr {
                record(offset, size, false);
            }
            for d in [dst_lo, dst_hi] {
                if let OptDest::Reg { offset, size } = d {
                    record(offset, size, true);
                }
            }
        }
        OptOp::StoreRamQuad { addr, words } => {
            if let OptOperand::Reg { offset, size } = addr {
                record(offset, size, false);
            }
            for w in words {
                if let OptOperand::Reg { offset, size } = w {
                    record(offset, size, false);
                }
            }
        }
        OptOp::ZeroCacheLine { addr } | OptOp::StoreRamSpan { addr, .. } => {
            if let OptOperand::Reg { offset, size } = addr {
                record(offset, size, false);
            }
        }
        OptOp::UDiv128 {
            dst_q,
            dst_r,
            lo,
            hi,
            div,
        }
        | OptOp::SDiv128 {
            dst_q,
            dst_r,
            lo,
            hi,
            div,
        } => {
            for op in [lo, hi, div] {
                if let OptOperand::Reg { offset, size } = op {
                    record(offset, size, false);
                }
            }
            for d in [dst_q, dst_r] {
                if let OptDest::Reg { offset, size } = d {
                    record(offset, size, true);
                }
            }
        }
        OptOp::BailIfNonZero { cond } => {
            if let OptOperand::Reg { offset, size } = cond {
                record(offset, size, false);
            }
        }
        OptOp::DivRem { dst, lhs, rhs, .. } | OptOp::UMulHi { dst, lhs, rhs } => {
            if let OptOperand::Reg { offset, size } = lhs {
                record(offset, size, false);
            }
            if let OptOperand::Reg { offset, size } = rhs {
                record(offset, size, false);
            }
            if let OptDest::Reg { offset, size } = dst {
                record(offset, size, true);
            }
        }
        OptOp::Float { dst, lhs, rhs, .. } => {
            if let OptOperand::Reg { offset, size } = lhs {
                record(offset, size, false);
            }
            if let Some(OptOperand::Reg { offset, size }) = rhs {
                record(offset, size, false);
            }
            if let OptDest::Reg { offset, size } = dst {
                record(offset, size, true);
            }
        }
        OptOp::CBranch { cond, .. } => {
            if let OptOperand::Reg { offset, size } = cond {
                record(offset, size, false);
            }
        }
        OptOp::BranchInd { target } => {
            if let OptOperand::Reg { offset, size } = target {
                record(offset, size, false);
            }
        }
        OptOp::ArmBranchInd { target, tmode, .. } => {
            for op in [target, tmode] {
                if let OptOperand::Reg { offset, size } = op {
                    record(offset, size, false);
                }
            }
        }
        OptOp::Branch { .. } => {}
    }
}

pub(crate) use crate::tier2_mem_ext::{collect_ssa_uniques, has_overlapping_uniques};

#[derive(Clone, Copy)]
pub(crate) struct CachedReg {
    var: Variable,
    dirty: bool,
}

/// Fallback overlap-safe SSA `Variable` cache for non-pinned guest registers.
#[derive(Default)]
pub(crate) struct RegCache {
    pub(crate) entries: FastMap<(u32, u8), CachedReg>,
}

/// Maximum simultaneously cached non-pinned register slices before flushing to `regs_ptr`
/// (bounds `O(N)` overlap scans and prevents huge `single_pass` spill frames on wide SIMD blocks).
const MAX_REG_CACHE_ENTRIES: usize = 24;

impl RegCache {
    #[inline]
    fn get_exact(&self, offset: u32, size: u8) -> Option<Variable> {
        self.entries.get(&(offset, size)).map(|c| c.var)
    }

    #[inline]
    fn has_other_overlap(&self, offset: u32, size: u8) -> bool {
        let end = offset.saturating_add(u32::from(size));
        self.entries.keys().any(|&(koff, ksz)| {
            !(koff == offset && ksz == size)
                && koff < end
                && koff.saturating_add(u32::from(ksz)) > offset
        })
    }

    fn flush_overlapping(
        &mut self,
        b: &mut FunctionBuilder<'_>,
        regs_ptr: Value,
        flags: MemFlagsData,
        offset: u32,
        size: u8,
        exact_keep: bool,
    ) {
        let end = offset.saturating_add(u32::from(size));
        let mut to_remove: Vec<(u32, u8)> = Vec::new();
        for (&(koff, ksz), cached) in &self.entries {
            if exact_keep && koff == offset && ksz == size {
                continue;
            }
            let kend = koff.saturating_add(u32::from(ksz));
            if koff < end && kend > offset {
                if cached.dirty {
                    let val = b.use_var(cached.var);
                    emit_mem_store(b, flags, regs_ptr, koff as i32, val, ksz);
                }
                to_remove.push((koff, ksz));
            }
        }
        for key in to_remove {
            self.entries.remove(&key);
        }
    }

    pub(crate) fn has_dirty(&self) -> bool {
        self.entries.values().any(|c| c.dirty)
    }

    pub(crate) fn flush_all(
        &mut self,
        b: &mut FunctionBuilder<'_>,
        regs_ptr: Value,
        flags: MemFlagsData,
    ) {
        self.flush_dirty(b, regs_ptr, flags);
        self.entries.clear();
    }

    pub(crate) fn flush_dirty(
        &mut self,
        b: &mut FunctionBuilder<'_>,
        regs_ptr: Value,
        flags: MemFlagsData,
    ) {
        for (&(koff, ksz), cached) in &mut self.entries {
            if cached.dirty {
                let val = b.use_var(cached.var);
                emit_mem_store(b, flags, regs_ptr, koff as i32, val, ksz);
                cached.dirty = false;
            }
        }
    }

    fn read(
        &mut self,
        b: &mut FunctionBuilder<'_>,
        regs_ptr: Value,
        flags: MemFlagsData,
        offset: u32,
        size: u8,
    ) -> Value {
        if let Some(cached) = self.entries.get(&(offset, size)) {
            return b.use_var(cached.var);
        }
        self.flush_overlapping(b, regs_ptr, flags, offset, size, true);
        let val = emit_mem_load_u(b, flags, regs_ptr, offset as i32, size);
        let var = b.declare_var(types::I64);
        b.def_var(var, val);
        self.entries
            .insert((offset, size), CachedReg { var, dirty: false });
        val
    }

    fn write_no_overlap(&mut self, b: &mut FunctionBuilder<'_>, offset: u32, size: u8, val: Value) {
        if let Some(cached) = self.entries.get_mut(&(offset, size)) {
            b.def_var(cached.var, val);
            cached.dirty = true;
        } else {
            let var = b.declare_var(types::I64);
            b.def_var(var, val);
            self.entries
                .insert((offset, size), CachedReg { var, dirty: true });
        }
    }
}

/// Optional tail-call chaining registry for `(target_pc, ctx_w0_xor) -> (stub_index, FuncRef)`.
pub(crate) struct ChainStubs {
    pub(crate) tail_sig: SigRef,
    pub(crate) by_target: FastMap<crate::tier2_stubs::Tier2StubTarget, (u32, FuncRef)>,
    pub(crate) ordered_targets: Vec<crate::tier2_stubs::Tier2StubTarget>,
}

/// Descriptor for an internal superblock jump target.
#[derive(Clone)]
pub(crate) struct InternalNodeTarget {
    pub(crate) node_idx: usize,
    pub(crate) body_blk: ClifBlock,
    pub(crate) entry_budget: u64,
    pub(crate) loop_weight: usize,
    pub(crate) rpo_pos: usize,
    pub(crate) single_pred: bool,
    pub(crate) dead_in_local: FastSet<u32>,
    /// Optional post-load-prefix entry block + prefix instructions for eliding back-edge flag
    /// flushes across load-prefixed loop headers (`J2` Phase 2).
    pub(crate) post_load_blk: Option<ClifBlock>,
    pub(crate) load_prefix_insts: Vec<OptInst>,
    pub(crate) dead_after_load_prefix: FastSet<u32>,
}

/// SSA-dominated lazy state forwarded into a single-predecessor internal superblock node.
pub(crate) struct IncomingNodeState {
    pub(crate) lazy: LazyFlags,
    pub(crate) tlb_cache: Vec<CachedTlbEntry>,
}

/// User-function namespace identifying appended Tier-2 patchable exit stubs.
pub(crate) const CHAIN_STUB_NS: u32 = 1;

pub(crate) struct LowerEnv {
    pub(crate) ctx_ptr: Value,
    /// Pre-loaded `ctx.regs_ptr` reused across acyclic superblocks (kept `None` in looping
    /// superblocks so cold-exit flushes never pin an extra GPR across pinned-only hot loops).
    pub(crate) cached_regs_ptr: Option<Value>,
    pub(crate) unique_ptr: Option<Value>,
    pub(crate) ptr_ty: types::Type,
    pub(crate) flags: RegionFlags,
    pub(crate) sigs: HelperSigs,
    pub(crate) smc_var: Option<Variable>,
    pub(crate) budget_var: Variable,
    pub(crate) pinned: FastMap<u32, PinnedBucket>,
    /// Log2 byte width of each pinned bucket (`2` = 4-byte, `3` = 8-byte).
    pub(crate) pin_shift: u8,
    /// Sorted list of statically-written pinned buckets flushed on external exits.
    pub(crate) pinned_written: Vec<(u32, Variable)>,
    pub(crate) reg_cache: RegCache,
    pub(crate) ssa_uniques: FastSet<(u32, u8)>,
    pub(crate) unique_vars: FastMap<(u32, u8), Variable>,
    pub(crate) lazy: LazyFlags,
    pub(crate) flag_bytes: FastSet<u32>,
    pub(crate) mru_tlb: MruTlb,
    pub(crate) tlb_cache: Vec<CachedTlbEntry>,
    pub(crate) addr_bases: AddrBases,
    pub(crate) reg_versions: FastMap<u32, u32>,
    pub(crate) chain_stubs: Option<ChainStubs>,
    pub(crate) internal_nodes: FastMap<u64, InternalNodeTarget>,
    pub(crate) incoming_state: Vec<Option<IncomingNodeState>>,
    pub(crate) peeled_edges: usize,
    pub(crate) cur_loop_weight: usize,
    pub(crate) cur_hoist_budget: bool,
    pub(crate) cur_rpo_pos: usize,
    #[cfg(all(target_arch = "x86_64", unix))]
    pub(crate) use_preserve_all: bool,
    pub(crate) addr_mask: u64,
    pub(crate) entry_ctx_w0: u32,
    pub(crate) strict_fp: bool,
    pub(crate) shared_tail_blk: Option<ClifBlock>,
    pub(crate) shadow: Option<ShadowEnv>,
}

impl LowerEnv {
    /// Flushes inline `BitExact` register/flag shadow masks back to `reg_shadow_bits` when active.
    #[inline]
    pub(crate) fn flush_shadow(&self, b: &mut FunctionBuilder<'_>) {
        if let Some(sh) = &self.shadow {
            sh.flush_all(b, self.ctx_ptr);
        }
    }

    /// Flushes inline `BitExact` shadow state ignoring post-op `deferred_flags` (for rollback blocks).
    #[inline]
    pub(crate) fn flush_shadow_ignoring_deferred(&self, b: &mut FunctionBuilder<'_>) {
        if let Some(sh) = &self.shadow {
            sh.flush_all_ignoring_deferred(b, self.ctx_ptr);
        }
    }
    /// Flushes all statically-written pinned 8-byte register buckets back to `regs_ptr`.
    pub(crate) fn flush_pinned(&self, b: &mut FunctionBuilder<'_>) {
        if self.pinned_written.is_empty() {
            return;
        }
        let regs_ptr = self.load_regs_ptr(b);
        let pin_bytes = 1u8 << self.pin_shift;
        let stride = u32::from(pin_bytes);
        for &(q, var) in &self.pinned_written {
            let val = b.use_var(var);
            emit_mem_store(
                b,
                self.flags.regs,
                regs_ptr,
                (q * stride) as i32,
                val,
                pin_bytes,
            );
        }
    }

    /// Flushes dirty non-pinned entries in `reg_cache` (loading `ctx.regs_ptr` only if dirty).
    pub(crate) fn flush_reg_cache(&mut self, b: &mut FunctionBuilder<'_>) {
        if self.reg_cache.has_dirty() {
            let rp = self.load_regs_ptr(b);
            self.reg_cache.flush_all(b, rp, self.flags.regs);
        } else {
            self.reg_cache.entries.clear();
        }
    }

    /// Writes dirty non-pinned entries to `regs_ptr` while keeping clean SSA entries live across
    /// RAM loads/stores (which cannot mutate `regs_ptr` on the non-faulting continuation path).
    pub(crate) fn flush_dirty_reg_cache(&mut self, b: &mut FunctionBuilder<'_>) {
        if self.reg_cache.has_dirty() {
            let rp = self.load_regs_ptr(b);
            self.reg_cache.flush_dirty(b, rp, self.flags.regs);
        }
    }

    /// Invokes the cold runtime helper at `JitHelpers` offset `OFF` and returns its scalar result.
    #[inline]
    pub(crate) fn call_helper<const OFF: usize>(
        &self,
        b: &mut FunctionBuilder<'_>,
        sig: SigRef,
        args: &[Value],
        ret_ty: types::Type,
    ) -> Value {
        #[cfg(all(target_arch = "x86_64", unix))]
        if self.use_preserve_all {
            return crate::helpers_pa::emit_pa_call::<OFF>(
                b,
                crate::helpers_pa::PaCallCtx {
                    ptr_ty: self.ptr_ty,
                    vm: self.flags.vm,
                    vm_ro: self.flags.vm,
                    ctx_ptr: self.ctx_ptr,
                },
                sig,
                args,
                ret_ty,
            );
        }
        let _ignored = ret_ty;
        let helpers = b.ins().load(
            self.ptr_ty,
            self.flags.vm,
            self.ctx_ptr,
            ctx_off::HELPER_TABLE as i32,
        );
        let fn_ptr = b
            .ins()
            .load(self.ptr_ty, self.flags.vm, helpers, OFF as i32);
        let call = b.ins().call_indirect(sig, fn_ptr, args);
        b.inst_results(call)[0]
    }

    /// Invokes the cold runtime helper stored directly in `ShadowJitFrame` at offset `OFF`.
    #[inline]
    pub(crate) fn call_frame_helper<const OFF: usize>(
        &self,
        b: &mut FunctionBuilder<'_>,
        sig: SigRef,
        args: &[Value],
    ) -> Value {
        #[cfg(all(target_arch = "x86_64", unix))]
        if self.use_preserve_all {
            return self.call_helper::<OFF>(b, sig, args, types::I32);
        }
        let fn_ptr = b
            .ins()
            .load(self.ptr_ty, self.flags.vm_ro, self.ctx_ptr, OFF as i32);
        let call = b.ins().call_indirect(sig, fn_ptr, args);
        b.inst_results(call)[0]
    }

    /// Invokes a `u64`-returning cold runtime helper stored in `ShadowJitFrame` at offset `OFF`.
    #[inline]
    pub(crate) fn call_frame_helper_i64<const OFF: usize>(
        &self,
        b: &mut FunctionBuilder<'_>,
        sig: SigRef,
        args: &[Value],
    ) -> Value {
        #[cfg(all(target_arch = "x86_64", unix))]
        if self.use_preserve_all {
            return self.call_helper::<OFF>(b, sig, args, types::I64);
        }
        let fn_ptr = b
            .ins()
            .load(self.ptr_ty, self.flags.vm_ro, self.ctx_ptr, OFF as i32);
        let call = b.ins().call_indirect(sig, fn_ptr, args);
        b.inst_results(call)[0]
    }

    /// Returns the pre-loaded `ctx.regs_ptr` in acyclic superblocks, or loads it via `flags.vm`
    /// (non-`readonly`) in looping superblocks so cold-exit flushes do not hoist and pin a
    /// callee-saved host GPR across pinned-only hot loops.
    #[inline]
    pub(crate) fn load_regs_ptr(&self, b: &mut FunctionBuilder<'_>) -> Value {
        if let Some(rp) = self.cached_regs_ptr {
            return rp;
        }
        b.ins().load(
            self.ptr_ty,
            self.flags.vm,
            self.ctx_ptr,
            ctx_off::REGS_PTR as i32,
        )
    }

    /// Writes `val` directly to the pinned bucket or `reg_cache` without inspecting `self.lazy`.
    pub(crate) fn write_reg_raw(
        &mut self,
        b: &mut FunctionBuilder<'_>,
        offset: u32,
        size: u8,
        val: Value,
    ) {
        invalidate_cached_reg(&mut self.tlb_cache, offset, size);
        self.addr_bases.invalidate_reg(offset, size);
        let q_lo = offset >> 3;
        let q_hi = offset.saturating_add(u32::from(size.saturating_sub(1))) >> 3;
        for qb in q_lo..=q_hi {
            let ver = self.reg_versions.entry(qb).or_insert(0);
            *ver = ver.wrapping_add(1);
        }
        let pin_bytes = 1u8 << self.pin_shift;
        let lane_mask = u32::from(pin_bytes) - 1;
        let q = offset >> self.pin_shift;
        if let Some(bucket) = self.pinned.get(&q) {
            let lane = offset & lane_mask;
            let next = if size == pin_bytes {
                val
            } else if pin_bytes == 8 && size == 4 && lane == 0 {
                // Shift-clear the low 32 bits instead of loading `0xFFFF_FFFF_0000_0000` from the
                // constant pool (and dead-code-eliminates away when followed by `RAX = zext(EAX)`).
                let full = b.use_var(bucket.var);
                let shr = b.ins().ushr_imm_s(full, 32);
                let hi = b.ins().ishl_imm_s(shr, 32);
                let masked = mask_val(b, val, 4);
                b.ins().bor(hi, masked)
            } else if pin_bytes == 8 && size == 4 && lane == 4 {
                let full = b.use_var(bucket.var);
                let lo = mask_val(b, full, 4);
                let placed = b.ins().ishl_imm_s(val, 32);
                b.ins().bor(lo, placed)
            } else {
                let shift = lane * 8;
                let keep = !(width_mask(size) << shift);
                let full = b.use_var(bucket.var);
                let cleared = b.ins().band_imm_s(full, keep as i64);
                let masked = mask_val(b, val, size);
                let placed = if shift > 0 {
                    b.ins().ishl_imm_s(masked, i64::from(shift))
                } else {
                    masked
                };
                b.ins().bor(cleared, placed)
            };
            b.def_var(bucket.var, next);
            if bucket.write_through {
                let rp = self.load_regs_ptr(b);
                let stride = u32::from(pin_bytes);
                emit_mem_store(b, self.flags.regs, rp, (q * stride) as i32, next, pin_bytes);
            }
            return;
        }
        if self.reg_cache.has_other_overlap(offset, size) {
            let rp = self.load_regs_ptr(b);
            self.reg_cache
                .flush_overlapping(b, rp, self.flags.regs, offset, size, true);
        } else if self.reg_cache.entries.len() >= MAX_REG_CACHE_ENTRIES
            && self.reg_cache.get_exact(offset, size).is_none()
        {
            self.flush_reg_cache(b);
        }
        self.reg_cache.write_no_overlap(b, offset, size, val);
    }

    /// Materializes deferred register writes overlapping `[offset, offset + size)` into `write_reg_raw`.
    pub(crate) fn flush_lazy_overlapping(
        &mut self,
        b: &mut FunctionBuilder<'_>,
        offset: u32,
        size: u8,
    ) {
        let taken = self.lazy.eval_and_take_overlapping(b, offset, size);
        for (off, sz, val) in taken {
            self.write_reg_raw(b, off, sz, val);
        }
    }

    /// Materializes ALL deferred register (and any deferred unique) writes into live SSA/cache.
    pub(crate) fn flush_lazy_all(&mut self, b: &mut FunctionBuilder<'_>) {
        if self.lazy.is_empty() {
            return;
        }
        let regs = self.lazy.eval_and_take_all(b);
        let uniqs = self.lazy.eval_and_take_all_uniques(b);
        for (off, sz, val) in regs {
            self.write_reg_raw(b, off, sz, val);
        }
        for (off, sz, val) in uniqs {
            write_unique_raw(b, self, off, sz, val);
        }
    }

    /// Materializes all deferred registers (leaving deferred uniques untouched) into live state.
    pub(crate) fn flush_lazy_regs_only(&mut self, b: &mut FunctionBuilder<'_>) {
        let regs = self.lazy.eval_and_take_all(b);
        for (off, sz, val) in regs {
            self.write_reg_raw(b, off, sz, val);
        }
    }

    /// Reads a guest register, evaluating exact-match deferred flags lazily without bit-packing.
    pub(crate) fn read_reg(&mut self, b: &mut FunctionBuilder<'_>, offset: u32, size: u8) -> Value {
        if let Some(node_id) = self.lazy.lookup_exact_reg(offset, size) {
            return self.lazy.eval_and_cache(b, node_id);
        }
        if self.lazy.has_reg_overlap(offset, size) {
            self.flush_lazy_overlapping(b, offset, size);
        }
        let q = offset >> self.pin_shift;
        if let Some(bucket) = self.pinned.get(&q) {
            let full = b.use_var(bucket.var);
            let lane_mask = (1u32 << self.pin_shift) - 1;
            let shift = i64::from(offset & lane_mask) * 8;
            let shifted = if shift > 0 {
                b.ins().ushr_imm_s(full, shift)
            } else {
                full
            };
            return mask_val(b, shifted, size);
        }
        if let Some(var) = self.reg_cache.get_exact(offset, size) {
            return b.use_var(var);
        }
        if self.reg_cache.entries.len() >= MAX_REG_CACHE_ENTRIES {
            self.flush_reg_cache(b);
        }
        let rp = self.load_regs_ptr(b);
        self.reg_cache.read(b, rp, self.flags.regs, offset, size)
    }

    /// Writes a guest register, dropping any fully-covered deferred writes and flushing partial
    /// overlaps first.
    pub(crate) fn write_reg(
        &mut self,
        b: &mut FunctionBuilder<'_>,
        offset: u32,
        size: u8,
        val: Value,
    ) {
        self.lazy.drop_covered(offset, size);
        if self.lazy.has_reg_overlap(offset, size) {
            self.flush_lazy_overlapping(b, offset, size);
        }
        self.write_reg_raw(b, offset, size, val);
    }

    /// Registers (or retrieves) the tail-call `FuncRef` for an appended patchable exit stub
    /// targeting `(target_pc, ctx_w0_xor)`.
    pub(crate) fn get_or_add_chain_stub(
        &mut self,
        b: &mut FunctionBuilder<'_>,
        target_pc: u64,
        ctx_w0_xor: u32,
    ) -> Option<FuncRef> {
        let stubs = self.chain_stubs.as_mut()?;
        let key = crate::tier2_stubs::Tier2StubTarget {
            pc: target_pc,
            ctx_w0_xor,
        };
        if let Some(&(_idx, fref)) = stubs.by_target.get(&key) {
            return Some(fref);
        }
        let idx = stubs.ordered_targets.len() as u32;
        let uref = b
            .func
            .declare_imported_user_function(cranelift_codegen::ir::UserExternalName {
                namespace: CHAIN_STUB_NS,
                index: idx,
            });
        let fref = b.func.import_function(cranelift_codegen::ir::ExtFuncData {
            name: cranelift_codegen::ir::ExternalName::user(uref),
            signature: stubs.tail_sig,
            colocated: true,
            patchable: false,
        });
        stubs.by_target.insert(key, (idx, fref));
        stubs.ordered_targets.push(key);
        Some(fref)
    }
}

pub(crate) fn register_region(
    b: &mut FunctionBuilder<'_>,
    user_id: u32,
    desc: &'static str,
) -> MemFlagsData {
    let region = b.func.dfg.alias_regions.insert(AliasRegionData {
        user_id,
        description: Cow::Borrowed(desc),
    });
    MemFlagsData::new()
        .with_notrap()
        .with_alias_region(Some(region))
}

pub(crate) fn read_operand(
    b: &mut FunctionBuilder<'_>,
    env: &mut LowerEnv,
    op: OptOperand,
) -> Value {
    match op {
        OptOperand::Const { value, size } => b
            .ins()
            .iconst(types::I64, (value & width_mask(size)) as i64),
        OptOperand::Reg { offset, size } => env.read_reg(b, offset, size),
        OptOperand::Unique { offset, size } => {
            if let Some(node_id) = env.lazy.lookup_unique(offset, size) {
                return env.lazy.eval_and_cache(b, node_id);
            }
            if let Some(&var) = env.unique_vars.get(&(offset, size)) {
                b.use_var(var)
            } else {
                let uptr = env.unique_ptr.unwrap_or_else(|| {
                    b.ins().load(
                        env.ptr_ty,
                        env.flags.vm_ro,
                        env.ctx_ptr,
                        ctx_off::UNIQUE_PTR as i32,
                    )
                });
                emit_mem_load_u(b, env.flags.unique, uptr, offset as i32, size)
            }
        }
    }
}

pub(crate) fn write_unique_raw(
    b: &mut FunctionBuilder<'_>,
    env: &mut LowerEnv,
    offset: u32,
    size: u8,
    val: Value,
) {
    if env.ssa_uniques.contains(&(offset, size)) {
        let var = *env
            .unique_vars
            .entry((offset, size))
            .or_insert_with(|| b.declare_var(types::I64));
        b.def_var(var, val);
    } else {
        let uptr = env.unique_ptr.unwrap_or_else(|| {
            b.ins().load(
                env.ptr_ty,
                env.flags.vm_ro,
                env.ctx_ptr,
                ctx_off::UNIQUE_PTR as i32,
            )
        });
        emit_mem_store(b, env.flags.unique, uptr, offset as i32, val, size);
    }
}

pub(crate) fn write_dest(
    b: &mut FunctionBuilder<'_>,
    env: &mut LowerEnv,
    dst: OptDest,
    val: Value,
) {
    match dst {
        OptDest::Reg { offset, size } => env.write_reg(b, offset, size, val),
        OptDest::Unique { offset, size } => {
            env.lazy.remove_unique(offset, size);
            write_unique_raw(b, env, offset, size, val);
        }
    }
}

pub(crate) fn emit_mem_load_u(
    b: &mut FunctionBuilder<'_>,
    flags: MemFlagsData,
    base: Value,
    offset: i32,
    size: u8,
) -> Value {
    match size {
        1 => b.ins().uload8(types::I64, flags, base, offset),
        2 => b.ins().uload16(types::I64, flags, base, offset),
        4 => b.ins().uload32(flags, base, offset),
        _ => b.ins().load(types::I64, flags, base, offset),
    }
}

pub(crate) fn emit_mem_store(
    b: &mut FunctionBuilder<'_>,
    flags: MemFlagsData,
    base: Value,
    offset: i32,
    val: Value,
    size: u8,
) {
    match size {
        1 => {
            let _inst = b.ins().istore8(flags, val, base, offset);
        }
        2 => {
            let _inst = b.ins().istore16(flags, val, base, offset);
        }
        4 => {
            let _inst = b.ins().istore32(flags, val, base, offset);
        }
        _ => {
            let _inst = b.ins().store(flags, val, base, offset);
        }
    }
}

pub(crate) fn cast_u64_to_ptr(
    b: &mut FunctionBuilder<'_>,
    val: Value,
    ptr_ty: types::Type,
) -> Value {
    if ptr_ty == types::I64 {
        val
    } else {
        b.ins().ireduce(ptr_ty, val)
    }
}

use crate::tier2_ibtc::emit_smc_guard;
/// Computes `insns_executed += orig_budget - new_budget` and stores both `insns_executed` and
pub(crate) use crate::tier2_ibtc::{emit_commit_counts, emit_const_exit};

/// Transfers control to a direct constant `next_pc` (either an internal superblock node or a
/// chained external exit stub). Only checks `smc_var` when `check_smc` is `true` (`J4`).
pub(crate) fn emit_direct_transfer(
    b: &mut FunctionBuilder<'_>,
    env: &mut LowerEnv,
    next_pc: u64,
    next_ctx_w0: u32,
    retired_in_node: u64,
    check_smc: bool,
) {
    env.flush_reg_cache(b);
    if next_ctx_w0 == env.entry_ctx_w0
        && let Some(target) = env.internal_nodes.get(&next_pc).cloned()
    {
        if check_smc {
            emit_smc_guard(b, env, next_pc, next_ctx_w0, retired_in_node);
        }
        if retired_in_node > 0 {
            let cb = b.use_var(env.budget_var);
            let nb = b.ins().iadd_imm_s(cb, -(retired_in_node as i64));
            b.def_var(env.budget_var, nb);
        }
        let skip_budget_check = env.cur_hoist_budget
            && target.loop_weight == env.cur_loop_weight
            && target.rpo_pos > env.cur_rpo_pos;
        if !skip_budget_check {
            let cur_b = b.use_var(env.budget_var);
            let low =
                b.ins()
                    .icmp_imm_s(IntCC::UnsignedLessThan, cur_b, target.entry_budget as i64);
            let oob_blk = b.create_block();
            b.set_cold_block(oob_blk);
            let ok_blk = b.create_block();
            b.ins().brif(low, oob_blk, &[], ok_blk, &[]);

            b.switch_to_block(oob_blk);
            emit_const_exit(
                b,
                env,
                &env.lazy,
                next_pc,
                next_ctx_w0,
                JitExitReason::BudgetExhausted,
                0,
            );

            b.switch_to_block(ok_blk);
        }
        // Budget check passed: `target` will execute to completion (or fault), so any flag in
        // `target.dead_in_local` is guaranteed overwritten before any read, fault, or exit.
        env.lazy.drop_dead_bytes(&target.dead_in_local);
        if let Some(sh) = &mut env.shadow {
            sh.drop_dead_flags(&target.dead_in_local);
        }
        if target.single_pred {
            env.lazy.clear_uniques();
            if let Some(sh) = &mut env.shadow {
                sh.flush_deferred_flags(b);
            }
            env.incoming_state[target.node_idx] = Some(IncomingNodeState {
                lazy: env.lazy.clone(),
                tlb_cache: env.tlb_cache.clone(),
            });
            b.ins().jump(target.body_blk, &[]);
            return;
        }
        if let Some(plb) = target.post_load_blk
            && env.shadow.is_none()
            && env.cur_loop_weight >= target.loop_weight
            && env.peeled_edges < 6
            && !target.load_prefix_insts.is_empty()
            && env.lazy.has_any_reg_in(&target.dead_after_load_prefix)
        {
            env.peeled_edges += 1;
            env.lazy.clear_uniques();
            let saved_uniques = core::mem::take(&mut env.ssa_uniques);
            let saved_uvars = core::mem::take(&mut env.unique_vars);
            for pinst in &target.load_prefix_insts {
                let _term = crate::tier2_lower::lower_inst(b, env, pinst);
            }
            env.ssa_uniques = saved_uniques;
            env.unique_vars = saved_uvars;
            env.lazy.drop_dead_bytes(&target.dead_after_load_prefix);
            env.flush_lazy_regs_only(b);
            env.flush_reg_cache(b);
            b.ins().jump(plb, &[]);
            return;
        }
        env.flush_lazy_regs_only(b);
        env.flush_reg_cache(b);
        if let Some(sh) = &mut env.shadow {
            sh.flush_deferred_flags(b);
        }
        b.ins().jump(target.body_blk, &[]);
        return;
    }

    if check_smc {
        emit_smc_guard(b, env, next_pc, next_ctx_w0, retired_in_node);
    }
    env.flush_pinned(b);
    env.flush_shadow(b);
    if !env.lazy.is_empty() {
        let rp = env.load_regs_ptr(b);
        env.lazy.flush_to_mem(b, rp, env.flags.regs);
    }
    let new_budget = emit_commit_counts(b, env, retired_in_node);
    let pc_val = b.ins().iconst(types::I64, next_pc as i64);
    b.ins()
        .store(env.flags.vm, pc_val, env.ctx_ptr, ctx_off::NEXT_PC as i32);
    let ctx_w0 = b.ins().iconst(types::I32, i64::from(next_ctx_w0));
    b.ins().store(
        env.flags.vm,
        ctx_w0,
        env.ctx_ptr,
        ctx_off::NEXT_CTX_W0 as i32,
    );

    if let Some(stub_ref) = env.get_or_add_chain_stub(b, next_pc, next_ctx_w0 ^ env.entry_ctx_w0) {
        let zero_b = b.ins().icmp_imm_s(IntCC::Equal, new_budget, 0);
        let bud_blk = b.create_block();
        b.set_cold_block(bud_blk);
        let tail_blk = b.create_block();
        b.ins().brif(zero_b, bud_blk, &[], tail_blk, &[]);
        b.switch_to_block(bud_blk);
        let bud_code = b
            .ins()
            .iconst(types::I32, JitExitReason::BudgetExhausted as i64);
        b.ins().store(
            env.flags.vm,
            bud_code,
            env.ctx_ptr,
            ctx_off::EXIT_REASON as i32,
        );
        b.ins().return_(&[bud_code]);
        b.switch_to_block(tail_blk);
        b.ins().return_call(stub_ref, &[env.ctx_ptr]);
    } else {
        let ok_code = b.ins().iconst(types::I32, JitExitReason::NextBlock as i64);
        b.ins().store(
            env.flags.vm,
            ok_code,
            env.ctx_ptr,
            ctx_off::EXIT_REASON as i32,
        );
        b.ins().return_(&[ok_code]);
    }
}
