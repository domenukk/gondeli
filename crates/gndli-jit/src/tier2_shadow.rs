//! Inline `BitExact` shadow-tag propagation for Tier-2 Cranelift superblocks (`P3-06`/`P3-07`).
//!
//! When `CompactBlockKey::shadow_mode == SHADOW_MODE_BITEXACT_INLINE`, each pinned guest register
//! bucket carries a parallel SSA `Variable` storing a 1-bit-per-byte taint mask (`0..=0xF` for
//! 4-byte buckets, `0..=0xFF` for 8-byte buckets). Deferred 1-byte architectural flag offsets
//! disjoint from pinned/unpinned registers are packed into a single `flag_var` bitmask so dead
//! flag shadow updates eliminate in SSA without touching `reg_shadow_bits`.
//!
//! Zero `unsafe` code; matches `gndli_emu::ShadowState::propagate_op` including Kleene
//! cancellations (`x ^ x -> 0`, `x - x -> 0`, `x & 0 -> 0`, `x * 0 -> 0`, `x | ~0 -> 0`).

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    AbiParam, Block as ClifBlock, InstBuilder, MemFlagsData, SigRef, Signature, Value, types,
};
use cranelift_codegen::isa::CallConv;
use cranelift_frontend::{FunctionBuilder, Variable};
use gndli_core::{FastMap, FastSet, new_fast_map};
use gndli_sleigh::PcodeOp;

use crate::abi::{
    SHADOW_MODE_BITEXACT_SPECIALIZED, SHADOW_TLB_ENTRIES, TLB_INVALID_TAG, shadow_frame_off,
};
use crate::pcode_opt::{OptDest, OptOp, OptOperand, width_mask};
use crate::superblock::SuperBlock;
use crate::tier2_emit::PinPlan;
pub(crate) use crate::tier2_shadow_plan::superblock_supports_inline_shadow;
use crate::tier2_shadow_plan::{
    ShadowGuardSpec, ShadowLoadSite, collect_non_unit_flag_overlaps, collect_referenced_flag_bytes,
    compute_const_buckets, compute_dead_shadow_loads, compute_uniform_buckets,
    emit_const_bucket_guard,
};

pub(super) const SHADOW_TLB_BYTE_OFFSET_MASK: i64 = ((SHADOW_TLB_ENTRIES - 1) << 4) as i64;

/// Per-function inline `BitExact` shadow state attached to `LowerEnv`.
pub(crate) struct ShadowEnv {
    pub(super) vm: MemFlagsData,
    pub(super) vm_ro: MemFlagsData,
    pub(super) tlb: MemFlagsData,
    shadow_reg: MemFlagsData,
    pub(super) shadow_mem: MemFlagsData,
    pub(super) ptr_ty: types::Type,
    pin_shift: u8,
    pinned: FastMap<u32, Variable>,
    pinned_written: Vec<(u32, Variable)>,
    /// Pinned buckets guarded at entry and proven constant across the entire superblock.
    const_buckets: FastMap<u32, u8>,
    /// Per-flag-byte SSA variables holding unsmeared non-zero-means-tainted `I64` masks so
    /// overwritten flags DCE cleanly with zero packed read-modify-write chain.
    flag_vars: Vec<(u32, Variable)>,
    flag_map: FastMap<u32, Variable>,
    /// Lazily buffered unsmeared flag shadows (`(a, Some(b))` means `a | b`), materialized only
    /// on cold exits, flag reads, or non-dead multi-predecessor merges.
    deferred_flags: FastMap<u32, (Value, Option<Value>)>,
    /// Pinned bucket indices proven uniform at 4-byte (`0x0`/`0xF`) or 8-byte (`0x00`/`0xFF`)
    /// granularity across the entire superblock.
    uniform4_buckets: FastSet<u32>,
    uniform8_buckets: FastSet<u32>,
    uniform_uniques: FastMap<(u32, u8), bool>,
    uniques: FastMap<(u32, u8), Variable>,
    pub(super) mru: Option<(Variable, Variable)>,
    pub(super) load_sig: SigRef,
    pub(super) store_sig: SigRef,
    #[cfg(all(target_arch = "x86_64", unix))]
    pub(super) use_preserve_all: bool,
    shadow_mode: u8,
    dead_loads: FastSet<ShadowLoadSite>,
    pub(crate) cur_node_idx: usize,
}

/// Configuration bundle passed to [`ShadowEnv::new`].
pub(crate) struct ShadowInit<'a> {
    pub(crate) sb: &'a SuperBlock,
    pub(crate) pin_plan: &'a PinPlan,
    pub(crate) ctx_ptr: Value,
    pub(crate) ptr_ty: types::Type,
    pub(crate) helper_cc: CallConv,
    pub(crate) shadow_mode: u8,
    pub(crate) entry_reg_shadow: Option<&'a [u8]>,
    pub(crate) vm: MemFlagsData,
    pub(crate) vm_ro: MemFlagsData,
    pub(crate) tlb: MemFlagsData,
    pub(crate) shadow_reg: MemFlagsData,
    pub(crate) shadow_mem: MemFlagsData,
}

impl ShadowEnv {
    /// Initializes inline `BitExact` shadow variables at function entry from `ShadowJitFrame`.
    pub(crate) fn new(b: &mut FunctionBuilder<'_>, init: ShadowInit<'_>) -> Self {
        let ShadowInit {
            sb,
            pin_plan,
            ctx_ptr,
            ptr_ty,
            helper_cc,
            shadow_mode,
            entry_reg_shadow,
            vm,
            vm_ro,
            tlb,
            shadow_reg,
            shadow_mem,
        } = init;
        let pin_shift = pin_plan.pin_shift;
        let void_ret = helper_cc == CallConv::PreserveAll;
        let mut s_ld = Signature::new(helper_cc);
        s_ld.params.extend([
            AbiParam::new(ptr_ty),
            AbiParam::new(types::I64),
            AbiParam::new(types::I32),
        ]);
        if !void_ret {
            s_ld.returns.push(AbiParam::new(types::I64));
        }
        let load_sig = b.import_signature(s_ld);

        let mut s_st = Signature::new(helper_cc);
        s_st.params.extend([
            AbiParam::new(ptr_ty),
            AbiParam::new(types::I64),
            AbiParam::new(types::I64),
            AbiParam::new(types::I32),
        ]);
        if !void_ret {
            s_st.returns.push(AbiParam::new(types::I32));
        }
        let store_sig = b.import_signature(s_st);

        let mut const_buckets = new_fast_map();
        let empty_dead = gndli_core::new_fast_set();
        if shadow_mode == SHADOW_MODE_BITEXACT_SPECIALIZED
            && let Some(entry_bits) = entry_reg_shadow
        {
            for (q, m) in compute_const_buckets(sb, pin_plan, entry_bits, &empty_dead) {
                const_buckets.insert(q, m);
            }
        }
        let mut dead_loads = compute_dead_shadow_loads(sb, pin_shift, &const_buckets);
        if shadow_mode == SHADOW_MODE_BITEXACT_SPECIALIZED
            && !dead_loads.is_empty()
            && let Some(entry_bits) = entry_reg_shadow
        {
            // Monotonic refinement: skipping provably dead shadow writes can reveal additional
            // invariant constant buckets (e.g. a temp register overwritten by a constant right
            // after an absorbed `LoadRam`), without changing any live shadow observation.
            for _round in 0..2 {
                let mut refined = new_fast_map();
                for (q, m) in compute_const_buckets(sb, pin_plan, entry_bits, &dead_loads) {
                    refined.insert(q, m);
                }
                if refined.len() <= const_buckets.len() {
                    break;
                }
                const_buckets = refined;
                dead_loads = compute_dead_shadow_loads(sb, pin_shift, &const_buckets);
            }
        }
        let base = b.ins().load(
            ptr_ty,
            vm,
            ctx_ptr,
            shadow_frame_off::REG_SHADOW_BITS as i32,
        );
        let mut pinned = new_fast_map();
        let mut pinned_written = Vec::new();
        for &(q, written) in &pin_plan.buckets {
            if const_buckets.contains_key(&q) {
                continue;
            }
            let init = if pin_shift == 3 {
                b.ins().uload8(types::I64, shadow_reg, base, q as i32)
            } else {
                let raw = b
                    .ins()
                    .uload8(types::I64, shadow_reg, base, (q >> 1) as i32);
                let sh = i64::from((q & 1) * 4);
                let shifted = if sh > 0 {
                    b.ins().ushr_imm_s(raw, sh)
                } else {
                    raw
                };
                b.ins().band_imm_s(shifted, 0x0F)
            };
            let var = b.declare_var(types::I64);
            b.def_var(var, init);
            pinned.insert(q, var);
            if written {
                pinned_written.push((q, var));
            }
        }

        // Give each 1-byte flag disjoint from pinned buckets and wide unpinned accesses its own
        // unsmeared SSA variable (`!= 0` means tainted) so dead flag shadows eliminate in SSA
        // and all flags of one instruction share a single `bor(ta, tb)` via Cranelift GVN.
        let wide_overlap = collect_non_unit_flag_overlaps(sb);
        let ref_flags = collect_referenced_flag_bytes(sb);
        let mut flag_offs: Vec<u32> = ref_flags
            .into_iter()
            .filter(|&off| {
                let q = off >> pin_shift;
                !pinned.contains_key(&q)
                    && !const_buckets.contains_key(&q)
                    && !wide_overlap.contains(&off)
            })
            .collect();
        flag_offs.sort_unstable();
        let mut flag_vars = Vec::with_capacity(flag_offs.len());
        let mut flag_map = new_fast_map();
        for off in flag_offs {
            let byte = b
                .ins()
                .uload8(types::I64, shadow_reg, base, (off >> 3) as i32);
            let sh = i64::from(off & 7);
            let bit = b.ins().band_imm_s(byte, 1i64 << sh);
            let var = b.declare_var(types::I64);
            b.def_var(var, bit);
            flag_vars.push((off, var));
            flag_map.insert(off, var);
        }

        let has_live_shadow_load = sb.has_load_ram
            && sb.nodes.iter().enumerate().any(|(node_idx, node)| {
                node.opt.insts.iter().enumerate().any(|(inst_idx, inst)| {
                    let crate::pcode_opt::OptInstKind::Ops { ops, .. } = &inst.kind else {
                        return false;
                    };
                    ops.iter().enumerate().any(|(op_idx, op)| {
                        matches!(op, OptOp::LoadRam { .. })
                            && !dead_loads.contains(&ShadowLoadSite {
                                node_idx,
                                inst_idx,
                                op_idx,
                            })
                    })
                })
            });
        let mru = if has_live_shadow_load || sb.has_store_ram {
            let tag = b.declare_var(types::I64);
            let ptr = b.declare_var(ptr_ty);
            let inv = b.ins().iconst(types::I64, TLB_INVALID_TAG as i64);
            let zero = b.ins().iconst(ptr_ty, 0);
            b.def_var(tag, inv);
            b.def_var(ptr, zero);
            Some((tag, ptr))
        } else {
            None
        };

        let (uniform4_buckets, uniform8_buckets) = compute_uniform_buckets(
            sb,
            pin_plan,
            &pinned,
            &const_buckets,
            shadow_mode,
            entry_reg_shadow,
            &dead_loads,
        );

        Self {
            vm,
            vm_ro,
            tlb,
            shadow_reg,
            shadow_mem,
            ptr_ty,
            pin_shift,
            pinned,
            pinned_written,
            const_buckets,
            flag_vars,
            flag_map,
            deferred_flags: new_fast_map(),
            uniform4_buckets,
            uniform8_buckets,
            uniform_uniques: new_fast_map(),
            uniques: new_fast_map(),
            mru,
            load_sig,
            store_sig,
            #[cfg(all(target_arch = "x86_64", unix))]
            use_preserve_all: void_ret,
            shadow_mode,
            dead_loads,
            cur_node_idx: 0,
        }
    }

    #[inline]
    pub(crate) fn clear_uniques(&mut self) {
        self.uniques.clear();
        self.uniform_uniques.clear();
    }

    /// Minimum `regs` byte span required to cover every materialized `flag_vars` entry.
    #[inline]
    pub(crate) fn min_regs_bytes(&self) -> usize {
        self.flag_vars
            .iter()
            .map(|&(off, _)| (off as usize).saturating_add(1))
            .max()
            .unwrap_or(0)
    }

    #[inline]
    pub(crate) fn drop_dead_flags(&mut self, dead: &FastSet<u32>) {
        if !dead.is_empty() && !self.deferred_flags.is_empty() {
            self.deferred_flags.retain(|off, _| !dead.contains(off));
        }
    }

    pub(crate) fn save_deferred_flags(&self) -> FastMap<u32, (Value, Option<Value>)> {
        self.deferred_flags.clone()
    }

    pub(crate) fn restore_deferred_flags(&mut self, saved: FastMap<u32, (Value, Option<Value>)>) {
        self.deferred_flags = saved;
    }

    #[inline]
    pub(crate) fn clear_deferred_flags(&mut self) {
        self.deferred_flags.clear();
    }

    #[inline]
    pub(crate) fn clear_uniform_uniques(&mut self) {
        self.uniform_uniques.clear();
    }

    pub(crate) fn flush_deferred_flags(&mut self, b: &mut FunctionBuilder<'_>) {
        if self.deferred_flags.is_empty() {
            return;
        }
        let mut items: Vec<(u32, (Value, Option<Value>))> =
            core::mem::take(&mut self.deferred_flags)
                .into_iter()
                .collect();
        items.sort_unstable_by_key(|&(off, _)| off);
        for (off, (a, ob)) in items {
            if let Some(&fvar) = self.flag_map.get(&off) {
                let v = match ob {
                    Some(b_val) => b.ins().bor(a, b_val),
                    None => a,
                };
                b.def_var(fvar, v);
            }
        }
    }

    /// Pre-declares and zero-initializes every `Unique` destination in `ops` before entering
    /// intra-instruction control-flow blocks so Cranelift SSA stays dominated along all paths.
    pub(crate) fn predeclare_uniques(&mut self, b: &mut FunctionBuilder<'_>, ops: &[OptOp]) {
        let zero = b.ins().iconst(types::I64, 0);
        for &op in ops {
            let dst = match op {
                OptOp::Alu { dst, .. }
                | OptOp::SubPiece { dst, .. }
                | OptOp::LoadRam { dst, .. }
                | OptOp::DivRem { dst, .. } => dst,
                _ => continue,
            };
            if let OptDest::Unique { offset, size } = dst {
                let var = *self
                    .uniques
                    .entry((offset, size))
                    .or_insert_with(|| b.declare_var(types::I64));
                b.def_var(var, zero);
            }
        }
    }

    #[inline]
    fn load_reg_base(&self, b: &mut FunctionBuilder<'_>, ctx_ptr: Value) -> Value {
        b.ins().load(
            self.ptr_ty,
            self.vm,
            ctx_ptr,
            shadow_frame_off::REG_SHADOW_BITS as i32,
        )
    }

    /// Flushes all written pinned bucket masks and packed flag shadow bits to `reg_shadow_bits`.
    pub(crate) fn flush_all(&self, b: &mut FunctionBuilder<'_>, ctx_ptr: Value) {
        self.flush_all_inner(b, ctx_ptr, true);
    }

    /// Flushes written pinned masks and materialized `flag_vars` without reading `deferred_flags`
    /// (used in fault/bailout rollback blocks so post-fault deferred SSA values are never used).
    pub(crate) fn flush_all_ignoring_deferred(&self, b: &mut FunctionBuilder<'_>, ctx_ptr: Value) {
        self.flush_all_inner(b, ctx_ptr, false);
    }

    fn flush_all_inner(&self, b: &mut FunctionBuilder<'_>, ctx_ptr: Value, use_deferred: bool) {
        if self.pinned_written.is_empty() && self.flag_vars.is_empty() {
            return;
        }
        let base = self.load_reg_base(b, ctx_ptr);
        for &(q, var) in &self.pinned_written {
            let val = b.use_var(var);
            if self.pin_shift == 3 {
                let _st = b.ins().istore8(self.shadow_reg, val, base, q as i32);
            } else {
                let byte_off = (q >> 1) as i32;
                let cur = b.ins().uload8(types::I64, self.shadow_reg, base, byte_off);
                let sh = i64::from((q & 1) * 4);
                let keep = !(0x0Fi64 << sh);
                let cleared = b.ins().band_imm_s(cur, keep);
                let masked = b.ins().band_imm_s(val, 0x0F);
                let placed = if sh > 0 {
                    b.ins().ishl_imm_s(masked, sh)
                } else {
                    masked
                };
                let merged = b.ins().bor(cleared, placed);
                let _st = b.ins().istore8(self.shadow_reg, merged, base, byte_off);
            }
        }
        for &(off, fvar) in &self.flag_vars {
            let fval = if use_deferred && let Some(&(a, ob)) = self.deferred_flags.get(&off) {
                match ob {
                    Some(b_val) => b.ins().bor(a, b_val),
                    None => a,
                }
            } else {
                b.use_var(fvar)
            };
            let byte_off = (off >> 3) as i32;
            let lane = i64::from(off & 7);
            let cur = b.ins().uload8(types::I64, self.shadow_reg, base, byte_off);
            let cleared = b.ins().band_imm_s(cur, !(1i64 << lane));
            let nz = b.ins().icmp_imm_s(IntCC::NotEqual, fval, 0);
            let bit = b.ins().uextend(types::I64, nz);
            let placed = if lane > 0 {
                b.ins().ishl_imm_s(bit, lane)
            } else {
                bit
            };
            let merged = b.ins().bor(cleared, placed);
            let _st = b.ins().istore8(self.shadow_reg, merged, base, byte_off);
        }
    }

    #[inline]
    pub(crate) fn has_entry_guard(&self) -> bool {
        !self.const_buckets.is_empty()
            || (self.shadow_mode == SHADOW_MODE_BITEXACT_SPECIALIZED
                && (!self.uniform4_buckets.is_empty() || !self.uniform8_buckets.is_empty()))
    }

    #[inline]
    pub(crate) fn is_load_dead(&self, inst_idx: usize, op_idx: usize) -> bool {
        !self.dead_loads.is_empty()
            && self.dead_loads.contains(&ShadowLoadSite {
                node_idx: self.cur_node_idx,
                inst_idx,
                op_idx,
            })
    }

    /// Emits a one-time entry guard verifying `reg_shadow_bits` matches every constant bucket
    /// assumed by `SHADOW_MODE_BITEXACT_SPECIALIZED`, branching to `mismatch_blk` on mismatch.
    pub(crate) fn emit_const_guard(
        &self,
        b: &mut FunctionBuilder<'_>,
        ctx_ptr: Value,
        mismatch_blk: ClifBlock,
    ) {
        if self.has_entry_guard() {
            let base = self.load_reg_base(b, ctx_ptr);
            emit_const_bucket_guard(
                b,
                ShadowGuardSpec {
                    base,
                    shadow_reg: self.shadow_reg,
                    pin_shift: self.pin_shift,
                    const_buckets: &self.const_buckets,
                    uniform4: &self.uniform4_buckets,
                    uniform8: &self.uniform8_buckets,
                    guard_uniform: self.shadow_mode == SHADOW_MODE_BITEXACT_SPECIALIZED,
                    mismatch_blk,
                },
            );
        }
    }

    /// Reads the `size`-bit LSB-first shadow mask for register slice `[offset, offset + size)`.
    pub(crate) fn read_reg(
        &self,
        b: &mut FunctionBuilder<'_>,
        ctx_ptr: Value,
        offset: u32,
        size: u8,
    ) -> Value {
        let mask = bit_mask(size);
        if size == 1
            && let Some(&fvar) = self.flag_map.get(&offset)
        {
            let fval = if let Some(&(a, ob)) = self.deferred_flags.get(&offset) {
                match ob {
                    Some(b_val) => b.ins().bor(a, b_val),
                    None => a,
                }
            } else {
                b.use_var(fvar)
            };
            let nz = b.ins().icmp_imm_s(IntCC::NotEqual, fval, 0);
            return b.ins().uextend(types::I64, nz);
        }
        let q = offset >> self.pin_shift;
        if let Some(&c) = self.const_buckets.get(&q)
            && ((offset & ((1u32 << self.pin_shift) - 1)) as u8).saturating_add(size)
                <= (1u8 << self.pin_shift)
        {
            let lane = (offset & ((1u32 << self.pin_shift) - 1)) as u8;
            return b.ins().iconst(types::I64, i64::from(c >> lane) & mask);
        }
        if let Some(&var) = self.pinned.get(&q) {
            let full = b.use_var(var);
            let lane = i64::from(offset & ((1u32 << self.pin_shift) - 1));
            let shifted = if lane > 0 {
                b.ins().ushr_imm_s(full, lane)
            } else {
                full
            };
            return if lane == 0 && size == (1u8 << self.pin_shift) {
                shifted
            } else {
                b.ins().band_imm_s(shifted, mask)
            };
        }
        let base = self.load_reg_base(b, ctx_ptr);
        let byte_off = (offset >> 3) as i32;
        let bit_off = i64::from(offset & 7);
        let raw = if bit_off + i64::from(size) <= 8 {
            b.ins().uload8(types::I64, self.shadow_reg, base, byte_off)
        } else {
            b.ins().uload16(types::I64, self.shadow_reg, base, byte_off)
        };
        let shifted = if bit_off > 0 {
            b.ins().ushr_imm_s(raw, bit_off)
        } else {
            raw
        };
        b.ins().band_imm_s(shifted, mask)
    }

    /// Writes the `size`-bit LSB-first shadow mask for register slice `[offset, offset + size)`.
    pub(crate) fn write_reg(
        &self,
        b: &mut FunctionBuilder<'_>,
        ctx_ptr: Value,
        offset: u32,
        size: u8,
        val: Value,
    ) {
        let mask = bit_mask(size);
        if size == 1
            && let Some(&fvar) = self.flag_map.get(&offset)
        {
            let bit = b.ins().band_imm_s(val, 1);
            b.def_var(fvar, bit);
            return;
        }
        let q = offset >> self.pin_shift;
        if self.const_buckets.contains_key(&q)
            && ((offset & ((1u32 << self.pin_shift) - 1)) as u8).saturating_add(size)
                <= (1u8 << self.pin_shift)
        {
            return;
        }
        if let Some(&var) = self.pinned.get(&q) {
            let bucket_bytes = 1u8 << self.pin_shift;
            let lane = i64::from(offset & (u32::from(bucket_bytes) - 1));
            let next = if size == bucket_bytes && lane == 0 {
                val
            } else {
                let cur = b.use_var(var);
                let cleared = b.ins().band_imm_s(cur, !(mask << lane));
                let masked = b.ins().band_imm_s(val, mask);
                let placed = if lane > 0 {
                    b.ins().ishl_imm_s(masked, lane)
                } else {
                    masked
                };
                b.ins().bor(cleared, placed)
            };
            b.def_var(var, next);
            return;
        }
        self.write_reg_mem(b, ctx_ptr, offset, size, val);
    }

    /// Writes `val` directly into `reg_shadow_bits` (used for unpinned regs and rollback exits).
    pub(crate) fn write_reg_mem(
        &self,
        b: &mut FunctionBuilder<'_>,
        ctx_ptr: Value,
        offset: u32,
        size: u8,
        val: Value,
    ) {
        let mask = bit_mask(size);
        let base = self.load_reg_base(b, ctx_ptr);
        let byte_off = (offset >> 3) as i32;
        let bit_off = i64::from(offset & 7);
        let masked = b.ins().band_imm_s(val, mask);
        let placed = if bit_off > 0 {
            b.ins().ishl_imm_s(masked, bit_off)
        } else {
            masked
        };
        let keep = !(mask << bit_off);
        if bit_off + i64::from(size) <= 8 {
            let cur = b.ins().uload8(types::I64, self.shadow_reg, base, byte_off);
            let cleared = b.ins().band_imm_s(cur, keep);
            let merged = b.ins().bor(cleared, placed);
            let _st = b.ins().istore8(self.shadow_reg, merged, base, byte_off);
        } else {
            let cur = b.ins().uload16(types::I64, self.shadow_reg, base, byte_off);
            let cleared = b.ins().band_imm_s(cur, keep);
            let merged = b.ins().bor(cleared, placed);
            let _st = b.ins().istore16(self.shadow_reg, merged, base, byte_off);
        }
    }

    pub(crate) fn read_operand(
        &self,
        b: &mut FunctionBuilder<'_>,
        ctx_ptr: Value,
        op: OptOperand,
    ) -> Value {
        match op {
            OptOperand::Const { .. } => b.ins().iconst(types::I64, 0),
            OptOperand::Reg { offset, size } => self.read_reg(b, ctx_ptr, offset, size),
            OptOperand::Unique { offset, size } => match self.uniques.get(&(offset, size)) {
                Some(&var) => b.use_var(var),
                None => b.ins().iconst(types::I64, 0),
            },
        }
    }

    pub(crate) fn write_dest(
        &mut self,
        b: &mut FunctionBuilder<'_>,
        ctx_ptr: Value,
        dst: OptDest,
        val: Value,
    ) {
        if let OptDest::Reg { offset, size: 1 } = dst {
            self.deferred_flags.remove(&offset);
        }
        match dst {
            OptDest::Reg { offset, size } => self.write_reg(b, ctx_ptr, offset, size, val),
            OptDest::Unique { offset, size } => {
                self.uniform_uniques.insert((offset, size), size == 1);
                let var = *self
                    .uniques
                    .entry((offset, size))
                    .or_insert_with(|| b.declare_var(types::I64));
                b.def_var(var, val);
            }
        }
    }

    fn is_flag_dest(&self, dst: OptDest) -> Option<Variable> {
        if let OptDest::Reg { offset, size: 1 } = dst {
            self.flag_map.get(&offset).copied()
        } else {
            None
        }
    }

    /// Propagates shadow masks for pure `Alu`, `SubPiece`, and `DivRem` operations.
    pub(crate) fn propagate_pure(
        &mut self,
        b: &mut FunctionBuilder<'_>,
        ctx_ptr: Value,
        op: OptOp,
    ) {
        match op {
            OptOp::Alu {
                op: opcode,
                dst,
                lhs,
                rhs,
            } => {
                if let Some(_fvar) = self.is_flag_dest(dst)
                    && let OptDest::Reg { offset, size: 1 } = dst
                    && !matches!(
                        opcode,
                        PcodeOp::Copy
                            | PcodeOp::IntZExt
                            | PcodeOp::IntSExt
                            | PcodeOp::Piece
                            | PcodeOp::IntXor
                            | PcodeOp::BoolXor
                            | PcodeOp::IntSub
                            | PcodeOp::IntAnd
                            | PcodeOp::IntMult
                            | PcodeOp::BoolAnd
                            | PcodeOp::IntOr
                            | PcodeOp::BoolOr
                    )
                {
                    // Defer unsmeared `(ta, tb)` with zero hot instructions; dropped at dead
                    // loop back-edges or materialized on cold exits / flag reads.
                    if self.const_operand_nonzero(lhs)
                        || rhs.is_some_and(|r| self.const_operand_nonzero(r))
                    {
                        let one = b.ins().iconst(types::I64, 1);
                        self.deferred_flags.insert(offset, (one, None));
                        return;
                    }
                    let ta = self.read_operand(b, ctx_ptr, lhs);
                    let pair = match rhs {
                        Some(OptOperand::Const { .. }) | None => (ta, None),
                        Some(r) => {
                            let tb = self.read_operand(b, ctx_ptr, r);
                            if matches!(lhs, OptOperand::Const { .. }) {
                                (tb, None)
                            } else {
                                (ta, Some(tb))
                            }
                        }
                    };
                    self.deferred_flags.insert(offset, pair);
                    return;
                }
                if let OptDest::Reg { offset, size: 1 } = dst {
                    self.deferred_flags.remove(&offset);
                }
                let res = self.eval_alu(b, ctx_ptr, opcode, dst.size(), lhs, rhs);
                let res_uniform = self.alu_result_uniform(opcode, dst.size(), lhs, rhs);
                self.write_dest_u(b, ctx_ptr, dst, res, res_uniform);
            }
            OptOp::SubPiece {
                dst,
                src,
                byte_offset,
            } => {
                let res = if byte_offset >= 8 {
                    b.ins().iconst(types::I64, 0)
                } else {
                    let s = self.read_operand(b, ctx_ptr, src);
                    let shifted = if byte_offset > 0 {
                        b.ins().ushr_imm_s(s, i64::from(byte_offset))
                    } else {
                        s
                    };
                    b.ins().band_imm_s(shifted, bit_mask(dst.size()))
                };
                self.write_dest(b, ctx_ptr, dst, res);
            }
            OptOp::DivRem { dst, lhs, rhs, .. } => {
                let res = self.smear_pair(b, ctx_ptr, lhs, Some(rhs), dst.size());
                self.write_dest_u(b, ctx_ptr, dst, res, true);
            }
            _ => {}
        }
    }

    fn eval_alu(
        &self,
        b: &mut FunctionBuilder<'_>,
        ctx_ptr: Value,
        opcode: PcodeOp,
        dst_size: u8,
        lhs: OptOperand,
        rhs: Option<OptOperand>,
    ) -> Value {
        match opcode {
            PcodeOp::Copy | PcodeOp::IntZExt => {
                let s = self.read_operand(b, ctx_ptr, lhs);
                b.ins().band_imm_s(s, bit_mask(dst_size))
            }
            PcodeOp::IntSExt => {
                let s = self.read_operand(b, ctx_ptr, lhs);
                if dst_size <= lhs.size() {
                    return b.ins().band_imm_s(s, bit_mask(dst_size));
                }
                let src_sz = lhs.size();
                let sign_sh = i64::from(src_sz.saturating_sub(1));
                let shifted_s = if sign_sh > 0 {
                    b.ins().ushr_imm_s(s, sign_sh)
                } else {
                    s
                };
                let sign_bit = b.ins().band_imm_s(shifted_s, 1);
                let ext_mask = bit_mask(dst_size) & !bit_mask(src_sz);
                let nz = b.ins().icmp_imm_s(IntCC::NotEqual, sign_bit, 0);
                let zero = b.ins().iconst(types::I64, 0);
                let ext_val = b.ins().iconst(types::I64, ext_mask);
                let hi = b.ins().select(nz, ext_val, zero);
                b.ins().bor(s, hi)
            }
            PcodeOp::Piece => {
                let Some(lo_op) = rhs else {
                    return b.ins().iconst(types::I64, 0);
                };
                let lo = self.read_operand(b, ctx_ptr, lo_op);
                let hi = self.read_operand(b, ctx_ptr, lhs);
                let sh = i64::from(lo_op.size());
                let combined = if sh >= 8 {
                    lo
                } else {
                    let hi_sh = b.ins().ishl_imm_s(hi, sh);
                    b.ins().bor(lo, hi_sh)
                };
                b.ins().band_imm_s(combined, bit_mask(dst_size))
            }
            PcodeOp::IntXor | PcodeOp::BoolXor | PcodeOp::IntSub => {
                if rhs == Some(lhs) {
                    b.ins().iconst(types::I64, 0)
                } else {
                    self.smear_pair(b, ctx_ptr, lhs, rhs, dst_size)
                }
            }
            PcodeOp::IntAnd | PcodeOp::IntMult | PcodeOp::BoolAnd => {
                if is_const_zero(lhs) || rhs.is_some_and(is_const_zero) {
                    b.ins().iconst(types::I64, 0)
                } else {
                    self.smear_pair(b, ctx_ptr, lhs, rhs, dst_size)
                }
            }
            PcodeOp::IntOr | PcodeOp::BoolOr => {
                let is_bool = opcode == PcodeOp::BoolOr;
                if is_const_ones(lhs, is_bool) || rhs.is_some_and(|r| is_const_ones(r, is_bool)) {
                    b.ins().iconst(types::I64, 0)
                } else {
                    self.smear_pair(b, ctx_ptr, lhs, rhs, dst_size)
                }
            }
            _ => self.smear_pair(b, ctx_ptr, lhs, rhs, dst_size),
        }
    }

    fn combine_pair(
        &self,
        b: &mut FunctionBuilder<'_>,
        ctx_ptr: Value,
        lhs: OptOperand,
        rhs: Option<OptOperand>,
    ) -> Value {
        let ta = self.read_operand(b, ctx_ptr, lhs);
        match rhs {
            Some(OptOperand::Const { .. }) | None => ta,
            Some(r) => {
                let tb = self.read_operand(b, ctx_ptr, r);
                if matches!(lhs, OptOperand::Const { .. }) {
                    tb
                } else {
                    b.ins().bor(ta, tb)
                }
            }
        }
    }

    fn write_dest_u(
        &mut self,
        b: &mut FunctionBuilder<'_>,
        ctx_ptr: Value,
        dst: OptDest,
        val: Value,
        uniform: bool,
    ) {
        self.write_dest(b, ctx_ptr, dst, val);
        if let OptDest::Unique { offset, size } = dst {
            self.uniform_uniques.insert((offset, size), uniform);
        }
    }

    fn is_operand_uniform(&self, op: OptOperand, want_size: u8) -> bool {
        match op {
            OptOperand::Const { .. } => true,
            OptOperand::Unique { offset, size } => {
                size == want_size
                    && (size == 1
                        || self
                            .uniform_uniques
                            .get(&(offset, size))
                            .copied()
                            .unwrap_or(false))
            }
            OptOperand::Reg { offset, size } => {
                if size != want_size {
                    return false;
                }
                if size == 1 {
                    return true;
                }
                let q = offset >> self.pin_shift;
                if let Some(&c) = self.const_buckets.get(&q) {
                    if size == 4 && (offset & 3) == 0 {
                        let sh = if self.pin_shift == 3 { offset & 4 } else { 0 };
                        let nib = (c >> sh) & 0x0F;
                        return nib == 0 || nib == 0x0F;
                    }
                    if size == 8 && (offset & 7) == 0 && self.pin_shift == 3 {
                        return c == 0 || c == 0xFF;
                    }
                }
                if size == 4 && (offset & 3) == 0 {
                    self.uniform4_buckets.contains(&q)
                } else if size == 8 && (offset & 7) == 0 {
                    self.uniform8_buckets.contains(&q)
                } else {
                    false
                }
            }
        }
    }

    fn alu_result_uniform(
        &self,
        opcode: PcodeOp,
        dst_size: u8,
        lhs: OptOperand,
        _rhs: Option<OptOperand>,
    ) -> bool {
        if dst_size == 1 {
            return true;
        }
        match opcode {
            PcodeOp::Copy | PcodeOp::IntZExt => self.is_operand_uniform(lhs, dst_size),
            PcodeOp::IntSExt => self.is_operand_uniform(lhs, lhs.size()),
            PcodeOp::Piece => false,
            _ => true,
        }
    }

    fn const_operand_nonzero(&self, op: OptOperand) -> bool {
        let OptOperand::Reg { offset, size } = op else {
            return false;
        };
        let bmask = (1u32 << self.pin_shift) - 1;
        (0..u32::from(size.min(8))).any(|i| {
            offset.checked_add(i).is_some_and(|bo| {
                self.const_buckets
                    .get(&(bo >> self.pin_shift))
                    .is_some_and(|&c| ((c >> (bo & bmask)) & 1) != 0)
            })
        })
    }

    fn smear_pair(
        &self,
        b: &mut FunctionBuilder<'_>,
        ctx_ptr: Value,
        lhs: OptOperand,
        rhs: Option<OptOperand>,
        dst_size: u8,
    ) -> Value {
        if self.const_operand_nonzero(lhs) || rhs.is_some_and(|r| self.const_operand_nonzero(r)) {
            return b.ins().iconst(types::I64, bit_mask(dst_size));
        }
        let combined = self.combine_pair(b, ctx_ptr, lhs, rhs);
        if self.is_operand_uniform(lhs, dst_size)
            && rhs.is_none_or(|r| self.is_operand_uniform(r, dst_size))
        {
            return combined;
        }
        let nz = b.ins().icmp_imm_s(IntCC::NotEqual, combined, 0);
        if dst_size == 1 {
            return b.ins().uextend(types::I64, nz);
        }
        let zero = b.ins().iconst(types::I64, 0);
        let full = b.ins().iconst(types::I64, bit_mask(dst_size));
        b.ins().select(nz, full, zero)
    }
}

#[inline]
pub(super) const fn bit_mask(size: u8) -> i64 {
    if size >= 8 {
        0xFF
    } else if size == 0 {
        0
    } else {
        (1i64 << size) - 1
    }
}

#[inline]
const fn is_const_zero(op: OptOperand) -> bool {
    matches!(op, OptOperand::Const { value: 0, .. })
}

#[inline]
const fn is_const_ones(op: OptOperand, is_bool: bool) -> bool {
    match op {
        OptOperand::Const { value, size } => {
            if is_bool {
                value != 0
            } else {
                let m = width_mask(size);
                (value & m) == m
            }
        }
        _ => false,
    }
}
