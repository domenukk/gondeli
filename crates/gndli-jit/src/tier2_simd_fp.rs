// SPDX-License-Identifier: MIT OR Apache-2.0
//! Tier-2 Cranelift `0.138` native 128-bit packed SIMD (`F64X2` / `F32X4`) floating-point
//! lowering and exclusive 128-bit vector register pinning (`vec_pinned`) for
//! [`crate::pcode_opt::OptOp::VecFloat`].

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    Block as ClifBlock, Endianness, InstBuilder, MemFlagsData, Value, types,
};
use cranelift_frontend::FunctionBuilder;
use gndli_core::{FastMap, FastSet, new_fast_map, new_fast_set};

use crate::pcode_opt::{
    FpArchFlavor, FpMinMaxStyle, FpPrecision, FpRoundMode, OptDest, OptInstKind, OptOp, OptOperand,
    VecFloatKind, VecFpShape, VecLoc,
};
use crate::superblock::SuperBlock;
use crate::tier2_emit::{LowerEnv, PinPlan};
use crate::tier2_fp_ext::{X86_CMP_LUT, emit_inexact_zero_dep, emit_pure_int_round};

/// Maximum number of exclusive 16-byte vector register slots promoted to whole-function `I64X2`
/// SSA `Variable`s (keeps hot AVX2/NEON FP loops inside host XMM/V registers with zero spills).
#[cfg(target_arch = "aarch64")]
const MAX_PINNED_VECS: usize = 12;
#[cfg(not(target_arch = "aarch64"))]
const MAX_PINNED_VECS: usize = 8;

/// Static plan of 16-byte vector register slots eligible for whole-function `I64X2` SSA pinning.
#[derive(Default)]
pub(crate) struct VecPinPlan {
    /// Sorted list of `(byte_offset, written)` pairs for exclusive 16-byte vector slots.
    pub(crate) slots: Vec<(u32, bool)>,
    /// Updated minimum `regs_ptr` byte length covering all pinned vector slots.
    pub(crate) min_regs_bytes: usize,
}

/// Computes which 16-byte register slots in `sb` are accessed **exclusively** by aligned
/// [`OptOp::VecFloat`] ops (disjoint from all scalar register accesses, `undo_slots`, and
/// `pin_plan.buckets`) and promotes the hottest [`MAX_PINNED_VECS`] into host SIMD registers.
pub(crate) fn compute_vec_pin_plan(sb: &SuperBlock, pin_plan: &PinPlan) -> VecPinPlan {
    let mut vec_counts: FastMap<u32, (usize, bool, bool)> = new_fast_map();
    let mut scalar_ranges: Vec<(u32, u32)> = Vec::new();
    let mut all_vec_offs: FastSet<u32> = new_fast_set();
    let mut zero_banks: Vec<(u32, u16, u8, u8, u8)> = Vec::new();
    let mut has_any_vec = false;

    let mut rec_scalar = |off: u32, sz: u8| {
        scalar_ranges.push((off, off.saturating_add(u32::from(sz))));
    };

    for node in &sb.nodes {
        let w = node.loop_weight;
        for inst in &node.opt.insts {
            let OptInstKind::Ops {
                ops, undo_slots, ..
            } = &inst.kind
            else {
                continue;
            };
            for slot in undo_slots {
                rec_scalar(slot.reg_offset, slot.size);
            }
            for &op in ops {
                match op {
                    OptOp::VecFloat {
                        kind, dst, a, b, c, ..
                    } => {
                        has_any_vec = true;
                        let is_data = kind != VecFloatKind::Zero;
                        if let VecLoc::Reg(off) = dst {
                            all_vec_offs.insert(off);
                            let e = vec_counts.entry(off).or_insert((0, false, false));
                            e.0 = e.0.saturating_add(w);
                            e.1 = true;
                            e.2 |= is_data;
                        }
                        if is_data && let VecLoc::Reg(off) = a {
                            all_vec_offs.insert(off);
                            let e = vec_counts.entry(off).or_insert((0, false, false));
                            e.0 = e.0.saturating_add(w);
                            e.2 = true;
                        }
                        for loc in [b, c].into_iter().flatten() {
                            if let VecLoc::Reg(off) = loc {
                                all_vec_offs.insert(off);
                                let e = vec_counts.entry(off).or_insert((0, false, false));
                                e.0 = e.0.saturating_add(w);
                                e.2 = true;
                            }
                        }
                    }
                    OptOp::VecInt {
                        kind,
                        dst,
                        a,
                        b,
                        c,
                        scalar,
                    } => {
                        if let crate::pcode_opt::VecIntKind::ZeroBank {
                            base,
                            stride,
                            count,
                            start_off,
                            end_off,
                        } = kind
                        {
                            zero_banks.push((base, stride, count, start_off, end_off));
                            continue;
                        }
                        has_any_vec = true;
                        match dst {
                            crate::pcode_opt::VecIntDest::Vec(VecLoc::Reg(off)) => {
                                all_vec_offs.insert(off);
                                let e = vec_counts.entry(off).or_insert((0, false, false));
                                e.0 = e.0.saturating_add(w);
                                e.1 = true;
                                e.2 = true;
                            }
                            crate::pcode_opt::VecIntDest::Scalar(OptDest::Reg { offset, size }) => {
                                rec_scalar(offset, size);
                            }
                            _ => {}
                        }
                        if let Some(OptOperand::Reg { offset, size }) = scalar {
                            rec_scalar(offset, size);
                        }
                        let reads_a =
                            !matches!(kind, crate::pcode_opt::VecIntKind::ScalarToVecZero(_))
                                && !(matches!(kind, crate::pcode_opt::VecIntKind::Splat(_))
                                    && scalar.is_some());
                        let a_opt = reads_a.then_some(a);
                        for loc in [a_opt, b, c].into_iter().flatten() {
                            if let VecLoc::Reg(off) = loc {
                                all_vec_offs.insert(off);
                                let e = vec_counts.entry(off).or_insert((0, false, false));
                                e.0 = e.0.saturating_add(w);
                                e.2 = true;
                            }
                        }
                    }
                    OptOp::VecMem {
                        is_store,
                        addr,
                        lo,
                        hi,
                    } => {
                        has_any_vec = true;
                        if let OptOperand::Reg { offset, size } = addr {
                            rec_scalar(offset, size);
                        }
                        for loc in [Some(lo), hi].into_iter().flatten() {
                            if let VecLoc::Reg(off) = loc {
                                all_vec_offs.insert(off);
                                let e = vec_counts.entry(off).or_insert((0, false, false));
                                e.0 = e.0.saturating_add(w);
                                e.1 |= !is_store;
                                e.2 = true;
                            }
                        }
                    }
                    OptOp::AvxGather {
                        dst_reg,
                        mask_reg,
                        idx_reg,
                        base_addr,
                        full_vec_bytes,
                        ..
                    } => {
                        has_any_vec = true;
                        if let OptOperand::Reg { offset, size } = base_addr {
                            rec_scalar(offset, size);
                        }
                        let mut off = 0u32;
                        while off < u32::from(full_vec_bytes) {
                            for (voff, is_w) in [
                                (dst_reg + off, true),
                                (mask_reg + off, true),
                                (idx_reg + off, false),
                            ] {
                                all_vec_offs.insert(voff);
                                let e = vec_counts.entry(voff).or_insert((0, false, false));
                                e.0 = e.0.saturating_add(w);
                                e.1 |= is_w;
                                e.2 = true;
                            }
                            off += 16;
                        }
                    }
                    _ => visit_scalar_op_regs(op, &mut rec_scalar),
                }
            }
        }
    }

    if !has_any_vec {
        return VecPinPlan {
            slots: Vec::new(),
            min_regs_bytes: pin_plan.min_regs_bytes,
        };
    }

    let mut zero_unaligned: FastSet<u32> = new_fast_set();
    for (&off, entry) in &mut vec_counts {
        let end = off.saturating_add(16);
        for &(base, stride, count, start_off, end_off) in &zero_banks {
            let span = u32::from(end_off.saturating_sub(start_off)) & !15u32;
            if span == 0 {
                continue;
            }
            for i in 0..u32::from(count) {
                let z_start = base
                    .saturating_add(i.saturating_mul(u32::from(stride)))
                    .saturating_add(u32::from(start_off));
                let z_end = z_start.saturating_add(span);
                if off < z_end && end > z_start {
                    if off >= z_start && end <= z_end && (off - z_start).is_multiple_of(16) {
                        entry.1 = true;
                    } else {
                        zero_unaligned.insert(off);
                    }
                }
            }
        }
    }

    let pin_stride = 1u32 << pin_plan.pin_shift;
    for &(q, _) in &pin_plan.buckets {
        let s = q.saturating_mul(pin_stride);
        scalar_ranges.push((s, s.saturating_add(pin_stride)));
    }
    let vec_list: Vec<u32> = all_vec_offs.into_iter().collect();

    let mut ranked: Vec<(bool, usize, u32, bool)> = vec_counts
        .into_iter()
        .filter(|&(off, _)| {
            let end = off.saturating_add(16);
            if off > (i32::MAX as u32) - 16 || zero_unaligned.contains(&off) {
                return false;
            }
            if scalar_ranges.iter().any(|&(s, e)| off < e && end > s) {
                return false;
            }
            // Reject overlapping unaligned vector slots (e.g. `off` and `off + 8`).
            !vec_list
                .iter()
                .any(|&other| other != off && off < other.saturating_add(16) && end > other)
        })
        .map(|(off, (cnt, written, has_data))| (has_data, cnt, off, written))
        .collect();

    ranked.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    ranked.truncate(MAX_PINNED_VECS);

    let mut min_regs_bytes = pin_plan.min_regs_bytes;
    let mut slots = Vec::with_capacity(ranked.len());
    for (_, _, off, written) in ranked {
        slots.push((off, written));
        min_regs_bytes = min_regs_bytes.max((off as usize).saturating_add(16));
    }
    slots.sort_unstable_by_key(|&(off, _)| off);
    VecPinPlan {
        slots,
        min_regs_bytes,
    }
}

fn visit_scalar_op_regs(op: OptOp, f: &mut impl FnMut(u32, u8)) {
    let rec_op = |o: OptOperand, cb: &mut dyn FnMut(u32, u8)| {
        if let OptOperand::Reg { offset, size } = o {
            cb(offset, size);
        }
    };
    let rec_dst = |d: OptDest, cb: &mut dyn FnMut(u32, u8)| {
        if let OptDest::Reg { offset, size } = d {
            cb(offset, size);
        }
    };
    match op {
        OptOp::Alu { dst, lhs, rhs, .. } | OptOp::Float { dst, lhs, rhs, .. } => {
            rec_op(lhs, f);
            if let Some(r) = rhs {
                rec_op(r, f);
            }
            rec_dst(dst, f);
        }
        OptOp::FloatExt { dst, a, b, c, .. } => {
            rec_op(a, f);
            if let Some(bv) = b {
                rec_op(bv, f);
            }
            if let Some(cv) = c {
                rec_op(cv, f);
            }
            rec_dst(dst, f);
        }
        OptOp::SubPiece { dst, src, .. } => {
            rec_op(src, f);
            rec_dst(dst, f);
        }
        OptOp::LoadRam { dst, addr } | OptOp::LoadSpace { dst, addr, .. } => {
            rec_op(addr, f);
            rec_dst(dst, f);
        }
        OptOp::LoadRamPair {
            addr,
            dst_lo,
            dst_hi,
        } => {
            rec_op(addr, f);
            rec_dst(dst_lo, f);
            rec_dst(dst_hi, f);
        }
        OptOp::StoreRam { addr, val } | OptOp::StoreSpace { addr, val, .. } => {
            rec_op(addr, f);
            rec_op(val, f);
        }
        OptOp::StoreRamPair { addr, lo, hi } => {
            rec_op(addr, f);
            rec_op(lo, f);
            rec_op(hi, f);
        }
        OptOp::StoreRamQuad { addr, words } => {
            rec_op(addr, f);
            for w in words {
                rec_op(w, f);
            }
        }
        OptOp::ZeroCacheLine { addr } | OptOp::StoreRamSpan { addr, .. } => rec_op(addr, f),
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
            rec_op(lo, f);
            rec_op(hi, f);
            rec_op(div, f);
            rec_dst(dst_q, f);
            rec_dst(dst_r, f);
        }
        OptOp::BailIfNonZero { cond } | OptOp::CBranch { cond, .. } => rec_op(cond, f),
        OptOp::DivRem { dst, lhs, rhs, .. } | OptOp::UMulHi { dst, lhs, rhs } => {
            rec_op(lhs, f);
            rec_op(rhs, f);
            rec_dst(dst, f);
        }
        OptOp::BranchInd { target } => rec_op(target, f),
        OptOp::ArmBranchInd { target, tmode, .. } => {
            rec_op(target, f);
            rec_op(tmode, f);
        }
        OptOp::CsrAccess { dst, val, .. } | OptOp::FastSysreg { dst, val, .. } => {
            if let Some(v) = val {
                rec_op(v, f);
            }
            if let Some(d) = dst {
                rec_dst(d, f);
            }
        }
        OptOp::RvvOp { scalar, .. } => {
            if let Some(s) = scalar {
                rec_op(s, f);
            }
        }
        OptOp::AvxGather { base_addr, .. } => rec_op(base_addr, f),
        OptOp::Branch { .. }
        | OptOp::VecFloat { .. }
        | OptOp::VecInt { .. }
        | OptOp::VecMem { .. }
        | OptOp::CallOtherInline { .. } => {}
    }
}

#[inline]
fn bc_flags() -> MemFlagsData {
    MemFlagsData::new().with_endianness(Endianness::Little)
}

#[inline]
fn bail_if(b: &mut FunctionBuilder<'_>, cond: Value, bail_blk: Option<ClifBlock>) {
    if let Some(target) = bail_blk {
        let ok_blk = b.create_block();
        b.ins().brif(cond, target, &[], ok_blk, &[]);
        b.switch_to_block(ok_blk);
    }
}

pub(crate) fn read_vec_i64x2(
    b: &mut FunctionBuilder<'_>,
    env: &mut LowerEnv,
    loc: VecLoc,
) -> Value {
    match loc {
        VecLoc::Reg(off) => {
            if let Some(&var) = env.vec_pinned.get(&off) {
                return b.use_var(var);
            }
            env.flush_lazy_overlapping(b, off, 16);
            env.flush_reg_cache(b);
            let rp = env.load_regs_ptr(b);
            b.ins().load(types::I64X2, env.flags.regs, rp, off as i32)
        }
        VecLoc::Unique(off) => {
            if let Some(&val) = env.vec_uniques.get(&off) {
                return val;
            }
            let up = env.unique_ptr.unwrap_or_else(|| {
                b.ins().load(
                    env.ptr_ty,
                    env.flags.vm,
                    env.ctx_ptr,
                    crate::abi::ctx_off::UNIQUE_PTR as i32,
                )
            });
            b.ins().load(types::I64X2, env.flags.unique, up, off as i32)
        }
    }
}

pub(crate) fn write_vec_i64x2(
    b: &mut FunctionBuilder<'_>,
    env: &mut LowerEnv,
    loc: VecLoc,
    val: Value,
) {
    match loc {
        VecLoc::Reg(off) => {
            if let Some(&var) = env.vec_pinned.get(&off) {
                b.def_var(var, val);
                return;
            }
            env.lazy.drop_covered(off, 16);
            if env.lazy.has_reg_overlap(off, 16) {
                env.flush_lazy_overlapping(b, off, 16);
            }
            env.flush_reg_cache(b);
            let q_lo = off >> 3;
            let q_hi = off.saturating_add(15) >> 3;
            for qb in q_lo..=q_hi {
                let ver = env.reg_versions.entry(qb).or_insert(0);
                *ver = ver.wrapping_add(1);
            }
            let rp = env.load_regs_ptr(b);
            let _st = b.ins().store(env.flags.regs, val, rp, off as i32);
        }
        VecLoc::Unique(off) => {
            if env.ssa_uniques.contains(&(off, 16)) {
                env.vec_uniques.insert(off, val);
            } else {
                let up = env.unique_ptr.unwrap_or_else(|| {
                    b.ins().load(
                        env.ptr_ty,
                        env.flags.vm_ro,
                        env.ctx_ptr,
                        crate::abi::ctx_off::UNIQUE_PTR as i32,
                    )
                });
                let _st = b.ins().store(env.flags.unique, val, up, off as i32);
            }
        }
    }
}

/// Sanitizes an `I64X2` vector for `F32x2ZeroHi` (replaces upper 64 bits with `hi_bits` so
/// inactive upper lanes never trigger NaN/subnormal/div-by-zero hazards).
fn sanitize_shape(
    b: &mut FunctionBuilder<'_>,
    raw_i64x2: Value,
    shape: VecFpShape,
    hi_bits: u64,
) -> Value {
    if shape != VecFpShape::F32x2ZeroHi {
        return raw_i64x2;
    }
    let hi_c = b.ins().iconst(types::I64, hi_bits as i64);
    b.ins().insertlane(raw_i64x2, hi_c, 1)
}

#[inline]
fn to_vec_f(b: &mut FunctionBuilder<'_>, v_i64x2: Value, shape: VecFpShape) -> Value {
    match shape {
        VecFpShape::F64x2 => b.ins().bitcast(types::F64X2, bc_flags(), v_i64x2),
        VecFpShape::F32x4 | VecFpShape::F32x2ZeroHi => {
            b.ins().bitcast(types::F32X4, bc_flags(), v_i64x2)
        }
    }
}

#[inline]
fn to_vec_i(b: &mut FunctionBuilder<'_>, v_i64x2: Value, shape: VecFpShape) -> Value {
    match shape {
        VecFpShape::F64x2 => v_i64x2,
        VecFpShape::F32x4 | VecFpShape::F32x2ZeroHi => {
            b.ins().bitcast(types::I32X4, bc_flags(), v_i64x2)
        }
    }
}

#[inline]
fn from_vec_f(b: &mut FunctionBuilder<'_>, vf: Value) -> Value {
    b.ins().bitcast(types::I64X2, bc_flags(), vf)
}

#[inline]
fn splat_lane_const(b: &mut FunctionBuilder<'_>, shape: VecFpShape, val: u64) -> Value {
    match shape {
        VecFpShape::F64x2 => {
            let s = b.ins().iconst(types::I64, val as i64);
            b.ins().splat(types::I64X2, s)
        }
        VecFpShape::F32x4 | VecFpShape::F32x2ZeroHi => {
            let s = b.ins().iconst(types::I32, (val as u32) as i64);
            b.ins().splat(types::I32X4, s)
        }
    }
}

fn vec_nan_mask(b: &mut FunctionBuilder<'_>, vi: Value, shape: VecFpShape) -> Value {
    let (abs_m, exp_m) = match shape {
        VecFpShape::F64x2 => (0x7FFF_FFFF_FFFF_FFFFu64, 0x7FF0_0000_0000_0000u64),
        VecFpShape::F32x4 | VecFpShape::F32x2ZeroHi => (0x7FFF_FFFFu64, 0x7F80_0000u64),
    };
    let abs_c = splat_lane_const(b, shape, abs_m);
    let exp_c = splat_lane_const(b, shape, exp_m);
    let abs_v = b.ins().band(vi, abs_c);
    b.ins().icmp(IntCC::UnsignedGreaterThan, abs_v, exp_c)
}

fn vec_inf_or_nan_mask(b: &mut FunctionBuilder<'_>, vi: Value, shape: VecFpShape) -> Value {
    let (abs_m, exp_m) = match shape {
        VecFpShape::F64x2 => (0x7FFF_FFFF_FFFF_FFFFu64, 0x7FF0_0000_0000_0000u64),
        VecFpShape::F32x4 | VecFpShape::F32x2ZeroHi => (0x7FFF_FFFFu64, 0x7F80_0000u64),
    };
    let abs_c = splat_lane_const(b, shape, abs_m);
    let exp_c = splat_lane_const(b, shape, exp_m);
    let abs_v = b.ins().band(vi, abs_c);
    b.ins()
        .icmp(IntCC::UnsignedGreaterThanOrEqual, abs_v, exp_c)
}

fn vec_subnormal_mask(b: &mut FunctionBuilder<'_>, vi: Value, shape: VecFpShape) -> Value {
    let (abs_m, min_m1) = match shape {
        VecFpShape::F64x2 => (0x7FFF_FFFF_FFFF_FFFFu64, 0x0010_0000_0000_0000u64 - 1),
        VecFpShape::F32x4 | VecFpShape::F32x2ZeroHi => (0x7FFF_FFFFu64, 0x0080_0000u64 - 1),
    };
    let abs_c = splat_lane_const(b, shape, abs_m);
    let neg1 = splat_lane_const(b, shape, u64::MAX);
    let min_c = splat_lane_const(b, shape, min_m1);
    let abs_v = b.ins().band(vi, abs_c);
    let m1 = b.ins().iadd(abs_v, neg1);
    b.ins().icmp(IntCC::UnsignedLessThan, m1, min_c)
}

fn vec_exp_field(b: &mut FunctionBuilder<'_>, vi: Value, shape: VecFpShape) -> Value {
    let (abs_m, sh) = match shape {
        VecFpShape::F64x2 => (0x7FFF_FFFF_FFFF_FFFFu64, 52i64),
        VecFpShape::F32x4 | VecFpShape::F32x2ZeroHi => (0x7FFF_FFFFu64, 23i64),
    };
    let abs_c = splat_lane_const(b, shape, abs_m);
    let abs_v = b.ins().band(vi, abs_c);
    let sh_v = b.ins().iconst(types::I32, sh);
    b.ins().ushr(abs_v, sh_v)
}

fn bail_if_vec_any(b: &mut FunctionBuilder<'_>, mask_vec: Value, bail_blk: Option<ClifBlock>) {
    let any = b.ins().vany_true(mask_vec);
    bail_if(b, any, bail_blk);
}

/// Operands and metadata for [`emit_vec_float_op`].
#[derive(Clone, Copy)]
pub(crate) struct VecFloatEmit {
    pub(crate) kind: VecFloatKind,
    pub(crate) shape: VecFpShape,
    pub(crate) flavor: FpArchFlavor,
    pub(crate) dst: VecLoc,
    pub(crate) a: VecLoc,
    pub(crate) b: Option<VecLoc>,
    pub(crate) c: Option<VecLoc>,
}

/// Emits native 128-bit Cranelift SIMD IR for [`crate::pcode_opt::OptOp::VecFloat`].
pub(crate) fn emit_vec_float_op(
    b: &mut FunctionBuilder<'_>,
    env: &mut LowerEnv,
    emit: VecFloatEmit,
    bail_blk: Option<ClifBlock>,
) {
    let VecFloatEmit {
        kind,
        shape,
        flavor,
        dst,
        a: a_loc,
        b: b_loc,
        c: c_loc,
    } = emit;
    match kind {
        VecFloatKind::Zero => {
            let z = b.ins().iconst(types::I64, 0);
            let zv = b.ins().splat(types::I64X2, z);
            write_vec_i64x2(b, env, dst, zv);
            return;
        }
        VecFloatKind::Copy => {
            let v = read_vec_i64x2(b, env, a_loc);
            let out = sanitize_shape(b, v, shape, 0);
            write_vec_i64x2(b, env, dst, out);
            return;
        }
        _ => {}
    }

    let strict_fp = env.strict_fp;
    let caps = env.fp_caps;
    if !caps.has_simd128 || (matches!(kind, VecFloatKind::Fma { .. }) && !caps.has_fma) {
        let always = b.ins().iconst(types::I8, 1);
        bail_if(b, always, bail_blk);
        return;
    }

    let a_raw = read_vec_i64x2(b, env, a_loc);
    let a_san = sanitize_shape(b, a_raw, shape, 0);
    let a_i = to_vec_i(b, a_san, shape);

    let b_san = match (b_loc, kind) {
        (
            Some(bl),
            VecFloatKind::Fma {
                splat_b_lane: Some(lane),
                ..
            },
        ) => {
            let raw = read_vec_i64x2(b, env, bl);
            let splatted = match shape {
                VecFpShape::F64x2 => {
                    let elem = b.ins().extractlane(raw, lane);
                    b.ins().splat(types::I64X2, elem)
                }
                VecFpShape::F32x4 | VecFpShape::F32x2ZeroHi => {
                    let raw32 = b.ins().bitcast(types::I32X4, bc_flags(), raw);
                    let elem = b.ins().extractlane(raw32, lane);
                    let v32 = b.ins().splat(types::I32X4, elem);
                    b.ins().bitcast(types::I64X2, bc_flags(), v32)
                }
            };
            Some(sanitize_shape(b, splatted, shape, 0))
        }
        (Some(bl), VecFloatKind::Div) => {
            let raw = read_vec_i64x2(b, env, bl);
            // Put `1.0f32` in upper lanes of `F32x2ZeroHi` so `0.0 / 1.0 = 0.0` (never `0/0`).
            Some(sanitize_shape(b, raw, shape, 0x3F80_0000_3F80_0000))
        }
        (Some(bl), _) => {
            let raw = read_vec_i64x2(b, env, bl);
            Some(sanitize_shape(b, raw, shape, 0))
        }
        (None, _) => None,
    };
    let c_san = c_loc.map(|cl| {
        let raw = read_vec_i64x2(b, env, cl);
        sanitize_shape(b, raw, shape, 0)
    });

    let res_i64x2 = match kind {
        VecFloatKind::Add | VecFloatKind::Sub | VecFloatKind::Mul | VecFloatKind::Div => {
            let b_s = b_san.unwrap_or(a_san);
            let b_i = to_vec_i(b, b_s, shape);
            if strict_fp {
                let sa = vec_subnormal_mask(b, a_i, shape);
                let sb = vec_subnormal_mask(b, b_i, shape);
                let mut bad = b.ins().bor(sa, sb);
                if matches!(kind, VecFloatKind::Mul | VecFloatKind::Div) {
                    let bias: u64 = if shape == VecFpShape::F64x2 {
                        1023
                    } else {
                        127
                    };
                    let ea = vec_exp_field(b, a_i, shape);
                    let eb = vec_exp_field(b, b_i, shape);
                    let zero = splat_lane_const(b, shape, 0);
                    let a_nz = b.ins().icmp(IntCC::NotEqual, ea, zero);
                    let b_nz = b.ins().icmp(IntCC::NotEqual, eb, zero);
                    let tiny = if kind == VecFloatKind::Mul {
                        let both_nz = b.ins().band(a_nz, b_nz);
                        let sum = b.ins().iadd(ea, eb);
                        let lim = splat_lane_const(b, shape, bias + 1);
                        let low = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, sum, lim);
                        b.ins().band(both_nz, low)
                    } else {
                        let b_zero = b.ins().icmp(IntCC::Equal, eb, zero);
                        let bias_v = splat_lane_const(b, shape, bias);
                        let one_v = splat_lane_const(b, shape, 1);
                        let lhs_e = b.ins().iadd(ea, bias_v);
                        let rhs_e = b.ins().iadd(eb, one_v);
                        let low = b.ins().icmp(IntCC::UnsignedLessThanOrEqual, lhs_e, rhs_e);
                        let low_nz = b.ins().band(a_nz, low);
                        b.ins().bor(b_zero, low_nz)
                    };
                    bad = b.ins().bor(bad, tiny);
                }
                let na = vec_nan_mask(b, a_i, shape);
                let nb = vec_nan_mask(b, b_i, shape);
                let n_any = b.ins().bor(na, nb);
                bad = b.ins().bor(bad, n_any);
                bail_if_vec_any(b, bad, bail_blk);
            }
            let fa = to_vec_f(b, a_san, shape);
            let fb = to_vec_f(b, b_s, shape);
            let rf = match kind {
                VecFloatKind::Add => b.ins().fadd(fa, fb),
                VecFloatKind::Sub => b.ins().fsub(fa, fb),
                VecFloatKind::Mul => b.ins().fmul(fa, fb),
                _ => b.ins().fdiv(fa, fb),
            };
            let out = from_vec_f(b, rf);
            let out_i = to_vec_i(b, out, shape);
            let nan_out = vec_nan_mask(b, out_i, shape);
            bail_if_vec_any(b, nan_out, bail_blk);
            out
        }
        VecFloatKind::Sqrt => {
            if strict_fp {
                let sa = vec_subnormal_mask(b, a_i, shape);
                let na = vec_nan_mask(b, a_i, shape);
                let zero = splat_lane_const(b, shape, 0);
                // Negative nonzero input -> NaN (`INVALID_OP` -> bail pre-op so earlier lanes stay exact).
                let sign_bit = if shape == VecFpShape::F64x2 {
                    0x8000_0000_0000_0000u64
                } else {
                    0x8000_0000u64
                };
                let abs_m = if shape == VecFpShape::F64x2 {
                    0x7FFF_FFFF_FFFF_FFFFu64
                } else {
                    0x7FFF_FFFFu64
                };
                let sign_c = splat_lane_const(b, shape, sign_bit);
                let abs_c = splat_lane_const(b, shape, abs_m);
                let neg_m = b.ins().band(a_i, sign_c);
                let abs_v = b.ins().band(a_i, abs_c);
                let is_neg = b.ins().icmp(IntCC::NotEqual, neg_m, zero);
                let is_nz = b.ins().icmp(IntCC::NotEqual, abs_v, zero);
                let neg_nz = b.ins().band(is_neg, is_nz);
                let b0 = b.ins().bor(sa, na);
                let bad = b.ins().bor(b0, neg_nz);
                bail_if_vec_any(b, bad, bail_blk);
            }
            let fa = to_vec_f(b, a_san, shape);
            let rf = b.ins().sqrt(fa);
            let out = from_vec_f(b, rf);
            if !strict_fp {
                let out_i = to_vec_i(b, out, shape);
                let nan_out = vec_nan_mask(b, out_i, shape);
                bail_if_vec_any(b, nan_out, bail_blk);
            }
            out
        }
        VecFloatKind::Fma {
            neg_prod,
            neg_addend,
            ..
        } => {
            let b_s = b_san.unwrap_or(a_san);
            let c_s = c_san.unwrap_or(a_san);
            let b_i = to_vec_i(b, b_s, shape);
            let c_i = to_vec_i(b, c_s, shape);
            if strict_fp {
                let a_inf = vec_inf_or_nan_mask(b, a_i, shape);
                let b_inf = vec_inf_or_nan_mask(b, b_i, shape);
                let c_inf = vec_inf_or_nan_mask(b, c_i, shape);
                let sa = vec_subnormal_mask(b, a_i, shape);
                let sb = vec_subnormal_mask(b, b_i, shape);
                let (abs_m, safe_c, safe_prod) = if shape == VecFpShape::F64x2 {
                    (0x7FFF_FFFF_FFFF_FFFFu64, 54u64 << 52, 1129u64)
                } else {
                    (0x7FFF_FFFFu64, 25u64 << 23, 175u64)
                };
                let abs_c_mask = splat_lane_const(b, shape, abs_m);
                let safe_c_v = splat_lane_const(b, shape, safe_c);
                let safe_prod_v = splat_lane_const(b, shape, safe_prod);
                let abs_c = b.ins().band(c_i, abs_c_mask);
                let zero = splat_lane_const(b, shape, 0);
                let c_nz = b.ins().icmp(IntCC::NotEqual, abs_c, zero);
                let c_low = b.ins().icmp(IntCC::UnsignedLessThan, abs_c, safe_c_v);
                let c_bad = b.ins().band(c_nz, c_low);
                let ea = vec_exp_field(b, a_i, shape);
                let eb = vec_exp_field(b, b_i, shape);
                let a_nz = b.ins().icmp(IntCC::NotEqual, ea, zero);
                let b_nz = b.ins().icmp(IntCC::NotEqual, eb, zero);
                let both_nz = b.ins().band(a_nz, b_nz);
                let esum = b.ins().iadd(ea, eb);
                let prod_low = b.ins().icmp(IntCC::UnsignedLessThan, esum, safe_prod_v);
                let prod_bad = b.ins().band(both_nz, prod_low);
                let m0 = b.ins().bor(a_inf, b_inf);
                let m1 = b.ins().bor(c_inf, sa);
                let m2 = b.ins().bor(sb, c_bad);
                let m01 = b.ins().bor(m0, m1);
                let m23 = b.ins().bor(m2, prod_bad);
                let bad = b.ins().bor(m01, m23);
                bail_if_vec_any(b, bad, bail_blk);
            }
            let mut fa = to_vec_f(b, a_san, shape);
            let fb = to_vec_f(b, b_s, shape);
            let mut fc = to_vec_f(b, c_s, shape);
            if neg_prod {
                fa = b.ins().fneg(fa);
            }
            if neg_addend {
                fc = b.ins().fneg(fc);
            }
            let rf = b.ins().fma(fa, fb, fc);
            let out = from_vec_f(b, rf);
            if !strict_fp {
                let out_i = to_vec_i(b, out, shape);
                let nan_out = vec_nan_mask(b, out_i, shape);
                bail_if_vec_any(b, nan_out, bail_blk);
            }
            out
        }
        VecFloatKind::Round {
            mode,
            signal_inexact,
        } => {
            let na = vec_nan_mask(b, a_i, shape);
            let aarch64_host = cfg!(target_arch = "aarch64");
            let use_native = caps.has_round
                && mode != FpRoundMode::NearestAway
                && (aarch64_host || !strict_fp || signal_inexact);
            if use_native {
                let bad = if strict_fp
                    && (flavor == FpArchFlavor::X86 || (!aarch64_host && signal_inexact))
                {
                    let sa = vec_subnormal_mask(b, a_i, shape);
                    b.ins().bor(na, sa)
                } else {
                    na
                };
                bail_if_vec_any(b, bad, bail_blk);
                let fa = to_vec_f(b, a_san, shape);
                let rf = match mode {
                    FpRoundMode::NearestEven => b.ins().nearest(fa),
                    FpRoundMode::Floor => b.ins().floor(fa),
                    FpRoundMode::Ceil => b.ins().ceil(fa),
                    FpRoundMode::Trunc => b.ins().trunc(fa),
                    FpRoundMode::NearestAway => fa,
                };
                let out = from_vec_f(b, rf);
                if strict_fp && signal_inexact && aarch64_host {
                    let diff = b.ins().icmp(IntCC::NotEqual, out, a_san);
                    let changed = b.ins().vany_true(diff);
                    let zero_dep = emit_inexact_zero_dep(b, changed);
                    let zero_vec = b.ins().splat(types::I64X2, zero_dep);
                    b.ins().bor(out, zero_vec)
                } else {
                    out
                }
            } else {
                let bad = if strict_fp && flavor == FpArchFlavor::X86 {
                    let sa = vec_subnormal_mask(b, a_i, shape);
                    b.ins().bor(na, sa)
                } else {
                    na
                };
                bail_if_vec_any(b, bad, bail_blk);
                let out = emit_vec_pure_int_round(b, a_san, shape, mode);
                if strict_fp && signal_inexact {
                    let diff = b.ins().icmp(IntCC::NotEqual, out, a_san);
                    let changed = b.ins().vany_true(diff);
                    let zero_dep = emit_inexact_zero_dep(b, changed);
                    let zero_vec = b.ins().splat(types::I64X2, zero_dep);
                    b.ins().bor(out, zero_vec)
                } else {
                    out
                }
            }
        }
        VecFloatKind::MinMax { is_max, style } => {
            let b_s = b_san.unwrap_or(a_san);
            let b_i = to_vec_i(b, b_s, shape);
            match style {
                FpMinMaxStyle::X86 => {
                    if strict_fp {
                        let na = vec_nan_mask(b, a_i, shape);
                        let nb = vec_nan_mask(b, b_i, shape);
                        let sa = vec_subnormal_mask(b, a_i, shape);
                        let sb = vec_subnormal_mask(b, b_i, shape);
                        let m0 = b.ins().bor(na, nb);
                        let m1 = b.ins().bor(sa, sb);
                        let bad = b.ins().bor(m0, m1);
                        bail_if_vec_any(b, bad, bail_blk);
                    }
                    let fa = to_vec_f(b, a_san, shape);
                    let fb = to_vec_f(b, b_s, shape);
                    // Matches Cranelift's single-instruction `x64_minp{s,d}` / `x64_maxp{s,d}`
                    // ISLE rule AND has exact x86 `NaN`/`±0.0 -> rhs` semantics on every host!
                    let mask = if is_max {
                        b.ins().fcmp(FloatCC::LessThan, fb, fa)
                    } else {
                        b.ins().fcmp(FloatCC::LessThan, fa, fb)
                    };
                    let fty = match shape {
                        VecFpShape::F64x2 => types::F64X2,
                        VecFpShape::F32x4 | VecFpShape::F32x2ZeroHi => types::F32X4,
                    };
                    let mask_f = b.ins().bitcast(fty, bc_flags(), mask);
                    let rf = b.ins().bitselect(mask_f, fa, fb);
                    from_vec_f(b, rf)
                }
                FpMinMaxStyle::IeeeNum | FpMinMaxStyle::IeeeProp => {
                    let na = vec_nan_mask(b, a_i, shape);
                    let nb = vec_nan_mask(b, b_i, shape);
                    let mut bad = b.ins().bor(na, nb);
                    if strict_fp {
                        let sa = vec_subnormal_mask(b, a_i, shape);
                        let sb = vec_subnormal_mask(b, b_i, shape);
                        let s_any = b.ins().bor(sa, sb);
                        bad = b.ins().bor(bad, s_any);
                    }
                    bail_if_vec_any(b, bad, bail_blk);
                    let fa = to_vec_f(b, a_san, shape);
                    let fb = to_vec_f(b, b_s, shape);
                    let fty = match shape {
                        VecFpShape::F64x2 => types::F64X2,
                        VecFpShape::F32x4 | VecFpShape::F32x2ZeroHi => types::F32X4,
                    };
                    // Neither `a` nor `b` is NaN: `x86_min(a,b) | x86_min(b,a)` gives `-0.0` on
                    // `{+0.0, -0.0}`, and `x86_max(a,b) & x86_max(b,a)` gives `+0.0`!
                    if is_max {
                        let c1 = b.ins().fcmp(FloatCC::LessThan, fb, fa);
                        let c2 = b.ins().fcmp(FloatCC::LessThan, fa, fb);
                        let m1 = b.ins().bitcast(fty, bc_flags(), c1);
                        let m2 = b.ins().bitcast(fty, bc_flags(), c2);
                        let s1 = b.ins().bitselect(m1, fa, fb);
                        let s2 = b.ins().bitselect(m2, fb, fa);
                        let r1 = from_vec_f(b, s1);
                        let r2 = from_vec_f(b, s2);
                        b.ins().band(r1, r2)
                    } else {
                        let c1 = b.ins().fcmp(FloatCC::LessThan, fa, fb);
                        let c2 = b.ins().fcmp(FloatCC::LessThan, fb, fa);
                        let m1 = b.ins().bitcast(fty, bc_flags(), c1);
                        let m2 = b.ins().bitcast(fty, bc_flags(), c2);
                        let s1 = b.ins().bitselect(m1, fa, fb);
                        let s2 = b.ins().bitselect(m2, fb, fa);
                        let r1 = from_vec_f(b, s1);
                        let r2 = from_vec_f(b, s2);
                        b.ins().bor(r1, r2)
                    }
                }
            }
        }
        VecFloatKind::Cmp { predicate } => {
            let b_s = b_san.unwrap_or(a_san);
            let b_i = to_vec_i(b, b_s, shape);
            if strict_fp {
                let na = vec_nan_mask(b, a_i, shape);
                let nb = vec_nan_mask(b, b_i, shape);
                let sa = vec_subnormal_mask(b, a_i, shape);
                let sb = vec_subnormal_mask(b, b_i, shape);
                let m0 = b.ins().bor(na, nb);
                let m1 = b.ins().bor(sa, sb);
                let bad = b.ins().bor(m0, m1);
                bail_if_vec_any(b, bad, bail_blk);
            }
            let fa = to_vec_f(b, a_san, shape);
            let fb = to_vec_f(b, b_s, shape);
            let bits = X86_CMP_LUT[usize::from(predicate & 0x0f)];
            let m = match bits {
                0b0000 => splat_lane_const(b, shape, 0),
                0b1111 => splat_lane_const(b, shape, u64::MAX),
                0b0001 => b.ins().fcmp(FloatCC::LessThan, fa, fb),
                0b0010 => b.ins().fcmp(FloatCC::Equal, fa, fb),
                0b0011 => b.ins().fcmp(FloatCC::LessThanOrEqual, fa, fb),
                0b0100 => b.ins().fcmp(FloatCC::GreaterThan, fa, fb),
                0b0101 => {
                    let ord = b.ins().fcmp(FloatCC::Ordered, fa, fb);
                    let neq = b.ins().fcmp(FloatCC::NotEqual, fa, fb);
                    b.ins().band(ord, neq)
                }
                0b0110 => b.ins().fcmp(FloatCC::GreaterThanOrEqual, fa, fb),
                0b0111 => b.ins().fcmp(FloatCC::Ordered, fa, fb),
                0b1000 => b.ins().fcmp(FloatCC::Unordered, fa, fb),
                // Cranelift 0.138 AArch64 `vec_cmp` lacks ISLE rules for `UnorderedOr*`
                // vector `FloatCC` variants (`Cond.{Lt,Le,Hi,Pl}`); invert exact ordered
                // complements instead so both x86-64 and Apple Silicon / AArch64 lower cleanly.
                0b1001 => {
                    let ge = b.ins().fcmp(FloatCC::GreaterThanOrEqual, fa, fb);
                    b.ins().bnot(ge)
                }
                0b1010 => {
                    let un = b.ins().fcmp(FloatCC::Unordered, fa, fb);
                    let eq = b.ins().fcmp(FloatCC::Equal, fa, fb);
                    b.ins().bor(un, eq)
                }
                0b1011 => {
                    let gt = b.ins().fcmp(FloatCC::GreaterThan, fa, fb);
                    b.ins().bnot(gt)
                }
                0b1100 => {
                    let le = b.ins().fcmp(FloatCC::LessThanOrEqual, fa, fb);
                    b.ins().bnot(le)
                }
                0b1101 => b.ins().fcmp(FloatCC::NotEqual, fa, fb),
                _ => {
                    let lt = b.ins().fcmp(FloatCC::LessThan, fa, fb);
                    b.ins().bnot(lt)
                }
            };
            b.ins().bitcast(types::I64X2, bc_flags(), m)
        }
        VecFloatKind::Copy | VecFloatKind::Zero => a_san,
    };

    let final_v = sanitize_shape(b, res_i64x2, shape, 0);
    write_vec_i64x2(b, env, dst, final_v);
}

fn emit_vec_pure_int_round(
    b: &mut FunctionBuilder<'_>,
    a_i64x2: Value,
    shape: VecFpShape,
    mode: FpRoundMode,
) -> Value {
    match shape {
        VecFpShape::F64x2 => {
            let l0 = b.ins().extractlane(a_i64x2, 0);
            let l1 = b.ins().extractlane(a_i64x2, 1);
            let r0 = emit_pure_int_round(b, l0, FpPrecision::F64, mode);
            let r1 = emit_pure_int_round(b, l1, FpPrecision::F64, mode);
            let v0 = b.ins().splat(types::I64X2, r0);
            b.ins().insertlane(v0, r1, 1)
        }
        VecFpShape::F32x2ZeroHi => {
            let a32 = b.ins().bitcast(types::I32X4, bc_flags(), a_i64x2);
            let e0 = b.ins().extractlane(a32, 0);
            let e1 = b.ins().extractlane(a32, 1);
            let l0 = b.ins().uextend(types::I64, e0);
            let l1 = b.ins().uextend(types::I64, e1);
            let r0_64 = emit_pure_int_round(b, l0, FpPrecision::F32, mode);
            let r1_64 = emit_pure_int_round(b, l1, FpPrecision::F32, mode);
            let r0 = b.ins().ireduce(types::I32, r0_64);
            let r1 = b.ins().ireduce(types::I32, r1_64);
            let z = b.ins().iconst(types::I32, 0);
            let v = b.ins().splat(types::I32X4, z);
            let v = b.ins().insertlane(v, r0, 0);
            let v = b.ins().insertlane(v, r1, 1);
            b.ins().bitcast(types::I64X2, bc_flags(), v)
        }
        VecFpShape::F32x4 => {
            let a32 = b.ins().bitcast(types::I32X4, bc_flags(), a_i64x2);
            let mut v = a32;
            for lane in 0u8..4 {
                let elem = b.ins().extractlane(a32, lane);
                let raw = b.ins().uextend(types::I64, elem);
                let r64 = emit_pure_int_round(b, raw, FpPrecision::F32, mode);
                let r = b.ins().ireduce(types::I32, r64);
                v = b.ins().insertlane(v, r, lane);
            }
            b.ins().bitcast(types::I64X2, bc_flags(), v)
        }
    }
}
