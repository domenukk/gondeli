// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room JIT P-Code lowering helpers for high-frequency SIMD `CALLOTHER`s, `x86_64`
//! `BSR`/`TZCNT` bit-scan loops, dynamic `SHR`/`SHRD` `OF` fixups, `x86_64` 128/64 unsigned
//! `DIV`, `ARM`/`Thumb` `setISAMode` tracking, and contiguous multi-store span coalescing.
//!
//! Purely operates on [`PcodeInst`] and [`OptOp`] with zero `unsafe` code; compiles identically
//! on native and `wasm32`.

use gndli_core::{ArchId, Endianness, Varnode};
use gndli_sleigh::{IsaInfo, PcodeInst, PcodeOp};

pub(crate) use super::span_coalesce::{
    append_x86_div_ovf_guard, apply_x86_shift_of_fixup, arm_tmode_bit,
    coalesce_contiguous_store_spans, match_x86_div128,
};
use crate::pcode_opt::{
    OptDest, OptOp, OptOperand, UniqueComponent, is_scalar_size, map_dest, map_operand,
};

use super::{alloc_temp, is_const_space, resolve_rel_target, varnodes_overlap};

/// Maximum contiguous byte span lowered into a single [`OptOp::StoreRamSpan`].
pub(crate) const MAX_STORE_SPAN_BYTES: usize = 64;

fn const_vn(isa: &IsaInfo, value: u64, size: u32) -> Varnode {
    Varnode {
        space: isa.const_space,
        offset: value,
        size,
    }
}

fn mk_op(op: PcodeOp, output: Option<Varnode>, inputs: Vec<Varnode>) -> PcodeInst {
    PcodeInst {
        op,
        output,
        inputs,
        target_space: None,
        user_op: None,
    }
}

fn signed_delta(target_vn: Varnode) -> i64 {
    let bits = target_vn.size.clamp(1, 8) * 8;
    if bits == 64 {
        target_vn.offset as i64
    } else {
        let shift = 64 - bits;
        ((target_vn.offset << shift) as i64) >> shift
    }
}

fn vn_used_outside(ops: &[PcodeInst], start: usize, end: usize, vn: Varnode) -> bool {
    for (idx, inst) in ops.iter().enumerate() {
        if idx >= start && idx < end {
            continue;
        }
        if inst.output.is_some_and(|o| varnodes_overlap(o, vn)) {
            return true;
        }
        if inst.inputs.iter().any(|&i| varnodes_overlap(i, vn)) {
            return true;
        }
    }
    false
}

fn max_unique_end(ops: &[PcodeInst], isa: &IsaInfo) -> u64 {
    let mut end = 0u64;
    for inst in ops {
        for vn in inst.output.into_iter().chain(inst.inputs.iter().copied()) {
            if vn.space == isa.unique_space {
                end = end.max(vn.offset.saturating_add(u64::from(vn.size)));
            }
        }
    }
    end
}

fn alloc_opt(isa: &IsaInfo, nu: &mut u64, size: u32) -> Option<Varnode> {
    match alloc_temp(isa, nu, size) {
        Ok(v) => Some(v),
        Err(msg) => {
            debug_assert!(!msg.is_empty());
            None
        }
    }
}

pub(super) fn alloc_packed(uniq_end: &mut usize, bytes: usize) -> Result<u32, &'static str> {
    let aligned = uniq_end
        .checked_add(7)
        .map(|v| v & !7)
        .ok_or("unique scratch overflow")?;
    let stride = bytes
        .checked_add(7)
        .map(|v| v & !7)
        .ok_or("unique scratch overflow")?;
    let off = u32::try_from(aligned).map_err(|_err| "unique scratch overflow")?;
    let stride_u32 = u32::try_from(stride).map_err(|_err| "unique scratch overflow")?;
    if off > (i32::MAX as u32).saturating_sub(stride_u32) {
        return Err("unique scratch overflow");
    }
    *uniq_end = aligned
        .checked_add(stride)
        .ok_or("unique scratch overflow")?;
    Ok(off)
}

pub(super) fn alloc_u64(uniq_end: &mut usize) -> Result<OptDest, &'static str> {
    Ok(OptDest::Unique {
        offset: alloc_packed(uniq_end, 8)?,
        size: 8,
    })
}

pub(super) fn alloc_u(uniq_end: &mut usize, size: u8) -> Result<OptDest, &'static str> {
    Ok(OptDest::Unique {
        offset: alloc_packed(uniq_end, usize::from(size))?,
        size,
    })
}

pub(super) fn is_const_eq(isa: &IsaInfo, vn: Varnode, expected: u64) -> bool {
    is_const_space(isa, vn) && vn.offset == expected
}

/// Allocates a single 8-byte-aligned packed `Unique` slot of width `size` bytes.
pub(crate) fn alloc_unique_slot(uniq_end: &mut usize, size: u8) -> Result<OptDest, &'static str> {
    alloc_u(uniq_end, size)
}

/// Returns `true` if `ops` reads the architectural PC register before a straight-line write.
pub(crate) fn reads_undef_pc(ops: &[PcodeInst], pc_vn: Option<Varnode>) -> bool {
    let Some(pvn) = pc_vn else {
        return false;
    };
    let pc_end = pvn.offset.saturating_add(u64::from(pvn.size));
    let has_dec_branch = ops
        .iter()
        .any(|o| matches!(o.op, PcodeOp::Branch | PcodeOp::CBranch));
    let mut pc_defined = false;
    for pinst in ops {
        let skip = usize::from(matches!(
            pinst.op,
            PcodeOp::Load
                | PcodeOp::Store
                | PcodeOp::Branch
                | PcodeOp::CBranch
                | PcodeOp::Call
                | PcodeOp::CallOther
        ));
        for &inp in pinst.inputs.iter().skip(skip) {
            if inp.space == pvn.space
                && inp.offset < pc_end
                && inp.offset.saturating_add(u64::from(inp.size)) > pvn.offset
                && !pc_defined
            {
                return true;
            }
        }
        if !has_dec_branch && let Some(out) = pinst.output {
            if out == pvn {
                pc_defined = true;
            } else if out.space == pvn.space
                && out.offset < pc_end
                && out.offset.saturating_add(u64::from(out.size)) > pvn.offset
            {
                pc_defined = false;
            }
        }
    }
    false
}

/// Rewrites `x86`/`x86_64` 5-op `BSR` (delta `-4`) and 7-op `TZCNT` (delta `-6`) SLEIGH bit-scan
/// loops into branchless `LzCount` P-Code ops while preserving surrounding flag/zero guards.
pub(crate) fn try_rewrite_extra_bitscan(
    ops: &[PcodeInst],
    isa: &IsaInfo,
) -> Option<Vec<PcodeInst>> {
    if !matches!(isa.arch, ArchId::X86 | ArchId::X86_64) {
        return None;
    }
    if let Some(rewritten) = try_rewrite_bsr5(ops, isa) {
        return Some(rewritten);
    }
    try_rewrite_tzcnt7(ops, isa)
}

fn has_other_rel_branch(ops: &[PcodeInst], isa: &IsaInfo, skip: &[usize]) -> bool {
    ops.iter().enumerate().any(|(idx, inst)| {
        !skip.contains(&idx)
            && matches!(inst.op, PcodeOp::Branch | PcodeOp::CBranch)
            && inst.inputs.first().is_some_and(|&t| is_const_space(isa, t))
    })
}

fn try_rewrite_bsr5(ops: &[PcodeInst], isa: &IsaInfo) -> Option<Vec<PcodeInst>> {
    let back_idx = ops.iter().enumerate().position(|(i, inst)| {
        inst.op == PcodeOp::Branch
            && i >= 8
            && inst
                .inputs
                .first()
                .is_some_and(|&t| is_const_space(isa, t) && signed_delta(t) == -4)
    })?;
    let h = back_idx - 4;
    let init = &ops[h - 4];
    let zf_cmp = &ops[h - 3];
    let zf_eq = &ops[h - 2];
    let zf_br = &ops[h - 1];
    let shr = &ops[h];
    let ne0 = &ops[h + 1];
    let exit_br = &ops[h + 2];
    let step = &ops[h + 3];
    if init.op != PcodeOp::Copy
        || zf_cmp.op != PcodeOp::IntEqual
        || zf_eq.op != PcodeOp::IntEqual
        || zf_br.op != PcodeOp::CBranch
        || shr.op != PcodeOp::IntRight
        || ne0.op != PcodeOp::IntNotEqual
        || exit_br.op != PcodeOp::CBranch
        || step.op != PcodeOp::IntSub
    {
        return None;
    }
    let cnt = init.output?;
    if cnt.space != isa.unique_space || !matches!(cnt.size, 2 | 4 | 8) {
        return None;
    }
    let bits = u64::from(cnt.size) * 8;
    if !is_const_eq(isa, *init.inputs.first()?, bits - 1) {
        return None;
    }
    let zf_vn = zf_cmp.output?;
    let src = *zf_cmp.inputs.first()?;
    if src.size != cnt.size
        || !is_const_eq(isa, *zf_cmp.inputs.get(1)?, 0)
        || varnodes_overlap(src, cnt)
        || varnodes_overlap(src, zf_vn)
        || zf_eq.inputs.len() != 2
        || zf_eq.inputs[0] != zf_vn
        || !is_const_eq(isa, zf_eq.inputs[1], 1)
    {
        return None;
    }
    let Ok(zf_tgt) = resolve_rel_target(h - 1, ops.len(), *zf_br.inputs.first()?) else {
        return None;
    };
    if zf_br.inputs.get(1).copied() != zf_eq.output || zf_tgt != ops.len() {
        return None;
    }
    let t1 = shr.output?;
    let t2 = ne0.output?;
    if shr.inputs != [src, cnt]
        || ne0.inputs.len() != 2
        || ne0.inputs[0] != t1
        || !is_const_eq(isa, ne0.inputs[1], 0)
        || exit_br.inputs.len() < 2
        || !is_const_space(isa, exit_br.inputs[0])
        || signed_delta(exit_br.inputs[0]) != 3
        || exit_br.inputs[1] != t2
        || step.output != Some(cnt)
        || step.inputs.len() != 2
        || step.inputs[0] != cnt
        || !is_const_eq(isa, step.inputs[1], 1)
        || t1.space != isa.unique_space
        || t2.space != isa.unique_space
        || vn_used_outside(ops, h, h + 5, t1)
        || vn_used_outside(ops, h, h + 5, t2)
        || has_other_rel_branch(ops, isa, &[h - 1, h + 2, h + 4])
    {
        return None;
    }
    let mut next_u = max_unique_end(ops, isa);
    let lz = alloc_opt(isa, &mut next_u, cnt.size)?;
    let mut out = Vec::with_capacity(ops.len());
    out.extend_from_slice(&ops[..h]);
    out.push(mk_op(PcodeOp::LzCount, Some(lz), vec![src]));
    out.push(mk_op(
        PcodeOp::IntSub,
        Some(cnt),
        vec![const_vn(isa, bits - 1, cnt.size), lz],
    ));
    out.extend_from_slice(&ops[h + 5..]);
    out[h - 1].inputs[0].offset = (out.len() - (h - 1)) as u64;
    Some(out)
}

fn try_rewrite_tzcnt7(ops: &[PcodeInst], isa: &IsaInfo) -> Option<Vec<PcodeInst>> {
    let back_idx = ops.iter().enumerate().position(|(i, inst)| {
        inst.op == PcodeOp::Branch
            && i >= 8
            && inst
                .inputs
                .first()
                .is_some_and(|&t| is_const_space(isa, t) && signed_delta(t) == -6)
    })?;
    let h = back_idx - 6;
    let init_cnt = &ops[h - 2];
    let init_tmp = &ops[h - 1];
    let and1 = &ops[h];
    let ne0 = &ops[h + 1];
    let exit_br = &ops[h + 2];
    let inc = &ops[h + 3];
    let shr1 = &ops[h + 4];
    let or_msb = &ops[h + 5];
    if init_cnt.op != PcodeOp::Copy
        || init_tmp.op != PcodeOp::Copy
        || and1.op != PcodeOp::IntAnd
        || ne0.op != PcodeOp::IntNotEqual
        || exit_br.op != PcodeOp::CBranch
        || inc.op != PcodeOp::IntAdd
        || shr1.op != PcodeOp::IntRight
        || or_msb.op != PcodeOp::IntOr
    {
        return None;
    }
    let cnt = init_cnt.output?;
    let tmp = init_tmp.output?;
    let src = *init_tmp.inputs.first()?;
    if cnt.space != isa.unique_space
        || tmp.space != isa.unique_space
        || !matches!(cnt.size, 2 | 4 | 8)
        || tmp.size != cnt.size
        || src.size != cnt.size
        || !is_const_eq(isa, *init_cnt.inputs.first()?, 0)
        || varnodes_overlap(cnt, tmp)
        || varnodes_overlap(src, cnt)
        || varnodes_overlap(src, tmp)
    {
        return None;
    }
    let bits = u64::from(cnt.size) * 8;
    let msb = 1u64 << (bits - 1);
    let t1 = and1.output?;
    let t2 = ne0.output?;
    let t3 = shr1.output?;
    if and1.inputs.len() != 2
        || and1.inputs[0] != tmp
        || !is_const_eq(isa, and1.inputs[1], 1)
        || ne0.inputs.len() != 2
        || ne0.inputs[0] != t1
        || !is_const_eq(isa, ne0.inputs[1], 0)
        || exit_br.inputs.len() < 2
        || !is_const_space(isa, exit_br.inputs[0])
        || signed_delta(exit_br.inputs[0]) != 5
        || exit_br.inputs[1] != t2
        || inc.output != Some(cnt)
        || inc.inputs.len() != 2
        || inc.inputs[0] != cnt
        || !is_const_eq(isa, inc.inputs[1], 1)
        || shr1.inputs.len() != 2
        || shr1.inputs[0] != tmp
        || !is_const_eq(isa, shr1.inputs[1], 1)
        || or_msb.output != Some(tmp)
        || or_msb.inputs.len() != 2
        || or_msb.inputs[0] != t3
        || !is_const_eq(isa, or_msb.inputs[1], msb)
        || has_other_rel_branch(ops, isa, &[h + 2, h + 6])
    {
        return None;
    }
    for u in [tmp, t1, t2, t3] {
        if u.space != isa.unique_space || vn_used_outside(ops, h - 2, h + 7, u) {
            return None;
        }
    }
    let mut next_u = max_unique_end(ops, isa);
    let sz = cnt.size;
    let neg = alloc_opt(isa, &mut next_u, sz)?;
    let lsb = alloc_opt(isa, &mut next_u, sz)?;
    let lz = alloc_opt(isa, &mut next_u, sz)?;
    let nz_cnt = alloc_opt(isa, &mut next_u, sz)?;
    let is0 = alloc_opt(isa, &mut next_u, 1)?;
    let is0_w = alloc_opt(isa, &mut next_u, sz)?;
    let mask0 = alloc_opt(isa, &mut next_u, sz)?;
    let mask_nz = alloc_opt(isa, &mut next_u, sz)?;
    let p0 = alloc_opt(isa, &mut next_u, sz)?;
    let p1 = alloc_opt(isa, &mut next_u, sz)?;
    let mut out = Vec::with_capacity(ops.len() + 4);
    out.extend_from_slice(&ops[..h - 2]);
    out.push(mk_op(PcodeOp::Int2Comp, Some(neg), vec![src]));
    out.push(mk_op(PcodeOp::IntAnd, Some(lsb), vec![src, neg]));
    out.push(mk_op(PcodeOp::LzCount, Some(lz), vec![lsb]));
    out.push(mk_op(
        PcodeOp::IntSub,
        Some(nz_cnt),
        vec![const_vn(isa, bits - 1, sz), lz],
    ));
    out.push(mk_op(
        PcodeOp::IntEqual,
        Some(is0),
        vec![src, const_vn(isa, 0, sz)],
    ));
    out.push(mk_op(PcodeOp::IntZExt, Some(is0_w), vec![is0]));
    out.push(mk_op(PcodeOp::Int2Comp, Some(mask0), vec![is0_w]));
    out.push(mk_op(PcodeOp::IntNegate, Some(mask_nz), vec![mask0]));
    out.push(mk_op(
        PcodeOp::IntAnd,
        Some(p0),
        vec![const_vn(isa, bits, sz), mask0],
    ));
    out.push(mk_op(PcodeOp::IntAnd, Some(p1), vec![nz_cnt, mask_nz]));
    out.push(mk_op(PcodeOp::IntOr, Some(cnt), vec![p0, p1]));
    out.extend_from_slice(&ops[h + 7..]);
    Some(out)
}

pub(super) fn alu2(op: PcodeOp, dst: OptDest, lhs: OptOperand, rhs: OptOperand) -> OptOp {
    OptOp::Alu {
        op,
        dst,
        lhs,
        rhs: Some(rhs),
    }
}

pub(super) fn alu1(op: PcodeOp, dst: OptDest, lhs: OptOperand) -> OptOp {
    OptOp::Alu {
        op,
        dst,
        lhs,
        rhs: None,
    }
}

pub(super) fn slice_vn(vn: Varnode, isa: &IsaInfo, byte_off: u32, size: u32) -> Option<Varnode> {
    if vn.space != isa.register_space && vn.space != isa.unique_space {
        return None;
    }
    if byte_off.checked_add(size)? > vn.size {
        return None;
    }
    Some(Varnode {
        space: vn.space,
        offset: vn.offset.checked_add(u64::from(byte_off))?,
        size,
    })
}

pub(super) fn repeat_lane_mask(elem_bytes: usize, lane_mask: u64) -> u64 {
    let mut acc = 0u64;
    let mut shift = 0usize;
    while shift < 64 {
        acc |= lane_mask << shift;
        shift += elem_bytes * 8;
    }
    acc
}

/// Lowers pure SIMD `CALLOTHER` userops (`psll{w,d,q}`, `psrl{w,d,q}`, `NEON_ushl`, `NEON_sshl`,
/// `NEON_umaxp`, `NEON_uminp`) into scalar [`OptOp`] sequences matching `gndli-emu`'s
/// `overlay_simd.rs` bit-for-bit.
/// Lower hot ARM/VFP scalar float `CALLOTHER`s (`VectorSignedToFloat`, `VectorUnsignedToFloat`,
/// `FPMaxNum`, `FPMinNum`) into native Tier-2 [`OptOp`] sequences (NaN inputs on `FPMaxNum`/
/// `FPMinNum` bail cleanly to Tier-0 for exact IEEE-754 propagation).
pub(crate) fn try_lower_arm_fp_callother(
    name: &str,
    pinst: &PcodeInst,
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    if isa.endian != Endianness::Little {
        return None;
    }
    let dst_vn = pinst.output?;
    let dst_sz = dst_vn.size;
    if !matches!(dst_sz, 4 | 8) {
        return None;
    }
    match name {
        "VectorSignedToFloat" | "VectorUnsignedToFloat" => {
            if pinst.inputs.len() < 2 {
                return None;
            }
            let src_vn = pinst.inputs[1];
            if !matches!(src_vn.size, 1 | 2 | 4) {
                return None;
            }
            let is_signed = name == "VectorSignedToFloat";
            Some((|| {
                let dst = map_dest(dst_vn, isa, comps, min_regs)?;
                let src = map_operand(src_vn, isa, comps, min_regs)?;
                if is_signed {
                    Ok(vec![OptOp::Float {
                        op: PcodeOp::FloatInt2Float,
                        dst,
                        lhs: src,
                        rhs: None,
                    }])
                } else {
                    let wide = alloc_u64(uniq_end)?;
                    Ok(vec![
                        alu1(PcodeOp::IntZExt, wide, src),
                        OptOp::Float {
                            op: PcodeOp::FloatInt2Float,
                            dst,
                            lhs: wide.as_operand(),
                            rhs: None,
                        },
                    ])
                }
            })())
        }
        "VectorFloatToSigned" | "VectorFloatToUnsigned" => {
            if dst_sz != 4 || pinst.inputs.len() < 3 {
                return None;
            }
            let src_vn = pinst.inputs[1];
            let rmode_vn = pinst.inputs[2];
            if src_vn.size != 4 || !is_const_space(isa, rmode_vn) || rmode_vn.offset != 3 {
                return None;
            }
            let is_signed = name == "VectorFloatToSigned";
            Some((|| {
                let dst = map_dest(dst_vn, isa, comps, min_regs)?;
                let src = map_operand(src_vn, isa, comps, min_regs)?;
                if is_signed {
                    Ok(vec![OptOp::Float {
                        op: PcodeOp::FloatTrunc,
                        dst,
                        lhs: src,
                        rhs: None,
                    }])
                } else {
                    let is_nan = alloc_u(uniq_end, 1)?;
                    let neg = alloc_u(uniq_end, 1)?;
                    let lt_hi = alloc_u(uniq_end, 1)?;
                    let hi_bad = alloc_u(uniq_end, 1)?;
                    let bad0 = alloc_u(uniq_end, 1)?;
                    let bad = alloc_u(uniq_end, 1)?;
                    let wide = alloc_u64(uniq_end)?;
                    let zero_f = OptOperand::Const { value: 0, size: 4 };
                    let hi_f = OptOperand::Const {
                        value: u64::from(4_294_967_296.0f32.to_bits()),
                        size: 4,
                    };
                    Ok(vec![
                        OptOp::Float {
                            op: PcodeOp::FloatNaN,
                            dst: is_nan,
                            lhs: src,
                            rhs: None,
                        },
                        OptOp::Float {
                            op: PcodeOp::FloatLess,
                            dst: neg,
                            lhs: src,
                            rhs: Some(zero_f),
                        },
                        OptOp::Float {
                            op: PcodeOp::FloatLess,
                            dst: lt_hi,
                            lhs: src,
                            rhs: Some(hi_f),
                        },
                        alu1(PcodeOp::BoolNegate, hi_bad, lt_hi.as_operand()),
                        alu2(PcodeOp::IntOr, bad0, is_nan.as_operand(), neg.as_operand()),
                        alu2(PcodeOp::IntOr, bad, bad0.as_operand(), hi_bad.as_operand()),
                        OptOp::BailIfNonZero {
                            cond: bad.as_operand(),
                        },
                        OptOp::Float {
                            op: PcodeOp::FloatTrunc,
                            dst: wide,
                            lhs: src,
                            rhs: None,
                        },
                        OptOp::SubPiece {
                            dst,
                            src: wide.as_operand(),
                            byte_offset: 0,
                        },
                    ])
                }
            })())
        }
        "FPMaxNum" | "FPMinNum" => {
            if pinst.inputs.len() < 3 {
                return None;
            }
            let a_vn = pinst.inputs[1];
            let b_vn = pinst.inputs[2];
            if a_vn.size != dst_sz || b_vn.size != dst_sz {
                return None;
            }
            let is_max = name == "FPMaxNum";
            let sz = dst_sz as u8;
            Some((|| {
                let dst = map_dest(dst_vn, isa, comps, min_regs)?;
                let a = map_operand(a_vn, isa, comps, min_regs)?;
                let b = map_operand(b_vn, isa, comps, min_regs)?;
                let nan_a = alloc_u(uniq_end, 1)?;
                let nan_b = alloc_u(uniq_end, 1)?;
                let any_nan = alloc_u(uniq_end, 1)?;
                let pick_a = alloc_u(uniq_end, 1)?;
                let eq = alloc_u(uniq_end, 1)?;
                let pick_ext = alloc_u(uniq_end, sz)?;
                let eq_ext = alloc_u(uniq_end, sz)?;
                let mask_a = alloc_u(uniq_end, sz)?;
                let not_mask_a = alloc_u(uniq_end, sz)?;
                let mask_eq = alloc_u(uniq_end, sz)?;
                let not_mask_eq = alloc_u(uniq_end, sz)?;
                let a_part = alloc_u(uniq_end, sz)?;
                let b_part = alloc_u(uniq_end, sz)?;
                let sel_ab = alloc_u(uniq_end, sz)?;
                let tie = alloc_u(uniq_end, sz)?;
                let tie_part = alloc_u(uniq_end, sz)?;
                let rest_part = alloc_u(uniq_end, sz)?;
                let (cmp_lhs, cmp_rhs, tie_op) = if is_max {
                    (b, a, PcodeOp::IntAnd)
                } else {
                    (a, b, PcodeOp::IntOr)
                };
                Ok(vec![
                    OptOp::Float {
                        op: PcodeOp::FloatNaN,
                        dst: nan_a,
                        lhs: a,
                        rhs: None,
                    },
                    OptOp::Float {
                        op: PcodeOp::FloatNaN,
                        dst: nan_b,
                        lhs: b,
                        rhs: None,
                    },
                    alu2(
                        PcodeOp::IntOr,
                        any_nan,
                        nan_a.as_operand(),
                        nan_b.as_operand(),
                    ),
                    OptOp::BailIfNonZero {
                        cond: any_nan.as_operand(),
                    },
                    OptOp::Float {
                        op: PcodeOp::FloatLess,
                        dst: pick_a,
                        lhs: cmp_lhs,
                        rhs: Some(cmp_rhs),
                    },
                    OptOp::Float {
                        op: PcodeOp::FloatEqual,
                        dst: eq,
                        lhs: a,
                        rhs: Some(b),
                    },
                    alu1(PcodeOp::IntZExt, pick_ext, pick_a.as_operand()),
                    alu1(PcodeOp::Int2Comp, mask_a, pick_ext.as_operand()),
                    alu1(PcodeOp::IntNegate, not_mask_a, mask_a.as_operand()),
                    alu2(PcodeOp::IntAnd, a_part, a, mask_a.as_operand()),
                    alu2(PcodeOp::IntAnd, b_part, b, not_mask_a.as_operand()),
                    alu2(
                        PcodeOp::IntOr,
                        sel_ab,
                        a_part.as_operand(),
                        b_part.as_operand(),
                    ),
                    alu2(tie_op, tie, a, b),
                    alu1(PcodeOp::IntZExt, eq_ext, eq.as_operand()),
                    alu1(PcodeOp::Int2Comp, mask_eq, eq_ext.as_operand()),
                    alu1(PcodeOp::IntNegate, not_mask_eq, mask_eq.as_operand()),
                    alu2(
                        PcodeOp::IntAnd,
                        tie_part,
                        tie.as_operand(),
                        mask_eq.as_operand(),
                    ),
                    alu2(
                        PcodeOp::IntAnd,
                        rest_part,
                        sel_ab.as_operand(),
                        not_mask_eq.as_operand(),
                    ),
                    alu2(
                        PcodeOp::IntOr,
                        dst,
                        tie_part.as_operand(),
                        rest_part.as_operand(),
                    ),
                ])
            })())
        }
        _ => None,
    }
}

pub(crate) fn try_lower_simd_callother(
    name: &str,
    pinst: &PcodeInst,
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    if isa.endian != Endianness::Little {
        return None;
    }
    let dst = pinst.output?;
    match name {
        "psllw" | "psrlw" | "pslld" | "psrld" | "psllq" | "psrlq" => {
            if !matches!(dst.size, 8 | 16) || pinst.inputs.len() != 3 {
                return None;
            }
            let src = pinst.inputs[1];
            let cnt = pinst.inputs[2];
            if src.size != dst.size || !is_const_space(isa, cnt) || !is_scalar_size(cnt.size) {
                return None;
            }
            let elem: usize = match name.as_bytes()[4] {
                b'w' => 2,
                b'd' => 4,
                _ => 8,
            };
            let is_left = name.as_bytes()[2] == b'l';
            let k = cnt.offset & ((1u128 << (cnt.size * 8)) - 1) as u64;
            Some(lower_pshift_const(
                dst, src, elem, is_left, k, isa, comps, min_regs, uniq_end,
            ))
        }
        "NEON_ushl" | "NEON_sshl" => {
            if !matches!(dst.size, 8 | 16) || !(3..=4).contains(&pinst.inputs.len()) {
                return None;
            }
            let rn = pinst.inputs[1];
            let rm = pinst.inputs[2];
            if rn.size != dst.size || rm.size != dst.size {
                return None;
            }
            let elem = if let Some(&ev) = pinst.inputs.get(3) {
                if !is_const_space(isa, ev) || !matches!(ev.offset, 1 | 2 | 4 | 8) {
                    return None;
                }
                ev.offset as usize
            } else {
                dst.size as usize
            };
            if elem > dst.size as usize || !(dst.size as usize).is_multiple_of(elem) {
                return None;
            }
            Some(lower_neon_vshl(
                dst,
                rn,
                rm,
                elem,
                name == "NEON_sshl",
                isa,
                comps,
                min_regs,
                uniq_end,
            ))
        }
        "NEON_umaxp" | "NEON_uminp" => {
            if dst.size != 16 || pinst.inputs.len() != 4 {
                return None;
            }
            let rn = pinst.inputs[1];
            let rm = pinst.inputs[2];
            let ev = pinst.inputs[3];
            if rn.size != 16 || rm.size != 16 || !is_const_eq(isa, ev, 1) {
                return None;
            }
            Some(lower_neon_umaxminp_b(
                dst,
                rn,
                rm,
                name == "NEON_umaxp",
                isa,
                comps,
                min_regs,
                uniq_end,
            ))
        }
        _ => {
            let mut sctx = super::simd_callother_ext::SimdCtx {
                isa,
                comps,
                min_regs,
                uniq_end,
            };
            super::simd_callother_ext::try_lower_simd_callother_ext(name, dst, pinst, &mut sctx)
        }
    }
}

// HYGIENE: internal lowering helper carries borrowed ISA/scratch context without boxing
#[expect(clippy::too_many_arguments)]
fn lower_pshift_const(
    dst: Varnode,
    src: Varnode,
    elem: usize,
    is_left: bool,
    k: u64,
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Result<Vec<OptOp>, &'static str> {
    let qwords = (dst.size / 8) as usize;
    let elem_bits = (elem * 8) as u64;
    let elem_mask = if elem_bits == 64 {
        u64::MAX
    } else {
        (1u64 << elem_bits) - 1
    };
    let mut ops = Vec::with_capacity(qwords * 4);
    let mut temps = Vec::with_capacity(qwords);
    let mut dsts = Vec::with_capacity(qwords);
    for qi in 0..qwords {
        let off = (qi * 8) as u32;
        let s_vn = slice_vn(src, isa, off, 8).ok_or("pshift unsupported src space")?;
        let d_vn = slice_vn(dst, isa, off, 8).ok_or("pshift unsupported dst space")?;
        let s_op = map_operand(s_vn, isa, comps, min_regs)?;
        let d_op = map_dest(d_vn, isa, comps, min_regs)?;
        let t = alloc_u64(uniq_end)?;
        if k == 0 {
            ops.push(alu1(PcodeOp::Copy, t, s_op));
        } else if k >= elem_bits {
            ops.push(alu1(
                PcodeOp::Copy,
                t,
                OptOperand::Const { value: 0, size: 8 },
            ));
        } else {
            let sh_t = alloc_u64(uniq_end)?;
            let sh_op = if is_left {
                PcodeOp::IntLeft
            } else {
                PcodeOp::IntRight
            };
            ops.push(alu2(
                sh_op,
                sh_t,
                s_op,
                OptOperand::Const { value: k, size: 4 },
            ));
            let lane_m = if is_left {
                (elem_mask << k) & elem_mask
            } else {
                elem_mask >> k
            };
            let full_m = repeat_lane_mask(elem, lane_m);
            if full_m == u64::MAX {
                ops.push(alu1(PcodeOp::Copy, t, sh_t.as_operand()));
            } else {
                ops.push(alu2(
                    PcodeOp::IntAnd,
                    t,
                    sh_t.as_operand(),
                    OptOperand::Const {
                        value: full_m,
                        size: 8,
                    },
                ));
            }
        }
        temps.push(t);
        dsts.push(d_op);
    }
    for (d_op, t) in dsts.into_iter().zip(temps) {
        ops.push(alu1(PcodeOp::Copy, d_op, t.as_operand()));
    }
    Ok(ops)
}

// HYGIENE: internal lowering helper carries borrowed ISA/scratch context without boxing
#[expect(clippy::too_many_arguments)]
fn lower_neon_vshl(
    dst: Varnode,
    rn: Varnode,
    rm: Varnode,
    elem: usize,
    signed: bool,
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Result<Vec<OptOp>, &'static str> {
    let lanes = (dst.size as usize) / elem;
    let elem_u8 = elem as u8;
    let elem_u32 = elem as u32;
    let mut ops = Vec::with_capacity(lanes * 12);
    let mut lane_res = Vec::with_capacity(lanes);
    for i in 0..lanes {
        let off = (i * elem) as u32;
        let v_vn = slice_vn(rn, isa, off, elem_u32).ok_or("NEON_vshl unsupported rn")?;
        let s_vn = slice_vn(rm, isa, off, 1).ok_or("NEON_vshl unsupported rm")?;
        let v = map_operand(v_vn, isa, comps, min_regs)?;
        let sb = map_operand(s_vn, isa, comps, min_regs)?;
        let s = alloc_u(uniq_end, elem_u8)?;
        if elem_u8 == 1 {
            ops.push(alu1(PcodeOp::Copy, s, sb));
        } else {
            ops.push(alu1(PcodeOp::IntSExt, s, sb));
        }
        let neg_s = alloc_u(uniq_end, elem_u8)?;
        ops.push(alu1(PcodeOp::Int2Comp, neg_s, s.as_operand()));
        let shl = alloc_u(uniq_end, elem_u8)?;
        ops.push(alu2(PcodeOp::IntLeft, shl, v, s.as_operand()));
        let res = alloc_u(uniq_end, elem_u8)?;
        if !signed {
            let shr = alloc_u(uniq_end, elem_u8)?;
            ops.push(alu2(PcodeOp::IntRight, shr, v, neg_s.as_operand()));
            ops.push(alu2(
                PcodeOp::IntOr,
                res,
                shl.as_operand(),
                shr.as_operand(),
            ));
        } else {
            let asr = alloc_u(uniq_end, elem_u8)?;
            ops.push(alu2(PcodeOp::IntSRight, asr, v, neg_s.as_operand()));
            let is_neg = alloc_u(uniq_end, 1)?;
            ops.push(alu2(
                PcodeOp::IntSLess,
                is_neg,
                sb,
                OptOperand::Const { value: 0, size: 1 },
            ));
            let is_neg_w = alloc_u(uniq_end, elem_u8)?;
            if elem_u8 == 1 {
                ops.push(alu1(PcodeOp::Copy, is_neg_w, is_neg.as_operand()));
            } else {
                ops.push(alu1(PcodeOp::IntZExt, is_neg_w, is_neg.as_operand()));
            }
            let mask_r = alloc_u(uniq_end, elem_u8)?;
            let mask_l = alloc_u(uniq_end, elem_u8)?;
            let pr = alloc_u(uniq_end, elem_u8)?;
            let pl = alloc_u(uniq_end, elem_u8)?;
            ops.push(alu1(PcodeOp::Int2Comp, mask_r, is_neg_w.as_operand()));
            ops.push(alu1(PcodeOp::IntNegate, mask_l, mask_r.as_operand()));
            ops.push(alu2(
                PcodeOp::IntAnd,
                pr,
                asr.as_operand(),
                mask_r.as_operand(),
            ));
            ops.push(alu2(
                PcodeOp::IntAnd,
                pl,
                shl.as_operand(),
                mask_l.as_operand(),
            ));
            ops.push(alu2(PcodeOp::IntOr, res, pl.as_operand(), pr.as_operand()));
        }
        lane_res.push(res.as_operand());
    }
    let qwords = (dst.size / 8) as usize;
    let lanes_per_q = 8 / elem;
    let mut dst_qwords = Vec::with_capacity(qwords);
    for qi in 0..qwords {
        let d_vn = slice_vn(dst, isa, (qi * 8) as u32, 8).ok_or("NEON_vshl unsupported dst")?;
        dst_qwords.push(map_dest(d_vn, isa, comps, min_regs)?);
    }
    for (qi, d_op) in dst_qwords.into_iter().enumerate() {
        let base = qi * lanes_per_q;
        if lanes_per_q == 1 {
            ops.push(alu1(PcodeOp::Copy, d_op, lane_res[base]));
        } else {
            let mut acc = lane_res[base];
            for li in 1..lanes_per_q {
                let next_sz = ((li + 1) * elem) as u8;
                if next_sz.is_power_of_two() && li == 1 {
                    let joined = if li + 1 == lanes_per_q {
                        alloc_u64(uniq_end)?
                    } else {
                        alloc_u(uniq_end, next_sz)?
                    };
                    ops.push(alu2(PcodeOp::Piece, joined, lane_res[base + li], acc));
                    acc = joined.as_operand();
                } else {
                    let prev_w = if acc.size() == 8 {
                        acc
                    } else {
                        let w = alloc_u64(uniq_end)?;
                        ops.push(alu1(PcodeOp::IntZExt, w, acc));
                        w.as_operand()
                    };
                    let cur_w = alloc_u64(uniq_end)?;
                    let cur_s = alloc_u64(uniq_end)?;
                    let out_w = alloc_u64(uniq_end)?;
                    ops.push(alu1(PcodeOp::IntZExt, cur_w, lane_res[base + li]));
                    ops.push(alu2(
                        PcodeOp::IntLeft,
                        cur_s,
                        cur_w.as_operand(),
                        OptOperand::Const {
                            value: (li * elem * 8) as u64,
                            size: 4,
                        },
                    ));
                    ops.push(alu2(PcodeOp::IntOr, out_w, prev_w, cur_s.as_operand()));
                    acc = out_w.as_operand();
                }
            }
            ops.push(alu1(PcodeOp::Copy, d_op, acc));
        }
    }
    Ok(ops)
}

fn emit_swar_pair_u8(
    ops: &mut Vec<OptOp>,
    w: OptOperand,
    is_max: bool,
    uniq_end: &mut usize,
) -> Result<OptOperand, &'static str> {
    const EVEN_MASK: u64 = 0x00FF_00FF_00FF_00FF;
    const GUARD_BIT: u64 = 0x0100_0100_0100_0100;
    let even = alloc_u64(uniq_end)?;
    let shr = alloc_u64(uniq_end)?;
    let odd = alloc_u64(uniq_end)?;
    let guarded = alloc_u64(uniq_end)?;
    let diff = alloc_u64(uniq_end)?;
    let bits = alloc_u64(uniq_end)?;
    let bits_lo = alloc_u64(uniq_end)?;
    let mask = alloc_u64(uniq_end)?;
    let nmask = alloc_u64(uniq_end)?;
    let p_a = alloc_u64(uniq_end)?;
    let p_b = alloc_u64(uniq_end)?;
    let sel = alloc_u64(uniq_end)?;
    let s1 = alloc_u64(uniq_end)?;
    let c1 = alloc_u64(uniq_end)?;
    let m1 = alloc_u64(uniq_end)?;
    let s2 = alloc_u64(uniq_end)?;
    let c2 = alloc_u64(uniq_end)?;
    let packed = alloc_u(uniq_end, 4)?;
    ops.extend([
        alu2(
            PcodeOp::IntAnd,
            even,
            w,
            OptOperand::Const {
                value: EVEN_MASK,
                size: 8,
            },
        ),
        alu2(
            PcodeOp::IntRight,
            shr,
            w,
            OptOperand::Const { value: 8, size: 4 },
        ),
        alu2(
            PcodeOp::IntAnd,
            odd,
            shr.as_operand(),
            OptOperand::Const {
                value: EVEN_MASK,
                size: 8,
            },
        ),
        alu2(
            PcodeOp::IntOr,
            guarded,
            even.as_operand(),
            OptOperand::Const {
                value: GUARD_BIT,
                size: 8,
            },
        ),
        alu2(
            PcodeOp::IntSub,
            diff,
            guarded.as_operand(),
            odd.as_operand(),
        ),
        alu2(
            PcodeOp::IntAnd,
            bits,
            diff.as_operand(),
            OptOperand::Const {
                value: GUARD_BIT,
                size: 8,
            },
        ),
        alu2(
            PcodeOp::IntRight,
            bits_lo,
            bits.as_operand(),
            OptOperand::Const { value: 8, size: 4 },
        ),
        alu2(
            PcodeOp::IntSub,
            mask,
            bits.as_operand(),
            bits_lo.as_operand(),
        ),
        alu1(PcodeOp::IntNegate, nmask, mask.as_operand()),
    ]);
    let (hi_op, lo_op) = if is_max {
        (even.as_operand(), odd.as_operand())
    } else {
        (odd.as_operand(), even.as_operand())
    };
    ops.extend([
        alu2(PcodeOp::IntAnd, p_a, hi_op, mask.as_operand()),
        alu2(PcodeOp::IntAnd, p_b, lo_op, nmask.as_operand()),
        alu2(PcodeOp::IntOr, sel, p_a.as_operand(), p_b.as_operand()),
        alu2(
            PcodeOp::IntRight,
            s1,
            sel.as_operand(),
            OptOperand::Const { value: 8, size: 4 },
        ),
        alu2(PcodeOp::IntOr, c1, sel.as_operand(), s1.as_operand()),
        alu2(
            PcodeOp::IntAnd,
            m1,
            c1.as_operand(),
            OptOperand::Const {
                value: 0x0000_FFFF_0000_FFFF,
                size: 8,
            },
        ),
        alu2(
            PcodeOp::IntRight,
            s2,
            m1.as_operand(),
            OptOperand::Const { value: 16, size: 4 },
        ),
        alu2(PcodeOp::IntOr, c2, m1.as_operand(), s2.as_operand()),
        OptOp::SubPiece {
            dst: packed,
            src: c2.as_operand(),
            byte_offset: 0,
        },
    ]);
    Ok(packed.as_operand())
}

// HYGIENE: internal lowering helper carries borrowed ISA/scratch context without boxing
#[expect(clippy::too_many_arguments)]
fn lower_neon_umaxminp_b(
    dst: Varnode,
    rn: Varnode,
    rm: Varnode,
    is_max: bool,
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Result<Vec<OptOp>, &'static str> {
    let mut ops = Vec::with_capacity(80);
    let q0 = map_operand(
        slice_vn(rn, isa, 0, 8).ok_or("umaxp rn")?,
        isa,
        comps,
        min_regs,
    )?;
    let q1 = map_operand(
        slice_vn(rn, isa, 8, 8).ok_or("umaxp rn")?,
        isa,
        comps,
        min_regs,
    )?;
    let q2 = map_operand(
        slice_vn(rm, isa, 0, 8).ok_or("umaxp rm")?,
        isa,
        comps,
        min_regs,
    )?;
    let q3 = map_operand(
        slice_vn(rm, isa, 8, 8).ok_or("umaxp rm")?,
        isa,
        comps,
        min_regs,
    )?;
    let p0 = emit_swar_pair_u8(&mut ops, q0, is_max, uniq_end)?;
    let p1 = emit_swar_pair_u8(&mut ops, q1, is_max, uniq_end)?;
    let p2 = emit_swar_pair_u8(&mut ops, q2, is_max, uniq_end)?;
    let p3 = emit_swar_pair_u8(&mut ops, q3, is_max, uniq_end)?;
    let d_lo = map_dest(
        slice_vn(dst, isa, 0, 8).ok_or("umaxp dst")?,
        isa,
        comps,
        min_regs,
    )?;
    let d_hi = map_dest(
        slice_vn(dst, isa, 8, 8).ok_or("umaxp dst")?,
        isa,
        comps,
        min_regs,
    )?;
    ops.push(alu2(PcodeOp::Piece, d_lo, p1, p0));
    ops.push(alu2(PcodeOp::Piece, d_hi, p3, p2));
    Ok(ops)
}
