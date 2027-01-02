// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pre-JIT lowering of AArch64 NEON integer, string, bitwise, shift, widen, narrow, shuffle,
//! pairwise, `ld1`/`ld4`/`st4`, and `ldr`/`str`/`ldp`/`stp q` instructions into native Tier-2
//! [`OptOp::VecInt`], [`OptOp::VecMem`], [`OptOp::StoreRamSpan`], and [`OptOp::VecFloat`] ops.

#![forbid(unsafe_code)]

use gndli_core::{ArchId, Varnode};
use gndli_sleigh::{DecodedInst, IsaInfo, PcodeInst, PcodeOp, UserOpId};

use crate::pcode_opt::{
    FpArchFlavor, OptOp, OptOperand, VecFloatKind, VecFpShape, VecIntDest, VecIntElem, VecIntKind,
    VecLoc, map_dest, map_operand,
};
use crate::pcode_passes::{InstLowerCtx, lower_one_op};

use super::a64_neon_mem::try_lower_q_mem;
use super::fp_callother::{WholeFpCtx, alloc_vec_unique};
use super::is_const_space;
use super::simd_callother::{alloc_packed, alloc_u, alu2};
use super::x86_avx_int::{mk_vi, mk_vi_bin, size_to_elem};

const MASK_D64_ZERO_HI: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 16, 16, 16, 16, 16, 16, 16, 16];

#[derive(Clone, Copy)]
pub(super) struct A64VecGeom {
    q0_off: u64,
    stride: u64,
    z_size: u32,
}

impl A64VecGeom {
    fn from_isa(isa: &IsaInfo) -> Option<Self> {
        let q0 = isa.registers.varnode_by_name("q0")?;
        let q1 = isa.registers.varnode_by_name("q1")?;
        let stride = q1.offset.checked_sub(q0.offset)?;
        if q0.size != 16 || stride < 16 || stride % 16 != 0 {
            return None;
        }
        let z_size = isa
            .registers
            .varnode_by_name("z0")
            .map_or(16, |z| z.size.min(32));
        Some(Self {
            q0_off: q0.offset,
            stride,
            z_size,
        })
    }

    #[inline]
    pub(super) fn q_base(&self, isa: &IsaInfo, vn: Varnode) -> Option<u64> {
        if vn.space != isa.register_space {
            return None;
        }
        let rel = vn.offset.checked_sub(self.q0_off)?;
        (rel < self.stride * 32 && rel % self.stride == 0).then_some(vn.offset)
    }

    #[inline]
    pub(super) fn q_loc(
        &self,
        base_off: u64,
        min_regs: &mut usize,
    ) -> Result<VecLoc, &'static str> {
        let off = u32::try_from(base_off).map_err(|_e| "a64 q off")?;
        if off > (i32::MAX as u32) - self.z_size {
            return Err("a64 q off exceeds i32");
        }
        *min_regs = (*min_regs).max((off as usize).saturating_add(self.z_size as usize));
        Ok(VecLoc::Reg(off))
    }

    pub(super) fn emit_sve_zero(
        &self,
        ops: &mut Vec<OptOp>,
        base_off: u64,
        min_regs: &mut usize,
    ) -> Result<(), &'static str> {
        if self.z_size >= 32 {
            let hi = u32::try_from(base_off + 16).map_err(|_e| "a64 sve hi")?;
            *min_regs = (*min_regs).max((hi as usize).saturating_add(16));
            emit_a64_zero(ops, VecLoc::Reg(hi));
        }
        Ok(())
    }
}

#[inline]
const fn reg_vn(isa: &IsaInfo, offset: u64, size: u32) -> Varnode {
    Varnode {
        space: isa.register_space,
        offset,
        size,
    }
}

#[inline]
fn is_const_eq(isa: &IsaInfo, vn: Varnode, val: u64) -> bool {
    is_const_space(isa, vn) && vn.offset == val
}

#[inline]
fn emit_a64_zero(ops: &mut Vec<OptOp>, dst: VecLoc) {
    ops.push(OptOp::VecFloat {
        kind: VecFloatKind::Zero,
        shape: VecFpShape::F64x2,
        flavor: FpArchFlavor::Aarch64,
        dst,
        a: dst,
        b: None,
        c: None,
    });
}

fn emit_d64_zero_hi(
    ops: &mut Vec<OptOp>,
    dst: VecLoc,
    src_tmp: VecLoc,
    uniq_end: &mut usize,
) -> Result<(), &'static str> {
    let uz = alloc_vec_unique(uniq_end)?;
    emit_a64_zero(ops, uz);
    ops.push(mk_vi_bin(
        VecIntKind::Shuffle16(MASK_D64_ZERO_HI),
        dst,
        src_tmp,
        uz,
    ));
    Ok(())
}

#[inline]
fn is_zero_copy(isa: &IsaInfo, p: &PcodeInst, reg_off: u64, size: u32) -> bool {
    p.op == PcodeOp::Copy
        && p.output == Some(reg_vn(isa, reg_off, size))
        && p.inputs
            .first()
            .is_some_and(|&inp| is_const_eq(isa, inp, 0))
}

fn emit_q_or_d64(
    ops: &mut Vec<OptOp>,
    op_on: impl FnOnce(VecLoc) -> OptOp,
    (dst_off, is_d64, had_sve): (u64, bool, bool),
    g: A64VecGeom,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Result<(), &'static str> {
    let d = g.q_loc(dst_off, min_regs)?;
    if is_d64 {
        let ut = alloc_vec_unique(uniq_end)?;
        ops.push(op_on(ut));
        emit_d64_zero_hi(ops, d, ut, uniq_end)?;
    } else {
        ops.push(op_on(d));
    }
    if had_sve {
        g.emit_sve_zero(ops, dst_off, min_regs)?;
    }
    Ok(())
}

pub(super) fn strip_sve_head<'a>(
    ops: &'a [PcodeInst],
    isa: &IsaInfo,
    base_off: u64,
) -> (&'a [PcodeInst], bool) {
    if ops.len() >= 2
        && is_zero_copy(isa, &ops[0], base_off + 16, 8)
        && is_zero_copy(isa, &ops[1], base_off + 24, 8)
    {
        (&ops[2..], true)
    } else {
        (ops, false)
    }
}

pub(super) fn strip_sve_tail<'a>(
    ops: &'a [PcodeInst],
    isa: &IsaInfo,
    base_off: u64,
) -> (&'a [PcodeInst], bool) {
    if ops.len() >= 2
        && is_zero_copy(isa, &ops[ops.len() - 2], base_off + 16, 8)
        && is_zero_copy(isa, &ops[ops.len() - 1], base_off + 24, 8)
    {
        (&ops[..ops.len() - 2], true)
    } else {
        (ops, false)
    }
}

fn strip_d_tail<'a>(
    ops: &'a [PcodeInst],
    isa: &IsaInfo,
    base_off: u64,
) -> (&'a [PcodeInst], bool, bool) {
    let (rest, had_sve) = strip_sve_tail(ops, isa, base_off);
    if !rest.is_empty() && is_zero_copy(isa, &rest[rest.len() - 1], base_off + 8, 8) {
        (&rest[..rest.len() - 1], true, had_sve)
    } else {
        (rest, false, had_sve)
    }
}

pub(super) fn is_add_const(
    isa: &IsaInfo,
    p: &PcodeInst,
    out: Varnode,
    inp: Varnode,
    delta: u64,
) -> bool {
    p.op == PcodeOp::IntAdd
        && p.output == Some(out)
        && p.inputs.len() == 2
        && p.inputs[0] == inp
        && is_const_eq(isa, p.inputs[1], delta)
}

pub(super) fn scalar_slice_ok(slice: &[PcodeInst], isa: &IsaInfo, forbid_reg_writes: bool) -> bool {
    slice.iter().all(|p| {
        !matches!(
            p.op,
            PcodeOp::Branch
                | PcodeOp::CBranch
                | PcodeOp::BranchInd
                | PcodeOp::Call
                | PcodeOp::CallInd
                | PcodeOp::Return
                | PcodeOp::Load
                | PcodeOp::Store
                | PcodeOp::CallOther
        ) && (!forbid_reg_writes || p.output.is_none_or(|o| o.space != isa.register_space))
    })
}

pub(super) fn lower_scalar_slice(
    slice: &[PcodeInst],
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    ops: &mut Vec<OptOp>,
) -> Result<(), &'static str> {
    let lctx = InstLowerCtx {
        op_count: slice.len().max(1),
        inst_pc: 0,
        inst_next: 0,
        code_space: ctx.isa.default_space,
        isa: ctx.isa,
        comps: ctx.comps,
        addr_mask: ctx.addr_mask,
        is_last: false,
        is_arm: false,
        allow_div_rem: false,
    };
    for (i, p) in slice.iter().enumerate() {
        ops.push(lower_one_op(&lctx, i, p, min_regs)?);
    }
    Ok(())
}

/// Entry point for AArch64 NEON integer/string/mem whole-instruction lowering.
pub(crate) fn try_lower_a64_neon_int(
    dec: &DecodedInst,
    raw_ops: &[PcodeInst],
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    if ctx.isa.arch != ArchId::Aarch64
        || !ctx.policy.allow_avx_gather
        || !ctx.policy.allow_wide_store
        || !ctx.policy.allow_tier2_ext
        || raw_ops.is_empty()
    {
        return None;
    }
    let g = A64VecGeom::from_isa(ctx.isa)?;
    let m = dec.mnemonic.as_str();

    if raw_ops.len() <= 3
        && raw_ops[0].op == PcodeOp::CallOther
        && let Some(res) = try_lower_neon_pairwise_co(raw_ops, g, ctx, min_regs)
    {
        return Some(res);
    }
    if m.eq_ignore_ascii_case("fmov") && raw_ops.len() == 1 && raw_ops[0].op == PcodeOp::Copy {
        let (out, inp) = (raw_ops[0].output?, *raw_ops[0].inputs.first()?);
        if out.space == ctx.isa.register_space
            && out.size == 8
            && inp.size == 8
            && g.q_base(ctx.isa, out).is_none()
            && let Some(q_off) = g.q_base(ctx.isa, inp)
        {
            return Some((|| {
                let d = map_dest(out, ctx.isa, ctx.comps, min_regs)?;
                let a = g.q_loc(q_off, min_regs)?;
                let kind = VecIntKind::ExtractLane {
                    elem: VecIntElem::B8,
                    idx: 0,
                };
                Ok(vec![mk_vi(kind, VecIntDest::Scalar(d), a, None, None)])
            })());
        }
    }
    match m {
        "ldr" | "ldur" | "str" | "stur" | "ldp" | "stp" => {
            try_lower_q_mem(m, raw_ops, g, ctx, min_regs)
        }
        "ld1" if raw_ops.len() == 33 => try_lower_ld1_16b(raw_ops, g, ctx, min_regs),
        "ld4" if raw_ops.len() == 129 => try_lower_ld4_16b(raw_ops, g, ctx, min_regs, uniq_end),
        "st4" if raw_ops.len() == 129 => try_lower_st4_16b(raw_ops, g, ctx, min_regs, uniq_end),
        "cmeq" => try_lower_cmeq_zero(raw_ops, g, ctx, min_regs, uniq_end),
        "shrn" => try_lower_shrn(raw_ops, g, ctx, min_regs, uniq_end),
        "uxtl" | "uxtl2" | "sxtl" | "sxtl2" | "shll" | "shll2" => {
            try_lower_widen_shll(raw_ops, g, ctx, min_regs, uniq_end)
        }
        "uzp1" | "uzp2" | "zip1" | "zip2" | "trn1" | "trn2" => {
            try_lower_generic_shuffle(raw_ops, g, ctx, min_regs, uniq_end)
        }
        "and" | "orr" | "eor" | "add" | "sub" => {
            try_lower_lane_binop(raw_ops, g, ctx, min_regs, uniq_end)
        }
        "shl" | "ushr" | "sshr" => try_lower_lane_shift_imm(raw_ops, g, ctx, min_regs, uniq_end),
        _ => None,
    }
}

fn try_lower_neon_pairwise_co(
    raw_ops: &[PcodeInst],
    g: A64VecGeom,
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let co = &raw_ops[0];
    let uid = co
        .user_op
        .or_else(|| co.inputs.first().map(|v| UserOpId(v.offset as u32)))?;
    let name = ctx.isa.user_op_name(uid)?;
    let out = co.output?;
    let dst_off = g.q_base(ctx.isa, out)?;
    if out.size != 16 || co.inputs.len() < 4 {
        return None;
    }
    let (a_vn, b_vn, elem_vn) = (co.inputs[1], co.inputs[2], co.inputs[3]);
    if a_vn.size != 16
        || b_vn.size != 16
        || g.q_base(ctx.isa, a_vn).is_none()
        || g.q_base(ctx.isa, b_vn).is_none()
        || !is_const_space(ctx.isa, elem_vn)
    {
        return None;
    }
    let elem = size_to_elem(elem_vn.offset as u32)?;
    let kind = match name {
        "NEON_uminp" if elem != VecIntElem::B8 => VecIntKind::PairMinU(elem),
        "NEON_umaxp" if elem != VecIntElem::B8 => VecIntKind::PairMaxU(elem),
        "NEON_addp" => VecIntKind::PairAdd(elem),
        _ => return None,
    };
    let (tail, had_sve) = strip_sve_tail(&raw_ops[1..], ctx.isa, dst_off);
    if !tail.is_empty() {
        return None;
    }
    Some((|| {
        let mut ops = vec![mk_vi_bin(
            kind,
            g.q_loc(dst_off, min_regs)?,
            g.q_loc(a_vn.offset, min_regs)?,
            g.q_loc(b_vn.offset, min_regs)?,
        )];
        if had_sve || g.z_size >= 32 {
            g.emit_sve_zero(&mut ops, dst_off, min_regs)?;
        }
        Ok(ops)
    })())
}

fn try_lower_ld1_16b(
    raw_ops: &[PcodeInst],
    g: A64VecGeom,
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let init = &raw_ops[0];
    if init.op != PcodeOp::Copy {
        return None;
    }
    let (tmp, base) = (init.output?, *init.inputs.first()?);
    let first_out = raw_ops[1].output?;
    let q_off = g.q_base(ctx.isa, first_out)?;
    if tmp.size != 8
        || base.size != 8
        || base.space != ctx.isa.register_space
        || first_out.size != 1
    {
        return None;
    }
    for i in 0..16usize {
        let (ld, add) = (&raw_ops[1 + i * 2], &raw_ops[2 + i * 2]);
        if ld.op != PcodeOp::Load
            || ld.target_space != Some(ctx.isa.default_space)
            || ld.inputs.get(1) != Some(&tmp)
            || ld.output != Some(reg_vn(ctx.isa, q_off + (i as u64), 1))
            || !is_add_const(ctx.isa, add, tmp, tmp, 1)
        {
            return None;
        }
    }
    Some((|| {
        Ok(vec![OptOp::VecMem {
            is_store: false,
            addr: map_operand(base, ctx.isa, ctx.comps, min_regs)?,
            lo: g.q_loc(q_off, min_regs)?,
            hi: None,
        }])
    })())
}

fn try_lower_ld4_16b(
    raw_ops: &[PcodeInst],
    g: A64VecGeom,
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let init = &raw_ops[0];
    if init.op != PcodeOp::Copy {
        return None;
    }
    let (tmp, base) = (init.output?, *init.inputs.first()?);
    if tmp.size != 8 || base.size != 8 || base.space != ctx.isa.register_space {
        return None;
    }
    let mut qs = [0u64; 4];
    for (k, slot) in qs.iter_mut().enumerate() {
        let out = raw_ops[1 + k * 2].output?;
        if out.size != 1 {
            return None;
        }
        *slot = g.q_base(ctx.isa, out)?;
    }
    if (0..4).any(|i| ((i + 1)..4).any(|j| qs[i] == qs[j])) {
        return None;
    }
    for step in 0..64usize {
        let (ld, add) = (&raw_ops[1 + step * 2], &raw_ops[2 + step * 2]);
        let (k, byte_i) = (step % 4, step / 4);
        if ld.op != PcodeOp::Load
            || ld.target_space != Some(ctx.isa.default_space)
            || ld.inputs.get(1) != Some(&tmp)
            || ld.output != Some(reg_vn(ctx.isa, qs[k] + (byte_i as u64), 1))
            || !is_add_const(ctx.isa, add, tmp, tmp, 1)
        {
            return None;
        }
    }
    Some((|| {
        let mut ops = Vec::with_capacity(18);
        let addr0 = map_operand(base, ctx.isa, ctx.comps, min_regs)?;
        let (u0, u1) = (alloc_vec_unique(uniq_end)?, alloc_vec_unique(uniq_end)?);
        let (u2, u3) = (alloc_vec_unique(uniq_end)?, alloc_vec_unique(uniq_end)?);
        ops.push(OptOp::VecMem {
            is_store: false,
            addr: addr0,
            lo: u0,
            hi: Some(u1),
        });
        let a32 = alloc_u(uniq_end, 8)?;
        ops.push(alu2(
            PcodeOp::IntAdd,
            a32,
            addr0,
            OptOperand::Const { value: 32, size: 8 },
        ));
        ops.push(OptOp::VecMem {
            is_store: false,
            addr: a32.as_operand(),
            lo: u2,
            hi: Some(u3),
        });
        let comb_mask: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23];
        for (k, &q_off) in qs.iter().enumerate() {
            let kb = k as u8;
            let gather: [u8; 16] = [
                kb,
                kb + 4,
                kb + 8,
                kb + 12,
                16 + kb,
                20 + kb,
                24 + kb,
                28 + kb,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ];
            let (lo_k, hi_k) = (alloc_vec_unique(uniq_end)?, alloc_vec_unique(uniq_end)?);
            ops.push(mk_vi_bin(VecIntKind::Shuffle16(gather), lo_k, u0, u1));
            ops.push(mk_vi_bin(VecIntKind::Shuffle16(gather), hi_k, u2, u3));
            let dst = g.q_loc(q_off, min_regs)?;
            ops.push(mk_vi_bin(VecIntKind::Shuffle16(comb_mask), dst, lo_k, hi_k));
        }
        Ok(ops)
    })())
}

fn try_lower_st4_16b(
    raw_ops: &[PcodeInst],
    g: A64VecGeom,
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let init = &raw_ops[0];
    if init.op != PcodeOp::Copy {
        return None;
    }
    let (tmp, base) = (init.output?, *init.inputs.first()?);
    if tmp.size != 8 || base.size != 8 || base.space != ctx.isa.register_space {
        return None;
    }
    let mut qs = [0u64; 4];
    for (k, slot) in qs.iter_mut().enumerate() {
        let val = *raw_ops[1 + k * 2].inputs.get(2)?;
        if val.size != 1 {
            return None;
        }
        *slot = g.q_base(ctx.isa, val)?;
    }
    for step in 0..64usize {
        let (st, add) = (&raw_ops[1 + step * 2], &raw_ops[2 + step * 2]);
        let (k, byte_i) = (step % 4, step / 4);
        if st.op != PcodeOp::Store
            || st.target_space != Some(ctx.isa.default_space)
            || st.inputs.len() < 3
            || st.inputs[1] != tmp
            || st.inputs[2] != reg_vn(ctx.isa, qs[k] + (byte_i as u64), 1)
            || !is_add_const(ctx.isa, add, tmp, tmp, 1)
        {
            return None;
        }
    }
    Some((|| {
        let addr = map_operand(base, ctx.isa, ctx.comps, min_regs)?;
        let (va, vb) = (g.q_loc(qs[0], min_regs)?, g.q_loc(qs[1], min_regs)?);
        let (vc, vd) = (g.q_loc(qs[2], min_regs)?, g.q_loc(qs[3], min_regs)?);
        let (ab_lo, ab_hi) = (alloc_vec_unique(uniq_end)?, alloc_vec_unique(uniq_end)?);
        let (cd_lo, cd_hi) = (alloc_vec_unique(uniq_end)?, alloc_vec_unique(uniq_end)?);
        let span_off = alloc_packed(uniq_end, 64)?;
        let (u0, u1, u2, u3) = (
            VecLoc::Unique(span_off),
            VecLoc::Unique(span_off + 16),
            VecLoc::Unique(span_off + 32),
            VecLoc::Unique(span_off + 48),
        );
        let unpck_lb: [u8; 16] = [0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23];
        let unpck_hb: [u8; 16] = [8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31];
        let unpck_lw: [u8; 16] = [0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23];
        let unpck_hw: [u8; 16] = [8, 9, 24, 25, 10, 11, 26, 27, 12, 13, 28, 29, 14, 15, 30, 31];
        Ok(vec![
            mk_vi_bin(VecIntKind::Shuffle16(unpck_lb), ab_lo, va, vb),
            mk_vi_bin(VecIntKind::Shuffle16(unpck_hb), ab_hi, va, vb),
            mk_vi_bin(VecIntKind::Shuffle16(unpck_lb), cd_lo, vc, vd),
            mk_vi_bin(VecIntKind::Shuffle16(unpck_hb), cd_hi, vc, vd),
            mk_vi_bin(VecIntKind::Shuffle16(unpck_lw), u0, ab_lo, cd_lo),
            mk_vi_bin(VecIntKind::Shuffle16(unpck_hw), u1, ab_lo, cd_lo),
            mk_vi_bin(VecIntKind::Shuffle16(unpck_lw), u2, ab_hi, cd_hi),
            mk_vi_bin(VecIntKind::Shuffle16(unpck_hw), u3, ab_hi, cd_hi),
            OptOp::StoreRamSpan {
                addr,
                src_unique: span_off,
                byte_len: 64,
            },
        ])
    })())
}

fn try_lower_cmeq_zero(
    raw_ops: &[PcodeInst],
    g: A64VecGeom,
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    if raw_ops.len() < 6 || raw_ops[0].op != PcodeOp::IntNegate || raw_ops[1].op != PcodeOp::Copy {
        return None;
    }
    let (m1_u, z_u) = (raw_ops[0].output?, raw_ops[1].output?);
    if !is_const_eq(ctx.isa, *raw_ops[0].inputs.first()?, 0)
        || !is_const_eq(ctx.isa, *raw_ops[1].inputs.first()?, 0)
    {
        return None;
    }
    let (first_eq, first_mul) = (&raw_ops[2], &raw_ops[3]);
    if first_eq.op != PcodeOp::IntEqual || first_mul.op != PcodeOp::IntMult {
        return None;
    }
    let (src_vn, dst_vn) = (*first_eq.inputs.first()?, first_mul.output?);
    let elem_sz = dst_vn.size;
    let elem = size_to_elem(elem_sz)?;
    let (src_off, dst_off) = (g.q_base(ctx.isa, src_vn)?, g.q_base(ctx.isa, dst_vn)?);
    let (body, is_d64, had_sve) = strip_d_tail(&raw_ops[2..], ctx.isa, dst_off);
    let lanes = ((if is_d64 { 8 } else { 16 }) / elem_sz) as usize;
    if body.len() != lanes * 2 {
        return None;
    }
    for i in 0..lanes {
        let delta = (i as u64) * u64::from(elem_sz);
        let (eq, mul) = (&body[i * 2], &body[i * 2 + 1]);
        if eq.op != PcodeOp::IntEqual
            || eq.inputs.len() != 2
            || eq.inputs[0] != reg_vn(ctx.isa, src_off + delta, elem_sz)
            || eq.inputs[1] != z_u
            || mul.op != PcodeOp::IntMult
            || mul.inputs.len() != 2
            || mul.inputs[0] != eq.output?
            || mul.inputs[1] != m1_u
            || mul.output != Some(reg_vn(ctx.isa, dst_off + delta, elem_sz))
        {
            return None;
        }
    }
    Some((|| {
        let mut ops = Vec::with_capacity(5);
        let uz = alloc_vec_unique(uniq_end)?;
        emit_a64_zero(&mut ops, uz);
        let (a, d) = (g.q_loc(src_off, min_regs)?, g.q_loc(dst_off, min_regs)?);
        if is_d64 {
            let ut = alloc_vec_unique(uniq_end)?;
            ops.push(mk_vi_bin(VecIntKind::CmpEq(elem), ut, a, uz));
            ops.push(mk_vi_bin(
                VecIntKind::Shuffle16(MASK_D64_ZERO_HI),
                d,
                ut,
                uz,
            ));
        } else {
            ops.push(mk_vi_bin(VecIntKind::CmpEq(elem), d, a, uz));
        }
        if had_sve {
            g.emit_sve_zero(&mut ops, dst_off, min_regs)?;
        }
        Ok(ops)
    })())
}

fn try_lower_shrn(
    raw_ops: &[PcodeInst],
    g: A64VecGeom,
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let first = raw_ops.first()?;
    if first.op != PcodeOp::IntRight || first.inputs.len() != 2 {
        return None;
    }
    let (src_vn, sh_vn) = (first.inputs[0], first.inputs[1]);
    let src_sz = src_vn.size;
    let src_elem = size_to_elem(src_sz)?;
    if !matches!(src_sz, 2 | 4 | 8) || !is_const_space(ctx.isa, sh_vn) {
        return None;
    }
    let shift = sh_vn.offset.min(64) as u8;
    let dst_sz = src_sz / 2;
    let lanes = (16 / src_sz) as usize;
    let src_off = g.q_base(ctx.isa, src_vn)?;
    let tmp_base = first.output?;
    let dst_off = g.q_base(ctx.isa, raw_ops.get(lanes)?.output?)?;
    let (body, is_d64, had_sve) = strip_d_tail(raw_ops, ctx.isa, dst_off);
    if !is_d64 || body.len() != lanes * 2 {
        return None;
    }
    for i in 0..lanes {
        let (sd, dd) = (
            (i as u64) * u64::from(src_sz),
            (i as u64) * u64::from(dst_sz),
        );
        let (r, c) = (&body[i], &body[lanes + i]);
        let tmp_i = Varnode {
            space: tmp_base.space,
            offset: tmp_base.offset + sd,
            size: src_sz,
        };
        let tmp_lo = Varnode {
            space: tmp_base.space,
            offset: tmp_base.offset + sd,
            size: dst_sz,
        };
        if r.op != PcodeOp::IntRight
            || r.inputs.len() != 2
            || r.inputs[0] != reg_vn(ctx.isa, src_off + sd, src_sz)
            || !is_const_eq(ctx.isa, r.inputs[1], u64::from(shift))
            || r.output != Some(tmp_i)
            || c.op != PcodeOp::Copy
            || c.inputs.first() != Some(&tmp_lo)
            || c.output != Some(reg_vn(ctx.isa, dst_off + dd, dst_sz))
        {
            return None;
        }
    }
    let mut mask = [16u8; 16];
    for i in 0..lanes {
        for k in 0..(dst_sz as usize) {
            mask[i * (dst_sz as usize) + k] = (i * (src_sz as usize) + k) as u8;
        }
    }
    Some((|| {
        let mut ops = Vec::with_capacity(5);
        let (a, d) = (g.q_loc(src_off, min_regs)?, g.q_loc(dst_off, min_regs)?);
        let (ush, uz) = (alloc_vec_unique(uniq_end)?, alloc_vec_unique(uniq_end)?);
        let kind = VecIntKind::ShrUImm {
            elem: src_elem,
            cnt: shift,
        };
        ops.push(mk_vi(kind, VecIntDest::Vec(ush), a, None, None));
        emit_a64_zero(&mut ops, uz);
        ops.push(mk_vi_bin(VecIntKind::Shuffle16(mask), d, ush, uz));
        if had_sve {
            g.emit_sve_zero(&mut ops, dst_off, min_regs)?;
        }
        Ok(ops)
    })())
}

fn try_lower_widen_shll(
    raw_ops: &[PcodeInst],
    g: A64VecGeom,
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let (ext_start, src_off, is_hi, tmp_in) = if raw_ops[0].op == PcodeOp::Copy
        && let (Some(tmp), Some(&inp)) = (raw_ops[0].output, raw_ops[0].inputs.first())
        && tmp.size == 8
        && inp.size == 8
    {
        if let Some(q) = g.q_base(ctx.isa, inp) {
            (1usize, q, false, Some(tmp))
        } else {
            let hi_probe = Varnode {
                space: inp.space,
                offset: inp.offset.checked_sub(8)?,
                size: 16,
            };
            (1usize, g.q_base(ctx.isa, hi_probe)?, true, Some(tmp))
        }
    } else {
        (
            0usize,
            g.q_base(ctx.isa, *raw_ops[0].inputs.first()?)?,
            false,
            None,
        )
    };
    let ext0 = raw_ops.get(ext_start)?;
    if !matches!(ext0.op, PcodeOp::IntZExt | PcodeOp::IntSExt) {
        return None;
    }
    let signed = ext0.op == PcodeOp::IntSExt;
    let (src_sz, dst_sz) = (ext0.inputs.first()?.size, ext0.output?.size);
    if dst_sz != src_sz * 2 || !matches!(src_sz, 1 | 2 | 4) {
        return None;
    }
    let (src_e, dst_e) = (size_to_elem(src_sz)?, size_to_elem(dst_sz)?);
    let lanes = (16 / dst_sz) as usize;
    let ext_out_base = ext0.output?;
    let in_base = tmp_in.unwrap_or(reg_vn(ctx.isa, src_off, 8));
    let after_ext = raw_ops.get(ext_start + lanes..)?;
    let (dst_off, shift_opt, tail_slice) = if let Some(sh0) = after_ext.first()
        && sh0.op == PcodeOp::IntLeft
        && sh0.inputs.len() == 2
        && is_const_space(ctx.isa, sh0.inputs[1])
    {
        let shift = sh0.inputs[1].offset.min(64) as u8;
        let d_off = g.q_base(ctx.isa, sh0.output?)?;
        if after_ext.len() < lanes {
            return None;
        }
        for (i, p) in after_ext[..lanes].iter().enumerate() {
            let delta = (i as u64) * u64::from(dst_sz);
            let ext_i = Varnode {
                space: ext_out_base.space,
                offset: ext_out_base.offset + delta,
                size: dst_sz,
            };
            if p.op != PcodeOp::IntLeft
                || p.inputs.len() != 2
                || p.inputs[0] != ext_i
                || !is_const_eq(ctx.isa, p.inputs[1], u64::from(shift))
                || p.output != Some(reg_vn(ctx.isa, d_off + delta, dst_sz))
            {
                return None;
            }
        }
        (d_off, Some(shift), &after_ext[lanes..])
    } else {
        (g.q_base(ctx.isa, ext_out_base)?, None, after_ext)
    };
    let (rem, had_sve) = strip_sve_tail(tail_slice, ctx.isa, dst_off);
    if !rem.is_empty() {
        return None;
    }
    for i in 0..lanes {
        let p = &raw_ops[ext_start + i];
        let (sd, dd) = (
            (i as u64) * u64::from(src_sz),
            (i as u64) * u64::from(dst_sz),
        );
        let exp_in = Varnode {
            space: in_base.space,
            offset: in_base.offset + sd,
            size: src_sz,
        };
        let exp_out = Varnode {
            space: ext_out_base.space,
            offset: ext_out_base.offset + dd,
            size: dst_sz,
        };
        if p.op != ext0.op || p.inputs.first() != Some(&exp_in) || p.output != Some(exp_out) {
            return None;
        }
    }
    Some((|| {
        let mut ops = Vec::with_capacity(5);
        let (a, d) = (g.q_loc(src_off, min_regs)?, g.q_loc(dst_off, min_regs)?);
        let src_in = if is_hi {
            let u_hi = alloc_vec_unique(uniq_end)?;
            ops.push(mk_vi(
                VecIntKind::ByteShr(8),
                VecIntDest::Vec(u_hi),
                a,
                None,
                None,
            ));
            u_hi
        } else {
            a
        };
        let wkind = if signed {
            VecIntKind::WidenS {
                src: src_e,
                dst: dst_e,
            }
        } else {
            VecIntKind::WidenU {
                src: src_e,
                dst: dst_e,
            }
        };
        if let Some(cnt) = shift_opt {
            let uw = alloc_vec_unique(uniq_end)?;
            ops.push(mk_vi(wkind, VecIntDest::Vec(uw), src_in, None, None));
            let sh = VecIntKind::ShlImm { elem: dst_e, cnt };
            ops.push(mk_vi(sh, VecIntDest::Vec(d), uw, None, None));
        } else {
            ops.push(mk_vi(wkind, VecIntDest::Vec(d), src_in, None, None));
        }
        if had_sve {
            g.emit_sve_zero(&mut ops, dst_off, min_regs)?;
        }
        Ok(ops)
    })())
}

fn try_lower_generic_shuffle(
    raw_ops: &[PcodeInst],
    g: A64VecGeom,
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    if raw_ops.len() < 4 || raw_ops[0].op != PcodeOp::Copy || raw_ops[1].op != PcodeOp::Copy {
        return None;
    }
    let (tmp_b, src_b) = (raw_ops[0].output?, *raw_ops[0].inputs.first()?);
    let (tmp_a, src_a) = (raw_ops[1].output?, *raw_ops[1].inputs.first()?);
    if !matches!(src_a.size, 8 | 16) || src_b.size != src_a.size {
        return None;
    }
    let (a_off, b_off) = (g.q_base(ctx.isa, src_a)?, g.q_base(ctx.isa, src_b)?);
    let dst_off = g.q_base(ctx.isa, raw_ops[2].output?)?;
    let (body, is_d64, had_sve) = strip_d_tail(&raw_ops[2..], ctx.isa, dst_off);
    let active = if is_d64 { 8u32 } else { 16u32 };
    if body.is_empty() || active != src_a.size {
        return None;
    }
    let (mut mask, mut written) = ([0u8; 16], [false; 16]);
    for p in body {
        if p.op != PcodeOp::Copy {
            return None;
        }
        let (out, inp) = (p.output?, *p.inputs.first()?);
        if out.space != ctx.isa.register_space || out.size != inp.size {
            return None;
        }
        let dst_rel = out.offset.checked_sub(dst_off)?;
        if dst_rel + u64::from(out.size) > u64::from(active) {
            return None;
        }
        let in_span = |t: Varnode| {
            inp.space == t.space
                && inp.offset >= t.offset
                && inp.offset + u64::from(inp.size) <= t.offset + u64::from(t.size)
        };
        let (bias, rel) = if in_span(tmp_a) {
            (0u8, inp.offset - tmp_a.offset)
        } else if in_span(tmp_b) {
            (16u8, inp.offset - tmp_b.offset)
        } else {
            return None;
        };
        for k in 0..(out.size as usize) {
            let idx = (dst_rel as usize) + k;
            mask[idx] = bias + (rel as u8) + (k as u8);
            written[idx] = true;
        }
    }
    if !written[..(active as usize)].iter().all(|&w| w) {
        return None;
    }
    Some((|| {
        let mut ops = Vec::with_capacity(4);
        let (a, b) = (g.q_loc(a_off, min_regs)?, g.q_loc(b_off, min_regs)?);
        let make = |d| mk_vi_bin(VecIntKind::Shuffle16(mask), d, a, b);
        emit_q_or_d64(
            &mut ops,
            make,
            (dst_off, is_d64, had_sve),
            g,
            min_regs,
            uniq_end,
        )?;
        Ok(ops)
    })())
}

fn try_lower_lane_binop(
    raw_ops: &[PcodeInst],
    g: A64VecGeom,
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let first = raw_ops.first()?;
    if first.inputs.len() != 2 {
        return None;
    }
    let out0 = first.output?;
    let (elem_sz, elem) = (out0.size, size_to_elem(out0.size)?);
    let (dst_off, a_off, b_off) = (
        g.q_base(ctx.isa, out0)?,
        g.q_base(ctx.isa, first.inputs[0])?,
        g.q_base(ctx.isa, first.inputs[1])?,
    );
    let (body, is_d64, had_sve) = strip_d_tail(raw_ops, ctx.isa, dst_off);
    let lanes = ((if is_d64 { 8 } else { 16 }) / elem_sz) as usize;
    if lanes < 2 || body.len() != lanes {
        return None;
    }
    let kind = match first.op {
        PcodeOp::IntAnd => VecIntKind::And,
        PcodeOp::IntOr => VecIntKind::Or,
        PcodeOp::IntXor => VecIntKind::Xor,
        PcodeOp::IntAdd => VecIntKind::Add(elem),
        PcodeOp::IntSub => VecIntKind::Sub(elem),
        _ => return None,
    };
    for (i, p) in body.iter().enumerate() {
        let delta = (i as u64) * u64::from(elem_sz);
        if p.op != first.op
            || p.inputs.len() != 2
            || p.output != Some(reg_vn(ctx.isa, dst_off + delta, elem_sz))
            || p.inputs[0] != reg_vn(ctx.isa, a_off + delta, elem_sz)
            || p.inputs[1] != reg_vn(ctx.isa, b_off + delta, elem_sz)
        {
            return None;
        }
    }
    Some((|| {
        let mut ops = Vec::with_capacity(4);
        let (a, b) = (g.q_loc(a_off, min_regs)?, g.q_loc(b_off, min_regs)?);
        let make = |d| mk_vi_bin(kind, d, a, b);
        emit_q_or_d64(
            &mut ops,
            make,
            (dst_off, is_d64, had_sve),
            g,
            min_regs,
            uniq_end,
        )?;
        Ok(ops)
    })())
}

fn try_lower_lane_shift_imm(
    raw_ops: &[PcodeInst],
    g: A64VecGeom,
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let (start, cnt_vn, cnt_val) = if raw_ops[0].op == PcodeOp::Copy
        && let (Some(u_cnt), Some(&c_vn)) = (raw_ops[0].output, raw_ops[0].inputs.first())
        && is_const_space(ctx.isa, c_vn)
    {
        (1usize, Some(u_cnt), c_vn.offset)
    } else {
        let sh = raw_ops.first()?.inputs.get(1).copied()?;
        if !is_const_space(ctx.isa, sh) {
            return None;
        }
        (0usize, None, sh.offset)
    };
    let first = raw_ops.get(start)?;
    if first.inputs.len() != 2 {
        return None;
    }
    let out0 = first.output?;
    let (elem_sz, elem) = (out0.size, size_to_elem(out0.size)?);
    if !matches!(elem_sz, 2 | 4 | 8) || (first.op == PcodeOp::IntSRight && elem_sz == 8) {
        return None;
    }
    let (dst_off, a_off) = (
        g.q_base(ctx.isa, out0)?,
        g.q_base(ctx.isa, first.inputs[0])?,
    );
    let (body, is_d64, had_sve) = strip_d_tail(&raw_ops[start..], ctx.isa, dst_off);
    let lanes = ((if is_d64 { 8 } else { 16 }) / elem_sz) as usize;
    if lanes < 2 || body.len() != lanes {
        return None;
    }
    let cnt = cnt_val.min(255) as u8;
    let kind = match first.op {
        PcodeOp::IntLeft => VecIntKind::ShlImm { elem, cnt },
        PcodeOp::IntRight => VecIntKind::ShrUImm { elem, cnt },
        PcodeOp::IntSRight => VecIntKind::ShrSImm { elem, cnt },
        _ => return None,
    };
    for (i, p) in body.iter().enumerate() {
        let delta = (i as u64) * u64::from(elem_sz);
        let shift_ok = match cnt_vn {
            Some(u) => p.inputs[1] == u,
            None => is_const_eq(ctx.isa, p.inputs[1], cnt_val),
        };
        if p.op != first.op
            || p.inputs.len() != 2
            || !shift_ok
            || p.output != Some(reg_vn(ctx.isa, dst_off + delta, elem_sz))
            || p.inputs[0] != reg_vn(ctx.isa, a_off + delta, elem_sz)
        {
            return None;
        }
    }
    Some((|| {
        let mut ops = Vec::with_capacity(4);
        let a = g.q_loc(a_off, min_regs)?;
        let make = |d| mk_vi(kind, VecIntDest::Vec(d), a, None, None);
        emit_q_or_d64(
            &mut ops,
            make,
            (dst_off, is_d64, had_sve),
            g,
            min_regs,
            uniq_end,
        )?;
        Ok(ops)
    })())
}
