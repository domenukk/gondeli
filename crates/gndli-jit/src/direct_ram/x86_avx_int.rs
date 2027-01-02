// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pre-JIT lowering of x86/x86-64 AVX, AVX2, and SSE integer/string/bitwise/move/broadcast/
//! movmsk/`vzeroupper` instructions into native Tier-2 [`OptOp::VecInt`], [`OptOp::VecMem`],
//! and [`OptOp::VecFloat`] sequences (bit-exact with `gndli-emu`'s `overlay_avx*.rs`).

#![forbid(unsafe_code)]

use gndli_core::{ArchId, Varnode};
use gndli_sleigh::{DecodedInst, IsaInfo, PcodeInst, PcodeOp};

use crate::pcode_opt::{
    FpArchFlavor, LowerPolicy, OptDest, OptInstKind, OptOp, OptOperand, OptOptions,
    UniqueComponent, VecFloatKind, VecFpShape, VecIntDest, VecIntElem, VecIntKind, VecLoc,
    map_dest, map_operand,
};
use crate::pcode_passes::{
    InstLowerCtx, collect_undo_slots, fold_unique_constants, lower_one_op,
    pack_unique_offsets_into, rescan_coalesced_ops,
};

use super::fp_callother::{WholeFpCtx, emit_zero_vec_tail, map_vec_loc};
use super::is_const_space;
use super::simd_callother::alloc_u;
use super::x86_avx_callother::try_lower_x86_int_callother;
use super::x86_avx_extra::try_lower_x86_pcode_extra;
use super::x86_fp_lower::{full_vec_reg_size, gpr32_upper_offset, is_vec_reg_vn};

#[inline]
pub(super) const fn mk_vi(
    kind: VecIntKind,
    dst: VecIntDest,
    a: VecLoc,
    b: Option<VecLoc>,
    scalar: Option<OptOperand>,
) -> OptOp {
    OptOp::VecInt {
        kind,
        dst,
        a,
        b,
        c: None,
        scalar,
    }
}

#[inline]
pub(super) const fn mk_vi_bin(kind: VecIntKind, dst: VecLoc, a: VecLoc, b: VecLoc) -> OptOp {
    OptOp::VecInt {
        kind,
        dst: VecIntDest::Vec(dst),
        a,
        b: Some(b),
        c: None,
        scalar: None,
    }
}

#[inline]
pub(super) const fn mk_vcopy(dst: VecLoc, a: VecLoc) -> OptOp {
    OptOp::VecFloat {
        kind: VecFloatKind::Copy,
        shape: VecFpShape::F64x2,
        flavor: FpArchFlavor::X86,
        dst,
        a,
        b: None,
        c: None,
    }
}

/// Early pre-`wide16` entry point called from `pcode_opt::lower_inst` so 16-byte and 32-byte
/// x86/x86-64 and AArch64 NEON vector loads, stores, and ops stay inside `vec_pinned` host SIMD
/// registers.
pub(crate) fn try_lower_x86_vec_int_early(
    dec: &DecodedInst,
    ram_ops: &[PcodeInst],
    isa: &IsaInfo,
    addr_mask: u64,
    (policy, opts): (LowerPolicy, OptOptions),
    (ranges, comps): (&mut Vec<(u64, u64)>, &mut Vec<UniqueComponent>),
) -> Option<(OptInstKind, usize, usize)> {
    let is_x86 = matches!(isa.arch, ArchId::X86 | ArchId::X86_64);
    let is_a64 = isa.arch == ArchId::Aarch64;
    if (!is_x86 && !is_a64)
        || !policy.allow_avx_gather
        || !policy.allow_wide_store
        || !policy.allow_tier2_ext
        || ram_ops.is_empty()
    {
        return None;
    }
    let m = dec.mnemonic.as_str();
    let quick_hit = if is_x86 {
        m.eq_ignore_ascii_case("VZEROUPPER")
            || m.eq_ignore_ascii_case("VZEROALL")
            || m.eq_ignore_ascii_case("VPMOVMSKB")
            || m.eq_ignore_ascii_case("PMOVMSKB")
            || ram_ops.iter().any(|p| {
                p.op == PcodeOp::CallOther
                    || p.output
                        .is_some_and(|v| v.size >= 16 || is_vec_reg_vn(isa, v))
                    || p.inputs
                        .iter()
                        .any(|&v| v.size >= 16 || is_vec_reg_vn(isa, v))
            })
    } else {
        matches!(
            m,
            "fmov"
                | "ldr"
                | "ldur"
                | "str"
                | "stur"
                | "ldp"
                | "stp"
                | "ld1"
                | "ld4"
                | "st4"
                | "cmeq"
                | "shrn"
                | "uxtl"
                | "uxtl2"
                | "sxtl"
                | "sxtl2"
                | "shll"
                | "shll2"
                | "uzp1"
                | "uzp2"
                | "zip1"
                | "zip2"
                | "trn1"
                | "trn2"
                | "and"
                | "orr"
                | "eor"
                | "add"
                | "sub"
                | "shl"
                | "ushr"
                | "sshr"
        ) || (ram_ops.len() <= 3 && ram_ops[0].op == PcodeOp::CallOther)
    };
    if !quick_hit {
        return None;
    }
    let Some(mut uniq_end) = pack_unique_offsets_into(ram_ops, isa, ranges, comps) else {
        return Some((
            OptInstKind::Bailout {
                reason: "unique scratch overflow",
            },
            0,
            0,
        ));
    };
    let mut min_regs = 0usize;
    let ctx = WholeFpCtx {
        isa,
        comps,
        addr_mask,
        policy,
    };
    let res = if is_x86 {
        try_lower_x86_vec_int_inst(dec, ram_ops, ctx, &mut min_regs, &mut uniq_end)?
    } else {
        super::a64_neon_int::try_lower_a64_neon_int(
            dec,
            ram_ops,
            ctx,
            &mut min_regs,
            &mut uniq_end,
        )?
    };
    let mut ops = match res {
        Ok(v) => v,
        Err(reason) => return Some((OptInstKind::Bailout { reason }, 0, 0)),
    };
    if opts.enable_const_fold {
        fold_unique_constants(&mut ops, false);
    }
    let (store_count, has_mem_after_store, may_fault_any) =
        rescan_coalesced_ops(&ops, policy.strict_fp);
    if store_count > 1 || has_mem_after_store {
        return Some((
            OptInstKind::Bailout {
                reason: "unsupported multi-store vec int",
            },
            0,
            0,
        ));
    }
    let undo_slots = match collect_undo_slots(&ops, false, &mut min_regs) {
        Ok(u) => u,
        Err(reason) => return Some((OptInstKind::Bailout { reason }, 0, 0)),
    };
    Some((
        OptInstKind::Ops {
            ops,
            undo_slots,
            has_store: store_count > 0,
            may_fault: may_fault_any,
        },
        min_regs,
        uniq_end,
    ))
}

fn try_lower_x86_vec_int_inst(
    dec: &DecodedInst,
    raw_ops: &[PcodeInst],
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let m = dec.mnemonic.as_str();
    if m.eq_ignore_ascii_case("VZEROUPPER") {
        return try_lower_vzero(raw_ops, ctx.isa, min_regs, true);
    }
    if m.eq_ignore_ascii_case("VZEROALL") {
        return try_lower_vzero(raw_ops, ctx.isa, min_regs, false);
    }
    if (m.eq_ignore_ascii_case("VPMOVMSKB") || m.eq_ignore_ascii_case("PMOVMSKB"))
        && let Some(res) = try_lower_pcode_pmovmskb(raw_ops, ctx, min_regs)
    {
        return Some(res);
    }
    if raw_ops.iter().any(|p| p.op == PcodeOp::CallOther)
        && let Some(res) = try_lower_x86_int_callother(raw_ops, ctx, min_regs, uniq_end)
    {
        return Some(res);
    }
    if let Some(res) = try_lower_x86_pcode_extra(dec, raw_ops, ctx, min_regs, uniq_end) {
        return Some(res);
    }
    if ((m.len() >= 10 && m[..10].eq_ignore_ascii_case("VPBROADCAS"))
        || (m.len() >= 10 && m[..10].eq_ignore_ascii_case("VBROADCAST")))
        && let Some(res) = try_lower_pcode_broadcast(raw_ops, ctx, min_regs, uniq_end)
    {
        return Some(res);
    }
    if is_vec_move_mnemonic(m)
        && let Some(res) = try_lower_pcode_vec_move(raw_ops, ctx, min_regs, uniq_end)
    {
        return Some(res);
    }
    if (m.eq_ignore_ascii_case("VMOVD")
        || m.eq_ignore_ascii_case("VMOVQ")
        || m.eq_ignore_ascii_case("MOVD")
        || m.eq_ignore_ascii_case("MOVQ"))
        && let Some(res) = try_lower_pcode_mov_dq(raw_ops, ctx, min_regs, uniq_end)
    {
        return Some(res);
    }
    if let Some(res) = try_lower_pcode_vec_bitwise(raw_ops, ctx, min_regs, uniq_end) {
        return Some(res);
    }
    try_lower_pcode_lane_add_sub(raw_ops, ctx, min_regs, uniq_end)
}

fn is_vec_move_mnemonic(m: &str) -> bool {
    let u = m
        .strip_prefix('V')
        .or_else(|| m.strip_prefix('v'))
        .unwrap_or(m);
    u.eq_ignore_ascii_case("MOVDQU")
        || u.eq_ignore_ascii_case("MOVDQA")
        || u.eq_ignore_ascii_case("MOVAPS")
        || u.eq_ignore_ascii_case("MOVAPD")
        || u.eq_ignore_ascii_case("MOVUPS")
        || u.eq_ignore_ascii_case("MOVUPD")
        || u.eq_ignore_ascii_case("MOVNTDQ")
        || u.eq_ignore_ascii_case("MOVNTPS")
        || u.eq_ignore_ascii_case("MOVNTPD")
        || u.eq_ignore_ascii_case("MOVNTDQA")
        || u.eq_ignore_ascii_case("LDDQU")
}

fn vec_bank_geom(isa: &IsaInfo) -> Option<(u32, u16, u8, u8)> {
    let xmm0 = isa.registers.varnode_by_name("XMM0")?;
    let stride = isa
        .registers
        .varnode_by_name("XMM1")
        .map_or(16u64, |x1| x1.offset.saturating_sub(xmm0.offset).max(16));
    let full = full_vec_reg_size(isa);
    if full < 16 || full % 16 != 0 || full > 64 {
        return None;
    }
    let count: u8 = if isa.arch == ArchId::X86_64 { 16 } else { 8 };
    let Ok(base) = u32::try_from(xmm0.offset) else {
        return None;
    };
    let Ok(stride_u16) = u16::try_from(stride) else {
        return None;
    };
    (u32::from(stride_u16) >= full).then_some((base, stride_u16, count, full as u8))
}

fn try_lower_vzero(
    raw_ops: &[PcodeInst],
    isa: &IsaInfo,
    min_regs: &mut usize,
    keep_xmm: bool,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let (base, stride, count, full) = vec_bank_geom(isa)?;
    let start_off: u8 = if keep_xmm { 16 } else { 0 };
    if start_off >= full {
        return Some(Ok(Vec::new()));
    }
    let bank_end = u64::from(base) + u64::from(count) * u64::from(stride);
    let ok = raw_ops.iter().all(|p| {
        p.op == PcodeOp::Copy
            && matches!(
                (p.output, p.inputs.first()),
                (Some(out), Some(&inp))
                    if out.space == isa.register_space
                        && out.offset >= u64::from(base)
                        && out.offset.saturating_add(u64::from(out.size)) <= bank_end
                        && is_const_space(isa, inp)
                        && inp.offset == 0
            )
    });
    if !ok {
        return None;
    }
    let end_bytes =
        (base as usize) + usize::from(count - 1) * usize::from(stride) + usize::from(full);
    *min_regs = (*min_regs).max(end_bytes);
    Some(Ok(vec![mk_vi(
        VecIntKind::ZeroBank {
            base,
            stride,
            count,
            start_off,
            end_off: full,
        },
        VecIntDest::None,
        VecLoc::Reg(base),
        None,
        None,
    )]))
}

pub(super) fn lower_x86_vec_prefix(
    prefix: &[PcodeInst],
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    _uniq_end: &mut usize,
    ops: &mut Vec<OptOp>,
) -> Result<(), &'static str> {
    let lctx = InstLowerCtx {
        op_count: prefix.len().max(1),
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
    for (idx, p) in prefix.iter().enumerate() {
        if matches!(
            p.op,
            PcodeOp::Branch
                | PcodeOp::CBranch
                | PcodeOp::BranchInd
                | PcodeOp::Call
                | PcodeOp::CallInd
                | PcodeOp::Return
                | PcodeOp::Store
                | PcodeOp::CallOther
        ) {
            return Err("unsupported prefix op in x86 AVX int instruction");
        }
        if p.op == PcodeOp::Load
            && let Some(out) = p.output
            && matches!(out.size, 16 | 32)
            && p.target_space == Some(ctx.isa.default_space)
            && p.inputs.len() >= 2
        {
            let addr = map_operand(p.inputs[1], ctx.isa, ctx.comps, min_regs)?;
            let lo = map_vec_loc(out, 0, ctx.isa, ctx.comps, min_regs)?;
            let hi = (out.size == 32)
                .then(|| map_vec_loc(out, 16, ctx.isa, ctx.comps, min_regs))
                .transpose()?;
            ops.push(OptOp::VecMem {
                is_store: false,
                addr,
                lo,
                hi,
            });
            continue;
        }
        if p.op == PcodeOp::Copy
            && let (Some(out), Some(&src)) = (p.output, p.inputs.first())
            && matches!(out.size, 16 | 32)
            && src.size == out.size
        {
            emit_vec_copy(ops, out, src, out.size, ctx, min_regs)?;
            continue;
        }
        if p.op == PcodeOp::IntZExt
            && let (Some(out), Some(&src)) = (p.output, p.inputs.first())
            && out.space == ctx.isa.unique_space
            && out.size == 16
            && matches!(src.size, 1 | 2 | 4 | 8)
        {
            let elem = size_to_elem(src.size).ok_or("zext elem")?;
            let dst = map_vec_loc(out, 0, ctx.isa, ctx.comps, min_regs)?;
            let sc = map_operand(src, ctx.isa, ctx.comps, min_regs)?;
            ops.push(mk_vi(
                VecIntKind::ScalarToVecZero(elem),
                VecIntDest::Vec(dst),
                dst,
                None,
                Some(sc),
            ));
            continue;
        }
        if p.op == PcodeOp::Copy
            && let (Some(out), Some(&src)) = (p.output, p.inputs.first())
            && matches!(src.size, 1 | 2 | 4 | 8)
            && out.size == src.size
            && is_vec_reg_vn(ctx.isa, src)
        {
            let elem = size_to_elem(src.size).ok_or("extract elem")?;
            let dst = map_dest(out, ctx.isa, ctx.comps, min_regs)?;
            let src_off = u32::try_from(src.offset).map_err(|_e| "vec off")?;
            *min_regs = (*min_regs).max((src_off as usize).saturating_add(16));
            ops.push(mk_vi(
                VecIntKind::ExtractLane { elem, idx: 0 },
                VecIntDest::Scalar(dst),
                VecLoc::Reg(src_off),
                None,
                None,
            ));
            continue;
        }
        ops.push(lower_one_op(&lctx, idx, p, min_regs)?);
    }
    Ok(())
}

#[inline]
pub(super) const fn size_to_elem(sz: u32) -> Option<VecIntElem> {
    match sz {
        1 => Some(VecIntElem::B1),
        2 => Some(VecIntElem::B2),
        4 => Some(VecIntElem::B4),
        8 => Some(VecIntElem::B8),
        _ => None,
    }
}

pub(super) fn emit_vec_copy(
    ops: &mut Vec<OptOp>,
    dst: Varnode,
    src: Varnode,
    bytes: u32,
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
) -> Result<(), &'static str> {
    for ch in 0..(bytes / 16) {
        let d = map_vec_loc(dst, ch * 16, ctx.isa, ctx.comps, min_regs)?;
        let s = map_vec_loc(src, ch * 16, ctx.isa, ctx.comps, min_regs)?;
        if d != s {
            ops.push(mk_vcopy(d, s));
        }
    }
    Ok(())
}

pub(super) fn emit_vec_zero(ops: &mut Vec<OptOp>, dst: VecLoc) {
    ops.push(OptOp::VecFloat {
        kind: VecFloatKind::Zero,
        shape: VecFpShape::F64x2,
        flavor: FpArchFlavor::X86,
        dst,
        a: dst,
        b: None,
        c: None,
    });
}

fn strip_zmm_zext<'a>(
    raw_ops: &'a [PcodeInst],
    isa: &IsaInfo,
) -> (&'a [PcodeInst], Option<(Varnode, Varnode)>) {
    if let Some(last) = raw_ops.last()
        && last.op == PcodeOp::IntZExt
        && let (Some(zmm), Some(&inp)) = (last.output, last.inputs.first())
        && is_vec_reg_vn(isa, zmm)
        && zmm.size >= 32
        && matches!(inp.size, 16 | 32)
    {
        return (&raw_ops[..raw_ops.len() - 1], Some((zmm, inp)));
    }
    (raw_ops, None)
}

pub(super) fn emit_vex_tail(
    ops: &mut Vec<OptOp>,
    dst_vn: Varnode,
    zmm_tail: Option<(Varnode, Varnode)>,
    force_vex_zero: bool,
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
) -> Result<(), &'static str> {
    if let Some((zmm, _)) = zmm_tail {
        let zmm_off = u32::try_from(zmm.offset).map_err(|_e| "zmm off")?;
        emit_zero_vec_tail(
            ops,
            zmm_off,
            dst_vn.size,
            zmm.size,
            FpArchFlavor::X86,
            min_regs,
        )?;
    } else if force_vex_zero && is_vec_reg_vn(ctx.isa, dst_vn) && matches!(dst_vn.size, 16 | 32) {
        let full = full_vec_reg_size(ctx.isa);
        if dst_vn.size < full {
            let reg_off = u32::try_from(dst_vn.offset).map_err(|_e| "vex tail off")?;
            emit_zero_vec_tail(ops, reg_off, dst_vn.size, full, FpArchFlavor::X86, min_regs)?;
        }
    }
    Ok(())
}

pub(super) fn map_scalar_gpr_dest(
    vn: Varnode,
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    min_regs: &mut usize,
) -> Result<OptDest, &'static str> {
    if gpr32_upper_offset(isa, vn).is_some() {
        let full = Varnode {
            space: vn.space,
            offset: vn.offset,
            size: 8,
        };
        return map_dest(full, isa, comps, min_regs);
    }
    map_dest(vn, isa, comps, min_regs)
}

fn try_lower_pcode_pmovmskb(
    raw_ops: &[PcodeInst],
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    if raw_ops.len() < 30 {
        return None;
    }
    let src_vec = raw_ops.iter().find_map(|p| {
        (p.op == PcodeOp::IntRight)
            .then(|| p.inputs.first().copied())
            .flatten()
            .filter(|v| is_vec_reg_vn(ctx.isa, *v) && matches!(v.size, 16 | 32))
    })?;
    let mut right_cnt = 0u32;
    for p in raw_ops {
        if p.op == PcodeOp::IntRight
            && p.inputs.len() == 2
            && p.inputs[0] == src_vec
            && is_const_space(ctx.isa, p.inputs[1])
            && p.inputs[1].offset == u64::from(7 + 8 * right_cnt)
        {
            right_cnt += 1;
        }
    }
    if right_cnt != src_vec.size {
        return None;
    }
    let last = raw_ops.last()?;
    let dst_vn = match last.op {
        PcodeOp::IntZExt => last
            .output
            .filter(|o| o.space == ctx.isa.register_space && o.size == 8)?,
        PcodeOp::Copy => last
            .output
            .filter(|o| o.space == ctx.isa.register_space && matches!(o.size, 4 | 8))?,
        _ => return None,
    };
    Some((|| {
        let lo = map_vec_loc(src_vec, 0, ctx.isa, ctx.comps, min_regs)?;
        let hi = (src_vec.size == 32)
            .then(|| map_vec_loc(src_vec, 16, ctx.isa, ctx.comps, min_regs))
            .transpose()?;
        let dst = map_scalar_gpr_dest(dst_vn, ctx.isa, ctx.comps, min_regs)?;
        Ok(vec![mk_vi(
            VecIntKind::MovMsk(VecIntElem::B1),
            VecIntDest::Scalar(dst),
            lo,
            hi,
            None,
        )])
    })())
}

fn try_lower_pcode_broadcast(
    raw_ops: &[PcodeInst],
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let (body, Some((zmm, z_inp))) = strip_zmm_zext(raw_ops, ctx.isa) else {
        return None;
    };
    let active = z_inp.size;
    let elem_sz = body.last()?.output?.size;
    if !matches!(elem_sz, 1 | 2 | 4 | 8 | 16) || active % elem_sz != 0 {
        return None;
    }
    let lanes = (active / elem_sz) as usize;
    if body.len() < lanes {
        return None;
    }
    let copies_start = body.len() - lanes;
    let first_src = *body[copies_start].inputs.first()?;
    for (i, p) in body[copies_start..].iter().enumerate() {
        let out = p.output?;
        let inp = *p.inputs.first()?;
        if p.op != PcodeOp::Copy
            || out.space != z_inp.space
            || out.offset != z_inp.offset + (i as u64) * u64::from(elem_sz)
            || out.size != elem_sz
            || inp != first_src
        {
            return None;
        }
    }
    let (prefix_end, real_src) = if copies_start > 0
        && body[copies_start - 1].op == PcodeOp::Copy
        && body[copies_start - 1].output == Some(first_src)
        && let Some(&s) = body[copies_start - 1].inputs.first()
        && s.size == elem_sz
    {
        (copies_start - 1, s)
    } else {
        (copies_start, first_src)
    };
    Some((|| {
        let mut ops = Vec::with_capacity(prefix_end + 6);
        lower_x86_vec_prefix(&body[..prefix_end], ctx, min_regs, uniq_end, &mut ops)?;
        let zmm_off = u32::try_from(zmm.offset).map_err(|_e| "bcast zmm off")?;
        if elem_sz == 16 {
            let s_loc = map_vec_loc(real_src, 0, ctx.isa, ctx.comps, min_regs)?;
            for ch in 0..(active / 16) {
                let d_loc = map_vec_loc(zmm, ch * 16, ctx.isa, ctx.comps, min_regs)?;
                if d_loc != s_loc {
                    ops.push(mk_vcopy(d_loc, s_loc));
                }
            }
        } else {
            let elem = size_to_elem(elem_sz).ok_or("bcast elem")?;
            let (a_loc, sc_opt) = if is_vec_reg_vn(ctx.isa, real_src) {
                let off = u32::try_from(real_src.offset).map_err(|_e| "bcast reg off")?;
                *min_regs = (*min_regs).max((off as usize).saturating_add(16));
                (VecLoc::Reg(off), None)
            } else {
                (
                    VecLoc::Reg(zmm_off),
                    Some(map_operand(real_src, ctx.isa, ctx.comps, min_regs)?),
                )
            };
            let d0 = map_vec_loc(zmm, 0, ctx.isa, ctx.comps, min_regs)?;
            ops.push(mk_vi(
                VecIntKind::Splat(elem),
                VecIntDest::Vec(d0),
                a_loc,
                None,
                sc_opt,
            ));
            if active == 32 {
                let d1 = map_vec_loc(zmm, 16, ctx.isa, ctx.comps, min_regs)?;
                ops.push(mk_vcopy(d1, d0));
            }
        }
        emit_zero_vec_tail(
            &mut ops,
            zmm_off,
            active,
            zmm.size,
            FpArchFlavor::X86,
            min_regs,
        )?;
        Ok(ops)
    })())
}

fn try_lower_pcode_vec_move(
    raw_ops: &[PcodeInst],
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    // Store: `[prefix] ; [Copy(u, src)] ; Store(ram, addr, val:16|32)`.
    if let Some(last) = raw_ops.last()
        && last.op == PcodeOp::Store
        && last.target_space == Some(ctx.isa.default_space)
        && last.inputs.len() >= 3
        && matches!(last.inputs[2].size, 16 | 32)
    {
        let (addr_vn, val_vn) = (last.inputs[1], last.inputs[2]);
        let (prefix_end, src_vn) = if raw_ops.len() >= 2
            && raw_ops[raw_ops.len() - 2].op == PcodeOp::Copy
            && raw_ops[raw_ops.len() - 2].output == Some(val_vn)
            && let Some(&s) = raw_ops[raw_ops.len() - 2].inputs.first()
            && s.size == val_vn.size
            && is_vec_reg_vn(ctx.isa, s)
        {
            (raw_ops.len() - 2, s)
        } else if is_vec_reg_vn(ctx.isa, val_vn) {
            (raw_ops.len() - 1, val_vn)
        } else {
            return None;
        };
        return Some((|| {
            let mut ops = Vec::with_capacity(prefix_end + 2);
            lower_x86_vec_prefix(&raw_ops[..prefix_end], ctx, min_regs, uniq_end, &mut ops)?;
            let addr = map_operand(addr_vn, ctx.isa, ctx.comps, min_regs)?;
            let lo = map_vec_loc(src_vn, 0, ctx.isa, ctx.comps, min_regs)?;
            let hi = (src_vn.size == 32)
                .then(|| map_vec_loc(src_vn, 16, ctx.isa, ctx.comps, min_regs))
                .transpose()?;
            ops.push(OptOp::VecMem {
                is_store: true,
                addr,
                lo,
                hi,
            });
            Ok(ops)
        })());
    }

    let (body, zmm_tail) = strip_zmm_zext(raw_ops, ctx.isa);
    let resolve_dst = |out: Varnode| match zmm_tail {
        Some((zmm, z_inp)) if z_inp == out => Some(Varnode {
            space: zmm.space,
            offset: zmm.offset,
            size: out.size,
        }),
        None if is_vec_reg_vn(ctx.isa, out) => Some(out),
        _ => None,
    };

    // Pure reg-reg `IntZExt(ZMM, src)` with empty body.
    if body.is_empty()
        && let Some((zmm, z_inp)) = zmm_tail
        && is_vec_reg_vn(ctx.isa, z_inp)
    {
        let dst_vn = Varnode {
            space: zmm.space,
            offset: zmm.offset,
            size: z_inp.size,
        };
        return Some((|| {
            let mut ops = Vec::with_capacity(6);
            emit_vec_copy(&mut ops, dst_vn, z_inp, z_inp.size, ctx, min_regs)?;
            let zmm_off = u32::try_from(zmm.offset).map_err(|_e| "mov zmm off")?;
            emit_zero_vec_tail(
                &mut ops,
                zmm_off,
                z_inp.size,
                zmm.size,
                FpArchFlavor::X86,
                min_regs,
            )?;
            Ok(ops)
        })());
    }

    let last = body.last()?;
    // Load: `[prefix] ; Load(u_or_dst:16|32) ; [Copy(dst, u)] ; [IntZExt]`.
    let ld_match = if last.op == PcodeOp::Load
        && last.target_space == Some(ctx.isa.default_space)
        && last.inputs.len() >= 2
        && let Some(out) = last.output
        && matches!(out.size, 16 | 32)
    {
        resolve_dst(out).map(|t| (body.len() - 1, t, out.size))
    } else if last.op == PcodeOp::Copy
        && body.len() >= 2
        && let (Some(out), Some(&inp)) = (last.output, last.inputs.first())
        && matches!(out.size, 16 | 32)
        && inp.size == out.size
        && body[body.len() - 2].op == PcodeOp::Load
        && body[body.len() - 2].target_space == Some(ctx.isa.default_space)
        && body[body.len() - 2].output == Some(inp)
    {
        resolve_dst(out).map(|t| (body.len() - 2, t, out.size))
    } else {
        None
    };
    if let Some((ld_idx, dst_vn, bytes)) = ld_match {
        let addr_vn = body[ld_idx].inputs[1];
        return Some((|| {
            let mut ops = Vec::with_capacity(ld_idx + 6);
            lower_x86_vec_prefix(&body[..ld_idx], ctx, min_regs, uniq_end, &mut ops)?;
            let addr = map_operand(addr_vn, ctx.isa, ctx.comps, min_regs)?;
            let lo = map_vec_loc(dst_vn, 0, ctx.isa, ctx.comps, min_regs)?;
            let hi = (bytes == 32)
                .then(|| map_vec_loc(dst_vn, 16, ctx.isa, ctx.comps, min_regs))
                .transpose()?;
            ops.push(OptOp::VecMem {
                is_store: false,
                addr,
                lo,
                hi,
            });
            if let Some((zmm, _)) = zmm_tail {
                let zmm_off = u32::try_from(zmm.offset).map_err(|_e| "ld zmm off")?;
                emit_zero_vec_tail(
                    &mut ops,
                    zmm_off,
                    bytes,
                    zmm.size,
                    FpArchFlavor::X86,
                    min_regs,
                )?;
            }
            Ok(ops)
        })());
    }

    // Reg-reg Copy: `[prefix] ; Copy(dst, src:16|32) ; [IntZExt]`.
    if last.op == PcodeOp::Copy
        && let (Some(out), Some(&src)) = (last.output, last.inputs.first())
        && matches!(out.size, 16 | 32)
        && src.size == out.size
        && is_vec_reg_vn(ctx.isa, src)
        && let Some(dst_vn) = resolve_dst(out)
    {
        return Some((|| {
            let mut ops = Vec::with_capacity(body.len() + 5);
            lower_x86_vec_prefix(&body[..body.len() - 1], ctx, min_regs, uniq_end, &mut ops)?;
            emit_vec_copy(&mut ops, dst_vn, src, out.size, ctx, min_regs)?;
            if let Some((zmm, _)) = zmm_tail {
                let zmm_off = u32::try_from(zmm.offset).map_err(|_e| "mov zmm off")?;
                emit_zero_vec_tail(
                    &mut ops,
                    zmm_off,
                    out.size,
                    zmm.size,
                    FpArchFlavor::X86,
                    min_regs,
                )?;
            }
            Ok(ops)
        })());
    }
    None
}

fn try_lower_pcode_mov_dq(
    raw_ops: &[PcodeInst],
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let last = raw_ops.last()?;
    // Scalar/mem -> XMM/ZMM.
    if last.op == PcodeOp::IntZExt
        && let (Some(dst_v), Some(&inp)) = (last.output, last.inputs.first())
        && is_vec_reg_vn(ctx.isa, dst_v)
        && dst_v.size >= 16
    {
        let (prefix_end, scalar_src) = if matches!(inp.size, 4 | 8) {
            if raw_ops.len() >= 2
                && raw_ops[raw_ops.len() - 2].op == PcodeOp::IntZExt
                && let (Some(u16), Some(&orig_s)) = (
                    raw_ops[raw_ops.len() - 2].output,
                    raw_ops[raw_ops.len() - 2].inputs.first(),
                )
                && u16.space == inp.space
                && u16.offset == inp.offset
                && u16.size == 16
                && orig_s.size == inp.size
            {
                (raw_ops.len() - 2, orig_s)
            } else {
                (raw_ops.len() - 1, inp)
            }
        } else if inp.size == 16
            && raw_ops.len() >= 2
            && raw_ops[raw_ops.len() - 2].op == PcodeOp::IntZExt
            && raw_ops[raw_ops.len() - 2].output == Some(inp)
            && let Some(&orig_s) = raw_ops[raw_ops.len() - 2].inputs.first()
            && matches!(orig_s.size, 4 | 8)
        {
            (raw_ops.len() - 2, orig_s)
        } else {
            return None;
        };
        let elem = size_to_elem(scalar_src.size)?;
        return Some((|| {
            let mut ops = Vec::with_capacity(prefix_end + 6);
            lower_x86_vec_prefix(&raw_ops[..prefix_end], ctx, min_regs, uniq_end, &mut ops)?;
            let sc = if is_vec_reg_vn(ctx.isa, scalar_src) {
                let s_off = u32::try_from(scalar_src.offset).map_err(|_e| "movq src off")?;
                *min_regs = (*min_regs).max((s_off as usize).saturating_add(16));
                let tmp = alloc_u(uniq_end, scalar_src.size as u8)?;
                ops.push(mk_vi(
                    VecIntKind::ExtractLane { elem, idx: 0 },
                    VecIntDest::Scalar(tmp),
                    VecLoc::Reg(s_off),
                    None,
                    None,
                ));
                tmp.as_operand()
            } else {
                map_operand(scalar_src, ctx.isa, ctx.comps, min_regs)?
            };
            let d0 = map_vec_loc(dst_v, 0, ctx.isa, ctx.comps, min_regs)?;
            ops.push(mk_vi(
                VecIntKind::ScalarToVecZero(elem),
                VecIntDest::Vec(d0),
                d0,
                None,
                Some(sc),
            ));
            if dst_v.size > 16 {
                let z_off = u32::try_from(dst_v.offset).map_err(|_e| "movdq zmm off")?;
                emit_zero_vec_tail(&mut ops, z_off, 16, dst_v.size, FpArchFlavor::X86, min_regs)?;
            }
            Ok(ops)
        })());
    }

    // XMM -> RAM store.
    if last.op == PcodeOp::Store
        && last.target_space == Some(ctx.isa.default_space)
        && last.inputs.len() >= 3
        && matches!(last.inputs[2].size, 4 | 8)
    {
        let (addr_vn, val_vn) = (last.inputs[1], last.inputs[2]);
        let (prefix_end, src_xmm) = if raw_ops.len() >= 2
            && raw_ops[raw_ops.len() - 2].op == PcodeOp::Copy
            && raw_ops[raw_ops.len() - 2].output == Some(val_vn)
            && let Some(&s) = raw_ops[raw_ops.len() - 2].inputs.first()
            && s.size == val_vn.size
            && is_vec_reg_vn(ctx.isa, s)
        {
            (raw_ops.len() - 2, s)
        } else if is_vec_reg_vn(ctx.isa, val_vn) {
            (raw_ops.len() - 1, val_vn)
        } else {
            return None;
        };
        let elem = size_to_elem(src_xmm.size)?;
        return Some((|| {
            let mut ops = Vec::with_capacity(prefix_end + 3);
            lower_x86_vec_prefix(&raw_ops[..prefix_end], ctx, min_regs, uniq_end, &mut ops)?;
            let addr = map_operand(addr_vn, ctx.isa, ctx.comps, min_regs)?;
            let src_off = u32::try_from(src_xmm.offset).map_err(|_e| "movq st off")?;
            *min_regs = (*min_regs).max((src_off as usize).saturating_add(16));
            let tmp = alloc_u(uniq_end, src_xmm.size as u8)?;
            ops.push(mk_vi(
                VecIntKind::ExtractLane { elem, idx: 0 },
                VecIntDest::Scalar(tmp),
                VecLoc::Reg(src_off),
                None,
                None,
            ));
            ops.push(OptOp::StoreRam {
                addr,
                val: tmp.as_operand(),
            });
            Ok(ops)
        })());
    }

    // XMM -> GPR.
    let dst_vn = if last.op == PcodeOp::IntZExt
        && raw_ops.len() == 2
        && raw_ops[0].op == PcodeOp::Copy
        && raw_ops[0].output == last.inputs.first().copied()
        && let Some(out64) = last.output
        && out64.space == ctx.isa.register_space
        && out64.size == 8
    {
        out64
    } else if raw_ops.len() == 1
        && last.op == PcodeOp::Copy
        && let Some(out) = last.output
        && out.space == ctx.isa.register_space
        && matches!(out.size, 4 | 8)
    {
        out
    } else {
        return None;
    };
    let src_xmm = *raw_ops[0].inputs.first()?;
    if !is_vec_reg_vn(ctx.isa, src_xmm) || !matches!(src_xmm.size, 4 | 8) {
        return None;
    }
    let elem = size_to_elem(src_xmm.size)?;
    Some((|| {
        let src_off = u32::try_from(src_xmm.offset).map_err(|_e| "movdq reg off")?;
        *min_regs = (*min_regs).max((src_off as usize).saturating_add(16));
        let dst = map_scalar_gpr_dest(dst_vn, ctx.isa, ctx.comps, min_regs)?;
        Ok(vec![mk_vi(
            VecIntKind::ExtractLane { elem, idx: 0 },
            VecIntDest::Scalar(dst),
            VecLoc::Reg(src_off),
            None,
            None,
        )])
    })())
}

fn try_lower_pcode_vec_bitwise(
    raw_ops: &[PcodeInst],
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let (body, zmm_tail) = strip_zmm_zext(raw_ops, ctx.isa);
    let last = body.last()?;
    let kind = match last.op {
        PcodeOp::IntXor => VecIntKind::Xor,
        PcodeOp::IntAnd => VecIntKind::And,
        PcodeOp::IntOr => VecIntKind::Or,
        _ => return None,
    };
    let out = last.output?;
    if !matches!(out.size, 16 | 32) || last.inputs.len() != 2 {
        return None;
    }
    let (a_vn, b_vn) = (last.inputs[0], last.inputs[1]);
    if a_vn.size != out.size || b_vn.size != out.size {
        return None;
    }
    let dst_vn = match zmm_tail {
        Some((zmm, z_inp)) if z_inp == out => Varnode {
            space: zmm.space,
            offset: zmm.offset,
            size: out.size,
        },
        None if is_vec_reg_vn(ctx.isa, out) => out,
        _ => return None,
    };
    Some((|| {
        let mut ops = Vec::with_capacity(body.len() + 5);
        lower_x86_vec_prefix(&body[..body.len() - 1], ctx, min_regs, uniq_end, &mut ops)?;
        let is_self_xor = kind == VecIntKind::Xor && a_vn == b_vn;
        for ch in 0..(out.size / 16) {
            let d = map_vec_loc(dst_vn, ch * 16, ctx.isa, ctx.comps, min_regs)?;
            if is_self_xor {
                emit_vec_zero(&mut ops, d);
            } else {
                let a = map_vec_loc(a_vn, ch * 16, ctx.isa, ctx.comps, min_regs)?;
                let b = map_vec_loc(b_vn, ch * 16, ctx.isa, ctx.comps, min_regs)?;
                ops.push(mk_vi_bin(kind, d, a, b));
            }
        }
        if let Some((zmm, _)) = zmm_tail {
            let z_off = u32::try_from(zmm.offset).map_err(|_e| "bit zmm off")?;
            emit_zero_vec_tail(
                &mut ops,
                z_off,
                out.size,
                zmm.size,
                FpArchFlavor::X86,
                min_regs,
            )?;
        }
        Ok(ops)
    })())
}

fn try_lower_pcode_lane_add_sub(
    raw_ops: &[PcodeInst],
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let (body, zmm_tail) = strip_zmm_zext(raw_ops, ctx.isa);
    let last = body.last()?;
    if !matches!(last.op, PcodeOp::IntAdd | PcodeOp::IntSub) {
        return None;
    }
    let lane_op = last.op;
    let elem_sz = last.output?.size;
    let elem = size_to_elem(elem_sz)?;
    let active = zmm_tail.map_or(16u32, |(_, zi)| zi.size);
    let lanes = (active / elem_sz) as usize;
    if lanes < 2 || body.len() < lanes {
        return None;
    }
    let start = body.len() - lanes;
    let (base_dst, base_a, base_b) = (
        body[start].output?,
        *body[start].inputs.first()?,
        *body[start].inputs.get(1)?,
    );
    for (i, p) in body[start..].iter().enumerate() {
        let delta = (i as u64) * u64::from(elem_sz);
        let d = p.output?;
        if p.op != lane_op
            || p.inputs.len() != 2
            || d.space != base_dst.space
            || d.offset != base_dst.offset + delta
            || d.size != elem_sz
            || p.inputs[0].space != base_a.space
            || p.inputs[0].offset != base_a.offset + delta
            || p.inputs[0].size != elem_sz
            || p.inputs[1].space != base_b.space
            || p.inputs[1].offset != base_b.offset + delta
            || p.inputs[1].size != elem_sz
        {
            return None;
        }
    }
    let dst_vn = match zmm_tail {
        Some((zmm, z_inp)) if z_inp.space == base_dst.space && z_inp.offset == base_dst.offset => {
            Varnode {
                space: zmm.space,
                offset: zmm.offset,
                size: active,
            }
        }
        None if is_vec_reg_vn(ctx.isa, base_dst) => Varnode {
            space: base_dst.space,
            offset: base_dst.offset,
            size: active,
        },
        _ => return None,
    };
    let prefix_end = if start > 0
        && body[start - 1].op == PcodeOp::Copy
        && let (Some(o), Some(&inp)) = (body[start - 1].output, body[start - 1].inputs.first())
        && o.space == base_dst.space
        && o.offset == base_dst.offset
        && o.size == active
        && is_const_space(ctx.isa, inp)
        && inp.offset == 0
    {
        start - 1
    } else {
        start
    };
    let mk_wide = |vn: Varnode| Varnode {
        space: vn.space,
        offset: vn.offset,
        size: active,
    };
    let kind = if lane_op == PcodeOp::IntAdd {
        VecIntKind::Add(elem)
    } else {
        VecIntKind::Sub(elem)
    };
    Some((|| {
        let mut ops = Vec::with_capacity(prefix_end + 6);
        lower_x86_vec_prefix(&body[..prefix_end], ctx, min_regs, uniq_end, &mut ops)?;
        for ch in 0..(active / 16) {
            let d = map_vec_loc(dst_vn, ch * 16, ctx.isa, ctx.comps, min_regs)?;
            let a = map_vec_loc(mk_wide(base_a), ch * 16, ctx.isa, ctx.comps, min_regs)?;
            let b = map_vec_loc(mk_wide(base_b), ch * 16, ctx.isa, ctx.comps, min_regs)?;
            ops.push(mk_vi_bin(kind, d, a, b));
        }
        if let Some((zmm, _)) = zmm_tail {
            let z_off = u32::try_from(zmm.offset).map_err(|_e| "add zmm off")?;
            emit_zero_vec_tail(
                &mut ops,
                z_off,
                active,
                zmm.size,
                FpArchFlavor::X86,
                min_regs,
            )?;
        }
        Ok(ops)
    })())
}
