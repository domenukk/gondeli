// SPDX-License-Identifier: MIT OR Apache-2.0
//! CallOther-based x86/x86-64 AVX/AVX2/SSE integer, bitwise, compare, min/max, shift, shuffle,
//! permute, blend, pack, widen, movmsk, extract/insert, and `vptest` pre-JIT lowering.

#![forbid(unsafe_code)]

use gndli_core::Varnode;
use gndli_sleigh::{IsaInfo, PcodeInst, PcodeOp, UserOpId};

use crate::pcode_opt::{OptDest, OptOp, VecIntDest, VecIntElem, VecIntKind, VecLoc, map_operand};

use super::fp_callother::{WholeFpCtx, alloc_vec_unique, map_vec_loc};
use super::is_const_space;
use super::simd_callother::alloc_u;
use super::x86_avx_extra::try_lower_ptest;
use super::x86_avx_int::{
    emit_vec_copy, emit_vec_zero, emit_vex_tail, lower_x86_vec_prefix, map_scalar_gpr_dest,
    mk_vcopy, mk_vi, mk_vi_bin, size_to_elem,
};
use super::x86_fp_lower::is_vec_reg_vn;

#[derive(Clone, Copy)]
struct CallOtherInfo<'a> {
    base_name: &'a str,
    prefix: &'a [PcodeInst],
    args: &'a [Varnode],
    out_vn: Varnode,
    tail: &'a [PcodeInst],
}

#[derive(Clone, Copy)]
struct VecBodyInfo<'a> {
    base_name: &'a str,
    is_vex: bool,
    prefix: &'a [PcodeInst],
    args: &'a [Varnode],
    dst_vn: Varnode,
    zmm_tail: Option<(Varnode, Varnode)>,
}

#[inline]
const fn mk_vi_u(kind: VecIntKind, dst: VecLoc, a: VecLoc) -> OptOp {
    mk_vi(kind, VecIntDest::Vec(dst), a, None, None)
}

#[inline]
pub(super) const fn mk_vi_sc(
    kind: VecIntKind,
    dst: OptDest,
    a: VecLoc,
    b: Option<VecLoc>,
) -> OptOp {
    mk_vi(kind, VecIntDest::Scalar(dst), a, b, None)
}

fn emit_vec_store_tail(
    prefix: &[PcodeInst],
    (addr_vn, src_vn, half_off, wide): (Varnode, Varnode, u32, bool),
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Result<Vec<OptOp>, &'static str> {
    let mut ops = Vec::with_capacity(prefix.len() + 2);
    lower_x86_vec_prefix(prefix, ctx, min_regs, uniq_end, &mut ops)?;
    let addr = map_operand(addr_vn, ctx.isa, ctx.comps, min_regs)?;
    let lo = map_vec_loc(src_vn, half_off, ctx.isa, ctx.comps, min_regs)?;
    let hi = wide
        .then(|| map_vec_loc(src_vn, half_off + 16, ctx.isa, ctx.comps, min_regs))
        .transpose()?;
    ops.push(OptOp::VecMem {
        is_store: true,
        addr,
        lo,
        hi,
    });
    Ok(ops)
}

fn userop_name<'a>(p: &PcodeInst, isa: &'a IsaInfo) -> Option<&'a str> {
    let uid = p
        .user_op
        .or_else(|| p.inputs.first().map(|v| UserOpId(v.offset as u32)))?;
    isa.user_op_name(uid)
}

pub(super) fn try_lower_x86_int_callother(
    raw_ops: &[PcodeInst],
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let co_idx = raw_ops.iter().position(|p| p.op == PcodeOp::CallOther)?;
    if raw_ops[co_idx + 1..]
        .iter()
        .any(|p| p.op == PcodeOp::CallOther)
    {
        return None;
    }
    let co = &raw_ops[co_idx];
    let name = userop_name(co, ctx.isa)?;
    let args = co.inputs.get(1..)?;
    let tail = &raw_ops[co_idx + 1..];
    let prefix = &raw_ops[..co_idx];

    if matches!(
        name,
        "ptest"
            | "vptest_avx"
            | "vptest_avx2"
            | "vtestps_avx"
            | "vtestps_avx2"
            | "vtestpd_avx"
            | "vtestpd_avx2"
    ) && co.output.is_none()
        && tail.is_empty()
    {
        let sign_elem = match name {
            "vtestps_avx" | "vtestps_avx2" => Some(VecIntElem::B4),
            "vtestpd_avx" | "vtestpd_avx2" => Some(VecIntElem::B8),
            _ => None,
        };
        return try_lower_ptest(prefix, args, sign_elem, ctx, min_regs, uniq_end);
    }

    let out_vn = co.output?;
    let is_vex = name.ends_with("_avx") || name.ends_with("_avx2");
    let stem = if name.starts_with('v') && is_vex {
        name.strip_suffix("_avx2")
            .or_else(|| name.strip_suffix("_avx"))
            .unwrap_or(name)
    } else {
        name
    };
    let base_name = if is_vex {
        stem.strip_prefix('v').unwrap_or(stem)
    } else {
        name
    };

    let is_ram_store_tail = tail.len() == 1
        && tail[0].op == PcodeOp::Store
        && tail[0].target_space == Some(ctx.isa.default_space)
        && tail[0].inputs.len() >= 3
        && tail[0].inputs[2] == out_vn;
    if is_ram_store_tail {
        let addr_vn = tail[0].inputs[1];
        if matches!(base_name, "movntdq" | "movntps" | "movntpd")
            && matches!(out_vn.size, 16 | 32)
            && let Some(&src_vn) = args.first()
            && src_vn.size == out_vn.size
        {
            return Some(emit_vec_store_tail(
                prefix,
                (addr_vn, src_vn, 0, src_vn.size == 32),
                ctx,
                min_regs,
                uniq_end,
            ));
        }
        if matches!(base_name, "extracti128" | "extractf128")
            && out_vn.size == 16
            && args.len() >= 2
            && args[0].size == 32
            && is_const_space(ctx.isa, args[1])
        {
            let half_off = if (args[1].offset & 1) == 0 { 0 } else { 16 };
            return Some(emit_vec_store_tail(
                prefix,
                (addr_vn, args[0], half_off, false),
                ctx,
                min_regs,
                uniq_end,
            ));
        }
    }

    let co_info = CallOtherInfo {
        base_name,
        prefix,
        args,
        out_vn,
        tail,
    };
    if let Some(res) = try_lower_callother_to_scalar(co_info, ctx, min_regs, uniq_end) {
        return Some(res);
    }

    let zmm_tail = match tail {
        [] => None,
        [z] if z.op == PcodeOp::IntZExt
            && z.inputs.first() == Some(&out_vn)
            && z.output
                .is_some_and(|o| is_vec_reg_vn(ctx.isa, o) && o.size >= 32) =>
        {
            Some((z.output?, out_vn))
        }
        _ => return None,
    };
    if !matches!(out_vn.size, 16 | 32) {
        return None;
    }
    let dst_vn = match zmm_tail {
        Some((zmm, _)) => Varnode {
            space: zmm.space,
            offset: zmm.offset,
            size: out_vn.size,
        },
        None => out_vn,
    };
    try_lower_callother_vec_body(
        VecBodyInfo {
            base_name,
            is_vex,
            prefix,
            args,
            dst_vn,
            zmm_tail,
        },
        ctx,
        min_regs,
        uniq_end,
    )
}

fn try_lower_callother_to_scalar(
    info: CallOtherInfo<'_>,
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let CallOtherInfo {
        base_name,
        prefix,
        args,
        out_vn,
        tail,
    } = info;
    let movmsk_elem = match base_name {
        "pmovmskb" => Some(VecIntElem::B1),
        "movmskps" => Some(VecIntElem::B4),
        "movmskpd" => Some(VecIntElem::B8),
        _ => None,
    };
    if let Some(elem) = movmsk_elem {
        let &src = args.first()?;
        if !matches!(src.size, 16 | 32) {
            return None;
        }
        let dst_vn = resolve_scalar_tail(out_vn, tail, ctx.isa)?;
        return Some((|| {
            let mut ops = Vec::with_capacity(prefix.len() + 2);
            lower_x86_vec_prefix(prefix, ctx, min_regs, uniq_end, &mut ops)?;
            let lo = map_vec_loc(src, 0, ctx.isa, ctx.comps, min_regs)?;
            let hi = (src.size == 32)
                .then(|| map_vec_loc(src, 16, ctx.isa, ctx.comps, min_regs))
                .transpose()?;
            let dst = map_scalar_gpr_dest(dst_vn, ctx.isa, ctx.comps, min_regs)?;
            ops.push(mk_vi_sc(VecIntKind::MovMsk(elem), dst, lo, hi));
            Ok(ops)
        })());
    }

    let extr_elem = match base_name {
        "pextrb" => Some(VecIntElem::B1),
        "pextrw" => Some(VecIntElem::B2),
        "pextrd" | "extractps" => Some(VecIntElem::B4),
        "pextrq" => Some(VecIntElem::B8),
        _ => None,
    };
    if let Some(elem) = extr_elem
        && args.len() >= 2
        && args[0].size >= 16
        && is_const_space(ctx.isa, args[1])
    {
        let idx = (args[1].offset as u8) & (elem.lanes() - 1);
        if tail.len() == 1
            && tail[0].op == PcodeOp::Store
            && tail[0].target_space == Some(ctx.isa.default_space)
            && tail[0].inputs.len() >= 3
            && tail[0].inputs[2] == out_vn
            && matches!(out_vn.size, 1 | 2 | 4 | 8)
        {
            let addr_vn = tail[0].inputs[1];
            return Some((|| {
                let mut ops = Vec::with_capacity(prefix.len() + 3);
                lower_x86_vec_prefix(prefix, ctx, min_regs, uniq_end, &mut ops)?;
                let addr = map_operand(addr_vn, ctx.isa, ctx.comps, min_regs)?;
                let a = map_vec_loc(args[0], 0, ctx.isa, ctx.comps, min_regs)?;
                let tmp = alloc_u(uniq_end, out_vn.size as u8)?;
                ops.push(mk_vi_sc(
                    VecIntKind::ExtractLane { elem, idx },
                    tmp,
                    a,
                    None,
                ));
                ops.push(OptOp::StoreRam {
                    addr,
                    val: tmp.as_operand(),
                });
                Ok(ops)
            })());
        }
        let dst_vn = resolve_scalar_tail(out_vn, tail, ctx.isa)?;
        return Some((|| {
            let mut ops = Vec::with_capacity(prefix.len() + 2);
            lower_x86_vec_prefix(prefix, ctx, min_regs, uniq_end, &mut ops)?;
            let a = map_vec_loc(args[0], 0, ctx.isa, ctx.comps, min_regs)?;
            let dst = map_scalar_gpr_dest(dst_vn, ctx.isa, ctx.comps, min_regs)?;
            ops.push(mk_vi_sc(
                VecIntKind::ExtractLane { elem, idx },
                dst,
                a,
                None,
            ));
            Ok(ops)
        })());
    }
    None
}

pub(super) fn resolve_scalar_tail(
    out_vn: Varnode,
    tail: &[PcodeInst],
    isa: &IsaInfo,
) -> Option<Varnode> {
    match tail {
        [] if matches!(out_vn.size, 1 | 2 | 4 | 8) => Some(out_vn),
        [p] if matches!(p.op, PcodeOp::Copy | PcodeOp::IntZExt)
            && p.inputs.first() == Some(&out_vn)
            && p.output.is_some_and(|o| matches!(o.size, 1 | 2 | 4 | 8)) =>
        {
            p.output
        }
        [p0, p1]
            if matches!(p0.op, PcodeOp::Copy | PcodeOp::IntZExt)
                && p0.inputs.first() == Some(&out_vn)
                && p1.op == PcodeOp::IntZExt
                && p1.inputs.first() == p0.output.as_ref()
                && p1
                    .output
                    .is_some_and(|o| o.space == isa.register_space && o.size == 8) =>
        {
            p1.output
        }
        _ => None,
    }
}

fn simple_binary_vec_kind(base_name: &str) -> Option<VecIntKind> {
    Some(match base_name {
        "pand" | "andps" | "andpd" => VecIntKind::And,
        "pandn" | "andnps" | "andnpd" => VecIntKind::AndNot,
        "por" | "orps" | "orpd" => VecIntKind::Or,
        "pxor" | "xorps" | "xorpd" => VecIntKind::Xor,
        "paddb" => VecIntKind::Add(VecIntElem::B1),
        "paddw" => VecIntKind::Add(VecIntElem::B2),
        "paddd" => VecIntKind::Add(VecIntElem::B4),
        "paddq" => VecIntKind::Add(VecIntElem::B8),
        "psubb" => VecIntKind::Sub(VecIntElem::B1),
        "psubw" => VecIntKind::Sub(VecIntElem::B2),
        "psubd" => VecIntKind::Sub(VecIntElem::B4),
        "psubq" => VecIntKind::Sub(VecIntElem::B8),
        "paddsb" => VecIntKind::AddSatS(VecIntElem::B1),
        "paddsw" => VecIntKind::AddSatS(VecIntElem::B2),
        "paddusb" => VecIntKind::AddSatU(VecIntElem::B1),
        "paddusw" => VecIntKind::AddSatU(VecIntElem::B2),
        "psubsb" => VecIntKind::SubSatS(VecIntElem::B1),
        "psubsw" => VecIntKind::SubSatS(VecIntElem::B2),
        "psubusb" => VecIntKind::SubSatU(VecIntElem::B1),
        "psubusw" => VecIntKind::SubSatU(VecIntElem::B2),
        "pavgb" => VecIntKind::AvgU(VecIntElem::B1),
        "pavgw" => VecIntKind::AvgU(VecIntElem::B2),
        "pmullw" => VecIntKind::MulLo(VecIntElem::B2),
        "pmulld" => VecIntKind::MulLo(VecIntElem::B4),
        "pmuludq" => VecIntKind::MulEvenU32,
        "pcmpeqb" => VecIntKind::CmpEq(VecIntElem::B1),
        "pcmpeqw" => VecIntKind::CmpEq(VecIntElem::B2),
        "pcmpeqd" => VecIntKind::CmpEq(VecIntElem::B4),
        "pcmpeqq" => VecIntKind::CmpEq(VecIntElem::B8),
        "pcmpgtb" => VecIntKind::CmpGtS(VecIntElem::B1),
        "pcmpgtw" => VecIntKind::CmpGtS(VecIntElem::B2),
        "pcmpgtd" => VecIntKind::CmpGtS(VecIntElem::B4),
        "pcmpgtq" => VecIntKind::CmpGtS(VecIntElem::B8),
        "pminub" => VecIntKind::MinU(VecIntElem::B1),
        "pminuw" => VecIntKind::MinU(VecIntElem::B2),
        "pminud" => VecIntKind::MinU(VecIntElem::B4),
        "pmaxub" => VecIntKind::MaxU(VecIntElem::B1),
        "pmaxuw" => VecIntKind::MaxU(VecIntElem::B2),
        "pmaxud" => VecIntKind::MaxU(VecIntElem::B4),
        "pminsb" => VecIntKind::MinS(VecIntElem::B1),
        "pminsw" => VecIntKind::MinS(VecIntElem::B2),
        "pminsd" => VecIntKind::MinS(VecIntElem::B4),
        "pmaxsb" => VecIntKind::MaxS(VecIntElem::B1),
        "pmaxsw" => VecIntKind::MaxS(VecIntElem::B2),
        "pmaxsd" => VecIntKind::MaxS(VecIntElem::B4),
        "pshufb" => VecIntKind::SwizzleX86,
        "packsswb" => VecIntKind::PackSS(VecIntElem::B2),
        "packssdw" => VecIntKind::PackSS(VecIntElem::B4),
        "packuswb" => VecIntKind::PackUS(VecIntElem::B2),
        "packusdw" => VecIntKind::PackUS(VecIntElem::B4),
        _ => return None,
    })
}

fn unpck_mask(elem: usize, high: bool) -> [u8; 16] {
    let mut m = [0u8; 16];
    let bias = if high { 8 } else { 0 };
    for i in 0..(8 / elem) {
        for k in 0..elem {
            m[i * 2 * elem + k] = (bias + i * elem + k) as u8;
            m[i * 2 * elem + elem + k] = (16 + bias + i * elem + k) as u8;
        }
    }
    m
}

fn pshufd_mask(imm: u8) -> [u8; 16] {
    let mut m = [0u8; 16];
    for i in 0..4 {
        let sel = ((imm >> (i * 2)) & 0x3) * 4;
        for k in 0..4 {
            m[i * 4 + k] = sel + (k as u8);
        }
    }
    m
}

fn pshuf_words_mask(imm: u8, high: bool) -> [u8; 16] {
    let mut m = [0u8; 16];
    for (i, slot) in m.iter_mut().enumerate() {
        *slot = i as u8;
    }
    let bias = if high { 8usize } else { 0 };
    for i in 0..4 {
        let sel = (bias as u8) + ((imm >> (i * 2)) & 0x3) * 2;
        m[bias + i * 2] = sel;
        m[bias + i * 2 + 1] = sel + 1;
    }
    m
}

fn blend_imm_mask(elem: usize, imm: u8, lane_idx: usize, repeat_per_xmm: bool) -> [u8; 16] {
    let mut m = [0u8; 16];
    let per_xmm = 16 / elem;
    for i in 0..per_xmm {
        let bit_idx = if repeat_per_xmm {
            i
        } else {
            lane_idx * per_xmm + i
        };
        let base = if bit_idx < 8 && ((imm >> bit_idx) & 1) != 0 {
            16u8
        } else {
            0u8
        };
        for k in 0..elem {
            let b = (i * elem + k) as u8;
            m[usize::from(b)] = base + b;
        }
    }
    m
}

fn emit_chunked_binary(
    info: VecBodyInfo<'_>,
    a_vn: Varnode,
    b_vn: Varnode,
    kind_for_chunk: impl Fn(u32) -> VecIntKind,
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Result<Vec<OptOp>, &'static str> {
    let mut ops = Vec::with_capacity(info.prefix.len() + 6);
    lower_x86_vec_prefix(info.prefix, ctx, min_regs, uniq_end, &mut ops)?;
    for ch in 0..(info.dst_vn.size / 16) {
        let d = map_vec_loc(info.dst_vn, ch * 16, ctx.isa, ctx.comps, min_regs)?;
        let a = map_vec_loc(a_vn, ch * 16, ctx.isa, ctx.comps, min_regs)?;
        let b = map_vec_loc(b_vn, ch * 16, ctx.isa, ctx.comps, min_regs)?;
        ops.push(mk_vi_bin(kind_for_chunk(ch), d, a, b));
    }
    emit_vex_tail(
        &mut ops,
        info.dst_vn,
        info.zmm_tail,
        info.is_vex,
        ctx,
        min_regs,
    )?;
    Ok(ops)
}

fn emit_chunked_unary(
    info: VecBodyInfo<'_>,
    src: Varnode,
    kind: VecIntKind,
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Result<Vec<OptOp>, &'static str> {
    let mut ops = Vec::with_capacity(info.prefix.len() + 6);
    lower_x86_vec_prefix(info.prefix, ctx, min_regs, uniq_end, &mut ops)?;
    for ch in 0..(info.dst_vn.size / 16) {
        let d = map_vec_loc(info.dst_vn, ch * 16, ctx.isa, ctx.comps, min_regs)?;
        let a = map_vec_loc(src, ch * 16, ctx.isa, ctx.comps, min_regs)?;
        ops.push(mk_vi(kind, VecIntDest::Vec(d), a, None, None));
    }
    emit_vex_tail(
        &mut ops,
        info.dst_vn,
        info.zmm_tail,
        info.is_vex,
        ctx,
        min_regs,
    )?;
    Ok(ops)
}

fn try_lower_callother_vec_body(
    info: VecBodyInfo<'_>,
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let VecBodyInfo {
        base_name,
        is_vex,
        prefix,
        args,
        dst_vn,
        zmm_tail,
    } = info;
    let bytes = dst_vn.size;
    let chunks = bytes / 16;

    if let Some(kind) = simple_binary_vec_kind(base_name)
        && args.len() >= 2
        && args[0].size == bytes
        && args[1].size == bytes
    {
        if kind == VecIntKind::Xor && args[0] == args[1] {
            return Some((|| {
                let mut ops = Vec::with_capacity(prefix.len() + 6);
                lower_x86_vec_prefix(prefix, ctx, min_regs, uniq_end, &mut ops)?;
                for ch in 0..chunks {
                    let d = map_vec_loc(dst_vn, ch * 16, ctx.isa, ctx.comps, min_regs)?;
                    emit_vec_zero(&mut ops, d);
                }
                emit_vex_tail(&mut ops, dst_vn, zmm_tail, is_vex, ctx, min_regs)?;
                Ok(ops)
            })());
        }
        return Some(emit_chunked_binary(
            info,
            args[0],
            args[1],
            |_| kind,
            ctx,
            min_regs,
            uniq_end,
        ));
    }

    if matches!(base_name, "lddqu" | "movntdqa")
        && let Some(&src) = args.first()
        && src.size == bytes
    {
        return Some((|| {
            let mut ops = Vec::with_capacity(prefix.len() + 6);
            lower_x86_vec_prefix(prefix, ctx, min_regs, uniq_end, &mut ops)?;
            emit_vec_copy(&mut ops, dst_vn, src, bytes, ctx, min_regs)?;
            emit_vex_tail(&mut ops, dst_vn, zmm_tail, is_vex, ctx, min_regs)?;
            Ok(ops)
        })());
    }

    let abs_elem = match base_name {
        "pabsb" => Some(VecIntElem::B1),
        "pabsw" => Some(VecIntElem::B2),
        "pabsd" => Some(VecIntElem::B4),
        _ => None,
    };
    if let Some(elem) = abs_elem
        && let Some(&src) = args.last()
        && src.size == bytes
    {
        return Some(emit_chunked_unary(
            info,
            src,
            VecIntKind::Abs(elem),
            ctx,
            min_regs,
            uniq_end,
        ));
    }

    let unpck = match base_name {
        "punpcklbw" => Some((1usize, false)),
        "punpcklwd" => Some((2, false)),
        "punpckldq" | "unpcklps" => Some((4, false)),
        "punpcklqdq" | "unpcklpd" => Some((8, false)),
        "punpckhbw" => Some((1, true)),
        "punpckhwd" => Some((2, true)),
        "punpckhdq" | "unpckhps" => Some((4, true)),
        "punpckhqdq" | "unpckhpd" => Some((8, true)),
        _ => None,
    };
    if let Some((elem, high)) = unpck
        && args.len() >= 2
        && args[0].size == bytes
        && args[1].size == bytes
    {
        let kind = VecIntKind::Shuffle16(unpck_mask(elem, high));
        return Some(emit_chunked_binary(
            info,
            args[0],
            args[1],
            |_| kind,
            ctx,
            min_regs,
            uniq_end,
        ));
    }

    // Shifts (`psll*`, `psrl*`, `psra*`, `pslldq`, `psrldq`).
    let shift_spec = match base_name {
        "psllw" => Some((VecIntElem::B2, 0u8)),
        "pslld" => Some((VecIntElem::B4, 0)),
        "psllq" => Some((VecIntElem::B8, 0)),
        "psrlw" => Some((VecIntElem::B2, 1)),
        "psrld" => Some((VecIntElem::B4, 1)),
        "psrlq" => Some((VecIntElem::B8, 1)),
        "psraw" => Some((VecIntElem::B2, 2)),
        "psrad" => Some((VecIntElem::B4, 2)),
        _ => None,
    };
    if let Some((elem, mode)) = shift_spec
        && args.len() >= 2
        && args[0].size == bytes
    {
        if is_const_space(ctx.isa, args[1]) {
            let cnt = args[1].offset.min(255) as u8;
            let kind = match mode {
                0 => VecIntKind::ShlImm { elem, cnt },
                1 => VecIntKind::ShrUImm { elem, cnt },
                _ => VecIntKind::ShrSImm { elem, cnt },
            };
            return Some(emit_chunked_unary(
                info, args[0], kind, ctx, min_regs, uniq_end,
            ));
        } else if args[1].size >= 16 {
            let kind = match mode {
                0 => VecIntKind::ShlCountVec(elem),
                1 => VecIntKind::ShrUCountVec(elem),
                _ => VecIntKind::ShrSCountVec(elem),
            };
            return Some((|| {
                let mut ops = Vec::with_capacity(prefix.len() + 8);
                lower_x86_vec_prefix(prefix, ctx, min_regs, uniq_end, &mut ops)?;
                let mut cnt_loc = map_vec_loc(args[1], 0, ctx.isa, ctx.comps, min_regs)?;
                let d0 = map_vec_loc(dst_vn, 0, ctx.isa, ctx.comps, min_regs)?;
                if chunks == 2 && cnt_loc == d0 {
                    let saved = alloc_vec_unique(uniq_end)?;
                    ops.push(mk_vcopy(saved, cnt_loc));
                    cnt_loc = saved;
                }
                for ch in 0..chunks {
                    let d = map_vec_loc(dst_vn, ch * 16, ctx.isa, ctx.comps, min_regs)?;
                    let a = map_vec_loc(args[0], ch * 16, ctx.isa, ctx.comps, min_regs)?;
                    ops.push(mk_vi_bin(kind, d, a, cnt_loc));
                }
                emit_vex_tail(&mut ops, dst_vn, zmm_tail, is_vex, ctx, min_regs)?;
                Ok(ops)
            })());
        }
    }
    if matches!(base_name, "pslldq" | "psrldq")
        && args.len() >= 2
        && args[0].size == bytes
        && is_const_space(ctx.isa, args[1])
    {
        let cnt = args[1].offset.min(16) as u8;
        let kind = if base_name == "pslldq" {
            VecIntKind::ByteShl(cnt)
        } else {
            VecIntKind::ByteShr(cnt)
        };
        return Some(emit_chunked_unary(
            info, args[0], kind, ctx, min_regs, uniq_end,
        ));
    }

    // In-lane shuffles (`pshufd`, `pshuflw`, `pshufhw`, `palignr`, blends).
    if matches!(base_name, "pshufd" | "pshuflw" | "pshufhw")
        && args.len() >= 2
        && args[0].size == bytes
        && is_const_space(ctx.isa, args[1])
    {
        let imm = args[1].offset as u8;
        let mask = match base_name {
            "pshufd" => pshufd_mask(imm),
            "pshuflw" => pshuf_words_mask(imm, false),
            _ => pshuf_words_mask(imm, true),
        };
        return Some(emit_chunked_unary(
            info,
            args[0],
            VecIntKind::Shuffle16(mask),
            ctx,
            min_regs,
            uniq_end,
        ));
    }
    if base_name == "palignr"
        && args.len() >= 3
        && args[0].size == bytes
        && args[1].size == bytes
        && is_const_space(ctx.isa, args[2])
    {
        let shift = args[2].offset.min(32) as u8;
        return Some((|| {
            let mut ops = Vec::with_capacity(prefix.len() + 6);
            lower_x86_vec_prefix(prefix, ctx, min_regs, uniq_end, &mut ops)?;
            for ch in 0..chunks {
                let d = map_vec_loc(dst_vn, ch * 16, ctx.isa, ctx.comps, min_regs)?;
                let a_hi = map_vec_loc(args[0], ch * 16, ctx.isa, ctx.comps, min_regs)?;
                let b_lo = map_vec_loc(args[1], ch * 16, ctx.isa, ctx.comps, min_regs)?;
                if shift >= 32 {
                    emit_vec_zero(&mut ops, d);
                } else if shift >= 16 {
                    ops.push(mk_vi_u(VecIntKind::ByteShr(shift - 16), d, a_hi));
                } else {
                    let mut mask = [0u8; 16];
                    for (i, slot) in mask.iter_mut().enumerate() {
                        *slot = shift + (i as u8);
                    }
                    ops.push(mk_vi_bin(VecIntKind::Shuffle16(mask), d, b_lo, a_hi));
                }
            }
            emit_vex_tail(&mut ops, dst_vn, zmm_tail, is_vex, ctx, min_regs)?;
            Ok(ops)
        })());
    }

    let blend_imm = match base_name {
        "pblendw" => Some((2usize, true)),
        "pblendd" | "blendps" => Some((4, false)),
        "blendpd" => Some((8, false)),
        _ => None,
    };
    if let Some((elem, rep)) = blend_imm
        && args.len() >= 3
        && args[0].size == bytes
        && args[1].size == bytes
        && is_const_space(ctx.isa, args[2])
    {
        let imm = args[2].offset as u8;
        return Some(emit_chunked_binary(
            info,
            args[0],
            args[1],
            |ch| VecIntKind::Shuffle16(blend_imm_mask(elem, imm, ch as usize, rep)),
            ctx,
            min_regs,
            uniq_end,
        ));
    }
    if base_name == "pblendvb"
        && args.len() >= 3
        && args[0].size == bytes
        && args[1].size == bytes
        && args[2].size == bytes
    {
        return Some((|| {
            let mut ops = Vec::with_capacity(prefix.len() + 6);
            lower_x86_vec_prefix(prefix, ctx, min_regs, uniq_end, &mut ops)?;
            for ch in 0..chunks {
                let d = map_vec_loc(dst_vn, ch * 16, ctx.isa, ctx.comps, min_regs)?;
                let a = map_vec_loc(args[0], ch * 16, ctx.isa, ctx.comps, min_regs)?;
                let b = map_vec_loc(args[1], ch * 16, ctx.isa, ctx.comps, min_regs)?;
                let c = map_vec_loc(args[2], ch * 16, ctx.isa, ctx.comps, min_regs)?;
                ops.push(OptOp::VecInt {
                    kind: VecIntKind::BlendVarByte,
                    dst: VecIntDest::Vec(d),
                    a,
                    b: Some(b),
                    c: Some(c),
                    scalar: None,
                });
            }
            emit_vex_tail(&mut ops, dst_vn, zmm_tail, is_vex, ctx, min_regs)?;
            Ok(ops)
        })());
    }

    // Broadcasts.
    let bcast_sz = match base_name {
        "pbroadcastb" => Some(1u32),
        "pbroadcastw" => Some(2),
        "pbroadcastd" | "broadcastss" => Some(4),
        "pbroadcastq" | "broadcastsd" => Some(8),
        "broadcasti128" | "broadcastf128" => Some(16),
        _ => None,
    };
    if let Some(esz) = bcast_sz
        && let Some(&src) = args.last()
    {
        return Some((|| {
            let mut ops = Vec::with_capacity(prefix.len() + 6);
            lower_x86_vec_prefix(prefix, ctx, min_regs, uniq_end, &mut ops)?;
            if esz == 16 {
                if src.size < 16 {
                    return Err("broadcast128 short src");
                }
                let s = map_vec_loc(src, 0, ctx.isa, ctx.comps, min_regs)?;
                let t = alloc_vec_unique(uniq_end)?;
                ops.push(mk_vcopy(t, s));
                for ch in 0..chunks {
                    let d = map_vec_loc(dst_vn, ch * 16, ctx.isa, ctx.comps, min_regs)?;
                    ops.push(mk_vcopy(d, t));
                }
            } else {
                let elem = size_to_elem(esz).ok_or("bcast elem")?;
                let d0 = map_vec_loc(dst_vn, 0, ctx.isa, ctx.comps, min_regs)?;
                let (a_loc, sc_opt) = if src.size >= 16 {
                    (map_vec_loc(src, 0, ctx.isa, ctx.comps, min_regs)?, None)
                } else if is_vec_reg_vn(ctx.isa, src) {
                    let off = u32::try_from(src.offset).map_err(|_e| "bcast vec off")?;
                    *min_regs = (*min_regs).max((off as usize).saturating_add(16));
                    (VecLoc::Reg(off), None)
                } else {
                    (d0, Some(map_operand(src, ctx.isa, ctx.comps, min_regs)?))
                };
                ops.push(mk_vi(
                    VecIntKind::Splat(elem),
                    VecIntDest::Vec(d0),
                    a_loc,
                    None,
                    sc_opt,
                ));
                if chunks == 2 {
                    let d1 = map_vec_loc(dst_vn, 16, ctx.isa, ctx.comps, min_regs)?;
                    ops.push(mk_vcopy(d1, d0));
                }
            }
            emit_vex_tail(&mut ops, dst_vn, zmm_tail, is_vex, ctx, min_regs)?;
            Ok(ops)
        })());
    }

    try_lower_callother_lane_ops(info, ctx, min_regs, uniq_end)
}

fn commit_tmps_and_tail(
    ops: &mut Vec<OptOp>,
    info: VecBodyInfo<'_>,
    tmps: &[VecLoc],
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
) -> Result<(), &'static str> {
    for (ch, &t) in tmps.iter().enumerate() {
        let d = map_vec_loc(info.dst_vn, (ch as u32) * 16, ctx.isa, ctx.comps, min_regs)?;
        ops.push(mk_vcopy(d, t));
    }
    emit_vex_tail(ops, info.dst_vn, info.zmm_tail, info.is_vex, ctx, min_regs)
}

fn try_lower_callother_lane_ops(
    info: VecBodyInfo<'_>,
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let VecBodyInfo {
        base_name,
        is_vex,
        prefix,
        args,
        dst_vn,
        zmm_tail,
    } = info;
    let bytes = dst_vn.size;
    let chunks = bytes / 16;

    if matches!(base_name, "inserti128" | "insertf128")
        && bytes == 32
        && args.len() >= 3
        && args[0].size == 32
        && args[1].size >= 16
        && is_const_space(ctx.isa, args[2])
    {
        let hi_sel = (args[2].offset & 1) != 0;
        return Some((|| {
            let mut ops = Vec::with_capacity(prefix.len() + 8);
            lower_x86_vec_prefix(prefix, ctx, min_regs, uniq_end, &mut ops)?;
            let s0 = map_vec_loc(args[0], 0, ctx.isa, ctx.comps, min_regs)?;
            let s1 = map_vec_loc(args[0], 16, ctx.isa, ctx.comps, min_regs)?;
            let ins = map_vec_loc(args[1], 0, ctx.isa, ctx.comps, min_regs)?;
            let (t0, t1) = (alloc_vec_unique(uniq_end)?, alloc_vec_unique(uniq_end)?);
            let (p0, p1) = if hi_sel { (s0, ins) } else { (ins, s1) };
            ops.push(mk_vcopy(t0, p0));
            ops.push(mk_vcopy(t1, p1));
            commit_tmps_and_tail(&mut ops, info, &[t0, t1], ctx, min_regs)?;
            Ok(ops)
        })());
    }

    if matches!(base_name, "extracti128" | "extractf128")
        && bytes == 16
        && args.len() >= 2
        && args[0].size == 32
        && is_const_space(ctx.isa, args[1])
    {
        let off = if (args[1].offset & 1) == 0 {
            0u32
        } else {
            16u32
        };
        return Some((|| {
            let mut ops = Vec::with_capacity(prefix.len() + 6);
            lower_x86_vec_prefix(prefix, ctx, min_regs, uniq_end, &mut ops)?;
            let s = map_vec_loc(args[0], off, ctx.isa, ctx.comps, min_regs)?;
            let d = map_vec_loc(dst_vn, 0, ctx.isa, ctx.comps, min_regs)?;
            if d != s {
                ops.push(mk_vcopy(d, s));
            }
            emit_vex_tail(&mut ops, dst_vn, zmm_tail, is_vex, ctx, min_regs)?;
            Ok(ops)
        })());
    }

    if matches!(base_name, "perm2i128" | "perm2f128")
        && bytes == 32
        && args.len() >= 3
        && args[0].size == 32
        && args[1].size == 32
        && is_const_space(ctx.isa, args[2])
    {
        let imm = args[2].offset as u8;
        return Some((|| {
            let mut ops = Vec::with_capacity(prefix.len() + 8);
            lower_x86_vec_prefix(prefix, ctx, min_regs, uniq_end, &mut ops)?;
            let srcs = [
                map_vec_loc(args[0], 0, ctx.isa, ctx.comps, min_regs)?,
                map_vec_loc(args[0], 16, ctx.isa, ctx.comps, min_regs)?,
                map_vec_loc(args[1], 0, ctx.isa, ctx.comps, min_regs)?,
                map_vec_loc(args[1], 16, ctx.isa, ctx.comps, min_regs)?,
            ];
            let mut tmps = [VecLoc::Unique(0); 2];
            for (lane, t_slot) in tmps.iter_mut().enumerate() {
                let t = alloc_vec_unique(uniq_end)?;
                *t_slot = t;
                let nib = (imm >> (lane * 4)) & 0xF;
                if (nib & 0x8) != 0 {
                    emit_vec_zero(&mut ops, t);
                } else {
                    ops.push(mk_vcopy(t, srcs[usize::from(nib & 0x3)]));
                }
            }
            commit_tmps_and_tail(&mut ops, info, &tmps, ctx, min_regs)?;
            Ok(ops)
        })());
    }

    if matches!(base_name, "permq" | "permpd")
        && bytes == 32
        && args.len() >= 2
        && args[0].size == 32
        && is_const_space(ctx.isa, args[1])
    {
        let imm = args[1].offset as u8;
        return Some((|| {
            let mut ops = Vec::with_capacity(prefix.len() + 8);
            lower_x86_vec_prefix(prefix, ctx, min_regs, uniq_end, &mut ops)?;
            let s0 = map_vec_loc(args[0], 0, ctx.isa, ctx.comps, min_regs)?;
            let s1 = map_vec_loc(args[0], 16, ctx.isa, ctx.comps, min_regs)?;
            let mut tmps = [VecLoc::Unique(0); 2];
            for (half, t_slot) in tmps.iter_mut().enumerate() {
                let t = alloc_vec_unique(uniq_end)?;
                *t_slot = t;
                let mut mask = [0u8; 16];
                for q in 0..2 {
                    let sel = ((imm >> ((half * 2 + q) * 2)) & 0x3) * 8;
                    for k in 0..8 {
                        mask[q * 8 + k] = sel + (k as u8);
                    }
                }
                ops.push(mk_vi_bin(VecIntKind::Shuffle16(mask), t, s0, s1));
            }
            commit_tmps_and_tail(&mut ops, info, &tmps, ctx, min_regs)?;
            Ok(ops)
        })());
    }

    let ins_elem = match base_name {
        "pinsrb" => Some(VecIntElem::B1),
        "pinsrw" => Some(VecIntElem::B2),
        "pinsrd" => Some(VecIntElem::B4),
        "pinsrq" => Some(VecIntElem::B8),
        _ => None,
    };
    if let Some(elem) = ins_elem
        && bytes == 16
        && args.len() >= 3
        && args[0].size == 16
        && matches!(args[1].size, 1 | 2 | 4 | 8)
        && is_const_space(ctx.isa, args[2])
    {
        let idx = (args[2].offset as u8) & (elem.lanes() - 1);
        return Some((|| {
            let mut ops = Vec::with_capacity(prefix.len() + 6);
            lower_x86_vec_prefix(prefix, ctx, min_regs, uniq_end, &mut ops)?;
            let a = map_vec_loc(args[0], 0, ctx.isa, ctx.comps, min_regs)?;
            let sc = map_operand(args[1], ctx.isa, ctx.comps, min_regs)?;
            let d = map_vec_loc(dst_vn, 0, ctx.isa, ctx.comps, min_regs)?;
            ops.push(mk_vi(
                VecIntKind::InsertLane { elem, idx },
                VecIntDest::Vec(d),
                a,
                None,
                Some(sc),
            ));
            emit_vex_tail(&mut ops, dst_vn, zmm_tail, is_vex, ctx, min_regs)?;
            Ok(ops)
        })());
    }

    let pmovext = match base_name {
        "pmovsxbw" => Some((VecIntElem::B1, VecIntElem::B2, true)),
        "pmovsxbd" => Some((VecIntElem::B1, VecIntElem::B4, true)),
        "pmovsxbq" => Some((VecIntElem::B1, VecIntElem::B8, true)),
        "pmovsxwd" => Some((VecIntElem::B2, VecIntElem::B4, true)),
        "pmovsxwq" => Some((VecIntElem::B2, VecIntElem::B8, true)),
        "pmovsxdq" => Some((VecIntElem::B4, VecIntElem::B8, true)),
        "pmovzxbw" => Some((VecIntElem::B1, VecIntElem::B2, false)),
        "pmovzxbd" => Some((VecIntElem::B1, VecIntElem::B4, false)),
        "pmovzxbq" => Some((VecIntElem::B1, VecIntElem::B8, false)),
        "pmovzxwd" => Some((VecIntElem::B2, VecIntElem::B4, false)),
        "pmovzxwq" => Some((VecIntElem::B2, VecIntElem::B8, false)),
        "pmovzxdq" => Some((VecIntElem::B4, VecIntElem::B8, false)),
        _ => None,
    };
    if let Some((src_e, dst_e, signed)) = pmovext
        && let Some(&src) = args.last()
    {
        let ratio = dst_e.bytes() / src_e.bytes();
        let half_in_bytes = 16 / ratio;
        let kind = if signed {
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
        return Some((|| {
            let mut ops = Vec::with_capacity(prefix.len() + 8);
            lower_x86_vec_prefix(prefix, ctx, min_regs, uniq_end, &mut ops)?;
            let src_vec = if src.size >= 16 {
                map_vec_loc(src, 0, ctx.isa, ctx.comps, min_regs)?
            } else if matches!(src.size, 2 | 4 | 8) {
                let s_elem = size_to_elem(src.size).ok_or("pmovext sc elem")?;
                let sc = map_operand(src, ctx.isa, ctx.comps, min_regs)?;
                let u = alloc_vec_unique(uniq_end)?;
                ops.push(mk_vi(
                    VecIntKind::ScalarToVecZero(s_elem),
                    VecIntDest::Vec(u),
                    u,
                    None,
                    Some(sc),
                ));
                u
            } else {
                return Err("pmovext unsupported src width");
            };
            let mut tmps = Vec::with_capacity(chunks as usize);
            for ch in 0..chunks {
                let chunk_in = if ch == 0 {
                    src_vec
                } else {
                    let sh = alloc_vec_unique(uniq_end)?;
                    ops.push(mk_vi_u(VecIntKind::ByteShr(half_in_bytes), sh, src_vec));
                    sh
                };
                let t = alloc_vec_unique(uniq_end)?;
                ops.push(mk_vi_u(kind, t, chunk_in));
                tmps.push(t);
            }
            commit_tmps_and_tail(&mut ops, info, &tmps, ctx, min_regs)?;
            Ok(ops)
        })());
    }

    None
}
