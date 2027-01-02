// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pure P-Code lowering for x86/x86-64 `VPTEST`/`PTEST`/`VTESTPS`/`VTESTPD`,
//! `VEXTRACTI128`/`VEXTRACTF128`, and `VPEXTR{B,W,D,Q}`/`PEXTR{B,W,D,Q}` where Ghidra `.sla`
//! emits pure P-Code rather than `CallOther`.

#![forbid(unsafe_code)]

use gndli_core::Varnode;
use gndli_sleigh::{DecodedInst, PcodeInst, PcodeOp};

use crate::pcode_opt::{
    OptDest, OptOp, OptOperand, VecIntDest, VecIntElem, VecIntKind, map_dest, map_operand,
};

use super::fp_callother::{WholeFpCtx, alloc_vec_unique, map_vec_loc};
use super::is_const_space;
use super::simd_callother::{alloc_u, alu1};
use super::x86_avx_callother::{mk_vi_sc, resolve_scalar_tail};
use super::x86_avx_int::{
    emit_vex_tail, lower_x86_vec_prefix, map_scalar_gpr_dest, mk_vcopy, mk_vi, mk_vi_bin,
    size_to_elem,
};
use super::x86_fp_lower::is_vec_reg_vn;

pub(super) fn try_lower_x86_pcode_extra(
    dec: &DecodedInst,
    raw_ops: &[PcodeInst],
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let m = dec.mnemonic.as_str();
    if m.eq_ignore_ascii_case("VPTEST")
        || m.eq_ignore_ascii_case("PTEST")
        || m.eq_ignore_ascii_case("VTESTPS")
        || m.eq_ignore_ascii_case("VTESTPD")
    {
        return try_lower_pcode_ptest(m, raw_ops, ctx, min_regs, uniq_end);
    }
    if m.eq_ignore_ascii_case("VEXTRACTI128") || m.eq_ignore_ascii_case("VEXTRACTF128") {
        return try_lower_pcode_vextract128(raw_ops, ctx, min_regs, uniq_end);
    }
    let u = m
        .strip_prefix('V')
        .or_else(|| m.strip_prefix('v'))
        .unwrap_or(m);
    if u.eq_ignore_ascii_case("PEXTRB")
        || u.eq_ignore_ascii_case("PEXTRW")
        || u.eq_ignore_ascii_case("PEXTRD")
        || u.eq_ignore_ascii_case("PEXTRQ")
        || u.eq_ignore_ascii_case("EXTRACTPS")
    {
        return try_lower_pcode_pextr(raw_ops, ctx, min_regs, uniq_end);
    }
    None
}

pub(super) fn try_lower_ptest(
    prefix: &[PcodeInst],
    args: &[Varnode],
    sign_elem: Option<VecIntElem>,
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    if args.len() < 2 || args[0].size != args[1].size || !matches!(args[0].size, 16 | 32) {
        return None;
    }
    let zf = ctx.isa.registers.varnode_by_name("ZF")?;
    let cf = ctx.isa.registers.varnode_by_name("CF")?;
    let af = ctx.isa.registers.varnode_by_name("AF")?;
    let of = ctx.isa.registers.varnode_by_name("OF")?;
    let pf = ctx.isa.registers.varnode_by_name("PF")?;
    let sf = ctx.isa.registers.varnode_by_name("SF")?;
    let (a_vn, b_vn) = (args[0], args[1]);
    let chunks = a_vn.size / 16;
    Some((|| {
        let mut ops = Vec::with_capacity(prefix.len() + 18);
        lower_x86_vec_prefix(prefix, ctx, min_regs, uniq_end, &mut ops)?;
        let zf_d = map_dest(zf, ctx.isa, ctx.comps, min_regs)?;
        let cf_d = map_dest(cf, ctx.isa, ctx.comps, min_regs)?;
        if let Some(elem) = sign_elem {
            let mut m_and: Option<OptDest> = None;
            let mut m_andn: Option<OptDest> = None;
            for ch in 0..chunks {
                let a = map_vec_loc(a_vn, ch * 16, ctx.isa, ctx.comps, min_regs)?;
                let b = map_vec_loc(b_vn, ch * 16, ctx.isa, ctx.comps, min_regs)?;
                for (kind, acc) in [
                    (VecIntKind::And, &mut m_and),
                    (VecIntKind::AndNot, &mut m_andn),
                ] {
                    let uv = alloc_vec_unique(uniq_end)?;
                    ops.push(mk_vi_bin(kind, uv, a, b));
                    let m = alloc_u(uniq_end, 4)?;
                    ops.push(mk_vi_sc(VecIntKind::MovMsk(elem), m, uv, None));
                    *acc = Some(match *acc {
                        None => m,
                        Some(prev) => {
                            let comb = alloc_u(uniq_end, 4)?;
                            ops.push(OptOp::Alu {
                                op: PcodeOp::IntOr,
                                dst: comb,
                                lhs: prev.as_operand(),
                                rhs: Some(m.as_operand()),
                            });
                            comb
                        }
                    });
                }
            }
            for (dst, acc) in [(zf_d, m_and), (cf_d, m_andn)] {
                ops.push(OptOp::Alu {
                    op: PcodeOp::IntEqual,
                    dst,
                    lhs: acc.ok_or("vtest acc")?.as_operand(),
                    rhs: Some(OptOperand::Const { value: 0, size: 4 }),
                });
            }
        } else if a_vn == b_vn {
            let a0 = map_vec_loc(a_vn, 0, ctx.isa, ctx.comps, min_regs)?;
            let comb = if chunks == 2 {
                let a1 = map_vec_loc(a_vn, 16, ctx.isa, ctx.comps, min_regs)?;
                let u = alloc_vec_unique(uniq_end)?;
                ops.push(mk_vi_bin(VecIntKind::Or, u, a0, a1));
                u
            } else {
                a0
            };
            ops.push(mk_vi_sc(VecIntKind::IsZero, zf_d, comb, None));
            ops.push(alu1(
                PcodeOp::Copy,
                cf_d,
                OptOperand::Const { value: 1, size: 1 },
            ));
        } else {
            let (mut and_acc, mut andn_acc) = (None, None);
            for ch in 0..chunks {
                let a = map_vec_loc(a_vn, ch * 16, ctx.isa, ctx.comps, min_regs)?;
                let b = map_vec_loc(b_vn, ch * 16, ctx.isa, ctx.comps, min_regs)?;
                for (kind, acc) in [
                    (VecIntKind::And, &mut and_acc),
                    (VecIntKind::AndNot, &mut andn_acc),
                ] {
                    let u = alloc_vec_unique(uniq_end)?;
                    ops.push(mk_vi_bin(kind, u, a, b));
                    *acc = Some(match *acc {
                        None => u,
                        Some(prev) => {
                            let c = alloc_vec_unique(uniq_end)?;
                            ops.push(mk_vi_bin(VecIntKind::Or, c, prev, u));
                            c
                        }
                    });
                }
            }
            ops.push(mk_vi_sc(
                VecIntKind::IsZero,
                zf_d,
                and_acc.ok_or("ptest and")?,
                None,
            ));
            ops.push(mk_vi_sc(
                VecIntKind::IsZero,
                cf_d,
                andn_acc.ok_or("ptest andn")?,
                None,
            ));
        }
        for fl in [af, of, pf, sf] {
            let d = map_dest(fl, ctx.isa, ctx.comps, min_regs)?;
            ops.push(alu1(
                PcodeOp::Copy,
                d,
                OptOperand::Const { value: 0, size: 1 },
            ));
        }
        Ok(ops)
    })())
}

fn try_lower_pcode_ptest(
    mnemonic: &str,
    raw_ops: &[PcodeInst],
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let and_idx = raw_ops.iter().position(|p| {
        p.op == PcodeOp::IntAnd
            && p.output.is_some_and(|o| matches!(o.size, 16 | 32))
            && p.inputs.len() == 2
            && p.inputs[0].size == p.inputs[1].size
    })?;
    let width = raw_ops[and_idx].output?.size;
    let neg_idx = raw_ops[and_idx + 1..].iter().position(|p| {
        p.op == PcodeOp::IntNegate
            && p.output.is_some_and(|o| o.size == width)
            && p.inputs.first().is_some_and(|i| i.size == width)
    })? + and_idx
        + 1;
    let a_vn = raw_ops[neg_idx].inputs[0];
    let and_in = &raw_ops[and_idx].inputs;
    let b_vn = if and_in[1] == a_vn {
        and_in[0]
    } else if and_in[0] == a_vn {
        and_in[1]
    } else {
        return None;
    };
    let zf = ctx.isa.registers.varnode_by_name("ZF")?;
    let cf = ctx.isa.registers.varnode_by_name("CF")?;
    if !raw_ops[and_idx..].iter().any(|p| p.output == Some(zf))
        || !raw_ops[neg_idx..].iter().any(|p| p.output == Some(cf))
    {
        return None;
    }
    let sign_elem = if mnemonic.eq_ignore_ascii_case("VTESTPS") {
        Some(VecIntElem::B4)
    } else if mnemonic.eq_ignore_ascii_case("VTESTPD") {
        Some(VecIntElem::B8)
    } else {
        None
    };
    try_lower_ptest(
        &raw_ops[..and_idx],
        &[a_vn, b_vn],
        sign_elem,
        ctx,
        min_regs,
        uniq_end,
    )
}

fn try_lower_pcode_vextract128(
    raw_ops: &[PcodeInst],
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let and_idx = raw_ops.iter().position(|p| {
        p.op == PcodeOp::IntAnd
            && p.inputs.len() == 2
            && is_const_space(ctx.isa, p.inputs[0])
            && is_const_space(ctx.isa, p.inputs[1])
            && p.inputs[1].offset == 1
    })?;
    let sel_hi = (raw_ops[and_idx].inputs[0].offset & 1) != 0;
    let rest = raw_ops.get(and_idx..)?;
    if rest.len() < 7
        || rest[2].op != PcodeOp::Copy
        || rest[4].op != PcodeOp::CBranch
        || rest[5].op != PcodeOp::Copy
    {
        return None;
    }
    let u_out = rest[2].output?;
    if u_out.size != 16 || rest[5].output != Some(u_out) {
        return None;
    }
    let src_lo = *rest[2].inputs.first()?;
    let src_hi = *rest[5].inputs.first()?;
    if src_lo.size != 16 || src_hi.size != 16 {
        return None;
    }
    let src_vn = if sel_hi { src_hi } else { src_lo };
    let tail = &rest[6..];
    if tail.len() == 1
        && tail[0].op == PcodeOp::Store
        && tail[0].target_space == Some(ctx.isa.default_space)
        && tail[0].inputs.len() >= 3
        && tail[0].inputs[2] == u_out
    {
        let addr_vn = tail[0].inputs[1];
        return Some((|| {
            let mut ops = Vec::with_capacity(and_idx + 2);
            lower_x86_vec_prefix(&raw_ops[..and_idx], ctx, min_regs, uniq_end, &mut ops)?;
            let addr = map_operand(addr_vn, ctx.isa, ctx.comps, min_regs)?;
            let lo = map_vec_loc(src_vn, 0, ctx.isa, ctx.comps, min_regs)?;
            ops.push(OptOp::VecMem {
                is_store: true,
                addr,
                lo,
                hi: None,
            });
            Ok(ops)
        })());
    }
    let dst_vn = match tail {
        [c] if c.op == PcodeOp::Copy
            && c.inputs.first() == Some(&u_out)
            && c.output.is_some_and(|o| o.size == 16) =>
        {
            (c.output?, None)
        }
        [c, z]
            if c.op == PcodeOp::Copy
                && c.inputs.first() == Some(&u_out)
                && c.output.is_some_and(|o| o.size == 16)
                && z.op == PcodeOp::IntZExt
                && z.inputs.first() == c.output.as_ref()
                && z.output
                    .is_some_and(|o| is_vec_reg_vn(ctx.isa, o) && o.size >= 32) =>
        {
            (c.output?, Some((z.output?, c.output?)))
        }
        _ => return None,
    };
    Some((|| {
        let mut ops = Vec::with_capacity(and_idx + 5);
        lower_x86_vec_prefix(&raw_ops[..and_idx], ctx, min_regs, uniq_end, &mut ops)?;
        let s = map_vec_loc(src_vn, 0, ctx.isa, ctx.comps, min_regs)?;
        let d = map_vec_loc(dst_vn.0, 0, ctx.isa, ctx.comps, min_regs)?;
        if d != s {
            ops.push(mk_vcopy(d, s));
        }
        emit_vex_tail(&mut ops, dst_vn.0, dst_vn.1, true, ctx, min_regs)?;
        Ok(ops)
    })())
}

fn try_lower_pcode_pextr(
    raw_ops: &[PcodeInst],
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let sh_idx = raw_ops.iter().position(|p| {
        p.op == PcodeOp::IntRight
            && p.output.is_some_and(|o| o.size == 16)
            && p.inputs.len() == 2
            && p.inputs[0].size == 16
    })?;
    if sh_idx < 2 {
        return None;
    }
    let p_and = &raw_ops[sh_idx - 2];
    let p_mul = &raw_ops[sh_idx - 1];
    let p_sub = raw_ops.get(sh_idx + 1)?;
    if p_and.op != PcodeOp::IntAnd
        || p_and.inputs.len() != 2
        || !is_const_space(ctx.isa, p_and.inputs[0])
        || !is_const_space(ctx.isa, p_and.inputs[1])
        || p_mul.op != PcodeOp::IntMult
        || p_mul.inputs.len() != 2
        || p_mul.inputs.first() != p_and.output.as_ref()
        || !is_const_space(ctx.isa, p_mul.inputs[1])
        || raw_ops[sh_idx].inputs.get(1) != p_mul.output.as_ref()
        || p_sub.op != PcodeOp::SubPiece
        || p_sub.inputs.len() != 2
        || p_sub.inputs.first() != raw_ops[sh_idx].output.as_ref()
        || !is_const_space(ctx.isa, p_sub.inputs[1])
        || p_sub.inputs[1].offset != 0
    {
        return None;
    }
    let bits = p_mul.inputs[1].offset;
    if !matches!(bits, 8 | 16 | 32 | 64) {
        return None;
    }
    let elem_bytes = (bits / 8) as u32;
    let elem = size_to_elem(elem_bytes)?;
    let out_vn = p_sub.output?;
    if out_vn.size != elem_bytes {
        return None;
    }
    let idx = ((p_and.inputs[0].offset & p_and.inputs[1].offset) as u8) & (elem.lanes() - 1);
    let src_vec = raw_ops[sh_idx].inputs[0];
    let prefix = &raw_ops[..sh_idx - 2];
    let tail = &raw_ops[sh_idx + 2..];
    if tail.len() == 1
        && tail[0].op == PcodeOp::Store
        && tail[0].target_space == Some(ctx.isa.default_space)
        && tail[0].inputs.len() >= 3
        && tail[0].inputs[2] == out_vn
    {
        let addr_vn: Varnode = tail[0].inputs[1];
        return Some((|| {
            let mut ops = Vec::with_capacity(prefix.len() + 3);
            lower_x86_vec_prefix(prefix, ctx, min_regs, uniq_end, &mut ops)?;
            let addr = map_operand(addr_vn, ctx.isa, ctx.comps, min_regs)?;
            let a = map_vec_loc(src_vec, 0, ctx.isa, ctx.comps, min_regs)?;
            let tmp = alloc_u(uniq_end, out_vn.size as u8)?;
            ops.push(mk_vi(
                VecIntKind::ExtractLane { elem, idx },
                VecIntDest::Scalar(tmp),
                a,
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
    let dst_vn = resolve_scalar_tail(out_vn, tail, ctx.isa)?;
    Some((|| {
        let mut ops = Vec::with_capacity(prefix.len() + 2);
        lower_x86_vec_prefix(prefix, ctx, min_regs, uniq_end, &mut ops)?;
        let a = map_vec_loc(src_vec, 0, ctx.isa, ctx.comps, min_regs)?;
        let dst = map_scalar_gpr_dest(dst_vn, ctx.isa, ctx.comps, min_regs)?;
        ops.push(mk_vi(
            VecIntKind::ExtractLane { elem, idx },
            VecIntDest::Scalar(dst),
            a,
            None,
            None,
        ));
        Ok(ops)
    })())
}
