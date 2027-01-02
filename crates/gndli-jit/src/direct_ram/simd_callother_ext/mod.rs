// SPDX-License-Identifier: MIT OR Apache-2.0
//! Extended pure SIMD/bit-manipulation `CALLOTHER` scalar lowerings matching `gndli-emu`'s
//! `overlay_simd.rs` and `overlay_handlers.rs` bit-for-bit, split from `simd_callother.rs` to
//! keep every source module strictly under `1,200` LOC.
//!
//! Zero `unsafe` code; compiles identically on native and `wasm32`.

mod crypto;

use gndli_core::Varnode;
use gndli_sleigh::{IsaInfo, PcodeInst, PcodeOp};

use crate::pcode_opt::{
    OptDest, OptOp, OptOperand, UniqueComponent, is_scalar_size, map_dest, map_operand, width_mask,
};

use super::is_const_space;
use super::simd_callother::{alloc_u, alloc_u64, alu1, alu2, repeat_lane_mask, slice_vn};

pub(super) struct SimdCtx<'a> {
    pub(super) isa: &'a IsaInfo,
    pub(super) comps: &'a [UniqueComponent],
    pub(super) min_regs: &'a mut usize,
    pub(super) uniq_end: &'a mut usize,
}

impl SimdCtx<'_> {
    pub(super) fn read_slice(
        &mut self,
        vn: Varnode,
        off: u32,
        size: u32,
        tag: &'static str,
    ) -> Result<OptOperand, &'static str> {
        if is_const_space(self.isa, vn) && is_scalar_size(size) {
            let val = if off >= 8 {
                0
            } else {
                (vn.offset >> (off * 8)) & width_mask(size as u8)
            };
            return Ok(OptOperand::Const {
                value: val,
                size: size as u8,
            });
        }
        let s = slice_vn(vn, self.isa, off, size).ok_or(tag)?;
        map_operand(s, self.isa, self.comps, self.min_regs)
    }

    pub(super) fn write_slice(
        &mut self,
        vn: Varnode,
        off: u32,
        size: u32,
        tag: &'static str,
    ) -> Result<OptDest, &'static str> {
        let s = slice_vn(vn, self.isa, off, size).ok_or(tag)?;
        map_dest(s, self.isa, self.comps, self.min_regs)
    }

    fn const_u64(&self, vn: Varnode) -> Option<u64> {
        if !is_const_space(self.isa, vn) || !is_scalar_size(vn.size) {
            return None;
        }
        Some(vn.offset & width_mask(vn.size as u8))
    }
}

/// Lowers extended SSE2/SSSE3, AArch64 NEON, and bit-manipulation `CALLOTHER`s into scalar
/// [`OptOp`] sequences matching `gndli-emu` bit-for-bit.
pub(super) fn try_lower_simd_callother_ext(
    name: &str,
    dst: Varnode,
    pinst: &PcodeInst,
    ctx: &mut SimdCtx<'_>,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let args = pinst.inputs.get(1..)?;
    match name {
        "CountLeadingZeros" | "BitCount" => {
            if args.len() != 1 || !is_scalar_size(dst.size) || !is_scalar_size(args[0].size) {
                return None;
            }
            let op = if name == "CountLeadingZeros" {
                PcodeOp::LzCount
            } else {
                PcodeOp::PopCount
            };
            Some(lower_unary_bitop(op, dst, args[0], ctx))
        }
        "pmovmskb" => {
            if args.len() != 1 || !matches!(dst.size, 4 | 8) || !matches!(args[0].size, 8 | 16) {
                return None;
            }
            Some(lower_pmovmskb(dst, args[0], ctx))
        }
        "pcmpeqb" | "pcmpeqw" | "pcmpeqd" => {
            if args.len() != 2 || !matches!(dst.size, 8 | 16) {
                return None;
            }
            let (a, b) = (args[0], args[1]);
            if a.size != dst.size || b.size != dst.size {
                return None;
            }
            let elem = match name.as_bytes()[6] {
                b'b' => 1,
                b'w' => 2,
                _ => 4,
            };
            Some(lower_pcmpeq(dst, a, b, elem, ctx))
        }
        "NEON_cmeq" => {
            if !(2..=3).contains(&args.len()) || !matches!(dst.size, 8 | 16) {
                return None;
            }
            let (a, b) = (args[0], args[1]);
            if a.size != dst.size || b.size != dst.size {
                return None;
            }
            let elem = match args.get(2) {
                Some(&ev) => {
                    let v = ctx.const_u64(ev)?;
                    if !matches!(v, 1 | 2 | 4 | 8) {
                        return None;
                    }
                    v as usize
                }
                None => 1,
            };
            Some(lower_pcmpeq(dst, a, b, elem, ctx))
        }
        "psraw" | "psrad" => {
            if args.len() != 2 || !matches!(dst.size, 8 | 16) || args[0].size != dst.size {
                return None;
            }
            let k = ctx.const_u64(args[1])?;
            let elem = if name == "psraw" { 2 } else { 4 };
            Some(lower_psra_const(dst, args[0], elem, k, ctx))
        }
        "pslldq" | "psrldq" => {
            if args.len() != 2 || dst.size != 16 || args[0].size != 16 {
                return None;
            }
            let k = ctx.const_u64(args[1])?;
            Some(lower_pbyte_shift_const(
                dst,
                args[0],
                name == "pslldq",
                k,
                ctx,
            ))
        }
        "pshufd" | "pshuflw" | "pshufhw" => {
            if !(2..=3).contains(&args.len()) || !matches!(dst.size, 8 | 16) {
                return None;
            }
            let (src, imm_vn) = if args.len() == 3 {
                (args[1], args[2])
            } else {
                (args[0], args[1])
            };
            if src.size != dst.size || (name != "pshufd" && dst.size != 16) {
                return None;
            }
            if name == "pshufd" && dst.size != 16 {
                return None;
            }
            let imm = ctx.const_u64(imm_vn)? as u8;
            match name {
                "pshufd" => Some(lower_pshufd(dst, src, imm, ctx)),
                "pshuflw" => Some(lower_pshuf_words(dst, src, imm, false, ctx)),
                _ => Some(lower_pshuf_words(dst, src, imm, true, ctx)),
            }
        }
        "punpcklbw" | "punpcklwd" | "punpckldq" | "punpcklqdq" | "punpckhbw" | "punpckhwd"
        | "punpckhdq" | "punpckhqdq" => {
            if args.len() != 2 || !matches!(dst.size, 8 | 16) {
                return None;
            }
            let (a, b) = (args[0], args[1]);
            if a.size != dst.size || b.size != dst.size {
                return None;
            }
            let high = name.as_bytes()[6] == b'h';
            let elem = match &name[7..] {
                "bw" => 1,
                "wd" => 2,
                "dq" => 4,
                _ => 8,
            };
            if elem > (dst.size as usize) / 2 {
                return None;
            }
            Some(lower_punpck(dst, a, b, elem, high, ctx))
        }
        "pshufb" => {
            if args.len() != 2 || !matches!(dst.size, 8 | 16) {
                return None;
            }
            let (src, ctl) = (args[0], args[1]);
            if src.size != dst.size || ctl.size != dst.size {
                return None;
            }
            Some(lower_pshufb(dst, src, ctl, ctx))
        }
        "a64_TBL" => {
            if args.len() != 3 || !matches!(dst.size, 8 | 16) {
                return None;
            }
            let (fallback, tbl, idx) = (args[0], args[1], args[2]);
            if fallback.size != dst.size || tbl.size != 16 || idx.size != dst.size {
                return None;
            }
            Some(lower_a64_tbl1(dst, fallback, tbl, idx, ctx))
        }
        "NEON_ext" => {
            if !(3..=4).contains(&args.len()) || !matches!(dst.size, 8 | 16) {
                return None;
            }
            let (rn, rm) = (args[0], args[1]);
            if rn.size != dst.size || rm.size != dst.size {
                return None;
            }
            let index = ctx.const_u64(args[2])? as usize;
            Some(lower_neon_ext(dst, rn, rm, index, ctx))
        }
        "NEON_rev16" | "NEON_rev32" | "NEON_rev64" => {
            if args.len() != 2 || !matches!(dst.size, 8 | 16) || args[0].size != dst.size {
                return None;
            }
            let container = match name {
                "NEON_rev16" => 2,
                "NEON_rev32" => 4,
                _ => 8,
            };
            let elem = ctx.const_u64(args[1])? as usize;
            if !matches!(elem, 1 | 2 | 4) || elem >= container {
                return None;
            }
            Some(lower_neon_rev(dst, args[0], container, elem, ctx))
        }
        "NEON_umaxv" | "NEON_uminv" | "NEON_smaxv" | "NEON_sminv" => {
            if args.len() != 2 || !is_scalar_size(dst.size) || !matches!(args[0].size, 8 | 16) {
                return None;
            }
            let elem = ctx.const_u64(args[1])? as usize;
            if !matches!(elem, 1 | 2 | 4 | 8) || elem > args[0].size as usize {
                return None;
            }
            let is_max = name.contains("max");
            let is_signed = name.starts_with("NEON_s");
            Some(lower_neon_reduce_minmax(
                dst, args[0], elem, is_max, is_signed, ctx,
            ))
        }
        _ => crypto::try_lower_a64_sha_callother(name, dst, pinst, ctx),
    }
}

fn c64(value: u64) -> OptOperand {
    OptOperand::Const { value, size: 8 }
}

fn c32(value: u64) -> OptOperand {
    OptOperand::Const { value, size: 4 }
}

fn lower_unary_bitop(
    op: PcodeOp,
    dst: Varnode,
    src: Varnode,
    ctx: &mut SimdCtx<'_>,
) -> Result<Vec<OptOp>, &'static str> {
    let s = map_operand(src, ctx.isa, ctx.comps, ctx.min_regs)?;
    let d = map_dest(dst, ctx.isa, ctx.comps, ctx.min_regs)?;
    let mut ops = Vec::with_capacity(2);
    if s.size() == d.size() {
        ops.push(alu1(op, d, s));
    } else {
        let tmp = alloc_u(ctx.uniq_end, s.size())?;
        ops.push(alu1(op, tmp, s));
        if d.size() > s.size() {
            ops.push(alu1(PcodeOp::IntZExt, d, tmp.as_operand()));
        } else {
            ops.push(OptOp::SubPiece {
                dst: d,
                src: tmp.as_operand(),
                byte_offset: 0,
            });
        }
    }
    Ok(ops)
}

fn emit_movmsk_u64(
    ops: &mut Vec<OptOp>,
    q: OptOperand,
    uniq_end: &mut usize,
) -> Result<OptOperand, &'static str> {
    const SIGN_BITS: u64 = 0x8080_8080_8080_8080;
    const PACK_MAGIC: u64 = 0x0102_0408_1020_4080;
    let hi = alloc_u64(uniq_end)?;
    let bits = alloc_u64(uniq_end)?;
    let prod = alloc_u64(uniq_end)?;
    let out = alloc_u64(uniq_end)?;
    ops.extend([
        alu2(PcodeOp::IntAnd, hi, q, c64(SIGN_BITS)),
        alu2(PcodeOp::IntRight, bits, hi.as_operand(), c32(7)),
        alu2(PcodeOp::IntMult, prod, bits.as_operand(), c64(PACK_MAGIC)),
        alu2(PcodeOp::IntRight, out, prod.as_operand(), c32(56)),
    ]);
    Ok(out.as_operand())
}

fn lower_pmovmskb(
    dst: Varnode,
    src: Varnode,
    ctx: &mut SimdCtx<'_>,
) -> Result<Vec<OptOp>, &'static str> {
    let mut ops = Vec::with_capacity(12);
    let q0 = ctx.read_slice(src, 0, 8, "pmovmskb src")?;
    let m0 = emit_movmsk_u64(&mut ops, q0, ctx.uniq_end)?;
    let combined = if src.size == 16 {
        let q1 = ctx.read_slice(src, 8, 8, "pmovmskb src")?;
        let m1 = emit_movmsk_u64(&mut ops, q1, ctx.uniq_end)?;
        let m1s = alloc_u64(ctx.uniq_end)?;
        let res = alloc_u64(ctx.uniq_end)?;
        ops.push(alu2(PcodeOp::IntLeft, m1s, m1, c32(8)));
        ops.push(alu2(PcodeOp::IntOr, res, m0, m1s.as_operand()));
        res.as_operand()
    } else {
        m0
    };
    let d = map_dest(dst, ctx.isa, ctx.comps, ctx.min_regs)?;
    if d.size() == 8 {
        ops.push(alu1(PcodeOp::Copy, d, combined));
    } else {
        ops.push(OptOp::SubPiece {
            dst: d,
            src: combined,
            byte_offset: 0,
        });
    }
    Ok(ops)
}

fn lower_pcmpeq(
    dst: Varnode,
    a: Varnode,
    b: Varnode,
    elem: usize,
    ctx: &mut SimdCtx<'_>,
) -> Result<Vec<OptOp>, &'static str> {
    let qwords = (dst.size / 8) as usize;
    let mut ops = Vec::with_capacity(qwords * 10);
    let mut temps = Vec::with_capacity(qwords);
    let mut dsts = Vec::with_capacity(qwords);
    for qi in 0..qwords {
        let off = (qi * 8) as u32;
        let aq = ctx.read_slice(a, off, 8, "pcmpeq a")?;
        let bq = ctx.read_slice(b, off, 8, "pcmpeq b")?;
        let dq = ctx.write_slice(dst, off, 8, "pcmpeq dst")?;
        let out = if elem == 8 {
            let eq = alloc_u(ctx.uniq_end, 1)?;
            let ext = alloc_u64(ctx.uniq_end)?;
            let mask = alloc_u64(ctx.uniq_end)?;
            ops.extend([
                alu2(PcodeOp::IntEqual, eq, aq, bq),
                alu1(PcodeOp::IntZExt, ext, eq.as_operand()),
                alu2(PcodeOp::IntSub, mask, c64(0), ext.as_operand()),
            ]);
            mask
        } else {
            let bits = (elem * 8) as u64;
            let hi_lane = 1u64 << (bits - 1);
            let lo_lane = hi_lane - 1;
            let hi_m = repeat_lane_mask(elem, hi_lane);
            let lo_m = repeat_lane_mask(elem, lo_lane);
            let diff = alloc_u64(ctx.uniq_end)?;
            let lo = alloc_u64(ctx.uniq_end)?;
            let carried = alloc_u64(ctx.uniq_end)?;
            let nz = alloc_u64(ctx.uniq_end)?;
            let inv = alloc_u64(ctx.uniq_end)?;
            let eq_hi = alloc_u64(ctx.uniq_end)?;
            let eq_lo = alloc_u64(ctx.uniq_end)?;
            let eq_sub = alloc_u64(ctx.uniq_end)?;
            let mask = alloc_u64(ctx.uniq_end)?;
            ops.extend([
                alu2(PcodeOp::IntXor, diff, aq, bq),
                alu2(PcodeOp::IntAnd, lo, diff.as_operand(), c64(lo_m)),
                alu2(PcodeOp::IntAdd, carried, lo.as_operand(), c64(lo_m)),
                alu2(PcodeOp::IntOr, nz, diff.as_operand(), carried.as_operand()),
                alu1(PcodeOp::IntNegate, inv, nz.as_operand()),
                alu2(PcodeOp::IntAnd, eq_hi, inv.as_operand(), c64(hi_m)),
                alu2(PcodeOp::IntRight, eq_lo, eq_hi.as_operand(), c32(bits - 1)),
                alu2(
                    PcodeOp::IntSub,
                    eq_sub,
                    eq_hi.as_operand(),
                    eq_lo.as_operand(),
                ),
                alu2(
                    PcodeOp::IntOr,
                    mask,
                    eq_sub.as_operand(),
                    eq_hi.as_operand(),
                ),
            ]);
            mask
        };
        temps.push(out.as_operand());
        dsts.push(dq);
    }
    for (dq, tv) in dsts.into_iter().zip(temps) {
        ops.push(alu1(PcodeOp::Copy, dq, tv));
    }
    Ok(ops)
}

fn lower_psra_const(
    dst: Varnode,
    src: Varnode,
    elem: usize,
    k: u64,
    ctx: &mut SimdCtx<'_>,
) -> Result<Vec<OptOp>, &'static str> {
    let lanes = (dst.size as usize) / elem;
    let bits = (elem * 8) as u64;
    let shift = k.min(bits - 1);
    let mut ops = Vec::with_capacity(lanes * 2);
    let mut temps = Vec::with_capacity(lanes);
    let mut dsts = Vec::with_capacity(lanes);
    for i in 0..lanes {
        let off = (i * elem) as u32;
        let sv = ctx.read_slice(src, off, elem as u32, "psra src")?;
        let dv = ctx.write_slice(dst, off, elem as u32, "psra dst")?;
        let tv = alloc_u(ctx.uniq_end, elem as u8)?;
        if shift == 0 {
            ops.push(alu1(PcodeOp::Copy, tv, sv));
        } else {
            ops.push(alu2(PcodeOp::IntSRight, tv, sv, c32(shift)));
        }
        temps.push(tv.as_operand());
        dsts.push(dv);
    }
    for (dv, tv) in dsts.into_iter().zip(temps) {
        ops.push(alu1(PcodeOp::Copy, dv, tv));
    }
    Ok(ops)
}

fn lower_pbyte_shift_const(
    dst: Varnode,
    src: Varnode,
    left: bool,
    k: u64,
    ctx: &mut SimdCtx<'_>,
) -> Result<Vec<OptOp>, &'static str> {
    let mut ops = Vec::with_capacity(8);
    let d0 = ctx.write_slice(dst, 0, 8, "pbyte dst")?;
    let d1 = ctx.write_slice(dst, 8, 8, "pbyte dst")?;
    if k >= 16 {
        ops.push(alu1(PcodeOp::Copy, d0, c64(0)));
        ops.push(alu1(PcodeOp::Copy, d1, c64(0)));
        return Ok(ops);
    }
    let s0 = ctx.read_slice(src, 0, 8, "pbyte src")?;
    let s1 = ctx.read_slice(src, 8, 8, "pbyte src")?;
    let t0 = alloc_u64(ctx.uniq_end)?;
    let t1 = alloc_u64(ctx.uniq_end)?;
    if k == 0 {
        ops.push(alu1(PcodeOp::Copy, t0, s0));
        ops.push(alu1(PcodeOp::Copy, t1, s1));
    } else if left {
        if k >= 8 {
            let sh = (k - 8) * 8;
            ops.push(alu1(PcodeOp::Copy, t0, c64(0)));
            if sh == 0 {
                ops.push(alu1(PcodeOp::Copy, t1, s0));
            } else {
                ops.push(alu2(PcodeOp::IntLeft, t1, s0, c32(sh)));
            }
        } else {
            let sh = k * 8;
            let carry = alloc_u64(ctx.uniq_end)?;
            let hi = alloc_u64(ctx.uniq_end)?;
            ops.extend([
                alu2(PcodeOp::IntLeft, t0, s0, c32(sh)),
                alu2(PcodeOp::IntLeft, hi, s1, c32(sh)),
                alu2(PcodeOp::IntRight, carry, s0, c32(64 - sh)),
                alu2(PcodeOp::IntOr, t1, hi.as_operand(), carry.as_operand()),
            ]);
        }
    } else if k >= 8 {
        let sh = (k - 8) * 8;
        if sh == 0 {
            ops.push(alu1(PcodeOp::Copy, t0, s1));
        } else {
            ops.push(alu2(PcodeOp::IntRight, t0, s1, c32(sh)));
        }
        ops.push(alu1(PcodeOp::Copy, t1, c64(0)));
    } else {
        let sh = k * 8;
        let carry = alloc_u64(ctx.uniq_end)?;
        let lo = alloc_u64(ctx.uniq_end)?;
        ops.extend([
            alu2(PcodeOp::IntRight, lo, s0, c32(sh)),
            alu2(PcodeOp::IntLeft, carry, s1, c32(64 - sh)),
            alu2(PcodeOp::IntOr, t0, lo.as_operand(), carry.as_operand()),
            alu2(PcodeOp::IntRight, t1, s1, c32(sh)),
        ]);
    }
    ops.push(alu1(PcodeOp::Copy, d0, t0.as_operand()));
    ops.push(alu1(PcodeOp::Copy, d1, t1.as_operand()));
    Ok(ops)
}

fn lower_pshufd(
    dst: Varnode,
    src: Varnode,
    imm: u8,
    ctx: &mut SimdCtx<'_>,
) -> Result<Vec<OptOp>, &'static str> {
    let mut ops = Vec::with_capacity(8);
    let mut temps = Vec::with_capacity(4);
    let mut dsts = Vec::with_capacity(4);
    for i in 0..4u32 {
        let sel = u32::from((imm >> (i * 2)) & 3);
        let sv = ctx.read_slice(src, sel * 4, 4, "pshufd src")?;
        let dv = ctx.write_slice(dst, i * 4, 4, "pshufd dst")?;
        let tv = alloc_u(ctx.uniq_end, 4)?;
        ops.push(alu1(PcodeOp::Copy, tv, sv));
        temps.push(tv.as_operand());
        dsts.push(dv);
    }
    for (dv, tv) in dsts.into_iter().zip(temps) {
        ops.push(alu1(PcodeOp::Copy, dv, tv));
    }
    Ok(ops)
}

fn lower_pshuf_words(
    dst: Varnode,
    src: Varnode,
    imm: u8,
    high: bool,
    ctx: &mut SimdCtx<'_>,
) -> Result<Vec<OptOp>, &'static str> {
    let mut ops = Vec::with_capacity(12);
    let (shuf_base, pass_base) = if high { (8u32, 0u32) } else { (0u32, 8u32) };
    let pass_s = ctx.read_slice(src, pass_base, 8, "pshufw src")?;
    let pass_d = ctx.write_slice(dst, pass_base, 8, "pshufw dst")?;
    let pass_t = alloc_u64(ctx.uniq_end)?;
    ops.push(alu1(PcodeOp::Copy, pass_t, pass_s));
    let mut temps = Vec::with_capacity(4);
    let mut dsts = Vec::with_capacity(4);
    for i in 0..4u32 {
        let sel = u32::from((imm >> (i * 2)) & 3);
        let sv = ctx.read_slice(src, shuf_base + sel * 2, 2, "pshufw src")?;
        let dv = ctx.write_slice(dst, shuf_base + i * 2, 2, "pshufw dst")?;
        let tv = alloc_u(ctx.uniq_end, 2)?;
        ops.push(alu1(PcodeOp::Copy, tv, sv));
        temps.push(tv.as_operand());
        dsts.push(dv);
    }
    ops.push(alu1(PcodeOp::Copy, pass_d, pass_t.as_operand()));
    for (dv, tv) in dsts.into_iter().zip(temps) {
        ops.push(alu1(PcodeOp::Copy, dv, tv));
    }
    Ok(ops)
}

fn lower_punpck(
    dst: Varnode,
    a: Varnode,
    b: Varnode,
    elem: usize,
    high: bool,
    ctx: &mut SimdCtx<'_>,
) -> Result<Vec<OptOp>, &'static str> {
    let total = dst.size as usize;
    let half = total / 2;
    let src_off = if high { half } else { 0 };
    let pairs = half / elem;
    let mut ops = Vec::with_capacity(pairs * 4);
    let mut temps = Vec::with_capacity(pairs * 2);
    let mut dsts = Vec::with_capacity(pairs * 2);
    for i in 0..pairs {
        let s = (src_off + i * elem) as u32;
        let d0 = (i * 2 * elem) as u32;
        let d1 = d0 + elem as u32;
        let av = ctx.read_slice(a, s, elem as u32, "punpck a")?;
        let bv = ctx.read_slice(b, s, elem as u32, "punpck b")?;
        let dd0 = ctx.write_slice(dst, d0, elem as u32, "punpck dst")?;
        let dd1 = ctx.write_slice(dst, d1, elem as u32, "punpck dst")?;
        let t0 = alloc_u(ctx.uniq_end, elem as u8)?;
        let t1 = alloc_u(ctx.uniq_end, elem as u8)?;
        ops.push(alu1(PcodeOp::Copy, t0, av));
        ops.push(alu1(PcodeOp::Copy, t1, bv));
        temps.push(t0.as_operand());
        temps.push(t1.as_operand());
        dsts.push(dd0);
        dsts.push(dd1);
    }
    for (dv, tv) in dsts.into_iter().zip(temps) {
        ops.push(alu1(PcodeOp::Copy, dv, tv));
    }
    Ok(ops)
}

fn emit_select_byte_16(
    ops: &mut Vec<OptOp>,
    tbl_lo: OptOperand,
    tbl_hi: Option<OptOperand>,
    idx_byte_u64: OptOperand,
    uniq_end: &mut usize,
) -> Result<OptOperand, &'static str> {
    let low3 = alloc_u64(uniq_end)?;
    let sh = alloc_u64(uniq_end)?;
    let r_lo = alloc_u64(uniq_end)?;
    let b_lo = alloc_u64(uniq_end)?;
    ops.extend([
        alu2(PcodeOp::IntAnd, low3, idx_byte_u64, c64(7)),
        alu2(PcodeOp::IntLeft, sh, low3.as_operand(), c32(3)),
        alu2(PcodeOp::IntRight, r_lo, tbl_lo, sh.as_operand()),
        alu2(PcodeOp::IntAnd, b_lo, r_lo.as_operand(), c64(0xFF)),
    ]);
    let Some(hi_op) = tbl_hi else {
        return Ok(b_lo.as_operand());
    };
    let r_hi = alloc_u64(uniq_end)?;
    let b_hi = alloc_u64(uniq_end)?;
    let bit3 = alloc_u64(uniq_end)?;
    let is_hi = alloc_u(uniq_end, 1)?;
    let is_hi_u = alloc_u64(uniq_end)?;
    let mask_hi = alloc_u64(uniq_end)?;
    let diff = alloc_u64(uniq_end)?;
    let masked = alloc_u64(uniq_end)?;
    let sel = alloc_u64(uniq_end)?;
    ops.extend([
        alu2(PcodeOp::IntRight, r_hi, hi_op, sh.as_operand()),
        alu2(PcodeOp::IntAnd, b_hi, r_hi.as_operand(), c64(0xFF)),
        alu2(PcodeOp::IntAnd, bit3, idx_byte_u64, c64(8)),
        alu2(PcodeOp::IntNotEqual, is_hi, bit3.as_operand(), c64(0)),
        alu1(PcodeOp::IntZExt, is_hi_u, is_hi.as_operand()),
        alu2(PcodeOp::IntSub, mask_hi, c64(0), is_hi_u.as_operand()),
        alu2(PcodeOp::IntXor, diff, b_lo.as_operand(), b_hi.as_operand()),
        alu2(
            PcodeOp::IntAnd,
            masked,
            diff.as_operand(),
            mask_hi.as_operand(),
        ),
        alu2(PcodeOp::IntXor, sel, b_lo.as_operand(), masked.as_operand()),
    ]);
    Ok(sel.as_operand())
}

fn lower_pshufb(
    dst: Varnode,
    src: Varnode,
    ctl: Varnode,
    ctx: &mut SimdCtx<'_>,
) -> Result<Vec<OptOp>, &'static str> {
    let total = dst.size as usize;
    let qwords = total / 8;
    let s0 = ctx.read_slice(src, 0, 8, "pshufb src")?;
    let s1 = if total == 16 {
        Some(ctx.read_slice(src, 8, 8, "pshufb src")?)
    } else {
        None
    };
    let mut ops = Vec::with_capacity(total * 16);
    let mut temps = Vec::with_capacity(qwords);
    let mut dsts = Vec::with_capacity(qwords);
    for qi in 0..qwords {
        let cq = ctx.read_slice(ctl, (qi * 8) as u32, 8, "pshufb ctl")?;
        let dq = ctx.write_slice(dst, (qi * 8) as u32, 8, "pshufb dst")?;
        let mut acc: Option<OptOperand> = None;
        for bi in 0..8u64 {
            let shifted_c = if bi == 0 {
                cq
            } else {
                let t = alloc_u64(ctx.uniq_end)?;
                ops.push(alu2(PcodeOp::IntRight, t, cq, c32(bi * 8)));
                t.as_operand()
            };
            let picked = emit_select_byte_16(&mut ops, s0, s1, shifted_c, ctx.uniq_end)?;
            let bit7 = alloc_u64(ctx.uniq_end)?;
            let keep_b = alloc_u(ctx.uniq_end, 1)?;
            let keep_u = alloc_u64(ctx.uniq_end)?;
            let keep_m = alloc_u64(ctx.uniq_end)?;
            let val = alloc_u64(ctx.uniq_end)?;
            ops.extend([
                alu2(PcodeOp::IntAnd, bit7, shifted_c, c64(0x80)),
                alu2(PcodeOp::IntEqual, keep_b, bit7.as_operand(), c64(0)),
                alu1(PcodeOp::IntZExt, keep_u, keep_b.as_operand()),
                alu2(PcodeOp::IntSub, keep_m, c64(0), keep_u.as_operand()),
                alu2(PcodeOp::IntAnd, val, picked, keep_m.as_operand()),
            ]);
            let placed = if bi == 0 {
                val.as_operand()
            } else {
                let p = alloc_u64(ctx.uniq_end)?;
                ops.push(alu2(PcodeOp::IntLeft, p, val.as_operand(), c32(bi * 8)));
                p.as_operand()
            };
            acc = Some(match acc {
                None => placed,
                Some(prev) => {
                    let next = alloc_u64(ctx.uniq_end)?;
                    ops.push(alu2(PcodeOp::IntOr, next, prev, placed));
                    next.as_operand()
                }
            });
        }
        if let Some(av) = acc {
            temps.push(av);
            dsts.push(dq);
        }
    }
    for (dq, tv) in dsts.into_iter().zip(temps) {
        ops.push(alu1(PcodeOp::Copy, dq, tv));
    }
    Ok(ops)
}

fn lower_a64_tbl1(
    dst: Varnode,
    fallback: Varnode,
    tbl: Varnode,
    idx: Varnode,
    ctx: &mut SimdCtx<'_>,
) -> Result<Vec<OptOp>, &'static str> {
    let qwords = (dst.size / 8) as usize;
    let t0 = ctx.read_slice(tbl, 0, 8, "tbl src")?;
    let t1 = ctx.read_slice(tbl, 8, 8, "tbl src")?;
    let mut ops = Vec::with_capacity(qwords * 140);
    let mut temps = Vec::with_capacity(qwords);
    let mut dsts = Vec::with_capacity(qwords);
    for qi in 0..qwords {
        let off = (qi * 8) as u32;
        let iq = ctx.read_slice(idx, off, 8, "tbl idx")?;
        let fq = ctx.read_slice(fallback, off, 8, "tbl fb")?;
        let dq = ctx.write_slice(dst, off, 8, "tbl dst")?;
        let mut acc: Option<OptOperand> = None;
        for bi in 0..8u64 {
            let shifted_i = if bi == 0 {
                iq
            } else {
                let t = alloc_u64(ctx.uniq_end)?;
                ops.push(alu2(PcodeOp::IntRight, t, iq, c32(bi * 8)));
                t.as_operand()
            };
            let picked = emit_select_byte_16(&mut ops, t0, Some(t1), shifted_i, ctx.uniq_end)?;
            let hi_nib = alloc_u64(ctx.uniq_end)?;
            let in_rng = alloc_u(ctx.uniq_end, 1)?;
            let in_u = alloc_u64(ctx.uniq_end)?;
            let in_m = alloc_u64(ctx.uniq_end)?;
            let fb_sh = if bi == 0 {
                fq
            } else {
                let t = alloc_u64(ctx.uniq_end)?;
                ops.push(alu2(PcodeOp::IntRight, t, fq, c32(bi * 8)));
                t.as_operand()
            };
            let fb_b = alloc_u64(ctx.uniq_end)?;
            let diff = alloc_u64(ctx.uniq_end)?;
            let md = alloc_u64(ctx.uniq_end)?;
            let val = alloc_u64(ctx.uniq_end)?;
            ops.extend([
                alu2(PcodeOp::IntAnd, hi_nib, shifted_i, c64(0xF0)),
                alu2(PcodeOp::IntEqual, in_rng, hi_nib.as_operand(), c64(0)),
                alu1(PcodeOp::IntZExt, in_u, in_rng.as_operand()),
                alu2(PcodeOp::IntSub, in_m, c64(0), in_u.as_operand()),
                alu2(PcodeOp::IntAnd, fb_b, fb_sh, c64(0xFF)),
                alu2(PcodeOp::IntXor, diff, fb_b.as_operand(), picked),
                alu2(PcodeOp::IntAnd, md, diff.as_operand(), in_m.as_operand()),
                alu2(PcodeOp::IntXor, val, fb_b.as_operand(), md.as_operand()),
            ]);
            let placed = if bi == 0 {
                val.as_operand()
            } else {
                let p = alloc_u64(ctx.uniq_end)?;
                ops.push(alu2(PcodeOp::IntLeft, p, val.as_operand(), c32(bi * 8)));
                p.as_operand()
            };
            acc = Some(match acc {
                None => placed,
                Some(prev) => {
                    let next = alloc_u64(ctx.uniq_end)?;
                    ops.push(alu2(PcodeOp::IntOr, next, prev, placed));
                    next.as_operand()
                }
            });
        }
        if let Some(av) = acc {
            temps.push(av);
            dsts.push(dq);
        }
    }
    for (dq, tv) in dsts.into_iter().zip(temps) {
        ops.push(alu1(PcodeOp::Copy, dq, tv));
    }
    Ok(ops)
}

fn lower_neon_ext(
    dst: Varnode,
    rn: Varnode,
    rm: Varnode,
    index: usize,
    ctx: &mut SimdCtx<'_>,
) -> Result<Vec<OptOp>, &'static str> {
    let total = dst.size as usize;
    let start = index.min(total);
    let mut ops = Vec::with_capacity(total * 2);
    let mut temps = Vec::with_capacity(total);
    let mut dsts = Vec::with_capacity(total);
    for i in 0..total {
        let pos = start + i;
        let dv = ctx.write_slice(dst, i as u32, 1, "neon_ext dst")?;
        let tv = alloc_u(ctx.uniq_end, 1)?;
        let sv = if pos < total {
            ctx.read_slice(rn, pos as u32, 1, "neon_ext rn")?
        } else {
            ctx.read_slice(rm, (pos - total) as u32, 1, "neon_ext rm")?
        };
        ops.push(alu1(PcodeOp::Copy, tv, sv));
        temps.push(tv.as_operand());
        dsts.push(dv);
    }
    for (dv, tv) in dsts.into_iter().zip(temps) {
        ops.push(alu1(PcodeOp::Copy, dv, tv));
    }
    Ok(ops)
}

fn lower_neon_rev(
    dst: Varnode,
    rn: Varnode,
    container: usize,
    elem: usize,
    ctx: &mut SimdCtx<'_>,
) -> Result<Vec<OptOp>, &'static str> {
    let total = dst.size as usize;
    let count = container / elem;
    let lanes = total / elem;
    let mut ops = Vec::with_capacity(lanes * 2);
    let mut temps = Vec::with_capacity(lanes);
    let mut dsts = Vec::with_capacity(lanes);
    let mut base = 0usize;
    while base + container <= total {
        for i in 0..count {
            let so = (base + i * elem) as u32;
            let doff = (base + (count - 1 - i) * elem) as u32;
            let sv = ctx.read_slice(rn, so, elem as u32, "neon_rev src")?;
            let dv = ctx.write_slice(dst, doff, elem as u32, "neon_rev dst")?;
            let tv = alloc_u(ctx.uniq_end, elem as u8)?;
            ops.push(alu1(PcodeOp::Copy, tv, sv));
            temps.push(tv.as_operand());
            dsts.push(dv);
        }
        base += container;
    }
    for (dv, tv) in dsts.into_iter().zip(temps) {
        ops.push(alu1(PcodeOp::Copy, dv, tv));
    }
    Ok(ops)
}

fn lower_neon_reduce_minmax(
    dst: Varnode,
    rn: Varnode,
    elem: usize,
    is_max: bool,
    is_signed: bool,
    ctx: &mut SimdCtx<'_>,
) -> Result<Vec<OptOp>, &'static str> {
    let lanes = (rn.size as usize) / elem;
    let cmp_op = if is_signed {
        PcodeOp::IntSLess
    } else {
        PcodeOp::IntLess
    };
    let mut ops = Vec::with_capacity(lanes * 6);
    let first = ctx.read_slice(rn, 0, elem as u32, "neon_minmaxv src")?;
    let mut acc = alloc_u(ctx.uniq_end, elem as u8)?;
    ops.push(alu1(PcodeOp::Copy, acc, first));
    for i in 1..lanes {
        let v = ctx.read_slice(rn, (i * elem) as u32, elem as u32, "neon_minmaxv src")?;
        let cond = alloc_u(ctx.uniq_end, 1)?;
        let (lhs, rhs) = if is_max {
            (acc.as_operand(), v)
        } else {
            (v, acc.as_operand())
        };
        ops.push(alu2(cmp_op, cond, lhs, rhs));
        let mask = alloc_u(ctx.uniq_end, elem as u8)?;
        if elem == 1 {
            ops.push(alu2(
                PcodeOp::IntSub,
                mask,
                OptOperand::Const { value: 0, size: 1 },
                cond.as_operand(),
            ));
        } else {
            let ext = alloc_u(ctx.uniq_end, elem as u8)?;
            ops.push(alu1(PcodeOp::IntZExt, ext, cond.as_operand()));
            ops.push(alu2(
                PcodeOp::IntSub,
                mask,
                OptOperand::Const {
                    value: 0,
                    size: elem as u8,
                },
                ext.as_operand(),
            ));
        }
        let diff = alloc_u(ctx.uniq_end, elem as u8)?;
        let md = alloc_u(ctx.uniq_end, elem as u8)?;
        let next = alloc_u(ctx.uniq_end, elem as u8)?;
        ops.extend([
            alu2(PcodeOp::IntXor, diff, acc.as_operand(), v),
            alu2(PcodeOp::IntAnd, md, diff.as_operand(), mask.as_operand()),
            alu2(PcodeOp::IntXor, next, acc.as_operand(), md.as_operand()),
        ]);
        acc = next;
    }
    let d = map_dest(dst, ctx.isa, ctx.comps, ctx.min_regs)?;
    if d.size() == acc.size() {
        ops.push(alu1(PcodeOp::Copy, d, acc.as_operand()));
    } else if d.size() > acc.size() {
        ops.push(alu1(PcodeOp::IntZExt, d, acc.as_operand()));
    } else {
        ops.push(OptOp::SubPiece {
            dst: d,
            src: acc.as_operand(),
            byte_offset: 0,
        });
    }
    Ok(ops)
}
