// SPDX-License-Identifier: MIT OR Apache-2.0
//! EVEX `0F` map execution handlers for AVX-512.

use gndli_core::Address;
use rustc_apfloat::ieee::{Double, Quad, Single};
use rustc_apfloat::{Float, FloatConvert, Round};

use crate::error::EmuExit;
use crate::overlay_handlers::UserOpContext;
use crate::overlay_handlers::avx512::{
    EvexInfo, ap_round, commit_zmm, get_u16, get_u32, get_u64, put_u16, put_u32, put_u64,
    read_src_half, read_src_vec, read_zmm, store_masked_mem, write_k,
};

#[inline]
fn fp_bin_f32(op: u8, x_bits: u32, y_bits: u32, round: Round) -> u32 {
    if op == 0x5d || op == 0x5f {
        let (x, y) = (f32::from_bits(x_bits), f32::from_bits(y_bits));
        let r = if op == 0x5d {
            if x < y { x } else { y }
        } else if x > y {
            x
        } else {
            y
        };
        return r.to_bits();
    }
    if round == Round::NearestTiesToEven {
        let (x, y) = (f32::from_bits(x_bits), f32::from_bits(y_bits));
        return match op {
            0x58 => x + y,
            0x59 => x * y,
            0x5c => x - y,
            _ => x / y,
        }
        .to_bits();
    }
    let (a, b) = (
        Single::from_bits(u128::from(x_bits)),
        Single::from_bits(u128::from(y_bits)),
    );
    let res = match op {
        0x58 => a.add_r(b, round),
        0x59 => a.mul_r(b, round),
        0x5c => a.sub_r(b, round),
        _ => a.div_r(b, round),
    };
    res.value.to_bits() as u32
}

#[inline]
fn fp_bin_f64(op: u8, x_bits: u64, y_bits: u64, round: Round) -> u64 {
    if op == 0x5d || op == 0x5f {
        let (x, y) = (f64::from_bits(x_bits), f64::from_bits(y_bits));
        let r = if op == 0x5d {
            if x < y { x } else { y }
        } else if x > y {
            x
        } else {
            y
        };
        return r.to_bits();
    }
    if round == Round::NearestTiesToEven {
        let (x, y) = (f64::from_bits(x_bits), f64::from_bits(y_bits));
        return match op {
            0x58 => x + y,
            0x59 => x * y,
            0x5c => x - y,
            _ => x / y,
        }
        .to_bits();
    }
    let (a, b) = (
        Double::from_bits(u128::from(x_bits)),
        Double::from_bits(u128::from(y_bits)),
    );
    let res = match op {
        0x58 => a.add_r(b, round),
        0x59 => a.mul_r(b, round),
        0x5c => a.sub_r(b, round),
        _ => a.div_r(b, round),
    };
    res.value.to_bits() as u64
}

#[inline]
fn sqrt_f32_rounded(x_bits: u32, round: Round) -> u32 {
    let x = f32::from_bits(x_bits);
    let r = x.sqrt();
    if round == Round::NearestTiesToEven || !x.is_finite() || x <= 0.0 {
        return r.to_bits();
    }
    let rb = r.to_bits();
    let r64 = f64::from(r);
    match (r64 * r64).total_cmp(&f64::from(x)) {
        core::cmp::Ordering::Greater
            if matches!(round, Round::TowardNegative | Round::TowardZero) =>
        {
            rb - 1
        }
        core::cmp::Ordering::Less if round == Round::TowardPositive => rb + 1,
        _ => rb,
    }
}

#[inline]
fn sqrt_f64_rounded(x_bits: u64, round: Round) -> u64 {
    let x = f64::from_bits(x_bits);
    let r = x.sqrt();
    if round == Round::NearestTiesToEven || !x.is_finite() || x <= 0.0 {
        return r.to_bits();
    }
    let rb = r.to_bits();
    let rq: Quad = Double::from_bits(u128::from(rb)).convert(&mut false).value;
    let xq: Quad = Double::from_bits(u128::from(x_bits))
        .convert(&mut false)
        .value;
    let rem = rq.mul_add_r(rq, -xq, Round::NearestTiesToEven).value;
    if !rem.is_zero() {
        if !rem.is_negative() && matches!(round, Round::TowardNegative | Round::TowardZero) {
            return rb - 1;
        }
        if rem.is_negative() && round == Round::TowardPositive {
            return rb + 1;
        }
    }
    rb
}

#[inline]
const fn is_packed_fp_mov(ev: EvexInfo) -> bool {
    (ev.pp == 0 && !ev.w) || (ev.pp == 1 && ev.w)
}

pub(super) fn exec_evex_0f(ev: EvexInfo, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    match ev.opcode {
        // Loads / reg-reg moves: VMOVUPS/UPD (10), VMOVAPS/APD (28), VMOVDQA32/64 & VMOVDQU* (6F).
        0x10 | 0x28 if is_packed_fp_mov(ev) => {
            let elem = mov_elem_bytes(ev);
            let src = read_src_vec(ev, elem, false, ctx)?;
            commit_zmm(ev.reg, ev.vl, elem, ev, &src, ctx);
            Ok(true)
        }
        0x6f if matches!(ev.pp, 1..=3) => {
            let elem = mov_elem_bytes(ev);
            let src = read_src_vec(ev, elem, false, ctx)?;
            commit_zmm(ev.reg, ev.vl, elem, ev, &src, ctx);
            Ok(true)
        }
        // Stores / reg-reg moves: VMOVUPS/UPD (11), VMOVAPS/APD (29), VMOVDQA32/64 & VMOVDQU* (7F).
        0x11 | 0x29 if is_packed_fp_mov(ev) => {
            let elem = mov_elem_bytes(ev);
            let src = read_zmm(ctx.cpu, ctx.isa, ev.reg);
            if ev.has_mem() {
                store_masked_mem(ev, elem, &src, ctx)?;
            } else {
                commit_zmm(ev.rm_vec, ev.vl, elem, ev, &src, ctx);
            }
            Ok(true)
        }
        0x7f if matches!(ev.pp, 1..=3) => {
            let elem = mov_elem_bytes(ev);
            let src = read_zmm(ctx.cpu, ctx.isa, ev.reg);
            if ev.has_mem() {
                store_masked_mem(ev, elem, &src, ctx)?;
            } else {
                commit_zmm(ev.rm_vec, ev.vl, elem, ev, &src, ctx);
            }
            Ok(true)
        }
        // FP binary arithmetic: VADD/VMUL/VSUB/VMIN/VDIV/VMAX PS/PD.
        0x58 | 0x59 | 0x5c | 0x5d | 0x5e | 0x5f if is_packed_fp_mov(ev) => {
            let is_f64 = ev.w && ev.pp == 1;
            let elem = if is_f64 { 8 } else { 4 };
            let round = ap_round(ev, ctx.cpu.fp.rounding_mode);
            let a = read_zmm(ctx.cpu, ctx.isa, ev.nds);
            let b = read_src_vec(ev, elem, true, ctx)?;
            let mut out = [0u8; 64];
            if is_f64 {
                for i in 0..(ev.vl / 8) {
                    put_u64(
                        &mut out,
                        i,
                        fp_bin_f64(ev.opcode, get_u64(&a, i), get_u64(&b, i), round),
                    );
                }
            } else {
                for i in 0..(ev.vl / 4) {
                    put_u32(
                        &mut out,
                        i,
                        fp_bin_f32(ev.opcode, get_u32(&a, i), get_u32(&b, i), round),
                    );
                }
            }
            commit_zmm(ev.reg, ev.vl, elem, ev, &out, ctx);
            Ok(true)
        }
        // VSQRTPS / VSQRTPD.
        0x51 if is_packed_fp_mov(ev) => {
            let is_f64 = ev.w && ev.pp == 1;
            let elem = if is_f64 { 8 } else { 4 };
            let round = ap_round(ev, ctx.cpu.fp.rounding_mode);
            let src = read_src_vec(ev, elem, true, ctx)?;
            let mut out = [0u8; 64];
            if is_f64 {
                for i in 0..(ev.vl / 8) {
                    put_u64(&mut out, i, sqrt_f64_rounded(get_u64(&src, i), round));
                }
            } else {
                for i in 0..(ev.vl / 4) {
                    put_u32(&mut out, i, sqrt_f32_rounded(get_u32(&src, i), round));
                }
            }
            commit_zmm(ev.reg, ev.vl, elem, ev, &out, ctx);
            Ok(true)
        }
        // Integer ADD/SUB/MULW/BITWISE.
        0xd4 | 0xd5 | 0xdb | 0xdf | 0xeb | 0xef | 0xf8..=0xfe if ev.pp == 1 => {
            exec_evex_int_alu(ev, ctx)
        }
        // Shift by immediate (`71`/`72`/`73`).
        0x71..=0x73 if ev.pp == 1 => exec_evex_shift_imm(ev, ctx),
        // Shift by XMM count (`d1`/`d2`/`d3`/`e1`/`e2`/`f1`/`f2`/`f3`).
        0xd1..=0xd3 | 0xe1 | 0xe2 | 0xf1..=0xf3 if ev.pp == 1 => exec_evex_shift_xmm(ev, ctx),
        // VPCMPEQ/VPCMPGT B/W/D -> k mask.
        0x64..=0x66 | 0x74..=0x76 if ev.pp == 1 => exec_evex_pcmp_fixed(ev, ctx),
        // VCMPPS / VCMPPD -> k mask.
        0xc2 if ev.pp <= 1 => exec_evex_vcmp_fp(ev, ctx),
        // VPSHUFD / VPSHUFLW / VPSHUFHW.
        0x70 => exec_evex_pshuf(ev, ctx),
        // VSHUFPS / VSHUFPD.
        0xc6 if ev.pp <= 1 => exec_evex_vshuf_fp(ev, ctx),
        // Conversions (`5a`, `5b`, `78`, `79`, `7a`, `7b`, `e6`).
        0x5a | 0x5b | 0x78..=0x7b | 0xe6 => exec_evex_cvt(ev, ctx),
        _ => Ok(false),
    }
}

#[inline]
const fn mov_elem_bytes(ev: EvexInfo) -> usize {
    match (ev.opcode, ev.pp, ev.w) {
        (0x6f | 0x7f, 3, false) => 1,
        (0x6f | 0x7f, 3, true) => 2,
        (_, _, true) => 8,
        _ => 4,
    }
}

fn exec_evex_int_alu(ev: EvexInfo, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    let elem = match ev.opcode {
        0xf8 | 0xfc => 1,
        0xd5 | 0xf9 | 0xfd => 2,
        0xd4 | 0xfb => 8,
        0xfa | 0xfe => 4,
        _ => {
            if ev.w {
                8
            } else {
                4
            }
        }
    };
    let allow_bcast = elem >= 4;
    let a = read_zmm(ctx.cpu, ctx.isa, ev.nds);
    let b = read_src_vec(ev, elem, allow_bcast, ctx)?;
    let mut out = [0u8; 64];
    match ev.opcode {
        0xfc => {
            for i in 0..ev.vl {
                out[i] = a[i].wrapping_add(b[i]);
            }
        }
        0xf8 => {
            for i in 0..ev.vl {
                out[i] = a[i].wrapping_sub(b[i]);
            }
        }
        0xfd | 0xf9 | 0xd5 => {
            for i in 0..(ev.vl / 2) {
                let (x, y) = (get_u16(&a, i), get_u16(&b, i));
                let r = match ev.opcode {
                    0xfd => x.wrapping_add(y),
                    0xf9 => x.wrapping_sub(y),
                    _ => x.wrapping_mul(y),
                };
                put_u16(&mut out, i, r);
            }
        }
        0xfe | 0xfa => {
            for i in 0..(ev.vl / 4) {
                let (x, y) = (get_u32(&a, i), get_u32(&b, i));
                let r = if ev.opcode == 0xfe {
                    x.wrapping_add(y)
                } else {
                    x.wrapping_sub(y)
                };
                put_u32(&mut out, i, r);
            }
        }
        0xd4 | 0xfb => {
            for i in 0..(ev.vl / 8) {
                let (x, y) = (get_u64(&a, i), get_u64(&b, i));
                let r = if ev.opcode == 0xd4 {
                    x.wrapping_add(y)
                } else {
                    x.wrapping_sub(y)
                };
                put_u64(&mut out, i, r);
            }
        }
        0xdb | 0xdf | 0xeb | 0xef => {
            for i in 0..ev.vl {
                out[i] = match ev.opcode {
                    0xdb => a[i] & b[i],
                    0xdf => (!a[i]) & b[i],
                    0xeb => a[i] | b[i],
                    _ => a[i] ^ b[i],
                };
            }
        }
        _ => return Ok(false),
    }
    commit_zmm(ev.reg, ev.vl, elem, ev, &out, ctx);
    Ok(true)
}

fn exec_evex_shift_imm(ev: EvexInfo, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    let sub = (ev.modrm >> 3) & 7;
    let elem = match (ev.opcode, ev.w) {
        (0x71, _) => 2,
        (0x72, true) => 8,
        (0x72, false) => 4,
        (0x73, _) => 8,
        _ => return Ok(false),
    };
    let src = read_src_vec(ev, elem, elem >= 4, ctx)?;
    let cnt = u32::from(ev.imm8);
    let mut out = [0u8; 64];
    match elem {
        2 => {
            for i in 0..(ev.vl / 2) {
                let v = get_u16(&src, i);
                let r = match sub {
                    2 => {
                        if cnt >= 16 {
                            0
                        } else {
                            v >> cnt
                        }
                    }
                    4 => ((v as i16) >> cnt.min(15)) as u16,
                    6 => {
                        if cnt >= 16 {
                            0
                        } else {
                            v << cnt
                        }
                    }
                    _ => return Ok(false),
                };
                put_u16(&mut out, i, r);
            }
        }
        4 => {
            for i in 0..(ev.vl / 4) {
                let v = get_u32(&src, i);
                let r = match sub {
                    0 => v.rotate_right(cnt),
                    1 => v.rotate_left(cnt),
                    2 => {
                        if cnt >= 32 {
                            0
                        } else {
                            v >> cnt
                        }
                    }
                    4 => ((v as i32) >> cnt.min(31)) as u32,
                    6 => {
                        if cnt >= 32 {
                            0
                        } else {
                            v << cnt
                        }
                    }
                    _ => return Ok(false),
                };
                put_u32(&mut out, i, r);
            }
        }
        _ => {
            for i in 0..(ev.vl / 8) {
                let v = get_u64(&src, i);
                let r = match sub {
                    0 => v.rotate_right(cnt),
                    1 => v.rotate_left(cnt),
                    2 => {
                        if cnt >= 64 {
                            0
                        } else {
                            v >> cnt
                        }
                    }
                    4 => ((v as i64) >> cnt.min(63)) as u64,
                    6 => {
                        if cnt >= 64 {
                            0
                        } else {
                            v << cnt
                        }
                    }
                    _ => return Ok(false),
                };
                put_u64(&mut out, i, r);
            }
        }
    }
    commit_zmm(ev.nds, ev.vl, elem, ev, &out, ctx);
    Ok(true)
}

fn exec_evex_shift_xmm(ev: EvexInfo, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    let elem = match (ev.opcode, ev.w) {
        (0xd1 | 0xe1 | 0xf1, _) => 2,
        (0xd2 | 0xf2, _) | (0xe2, false) => 4,
        (0xd3 | 0xf3, _) | (0xe2, true) => 8,
        _ => return Ok(false),
    };
    let a = read_zmm(ctx.cpu, ctx.isa, ev.nds);
    let cnt = if ev.has_mem() {
        let ea = ev.eff_addr(ctx.cpu, 16);
        let mut b = [0u8; 8];
        ctx.mmu
            .read_bytes(Address::new(ctx.isa.default_space, ea), &mut b)
            .map_err(|f| f.into_emu_exit())?;
        u64::from_le_bytes(b)
    } else {
        let c = read_zmm(ctx.cpu, ctx.isa, ev.rm_vec);
        get_u64(&c, 0)
    };
    let is_left = ev.opcode >= 0xf1;
    let is_arith = (0xe1..=0xe2).contains(&ev.opcode);
    let mut out = [0u8; 64];
    match elem {
        2 => {
            for i in 0..(ev.vl / 2) {
                let v = get_u16(&a, i);
                let r = if is_left {
                    if cnt >= 16 { 0 } else { v << cnt }
                } else if is_arith {
                    ((v as i16) >> cnt.min(15)) as u16
                } else if cnt >= 16 {
                    0
                } else {
                    v >> cnt
                };
                put_u16(&mut out, i, r);
            }
        }
        4 => {
            for i in 0..(ev.vl / 4) {
                let v = get_u32(&a, i);
                let r = if is_left {
                    if cnt >= 32 { 0 } else { v << cnt }
                } else if is_arith {
                    ((v as i32) >> cnt.min(31)) as u32
                } else if cnt >= 32 {
                    0
                } else {
                    v >> cnt
                };
                put_u32(&mut out, i, r);
            }
        }
        _ => {
            for i in 0..(ev.vl / 8) {
                let v = get_u64(&a, i);
                let r = if is_left {
                    if cnt >= 64 { 0 } else { v << cnt }
                } else if is_arith {
                    ((v as i64) >> cnt.min(63)) as u64
                } else if cnt >= 64 {
                    0
                } else {
                    v >> cnt
                };
                put_u64(&mut out, i, r);
            }
        }
    }
    commit_zmm(ev.reg, ev.vl, elem, ev, &out, ctx);
    Ok(true)
}

fn exec_evex_pcmp_fixed(ev: EvexInfo, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    let elem = match ev.opcode & 0x0f {
        4 => 1,
        5 => 2,
        6 => 4,
        _ => return Ok(false),
    };
    let is_gt = ev.opcode < 0x70;
    let a = read_zmm(ctx.cpu, ctx.isa, ev.nds);
    let b = read_src_vec(ev, elem, elem >= 4, ctx)?;
    let km = ev.write_mask(ctx.cpu, ctx.isa);
    let mut res = 0u64;
    for i in 0..(ev.vl / elem) {
        if ((km >> i) & 1) == 0 {
            continue;
        }
        let hit = match elem {
            1 => {
                if is_gt {
                    (a[i] as i8) > (b[i] as i8)
                } else {
                    a[i] == b[i]
                }
            }
            2 => {
                if is_gt {
                    (get_u16(&a, i) as i16) > (get_u16(&b, i) as i16)
                } else {
                    get_u16(&a, i) == get_u16(&b, i)
                }
            }
            _ => {
                if is_gt {
                    (get_u32(&a, i) as i32) > (get_u32(&b, i) as i32)
                } else {
                    get_u32(&a, i) == get_u32(&b, i)
                }
            }
        };
        if hit {
            res |= 1u64 << i;
        }
    }
    write_k(ctx.cpu, ctx.isa, ev.reg & 7, res);
    Ok(true)
}

fn eval_fp_cmp_pred(pred: u8, ord: Option<core::cmp::Ordering>) -> bool {
    use core::cmp::Ordering::{Equal, Greater, Less};
    match pred & 0x1f {
        0x00 | 0x10 => ord == Some(Equal),
        0x01 | 0x11 => ord == Some(Less),
        0x02 | 0x12 => matches!(ord, Some(Less | Equal)),
        0x03 | 0x13 => ord.is_none(),
        0x04 | 0x14 => ord != Some(Equal),
        0x05 | 0x15 => !matches!(ord, Some(Less)),
        0x06 | 0x16 => !matches!(ord, Some(Less | Equal)),
        0x07 | 0x17 => ord.is_some(),
        0x08 | 0x18 => matches!(ord, None | Some(Equal)),
        0x09 | 0x19 => matches!(ord, None | Some(Less)),
        0x0a | 0x1a => matches!(ord, None | Some(Less | Equal)),
        0x0b | 0x1b => false,
        0x0c | 0x1c => matches!(ord, Some(Less | Greater)),
        0x0d | 0x1d => matches!(ord, Some(Greater | Equal)),
        0x0e | 0x1e => ord == Some(Greater),
        _ => true,
    }
}

fn exec_evex_vcmp_fp(ev: EvexInfo, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    let is_f64 = ev.w && ev.pp == 1;
    let elem = if is_f64 { 8 } else { 4 };
    let a = read_zmm(ctx.cpu, ctx.isa, ev.nds);
    let b = read_src_vec(ev, elem, true, ctx)?;
    let km = ev.write_mask(ctx.cpu, ctx.isa);
    let mut res = 0u64;
    for i in 0..(ev.vl / elem) {
        if ((km >> i) & 1) == 0 {
            continue;
        }
        let ord = if is_f64 {
            f64::from_bits(get_u64(&a, i)).partial_cmp(&f64::from_bits(get_u64(&b, i)))
        } else {
            f32::from_bits(get_u32(&a, i)).partial_cmp(&f32::from_bits(get_u32(&b, i)))
        };
        if eval_fp_cmp_pred(ev.imm8, ord) {
            res |= 1u64 << i;
        }
    }
    write_k(ctx.cpu, ctx.isa, ev.reg & 7, res);
    Ok(true)
}

fn exec_evex_pshuf(ev: EvexInfo, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    if ev.pp == 1 && !ev.w {
        let src = read_src_vec(ev, 4, true, ctx)?;
        let mut out = [0u8; 64];
        for blk in 0..(ev.vl / 16) {
            for j in 0..4 {
                let sel = usize::from((ev.imm8 >> (j * 2)) & 3);
                put_u32(&mut out, blk * 4 + j, get_u32(&src, blk * 4 + sel));
            }
        }
        commit_zmm(ev.reg, ev.vl, 4, ev, &out, ctx);
        return Ok(true);
    }
    if ev.pp == 2 || ev.pp == 3 {
        let hi = ev.pp == 2;
        let src = read_src_vec(ev, 2, false, ctx)?;
        let mut out = src;
        for blk in 0..(ev.vl / 16) {
            let base = blk * 8 + if hi { 4 } else { 0 };
            for j in 0..4 {
                let sel = usize::from((ev.imm8 >> (j * 2)) & 3);
                put_u16(&mut out, base + j, get_u16(&src, base + sel));
            }
        }
        commit_zmm(ev.reg, ev.vl, 2, ev, &out, ctx);
        return Ok(true);
    }
    Ok(false)
}

fn exec_evex_vshuf_fp(ev: EvexInfo, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    let is_f64 = ev.w && ev.pp == 1;
    let elem = if is_f64 { 8 } else { 4 };
    let a = read_zmm(ctx.cpu, ctx.isa, ev.nds);
    let b = read_src_vec(ev, elem, true, ctx)?;
    let mut out = [0u8; 64];
    if is_f64 {
        for blk in 0..(ev.vl / 16) {
            let s0 = usize::from((ev.imm8 >> (blk * 2)) & 1);
            let s1 = usize::from((ev.imm8 >> (blk * 2 + 1)) & 1);
            put_u64(&mut out, blk * 2, get_u64(&a, blk * 2 + s0));
            put_u64(&mut out, blk * 2 + 1, get_u64(&b, blk * 2 + s1));
        }
    } else {
        for blk in 0..(ev.vl / 16) {
            let base = blk * 4;
            put_u32(&mut out, base, get_u32(&a, base + usize::from(ev.imm8 & 3)));
            put_u32(
                &mut out,
                base + 1,
                get_u32(&a, base + usize::from((ev.imm8 >> 2) & 3)),
            );
            put_u32(
                &mut out,
                base + 2,
                get_u32(&b, base + usize::from((ev.imm8 >> 4) & 3)),
            );
            put_u32(
                &mut out,
                base + 3,
                get_u32(&b, base + usize::from((ev.imm8 >> 6) & 3)),
            );
        }
    }
    commit_zmm(ev.reg, ev.vl, elem, ev, &out, ctx);
    Ok(true)
}

fn f32_to_i32_round(v: f32, trunc: bool) -> u32 {
    if v.is_nan() || v >= 2_147_483_648.0 || v < -2_147_483_648.0 {
        return 0x8000_0000;
    }
    let r = if trunc {
        v.trunc()
    } else {
        v.round_ties_even()
    };
    (r as i32) as u32
}

fn f32_to_u32_round(v: f32, trunc: bool) -> u32 {
    if v.is_nan() || v < 0.0 || v >= 4_294_967_296.0 {
        return 0xffff_ffff;
    }
    let r = if trunc {
        v.trunc()
    } else {
        v.round_ties_even()
    };
    r as u32
}

fn f64_to_i32_round(v: f64, trunc: bool) -> u32 {
    if v.is_nan() || v >= 2_147_483_648.0 || v < -2_147_483_648.0 {
        return 0x8000_0000;
    }
    let r = if trunc {
        v.trunc()
    } else {
        v.round_ties_even()
    };
    (r as i32) as u32
}

fn f64_to_i64_round(v: f64, trunc: bool) -> u64 {
    if v.is_nan() || v >= 9_223_372_036_854_775_808.0 || v < -9_223_372_036_854_775_808.0 {
        return 0x8000_0000_0000_0000;
    }
    let r = if trunc {
        v.trunc()
    } else {
        v.round_ties_even()
    };
    (r as i64) as u64
}

fn exec_evex_cvt(ev: EvexInfo, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    let mut out = [0u8; 64];
    match (ev.opcode, ev.pp, ev.w) {
        // VCVTDQ2PS (pp=0,w=0), VCVTPS2DQ (pp=1,w=0), VCVTTPS2DQ (pp=2,w=0).
        (0x5b, 0..=2, false) => {
            let src = read_src_vec(ev, 4, true, ctx)?;
            for i in 0..(ev.vl / 4) {
                let res = match ev.pp {
                    0 => ((get_u32(&src, i) as i32) as f32).to_bits(),
                    1 => f32_to_i32_round(f32::from_bits(get_u32(&src, i)), false),
                    _ => f32_to_i32_round(f32::from_bits(get_u32(&src, i)), true),
                };
                put_u32(&mut out, i, res);
            }
            commit_zmm(ev.reg, ev.vl, 4, ev, &out, ctx);
            Ok(true)
        }
        // VCVTQQ2PS (pp=0,w=1): narrows `vl` bytes of i64 -> `vl/2` bytes of f32.
        (0x5b, 0, true) => {
            let src = read_src_vec(ev, 8, true, ctx)?;
            for i in 0..(ev.vl / 8) {
                put_u32(&mut out, i, ((get_u64(&src, i) as i64) as f32).to_bits());
            }
            commit_zmm(ev.reg, ev.vl / 2, 4, ev, &out, ctx);
            Ok(true)
        }
        // VCVTPS2PD (pp=0,w=0): widens `vl/2` bytes of f32 -> `vl` bytes of f64.
        (0x5a, 0, false) => {
            let src = read_src_half(ev, 4, true, ctx)?;
            for i in 0..(ev.vl / 8) {
                put_u64(
                    &mut out,
                    i,
                    f64::from(f32::from_bits(get_u32(&src, i))).to_bits(),
                );
            }
            commit_zmm(ev.reg, ev.vl, 8, ev, &out, ctx);
            Ok(true)
        }
        // VCVTPD2PS (pp=1,w=1): narrows `vl` bytes of f64 -> `vl/2` bytes of f32.
        (0x5a, 1, true) => {
            let src = read_src_vec(ev, 8, true, ctx)?;
            for i in 0..(ev.vl / 8) {
                put_u32(
                    &mut out,
                    i,
                    (f64::from_bits(get_u64(&src, i)) as f32).to_bits(),
                );
            }
            commit_zmm(ev.reg, ev.vl / 2, 4, ev, &out, ctx);
            Ok(true)
        }
        // VCVTTPS2UDQ (78,pp=0,w=0) / VCVTPS2UDQ (79,pp=0,w=0).
        (0x78 | 0x79, 0, false) => {
            let trunc = ev.opcode == 0x78;
            let src = read_src_vec(ev, 4, true, ctx)?;
            for i in 0..(ev.vl / 4) {
                put_u32(
                    &mut out,
                    i,
                    f32_to_u32_round(f32::from_bits(get_u32(&src, i)), trunc),
                );
            }
            commit_zmm(ev.reg, ev.vl, 4, ev, &out, ctx);
            Ok(true)
        }
        // VCVTUDQ2PS (7a,pp=3,w=0).
        (0x7a, 3, false) => {
            let src = read_src_vec(ev, 4, true, ctx)?;
            for i in 0..(ev.vl / 4) {
                put_u32(&mut out, i, (get_u32(&src, i) as f32).to_bits());
            }
            commit_zmm(ev.reg, ev.vl, 4, ev, &out, ctx);
            Ok(true)
        }
        // VCVTUQQ2PD (7a,pp=2,w=1).
        (0x7a, 2, true) => {
            let src = read_src_vec(ev, 8, true, ctx)?;
            for i in 0..(ev.vl / 8) {
                put_u64(&mut out, i, (get_u64(&src, i) as f64).to_bits());
            }
            commit_zmm(ev.reg, ev.vl, 8, ev, &out, ctx);
            Ok(true)
        }
        // VCVTTPD2QQ (7a,pp=1,w=1) / VCVTPD2QQ (7b,pp=1,w=1).
        (0x7a | 0x7b, 1, true) => {
            let trunc = ev.opcode == 0x7a;
            let src = read_src_vec(ev, 8, true, ctx)?;
            for i in 0..(ev.vl / 8) {
                put_u64(
                    &mut out,
                    i,
                    f64_to_i64_round(f64::from_bits(get_u64(&src, i)), trunc),
                );
            }
            commit_zmm(ev.reg, ev.vl, 8, ev, &out, ctx);
            Ok(true)
        }
        // VCVTDQ2PD (e6,pp=2,w=0) / VCVTQQ2PD (e6,pp=2,w=1).
        (0xe6, 2, false) => {
            let src = read_src_half(ev, 4, true, ctx)?;
            for i in 0..(ev.vl / 8) {
                put_u64(&mut out, i, f64::from(get_u32(&src, i) as i32).to_bits());
            }
            commit_zmm(ev.reg, ev.vl, 8, ev, &out, ctx);
            Ok(true)
        }
        (0xe6, 2, true) => {
            let src = read_src_vec(ev, 8, true, ctx)?;
            for i in 0..(ev.vl / 8) {
                put_u64(&mut out, i, (get_u64(&src, i) as i64 as f64).to_bits());
            }
            commit_zmm(ev.reg, ev.vl, 8, ev, &out, ctx);
            Ok(true)
        }
        // VCVTPD2DQ (e6,pp=3,w=1) / VCVTTPD2DQ (e6,pp=1,w=1).
        (0xe6, 1 | 3, true) => {
            let trunc = ev.pp == 1;
            let src = read_src_vec(ev, 8, true, ctx)?;
            for i in 0..(ev.vl / 8) {
                put_u32(
                    &mut out,
                    i,
                    f64_to_i32_round(f64::from_bits(get_u64(&src, i)), trunc),
                );
            }
            commit_zmm(ev.reg, ev.vl / 2, 4, ev, &out, ctx);
            Ok(true)
        }
        _ => Ok(false),
    }
}
