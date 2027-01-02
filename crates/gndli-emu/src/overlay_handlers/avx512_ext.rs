// SPDX-License-Identifier: MIT OR Apache-2.0
//! EVEX `0F38` and `0F3A` map execution handlers for AVX-512.

use gndli_core::Address;

use crate::error::EmuExit;
use crate::overlay_handlers::UserOpContext;
use crate::overlay_handlers::avx512::{
    EvexInfo, ap_round, commit_zmm, fma_f32, fma_f64, get_u16, get_u32, get_u64, put_u32, put_u64,
    read_gpr, read_src_vec, read_zmm, write_k, write_zmm,
};

pub(super) fn exec_evex_0f38(ev: EvexInfo, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    match ev.opcode {
        // Broadcast scalar / subvector: VBROADCASTSS/SD/F32x4/F64x4/I32x4/I64x4, VPBROADCASTB/W/D/Q.
        0x18 | 0x19 | 0x1a | 0x1b | 0x58 | 0x59 | 0x5a | 0x5b | 0x78 | 0x79 if ev.pp == 1 => {
            exec_evex_broadcast(ev, ctx)
        }
        // VPBROADCASTD/Q from GPR (`0F38 7C`).
        0x7c if ev.pp == 1 && !ev.has_mem() => {
            let elem = if ev.w { 8 } else { 4 };
            let v = read_gpr(ctx.cpu, ctx.isa, ev.rm_gpr);
            let mut out = [0u8; 64];
            if ev.w {
                for i in 0..(ev.vl / 8) {
                    put_u64(&mut out, i, v);
                }
            } else {
                for i in 0..(ev.vl / 4) {
                    put_u32(&mut out, i, v as u32);
                }
            }
            commit_zmm(ev.reg, ev.vl, elem, ev, &out, ctx);
            Ok(true)
        }
        // VPMULLD / VPMULLQ.
        0x40 if ev.pp == 1 => {
            let elem = if ev.w { 8 } else { 4 };
            let a = read_zmm(ctx.cpu, ctx.isa, ev.nds);
            let b = read_src_vec(ev, elem, true, ctx)?;
            let mut out = [0u8; 64];
            if ev.w {
                for i in 0..(ev.vl / 8) {
                    put_u64(&mut out, i, get_u64(&a, i).wrapping_mul(get_u64(&b, i)));
                }
            } else {
                for i in 0..(ev.vl / 4) {
                    put_u32(&mut out, i, get_u32(&a, i).wrapping_mul(get_u32(&b, i)));
                }
            }
            commit_zmm(ev.reg, ev.vl, elem, ev, &out, ctx);
            Ok(true)
        }
        // Variable shifts: VPSRLV (45), VPSRAV (46), VPSLLV (47).
        0x45..=0x47 if ev.pp == 1 => {
            let elem = if ev.w { 8 } else { 4 };
            let a = read_zmm(ctx.cpu, ctx.isa, ev.nds);
            let b = read_src_vec(ev, elem, true, ctx)?;
            let mut out = [0u8; 64];
            if ev.w {
                for i in 0..(ev.vl / 8) {
                    let (v, c) = (get_u64(&a, i), get_u64(&b, i));
                    let r = match ev.opcode {
                        0x45 => {
                            if c >= 64 {
                                0
                            } else {
                                v >> c
                            }
                        }
                        0x46 => ((v as i64) >> c.min(63)) as u64,
                        _ => {
                            if c >= 64 {
                                0
                            } else {
                                v << c
                            }
                        }
                    };
                    put_u64(&mut out, i, r);
                }
            } else {
                for i in 0..(ev.vl / 4) {
                    let (v, c) = (get_u32(&a, i), get_u32(&b, i));
                    let r = match ev.opcode {
                        0x45 => {
                            if c >= 32 {
                                0
                            } else {
                                v >> c
                            }
                        }
                        0x46 => ((v as i32) >> c.min(31)) as u32,
                        _ => {
                            if c >= 32 {
                                0
                            } else {
                                v << c
                            }
                        }
                    };
                    put_u32(&mut out, i, r);
                }
            }
            commit_zmm(ev.reg, ev.vl, elem, ev, &out, ctx);
            Ok(true)
        }
        // VFMADD/VFMSUB/VFNMADD/VFNMSUB {132,213,231} PS/PD.
        0x98 | 0x9a | 0x9c | 0x9e | 0xa8 | 0xaa | 0xac | 0xae | 0xb8 | 0xba | 0xbc | 0xbe
            if ev.pp == 1 =>
        {
            exec_evex_fma(ev, ctx)
        }
        // VPTESTM / VPTESTNM B/W/D/Q -> k mask.
        0x26 | 0x27 if ev.pp == 1 || ev.pp == 2 => {
            let elem = match (ev.opcode, ev.w) {
                (0x26, false) => 1,
                (0x26, true) => 2,
                (0x27, false) => 4,
                _ => 8,
            };
            let negated = ev.pp == 2;
            let a = read_zmm(ctx.cpu, ctx.isa, ev.nds);
            let b = read_src_vec(ev, elem, elem >= 4, ctx)?;
            let km = ev.write_mask(ctx.cpu, ctx.isa);
            let mut res = 0u64;
            for i in 0..(ev.vl / elem) {
                if ((km >> i) & 1) == 0 {
                    continue;
                }
                let anded = match elem {
                    1 => u64::from(a[i] & b[i]),
                    2 => u64::from(get_u16(&a, i) & get_u16(&b, i)),
                    4 => u64::from(get_u32(&a, i) & get_u32(&b, i)),
                    _ => get_u64(&a, i) & get_u64(&b, i),
                };
                let bit = if negated { anded == 0 } else { anded != 0 };
                if bit {
                    res |= 1u64 << i;
                }
            }
            write_k(ctx.cpu, ctx.isa, ev.reg & 7, res);
            Ok(true)
        }
        // VPCMPEQQ (29) / VPCMPGTQ (37) -> k mask.
        0x29 | 0x37 if ev.pp == 1 && ev.w => {
            let is_gt = ev.opcode == 0x37;
            let a = read_zmm(ctx.cpu, ctx.isa, ev.nds);
            let b = read_src_vec(ev, 8, true, ctx)?;
            let km = ev.write_mask(ctx.cpu, ctx.isa);
            let mut res = 0u64;
            for i in 0..(ev.vl / 8) {
                if ((km >> i) & 1) == 0 {
                    continue;
                }
                let hit = if is_gt {
                    (get_u64(&a, i) as i64) > (get_u64(&b, i) as i64)
                } else {
                    get_u64(&a, i) == get_u64(&b, i)
                };
                if hit {
                    res |= 1u64 << i;
                }
            }
            write_k(ctx.cpu, ctx.isa, ev.reg & 7, res);
            Ok(true)
        }
        // VPERMPS/PD (16) & VPERMD/Q (36).
        0x16 | 0x36 if ev.pp == 1 => {
            let elem = if ev.w { 8 } else { 4 };
            let idx_v = read_zmm(ctx.cpu, ctx.isa, ev.nds);
            let src = read_src_vec(ev, elem, true, ctx)?;
            let lanes = ev.vl / elem;
            let lmask = lanes - 1;
            let mut out = [0u8; 64];
            if ev.w {
                for i in 0..lanes {
                    let sel = (get_u64(&idx_v, i) as usize) & lmask;
                    put_u64(&mut out, i, get_u64(&src, sel));
                }
            } else {
                for i in 0..lanes {
                    let sel = (get_u32(&idx_v, i) as usize) & lmask;
                    put_u32(&mut out, i, get_u32(&src, sel));
                }
            }
            commit_zmm(ev.reg, ev.vl, elem, ev, &out, ctx);
            Ok(true)
        }
        // VPBLENDMD/Q (64), VBLENDMPS/PD (65), VPBLENDMB/W (66).
        0x64..=0x66 if ev.pp == 1 => {
            let elem = match (ev.opcode, ev.w) {
                (0x66, false) => 1,
                (0x66, true) => 2,
                (_, false) => 4,
                (_, true) => 8,
            };
            let a = read_zmm(ctx.cpu, ctx.isa, ev.nds);
            let b = read_src_vec(ev, elem, elem >= 4, ctx)?;
            let k = ev.write_mask(ctx.cpu, ctx.isa);
            let mut out = [0u8; 64];
            for i in 0..(ev.vl / elem) {
                let off = i * elem;
                if ((k >> i) & 1) != 0 {
                    out[off..off + elem].copy_from_slice(&b[off..off + elem]);
                } else if !ev.zeroing {
                    out[off..off + elem].copy_from_slice(&a[off..off + elem]);
                }
            }
            write_zmm(ctx.cpu, ctx.isa, ev.reg, &out);
            Ok(true)
        }
        // VEXPANDPS/PD (88), VPEXPANDD/Q (89), VCOMPRESSPS/PD (8A), VPCOMPRESSD/Q (8B).
        0x88..=0x8b if ev.pp == 1 => exec_evex_compress_expand(ev, ctx),
        // VPLZCNTD/Q (44) & VPOPCNTD/Q (55).
        0x44 | 0x55 if ev.pp == 1 => {
            let elem = if ev.w { 8 } else { 4 };
            let src = read_src_vec(ev, elem, true, ctx)?;
            let mut out = [0u8; 64];
            if ev.w {
                for i in 0..(ev.vl / 8) {
                    let v = get_u64(&src, i);
                    let r = if ev.opcode == 0x44 {
                        u64::from(v.leading_zeros())
                    } else {
                        u64::from(v.count_ones())
                    };
                    put_u64(&mut out, i, r);
                }
            } else {
                for i in 0..(ev.vl / 4) {
                    let v = get_u32(&src, i);
                    let r = if ev.opcode == 0x44 {
                        v.leading_zeros()
                    } else {
                        v.count_ones()
                    };
                    put_u32(&mut out, i, r);
                }
            }
            commit_zmm(ev.reg, ev.vl, elem, ev, &out, ctx);
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn exec_evex_broadcast(ev: EvexInfo, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    let (chunk, elem) = match ev.opcode {
        0x78 => (1usize, 1usize),
        0x79 => (2, 2),
        0x18 | 0x58 => (4, 4),
        0x19 | 0x59 => (8, if ev.w { 8 } else { 4 }),
        0x1a | 0x5a => (16, if ev.w { 8 } else { 4 }),
        0x1b | 0x5b => (32, if ev.w { 8 } else { 4 }),
        _ => return Ok(false),
    };
    let mut tile = [0u8; 32];
    if ev.has_mem() {
        let ea = ev.eff_addr(ctx.cpu, chunk);
        ctx.mmu
            .read_bytes(Address::new(ctx.isa.default_space, ea), &mut tile[..chunk])
            .map_err(|f| f.into_emu_exit())?;
    } else {
        let src = read_zmm(ctx.cpu, ctx.isa, ev.rm_vec);
        tile[..chunk].copy_from_slice(&src[..chunk]);
    }
    let mut out = [0u8; 64];
    for off in (0..ev.vl).step_by(chunk) {
        out[off..off + chunk].copy_from_slice(&tile[..chunk]);
    }
    commit_zmm(ev.reg, ev.vl, elem, ev, &out, ctx);
    Ok(true)
}

fn exec_evex_fma(ev: EvexInfo, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    let elem = if ev.w { 8 } else { 4 };
    let v1 = read_zmm(ctx.cpu, ctx.isa, ev.reg);
    let v2 = read_zmm(ctx.cpu, ctx.isa, ev.nds);
    let v3 = read_src_vec(ev, elem, true, ctx)?;
    let round = ap_round(ev, ctx.cpu.fp.rounding_mode);
    let order = ev.opcode & 0xf0;
    let kind = ev.opcode & 0x0f;
    let neg_mul = kind == 0x0c || kind == 0x0e;
    let neg_add = kind == 0x0a || kind == 0x0e;
    let mut out = [0u8; 64];
    if ev.w {
        for i in 0..(ev.vl / 8) {
            let (s1, s2, s3) = (get_u64(&v1, i), get_u64(&v2, i), get_u64(&v3, i));
            let (mut a, b, mut c) = match order {
                0x90 => (s1, s3, s2),
                0xa0 => (s2, s1, s3),
                _ => (s2, s3, s1),
            };
            if neg_mul {
                a ^= 1u64 << 63;
            }
            if neg_add {
                c ^= 1u64 << 63;
            }
            put_u64(&mut out, i, fma_f64(a, b, c, round));
        }
    } else {
        for i in 0..(ev.vl / 4) {
            let (s1, s2, s3) = (get_u32(&v1, i), get_u32(&v2, i), get_u32(&v3, i));
            let (mut a, b, mut c) = match order {
                0x90 => (s1, s3, s2),
                0xa0 => (s2, s1, s3),
                _ => (s2, s3, s1),
            };
            if neg_mul {
                a ^= 1u32 << 31;
            }
            if neg_add {
                c ^= 1u32 << 31;
            }
            put_u32(&mut out, i, fma_f32(a, b, c, round));
        }
    }
    commit_zmm(ev.reg, ev.vl, elem, ev, &out, ctx);
    Ok(true)
}

fn exec_evex_compress_expand(ev: EvexInfo, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    let elem = if ev.w { 8 } else { 4 };
    let lanes = ev.vl / elem;
    let k = ev.write_mask(ctx.cpu, ctx.isa);
    let sp = ctx.isa.default_space;
    let is_compress = ev.opcode >= 0x8a;

    if is_compress {
        let src = read_zmm(ctx.cpu, ctx.isa, ev.reg);
        let mut packed = [0u8; 64];
        let mut dst_lane = 0usize;
        for lane in 0..lanes {
            if ((k >> lane) & 1) != 0 {
                let s = lane * elem;
                let d = dst_lane * elem;
                packed[d..d + elem].copy_from_slice(&src[s..s + elem]);
                dst_lane += 1;
            }
        }
        if ev.has_mem() {
            let nbytes = dst_lane * elem;
            if nbytes > 0 {
                let ea = ev.eff_addr(ctx.cpu, elem);
                ctx.mmu
                    .write_bytes(Address::new(sp, ea), &packed[..nbytes])
                    .map_err(|f| f.into_emu_exit())?;
            }
        } else {
            let mut out = if ev.zeroing {
                [0u8; 64]
            } else {
                read_zmm(ctx.cpu, ctx.isa, ev.rm_vec)
            };
            let nbytes = dst_lane * elem;
            out[..nbytes].copy_from_slice(&packed[..nbytes]);
            out[ev.vl..].fill(0);
            write_zmm(ctx.cpu, ctx.isa, ev.rm_vec, &out);
        }
    } else {
        let active = (0..lanes).filter(|&i| ((k >> i) & 1) != 0).count();
        let mut src = [0u8; 64];
        if ev.has_mem() {
            let nbytes = active * elem;
            if nbytes > 0 {
                let ea = ev.eff_addr(ctx.cpu, elem);
                ctx.mmu
                    .read_bytes(Address::new(sp, ea), &mut src[..nbytes])
                    .map_err(|f| f.into_emu_exit())?;
            }
        } else {
            src = read_zmm(ctx.cpu, ctx.isa, ev.rm_vec);
        }
        let mut out = if ev.zeroing {
            [0u8; 64]
        } else {
            read_zmm(ctx.cpu, ctx.isa, ev.reg)
        };
        let mut src_lane = 0usize;
        for lane in 0..lanes {
            let d = lane * elem;
            if ((k >> lane) & 1) != 0 {
                let s = src_lane * elem;
                out[d..d + elem].copy_from_slice(&src[s..s + elem]);
                src_lane += 1;
            }
        }
        out[ev.vl..].fill(0);
        write_zmm(ctx.cpu, ctx.isa, ev.reg, &out);
    }
    Ok(true)
}

fn eval_int_cmp_imm<T: Ord>(pred: u8, a: T, b: T) -> bool {
    match pred & 7 {
        0 => a == b,
        1 => a < b,
        2 => a <= b,
        3 => false,
        4 => a != b,
        5 => a >= b,
        6 => a > b,
        _ => true,
    }
}

pub(super) fn exec_evex_0f3a(ev: EvexInfo, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    if ev.pp != 1 {
        return Ok(false);
    }
    match ev.opcode {
        // VPERMQ (00) / VPERMPD (01) imm8 (in-lane 256-bit qword permute; requires VL >= 256).
        0x00 | 0x01 if ev.w && ev.vl >= 32 => {
            let src = read_src_vec(ev, 8, true, ctx)?;
            let mut out = [0u8; 64];
            for blk in 0..(ev.vl / 32) {
                for j in 0..4 {
                    let sel = usize::from((ev.imm8 >> (j * 2)) & 3);
                    put_u64(&mut out, blk * 4 + j, get_u64(&src, blk * 4 + sel));
                }
            }
            commit_zmm(ev.reg, ev.vl, 8, ev, &out, ctx);
            Ok(true)
        }
        // VALIGND/Q (03).
        0x03 => {
            let elem = if ev.w { 8 } else { 4 };
            let a = read_zmm(ctx.cpu, ctx.isa, ev.nds);
            let b = read_src_vec(ev, elem, true, ctx)?;
            let lanes = ev.vl / elem;
            let shift = usize::from(ev.imm8) & (lanes - 1);
            let mut out = [0u8; 64];
            for i in 0..lanes {
                let idx = i + shift;
                let src_slice = if idx < lanes {
                    &b[idx * elem..(idx + 1) * elem]
                } else {
                    let ai = idx - lanes;
                    &a[ai * elem..(ai + 1) * elem]
                };
                out[i * elem..(i + 1) * elem].copy_from_slice(src_slice);
            }
            commit_zmm(ev.reg, ev.vl, elem, ev, &out, ctx);
            Ok(true)
        }
        // VPCMPUD/UQ (1E), VPCMPD/Q (1F), VPCMPUB/UW (3E), VPCMPB/W (3F) -> k mask.
        0x1e | 0x1f | 0x3e | 0x3f => {
            let is_unsigned = (ev.opcode & 1) == 0;
            let elem = match (ev.opcode >= 0x3e, ev.w) {
                (true, false) => 1,
                (true, true) => 2,
                (false, false) => 4,
                (false, true) => 8,
            };
            let a = read_zmm(ctx.cpu, ctx.isa, ev.nds);
            let b = read_src_vec(ev, elem, elem >= 4, ctx)?;
            let km = ev.write_mask(ctx.cpu, ctx.isa);
            let mut res = 0u64;
            for i in 0..(ev.vl / elem) {
                if ((km >> i) & 1) == 0 {
                    continue;
                }
                let hit = match (elem, is_unsigned) {
                    (1, true) => eval_int_cmp_imm(ev.imm8, a[i], b[i]),
                    (1, false) => eval_int_cmp_imm(ev.imm8, a[i] as i8, b[i] as i8),
                    (2, true) => eval_int_cmp_imm(ev.imm8, get_u16(&a, i), get_u16(&b, i)),
                    (2, false) => {
                        eval_int_cmp_imm(ev.imm8, get_u16(&a, i) as i16, get_u16(&b, i) as i16)
                    }
                    (4, true) => eval_int_cmp_imm(ev.imm8, get_u32(&a, i), get_u32(&b, i)),
                    (4, false) => {
                        eval_int_cmp_imm(ev.imm8, get_u32(&a, i) as i32, get_u32(&b, i) as i32)
                    }
                    (_, true) => eval_int_cmp_imm(ev.imm8, get_u64(&a, i), get_u64(&b, i)),
                    (_, false) => {
                        eval_int_cmp_imm(ev.imm8, get_u64(&a, i) as i64, get_u64(&b, i) as i64)
                    }
                };
                if hit {
                    res |= 1u64 << i;
                }
            }
            write_k(ctx.cpu, ctx.isa, ev.reg & 7, res);
            Ok(true)
        }
        // VSHUFF32x4/F64x2 (23) & VSHUFI32x4/I64x2 (43) (requires VL >= 256).
        0x23 | 0x43 if ev.vl >= 32 => {
            let elem = if ev.w { 8 } else { 4 };
            let a = read_zmm(ctx.cpu, ctx.isa, ev.nds);
            let b = read_src_vec(ev, elem, true, ctx)?;
            let mut out = [0u8; 64];
            if ev.vl == 32 {
                let s0 = usize::from(ev.imm8 & 1);
                let s1 = usize::from((ev.imm8 >> 1) & 1);
                out[0..16].copy_from_slice(&a[s0 * 16..(s0 + 1) * 16]);
                out[16..32].copy_from_slice(&b[s1 * 16..(s1 + 1) * 16]);
            } else {
                for j in 0..2 {
                    let s = usize::from((ev.imm8 >> (j * 2)) & 3);
                    out[j * 16..(j + 1) * 16].copy_from_slice(&a[s * 16..(s + 1) * 16]);
                }
                for j in 0..2 {
                    let s = usize::from((ev.imm8 >> ((j + 2) * 2)) & 3);
                    out[(j + 2) * 16..(j + 3) * 16].copy_from_slice(&b[s * 16..(s + 1) * 16]);
                }
            }
            commit_zmm(ev.reg, ev.vl, elem, ev, &out, ctx);
            Ok(true)
        }
        // VPTERNLOGD/Q (25).
        0x25 => {
            let elem = if ev.w { 8 } else { 4 };
            let a = read_zmm(ctx.cpu, ctx.isa, ev.reg);
            let b = read_zmm(ctx.cpu, ctx.isa, ev.nds);
            let c = read_src_vec(ev, elem, true, ctx)?;
            let mut out = [0u8; 64];
            for i in 0..ev.vl {
                let mut byte = 0u8;
                for bit in 0..8 {
                    let idx = (((a[i] >> bit) & 1) << 2)
                        | (((b[i] >> bit) & 1) << 1)
                        | ((c[i] >> bit) & 1);
                    if ((ev.imm8 >> idx) & 1) != 0 {
                        byte |= 1u8 << bit;
                    }
                }
                out[i] = byte;
            }
            commit_zmm(ev.reg, ev.vl, elem, ev, &out, ctx);
            Ok(true)
        }
        // VINSERT{F,I}{32x4,64x4} (18/1A/38/3A) & VEXTRACT{F,I}{32x4,64x4} (19/1B/39/3B).
        0x18 | 0x1a | 0x38 | 0x3a => {
            let chunk = if (ev.opcode & 2) != 0 {
                32usize
            } else {
                16usize
            };
            let elem = if ev.w { 8 } else { 4 };
            let mut out = read_zmm(ctx.cpu, ctx.isa, ev.nds);
            let mut ins = [0u8; 32];
            if ev.has_mem() {
                let ea = ev.eff_addr(ctx.cpu, chunk);
                ctx.mmu
                    .read_bytes(Address::new(ctx.isa.default_space, ea), &mut ins[..chunk])
                    .map_err(|f| f.into_emu_exit())?;
            } else {
                let src = read_zmm(ctx.cpu, ctx.isa, ev.rm_vec);
                ins[..chunk].copy_from_slice(&src[..chunk]);
            }
            let slots = (ev.vl / chunk).max(1);
            let slot = usize::from(ev.imm8) & (slots - 1);
            out[slot * chunk..(slot + 1) * chunk].copy_from_slice(&ins[..chunk]);
            commit_zmm(ev.reg, ev.vl, elem, ev, &out, ctx);
            Ok(true)
        }
        0x19 | 0x1b | 0x39 | 0x3b => {
            let chunk = if (ev.opcode & 2) != 0 {
                32usize
            } else {
                16usize
            };
            let elem = if ev.w { 8 } else { 4 };
            let src = read_zmm(ctx.cpu, ctx.isa, ev.reg);
            let slots = (ev.vl / chunk).max(1);
            let slot = usize::from(ev.imm8) & (slots - 1);
            let mut ext = [0u8; 64];
            ext[..chunk].copy_from_slice(&src[slot * chunk..(slot + 1) * chunk]);
            if ev.has_mem() {
                let ea = ev.eff_addr(ctx.cpu, chunk);
                let sp = ctx.isa.default_space;
                let k = ev.write_mask(ctx.cpu, ctx.isa);
                for lane in 0..(chunk / elem) {
                    if ((k >> lane) & 1) != 0 {
                        let o = lane * elem;
                        ctx.mmu
                            .write_bytes(
                                Address::new(sp, ea.wrapping_add(o as u64)),
                                &ext[o..o + elem],
                            )
                            .map_err(|f| f.into_emu_exit())?;
                    }
                }
            } else {
                commit_zmm(ev.rm_vec, chunk, elem, ev, &ext, ctx);
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}
