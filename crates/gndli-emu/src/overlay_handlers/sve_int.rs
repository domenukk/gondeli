// SPDX-License-Identifier: MIT OR Apache-2.0
//! AArch64 SVE / SVE2 integer, predicate, compare, dot-product, and bit-manipulation ops.

use crate::error::EmuExit;
use crate::overlay_handlers::UserOpContext;
use crate::overlay_handlers::sve::{
    MAX_SVE_PL_BYTES, MAX_SVE_VL_BYTES, active_vl_bytes, elem_mask, get_elem, pattern_count, pbit,
    put_elem, read_ffr, read_p, read_x_or_sp, read_x_or_zero, read_z_sync, set_pbit,
    set_pred_flags, sext_elem, svl_bytes, write_ffr, write_p, write_x_or_discard, write_x_or_sp,
    write_z,
};

pub(super) fn exec_sve_04(word: u32, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    let vl = active_vl_bytes(ctx.cpu);
    let size = (word >> 22) & 3;
    let elem = 1usize << size;
    let dim = vl / elem;
    let zd = (word & 0x1f) as usize;
    let zn = ((word >> 5) & 0x1f) as usize;
    let zm = ((word >> 16) & 0x1f) as usize;

    // 1. Unpredicated integer ADD (`0420_0000`), SUB (`0420_0400`), MUL (`0420_6000`).
    if (word & 0xff20_fc00) == 0x0420_0000
        || (word & 0xff20_fc00) == 0x0420_0400
        || (word & 0xff20_fc00) == 0x0420_6000
    {
        let a = read_z_sync(ctx.cpu, ctx.isa, zn);
        let b = read_z_sync(ctx.cpu, ctx.isa, zm);
        let mut out = [0u8; MAX_SVE_VL_BYTES];
        let op = (word >> 10) & 0x3f;
        for i in 0..dim {
            let (x, y) = (get_elem(&a, i, elem), get_elem(&b, i, elem));
            let r = match op {
                0x00 => x.wrapping_add(y),
                0x01 => x.wrapping_sub(y),
                _ => x.wrapping_mul(y),
            };
            put_elem(&mut out, i, elem, r);
        }
        write_z(ctx.cpu, ctx.isa, zd, &out[..vl]);
        return Ok(true);
    }

    // 2. Unpredicated bitwise AND/ORR/EOR/BIC (`0420_3000`).
    if (word & 0xff20_fc00) == 0x0420_3000 {
        let a = read_z_sync(ctx.cpu, ctx.isa, zn);
        let b = read_z_sync(ctx.cpu, ctx.isa, zm);
        let mut out = [0u8; MAX_SVE_VL_BYTES];
        for i in 0..vl {
            out[i] = match size {
                0 => a[i] & b[i],
                1 => a[i] | b[i],
                2 => a[i] ^ b[i],
                _ => a[i] & !b[i],
            };
        }
        write_z(ctx.cpu, ctx.isa, zd, &out[..vl]);
        return Ok(true);
    }

    // 3. SVE2 EOR3 (`0420_3800`) and BCAX (`0460_3800`).
    if (word & 0xffe0_fc00) == 0x0420_3800 || (word & 0xffe0_fc00) == 0x0460_3800 {
        let is_bcax = ((word >> 22) & 1) != 0;
        let d = read_z_sync(ctx.cpu, ctx.isa, zd);
        let m = read_z_sync(ctx.cpu, ctx.isa, zm);
        let k = read_z_sync(ctx.cpu, ctx.isa, zn);
        let mut out = [0u8; MAX_SVE_VL_BYTES];
        for i in 0..vl {
            out[i] = if is_bcax {
                d[i] ^ (m[i] & !k[i])
            } else {
                d[i] ^ m[i] ^ k[i]
            };
        }
        write_z(ctx.cpu, ctx.isa, zd, &out[..vl]);
        return Ok(true);
    }

    // 4. SVE2 XAR (`0420_3400`, bit 21 fixed 1; tszh=[23:22], tszl=[20:19], imm3=[18:16]).
    if (word & 0xff20_fc00) == 0x0420_3400 {
        let tszh = (word >> 22) & 3;
        let tszl = (word >> 19) & 3;
        let imm3 = (word >> 16) & 7;
        let Some((x_elem, raw_rot)) = decode_sve_shift_tsize(tszh, tszl, imm3, false) else {
            return Ok(false);
        };
        let rot = raw_rot & ((x_elem * 8 - 1) as u32);
        let d = read_z_sync(ctx.cpu, ctx.isa, zd);
        let n = read_z_sync(ctx.cpu, ctx.isa, zn);
        let mut out = [0u8; MAX_SVE_VL_BYTES];
        for i in 0..(vl / x_elem) {
            let x = get_elem(&d, i, x_elem) ^ get_elem(&n, i, x_elem);
            let r = match x_elem {
                1 => u64::from((x as u8).rotate_right(rot)),
                2 => u64::from((x as u16).rotate_right(rot)),
                4 => u64::from((x as u32).rotate_right(rot)),
                _ => x.rotate_right(rot),
            };
            put_elem(&mut out, i, x_elem, r);
        }
        write_z(ctx.cpu, ctx.isa, zd, &out[..vl]);
        return Ok(true);
    }

    // 5. INDEX (`0420_4000`).
    if (word & 0xff20_f000) == 0x0420_4000 {
        let mode = (word >> 10) & 3;
        let start = if (mode & 1) != 0 {
            read_x_or_zero(ctx.cpu, ctx.isa, zn)
        } else {
            let s5 = ((zn as i8) << 3) >> 3;
            s5 as i64 as u64
        };
        let step = if (mode & 2) != 0 {
            read_x_or_zero(ctx.cpu, ctx.isa, zm)
        } else {
            let s5 = ((zm as i8) << 3) >> 3;
            s5 as i64 as u64
        };
        let mut out = [0u8; MAX_SVE_VL_BYTES];
        for i in 0..dim {
            let val = start.wrapping_add(step.wrapping_mul(i as u64));
            put_elem(&mut out, i, elem, val);
        }
        write_z(ctx.cpu, ctx.isa, zd, &out[..vl]);
        return Ok(true);
    }

    // 6. ADDVL / ADDPL / RDVL / RDSVL.
    if (word & 0xffa0_f800) == 0x0420_5000 || (word & 0xffe0_f000) == 0x04a0_5000 {
        let raw6 = (word >> 5) & 0x3f;
        let simm = (i32::from_ne_bytes((raw6 << 26).to_ne_bytes()) >> 26) as i64;
        let top = (word >> 21) & 7;
        let res = match top {
            1 => {
                // ADDVL Xd|SP, Xn|SP, #imm6
                let base = read_x_or_sp(ctx.cpu, ctx.isa, zm);
                base.wrapping_add(simm.wrapping_mul(vl as i64) as u64)
            }
            3 => {
                // ADDPL Xd|SP, Xn|SP, #imm6
                let base = read_x_or_sp(ctx.cpu, ctx.isa, zm);
                base.wrapping_add(simm.wrapping_mul((vl / 8) as i64) as u64)
            }
            5 => {
                // RDVL (bit 11 == 0) / RDSVL (bit 11 == 1)
                let unit = if ((word >> 11) & 1) != 0 {
                    svl_bytes(ctx.cpu) as i64
                } else {
                    vl as i64
                };
                simm.wrapping_mul(unit) as u64
            }
            _ => return Ok(false),
        };
        if top == 5 {
            write_x_or_discard(ctx.cpu, ctx.isa, zd, res);
        } else {
            write_x_or_sp(ctx.cpu, ctx.isa, zd, res);
        }
        return Ok(true);
    }

    // 7. CNT{B,H,W,D} (bit 20=0, bit 10=0) / INC{B,H,W,D} / DEC{B,H,W,D} (bit 20=1), bit 11=0.
    if (word & 0xff20_f800) == 0x0420_e000 && (((word >> 20) & 1) != 0 || ((word >> 10) & 1) == 0) {
        let mult = u64::from(((word >> 16) & 0xf) + 1);
        let pat = (word >> 5) & 0x1f;
        let delta = (pattern_count(pat, dim) as u64).wrapping_mul(mult);
        let is_inc_dec = ((word >> 20) & 1) != 0;
        let is_dec = ((word >> 10) & 1) != 0;
        let res = if !is_inc_dec {
            delta
        } else {
            let cur = read_x_or_zero(ctx.cpu, ctx.isa, zd);
            if is_dec {
                cur.wrapping_sub(delta)
            } else {
                cur.wrapping_add(delta)
            }
        };
        write_x_or_discard(ctx.cpu, ctx.isa, zd, res);
        return Ok(true);
    }

    // 8. MOVPRFX (unpredicated `0420_bc00` & predicated `0410_2000`/`0411_2000`).
    if (word & 0xffff_fc00) == 0x0420_bc00 {
        let src = read_z_sync(ctx.cpu, ctx.isa, zn);
        write_z(ctx.cpu, ctx.isa, zd, &src[..vl]);
        return Ok(true);
    }
    if (word & 0xff3e_e000) == 0x0410_2000 {
        let is_merge = ((word >> 16) & 1) != 0;
        let pg = read_p(ctx.cpu, ((word >> 10) & 7) as usize);
        let src = read_z_sync(ctx.cpu, ctx.isa, zn);
        let mut out = if is_merge {
            read_z_sync(ctx.cpu, ctx.isa, zd)
        } else {
            [0u8; MAX_SVE_VL_BYTES]
        };
        for i in 0..dim {
            if pbit(&pg, i * elem) {
                out[i * elem..(i + 1) * elem].copy_from_slice(&src[i * elem..(i + 1) * elem]);
            }
        }
        write_z(ctx.cpu, ctx.isa, zd, &out[..vl]);
        return Ok(true);
    }

    // 9. Integer across-vector reductions (`0400_2000`): SADDV(0), UADDV(1), SMAXV(8), UMAXV(9), SMINV(a), UMINV(b).
    if (word & 0xff30_e000) == 0x0400_2000 {
        let opc = (word >> 16) & 0xf;
        let pg = read_p(ctx.cpu, ((word >> 10) & 7) as usize);
        let src = read_z_sync(ctx.cpu, ctx.isa, zn);
        let mut out = [0u8; MAX_SVE_VL_BYTES];
        match opc {
            0 => {
                // SADDV -> 64-bit signed sum in lane 0
                let mut sum = 0i64;
                for i in 0..dim {
                    if pbit(&pg, i * elem) {
                        sum = sum.wrapping_add(sext_elem(get_elem(&src, i, elem), elem));
                    }
                }
                put_elem(&mut out, 0, 8, sum as u64);
            }
            1 => {
                // UADDV -> 64-bit unsigned sum in lane 0
                let mut sum = 0u64;
                for i in 0..dim {
                    if pbit(&pg, i * elem) {
                        sum = sum.wrapping_add(get_elem(&src, i, elem));
                    }
                }
                put_elem(&mut out, 0, 8, sum);
            }
            8 | 10 => {
                // SMAXV (8) / SMINV (10)
                let is_max = opc == 8;
                let mut best: Option<i64> = None;
                for i in 0..dim {
                    if pbit(&pg, i * elem) {
                        let v = sext_elem(get_elem(&src, i, elem), elem);
                        best = Some(match best {
                            None => v,
                            Some(b) => {
                                if is_max {
                                    b.max(v)
                                } else {
                                    b.min(v)
                                }
                            }
                        });
                    }
                }
                let def = if is_max {
                    i64::MIN >> (64 - elem * 8)
                } else {
                    (1i64 << (elem * 8 - 1)) - 1
                };
                put_elem(
                    &mut out,
                    0,
                    elem,
                    (best.unwrap_or(def) as u64) & elem_mask(elem),
                );
            }
            9 | 11 => {
                // UMAXV (9) / UMINV (11)
                let is_max = opc == 9;
                let mut best: Option<u64> = None;
                for i in 0..dim {
                    if pbit(&pg, i * elem) {
                        let v = get_elem(&src, i, elem);
                        best = Some(match best {
                            None => v,
                            Some(b) => {
                                if is_max {
                                    b.max(v)
                                } else {
                                    b.min(v)
                                }
                            }
                        });
                    }
                }
                let def = if is_max { 0 } else { elem_mask(elem) };
                put_elem(&mut out, 0, elem, best.unwrap_or(def));
            }
            _ => return Ok(false),
        }
        write_z(ctx.cpu, ctx.isa, zd, &out[..vl]);
        return Ok(true);
    }

    // 10. Predicated MLA (`0400_4000`), MLS (`0400_6000`), MAD (`0400_c000`), MSB (`0400_e000`).
    if (word & 0xff20_c000) == 0x0400_4000 || (word & 0xff20_c000) == 0x0400_c000 {
        let is_mad = ((word >> 15) & 1) != 0;
        let is_sub = ((word >> 13) & 1) != 0;
        let pg = read_p(ctx.cpu, ((word >> 10) & 7) as usize);
        let a = read_z_sync(ctx.cpu, ctx.isa, zm);
        let b = read_z_sync(ctx.cpu, ctx.isa, zn);
        let d = read_z_sync(ctx.cpu, ctx.isa, zd);
        let mut out = d;
        for i in 0..dim {
            if pbit(&pg, i * elem) {
                let (va, vb, vd) = (
                    get_elem(&a, i, elem),
                    get_elem(&b, i, elem),
                    get_elem(&d, i, elem),
                );
                let (m1, m2, acc) = if is_mad { (vd, va, vb) } else { (vb, va, vd) };
                let prod = m1.wrapping_mul(m2);
                let r = if is_sub {
                    acc.wrapping_sub(prod)
                } else {
                    acc.wrapping_add(prod)
                };
                put_elem(&mut out, i, elem, r);
            }
        }
        write_z(ctx.cpu, ctx.isa, zd, &out[..vl]);
        return Ok(true);
    }

    // 11. Predicated integer ADD/SUB/SUBR/MUL/AND/ORR/EOR/BIC (`0400_0000`, bits [15:13]=0).
    if (word & 0xff20_e000) == 0x0400_0000 {
        let opc = (word >> 16) & 0x1f;
        let pg = read_p(ctx.cpu, ((word >> 10) & 7) as usize);
        let d = read_z_sync(ctx.cpu, ctx.isa, zd);
        let m = read_z_sync(ctx.cpu, ctx.isa, zn);
        let mut out = d;
        for i in 0..dim {
            if !pbit(&pg, i * elem) {
                continue;
            }
            let (x, y) = (get_elem(&d, i, elem), get_elem(&m, i, elem));
            let r = match opc {
                0x00 => x.wrapping_add(y),
                0x01 => x.wrapping_sub(y),
                0x03 => y.wrapping_sub(x),
                0x10 => x.wrapping_mul(y),
                0x18 => x | y,
                0x19 => x ^ y,
                0x1a => x & y,
                0x1b => x & !y,
                _ => return Ok(false),
            };
            put_elem(&mut out, i, elem, r);
        }
        write_z(ctx.cpu, ctx.isa, zd, &out[..vl]);
        return Ok(true);
    }

    // 12. Predicated variable shifts (`0400_8000`..`04ff_9fff`, bits [15:13]=4, bit21=0, bits[20:16] in 0x10..0x13).
    if (word & 0xff20_e000) == 0x0400_8000 && matches!((word >> 16) & 0x1f, 0x10..=0x13) {
        let opc = (word >> 16) & 0x1f;
        let pg = read_p(ctx.cpu, ((word >> 10) & 7) as usize);
        let d = read_z_sync(ctx.cpu, ctx.isa, zd);
        let m = read_z_sync(ctx.cpu, ctx.isa, zn);
        let bits = (elem * 8) as u64;
        let mut out = d;
        for i in 0..dim {
            if !pbit(&pg, i * elem) {
                continue;
            }
            let x = get_elem(&d, i, elem);
            let sh = get_elem(&m, i, elem);
            let r = match opc {
                0x10 => (sext_elem(x, elem) >> sh.min(bits - 1)) as u64,
                0x11 => {
                    if sh >= bits {
                        0
                    } else {
                        x >> sh
                    }
                }
                0x13 => {
                    if sh >= bits {
                        0
                    } else {
                        x << sh
                    }
                }
                _ => return Ok(false),
            };
            put_elem(&mut out, i, elem, r);
        }
        write_z(ctx.cpu, ctx.isa, zd, &out[..vl]);
        return Ok(true);
    }

    // 13. Predicated & unpredicated immediate shifts (`lsl`/`lsr`/`asr`).
    exec_sve_shift_imm(word, ctx)
}

fn decode_sve_shift_tsize(tszh: u32, tszl: u32, imm3: u32, is_left: bool) -> Option<(usize, u32)> {
    let tsz = (tszh << 2) | tszl;
    let (elem, base) = if (tsz & 8) != 0 {
        (8usize, 64u32)
    } else if (tsz & 4) != 0 {
        (4usize, 32u32)
    } else if (tsz & 2) != 0 {
        (2usize, 16u32)
    } else if (tsz & 1) != 0 {
        (1usize, 8u32)
    } else {
        return None;
    };
    let imm = ((tsz & ((elem as u32) - 1)) << 3) | imm3;
    let shift = if is_left { imm } else { base - imm };
    Some((elem, shift))
}

fn exec_sve_shift_imm(word: u32, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    let vl = active_vl_bytes(ctx.cpu);
    let zd = (word & 0x1f) as usize;
    let is_unpred = ((word >> 12) & 1) != 0;
    if is_unpred {
        // Unpredicated: `asr` (bits[15:10]=100100), `lsr` (100101), `lsl` (100111).
        let op = (word >> 10) & 3;
        let is_left = op == 3;
        let is_arith = op == 0;
        if op == 2 {
            return Ok(false);
        }
        let tszh = (word >> 22) & 3;
        let tszl = (word >> 19) & 3;
        let imm3 = (word >> 16) & 7;
        let Some((elem, shift)) = decode_sve_shift_tsize(tszh, tszl, imm3, is_left) else {
            return Ok(false);
        };
        let zn = ((word >> 5) & 0x1f) as usize;
        let src = read_z_sync(ctx.cpu, ctx.isa, zn);
        let mut out = [0u8; MAX_SVE_VL_BYTES];
        let bits = (elem * 8) as u32;
        for i in 0..(vl / elem) {
            let x = get_elem(&src, i, elem);
            let r = if is_left {
                if shift >= bits { 0 } else { x << shift }
            } else if is_arith {
                (sext_elem(x, elem) >> shift.min(bits - 1)) as u64
            } else if shift >= bits {
                0
            } else {
                x >> shift
            };
            put_elem(&mut out, i, elem, r);
        }
        write_z(ctx.cpu, ctx.isa, zd, &out[..vl]);
        return Ok(true);
    }

    // Predicated immediate shifts: `bits [15:13] = 100`, `opc = bits [18:16]` (`0=asr`, `1=lsr`, `3=lsl`).
    let opc = (word >> 16) & 7;
    let is_left = opc == 3;
    let is_arith = opc == 0;
    if !matches!(opc, 0 | 1 | 3) {
        return Ok(false);
    }
    let tszh = (word >> 22) & 3;
    let tszl = (word >> 8) & 3;
    let imm3 = (word >> 5) & 7;
    let Some((elem, shift)) = decode_sve_shift_tsize(tszh, tszl, imm3, is_left) else {
        return Ok(false);
    };
    let pg = read_p(ctx.cpu, ((word >> 10) & 7) as usize);
    let d = read_z_sync(ctx.cpu, ctx.isa, zd);
    let mut out = d;
    let bits = (elem * 8) as u32;
    for i in 0..(vl / elem) {
        if !pbit(&pg, i * elem) {
            continue;
        }
        let x = get_elem(&d, i, elem);
        let r = if is_left {
            if shift >= bits { 0 } else { x << shift }
        } else if is_arith {
            (sext_elem(x, elem) >> shift.min(bits - 1)) as u64
        } else if shift >= bits {
            0
        } else {
            x >> shift
        };
        put_elem(&mut out, i, elem, r);
    }
    write_z(ctx.cpu, ctx.isa, zd, &out[..vl]);
    Ok(true)
}

pub(super) fn exec_sve_05(word: u32, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    let vl = active_vl_bytes(ctx.cpu);
    let size = (word >> 22) & 3;
    let elem = 1usize << size;
    let dim = vl / elem;
    let zd = (word & 0x1f) as usize;
    let zn = ((word >> 5) & 0x1f) as usize;

    // DUP (general register: `0520_3800`).
    if (word & 0xff3f_fc00) == 0x0520_3800 {
        let v = read_x_or_sp(ctx.cpu, ctx.isa, zn);
        let mut out = [0u8; MAX_SVE_VL_BYTES];
        for i in 0..dim {
            put_elem(&mut out, i, elem, v);
        }
        write_z(ctx.cpu, ctx.isa, zd, &out[..vl]);
        return Ok(true);
    }
    // DUP (indexed element: `0520_2000`).
    if (word & 0xff20_fc00) == 0x0520_2000 {
        let imm = ((word >> 16) & 0x7f) as usize;
        let tz = imm.trailing_zeros();
        if tz > 3 {
            return Ok(false);
        }
        let e = 1usize << tz;
        let idx = imm >> (tz + 1);
        let src = read_z_sync(ctx.cpu, ctx.isa, zn);
        let val = if (idx + 1) * e <= vl {
            get_elem(&src, idx, e)
        } else {
            0
        };
        let mut out = [0u8; MAX_SVE_VL_BYTES];
        for i in 0..(vl / e) {
            put_elem(&mut out, i, e, val);
        }
        write_z(ctx.cpu, ctx.isa, zd, &out[..vl]);
        return Ok(true);
    }
    // SEL (`0520_c000`).
    if (word & 0xff20_c000) == 0x0520_c000 {
        let zm = ((word >> 16) & 0x1f) as usize;
        let pg = read_p(ctx.cpu, ((word >> 10) & 0xf) as usize);
        let a = read_z_sync(ctx.cpu, ctx.isa, zn);
        let b = read_z_sync(ctx.cpu, ctx.isa, zm);
        let mut out = [0u8; MAX_SVE_VL_BYTES];
        for i in 0..dim {
            let src = if pbit(&pg, i * elem) { &a } else { &b };
            out[i * elem..(i + 1) * elem].copy_from_slice(&src[i * elem..(i + 1) * elem]);
        }
        write_z(ctx.cpu, ctx.isa, zd, &out[..vl]);
        return Ok(true);
    }
    Ok(false)
}

pub(super) fn exec_sve_24(word: u32, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    let vl = active_vl_bytes(ctx.cpu);
    let size = (word >> 22) & 3;
    let elem = 1usize << size;
    let dim = vl / elem;
    let pg = read_p(ctx.cpu, ((word >> 10) & 7) as usize);
    let zn = ((word >> 5) & 0x1f) as usize;
    let pd = (word & 0xf) as usize;
    let a = read_z_sync(ctx.cpu, ctx.isa, zn);
    let mut out = [0u8; MAX_SVE_PL_BYTES];

    if ((word >> 21) & 1) != 0 {
        // Unsigned immediate 7-bit compares (`cmphs`/`cmphi`/`cmplo`/`cmpls`).
        let imm7 = u64::from((word >> 14) & 0x7f);
        let lt_mode = ((word >> 13) & 1) != 0;
        let ne = ((word >> 4) & 1) != 0;
        for i in 0..dim {
            if !pbit(&pg, i * elem) {
                continue;
            }
            let x = get_elem(&a, i, elem);
            let hit = match (lt_mode, ne) {
                (false, false) => x >= imm7,
                (false, true) => x > imm7,
                (true, false) => x < imm7,
                (true, true) => x <= imm7,
            };
            set_pbit(&mut out, i * elem, hit);
        }
    } else {
        if (word & 0x0000_4000) != 0 || !matches!((word >> 13) & 7, 0 | 4 | 5) {
            return Ok(false);
        }
        // Vector-vector integer compares (`cmpeq`/`cmpne`/`cmpgt`/`cmpge`/`cmphi`/`cmphs`).
        let zm = ((word >> 16) & 0x1f) as usize;
        let is_unsigned = ((word >> 15) & 1) == 0;
        let is_eq_ne = ((word >> 13) & 1) != 0;
        let op_lo = ((word >> 4) & 1) != 0;
        let b = read_z_sync(ctx.cpu, ctx.isa, zm);
        for i in 0..dim {
            if !pbit(&pg, i * elem) {
                continue;
            }
            let (x, y) = (get_elem(&a, i, elem), get_elem(&b, i, elem));
            let hit = if is_eq_ne {
                if op_lo { x != y } else { x == y }
            } else if is_unsigned {
                if op_lo { x > y } else { x >= y }
            } else {
                let (sx, sy) = (sext_elem(x, elem), sext_elem(y, elem));
                if op_lo { sx > sy } else { sx >= sy }
            };
            set_pbit(&mut out, i * elem, hit);
        }
    }
    write_p(ctx.cpu, ctx.isa, pd, &out);
    set_pred_flags(ctx.cpu, ctx.isa, &out, Some(&pg), vl, elem);
    Ok(true)
}

pub(super) fn exec_sve_25(word: u32, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    let vl = active_vl_bytes(ctx.cpu);
    let pl = vl / 8;
    let size = (word >> 22) & 3;
    let elem = 1usize << size;
    let dim = vl / elem;

    // 1. PTRUE / PTRUES (`2518_e000`).
    if (word & 0xff3e_fc10) == 0x2518_e000 {
        let pd = (word & 0xf) as usize;
        let pat = (word >> 5) & 0x1f;
        let set_f = ((word >> 16) & 1) != 0;
        let count = pattern_count(pat, dim);
        let mut out = [0u8; MAX_SVE_PL_BYTES];
        for i in 0..count {
            set_pbit(&mut out, i * elem, true);
        }
        write_p(ctx.cpu, ctx.isa, pd, &out);
        if set_f {
            set_pred_flags(ctx.cpu, ctx.isa, &out, None, vl, elem);
        }
        return Ok(true);
    }
    // 2. PFALSE (`2518_e400`).
    if (word & 0xffff_fff0) == 0x2518_e400 {
        let pd = (word & 0xf) as usize;
        write_p(ctx.cpu, ctx.isa, pd, &[0u8; MAX_SVE_PL_BYTES]);
        return Ok(true);
    }
    // 3. WHILELT / WHILELE / WHILELO / WHILELS (`2520_0400`).
    if (word & 0xff20_e400) == 0x2520_0400 {
        let rm = ((word >> 16) & 0x1f) as usize;
        let rn = ((word >> 5) & 0x1f) as usize;
        let pd = (word & 0xf) as usize;
        let is_64 = ((word >> 12) & 1) != 0;
        let is_unsigned = ((word >> 11) & 1) != 0;
        let is_eq = ((word >> 4) & 1) != 0;
        let mut a = read_x_or_zero(ctx.cpu, ctx.isa, rn);
        let b = read_x_or_zero(ctx.cpu, ctx.isa, rm);
        if !is_64 {
            a &= 0xffff_ffff;
        }
        let b_masked = if is_64 { b } else { b & 0xffff_ffff };
        let mut out = [0u8; MAX_SVE_PL_BYTES];
        let mut cont = true;
        for i in 0..dim {
            if !cont {
                break;
            }
            let cond = match (is_64, is_unsigned, is_eq) {
                (true, true, false) => a < b_masked,
                (true, true, true) => a <= b_masked,
                (true, false, false) => (a as i64) < (b_masked as i64),
                (true, false, true) => (a as i64) <= (b_masked as i64),
                (false, true, false) => (a as u32) < (b_masked as u32),
                (false, true, true) => (a as u32) <= (b_masked as u32),
                (false, false, false) => (a as i32) < (b_masked as i32),
                (false, false, true) => (a as i32) <= (b_masked as i32),
            };
            if cond {
                set_pbit(&mut out, i * elem, true);
                let hit_max = match (is_64, is_unsigned) {
                    (true, true) => a == u64::MAX,
                    (true, false) => (a as i64) == i64::MAX,
                    (false, true) => (a as u32) == u32::MAX,
                    (false, false) => (a as i32) == i32::MAX,
                };
                if hit_max {
                    cont = false;
                } else {
                    a = a.wrapping_add(1);
                    if !is_64 {
                        a &= 0xffff_ffff;
                    }
                }
            } else {
                cont = false;
            }
        }
        write_p(ctx.cpu, ctx.isa, pd, &out);
        set_pred_flags(ctx.cpu, ctx.isa, &out, None, vl, elem);
        return Ok(true);
    }
    // 4. DUP immediate (`2538_c000`).
    if (word & 0xff3f_e000) == 0x2538_c000 {
        let zd = (word & 0x1f) as usize;
        let sh = ((word >> 13) & 1) != 0;
        let imm8 = ((word >> 5) & 0xff) as i8 as i64;
        let val = (if sh { imm8 << 8 } else { imm8 }) as u64;
        let mut out = [0u8; MAX_SVE_VL_BYTES];
        for i in 0..dim {
            put_elem(&mut out, i, elem, val);
        }
        write_z(ctx.cpu, ctx.isa, zd, &out[..vl]);
        return Ok(true);
    }
    // 5. ADD / SUB immediate (`2520_c000` / `2521_c000`).
    if (word & 0xff3e_c000) == 0x2520_c000 {
        let is_sub = ((word >> 16) & 1) != 0;
        let sh = ((word >> 13) & 1) != 0;
        let imm = u64::from((word >> 5) & 0xff) << if sh { 8 } else { 0 };
        let zd = (word & 0x1f) as usize;
        let d = read_z_sync(ctx.cpu, ctx.isa, zd);
        let mut out = [0u8; MAX_SVE_VL_BYTES];
        for i in 0..dim {
            let x = get_elem(&d, i, elem);
            let r = if is_sub {
                x.wrapping_sub(imm)
            } else {
                x.wrapping_add(imm)
            };
            put_elem(&mut out, i, elem, r);
        }
        write_z(ctx.cpu, ctx.isa, zd, &out[..vl]);
        return Ok(true);
    }
    // 6. Predicate logical ops (`2500_4000`: and/bic/eor/sel/orr/orn/nor/nand).
    if (word & 0xff30_c000) == 0x2500_4000 {
        let op = ((word >> 23) & 1) << 2 | ((word >> 9) & 1) << 1 | ((word >> 4) & 1);
        let set_f = ((word >> 22) & 1) != 0 && op != 3;
        let pm = read_p(ctx.cpu, ((word >> 16) & 0xf) as usize);
        let pg = read_p(ctx.cpu, ((word >> 10) & 0xf) as usize);
        let pn = read_p(ctx.cpu, ((word >> 5) & 0xf) as usize);
        let pd = (word & 0xf) as usize;
        let mut out = [0u8; MAX_SVE_PL_BYTES];
        for b in 0..pl {
            out[b] = match op {
                0 => (pn[b] & pm[b]) & pg[b],
                1 => (pn[b] & !pm[b]) & pg[b],
                2 => (pn[b] ^ pm[b]) & pg[b],
                3 => (pn[b] & pg[b]) | (pm[b] & !pg[b]),
                4 => (pn[b] | pm[b]) & pg[b],
                5 => (pn[b] | !pm[b]) & pg[b],
                6 => !(pn[b] | pm[b]) & pg[b],
                _ => !(pn[b] & pm[b]) & pg[b],
            };
        }
        write_p(ctx.cpu, ctx.isa, pd, &out);
        if set_f {
            set_pred_flags(ctx.cpu, ctx.isa, &out, Some(&pg), vl, 1);
        }
        return Ok(true);
    }
    // 7. CNTP (`2520_8000`).
    if (word & 0xff3f_fc00) == 0x2520_8000 {
        let pg = read_p(ctx.cpu, ((word >> 10) & 0xf) as usize);
        let pn = read_p(ctx.cpu, ((word >> 5) & 0xf) as usize);
        let rd = (word & 0x1f) as usize;
        let mut cnt = 0u64;
        for i in 0..dim {
            if pbit(&pg, i * elem) && pbit(&pn, i * elem) {
                cnt += 1;
            }
        }
        write_x_or_discard(ctx.cpu, ctx.isa, rd, cnt);
        return Ok(true);
    }
    // 8. RDFFR / SETFFR / WRFFR.
    if word == 0x252c_9000 {
        let mut ones = [0u8; MAX_SVE_PL_BYTES];
        ones[..pl].fill(0xff);
        write_ffr(ctx.cpu, ctx.isa, &ones);
        return Ok(true);
    }
    if (word & 0xffff_fe1f) == 0x2528_9000 {
        let pn = read_p(ctx.cpu, ((word >> 5) & 0xf) as usize);
        write_ffr(ctx.cpu, ctx.isa, &pn);
        return Ok(true);
    }
    if (word & 0xffbe_fc10) == 0x2518_f000 {
        let pd = (word & 0xf) as usize;
        let is_unpred = ((word >> 16) & 1) != 0;
        let set_f = ((word >> 22) & 1) != 0;
        if is_unpred && set_f {
            return Ok(false);
        }
        let ffr = read_ffr(ctx.cpu);
        if is_unpred {
            write_p(ctx.cpu, ctx.isa, pd, &ffr);
        } else {
            let pg = read_p(ctx.cpu, ((word >> 5) & 0xf) as usize);
            let mut out = [0u8; MAX_SVE_PL_BYTES];
            for b in 0..pl {
                out[b] = ffr[b] & pg[b];
            }
            write_p(ctx.cpu, ctx.isa, pd, &out);
            if set_f {
                set_pred_flags(ctx.cpu, ctx.isa, &out, Some(&pg), vl, 1);
            }
        }
        return Ok(true);
    }
    // 9. Signed immediate 5-bit compares (`cmpge`/`cmpgt`/`cmplt`/`cmple`/`cmpeq`/`cmpne`).
    if (word & 0xff20_0000) == 0x2500_0000 {
        let mode = (word >> 13) & 7;
        if !matches!(mode, 0 | 1 | 4) {
            return Ok(false);
        }
        let pg = read_p(ctx.cpu, ((word >> 10) & 7) as usize);
        let zn = ((word >> 5) & 0x1f) as usize;
        let pd = (word & 0xf) as usize;
        let ne = ((word >> 4) & 1) != 0;
        let raw5 = ((word >> 16) & 0x1f) as i8;
        let simm5 = i64::from((raw5 << 3) >> 3);
        let a = read_z_sync(ctx.cpu, ctx.isa, zn);
        let mut out = [0u8; MAX_SVE_PL_BYTES];
        for i in 0..dim {
            if !pbit(&pg, i * elem) {
                continue;
            }
            let x = sext_elem(get_elem(&a, i, elem), elem);
            let hit = match (mode, ne) {
                (0, false) => x >= simm5,
                (0, true) => x > simm5,
                (1, false) => x < simm5,
                (1, true) => x <= simm5,
                (_, false) => x == simm5,
                (_, true) => x != simm5,
            };
            set_pbit(&mut out, i * elem, hit);
        }
        write_p(ctx.cpu, ctx.isa, pd, &out);
        set_pred_flags(ctx.cpu, ctx.isa, &out, Some(&pg), vl, elem);
        return Ok(true);
    }
    Ok(false)
}

pub(super) fn exec_sve_44(word: u32, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    if (word & 0xffa0_f800) != 0x4480_0000 {
        return Ok(false);
    }
    let vl = active_vl_bytes(ctx.cpu);
    let is_64 = ((word >> 22) & 1) != 0;
    let is_unsigned = ((word >> 10) & 1) != 0;
    let zm = ((word >> 16) & 0x1f) as usize;
    let zn = ((word >> 5) & 0x1f) as usize;
    let zd = (word & 0x1f) as usize;
    let a = read_z_sync(ctx.cpu, ctx.isa, zn);
    let b = read_z_sync(ctx.cpu, ctx.isa, zm);
    let mut out = read_z_sync(ctx.cpu, ctx.isa, zd);
    if !is_64 {
        for i in 0..(vl / 4) {
            let mut acc = get_elem(&out, i, 4);
            for k in 0..4 {
                let idx = i * 4 + k;
                let prod = if is_unsigned {
                    u64::from(a[idx]).wrapping_mul(u64::from(b[idx]))
                } else {
                    (i64::from(a[idx] as i8).wrapping_mul(i64::from(b[idx] as i8))) as u64
                };
                acc = acc.wrapping_add(prod);
            }
            put_elem(&mut out, i, 4, acc);
        }
    } else {
        for i in 0..(vl / 8) {
            let mut acc = get_elem(&out, i, 8);
            for k in 0..4 {
                let idx = i * 4 + k;
                let x = get_elem(&a, idx, 2);
                let y = get_elem(&b, idx, 2);
                let prod = if is_unsigned {
                    x.wrapping_mul(y)
                } else {
                    (i64::from(x as i16).wrapping_mul(i64::from(y as i16))) as u64
                };
                acc = acc.wrapping_add(prod);
            }
            put_elem(&mut out, i, 8, acc);
        }
    }
    write_z(ctx.cpu, ctx.isa, zd, &out[..vl]);
    Ok(true)
}

pub(super) fn exec_sve_45(word: u32, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    if (word & 0xffa0_e000) != 0x45a0_c000 {
        return Ok(false);
    }
    let vl = active_vl_bytes(ctx.cpu);
    let elem = if ((word >> 22) & 1) != 0 {
        8usize
    } else {
        4usize
    };
    let dim = vl / elem;
    let zm = ((word >> 16) & 0x1f) as usize;
    let pg = read_p(ctx.cpu, ((word >> 10) & 7) as usize);
    let zn = ((word >> 5) & 0x1f) as usize;
    let zd = (word & 0x1f) as usize;
    let a = read_z_sync(ctx.cpu, ctx.isa, zn);
    let b = read_z_sync(ctx.cpu, ctx.isa, zm);
    let mut out = [0u8; MAX_SVE_VL_BYTES];
    for i in 0..dim {
        if !pbit(&pg, i * elem) {
            continue;
        }
        let target = get_elem(&b, i, elem);
        let mut cnt = 0u64;
        for j in 0..=i {
            if pbit(&pg, j * elem) && get_elem(&a, j, elem) == target {
                cnt += 1;
            }
        }
        put_elem(&mut out, i, elem, cnt);
    }
    write_z(ctx.cpu, ctx.isa, zd, &out[..vl]);
    Ok(true)
}
