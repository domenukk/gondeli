// SPDX-License-Identifier: MIT OR Apache-2.0
//! AArch64 SVE floating-point arithmetic, FMA, reductions, and predicated load/store ops.

use gndli_core::Address;

use crate::error::EmuExit;
use crate::overlay_handlers::UserOpContext;
use crate::overlay_handlers::sve::{
    MAX_SVE_PL_BYTES, MAX_SVE_VL_BYTES, active_vl_bytes, ap_round, fma_f32, fma_f64, get_elem,
    pbit, put_elem, read_ffr, read_p, read_x_or_sp, read_x_or_zero, read_z_sync, set_pbit,
    sext_elem, write_ffr, write_p, write_z,
};

pub(super) fn exec_sve_65(word: u32, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    let vl = active_vl_bytes(ctx.cpu);
    let size = (word >> 22) & 3;
    if !matches!(size, 2 | 3) {
        return Ok(false);
    }
    let is_f64 = size == 3;
    let elem = if is_f64 { 8usize } else { 4usize };
    let dim = vl / elem;
    let zd = (word & 0x1f) as usize;
    let zn = ((word >> 5) & 0x1f) as usize;
    let zm = ((word >> 16) & 0x1f) as usize;
    let round = ap_round(ctx.cpu.fp.rounding_mode);

    // 1. Unpredicated FP arithmetic (`fadd` 00, `fsub` 01, `fmul` 02).
    if (word & 0xff20_e000) == 0x6500_0000 {
        let opc = (word >> 10) & 7;
        let a = read_z_sync(ctx.cpu, ctx.isa, zn);
        let b = read_z_sync(ctx.cpu, ctx.isa, zm);
        let mut out = [0u8; MAX_SVE_VL_BYTES];
        for i in 0..dim {
            let r = if is_f64 {
                let (x, y) = (
                    f64::from_bits(get_elem(&a, i, 8)),
                    f64::from_bits(get_elem(&b, i, 8)),
                );
                match opc {
                    0 => (x + y).to_bits(),
                    1 => (x - y).to_bits(),
                    2 => (x * y).to_bits(),
                    _ => return Ok(false),
                }
            } else {
                let (x, y) = (
                    f32::from_bits(get_elem(&a, i, 4) as u32),
                    f32::from_bits(get_elem(&b, i, 4) as u32),
                );
                u64::from(match opc {
                    0 => (x + y).to_bits(),
                    1 => (x - y).to_bits(),
                    2 => (x * y).to_bits(),
                    _ => return Ok(false),
                })
            };
            put_elem(&mut out, i, elem, r);
        }
        write_z(ctx.cpu, ctx.isa, zd, &out[..vl]);
        return Ok(true);
    }

    // 2. Predicated FP arithmetic (`6500_8000`): fadd(0), fsub(1), fmul(2), fsubr(3),
    //    fmaxnm(4), fminnm(5), fmax(6), fmin(7), fdivr(c), fdiv(d).
    if (word & 0xff20_e000) == 0x6500_8000 {
        let opc = (word >> 16) & 0x1f;
        let pg = read_p(ctx.cpu, ((word >> 10) & 7) as usize);
        let d = read_z_sync(ctx.cpu, ctx.isa, zd);
        let m = read_z_sync(ctx.cpu, ctx.isa, zn);
        let mut out = d;
        for i in 0..dim {
            if !pbit(&pg, i * elem) {
                continue;
            }
            let r = if is_f64 {
                let (x, y) = (
                    f64::from_bits(get_elem(&d, i, 8)),
                    f64::from_bits(get_elem(&m, i, 8)),
                );
                match opc {
                    0 => (x + y).to_bits(),
                    1 => (x - y).to_bits(),
                    2 => (x * y).to_bits(),
                    3 => (y - x).to_bits(),
                    4 => x.max(y).to_bits(),
                    5 => x.min(y).to_bits(),
                    6 => (if x.is_nan() || y.is_nan() {
                        f64::NAN
                    } else {
                        x.max(y)
                    })
                    .to_bits(),
                    7 => (if x.is_nan() || y.is_nan() {
                        f64::NAN
                    } else {
                        x.min(y)
                    })
                    .to_bits(),
                    12 => (y / x).to_bits(),
                    13 => (x / y).to_bits(),
                    _ => return Ok(false),
                }
            } else {
                let (x, y) = (
                    f32::from_bits(get_elem(&d, i, 4) as u32),
                    f32::from_bits(get_elem(&m, i, 4) as u32),
                );
                u64::from(match opc {
                    0 => (x + y).to_bits(),
                    1 => (x - y).to_bits(),
                    2 => (x * y).to_bits(),
                    3 => (y - x).to_bits(),
                    4 => x.max(y).to_bits(),
                    5 => x.min(y).to_bits(),
                    6 => (if x.is_nan() || y.is_nan() {
                        f32::NAN
                    } else {
                        x.max(y)
                    })
                    .to_bits(),
                    7 => (if x.is_nan() || y.is_nan() {
                        f32::NAN
                    } else {
                        x.min(y)
                    })
                    .to_bits(),
                    12 => (y / x).to_bits(),
                    13 => (x / y).to_bits(),
                    _ => return Ok(false),
                })
            };
            put_elem(&mut out, i, elem, r);
        }
        write_z(ctx.cpu, ctx.isa, zd, &out[..vl]);
        return Ok(true);
    }

    // 3. Predicated FP reductions (`6500_2000`): faddv(0), fmaxnmv(4), fminnmv(5), fmaxv(6), fminv(7).
    if (word & 0xff30_e000) == 0x6500_2000 {
        let opc = (word >> 16) & 0xf;
        let pg = read_p(ctx.cpu, ((word >> 10) & 7) as usize);
        let src = read_z_sync(ctx.cpu, ctx.isa, zn);
        let mut out = [0u8; MAX_SVE_VL_BYTES];
        if is_f64 {
            let res = match opc {
                0 => {
                    let mut acc = 0.0f64;
                    for i in 0..dim {
                        if pbit(&pg, i * 8) {
                            acc += f64::from_bits(get_elem(&src, i, 8));
                        }
                    }
                    acc.to_bits()
                }
                4 | 6 => {
                    let mut acc = f64::NEG_INFINITY;
                    for i in 0..dim {
                        if pbit(&pg, i * 8) {
                            let v = f64::from_bits(get_elem(&src, i, 8));
                            acc = if opc == 6 && (acc.is_nan() || v.is_nan()) {
                                f64::NAN
                            } else {
                                acc.max(v)
                            };
                        }
                    }
                    acc.to_bits()
                }
                5 | 7 => {
                    let mut acc = f64::INFINITY;
                    for i in 0..dim {
                        if pbit(&pg, i * 8) {
                            let v = f64::from_bits(get_elem(&src, i, 8));
                            acc = if opc == 7 && (acc.is_nan() || v.is_nan()) {
                                f64::NAN
                            } else {
                                acc.min(v)
                            };
                        }
                    }
                    acc.to_bits()
                }
                _ => return Ok(false),
            };
            put_elem(&mut out, 0, 8, res);
        } else {
            let res = match opc {
                0 => {
                    let mut acc = 0.0f32;
                    for i in 0..dim {
                        if pbit(&pg, i * 4) {
                            acc += f32::from_bits(get_elem(&src, i, 4) as u32);
                        }
                    }
                    acc.to_bits()
                }
                4 | 6 => {
                    let mut acc = f32::NEG_INFINITY;
                    for i in 0..dim {
                        if pbit(&pg, i * 4) {
                            let v = f32::from_bits(get_elem(&src, i, 4) as u32);
                            acc = if opc == 6 && (acc.is_nan() || v.is_nan()) {
                                f32::NAN
                            } else {
                                acc.max(v)
                            };
                        }
                    }
                    acc.to_bits()
                }
                5 | 7 => {
                    let mut acc = f32::INFINITY;
                    for i in 0..dim {
                        if pbit(&pg, i * 4) {
                            let v = f32::from_bits(get_elem(&src, i, 4) as u32);
                            acc = if opc == 7 && (acc.is_nan() || v.is_nan()) {
                                f32::NAN
                            } else {
                                acc.min(v)
                            };
                        }
                    }
                    acc.to_bits()
                }
                _ => return Ok(false),
            };
            put_elem(&mut out, 0, 4, u64::from(res));
        }
        write_z(ctx.cpu, ctx.isa, zd, &out[..vl]);
        return Ok(true);
    }

    // 4. Predicated FP FMA (`6520_0000`): FMLA(0), FMLS(1), FNMLA(2), FNMLS(3), FMAD(4), FMSB(5), FNMAD(6), FNMSB(7).
    if (word & 0xff20_0000) == 0x6520_0000 {
        let op = (word >> 13) & 7;
        let is_mad = (op & 4) != 0;
        let neg_acc = (op & 2) != 0;
        let neg_mul = ((op & 1) != 0) ^ neg_acc;
        let pg = read_p(ctx.cpu, ((word >> 10) & 7) as usize);
        let a = read_z_sync(ctx.cpu, ctx.isa, zm);
        let b = read_z_sync(ctx.cpu, ctx.isa, zn);
        let d = read_z_sync(ctx.cpu, ctx.isa, zd);
        let mut out = d;
        for i in 0..dim {
            if !pbit(&pg, i * elem) {
                continue;
            }
            if is_f64 {
                let (va, vb, vd) = (get_elem(&a, i, 8), get_elem(&b, i, 8), get_elem(&d, i, 8));
                let (mut m1, m2, mut acc) = if is_mad { (vd, vb, va) } else { (vb, va, vd) };
                if neg_mul {
                    m1 ^= 1u64 << 63;
                }
                if neg_acc {
                    acc ^= 1u64 << 63;
                }
                put_elem(&mut out, i, 8, fma_f64(m1, m2, acc, round));
            } else {
                let (va, vb, vd) = (
                    get_elem(&a, i, 4) as u32,
                    get_elem(&b, i, 4) as u32,
                    get_elem(&d, i, 4) as u32,
                );
                let (mut m1, m2, mut acc) = if is_mad { (vd, vb, va) } else { (vb, va, vd) };
                if neg_mul {
                    m1 ^= 1u32 << 31;
                }
                if neg_acc {
                    acc ^= 1u32 << 31;
                }
                put_elem(&mut out, i, 4, u64::from(fma_f32(m1, m2, acc, round)));
            }
        }
        write_z(ctx.cpu, ctx.isa, zd, &out[..vl]);
        return Ok(true);
    }
    Ok(false)
}

pub(super) fn exec_sve_ldr_str(
    word: u32,
    is_store: bool,
    ctx: &mut UserOpContext<'_>,
) -> Result<bool, EmuExit> {
    let vl = active_vl_bytes(ctx.cpu);
    let pl = vl / 8;
    let is_z = ((word >> 14) & 1) == 0;
    let raw9 = (((word >> 16) & 0x3f) << 3) | ((word >> 10) & 7);
    let simm = (i32::from_ne_bytes((raw9 << 23).to_ne_bytes()) >> 23) as i64;
    let rn = ((word >> 5) & 0x1f) as usize;
    let rt = (word & 0x1f) as usize;
    let unit = if is_z { vl } else { pl };
    let ea = read_x_or_sp(ctx.cpu, ctx.isa, rn).wrapping_add(simm.wrapping_mul(unit as i64) as u64);
    let sp = ctx.isa.default_space;

    if is_store {
        if is_z {
            let z = read_z_sync(ctx.cpu, ctx.isa, rt);
            ctx.mmu
                .write_bytes(Address::new(sp, ea), &z[..vl])
                .map_err(|f| f.into_emu_exit())?;
        } else {
            let p = read_p(ctx.cpu, rt & 15);
            ctx.mmu
                .write_bytes(Address::new(sp, ea), &p[..pl])
                .map_err(|f| f.into_emu_exit())?;
        }
    } else if is_z {
        let mut buf = [0u8; MAX_SVE_VL_BYTES];
        ctx.mmu
            .read_bytes(Address::new(sp, ea), &mut buf[..vl])
            .map_err(|f| f.into_emu_exit())?;
        write_z(ctx.cpu, ctx.isa, rt, &buf[..vl]);
    } else {
        let mut buf = [0u8; MAX_SVE_PL_BYTES];
        ctx.mmu
            .read_bytes(Address::new(sp, ea), &mut buf[..pl])
            .map_err(|f| f.into_emu_exit())?;
        write_p(ctx.cpu, ctx.isa, rt & 15, &buf[..pl]);
    }
    Ok(true)
}

fn decode_ld1_dtype(dtype: u32) -> Option<(usize, usize, bool)> {
    // Returns (mem_elem_bytes, vec_elem_bytes, sign_extend).
    Some(match dtype {
        0 => (1, 1, false),
        1 => (1, 2, false),
        2 => (1, 4, false),
        3 => (1, 8, false),
        4 => (4, 8, true),
        5 => (2, 2, false),
        6 => (2, 4, false),
        7 => (2, 8, false),
        8 => (2, 8, true),
        9 => (2, 4, true),
        10 => (4, 4, false),
        11 => (4, 8, false),
        12 => (1, 8, true),
        13 => (1, 4, true),
        14 => (1, 2, true),
        15 => (8, 8, false),
        _ => return None,
    })
}

pub(super) fn exec_sve_ld1(word: u32, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    let vl = active_vl_bytes(ctx.cpu);
    let dtype = (word >> 21) & 0xf;
    let Some((mem_elem, vec_elem, is_signed)) = decode_ld1_dtype(dtype) else {
        return Ok(false);
    };
    let sub = (word >> 13) & 7;
    let pg = read_p(ctx.cpu, ((word >> 10) & 7) as usize);
    let rn = ((word >> 5) & 0x1f) as usize;
    let zt = (word & 0x1f) as usize;
    let dim = vl / vec_elem;
    let sp = ctx.isa.default_space;

    let (base, is_ff) = match sub {
        // Scalar + immediate `mul vl` (`sub == 5`).
        5 => {
            let raw4 = (word >> 16) & 0xf;
            let simm = (i32::from_ne_bytes((raw4 << 28).to_ne_bytes()) >> 28) as i64;
            let step = (dim * mem_elem) as i64;
            (
                read_x_or_sp(ctx.cpu, ctx.isa, rn).wrapping_add(simm.wrapping_mul(step) as u64),
                false,
            )
        }
        // Scalar + scalar index (`sub == 2` normal, `sub == 3` first-fault `ldff1*`).
        2 | 3 => {
            let rm = ((word >> 16) & 0x1f) as usize;
            let scale = mem_elem.trailing_zeros();
            let off = read_x_or_zero(ctx.cpu, ctx.isa, rm) << scale;
            (
                read_x_or_sp(ctx.cpu, ctx.isa, rn).wrapping_add(off),
                sub == 3,
            )
        }
        _ => return Ok(false),
    };

    let mut out = [0u8; MAX_SVE_VL_BYTES];
    let mut ffr = if is_ff {
        read_ffr(ctx.cpu)
    } else {
        [0xffu8; MAX_SVE_PL_BYTES]
    };
    let mut faulted = false;
    let mut saw_active = false;
    for i in 0..dim {
        if faulted {
            for b in 0..vec_elem {
                set_pbit(&mut ffr, i * vec_elem + b, false);
            }
            continue;
        }
        if !pbit(&pg, i * vec_elem) {
            continue;
        }
        let is_first_active = !saw_active;
        saw_active = true;
        if is_ff && !pbit(&ffr, i * vec_elem) {
            faulted = true;
            for b in 0..vec_elem {
                set_pbit(&mut ffr, i * vec_elem + b, false);
            }
            continue;
        }
        let ea = base.wrapping_add((i * mem_elem) as u64);
        let mut raw = [0u8; 8];
        match ctx
            .mmu
            .read_bytes(Address::new(sp, ea), &mut raw[..mem_elem])
        {
            Ok(()) => {
                let v = u64::from_le_bytes(raw);
                let ext = if is_signed {
                    sext_elem(v, mem_elem) as u64
                } else {
                    v
                };
                put_elem(&mut out, i, vec_elem, ext);
            }
            Err(fault) => {
                if !is_ff || is_first_active {
                    return Err(fault.into_emu_exit());
                }
                faulted = true;
                for b in 0..vec_elem {
                    set_pbit(&mut ffr, i * vec_elem + b, false);
                }
            }
        }
    }
    write_z(ctx.cpu, ctx.isa, zt, &out[..vl]);
    if is_ff {
        write_ffr(ctx.cpu, ctx.isa, &ffr);
    }
    Ok(true)
}

pub(super) fn exec_sve_st1(word: u32, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    if (word & 0xffc0_a000) == 0xe580_0000 {
        return exec_sve_ldr_str(word, true, ctx);
    }
    let vl = active_vl_bytes(ctx.cpu);
    let msz = (word >> 23) & 3;
    let esz = (word >> 21) & 3;
    if esz < msz {
        return Ok(false);
    }
    let mem_elem = 1usize << msz;
    let vec_elem = 1usize << esz;
    let dim = vl / vec_elem;
    let sub = (word >> 13) & 7;
    let pg = read_p(ctx.cpu, ((word >> 10) & 7) as usize);
    let rn = ((word >> 5) & 0x1f) as usize;
    let zt = (word & 0x1f) as usize;
    let sp = ctx.isa.default_space;

    let base = match sub {
        // Scalar + immediate `mul vl` (`sub == 7`).
        7 => {
            let raw4 = (word >> 16) & 0xf;
            let simm = (i32::from_ne_bytes((raw4 << 28).to_ne_bytes()) >> 28) as i64;
            let step = (dim * mem_elem) as i64;
            read_x_or_sp(ctx.cpu, ctx.isa, rn).wrapping_add(simm.wrapping_mul(step) as u64)
        }
        // Scalar + scalar index (`sub == 2`).
        2 => {
            let rm = ((word >> 16) & 0x1f) as usize;
            let off = read_x_or_zero(ctx.cpu, ctx.isa, rm) << msz;
            read_x_or_sp(ctx.cpu, ctx.isa, rn).wrapping_add(off)
        }
        _ => return Ok(false),
    };

    let src = read_z_sync(ctx.cpu, ctx.isa, zt);
    for i in 0..dim {
        if !pbit(&pg, i * vec_elem) {
            continue;
        }
        let ea = base.wrapping_add((i * mem_elem) as u64);
        let o = i * vec_elem;
        ctx.mmu
            .write_bytes(Address::new(sp, ea), &src[o..o + mem_elem])
            .map_err(|f| f.into_emu_exit())?;
    }
    Ok(true)
}
