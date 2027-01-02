// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room scalar `OptOp` JIT lowerings for ARMv8 Cryptography Extension SHA-1 and SHA-256
//! (`NEON_sha1{c,p,m,su0,su1}`, `NEON_sha256{h,h2,su0,su1}`), matching `gndli-emu`'s
//! `overlay_simd/a64_crypto.rs` bit-for-bit with zero `unsafe` code.

use gndli_core::Varnode;
use gndli_sleigh::{PcodeInst, PcodeOp};

use crate::pcode_opt::{OptOp, OptOperand};

use super::SimdCtx;
use crate::direct_ram::simd_callother::{alloc_u, alu1, alu2};

#[derive(Clone, Copy)]
enum Sha1Kind {
    Choose,
    Parity,
    Majority,
}

#[derive(Clone, Copy)]
struct Sha1Su0Triple {
    a: OptOperand,
    b: OptOperand,
    c: OptOperand,
}

#[derive(Clone, Copy)]
struct Sha256SigmaSpec {
    r0: u64,
    r1: u64,
    r2_or_shr: u64,
    third_is_shr: bool,
}

/// Attempts to lower an AArch64 SHA-1 or SHA-256 `NEON_*` `CALLOTHER` into pure scalar [`OptOp`]s.
pub(super) fn try_lower_a64_sha_callother(
    name: &str,
    dst: Varnode,
    pinst: &PcodeInst,
    ctx: &mut SimdCtx<'_>,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let args = pinst.inputs.get(1..)?;
    if dst.size != 16 {
        return None;
    }
    match name {
        "NEON_sha1c" | "NEON_sha1p" | "NEON_sha1m" => {
            if !(3..=4).contains(&args.len())
                || args[0].size != 16
                || args[1].size < 4
                || args[2].size != 16
            {
                return None;
            }
            let kind = match name {
                "NEON_sha1c" => Sha1Kind::Choose,
                "NEON_sha1p" => Sha1Kind::Parity,
                _ => Sha1Kind::Majority,
            };
            Some(lower_sha1_round(dst, args[0], args[1], args[2], kind, ctx))
        }
        "NEON_sha1su0" => {
            if !(3..=4).contains(&args.len())
                || args[0].size != 16
                || args[1].size != 16
                || args[2].size != 16
            {
                return None;
            }
            Some(lower_sha1su0(dst, args[0], args[1], args[2], ctx))
        }
        "NEON_sha1su1" => {
            if !(2..=3).contains(&args.len()) || args[0].size != 16 || args[1].size != 16 {
                return None;
            }
            Some(lower_sha1su1(dst, args[0], args[1], ctx))
        }
        "NEON_sha256h" | "NEON_sha256h2" => {
            if !(3..=4).contains(&args.len())
                || args[0].size != 16
                || args[1].size != 16
                || args[2].size != 16
            {
                return None;
            }
            Some(lower_sha256_hash(
                dst,
                args[0],
                args[1],
                args[2],
                name == "NEON_sha256h",
                ctx,
            ))
        }
        "NEON_sha256su0" => {
            if !(2..=3).contains(&args.len()) || args[0].size != 16 || args[1].size != 16 {
                return None;
            }
            Some(lower_sha256su0(dst, args[0], args[1], ctx))
        }
        "NEON_sha256su1" => {
            if !(3..=4).contains(&args.len())
                || args[0].size != 16
                || args[1].size != 16
                || args[2].size != 16
            {
                return None;
            }
            Some(lower_sha256su1(dst, args[0], args[1], args[2], ctx))
        }
        _ => None,
    }
}

fn read_u32x4(
    vn: Varnode,
    ctx: &mut SimdCtx<'_>,
    tag: &'static str,
) -> Result<[OptOperand; 4], &'static str> {
    Ok([
        ctx.read_slice(vn, 0, 4, tag)?,
        ctx.read_slice(vn, 4, 4, tag)?,
        ctx.read_slice(vn, 8, 4, tag)?,
        ctx.read_slice(vn, 12, 4, tag)?,
    ])
}

fn write_u32x4(
    ops: &mut Vec<OptOp>,
    dst: Varnode,
    vals: [OptOperand; 4],
    ctx: &mut SimdCtx<'_>,
    tag: &'static str,
) -> Result<(), &'static str> {
    for (idx, val) in vals.into_iter().enumerate() {
        let d = ctx.write_slice(dst, (idx as u32) * 4, 4, tag)?;
        ops.push(alu1(PcodeOp::Copy, d, val));
    }
    Ok(())
}

fn emit_u32_op(
    ops: &mut Vec<OptOp>,
    op: PcodeOp,
    lhs: OptOperand,
    rhs: OptOperand,
    uniq_end: &mut usize,
) -> Result<OptOperand, &'static str> {
    let dst = alloc_u(uniq_end, 4)?;
    ops.push(alu2(op, dst, lhs, rhs));
    Ok(dst.as_operand())
}

fn emit_rotl32(
    ops: &mut Vec<OptOp>,
    v: OptOperand,
    k: u64,
    uniq_end: &mut usize,
) -> Result<OptOperand, &'static str> {
    let l = emit_u32_op(
        ops,
        PcodeOp::IntLeft,
        v,
        OptOperand::Const { value: k, size: 4 },
        uniq_end,
    )?;
    let r = emit_u32_op(
        ops,
        PcodeOp::IntRight,
        v,
        OptOperand::Const {
            value: 32 - k,
            size: 4,
        },
        uniq_end,
    )?;
    emit_u32_op(ops, PcodeOp::IntOr, l, r, uniq_end)
}

fn emit_rotr32(
    ops: &mut Vec<OptOp>,
    v: OptOperand,
    k: u64,
    uniq_end: &mut usize,
) -> Result<OptOperand, &'static str> {
    emit_rotl32(ops, v, 32 - k, uniq_end)
}

fn emit_sha256_sigma(
    ops: &mut Vec<OptOp>,
    v: OptOperand,
    spec: Sha256SigmaSpec,
    uniq_end: &mut usize,
) -> Result<OptOperand, &'static str> {
    let a = emit_rotr32(ops, v, spec.r0, uniq_end)?;
    let b = emit_rotr32(ops, v, spec.r1, uniq_end)?;
    let c = if spec.third_is_shr {
        emit_u32_op(
            ops,
            PcodeOp::IntRight,
            v,
            OptOperand::Const {
                value: spec.r2_or_shr,
                size: 4,
            },
            uniq_end,
        )?
    } else {
        emit_rotr32(ops, v, spec.r2_or_shr, uniq_end)?
    };
    let ab = emit_u32_op(ops, PcodeOp::IntXor, a, b, uniq_end)?;
    emit_u32_op(ops, PcodeOp::IntXor, ab, c, uniq_end)
}

fn lower_sha1_round(
    dst: Varnode,
    vd: Varnode,
    vn: Varnode,
    vm: Varnode,
    kind: Sha1Kind,
    ctx: &mut SimdCtx<'_>,
) -> Result<Vec<OptOp>, &'static str> {
    let mut x = read_u32x4(vd, ctx, "sha1 vd")?;
    let mut y = ctx.read_slice(vn, 0, 4, "sha1 vn")?;
    let w = read_u32x4(vm, ctx, "sha1 vm")?;
    let mut ops = Vec::with_capacity(64);
    for word in w {
        let t = match kind {
            Sha1Kind::Choose => {
                let x23 = emit_u32_op(&mut ops, PcodeOp::IntXor, x[2], x[3], ctx.uniq_end)?;
                let masked = emit_u32_op(&mut ops, PcodeOp::IntAnd, x23, x[1], ctx.uniq_end)?;
                emit_u32_op(&mut ops, PcodeOp::IntXor, masked, x[3], ctx.uniq_end)?
            }
            Sha1Kind::Parity => {
                let x12 = emit_u32_op(&mut ops, PcodeOp::IntXor, x[1], x[2], ctx.uniq_end)?;
                emit_u32_op(&mut ops, PcodeOp::IntXor, x12, x[3], ctx.uniq_end)?
            }
            Sha1Kind::Majority => {
                let a = emit_u32_op(&mut ops, PcodeOp::IntAnd, x[1], x[2], ctx.uniq_end)?;
                let o = emit_u32_op(&mut ops, PcodeOp::IntOr, x[1], x[2], ctx.uniq_end)?;
                let b = emit_u32_op(&mut ops, PcodeOp::IntAnd, o, x[3], ctx.uniq_end)?;
                emit_u32_op(&mut ops, PcodeOp::IntOr, a, b, ctx.uniq_end)?
            }
        };
        let rot_a = emit_rotl32(&mut ops, x[0], 5, ctx.uniq_end)?;
        let s0 = emit_u32_op(&mut ops, PcodeOp::IntAdd, y, rot_a, ctx.uniq_end)?;
        let s1 = emit_u32_op(&mut ops, PcodeOp::IntAdd, s0, t, ctx.uniq_end)?;
        let next_a = emit_u32_op(&mut ops, PcodeOp::IntAdd, s1, word, ctx.uniq_end)?;
        let rot_b = emit_rotl32(&mut ops, x[1], 30, ctx.uniq_end)?;
        y = x[3];
        x = [next_a, x[0], rot_b, x[2]];
    }
    write_u32x4(&mut ops, dst, x, ctx, "sha1 dst")?;
    Ok(ops)
}

fn lower_sha1su0(
    dst: Varnode,
    vd: Varnode,
    vn: Varnode,
    vm: Varnode,
    ctx: &mut SimdCtx<'_>,
) -> Result<Vec<OptOp>, &'static str> {
    let x = read_u32x4(vd, ctx, "sha1su0 vd")?;
    let y = read_u32x4(vn, ctx, "sha1su0 vn")?;
    let z = read_u32x4(vm, ctx, "sha1su0 vm")?;
    let mut ops = Vec::with_capacity(16);
    let triples = [
        Sha1Su0Triple {
            a: x[2],
            b: x[0],
            c: z[0],
        },
        Sha1Su0Triple {
            a: x[3],
            b: x[1],
            c: z[1],
        },
        Sha1Su0Triple {
            a: y[0],
            b: x[2],
            c: z[2],
        },
        Sha1Su0Triple {
            a: y[1],
            b: x[3],
            c: z[3],
        },
    ];
    let mut out = [x[0]; 4];
    for (idx, tr) in triples.into_iter().enumerate() {
        let ab = emit_u32_op(&mut ops, PcodeOp::IntXor, tr.a, tr.b, ctx.uniq_end)?;
        out[idx] = emit_u32_op(&mut ops, PcodeOp::IntXor, ab, tr.c, ctx.uniq_end)?;
    }
    write_u32x4(&mut ops, dst, out, ctx, "sha1su0 dst")?;
    Ok(ops)
}

fn lower_sha1su1(
    dst: Varnode,
    vd: Varnode,
    vn: Varnode,
    ctx: &mut SimdCtx<'_>,
) -> Result<Vec<OptOp>, &'static str> {
    let x = read_u32x4(vd, ctx, "sha1su1 vd")?;
    let y = read_u32x4(vn, ctx, "sha1su1 vn")?;
    let mut ops = Vec::with_capacity(24);
    let t0 = emit_u32_op(&mut ops, PcodeOp::IntXor, x[0], y[1], ctx.uniq_end)?;
    let r0 = emit_rotl32(&mut ops, t0, 1, ctx.uniq_end)?;
    let t1 = emit_u32_op(&mut ops, PcodeOp::IntXor, x[1], y[2], ctx.uniq_end)?;
    let r1 = emit_rotl32(&mut ops, t1, 1, ctx.uniq_end)?;
    let t2 = emit_u32_op(&mut ops, PcodeOp::IntXor, x[2], y[3], ctx.uniq_end)?;
    let r2 = emit_rotl32(&mut ops, t2, 1, ctx.uniq_end)?;
    let t3 = emit_u32_op(&mut ops, PcodeOp::IntXor, x[3], r0, ctx.uniq_end)?;
    let r3 = emit_rotl32(&mut ops, t3, 1, ctx.uniq_end)?;
    write_u32x4(&mut ops, dst, [r0, r1, r2, r3], ctx, "sha1su1 dst")?;
    Ok(ops)
}

fn lower_sha256_hash(
    dst: Varnode,
    vd: Varnode,
    vn: Varnode,
    vm: Varnode,
    part1: bool,
    ctx: &mut SimdCtx<'_>,
) -> Result<Vec<OptOp>, &'static str> {
    const BIG_SIGMA1: Sha256SigmaSpec = Sha256SigmaSpec {
        r0: 6,
        r1: 11,
        r2_or_shr: 25,
        third_is_shr: false,
    };
    const BIG_SIGMA0: Sha256SigmaSpec = Sha256SigmaSpec {
        r0: 2,
        r1: 13,
        r2_or_shr: 22,
        third_is_shr: false,
    };
    let d_in = read_u32x4(vd, ctx, "sha256 vd")?;
    let n_in = read_u32x4(vn, ctx, "sha256 vn")?;
    let w = read_u32x4(vm, ctx, "sha256 vm")?;
    let (mut x, mut y) = if part1 { (d_in, n_in) } else { (n_in, d_in) };
    let mut ops = Vec::with_capacity(144);
    for word in w {
        let y12 = emit_u32_op(&mut ops, PcodeOp::IntXor, y[1], y[2], ctx.uniq_end)?;
        let y_and = emit_u32_op(&mut ops, PcodeOp::IntAnd, y12, y[0], ctx.uniq_end)?;
        let ch = emit_u32_op(&mut ops, PcodeOp::IntXor, y_and, y[2], ctx.uniq_end)?;
        let m_and = emit_u32_op(&mut ops, PcodeOp::IntAnd, x[0], x[1], ctx.uniq_end)?;
        let m_or = emit_u32_op(&mut ops, PcodeOp::IntOr, x[0], x[1], ctx.uniq_end)?;
        let m_and2 = emit_u32_op(&mut ops, PcodeOp::IntAnd, m_or, x[2], ctx.uniq_end)?;
        let maj = emit_u32_op(&mut ops, PcodeOp::IntOr, m_and, m_and2, ctx.uniq_end)?;
        let s1 = emit_sha256_sigma(&mut ops, y[0], BIG_SIGMA1, ctx.uniq_end)?;
        let s0 = emit_sha256_sigma(&mut ops, x[0], BIG_SIGMA0, ctx.uniq_end)?;
        let t0 = emit_u32_op(&mut ops, PcodeOp::IntAdd, y[3], ch, ctx.uniq_end)?;
        let t1 = emit_u32_op(&mut ops, PcodeOp::IntAdd, t0, s1, ctx.uniq_end)?;
        let t1 = emit_u32_op(&mut ops, PcodeOp::IntAdd, t1, word, ctx.uniq_end)?;
        let new_e = emit_u32_op(&mut ops, PcodeOp::IntAdd, x[3], t1, ctx.uniq_end)?;
        let na0 = emit_u32_op(&mut ops, PcodeOp::IntAdd, t1, maj, ctx.uniq_end)?;
        let new_a = emit_u32_op(&mut ops, PcodeOp::IntAdd, na0, s0, ctx.uniq_end)?;
        x = [new_a, x[0], x[1], x[2]];
        y = [new_e, y[0], y[1], y[2]];
    }
    write_u32x4(&mut ops, dst, if part1 { x } else { y }, ctx, "sha256 dst")?;
    Ok(ops)
}

fn lower_sha256su0(
    dst: Varnode,
    vd: Varnode,
    vn: Varnode,
    ctx: &mut SimdCtx<'_>,
) -> Result<Vec<OptOp>, &'static str> {
    const SMALL_SIGMA0: Sha256SigmaSpec = Sha256SigmaSpec {
        r0: 7,
        r1: 18,
        r2_or_shr: 3,
        third_is_shr: true,
    };
    let x = read_u32x4(vd, ctx, "sha256su0 vd")?;
    let y = read_u32x4(vn, ctx, "sha256su0 vn")?;
    let t = [x[1], x[2], x[3], y[0]];
    let mut ops = Vec::with_capacity(48);
    let mut out = [x[0]; 4];
    for idx in 0..4 {
        let s0 = emit_sha256_sigma(&mut ops, t[idx], SMALL_SIGMA0, ctx.uniq_end)?;
        out[idx] = emit_u32_op(&mut ops, PcodeOp::IntAdd, x[idx], s0, ctx.uniq_end)?;
    }
    write_u32x4(&mut ops, dst, out, ctx, "sha256su0 dst")?;
    Ok(ops)
}

fn lower_sha256su1(
    dst: Varnode,
    vd: Varnode,
    vn: Varnode,
    vm: Varnode,
    ctx: &mut SimdCtx<'_>,
) -> Result<Vec<OptOp>, &'static str> {
    const SMALL_SIGMA1: Sha256SigmaSpec = Sha256SigmaSpec {
        r0: 17,
        r1: 19,
        r2_or_shr: 10,
        third_is_shr: true,
    };
    let x = read_u32x4(vd, ctx, "sha256su1 vd")?;
    let y = read_u32x4(vn, ctx, "sha256su1 vn")?;
    let z = read_u32x4(vm, ctx, "sha256su1 vm")?;
    let t0 = [y[1], y[2], y[3], z[0]];
    let mut ops = Vec::with_capacity(64);
    let mut out = [x[0]; 4];
    for idx in 0..4 {
        let src_s1 = match idx {
            0 => z[2],
            1 => z[3],
            2 => out[0],
            _ => out[1],
        };
        let s1 = emit_sha256_sigma(&mut ops, src_s1, SMALL_SIGMA1, ctx.uniq_end)?;
        let sum = emit_u32_op(&mut ops, PcodeOp::IntAdd, x[idx], t0[idx], ctx.uniq_end)?;
        out[idx] = emit_u32_op(&mut ops, PcodeOp::IntAdd, sum, s1, ctx.uniq_end)?;
    }
    write_u32x4(&mut ops, dst, out, ctx, "sha256su1 dst")?;
    Ok(ops)
}
