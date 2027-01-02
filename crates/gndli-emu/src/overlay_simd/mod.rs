//! SSE2, AVX/AVX2, AArch64 NEON, and ARM coprocessor `CALLOTHER` user-op helpers.

mod a64_crypto;
mod a64_neon_int;

use gndli_core::Varnode;
use gndli_sleigh::{ExecutionFidelity, IsaInfo};

use crate::error::EmuExit;
use crate::overlay_handlers::{UserOpContext, UserOpOutcome};
use crate::value::Value;

/// Attempt to handle an architecture-specific SIMD or ARM coprocessor userop.
///
/// Returns `Ok(Some(outcome))` if handled, `Ok(None)` if `name` is unrecognized here,
/// or `Err(exit)` if the op failed.
pub(crate) fn try_handle_arch_userop(
    name: &str,
    args: &[Value],
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> Result<Option<UserOpOutcome>, EmuExit> {
    match name {
        // x86 / x86_64 SSE2 shuffle & unpack & compare ops.
        "pshuflw" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            let (src, imm) = x86_shuffle_args(args, out_len);
            Ok(Some(UserOpOutcome::Continue(Some(eval_pshuf_words(
                src, imm, false, out_len,
            )))))
        }
        "pshufhw" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            let (src, imm) = x86_shuffle_args(args, out_len);
            Ok(Some(UserOpOutcome::Continue(Some(eval_pshuf_words(
                src, imm, true, out_len,
            )))))
        }
        "pshufd" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            let (src, imm) = x86_shuffle_args(args, out_len);
            Ok(Some(UserOpOutcome::Continue(Some(eval_pshufd(
                src, imm, out_len,
            )))))
        }
        "punpcklbw" => Ok(Some(punpck(name, args, 1, false, out_len, ctx))),
        "punpcklwd" => Ok(Some(punpck(name, args, 2, false, out_len, ctx))),
        "punpckldq" => Ok(Some(punpck(name, args, 4, false, out_len, ctx))),
        "punpcklqdq" => Ok(Some(punpck(name, args, 8, false, out_len, ctx))),
        "punpckhbw" => Ok(Some(punpck(name, args, 1, true, out_len, ctx))),
        "punpckhwd" => Ok(Some(punpck(name, args, 2, true, out_len, ctx))),
        "punpckhdq" => Ok(Some(punpck(name, args, 4, true, out_len, ctx))),
        "punpckhqdq" => Ok(Some(punpck(name, args, 8, true, out_len, ctx))),
        "pmovmskb" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            let src = args.first().copied().unwrap_or(Value::zero(16));
            let mut mask = 0u64;
            for (i, &b) in src.as_le_bytes().iter().enumerate().take(64) {
                if (b & 0x80) != 0 {
                    mask |= 1u64 << i;
                }
            }
            Ok(Some(UserOpOutcome::Continue(Some(Value::from_u64(
                mask, out_len,
            )))))
        }
        "movmskpd" => Ok(Some(movmsk_fp(name, args, 8, out_len, ctx))),
        "movmskps" => Ok(Some(movmsk_fp(name, args, 4, out_len, ctx))),
        "pmaddwd" => Ok(Some(eval_pmaddwd(name, args, out_len, ctx))),
        "pmulhw" => Ok(Some(eval_pmulhw(name, args, out_len, ctx))),
        "packsswb" => Ok(Some(eval_packss(name, args, 2, out_len, ctx))),
        "packssdw" => Ok(Some(eval_packss(name, args, 4, out_len, ctx))),
        "pcmpeqb" => Ok(Some(pcmpeq(name, args, 1, out_len, ctx))),
        "pcmpeqw" => Ok(Some(pcmpeq(name, args, 2, out_len, ctx))),
        "pcmpeqd" => Ok(Some(pcmpeq(name, args, 4, out_len, ctx))),
        "psllw" => Ok(Some(pshift(name, args, 2, ShiftOp::Shl, out_len, ctx))),
        "psrlw" => Ok(Some(pshift(name, args, 2, ShiftOp::Lshr, out_len, ctx))),
        "psraw" => Ok(Some(pshift(name, args, 2, ShiftOp::Ashr, out_len, ctx))),
        "pslld" => Ok(Some(pshift(name, args, 4, ShiftOp::Shl, out_len, ctx))),
        "psrld" => Ok(Some(pshift(name, args, 4, ShiftOp::Lshr, out_len, ctx))),
        "psrad" => Ok(Some(pshift(name, args, 4, ShiftOp::Ashr, out_len, ctx))),
        "psllq" => Ok(Some(pshift(name, args, 8, ShiftOp::Shl, out_len, ctx))),
        "psrlq" => Ok(Some(pshift(name, args, 8, ShiftOp::Lshr, out_len, ctx))),
        "pslldq" => Ok(Some(pbyte_shift(name, args, true, out_len, ctx))),
        "psrldq" => Ok(Some(pbyte_shift(name, args, false, out_len, ctx))),
        "pshufb" => Ok(Some(pshufb(name, args, out_len, ctx))),

        // AArch64 NEON pairwise / across-vector / shift-narrow / compare / extract ops.
        "NEON_ext" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            let rn = args.first().copied().unwrap_or(Value::zero(out_len));
            let rm = args.get(1).copied().unwrap_or(Value::zero(out_len));
            let index = args.get(2).map_or(0usize, |v| v.as_u64() as usize);
            let total = usize::from(out_len).min(16);
            let mut concat = [0u8; 32];
            let rnb = rn.as_le_bytes();
            let rmb = rm.as_le_bytes();
            let n0 = rnb.len().min(total);
            let n1 = rmb.len().min(total);
            concat[..n0].copy_from_slice(&rnb[..n0]);
            concat[total..total + n1].copy_from_slice(&rmb[..n1]);
            let mut out = Value::zero(out_len);
            let start = index.min(total);
            let avail = (2 * total - start).min(total);
            out.as_le_bytes_mut()[..avail].copy_from_slice(&concat[start..start + avail]);
            Ok(Some(UserOpOutcome::Continue(Some(out))))
        }
        "NEON_umaxp" => Ok(Some(neon_pairwise(name, args, PairOp::Umax, out_len, ctx))),
        "NEON_uminp" => Ok(Some(neon_pairwise(name, args, PairOp::Umin, out_len, ctx))),
        "NEON_smaxp" => Ok(Some(neon_pairwise(name, args, PairOp::Smax, out_len, ctx))),
        "NEON_sminp" => Ok(Some(neon_pairwise(name, args, PairOp::Smin, out_len, ctx))),
        "NEON_addp" => Ok(Some(neon_pairwise(name, args, PairOp::Add, out_len, ctx))),
        "NEON_umaxv" => Ok(Some(neon_reduce(name, args, true, false, out_len, ctx))),
        "NEON_uminv" => Ok(Some(neon_reduce(name, args, false, false, out_len, ctx))),
        "NEON_smaxv" => Ok(Some(neon_reduce(name, args, true, true, out_len, ctx))),
        "NEON_sminv" => Ok(Some(neon_reduce(name, args, false, true, out_len, ctx))),
        "NEON_smin" => Ok(Some(neon_lanewise(name, args, false, true, out_len, ctx))),
        "NEON_smax" => Ok(Some(neon_lanewise(name, args, true, true, out_len, ctx))),
        "NEON_umin" => Ok(Some(neon_lanewise(name, args, false, false, out_len, ctx))),
        "NEON_umax" => Ok(Some(neon_lanewise(name, args, true, false, out_len, ctx))),
        "NEON_rev16" => Ok(Some(neon_rev(name, args, 2, out_len, ctx))),
        "NEON_rev32" => Ok(Some(neon_rev(name, args, 4, out_len, ctx))),
        "NEON_rev64" => Ok(Some(neon_rev(name, args, 8, out_len, ctx))),
        "NEON_saddlv" => Ok(Some(neon_addlv(name, args, true, out_len, ctx))),
        "NEON_uaddlv" => Ok(Some(neon_addlv(name, args, false, out_len, ctx))),
        "NEON_sri" => Ok(Some(neon_shift_insert(name, args, true, out_len, ctx))),
        "NEON_sli" => Ok(Some(neon_shift_insert(name, args, false, out_len, ctx))),
        "NEON_ushl" => Ok(Some(neon_vshl(name, args, false, out_len, ctx))),
        "NEON_sshl" => Ok(Some(neon_vshl(name, args, true, out_len, ctx))),
        "a64_TBL" => Ok(Some(neon_tbl(name, args, out_len, ctx))),
        "VectorUnsignedToFloat" => Ok(Some(arm_int_to_float(name, args, false, out_len, ctx))),
        "VectorSignedToFloat" => Ok(Some(arm_int_to_float(name, args, true, out_len, ctx))),
        "NEON_cmeq" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            let a = args.first().copied().unwrap_or(Value::zero(out_len));
            let b = args.get(1).copied().unwrap_or(Value::zero(out_len));
            let elem = args.get(2).map_or(1usize, |v| (v.as_u64() as usize).max(1));
            Ok(Some(UserOpOutcome::Continue(Some(eval_lane_eq(
                a, b, elem, out_len,
            )))))
        }
        "NEON_shrn" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            let src = args.first().copied().unwrap_or(Value::zero(16));
            let shift = args.get(1).map_or(0u32, |v| v.as_u64() as u32);
            let out_elem = args.get(2).map_or(1usize, |v| (v.as_u64() as usize).max(1));
            Ok(Some(UserOpOutcome::Continue(Some(eval_neon_shrn(
                src, shift, out_elem, out_len,
            )))))
        }
        name if name.starts_with("NEON_sha")
            || name.starts_with("NEON_aes")
            || name.starts_with("NEON_pmul") =>
        {
            a64_crypto::try_handle_a64_crypto(name, args, out_len, ctx)
        }

        // ARM32 saturation userops (`UnsignedSaturate(val, bits)`, etc.).
        "UnsignedSaturate" | "SignedSaturate" | "UnsignedDoesSaturate" | "SignedDoesSaturate" => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            let src = args.first().copied().unwrap_or(Value::zero(4));
            let signed_val = sign_extend_val(src);
            let max_bits = u32::from(out_len) * 8;
            let req_bits = args
                .get(1)
                .map_or(max_bits, |v| (v.as_u64() as u32).clamp(1, 64));
            let is_signed = name.starts_with("Signed");
            let is_check = name.contains("Does");
            let (lo, hi): (i128, i128) = if is_signed {
                let b = req_bits.clamp(1, 64);
                (-(1i128 << (b - 1)), (1i128 << (b - 1)) - 1)
            } else {
                let b = req_bits.clamp(1, 64);
                (0, (1i128 << b) - 1)
            };
            let out = if is_check {
                Value::from_bool(signed_val < lo || signed_val > hi, out_len)
            } else {
                let clamped = signed_val.clamp(lo, hi);
                Value::from_i128(clamped, out_len)
            };
            Ok(Some(UserOpOutcome::Continue(Some(out))))
        }

        // ARM32 coprocessor MRC (`coprocessor_movefromRt(cpn, opc1, opc2, CRn, CRm)`).
        "coprocessor_movefromRt" => {
            if args.len() >= 5 {
                let cpn = args[0].as_u64();
                let opc1 = args[1].as_u64();
                let opc2 = args[2].as_u64();
                let crn = resolve_arm_cr(ctx.isa, ctx.arg_varnodes.get(3).copied(), args[3]);
                let crm = resolve_arm_cr(ctx.isa, ctx.arg_varnodes.get(4).copied(), args[4]);
                if cpn == 15 && opc1 == 0 && crn == 13 && crm == 0 {
                    let val = match opc2 {
                        3 => Some(ctx.cpu.seg_bases.tpidruro),
                        2 => Some(ctx.cpu.seg_bases.tpidrurw),
                        _ => None,
                    };
                    if let Some(v) = val {
                        ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
                        return Ok(Some(UserOpOutcome::Continue(Some(Value::from_u64(
                            v, out_len,
                        )))));
                    }
                }
            }
            Ok(None)
        }
        // ARM32 coprocessor MCR (`coprocessor_moveto(cpn, opc1, opc2, Rt, CRn, CRm)`).
        "coprocessor_moveto" | "coprocessor_movetoRt" => {
            if args.len() >= 6 {
                let cpn = args[0].as_u64();
                let opc1 = args[1].as_u64();
                let opc2 = args[2].as_u64();
                let rt_val = args[3].as_u64();
                let crn = resolve_arm_cr(ctx.isa, ctx.arg_varnodes.get(4).copied(), args[4]);
                let crm = resolve_arm_cr(ctx.isa, ctx.arg_varnodes.get(5).copied(), args[5]);
                if cpn == 15 && opc1 == 0 && crn == 13 && crm == 0 {
                    match opc2 {
                        2 => {
                            ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
                            ctx.cpu.seg_bases.tpidrurw = rt_val;
                            if ctx.isa.registers.by_name("TPIDRURW").is_some() {
                                let _res = ctx.cpu.set_reg(ctx.isa, "TPIDRURW", u128::from(rt_val));
                            }
                            return Ok(Some(UserOpOutcome::Continue(None)));
                        }
                        3 => {
                            ctx.fidelity.record(name, ExecutionFidelity::Behavioral);
                            ctx.cpu.seg_bases.tpidruro = rt_val;
                            if ctx.isa.registers.by_name("TPIDRURO").is_some() {
                                let _res = ctx.cpu.set_reg(ctx.isa, "TPIDRURO", u128::from(rt_val));
                            }
                            return Ok(Some(UserOpOutcome::Continue(None)));
                        }
                        _ => {}
                    }
                }
            }
            Ok(None)
        }

        "aarch64_fp_exec" => crate::overlay_a64_fp::try_handle_a64_fp_userop(args, out_len, ctx),
        "riscv_fp_exec" => crate::overlay_riscv_fp::try_handle_riscv_fp_userop(args, out_len, ctx),
        "riscv_rvv_exec" => crate::overlay_rvv::try_handle_rvv_userop(args, out_len, ctx),
        _ => {
            if let Some(out) = a64_neon_int::try_handle_a64_neon_int(name, args, out_len, ctx)? {
                Ok(Some(out))
            } else if let Some(out) =
                crate::overlay_a64_fp::try_handle_neon_fp_userop(name, args, out_len, ctx)?
            {
                Ok(Some(out))
            } else {
                crate::overlay_avx::try_handle_x86_avx_userop(name, args, out_len, ctx)
            }
        }
    }
}

/// SLEIGH `ia.sinc` emits 3-arg `pshuflw(dst, src, imm8)`; also tolerate 2-arg `(src, imm8)`.
fn x86_shuffle_args(args: &[Value], out_len: u8) -> (Value, u8) {
    if args.len() >= 3 {
        (args[1], args[2].as_u64() as u8)
    } else {
        (
            args.first().copied().unwrap_or(Value::zero(out_len)),
            args.get(1).map_or(0, |v| v.as_u64() as u8),
        )
    }
}

fn eval_pshuf_words(src: Value, imm: u8, high: bool, out_len: u8) -> Value {
    let mut s = [0u8; 16];
    let n = src.len().min(16);
    s[..n].copy_from_slice(&src.as_le_bytes()[..n]);
    let mut d = s;
    let base = if high { 8 } else { 0 };
    for i in 0..4usize {
        let sel = ((imm >> (i * 2)) & 0x3) as usize;
        let so = base + sel * 2;
        let doff = base + i * 2;
        d[doff] = s[so];
        d[doff + 1] = s[so + 1];
    }
    let mut out = Value::zero(out_len);
    let on = usize::from(out_len).min(16);
    out.as_le_bytes_mut()[..on].copy_from_slice(&d[..on]);
    out
}

fn eval_pshufd(src: Value, imm: u8, out_len: u8) -> Value {
    let mut s = [0u8; 16];
    let n = src.len().min(16);
    s[..n].copy_from_slice(&src.as_le_bytes()[..n]);
    let mut d = [0u8; 16];
    for i in 0..4usize {
        let sel = ((imm >> (i * 2)) & 0x3) as usize;
        d[i * 4..i * 4 + 4].copy_from_slice(&s[sel * 4..sel * 4 + 4]);
    }
    let mut out = Value::zero(out_len);
    let on = usize::from(out_len).min(16);
    out.as_le_bytes_mut()[..on].copy_from_slice(&d[..on]);
    out
}

fn punpck(
    name: &str,
    args: &[Value],
    elem: usize,
    high: bool,
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> UserOpOutcome {
    ctx.fidelity.record(name, ExecutionFidelity::Architectural);
    let a = args.first().copied().unwrap_or(Value::zero(out_len));
    let b = args.get(1).copied().unwrap_or(Value::zero(out_len));
    let total = usize::from(out_len).min(64);
    let half = total / 2;
    let src_off = if high { half } else { 0 };
    let pairs = half / elem;
    let mut out = Value::zero(out_len);
    let ab = a.as_le_bytes();
    let bb = b.as_le_bytes();
    let ob = out.as_le_bytes_mut();
    for i in 0..pairs {
        let s = src_off + i * elem;
        let d0 = i * 2 * elem;
        let d1 = d0 + elem;
        if s + elem <= ab.len() && d0 + elem <= ob.len() {
            ob[d0..d0 + elem].copy_from_slice(&ab[s..s + elem]);
        }
        if s + elem <= bb.len() && d1 + elem <= ob.len() {
            ob[d1..d1 + elem].copy_from_slice(&bb[s..s + elem]);
        }
    }
    UserOpOutcome::Continue(Some(out))
}

fn pcmpeq(
    name: &str,
    args: &[Value],
    elem: usize,
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> UserOpOutcome {
    ctx.fidelity.record(name, ExecutionFidelity::Architectural);
    let a = args.first().copied().unwrap_or(Value::zero(out_len));
    let b = args.get(1).copied().unwrap_or(Value::zero(out_len));
    UserOpOutcome::Continue(Some(eval_lane_eq(a, b, elem, out_len)))
}

fn eval_lane_eq(a: Value, b: Value, elem: usize, out_len: u8) -> Value {
    let elem = elem.clamp(1, 16);
    let total = usize::from(out_len).min(64);
    let lanes = total / elem;
    let mut out = Value::zero(out_len);
    let ab = a.as_le_bytes();
    let bb = b.as_le_bytes();
    let ob = out.as_le_bytes_mut();
    for i in 0..lanes {
        let o = i * elem;
        let eq = read_lane_u64(ab, o, elem) == read_lane_u64(bb, o, elem);
        let fill = if eq { 0xff } else { 0x00 };
        ob[o..o + elem].fill(fill);
    }
    out
}

#[derive(Clone, Copy)]
enum ShiftOp {
    Shl,
    Lshr,
    Ashr,
}

fn pshift(
    name: &str,
    args: &[Value],
    elem: usize,
    op: ShiftOp,
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> UserOpOutcome {
    ctx.fidelity.record(name, ExecutionFidelity::Architectural);
    let src = args.first().copied().unwrap_or(Value::zero(out_len));
    let count = args.get(1).map_or(0u64, Value::as_u64);
    let total = usize::from(out_len).min(64);
    let lanes = total / elem;
    let bits = (elem * 8) as u64;
    let mask = if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let sign_bit = 1u64 << (bits - 1);
    let mut out = Value::zero(out_len);
    let sb = src.as_le_bytes();
    let ob = out.as_le_bytes_mut();
    for i in 0..lanes {
        let v = read_lane_u64(sb, i * elem, elem) & mask;
        let r = if count >= bits {
            match op {
                ShiftOp::Shl | ShiftOp::Lshr => 0,
                ShiftOp::Ashr => {
                    if (v & sign_bit) != 0 {
                        mask
                    } else {
                        0
                    }
                }
            }
        } else {
            let sh = count as u32;
            match op {
                ShiftOp::Shl => (v << sh) & mask,
                ShiftOp::Lshr => v >> sh,
                ShiftOp::Ashr => {
                    let shift_pad = 64 - (bits as u32);
                    (((v << shift_pad) as i64) >> (shift_pad + sh)) as u64 & mask
                }
            }
        };
        write_lane_u64(ob, i * elem, elem, r);
    }
    UserOpOutcome::Continue(Some(out))
}

fn pbyte_shift(
    name: &str,
    args: &[Value],
    left: bool,
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> UserOpOutcome {
    ctx.fidelity.record(name, ExecutionFidelity::Architectural);
    let src = args.first().copied().unwrap_or(Value::zero(out_len));
    let count = args.get(1).map_or(0u64, Value::as_u64) as usize;
    let total = usize::from(out_len).min(16);
    let mut out = Value::zero(out_len);
    if count < total {
        let sb = src.as_le_bytes();
        let ob = out.as_le_bytes_mut();
        let n = (total - count).min(sb.len());
        if left {
            ob[count..count + n].copy_from_slice(&sb[..n]);
        } else if count < sb.len() {
            let avail = (sb.len() - count).min(n);
            ob[..avail].copy_from_slice(&sb[count..count + avail]);
        }
    }
    UserOpOutcome::Continue(Some(out))
}

fn pshufb(name: &str, args: &[Value], out_len: u8, ctx: &mut UserOpContext<'_>) -> UserOpOutcome {
    ctx.fidelity.record(name, ExecutionFidelity::Architectural);
    let src = args.first().copied().unwrap_or(Value::zero(out_len));
    let ctl = args.get(1).copied().unwrap_or(Value::zero(out_len));
    let total = usize::from(out_len).min(16);
    let idx_mask = total.saturating_sub(1);
    let mut out = Value::zero(out_len);
    let sb = src.as_le_bytes();
    let cb = ctl.as_le_bytes();
    let ob = out.as_le_bytes_mut();
    for i in 0..total.min(cb.len()) {
        let c = cb[i];
        ob[i] = if (c & 0x80) != 0 {
            0
        } else {
            let si = usize::from(c) & idx_mask;
            sb.get(si).copied().unwrap_or(0)
        };
    }
    UserOpOutcome::Continue(Some(out))
}

#[derive(Clone, Copy)]
enum PairOp {
    Umax,
    Umin,
    Smax,
    Smin,
    Add,
}

fn neon_pairwise(
    name: &str,
    args: &[Value],
    op: PairOp,
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> UserOpOutcome {
    ctx.fidelity.record(name, ExecutionFidelity::Architectural);
    let rn = args.first().copied().unwrap_or(Value::zero(out_len));
    let rm = args.get(1).copied().unwrap_or(Value::zero(out_len));
    let elem = args
        .get(2)
        .map_or(1usize, |v| (v.as_u64() as usize).clamp(1, 8));
    let total = usize::from(out_len).min(16);
    let lanes = total / elem;
    let mut concat = [0u8; 32];
    let rnb = rn.as_le_bytes();
    let rmb = rm.as_le_bytes();
    let n0 = rnb.len().min(total);
    let n1 = rmb.len().min(total);
    concat[..n0].copy_from_slice(&rnb[..n0]);
    concat[total..total + n1].copy_from_slice(&rmb[..n1]);
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..lanes {
        let x = read_lane_u64(&concat, i * 2 * elem, elem);
        let y = read_lane_u64(&concat, (i * 2 + 1) * elem, elem);
        let r = match op {
            PairOp::Umax => x.max(y),
            PairOp::Umin => x.min(y),
            PairOp::Smax => {
                let sz = elem as u32;
                let sx = crate::value::sign_extend_u64(x, sz);
                let sy = crate::value::sign_extend_u64(y, sz);
                sx.max(sy) as u64
            }
            PairOp::Smin => {
                let sz = elem as u32;
                let sx = crate::value::sign_extend_u64(x, sz);
                let sy = crate::value::sign_extend_u64(y, sz);
                sx.min(sy) as u64
            }
            PairOp::Add => x.wrapping_add(y),
        };
        write_lane_u64(ob, i * elem, elem, r);
    }
    UserOpOutcome::Continue(Some(out))
}

fn neon_reduce(
    name: &str,
    args: &[Value],
    is_max: bool,
    is_signed: bool,
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> UserOpOutcome {
    ctx.fidelity.record(name, ExecutionFidelity::Architectural);
    let rn = args.first().copied().unwrap_or(Value::zero(out_len));
    let elem = args
        .get(1)
        .map_or(usize::from(out_len), |v| v.as_u64() as usize)
        .clamp(1, 8);
    let lanes = (rn.len() / elem).max(1);
    let sz = elem as u32;
    let rnb = rn.as_le_bytes();
    let mut acc = read_lane_u64(rnb, 0, elem);
    for i in 1..lanes {
        let v = read_lane_u64(rnb, i * elem, elem);
        acc = if is_signed {
            let sa = crate::value::sign_extend_u64(acc, sz);
            let sv = crate::value::sign_extend_u64(v, sz);
            if is_max {
                sa.max(sv) as u64
            } else {
                sa.min(sv) as u64
            }
        } else if is_max {
            acc.max(v)
        } else {
            acc.min(v)
        };
    }
    UserOpOutcome::Continue(Some(Value::from_u64(acc, out_len)))
}

fn neon_lanewise(
    name: &str,
    args: &[Value],
    is_max: bool,
    is_signed: bool,
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> UserOpOutcome {
    ctx.fidelity.record(name, ExecutionFidelity::Architectural);
    let rn = args.first().copied().unwrap_or(Value::zero(out_len));
    let rm = args.get(1).copied().unwrap_or(Value::zero(out_len));
    let elem = args
        .get(2)
        .map_or(1usize, |v| v.as_u64() as usize)
        .clamp(1, 8);
    let total = usize::from(out_len).min(16);
    let lanes = total / elem;
    let sz = elem as u32;
    let mut out = Value::zero(out_len);
    let rnb = rn.as_le_bytes();
    let rmb = rm.as_le_bytes();
    let ob = out.as_le_bytes_mut();
    for i in 0..lanes {
        let x = read_lane_u64(rnb, i * elem, elem);
        let y = read_lane_u64(rmb, i * elem, elem);
        let r = if is_signed {
            let sx = crate::value::sign_extend_u64(x, sz);
            let sy = crate::value::sign_extend_u64(y, sz);
            if is_max {
                sx.max(sy) as u64
            } else {
                sx.min(sy) as u64
            }
        } else if is_max {
            x.max(y)
        } else {
            x.min(y)
        };
        write_lane_u64(ob, i * elem, elem, r);
    }
    UserOpOutcome::Continue(Some(out))
}

fn neon_rev(
    name: &str,
    args: &[Value],
    container: usize,
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> UserOpOutcome {
    ctx.fidelity.record(name, ExecutionFidelity::Architectural);
    let rn = args.first().copied().unwrap_or(Value::zero(out_len));
    let elem = args
        .get(1)
        .map_or(1usize, |v| v.as_u64() as usize)
        .clamp(1, container);
    let total = usize::from(out_len).min(16);
    let mut out = Value::zero(out_len);
    let rnb = rn.as_le_bytes();
    let ob = out.as_le_bytes_mut();
    let mut base = 0usize;
    while base + container <= total {
        let count = container / elem;
        for i in 0..count {
            let src_off = base + i * elem;
            let dst_off = base + (count - 1 - i) * elem;
            if src_off + elem <= rnb.len() {
                ob[dst_off..dst_off + elem].copy_from_slice(&rnb[src_off..src_off + elem]);
            }
        }
        base += container;
    }
    UserOpOutcome::Continue(Some(out))
}

fn neon_addlv(
    name: &str,
    args: &[Value],
    is_signed: bool,
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> UserOpOutcome {
    ctx.fidelity.record(name, ExecutionFidelity::Architectural);
    let rn = args.first().copied().unwrap_or(Value::zero(out_len));
    let elem = args
        .get(1)
        .map_or(1usize, |v| v.as_u64() as usize)
        .clamp(1, 8);
    let lanes = (rn.len() / elem).max(1);
    let sz = elem as u32;
    let rnb = rn.as_le_bytes();
    let mut sum = 0i128;
    for i in 0..lanes {
        let v = read_lane_u64(rnb, i * elem, elem);
        if is_signed {
            sum += i128::from(crate::value::sign_extend_u64(v, sz));
        } else {
            sum += i128::from(v);
        }
    }
    UserOpOutcome::Continue(Some(Value::from_i128(sum, out_len)))
}

fn neon_shift_insert(
    name: &str,
    args: &[Value],
    is_right: bool,
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> UserOpOutcome {
    ctx.fidelity.record(name, ExecutionFidelity::Architectural);
    let rd = args.first().copied().unwrap_or(Value::zero(out_len));
    let rn = args.get(1).copied().unwrap_or(Value::zero(out_len));
    let shift = args.get(2).map_or(0u32, |v| v.as_u64() as u32);
    let total = usize::from(out_len).min(16);
    let elem = args
        .get(3)
        .map_or(total.min(8), |v| v.as_u64() as usize)
        .clamp(1, 8);
    let bits = (elem * 8) as u32;
    let lane_mask = if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let lanes = (total / elem).max(1);
    let mut out = Value::zero(out_len);
    let rdb = rd.as_le_bytes();
    let rnb = rn.as_le_bytes();
    let ob = out.as_le_bytes_mut();
    for i in 0..lanes {
        let d = read_lane_u64(rdb, i * elem, elem) & lane_mask;
        let n = read_lane_u64(rnb, i * elem, elem) & lane_mask;
        let r = if shift >= bits {
            d
        } else if is_right {
            let keep_hi = if shift == 0 {
                0
            } else {
                lane_mask & !((1u64 << (bits - shift)) - 1)
            };
            (d & keep_hi) | ((n >> shift) & !keep_hi)
        } else {
            let keep_lo = if shift == 0 { 0 } else { (1u64 << shift) - 1 };
            (d & keep_lo) | ((n << shift) & lane_mask & !keep_lo)
        };
        write_lane_u64(ob, i * elem, elem, r);
    }
    UserOpOutcome::Continue(Some(out))
}

fn neon_tbl(name: &str, args: &[Value], out_len: u8, ctx: &mut UserOpContext<'_>) -> UserOpOutcome {
    ctx.fidelity.record(name, ExecutionFidelity::Architectural);
    if args.len() < 3 {
        return UserOpOutcome::Continue(Some(Value::zero(out_len)));
    }
    let fallback = args[0].as_le_bytes();
    let indices = args[args.len() - 1].as_le_bytes();
    let mut table = [0u8; 64];
    let mut tlen = 0usize;
    for reg in &args[1..args.len() - 1] {
        let rb = reg.as_le_bytes();
        let n = rb.len().min(table.len().saturating_sub(tlen));
        table[tlen..tlen + n].copy_from_slice(&rb[..n]);
        tlen += n;
    }
    let total = usize::from(out_len).min(16);
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for (i, slot) in ob.iter_mut().enumerate().take(total) {
        let idx = usize::from(indices.get(i).copied().unwrap_or(u8::MAX));
        *slot = if idx < tlen {
            table[idx]
        } else {
            fallback.get(i).copied().unwrap_or(0)
        };
    }
    UserOpOutcome::Continue(Some(out))
}

fn arm_int_to_float(
    name: &str,
    args: &[Value],
    is_signed: bool,
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> UserOpOutcome {
    ctx.fidelity.record(name, ExecutionFidelity::Architectural);
    let src = args.first().copied().unwrap_or(Value::zero(4));
    let raw = if is_signed {
        crate::value::sign_extend_u64(src.as_u64(), src.len().min(8) as u32) as i128
    } else {
        u128::from(src.as_u64()) as i128
    };
    let bits: u64 = match out_len {
        4 => u64::from((raw as f32).to_bits()),
        8 => (raw as f64).to_bits(),
        _ => 0,
    };
    UserOpOutcome::Continue(Some(Value::from_u64(bits, out_len)))
}

fn eval_neon_shrn(src: Value, shift: u32, out_elem: usize, out_len: u8) -> Value {
    let out_elem = out_elem.clamp(1, 4);
    let in_elem = out_elem * 2;
    let lanes = (usize::from(out_len) / out_elem).min(src.len() / in_elem);
    let mut out = Value::zero(out_len);
    let sb = src.as_le_bytes();
    let ob = out.as_le_bytes_mut();
    for i in 0..lanes {
        let v = read_lane_u64(sb, i * in_elem, in_elem);
        let shifted = if shift >= 64 { 0 } else { v >> shift };
        write_lane_u64(ob, i * out_elem, out_elem, shifted);
    }
    out
}

fn sign_extend_val(v: Value) -> i128 {
    let n = v.len().min(16);
    let mut buf = [0u8; 16];
    let sb = v.as_le_bytes();
    buf[..n].copy_from_slice(&sb[..n]);
    if n > 0 && n < 16 && (sb[n - 1] & 0x80) != 0 {
        buf[n..].fill(0xff);
    }
    i128::from_le_bytes(buf)
}

fn read_lane_u64(buf: &[u8], off: usize, elem: usize) -> u64 {
    let mut tmp = [0u8; 8];
    let n = elem.min(8);
    if off < buf.len() {
        let avail = (buf.len() - off).min(n);
        tmp[..avail].copy_from_slice(&buf[off..off + avail]);
    }
    u64::from_le_bytes(tmp)
}

fn write_lane_u64(buf: &mut [u8], off: usize, elem: usize, val: u64) {
    let raw = val.to_le_bytes();
    let n = elem.min(8);
    if off + n <= buf.len() {
        buf[off..off + n].copy_from_slice(&raw[..n]);
    }
}

/// ARM SLEIGH passes `CRn`/`CRm` as register varnodes `cr0..cr15` rather than integer constants.
/// Resolve the register index `0..=15` from `vn` when it lives in register space; otherwise
/// fall back to the evaluated integer value (for synthetic callers/tests).
fn resolve_arm_cr(isa: &IsaInfo, vn: Option<Varnode>, val: Value) -> u64 {
    if let Some(vn) = vn
        && vn.space == isa.register_space
    {
        for idx in 0..16u64 {
            let name = format!("cr{idx}");
            if isa.registers.varnode_by_name(&name) == Some(vn) {
                return idx;
            }
        }
    }
    val.as_u64()
}

/// SLEIGH emits 2-arg `movmskpd(dst, src)` / `movmskps(dst, src)`; also tolerate 1-arg `(src,)`.
fn movmsk_fp(
    name: &str,
    args: &[Value],
    elem: usize,
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> UserOpOutcome {
    ctx.fidelity.record(name, ExecutionFidelity::Architectural);
    let src = args
        .get(1)
        .or_else(|| args.first())
        .copied()
        .unwrap_or(Value::zero(16));
    let bytes = src.as_le_bytes();
    let lanes = (bytes.len() / elem).min(64);
    let mut mask = 0u64;
    for i in 0..lanes {
        if (bytes[i * elem + elem - 1] & 0x80) != 0 {
            mask |= 1u64 << i;
        }
    }
    UserOpOutcome::Continue(Some(Value::from_u64(mask, out_len)))
}

/// Signed 16-bit multiply-and-add adjacent pairs into 32-bit lanes (`PMADDWD`, 64- or 128-bit).
fn eval_pmaddwd(
    name: &str,
    args: &[Value],
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> UserOpOutcome {
    ctx.fidelity.record(name, ExecutionFidelity::Architectural);
    let lhs = args.first().copied().unwrap_or(Value::zero(out_len));
    let rhs = args.get(1).copied().unwrap_or(Value::zero(out_len));
    let lb = lhs.as_le_bytes();
    let rb = rhs.as_le_bytes();
    let total = usize::from(out_len).min(lb.len()).min(rb.len());
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    let pairs = total / 4;
    for k in 0..pairs {
        let base = k * 4;
        let a0 = i32::from(i16::from_le_bytes([lb[base], lb[base + 1]]));
        let b0 = i32::from(i16::from_le_bytes([rb[base], rb[base + 1]]));
        let a1 = i32::from(i16::from_le_bytes([lb[base + 2], lb[base + 3]]));
        let b1 = i32::from(i16::from_le_bytes([rb[base + 2], rb[base + 3]]));
        let sum = (a0 * b0).wrapping_add(a1 * b1);
        ob[base..base + 4].copy_from_slice(&sum.to_le_bytes());
    }
    UserOpOutcome::Continue(Some(out))
}

/// High 16 bits of signed 16x16->32 multiply per lane (`PMULHW`, 64- or 128-bit).
fn eval_pmulhw(
    name: &str,
    args: &[Value],
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> UserOpOutcome {
    ctx.fidelity.record(name, ExecutionFidelity::Architectural);
    let lhs = args.first().copied().unwrap_or(Value::zero(out_len));
    let rhs = args.get(1).copied().unwrap_or(Value::zero(out_len));
    let lb = lhs.as_le_bytes();
    let rb = rhs.as_le_bytes();
    let total = usize::from(out_len).min(lb.len()).min(rb.len());
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for k in 0..(total / 2) {
        let base = k * 2;
        let a = i32::from(i16::from_le_bytes([lb[base], lb[base + 1]]));
        let b = i32::from(i16::from_le_bytes([rb[base], rb[base + 1]]));
        let hi = ((a * b) >> 16) as i16;
        ob[base..base + 2].copy_from_slice(&hi.to_le_bytes());
    }
    UserOpOutcome::Continue(Some(out))
}

/// Pack signed integers with signed saturation (`PACKSSWB`: `in_elem=2`, `PACKSSDW`: `in_elem=4`).
fn eval_packss(
    name: &str,
    args: &[Value],
    in_elem: usize,
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> UserOpOutcome {
    ctx.fidelity.record(name, ExecutionFidelity::Architectural);
    let lhs = args.first().copied().unwrap_or(Value::zero(out_len));
    let rhs = args.get(1).copied().unwrap_or(Value::zero(out_len));
    let total = usize::from(out_len);
    let half = total / 2;
    let out_elem = in_elem / 2;
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    let pack_half = |src_bytes: &[u8], dst_bytes: &mut [u8]| {
        let lanes = (src_bytes.len() / in_elem).min(dst_bytes.len() / out_elem);
        for i in 0..lanes {
            let so = i * in_elem;
            let doff = i * out_elem;
            if in_elem == 2 {
                let v = i16::from_le_bytes([src_bytes[so], src_bytes[so + 1]]);
                dst_bytes[doff] = v.clamp(i16::from(i8::MIN), i16::from(i8::MAX)) as i8 as u8;
            } else {
                let v = i32::from_le_bytes([
                    src_bytes[so],
                    src_bytes[so + 1],
                    src_bytes[so + 2],
                    src_bytes[so + 3],
                ]);
                let sat = v.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
                dst_bytes[doff..doff + 2].copy_from_slice(&sat.to_le_bytes());
            }
        }
    };
    pack_half(lhs.as_le_bytes(), &mut ob[..half]);
    pack_half(rhs.as_le_bytes(), &mut ob[half..total]);
    UserOpOutcome::Continue(Some(out))
}

/// ARMv8-A AdvSIMD `USHL`/`SSHL` per-lane variable shift by signed low-byte count.
fn neon_vshl(
    name: &str,
    args: &[Value],
    signed: bool,
    out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> UserOpOutcome {
    ctx.fidelity.record(name, ExecutionFidelity::Architectural);
    let rn = args.first().copied().unwrap_or(Value::zero(out_len));
    let rm = args.get(1).copied().unwrap_or(Value::zero(out_len));
    let elem = args
        .get(2)
        .map_or(usize::from(out_len), |v| v.as_u64() as usize)
        .clamp(1, 8);
    let total = usize::from(out_len).min(rn.len()).min(rm.len());
    let lanes = total / elem;
    let bits = (elem * 8) as u32;
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let rnb = rn.as_le_bytes();
    let rmb = rm.as_le_bytes();
    let mut out = Value::zero(out_len);
    let ob = out.as_le_bytes_mut();
    for i in 0..lanes {
        let off = i * elem;
        let val = read_lane_u64(rnb, off, elem) & mask;
        let shift = i32::from(rmb[off] as i8);
        let res = if shift >= 0 {
            let s = shift as u32;
            if s >= bits { 0 } else { (val << s) & mask }
        } else {
            let r = (-shift) as u32;
            if signed {
                let sign_bit = 1u64 << (bits - 1);
                let sval = if (val & sign_bit) != 0 {
                    (val | !mask) as i64
                } else {
                    val as i64
                };
                if r >= bits {
                    if sval < 0 { mask } else { 0 }
                } else {
                    ((sval >> r) as u64) & mask
                }
            } else if r >= bits {
                0
            } else {
                val >> r
            }
        };
        write_lane_u64(ob, off, elem, res);
    }
    UserOpOutcome::Continue(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mem::SoftMmu;
    use crate::overlay_handlers::FidelityTracker;
    use crate::state::CpuState;
    use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness};
    use gndli_sleigh::{ContextState, RegisterMap, SpaceDef};

    fn test_isa() -> IsaInfo {
        IsaInfo {
            language_id: "test:LE:64:default".to_string(),
            arch: ArchId::X86_64,
            endian: Endianness::Little,
            addr_bits: 64,
            spaces: vec![SpaceDef {
                id: AddressSpaceId(0),
                name: "ram".to_string(),
                kind: AddressSpaceKind::Ram,
                addr_bytes: 8,
                wordsize: 1,
                is_default: true,
                big_endian: false,
            }],
            default_space: AddressSpaceId(0),
            const_space: AddressSpaceId(1),
            register_space: AddressSpaceId(2),
            unique_space: AddressSpaceId(3),
            registers: RegisterMap::new(AddressSpaceId(2), Vec::new()),
            program_counter: None,
            stack_pointer: None,
            context_fields: Vec::new(),
            default_context: ContextState::default(),
            noflow_mask: ContextState::default(),
            user_ops: Vec::new(),
            max_inst_len: 16,
            unique_base: 0,
            unique_mask: 0,
        }
    }

    fn call(name: &str, args: &[Value], out_len: u8) -> u128 {
        let isa = test_isa();
        let mut cpu = CpuState::new(&isa);
        let mut mmu = SoftMmu::new();
        let mut fid = FidelityTracker::default();
        let mut ctx = UserOpContext {
            cpu: &mut cpu,
            mmu: &mut mmu,
            isa: &isa,
            addr: Address::new(AddressSpaceId(0), 0),
            next_addr: Address::new(AddressSpaceId(0), 4),
            arg_varnodes: &[],
            syscalls: None,
            fidelity: &mut fid,
            nondet: None,
        };
        match try_handle_arch_userop(name, args, out_len, &mut ctx).expect("userop ok") {
            Some(UserOpOutcome::Continue(Some(v))) => v.as_u128(),
            other => panic!("{name}: unexpected outcome {other:?}"),
        }
    }

    #[test]
    fn sse2_movmsk_pack_pmadd_pmulhw_and_neon_vshl() {
        let xmm = Value::from_u128(0x8000_0000_0000_0000_8000_0000_0000_0000, 16);
        assert_eq!(call("movmskpd", &[Value::zero(4), xmm], 4), 0b11);
        assert_eq!(call("movmskps", &[Value::zero(4), xmm], 4), 0b1010);

        let a = Value::from_u128(0x0002_0002_0002_0002_0002_0002_0002_0002, 16);
        let b = Value::from_u128(0x0002_0003_0004_0005_0006_0007_0008_0009, 16);
        assert_eq!(
            call("pmaddwd", &[a, b], 16),
            0x0000_000a_0000_0012_0000_001a_0000_0022
        );

        let pa = Value::from_u128(0x0000_0004_0000_0003_0000_0002_0000_0001, 16);
        let pb = Value::from_u128(0xfff8_0000_0008_0000_ffff_fffa_ffff_fffb, 16);
        assert_eq!(
            call("packssdw", &[pa, pb], 16),
            0x8000_7fff_fffa_fffb_0004_0003_0002_0001
        );

        let ma = Value::from_u128(0x0000_4000_0000_0000_0000_0000_0000_8000, 16);
        let mb = Value::from_u128(0x0000_0008_0000_0000_0000_0000_0000_0002, 16);
        assert_eq!(
            call("pmulhw", &[ma, mb], 16),
            0x0000_0002_0000_0000_0000_0000_0000_ffff
        );

        let wb = Value::from_u128(0x0000_0000_0000_0000_0100_ff00_007f_ff80, 16);
        assert_eq!(
            call("packsswb", &[wb, Value::zero(16)], 16) & 0xffff_ffff,
            0x7f80_7f80
        );

        let rn = Value::from_u128(0x0000_0080_8000_0000_0000_0001_0000_0004, 16);
        let rm = Value::from_u128(0x0000_0001_0000_00fc_0000_0020_0000_00fe, 16);
        assert_eq!(
            call("NEON_ushl", &[rn, rm, Value::from_u64(4, 1)], 16),
            0x0000_0100_0800_0000_0000_0000_0000_0001
        );
        assert_eq!(
            call("NEON_sshl", &[rn, rm, Value::from_u64(4, 1)], 16),
            0x0000_0100_f800_0000_0000_0000_0000_0001
        );
        // Scalar 2-arg form defaults elem = out_len (8).
        assert_eq!(
            call(
                "NEON_ushl",
                &[Value::from_u64(0x10, 8), Value::from_u64(3, 8)],
                8
            ),
            0x80
        );
    }
}
