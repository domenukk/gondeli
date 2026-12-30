// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pre-JIT lowering of x86/x86-64 SSE/SSE4.1/AVX/AVX2 floating-point `CallOther` instructions
//! (`round*`/`vround*`, `min*`/`max*`/`vmin*`/`vmax*`, `cmp*`/`vcmp*`, `div*`/`vdiv*`,
//! `sqrt*`/`vsqrt*`, `vsub*`, `vcvt*`) into Tier-2 [`OptOp::Float`], [`OptOp::FloatExt`], and
//! [`OptOp::VecFloat`] sequences.

use gndli_core::Varnode;
use gndli_sleigh::{IsaInfo, PcodeInst, PcodeOp};

use crate::pcode_opt::{
    FloatExtKind, FpArchFlavor, FpMinMaxStyle, FpPrecision, FpRoundMode, OptDest, OptOp,
    OptOperand, UniqueComponent, VecFloatKind, VecFpShape, map_dest, map_operand,
};

use super::fp_callother::{alloc_vec_unique, emit_zero_vec_tail, map_vec_loc};
use super::is_const_space;
use super::simd_callother::{alloc_u, alloc_u64, alu1, slice_vn};
use super::x86_fp_lower::{
    emit_copy_xmm_upper, full_vec_reg_size, gpr32_upper_offset, is_vec_reg_vn, lower_x86_prefix,
};

fn parse_round_imm(imm: u8) -> (FpRoundMode, bool) {
    let mode = if (imm & 0x04) != 0 {
        // Active MXCSR rounding mode is guaranteed `RNE` whenever JIT float lowering is active.
        FpRoundMode::NearestEven
    } else {
        match imm & 0x03 {
            1 => FpRoundMode::Floor,
            2 => FpRoundMode::Ceil,
            3 => FpRoundMode::Trunc,
            _ => FpRoundMode::NearestEven,
        }
    };
    (mode, (imm & 0x08) == 0)
}

pub(super) fn try_lower_x86_fp_callother_inst(
    raw_ops: &[PcodeInst],
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    addr_mask: u64,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    // Pattern: [prefix...], CallOther(name, args...) -> co_out, [optional IntZExt(co_out -> ZMM_dst)]
    let (co_idx, zmm_dst) = match raw_ops.last() {
        Some(z) if z.op == PcodeOp::IntZExt && raw_ops.len() >= 2 => {
            let co = &raw_ops[raw_ops.len() - 2];
            let zmm = z.output?;
            if co.op == PcodeOp::CallOther
                && z.inputs.first() == co.output.as_ref()
                && is_vec_reg_vn(isa, zmm)
            {
                (raw_ops.len() - 2, Some(zmm))
            } else {
                return None;
            }
        }
        Some(co) if co.op == PcodeOp::CallOther => (raw_ops.len() - 1, None),
        _ => return None,
    };
    let co = &raw_ops[co_idx];
    let co_out = co.output?;
    let uid = co.user_op.or_else(|| {
        co.inputs
            .first()
            .map(|v| gndli_sleigh::UserOpId(v.offset as u32))
    })?;
    let name = isa.user_op_name(uid)?;
    let is_avx = name.starts_with('v') && name.ends_with("_avx");
    let stem = if is_avx {
        &name[1..name.len() - 4]
    } else {
        name
    };
    let args = &co.inputs[1..];
    let dst_vn = zmm_dst.unwrap_or(co_out);
    let active_bytes = co_out.size;

    let co_ctx = X86CoCtx {
        prefix: &raw_ops[..co_idx],
        args,
        isa,
        comps,
        addr_mask,
    };

    // Handle `vcvt*` CallOthers first.
    if is_avx
        && matches!(
            name,
            "vcvtps2dq_avx"
                | "vcvtpd2dq_avx"
                | "vcvttps2dq_avx"
                | "vcvttpd2dq_avx"
                | "vcvtss2si_avx"
                | "vcvtsd2si_avx"
                | "vcvttss2si_avx"
                | "vcvttsd2si_avx"
                | "vcvtsd2ss_avx"
                | "vcvtss2sd_avx"
                | "vcvtsi2ss_avx"
                | "vcvtsi2sd_avx"
        )
    {
        return lower_x86_avx_cvt_callother(name, co_ctx, co_out, zmm_dst, min_regs, uniq_end);
    }

    let base_end = stem.len().checked_sub(2)?;
    let (prec, is_scalar) = match &stem[base_end..] {
        "ss" => (FpPrecision::F32, true),
        "sd" => (FpPrecision::F64, true),
        "ps" => (FpPrecision::F32, false),
        "pd" => (FpPrecision::F64, false),
        _ => return None,
    };
    let root = &stem[..base_end];
    let elem = u32::from(prec.bytes());

    let vex_zero_total = if is_avx {
        zmm_dst.map_or_else(|| full_vec_reg_size(isa), |z| z.size)
    } else {
        0
    };

    if is_scalar {
        return lower_x86_scalar_callother(
            ScalarCoSpec {
                root,
                is_avx,
                prec,
                dst_vn,
                active_bytes,
                vex_zero_total,
            },
            co_ctx,
            min_regs,
            uniq_end,
        );
    }

    if !matches!(active_bytes, 16 | 32) {
        return None;
    }
    let shape = if elem == 8 {
        VecFpShape::F64x2
    } else {
        VecFpShape::F32x4
    };
    let (kind, a_vn, b_vn) = match root {
        "add" if is_avx && args.len() >= 2 => (VecFloatKind::Add, args[0], Some(args[1])),
        "sub" if is_avx && args.len() >= 2 => (VecFloatKind::Sub, args[0], Some(args[1])),
        "mul" if is_avx && args.len() >= 2 => (VecFloatKind::Mul, args[0], Some(args[1])),
        "div" if args.len() >= 2 => (VecFloatKind::Div, args[0], Some(args[1])),
        "min" if args.len() >= 2 => (
            VecFloatKind::MinMax {
                is_max: false,
                style: FpMinMaxStyle::X86,
            },
            args[0],
            Some(args[1]),
        ),
        "max" if args.len() >= 2 => (
            VecFloatKind::MinMax {
                is_max: true,
                style: FpMinMaxStyle::X86,
            },
            args[0],
            Some(args[1]),
        ),
        "sqrt" if !args.is_empty() => {
            let src = if args.len() >= 2 { args[1] } else { args[0] };
            (VecFloatKind::Sqrt, src, None)
        }
        "round" if args.len() >= 2 => {
            let (src, imm_vn) = if args.len() >= 3 {
                (args[1], args[2])
            } else {
                (args[0], args[1])
            };
            if !is_const_space(isa, imm_vn) {
                return None;
            }
            let (mode, signal_inexact) = parse_round_imm(imm_vn.offset as u8);
            (
                VecFloatKind::Round {
                    mode,
                    signal_inexact,
                },
                src,
                None,
            )
        }
        "cmp" if args.len() >= 3 && is_const_space(isa, args[2]) => {
            let mask = if is_avx { 0x1fu8 } else { 0x07u8 };
            (
                VecFloatKind::Cmp {
                    predicate: (args[2].offset as u8) & mask,
                },
                args[0],
                Some(args[1]),
            )
        }
        _ => return None,
    };
    if a_vn.size < active_bytes || b_vn.is_some_and(|bv| bv.size < active_bytes) {
        return None;
    }
    let chunks = active_bytes / 16;
    Some((|| {
        let mut ops = Vec::with_capacity(co_idx + 8);
        lower_x86_prefix(
            &raw_ops[..co_idx],
            isa,
            comps,
            addr_mask,
            min_regs,
            uniq_end,
            &mut ops,
        )?;
        let mut tmps = Vec::with_capacity(chunks as usize);
        for ch in 0..chunks {
            let off = ch * 16;
            let a = map_vec_loc(a_vn, off, isa, comps, min_regs)?;
            let b = match b_vn {
                Some(bv) => Some(map_vec_loc(bv, off, isa, comps, min_regs)?),
                None => None,
            };
            let t = alloc_vec_unique(uniq_end)?;
            ops.push(OptOp::VecFloat {
                kind,
                shape,
                flavor: FpArchFlavor::X86,
                dst: t,
                a,
                b,
                c: None,
            });
            tmps.push(t);
        }
        for (ch, t) in tmps.into_iter().enumerate() {
            let d = map_vec_loc(dst_vn, (ch as u32) * 16, isa, comps, min_regs)?;
            ops.push(OptOp::VecFloat {
                kind: VecFloatKind::Copy,
                shape,
                flavor: FpArchFlavor::X86,
                dst: d,
                a: t,
                b: None,
                c: None,
            });
        }
        if vex_zero_total > active_bytes && dst_vn.space == isa.register_space {
            let dst_off = u32::try_from(dst_vn.offset).map_err(|_e| "avx dst off")?;
            emit_zero_vec_tail(
                &mut ops,
                dst_off,
                active_bytes,
                vex_zero_total,
                FpArchFlavor::X86,
                min_regs,
            )?;
        }
        Ok(ops)
    })())
}

#[derive(Clone, Copy)]
struct X86CoCtx<'a> {
    prefix: &'a [PcodeInst],
    args: &'a [Varnode],
    isa: &'a IsaInfo,
    comps: &'a [UniqueComponent],
    addr_mask: u64,
}

struct ScalarCoSpec<'a> {
    root: &'a str,
    is_avx: bool,
    prec: FpPrecision,
    dst_vn: Varnode,
    active_bytes: u32,
    vex_zero_total: u32,
}

fn lower_x86_scalar_callother(
    spec: ScalarCoSpec<'_>,
    ctx: X86CoCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let ScalarCoSpec {
        root,
        is_avx,
        prec,
        dst_vn,
        active_bytes,
        vex_zero_total,
    } = spec;
    let X86CoCtx {
        prefix,
        args,
        isa,
        comps,
        addr_mask,
    } = ctx;
    let elem = u32::from(prec.bytes());
    if dst_vn.space != isa.register_space || active_bytes < elem {
        return None;
    }
    let preserve_src1 =
        if active_bytes == 16 && !args.is_empty() && args[0].space == isa.register_space {
            Some(args[0].offset)
        } else {
            None
        };

    enum ScalarOp {
        Core(PcodeOp),
        Ext(FloatExtKind),
    }
    let (sop, a_vn, b_vn) = match root {
        "add" if is_avx && args.len() >= 2 => {
            (ScalarOp::Core(PcodeOp::FloatAdd), args[0], Some(args[1]))
        }
        "sub" if is_avx && args.len() >= 2 => {
            (ScalarOp::Core(PcodeOp::FloatSub), args[0], Some(args[1]))
        }
        "mul" if is_avx && args.len() >= 2 => {
            (ScalarOp::Core(PcodeOp::FloatMult), args[0], Some(args[1]))
        }
        "div" if args.len() >= 2 => (ScalarOp::Core(PcodeOp::FloatDiv), args[0], Some(args[1])),
        "sqrt" if args.len() >= 2 => (ScalarOp::Core(PcodeOp::FloatSqrt), args[1], None),
        "min" if args.len() >= 2 => (
            ScalarOp::Ext(FloatExtKind::MinMax {
                prec,
                is_max: false,
                style: FpMinMaxStyle::X86,
                flavor: FpArchFlavor::X86,
            }),
            args[0],
            Some(args[1]),
        ),
        "max" if args.len() >= 2 => (
            ScalarOp::Ext(FloatExtKind::MinMax {
                prec,
                is_max: true,
                style: FpMinMaxStyle::X86,
                flavor: FpArchFlavor::X86,
            }),
            args[0],
            Some(args[1]),
        ),
        "round" if args.len() >= 3 && is_const_space(isa, args[2]) => {
            let (mode, signal_inexact) = parse_round_imm(args[2].offset as u8);
            (
                ScalarOp::Ext(FloatExtKind::Round {
                    prec,
                    mode,
                    signal_inexact,
                    flavor: FpArchFlavor::X86,
                }),
                args[1],
                None,
            )
        }
        "cmp" if args.len() >= 3 && is_const_space(isa, args[2]) => {
            let mask = if is_avx { 0x1fu8 } else { 0x07u8 };
            (
                ScalarOp::Ext(FloatExtKind::Compare {
                    prec,
                    predicate: (args[2].offset as u8) & mask,
                    mask_out: true,
                    flavor: FpArchFlavor::X86,
                }),
                args[0],
                Some(args[1]),
            )
        }
        _ => return None,
    };

    Some((|| {
        let mut ops = Vec::with_capacity(prefix.len() + 8);
        lower_x86_prefix(prefix, isa, comps, addr_mask, min_regs, uniq_end, &mut ops)?;
        let a = map_operand(
            slice_vn(a_vn, isa, 0, elem).ok_or("x86 sc a")?,
            isa,
            comps,
            min_regs,
        )?;
        let b = match b_vn {
            Some(bv) => Some(map_operand(
                slice_vn(bv, isa, 0, elem).ok_or("x86 sc b")?,
                isa,
                comps,
                min_regs,
            )?),
            None => None,
        };
        let tmp = alloc_u(uniq_end, elem as u8)?;
        match sop {
            ScalarOp::Core(op) => ops.push(OptOp::Float {
                op,
                dst: tmp,
                lhs: a,
                rhs: b,
            }),
            ScalarOp::Ext(kind) => ops.push(OptOp::FloatExt {
                kind,
                dst: tmp,
                a,
                b,
                c: None,
            }),
        }
        let dst_lo = map_dest(
            Varnode {
                space: isa.register_space,
                offset: dst_vn.offset,
                size: elem,
            },
            isa,
            comps,
            min_regs,
        )?;
        ops.push(alu1(PcodeOp::Copy, dst_lo, tmp.as_operand()));
        if let Some(s1_off) = preserve_src1 {
            emit_copy_xmm_upper(&mut ops, dst_vn.offset, s1_off, elem, isa, comps, min_regs)?;
        }
        if vex_zero_total > active_bytes {
            let dst_off = u32::try_from(dst_vn.offset).map_err(|_e| "x86 sc zmm off")?;
            emit_zero_vec_tail(
                &mut ops,
                dst_off,
                active_bytes,
                vex_zero_total,
                FpArchFlavor::X86,
                min_regs,
            )?;
        }
        Ok(ops)
    })())
}

fn lower_x86_avx_cvt_callother(
    name: &str,
    ctx: X86CoCtx<'_>,
    co_out: Varnode,
    zmm_dst: Option<Varnode>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let X86CoCtx {
        prefix,
        args,
        isa,
        comps,
        addr_mask,
    } = ctx;
    let dst_vn = zmm_dst.unwrap_or(co_out);
    if dst_vn.space != isa.register_space {
        return None;
    }
    let vex_zero_total = zmm_dst.map_or_else(|| full_vec_reg_size(isa), |z| z.size);

    match name {
        "vcvtss2si_avx" | "vcvtsd2si_avx" | "vcvttss2si_avx" | "vcvttsd2si_avx" => {
            if args.is_empty() || !matches!(co_out.size, 4 | 8) {
                return None;
            }
            let src_vn = if args.len() >= 2 { args[1] } else { args[0] };
            let src_prec = if name.contains("sd") {
                FpPrecision::F64
            } else {
                FpPrecision::F32
            };
            let mode = if name.starts_with("vcvtt") {
                FpRoundMode::Trunc
            } else {
                FpRoundMode::NearestEven
            };
            let hi_gpr = gpr32_upper_offset(isa, co_out);
            Some((|| {
                let mut ops = Vec::with_capacity(prefix.len() + 4);
                lower_x86_prefix(prefix, isa, comps, addr_mask, min_regs, uniq_end, &mut ops)?;
                let a = map_operand(
                    slice_vn(src_vn, isa, 0, u32::from(src_prec.bytes())).ok_or("vcvt2si src")?,
                    isa,
                    comps,
                    min_regs,
                )?;
                let tmp = alloc_u(uniq_end, co_out.size as u8)?;
                ops.push(OptOp::FloatExt {
                    kind: FloatExtKind::FpToInt {
                        src_prec,
                        mode,
                        unsigned: false,
                        int_bits: (co_out.size * 8) as u8,
                        sext_32_to_64: false,
                        flavor: FpArchFlavor::X86,
                    },
                    dst: tmp,
                    a,
                    b: None,
                    c: None,
                });
                let dst = map_dest(co_out, isa, comps, min_regs)?;
                ops.push(alu1(PcodeOp::Copy, dst, tmp.as_operand()));
                if let Some(hi_off) = hi_gpr {
                    *min_regs = (*min_regs).max((hi_off as usize).saturating_add(4));
                    ops.push(alu1(
                        PcodeOp::Copy,
                        OptDest::Reg {
                            offset: hi_off,
                            size: 4,
                        },
                        OptOperand::Const { value: 0, size: 4 },
                    ));
                }
                Ok(ops)
            })())
        }
        "vcvtps2dq_avx" | "vcvtpd2dq_avx" | "vcvttps2dq_avx" | "vcvttpd2dq_avx" => {
            if args.is_empty() || !matches!(co_out.size, 16 | 32) {
                return None;
            }
            let src_vn = if args.len() >= 2 { args[1] } else { args[0] };
            let src_prec = if name.contains("pd") {
                FpPrecision::F64
            } else {
                FpPrecision::F32
            };
            let mode = if name.starts_with("vcvtt") {
                FpRoundMode::Trunc
            } else {
                FpRoundMode::NearestEven
            };
            let elem = u32::from(src_prec.bytes());
            let lanes = (src_vn.size / elem).min(co_out.size / 4);
            if lanes == 0 {
                return None;
            }
            Some((|| {
                let mut ops = Vec::with_capacity(prefix.len() + (lanes as usize) * 2 + 6);
                lower_x86_prefix(prefix, isa, comps, addr_mask, min_regs, uniq_end, &mut ops)?;
                let mut tmps = Vec::with_capacity(lanes as usize);
                for i in 0..lanes {
                    let a = map_operand(
                        slice_vn(src_vn, isa, i * elem, elem).ok_or("vcvt2dq src")?,
                        isa,
                        comps,
                        min_regs,
                    )?;
                    let t = alloc_u(uniq_end, 4)?;
                    ops.push(OptOp::FloatExt {
                        kind: FloatExtKind::FpToInt {
                            src_prec,
                            mode,
                            unsigned: false,
                            int_bits: 32,
                            sext_32_to_64: false,
                            flavor: FpArchFlavor::X86,
                        },
                        dst: t,
                        a,
                        b: None,
                        c: None,
                    });
                    tmps.push(t.as_operand());
                }
                for (i, t) in tmps.into_iter().enumerate() {
                    let d = map_dest(
                        Varnode {
                            space: isa.register_space,
                            offset: dst_vn.offset + (i as u64) * 4,
                            size: 4,
                        },
                        isa,
                        comps,
                        min_regs,
                    )?;
                    ops.push(alu1(PcodeOp::Copy, d, t));
                }
                let written = lanes * 4;
                if written < co_out.size && (co_out.size - written) == 8 {
                    let z = map_dest(
                        Varnode {
                            space: isa.register_space,
                            offset: dst_vn.offset + u64::from(written),
                            size: 8,
                        },
                        isa,
                        comps,
                        min_regs,
                    )?;
                    ops.push(alu1(
                        PcodeOp::Copy,
                        z,
                        OptOperand::Const { value: 0, size: 8 },
                    ));
                }
                if vex_zero_total > co_out.size {
                    let dst_off = u32::try_from(dst_vn.offset).map_err(|_e| "vcvt2dq off")?;
                    emit_zero_vec_tail(
                        &mut ops,
                        dst_off,
                        co_out.size,
                        vex_zero_total,
                        FpArchFlavor::X86,
                        min_regs,
                    )?;
                }
                Ok(ops)
            })())
        }
        "vcvtsd2ss_avx" | "vcvtss2sd_avx" | "vcvtsi2ss_avx" | "vcvtsi2sd_avx" => {
            if args.len() < 2 || co_out.size != 16 || args[0].space != isa.register_space {
                return None;
            }
            let dst_prec = if name.ends_with("sd_avx") {
                FpPrecision::F64
            } else {
                FpPrecision::F32
            };
            let dst_eb = u32::from(dst_prec.bytes());
            let is_si = name.starts_with("vcvtsi");
            let src_eb = if is_si {
                args[1].size
            } else if name.contains("sd2ss") {
                8
            } else {
                4
            };
            if !matches!(src_eb, 4 | 8) {
                return None;
            }
            Some((|| {
                let mut ops = Vec::with_capacity(prefix.len() + 8);
                lower_x86_prefix(prefix, isa, comps, addr_mask, min_regs, uniq_end, &mut ops)?;
                let a = map_operand(
                    slice_vn(args[1], isa, 0, src_eb).ok_or("vcvt sc src")?,
                    isa,
                    comps,
                    min_regs,
                )?;
                let tmp = if dst_eb == 8 {
                    alloc_u64(uniq_end)?
                } else {
                    alloc_u(uniq_end, 4)?
                };
                if is_si {
                    ops.push(OptOp::FloatExt {
                        kind: FloatExtKind::IntToFp {
                            dst_prec,
                            unsigned: false,
                            int_bits: (src_eb * 8) as u8,
                            flavor: FpArchFlavor::X86,
                        },
                        dst: tmp,
                        a,
                        b: None,
                        c: None,
                    });
                } else {
                    ops.push(OptOp::Float {
                        op: PcodeOp::FloatFloat2Float,
                        dst: tmp,
                        lhs: a,
                        rhs: None,
                    });
                }
                let dst_lo = map_dest(
                    Varnode {
                        space: isa.register_space,
                        offset: dst_vn.offset,
                        size: dst_eb,
                    },
                    isa,
                    comps,
                    min_regs,
                )?;
                ops.push(alu1(PcodeOp::Copy, dst_lo, tmp.as_operand()));
                emit_copy_xmm_upper(
                    &mut ops,
                    dst_vn.offset,
                    args[0].offset,
                    dst_eb,
                    isa,
                    comps,
                    min_regs,
                )?;
                if vex_zero_total > 16 {
                    let dst_off = u32::try_from(dst_vn.offset).map_err(|_e| "vcvt sc off")?;
                    emit_zero_vec_tail(
                        &mut ops,
                        dst_off,
                        16,
                        vex_zero_total,
                        FpArchFlavor::X86,
                        min_regs,
                    )?;
                }
                Ok(ops)
            })())
        }
        _ => None,
    }
}

/// Lowers legacy SSE scalar `MINSS`/`MINSD`/`MAXSS`/`MAXSD` (`FloatLess` + `CBranch` + `Copy`).
pub(super) fn try_lower_x86_sse_minmax_branch(
    mn: &str,
    raw_ops: &[PcodeInst],
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    addr_mask: u64,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let (is_max, prec) = match mn.to_ascii_uppercase().as_str() {
        "MINSS" => (false, FpPrecision::F32),
        "MINSD" => (false, FpPrecision::F64),
        "MAXSS" => (true, FpPrecision::F32),
        "MAXSD" => (true, FpPrecision::F64),
        _ => return None,
    };
    if raw_ops.len() < 3 {
        return None;
    }
    let idx = raw_ops.len() - 3;
    let flt = &raw_ops[idx];
    let cbr = &raw_ops[idx + 1];
    let cpy = &raw_ops[idx + 2];
    if flt.op != PcodeOp::FloatLess
        || cbr.op != PcodeOp::CBranch
        || cpy.op != PcodeOp::Copy
        || flt.inputs.len() < 2
    {
        return None;
    }
    let dst_vn = cpy.output?;
    let rhs_vn = *cpy.inputs.first()?;
    if dst_vn.size != u32::from(prec.bytes()) || rhs_vn.size != dst_vn.size {
        return None;
    }
    let ok = if is_max {
        flt.inputs[0] == rhs_vn && flt.inputs[1] == dst_vn
    } else {
        flt.inputs[0] == dst_vn && flt.inputs[1] == rhs_vn
    };
    if !ok {
        return None;
    }
    Some((|| {
        let mut ops = Vec::with_capacity(idx + 2);
        lower_x86_prefix(
            &raw_ops[..idx],
            isa,
            comps,
            addr_mask,
            min_regs,
            uniq_end,
            &mut ops,
        )?;
        let a = map_operand(dst_vn, isa, comps, min_regs)?;
        let b = map_operand(rhs_vn, isa, comps, min_regs)?;
        let d = map_dest(dst_vn, isa, comps, min_regs)?;
        ops.push(OptOp::FloatExt {
            kind: FloatExtKind::MinMax {
                prec,
                is_max,
                style: FpMinMaxStyle::X86,
                flavor: FpArchFlavor::X86,
            },
            dst: d,
            a,
            b: Some(b),
            c: None,
        });
        Ok(ops)
    })())
}
