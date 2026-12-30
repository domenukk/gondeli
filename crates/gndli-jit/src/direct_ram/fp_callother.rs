// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pre-JIT lowering of architectural AArch64 (`aarch64_fp_exec`), RISC-V64 (`riscv_fp_exec`), and
//! NEON packed FP instructions into Tier-2 [`OptOp::FloatExt`] and [`OptOp::VecFloat`] ops.
//!
//! Purely operates on [`DecodedInst`], [`PcodeInst`], and [`OptOp`] with zero `unsafe` code;
//! compiles identically on native and `wasm32`.

use gndli_core::{ArchId, Endianness, Varnode};
use gndli_sleigh::{DecodedInst, IsaInfo, PcodeInst, PcodeOp};

use crate::pcode_opt::{
    FloatExtKind, FpArchFlavor, FpMinMaxStyle, FpPrecision, FpRoundMode, LowerPolicy, OptDest,
    OptOp, OptOperand, UniqueComponent, VecFloatKind, VecFpShape, VecLoc, map_dest, map_operand,
};
use crate::pcode_passes::map_unique;

use super::is_const_space;
use super::rv_fp_callother::try_lower_rv64_fp_exec;
use super::simd_callother::{alloc_packed, alloc_u, alloc_u64, alu1, slice_vn};

/// Updates `pcode_opt::lower_inst` tracking flags after emitting lowered FP [`OptOp`]s.
pub(crate) fn record_fp_emitted_flags(
    emitted: &[OptOp],
    strict_fp: bool,
    store_count: &mut usize,
    has_mem_after_store: &mut bool,
    has_float_any: &mut bool,
    may_fault_any: &mut bool,
) -> Result<(), &'static str> {
    for &op in emitted {
        match op {
            OptOp::StoreRam { .. }
            | OptOp::StoreSpace { .. }
            | OptOp::StoreRamPair { .. }
            | OptOp::StoreRamQuad { .. }
            | OptOp::StoreRamSpan { .. }
            | OptOp::ZeroCacheLine { .. } => {
                if *has_float_any {
                    return Err("memory op after float op");
                }
                *store_count += 1;
                *may_fault_any = true;
            }
            OptOp::LoadRam { .. } | OptOp::LoadRamPair { .. } | OptOp::LoadSpace { .. } => {
                if *store_count > 0 {
                    *has_mem_after_store = true;
                }
                if *has_float_any {
                    return Err("memory op after float op");
                }
                *may_fault_any = true;
            }
            OptOp::BailIfNonZero { .. } => {
                *has_mem_after_store |= *store_count > 0;
                *may_fault_any = true;
            }
            OptOp::Float { op: fop, .. } => {
                if strict_fp && crate::tier2_float::float_touches_flags(fop) {
                    *has_float_any = true;
                }
                if crate::tier2_float::float_may_bail_for(fop, strict_fp) {
                    *has_mem_after_store |= *store_count > 0;
                    *may_fault_any = true;
                }
            }
            OptOp::FloatExt { kind, .. } => {
                if strict_fp && kind.touches_flags() {
                    *has_float_any = true;
                }
                if kind.may_bail(strict_fp) {
                    *has_mem_after_store |= *store_count > 0;
                    *may_fault_any = true;
                }
            }
            OptOp::VecFloat { kind, flavor, .. } => {
                if strict_fp && kind.touches_flags(flavor) {
                    *has_float_any = true;
                }
                if kind.may_bail(flavor, strict_fp) {
                    *has_mem_after_store |= *store_count > 0;
                    *may_fault_any = true;
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Maps a 16-byte register or unique varnode slice `[byte_off .. byte_off + 16)` to a [`VecLoc`].
pub(crate) fn map_vec_loc(
    vn: Varnode,
    byte_off: u32,
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    min_regs: &mut usize,
) -> Result<VecLoc, &'static str> {
    let sub = slice_vn(vn, isa, byte_off, 16).ok_or("vec operand out of bounds")?;
    if sub.space == isa.register_space {
        let offset = u32::try_from(sub.offset).map_err(|_e| "vec reg offset exceeds u32")?;
        if offset > (i32::MAX as u32) - 16 {
            return Err("vec reg offset exceeds i32");
        }
        *min_regs = (*min_regs).max((offset as usize).saturating_add(16));
        return Ok(VecLoc::Reg(offset));
    }
    if sub.space == isa.unique_space {
        let offset = map_unique(comps, sub).ok_or("vec unique packing overflow")?;
        if offset > (i32::MAX as u32) - 16 {
            return Err("vec unique offset exceeds i32");
        }
        return Ok(VecLoc::Unique(offset));
    }
    Err("vec operand in unsupported address space")
}

/// Allocates a 16-byte aligned-to-8 slot in packed unique scratch space as [`VecLoc::Unique`].
pub(crate) fn alloc_vec_unique(uniq_end: &mut usize) -> Result<VecLoc, &'static str> {
    Ok(VecLoc::Unique(alloc_packed(uniq_end, 16)?))
}

/// Emits 16-byte [`VecFloatKind::Zero`] stores covering `reg_offset + start_off .. reg_offset + total_bytes`.
pub(crate) fn emit_zero_vec_tail(
    ops: &mut Vec<OptOp>,
    reg_offset: u32,
    start_off: u32,
    total_bytes: u32,
    flavor: FpArchFlavor,
    min_regs: &mut usize,
) -> Result<(), &'static str> {
    let mut off = start_off;
    while off + 16 <= total_bytes {
        let dst_off = reg_offset
            .checked_add(off)
            .ok_or("vec zero offset overflow")?;
        if dst_off > (i32::MAX as u32) - 16 {
            return Err("vec zero offset exceeds i32");
        }
        *min_regs = (*min_regs).max((dst_off as usize).saturating_add(16));
        let loc = VecLoc::Reg(dst_off);
        ops.push(OptOp::VecFloat {
            kind: VecFloatKind::Zero,
            shape: VecFpShape::F64x2,
            flavor,
            dst: loc,
            a: loc,
            b: None,
            c: None,
        });
        off += 16;
    }
    while off + 8 <= total_bytes {
        let dst_off = reg_offset
            .checked_add(off)
            .ok_or("scalar zero offset overflow")?;
        *min_regs = (*min_regs).max((dst_off as usize).saturating_add(8));
        ops.push(alu1(
            PcodeOp::Copy,
            OptDest::Reg {
                offset: dst_off,
                size: 8,
            },
            OptOperand::Const { value: 0, size: 8 },
        ));
        off += 8;
    }
    Ok(())
}

/// Commits a scalar `f32`/`f64` temporary `tmp` into low bytes of AArch64 `qN` (`16` bytes) and
/// zeroes the remaining upper bytes of `qN`.
fn emit_a64_scalar_q_commit(
    ops: &mut Vec<OptOp>,
    dst_q: Varnode,
    tmp: OptOperand,
    prec: FpPrecision,
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    min_regs: &mut usize,
) -> Result<(), &'static str> {
    let lo_vn = slice_vn(dst_q, isa, 0, 8).ok_or("a64 q dst lo")?;
    let hi_vn = slice_vn(dst_q, isa, 8, 8).ok_or("a64 q dst hi")?;
    let lo_dst = map_dest(lo_vn, isa, comps, min_regs)?;
    let hi_dst = map_dest(hi_vn, isa, comps, min_regs)?;
    match prec {
        FpPrecision::F32 => ops.push(alu1(PcodeOp::IntZExt, lo_dst, tmp)),
        FpPrecision::F64 => ops.push(alu1(PcodeOp::Copy, lo_dst, tmp)),
    }
    ops.push(alu1(
        PcodeOp::Copy,
        hi_dst,
        OptOperand::Const { value: 0, size: 8 },
    ));
    Ok(())
}

/// Lowers `aarch64_fp_exec` and `riscv_fp_exec` `CALLOTHER` ops into [`OptOp::FloatExt`] /
/// [`OptOp::VecFloat`] when `policy.allow_float && policy.allow_tier2_ext`.
pub(crate) fn try_lower_arch_fp_callother(
    name: &str,
    pinst: &PcodeInst,
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    policy: LowerPolicy,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    if isa.endian != Endianness::Little
        || !policy.allow_float
        || !policy.allow_fp_ext
        || !policy.allow_tier2_ext
    {
        return None;
    }
    match name {
        "aarch64_fp_exec" if isa.arch == ArchId::Aarch64 => {
            try_lower_a64_fp_exec(pinst, isa, comps, policy, min_regs, uniq_end)
        }
        "riscv_fp_exec" if isa.arch == ArchId::Riscv64 => {
            try_lower_rv64_fp_exec(pinst, isa, comps, policy, min_regs, uniq_end)
        }
        _ => None,
    }
}

/// Borrowed context for [`try_lower_whole_fp_inst`].
#[derive(Clone, Copy)]
pub(crate) struct WholeFpCtx<'a> {
    pub(crate) isa: &'a IsaInfo,
    pub(crate) comps: &'a [UniqueComponent],
    pub(crate) addr_mask: u64,
    pub(crate) policy: LowerPolicy,
}

/// Lowers whole-instruction FP patterns (x86-64 VEX/AVX2/FMA3/SSE4.1/CVT and AArch64 NEON
/// packed `fadd`/`fsub`/`fmul`/`fdiv`/`fsqrt`) before per-op scalar lowering.
pub(crate) fn try_lower_whole_fp_inst(
    dec: &DecodedInst,
    raw_ops: &[PcodeInst],
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let WholeFpCtx {
        isa,
        comps,
        addr_mask,
        policy,
    } = ctx;
    if isa.endian != Endianness::Little
        || !policy.allow_float
        || !policy.allow_fp_ext
        || !policy.allow_tier2_ext
    {
        return None;
    }
    if matches!(isa.arch, ArchId::X86 | ArchId::X86_64) {
        return super::x86_fp_lower::try_lower_x86_fp_inst(
            dec,
            raw_ops,
            super::x86_fp_lower::X86LowerEnv {
                isa,
                comps,
                addr_mask,
                policy,
            },
            min_regs,
            uniq_end,
        );
    }
    if isa.arch == ArchId::Aarch64 {
        return try_lower_a64_neon_alu_inst(raw_ops, isa, comps, min_regs);
    }
    None
}

/// Fuses contiguous 128-bit AArch64 NEON `fadd`/`fsub`/`fmul`/`fdiv`/`fsqrt` (`.2d` / `.4s`)
/// lane ops (+ optional 2x SVE `zN` zeroing) into a single [`OptOp::VecFloat`].
fn try_lower_a64_neon_alu_inst(
    raw_ops: &[PcodeInst],
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    min_regs: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let first = raw_ops.first()?;
    let kind = match first.op {
        PcodeOp::FloatAdd => VecFloatKind::Add,
        PcodeOp::FloatSub => VecFloatKind::Sub,
        PcodeOp::FloatMult => VecFloatKind::Mul,
        PcodeOp::FloatDiv => VecFloatKind::Div,
        PcodeOp::FloatSqrt => VecFloatKind::Sqrt,
        _ => return None,
    };
    let is_unary = kind == VecFloatKind::Sqrt;
    let first_out = first.output?;
    if first_out.space != isa.register_space || !matches!(first_out.size, 4 | 8) {
        return None;
    }
    let elem = first_out.size;
    let lanes = if elem == 8 { 2usize } else { 4usize };
    if raw_ops.len() < lanes {
        return None;
    }
    let a0 = *first.inputs.first()?;
    if a0.space != isa.register_space || a0.size != elem {
        return None;
    }
    let b0 = if is_unary {
        None
    } else {
        let bv = *first.inputs.get(1)?;
        if bv.space != isa.register_space || bv.size != elem {
            return None;
        }
        Some(bv)
    };
    for (lane, p) in raw_ops.iter().enumerate().take(lanes) {
        if p.op != first.op {
            return None;
        }
        let delta = u64::from(elem) * (lane as u64);
        let out = p.output?;
        if out.space != isa.register_space
            || out.size != elem
            || out.offset != first_out.offset + delta
        {
            return None;
        }
        let ai = *p.inputs.first()?;
        if ai.space != isa.register_space || ai.size != elem || ai.offset != a0.offset + delta {
            return None;
        }
        if let Some(bv0) = b0 {
            let bi = *p.inputs.get(1)?;
            if bi.space != isa.register_space || bi.size != elem || bi.offset != bv0.offset + delta
            {
                return None;
            }
        }
    }
    // Check optional trailing SVE `zN[16..32]` zero copies.
    let tail = &raw_ops[lanes..];
    let has_sve_zero = if tail.is_empty() {
        false
    } else if tail.len() == 2
        && tail.iter().enumerate().all(|(i, t)| {
            t.op == PcodeOp::Copy
                && t.output
                    == Some(Varnode {
                        space: isa.register_space,
                        offset: first_out.offset + 16 + (i as u64) * 8,
                        size: 8,
                    })
                && t.inputs.len() == 1
                && is_const_space(isa, t.inputs[0])
                && t.inputs[0].offset == 0
        })
    {
        true
    } else {
        return None;
    };

    Some((|| {
        let shape = if elem == 8 {
            VecFpShape::F64x2
        } else {
            VecFpShape::F32x4
        };
        let mk_vn = |base: Varnode| Varnode {
            space: base.space,
            offset: base.offset,
            size: 16,
        };
        let dst = map_vec_loc(mk_vn(first_out), 0, isa, comps, min_regs)?;
        let a = map_vec_loc(mk_vn(a0), 0, isa, comps, min_regs)?;
        let b = match b0 {
            Some(bv) => Some(map_vec_loc(mk_vn(bv), 0, isa, comps, min_regs)?),
            None => None,
        };
        let mut ops = Vec::with_capacity(2);
        ops.push(OptOp::VecFloat {
            kind,
            shape,
            flavor: FpArchFlavor::Aarch64,
            dst,
            a,
            b,
            c: None,
        });
        if has_sve_zero {
            let dst_off = u32::try_from(first_out.offset).map_err(|_e| "sve offset overflow")?;
            emit_zero_vec_tail(&mut ops, dst_off, 16, 32, FpArchFlavor::Aarch64, min_regs)?;
        }
        Ok(ops)
    })())
}

// =========================================================================
// AArch64 `aarch64_fp_exec` lowering
// =========================================================================

const fn a64_ftype_prec(ft: u32) -> Option<FpPrecision> {
    match ft {
        0 => Some(FpPrecision::F32),
        1 => Some(FpPrecision::F64),
        _ => None,
    }
}

const fn a64_rint_mode(opc: u32) -> Option<(FpRoundMode, bool)> {
    match opc {
        0x08 => Some((FpRoundMode::NearestEven, false)),
        0x09 => Some((FpRoundMode::Ceil, false)),
        0x0a => Some((FpRoundMode::Floor, false)),
        0x0b => Some((FpRoundMode::Trunc, false)),
        0x0c => Some((FpRoundMode::NearestAway, false)),
        0x0e => Some((FpRoundMode::NearestEven, true)),
        0x0f => Some((FpRoundMode::NearestEven, false)),
        _ => None,
    }
}

fn try_lower_a64_fp_exec(
    pinst: &PcodeInst,
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    policy: LowerPolicy,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    if pinst.inputs.len() < 3 || !is_const_space(isa, pinst.inputs[1]) {
        return None;
    }
    let word = pinst.inputs[1].offset as u32;
    // Never inline `mrs`/`msr` `FPCR`/`FPSR`.
    if (word & 0xffdf_ffc0) == 0xd51b_4400 {
        return None;
    }
    match word >> 24 {
        0x1f => lower_a64_scalar_fma(word, pinst, isa, comps, policy, min_regs, uniq_end),
        0x1e | 0x9e => lower_a64_scalar_1e(word, pinst, isa, comps, min_regs, uniq_end),
        0x0e | 0x2e | 0x4e | 0x5e | 0x6e | 0x7e => {
            lower_a64_neon_0e(word, pinst, isa, comps, policy, min_regs, uniq_end)
        }
        0x0f | 0x2f | 0x4f | 0x5f | 0x6f | 0x7f => {
            lower_a64_neon_0f(word, pinst, isa, comps, policy, min_regs, uniq_end)
        }
        _ => None,
    }
}

fn lower_a64_scalar_fma(
    word: u32,
    pinst: &PcodeInst,
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    policy: LowerPolicy,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    if !policy.allow_fma || pinst.inputs.len() < 5 {
        return None;
    }
    let dst_q = pinst.output?;
    if dst_q.size != 16 {
        return None;
    }
    let prec = a64_ftype_prec((word >> 22) & 3)?;
    let eb = u32::from(prec.bytes());
    let o1 = ((word >> 21) & 1) != 0;
    let o0 = ((word >> 15) & 1) != 0;
    let rn_vn = pinst.inputs[2];
    let rm_vn = pinst.inputs[3];
    let ra_vn = pinst.inputs[4];
    Some((|| {
        let a = map_operand(
            slice_vn(rn_vn, isa, 0, eb).ok_or("a64 fma rn")?,
            isa,
            comps,
            min_regs,
        )?;
        let b = map_operand(
            slice_vn(rm_vn, isa, 0, eb).ok_or("a64 fma rm")?,
            isa,
            comps,
            min_regs,
        )?;
        let c = map_operand(
            slice_vn(ra_vn, isa, 0, eb).ok_or("a64 fma ra")?,
            isa,
            comps,
            min_regs,
        )?;
        let tmp = alloc_u(uniq_end, prec.bytes())?;
        let mut ops = Vec::with_capacity(3);
        ops.push(OptOp::FloatExt {
            kind: FloatExtKind::Fma {
                prec,
                neg_prod: o1 ^ o0,
                neg_addend: o1,
                flavor: FpArchFlavor::Aarch64,
            },
            dst: tmp,
            a,
            b: Some(b),
            c: Some(c),
        });
        emit_a64_scalar_q_commit(
            &mut ops,
            dst_q,
            tmp.as_operand(),
            prec,
            isa,
            comps,
            min_regs,
        )?;
        Ok(ops)
    })())
}

fn lower_a64_scalar_1e(
    word: u32,
    pinst: &PcodeInst,
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let sf = (word >> 31) & 1;
    let prec = a64_ftype_prec((word >> 22) & 3)?;
    let eb = u32::from(prec.bytes());
    let rn_vn = pinst.inputs[2];

    // 1) Scalar FRINT{N,P,M,Z,A,X,I}
    if sf == 0 && (word & 0x0020_7c00) == 0x0020_4000 {
        let dst_q = pinst.output?;
        if dst_q.size != 16 {
            return None;
        }
        let (mode, signal_inexact) = a64_rint_mode((word >> 15) & 0x3f)?;
        return Some((|| {
            let a = map_operand(
                slice_vn(rn_vn, isa, 0, eb).ok_or("a64 frint rn")?,
                isa,
                comps,
                min_regs,
            )?;
            let tmp = alloc_u(uniq_end, prec.bytes())?;
            let mut ops = Vec::with_capacity(3);
            ops.push(OptOp::FloatExt {
                kind: FloatExtKind::Round {
                    prec,
                    mode,
                    signal_inexact,
                    flavor: FpArchFlavor::Aarch64,
                },
                dst: tmp,
                a,
                b: None,
                c: None,
            });
            emit_a64_scalar_q_commit(
                &mut ops,
                dst_q,
                tmp.as_operand(),
                prec,
                isa,
                comps,
                min_regs,
            )?;
            Ok(ops)
        })());
    }

    // 2) Scalar FMAX / FMIN / FMAXNM / FMINNM
    if sf == 0 && (word & 0x0020_cc00) == 0x0020_4800 && pinst.inputs.len() >= 4 {
        let dst_q = pinst.output?;
        if dst_q.size != 16 {
            return None;
        }
        let op = (word >> 12) & 3;
        let is_max = (op & 1) == 0;
        let style = if (op & 2) != 0 {
            FpMinMaxStyle::IeeeNum
        } else {
            FpMinMaxStyle::IeeeProp
        };
        let rm_vn = pinst.inputs[3];
        return Some((|| {
            let a = map_operand(
                slice_vn(rn_vn, isa, 0, eb).ok_or("a64 fmm rn")?,
                isa,
                comps,
                min_regs,
            )?;
            let b = map_operand(
                slice_vn(rm_vn, isa, 0, eb).ok_or("a64 fmm rm")?,
                isa,
                comps,
                min_regs,
            )?;
            let tmp = alloc_u(uniq_end, prec.bytes())?;
            let mut ops = Vec::with_capacity(3);
            ops.push(OptOp::FloatExt {
                kind: FloatExtKind::MinMax {
                    prec,
                    is_max,
                    style,
                    flavor: FpArchFlavor::Aarch64,
                },
                dst: tmp,
                a,
                b: Some(b),
                c: None,
            });
            emit_a64_scalar_q_commit(
                &mut ops,
                dst_q,
                tmp.as_operand(),
                prec,
                isa,
                comps,
                min_regs,
            )?;
            Ok(ops)
        })());
    }

    // 3) Scalar GPR FCVT{NS,NU,PS,PU,MS,MU,ZS,ZU,AS,AU}
    if (word & 0x0020_fc00) == 0x0020_0000 {
        let rmode = (word >> 19) & 3;
        let opcode = (word >> 16) & 7;
        let mode = match (rmode, opcode & !1) {
            (0, 0) => FpRoundMode::NearestEven,
            (1, 0) => FpRoundMode::Ceil,
            (2, 0) => FpRoundMode::Floor,
            (3, 0) => FpRoundMode::Trunc,
            (0, 4) => FpRoundMode::NearestAway,
            _ => return None,
        };
        let unsigned = (opcode & 1) != 0;
        let int_bits = if sf != 0 { 64 } else { 32 };
        return Some((|| {
            let a = map_operand(
                slice_vn(rn_vn, isa, 0, eb).ok_or("a64 fcvt rn")?,
                isa,
                comps,
                min_regs,
            )?;
            let dst = match pinst.output {
                Some(out_vn) => map_dest(out_vn, isa, comps, min_regs)?,
                None => alloc_u64(uniq_end)?,
            };
            Ok(vec![OptOp::FloatExt {
                kind: FloatExtKind::FpToInt {
                    src_prec: prec,
                    mode,
                    unsigned,
                    int_bits,
                    sext_32_to_64: false,
                    flavor: FpArchFlavor::Aarch64,
                },
                dst,
                a,
                b: None,
                c: None,
            }])
        })());
    }
    None
}

fn lower_a64_neon_0e(
    word: u32,
    pinst: &PcodeInst,
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    policy: LowerPolicy,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let q_bit = ((word >> 30) & 1) != 0;
    let u_bit = ((word >> 29) & 1) != 0;
    let is_scalar = ((word >> 28) & 1) != 0;
    let dst_q = pinst.output?;
    if dst_q.size != 16 {
        return None;
    }

    // Reject FP16 encodings.
    if (word & 0x007e_0c00) == 0x0078_0800
        || (word & 0x0060_fc00) == 0x0040_0c00
        || (word & 0x0060_0c00) == 0x0040_0400
    {
        return None;
    }

    // A) 2-reg misc: NEON FRINT* / FCVT* / SCVTF / UCVTF
    if (word & 0x003e_0c00) == 0x0020_0800 {
        if is_scalar && !q_bit {
            return None;
        }
        let is_d = ((word >> 22) & 1) != 0;
        if is_d && !is_scalar && !q_bit {
            return None;
        }
        let prec = if is_d {
            FpPrecision::F64
        } else {
            FpPrecision::F32
        };
        let op_hi = (word >> 23) & 1;
        let opc = (word >> 12) & 0x1f;
        let rn_vn = pinst.inputs[2];

        // Vector FRINT{N,P,M,Z,A,X,I}
        let rint = match (u_bit, op_hi, opc) {
            (false, 0, 0x18) if !is_scalar => Some((FpRoundMode::NearestEven, false)),
            (false, 1, 0x18) if !is_scalar => Some((FpRoundMode::Ceil, false)),
            (false, 0, 0x19) if !is_scalar => Some((FpRoundMode::Floor, false)),
            (false, 1, 0x19) if !is_scalar => Some((FpRoundMode::Trunc, false)),
            (true, 0, 0x18) if !is_scalar => Some((FpRoundMode::NearestAway, false)),
            (true, 0, 0x19) if !is_scalar => Some((FpRoundMode::NearestEven, true)),
            (true, 1, 0x19) if !is_scalar => Some((FpRoundMode::NearestEven, false)),
            _ => None,
        };
        if let Some((mode, signal_inexact)) = rint {
            let shape = if is_d {
                VecFpShape::F64x2
            } else if q_bit {
                VecFpShape::F32x4
            } else {
                VecFpShape::F32x2ZeroHi
            };
            return Some((|| {
                let dst = map_vec_loc(dst_q, 0, isa, comps, min_regs)?;
                let a = map_vec_loc(rn_vn, 0, isa, comps, min_regs)?;
                Ok(vec![OptOp::VecFloat {
                    kind: VecFloatKind::Round {
                        mode,
                        signal_inexact,
                    },
                    shape,
                    flavor: FpArchFlavor::Aarch64,
                    dst,
                    a,
                    b: None,
                    c: None,
                }])
            })());
        }

        // Scalar-SIMD & Vector FCVT* / SCVTF / UCVTF
        let kind_opt = match (op_hi, opc) {
            (0, 0x1a) => Some(FloatExtKind::FpToInt {
                src_prec: prec,
                mode: FpRoundMode::NearestEven,
                unsigned: u_bit,
                int_bits: prec.bytes() * 8,
                sext_32_to_64: false,
                flavor: FpArchFlavor::Aarch64,
            }),
            (1, 0x1a) => Some(FloatExtKind::FpToInt {
                src_prec: prec,
                mode: FpRoundMode::Ceil,
                unsigned: u_bit,
                int_bits: prec.bytes() * 8,
                sext_32_to_64: false,
                flavor: FpArchFlavor::Aarch64,
            }),
            (0, 0x1b) => Some(FloatExtKind::FpToInt {
                src_prec: prec,
                mode: FpRoundMode::Floor,
                unsigned: u_bit,
                int_bits: prec.bytes() * 8,
                sext_32_to_64: false,
                flavor: FpArchFlavor::Aarch64,
            }),
            (1, 0x1b) => Some(FloatExtKind::FpToInt {
                src_prec: prec,
                mode: FpRoundMode::Trunc,
                unsigned: u_bit,
                int_bits: prec.bytes() * 8,
                sext_32_to_64: false,
                flavor: FpArchFlavor::Aarch64,
            }),
            (0, 0x1c) => Some(FloatExtKind::FpToInt {
                src_prec: prec,
                mode: FpRoundMode::NearestAway,
                unsigned: u_bit,
                int_bits: prec.bytes() * 8,
                sext_32_to_64: false,
                flavor: FpArchFlavor::Aarch64,
            }),
            (0, 0x1d) => Some(FloatExtKind::IntToFp {
                dst_prec: prec,
                unsigned: u_bit,
                int_bits: prec.bytes() * 8,
                flavor: FpArchFlavor::Aarch64,
            }),
            _ => None,
        };
        let kind = kind_opt?;
        let eb = u32::from(prec.bytes());
        let lanes = if is_scalar {
            1
        } else {
            (if q_bit { 16u32 } else { 8u32 }) / eb
        };
        return Some((|| {
            let mut ops = Vec::with_capacity((lanes as usize) * 2 + 2);
            let mut tmps = Vec::with_capacity(lanes as usize);
            for l in 0..lanes {
                let s = map_operand(
                    slice_vn(rn_vn, isa, l * eb, eb).ok_or("neon misc src")?,
                    isa,
                    comps,
                    min_regs,
                )?;
                let t = alloc_u(uniq_end, prec.bytes())?;
                ops.push(OptOp::FloatExt {
                    kind,
                    dst: t,
                    a: s,
                    b: None,
                    c: None,
                });
                tmps.push(t.as_operand());
            }
            for (l, t) in tmps.into_iter().enumerate() {
                let d = map_dest(
                    slice_vn(dst_q, isa, (l as u32) * eb, eb).ok_or("neon misc dst")?,
                    isa,
                    comps,
                    min_regs,
                )?;
                ops.push(alu1(PcodeOp::Copy, d, t));
            }
            let written = lanes * eb;
            if written == 4 {
                let d4 = map_dest(
                    slice_vn(dst_q, isa, 4, 4).ok_or("neon zero 4")?,
                    isa,
                    comps,
                    min_regs,
                )?;
                ops.push(alu1(
                    PcodeOp::Copy,
                    d4,
                    OptOperand::Const { value: 0, size: 4 },
                ));
            }
            if written <= 8 {
                let d8 = map_dest(
                    slice_vn(dst_q, isa, 8, 8).ok_or("neon zero 8")?,
                    isa,
                    comps,
                    min_regs,
                )?;
                ops.push(alu1(
                    PcodeOp::Copy,
                    d8,
                    OptOperand::Const { value: 0, size: 8 },
                ));
            }
            Ok(ops)
        })());
    }

    if is_scalar || u_bit {
        return None;
    }
    let op_bit = ((word >> 23) & 1) != 0;
    let is_d = ((word >> 22) & 1) != 0;
    if is_d && !q_bit {
        return None;
    }
    let shape = if is_d {
        VecFpShape::F64x2
    } else if q_bit {
        VecFpShape::F32x4
    } else {
        VecFpShape::F32x2ZeroHi
    };

    // B) NEON vector FMLA / FMLS (.2s, .4s, .2d)
    if (word & 0x0020_fc00) == 0x0020_cc00 && pinst.inputs.len() >= 5 {
        if !policy.allow_fma {
            return None;
        }
        let rd_vn = pinst.inputs[2];
        let rn_vn = pinst.inputs[3];
        let rm_vn = pinst.inputs[4];
        return Some((|| {
            let dst = map_vec_loc(dst_q, 0, isa, comps, min_regs)?;
            let c = map_vec_loc(rd_vn, 0, isa, comps, min_regs)?;
            let a = map_vec_loc(rn_vn, 0, isa, comps, min_regs)?;
            let b = map_vec_loc(rm_vn, 0, isa, comps, min_regs)?;
            Ok(vec![OptOp::VecFloat {
                kind: VecFloatKind::Fma {
                    neg_prod: op_bit,
                    neg_addend: false,
                    splat_b_lane: None,
                },
                shape,
                flavor: FpArchFlavor::Aarch64,
                dst,
                a,
                b: Some(b),
                c: Some(c),
            }])
        })());
    }

    // C) NEON vector FMAX / FMIN / FMAXNM / FMINNM (.2s, .4s, .2d)
    if (word & 0x0020_0c00) == 0x0020_0400 && pinst.inputs.len() >= 4 {
        let style = match (word >> 11) & 0x1f {
            0x1e => FpMinMaxStyle::IeeeProp,
            0x18 => FpMinMaxStyle::IeeeNum,
            _ => return None,
        };
        let rn_vn = pinst.inputs[2];
        let rm_vn = pinst.inputs[3];
        return Some((|| {
            let dst = map_vec_loc(dst_q, 0, isa, comps, min_regs)?;
            let a = map_vec_loc(rn_vn, 0, isa, comps, min_regs)?;
            let b = map_vec_loc(rm_vn, 0, isa, comps, min_regs)?;
            Ok(vec![OptOp::VecFloat {
                kind: VecFloatKind::MinMax {
                    is_max: !op_bit,
                    style,
                },
                shape,
                flavor: FpArchFlavor::Aarch64,
                dst,
                a,
                b: Some(b),
                c: None,
            }])
        })());
    }

    None
}

fn lower_a64_neon_0f(
    word: u32,
    pinst: &PcodeInst,
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    policy: LowerPolicy,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let q_bit = ((word >> 30) & 1) != 0;
    let u_bit = ((word >> 29) & 1) != 0;
    let is_scalar = ((word >> 28) & 1) != 0;
    if !policy.allow_fma || u_bit || (word & 0x0000_b400) != 0x0000_1000 || pinst.inputs.len() < 5 {
        return None;
    }
    let dst_q = pinst.output?;
    if dst_q.size != 16 {
        return None;
    }
    let sz = (word >> 22) & 3;
    let h = (word >> 11) & 1;
    let l = (word >> 21) & 1;
    let (prec, idx) = match sz {
        2 => (FpPrecision::F32, ((h << 1) | l) as u8),
        3 => (FpPrecision::F64, h as u8),
        _ => return None,
    };
    let neg_prod = ((word >> 14) & 1) != 0;
    let rd_vn = pinst.inputs[2];
    let rn_vn = pinst.inputs[3];
    let rm_vn = pinst.inputs[4];
    if is_scalar {
        let eb = u32::from(prec.bytes());
        return Some((|| {
            let c = map_operand(
                slice_vn(rd_vn, isa, 0, eb).ok_or("a64 ifma rd")?,
                isa,
                comps,
                min_regs,
            )?;
            let a = map_operand(
                slice_vn(rn_vn, isa, 0, eb).ok_or("a64 ifma rn")?,
                isa,
                comps,
                min_regs,
            )?;
            let b = map_operand(
                slice_vn(rm_vn, isa, u32::from(idx) * eb, eb).ok_or("a64 ifma rm")?,
                isa,
                comps,
                min_regs,
            )?;
            let tmp = alloc_u(uniq_end, prec.bytes())?;
            let mut ops = Vec::with_capacity(3);
            ops.push(OptOp::FloatExt {
                kind: FloatExtKind::Fma {
                    prec,
                    neg_prod,
                    neg_addend: false,
                    flavor: FpArchFlavor::Aarch64,
                },
                dst: tmp,
                a,
                b: Some(b),
                c: Some(c),
            });
            emit_a64_scalar_q_commit(
                &mut ops,
                dst_q,
                tmp.as_operand(),
                prec,
                isa,
                comps,
                min_regs,
            )?;
            Ok(ops)
        })());
    }
    let shape = match prec {
        FpPrecision::F64 => VecFpShape::F64x2,
        FpPrecision::F32 if q_bit => VecFpShape::F32x4,
        FpPrecision::F32 => VecFpShape::F32x2ZeroHi,
    };
    Some((|| {
        let dst = map_vec_loc(dst_q, 0, isa, comps, min_regs)?;
        let c = map_vec_loc(rd_vn, 0, isa, comps, min_regs)?;
        let a = map_vec_loc(rn_vn, 0, isa, comps, min_regs)?;
        let b = map_vec_loc(rm_vn, 0, isa, comps, min_regs)?;
        Ok(vec![OptOp::VecFloat {
            kind: VecFloatKind::Fma {
                neg_prod,
                neg_addend: false,
                splat_b_lane: Some(idx),
            },
            shape,
            flavor: FpArchFlavor::Aarch64,
            dst,
            a,
            b: Some(b),
            c: Some(c),
        }])
    })())
}
