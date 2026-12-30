// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pre-JIT lowering of x86/x86-64 SSE/SSE4.1/VEX/AVX2/FMA3 floating-point instructions into
//! Tier-2 [`OptOp::Float`], [`OptOp::FloatExt`], and [`OptOp::VecFloat`] sequences.
//!
//! Handles Ghidra 12.2 `x86-64.sla` quirks bit-exactly with `gndli-emu`'s `overlay_avx_fp.rs`:
//! - Scalar VEX `v{add,sub,mul,div,sqrt}{ss,sd}` (`SRC1[127:32/64]` preservation, `VSQRT*`
//!   swapped-operand fixup, and `YMM`/`ZMM` upper-bank zeroing).
//! - True single-rounding FMA3 (`vfmadd*`/`vfmsub*`/`vfnmadd*`/`vfnmsub*`, scalar & 128/256-bit).
//! - SSE4.1/VEX `round*`/`vround*`, `min*`/`max*`/`vmin*`/`vmax*`, `cmp*`/`vcmp*`.
//! - Packed 128-bit SSE and 128/256-bit AVX/AVX2 `add`/`sub`/`mul`/`div`/`sqrt`.
//! - `vcvtt*2si`/`vcvt*2si` (32-bit GPR upper-zeroing) and `cvt{ps,pd}2dq` (RNE rounding).

use gndli_core::{ArchId, Varnode};
use gndli_sleigh::{DecodedInst, IsaInfo, PcodeInst, PcodeOp};

use crate::pcode_opt::{
    FloatExtKind, FpArchFlavor, FpPrecision, FpRoundMode, LowerPolicy, OptDest, OptOp, OptOperand,
    UniqueComponent, VecFloatKind, VecFpShape, map_dest, map_operand,
};
use crate::pcode_passes::{InstLowerCtx, lower_one_op};

use super::fp_callother::{alloc_vec_unique, emit_zero_vec_tail, map_vec_loc};
use super::is_const_space;
use super::simd_callother::{alloc_u, alu1, alu2, slice_vn};
use super::x86_fp_callother::{try_lower_x86_fp_callother_inst, try_lower_x86_sse_minmax_branch};

const X64_GPR_NAMES: [&str; 16] = [
    "RAX", "RCX", "RDX", "RBX", "RSP", "RBP", "RSI", "RDI", "R8", "R9", "R10", "R11", "R12", "R13",
    "R14", "R15",
];

pub(super) fn gpr32_upper_offset(isa: &IsaInfo, vn: Varnode) -> Option<u32> {
    if isa.arch != ArchId::X86_64 || vn.space != isa.register_space || vn.size != 4 {
        return None;
    }
    for name in X64_GPR_NAMES {
        if let Some(full) = isa.registers.varnode_by_name(name)
            && full.size == 8
            && full.offset == vn.offset
        {
            let hi = vn.offset.checked_add(4)?;
            return (hi <= u64::from(u32::MAX)).then_some(hi as u32);
        }
    }
    None
}

pub(super) fn is_vec_reg_vn(isa: &IsaInfo, vn: Varnode) -> bool {
    if vn.space != isa.register_space {
        return false;
    }
    let Some(xmm0) = isa.registers.varnode_by_name("XMM0") else {
        return false;
    };
    let stride = isa
        .registers
        .varnode_by_name("XMM1")
        .map_or(16u64, |x1| x1.offset.saturating_sub(xmm0.offset).max(16));
    let count = if isa.arch == ArchId::X86_64 { 16u64 } else { 8 };
    let Some(rel) = vn.offset.checked_sub(xmm0.offset) else {
        return false;
    };
    rel < stride.saturating_mul(count) && rel.is_multiple_of(stride)
}

pub(super) fn full_vec_reg_size(isa: &IsaInfo) -> u32 {
    isa.registers
        .varnode_by_name("ZMM0")
        .or_else(|| isa.registers.varnode_by_name("YMM0"))
        .or_else(|| isa.registers.varnode_by_name("XMM0"))
        .map_or(16, |v| v.size.min(64))
}

/// Lowers an optional scalar/wide memory-operand prefix (`raw_ops[..end]`) into `ops`,
/// expanding 16-byte or 32-byte default-RAM `Load`s into guarded `LoadRamPair`s into packed
/// `Unique` slots and skipping dead `IntZExt(u_ld -> u16)` widenings.
pub(super) fn lower_x86_prefix(
    prefix: &[PcodeInst],
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    addr_mask: u64,
    min_regs: &mut usize,
    uniq_end: &mut usize,
    ops: &mut Vec<OptOp>,
) -> Result<(), &'static str> {
    let lctx = InstLowerCtx {
        op_count: prefix.len().max(1),
        inst_pc: 0,
        inst_next: 0,
        code_space: isa.default_space,
        isa,
        comps,
        addr_mask,
        is_last: false,
        is_arm: false,
        allow_div_rem: false,
    };
    for (idx, p) in prefix.iter().enumerate() {
        if matches!(
            p.op,
            PcodeOp::Branch
                | PcodeOp::CBranch
                | PcodeOp::BranchInd
                | PcodeOp::Call
                | PcodeOp::CallInd
                | PcodeOp::Return
                | PcodeOp::Store
                | PcodeOp::CallOther
        ) {
            return Err("unsupported prefix op in x86 FP instruction");
        }
        // Skip wide `IntZExt` from scalar load `4/8 -> 16` into `unique` (the consumer reads
        // low 4/8 bytes directly; emitting `Copy` into low bytes preserves exact offset).
        if p.op == PcodeOp::IntZExt
            && let (Some(out), Some(&src)) = (p.output, p.inputs.first())
            && out.space == isa.unique_space
            && out.size == 16
            && matches!(src.size, 4 | 8)
        {
            let d_lo = map_dest(
                slice_vn(out, isa, 0, src.size).ok_or("x86 zext dst")?,
                isa,
                comps,
                min_regs,
            )?;
            let s = map_operand(src, isa, comps, min_regs)?;
            ops.push(alu1(PcodeOp::Copy, d_lo, s));
            continue;
        }
        // Expand 16-byte or 32-byte default-RAM `Load` into `LoadRamPair`(s).
        if p.op == PcodeOp::Load
            && let Some(out) = p.output
            && matches!(out.size, 16 | 32)
            && p.target_space == Some(isa.default_space)
            && p.inputs.len() >= 2
        {
            let addr = map_operand(p.inputs[1], isa, comps, min_regs)?;
            let chunks = out.size / 16;
            if chunks == 2 && addr_mask == u64::MAX {
                let wrap = alloc_u(uniq_end, 1)?;
                ops.push(alu2(
                    PcodeOp::IntLess,
                    wrap,
                    OptOperand::Const {
                        value: u64::MAX - 31,
                        size: 8,
                    },
                    addr,
                ));
                ops.push(OptOp::BailIfNonZero {
                    cond: wrap.as_operand(),
                });
            }
            for c in 0..chunks {
                let chunk_addr = if c == 0 {
                    addr
                } else {
                    let a_hi = alloc_u(uniq_end, addr.size())?;
                    ops.push(alu2(
                        PcodeOp::IntAdd,
                        a_hi,
                        addr,
                        OptOperand::Const {
                            value: u64::from(c * 16),
                            size: addr.size(),
                        },
                    ));
                    a_hi.as_operand()
                };
                let d0 = map_dest(
                    slice_vn(out, isa, c * 16, 8).ok_or("x86 wide load d0")?,
                    isa,
                    comps,
                    min_regs,
                )?;
                let d1 = map_dest(
                    slice_vn(out, isa, c * 16 + 8, 8).ok_or("x86 wide load d1")?,
                    isa,
                    comps,
                    min_regs,
                )?;
                ops.push(OptOp::LoadRamPair {
                    addr: chunk_addr,
                    dst_lo: d0,
                    dst_hi: d1,
                });
            }
            continue;
        }
        // Expand 16-byte or 32-byte `Copy` into 1..=2 `VecFloat(Copy)`.
        if p.op == PcodeOp::Copy
            && let (Some(out), Some(&src)) = (p.output, p.inputs.first())
            && matches!(out.size, 16 | 32)
            && src.size == out.size
        {
            for c in 0..(out.size / 16) {
                let d = map_vec_loc(out, c * 16, isa, comps, min_regs)?;
                let s = map_vec_loc(src, c * 16, isa, comps, min_regs)?;
                ops.push(OptOp::VecFloat {
                    kind: VecFloatKind::Copy,
                    shape: VecFpShape::F64x2,
                    flavor: FpArchFlavor::X86,
                    dst: d,
                    a: s,
                    b: None,
                    c: None,
                });
            }
            continue;
        }
        ops.push(lower_one_op(&lctx, idx, p, min_regs)?);
    }
    Ok(())
}

/// Copies `src1[elem..16]` into `dst[elem..16]` (skipping self-copies when `dst == src1`).
pub(super) fn emit_copy_xmm_upper(
    ops: &mut Vec<OptOp>,
    dst_base: u64,
    src1_base: u64,
    elem: u32,
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    min_regs: &mut usize,
) -> Result<(), &'static str> {
    if dst_base == src1_base {
        return Ok(());
    }
    let mk = |off: u64, sz: u32| Varnode {
        space: isa.register_space,
        offset: off,
        size: sz,
    };
    if elem == 4 {
        let d4 = map_dest(mk(dst_base + 4, 4), isa, comps, min_regs)?;
        let s4 = map_operand(mk(src1_base + 4, 4), isa, comps, min_regs)?;
        ops.push(alu1(PcodeOp::Copy, d4, s4));
    }
    let d8 = map_dest(mk(dst_base + 8, 8), isa, comps, min_regs)?;
    let s8 = map_operand(mk(src1_base + 8, 8), isa, comps, min_regs)?;
    ops.push(alu1(PcodeOp::Copy, d8, s8));
    Ok(())
}

/// Borrowed context for whole-instruction x86/x86-64 FP lowering.
#[derive(Clone, Copy)]
pub(super) struct X86LowerEnv<'a> {
    pub(super) isa: &'a IsaInfo,
    pub(super) comps: &'a [UniqueComponent],
    pub(super) addr_mask: u64,
    pub(super) policy: LowerPolicy,
}

/// Main dispatcher for whole-instruction x86/x86-64 FP lowering.
pub(crate) fn try_lower_x86_fp_inst(
    dec: &DecodedInst,
    raw_ops: &[PcodeInst],
    env: X86LowerEnv<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let X86LowerEnv {
        isa,
        comps,
        addr_mask,
        ..
    } = env;
    let mn = dec.mnemonic.as_str();
    if let Some(res) = try_lower_x86_fma3(mn, raw_ops, env, min_regs, uniq_end) {
        return Some(res);
    }
    if let Some(res) =
        try_lower_x86_scalar_vex(mn, raw_ops, isa, comps, addr_mask, min_regs, uniq_end)
    {
        return Some(res);
    }
    if let Some(res) =
        try_lower_x86_packed_pcode_alu(raw_ops, isa, comps, addr_mask, min_regs, uniq_end)
    {
        return Some(res);
    }
    if let Some(res) =
        try_lower_x86_cvt_pcode(mn, raw_ops, isa, comps, addr_mask, min_regs, uniq_end)
    {
        return Some(res);
    }
    if let Some(res) =
        try_lower_x86_sse_minmax_branch(mn, raw_ops, isa, comps, addr_mask, min_regs, uniq_end)
    {
        return Some(res);
    }
    try_lower_x86_fp_callother_inst(raw_ops, isa, comps, addr_mask, min_regs, uniq_end)
}

// =========================================================================
// 1) Scalar VEX: VADD/VSUB/VMUL/VDIV/VSQRT {SS,SD}
// =========================================================================

fn try_lower_x86_scalar_vex(
    mn: &str,
    raw_ops: &[PcodeInst],
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    addr_mask: u64,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let is_add_sub_mul = ["VADDSS", "VADDSD", "VSUBSS", "VSUBSD", "VMULSS", "VMULSD"]
        .iter()
        .any(|k| mn.eq_ignore_ascii_case(k));
    let is_div = mn.eq_ignore_ascii_case("VDIVSS") || mn.eq_ignore_ascii_case("VDIVSD");
    let is_sqrt = mn.eq_ignore_ascii_case("VSQRTSS") || mn.eq_ignore_ascii_case("VSQRTSD");
    if !(is_add_sub_mul || is_div || is_sqrt) {
        return None;
    }

    if is_add_sub_mul {
        // Pattern: [prefix...], Float{Add,Sub,Mult}(s1:4/8, s2:4/8) -> tmp, IntZExt(tmp) -> ZMM_dst
        if raw_ops.len() < 2 {
            return None;
        }
        let f_idx = raw_ops.len() - 2;
        let f_op = &raw_ops[f_idx];
        let zext = &raw_ops[f_idx + 1];
        if !matches!(
            f_op.op,
            PcodeOp::FloatAdd | PcodeOp::FloatSub | PcodeOp::FloatMult
        ) || f_op.inputs.len() < 2
            || zext.op != PcodeOp::IntZExt
            || zext.inputs.first() != f_op.output.as_ref()
        {
            return None;
        }
        let s1 = f_op.inputs[0];
        let s2 = f_op.inputs[1];
        let zmm = zext.output?;
        if !is_vec_reg_vn(isa, s1) || !is_vec_reg_vn(isa, zmm) || !matches!(s1.size, 4 | 8) {
            return None;
        }
        let elem = s1.size;
        return Some((|| {
            let mut ops = Vec::with_capacity(f_idx + 8);
            lower_x86_prefix(
                &raw_ops[..f_idx],
                isa,
                comps,
                addr_mask,
                min_regs,
                uniq_end,
                &mut ops,
            )?;
            let a = map_operand(s1, isa, comps, min_regs)?;
            let b = map_operand(s2, isa, comps, min_regs)?;
            let tmp = alloc_u(uniq_end, elem as u8)?;
            ops.push(OptOp::Float {
                op: f_op.op,
                dst: tmp,
                lhs: a,
                rhs: Some(b),
            });
            let dst_lo = map_dest(
                Varnode {
                    space: isa.register_space,
                    offset: zmm.offset,
                    size: elem,
                },
                isa,
                comps,
                min_regs,
            )?;
            ops.push(alu1(PcodeOp::Copy, dst_lo, tmp.as_operand()));
            emit_copy_xmm_upper(&mut ops, zmm.offset, s1.offset, elem, isa, comps, min_regs)?;
            let zmm_off = u32::try_from(zmm.offset).map_err(|_e| "zmm offset")?;
            emit_zero_vec_tail(&mut ops, zmm_off, 16, zmm.size, FpArchFlavor::X86, min_regs)?;
            Ok(ops)
        })());
    }

    if is_div {
        // Pattern: [prefix...], FloatDiv(s1, s2) -> dst_lo, Copy(s1_hi -> dst_hi), IntZExt(dst:16 -> ZMM)
        if raw_ops.len() < 3 {
            return None;
        }
        let f_idx = raw_ops.len() - 3;
        let f_op = &raw_ops[f_idx];
        let zext = &raw_ops[f_idx + 2];
        if f_op.op != PcodeOp::FloatDiv
            || f_op.inputs.len() < 2
            || raw_ops[f_idx + 1].op != PcodeOp::Copy
            || zext.op != PcodeOp::IntZExt
        {
            return None;
        }
        let s1 = f_op.inputs[0];
        let s2 = f_op.inputs[1];
        let zmm = zext.output?;
        if !is_vec_reg_vn(isa, s1) || !is_vec_reg_vn(isa, zmm) || !matches!(s1.size, 4 | 8) {
            return None;
        }
        let elem = s1.size;
        return Some((|| {
            let mut ops = Vec::with_capacity(f_idx + 8);
            lower_x86_prefix(
                &raw_ops[..f_idx],
                isa,
                comps,
                addr_mask,
                min_regs,
                uniq_end,
                &mut ops,
            )?;
            let a = map_operand(s1, isa, comps, min_regs)?;
            let b = map_operand(s2, isa, comps, min_regs)?;
            let tmp = alloc_u(uniq_end, elem as u8)?;
            ops.push(OptOp::Float {
                op: PcodeOp::FloatDiv,
                dst: tmp,
                lhs: a,
                rhs: Some(b),
            });
            let dst_lo = map_dest(
                Varnode {
                    space: isa.register_space,
                    offset: zmm.offset,
                    size: elem,
                },
                isa,
                comps,
                min_regs,
            )?;
            ops.push(alu1(PcodeOp::Copy, dst_lo, tmp.as_operand()));
            emit_copy_xmm_upper(&mut ops, zmm.offset, s1.offset, elem, isa, comps, min_regs)?;
            let zmm_off = u32::try_from(zmm.offset).map_err(|_e| "zmm offset")?;
            emit_zero_vec_tail(&mut ops, zmm_off, 16, zmm.size, FpArchFlavor::X86, min_regs)?;
            Ok(ops)
        })());
    }

    // VSQRTSS / VSQRTSD (fixing Ghidra's swapped SRC1/SRC2 operands!).
    // Handles both unexpanded `Copy(16)` and `expand_wide16`'s `2x Copy(8)` pair.
    if raw_ops.len() < 4 {
        return None;
    }
    let sqrt_idx = raw_ops.len() - 3;
    let sqrt_op = &raw_ops[sqrt_idx];
    let zext = &raw_ops[raw_ops.len() - 1];
    if sqrt_op.op != PcodeOp::FloatSqrt || zext.op != PcodeOp::IntZExt {
        return None;
    }
    let (prefix_end, src2_base) = if raw_ops[sqrt_idx - 1].op == PcodeOp::Copy
        && raw_ops[sqrt_idx - 1]
            .inputs
            .first()
            .is_some_and(|v| v.size == 16)
    {
        (sqrt_idx - 1, *raw_ops[sqrt_idx - 1].inputs.first()?)
    } else if sqrt_idx >= 2
        && raw_ops[sqrt_idx - 2].op == PcodeOp::Copy
        && raw_ops[sqrt_idx - 1].op == PcodeOp::Copy
        && raw_ops[sqrt_idx - 2]
            .inputs
            .first()
            .is_some_and(|v| v.size == 8)
        && raw_ops[sqrt_idx - 1]
            .inputs
            .first()
            .is_some_and(|v| v.size == 8)
    {
        (sqrt_idx - 2, *raw_ops[sqrt_idx - 2].inputs.first()?)
    } else {
        return None;
    };
    let src1 = *sqrt_op.inputs.first()?;
    let zmm = zext.output?;
    if !is_vec_reg_vn(isa, src1) || !is_vec_reg_vn(isa, zmm) || !matches!(src1.size, 4 | 8) {
        return None;
    }
    let elem = src1.size;
    Some((|| {
        let mut ops = Vec::with_capacity(prefix_end + 8);
        lower_x86_prefix(
            &raw_ops[..prefix_end],
            isa,
            comps,
            addr_mask,
            min_regs,
            uniq_end,
            &mut ops,
        )?;
        let s2_vn = slice_vn(src2_base, isa, 0, elem).ok_or("vsqrt src2")?;
        let s2 = map_operand(s2_vn, isa, comps, min_regs)?;
        let tmp = alloc_u(uniq_end, elem as u8)?;
        ops.push(OptOp::Float {
            op: PcodeOp::FloatSqrt,
            dst: tmp,
            lhs: s2,
            rhs: None,
        });
        let dst_lo = map_dest(
            Varnode {
                space: isa.register_space,
                offset: zmm.offset,
                size: elem,
            },
            isa,
            comps,
            min_regs,
        )?;
        ops.push(alu1(PcodeOp::Copy, dst_lo, tmp.as_operand()));
        emit_copy_xmm_upper(
            &mut ops,
            zmm.offset,
            src1.offset,
            elem,
            isa,
            comps,
            min_regs,
        )?;
        let zmm_off = u32::try_from(zmm.offset).map_err(|_e| "zmm offset")?;
        emit_zero_vec_tail(&mut ops, zmm_off, 16, zmm.size, FpArchFlavor::X86, min_regs)?;
        Ok(ops)
    })())
}

// =========================================================================
// 2) FMA3: VFMADD / VFMSUB / VFNMADD / VFNMSUB ({132,213,231} {SS,SD,PS,PD})
// =========================================================================

fn is_fma3_mnem(mn: &str) -> bool {
    mn.get(..3).is_some_and(|p| p.eq_ignore_ascii_case("VFM"))
        || mn.get(..4).is_some_and(|p| p.eq_ignore_ascii_case("VFNM"))
}

#[derive(Clone, Copy)]
struct FmaLaneMatch {
    a: Varnode,
    b: Varnode,
    c: Varnode,
    dst: Varnode,
    neg_prod: bool,
    neg_addend: bool,
    step: usize,
}

fn match_fma_lane(isa: &IsaInfo, ops: &[PcodeInst], i: usize) -> Option<FmaLaneMatch> {
    let mul = ops.get(i)?;
    if mul.op != PcodeOp::FloatMult || mul.inputs.len() < 2 {
        return None;
    }
    let prod = mul.output?;
    if prod.space != isa.unique_space || !matches!(prod.size, 4 | 8) {
        return None;
    }
    let next = ops.get(i + 1)?;
    let (acc, mid, neg_prod, step) = if next.op == PcodeOp::FloatNeg
        && next.inputs.first() == Some(&prod)
        && let Some(neg) = next.output
        && neg.space == isa.unique_space
    {
        (ops.get(i + 2)?, neg, true, 3)
    } else {
        (next, prod, false, 2)
    };
    if !matches!(acc.op, PcodeOp::FloatAdd | PcodeOp::FloatSub)
        || acc.inputs.len() < 2
        || acc.inputs[0] != mid
        || acc.inputs[1].size != prod.size
    {
        return None;
    }
    Some(FmaLaneMatch {
        a: mul.inputs[0],
        b: mul.inputs[1],
        c: acc.inputs[1],
        dst: acc.output?,
        neg_prod,
        neg_addend: acc.op == PcodeOp::FloatSub,
        step,
    })
}

fn try_lower_x86_fma3(
    mn: &str,
    raw_ops: &[PcodeInst],
    env: X86LowerEnv<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let X86LowerEnv {
        isa,
        comps,
        addr_mask,
        policy,
    } = env;
    if !is_fma3_mnem(mn) || !policy.allow_fma || raw_ops.len() < 3 {
        return None;
    }
    // Trailing `IntZExt(dst:16/32 -> ZMM:64)`.
    let zext = raw_ops.last()?;
    if zext.op != PcodeOp::IntZExt {
        return None;
    }
    let zmm = zext.output?;
    let active_in = *zext.inputs.first()?;
    if !is_vec_reg_vn(isa, zmm) || !matches!(active_in.size, 16 | 32) {
        return None;
    }
    let body = &raw_ops[..raw_ops.len() - 1];

    // Find the first `FloatMult` lane.
    let first_mul = body.iter().position(|o| o.op == PcodeOp::FloatMult)?;
    let prefix = &body[..first_mul];
    let first_lane = match_fma_lane(isa, body, first_mul)?;
    let elem = first_lane.dst.size;
    let prec = if elem == 4 {
        FpPrecision::F32
    } else {
        FpPrecision::F64
    };

    // Scalar FMA3 (`*SS` / `*SD`): single lane right after optional prefix.
    if first_mul + first_lane.step == body.len() {
        return Some((|| {
            let mut ops = Vec::with_capacity(prefix.len() + 6);
            lower_x86_prefix(prefix, isa, comps, addr_mask, min_regs, uniq_end, &mut ops)?;
            let a = map_operand(first_lane.a, isa, comps, min_regs)?;
            let b = map_operand(first_lane.b, isa, comps, min_regs)?;
            let c = map_operand(first_lane.c, isa, comps, min_regs)?;
            let tmp = alloc_u(uniq_end, elem as u8)?;
            ops.push(OptOp::FloatExt {
                kind: FloatExtKind::Fma {
                    prec,
                    neg_prod: first_lane.neg_prod,
                    neg_addend: first_lane.neg_addend,
                    flavor: FpArchFlavor::X86,
                },
                dst: tmp,
                a,
                b: Some(b),
                c: Some(c),
            });
            let dst = map_dest(first_lane.dst, isa, comps, min_regs)?;
            ops.push(alu1(PcodeOp::Copy, dst, tmp.as_operand()));
            let zmm_off = u32::try_from(zmm.offset).map_err(|_e| "fma zmm off")?;
            emit_zero_vec_tail(&mut ops, zmm_off, 16, zmm.size, FpArchFlavor::X86, min_regs)?;
            Ok(ops)
        })());
    }

    // Packed 128-bit or 256-bit FMA3 (`*PS` / `*PD`): parse all lanes, allowing Ghidra's
    // repeated identical `Load(16/32)` before each lane (for memory-operand FMA3).
    let expected_lanes = (active_in.size / elem) as usize;
    let mut lanes = Vec::with_capacity(expected_lanes);
    let mut cursor = first_mul;
    let first_load = prefix.last().filter(|p| p.op == PcodeOp::Load).cloned();
    while cursor < body.len() {
        if let Some(ref fl) = first_load
            && body[cursor] == *fl
        {
            cursor += 1;
        }
        let m = match_fma_lane(isa, body, cursor)?;
        if m.dst.size != elem
            || m.neg_prod != first_lane.neg_prod
            || m.neg_addend != first_lane.neg_addend
        {
            return None;
        }
        lanes.push(m);
        cursor += m.step;
    }
    if lanes.len() != expected_lanes {
        return None;
    }
    // Verify contiguous lane offsets for dst, a, b, c.
    let base_dst = lanes[0].dst;
    let base_a = lanes[0].a;
    let base_b = lanes[0].b;
    let base_c = lanes[0].c;
    for (idx, l) in lanes.iter().enumerate() {
        let delta = (idx as u64) * u64::from(elem);
        if l.dst.space != base_dst.space
            || l.dst.offset != base_dst.offset + delta
            || l.a.space != base_a.space
            || l.a.offset != base_a.offset + delta
            || l.b.space != base_b.space
            || l.b.offset != base_b.offset + delta
            || l.c.space != base_c.space
            || l.c.offset != base_c.offset + delta
        {
            return None;
        }
    }
    let chunks = active_in.size / 16;
    let shape = if elem == 8 {
        VecFpShape::F64x2
    } else {
        VecFpShape::F32x4
    };
    let mk_wide = |vn: Varnode| Varnode {
        space: vn.space,
        offset: vn.offset,
        size: active_in.size,
    };
    Some((|| {
        let mut ops = Vec::with_capacity(prefix.len() + 8);
        lower_x86_prefix(prefix, isa, comps, addr_mask, min_regs, uniq_end, &mut ops)?;
        let kind = VecFloatKind::Fma {
            neg_prod: first_lane.neg_prod,
            neg_addend: first_lane.neg_addend,
            splat_b_lane: None,
        };
        let mut tmps = Vec::with_capacity(chunks as usize);
        for ch in 0..chunks {
            let off = ch * 16;
            let a = map_vec_loc(mk_wide(base_a), off, isa, comps, min_regs)?;
            let b = map_vec_loc(mk_wide(base_b), off, isa, comps, min_regs)?;
            let c = map_vec_loc(mk_wide(base_c), off, isa, comps, min_regs)?;
            let t = alloc_vec_unique(uniq_end)?;
            ops.push(OptOp::VecFloat {
                kind,
                shape,
                flavor: FpArchFlavor::X86,
                dst: t,
                a,
                b: Some(b),
                c: Some(c),
            });
            tmps.push(t);
        }
        for (ch, t) in tmps.into_iter().enumerate() {
            let d = map_vec_loc(mk_wide(base_dst), (ch as u32) * 16, isa, comps, min_regs)?;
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
        let zmm_off = u32::try_from(zmm.offset).map_err(|_e| "fma zmm off")?;
        emit_zero_vec_tail(
            &mut ops,
            zmm_off,
            active_in.size,
            zmm.size,
            FpArchFlavor::X86,
            min_regs,
        )?;
        Ok(ops)
    })())
}

// =========================================================================
// 3) Packed P-Code ALU: VADDPD/VADDPS/VMULPD/VMULPS & SSE ADDPD/ADDPS/SUB/MUL
// =========================================================================

fn try_lower_x86_packed_pcode_alu(
    raw_ops: &[PcodeInst],
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    addr_mask: u64,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    // Check optional trailing `IntZExt(dst:16/32 -> ZMM:64)`.
    let (body, zmm_tail) = match raw_ops.last() {
        Some(z) if z.op == PcodeOp::IntZExt => {
            let zmm = z.output?;
            let inp = *z.inputs.first()?;
            if is_vec_reg_vn(isa, zmm) && matches!(inp.size, 16 | 32) {
                (&raw_ops[..raw_ops.len() - 1], Some((zmm, inp.size)))
            } else {
                (raw_ops, None)
            }
        }
        _ => (raw_ops, None),
    };
    let first_f = body.iter().position(|o| {
        matches!(
            o.op,
            PcodeOp::FloatAdd | PcodeOp::FloatSub | PcodeOp::FloatMult
        )
    })?;
    let f_op = body[first_f].op;
    let lanes_slice = &body[first_f..];
    let elem = lanes_slice[0].output?.size;
    if !matches!(elem, 4 | 8) {
        return None;
    }
    let active_bytes = zmm_tail.map_or(16u32, |(_, sz)| sz);
    let expected_lanes = (active_bytes / elem) as usize;
    if expected_lanes < 2 || lanes_slice.len() != expected_lanes {
        return None;
    }
    let base_dst = lanes_slice[0].output?;
    let base_a = *lanes_slice[0].inputs.first()?;
    let base_b = *lanes_slice[0].inputs.get(1)?;
    if !is_vec_reg_vn(isa, base_dst) {
        return None;
    }
    for (idx, p) in lanes_slice.iter().enumerate() {
        let delta = (idx as u64) * u64::from(elem);
        if p.op != f_op || p.inputs.len() < 2 {
            return None;
        }
        let d = p.output?;
        if d.space != base_dst.space
            || d.offset != base_dst.offset + delta
            || d.size != elem
            || p.inputs[0].space != base_a.space
            || p.inputs[0].offset != base_a.offset + delta
            || p.inputs[0].size != elem
            || p.inputs[1].space != base_b.space
            || p.inputs[1].offset != base_b.offset + delta
            || p.inputs[1].size != elem
        {
            return None;
        }
    }
    let kind = match f_op {
        PcodeOp::FloatAdd => VecFloatKind::Add,
        PcodeOp::FloatSub => VecFloatKind::Sub,
        _ => VecFloatKind::Mul,
    };
    let shape = if elem == 8 {
        VecFpShape::F64x2
    } else {
        VecFpShape::F32x4
    };
    let chunks = active_bytes / 16;
    let mk_wide = |vn: Varnode| Varnode {
        space: vn.space,
        offset: vn.offset,
        size: active_bytes,
    };
    Some((|| {
        let mut ops = Vec::with_capacity(first_f + 8);
        lower_x86_prefix(
            &body[..first_f],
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
            let a = map_vec_loc(mk_wide(base_a), off, isa, comps, min_regs)?;
            let b = map_vec_loc(mk_wide(base_b), off, isa, comps, min_regs)?;
            let t = alloc_vec_unique(uniq_end)?;
            ops.push(OptOp::VecFloat {
                kind,
                shape,
                flavor: FpArchFlavor::X86,
                dst: t,
                a,
                b: Some(b),
                c: None,
            });
            tmps.push(t);
        }
        for (ch, t) in tmps.into_iter().enumerate() {
            let d = map_vec_loc(mk_wide(base_dst), (ch as u32) * 16, isa, comps, min_regs)?;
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
        if let Some((zmm, act)) = zmm_tail {
            let zmm_off = u32::try_from(zmm.offset).map_err(|_e| "alu zmm off")?;
            emit_zero_vec_tail(
                &mut ops,
                zmm_off,
                act,
                zmm.size,
                FpArchFlavor::X86,
                min_regs,
            )?;
        }
        Ok(ops)
    })())
}

// =========================================================================
// 4) P-Code Converts: VCVT(T){SS,SD}2SI, CVT(T){PS,PD}2DQ
// =========================================================================

fn try_lower_x86_cvt_pcode(
    mn: &str,
    raw_ops: &[PcodeInst],
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    addr_mask: u64,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let rest = mn.strip_prefix(['V', 'v']).unwrap_or(mn);
    let is_to_si = ["CVTSS2SI", "CVTSD2SI", "CVTTSS2SI", "CVTTSD2SI"]
        .iter()
        .any(|k| rest.eq_ignore_ascii_case(k));
    let is_to_dq = ["CVTPS2DQ", "CVTPD2DQ", "CVTTPS2DQ", "CVTTPD2DQ"]
        .iter()
        .any(|k| rest.eq_ignore_ascii_case(k));
    if !(is_to_si || is_to_dq) {
        return None;
    }

    if is_to_si {
        let mode = if rest
            .as_bytes()
            .get(3)
            .is_some_and(|b| b.eq_ignore_ascii_case(&b'T'))
        {
            FpRoundMode::Trunc
        } else {
            FpRoundMode::NearestEven
        };
        // Peel optional trailing `IntZExt(r32 -> r64)` emitted by Ghidra for `VCVTSD2SI r32`.
        let core_ops = match raw_ops.last() {
            Some(z)
                if z.op == PcodeOp::IntZExt
                    && z.output.is_some_and(|o| o.size == 8)
                    && z.inputs.first().is_some_and(|i| {
                        i.size == 4
                            && i.space == isa.register_space
                            && z.output.is_some_and(|o| o.offset == i.offset)
                    }) =>
            {
                &raw_ops[..raw_ops.len() - 1]
            }
            _ => raw_ops,
        };
        let last = core_ops.last()?;
        let (prefix_end, src_vn, out_vn) = match last.op {
            PcodeOp::FloatTrunc => {
                let out = last.output?;
                let inp = *last.inputs.first()?;
                if core_ops.len() >= 2
                    && core_ops[core_ops.len() - 2].op == PcodeOp::FloatRound
                    && core_ops[core_ops.len() - 2].output == Some(inp)
                {
                    let r_src = *core_ops[core_ops.len() - 2].inputs.first()?;
                    (core_ops.len() - 2, r_src, out)
                } else {
                    (core_ops.len() - 1, inp, out)
                }
            }
            PcodeOp::FloatRound => (core_ops.len() - 1, *last.inputs.first()?, last.output?),
            _ => return None,
        };
        if !matches!(src_vn.size, 4 | 8) || !matches!(out_vn.size, 4 | 8) {
            return None;
        }
        let src_prec = if src_vn.size == 4 {
            FpPrecision::F32
        } else {
            FpPrecision::F64
        };
        let int_bits = (out_vn.size * 8) as u8;
        let hi_gpr = gpr32_upper_offset(isa, out_vn);
        return Some((|| {
            let mut ops = Vec::with_capacity(prefix_end + 4);
            lower_x86_prefix(
                &core_ops[..prefix_end],
                isa,
                comps,
                addr_mask,
                min_regs,
                uniq_end,
                &mut ops,
            )?;
            let a = map_operand(src_vn, isa, comps, min_regs)?;
            let tmp = alloc_u(uniq_end, out_vn.size as u8)?;
            ops.push(OptOp::FloatExt {
                kind: FloatExtKind::FpToInt {
                    src_prec,
                    mode,
                    unsigned: false,
                    int_bits,
                    sext_32_to_64: false,
                    flavor: FpArchFlavor::X86,
                },
                dst: tmp,
                a,
                b: None,
                c: None,
            });
            let dst = map_dest(out_vn, isa, comps, min_regs)?;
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
        })());
    }

    // Legacy SSE / VEX `CVT{PS,PD}2DQ` / `CVTT{PS,PD}2DQ` (with optional trailing `IntZExt -> ZMM`).
    let (body, zmm_tail) = match raw_ops.last() {
        Some(z) if z.op == PcodeOp::IntZExt => {
            let zmm = z.output?;
            let inp = *z.inputs.first()?;
            if is_vec_reg_vn(isa, zmm) && matches!(inp.size, 16 | 32) {
                (&raw_ops[..raw_ops.len() - 1], Some((zmm, inp.size)))
            } else {
                (raw_ops, None)
            }
        }
        _ => (raw_ops, None),
    };
    let mode = if rest
        .as_bytes()
        .get(3)
        .is_some_and(|b| b.eq_ignore_ascii_case(&b'T'))
    {
        FpRoundMode::Trunc
    } else {
        FpRoundMode::NearestEven
    };
    let is_pd = rest.to_ascii_uppercase().contains("PD2DQ");
    let first_tr = body.iter().position(|o| o.op == PcodeOp::FloatTrunc)?;
    let lanes = body[first_tr..]
        .iter()
        .take_while(|o| o.op == PcodeOp::FloatTrunc)
        .count();
    let tail = &body[first_tr + lanes..];
    let zero_upper64 = match (is_pd, lanes, tail.len()) {
        (true, 2, 1 | 2) => true,
        (true, 4, 0) | (false, 4, 0) | (false, 8, 0) => false,
        _ => return None,
    };
    let src_prec = if is_pd {
        FpPrecision::F64
    } else {
        FpPrecision::F32
    };
    let elem = u32::from(src_prec.bytes());
    let mut srcs: Vec<Varnode> = Vec::with_capacity(lanes);
    let mut dsts: Vec<Varnode> = Vec::with_capacity(lanes);
    for i in 0..lanes {
        let p = &body[first_tr + i];
        let d = p.output?;
        let s = *p.inputs.first()?;
        if d.size != 4 || s.size != elem {
            return None;
        }
        if i > 0 && (d.space != dsts[0].space || d.offset != dsts[0].offset + (i as u64) * 4) {
            return None;
        }
        dsts.push(d);
        srcs.push(s);
    }
    if zero_upper64 {
        let expected_sz = if tail.len() == 1 { 8u32 } else { 4u32 };
        for (k, op) in tail.iter().enumerate() {
            let out = op.output?;
            let inp = *op.inputs.first()?;
            if op.op != PcodeOp::Copy
                || out.space != dsts[0].space
                || out.offset != dsts[0].offset + 8 + (k as u64) * u64::from(expected_sz)
                || out.size != expected_sz
                || !is_const_space(isa, inp)
                || inp.offset != 0
            {
                return None;
            }
        }
    }
    Some((|| {
        let mut ops = Vec::with_capacity(first_tr + lanes * 2 + 6);
        lower_x86_prefix(
            &body[..first_tr],
            isa,
            comps,
            addr_mask,
            min_regs,
            uniq_end,
            &mut ops,
        )?;
        let mut tmps = Vec::with_capacity(lanes);
        for s_vn in srcs {
            let a = map_operand(s_vn, isa, comps, min_regs)?;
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
        for (d_vn, t) in dsts.iter().zip(tmps) {
            let d = map_dest(*d_vn, isa, comps, min_regs)?;
            ops.push(alu1(PcodeOp::Copy, d, t));
        }
        if zero_upper64 {
            let z0 = map_dest(
                Varnode {
                    space: dsts[0].space,
                    offset: dsts[0].offset + 8,
                    size: 8,
                },
                isa,
                comps,
                min_regs,
            )?;
            ops.push(alu1(
                PcodeOp::Copy,
                z0,
                OptOperand::Const { value: 0, size: 8 },
            ));
        }
        if let Some((zmm, act)) = zmm_tail {
            let zmm_off = u32::try_from(zmm.offset).map_err(|_e| "cvt2dq zmm off")?;
            emit_zero_vec_tail(
                &mut ops,
                zmm_off,
                act,
                zmm.size,
                FpArchFlavor::X86,
                min_regs,
            )?;
        }
        Ok(ops)
    })())
}
