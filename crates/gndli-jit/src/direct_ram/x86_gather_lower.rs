// SPDX-License-Identifier: MIT OR Apache-2.0
//! Tier-2 Cranelift native lowering for all 8 x86/x86-64 AVX2 gather instructions
//! (`vpgatherdd`, `vpgatherdq`, `vpgatherqd`, `vpgatherqq`, `vgatherdps`, `vgatherdpd`,
//! `vgatherqps`, `vgatherqpd`, 128-bit and 256-bit).
//!
//! Recovers the VSIB `(base + disp, idx_vec, scale)` expression emitted by Ghidra 12.2 before the
//! gather `CALLOTHER`, rejects `#UD` overlapping `dst`/`mask`/`idx` registers (bailing cleanly to
//! Tier-0), and lowers per-lane masked indexed loads directly into Cranelift IR using the inline
//! data TLB. Destination and mask registers are committed atomically ONLY after every active lane
//! loads without page fault or watchpoint (zero partial architectural state on fault).

use gndli_core::{ArchId, Endianness, Varnode};
use gndli_sleigh::{IsaInfo, PcodeInst, PcodeOp};

use crate::pcode_opt::{
    FpArchFlavor, LowerPolicy, OptOp, OptOperand, UniqueComponent, VecFloatKind, VecFpShape,
    VecLoc, is_scalar_size, map_operand,
};

use super::x86_fp_lower::{full_vec_reg_size, is_vec_reg_vn};

/// Lowers pure 16-byte or 32-byte x86/x86-64 vector register-to-register moves
/// (`vmovdqa`/`vmovdqu`/`vmovaps`/`vmovapd`, with optional VEX upper-lane `IntZExt` zeroing)
/// into pure [`OptOp::VecFloat`] `Copy`/`Zero` ops so AVX2 gather loops reloading their mask
/// register stay 100% inside Tier-2 with zero Tier-0 exits.
fn try_lower_x86_vec_reg_mov(
    raw_ops: &[PcodeInst],
    isa: &IsaInfo,
    min_regs: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let (src_vn, dst_vn, total_bytes) = match raw_ops {
        [c] if c.op == PcodeOp::Copy && c.inputs.len() == 1 => {
            let dst = c.output?;
            let src = c.inputs[0];
            if !matches!(dst.size, 16 | 32)
                || src.size != dst.size
                || !is_vec_reg_vn(isa, dst)
                || !is_vec_reg_vn(isa, src)
            {
                return None;
            }
            (src, dst, dst.size)
        }
        [z] if z.op == PcodeOp::IntZExt && z.inputs.len() == 1 => {
            let zmm = z.output?;
            let src = z.inputs[0];
            if !matches!(src.size, 16 | 32)
                || !matches!(zmm.size, 32 | 64)
                || zmm.size <= src.size
                || !is_vec_reg_vn(isa, zmm)
                || !is_vec_reg_vn(isa, src)
            {
                return None;
            }
            (src, zmm, zmm.size)
        }
        [c, z]
            if c.op == PcodeOp::Copy
                && c.inputs.len() == 1
                && z.op == PcodeOp::IntZExt
                && z.inputs.len() == 1 =>
        {
            let mid = c.output?;
            let src = c.inputs[0];
            let zmm = z.output?;
            if z.inputs[0] != mid
                || !matches!(src.size, 16 | 32)
                || mid.size != src.size
                || !matches!(zmm.size, 32 | 64)
                || zmm.size <= src.size
                || !is_vec_reg_vn(isa, src)
                || !is_vec_reg_vn(isa, zmm)
                || (mid.space == isa.register_space && mid.offset != zmm.offset)
            {
                return None;
            }
            if mid.space != isa.register_space && mid.space != isa.unique_space {
                return None;
            }
            (src, zmm, zmm.size)
        }
        _ => return None,
    };

    let Ok(src_off) = u32::try_from(src_vn.offset) else {
        return None;
    };
    let Ok(dst_off) = u32::try_from(dst_vn.offset) else {
        return None;
    };
    let max_limit = (i32::MAX as u32) - total_bytes;
    if src_off > max_limit || dst_off > max_limit {
        return None;
    }
    *min_regs = (*min_regs)
        .max((src_off as usize) + (src_vn.size as usize))
        .max((dst_off as usize) + (total_bytes as usize));

    let active_chunks = src_vn.size / 16;
    let total_chunks = total_bytes / 16;
    let mut ops = Vec::with_capacity(total_chunks as usize);
    if dst_off != src_off {
        for c in 0..active_chunks {
            ops.push(OptOp::VecFloat {
                kind: VecFloatKind::Copy,
                shape: VecFpShape::F64x2,
                flavor: FpArchFlavor::X86,
                dst: VecLoc::Reg(dst_off + c * 16),
                a: VecLoc::Reg(src_off + c * 16),
                b: None,
                c: None,
            });
        }
    }
    for c in active_chunks..total_chunks {
        ops.push(OptOp::VecFloat {
            kind: VecFloatKind::Zero,
            shape: VecFpShape::F64x2,
            flavor: FpArchFlavor::X86,
            dst: VecLoc::Reg(dst_off + c * 16),
            a: VecLoc::Reg(dst_off + c * 16),
            b: None,
            c: None,
        });
    }
    Some(Ok(ops))
}

#[derive(Clone, Copy)]
struct GatherSpec {
    idx_bytes: u8,
    data_bytes: u8,
}

fn gather_spec(name: &str) -> Option<GatherSpec> {
    match name {
        "vpgatherdd" | "vpgatherdd_avx2" | "vgatherdps" | "vgatherdps_avx2" => Some(GatherSpec {
            idx_bytes: 4,
            data_bytes: 4,
        }),
        "vpgatherdq" | "vpgatherdq_avx2" | "vgatherdpd" | "vgatherdpd_avx2" => Some(GatherSpec {
            idx_bytes: 4,
            data_bytes: 8,
        }),
        "vpgatherqd" | "vpgatherqd_avx2" | "vgatherqps" | "vgatherqps_avx2" => Some(GatherSpec {
            idx_bytes: 8,
            data_bytes: 4,
        }),
        "vpgatherqq" | "vpgatherqq_avx2" | "vgatherqpd" | "vgatherqpd_avx2" => Some(GatherSpec {
            idx_bytes: 8,
            data_bytes: 8,
        }),
        _ => None,
    }
}

fn vec_reg_index(isa: &IsaInfo, vn: Varnode) -> Option<u32> {
    if !is_vec_reg_vn(isa, vn) {
        return None;
    }
    let xmm0 = isa.registers.varnode_by_name("XMM0")?;
    let stride = isa
        .registers
        .varnode_by_name("XMM1")
        .map_or(16u64, |x1| x1.offset.saturating_sub(xmm0.offset).max(16));
    let rel = vn.offset.checked_sub(xmm0.offset)?;
    let Ok(idx) = u32::try_from(rel / stride) else {
        return None;
    };
    Some(idx)
}

/// Recursively lowers a Ghidra VSIB `base + disp` DAG (which widens 64-bit/32-bit addresses to
/// 16-byte `unique` temporaries) into scalar 64-bit [`OptOp::Alu`] ops + an 8-byte [`OptOperand`].
fn resolve_vsib_scalar(
    vn: Varnode,
    ops_before: &[PcodeInst],
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    bounds: (&mut usize, &mut usize),
    out_ops: &mut Vec<OptOp>,
    depth: u8,
) -> Option<OptOperand> {
    if depth > 8 {
        return None;
    }
    let (min_regs, uniq_end) = bounds;
    if vn.space == isa.const_space {
        return Some(OptOperand::Const {
            value: vn.offset,
            size: 8,
        });
    }
    if vn.space == isa.register_space && is_scalar_size(vn.size) {
        let Ok(op) = map_operand(vn, isa, comps, min_regs) else {
            return None;
        };
        if vn.size == 8 {
            return Some(op);
        }
        let Ok(tmp) = crate::direct_ram::simd_callother::alloc_unique_slot(uniq_end, 8) else {
            return None;
        };
        out_ops.push(OptOp::Alu {
            op: PcodeOp::IntZExt,
            dst: tmp,
            lhs: op,
            rhs: None,
        });
        return Some(tmp.as_operand());
    }
    if vn.space != isa.unique_space {
        return None;
    }
    let def = ops_before.iter().rev().find(|p| p.output == Some(vn))?;
    match def.op {
        PcodeOp::Copy | PcodeOp::IntZExt => {
            let inp = *def.inputs.first()?;
            resolve_vsib_scalar(
                inp,
                ops_before,
                isa,
                comps,
                (min_regs, uniq_end),
                out_ops,
                depth + 1,
            )
        }
        PcodeOp::IntSExt => {
            let inp = *def.inputs.first()?;
            if inp.space == isa.const_space && is_scalar_size(inp.size) {
                return Some(OptOperand::Const {
                    value: crate::pcode_opt::sext_to_i64(inp.offset, inp.size as u8) as u64,
                    size: 8,
                });
            }
            if inp.space == isa.register_space && is_scalar_size(inp.size) {
                let Ok(op) = map_operand(inp, isa, comps, min_regs) else {
                    return None;
                };
                if inp.size == 8 {
                    return Some(op);
                }
                let Ok(tmp) = crate::direct_ram::simd_callother::alloc_unique_slot(uniq_end, 8)
                else {
                    return None;
                };
                out_ops.push(OptOp::Alu {
                    op: PcodeOp::IntSExt,
                    dst: tmp,
                    lhs: op,
                    rhs: None,
                });
                return Some(tmp.as_operand());
            }
            None
        }
        PcodeOp::IntAdd | PcodeOp::IntSub => {
            let a = *def.inputs.first()?;
            let b = *def.inputs.get(1)?;
            let lhs = resolve_vsib_scalar(
                a,
                ops_before,
                isa,
                comps,
                (min_regs, uniq_end),
                out_ops,
                depth + 1,
            )?;
            let rhs = resolve_vsib_scalar(
                b,
                ops_before,
                isa,
                comps,
                (min_regs, uniq_end),
                out_ops,
                depth + 1,
            )?;
            if let (OptOperand::Const { value: lv, .. }, OptOperand::Const { value: rv, .. }) =
                (lhs, rhs)
            {
                let folded = if def.op == PcodeOp::IntAdd {
                    lv.wrapping_add(rv)
                } else {
                    lv.wrapping_sub(rv)
                };
                return Some(OptOperand::Const {
                    value: folded,
                    size: 8,
                });
            }
            let Ok(tmp) = crate::direct_ram::simd_callother::alloc_unique_slot(uniq_end, 8) else {
                return None;
            };
            out_ops.push(OptOp::Alu {
                op: def.op,
                dst: tmp,
                lhs,
                rhs: Some(rhs),
            });
            Some(tmp.as_operand())
        }
        _ => None,
    }
}

/// Recognizes an x86/x86-64 AVX2 gather instruction (`v{p}gather*`) or vector reg-to-reg move
/// (`vmovdqa`/`vmovdqu`/`vmovaps`/`vmovapd`) and lowers it directly to Tier-2 IR.
pub(crate) fn try_lower_x86_gather_inst(
    raw_ops: &[PcodeInst],
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    policy: LowerPolicy,
    bounds: (&mut usize, &mut usize),
) -> Option<Result<Vec<OptOp>, &'static str>> {
    let (min_regs, uniq_end) = bounds;
    if !policy.allow_avx_gather
        || !matches!(isa.arch, ArchId::X86 | ArchId::X86_64)
        || isa.endian != Endianness::Little
        || raw_ops.is_empty()
    {
        return None;
    }

    if let Some(mov_res) = try_lower_x86_vec_reg_mov(raw_ops, isa, min_regs) {
        return Some(mov_res);
    }

    // Locate the single `CallOther(v{p}gather*, dst, mask) -> co_out` in `raw_ops`.
    let mut co_idx_opt = None;
    for (i, op) in raw_ops.iter().enumerate() {
        if op.op == PcodeOp::CallOther {
            if co_idx_opt.is_some() {
                return None;
            }
            co_idx_opt = Some(i);
        }
    }
    let co_idx = co_idx_opt?;
    let co = &raw_ops[co_idx];
    let uid = co.user_op.or_else(|| {
        co.inputs
            .first()
            .map(|v| gndli_sleigh::UserOpId(v.offset as u32))
    })?;
    let spec = gather_spec(isa.user_op_name(uid)?)?;

    let out_vn = co.output?;
    if co.inputs.len() < 3 {
        return None;
    }
    let dst_vn = co.inputs[1];
    let mask_vn = co.inputs[2];
    if !is_vec_reg_vn(isa, dst_vn)
        || !is_vec_reg_vn(isa, mask_vn)
        || !matches!(dst_vn.size, 16 | 32)
        || !matches!(mask_vn.size, 16 | 32)
    {
        return None;
    }

    // Validate suffix `raw_ops[co_idx + 1..]`: only `IntZExt(co_out -> ZMM_dst)` and mask zeroing
    // (`Copy(mask_vn <- 0)` / `IntZExt(ZMM_mask <- mask_vn)`) are permitted.
    let mut zmm_dst: Option<Varnode> = None;
    for op in &raw_ops[co_idx + 1..] {
        match op.op {
            PcodeOp::IntZExt if op.inputs.first() == Some(&out_vn) => {
                let z = op.output?;
                if !is_vec_reg_vn(isa, z) || z.offset != dst_vn.offset {
                    return None;
                }
                zmm_dst = Some(z);
            }
            PcodeOp::Copy
                if op
                    .output
                    .is_some_and(|o| is_vec_reg_vn(isa, o) && o.offset == mask_vn.offset)
                    && op
                        .inputs
                        .first()
                        .is_some_and(|i| i.space == isa.const_space && i.offset == 0) => {}
            PcodeOp::IntZExt
                if op
                    .output
                    .is_some_and(|o| is_vec_reg_vn(isa, o) && o.offset == mask_vn.offset)
                    && op
                        .inputs
                        .first()
                        .is_some_and(|i| is_vec_reg_vn(isa, *i) && i.offset == mask_vn.offset) => {}
            _ => return None,
        }
    }
    let valid_out = out_vn == dst_vn
        || (out_vn.space == isa.unique_space && out_vn.size == dst_vn.size && zmm_dst.is_some());
    if !valid_out {
        return None;
    }

    // Recover VSIB `(base_disp_vn, idx_vn, scale)` matching `overlay_avx_gather::parse_gather_vsib`.
    let ops_before = &raw_ops[..co_idx];
    if ops_before.iter().any(|p| {
        matches!(
            p.op,
            PcodeOp::Branch
                | PcodeOp::CBranch
                | PcodeOp::BranchInd
                | PcodeOp::Call
                | PcodeOp::CallInd
                | PcodeOp::Return
                | PcodeOp::Load
                | PcodeOp::Store
                | PcodeOp::CallOther
        )
    }) {
        return None;
    }
    let mut mult_pos: Option<usize> = None;
    for (i, op) in ops_before.iter().enumerate().rev() {
        if op.op == PcodeOp::IntMult
            && op.inputs.len() >= 2
            && op.inputs[1].space == isa.const_space
            && matches!(op.inputs[1].offset, 1 | 2 | 4 | 8)
            && is_vec_reg_vn(isa, op.inputs[0])
        {
            mult_pos = Some(i);
            break;
        }
    }
    let m_idx = mult_pos?;
    let mult_op = &ops_before[m_idx];
    let idx_vn = mult_op.inputs[0];
    let scale = mult_op.inputs[1].offset;
    let scale_shift = scale.trailing_zeros() as u8;
    let scaled_vn = mult_op.output?;
    if !matches!(idx_vn.size, 16 | 32) {
        return None;
    }

    // Enforce Intel SDM `#UD` rule: dst, mask, and index vector registers must be distinct.
    let (di, mi, ii) = (
        vec_reg_index(isa, dst_vn)?,
        vec_reg_index(isa, mask_vn)?,
        vec_reg_index(isa, idx_vn)?,
    );
    if di == mi || di == ii || mi == ii {
        return None;
    }

    let mut base_disp_vn: Option<Varnode> = None;
    for op in &ops_before[m_idx + 1..] {
        if op.op == PcodeOp::IntAdd && op.inputs.len() >= 2 {
            if op.inputs[1] == scaled_vn {
                base_disp_vn = Some(op.inputs[0]);
                break;
            }
            if op.inputs[0] == scaled_vn {
                base_disp_vn = Some(op.inputs[1]);
                break;
            }
        }
    }

    let full_vec = full_vec_reg_size(isa);
    if !matches!(full_vec, 16 | 32 | 64) {
        return None;
    }
    let dst_write_bytes = zmm_dst.map_or(dst_vn.size, |z| z.size).min(full_vec);
    if !matches!(dst_write_bytes, 16 | 32 | 64) {
        return None;
    }

    let lanes = ((idx_vn.size as usize) / usize::from(spec.idx_bytes))
        .min((dst_vn.size as usize) / usize::from(spec.data_bytes));
    if lanes == 0 || lanes > 8 || lanes * usize::from(spec.data_bytes) > (dst_vn.size as usize) {
        return None;
    }

    let Ok(dst_reg) = u32::try_from(dst_vn.offset) else {
        return None;
    };
    let Ok(mask_reg) = u32::try_from(mask_vn.offset) else {
        return None;
    };
    let Ok(idx_reg) = u32::try_from(idx_vn.offset) else {
        return None;
    };
    let max_limit = (i32::MAX as u32) - full_vec;
    if dst_reg > max_limit || mask_reg > max_limit || idx_reg > max_limit {
        return None;
    }

    let mut ops = Vec::with_capacity(4);
    let base_addr = match base_disp_vn {
        Some(vn) => resolve_vsib_scalar(
            vn,
            ops_before,
            isa,
            comps,
            (min_regs, uniq_end),
            &mut ops,
            0,
        )?,
        None => OptOperand::Const { value: 0, size: 8 },
    };

    let fv = full_vec as usize;
    *min_regs = (*min_regs)
        .max((dst_reg as usize) + fv)
        .max((mask_reg as usize) + fv)
        .max((idx_reg as usize) + fv);

    ops.push(OptOp::AvxGather {
        dst_reg,
        mask_reg,
        idx_reg,
        base_addr,
        scale_shift,
        idx_bytes: spec.idx_bytes,
        data_bytes: spec.data_bytes,
        lanes: lanes as u8,
        dst_write_bytes: dst_write_bytes as u8,
        full_vec_bytes: full_vec as u8,
    });
    Some(Ok(ops))
}

/// Parameters for [`emit_avx_gather`].
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
#[derive(Clone, Copy)]
pub(crate) struct AvxGatherEmitArgs {
    pub(crate) dst_reg: u32,
    pub(crate) mask_reg: u32,
    pub(crate) idx_reg: u32,
    pub(crate) base_addr: OptOperand,
    pub(crate) scale_shift: u8,
    pub(crate) idx_bytes: u8,
    pub(crate) data_bytes: u8,
    pub(crate) lanes: u8,
    pub(crate) dst_write_bytes: u8,
    pub(crate) full_vec_bytes: u8,
    pub(crate) fault_blk: cranelift_codegen::ir::Block,
}

/// Emits native Tier-2 Cranelift IR for [`OptOp::AvxGather`]: per-lane masked indexed loads
/// through the inline data TLB, committing `dst_reg` (with unused upper lanes zeroed) and clearing
/// `mask_reg[0..full_vec_bytes]` atomically ONLY after every active lane succeeds.
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub(crate) fn emit_avx_gather(
    b: &mut cranelift_frontend::FunctionBuilder<'_>,
    env: &mut crate::tier2_emit::LowerEnv,
    args: AvxGatherEmitArgs,
) {
    use cranelift_codegen::ir::condcodes::IntCC;
    use cranelift_codegen::ir::{Endianness as ClifEnd, InstBuilder, MemFlagsData, Value, types};

    use crate::pcode_opt::VecLoc;
    use crate::tier2_emit::read_operand;
    use crate::tier2_mem::emit_load_ram;
    use crate::tier2_simd_fp::{read_vec_i64x2, write_vec_i64x2};

    let bc = MemFlagsData::new().with_endianness(ClifEnd::Little);
    env.flush_reg_cache(b);
    let base = read_operand(b, env, args.base_addr);

    let lanes = usize::from(args.lanes);
    let data_bytes = usize::from(args.data_bytes);
    let idx_bytes = usize::from(args.idx_bytes);
    let dst_chunks = (lanes * data_bytes).div_ceil(16);
    let idx_chunks = (lanes * idx_bytes).div_ceil(16);

    let mut dst_vecs: [Option<Value>; 2] = [None, None];
    let mut mask_vecs: [Option<Value>; 2] = [None, None];
    let mut idx_vecs: [Option<Value>; 2] = [None, None];
    for c in 0..dst_chunks {
        let off = (c as u32) * 16;
        dst_vecs[c] = Some(read_vec_i64x2(b, env, VecLoc::Reg(args.dst_reg + off)));
        mask_vecs[c] = Some(read_vec_i64x2(b, env, VecLoc::Reg(args.mask_reg + off)));
    }
    for (c, slot) in idx_vecs.iter_mut().enumerate().take(idx_chunks) {
        let off = (c as u32) * 16;
        *slot = Some(read_vec_i64x2(b, env, VecLoc::Reg(args.idx_reg + off)));
    }

    let lane_ty = if data_bytes == 4 {
        types::I32
    } else {
        types::I64
    };
    let mut lane_vars = Vec::with_capacity(lanes);

    for lane in 0..lanes {
        let d_chunk = (lane * data_bytes) / 16;
        let d_in = ((lane * data_bytes) % 16) / data_bytes;
        let dv = dst_vecs[d_chunk].expect("dst chunk loaded");
        let mv = mask_vecs[d_chunk].expect("mask chunk loaded");

        let (old_elem, mask_elem) = if data_bytes == 4 {
            let dv32 = b.ins().bitcast(types::I32X4, bc, dv);
            let mv32 = b.ins().bitcast(types::I32X4, bc, mv);
            (
                b.ins().extractlane(dv32, d_in as u8),
                b.ins().extractlane(mv32, d_in as u8),
            )
        } else {
            (
                b.ins().extractlane(dv, d_in as u8),
                b.ins().extractlane(mv, d_in as u8),
            )
        };

        let lvar = b.declare_var(lane_ty);
        b.def_var(lvar, old_elem);
        lane_vars.push(lvar);

        let is_active = b.ins().icmp_imm_s(IntCC::SignedLessThan, mask_elem, 0);
        let load_blk = b.create_block();
        let merge_blk = b.create_block();
        b.ins().brif(is_active, load_blk, &[], merge_blk, &[]);

        b.switch_to_block(load_blk);
        let i_chunk = (lane * idx_bytes) / 16;
        let i_in = ((lane * idx_bytes) % 16) / idx_bytes;
        let iv = idx_vecs[i_chunk].expect("idx chunk loaded");
        let signed_idx = if idx_bytes == 4 {
            let iv32 = b.ins().bitcast(types::I32X4, bc, iv);
            let raw32 = b.ins().extractlane(iv32, i_in as u8);
            b.ins().sextend(types::I64, raw32)
        } else {
            b.ins().extractlane(iv, i_in as u8)
        };
        let scaled = if args.scale_shift > 0 {
            b.ins().ishl_imm_s(signed_idx, i64::from(args.scale_shift))
        } else {
            signed_idx
        };
        let mut eff = b.ins().iadd(base, scaled);
        if env.addr_mask != u64::MAX {
            eff = b.ins().band_imm_s(eff, env.addr_mask as i64);
        }
        let loaded = emit_load_ram(b, env, eff, None, args.data_bytes, args.fault_blk);
        let stored_val = if data_bytes == 4 {
            b.ins().ireduce(types::I32, loaded)
        } else {
            loaded
        };
        b.def_var(lvar, stored_val);
        b.ins().jump(merge_blk, &[]);

        b.switch_to_block(merge_blk);
    }

    // All active lanes loaded without fault or watchpoint: commit `dst_reg` and zero `mask_reg`.
    let zero64 = b.ins().iconst(types::I64, 0);
    let zero_v = b.ins().splat(types::I64X2, zero64);

    let lanes_per_chunk = 16 / data_bytes;
    for c in 0..dst_chunks {
        let mut vec = if data_bytes == 4 {
            b.ins().bitcast(types::I32X4, bc, zero_v)
        } else {
            zero_v
        };
        let start_l = c * lanes_per_chunk;
        let end_l = (start_l + lanes_per_chunk).min(lanes);
        for (in_chunk, &lvar) in lane_vars[start_l..end_l].iter().enumerate() {
            let val = b.use_var(lvar);
            vec = b.ins().insertlane(vec, val, in_chunk as u8);
        }
        let out_v = if data_bytes == 4 {
            b.ins().bitcast(types::I64X2, bc, vec)
        } else {
            vec
        };
        write_vec_i64x2(b, env, VecLoc::Reg(args.dst_reg + (c as u32) * 16), out_v);
    }
    let dst_total_chunks = usize::from(args.dst_write_bytes) / 16;
    for c in dst_chunks..dst_total_chunks {
        write_vec_i64x2(b, env, VecLoc::Reg(args.dst_reg + (c as u32) * 16), zero_v);
    }

    let mask_total_chunks = usize::from(args.full_vec_bytes) / 16;
    for c in 0..mask_total_chunks {
        write_vec_i64x2(b, env, VecLoc::Reg(args.mask_reg + (c as u32) * 16), zero_v);
    }
    env.reg_cache.entries.clear();
}
