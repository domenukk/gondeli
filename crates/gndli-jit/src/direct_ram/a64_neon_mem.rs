// SPDX-License-Identifier: MIT OR Apache-2.0
//! AArch64 128-bit `ldr`/`ldur`/`str`/`stur`/`ldp`/`stp q` memory lowering into atomic
//! [`OptOp::VecMem`] operations.

#![forbid(unsafe_code)]

use gndli_sleigh::{PcodeInst, PcodeOp};

use crate::pcode_opt::{OptOp, map_operand};

use super::a64_neon_int::{
    A64VecGeom, is_add_const, lower_scalar_slice, scalar_slice_ok, strip_sve_head, strip_sve_tail,
};
use super::fp_callother::WholeFpCtx;

pub(super) fn try_lower_q_mem(
    m: &str,
    raw_ops: &[PcodeInst],
    g: A64VecGeom,
    ctx: WholeFpCtx<'_>,
    min_regs: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    if matches!(m, "ldr" | "ldur") {
        let ld_idx = raw_ops.iter().position(|p| p.op == PcodeOp::Load)?;
        if raw_ops[ld_idx + 1..].iter().any(|p| p.op == PcodeOp::Load) {
            return None;
        }
        let ld = &raw_ops[ld_idx];
        let out = ld.output?;
        let dst_off = g.q_base(ctx.isa, out)?;
        if out.size != 16 || ld.target_space != Some(ctx.isa.default_space) || ld.inputs.len() < 2 {
            return None;
        }
        let (post, had_sve) = strip_sve_tail(&raw_ops[ld_idx + 1..], ctx.isa, dst_off);
        let (post_scalar, final_sve) = if had_sve {
            (post, true)
        } else {
            strip_sve_head(&raw_ops[ld_idx + 1..], ctx.isa, dst_off)
        };
        if !scalar_slice_ok(&raw_ops[..ld_idx], ctx.isa, true)
            || !scalar_slice_ok(post_scalar, ctx.isa, false)
        {
            return None;
        }
        let addr_vn = ld.inputs[1];
        return Some((|| {
            let mut ops = Vec::with_capacity(raw_ops.len());
            lower_scalar_slice(&raw_ops[..ld_idx], ctx, min_regs, &mut ops)?;
            ops.push(OptOp::VecMem {
                is_store: false,
                addr: map_operand(addr_vn, ctx.isa, ctx.comps, min_regs)?,
                lo: g.q_loc(dst_off, min_regs)?,
                hi: None,
            });
            if final_sve {
                g.emit_sve_zero(&mut ops, dst_off, min_regs)?;
            }
            lower_scalar_slice(post_scalar, ctx, min_regs, &mut ops)?;
            Ok(ops)
        })());
    }

    if matches!(m, "str" | "stur") {
        let st_idx = raw_ops.iter().position(|p| p.op == PcodeOp::Store)?;
        if raw_ops[st_idx + 1..].iter().any(|p| p.op == PcodeOp::Store) {
            return None;
        }
        let st = &raw_ops[st_idx];
        if st.target_space != Some(ctx.isa.default_space) || st.inputs.len() < 3 {
            return None;
        }
        let (addr_vn, val_vn) = (st.inputs[1], st.inputs[2]);
        let src_off = g.q_base(ctx.isa, val_vn)?;
        if val_vn.size != 16
            || !scalar_slice_ok(&raw_ops[..st_idx], ctx.isa, true)
            || !scalar_slice_ok(&raw_ops[st_idx + 1..], ctx.isa, false)
        {
            return None;
        }
        return Some((|| {
            let mut ops = Vec::with_capacity(raw_ops.len());
            lower_scalar_slice(&raw_ops[..st_idx], ctx, min_regs, &mut ops)?;
            ops.push(OptOp::VecMem {
                is_store: true,
                addr: map_operand(addr_vn, ctx.isa, ctx.comps, min_regs)?,
                lo: g.q_loc(src_off, min_regs)?,
                hi: None,
            });
            lower_scalar_slice(&raw_ops[st_idx + 1..], ctx, min_regs, &mut ops)?;
            Ok(ops)
        })());
    }

    if m == "stp" {
        let st0 = raw_ops.iter().position(|p| p.op == PcodeOp::Store)?;
        let st1 = st0
            + 1
            + raw_ops[st0 + 1..]
                .iter()
                .position(|p| p.op == PcodeOp::Store)?;
        if st1 != st0 + 2 || raw_ops[st1 + 1..].iter().any(|p| p.op == PcodeOp::Store) {
            return None;
        }
        let (s0, mid, s1) = (&raw_ops[st0], &raw_ops[st0 + 1], &raw_ops[st1]);
        if s0.target_space != Some(ctx.isa.default_space)
            || s1.target_space != Some(ctx.isa.default_space)
            || s0.inputs.len() < 3
            || s1.inputs.len() < 3
            || s0.inputs[2].size != 16
            || s1.inputs[2].size != 16
            || !is_add_const(ctx.isa, mid, s1.inputs[1], s0.inputs[1], 16)
            || !scalar_slice_ok(&raw_ops[..st0], ctx.isa, true)
            || !scalar_slice_ok(&raw_ops[st1 + 1..], ctx.isa, false)
        {
            return None;
        }
        let (q0, q1) = (
            g.q_base(ctx.isa, s0.inputs[2])?,
            g.q_base(ctx.isa, s1.inputs[2])?,
        );
        let addr0 = s0.inputs[1];
        return Some((|| {
            let mut ops = Vec::with_capacity(raw_ops.len());
            lower_scalar_slice(&raw_ops[..st0], ctx, min_regs, &mut ops)?;
            ops.push(OptOp::VecMem {
                is_store: true,
                addr: map_operand(addr0, ctx.isa, ctx.comps, min_regs)?,
                lo: g.q_loc(q0, min_regs)?,
                hi: Some(g.q_loc(q1, min_regs)?),
            });
            lower_scalar_slice(&raw_ops[st1 + 1..], ctx, min_regs, &mut ops)?;
            Ok(ops)
        })());
    }

    if m == "ldp" {
        let ld0 = raw_ops.iter().position(|p| p.op == PcodeOp::Load)?;
        let ld1 = ld0
            + 1
            + raw_ops[ld0 + 1..]
                .iter()
                .position(|p| p.op == PcodeOp::Load)?;
        if raw_ops[ld1 + 1..].iter().any(|p| p.op == PcodeOp::Load) {
            return None;
        }
        let (l0, l1) = (&raw_ops[ld0], &raw_ops[ld1]);
        let (o0, o1) = (l0.output?, l1.output?);
        if l0.target_space != Some(ctx.isa.default_space)
            || l1.target_space != Some(ctx.isa.default_space)
            || l0.inputs.len() < 2
            || l1.inputs.len() < 2
            || o0.size != 16
            || o1.size != 16
        {
            return None;
        }
        let (q0, q1) = (g.q_base(ctx.isa, o0)?, g.q_base(ctx.isa, o1)?);
        if q0 == q1 {
            return None;
        }
        let (mid_ops, sve0) = strip_sve_head(&raw_ops[ld0 + 1..ld1], ctx.isa, q0);
        if mid_ops.len() != 1 || !is_add_const(ctx.isa, &mid_ops[0], l1.inputs[1], l0.inputs[1], 16)
        {
            return None;
        }
        let (post, sve1) = strip_sve_head(&raw_ops[ld1 + 1..], ctx.isa, q1);
        if !scalar_slice_ok(&raw_ops[..ld0], ctx.isa, true)
            || !scalar_slice_ok(post, ctx.isa, false)
        {
            return None;
        }
        let addr0 = l0.inputs[1];
        return Some((|| {
            let mut ops = Vec::with_capacity(raw_ops.len());
            lower_scalar_slice(&raw_ops[..ld0], ctx, min_regs, &mut ops)?;
            ops.push(OptOp::VecMem {
                is_store: false,
                addr: map_operand(addr0, ctx.isa, ctx.comps, min_regs)?,
                lo: g.q_loc(q0, min_regs)?,
                hi: Some(g.q_loc(q1, min_regs)?),
            });
            if sve0 {
                g.emit_sve_zero(&mut ops, q0, min_regs)?;
            }
            if sve1 {
                g.emit_sve_zero(&mut ops, q1, min_regs)?;
            }
            lower_scalar_slice(post, ctx, min_regs, &mut ops)?;
            Ok(ops)
        })());
    }
    None
}
