// SPDX-License-Identifier: MIT OR Apache-2.0
//! Helper routines for Tier-2 per-instruction lowering (lazy-flag deferral, address-base
//! tracking, checked division, and rollback exits) split from `tier2_lower.rs` to keep every
//! module strictly under `1,200` LOC.

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{Block as ClifBlock, InstBuilder, Value, types};
use cranelift_frontend::{FunctionBuilder, Variable};
use gndli_sleigh::PcodeOp;

use crate::abi::{JitExitReason, ctx_off};
use crate::pcode_opt::{OptDest, OptOp, OptOperand, UndoSlot, width_mask};
use crate::tier2_alu::sext_val;
use crate::tier2_emit::{LowerEnv, emit_commit_counts, emit_mem_store, read_operand};
use crate::tier2_lazy::{LazyFlags, LazyNode};

pub(crate) fn op_dests(op: OptOp) -> [Option<OptDest>; 2] {
    match op {
        OptOp::Alu { dst, .. }
        | OptOp::SubPiece { dst, .. }
        | OptOp::LoadRam { dst, .. }
        | OptOp::LoadSpace { dst, .. }
        | OptOp::DivRem { dst, .. }
        | OptOp::UMulHi { dst, .. }
        | OptOp::Float { dst, .. }
        | OptOp::FloatExt { dst, .. } => [Some(dst), None],
        OptOp::VecFloat {
            dst: crate::pcode_opt::VecLoc::Reg(off),
            ..
        } => [
            Some(OptDest::Reg {
                offset: off,
                size: 8,
            }),
            Some(OptDest::Reg {
                offset: off + 8,
                size: 8,
            }),
        ],
        OptOp::LoadRamPair { dst_lo, dst_hi, .. } => [Some(dst_lo), Some(dst_hi)],
        OptOp::UDiv128 { dst_q, dst_r, .. } | OptOp::SDiv128 { dst_q, dst_r, .. } => {
            [Some(dst_q), Some(dst_r)]
        }
        _ => [None, None],
    }
}

pub(crate) fn body_writes_lazy_or_flag(
    body: &[OptOp],
    flag_bytes: &gndli_core::FastSet<u32>,
    lazy: &LazyFlags,
) -> bool {
    body.iter().any(|&op| {
        op_dests(op).into_iter().flatten().any(|dst| {
            let OptDest::Reg { offset, size } = dst else {
                return false;
            };
            lazy.has_reg_overlap(offset, size)
                || (0..u32::from(size)).any(|b| {
                    offset
                        .checked_add(b)
                        .is_some_and(|byte| flag_bytes.contains(&byte))
                })
        })
    })
}

fn operand_to_lazy(b: &mut FunctionBuilder<'_>, env: &mut LowerEnv, op: OptOperand) -> u16 {
    match op {
        OptOperand::Const { value, size } => env
            .lazy
            .push_node(LazyNode::Const(value & width_mask(size))),
        OptOperand::Reg { offset, size } => {
            if let Some(id) = env.lazy.lookup_exact_reg(offset, size) {
                id
            } else {
                let v = env.read_reg(b, offset, size);
                let version = env.reg_versions.get(&(offset >> 3)).copied().unwrap_or(0);
                env.lazy.push_node(LazyNode::RegVal {
                    val: v,
                    offset,
                    size,
                    version,
                })
            }
        }
        OptOperand::Unique { offset, size } => {
            if let Some(id) = env.lazy.lookup_unique(offset, size) {
                id
            } else {
                let v = read_operand(b, env, op);
                env.lazy.push_node(LazyNode::Val(v))
            }
        }
    }
}

pub(crate) fn try_defer_op(b: &mut FunctionBuilder<'_>, env: &mut LowerEnv, op: OptOp) -> bool {
    let (dst, node_id) = match op {
        OptOp::Alu {
            op: opcode,
            dst,
            lhs,
            rhs,
        } => {
            let l_id = operand_to_lazy(b, env, lhs);
            let r_id = rhs.map(|r| (operand_to_lazy(b, env, r), r.size()));
            let id = env.lazy.push_node(LazyNode::Alu {
                op: opcode,
                dst_size: dst.size(),
                lhs: l_id,
                lsize: lhs.size(),
                rhs: r_id,
            });
            (dst, id)
        }
        OptOp::SubPiece {
            dst,
            src,
            byte_offset,
        } => {
            let s_id = operand_to_lazy(b, env, src);
            let id = env.lazy.push_node(LazyNode::SubPiece {
                dst_size: dst.size(),
                src: s_id,
                byte_offset,
            });
            (dst, id)
        }
        _ => return false,
    };
    match dst {
        OptDest::Reg { offset, size } => {
            env.lazy.drop_covered(offset, size);
            if env.lazy.has_reg_overlap(offset, size) {
                env.flush_lazy_overlapping(b, offset, size);
            }
            env.lazy.defer_reg(offset, size, node_id);
        }
        OptDest::Unique { offset, size } => {
            env.addr_bases.remove(offset, size);
            env.lazy.defer_unique(offset, size, node_id);
        }
    }
    true
}

pub(super) fn track_addr_base(
    env: &mut LowerEnv,
    opcode: PcodeOp,
    dst_off: u32,
    dst_sz: u8,
    lhs: OptOperand,
    rhs: Option<OptOperand>,
) {
    let want_sz: u8 = if env.addr_mask <= u64::from(u32::MAX) {
        4
    } else {
        8
    };
    if dst_sz != want_sz || !env.ssa_uniques.contains(&(dst_off, dst_sz)) {
        env.addr_bases.remove(dst_off, dst_sz);
        return;
    }
    let sign_delta = |value: u64| -> i64 {
        if want_sz == 4 {
            i64::from(value as i32)
        } else {
            value as i64
        }
    };
    let (base_op, delta) = match (opcode, lhs, rhs) {
        (PcodeOp::Copy | PcodeOp::IntZExt, l, None) if l.size() == want_sz => (l, 0i64),
        (PcodeOp::IntAdd, l, Some(OptOperand::Const { value, size }))
            if l.size() == want_sz && size == want_sz =>
        {
            (l, sign_delta(value))
        }
        (PcodeOp::IntAdd, OptOperand::Const { value, size }, Some(r))
            if r.size() == want_sz && size == want_sz =>
        {
            (r, sign_delta(value))
        }
        (PcodeOp::IntSub, l, Some(OptOperand::Const { value, size }))
            if l.size() == want_sz && size == want_sz =>
        {
            (l, sign_delta(value).wrapping_neg())
        }
        _ => {
            env.addr_bases.remove(dst_off, dst_sz);
            return;
        }
    };
    let lhs_hint = match base_op {
        OptOperand::Unique { offset, size } => env.addr_bases.get(offset, size),
        OptOperand::Reg { offset, size } if size == want_sz => Some((offset, 0)),
        _ => None,
    };
    env.addr_bases.remove(dst_off, dst_sz);
    if let Some((base_reg_off, prev_disp)) = lhs_hint
        && let Some(new_disp) = prev_disp.checked_add(delta)
    {
        env.addr_bases
            .insert(dst_off, dst_sz, base_reg_off, new_disp);
    }
}

pub(super) fn addr_base_hint(env: &LowerEnv, addr: OptOperand) -> Option<(u32, i64)> {
    let want_sz: u8 = if env.addr_mask <= u64::from(u32::MAX) {
        4
    } else {
        8
    };
    if addr.size() != want_sz {
        return None;
    }
    match addr {
        OptOperand::Reg { offset, size } if size == want_sz => Some((offset, 0)),
        OptOperand::Unique { offset, size } => env.addr_bases.get(offset, size),
        _ => None,
    }
}

pub(super) fn emit_div_rem_checked(
    b: &mut FunctionBuilder<'_>,
    opcode: PcodeOp,
    a: Value,
    lsize: u8,
    c: Value,
    rsize: u8,
    bail_blk: ClifBlock,
) -> Value {
    if matches!(opcode, PcodeOp::IntSDiv | PcodeOp::IntSRem) {
        let sign = (1u64 << (u32::from(lsize) * 8 - 1)) as i64;
        let all_ones = width_mask(rsize) as i64;
        let is_min = b.ins().icmp_imm_s(IntCC::Equal, a, sign);
        let is_m1 = b.ins().icmp_imm_s(IntCC::Equal, c, all_ones);
        let ovf = b.ins().band(is_min, is_m1);
        let safe_blk = b.create_block();
        b.ins().brif(ovf, bail_blk, &[], safe_blk, &[]);
        b.switch_to_block(safe_blk);
        let sa = sext_val(b, a, lsize);
        let sc = sext_val(b, c, rsize);
        if opcode == PcodeOp::IntSDiv {
            b.ins().sdiv(sa, sc)
        } else {
            b.ins().srem(sa, sc)
        }
    } else if opcode == PcodeOp::IntDiv {
        b.ins().udiv(a, c)
    } else {
        b.ins().urem(a, c)
    }
}

pub(super) struct RollbackExit<'a> {
    pub(super) fault_lazy: &'a LazyFlags,
    pub(super) undo_vars: &'a [(UndoSlot, Variable)],
    pub(super) shadow_undo_vars: &'a [(UndoSlot, Variable)],
    pub(super) blk: ClifBlock,
    pub(super) inst_pc: u64,
    pub(super) retired_before: u64,
    pub(super) forced_reason: Option<JitExitReason>,
}

pub(super) fn emit_rollback_exit(
    b: &mut FunctionBuilder<'_>,
    env: &LowerEnv,
    info: RollbackExit<'_>,
) {
    b.switch_to_block(info.blk);
    // Order matters: flush pinned buckets, then flush pre-instruction deferred flags on top, then
    // restore pre-instruction undo slots in reverse order.
    env.flush_pinned(b);
    env.flush_shadow_ignoring_deferred(b);
    if let Some(sh) = &env.shadow {
        for &(slot, svar) in info.shadow_undo_vars.iter().rev() {
            let old_sh = b.use_var(svar);
            sh.write_reg_mem(b, env.ctx_ptr, slot.reg_offset, slot.size, old_sh);
        }
    }
    if let Some(tail_blk) = env.shared_tail_blk {
        if !info.fault_lazy.is_empty() || !info.undo_vars.is_empty() {
            let rp = env.load_regs_ptr(b);
            if !info.fault_lazy.is_empty() {
                info.fault_lazy.flush_to_mem(b, rp, env.flags.regs);
            }
            for &(slot, var) in info.undo_vars.iter().rev() {
                let old_val = b.use_var(var);
                emit_mem_store(
                    b,
                    env.flags.regs,
                    rp,
                    slot.reg_offset as i32,
                    old_val,
                    slot.size,
                );
            }
        }
        let pc_val = b.ins().iconst(types::I64, info.inst_pc as i64);
        let ctx_w0 = b.ins().iconst(types::I32, i64::from(env.entry_ctx_w0));
        let code = if let Some(reason) = info.forced_reason {
            b.ins().iconst(types::I32, reason as i64)
        } else {
            b.ins().load(
                types::I32,
                env.flags.vm,
                env.ctx_ptr,
                ctx_off::EXIT_REASON as i32,
            )
        };
        let cur_budget = b.use_var(env.budget_var);
        let new_budget = if info.retired_before == 0 {
            cur_budget
        } else {
            b.ins()
                .iadd_imm_s(cur_budget, -(info.retired_before as i64))
        };
        b.ins().jump(
            tail_blk,
            &[
                cranelift_codegen::ir::BlockArg::Value(pc_val),
                cranelift_codegen::ir::BlockArg::Value(ctx_w0),
                cranelift_codegen::ir::BlockArg::Value(code),
                cranelift_codegen::ir::BlockArg::Value(new_budget),
            ],
        );
        return;
    }
    let rp = env.load_regs_ptr(b);
    info.fault_lazy.flush_to_mem(b, rp, env.flags.regs);
    for &(slot, var) in info.undo_vars.iter().rev() {
        let old_val = b.use_var(var);
        emit_mem_store(
            b,
            env.flags.regs,
            rp,
            slot.reg_offset as i32,
            old_val,
            slot.size,
        );
    }
    let _rem = emit_commit_counts(b, env, info.retired_before);
    let pc_val = b.ins().iconst(types::I64, info.inst_pc as i64);
    b.ins()
        .store(env.flags.vm, pc_val, env.ctx_ptr, ctx_off::NEXT_PC as i32);
    let ctx_w0 = b.ins().iconst(types::I32, i64::from(env.entry_ctx_w0));
    b.ins().store(
        env.flags.vm,
        ctx_w0,
        env.ctx_ptr,
        ctx_off::NEXT_CTX_W0 as i32,
    );
    let code = if let Some(reason) = info.forced_reason {
        let c = b.ins().iconst(types::I32, reason as i64);
        b.ins()
            .store(env.flags.vm, c, env.ctx_ptr, ctx_off::EXIT_REASON as i32);
        c
    } else {
        b.ins().load(
            types::I32,
            env.flags.vm,
            env.ctx_ptr,
            ctx_off::EXIT_REASON as i32,
        )
    };
    b.ins().return_(&[code]);
}
