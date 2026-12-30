//! Fused lowering of consecutive single-guard predicated-skip instructions (e.g. ARM
//! `strlt r12, [r3, #-4]; strlt r1, [r3, #0]` and x86 `cmovcc` pairs) under a single shared
//! guard branch while preserving exact per-instruction `pc`, `insn_index`, rollback, and SMC
//! semantics via [`crate::tier2_lower::lower_inst`].

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{InstBuilder, SourceLoc, types};
use cranelift_frontend::FunctionBuilder;

use crate::pcode_opt::{OptDest, OptInst, OptInstKind, OptOp, OptOperand};
use crate::pcode_passes::{compute_deferrable_ops, single_guard_skip_idx};
use crate::tier2_alu::{emit_alu, mask_val};
use crate::tier2_emit::{LowerEnv, collect_ssa_uniques, read_operand, write_dest};
use crate::tier2_lower::{body_writes_lazy_or_flag, lower_inst, op_dests, try_defer_op};
use crate::tier2_mem::invalidate_cached_reg;

/// Fuses `2..=4` consecutive single-guard predicated-skip instructions sharing an identical
/// pure condition prefix under one branch. Returns the number of instructions consumed (`0` if
/// not fusible).
pub(crate) fn try_lower_pred_run(
    b: &mut FunctionBuilder<'_>,
    env: &mut LowerEnv,
    insts: &[OptInst],
    start: usize,
    stop: usize,
    mut inst_meta: Option<&mut Vec<(u64, u16)>>,
) -> usize {
    if env.shadow.is_some() || stop.saturating_sub(start) < 2 {
        return 0;
    }
    let OptInstKind::Ops { ops: ops0, .. } = &insts[start].kind else {
        return 0;
    };
    let Some(g) = single_guard_skip_idx(ops0) else {
        return 0;
    };
    let OptOp::CBranch { cond: cond0, .. } = ops0[g] else {
        return 0;
    };
    let prefix = &ops0[..g];
    if !prefix.iter().all(|op| {
        matches!(
            op,
            OptOp::Alu {
                dst: OptDest::Unique { .. },
                ..
            } | OptOp::SubPiece {
                dst: OptDest::Unique { .. },
                ..
            }
        )
    }) {
        return 0;
    }
    let mut guard_regs: Vec<(u32, u8)> = Vec::new();
    let mut push_op_reg = |op: OptOperand| {
        if let OptOperand::Reg { offset, size } = op {
            guard_regs.push((offset, size));
        }
    };
    for &op in prefix {
        match op {
            OptOp::Alu { lhs, rhs, .. } => {
                push_op_reg(lhs);
                if let Some(r) = rhs {
                    push_op_reg(r);
                }
            }
            OptOp::SubPiece { src, .. } => push_op_reg(src),
            _ => {}
        }
    }
    push_op_reg(cond0);

    let mut run_len = 0usize;
    let ctx0 = insts[start].next_ctx_w0;
    let limit = stop.min(start + 4);
    for inst in &insts[start..limit] {
        if inst.next_ctx_w0 != ctx0 {
            break;
        }
        let OptInstKind::Ops { ops, .. } = &inst.kind else {
            break;
        };
        if single_guard_skip_idx(ops) != Some(g) || ops.len() <= g + 1 || &ops[..g] != prefix {
            break;
        }
        if !matches!(ops[g], OptOp::CBranch { cond, .. } if cond == cond0) {
            break;
        }
        let body = &ops[g + 1..];
        if body_writes_lazy_or_flag(body, &env.flag_bytes, &env.lazy)
            || body_writes_any_reg(body, &guard_regs)
            || body_reads_prefix_uniques(prefix, body)
        {
            break;
        }
        run_len += 1;
    }
    if run_len < 2 {
        return 0;
    }

    // Evaluate the shared pure guard prefix once in the dominating block.
    env.unique_vars.clear();
    env.addr_bases.clear();
    env.lazy.clear_uniques();
    let guard_slice = &ops0[..=g];
    env.ssa_uniques = collect_ssa_uniques(guard_slice);
    if env.lazy.is_near_full() {
        env.flush_lazy_regs_only(b);
    }
    let deferrable = compute_deferrable_ops(guard_slice, &env.ssa_uniques, &env.flag_bytes);
    for (i, &op) in prefix.iter().enumerate() {
        if deferrable[i] && !env.lazy.is_near_full() && try_defer_op(b, env, op) {
            continue;
        }
        match op {
            OptOp::Alu {
                op: opcode,
                dst,
                lhs,
                rhs,
            } => {
                let res = emit_alu(b, env, opcode, dst.size(), lhs, rhs);
                write_dest(b, env, dst, res);
            }
            OptOp::SubPiece {
                dst,
                src,
                byte_offset,
            } => {
                let shift = i64::from(byte_offset) * 8;
                let res = if shift >= 64 {
                    b.ins().iconst(types::I64, 0)
                } else {
                    let v = read_operand(b, env, src);
                    let shifted = if shift > 0 {
                        b.ins().ushr_imm_s(v, shift)
                    } else {
                        v
                    };
                    mask_val(b, shifted, dst.size())
                };
                write_dest(b, env, dst, res);
            }
            _ => {}
        }
    }
    let cond_val = read_operand(b, env, cond0);
    env.flush_reg_cache(b);
    let skip_cond = b.ins().icmp_imm_s(IntCC::NotEqual, cond_val, 0);
    let skip_blk = b.create_block();
    let taken_blk = b.create_block();
    let saved_lazy = env.lazy.clone();
    let saved_tlb = env.tlb_cache.clone();
    b.ins().brif(skip_cond, skip_blk, &[], taken_blk, &[]);

    b.switch_to_block(taken_blk);
    let mut body_written: Vec<(u32, u8)> = Vec::new();
    for inst in &insts[start..start + run_len] {
        let OptInstKind::Ops {
            ops,
            undo_slots,
            has_store,
            may_fault,
        } = &inst.kind
        else {
            break;
        };
        let body = &ops[g + 1..];
        for &op in body {
            for dst in op_dests(op).into_iter().flatten() {
                if let OptDest::Reg { offset, size } = dst {
                    body_written.push((offset, size));
                }
            }
        }
        if let Some(meta) = inst_meta.as_deref_mut() {
            meta.push((inst.pc, inst.insn_index));
            b.set_srcloc(SourceLoc::new(meta.len() as u32));
        }
        let synthetic = OptInst {
            pc: inst.pc,
            fallthrough_pc: inst.fallthrough_pc,
            insn_index: inst.insn_index,
            next_ctx_w0: inst.next_ctx_w0,
            kind: OptInstKind::Ops {
                ops: body.to_vec(),
                undo_slots: undo_slots.clone(),
                has_store: *has_store,
                may_fault: *may_fault,
            },
        };
        let _term = lower_inst(b, env, &synthetic);
    }
    env.flush_reg_cache(b);
    b.ins().jump(skip_blk, &[]);

    b.switch_to_block(skip_blk);
    env.reg_cache.entries.clear();
    env.lazy = saved_lazy;
    env.lazy.clear_uniques();
    let mut restored_tlb = saved_tlb;
    for (offset, size) in body_written {
        invalidate_cached_reg(&mut restored_tlb, offset, size);
    }
    env.tlb_cache = restored_tlb;
    run_len
}

fn body_writes_any_reg(body: &[OptOp], regs: &[(u32, u8)]) -> bool {
    body.iter().any(|&op| {
        op_dests(op).into_iter().flatten().any(|dst| {
            let OptDest::Reg { offset, size } = dst else {
                return false;
            };
            let end = offset.saturating_add(u32::from(size));
            regs.iter()
                .any(|&(ro, rs)| offset < ro.saturating_add(u32::from(rs)) && end > ro)
        })
    })
}

fn body_reads_prefix_uniques(prefix: &[OptOp], body: &[OptOp]) -> bool {
    let mut defs: Vec<(u32, u8)> = Vec::new();
    for &op in prefix {
        for dst in op_dests(op).into_iter().flatten() {
            if let OptDest::Unique { offset, size } = dst {
                defs.push((offset, size));
            }
        }
    }
    if defs.is_empty() {
        return false;
    }
    let hits = |operand: OptOperand| -> bool {
        let OptOperand::Unique { offset, size } = operand else {
            return false;
        };
        let end = offset.saturating_add(u32::from(size));
        defs.iter()
            .any(|&(doff, dsz)| offset < doff.saturating_add(u32::from(dsz)) && end > doff)
    };
    body.iter().any(|&op| match op {
        OptOp::Alu { lhs, rhs, .. } => hits(lhs) || rhs.is_some_and(hits),
        OptOp::SubPiece { src, .. } => hits(src),
        OptOp::LoadRam { addr, .. }
        | OptOp::LoadRamPair { addr, .. }
        | OptOp::LoadSpace { addr, .. } => hits(addr),
        OptOp::StoreRam { addr, val } | OptOp::StoreSpace { addr, val, .. } => {
            hits(addr) || hits(val)
        }
        OptOp::StoreRamPair { addr, lo, hi } => hits(addr) || hits(lo) || hits(hi),
        OptOp::StoreRamQuad { addr, words } => hits(addr) || words.iter().copied().any(hits),
        OptOp::ZeroCacheLine { addr } => hits(addr),
        OptOp::StoreRamSpan {
            addr,
            src_unique,
            byte_len,
        } => {
            let span_end = src_unique.saturating_add(u32::from(byte_len));
            hits(addr)
                || defs.iter().any(|&(doff, dsz)| {
                    src_unique < doff.saturating_add(u32::from(dsz)) && span_end > doff
                })
        }
        OptOp::DivRem { lhs, rhs, .. } | OptOp::UMulHi { lhs, rhs, .. } => hits(lhs) || hits(rhs),
        OptOp::UDiv128 { lo, hi, div, .. } | OptOp::SDiv128 { lo, hi, div, .. } => {
            hits(lo) || hits(hi) || hits(div)
        }
        OptOp::BailIfNonZero { cond } => hits(cond),
        OptOp::Float { lhs, rhs, .. } => hits(lhs) || rhs.is_some_and(hits),
        OptOp::FloatExt { a, b, c, .. } => hits(a) || b.is_some_and(hits) || c.is_some_and(hits),
        OptOp::VecFloat { kind, a, b, c, .. } => {
            let hits_v = |loc: crate::pcode_opt::VecLoc| match loc {
                crate::pcode_opt::VecLoc::Unique(uo) => defs.iter().any(|&(doff, dsz)| {
                    uo < doff.saturating_add(u32::from(dsz)) && uo.saturating_add(16) > doff
                }),
                crate::pcode_opt::VecLoc::Reg(_) => false,
            };
            (kind != crate::pcode_opt::VecFloatKind::Zero && hits_v(a))
                || b.is_some_and(hits_v)
                || c.is_some_and(hits_v)
        }
        OptOp::CBranch { cond, .. } => hits(cond),
        OptOp::BranchInd { target } => hits(target),
        OptOp::ArmBranchInd { target, tmode, .. } => hits(target) || hits(tmode),
        OptOp::Branch { .. } => false,
    })
}
