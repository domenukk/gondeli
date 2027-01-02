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

pub(crate) fn op_dests(op: OptOp) -> [Option<OptDest>; 4] {
    crate::pcode_types::opt_op_dests(op)
}

/// Returns `true` when any op in `ops` requires a host SIMD/FP capability absent from `caps`.
pub(crate) fn ops_need_missing_host_cap(
    ops: &[OptOp],
    caps: crate::tier2_fp_ext::HostFpCaps,
) -> bool {
    ops.iter().any(|op| match *op {
        OptOp::VecInt { .. } => !caps.has_simd128 || !caps.has_round,
        OptOp::VecFloat { kind, .. } => {
            !caps.has_simd128
                || (matches!(kind, crate::pcode_opt::VecFloatKind::Fma { .. }) && !caps.has_fma)
        }
        OptOp::VecMem { .. } => !caps.has_simd128,
        OptOp::FloatExt {
            kind: crate::pcode_opt::FloatExtKind::Fma { .. },
            ..
        } => !caps.has_fma,
        OptOp::RvvOp { kind, .. } => {
            !caps.has_simd128
                && !matches!(
                    kind,
                    crate::pcode_opt::RvvOpKind::Vle { .. }
                        | crate::pcode_opt::RvvOpKind::Vse { .. }
                )
        }
        _ => false,
    })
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

#[inline]
pub(super) fn reg_width_of(addr_mask: u64) -> u32 {
    if addr_mask <= u64::from(u32::MAX) {
        4
    } else {
        8
    }
}

pub(super) fn lower_alu_op(
    b: &mut FunctionBuilder<'_>,
    env: &mut LowerEnv,
    opcode: PcodeOp,
    dst: OptDest,
    lhs: OptOperand,
    rhs: Option<OptOperand>,
) {
    let res = crate::tier2_alu::emit_alu(b, env, opcode, dst.size(), lhs, rhs);
    if let OptDest::Unique { offset, size } = dst {
        track_addr_base(env, opcode, offset, size, lhs, rhs);
    }
    crate::tier2_emit::write_dest(b, env, dst, res);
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

pub(super) struct Tier2FastSysregArgs {
    pub(super) kind: crate::pcode_types::FastSysregKind,
    pub(super) cap_mask: u32,
    pub(super) dst: Option<OptDest>,
    pub(super) val: Option<OptOperand>,
    pub(super) retired_before: u64,
    pub(super) bail_blk: ClifBlock,
}

pub(super) fn emit_tier2_fast_sysreg(
    b: &mut FunctionBuilder<'_>,
    env: &mut LowerEnv,
    args: Tier2FastSysregArgs,
) {
    use crate::abi::{fast_sysreg_off, shadow_frame_off};
    use crate::pcode_types::FastSysregKind;
    use crate::tier2_emit::write_dest;

    env.flush_dirty_reg_cache(b);
    let fs_ptr = b.ins().load(
        env.ptr_ty,
        env.flags.vm_ro,
        env.ctx_ptr,
        shadow_frame_off::FAST_SYSREGS_PTR as i32,
    );
    let is_null = b.ins().icmp_imm_s(IntCC::Equal, fs_ptr, 0);
    let chk_blk = b.create_block();
    b.ins().brif(is_null, args.bail_blk, &[], chk_blk, &[]);

    b.switch_to_block(chk_blk);
    let enable = b.ins().load(
        types::I32,
        env.flags.vm,
        fs_ptr,
        fast_sysreg_off::ENABLE_MASK as i32,
    );
    let cap_i64 = i64::from(args.cap_mask);
    let masked = b.ins().band_imm_s(enable, cap_i64);
    let cap_ok = b.ins().icmp_imm_s(IntCC::Equal, masked, cap_i64);
    let run_blk = b.create_block();
    b.ins().brif(cap_ok, run_blk, &[], args.bail_blk, &[]);

    b.switch_to_block(run_blk);
    let write_masked = |b: &mut FunctionBuilder<'_>, env: &mut LowerEnv, d: OptDest, v: Value| {
        let out = if d.size() < 8 {
            b.ins().band_imm_s(v, width_mask(d.size()) as i64)
        } else {
            v
        };
        write_dest(b, env, d, out);
    };
    match args.kind {
        FastSysregKind::CheckCap => {}
        FastSysregKind::ReadSlot { slot } => {
            let off = (fast_sysreg_off::REGS + usize::from(slot) * 8) as i32;
            let val = b.ins().load(types::I64, env.flags.vm, fs_ptr, off);
            if let Some(d) = args.dst {
                write_masked(b, env, d, val);
            }
        }
        FastSysregKind::WriteSlot { slot } => {
            if let Some(v_op) = args.val {
                let v = read_operand(b, env, v_op);
                let off = (fast_sysreg_off::REGS + usize::from(slot) * 8) as i32;
                b.ins().store(env.flags.vm, v, fs_ptr, off);
                let dirty = b.ins().load(
                    types::I32,
                    env.flags.vm,
                    fs_ptr,
                    fast_sysreg_off::DIRTY_MASK as i32,
                );
                let next_dirty = b.ins().bor_imm_s(dirty, 1i64 << slot);
                b.ins().store(
                    env.flags.vm,
                    next_dirty,
                    fs_ptr,
                    fast_sysreg_off::DIRTY_MASK as i32,
                );
            }
        }
        FastSysregKind::ReadCntfrq => {
            let val = b.ins().load(
                types::I64,
                env.flags.vm_ro,
                fs_ptr,
                fast_sysreg_off::CNTFRQ as i32,
            );
            if let Some(d) = args.dst {
                write_masked(b, env, d, val);
            }
        }
        FastSysregKind::ReadCounter { sub_cntvoff } => {
            let end_ticks = b.ins().load(
                types::I64,
                env.flags.vm_ro,
                env.ctx_ptr,
                shadow_frame_off::COUNTER_END_TICKS as i32,
            );
            let cur_budget = b.use_var(env.budget_var);
            let mut ticks = b.ins().isub(end_ticks, cur_budget);
            if args.retired_before > 0 {
                ticks = b.ins().iadd_imm_s(ticks, args.retired_before as i64);
            }
            if sub_cntvoff {
                let cntvoff = b.ins().load(
                    types::I64,
                    env.flags.vm,
                    fs_ptr,
                    fast_sysreg_off::CNTVOFF as i32,
                );
                ticks = b.ins().isub(ticks, cntvoff);
            }
            if let Some(d) = args.dst {
                write_masked(b, env, d, ticks);
            }
        }
    }
}

pub(super) fn sync_insns_for_callother_inline(b: &mut FunctionBuilder<'_>, env: &LowerEnv) {
    if !env.pinned_abi.is_active() {
        return;
    }
    let base = b.ins().load(
        types::I64,
        env.flags.vm_ro,
        env.ctx_ptr,
        crate::abi::shadow_frame_off::BASE_COUNTER_TICKS as i32,
    );
    let end = b.ins().load(
        types::I64,
        env.flags.vm_ro,
        env.ctx_ptr,
        crate::abi::shadow_frame_off::COUNTER_END_TICKS as i32,
    );
    let init_budget = b.ins().isub(end, base);
    let entry_budget = b.ins().load(
        types::I64,
        env.flags.vm,
        env.ctx_ptr,
        ctx_off::ICOUNT_BUDGET as i32,
    );
    let prior_exec = b.ins().isub(init_budget, entry_budget);
    b.ins().store(
        env.flags.vm,
        prior_exec,
        env.ctx_ptr,
        ctx_off::INSNS_EXECUTED as i32,
    );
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

pub(super) struct InstExitBlocks<'a> {
    pub(super) fault_blk_opt: Option<ClifBlock>,
    pub(super) bail_blk_opt: Option<ClifBlock>,
    pub(super) direct_smc_opt: Option<(ClifBlock, LazyFlags)>,
    pub(super) fault_lazy: &'a LazyFlags,
    pub(super) undo_vars: &'a [(UndoSlot, Variable)],
    pub(super) shadow_undo_vars: &'a [(UndoSlot, Variable)],
    pub(super) inst_pc: u64,
    pub(super) fallthrough_pc: u64,
    pub(super) next_ctx_w0: u32,
    pub(super) retired_before: u64,
    pub(super) retired_after: u64,
    pub(super) saved_cont: Option<ClifBlock>,
}

pub(super) fn emit_inst_exit_blocks(
    b: &mut FunctionBuilder<'_>,
    env: &LowerEnv,
    exits: InstExitBlocks<'_>,
) {
    if let Some((smc_blk, smc_lazy)) = exits.direct_smc_opt {
        b.switch_to_block(smc_blk);
        crate::tier2_emit::emit_const_exit(
            b,
            env,
            &smc_lazy,
            exits.fallthrough_pc,
            exits.next_ctx_w0,
            JitExitReason::Smc,
            exits.retired_after,
        );
    }
    if let Some(fault_blk) = exits.fault_blk_opt {
        emit_rollback_exit(
            b,
            env,
            RollbackExit {
                fault_lazy: exits.fault_lazy,
                undo_vars: exits.undo_vars,
                shadow_undo_vars: exits.shadow_undo_vars,
                blk: fault_blk,
                inst_pc: exits.inst_pc,
                retired_before: exits.retired_before,
                forced_reason: None,
            },
        );
    }
    if let Some(bail_blk) = exits.bail_blk_opt {
        emit_rollback_exit(
            b,
            env,
            RollbackExit {
                fault_lazy: exits.fault_lazy,
                undo_vars: exits.undo_vars,
                shadow_undo_vars: exits.shadow_undo_vars,
                blk: bail_blk,
                inst_pc: exits.inst_pc,
                retired_before: exits.retired_before,
                forced_reason: Some(JitExitReason::BailoutToInterp),
            },
        );
    }
    if let Some(cont) = exits.saved_cont {
        b.switch_to_block(cont);
    }
}

/// Algebraic simplifier for single ALU `OptOp`s shared by post-trace optimization passes.
pub(crate) fn simplify_alu_op(
    k: gndli_sleigh::PcodeOp,
    dst: crate::pcode_opt::OptDest,
    nl: crate::pcode_opt::OptOperand,
    nr: Option<crate::pcode_opt::OptOperand>,
    uniq_bools: &[(u32, u8)],
) -> crate::pcode_opt::OptOp {
    use crate::pcode_opt::{OptOp, OptOperand, width_mask};
    use gndli_sleigh::PcodeOp;
    let dsz = dst.size();
    let dm = width_mask(dsz);
    let copy_op = |lhs| OptOp::Alu {
        op: PcodeOp::Copy,
        dst,
        lhs,
        rhs: None,
    };
    let copy_k = |value| copy_op(OptOperand::Const { value, size: dsz });
    if let OptOperand::Const {
        value: lv,
        size: ls,
    } = nl
    {
        let rv = match nr {
            None => Some(None),
            Some(OptOperand::Const { value: v, size: s }) => Some(Some((v & width_mask(s), s))),
            Some(_) => None,
        };
        if let Some(rv) = rv
            && let Some(res) =
                crate::code_paging::eval_const_alu(k, lv & width_mask(ls), ls, rv, dsz)
        {
            return copy_k(res);
        }
    }
    let comm = matches!(
        k,
        PcodeOp::IntAdd
            | PcodeOp::IntAnd
            | PcodeOp::IntOr
            | PcodeOp::IntXor
            | PcodeOp::IntEqual
            | PcodeOp::IntNotEqual
            | PcodeOp::BoolAnd
            | PcodeOp::BoolOr
            | PcodeOp::BoolXor
            | PcodeOp::IntCarry
            | PcodeOp::IntSCarry
    );
    let (l, r) = if comm
        && matches!(nl, OptOperand::Const { .. })
        && let Some(rv) = nr
        && !matches!(rv, OptOperand::Const { .. })
    {
        (rv, Some(nl))
    } else {
        (nl, nr)
    };
    let bool_norm = |src: OptOperand| {
        if matches!(src, OptOperand::Unique { offset, size } if uniq_bools.contains(&(offset, size)))
            && src.size() == dsz
        {
            copy_op(src)
        } else {
            OptOp::Alu {
                op: PcodeOp::IntNotEqual,
                dst,
                lhs: src,
                rhs: Some(OptOperand::Const {
                    value: 0,
                    size: src.size(),
                }),
            }
        }
    };
    match (k, l, r) {
        (PcodeOp::IntZExt, src, None)
        | (
            PcodeOp::IntAdd | PcodeOp::IntSub | PcodeOp::IntOr | PcodeOp::IntXor,
            src,
            Some(OptOperand::Const { value: 0, .. }),
        ) if src.size() == dsz => copy_op(src),
        (
            PcodeOp::IntAnd
            | PcodeOp::IntLess
            | PcodeOp::IntSBorrow
            | PcodeOp::IntCarry
            | PcodeOp::IntSCarry
            | PcodeOp::BoolAnd,
            _,
            Some(OptOperand::Const { value: 0, .. }),
        ) => copy_k(0),
        (PcodeOp::IntAnd, src, Some(OptOperand::Const { value, size }))
            if (value & width_mask(size)) == dm && src.size() == dsz =>
        {
            copy_op(src)
        }
        (PcodeOp::IntLessEqual, OptOperand::Const { value: 0, .. }, Some(_)) => copy_k(1),
        (PcodeOp::BoolOr, _, Some(OptOperand::Const { value, size }))
            if (value & width_mask(size)) != 0 =>
        {
            copy_k(1)
        }
        (PcodeOp::BoolAnd, src, Some(OptOperand::Const { value, size }))
            if (value & width_mask(size)) != 0 =>
        {
            bool_norm(src)
        }
        (PcodeOp::BoolOr, src, Some(OptOperand::Const { value: 0, .. })) => bool_norm(src),
        _ => OptOp::Alu {
            op: k,
            dst,
            lhs: l,
            rhs: r,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cranelift_codegen::Context;
    use cranelift_codegen::ir::{AbiParam, Signature, UserFuncName};
    use cranelift_codegen::settings::{self, Configurable};
    use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
    use gndli_core::new_fast_set;
    use gndli_sleigh::ContextState;

    use crate::pcode_opt::{
        FpArchFlavor, FpMinMaxStyle, OptBlock, OptInst, OptInstKind, VecFloatKind, VecFpShape,
        VecIntDest, VecIntElem, VecIntKind, VecLoc,
    };
    use crate::superblock::{SuperBlock, SuperBlockNode};
    use crate::tier2_cranelift::{BuildSbAbi, build_superblock_function};
    use crate::tier2_emit::compute_pin_plan_superblock;
    use crate::tier2_fp_ext::HostFpCaps;

    #[test]
    fn vec_mem_load_dests_and_undo_cover_lo_and_hi() {
        let load32 = OptOp::VecMem {
            is_store: false,
            addr: OptOperand::Reg { offset: 0, size: 8 },
            lo: VecLoc::Reg(0x1200),
            hi: Some(VecLoc::Reg(0x1210)),
        };
        let store32 = OptOp::VecMem {
            is_store: true,
            addr: OptOperand::Reg { offset: 0, size: 8 },
            lo: VecLoc::Reg(0x1200),
            hi: Some(VecLoc::Reg(0x1210)),
        };
        let expected_dests = [
            Some(OptDest::Reg {
                offset: 0x1200,
                size: 8,
            }),
            Some(OptDest::Reg {
                offset: 0x1208,
                size: 8,
            }),
            Some(OptDest::Reg {
                offset: 0x1210,
                size: 8,
            }),
            Some(OptDest::Reg {
                offset: 0x1218,
                size: 8,
            }),
        ];
        assert_eq!(op_dests(load32), expected_dests);
        assert_eq!(op_dests(store32), [None, None, None, None]);

        let ops = [
            load32,
            OptOp::LoadRam {
                dst: OptDest::Reg { offset: 8, size: 8 },
                addr: OptOperand::Reg { offset: 0, size: 8 },
            },
        ];
        let mut min_regs = 0usize;
        let undo = crate::pcode_passes::collect_undo_slots(&ops, false, &mut min_regs)
            .expect("collect_undo_slots");
        let expected_undo: Vec<UndoSlot> = [0x1200u32, 0x1208, 0x1210, 0x1218]
            .into_iter()
            .map(|reg_offset| UndoSlot {
                reg_offset,
                size: 8,
            })
            .collect();
        assert_eq!(undo, expected_undo);

        let mut min_regs_q = 0usize;
        let undo_q =
            crate::direct_ram::span_coalesce::collect_undo_slots_qword(&ops[..1], &mut min_regs_q)
                .expect("collect_undo_slots_qword");
        assert_eq!(undo_q, expected_undo);
        assert!(min_regs_q >= 0x1220);
    }

    #[test]
    fn unsupported_host_cap_bailout_preserves_deferred_lazy_flags() {
        let mut fb = settings::builder();
        fb.set("is_pic", "true").expect("pic");
        let isa = cranelift_native::builder()
            .expect("native isa")
            .finish(settings::Flags::new(fb))
            .expect("finish isa");
        let ptr_ty = isa.pointer_type();
        let cc = isa.default_call_conv();

        let make_sb = |simd_op: OptOp| -> SuperBlock {
            let mut flag_bytes = new_fast_set();
            flag_bytes.insert(0x206);
            let inst0 = OptInst {
                pc: 0x1000,
                fallthrough_pc: 0x1004,
                insn_index: 0,
                next_ctx_w0: 0,
                kind: OptInstKind::Ops {
                    ops: vec![OptOp::Alu {
                        op: PcodeOp::IntEqual,
                        dst: OptDest::Reg {
                            offset: 0x206,
                            size: 1,
                        },
                        lhs: OptOperand::Reg { offset: 0, size: 8 },
                        rhs: Some(OptOperand::Reg { offset: 8, size: 8 }),
                    }],
                    undo_slots: Vec::new(),
                    has_store: false,
                    may_fault: false,
                },
            };
            let inst1 = OptInst {
                pc: 0x1004,
                fallthrough_pc: 0x1008,
                insn_index: 1,
                next_ctx_w0: 0,
                kind: OptInstKind::Ops {
                    ops: vec![simd_op],
                    undo_slots: Vec::new(),
                    has_store: false,
                    may_fault: false,
                },
            };
            let opt = OptBlock {
                entry_pc: 0x1000,
                fallthrough_pc: 0x1008,
                entry_ctx: ContextState::default(),
                fallthrough_ctx_w0: 0,
                byte_len: 8,
                min_regs_bytes: 0x1300,
                min_unique_bytes: 64,
                addr_mask: u64::MAX,
                raw_op_count: 2,
                opt_op_count: 2,
                insts: vec![inst0, inst1],
                direct_targets: Vec::new(),
                has_compilable_prefix: true,
            };
            SuperBlock {
                entry_pc: 0x1000,
                entry_ctx: ContextState::default(),
                addr_mask: u64::MAX,
                nodes: vec![SuperBlockNode {
                    opt,
                    dead_in_local: new_fast_set(),
                    load_prefix_len: 0,
                    dead_after_load_prefix: new_fast_set(),
                    in_edge_count: 1,
                    loop_weight: 1,
                    entry_budget: 2,
                    hoist_forward_budget: false,
                    rpo_pos: 0,
                    succs: Vec::new(),
                    can_fallthrough_same_ctx: true,
                }],
                rpo: vec![0],
                total_opt_ops: 2,
                min_regs_bytes: 0x1300,
                min_unique_bytes: 64,
                has_load_ram: false,
                has_store_ram: false,
                has_float: false,
                has_callother_inline: false,
                has_rvv: false,
                strict_fp: false,
                needs_smc_var: false,
                needs_unique_ptr: false,
                needs_unique_ptr_for_shadow: false,
                covered_ranges: vec![(0x1000, 8)],
                primary_byte_len: 8,
                flag_bytes,
            }
        };

        let cases = [
            (
                "vec_int_no_round",
                OptOp::VecInt {
                    kind: VecIntKind::Add(VecIntElem::B1),
                    dst: VecIntDest::Vec(VecLoc::Reg(0x1200)),
                    a: VecLoc::Reg(0x1240),
                    b: Some(VecLoc::Reg(0x1280)),
                    c: None,
                    scalar: None,
                },
                HostFpCaps {
                    has_fma: false,
                    has_round: false,
                    has_simd128: true,
                },
            ),
            (
                "vec_int_no_simd",
                OptOp::VecInt {
                    kind: VecIntKind::Add(VecIntElem::B1),
                    dst: VecIntDest::Vec(VecLoc::Reg(0x1200)),
                    a: VecLoc::Reg(0x1240),
                    b: Some(VecLoc::Reg(0x1280)),
                    c: None,
                    scalar: None,
                },
                HostFpCaps {
                    has_fma: false,
                    has_round: false,
                    has_simd128: false,
                },
            ),
            (
                "vec_float_no_simd",
                OptOp::VecFloat {
                    kind: VecFloatKind::MinMax {
                        is_max: true,
                        style: FpMinMaxStyle::X86,
                    },
                    shape: VecFpShape::F32x4,
                    flavor: FpArchFlavor::X86,
                    dst: VecLoc::Reg(0x1200),
                    a: VecLoc::Reg(0x1240),
                    b: Some(VecLoc::Reg(0x1280)),
                    c: None,
                },
                HostFpCaps {
                    has_fma: false,
                    has_round: false,
                    has_simd128: false,
                },
            ),
        ];

        for (label, simd_op, caps) in cases {
            let sb = make_sb(simd_op);
            let pin_plan = compute_pin_plan_superblock(&sb);
            let mut ctx = Context::new();
            let mut sig = Signature::new(cc);
            sig.params.push(AbiParam::new(ptr_ty));
            sig.returns.push(AbiParam::new(types::I32));
            ctx.func.name = UserFuncName::user(0, 1);
            ctx.func.signature = sig;
            let mut fb_ctx = FunctionBuilderContext::new();
            {
                let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
                let (min_regs, _stubs, _meta) = build_superblock_function(
                    &mut builder,
                    &sb,
                    pin_plan,
                    BuildSbAbi {
                        ptr_ty,
                        entry_cc: cc,
                        helper_cc: cc,
                        build_pc_map: false,
                        fp_caps: caps,
                        pinned_abi: crate::pinned_abi::PinnedGprAbi::NONE,
                        enable_huge_tlb: false,
                    },
                    0,
                    None,
                    gndli_core::new_fast_map(),
                );
                assert!(min_regs >= 0x1300, "{label}: min_regs={min_regs}");
                builder.seal_all_blocks();
                builder.finalize(isa.frontend_config());
            }
            ctx.verify(&*isa).expect(label);
            let ir = ctx.func.display().to_string();
            assert!(
                ir.contains("+518"),
                "{label}: expected deferred flag store to offset 0x206 (+518) on bailout:\n{ir}"
            );
            assert!(
                ir.contains(&format!(
                    "iconst.i32 {}",
                    JitExitReason::BailoutToInterp as i64
                )),
                "{label}: expected BailoutToInterp exit:\n{ir}"
            );
            if !caps.has_simd128 {
                assert!(
                    !ir.contains("i64x2") && !ir.contains("i8x16") && !ir.contains("f32x4"),
                    "{label}: unexpected SIMD vector IR when has_simd128=false:\n{ir}"
                );
            }
        }
    }
}
