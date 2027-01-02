//! Per-instruction Tier-2 Cranelift lowering (`OptInst` -> Cranelift IR) with lazy-flag deferral
//! (`J2`), same-base address tracking for inline TLB probe coalescing (`J3`), and per-instruction
//! cold fault/bailout/SMC blocks (`J4`).

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{Block as ClifBlock, InstBuilder, types};
use cranelift_frontend::{FunctionBuilder, Variable};

use crate::abi::{JitExitReason, ctx_off, helper_off};
use crate::pcode_opt::{BranchTarget, OptDest, OptInst, OptInstKind, OptOp, UndoSlot};
use crate::pcode_passes::{compute_deferrable_ops, is_inst_intra_branch, single_guard_skip_idx};
use crate::tier2_alu::mask_val;
use crate::tier2_emit::{
    LowerEnv, collect_ssa_uniques, emit_const_exit, emit_direct_transfer, read_operand, write_dest,
};
use crate::tier2_float::{emit_float_op, float_may_bail_for};
use crate::tier2_ibtc::{emit_arm_dyn_exit_respecting_smc, emit_dyn_exit_respecting_smc};
use crate::tier2_lazy::LazyFlags;
use crate::tier2_mem::{
    StoreRamArgs, emit_check_store_status, emit_div128, emit_load_ram, emit_load_ram_pair,
    emit_store_ram, emit_store_ram_pair, emit_store_ram_quad, emit_store_ram_span,
    emit_zero_cache_line, invalidate_cached_all_in_block, invalidate_cached_reg,
};

impl LowerEnv {
    #[inline]
    pub(crate) fn store_cur_inst_pc(&self, b: &mut FunctionBuilder<'_>) {
        let pc = b.ins().iconst(types::I64, self.cur_inst_pc as i64);
        let _st = b
            .ins()
            .store(self.flags.vm, pc, self.ctx_ptr, ctx_off::NEXT_PC as i32);
    }

    #[inline]
    fn call_frame_raw<const OFF: usize>(
        &self,
        b: &mut FunctionBuilder<'_>,
        sig: cranelift_codegen::ir::SigRef,
        args: &[cranelift_codegen::ir::Value],
        ret_ty: types::Type,
    ) -> cranelift_codegen::ir::Value {
        #[cfg(all(target_arch = "x86_64", unix))]
        if self.use_preserve_all {
            return self.call_helper::<OFF>(b, sig, args, ret_ty);
        }
        let _ignored = ret_ty;
        self.store_cur_inst_pc(b);
        let fn_ptr = b
            .ins()
            .load(self.ptr_ty, self.flags.vm_ro, self.ctx_ptr, OFF as i32);
        let call = b.ins().call_indirect(sig, fn_ptr, args);
        b.inst_results(call)[0]
    }

    /// Invokes a `u32`-returning cold runtime helper stored in `ShadowJitFrame` at offset `OFF`.
    #[inline]
    pub(crate) fn call_frame_helper<const OFF: usize>(
        &self,
        b: &mut FunctionBuilder<'_>,
        sig: cranelift_codegen::ir::SigRef,
        args: &[cranelift_codegen::ir::Value],
    ) -> cranelift_codegen::ir::Value {
        self.call_frame_raw::<OFF>(b, sig, args, types::I32)
    }

    /// Invokes a `u64`-returning cold runtime helper stored in `ShadowJitFrame` at offset `OFF`.
    #[inline]
    pub(crate) fn call_frame_helper_i64<const OFF: usize>(
        &self,
        b: &mut FunctionBuilder<'_>,
        sig: cranelift_codegen::ir::SigRef,
        args: &[cranelift_codegen::ir::Value],
    ) -> cranelift_codegen::ir::Value {
        self.call_frame_raw::<OFF>(b, sig, args, types::I64)
    }
}

/// Lowers one [`OptInst`]. Returns `true` if control unconditionally left the enclosing node.
pub(crate) fn lower_inst(b: &mut FunctionBuilder<'_>, env: &mut LowerEnv, inst: &OptInst) -> bool {
    env.cur_inst_pc = inst.pc;
    let retired_before = u64::from(inst.insn_index);
    let retired_after = retired_before + 1;
    let OptInstKind::Ops {
        ops,
        undo_slots,
        has_store,
        may_fault,
    } = &inst.kind
    else {
        env.flush_reg_cache(b);
        emit_const_exit(
            b,
            env,
            &env.lazy,
            inst.pc,
            env.entry_ctx_w0,
            JitExitReason::BailoutToInterp,
            retired_before,
        );
        return true;
    };

    if ops_need_missing_host_cap(ops, env.fp_caps) {
        env.flush_reg_cache(b);
        emit_const_exit(
            b,
            env,
            &env.lazy,
            inst.pc,
            env.entry_ctx_w0,
            JitExitReason::BailoutToInterp,
            retired_before,
        );
        return true;
    }

    let has_intra = is_inst_intra_branch(ops);
    let pred_guard = if has_intra && env.shadow.is_none() {
        single_guard_skip_idx(ops)
    } else {
        None
    };
    let use_general_intra = has_intra && pred_guard.is_none();
    env.unique_vars.clear();
    env.vec_uniques.clear();
    env.addr_bases.clear();
    env.lazy.clear_uniques();
    if let Some(sh) = &mut env.shadow {
        sh.clear_uniques();
    }

    if use_general_intra {
        env.ssa_uniques.clear();
        env.flush_lazy_all(b);
        env.tlb_cache.clear();
        if let Some(sh) = &mut env.shadow {
            sh.flush_deferred_flags(b);
            sh.predeclare_uniques(b, ops);
        }
    } else {
        env.ssa_uniques = collect_ssa_uniques(ops);
        if env.lazy.is_near_full() {
            env.flush_lazy_regs_only(b);
        }
    }

    let deferrable = if use_general_intra {
        vec![false; ops.len()]
    } else if let Some(guard_idx) = pred_guard {
        let mut d = compute_deferrable_ops(&ops[..=guard_idx], &env.ssa_uniques, &env.flag_bytes);
        d.resize(ops.len(), false);
        d
    } else {
        compute_deferrable_ops(ops, &env.ssa_uniques, &env.flag_bytes)
    };

    // Save pre-instruction undo values (materializing any overlapping deferred flag first so the
    // undo snapshot is exact, then cloning `entry_lazy` so cold `fault_blk`/`bail_blk` restore
    // pre-instruction deferred flags without referencing post-fault SSA values).
    let mut undo_vars: Vec<(UndoSlot, Variable)> = Vec::new();
    let mut shadow_undo_vars: Vec<(UndoSlot, Variable)> = Vec::new();
    let entry_lazy = if *may_fault {
        if let Some(sh) = &mut env.shadow {
            sh.flush_deferred_flags(b);
        }
        for &slot in undo_slots {
            env.flush_lazy_overlapping(b, slot.reg_offset, slot.size);
        }
        env.flush_reg_cache(b);
        for &slot in undo_slots {
            let old_val = env.read_reg(b, slot.reg_offset, slot.size);
            let var = b.declare_var(types::I64);
            b.def_var(var, old_val);
            undo_vars.push((slot, var));
            if let Some(sh) = &env.shadow {
                let old_sh = sh.read_reg(b, env.ctx_ptr, slot.reg_offset, slot.size);
                let svar = b.declare_var(types::I64);
                b.def_var(svar, old_sh);
                shadow_undo_vars.push((slot, svar));
            }
        }
        Some(env.lazy.clone())
    } else {
        None
    };

    let op_blocks: Vec<ClifBlock> = if use_general_intra {
        (0..=ops.len()).map(|_| b.create_block()).collect()
    } else {
        Vec::new()
    };
    if use_general_intra {
        env.flush_reg_cache(b);
        b.ins().jump(op_blocks[0], &[]);
    }

    let mut pred_skip_blk: Option<ClifBlock> = None;
    let mut pred_saved_lazy: Option<LazyFlags> = None;
    let mut pred_saved_tlb: Option<Vec<crate::tier2_mem::CachedTlbEntry>> = None;
    let mut pred_body_clobbers_lazy = false;
    let mut fault_blk_opt: Option<ClifBlock> = None;
    let mut bail_blk_opt: Option<ClifBlock> = None;
    let mut direct_smc_opt: Option<(ClifBlock, LazyFlags)> = None;
    let is_tail_store_inst = *has_store
        && !use_general_intra
        && env.shadow.is_none()
        && ops
            .last()
            .is_some_and(|op| crate::tier2_mem_ext::is_tail_store_op(*op));
    let mut cur_terminated = false;

    for (op_idx, &op) in ops.iter().enumerate() {
        if use_general_intra {
            if !cur_terminated && op_idx > 0 {
                env.flush_reg_cache(b);
                if let Some(sh) = &mut env.shadow {
                    sh.flush_deferred_flags(b);
                }
                b.ins().jump(op_blocks[op_idx], &[]);
            }
            b.switch_to_block(op_blocks[op_idx]);
            env.reg_cache.entries.clear();
            env.vec_uniques.clear();
            env.addr_bases.clear();
            if let Some(sh) = &mut env.shadow {
                sh.clear_deferred_flags();
                sh.clear_uniform_uniques();
            }
            cur_terminated = false;
        } else if cur_terminated {
            break;
        }

        if deferrable[op_idx] && !env.lazy.is_near_full() && try_defer_op(b, env, op) {
            if let Some(sh) = &mut env.shadow
                && !sh.is_load_dead(usize::from(inst.insn_index), op_idx)
            {
                sh.propagate_pure(b, env.ctx_ptr, op);
            }
            continue;
        }

        match op {
            OptOp::Alu {
                op: opcode,
                dst,
                lhs,
                rhs,
            } => {
                lower_alu_op(b, env, opcode, dst, lhs, rhs);
                if let Some(sh) = &mut env.shadow
                    && !sh.is_load_dead(usize::from(inst.insn_index), op_idx)
                {
                    sh.propagate_pure(b, env.ctx_ptr, op);
                }
            }
            OptOp::SubPiece {
                dst,
                src,
                byte_offset,
            } => {
                if let OptDest::Unique { offset, size } = dst {
                    env.addr_bases.remove(offset, size);
                }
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
                if let Some(sh) = &mut env.shadow
                    && !sh.is_load_dead(usize::from(inst.insn_index), op_idx)
                {
                    sh.propagate_pure(b, env.ctx_ptr, op);
                }
            }
            OptOp::LoadRamPair {
                addr,
                dst_lo,
                dst_hi,
            } => {
                env.flush_dirty_reg_cache(b);
                let fault_blk = *fault_blk_opt.get_or_insert_with(|| {
                    let blk = b.create_block();
                    b.set_cold_block(blk);
                    blk
                });
                let guest_addr = read_operand(b, env, addr);
                let pair = emit_load_ram_pair(b, env, guest_addr, fault_blk);
                for (d, v) in [(dst_lo, pair.lo), (dst_hi, pair.hi)] {
                    if let OptDest::Unique { offset, size } = d {
                        env.addr_bases.remove(offset, size);
                    }
                    write_dest(b, env, d, v);
                }
            }
            OptOp::StoreRamQuad { addr, words } => {
                env.flush_dirty_reg_cache(b);
                let fault_blk = *fault_blk_opt.get_or_insert_with(|| {
                    let blk = b.create_block();
                    b.set_cold_block(blk);
                    blk
                });
                let guest_addr = read_operand(b, env, addr);
                let vals = [
                    read_operand(b, env, words[0]),
                    read_operand(b, env, words[1]),
                    read_operand(b, env, words[2]),
                    read_operand(b, env, words[3]),
                ];
                let direct_smc_blk = if is_tail_store_inst && op_idx + 1 == ops.len() {
                    let blk = b.create_block();
                    b.set_cold_block(blk);
                    direct_smc_opt = Some((blk, env.lazy.clone()));
                    Some(blk)
                } else {
                    None
                };
                emit_store_ram_quad(b, env, guest_addr, vals, fault_blk, direct_smc_blk);
            }
            OptOp::UMulHi { dst, lhs, rhs } => {
                let a = read_operand(b, env, lhs);
                let c = read_operand(b, env, rhs);
                let hi = b.ins().umulhi(a, c);
                if let OptDest::Unique { offset, size } = dst {
                    env.addr_bases.remove(offset, size);
                }
                let masked = mask_val(b, hi, dst.size());
                write_dest(b, env, dst, masked);
            }
            OptOp::Float {
                op: fop,
                dst,
                lhs,
                rhs,
            } => {
                let may_bail = float_may_bail_for(fop, env.strict_fp);
                let bail_blk = if may_bail {
                    env.flush_reg_cache(b);
                    Some(*bail_blk_opt.get_or_insert_with(|| {
                        let blk = b.create_block();
                        b.set_cold_block(blk);
                        blk
                    }))
                } else {
                    None
                };
                let a = read_operand(b, env, lhs);
                let c = rhs.map(|r| read_operand(b, env, r));
                let res = emit_float_op(
                    b,
                    fop,
                    dst.size(),
                    a,
                    lhs.size(),
                    c,
                    bail_blk,
                    env.strict_fp,
                );
                if let OptDest::Unique { offset, size } = dst {
                    env.addr_bases.remove(offset, size);
                }
                write_dest(b, env, dst, res);
                if may_bail {
                    env.flush_reg_cache(b);
                }
            }
            OptOp::FloatExt {
                kind,
                dst,
                a,
                b: b_op,
                c: c_op,
            } => {
                let may_bail = kind.may_bail(env.strict_fp);
                let bail_blk = if may_bail {
                    env.flush_reg_cache(b);
                    Some(*bail_blk_opt.get_or_insert_with(|| {
                        let blk = b.create_block();
                        b.set_cold_block(blk);
                        blk
                    }))
                } else {
                    None
                };
                let av = read_operand(b, env, a);
                let bv = b_op.map(|r| read_operand(b, env, r));
                let cv = c_op.map(|r| read_operand(b, env, r));
                let res = crate::tier2_fp_ext::emit_float_ext_op(
                    b,
                    kind,
                    dst.size(),
                    crate::tier2_fp_ext::ScalarFpOps {
                        a: av,
                        b: bv,
                        c: cv,
                    },
                    crate::tier2_fp_ext::ScalarFpCtx {
                        bail_blk,
                        strict_fp: env.strict_fp,
                        caps: env.fp_caps,
                    },
                );
                if let OptDest::Unique { offset, size } = dst {
                    env.addr_bases.remove(offset, size);
                }
                write_dest(b, env, dst, res);
                if may_bail {
                    env.flush_reg_cache(b);
                }
            }
            OptOp::VecFloat {
                kind,
                shape,
                flavor,
                dst,
                a,
                b: b_loc,
                c: c_loc,
            } => {
                let may_bail = kind.may_bail(flavor, env.strict_fp);
                let bail_blk = if may_bail {
                    env.flush_reg_cache(b);
                    Some(*bail_blk_opt.get_or_insert_with(|| {
                        let blk = b.create_block();
                        b.set_cold_block(blk);
                        blk
                    }))
                } else {
                    None
                };
                crate::tier2_simd_fp::emit_vec_float_op(
                    b,
                    env,
                    crate::tier2_simd_fp::VecFloatEmit {
                        kind,
                        shape,
                        flavor,
                        dst,
                        a,
                        b: b_loc,
                        c: c_loc,
                    },
                    bail_blk,
                );
                if may_bail {
                    env.flush_reg_cache(b);
                }
            }
            OptOp::LoadRam { dst, addr } => {
                env.flush_dirty_reg_cache(b);
                let fault_blk = *fault_blk_opt.get_or_insert_with(|| {
                    let blk = b.create_block();
                    b.set_cold_block(blk);
                    blk
                });
                let guest_addr = read_operand(b, env, addr);
                let hint = addr_base_hint(env, addr);
                let val = emit_load_ram(b, env, guest_addr, hint, dst.size(), fault_blk);
                if let OptDest::Unique { offset, size } = dst {
                    env.addr_bases.remove(offset, size);
                }
                write_dest(b, env, dst, val);
                if let Some(sh) = &mut env.shadow
                    && !sh.is_load_dead(usize::from(inst.insn_index), op_idx)
                {
                    let stag = sh.emit_load_ram(b, env.ctx_ptr, guest_addr, dst.size(), fault_blk);
                    sh.write_dest(b, env.ctx_ptr, dst, stag);
                }
            }
            OptOp::StoreRam { addr, val } => {
                env.flush_dirty_reg_cache(b);
                let fault_blk = *fault_blk_opt.get_or_insert_with(|| {
                    let blk = b.create_block();
                    b.set_cold_block(blk);
                    blk
                });
                let guest_addr = read_operand(b, env, addr);
                let hint = addr_base_hint(env, addr);
                let store_val = read_operand(b, env, val);
                let direct_smc_blk = if is_tail_store_inst && op_idx + 1 == ops.len() {
                    let blk = b.create_block();
                    b.set_cold_block(blk);
                    direct_smc_opt = Some((blk, env.lazy.clone()));
                    Some(blk)
                } else {
                    None
                };
                emit_store_ram(
                    b,
                    env,
                    StoreRamArgs {
                        guest_addr,
                        base_hint: hint,
                        val: store_val,
                        size: val.size(),
                        fault_blk,
                        direct_smc_blk,
                    },
                );
                if let Some(sh) = &env.shadow {
                    let vtag = sh.read_operand(b, env.ctx_ptr, val);
                    sh.emit_store_ram(b, env.ctx_ptr, guest_addr, val.size(), vtag, fault_blk);
                }
            }
            OptOp::StoreRamPair { addr, lo, hi } => {
                env.flush_dirty_reg_cache(b);
                let fault_blk = *fault_blk_opt.get_or_insert_with(|| {
                    let blk = b.create_block();
                    b.set_cold_block(blk);
                    blk
                });
                let guest_addr = read_operand(b, env, addr);
                let lo_val = read_operand(b, env, lo);
                let hi_val = read_operand(b, env, hi);
                let direct_smc_blk = if is_tail_store_inst && op_idx + 1 == ops.len() {
                    let blk = b.create_block();
                    b.set_cold_block(blk);
                    direct_smc_opt = Some((blk, env.lazy.clone()));
                    Some(blk)
                } else {
                    None
                };
                emit_store_ram_pair(
                    b,
                    env,
                    guest_addr,
                    lo_val,
                    hi_val,
                    fault_blk,
                    direct_smc_blk,
                );
            }
            OptOp::StoreRamSpan {
                addr,
                src_unique,
                byte_len,
            } => {
                env.flush_dirty_reg_cache(b);
                let fault_blk = *fault_blk_opt.get_or_insert_with(|| {
                    let blk = b.create_block();
                    b.set_cold_block(blk);
                    blk
                });
                let guest_addr = read_operand(b, env, addr);
                let direct_smc_blk = if is_tail_store_inst && op_idx + 1 == ops.len() {
                    let blk = b.create_block();
                    b.set_cold_block(blk);
                    direct_smc_opt = Some((blk, env.lazy.clone()));
                    Some(blk)
                } else {
                    None
                };
                emit_store_ram_span(
                    b,
                    env,
                    crate::tier2_mem_ext::StoreSpanArgs {
                        guest_addr,
                        src_unique,
                        byte_len,
                        fault_blk,
                        direct_smc_blk,
                    },
                );
            }
            OptOp::UDiv128 {
                dst_q,
                dst_r,
                lo,
                hi,
                div,
            }
            | OptOp::SDiv128 {
                dst_q,
                dst_r,
                lo,
                hi,
                div,
            } => {
                let signed = matches!(op, OptOp::SDiv128 { .. });
                env.flush_reg_cache(b);
                let bail_blk = *bail_blk_opt.get_or_insert_with(|| {
                    let blk = b.create_block();
                    b.set_cold_block(blk);
                    blk
                });
                let lv = read_operand(b, env, lo);
                let hv = read_operand(b, env, hi);
                let dv = read_operand(b, env, div);
                let res = emit_div128(b, env, lv, hv, dv, signed, bail_blk);
                for (d, v) in [(dst_q, res.quot), (dst_r, res.rem)] {
                    if let OptDest::Unique { offset, size } = d {
                        env.addr_bases.remove(offset, size);
                    }
                    write_dest(b, env, d, v);
                }
                env.flush_reg_cache(b);
            }
            OptOp::BailIfNonZero { cond } => {
                env.flush_dirty_reg_cache(b);
                let bail_blk = *bail_blk_opt.get_or_insert_with(|| {
                    let blk = b.create_block();
                    b.set_cold_block(blk);
                    blk
                });
                let cv = read_operand(b, env, cond);
                let nz = b.ins().icmp_imm_s(IntCC::NotEqual, cv, 0);
                let ok_blk = b.create_block();
                b.ins().brif(nz, bail_blk, &[], ok_blk, &[]);
                b.switch_to_block(ok_blk);
            }
            OptOp::CallOtherInline {
                inst_pc,
                fallthrough_pc,
                next_ctx_w0,
            } => {
                sync_insns_for_callother_inline(b, env);
                crate::tier2_mem_ext::emit_tier2_callother_inline(
                    b,
                    env,
                    inst_pc,
                    fallthrough_pc,
                    next_ctx_w0,
                    retired_before,
                );
            }
            OptOp::FastSysreg {
                kind,
                cap_mask,
                dst,
                val,
            } => {
                let bail_blk = *bail_blk_opt.get_or_insert_with(|| {
                    let blk = b.create_block();
                    b.set_cold_block(blk);
                    blk
                });
                crate::tier2_lower_helpers::emit_tier2_fast_sysreg(
                    b,
                    env,
                    crate::tier2_lower_helpers::Tier2FastSysregArgs {
                        kind,
                        cap_mask,
                        dst,
                        val,
                        retired_before,
                        bail_blk,
                    },
                );
            }
            OptOp::CsrAccess {
                space,
                byte_offset,
                dst,
                val,
                size,
            } => {
                let fault_blk = *fault_blk_opt.get_or_insert_with(|| {
                    let blk = b.create_block();
                    b.set_cold_block(blk);
                    blk
                });
                let direct_smc_blk =
                    if val.is_some() && is_tail_store_inst && op_idx + 1 == ops.len() {
                        let blk = b.create_block();
                        b.set_cold_block(blk);
                        direct_smc_opt = Some((blk, env.lazy.clone()));
                        Some(blk)
                    } else {
                        None
                    };
                crate::tier2_mem_ext::emit_tier2_csr_access(
                    b,
                    env,
                    crate::tier2_mem_ext::Tier2CsrArgs {
                        space,
                        byte_offset,
                        dst,
                        val,
                        size,
                        fault_blk,
                        direct_smc_blk,
                    },
                );
            }
            OptOp::RvvOp {
                kind,
                vd,
                vs2,
                vs1_or_imm,
                scalar,
            } => {
                let bail_blk = *bail_blk_opt.get_or_insert_with(|| {
                    let blk = b.create_block();
                    b.set_cold_block(blk);
                    blk
                });
                let fault_blk = *fault_blk_opt.get_or_insert_with(|| {
                    let blk = b.create_block();
                    b.set_cold_block(blk);
                    blk
                });
                let direct_smc_blk = if matches!(kind, crate::pcode_opt::RvvOpKind::Vse { .. })
                    && is_tail_store_inst
                    && op_idx + 1 == ops.len()
                {
                    let blk = b.create_block();
                    b.set_cold_block(blk);
                    direct_smc_opt = Some((blk, env.lazy.clone()));
                    Some(blk)
                } else {
                    None
                };
                crate::direct_ram::rvv_callother::emit_rvv_op(
                    b,
                    env,
                    crate::direct_ram::rvv_callother::RvvEmitArgs {
                        kind,
                        vd,
                        vs2,
                        vs1_or_imm,
                        scalar,
                        bail_blk,
                        fault_blk,
                        direct_smc_blk,
                    },
                );
            }
            OptOp::VecInt {
                kind,
                dst,
                a,
                b: b_loc,
                c: c_loc,
                scalar,
            } => {
                crate::tier2_simd_int::emit_vec_int_op(
                    b,
                    env,
                    crate::tier2_simd_int::VecIntEmit {
                        kind,
                        dst,
                        a,
                        b: b_loc,
                        c: c_loc,
                        scalar,
                    },
                );
            }
            OptOp::VecMem {
                is_store,
                addr,
                lo,
                hi,
            } => {
                env.flush_dirty_reg_cache(b);
                let fault_blk = *fault_blk_opt.get_or_insert_with(|| {
                    let blk = b.create_block();
                    b.set_cold_block(blk);
                    blk
                });
                let direct_smc_blk = (is_store && is_tail_store_inst && op_idx + 1 == ops.len())
                    .then(|| {
                        let blk = b.create_block();
                        b.set_cold_block(blk);
                        direct_smc_opt = Some((blk, env.lazy.clone()));
                        blk
                    });
                crate::tier2_simd_int::emit_vec_mem_op(
                    b,
                    env,
                    crate::tier2_simd_int::VecMemEmit {
                        is_store,
                        addr,
                        lo,
                        hi,
                        fault_blk,
                        direct_smc_blk,
                    },
                );
            }
            OptOp::AvxGather {
                dst_reg,
                mask_reg,
                idx_reg,
                base_addr,
                scale_shift,
                idx_bytes,
                data_bytes,
                lanes,
                dst_write_bytes,
                full_vec_bytes,
            } => {
                let fault_blk = *fault_blk_opt.get_or_insert_with(|| {
                    let blk = b.create_block();
                    b.set_cold_block(blk);
                    blk
                });
                crate::direct_ram::x86_gather_lower::emit_avx_gather(
                    b,
                    env,
                    crate::direct_ram::x86_gather_lower::AvxGatherEmitArgs {
                        dst_reg,
                        mask_reg,
                        idx_reg,
                        base_addr,
                        scale_shift,
                        idx_bytes,
                        data_bytes,
                        lanes,
                        dst_write_bytes,
                        full_vec_bytes,
                        fault_blk,
                    },
                );
            }
            OptOp::ZeroCacheLine { addr } => {
                env.flush_dirty_reg_cache(b);
                let fault_blk = *fault_blk_opt.get_or_insert_with(|| {
                    let blk = b.create_block();
                    b.set_cold_block(blk);
                    blk
                });
                let guest_addr = read_operand(b, env, addr);
                let direct_smc_blk = if is_tail_store_inst && op_idx + 1 == ops.len() {
                    let blk = b.create_block();
                    b.set_cold_block(blk);
                    direct_smc_opt = Some((blk, env.lazy.clone()));
                    Some(blk)
                } else {
                    None
                };
                emit_zero_cache_line(b, env, guest_addr, fault_blk, direct_smc_blk);
            }
            OptOp::LoadSpace { dst, space, addr } => {
                env.flush_reg_cache(b);
                let fault_blk = *fault_blk_opt.get_or_insert_with(|| {
                    let blk = b.create_block();
                    b.set_cold_block(blk);
                    blk
                });
                let guest_addr = read_operand(b, env, addr);
                let sp_id = b.ins().iconst(types::I32, i64::from(space.0));
                let sz = b.ins().iconst(types::I32, i64::from(dst.size()));
                let raw = env.call_helper::<{ helper_off::SPACE_LOAD }>(
                    b,
                    env.sigs.space_load,
                    &[env.ctx_ptr, sp_id, guest_addr, sz],
                    types::I64,
                );
                let reason = b.ins().load(
                    types::I32,
                    env.flags.vm,
                    env.ctx_ptr,
                    ctx_off::EXIT_REASON as i32,
                );
                let ok_blk = b.create_block();
                let is_err = b.ins().icmp_imm_s(IntCC::NotEqual, reason, 0);
                b.ins().brif(is_err, fault_blk, &[], ok_blk, &[]);
                b.switch_to_block(ok_blk);
                if let OptDest::Unique { offset, size } = dst {
                    env.addr_bases.remove(offset, size);
                }
                let masked = mask_val(b, raw, dst.size());
                write_dest(b, env, dst, masked);
                env.flush_reg_cache(b);
            }
            OptOp::StoreSpace { space, addr, val } => {
                env.flush_reg_cache(b);
                let fault_blk = *fault_blk_opt.get_or_insert_with(|| {
                    let blk = b.create_block();
                    b.set_cold_block(blk);
                    blk
                });
                let guest_addr = read_operand(b, env, addr);
                let store_val = read_operand(b, env, val);
                let sp_id = b.ins().iconst(types::I32, i64::from(space.0));
                let sz = b.ins().iconst(types::I32, i64::from(val.size()));
                let status = env.call_helper::<{ helper_off::SPACE_STORE }>(
                    b,
                    env.sigs.space_store,
                    &[env.ctx_ptr, sp_id, guest_addr, store_val, sz],
                    types::I32,
                );
                let direct_smc_blk = if is_tail_store_inst && op_idx + 1 == ops.len() {
                    let blk = b.create_block();
                    b.set_cold_block(blk);
                    direct_smc_opt = Some((blk, env.lazy.clone()));
                    Some(blk)
                } else {
                    None
                };
                emit_check_store_status(b, env, status, fault_blk, direct_smc_blk);
                env.mru_tlb.invalidate(b, env.ptr_ty);
                invalidate_cached_all_in_block(b, &env.tlb_cache);
                env.tlb_cache.clear();
            }
            OptOp::DivRem {
                op: opcode,
                dst,
                lhs,
                rhs,
            } => {
                env.flush_reg_cache(b);
                let bail_blk = *bail_blk_opt.get_or_insert_with(|| {
                    let blk = b.create_block();
                    b.set_cold_block(blk);
                    blk
                });
                let a = read_operand(b, env, lhs);
                let c = read_operand(b, env, rhs);
                let div_zero = b.ins().icmp_imm_s(IntCC::Equal, c, 0);
                let nz_blk = b.create_block();
                b.ins().brif(div_zero, bail_blk, &[], nz_blk, &[]);
                b.switch_to_block(nz_blk);
                let res = emit_div_rem_checked(b, opcode, a, lhs.size(), c, rhs.size(), bail_blk);
                if let OptDest::Unique { offset, size } = dst {
                    env.addr_bases.remove(offset, size);
                }
                let masked = mask_val(b, res, dst.size());
                write_dest(b, env, dst, masked);
                if let Some(sh) = &mut env.shadow
                    && !sh.is_load_dead(usize::from(inst.insn_index), op_idx)
                {
                    sh.propagate_pure(b, env.ctx_ptr, op);
                }
                env.flush_reg_cache(b);
            }
            OptOp::Branch { target } => {
                match target {
                    BranchTarget::IntraOp(t) => {
                        env.flush_reg_cache(b);
                        if let Some(sh) = &mut env.shadow {
                            sh.flush_deferred_flags(b);
                        }
                        b.ins().jump(op_blocks[t], &[]);
                    }
                    BranchTarget::ExternalPc(pc) => {
                        emit_direct_transfer(
                            b,
                            env,
                            pc,
                            inst.next_ctx_w0,
                            retired_after,
                            *has_store,
                        );
                    }
                }
                cur_terminated = true;
            }
            OptOp::CBranch { target, cond } => {
                let cond_val = read_operand(b, env, cond);
                env.flush_reg_cache(b);
                let taken = b.ins().icmp_imm_s(IntCC::NotEqual, cond_val, 0);
                let fall_blk = b.create_block();
                match target {
                    BranchTarget::IntraOp(t) => {
                        if let Some(guard_idx) = pred_guard
                            && op_idx == guard_idx
                        {
                            let body = &ops[guard_idx + 1..];
                            let clobbers =
                                body_writes_lazy_or_flag(body, &env.flag_bytes, &env.lazy);
                            if clobbers {
                                // `flush_lazy_regs_only` materializes unpinned flags into
                                // `reg_cache`, so flush `reg_cache` again before branching to
                                // `skip_blk` (which clears `reg_cache`).
                                env.flush_lazy_regs_only(b);
                                env.flush_reg_cache(b);
                            }
                            let skip_blk = b.create_block();
                            pred_skip_blk = Some(skip_blk);
                            pred_body_clobbers_lazy = clobbers;
                            if !clobbers {
                                pred_saved_lazy = Some(env.lazy.clone());
                            }
                            pred_saved_tlb = Some(env.tlb_cache.clone());
                            b.ins().brif(taken, skip_blk, &[], fall_blk, &[]);
                            b.switch_to_block(fall_blk);
                        } else {
                            if let Some(sh) = &mut env.shadow {
                                sh.flush_deferred_flags(b);
                            }
                            b.ins().brif(taken, op_blocks[t], &[], fall_blk, &[]);
                            b.switch_to_block(fall_blk);
                        }
                    }
                    BranchTarget::ExternalPc(pc) => {
                        let taken_blk = b.create_block();
                        b.ins().brif(taken, taken_blk, &[], fall_blk, &[]);
                        b.switch_to_block(taken_blk);
                        let saved_lazy = env.lazy.clone();
                        let saved_tlb = env.tlb_cache.clone();
                        let saved_sh = env.shadow.as_ref().map(|s| s.save_deferred_flags());
                        emit_direct_transfer(
                            b,
                            env,
                            pc,
                            inst.next_ctx_w0,
                            retired_after,
                            *has_store,
                        );
                        env.lazy = saved_lazy;
                        env.tlb_cache = saved_tlb;
                        if let (Some(sh), Some(sf)) = (&mut env.shadow, saved_sh) {
                            sh.restore_deferred_flags(sf);
                        }
                        b.switch_to_block(fall_blk);
                    }
                }
            }
            OptOp::BranchInd { target } => {
                let mut dst_pc = read_operand(b, env, target);
                env.flush_reg_cache(b);
                if env.addr_mask != u64::MAX {
                    dst_pc = b.ins().band_imm_s(dst_pc, env.addr_mask as i64);
                }
                emit_dyn_exit_respecting_smc(
                    b,
                    env,
                    dst_pc,
                    inst.next_ctx_w0,
                    retired_after,
                    *has_store,
                );
                cur_terminated = true;
            }
            OptOp::ArmBranchInd {
                target,
                tmode,
                tmode_bit,
            } => {
                let dst_pc = read_operand(b, env, target);
                let tm_val = read_operand(b, env, tmode);
                env.flush_reg_cache(b);
                emit_arm_dyn_exit_respecting_smc(
                    b,
                    env,
                    dst_pc,
                    tm_val,
                    tmode_bit,
                    inst.next_ctx_w0,
                    retired_after,
                    *has_store,
                );
                cur_terminated = true;
            }
        }
    }

    let inst_continues = if use_general_intra {
        if !cur_terminated {
            env.flush_reg_cache(b);
            if let Some(sh) = &mut env.shadow {
                sh.flush_deferred_flags(b);
            }
            b.ins().jump(op_blocks[ops.len()], &[]);
        }
        let has_intra_to_end = ops.iter().any(|op| {
            matches!(
                *op,
                OptOp::Branch {
                    target: BranchTarget::IntraOp(t),
                } | OptOp::CBranch {
                    target: BranchTarget::IntraOp(t),
                    ..
                } if t == ops.len()
            )
        });
        if !cur_terminated || has_intra_to_end {
            b.switch_to_block(op_blocks[ops.len()]);
            env.reg_cache.entries.clear();
            if let Some(sh) = &mut env.shadow {
                sh.clear_deferred_flags();
                sh.clear_uniform_uniques();
            }
            true
        } else {
            false
        }
    } else if let (Some(guard_idx), Some(skip_blk)) = (pred_guard, pred_skip_blk) {
        if !cur_terminated {
            if pred_body_clobbers_lazy {
                env.flush_lazy_regs_only(b);
            }
            env.flush_reg_cache(b);
            b.ins().jump(skip_blk, &[]);
        }
        b.switch_to_block(skip_blk);
        env.reg_cache.entries.clear();
        if let Some(saved) = pred_saved_lazy {
            env.lazy = saved;
        } else {
            env.lazy.clear();
        }
        if let Some(mut saved_tlb) = pred_saved_tlb {
            let rw = reg_width_of(env.addr_mask);
            for op in &ops[guard_idx + 1..] {
                for dst in op_dests(*op).into_iter().flatten() {
                    if let OptDest::Reg { offset, size } = dst {
                        invalidate_cached_reg(&mut saved_tlb, offset, size, rw);
                    }
                }
            }
            env.tlb_cache = saved_tlb;
        }
        true
    } else {
        !cur_terminated
    };

    if inst_continues
        && *has_store
        && !is_tail_store_inst
        && let Some(smc_var) = env.smc_var
    {
        env.flush_reg_cache(b);
        let smc = b.use_var(smc_var);
        let is_smc = b.ins().icmp_imm_s(IntCC::NotEqual, smc, 0);
        let smc_blk = b.create_block();
        b.set_cold_block(smc_blk);
        let cont_blk = b.create_block();
        b.ins().brif(is_smc, smc_blk, &[], cont_blk, &[]);
        b.switch_to_block(smc_blk);
        emit_const_exit(
            b,
            env,
            &env.lazy,
            inst.fallthrough_pc,
            inst.next_ctx_w0,
            JitExitReason::Smc,
            retired_after,
        );
        b.switch_to_block(cont_blk);
    }

    let saved_cont = if inst_continues
        && (fault_blk_opt.is_some() || bail_blk_opt.is_some() || direct_smc_opt.is_some())
    {
        let next = b.create_block();
        b.ins().jump(next, &[]);
        Some(next)
    } else {
        None
    };

    let empty_lazy = LazyFlags::default();
    let fault_lazy = entry_lazy.as_ref().unwrap_or(&empty_lazy);
    emit_inst_exit_blocks(
        b,
        env,
        InstExitBlocks {
            fault_blk_opt,
            bail_blk_opt,
            direct_smc_opt,
            fault_lazy,
            undo_vars: &undo_vars,
            shadow_undo_vars: &shadow_undo_vars,
            inst_pc: inst.pc,
            fallthrough_pc: inst.fallthrough_pc,
            next_ctx_w0: inst.next_ctx_w0,
            retired_before,
            retired_after,
            saved_cont,
        },
    );
    env.lazy.clear_uniques();
    !inst_continues
}

use crate::tier2_lower_helpers::{
    InstExitBlocks, addr_base_hint, emit_div_rem_checked, emit_inst_exit_blocks, lower_alu_op,
    ops_need_missing_host_cap, reg_width_of, sync_insns_for_callother_inline,
};
pub(crate) use crate::tier2_lower_helpers::{body_writes_lazy_or_flag, op_dests, try_defer_op};
