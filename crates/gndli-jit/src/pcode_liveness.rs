// SPDX-License-Identifier: MIT OR Apache-2.0
//! Local register liveness, lazy-flag deferrability analysis, and intra-block dead-store
//! elimination split from `pcode_passes.rs` to keep every source module strictly under `1,200` LOC.

use gndli_core::FastSet;
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
use gndli_core::new_fast_set;

use crate::pcode_opt::{BranchTarget, OptInst, OptInstKind, OptOp};
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
use crate::pcode_opt::{OptDest, OptOperand};
use crate::pcode_passes::{collect_undo_slots, is_inst_intra_branch};

/// Computes the set of guest register byte offsets that are **guaranteed** to be overwritten
/// before being read, and before any potentially faulting operation, bailout, external branch,
/// or intra-instruction branch, inside the single basic block `insts`.
///
/// Used by Tier-2 `J2` to safely drop deferred flag writes when entering a superblock node
/// whose instruction-budget check has already passed.
#[must_use]
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub(crate) fn compute_local_dead_in(insts: &[OptInst]) -> FastSet<u32> {
    let mut dead_regs: FastSet<u32> = new_fast_set();
    let mut scratch_u: FastSet<u32> = new_fast_set();
    for inst in insts.iter().rev() {
        let OptInstKind::Ops { ops, may_fault, .. } = &inst.kind else {
            dead_regs.clear();
            continue;
        };
        if *may_fault || is_inst_intra_branch(ops) {
            dead_regs.clear();
            continue;
        }
        scratch_u.clear();
        for op in ops.iter().rev() {
            match *op {
                OptOp::Alu { dst, lhs, rhs, .. } => {
                    if !is_dest_dead(dst, &dead_regs, &scratch_u) {
                        mark_dest_killed(dst, &mut dead_regs, &mut scratch_u);
                        mark_operand_live(lhs, &mut dead_regs, &mut scratch_u);
                        if let Some(r) = rhs {
                            mark_operand_live(r, &mut dead_regs, &mut scratch_u);
                        }
                    }
                }
                OptOp::SubPiece { dst, src, .. } => {
                    if !is_dest_dead(dst, &dead_regs, &scratch_u) {
                        mark_dest_killed(dst, &mut dead_regs, &mut scratch_u);
                        mark_operand_live(src, &mut dead_regs, &mut scratch_u);
                    }
                }
                OptOp::LoadRam { addr, .. }
                | OptOp::LoadRamPair { addr, .. }
                | OptOp::LoadSpace { addr, .. } => {
                    dead_regs.clear();
                    mark_operand_live(addr, &mut dead_regs, &mut scratch_u);
                }
                OptOp::StoreRam { addr, val } | OptOp::StoreSpace { addr, val, .. } => {
                    dead_regs.clear();
                    mark_operand_live(addr, &mut dead_regs, &mut scratch_u);
                    mark_operand_live(val, &mut dead_regs, &mut scratch_u);
                }
                OptOp::StoreRamPair { addr, lo, hi } => {
                    dead_regs.clear();
                    mark_operand_live(addr, &mut dead_regs, &mut scratch_u);
                    mark_operand_live(lo, &mut dead_regs, &mut scratch_u);
                    mark_operand_live(hi, &mut dead_regs, &mut scratch_u);
                }
                OptOp::StoreRamQuad { addr, words } => {
                    dead_regs.clear();
                    mark_operand_live(addr, &mut dead_regs, &mut scratch_u);
                    for w in words {
                        mark_operand_live(w, &mut dead_regs, &mut scratch_u);
                    }
                }
                OptOp::ZeroCacheLine { addr } | OptOp::StoreRamSpan { addr, .. } => {
                    dead_regs.clear();
                    mark_operand_live(addr, &mut dead_regs, &mut scratch_u);
                }
                OptOp::UDiv128 { lo, hi, div, .. } | OptOp::SDiv128 { lo, hi, div, .. } => {
                    dead_regs.clear();
                    mark_operand_live(lo, &mut dead_regs, &mut scratch_u);
                    mark_operand_live(hi, &mut dead_regs, &mut scratch_u);
                    mark_operand_live(div, &mut dead_regs, &mut scratch_u);
                }
                OptOp::BailIfNonZero { cond } => {
                    dead_regs.clear();
                    mark_operand_live(cond, &mut dead_regs, &mut scratch_u);
                }
                OptOp::DivRem { lhs, rhs, .. } | OptOp::UMulHi { lhs, rhs, .. } => {
                    dead_regs.clear();
                    mark_operand_live(lhs, &mut dead_regs, &mut scratch_u);
                    mark_operand_live(rhs, &mut dead_regs, &mut scratch_u);
                }
                OptOp::Float { lhs, rhs, .. } => {
                    dead_regs.clear();
                    mark_operand_live(lhs, &mut dead_regs, &mut scratch_u);
                    if let Some(r) = rhs {
                        mark_operand_live(r, &mut dead_regs, &mut scratch_u);
                    }
                }
                OptOp::FloatExt { a, b, c, .. } => {
                    dead_regs.clear();
                    mark_operand_live(a, &mut dead_regs, &mut scratch_u);
                    if let Some(bv) = b {
                        mark_operand_live(bv, &mut dead_regs, &mut scratch_u);
                    }
                    if let Some(cv) = c {
                        mark_operand_live(cv, &mut dead_regs, &mut scratch_u);
                    }
                }
                OptOp::VecFloat {
                    kind, dst, a, b, c, ..
                } => {
                    let is_pure = kind.is_pure_move();
                    if !is_pure {
                        dead_regs.clear();
                    }
                    let d_dead = is_pure && is_vec_dead(dst, &dead_regs, &scratch_u);
                    if !d_dead {
                        mark_vec_killed(dst, &mut dead_regs, &mut scratch_u);
                        if kind != crate::pcode_opt::VecFloatKind::Zero {
                            mark_vec_live(a, &mut dead_regs, &mut scratch_u);
                        }
                        if let Some(bl) = b {
                            mark_vec_live(bl, &mut dead_regs, &mut scratch_u);
                        }
                        if let Some(cl) = c {
                            mark_vec_live(cl, &mut dead_regs, &mut scratch_u);
                        }
                    }
                }
                OptOp::VecInt {
                    kind,
                    dst,
                    a,
                    b,
                    c,
                    scalar,
                } => {
                    if let crate::pcode_opt::VecIntKind::ZeroBank {
                        base,
                        stride,
                        count,
                        start_off,
                        end_off,
                    } = kind
                    {
                        for i in 0..u32::from(count) {
                            let rb = base + i * u32::from(stride);
                            let mut sub = u32::from(start_off);
                            while sub + 16 <= u32::from(end_off) {
                                mark_vec_killed(
                                    crate::pcode_opt::VecLoc::Reg(rb + sub),
                                    &mut dead_regs,
                                    &mut scratch_u,
                                );
                                sub += 16;
                            }
                        }
                    } else {
                        let d_dead = match dst {
                            crate::pcode_opt::VecIntDest::Vec(v) => {
                                is_vec_dead(v, &dead_regs, &scratch_u)
                            }
                            crate::pcode_opt::VecIntDest::Scalar(d) => {
                                is_dest_dead(d, &dead_regs, &scratch_u)
                            }
                            crate::pcode_opt::VecIntDest::None => false,
                        };
                        if !d_dead {
                            match dst {
                                crate::pcode_opt::VecIntDest::Vec(v) => {
                                    mark_vec_killed(v, &mut dead_regs, &mut scratch_u)
                                }
                                crate::pcode_opt::VecIntDest::Scalar(d) => {
                                    mark_dest_killed(d, &mut dead_regs, &mut scratch_u)
                                }
                                crate::pcode_opt::VecIntDest::None => {}
                            }
                            let reads_a =
                                !matches!(kind, crate::pcode_opt::VecIntKind::ScalarToVecZero(_))
                                    && !(matches!(kind, crate::pcode_opt::VecIntKind::Splat(_))
                                        && scalar.is_some());
                            if reads_a {
                                mark_vec_live(a, &mut dead_regs, &mut scratch_u);
                            }
                            if let Some(bl) = b {
                                mark_vec_live(bl, &mut dead_regs, &mut scratch_u);
                            }
                            if let Some(cl) = c {
                                mark_vec_live(cl, &mut dead_regs, &mut scratch_u);
                            }
                            if let Some(s) = scalar {
                                mark_operand_live(s, &mut dead_regs, &mut scratch_u);
                            }
                        }
                    }
                }
                OptOp::VecMem {
                    is_store,
                    addr,
                    lo,
                    hi,
                } => {
                    dead_regs.clear();
                    mark_operand_live(addr, &mut dead_regs, &mut scratch_u);
                    if is_store {
                        mark_vec_live(lo, &mut dead_regs, &mut scratch_u);
                        if let Some(h) = hi {
                            mark_vec_live(h, &mut dead_regs, &mut scratch_u);
                        }
                    }
                }
                OptOp::CBranch { cond, .. } => {
                    dead_regs.clear();
                    mark_operand_live(cond, &mut dead_regs, &mut scratch_u);
                }
                OptOp::BranchInd { target } => {
                    dead_regs.clear();
                    mark_operand_live(target, &mut dead_regs, &mut scratch_u);
                }
                OptOp::ArmBranchInd { target, tmode, .. } => {
                    dead_regs.clear();
                    mark_operand_live(target, &mut dead_regs, &mut scratch_u);
                    mark_operand_live(tmode, &mut dead_regs, &mut scratch_u);
                }
                OptOp::Branch { .. } | OptOp::CallOtherInline { .. } => {
                    dead_regs.clear();
                }
                OptOp::CsrAccess { val, .. } | OptOp::FastSysreg { val, .. } => {
                    dead_regs.clear();
                    if let Some(v) = val {
                        mark_operand_live(v, &mut dead_regs, &mut scratch_u);
                    }
                }
                OptOp::RvvOp { scalar, .. } => {
                    dead_regs.clear();
                    if let Some(s) = scalar {
                        mark_operand_live(s, &mut dead_regs, &mut scratch_u);
                    }
                }
                OptOp::AvxGather { base_addr, .. } => {
                    dead_regs.clear();
                    mark_operand_live(base_addr, &mut dead_regs, &mut scratch_u);
                }
            }
        }
    }
    dead_regs
}

/// Identifies pure `Alu`/`SubPiece` ops inside a straight-line instruction (`!has_intra_branch`)
/// that should be deferred onto the lazy-flag DAG:
/// - Writes to 1-byte architectural flag registers in `flag_bytes` (so `PF`/`OF`/`CF`/`SF`/`ZF`
///   and their `popcnt`/shift chains are skipped unless actually read or flushed on a cold exit).
/// - Writes to non-overlapping `ssa_uniques` that are consumed **solely** by deferred ops.
#[must_use]
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub(crate) fn compute_deferrable_ops(
    ops: &[OptOp],
    ssa_uniques: &FastSet<(u32, u8)>,
    flag_bytes: &FastSet<u32>,
) -> Vec<bool> {
    let mut defer = vec![false; ops.len()];
    if flag_bytes.is_empty()
        || ops.is_empty()
        || ops
            .iter()
            .any(|op| matches!(op, OptOp::StoreRamSpan { .. }))
    {
        return defer;
    }
    let mut hot_uniques: FastSet<(u32, u8)> = new_fast_set();
    let mark_hot_u = |op: OptOperand, set: &mut FastSet<(u32, u8)>| {
        if let OptOperand::Unique { offset, size } = op {
            set.insert((offset, size));
        }
    };
    for (idx, &op) in ops.iter().enumerate().rev() {
        match op {
            OptOp::Alu { dst, lhs, rhs, .. } => {
                let is_defer = match dst {
                    OptDest::Reg { offset, size: 1 } => flag_bytes.contains(&offset),
                    OptDest::Unique { offset, size } => {
                        ssa_uniques.contains(&(offset, size))
                            && !hot_uniques.contains(&(offset, size))
                    }
                    _ => false,
                };
                if is_defer {
                    defer[idx] = true;
                } else {
                    if let OptDest::Unique { offset, size } = dst {
                        hot_uniques.remove(&(offset, size));
                    }
                    mark_hot_u(lhs, &mut hot_uniques);
                    if let Some(r) = rhs {
                        mark_hot_u(r, &mut hot_uniques);
                    }
                }
            }
            OptOp::SubPiece { dst, src, .. } => {
                let is_defer = match dst {
                    OptDest::Reg { offset, size: 1 } => flag_bytes.contains(&offset),
                    OptDest::Unique { offset, size } => {
                        ssa_uniques.contains(&(offset, size))
                            && !hot_uniques.contains(&(offset, size))
                    }
                    _ => false,
                };
                if is_defer {
                    defer[idx] = true;
                } else {
                    if let OptDest::Unique { offset, size } = dst {
                        hot_uniques.remove(&(offset, size));
                    }
                    mark_hot_u(src, &mut hot_uniques);
                }
            }
            OptOp::LoadRam { dst, addr } | OptOp::LoadSpace { dst, addr, .. } => {
                if let OptDest::Unique { offset, size } = dst {
                    hot_uniques.remove(&(offset, size));
                }
                mark_hot_u(addr, &mut hot_uniques);
            }
            OptOp::LoadRamPair {
                addr,
                dst_lo,
                dst_hi,
            } => {
                for d in [dst_lo, dst_hi] {
                    if let OptDest::Unique { offset, size } = d {
                        hot_uniques.remove(&(offset, size));
                    }
                }
                mark_hot_u(addr, &mut hot_uniques);
            }
            OptOp::StoreRam { addr, val } | OptOp::StoreSpace { addr, val, .. } => {
                mark_hot_u(addr, &mut hot_uniques);
                mark_hot_u(val, &mut hot_uniques);
            }
            OptOp::StoreRamPair { addr, lo, hi } => {
                mark_hot_u(addr, &mut hot_uniques);
                mark_hot_u(lo, &mut hot_uniques);
                mark_hot_u(hi, &mut hot_uniques);
            }
            OptOp::StoreRamQuad { addr, words } => {
                mark_hot_u(addr, &mut hot_uniques);
                for w in words {
                    mark_hot_u(w, &mut hot_uniques);
                }
            }
            OptOp::StoreRamSpan { addr, .. } => {
                mark_hot_u(addr, &mut hot_uniques);
            }
            OptOp::ZeroCacheLine { addr } => {
                mark_hot_u(addr, &mut hot_uniques);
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
                for d in [dst_q, dst_r] {
                    if let OptDest::Unique { offset, size } = d {
                        hot_uniques.remove(&(offset, size));
                    }
                }
                mark_hot_u(lo, &mut hot_uniques);
                mark_hot_u(hi, &mut hot_uniques);
                mark_hot_u(div, &mut hot_uniques);
            }
            OptOp::BailIfNonZero { cond } => {
                mark_hot_u(cond, &mut hot_uniques);
            }
            OptOp::DivRem { dst, lhs, rhs, .. } | OptOp::UMulHi { dst, lhs, rhs } => {
                if let OptDest::Unique { offset, size } = dst {
                    hot_uniques.remove(&(offset, size));
                }
                mark_hot_u(lhs, &mut hot_uniques);
                mark_hot_u(rhs, &mut hot_uniques);
            }
            OptOp::Float { dst, lhs, rhs, .. } => {
                if let OptDest::Unique { offset, size } = dst {
                    hot_uniques.remove(&(offset, size));
                }
                mark_hot_u(lhs, &mut hot_uniques);
                if let Some(r) = rhs {
                    mark_hot_u(r, &mut hot_uniques);
                }
            }
            OptOp::FloatExt { dst, a, b, c, .. } => {
                if let OptDest::Unique { offset, size } = dst {
                    hot_uniques.remove(&(offset, size));
                }
                mark_hot_u(a, &mut hot_uniques);
                if let Some(bv) = b {
                    mark_hot_u(bv, &mut hot_uniques);
                }
                if let Some(cv) = c {
                    mark_hot_u(cv, &mut hot_uniques);
                }
            }
            OptOp::VecFloat { .. } => {}
            OptOp::VecInt { dst, scalar, .. } => {
                if let crate::pcode_opt::VecIntDest::Scalar(OptDest::Unique { offset, size }) = dst
                {
                    hot_uniques.remove(&(offset, size));
                }
                if let Some(s) = scalar {
                    mark_hot_u(s, &mut hot_uniques);
                }
            }
            OptOp::VecMem { addr, .. } => mark_hot_u(addr, &mut hot_uniques),
            OptOp::CBranch { cond, .. } => {
                // Allow a deferred `CBranch` condition (`BoolXor`/`IntEqual`/etc. on flags) to
                // fold algebraically in `LazyFlags` before `read_operand` evaluates it.
                if let OptOperand::Unique { offset, size } = cond
                    && !ssa_uniques.contains(&(offset, size))
                {
                    mark_hot_u(cond, &mut hot_uniques);
                }
            }
            OptOp::BranchInd { target } => mark_hot_u(target, &mut hot_uniques),
            OptOp::ArmBranchInd { target, tmode, .. } => {
                mark_hot_u(target, &mut hot_uniques);
                mark_hot_u(tmode, &mut hot_uniques);
            }
            OptOp::CsrAccess { dst, val, .. } | OptOp::FastSysreg { dst, val, .. } => {
                if let Some(OptDest::Unique { offset, size }) = dst {
                    hot_uniques.remove(&(offset, size));
                }
                if let Some(v) = val {
                    mark_hot_u(v, &mut hot_uniques);
                }
            }
            OptOp::RvvOp { scalar, .. } => {
                if let Some(s) = scalar {
                    mark_hot_u(s, &mut hot_uniques);
                }
            }
            OptOp::AvxGather { base_addr, .. } => mark_hot_u(base_addr, &mut hot_uniques),
            OptOp::Branch { .. } | OptOp::CallOtherInline { .. } => {}
        }
    }
    defer
}

/// Byte-level liveness state for backward dead-store elimination.
///
/// Tracks `dead_regs` (bytes guaranteed to be overwritten before any read, fault, or exit) and
/// `live_unique` (bytes of `unique` scratch read before instruction end).
/// Representing register liveness by its complement (`dead_regs`) lets the infinite/unknown
/// architectural register space start with "all bytes live" (`dead_regs.clear()`) in O(1) at
/// every exit, bailout, or fault point.
use crate::byte_set::{
    InlineByteSet, is_dest_dead_inline, mark_dest_killed_inline, mark_operand_live_inline,
};

pub(crate) fn eliminate_dead_stores(
    insts: &mut [OptInst],
    scratch_reg_bytes: &FastSet<u32>,
    min_regs_bytes: &mut usize,
) {
    let mut dead_regs = InlineByteSet::default();
    dead_regs.reset_from(scratch_reg_bytes);
    let mut live_unique = InlineByteSet::default();
    let mut keep: Vec<bool> = Vec::new();

    for inst in insts.iter_mut().rev() {
        let OptInstKind::Ops {
            ops,
            undo_slots,
            may_fault,
            ..
        } = &mut inst.kind
        else {
            // Bailout exposes every architectural register to Tier-0.
            dead_regs.reset_from(scratch_reg_bytes);
            continue;
        };
        let has_intra_branch = is_inst_intra_branch(ops);
        // Preserve intra-instruction branch indices verbatim by skipping op removal when an
        // instruction contains forward intra-op branches.
        if has_intra_branch {
            dead_regs.reset_from(scratch_reg_bytes);
            continue;
        }
        // `unique` temporaries are strictly scoped to a single guest instruction.
        live_unique.clear();
        keep.clear();
        keep.resize(ops.len(), true);
        let mut had_fault_or_exit = false;
        let mut any_dropped = false;

        for (idx, op) in ops.iter().enumerate().rev() {
            match *op {
                OptOp::Branch {
                    target: BranchTarget::ExternalPc(_),
                }
                | OptOp::CBranch {
                    target: BranchTarget::ExternalPc(_),
                    cond: _,
                }
                | OptOp::BranchInd { .. }
                | OptOp::ArmBranchInd { .. } => {
                    dead_regs.reset_from(scratch_reg_bytes);
                    had_fault_or_exit = true;
                    if let OptOp::CBranch { cond, .. } = *op {
                        mark_operand_live_inline(cond, &mut dead_regs, &mut live_unique);
                    } else if let OptOp::BranchInd { target } = *op {
                        mark_operand_live_inline(target, &mut dead_regs, &mut live_unique);
                    } else if let OptOp::ArmBranchInd { target, tmode, .. } = *op {
                        mark_operand_live_inline(target, &mut dead_regs, &mut live_unique);
                        mark_operand_live_inline(tmode, &mut dead_regs, &mut live_unique);
                    }
                }
                OptOp::LoadRam { dst, addr } | OptOp::LoadSpace { dst, addr, .. } => {
                    // Loads can fault and must keep exact architectural state at fault point.
                    mark_dest_killed_inline(dst, &mut dead_regs, &mut live_unique);
                    dead_regs.reset_from(scratch_reg_bytes);
                    had_fault_or_exit = true;
                    mark_operand_live_inline(addr, &mut dead_regs, &mut live_unique);
                }
                OptOp::LoadRamPair {
                    addr,
                    dst_lo,
                    dst_hi,
                } => {
                    mark_dest_killed_inline(dst_lo, &mut dead_regs, &mut live_unique);
                    mark_dest_killed_inline(dst_hi, &mut dead_regs, &mut live_unique);
                    dead_regs.reset_from(scratch_reg_bytes);
                    had_fault_or_exit = true;
                    mark_operand_live_inline(addr, &mut dead_regs, &mut live_unique);
                }
                OptOp::StoreRam { addr, val } | OptOp::StoreSpace { addr, val, .. } => {
                    dead_regs.reset_from(scratch_reg_bytes);
                    had_fault_or_exit = true;
                    mark_operand_live_inline(addr, &mut dead_regs, &mut live_unique);
                    mark_operand_live_inline(val, &mut dead_regs, &mut live_unique);
                }
                OptOp::StoreRamPair { addr, lo, hi } => {
                    dead_regs.reset_from(scratch_reg_bytes);
                    had_fault_or_exit = true;
                    mark_operand_live_inline(addr, &mut dead_regs, &mut live_unique);
                    mark_operand_live_inline(lo, &mut dead_regs, &mut live_unique);
                    mark_operand_live_inline(hi, &mut dead_regs, &mut live_unique);
                }
                OptOp::StoreRamQuad { addr, words } => {
                    dead_regs.reset_from(scratch_reg_bytes);
                    had_fault_or_exit = true;
                    mark_operand_live_inline(addr, &mut dead_regs, &mut live_unique);
                    for w in words {
                        mark_operand_live_inline(w, &mut dead_regs, &mut live_unique);
                    }
                }
                OptOp::StoreRamSpan {
                    addr,
                    src_unique,
                    byte_len,
                } => {
                    dead_regs.reset_from(scratch_reg_bytes);
                    had_fault_or_exit = true;
                    mark_operand_live_inline(addr, &mut dead_regs, &mut live_unique);
                    for b in 0..u32::from(byte_len) {
                        if let Some(byte) = src_unique.checked_add(b) {
                            live_unique.insert(byte);
                        }
                    }
                }
                OptOp::ZeroCacheLine { addr } => {
                    dead_regs.reset_from(scratch_reg_bytes);
                    had_fault_or_exit = true;
                    mark_operand_live_inline(addr, &mut dead_regs, &mut live_unique);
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
                    mark_dest_killed_inline(dst_q, &mut dead_regs, &mut live_unique);
                    mark_dest_killed_inline(dst_r, &mut dead_regs, &mut live_unique);
                    dead_regs.reset_from(scratch_reg_bytes);
                    had_fault_or_exit = true;
                    mark_operand_live_inline(lo, &mut dead_regs, &mut live_unique);
                    mark_operand_live_inline(hi, &mut dead_regs, &mut live_unique);
                    mark_operand_live_inline(div, &mut dead_regs, &mut live_unique);
                }
                OptOp::BailIfNonZero { cond } => {
                    dead_regs.reset_from(scratch_reg_bytes);
                    had_fault_or_exit = true;
                    mark_operand_live_inline(cond, &mut dead_regs, &mut live_unique);
                }
                OptOp::DivRem { dst, lhs, rhs, .. } => {
                    mark_dest_killed_inline(dst, &mut dead_regs, &mut live_unique);
                    dead_regs.reset_from(scratch_reg_bytes);
                    had_fault_or_exit = true;
                    mark_operand_live_inline(lhs, &mut dead_regs, &mut live_unique);
                    mark_operand_live_inline(rhs, &mut dead_regs, &mut live_unique);
                }
                OptOp::Float { dst, lhs, rhs, .. } => {
                    mark_dest_killed_inline(dst, &mut dead_regs, &mut live_unique);
                    dead_regs.reset_from(scratch_reg_bytes);
                    had_fault_or_exit = true;
                    mark_operand_live_inline(lhs, &mut dead_regs, &mut live_unique);
                    if let Some(r) = rhs {
                        mark_operand_live_inline(r, &mut dead_regs, &mut live_unique);
                    }
                }
                OptOp::FloatExt { dst, a, b, c, .. } => {
                    mark_dest_killed_inline(dst, &mut dead_regs, &mut live_unique);
                    dead_regs.reset_from(scratch_reg_bytes);
                    had_fault_or_exit = true;
                    mark_operand_live_inline(a, &mut dead_regs, &mut live_unique);
                    if let Some(bv) = b {
                        mark_operand_live_inline(bv, &mut dead_regs, &mut live_unique);
                    }
                    if let Some(cv) = c {
                        mark_operand_live_inline(cv, &mut dead_regs, &mut live_unique);
                    }
                }
                OptOp::VecFloat {
                    kind, dst, a, b, c, ..
                } => {
                    if kind.is_pure_move() && is_vec_dead_inline(dst, &dead_regs, &live_unique) {
                        keep[idx] = false;
                        any_dropped = true;
                    } else {
                        mark_vec_killed_inline(dst, &mut dead_regs, &mut live_unique);
                        if !kind.is_pure_move() {
                            dead_regs.reset_from(scratch_reg_bytes);
                            had_fault_or_exit = true;
                        }
                        if kind != crate::pcode_opt::VecFloatKind::Zero {
                            mark_vec_live_inline(a, &mut dead_regs, &mut live_unique);
                        }
                        if let Some(bl) = b {
                            mark_vec_live_inline(bl, &mut dead_regs, &mut live_unique);
                        }
                        if let Some(cl) = c {
                            mark_vec_live_inline(cl, &mut dead_regs, &mut live_unique);
                        }
                    }
                }
                OptOp::VecInt {
                    kind,
                    dst,
                    a,
                    b,
                    c,
                    scalar,
                } => {
                    if let crate::pcode_opt::VecIntKind::ZeroBank {
                        base,
                        stride,
                        count,
                        start_off,
                        end_off,
                    } = kind
                    {
                        for i in 0..u32::from(count) {
                            let rb = base + i * u32::from(stride);
                            let mut sub = u32::from(start_off);
                            while sub + 16 <= u32::from(end_off) {
                                mark_vec_killed_inline(
                                    crate::pcode_opt::VecLoc::Reg(rb + sub),
                                    &mut dead_regs,
                                    &mut live_unique,
                                );
                                sub += 16;
                            }
                        }
                    } else {
                        let d_dead = match dst {
                            crate::pcode_opt::VecIntDest::Vec(v) => {
                                is_vec_dead_inline(v, &dead_regs, &live_unique)
                            }
                            crate::pcode_opt::VecIntDest::Scalar(d) => {
                                is_dest_dead_inline(d, &dead_regs, &live_unique)
                            }
                            crate::pcode_opt::VecIntDest::None => false,
                        };
                        if d_dead {
                            keep[idx] = false;
                            any_dropped = true;
                        } else {
                            match dst {
                                crate::pcode_opt::VecIntDest::Vec(v) => {
                                    mark_vec_killed_inline(v, &mut dead_regs, &mut live_unique)
                                }
                                crate::pcode_opt::VecIntDest::Scalar(d) => {
                                    mark_dest_killed_inline(d, &mut dead_regs, &mut live_unique)
                                }
                                crate::pcode_opt::VecIntDest::None => {}
                            }
                            let reads_a =
                                !matches!(kind, crate::pcode_opt::VecIntKind::ScalarToVecZero(_))
                                    && !(matches!(kind, crate::pcode_opt::VecIntKind::Splat(_))
                                        && scalar.is_some());
                            if reads_a {
                                mark_vec_live_inline(a, &mut dead_regs, &mut live_unique);
                            }
                            if let Some(bl) = b {
                                mark_vec_live_inline(bl, &mut dead_regs, &mut live_unique);
                            }
                            if let Some(cl) = c {
                                mark_vec_live_inline(cl, &mut dead_regs, &mut live_unique);
                            }
                            if let Some(s) = scalar {
                                mark_operand_live_inline(s, &mut dead_regs, &mut live_unique);
                            }
                        }
                    }
                }
                OptOp::VecMem {
                    is_store,
                    addr,
                    lo,
                    hi,
                } => {
                    if !is_store {
                        mark_vec_killed_inline(lo, &mut dead_regs, &mut live_unique);
                        if let Some(h) = hi {
                            mark_vec_killed_inline(h, &mut dead_regs, &mut live_unique);
                        }
                    }
                    dead_regs.reset_from(scratch_reg_bytes);
                    had_fault_or_exit = true;
                    mark_operand_live_inline(addr, &mut dead_regs, &mut live_unique);
                    if is_store {
                        mark_vec_live_inline(lo, &mut dead_regs, &mut live_unique);
                        if let Some(h) = hi {
                            mark_vec_live_inline(h, &mut dead_regs, &mut live_unique);
                        }
                    }
                }
                OptOp::UMulHi { dst, lhs, rhs } => {
                    if is_dest_dead_inline(dst, &dead_regs, &live_unique) {
                        keep[idx] = false;
                        any_dropped = true;
                    } else {
                        mark_dest_killed_inline(dst, &mut dead_regs, &mut live_unique);
                        mark_operand_live_inline(lhs, &mut dead_regs, &mut live_unique);
                        mark_operand_live_inline(rhs, &mut dead_regs, &mut live_unique);
                    }
                }
                OptOp::Alu { dst, lhs, rhs, .. } => {
                    if is_dest_dead_inline(dst, &dead_regs, &live_unique) {
                        keep[idx] = false;
                        any_dropped = true;
                    } else {
                        mark_dest_killed_inline(dst, &mut dead_regs, &mut live_unique);
                        mark_operand_live_inline(lhs, &mut dead_regs, &mut live_unique);
                        if let Some(r) = rhs {
                            mark_operand_live_inline(r, &mut dead_regs, &mut live_unique);
                        }
                    }
                }
                OptOp::SubPiece { dst, src, .. } => {
                    if is_dest_dead_inline(dst, &dead_regs, &live_unique) {
                        keep[idx] = false;
                        any_dropped = true;
                    } else {
                        mark_dest_killed_inline(dst, &mut dead_regs, &mut live_unique);
                        mark_operand_live_inline(src, &mut dead_regs, &mut live_unique);
                    }
                }
                OptOp::CallOtherInline { .. } => {
                    dead_regs.reset_from(scratch_reg_bytes);
                    had_fault_or_exit = true;
                }
                OptOp::CsrAccess { dst, val, .. } | OptOp::FastSysreg { dst, val, .. } => {
                    if let Some(d) = dst {
                        mark_dest_killed_inline(d, &mut dead_regs, &mut live_unique);
                    }
                    dead_regs.reset_from(scratch_reg_bytes);
                    had_fault_or_exit = true;
                    if let Some(v) = val {
                        mark_operand_live_inline(v, &mut dead_regs, &mut live_unique);
                    }
                }
                OptOp::RvvOp { scalar, .. } => {
                    dead_regs.reset_from(scratch_reg_bytes);
                    had_fault_or_exit = true;
                    if let Some(s) = scalar {
                        mark_operand_live_inline(s, &mut dead_regs, &mut live_unique);
                    }
                }
                OptOp::AvxGather { base_addr, .. } => {
                    dead_regs.reset_from(scratch_reg_bytes);
                    had_fault_or_exit = true;
                    mark_operand_live_inline(base_addr, &mut dead_regs, &mut live_unique);
                }
                OptOp::Branch { .. } | OptOp::CBranch { .. } => {
                    dead_regs.reset_from(scratch_reg_bytes);
                }
            }
        }

        if any_dropped {
            let mut cursor = 0usize;
            ops.retain(|_| {
                let k = keep[cursor];
                cursor += 1;
                k
            });
            if had_fault_or_exit {
                // Recompute undo slots after removing dead register writes before a fault;
                // propagate any qword-collapse bump into `min_regs_bytes`.
                let mut undo_min = *min_regs_bytes;
                if let Ok(recomputed) = collect_undo_slots(ops, false, &mut undo_min) {
                    *undo_slots = recomputed;
                    *min_regs_bytes = (*min_regs_bytes).max(undo_min);
                }
            }
        }
        // A faulting instruction rolls back to its entry via `undo_slots`, so register writes
        // before its faulting op must not kill an earlier instruction's write to the same bytes.
        if *may_fault {
            dead_regs.reset_from(scratch_reg_bytes);
        }
    }
}

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
fn is_dest_dead(dst: OptDest, dead_regs: &FastSet<u32>, live_unique: &FastSet<u32>) -> bool {
    match dst {
        OptDest::Reg { offset, size } => (0..u32::from(size)).all(|b| {
            offset
                .checked_add(b)
                .is_some_and(|byte| dead_regs.contains(&byte))
        }),
        OptDest::Unique { offset, size } => (0..u32::from(size)).all(|b| {
            offset
                .checked_add(b)
                .is_some_and(|byte| !live_unique.contains(&byte))
        }),
    }
}

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
fn mark_dest_killed(dst: OptDest, dead_regs: &mut FastSet<u32>, live_unique: &mut FastSet<u32>) {
    match dst {
        OptDest::Reg { offset, size } => {
            for b in 0..u32::from(size) {
                if let Some(byte) = offset.checked_add(b) {
                    dead_regs.insert(byte);
                }
            }
        }
        OptDest::Unique { offset, size } => {
            for b in 0..u32::from(size) {
                if let Some(byte) = offset.checked_add(b) {
                    live_unique.remove(&byte);
                }
            }
        }
    }
}

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
fn mark_operand_live(
    operand: OptOperand,
    dead_regs: &mut FastSet<u32>,
    live_unique: &mut FastSet<u32>,
) {
    match operand {
        OptOperand::Const { .. } => {}
        OptOperand::Reg { offset, size } => {
            for b in 0..u32::from(size) {
                if let Some(byte) = offset.checked_add(b) {
                    dead_regs.remove(&byte);
                }
            }
        }
        OptOperand::Unique { offset, size } => {
            for b in 0..u32::from(size) {
                if let Some(byte) = offset.checked_add(b) {
                    live_unique.insert(byte);
                }
            }
        }
    }
}

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
fn is_vec_dead(
    loc: crate::pcode_opt::VecLoc,
    dead_regs: &FastSet<u32>,
    live_unique: &FastSet<u32>,
) -> bool {
    match loc {
        crate::pcode_opt::VecLoc::Reg(off) => (0..16u32).all(|b| {
            off.checked_add(b)
                .is_some_and(|byte| dead_regs.contains(&byte))
        }),
        crate::pcode_opt::VecLoc::Unique(off) => (0..16u32).all(|b| {
            off.checked_add(b)
                .is_some_and(|byte| !live_unique.contains(&byte))
        }),
    }
}

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
fn mark_vec_killed(
    loc: crate::pcode_opt::VecLoc,
    dead_regs: &mut FastSet<u32>,
    live_unique: &mut FastSet<u32>,
) {
    match loc {
        crate::pcode_opt::VecLoc::Reg(off) => {
            for b in 0..16u32 {
                if let Some(byte) = off.checked_add(b) {
                    dead_regs.insert(byte);
                }
            }
        }
        crate::pcode_opt::VecLoc::Unique(off) => {
            for b in 0..16u32 {
                if let Some(byte) = off.checked_add(b) {
                    live_unique.remove(&byte);
                }
            }
        }
    }
}

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
fn mark_vec_live(
    loc: crate::pcode_opt::VecLoc,
    dead_regs: &mut FastSet<u32>,
    live_unique: &mut FastSet<u32>,
) {
    match loc {
        crate::pcode_opt::VecLoc::Reg(off) => {
            for b in 0..16u32 {
                if let Some(byte) = off.checked_add(b) {
                    dead_regs.remove(&byte);
                }
            }
        }
        crate::pcode_opt::VecLoc::Unique(off) => {
            for b in 0..16u32 {
                if let Some(byte) = off.checked_add(b) {
                    live_unique.insert(byte);
                }
            }
        }
    }
}

fn is_vec_dead_inline(
    loc: crate::pcode_opt::VecLoc,
    dead_regs: &InlineByteSet,
    live_unique: &InlineByteSet,
) -> bool {
    match loc {
        crate::pcode_opt::VecLoc::Reg(off) => (0..16u32).all(|b| {
            off.checked_add(b)
                .is_some_and(|byte| dead_regs.contains(byte))
        }),
        crate::pcode_opt::VecLoc::Unique(off) => (0..16u32).all(|b| {
            off.checked_add(b)
                .is_some_and(|byte| !live_unique.contains(byte))
        }),
    }
}

fn mark_vec_killed_inline(
    loc: crate::pcode_opt::VecLoc,
    dead_regs: &mut InlineByteSet,
    live_unique: &mut InlineByteSet,
) {
    match loc {
        crate::pcode_opt::VecLoc::Reg(off) => {
            for b in 0..16u32 {
                if let Some(byte) = off.checked_add(b) {
                    dead_regs.insert(byte);
                }
            }
        }
        crate::pcode_opt::VecLoc::Unique(off) => {
            for b in 0..16u32 {
                if let Some(byte) = off.checked_add(b) {
                    live_unique.remove(byte);
                }
            }
        }
    }
}

fn mark_vec_live_inline(
    loc: crate::pcode_opt::VecLoc,
    dead_regs: &mut InlineByteSet,
    live_unique: &mut InlineByteSet,
) {
    match loc {
        crate::pcode_opt::VecLoc::Reg(off) => {
            for b in 0..16u32 {
                if let Some(byte) = off.checked_add(b) {
                    dead_regs.remove(byte);
                }
            }
        }
        crate::pcode_opt::VecLoc::Unique(off) => {
            for b in 0..16u32 {
                if let Some(byte) = off.checked_add(b) {
                    live_unique.insert(byte);
                }
            }
        }
    }
}
