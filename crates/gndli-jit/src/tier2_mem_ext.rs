// SPDX-License-Identifier: MIT OR Apache-2.0
//! Extended Tier-2 memory/arithmetic emitters (`StoreRamSpan`, `UDiv128`) and shared unique-slot
//! overlap analysis split from `tier2_mem.rs` / `tier2_emit.rs` to keep every file `< 1,200` LOC.

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{Block as ClifBlock, InstBuilder, Value, types};
use cranelift_frontend::FunctionBuilder;

use gndli_core::{AddressSpaceId, ArchId, FastSet, new_fast_set};
use gndli_sleigh::IsaInfo;

use crate::abi::{ctx_off, shadow_frame_off};
use crate::pcode_opt::{OptBlock, OptDest, OptInstKind, OptOp, OptOperand};
use crate::tier2_alu::mask_val;
use crate::tier2_emit::{LowerEnv, emit_mem_load_u, emit_mem_store, read_operand, write_dest};
use crate::tier2_mem::{
    WideStoreTarget, emit_check_store_status, emit_wide_write_tlb_dispatch,
    invalidate_cached_all_in_block,
};

/// Arguments for [`emit_store_ram_span`].
pub(crate) struct StoreSpanArgs {
    pub(crate) guest_addr: Value,
    pub(crate) src_unique: u32,
    pub(crate) byte_len: u8,
    pub(crate) fault_blk: ClifBlock,
    pub(crate) direct_smc_blk: Option<ClifBlock>,
}

/// Emits an atomic contiguous `1..=128`-byte store from `unique[src_unique..src_unique+byte_len]`.
///
/// In-page hits write directly via the inline TLB; TLB misses and cross-page spans fall back to
/// `helper_mem_store_span` (which executes atomic cross-page writes in RAM and bails to Tier-0
/// only if a cross-page write faults).
pub(crate) fn emit_store_ram_span(
    b: &mut FunctionBuilder<'_>,
    env: &LowerEnv,
    args: StoreSpanArgs,
) {
    let StoreSpanArgs {
        guest_addr,
        src_unique,
        byte_len,
        fault_blk,
        direct_smc_blk,
    } = args;
    let uptr = env.unique_ptr.unwrap_or_else(|| {
        b.ins().load(
            env.ptr_ty,
            env.flags.vm,
            env.ctx_ptr,
            ctx_off::UNIQUE_PTR as i32,
        )
    });
    emit_wide_write_tlb_dispatch(
        b,
        env,
        WideStoreTarget {
            guest_addr,
            span_bytes: byte_len,
            fault_blk,
            direct_smc_blk,
        },
        |b, host_ptr| {
            let mut cursor = 0u32;
            let total = u32::from(byte_len);
            while cursor < total {
                let rem = total - cursor;
                let sz: u8 = if rem >= 8 {
                    8
                } else if rem >= 4 {
                    4
                } else if rem >= 2 {
                    2
                } else {
                    1
                };
                let v =
                    emit_mem_load_u(b, env.flags.unique, uptr, (src_unique + cursor) as i32, sz);
                emit_mem_store(b, env.flags.mem, host_ptr, cursor as i32, v, sz);
                cursor += u32::from(sz);
            }
        },
        |b, addr| {
            let su = b.ins().iconst(types::I32, i64::from(src_unique));
            let bl = b.ins().iconst(types::I32, i64::from(byte_len));
            env.call_frame_helper::<{ shadow_frame_off::STORE_SPAN }>(
                b,
                env.sigs.store_span,
                &[env.ctx_ptr, addr, su, bl],
            )
        },
    );
}

/// Quotient and remainder returned by [`emit_udiv128`].
pub(crate) struct Div128Result {
    pub(crate) quot: Value,
    pub(crate) rem: Value,
}

/// Emits checked `128 / 64` unsigned (`signed = false`) or signed (`signed = true`) division
/// (bailing to `bail_blk` on division by zero or quotient overflow).
pub(crate) fn emit_div128(
    b: &mut FunctionBuilder<'_>,
    env: &LowerEnv,
    lo: Value,
    hi: Value,
    div: Value,
    signed: bool,
    bail_blk: ClifBlock,
) -> Div128Result {
    let quot = if signed {
        env.call_frame_helper_i64::<{ shadow_frame_off::SDIV128 }>(
            b,
            env.sigs.udiv128,
            &[env.ctx_ptr, lo, hi, div],
        )
    } else {
        env.call_frame_helper_i64::<{ shadow_frame_off::UDIV128 }>(
            b,
            env.sigs.udiv128,
            &[env.ctx_ptr, lo, hi, div],
        )
    };
    let reason = b.ins().load(
        types::I32,
        env.flags.vm,
        env.ctx_ptr,
        ctx_off::EXIT_REASON as i32,
    );
    let ok_blk = b.create_block();
    let is_err = b.ins().icmp_imm_s(IntCC::NotEqual, reason, 0);
    b.ins().brif(is_err, bail_blk, &[], ok_blk, &[]);
    b.switch_to_block(ok_blk);
    let rem = b.ins().load(
        types::I64,
        env.flags.vm,
        env.ctx_ptr,
        shadow_frame_off::PAIR_HI as i32,
    );
    Div128Result { quot, rem }
}

fn collect_all_uniques(ops: &[OptOp]) -> FastSet<(u32, u8)> {
    let mut all: FastSet<(u32, u8)> = new_fast_set();
    let record_op = |set: &mut FastSet<(u32, u8)>, op: OptOperand| {
        if let OptOperand::Unique { offset, size } = op {
            set.insert((offset, size));
        }
    };
    let record_dst = |set: &mut FastSet<(u32, u8)>, dst: OptDest| {
        if let OptDest::Unique { offset, size } = dst {
            set.insert((offset, size));
        }
    };
    for &op in ops {
        match op {
            OptOp::Alu { dst, lhs, rhs, .. } => {
                record_op(&mut all, lhs);
                if let Some(r) = rhs {
                    record_op(&mut all, r);
                }
                record_dst(&mut all, dst);
            }
            OptOp::SubPiece { dst, src, .. } => {
                record_op(&mut all, src);
                record_dst(&mut all, dst);
            }
            OptOp::LoadRam { dst, addr } | OptOp::LoadSpace { dst, addr, .. } => {
                record_op(&mut all, addr);
                record_dst(&mut all, dst);
            }
            OptOp::StoreRam { addr, val } | OptOp::StoreSpace { addr, val, .. } => {
                record_op(&mut all, addr);
                record_op(&mut all, val);
            }
            OptOp::StoreRamPair { addr, lo, hi } => {
                record_op(&mut all, addr);
                record_op(&mut all, lo);
                record_op(&mut all, hi);
            }
            OptOp::LoadRamPair {
                addr,
                dst_lo,
                dst_hi,
            } => {
                record_op(&mut all, addr);
                record_dst(&mut all, dst_lo);
                record_dst(&mut all, dst_hi);
            }
            OptOp::StoreRamQuad { addr, words } => {
                record_op(&mut all, addr);
                for w in words {
                    record_op(&mut all, w);
                }
            }
            OptOp::ZeroCacheLine { addr } | OptOp::StoreRamSpan { addr, .. } => {
                record_op(&mut all, addr);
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
                for op in [lo, hi, div] {
                    record_op(&mut all, op);
                }
                record_dst(&mut all, dst_q);
                record_dst(&mut all, dst_r);
            }
            OptOp::BailIfNonZero { cond } => {
                record_op(&mut all, cond);
            }
            OptOp::DivRem { dst, lhs, rhs, .. } | OptOp::UMulHi { dst, lhs, rhs } => {
                record_op(&mut all, lhs);
                record_op(&mut all, rhs);
                record_dst(&mut all, dst);
            }
            OptOp::Float { dst, lhs, rhs, .. } => {
                record_op(&mut all, lhs);
                if let Some(r) = rhs {
                    record_op(&mut all, r);
                }
                record_dst(&mut all, dst);
            }
            OptOp::FloatExt { dst, a, b, c, .. } => {
                record_op(&mut all, a);
                if let Some(bv) = b {
                    record_op(&mut all, bv);
                }
                if let Some(cv) = c {
                    record_op(&mut all, cv);
                }
                record_dst(&mut all, dst);
            }
            OptOp::VecFloat {
                kind, dst, a, b, c, ..
            } => {
                let mut rec_v = |loc: crate::pcode_opt::VecLoc| {
                    if let crate::pcode_opt::VecLoc::Unique(off) = loc {
                        all.insert((off, 16));
                    }
                };
                rec_v(dst);
                if kind != crate::pcode_opt::VecFloatKind::Zero {
                    rec_v(a);
                }
                if let Some(bl) = b {
                    rec_v(bl);
                }
                if let Some(cl) = c {
                    rec_v(cl);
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
                let rec_v = |set: &mut FastSet<(u32, u8)>, loc: crate::pcode_opt::VecLoc| {
                    if let crate::pcode_opt::VecLoc::Unique(off) = loc {
                        set.insert((off, 16));
                    }
                };
                match dst {
                    crate::pcode_opt::VecIntDest::Vec(v) => rec_v(&mut all, v),
                    crate::pcode_opt::VecIntDest::Scalar(d) => record_dst(&mut all, d),
                    crate::pcode_opt::VecIntDest::None => {}
                }
                let reads_a = !matches!(
                    kind,
                    crate::pcode_opt::VecIntKind::ZeroBank { .. }
                        | crate::pcode_opt::VecIntKind::ScalarToVecZero(_)
                ) && !(matches!(kind, crate::pcode_opt::VecIntKind::Splat(_))
                    && scalar.is_some());
                if reads_a {
                    rec_v(&mut all, a);
                }
                if let Some(bl) = b {
                    rec_v(&mut all, bl);
                }
                if let Some(cl) = c {
                    rec_v(&mut all, cl);
                }
                if let Some(s) = scalar {
                    record_op(&mut all, s);
                }
            }
            OptOp::VecMem { addr, lo, hi, .. } => {
                record_op(&mut all, addr);
                if let crate::pcode_opt::VecLoc::Unique(off) = lo {
                    all.insert((off, 16));
                }
                if let Some(crate::pcode_opt::VecLoc::Unique(off)) = hi {
                    all.insert((off, 16));
                }
            }
            OptOp::CBranch { cond, .. } => record_op(&mut all, cond),
            OptOp::BranchInd { target } => record_op(&mut all, target),
            OptOp::ArmBranchInd { target, tmode, .. } => {
                record_op(&mut all, target);
                record_op(&mut all, tmode);
            }
            OptOp::CsrAccess { dst, val, .. } | OptOp::FastSysreg { dst, val, .. } => {
                if let Some(v) = val {
                    record_op(&mut all, v);
                }
                if let Some(d) = dst {
                    record_dst(&mut all, d);
                }
            }
            OptOp::RvvOp { scalar, .. } => {
                if let Some(s) = scalar {
                    record_op(&mut all, s);
                }
            }
            OptOp::AvxGather { base_addr, .. } => record_op(&mut all, base_addr),
            OptOp::Branch { .. } | OptOp::CallOtherInline { .. } => {}
        }
    }
    all
}

/// Returns `true` if `ops` references any two distinct overlapping `Unique` varnodes (or
/// contains a [`OptOp::StoreRamSpan`] whose backing bytes must reside in `unique_ptr`).
pub(crate) fn has_overlapping_uniques(ops: &[OptOp]) -> bool {
    if ops
        .iter()
        .any(|op| matches!(op, OptOp::StoreRamSpan { .. }))
    {
        return true;
    }
    let items: Vec<(u32, u8)> = collect_all_uniques(ops).into_iter().collect();
    items.iter().any(|&(o1, s1)| {
        let e1 = o1.saturating_add(u32::from(s1));
        items.iter().any(|&(o2, s2)| {
            (o1, s1) != (o2, s2) && o1 < o2.saturating_add(u32::from(s2)) && e1 > o2
        })
    })
}

/// Computes `(offset, size)` `Unique` slots that can safely stay in per-instruction SSA
/// `Variable`s (no overlapping distinct `Unique` access inside the same straight-line instruction).
pub(crate) fn collect_ssa_uniques(ops: &[OptOp]) -> FastSet<(u32, u8)> {
    if ops
        .iter()
        .any(|op| matches!(op, OptOp::StoreRamSpan { .. }))
    {
        return new_fast_set();
    }
    let items: Vec<(u32, u8)> = collect_all_uniques(ops).into_iter().collect();
    let mut eligible = new_fast_set();
    for &(o1, s1) in &items {
        let e1 = o1.saturating_add(u32::from(s1));
        let overlaps = items.iter().any(|&(o2, s2)| {
            (o1, s1) != (o2, s2) && o1 < o2.saturating_add(u32::from(s2)) && e1 > o2
        });
        if !overlaps {
            eligible.insert((o1, s1));
        }
    }
    eligible
}

/// Emits an atomic 64-byte-aligned zero fill (`DC_ZVA`).
pub(crate) fn emit_zero_cache_line(
    b: &mut FunctionBuilder<'_>,
    env: &LowerEnv,
    guest_addr: Value,
    fault_blk: ClifBlock,
    direct_smc_blk: Option<ClifBlock>,
) {
    let line_addr = b.ins().band_imm_s(guest_addr, !63i64);
    emit_wide_write_tlb_dispatch(
        b,
        env,
        WideStoreTarget {
            guest_addr: line_addr,
            span_bytes: 1,
            fault_blk,
            direct_smc_blk,
        },
        |b, host_ptr| {
            let zero = b.ins().iconst(types::I64, 0);
            for i in 0..8 {
                emit_mem_store(b, env.flags.mem, host_ptr, i * 8, zero, 8);
            }
        },
        |b, addr| {
            env.call_frame_helper::<{ shadow_frame_off::ZERO_CACHE_LINE }>(
                b,
                env.sigs.zero_cache_line,
                &[env.ctx_ptr, addr],
            )
        },
    );
}

/// Collects 1-byte architectural condition-flag register byte offsets for `isa`.
#[must_use]
pub(crate) fn collect_flag_bytes(isa: &IsaInfo) -> FastSet<u32> {
    let names: &[&str] = match isa.arch {
        ArchId::X86 | ArchId::X86_64 => &["CF", "PF", "AF", "ZF", "SF", "OF"],
        ArchId::Arm | ArchId::Thumb | ArchId::Aarch64 => &[
            "NG",
            "ZR",
            "CY",
            "OV",
            "tmpNG",
            "tmpZR",
            "tmpCY",
            "tmpOV",
            "shift_carry",
        ],
        _ => &[],
    };
    let mut out = new_fast_set();
    for name in names {
        if let Some(vn) = isa.registers.varnode_by_name(name)
            && vn.size == 1
            && let Ok(off) = u32::try_from(vn.offset)
        {
            out.insert(off);
        }
    }
    out
}

/// Sorts and coalesces contiguous or overlapping `(pc, len)` ranges into disjoint spans.
pub(crate) fn merge_covered_ranges(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    if ranges.is_empty() {
        return ranges;
    }
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    let mut cur_s = ranges[0].0;
    let mut cur_e = cur_s.saturating_add(ranges[0].1.max(1));
    for (s, l) in ranges.into_iter().skip(1) {
        let e = s.saturating_add(l.max(1));
        if s <= cur_e {
            cur_e = cur_e.max(e);
        } else {
            merged.push((cur_s, cur_e - cur_s));
            cur_s = s;
            cur_e = e;
        }
    }
    merged.push((cur_s, cur_e - cur_s));
    merged
}

/// Aggregated per-superblock operation flags computed during superblock assembly.
#[derive(Default)]
pub(crate) struct SbOpFlags {
    pub(crate) has_load_ram: bool,
    pub(crate) has_store_ram: bool,
    pub(crate) has_float: bool,
    pub(crate) has_callother_inline: bool,
    pub(crate) has_rvv: bool,
    pub(crate) needs_unique_ptr: bool,
}

impl SbOpFlags {
    pub(crate) fn scan_ops(&mut self, ops: &[OptOp]) {
        let is_u = |loc| matches!(loc, crate::pcode_opt::VecLoc::Unique(_));
        for &op in ops {
            match op {
                OptOp::LoadRam { .. } | OptOp::LoadRamPair { .. } | OptOp::AvxGather { .. } => {
                    self.has_load_ram = true;
                }
                OptOp::CallOtherInline { .. } => self.has_callother_inline = true,
                OptOp::RvvOp { kind, .. } => {
                    self.has_rvv = true;
                    if matches!(kind, crate::pcode_opt::RvvOpKind::Vle { .. }) {
                        self.has_load_ram = true;
                    } else if matches!(kind, crate::pcode_opt::RvvOpKind::Vse { .. }) {
                        self.has_store_ram = true;
                    }
                }
                OptOp::StoreRam { .. }
                | OptOp::StoreRamPair { .. }
                | OptOp::StoreRamQuad { .. }
                | OptOp::StoreRamSpan { .. }
                | OptOp::ZeroCacheLine { .. } => {
                    self.has_store_ram = true;
                    if matches!(op, OptOp::StoreRamSpan { .. }) {
                        self.needs_unique_ptr = true;
                    }
                }
                OptOp::Float { .. } | OptOp::FloatExt { .. } => self.has_float = true,
                OptOp::VecFloat {
                    kind, dst, a, b, c, ..
                } => {
                    if !kind.is_pure_move() {
                        self.has_float = true;
                    }
                    if is_u(dst) || is_u(a) || b.is_some_and(is_u) || c.is_some_and(is_u) {
                        self.needs_unique_ptr = true;
                    }
                }
                OptOp::VecInt { dst, a, b, c, .. } => {
                    if matches!(dst, crate::pcode_opt::VecIntDest::Vec(v) if is_u(v))
                        || is_u(a)
                        || b.is_some_and(is_u)
                        || c.is_some_and(is_u)
                    {
                        self.needs_unique_ptr = true;
                    }
                }
                OptOp::VecMem {
                    is_store, lo, hi, ..
                } => {
                    if is_store {
                        self.has_store_ram = true;
                    } else {
                        self.has_load_ram = true;
                    }
                    if is_u(lo) || hi.is_some_and(is_u) {
                        self.needs_unique_ptr = true;
                    }
                }
                _ => {}
            }
        }
    }
}

/// Returns `true` if `op` is a direct store eligible for tail-store SMC shortcutting.
pub(crate) fn is_tail_store_op(op: OptOp) -> bool {
    matches!(
        op,
        OptOp::StoreRam { .. }
            | OptOp::StoreSpace { .. }
            | OptOp::StoreRamPair { .. }
            | OptOp::StoreRamQuad { .. }
            | OptOp::StoreRamSpan { .. }
            | OptOp::ZeroCacheLine { .. }
            | OptOp::CsrAccess { val: Some(_), .. }
            | OptOp::RvvOp {
                kind: crate::pcode_opt::RvvOpKind::Vse { .. },
                ..
            }
            | OptOp::VecMem { is_store: true, .. }
    )
}

/// Returns `true` if `opt` contains any memory, CSR, RVV, or inline `CallOther` op.
pub(crate) fn node_has_mem_op(opt: &OptBlock) -> bool {
    opt.insts.iter().any(|inst| {
        let OptInstKind::Ops { ops, .. } = &inst.kind else {
            return false;
        };
        ops.iter().any(|op| {
            matches!(
                op,
                OptOp::LoadRam { .. }
                    | OptOp::LoadRamPair { .. }
                    | OptOp::StoreRam { .. }
                    | OptOp::LoadSpace { .. }
                    | OptOp::StoreSpace { .. }
                    | OptOp::StoreRamPair { .. }
                    | OptOp::StoreRamQuad { .. }
                    | OptOp::StoreRamSpan { .. }
                    | OptOp::ZeroCacheLine { .. }
                    | OptOp::CallOtherInline { .. }
                    | OptOp::CsrAccess { .. }
                    | OptOp::FastSysreg { .. }
                    | OptOp::RvvOp { .. }
                    | OptOp::VecMem { .. }
                    | OptOp::AvxGather { .. }
            )
        })
    })
}

/// Visits every architectural register slice accessed by `op` for scalar pin-plan ranking.
pub(crate) fn visit_op_regs(op: OptOp, record: &mut impl FnMut(u32, u8, bool)) {
    match op {
        OptOp::Alu { dst, lhs, rhs, .. } | OptOp::Float { dst, lhs, rhs, .. } => {
            if let OptOperand::Reg { offset, size } = lhs {
                record(offset, size, false);
            }
            if let Some(OptOperand::Reg { offset, size }) = rhs {
                record(offset, size, false);
            }
            if let OptDest::Reg { offset, size } = dst {
                record(offset, size, true);
            }
        }
        OptOp::SubPiece { dst, src, .. } => {
            if let OptOperand::Reg { offset, size } = src {
                record(offset, size, false);
            }
            if let OptDest::Reg { offset, size } = dst {
                record(offset, size, true);
            }
        }
        OptOp::LoadRam { dst, addr } | OptOp::LoadSpace { dst, addr, .. } => {
            if let OptOperand::Reg { offset, size } = addr {
                record(offset, size, false);
            }
            if let OptDest::Reg { offset, size } = dst {
                record(offset, size, true);
            }
        }
        OptOp::StoreRam { addr, val } | OptOp::StoreSpace { addr, val, .. } => {
            if let OptOperand::Reg { offset, size } = addr {
                record(offset, size, false);
            }
            if let OptOperand::Reg { offset, size } = val {
                record(offset, size, false);
            }
        }
        OptOp::StoreRamPair { addr, lo, hi } => {
            for op in [addr, lo, hi] {
                if let OptOperand::Reg { offset, size } = op {
                    record(offset, size, false);
                }
            }
        }
        OptOp::LoadRamPair {
            addr,
            dst_lo,
            dst_hi,
        } => {
            if let OptOperand::Reg { offset, size } = addr {
                record(offset, size, false);
            }
            for d in [dst_lo, dst_hi] {
                if let OptDest::Reg { offset, size } = d {
                    record(offset, size, true);
                }
            }
        }
        OptOp::StoreRamQuad { addr, words } => {
            if let OptOperand::Reg { offset, size } = addr {
                record(offset, size, false);
            }
            for w in words {
                if let OptOperand::Reg { offset, size } = w {
                    record(offset, size, false);
                }
            }
        }
        OptOp::ZeroCacheLine { addr } | OptOp::StoreRamSpan { addr, .. } => {
            if let OptOperand::Reg { offset, size } = addr {
                record(offset, size, false);
            }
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
            for op in [lo, hi, div] {
                if let OptOperand::Reg { offset, size } = op {
                    record(offset, size, false);
                }
            }
            for d in [dst_q, dst_r] {
                if let OptDest::Reg { offset, size } = d {
                    record(offset, size, true);
                }
            }
        }
        OptOp::BailIfNonZero { cond } | OptOp::CBranch { cond, .. } => {
            if let OptOperand::Reg { offset, size } = cond {
                record(offset, size, false);
            }
        }
        OptOp::DivRem { dst, lhs, rhs, .. } | OptOp::UMulHi { dst, lhs, rhs } => {
            if let OptOperand::Reg { offset, size } = lhs {
                record(offset, size, false);
            }
            if let OptOperand::Reg { offset, size } = rhs {
                record(offset, size, false);
            }
            if let OptDest::Reg { offset, size } = dst {
                record(offset, size, true);
            }
        }
        OptOp::FloatExt { dst, a, b, c, .. } => {
            for op in [Some(a), b, c].into_iter().flatten() {
                if let OptOperand::Reg { offset, size } = op {
                    record(offset, size, false);
                }
            }
            if let OptDest::Reg { offset, size } = dst {
                record(offset, size, true);
            }
        }
        OptOp::VecFloat {
            kind, dst, a, b, c, ..
        } => {
            if let crate::pcode_opt::VecLoc::Reg(off) = dst {
                record(off, 16, true);
            }
            let a_opt = (kind != crate::pcode_opt::VecFloatKind::Zero).then_some(a);
            for loc in [a_opt, b, c].into_iter().flatten() {
                if let crate::pcode_opt::VecLoc::Reg(off) = loc {
                    record(off, 16, false);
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
                        record(rb + sub, 16, true);
                        sub += 16;
                    }
                }
            } else {
                match dst {
                    crate::pcode_opt::VecIntDest::Vec(crate::pcode_opt::VecLoc::Reg(off)) => {
                        record(off, 16, true);
                    }
                    crate::pcode_opt::VecIntDest::Scalar(OptDest::Reg { offset, size }) => {
                        record(offset, size, true);
                    }
                    _ => {}
                }
                let reads_a = !matches!(kind, crate::pcode_opt::VecIntKind::ScalarToVecZero(_))
                    && !(matches!(kind, crate::pcode_opt::VecIntKind::Splat(_))
                        && scalar.is_some());
                let a_opt = reads_a.then_some(a);
                for loc in [a_opt, b, c].into_iter().flatten() {
                    if let crate::pcode_opt::VecLoc::Reg(off) = loc {
                        record(off, 16, false);
                    }
                }
                if let Some(OptOperand::Reg { offset, size }) = scalar {
                    record(offset, size, false);
                }
            }
        }
        OptOp::VecMem {
            is_store,
            addr,
            lo,
            hi,
        } => {
            if let OptOperand::Reg { offset, size } = addr {
                record(offset, size, false);
            }
            for loc in [Some(lo), hi].into_iter().flatten() {
                if let crate::pcode_opt::VecLoc::Reg(off) = loc {
                    record(off, 16, !is_store);
                }
            }
        }
        OptOp::CsrAccess { dst, val, .. } | OptOp::FastSysreg { dst, val, .. } => {
            if let Some(OptOperand::Reg { offset, size }) = val {
                record(offset, size, false);
            }
            if let Some(OptDest::Reg { offset, size }) = dst {
                record(offset, size, true);
            }
        }
        OptOp::RvvOp { scalar, .. } => {
            if let Some(OptOperand::Reg { offset, size }) = scalar {
                record(offset, size, false);
            }
        }
        OptOp::AvxGather {
            dst_reg,
            mask_reg,
            idx_reg,
            base_addr,
            full_vec_bytes,
            ..
        } => {
            if let OptOperand::Reg { offset, size } = base_addr {
                record(offset, size, false);
            }
            // Exclude all vector-register qwords from scalar pinning.
            let mut off = 0u32;
            while off < u32::from(full_vec_bytes) {
                record(dst_reg + off, 16, true);
                record(mask_reg + off, 16, true);
                record(idx_reg + off, 16, false);
                off += 16;
            }
        }
        OptOp::BranchInd { target } => {
            if let OptOperand::Reg { offset, size } = target {
                record(offset, size, false);
            }
        }
        OptOp::ArmBranchInd { target, tmode, .. } => {
            for op in [target, tmode] {
                if let OptOperand::Reg { offset, size } = op {
                    record(offset, size, false);
                }
            }
        }
        OptOp::Branch { .. } | OptOp::CallOtherInline { .. } => {}
    }
}

/// Emits Tier-2 Cranelift IR for [`OptOp::CallOtherInline`], flushing all live pinned scalar &
/// vector registers, lazy flags, and reg cache before invoking `helper_call_other_inline`, then
/// either returning immediately on exit or reloading all live state and continuing inside the
/// compiled superblock.
pub(crate) fn emit_tier2_callother_inline(
    b: &mut FunctionBuilder<'_>,
    env: &mut LowerEnv,
    inst_pc: u64,
    fallthrough_pc: u64,
    next_ctx_w0: u32,
    retired_before: u64,
) {
    env.flush_lazy_regs_only(b);
    env.flush_reg_cache(b);
    env.flush_pinned(b);
    env.flush_shadow(b);

    let orig_budget = b.ins().load(
        types::I64,
        env.flags.vm,
        env.ctx_ptr,
        ctx_off::ICOUNT_BUDGET as i32,
    );
    let cur_budget = b.use_var(env.budget_var);
    let prev_nodes = b.ins().isub(orig_budget, cur_budget);
    let retired_since_entry = if retired_before == 0 {
        prev_nodes
    } else {
        b.ins().iadd_imm_s(prev_nodes, retired_before as i64)
    };

    let cw_val = b.ins().iconst(types::I32, i64::from(next_ctx_w0));
    b.ins().store(
        env.flags.vm,
        cw_val,
        env.ctx_ptr,
        ctx_off::NEXT_CTX_W0 as i32,
    );

    let pc_val = b.ins().iconst(types::I64, inst_pc as i64);
    let ft_val = b.ins().iconst(types::I64, fallthrough_pc as i64);
    let fn_ptr = b.ins().load(
        env.ptr_ty,
        env.flags.vm_ro,
        env.ctx_ptr,
        shadow_frame_off::CALLOTHER_INLINE as i32,
    );
    let call = b.ins().call_indirect(
        env.sigs.callother_inline,
        fn_ptr,
        &[env.ctx_ptr, pc_val, ft_val, retired_since_entry],
    );
    let status = b.inst_results(call)[0];

    let exit_blk = b.create_block();
    b.set_cold_block(exit_blk);
    let cont_blk = b.create_block();
    let must_exit = b.ins().icmp_imm_s(IntCC::NotEqual, status, 0);
    b.ins().brif(must_exit, exit_blk, &[], cont_blk, &[]);

    b.switch_to_block(exit_blk);
    let reason = b.ins().load(
        types::I32,
        env.flags.vm,
        env.ctx_ptr,
        ctx_off::EXIT_REASON as i32,
    );
    b.ins().return_(&[reason]);

    b.switch_to_block(cont_blk);
    let fresh_regs = b.ins().load(
        env.ptr_ty,
        env.flags.vm,
        env.ctx_ptr,
        ctx_off::REGS_PTR as i32,
    );
    let pin_bytes = 1u8 << env.pin_shift;
    let stride = u32::from(pin_bytes);
    let pinned_list: Vec<(u32, cranelift_frontend::Variable)> =
        env.pinned.iter().map(|(&q, bk)| (q, bk.var)).collect();
    for (q, var) in pinned_list {
        let val = emit_mem_load_u(
            b,
            env.flags.regs,
            fresh_regs,
            (q * stride) as i32,
            pin_bytes,
        );
        b.def_var(var, val);
    }
    let vec_list: Vec<(u32, cranelift_frontend::Variable)> =
        env.vec_pinned.iter().map(|(&off, &v)| (off, v)).collect();
    for (off, var) in vec_list {
        let val = b
            .ins()
            .load(types::I64X2, env.flags.regs, fresh_regs, off as i32);
        b.def_var(var, val);
    }
    env.mru_tlb.invalidate(b, env.ptr_ty);
    invalidate_cached_all_in_block(b, &env.tlb_cache);
    env.tlb_cache.clear();
    env.addr_bases.clear();
    for v in env.reg_versions.values_mut() {
        *v = v.wrapping_add(1);
    }
}

/// Parameters for [`emit_tier2_csr_access`].
pub(crate) struct Tier2CsrArgs {
    pub(crate) space: AddressSpaceId,
    pub(crate) byte_offset: u32,
    pub(crate) dst: Option<OptDest>,
    pub(crate) val: Option<OptOperand>,
    pub(crate) size: u8,
    pub(crate) fault_blk: ClifBlock,
    pub(crate) direct_smc_blk: Option<ClifBlock>,
}

/// Emits Tier-2 Cranelift IR for [`OptOp::CsrAccess`] (direct byte-offset `csreg` read or write).
pub(crate) fn emit_tier2_csr_access(
    b: &mut FunctionBuilder<'_>,
    env: &mut LowerEnv,
    args: Tier2CsrArgs,
) {
    env.flush_reg_cache(b);
    let sp_id = b.ins().iconst(types::I32, i64::from(args.space.0));
    let off_val = b.ins().iconst(types::I64, i64::from(args.byte_offset));
    let sz_val = b.ins().iconst(types::I32, i64::from(args.size));

    if let Some(d) = args.dst {
        let raw = env.call_frame_helper_i64::<{ shadow_frame_off::CSR_READ }>(
            b,
            env.sigs.csr_read,
            &[env.ctx_ptr, sp_id, off_val, sz_val],
        );
        let reason = b.ins().load(
            types::I32,
            env.flags.vm,
            env.ctx_ptr,
            ctx_off::EXIT_REASON as i32,
        );
        let ok_blk = b.create_block();
        let is_err = b.ins().icmp_imm_s(IntCC::NotEqual, reason, 0);
        b.ins().brif(is_err, args.fault_blk, &[], ok_blk, &[]);
        b.switch_to_block(ok_blk);
        if let OptDest::Unique { offset, size: dsz } = d {
            env.addr_bases.remove(offset, dsz);
        }
        let masked = mask_val(b, raw, d.size());
        write_dest(b, env, d, masked);
        env.flush_reg_cache(b);
    } else if let Some(v_op) = args.val {
        let store_val = read_operand(b, env, v_op);
        let status = env.call_frame_helper::<{ shadow_frame_off::CSR_WRITE }>(
            b,
            env.sigs.csr_write,
            &[env.ctx_ptr, sp_id, off_val, store_val, sz_val],
        );
        emit_check_store_status(b, env, status, args.fault_blk, args.direct_smc_blk);
    }
}
