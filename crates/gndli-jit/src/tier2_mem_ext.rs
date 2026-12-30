// SPDX-License-Identifier: MIT OR Apache-2.0
//! Extended Tier-2 memory/arithmetic emitters (`StoreRamSpan`, `UDiv128`) and shared unique-slot
//! overlap analysis split from `tier2_mem.rs` / `tier2_emit.rs` to keep every file `< 1,200` LOC.

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{Block as ClifBlock, InstBuilder, Value, types};
use cranelift_frontend::FunctionBuilder;

use gndli_core::{ArchId, FastSet, new_fast_set};
use gndli_sleigh::IsaInfo;

use crate::abi::{ctx_off, shadow_frame_off};
use crate::pcode_opt::{OptDest, OptOp, OptOperand};
use crate::tier2_emit::{LowerEnv, emit_mem_load_u, emit_mem_store};
use crate::tier2_mem::{WideStoreTarget, emit_wide_write_tlb_dispatch};

/// Arguments for [`emit_store_ram_span`].
pub(crate) struct StoreSpanArgs {
    pub(crate) guest_addr: Value,
    pub(crate) src_unique: u32,
    pub(crate) byte_len: u8,
    pub(crate) fault_blk: ClifBlock,
    pub(crate) direct_smc_blk: Option<ClifBlock>,
}

/// Emits an atomic contiguous `1..=64`-byte store from `unique[src_unique..src_unique+byte_len]`.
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
            env.flags.vm_ro,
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
            OptOp::CBranch { cond, .. } => record_op(&mut all, cond),
            OptOp::BranchInd { target } => record_op(&mut all, target),
            OptOp::ArmBranchInd { target, tmode, .. } => {
                record_op(&mut all, target);
                record_op(&mut all, tmode);
            }
            OptOp::Branch { .. } => {}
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
