// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic guest-register and per-instruction `unique` local-pinning planner for the
//! WebAssembly 2.0 JIT backend (`wasm_jit`).
//!
//! Keeps hot guest registers (both exact non-overlapping slices such as 1-byte flags and aligned
//! 4/8-byte buckets covering `EAX`/`RAX` overlaps) and write-before-read non-overlapping `unique`
//! temporaries in Wasm `i64` locals across in-Wasm loop iterations, eliminating linear-memory
//! round-trips while strictly honoring `min_regs_bytes` and deterministic emission.

#![cfg(feature = "cit-runtime")]

use std::collections::BTreeMap;

use crate::pcode_opt::{
    BranchTarget, MAX_UNDO_SLOTS, OptBlock, OptDest, OptInstKind, OptOp, OptOperand,
};

use super::float::is_float_ext_supported;

/// Returns `true` when `kind` can be lowered directly without an instruction-boundary bailout.
pub(super) fn is_inst_supported(kind: &OptInstKind) -> bool {
    let OptInstKind::Ops {
        ops, undo_slots, ..
    } = kind
    else {
        return false;
    };
    undo_slots.len() <= MAX_UNDO_SLOTS
        && !ops.iter().any(|op| {
            matches!(
                op,
                OptOp::LoadSpace { .. }
                    | OptOp::StoreSpace { .. }
                    | OptOp::StoreRamQuad { .. }
                    | OptOp::ZeroCacheLine { .. }
                    | OptOp::UMulHi { .. }
                    | OptOp::UDiv128 { .. }
                    | OptOp::SDiv128 { .. }
                    | OptOp::VecFloat { .. }
                    | OptOp::CallOtherInline { .. }
                    | OptOp::CsrAccess { .. }
                    | OptOp::FastSysreg { .. }
                    | OptOp::RvvOp { .. }
                    | OptOp::AvxGather { .. }
                    | OptOp::VecInt { .. }
                    | OptOp::VecMem { .. }
            ) || matches!(
                op,
                OptOp::FloatExt { kind, b, .. }
                    if !(is_float_ext_supported(*kind) && b.is_some())
            )
        })
}

/// Returns `true` when a single basic block has a backward branch/fallthrough to its own entry.
pub(super) fn block_has_self_edge(opt: &OptBlock) -> bool {
    let entry_pc = opt.entry_pc;
    let entry_w0 = opt.entry_ctx.words[0];
    for inst in &opt.insts {
        let OptInstKind::Ops { ops, .. } = &inst.kind else {
            return false;
        };
        if !is_inst_supported(&inst.kind) {
            return false;
        }
        for op in ops {
            match *op {
                OptOp::Branch {
                    target: BranchTarget::ExternalPc(pc),
                } => return pc == entry_pc && inst.next_ctx_w0 == entry_w0,
                OptOp::CBranch {
                    target: BranchTarget::ExternalPc(pc),
                    ..
                } if pc == entry_pc && inst.next_ctx_w0 == entry_w0 => return true,
                OptOp::BranchInd { .. } => return false,
                _ => {}
            }
        }
    }
    opt.fallthrough_pc == entry_pc && opt.fallthrough_ctx_w0 == entry_w0
}

/// Maximum guest register slots promoted to Wasm `i64` locals per compiled unit.
pub(super) const MAX_WASM_PINNED_REGS: usize = 24;

/// Maximum reusable per-instruction `unique` Wasm `i64` locals per compiled unit.
pub(super) const MAX_WASM_UNIQUE_LOCALS: usize = 16;

/// One pinned guest register slot mapped to a Wasm `i64` local.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WasmPinnedReg {
    /// Byte offset inside `regs_base`.
    pub(super) offset: u32,
    /// Width in bytes (`1`, `2`, `4`, or `8`).
    pub(super) size: u8,
    /// Assigned Wasm `i64` local index.
    pub(super) local: u32,
    /// Whether any supported instruction (or undo restore) writes inside `[offset, offset + size)`.
    pub(super) written: bool,
}

/// Complete deterministic local-pinning plan for one compiled Wasm unit.
#[derive(Clone, Debug, Default)]
pub(super) struct WasmPinPlan {
    /// Sorted by `offset` (strictly disjoint byte ranges, each within `min_regs_bytes`).
    pub(super) regs: Vec<WasmPinnedReg>,
    /// First Wasm local index reserved for reusable per-instruction `unique` temporaries.
    pub(super) uniq_base_local: u32,
    /// Number of reusable `unique` `i64` locals declared (`0..=MAX_WASM_UNIQUE_LOCALS`).
    pub(super) uniq_local_count: u32,
}

/// Lookup hit describing how a `(offset, size)` register access maps into a pinned Wasm local.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PinnedRegHit {
    pub(super) local: u32,
    pub(super) lane_offset: u8,
    pub(super) slot_size: u8,
}

/// Returns `true` when `blocks` contains at least one internal backward edge (`dest_idx <= idx`)
/// or an indirect return edge capable of looping back within the superblock.
pub(super) fn unit_has_cycle(blocks: &[&OptBlock], has_return_dispatch: bool) -> bool {
    let mut pc_to_idx: BTreeMap<u64, usize> = BTreeMap::new();
    for (idx, blk) in blocks.iter().enumerate() {
        pc_to_idx.insert(blk.entry_pc, idx);
    }
    for (idx, blk) in blocks.iter().enumerate() {
        let mut terminated = false;
        for inst in &blk.insts {
            if !is_inst_supported(&inst.kind) {
                terminated = true;
                break;
            }
            let OptInstKind::Ops { ops, .. } = &inst.kind else {
                terminated = true;
                break;
            };
            for &op in ops {
                match op {
                    OptOp::Branch {
                        target: BranchTarget::ExternalPc(pc),
                    } => {
                        if let Some(&dst) = pc_to_idx.get(&pc)
                            && blocks[dst].entry_ctx.words[0] == inst.next_ctx_w0
                            && dst <= idx
                        {
                            return true;
                        }
                        terminated = true;
                    }
                    OptOp::CBranch {
                        target: BranchTarget::ExternalPc(pc),
                        ..
                    } => {
                        if let Some(&dst) = pc_to_idx.get(&pc)
                            && blocks[dst].entry_ctx.words[0] == inst.next_ctx_w0
                            && dst <= idx
                        {
                            return true;
                        }
                    }
                    OptOp::BranchInd { .. } | OptOp::ArmBranchInd { .. } => {
                        if has_return_dispatch {
                            return true;
                        }
                        terminated = true;
                    }
                    _ => {}
                }
            }
            if terminated {
                break;
            }
        }
        if !terminated
            && let Some(&dst) = pc_to_idx.get(&blk.fallthrough_pc)
            && blocks[dst].entry_ctx.words[0] == blk.fallthrough_ctx_w0
            && dst <= idx
        {
            return true;
        }
    }
    false
}

impl WasmPinPlan {
    /// Builds a deterministic pinning plan starting at Wasm local index `first_local`.
    ///
    /// Looping units (`has_cycle == true`) pin all hot registers up to [`MAX_WASM_PINNED_REGS`].
    /// Acyclic units only pin registers whose access count exceeds prologue/epilogue overhead
    /// (`>= 2` read-only, `>= 3` when written), keeping cold branches out of prologues while still
    /// keeping hot straight-line registers (`sp`, `r0..r3`) in Wasm locals.
    pub(super) fn build(blocks: &[&OptBlock], first_local: u32, has_cycle: bool) -> Self {
        let mut max_uniq = 0usize;
        let mut max_regs_bytes = 0usize;
        let mut accesses: BTreeMap<(u32, u8), (usize, bool)> = BTreeMap::new();

        for blk in blocks {
            max_regs_bytes = max_regs_bytes.max(blk.min_regs_bytes);
            for inst in &blk.insts {
                if !is_inst_supported(&inst.kind) {
                    break;
                }
                let OptInstKind::Ops {
                    ops, undo_slots, ..
                } = &inst.kind
                else {
                    break;
                };
                max_uniq = max_uniq.max(assign_inst_uniques(ops, 0, MAX_WASM_UNIQUE_LOCALS).len());
                for slot in undo_slots {
                    let e = accesses
                        .entry((slot.reg_offset, slot.size))
                        .or_insert((0, false));
                    e.0 = e.0.saturating_add(1);
                    e.1 = true;
                }
                for &op in ops {
                    visit_regs(op, &mut |off, sz, is_w| {
                        let e = accesses.entry((off, sz)).or_insert((0, false));
                        e.0 = e.0.saturating_add(1);
                        e.1 |= is_w;
                    });
                }
            }
        }

        let mut regs = if !accesses.is_empty() {
            let bucket_bytes: u32 = if blocks[0].addr_mask <= u64::from(u32::MAX) {
                4
            } else {
                8
            };
            select_pinned_regs(&accesses, bucket_bytes, max_regs_bytes, has_cycle)
        } else {
            Vec::new()
        };
        for (i, slot) in regs.iter_mut().enumerate() {
            slot.local = first_local + (i as u32);
        }
        let uniq_base_local = first_local + (regs.len() as u32);
        Self {
            regs,
            uniq_base_local,
            uniq_local_count: max_uniq as u32,
        }
    }

    /// Total extra `i64` locals to append to the Wasm function signature.
    #[inline]
    pub(super) fn extra_i64_locals(&self) -> u32 {
        (self.regs.len() as u32) + self.uniq_local_count
    }

    /// Finds the pinned local covering `[offset, offset + size)`, if any.
    #[inline]
    pub(super) fn lookup_reg(&self, offset: u32, size: u8) -> Option<PinnedRegHit> {
        let end = offset.checked_add(u32::from(size))?;
        let idx = self
            .regs
            .partition_point(|r| r.offset <= offset)
            .checked_sub(1)?;
        let slot = self.regs[idx];
        let slot_end = slot.offset.saturating_add(u32::from(slot.size));
        if end <= slot_end {
            Some(PinnedRegHit {
                local: slot.local,
                lane_offset: (offset - slot.offset) as u8,
                slot_size: slot.size,
            })
        } else {
            None
        }
    }
}

#[inline]
const fn overlaps(o1: u32, s1: u8, o2: u32, s2: u8) -> bool {
    o1 < o2.saturating_add(s2 as u32) && o2 < o1.saturating_add(s1 as u32)
}

#[derive(Clone, Copy)]
struct RegCandidate {
    offset: u32,
    size: u8,
    count: usize,
    written: bool,
}

#[derive(Clone, Copy, Default)]
struct BucketStat {
    count: usize,
    written: bool,
    sub_mask: u8,
    invalid: bool,
}

fn select_pinned_regs(
    accesses: &BTreeMap<(u32, u8), (usize, bool)>,
    bucket_bytes: u32,
    max_regs_bytes: usize,
    has_cycle: bool,
) -> Vec<WasmPinnedReg> {
    let items: Vec<((u32, u8), (usize, bool))> = accesses.iter().map(|(&k, &v)| (k, v)).collect();
    let mut cands: Vec<RegCandidate> = Vec::new();
    let mut bucket_stats: BTreeMap<u32, BucketStat> = BTreeMap::new();
    let mask = bucket_bytes - 1;

    // First identify exact non-overlapping slices and aligned buckets for overlapping slices
    // (such as x86_64 `EAX`/`RAX` or AArch64 `w0`/`x0`).
    let mut exact_flags = vec![false; items.len()];
    for (i, &((o1, s1), _)) in items.iter().enumerate() {
        let has_overlap = items
            .iter()
            .enumerate()
            .any(|(j, &((o2, s2), _))| i != j && overlaps(o1, s1, o2, s2));
        exact_flags[i] = !has_overlap;
    }

    // Track aligned buckets touched by any overlapping access; mark a bucket invalid if any
    // access straddles its boundary or exceeds `max_regs_bytes`.
    for (i, &((off, sz), (cnt, w))) in items.iter().enumerate() {
        let end = (off as usize).saturating_add(usize::from(sz));
        let b0 = off & !mask;
        let b_last = off.saturating_add(u32::from(sz).saturating_sub(1)) & !mask;
        if b0 != b_last {
            let mut cur = b0;
            while cur <= b_last {
                bucket_stats.entry(cur).or_default().invalid = true;
                let Some(nx) = cur.checked_add(bucket_bytes) else {
                    break;
                };
                cur = nx;
            }
            continue;
        }
        if !exact_flags[i] {
            let st = bucket_stats.entry(b0).or_default();
            st.count = st.count.saturating_add(cnt);
            st.written |= w;
            if w && matches!(sz, 1 | 2) {
                st.sub_mask |= 1u8 << (off & mask);
            }
            if (b0 as usize).saturating_add(bucket_bytes as usize) > max_regs_bytes
                || end > max_regs_bytes
            {
                st.invalid = true;
            }
        }
    }

    // Any exact slice sharing a bucket with a valid overlapping bucket is absorbed into that
    // bucket so pinned ranges remain strictly disjoint.
    let mut valid_buckets: BTreeMap<u32, (usize, bool)> = BTreeMap::new();
    for (&b0, st) in &bucket_stats {
        if !st.invalid && st.count > 0 && st.sub_mask.count_ones() < 3 {
            valid_buckets.insert(b0, (st.count, st.written));
        }
    }
    for (i, &((off, sz), (cnt, w))) in items.iter().enumerate() {
        if !exact_flags[i] || !matches!(sz, 1 | 2 | 4 | 8) {
            continue;
        }
        let end = (off as usize).saturating_add(usize::from(sz));
        if end > max_regs_bytes {
            continue;
        }
        let b0 = off & !mask;
        if let Some(vb) = valid_buckets.get_mut(&b0) {
            vb.0 = vb.0.saturating_add(cnt);
            vb.1 |= w;
        } else {
            cands.push(RegCandidate {
                offset: off,
                size: sz,
                count: cnt,
                written: w,
            });
        }
    }
    for (b0, (cnt, w)) in valid_buckets {
        cands.push(RegCandidate {
            offset: b0,
            size: bucket_bytes as u8,
            count: cnt,
            written: w,
        });
    }

    if !has_cycle {
        cands.retain(|c| (!c.written && c.count >= 2) || (c.written && c.count >= 3));
    }
    cands.sort_by(|a, b| {
        b.count
            .cmp(&a.count)
            .then_with(|| a.offset.cmp(&b.offset))
            .then_with(|| a.size.cmp(&b.size))
    });
    cands.truncate(MAX_WASM_PINNED_REGS);
    let mut out: Vec<WasmPinnedReg> = cands
        .into_iter()
        .map(|c| WasmPinnedReg {
            offset: c.offset,
            size: c.size,
            local: 0,
            written: c.written,
        })
        .collect();
    out.sort_unstable_by_key(|r| r.offset);
    out
}

/// Assigns up to `cap` reusable Wasm `i64` locals (starting at `base_local`) to non-overlapping,
/// strictly write-before-read `Unique` `(offset, size)` slots within one straight-line
/// instruction.
pub(super) fn assign_inst_uniques(
    ops: &[OptOp],
    base_local: u32,
    cap: usize,
) -> Vec<((u32, u8), u32)> {
    if cap == 0 || ops.is_empty() {
        return Vec::new();
    }
    if ops.iter().any(|op| {
        matches!(
            op,
            OptOp::Branch {
                target: BranchTarget::IntraOp(_)
            } | OptOp::CBranch {
                target: BranchTarget::IntraOp(_),
                ..
            }
        )
    }) {
        return Vec::new();
    }
    let mut seen: Vec<(u32, u8, bool)> = Vec::new(); // (off, size, first_was_write)
    let mut record = |off: u32, sz: u8, is_write: bool| {
        if !seen.iter().any(|&(o, s, _)| o == off && s == sz) {
            seen.push((off, sz, is_write));
        }
    };
    for &op in ops {
        visit_uniques(op, &mut record);
    }
    let mut out = Vec::new();
    for &(o1, s1, first_w) in &seen {
        if !first_w || !matches!(s1, 1 | 2 | 4 | 8) {
            continue;
        }
        let has_ov = seen
            .iter()
            .any(|&(o2, s2, _)| (o1, s1) != (o2, s2) && overlaps(o1, s1, o2, s2));
        if !has_ov {
            let loc = base_local + (out.len() as u32);
            out.push(((o1, s1), loc));
            if out.len() >= cap {
                break;
            }
        }
    }
    out
}

fn visit_op_slots(op: OptOp, want_unique: bool, f: &mut impl FnMut(u32, u8, bool)) {
    let mut reads: [Option<OptOperand>; 3] = [None, None, None];
    let mut dsts: [Option<OptDest>; 2] = [None, None];
    match op {
        OptOp::Alu { dst, lhs, rhs, .. } | OptOp::Float { dst, lhs, rhs, .. } => {
            reads[0] = Some(lhs);
            reads[1] = rhs;
            dsts[0] = Some(dst);
        }
        OptOp::FloatExt { dst, a, b, c, .. } => {
            reads[0] = Some(a);
            reads[1] = b;
            reads[2] = c;
            dsts[0] = Some(dst);
        }
        OptOp::VecFloat { .. }
        | OptOp::CallOtherInline { .. }
        | OptOp::CsrAccess { .. }
        | OptOp::FastSysreg { .. }
        | OptOp::RvvOp { .. }
        | OptOp::AvxGather { .. }
        | OptOp::VecInt { .. }
        | OptOp::VecMem { .. } => {}
        OptOp::SubPiece { dst, src, .. } => {
            reads[0] = Some(src);
            dsts[0] = Some(dst);
        }
        OptOp::LoadRam { dst, addr } => {
            reads[0] = Some(addr);
            dsts[0] = Some(dst);
        }
        OptOp::LoadRamPair {
            dst_lo,
            dst_hi,
            addr,
        } => {
            reads[0] = Some(addr);
            dsts[0] = Some(dst_lo);
            dsts[1] = Some(dst_hi);
        }
        OptOp::StoreRam { addr, val } => {
            reads[0] = Some(addr);
            reads[1] = Some(val);
        }
        OptOp::StoreRamPair { addr, lo, hi } => {
            reads[0] = Some(addr);
            reads[1] = Some(lo);
            reads[2] = Some(hi);
        }
        OptOp::StoreRamSpan {
            addr,
            src_unique,
            byte_len,
        } => {
            reads[0] = Some(addr);
            if want_unique && byte_len > 0 {
                // Force every unique slot overlapping the span buffer to stay in linear memory.
                f(src_unique, byte_len, false);
            }
        }
        OptOp::DivRem { dst, lhs, rhs, .. } => {
            reads[0] = Some(lhs);
            reads[1] = Some(rhs);
            dsts[0] = Some(dst);
        }
        OptOp::CBranch { cond, .. } | OptOp::BailIfNonZero { cond } => {
            reads[0] = Some(cond);
        }
        OptOp::BranchInd { target } => {
            reads[0] = Some(target);
        }
        OptOp::ArmBranchInd { target, tmode, .. } => {
            reads[0] = Some(target);
            reads[1] = Some(tmode);
        }
        _ => {}
    }
    for r in reads.into_iter().flatten() {
        match (want_unique, r) {
            (false, OptOperand::Reg { offset, size })
            | (true, OptOperand::Unique { offset, size }) => f(offset, size, false),
            _ => {}
        }
    }
    for d in dsts.into_iter().flatten() {
        match (want_unique, d) {
            (false, OptDest::Reg { offset, size }) | (true, OptDest::Unique { offset, size }) => {
                f(offset, size, true);
            }
            _ => {}
        }
    }
}

/// Finds a small straight-line latch block `L != header_idx` that unconditionally returns to
/// `blocks[header_idx]` and is targeted by a branch from `blocks[header_idx]`, enabling direct
/// inner-loop latching without outer `br_table` dispatch (e.g. 2-block loops like `fib`).
pub(super) fn find_latch_block(
    blocks: &[&OptBlock],
    pc_to_idx: &BTreeMap<u64, usize>,
    header_idx: usize,
) -> Option<usize> {
    const MAX_LATCH_INSNS: usize = 4;
    let header = blocks[header_idx];
    let header_pc = header.entry_pc;
    let header_w0 = header.entry_ctx.words[0];
    let mut candidate: Option<usize> = None;
    let mut edge_count = 0usize;
    for inst in &header.insts {
        let OptInstKind::Ops { ops, .. } = &inst.kind else {
            break;
        };
        if !is_inst_supported(&inst.kind) {
            break;
        }
        for &op in ops {
            let target_pc = match op {
                OptOp::Branch {
                    target: BranchTarget::ExternalPc(pc),
                }
                | OptOp::CBranch {
                    target: BranchTarget::ExternalPc(pc),
                    ..
                } => pc,
                _ => continue,
            };
            let Some(&dest_idx) = pc_to_idx.get(&target_pc) else {
                continue;
            };
            if dest_idx == header_idx || blocks[dest_idx].entry_ctx.words[0] != inst.next_ctx_w0 {
                continue;
            }
            if !is_pure_latch_to(blocks[dest_idx], header_pc, header_w0, MAX_LATCH_INSNS) {
                continue;
            }
            match candidate {
                None => {
                    candidate = Some(dest_idx);
                    edge_count = 1;
                }
                Some(prev) if prev == dest_idx => {
                    edge_count += 1;
                }
                Some(_) => {}
            }
        }
    }
    let idx = candidate?;
    if edge_count > 1 && blocks[idx].insts.len() > 2 {
        return None;
    }
    Some(idx)
}

fn is_pure_latch_to(blk: &OptBlock, header_pc: u64, header_w0: u32, max_insns: usize) -> bool {
    if blk.insts.is_empty() || blk.insts.len() > max_insns {
        return false;
    }
    let mut explicit_target: Option<(u64, u32)> = None;
    for (i, inst) in blk.insts.iter().enumerate() {
        let OptInstKind::Ops { ops, .. } = &inst.kind else {
            return false;
        };
        if !is_inst_supported(&inst.kind) {
            return false;
        }
        let is_last = i + 1 == blk.insts.len();
        for &op in ops {
            match op {
                OptOp::Branch {
                    target: BranchTarget::ExternalPc(pc),
                } => {
                    if !is_last || pc != header_pc || inst.next_ctx_w0 != header_w0 {
                        return false;
                    }
                    explicit_target = Some((pc, inst.next_ctx_w0));
                }
                OptOp::CBranch {
                    target: BranchTarget::ExternalPc(_),
                    ..
                }
                | OptOp::BranchInd { .. }
                | OptOp::ArmBranchInd { .. } => return false,
                _ => {}
            }
        }
    }
    match explicit_target {
        Some((pc, w0)) => pc == header_pc && w0 == header_w0,
        None => blk.fallthrough_pc == header_pc && blk.fallthrough_ctx_w0 == header_w0,
    }
}

/// Returns `true` when no op in `ops[start_idx..]` touches any `Unique` overlapping `(offset, size)`.
pub(super) fn is_unique_dead_after(ops: &[OptOp], start_idx: usize, offset: u32, size: u8) -> bool {
    let mut touched = false;
    for &op in &ops[start_idx..] {
        visit_uniques(op, &mut |o, s, _| {
            if overlaps(o, s, offset, size) {
                touched = true;
            }
        });
        if touched {
            return false;
        }
    }
    true
}

fn visit_regs(op: OptOp, f: &mut impl FnMut(u32, u8, bool)) {
    visit_op_slots(op, false, f);
}

fn visit_uniques(op: OptOp, f: &mut impl FnMut(u32, u8, bool)) {
    visit_op_slots(op, true, f);
}
