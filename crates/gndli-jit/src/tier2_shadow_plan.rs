//! Static eligibility and uniformity analysis for inline `BitExact` Tier-2 shadow propagation.

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{Block as ClifBlock, InstBuilder, MemFlagsData, Value, types};
use cranelift_frontend::{FunctionBuilder, Variable};
use gndli_core::{FastMap, FastSet, new_fast_map, new_fast_set};
use gndli_sleigh::PcodeOp;

use crate::abi::{
    SHADOW_MODE_BITEXACT_SPECIALIZED, SHADOW_MODE_BITEXACT_UNIFORM4, SHADOW_MODE_BITEXACT_UNIFORM8,
};
use crate::pcode_opt::{OptDest, OptInstKind, OptOp, OptOperand, width_mask};
use crate::superblock::SuperBlock;
use crate::tier2_emit::{PinPlan, has_overlapping_uniques};

/// Returns `true` when every instruction in `sb` can be lowered with exact inline `BitExact`
/// shadow propagation (overlapping uniques and non-default address-space ops fall back to Tier-0).
#[must_use]
pub(crate) fn superblock_supports_inline_shadow(sb: &SuperBlock) -> bool {
    for node in &sb.nodes {
        for inst in &node.opt.insts {
            let OptInstKind::Ops { ops, .. } = &inst.kind else {
                continue;
            };
            if has_overlapping_uniques(ops) {
                return false;
            }
            for &op in ops {
                if matches!(
                    op,
                    OptOp::LoadSpace { .. }
                        | OptOp::LoadRamPair { .. }
                        | OptOp::StoreSpace { .. }
                        | OptOp::StoreRamPair { .. }
                        | OptOp::StoreRamQuad { .. }
                        | OptOp::StoreRamSpan { .. }
                        | OptOp::ZeroCacheLine { .. }
                        | OptOp::UMulHi { .. }
                        | OptOp::UDiv128 { .. }
                        | OptOp::SDiv128 { .. }
                        | OptOp::BailIfNonZero { .. }
                        | OptOp::Float { .. }
                        | OptOp::FloatExt { .. }
                        | OptOp::VecFloat { .. }
                        | OptOp::VecInt { .. }
                        | OptOp::VecMem { .. }
                        | OptOp::ArmBranchInd { .. }
                        | OptOp::CallOtherInline { .. }
                        | OptOp::CsrAccess { .. }
                        | OptOp::FastSysreg { .. }
                        | OptOp::RvvOp { .. }
                        | OptOp::AvxGather { .. }
                ) {
                    return false;
                }
            }
        }
    }
    true
}

/// Computes `(uniform4_buckets, uniform8_buckets)` via fixed-point elimination over `sb`.
///
/// A bucket in `uniform4_buckets` holds only `0x0`/`0xF` per 4-byte lane across the entire
/// superblock; a bucket in `uniform8_buckets` holds only `0x00`/`0xFF` across all 8 bytes.
/// Under [`SHADOW_MODE_BITEXACT_SPECIALIZED`] (`0x84`), seeds non-constant pinned buckets from
/// `entry_reg_shadow` uniformity (caller must enforce the surviving uniformity invariants via
/// [`emit_entry_guard`] at function entry).
pub(crate) fn compute_uniform_buckets(
    sb: &SuperBlock,
    pin_plan: &PinPlan,
    pinned: &FastMap<u32, Variable>,
    const_buckets: &FastMap<u32, u8>,
    shadow_mode: u8,
    entry_reg_shadow: Option<&[u8]>,
    dead_ops: &FastSet<ShadowLoadSite>,
) -> (FastSet<u32>, FastSet<u32>) {
    let ps = pin_plan.pin_shift;
    let (mut u4, mut u8s) = if shadow_mode == SHADOW_MODE_BITEXACT_SPECIALIZED {
        let Some(entry_bits) = entry_reg_shadow else {
            return (new_fast_set(), new_fast_set());
        };
        let mut s4 = new_fast_set();
        let mut s8 = new_fast_set();
        for &q in pinned.keys() {
            if ps == 3 {
                let m = entry_bits.get(q as usize).copied().unwrap_or(0);
                if ((m ^ (m >> 1)) & 0x77) == 0 {
                    s4.insert(q);
                }
                if ((m ^ (m >> 1)) & 0x7F) == 0 {
                    s8.insert(q);
                }
            } else {
                let raw = entry_bits.get((q >> 1) as usize).copied().unwrap_or(0);
                let nib = (raw >> ((q & 1) * 4)) & 0x0F;
                if ((nib ^ (nib >> 1)) & 0x07) == 0 {
                    s4.insert(q);
                }
            }
        }
        (s4, s8)
    } else {
        let allow4 = shadow_mode == SHADOW_MODE_BITEXACT_UNIFORM4
            || shadow_mode == SHADOW_MODE_BITEXACT_UNIFORM8;
        let allow8 = shadow_mode == SHADOW_MODE_BITEXACT_UNIFORM8 && ps == 3;
        if !allow4 {
            return (new_fast_set(), new_fast_set());
        }
        let s4: FastSet<u32> = pinned.keys().copied().collect();
        let s8: FastSet<u32> = if allow8 {
            pinned.keys().copied().collect()
        } else {
            new_fast_set()
        };
        (s4, s8)
    };
    if u4.is_empty() && u8s.is_empty() {
        return (u4, u8s);
    }
    let mut u_uniqs: FastSet<(u32, u8)> = new_fast_set();
    loop {
        let before = u4.len() + u8s.len();
        for (node_idx, node) in sb.nodes.iter().enumerate() {
            for (inst_idx, inst) in node.opt.insts.iter().enumerate() {
                let OptInstKind::Ops { ops, .. } = &inst.kind else {
                    continue;
                };
                let is_intra = crate::pcode_passes::is_inst_intra_branch(ops);
                u_uniqs.clear();
                for (op_idx, &op) in ops.iter().enumerate() {
                    if !dead_ops.is_empty()
                        && dead_ops.contains(&ShadowLoadSite {
                            node_idx,
                            inst_idx,
                            op_idx,
                        })
                    {
                        continue;
                    }
                    match op {
                        OptOp::Alu {
                            op: opcode,
                            dst,
                            lhs,
                            ..
                        } => {
                            let sz = dst.size();
                            let is_smeared = !matches!(
                                opcode,
                                PcodeOp::Copy
                                    | PcodeOp::IntZExt
                                    | PcodeOp::IntSExt
                                    | PcodeOp::Piece
                            );
                            let same_copy = matches!(opcode, PcodeOp::Copy | PcodeOp::IntZExt)
                                && lhs.size() == sz;
                            let lhs_u =
                                operand_is_u(&u4, &u8s, const_buckets, &u_uniqs, ps, lhs, sz);
                            let res_u = sz == 1
                                || is_smeared
                                || (same_copy && lhs_u)
                                || (opcode == PcodeOp::IntSExt
                                    && operand_is_u(
                                        &u4,
                                        &u8s,
                                        const_buckets,
                                        &u_uniqs,
                                        ps,
                                        lhs,
                                        lhs.size(),
                                    ));
                            match dst {
                                OptDest::Unique { offset, size } => {
                                    if !is_intra && res_u {
                                        u_uniqs.insert((offset, size));
                                    } else {
                                        u_uniqs.remove(&(offset, size));
                                    }
                                }
                                OptDest::Reg { offset, size } => {
                                    let q = offset >> ps;
                                    let zext_4_to_8 = size == 8
                                        && opcode == PcodeOp::IntZExt
                                        && lhs.size() == 4
                                        && operand_is_u(
                                            &u4,
                                            &u8s,
                                            const_buckets,
                                            &u_uniqs,
                                            ps,
                                            lhs,
                                            4,
                                        );
                                    let copy_u4_qword = size == 8
                                        && same_copy
                                        && matches!(lhs, OptOperand::Reg { offset: lo, size: 8 } if (lo & 7) == 0 && (u4.contains(&(lo >> ps)) || const_buckets.get(&(lo >> ps)).is_some_and(|&c| ((c ^ (c >> 1)) & 0x77) == 0)));
                                    let ok4 = (((size == 4 && (offset & 3) == 0)
                                        || (size == 8 && (offset & 7) == 0))
                                        && res_u)
                                        || zext_4_to_8
                                        || copy_u4_qword;
                                    if !ok4 {
                                        u4.remove(&q);
                                    }
                                    let ok8 = size == 8 && (offset & 7) == 0 && res_u;
                                    if !ok8 {
                                        u8s.remove(&q);
                                    }
                                }
                            }
                        }
                        OptOp::SubPiece { dst, .. } => match dst {
                            OptDest::Reg { offset, .. } => {
                                let q = offset >> ps;
                                u4.remove(&q);
                                u8s.remove(&q);
                            }
                            OptDest::Unique { offset, size } => {
                                if size == 1 && !is_intra {
                                    u_uniqs.insert((offset, size));
                                } else {
                                    u_uniqs.remove(&(offset, size));
                                }
                            }
                        },
                        OptOp::LoadRam { dst, .. } => match dst {
                            OptDest::Reg { offset, .. } => {
                                let q = offset >> ps;
                                u4.remove(&q);
                                u8s.remove(&q);
                            }
                            OptDest::Unique { offset, size } => {
                                if size == 1 && !is_intra {
                                    u_uniqs.insert((offset, size));
                                } else {
                                    u_uniqs.remove(&(offset, size));
                                }
                            }
                        },
                        OptOp::DivRem { dst, .. } => match dst {
                            OptDest::Reg { offset, size } => {
                                let q = offset >> ps;
                                if !(size == 4 && (offset & 3) == 0)
                                    && !(size == 8 && (offset & 7) == 0)
                                {
                                    u4.remove(&q);
                                }
                                if !(size == 8 && (offset & 7) == 0) {
                                    u8s.remove(&q);
                                }
                            }
                            OptDest::Unique { offset, size } => {
                                if !is_intra {
                                    u_uniqs.insert((offset, size));
                                } else {
                                    u_uniqs.remove(&(offset, size));
                                }
                            }
                        },
                        _ => {}
                    }
                }
            }
        }
        if u4.len() + u8s.len() == before {
            break;
        }
    }
    (u4, u8s)
}

fn operand_is_u(
    u4: &FastSet<u32>,
    u8s: &FastSet<u32>,
    const_buckets: &FastMap<u32, u8>,
    u_uniqs: &FastSet<(u32, u8)>,
    ps: u8,
    op: OptOperand,
    want: u8,
) -> bool {
    match op {
        OptOperand::Const { .. } => true,
        OptOperand::Unique { offset, size } if size == want => {
            size == 1 || u_uniqs.contains(&(offset, size))
        }
        OptOperand::Reg { offset, size } if size == want => {
            if size == 1 {
                return true;
            }
            let q = offset >> ps;
            if let Some(&c) = const_buckets.get(&q) {
                if want == 4 && (offset & 3) == 0 {
                    let sh = if ps == 3 { offset & 4 } else { 0 };
                    let nib = (c >> sh) & 0x0F;
                    return nib == 0 || nib == 0x0F;
                }
                if want == 8 && (offset & 7) == 0 && ps == 3 {
                    return c == 0 || c == 0xFF;
                }
            }
            (want == 4 && (offset & 3) == 0 && u4.contains(&q))
                || (want == 8 && (offset & 7) == 0 && u8s.contains(&q))
        }
        _ => false,
    }
}

/// Collects 1-byte flag offsets from `sb.flag_bytes` that are actually read or written in `sb`.
pub(crate) fn collect_referenced_flag_bytes(sb: &SuperBlock) -> FastSet<u32> {
    let mut used = new_fast_set();
    let mut mark = |off: u32, sz: u8| {
        if sz == 1 && off <= i32::MAX as u32 && sb.flag_bytes.contains(&off) {
            used.insert(off);
        }
    };
    for node in &sb.nodes {
        for inst in &node.opt.insts {
            let OptInstKind::Ops { ops, .. } = &inst.kind else {
                continue;
            };
            for &op in ops {
                visit_op_regs_for_flags(op, &mut mark);
            }
        }
    }
    used
}

fn visit_op_regs_for_flags(op: OptOp, f: &mut impl FnMut(u32, u8)) {
    match op {
        OptOp::Alu { dst, lhs, rhs, .. } => {
            if let OptDest::Reg { offset, size } = dst {
                f(offset, size);
            }
            if let OptOperand::Reg { offset, size } = lhs {
                f(offset, size);
            }
            if let Some(OptOperand::Reg { offset, size }) = rhs {
                f(offset, size);
            }
        }
        OptOp::SubPiece { dst, src, .. } => {
            if let OptDest::Reg { offset, size } = dst {
                f(offset, size);
            }
            if let OptOperand::Reg { offset, size } = src {
                f(offset, size);
            }
        }
        OptOp::LoadRam { dst, addr } => {
            if let OptDest::Reg { offset, size } = dst {
                f(offset, size);
            }
            if let OptOperand::Reg { offset, size } = addr {
                f(offset, size);
            }
        }
        OptOp::StoreRam { addr, val } => {
            if let OptOperand::Reg { offset, size } = addr {
                f(offset, size);
            }
            if let OptOperand::Reg { offset, size } = val {
                f(offset, size);
            }
        }
        OptOp::DivRem { dst, lhs, rhs, .. } => {
            if let OptDest::Reg { offset, size } = dst {
                f(offset, size);
            }
            if let OptOperand::Reg { offset, size } = lhs {
                f(offset, size);
            }
            if let OptOperand::Reg { offset, size } = rhs {
                f(offset, size);
            }
        }
        OptOp::CBranch {
            cond: OptOperand::Reg { offset, size },
            ..
        }
        | OptOp::BranchInd {
            target: OptOperand::Reg { offset, size },
        } => f(offset, size),
        _ => {}
    }
}

/// Collects 1-byte flag offsets overlapped by any multi-byte register access in `sb`.
pub(crate) fn collect_non_unit_flag_overlaps(sb: &SuperBlock) -> FastSet<u32> {
    let mut bad = new_fast_set();
    let mut check = |off: u32, sz: u8| {
        if sz <= 1 {
            return;
        }
        for i in 0..u32::from(sz) {
            if let Some(byte) = off.checked_add(i)
                && sb.flag_bytes.contains(&byte)
            {
                bad.insert(byte);
            }
        }
    };
    for node in &sb.nodes {
        for inst in &node.opt.insts {
            let OptInstKind::Ops {
                ops, undo_slots, ..
            } = &inst.kind
            else {
                continue;
            };
            for slot in undo_slots {
                check(slot.reg_offset, slot.size);
            }
            for &op in ops {
                visit_op_regs_for_flags(op, &mut check);
            }
        }
    }
    bad
}

/// Computes sorted `(bucket_idx, exact_mask)` pairs for pinned register buckets whose shadow
/// bitmask stays equal to their live `entry_reg_shadow` value along every path in `sb`.
///
/// Uses a height-2 flat lattice (`Some(mask)` vs `None` = unknown) over `sb`, preserving
/// exact `BitExact` semantics including Kleene cancellations and smeared non-zero absorption.
pub(crate) fn compute_const_buckets(
    sb: &SuperBlock,
    pin_plan: &PinPlan,
    entry_reg_shadow: &[u8],
    dead_ops: &FastSet<ShadowLoadSite>,
) -> Vec<(u32, u8)> {
    let ps = pin_plan.pin_shift;
    let bucket_bytes = 1u8 << ps;
    let bucket_mask = if ps == 3 { 0xFFu8 } else { 0x0Fu8 };
    let mut ctx = AbsCtx {
        state: new_fast_map(),
        uniq: new_fast_map(),
        ps,
        bucket_bytes,
        changed: false,
    };
    for &(q, _written) in &pin_plan.buckets {
        let init = if ps == 3 {
            entry_reg_shadow.get(q as usize).copied().unwrap_or(0)
        } else {
            let raw = entry_reg_shadow
                .get((q >> 1) as usize)
                .copied()
                .unwrap_or(0);
            (raw >> ((q & 1) * 4)) & 0x0F
        };
        ctx.state.insert(q, Some(init & bucket_mask));
    }

    loop {
        ctx.changed = false;
        for (node_idx, node) in sb.nodes.iter().enumerate() {
            for (inst_idx, inst) in node.opt.insts.iter().enumerate() {
                let OptInstKind::Ops { ops, .. } = &inst.kind else {
                    continue;
                };
                let is_intra = crate::pcode_passes::is_inst_intra_branch(ops);
                ctx.uniq.clear();
                for (op_idx, &op) in ops.iter().enumerate() {
                    if !dead_ops.is_empty()
                        && dead_ops.contains(&ShadowLoadSite {
                            node_idx,
                            inst_idx,
                            op_idx,
                        })
                    {
                        continue;
                    }
                    match op {
                        OptOp::Alu {
                            op: opcode,
                            dst,
                            lhs,
                            rhs,
                        } => {
                            let val = eval_abs_alu(opcode, dst.size(), lhs, rhs, &ctx);
                            ctx.apply_dest(dst, val, is_intra);
                        }
                        OptOp::SubPiece {
                            dst,
                            src,
                            byte_offset,
                        } => {
                            let val = if byte_offset >= 8 {
                                Some(0)
                            } else {
                                ctx.read_op(src)
                                    .map(|m| (m >> byte_offset) & mask_u8(dst.size()))
                            };
                            ctx.apply_dest(dst, val, is_intra);
                        }
                        OptOp::LoadRam { dst, .. } => {
                            ctx.apply_dest(dst, None, is_intra);
                        }
                        OptOp::DivRem { dst, lhs, rhs, .. } => {
                            let val =
                                smear_abs(ctx.read_op(lhs), Some(ctx.read_op(rhs)), dst.size());
                            ctx.apply_dest(dst, val, is_intra);
                        }
                        _ => {}
                    }
                }
            }
        }
        if !ctx.changed {
            break;
        }
    }

    let mut out: Vec<(u32, u8)> = ctx
        .state
        .into_iter()
        .filter_map(|(q, v)| v.map(|m| (q, m)))
        .collect();
    out.sort_unstable_by_key(|&(q, _)| q);
    out
}

#[inline]
const fn mask_u8(size: u8) -> u8 {
    if size >= 8 {
        0xFF
    } else if size == 0 {
        0
    } else {
        (1u8 << size) - 1
    }
}

struct AbsCtx {
    state: FastMap<u32, Option<u8>>,
    uniq: FastMap<(u32, u8), Option<u8>>,
    ps: u8,
    bucket_bytes: u8,
    changed: bool,
}

impl AbsCtx {
    fn read_op(&self, op: OptOperand) -> Option<u8> {
        match op {
            OptOperand::Const { .. } => Some(0),
            OptOperand::Unique { offset, size } => {
                self.uniq.get(&(offset, size)).copied().flatten()
            }
            OptOperand::Reg { offset, size } => {
                if size == 0 || size > 8 {
                    return None;
                }
                let mut acc = 0u8;
                for i in 0..u32::from(size) {
                    let byte_off = offset.checked_add(i)?;
                    let q = byte_off >> self.ps;
                    let lane = (byte_off & (u32::from(self.bucket_bytes) - 1)) as u8;
                    let bm = (*self.state.get(&q)?)?;
                    acc |= ((bm >> lane) & 1) << i;
                }
                Some(acc)
            }
        }
    }

    fn apply_dest(&mut self, dst: OptDest, val: Option<u8>, is_intra: bool) {
        match dst {
            OptDest::Unique { offset, size } => {
                self.uniq
                    .insert((offset, size), if is_intra { None } else { val });
            }
            OptDest::Reg { offset, size } => {
                if size == 0 {
                    return;
                }
                let first_q = offset >> self.ps;
                let last_q = offset.saturating_add(u32::from(size) - 1) >> self.ps;
                if first_q == last_q {
                    if let Some(slot) = self.state.get_mut(&first_q)
                        && let Some(cur) = *slot
                    {
                        let lane = (offset & (u32::from(self.bucket_bytes) - 1)) as u8;
                        let m = mask_u8(size);
                        let next = val.map(|v| (cur & !(m << lane)) | ((v & m) << lane));
                        if next != Some(cur) {
                            *slot = None;
                            self.changed = true;
                        }
                    }
                } else {
                    for q in first_q..=last_q {
                        if let Some(slot) = self.state.get_mut(&q)
                            && slot.is_some()
                        {
                            *slot = None;
                            self.changed = true;
                        }
                    }
                }
            }
        }
    }
}

fn eval_abs_alu(
    opcode: PcodeOp,
    dst_size: u8,
    lhs: OptOperand,
    rhs: Option<OptOperand>,
    ctx: &AbsCtx,
) -> Option<u8> {
    let a = ctx.read_op(lhs);
    match opcode {
        PcodeOp::Copy | PcodeOp::IntZExt => a.map(|m| m & mask_u8(dst_size)),
        PcodeOp::IntSExt => {
            let m = a?;
            let src_sz = lhs.size();
            if dst_size <= src_sz {
                return Some(m & mask_u8(dst_size));
            }
            let sign_bit = (m >> src_sz.saturating_sub(1)) & 1;
            let ext = if sign_bit != 0 {
                mask_u8(dst_size) & !mask_u8(src_sz)
            } else {
                0
            };
            Some((m & mask_u8(src_sz)) | ext)
        }
        PcodeOp::Piece => {
            let lo_op = rhs?;
            let hi = a?;
            let lo = ctx.read_op(lo_op)?;
            let sh = lo_op.size();
            let combined = if sh >= 8 { lo } else { lo | (hi << sh) };
            Some(combined & mask_u8(dst_size))
        }
        PcodeOp::IntXor | PcodeOp::BoolXor | PcodeOp::IntSub => {
            if rhs == Some(lhs) {
                Some(0)
            } else {
                smear_abs(a, rhs.map(|r| ctx.read_op(r)), dst_size)
            }
        }
        PcodeOp::IntAnd | PcodeOp::IntMult | PcodeOp::BoolAnd => {
            if matches!(lhs, OptOperand::Const { value: 0, .. })
                || rhs.is_some_and(|r| matches!(r, OptOperand::Const { value: 0, .. }))
            {
                Some(0)
            } else {
                smear_abs(a, rhs.map(|r| ctx.read_op(r)), dst_size)
            }
        }
        PcodeOp::IntOr | PcodeOp::BoolOr => {
            let is_bool = opcode == PcodeOp::BoolOr;
            let is_ones = |op: OptOperand| match op {
                OptOperand::Const { value, size } => {
                    if is_bool {
                        value != 0
                    } else {
                        let m = width_mask(size);
                        (value & m) == m
                    }
                }
                _ => false,
            };
            if is_ones(lhs) || rhs.is_some_and(is_ones) {
                Some(0)
            } else {
                smear_abs(a, rhs.map(|r| ctx.read_op(r)), dst_size)
            }
        }
        _ => smear_abs(a, rhs.map(|r| ctx.read_op(r)), dst_size),
    }
}

#[inline]
const fn smear_abs(a: Option<u8>, ob: Option<Option<u8>>, dst_size: u8) -> Option<u8> {
    let a_zero = matches!(a, Some(0));
    let b_zero = match ob {
        None => true,
        Some(Some(0)) => true,
        Some(_) => false,
    };
    if a_zero && b_zero {
        return Some(0);
    }
    let a_nz = matches!(a, Some(v) if v != 0);
    let b_nz = matches!(ob, Some(Some(v)) if v != 0);
    if a_nz || b_nz {
        return Some(mask_u8(dst_size));
    }
    None
}

/// Identifies a `LoadRam` inside a [`SuperBlock`] whose shadow tag is proven dead (never read
/// before overwrite or absorbed into a constant-tainted bucket/Kleene identity, and not flushed
/// at any intervening fault or exit).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ShadowLoadSite {
    pub(crate) node_idx: usize,
    pub(crate) inst_idx: usize,
    pub(crate) op_idx: usize,
}

/// Computes the set of [`ShadowLoadSite`]s whose shadow emission (`LoadRam`, `Alu`, `SubPiece`,
/// `DivRem`) is proven dead and can be skipped soundly.
pub(crate) fn compute_dead_shadow_loads(
    sb: &SuperBlock,
    pin_shift: u8,
    const_buckets: &FastMap<u32, u8>,
) -> FastSet<ShadowLoadSite> {
    let mut dead_loads = new_fast_set();
    if !sb.has_load_ram && const_buckets.is_empty() {
        return dead_loads;
    }
    let n = sb.nodes.len();
    let mut pc_to_node = new_fast_map();
    for (idx, node) in sb.nodes.iter().enumerate() {
        pc_to_node.insert(node.opt.entry_pc, idx);
    }
    let entry_ctx_w0 = sb.entry_ctx.words[0];
    let can_propagate_succs = |node_idx: usize| -> bool {
        let node = &sb.nodes[node_idx];
        let Some(last) = node.opt.insts.last() else {
            return false;
        };
        if last.next_ctx_w0 != entry_ctx_w0
            || !matches!(last.kind, OptInstKind::Ops { .. })
            || !node.hoist_forward_budget
            || node.succs.is_empty()
        {
            return false;
        }
        let edge_ok = |pc: u64| -> bool {
            let Some(&dst) = pc_to_node.get(&pc) else {
                return false;
            };
            // Only forward same-weight budget-hoisted edges are guaranteed not to emit a
            // `BudgetExhausted` exit (which flushes all non-const registers, e.g. on loops).
            sb.nodes[dst].rpo_pos > node.rpo_pos && sb.nodes[dst].loop_weight == node.loop_weight
        };
        if node.can_fallthrough_same_ctx && !edge_ok(node.opt.fallthrough_pc) {
            return false;
        }
        for inst in &node.opt.insts {
            let OptInstKind::Ops { ops, .. } = &inst.kind else {
                return false;
            };
            for &op in ops {
                match op {
                    OptOp::Branch {
                        target: crate::pcode_opt::BranchTarget::ExternalPc(pc),
                    }
                    | OptOp::CBranch {
                        target: crate::pcode_opt::BranchTarget::ExternalPc(pc),
                        ..
                    } if !edge_ok(pc) => return false,
                    OptOp::BranchInd { .. } | OptOp::ArmBranchInd { .. } => return false,
                    _ => {}
                }
            }
        }
        true
    };

    // Single reverse-RPO pass over the strictly-forward budget-hoisted DAG.
    let mut dead_in: Vec<FastSet<u32>> = (0..n).map(|_| new_fast_set()).collect();
    let mut live_u: FastSet<(u32, u8)> = new_fast_set();
    for &node_idx in sb.rpo.iter().rev() {
        let mut dead_r = if can_propagate_succs(node_idx) {
            let succs = &sb.nodes[node_idx].succs;
            let mut acc = dead_in[succs[0]].clone();
            for &succ in &succs[1..] {
                acc.retain(|b| dead_in[succ].contains(b));
            }
            acc
        } else {
            new_fast_set()
        };
        step_node_dead_loads(
            &sb.nodes[node_idx].opt.insts,
            node_idx,
            pin_shift,
            const_buckets,
            &mut dead_r,
            &mut live_u,
            Some(&mut dead_loads),
        );
        dead_in[node_idx] = dead_r;
    }
    dead_loads
}

fn step_node_dead_loads(
    insts: &[crate::pcode_opt::OptInst],
    node_idx: usize,
    ps: u8,
    const_buckets: &FastMap<u32, u8>,
    dead_r: &mut FastSet<u32>,
    live_u: &mut FastSet<(u32, u8)>,
    mut out: Option<&mut FastSet<ShadowLoadSite>>,
) {
    let bmask = (1u32 << ps) - 1;
    let is_const_byte = |bo: u32| const_buckets.contains_key(&(bo >> ps));
    let is_dest_dead = |dst: OptDest, dr: &FastSet<u32>, lu: &FastSet<(u32, u8)>| match dst {
        OptDest::Unique { offset, size } => !lu.contains(&(offset, size)),
        OptDest::Reg { offset, size } => (0..u32::from(size.min(8))).all(|i| {
            offset
                .checked_add(i)
                .is_some_and(|bo| is_const_byte(bo) || dr.contains(&bo))
        }),
    };
    let kill_dest = |dst: OptDest, dr: &mut FastSet<u32>, lu: &mut FastSet<(u32, u8)>| match dst {
        OptDest::Unique { offset, size } => {
            lu.remove(&(offset, size));
        }
        OptDest::Reg { offset, size } => {
            for i in 0..u32::from(size.min(8)) {
                if let Some(bo) = offset.checked_add(i) {
                    dr.insert(bo);
                }
            }
        }
    };
    let gen_op = |op: OptOperand, dr: &mut FastSet<u32>, lu: &mut FastSet<(u32, u8)>| match op {
        OptOperand::Const { .. } => {}
        OptOperand::Unique { offset, size } => {
            lu.insert((offset, size));
        }
        OptOperand::Reg { offset, size } => {
            for i in 0..u32::from(size.min(8)) {
                if let Some(bo) = offset.checked_add(i)
                    && !is_const_byte(bo)
                {
                    dr.remove(&bo);
                }
            }
        }
    };
    let const_nz = |op: OptOperand| -> bool {
        let OptOperand::Reg { offset, size } = op else {
            return false;
        };
        (0..u32::from(size.min(8))).any(|i| {
            offset.checked_add(i).is_some_and(|bo| {
                const_buckets
                    .get(&(bo >> ps))
                    .is_some_and(|&c| ((c >> (bo & bmask)) & 1) != 0)
            })
        })
    };

    for (inst_idx, inst) in insts.iter().enumerate().rev() {
        let OptInstKind::Ops { ops, may_fault, .. } = &inst.kind else {
            dead_r.clear();
            continue;
        };
        if crate::pcode_passes::is_inst_intra_branch(ops) {
            dead_r.clear();
            continue;
        }
        live_u.clear();
        for (op_idx, &op) in ops.iter().enumerate().rev() {
            match op {
                OptOp::Alu {
                    op: opcode,
                    dst,
                    lhs,
                    rhs,
                } => {
                    let dead = is_dest_dead(dst, dead_r, live_u);
                    kill_dest(dst, dead_r, live_u);
                    if dead {
                        if let Some(set) = out.as_deref_mut() {
                            set.insert(ShadowLoadSite {
                                node_idx,
                                inst_idx,
                                op_idx,
                            });
                        }
                        continue;
                    }
                    let is_const = match opcode {
                        PcodeOp::Copy | PcodeOp::IntZExt | PcodeOp::IntSExt | PcodeOp::Piece => {
                            false
                        }
                        PcodeOp::IntXor | PcodeOp::BoolXor | PcodeOp::IntSub => {
                            rhs == Some(lhs) || const_nz(lhs) || rhs.is_some_and(const_nz)
                        }
                        PcodeOp::IntAnd | PcodeOp::IntMult | PcodeOp::BoolAnd => {
                            matches!(lhs, OptOperand::Const { value: 0, .. })
                                || rhs.is_some_and(|r| {
                                    matches!(r, OptOperand::Const { value: 0, .. })
                                })
                                || const_nz(lhs)
                                || rhs.is_some_and(const_nz)
                        }
                        PcodeOp::IntOr | PcodeOp::BoolOr => {
                            let is_bool = opcode == PcodeOp::BoolOr;
                            let is_ones = |o: OptOperand| match o {
                                OptOperand::Const { value, size } => {
                                    if is_bool {
                                        value != 0
                                    } else {
                                        let m = width_mask(size);
                                        (value & m) == m
                                    }
                                }
                                _ => false,
                            };
                            is_ones(lhs)
                                || rhs.is_some_and(is_ones)
                                || const_nz(lhs)
                                || rhs.is_some_and(const_nz)
                        }
                        _ => const_nz(lhs) || rhs.is_some_and(const_nz),
                    };
                    if !is_const {
                        gen_op(lhs, dead_r, live_u);
                        if let Some(r) = rhs {
                            gen_op(r, dead_r, live_u);
                        }
                    }
                }
                OptOp::SubPiece {
                    dst,
                    src,
                    byte_offset,
                } => {
                    let dead = is_dest_dead(dst, dead_r, live_u);
                    kill_dest(dst, dead_r, live_u);
                    if dead {
                        if let Some(set) = out.as_deref_mut() {
                            set.insert(ShadowLoadSite {
                                node_idx,
                                inst_idx,
                                op_idx,
                            });
                        }
                    } else if byte_offset < 8 {
                        gen_op(src, dead_r, live_u);
                    }
                }
                OptOp::DivRem { dst, lhs, rhs, .. } => {
                    let dead = is_dest_dead(dst, dead_r, live_u);
                    kill_dest(dst, dead_r, live_u);
                    if dead {
                        if let Some(set) = out.as_deref_mut() {
                            set.insert(ShadowLoadSite {
                                node_idx,
                                inst_idx,
                                op_idx,
                            });
                        }
                    } else if !const_nz(lhs) && !const_nz(rhs) {
                        gen_op(lhs, dead_r, live_u);
                        gen_op(rhs, dead_r, live_u);
                    }
                    dead_r.clear();
                }
                OptOp::LoadRam { dst, .. } => {
                    if is_dest_dead(dst, dead_r, live_u)
                        && let Some(set) = out.as_deref_mut()
                    {
                        set.insert(ShadowLoadSite {
                            node_idx,
                            inst_idx,
                            op_idx,
                        });
                    }
                    kill_dest(dst, dead_r, live_u);
                    dead_r.clear();
                }
                OptOp::StoreRam { val, .. } => {
                    gen_op(val, dead_r, live_u);
                    dead_r.clear();
                }
                OptOp::Branch { .. } | OptOp::CBranch { .. } => {}
                _ => {
                    dead_r.clear();
                }
            }
        }
        // A faulting instruction rolls back to its entry via `shadow_undo_vars`, so shadow writes
        // before its faulting op must not mark an earlier instruction's shadow write dead.
        if *may_fault {
            dead_r.clear();
        }
    }
}

/// Borrowed bucket invariants checked by [`emit_const_bucket_guard`] at `0x84` block entry.
pub(crate) struct ShadowGuardSpec<'a> {
    pub(crate) base: Value,
    pub(crate) shadow_reg: MemFlagsData,
    pub(crate) pin_shift: u8,
    pub(crate) const_buckets: &'a FastMap<u32, u8>,
    pub(crate) uniform4: &'a FastSet<u32>,
    pub(crate) uniform8: &'a FastSet<u32>,
    pub(crate) guard_uniform: bool,
    pub(crate) mismatch_blk: ClifBlock,
}

/// Emits a one-time entry guard comparing `reg_shadow_bits` against every `(bucket, mask)` in
/// `const_buckets` and, when `guard_uniform` is `true` (`0x84`), every surviving uniform bucket in
/// `uniform4` / `uniform8`, branching to `mismatch_blk` if any bucket differs.
pub(crate) fn emit_const_bucket_guard(b: &mut FunctionBuilder<'_>, spec: ShadowGuardSpec<'_>) {
    let ShadowGuardSpec {
        base,
        shadow_reg,
        pin_shift,
        const_buckets,
        uniform4,
        uniform8,
        guard_uniform,
        mismatch_blk,
    } = spec;
    let load_bucket = |b: &mut FunctionBuilder<'_>, q: u32| -> Value {
        if pin_shift == 3 {
            b.ins().uload8(types::I64, shadow_reg, base, q as i32)
        } else {
            let raw = b
                .ins()
                .uload8(types::I64, shadow_reg, base, (q >> 1) as i32);
            let sh = i64::from((q & 1) * 4);
            let shifted = if sh > 0 {
                b.ins().ushr_imm_s(raw, sh)
            } else {
                raw
            };
            b.ins().band_imm_s(shifted, 0x0F)
        }
    };
    let mut acc: Option<Value> = None;
    let mut items: Vec<(u32, u8)> = const_buckets.iter().map(|(&q, &m)| (q, m)).collect();
    items.sort_unstable_by_key(|&(q, _)| q);
    for (q, expected) in items {
        let cur = load_bucket(b, q);
        let diff = if expected == 0 {
            cur
        } else {
            b.ins().bxor_imm_s(cur, i64::from(expected))
        };
        acc = Some(acc.map_or(diff, |prev| b.ins().bor(prev, diff)));
    }
    if guard_uniform && (!uniform4.is_empty() || !uniform8.is_empty()) {
        let mut u_items: Vec<u32> = uniform4
            .iter()
            .chain(uniform8.iter())
            .copied()
            .filter(|q| !const_buckets.contains_key(q))
            .collect();
        u_items.sort_unstable();
        u_items.dedup();
        for q in u_items {
            let cur = load_bucket(b, q);
            let shifted = b.ins().ushr_imm_s(cur, 1);
            let adj = b.ins().bxor(cur, shifted);
            let mask = if pin_shift == 3 {
                if uniform8.contains(&q) {
                    0x7Fi64
                } else {
                    0x77i64
                }
            } else {
                0x07i64
            };
            let diff = b.ins().band_imm_s(adj, mask);
            acc = Some(acc.map_or(diff, |prev| b.ins().bor(prev, diff)));
        }
    }
    if let Some(diff) = acc {
        let bad = b.ins().icmp_imm_s(IntCC::NotEqual, diff, 0);
        let ok_blk = b.create_block();
        b.ins().brif(bad, mismatch_blk, &[], ok_blk, &[]);
        b.switch_to_block(ok_blk);
    }
}
