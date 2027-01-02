// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strict structural and bounds validation for deserialized [`crate::block_cache`] entries so
//! tampered or corrupted `.gblk` shards can never introduce out-of-bounds register/unique offsets
//! into Tier-1/Tier-2 JIT compilation.

#![forbid(unsafe_code)]

use crate::block_cache::MAX_CACHED_BLOCK_BYTES;
use crate::pcode_opt::{
    BranchTarget, MAX_UNDO_SLOTS, OptDest, OptOp, OptOperand, UndoSlot, VecIntDest, VecIntElem,
    VecIntKind, VecLoc,
};
use crate::pcode_types::RvvOpKind;

const MAX_CACHED_STATE_BYTES: usize = 1024 * 1024;

#[inline]
fn valid_dest(dst: OptDest, min_regs: usize, min_uniq: usize) -> bool {
    match dst {
        OptDest::Reg { offset, size } => {
            matches!(size, 1 | 2 | 4 | 8)
                && (offset as usize)
                    .checked_add(usize::from(size))
                    .is_some_and(|e| e <= min_regs)
        }
        OptDest::Unique { offset, size } => {
            matches!(size, 1 | 2 | 4 | 8)
                && (offset as usize)
                    .checked_add(usize::from(size))
                    .is_some_and(|e| e <= min_uniq)
        }
    }
}

#[inline]
fn valid_operand(op: OptOperand, min_regs: usize, min_uniq: usize) -> bool {
    match op {
        OptOperand::Const { size, .. } => matches!(size, 1 | 2 | 4 | 8),
        OptOperand::Reg { offset, size } => {
            matches!(size, 1 | 2 | 4 | 8)
                && (offset as usize)
                    .checked_add(usize::from(size))
                    .is_some_and(|e| e <= min_regs)
        }
        OptOperand::Unique { offset, size } => {
            matches!(size, 1 | 2 | 4 | 8)
                && (offset as usize)
                    .checked_add(usize::from(size))
                    .is_some_and(|e| e <= min_uniq)
        }
    }
}

#[inline]
fn valid_vec_loc(loc: VecLoc, min_regs: usize, min_uniq: usize) -> bool {
    match loc {
        VecLoc::Reg(off) => (off as usize)
            .checked_add(16)
            .is_some_and(|e| e <= min_regs),
        VecLoc::Unique(off) => (off as usize)
            .checked_add(16)
            .is_some_and(|e| e <= min_uniq),
    }
}

#[inline]
fn valid_target(target: BranchTarget, op_len: usize) -> bool {
    match target {
        BranchTarget::IntraOp(idx) => idx <= op_len,
        BranchTarget::ExternalPc { .. } => true,
    }
}

/// Validates every register/unique offset, access size, branch target, RVV register index, and
/// AVX2 gather lane geometry in `op` against `(min_regs, min_uniq, op_len)`.
pub(crate) fn validate_opt_op(op: &OptOp, min_regs: usize, min_uniq: usize, op_len: usize) -> bool {
    match *op {
        OptOp::Alu { dst, lhs, rhs, .. } | OptOp::Float { dst, lhs, rhs, .. } => {
            valid_dest(dst, min_regs, min_uniq)
                && valid_operand(lhs, min_regs, min_uniq)
                && rhs.is_none_or(|r| valid_operand(r, min_regs, min_uniq))
        }
        OptOp::SubPiece { dst, src, .. } => {
            valid_dest(dst, min_regs, min_uniq) && valid_operand(src, min_regs, min_uniq)
        }
        OptOp::LoadRam { dst, addr } | OptOp::LoadSpace { dst, addr, .. } => {
            valid_dest(dst, min_regs, min_uniq) && valid_operand(addr, min_regs, min_uniq)
        }
        OptOp::StoreRam { addr, val } | OptOp::StoreSpace { addr, val, .. } => {
            valid_operand(addr, min_regs, min_uniq) && valid_operand(val, min_regs, min_uniq)
        }
        OptOp::StoreRamPair { addr, lo, hi } => {
            valid_operand(addr, min_regs, min_uniq)
                && valid_operand(lo, min_regs, min_uniq)
                && valid_operand(hi, min_regs, min_uniq)
        }
        OptOp::LoadRamPair {
            addr,
            dst_lo,
            dst_hi,
        } => {
            valid_operand(addr, min_regs, min_uniq)
                && valid_dest(dst_lo, min_regs, min_uniq)
                && valid_dest(dst_hi, min_regs, min_uniq)
        }
        OptOp::StoreRamQuad { addr, words } => {
            valid_operand(addr, min_regs, min_uniq)
                && words.iter().all(|&w| valid_operand(w, min_regs, min_uniq))
        }
        OptOp::ZeroCacheLine { addr } => valid_operand(addr, min_regs, min_uniq),
        OptOp::StoreRamSpan {
            addr,
            src_unique,
            byte_len,
        } => {
            let max_span = crate::direct_ram::simd_callother::MAX_STORE_SPAN_BYTES as u8;
            valid_operand(addr, min_regs, min_uniq)
                && (1..=max_span).contains(&byte_len)
                && (src_unique as usize)
                    .checked_add(usize::from(byte_len))
                    .is_some_and(|e| e <= min_uniq)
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
            valid_dest(dst_q, min_regs, min_uniq)
                && valid_dest(dst_r, min_regs, min_uniq)
                && valid_operand(lo, min_regs, min_uniq)
                && valid_operand(hi, min_regs, min_uniq)
                && valid_operand(div, min_regs, min_uniq)
        }
        OptOp::BailIfNonZero { cond } => valid_operand(cond, min_regs, min_uniq),
        OptOp::DivRem { dst, lhs, rhs, .. } | OptOp::UMulHi { dst, lhs, rhs } => {
            valid_dest(dst, min_regs, min_uniq)
                && valid_operand(lhs, min_regs, min_uniq)
                && valid_operand(rhs, min_regs, min_uniq)
        }
        OptOp::FloatExt { dst, a, b, c, .. } => {
            valid_dest(dst, min_regs, min_uniq)
                && valid_operand(a, min_regs, min_uniq)
                && b.is_none_or(|v| valid_operand(v, min_regs, min_uniq))
                && c.is_none_or(|v| valid_operand(v, min_regs, min_uniq))
        }
        OptOp::VecFloat { dst, a, b, c, .. } => {
            valid_vec_loc(dst, min_regs, min_uniq)
                && valid_vec_loc(a, min_regs, min_uniq)
                && b.is_none_or(|v| valid_vec_loc(v, min_regs, min_uniq))
                && c.is_none_or(|v| valid_vec_loc(v, min_regs, min_uniq))
        }
        OptOp::VecInt {
            kind,
            dst,
            a,
            b,
            c,
            scalar,
        } => validate_vec_int((kind, dst, a, b, c, scalar), min_regs, min_uniq),
        OptOp::VecMem { addr, lo, hi, .. } => {
            valid_operand(addr, min_regs, min_uniq)
                && valid_vec_loc(lo, min_regs, min_uniq)
                && hi.is_none_or(|v| valid_vec_loc(v, min_regs, min_uniq))
        }
        OptOp::CallOtherInline { .. } => true,
        OptOp::CsrAccess { dst, val, size, .. } => {
            matches!(size, 1 | 2 | 4 | 8)
                && dst.is_none_or(|d| valid_dest(d, min_regs, min_uniq))
                && val.is_none_or(|v| valid_operand(v, min_regs, min_uniq))
        }
        OptOp::FastSysreg {
            kind,
            cap_mask,
            dst,
            val,
        } => {
            use crate::pcode_types::FastSysregKind;
            let kind_ok = match kind {
                FastSysregKind::ReadSlot { slot } => {
                    usize::from(slot) < crate::abi::FAST_SYSREG_SLOTS
                        && dst.is_some()
                        && val.is_none()
                }
                FastSysregKind::WriteSlot { slot } => {
                    usize::from(slot) < crate::abi::FAST_SYSREG_SLOTS
                        && dst.is_none()
                        && val.is_some()
                }
                FastSysregKind::ReadCounter { .. } | FastSysregKind::ReadCntfrq => {
                    dst.is_some() && val.is_none()
                }
                FastSysregKind::CheckCap => dst.is_none() && val.is_none(),
            };
            cap_mask != 0
                && kind_ok
                && dst.is_none_or(|d| valid_dest(d, min_regs, min_uniq))
                && val.is_none_or(|v| valid_operand(v, min_regs, min_uniq))
        }
        OptOp::RvvOp {
            kind,
            vd,
            vs2,
            vs1_or_imm,
            scalar,
        } => {
            let kind_ok = match kind {
                RvvOpKind::Vle { eew } | RvvOpKind::Vse { eew } => matches!(eew, 1 | 2 | 4 | 8),
                _ => true,
            };
            kind_ok
                && vd < 32
                && vs2 < 32
                && vs1_or_imm < 32
                && scalar.is_none_or(|s| valid_operand(s, min_regs, min_uniq))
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
            let fv = usize::from(full_vec_bytes);
            let dw = usize::from(dst_write_bytes);
            let data_span = usize::from(lanes) * usize::from(data_bytes);
            let idx_span = usize::from(lanes) * usize::from(idx_bytes);
            valid_operand(base_addr, min_regs, min_uniq)
                && scale_shift <= 3
                && matches!(idx_bytes, 4 | 8)
                && matches!(data_bytes, 4 | 8)
                && (1..=8).contains(&lanes)
                && matches!(dst_write_bytes, 16 | 32 | 64)
                && matches!(full_vec_bytes, 16 | 32 | 64)
                && dst_write_bytes <= full_vec_bytes
                && data_span <= 32
                && data_span <= dw
                && idx_span <= 32
                && idx_span <= fv
                && (dst_reg as usize)
                    .checked_add(fv)
                    .is_some_and(|e| e <= min_regs)
                && (mask_reg as usize)
                    .checked_add(fv)
                    .is_some_and(|e| e <= min_regs)
                && (idx_reg as usize)
                    .checked_add(fv)
                    .is_some_and(|e| e <= min_regs)
        }
        OptOp::Branch { target } => valid_target(target, op_len),
        OptOp::CBranch { cond, target } => {
            valid_operand(cond, min_regs, min_uniq) && valid_target(target, op_len)
        }
        OptOp::BranchInd { target } => valid_operand(target, min_regs, min_uniq),
        OptOp::ArmBranchInd { target, tmode, .. } => {
            valid_operand(target, min_regs, min_uniq) && valid_operand(tmode, min_regs, min_uniq)
        }
    }
}

fn validate_vec_int(
    (kind, dst, a, b, c, scalar): (
        VecIntKind,
        VecIntDest,
        VecLoc,
        Option<VecLoc>,
        Option<VecLoc>,
        Option<OptOperand>,
    ),
    min_regs: usize,
    min_uniq: usize,
) -> bool {
    if let VecIntKind::ZeroBank {
        base,
        stride,
        count,
        start_off,
        end_off,
    } = kind
    {
        if !matches!(dst, VecIntDest::None)
            || count == 0
            || count > 32
            || start_off >= end_off
            || start_off % 16 != 0
            || end_off % 16 != 0
            || u32::from(stride) < u32::from(end_off)
            || u32::from(stride) % 16 != 0
        {
            return false;
        }
        let span = usize::from(count - 1)
            .checked_mul(usize::from(stride))
            .and_then(|s| s.checked_add(usize::from(end_off)))
            .and_then(|s| (base as usize).checked_add(s));
        return span.is_some_and(|end| end <= min_regs && end <= i32::MAX as usize);
    }

    let dst_ok = match (kind, dst) {
        (
            VecIntKind::IsZero | VecIntKind::MovMsk(_) | VecIntKind::ExtractLane { .. },
            VecIntDest::Scalar(d),
        ) => valid_dest(d, min_regs, min_uniq),
        (
            VecIntKind::IsZero | VecIntKind::MovMsk(_) | VecIntKind::ExtractLane { .. },
            VecIntDest::Vec(_) | VecIntDest::None,
        )
        | (_, VecIntDest::Scalar(_) | VecIntDest::None) => false,
        (_, VecIntDest::Vec(v)) => valid_vec_loc(v, min_regs, min_uniq),
    };
    if !dst_ok {
        return false;
    }

    let kind_ok = match kind {
        VecIntKind::AddSatS(e)
        | VecIntKind::AddSatU(e)
        | VecIntKind::SubSatS(e)
        | VecIntKind::SubSatU(e)
        | VecIntKind::AvgU(e) => matches!(e, VecIntElem::B1 | VecIntElem::B2),
        VecIntKind::MulLo(e) => matches!(e, VecIntElem::B2 | VecIntElem::B4 | VecIntElem::B8),
        VecIntKind::MinU(e)
        | VecIntKind::MaxU(e)
        | VecIntKind::MinS(e)
        | VecIntKind::MaxS(e)
        | VecIntKind::PairMinU(e)
        | VecIntKind::PairMaxU(e) => matches!(e, VecIntElem::B1 | VecIntElem::B2 | VecIntElem::B4),
        VecIntKind::ShlImm { elem, .. }
        | VecIntKind::ShrUImm { elem, .. }
        | VecIntKind::ShlCountVec(elem)
        | VecIntKind::ShrUCountVec(elem) => {
            matches!(elem, VecIntElem::B2 | VecIntElem::B4 | VecIntElem::B8)
        }
        VecIntKind::ShrSImm { elem, .. } | VecIntKind::ShrSCountVec(elem) => {
            matches!(elem, VecIntElem::B2 | VecIntElem::B4)
        }
        VecIntKind::Shuffle16(mask) => mask.iter().all(|&m| m < 32),
        VecIntKind::InsertLane { elem, idx } | VecIntKind::ExtractLane { elem, idx } => {
            idx < elem.lanes()
        }
        VecIntKind::PackSS(e) | VecIntKind::PackUS(e) => {
            matches!(e, VecIntElem::B2 | VecIntElem::B4)
        }
        VecIntKind::WidenS { src, dst } | VecIntKind::WidenU { src, dst } => {
            src.bytes() < dst.bytes()
        }
        VecIntKind::ScalarToVecZero(_) => scalar.is_some(),
        VecIntKind::BlendVarByte => b.is_some() && c.is_some(),
        _ => true,
    };
    kind_ok
        && valid_vec_loc(a, min_regs, min_uniq)
        && b.is_none_or(|v| valid_vec_loc(v, min_regs, min_uniq))
        && c.is_none_or(|v| valid_vec_loc(v, min_regs, min_uniq))
        && scalar.is_none_or(|s| valid_operand(s, min_regs, min_uniq))
}

/// Validates block-level header fields (`byte_len`, `min_regs_bytes`, `min_unique_bytes`,
/// `addr_mask`) and per-instruction `undo_slots` + `ops`.
pub(crate) fn validate_block_header(
    code_len: u32,
    byte_len: u64,
    inst_len: usize,
    min_regs: usize,
    min_uniq: usize,
    addr_mask: u64,
) -> bool {
    code_len > 0
        && (code_len as usize) <= MAX_CACHED_BLOCK_BYTES
        && byte_len == u64::from(code_len)
        && inst_len > 0
        && inst_len <= usize::from(u16::MAX)
        && min_regs <= MAX_CACHED_STATE_BYTES
        && min_uniq <= MAX_CACHED_STATE_BYTES
        && matches!(addr_mask, 0xFFFF_FFFF | u64::MAX)
}

/// Validates a single instruction's `undo_slots` and `ops` against `(min_regs, min_uniq)`.
pub(crate) fn validate_inst_ops(
    ops: &[OptOp],
    undo_slots: &[UndoSlot],
    min_regs: usize,
    min_uniq: usize,
) -> bool {
    if undo_slots.len() > MAX_UNDO_SLOTS {
        return false;
    }
    for slot in undo_slots {
        if !matches!(slot.size, 1 | 2 | 4 | 8)
            || (slot.reg_offset as usize)
                .checked_add(usize::from(slot.size))
                .is_none_or(|e| e > min_regs)
        {
            return false;
        }
    }
    ops.iter()
        .all(|op| validate_opt_op(op, min_regs, min_uniq, ops.len()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pcode_opt::{OptDest, OptOperand, VecIntDest, VecIntElem, VecIntKind, VecLoc};

    #[test]
    fn vec_int_and_vec_mem_validation_rejects_tampered_ops() {
        let r0 = VecLoc::Reg(0);
        let r16 = VecLoc::Reg(16);
        let u0 = VecLoc::Unique(0);
        let d_sc = OptDest::Reg { offset: 0, size: 8 };
        let o_sc = OptOperand::Reg { offset: 0, size: 8 };

        // Valid VecInt cases.
        assert!(validate_opt_op(
            &OptOp::VecInt {
                kind: VecIntKind::Add(VecIntElem::B1),
                dst: VecIntDest::Vec(r0),
                a: r0,
                b: Some(r16),
                c: None,
                scalar: None,
            },
            64,
            32,
            1,
        ));
        assert!(validate_opt_op(
            &OptOp::VecInt {
                kind: VecIntKind::MovMsk(VecIntElem::B1),
                dst: VecIntDest::Scalar(d_sc),
                a: r0,
                b: Some(r16),
                c: None,
                scalar: None,
            },
            64,
            32,
            1,
        ));
        assert!(validate_opt_op(
            &OptOp::VecInt {
                kind: VecIntKind::ZeroBank {
                    base: 0,
                    stride: 64,
                    count: 16,
                    start_off: 16,
                    end_off: 64,
                },
                dst: VecIntDest::None,
                a: r0,
                b: None,
                c: None,
                scalar: None,
            },
            1024,
            0,
            1,
        ));

        // Tampered ZeroBank: count=0, count>32, misaligned stride, OOB min_regs, wrong dst.
        for bad_zb in [
            VecIntKind::ZeroBank {
                base: 0,
                stride: 64,
                count: 0,
                start_off: 16,
                end_off: 64,
            },
            VecIntKind::ZeroBank {
                base: 0,
                stride: 64,
                count: 33,
                start_off: 16,
                end_off: 64,
            },
            VecIntKind::ZeroBank {
                base: 0,
                stride: 48,
                count: 4,
                start_off: 16,
                end_off: 64,
            },
            VecIntKind::ZeroBank {
                base: 0,
                stride: 64,
                count: 16,
                start_off: 16,
                end_off: 64,
            },
        ] {
            let lim = if matches!(bad_zb, VecIntKind::ZeroBank { count: 16, .. }) {
                512
            } else {
                4096
            };
            assert!(!validate_opt_op(
                &OptOp::VecInt {
                    kind: bad_zb,
                    dst: VecIntDest::None,
                    a: r0,
                    b: None,
                    c: None,
                    scalar: None,
                },
                lim,
                0,
                1,
            ));
        }

        // Tampered dst kind mismatches (scalar op with Vec dst, vec op with Scalar/None dst).
        assert!(!validate_opt_op(
            &OptOp::VecInt {
                kind: VecIntKind::MovMsk(VecIntElem::B1),
                dst: VecIntDest::Vec(r0),
                a: r0,
                b: None,
                c: None,
                scalar: None,
            },
            64,
            32,
            1,
        ));
        assert!(!validate_opt_op(
            &OptOp::VecInt {
                kind: VecIntKind::Add(VecIntElem::B4),
                dst: VecIntDest::Scalar(d_sc),
                a: r0,
                b: Some(r16),
                c: None,
                scalar: None,
            },
            64,
            32,
            1,
        ));

        // Tampered Shuffle16 mask (>= 32), lane index OOB, invalid width, missing scalar/b/c.
        let mut bad_mask = [0u8; 16];
        bad_mask[7] = 32;
        assert!(!validate_opt_op(
            &OptOp::VecInt {
                kind: VecIntKind::Shuffle16(bad_mask),
                dst: VecIntDest::Vec(r0),
                a: r0,
                b: Some(r16),
                c: None,
                scalar: None,
            },
            64,
            32,
            1,
        ));
        assert!(!validate_opt_op(
            &OptOp::VecInt {
                kind: VecIntKind::ExtractLane {
                    elem: VecIntElem::B8,
                    idx: 2,
                },
                dst: VecIntDest::Scalar(d_sc),
                a: r0,
                b: None,
                c: None,
                scalar: None,
            },
            64,
            32,
            1,
        ));
        assert!(!validate_opt_op(
            &OptOp::VecInt {
                kind: VecIntKind::InsertLane {
                    elem: VecIntElem::B4,
                    idx: 4,
                },
                dst: VecIntDest::Vec(r0),
                a: r0,
                b: None,
                c: None,
                scalar: Some(o_sc),
            },
            64,
            32,
            1,
        ));
        assert!(!validate_opt_op(
            &OptOp::VecInt {
                kind: VecIntKind::BlendVarByte,
                dst: VecIntDest::Vec(r0),
                a: r0,
                b: Some(r16),
                c: None,
                scalar: None,
            },
            64,
            32,
            1,
        ));
        assert!(!validate_opt_op(
            &OptOp::VecInt {
                kind: VecIntKind::ScalarToVecZero(VecIntElem::B4),
                dst: VecIntDest::Vec(r0),
                a: r0,
                b: None,
                c: None,
                scalar: None,
            },
            64,
            32,
            1,
        ));
        assert!(!validate_opt_op(
            &OptOp::VecInt {
                kind: VecIntKind::WidenU {
                    src: VecIntElem::B4,
                    dst: VecIntElem::B2,
                },
                dst: VecIntDest::Vec(r0),
                a: r0,
                b: None,
                c: None,
                scalar: None,
            },
            64,
            32,
            1,
        ));
        assert!(!validate_opt_op(
            &OptOp::VecInt {
                kind: VecIntKind::ShrSImm {
                    elem: VecIntElem::B8,
                    cnt: 1,
                },
                dst: VecIntDest::Vec(r0),
                a: r0,
                b: None,
                c: None,
                scalar: None,
            },
            64,
            32,
            1,
        ));

        // Tampered VecMem: OOB reg/unique/addr.
        assert!(validate_opt_op(
            &OptOp::VecMem {
                is_store: false,
                addr: o_sc,
                lo: r0,
                hi: Some(u0),
            },
            16,
            16,
            1,
        ));
        assert!(!validate_opt_op(
            &OptOp::VecMem {
                is_store: true,
                addr: o_sc,
                lo: VecLoc::Reg(4),
                hi: None,
            },
            16,
            16,
            1,
        ));
        assert!(!validate_opt_op(
            &OptOp::VecMem {
                is_store: false,
                addr: o_sc,
                lo: r0,
                hi: Some(VecLoc::Unique(8)),
            },
            16,
            16,
            1,
        ));

        // StoreRamSpan bounds: 1..=128 accepted (including 88B vpush {d5-d15}), 0 and 129 rejected.
        for ok_len in [1u8, 64, 88, 128] {
            assert!(validate_opt_op(
                &OptOp::StoreRamSpan {
                    addr: o_sc,
                    src_unique: 0,
                    byte_len: ok_len,
                },
                16,
                128,
                1,
            ));
        }
        for bad_len in [0u8, 129] {
            assert!(!validate_opt_op(
                &OptOp::StoreRamSpan {
                    addr: o_sc,
                    src_unique: 0,
                    byte_len: bad_len,
                },
                16,
                256,
                1,
            ));
        }
    }
}
