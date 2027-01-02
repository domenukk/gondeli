// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room, architecture-neutral P-Code SWAR lane coalescing, post-increment contiguous load
//! coalescing (e.g. AArch64 `ld1 {v0.16b}, [x2]`), and straight-line `Unique` sub-slice SSA
//! forwarding (e.g. RISC-V `addiw`/`*w` writing `u:8` then reading `u:4`).
//!
//! Zero `unsafe` code; compiles identically on native hosts and `wasm32`.

use gndli_sleigh::PcodeOp;

use crate::pcode_opt::{OptDest, OptOp, OptOperand, width_mask};

use super::simd_callother::{alloc_u64, alu1, alu2, repeat_lane_mask};
use super::swar_pack::coalesce_swar_packuswb;
pub(crate) use super::swar_pack::forward_unique_subslices;

const BYTE_LO7_MASK: u64 = 0x7f7f_7f7f_7f7f_7f7f;
const BYTE_HI_MASK: u64 = 0x8080_8080_8080_8080;
pub(super) const EVEN_BYTE_MASK: u64 = 0x00ff_00ff_00ff_00ff;
const EVEN_WORD_MASK: u64 = 0x0000_ffff_0000_ffff;
const LOW_DWORD_MASK: u64 = 0x0000_0000_ffff_ffff;
pub(super) const BYTE_ALL_ONES: u64 = 0xff;
const BYTE_EQ_LANES: usize = 8;
pub(super) const QWORD_BYTES: u32 = 8;
pub(super) const DWORD_BYTES: u32 = 4;
const PAIR_BYTES: u32 = 16;

#[inline]
pub(super) const fn c64(value: u64) -> OptOperand {
    OptOperand::Const { value, size: 8 }
}

#[inline]
pub(super) const fn c32(value: u64) -> OptOperand {
    OptOperand::Const { value, size: 4 }
}

#[inline]
pub(super) const fn ranges_disjoint(a_off: u32, a_len: u32, b_off: u32, b_len: u32) -> bool {
    a_off.saturating_add(a_len) <= b_off || b_off.saturating_add(b_len) <= a_off
}

#[inline]
const fn ranges_eq_or_disjoint(a_off: u32, b_off: u32, len: u32) -> bool {
    a_off == b_off || ranges_disjoint(a_off, len, b_off, len)
}

#[inline]
pub(super) fn reg_in_bounds(off: u32, size: u32) -> bool {
    off.checked_add(size)
        .is_some_and(|end| end <= (i32::MAX as u32))
}

fn operand_overlaps_unique(op: OptOperand, off: u32, size: u8) -> bool {
    if let OptOperand::Unique { offset, size: sz } = op {
        !ranges_disjoint(offset, u32::from(sz), off, u32::from(size))
    } else {
        false
    }
}

fn op_reads_unique(op: OptOp, off: u32, size: u8) -> bool {
    let chk = |o: OptOperand| operand_overlaps_unique(o, off, size);
    match op {
        OptOp::Alu { lhs, rhs, .. } | OptOp::Float { lhs, rhs, .. } => {
            chk(lhs) || rhs.is_some_and(chk)
        }
        OptOp::FloatExt { a, b, c, .. } => chk(a) || b.is_some_and(chk) || c.is_some_and(chk),
        OptOp::VecFloat { kind, a, b, c, .. } => {
            let chk_v = |loc: crate::pcode_opt::VecLoc| matches!(loc, crate::pcode_opt::VecLoc::Unique(uo) if !ranges_disjoint(uo, 16, off, u32::from(size)));
            (kind != crate::pcode_opt::VecFloatKind::Zero && chk_v(a))
                || b.is_some_and(chk_v)
                || c.is_some_and(chk_v)
        }
        OptOp::VecInt {
            kind,
            a,
            b,
            c,
            scalar,
            ..
        } => {
            let chk_v = |loc: crate::pcode_opt::VecLoc| matches!(loc, crate::pcode_opt::VecLoc::Unique(uo) if !ranges_disjoint(uo, 16, off, u32::from(size)));
            let reads_a = !matches!(
                kind,
                crate::pcode_opt::VecIntKind::ZeroBank { .. }
                    | crate::pcode_opt::VecIntKind::ScalarToVecZero(_)
            ) && !(matches!(kind, crate::pcode_opt::VecIntKind::Splat(_))
                && scalar.is_some());
            (reads_a && chk_v(a))
                || b.is_some_and(chk_v)
                || c.is_some_and(chk_v)
                || scalar.is_some_and(chk)
        }
        OptOp::VecMem {
            is_store,
            addr,
            lo,
            hi,
        } => {
            let chk_v = |loc: crate::pcode_opt::VecLoc| matches!(loc, crate::pcode_opt::VecLoc::Unique(uo) if !ranges_disjoint(uo, 16, off, u32::from(size)));
            chk(addr) || (is_store && (chk_v(lo) || hi.is_some_and(chk_v)))
        }
        OptOp::SubPiece { src, .. } => chk(src),
        OptOp::LoadRam { addr, .. }
        | OptOp::LoadSpace { addr, .. }
        | OptOp::LoadRamPair { addr, .. }
        | OptOp::ZeroCacheLine { addr }
        | OptOp::AvxGather {
            base_addr: addr, ..
        } => chk(addr),
        OptOp::CsrAccess { val, .. } | OptOp::FastSysreg { val, .. } => val.is_some_and(chk),
        OptOp::RvvOp { scalar, .. } => scalar.is_some_and(chk),
        OptOp::CallOtherInline { .. } => false,
        OptOp::StoreRam { addr, val } | OptOp::StoreSpace { addr, val, .. } => {
            chk(addr) || chk(val)
        }
        OptOp::StoreRamPair { addr, lo, hi } => chk(addr) || chk(lo) || chk(hi),
        OptOp::StoreRamQuad { addr, words } => chk(addr) || words.into_iter().any(chk),
        OptOp::StoreRamSpan {
            addr,
            src_unique,
            byte_len,
        } => chk(addr) || !ranges_disjoint(src_unique, u32::from(byte_len), off, u32::from(size)),
        OptOp::UDiv128 { lo, hi, div, .. } | OptOp::SDiv128 { lo, hi, div, .. } => {
            chk(lo) || chk(hi) || chk(div)
        }
        OptOp::BailIfNonZero { cond } | OptOp::CBranch { cond, .. } => chk(cond),
        OptOp::DivRem { lhs, rhs, .. } | OptOp::UMulHi { lhs, rhs, .. } => chk(lhs) || chk(rhs),
        OptOp::BranchInd { target } => chk(target),
        OptOp::ArmBranchInd { target, tmode, .. } => chk(target) || chk(tmode),
        OptOp::Branch { .. } => false,
    }
}

pub(super) fn unique_read_after(ops: &[OptOp], start: usize, off: u32, size: u8) -> bool {
    ops[start..]
        .iter()
        .any(|&op| op_reads_unique(op, off, size))
}

/// Applies sound, architecture-neutral SWAR lane coalescing and post-increment load coalescing
/// to a single straight-line instruction's `OptOp` slice.
///
/// Must be skipped under byte-exact inline shadow propagation (`!policy.allow_wide_store`) so
/// per-byte taint masks are never smeared across 64-bit SWAR lanes.
#[derive(Clone, Copy)]
struct PostIncPair {
    dst_off: u32,
    elem: u8,
    ptr_op: OptOperand,
    ptr_dst: OptDest,
}

struct PostIncRun {
    consumed: usize,
    replacement: [OptOp; 2],
}

struct SwarRewrite {
    consumed: usize,
    ops: Vec<OptOp>,
}

pub(crate) fn coalesce_swar_and_postinc(
    ops: &mut Vec<OptOp>,
    addr_mask: u64,
    has_intra_branch: bool,
    allow_load_pair: bool,
    uniq_end: &mut usize,
    min_regs: &mut usize,
) -> bool {
    if has_intra_branch || ops.len() < 2 {
        return false;
    }
    let mut changed = false;
    changed |= coalesce_postinc_loads(ops, addr_mask, allow_load_pair);
    changed |= coalesce_swar_const_shifts(ops, uniq_end);
    changed |= coalesce_swar_byte_eq(ops, uniq_end);
    changed |= coalesce_swar_even_byte_narrow(ops, uniq_end, min_regs);
    changed |= coalesce_swar_packuswb(ops, uniq_end);
    changed
}

/// Matches `N` consecutive `(LoadRam(Reg[dst + i*s]:s, ptr), IntAdd(ptr, ptr, s))` pairs covering
/// `16` bytes (with `allow_load_pair`) or `8` bytes on 64-bit address spaces (`addr_mask ==
/// u64::MAX`, 8-byte `ptr`), collapsing them into a single `LoadRamPair` / `LoadRam:8` followed by
/// `IntAdd(ptr, ptr, total)`.
fn coalesce_postinc_loads(ops: &mut Vec<OptOp>, addr_mask: u64, allow_load_pair: bool) -> bool {
    if addr_mask != u64::MAX || ops.len() < 4 {
        return false;
    }
    let mut out: Option<Vec<OptOp>> = None;
    let mut i = 0usize;
    while i < ops.len() {
        let matched = match_postinc_run(&ops[i..], allow_load_pair);
        if let Some(run) = matched {
            let buf = out.get_or_insert_with(|| ops[..i].to_vec());
            buf.extend(run.replacement);
            i += run.consumed;
        } else {
            if let Some(buf) = &mut out {
                buf.push(ops[i]);
            }
            i += 1;
        }
    }
    if let Some(buf) = out {
        *ops = buf;
        true
    } else {
        false
    }
}

fn match_postinc_pair(slice: &[OptOp]) -> Option<PostIncPair> {
    if slice.len() < 2 {
        return None;
    }
    let OptOp::LoadRam {
        dst: OptDest::Reg {
            offset: dst_off,
            size: elem,
        },
        addr: ptr_op,
    } = slice[0]
    else {
        return None;
    };
    if !matches!(elem, 1 | 2 | 4) {
        return None;
    }
    let OptOp::Alu {
        op: PcodeOp::IntAdd,
        dst: ptr_dst,
        lhs,
        rhs: Some(OptOperand::Const { value: step, .. }),
    } = slice[1]
    else {
        return None;
    };
    if step != u64::from(elem) || lhs != ptr_op || ptr_dst.as_operand() != ptr_op {
        return None;
    }
    // Require a full 64-bit pointer (matching `pair_coalesce.rs`) so 32-bit pointer wraparound
    // at `0xFFFF_FFFF -> 0` is never widened into a non-wrapping `SoftMmu` access.
    if ptr_op.size() != 8 {
        return None;
    }
    Some(PostIncPair {
        dst_off,
        elem,
        ptr_op,
        ptr_dst,
    })
}

fn match_postinc_run(slice: &[OptOp], allow_load_pair: bool) -> Option<PostIncRun> {
    let first = match_postinc_pair(slice)?;
    let (base_dst, elem, ptr_op, ptr_dst) =
        (first.dst_off, first.elem, first.ptr_op, first.ptr_dst);
    let elem_u32 = u32::from(elem);
    let max_lanes = (PAIR_BYTES / elem_u32) as usize;
    let mut lanes = 1usize;
    while lanes < max_lanes {
        let Some(cur) = match_postinc_pair(&slice[lanes * 2..]) else {
            break;
        };
        if cur.elem != elem
            || cur.ptr_op != ptr_op
            || Some(cur.dst_off) != base_dst.checked_add((lanes as u32) * elem_u32)
        {
            break;
        }
        lanes += 1;
    }
    let total_avail = (lanes as u32) * elem_u32;
    let total = if total_avail >= PAIR_BYTES && allow_load_pair {
        PAIR_BYTES
    } else if total_avail >= QWORD_BYTES {
        QWORD_BYTES
    } else {
        return None;
    };
    if !reg_in_bounds(base_dst, total) {
        return None;
    }
    if let OptOperand::Reg {
        offset: p_off,
        size: p_sz,
    } = ptr_op
        && !ranges_disjoint(p_off, u32::from(p_sz), base_dst, total)
    {
        return None;
    }
    let load_op = if total == PAIR_BYTES {
        OptOp::LoadRamPair {
            addr: ptr_op,
            dst_lo: OptDest::Reg {
                offset: base_dst,
                size: 8,
            },
            dst_hi: OptDest::Reg {
                offset: base_dst + QWORD_BYTES,
                size: 8,
            },
        }
    } else {
        OptOp::LoadRam {
            dst: OptDest::Reg {
                offset: base_dst,
                size: 8,
            },
            addr: ptr_op,
        }
    };
    let inc_op = alu2(
        PcodeOp::IntAdd,
        ptr_dst,
        ptr_op,
        OptOperand::Const {
            value: u64::from(total),
            size: ptr_op.size(),
        },
    );
    Some(PostIncRun {
        consumed: ((total / elem_u32) as usize) * 2,
        replacement: [load_op, inc_op],
    })
}

/// Coalesces `8 / elem` consecutive `IntLeft`/`IntRight` ops (`elem` in `{1, 2, 4}`) sharing a
/// constant shift count across contiguous 8-byte register spans into a single 64-bit SWAR shift
/// and lane mask.
fn coalesce_swar_const_shifts(ops: &mut Vec<OptOp>, uniq_end: &mut usize) -> bool {
    let mut out: Option<Vec<OptOp>> = None;
    let mut i = 0usize;
    while i < ops.len() {
        if let Some(rw) = match_swar_shift(&ops[i..], uniq_end) {
            let buf = out.get_or_insert_with(|| ops[..i].to_vec());
            buf.extend(rw.ops);
            i += rw.consumed;
        } else {
            if let Some(buf) = &mut out {
                buf.push(ops[i]);
            }
            i += 1;
        }
    }
    if let Some(buf) = out {
        *ops = buf;
        true
    } else {
        false
    }
}

fn match_swar_shift(slice: &[OptOp], uniq_end: &mut usize) -> Option<SwarRewrite> {
    let OptOp::Alu {
        op: shift_op @ (PcodeOp::IntLeft | PcodeOp::IntRight),
        dst: OptDest::Reg {
            offset: d0,
            size: elem,
        },
        lhs: OptOperand::Reg {
            offset: s0,
            size: lsz,
        },
        rhs: Some(OptOperand::Const {
            value: k,
            size: rsz,
        }),
    } = slice[0]
    else {
        return None;
    };
    if !matches!(elem, 1 | 2 | 4) || lsz != elem {
        return None;
    }
    let elem_u32 = u32::from(elem);
    let lanes = (QWORD_BYTES / elem_u32) as usize;
    if slice.len() < lanes || !reg_in_bounds(d0, QWORD_BYTES) || !reg_in_bounds(s0, QWORD_BYTES) {
        return None;
    }
    if !d0.is_multiple_of(QWORD_BYTES) || !s0.is_multiple_of(QWORD_BYTES) {
        return None;
    }
    if !ranges_eq_or_disjoint(d0, s0, QWORD_BYTES) {
        return None;
    }
    let shift = k & width_mask(rsz);
    for (lane, &item) in slice.iter().enumerate().take(lanes).skip(1) {
        let off = (lane as u32) * elem_u32;
        let OptOp::Alu {
            op,
            dst: OptDest::Reg {
                offset: d,
                size: ds,
            },
            lhs:
                OptOperand::Reg {
                    offset: s,
                    size: ls,
                },
            rhs:
                Some(OptOperand::Const {
                    value: kv,
                    size: ks,
                }),
        } = item
        else {
            return None;
        };
        if op != shift_op
            || ds != elem
            || ls != elem
            || d != d0 + off
            || s != s0 + off
            || (kv & width_mask(ks)) != shift
        {
            return None;
        }
    }
    let dst_q = OptDest::Reg {
        offset: d0,
        size: 8,
    };
    let src_q = OptOperand::Reg {
        offset: s0,
        size: 8,
    };
    let ebits = u64::from(elem) * 8;
    if shift == 0 {
        return Some(SwarRewrite {
            consumed: lanes,
            ops: vec![alu1(PcodeOp::Copy, dst_q, src_q)],
        });
    }
    if shift >= ebits {
        return Some(SwarRewrite {
            consumed: lanes,
            ops: vec![alu1(PcodeOp::Copy, dst_q, c64(0))],
        });
    }
    let full_lane = width_mask(elem);
    let lane_mask = if shift_op == PcodeOp::IntLeft {
        (full_lane << shift) & full_lane
    } else {
        full_lane >> shift
    };
    let mask = repeat_lane_mask(usize::from(elem), lane_mask);
    let Ok(tmp) = alloc_u64(uniq_end) else {
        return None;
    };
    Some(SwarRewrite {
        consumed: lanes,
        ops: vec![
            alu2(shift_op, tmp, src_q, c32(shift)),
            alu2(PcodeOp::IntAnd, dst_q, tmp.as_operand(), c64(mask)),
        ],
    })
}

/// Coalesces 8 consecutive byte-equality-mask pairs
/// `u_i:1 = IntEqual(Reg[s+i]:1, rhs_i); Reg[d+i]:1 = IntMult(u_i:1, 0xff)` (e.g. NEON `cmeq` and
/// x86 `pcmpeqb`) into a 6-7 op 64-bit SWAR sequence writing `Reg[d]:8`.
fn coalesce_swar_byte_eq(ops: &mut Vec<OptOp>, uniq_end: &mut usize) -> bool {
    if ops.len() < BYTE_EQ_LANES * 2 {
        return false;
    }
    let mut out: Option<Vec<OptOp>> = None;
    let mut i = 0usize;
    while i < ops.len() {
        if let Some(seq) = match_swar_byte_eq(ops, i, uniq_end) {
            let buf = out.get_or_insert_with(|| ops[..i].to_vec());
            buf.extend(seq);
            i += BYTE_EQ_LANES * 2;
        } else {
            if let Some(buf) = &mut out {
                buf.push(ops[i]);
            }
            i += 1;
        }
    }
    if let Some(buf) = out {
        *ops = buf;
        true
    } else {
        false
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ByteEqRhs {
    Const(u8),
    Reg(u32),
}

fn match_swar_byte_eq(ops: &[OptOp], start: usize, uniq_end: &mut usize) -> Option<Vec<OptOp>> {
    let end = start + BYTE_EQ_LANES * 2;
    if end > ops.len() {
        return None;
    }
    let mut s0 = 0u32;
    let mut d0 = 0u32;
    let mut rhs_kind = ByteEqRhs::Const(0);
    let mut temps = [0u32; BYTE_EQ_LANES];
    for (lane, tslot) in temps.iter_mut().enumerate() {
        let idx = start + lane * 2;
        let OptOp::Alu {
            op: PcodeOp::IntEqual,
            dst:
                OptDest::Unique {
                    offset: u_off,
                    size: 1,
                },
            lhs:
                OptOperand::Reg {
                    offset: s_off,
                    size: 1,
                },
            rhs: Some(rhs_op),
        } = ops[idx]
        else {
            return None;
        };
        let OptOp::Alu {
            op: PcodeOp::IntMult,
            dst:
                OptDest::Reg {
                    offset: d_off,
                    size: 1,
                },
            lhs: ml,
            rhs: Some(mr),
        } = ops[idx + 1]
        else {
            return None;
        };
        let u_op = OptOperand::Unique {
            offset: u_off,
            size: 1,
        };
        let is_ff = |o: OptOperand| matches!(o, OptOperand::Const { value, size: 1 } if (value & BYTE_ALL_ONES) == BYTE_ALL_ONES);
        if !((ml == u_op && is_ff(mr)) || (mr == u_op && is_ff(ml))) {
            return None;
        }
        let cur_rhs = match rhs_op {
            OptOperand::Const { value, size: 1 } => ByteEqRhs::Const((value & BYTE_ALL_ONES) as u8),
            OptOperand::Reg { offset, size: 1 } => ByteEqRhs::Reg(offset),
            _ => return None,
        };
        if lane == 0 {
            s0 = s_off;
            d0 = d_off;
            rhs_kind = cur_rhs;
        } else {
            let off = lane as u32;
            if s_off != s0 + off || d_off != d0 + off {
                return None;
            }
            let expect_rhs = match rhs_kind {
                ByteEqRhs::Const(c) => ByteEqRhs::Const(c),
                ByteEqRhs::Reg(r0) => ByteEqRhs::Reg(r0 + off),
            };
            if cur_rhs != expect_rhs {
                return None;
            }
        }
        *tslot = u_off;
    }
    if !d0.is_multiple_of(QWORD_BYTES)
        || !s0.is_multiple_of(QWORD_BYTES)
        || !reg_in_bounds(d0, QWORD_BYTES)
        || !reg_in_bounds(s0, QWORD_BYTES)
        || !ranges_eq_or_disjoint(d0, s0, QWORD_BYTES)
    {
        return None;
    }
    if let ByteEqRhs::Reg(r0) = rhs_kind
        && (!r0.is_multiple_of(QWORD_BYTES)
            || !reg_in_bounds(r0, QWORD_BYTES)
            || !ranges_eq_or_disjoint(d0, r0, QWORD_BYTES))
    {
        return None;
    }
    if temps.iter().any(|&u| unique_read_after(ops, end, u, 1)) {
        return None;
    }
    let src_q = OptOperand::Reg {
        offset: s0,
        size: 8,
    };
    let dst_q = OptDest::Reg {
        offset: d0,
        size: 8,
    };
    let mut seq = Vec::with_capacity(8);
    let diff = match rhs_kind {
        ByteEqRhs::Const(0) => src_q,
        ByteEqRhs::Const(c) => {
            let Ok(t) = alloc_u64(uniq_end) else {
                return None;
            };
            seq.push(alu2(
                PcodeOp::IntXor,
                t,
                src_q,
                c64(repeat_lane_mask(1, u64::from(c))),
            ));
            t.as_operand()
        }
        ByteEqRhs::Reg(r0) => {
            let Ok(t) = alloc_u64(uniq_end) else {
                return None;
            };
            seq.push(alu2(
                PcodeOp::IntXor,
                t,
                src_q,
                OptOperand::Reg {
                    offset: r0,
                    size: 8,
                },
            ));
            t.as_operand()
        }
    };
    let (Ok(lo), Ok(sum), Ok(nz), Ok(hi), Ok(zbit), Ok(zsh)) = (
        alloc_u64(uniq_end),
        alloc_u64(uniq_end),
        alloc_u64(uniq_end),
        alloc_u64(uniq_end),
        alloc_u64(uniq_end),
        alloc_u64(uniq_end),
    ) else {
        return None;
    };
    // Per byte `b`: `((b & 0x7f) + 0x7f) | b` has bit 7 set iff `b != 0` (no cross-byte carry).
    seq.extend([
        alu2(PcodeOp::IntAnd, lo, diff, c64(BYTE_LO7_MASK)),
        alu2(PcodeOp::IntAdd, sum, lo.as_operand(), c64(BYTE_LO7_MASK)),
        alu2(PcodeOp::IntOr, nz, sum.as_operand(), diff),
        alu2(PcodeOp::IntAnd, hi, nz.as_operand(), c64(BYTE_HI_MASK)),
        alu2(PcodeOp::IntXor, zbit, hi.as_operand(), c64(BYTE_HI_MASK)),
        alu2(PcodeOp::IntRight, zsh, zbit.as_operand(), c32(7)),
        alu2(
            PcodeOp::IntMult,
            dst_q,
            zsh.as_operand(),
            c64(BYTE_ALL_ONES),
        ),
    ]);
    Some(seq)
}

/// Packs the 4 even bytes (`[0, 2, 4, 6]`) of a 64-bit operand (already masked to `EVEN_BYTE_MASK`
/// when `already_masked` is `true`) into the low 32 bits of a fresh 64-bit `Unique`.
pub(super) fn emit_pack_even_bytes_u32(
    seq: &mut Vec<OptOp>,
    q: OptOperand,
    already_masked: bool,
    uniq_end: &mut usize,
) -> Option<OptOperand> {
    let b = if already_masked {
        q
    } else {
        let Ok(t) = alloc_u64(uniq_end) else {
            return None;
        };
        seq.push(alu2(PcodeOp::IntAnd, t, q, c64(EVEN_BYTE_MASK)));
        t.as_operand()
    };
    let (Ok(s8), Ok(o8), Ok(w), Ok(s16), Ok(o16), Ok(d)) = (
        alloc_u64(uniq_end),
        alloc_u64(uniq_end),
        alloc_u64(uniq_end),
        alloc_u64(uniq_end),
        alloc_u64(uniq_end),
        alloc_u64(uniq_end),
    ) else {
        return None;
    };
    seq.extend([
        alu2(PcodeOp::IntRight, s8, b, c32(8)),
        alu2(PcodeOp::IntOr, o8, b, s8.as_operand()),
        alu2(PcodeOp::IntAnd, w, o8.as_operand(), c64(EVEN_WORD_MASK)),
        alu2(PcodeOp::IntRight, s16, w.as_operand(), c32(16)),
        alu2(PcodeOp::IntOr, o16, w.as_operand(), s16.as_operand()),
        alu2(PcodeOp::IntAnd, d, o16.as_operand(), c64(LOW_DWORD_MASK)),
    ]);
    Some(d.as_operand())
}

/// Coalesces 8 (or 4) consecutive even-byte narrowing copies `Reg[d+i]:1 = Reg[s+2*i]:1`
/// (e.g. NEON `shrn`/`xtn .8b`) into a single 64-bit (or 32-bit) SWAR pack.
fn coalesce_swar_even_byte_narrow(
    ops: &mut Vec<OptOp>,
    uniq_end: &mut usize,
    min_regs: &mut usize,
) -> bool {
    if ops.len() < 4 {
        return false;
    }
    let mut out: Option<Vec<OptOp>> = None;
    let mut i = 0usize;
    while i < ops.len() {
        if let Some(rw) = match_even_byte_narrow(&ops[i..], uniq_end, min_regs) {
            let buf = out.get_or_insert_with(|| ops[..i].to_vec());
            buf.extend(rw.ops);
            i += rw.consumed;
        } else {
            if let Some(buf) = &mut out {
                buf.push(ops[i]);
            }
            i += 1;
        }
    }
    if let Some(buf) = out {
        *ops = buf;
        true
    } else {
        false
    }
}

fn match_even_byte_narrow(
    slice: &[OptOp],
    uniq_end: &mut usize,
    min_regs: &mut usize,
) -> Option<SwarRewrite> {
    let OptOp::Alu {
        op: PcodeOp::Copy,
        dst: OptDest::Reg {
            offset: d0,
            size: 1,
        },
        lhs: OptOperand::Reg {
            offset: s0,
            size: 1,
        },
        rhs: None,
    } = slice[0]
    else {
        return None;
    };
    if !s0.is_multiple_of(QWORD_BYTES) || !d0.is_multiple_of(DWORD_BYTES) {
        return None;
    }
    let mut lanes = 1usize;
    while lanes < 8 && lanes < slice.len() {
        let OptOp::Alu {
            op: PcodeOp::Copy,
            dst: OptDest::Reg { offset: d, size: 1 },
            lhs: OptOperand::Reg { offset: s, size: 1 },
            rhs: None,
        } = slice[lanes]
        else {
            break;
        };
        if Some(d) != d0.checked_add(lanes as u32) || Some(s) != s0.checked_add((lanes as u32) * 2)
        {
            break;
        }
        lanes += 1;
    }
    if lanes == 8
        && d0.is_multiple_of(QWORD_BYTES)
        && reg_in_bounds(d0, QWORD_BYTES)
        && reg_in_bounds(s0, PAIR_BYTES)
        && ranges_disjoint(d0, QWORD_BYTES, s0, PAIR_BYTES)
    {
        let mut seq = Vec::with_capacity(16);
        let lo = emit_pack_even_bytes_u32(
            &mut seq,
            OptOperand::Reg {
                offset: s0,
                size: 8,
            },
            false,
            uniq_end,
        )?;
        let hi = emit_pack_even_bytes_u32(
            &mut seq,
            OptOperand::Reg {
                offset: s0 + QWORD_BYTES,
                size: 8,
            },
            false,
            uniq_end,
        )?;
        let Ok(hi_sh) = alloc_u64(uniq_end) else {
            return None;
        };
        seq.push(alu2(PcodeOp::IntLeft, hi_sh, hi, c32(32)));
        seq.push(alu2(
            PcodeOp::IntOr,
            OptDest::Reg {
                offset: d0,
                size: 8,
            },
            lo,
            hi_sh.as_operand(),
        ));
        // Widening `Reg[s0 + 2*i]:1` (i = 0..8) to two 8-byte reads touches trailing byte `s0 + 15`.
        *min_regs = (*min_regs).max((s0 + PAIR_BYTES) as usize);
        return Some(SwarRewrite {
            consumed: 8,
            ops: seq,
        });
    }
    if lanes >= 4
        && reg_in_bounds(d0, DWORD_BYTES)
        && reg_in_bounds(s0, QWORD_BYTES)
        && ranges_disjoint(d0, DWORD_BYTES, s0, QWORD_BYTES)
    {
        let mut seq = Vec::with_capacity(8);
        let lo = emit_pack_even_bytes_u32(
            &mut seq,
            OptOperand::Reg {
                offset: s0,
                size: 8,
            },
            false,
            uniq_end,
        )?;
        seq.push(OptOp::SubPiece {
            dst: OptDest::Reg {
                offset: d0,
                size: 4,
            },
            src: lo,
            byte_offset: 0,
        });
        // Widening `Reg[s0 + 2*i]:1` (i = 0..4) to an 8-byte read touches trailing byte `s0 + 7`.
        *min_regs = (*min_regs).max((s0 + QWORD_BYTES) as usize);
        return Some(SwarRewrite {
            consumed: 4,
            ops: seq,
        });
    }
    None
}

#[cfg(all(
    feature = "cit-runtime",
    not(target_family = "wasm"),
    any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift")
))]
pub(crate) fn opt_dest_overlaps(
    a: crate::pcode_opt::OptDest,
    b: crate::pcode_opt::OptDest,
) -> bool {
    use crate::pcode_opt::OptDest;
    match (a, b) {
        (
            OptDest::Reg {
                offset: ao,
                size: asz,
            },
            OptDest::Reg {
                offset: bo,
                size: bsz,
            },
        )
        | (
            OptDest::Unique {
                offset: ao,
                size: asz,
            },
            OptDest::Unique {
                offset: bo,
                size: bsz,
            },
        ) => ao < bo.saturating_add(u32::from(bsz)) && bo < ao.saturating_add(u32::from(asz)),
        _ => false,
    }
}

#[cfg(all(
    feature = "cit-runtime",
    not(target_family = "wasm"),
    any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift")
))]
pub(crate) fn opt_op_overlaps_dest(
    op: crate::pcode_opt::OptOperand,
    d: crate::pcode_opt::OptDest,
) -> bool {
    use crate::pcode_opt::{OptDest, OptOperand};
    match (op, d) {
        (
            OptOperand::Reg {
                offset: ao,
                size: asz,
            },
            OptDest::Reg {
                offset: bo,
                size: bsz,
            },
        )
        | (
            OptOperand::Unique {
                offset: ao,
                size: asz,
            },
            OptDest::Unique {
                offset: bo,
                size: bsz,
            },
        ) => ao < bo.saturating_add(u32::from(bsz)) && bo < ao.saturating_add(u32::from(asz)),
        _ => false,
    }
}

#[cfg(all(
    feature = "cit-runtime",
    not(target_family = "wasm"),
    any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift")
))]
pub(crate) fn op_touches_dest(
    op: crate::pcode_opt::OptOp,
    d: crate::pcode_opt::OptDest,
) -> (bool, bool) {
    use crate::pcode_opt::OptOp;
    let rd = |x| opt_op_overlaps_dest(x, d);
    let wr = |x| opt_dest_overlaps(x, d);
    match op {
        OptOp::Alu { dst, lhs, rhs, .. } => (rd(lhs) || rhs.is_some_and(rd), wr(dst)),
        OptOp::SubPiece { dst, src, .. } => (rd(src), wr(dst)),
        OptOp::LoadRam { dst, addr } | OptOp::LoadSpace { dst, addr, .. } => (rd(addr), wr(dst)),
        OptOp::LoadRamPair {
            addr,
            dst_lo,
            dst_hi,
        } => (rd(addr), wr(dst_lo) || wr(dst_hi)),
        OptOp::StoreRam { addr, val } | OptOp::StoreSpace { addr, val, .. } => {
            (rd(addr) || rd(val), false)
        }
        OptOp::StoreRamPair { addr, lo, hi } => (rd(addr) || rd(lo) || rd(hi), false),
        OptOp::StoreRamQuad { addr, words } => (rd(addr) || words.iter().copied().any(rd), false),
        OptOp::DivRem { dst, lhs, rhs, .. } | OptOp::UMulHi { dst, lhs, rhs } => {
            (rd(lhs) || rd(rhs), wr(dst))
        }
        OptOp::BranchInd { target } => (rd(target), false),
        OptOp::ArmBranchInd { target, tmode, .. } => (rd(target) || rd(tmode), false),
        _ => (true, true),
    }
}

#[cfg(all(
    feature = "cit-runtime",
    not(target_family = "wasm"),
    any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift")
))]
pub(crate) fn update_expr4(
    exprs: &mut Vec<(
        crate::pcode_opt::OptOperand,
        (crate::pcode_opt::OptOperand, i64),
    )>,
    op: crate::pcode_opt::OptOp,
) {
    use crate::pcode_opt::{OptOp, OptOperand};
    use gndli_sleigh::PcodeOp;
    let lookup = |es: &[(OptOperand, (OptOperand, i64))], x: OptOperand| {
        es.iter()
            .rev()
            .find(|&&(k, _)| k == x)
            .map_or((x, 0), |&(_, e)| e)
    };
    match op {
        OptOp::Alu {
            op: opcode,
            dst,
            lhs,
            rhs,
        } => {
            let computed = if dst.size() == 4 {
                match (opcode, lhs, rhs) {
                    (PcodeOp::Copy, src, None) if src.size() == 4 => Some(lookup(exprs, src)),
                    (PcodeOp::IntAdd, src, Some(OptOperand::Const { value, size: 4 }))
                    | (PcodeOp::IntAdd, OptOperand::Const { value, size: 4 }, Some(src))
                        if src.size() == 4 =>
                    {
                        let (b, o) = lookup(exprs, src);
                        o.checked_add(i64::from(value as u32 as i32))
                            .map(|no| (b, no))
                    }
                    (PcodeOp::IntSub, src, Some(OptOperand::Const { value, size: 4 }))
                        if src.size() == 4 =>
                    {
                        let (b, o) = lookup(exprs, src);
                        o.checked_sub(i64::from(value as u32 as i32))
                            .map(|no| (b, no))
                    }
                    _ => None,
                }
            } else {
                None
            };
            exprs.retain(|&(k, (b, _))| {
                !opt_op_overlaps_dest(k, dst) && !opt_op_overlaps_dest(b, dst)
            });
            if let Some(e) = computed
                && !opt_op_overlaps_dest(e.0, dst)
            {
                exprs.push((dst.as_operand(), e));
            }
        }
        OptOp::SubPiece { dst, .. }
        | OptOp::LoadRam { dst, .. }
        | OptOp::LoadSpace { dst, .. }
        | OptOp::DivRem { dst, .. }
        | OptOp::UMulHi { dst, .. } => {
            exprs.retain(|&(k, (b, _))| {
                !opt_op_overlaps_dest(k, dst) && !opt_op_overlaps_dest(b, dst)
            });
        }
        OptOp::LoadRamPair { dst_lo, dst_hi, .. } => {
            for d in [dst_lo, dst_hi] {
                exprs.retain(|&(k, (b, _))| {
                    !opt_op_overlaps_dest(k, d) && !opt_op_overlaps_dest(b, d)
                });
            }
        }
        OptOp::StoreRam { .. }
        | OptOp::StoreRamPair { .. }
        | OptOp::StoreRamQuad { .. }
        | OptOp::StoreRamSpan { .. }
        | OptOp::StoreSpace { .. }
        | OptOp::ZeroCacheLine { .. }
        | OptOp::BranchInd { .. }
        | OptOp::ArmBranchInd { .. } => {}
        _ => exprs.clear(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn even_byte_narrow_bumps_min_regs_for_trailing_padding_byte() {
        for (lanes, s0, init_min, expect_min) in [(4u32, 8u32, 15usize, 16usize), (8, 8, 23, 24)] {
            let mut ops: Vec<OptOp> = (0..lanes)
                .map(|i| {
                    alu1(
                        PcodeOp::Copy,
                        OptDest::Reg { offset: i, size: 1 },
                        OptOperand::Reg {
                            offset: s0 + i * 2,
                            size: 1,
                        },
                    )
                })
                .collect();
            let mut uniq_end = 0usize;
            let mut min_regs = init_min;
            assert!(coalesce_swar_and_postinc(
                &mut ops,
                u64::MAX,
                false,
                true,
                &mut uniq_end,
                &mut min_regs,
            ));
            assert_eq!(min_regs, expect_min);
        }
    }
}
