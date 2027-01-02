// SPDX-License-Identifier: MIT OR Apache-2.0
//! SWAR `packuswb` (`i16 -> u8` unsigned-saturating narrow) coalescing and zero-allocation
//! straight-line `Unique` sub-slice SSA forwarding, split from `swar_coalesce.rs` to keep every
//! source module strictly under `1,200` LOC.

use gndli_sleigh::PcodeOp;

use crate::pcode_opt::{OptDest, OptOp, OptOperand};

use super::simd_callother::{alloc_u, alloc_u64, alu1, alu2};
use super::swar_coalesce::{
    BYTE_ALL_ONES, DWORD_BYTES, EVEN_BYTE_MASK, QWORD_BYTES, c32, c64, emit_pack_even_bytes_u32,
    ranges_disjoint, reg_in_bounds, unique_read_after,
};

const WORD_SIGN_MASK: u64 = 0x8000_8000_8000_8000;
const WORD_HI7_MASK: u64 = 0x7f00_7f00_7f00_7f00;
const WORD_ALL_ONES: u64 = 0xffff;
const PACKUSWB_LANE_OPS: usize = 9;
const PACKUSWB_GROUP_LANES: usize = 4;
const INLINE_ACTIVE_UNIQUES: usize = 16;

const PACKUSWB_LANE_TEMPS: usize = 7;

#[derive(Clone, Copy)]
struct PackuswbLane {
    src_off: u32,
    dst_off: u32,
    temps: [u32; PACKUSWB_LANE_TEMPS],
}

#[derive(Clone, Copy)]
struct PackuswbGroup {
    src_off: u32,
    dst_off: u32,
}

#[derive(Clone, Copy, Default)]
struct UniqueSpan {
    offset: u32,
    size: u8,
}

/// Matches a single 9-op SLEIGH `packuswb` lane clamping `Unique[src_off]:2` (`i16`) to `0..=255`
/// and storing the byte to `Reg[dst_off]:1`.
fn match_packuswb_lane(s: &[OptOp]) -> Option<PackuswbLane> {
    if s.len() < PACKUSWB_LANE_OPS {
        return None;
    }
    let is_c2 = |o: OptOperand, v: u64| matches!(o, OptOperand::Const { value, size: 2 } if (value & WORD_ALL_ONES) == v);
    let is_c1 = |o: OptOperand, v: u64| matches!(o, OptOperand::Const { value, size: 1 } if (value & BYTE_ALL_ONES) == v);
    let u1 = |off: u32| OptOperand::Unique {
        offset: off,
        size: 1,
    };
    // 0: u_gt = (255:2 s< src:2)
    let OptOp::Alu {
        op: PcodeOp::IntSLess,
        dst: OptDest::Unique {
            offset: u_gt,
            size: 1,
        },
        lhs: l0,
        rhs: Some(OptOperand::Unique {
            offset: src_off,
            size: 2,
        }),
    } = s[0]
    else {
        return None;
    };
    if !is_c2(l0, BYTE_ALL_ONES) {
        return None;
    }
    let src_op = OptOperand::Unique {
        offset: src_off,
        size: 2,
    };
    // 1: u_acc = u_gt * 255:1
    let OptOp::Alu {
        op: PcodeOp::IntMult,
        dst: OptDest::Unique {
            offset: u_acc,
            size: 1,
        },
        lhs: l1,
        rhs: Some(r1),
    } = s[1]
    else {
        return None;
    };
    if l1 != u1(u_gt) || !is_c1(r1, BYTE_ALL_ONES) {
        return None;
    }
    // 2: u_pos = (0:2 s< src:2)
    let OptOp::Alu {
        op: PcodeOp::IntSLess,
        dst: OptDest::Unique {
            offset: u_pos,
            size: 1,
        },
        lhs: l2,
        rhs: Some(r2),
    } = s[2]
    else {
        return None;
    };
    if !is_c2(l2, 0) || r2 != src_op {
        return None;
    }
    // 3: u_le = (src:2 s<= 255:2)
    let OptOp::Alu {
        op: PcodeOp::IntSLessEqual,
        dst: OptDest::Unique {
            offset: u_le,
            size: 1,
        },
        lhs: l3,
        rhs: Some(r3),
    } = s[3]
    else {
        return None;
    };
    if l3 != src_op || !is_c2(r3, BYTE_ALL_ONES) {
        return None;
    }
    // 4: u_in = u_pos * u_le
    let OptOp::Alu {
        op: PcodeOp::IntMult,
        dst: OptDest::Unique {
            offset: u_in,
            size: 1,
        },
        lhs: l4,
        rhs: Some(r4),
    } = s[4]
    else {
        return None;
    };
    if l4 != u1(u_pos) || r4 != u1(u_le) {
        return None;
    }
    // 5: u_lo = SubPiece(src:2, 0)
    let OptOp::SubPiece {
        dst: OptDest::Unique {
            offset: u_lo,
            size: 1,
        },
        src: sp_src,
        byte_offset: 0,
    } = s[5]
    else {
        return None;
    };
    if sp_src != src_op {
        return None;
    }
    // 6: u_mid = u_in * u_lo
    let OptOp::Alu {
        op: PcodeOp::IntMult,
        dst: OptDest::Unique {
            offset: u_mid,
            size: 1,
        },
        lhs: l6,
        rhs: Some(r6),
    } = s[6]
    else {
        return None;
    };
    if l6 != u1(u_in) || r6 != u1(u_lo) {
        return None;
    }
    // 7: u_acc = u_acc + u_mid
    let OptOp::Alu {
        op: PcodeOp::IntAdd,
        dst: OptDest::Unique {
            offset: u_acc2,
            size: 1,
        },
        lhs: l7,
        rhs: Some(r7),
    } = s[7]
    else {
        return None;
    };
    if u_acc2 != u_acc || l7 != u1(u_acc) || r7 != u1(u_mid) {
        return None;
    }
    // 8: Reg[dst_off]:1 = Copy(u_acc)
    let OptOp::Alu {
        op: PcodeOp::Copy,
        dst: OptDest::Reg {
            offset: dst_off,
            size: 1,
        },
        lhs: l8,
        rhs: None,
    } = s[8]
    else {
        return None;
    };
    if l8 != u1(u_acc) {
        return None;
    }
    // Ensure intermediate temps cannot alias `src_off..src_off+2` or clobber `u_acc` early.
    let temps = [u_gt, u_acc, u_pos, u_le, u_in, u_lo, u_mid];
    if temps.iter().any(|&t| !ranges_disjoint(t, 1, src_off, 2))
        || [u_pos, u_le, u_in, u_lo, u_mid].contains(&u_acc)
        || u_le == u_pos
        || u_lo == u_in
    {
        return None;
    }
    Some(PackuswbLane {
        src_off,
        dst_off,
        temps,
    })
}

fn emit_packuswb_qword(
    seq: &mut Vec<OptOp>,
    src_q: OptOperand,
    uniq_end: &mut usize,
) -> Option<OptOperand> {
    let (
        Ok(s),
        Ok(sb),
        Ok(nm),
        Ok(inv),
        Ok(pos),
        Ok(hi),
        Ok(hsum),
        Ok(ovb),
        Ok(ovs),
        Ok(ovm),
        Ok(orv),
        Ok(sat),
    ) = (
        alloc_u64(uniq_end),
        alloc_u64(uniq_end),
        alloc_u64(uniq_end),
        alloc_u64(uniq_end),
        alloc_u64(uniq_end),
        alloc_u64(uniq_end),
        alloc_u64(uniq_end),
        alloc_u64(uniq_end),
        alloc_u64(uniq_end),
        alloc_u64(uniq_end),
        alloc_u64(uniq_end),
        alloc_u64(uniq_end),
    )
    else {
        return None;
    };
    seq.extend([
        alu2(PcodeOp::IntAnd, s, src_q, c64(WORD_SIGN_MASK)),
        alu2(PcodeOp::IntRight, sb, s.as_operand(), c32(15)),
        alu2(PcodeOp::IntMult, nm, sb.as_operand(), c64(WORD_ALL_ONES)),
        alu1(PcodeOp::IntNegate, inv, nm.as_operand()),
        alu2(PcodeOp::IntAnd, pos, src_q, inv.as_operand()),
        alu2(PcodeOp::IntAnd, hi, pos.as_operand(), c64(WORD_HI7_MASK)),
        alu2(PcodeOp::IntAdd, hsum, hi.as_operand(), c64(WORD_HI7_MASK)),
        alu2(PcodeOp::IntAnd, ovb, hsum.as_operand(), c64(WORD_SIGN_MASK)),
        alu2(PcodeOp::IntRight, ovs, ovb.as_operand(), c32(15)),
        alu2(PcodeOp::IntMult, ovm, ovs.as_operand(), c64(BYTE_ALL_ONES)),
        alu2(PcodeOp::IntOr, orv, pos.as_operand(), ovm.as_operand()),
        alu2(PcodeOp::IntAnd, sat, orv.as_operand(), c64(EVEN_BYTE_MASK)),
    ]);
    emit_pack_even_bytes_u32(seq, sat.as_operand(), true, uniq_end)
}

fn match_packuswb_group(ops: &[OptOp], start: usize) -> Option<PackuswbGroup> {
    let span = PACKUSWB_GROUP_LANES * PACKUSWB_LANE_OPS;
    if start + span > ops.len() {
        return None;
    }
    let first = match_packuswb_lane(&ops[start..])?;
    let (s0, d0) = (first.src_off, first.dst_off);
    if !s0.is_multiple_of(QWORD_BYTES)
        || !d0.is_multiple_of(DWORD_BYTES)
        || !reg_in_bounds(d0, DWORD_BYTES)
        || s0.checked_add(QWORD_BYTES).is_none()
    {
        return None;
    }
    for lane in 1..PACKUSWB_GROUP_LANES {
        let cur = match_packuswb_lane(&ops[start + lane * PACKUSWB_LANE_OPS..])?;
        if cur.src_off != s0 + (lane as u32) * 2 || cur.dst_off != d0 + (lane as u32) {
            return None;
        }
    }
    Some(PackuswbGroup {
        src_off: s0,
        dst_off: d0,
    })
}

/// Coalesces runs of 8 (or 4) consecutive 9-op SLEIGH `packuswb` lanes into 64-bit SWAR clamping
/// and packing (only when the entire trailing run of lanes leaves its scratch `unique`s dead).
pub(super) fn coalesce_swar_packuswb(ops: &mut Vec<OptOp>, uniq_end: &mut usize) -> bool {
    let group_ops = PACKUSWB_GROUP_LANES * PACKUSWB_LANE_OPS;
    if ops.len() < group_ops {
        return false;
    }
    let mut out: Option<Vec<OptOp>> = None;
    let mut i = 0usize;
    while i < ops.len() {
        if let Some(g0) = match_packuswb_group(ops, i) {
            // Collect all immediately adjacent 4-lane groups so reused scratch `unique`s are
            // checked for liveness strictly after the whole `packuswb` run and for disjointness
            // against every group's 8-byte source `unique` span.
            let mut groups = vec![g0];
            let mut end = i + group_ops;
            while let Some(g) = match_packuswb_group(ops, end) {
                groups.push(g);
                end += group_ops;
            }
            let mut unsafe_alias_or_live = false;
            for pos in (i..end).step_by(PACKUSWB_LANE_OPS) {
                if let Some(lane) = match_packuswb_lane(&ops[pos..]) {
                    let aliases_src = lane.temps.iter().any(|&t| {
                        groups
                            .iter()
                            .any(|g| !ranges_disjoint(t, 1, g.src_off, QWORD_BYTES))
                    });
                    let live_after = end < ops.len()
                        && lane
                            .temps
                            .iter()
                            .any(|&t| unique_read_after(ops, end, t, 1));
                    if aliases_src || live_after {
                        unsafe_alias_or_live = true;
                        break;
                    }
                }
            }
            if !unsafe_alias_or_live {
                let mut seq = Vec::with_capacity(groups.len() * 20);
                let mut ok = true;
                let mut gi = 0usize;
                while gi < groups.len() {
                    let (sa, da) = (groups[gi].src_off, groups[gi].dst_off);
                    let Some(pa) = emit_packuswb_qword(
                        &mut seq,
                        OptOperand::Unique {
                            offset: sa,
                            size: 8,
                        },
                        uniq_end,
                    ) else {
                        ok = false;
                        break;
                    };
                    if gi + 1 < groups.len()
                        && da.is_multiple_of(QWORD_BYTES)
                        && groups[gi + 1].dst_off == da + DWORD_BYTES
                    {
                        let sb = groups[gi + 1].src_off;
                        let Some(pb) = emit_packuswb_qword(
                            &mut seq,
                            OptOperand::Unique {
                                offset: sb,
                                size: 8,
                            },
                            uniq_end,
                        ) else {
                            ok = false;
                            break;
                        };
                        let Ok(hi_sh) = alloc_u64(uniq_end) else {
                            ok = false;
                            break;
                        };
                        seq.push(alu2(PcodeOp::IntLeft, hi_sh, pb, c32(32)));
                        seq.push(alu2(
                            PcodeOp::IntOr,
                            OptDest::Reg {
                                offset: da,
                                size: 8,
                            },
                            pa,
                            hi_sh.as_operand(),
                        ));
                        gi += 2;
                    } else {
                        seq.push(OptOp::SubPiece {
                            dst: OptDest::Reg {
                                offset: da,
                                size: 4,
                            },
                            src: pa,
                            byte_offset: 0,
                        });
                        gi += 1;
                    }
                }
                if ok {
                    let buf = out.get_or_insert_with(|| ops[..i].to_vec());
                    buf.extend(seq);
                    i = end;
                    continue;
                }
            }
        }
        if let Some(buf) = &mut out {
            buf.push(ops[i]);
        }
        i += 1;
    }
    if let Some(buf) = out {
        *ops = buf;
        true
    } else {
        false
    }
}

/// Rewrites straight-line reads of a narrow `Unique` slice strictly contained inside the most
/// recent intact wider `Unique` write into explicit `SubPiece` ops into a fresh disjoint `Unique`
/// slot.
///
/// Eliminates `unique_ptr` store-to-load memory round-trips on instructions such as RISC-V
/// `addiw`/`*w` (which write `u:8` and immediately read `u:4`) and 128-bit slice consumers,
/// allowing backends to promote both slots to pure SSA registers.
pub(crate) fn forward_unique_subslices(
    ops: &mut Vec<OptOp>,
    has_intra_branch: bool,
    uniq_end: &mut usize,
) {
    if has_intra_branch
        || ops.len() < 2
        || ops
            .iter()
            .any(|op| matches!(op, OptOp::StoreRamSpan { .. }))
    {
        return;
    }
    // Fast reject: sub-slice forwarding can only trigger if at least one `Unique` write has
    // width >= 2 bytes and another op reads a `Unique` of width < 8 bytes.
    let mut has_wide_write = false;
    let mut has_narrow_read = false;
    for &op in ops.iter() {
        let mut chk_d = |d: OptDest| {
            if let OptDest::Unique { size, .. } = d
                && size >= 2
            {
                has_wide_write = true;
            }
        };
        let mut chk_r = |o: OptOperand| {
            if let OptOperand::Unique { size, .. } = o
                && size < 8
            {
                has_narrow_read = true;
            }
        };
        match op {
            OptOp::Alu { dst, lhs, rhs, .. } | OptOp::Float { dst, lhs, rhs, .. } => {
                chk_d(dst);
                chk_r(lhs);
                if let Some(r) = rhs {
                    chk_r(r);
                }
            }
            OptOp::FloatExt { dst, a, b, c, .. } => {
                chk_d(dst);
                chk_r(a);
                if let Some(bv) = b {
                    chk_r(bv);
                }
                if let Some(cv) = c {
                    chk_r(cv);
                }
            }
            OptOp::VecFloat { .. } => {}
            OptOp::VecInt { dst, scalar, .. } => {
                if let crate::pcode_opt::VecIntDest::Scalar(d) = dst {
                    chk_d(d);
                }
                if let Some(s) = scalar {
                    chk_r(s);
                }
            }
            OptOp::VecMem { addr, .. } => chk_r(addr),
            OptOp::SubPiece { dst, src, .. } => {
                chk_d(dst);
                chk_r(src);
            }
            OptOp::LoadRam { dst, addr } | OptOp::LoadSpace { dst, addr, .. } => {
                chk_d(dst);
                chk_r(addr);
            }
            OptOp::LoadRamPair {
                addr,
                dst_lo,
                dst_hi,
            } => {
                chk_d(dst_lo);
                chk_d(dst_hi);
                chk_r(addr);
            }
            OptOp::StoreRam { addr, val } | OptOp::StoreSpace { addr, val, .. } => {
                chk_r(addr);
                chk_r(val);
            }
            OptOp::StoreRamPair { addr, lo, hi } => {
                chk_r(addr);
                chk_r(lo);
                chk_r(hi);
            }
            OptOp::StoreRamQuad { addr, words } => {
                chk_r(addr);
                for w in words {
                    chk_r(w);
                }
            }
            OptOp::ZeroCacheLine { addr } | OptOp::StoreRamSpan { addr, .. } => chk_r(addr),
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
                chk_d(dst_q);
                chk_d(dst_r);
                chk_r(lo);
                chk_r(hi);
                chk_r(div);
            }
            OptOp::DivRem { dst, lhs, rhs, .. } | OptOp::UMulHi { dst, lhs, rhs } => {
                chk_d(dst);
                chk_r(lhs);
                chk_r(rhs);
            }
            OptOp::BailIfNonZero { cond } | OptOp::CBranch { cond, .. } => chk_r(cond),
            OptOp::BranchInd { target } => chk_r(target),
            OptOp::ArmBranchInd { target, tmode, .. } => {
                chk_r(target);
                chk_r(tmode);
            }
            OptOp::CsrAccess { dst, val, .. } | OptOp::FastSysreg { dst, val, .. } => {
                if let Some(d) = dst {
                    chk_d(d);
                }
                if let Some(v) = val {
                    chk_r(v);
                }
            }
            OptOp::RvvOp { scalar, .. } => {
                if let Some(s) = scalar {
                    chk_r(s);
                }
            }
            OptOp::AvxGather { base_addr, .. } => chk_r(base_addr),
            OptOp::Branch { .. } | OptOp::CallOtherInline { .. } => {}
        }
        if has_wide_write && has_narrow_read {
            break;
        }
    }
    if !(has_wide_write && has_narrow_read) {
        return;
    }
    let mut active = ActiveUniques::default();
    let mut out: Option<Vec<OptOp>> = None;
    let rewrite_in = |operand: &mut OptOperand,
                      active: &ActiveUniques,
                      prefix: &mut Vec<OptOp>,
                      uend: &mut usize| {
        let OptOperand::Unique {
            offset: ro,
            size: rs,
        } = *operand
        else {
            return;
        };
        let Some(cover) = active.find_cover(ro, rs) else {
            return;
        };
        let (wo, ws) = (cover.offset, cover.size);
        let Ok(fresh) = alloc_u(uend, rs) else {
            return;
        };
        prefix.push(OptOp::SubPiece {
            dst: fresh,
            src: OptOperand::Unique {
                offset: wo,
                size: ws,
            },
            byte_offset: (ro - wo) as u8,
        });
        *operand = fresh.as_operand();
    };
    let record_write = |active: &mut ActiveUniques, dst: OptDest| {
        if let OptDest::Unique {
            offset: wo,
            size: ws,
        } = dst
        {
            active.record(wo, ws);
        }
    };

    let mut prefix: Vec<OptOp> = Vec::new();
    for (idx, &orig) in ops.iter().enumerate() {
        prefix.clear();
        let mut op = orig;
        let mut direct_rewritten = false;
        if let OptOp::Alu {
            op: PcodeOp::Copy,
            dst,
            lhs:
                OptOperand::Unique {
                    offset: ro,
                    size: rs,
                },
            rhs: None,
        } = op
            && dst.size() == rs
            && let Some(UniqueSpan {
                offset: wo,
                size: ws,
            }) = active.find_cover(ro, rs)
        {
            op = OptOp::SubPiece {
                dst,
                src: OptOperand::Unique {
                    offset: wo,
                    size: ws,
                },
                byte_offset: (ro - wo) as u8,
            };
            direct_rewritten = true;
        } else {
            match &mut op {
                OptOp::Alu { lhs, rhs, .. } | OptOp::Float { lhs, rhs, .. } => {
                    rewrite_in(lhs, &active, &mut prefix, uniq_end);
                    if let Some(r) = rhs.as_mut() {
                        rewrite_in(r, &active, &mut prefix, uniq_end);
                    }
                }
                OptOp::FloatExt { a, b, c, .. } => {
                    rewrite_in(a, &active, &mut prefix, uniq_end);
                    if let Some(bv) = b.as_mut() {
                        rewrite_in(bv, &active, &mut prefix, uniq_end);
                    }
                    if let Some(cv) = c.as_mut() {
                        rewrite_in(cv, &active, &mut prefix, uniq_end);
                    }
                }
                OptOp::VecFloat { .. } => {}
                OptOp::VecInt { scalar, .. } => {
                    if let Some(s) = scalar.as_mut() {
                        rewrite_in(s, &active, &mut prefix, uniq_end);
                    }
                }
                OptOp::VecMem { addr, .. } => rewrite_in(addr, &active, &mut prefix, uniq_end),
                OptOp::SubPiece { src, .. } => rewrite_in(src, &active, &mut prefix, uniq_end),
                OptOp::LoadRam { addr, .. }
                | OptOp::LoadSpace { addr, .. }
                | OptOp::LoadRamPair { addr, .. }
                | OptOp::ZeroCacheLine { addr }
                | OptOp::StoreRamSpan { addr, .. } => {
                    rewrite_in(addr, &active, &mut prefix, uniq_end);
                }
                OptOp::StoreRam { addr, val } | OptOp::StoreSpace { addr, val, .. } => {
                    rewrite_in(addr, &active, &mut prefix, uniq_end);
                    rewrite_in(val, &active, &mut prefix, uniq_end);
                }
                OptOp::StoreRamPair { addr, lo, hi } => {
                    rewrite_in(addr, &active, &mut prefix, uniq_end);
                    rewrite_in(lo, &active, &mut prefix, uniq_end);
                    rewrite_in(hi, &active, &mut prefix, uniq_end);
                }
                OptOp::StoreRamQuad { addr, words } => {
                    rewrite_in(addr, &active, &mut prefix, uniq_end);
                    for w in words {
                        rewrite_in(w, &active, &mut prefix, uniq_end);
                    }
                }
                OptOp::UDiv128 { lo, hi, div, .. } | OptOp::SDiv128 { lo, hi, div, .. } => {
                    rewrite_in(lo, &active, &mut prefix, uniq_end);
                    rewrite_in(hi, &active, &mut prefix, uniq_end);
                    rewrite_in(div, &active, &mut prefix, uniq_end);
                }
                OptOp::BailIfNonZero { cond } | OptOp::CBranch { cond, .. } => {
                    rewrite_in(cond, &active, &mut prefix, uniq_end);
                }
                OptOp::DivRem { lhs, rhs, .. } | OptOp::UMulHi { lhs, rhs, .. } => {
                    rewrite_in(lhs, &active, &mut prefix, uniq_end);
                    rewrite_in(rhs, &active, &mut prefix, uniq_end);
                }
                OptOp::BranchInd { target } => rewrite_in(target, &active, &mut prefix, uniq_end),
                OptOp::ArmBranchInd { target, tmode, .. } => {
                    rewrite_in(target, &active, &mut prefix, uniq_end);
                    rewrite_in(tmode, &active, &mut prefix, uniq_end);
                }
                OptOp::CsrAccess { val, .. } | OptOp::FastSysreg { val, .. } => {
                    if let Some(v) = val.as_mut() {
                        rewrite_in(v, &active, &mut prefix, uniq_end);
                    }
                }
                OptOp::RvvOp { scalar, .. } => {
                    if let Some(s) = scalar.as_mut() {
                        rewrite_in(s, &active, &mut prefix, uniq_end);
                    }
                }
                OptOp::AvxGather { base_addr, .. } => {
                    rewrite_in(base_addr, &active, &mut prefix, uniq_end);
                }
                OptOp::Branch { .. } | OptOp::CallOtherInline { .. } => {}
            }
        }
        match op {
            OptOp::Alu { dst, .. }
            | OptOp::SubPiece { dst, .. }
            | OptOp::LoadRam { dst, .. }
            | OptOp::LoadSpace { dst, .. }
            | OptOp::DivRem { dst, .. }
            | OptOp::UMulHi { dst, .. }
            | OptOp::Float { dst, .. }
            | OptOp::FloatExt { dst, .. } => record_write(&mut active, dst),
            OptOp::CsrAccess { dst: Some(dst), .. } | OptOp::FastSysreg { dst: Some(dst), .. } => {
                record_write(&mut active, dst)
            }
            OptOp::VecFloat {
                dst: crate::pcode_opt::VecLoc::Unique(off),
                ..
            }
            | OptOp::VecInt {
                dst: crate::pcode_opt::VecIntDest::Vec(crate::pcode_opt::VecLoc::Unique(off)),
                ..
            } => {
                record_write(
                    &mut active,
                    OptDest::Unique {
                        offset: off,
                        size: 8,
                    },
                );
                record_write(
                    &mut active,
                    OptDest::Unique {
                        offset: off + 8,
                        size: 8,
                    },
                );
            }
            OptOp::VecInt {
                dst: crate::pcode_opt::VecIntDest::Scalar(d),
                ..
            } => record_write(&mut active, d),
            OptOp::VecMem {
                is_store: false,
                lo,
                hi,
                ..
            } => {
                for loc in [Some(lo), hi].into_iter().flatten() {
                    if let crate::pcode_opt::VecLoc::Unique(off) = loc {
                        record_write(
                            &mut active,
                            OptDest::Unique {
                                offset: off,
                                size: 8,
                            },
                        );
                        record_write(
                            &mut active,
                            OptDest::Unique {
                                offset: off + 8,
                                size: 8,
                            },
                        );
                    }
                }
            }
            OptOp::LoadRamPair { dst_lo, dst_hi, .. } => {
                record_write(&mut active, dst_lo);
                record_write(&mut active, dst_hi);
            }
            OptOp::UDiv128 { dst_q, dst_r, .. } | OptOp::SDiv128 { dst_q, dst_r, .. } => {
                record_write(&mut active, dst_q);
                record_write(&mut active, dst_r);
            }
            _ => {}
        }
        if !prefix.is_empty() || direct_rewritten {
            let buf = out.get_or_insert_with(|| ops[..idx].to_vec());
            buf.extend_from_slice(&prefix);
            buf.push(op);
        } else if let Some(buf) = &mut out {
            buf.push(op);
        }
    }
    if let Some(buf) = out {
        *ops = buf;
    }
}

#[derive(Default)]
struct ActiveUniques {
    inline: [UniqueSpan; INLINE_ACTIVE_UNIQUES],
    len: usize,
    spill: Vec<UniqueSpan>,
}

impl ActiveUniques {
    #[inline]
    fn as_slice(&self) -> &[UniqueSpan] {
        if !self.spill.is_empty() {
            &self.spill
        } else {
            &self.inline[..self.len]
        }
    }

    #[inline]
    fn find_cover(&self, ro: u32, rs: u8) -> Option<UniqueSpan> {
        if rs >= 8 {
            return None;
        }
        let re = ro.saturating_add(u32::from(rs));
        self.as_slice().iter().copied().find(|s| {
            s.size > rs && ro >= s.offset && re <= s.offset.saturating_add(u32::from(s.size))
        })
    }

    #[inline]
    fn record(&mut self, wo: u32, ws: u8) {
        let wlen = u32::from(ws);
        let span = UniqueSpan {
            offset: wo,
            size: ws,
        };
        if !self.spill.is_empty() {
            self.spill
                .retain(|s| ranges_disjoint(s.offset, u32::from(s.size), wo, wlen));
            if ws >= 2 {
                self.spill.push(span);
            }
            return;
        }
        let mut i = 0usize;
        while i < self.len {
            let s = self.inline[i];
            if ranges_disjoint(s.offset, u32::from(s.size), wo, wlen) {
                i += 1;
            } else {
                self.len -= 1;
                self.inline[i] = self.inline[self.len];
            }
        }
        if ws < 2 {
            return;
        }
        if self.len < INLINE_ACTIVE_UNIQUES {
            self.inline[self.len] = span;
            self.len += 1;
        } else {
            self.spill.reserve(self.len + 4);
            self.spill.extend_from_slice(&self.inline[..self.len]);
            self.spill.push(span);
            self.len = 0;
        }
    }
}
