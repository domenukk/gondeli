//! Adjacent scalar `StoreRam` and `LoadRam` pair coalescing for 64-bit little-endian guests.

use gndli_sleigh::PcodeOp;

use crate::pcode_opt::{OptDest, OptOp, OptOperand};

#[derive(Clone, Copy, PartialEq, Eq)]
struct AddrExpr {
    base: Option<OptOperand>,
    disp: u64,
}

#[derive(Clone, Copy)]
struct PendingStorePair {
    idx: usize,
    addr_op: OptOperand,
    addr_expr: AddrExpr,
    val_op: OptOperand,
    size: u8,
}

#[derive(Clone, Copy)]
struct PendingLoadPair {
    idx: usize,
    dst: OptDest,
    addr_op: OptOperand,
    addr_expr: AddrExpr,
    size: u8,
}

enum PairRewrite {
    Store {
        first_idx: usize,
        second_idx: usize,
        addr: OptOperand,
        lo_val: OptOperand,
        hi_val: OptOperand,
        pair_unique: u32,
        pair_size: u8,
    },
    StorePair {
        first_idx: usize,
        second_idx: usize,
        addr: OptOperand,
        lo_val: OptOperand,
        hi_val: OptOperand,
    },
    StoreQuad {
        first_idx: usize,
        second_idx: usize,
        addr: OptOperand,
        words: [OptOperand; 4],
    },
    Load {
        first_idx: usize,
        second_idx: usize,
        addr: OptOperand,
        lo_dst: OptDest,
        hi_dst: OptDest,
        pair_unique: u32,
        half_size: u8,
    },
}

fn opt_operand_overlaps_dest(op: OptOperand, dst: OptDest) -> bool {
    match (op, dst) {
        (
            OptOperand::Reg {
                offset: o1,
                size: s1,
            },
            OptDest::Reg {
                offset: o2,
                size: s2,
            },
        )
        | (
            OptOperand::Unique {
                offset: o1,
                size: s1,
            },
            OptDest::Unique {
                offset: o2,
                size: s2,
            },
        ) => {
            let e1 = o1.saturating_add(u32::from(s1));
            let e2 = o2.saturating_add(u32::from(s2));
            o1 < e2 && o2 < e1
        }
        _ => false,
    }
}

fn opt_dests_overlap(a: OptDest, b: OptDest) -> bool {
    opt_operand_overlaps_dest(a.as_operand(), b)
}

fn lookup_addr_expr(exprs: &[(OptOperand, AddrExpr)], op: OptOperand) -> AddrExpr {
    match op {
        OptOperand::Const { value, .. } => AddrExpr {
            base: None,
            disp: value,
        },
        other => exprs.iter().find(|(k, _)| *k == other).map_or(
            AddrExpr {
                base: Some(other),
                disp: 0,
            },
            |(_, e)| *e,
        ),
    }
}

fn is_adjacent_above(lo: AddrExpr, hi: AddrExpr, size: u8) -> bool {
    if lo.base != hi.base {
        return false;
    }
    let delta = u64::from(size);
    match lo.base {
        None => lo.disp.checked_add(delta) == Some(hi.disp),
        Some(_) => lo.disp.wrapping_add(delta) == hi.disp,
    }
}

fn alloc_packed_unique(uniq_end: &mut usize) -> Option<u32> {
    let aligned = uniq_end.checked_add(7).map(|v| v & !7)?;
    let off = u32::try_from(aligned).ok()?; // HYGIENE: bounds-checked unique scratch offset
    if off > (i32::MAX as u32) - 8 {
        return None;
    }
    *uniq_end = aligned.checked_add(8)?;
    Some(off)
}

fn invalidate_pending_on_dst(
    pending_store: &mut Option<PendingStorePair>,
    pending_load: &mut Option<PendingLoadPair>,
    dst: OptDest,
) {
    if let Some(ps) = pending_store {
        if opt_operand_overlaps_dest(ps.addr_op, dst) || opt_operand_overlaps_dest(ps.val_op, dst) {
            *pending_store = None;
        } else if ps
            .addr_expr
            .base
            .is_some_and(|b| opt_operand_overlaps_dest(b, dst))
        {
            ps.addr_expr = AddrExpr {
                base: Some(ps.addr_op),
                disp: 0,
            };
        }
    }
    if let Some(pl) = pending_load
        && pl
            .addr_expr
            .base
            .is_some_and(|b| opt_operand_overlaps_dest(b, dst))
    {
        if opt_operand_overlaps_dest(pl.addr_op, dst) {
            *pending_load = None;
        } else {
            pl.addr_expr = AddrExpr {
                base: Some(pl.addr_op),
                disp: 0,
            };
        }
    }
}

fn is_pair_half_size(size: u8) -> bool {
    matches!(size, 1 | 2 | 4)
}

/// Appends branchless `OF` fixup matching `gndli-emu`'s `X86ShiftOfFixup` for dynamic x86 `SHR`
/// (`cnt == 0` restores pre-shift `OF`, `cnt == 1` writes original MSB of `op1`, `cnt >= 2` keeps
/// the SLEIGH-computed `OF`).
pub(crate) fn apply_dynamic_shr_of_fixup(
    ops: &mut Vec<OptOp>,
    rshr_idx: usize,
    op1: OptOperand,
    cnt_op: OptOperand,
    of_off: u32,
    uniq_end: &mut usize,
    min_regs: &mut usize,
) -> Result<(), &'static str> {
    let mut alloc = |sz: u8| -> Result<OptDest, &'static str> {
        let off = alloc_packed_unique(uniq_end).ok_or("x86 shift fixup unique overflow")?;
        Ok(OptDest::Unique {
            offset: off,
            size: sz,
        })
    };
    let prev_of = alloc(1)?;
    let op1_s = alloc(1)?;
    let cnt_s = alloc(cnt_op.size())?;
    let is0 = alloc(1)?;
    let is1 = alloc(1)?;
    let is01 = alloc(1)?;
    let keep = alloc(1)?;
    let t0 = alloc(1)?;
    let t1 = alloc(1)?;
    let t2 = alloc(1)?;
    let t01 = alloc(1)?;
    *min_regs = (*min_regs).max((of_off as usize).saturating_add(1));
    let of_reg = OptOperand::Reg {
        offset: of_off,
        size: 1,
    };
    let of_dst = OptDest::Reg {
        offset: of_off,
        size: 1,
    };
    let csz = cnt_op.size();
    ops.insert(
        0,
        OptOp::Alu {
            op: PcodeOp::IntNotEqual,
            dst: prev_of,
            lhs: of_reg,
            rhs: Some(OptOperand::Const { value: 0, size: 1 }),
        },
    );
    ops.insert(
        rshr_idx + 1,
        OptOp::Alu {
            op: PcodeOp::IntSLess,
            dst: op1_s,
            lhs: op1,
            rhs: Some(OptOperand::Const {
                value: 0,
                size: op1.size(),
            }),
        },
    );
    ops.insert(
        rshr_idx + 2,
        OptOp::Alu {
            op: PcodeOp::Copy,
            dst: cnt_s,
            lhs: cnt_op,
            rhs: None,
        },
    );
    ops.extend([
        OptOp::Alu {
            op: PcodeOp::IntEqual,
            dst: is0,
            lhs: cnt_s.as_operand(),
            rhs: Some(OptOperand::Const {
                value: 0,
                size: csz,
            }),
        },
        OptOp::Alu {
            op: PcodeOp::IntEqual,
            dst: is1,
            lhs: cnt_s.as_operand(),
            rhs: Some(OptOperand::Const {
                value: 1,
                size: csz,
            }),
        },
        OptOp::Alu {
            op: PcodeOp::BoolOr,
            dst: is01,
            lhs: is0.as_operand(),
            rhs: Some(is1.as_operand()),
        },
        OptOp::Alu {
            op: PcodeOp::BoolNegate,
            dst: keep,
            lhs: is01.as_operand(),
            rhs: None,
        },
        OptOp::Alu {
            op: PcodeOp::IntAnd,
            dst: t0,
            lhs: is0.as_operand(),
            rhs: Some(prev_of.as_operand()),
        },
        OptOp::Alu {
            op: PcodeOp::IntAnd,
            dst: t1,
            lhs: is1.as_operand(),
            rhs: Some(op1_s.as_operand()),
        },
        OptOp::Alu {
            op: PcodeOp::IntAnd,
            dst: t2,
            lhs: keep.as_operand(),
            rhs: Some(of_reg),
        },
        OptOp::Alu {
            op: PcodeOp::IntOr,
            dst: t01,
            lhs: t0.as_operand(),
            rhs: Some(t1.as_operand()),
        },
        OptOp::Alu {
            op: PcodeOp::IntOr,
            dst: of_dst,
            lhs: t01.as_operand(),
            rhs: Some(t2.as_operand()),
        },
    ]);
    Ok(())
}

/// Straight-line intra-instruction indirect `LoadRam` CSE and `StoreRam -> LoadRam` forwarding
/// (e.g. x86 `ADD/SUB/AND/OR/XOR [mem], reg/imm`, where SLEIGH re-reads `[mem]` for `SF/ZF/PF`
/// after the store).
fn forward_same_inst_ram_ops(ops: &mut [OptOp]) -> bool {
    struct KnownSlot {
        addr: OptOperand,
        size: u8,
        val: OptOperand,
    }
    struct ReadAddr {
        addr: OptOperand,
        size: u8,
    }
    let mut known: Vec<KnownSlot> = Vec::new();
    // Track `(addr, size)` already loaded earlier in this instruction so `StoreRam -> LoadRam`
    // forwarding only fires on RMW sequences and never suppresses a `NoRead` fault or
    // `READ_WATCH` on a write-only page that has not been read yet.
    let mut read_addrs: Vec<ReadAddr> = Vec::new();
    let mut changed = false;
    let invalidate = |list: &mut Vec<KnownSlot>, reads: &mut Vec<ReadAddr>, dst: OptDest| {
        list.retain(|s| {
            !opt_operand_overlaps_dest(s.addr, dst) && !opt_operand_overlaps_dest(s.val, dst)
        });
        reads.retain(|r| !opt_operand_overlaps_dest(r.addr, dst));
    };
    for op in ops.iter_mut() {
        match *op {
            OptOp::LoadRam { dst, addr } => {
                if let Some(hit) = known
                    .iter()
                    .find(|s| s.addr == addr && s.size == dst.size())
                {
                    let val = hit.val;
                    *op = OptOp::Alu {
                        op: PcodeOp::Copy,
                        dst,
                        lhs: val,
                        rhs: None,
                    };
                    changed = true;
                }
                invalidate(&mut known, &mut read_addrs, dst);
                if !opt_operand_overlaps_dest(addr, dst) {
                    known.push(KnownSlot {
                        addr,
                        size: dst.size(),
                        val: dst.as_operand(),
                    });
                    if !read_addrs
                        .iter()
                        .any(|r| r.addr == addr && r.size == dst.size())
                    {
                        read_addrs.push(ReadAddr {
                            addr,
                            size: dst.size(),
                        });
                    }
                }
            }
            OptOp::StoreRam { addr, val } => {
                let sz = val.size();
                let was_read = read_addrs.iter().any(|r| r.addr == addr && r.size == sz);
                known.clear();
                read_addrs.clear();
                if was_read {
                    known.push(KnownSlot {
                        addr,
                        size: sz,
                        val,
                    });
                    read_addrs.push(ReadAddr { addr, size: sz });
                }
            }
            OptOp::Alu { dst, .. }
            | OptOp::SubPiece { dst, .. }
            | OptOp::UMulHi { dst, .. }
            | OptOp::Float { dst, .. }
            | OptOp::FloatExt { dst, .. } => invalidate(&mut known, &mut read_addrs, dst),
            OptOp::CsrAccess { dst: Some(dst), .. } | OptOp::FastSysreg { dst: Some(dst), .. } => {
                invalidate(&mut known, &mut read_addrs, dst)
            }
            OptOp::CallOtherInline { .. }
            | OptOp::CsrAccess { dst: None, .. }
            | OptOp::FastSysreg { dst: None, .. }
            | OptOp::RvvOp { .. }
            | OptOp::VecInt {
                dst: crate::pcode_opt::VecIntDest::None,
                ..
            }
            | OptOp::VecMem { .. }
            | OptOp::AvxGather { .. } => {
                known.clear();
                read_addrs.clear();
            }
            OptOp::VecInt {
                dst: crate::pcode_opt::VecIntDest::Scalar(dst),
                ..
            } => invalidate(&mut known, &mut read_addrs, dst),
            OptOp::VecFloat { dst, .. }
            | OptOp::VecInt {
                dst: crate::pcode_opt::VecIntDest::Vec(dst),
                ..
            } => {
                if let crate::pcode_opt::VecLoc::Reg(off) = dst {
                    invalidate(
                        &mut known,
                        &mut read_addrs,
                        OptDest::Reg {
                            offset: off,
                            size: 8,
                        },
                    );
                    invalidate(
                        &mut known,
                        &mut read_addrs,
                        OptDest::Reg {
                            offset: off + 8,
                            size: 8,
                        },
                    );
                } else if let crate::pcode_opt::VecLoc::Unique(off) = dst {
                    invalidate(
                        &mut known,
                        &mut read_addrs,
                        OptDest::Unique {
                            offset: off,
                            size: 8,
                        },
                    );
                    invalidate(
                        &mut known,
                        &mut read_addrs,
                        OptDest::Unique {
                            offset: off + 8,
                            size: 8,
                        },
                    );
                }
            }
            OptOp::LoadRamPair { dst_lo, dst_hi, .. } => {
                invalidate(&mut known, &mut read_addrs, dst_lo);
                invalidate(&mut known, &mut read_addrs, dst_hi);
            }
            OptOp::LoadSpace { .. }
            | OptOp::StoreSpace { .. }
            | OptOp::StoreRamPair { .. }
            | OptOp::StoreRamQuad { .. }
            | OptOp::StoreRamSpan { .. }
            | OptOp::ZeroCacheLine { .. }
            | OptOp::DivRem { .. }
            | OptOp::UDiv128 { .. }
            | OptOp::SDiv128 { .. }
            | OptOp::BailIfNonZero { .. }
            | OptOp::Branch { .. }
            | OptOp::CBranch { .. }
            | OptOp::BranchInd { .. }
            | OptOp::ArmBranchInd { .. } => {
                known.clear();
                read_addrs.clear();
            }
        }
    }
    changed
}

/// Coalesces ascending adjacent scalar `StoreRam` pairs (`[base]` + `[base + s]` for
/// `s in {1, 2, 4}`) into a single `Piece` + `2*s`-byte `StoreRam`, and ascending adjacent scalar
/// `LoadRam` pairs into a single `2*s`-byte `LoadRam` + two `SubPiece`s.
///
/// Restricted to straight-line 64-bit little-endian instructions (`addr_mask == u64::MAX`,
/// `!has_intra_branch`), where `SoftMmu` forbids mapping the wrap-around top page and validates
/// multi-byte accesses in ascending byte order atomically. This eliminates Tier-0 bailouts on
/// instructions such as AArch64 `stp w*, w*, [...]` and halves memory probes on `ldp w*, w*, [...]`
/// while preserving exact `BitExact` shadow masks and fault-rollback semantics.
#[cfg(test)]
pub(crate) fn coalesce_adjacent_ram_pairs(
    ops: &mut Vec<OptOp>,
    addr_mask: u64,
    has_intra_branch: bool,
    uniq_end: &mut usize,
) -> bool {
    coalesce_adjacent_ram_pairs_ext(ops, addr_mask, has_intra_branch, false, false, uniq_end)
}

/// Same as [`coalesce_adjacent_ram_pairs`], and when `allow_wide_store` is `true`, also folds
/// ascending adjacent 8-byte `StoreRam` pairs (e.g. AArch64 `stp x*, x*, [...]`) into a single
/// atomic [`OptOp::StoreRamPair`]. Adjacent `StoreRamPair`s fold into [`OptOp::StoreRamQuad`]
/// only when `allow_quad_store` is also `true` (Tier-2 only; Tier-1 lacks a quad-store emitter).
pub(crate) fn coalesce_adjacent_ram_pairs_ext(
    ops: &mut Vec<OptOp>,
    addr_mask: u64,
    has_intra_branch: bool,
    allow_wide_store: bool,
    allow_quad_store: bool,
    uniq_end: &mut usize,
) -> bool {
    if has_intra_branch || ops.len() < 2 {
        return false;
    }
    let forwarded = forward_same_inst_ram_ops(ops);
    if addr_mask != u64::MAX {
        return forwarded;
    }
    let ram_mem_ops = ops
        .iter()
        .filter(|op| {
            matches!(
                op,
                OptOp::LoadRam { .. } | OptOp::StoreRam { .. } | OptOp::StoreRamPair { .. }
            )
        })
        .count();
    if ram_mem_ops < 2 {
        return forwarded;
    }

    #[derive(Clone, Copy)]
    struct PendingStoreQuad {
        idx: usize,
        addr_op: OptOperand,
        addr_expr: AddrExpr,
        lo: OptOperand,
        hi: OptOperand,
    }
    let mut exprs: Vec<(OptOperand, AddrExpr)> = Vec::new();
    let mut pending_store: Option<PendingStorePair> = None;
    let mut pending_pair: Option<PendingStoreQuad> = None;
    let mut pending_load: Option<PendingLoadPair> = None;
    let mut rewrites: Vec<PairRewrite> = Vec::new();

    for (idx, &op) in ops.iter().enumerate() {
        match op {
            OptOp::StoreRam { addr, val } => {
                pending_load = None;
                pending_pair = None;
                let expr = lookup_addr_expr(&exprs, addr);
                if let Some(prev) = pending_store
                    && prev.size == val.size()
                    && addr.size() == 8
                    && is_adjacent_above(prev.addr_expr, expr, prev.size)
                {
                    if prev.size == 8 && allow_wide_store {
                        rewrites.push(PairRewrite::StorePair {
                            first_idx: prev.idx,
                            second_idx: idx,
                            addr: prev.addr_op,
                            lo_val: prev.val_op,
                            hi_val: val,
                        });
                        pending_store = None;
                    } else if let Some(pair_unique) = alloc_packed_unique(uniq_end) {
                        rewrites.push(PairRewrite::Store {
                            first_idx: prev.idx,
                            second_idx: idx,
                            addr: prev.addr_op,
                            lo_val: prev.val_op,
                            hi_val: val,
                            pair_unique,
                            pair_size: prev.size * 2,
                        });
                        pending_store = None;
                    } else {
                        pending_store = None;
                    }
                } else if addr.size() == 8
                    && (is_pair_half_size(val.size()) || (allow_wide_store && val.size() == 8))
                {
                    pending_store = Some(PendingStorePair {
                        idx,
                        addr_op: addr,
                        addr_expr: expr,
                        val_op: val,
                        size: val.size(),
                    });
                } else {
                    pending_store = None;
                }
            }
            OptOp::LoadRam { dst, addr } => {
                pending_store = None;
                pending_pair = None;
                let expr = lookup_addr_expr(&exprs, addr);
                let coalesced = if let Some(prev) = pending_load
                    && prev.size == dst.size()
                    && addr.size() == 8
                    && !opt_dests_overlap(prev.dst, dst)
                    && is_adjacent_above(prev.addr_expr, expr, prev.size)
                    && let Some(pair_unique) = alloc_packed_unique(uniq_end)
                {
                    rewrites.push(PairRewrite::Load {
                        first_idx: prev.idx,
                        second_idx: idx,
                        addr: prev.addr_op,
                        lo_dst: prev.dst,
                        hi_dst: dst,
                        pair_unique,
                        half_size: prev.size,
                    });
                    pending_load = None;
                    true
                } else {
                    false
                };

                exprs.retain(|&(k, e)| {
                    !opt_operand_overlaps_dest(k, dst)
                        && e.base.is_none_or(|b| !opt_operand_overlaps_dest(b, dst))
                });
                if !coalesced {
                    if addr.size() == 8
                        && is_pair_half_size(dst.size())
                        && !opt_operand_overlaps_dest(addr, dst)
                        && expr.base.is_none_or(|b| !opt_operand_overlaps_dest(b, dst))
                    {
                        pending_load = Some(PendingLoadPair {
                            idx,
                            dst,
                            addr_op: addr,
                            addr_expr: expr,
                            size: dst.size(),
                        });
                    } else {
                        pending_load = None;
                    }
                }
            }
            OptOp::Alu {
                op: opcode,
                dst,
                lhs,
                rhs,
            } => {
                let new_expr = if dst.size() == 8 {
                    match (opcode, lhs, rhs) {
                        (PcodeOp::Copy, src, None) if src.size() == 8 => {
                            Some(lookup_addr_expr(&exprs, src))
                        }
                        (PcodeOp::IntAdd, src, Some(OptOperand::Const { value, size: 8 }))
                        | (PcodeOp::IntAdd, OptOperand::Const { value, size: 8 }, Some(src))
                            if src.size() == 8 =>
                        {
                            let base = lookup_addr_expr(&exprs, src);
                            Some(AddrExpr {
                                base: base.base,
                                disp: base.disp.wrapping_add(value),
                            })
                        }
                        (PcodeOp::IntSub, src, Some(OptOperand::Const { value, size: 8 }))
                            if src.size() == 8 =>
                        {
                            let base = lookup_addr_expr(&exprs, src);
                            Some(AddrExpr {
                                base: base.base,
                                disp: base.disp.wrapping_sub(value),
                            })
                        }
                        _ => None,
                    }
                } else {
                    None
                };

                exprs.retain(|&(k, e)| {
                    !opt_operand_overlaps_dest(k, dst)
                        && e.base.is_none_or(|b| !opt_operand_overlaps_dest(b, dst))
                });
                if let Some(ne) = new_expr
                    && ne.base.is_none_or(|b| !opt_operand_overlaps_dest(b, dst))
                {
                    exprs.push((dst.as_operand(), ne));
                }
                invalidate_pending_on_dst(&mut pending_store, &mut pending_load, dst);
                if let Some(pp) = pending_pair.as_mut() {
                    if opt_operand_overlaps_dest(pp.addr_op, dst)
                        || opt_operand_overlaps_dest(pp.lo, dst)
                        || opt_operand_overlaps_dest(pp.hi, dst)
                    {
                        pending_pair = None;
                    } else if pp
                        .addr_expr
                        .base
                        .is_some_and(|b| opt_operand_overlaps_dest(b, dst))
                    {
                        pp.addr_expr = AddrExpr {
                            base: Some(pp.addr_op),
                            disp: 0,
                        };
                    }
                }
            }
            OptOp::SubPiece { dst, .. } => {
                exprs.retain(|&(k, e)| {
                    !opt_operand_overlaps_dest(k, dst)
                        && e.base.is_none_or(|b| !opt_operand_overlaps_dest(b, dst))
                });
                invalidate_pending_on_dst(&mut pending_store, &mut pending_load, dst);
                if let Some(pp) = pending_pair.as_mut() {
                    if opt_operand_overlaps_dest(pp.addr_op, dst)
                        || opt_operand_overlaps_dest(pp.lo, dst)
                        || opt_operand_overlaps_dest(pp.hi, dst)
                    {
                        pending_pair = None;
                    } else if pp
                        .addr_expr
                        .base
                        .is_some_and(|b| opt_operand_overlaps_dest(b, dst))
                    {
                        pp.addr_expr = AddrExpr {
                            base: Some(pp.addr_op),
                            disp: 0,
                        };
                    }
                }
            }
            OptOp::StoreRamPair { addr, lo, hi } => {
                pending_store = None;
                pending_load = None;
                let expr = lookup_addr_expr(&exprs, addr);
                if allow_quad_store
                    && addr.size() == 8
                    && let Some(prev) = pending_pair
                    && is_adjacent_above(prev.addr_expr, expr, 16)
                {
                    rewrites.push(PairRewrite::StoreQuad {
                        first_idx: prev.idx,
                        second_idx: idx,
                        addr: prev.addr_op,
                        words: [prev.lo, prev.hi, lo, hi],
                    });
                    pending_pair = None;
                } else if allow_quad_store && addr.size() == 8 {
                    pending_pair = Some(PendingStoreQuad {
                        idx,
                        addr_op: addr,
                        addr_expr: expr,
                        lo,
                        hi,
                    });
                } else {
                    pending_pair = None;
                }
            }
            OptOp::LoadSpace { .. }
            | OptOp::LoadRamPair { .. }
            | OptOp::StoreSpace { .. }
            | OptOp::StoreRamQuad { .. }
            | OptOp::StoreRamSpan { .. }
            | OptOp::ZeroCacheLine { .. }
            | OptOp::DivRem { .. }
            | OptOp::UDiv128 { .. }
            | OptOp::SDiv128 { .. }
            | OptOp::BailIfNonZero { .. }
            | OptOp::UMulHi { .. }
            | OptOp::Float { .. }
            | OptOp::FloatExt { .. }
            | OptOp::VecFloat { .. }
            | OptOp::VecInt { .. }
            | OptOp::VecMem { .. }
            | OptOp::CallOtherInline { .. }
            | OptOp::CsrAccess { .. }
            | OptOp::FastSysreg { .. }
            | OptOp::RvvOp { .. }
            | OptOp::AvxGather { .. }
            | OptOp::Branch { .. }
            | OptOp::CBranch { .. }
            | OptOp::BranchInd { .. }
            | OptOp::ArmBranchInd { .. } => {
                pending_store = None;
                pending_pair = None;
                pending_load = None;
                exprs.clear();
            }
        }
    }

    if rewrites.is_empty() {
        return forwarded;
    }

    // Rewrites are strictly non-overlapping and ordered (`rw[k].second_idx < rw[k+1].first_idx`)
    // because any `LoadRam` clears `pending_store` and any `StoreRam` clears `pending_load`.
    let mut out = Vec::with_capacity(ops.len() + rewrites.len());
    let mut rw_idx = 0usize;
    for (idx, &op) in ops.iter().enumerate() {
        if let Some(rw) = rewrites.get(rw_idx) {
            match *rw {
                PairRewrite::Store { first_idx, .. }
                | PairRewrite::StorePair { first_idx, .. }
                | PairRewrite::StoreQuad { first_idx, .. }
                    if idx == first_idx =>
                {
                    continue;
                }
                PairRewrite::StoreQuad {
                    second_idx,
                    addr,
                    words,
                    ..
                } if idx == second_idx => {
                    out.push(OptOp::StoreRamQuad { addr, words });
                    rw_idx += 1;
                    continue;
                }
                PairRewrite::StorePair {
                    second_idx,
                    addr,
                    lo_val,
                    hi_val,
                    ..
                } if idx == second_idx => {
                    out.push(OptOp::StoreRamPair {
                        addr,
                        lo: lo_val,
                        hi: hi_val,
                    });
                    rw_idx += 1;
                    continue;
                }
                PairRewrite::Store {
                    second_idx,
                    addr,
                    lo_val,
                    hi_val,
                    pair_unique,
                    pair_size,
                    ..
                } if idx == second_idx => {
                    let pair_dst = OptDest::Unique {
                        offset: pair_unique,
                        size: pair_size,
                    };
                    out.push(OptOp::Alu {
                        op: PcodeOp::Piece,
                        dst: pair_dst,
                        lhs: hi_val,
                        rhs: Some(lo_val),
                    });
                    out.push(OptOp::StoreRam {
                        addr,
                        val: pair_dst.as_operand(),
                    });
                    rw_idx += 1;
                    continue;
                }
                PairRewrite::Load {
                    first_idx,
                    addr,
                    lo_dst,
                    pair_unique,
                    half_size,
                    ..
                } if idx == first_idx => {
                    let pair_dst = OptDest::Unique {
                        offset: pair_unique,
                        size: half_size * 2,
                    };
                    out.push(OptOp::LoadRam {
                        dst: pair_dst,
                        addr,
                    });
                    out.push(OptOp::SubPiece {
                        dst: lo_dst,
                        src: pair_dst.as_operand(),
                        byte_offset: 0,
                    });
                    continue;
                }
                PairRewrite::Load {
                    second_idx,
                    hi_dst,
                    pair_unique,
                    half_size,
                    ..
                } if idx == second_idx => {
                    out.push(OptOp::SubPiece {
                        dst: hi_dst,
                        src: OptOperand::Unique {
                            offset: pair_unique,
                            size: half_size * 2,
                        },
                        byte_offset: half_size,
                    });
                    rw_idx += 1;
                    continue;
                }
                _ => {}
            }
        }
        out.push(op);
    }
    debug_assert_eq!(rw_idx, rewrites.len());
    *ops = out;
    true
}
