// SPDX-License-Identifier: MIT OR Apache-2.0
//! Post-lift 32-bit little-endian `LoadRam` coalescing for Tier-1 / Tier-2 blocks (split from
//! `compile.rs` to keep every module strictly under `1,200` LOC).

#![cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]

/// Coalesces ascending contiguous 4-byte little-endian `LoadRam` sequences (such as ARM
/// `pop`/`ldmia`) into 8-byte loads and (when `allow_wide_pair`) 16-byte `LoadRamPair` ops.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift"))]
pub(crate) fn coalesce_32bit_le_loads_opt_block(
    opt: &mut crate::pcode_opt::OptBlock,
    allow_wide_pair: bool,
) {
    use crate::pcode_opt::{OptDest, OptInstKind, OptOp, OptOperand};
    use crate::tier1_cache::{
        op_touches_dest, opt_dest_overlaps, opt_op_overlaps_dest, update_expr4,
    };
    let lookup = |es: &[(OptOperand, (OptOperand, i64))], x: OptOperand| {
        es.iter()
            .rev()
            .find(|&&(k, _)| k == x)
            .map_or((x, 0), |&(_, e)| e)
    };
    let mut uniq_end = opt.min_unique_bytes;
    let mut delta_ops: isize = 0;

    for inst in &mut opt.insts {
        let OptInstKind::Ops { ops, .. } = &mut inst.kind else {
            continue;
        };
        if ops.len() < 3
            || ops.iter().any(|op| {
                matches!(
                    op,
                    OptOp::Branch { .. }
                        | OptOp::CBranch { .. }
                        | OptOp::BailIfNonZero { .. }
                        | OptOp::CallOtherInline { .. }
                )
            })
        {
            continue;
        }
        let orig_len = ops.len();
        let mut exprs = Vec::new();
        let mut pending: Option<(usize, OptDest, (OptOperand, i64))> = None;
        let mut ld_merges: Vec<(usize, usize, u32, OptDest, OptDest)> = Vec::new();
        for (idx, &op) in ops.iter().enumerate() {
            match op {
                OptOp::LoadRam { dst, addr } if dst.size() == 4 && addr.size() == 4 => {
                    let e = lookup(&exprs, addr);
                    let mut merged = false;
                    if let Some((p_idx, p_dst, pe)) = pending
                        && pe.0 == e.0
                        && e.1 == pe.1 + 4
                        && !opt_dest_overlaps(p_dst, dst)
                        && !ops[(p_idx + 1)..idx].iter().any(|&mid| {
                            let (rp, wp) = op_touches_dest(mid, p_dst);
                            rp || wp || op_touches_dest(mid, dst).1
                        })
                        && let Some(aligned) = uniq_end.checked_add(7).map(|x| x & !7)
                        && let Ok(u_off) = u32::try_from(aligned)
                        && u_off <= (i32::MAX as u32) - 8
                        && let Some(next_end) = aligned.checked_add(8)
                    {
                        uniq_end = next_end;
                        ld_merges.push((p_idx, idx, u_off, p_dst, dst));
                        pending = None;
                        merged = true;
                    }
                    update_expr4(&mut exprs, op);
                    if !merged {
                        pending = (!opt_op_overlaps_dest(addr, dst)
                            && !opt_op_overlaps_dest(e.0, dst))
                        .then_some((idx, dst, e));
                    }
                }
                OptOp::Alu { .. } | OptOp::SubPiece { .. } => {
                    if let Some((_, p_dst, _)) = pending {
                        let (r, w) = op_touches_dest(op, p_dst);
                        if r || w {
                            pending = None;
                        }
                    }
                    update_expr4(&mut exprs, op);
                }
                _ => {
                    pending = None;
                    update_expr4(&mut exprs, op);
                }
            }
        }
        if !ld_merges.is_empty() {
            let mut next = Vec::with_capacity(ops.len() + ld_merges.len());
            let mut mi = 0usize;
            for (idx, &op) in ops.iter().enumerate() {
                if let Some(&(p_idx, s_idx, u_off, p_dst, s_dst)) = ld_merges.get(mi) {
                    if idx == p_idx
                        && let OptOp::LoadRam { addr, .. } = op
                    {
                        let u_dst = OptDest::Unique {
                            offset: u_off,
                            size: 8,
                        };
                        next.push(OptOp::LoadRam { dst: u_dst, addr });
                        next.push(OptOp::SubPiece {
                            dst: p_dst,
                            src: u_dst.as_operand(),
                            byte_offset: 0,
                        });
                        continue;
                    }
                    if idx == s_idx {
                        next.push(OptOp::SubPiece {
                            dst: s_dst,
                            src: OptOperand::Unique {
                                offset: u_off,
                                size: 8,
                            },
                            byte_offset: 4,
                        });
                        mi += 1;
                        continue;
                    }
                }
                next.push(op);
            }
            *ops = next;
        }
        if allow_wide_pair && !ld_merges.is_empty() {
            exprs.clear();
            let mut pending8: Option<(usize, OptDest, (OptOperand, i64))> = None;
            let mut pairs: Vec<(usize, usize, OptDest, OptDest)> = Vec::new();
            for (idx, &op) in ops.iter().enumerate() {
                match op {
                    OptOp::LoadRam { dst, addr } if dst.size() == 8 && addr.size() == 4 => {
                        let e = lookup(&exprs, addr);
                        let mut merged = false;
                        if let Some((p_idx, p_dst, pe)) = pending8
                            && pe.0 == e.0
                            && e.1 == pe.1 + 8
                            && !opt_dest_overlaps(p_dst, dst)
                            && !ops[(p_idx + 1)..idx].iter().any(|&mid| {
                                let (rd, wd) = op_touches_dest(mid, dst);
                                op_touches_dest(mid, p_dst).1 || rd || wd
                            })
                        {
                            pairs.push((p_idx, idx, p_dst, dst));
                            pending8 = None;
                            merged = true;
                        }
                        update_expr4(&mut exprs, op);
                        if !merged {
                            pending8 = (!opt_op_overlaps_dest(addr, dst)
                                && !opt_op_overlaps_dest(e.0, dst))
                            .then_some((idx, dst, e));
                        }
                    }
                    OptOp::Alu { .. } | OptOp::SubPiece { .. } => {
                        if let Some((_, p_dst, _)) = pending8
                            && op_touches_dest(op, p_dst).1
                        {
                            pending8 = None;
                        }
                        update_expr4(&mut exprs, op);
                    }
                    _ => {
                        pending8 = None;
                        update_expr4(&mut exprs, op);
                    }
                }
            }
            if !pairs.is_empty() {
                let mut next = Vec::with_capacity(ops.len());
                let mut mi = 0usize;
                for (idx, &op) in ops.iter().enumerate() {
                    if let Some(&(p_idx, s_idx, p_dst, s_dst)) = pairs.get(mi) {
                        if idx == p_idx
                            && let OptOp::LoadRam { addr, .. } = op
                        {
                            next.push(OptOp::LoadRamPair {
                                addr,
                                dst_lo: p_dst,
                                dst_hi: s_dst,
                            });
                            continue;
                        }
                        if idx == s_idx {
                            mi += 1;
                            continue;
                        }
                    }
                    next.push(op);
                }
                *ops = next;
            }
        }
        delta_ops += ops.len() as isize - orig_len as isize;
    }
    opt.min_unique_bytes = opt.min_unique_bytes.max(uniq_end);
    opt.opt_op_count = (opt.opt_op_count as isize + delta_ops).max(0) as usize;
}
