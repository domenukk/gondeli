// SPDX-License-Identifier: MIT OR Apache-2.0
//! `x86`/`x86_64` `SHR`/`SHRD` `OF` fixups, 128/64 unsigned `DIV` matching, `ARM`/`Thumb`
//! `TMode` helpers, and contiguous multi-store span coalescing (`push`/`stmdb`/`stmia`/`st4`).

use gndli_core::{ArchId, Endianness};
use gndli_sleigh::{IsaInfo, PcodeInst, PcodeOp};

use crate::pcode_opt::{
    MAX_UNDO_SLOTS, OptDest, OptOp, OptOperand, UndoSlot, UniqueComponent, is_scalar_size,
    map_dest, map_operand,
};

use super::simd_callother::{
    MAX_STORE_SPAN_BYTES, alloc_packed, alloc_unique_slot, alu1, alu2, is_const_eq,
};
use super::varnodes_overlap;

/// Compensates for the swapped-branch `OF` bug in upstream x86 SLEIGH `shrflags`/`shrdflags`
/// (`ia.sinc:2218,2223`), matching `gndli-emu`'s `X86ShiftOfFixup` for immediate and dynamic
/// `SHR` and `SHRD`.
pub(crate) fn apply_x86_shift_of_fixup(
    ops: &mut Vec<OptOp>,
    isa: &IsaInfo,
    is_shrd: bool,
    has_intra_branch: bool,
    uniq_end: &mut usize,
    min_regs: &mut usize,
) -> Result<(), &'static str> {
    if has_intra_branch {
        return Err("x86 SHR/SHRD with intra-op branch");
    }
    let Some(of_vn) = isa.registers.varnode_by_name("OF") else {
        return Ok(());
    };
    if !is_scalar_size(of_vn.size) {
        return Err("x86 OF register non-scalar");
    }
    let of_off = u32::try_from(of_vn.offset).map_err(|_err| "x86 OF offset exceeds i32")?;
    if of_off > (i32::MAX as u32) - 8 {
        return Err("x86 OF offset exceeds i32");
    }
    let of_sz = of_vn.size as u8;
    let first_rshr = ops.iter().enumerate().find_map(|(idx, op)| match *op {
        OptOp::Alu {
            op: PcodeOp::IntRight,
            lhs,
            rhs: Some(rhs),
            ..
        } => Some((idx, lhs, rhs)),
        _ => None,
    });
    let Some((rshr_idx, op1, cnt_op)) = first_rshr else {
        return Err("x86 SHR/SHRD missing IntRight");
    };
    let shrd_or = if is_shrd {
        let found = ops
            .iter()
            .enumerate()
            .skip(rshr_idx + 1)
            .find_map(|(idx, op)| match *op {
                OptOp::Alu {
                    op: PcodeOp::IntOr,
                    dst,
                    ..
                } if dst.size() == op1.size() => Some((idx, dst.as_operand())),
                _ => None,
            });
        if found.is_none() {
            return Err("x86 SHRD missing matching IntOr");
        }
        found
    } else {
        None
    };
    if let Some(cnt) = cnt_op.as_const() {
        if cnt >= 2 {
            return Ok(());
        }
        if of_sz != 1 {
            return Err("x86 OF register non-byte");
        }
        *min_regs = (*min_regs).max((of_off as usize).saturating_add(1));
        let of_reg = OptOperand::Reg {
            offset: of_off,
            size: 1,
        };
        let of_dst = OptDest::Reg {
            offset: of_off,
            size: 1,
        };
        if cnt == 0 {
            let tmp = alloc_unique_slot(uniq_end, 1)?;
            ops.insert(0, alu1(PcodeOp::Copy, tmp, of_reg));
            ops.push(alu1(PcodeOp::Copy, of_dst, tmp.as_operand()));
            return Ok(());
        }
        let op1_s = alloc_unique_slot(uniq_end, 1)?;
        if let Some((or_idx, res_op)) = shrd_or {
            let res_s = alloc_unique_slot(uniq_end, 1)?;
            ops.insert(
                or_idx + 1,
                alu2(
                    PcodeOp::IntSLess,
                    res_s,
                    res_op,
                    OptOperand::Const {
                        value: 0,
                        size: res_op.size(),
                    },
                ),
            );
            ops.insert(
                rshr_idx,
                alu2(
                    PcodeOp::IntSLess,
                    op1_s,
                    op1,
                    OptOperand::Const {
                        value: 0,
                        size: op1.size(),
                    },
                ),
            );
            ops.push(alu2(
                PcodeOp::BoolXor,
                of_dst,
                op1_s.as_operand(),
                res_s.as_operand(),
            ));
        } else {
            ops.insert(
                rshr_idx,
                alu2(
                    PcodeOp::IntSLess,
                    op1_s,
                    op1,
                    OptOperand::Const {
                        value: 0,
                        size: op1.size(),
                    },
                ),
            );
            ops.push(alu1(PcodeOp::Copy, of_dst, op1_s.as_operand()));
        }
        return Ok(());
    }
    if of_sz != 1 {
        return Err("x86 dynamic SHR/SHRD OF fixup");
    }
    if !is_shrd {
        return super::pair_coalesce::apply_dynamic_shr_of_fixup(
            ops, rshr_idx, op1, cnt_op, of_off, uniq_end, min_regs,
        );
    }
    let Some((or_idx, res_op)) = shrd_or else {
        return Err("x86 SHRD missing matching IntOr");
    };
    let prev_of = alloc_unique_slot(uniq_end, 1)?;
    let op1_s = alloc_unique_slot(uniq_end, 1)?;
    let res_s = alloc_unique_slot(uniq_end, 1)?;
    let one_of = alloc_unique_slot(uniq_end, 1)?;
    let cnt_s = alloc_unique_slot(uniq_end, cnt_op.size())?;
    let is0 = alloc_unique_slot(uniq_end, 1)?;
    let is1 = alloc_unique_slot(uniq_end, 1)?;
    let is01 = alloc_unique_slot(uniq_end, 1)?;
    let keep = alloc_unique_slot(uniq_end, 1)?;
    let t0 = alloc_unique_slot(uniq_end, 1)?;
    let t1 = alloc_unique_slot(uniq_end, 1)?;
    let t2 = alloc_unique_slot(uniq_end, 1)?;
    let t01 = alloc_unique_slot(uniq_end, 1)?;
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
    // Insert from highest index to lowest so earlier indices stay exact.
    ops.insert(
        or_idx + 1,
        alu2(
            PcodeOp::IntSLess,
            res_s,
            res_op,
            OptOperand::Const {
                value: 0,
                size: res_op.size(),
            },
        ),
    );
    ops.insert(rshr_idx, alu1(PcodeOp::Copy, cnt_s, cnt_op));
    ops.insert(
        rshr_idx,
        alu2(
            PcodeOp::IntSLess,
            op1_s,
            op1,
            OptOperand::Const {
                value: 0,
                size: op1.size(),
            },
        ),
    );
    ops.insert(
        0,
        alu2(
            PcodeOp::IntNotEqual,
            prev_of,
            of_reg,
            OptOperand::Const { value: 0, size: 1 },
        ),
    );
    ops.extend([
        alu2(
            PcodeOp::BoolXor,
            one_of,
            op1_s.as_operand(),
            res_s.as_operand(),
        ),
        alu2(
            PcodeOp::IntEqual,
            is0,
            cnt_s.as_operand(),
            OptOperand::Const {
                value: 0,
                size: csz,
            },
        ),
        alu2(
            PcodeOp::IntEqual,
            is1,
            cnt_s.as_operand(),
            OptOperand::Const {
                value: 1,
                size: csz,
            },
        ),
        alu2(PcodeOp::BoolOr, is01, is0.as_operand(), is1.as_operand()),
        alu1(PcodeOp::BoolNegate, keep, is01.as_operand()),
        alu2(PcodeOp::IntAnd, t0, is0.as_operand(), prev_of.as_operand()),
        alu2(PcodeOp::IntAnd, t1, is1.as_operand(), one_of.as_operand()),
        alu2(PcodeOp::IntAnd, t2, keep.as_operand(), of_reg),
        alu2(PcodeOp::IntOr, t01, t0.as_operand(), t1.as_operand()),
        alu2(PcodeOp::IntOr, of_dst, t01.as_operand(), t2.as_operand()),
    ]);
    Ok(())
}

/// Matched `x86_64` 128-by-64 unsigned `DIV` tail (`raw_ops[raw_ops.len() - 9..]`).
pub(crate) struct X86UDiv128 {
    pub(crate) prefix_len: usize,
    pub(crate) dst_q: OptDest,
    pub(crate) dst_r: OptDest,
    pub(crate) lo: OptOperand,
    pub(crate) hi: OptOperand,
    pub(crate) div: OptOperand,
}

/// Recognizes Ghidra SLEIGH's canonical 9-op `x86_64` `DIV`/`IDIV r/m64` tail (`(hi:lo) / div`).
pub(crate) fn match_x86_div128(
    raw_ops: &[PcodeInst],
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    min_regs: &mut usize,
    signed: bool,
) -> Option<X86UDiv128> {
    if raw_ops.len() < 9 || isa.endian != Endianness::Little {
        return None;
    }
    let start = raw_ops.len() - 9;
    let t = &raw_ops[start..];
    let want_ext = if signed {
        PcodeOp::IntSExt
    } else {
        PcodeOp::IntZExt
    };
    let want_div = if signed {
        PcodeOp::IntSDiv
    } else {
        PcodeOp::IntDiv
    };
    let want_rem = if signed {
        PcodeOp::IntSRem
    } else {
        PcodeOp::IntRem
    };
    if t[0].op != want_ext
        || t[1].op != PcodeOp::IntZExt
        || t[2].op != PcodeOp::IntLeft
        || t[3].op != PcodeOp::IntZExt
        || t[4].op != PcodeOp::IntOr
        || t[5].op != want_div
        || t[6].op != PcodeOp::SubPiece
        || t[7].op != want_rem
        || t[8].op != PcodeOp::SubPiece
    {
        return None;
    }
    let u_div = t[0].output?;
    let u_hi = t[1].output?;
    let u_hish = t[2].output?;
    let u_lo = t[3].output?;
    let u_num = t[4].output?;
    let u_q = t[5].output?;
    let dst_q_vn = t[6].output?;
    let u_r = t[7].output?;
    let dst_r_vn = t[8].output?;
    if [u_div, u_hi, u_hish, u_lo, u_num, u_q, u_r]
        .iter()
        .any(|v| v.size != 16 || v.space != isa.unique_space)
        || dst_q_vn.size != 8
        || dst_r_vn.size != 8
        || varnodes_overlap(dst_q_vn, dst_r_vn)
    {
        return None;
    }
    let div_vn = *t[0].inputs.first()?;
    let hi_vn = *t[1].inputs.first()?;
    let lo_vn = *t[3].inputs.first()?;
    if div_vn.size != 8 || hi_vn.size != 8 || lo_vn.size != 8 {
        return None;
    }
    if t[2].inputs.len() != 2
        || t[2].inputs[0] != u_hi
        || !is_const_eq(isa, t[2].inputs[1], 64)
        || t[4].inputs != [u_hish, u_lo]
        || t[5].inputs != [u_num, u_div]
        || t[6].inputs.len() != 2
        || t[6].inputs[0] != u_q
        || !is_const_eq(isa, t[6].inputs[1], 0)
        || t[7].inputs != [u_num, u_div]
        || t[8].inputs.len() != 2
        || t[8].inputs[0] != u_r
        || !is_const_eq(isa, t[8].inputs[1], 0)
    {
        return None;
    }
    let Ok(div) = map_operand(div_vn, isa, comps, min_regs) else {
        return None;
    };
    let Ok(hi) = map_operand(hi_vn, isa, comps, min_regs) else {
        return None;
    };
    let Ok(lo) = map_operand(lo_vn, isa, comps, min_regs) else {
        return None;
    };
    let Ok(dst_q) = map_dest(dst_q_vn, isa, comps, min_regs) else {
        return None;
    };
    let Ok(dst_r) = map_dest(dst_r_vn, isa, comps, min_regs) else {
        return None;
    };
    Some(X86UDiv128 {
        prefix_len: start,
        dst_q,
        dst_r,
        lo,
        hi,
        div,
    })
}

/// Appends an `#DE` quotient-range overflow guard immediately after a `2*W`-byte scalar x86
/// `DIV`/`IDIV` quotient `dst` (`2`, `4`, or `8` bytes -> checks `W = 1, 2, 4` range).
///
/// Requires `dst` to be a `Unique` temporary with no prior architectural `Reg` writes in `ops`
/// so an `#DE` bailout cannot observe partially clobbered guest registers.
pub(crate) fn append_x86_div_ovf_guard(
    ops: &mut Vec<OptOp>,
    dst: OptDest,
    signed: bool,
    uniq_end: &mut usize,
) -> Result<(), &'static str> {
    if !matches!(dst, OptDest::Unique { .. }) {
        return Err("x86 DIV/IDIV quotient must target unique temp");
    }
    let has_reg_write = ops.iter().any(|op| {
        matches!(
            op,
            OptOp::Alu {
                dst: OptDest::Reg { .. },
                ..
            } | OptOp::SubPiece {
                dst: OptDest::Reg { .. },
                ..
            } | OptOp::LoadRam {
                dst: OptDest::Reg { .. },
                ..
            } | OptOp::DivRem {
                dst: OptDest::Reg { .. },
                ..
            }
        )
    });
    if has_reg_write {
        return Err("x86 DIV/IDIV register write before overflow check");
    }
    let sz = dst.size();
    if !matches!(sz, 2 | 4 | 8) {
        return Err("x86 DIV/IDIV unexpected quotient width");
    }
    let half = sz / 2;
    let q_op = dst.as_operand();
    if signed {
        let lo = alloc_unique_slot(uniq_end, half)?;
        let ext = alloc_unique_slot(uniq_end, sz)?;
        let ovf = alloc_unique_slot(uniq_end, 1)?;
        ops.extend([
            OptOp::SubPiece {
                dst: lo,
                src: q_op,
                byte_offset: 0,
            },
            alu1(PcodeOp::IntSExt, ext, lo.as_operand()),
            alu2(PcodeOp::IntNotEqual, ovf, ext.as_operand(), q_op),
            OptOp::BailIfNonZero {
                cond: ovf.as_operand(),
            },
        ]);
    } else {
        let hi = alloc_unique_slot(uniq_end, half)?;
        ops.extend([
            OptOp::SubPiece {
                dst: hi,
                src: q_op,
                byte_offset: half,
            },
            OptOp::BailIfNonZero {
                cond: hi.as_operand(),
            },
        ]);
    }
    Ok(())
}

/// Returns the single-bit mask of `TMode` in `ContextState::words[0]` for ARM/Thumb ISAs when
/// `TMode` resides strictly in word 0 and uses value `bit` for Thumb / `0` for ARM.
pub(crate) fn arm_tmode_bit(isa: &IsaInfo) -> Option<u32> {
    if !matches!(isa.arch, ArchId::Arm | ArchId::Thumb) {
        return None;
    }
    let (mask, val_t) = gndli_lift::tmode_mask_and_value(isa, true);
    let (mask_f, val_f) = gndli_lift::tmode_mask_and_value(isa, false);
    if mask != mask_f
        || mask.words[1..].iter().any(|&w| w != 0)
        || !mask.words[0].is_power_of_two()
        || val_t.words[0] != mask.words[0]
        || val_f.words[0] != 0
    {
        return None;
    }
    Some(mask.words[0])
}

/// Applies constant `setISAMode` (`TMode`) from an ARM/Thumb `Call` onto `*out_next_ctx_w0`
/// (preserving cleared `IT`/noflow bits from `dec.next_context.words[0]`) and clears bit 0 of the
/// static branch target. Bails when a conditional `Call` (`has_raw_branch`, e.g. `BLX<cc>` inside
/// `IT`) would flip `TMode`, since the not-taken fallthrough must keep the original `TMode`.
pub(crate) fn apply_arm_call_tmode(
    op: &mut OptOp,
    want_thumb: bool,
    tbit: u32,
    has_raw_branch: bool,
    out_next_ctx_w0: &mut u32,
) -> Result<(), &'static str> {
    let base_ctx = *out_next_ctx_w0;
    if has_raw_branch && want_thumb != ((base_ctx & tbit) != 0) {
        return Err("conditional ARM TMode switch");
    }
    *out_next_ctx_w0 = if want_thumb {
        base_ctx | tbit
    } else {
        base_ctx & !tbit
    };
    if let OptOp::Branch {
        target: crate::pcode_opt::BranchTarget::ExternalPc(pc),
    } = op
    {
        *pc &= !1;
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct VersionedBase {
    op: OptOperand,
    ver: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct SpanAddrExpr {
    base: Option<VersionedBase>,
    disp: u64,
}

fn span_overlaps(op: OptOperand, dst: OptDest) -> bool {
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
        ) => o1 < o2.saturating_add(u32::from(s2)) && o2 < o1.saturating_add(u32::from(s1)),
        _ => false,
    }
}

fn lookup_span_addr(
    exprs: &[(OptOperand, SpanAddrExpr)],
    writes: &[(OptDest, u32)],
    op: OptOperand,
) -> SpanAddrExpr {
    match op {
        OptOperand::Const { value, .. } => SpanAddrExpr {
            base: None,
            disp: value,
        },
        other => exprs.iter().find(|(k, _)| *k == other).map_or_else(
            || {
                let ver = writes
                    .iter()
                    .rev()
                    .find(|(d, _)| span_overlaps(other, *d))
                    .map_or(0, |(_, v)| *v);
                SpanAddrExpr {
                    base: Some(VersionedBase { op: other, ver }),
                    disp: 0,
                }
            },
            |(_, e)| *e,
        ),
    }
}

struct ParsedStore {
    idx: usize,
    addr_op: OptOperand,
    val_op: OptOperand,
    expr: SpanAddrExpr,
    elem: u8,
}

struct RecordedStore {
    idx: usize,
    addr_op: OptOperand,
    val_op: OptOperand,
    slot_byte: u32,
}

/// Coalesces a straight-line run of `2..=128` contiguous little-endian `StoreRam` ops (ascending
/// or descending, 32-bit or 64-bit `addr_mask`, e.g. ARM/Thumb `push`/`vpush`/`stmdb`/`stmia`/
/// `strd` and AArch64 `st4`) into `unique` scratch copies plus one atomic [`OptOp::StoreRamSpan`].
///
/// Runtime emitters require the span to lie within a single `4 KiB` guest page (bailing cleanly
/// to Tier-0 on cross-page or address-wrap accesses), preserving exact fault addresses and
/// instruction atomicity.
pub(crate) fn coalesce_contiguous_store_spans(
    ops: &mut Vec<OptOp>,
    addr_mask: u64,
    has_intra_branch: bool,
    allow_wide_store: bool,
    uniq_end: &mut usize,
) -> bool {
    if !allow_wide_store || ops.len() < 2 {
        return false;
    }
    if has_intra_branch {
        // Also support single leading guard `CBranch { target: IntraOp(ops.len()) }` (e.g.
        // ARM/Thumb IT-predicated `strd.cc` / `stm.ge.w` / `push.eq`).
        let mut guard: Option<usize> = None;
        for (i, op) in ops.iter().enumerate() {
            match *op {
                OptOp::CBranch {
                    target: crate::pcode_opt::BranchTarget::IntraOp(t),
                    ..
                } if t == ops.len() && guard.is_none() => guard = Some(i),
                OptOp::Branch { .. }
                | OptOp::CBranch { .. }
                | OptOp::BranchInd { .. }
                | OptOp::ArmBranchInd { .. } => return false,
                _ => {}
            }
        }
        let Some(g) = guard else {
            return false;
        };
        if ops[..=g].iter().any(|op| {
            matches!(
                op,
                OptOp::StoreRam { .. }
                    | OptOp::StoreSpace { .. }
                    | OptOp::StoreRamPair { .. }
                    | OptOp::StoreRamQuad { .. }
                    | OptOp::StoreRamSpan { .. }
                    | OptOp::ZeroCacheLine { .. }
            )
        }) {
            return false;
        }
        let mut body = ops[g + 1..].to_vec();
        if !coalesce_contiguous_store_spans(&mut body, addr_mask, false, allow_wide_store, uniq_end)
        {
            return false;
        }
        ops.truncate(g + 1);
        ops.extend(body);
        let new_len = ops.len();
        if let OptOp::CBranch {
            target: crate::pcode_opt::BranchTarget::IntraOp(t),
            ..
        } = &mut ops[g]
        {
            *t = new_len;
        }
        return true;
    }
    let store_count = ops
        .iter()
        .filter(|op| matches!(op, OptOp::StoreRam { .. }))
        .count();
    if store_count < 2 {
        return false;
    }
    let addr_sz: u8 = if addr_mask <= u64::from(u32::MAX) {
        4
    } else {
        8
    };
    let mut exprs: Vec<(OptOperand, SpanAddrExpr)> = Vec::new();
    let mut writes: Vec<(OptDest, u32)> = Vec::new();
    let mut next_ver: u32 = 1;
    let mut stores: Vec<ParsedStore> = Vec::new();
    let mut saw_other_mem_or_ctrl = false;
    for (idx, &op) in ops.iter().enumerate() {
        match op {
            OptOp::StoreRam { addr, val } => {
                if addr.size() != addr_sz || !matches!(val.size(), 1 | 2 | 4 | 8) {
                    return false;
                }
                let expr = lookup_span_addr(&exprs, &writes, addr);
                stores.push(ParsedStore {
                    idx,
                    addr_op: addr,
                    val_op: val,
                    expr,
                    elem: val.size(),
                });
            }
            OptOp::Alu {
                op: opcode,
                dst,
                lhs,
                rhs,
            } => {
                let new_e = if dst.size() == addr_sz {
                    match (opcode, lhs, rhs) {
                        (PcodeOp::Copy, src, None) if src.size() == addr_sz => {
                            Some(lookup_span_addr(&exprs, &writes, src))
                        }
                        (PcodeOp::IntAdd, src, Some(OptOperand::Const { value, size }))
                        | (PcodeOp::IntAdd, OptOperand::Const { value, size }, Some(src))
                            if src.size() == addr_sz && size == addr_sz =>
                        {
                            let b = lookup_span_addr(&exprs, &writes, src);
                            Some(SpanAddrExpr {
                                base: b.base,
                                disp: b.disp.wrapping_add(value) & addr_mask,
                            })
                        }
                        (PcodeOp::IntSub, src, Some(OptOperand::Const { value, size }))
                            if src.size() == addr_sz && size == addr_sz =>
                        {
                            let b = lookup_span_addr(&exprs, &writes, src);
                            Some(SpanAddrExpr {
                                base: b.base,
                                disp: b.disp.wrapping_sub(value) & addr_mask,
                            })
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                // Bump the monotonic write version so any subsequent read of a register/unique
                // overlapping `dst` gets a distinct `VersionedBase` and cannot alias earlier bases.
                exprs.retain(|&(k, _)| !span_overlaps(k, dst));
                writes.push((dst, next_ver));
                next_ver = next_ver.saturating_add(1);
                if let Some(ne) = new_e {
                    exprs.push((dst.as_operand(), ne));
                }
            }
            OptOp::SubPiece { dst, .. } => {
                exprs.retain(|&(k, _)| !span_overlaps(k, dst));
                writes.push((dst, next_ver));
                next_ver = next_ver.saturating_add(1);
            }
            OptOp::BailIfNonZero { .. } if stores.is_empty() => {}
            _ => {
                saw_other_mem_or_ctrl = true;
                break;
            }
        }
    }
    if saw_other_mem_or_ctrl || stores.len() < 2 {
        return false;
    }
    let elem = stores[0].elem;
    let total_bytes = stores.len().saturating_mul(usize::from(elem));
    if total_bytes > MAX_STORE_SPAN_BYTES || stores.iter().any(|s| s.elem != elem) {
        return false;
    }
    let base = stores[0].expr.base;
    if stores.iter().any(|s| s.expr.base != base) {
        return false;
    }
    let d0 = stores[0].expr.disp;
    let step = u64::from(elem);
    let ascending = stores
        .iter()
        .enumerate()
        .all(|(i, s)| s.expr.disp == d0.wrapping_add(step * (i as u64)) & addr_mask);
    let descending = !ascending
        && stores
            .iter()
            .enumerate()
            .all(|(i, s)| s.expr.disp == d0.wrapping_sub(step * (i as u64)) & addr_mask);
    if !ascending && !descending {
        return false;
    }
    let Ok(span_u) = alloc_packed(uniq_end, total_bytes) else {
        return false;
    };
    let Ok(addr_u) = alloc_packed(uniq_end, usize::from(addr_sz)) else {
        return false;
    };
    let n = stores.len();
    let lowest_pos = if ascending { 0 } else { n - 1 };
    let recorded: Vec<RecordedStore> = stores
        .into_iter()
        .enumerate()
        .map(|(i, ps)| {
            let slot_idx = if ascending { i } else { n - 1 - i };
            RecordedStore {
                idx: ps.idx,
                addr_op: ps.addr_op,
                val_op: ps.val_op,
                slot_byte: (slot_idx * usize::from(elem)) as u32,
            }
        })
        .collect();
    let last_store_idx = recorded[n - 1].idx;
    let lowest_store_idx = recorded[lowest_pos].idx;
    let addr_dst = OptDest::Unique {
        offset: addr_u,
        size: addr_sz,
    };
    let mut out = Vec::with_capacity(ops.len() + 2);
    let mut rec_i = 0usize;
    for (idx, &op) in ops.iter().enumerate() {
        if let Some(rs) = recorded.get(rec_i)
            && rs.idx == idx
        {
            if idx == lowest_store_idx {
                out.push(alu1(PcodeOp::Copy, addr_dst, rs.addr_op));
            }
            out.push(alu1(
                PcodeOp::Copy,
                OptDest::Unique {
                    offset: span_u + rs.slot_byte,
                    size: elem,
                },
                rs.val_op,
            ));
            if idx == last_store_idx {
                out.push(OptOp::StoreRamSpan {
                    addr: addr_dst.as_operand(),
                    src_unique: span_u,
                    byte_len: total_bytes as u8,
                });
            }
            rec_i += 1;
            continue;
        }
        out.push(op);
    }
    *ops = out;
    true
}

pub(crate) fn collect_undo_slots_qword(
    ops: &[OptOp],
    min_regs: &mut usize,
) -> Result<Vec<UndoSlot>, &'static str> {
    let mut slots: Vec<UndoSlot> = Vec::new();
    for op in ops {
        for dest in crate::pcode_types::opt_op_dests(*op).into_iter().flatten() {
            if let OptDest::Reg { offset, size } = dest {
                let first_q = offset >> 3;
                let last_q = offset.saturating_add(u32::from(size.saturating_sub(1))) >> 3;
                for q in first_q..=last_q {
                    let q_off = q << 3;
                    if !slots.iter().any(|s| s.reg_offset == q_off && s.size == 8) {
                        if slots.len() >= MAX_UNDO_SLOTS {
                            return Err("too many undo slots before fault");
                        }
                        slots.push(UndoSlot {
                            reg_offset: q_off,
                            size: 8,
                        });
                    }
                    *min_regs = (*min_regs).max((q_off as usize).saturating_add(8));
                }
            }
        }
    }
    Ok(slots)
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use std::path::Path;
    use std::sync::Arc;

    use gndli_core::Address;
    use gndli_sleigh::{LanguageRegistry, RegistryLoadOptions};

    use crate::pcode_opt::{
        LowerPolicy, OptInstKind, OptOp, OptOptions, optimize_decoded_with_policy,
    };

    fn load_isa(id: &str) -> Arc<gndli_sleigh::CompiledIsa> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gndli-specs/data");
        let mut reg = LanguageRegistry::new();
        assert!(reg.scan_processors_dir(&dir).expect("scan specs") > 0);
        Arc::new(
            reg.load_language_with_options(
                id,
                Some("default"),
                RegistryLoadOptions::with_hot_isa(),
            )
            .expect("load isa"),
        )
    }

    fn t2_policy() -> LowerPolicy {
        LowerPolicy {
            inline_safe_callothers: true,
            single_vcpu: true,
            allow_wide_store: true,
            allow_tier2_ext: true,
            allow_float: true,
            allow_fp_ext: true,
            allow_fma: true,
            strict_fp: true,
            ..LowerPolicy::default()
        }
    }

    #[test]
    fn arm_thumb2_it_bl_ctx_and_vpush_88b_span_coalescing() {
        let v7 = load_isa("ARM:LE:32:v7");
        let v8m = load_isa("ARM:LE:32:v8-m");

        // 1. `it eq; bleq 0x10020` on both v7 and v8-m: `bleq` must lower (not bail) and clear IT
        //    bits in `next_ctx_w0` / `fallthrough_ctx_w0` (no `0x401` leak!).
        for (name, isa) in [("v7", &v7), ("v8m", &v8m)] {
            let ram = isa.info().default_space;
            let mut thumb_ctx = isa.info().default_context;
            isa.info()
                .set_context_field(&mut thumb_ctx, "TMode", 1)
                .expect("TMode");
            let dec_it = isa
                .decode(Address::new(ram, 0x10_002), &[0x08, 0xbf], thumb_ctx)
                .expect("decode it eq");
            let it_ctx = dec_it.next_context;
            assert_ne!(
                it_ctx.words[0], thumb_ctx.words[0],
                "{name}: it eq must set IT state in ctx_w0"
            );
            let dec_bl = isa
                .decode(
                    Address::new(ram, 0x10_004),
                    &[0x00, 0xf0, 0x0c, 0xf8],
                    it_ctx,
                )
                .expect("decode bleq");
            assert_eq!(
                dec_bl.next_context.words[0], thumb_ctx.words[0],
                "{name}: bleq dec.next_context must clear IT bits"
            );
            let opt = optimize_decoded_with_policy(
                &[Arc::new(dec_bl)],
                it_ctx,
                4,
                isa.info(),
                OptOptions::default(),
                t2_policy(),
            )
            .expect("opt bleq");
            assert!(
                matches!(opt.insts[0].kind, OptInstKind::Ops { .. }),
                "{name}: bleq inside IT should lower cleanly: {:?}",
                opt.insts[0].kind
            );
            assert_eq!(
                opt.insts[0].next_ctx_w0, thumb_ctx.words[0],
                "{name}: bleq must not leak IT bits into next_ctx_w0"
            );
            assert_eq!(
                opt.fallthrough_ctx_w0, thumb_ctx.words[0],
                "{name}: bleq must not leak IT bits into fallthrough_ctx_w0"
            );
        }

        // 2. `it eq; blxeq 0x10020` (Thumb -> ARM conditional TMode flip) must bail cleanly.
        {
            let ram = v7.info().default_space;
            let mut thumb_ctx = v7.info().default_context;
            v7.info()
                .set_context_field(&mut thumb_ctx, "TMode", 1)
                .expect("TMode");
            let it_ctx = v7
                .decode(Address::new(ram, 0x10_002), &[0x08, 0xbf], thumb_ctx)
                .expect("decode it eq")
                .next_context;
            let dec_blx = v7
                .decode(
                    Address::new(ram, 0x10_004),
                    &[0x00, 0xf0, 0x0c, 0xe8],
                    it_ctx,
                )
                .expect("decode blxeq");
            let opt = optimize_decoded_with_policy(
                &[Arc::new(dec_blx)],
                it_ctx,
                4,
                v7.info(),
                OptOptions::default(),
                t2_policy(),
            )
            .expect("opt blxeq");
            assert!(
                matches!(opt.insts[0].kind, OptInstKind::Bailout { .. }),
                "conditional blxeq TMode flip inside IT must bail out: {:?}",
                opt.insts[0].kind
            );

            // Direct unit check on `apply_arm_call_tmode` (conditional flip vs unconditional flip
            // vs same-mode IT call).
            let mut ctx_w0 = 0x1u32;
            let mut br = OptOp::Branch {
                target: crate::pcode_opt::BranchTarget::ExternalPc(0x10_021),
            };
            assert_eq!(
                super::apply_arm_call_tmode(&mut br, false, 1, true, &mut ctx_w0),
                Err("conditional ARM TMode switch")
            );
            assert_eq!(ctx_w0, 0x1);
            assert_eq!(
                super::apply_arm_call_tmode(&mut br, true, 1, true, &mut ctx_w0),
                Ok(())
            );
            assert_eq!(ctx_w0, 0x1);
            assert_eq!(
                br,
                OptOp::Branch {
                    target: crate::pcode_opt::BranchTarget::ExternalPc(0x10_020),
                }
            );
            assert_eq!(
                super::apply_arm_call_tmode(&mut br, false, 1, false, &mut ctx_w0),
                Ok(())
            );
            assert_eq!(ctx_w0, 0x0);
        }

        // 3. Cortex-M33 `vpush {d5-d15}` (`88 B`, 22 x 4B stores) coalesces to `StoreRamSpan(88)`.
        {
            let ram = v8m.info().default_space;
            let mut thumb_ctx = v8m.info().default_context;
            v8m.info()
                .set_context_field(&mut thumb_ctx, "TMode", 1)
                .expect("TMode");
            let dec_vpush = v8m
                .decode(
                    Address::new(ram, 0x10_000),
                    &[0x2d, 0xed, 0x16, 0x5b],
                    thumb_ctx,
                )
                .expect("decode vpush {d5-d15}");
            let opt = optimize_decoded_with_policy(
                &[Arc::new(dec_vpush)],
                thumb_ctx,
                4,
                v8m.info(),
                OptOptions::default(),
                t2_policy(),
            )
            .expect("opt vpush");
            let OptInstKind::Ops { ops, .. } = &opt.insts[0].kind else {
                panic!(
                    "vpush {{d5-d15}} should coalesce, got: {:?}",
                    opt.insts[0].kind
                );
            };
            assert!(
                ops.iter()
                    .any(|op| matches!(op, OptOp::StoreRamSpan { byte_len: 88, .. })),
                "expected StoreRamSpan(88) in vpush {{d5-d15}} ops: {ops:?}"
            );
        }
    }
}
