//! Fused lowering of consecutive single-guard predicated-skip instructions (e.g. ARM
//! `strlt r12, [r3, #-4]; strlt r1, [r3, #0]` and x86 `cmovcc` pairs) under a single shared
//! guard branch while preserving exact per-instruction `pc`, `insn_index`, rollback, and SMC
//! semantics via [`crate::tier2_lower::lower_inst`].

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{InstBuilder, SourceLoc, Value, types};
use cranelift_frontend::FunctionBuilder;
use gndli_core::FastSet;
use gndli_sleigh::PcodeOp;

use crate::pcode_opt::{OptDest, OptInst, OptInstKind, OptOp, OptOperand};
use crate::pcode_passes::{compute_deferrable_ops, is_inst_intra_branch, single_guard_skip_idx};
use crate::tier2_alu::{emit_alu, mask_val, sext_val};
use crate::tier2_emit::{LowerEnv, cast_u64_to_ptr, collect_ssa_uniques, read_operand, write_dest};
use crate::tier2_lower::{body_writes_lazy_or_flag, lower_inst, op_dests, try_defer_op};
use crate::tier2_mem::{MruTlb, emit_tag_range_hit, invalidate_cached_reg};

/// Fuses `2..=4` consecutive single-guard predicated-skip instructions sharing an identical
/// pure condition prefix under one branch. Returns the number of instructions consumed (`0` if
/// not fusible).
pub(crate) fn try_lower_pred_run(
    b: &mut FunctionBuilder<'_>,
    env: &mut LowerEnv,
    insts: &[OptInst],
    start: usize,
    stop: usize,
    mut inst_meta: Option<&mut Vec<(u64, u16)>>,
) -> usize {
    if env.shadow.is_some() || stop.saturating_sub(start) < 2 {
        return 0;
    }
    let OptInstKind::Ops { ops: ops0, .. } = &insts[start].kind else {
        return 0;
    };
    let Some(g) = single_guard_skip_idx(ops0) else {
        return 0;
    };
    let OptOp::CBranch { cond: cond0, .. } = ops0[g] else {
        return 0;
    };
    let prefix = &ops0[..g];
    if !prefix.iter().all(|op| {
        matches!(
            op,
            OptOp::Alu {
                dst: OptDest::Unique { .. },
                ..
            } | OptOp::SubPiece {
                dst: OptDest::Unique { .. },
                ..
            }
        )
    }) {
        return 0;
    }
    let mut guard_regs: Vec<(u32, u8)> = Vec::new();
    let mut push_op_reg = |op: OptOperand| {
        if let OptOperand::Reg { offset, size } = op {
            guard_regs.push((offset, size));
        }
    };
    for &op in prefix {
        match op {
            OptOp::Alu { lhs, rhs, .. } => {
                push_op_reg(lhs);
                if let Some(r) = rhs {
                    push_op_reg(r);
                }
            }
            OptOp::SubPiece { src, .. } => push_op_reg(src),
            _ => {}
        }
    }
    push_op_reg(cond0);

    let mut run_len = 0usize;
    let ctx0 = insts[start].next_ctx_w0;
    let limit = stop.min(start + 4);
    for inst in &insts[start..limit] {
        if inst.next_ctx_w0 != ctx0 {
            break;
        }
        let OptInstKind::Ops { ops, .. } = &inst.kind else {
            break;
        };
        if single_guard_skip_idx(ops) != Some(g) || ops.len() <= g + 1 || &ops[..g] != prefix {
            break;
        }
        if !matches!(ops[g], OptOp::CBranch { cond, .. } if cond == cond0) {
            break;
        }
        let body = &ops[g + 1..];
        if body_writes_lazy_or_flag(body, &env.flag_bytes, &env.lazy)
            || body_writes_any_reg(body, &guard_regs)
            || body_reads_prefix_uniques(prefix, body)
            || crate::tier2_lower_helpers::ops_need_missing_host_cap(body, env.fp_caps)
        {
            break;
        }
        run_len += 1;
    }
    if run_len < 2 {
        return 0;
    }

    // Evaluate the shared pure guard prefix once in the dominating block.
    env.unique_vars.clear();
    env.addr_bases.clear();
    env.lazy.clear_uniques();
    let guard_slice = &ops0[..=g];
    env.ssa_uniques = collect_ssa_uniques(guard_slice);
    if env.lazy.is_near_full() {
        env.flush_lazy_regs_only(b);
    }
    let deferrable = compute_deferrable_ops(guard_slice, &env.ssa_uniques, &env.flag_bytes);
    for (i, &op) in prefix.iter().enumerate() {
        if deferrable[i] && !env.lazy.is_near_full() && try_defer_op(b, env, op) {
            continue;
        }
        match op {
            OptOp::Alu {
                op: opcode,
                dst,
                lhs,
                rhs,
            } => {
                let res = emit_alu(b, env, opcode, dst.size(), lhs, rhs);
                write_dest(b, env, dst, res);
            }
            OptOp::SubPiece {
                dst,
                src,
                byte_offset,
            } => {
                let shift = i64::from(byte_offset) * 8;
                let res = if shift >= 64 {
                    b.ins().iconst(types::I64, 0)
                } else {
                    let v = read_operand(b, env, src);
                    let shifted = if shift > 0 {
                        b.ins().ushr_imm_s(v, shift)
                    } else {
                        v
                    };
                    mask_val(b, shifted, dst.size())
                };
                write_dest(b, env, dst, res);
            }
            _ => {}
        }
    }
    let cond_val = read_operand(b, env, cond0);
    env.flush_reg_cache(b);
    let skip_cond = b.ins().icmp_imm_s(IntCC::NotEqual, cond_val, 0);
    let skip_blk = b.create_block();
    let taken_blk = b.create_block();
    let saved_lazy = env.lazy.clone();
    let saved_tlb = env.tlb_cache.clone();
    b.ins().brif(skip_cond, skip_blk, &[], taken_blk, &[]);

    b.switch_to_block(taken_blk);
    let mut body_written: Vec<(u32, u8)> = Vec::new();
    let mut synths: Vec<OptInst> = Vec::with_capacity(run_len);
    for inst in &insts[start..start + run_len] {
        let OptInstKind::Ops {
            ops,
            undo_slots,
            has_store,
            may_fault,
        } = &inst.kind
        else {
            break;
        };
        let body = &ops[g + 1..];
        for &op in body {
            for dst in op_dests(op).into_iter().flatten() {
                if let OptDest::Reg { offset, size } = dst {
                    body_written.push((offset, size));
                }
            }
        }
        synths.push(OptInst {
            pc: inst.pc,
            fallthrough_pc: inst.fallthrough_pc,
            insn_index: inst.insn_index,
            next_ctx_w0: inst.next_ctx_w0,
            kind: OptInstKind::Ops {
                ops: body.to_vec(),
                undo_slots: undo_slots.clone(),
                has_store: *has_store,
                may_fault: *may_fault,
            },
        });
    }
    let mut si = 0usize;
    let mut terminated = false;
    while si < synths.len() {
        let fused = try_lower_adj_mem_pair(
            b,
            env,
            &synths,
            si,
            synths.len(),
            None,
            inst_meta.as_deref_mut(),
        );
        if fused >= 2 {
            si += fused;
            continue;
        }
        if let Some(meta) = inst_meta.as_deref_mut() {
            meta.push((synths[si].pc, synths[si].insn_index));
            b.set_srcloc(SourceLoc::new(meta.len() as u32));
        }
        if lower_inst(b, env, &synths[si]) {
            terminated = true;
            break;
        }
        si += 1;
    }
    if !terminated {
        env.flush_reg_cache(b);
        b.ins().jump(skip_blk, &[]);
    }

    b.switch_to_block(skip_blk);
    env.reg_cache.entries.clear();
    env.lazy = saved_lazy;
    env.lazy.clear_uniques();
    let mut restored_tlb = saved_tlb;
    let rw: u32 = if env.addr_mask <= u64::from(u32::MAX) {
        4
    } else {
        8
    };
    for (offset, size) in body_written {
        invalidate_cached_reg(&mut restored_tlb, offset, size, rw);
    }
    env.tlb_cache = restored_tlb;
    run_len
}

fn body_writes_any_reg(body: &[OptOp], regs: &[(u32, u8)]) -> bool {
    body.iter().any(|&op| {
        op_dests(op).into_iter().flatten().any(|dst| {
            let OptDest::Reg { offset, size } = dst else {
                return false;
            };
            let end = offset.saturating_add(u32::from(size));
            regs.iter()
                .any(|&(ro, rs)| offset < ro.saturating_add(u32::from(rs)) && end > ro)
        })
    })
}

fn body_reads_prefix_uniques(prefix: &[OptOp], body: &[OptOp]) -> bool {
    let mut defs: Vec<(u32, u8)> = Vec::new();
    for &op in prefix {
        for dst in op_dests(op).into_iter().flatten() {
            if let OptDest::Unique { offset, size } = dst {
                defs.push((offset, size));
            }
        }
    }
    if defs.is_empty() {
        return false;
    }
    let hits = |operand: OptOperand| -> bool {
        let OptOperand::Unique { offset, size } = operand else {
            return false;
        };
        let end = offset.saturating_add(u32::from(size));
        defs.iter()
            .any(|&(doff, dsz)| offset < doff.saturating_add(u32::from(dsz)) && end > doff)
    };
    body.iter().any(|&op| match op {
        OptOp::Alu { lhs, rhs, .. } => hits(lhs) || rhs.is_some_and(hits),
        OptOp::SubPiece { src, .. } => hits(src),
        OptOp::LoadRam { addr, .. }
        | OptOp::LoadRamPair { addr, .. }
        | OptOp::LoadSpace { addr, .. } => hits(addr),
        OptOp::StoreRam { addr, val } | OptOp::StoreSpace { addr, val, .. } => {
            hits(addr) || hits(val)
        }
        OptOp::StoreRamPair { addr, lo, hi } => hits(addr) || hits(lo) || hits(hi),
        OptOp::StoreRamQuad { addr, words } => hits(addr) || words.iter().copied().any(hits),
        OptOp::ZeroCacheLine { addr } => hits(addr),
        OptOp::StoreRamSpan {
            addr,
            src_unique,
            byte_len,
        } => {
            let span_end = src_unique.saturating_add(u32::from(byte_len));
            hits(addr)
                || defs.iter().any(|&(doff, dsz)| {
                    src_unique < doff.saturating_add(u32::from(dsz)) && span_end > doff
                })
        }
        OptOp::DivRem { lhs, rhs, .. } | OptOp::UMulHi { lhs, rhs, .. } => hits(lhs) || hits(rhs),
        OptOp::UDiv128 { lo, hi, div, .. } | OptOp::SDiv128 { lo, hi, div, .. } => {
            hits(lo) || hits(hi) || hits(div)
        }
        OptOp::BailIfNonZero { cond } => hits(cond),
        OptOp::Float { lhs, rhs, .. } => hits(lhs) || rhs.is_some_and(hits),
        OptOp::FloatExt { a, b, c, .. } => hits(a) || b.is_some_and(hits) || c.is_some_and(hits),
        OptOp::VecFloat { kind, a, b, c, .. } => {
            let hits_v = |loc: crate::pcode_opt::VecLoc| match loc {
                crate::pcode_opt::VecLoc::Unique(uo) => defs.iter().any(|&(doff, dsz)| {
                    uo < doff.saturating_add(u32::from(dsz)) && uo.saturating_add(16) > doff
                }),
                crate::pcode_opt::VecLoc::Reg(_) => false,
            };
            (kind != crate::pcode_opt::VecFloatKind::Zero && hits_v(a))
                || b.is_some_and(hits_v)
                || c.is_some_and(hits_v)
        }
        OptOp::VecInt {
            kind,
            a,
            b,
            c,
            scalar,
            ..
        } => {
            let hits_v = |loc: crate::pcode_opt::VecLoc| match loc {
                crate::pcode_opt::VecLoc::Unique(uo) => defs.iter().any(|&(doff, dsz)| {
                    uo < doff.saturating_add(u32::from(dsz)) && uo.saturating_add(16) > doff
                }),
                crate::pcode_opt::VecLoc::Reg(_) => false,
            };
            let reads_a = !matches!(
                kind,
                crate::pcode_opt::VecIntKind::ZeroBank { .. }
                    | crate::pcode_opt::VecIntKind::ScalarToVecZero(_)
            ) && !(matches!(kind, crate::pcode_opt::VecIntKind::Splat(_))
                && scalar.is_some());
            (reads_a && hits_v(a))
                || b.is_some_and(hits_v)
                || c.is_some_and(hits_v)
                || scalar.is_some_and(hits)
        }
        OptOp::VecMem {
            is_store,
            addr,
            lo,
            hi,
        } => {
            let hits_v = |loc: crate::pcode_opt::VecLoc| match loc {
                crate::pcode_opt::VecLoc::Unique(uo) => defs.iter().any(|&(doff, dsz)| {
                    uo < doff.saturating_add(u32::from(dsz)) && uo.saturating_add(16) > doff
                }),
                crate::pcode_opt::VecLoc::Reg(_) => false,
            };
            hits(addr) || (is_store && (hits_v(lo) || hi.is_some_and(hits_v)))
        }
        OptOp::CBranch { cond, .. } => hits(cond),
        OptOp::BranchInd { target } => hits(target),
        OptOp::ArmBranchInd { target, tmode, .. } => hits(target) || hits(tmode),
        OptOp::CsrAccess { val, .. } | OptOp::FastSysreg { val, .. } => val.is_some_and(hits),
        OptOp::RvvOp { scalar, .. } => scalar.is_some_and(hits),
        OptOp::AvxGather { base_addr, .. } => hits(base_addr),
        OptOp::Branch { .. } | OptOp::CallOtherInline { .. } => false,
    })
}

#[derive(Clone, Copy)]
struct SimpleLoad4 {
    base_reg: u32,
    disp: i64,
    dst_off: u32,
    dst_size: u8,
    sign_ext: bool,
}

#[derive(Clone, Copy)]
struct SimpleStore4 {
    base_reg: u32,
    disp: i64,
    val: OptOperand,
}

#[inline]
fn addr_width_of(addr_mask: u64) -> u8 {
    if addr_mask <= u64::from(u32::MAX) {
        4
    } else {
        8
    }
}

#[inline]
fn sign_disp(value: u64, aw: u8) -> i64 {
    if aw == 4 {
        i64::from(value as i32)
    } else {
        value as i64
    }
}

fn parse_addr_calc(op: OptOp, aw: u8) -> Option<(u32, u32, i64)> {
    let OptOp::Alu {
        op: code,
        dst: OptDest::Unique { offset: uo, size },
        lhs,
        rhs,
    } = op
    else {
        return None;
    };
    if size != aw {
        return None;
    }
    match (code, lhs, rhs) {
        (PcodeOp::Copy | PcodeOp::IntZExt, OptOperand::Reg { offset, size: ls }, None)
            if ls == aw =>
        {
            Some((uo, offset, 0))
        }
        (
            PcodeOp::IntAdd,
            OptOperand::Reg { offset, size: ls },
            Some(OptOperand::Const { value, size: cs }),
        ) if ls == aw && cs == aw => Some((uo, offset, sign_disp(value, aw))),
        (
            PcodeOp::IntAdd,
            OptOperand::Const { value, size: cs },
            Some(OptOperand::Reg { offset, size: rs }),
        ) if rs == aw && cs == aw => Some((uo, offset, sign_disp(value, aw))),
        (
            PcodeOp::IntSub,
            OptOperand::Reg { offset, size: ls },
            Some(OptOperand::Const { value, size: cs }),
        ) if ls == aw && cs == aw => Some((uo, offset, sign_disp(value, aw).checked_neg()?)),
        (PcodeOp::Copy, OptOperand::Reg { offset, size: ls }, None) if ls == aw => {
            Some((uo, offset, 0))
        }
        _ => None,
    }
}

fn resolve_addr_op(addr: OptOperand, calc: Option<(u32, u32, i64)>, aw: u8) -> Option<(u32, i64)> {
    match addr {
        OptOperand::Reg { offset, size } if size == aw && calc.is_none() => Some((offset, 0)),
        OptOperand::Unique { offset, size } if size == aw => {
            let (uo, base, disp) = calc?;
            (uo == offset).then_some((base, disp))
        }
        _ => None,
    }
}

fn parse_simple_load4(ops: &[OptOp], aw: u8) -> Option<SimpleLoad4> {
    let (calc, ld_idx) = match ops.first().copied()? {
        OptOp::LoadRam { .. } => (None, 0usize),
        first => (Some(parse_addr_calc(first, aw)?), 1usize),
    };
    let OptOp::LoadRam { dst, addr } = *ops.get(ld_idx)? else {
        return None;
    };
    if dst.size() != 4 {
        return None;
    }
    let (base_reg, disp) = resolve_addr_op(addr, calc, aw)?;
    let tail = &ops[ld_idx + 1..];
    match (dst, tail) {
        (OptDest::Reg { offset, size: 4 }, []) => Some(SimpleLoad4 {
            base_reg,
            disp,
            dst_off: offset,
            dst_size: 4,
            sign_ext: false,
        }),
        (
            OptDest::Reg { offset, size: 4 },
            [
                OptOp::Alu {
                    op: PcodeOp::IntZExt,
                    dst:
                        OptDest::Reg {
                            offset: d_off,
                            size: 8,
                        },
                    lhs:
                        OptOperand::Reg {
                            offset: l_off,
                            size: 4,
                        },
                    rhs: None,
                },
            ],
        ) if *d_off == offset && *l_off == offset => Some(SimpleLoad4 {
            base_reg,
            disp,
            dst_off: offset,
            dst_size: 8,
            sign_ext: false,
        }),
        (
            OptDest::Unique {
                offset: uo,
                size: 4,
            },
            [
                OptOp::Alu {
                    op: PcodeOp::Copy,
                    dst:
                        OptDest::Reg {
                            offset: d_off,
                            size: 4,
                        },
                    lhs:
                        OptOperand::Unique {
                            offset: luo,
                            size: 4,
                        },
                    rhs: None,
                },
                OptOp::Alu {
                    op: PcodeOp::IntZExt,
                    dst:
                        OptDest::Reg {
                            offset: z_off,
                            size: 8,
                        },
                    lhs:
                        OptOperand::Reg {
                            offset: zl_off,
                            size: 4,
                        },
                    rhs: None,
                },
            ],
        ) if *luo == uo && *z_off == *d_off && *zl_off == *d_off => Some(SimpleLoad4 {
            base_reg,
            disp,
            dst_off: *d_off,
            dst_size: 8,
            sign_ext: false,
        }),
        (
            OptDest::Unique {
                offset: uo,
                size: 4,
            },
            [
                OptOp::Alu {
                    op: code @ (PcodeOp::Copy | PcodeOp::IntZExt | PcodeOp::IntSExt),
                    dst:
                        OptDest::Reg {
                            offset: d_off,
                            size: d_sz @ (4 | 8),
                        },
                    lhs:
                        OptOperand::Unique {
                            offset: luo,
                            size: 4,
                        },
                    rhs: None,
                },
            ],
        ) if *luo == uo => Some(SimpleLoad4 {
            base_reg,
            disp,
            dst_off: *d_off,
            dst_size: *d_sz,
            sign_ext: *code == PcodeOp::IntSExt && *d_sz == 8,
        }),
        _ => None,
    }
}

fn parse_simple_store4(ops: &[OptOp], aw: u8) -> Option<SimpleStore4> {
    let OptOp::StoreRam { addr, val } = *ops.last()? else {
        return None;
    };
    if val.size() != 4 {
        return None;
    }
    let addr_uo = match addr {
        OptOperand::Unique { offset, size } if size == aw => Some(offset),
        _ => None,
    };
    let mut calc: Option<(u32, u32, i64)> = None;
    let mut sub_val: Option<(u32, OptOperand)> = None;
    for &op in &ops[..ops.len() - 1] {
        if calc.is_none()
            && let Some(c) = parse_addr_calc(op, aw)
            && addr_uo == Some(c.0)
        {
            calc = Some(c);
            continue;
        }
        if sub_val.is_none()
            && let OptOp::SubPiece {
                dst:
                    OptDest::Unique {
                        offset: uo,
                        size: 4,
                    },
                src: src @ OptOperand::Reg { size: 8, .. },
                byte_offset: 0,
            } = op
        {
            sub_val = Some((uo, src));
            continue;
        }
        if sub_val.is_none()
            && let OptOp::Alu {
                op: PcodeOp::Copy,
                dst:
                    OptDest::Unique {
                        offset: uo,
                        size: 4,
                    },
                lhs: src @ (OptOperand::Reg { size: 4, .. } | OptOperand::Const { size: 4, .. }),
                rhs: None,
            } = op
        {
            sub_val = Some((uo, src));
            continue;
        }
        return None;
    }
    let (base_reg, disp) = resolve_addr_op(addr, calc, aw)?;
    let resolved_val = match val {
        OptOperand::Reg { .. } | OptOperand::Const { .. } => val,
        OptOperand::Unique {
            offset: uo,
            size: 4,
        } => {
            let (sv_off, src) = sub_val?;
            if sv_off != uo {
                return None;
            }
            src
        }
        OptOperand::Unique { .. } => return None,
    };
    Some(SimpleStore4 {
        base_reg,
        disp,
        val: resolved_val,
    })
}

#[inline]
fn regs_overlap(o1: u32, s1: u8, o2: u32, s2: u8) -> bool {
    o1 < o2.saturating_add(u32::from(s2)) && o2 < o1.saturating_add(u32::from(s1))
}

#[inline]
fn emit_base_plus_disp(
    b: &mut FunctionBuilder<'_>,
    env: &mut LowerEnv,
    base_reg: u32,
    disp: i64,
    aw: u8,
) -> Value {
    let base = env.read_reg(b, base_reg, aw);
    let sum = if disp == 0 {
        base
    } else {
        b.ins().iadd_imm_s(base, disp)
    };
    if aw == 4 { mask_val(b, sum, 4) } else { sum }
}

#[inline]
fn emit_pair_range_hit(
    b: &mut FunctionBuilder<'_>,
    addr_lo: Value,
    cur_tag: Value,
    aw: u8,
) -> Value {
    if aw == 4 {
        // 32-bit guest `addr_lo` is zero-extended (`< 2^32`), while `TLB_INVALID_TAG == u64::MAX`
        // sets bits 32..63 so `addr_lo ^ cur_tag` is `>= 0xFFFF_FFFF_0000_0000` on invalid tags
        // and equals the 12-bit page offset iff `(addr_lo & !0xFFF) == cur_tag` on valid tags.
        let diff = b.ins().bxor(addr_lo, cur_tag);
        b.ins()
            .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, diff, 4096 - 8)
    } else {
        emit_tag_range_hit(b, addr_lo, 8, cur_tag).1
    }
}

/// Fuses two consecutive adjacent 4-byte `LoadRam` or `StoreRam` instructions sharing the same
/// base register (`disp_hi == disp_lo + 4`), or a 3-instruction `Load4 [r]; pure_alu; Load4 [r, #4]!`
/// sequence (such as ARM pre-indexed bubble-sort loops), into a single 8-byte MRU-checked fast
/// path with a cold unfused fallback preserving exact fault PC, undo, and SMC semantics.
pub(crate) fn try_lower_adj_mem_pair(
    b: &mut FunctionBuilder<'_>,
    env: &mut LowerEnv,
    insts: &[OptInst],
    start: usize,
    stop: usize,
    dead_after_stop: Option<&FastSet<u32>>,
    mut inst_meta: Option<&mut Vec<(u64, u16)>>,
) -> usize {
    if env.shadow.is_some() || stop.saturating_sub(start) < 2 {
        return 0;
    }
    if stop.saturating_sub(start) >= 3
        && let Some(n) = try_lower_load_alu_wb_load(
            b,
            env,
            insts,
            start,
            stop,
            dead_after_stop,
            inst_meta.as_deref_mut(),
        )
    {
        return n;
    }
    let (i0, i1) = (&insts[start], &insts[start + 1]);
    if i0.next_ctx_w0 != i1.next_ctx_w0 {
        return 0;
    }
    let (OptInstKind::Ops { ops: ops0, .. }, OptInstKind::Ops { ops: ops1, .. }) =
        (&i0.kind, &i1.kind)
    else {
        return 0;
    };
    let aw = addr_width_of(env.addr_mask);

    if let (MruTlb::Read { tag, addend } | MruTlb::Rw { tag, addend, .. }, Some(l0), Some(l1)) = (
        env.mru_tlb,
        parse_simple_load4(ops0, aw),
        parse_simple_load4(ops1, aw),
    ) && l0.base_reg == l1.base_reg
        && !regs_overlap(l0.dst_off, l0.dst_size, l0.base_reg, aw)
        && !regs_overlap(l0.dst_off, l0.dst_size, l1.dst_off, l1.dst_size)
        && !env.lazy.has_reg_overlap(l0.dst_off, l0.dst_size)
        && !env.lazy.has_reg_overlap(l1.dst_off, l1.dst_size)
    {
        let diff = l1.disp.checked_sub(l0.disp);
        if matches!(diff, Some(4 | -4)) {
            let lo_first = diff == Some(4);
            let disp_lo = if lo_first { l0.disp } else { l1.disp };
            if let Some(meta) = inst_meta.as_deref_mut() {
                meta.push((i0.pc, i0.insn_index));
                b.set_srcloc(SourceLoc::new(meta.len() as u32));
            }
            let addr_lo = emit_base_plus_disp(b, env, l0.base_reg, disp_lo, aw);
            env.flush_reg_cache(b);
            let cur_tag = b.use_var(tag);
            let hit = emit_pair_range_hit(b, addr_lo, cur_tag, aw);
            let fast_blk = b.create_block();
            let slow_blk = b.create_block();
            b.set_cold_block(slow_blk);
            let done_blk = b.create_block();
            let saved_lazy = env.lazy.clone();
            let saved_tlb = env.tlb_cache.clone();
            b.ins().brif(hit, fast_blk, &[], slow_blk, &[]);

            b.switch_to_block(fast_blk);
            let cur_add = b.use_var(addend);
            let gptr = cast_u64_to_ptr(b, addr_lo, env.ptr_ty);
            let host_ptr = b.ins().iadd(gptr, cur_add);
            // Emit two 4-byte loads under the shared 8-byte TLB check so a preceding 8-byte
            // store shifted by 4 bytes (e.g. bubble-sort swap) forwards cleanly on x86_64/ARM
            // without triggering a partial-overlap store-to-load forwarding stall.
            let v_lo_u32 = b.ins().uload32(env.flags.mem, host_ptr, 0);
            let v_hi_u32 = b.ins().uload32(env.flags.mem, host_ptr, 4);
            let (raw0, raw1) = if lo_first {
                (v_lo_u32, v_hi_u32)
            } else {
                (v_hi_u32, v_lo_u32)
            };
            let w0 = if l0.sign_ext {
                sext_val(b, raw0, 4)
            } else {
                raw0
            };
            let w1 = if l1.sign_ext {
                sext_val(b, raw1, 4)
            } else {
                raw1
            };
            env.write_reg(b, l0.dst_off, l0.dst_size, w0);
            env.write_reg(b, l1.dst_off, l1.dst_size, w1);
            env.flush_reg_cache(b);
            b.ins().jump(done_blk, &[]);

            b.switch_to_block(slow_blk);
            let prev_cold = env.cold_mode;
            env.cold_mode = true;
            env.reg_cache.entries.clear();
            env.lazy = saved_lazy.clone();
            env.tlb_cache = saved_tlb;
            let t0 = lower_inst(b, env, i0);
            if !t0 {
                if let Some(meta) = inst_meta {
                    meta.push((i1.pc, i1.insn_index));
                    b.set_srcloc(SourceLoc::new(meta.len() as u32));
                }
                let _t1 = lower_inst(b, env, i1);
            }
            env.cold_mode = prev_cold;
            env.flush_reg_cache(b);
            b.ins().jump(done_blk, &[]);

            b.switch_to_block(done_blk);
            env.reg_cache.entries.clear();
            env.lazy = saved_lazy;
            env.tlb_cache.clear();
            return 2;
        }
    }

    if let (MruTlb::Write { tag, addend } | MruTlb::Rw { tag, addend, .. }, Some(s0), Some(s1)) = (
        env.mru_tlb,
        parse_simple_store4(ops0, aw),
        parse_simple_store4(ops1, aw),
    ) && s0.base_reg == s1.base_reg
    {
        let diff = s1.disp.checked_sub(s0.disp);
        if matches!(diff, Some(4 | -4)) {
            let lo_first = diff == Some(4);
            let disp_lo = if lo_first { s0.disp } else { s1.disp };
            if let Some(meta) = inst_meta.as_deref_mut() {
                meta.push((i0.pc, i0.insn_index));
                b.set_srcloc(SourceLoc::new(meta.len() as u32));
            }
            let addr_lo = emit_base_plus_disp(b, env, s0.base_reg, disp_lo, aw);
            let (op_lo, op_hi) = if lo_first {
                (s0.val, s1.val)
            } else {
                (s1.val, s0.val)
            };
            let raw_lo = read_operand(b, env, op_lo);
            let raw_hi = read_operand(b, env, op_hi);
            env.flush_reg_cache(b);
            let cur_tag = b.use_var(tag);
            let hit = emit_pair_range_hit(b, addr_lo, cur_tag, aw);
            let fast_blk = b.create_block();
            let slow_blk = b.create_block();
            b.set_cold_block(slow_blk);
            let done_blk = b.create_block();
            let saved_lazy = env.lazy.clone();
            let saved_tlb = env.tlb_cache.clone();
            b.ins().brif(hit, fast_blk, &[], slow_blk, &[]);

            b.switch_to_block(fast_blk);
            let cur_add = b.use_var(addend);
            let gptr = cast_u64_to_ptr(b, addr_lo, env.ptr_ty);
            let host_ptr = b.ins().iadd(gptr, cur_add);
            let _s0 = b.ins().istore32(env.flags.mem, raw_lo, host_ptr, 0);
            let _s1 = b.ins().istore32(env.flags.mem, raw_hi, host_ptr, 4);
            b.ins().jump(done_blk, &[]);

            b.switch_to_block(slow_blk);
            let prev_cold = env.cold_mode;
            env.cold_mode = true;
            env.reg_cache.entries.clear();
            env.lazy = saved_lazy.clone();
            env.tlb_cache = saved_tlb;
            let t0 = lower_inst(b, env, i0);
            if !t0 {
                if let Some(meta) = inst_meta {
                    meta.push((i1.pc, i1.insn_index));
                    b.set_srcloc(SourceLoc::new(meta.len() as u32));
                }
                let _t1 = lower_inst(b, env, i1);
            }
            env.cold_mode = prev_cold;
            env.flush_reg_cache(b);
            b.ins().jump(done_blk, &[]);

            b.switch_to_block(done_blk);
            env.reg_cache.entries.clear();
            env.lazy = saved_lazy;
            env.tlb_cache.clear();
            return 2;
        }
    }
    0
}

fn parse_wb_load4(ops: &[OptOp], aw: u8) -> Option<SimpleLoad4> {
    let OptOp::Alu {
        op: PcodeOp::IntAdd,
        dst: OptDest::Reg {
            offset: base_reg,
            size: ds,
        },
        lhs: OptOperand::Reg {
            offset: lo,
            size: ls,
        },
        rhs: Some(OptOperand::Const { value: 4, size: cs }),
    } = *ops.first()?
    else {
        return None;
    };
    if ds != aw || lo != base_reg || ls != aw || cs != aw {
        return None;
    }
    let ld = parse_simple_load4(&ops[1..], aw)?;
    (ld.base_reg == base_reg && ld.disp == 0).then_some(ld)
}

fn extract_live_mid_alu(
    ops: &[OptOp],
    dead_after: &FastSet<u32>,
    forbidden: &[(u32, u8)],
    lazy: &crate::tier2_lazy::LazyFlags,
) -> Option<(PcodeOp, OptDest, OptOperand, Option<OptOperand>)> {
    let mut live_op: Option<(PcodeOp, OptDest, OptOperand, Option<OptOperand>)> = None;
    for &op in ops {
        match op {
            OptOp::Alu {
                op: code,
                dst,
                lhs,
                rhs,
            } => {
                if let OptDest::Reg { offset, size } = dst {
                    let all_dead = (0..u32::from(size)).all(|b| {
                        offset
                            .checked_add(b)
                            .is_some_and(|byte| dead_after.contains(&byte))
                    });
                    if all_dead {
                        continue;
                    }
                    if live_op.is_some()
                        || lazy.has_reg_overlap(offset, size)
                        || forbidden
                            .iter()
                            .any(|&(fo, fs)| regs_overlap(offset, size, fo, fs))
                    {
                        return None;
                    }
                    let op_ok = |operand: OptOperand| match operand {
                        OptOperand::Const { .. } => true,
                        OptOperand::Reg {
                            offset: ro,
                            size: rs,
                        } => {
                            !lazy.has_reg_overlap(ro, rs)
                                && !forbidden
                                    .iter()
                                    .any(|&(fo, fs)| regs_overlap(ro, rs, fo, fs))
                        }
                        OptOperand::Unique { .. } => false,
                    };
                    if !op_ok(lhs) || rhs.is_some_and(|r| !op_ok(r)) {
                        return None;
                    }
                    live_op = Some((code, dst, lhs, rhs));
                }
            }
            OptOp::SubPiece {
                dst: OptDest::Unique { .. },
                ..
            } => {}
            _ => return None,
        }
    }
    live_op
}

fn try_lower_load_alu_wb_load(
    b: &mut FunctionBuilder<'_>,
    env: &mut LowerEnv,
    insts: &[OptInst],
    start: usize,
    stop: usize,
    dead_after_stop: Option<&FastSet<u32>>,
    mut inst_meta: Option<&mut Vec<(u64, u16)>>,
) -> Option<usize> {
    let (MruTlb::Read { tag, addend } | MruTlb::Rw { tag, addend, .. }) = env.mru_tlb else {
        return None;
    };
    let (i0, i1, i2) = (&insts[start], &insts[start + 1], &insts[start + 2]);
    if i0.next_ctx_w0 != i1.next_ctx_w0 || i0.next_ctx_w0 != i2.next_ctx_w0 {
        return None;
    }
    let (
        OptInstKind::Ops { ops: ops0, .. },
        OptInstKind::Ops {
            ops: ops1,
            has_store: hs1,
            may_fault: mf1,
            ..
        },
        OptInstKind::Ops { ops: ops2, .. },
    ) = (&i0.kind, &i1.kind, &i2.kind)
    else {
        return None;
    };
    if *hs1 || *mf1 || is_inst_intra_branch(ops1) {
        return None;
    }
    let aw = addr_width_of(env.addr_mask);
    let l0 = parse_simple_load4(ops0, aw)?;
    let l2 = parse_wb_load4(ops2, aw)?;
    if l0.base_reg != l2.base_reg
        || l0.disp != 0
        || regs_overlap(l0.dst_off, l0.dst_size, l0.base_reg, aw)
        || regs_overlap(l2.dst_off, l2.dst_size, l0.base_reg, aw)
        || regs_overlap(l0.dst_off, l0.dst_size, l2.dst_off, l2.dst_size)
        || env.lazy.has_reg_overlap(l0.dst_off, l0.dst_size)
        || env.lazy.has_reg_overlap(l2.dst_off, l2.dst_size)
        || env.lazy.has_reg_overlap(l0.base_reg, aw)
    {
        return None;
    }
    let dead_set = if start + 3 == stop {
        dead_after_stop?
    } else {
        return None;
    };
    let forbidden = [
        (l0.base_reg, aw),
        (l0.dst_off, l0.dst_size),
        (l2.dst_off, l2.dst_size),
    ];
    let (mid_op, mid_dst, mid_lhs, mid_rhs) =
        extract_live_mid_alu(ops1, dead_set, &forbidden, &env.lazy)?;

    if let Some(meta) = inst_meta.as_deref_mut() {
        meta.push((i0.pc, i0.insn_index));
        b.set_srcloc(SourceLoc::new(meta.len() as u32));
    }
    let base_val = env.read_reg(b, l0.base_reg, aw);
    let addr_lo = if aw == 4 {
        mask_val(b, base_val, 4)
    } else {
        base_val
    };
    env.flush_reg_cache(b);
    let cur_tag = b.use_var(tag);
    let (_t, hit) = emit_tag_range_hit(b, addr_lo, 8, cur_tag);
    let fast_blk = b.create_block();
    let slow_blk = b.create_block();
    b.set_cold_block(slow_blk);
    let done_blk = b.create_block();
    let saved_lazy = env.lazy.clone();
    let saved_tlb = env.tlb_cache.clone();
    b.ins().brif(hit, fast_blk, &[], slow_blk, &[]);

    b.switch_to_block(fast_blk);
    let cur_add = b.use_var(addend);
    let gptr = cast_u64_to_ptr(b, addr_lo, env.ptr_ty);
    let host_ptr = b.ins().iadd(gptr, cur_add);
    let v0_u32 = b.ins().uload32(env.flags.mem, host_ptr, 0);
    let v1_u32 = b.ins().uload32(env.flags.mem, host_ptr, 4);
    let w0 = if l0.sign_ext {
        sext_val(b, v0_u32, 4)
    } else {
        v0_u32
    };
    let w2 = if l2.sign_ext {
        sext_val(b, v1_u32, 4)
    } else {
        v1_u32
    };
    let next_base_raw = b.ins().iadd_imm_s(addr_lo, 4);
    let next_base = if aw == 4 {
        mask_val(b, next_base_raw, 4)
    } else {
        next_base_raw
    };
    let mid_res = emit_alu(b, env, mid_op, mid_dst.size(), mid_lhs, mid_rhs);
    env.write_reg(b, l0.dst_off, l0.dst_size, w0);
    write_dest(b, env, mid_dst, mid_res);
    env.write_reg(b, l0.base_reg, aw, next_base);
    env.write_reg(b, l2.dst_off, l2.dst_size, w2);
    env.flush_reg_cache(b);
    b.ins().jump(done_blk, &[]);

    b.switch_to_block(slow_blk);
    let prev_cold = env.cold_mode;
    env.cold_mode = true;
    env.reg_cache.entries.clear();
    env.lazy = saved_lazy.clone();
    env.tlb_cache = saved_tlb;
    for inst in [i0, i1, i2] {
        if let Some(meta) = inst_meta.as_deref_mut() {
            meta.push((inst.pc, inst.insn_index));
            b.set_srcloc(SourceLoc::new(meta.len() as u32));
        }
        if lower_inst(b, env, inst) {
            break;
        }
    }
    env.cold_mode = prev_cold;
    env.lazy.drop_dead_bytes(dead_set);
    env.flush_reg_cache(b);
    b.ins().jump(done_blk, &[]);

    b.switch_to_block(done_blk);
    env.reg_cache.entries.clear();
    env.lazy = saved_lazy;
    env.tlb_cache.clear();
    Some(3)
}
