//! Pre-JIT P-Code lowering helper, constant folding, undo-slot collection, and byte-level
//! dead-store elimination passes (split from [`crate::pcode_opt`] for readability).

use gndli_core::{FastMap, new_fast_map};

use gndli_core::{AddressSpaceId, AddressSpaceKind, Varnode};
use gndli_sleigh::{IsaInfo, PcodeInst, PcodeOp};

use crate::pcode_opt::{
    BranchTarget, MAX_UNDO_SLOTS, OptDest, OptOp, OptOperand, UndoSlot, is_scalar_size, map_dest,
    map_operand, sext_to_i64, width_mask,
};

pub(crate) use crate::direct_ram::simd_callother::apply_x86_shift_of_fixup;
pub(crate) use crate::direct_ram::wide16::is_jit_noop_callother_for_mode;

pub(crate) struct InstLowerCtx<'a> {
    pub(crate) op_count: usize,
    pub(crate) inst_pc: u64,
    pub(crate) inst_next: u64,
    pub(crate) code_space: AddressSpaceId,
    pub(crate) isa: &'a IsaInfo,
    pub(crate) comps: &'a [UniqueComponent],
    pub(crate) addr_mask: u64,
    pub(crate) is_last: bool,
    pub(crate) is_arm: bool,
    pub(crate) allow_div_rem: bool,
}

pub(crate) fn lower_one_op(
    ctx: &InstLowerCtx<'_>,
    op_idx: usize,
    pinst: &PcodeInst,
    min_regs: &mut usize,
) -> Result<OptOp, &'static str> {
    let op = pinst.op;
    match op {
        PcodeOp::Copy
        | PcodeOp::Int2Comp
        | PcodeOp::IntNegate
        | PcodeOp::IntZExt
        | PcodeOp::IntSExt
        | PcodeOp::BoolNegate
        | PcodeOp::PopCount
        | PcodeOp::LzCount => {
            if pinst.inputs.len() != 1 {
                return Err("unary op expects 1 input");
            }
            let dst_vn = pinst.output.ok_or("unary op missing output")?;
            let dst = map_dest(dst_vn, ctx.isa, ctx.comps, min_regs)?;
            let lhs = map_operand(pinst.inputs[0], ctx.isa, ctx.comps, min_regs)?;
            Ok(OptOp::Alu {
                op,
                dst,
                lhs,
                rhs: None,
            })
        }
        PcodeOp::IntAdd
        | PcodeOp::IntSub
        | PcodeOp::IntAnd
        | PcodeOp::IntOr
        | PcodeOp::IntXor
        | PcodeOp::IntEqual
        | PcodeOp::IntNotEqual
        | PcodeOp::IntLess
        | PcodeOp::IntLessEqual
        | PcodeOp::IntSLess
        | PcodeOp::IntSLessEqual
        | PcodeOp::IntCarry
        | PcodeOp::IntSCarry
        | PcodeOp::IntSBorrow
        | PcodeOp::IntLeft
        | PcodeOp::IntRight
        | PcodeOp::IntSRight
        | PcodeOp::IntMult
        | PcodeOp::BoolXor
        | PcodeOp::BoolAnd
        | PcodeOp::BoolOr
        | PcodeOp::Piece => {
            if pinst.inputs.len() != 2 {
                return Err("binary op expects 2 inputs");
            }
            let dst_vn = pinst.output.ok_or("binary op missing output")?;
            let dst = map_dest(dst_vn, ctx.isa, ctx.comps, min_regs)?;
            let lhs = map_operand(pinst.inputs[0], ctx.isa, ctx.comps, min_regs)?;
            let rhs = map_operand(pinst.inputs[1], ctx.isa, ctx.comps, min_regs)?;
            Ok(OptOp::Alu {
                op,
                dst,
                lhs,
                rhs: Some(rhs),
            })
        }
        PcodeOp::IntDiv | PcodeOp::IntSDiv | PcodeOp::IntRem | PcodeOp::IntSRem => {
            if !ctx.allow_div_rem {
                return Err("div/rem disabled");
            }
            if pinst.inputs.len() != 2 {
                return Err("div/rem expects 2 inputs");
            }
            let dst_vn = pinst.output.ok_or("div/rem missing output")?;
            let dst = map_dest(dst_vn, ctx.isa, ctx.comps, min_regs)?;
            let lhs = map_operand(pinst.inputs[0], ctx.isa, ctx.comps, min_regs)?;
            let rhs = map_operand(pinst.inputs[1], ctx.isa, ctx.comps, min_regs)?;
            Ok(OptOp::DivRem { op, dst, lhs, rhs })
        }
        PcodeOp::SubPiece => {
            if pinst.inputs.len() != 2 {
                return Err("SubPiece expects 2 inputs");
            }
            let dst_vn = pinst.output.ok_or("SubPiece missing output")?;
            let off_vn = pinst.inputs[1];
            if off_vn.space != ctx.isa.const_space {
                return Err("SubPiece offset must be constant");
            }
            let src_vn = pinst.inputs[0];
            let byte_off = match u8::try_from(off_vn.offset) {
                Ok(v) => v,
                Err(_err) => return Err("SubPiece offset exceeds u8"),
            };
            let dst = map_dest(dst_vn, ctx.isa, ctx.comps, min_regs)?;
            if is_scalar_size(src_vn.size) {
                let src = map_operand(src_vn, ctx.isa, ctx.comps, min_regs)?;
                Ok(OptOp::SubPiece {
                    dst,
                    src,
                    byte_offset: byte_off,
                })
            } else {
                // Allow slicing a scalar lane directly out of a wide LE register/unique varnode.
                let slice_end = u64::from(byte_off).saturating_add(u64::from(dst_vn.size));
                if slice_end <= u64::from(src_vn.size)
                    && (src_vn.space == ctx.isa.register_space
                        || src_vn.space == ctx.isa.unique_space)
                {
                    let slice_vn = Varnode {
                        space: src_vn.space,
                        offset: src_vn.offset.saturating_add(u64::from(byte_off)),
                        size: dst_vn.size,
                    };
                    let src = map_operand(slice_vn, ctx.isa, ctx.comps, min_regs)?;
                    Ok(OptOp::Alu {
                        op: PcodeOp::Copy,
                        dst,
                        lhs: src,
                        rhs: None,
                    })
                } else {
                    Err("SubPiece of wide varnode out of bounds")
                }
            }
        }
        PcodeOp::Load => {
            if pinst.inputs.len() != 2 {
                return Err("Load expects 2 inputs");
            }
            let space = pinst.target_space.ok_or("Load missing target_space")?;
            let dst_vn = pinst.output.ok_or("Load missing output")?;
            let dst = map_dest(dst_vn, ctx.isa, ctx.comps, min_regs)?;
            let addr = map_operand(pinst.inputs[1], ctx.isa, ctx.comps, min_regs)?;
            let wordsize = ctx.isa.space(space).map_or(1, |sp| sp.wordsize);
            if space == ctx.isa.default_space && wordsize == 1 {
                Ok(OptOp::LoadRam { dst, addr })
            } else {
                Ok(OptOp::LoadSpace { dst, space, addr })
            }
        }
        PcodeOp::Store => {
            if pinst.inputs.len() != 3 {
                return Err("Store expects 3 inputs");
            }
            let space = pinst.target_space.ok_or("Store missing target_space")?;
            let addr = map_operand(pinst.inputs[1], ctx.isa, ctx.comps, min_regs)?;
            let val = map_operand(pinst.inputs[2], ctx.isa, ctx.comps, min_regs)?;
            let wordsize = ctx.isa.space(space).map_or(1, |sp| sp.wordsize);
            if space == ctx.isa.default_space && wordsize == 1 {
                Ok(OptOp::StoreRam { addr, val })
            } else {
                Ok(OptOp::StoreSpace { space, addr, val })
            }
        }
        PcodeOp::Branch => {
            let target_vn = *pinst.inputs.first().ok_or("Branch missing target")?;
            let target = resolve_branch_target(ctx, op_idx, target_vn, false)?;
            Ok(OptOp::Branch { target })
        }
        PcodeOp::CBranch => {
            if pinst.inputs.len() < 2 {
                return Err("CBranch missing condition");
            }
            let target = resolve_branch_target(ctx, op_idx, pinst.inputs[0], true)?;
            let cond = map_operand(pinst.inputs[1], ctx.isa, ctx.comps, min_regs)?;
            // On AArch64, a mid-block terminal external `CBranch` only appears inside a paired
            // `ld{a}x{r,p}..st{l}x{r,p}` block whose load omitted arming `cpu.exclusive`. Bail to
            // Tier-0 when taken so `JitEngine` arms `cpu.exclusive` before stepping the branch
            // (preserving exact ARMv8 monitor semantics on diamonds and arbitrary targets).
            if ctx.isa.arch == gndli_core::ArchId::Aarch64
                && !ctx.is_last
                && op_idx + 1 == ctx.op_count
                && matches!(target, BranchTarget::ExternalPc(_))
            {
                return Ok(OptOp::BailIfNonZero { cond });
            }
            Ok(OptOp::CBranch { target, cond })
        }
        PcodeOp::Call => {
            if !ctx.is_last {
                return Err("mid-block Call");
            }
            let target_vn = *pinst.inputs.first().ok_or("Call missing target")?;
            if target_vn.space != ctx.code_space {
                return Err("Call target outside code space");
            }
            Ok(OptOp::Branch {
                target: BranchTarget::ExternalPc(target_vn.offset & ctx.addr_mask),
            })
        }
        PcodeOp::BranchInd | PcodeOp::CallInd | PcodeOp::Return => {
            if !ctx.is_last {
                return Err("mid-block indirect transfer");
            }
            if ctx.is_arm {
                return Err("ARM/Thumb interworking indirect transfer");
            }
            let target_vn = *pinst
                .inputs
                .first()
                .ok_or("indirect branch missing target")?;
            let target = map_operand(target_vn, ctx.isa, ctx.comps, min_regs)?;
            Ok(OptOp::BranchInd { target })
        }
        PcodeOp::CallOther => Err("CallOther userop"),
        PcodeOp::Insert | PcodeOp::ZPull | PcodeOp::SPull => Err("bitfield op"),
        _ => Err("floating-point or unsupported op"),
    }
}

fn resolve_branch_target(
    ctx: &InstLowerCtx<'_>,
    op_idx: usize,
    target_vn: Varnode,
    is_cbranch: bool,
) -> Result<BranchTarget, &'static str> {
    let is_const = ctx
        .isa
        .space(target_vn.space)
        .is_some_and(|sp| sp.kind == AddressSpaceKind::Constant)
        || target_vn.space == ctx.isa.const_space;
    if is_const {
        let bits = target_vn.size.clamp(1, 8) * 8;
        let delta = if bits == 64 {
            target_vn.offset as i64
        } else {
            let shift = 64 - bits;
            ((target_vn.offset << shift) as i64) >> shift
        };
        let resolved = i128::from(op_idx as u64) + i128::from(delta);
        if resolved <= i128::from(op_idx as u64) || resolved > i128::from(ctx.op_count as u64) {
            return Err("backward or out-of-range intra-op branch");
        }
        return Ok(BranchTarget::IntraOp(resolved as usize));
    }
    if target_vn.space != ctx.code_space {
        return Err("branch target outside code space");
    }
    let pc = target_vn.offset & ctx.addr_mask;
    // Handle SLEIGH intra-instruction `goto inst_next` (e.g. x86 `cmovcc`, ARM `IT`).
    if op_idx + 1 < ctx.op_count && pc == ctx.inst_next {
        return Ok(BranchTarget::IntraOp(ctx.op_count));
    }
    if op_idx + 1 < ctx.op_count && pc == ctx.inst_pc {
        return Err("intra-instruction loop to inst_start");
    }
    // Permit terminal conditional early-exit branches inside multi-instruction paired LL/SC blocks.
    if !ctx.is_last && !(is_cbranch && op_idx + 1 == ctx.op_count) {
        return Err("mid-block external branch");
    }
    Ok(BranchTarget::ExternalPc(pc))
}

/// Evaluates a scalar P-Code ALU op on constant operands for constant folding.
#[must_use]
pub fn eval_const_alu(
    op: PcodeOp,
    dst_size: u8,
    lhs: u64,
    lhs_size: u8,
    rhs: Option<(u64, u8)>,
) -> Option<u64> {
    let dmask = width_mask(dst_size);
    let lmask = width_mask(lhs_size);
    let a = lhs & lmask;
    let res = match op {
        PcodeOp::Copy | PcodeOp::IntZExt => a & dmask,
        PcodeOp::IntSExt => (sext_to_i64(a, lhs_size) as u64) & dmask,
        PcodeOp::Int2Comp => a.wrapping_neg() & dmask,
        PcodeOp::IntNegate => (!a) & dmask,
        PcodeOp::BoolNegate => u64::from(a == 0) & dmask,
        PcodeOp::PopCount => u64::from(a.count_ones()) & dmask,
        PcodeOp::LzCount => {
            let lbits = u32::from(lhs_size) * 8;
            u64::from(a.leading_zeros().saturating_sub(64 - lbits)) & dmask
        }
        _ => {
            let (rv, rsize) = rhs?;
            let rmask = width_mask(rsize);
            let b = rv & rmask;
            let lbits = u32::from(lhs_size) * 8;
            let sign = 1u64 << (lbits - 1);
            match op {
                PcodeOp::IntAdd => a.wrapping_add(b) & dmask,
                PcodeOp::IntSub => a.wrapping_sub(b) & dmask,
                PcodeOp::IntAnd => (a & b) & dmask,
                PcodeOp::IntOr => (a | b) & dmask,
                PcodeOp::IntXor => (a ^ b) & dmask,
                PcodeOp::IntMult => a.wrapping_mul(b) & dmask,
                PcodeOp::IntEqual => u64::from(a == b) & dmask,
                PcodeOp::IntNotEqual => u64::from(a != b) & dmask,
                PcodeOp::IntLess => u64::from(a < b) & dmask,
                PcodeOp::IntLessEqual => u64::from(a <= b) & dmask,
                PcodeOp::IntSLess => {
                    u64::from(sext_to_i64(a, lhs_size) < sext_to_i64(b, rsize)) & dmask
                }
                PcodeOp::IntSLessEqual => {
                    u64::from(sext_to_i64(a, lhs_size) <= sext_to_i64(b, rsize)) & dmask
                }
                PcodeOp::IntCarry => u64::from((a.wrapping_add(b) & lmask) < a) & dmask,
                PcodeOp::IntSCarry => {
                    let sum = a.wrapping_add(b) & lmask;
                    u64::from(((a ^ sum) & (b ^ sum) & sign) != 0) & dmask
                }
                PcodeOp::IntSBorrow => {
                    let diff = a.wrapping_sub(b) & lmask;
                    u64::from(((a ^ b) & (a ^ diff) & sign) != 0) & dmask
                }
                PcodeOp::IntLeft => {
                    if b >= u64::from(lbits) {
                        0
                    } else {
                        (a << b) & dmask
                    }
                }
                PcodeOp::IntRight => {
                    if b >= u64::from(lbits) {
                        0
                    } else {
                        (a >> b) & dmask
                    }
                }
                PcodeOp::IntSRight => {
                    let sa = sext_to_i64(a, lhs_size);
                    if b >= u64::from(lbits) {
                        if sa < 0 { dmask } else { 0 }
                    } else {
                        ((sa >> b) as u64) & dmask
                    }
                }
                PcodeOp::BoolAnd => u64::from(a != 0 && b != 0) & dmask,
                PcodeOp::BoolOr => u64::from(a != 0 || b != 0) & dmask,
                PcodeOp::BoolXor => u64::from((a != 0) != (b != 0)) & dmask,
                PcodeOp::Piece => {
                    let shift = u32::from(rsize) * 8;
                    if shift >= 64 {
                        b & dmask
                    } else {
                        ((a << shift) | b) & dmask
                    }
                }
                _ => return None,
            }
        }
    };
    Some(res)
}

/// Folds trivial constant expressions over `unique` temporaries inside a single straight-line
/// instruction (skipped whenever intra-instruction branches could merge values).
pub(crate) fn fold_unique_constants(ops: &mut [OptOp], has_intra_branch: bool) {
    if has_intra_branch {
        return;
    }
    let mut consts: FastMap<(u32, u8), u64> = new_fast_map();
    let subst = |operand: OptOperand, map: &FastMap<(u32, u8), u64>| -> OptOperand {
        match operand {
            OptOperand::Unique { offset, size } => map
                .get(&(offset, size))
                .map_or(operand, |&value| OptOperand::Const { value, size }),
            other => other,
        }
    };
    let kill_unique = |off: u32, sz: u8, map: &mut FastMap<(u32, u8), u64>| {
        let end = off.saturating_add(u32::from(sz));
        map.retain(|&(koff, ksz), _| {
            let kend = koff.saturating_add(u32::from(ksz));
            kend <= off || koff >= end
        });
    };

    for op in ops.iter_mut() {
        match op {
            OptOp::Alu {
                op: opcode,
                dst,
                lhs,
                rhs,
            } => {
                *lhs = subst(*lhs, &consts);
                if let Some(r) = rhs.as_mut() {
                    *r = subst(*r, &consts);
                }
                let folded = match (*lhs, *rhs) {
                    (OptOperand::Const { value, size }, None) => {
                        eval_const_alu(*opcode, dst.size(), value, size, None)
                    }
                    (
                        OptOperand::Const {
                            value: lv,
                            size: ls,
                        },
                        Some(OptOperand::Const {
                            value: rv,
                            size: rs,
                        }),
                    ) => eval_const_alu(*opcode, dst.size(), lv, ls, Some((rv, rs))),
                    _ => None,
                };
                if let OptDest::Unique { offset, size } = *dst {
                    kill_unique(offset, size, &mut consts);
                    if let Some(val) = folded {
                        consts.insert((offset, size), val);
                        *opcode = PcodeOp::Copy;
                        *lhs = OptOperand::Const { value: val, size };
                        *rhs = None;
                    }
                } else if let Some(val) = folded {
                    *opcode = PcodeOp::Copy;
                    *lhs = OptOperand::Const {
                        value: val,
                        size: dst.size(),
                    };
                    *rhs = None;
                }
            }
            OptOp::SubPiece {
                dst,
                src,
                byte_offset,
            } => {
                *src = subst(*src, &consts);
                if let OptOperand::Const { value, size } = *src {
                    let shift = u32::from(*byte_offset) * 8;
                    let val = if shift >= 64 {
                        0
                    } else {
                        ((value & width_mask(size)) >> shift) & width_mask(dst.size())
                    };
                    let d = *dst;
                    *op = OptOp::Alu {
                        op: PcodeOp::Copy,
                        dst: d,
                        lhs: OptOperand::Const {
                            value: val,
                            size: d.size(),
                        },
                        rhs: None,
                    };
                    if let OptDest::Unique { offset, size: dsz } = d {
                        kill_unique(offset, dsz, &mut consts);
                        consts.insert((offset, dsz), val);
                    }
                } else if let OptDest::Unique { offset, size } = *dst {
                    kill_unique(offset, size, &mut consts);
                }
            }
            OptOp::LoadRam { dst, addr } | OptOp::LoadSpace { dst, addr, .. } => {
                *addr = subst(*addr, &consts);
                if let OptDest::Unique { offset, size } = *dst {
                    kill_unique(offset, size, &mut consts);
                }
            }
            OptOp::LoadRamPair {
                addr,
                dst_lo,
                dst_hi,
            } => {
                *addr = subst(*addr, &consts);
                for d in [*dst_lo, *dst_hi] {
                    if let OptDest::Unique { offset, size } = d {
                        kill_unique(offset, size, &mut consts);
                    }
                }
            }
            OptOp::StoreRam { addr, val } | OptOp::StoreSpace { addr, val, .. } => {
                *addr = subst(*addr, &consts);
                *val = subst(*val, &consts);
            }
            OptOp::StoreRamPair { addr, lo, hi } => {
                *addr = subst(*addr, &consts);
                *lo = subst(*lo, &consts);
                *hi = subst(*hi, &consts);
            }
            OptOp::StoreRamQuad { addr, words } => {
                *addr = subst(*addr, &consts);
                for w in words {
                    *w = subst(*w, &consts);
                }
            }
            OptOp::ZeroCacheLine { addr } | OptOp::StoreRamSpan { addr, .. } => {
                *addr = subst(*addr, &consts);
            }
            OptOp::CBranch { cond, .. } => {
                *cond = subst(*cond, &consts);
            }
            OptOp::BranchInd { target } => {
                *target = subst(*target, &consts);
            }
            OptOp::ArmBranchInd { target, tmode, .. } => {
                *target = subst(*target, &consts);
                *tmode = subst(*tmode, &consts);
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
                *lo = subst(*lo, &consts);
                *hi = subst(*hi, &consts);
                *div = subst(*div, &consts);
                for d in [*dst_q, *dst_r] {
                    if let OptDest::Unique { offset, size } = d {
                        kill_unique(offset, size, &mut consts);
                    }
                }
            }
            OptOp::BailIfNonZero { cond } => {
                *cond = subst(*cond, &consts);
            }
            OptOp::DivRem { dst, lhs, rhs, .. } | OptOp::UMulHi { dst, lhs, rhs } => {
                *lhs = subst(*lhs, &consts);
                *rhs = subst(*rhs, &consts);
                if let OptDest::Unique { offset, size } = *dst {
                    kill_unique(offset, size, &mut consts);
                }
            }
            OptOp::Float { dst, lhs, rhs, .. } => {
                *lhs = subst(*lhs, &consts);
                if let Some(r) = rhs {
                    *r = subst(*r, &consts);
                }
                if let OptDest::Unique { offset, size } = *dst {
                    kill_unique(offset, size, &mut consts);
                }
            }
            OptOp::FloatExt { dst, a, b, c, .. } => {
                *a = subst(*a, &consts);
                if let Some(bv) = b {
                    *bv = subst(*bv, &consts);
                }
                if let Some(cv) = c {
                    *cv = subst(*cv, &consts);
                }
                if let OptDest::Unique { offset, size } = *dst {
                    kill_unique(offset, size, &mut consts);
                }
            }
            OptOp::VecFloat { dst, .. } => {
                if let crate::pcode_opt::VecLoc::Unique(off) = *dst {
                    kill_unique(off, 16, &mut consts);
                }
            }
            OptOp::VecInt { dst, scalar, .. } => {
                if let Some(s) = scalar.as_mut() {
                    *s = subst(*s, &consts);
                }
                match *dst {
                    crate::pcode_opt::VecIntDest::Vec(crate::pcode_opt::VecLoc::Unique(off)) => {
                        kill_unique(off, 16, &mut consts);
                    }
                    crate::pcode_opt::VecIntDest::Scalar(OptDest::Unique { offset, size }) => {
                        kill_unique(offset, size, &mut consts);
                    }
                    _ => {}
                }
            }
            OptOp::VecMem {
                is_store,
                addr,
                lo,
                hi,
            } => {
                *addr = subst(*addr, &consts);
                if !*is_store {
                    if let crate::pcode_opt::VecLoc::Unique(off) = *lo {
                        kill_unique(off, 16, &mut consts);
                    }
                    if let Some(crate::pcode_opt::VecLoc::Unique(off)) = *hi {
                        kill_unique(off, 16, &mut consts);
                    }
                }
            }
            OptOp::CsrAccess { dst, val, .. } | OptOp::FastSysreg { dst, val, .. } => {
                if let Some(v) = val.as_mut() {
                    *v = subst(*v, &consts);
                }
                if let Some(OptDest::Unique { offset, size }) = *dst {
                    kill_unique(offset, size, &mut consts);
                }
            }
            OptOp::RvvOp { scalar, .. } => {
                if let Some(s) = scalar.as_mut() {
                    *s = subst(*s, &consts);
                }
            }
            OptOp::AvxGather { base_addr, .. } => {
                *base_addr = subst(*base_addr, &consts);
            }
            OptOp::CallOtherInline { .. } | OptOp::Branch { .. } => {}
        }
    }
}

/// Collects architectural register slices written before the last potentially faulting op inside
/// a single instruction, so backends can roll them back atomically on fault or bailout.
pub(crate) fn collect_undo_slots(
    ops: &[OptOp],
    has_intra_branch: bool,
    min_regs: &mut usize,
) -> Result<Vec<UndoSlot>, &'static str> {
    let last_fault = ops.iter().rposition(|op| {
        matches!(
            op,
            OptOp::LoadRam { .. }
                | OptOp::LoadRamPair { .. }
                | OptOp::StoreRam { .. }
                | OptOp::LoadSpace { .. }
                | OptOp::StoreSpace { .. }
                | OptOp::StoreRamPair { .. }
                | OptOp::StoreRamQuad { .. }
                | OptOp::StoreRamSpan { .. }
                | OptOp::ZeroCacheLine { .. }
                | OptOp::DivRem { .. }
                | OptOp::UDiv128 { .. }
                | OptOp::SDiv128 { .. }
                | OptOp::BailIfNonZero { .. }
                | OptOp::CallOtherInline { .. }
                | OptOp::CsrAccess { .. }
                | OptOp::FastSysreg { .. }
                | OptOp::RvvOp { .. }
                | OptOp::VecMem { .. }
                | OptOp::AvxGather { .. }
        ) || matches!(*op, OptOp::Float { op: fop, .. } if crate::tier2_float::float_may_bail(fop))
            || matches!(*op, OptOp::FloatExt { kind, .. } if kind.may_bail(true))
            || matches!(*op, OptOp::VecFloat { kind, flavor, .. } if kind.may_bail(flavor, true))
    });
    let Some(limit) = last_fault else {
        return Ok(Vec::new());
    };
    let mut slots: Vec<UndoSlot> = Vec::new();
    let _has_intra = has_intra_branch;
    for op in &ops[..limit] {
        for dest in crate::pcode_types::opt_op_dests(*op).into_iter().flatten() {
            if let OptDest::Reg { offset, size } = dest
                && !slots
                    .iter()
                    .any(|s| s.reg_offset == offset && s.size == size)
            {
                if slots.len() >= MAX_UNDO_SLOTS {
                    return crate::direct_ram::span_coalesce::collect_undo_slots_qword(
                        &ops[..limit],
                        min_regs,
                    );
                }
                slots.push(UndoSlot {
                    reg_offset: offset,
                    size,
                });
            }
        }
    }
    // Collapse bursts of narrow sub-qword undo entries (e.g. `ld1`/`ld4` byte lanes) into aligned
    // 8-byte snapshots so backends avoid saving/restoring up to 16 separate byte slots.
    if slots.len() >= 4 && slots.iter().any(|s| s.size < 4) {
        let mut qwords = slots
            .iter()
            .map(|s| s.reg_offset >> 3)
            .collect::<Vec<u32>>();
        qwords.sort_unstable();
        qwords.dedup();
        if qwords.len() * 2 <= slots.len() {
            return crate::direct_ram::span_coalesce::collect_undo_slots_qword(
                &ops[..limit],
                min_regs,
            );
        }
    }
    Ok(slots)
}

/// Returns `Some(guard_idx)` when `ops` contains strictly one branch op, at `guard_idx`, and it
/// is a conditional skip to instruction end (`CBranch { target: IntraOp(ops.len()), .. }`) —
/// e.g. ARM predicated instructions (`strlt`, `ldrgt`, `moveq`) and x86 `cmovcc`.
#[must_use]
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub(crate) fn single_guard_skip_idx(ops: &[OptOp]) -> Option<usize> {
    let mut found: Option<usize> = None;
    for (idx, op) in ops.iter().enumerate() {
        match *op {
            OptOp::CBranch {
                target: BranchTarget::IntraOp(t),
                ..
            } if t == ops.len() && found.is_none() => found = Some(idx),
            OptOp::Branch { .. }
            | OptOp::CBranch { .. }
            | OptOp::BranchInd { .. }
            | OptOp::ArmBranchInd { .. } => return None,
            _ => {}
        }
    }
    found
}

/// Lowers the condition of a guarded-trap pair into `[BoolNegate, BailIfNonZero]`.
pub(crate) fn lower_guarded_trap_cond(
    cond: OptOperand,
    uniq_end: &mut usize,
) -> Result<[OptOp; 2], &'static str> {
    let bail_dst = crate::direct_ram::simd_callother::alloc_unique_slot(uniq_end, 1)?;
    Ok([
        OptOp::Alu {
            op: PcodeOp::BoolNegate,
            dst: bail_dst,
            lhs: cond,
            rhs: None,
        },
        OptOp::BailIfNonZero {
            cond: bail_dst.as_operand(),
        },
    ])
}

/// Returns `true` when `ops[idx..=idx+1]` is a guarded-trap pair: a `CBranch` skipping over a
/// single side-effecting `CallOther` (either via constant relative `+2` or via a terminal jump to
/// `inst_next`) with no other branch targeting `idx` or `idx + 1`.
#[must_use]
pub(crate) fn is_guarded_trap_pair(
    ops: &[PcodeInst],
    idx: usize,
    isa: &IsaInfo,
    code_space: gndli_core::AddressSpaceId,
    inst_next: u64,
    addr_mask: u64,
) -> bool {
    if idx + 1 >= ops.len() {
        return false;
    }
    let br = &ops[idx];
    let co = &ops[idx + 1];
    if br.op != PcodeOp::CBranch || br.inputs.len() != 2 {
        return false;
    }
    if co.op != PcodeOp::CallOther || co.output.is_some() {
        return false;
    }
    let target = br.inputs[0];
    let skips_callother = if target.space == isa.const_space
        || isa
            .space(target.space)
            .is_some_and(|sp| sp.kind == AddressSpaceKind::Constant)
    {
        let bits = target.size.clamp(1, 8) * 8;
        let delta = if bits == 64 {
            target.offset as i64
        } else {
            let sh = 64 - bits;
            ((target.offset << sh) as i64) >> sh
        };
        delta == 2
    } else {
        idx + 2 == ops.len()
            && target.space == code_space
            && (target.offset & addr_mask) == inst_next
    };
    if !skips_callother {
        return false;
    }
    // Reject if any other intra-op branch lands on `idx` or `idx + 1`.
    for (other_idx, op) in ops.iter().enumerate() {
        if other_idx == idx || !matches!(op.op, PcodeOp::Branch | PcodeOp::CBranch) {
            continue;
        }
        let Some(&t) = op.inputs.first() else {
            continue;
        };
        if t.space == isa.const_space
            || isa
                .space(t.space)
                .is_some_and(|sp| sp.kind == AddressSpaceKind::Constant)
        {
            let bits = t.size.clamp(1, 8) * 8;
            let delta = if bits == 64 {
                t.offset as i64
            } else {
                let sh = 64 - bits;
                ((t.offset << sh) as i64) >> sh
            };
            let dest = i128::from(other_idx as u64) + i128::from(delta);
            if dest == i128::from(idx as u64) || dest == i128::from((idx + 1) as u64) {
                return false;
            }
        }
    }
    true
}

/// Returns `Some(guard_idx)` when `ops` contains strictly one non-trap branch op, at `guard_idx`,
/// and it is a conditional skip to instruction end (`inst_next` or `ops.len()`), such as a
/// Thumb-2 `IT` block predicate guard.
#[must_use]
pub(crate) fn single_leading_skip_branch_idx(
    ops: &[PcodeInst],
    isa: &IsaInfo,
    code_space: gndli_core::AddressSpaceId,
    inst_next: u64,
    addr_mask: u64,
    ignore_guarded_traps: bool,
) -> Option<usize> {
    let mut found: Option<usize> = None;
    let op_count = ops.len();
    for (idx, op) in ops.iter().enumerate() {
        if ignore_guarded_traps
            && is_guarded_trap_pair(ops, idx, isa, code_space, inst_next, addr_mask)
        {
            continue;
        }
        match op.op {
            PcodeOp::CBranch if found.is_none() => {
                let target = *op.inputs.first()?;
                let to_end = if target.space == isa.const_space
                    || isa
                        .space(target.space)
                        .is_some_and(|sp| sp.kind == AddressSpaceKind::Constant)
                {
                    let bits = target.size.clamp(1, 8) * 8;
                    let delta = if bits == 64 {
                        target.offset as i64
                    } else {
                        let sh = 64 - bits;
                        ((target.offset << sh) as i64) >> sh
                    };
                    i128::from(idx as u64) + i128::from(delta) == i128::from(op_count as u64)
                } else {
                    target.space == code_space && (target.offset & addr_mask) == inst_next
                };
                if !to_end {
                    return None;
                }
                found = Some(idx);
            }
            PcodeOp::Branch | PcodeOp::CBranch => return None,
            _ => {}
        }
    }
    found
}

/// Returns `true` if `ops` reads the architectural PC register before a straight-line write
/// (accounting for an optional single leading IT-block skip `CBranch`).
pub(crate) fn reads_undef_pc(
    ops: &[PcodeInst],
    pc_vn: Option<Varnode>,
    leading_skip: Option<usize>,
) -> bool {
    let Some(pvn) = pc_vn else {
        return false;
    };
    let pc_end = pvn.offset.saturating_add(u64::from(pvn.size));
    let straight_from = if !ops
        .iter()
        .any(|o| matches!(o.op, PcodeOp::Branch | PcodeOp::CBranch))
    {
        Some(0usize)
    } else {
        leading_skip.map(|g| g + 1)
    };
    let mut pc_defined = false;
    for (idx, pinst) in ops.iter().enumerate() {
        let skip = usize::from(matches!(
            pinst.op,
            PcodeOp::Load
                | PcodeOp::Store
                | PcodeOp::Branch
                | PcodeOp::CBranch
                | PcodeOp::Call
                | PcodeOp::CallOther
        ));
        for &inp in pinst.inputs.iter().skip(skip) {
            if inp.space == pvn.space
                && inp.offset < pc_end
                && inp.offset.saturating_add(u64::from(inp.size)) > pvn.offset
                && !pc_defined
            {
                return true;
            }
        }
        if let Some(start) = straight_from
            && idx >= start
            && let Some(out) = pinst.output
        {
            if out == pvn {
                pc_defined = true;
            } else if out.space == pvn.space
                && out.offset < pc_end
                && out.offset.saturating_add(u64::from(out.size)) > pvn.offset
            {
                pc_defined = false;
            }
        }
    }
    false
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct UniqueComponent {
    pub(crate) orig_start: u64,
    pub(crate) orig_end: u64,
    pub(crate) packed_base: u32,
}

/// Packs all `unique` varnodes referenced by `ops` into dense `[0..total)` offsets while
/// preserving intra-instruction overlaps, reusing caller-owned scratch vectors.
pub(crate) fn pack_unique_offsets_into(
    ops: &[PcodeInst],
    isa: &IsaInfo,
    ranges: &mut Vec<(u64, u64)>,
    comps: &mut Vec<UniqueComponent>,
) -> Option<usize> {
    ranges.clear();
    comps.clear();
    let mut push_vn = |vn: Varnode| -> Option<()> {
        if vn.space == isa.unique_space {
            let end = vn.offset.checked_add(u64::from(vn.size))?;
            ranges.push((vn.offset, end));
        }
        Some(())
    };
    for inst in ops {
        if let Some(out) = inst.output {
            push_vn(out)?;
        }
        for &inp in &inst.inputs {
            push_vn(inp)?;
        }
    }
    if ranges.is_empty() {
        return Some(0);
    }
    ranges.sort_unstable();
    let mut cursor: u32 = 0;
    let mut cur_start = ranges[0].0;
    let mut cur_end = ranges[0].1;
    for &(s, e) in &ranges[1..] {
        if s <= cur_end {
            cur_end = cur_end.max(e);
        } else {
            let len = match u32::try_from(cur_end - cur_start) {
                Ok(v) => v,
                Err(_err) => return None,
            };
            let aligned = cursor.checked_add(7).map(|v| v & !7)?;
            comps.push(UniqueComponent {
                orig_start: cur_start,
                orig_end: cur_end,
                packed_base: aligned,
            });
            cursor = aligned.checked_add(len)?;
            cur_start = s;
            cur_end = e;
        }
    }
    let len = match u32::try_from(cur_end - cur_start) {
        Ok(v) => v,
        Err(_err) => return None,
    };
    let aligned = cursor.checked_add(7).map(|v| v & !7)?;
    comps.push(UniqueComponent {
        orig_start: cur_start,
        orig_end: cur_end,
        packed_base: aligned,
    });
    cursor = aligned.checked_add(len)?;
    if u64::from(cursor) <= (usize::MAX as u64) {
        Some(cursor as usize)
    } else {
        None
    }
}

pub(crate) fn map_unique(comps: &[UniqueComponent], vn: Varnode) -> Option<u32> {
    let idx = comps
        .partition_point(|c| c.orig_start <= vn.offset)
        .checked_sub(1)?;
    let comp = comps.get(idx)?;
    let end = vn.offset.checked_add(u64::from(vn.size))?;
    if vn.offset >= comp.orig_start && end <= comp.orig_end {
        let delta = match u32::try_from(vn.offset - comp.orig_start) {
            Ok(d) => d,
            Err(_err) => return None,
        };
        comp.packed_base.checked_add(delta)
    } else {
        None
    }
}

/// Returns `true` if `ops` contains any forward intra-instruction branch.
#[must_use]
pub(crate) fn is_inst_intra_branch(ops: &[OptOp]) -> bool {
    ops.iter().any(|op| {
        matches!(
            op,
            OptOp::Branch {
                target: BranchTarget::IntraOp(_),
            } | OptOp::CBranch {
                target: BranchTarget::IntraOp(_),
                ..
            }
        )
    })
}

pub(crate) use crate::pcode_liveness::eliminate_dead_stores;
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub(crate) use crate::pcode_liveness::{compute_deferrable_ops, compute_local_dead_in};

pub(crate) fn redirect_dest(op: &mut OptOp, discard_off: u32) {
    match op {
        OptOp::Alu { dst, .. }
        | OptOp::SubPiece { dst, .. }
        | OptOp::LoadRam { dst, .. }
        | OptOp::LoadSpace { dst, .. }
        | OptOp::DivRem { dst, .. }
        | OptOp::UMulHi { dst, .. }
        | OptOp::Float { dst, .. }
        | OptOp::FloatExt { dst, .. } => {
            *dst = OptDest::Unique {
                offset: discard_off,
                size: dst.size(),
            };
        }
        OptOp::CsrAccess { dst: Some(dst), .. } | OptOp::FastSysreg { dst: Some(dst), .. } => {
            *dst = OptDest::Unique {
                offset: discard_off,
                size: dst.size(),
            };
        }
        _ => {}
    }
}

pub(crate) fn rescan_coalesced_ops(ops: &[OptOp], strict_fp: bool) -> (usize, bool, bool) {
    let mut store_count = 0usize;
    let mut has_mem_after_store = false;
    let mut may_fault_any = false;
    for &op in ops {
        match op {
            OptOp::StoreRam { .. }
            | OptOp::StoreSpace { .. }
            | OptOp::StoreRamPair { .. }
            | OptOp::StoreRamQuad { .. }
            | OptOp::StoreRamSpan { .. }
            | OptOp::ZeroCacheLine { .. }
            | OptOp::CsrAccess { val: Some(_), .. }
            | OptOp::FastSysreg { val: Some(_), .. }
            | OptOp::RvvOp {
                kind: crate::pcode_opt::RvvOpKind::Vse { .. },
                ..
            }
            | OptOp::VecMem { is_store: true, .. } => {
                store_count += 1;
                may_fault_any = true;
            }
            OptOp::LoadRam { .. }
            | OptOp::LoadRamPair { .. }
            | OptOp::LoadSpace { .. }
            | OptOp::VecMem {
                is_store: false, ..
            }
            | OptOp::DivRem { .. }
            | OptOp::UDiv128 { .. }
            | OptOp::SDiv128 { .. }
            | OptOp::BailIfNonZero { .. }
            | OptOp::CallOtherInline { .. }
            | OptOp::CsrAccess { val: None, .. }
            | OptOp::FastSysreg { val: None, .. }
            | OptOp::RvvOp { .. }
            | OptOp::AvxGather { .. } => {
                has_mem_after_store |= store_count > 0;
                may_fault_any = true;
            }
            OptOp::Float { op: fop, .. }
                if crate::tier2_float::float_may_bail_for(fop, strict_fp) =>
            {
                has_mem_after_store |= store_count > 0;
                may_fault_any = true;
            }
            OptOp::FloatExt { kind, .. } if kind.may_bail(strict_fp) => {
                has_mem_after_store |= store_count > 0;
                may_fault_any = true;
            }
            OptOp::VecFloat { kind, flavor, .. } if kind.may_bail(flavor, strict_fp) => {
                has_mem_after_store |= store_count > 0;
                may_fault_any = true;
            }
            _ => {}
        }
    }
    (store_count, has_mem_after_store, may_fault_any)
}

pub(crate) fn can_fallthrough_inst(ops: &[OptOp]) -> bool {
    if ops.iter().any(|op| {
        matches!(
            *op,
            OptOp::Branch {
                target: BranchTarget::IntraOp(t),
            } | OptOp::CBranch {
                target: BranchTarget::IntraOp(t),
                ..
            } if t == ops.len()
        )
    }) {
        return true;
    }
    match ops.last() {
        Some(OptOp::Branch {
            target: BranchTarget::ExternalPc(_),
        })
        | Some(OptOp::BranchInd { .. })
        | Some(OptOp::ArmBranchInd { .. }) => false,
        Some(OptOp::Branch {
            target: BranchTarget::IntraOp(t),
        }) => *t == ops.len(),
        _ => true,
    }
}
