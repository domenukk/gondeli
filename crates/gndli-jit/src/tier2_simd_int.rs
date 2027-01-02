// SPDX-License-Identifier: MIT OR Apache-2.0
//! Tier-2 Cranelift `0.138` native 128-bit integer/bitwise/compare/shift/shuffle/movmsk SIMD
//! lowering ([`crate::pcode_opt::OptOp::VecInt`]) and atomic 16/32-byte inline-TLB vector
//! memory lowering ([`crate::pcode_opt::OptOp::VecMem`]).

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]
#![forbid(unsafe_code)]

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    Block as ClifBlock, ConstantData, Endianness, InstBuilder, MemFlagsData, Type, Value, types,
};
use cranelift_frontend::FunctionBuilder;

use crate::abi::{ctx_off, shadow_frame_off, tlb_off};
use crate::pcode_opt::{OptOperand, VecIntDest, VecIntElem, VecIntKind, VecLoc};
use crate::tier2_emit::{LowerEnv, cast_u64_to_ptr, read_operand, write_dest};
use crate::tier2_mem::{
    WideStoreTarget, emit_tag_range_hit, emit_tlb_probe, emit_wide_write_tlb_dispatch,
    update_rw_mru,
};
use crate::tier2_simd_fp::{read_vec_i64x2, write_vec_i64x2};

/// Arguments for [`emit_vec_int_op`].
pub(crate) struct VecIntEmit {
    pub(crate) kind: VecIntKind,
    pub(crate) dst: VecIntDest,
    pub(crate) a: VecLoc,
    pub(crate) b: Option<VecLoc>,
    pub(crate) c: Option<VecLoc>,
    pub(crate) scalar: Option<OptOperand>,
}

/// Arguments for [`emit_vec_mem_op`].
pub(crate) struct VecMemEmit {
    pub(crate) is_store: bool,
    pub(crate) addr: OptOperand,
    pub(crate) lo: VecLoc,
    pub(crate) hi: Option<VecLoc>,
    pub(crate) fault_blk: ClifBlock,
    pub(crate) direct_smc_blk: Option<ClifBlock>,
}

#[inline]
fn bc_flags() -> MemFlagsData {
    MemFlagsData::new().with_endianness(Endianness::Little)
}

#[inline]
const fn vec_ty(elem: VecIntElem) -> Type {
    match elem {
        VecIntElem::B1 => types::I8X16,
        VecIntElem::B2 => types::I16X8,
        VecIntElem::B4 => types::I32X4,
        VecIntElem::B8 => types::I64X2,
    }
}

#[inline]
const fn lane_scalar_ty(elem: VecIntElem) -> Type {
    match elem {
        VecIntElem::B1 => types::I8,
        VecIntElem::B2 => types::I16,
        VecIntElem::B4 => types::I32,
        VecIntElem::B8 => types::I64,
    }
}

#[inline]
fn as_ty(b: &mut FunctionBuilder<'_>, v_i64x2: Value, ty: Type) -> Value {
    if ty == types::I64X2 {
        v_i64x2
    } else {
        b.ins().bitcast(ty, bc_flags(), v_i64x2)
    }
}

#[inline]
fn to_i64x2(b: &mut FunctionBuilder<'_>, v: Value, ty: Type) -> Value {
    if ty == types::I64X2 {
        v
    } else {
        b.ins().bitcast(types::I64X2, bc_flags(), v)
    }
}

#[inline]
fn zero_i64x2(b: &mut FunctionBuilder<'_>) -> Value {
    let z = b.ins().iconst(types::I64, 0);
    b.ins().splat(types::I64X2, z)
}

#[inline]
fn pack_i64_pair(b: &mut FunctionBuilder<'_>, lo: Value, hi: Value) -> Value {
    let v0 = b.ins().scalar_to_vector(types::I64X2, lo);
    b.ins().insertlane(v0, hi, 1)
}

#[inline]
fn narrow_scalar(b: &mut FunctionBuilder<'_>, val_i64: Value, elem: VecIntElem) -> Value {
    let sty = lane_scalar_ty(elem);
    if sty == types::I64 {
        val_i64
    } else {
        b.ins().ireduce(sty, val_i64)
    }
}

#[inline]
fn emit_shuffle_bytes(
    b: &mut FunctionBuilder<'_>,
    va_i64x2: Value,
    vb_i64x2: Value,
    mask: [u8; 16],
) -> Value {
    let imm = b
        .func
        .dfg
        .immediates
        .push(ConstantData::from(mask.as_slice()));
    let va8 = as_ty(b, va_i64x2, types::I8X16);
    let vb8 = as_ty(b, vb_i64x2, types::I8X16);
    let res8 = b.ins().shuffle(va8, vb8, imm);
    to_i64x2(b, res8, types::I8X16)
}

fn pairwise_masks(elem: VecIntElem) -> ([u8; 16], [u8; 16]) {
    let eb = elem.bytes();
    let pairs_per_vec = 16 / (eb * 2);
    let mut even = [0u8; 16];
    let mut odd = [0u8; 16];
    for p in 0..pairs_per_vec {
        for k in 0..eb {
            even[usize::from(p * eb + k)] = p * 2 * eb + k;
            odd[usize::from(p * eb + k)] = (p * 2 + 1) * eb + k;
            even[usize::from(8 + p * eb + k)] = 16 + p * 2 * eb + k;
            odd[usize::from(8 + p * eb + k)] = 16 + (p * 2 + 1) * eb + k;
        }
    }
    (even, odd)
}

fn emit_widen(
    b: &mut FunctionBuilder<'_>,
    va: Value,
    src: VecIntElem,
    dst: VecIntElem,
    signed: bool,
) -> Value {
    let mut cur_elem = src;
    let mut cur = as_ty(b, va, vec_ty(src));
    while cur_elem.bytes() < dst.bytes() {
        cur = if signed {
            b.ins().swiden_low(cur)
        } else {
            b.ins().uwiden_low(cur)
        };
        cur_elem = match cur_elem {
            VecIntElem::B1 => VecIntElem::B2,
            VecIntElem::B2 => VecIntElem::B4,
            VecIntElem::B4 | VecIntElem::B8 => VecIntElem::B8,
        };
    }
    to_i64x2(b, cur, vec_ty(cur_elem))
}

fn emit_vec_shift_count(
    b: &mut FunctionBuilder<'_>,
    va: Value,
    vb: Value,
    elem: VecIntElem,
    mode: u8,
) -> Value {
    let vty = vec_ty(elem);
    let va_t = as_ty(b, va, vty);
    let cnt64 = b.ins().extractlane(vb, 0);
    if mode == 2 {
        // Arithmetic right shift: saturate count to `bits - 1`.
        let max_c = i64::from(elem.bits() - 1);
        let max_v = b.ins().iconst(types::I64, max_c);
        let gt = b.ins().icmp_imm_u(IntCC::UnsignedGreaterThan, cnt64, max_c);
        let clamped = b.ins().select(gt, max_v, cnt64);
        let c32 = b.ins().ireduce(types::I32, clamped);
        let shifted = b.ins().sshr(va_t, c32);
        return to_i64x2(b, shifted, vty);
    }
    let c32 = b.ins().ireduce(types::I32, cnt64);
    let shifted = if mode == 0 {
        b.ins().ishl(va_t, c32)
    } else {
        b.ins().ushr(va_t, c32)
    };
    let in_range = b
        .ins()
        .icmp_imm_u(IntCC::UnsignedLessThan, cnt64, i64::from(elem.bits()));
    let all1 = b.ins().iconst(types::I64, -1);
    let zero = b.ins().iconst(types::I64, 0);
    let lane_m = b.ins().select(in_range, all1, zero);
    let mask_v = b.ins().splat(types::I64X2, lane_m);
    let sh_i64 = to_i64x2(b, shifted, vty);
    b.ins().band(sh_i64, mask_v)
}

fn emit_zero_bank(
    b: &mut FunctionBuilder<'_>,
    env: &mut LowerEnv,
    base: u32,
    stride: u16,
    count: u8,
    start_off: u8,
    end_off: u8,
) {
    env.flush_lazy_regs_only(b);
    env.flush_reg_cache(b);
    let z = zero_i64x2(b);
    let mut rp_opt: Option<Value> = None;
    for i in 0..u32::from(count) {
        let reg_base = base + i * u32::from(stride);
        let mut sub = u32::from(start_off);
        while sub + 16 <= u32::from(end_off) {
            let off = reg_base + sub;
            if let Some(&var) = env.vec_pinned.get(&off) {
                b.def_var(var, z);
            } else {
                let rp = *rp_opt.get_or_insert_with(|| env.load_regs_ptr(b));
                let _st = b.ins().store(env.flags.regs, z, rp, off as i32);
                let q0 = off >> 3;
                let q1 = (off + 8) >> 3;
                for qb in [q0, q1] {
                    let ver = env.reg_versions.entry(qb).or_insert(0);
                    *ver = ver.wrapping_add(1);
                }
            }
            sub += 16;
        }
    }
}

/// Emits native Tier-2 128-bit integer SIMD Cranelift IR for [`crate::pcode_opt::OptOp::VecInt`].
pub(crate) fn emit_vec_int_op(b: &mut FunctionBuilder<'_>, env: &mut LowerEnv, emit: VecIntEmit) {
    if let VecIntKind::ZeroBank {
        base,
        stride,
        count,
        start_off,
        end_off,
    } = emit.kind
    {
        emit_zero_bank(b, env, base, stride, count, start_off, end_off);
        return;
    }

    // Scalar-producing ops (`IsZero`, `MovMsk`, `ExtractLane`).
    if let VecIntDest::Scalar(scalar_dst) = emit.dst {
        let va = read_vec_i64x2(b, env, emit.a);
        let res64 = match emit.kind {
            VecIntKind::IsZero => {
                let any = b.ins().vany_true(va);
                let z = b.ins().icmp_imm_s(IntCC::Equal, any, 0);
                b.ins().uextend(types::I64, z)
            }
            VecIntKind::MovMsk(elem) => {
                let vty = vec_ty(elem);
                let va_t = as_ty(b, va, vty);
                let lo_m = b.ins().vhigh_bits(types::I32, va_t);
                let comb = if let Some(b_loc) = emit.b {
                    let vb = read_vec_i64x2(b, env, b_loc);
                    let vb_t = as_ty(b, vb, vty);
                    let hi_m = b.ins().vhigh_bits(types::I32, vb_t);
                    let hi_sh = b.ins().ishl_imm_u(hi_m, i64::from(elem.lanes()));
                    b.ins().bor(lo_m, hi_sh)
                } else {
                    lo_m
                };
                b.ins().uextend(types::I64, comb)
            }
            VecIntKind::ExtractLane { elem, idx } => {
                let va_t = as_ty(b, va, vec_ty(elem));
                let lv = b.ins().extractlane(va_t, idx);
                if elem == VecIntElem::B8 {
                    lv
                } else {
                    b.ins().uextend(types::I64, lv)
                }
            }
            _ => b.ins().iconst(types::I64, 0),
        };
        if let crate::pcode_opt::OptDest::Unique { offset, size } = scalar_dst {
            env.addr_bases.remove(offset, size);
        }
        write_dest(b, env, scalar_dst, res64);
        return;
    }

    let VecIntDest::Vec(dst_loc) = emit.dst else {
        return;
    };

    let res = match emit.kind {
        VecIntKind::Splat(elem) => {
            let vty = vec_ty(elem);
            let out = if let Some(sc) = emit.scalar {
                let sv = read_operand(b, env, sc);
                let lv = narrow_scalar(b, sv, elem);
                b.ins().splat(vty, lv)
            } else {
                let va = read_vec_i64x2(b, env, emit.a);
                let va_t = as_ty(b, va, vty);
                let lv = b.ins().extractlane(va_t, 0);
                b.ins().splat(vty, lv)
            };
            to_i64x2(b, out, vty)
        }
        VecIntKind::ScalarToVecZero(elem) => {
            let vty = vec_ty(elem);
            let sv = if let Some(s) = emit.scalar {
                read_operand(b, env, s)
            } else {
                b.ins().iconst(types::I64, 0)
            };
            let lv = narrow_scalar(b, sv, elem);
            let out = b.ins().scalar_to_vector(vty, lv);
            to_i64x2(b, out, vty)
        }
        VecIntKind::InsertLane { elem, idx } => {
            let vty = vec_ty(elem);
            let va = read_vec_i64x2(b, env, emit.a);
            let sv = if let Some(s) = emit.scalar {
                read_operand(b, env, s)
            } else {
                b.ins().iconst(types::I64, 0)
            };
            let lv = narrow_scalar(b, sv, elem);
            let va_t = as_ty(b, va, vty);
            let out = b.ins().insertlane(va_t, lv, idx);
            to_i64x2(b, out, vty)
        }
        kind => emit_vec_int_body(b, env, kind, emit.a, emit.b, emit.c),
    };
    write_vec_i64x2(b, env, dst_loc, res);
}

fn emit_vec_int_body(
    b: &mut FunctionBuilder<'_>,
    env: &mut LowerEnv,
    kind: VecIntKind,
    a_loc: VecLoc,
    b_loc: Option<VecLoc>,
    c_loc: Option<VecLoc>,
) -> Value {
    let va = read_vec_i64x2(b, env, a_loc);
    let vb_opt = b_loc.map(|loc| read_vec_i64x2(b, env, loc));
    let vb = vb_opt.unwrap_or(va);
    match kind {
        VecIntKind::And => b.ins().band(va, vb),
        VecIntKind::AndNot => {
            let na = b.ins().bnot(va);
            b.ins().band(na, vb)
        }
        VecIntKind::Or => b.ins().bor(va, vb),
        VecIntKind::Xor => b.ins().bxor(va, vb),
        VecIntKind::Not => b.ins().bnot(va),
        VecIntKind::Add(e) => {
            let t = vec_ty(e);
            let (ta, tb) = (as_ty(b, va, t), as_ty(b, vb, t));
            let r = b.ins().iadd(ta, tb);
            to_i64x2(b, r, t)
        }
        VecIntKind::Sub(e) => {
            let t = vec_ty(e);
            let (ta, tb) = (as_ty(b, va, t), as_ty(b, vb, t));
            let r = b.ins().isub(ta, tb);
            to_i64x2(b, r, t)
        }
        VecIntKind::AddSatS(e) => {
            let t = vec_ty(e);
            let (ta, tb) = (as_ty(b, va, t), as_ty(b, vb, t));
            let r = b.ins().sadd_sat(ta, tb);
            to_i64x2(b, r, t)
        }
        VecIntKind::AddSatU(e) => {
            let t = vec_ty(e);
            let (ta, tb) = (as_ty(b, va, t), as_ty(b, vb, t));
            let r = b.ins().uadd_sat(ta, tb);
            to_i64x2(b, r, t)
        }
        VecIntKind::SubSatS(e) => {
            let t = vec_ty(e);
            let (ta, tb) = (as_ty(b, va, t), as_ty(b, vb, t));
            let r = b.ins().ssub_sat(ta, tb);
            to_i64x2(b, r, t)
        }
        VecIntKind::SubSatU(e) => {
            let t = vec_ty(e);
            let (ta, tb) = (as_ty(b, va, t), as_ty(b, vb, t));
            let r = b.ins().usub_sat(ta, tb);
            to_i64x2(b, r, t)
        }
        VecIntKind::AvgU(e) => {
            let t = vec_ty(e);
            let (ta, tb) = (as_ty(b, va, t), as_ty(b, vb, t));
            let r = b.ins().avg_round(ta, tb);
            to_i64x2(b, r, t)
        }
        VecIntKind::MulLo(e) => {
            let t = vec_ty(e);
            let (ta, tb) = (as_ty(b, va, t), as_ty(b, vb, t));
            let r = b.ins().imul(ta, tb);
            to_i64x2(b, r, t)
        }
        VecIntKind::MulEvenU32 => {
            let mask_s = b.ins().iconst(types::I64, 0xFFFF_FFFF);
            let mask_v = b.ins().splat(types::I64X2, mask_s);
            let a_lo = b.ins().band(va, mask_v);
            let b_lo = b.ins().band(vb, mask_v);
            b.ins().imul(a_lo, b_lo)
        }
        VecIntKind::Abs(e) => {
            let t = vec_ty(e);
            let ta = as_ty(b, va, t);
            let r = b.ins().iabs(ta);
            to_i64x2(b, r, t)
        }
        VecIntKind::CmpEq(e) => {
            let t = vec_ty(e);
            let (ta, tb) = (as_ty(b, va, t), as_ty(b, vb, t));
            let r = b.ins().icmp(IntCC::Equal, ta, tb);
            to_i64x2(b, r, t)
        }
        VecIntKind::CmpGtS(e) => {
            let t = vec_ty(e);
            let (ta, tb) = (as_ty(b, va, t), as_ty(b, vb, t));
            let r = b.ins().icmp(IntCC::SignedGreaterThan, ta, tb);
            to_i64x2(b, r, t)
        }
        VecIntKind::CmpGtU(e) => {
            if e == VecIntElem::B8 {
                let sign = b.ins().iconst(types::I64, i64::MIN);
                let sv = b.ins().splat(types::I64X2, sign);
                let fa = b.ins().bxor(va, sv);
                let fb = b.ins().bxor(vb, sv);
                b.ins().icmp(IntCC::SignedGreaterThan, fa, fb)
            } else {
                let t = vec_ty(e);
                let (ta, tb) = (as_ty(b, va, t), as_ty(b, vb, t));
                let r = b.ins().icmp(IntCC::UnsignedGreaterThan, ta, tb);
                to_i64x2(b, r, t)
            }
        }
        VecIntKind::MinU(e) => {
            let t = vec_ty(e);
            let (ta, tb) = (as_ty(b, va, t), as_ty(b, vb, t));
            let r = b.ins().umin(ta, tb);
            to_i64x2(b, r, t)
        }
        VecIntKind::MaxU(e) => {
            let t = vec_ty(e);
            let (ta, tb) = (as_ty(b, va, t), as_ty(b, vb, t));
            let r = b.ins().umax(ta, tb);
            to_i64x2(b, r, t)
        }
        VecIntKind::MinS(e) => {
            let t = vec_ty(e);
            let (ta, tb) = (as_ty(b, va, t), as_ty(b, vb, t));
            let r = b.ins().smin(ta, tb);
            to_i64x2(b, r, t)
        }
        VecIntKind::MaxS(e) => {
            let t = vec_ty(e);
            let (ta, tb) = (as_ty(b, va, t), as_ty(b, vb, t));
            let r = b.ins().smax(ta, tb);
            to_i64x2(b, r, t)
        }
        VecIntKind::PairMinU(e) | VecIntKind::PairMaxU(e) | VecIntKind::PairAdd(e) => {
            let (ev_m, od_m) = pairwise_masks(e);
            let ev = emit_shuffle_bytes(b, va, vb, ev_m);
            let od = emit_shuffle_bytes(b, va, vb, od_m);
            let t = vec_ty(e);
            let ev_t = as_ty(b, ev, t);
            let od_t = as_ty(b, od, t);
            let r = match kind {
                VecIntKind::PairMinU(_) => b.ins().umin(ev_t, od_t),
                VecIntKind::PairMaxU(_) => b.ins().umax(ev_t, od_t),
                _ => b.ins().iadd(ev_t, od_t),
            };
            to_i64x2(b, r, t)
        }
        VecIntKind::ShlImm { elem, cnt } => {
            if cnt >= elem.bits() {
                zero_i64x2(b)
            } else if cnt == 0 {
                va
            } else {
                let t = vec_ty(elem);
                let ta = as_ty(b, va, t);
                let s = b.ins().iconst(types::I32, i64::from(cnt));
                let r = b.ins().ishl(ta, s);
                to_i64x2(b, r, t)
            }
        }
        VecIntKind::ShrUImm { elem, cnt } => {
            if cnt >= elem.bits() {
                zero_i64x2(b)
            } else if cnt == 0 {
                va
            } else {
                let t = vec_ty(elem);
                let ta = as_ty(b, va, t);
                let s = b.ins().iconst(types::I32, i64::from(cnt));
                let r = b.ins().ushr(ta, s);
                to_i64x2(b, r, t)
            }
        }
        VecIntKind::ShrSImm { elem, cnt } => {
            if cnt == 0 {
                va
            } else {
                let t = vec_ty(elem);
                let ta = as_ty(b, va, t);
                let clamped = cnt.min(elem.bits() - 1);
                let s = b.ins().iconst(types::I32, i64::from(clamped));
                let r = b.ins().sshr(ta, s);
                to_i64x2(b, r, t)
            }
        }
        VecIntKind::ShlCountVec(e) => emit_vec_shift_count(b, va, vb, e, 0),
        VecIntKind::ShrUCountVec(e) => emit_vec_shift_count(b, va, vb, e, 1),
        VecIntKind::ShrSCountVec(e) => emit_vec_shift_count(b, va, vb, e, 2),
        VecIntKind::ByteShl(cnt) => {
            if cnt == 0 {
                va
            } else if cnt >= 16 {
                zero_i64x2(b)
            } else {
                let z = zero_i64x2(b);
                let mut m = [16u8; 16];
                for (i, slot) in m.iter_mut().enumerate().skip(usize::from(cnt)) {
                    *slot = (i as u8) - cnt;
                }
                emit_shuffle_bytes(b, va, z, m)
            }
        }
        VecIntKind::ByteShr(cnt) => {
            if cnt == 0 {
                va
            } else if cnt >= 16 {
                zero_i64x2(b)
            } else {
                let z = zero_i64x2(b);
                let mut m = [16u8; 16];
                for (i, slot) in m.iter_mut().enumerate().take(16 - usize::from(cnt)) {
                    *slot = (i as u8) + cnt;
                }
                emit_shuffle_bytes(b, va, z, m)
            }
        }
        VecIntKind::SwizzleX86 => {
            let m8 = b.ins().iconst(types::I8, 0x8F);
            let mv = b.ins().splat(types::I8X16, m8);
            let va8 = as_ty(b, va, types::I8X16);
            let vb8 = as_ty(b, vb, types::I8X16);
            let ctl = b.ins().band(vb8, mv);
            let r = b.ins().swizzle(va8, ctl);
            to_i64x2(b, r, types::I8X16)
        }
        VecIntKind::Shuffle16(mask) => emit_shuffle_bytes(b, va, vb, mask),
        VecIntKind::BlendVarByte => {
            let vc = c_loc.map_or(vb, |loc| read_vec_i64x2(b, env, loc));
            let va8 = as_ty(b, va, types::I8X16);
            let vb8 = as_ty(b, vb, types::I8X16);
            let vc8 = as_ty(b, vc, types::I8X16);
            let seven = b.ins().iconst(types::I32, 7);
            let mask = b.ins().sshr(vc8, seven);
            let r = b.ins().bitselect(mask, vb8, va8);
            to_i64x2(b, r, types::I8X16)
        }
        VecIntKind::PackSS(src_e) => {
            let st = vec_ty(src_e);
            let (ta, tb) = (as_ty(b, va, st), as_ty(b, vb, st));
            let r = b.ins().snarrow(ta, tb);
            to_i64x2(
                b,
                r,
                if src_e == VecIntElem::B2 {
                    types::I8X16
                } else {
                    types::I16X8
                },
            )
        }
        VecIntKind::PackUS(src_e) => {
            let st = vec_ty(src_e);
            let (ta, tb) = (as_ty(b, va, st), as_ty(b, vb, st));
            let r = b.ins().unarrow(ta, tb);
            to_i64x2(
                b,
                r,
                if src_e == VecIntElem::B2 {
                    types::I8X16
                } else {
                    types::I16X8
                },
            )
        }
        VecIntKind::WidenS { src, dst } => emit_widen(b, va, src, dst, true),
        VecIntKind::WidenU { src, dst } => emit_widen(b, va, src, dst, false),
        VecIntKind::IsZero
        | VecIntKind::MovMsk(_)
        | VecIntKind::Splat(_)
        | VecIntKind::ScalarToVecZero(_)
        | VecIntKind::InsertLane { .. }
        | VecIntKind::ExtractLane { .. }
        | VecIntKind::ZeroBank { .. } => va,
    }
}

fn emit_slow_load_pair(
    b: &mut FunctionBuilder<'_>,
    env: &LowerEnv,
    addr: Value,
    fault_blk: ClifBlock,
) -> Value {
    let lo = env.call_frame_helper_i64::<{ shadow_frame_off::LOAD_PAIR }>(
        b,
        env.sigs.load_pair,
        &[env.ctx_ptr, addr],
    );
    let reason = b.ins().load(
        types::I32,
        env.flags.vm,
        env.ctx_ptr,
        ctx_off::EXIT_REASON as i32,
    );
    let ok_blk = b.create_block();
    b.set_cold_block(ok_blk);
    let is_err = b.ins().icmp_imm_s(IntCC::NotEqual, reason, 0);
    b.ins().brif(is_err, fault_blk, &[], ok_blk, &[]);
    b.switch_to_block(ok_blk);
    let hi = b.ins().load(
        types::I64,
        env.flags.vm,
        env.ctx_ptr,
        shadow_frame_off::PAIR_HI as i32,
    );
    pack_i64_pair(b, lo, hi)
}

/// Emits an atomic 16-byte (`hi: None`) or 32-byte (`hi: Some(_)`) SIMD load/store via inline TLB
/// fast path with atomic `helper_mem_{load,store}_{pair,quad}` cold fallback.
pub(crate) fn emit_vec_mem_op(b: &mut FunctionBuilder<'_>, env: &mut LowerEnv, emit: VecMemEmit) {
    let guest_addr = read_operand(b, env, emit.addr);
    let span_bytes: u8 = if emit.hi.is_some() { 32 } else { 16 };

    if emit.is_store {
        let v_lo = read_vec_i64x2(b, env, emit.lo);
        let v_hi = emit.hi.map(|h| read_vec_i64x2(b, env, h));
        emit_wide_write_tlb_dispatch(
            b,
            env,
            WideStoreTarget {
                guest_addr,
                span_bytes,
                fault_blk: emit.fault_blk,
                direct_smc_blk: emit.direct_smc_blk,
            },
            |b, host_ptr| {
                let _s0 = b.ins().store(env.flags.mem, v_lo, host_ptr, 0);
                if let Some(vh) = v_hi {
                    let _s1 = b.ins().store(env.flags.mem, vh, host_ptr, 16);
                }
            },
            |b, addr| {
                let w0 = b.ins().extractlane(v_lo, 0);
                let w1 = b.ins().extractlane(v_lo, 1);
                if let Some(vh) = v_hi {
                    let w2 = b.ins().extractlane(vh, 0);
                    let w3 = b.ins().extractlane(vh, 1);
                    env.call_frame_helper::<{ shadow_frame_off::STORE_QUAD }>(
                        b,
                        env.sigs.store_quad,
                        &[env.ctx_ptr, addr, w0, w1, w2, w3],
                    )
                } else {
                    env.call_frame_helper::<{ shadow_frame_off::STORE_PAIR }>(
                        b,
                        env.sigs.store_pair,
                        &[env.ctx_ptr, addr, w0, w1],
                    )
                }
            },
        );
        return;
    }

    let done_blk = b.create_block();
    let guest_ptr = cast_u64_to_ptr(b, guest_addr, env.ptr_ty);
    let lo_var = b.declare_var(types::I64X2);
    let hi_var = emit.hi.map(|_| b.declare_var(types::I64X2));
    let plan = env
        .mru_tlb
        .vars_for(false)
        .expect("vec load initializes MruTlb");
    let (primary_off, fallback_off) = (plan.primary_off, plan.fallback_off);

    let emit_fast_load = |b: &mut FunctionBuilder<'_>, host_ptr: Value| {
        let v0 = b.ins().load(types::I64X2, env.flags.mem, host_ptr, 0);
        b.def_var(lo_var, v0);
        if let Some(hv) = hi_var {
            let v1 = b.ins().load(types::I64X2, env.flags.mem, host_ptr, 16);
            b.def_var(hv, v1);
        }
        b.ins().jump(done_blk, &[]);
    };

    if let Some((mru_tag, mru_add)) = plan.mru {
        let cur_tag = b.use_var(mru_tag);
        let (_want, mru_hit) = emit_tag_range_hit(b, guest_addr, span_bytes, cur_tag);
        let mru_hit_blk = b.create_block();
        let miss_blk = b.create_block();
        b.set_cold_block(miss_blk);
        b.ins().brif(mru_hit, mru_hit_blk, &[], miss_blk, &[]);

        b.switch_to_block(mru_hit_blk);
        let addend = b.use_var(mru_add);
        let host_ptr = b.ins().iadd(guest_ptr, addend);
        emit_fast_load(b, host_ptr);
        b.switch_to_block(miss_blk);
    }
    if let Some((ro_tag, ro_add)) = plan.ro_mru {
        let cur_ro = b.use_var(ro_tag);
        let (_want, ro_hit) = emit_tag_range_hit(b, guest_addr, span_bytes, cur_ro);
        let ro_hit_blk = b.create_block();
        let ro_miss_blk = b.create_block();
        b.set_cold_block(ro_miss_blk);
        b.ins().brif(ro_hit, ro_hit_blk, &[], ro_miss_blk, &[]);

        b.switch_to_block(ro_hit_blk);
        let addend = b.use_var(ro_add);
        let host_ptr = b.ins().iadd(guest_ptr, addend);
        emit_fast_load(b, host_ptr);
        b.switch_to_block(ro_miss_blk);
    }
    let (entry_ptr, p_tag, p_hit) = emit_tlb_probe(b, env, primary_off, guest_addr, span_bytes);
    let p_hit_blk = b.create_block();
    if plan.mru.is_some() {
        b.set_cold_block(p_hit_blk);
    }
    let p_miss_blk = b.create_block();
    b.set_cold_block(p_miss_blk);
    b.ins().brif(p_hit, p_hit_blk, &[], p_miss_blk, &[]);

    b.switch_to_block(p_hit_blk);
    let p_add = b
        .ins()
        .load(env.ptr_ty, env.flags.tlb, entry_ptr, tlb_off::ADDEND as i32);
    if let Some(mru) = plan.mru {
        update_rw_mru(b, mru, plan.ro_mru, p_tag, p_add);
    }
    let p_host = b.ins().iadd(guest_ptr, p_add);
    emit_fast_load(b, p_host);

    let slow_blk = if let Some(fb_off) = fallback_off {
        b.switch_to_block(p_miss_blk);
        let (fb_ptr, fb_tag, fb_hit) = emit_tlb_probe(b, env, fb_off, guest_addr, span_bytes);
        let fb_hit_blk = b.create_block();
        b.set_cold_block(fb_hit_blk);
        let helper_blk = b.create_block();
        b.set_cold_block(helper_blk);
        b.ins().brif(fb_hit, fb_hit_blk, &[], helper_blk, &[]);
        b.switch_to_block(fb_hit_blk);
        let fb_add = b
            .ins()
            .load(env.ptr_ty, env.flags.tlb, fb_ptr, tlb_off::ADDEND as i32);
        if let Some((ro_tag, ro_add)) = plan.ro_mru {
            b.def_var(ro_tag, fb_tag);
            b.def_var(ro_add, fb_add);
        }
        let fb_host = b.ins().iadd(guest_ptr, fb_add);
        emit_fast_load(b, fb_host);
        helper_blk
    } else {
        p_miss_blk
    };

    b.switch_to_block(slow_blk);
    if let Some(hv) = hi_var {
        let max_addr = env.addr_mask.saturating_sub(31);
        let wraps = b
            .ins()
            .icmp_imm_u(IntCC::UnsignedGreaterThan, guest_addr, max_addr as i64);
        let nowrap_blk = b.create_block();
        b.set_cold_block(nowrap_blk);
        b.ins().brif(wraps, emit.fault_blk, &[], nowrap_blk, &[]);
        b.switch_to_block(nowrap_blk);

        let v0 = emit_slow_load_pair(b, env, guest_addr, emit.fault_blk);
        let addr_hi = b.ins().iadd_imm_u(guest_addr, 16);
        let v1 = emit_slow_load_pair(b, env, addr_hi, emit.fault_blk);
        b.def_var(lo_var, v0);
        b.def_var(hv, v1);
    } else {
        let v0 = emit_slow_load_pair(b, env, guest_addr, emit.fault_blk);
        b.def_var(lo_var, v0);
    }
    b.ins().jump(done_blk, &[]);

    b.switch_to_block(done_blk);
    let final_lo = b.use_var(lo_var);
    write_vec_i64x2(b, env, emit.lo, final_lo);
    if let (Some(h_loc), Some(h_var)) = (emit.hi, hi_var) {
        let final_hi = b.use_var(h_var);
        write_vec_i64x2(b, env, h_loc, final_hi);
    }
}
