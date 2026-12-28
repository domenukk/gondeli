//! Native-width (`I32` / `I64`) Cranelift ALU emission helpers for Tier-2.
//!
//! Lowering 32-bit P-Code operations directly in Cranelift `types::I32` (then `uextend`ing to
//! `I64`) avoids `0x0000_0000_FFFF_FFFF` and `0xFFFF_FFFF_0000_0000` 64-bit constant-pool masks on
//! `x86_64` (letting the backend emit 32-bit `add`/`xor`/`shl`/`shr`/`cmp` with implicit
//! zero-extension and inline `imm32` constants such as `0xedb8_8320`).

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{InstBuilder, Value, types};
use cranelift_frontend::FunctionBuilder;
use gndli_sleigh::PcodeOp;

use crate::pcode_opt::{OptOperand, sext_to_i64, width_mask};
use crate::tier2_emit::{LowerEnv, read_operand};

/// Emits a scalar P-Code ALU op from already-materialized `I64` SSA `Value`s (shared with
/// `tier2_lazy`).
pub(crate) fn emit_alu_vals(
    b: &mut FunctionBuilder<'_>,
    op: PcodeOp,
    dst_size: u8,
    a: Value,
    lsize: u8,
    rhs: Option<(Value, u8)>,
) -> Value {
    if lsize == 4
        && let Some(v) = try_emit_alu_i32(b, op, a, rhs)
    {
        return if dst_size >= 4 || is_bool_result_op(op) {
            v
        } else {
            mask_val(b, v, dst_size)
        };
    }
    let lbits = i64::from(lsize) * 8;
    let raw = match op {
        PcodeOp::Copy | PcodeOp::IntZExt => a,
        PcodeOp::IntSExt => sext_val(b, a, lsize),
        PcodeOp::Int2Comp => b.ins().ineg(a),
        PcodeOp::IntNegate => b.ins().bnot(a),
        PcodeOp::BoolNegate => {
            let z = b.ins().icmp_imm_s(IntCC::Equal, a, 0);
            b.ins().uextend(types::I64, z)
        }
        PcodeOp::PopCount => b.ins().popcnt(a),
        PcodeOp::LzCount => {
            let clz = b.ins().clz(a);
            let pad = 64 - lbits;
            if pad > 0 {
                b.ins().iadd_imm_s(clz, -pad)
            } else {
                clz
            }
        }
        _ => {
            let Some((c, rsize)) = rhs else {
                return b.ins().iconst(types::I64, 0);
            };
            match op {
                PcodeOp::IntAdd => b.ins().iadd(a, c),
                PcodeOp::IntSub => b.ins().isub(a, c),
                PcodeOp::IntAnd => b.ins().band(a, c),
                PcodeOp::IntOr => b.ins().bor(a, c),
                PcodeOp::IntXor => b.ins().bxor(a, c),
                PcodeOp::IntMult => b.ins().imul(a, c),
                PcodeOp::IntEqual => icmp_i64(b, IntCC::Equal, a, c),
                PcodeOp::IntNotEqual => icmp_i64(b, IntCC::NotEqual, a, c),
                PcodeOp::IntLess => icmp_i64(b, IntCC::UnsignedLessThan, a, c),
                PcodeOp::IntLessEqual => icmp_i64(b, IntCC::UnsignedLessThanOrEqual, a, c),
                PcodeOp::IntSLess => {
                    let sa = sext_val(b, a, lsize);
                    let sc = sext_val(b, c, rsize);
                    icmp_i64(b, IntCC::SignedLessThan, sa, sc)
                }
                PcodeOp::IntSLessEqual => {
                    let sa = sext_val(b, a, lsize);
                    let sc = sext_val(b, c, rsize);
                    icmp_i64(b, IntCC::SignedLessThanOrEqual, sa, sc)
                }
                PcodeOp::IntCarry => {
                    let sum = b.ins().iadd(a, c);
                    let masked_sum = mask_val(b, sum, lsize);
                    icmp_i64(b, IntCC::UnsignedLessThan, masked_sum, a)
                }
                PcodeOp::IntSCarry => {
                    let sum = b.ins().iadd(a, c);
                    let x1 = b.ins().bxor(a, sum);
                    let x2 = b.ins().bxor(c, sum);
                    let both = b.ins().band(x1, x2);
                    emit_sign_bit_set(b, both, lsize)
                }
                PcodeOp::IntSBorrow => {
                    let diff = b.ins().isub(a, c);
                    let x1 = b.ins().bxor(a, c);
                    let x2 = b.ins().bxor(a, diff);
                    let both = b.ins().band(x1, x2);
                    emit_sign_bit_set(b, both, lsize)
                }
                PcodeOp::IntLeft => {
                    let oob = b
                        .ins()
                        .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, c, lbits);
                    let shifted = b.ins().ishl(a, c);
                    let zero = b.ins().iconst(types::I64, 0);
                    b.ins().select(oob, zero, shifted)
                }
                PcodeOp::IntRight => {
                    let oob = b
                        .ins()
                        .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, c, lbits);
                    let shifted = b.ins().ushr(a, c);
                    let zero = b.ins().iconst(types::I64, 0);
                    b.ins().select(oob, zero, shifted)
                }
                PcodeOp::IntSRight => {
                    let sa = sext_val(b, a, lsize);
                    let oob = b
                        .ins()
                        .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, c, lbits);
                    let shifted = b.ins().sshr(sa, c);
                    let fill = b.ins().sshr_imm_s(sa, 63);
                    b.ins().select(oob, fill, shifted)
                }
                PcodeOp::BoolAnd => {
                    let na = b.ins().icmp_imm_s(IntCC::NotEqual, a, 0);
                    let nc = b.ins().icmp_imm_s(IntCC::NotEqual, c, 0);
                    let both = b.ins().band(na, nc);
                    b.ins().uextend(types::I64, both)
                }
                PcodeOp::BoolOr => {
                    let na = b.ins().icmp_imm_s(IntCC::NotEqual, a, 0);
                    let nc = b.ins().icmp_imm_s(IntCC::NotEqual, c, 0);
                    let either = b.ins().bor(na, nc);
                    b.ins().uextend(types::I64, either)
                }
                PcodeOp::BoolXor => {
                    let na = b.ins().icmp_imm_s(IntCC::NotEqual, a, 0);
                    let nc = b.ins().icmp_imm_s(IntCC::NotEqual, c, 0);
                    let diff = b.ins().bxor(na, nc);
                    b.ins().uextend(types::I64, diff)
                }
                PcodeOp::Piece => {
                    let shift = i64::from(rsize) * 8;
                    if shift >= 64 {
                        c
                    } else {
                        let hi = b.ins().ishl_imm_s(a, shift);
                        b.ins().bor(hi, c)
                    }
                }
                _ => b.ins().iconst(types::I64, 0),
            }
        }
    };
    if is_bool_result_op(op)
        || (matches!(op, PcodeOp::Copy | PcodeOp::IntZExt | PcodeOp::IntRight) && dst_size >= lsize)
    {
        raw
    } else {
        mask_val(b, raw, dst_size)
    }
}

#[inline]
const fn is_bool_result_op(op: PcodeOp) -> bool {
    matches!(
        op,
        PcodeOp::BoolNegate
            | PcodeOp::BoolAnd
            | PcodeOp::BoolOr
            | PcodeOp::BoolXor
            | PcodeOp::IntEqual
            | PcodeOp::IntNotEqual
            | PcodeOp::IntLess
            | PcodeOp::IntLessEqual
            | PcodeOp::IntSLess
            | PcodeOp::IntSLessEqual
            | PcodeOp::IntCarry
            | PcodeOp::IntSCarry
            | PcodeOp::IntSBorrow
    )
}

fn try_emit_alu_i32(
    b: &mut FunctionBuilder<'_>,
    op: PcodeOp,
    a: Value,
    rhs: Option<(Value, u8)>,
) -> Option<Value> {
    match op {
        PcodeOp::Copy | PcodeOp::IntZExt => {
            let x = b.ins().ireduce(types::I32, a);
            Some(b.ins().uextend(types::I64, x))
        }
        PcodeOp::Int2Comp => {
            let x = b.ins().ireduce(types::I32, a);
            let r = b.ins().ineg(x);
            Some(b.ins().uextend(types::I64, r))
        }
        PcodeOp::IntNegate => {
            let x = b.ins().ireduce(types::I32, a);
            let r = b.ins().bnot(x);
            Some(b.ins().uextend(types::I64, r))
        }
        PcodeOp::IntAdd
        | PcodeOp::IntSub
        | PcodeOp::IntAnd
        | PcodeOp::IntOr
        | PcodeOp::IntXor
        | PcodeOp::IntMult => {
            let (c, rsize) = rhs?;
            if rsize != 4 {
                return None;
            }
            let x = b.ins().ireduce(types::I32, a);
            let y = b.ins().ireduce(types::I32, c);
            let r = match op {
                PcodeOp::IntAdd => b.ins().iadd(x, y),
                PcodeOp::IntSub => b.ins().isub(x, y),
                PcodeOp::IntAnd => b.ins().band(x, y),
                PcodeOp::IntOr => b.ins().bor(x, y),
                PcodeOp::IntXor => b.ins().bxor(x, y),
                _ => b.ins().imul(x, y),
            };
            Some(b.ins().uextend(types::I64, r))
        }
        PcodeOp::IntEqual
        | PcodeOp::IntNotEqual
        | PcodeOp::IntLess
        | PcodeOp::IntLessEqual
        | PcodeOp::IntSLess
        | PcodeOp::IntSLessEqual => {
            let (c, rsize) = rhs?;
            if rsize != 4 {
                return None;
            }
            let x = b.ins().ireduce(types::I32, a);
            let y = b.ins().ireduce(types::I32, c);
            let cc = match op {
                PcodeOp::IntEqual => IntCC::Equal,
                PcodeOp::IntNotEqual => IntCC::NotEqual,
                PcodeOp::IntLess => IntCC::UnsignedLessThan,
                PcodeOp::IntLessEqual => IntCC::UnsignedLessThanOrEqual,
                PcodeOp::IntSLess => IntCC::SignedLessThan,
                _ => IntCC::SignedLessThanOrEqual,
            };
            Some(icmp_i64(b, cc, x, y))
        }
        PcodeOp::IntCarry | PcodeOp::IntSCarry | PcodeOp::IntSBorrow => {
            let (c, rsize) = rhs?;
            if rsize != 4 {
                return None;
            }
            let x = b.ins().ireduce(types::I32, a);
            let y = b.ins().ireduce(types::I32, c);
            let cmp = match op {
                PcodeOp::IntCarry => {
                    let sum = b.ins().iadd(x, y);
                    b.ins().icmp(IntCC::UnsignedLessThan, sum, x)
                }
                PcodeOp::IntSCarry => {
                    let sum = b.ins().iadd(x, y);
                    let x1 = b.ins().bxor(x, sum);
                    let x2 = b.ins().bxor(y, sum);
                    let both = b.ins().band(x1, x2);
                    b.ins().icmp_imm_s(IntCC::SignedLessThan, both, 0)
                }
                _ => {
                    let diff = b.ins().isub(x, y);
                    let x1 = b.ins().bxor(x, y);
                    let x2 = b.ins().bxor(x, diff);
                    let both = b.ins().band(x1, x2);
                    b.ins().icmp_imm_s(IntCC::SignedLessThan, both, 0)
                }
            };
            Some(b.ins().uextend(types::I64, cmp))
        }
        PcodeOp::IntLeft | PcodeOp::IntRight | PcodeOp::IntSRight => {
            let (c, _rsize) = rhs?;
            let x = b.ins().ireduce(types::I32, a);
            let oob = b.ins().icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, c, 32);
            let shifted = match op {
                PcodeOp::IntLeft => b.ins().ishl(x, c),
                PcodeOp::IntRight => b.ins().ushr(x, c),
                _ => b.ins().sshr(x, c),
            };
            let fill = if op == PcodeOp::IntSRight {
                b.ins().sshr_imm_s(x, 31)
            } else {
                b.ins().iconst(types::I32, 0)
            };
            let r = b.ins().select(oob, fill, shifted);
            Some(b.ins().uextend(types::I64, r))
        }
        _ => None,
    }
}

#[inline]
fn icmp_i64(b: &mut FunctionBuilder<'_>, cc: IntCC, x: Value, y: Value) -> Value {
    let cmp = b.ins().icmp(cc, x, y);
    b.ins().uextend(types::I64, cmp)
}

#[inline]
fn emit_sign_bit_set(b: &mut FunctionBuilder<'_>, val: Value, size: u8) -> Value {
    let cmp = if size == 8 {
        b.ins().icmp_imm_s(IntCC::SignedLessThan, val, 0)
    } else {
        let sign = 1i64 << (i64::from(size) * 8 - 1);
        let masked = b.ins().band_imm_s(val, sign);
        b.ins().icmp_imm_s(IntCC::NotEqual, masked, 0)
    };
    b.ins().uextend(types::I64, cmp)
}

pub(crate) fn emit_alu(
    b: &mut FunctionBuilder<'_>,
    env: &mut LowerEnv,
    op: PcodeOp,
    dst_size: u8,
    lhs: OptOperand,
    rhs: Option<OptOperand>,
) -> Value {
    let a = read_operand(b, env, lhs);
    if let Some(OptOperand::Const { value, size: rsize }) = rhs
        && (env.cached_regs_ptr.is_some()
            || matches!(
                op,
                PcodeOp::IntLeft | PcodeOp::IntRight | PcodeOp::IntSRight | PcodeOp::IntMult
            ))
        && let Some(v) = try_emit_alu_const_rhs(b, op, dst_size, a, lhs.size(), value, rsize)
    {
        return v;
    }
    let c = rhs.map(|r| (read_operand(b, env, r), r.size()));
    emit_alu_vals(b, op, dst_size, a, lhs.size(), c)
}

/// Emits compact immediate CLIF for constant-RHS shifts, bitwise/arithmetic ops, multiplies, and
/// comparisons so `opt_level=none` acyclic blocks (and `opt_level=speed` e-graphs) avoid runtime
/// shift-bounds `icmp`+`select` diamonds and redundant constant/mask instructions.
fn try_emit_alu_const_rhs(
    b: &mut FunctionBuilder<'_>,
    op: PcodeOp,
    dst_size: u8,
    a: Value,
    lsize: u8,
    raw_k: u64,
    rsize: u8,
) -> Option<Value> {
    let k = raw_k & width_mask(rsize);
    let lbits = u64::from(lsize) * 8;
    let keep_if_wide = |b: &mut FunctionBuilder<'_>, v: Value, min_sz: u8| -> Value {
        if dst_size >= min_sz {
            v
        } else {
            mask_val(b, v, dst_size)
        }
    };
    match op {
        PcodeOp::IntLeft | PcodeOp::IntRight | PcodeOp::IntSRight => {
            if k == 0 {
                return Some(keep_if_wide(b, a, lsize));
            }
            if k >= lbits {
                if op == PcodeOp::IntSRight {
                    let sa = sext_val(b, a, lsize);
                    let fill = b.ins().sshr_imm_s(sa, 63);
                    // Match `try_emit_alu_i32` (32-bit result zero-extended to `I64`) on
                    // synthetic widening `lsize == 4, dst_size > 4` ops.
                    let eff_sz = if lsize == 4 {
                        dst_size.min(4)
                    } else {
                        dst_size
                    };
                    return Some(mask_val(b, fill, eff_sz));
                }
                return Some(b.ins().iconst(types::I64, 0));
            }
            if lsize == 4 {
                let x = b.ins().ireduce(types::I32, a);
                let r = match op {
                    PcodeOp::IntLeft => b.ins().ishl_imm_s(x, k as i64),
                    PcodeOp::IntRight => b.ins().ushr_imm_s(x, k as i64),
                    _ => b.ins().sshr_imm_s(x, k as i64),
                };
                let u = b.ins().uextend(types::I64, r);
                return Some(keep_if_wide(b, u, 4));
            }
            match op {
                PcodeOp::IntLeft => {
                    let r = b.ins().ishl_imm_s(a, k as i64);
                    Some(mask_val(b, r, dst_size))
                }
                PcodeOp::IntRight => {
                    let r = b.ins().ushr_imm_s(a, k as i64);
                    Some(keep_if_wide(b, r, lsize))
                }
                _ => {
                    let sa = sext_val(b, a, lsize);
                    let r = b.ins().sshr_imm_s(sa, k as i64);
                    Some(mask_val(b, r, dst_size))
                }
            }
        }
        PcodeOp::IntAdd | PcodeOp::IntSub | PcodeOp::IntAnd | PcodeOp::IntOr | PcodeOp::IntXor
            if lsize == rsize =>
        {
            if k == 0 && op != PcodeOp::IntAnd {
                return Some(keep_if_wide(b, a, lsize));
            }
            if lsize == 4 {
                let x = b.ins().ireduce(types::I32, a);
                let imm = i64::from(k as u32 as i32);
                let r = match op {
                    PcodeOp::IntAdd => b.ins().iadd_imm_s(x, imm),
                    PcodeOp::IntSub => b
                        .ins()
                        .iadd_imm_s(x, i64::from((k as u32).wrapping_neg() as i32)),
                    PcodeOp::IntAnd => b.ins().band_imm_s(x, imm),
                    PcodeOp::IntOr => b.ins().bor_imm_s(x, imm),
                    _ => b.ins().bxor_imm_s(x, imm),
                };
                let u = b.ins().uextend(types::I64, r);
                return Some(keep_if_wide(b, u, 4));
            }
            let r = match op {
                PcodeOp::IntAdd => b.ins().iadd_imm_s(a, k as i64),
                PcodeOp::IntSub => b.ins().iadd_imm_s(a, k.wrapping_neg() as i64),
                PcodeOp::IntAnd => {
                    let v = b.ins().band_imm_s(a, k as i64);
                    return Some(if k <= width_mask(dst_size) {
                        v
                    } else {
                        mask_val(b, v, dst_size)
                    });
                }
                PcodeOp::IntOr => {
                    let v = b.ins().bor_imm_s(a, k as i64);
                    return Some(keep_if_wide(b, v, lsize));
                }
                _ => {
                    let v = b.ins().bxor_imm_s(a, k as i64);
                    return Some(keep_if_wide(b, v, lsize));
                }
            };
            Some(mask_val(b, r, dst_size))
        }
        PcodeOp::IntMult if lsize == rsize => {
            let eff_sz = if lsize == 4 {
                dst_size.min(4)
            } else {
                dst_size
            };
            let dmask = width_mask(eff_sz);
            let km = k & dmask;
            if km == 0 {
                return Some(b.ins().iconst(types::I64, 0));
            }
            if km == 1 {
                return Some(keep_if_wide(b, a, lsize));
            }
            if km == dmask {
                if lsize == 4 {
                    let x = b.ins().ireduce(types::I32, a);
                    let r = b.ins().ineg(x);
                    let u = b.ins().uextend(types::I64, r);
                    return Some(keep_if_wide(b, u, 4));
                }
                let r = b.ins().ineg(a);
                return Some(mask_val(b, r, dst_size));
            }
            if km.is_power_of_two() {
                let sh = i64::from(km.trailing_zeros());
                if lsize == 4 {
                    let x = b.ins().ireduce(types::I32, a);
                    let r = b.ins().ishl_imm_s(x, sh);
                    let u = b.ins().uextend(types::I64, r);
                    return Some(keep_if_wide(b, u, 4));
                }
                let r = b.ins().ishl_imm_s(a, sh);
                return Some(mask_val(b, r, dst_size));
            }
            None
        }
        PcodeOp::IntEqual
        | PcodeOp::IntNotEqual
        | PcodeOp::IntLess
        | PcodeOp::IntLessEqual
        | PcodeOp::IntSLess
        | PcodeOp::IntSLessEqual
            if lsize == rsize =>
        {
            let cc = match op {
                PcodeOp::IntEqual => IntCC::Equal,
                PcodeOp::IntNotEqual => IntCC::NotEqual,
                PcodeOp::IntLess => IntCC::UnsignedLessThan,
                PcodeOp::IntLessEqual => IntCC::UnsignedLessThanOrEqual,
                PcodeOp::IntSLess => IntCC::SignedLessThan,
                _ => IntCC::SignedLessThanOrEqual,
            };
            let cmp = if lsize == 4 {
                let x = b.ins().ireduce(types::I32, a);
                b.ins().icmp_imm_s(cc, x, i64::from(k as u32 as i32))
            } else if matches!(op, PcodeOp::IntSLess | PcodeOp::IntSLessEqual) {
                let sa = sext_val(b, a, lsize);
                b.ins().icmp_imm_s(cc, sa, sext_to_i64(k, rsize))
            } else {
                b.ins().icmp_imm_s(cc, a, k as i64)
            };
            Some(b.ins().uextend(types::I64, cmp))
        }
        _ => None,
    }
}

/// Zero-extends `val` from `size` bytes into `I64` without emitting 64-bit constant-pool loads.
pub(crate) fn mask_val(b: &mut FunctionBuilder<'_>, val: Value, size: u8) -> Value {
    match size {
        1 => b.ins().band_imm_s(val, 0xFF),
        2 => b.ins().band_imm_s(val, 0xFFFF),
        4 => {
            let lo = b.ins().ireduce(types::I32, val);
            b.ins().uextend(types::I64, lo)
        }
        _ => val,
    }
}

/// Sign-extends `val` from `size` bytes into `I64`.
pub(crate) fn sext_val(b: &mut FunctionBuilder<'_>, val: Value, size: u8) -> Value {
    match size {
        1 => {
            let r = b.ins().ireduce(types::I8, val);
            b.ins().sextend(types::I64, r)
        }
        2 => {
            let r = b.ins().ireduce(types::I16, val);
            b.ins().sextend(types::I64, r)
        }
        4 => {
            let r = b.ins().ireduce(types::I32, val);
            b.ins().sextend(types::I64, r)
        }
        _ => val,
    }
}
