// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-`Value` little-endian scalar (`1 | 2 | 4 | 8`-byte) Tier-0 P-Code ALU fast path, split
//! from `interp/ops.rs` to keep every module strictly under `1,200` LOC.
//!
//! Strictly bit-for-bit identical to the 65-byte [`crate::value::Value`] oracle; falls back to
//! `exec_pcode_op` whenever endianness is big, widths are non-power-of-two/mismatched/wide,
//! operands live in RAM/extra spaces, or shadow / `SHR` `OF` fixup hooks are active (active
//! `CodeInjector` hooks are forwarded inline for `on_cmp`, `on_arith`, and `on_pcode_op`).

use gndli_core::{Address, Endianness, Varnode};
use gndli_sleigh::{PcodeInst, PcodeOp};

use super::Emulator;

#[inline]
const fn is_pow2_scalar(size: u32) -> bool {
    matches!(size, 1 | 2 | 4 | 8)
}

#[inline]
const fn mask_u64(size: u32) -> u64 {
    match size {
        1 => 0xff,
        2 => 0xffff,
        4 => 0xffff_ffff,
        _ => u64::MAX,
    }
}

#[inline]
const fn sext_i64(val: u64, size: u32) -> i64 {
    match size {
        1 => (val as i8) as i64,
        2 => (val as i16) as i64,
        4 => (val as i32) as i64,
        _ => val as i64,
    }
}

impl Emulator {
    #[inline]
    fn read_fast_u64(&self, vn: Varnode) -> Option<u64> {
        if !is_pow2_scalar(vn.size) {
            return None;
        }
        if vn.space == self.info.const_space {
            return Some(vn.offset & mask_u64(vn.size));
        }
        if vn.space == self.info.register_space {
            if !self.zero_regs.is_empty() && self.zero_regs.iter().any(|z| z.overlaps(vn)) {
                return Some(0);
            }
            return Some(
                self.cpu
                    .reg_file
                    .read_u64_le(vn.space, vn.offset, vn.size as usize),
            );
        }
        if vn.space == self.info.unique_space {
            return Some(
                self.cpu
                    .reg_file
                    .read_u64_le(vn.space, vn.offset, vn.size as usize),
            );
        }
        None
    }

    #[inline]
    fn write_fast_u64(&mut self, out: Varnode, val: u64) {
        if out.space == self.info.register_space {
            if !self.zero_regs.is_empty() && self.zero_regs.iter().any(|z| z.overlaps(out)) {
                return;
            }
            let n = out.size as usize;
            if self.undo_active {
                self.undo
                    .record_reg(&self.cpu.reg_file, out.space, out.offset, n);
            }
            self.cpu
                .reg_file
                .write_u64_le(out.space, out.offset, n, val);
        } else {
            self.cpu
                .reg_file
                .write_u64_le(out.space, out.offset, out.size as usize, val);
        }
    }

    /// Attempts to execute a pure little-endian scalar P-Code op directly in `u64`, forwarding
    /// `on_cmp`, `on_arith`, and `on_pcode_op` whenever an active [`CodeInjector`] is attached.
    /// Returns `true` when executed (equivalent to `Ok(OpFlow::Next)`).
    #[inline]
    pub(super) fn try_exec_scalar_le(&mut self, inst: &PcodeInst, addr: Address) -> bool {
        if self.info.endian != Endianness::Little {
            return false;
        }
        let Some(out) = inst.output else {
            return false;
        };
        if !is_pow2_scalar(out.size)
            || (out.space != self.info.register_space && out.space != self.info.unique_space)
        {
            return false;
        }
        let res = match inst.op {
            PcodeOp::Copy
            | PcodeOp::IntZExt
            | PcodeOp::IntSExt
            | PcodeOp::Int2Comp
            | PcodeOp::IntNegate
            | PcodeOp::BoolNegate
            | PcodeOp::PopCount
            | PcodeOp::LzCount => {
                let Some(&in0) = inst.inputs.first() else {
                    return false;
                };
                if matches!(inst.op, PcodeOp::Int2Comp | PcodeOp::IntNegate) && out.size != in0.size
                {
                    return false;
                }
                let Some(a) = self.read_fast_u64(in0) else {
                    return false;
                };
                match inst.op {
                    PcodeOp::Copy | PcodeOp::IntZExt => a,
                    PcodeOp::IntSExt => sext_i64(a, in0.size) as u64,
                    PcodeOp::Int2Comp => a.wrapping_neg(),
                    PcodeOp::IntNegate => !a,
                    PcodeOp::BoolNegate => u64::from(a == 0),
                    PcodeOp::PopCount => u64::from(a.count_ones()),
                    _ => u64::from(a.leading_zeros().saturating_sub(64 - in0.size * 8)),
                }
            }
            PcodeOp::IntAdd
            | PcodeOp::IntSub
            | PcodeOp::IntAnd
            | PcodeOp::IntOr
            | PcodeOp::IntXor
            | PcodeOp::IntMult => {
                if inst.inputs.len() < 2 {
                    return false;
                }
                let (in0, in1) = (inst.inputs[0], inst.inputs[1]);
                if in0.size != in1.size || out.size != in0.size {
                    return false;
                }
                let (Some(a), Some(b)) = (self.read_fast_u64(in0), self.read_fast_u64(in1)) else {
                    return false;
                };
                match inst.op {
                    PcodeOp::IntAdd => a.wrapping_add(b),
                    PcodeOp::IntSub => a.wrapping_sub(b),
                    PcodeOp::IntAnd => a & b,
                    PcodeOp::IntOr => a | b,
                    PcodeOp::IntXor => a ^ b,
                    _ => a.wrapping_mul(b),
                }
            }
            PcodeOp::IntEqual
            | PcodeOp::IntNotEqual
            | PcodeOp::IntLess
            | PcodeOp::IntLessEqual
            | PcodeOp::IntSLess
            | PcodeOp::IntSLessEqual
            | PcodeOp::IntCarry
            | PcodeOp::IntSCarry
            | PcodeOp::IntSBorrow => {
                if inst.inputs.len() < 2 {
                    return false;
                }
                let (in0, in1) = (inst.inputs[0], inst.inputs[1]);
                if in0.size != in1.size {
                    return false;
                }
                let (Some(a), Some(b)) = (self.read_fast_u64(in0), self.read_fast_u64(in1)) else {
                    return false;
                };
                let sz = in0.size;
                if matches!(
                    inst.op,
                    PcodeOp::IntEqual
                        | PcodeOp::IntNotEqual
                        | PcodeOp::IntLess
                        | PcodeOp::IntLessEqual
                        | PcodeOp::IntSLess
                        | PcodeOp::IntSLessEqual
                ) && let Some(inj) = self.injector.as_deref_mut()
                    && inj.is_active()
                {
                    inj.on_cmp(addr, inst.op, a, b, sz);
                }
                let flag = match inst.op {
                    PcodeOp::IntEqual => a == b,
                    PcodeOp::IntNotEqual => a != b,
                    PcodeOp::IntLess => a < b,
                    PcodeOp::IntLessEqual => a <= b,
                    PcodeOp::IntSLess => sext_i64(a, sz) < sext_i64(b, sz),
                    PcodeOp::IntSLessEqual => sext_i64(a, sz) <= sext_i64(b, sz),
                    PcodeOp::IntCarry => (a.wrapping_add(b) & mask_u64(sz)) < a,
                    PcodeOp::IntSCarry => {
                        let sum = a.wrapping_add(b);
                        let sign = 1u64 << (sz * 8 - 1);
                        ((a ^ sum) & (b ^ sum) & sign) != 0
                    }
                    _ => {
                        let diff = a.wrapping_sub(b);
                        let sign = 1u64 << (sz * 8 - 1);
                        ((a ^ b) & (a ^ diff) & sign) != 0
                    }
                };
                u64::from(flag)
            }
            PcodeOp::IntLeft | PcodeOp::IntRight | PcodeOp::IntSRight => {
                if inst.inputs.len() < 2 {
                    return false;
                }
                let (in0, in1) = (inst.inputs[0], inst.inputs[1]);
                if out.size != in0.size {
                    return false;
                }
                let (Some(a), Some(sh)) = (self.read_fast_u64(in0), self.read_fast_u64(in1)) else {
                    return false;
                };
                if let Some(inj) = self.injector.as_deref_mut()
                    && inj.is_active()
                {
                    inj.on_arith(addr, inst.op, a, sh, in0.size);
                }
                let bits = u64::from(in0.size) * 8;
                match inst.op {
                    PcodeOp::IntLeft => {
                        if sh >= bits {
                            0
                        } else {
                            a << sh
                        }
                    }
                    PcodeOp::IntRight => {
                        if sh >= bits {
                            0
                        } else {
                            a >> sh
                        }
                    }
                    _ => {
                        let sa = sext_i64(a, in0.size);
                        if sh >= bits {
                            if sa < 0 { u64::MAX } else { 0 }
                        } else {
                            (sa >> sh) as u64
                        }
                    }
                }
            }
            PcodeOp::BoolAnd | PcodeOp::BoolOr | PcodeOp::BoolXor => {
                if inst.inputs.len() < 2 {
                    return false;
                }
                let (Some(a), Some(b)) = (
                    self.read_fast_u64(inst.inputs[0]),
                    self.read_fast_u64(inst.inputs[1]),
                ) else {
                    return false;
                };
                let (ba, bb) = (a != 0, b != 0);
                u64::from(match inst.op {
                    PcodeOp::BoolAnd => ba && bb,
                    PcodeOp::BoolOr => ba || bb,
                    _ => ba ^ bb,
                })
            }
            PcodeOp::Piece => {
                if inst.inputs.len() < 2 {
                    return false;
                }
                let (in0, in1) = (inst.inputs[0], inst.inputs[1]);
                let (Some(hi), Some(lo)) = (self.read_fast_u64(in0), self.read_fast_u64(in1))
                else {
                    return false;
                };
                let shift = in1.size * 8;
                if shift >= 64 { lo } else { (hi << shift) | lo }
            }
            PcodeOp::SubPiece => {
                if inst.inputs.len() < 2 {
                    return false;
                }
                let (Some(src), Some(off)) = (
                    self.read_fast_u64(inst.inputs[0]),
                    self.read_fast_u64(inst.inputs[1]),
                ) else {
                    return false;
                };
                if off >= 8 { 0 } else { src >> (off * 8) }
            }
            _ => return false,
        };
        self.write_fast_u64(out, res & mask_u64(out.size));
        if let Some(inj) = self.injector.as_deref_mut()
            && inj.is_active()
        {
            inj.on_pcode_op(addr, inst, None);
        }
        true
    }
}
