//! Kernel-hot `aarch64` (A64) fast pre-decoders (`P2-13` real `Image-aarch64` / `vmlinux-aarch64`
//! coverage >= 92.6%): logical immediates, inverted/shifted logical regs, conditional selects,
//! bitfield extract/insert/sign-extend, variable shifts, `ldar`/`stlr`, 32-bit `ldp`/`stp`,
//! unscaled `ldur`/`stur`, signed narrow `ldrsb`/`ldrsh`, register-offset `ldr`/`str`,
//! `dmb`/`dsb`, `prfm` unsigned offset, and `brk`.

use gndli_core::{Address, Varnode};

use crate::hot_isa::{const_vn, op_bin, op_copy, op_ctrl, op_load, op_store, op_un, uniq_vn};
use crate::model::{DecodedInst, PcodeInst, PcodeOp, UserOpId};

use super::aarch64::{Aarch64HotTable, fmt_signed_hex, reg_sp_name, reg_zr_name};

const COND_NAMES: [&str; 14] = [
    "eq", "ne", "cs", "cc", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le",
];

const SHIFT_NAMES: [&str; 4] = ["LSL", "LSR", "ASR", "ROR"];

impl Aarch64HotTable {
    pub(super) fn decode_kern(
        &self,
        addr: Address,
        word: u32,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        // Logical (immediate): `and`, `orr`, `eor`, `ands`/`tst` (32/64)
        if (word & 0x1f80_0000) == 0x1200_0000 {
            return self.decode_logic_imm(addr, word, exec_only);
        }

        // Logical (shifted register): `N=1` (`bic`/`orn`/`mvn`/`eon`/`bics`) or non-zero shift
        if (word & 0x1f00_0000) == 0x0a00_0000 {
            return self.decode_logic_reg_ext(addr, word, exec_only);
        }

        // Conditional select: `csel`, `csinc`, `csinv`, `csneg` (+ `cset`/`csetm`/`cinc`/`cinv`/`cneg`)
        if (word & 0x3fe0_0800) == 0x1a80_0000 {
            return self.decode_csel(addr, word, exec_only);
        }

        // Bitfield: `sbfm` / `ubfm` (non-shift forms: `ubfx`, `ubfiz`, `uxtb`, `uxth`, `sbfx`, `sxt*`)
        if (word & 0x3f80_0000) == 0x1300_0000 {
            return self.decode_bfm_ext(addr, word, exec_only);
        }

        // Data-processing (2 source): variable shifts `lsl`, `lsr`, `asr` (32/64)
        if (word & 0x7fe0_f000) == 0x1ac0_2000 {
            return self.decode_var_shift(addr, word, exec_only);
        }

        // `ldar` / `ldarb` / `ldarh` / `stlr` / `stlrb` / `stlrh`
        if (word & 0x3fbf_fc00) == 0x089f_fc00 {
            return self.decode_ldar_stlr(addr, word, exec_only);
        }

        // 32-bit `stp` / `ldp` (signed offset, pre-index, post-index)
        if matches!(
            word & 0xffc0_0000,
            0x2900_0000 | 0x2980_0000 | 0x2880_0000 | 0x2940_0000 | 0x29c0_0000 | 0x28c0_0000
        ) {
            return Some(self.decode_ldp_stp32(addr, word, exec_only));
        }

        // `prfm <prfop>, [Xn{, #uimm}]` (unsigned offset)
        if (word & 0xffc0_0000) == 0xf980_0000 {
            return self.decode_prfm_uoff(addr, word, exec_only);
        }

        // `ldrsb` / `ldrsh` unsigned offset (64-bit; 32-bit falls back to SLEIGH)
        if matches!(word & 0xffc0_0000, 0x3980_0000 | 0x7980_0000) {
            return Some(self.decode_ldrs_uoff(addr, word, exec_only));
        }

        // Unscaled / unprivileged immediate `ldur`/`stur`/`ldtr`/`sttr` (+ `b`/`h`/`sw`/`sb`/`sh` 64-bit)
        if matches!(
            word & 0xffe0_0400,
            0x3800_0000
                | 0x3840_0000
                | 0x3880_0000
                | 0x7800_0000
                | 0x7840_0000
                | 0x7880_0000
                | 0xb800_0000
                | 0xb840_0000
                | 0xb880_0000
                | 0xf800_0000
                | 0xf840_0000
        ) {
            return Some(self.decode_ldur_stur(addr, word, exec_only));
        }

        // `dmb` / `dsb`
        if (word & 0xffff_f0df) == 0xd503_309f {
            return self.decode_barrier(addr, word, exec_only);
        }

        // `brk #imm16`
        if (word & 0xffe0_001f) == 0xd420_0000 {
            return self.decode_brk(addr, word, exec_only);
        }

        if let Some(d) = self.decode_kern_ext(addr, word, exec_only) {
            return Some(d);
        }

        self.decode_sys(addr, word, exec_only)
    }

    fn emit_nzcv_logic(&self, ops: &mut Vec<PcodeInst>, res: Varnode, sz: u32) -> Option<()> {
        let [cy, ov, ng, zr] = self.nzcv?;
        ops.push(op_copy(cy, const_vn(self.const_sp, 0, 1)));
        ops.push(op_copy(ov, const_vn(self.const_sp, 0, 1)));
        ops.push(op_bin(
            PcodeOp::IntSLess,
            ng,
            res,
            const_vn(self.const_sp, 0, sz),
        ));
        ops.push(op_bin(
            PcodeOp::IntEqual,
            zr,
            res,
            const_vn(self.const_sp, 0, sz),
        ));
        if let Some([_, _, tng, tzr]) = self.tmp_flags {
            ops.push(op_copy(tng, ng));
            ops.push(op_copy(tzr, zr));
        }
        Some(())
    }

    fn decode_logic_imm(&self, addr: Address, word: u32, exec_only: bool) -> Option<DecodedInst> {
        let is_64 = (word >> 31) != 0;
        let opc = (word >> 29) & 3;
        let n = (word >> 22) & 1;
        let immr = (word >> 16) & 0x3f;
        let imms = (word >> 10) & 0x3f;
        let imm = decode_bitmask_imm(is_64, n, imms, immr)?;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rd = (word & 0x1f) as usize;
        let sz = if is_64 { 8 } else { 4 };
        let lhs = self.reg_or_zero(rn, is_64);
        let rhs = const_vn(self.const_sp, imm, sz);
        let pop = match opc {
            0 | 3 => PcodeOp::IntAnd,
            1 => PcodeOp::IntOr,
            2 => PcodeOp::IntXor,
            _ => return None,
        };
        let mut ops = Vec::with_capacity(8);
        let res = uniq_vn(self.uniq_sp, self.uniq_base, 0, sz);
        ops.push(op_bin(pop, res, lhs, rhs));
        if opc == 3 {
            self.emit_nzcv_logic(&mut ops, res, sz)?;
            if rd < 31 {
                self.write_gpr(&mut ops, rd, res, is_64);
            }
        } else if rd == 31 {
            if is_64 {
                ops.push(op_copy(self.sp, res));
            } else {
                ops.push(op_un(PcodeOp::IntZExt, self.sp, res));
            }
        } else {
            self.write_gpr(&mut ops, rd, res, is_64);
        }
        let (mnem, txt) = if exec_only {
            ("", String::new())
        } else {
            let imm_s = if is_64 {
                fmt_signed_hex(imm as i64)
            } else {
                format!("{imm:#x}")
            };
            if opc == 3 && rd == 31 {
                ("tst", format!("{}, #{imm_s}", reg_zr_name(rn, is_64)))
            } else if opc == 1 && n == 0 && imms == 0 && rn == 31 && (is_64 || immr < 32) {
                let dst_s = if is_64 {
                    reg_sp_name(rd)
                } else if rd == 31 {
                    "wsp"
                } else {
                    reg_zr_name(rd, false)
                };
                ("mov", format!("{dst_s}, #{imm_s}"))
            } else {
                let m = match opc {
                    0 => "and",
                    1 => "orr",
                    2 => "eor",
                    _ => "ands",
                };
                let dst_s = if opc == 3 {
                    reg_zr_name(rd, is_64)
                } else if is_64 {
                    reg_sp_name(rd)
                } else if rd == 31 {
                    "wsp"
                } else {
                    reg_zr_name(rd, false)
                };
                (m, format!("{dst_s}, {}, #{imm_s}", reg_zr_name(rn, is_64)))
            }
        };
        Some(self.finish(addr, exec_only, mnem, txt, ops))
    }

    fn decode_logic_reg_ext(
        &self,
        addr: Address,
        word: u32,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let is_64 = (word >> 31) != 0;
        let opc = (word >> 29) & 3;
        let shift_ty = ((word >> 22) & 3) as usize;
        let invert = ((word >> 21) & 1) != 0;
        let imm6 = (word >> 10) & 0x3f;
        if !is_64 && imm6 >= 32 {
            return None;
        }
        let rm = ((word >> 16) & 0x1f) as usize;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rd = (word & 0x1f) as usize;
        let bits = if is_64 { 64u32 } else { 32u32 };
        let sz = bits / 8;
        let lhs = self.reg_or_zero(rn, is_64);
        let raw_rhs = self.reg_or_zero(rm, is_64);
        let mut ops = Vec::with_capacity(12);
        let shifted = if imm6 == 0 {
            raw_rhs
        } else if shift_ty == 3 {
            let tr = uniq_vn(self.uniq_sp, self.uniq_base, 3, sz);
            let tl = uniq_vn(self.uniq_sp, self.uniq_base, 4, sz);
            let ts = uniq_vn(self.uniq_sp, self.uniq_base, 1, sz);
            ops.push(op_bin(
                PcodeOp::IntRight,
                tr,
                raw_rhs,
                const_vn(self.const_sp, u64::from(imm6), 4),
            ));
            ops.push(op_bin(
                PcodeOp::IntLeft,
                tl,
                raw_rhs,
                const_vn(self.const_sp, u64::from(bits - imm6), 4),
            ));
            ops.push(op_bin(PcodeOp::IntOr, ts, tr, tl));
            ts
        } else {
            let ts = uniq_vn(self.uniq_sp, self.uniq_base, 1, sz);
            let sop = match shift_ty {
                0 => PcodeOp::IntLeft,
                1 => PcodeOp::IntRight,
                _ => PcodeOp::IntSRight,
            };
            ops.push(op_bin(
                sop,
                ts,
                raw_rhs,
                const_vn(self.const_sp, u64::from(imm6), 4),
            ));
            ts
        };
        let rhs = if invert {
            let ti = uniq_vn(self.uniq_sp, self.uniq_base, 2, sz);
            ops.push(op_un(PcodeOp::IntNegate, ti, shifted));
            ti
        } else {
            shifted
        };
        let pop = match opc {
            0 | 3 => PcodeOp::IntAnd,
            1 => PcodeOp::IntOr,
            2 => PcodeOp::IntXor,
            _ => return None,
        };
        let res = uniq_vn(self.uniq_sp, self.uniq_base, 0, sz);
        ops.push(op_bin(pop, res, lhs, rhs));
        if opc == 3 {
            self.emit_nzcv_logic(&mut ops, res, sz)?;
        }
        if rd < 31 {
            self.write_gpr(&mut ops, rd, res, is_64);
        }
        let (mnem, txt) = if exec_only {
            ("", String::new())
        } else {
            let d = reg_zr_name(rd, is_64);
            let n = reg_zr_name(rn, is_64);
            let m = reg_zr_name(rm, is_64);
            let sh_sfx = if shift_ty == 0 && imm6 == 0 {
                String::new()
            } else {
                format!(", {} #{imm6:#x}", SHIFT_NAMES[shift_ty])
            };
            if !invert && opc == 3 && rd == 31 {
                ("tst", format!("{n}, {m}{sh_sfx}"))
            } else if !invert && opc == 1 && rn == 31 {
                ("mov", format!("{d}, {m}{sh_sfx}"))
            } else if invert && opc == 1 && rn == 31 {
                ("mvn", format!("{d}, {m}{sh_sfx}"))
            } else {
                let mn = match (opc, invert) {
                    (0, false) => "and",
                    (0, true) => "bic",
                    (1, false) => "orr",
                    (1, true) => "orn",
                    (2, false) => "eor",
                    (2, true) => "eon",
                    (3, false) => "ands",
                    _ => "bics",
                };
                (mn, format!("{d}, {n}, {m}{sh_sfx}"))
            }
        };
        Some(self.finish(addr, exec_only, mnem, txt, ops))
    }

    pub(super) fn emit_cond(
        &self,
        ops: &mut Vec<PcodeInst>,
        cond_code: usize,
        dst: Varnode,
    ) -> Option<()> {
        let [cy, ov, ng, zr] = self.nzcv?;
        let t = uniq_vn(self.uniq_sp, self.uniq_base, 6, 1);
        match cond_code {
            0 => ops.push(op_copy(dst, zr)),
            1 => ops.push(op_un(PcodeOp::BoolNegate, dst, zr)),
            2 => ops.push(op_copy(dst, cy)),
            3 => ops.push(op_un(PcodeOp::BoolNegate, dst, cy)),
            4 => ops.push(op_copy(dst, ng)),
            5 => ops.push(op_un(PcodeOp::BoolNegate, dst, ng)),
            6 => ops.push(op_copy(dst, ov)),
            7 => ops.push(op_un(PcodeOp::BoolNegate, dst, ov)),
            8 => {
                ops.push(op_un(PcodeOp::BoolNegate, t, zr));
                ops.push(op_bin(PcodeOp::BoolAnd, dst, cy, t));
            }
            9 => {
                ops.push(op_un(PcodeOp::BoolNegate, t, cy));
                ops.push(op_bin(PcodeOp::BoolOr, dst, t, zr));
            }
            10 => ops.push(op_bin(PcodeOp::IntEqual, dst, ng, ov)),
            11 => ops.push(op_bin(PcodeOp::IntNotEqual, dst, ng, ov)),
            12 => {
                ops.push(op_bin(PcodeOp::IntEqual, t, ng, ov));
                let nz = uniq_vn(self.uniq_sp, self.uniq_base, 7, 1);
                ops.push(op_un(PcodeOp::BoolNegate, nz, zr));
                ops.push(op_bin(PcodeOp::BoolAnd, dst, nz, t));
            }
            13 => {
                ops.push(op_bin(PcodeOp::IntNotEqual, t, ng, ov));
                ops.push(op_bin(PcodeOp::BoolOr, dst, zr, t));
            }
            14 | 15 => ops.push(op_copy(dst, const_vn(self.const_sp, 1, 1))),
            _ => return None,
        }
        Some(())
    }

    fn decode_csel(&self, addr: Address, word: u32, exec_only: bool) -> Option<DecodedInst> {
        let is_64 = (word >> 31) != 0;
        let op_bit = (word >> 30) & 1;
        let op2 = (word >> 10) & 1;
        let cond_code = ((word >> 12) & 0xf) as usize;
        if cond_code >= 14 {
            return None;
        }
        let rm = ((word >> 16) & 0x1f) as usize;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rd = (word & 0x1f) as usize;
        let sz = if is_64 { 8 } else { 4 };
        let cond = uniq_vn(self.uniq_sp, self.uniq_base, 5, 1);
        let mut ops = Vec::with_capacity(10);
        let src_n = self.reg_or_zero(rn, is_64);
        let src_m = self.reg_or_zero(rm, is_64);
        if op_bit == 0 && op2 == 1 && rn == 31 && rm == 31 {
            // `cset rd, inv_cond`: exact branch-free `zext(inv_cond)` matching SLEIGH.
            self.emit_cond(&mut ops, cond_code ^ 1, cond)?;
            if rd < 31 {
                ops.push(op_un(PcodeOp::IntZExt, self.x[rd], cond));
            }
        } else {
            self.emit_cond(&mut ops, cond_code, cond)?;
            let else_v = uniq_vn(self.uniq_sp, self.uniq_base, 1, sz);
            match (op_bit, op2) {
                (0, 0) => ops.push(op_copy(else_v, src_m)),
                (0, 1) => ops.push(op_bin(
                    PcodeOp::IntAdd,
                    else_v,
                    src_m,
                    const_vn(self.const_sp, 1, sz),
                )),
                (1, 0) => ops.push(op_un(PcodeOp::IntNegate, else_v, src_m)),
                _ => ops.push(op_un(PcodeOp::Int2Comp, else_v, src_m)),
            }
            let zc = uniq_vn(self.uniq_sp, self.uniq_base, 2, sz);
            let mask = uniq_vn(self.uniq_sp, self.uniq_base, 3, sz);
            let diff = uniq_vn(self.uniq_sp, self.uniq_base, 4, sz);
            let res = uniq_vn(self.uniq_sp, self.uniq_base, 0, sz);
            ops.push(op_un(PcodeOp::IntZExt, zc, cond));
            ops.push(op_un(PcodeOp::Int2Comp, mask, zc));
            ops.push(op_bin(PcodeOp::IntXor, diff, src_n, else_v));
            ops.push(op_bin(PcodeOp::IntAnd, diff, diff, mask));
            ops.push(op_bin(PcodeOp::IntXor, res, else_v, diff));
            if rd < 31 {
                self.write_gpr(&mut ops, rd, res, is_64);
            }
        }
        let (mnem, txt) = if exec_only {
            ("", String::new())
        } else {
            let d = reg_zr_name(rd, is_64);
            let n = reg_zr_name(rn, is_64);
            let m = reg_zr_name(rm, is_64);
            let cn = COND_NAMES[cond_code];
            let icn = COND_NAMES[cond_code ^ 1];
            match (op_bit, op2) {
                (0, 1) if rn == 31 && rm == 31 => ("cset", format!("{d}, {icn}")),
                (1, 0) if rn == 31 && rm == 31 => ("csetm", format!("{d}, {icn}")),
                (0, 1) if rn == rm && rn != 31 => ("cinc", format!("{d}, {n}, {icn}")),
                (1, 0) if rn == rm && rn != 31 => ("cinv", format!("{d}, {n}, {icn}")),
                (1, 1) if rn == rm => ("cneg", format!("{d}, {n}, {icn}")),
                (0, 0) => ("csel", format!("{d}, {n}, {m}, {cn}")),
                (0, 1) => ("csinc", format!("{d}, {n}, {m}, {cn}")),
                (1, 0) => ("csinv", format!("{d}, {n}, {m}, {cn}")),
                _ => ("csneg", format!("{d}, {n}, {m}, {cn}")),
            }
        };
        Some(self.finish(addr, exec_only, mnem, txt, ops))
    }

    fn decode_bfm_ext(&self, addr: Address, word: u32, exec_only: bool) -> Option<DecodedInst> {
        let is_64 = (word >> 31) != 0;
        let is_signed = ((word >> 30) & 1) == 0;
        let n = (word >> 22) & 1;
        if n != u32::from(is_64) {
            return None;
        }
        let immr = (word >> 16) & 0x3f;
        let imms = (word >> 10) & 0x3f;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rd = (word & 0x1f) as usize;
        let bits = if is_64 { 64u32 } else { 32u32 };
        let sz = bits / 8;
        if !is_64 && (immr >= 32 || imms >= 32) {
            return None;
        }
        let mut ops = Vec::with_capacity(4);
        let res = uniq_vn(self.uniq_sp, self.uniq_base, 0, sz);
        let (mnem, txt) = if imms >= immr {
            // `ubfx` / `sbfx` (width = imms - immr + 1, lsb = immr)
            let width = imms - immr + 1;
            let src = self.reg_or_zero(rn, is_64);
            if is_signed {
                let lsh = bits - 1 - imms;
                let rsh = bits - width;
                let t = uniq_vn(self.uniq_sp, self.uniq_base, 1, sz);
                if lsh > 0 {
                    ops.push(op_bin(
                        PcodeOp::IntLeft,
                        t,
                        src,
                        const_vn(self.const_sp, u64::from(lsh), 4),
                    ));
                    ops.push(op_bin(
                        PcodeOp::IntSRight,
                        res,
                        t,
                        const_vn(self.const_sp, u64::from(rsh), 4),
                    ));
                } else {
                    ops.push(op_bin(
                        PcodeOp::IntSRight,
                        res,
                        src,
                        const_vn(self.const_sp, u64::from(rsh), 4),
                    ));
                }
            } else {
                let t = uniq_vn(self.uniq_sp, self.uniq_base, 1, sz);
                let mask = if width == 64 {
                    u64::MAX
                } else {
                    (1u64 << width) - 1
                };
                if immr > 0 {
                    ops.push(op_bin(
                        PcodeOp::IntRight,
                        t,
                        src,
                        const_vn(self.const_sp, u64::from(immr), 4),
                    ));
                    ops.push(op_bin(
                        PcodeOp::IntAnd,
                        res,
                        t,
                        const_vn(self.const_sp, mask, sz),
                    ));
                } else {
                    ops.push(op_bin(
                        PcodeOp::IntAnd,
                        res,
                        src,
                        const_vn(self.const_sp, mask, sz),
                    ));
                }
            }
            if exec_only {
                ("", String::new())
            } else if immr == 0
                && matches!(imms, 7 | 15 | 31)
                && (is_signed || (!is_64 && imms != 31))
            {
                let m = match (is_signed, imms) {
                    (true, 7) => "sxtb",
                    (true, 15) => "sxth",
                    (true, 31) => {
                        if !is_64 {
                            return None;
                        }
                        "sxtw"
                    }
                    (false, 7) => "uxtb",
                    (false, 15) => "uxth",
                    _ => return None,
                };
                (
                    m,
                    format!("{}, {}", reg_zr_name(rd, is_64), reg_zr_name(rn, false)),
                )
            } else {
                (
                    if is_signed { "sbfx" } else { "ubfx" },
                    format!(
                        "{}, {}, #{immr:#x}, #{width:#x}",
                        reg_zr_name(rd, is_64),
                        reg_zr_name(rn, is_64)
                    ),
                )
            }
        } else {
            // `ubfiz` / `sbfiz` (lsb = bits - immr, width = imms + 1)
            let lsb = bits - immr;
            let width = imms + 1;
            let src = self.reg_or_zero(rn, is_64);
            let t = uniq_vn(self.uniq_sp, self.uniq_base, 1, sz);
            if is_signed {
                let lsh = bits - width;
                let rsh = bits - width - lsb;
                ops.push(op_bin(
                    PcodeOp::IntLeft,
                    t,
                    src,
                    const_vn(self.const_sp, u64::from(lsh), 4),
                ));
                ops.push(op_bin(
                    PcodeOp::IntSRight,
                    res,
                    t,
                    const_vn(self.const_sp, u64::from(rsh), 4),
                ));
            } else {
                let mask = (1u64 << width) - 1;
                ops.push(op_bin(
                    PcodeOp::IntAnd,
                    t,
                    src,
                    const_vn(self.const_sp, mask, sz),
                ));
                ops.push(op_bin(
                    PcodeOp::IntLeft,
                    res,
                    t,
                    const_vn(self.const_sp, u64::from(lsb), 4),
                ));
            }
            if exec_only {
                ("", String::new())
            } else {
                (
                    if is_signed { "sbfiz" } else { "ubfiz" },
                    format!(
                        "{}, {}, #{lsb:#x}, #{width:#x}",
                        reg_zr_name(rd, is_64),
                        reg_zr_name(rn, is_64)
                    ),
                )
            }
        };
        if rd < 31 {
            self.write_gpr(&mut ops, rd, res, is_64);
        }
        Some(self.finish(addr, exec_only, mnem, txt, ops))
    }

    fn decode_var_shift(&self, addr: Address, word: u32, exec_only: bool) -> Option<DecodedInst> {
        let is_64 = (word >> 31) != 0;
        let op2 = (word >> 10) & 0xf;
        let mnem = match op2 {
            0x8 => "lsl",
            0x9 => "lsr",
            0xa => "asr",
            0xb => "ror",
            _ => return None,
        };
        let rm = ((word >> 16) & 0x1f) as usize;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rd = (word & 0x1f) as usize;
        let bits = if is_64 { 64u32 } else { 32u32 };
        let sz = bits / 8;
        let mask = u64::from(bits - 1);
        let sh = uniq_vn(self.uniq_sp, self.uniq_base, 1, sz);
        let res = uniq_vn(self.uniq_sp, self.uniq_base, 0, sz);
        let src_n = self.reg_or_zero(rn, is_64);
        let mut ops = Vec::with_capacity(6);
        ops.push(op_bin(
            PcodeOp::IntAnd,
            sh,
            self.reg_or_zero(rm, is_64),
            const_vn(self.const_sp, mask, sz),
        ));
        if op2 == 0xb {
            let inv = uniq_vn(self.uniq_sp, self.uniq_base, 2, sz);
            let tr = uniq_vn(self.uniq_sp, self.uniq_base, 3, sz);
            let tl = uniq_vn(self.uniq_sp, self.uniq_base, 4, sz);
            ops.push(op_bin(
                PcodeOp::IntSub,
                inv,
                const_vn(self.const_sp, u64::from(bits), sz),
                sh,
            ));
            ops.push(op_bin(PcodeOp::IntRight, tr, src_n, sh));
            ops.push(op_bin(PcodeOp::IntLeft, tl, src_n, inv));
            ops.push(op_bin(PcodeOp::IntOr, res, tr, tl));
        } else {
            let sop = match op2 {
                0x8 => PcodeOp::IntLeft,
                0x9 => PcodeOp::IntRight,
                _ => PcodeOp::IntSRight,
            };
            ops.push(op_bin(sop, res, src_n, sh));
        }
        if rd < 31 {
            self.write_gpr(&mut ops, rd, res, is_64);
        }
        let txt = if exec_only {
            String::new()
        } else {
            format!(
                "{}, {}, {}",
                reg_zr_name(rd, is_64),
                reg_zr_name(rn, is_64),
                reg_zr_name(rm, is_64)
            )
        };
        Some(self.finish(addr, exec_only, mnem, txt, ops))
    }

    fn decode_ldar_stlr(&self, addr: Address, word: u32, exec_only: bool) -> Option<DecodedInst> {
        let size = (word >> 30) & 3;
        let is_load = ((word >> 22) & 1) != 0;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rt = (word & 0x1f) as usize;
        let bytes = 1u32 << size;
        let is_64 = size == 3;
        let ptr = self.x_or_sp(rn);
        let mut ops = Vec::with_capacity(2);
        if is_load {
            let tmp = uniq_vn(self.uniq_sp, self.uniq_base, 0, bytes);
            ops.push(op_load(self.const_sp, self.ram_sp, tmp, ptr));
            if rt < 31 {
                if bytes == 8 {
                    ops.push(op_copy(self.x[rt], tmp));
                } else {
                    ops.push(op_un(PcodeOp::IntZExt, self.x[rt], tmp));
                }
            }
        } else {
            let src = self.reg_or_zero(rt, is_64);
            if bytes == 4 || bytes == 8 {
                ops.push(op_store(self.const_sp, self.ram_sp, ptr, src));
            } else {
                let tmp = uniq_vn(self.uniq_sp, self.uniq_base, 0, bytes);
                ops.push(PcodeInst {
                    op: PcodeOp::SubPiece,
                    output: Some(tmp),
                    inputs: vec![src, const_vn(self.const_sp, 0, 4)],
                    target_space: None,
                    user_op: None,
                });
                ops.push(op_store(self.const_sp, self.ram_sp, ptr, tmp));
            }
        }
        let mnem = match (is_load, size) {
            (true, 0) => "ldarb",
            (true, 1) => "ldarh",
            (true, _) => "ldar",
            (false, 0) => "stlrb",
            (false, 1) => "stlrh",
            (false, _) => "stlr",
        };
        let txt = if exec_only {
            String::new()
        } else {
            format!("{}, [{}]", reg_zr_name(rt, is_64), reg_sp_name(rn))
        };
        Some(self.finish(addr, exec_only, mnem, txt, ops))
    }

    fn decode_ldp_stp32(&self, addr: Address, word: u32, exec_only: bool) -> DecodedInst {
        let is_load = ((word >> 22) & 1) != 0;
        let mode = (word >> 23) & 3;
        let raw7 = (word >> 15) & 0x7f;
        let simm = i64::from((raw7 << 25) as i32 >> 25) * 4;
        let rt2 = ((word >> 10) & 0x1f) as usize;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rt = (word & 0x1f) as usize;
        let base_reg = self.x_or_sp(rn);
        let t0 = uniq_vn(self.uniq_sp, self.uniq_base, 0, 4);
        let t1 = uniq_vn(self.uniq_sp, self.uniq_base, 1, 4);
        let ta = uniq_vn(self.uniq_sp, self.uniq_base, 2, 8);
        let ta2 = uniq_vn(self.uniq_sp, self.uniq_base, 3, 8);
        let mut ops = Vec::with_capacity(8);
        if !is_load {
            ops.push(op_copy(t0, self.reg_or_zero(rt, false)));
            ops.push(op_copy(t1, self.reg_or_zero(rt2, false)));
        }
        let eff = match mode {
            3 => {
                ops.push(op_bin(
                    PcodeOp::IntAdd,
                    base_reg,
                    base_reg,
                    const_vn(self.const_sp, simm as u64, 8),
                ));
                base_reg
            }
            1 => {
                ops.push(op_copy(ta, base_reg));
                ops.push(op_bin(
                    PcodeOp::IntAdd,
                    base_reg,
                    base_reg,
                    const_vn(self.const_sp, simm as u64, 8),
                ));
                ta
            }
            _ if simm == 0 => base_reg,
            _ => {
                ops.push(op_bin(
                    PcodeOp::IntAdd,
                    ta,
                    base_reg,
                    const_vn(self.const_sp, simm as u64, 8),
                ));
                ta
            }
        };
        ops.push(op_bin(
            PcodeOp::IntAdd,
            ta2,
            eff,
            const_vn(self.const_sp, 4, 8),
        ));
        if is_load {
            ops.push(op_load(self.const_sp, self.ram_sp, t0, eff));
            ops.push(op_load(self.const_sp, self.ram_sp, t1, ta2));
            if rt < 31 {
                ops.push(op_un(PcodeOp::IntZExt, self.x[rt], t0));
            }
            if rt2 < 31 {
                ops.push(op_un(PcodeOp::IntZExt, self.x[rt2], t1));
            }
        } else {
            ops.push(op_store(self.const_sp, self.ram_sp, eff, t0));
            ops.push(op_store(self.const_sp, self.ram_sp, ta2, t1));
        }
        let txt = if exec_only {
            String::new()
        } else {
            let r1 = reg_zr_name(rt, false);
            let r2 = reg_zr_name(rt2, false);
            let bn = reg_sp_name(rn);
            match mode {
                3 => format!("{r1}, {r2}, [{bn}, #{}]!", fmt_signed_hex(simm)),
                1 => format!("{r1}, {r2}, [{bn}], #{}", fmt_signed_hex(simm)),
                _ if simm == 0 => format!("{r1}, {r2}, [{bn}]"),
                _ => format!("{r1}, {r2}, [{bn}, #{}]", fmt_signed_hex(simm)),
            }
        };
        self.finish(
            addr,
            exec_only,
            if is_load { "ldp" } else { "stp" },
            txt,
            ops,
        )
    }

    fn decode_ldrs_uoff(&self, addr: Address, word: u32, exec_only: bool) -> DecodedInst {
        let size = (word >> 30) & 3;
        let opc = (word >> 22) & 3;
        let is_64 = opc == 2;
        let bytes = 1u32 << size;
        let imm12 = u64::from((word >> 10) & 0xfff) << size;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rt = (word & 0x1f) as usize;
        let base = self.x_or_sp(rn);
        let mut ops = Vec::with_capacity(4);
        let ptr = if imm12 == 0 {
            base
        } else {
            let ta = uniq_vn(self.uniq_sp, self.uniq_base, 0, 8);
            ops.push(op_bin(
                PcodeOp::IntAdd,
                ta,
                base,
                const_vn(self.const_sp, imm12, 8),
            ));
            ta
        };
        let raw = uniq_vn(self.uniq_sp, self.uniq_base, 1, bytes);
        ops.push(op_load(self.const_sp, self.ram_sp, raw, ptr));
        if rt < 31 {
            if is_64 {
                ops.push(op_un(PcodeOp::IntSExt, self.x[rt], raw));
            } else {
                let s32 = uniq_vn(self.uniq_sp, self.uniq_base, 2, 4);
                ops.push(op_un(PcodeOp::IntSExt, s32, raw));
                ops.push(op_un(PcodeOp::IntZExt, self.x[rt], s32));
            }
        }
        let mnem = if size == 0 { "ldrsb" } else { "ldrsh" };
        let txt = if exec_only {
            String::new()
        } else if imm12 == 0 {
            format!("{}, [{}]", reg_zr_name(rt, is_64), reg_sp_name(rn))
        } else {
            format!(
                "{}, [{}, #{imm12:#x}]",
                reg_zr_name(rt, is_64),
                reg_sp_name(rn)
            )
        };
        self.finish(addr, exec_only, mnem, txt, ops)
    }

    fn decode_ldur_stur(&self, addr: Address, word: u32, exec_only: bool) -> DecodedInst {
        let size = (word >> 30) & 3;
        let opc = (word >> 22) & 3;
        let bytes = 1u32 << size;
        let raw9 = (word >> 12) & 0x1ff;
        let simm = i64::from((raw9 << 23) as i32 >> 23);
        let rn = ((word >> 5) & 0x1f) as usize;
        let rt = (word & 0x1f) as usize;
        let base = self.x_or_sp(rn);
        let mut ops = Vec::with_capacity(3);
        let ptr = if simm == 0 {
            base
        } else {
            let ta = uniq_vn(self.uniq_sp, self.uniq_base, 0, 8);
            ops.push(op_bin(
                PcodeOp::IntAdd,
                ta,
                base,
                const_vn(self.const_sp, simm as u64, 8),
            ));
            ta
        };
        let is_unpriv = ((word >> 11) & 1) != 0;
        let (mnem, is_64) = match (is_unpriv, size, opc) {
            (false, 0, 0) => ("sturb", false),
            (false, 0, 1) => ("ldurb", false),
            (false, 0, 2) => ("ldursb", true),
            (false, 1, 0) => ("sturh", false),
            (false, 1, 1) => ("ldurh", false),
            (false, 1, 2) => ("ldursh", true),
            (false, 2, 0) => ("stur", false),
            (false, 2, 1) => ("ldur", false),
            (false, 2, 2) => ("ldursw", true),
            (false, 3, 0) => ("stur", true),
            (false, _, _) => ("ldur", true),
            (true, 0, 0) => ("sttrb", false),
            (true, 0, 1) => ("ldtrb", false),
            (true, 0, 2) => ("ldtrsb", true),
            (true, 1, 0) => ("sttrh", false),
            (true, 1, 1) => ("ldtrh", false),
            (true, 1, 2) => ("ldtrsh", true),
            (true, 2, 0) => ("sttr", false),
            (true, 2, 1) => ("ldtr", false),
            (true, 2, 2) => ("ldtrsw", true),
            (true, 3, 0) => ("sttr", true),
            (true, _, _) => ("ldtr", true),
        };
        if opc == 0 {
            let src = self.reg_or_zero(rt, is_64);
            if bytes >= 4 {
                ops.push(op_store(self.const_sp, self.ram_sp, ptr, src));
            } else {
                let t = uniq_vn(self.uniq_sp, self.uniq_base, 1, bytes);
                ops.push(PcodeInst {
                    op: PcodeOp::SubPiece,
                    output: Some(t),
                    inputs: vec![src, const_vn(self.const_sp, 0, 4)],
                    target_space: None,
                    user_op: None,
                });
                ops.push(op_store(self.const_sp, self.ram_sp, ptr, t));
            }
        } else {
            let raw = uniq_vn(self.uniq_sp, self.uniq_base, 1, bytes);
            ops.push(op_load(self.const_sp, self.ram_sp, raw, ptr));
            if rt < 31 {
                if bytes == 8 {
                    ops.push(op_copy(self.x[rt], raw));
                } else if opc == 2 {
                    ops.push(op_un(PcodeOp::IntSExt, self.x[rt], raw));
                } else {
                    ops.push(op_un(PcodeOp::IntZExt, self.x[rt], raw));
                }
            }
        }
        let txt = if exec_only {
            String::new()
        } else if simm == 0 {
            format!("{}, [{}]", reg_zr_name(rt, is_64), reg_sp_name(rn))
        } else {
            format!(
                "{}, [{}, #{}]",
                reg_zr_name(rt, is_64),
                reg_sp_name(rn),
                fmt_signed_hex(simm)
            )
        };
        self.finish(addr, exec_only, mnem, txt, ops)
    }

    fn decode_prfm_uoff(&self, addr: Address, word: u32, exec_only: bool) -> Option<DecodedInst> {
        let uid = self.uop_prefetch?;
        let prfop = word & 0x1f;
        let p_name = prefetch_name(prfop)?;
        let imm12 = u64::from((word >> 10) & 0xfff) << 3;
        let rn = ((word >> 5) & 0x1f) as usize;
        let base = self.x_or_sp(rn);
        let mut ops = Vec::with_capacity(2);
        let ptr = if imm12 == 0 {
            base
        } else {
            let ta = uniq_vn(self.uniq_sp, self.uniq_base, 0, 8);
            ops.push(op_bin(
                PcodeOp::IntAdd,
                ta,
                base,
                const_vn(self.const_sp, imm12, 8),
            ));
            ta
        };
        ops.push(self.callother(
            uid,
            None,
            &[
                ptr,
                const_vn(self.const_sp, u64::from((prfop >> 3) & 3), 1),
                const_vn(self.const_sp, u64::from((prfop >> 1) & 3), 1),
                const_vn(self.const_sp, u64::from(prfop & 1), 1),
            ],
        ));
        let txt = if exec_only {
            String::new()
        } else if imm12 == 0 {
            format!("{p_name}, [{}]", reg_sp_name(rn))
        } else {
            format!("{p_name}, [{}, #{imm12:#x}]", reg_sp_name(rn))
        };
        Some(self.finish(addr, exec_only, "prfm", txt, ops))
    }

    fn decode_barrier(&self, addr: Address, word: u32, exec_only: bool) -> Option<DecodedInst> {
        let is_dmb = ((word >> 5) & 1) != 0;
        let crm = (word >> 8) & 0xf;
        let domain = (crm >> 2) & 3;
        let types = crm & 3;
        let name = barrier_name(crm)?;
        let (mnem, ops) = if is_dmb {
            let uid = self.uop_dmb?;
            (
                "dmb",
                vec![self.callother(
                    uid,
                    None,
                    &[
                        const_vn(self.const_sp, u64::from(domain), 1),
                        const_vn(self.const_sp, u64::from(types), 1),
                    ],
                )],
            )
        } else {
            let uid = self.uop_dsb?;
            (
                "dsb",
                vec![self.callother(
                    uid,
                    None,
                    &[
                        const_vn(self.const_sp, u64::from(domain), 1),
                        const_vn(self.const_sp, u64::from(types), 1),
                        const_vn(self.const_sp, 0, 1),
                    ],
                )],
            )
        };
        let txt = if exec_only {
            String::new()
        } else {
            name.to_string()
        };
        Some(self.finish(addr, exec_only, mnem, txt, ops))
    }

    fn decode_brk(&self, addr: Address, word: u32, exec_only: bool) -> Option<DecodedInst> {
        let uid = self.uop_brk?;
        let imm16 = u64::from((word >> 5) & 0xffff);
        let ops = vec![
            self.callother(
                uid,
                Some(self.pc),
                &[
                    const_vn(self.const_sp, imm16, 2),
                    const_vn(self.const_sp, addr.offset.wrapping_add(4), 8),
                ],
            ),
            op_ctrl(PcodeOp::BranchInd, self.pc),
        ];
        let txt = if exec_only {
            String::new()
        } else {
            format!("#{imm16:#x}")
        };
        Some(self.finish(addr, exec_only, "brk", txt, ops))
    }

    #[inline]
    pub(super) fn callother(
        &self,
        uid: UserOpId,
        output: Option<Varnode>,
        args: &[Varnode],
    ) -> PcodeInst {
        let mut inputs = Vec::with_capacity(args.len() + 1);
        inputs.push(const_vn(self.const_sp, u64::from(uid.0), 4));
        inputs.extend_from_slice(args);
        PcodeInst {
            op: PcodeOp::CallOther,
            output,
            inputs,
            target_space: None,
            user_op: Some(uid),
        }
    }
}

/// ARMv8-A `DecodeBitMasks(N, imms, immr, true)` returning the replicated `wmask`.
fn decode_bitmask_imm(is_64: bool, n: u32, imms: u32, immr: u32) -> Option<u64> {
    if !is_64 && n != 0 {
        return None;
    }
    let combined = (n << 6) | (!imms & 0x3f);
    let len = 31u32.checked_sub(combined.leading_zeros())?;
    if !(1..=6).contains(&len) {
        return None;
    }
    let esize = 1u32 << len;
    let levels = esize - 1;
    let s = imms & levels;
    if s == levels {
        return None;
    }
    let r = immr & levels;
    let welem = if s + 1 == 64 {
        u64::MAX
    } else {
        (1u64 << (s + 1)) - 1
    };
    let rotated = if r == 0 {
        welem
    } else if esize == 64 {
        welem.rotate_right(r)
    } else {
        ((welem >> r) | (welem << (esize - r))) & ((1u64 << esize) - 1)
    };
    let mut out = rotated;
    let mut shift = esize;
    let total = if is_64 { 64 } else { 32 };
    while shift < total {
        out |= out << shift;
        shift *= 2;
    }
    Some(if is_64 { out } else { out & 0xffff_ffff })
}

const fn prefetch_name(op: u32) -> Option<&'static str> {
    Some(match op {
        0b00000 => "PLDL1KEEP",
        0b00001 => "PLDL1STRM",
        0b00010 => "PLDL2KEEP",
        0b00011 => "PLDL2STRM",
        0b00100 => "PLDL3KEEP",
        0b00101 => "PLDL3STRM",
        0b01000 => "PLIL1KEEP",
        0b01001 => "PLIL1STRM",
        0b01010 => "PLIL2KEEP",
        0b01011 => "PLIL2STRM",
        0b01100 => "PLIL3KEEP",
        0b01101 => "PLIL3STRM",
        0b10000 => "PSTL1KEEP",
        0b10001 => "PSTL1STRM",
        0b10010 => "PSTL2KEEP",
        0b10011 => "PSTL2STRM",
        0b10100 => "PSTL3KEEP",
        0b10101 => "PSTL3STRM",
        _ => return None,
    })
}

const fn barrier_name(crm: u32) -> Option<&'static str> {
    Some(match crm {
        0b0001 => "OSHLD",
        0b0010 => "OSHST",
        0b0011 => "OSH",
        0b0101 => "NSHLD",
        0b0110 => "NSHST",
        0b0111 => "NSH",
        0b1001 => "ISHLD",
        0b1010 => "ISHST",
        0b1011 => "ISH",
        0b1101 => "LD",
        0b1110 => "ST",
        0b1111 => "SY",
        _ => return None,
    })
}
