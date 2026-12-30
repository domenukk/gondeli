// SPDX-License-Identifier: MIT OR Apache-2.0
//! Extended kernel-hot `aarch64` (A64) fast pre-decoders split from `aarch64_kern.rs`:
//! - `ccmp` / `ccmn` (immediate and register, 32/64)
//! - `add` / `adds` / `cmn` / `sub` / `subs` / `cmp` (extended register, 32/64)
//! - Data-processing 1-source: `clz`, `cls`, `rbit`, `rev`, `rev16`, `rev32` (32/64)
//! - Add/subtract with carry: `adc`, `adcs`, `sbc`, `sbcs`, `ngc`, `ngcs` (32/64)
//! - Integer division: `udiv`, `sdiv` (32/64)
//! - Data-processing 3-source: `madd`, `msub`, `mneg`, `smaddl`, `smull`, `smsubl`,
//!   `smnegl`, `smulh`, `umaddl`, `umull`, `umsubl`, `umnegl`, `umulh`
//! - Bitfield insert/extract: `bfm` and `bfxil` (`opc == 1`, 32/64)

#![forbid(unsafe_code)]

use gndli_core::{Address, Varnode};

use crate::hot_isa::{const_vn, op_bin, op_cbranch, op_copy, op_un, ram_vn, uniq_vn};
use crate::model::{DecodedInst, PcodeInst, PcodeOp};

use super::aarch64::{Aarch64HotTable, reg_sp_name, reg_zr_name};

const ALL_COND_NAMES: [&str; 16] = [
    "eq", "ne", "cs", "cc", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le", "al", "nv",
];

const EXT_NAMES: [&str; 8] = [
    "UXTB", "UXTH", "UXTW", "UXTX", "SXTB", "SXTH", "SXTW", "SXTX",
];

/// Metadata for a 3-source integer multiply/multiply-accumulate instruction.
struct Dp3Meta {
    mnem: &'static str,
    is_64_out: bool,
    is_64_src: bool,
    is_signed: bool,
    is_sub: bool,
    has_ra: bool,
    is_high: bool,
    emit_madd32_flags: bool,
    emit_smnegl_flags: bool,
}

const fn dp3(
    mnem: &'static str,
    is_64_out: bool,
    is_64_src: bool,
    is_signed: bool,
    is_sub: bool,
    has_ra: bool,
) -> Dp3Meta {
    Dp3Meta {
        mnem,
        is_64_out,
        is_64_src,
        is_signed,
        is_sub,
        has_ra,
        is_high: false,
        emit_madd32_flags: false,
        emit_smnegl_flags: false,
    }
}

const fn dp3_high(mnem: &'static str, is_signed: bool) -> Dp3Meta {
    Dp3Meta {
        mnem,
        is_64_out: true,
        is_64_src: true,
        is_signed,
        is_sub: false,
        has_ra: false,
        is_high: true,
        emit_madd32_flags: false,
        emit_smnegl_flags: false,
    }
}

impl Aarch64HotTable {
    pub(super) fn decode_kern_ext(
        &self,
        addr: Address,
        word: u32,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        // Conditional compare (reg & imm): `ccmp` / `ccmn` (32/64)
        if (word & 0x3fe0_0410) == 0x3a40_0000 {
            return self.decode_ccmp_ccmn(addr, word, exec_only);
        }

        // Add/subtract (extended register): `add`/`adds`/`cmn`/`sub`/`subs`/`cmp` (32/64)
        if (word & 0x1fe0_0000) == 0x0b20_0000 {
            return self.decode_add_sub_extreg(addr, word, exec_only);
        }

        // Data-processing (1 source): `rbit`, `rev16`, `rev32`, `rev`, `clz`, `cls` (32/64)
        if (word & 0x7fff_0000) == 0x5ac0_0000 {
            return self.decode_dp1(addr, word, exec_only);
        }

        // Add/subtract with carry: `adc`, `adcs`, `sbc`, `sbcs`, `ngc`, `ngcs` (32/64)
        if (word & 0x1fe0_fc00) == 0x1a00_0000 {
            return self.decode_adc_sbc(addr, word, exec_only);
        }

        // Data-processing (2 source): `udiv`, `sdiv` (32/64)
        if (word & 0x7fe0_f800) == 0x1ac0_0800 {
            return self.decode_udiv_sdiv(addr, word, exec_only);
        }

        // Data-processing (3 source): `madd`/`msub`/`mneg`/`*maddl`/`*msubl`/`*mull`/`*mulh`
        if (word & 0x7f00_0000) == 0x1b00_0000 {
            return self.decode_dp3(addr, word, exec_only);
        }

        // Bitfield `opc == 1`: `bfm` / `bfxil` (32/64)
        if (word & 0x7f80_0000) == 0x3300_0000 {
            return self.decode_bfm_insert(addr, word, exec_only);
        }

        None
    }

    fn decode_ccmp_ccmn(&self, addr: Address, word: u32, exec_only: bool) -> Option<DecodedInst> {
        let [cy, ov, ng, zr] = self.nzcv?;
        let [tcy, tov, tng, tzr] = self.tmp_flags?;
        let is_64 = (word >> 31) != 0;
        let is_sub = ((word >> 30) & 1) != 0;
        let is_imm = ((word >> 11) & 1) != 0;
        let rm_or_imm = (word >> 16) & 0x1f;
        let cond_code = ((word >> 12) & 0xf) as usize;
        let rn = ((word >> 5) & 0x1f) as usize;
        let nzcv_imm = u64::from(word & 0xf);
        let sz = if is_64 { 8 } else { 4 };

        let cond = uniq_vn(self.uniq_sp, self.uniq_base, 0, 1);
        let not_cond = uniq_vn(self.uniq_sp, self.uniq_base, 1, 1);
        let res = uniq_vn(self.uniq_sp, self.uniq_base, 2, sz);
        let mut ops = Vec::with_capacity(20);

        // Evaluate `CondOp` BEFORE overwriting `NZCV` with `nzcv_imm`.
        self.emit_cond(&mut ops, cond_code, cond)?;
        ops.push(op_copy(ng, const_vn(self.const_sp, (nzcv_imm >> 3) & 1, 1)));
        ops.push(op_copy(zr, const_vn(self.const_sp, (nzcv_imm >> 2) & 1, 1)));
        ops.push(op_copy(cy, const_vn(self.const_sp, (nzcv_imm >> 1) & 1, 1)));
        ops.push(op_copy(ov, const_vn(self.const_sp, nzcv_imm & 1, 1)));
        ops.push(op_un(PcodeOp::BoolNegate, not_cond, cond));
        ops.push(op_cbranch(
            ram_vn(self.ram_sp, addr.offset.wrapping_add(4), 8),
            not_cond,
        ));

        let lhs = self.reg_or_zero(rn, is_64);
        let rhs = if is_imm {
            const_vn(self.const_sp, u64::from(rm_or_imm), sz)
        } else {
            self.reg_or_zero(rm_or_imm as usize, is_64)
        };
        if is_sub {
            ops.push(op_bin(PcodeOp::IntLessEqual, tcy, rhs, lhs));
            ops.push(op_bin(PcodeOp::IntSBorrow, tov, lhs, rhs));
            ops.push(op_bin(PcodeOp::IntSub, res, lhs, rhs));
        } else {
            ops.push(op_bin(PcodeOp::IntCarry, tcy, lhs, rhs));
            ops.push(op_bin(PcodeOp::IntSCarry, tov, lhs, rhs));
            ops.push(op_bin(PcodeOp::IntAdd, res, lhs, rhs));
        }
        ops.push(op_bin(
            PcodeOp::IntSLess,
            tng,
            res,
            const_vn(self.const_sp, 0, sz),
        ));
        ops.push(op_bin(
            PcodeOp::IntEqual,
            tzr,
            res,
            const_vn(self.const_sp, 0, sz),
        ));
        ops.push(op_copy(ng, tng));
        ops.push(op_copy(zr, tzr));
        ops.push(op_copy(cy, tcy));
        ops.push(op_copy(ov, tov));

        let mnem = if is_sub { "ccmp" } else { "ccmn" };
        let txt = if exec_only {
            String::new()
        } else {
            let rhs_s = if is_imm {
                format!("#{rm_or_imm:#x}")
            } else {
                reg_zr_name(rm_or_imm as usize, is_64).to_string()
            };
            format!(
                "{}, {rhs_s}, #{nzcv_imm:#x}, {}",
                reg_zr_name(rn, is_64),
                ALL_COND_NAMES[cond_code]
            )
        };
        Some(self.finish(addr, exec_only, mnem, txt, ops))
    }

    fn decode_add_sub_extreg(
        &self,
        addr: Address,
        word: u32,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let is_64 = (word >> 31) != 0;
        let is_sub = ((word >> 30) & 1) != 0;
        let set_flags = ((word >> 29) & 1) != 0;
        let rm = ((word >> 16) & 0x1f) as usize;
        let opt = ((word >> 13) & 7) as usize;
        let imm3 = (word >> 10) & 7;
        if imm3 > 4 {
            return None;
        }
        let rn = ((word >> 5) & 0x1f) as usize;
        let rd = (word & 0x1f) as usize;
        let sz = if is_64 { 8 } else { 4 };

        let lhs = if is_64 {
            self.x_or_sp(rn)
        } else if rn < 31 {
            self.w[rn]
        } else {
            self.wsp
        };

        let mut ops = Vec::with_capacity(14);
        let t_sub1 = uniq_vn(self.uniq_sp, self.uniq_base, 3, 1);
        let t_sub2 = uniq_vn(self.uniq_sp, self.uniq_base, 3, 2);
        let t_ext = uniq_vn(self.uniq_sp, self.uniq_base, 4, sz);
        let rm_w = self.reg_or_zero(rm, false);
        let ext_vn = if is_64 {
            match opt {
                0 => {
                    ops.push(self.subpiece(t_sub1, rm_w, 0));
                    ops.push(op_un(PcodeOp::IntZExt, t_ext, t_sub1));
                    t_ext
                }
                1 => {
                    ops.push(self.subpiece(t_sub2, rm_w, 0));
                    ops.push(op_un(PcodeOp::IntZExt, t_ext, t_sub2));
                    t_ext
                }
                2 => {
                    ops.push(op_un(PcodeOp::IntZExt, t_ext, rm_w));
                    t_ext
                }
                3 | 7 => self.x_or_zero(rm),
                4 => {
                    ops.push(self.subpiece(t_sub1, rm_w, 0));
                    ops.push(op_un(PcodeOp::IntSExt, t_ext, t_sub1));
                    t_ext
                }
                5 => {
                    ops.push(self.subpiece(t_sub2, rm_w, 0));
                    ops.push(op_un(PcodeOp::IntSExt, t_ext, t_sub2));
                    t_ext
                }
                _ => {
                    ops.push(op_un(PcodeOp::IntSExt, t_ext, rm_w));
                    t_ext
                }
            }
        } else {
            match opt {
                0 => {
                    ops.push(self.subpiece(t_sub1, rm_w, 0));
                    ops.push(op_un(PcodeOp::IntZExt, t_ext, t_sub1));
                    t_ext
                }
                1 => {
                    ops.push(self.subpiece(t_sub2, rm_w, 0));
                    ops.push(op_un(PcodeOp::IntZExt, t_ext, t_sub2));
                    t_ext
                }
                4 => {
                    ops.push(self.subpiece(t_sub1, rm_w, 0));
                    ops.push(op_un(PcodeOp::IntSExt, t_ext, t_sub1));
                    t_ext
                }
                5 => {
                    ops.push(self.subpiece(t_sub2, rm_w, 0));
                    ops.push(op_un(PcodeOp::IntSExt, t_ext, t_sub2));
                    t_ext
                }
                _ => rm_w,
            }
        };

        let rhs = if imm3 == 0 {
            ext_vn
        } else {
            let t_sh = uniq_vn(self.uniq_sp, self.uniq_base, 5, sz);
            ops.push(op_bin(
                PcodeOp::IntLeft,
                t_sh,
                ext_vn,
                const_vn(self.const_sp, u64::from(imm3), sz),
            ));
            t_sh
        };

        let res = uniq_vn(self.uniq_sp, self.uniq_base, 0, sz);
        if set_flags {
            let [cy, ov, ng, zr] = self.nzcv?;
            let [tcy, tov, tng, tzr] = self.tmp_flags?;
            if is_sub {
                ops.push(op_bin(PcodeOp::IntLessEqual, tcy, rhs, lhs));
                ops.push(op_bin(PcodeOp::IntSBorrow, tov, lhs, rhs));
                ops.push(op_bin(PcodeOp::IntSub, res, lhs, rhs));
            } else {
                ops.push(op_bin(PcodeOp::IntCarry, tcy, lhs, rhs));
                ops.push(op_bin(PcodeOp::IntSCarry, tov, lhs, rhs));
                ops.push(op_bin(PcodeOp::IntAdd, res, lhs, rhs));
            }
            ops.push(op_bin(
                PcodeOp::IntSLess,
                tng,
                res,
                const_vn(self.const_sp, 0, sz),
            ));
            ops.push(op_bin(
                PcodeOp::IntEqual,
                tzr,
                res,
                const_vn(self.const_sp, 0, sz),
            ));
            if rd < 31 {
                self.write_gpr(&mut ops, rd, res, is_64);
            }
            ops.push(op_copy(ng, tng));
            ops.push(op_copy(zr, tzr));
            ops.push(op_copy(cy, tcy));
            ops.push(op_copy(ov, tov));
        } else if is_sub {
            ops.push(op_bin(PcodeOp::IntSub, res, lhs, rhs));
            self.write_gpr_or_sp(&mut ops, rd, res, is_64);
        } else {
            if let Some([tcy, tov, tng, tzr]) = self.tmp_flags {
                ops.push(op_bin(PcodeOp::IntCarry, tcy, lhs, rhs));
                ops.push(op_bin(PcodeOp::IntSCarry, tov, lhs, rhs));
                ops.push(op_bin(PcodeOp::IntAdd, res, lhs, rhs));
                ops.push(op_bin(
                    PcodeOp::IntSLess,
                    tng,
                    res,
                    const_vn(self.const_sp, 0, sz),
                ));
                ops.push(op_bin(
                    PcodeOp::IntEqual,
                    tzr,
                    res,
                    const_vn(self.const_sp, 0, sz),
                ));
            } else {
                ops.push(op_bin(PcodeOp::IntAdd, res, lhs, rhs));
            }
            self.write_gpr_or_sp(&mut ops, rd, res, is_64);
        }

        let (mnem, txt) = if exec_only {
            ("", String::new())
        } else {
            let rn_s = reg_sp_name_w(rn, is_64);
            let rm_is_64 = is_64 && matches!(opt, 3 | 7);
            let rm_s = reg_zr_name(rm, rm_is_64);
            let lsl_opt = if is_64 { 3 } else { 2 };
            let is_lsl_special = opt == lsl_opt
                && ((set_flags && rn == 31) || (!set_flags && (rd == 31 || rn == 31)));
            let ext_sfx = if is_lsl_special {
                if imm3 == 0 {
                    String::new()
                } else {
                    format!(", LSL  #{imm3:#x}")
                }
            } else if imm3 == 0 {
                format!(", {}", EXT_NAMES[opt])
            } else {
                format!(", {}  #{imm3:#x}", EXT_NAMES[opt])
            };
            if set_flags && rd == 31 {
                (
                    if is_sub { "cmp" } else { "cmn" },
                    format!("{rn_s}, {rm_s}{ext_sfx}"),
                )
            } else {
                let rd_s = if set_flags {
                    reg_zr_name(rd, is_64)
                } else {
                    reg_sp_name_w(rd, is_64)
                };
                let mn = match (is_sub, set_flags) {
                    (false, false) => "add",
                    (false, true) => "adds",
                    (true, false) => "sub",
                    (true, true) => "subs",
                };
                (mn, format!("{rd_s}, {rn_s}, {rm_s}{ext_sfx}"))
            }
        };
        Some(self.finish(addr, exec_only, mnem, txt, ops))
    }

    fn decode_dp1(&self, addr: Address, word: u32, exec_only: bool) -> Option<DecodedInst> {
        let is_64 = (word >> 31) != 0;
        let opc = (word >> 10) & 0x3f;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rd = (word & 0x1f) as usize;
        let mnem = match (is_64, opc) {
            (_, 0x00) => "rbit",
            (_, 0x01) => "rev16",
            (false, 0x02) => "rev",
            (true, 0x02) => "rev32",
            (true, 0x03) => "rev",
            (_, 0x04) => "clz",
            (_, 0x05) => "cls",
            _ => return None,
        };
        let sz = if is_64 { 8 } else { 4 };
        let src = self.reg_or_zero(rn, is_64);
        let mut ops = Vec::with_capacity(32);

        if rd < 31 {
            match opc {
                0x04 => {
                    ops.push(op_un(PcodeOp::LzCount, self.x[rd], src));
                }
                0x05 => {
                    let sh = uniq_vn(self.uniq_sp, self.uniq_base, 0, sz);
                    let xr = uniq_vn(self.uniq_sp, self.uniq_base, 1, sz);
                    let or1 = uniq_vn(self.uniq_sp, self.uniq_base, 2, sz);
                    ops.push(op_bin(
                        PcodeOp::IntLeft,
                        sh,
                        src,
                        const_vn(self.const_sp, 1, 4),
                    ));
                    ops.push(op_bin(PcodeOp::IntXor, xr, src, sh));
                    ops.push(op_bin(
                        PcodeOp::IntOr,
                        or1,
                        xr,
                        const_vn(self.const_sp, 1, sz),
                    ));
                    ops.push(op_un(PcodeOp::LzCount, self.x[rd], or1));
                }
                0x00 => {
                    let acc = uniq_vn(self.uniq_sp, self.uniq_base, 0, sz);
                    ops.push(op_copy(acc, src));
                    if is_64 {
                        self.emit_swap_step(&mut ops, acc, 0xaaaa_aaaa_aaaa_aaaa, 1);
                        self.emit_swap_step(&mut ops, acc, 0xcccc_cccc_cccc_cccc, 2);
                        self.emit_swap_step(&mut ops, acc, 0xf0f0_f0f0_f0f0_f0f0, 4);
                        self.emit_swap_step(&mut ops, acc, 0xff00_ff00_ff00_ff00, 8);
                        self.emit_swap_step(&mut ops, acc, 0xffff_0000_ffff_0000, 16);
                        self.emit_half_swap(&mut ops, acc, 32, self.x[rd]);
                    } else {
                        self.emit_swap_step(&mut ops, acc, 0xaaaa_aaaa, 1);
                        self.emit_swap_step(&mut ops, acc, 0xcccc_cccc, 2);
                        self.emit_swap_step(&mut ops, acc, 0xf0f0_f0f0, 4);
                        self.emit_swap_step(&mut ops, acc, 0xff00_ff00, 8);
                        self.emit_half_swap(&mut ops, acc, 16, acc);
                        ops.push(op_un(PcodeOp::IntZExt, self.x[rd], acc));
                    }
                }
                0x01 => {
                    let acc = uniq_vn(self.uniq_sp, self.uniq_base, 0, sz);
                    ops.push(op_copy(acc, src));
                    let mask = if is_64 {
                        0xff00_ff00_ff00_ff00
                    } else {
                        0xff00_ff00
                    };
                    self.emit_swap_step(&mut ops, acc, mask, 8);
                    self.write_gpr(&mut ops, rd, acc, is_64);
                }
                0x02 => {
                    let acc = uniq_vn(self.uniq_sp, self.uniq_base, 0, sz);
                    ops.push(op_copy(acc, src));
                    if is_64 {
                        self.emit_swap_step(&mut ops, acc, 0xff00_ff00_ff00_ff00, 8);
                        self.emit_swap_step(&mut ops, acc, 0xffff_0000_ffff_0000, 16);
                        ops.push(op_copy(self.x[rd], acc));
                    } else {
                        self.emit_swap_step(&mut ops, acc, 0xff00_ff00, 8);
                        self.emit_half_swap(&mut ops, acc, 16, acc);
                        ops.push(op_un(PcodeOp::IntZExt, self.x[rd], acc));
                    }
                }
                _ => {
                    // 64-bit `rev`
                    let acc = uniq_vn(self.uniq_sp, self.uniq_base, 0, 8);
                    ops.push(op_copy(acc, src));
                    self.emit_swap_step(&mut ops, acc, 0xff00_ff00_ff00_ff00, 8);
                    self.emit_swap_step(&mut ops, acc, 0xffff_0000_ffff_0000, 16);
                    self.emit_half_swap(&mut ops, acc, 32, self.x[rd]);
                }
            }
        }
        let txt = if exec_only {
            String::new()
        } else {
            format!("{}, {}", reg_zr_name(rd, is_64), reg_zr_name(rn, is_64))
        };
        Some(self.finish(addr, exec_only, mnem, txt, ops))
    }

    fn emit_swap_step(&self, ops: &mut Vec<PcodeInst>, acc: Varnode, hi_mask: u64, shift: u64) {
        let sz = acc.size;
        let lo_mask = if sz == 8 {
            !hi_mask
        } else {
            (!hi_mask) & 0xffff_ffff
        };
        let t1 = uniq_vn(self.uniq_sp, self.uniq_base, 1, sz);
        let t2 = uniq_vn(self.uniq_sp, self.uniq_base, 2, sz);
        let t3 = uniq_vn(self.uniq_sp, self.uniq_base, 3, sz);
        let t4 = uniq_vn(self.uniq_sp, self.uniq_base, 4, sz);
        ops.push(op_bin(
            PcodeOp::IntAnd,
            t1,
            acc,
            const_vn(self.const_sp, hi_mask, sz),
        ));
        ops.push(op_bin(
            PcodeOp::IntRight,
            t2,
            t1,
            const_vn(self.const_sp, shift, 4),
        ));
        ops.push(op_bin(
            PcodeOp::IntAnd,
            t3,
            acc,
            const_vn(self.const_sp, lo_mask, sz),
        ));
        ops.push(op_bin(
            PcodeOp::IntLeft,
            t4,
            t3,
            const_vn(self.const_sp, shift, 4),
        ));
        ops.push(op_bin(PcodeOp::IntOr, acc, t2, t4));
    }

    fn emit_half_swap(&self, ops: &mut Vec<PcodeInst>, acc: Varnode, shift: u64, dst: Varnode) {
        let sz = acc.size;
        let t1 = uniq_vn(self.uniq_sp, self.uniq_base, 1, sz);
        let t2 = uniq_vn(self.uniq_sp, self.uniq_base, 2, sz);
        ops.push(op_bin(
            PcodeOp::IntRight,
            t1,
            acc,
            const_vn(self.const_sp, shift, 4),
        ));
        ops.push(op_bin(
            PcodeOp::IntLeft,
            t2,
            acc,
            const_vn(self.const_sp, shift, 4),
        ));
        ops.push(op_bin(PcodeOp::IntOr, dst, t1, t2));
    }

    fn emit_add_with_carry_flags(
        &self,
        ops: &mut Vec<PcodeInst>,
        op1: Varnode,
        op2: Varnode,
        cy: Varnode,
        tcy: Varnode,
        tov: Varnode,
    ) {
        let sz = op1.size;
        let cin = uniq_vn(self.uniq_sp, self.uniq_base, 4, sz);
        let tmp = uniq_vn(self.uniq_sp, self.uniq_base, 5, sz);
        let c1 = uniq_vn(self.uniq_sp, self.uniq_base, 6, 1);
        let c2 = uniq_vn(self.uniq_sp, self.uniq_base, 7, 1);
        let v1 = uniq_vn(self.uniq_sp, self.uniq_base, 8, 1);
        let v2 = uniq_vn(self.uniq_sp, self.uniq_base, 9, 1);
        ops.push(op_un(PcodeOp::IntZExt, cin, cy));
        ops.push(op_bin(PcodeOp::IntAdd, tmp, op1, op2));
        ops.push(op_bin(PcodeOp::IntCarry, c1, op1, op2));
        ops.push(op_bin(PcodeOp::IntCarry, c2, tmp, cin));
        ops.push(op_bin(PcodeOp::BoolOr, tcy, c1, c2));
        ops.push(op_bin(PcodeOp::IntSCarry, v1, op1, op2));
        ops.push(op_bin(PcodeOp::IntSCarry, v2, tmp, cin));
        ops.push(op_bin(PcodeOp::BoolXor, tov, v1, v2));
    }

    fn decode_adc_sbc(&self, addr: Address, word: u32, exec_only: bool) -> Option<DecodedInst> {
        let [cy, ov, ng, zr] = self.nzcv?;
        let is_64 = (word >> 31) != 0;
        let is_sub = ((word >> 30) & 1) != 0;
        let set_flags = ((word >> 29) & 1) != 0;
        let rm = ((word >> 16) & 0x1f) as usize;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rd = (word & 0x1f) as usize;
        let sz = if is_64 { 8 } else { 4 };
        let is_ngc = is_sub && rn == 31;

        // Ghidra's 32-bit `sbcs`/`ngcs` evaluates `resultflags(Rd_GPR32)`; when `rd == 31`
        // (`wzr`), leave that corner case to SLEIGH so flag semantics stay 100% identical.
        if is_sub && set_flags && !is_64 && rd == 31 {
            return None;
        }
        // Likewise for 64-bit `adc`/`adcs`/`sbcs`/`ngcs` with `rd == 31` (`xzr`).
        if set_flags && rd == 31 {
            return None;
        }

        let src_n = self.reg_or_zero(rn, is_64);
        let src_m = self.reg_or_zero(rm, is_64);
        let mut ops = Vec::with_capacity(20);

        if !is_sub {
            let [tcy, tov, tng, tzr] = self.tmp_flags?;
            self.emit_add_with_carry_flags(&mut ops, src_n, src_m, cy, tcy, tov);
            let sum1 = uniq_vn(self.uniq_sp, self.uniq_base, 0, sz);
            let cin = uniq_vn(self.uniq_sp, self.uniq_base, 1, sz);
            let res = uniq_vn(self.uniq_sp, self.uniq_base, 2, sz);
            ops.push(op_bin(PcodeOp::IntAdd, sum1, src_n, src_m));
            ops.push(op_un(PcodeOp::IntZExt, cin, cy));
            ops.push(op_bin(PcodeOp::IntAdd, res, sum1, cin));
            if rd < 31 {
                self.write_gpr(&mut ops, rd, res, is_64);
            }
            ops.push(op_bin(
                PcodeOp::IntSLess,
                tng,
                res,
                const_vn(self.const_sp, 0, sz),
            ));
            ops.push(op_bin(
                PcodeOp::IntEqual,
                tzr,
                res,
                const_vn(self.const_sp, 0, sz),
            ));
            if set_flags {
                ops.push(op_copy(cy, tcy));
                ops.push(op_copy(zr, tzr));
                ops.push(op_copy(ng, tng));
                ops.push(op_copy(ov, tov));
            }
        } else {
            let ncy = uniq_vn(self.uniq_sp, self.uniq_base, 0, 1);
            let zncy = uniq_vn(self.uniq_sp, self.uniq_base, 1, sz);
            let adj = uniq_vn(self.uniq_sp, self.uniq_base, 2, sz);
            let res = uniq_vn(self.uniq_sp, self.uniq_base, 3, sz);
            ops.push(op_un(PcodeOp::BoolNegate, ncy, cy));
            ops.push(op_un(PcodeOp::IntZExt, zncy, ncy));
            ops.push(op_bin(PcodeOp::IntAdd, adj, src_m, zncy));
            if set_flags {
                let [tcy, tov, tng, tzr] = self.tmp_flags?;
                let inv = uniq_vn(self.uniq_sp, self.uniq_base, 10, sz);
                if is_ngc {
                    ops.push(op_un(PcodeOp::IntNegate, inv, adj));
                    self.emit_add_with_carry_flags(
                        &mut ops,
                        const_vn(self.const_sp, 0, sz),
                        inv,
                        cy,
                        tcy,
                        tov,
                    );
                } else {
                    ops.push(op_un(PcodeOp::IntNegate, inv, src_m));
                    self.emit_add_with_carry_flags(&mut ops, src_n, inv, cy, tcy, tov);
                }
                if is_ngc {
                    ops.push(op_un(PcodeOp::Int2Comp, res, adj));
                } else {
                    ops.push(op_bin(PcodeOp::IntSub, res, src_n, adj));
                }
                if rd < 31 {
                    self.write_gpr(&mut ops, rd, res, is_64);
                }
                ops.push(op_bin(
                    PcodeOp::IntSLess,
                    tng,
                    res,
                    const_vn(self.const_sp, 0, sz),
                ));
                ops.push(op_bin(
                    PcodeOp::IntEqual,
                    tzr,
                    res,
                    const_vn(self.const_sp, 0, sz),
                ));
                ops.push(op_copy(ng, tng));
                ops.push(op_copy(zr, tzr));
                ops.push(op_copy(cy, tcy));
                ops.push(op_copy(ov, tov));
            } else {
                if is_ngc {
                    ops.push(op_un(PcodeOp::Int2Comp, res, adj));
                } else {
                    ops.push(op_bin(PcodeOp::IntSub, res, src_n, adj));
                }
                if rd < 31 {
                    self.write_gpr(&mut ops, rd, res, is_64);
                }
            }
        }

        let (mnem, txt) = if exec_only {
            ("", String::new())
        } else if is_ngc {
            (
                if set_flags { "ngcs" } else { "ngc" },
                format!("{}, {}", reg_zr_name(rd, is_64), reg_zr_name(rm, is_64)),
            )
        } else {
            let mn = match (is_sub, set_flags) {
                (false, false) => "adc",
                (false, true) => "adcs",
                (true, false) => "sbc",
                (true, true) => "sbcs",
            };
            (
                mn,
                format!(
                    "{}, {}, {}",
                    reg_zr_name(rd, is_64),
                    reg_zr_name(rn, is_64),
                    reg_zr_name(rm, is_64)
                ),
            )
        };
        Some(self.finish(addr, exec_only, mnem, txt, ops))
    }

    fn decode_udiv_sdiv(&self, addr: Address, word: u32, exec_only: bool) -> Option<DecodedInst> {
        let is_64 = (word >> 31) != 0;
        let is_signed = ((word >> 10) & 1) != 0;
        let rm = ((word >> 16) & 0x1f) as usize;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rd = (word & 0x1f) as usize;
        let sz = if is_64 { 8 } else { 4 };
        let src_n = self.reg_or_zero(rn, is_64);
        let src_m = self.reg_or_zero(rm, is_64);
        let tmp = uniq_vn(self.uniq_sp, self.uniq_base, 0, sz);
        let is_zero = uniq_vn(self.uniq_sp, self.uniq_base, 1, 1);
        let div_op = if is_signed {
            PcodeOp::IntSDiv
        } else {
            PcodeOp::IntDiv
        };
        let mut ops = Vec::with_capacity(5);
        ops.push(op_copy(tmp, const_vn(self.const_sp, 0, sz)));
        ops.push(op_bin(
            PcodeOp::IntEqual,
            is_zero,
            src_m,
            const_vn(self.const_sp, 0, sz),
        ));
        ops.push(op_cbranch(const_vn(self.const_sp, 2, 4), is_zero));
        ops.push(op_bin(div_op, tmp, src_n, src_m));
        if rd < 31 {
            self.write_gpr(&mut ops, rd, tmp, is_64);
        }
        let mnem = if is_signed { "sdiv" } else { "udiv" };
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

    fn decode_dp3(&self, addr: Address, word: u32, exec_only: bool) -> Option<DecodedInst> {
        let is_64 = (word >> 31) != 0;
        let op31 = (word >> 21) & 7;
        let rm = ((word >> 16) & 0x1f) as usize;
        let o0 = (word >> 15) & 1;
        let ra = ((word >> 10) & 0x1f) as usize;
        let rn = ((word >> 5) & 0x1f) as usize;
        let rd = (word & 0x1f) as usize;

        let meta = match (is_64, op31, o0, ra == 31) {
            (false, 0, 0, false) => Dp3Meta {
                emit_madd32_flags: true,
                ..dp3("madd", false, false, false, false, true)
            },
            (true, 0, 0, false) => dp3("madd", true, true, false, false, true),
            (_, 0, 1, true) => dp3("mneg", is_64, is_64, false, true, false),
            (_, 0, 1, false) => dp3("msub", is_64, is_64, false, true, true),
            (true, 1, 0, true) => dp3("smull", true, false, true, false, false),
            (true, 1, 0, false) => dp3("smaddl", true, false, true, false, true),
            (true, 1, 1, true) => Dp3Meta {
                emit_smnegl_flags: true,
                ..dp3("smnegl", true, false, true, true, false)
            },
            (true, 1, 1, false) => dp3("smsubl", true, false, true, true, true),
            (true, 2, 0, _) => dp3_high("smulh", true),
            (true, 5, 0, true) => dp3("umull", true, false, false, false, false),
            (true, 5, 0, false) => dp3("umaddl", true, false, false, false, true),
            (true, 5, 1, true) => dp3("umnegl", true, false, false, true, false),
            (true, 5, 1, false) => dp3("umsubl", true, false, false, true, true),
            (true, 6, 0, _) => dp3_high("umulh", false),
            _ => return None,
        };

        let mut ops = Vec::with_capacity(6);
        if meta.is_high {
            if rd < 31 {
                let ext_op = if meta.is_signed {
                    PcodeOp::IntSExt
                } else {
                    PcodeOp::IntZExt
                };
                let a16 = uniq_vn(self.uniq_sp, self.uniq_base, 0, 16);
                let b16 = uniq_vn(self.uniq_sp, self.uniq_base, 1, 16);
                let p16 = uniq_vn(self.uniq_sp, self.uniq_base, 2, 16);
                ops.push(op_un(ext_op, a16, self.x_or_zero(rn)));
                ops.push(op_un(ext_op, b16, self.x_or_zero(rm)));
                ops.push(op_bin(PcodeOp::IntMult, p16, a16, b16));
                ops.push(self.subpiece(self.x[rd], p16, 8));
            }
        } else {
            let sz = if meta.is_64_out { 8 } else { 4 };
            let prod = uniq_vn(self.uniq_sp, self.uniq_base, 2, sz);
            if meta.is_64_out && !meta.is_64_src {
                let ext_op = if meta.is_signed {
                    PcodeOp::IntSExt
                } else {
                    PcodeOp::IntZExt
                };
                let en = uniq_vn(self.uniq_sp, self.uniq_base, 0, 8);
                let em = uniq_vn(self.uniq_sp, self.uniq_base, 1, 8);
                ops.push(op_un(ext_op, en, self.reg_or_zero(rn, false)));
                ops.push(op_un(ext_op, em, self.reg_or_zero(rm, false)));
                ops.push(op_bin(PcodeOp::IntMult, prod, en, em));
            } else {
                ops.push(op_bin(
                    PcodeOp::IntMult,
                    prod,
                    self.reg_or_zero(rn, meta.is_64_src),
                    self.reg_or_zero(rm, meta.is_64_src),
                ));
            }

            if meta.emit_madd32_flags
                && let Some([tcy, tov, _, _]) = self.tmp_flags
            {
                let ra_v = self.reg_or_zero(ra, false);
                ops.push(op_bin(PcodeOp::IntCarry, tcy, ra_v, prod));
                ops.push(op_bin(PcodeOp::IntSCarry, tov, ra_v, prod));
            }
            if meta.emit_smnegl_flags
                && let Some([tcy, tov, _, _]) = self.tmp_flags
            {
                let zero8 = const_vn(self.const_sp, 0, 8);
                ops.push(op_bin(PcodeOp::IntEqual, tcy, zero8, prod));
                ops.push(op_bin(PcodeOp::IntSBorrow, tov, zero8, prod));
            }

            let res = uniq_vn(self.uniq_sp, self.uniq_base, 3, sz);
            if meta.has_ra {
                let ra_v = self.reg_or_zero(ra, meta.is_64_out);
                let acc_op = if meta.is_sub {
                    PcodeOp::IntSub
                } else {
                    PcodeOp::IntAdd
                };
                ops.push(op_bin(acc_op, res, ra_v, prod));
            } else if meta.is_sub {
                ops.push(op_un(PcodeOp::Int2Comp, res, prod));
            } else {
                ops.push(op_copy(res, prod));
            }
            if rd < 31 {
                self.write_gpr(&mut ops, rd, res, meta.is_64_out);
            }
        }

        let txt = if exec_only {
            String::new()
        } else if meta.has_ra {
            format!(
                "{}, {}, {}, {}",
                reg_zr_name(rd, meta.is_64_out),
                reg_zr_name(rn, meta.is_64_src),
                reg_zr_name(rm, meta.is_64_src),
                reg_zr_name(ra, meta.is_64_out)
            )
        } else {
            format!(
                "{}, {}, {}",
                reg_zr_name(rd, meta.is_64_out),
                reg_zr_name(rn, meta.is_64_src),
                reg_zr_name(rm, meta.is_64_src)
            )
        };
        Some(self.finish(addr, exec_only, meta.mnem, txt, ops))
    }

    fn decode_bfm_insert(&self, addr: Address, word: u32, exec_only: bool) -> Option<DecodedInst> {
        let is_64 = (word >> 31) != 0;
        let n = (word >> 22) & 1;
        if n != u32::from(is_64) {
            return None;
        }
        let immr = (word >> 16) & 0x3f;
        let imms = (word >> 10) & 0x3f;
        let bits = if is_64 { 64u32 } else { 32u32 };
        if !is_64 && (immr >= 32 || imms >= 32) {
            return None;
        }
        let rn = ((word >> 5) & 0x1f) as usize;
        let rd = (word & 0x1f) as usize;
        let sz = bits / 8;
        let full = if is_64 { u64::MAX } else { u64::from(u32::MAX) };

        let mut ops = Vec::with_capacity(6);
        let (mnem, txt) = if imms >= immr {
            let width = imms - immr + 1;
            let mask = if width == bits {
                full
            } else {
                (1u64 << width) - 1
            };
            if rd < 31 {
                let src = self.reg_or_zero(rn, is_64);
                let dst = self.reg_or_zero(rd, is_64);
                let t_sh = uniq_vn(self.uniq_sp, self.uniq_base, 0, sz);
                let t_src = uniq_vn(self.uniq_sp, self.uniq_base, 1, sz);
                let t_dst = uniq_vn(self.uniq_sp, self.uniq_base, 2, sz);
                let res = uniq_vn(self.uniq_sp, self.uniq_base, 3, sz);
                let shifted = if immr == 0 {
                    src
                } else {
                    ops.push(op_bin(
                        PcodeOp::IntRight,
                        t_sh,
                        src,
                        const_vn(self.const_sp, u64::from(immr), sz),
                    ));
                    t_sh
                };
                ops.push(op_bin(
                    PcodeOp::IntAnd,
                    t_src,
                    shifted,
                    const_vn(self.const_sp, mask, sz),
                ));
                ops.push(op_bin(
                    PcodeOp::IntAnd,
                    t_dst,
                    dst,
                    const_vn(self.const_sp, (!mask) & full, sz),
                ));
                ops.push(op_bin(PcodeOp::IntOr, res, t_dst, t_src));
                self.write_gpr(&mut ops, rd, res, is_64);
            }
            let t = if exec_only {
                String::new()
            } else {
                format!(
                    "{}, {}, #{immr:#x}, #{width:#x}",
                    reg_zr_name(rd, is_64),
                    reg_zr_name(rn, is_64)
                )
            };
            ("bfxil", t)
        } else {
            let lsb = bits - immr;
            let width = imms + 1;
            let mask = ((1u64 << width) - 1) << lsb;
            if rd < 31 {
                let src = self.reg_or_zero(rn, is_64);
                let dst = self.reg_or_zero(rd, is_64);
                let t_sh = uniq_vn(self.uniq_sp, self.uniq_base, 0, sz);
                let t_src = uniq_vn(self.uniq_sp, self.uniq_base, 1, sz);
                let t_dst = uniq_vn(self.uniq_sp, self.uniq_base, 2, sz);
                let res = uniq_vn(self.uniq_sp, self.uniq_base, 3, sz);
                ops.push(op_bin(
                    PcodeOp::IntLeft,
                    t_sh,
                    src,
                    const_vn(self.const_sp, u64::from(lsb), 4),
                ));
                ops.push(op_bin(
                    PcodeOp::IntAnd,
                    t_src,
                    t_sh,
                    const_vn(self.const_sp, mask, sz),
                ));
                ops.push(op_bin(
                    PcodeOp::IntAnd,
                    t_dst,
                    dst,
                    const_vn(self.const_sp, (!mask) & full, sz),
                ));
                ops.push(op_bin(PcodeOp::IntOr, res, t_dst, t_src));
                self.write_gpr(&mut ops, rd, res, is_64);
            }
            let t = if exec_only {
                String::new()
            } else {
                format!(
                    "{}, {}, #{immr:#x}, #{imms:#x}",
                    reg_zr_name(rd, is_64),
                    reg_zr_name(rn, is_64)
                )
            };
            ("bfm", t)
        };
        Some(self.finish(addr, exec_only, mnem, txt, ops))
    }

    #[inline]
    fn write_gpr_or_sp(&self, ops: &mut Vec<PcodeInst>, rd: usize, res: Varnode, is_64: bool) {
        if rd < 31 {
            self.write_gpr(ops, rd, res, is_64);
        } else if is_64 {
            ops.push(op_copy(self.sp, res));
        } else {
            ops.push(op_un(PcodeOp::IntZExt, self.sp, res));
        }
    }

    #[inline]
    fn subpiece(&self, dst: Varnode, src: Varnode, byte_off: u64) -> PcodeInst {
        PcodeInst {
            op: PcodeOp::SubPiece,
            output: Some(dst),
            inputs: vec![src, const_vn(self.const_sp, byte_off, 4)],
            target_space: None,
            user_op: None,
        }
    }
}

#[inline]
const fn reg_sp_name_w(idx: usize, is_64: bool) -> &'static str {
    if is_64 {
        reg_sp_name(idx)
    } else if idx < 31 {
        reg_zr_name(idx, false)
    } else {
        "wsp"
    }
}
