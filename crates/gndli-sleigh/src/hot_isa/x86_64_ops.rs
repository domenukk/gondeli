//! ALU, flag, condition-code, `MOVZX`, `CMOVcc`, `SETcc`, and shift/rotate helpers for `x86_64`.

use gndli_core::{Address, Varnode};

use crate::hot_isa::{const_vn, op_bin, op_cbranch, op_copy, op_un, ram_vn, uniq_vn};
use crate::model::{DecodedInst, PcodeInst, PcodeOp};

use super::x86_64::X86HotTable;
use super::x86_64_modrm::{ModRm, RexInfo, decode_modrm, fmt_x86_imm, reg_name};

const JCC_NAMES: [&str; 16] = [
    "JO", "JNO", "JC", "JNC", "JZ", "JNZ", "JBE", "JA", "JS", "JNS", "JP", "JNP", "JL", "JGE",
    "JLE", "JG",
];

const CMOV_NAMES: [&str; 16] = [
    "CMOVO", "CMOVNO", "CMOVC", "CMOVNC", "CMOVZ", "CMOVNZ", "CMOVBE", "CMOVA", "CMOVS", "CMOVNS",
    "CMOVP", "CMOVNP", "CMOVL", "CMOVGE", "CMOVLE", "CMOVG",
];

const SETCC_NAMES: [&str; 16] = [
    "SETO", "SETNO", "SETC", "SETNC", "SETZ", "SETNZ", "SETBE", "SETA", "SETS", "SETNS", "SETP",
    "SETNP", "SETL", "SETGE", "SETLE", "SETG",
];

struct ShiftRotOne {
    sub: usize,
    src: Varnode,
    res: Varnode,
    sz: u32,
    bits: u32,
    rm: usize,
    is_64: bool,
}

impl X86HotTable {
    pub(super) fn decode_movzx(
        &self,
        addr: Address,
        bytes: &[u8],
        modrm_off: usize,
        src_sz: u32,
        rex: RexInfo,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let m = decode_modrm(bytes, modrm_off, rex)?;
        let (reg, mlen) = m.reg_and_len();
        if src_sz == 1
            && let ModRm::Reg { rm, .. } = m
            && !rex.has_rex
            && (4..=7).contains(&rm)
        {
            return None; // AH/CH/DH/BH without REX
        }
        let total = (modrm_off + mlen) as u8;
        let next_ip = addr.offset.wrapping_add(u64::from(total));
        let mut ops = Vec::with_capacity(5);
        let (src, src_txt) = self.read_rm_sized(&mut ops, &m, next_ip, src_sz, exec_only, 0);
        if rex.w {
            ops.push(op_un(PcodeOp::IntZExt, self.r64[reg], src));
        } else {
            ops.push(op_un(PcodeOp::IntZExt, self.r32[reg], src));
            ops.push(op_un(PcodeOp::IntZExt, self.r64[reg], self.r32[reg]));
        }
        let txt = if exec_only {
            String::new()
        } else {
            format!("{},{src_txt}", reg_name(reg, rex.w))
        };
        Some(self.finish_owned(addr, total, exec_only, "MOVZX", txt, ops))
    }

    pub(super) fn decode_cmovcc(
        &self,
        addr: Address,
        bytes: &[u8],
        modrm_off: usize,
        cc: usize,
        rex: RexInfo,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let m = decode_modrm(bytes, modrm_off, rex)?;
        let (reg, mlen) = m.reg_and_len();
        let total = (modrm_off + mlen) as u8;
        let next_ip = addr.offset.wrapping_add(u64::from(total));
        let sz = if rex.w { 8 } else { 4 };
        let mut ops = Vec::with_capacity(12);
        let (src, src_txt) = self.read_rm(&mut ops, &m, next_ip, rex.w, exec_only, 0);
        let tmp = uniq_vn(self.uniq_sp, self.uniq_base, 4, sz);
        ops.push(op_copy(tmp, src));
        if !rex.w {
            // `check_Reg32_dest` runs unconditionally even when the condition is false.
            ops.push(op_un(PcodeOp::IntZExt, self.r64[reg], self.r32[reg]));
        }
        let cond = uniq_vn(self.uniq_sp, self.uniq_base, 0, 1);
        let not_cond = uniq_vn(self.uniq_sp, self.uniq_base, 3, 1);
        self.emit_cond(&mut ops, cc, cond);
        ops.push(op_un(PcodeOp::BoolNegate, not_cond, cond));
        ops.push(op_cbranch(ram_vn(self.ram_sp, next_ip, 8), not_cond));
        if rex.w {
            ops.push(op_copy(self.r64[reg], tmp));
        } else {
            ops.push(op_copy(self.r32[reg], tmp));
        }
        let txt = if exec_only {
            String::new()
        } else {
            format!("{},{src_txt}", reg_name(reg, rex.w))
        };
        Some(self.finish_owned(addr, total, exec_only, CMOV_NAMES[cc], txt, ops))
    }

    pub(super) fn decode_setcc(
        &self,
        addr: Address,
        bytes: &[u8],
        modrm_off: usize,
        cc: usize,
        rex: RexInfo,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let m = decode_modrm(bytes, modrm_off, rex)?;
        let (_, mlen) = m.reg_and_len();
        if let ModRm::Reg { rm, .. } = m
            && !rex.has_rex
            && (4..=7).contains(&rm)
        {
            return None; // AH/CH/DH/BH without REX
        }
        let total = (modrm_off + mlen) as u8;
        let next_ip = addr.offset.wrapping_add(u64::from(total));
        let mut ops = Vec::with_capacity(8);
        let cond = uniq_vn(self.uniq_sp, self.uniq_base, 0, 1);
        self.emit_cond(&mut ops, cc, cond);
        let dst_txt = self.write_rm8(&mut ops, &m, next_ip, cond, exec_only);
        Some(self.finish_owned(addr, total, exec_only, SETCC_NAMES[cc], dst_txt, ops))
    }

    /// Decodes `ROL`/`ROR`/`SHL`/`SHR`/`SAR` on `r32/r64` for `C1` (imm8), `D1` (1), and `D3` (CL).
    pub(super) fn decode_shift_rot(
        &self,
        addr: Address,
        bytes: &[u8],
        op: u8,
        op_off: usize,
        rex: RexInfo,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let ModRm::Reg { reg, rm, len } = decode_modrm(bytes, op_off + 1, rex)? else {
            return None;
        };
        let sub = reg & 7;
        let is_rot = matches!(sub, 0 | 1);
        let is_shift = matches!(sub, 4 | 5 | 7);
        if !is_rot && !is_shift {
            return None;
        }
        let bits = if rex.w { 64u32 } else { 32u32 };
        let sz = bits / 8;
        let mask = u64::from(bits - 1);
        let src = if rex.w { self.r64[rm] } else { self.r32[rm] };
        let res = uniq_vn(self.uniq_sp, self.uniq_base, 2, sz);

        if op == 0xd1 {
            let total = (op_off + 1 + len) as u8;
            let mut ops = Vec::with_capacity(14);
            let mnem = self.emit_shift_rot_by_one(
                &mut ops,
                ShiftRotOne {
                    sub,
                    src,
                    res,
                    sz,
                    bits,
                    rm,
                    is_64: rex.w,
                },
            );
            let txt = if exec_only {
                String::new()
            } else {
                format!("{},0x1", reg_name(rm, rex.w))
            };
            return Some(self.finish_owned(addr, total, exec_only, mnem, txt, ops));
        }

        if op == 0xd3 {
            if !is_rot {
                return None; // variable shift CL flag semantics stay on SLEIGH
            }
            let total = (op_off + 1 + len) as u8;
            let mut ops = Vec::with_capacity(18);
            let cnt = uniq_vn(self.uniq_sp, self.uniq_base, 3, 1);
            let inv = uniq_vn(self.uniq_sp, self.uniq_base, 4, 1);
            let p1 = uniq_vn(self.uniq_sp, self.uniq_base, 5, sz);
            let p2 = uniq_vn(self.uniq_sp, self.uniq_base, 6, sz);
            ops.push(op_bin(
                PcodeOp::IntAnd,
                cnt,
                self.r8[1], // CL
                const_vn(self.const_sp, mask, 1),
            ));
            ops.push(op_bin(
                PcodeOp::IntSub,
                inv,
                const_vn(self.const_sp, u64::from(bits), 1),
                cnt,
            ));
            let (first_op, second_op, mnem) = if sub == 0 {
                (PcodeOp::IntLeft, PcodeOp::IntRight, "ROL")
            } else {
                (PcodeOp::IntRight, PcodeOp::IntLeft, "ROR")
            };
            ops.push(op_bin(first_op, p1, src, cnt));
            ops.push(op_bin(second_op, p2, src, inv));
            ops.push(op_bin(PcodeOp::IntOr, res, p1, p2));
            self.emit_rot_flags_dyn(&mut ops, sub == 0, res, cnt, sz);
            self.write_reg_res(&mut ops, rm, res, rex.w);
            let txt = if exec_only {
                String::new()
            } else {
                format!("{},CL", reg_name(rm, rex.w))
            };
            return Some(self.finish_owned(addr, total, exec_only, mnem, txt, ops));
        }

        // `op == 0xc1`: imm8 count
        if bytes.len() < op_off + 1 + len + 1 {
            return None;
        }
        let cnt = bytes[op_off + 1 + len];
        let eff = cnt & (mask as u8);
        if eff == 0 {
            return None;
        }
        let total = (op_off + 1 + len + 1) as u8;
        let mut ops = Vec::with_capacity(14);
        let mnem = if is_rot {
            let p1 = uniq_vn(self.uniq_sp, self.uniq_base, 3, sz);
            let p2 = uniq_vn(self.uniq_sp, self.uniq_base, 4, sz);
            let (first_op, second_op, m) = if sub == 0 {
                (PcodeOp::IntLeft, PcodeOp::IntRight, "ROL")
            } else {
                (PcodeOp::IntRight, PcodeOp::IntLeft, "ROR")
            };
            ops.push(op_bin(
                first_op,
                p1,
                src,
                const_vn(self.const_sp, u64::from(eff), 4),
            ));
            ops.push(op_bin(
                second_op,
                p2,
                src,
                const_vn(self.const_sp, u64::from(bits - u32::from(eff)), 4),
            ));
            ops.push(op_bin(PcodeOp::IntOr, res, p1, p2));
            if sub == 0 {
                let b0 = uniq_vn(self.uniq_sp, self.uniq_base, 5, sz);
                ops.push(op_bin(
                    PcodeOp::IntAnd,
                    b0,
                    res,
                    const_vn(self.const_sp, 1, sz),
                ));
                ops.push(op_bin(
                    PcodeOp::IntNotEqual,
                    self.cf,
                    b0,
                    const_vn(self.const_sp, 0, sz),
                ));
                if eff == 1 {
                    let msb = uniq_vn(self.uniq_sp, self.uniq_base, 6, 1);
                    ops.push(op_bin(
                        PcodeOp::IntSLess,
                        msb,
                        res,
                        const_vn(self.const_sp, 0, sz),
                    ));
                    ops.push(op_bin(PcodeOp::BoolXor, self.of, self.cf, msb));
                }
            } else {
                ops.push(op_bin(
                    PcodeOp::IntSLess,
                    self.cf,
                    res,
                    const_vn(self.const_sp, 0, sz),
                ));
                if eff == 1 {
                    let sh1 = uniq_vn(self.uniq_sp, self.uniq_base, 5, sz);
                    let msb2 = uniq_vn(self.uniq_sp, self.uniq_base, 6, 1);
                    ops.push(op_bin(
                        PcodeOp::IntLeft,
                        sh1,
                        res,
                        const_vn(self.const_sp, 1, 4),
                    ));
                    ops.push(op_bin(
                        PcodeOp::IntSLess,
                        msb2,
                        sh1,
                        const_vn(self.const_sp, 0, sz),
                    ));
                    ops.push(op_bin(PcodeOp::BoolXor, self.of, self.cf, msb2));
                }
            }
            self.write_reg_res(&mut ops, rm, res, rex.w);
            m
        } else {
            let (pop, m) = match sub {
                4 => (PcodeOp::IntLeft, "SHL"),
                5 => (PcodeOp::IntRight, "SHR"),
                _ => (PcodeOp::IntSRight, "SAR"),
            };
            ops.push(op_bin(
                pop,
                res,
                src,
                const_vn(self.const_sp, u64::from(eff), 4),
            ));
            let cf_t = uniq_vn(self.uniq_sp, self.uniq_base, 3, sz);
            let cf_sh = if sub == 4 {
                u64::from(bits - u32::from(eff))
            } else {
                u64::from(eff - 1)
            };
            ops.push(op_bin(
                PcodeOp::IntRight,
                cf_t,
                src,
                const_vn(self.const_sp, cf_sh, 4),
            ));
            let cf_b = uniq_vn(self.uniq_sp, self.uniq_base, 4, sz);
            ops.push(op_bin(
                PcodeOp::IntAnd,
                cf_b,
                cf_t,
                const_vn(self.const_sp, 1, sz),
            ));
            ops.push(op_bin(
                PcodeOp::IntNotEqual,
                self.cf,
                cf_b,
                const_vn(self.const_sp, 0, sz),
            ));
            if sub == 5 {
                // Ghidra `ia.sinc` writes `OF = (src s< 0)` (pre-shift MSB) on `SHR r, imm`.
                ops.push(op_bin(
                    PcodeOp::IntSLess,
                    self.of,
                    src,
                    const_vn(self.const_sp, 0, sz),
                ));
            } else if eff == 1 {
                if sub == 4 {
                    let msb = uniq_vn(self.uniq_sp, self.uniq_base, 8, 1);
                    ops.push(op_bin(
                        PcodeOp::IntSLess,
                        msb,
                        res,
                        const_vn(self.const_sp, 0, sz),
                    ));
                    ops.push(op_bin(PcodeOp::BoolXor, self.of, self.cf, msb));
                } else {
                    ops.push(op_copy(self.of, const_vn(self.const_sp, 0, 1)));
                }
            }
            self.write_reg_res(&mut ops, rm, res, rex.w);
            self.emit_szp(&mut ops, res, sz);
            m
        };
        let txt = if exec_only {
            String::new()
        } else {
            format!("{},{cnt:#x}", reg_name(rm, rex.w))
        };
        Some(self.finish_owned(addr, total, exec_only, mnem, txt, ops))
    }

    fn emit_shift_rot_by_one(&self, ops: &mut Vec<PcodeInst>, p: ShiftRotOne) -> &'static str {
        let ShiftRotOne {
            sub,
            src,
            res,
            sz,
            bits,
            rm,
            is_64,
        } = p;
        let cf_ext = uniq_vn(self.uniq_sp, self.uniq_base, 3, sz);
        let sh = uniq_vn(self.uniq_sp, self.uniq_base, 4, sz);
        let msb = uniq_vn(self.uniq_sp, self.uniq_base, 8, 1);
        match sub {
            0 => {
                ops.push(op_bin(
                    PcodeOp::IntSLess,
                    self.cf,
                    src,
                    const_vn(self.const_sp, 0, sz),
                ));
                ops.push(op_bin(
                    PcodeOp::IntLeft,
                    sh,
                    src,
                    const_vn(self.const_sp, 1, 4),
                ));
                ops.push(op_un(PcodeOp::IntZExt, cf_ext, self.cf));
                ops.push(op_bin(PcodeOp::IntOr, res, sh, cf_ext));
                ops.push(op_bin(
                    PcodeOp::IntSLess,
                    msb,
                    res,
                    const_vn(self.const_sp, 0, sz),
                ));
                ops.push(op_bin(PcodeOp::BoolXor, self.of, self.cf, msb));
                self.write_reg_res(ops, rm, res, is_64);
                "ROL"
            }
            1 => {
                let b0 = uniq_vn(self.uniq_sp, self.uniq_base, 9, sz);
                ops.push(op_bin(
                    PcodeOp::IntAnd,
                    b0,
                    src,
                    const_vn(self.const_sp, 1, sz),
                ));
                ops.push(op_bin(
                    PcodeOp::IntNotEqual,
                    self.cf,
                    b0,
                    const_vn(self.const_sp, 0, sz),
                ));
                ops.push(op_bin(
                    PcodeOp::IntRight,
                    sh,
                    src,
                    const_vn(self.const_sp, 1, 4),
                ));
                ops.push(op_un(PcodeOp::IntZExt, cf_ext, self.cf));
                ops.push(op_bin(
                    PcodeOp::IntLeft,
                    b0,
                    cf_ext,
                    const_vn(self.const_sp, u64::from(bits - 1), 4),
                ));
                ops.push(op_bin(PcodeOp::IntOr, res, sh, b0));
                let sh1 = uniq_vn(self.uniq_sp, self.uniq_base, 13, sz);
                let b_prev = uniq_vn(self.uniq_sp, self.uniq_base, 14, 1);
                ops.push(op_bin(
                    PcodeOp::IntLeft,
                    sh1,
                    res,
                    const_vn(self.const_sp, 1, 4),
                ));
                ops.push(op_bin(
                    PcodeOp::IntSLess,
                    b_prev,
                    sh1,
                    const_vn(self.const_sp, 0, sz),
                ));
                ops.push(op_bin(
                    PcodeOp::IntSLess,
                    msb,
                    res,
                    const_vn(self.const_sp, 0, sz),
                ));
                ops.push(op_bin(PcodeOp::BoolXor, self.of, b_prev, msb));
                self.write_reg_res(ops, rm, res, is_64);
                "ROR"
            }
            4 => {
                ops.push(op_bin(
                    PcodeOp::IntSLess,
                    self.cf,
                    src,
                    const_vn(self.const_sp, 0, sz),
                ));
                ops.push(op_bin(
                    PcodeOp::IntLeft,
                    res,
                    src,
                    const_vn(self.const_sp, 1, 4),
                ));
                ops.push(op_bin(
                    PcodeOp::IntSLess,
                    msb,
                    res,
                    const_vn(self.const_sp, 0, sz),
                ));
                ops.push(op_bin(PcodeOp::BoolXor, self.of, self.cf, msb));
                self.write_reg_res(ops, rm, res, is_64);
                self.emit_szp(ops, res, sz);
                "SHL"
            }
            5 => {
                ops.push(op_bin(
                    PcodeOp::IntAnd,
                    cf_ext,
                    src,
                    const_vn(self.const_sp, 1, sz),
                ));
                ops.push(op_bin(
                    PcodeOp::IntNotEqual,
                    self.cf,
                    cf_ext,
                    const_vn(self.const_sp, 0, sz),
                ));
                ops.push(op_bin(
                    PcodeOp::IntSLess,
                    self.of,
                    src,
                    const_vn(self.const_sp, 0, sz),
                ));
                ops.push(op_bin(
                    PcodeOp::IntRight,
                    res,
                    src,
                    const_vn(self.const_sp, 1, 4),
                ));
                self.write_reg_res(ops, rm, res, is_64);
                self.emit_szp(ops, res, sz);
                "SHR"
            }
            _ => {
                ops.push(op_bin(
                    PcodeOp::IntAnd,
                    cf_ext,
                    src,
                    const_vn(self.const_sp, 1, sz),
                ));
                ops.push(op_bin(
                    PcodeOp::IntNotEqual,
                    self.cf,
                    cf_ext,
                    const_vn(self.const_sp, 0, sz),
                ));
                ops.push(op_copy(self.of, const_vn(self.const_sp, 0, 1)));
                ops.push(op_bin(
                    PcodeOp::IntSRight,
                    res,
                    src,
                    const_vn(self.const_sp, 1, 4),
                ));
                self.write_reg_res(ops, rm, res, is_64);
                self.emit_szp(ops, res, sz);
                "SAR"
            }
        }
    }

    fn emit_rot_flags_dyn(
        &self,
        ops: &mut Vec<PcodeInst>,
        is_left: bool,
        res: Varnode,
        cnt: Varnode,
        sz: u32,
    ) {
        let is_zero = uniq_vn(self.uniq_sp, self.uniq_base, 7, 1);
        let is_one = uniq_vn(self.uniq_sp, self.uniq_base, 8, 1);
        let new_cf = uniq_vn(self.uniq_sp, self.uniq_base, 9, 1);
        let new_of = uniq_vn(self.uniq_sp, self.uniq_base, 10, 1);
        let msb = uniq_vn(self.uniq_sp, self.uniq_base, 11, 1);
        ops.push(op_bin(
            PcodeOp::IntEqual,
            is_zero,
            cnt,
            const_vn(self.const_sp, 0, 1),
        ));
        ops.push(op_bin(
            PcodeOp::IntEqual,
            is_one,
            cnt,
            const_vn(self.const_sp, 1, 1),
        ));
        if is_left {
            let b0 = uniq_vn(self.uniq_sp, self.uniq_base, 12, sz);
            ops.push(op_bin(
                PcodeOp::IntAnd,
                b0,
                res,
                const_vn(self.const_sp, 1, sz),
            ));
            ops.push(op_bin(
                PcodeOp::IntNotEqual,
                new_cf,
                b0,
                const_vn(self.const_sp, 0, sz),
            ));
            self.emit_cond_assign1(ops, self.cf, is_zero, self.cf, new_cf);
            ops.push(op_bin(
                PcodeOp::IntSLess,
                msb,
                res,
                const_vn(self.const_sp, 0, sz),
            ));
            ops.push(op_bin(PcodeOp::BoolXor, new_of, self.cf, msb));
            self.emit_cond_assign1(ops, self.of, is_one, new_of, self.of);
        } else {
            ops.push(op_bin(
                PcodeOp::IntSLess,
                new_cf,
                res,
                const_vn(self.const_sp, 0, sz),
            ));
            self.emit_cond_assign1(ops, self.cf, is_zero, self.cf, new_cf);
            let sh1 = uniq_vn(self.uniq_sp, self.uniq_base, 12, sz);
            ops.push(op_bin(
                PcodeOp::IntLeft,
                sh1,
                res,
                const_vn(self.const_sp, 1, 4),
            ));
            ops.push(op_bin(
                PcodeOp::IntSLess,
                msb,
                sh1,
                const_vn(self.const_sp, 0, sz),
            ));
            ops.push(op_bin(PcodeOp::BoolXor, new_of, self.cf, msb));
            self.emit_cond_assign1(ops, self.of, is_one, new_of, self.of);
        }
    }

    fn emit_cond_assign1(
        &self,
        ops: &mut Vec<PcodeInst>,
        dst: Varnode,
        cond: Varnode,
        tval: Varnode,
        fval: Varnode,
    ) {
        let nc = uniq_vn(self.uniq_sp, self.uniq_base, 13, 1);
        let a = uniq_vn(self.uniq_sp, self.uniq_base, 14, 1);
        let b = uniq_vn(self.uniq_sp, self.uniq_base, 15, 1);
        ops.push(op_un(PcodeOp::BoolNegate, nc, cond));
        ops.push(op_bin(PcodeOp::BoolAnd, a, cond, tval));
        ops.push(op_bin(PcodeOp::BoolAnd, b, nc, fval));
        ops.push(op_bin(PcodeOp::BoolOr, dst, a, b));
    }

    pub(super) fn emit_cond(&self, ops: &mut Vec<PcodeInst>, cc: usize, c: Varnode) {
        let t = uniq_vn(self.uniq_sp, self.uniq_base, 1, 1);
        match cc {
            0 => ops.push(op_copy(c, self.of)),
            1 => ops.push(op_un(PcodeOp::BoolNegate, c, self.of)),
            2 => ops.push(op_copy(c, self.cf)),
            3 => ops.push(op_un(PcodeOp::BoolNegate, c, self.cf)),
            4 => ops.push(op_copy(c, self.zf)),
            5 => ops.push(op_un(PcodeOp::BoolNegate, c, self.zf)),
            6 => ops.push(op_bin(PcodeOp::BoolOr, c, self.cf, self.zf)),
            7 => {
                ops.push(op_bin(PcodeOp::BoolOr, t, self.cf, self.zf));
                ops.push(op_un(PcodeOp::BoolNegate, c, t));
            }
            8 => ops.push(op_copy(c, self.sf)),
            9 => ops.push(op_un(PcodeOp::BoolNegate, c, self.sf)),
            10 => ops.push(op_copy(c, self.pf)),
            11 => ops.push(op_un(PcodeOp::BoolNegate, c, self.pf)),
            12 => ops.push(op_bin(PcodeOp::IntNotEqual, c, self.sf, self.of)),
            13 => ops.push(op_bin(PcodeOp::IntEqual, c, self.sf, self.of)),
            14 => {
                ops.push(op_bin(PcodeOp::IntNotEqual, t, self.sf, self.of));
                ops.push(op_bin(PcodeOp::BoolOr, c, self.zf, t));
            }
            _ => {
                let nz = uniq_vn(self.uniq_sp, self.uniq_base, 2, 1);
                ops.push(op_bin(PcodeOp::IntEqual, t, self.sf, self.of));
                ops.push(op_un(PcodeOp::BoolNegate, nz, self.zf));
                ops.push(op_bin(PcodeOp::BoolAnd, c, nz, t));
            }
        }
    }

    pub(super) fn emit_jcc(
        &self,
        addr: Address,
        len: u8,
        cc: usize,
        target: u64,
        exec_only: bool,
    ) -> DecodedInst {
        let c = uniq_vn(self.uniq_sp, self.uniq_base, 0, 1);
        let mut ops = Vec::with_capacity(4);
        self.emit_cond(&mut ops, cc, c);
        ops.push(op_cbranch(ram_vn(self.ram_sp, target, 8), c));
        let txt = if exec_only {
            String::new()
        } else {
            fmt_x86_imm(target as i64, true)
        };
        self.finish_owned(addr, len, exec_only, JCC_NAMES[cc], txt, ops)
    }

    pub(super) fn emit_alu(
        &self,
        ops: &mut Vec<PcodeInst>,
        alu_idx: usize,
        res: Varnode,
        lhs: Varnode,
        rhs: Varnode,
        sz: u32,
    ) {
        match alu_idx {
            0 => {
                ops.push(op_bin(PcodeOp::IntCarry, self.cf, lhs, rhs));
                ops.push(op_bin(PcodeOp::IntSCarry, self.of, lhs, rhs));
                ops.push(op_bin(PcodeOp::IntAdd, res, lhs, rhs));
                self.emit_szp(ops, res, sz);
            }
            5 | 7 => {
                ops.push(op_bin(PcodeOp::IntLess, self.cf, lhs, rhs));
                ops.push(op_bin(PcodeOp::IntSBorrow, self.of, lhs, rhs));
                ops.push(op_bin(PcodeOp::IntSub, res, lhs, rhs));
                self.emit_szp(ops, res, sz);
            }
            1 => self.emit_logic_flags(ops, PcodeOp::IntOr, res, lhs, rhs, sz),
            4 => self.emit_logic_flags(ops, PcodeOp::IntAnd, res, lhs, rhs, sz),
            6 => self.emit_logic_flags(ops, PcodeOp::IntXor, res, lhs, rhs, sz),
            _ => {}
        }
    }

    pub(super) fn emit_logic_flags(
        &self,
        ops: &mut Vec<PcodeInst>,
        pop: PcodeOp,
        res: Varnode,
        lhs: Varnode,
        rhs: Varnode,
        sz: u32,
    ) {
        ops.push(op_copy(self.cf, const_vn(self.const_sp, 0, 1)));
        ops.push(op_copy(self.of, const_vn(self.const_sp, 0, 1)));
        ops.push(op_bin(pop, res, lhs, rhs));
        self.emit_szp(ops, res, sz);
    }

    pub(super) fn emit_szp(&self, ops: &mut Vec<PcodeInst>, res: Varnode, sz: u32) {
        let t0 = uniq_vn(self.uniq_sp, self.uniq_base, 5, sz);
        let t1 = uniq_vn(self.uniq_sp, self.uniq_base, 6, 1);
        let t2 = uniq_vn(self.uniq_sp, self.uniq_base, 7, 1);
        ops.push(op_bin(
            PcodeOp::IntSLess,
            self.sf,
            res,
            const_vn(self.const_sp, 0, sz),
        ));
        ops.push(op_bin(
            PcodeOp::IntEqual,
            self.zf,
            res,
            const_vn(self.const_sp, 0, sz),
        ));
        ops.push(op_bin(
            PcodeOp::IntAnd,
            t0,
            res,
            const_vn(self.const_sp, 0xff, sz),
        ));
        ops.push(op_un(PcodeOp::PopCount, t1, t0));
        ops.push(op_bin(
            PcodeOp::IntAnd,
            t2,
            t1,
            const_vn(self.const_sp, 1, 1),
        ));
        ops.push(op_bin(
            PcodeOp::IntEqual,
            self.pf,
            t2,
            const_vn(self.const_sp, 0, 1),
        ));
    }

    #[inline]
    pub(super) fn write_reg_res(
        &self,
        ops: &mut Vec<PcodeInst>,
        r: usize,
        res: Varnode,
        is_64: bool,
    ) {
        if is_64 {
            ops.push(op_copy(self.r64[r], res));
        } else {
            ops.push(op_copy(self.r32[r], res));
            ops.push(op_un(PcodeOp::IntZExt, self.r64[r], self.r32[r]));
        }
    }
}
