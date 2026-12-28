//! Additional high-frequency `x86_64` fast pre-decoders (8-bit/16-bit `MOV`/`TEST`/`CMP`,
//! accumulator-immediate ALU, `TEST r/m, imm`, `NOT`/`NEG`/`INC`/`DEC` reg, `PUSH imm`,
//! `STI`/`CLI`, and `UD2`).

use gndli_core::{Address, Varnode};

use crate::hot_isa::{const_vn, op_bin, op_copy, op_ctrl, op_store, op_un, ram_vn, uniq_vn};
use crate::model::{DecodedInst, PcodeInst, PcodeOp};

use super::x86_64::{REG8_NAMES, REG16_NAMES, X86HotTable};
use super::x86_64_modrm::{ModRm, RexInfo, decode_modrm, fmt_x86_imm, reg_name};

const RSP_IDX: usize = 4;
const ALU_NAMES: [&str; 8] = ["ADD", "OR", "ADC", "SBB", "AND", "SUB", "XOR", "CMP"];

#[inline]
const fn is_legacy_high_byte(reg: usize, rex: RexInfo) -> bool {
    !rex.has_rex && reg >= 4 && reg <= 7
}

#[inline]
const fn rm_is_legacy_high_byte(m: &ModRm, rex: RexInfo) -> bool {
    match *m {
        ModRm::Reg { rm, .. } => is_legacy_high_byte(rm, rex),
        ModRm::Mem { .. } => false,
    }
}

impl X86HotTable {
    fn write_rm16(
        &self,
        ops: &mut Vec<PcodeInst>,
        m: &ModRm,
        next_ip: u64,
        val: Varnode,
        exec_only: bool,
    ) -> String {
        match m {
            ModRm::Reg { rm, .. } => {
                ops.push(op_copy(self.r16[*rm], val));
                if exec_only {
                    String::new()
                } else {
                    REG16_NAMES[*rm].to_string()
                }
            }
            ModRm::Mem { mem, .. } => {
                if let Some(ea) = Self::const_ram_addr(mem, next_ip) {
                    ops.push(op_copy(ram_vn(self.ram_sp, ea, 2), val));
                    return if exec_only {
                        String::new()
                    } else {
                        format!("word ptr [{}]", fmt_x86_imm(ea as i64, true))
                    };
                }
                let (ea, et) = self.emit_ea(ops, mem, next_ip, exec_only, 0);
                ops.push(op_store(self.const_sp, self.ram_sp, ea, val));
                if exec_only {
                    String::new()
                } else {
                    format!("word ptr {et}")
                }
            }
        }
    }

    /// Handles common `0x66`-prefixed 16-bit `MOV`, `CMP`, and `TEST` encodings.
    pub(super) fn decode_opsize16(
        &self,
        addr: Address,
        bytes: &[u8],
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let b1 = *bytes.get(1)?;
        let (rex, op_off) = if (0x40..=0x4f).contains(&b1) {
            let r = RexInfo::from_byte(b1);
            if r.w {
                return None; // REX.W overrides 0x66 operand-size prefix
            }
            (r, 2usize)
        } else {
            (RexInfo::NONE, 1usize)
        };
        let op = *bytes.get(op_off)?;
        match op {
            0x89 | 0x8b => {
                let m = decode_modrm(bytes, op_off + 1, rex)?;
                let (r, mlen) = m.reg_and_len();
                let total = (op_off + 1 + mlen) as u8;
                let next_ip = addr.offset.wrapping_add(u64::from(total));
                let mut ops = Vec::with_capacity(4);
                let txt = if op == 0x89 {
                    let dst_txt = self.write_rm16(&mut ops, &m, next_ip, self.r16[r], exec_only);
                    if exec_only {
                        String::new()
                    } else {
                        format!("{dst_txt},{}", REG16_NAMES[r])
                    }
                } else {
                    let (src, src_txt) = self.read_rm_sized(&mut ops, &m, next_ip, 2, exec_only, 0);
                    ops.push(op_copy(self.r16[r], src));
                    if exec_only {
                        String::new()
                    } else {
                        format!("{},{src_txt}", REG16_NAMES[r])
                    }
                };
                Some(self.finish_owned(addr, total, exec_only, "MOV", txt, ops))
            }
            0xc7 => {
                let m = decode_modrm(bytes, op_off + 1, rex)?;
                let (raw_reg, mlen) = m.reg_and_len();
                let ioff = op_off + 1 + mlen;
                if (raw_reg & 7) != 0 || bytes.len() < ioff + 2 {
                    return None;
                }
                let imm = u16::from_le_bytes([bytes[ioff], bytes[ioff + 1]]);
                let total = (ioff + 2) as u8;
                let next_ip = addr.offset.wrapping_add(u64::from(total));
                let mut ops = Vec::with_capacity(4);
                let dst_txt = self.write_rm16(
                    &mut ops,
                    &m,
                    next_ip,
                    const_vn(self.const_sp, u64::from(imm), 2),
                    exec_only,
                );
                let txt = if exec_only {
                    String::new()
                } else {
                    format!("{dst_txt},{imm:#x}")
                };
                Some(self.finish_owned(addr, total, exec_only, "MOV", txt, ops))
            }
            0x83 => {
                let m = decode_modrm(bytes, op_off + 1, rex)?;
                let (raw_reg, mlen) = m.reg_and_len();
                let ioff = op_off + 1 + mlen;
                if (raw_reg & 7) != 7 || bytes.len() < ioff + 1 {
                    return None;
                }
                let simm = i64::from(bytes[ioff] as i8);
                let total = (ioff + 1) as u8;
                let next_ip = addr.offset.wrapping_add(u64::from(total));
                let mut ops = Vec::with_capacity(12);
                let (lhs, l_txt) = self.read_rm_sized(&mut ops, &m, next_ip, 2, exec_only, 0);
                let rhs = const_vn(self.const_sp, simm as u64, 2);
                let res = uniq_vn(self.uniq_sp, self.uniq_base, 2, 2);
                self.emit_alu(&mut ops, 7, res, lhs, rhs, 2);
                let txt = if exec_only {
                    String::new()
                } else {
                    format!("{l_txt},{}", fmt_x86_imm(simm, simm < 0))
                };
                Some(self.finish_owned(addr, total, exec_only, "CMP", txt, ops))
            }
            0x39 | 0x3b => {
                let m = decode_modrm(bytes, op_off + 1, rex)?;
                let (r, mlen) = m.reg_and_len();
                let total = (op_off + 1 + mlen) as u8;
                let next_ip = addr.offset.wrapping_add(u64::from(total));
                let mut ops = Vec::with_capacity(12);
                let (rm_vn, rm_txt) = self.read_rm_sized(&mut ops, &m, next_ip, 2, exec_only, 0);
                let (lhs, rhs) = if op == 0x3b {
                    (self.r16[r], rm_vn)
                } else {
                    (rm_vn, self.r16[r])
                };
                let res = uniq_vn(self.uniq_sp, self.uniq_base, 2, 2);
                self.emit_alu(&mut ops, 7, res, lhs, rhs, 2);
                let txt = if exec_only {
                    String::new()
                } else if op == 0x3b {
                    format!("{},{rm_txt}", REG16_NAMES[r])
                } else {
                    format!("{rm_txt},{}", REG16_NAMES[r])
                };
                Some(self.finish_owned(addr, total, exec_only, "CMP", txt, ops))
            }
            0x85 => {
                let m = decode_modrm(bytes, op_off + 1, rex)?;
                let (r, mlen) = m.reg_and_len();
                let total = (op_off + 1 + mlen) as u8;
                let next_ip = addr.offset.wrapping_add(u64::from(total));
                let mut ops = Vec::with_capacity(12);
                let (lhs, l_txt) = self.read_rm_sized(&mut ops, &m, next_ip, 2, exec_only, 0);
                let res = uniq_vn(self.uniq_sp, self.uniq_base, 2, 2);
                self.emit_logic_flags(&mut ops, PcodeOp::IntAnd, res, lhs, self.r16[r], 2);
                let txt = if exec_only {
                    String::new()
                } else {
                    format!("{l_txt},{}", REG16_NAMES[r])
                };
                Some(self.finish_owned(addr, total, exec_only, "TEST", txt, ops))
            }
            _ => None,
        }
    }

    /// Handles additional single-byte/REX-prefixed high-frequency `x86_64` opcodes.
    pub(super) fn decode_more(
        &self,
        addr: Address,
        bytes: &[u8],
        op: u8,
        op_off: usize,
        rex: RexInfo,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        match op {
            // `CLI` / `STI`
            0xfa | 0xfb if !rex.has_rex => {
                let if_reg = self.if_flag?;
                let val = u64::from(op == 0xfb);
                let mnem = if op == 0xfb { "STI" } else { "CLI" };
                Some(self.finish(
                    addr,
                    1,
                    exec_only,
                    mnem,
                    "",
                    vec![op_copy(if_reg, const_vn(self.const_sp, val, 1))],
                ))
            }
            // `PUSH imm8` (`6a`) / `PUSH imm32` (`68`)
            0x6a | 0x68 if !rex.has_rex => {
                let (simm, total) = if op == 0x6a {
                    (i64::from(*bytes.get(1)? as i8), 2u8)
                } else {
                    if bytes.len() < 5 {
                        return None;
                    }
                    (
                        i64::from(i32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]])),
                        5u8,
                    )
                };
                let rsp = self.r64[RSP_IDX];
                let ops = vec![
                    op_bin(PcodeOp::IntSub, rsp, rsp, const_vn(self.const_sp, 8, 8)),
                    op_store(
                        self.const_sp,
                        self.ram_sp,
                        rsp,
                        const_vn(self.const_sp, simm as u64, 8),
                    ),
                ];
                let txt = if exec_only {
                    String::new()
                } else {
                    fmt_x86_imm(simm, simm < 0)
                };
                Some(self.finish_owned(addr, total, exec_only, "PUSH", txt, ops))
            }
            // `TEST AL, imm8` (`a8`)
            0xa8 => {
                let imm = *bytes.get(op_off + 1)?;
                let mut ops = Vec::with_capacity(10);
                let res = uniq_vn(self.uniq_sp, self.uniq_base, 2, 1);
                self.emit_logic_flags(
                    &mut ops,
                    PcodeOp::IntAnd,
                    res,
                    self.r8[0],
                    const_vn(self.const_sp, u64::from(imm), 1),
                    1,
                );
                let txt = if exec_only {
                    String::new()
                } else {
                    format!("AL,{imm:#x}")
                };
                Some(self.finish_owned(addr, (op_off + 2) as u8, exec_only, "TEST", txt, ops))
            }
            // `TEST EAX/RAX, imm32` (`a9`)
            0xa9 => {
                let ioff = op_off + 1;
                if bytes.len() < ioff + 4 {
                    return None;
                }
                let raw = i32::from_le_bytes([
                    bytes[ioff],
                    bytes[ioff + 1],
                    bytes[ioff + 2],
                    bytes[ioff + 3],
                ]);
                let sz = if rex.w { 8 } else { 4 };
                let lhs = if rex.w { self.r64[0] } else { self.r32[0] };
                let imm_u = if rex.w {
                    i64::from(raw) as u64
                } else {
                    u64::from(raw as u32)
                };
                let mut ops = Vec::with_capacity(10);
                let res = uniq_vn(self.uniq_sp, self.uniq_base, 2, sz);
                self.emit_logic_flags(
                    &mut ops,
                    PcodeOp::IntAnd,
                    res,
                    lhs,
                    const_vn(self.const_sp, imm_u, sz),
                    sz,
                );
                let txt = if exec_only {
                    String::new()
                } else {
                    let disp = if rex.w {
                        i64::from(raw)
                    } else {
                        i64::from(raw as u32)
                    };
                    format!(
                        "{},{}",
                        reg_name(0, rex.w),
                        fmt_x86_imm(disp, rex.w && raw < 0)
                    )
                };
                Some(self.finish_owned(addr, (ioff + 4) as u8, exec_only, "TEST", txt, ops))
            }
            // `ALU AL, imm8` (`04/0c/24/2c/34/3c`)
            0x04 | 0x0c | 0x24 | 0x2c | 0x34 | 0x3c => {
                let alu_idx = usize::from(op >> 3);
                let imm = *bytes.get(op_off + 1)?;
                let mut ops = Vec::with_capacity(10);
                let res = uniq_vn(self.uniq_sp, self.uniq_base, 2, 1);
                self.emit_alu(
                    &mut ops,
                    alu_idx,
                    res,
                    self.r8[0],
                    const_vn(self.const_sp, u64::from(imm), 1),
                    1,
                );
                if alu_idx != 7 {
                    ops.push(op_copy(self.r8[0], res));
                }
                let txt = if exec_only {
                    String::new()
                } else {
                    format!("AL,{imm:#x}")
                };
                Some(self.finish_owned(
                    addr,
                    (op_off + 2) as u8,
                    exec_only,
                    ALU_NAMES[alu_idx],
                    txt,
                    ops,
                ))
            }
            // `ALU EAX/RAX, imm32` (`05/0d/25/2d/35/3d`)
            0x05 | 0x0d | 0x25 | 0x2d | 0x35 | 0x3d => {
                let alu_idx = usize::from(op >> 3);
                let ioff = op_off + 1;
                if bytes.len() < ioff + 4 {
                    return None;
                }
                let raw = i32::from_le_bytes([
                    bytes[ioff],
                    bytes[ioff + 1],
                    bytes[ioff + 2],
                    bytes[ioff + 3],
                ]);
                let sz = if rex.w { 8 } else { 4 };
                let lhs = if rex.w { self.r64[0] } else { self.r32[0] };
                let imm_u = if rex.w {
                    i64::from(raw) as u64
                } else {
                    u64::from(raw as u32)
                };
                let mut ops = Vec::with_capacity(12);
                let res = uniq_vn(self.uniq_sp, self.uniq_base, 2, sz);
                self.emit_alu(
                    &mut ops,
                    alu_idx,
                    res,
                    lhs,
                    const_vn(self.const_sp, imm_u, sz),
                    sz,
                );
                if alu_idx != 7 {
                    self.write_reg_res(&mut ops, 0, res, rex.w);
                }
                let txt = if exec_only {
                    String::new()
                } else {
                    let disp = if rex.w {
                        i64::from(raw)
                    } else {
                        i64::from(raw as u32)
                    };
                    format!(
                        "{},{}",
                        reg_name(0, rex.w),
                        fmt_x86_imm(disp, rex.w && raw < 0)
                    )
                };
                Some(self.finish_owned(
                    addr,
                    (ioff + 4) as u8,
                    exec_only,
                    ALU_NAMES[alu_idx],
                    txt,
                    ops,
                ))
            }
            // `TEST r/m8, r8` (`84`)
            0x84 => {
                let m = decode_modrm(bytes, op_off + 1, rex)?;
                let (r, mlen) = m.reg_and_len();
                if is_legacy_high_byte(r, rex) || rm_is_legacy_high_byte(&m, rex) {
                    return None;
                }
                let total = (op_off + 1 + mlen) as u8;
                let next_ip = addr.offset.wrapping_add(u64::from(total));
                let mut ops = Vec::with_capacity(12);
                let (lhs, l_txt) = self.read_rm_sized(&mut ops, &m, next_ip, 1, exec_only, 0);
                let res = uniq_vn(self.uniq_sp, self.uniq_base, 2, 1);
                self.emit_logic_flags(&mut ops, PcodeOp::IntAnd, res, lhs, self.r8[r], 1);
                let txt = if exec_only {
                    String::new()
                } else {
                    format!("{l_txt},{}", REG8_NAMES[r])
                };
                Some(self.finish_owned(addr, total, exec_only, "TEST", txt, ops))
            }
            // `CMP r/m8, r8` (`38`) / `CMP r8, r/m8` (`3a`)
            0x38 | 0x3a => {
                let m = decode_modrm(bytes, op_off + 1, rex)?;
                let (r, mlen) = m.reg_and_len();
                if is_legacy_high_byte(r, rex) || rm_is_legacy_high_byte(&m, rex) {
                    return None;
                }
                let total = (op_off + 1 + mlen) as u8;
                let next_ip = addr.offset.wrapping_add(u64::from(total));
                let mut ops = Vec::with_capacity(12);
                let (rm_vn, rm_txt) = self.read_rm_sized(&mut ops, &m, next_ip, 1, exec_only, 0);
                let (lhs, rhs) = if op == 0x3a {
                    (self.r8[r], rm_vn)
                } else {
                    (rm_vn, self.r8[r])
                };
                let res = uniq_vn(self.uniq_sp, self.uniq_base, 2, 1);
                self.emit_alu(&mut ops, 7, res, lhs, rhs, 1);
                let txt = if exec_only {
                    String::new()
                } else if op == 0x3a {
                    format!("{},{rm_txt}", REG8_NAMES[r])
                } else {
                    format!("{rm_txt},{}", REG8_NAMES[r])
                };
                Some(self.finish_owned(addr, total, exec_only, "CMP", txt, ops))
            }
            // `ALU r/m8, imm8` (`80 /r`: `CMP` for reg/mem, other non-ADC/SBB for reg only)
            0x80 => {
                let m = decode_modrm(bytes, op_off + 1, rex)?;
                let (raw_reg, mlen) = m.reg_and_len();
                let alu_idx = raw_reg & 7;
                if alu_idx == 2
                    || alu_idx == 3
                    || rm_is_legacy_high_byte(&m, rex)
                    || (matches!(m, ModRm::Mem { .. }) && alu_idx != 7)
                {
                    return None;
                }
                let ioff = op_off + 1 + mlen;
                let imm = *bytes.get(ioff)?;
                let total = (ioff + 1) as u8;
                let next_ip = addr.offset.wrapping_add(u64::from(total));
                let mut ops = Vec::with_capacity(12);
                let (lhs, l_txt) = self.read_rm_sized(&mut ops, &m, next_ip, 1, exec_only, 0);
                let res = uniq_vn(self.uniq_sp, self.uniq_base, 2, 1);
                self.emit_alu(
                    &mut ops,
                    alu_idx,
                    res,
                    lhs,
                    const_vn(self.const_sp, u64::from(imm), 1),
                    1,
                );
                if alu_idx != 7
                    && let ModRm::Reg { rm, .. } = m
                {
                    ops.push(op_copy(self.r8[rm], res));
                }
                let txt = if exec_only {
                    String::new()
                } else {
                    format!("{l_txt},{imm:#x}")
                };
                Some(self.finish_owned(addr, total, exec_only, ALU_NAMES[alu_idx], txt, ops))
            }
            // `MOV r/m8, r8` (`88`) / `MOV r8, r/m8` (`8a`)
            0x88 | 0x8a => {
                let m = decode_modrm(bytes, op_off + 1, rex)?;
                let (r, mlen) = m.reg_and_len();
                if is_legacy_high_byte(r, rex) || rm_is_legacy_high_byte(&m, rex) {
                    return None;
                }
                let total = (op_off + 1 + mlen) as u8;
                let next_ip = addr.offset.wrapping_add(u64::from(total));
                let mut ops = Vec::with_capacity(4);
                let txt = if op == 0x88 {
                    let dst_txt = self.write_rm8(&mut ops, &m, next_ip, self.r8[r], exec_only);
                    if exec_only {
                        String::new()
                    } else {
                        format!("{dst_txt},{}", REG8_NAMES[r])
                    }
                } else {
                    let (src, src_txt) = self.read_rm_sized(&mut ops, &m, next_ip, 1, exec_only, 0);
                    ops.push(op_copy(self.r8[r], src));
                    if exec_only {
                        String::new()
                    } else {
                        format!("{},{src_txt}", REG8_NAMES[r])
                    }
                };
                Some(self.finish_owned(addr, total, exec_only, "MOV", txt, ops))
            }
            // `MOV r/m8, imm8` (`c6 /0`)
            0xc6 => {
                let m = decode_modrm(bytes, op_off + 1, rex)?;
                let (raw_reg, mlen) = m.reg_and_len();
                if (raw_reg & 7) != 0 || rm_is_legacy_high_byte(&m, rex) {
                    return None;
                }
                let ioff = op_off + 1 + mlen;
                let imm = *bytes.get(ioff)?;
                let total = (ioff + 1) as u8;
                let next_ip = addr.offset.wrapping_add(u64::from(total));
                let mut ops = Vec::with_capacity(4);
                let dst_txt = self.write_rm8(
                    &mut ops,
                    &m,
                    next_ip,
                    const_vn(self.const_sp, u64::from(imm), 1),
                    exec_only,
                );
                let txt = if exec_only {
                    String::new()
                } else {
                    format!("{dst_txt},{imm:#x}")
                };
                Some(self.finish_owned(addr, total, exec_only, "MOV", txt, ops))
            }
            // `MOV r8, imm8` (`b0..=b7`)
            0xb0..=0xb7 => {
                let rd = rex.b | usize::from(op - 0xb0);
                if is_legacy_high_byte(rd, rex) {
                    return None;
                }
                let imm = *bytes.get(op_off + 1)?;
                let ops = vec![op_copy(
                    self.r8[rd],
                    const_vn(self.const_sp, u64::from(imm), 1),
                )];
                let txt = if exec_only {
                    String::new()
                } else {
                    format!("{},{imm:#x}", REG8_NAMES[rd])
                };
                Some(self.finish_owned(addr, (op_off + 2) as u8, exec_only, "MOV", txt, ops))
            }
            // `TEST r/m8, imm8` (`f6 /0`)
            0xf6 => {
                let m = decode_modrm(bytes, op_off + 1, rex)?;
                let (raw_reg, mlen) = m.reg_and_len();
                if (raw_reg & 7) != 0 || rm_is_legacy_high_byte(&m, rex) {
                    return None;
                }
                let ioff = op_off + 1 + mlen;
                let imm = *bytes.get(ioff)?;
                let total = (ioff + 1) as u8;
                let next_ip = addr.offset.wrapping_add(u64::from(total));
                let mut ops = Vec::with_capacity(12);
                let (lhs, l_txt) = self.read_rm_sized(&mut ops, &m, next_ip, 1, exec_only, 0);
                let res = uniq_vn(self.uniq_sp, self.uniq_base, 2, 1);
                self.emit_logic_flags(
                    &mut ops,
                    PcodeOp::IntAnd,
                    res,
                    lhs,
                    const_vn(self.const_sp, u64::from(imm), 1),
                    1,
                );
                let txt = if exec_only {
                    String::new()
                } else {
                    format!("{l_txt},{imm:#x}")
                };
                Some(self.finish_owned(addr, total, exec_only, "TEST", txt, ops))
            }
            // `TEST r/m32/64, imm32` (`f7 /0`), `NOT r32/64` (`f7 /2`), `NEG r32/64` (`f7 /3`)
            0xf7 => self.decode_grp3(addr, bytes, op_off, rex, exec_only),
            // `INC r32/64` (`ff /0`), `DEC r32/64` (`ff /1`)
            0xff => self.decode_inc_dec_reg(addr, bytes, op_off, rex, exec_only),
            _ => None,
        }
    }

    fn decode_grp3(
        &self,
        addr: Address,
        bytes: &[u8],
        op_off: usize,
        rex: RexInfo,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let m = decode_modrm(bytes, op_off + 1, rex)?;
        let (raw_reg, mlen) = m.reg_and_len();
        let sz = if rex.w { 8 } else { 4 };
        match raw_reg & 7 {
            0 => {
                let ioff = op_off + 1 + mlen;
                if bytes.len() < ioff + 4 {
                    return None;
                }
                let raw = i32::from_le_bytes([
                    bytes[ioff],
                    bytes[ioff + 1],
                    bytes[ioff + 2],
                    bytes[ioff + 3],
                ]);
                let total = (ioff + 4) as u8;
                let next_ip = addr.offset.wrapping_add(u64::from(total));
                let imm_u = if rex.w {
                    i64::from(raw) as u64
                } else {
                    u64::from(raw as u32)
                };
                let mut ops = Vec::with_capacity(12);
                let (lhs, l_txt) = self.read_rm(&mut ops, &m, next_ip, rex.w, exec_only, 0);
                let res = uniq_vn(self.uniq_sp, self.uniq_base, 2, sz);
                self.emit_logic_flags(
                    &mut ops,
                    PcodeOp::IntAnd,
                    res,
                    lhs,
                    const_vn(self.const_sp, imm_u, sz),
                    sz,
                );
                let txt = if exec_only {
                    String::new()
                } else {
                    let disp = if rex.w {
                        i64::from(raw)
                    } else {
                        i64::from(raw as u32)
                    };
                    format!("{l_txt},{}", fmt_x86_imm(disp, rex.w && raw < 0))
                };
                Some(self.finish_owned(addr, total, exec_only, "TEST", txt, ops))
            }
            2 => {
                let ModRm::Reg { rm, .. } = m else {
                    return None;
                };
                let src = if rex.w { self.r64[rm] } else { self.r32[rm] };
                let res = uniq_vn(self.uniq_sp, self.uniq_base, 2, sz);
                let mut ops = Vec::with_capacity(3);
                ops.push(op_un(PcodeOp::IntNegate, res, src));
                self.write_reg_res(&mut ops, rm, res, rex.w);
                Some(self.finish(
                    addr,
                    (op_off + 1 + mlen) as u8,
                    exec_only,
                    "NOT",
                    reg_name(rm, rex.w),
                    ops,
                ))
            }
            3 => {
                let ModRm::Reg { rm, .. } = m else {
                    return None;
                };
                let src = if rex.w { self.r64[rm] } else { self.r32[rm] };
                let zero = const_vn(self.const_sp, 0, sz);
                let res = uniq_vn(self.uniq_sp, self.uniq_base, 2, sz);
                let mut ops = Vec::with_capacity(11);
                ops.push(op_bin(PcodeOp::IntNotEqual, self.cf, src, zero));
                ops.push(op_bin(PcodeOp::IntSBorrow, self.of, zero, src));
                ops.push(op_un(PcodeOp::Int2Comp, res, src));
                self.emit_szp(&mut ops, res, sz);
                self.write_reg_res(&mut ops, rm, res, rex.w);
                Some(self.finish(
                    addr,
                    (op_off + 1 + mlen) as u8,
                    exec_only,
                    "NEG",
                    reg_name(rm, rex.w),
                    ops,
                ))
            }
            _ => None,
        }
    }

    pub(super) fn decode_inc_dec_reg(
        &self,
        addr: Address,
        bytes: &[u8],
        op_off: usize,
        rex: RexInfo,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let ModRm::Reg { reg, rm, len } = decode_modrm(bytes, op_off + 1, rex)? else {
            return None;
        };
        let sub = reg & 7;
        if sub > 1 {
            return None;
        }
        let sz = if rex.w { 8 } else { 4 };
        let src = if rex.w { self.r64[rm] } else { self.r32[rm] };
        let one = const_vn(self.const_sp, 1, sz);
        let res = uniq_vn(self.uniq_sp, self.uniq_base, 2, sz);
        let mut ops = Vec::with_capacity(10);
        let mnem = if sub == 0 {
            ops.push(op_bin(PcodeOp::IntSCarry, self.of, src, one));
            ops.push(op_bin(PcodeOp::IntAdd, res, src, one));
            "INC"
        } else {
            ops.push(op_bin(PcodeOp::IntSBorrow, self.of, src, one));
            ops.push(op_bin(PcodeOp::IntSub, res, src, one));
            "DEC"
        };
        self.write_reg_res(&mut ops, rm, res, rex.w);
        self.emit_szp(&mut ops, res, sz);
        Some(self.finish(
            addr,
            (op_off + 1 + len) as u8,
            exec_only,
            mnem,
            reg_name(rm, rex.w),
            ops,
        ))
    }

    pub(super) fn decode_ud2(&self, addr: Address, exec_only: bool) -> Option<DecodedInst> {
        let uid = self.ud2_uop?;
        let tmp = uniq_vn(self.uniq_sp, self.uniq_base, 0, 8);
        let ops = vec![
            PcodeInst {
                op: PcodeOp::CallOther,
                output: Some(tmp),
                inputs: vec![const_vn(self.const_sp, u64::from(uid.0), 4)],
                target_space: None,
                user_op: Some(uid),
            },
            op_ctrl(PcodeOp::BranchInd, tmp),
        ];
        Some(self.finish(addr, 2, exec_only, "UD2", "", ops))
    }
}
