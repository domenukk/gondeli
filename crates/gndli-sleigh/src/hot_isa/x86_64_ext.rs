//! Extended high-frequency `x86_64` fast pre-decoders (`P2-13`).

use gndli_core::Address;

use crate::hot_isa::{
    const_vn, op_bin, op_copy, op_ctrl, op_load, op_store, op_un, ram_vn, uniq_vn,
};
use crate::model::{DecodedInst, PcodeOp};

use super::x86_64::{REG32_NAMES, REG64_NAMES, X86HotTable};
use super::x86_64_modrm::{ModRm, RexInfo, decode_modrm, fmt_x86_imm, reg_name};

const RSP_IDX: usize = 4;
const RBP_IDX: usize = 5;

const ALU_NAMES: [&str; 8] = ["ADD", "OR", "ADC", "SBB", "AND", "SUB", "XOR", "CMP"];

impl X86HotTable {
    pub(super) fn decode_ext(
        &self,
        addr: Address,
        bytes: &[u8],
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let b0 = bytes[0];
        // 10-byte / 11-byte CS-prefixed canonical NOPs.
        if b0 == 0x66 {
            if bytes.len() >= 10 && bytes[1..10] == [0x2e, 0x0f, 0x1f, 0x84, 0, 0, 0, 0, 0] {
                return Some(self.finish(
                    addr,
                    10,
                    exec_only,
                    "NOP",
                    "word ptr CS:[RAX + RAX*0x1]",
                    Vec::new(),
                ));
            }
            if bytes.len() >= 11 && bytes[1..11] == [0x66, 0x2e, 0x0f, 0x1f, 0x84, 0, 0, 0, 0, 0] {
                return Some(self.finish(
                    addr,
                    11,
                    exec_only,
                    "NOP",
                    "dword ptr CS:[RAX + RAX*0x1]",
                    Vec::new(),
                ));
            }
            return self.decode_opsize16(addr, bytes, exec_only);
        }
        // `LEAVE`
        if b0 == 0xc9 {
            let rsp = self.r64[RSP_IDX];
            let rbp = self.r64[RBP_IDX];
            let ops = vec![
                op_copy(rsp, rbp),
                op_load(self.const_sp, self.ram_sp, rbp, rsp),
                op_bin(PcodeOp::IntAdd, rsp, rsp, const_vn(self.const_sp, 8, 8)),
            ];
            return Some(self.finish(addr, 1, exec_only, "LEAVE", "", ops));
        }
        // `JMP rel8` / `JMP rel32` / `CALL rel32`
        if b0 == 0xeb && bytes.len() >= 2 {
            let rel = i64::from(bytes[1] as i8);
            let target = addr.offset.wrapping_add(2).wrapping_add(rel as u64);
            let ops = vec![op_ctrl(PcodeOp::Branch, ram_vn(self.ram_sp, target, 8))];
            let txt = if exec_only {
                String::new()
            } else {
                fmt_x86_imm(target as i64, true)
            };
            return Some(self.finish_owned(addr, 2, exec_only, "JMP", txt, ops));
        }
        if b0 == 0xe9 && bytes.len() >= 5 {
            let rel = i64::from(i32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]));
            let target = addr.offset.wrapping_add(5).wrapping_add(rel as u64);
            let ops = vec![op_ctrl(PcodeOp::Branch, ram_vn(self.ram_sp, target, 8))];
            let txt = if exec_only {
                String::new()
            } else {
                fmt_x86_imm(target as i64, true)
            };
            return Some(self.finish_owned(addr, 5, exec_only, "JMP", txt, ops));
        }
        if b0 == 0xe8 && bytes.len() >= 5 {
            let rel = i64::from(i32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]));
            let next = addr.offset.wrapping_add(5);
            let target = next.wrapping_add(rel as u64);
            let rsp = self.r64[RSP_IDX];
            let ops = vec![
                op_bin(PcodeOp::IntSub, rsp, rsp, const_vn(self.const_sp, 8, 8)),
                op_store(
                    self.const_sp,
                    self.ram_sp,
                    rsp,
                    const_vn(self.const_sp, next, 8),
                ),
                op_ctrl(PcodeOp::Call, ram_vn(self.ram_sp, target, 8)),
            ];
            let txt = if exec_only {
                String::new()
            } else {
                fmt_x86_imm(target as i64, true)
            };
            return Some(self.finish_owned(addr, 5, exec_only, "CALL", txt, ops));
        }
        // `Jcc rel8`
        if (0x70..=0x7f).contains(&b0) && bytes.len() >= 2 {
            let cc = usize::from(b0 - 0x70);
            let rel = i64::from(bytes[1] as i8);
            let target = addr.offset.wrapping_add(2).wrapping_add(rel as u64);
            return Some(self.emit_jcc(addr, 2, cc, target, exec_only));
        }

        // Parse optional REX prefix (`0x40..=0x4f`).
        let (rex, op_off) = if (0x40..=0x4f).contains(&b0) {
            (RexInfo::from_byte(b0), 1usize)
        } else {
            (RexInfo::NONE, 0usize)
        };
        let op = *bytes.get(op_off)?;

        // Two-byte `0x0f ...` (with or without REX)
        if op == 0x0f {
            let b1 = *bytes.get(op_off + 1)?;
            if !rex.has_rex && b1 == 0x0b {
                return self.decode_ud2(addr, exec_only);
            }
            if !rex.has_rex && (0x80..=0x8f).contains(&b1) && bytes.len() >= op_off + 6 {
                let cc = usize::from(b1 - 0x80);
                let rel = i64::from(i32::from_le_bytes([
                    bytes[op_off + 2],
                    bytes[op_off + 3],
                    bytes[op_off + 4],
                    bytes[op_off + 5],
                ]));
                let target = addr.offset.wrapping_add(6).wrapping_add(rel as u64);
                return Some(self.emit_jcc(addr, 6, cc, target, exec_only));
            }
            if (0x40..=0x4f).contains(&b1) {
                return self.decode_cmovcc(
                    addr,
                    bytes,
                    op_off + 2,
                    usize::from(b1 - 0x40),
                    rex,
                    exec_only,
                );
            }
            if (0x90..=0x9f).contains(&b1) && !rex.w {
                return self.decode_setcc(
                    addr,
                    bytes,
                    op_off + 2,
                    usize::from(b1 - 0x90),
                    rex,
                    exec_only,
                );
            }
            if b1 == 0xb6 || b1 == 0xb7 {
                let src_sz = if b1 == 0xb6 { 1 } else { 2 };
                return self.decode_movzx(addr, bytes, op_off + 2, src_sz, rex, exec_only);
            }
            return None;
        }

        // `CDQE` (`48 98`)
        if rex.has_rex && rex.w && op == 0x98 {
            let ops = vec![op_un(PcodeOp::IntSExt, self.r64[0], self.r32[0])];
            return Some(self.finish(addr, 2, exec_only, "CDQE", "", ops));
        }

        // `MOV r32, imm32` / `MOV r64, imm64`
        if (0xb8..=0xbf).contains(&op) {
            let rd = rex.b | usize::from(op - 0xb8);
            if rex.w {
                if bytes.len() < op_off + 9 {
                    return None;
                }
                let mut arr = [0u8; 8];
                arr.copy_from_slice(&bytes[op_off + 1..op_off + 9]);
                let imm = u64::from_le_bytes(arr);
                let ops = vec![op_copy(self.r64[rd], const_vn(self.const_sp, imm, 8))];
                let txt = if exec_only {
                    String::new()
                } else {
                    let s = imm as i64;
                    format!("{},{}", REG64_NAMES[rd], fmt_x86_imm(s, s < 0))
                };
                return Some(self.finish_owned(
                    addr,
                    (op_off + 9) as u8,
                    exec_only,
                    "MOV",
                    txt,
                    ops,
                ));
            }
            if bytes.len() < op_off + 5 {
                return None;
            }
            let imm = u64::from(u32::from_le_bytes([
                bytes[op_off + 1],
                bytes[op_off + 2],
                bytes[op_off + 3],
                bytes[op_off + 4],
            ]));
            let ops = vec![
                op_copy(self.r32[rd], const_vn(self.const_sp, imm, 4)),
                op_un(PcodeOp::IntZExt, self.r64[rd], self.r32[rd]),
            ];
            let txt = if exec_only {
                String::new()
            } else {
                format!("{},{imm:#x}", REG32_NAMES[rd])
            };
            return Some(self.finish_owned(addr, (op_off + 5) as u8, exec_only, "MOV", txt, ops));
        }

        // `MOV r/m32/64, imm32` (`c7 /0`)
        if op == 0xc7 {
            let m = decode_modrm(bytes, op_off + 1, rex)?;
            let (raw_reg, mlen) = m.reg_and_len();
            if (raw_reg & 7) != 0 || bytes.len() < op_off + 1 + mlen + 4 {
                return None;
            }
            let ioff = op_off + 1 + mlen;
            let raw_imm = i32::from_le_bytes([
                bytes[ioff],
                bytes[ioff + 1],
                bytes[ioff + 2],
                bytes[ioff + 3],
            ]);
            let total = (ioff + 4) as u8;
            let imm_u = if rex.w {
                i64::from(raw_imm) as u64
            } else {
                u64::from(raw_imm as u32)
            };
            let sz = if rex.w { 8 } else { 4 };
            let mut ops = Vec::with_capacity(4);
            let dst_txt = self.write_rm(
                &mut ops,
                &m,
                addr.offset.wrapping_add(u64::from(total)),
                const_vn(self.const_sp, imm_u, sz),
                rex.w,
                exec_only,
            );
            let txt = if exec_only {
                String::new()
            } else {
                let disp_v = if rex.w {
                    i64::from(raw_imm)
                } else {
                    i64::from(raw_imm as u32)
                };
                format!("{dst_txt},{}", fmt_x86_imm(disp_v, rex.w && raw_imm < 0))
            };
            return Some(self.finish_owned(addr, total, exec_only, "MOV", txt, ops));
        }

        // `MOV r/m, r` (`89`) and `MOV r, r/m` (`8b`)
        if op == 0x89 || op == 0x8b {
            let m = decode_modrm(bytes, op_off + 1, rex)?;
            let (r, mlen) = m.reg_and_len();
            let total = (op_off + 1 + mlen) as u8;
            let next_ip = addr.offset.wrapping_add(u64::from(total));
            let mut ops = Vec::with_capacity(5);
            let txt = if op == 0x89 {
                let src = if rex.w { self.r64[r] } else { self.r32[r] };
                let dst_txt = self.write_rm(&mut ops, &m, next_ip, src, rex.w, exec_only);
                if exec_only {
                    String::new()
                } else {
                    format!("{dst_txt},{}", reg_name(r, rex.w))
                }
            } else {
                let (src, src_txt) = self.read_rm(&mut ops, &m, next_ip, rex.w, exec_only, 0);
                self.write_reg_res(&mut ops, r, src, rex.w);
                if exec_only {
                    String::new()
                } else {
                    format!("{},{src_txt}", reg_name(r, rex.w))
                }
            };
            return Some(self.finish_owned(addr, total, exec_only, "MOV", txt, ops));
        }

        // `LEA r32/64, [mem]` (`8d`)
        if op == 0x8d {
            let ModRm::Mem { reg, mem } = decode_modrm(bytes, op_off + 1, rex)? else {
                return None;
            };
            let total = (op_off + 1 + mem.len) as u8;
            let next_ip = addr.offset.wrapping_add(u64::from(total));
            let mut ops = Vec::with_capacity(4);
            let (ea, ea_txt) = self.emit_ea(&mut ops, &mem, next_ip, exec_only, 0);
            if rex.w {
                ops.push(op_copy(self.r64[reg], ea));
            } else {
                let t = uniq_vn(self.uniq_sp, self.uniq_base, 1, 4);
                ops.push(op_bin(
                    PcodeOp::SubPiece,
                    t,
                    ea,
                    const_vn(self.const_sp, 0, 4),
                ));
                ops.push(op_un(PcodeOp::IntZExt, self.r64[reg], t));
            }
            let txt = if exec_only {
                String::new()
            } else {
                format!("{},{ea_txt}", reg_name(reg, rex.w))
            };
            return Some(self.finish_owned(addr, total, exec_only, "LEA", txt, ops));
        }

        // `MOVSXD r64, r/m32` (`48/4c/49/4d 63`)
        if op == 0x63 && rex.w {
            let m = decode_modrm(bytes, op_off + 1, rex)?;
            let (reg, mlen) = m.reg_and_len();
            let total = (op_off + 1 + mlen) as u8;
            let mut ops = Vec::with_capacity(4);
            let (src, src_txt) = self.read_rm(
                &mut ops,
                &m,
                addr.offset.wrapping_add(u64::from(total)),
                false,
                exec_only,
                0,
            );
            ops.push(op_un(PcodeOp::IntSExt, self.r64[reg], src));
            let txt = if exec_only {
                String::new()
            } else {
                format!("{},{src_txt}", REG64_NAMES[reg])
            };
            return Some(self.finish_owned(addr, total, exec_only, "MOVSXD", txt, ops));
        }

        // `CALL r/m64` (`ff /2`), `JMP r/m64` (`ff /4`), and `INC`/`DEC r32` (`ff /0 /1`)
        if op == 0xff && !rex.w {
            let m = decode_modrm(bytes, op_off + 1, rex)?;
            let (raw_reg, mlen) = m.reg_and_len();
            let reg = raw_reg & 7;
            if reg <= 1 {
                return self.decode_inc_dec_reg(addr, bytes, op_off, rex, exec_only);
            }
            if reg != 2 && reg != 4 {
                return None;
            }
            let total = (op_off + 1 + mlen) as u8;
            let next_ip = addr.offset.wrapping_add(u64::from(total));
            let mut ops = Vec::with_capacity(5);
            let (target, t_txt) = self.read_rm(&mut ops, &m, next_ip, true, exec_only, 0);
            if reg == 2 {
                let rsp = self.r64[RSP_IDX];
                let call_target = if target == rsp {
                    let tmp = uniq_vn(self.uniq_sp, self.uniq_base, 2, 8);
                    ops.push(op_copy(tmp, rsp));
                    tmp
                } else {
                    target
                };
                ops.push(op_bin(
                    PcodeOp::IntSub,
                    rsp,
                    rsp,
                    const_vn(self.const_sp, 8, 8),
                ));
                ops.push(op_store(
                    self.const_sp,
                    self.ram_sp,
                    rsp,
                    const_vn(self.const_sp, next_ip, 8),
                ));
                ops.push(op_ctrl(PcodeOp::CallInd, call_target));
                return Some(self.finish_owned(addr, total, exec_only, "CALL", t_txt, ops));
            }
            ops.push(op_ctrl(PcodeOp::BranchInd, target));
            return Some(self.finish_owned(addr, total, exec_only, "JMP", t_txt, ops));
        }

        // `TEST r/m, r` (`85`)
        if op == 0x85 {
            let m = decode_modrm(bytes, op_off + 1, rex)?;
            let (reg, mlen) = m.reg_and_len();
            let total = (op_off + 1 + mlen) as u8;
            let mut ops = Vec::with_capacity(12);
            let (lhs, l_txt) = self.read_rm(
                &mut ops,
                &m,
                addr.offset.wrapping_add(u64::from(total)),
                rex.w,
                exec_only,
                0,
            );
            let rhs = if rex.w { self.r64[reg] } else { self.r32[reg] };
            let sz = if rex.w { 8 } else { 4 };
            let res = uniq_vn(self.uniq_sp, self.uniq_base, 2, sz);
            self.emit_logic_flags(&mut ops, PcodeOp::IntAnd, res, lhs, rhs, sz);
            let txt = if exec_only {
                String::new()
            } else {
                format!("{l_txt},{}", reg_name(reg, rex.w))
            };
            return Some(self.finish_owned(addr, total, exec_only, "TEST", txt, ops));
        }

        // ALU r/m, r & r, r/m (`ADD=0`, `OR=1`, `AND=4`, `SUB=5`, `XOR=6`, `CMP=7`)
        let alu_reg_rm = match op {
            0x01 | 0x03 => Some((0usize, op == 0x03)),
            0x09 | 0x0b => Some((1, op == 0x0b)),
            0x21 | 0x23 => Some((4, op == 0x23)),
            0x29 | 0x2b => Some((5, op == 0x2b)),
            0x31 | 0x33 => Some((6, op == 0x33)),
            0x39 | 0x3b => Some((7, op == 0x3b)),
            _ => None,
        };
        if let Some((alu_idx, reg_is_dst)) = alu_reg_rm {
            let m = decode_modrm(bytes, op_off + 1, rex)?;
            let (reg, mlen) = m.reg_and_len();
            if matches!(m, ModRm::Mem { .. })
                && ((!reg_is_dst && alu_idx != 7) || (reg_is_dst && matches!(alu_idx, 0 | 5)))
            {
                return None;
            }
            let total = (op_off + 1 + mlen) as u8;
            let next_ip = addr.offset.wrapping_add(u64::from(total));
            let sz = if rex.w { 8 } else { 4 };
            let r_vn = if rex.w { self.r64[reg] } else { self.r32[reg] };
            let mut ops = Vec::with_capacity(14);
            let (rm_vn, rm_txt) = self.read_rm(&mut ops, &m, next_ip, rex.w, exec_only, 0);
            let (lhs, rhs) = if reg_is_dst {
                (r_vn, rm_vn)
            } else {
                (rm_vn, r_vn)
            };
            let res = uniq_vn(self.uniq_sp, self.uniq_base, 2, sz);
            self.emit_alu(&mut ops, alu_idx, res, lhs, rhs, sz);
            if alu_idx != 7 {
                if reg_is_dst {
                    self.write_reg_res(&mut ops, reg, res, rex.w);
                } else if let ModRm::Reg { rm, .. } = m {
                    self.write_reg_res(&mut ops, rm, res, rex.w);
                }
            }
            let txt = if exec_only {
                String::new()
            } else if reg_is_dst {
                format!("{},{rm_txt}", reg_name(reg, rex.w))
            } else {
                format!("{rm_txt},{}", reg_name(reg, rex.w))
            };
            return Some(self.finish_owned(addr, total, exec_only, ALU_NAMES[alu_idx], txt, ops));
        }

        // ALU r/m, imm8 (`83 /r`) & r/m, imm32 (`81 /r`)
        if op == 0x83 || op == 0x81 {
            let m = decode_modrm(bytes, op_off + 1, rex)?;
            let (raw_reg, mlen) = m.reg_and_len();
            let alu_idx = raw_reg & 7;
            if alu_idx == 2 || alu_idx == 3 {
                return None;
            }
            if matches!(m, ModRm::Mem { .. }) && alu_idx != 7 {
                return None;
            }
            let imm_len = if op == 0x83 { 1usize } else { 4usize };
            let ioff = op_off + 1 + mlen;
            if bytes.len() < ioff + imm_len {
                return None;
            }
            let simm: i64 = if op == 0x83 {
                i64::from(bytes[ioff] as i8)
            } else {
                i64::from(i32::from_le_bytes([
                    bytes[ioff],
                    bytes[ioff + 1],
                    bytes[ioff + 2],
                    bytes[ioff + 3],
                ]))
            };
            let total = (ioff + imm_len) as u8;
            let next_ip = addr.offset.wrapping_add(u64::from(total));
            let sz = if rex.w { 8 } else { 4 };
            let mut ops = Vec::with_capacity(14);
            let (lhs, l_txt) = self.read_rm(&mut ops, &m, next_ip, rex.w, exec_only, 0);
            let rhs = const_vn(
                self.const_sp,
                if rex.w {
                    simm as u64
                } else {
                    u64::from(simm as u32)
                },
                sz,
            );
            let res = uniq_vn(self.uniq_sp, self.uniq_base, 2, sz);
            self.emit_alu(&mut ops, alu_idx, res, lhs, rhs, sz);
            if alu_idx != 7
                && let ModRm::Reg { rm, .. } = m
            {
                self.write_reg_res(&mut ops, rm, res, rex.w);
            }
            let txt = if exec_only {
                String::new()
            } else {
                let signed_disp = rex.w || (op == 0x83 && matches!(alu_idx, 0 | 5 | 7));
                let disp_v = if signed_disp {
                    simm
                } else {
                    i64::from(simm as u32)
                };
                format!("{l_txt},{}", fmt_x86_imm(disp_v, signed_disp && simm < 0))
            };
            return Some(self.finish_owned(addr, total, exec_only, ALU_NAMES[alu_idx], txt, ops));
        }

        // Rotates & shifts: `C1` (imm8), `D1` (1), `D3` (CL)
        if matches!(op, 0xc1 | 0xd1 | 0xd3) {
            return self.decode_shift_rot(addr, bytes, op, op_off, rex, exec_only);
        }

        self.decode_more(addr, bytes, op, op_off, rex, exec_only)
    }
}
