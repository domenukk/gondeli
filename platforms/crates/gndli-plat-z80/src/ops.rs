// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unprefixed Zilog Z80A opcode execution (`0x00..=0xFF`).

use core::mem::swap;

use crate::bus::BusZ80;
use crate::cpu::{IndexReg, Z80, flag};
use crate::tables::BASE_CYCLE_TABLE;

impl Z80 {
    pub(crate) fn exec_base(&mut self, bus: &mut impl BusZ80) -> u32 {
        self.inc_r();
        let op = self.fetch_u8(bus);
        self.exec_opcode(bus, op)
    }

    pub(crate) fn exec_opcode(&mut self, bus: &mut impl BusZ80, op: u8) -> u32 {
        match op {
            0x00 => 4, // NOP
            0x01 | 0x11 | 0x21 | 0x31 => {
                let val = self.fetch_u16(bus);
                self.write_dd(op >> 4, val);
                10
            }
            0x02 => {
                bus.write_mem(self.bc(), self.a);
                7
            }
            0x12 => {
                bus.write_mem(self.de(), self.a);
                7
            }
            0x22 => {
                let addr = self.fetch_u16(bus);
                self.write_u16(bus, addr, self.hl());
                16
            }
            0x32 => {
                let addr = self.fetch_u16(bus);
                bus.write_mem(addr, self.a);
                13
            }
            0x03 | 0x13 | 0x23 | 0x33 => {
                let p = op >> 4;
                let v = self.read_dd(p).wrapping_add(1);
                self.write_dd(p, v);
                6
            }
            0x04 | 0x0C | 0x14 | 0x1C | 0x24 | 0x2C | 0x34 | 0x3C => {
                let r = (op >> 3) & 7;
                let v = self.read_r(bus, r);
                let res = self.alu_inc8(v);
                self.write_r(bus, r, res);
                if r == 6 { 11 } else { 4 }
            }
            0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D => {
                let r = (op >> 3) & 7;
                let v = self.read_r(bus, r);
                let res = self.alu_dec8(v);
                self.write_r(bus, r, res);
                if r == 6 { 11 } else { 4 }
            }
            0x06 | 0x0E | 0x16 | 0x1E | 0x26 | 0x2E | 0x36 | 0x3E => {
                let r = (op >> 3) & 7;
                let val = self.fetch_u8(bus);
                self.write_r(bus, r, val);
                if r == 6 { 10 } else { 7 }
            }
            0x07 => {
                // RLCA
                let c = self.a >> 7;
                self.a = (self.a << 1) | c;
                self.f =
                    (self.f & (flag::S | flag::Z | flag::PV)) | (self.a & (flag::Y | flag::X)) | c;
                4
            }
            0x0F => {
                // RRCA
                let c = self.a & 1;
                self.a = (self.a >> 1) | (c << 7);
                self.f =
                    (self.f & (flag::S | flag::Z | flag::PV)) | (self.a & (flag::Y | flag::X)) | c;
                4
            }
            0x17 => {
                // RLA
                let old_c = u8::from(self.get_flag(flag::C));
                let new_c = self.a >> 7;
                self.a = (self.a << 1) | old_c;
                self.f = (self.f & (flag::S | flag::Z | flag::PV))
                    | (self.a & (flag::Y | flag::X))
                    | new_c;
                4
            }
            0x1F => {
                // RRA
                let old_c = u8::from(self.get_flag(flag::C));
                let new_c = self.a & 1;
                self.a = (self.a >> 1) | (old_c << 7);
                self.f = (self.f & (flag::S | flag::Z | flag::PV))
                    | (self.a & (flag::Y | flag::X))
                    | new_c;
                4
            }
            0x08 => {
                // EX AF, AF'
                swap(&mut self.a, &mut self.a_alt);
                swap(&mut self.f, &mut self.f_alt);
                4
            }
            0x09 | 0x19 | 0x29 | 0x39 => {
                let rhs = self.read_dd(op >> 4);
                let res = self.alu_add16(self.hl(), rhs);
                self.set_hl(res);
                11
            }
            0x0A => {
                self.a = bus.read_mem(self.bc());
                7
            }
            0x1A => {
                self.a = bus.read_mem(self.de());
                7
            }
            0x2A => {
                let addr = self.fetch_u16(bus);
                let val = self.read_u16(bus, addr);
                self.set_hl(val);
                16
            }
            0x3A => {
                let addr = self.fetch_u16(bus);
                self.a = bus.read_mem(addr);
                13
            }
            0x0B | 0x1B | 0x2B | 0x3B => {
                let p = op >> 4;
                let v = self.read_dd(p).wrapping_sub(1);
                self.write_dd(p, v);
                6
            }
            0x10 => {
                // DJNZ e
                self.b = self.b.wrapping_sub(1);
                if self.b != 0 {
                    self.jr_rel(bus);
                    BASE_CYCLE_TABLE.cycles(op, true)
                } else {
                    self.pc = self.pc.wrapping_add(1);
                    BASE_CYCLE_TABLE.cycles(op, false)
                }
            }
            0x18 => {
                self.jr_rel(bus);
                12
            }
            0x20 | 0x28 | 0x30 | 0x38 => {
                let cc = (op >> 3) & 3;
                if self.cond_met(cc) {
                    self.jr_rel(bus);
                    BASE_CYCLE_TABLE.cycles(op, true)
                } else {
                    self.pc = self.pc.wrapping_add(1);
                    BASE_CYCLE_TABLE.cycles(op, false)
                }
            }
            0x27 => {
                self.alu_daa();
                4
            }
            0x2F => {
                // CPL
                self.a = !self.a;
                self.f = (self.f & (flag::S | flag::Z | flag::PV | flag::C))
                    | (self.a & (flag::Y | flag::X))
                    | flag::H
                    | flag::N;
                4
            }
            0x37 => {
                // SCF
                self.f = (self.f & (flag::S | flag::Z | flag::PV))
                    | (self.a & (flag::Y | flag::X))
                    | flag::C;
                4
            }
            0x3F => {
                // CCF
                let old_c = self.get_flag(flag::C);
                self.f = (self.f & (flag::S | flag::Z | flag::PV))
                    | (self.a & (flag::Y | flag::X))
                    | if old_c { flag::H } else { flag::C };
                4
            }
            0x76 => {
                // HALT
                self.halted = true;
                4
            }
            0x40..=0x7F => {
                let dst = (op >> 3) & 7;
                let src = op & 7;
                let val = self.read_r(bus, src);
                self.write_r(bus, dst, val);
                if dst == 6 || src == 6 { 7 } else { 4 }
            }
            0x80..=0xBF => {
                let src = op & 7;
                let val = self.read_r(bus, src);
                self.exec_alu8(op >> 3, val);
                if src == 6 { 7 } else { 4 }
            }
            0xC0 | 0xC8 | 0xD0 | 0xD8 | 0xE0 | 0xE8 | 0xF0 | 0xF8 => {
                if self.cond_met((op >> 3) & 7) {
                    self.pc = self.pop_u16(bus);
                    BASE_CYCLE_TABLE.cycles(op, true)
                } else {
                    BASE_CYCLE_TABLE.cycles(op, false)
                }
            }
            0xC1 | 0xD1 | 0xE1 | 0xF1 => {
                let val = self.pop_u16(bus);
                self.write_qq((op >> 4) & 3, val);
                10
            }
            0xC2 | 0xCA | 0xD2 | 0xDA | 0xE2 | 0xEA | 0xF2 | 0xFA => {
                let target = self.fetch_u16(bus);
                if self.cond_met((op >> 3) & 7) {
                    self.pc = target;
                }
                10
            }
            0xC3 => {
                self.pc = self.fetch_u16(bus);
                10
            }
            0xC4 | 0xCC | 0xD4 | 0xDC | 0xE4 | 0xEC | 0xF4 | 0xFC => {
                let target = self.fetch_u16(bus);
                if self.cond_met((op >> 3) & 7) {
                    self.push_u16(bus, self.pc);
                    self.pc = target;
                    BASE_CYCLE_TABLE.cycles(op, true)
                } else {
                    BASE_CYCLE_TABLE.cycles(op, false)
                }
            }
            0xC5 | 0xD5 | 0xE5 | 0xF5 => {
                let val = self.read_qq((op >> 4) & 3);
                self.push_u16(bus, val);
                11
            }
            0xC6 | 0xCE | 0xD6 | 0xDE | 0xE6 | 0xEE | 0xF6 | 0xFE => {
                let val = self.fetch_u8(bus);
                self.exec_alu8(op >> 3, val);
                7
            }
            0xC7 | 0xCF | 0xD7 | 0xDF | 0xE7 | 0xEF | 0xF7 | 0xFF => {
                self.push_u16(bus, self.pc);
                self.pc = u16::from(op & 0x38);
                11
            }
            0xC9 => {
                self.pc = self.pop_u16(bus);
                10
            }
            0xCB => self.exec_cb(bus),
            0xCD => {
                let target = self.fetch_u16(bus);
                self.push_u16(bus, self.pc);
                self.pc = target;
                17
            }
            0xD3 => {
                let port = u16::from_be_bytes([self.a, self.fetch_u8(bus)]);
                bus.write_io(port, self.a);
                11
            }
            0xD9 => {
                // EXX
                swap(&mut self.b, &mut self.b_alt);
                swap(&mut self.c, &mut self.c_alt);
                swap(&mut self.d, &mut self.d_alt);
                swap(&mut self.e, &mut self.e_alt);
                swap(&mut self.h, &mut self.h_alt);
                swap(&mut self.l, &mut self.l_alt);
                4
            }
            0xDB => {
                let port = u16::from_be_bytes([self.a, self.fetch_u8(bus)]);
                self.a = bus.read_io(port);
                11
            }
            0xDD => self.exec_indexed(bus, IndexReg::Ix),
            0xE3 => {
                // EX (SP), HL
                let mem = self.read_u16(bus, self.sp);
                self.write_u16(bus, self.sp, self.hl());
                self.set_hl(mem);
                19
            }
            0xE9 => {
                self.pc = self.hl();
                4
            }
            0xEB => {
                // EX DE, HL
                swap(&mut self.d, &mut self.h);
                swap(&mut self.e, &mut self.l);
                4
            }
            0xED => self.exec_ed(bus),
            0xF3 => {
                // DI
                self.iff1 = false;
                self.iff2 = false;
                self.ei_delay = 0;
                4
            }
            0xF9 => {
                self.sp = self.hl();
                6
            }
            0xFB => {
                // EI (takes effect after the following instruction completes).
                self.iff1 = true;
                self.iff2 = true;
                self.ei_delay = 1;
                4
            }
            0xFD => self.exec_indexed(bus, IndexReg::Iy),
        }
    }
}
