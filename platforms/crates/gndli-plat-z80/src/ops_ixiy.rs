// SPDX-License-Identifier: MIT OR Apache-2.0
//! `0xDD` (`IX`) and `0xFD` (`IY`) indexed Z80A opcodes, including `DDCB`/`FDCB`.

use crate::bus::BusZ80;
use crate::cpu::{IndexReg, Z80};

/// Upper bound on consecutive `0xDD`/`0xFD` prefixes consumed in a single `step`.
const MAX_CHAINED_PREFIXES: u32 = 64;

impl Z80 {
    pub(crate) fn exec_indexed(&mut self, bus: &mut impl BusZ80, initial: IndexReg) -> u32 {
        let mut which = initial;
        let mut prefix_cycles = 4u32;
        let mut op = 0u8;

        for step_idx in 0..MAX_CHAINED_PREFIXES {
            self.inc_r();
            op = self.fetch_u8(bus);
            match op {
                0xDD if step_idx + 1 < MAX_CHAINED_PREFIXES => {
                    which = IndexReg::Ix;
                    prefix_cycles += 4;
                }
                0xFD if step_idx + 1 < MAX_CHAINED_PREFIXES => {
                    which = IndexReg::Iy;
                    prefix_cycles += 4;
                }
                0xDD | 0xFD => {
                    // Excess chained prefix acts as a 4-cycle NOP so all-prefix memory stays bounded.
                    return prefix_cycles + 4;
                }
                _ => break,
            }
        }

        let body_cycles = match op {
            0x09 | 0x19 | 0x29 | 0x39 => {
                let rhs = match (op >> 4) & 3 {
                    0 => self.bc(),
                    1 => self.de(),
                    2 => self.index(which),
                    _ => self.sp,
                };
                let res = self.alu_add16(self.index(which), rhs);
                self.set_index(which, res);
                11
            }
            0x21 => {
                let val = self.fetch_u16(bus);
                self.set_index(which, val);
                10
            }
            0x22 => {
                let addr = self.fetch_u16(bus);
                self.write_u16(bus, addr, self.index(which));
                16
            }
            0x23 => {
                self.set_index(which, self.index(which).wrapping_add(1));
                6
            }
            0x24 => {
                let res = self.alu_inc8(self.index_hi(which));
                self.set_index_hi(which, res);
                4
            }
            0x25 => {
                let res = self.alu_dec8(self.index_hi(which));
                self.set_index_hi(which, res);
                4
            }
            0x26 => {
                let val = self.fetch_u8(bus);
                self.set_index_hi(which, val);
                7
            }
            0x2A => {
                let addr = self.fetch_u16(bus);
                let val = self.read_u16(bus, addr);
                self.set_index(which, val);
                16
            }
            0x2B => {
                self.set_index(which, self.index(which).wrapping_sub(1));
                6
            }
            0x2C => {
                let res = self.alu_inc8(self.index_lo(which));
                self.set_index_lo(which, res);
                4
            }
            0x2D => {
                let res = self.alu_dec8(self.index_lo(which));
                self.set_index_lo(which, res);
                4
            }
            0x2E => {
                let val = self.fetch_u8(bus);
                self.set_index_lo(which, val);
                7
            }
            0x34 => {
                let addr = self.displace(bus, which);
                let val = bus.read_mem(addr);
                let res = self.alu_inc8(val);
                bus.write_mem(addr, res);
                19
            }
            0x35 => {
                let addr = self.displace(bus, which);
                let val = bus.read_mem(addr);
                let res = self.alu_dec8(val);
                bus.write_mem(addr, res);
                19
            }
            0x36 => {
                let addr = self.displace(bus, which);
                let val = self.fetch_u8(bus);
                bus.write_mem(addr, val);
                15
            }
            // LD r, (IX/IY+d) — uses real H/L, not IXH/IXL.
            0x46 | 0x4E | 0x56 | 0x5E | 0x66 | 0x6E | 0x7E => {
                let addr = self.displace(bus, which);
                let val = bus.read_mem(addr);
                self.write_r(bus, (op >> 3) & 7, val);
                15
            }
            // LD (IX/IY+d), r — uses real H/L, not IXH/IXL.
            0x70..=0x75 | 0x77 => {
                let addr = self.displace(bus, which);
                let val = self.read_r(bus, op & 7);
                bus.write_mem(addr, val);
                15
            }
            // Undocumented LD r, IXH/IXL and LD IXH/IXL, r (no memory operand).
            0x44
            | 0x45
            | 0x4C
            | 0x4D
            | 0x54
            | 0x55
            | 0x5C
            | 0x5D
            | 0x60..=0x65
            | 0x67..=0x6D
            | 0x6F
            | 0x7C
            | 0x7D => {
                let val = self.read_r_idx(op & 7, which);
                self.write_r_idx((op >> 3) & 7, which, val);
                4
            }
            // ALU A, (IX/IY+d)
            0x86 | 0x8E | 0x96 | 0x9E | 0xA6 | 0xAE | 0xB6 | 0xBE => {
                let addr = self.displace(bus, which);
                let val = bus.read_mem(addr);
                self.exec_alu8(op >> 3, val);
                15
            }
            // Undocumented ALU A, IXH/IXL
            0x84 | 0x85 | 0x8C | 0x8D | 0x94 | 0x95 | 0x9C | 0x9D | 0xA4 | 0xA5 | 0xAC | 0xAD
            | 0xB4 | 0xB5 | 0xBC | 0xBD => {
                let val = self.read_r_idx(op & 7, which);
                self.exec_alu8(op >> 3, val);
                4
            }
            // DDCB / FDCB: displacement byte precedes the sub-opcode.
            0xCB => {
                let addr = self.displace(bus, which);
                let sub = self.fetch_u8(bus);
                let val = bus.read_mem(addr);
                let outcome = self.apply_cb_op(sub, val, (addr >> 8) as u8);
                if outcome.write_back {
                    bus.write_mem(addr, outcome.value);
                    let r = sub & 7;
                    if r != 6 {
                        self.write_r(bus, r, outcome.value);
                    }
                    19
                } else {
                    16
                }
            }
            0xE1 => {
                let val = self.pop_u16(bus);
                self.set_index(which, val);
                10
            }
            0xE3 => {
                let mem = self.read_u16(bus, self.sp);
                self.write_u16(bus, self.sp, self.index(which));
                self.set_index(which, mem);
                19
            }
            0xE5 => {
                self.push_u16(bus, self.index(which));
                11
            }
            0xE9 => {
                self.pc = self.index(which);
                4
            }
            0xF9 => {
                self.sp = self.index(which);
                6
            }
            // All other opcodes ignore the DD/FD prefix and execute normally.
            other => self.exec_opcode(bus, other),
        };

        prefix_cycles + body_cycles
    }

    const fn read_r_idx(&self, code: u8, which: IndexReg) -> u8 {
        match code & 7 {
            0 => self.b,
            1 => self.c,
            2 => self.d,
            3 => self.e,
            4 => self.index_hi(which),
            5 => self.index_lo(which),
            _ => self.a,
        }
    }

    fn write_r_idx(&mut self, code: u8, which: IndexReg, val: u8) {
        match code & 7 {
            0 => self.b = val,
            1 => self.c = val,
            2 => self.d = val,
            3 => self.e = val,
            4 => self.set_index_hi(which, val),
            5 => self.set_index_lo(which, val),
            _ => self.a = val,
        }
    }
}
