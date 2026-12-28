// SPDX-License-Identifier: MIT OR Apache-2.0
//! `0xED`-prefixed extended Z80A opcodes (block transfers/searches/I/O, 16-bit ALU, IM, RETI/RETN).

use crate::bus::BusZ80;
use crate::cpu::{Z80, flag};
use crate::tables::{SZPXY, SZXY};

impl Z80 {
    pub(crate) fn exec_ed(&mut self, bus: &mut impl BusZ80) -> u32 {
        self.inc_r();
        let op = self.fetch_u8(bus);
        match op {
            // IN r, (C) (0x70 is undocumented flags-only IN (C)).
            0x40 | 0x48 | 0x50 | 0x58 | 0x60 | 0x68 | 0x70 | 0x78 => {
                let val = bus.read_io(self.bc());
                let keep_c = self.f & flag::C;
                self.f = SZPXY[usize::from(val)] | keep_c;
                let r = (op >> 3) & 7;
                if r != 6 {
                    self.write_r(bus, r, val);
                }
                12
            }
            // OUT (C), r (0x71 outputs 0 on NMOS Z80A).
            0x41 | 0x49 | 0x51 | 0x59 | 0x61 | 0x69 | 0x71 | 0x79 => {
                let r = (op >> 3) & 7;
                let val = if r == 6 { 0 } else { self.read_r(bus, r) };
                bus.write_io(self.bc(), val);
                12
            }
            // SBC HL, ss
            0x42 | 0x52 | 0x62 | 0x72 => {
                let rhs = self.read_dd((op >> 4) & 3);
                self.alu_sbc16(rhs);
                15
            }
            // ADC HL, ss
            0x4A | 0x5A | 0x6A | 0x7A => {
                let rhs = self.read_dd((op >> 4) & 3);
                self.alu_adc16(rhs);
                15
            }
            // LD (nn), dd
            0x43 | 0x53 | 0x63 | 0x73 => {
                let addr = self.fetch_u16(bus);
                let val = self.read_dd((op >> 4) & 3);
                self.write_u16(bus, addr, val);
                20
            }
            // LD dd, (nn)
            0x4B | 0x5B | 0x6B | 0x7B => {
                let addr = self.fetch_u16(bus);
                let val = self.read_u16(bus, addr);
                self.write_dd((op >> 4) & 3, val);
                20
            }
            // NEG (and undocumented aliases).
            0x44 | 0x4C | 0x54 | 0x5C | 0x64 | 0x6C | 0x74 | 0x7C => {
                let orig = self.a;
                self.a = 0;
                self.alu_sub(orig, false);
                8
            }
            // RETN / RETI (and undocumented aliases).
            0x45 | 0x4D | 0x55 | 0x5D | 0x65 | 0x6D | 0x75 | 0x7D => {
                self.pc = self.pop_u16(bus);
                self.iff1 = self.iff2;
                14
            }
            // IM 0 / 1 / 2 (and undocumented aliases).
            0x46 | 0x4E | 0x66 | 0x6E => {
                self.im = 0;
                8
            }
            0x56 | 0x76 => {
                self.im = 1;
                8
            }
            0x5E | 0x7E => {
                self.im = 2;
                8
            }
            // LD I, A / LD R, A / LD A, I / LD A, R.
            0x47 => {
                self.i = self.a;
                9
            }
            0x4F => {
                self.r = self.a;
                9
            }
            0x57 => {
                self.a = self.i;
                let keep_c = self.f & flag::C;
                self.f = SZXY[usize::from(self.a)] | if self.iff2 { flag::PV } else { 0 } | keep_c;
                9
            }
            0x5F => {
                self.a = self.r;
                let keep_c = self.f & flag::C;
                self.f = SZXY[usize::from(self.a)] | if self.iff2 { flag::PV } else { 0 } | keep_c;
                9
            }
            // RRD
            0x67 => {
                let hl = self.hl();
                let mem = bus.read_mem(hl);
                let new_mem = (mem >> 4) | (self.a << 4);
                self.a = (self.a & 0xF0) | (mem & 0x0F);
                bus.write_mem(hl, new_mem);
                let keep_c = self.f & flag::C;
                self.f = SZPXY[usize::from(self.a)] | keep_c;
                18
            }
            // RLD
            0x6F => {
                let hl = self.hl();
                let mem = bus.read_mem(hl);
                let new_mem = (mem << 4) | (self.a & 0x0F);
                self.a = (self.a & 0xF0) | (mem >> 4);
                bus.write_mem(hl, new_mem);
                let keep_c = self.f & flag::C;
                self.f = SZPXY[usize::from(self.a)] | keep_c;
                18
            }
            // LDI / LDIR / LDD / LDDR
            0xA0 => self.block_ld(bus, 1, false),
            0xB0 => self.block_ld(bus, 1, true),
            0xA8 => self.block_ld(bus, -1, false),
            0xB8 => self.block_ld(bus, -1, true),
            // CPI / CPIR / CPD / CPDR
            0xA1 => self.block_cp(bus, 1, false),
            0xB1 => self.block_cp(bus, 1, true),
            0xA9 => self.block_cp(bus, -1, false),
            0xB9 => self.block_cp(bus, -1, true),
            // INI / INIR / IND / INDR
            0xA2 => self.block_in(bus, 1, false),
            0xB2 => self.block_in(bus, 1, true),
            0xAA => self.block_in(bus, -1, false),
            0xBA => self.block_in(bus, -1, true),
            // OUTI / OTIR / OUTD / OTDR
            0xA3 => self.block_out(bus, 1, false),
            0xB3 => self.block_out(bus, 1, true),
            0xAB => self.block_out(bus, -1, false),
            0xBB => self.block_out(bus, -1, true),
            // All other ED opcodes act as 2-byte 8-cycle NOPs.
            _ => 8,
        }
    }

    fn block_ld(&mut self, bus: &mut impl BusZ80, delta: i16, repeat: bool) -> u32 {
        let step = delta as u16;
        let val = bus.read_mem(self.hl());
        bus.write_mem(self.de(), val);
        self.set_hl(self.hl().wrapping_add(step));
        self.set_de(self.de().wrapping_add(step));
        let bc = self.bc().wrapping_sub(1);
        self.set_bc(bc);

        let n = val.wrapping_add(self.a);
        let keep = self.f & (flag::S | flag::Z | flag::C);
        self.f = keep
            | if (n & 0x02) != 0 { flag::Y } else { 0 }
            | if (n & 0x08) != 0 { flag::X } else { 0 }
            | if bc != 0 { flag::PV } else { 0 };

        if repeat && bc != 0 {
            self.pc = self.pc.wrapping_sub(2);
            21
        } else {
            16
        }
    }

    fn block_cp(&mut self, bus: &mut impl BusZ80, delta: i16, repeat: bool) -> u32 {
        let step = delta as u16;
        let val = bus.read_mem(self.hl());
        let res = self.a.wrapping_sub(val);
        let hf = (self.a & 0x0F) < (val & 0x0F);
        self.set_hl(self.hl().wrapping_add(step));
        let bc = self.bc().wrapping_sub(1);
        self.set_bc(bc);

        let n = res.wrapping_sub(u8::from(hf));
        let keep_c = self.f & flag::C;
        self.f = (res & flag::S)
            | if res == 0 { flag::Z } else { 0 }
            | if (n & 0x02) != 0 { flag::Y } else { 0 }
            | if (n & 0x08) != 0 { flag::X } else { 0 }
            | if hf { flag::H } else { 0 }
            | if bc != 0 { flag::PV } else { 0 }
            | flag::N
            | keep_c;

        if repeat && bc != 0 && res != 0 {
            self.pc = self.pc.wrapping_sub(2);
            21
        } else {
            16
        }
    }

    fn block_in(&mut self, bus: &mut impl BusZ80, delta: i16, repeat: bool) -> u32 {
        let step = delta as u16;
        let c_port = self.c;
        let val = bus.read_io(self.bc());
        self.b = self.b.wrapping_sub(1);
        bus.write_mem(self.hl(), val);
        self.set_hl(self.hl().wrapping_add(step));

        let c_adj = c_port.wrapping_add(delta as u8);
        let k = u16::from(val) + u16::from(c_adj);
        let hc = if k > 0xFF { flag::H | flag::C } else { 0 };
        let pv = SZPXY[usize::from(((k as u8) & 7) ^ self.b)] & flag::PV;
        let nf = if (val & 0x80) != 0 { flag::N } else { 0 };
        self.f = SZXY[usize::from(self.b)] | hc | pv | nf;

        if repeat && self.b != 0 {
            self.pc = self.pc.wrapping_sub(2);
            21
        } else {
            16
        }
    }

    fn block_out(&mut self, bus: &mut impl BusZ80, delta: i16, repeat: bool) -> u32 {
        let step = delta as u16;
        let val = bus.read_mem(self.hl());
        self.b = self.b.wrapping_sub(1);
        self.set_hl(self.hl().wrapping_add(step));
        bus.write_io(self.bc(), val);

        let k = u16::from(val) + u16::from(self.l);
        let hc = if k > 0xFF { flag::H | flag::C } else { 0 };
        let pv = SZPXY[usize::from(((k as u8) & 7) ^ self.b)] & flag::PV;
        let nf = if (val & 0x80) != 0 { flag::N } else { 0 };
        self.f = SZXY[usize::from(self.b)] | hc | pv | nf;

        if repeat && self.b != 0 {
            self.pc = self.pc.wrapping_sub(2);
            21
        } else {
            16
        }
    }
}
