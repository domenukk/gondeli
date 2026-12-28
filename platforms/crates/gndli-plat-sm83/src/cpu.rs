// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room Sharp SM83 CPU state and base opcode execution.

use gndli_plat_sdk::PlatformError;

use crate::bus::BusSm83;
use crate::tables::BASE_CYCLE_TABLE;

/// Flag register (`F`) bitmasks (lower 4 bits are always zero).
pub mod flag {
    /// Zero flag (bit 7).
    pub const Z: u8 = 1 << 7;
    /// Subtraction flag (bit 6).
    pub const N: u8 = 1 << 6;
    /// Half-carry flag (bit 5).
    pub const H: u8 = 1 << 5;
    /// Carry flag (bit 4).
    pub const C: u8 = 1 << 4;
}

/// Interrupt enable (`IE` at `0xFFFF`) and request (`IF` at `0xFF0F`) bitmasks.
pub mod irq {
    /// VBlank interrupt (vector `0x0040`).
    pub const VBLANK: u8 = 1 << 0;
    /// LCD STAT interrupt (vector `0x0048`).
    pub const STAT: u8 = 1 << 1;
    /// Timer interrupt (vector `0x0050`).
    pub const TIMER: u8 = 1 << 2;
    /// Serial interrupt (vector `0x0058`).
    pub const SERIAL: u8 = 1 << 3;
    /// Joypad interrupt (vector `0x0060`).
    pub const JOYPAD: u8 = 1 << 4;
}

const ADDR_IF: u16 = 0xFF0F;
const ADDR_IE: u16 = 0xFFFF;

/// Clean-room Sharp SM83 CPU core.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sm83 {
    /// Accumulator `A`.
    pub a: u8,
    /// Flags `F` (lower nibble always masked to `0`).
    pub f: u8,
    /// Register `B`.
    pub b: u8,
    /// Register `C`.
    pub c: u8,
    /// Register `D`.
    pub d: u8,
    /// Register `E`.
    pub e: u8,
    /// Register `H`.
    pub h: u8,
    /// Register `L`.
    pub l: u8,
    /// Stack pointer `SP`.
    pub sp: u16,
    /// Program counter `PC`.
    pub pc: u16,
    /// Interrupt master enable (`IME`).
    pub ime: bool,
    /// Pending 1-instruction `EI` delay counter (`0` or `1`).
    pub ime_delay: u8,
    /// `true` while halted by `HALT` (`0x76`).
    pub halted: bool,
    /// `true` while stopped by `STOP` (`0x10`).
    pub stopped: bool,
    /// Total executed T-cycles since reset.
    pub cycles: u64,
}

impl Default for Sm83 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sm83 {
    /// Serialized size in bytes produced by [`Self::encode_state`].
    pub const STATE_LEN: usize = 24;

    /// Creates a new SM83 initialized to the standard post-boot DMG register state.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            a: 0x01,
            f: 0xB0,
            b: 0x00,
            c: 0x13,
            d: 0x00,
            e: 0xD8,
            h: 0x01,
            l: 0x4D,
            sp: 0xFFFE,
            pc: 0x0100,
            ime: false,
            ime_delay: 0,
            halted: false,
            stopped: false,
            cycles: 0,
        }
    }

    /// Resets registers to standard post-boot DMG state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Returns `AF` register pair.
    #[must_use]
    pub const fn af(&self) -> u16 {
        u16::from_be_bytes([self.a, self.f & 0xF0])
    }

    /// Returns `BC` register pair.
    #[must_use]
    pub const fn bc(&self) -> u16 {
        u16::from_be_bytes([self.b, self.c])
    }

    /// Returns `DE` register pair.
    #[must_use]
    pub const fn de(&self) -> u16 {
        u16::from_be_bytes([self.d, self.e])
    }

    /// Returns `HL` register pair.
    #[must_use]
    pub const fn hl(&self) -> u16 {
        u16::from_be_bytes([self.h, self.l])
    }

    /// Sets `BC` register pair.
    pub fn set_bc(&mut self, val: u16) {
        [self.b, self.c] = val.to_be_bytes();
    }

    /// Sets `DE` register pair.
    pub fn set_de(&mut self, val: u16) {
        [self.d, self.e] = val.to_be_bytes();
    }

    /// Sets `HL` register pair.
    pub fn set_hl(&mut self, val: u16) {
        [self.h, self.l] = val.to_be_bytes();
    }

    /// Returns `true` if `bit` is set in `F`.
    #[must_use]
    pub const fn get_flag(&self, bit: u8) -> bool {
        (self.f & bit) != 0
    }

    /// Sets all four flags cleanly while keeping lower nibble zero.
    pub fn set_flags(&mut self, z: bool, n: bool, h: bool, c: bool) {
        self.f = (u8::from(z) << 7) | (u8::from(n) << 6) | (u8::from(h) << 5) | (u8::from(c) << 4);
    }

    /// Encodes CPU registers and control latches into a 24-byte array.
    #[must_use]
    pub fn encode_state(&self) -> [u8; Self::STATE_LEN] {
        let mut out = [0u8; Self::STATE_LEN];
        out[0] = self.a;
        out[1] = self.f & 0xF0;
        out[2] = self.b;
        out[3] = self.c;
        out[4] = self.d;
        out[5] = self.e;
        out[6] = self.h;
        out[7] = self.l;
        out[8..10].copy_from_slice(&self.sp.to_le_bytes());
        out[10..12].copy_from_slice(&self.pc.to_le_bytes());
        out[12] = u8::from(self.ime);
        out[13] = self.ime_delay;
        out[14] = u8::from(self.halted);
        out[15] = u8::from(self.stopped);
        out[16..24].copy_from_slice(&self.cycles.to_le_bytes());
        out
    }

    /// Restores CPU registers and control latches from a 24-byte slice.
    pub fn decode_state(&mut self, data: &[u8]) -> Result<(), PlatformError> {
        if data.len() != Self::STATE_LEN {
            return Err(PlatformError::InvalidSnapshot(
                "invalid SM83 CPU state length",
            ));
        }
        self.a = data[0];
        self.f = data[1] & 0xF0;
        self.b = data[2];
        self.c = data[3];
        self.d = data[4];
        self.e = data[5];
        self.h = data[6];
        self.l = data[7];
        self.sp = u16::from_le_bytes([data[8], data[9]]);
        self.pc = u16::from_le_bytes([data[10], data[11]]);
        self.ime = data[12] != 0;
        self.ime_delay = data[13].min(1);
        self.halted = data[14] != 0;
        self.stopped = data[15] != 0;
        self.cycles = u64::from_le_bytes([
            data[16], data[17], data[18], data[19], data[20], data[21], data[22], data[23],
        ]);
        Ok(())
    }

    /// Services a pending enabled interrupt or executes one instruction, returning
    /// exact T-cycles consumed.
    pub fn step<B: BusSm83>(&mut self, bus: &mut B) -> Result<u32, PlatformError> {
        let ie = bus.read(ADDR_IE);
        let if_reg = bus.read(ADDR_IF);
        let pending = ie & if_reg & 0x1F;

        if self.halted {
            if pending != 0 {
                self.halted = false;
            } else {
                self.cycles += 4;
                return Ok(4);
            }
        }
        if self.stopped {
            if pending != 0 {
                self.stopped = false;
            } else {
                self.cycles += 4;
                return Ok(4);
            }
        }
        if self.ime && pending != 0 {
            let bit = pending.trailing_zeros() as u8;
            bus.write(ADDR_IF, if_reg & !(1 << bit));
            self.ime = false;
            self.ime_delay = 0;
            self.push_u16(bus, self.pc);
            self.pc = 0x0040 + u16::from(bit) * 8;
            self.cycles += 20;
            return Ok(20);
        }

        let enable_ime_after = self.ime_delay > 0;
        self.ime_delay = 0;

        let fetch_pc = self.pc;
        let op = self.fetch_u8(bus);
        let base = BASE_CYCLE_TABLE.base(op);
        if base == 0 {
            return Err(PlatformError::InvalidOpcode {
                pc: fetch_pc,
                opcode: u16::from(op),
            });
        }

        let t_cycles = self.exec_base(bus, op, u32::from(base));

        if enable_ime_after && op != 0xF3 {
            self.ime = true;
        }
        self.f &= 0xF0;
        self.cycles += u64::from(t_cycles);
        Ok(t_cycles)
    }

    fn exec_base<B: BusSm83>(&mut self, bus: &mut B, op: u8, base: u32) -> u32 {
        match op {
            0x00 => base, // NOP
            0x10 => {
                // STOP 0 (consumes padding byte)
                let _pad = self.fetch_u8(bus);
                self.stopped = true;
                base
            }
            0x76 => {
                self.halted = true;
                base
            }
            0xCB => self.exec_cb(bus),
            // LD r16, d16
            0x01 => {
                let v = self.fetch_u16(bus);
                self.set_bc(v);
                base
            }
            0x11 => {
                let v = self.fetch_u16(bus);
                self.set_de(v);
                base
            }
            0x21 => {
                let v = self.fetch_u16(bus);
                self.set_hl(v);
                base
            }
            0x31 => {
                self.sp = self.fetch_u16(bus);
                base
            }
            // Indirect A loads/stores
            0x02 => {
                bus.write(self.bc(), self.a);
                base
            }
            0x12 => {
                bus.write(self.de(), self.a);
                base
            }
            0x22 => {
                let hl = self.hl();
                bus.write(hl, self.a);
                self.set_hl(hl.wrapping_add(1));
                base
            }
            0x32 => {
                let hl = self.hl();
                bus.write(hl, self.a);
                self.set_hl(hl.wrapping_sub(1));
                base
            }
            0x0A => {
                self.a = bus.read(self.bc());
                base
            }
            0x1A => {
                self.a = bus.read(self.de());
                base
            }
            0x2A => {
                let hl = self.hl();
                self.a = bus.read(hl);
                self.set_hl(hl.wrapping_add(1));
                base
            }
            0x3A => {
                let hl = self.hl();
                self.a = bus.read(hl);
                self.set_hl(hl.wrapping_sub(1));
                base
            }
            0x08 => {
                let addr = self.fetch_u16(bus);
                let [lo, hi] = self.sp.to_le_bytes();
                bus.write(addr, lo);
                bus.write(addr.wrapping_add(1), hi);
                base
            }
            // INC / DEC r16 (no flags affected)
            0x03 => {
                self.set_bc(self.bc().wrapping_add(1));
                base
            }
            0x13 => {
                self.set_de(self.de().wrapping_add(1));
                base
            }
            0x23 => {
                self.set_hl(self.hl().wrapping_add(1));
                base
            }
            0x33 => {
                self.sp = self.sp.wrapping_add(1);
                base
            }
            0x0B => {
                self.set_bc(self.bc().wrapping_sub(1));
                base
            }
            0x1B => {
                self.set_de(self.de().wrapping_sub(1));
                base
            }
            0x2B => {
                self.set_hl(self.hl().wrapping_sub(1));
                base
            }
            0x3B => {
                self.sp = self.sp.wrapping_sub(1);
                base
            }
            // ADD HL, r16
            0x09 => {
                self.add_hl(self.bc());
                base
            }
            0x19 => {
                self.add_hl(self.de());
                base
            }
            0x29 => {
                self.add_hl(self.hl());
                base
            }
            0x39 => {
                self.add_hl(self.sp);
                base
            }
            // INC / DEC r8
            0x04 | 0x0C | 0x14 | 0x1C | 0x24 | 0x2C | 0x34 | 0x3C => {
                let reg = (op >> 3) & 7;
                let v = self.read_r8(bus, reg);
                let r = v.wrapping_add(1);
                let c = self.get_flag(flag::C);
                self.set_flags(r == 0, false, (v & 0x0F) == 0x0F, c);
                self.write_r8(bus, reg, r);
                base
            }
            0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 | 0x3D => {
                let reg = (op >> 3) & 7;
                let v = self.read_r8(bus, reg);
                let r = v.wrapping_sub(1);
                let c = self.get_flag(flag::C);
                self.set_flags(r == 0, true, (v & 0x0F) == 0x00, c);
                self.write_r8(bus, reg, r);
                base
            }
            // LD r8, d8
            0x06 | 0x0E | 0x16 | 0x1E | 0x26 | 0x2E | 0x36 | 0x3E => {
                let reg = (op >> 3) & 7;
                let v = self.fetch_u8(bus);
                self.write_r8(bus, reg, v);
                base
            }
            // Accumulator rotates & misc flags
            0x07 => {
                let c = (self.a & 0x80) != 0;
                self.a = self.a.rotate_left(1);
                self.set_flags(false, false, false, c);
                base
            }
            0x0F => {
                let c = (self.a & 0x01) != 0;
                self.a = self.a.rotate_right(1);
                self.set_flags(false, false, false, c);
                base
            }
            0x17 => {
                let old_c = u8::from(self.get_flag(flag::C));
                let c = (self.a & 0x80) != 0;
                self.a = (self.a << 1) | old_c;
                self.set_flags(false, false, false, c);
                base
            }
            0x1F => {
                let old_c = u8::from(self.get_flag(flag::C)) << 7;
                let c = (self.a & 0x01) != 0;
                self.a = (self.a >> 1) | old_c;
                self.set_flags(false, false, false, c);
                base
            }
            0x27 => {
                self.daa();
                base
            }
            0x2F => {
                self.a = !self.a;
                let z = self.get_flag(flag::Z);
                let c = self.get_flag(flag::C);
                self.set_flags(z, true, true, c);
                base
            }
            0x37 => {
                let z = self.get_flag(flag::Z);
                self.set_flags(z, false, false, true);
                base
            }
            0x3F => {
                let z = self.get_flag(flag::Z);
                let c = !self.get_flag(flag::C);
                self.set_flags(z, false, false, c);
                base
            }
            // Relative jumps
            0x18 => {
                let off = self.fetch_u8(bus) as i8;
                self.pc = self.pc.wrapping_add_signed(i16::from(off));
                base
            }
            0x20 | 0x28 | 0x30 | 0x38 => {
                let off = self.fetch_u8(bus) as i8;
                if self.cond((op >> 3) & 3) {
                    self.pc = self.pc.wrapping_add_signed(i16::from(off));
                    base + 4
                } else {
                    base
                }
            }
            // LD r8, r8 (0x76 HALT matched above)
            0x40..=0x7F => {
                let dst = (op >> 3) & 7;
                let src = op & 7;
                let v = self.read_r8(bus, src);
                self.write_r8(bus, dst, v);
                base
            }
            // ALU A, r8
            0x80..=0xBF => {
                let kind = (op >> 3) & 7;
                let val = self.read_r8(bus, op & 7);
                self.alu_r8(kind, val);
                base
            }
            // ALU A, d8
            0xC6 | 0xCE | 0xD6 | 0xDE | 0xE6 | 0xEE | 0xF6 | 0xFE => {
                let kind = (op >> 3) & 7;
                let val = self.fetch_u8(bus);
                self.alu_r8(kind, val);
                base
            }
            // Returns
            0xC0 | 0xC8 | 0xD0 | 0xD8 => {
                if self.cond((op >> 3) & 3) {
                    self.pc = self.pop_u16(bus);
                    base + 12
                } else {
                    base
                }
            }
            0xC9 => {
                self.pc = self.pop_u16(bus);
                base
            }
            0xD9 => {
                self.pc = self.pop_u16(bus);
                self.ime = true;
                base
            }
            // Jumps & Calls
            0xC2 | 0xCA | 0xD2 | 0xDA => {
                let addr = self.fetch_u16(bus);
                if self.cond((op >> 3) & 3) {
                    self.pc = addr;
                    base + 4
                } else {
                    base
                }
            }
            0xC3 => {
                self.pc = self.fetch_u16(bus);
                base
            }
            0xE9 => {
                self.pc = self.hl();
                base
            }
            0xC4 | 0xCC | 0xD4 | 0xDC => {
                let addr = self.fetch_u16(bus);
                if self.cond((op >> 3) & 3) {
                    self.push_u16(bus, self.pc);
                    self.pc = addr;
                    base + 12
                } else {
                    base
                }
            }
            0xCD => {
                let addr = self.fetch_u16(bus);
                self.push_u16(bus, self.pc);
                self.pc = addr;
                base
            }
            0xC7 | 0xCF | 0xD7 | 0xDF | 0xE7 | 0xEF | 0xF7 | 0xFF => {
                self.push_u16(bus, self.pc);
                self.pc = u16::from(op & 0x38);
                base
            }
            // PUSH / POP
            0xC1 => {
                let v = self.pop_u16(bus);
                self.set_bc(v);
                base
            }
            0xD1 => {
                let v = self.pop_u16(bus);
                self.set_de(v);
                base
            }
            0xE1 => {
                let v = self.pop_u16(bus);
                self.set_hl(v);
                base
            }
            0xF1 => {
                let v = self.pop_u16(bus);
                let [hi, lo] = v.to_be_bytes();
                self.a = hi;
                self.f = lo & 0xF0;
                base
            }
            0xC5 => {
                self.push_u16(bus, self.bc());
                base
            }
            0xD5 => {
                self.push_u16(bus, self.de());
                base
            }
            0xE5 => {
                self.push_u16(bus, self.hl());
                base
            }
            0xF5 => {
                self.push_u16(bus, self.af());
                base
            }
            // High RAM & direct A loads/stores
            0xE0 => {
                let off = self.fetch_u8(bus);
                bus.write(0xFF00 | u16::from(off), self.a);
                base
            }
            0xF0 => {
                let off = self.fetch_u8(bus);
                self.a = bus.read(0xFF00 | u16::from(off));
                base
            }
            0xE2 => {
                bus.write(0xFF00 | u16::from(self.c), self.a);
                base
            }
            0xF2 => {
                self.a = bus.read(0xFF00 | u16::from(self.c));
                base
            }
            0xEA => {
                let addr = self.fetch_u16(bus);
                bus.write(addr, self.a);
                base
            }
            0xFA => {
                let addr = self.fetch_u16(bus);
                self.a = bus.read(addr);
                base
            }
            // SP arithmetic & interrupts
            0xE8 => {
                let off = self.fetch_u8(bus) as i8;
                self.sp = self.add_sp_signed(off);
                base
            }
            0xF8 => {
                let off = self.fetch_u8(bus) as i8;
                let res = self.add_sp_signed(off);
                self.set_hl(res);
                base
            }
            0xF9 => {
                self.sp = self.hl();
                base
            }
            0xF3 => {
                self.ime = false;
                self.ime_delay = 0;
                base
            }
            0xFB => {
                self.ime_delay = 1;
                base
            }
            _ => base,
        }
    }

    fn cond(&self, cc: u8) -> bool {
        match cc {
            0 => !self.get_flag(flag::Z),
            1 => self.get_flag(flag::Z),
            2 => !self.get_flag(flag::C),
            _ => self.get_flag(flag::C),
        }
    }

    fn add_hl(&mut self, val: u16) {
        let hl = self.hl();
        let sum = u32::from(hl) + u32::from(val);
        let z = self.get_flag(flag::Z);
        let h = ((hl & 0x0FFF) + (val & 0x0FFF)) > 0x0FFF;
        let c = sum > 0xFFFF;
        self.set_hl(sum as u16);
        self.set_flags(z, false, h, c);
    }

    fn add_sp_signed(&mut self, off: i8) -> u16 {
        let u = u16::from(off as u8);
        let sp = self.sp;
        let h = ((sp & 0x000F) + (u & 0x000F)) > 0x000F;
        let c = ((sp & 0x00FF) + (u & 0x00FF)) > 0x00FF;
        self.set_flags(false, false, h, c);
        sp.wrapping_add_signed(i16::from(off))
    }

    fn alu_r8(&mut self, kind: u8, val: u8) {
        let a = self.a;
        match kind {
            0 | 1 => {
                let carry = if kind == 1 {
                    u16::from(self.get_flag(flag::C))
                } else {
                    0
                };
                let sum = u16::from(a) + u16::from(val) + carry;
                let res = sum as u8;
                let h = ((a & 0x0F) + (val & 0x0F) + carry as u8) > 0x0F;
                self.a = res;
                self.set_flags(res == 0, false, h, sum > 0xFF);
            }
            2 | 3 | 7 => {
                let borrow = if kind == 3 {
                    i16::from(self.get_flag(flag::C))
                } else {
                    0
                };
                let diff = i16::from(a) - i16::from(val) - borrow;
                let res = diff as u8;
                let h = (i16::from(a & 0x0F) - i16::from(val & 0x0F) - borrow) < 0;
                if kind != 7 {
                    self.a = res;
                }
                self.set_flags(res == 0, true, h, diff < 0);
            }
            4 => {
                self.a &= val;
                self.set_flags(self.a == 0, false, true, false);
            }
            5 => {
                self.a ^= val;
                self.set_flags(self.a == 0, false, false, false);
            }
            _ => {
                self.a |= val;
                self.set_flags(self.a == 0, false, false, false);
            }
        }
    }

    fn daa(&mut self) {
        let mut adjust = 0u8;
        let mut carry = self.get_flag(flag::C);
        let n = self.get_flag(flag::N);
        if !n {
            if carry || self.a > 0x99 {
                adjust |= 0x60;
                carry = true;
            }
            if self.get_flag(flag::H) || (self.a & 0x0F) > 0x09 {
                adjust |= 0x06;
            }
            self.a = self.a.wrapping_add(adjust);
        } else {
            if carry {
                adjust |= 0x60;
            }
            if self.get_flag(flag::H) {
                adjust |= 0x06;
            }
            self.a = self.a.wrapping_sub(adjust);
        }
        self.set_flags(self.a == 0, n, false, carry);
    }

    pub(crate) fn read_r8<B: BusSm83>(&self, bus: &mut B, reg: u8) -> u8 {
        match reg {
            0 => self.b,
            1 => self.c,
            2 => self.d,
            3 => self.e,
            4 => self.h,
            5 => self.l,
            6 => bus.read(self.hl()),
            _ => self.a,
        }
    }

    pub(crate) fn write_r8<B: BusSm83>(&mut self, bus: &mut B, reg: u8, val: u8) {
        match reg {
            0 => self.b = val,
            1 => self.c = val,
            2 => self.d = val,
            3 => self.e = val,
            4 => self.h = val,
            5 => self.l = val,
            6 => bus.write(self.hl(), val),
            _ => self.a = val,
        }
    }

    pub(crate) fn fetch_u8<B: BusSm83>(&mut self, bus: &mut B) -> u8 {
        let v = bus.read(self.pc);
        self.pc = self.pc.wrapping_add(1);
        v
    }

    fn fetch_u16<B: BusSm83>(&mut self, bus: &mut B) -> u16 {
        let lo = self.fetch_u8(bus);
        let hi = self.fetch_u8(bus);
        u16::from_le_bytes([lo, hi])
    }

    fn push_u16<B: BusSm83>(&mut self, bus: &mut B, val: u16) {
        let [lo, hi] = val.to_le_bytes();
        self.sp = self.sp.wrapping_sub(1);
        bus.write(self.sp, hi);
        self.sp = self.sp.wrapping_sub(1);
        bus.write(self.sp, lo);
    }

    fn pop_u16<B: BusSm83>(&mut self, bus: &mut B) -> u16 {
        let lo = bus.read(self.sp);
        self.sp = self.sp.wrapping_add(1);
        let hi = bus.read(self.sp);
        self.sp = self.sp.wrapping_add(1);
        u16::from_le_bytes([lo, hi])
    }
}
