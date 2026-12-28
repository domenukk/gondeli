// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room MOS 6502 CPU execution state and instruction semantics.

use gndli_plat_sdk::PlatformError;

use crate::bus::Bus6502;
use crate::opcodes::{AddrMode, OP_TABLE};

/// Processor status register (`P`) flag bitmasks.
pub mod flag {
    /// Carry flag (bit 0).
    pub const C: u8 = 1 << 0;
    /// Zero flag (bit 1).
    pub const Z: u8 = 1 << 1;
    /// Interrupt disable flag (bit 2).
    pub const I: u8 = 1 << 2;
    /// Decimal mode flag (bit 3).
    pub const D: u8 = 1 << 3;
    /// Break command bit (bit 4, set only on `PHP`/`BRK` pushes).
    pub const B: u8 = 1 << 4;
    /// Unused status bit (bit 5, always pushed as `1`).
    pub const U: u8 = 1 << 5;
    /// Overflow flag (bit 6).
    pub const V: u8 = 1 << 6;
    /// Negative flag (bit 7).
    pub const N: u8 = 1 << 7;
}

const VEC_NMI: u16 = 0xFFFA;
const VEC_RESET: u16 = 0xFFFC;
const VEC_IRQ: u16 = 0xFFFE;

/// Clean-room NMOS 6502 CPU core (with optional Ricoh 2A03 decimal-mode disable).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mos6502 {
    /// Accumulator.
    pub a: u8,
    /// X index register.
    pub x: u8,
    /// Y index register.
    pub y: u8,
    /// Stack pointer (offset into page `0x0100..=0x01FF`).
    pub sp: u8,
    /// Program counter.
    pub pc: u16,
    /// Processor status register (`NV-BDIZC`).
    pub p: u8,
    /// Total executed cycles since reset.
    pub cycles: u64,
    /// Enables BCD arithmetic when `P.D` is set (`true` for NMOS 6502, `false` for 2A03).
    pub decimal_mode_enabled: bool,
    pending_nmi: bool,
    irq_line: bool,
}

impl Default for Mos6502 {
    fn default() -> Self {
        Self::new()
    }
}

impl Mos6502 {
    /// Serialized size in bytes produced by [`Self::encode_state`].
    pub const STATE_LEN: usize = 18;

    /// Creates a standard MOS 6502 core with BCD decimal mode enabled.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            a: 0,
            x: 0,
            y: 0,
            sp: 0xFD,
            pc: 0x0000,
            p: flag::U | flag::I,
            cycles: 0,
            decimal_mode_enabled: true,
            pending_nmi: false,
            irq_line: false,
        }
    }

    /// Creates a Ricoh 2A03-configured core (BCD decimal mode ignored on `ADC`/`SBC`).
    #[must_use]
    pub const fn new_2a03() -> Self {
        let mut cpu = Self::new();
        cpu.decimal_mode_enabled = false;
        cpu
    }

    /// Executes the hardware RESET sequence, loading `PC` from `0xFFFC..=0xFFFD` (7 cycles).
    pub fn reset<B: Bus6502>(&mut self, bus: &mut B) -> u32 {
        self.a = 0;
        self.x = 0;
        self.y = 0;
        self.sp = 0xFD;
        self.p = flag::U | flag::I;
        self.pending_nmi = false;
        self.irq_line = false;
        self.pc = read_u16(bus, VEC_RESET);
        self.cycles = 7;
        7
    }

    /// Latches a falling-edge non-maskable interrupt (NMI).
    pub fn trigger_nmi(&mut self) {
        self.pending_nmi = true;
    }

    /// Drives the level-sensitive maskable IRQ line (`true` = asserted).
    pub fn set_irq_line(&mut self, asserted: bool) {
        self.irq_line = asserted;
    }

    /// Returns `true` if the specified status flag is set.
    #[must_use]
    pub const fn get_flag(&self, bit: u8) -> bool {
        (self.p & bit) != 0
    }

    /// Sets or clears the specified status flag.
    pub fn set_flag(&mut self, bit: u8, val: bool) {
        if val {
            self.p |= bit;
        } else {
            self.p &= !bit;
        }
    }

    /// Encodes CPU registers and interrupt latches into a fixed 18-byte array.
    #[must_use]
    pub fn encode_state(&self) -> [u8; Self::STATE_LEN] {
        let mut out = [0u8; Self::STATE_LEN];
        out[0] = self.a;
        out[1] = self.x;
        out[2] = self.y;
        out[3] = self.sp;
        out[4..6].copy_from_slice(&self.pc.to_le_bytes());
        out[6] = self.p;
        out[7..15].copy_from_slice(&self.cycles.to_le_bytes());
        out[15] = u8::from(self.decimal_mode_enabled);
        out[16] = u8::from(self.pending_nmi);
        out[17] = u8::from(self.irq_line);
        out
    }

    /// Restores CPU registers and interrupt latches from an 18-byte slice.
    pub fn decode_state(&mut self, data: &[u8]) -> Result<(), PlatformError> {
        if data.len() != Self::STATE_LEN {
            return Err(PlatformError::InvalidSnapshot(
                "invalid 6502 CPU state length",
            ));
        }
        self.a = data[0];
        self.x = data[1];
        self.y = data[2];
        self.sp = data[3];
        self.pc = u16::from_le_bytes([data[4], data[5]]);
        self.p = data[6] | flag::U;
        self.cycles = u64::from_le_bytes([
            data[7], data[8], data[9], data[10], data[11], data[12], data[13], data[14],
        ]);
        self.decimal_mode_enabled = data[15] != 0;
        self.pending_nmi = data[16] != 0;
        self.irq_line = data[17] != 0;
        Ok(())
    }

    /// Services a pending NMI/IRQ if active, otherwise fetches and executes one
    /// documented instruction, returning the exact cycle count consumed.
    pub fn step<B: Bus6502>(&mut self, bus: &mut B) -> Result<u32, PlatformError> {
        if self.pending_nmi {
            self.pending_nmi = false;
            return Ok(self.service_interrupt(bus, VEC_NMI));
        }
        if self.irq_line && !self.get_flag(flag::I) {
            return Ok(self.service_interrupt(bus, VEC_IRQ));
        }

        let fetch_pc = self.pc;
        let opcode = self.fetch_u8(bus);
        let info = OP_TABLE[usize::from(opcode)].ok_or(PlatformError::InvalidOpcode {
            pc: fetch_pc,
            opcode: u16::from(opcode),
        })?;

        let (addr, crossed) = self.resolve_addr(bus, info.mode);
        let mut cycles = u32::from(info.base_cycles);
        if info.page_cross && info.mode != AddrMode::Rel && crossed {
            cycles += 1;
        }

        match opcode {
            // ORA
            0x01 | 0x05 | 0x09 | 0x0D | 0x11 | 0x15 | 0x19 | 0x1D => {
                self.a |= bus.read(addr);
                self.update_zn(self.a);
            }
            // AND
            0x21 | 0x25 | 0x29 | 0x2D | 0x31 | 0x35 | 0x39 | 0x3D => {
                self.a &= bus.read(addr);
                self.update_zn(self.a);
            }
            // EOR
            0x41 | 0x45 | 0x49 | 0x4D | 0x51 | 0x55 | 0x59 | 0x5D => {
                self.a ^= bus.read(addr);
                self.update_zn(self.a);
            }
            // ADC
            0x61 | 0x65 | 0x69 | 0x6D | 0x71 | 0x75 | 0x79 | 0x7D => {
                let val = bus.read(addr);
                self.adc(val);
            }
            // SBC
            0xE1 | 0xE5 | 0xE9 | 0xED | 0xF1 | 0xF5 | 0xF9 | 0xFD => {
                let val = bus.read(addr);
                self.sbc(val);
            }
            // CMP
            0xC1 | 0xC5 | 0xC9 | 0xCD | 0xD1 | 0xD5 | 0xD9 | 0xDD => {
                let val = bus.read(addr);
                self.compare(self.a, val);
            }
            // CPX
            0xE0 | 0xE4 | 0xEC => {
                let val = bus.read(addr);
                self.compare(self.x, val);
            }
            // CPY
            0xC0 | 0xC4 | 0xCC => {
                let val = bus.read(addr);
                self.compare(self.y, val);
            }
            // BIT
            0x24 | 0x2C => {
                let val = bus.read(addr);
                self.set_flag(flag::Z, (self.a & val) == 0);
                self.set_flag(flag::V, (val & flag::V) != 0);
                self.set_flag(flag::N, (val & flag::N) != 0);
            }
            // LDA / LDX / LDY
            0xA1 | 0xA5 | 0xA9 | 0xAD | 0xB1 | 0xB5 | 0xB9 | 0xBD => {
                self.a = bus.read(addr);
                self.update_zn(self.a);
            }
            0xA2 | 0xA6 | 0xAE | 0xB6 | 0xBE => {
                self.x = bus.read(addr);
                self.update_zn(self.x);
            }
            0xA0 | 0xA4 | 0xAC | 0xB4 | 0xBC => {
                self.y = bus.read(addr);
                self.update_zn(self.y);
            }
            // STA / STX / STY
            0x81 | 0x85 | 0x8D | 0x91 | 0x95 | 0x99 | 0x9D => bus.write(addr, self.a),
            0x86 | 0x8E | 0x96 => bus.write(addr, self.x),
            0x84 | 0x8C | 0x94 => bus.write(addr, self.y),
            // Transfers
            0xAA => {
                self.x = self.a;
                self.update_zn(self.x);
            }
            0xA8 => {
                self.y = self.a;
                self.update_zn(self.y);
            }
            0xBA => {
                self.x = self.sp;
                self.update_zn(self.x);
            }
            0x8A => {
                self.a = self.x;
                self.update_zn(self.a);
            }
            0x9A => self.sp = self.x,
            0x98 => {
                self.a = self.y;
                self.update_zn(self.a);
            }
            // Shifts & Rotates
            0x0A => self.a = self.asl(self.a),
            0x06 | 0x0E | 0x16 | 0x1E => {
                let res = self.asl(bus.read(addr));
                bus.write(addr, res);
            }
            0x4A => self.a = self.lsr(self.a),
            0x46 | 0x4E | 0x56 | 0x5E => {
                let res = self.lsr(bus.read(addr));
                bus.write(addr, res);
            }
            0x2A => self.a = self.rol(self.a),
            0x26 | 0x2E | 0x36 | 0x3E => {
                let res = self.rol(bus.read(addr));
                bus.write(addr, res);
            }
            0x6A => self.a = self.ror(self.a),
            0x66 | 0x6E | 0x76 | 0x7E => {
                let res = self.ror(bus.read(addr));
                bus.write(addr, res);
            }
            // INC / DEC
            0xE6 | 0xEE | 0xF6 | 0xFE => {
                let res = bus.read(addr).wrapping_add(1);
                bus.write(addr, res);
                self.update_zn(res);
            }
            0xC6 | 0xCE | 0xD6 | 0xDE => {
                let res = bus.read(addr).wrapping_sub(1);
                bus.write(addr, res);
                self.update_zn(res);
            }
            0xE8 => {
                self.x = self.x.wrapping_add(1);
                self.update_zn(self.x);
            }
            0xC8 => {
                self.y = self.y.wrapping_add(1);
                self.update_zn(self.y);
            }
            0xCA => {
                self.x = self.x.wrapping_sub(1);
                self.update_zn(self.x);
            }
            0x88 => {
                self.y = self.y.wrapping_sub(1);
                self.update_zn(self.y);
            }
            // Branches
            0x10 => cycles += self.branch(!self.get_flag(flag::N), addr),
            0x30 => cycles += self.branch(self.get_flag(flag::N), addr),
            0x50 => cycles += self.branch(!self.get_flag(flag::V), addr),
            0x70 => cycles += self.branch(self.get_flag(flag::V), addr),
            0x90 => cycles += self.branch(!self.get_flag(flag::C), addr),
            0xB0 => cycles += self.branch(self.get_flag(flag::C), addr),
            0xD0 => cycles += self.branch(!self.get_flag(flag::Z), addr),
            0xF0 => cycles += self.branch(self.get_flag(flag::Z), addr),
            // Jumps & Subroutines
            0x4C | 0x6C => self.pc = addr,
            0x20 => {
                let ret = self.pc.wrapping_sub(1);
                self.push_u16(bus, ret);
                self.pc = addr;
            }
            0x60 => {
                let ret = self.pull_u16(bus);
                self.pc = ret.wrapping_add(1);
            }
            0x40 => {
                self.p = (self.pull_u8(bus) & !flag::B) | flag::U;
                self.pc = self.pull_u16(bus);
            }
            0x00 => {
                self.pc = self.pc.wrapping_add(1);
                self.push_u16(bus, self.pc);
                self.push_u8(bus, self.p | flag::B | flag::U);
                self.set_flag(flag::I, true);
                self.pc = read_u16(bus, VEC_IRQ);
            }
            // Stack
            0x48 => self.push_u8(bus, self.a),
            0x08 => self.push_u8(bus, self.p | flag::B | flag::U),
            0x68 => {
                self.a = self.pull_u8(bus);
                self.update_zn(self.a);
            }
            0x28 => self.p = (self.pull_u8(bus) & !flag::B) | flag::U,
            // Flags & NOP
            0x18 => self.set_flag(flag::C, false),
            0x38 => self.set_flag(flag::C, true),
            0x58 => self.set_flag(flag::I, false),
            0x78 => self.set_flag(flag::I, true),
            0xB8 => self.set_flag(flag::V, false),
            0xD8 => self.set_flag(flag::D, false),
            0xF8 => self.set_flag(flag::D, true),
            0xEA => {}
            _ => {
                return Err(PlatformError::InvalidOpcode {
                    pc: fetch_pc,
                    opcode: u16::from(opcode),
                });
            }
        }

        self.cycles += u64::from(cycles);
        Ok(cycles)
    }

    fn service_interrupt<B: Bus6502>(&mut self, bus: &mut B, vector: u16) -> u32 {
        self.push_u16(bus, self.pc);
        self.push_u8(bus, (self.p & !flag::B) | flag::U);
        self.set_flag(flag::I, true);
        self.pc = read_u16(bus, vector);
        self.cycles += 7;
        7
    }

    fn resolve_addr<B: Bus6502>(&mut self, bus: &mut B, mode: AddrMode) -> (u16, bool) {
        match mode {
            AddrMode::Imp | AddrMode::Acc => (0, false),
            AddrMode::Imm => {
                let addr = self.pc;
                self.pc = self.pc.wrapping_add(1);
                (addr, false)
            }
            AddrMode::Zp => (u16::from(self.fetch_u8(bus)), false),
            AddrMode::ZpX => (u16::from(self.fetch_u8(bus).wrapping_add(self.x)), false),
            AddrMode::ZpY => (u16::from(self.fetch_u8(bus).wrapping_add(self.y)), false),
            AddrMode::Rel => {
                let offset = self.fetch_u8(bus) as i8 as i32;
                let target = self.pc.wrapping_add_signed(offset as i16);
                (target, (target & 0xFF00) != (self.pc & 0xFF00))
            }
            AddrMode::Abs => (self.fetch_u16(bus), false),
            AddrMode::AbsX => {
                let base = self.fetch_u16(bus);
                let addr = base.wrapping_add(u16::from(self.x));
                (addr, (base & 0xFF00) != (addr & 0xFF00))
            }
            AddrMode::AbsY => {
                let base = self.fetch_u16(bus);
                let addr = base.wrapping_add(u16::from(self.y));
                (addr, (base & 0xFF00) != (addr & 0xFF00))
            }
            AddrMode::Ind => {
                let ptr = self.fetch_u16(bus);
                let lo = bus.read(ptr);
                // Authentic NMOS 6502 hardware page-boundary wrap quirk on `JMP ($xxFF)`.
                let hi_addr = (ptr & 0xFF00) | (ptr.wrapping_add(1) & 0x00FF);
                let hi = bus.read(hi_addr);
                (u16::from_le_bytes([lo, hi]), false)
            }
            AddrMode::IndX => {
                let zp = self.fetch_u8(bus).wrapping_add(self.x);
                let lo = bus.read(u16::from(zp));
                let hi = bus.read(u16::from(zp.wrapping_add(1)));
                (u16::from_le_bytes([lo, hi]), false)
            }
            AddrMode::IndY => {
                let zp = self.fetch_u8(bus);
                let lo = bus.read(u16::from(zp));
                let hi = bus.read(u16::from(zp.wrapping_add(1)));
                let base = u16::from_le_bytes([lo, hi]);
                let addr = base.wrapping_add(u16::from(self.y));
                (addr, (base & 0xFF00) != (addr & 0xFF00))
            }
        }
    }

    fn branch(&mut self, cond: bool, target: u16) -> u32 {
        if !cond {
            return 0;
        }
        let crossed = (self.pc & 0xFF00) != (target & 0xFF00);
        self.pc = target;
        if crossed { 2 } else { 1 }
    }

    fn adc(&mut self, val: u8) {
        let a = self.a;
        let carry = u16::from(self.get_flag(flag::C));
        if self.decimal_mode_enabled && self.get_flag(flag::D) {
            let mut lo = u16::from(a & 0x0F) + u16::from(val & 0x0F) + carry;
            let bin = u16::from(a) + u16::from(val) + carry;
            if lo > 0x09 {
                lo += 0x06;
            }
            let mut hi = u16::from(a >> 4) + u16::from(val >> 4) + u16::from(lo > 0x0F);
            let intermediate = ((hi << 4) | (lo & 0x0F)) as u8;
            self.set_flag(flag::Z, (bin & 0xFF) == 0);
            self.set_flag(flag::N, (intermediate & 0x80) != 0);
            self.set_flag(flag::V, (!(a ^ val) & (a ^ intermediate) & 0x80) != 0);
            if hi > 0x09 {
                hi += 0x06;
            }
            self.set_flag(flag::C, hi > 0x0F);
            self.a = (((hi & 0x0F) << 4) | (lo & 0x0F)) as u8;
        } else {
            let sum = u16::from(a) + u16::from(val) + carry;
            let res = sum as u8;
            self.set_flag(flag::C, sum > 0xFF);
            self.set_flag(flag::V, (!(a ^ val) & (a ^ res) & 0x80) != 0);
            self.a = res;
            self.update_zn(res);
        }
    }

    fn sbc(&mut self, val: u8) {
        let a = self.a;
        let borrow = i16::from(!self.get_flag(flag::C));
        let bin = i16::from(a) - i16::from(val) - borrow;
        let bin_u8 = bin as u8;
        self.set_flag(flag::C, bin >= 0);
        self.set_flag(flag::V, ((a ^ bin_u8) & (a ^ val) & 0x80) != 0);
        self.set_flag(flag::Z, bin_u8 == 0);
        self.set_flag(flag::N, (bin_u8 & 0x80) != 0);

        if self.decimal_mode_enabled && self.get_flag(flag::D) {
            let mut lo = i16::from(a & 0x0F) - i16::from(val & 0x0F) - borrow;
            let mut hi = i16::from(a >> 4) - i16::from(val >> 4);
            if lo < 0 {
                lo -= 6;
                hi -= 1;
            }
            if hi < 0 {
                hi -= 6;
            }
            self.a = (((hi & 0x0F) << 4) | (lo & 0x0F)) as u8;
        } else {
            self.a = bin_u8;
        }
    }

    fn compare(&mut self, reg: u8, val: u8) {
        let diff = reg.wrapping_sub(val);
        self.set_flag(flag::C, reg >= val);
        self.update_zn(diff);
    }

    fn asl(&mut self, val: u8) -> u8 {
        self.set_flag(flag::C, (val & 0x80) != 0);
        let res = val << 1;
        self.update_zn(res);
        res
    }

    fn lsr(&mut self, val: u8) -> u8 {
        self.set_flag(flag::C, (val & 0x01) != 0);
        let res = val >> 1;
        self.update_zn(res);
        res
    }

    fn rol(&mut self, val: u8) -> u8 {
        let carry = u8::from(self.get_flag(flag::C));
        self.set_flag(flag::C, (val & 0x80) != 0);
        let res = (val << 1) | carry;
        self.update_zn(res);
        res
    }

    fn ror(&mut self, val: u8) -> u8 {
        let carry = u8::from(self.get_flag(flag::C)) << 7;
        self.set_flag(flag::C, (val & 0x01) != 0);
        let res = (val >> 1) | carry;
        self.update_zn(res);
        res
    }

    fn update_zn(&mut self, val: u8) {
        self.set_flag(flag::Z, val == 0);
        self.set_flag(flag::N, (val & 0x80) != 0);
    }

    fn fetch_u8<B: Bus6502>(&mut self, bus: &mut B) -> u8 {
        let v = bus.read(self.pc);
        self.pc = self.pc.wrapping_add(1);
        v
    }

    fn fetch_u16<B: Bus6502>(&mut self, bus: &mut B) -> u16 {
        let lo = self.fetch_u8(bus);
        let hi = self.fetch_u8(bus);
        u16::from_le_bytes([lo, hi])
    }

    fn push_u8<B: Bus6502>(&mut self, bus: &mut B, val: u8) {
        bus.write(0x0100 | u16::from(self.sp), val);
        self.sp = self.sp.wrapping_sub(1);
    }

    fn pull_u8<B: Bus6502>(&mut self, bus: &mut B) -> u8 {
        self.sp = self.sp.wrapping_add(1);
        bus.read(0x0100 | u16::from(self.sp))
    }

    fn push_u16<B: Bus6502>(&mut self, bus: &mut B, val: u16) {
        let [lo, hi] = val.to_le_bytes();
        self.push_u8(bus, hi);
        self.push_u8(bus, lo);
    }

    fn pull_u16<B: Bus6502>(&mut self, bus: &mut B) -> u16 {
        let lo = self.pull_u8(bus);
        let hi = self.pull_u8(bus);
        u16::from_le_bytes([lo, hi])
    }
}

fn read_u16<B: Bus6502>(bus: &mut B, addr: u16) -> u16 {
    let lo = bus.read(addr);
    let hi = bus.read(addr.wrapping_add(1));
    u16::from_le_bytes([lo, hi])
}
