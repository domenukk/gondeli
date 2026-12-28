// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room Zilog Z80A CPU core state, ALU helpers, interrupts, and serialization.

use gndli_plat_sdk::PlatformError;

use crate::bus::BusZ80;
use crate::codec::SnapReader;
use crate::tables::{SZPXY, SZXY};

/// Z80 flag register (`F`) bitmasks.
pub mod flag {
    /// Sign flag (bit 7).
    pub const S: u8 = 1 << 7;
    /// Zero flag (bit 6).
    pub const Z: u8 = 1 << 6;
    /// Undocumented Y / F5 flag (bit 5).
    pub const Y: u8 = 1 << 5;
    /// Half-carry flag (bit 4).
    pub const H: u8 = 1 << 4;
    /// Undocumented X / F3 flag (bit 3).
    pub const X: u8 = 1 << 3;
    /// Parity / Overflow flag (bit 2).
    pub const PV: u8 = 1 << 2;
    /// Add / Subtract flag (bit 1).
    pub const N: u8 = 1 << 1;
    /// Carry flag (bit 0).
    pub const C: u8 = 1 << 0;
}

/// Selected index register for `0xDD` (`IX`) or `0xFD` (`IY`) prefixed instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IndexReg {
    Ix,
    Iy,
}

/// Clean-room Zilog Z80A CPU core.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Z80 {
    /// Accumulator `A`.
    pub a: u8,
    /// Flags register `F`.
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
    /// Alternate accumulator `A'`.
    pub a_alt: u8,
    /// Alternate flags `F'`.
    pub f_alt: u8,
    /// Alternate register `B'`.
    pub b_alt: u8,
    /// Alternate register `C'`.
    pub c_alt: u8,
    /// Alternate register `D'`.
    pub d_alt: u8,
    /// Alternate register `E'`.
    pub e_alt: u8,
    /// Alternate register `H'`.
    pub h_alt: u8,
    /// Alternate register `L'`.
    pub l_alt: u8,
    /// Index register `IX`.
    pub ix: u16,
    /// Index register `IY`.
    pub iy: u16,
    /// Stack pointer `SP`.
    pub sp: u16,
    /// Program counter `PC`.
    pub pc: u16,
    /// Interrupt page address register `I`.
    pub i: u8,
    /// Memory refresh counter `R`.
    pub r: u8,
    /// Interrupt flip-flop 1 (maskable IRQ enable).
    pub iff1: bool,
    /// Interrupt flip-flop 2 (shadow of `IFF1` saved across NMI).
    pub iff2: bool,
    /// Maskable interrupt mode (`0`, `1`, or `2`).
    pub im: u8,
    /// Pending 1-instruction `EI` delay counter (`0` or `1`).
    pub ei_delay: u8,
    /// `true` while halted by `HALT` (`0x76`).
    pub halted: bool,
    /// Total executed T-cycles since reset.
    pub cycles: u64,
}

impl Default for Z80 {
    fn default() -> Self {
        Self::new()
    }
}

impl Z80 {
    /// Serialized size in bytes produced by [`Self::encode_state`].
    pub const STATE_LEN: usize = 39;

    /// Creates a new Z80A initialized to hardware reset state (`PC = 0x0000`, `SP = 0xFFFF`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            a: 0xFF,
            f: 0xFF,
            b: 0,
            c: 0,
            d: 0,
            e: 0,
            h: 0,
            l: 0,
            a_alt: 0,
            f_alt: 0,
            b_alt: 0,
            c_alt: 0,
            d_alt: 0,
            e_alt: 0,
            h_alt: 0,
            l_alt: 0,
            ix: 0xFFFF,
            iy: 0xFFFF,
            sp: 0xFFFF,
            pc: 0x0000,
            i: 0,
            r: 0,
            iff1: false,
            iff2: false,
            im: 0,
            ei_delay: 0,
            halted: false,
            cycles: 0,
        }
    }

    /// Resets the CPU to deterministic hardware reset state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Returns the `AF` register pair.
    #[must_use]
    pub const fn af(&self) -> u16 {
        u16::from_be_bytes([self.a, self.f])
    }

    /// Sets the `AF` register pair.
    pub fn set_af(&mut self, val: u16) {
        [self.a, self.f] = val.to_be_bytes();
    }

    /// Returns the `BC` register pair.
    #[must_use]
    pub const fn bc(&self) -> u16 {
        u16::from_be_bytes([self.b, self.c])
    }

    /// Sets the `BC` register pair.
    pub fn set_bc(&mut self, val: u16) {
        [self.b, self.c] = val.to_be_bytes();
    }

    /// Returns the `DE` register pair.
    #[must_use]
    pub const fn de(&self) -> u16 {
        u16::from_be_bytes([self.d, self.e])
    }

    /// Sets the `DE` register pair.
    pub fn set_de(&mut self, val: u16) {
        [self.d, self.e] = val.to_be_bytes();
    }

    /// Returns the `HL` register pair.
    #[must_use]
    pub const fn hl(&self) -> u16 {
        u16::from_be_bytes([self.h, self.l])
    }

    /// Sets the `HL` register pair.
    pub fn set_hl(&mut self, val: u16) {
        [self.h, self.l] = val.to_be_bytes();
    }

    /// Returns `true` if `bit` is set in `F`.
    #[must_use]
    pub const fn get_flag(&self, bit: u8) -> bool {
        (self.f & bit) != 0
    }

    /// Sets or clears `bit` in `F`.
    pub fn set_flag(&mut self, bit: u8, on: bool) {
        if on {
            self.f |= bit;
        } else {
            self.f &= !bit;
        }
    }

    /// Executes a single Z80 instruction (or one 4-cycle `HALT` NOP), returning elapsed T-cycles.
    pub fn step(&mut self, bus: &mut impl BusZ80) -> u32 {
        // An EI delay from the preceding instruction expires once this instruction finishes;
        // clearing before dispatch means a fresh EI executed here sets it back to 1.
        self.ei_delay = 0;
        let used = if self.halted {
            self.inc_r();
            4
        } else {
            self.exec_base(bus)
        };
        self.cycles = self.cycles.wrapping_add(u64::from(used));
        used
    }

    /// Triggers a non-maskable interrupt (vector `0x0066`), returning elapsed T-cycles (`11`).
    pub fn trigger_nmi(&mut self, bus: &mut impl BusZ80) -> u32 {
        self.halted = false;
        self.iff2 = self.iff1;
        self.iff1 = false;
        self.ei_delay = 0;
        self.inc_r();
        self.push_u16(bus, self.pc);
        self.pc = 0x0066;
        self.cycles = self.cycles.wrapping_add(11);
        11
    }

    /// Attempts to accept a maskable interrupt using `data_bus` for IM 0 / IM 2.
    ///
    /// Returns the elapsed T-cycles (`13` in IM 0/1, `19` in IM 2) if accepted, or `0` if masked.
    pub fn trigger_irq(&mut self, bus: &mut impl BusZ80, data_bus: u8) -> u32 {
        if !self.iff1 || self.ei_delay > 0 {
            return 0;
        }
        self.halted = false;
        self.iff1 = false;
        self.iff2 = false;
        self.inc_r();
        let used = match self.im {
            0 => {
                // Most IM 0 peripherals drive an RST instruction (commonly 0xFF = RST 38h).
                if (data_bus & 0xC7) == 0xC7 {
                    self.push_u16(bus, self.pc);
                    self.pc = u16::from(data_bus & 0x38);
                    13
                } else {
                    self.exec_opcode(bus, data_bus) + 2
                }
            }
            1 => {
                self.push_u16(bus, self.pc);
                self.pc = 0x0038;
                13
            }
            _ => {
                let vec_addr = u16::from_be_bytes([self.i, data_bus]);
                let target = self.read_u16(bus, vec_addr);
                self.push_u16(bus, self.pc);
                self.pc = target;
                19
            }
        };
        self.cycles = self.cycles.wrapping_add(u64::from(used));
        used
    }

    /// Encodes all CPU registers and control latches into a deterministic 39-byte array.
    #[must_use]
    pub fn encode_state(&self) -> [u8; Self::STATE_LEN] {
        let mut out = [0u8; Self::STATE_LEN];
        out[0] = self.a;
        out[1] = self.f;
        out[2] = self.b;
        out[3] = self.c;
        out[4] = self.d;
        out[5] = self.e;
        out[6] = self.h;
        out[7] = self.l;
        out[8] = self.a_alt;
        out[9] = self.f_alt;
        out[10] = self.b_alt;
        out[11] = self.c_alt;
        out[12] = self.d_alt;
        out[13] = self.e_alt;
        out[14] = self.h_alt;
        out[15] = self.l_alt;
        out[16..18].copy_from_slice(&self.ix.to_le_bytes());
        out[18..20].copy_from_slice(&self.iy.to_le_bytes());
        out[20..22].copy_from_slice(&self.sp.to_le_bytes());
        out[22..24].copy_from_slice(&self.pc.to_le_bytes());
        out[24] = self.i;
        out[25] = self.r;
        out[26] = u8::from(self.iff1);
        out[27] = u8::from(self.iff2);
        out[28] = self.im;
        out[29] = self.ei_delay;
        out[30] = u8::from(self.halted);
        out[31..39].copy_from_slice(&self.cycles.to_le_bytes());
        out
    }

    /// Restores CPU state from a 39-byte slice produced by [`Self::encode_state`].
    pub fn decode_state(&mut self, data: &[u8]) -> Result<(), PlatformError> {
        if data.len() != Self::STATE_LEN {
            return Err(PlatformError::InvalidSnapshot(
                "unexpected Z80 CPU state length",
            ));
        }
        let mut r = SnapReader::new(data);
        let a = r.take_u8()?;
        let f = r.take_u8()?;
        let b = r.take_u8()?;
        let c = r.take_u8()?;
        let d = r.take_u8()?;
        let e = r.take_u8()?;
        let h = r.take_u8()?;
        let l = r.take_u8()?;
        let a_alt = r.take_u8()?;
        let f_alt = r.take_u8()?;
        let b_alt = r.take_u8()?;
        let c_alt = r.take_u8()?;
        let d_alt = r.take_u8()?;
        let e_alt = r.take_u8()?;
        let h_alt = r.take_u8()?;
        let l_alt = r.take_u8()?;
        let ix = r.take_u16()?;
        let iy = r.take_u16()?;
        let sp = r.take_u16()?;
        let pc = r.take_u16()?;
        let i = r.take_u8()?;
        let r_reg = r.take_u8()?;
        let iff1 = r.take_bool()?;
        let iff2 = r.take_bool()?;
        let im = r.take_u8()?;
        if im > 2 {
            return Err(PlatformError::InvalidSnapshot("invalid Z80 interrupt mode"));
        }
        let ei_delay = r.take_u8()?;
        if ei_delay > 1 {
            return Err(PlatformError::InvalidSnapshot("invalid Z80 EI delay"));
        }
        let halted = r.take_bool()?;
        let cycles = r.take_u64()?;
        *self = Self {
            a,
            f,
            b,
            c,
            d,
            e,
            h,
            l,
            a_alt,
            f_alt,
            b_alt,
            c_alt,
            d_alt,
            e_alt,
            h_alt,
            l_alt,
            ix,
            iy,
            sp,
            pc,
            i,
            r: r_reg,
            iff1,
            iff2,
            im,
            ei_delay,
            halted,
            cycles,
        };
        Ok(())
    }

    pub(crate) fn inc_r(&mut self) {
        self.r = (self.r & 0x80) | (self.r.wrapping_add(1) & 0x7F);
    }

    pub(crate) fn fetch_u8(&mut self, bus: &mut impl BusZ80) -> u8 {
        let v = bus.read_mem(self.pc);
        self.pc = self.pc.wrapping_add(1);
        v
    }

    pub(crate) fn fetch_u16(&mut self, bus: &mut impl BusZ80) -> u16 {
        let lo = self.fetch_u8(bus);
        let hi = self.fetch_u8(bus);
        u16::from_le_bytes([lo, hi])
    }

    pub(crate) fn read_u16(&self, bus: &mut impl BusZ80, addr: u16) -> u16 {
        let lo = bus.read_mem(addr);
        let hi = bus.read_mem(addr.wrapping_add(1));
        u16::from_le_bytes([lo, hi])
    }

    pub(crate) fn write_u16(&self, bus: &mut impl BusZ80, addr: u16, val: u16) {
        let bytes = val.to_le_bytes();
        bus.write_mem(addr, bytes[0]);
        bus.write_mem(addr.wrapping_add(1), bytes[1]);
    }

    pub(crate) fn push_u16(&mut self, bus: &mut impl BusZ80, val: u16) {
        let bytes = val.to_le_bytes();
        self.sp = self.sp.wrapping_sub(1);
        bus.write_mem(self.sp, bytes[1]);
        self.sp = self.sp.wrapping_sub(1);
        bus.write_mem(self.sp, bytes[0]);
    }

    pub(crate) fn pop_u16(&mut self, bus: &mut impl BusZ80) -> u16 {
        let lo = bus.read_mem(self.sp);
        self.sp = self.sp.wrapping_add(1);
        let hi = bus.read_mem(self.sp);
        self.sp = self.sp.wrapping_add(1);
        u16::from_le_bytes([lo, hi])
    }

    pub(crate) const fn index(&self, which: IndexReg) -> u16 {
        match which {
            IndexReg::Ix => self.ix,
            IndexReg::Iy => self.iy,
        }
    }

    pub(crate) fn set_index(&mut self, which: IndexReg, val: u16) {
        match which {
            IndexReg::Ix => self.ix = val,
            IndexReg::Iy => self.iy = val,
        }
    }

    pub(crate) const fn index_hi(&self, which: IndexReg) -> u8 {
        (self.index(which) >> 8) as u8
    }

    pub(crate) const fn index_lo(&self, which: IndexReg) -> u8 {
        self.index(which) as u8
    }

    pub(crate) fn set_index_hi(&mut self, which: IndexReg, val: u8) {
        let lo = self.index_lo(which);
        self.set_index(which, u16::from_be_bytes([val, lo]));
    }

    pub(crate) fn set_index_lo(&mut self, which: IndexReg, val: u8) {
        let hi = self.index_hi(which);
        self.set_index(which, u16::from_be_bytes([hi, val]));
    }

    pub(crate) fn displace(&mut self, bus: &mut impl BusZ80, which: IndexReg) -> u16 {
        let disp = self.fetch_u8(bus) as i8;
        self.index(which).wrapping_add(disp as i16 as u16)
    }

    pub(crate) fn read_r(&self, bus: &mut impl BusZ80, code: u8) -> u8 {
        match code & 7 {
            0 => self.b,
            1 => self.c,
            2 => self.d,
            3 => self.e,
            4 => self.h,
            5 => self.l,
            6 => bus.read_mem(self.hl()),
            _ => self.a,
        }
    }

    pub(crate) fn write_r(&mut self, bus: &mut impl BusZ80, code: u8, val: u8) {
        match code & 7 {
            0 => self.b = val,
            1 => self.c = val,
            2 => self.d = val,
            3 => self.e = val,
            4 => self.h = val,
            5 => self.l = val,
            6 => bus.write_mem(self.hl(), val),
            _ => self.a = val,
        }
    }

    pub(crate) const fn read_dd(&self, code: u8) -> u16 {
        match code & 3 {
            0 => self.bc(),
            1 => self.de(),
            2 => self.hl(),
            _ => self.sp,
        }
    }

    pub(crate) fn write_dd(&mut self, code: u8, val: u16) {
        match code & 3 {
            0 => self.set_bc(val),
            1 => self.set_de(val),
            2 => self.set_hl(val),
            _ => self.sp = val,
        }
    }

    pub(crate) const fn read_qq(&self, code: u8) -> u16 {
        match code & 3 {
            0 => self.bc(),
            1 => self.de(),
            2 => self.hl(),
            _ => self.af(),
        }
    }

    pub(crate) fn write_qq(&mut self, code: u8, val: u16) {
        match code & 3 {
            0 => self.set_bc(val),
            1 => self.set_de(val),
            2 => self.set_hl(val),
            _ => self.set_af(val),
        }
    }

    pub(crate) const fn cond_met(&self, cc: u8) -> bool {
        match cc & 7 {
            0 => !self.get_flag(flag::Z),
            1 => self.get_flag(flag::Z),
            2 => !self.get_flag(flag::C),
            3 => self.get_flag(flag::C),
            4 => !self.get_flag(flag::PV),
            5 => self.get_flag(flag::PV),
            6 => !self.get_flag(flag::S),
            _ => self.get_flag(flag::S),
        }
    }

    pub(crate) fn alu_add(&mut self, val: u8, with_carry: bool) {
        let a = u16::from(self.a);
        let b = u16::from(val);
        let c = u16::from(with_carry && self.get_flag(flag::C));
        let sum = a + b + c;
        let res = sum as u8;
        let hf = ((self.a & 0x0F) + (val & 0x0F) + (c as u8)) > 0x0F;
        let vf = ((self.a ^ res) & (val ^ res) & 0x80) != 0;
        let cf = sum > 0xFF;
        self.a = res;
        self.f = SZXY[usize::from(res)]
            | if hf { flag::H } else { 0 }
            | if vf { flag::PV } else { 0 }
            | if cf { flag::C } else { 0 };
    }

    pub(crate) fn alu_sub(&mut self, val: u8, with_carry: bool) {
        let a = i16::from(self.a);
        let b = i16::from(val);
        let c = i16::from(with_carry && self.get_flag(flag::C));
        let diff = a - b - c;
        let res = diff as u8;
        let hf = (i16::from(self.a & 0x0F) - i16::from(val & 0x0F) - c) < 0;
        let vf = ((self.a ^ val) & (self.a ^ res) & 0x80) != 0;
        let cf = diff < 0;
        self.a = res;
        self.f = SZXY[usize::from(res)]
            | flag::N
            | if hf { flag::H } else { 0 }
            | if vf { flag::PV } else { 0 }
            | if cf { flag::C } else { 0 };
    }

    pub(crate) fn alu_cp(&mut self, val: u8) {
        let diff = i16::from(self.a) - i16::from(val);
        let res = diff as u8;
        let hf = (self.a & 0x0F) < (val & 0x0F);
        let vf = ((self.a ^ val) & (self.a ^ res) & 0x80) != 0;
        let cf = diff < 0;
        // On Z80 CP, undocumented X/Y flags come from the operand, not the result.
        let sz = (res & flag::S) | if res == 0 { flag::Z } else { 0 };
        let xy = val & (flag::Y | flag::X);
        self.f = sz
            | xy
            | flag::N
            | if hf { flag::H } else { 0 }
            | if vf { flag::PV } else { 0 }
            | if cf { flag::C } else { 0 };
    }

    pub(crate) fn alu_and(&mut self, val: u8) {
        self.a &= val;
        self.f = SZPXY[usize::from(self.a)] | flag::H;
    }

    pub(crate) fn alu_xor(&mut self, val: u8) {
        self.a ^= val;
        self.f = SZPXY[usize::from(self.a)];
    }

    pub(crate) fn alu_or(&mut self, val: u8) {
        self.a |= val;
        self.f = SZPXY[usize::from(self.a)];
    }

    pub(crate) fn exec_alu8(&mut self, op: u8, val: u8) {
        match op & 7 {
            0 => self.alu_add(val, false),
            1 => self.alu_add(val, true),
            2 => self.alu_sub(val, false),
            3 => self.alu_sub(val, true),
            4 => self.alu_and(val),
            5 => self.alu_xor(val),
            6 => self.alu_or(val),
            _ => self.alu_cp(val),
        }
    }

    pub(crate) fn alu_inc8(&mut self, val: u8) -> u8 {
        let res = val.wrapping_add(1);
        let keep_c = self.f & flag::C;
        self.f = SZXY[usize::from(res)]
            | if (val & 0x0F) == 0x0F { flag::H } else { 0 }
            | if val == 0x7F { flag::PV } else { 0 }
            | keep_c;
        res
    }

    pub(crate) fn alu_dec8(&mut self, val: u8) -> u8 {
        let res = val.wrapping_sub(1);
        let keep_c = self.f & flag::C;
        self.f = SZXY[usize::from(res)]
            | flag::N
            | if (val & 0x0F) == 0x00 { flag::H } else { 0 }
            | if val == 0x80 { flag::PV } else { 0 }
            | keep_c;
        res
    }

    pub(crate) fn alu_add16(&mut self, lhs: u16, rhs: u16) -> u16 {
        let sum = u32::from(lhs) + u32::from(rhs);
        let res = sum as u16;
        let keep = self.f & (flag::S | flag::Z | flag::PV);
        let xy = ((res >> 8) as u8) & (flag::Y | flag::X);
        let hf = ((lhs & 0x0FFF) + (rhs & 0x0FFF)) > 0x0FFF;
        let cf = sum > 0xFFFF;
        self.f = keep | xy | if hf { flag::H } else { 0 } | if cf { flag::C } else { 0 };
        res
    }

    pub(crate) fn alu_adc16(&mut self, rhs: u16) {
        let lhs = self.hl();
        let c = u32::from(self.get_flag(flag::C));
        let sum = u32::from(lhs) + u32::from(rhs) + c;
        let res = sum as u16;
        let hi = (res >> 8) as u8;
        let hf = (u32::from(lhs & 0x0FFF) + u32::from(rhs & 0x0FFF) + c) > 0x0FFF;
        let vf = ((lhs ^ res) & (rhs ^ res) & 0x8000) != 0;
        let cf = sum > 0xFFFF;
        self.set_hl(res);
        self.f = (hi & (flag::S | flag::Y | flag::X))
            | if res == 0 { flag::Z } else { 0 }
            | if hf { flag::H } else { 0 }
            | if vf { flag::PV } else { 0 }
            | if cf { flag::C } else { 0 };
    }

    pub(crate) fn alu_sbc16(&mut self, rhs: u16) {
        let lhs = self.hl();
        let c = i32::from(self.get_flag(flag::C));
        let diff = i32::from(lhs) - i32::from(rhs) - c;
        let res = diff as u16;
        let hi = (res >> 8) as u8;
        let hf = (i32::from(lhs & 0x0FFF) - i32::from(rhs & 0x0FFF) - c) < 0;
        let vf = ((lhs ^ rhs) & (lhs ^ res) & 0x8000) != 0;
        let cf = diff < 0;
        self.set_hl(res);
        self.f = (hi & (flag::S | flag::Y | flag::X))
            | flag::N
            | if res == 0 { flag::Z } else { 0 }
            | if hf { flag::H } else { 0 }
            | if vf { flag::PV } else { 0 }
            | if cf { flag::C } else { 0 };
    }

    pub(crate) fn alu_daa(&mut self) {
        let a = self.a;
        let c = self.get_flag(flag::C);
        let h = self.get_flag(flag::H);
        let n = self.get_flag(flag::N);
        let mut corr = 0u8;
        if h || (a & 0x0F) > 9 {
            corr |= 0x06;
        }
        let new_c = if c || a > 0x99 {
            corr |= 0x60;
            true
        } else {
            false
        };
        let res = if n {
            a.wrapping_sub(corr)
        } else {
            a.wrapping_add(corr)
        };
        let new_h = if n {
            h && (a & 0x0F) < 6
        } else {
            (a & 0x0F) > 9
        };
        self.a = res;
        self.f = SZPXY[usize::from(res)]
            | if new_h { flag::H } else { 0 }
            | if n { flag::N } else { 0 }
            | if new_c { flag::C } else { 0 };
    }

    pub(crate) fn jr_rel(&mut self, bus: &mut impl BusZ80) {
        let disp = self.fetch_u8(bus) as i8;
        self.pc = self.pc.wrapping_add(disp as i16 as u16);
    }
}
