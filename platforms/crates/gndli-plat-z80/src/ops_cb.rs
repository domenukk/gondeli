// SPDX-License-Identifier: MIT OR Apache-2.0
//! `0xCB`-prefixed bit, rotate, and shift opcodes (shared with `DDCB`/`FDCB`).

use crate::bus::BusZ80;
use crate::cpu::{Z80, flag};
use crate::tables::SZPXY;

/// Outcome of a single `0xCB` operation on an 8-bit operand.
pub(crate) struct CbOutcome {
    pub(crate) value: u8,
    pub(crate) write_back: bool,
}

impl Z80 {
    pub(crate) fn exec_cb(&mut self, bus: &mut impl BusZ80) -> u32 {
        self.inc_r();
        let op = self.fetch_u8(bus);
        let r = op & 7;
        let val = self.read_r(bus, r);
        let outcome = self.apply_cb_op(op, val, val);
        if outcome.write_back {
            self.write_r(bus, r, outcome.value);
            if r == 6 { 15 } else { 8 }
        } else if r == 6 {
            12
        } else {
            8
        }
    }

    pub(crate) fn apply_cb_op(&mut self, op: u8, val: u8, bit_xy_src: u8) -> CbOutcome {
        let bit = (op >> 3) & 7;
        match op >> 6 {
            0 => {
                let res = match bit {
                    0 => self.rot_rlc(val),
                    1 => self.rot_rrc(val),
                    2 => self.rot_rl(val),
                    3 => self.rot_rr(val),
                    4 => self.shift_sla(val),
                    5 => self.shift_sra(val),
                    6 => self.shift_sll(val),
                    _ => self.shift_srl(val),
                };
                CbOutcome {
                    value: res,
                    write_back: true,
                }
            }
            1 => {
                self.test_bit(bit, val, bit_xy_src);
                CbOutcome {
                    value: val,
                    write_back: false,
                }
            }
            2 => CbOutcome {
                value: val & !(1u8 << bit),
                write_back: true,
            },
            _ => CbOutcome {
                value: val | (1u8 << bit),
                write_back: true,
            },
        }
    }

    fn rot_rlc(&mut self, val: u8) -> u8 {
        let c = val >> 7;
        let res = (val << 1) | c;
        self.f = SZPXY[usize::from(res)] | c;
        res
    }

    fn rot_rrc(&mut self, val: u8) -> u8 {
        let c = val & 1;
        let res = (val >> 1) | (c << 7);
        self.f = SZPXY[usize::from(res)] | c;
        res
    }

    fn rot_rl(&mut self, val: u8) -> u8 {
        let old_c = u8::from(self.get_flag(flag::C));
        let new_c = val >> 7;
        let res = (val << 1) | old_c;
        self.f = SZPXY[usize::from(res)] | new_c;
        res
    }

    fn rot_rr(&mut self, val: u8) -> u8 {
        let old_c = u8::from(self.get_flag(flag::C));
        let new_c = val & 1;
        let res = (val >> 1) | (old_c << 7);
        self.f = SZPXY[usize::from(res)] | new_c;
        res
    }

    fn shift_sla(&mut self, val: u8) -> u8 {
        let c = val >> 7;
        let res = val << 1;
        self.f = SZPXY[usize::from(res)] | c;
        res
    }

    fn shift_sra(&mut self, val: u8) -> u8 {
        let c = val & 1;
        let res = (val >> 1) | (val & 0x80);
        self.f = SZPXY[usize::from(res)] | c;
        res
    }

    /// Undocumented `SLL`/`SL1` (`CB 30..=37`): shifts left and sets bit 0 to `1`.
    fn shift_sll(&mut self, val: u8) -> u8 {
        let c = val >> 7;
        let res = (val << 1) | 1;
        self.f = SZPXY[usize::from(res)] | c;
        res
    }

    fn shift_srl(&mut self, val: u8) -> u8 {
        let c = val & 1;
        let res = val >> 1;
        self.f = SZPXY[usize::from(res)] | c;
        res
    }

    fn test_bit(&mut self, bit: u8, val: u8, xy_src: u8) {
        let masked = val & (1u8 << bit);
        let keep_c = self.f & flag::C;
        let z_pv = if masked == 0 { flag::Z | flag::PV } else { 0 };
        let s = if bit == 7 && masked != 0 { flag::S } else { 0 };
        self.f = s | z_pv | (xy_src & (flag::Y | flag::X)) | flag::H | keep_c;
    }
}
