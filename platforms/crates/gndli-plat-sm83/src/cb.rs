// SPDX-License-Identifier: MIT OR Apache-2.0
//! Execution of all 256 `0xCB`-prefixed Sharp SM83 instructions.

use crate::bus::BusSm83;
use crate::cpu::{Sm83, flag};
use crate::tables::CB_CYCLE_TABLE;

impl Sm83 {
    pub(crate) fn exec_cb<B: BusSm83>(&mut self, bus: &mut B) -> u32 {
        let op = self.fetch_u8(bus);
        let reg = op & 0x07;
        let bit = (op >> 3) & 0x07;
        let group = op >> 6;
        let val = self.read_r8(bus, reg);

        match group {
            0 => {
                let res = match bit {
                    0 => {
                        // RLC
                        let c = (val & 0x80) != 0;
                        let r = val.rotate_left(1);
                        self.set_flags(r == 0, false, false, c);
                        r
                    }
                    1 => {
                        // RRC
                        let c = (val & 0x01) != 0;
                        let r = val.rotate_right(1);
                        self.set_flags(r == 0, false, false, c);
                        r
                    }
                    2 => {
                        // RL
                        let old_c = u8::from(self.get_flag(flag::C));
                        let c = (val & 0x80) != 0;
                        let r = (val << 1) | old_c;
                        self.set_flags(r == 0, false, false, c);
                        r
                    }
                    3 => {
                        // RR
                        let old_c = u8::from(self.get_flag(flag::C)) << 7;
                        let c = (val & 0x01) != 0;
                        let r = (val >> 1) | old_c;
                        self.set_flags(r == 0, false, false, c);
                        r
                    }
                    4 => {
                        // SLA
                        let c = (val & 0x80) != 0;
                        let r = val << 1;
                        self.set_flags(r == 0, false, false, c);
                        r
                    }
                    5 => {
                        // SRA
                        let c = (val & 0x01) != 0;
                        let r = (val >> 1) | (val & 0x80);
                        self.set_flags(r == 0, false, false, c);
                        r
                    }
                    6 => {
                        // SWAP
                        let r = val.rotate_left(4);
                        self.set_flags(r == 0, false, false, false);
                        r
                    }
                    _ => {
                        // SRL
                        let c = (val & 0x01) != 0;
                        let r = val >> 1;
                        self.set_flags(r == 0, false, false, c);
                        r
                    }
                };
                self.write_r8(bus, reg, res);
            }
            1 => {
                // BIT b, r (preserves C)
                let c = self.get_flag(flag::C);
                self.set_flags((val & (1 << bit)) == 0, false, true, c);
            }
            2 => {
                // RES b, r
                self.write_r8(bus, reg, val & !(1 << bit));
            }
            _ => {
                // SET b, r
                self.write_r8(bus, reg, val | (1 << bit));
            }
        }

        u32::from(CB_CYCLE_TABLE.base(op))
    }
}
