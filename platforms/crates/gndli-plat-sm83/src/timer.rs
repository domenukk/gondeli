// SPDX-License-Identifier: MIT OR Apache-2.0
//! Game Boy / Game Boy Color divider and programmable timer (`DIV`/`TIMA`/`TMA`/`TAC`).

use alloc::vec::Vec;
use gndli_plat_sdk::PlatformError;

use crate::snap::SnapCursor;

/// Internal 16-bit divider counter and programmable timer.
///
/// Runs at the CPU T-cycle clock (4,194,304 Hz in single-speed, 8,388,608 Hz
/// in CGB double-speed). `TIMA` increments on falling edges of the selected
/// `div_counter` tap gated by `TAC` bit 2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Timer {
    div_counter: u16,
    tima: u8,
    tma: u8,
    tac: u8,
}

impl Timer {
    /// Creates a timer in its deterministic reset state.
    pub(crate) const fn new() -> Self {
        Self {
            div_counter: 0,
            tima: 0,
            tma: 0,
            tac: 0,
        }
    }

    /// Resets divider and timer registers to power-on state.
    pub(crate) fn reset(&mut self) {
        self.div_counter = 0;
        self.tima = 0;
        self.tma = 0;
        self.tac = 0;
    }

    /// Clears the internal divider counter (used on CGB speed switch).
    pub(crate) fn reset_div(&mut self) {
        self.div_counter = 0;
    }

    /// Reads `DIV` (`0xFF04`), the upper byte of the 16-bit counter.
    pub(crate) const fn read_div(&self) -> u8 {
        (self.div_counter >> 8) as u8
    }

    /// Reads `TIMA` (`0xFF05`).
    pub(crate) const fn read_tima(&self) -> u8 {
        self.tima
    }

    /// Reads `TMA` (`0xFF06`).
    pub(crate) const fn read_tma(&self) -> u8 {
        self.tma
    }

    /// Reads `TAC` (`0xFF07`) with unused upper 5 bits set to `1`.
    pub(crate) const fn read_tac(&self) -> u8 {
        0xF8 | (self.tac & 0x07)
    }

    /// Writes `DIV` (`0xFF04`), resetting the internal counter to zero.
    ///
    /// Returns `true` if a resulting falling edge caused `TIMA` to overflow.
    pub(crate) fn write_div(&mut self) -> bool {
        let prev = self.timer_signal();
        self.div_counter = 0;
        if prev && !self.timer_signal() {
            self.increment_tima()
        } else {
            false
        }
    }

    /// Writes `TIMA` (`0xFF05`).
    pub(crate) fn write_tima(&mut self, val: u8) {
        self.tima = val;
    }

    /// Writes `TMA` (`0xFF06`).
    pub(crate) fn write_tma(&mut self, val: u8) {
        self.tma = val;
    }

    /// Writes `TAC` (`0xFF07`).
    ///
    /// Returns `true` if changing the tap/enable caused a falling-edge overflow.
    pub(crate) fn write_tac(&mut self, val: u8) -> bool {
        let prev = self.timer_signal();
        self.tac = val & 0x07;
        if prev && !self.timer_signal() {
            self.increment_tima()
        } else {
            false
        }
    }

    /// Advances the timer by `cpu_tcycles` CPU T-cycles.
    ///
    /// Returns `true` if `TIMA` overflowed at least once during the interval.
    pub(crate) fn tick(&mut self, cpu_tcycles: u32) -> bool {
        if (self.tac & 0x04) == 0 {
            self.div_counter = self.div_counter.wrapping_add(cpu_tcycles as u16);
            return false;
        }
        let shift = self.tap_bit() + 1;
        let old_div = u32::from(self.div_counter);
        let new_div = old_div.wrapping_add(cpu_tcycles);
        self.div_counter = new_div as u16;
        let edges = (new_div >> shift) - (old_div >> shift);
        let mut overflowed = false;
        for _ in 0..edges {
            if self.increment_tima() {
                overflowed = true;
            }
        }
        overflowed
    }

    /// Appends timer state to `out`.
    pub(crate) fn write_snapshot(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.div_counter.to_le_bytes());
        out.push(self.tima);
        out.push(self.tma);
        out.push(self.tac);
    }

    /// Reads timer state from `cur`.
    pub(crate) fn read_snapshot(cur: &mut SnapCursor<'_>) -> Result<Self, PlatformError> {
        let div_counter = cur.read_u16()?;
        let tima = cur.read_u8()?;
        let tma = cur.read_u8()?;
        let tac = cur.read_u8()? & 0x07;
        Ok(Self {
            div_counter,
            tima,
            tma,
            tac,
        })
    }

    const fn tap_bit(&self) -> u32 {
        match self.tac & 0x03 {
            0 => 9, // 4,096 Hz (1,024 T-cycles)
            1 => 3, // 262,144 Hz (16 T-cycles)
            2 => 5, // 65,536 Hz (64 T-cycles)
            _ => 7, // 16,384 Hz (256 T-cycles)
        }
    }

    const fn timer_signal(&self) -> bool {
        if (self.tac & 0x04) == 0 {
            return false;
        }
        ((self.div_counter >> self.tap_bit()) & 1) != 0
    }

    fn increment_tima(&mut self) -> bool {
        if self.tima == 0xFF {
            self.tima = self.tma;
            true
        } else {
            self.tima += 1;
            false
        }
    }
}
