// SPDX-License-Identifier: MIT OR Apache-2.0
//! 32-bit little-endian memory bus abstraction for the ARM7TDMI CPU core.

use alloc::vec;
use alloc::vec::Vec;

use crate::cpu::Arm7;

/// Default RAM capacity of [`FlatBus`] (64 KiB).
const DEFAULT_FLAT_BUS_SIZE: usize = 65_536;

/// 32-bit address-space bus attached to an [`Arm7`] core.
///
/// Halfword and word accesses are expected to mask `addr` down to 2-byte and
/// 4-byte alignment respectively; the CPU performs ARM7TDMI misaligned load
/// rotations on top of the aligned reads.
pub trait BusArm7 {
    /// Reads a single byte from `addr`.
    fn read8(&mut self, addr: u32) -> u8;

    /// Reads an aligned little-endian 16-bit halfword from `addr & !1`.
    fn read16(&mut self, addr: u32) -> u16;

    /// Reads an aligned little-endian 32-bit word from `addr & !3`.
    fn read32(&mut self, addr: u32) -> u32;

    /// Writes a single byte `val` to `addr`.
    fn write8(&mut self, addr: u32, val: u8);

    /// Writes an aligned little-endian 16-bit halfword `val` to `addr & !1`.
    fn write16(&mut self, addr: u32, val: u16);

    /// Writes an aligned little-endian 32-bit word `val` to `addr & !3`.
    fn write32(&mut self, addr: u32, val: u32);

    /// Optional high-level emulation hook for `SWI` instructions.
    ///
    /// Returns `true` if the bus handled the software interrupt directly (so
    /// execution continues past the `SWI`), or `false` to vector to the
    /// standard ARM7TDMI `SWI` exception entry at `0x0000_0008`.
    fn swi(&mut self, _comment: u8, _cpu: &mut Arm7) -> bool {
        false
    }
}

/// Simple flat RAM bus intended for standalone ARM7TDMI CPU tests.
///
/// Reads beyond the backing buffer return `0`; out-of-bounds writes are ignored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlatBus {
    ram: Vec<u8>,
}

impl Default for FlatBus {
    fn default() -> Self {
        Self::new()
    }
}

impl FlatBus {
    /// Creates a zero-initialized 64 KiB flat RAM bus.
    #[must_use]
    pub fn new() -> Self {
        Self::with_size(DEFAULT_FLAT_BUS_SIZE)
    }

    /// Creates a zero-initialized flat RAM bus with `size` bytes.
    #[must_use]
    pub fn with_size(size: usize) -> Self {
        Self {
            ram: vec![0u8; size],
        }
    }

    /// Copies `bytes` into RAM starting at `start`, ignoring bytes past the end.
    pub fn load(&mut self, start: u32, bytes: &[u8]) {
        let base = start as usize;
        for (idx, &b) in bytes.iter().enumerate() {
            if let Some(slot) = base.checked_add(idx).and_then(|pos| self.ram.get_mut(pos)) {
                *slot = b;
            }
        }
    }

    /// Writes a little-endian 16-bit halfword at `addr & !1`.
    pub fn load_u16(&mut self, addr: u32, val: u16) {
        self.write16(addr, val);
    }

    /// Writes a little-endian 32-bit word at `addr & !3`.
    pub fn load_u32(&mut self, addr: u32, val: u32) {
        self.write32(addr, val);
    }

    /// Reads a byte without requiring `&mut self`.
    #[must_use]
    pub fn peek(&self, addr: u32) -> u8 {
        self.ram.get(addr as usize).copied().unwrap_or(0)
    }

    /// Reads a little-endian 16-bit halfword without requiring `&mut self`.
    #[must_use]
    pub fn peek16(&self, addr: u32) -> u16 {
        let aligned = addr & !1;
        u16::from_le_bytes([self.peek(aligned), self.peek(aligned.wrapping_add(1))])
    }

    /// Reads a little-endian 32-bit word without requiring `&mut self`.
    #[must_use]
    pub fn peek32(&self, addr: u32) -> u32 {
        let aligned = addr & !3;
        u32::from_le_bytes([
            self.peek(aligned),
            self.peek(aligned.wrapping_add(1)),
            self.peek(aligned.wrapping_add(2)),
            self.peek(aligned.wrapping_add(3)),
        ])
    }
}

impl BusArm7 for FlatBus {
    fn read8(&mut self, addr: u32) -> u8 {
        self.peek(addr)
    }

    fn read16(&mut self, addr: u32) -> u16 {
        self.peek16(addr)
    }

    fn read32(&mut self, addr: u32) -> u32 {
        self.peek32(addr)
    }

    fn write8(&mut self, addr: u32, val: u8) {
        if let Some(slot) = self.ram.get_mut(addr as usize) {
            *slot = val;
        }
    }

    fn write16(&mut self, addr: u32, val: u16) {
        let aligned = addr & !1;
        let bytes = val.to_le_bytes();
        self.write8(aligned, bytes[0]);
        self.write8(aligned.wrapping_add(1), bytes[1]);
    }

    fn write32(&mut self, addr: u32, val: u32) {
        let aligned = addr & !3;
        let bytes = val.to_le_bytes();
        self.write8(aligned, bytes[0]);
        self.write8(aligned.wrapping_add(1), bytes[1]);
        self.write8(aligned.wrapping_add(2), bytes[2]);
        self.write8(aligned.wrapping_add(3), bytes[3]);
    }
}
