// SPDX-License-Identifier: MIT OR Apache-2.0
//! Memory and I/O bus abstraction for the Zilog Z80A CPU core.

use alloc::vec;
use alloc::vec::Vec;

/// 16-bit memory and 16-bit I/O address-space bus attached to a [`crate::Z80`] core.
pub trait BusZ80 {
    /// Reads a single byte from memory address `addr`.
    fn read_mem(&mut self, addr: u16) -> u8;

    /// Writes a single byte `val` to memory address `addr`.
    fn write_mem(&mut self, addr: u16, val: u8);

    /// Reads a single byte from I/O `port` (full 16-bit address bus).
    fn read_io(&mut self, port: u16) -> u8;

    /// Writes a single byte `val` to I/O `port` (full 16-bit address bus).
    fn write_io(&mut self, port: u16, val: u8);
}

/// Simple flat 64 KiB RAM and 64 KiB I/O port bus for standalone CPU tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlatBus {
    ram: Vec<u8>,
    io: Vec<u8>,
}

impl Default for FlatBus {
    fn default() -> Self {
        Self::new()
    }
}

impl FlatBus {
    /// Creates a zero-initialized 64 KiB RAM and 64 KiB I/O port bus.
    #[must_use]
    pub fn new() -> Self {
        Self {
            ram: vec![0u8; 65_536],
            io: vec![0u8; 65_536],
        }
    }

    /// Loads `bytes` into RAM starting at `start` (wrapping at 64 KiB).
    pub fn load(&mut self, start: u16, bytes: &[u8]) {
        for (i, &b) in bytes.iter().enumerate() {
            self.ram[start.wrapping_add(i as u16) as usize] = b;
        }
    }

    /// Reads a byte from RAM without requiring `&mut self`.
    #[must_use]
    pub fn peek(&self, addr: u16) -> u8 {
        self.ram[usize::from(addr)]
    }

    /// Writes a byte directly to RAM.
    pub fn poke(&mut self, addr: u16, val: u8) {
        self.ram[usize::from(addr)] = val;
    }

    /// Reads a byte from the flat I/O port space without requiring `&mut self`.
    #[must_use]
    pub fn peek_io(&self, port: u16) -> u8 {
        self.io[usize::from(port)]
    }

    /// Writes a byte directly to the flat I/O port space.
    pub fn poke_io(&mut self, port: u16, val: u8) {
        self.io[usize::from(port)] = val;
    }
}

impl BusZ80 for FlatBus {
    fn read_mem(&mut self, addr: u16) -> u8 {
        self.ram[usize::from(addr)]
    }

    fn write_mem(&mut self, addr: u16, val: u8) {
        self.ram[usize::from(addr)] = val;
    }

    fn read_io(&mut self, port: u16) -> u8 {
        self.io[usize::from(port)]
    }

    fn write_io(&mut self, port: u16, val: u8) {
        self.io[usize::from(port)] = val;
    }
}
