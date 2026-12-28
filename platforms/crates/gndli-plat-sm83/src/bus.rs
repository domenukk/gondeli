// SPDX-License-Identifier: MIT OR Apache-2.0
//! Memory bus abstraction for the Sharp SM83 CPU core.

use alloc::vec;
use alloc::vec::Vec;

/// 16-bit address-space bus attached to a [`crate::Sm83`] core.
pub trait BusSm83 {
    /// Reads a single byte from `addr`.
    fn read(&mut self, addr: u16) -> u8;

    /// Writes a single byte `val` to `addr`.
    fn write(&mut self, addr: u16, val: u8);
}

/// Simple flat 64 KiB RAM bus useful for standalone CPU tests.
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
    /// Creates a zero-initialized 64 KiB RAM bus.
    #[must_use]
    pub fn new() -> Self {
        Self {
            ram: vec![0u8; 65_536],
        }
    }

    /// Loads `bytes` starting at `start` (wrapping at 64 KiB).
    pub fn load(&mut self, start: u16, bytes: &[u8]) {
        for (i, &b) in bytes.iter().enumerate() {
            self.ram[start.wrapping_add(i as u16) as usize] = b;
        }
    }

    /// Reads a byte without requiring `&mut self`.
    #[must_use]
    pub fn peek(&self, addr: u16) -> u8 {
        self.ram[addr as usize]
    }
}

impl BusSm83 for FlatBus {
    fn read(&mut self, addr: u16) -> u8 {
        self.ram[addr as usize]
    }

    fn write(&mut self, addr: u16, val: u8) {
        self.ram[addr as usize] = val;
    }
}
