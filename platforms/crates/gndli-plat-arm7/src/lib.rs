// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room ARM7TDMI (ARMv4T) CPU core and Game Boy Advance emulator.
//!
//! Provides a standalone [`Arm7`] core (full ARM32 and Thumb16 instruction sets,
//! banked exception registers, and deterministic state serialization) paired
//! with [`GbaMachine`], a `Full` clean-room Game Boy Advance implementation
//! featuring the 240x160 PPU (Modes 0/3/4/5 and OBJ sprites), DMA 0-3, Timers
//! 0-3, PSG + Direct Sound FIFO A/B audio at 32,768 Hz, active-low keypad
//! input, and zero-BIOS HLE IRQ/SWI handling.

#![forbid(unsafe_code)]
#![no_std]

extern crate alloc;

mod apu;
mod arm;
mod bus;
mod cpu;
mod gba;
mod io;
mod ppu;
mod state;
mod thumb;

pub use bus::{BusArm7, FlatBus};
pub use cpu::{Arm7, cpsr};
pub use gba::{GBA_SNAPSHOT_MAGIC, GbaMachine};

#[cfg(test)]
mod snap_tests;
#[cfg(test)]
mod tests;
