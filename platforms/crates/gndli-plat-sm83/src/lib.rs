// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room Sharp SM83 CPU core and full Game Boy (DMG) / Game Boy Color (CGB)
//! machine implementation.
//!
//! Implements all 245 documented base opcodes (rejecting the 11 illegal opcode
//! holes) and all 256 `0xCB`-prefixed opcodes, accurate `Z/N/H/C` flags (with
//! lower nibble of `F` masked to zero), `DAA`, `HALT`, `STOP`, `IME`/`EI`/`DI`
//! (including the 1-instruction `EI` enable delay), exact T-cycle timings, plus
//! MBC0/1/3/5 cartridges (with MBC3 RTC), PPU (160x144 RGBA8888, BG/Window/OBJ,
//! CGB VRAM banking and BGR555 palettes), 4-channel APU (48 kHz mono `i16`
//! PCM), timer/divider, OAM DMA, CGB GDMA/HDMA, WRAM banking (`SVBK`),
//! double-speed mode (`KEY1`), joypad IRQ, serial capture, and deterministic
//! `snapshot`/`restore`.

#![forbid(unsafe_code)]
#![no_std]

extern crate alloc;

mod apu;
mod bus;
mod cb;
mod cpu;
mod dmg;
mod mbc;
mod ppu;
mod snap;
mod tables;
mod timer;

pub use bus::{BusSm83, FlatBus};
pub use cpu::{Sm83, flag, irq};
pub use dmg::{DMG_SNAPSHOT_MAGIC, DmgCoreMachine, GameBoyMachine};
pub use tables::{BASE_CYCLE_TABLE, CB_CYCLE_TABLE};

#[cfg(test)]
mod tests;
