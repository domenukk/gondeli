// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room full CHIP-8 and SUPER-CHIP 1.1 deterministic emulator.
//!
//! Supports all 35 standard CHIP-8 opcodes plus all 10 SUPER-CHIP 1.1 extended
//! opcodes (`00CN`, `00FB`, `00FC`, `00FD`, `00FE`, `00FF`, `DXY0`, `FX30`,
//! `FX75`, `FX85`), 64x32 and 128x64 display modes, `VF` collision flags,
//! 60 Hz delay/sound timers with 48 kHz square-wave beep synthesis, 16-key
//! hexadecimal keypad, deterministic xorshift32 RNG, and exact binary
//! `snapshot`/`restore`.

#![forbid(unsafe_code)]
#![no_std]

extern crate alloc;

mod font;
mod machine;

pub use font::{BIG_FONT_BASE, FONT_BASE};
pub use machine::{
    CYCLE_TABLE, Chip8Machine, Chip8Quirks, MAX_ROM_SIZE, PROGRAM_BASE, RAM_SIZE, SNAPSHOT_MAGIC,
};

#[cfg(test)]
mod tests;
