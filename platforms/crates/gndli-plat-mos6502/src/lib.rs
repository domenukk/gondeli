// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room MOS 6502 CPU core (all 151 documented opcodes) and full 6502-family
//! console emulators: NES (`NesMachine`), Famicom Disk System (`FdsMachine`),
//! Atari 2600 (`Atari2600Machine`), Atari 5200 (`Atari5200Machine`), and
//! Atari 7800 (`Atari7800Machine`).
//!
//! Strictly `#![forbid(unsafe_code)]`, `#![no_std]` + `alloc`, deterministic,
//! and `wasm32-unknown-unknown`-clean, with zero copyrighted ROMs or BIOSes.

#![forbid(unsafe_code)]
#![no_std]

extern crate alloc;

mod atari2600;
mod atari5200;
mod atari5200_chips;
mod atari7800;
mod atari_shared;
mod bus;
mod cpu;
mod fds;
mod nes;
mod nes_apu;
mod nes_mapper;
mod nes_ppu;
mod opcodes;

pub use atari2600::{ATARI2600_SNAPSHOT_MAGIC, Atari2600Machine};
pub use atari5200::{ATARI5200_SNAPSHOT_MAGIC, Atari5200Machine};
pub use atari7800::{ATARI7800_SNAPSHOT_MAGIC, Atari7800Machine};
pub use bus::{Bus6502, FlatBus};
pub use cpu::{Mos6502, flag};
pub use fds::{FDS_SNAPSHOT_MAGIC, FdsMachine};
pub use nes::{NES_SNAPSHOT_MAGIC, NesMachine, NesNromMachine};
pub use nes_mapper::Mirroring;
pub use opcodes::CYCLE_TABLE;

#[cfg(test)]
mod atari5200_tests;
#[cfg(test)]
mod machine_tests;
#[cfg(test)]
mod tests;
