// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room Zilog Z80A CPU core and Z80-family platform emulators.
//!
//! Provides a standalone [`Z80`] CPU core with exact base T-cycle timings
//! ([`BASE_CYCLE_TABLE`]), all documented base/`CB`/`ED`/`DD`/`FD`/`DDCB`/`FDCB`
//! opcodes, `NMI`/`IRQ` (IM 0/1/2), and deterministic `encode_state`/`decode_state`,
//! together with six clean-room `Full` retro platforms:
//! - [`Sg1000Machine`] (Sega SG-1000, `256x192`, 48 kHz)
//! - [`SmsMachine`] (Sega Master System, `256x192`, 48 kHz)
//! - [`GameGearMachine`] (Sega Game Gear, `160x144`, 48 kHz)
//! - [`ColecoVisionMachine`] (ColecoVision, `256x192`, 48 kHz)
//! - [`Msx1Machine`] (MSX1, `256x192`, 48 kHz)
//! - [`Msx2Machine`] (MSX2, `512x212`, V9938, 48 kHz)
//!
//! Strictly `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, deterministic,
//! and `wasm32-unknown-unknown`-clean, with zero copyrighted ROMs or BIOSes.

#![forbid(unsafe_code)]
#![no_std]

extern crate alloc;

mod bus;
mod codec;
mod coleco;
mod cpu;
mod msx;
mod msx2;
mod ops;
mod ops_cb;
mod ops_ed;
mod ops_ixiy;
mod psg;
mod sega;
mod tables;
mod v9938;
mod vdp;

pub use bus::{BusZ80, FlatBus};
pub use coleco::ColecoVisionMachine;
pub use cpu::{Z80, flag};
pub use msx::Msx1Machine;
pub use msx2::{MSX2_SNAPSHOT_MAGIC, Msx2Machine};
pub use sega::{GameGearMachine, Sg1000Machine, SmsMachine};
pub use tables::BASE_CYCLE_TABLE;

#[cfg(test)]
mod msx2_tests;
#[cfg(test)]
mod tests;
