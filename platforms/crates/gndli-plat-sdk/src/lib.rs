// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room SDK for Gondeli's decoupled `platforms/` sub-workspace.
//!
//! Defines the strongly typed 38-entry [`PlatformId`] catalog, honest
//! [`PlatformMaturity`] classification, [`PlatformSpec`] hardware metadata,
//! the [`PlatformMachine`] execution trait, [`CycleTable`] timing tables,
//! [`ButtonMask`] input bitflags, and bounded [`GdfbFrame`] / [`GdauFrame`]
//! binary wire encoders/decoders.
//!
//! Strictly `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, deterministic,
//! and `wasm32-unknown-unknown` clean.

#![forbid(unsafe_code)]
#![no_std]

extern crate alloc;

pub mod frame;
pub mod machine;
pub mod platform;

pub use frame::{
    GDAU_HEADER_LEN, GDAU_MAGIC, GDFB_HEADER_LEN, GDFB_MAGIC, GDIN_FRAME_LEN, GDIN_MAGIC,
    GdauFrame, GdfbFrame, GdinFrame, MAX_GDAU_CHANNELS, MAX_GDAU_RATE, MAX_GDAU_SAMPLES,
    MAX_GDFB_DIM, MAX_GDFB_RGBA_BYTES,
};
pub use machine::{ButtonMask, CycleTable, PlatformError, PlatformMachine};
pub use platform::{ALL_SPECS, PlatformId, PlatformMaturity, PlatformSpec};

#[cfg(test)]
mod tests;
