// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unified 38-platform registry, ROM detection facade, and honest machine factory.
//!
//! [`create_machine`] constructs a runnable [`PlatformMachine`] for all 16
//! platforms whose maturity is [`PlatformMaturity::Full`] (and any future
//! [`PlatformMaturity::CoreOnly`] entries), returning
//! [`PlatformError::NotImplemented`] for all 22
//! [`PlatformMaturity::CatalogOnly`] entries.

#![forbid(unsafe_code)]
#![no_std]

extern crate alloc;

use alloc::boxed::Box;
use alloc::vec::Vec;
use gndli_plat_arm7::GbaMachine;
use gndli_plat_chip8::Chip8Machine;
use gndli_plat_loaders::{LoaderError, RomMetadata};
use gndli_plat_mos6502::{
    Atari2600Machine, Atari5200Machine, Atari7800Machine, FdsMachine, NesMachine,
};
use gndli_plat_sdk::{
    ALL_SPECS, PlatformError, PlatformId, PlatformMachine, PlatformMaturity, PlatformSpec,
};
use gndli_plat_sm83::GameBoyMachine;
use gndli_plat_z80::{
    ColecoVisionMachine, GameGearMachine, Msx1Machine, Msx2Machine, Sg1000Machine, SmsMachine,
};
use thiserror::Error;

/// Combined error returned by [`create_and_load`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RegistryError {
    /// ROM detection failed before a machine could be instantiated.
    #[error(transparent)]
    Loader(#[from] LoaderError),
    /// Machine instantiation or ROM loading failed.
    #[error(transparent)]
    Platform(#[from] PlatformError),
}

/// Returns the static hardware specifications for all 38 cataloged platforms.
#[must_use]
pub const fn all_specs() -> &'static [PlatformSpec] {
    &ALL_SPECS
}

/// Returns the static hardware specification for a specific platform.
#[must_use]
pub const fn spec_for(id: PlatformId) -> &'static PlatformSpec {
    id.spec()
}

/// Returns the ordered list of platforms backed by a runnable machine core
/// (`Full` or `CoreOnly`).
#[must_use]
pub fn implemented_platforms() -> Vec<PlatformId> {
    ALL_SPECS
        .iter()
        .filter(|spec| spec.maturity != PlatformMaturity::CatalogOnly)
        .map(|spec| spec.id)
        .collect()
}

/// Detects the platform and parses header metadata for a ROM byte slice.
pub fn detect_rom(rom: &[u8]) -> Result<RomMetadata, LoaderError> {
    gndli_plat_loaders::detect_rom(rom)
}

/// Instantiates a runnable machine for `id`, or returns
/// [`PlatformError::NotImplemented`] for `CatalogOnly` entries.
pub fn create_machine(id: PlatformId) -> Result<Box<dyn PlatformMachine>, PlatformError> {
    match id {
        PlatformId::Chip8 => Ok(Box::new(Chip8Machine::new_chip8())),
        PlatformId::SuperChip => Ok(Box::new(Chip8Machine::new_superchip())),
        PlatformId::Atari2600 => Ok(Box::new(Atari2600Machine::new())),
        PlatformId::Atari5200 => Ok(Box::new(Atari5200Machine::new())),
        PlatformId::Atari7800 => Ok(Box::new(Atari7800Machine::new())),
        PlatformId::ColecoVision => Ok(Box::new(ColecoVisionMachine::new())),
        PlatformId::Msx1 => Ok(Box::new(Msx1Machine::new())),
        PlatformId::Msx2 => Ok(Box::new(Msx2Machine::new())),
        PlatformId::Sg1000 => Ok(Box::new(Sg1000Machine::new())),
        PlatformId::Sms => Ok(Box::new(SmsMachine::new())),
        PlatformId::GameGear => Ok(Box::new(GameGearMachine::new())),
        PlatformId::Nes => Ok(Box::new(NesMachine::new())),
        PlatformId::Fds => Ok(Box::new(FdsMachine::new())),
        PlatformId::GameBoy => Ok(Box::new(GameBoyMachine::new())),
        PlatformId::GameBoyColor => Ok(Box::new(GameBoyMachine::new_cgb())),
        PlatformId::Gba => Ok(Box::new(GbaMachine::new())),
        other => Err(PlatformError::NotImplemented(other)),
    }
}

/// Detects the ROM format, constructs its machine, and loads the ROM image.
pub fn create_and_load(
    rom: &[u8],
) -> Result<(RomMetadata, Box<dyn PlatformMachine>), RegistryError> {
    let meta = detect_rom(rom)?;
    let mut machine = create_machine(meta.platform)?;
    machine.load_rom(rom)?;
    Ok((meta, machine))
}

#[cfg(test)]
mod tests;
