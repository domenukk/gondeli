// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room bounds-checked ROM header detection and metadata parsing.
//!
//! No copyrighted ROM images, BIOS dumps, or proprietary bitmap logos are
//! embedded anywhere in this crate; Game Boy, GBA, and NDS logo checks verify
//! structural presence and/or CRC-16 digests against the ROM's own header.

#![forbid(unsafe_code)]
#![no_std]

extern crate alloc;

pub mod nintendo;
pub mod retro;
pub mod types;

pub use nintendo::{
    crc16_modbus, gb_header_checksum, gba_header_checksum, normalize_n64_to_z64, parse_fds,
    parse_gb, parse_gba, parse_ines, parse_n64, parse_nds, parse_snes,
};
pub use retro::{
    parse_atari5200_car, parse_atari7800, parse_chip8_fallback, parse_coleco, parse_genesis,
    parse_lynx, parse_msx, parse_sms_gg,
};
pub use types::{
    Atari5200Info, Atari7800Info, ColecoInfo, DetectionConfidence, FdsInfo, GbInfo, GbaInfo,
    GenesisInfo, InesInfo, LoaderError, LynxInfo, MsxInfo, N64Endian, N64Info, NdsInfo, RomDetail,
    RomMetadata, SmsInfo, SnesInfo, SnesMapping,
};

/// Maximum ROM size accepted for allocation helpers such as N64 byte-swapping (128 MiB).
pub const MAX_SWAP_ROM_BYTES: usize = 128 * 1024 * 1024;

/// Detects the most likely platform and parses header metadata from a ROM slice.
///
/// Strong multi-byte magics and CRC/checksum-verified formats are checked first,
/// followed by scored headers (SNES), weaker 2-byte headers (MSX, ColecoVision),
/// and finally the CHIP-8 / SUPER-CHIP size-bounded fallback.
pub fn detect_rom(rom: &[u8]) -> Result<RomMetadata, LoaderError> {
    if rom.is_empty() {
        return Err(LoaderError::EmptyRom);
    }

    type ParserFn = fn(&[u8]) -> Result<RomMetadata, LoaderError>;
    let parsers: [ParserFn; 12] = [
        parse_ines,
        parse_fds,
        parse_n64,
        parse_atari5200_car,
        parse_atari7800,
        parse_lynx,
        parse_genesis,
        parse_sms_gg,
        parse_nds,
        parse_gba,
        parse_gb,
        parse_snes,
    ];
    for parser in parsers {
        if let Ok(meta) = parser(rom) {
            return Ok(meta);
        }
    }
    if let Some(meta) = retro::detect_msx_strict(rom) {
        return Ok(meta);
    }
    if let Some(meta) = retro::detect_coleco_strict(rom) {
        return Ok(meta);
    }
    if let Ok(meta) = parse_chip8_fallback(rom) {
        return Ok(meta);
    }

    Err(LoaderError::UnknownFormat)
}

pub(crate) fn clean_ascii(bytes: &[u8]) -> alloc::string::String {
    let mut end = bytes.len();
    for (idx, &b) in bytes.iter().enumerate() {
        if b == 0 {
            end = idx;
            break;
        }
    }
    let trimmed = &bytes[..end];
    let mut out = alloc::string::String::with_capacity(trimmed.len());
    for &b in trimmed {
        if (0x20..=0x7E).contains(&b) {
            out.push(b as char);
        } else {
            out.push(' ');
        }
    }
    alloc::string::String::from(out.trim())
}

#[cfg(test)]
mod tests;
