// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounds-checked Sega, Atari, ColecoVision, MSX, and CHIP-8 ROM header parsers.

use alloc::string::String;
use gndli_plat_sdk::PlatformId;

use crate::clean_ascii;
use crate::types::{
    Atari5200Info, Atari7800Info, ColecoInfo, DetectionConfidence, GenesisInfo, LoaderError,
    LynxInfo, MsxInfo, RomDetail, RomMetadata, SmsInfo,
};

/// Maximum payload size accepted by the standard CHIP-8 / SUPER-CHIP 4 KiB memory map.
pub const MAX_CHIP8_ROM_BYTES: usize = 4096 - 0x200;

/// Parses a Sega Genesis / Mega Drive / 32X cartridge header (`SEGA` at `0x100`).
pub fn parse_genesis(rom: &[u8]) -> Result<RomMetadata, LoaderError> {
    if rom.len() < 0x200 {
        return Err(LoaderError::Truncated {
            expected: 0x200,
            actual: rom.len(),
        });
    }
    let sys_raw = &rom[0x100..0x110];
    if !sys_raw.starts_with(b"SEGA") {
        return Err(LoaderError::InvalidMagic { format: "Genesis" });
    }
    let system_name = clean_ascii(sys_raw);
    let is_32x = system_name.contains("32X");
    let domestic_title = clean_ascii(&rom[0x120..0x150]);
    let overseas_title = clean_ascii(&rom[0x150..0x180]);
    let serial = clean_ascii(&rom[0x180..0x18E]);
    let checksum = u16::from_be_bytes([rom[0x18E], rom[0x18F]]);
    let region = clean_ascii(&rom[0x1F0..0x1F3]);
    let title = if !overseas_title.is_empty() {
        Some(overseas_title.clone())
    } else if !domestic_title.is_empty() {
        Some(domestic_title.clone())
    } else {
        None
    };

    Ok(RomMetadata {
        platform: if is_32x {
            PlatformId::Sega32x
        } else {
            PlatformId::Genesis
        },
        format_name: String::from(if is_32x { "Sega-32X" } else { "Genesis/MD" }),
        title,
        size_bytes: rom.len(),
        confidence: DetectionConfidence::Header,
        checksum_valid: None,
        detail: RomDetail::Genesis(GenesisInfo {
            system_name,
            domestic_title,
            overseas_title,
            serial,
            checksum,
            region,
        }),
    })
}

/// Parses a Sega Master System or Game Gear `TMR SEGA` header at `0x7FF0`/`0x3FF0`/`0x1FF0`.
pub fn parse_sms_gg(rom: &[u8]) -> Result<RomMetadata, LoaderError> {
    if rom.len() < 0x2000 {
        return Err(LoaderError::Truncated {
            expected: 0x2000,
            actual: rom.len(),
        });
    }
    let offsets = [0x7FF0usize, 0x3FF0usize, 0x1FF0usize];
    let mut found = None;
    for off in offsets {
        if off + 16 <= rom.len() && &rom[off..off + 8] == b"TMR SEGA" {
            found = Some(off);
            break;
        }
    }
    let header_offset = found.ok_or(LoaderError::InvalidMagic { format: "SMS/GG" })?;
    let hdr = &rom[header_offset..header_offset + 16];
    let checksum = u16::from_le_bytes([hdr[0x0A], hdr[0x0B]]);
    let version = hdr[0x0E] & 0x0F;
    let region_code = hdr[0x0F] >> 4;
    let size_code = hdr[0x0F] & 0x0F;
    let is_gg = matches!(region_code, 5..=7);
    Ok(RomMetadata {
        platform: if is_gg {
            PlatformId::GameGear
        } else {
            PlatformId::Sms
        },
        format_name: String::from(if is_gg { "GameGear" } else { "SMS" }),
        title: None,
        size_bytes: rom.len(),
        confidence: DetectionConfidence::Header,
        checksum_valid: None,
        detail: RomDetail::Sms(SmsInfo {
            header_offset,
            checksum,
            region_code,
            size_code,
            version,
        }),
    })
}

/// Parses an Atari 5200 `.car` 16-byte `CART` header (`CART` + type + checksum).
///
/// Accepts standard Atari 5200 cartridge types: `4` (32 KiB), `6` (two-chip 16 KiB),
/// `16` (one-chip 16 KiB), `19` (8 KiB), and `20` (4 KiB).
pub fn parse_atari5200_car(rom: &[u8]) -> Result<RomMetadata, LoaderError> {
    if rom.len() < 16 {
        return Err(LoaderError::Truncated {
            expected: 16,
            actual: rom.len(),
        });
    }
    if &rom[0..4] != b"CART" {
        return Err(LoaderError::InvalidMagic {
            format: "Atari5200-CAR",
        });
    }
    let cart_type = u32::from_be_bytes([rom[4], rom[5], rom[6], rom[7]]);
    let expected_len: usize = match cart_type {
        4 => 32_768,
        6 | 16 => 16_384,
        19 => 8_192,
        20 => 4_096,
        _ => {
            return Err(LoaderError::InvalidHeader {
                format: "Atari5200-CAR",
                reason: "cartridge type is not a standard Atari 5200 layout",
            });
        }
    };
    let two_chip_16k = cart_type == 6;
    let payload = &rom[16..];
    if payload.len() != expected_len {
        return Err(LoaderError::InvalidHeader {
            format: "Atari5200-CAR",
            reason: "payload length does not match cartridge type",
        });
    }
    let checksum = u32::from_be_bytes([rom[8], rom[9], rom[10], rom[11]]);
    let computed = payload
        .iter()
        .fold(0u32, |acc, &b| acc.wrapping_add(u32::from(b)));
    Ok(RomMetadata {
        platform: PlatformId::Atari5200,
        format_name: String::from("Atari5200-CAR"),
        title: None,
        size_bytes: rom.len(),
        confidence: DetectionConfidence::Header,
        checksum_valid: Some(checksum == computed),
        detail: RomDetail::Atari5200(Atari5200Info {
            cart_type,
            checksum,
            rom_size: payload.len(),
            two_chip_16k,
        }),
    })
}

/// Parses an Atari 7800 (`.a78`) 128-byte header.
pub fn parse_atari7800(rom: &[u8]) -> Result<RomMetadata, LoaderError> {
    if rom.len() < 128 {
        return Err(LoaderError::Truncated {
            expected: 128,
            actual: rom.len(),
        });
    }
    if &rom[1..10] != b"ATARI7800" {
        return Err(LoaderError::InvalidMagic {
            format: "Atari7800",
        });
    }
    let version = rom[0];
    let title_str = clean_ascii(&rom[17..49]);
    let title = if title_str.is_empty() {
        None
    } else {
        Some(title_str)
    };
    let rom_size = u32::from_be_bytes([rom[49], rom[50], rom[51], rom[52]]);
    let cart_type = u16::from_be_bytes([rom[53], rom[54]]);
    let tv_type = rom[57];
    let footer_valid = &rom[100..128] == b"ACTUAL CART DATA STARTS HERE";

    Ok(RomMetadata {
        platform: PlatformId::Atari7800,
        format_name: String::from("A78"),
        title,
        size_bytes: rom.len(),
        confidence: DetectionConfidence::Header,
        checksum_valid: None,
        detail: RomDetail::Atari7800(Atari7800Info {
            version,
            rom_size,
            cart_type,
            tv_type,
            footer_valid,
        }),
    })
}

/// Parses an Atari Lynx (`.lnx`) 64-byte header (`LYNX`).
pub fn parse_lynx(rom: &[u8]) -> Result<RomMetadata, LoaderError> {
    if rom.len() < 64 {
        return Err(LoaderError::Truncated {
            expected: 64,
            actual: rom.len(),
        });
    }
    if &rom[0..4] != b"LYNX" {
        return Err(LoaderError::InvalidMagic { format: "Lynx" });
    }
    let bank0_page_size = u16::from_le_bytes([rom[4], rom[5]]);
    let bank1_page_size = u16::from_le_bytes([rom[6], rom[7]]);
    let version = u16::from_le_bytes([rom[8], rom[9]]);
    let title_str = clean_ascii(&rom[10..42]);
    let title = if title_str.is_empty() {
        None
    } else {
        Some(title_str)
    };
    let manufacturer = clean_ascii(&rom[42..58]);
    let rotation = rom[58];

    Ok(RomMetadata {
        platform: PlatformId::AtariLynx,
        format_name: String::from("LYNX"),
        title,
        size_bytes: rom.len(),
        confidence: DetectionConfidence::Header,
        checksum_valid: None,
        detail: RomDetail::Lynx(LynxInfo {
            bank0_page_size,
            bank1_page_size,
            version,
            manufacturer,
            rotation,
        }),
    })
}

/// Parses a ColecoVision cartridge header (`0xAA 0x55` or `0x55 0xAA`).
pub fn parse_coleco(rom: &[u8]) -> Result<RomMetadata, LoaderError> {
    if rom.len() < 12 {
        return Err(LoaderError::Truncated {
            expected: 12,
            actual: rom.len(),
        });
    }
    let skip_title_screen = match [rom[0], rom[1]] {
        [0xAA, 0x55] => false,
        [0x55, 0xAA] => true,
        _ => {
            return Err(LoaderError::InvalidMagic {
                format: "ColecoVision",
            });
        }
    };
    let start_addr = u16::from_le_bytes([rom[10], rom[11]]);
    if start_addr < 0x8000 {
        return Err(LoaderError::InvalidHeader {
            format: "ColecoVision",
            reason: "start address must reside in cartridge space (>= 0x8000)",
        });
    }
    let title = if !skip_title_screen && rom.len() > 0x24 {
        let end = rom.len().min(0x24 + 48);
        let raw = clean_ascii(&rom[0x24..end]);
        if raw.is_empty() { None } else { Some(raw) }
    } else {
        None
    };
    Ok(RomMetadata {
        platform: PlatformId::ColecoVision,
        format_name: String::from("ColecoVision"),
        title,
        size_bytes: rom.len(),
        confidence: DetectionConfidence::Header,
        checksum_valid: None,
        detail: RomDetail::Coleco(ColecoInfo {
            skip_title_screen,
            start_addr,
        }),
    })
}

pub(crate) fn detect_coleco_strict(rom: &[u8]) -> Option<RomMetadata> {
    let Ok(meta) = parse_coleco(rom) else {
        return None;
    };
    match &meta.detail {
        RomDetail::Coleco(info) if !info.skip_title_screen => {
            let has_slash = meta.title.as_deref().is_some_and(|t| t.contains('/'));
            if rom.len() >= 0x28 && has_slash {
                Some(meta)
            } else {
                None
            }
        }
        RomDetail::Coleco(_) => {
            if rom.len() >= 0x1000 && rom.len() <= 512 * 1024 {
                Some(meta)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Parses an MSX cartridge ROM header (`AB` followed by vectors and 6 zero bytes).
pub fn parse_msx(rom: &[u8]) -> Result<RomMetadata, LoaderError> {
    if rom.len() < 16 {
        return Err(LoaderError::Truncated {
            expected: 16,
            actual: rom.len(),
        });
    }
    if &rom[0..2] != b"AB" {
        return Err(LoaderError::InvalidMagic { format: "MSX" });
    }
    if rom[10..16] != [0; 6] {
        return Err(LoaderError::InvalidHeader {
            format: "MSX",
            reason: "reserved bytes 10..16 must be zero",
        });
    }
    let init_addr = u16::from_le_bytes([rom[2], rom[3]]);
    let statement_addr = u16::from_le_bytes([rom[4], rom[5]]);
    let device_addr = u16::from_le_bytes([rom[6], rom[7]]);
    let text_addr = u16::from_le_bytes([rom[8], rom[9]]);
    if init_addr == 0 && statement_addr == 0 && device_addr == 0 && text_addr == 0 {
        return Err(LoaderError::InvalidHeader {
            format: "MSX",
            reason: "at least one entry vector must be non-zero",
        });
    }
    Ok(RomMetadata {
        platform: PlatformId::Msx1,
        format_name: String::from("MSX"),
        title: None,
        size_bytes: rom.len(),
        confidence: DetectionConfidence::Header,
        checksum_valid: None,
        detail: RomDetail::Msx(MsxInfo {
            init_addr,
            statement_addr,
            device_addr,
            text_addr,
        }),
    })
}

pub(crate) fn detect_msx_strict(rom: &[u8]) -> Option<RomMetadata> {
    let Ok(meta) = parse_msx(rom) else {
        return None;
    };
    if let RomDetail::Msx(info) = &meta.detail
        && ((0x4000..=0xBFFF).contains(&info.init_addr)
            || (0x4000..=0xBFFF).contains(&info.statement_addr))
    {
        return Some(meta);
    }
    None
}

/// Parses a raw headerless CHIP-8 / SUPER-CHIP ROM within the 3,584-byte program window.
pub fn parse_chip8_fallback(rom: &[u8]) -> Result<RomMetadata, LoaderError> {
    if rom.is_empty() {
        return Err(LoaderError::EmptyRom);
    }
    if rom.len() < 2 {
        return Err(LoaderError::Truncated {
            expected: 2,
            actual: rom.len(),
        });
    }
    if rom.len() > MAX_CHIP8_ROM_BYTES {
        return Err(LoaderError::TooLarge {
            actual: rom.len(),
            max: MAX_CHIP8_ROM_BYTES,
        });
    }
    let mut superchip_hint = false;
    for &pair in rom.as_chunks::<2>().0 {
        let op = u16::from_be_bytes(pair);
        if matches!(
            op,
            0x00C1..=0x00CF | 0x00FB | 0x00FC | 0x00FD | 0x00FE | 0x00FF
        ) || (op & 0xF0FF) == 0xF030
            || (op & 0xF0FF) == 0xF075
            || (op & 0xF0FF) == 0xF085
            || (op & 0xF00F) == 0xD000
        {
            superchip_hint = true;
            break;
        }
    }
    Ok(RomMetadata {
        platform: if superchip_hint {
            PlatformId::SuperChip
        } else {
            PlatformId::Chip8
        },
        format_name: String::from(if superchip_hint {
            "SUPER-CHIP"
        } else {
            "CHIP-8"
        }),
        title: None,
        size_bytes: rom.len(),
        confidence: DetectionConfidence::Fallback,
        checksum_valid: None,
        detail: RomDetail::Chip8 { superchip_hint },
    })
}
