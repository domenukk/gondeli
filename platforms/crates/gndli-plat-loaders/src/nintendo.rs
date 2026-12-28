// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounds-checked Nintendo-family ROM header parsers (iNES/NES 2.0, FDS, GB/GBC,
//! GBA, NDS, SNES, and N64).

use alloc::string::String;
use alloc::vec::Vec;
use gndli_plat_sdk::PlatformId;

use crate::types::{
    DetectionConfidence, FdsInfo, GbInfo, GbaInfo, InesInfo, LoaderError, N64Endian, N64Info,
    NdsInfo, RomDetail, RomMetadata, SnesInfo, SnesMapping,
};
use crate::{MAX_SWAP_ROM_BYTES, clean_ascii};

/// Parses an iNES 1.0 or NES 2.0 ROM header (`NES\x1A`).
pub fn parse_ines(rom: &[u8]) -> Result<RomMetadata, LoaderError> {
    if rom.len() < 16 {
        return Err(LoaderError::Truncated {
            expected: 16,
            actual: rom.len(),
        });
    }
    if &rom[0..4] != b"NES\x1A" {
        return Err(LoaderError::InvalidMagic { format: "iNES" });
    }
    let flags6 = rom[6];
    let flags7 = rom[7];
    let is_nes2 = (flags7 & 0x0C) == 0x08;

    let (prg_rom_bytes, chr_rom_bytes, mapper, submapper) = if is_nes2 {
        let prg = nes2_rom_size(rom[4], rom[9] & 0x0F, 16 * 1024)?;
        let chr = nes2_rom_size(rom[5], rom[9] >> 4, 8 * 1024)?;
        let mapper =
            u16::from(flags6 >> 4) | u16::from(flags7 & 0xF0) | (u16::from(rom[8] & 0x0F) << 8);
        let submapper = rom[8] >> 4;
        (prg, chr, mapper, submapper)
    } else {
        let prg = usize::from(rom[4]) * 16 * 1024;
        let chr = usize::from(rom[5]) * 8 * 1024;
        let mapper = if rom[12..16] == [0; 4] {
            u16::from(flags6 >> 4) | u16::from(flags7 & 0xF0)
        } else {
            u16::from(flags6 >> 4)
        };
        (prg, chr, mapper, 0)
    };

    Ok(RomMetadata {
        platform: PlatformId::Nes,
        format_name: String::from(if is_nes2 { "NES 2.0" } else { "iNES" }),
        title: None,
        size_bytes: rom.len(),
        confidence: DetectionConfidence::Header,
        checksum_valid: None,
        detail: RomDetail::Ines(InesInfo {
            is_nes2,
            prg_rom_bytes,
            chr_rom_bytes,
            mapper,
            submapper,
            has_trainer: (flags6 & 0x04) != 0,
            has_battery: (flags6 & 0x02) != 0,
            vertical_mirroring: (flags6 & 0x01) != 0,
            four_screen: (flags6 & 0x08) != 0,
        }),
    })
}

fn nes2_rom_size(lsb: u8, msb: u8, unit: usize) -> Result<usize, LoaderError> {
    if msb == 0x0F {
        let exp = usize::from(lsb >> 2);
        let mult = usize::from(lsb & 0x03) * 2 + 1;
        let shift = 1u128
            .checked_shl(exp as u32)
            .ok_or(LoaderError::InvalidHeader {
                format: "NES 2.0",
                reason: "exponent-multiplier ROM size overflow",
            })?;
        let total = shift
            .checked_mul(mult as u128)
            .ok_or(LoaderError::InvalidHeader {
                format: "NES 2.0",
                reason: "exponent-multiplier ROM size overflow",
            })?;
        usize::try_from(total).map_err(|_| LoaderError::InvalidHeader {
            format: "NES 2.0",
            reason: "ROM size exceeds addressable range",
        })
    } else {
        let banks = usize::from(lsb) | (usize::from(msb) << 8);
        banks.checked_mul(unit).ok_or(LoaderError::InvalidHeader {
            format: "NES 2.0",
            reason: "ROM size overflow",
        })
    }
}

/// Parses a Famicom Disk System image (`FDS\x1A` header or raw disk block 1).
pub fn parse_fds(rom: &[u8]) -> Result<RomMetadata, LoaderError> {
    if rom.len() < 15 {
        return Err(LoaderError::Truncated {
            expected: 16,
            actual: rom.len(),
        });
    }
    if rom.len() >= 16 && &rom[0..4] == b"FDS\x1A" && rom[5..16] == [0; 11] {
        let sides = rom[4];
        if sides == 0 {
            return Err(LoaderError::InvalidHeader {
                format: "FDS",
                reason: "disk side count must be non-zero",
            });
        }
        return Ok(RomMetadata {
            platform: PlatformId::Fds,
            format_name: String::from("FDS"),
            title: None,
            size_bytes: rom.len(),
            confidence: DetectionConfidence::Header,
            checksum_valid: None,
            detail: RomDetail::Fds(FdsInfo {
                has_header: true,
                disk_sides: sides,
            }),
        });
    }
    if rom[0] == 0x01 && &rom[1..15] == b"*NINTENDO-HVC*" {
        let sides = ((rom.len() / 65_500).max(1)).min(usize::from(u8::MAX)) as u8;
        return Ok(RomMetadata {
            platform: PlatformId::Fds,
            format_name: String::from("FDS-Raw"),
            title: None,
            size_bytes: rom.len(),
            confidence: DetectionConfidence::Header,
            checksum_valid: None,
            detail: RomDetail::Fds(FdsInfo {
                has_header: false,
                disk_sides: sides,
            }),
        });
    }
    Err(LoaderError::InvalidMagic { format: "FDS" })
}

/// Computes the Game Boy header complement checksum over bytes `0x0134..=0x014C`.
#[must_use]
pub fn gb_header_checksum(header_slice: &[u8]) -> u8 {
    let mut x = 0u8;
    for &b in header_slice {
        x = x.wrapping_sub(b).wrapping_sub(1);
    }
    x
}

/// Parses a Game Boy or Game Boy Color cartridge header (validating the header checksum).
pub fn parse_gb(rom: &[u8]) -> Result<RomMetadata, LoaderError> {
    if rom.len() < 0x0150 {
        return Err(LoaderError::Truncated {
            expected: 0x0150,
            actual: rom.len(),
        });
    }
    let header_checksum = rom[0x014D];
    let computed_header_checksum = gb_header_checksum(&rom[0x0134..=0x014C]);
    let checksum_ok = header_checksum == computed_header_checksum;
    if !checksum_ok {
        return Err(LoaderError::InvalidHeader {
            format: "GB",
            reason: "header complement checksum mismatch",
        });
    }
    let cart_type = rom[0x0147];
    let mbc_name = gb_mbc_name(cart_type).ok_or(LoaderError::InvalidHeader {
        format: "GB",
        reason: "unknown cartridge type code",
    })?;
    let declared_rom_bytes = gb_rom_size(rom[0x0148]);
    let declared_ram_bytes = gb_ram_size(rom[0x0149]);
    if declared_rom_bytes.is_none() || declared_ram_bytes.is_none() {
        return Err(LoaderError::InvalidHeader {
            format: "GB",
            reason: "unknown ROM or RAM size code",
        });
    }
    let cgb_flag = rom[0x0143];
    let cgb_supported = cgb_flag == 0x80 || cgb_flag == 0xC0;
    let title_slice = if cgb_supported {
        &rom[0x0134..0x013F]
    } else {
        &rom[0x0134..0x0144]
    };
    let title_str = clean_ascii(title_slice);
    let title = if title_str.is_empty() {
        None
    } else {
        Some(title_str)
    };
    let logo = &rom[0x0104..0x0134];
    let logo_non_empty = is_non_trivial_slice(logo);
    let global_checksum = u16::from_be_bytes([rom[0x014E], rom[0x014F]]);

    Ok(RomMetadata {
        platform: if cgb_supported {
            PlatformId::GameBoyColor
        } else {
            PlatformId::GameBoy
        },
        format_name: String::from(if cgb_flag == 0xC0 {
            "GBC"
        } else if cgb_flag == 0x80 {
            "GB/GBC"
        } else {
            "GB"
        }),
        title,
        size_bytes: rom.len(),
        confidence: DetectionConfidence::Header,
        checksum_valid: Some(checksum_ok),
        detail: RomDetail::Gb(GbInfo {
            cartridge_type: cart_type,
            mbc_name: String::from(mbc_name),
            cgb_flag,
            cgb_supported,
            sgb_supported: rom[0x0146] == 0x03,
            declared_rom_bytes,
            declared_ram_bytes,
            header_checksum,
            computed_header_checksum,
            global_checksum,
            logo_non_empty,
        }),
    })
}

fn gb_mbc_name(code: u8) -> Option<&'static str> {
    match code {
        0x00 => Some("ROM ONLY"),
        0x01 => Some("MBC1"),
        0x02 => Some("MBC1+RAM"),
        0x03 => Some("MBC1+RAM+BATTERY"),
        0x05 => Some("MBC2"),
        0x06 => Some("MBC2+BATTERY"),
        0x08 => Some("ROM+RAM"),
        0x09 => Some("ROM+RAM+BATTERY"),
        0x0B => Some("MMM01"),
        0x0C => Some("MMM01+RAM"),
        0x0D => Some("MMM01+RAM+BATTERY"),
        0x0F => Some("MBC3+TIMER+BATTERY"),
        0x10 => Some("MBC3+TIMER+RAM+BATTERY"),
        0x11 => Some("MBC3"),
        0x12 => Some("MBC3+RAM"),
        0x13 => Some("MBC3+RAM+BATTERY"),
        0x19 => Some("MBC5"),
        0x1A => Some("MBC5+RAM"),
        0x1B => Some("MBC5+RAM+BATTERY"),
        0x1C => Some("MBC5+RUMBLE"),
        0x1D => Some("MBC5+RUMBLE+RAM"),
        0x1E => Some("MBC5+RUMBLE+RAM+BATTERY"),
        0x20 => Some("MBC6"),
        0x22 => Some("MBC7+SENSOR+RUMBLE+RAM+BATTERY"),
        0xFC => Some("POCKET CAMERA"),
        0xFD => Some("BANDAI TAMA5"),
        0xFE => Some("HuC3"),
        0xFF => Some("HuC1+RAM+BATTERY"),
        _ => None,
    }
}

fn gb_rom_size(code: u8) -> Option<usize> {
    match code {
        0x00..=0x08 => Some((32 * 1024usize) << code),
        0x52 => Some(72 * 16 * 1024),
        0x53 => Some(80 * 16 * 1024),
        0x54 => Some(96 * 16 * 1024),
        _ => None,
    }
}

fn gb_ram_size(code: u8) -> Option<usize> {
    match code {
        0x00 => Some(0),
        0x01 => Some(2 * 1024),
        0x02 => Some(8 * 1024),
        0x03 => Some(32 * 1024),
        0x04 => Some(128 * 1024),
        0x05 => Some(64 * 1024),
        _ => None,
    }
}

/// Computes the GBA header complement checksum over bytes `0xA0..=0xBC`.
#[must_use]
pub fn gba_header_checksum(header_slice: &[u8]) -> u8 {
    let mut chk = 0u8;
    for &b in header_slice {
        chk = chk.wrapping_sub(b);
    }
    chk.wrapping_sub(0x19)
}

/// Parses a Game Boy Advance ROM header without embedding the proprietary logo bitmap.
pub fn parse_gba(rom: &[u8]) -> Result<RomMetadata, LoaderError> {
    if rom.len() < 0xC0 {
        return Err(LoaderError::Truncated {
            expected: 0xC0,
            actual: rom.len(),
        });
    }
    if rom[0xB2] != 0x96 {
        return Err(LoaderError::InvalidMagic { format: "GBA" });
    }
    let declared = rom[0xBD];
    let computed = gba_header_checksum(&rom[0xA0..=0xBC]);
    if declared != computed {
        return Err(LoaderError::InvalidHeader {
            format: "GBA",
            reason: "header complement checksum mismatch",
        });
    }
    let entry = u32::from_le_bytes([rom[0], rom[1], rom[2], rom[3]]);
    let arm_branch_entry = (entry & 0x0F00_0000) == 0x0A00_0000;
    let logo_non_empty = is_non_trivial_slice(&rom[0x04..0xA0]);
    let title_str = clean_ascii(&rom[0xA0..0xAC]);
    let title = if title_str.is_empty() {
        None
    } else {
        Some(title_str)
    };
    Ok(RomMetadata {
        platform: PlatformId::Gba,
        format_name: String::from("GBA"),
        title,
        size_bytes: rom.len(),
        confidence: DetectionConfidence::Header,
        checksum_valid: Some(true),
        detail: RomDetail::Gba(GbaInfo {
            game_code: clean_ascii(&rom[0xAC..0xB0]),
            maker_code: clean_ascii(&rom[0xB0..0xB2]),
            version: rom[0xBC],
            header_checksum: declared,
            arm_branch_entry,
            logo_non_empty,
        }),
    })
}

/// Computes CRC-16/MODBUS (init `0xFFFF`, reflected polynomial `0xA001`).
#[must_use]
pub fn crc16_modbus(bytes: &[u8]) -> u16 {
    let mut crc = 0xFFFFu16;
    for &byte in bytes {
        crc ^= u16::from(byte);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xA001;
            } else {
                crc >>= 1;
            }
        }
    }
    crc
}

/// Parses a Nintendo DS ROM header using its CRC-16/MODBUS header and logo digests.
pub fn parse_nds(rom: &[u8]) -> Result<RomMetadata, LoaderError> {
    if rom.len() < 0x200 {
        return Err(LoaderError::Truncated {
            expected: 0x200,
            actual: rom.len(),
        });
    }
    let unit_code = rom[0x12];
    if !matches!(unit_code, 0x00 | 0x02 | 0x03) {
        return Err(LoaderError::InvalidHeader {
            format: "NDS",
            reason: "unsupported unit code",
        });
    }
    let declared_crc = u16::from_le_bytes([rom[0x15E], rom[0x15F]]);
    let computed_crc = crc16_modbus(&rom[0x000..0x15E]);
    if declared_crc != computed_crc {
        return Err(LoaderError::InvalidHeader {
            format: "NDS",
            reason: "header CRC-16/MODBUS mismatch",
        });
    }
    let declared_logo_crc = u16::from_le_bytes([rom[0x15C], rom[0x15D]]);
    let logo_crc_valid = declared_logo_crc == crc16_modbus(&rom[0x0C0..0x15C]);
    let arm9_rom_offset = u32::from_le_bytes([rom[0x20], rom[0x21], rom[0x22], rom[0x23]]);
    let arm7_rom_offset = u32::from_le_bytes([rom[0x30], rom[0x31], rom[0x32], rom[0x33]]);
    let title_str = clean_ascii(&rom[0x00..0x0C]);
    let title = if title_str.is_empty() {
        None
    } else {
        Some(title_str)
    };
    Ok(RomMetadata {
        platform: PlatformId::Nds,
        format_name: String::from("NDS"),
        title,
        size_bytes: rom.len(),
        confidence: DetectionConfidence::Header,
        checksum_valid: Some(true),
        detail: RomDetail::Nds(NdsInfo {
            game_code: clean_ascii(&rom[0x0C..0x10]),
            maker_code: clean_ascii(&rom[0x10..0x12]),
            unit_code,
            arm9_rom_offset,
            arm7_rom_offset,
            header_crc16: declared_crc,
            logo_crc_valid,
        }),
    })
}

/// Detects and scores a SNES ROM header across LoROM, HiROM, and ExHiROM locations.
pub fn parse_snes(rom: &[u8]) -> Result<RomMetadata, LoaderError> {
    if rom.len() < 0x8000 {
        return Err(LoaderError::Truncated {
            expected: 0x8000,
            actual: rom.len(),
        });
    }
    let has_copier_header =
        rom.len().is_multiple_of(512) && (rom.len() / 512) % 2 == 1 && rom.len() >= 0x8200;
    let body = if has_copier_header { &rom[512..] } else { rom };

    let candidates = [
        (0x7FC0usize, SnesMapping::LoRom),
        (0xFFC0usize, SnesMapping::HiRom),
        (0x40FFC0usize, SnesMapping::ExHiRom),
    ];

    let mut best: Option<(u8, usize, SnesMapping)> = None;
    for (offset, mapping) in candidates {
        if offset + 0x40 > body.len() {
            continue;
        }
        let score = score_snes_header(&body[offset..offset + 0x40], mapping);
        if score >= 8 {
            match best {
                Some((best_score, _, _)) if score <= best_score => {}
                _ => best = Some((score, offset, mapping)),
            }
        }
    }

    let (score, offset, mapping) = best.ok_or(LoaderError::InvalidHeader {
        format: "SNES",
        reason: "no LoROM/HiROM/ExHiROM header candidate met minimum score",
    })?;
    let hdr = &body[offset..offset + 0x40];
    let complement = u16::from_le_bytes([hdr[0x1C], hdr[0x1D]]);
    let checksum = u16::from_le_bytes([hdr[0x1E], hdr[0x1F]]);
    let reset_vector = u16::from_le_bytes([hdr[0x3C], hdr[0x3D]]);
    let title_str = clean_ascii(&hdr[0x00..0x15]);
    let title = if title_str.is_empty() {
        None
    } else {
        Some(title_str)
    };
    let fmt = match mapping {
        SnesMapping::LoRom => "SNES-LoROM",
        SnesMapping::HiRom => "SNES-HiROM",
        SnesMapping::ExHiRom => "SNES-ExHiROM",
    };

    Ok(RomMetadata {
        platform: PlatformId::Snes,
        format_name: String::from(fmt),
        title,
        size_bytes: rom.len(),
        confidence: DetectionConfidence::Heuristic,
        checksum_valid: Some((complement ^ checksum) == 0xFFFF),
        detail: RomDetail::Snes(SnesInfo {
            mapping,
            score,
            has_copier_header,
            map_mode: hdr[0x15],
            complement,
            checksum,
            reset_vector,
        }),
    })
}

fn score_snes_header(hdr: &[u8], mapping: SnesMapping) -> u8 {
    let mut score = 0u8;
    let complement = u16::from_le_bytes([hdr[0x1C], hdr[0x1D]]);
    let checksum = u16::from_le_bytes([hdr[0x1E], hdr[0x1F]]);
    if (complement ^ checksum) == 0xFFFF && (complement != 0 || checksum != 0) {
        score += 4;
    }
    let map_mode = hdr[0x15];
    let mode_matches = (map_mode & 0xE0) == 0x20
        && match mapping {
            SnesMapping::LoRom => matches!(map_mode & 0x0F, 0x00 | 0x02 | 0x03),
            SnesMapping::HiRom => (map_mode & 0x0F) == 0x01,
            SnesMapping::ExHiRom => (map_mode & 0x0F) == 0x05,
        };
    if mode_matches {
        score += 3;
    }
    let reset_vector = u16::from_le_bytes([hdr[0x3C], hdr[0x3D]]);
    if reset_vector >= 0x8000 && reset_vector != 0xFFFF {
        score += 2;
    }
    let title = &hdr[0x00..0x15];
    if title.iter().all(|&b| (0x20..=0x7E).contains(&b)) && title.iter().any(|&b| b != b' ') {
        score += 2;
    }
    if hdr[0x17] <= 0x0D {
        score += 1;
    }
    if hdr[0x18] <= 0x08 {
        score += 1;
    }
    if hdr[0x1A] == 0x33 {
        score += 1;
    }
    score
}

/// Detects the endianness of a Nintendo 64 ROM and parses its normalized 64-byte header.
pub fn parse_n64(rom: &[u8]) -> Result<RomMetadata, LoaderError> {
    if rom.len() < 0x40 {
        return Err(LoaderError::Truncated {
            expected: 0x40,
            actual: rom.len(),
        });
    }
    let endian =
        detect_n64_endian(&rom[0..4]).ok_or(LoaderError::InvalidMagic { format: "N64" })?;
    let mut hdr = [0u8; 0x40];
    hdr.copy_from_slice(&rom[0..0x40]);
    swap_n64_in_place(&mut hdr, endian);

    let clock_rate = u32::from_be_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
    let crc1 = u32::from_be_bytes([hdr[0x10], hdr[0x11], hdr[0x12], hdr[0x13]]);
    let crc2 = u32::from_be_bytes([hdr[0x14], hdr[0x15], hdr[0x16], hdr[0x17]]);
    let title_str = clean_ascii(&hdr[0x20..0x34]);
    let title = if title_str.is_empty() {
        None
    } else {
        Some(title_str)
    };
    let game_id = clean_ascii(&hdr[0x3B..0x3F]);
    let fmt = match endian {
        N64Endian::Z64Big => "N64-z64",
        N64Endian::V64ByteSwapped => "N64-v64",
        N64Endian::N64Little => "N64-n64",
    };
    Ok(RomMetadata {
        platform: PlatformId::N64,
        format_name: String::from(fmt),
        title,
        size_bytes: rom.len(),
        confidence: DetectionConfidence::Header,
        checksum_valid: None,
        detail: RomDetail::N64(N64Info {
            endian,
            clock_rate,
            crc1,
            crc2,
            game_id,
        }),
    })
}

/// Converts a `.z64`, `.v64`, or `.n64` ROM image into canonical big-endian `.z64` order.
pub fn normalize_n64_to_z64(rom: &[u8]) -> Result<Vec<u8>, LoaderError> {
    if rom.len() < 4 {
        return Err(LoaderError::Truncated {
            expected: 4,
            actual: rom.len(),
        });
    }
    if rom.len() > MAX_SWAP_ROM_BYTES {
        return Err(LoaderError::TooLarge {
            actual: rom.len(),
            max: MAX_SWAP_ROM_BYTES,
        });
    }
    let endian =
        detect_n64_endian(&rom[0..4]).ok_or(LoaderError::InvalidMagic { format: "N64" })?;
    let align = match endian {
        N64Endian::Z64Big => 1,
        N64Endian::V64ByteSwapped => 2,
        N64Endian::N64Little => 4,
    };
    if !rom.len().is_multiple_of(align) {
        return Err(LoaderError::InvalidHeader {
            format: "N64",
            reason: "ROM byte length not aligned for endian byte-swap",
        });
    }
    let mut out = rom.to_vec();
    swap_n64_in_place(&mut out, endian);
    Ok(out)
}

fn detect_n64_endian(magic: &[u8]) -> Option<N64Endian> {
    match magic {
        [0x80, 0x37, 0x12, 0x40] => Some(N64Endian::Z64Big),
        [0x37, 0x80, 0x40, 0x12] => Some(N64Endian::V64ByteSwapped),
        [0x40, 0x12, 0x37, 0x80] => Some(N64Endian::N64Little),
        _ => None,
    }
}

fn swap_n64_in_place(buf: &mut [u8], endian: N64Endian) {
    match endian {
        N64Endian::Z64Big => {}
        N64Endian::V64ByteSwapped => {
            for pair in buf.as_chunks_mut::<2>().0 {
                pair.swap(0, 1);
            }
        }
        N64Endian::N64Little => {
            for word in buf.as_chunks_mut::<4>().0 {
                word.reverse();
            }
        }
    }
}

fn is_non_trivial_slice(bytes: &[u8]) -> bool {
    bytes.iter().any(|&b| b != 0x00) && bytes.iter().any(|&b| b != 0xFF)
}
