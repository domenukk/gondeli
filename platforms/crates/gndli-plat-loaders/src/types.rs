// SPDX-License-Identifier: MIT OR Apache-2.0
//! Metadata types and error definitions for ROM header parsers.

use alloc::string::String;
use gndli_plat_sdk::PlatformId;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Error returned when detecting or parsing a ROM header.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LoaderError {
    /// The input slice was empty.
    #[error("ROM buffer is empty")]
    EmptyRom,
    /// The input slice was shorter than the required header size.
    #[error("ROM truncated: expected at least {expected} bytes, got {actual}")]
    Truncated {
        /// Minimum required byte count.
        expected: usize,
        /// Actual byte count supplied.
        actual: usize,
    },
    /// The expected format magic bytes were absent.
    #[error("invalid {format} header magic")]
    InvalidMagic {
        /// Format identifier.
        format: &'static str,
    },
    /// A header field or checksum failed validation.
    #[error("invalid {format} header: {reason}")]
    InvalidHeader {
        /// Format identifier.
        format: &'static str,
        /// Human-readable reason.
        reason: &'static str,
    },
    /// The input buffer exceeded the permitted size cap.
    #[error("ROM size {actual} exceeds maximum {max} bytes")]
    TooLarge {
        /// Actual byte count.
        actual: usize,
        /// Maximum permitted byte count.
        max: usize,
    },
    /// No known ROM format matched the input bytes.
    #[error("unrecognized ROM format")]
    UnknownFormat,
}

/// Strength of a ROM format match produced by [`crate::detect_rom`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DetectionConfidence {
    /// Matched via multi-byte magic signature and/or valid header checksum/CRC.
    Header,
    /// Matched via heuristic scoring (e.g. SNES LoROM/HiROM).
    Heuristic,
    /// Matched only by size-bounded fallback (CHIP-8 / SUPER-CHIP).
    Fallback,
}

/// Parsed ROM metadata returned by format parsers and auto-detection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RomMetadata {
    /// Detected target platform.
    pub platform: PlatformId,
    /// Format label (e.g. `"iNES"`, `"NES 2.0"`, `"GB"`, `"SNES-LoROM"`).
    pub format_name: String,
    /// Extracted printable title, when available and non-empty.
    pub title: Option<String>,
    /// Total ROM size in bytes.
    pub size_bytes: usize,
    /// Match confidence classification.
    pub confidence: DetectionConfidence,
    /// Header checksum validity when the format defines one.
    pub checksum_valid: Option<bool>,
    /// Format-specific parsed fields.
    pub detail: RomDetail,
}

/// Format-specific ROM header details.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RomDetail {
    /// iNES 1.0 or NES 2.0.
    Ines(InesInfo),
    /// Famicom Disk System.
    Fds(FdsInfo),
    /// Game Boy or Game Boy Color.
    Gb(GbInfo),
    /// Game Boy Advance.
    Gba(GbaInfo),
    /// Nintendo DS.
    Nds(NdsInfo),
    /// Super Nintendo.
    Snes(SnesInfo),
    /// Nintendo 64.
    N64(N64Info),
    /// Sega Genesis / Mega Drive / 32X.
    Genesis(GenesisInfo),
    /// Sega Master System / Game Gear.
    Sms(SmsInfo),
    /// Atari 5200 (`.car` 16-byte `CART` header).
    Atari5200(Atari5200Info),
    /// Atari 7800.
    Atari7800(Atari7800Info),
    /// Atari Lynx.
    Lynx(LynxInfo),
    /// ColecoVision.
    Coleco(ColecoInfo),
    /// MSX1/MSX2 cartridge ROM.
    Msx(MsxInfo),
    /// CHIP-8 or SUPER-CHIP raw bytecode fallback.
    Chip8 {
        /// `true` if SUPER-CHIP extended opcodes were observed.
        superchip_hint: bool,
    },
}

/// Parsed iNES / NES 2.0 metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InesInfo {
    /// `true` for NES 2.0 headers.
    pub is_nes2: bool,
    /// PRG-ROM payload size in bytes.
    pub prg_rom_bytes: usize,
    /// CHR-ROM payload size in bytes (`0` indicates CHR-RAM).
    pub chr_rom_bytes: usize,
    /// Mapper number (8-bit for iNES 1.0, 12-bit for NES 2.0).
    pub mapper: u16,
    /// Submapper number (`0` for iNES 1.0).
    pub submapper: u8,
    /// `true` if a 512-byte trainer precedes PRG-ROM.
    pub has_trainer: bool,
    /// `true` if battery-backed persistent memory is flagged.
    pub has_battery: bool,
    /// Nametable mirroring: `true` for vertical, `false` for horizontal.
    pub vertical_mirroring: bool,
    /// `true` for four-screen VRAM layout.
    pub four_screen: bool,
}

/// Parsed Famicom Disk System metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FdsInfo {
    /// `true` if preceded by a 16-byte `FDS\x1A` fwNES header.
    pub has_header: bool,
    /// Number of disk sides declared or inferred.
    pub disk_sides: u8,
}

/// Parsed Game Boy / Game Boy Color cartridge header.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GbInfo {
    /// Raw cartridge type byte (`0x0147`).
    pub cartridge_type: u8,
    /// Human-readable MBC / hardware description.
    pub mbc_name: String,
    /// Raw CGB flag (`0x0143`).
    pub cgb_flag: u8,
    /// `true` if CGB-only (`0xC0`) or CGB-enhanced (`0x80`).
    pub cgb_supported: bool,
    /// `true` if Super Game Boy flag (`0x0146 == 0x03`) is set.
    pub sgb_supported: bool,
    /// Declared ROM size in bytes (`None` if unknown code).
    pub declared_rom_bytes: Option<usize>,
    /// Declared external RAM size in bytes (`None` if unknown code).
    pub declared_ram_bytes: Option<usize>,
    /// Header complement checksum byte (`0x014D`).
    pub header_checksum: u8,
    /// Computed complement checksum over `0x0134..=0x014C`.
    pub computed_header_checksum: u8,
    /// Declared big-endian global checksum (`0x014E..=0x014F`).
    pub global_checksum: u16,
    /// `true` if the logo region `0x0104..0x0134` contains non-trivial bytes.
    pub logo_non_empty: bool,
}

/// Parsed Game Boy Advance header.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GbaInfo {
    /// Four-character game code (`0xAC..0xB0`).
    pub game_code: String,
    /// Two-character maker code (`0xB0..0xB2`).
    pub maker_code: String,
    /// Software version byte (`0xBC`).
    pub version: u8,
    /// Declared header complement checksum (`0xBD`).
    pub header_checksum: u8,
    /// `true` if `0x00..0x04` is an ARM unconditional branch instruction.
    pub arm_branch_entry: bool,
    /// `true` if the logo region `0x04..0xA0` contains non-trivial bytes.
    pub logo_non_empty: bool,
}

/// Parsed Nintendo DS header.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NdsInfo {
    /// Four-character game code (`0x0C..0x10`).
    pub game_code: String,
    /// Two-character maker code (`0x10..0x12`).
    pub maker_code: String,
    /// Unit code (`0x00` NDS, `0x02` NDS+DSi, `0x03` DSi).
    pub unit_code: u8,
    /// ARM9 binary offset inside ROM (`0x20`).
    pub arm9_rom_offset: u32,
    /// ARM7 binary offset inside ROM (`0x30`).
    pub arm7_rom_offset: u32,
    /// Header CRC-16/MODBUS (`0x15E..0x160`).
    pub header_crc16: u16,
    /// `true` if the logo region `0x0C0..0x15C` matches CRC-16 at `0x15C..0x15E`.
    pub logo_crc_valid: bool,
}

/// SNES cartridge memory mapping layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SnesMapping {
    /// LoROM header at offset `0x7FC0`.
    LoRom,
    /// HiROM header at offset `0xFFC0`.
    HiRom,
    /// ExHiROM header at offset `0x40FFC0`.
    ExHiRom,
}

/// Parsed SNES header metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnesInfo {
    /// Winning mapping mode.
    pub mapping: SnesMapping,
    /// Heuristic confidence score for the winning candidate.
    pub score: u8,
    /// `true` if a 512-byte SMC copier header was detected and skipped.
    pub has_copier_header: bool,
    /// Raw map mode byte (`+0x15`).
    pub map_mode: u8,
    /// Complement checksum (`+0x1C..+0x1E`).
    pub complement: u16,
    /// Checksum (`+0x1E..+0x20`).
    pub checksum: u16,
    /// Native/emulation reset vector (`+0x3C..+0x3E`).
    pub reset_vector: u16,
}

/// Nintendo 64 ROM byte-order encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum N64Endian {
    /// Native big-endian (`.z64`, magic `80 37 12 40`).
    Z64Big,
    /// 16-bit byte-swapped (`.v64`, magic `37 80 40 12`).
    V64ByteSwapped,
    /// 32-bit little-endian word-swapped (`.n64`, magic `40 12 37 80`).
    N64Little,
}

/// Parsed Nintendo 64 header metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct N64Info {
    /// Detected source byte ordering.
    pub endian: N64Endian,
    /// Nominal clock rate override field (`0x04..0x08`).
    pub clock_rate: u32,
    /// CRC1 checksum (`0x10..0x14`).
    pub crc1: u32,
    /// CRC2 checksum (`0x14..0x18`).
    pub crc2: u32,
    /// Four-byte category/game/country code (`0x3B..0x3F`).
    pub game_id: String,
}

/// Parsed Sega Genesis / Mega Drive / 32X header metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenesisInfo {
    /// System identification string (`0x100..0x110`).
    pub system_name: String,
    /// Domestic title (`0x120..0x150`).
    pub domestic_title: String,
    /// Overseas title (`0x150..0x180`).
    pub overseas_title: String,
    /// Product code / serial (`0x180..0x18E`).
    pub serial: String,
    /// Header ROM checksum (`0x18E..0x190`).
    pub checksum: u16,
    /// Region code bytes (`0x1F0..0x1F3`).
    pub region: String,
}

/// Parsed Sega Master System / Game Gear `TMR SEGA` header metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmsInfo {
    /// File offset where `TMR SEGA` was located (`0x1FF0`, `0x3FF0`, or `0x7FF0`).
    pub header_offset: usize,
    /// Little-endian checksum (`+0x0A..+0x0C`).
    pub checksum: u16,
    /// Upper nibble of `+0x0F` indicating region and console family.
    pub region_code: u8,
    /// Lower nibble of `+0x0F` indicating ROM size code.
    pub size_code: u8,
    /// Product version nibble (`+0x0E & 0x0F`).
    pub version: u8,
}

/// Parsed Atari 5200 (`.car`) 16-byte `CART` header metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Atari5200Info {
    /// Big-endian `.car` cartridge type identifier (`4`, `6`, `16`, `19`, `20`).
    pub cart_type: u32,
    /// Declared 32-bit additive payload checksum from bytes `8..12`.
    pub checksum: u32,
    /// Payload size in bytes excluding the 16-byte header.
    pub rom_size: usize,
    /// `true` for two-chip 16 KiB Atari 5200 layout (cart type `6`).
    pub two_chip_16k: bool,
}

/// Parsed Atari 7800 (`.a78`) 128-byte header metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Atari7800Info {
    /// Header version byte (`0x00`).
    pub version: u8,
    /// Declared payload size in bytes (`0x31..0x35`).
    pub rom_size: u32,
    /// Cartridge type flags (`0x35..0x37`).
    pub cart_type: u16,
    /// TV type byte (`0x39`).
    pub tv_type: u8,
    /// `true` if the standard footer string was present at `100..128`.
    pub footer_valid: bool,
}

/// Parsed Atari Lynx (`.lnx`) 64-byte header metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LynxInfo {
    /// Bank 0 page size in bytes.
    pub bank0_page_size: u16,
    /// Bank 1 page size in bytes.
    pub bank1_page_size: u16,
    /// Header version (`u16` LE).
    pub version: u16,
    /// Manufacturer string (`42..58`).
    pub manufacturer: String,
    /// Screen rotation byte (`58`).
    pub rotation: u8,
}

/// Parsed ColecoVision cartridge header metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColecoInfo {
    /// `true` when header starts with `0x55 0xAA` (skip BIOS title screen).
    pub skip_title_screen: bool,
    /// Entry start address (`0x0A..0x0C`).
    pub start_addr: u16,
}

/// Parsed MSX cartridge ROM header metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MsxInfo {
    /// Init vector (`0x02..0x04`).
    pub init_addr: u16,
    /// Statement handler vector (`0x04..0x06`).
    pub statement_addr: u16,
    /// Device handler vector (`0x06..0x08`).
    pub device_addr: u16,
    /// Text vector (`0x08..0x0A`).
    pub text_addr: u16,
}
