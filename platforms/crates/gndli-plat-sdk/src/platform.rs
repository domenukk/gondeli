// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strongly typed 38-platform catalog and honest maturity classifications.

use core::fmt;
use serde::{Deserialize, Serialize};

/// Honest implementation maturity of a platform entry in the catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PlatformMaturity {
    /// Complete runnable machine (CPU, display, input, timers/audio, snapshots).
    Full,
    /// Verified CPU core with a minimal memory/harness wrapper; video/audio/mappers omitted.
    CoreOnly,
    /// Catalog metadata (and optionally ROM header detection) only; no runnable core yet.
    CatalogOnly,
}

impl PlatformMaturity {
    /// Returns a concise human-readable label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Full => "Full",
            Self::CoreOnly => "CoreOnly",
            Self::CatalogOnly => "CatalogOnly",
        }
    }
}

impl fmt::Display for PlatformMaturity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Canonical identifier covering all 38 cataloged retro, console, and handheld platforms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PlatformId {
    /// Original COSMAC VIP CHIP-8 virtual machine (64x32).
    Chip8,
    /// SUPER-CHIP 1.1 extended virtual machine (64x32 / 128x64).
    SuperChip,
    /// Atari 2600 (VCS).
    Atari2600,
    /// Atari 5200 SuperSystem.
    Atari5200,
    /// Atari 7800 ProSystem.
    Atari7800,
    /// Atari Lynx handheld.
    AtariLynx,
    /// Mattel Intellivision.
    Intellivision,
    /// Coleco ColecoVision.
    ColecoVision,
    /// GCE/MB Vectrex vector console.
    Vectrex,
    /// Magnavox Odyssey 2 / Philips Videopac G7000.
    Odyssey2,
    /// MSX1 home computer.
    Msx1,
    /// MSX2 home computer.
    Msx2,
    /// Sega SG-1000.
    Sg1000,
    /// Sega Master System.
    Sms,
    /// Sega Game Gear handheld.
    GameGear,
    /// Sega Genesis / Mega Drive.
    Genesis,
    /// Sega CD / Mega-CD add-on.
    SegaCd,
    /// Sega 32X add-on.
    Sega32x,
    /// Sega Saturn.
    Saturn,
    /// Sega Dreamcast.
    Dreamcast,
    /// Nintendo Entertainment System / Famicom.
    Nes,
    /// Famicom Disk System.
    Fds,
    /// Super Nintendo Entertainment System / Super Famicom.
    Snes,
    /// Nintendo 64.
    N64,
    /// Nintendo GameCube.
    GameCube,
    /// Nintendo Wii.
    Wii,
    /// Nintendo Game Boy (DMG).
    GameBoy,
    /// Nintendo Game Boy Color (CGB).
    GameBoyColor,
    /// Nintendo Virtual Boy.
    VirtualBoy,
    /// Nintendo Game Boy Advance.
    Gba,
    /// Nintendo DS.
    Nds,
    /// NEC PC Engine / TurboGrafx-16.
    PcEngine,
    /// NEC PC Engine CD-ROM2 / TurboGrafx-CD.
    PcEngineCd,
    /// SNK Neo Geo AES / MVS.
    NeoGeo,
    /// SNK Neo Geo Pocket / Color.
    NeoGeoPocket,
    /// Bandai WonderSwan / Color.
    WonderSwan,
    /// Sony PlayStation (PS1).
    Ps1,
    /// Sony PlayStation Portable (PSP).
    Psp,
}

impl PlatformId {
    /// Total number of platforms in the catalog.
    pub const COUNT: usize = 38;

    /// Ordered array of all 38 platform identifiers.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Chip8,
        Self::SuperChip,
        Self::Atari2600,
        Self::Atari5200,
        Self::Atari7800,
        Self::AtariLynx,
        Self::Intellivision,
        Self::ColecoVision,
        Self::Vectrex,
        Self::Odyssey2,
        Self::Msx1,
        Self::Msx2,
        Self::Sg1000,
        Self::Sms,
        Self::GameGear,
        Self::Genesis,
        Self::SegaCd,
        Self::Sega32x,
        Self::Saturn,
        Self::Dreamcast,
        Self::Nes,
        Self::Fds,
        Self::Snes,
        Self::N64,
        Self::GameCube,
        Self::Wii,
        Self::GameBoy,
        Self::GameBoyColor,
        Self::VirtualBoy,
        Self::Gba,
        Self::Nds,
        Self::PcEngine,
        Self::PcEngineCd,
        Self::NeoGeo,
        Self::NeoGeoPocket,
        Self::WonderSwan,
        Self::Ps1,
        Self::Psp,
    ];

    /// Stable lowercase ASCII slug suitable for CLI flags and configuration files.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Chip8 => "chip8",
            Self::SuperChip => "superchip",
            Self::Atari2600 => "atari2600",
            Self::Atari5200 => "atari5200",
            Self::Atari7800 => "atari7800",
            Self::AtariLynx => "atarilynx",
            Self::Intellivision => "intellivision",
            Self::ColecoVision => "colecovision",
            Self::Vectrex => "vectrex",
            Self::Odyssey2 => "odyssey2",
            Self::Msx1 => "msx1",
            Self::Msx2 => "msx2",
            Self::Sg1000 => "sg1000",
            Self::Sms => "sms",
            Self::GameGear => "gamegear",
            Self::Genesis => "genesis",
            Self::SegaCd => "segacd",
            Self::Sega32x => "sega32x",
            Self::Saturn => "saturn",
            Self::Dreamcast => "dreamcast",
            Self::Nes => "nes",
            Self::Fds => "fds",
            Self::Snes => "snes",
            Self::N64 => "n64",
            Self::GameCube => "gamecube",
            Self::Wii => "wii",
            Self::GameBoy => "gameboy",
            Self::GameBoyColor => "gameboycolor",
            Self::VirtualBoy => "virtualboy",
            Self::Gba => "gba",
            Self::Nds => "nds",
            Self::PcEngine => "pcengine",
            Self::PcEngineCd => "pcenginecd",
            Self::NeoGeo => "neogeo",
            Self::NeoGeoPocket => "neogeopocket",
            Self::WonderSwan => "wonderswan",
            Self::Ps1 => "ps1",
            Self::Psp => "psp",
        }
    }

    /// Parses a platform slug (ASCII case-insensitive).
    #[must_use]
    pub fn from_slug(s: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|id| id.slug().eq_ignore_ascii_case(s))
    }

    /// Returns the static hardware specification for this platform.
    #[must_use]
    pub const fn spec(self) -> &'static PlatformSpec {
        &ALL_SPECS[self as usize]
    }
}

impl fmt::Display for PlatformId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.spec().name)
    }
}

/// Static hardware specification for a single cataloged platform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub struct PlatformSpec {
    /// Strongly typed platform identifier.
    pub id: PlatformId,
    /// Display name.
    pub name: &'static str,
    /// Primary CPU architecture / package summary.
    pub cpu: &'static str,
    /// Nominal primary CPU clock rate in Hz.
    pub clock_hz: u64,
    /// Default output framebuffer width in pixels.
    pub width: u32,
    /// Default output framebuffer height in pixels.
    pub height: u32,
    /// Frame rate numerator (frames per `fps_den` seconds).
    pub fps_num: u32,
    /// Frame rate denominator (always non-zero).
    pub fps_den: u32,
    /// Nominal PCM audio output rate in Hz.
    pub audio_hz: u32,
    /// Number of interleaved PCM audio channels emitted by
    /// [`crate::PlatformMachine::drain_audio_i16`] (`1` = mono, `2` = stereo).
    ///
    /// For `Full` platforms this always matches the actual layout returned by
    /// `drain_audio_i16`; for `CatalogOnly` entries it records the nominal
    /// target hardware channel count.
    pub audio_channels: u16,
    /// Honest implementation maturity in this workspace.
    pub maturity: PlatformMaturity,
}

impl PlatformSpec {
    /// Approximate number of primary CPU cycles per frame (rounded to nearest).
    #[must_use]
    pub const fn cycles_per_frame(&self) -> u64 {
        let num = self.clock_hz as u128 * self.fps_den as u128;
        let den = self.fps_num as u128;
        if den == 0 {
            return 0;
        }
        ((num + den / 2) / den) as u64
    }
}

/// Static specification table ordered identically to [`PlatformId::ALL`].
pub const ALL_SPECS: [PlatformSpec; PlatformId::COUNT] = [
    PlatformSpec {
        id: PlatformId::Chip8,
        name: "CHIP-8",
        cpu: "CHIP-8 VM",
        clock_hz: 600,
        width: 64,
        height: 32,
        fps_num: 60,
        fps_den: 1,
        audio_hz: 48_000,
        audio_channels: 1,
        maturity: PlatformMaturity::Full,
    },
    PlatformSpec {
        id: PlatformId::SuperChip,
        name: "SUPER-CHIP",
        cpu: "SUPER-CHIP 1.1 VM",
        clock_hz: 1_200,
        width: 128,
        height: 64,
        fps_num: 60,
        fps_den: 1,
        audio_hz: 48_000,
        audio_channels: 1,
        maturity: PlatformMaturity::Full,
    },
    PlatformSpec {
        id: PlatformId::Atari2600,
        name: "Atari 2600",
        cpu: "MOS 6507",
        clock_hz: 1_193_182,
        width: 160,
        height: 192,
        fps_num: 60_000,
        fps_den: 1_001,
        audio_hz: 31_400,
        audio_channels: 1,
        maturity: PlatformMaturity::Full,
    },
    PlatformSpec {
        id: PlatformId::Atari5200,
        name: "Atari 5200",
        cpu: "MOS 6502C",
        clock_hz: 1_789_773,
        width: 320,
        height: 192,
        fps_num: 60_000,
        fps_den: 1_001,
        audio_hz: 48_000,
        audio_channels: 1,
        maturity: PlatformMaturity::Full,
    },
    PlatformSpec {
        id: PlatformId::Atari7800,
        name: "Atari 7800",
        cpu: "MOS 6502C (SALLY)",
        clock_hz: 1_789_773,
        width: 320,
        height: 240,
        fps_num: 60_000,
        fps_den: 1_001,
        audio_hz: 48_000,
        audio_channels: 1,
        maturity: PlatformMaturity::Full,
    },
    PlatformSpec {
        id: PlatformId::AtariLynx,
        name: "Atari Lynx",
        cpu: "WDC 65SC02",
        clock_hz: 4_000_000,
        width: 160,
        height: 102,
        fps_num: 60,
        fps_den: 1,
        audio_hz: 48_000,
        audio_channels: 2,
        maturity: PlatformMaturity::CatalogOnly,
    },
    PlatformSpec {
        id: PlatformId::Intellivision,
        name: "Intellivision",
        cpu: "GI CP1610",
        clock_hz: 894_886,
        width: 160,
        height: 192,
        fps_num: 60_000,
        fps_den: 1_001,
        audio_hz: 48_000,
        audio_channels: 1,
        maturity: PlatformMaturity::CatalogOnly,
    },
    PlatformSpec {
        id: PlatformId::ColecoVision,
        name: "ColecoVision",
        cpu: "Zilog Z80A",
        clock_hz: 3_579_545,
        width: 256,
        height: 192,
        fps_num: 60_000,
        fps_den: 1_001,
        audio_hz: 48_000,
        audio_channels: 1,
        maturity: PlatformMaturity::Full,
    },
    PlatformSpec {
        id: PlatformId::Vectrex,
        name: "Vectrex",
        cpu: "Motorola 68A09",
        clock_hz: 1_500_000,
        width: 330,
        height: 410,
        fps_num: 50,
        fps_den: 1,
        audio_hz: 48_000,
        audio_channels: 1,
        maturity: PlatformMaturity::CatalogOnly,
    },
    PlatformSpec {
        id: PlatformId::Odyssey2,
        name: "Odyssey 2",
        cpu: "Intel 8048",
        clock_hz: 5_370_000,
        width: 160,
        height: 200,
        fps_num: 60_000,
        fps_den: 1_001,
        audio_hz: 48_000,
        audio_channels: 1,
        maturity: PlatformMaturity::CatalogOnly,
    },
    PlatformSpec {
        id: PlatformId::Msx1,
        name: "MSX1",
        cpu: "Zilog Z80A",
        clock_hz: 3_579_545,
        width: 256,
        height: 192,
        fps_num: 60_000,
        fps_den: 1_001,
        audio_hz: 48_000,
        audio_channels: 1,
        maturity: PlatformMaturity::Full,
    },
    PlatformSpec {
        id: PlatformId::Msx2,
        name: "MSX2",
        cpu: "Zilog Z80A",
        clock_hz: 3_579_545,
        width: 512,
        height: 212,
        fps_num: 60_000,
        fps_den: 1_001,
        audio_hz: 48_000,
        audio_channels: 1,
        maturity: PlatformMaturity::Full,
    },
    PlatformSpec {
        id: PlatformId::Sg1000,
        name: "Sega SG-1000",
        cpu: "Zilog Z80A",
        clock_hz: 3_579_545,
        width: 256,
        height: 192,
        fps_num: 60_000,
        fps_den: 1_001,
        audio_hz: 48_000,
        audio_channels: 1,
        maturity: PlatformMaturity::Full,
    },
    PlatformSpec {
        id: PlatformId::Sms,
        name: "Sega Master System",
        cpu: "Zilog Z80A",
        clock_hz: 3_579_545,
        width: 256,
        height: 192,
        fps_num: 60_000,
        fps_den: 1_001,
        audio_hz: 48_000,
        audio_channels: 1,
        maturity: PlatformMaturity::Full,
    },
    PlatformSpec {
        id: PlatformId::GameGear,
        name: "Sega Game Gear",
        cpu: "Zilog Z80A",
        clock_hz: 3_579_545,
        width: 160,
        height: 144,
        fps_num: 60_000,
        fps_den: 1_001,
        audio_hz: 48_000,
        audio_channels: 1,
        maturity: PlatformMaturity::Full,
    },
    PlatformSpec {
        id: PlatformId::Genesis,
        name: "Sega Genesis / Mega Drive",
        cpu: "Motorola 68000",
        clock_hz: 7_670_454,
        width: 320,
        height: 224,
        fps_num: 60_000,
        fps_den: 1_001,
        audio_hz: 48_000,
        audio_channels: 2,
        maturity: PlatformMaturity::CatalogOnly,
    },
    PlatformSpec {
        id: PlatformId::SegaCd,
        name: "Sega CD / Mega-CD",
        cpu: "Motorola 68000 (dual)",
        clock_hz: 12_500_000,
        width: 320,
        height: 224,
        fps_num: 60_000,
        fps_den: 1_001,
        audio_hz: 44_100,
        audio_channels: 2,
        maturity: PlatformMaturity::CatalogOnly,
    },
    PlatformSpec {
        id: PlatformId::Sega32x,
        name: "Sega 32X",
        cpu: "Dual Hitachi SH-2 + M68000",
        clock_hz: 23_011_361,
        width: 320,
        height: 224,
        fps_num: 60_000,
        fps_den: 1_001,
        audio_hz: 48_000,
        audio_channels: 2,
        maturity: PlatformMaturity::CatalogOnly,
    },
    PlatformSpec {
        id: PlatformId::Saturn,
        name: "Sega Saturn",
        cpu: "Dual Hitachi SH-2",
        clock_hz: 28_636_360,
        width: 320,
        height: 224,
        fps_num: 60_000,
        fps_den: 1_001,
        audio_hz: 44_100,
        audio_channels: 2,
        maturity: PlatformMaturity::CatalogOnly,
    },
    PlatformSpec {
        id: PlatformId::Dreamcast,
        name: "Sega Dreamcast",
        cpu: "Hitachi SH-4",
        clock_hz: 200_000_000,
        width: 640,
        height: 480,
        fps_num: 60_000,
        fps_den: 1_001,
        audio_hz: 44_100,
        audio_channels: 2,
        maturity: PlatformMaturity::CatalogOnly,
    },
    PlatformSpec {
        id: PlatformId::Nes,
        name: "Nintendo Entertainment System",
        cpu: "Ricoh 2A03 (MOS 6502)",
        clock_hz: 1_789_773,
        width: 256,
        height: 240,
        fps_num: 1_073_863_500,
        fps_den: 17_868_300,
        audio_hz: 48_000,
        audio_channels: 1,
        maturity: PlatformMaturity::Full,
    },
    PlatformSpec {
        id: PlatformId::Fds,
        name: "Famicom Disk System",
        cpu: "Ricoh 2A03 (MOS 6502)",
        clock_hz: 1_789_773,
        width: 256,
        height: 240,
        fps_num: 1_073_863_500,
        fps_den: 17_868_300,
        audio_hz: 48_000,
        audio_channels: 1,
        maturity: PlatformMaturity::Full,
    },
    PlatformSpec {
        id: PlatformId::Snes,
        name: "Super Nintendo",
        cpu: "Ricoh 5A22 (WDC 65816)",
        clock_hz: 3_579_545,
        width: 256,
        height: 224,
        fps_num: 1_073_863_500,
        fps_den: 17_868_300,
        audio_hz: 32_000,
        audio_channels: 2,
        maturity: PlatformMaturity::CatalogOnly,
    },
    PlatformSpec {
        id: PlatformId::N64,
        name: "Nintendo 64",
        cpu: "NEC VR4300 (MIPS III)",
        clock_hz: 93_750_000,
        width: 320,
        height: 240,
        fps_num: 60_000,
        fps_den: 1_001,
        audio_hz: 48_000,
        audio_channels: 2,
        maturity: PlatformMaturity::CatalogOnly,
    },
    PlatformSpec {
        id: PlatformId::GameCube,
        name: "Nintendo GameCube",
        cpu: "IBM Gekko (PowerPC 750CXe)",
        clock_hz: 486_000_000,
        width: 640,
        height: 480,
        fps_num: 60_000,
        fps_den: 1_001,
        audio_hz: 48_000,
        audio_channels: 2,
        maturity: PlatformMaturity::CatalogOnly,
    },
    PlatformSpec {
        id: PlatformId::Wii,
        name: "Nintendo Wii",
        cpu: "IBM Broadway (PowerPC)",
        clock_hz: 729_000_000,
        width: 640,
        height: 480,
        fps_num: 60_000,
        fps_den: 1_001,
        audio_hz: 48_000,
        audio_channels: 2,
        maturity: PlatformMaturity::CatalogOnly,
    },
    PlatformSpec {
        id: PlatformId::GameBoy,
        name: "Game Boy",
        cpu: "Sharp SM83",
        clock_hz: 4_194_304,
        width: 160,
        height: 144,
        fps_num: 4_194_304,
        fps_den: 70_224,
        audio_hz: 48_000,
        audio_channels: 1,
        maturity: PlatformMaturity::Full,
    },
    PlatformSpec {
        id: PlatformId::GameBoyColor,
        name: "Game Boy Color",
        cpu: "Sharp SM83 (dual-speed)",
        clock_hz: 8_388_608,
        width: 160,
        height: 144,
        fps_num: 4_194_304,
        fps_den: 70_224,
        audio_hz: 48_000,
        audio_channels: 1,
        maturity: PlatformMaturity::Full,
    },
    PlatformSpec {
        id: PlatformId::VirtualBoy,
        name: "Virtual Boy",
        cpu: "NEC V810",
        clock_hz: 20_000_000,
        width: 384,
        height: 224,
        fps_num: 50_270,
        fps_den: 1_000,
        audio_hz: 41_700,
        audio_channels: 2,
        maturity: PlatformMaturity::CatalogOnly,
    },
    PlatformSpec {
        id: PlatformId::Gba,
        name: "Game Boy Advance",
        cpu: "ARM7TDMI",
        clock_hz: 16_777_216,
        width: 240,
        height: 160,
        fps_num: 16_777_216,
        fps_den: 280_896,
        audio_hz: 32_768,
        audio_channels: 1,
        maturity: PlatformMaturity::Full,
    },
    PlatformSpec {
        id: PlatformId::Nds,
        name: "Nintendo DS",
        cpu: "ARM946E-S + ARM7TDMI",
        clock_hz: 67_108_864,
        width: 256,
        height: 384,
        fps_num: 16_756_991,
        fps_den: 280_896,
        audio_hz: 32_768,
        audio_channels: 2,
        maturity: PlatformMaturity::CatalogOnly,
    },
    PlatformSpec {
        id: PlatformId::PcEngine,
        name: "PC Engine / TurboGrafx-16",
        cpu: "Hudson HuC6280",
        clock_hz: 7_159_090,
        width: 256,
        height: 224,
        fps_num: 60_000,
        fps_den: 1_001,
        audio_hz: 48_000,
        audio_channels: 2,
        maturity: PlatformMaturity::CatalogOnly,
    },
    PlatformSpec {
        id: PlatformId::PcEngineCd,
        name: "PC Engine CD",
        cpu: "Hudson HuC6280",
        clock_hz: 7_159_090,
        width: 256,
        height: 224,
        fps_num: 60_000,
        fps_den: 1_001,
        audio_hz: 44_100,
        audio_channels: 2,
        maturity: PlatformMaturity::CatalogOnly,
    },
    PlatformSpec {
        id: PlatformId::NeoGeo,
        name: "Neo Geo AES / MVS",
        cpu: "Motorola 68000",
        clock_hz: 12_000_000,
        width: 320,
        height: 224,
        fps_num: 59_186,
        fps_den: 1_000,
        audio_hz: 48_000,
        audio_channels: 2,
        maturity: PlatformMaturity::CatalogOnly,
    },
    PlatformSpec {
        id: PlatformId::NeoGeoPocket,
        name: "Neo Geo Pocket",
        cpu: "Toshiba TLCS-900H",
        clock_hz: 6_144_000,
        width: 160,
        height: 152,
        fps_num: 60,
        fps_den: 1,
        audio_hz: 48_000,
        audio_channels: 2,
        maturity: PlatformMaturity::CatalogOnly,
    },
    PlatformSpec {
        id: PlatformId::WonderSwan,
        name: "WonderSwan",
        cpu: "NEC V30 MZ",
        clock_hz: 3_072_000,
        width: 224,
        height: 144,
        fps_num: 3_072_000,
        fps_den: 40_704,
        audio_hz: 24_000,
        audio_channels: 2,
        maturity: PlatformMaturity::CatalogOnly,
    },
    PlatformSpec {
        id: PlatformId::Ps1,
        name: "PlayStation",
        cpu: "LSI R3000A (MIPS I)",
        clock_hz: 33_868_800,
        width: 320,
        height: 240,
        fps_num: 60_000,
        fps_den: 1_001,
        audio_hz: 44_100,
        audio_channels: 2,
        maturity: PlatformMaturity::CatalogOnly,
    },
    PlatformSpec {
        id: PlatformId::Psp,
        name: "PlayStation Portable",
        cpu: "Allegrex (MIPS32 R2)",
        clock_hz: 333_000_000,
        width: 480,
        height: 272,
        fps_num: 60_000,
        fps_den: 1_001,
        audio_hz: 44_100,
        audio_channels: 2,
        maturity: PlatformMaturity::CatalogOnly,
    },
];
