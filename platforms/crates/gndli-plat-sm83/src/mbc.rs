// SPDX-License-Identifier: MIT OR Apache-2.0
//! Game Boy / Game Boy Color cartridge memory bank controllers (MBC0/1/3/5).

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use gndli_plat_sdk::PlatformError;

use crate::snap::{SnapCursor, fnv1a_64};

const MIN_ROM_SIZE: usize = 32 * 1024;
const MAX_ROM_SIZE: usize = 8 * 1024 * 1024;
const ROM_BANK_SIZE: usize = 16 * 1024;
const RAM_BANK_SIZE: usize = 8 * 1024;
const BASE_CLOCK_HZ: u32 = 4_194_304;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MbcKind {
    None,
    Mbc1,
    Mbc3,
    Mbc5,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct RtcRegs {
    seconds: u8,
    minutes: u8,
    hours: u8,
    days_lo: u8,
    days_hi: u8,
}

impl RtcRegs {
    fn write_snapshot(&self, out: &mut Vec<u8>) {
        out.push(self.seconds);
        out.push(self.minutes);
        out.push(self.hours);
        out.push(self.days_lo);
        out.push(self.days_hi);
    }

    fn read_snapshot(cur: &mut SnapCursor<'_>) -> Result<Self, PlatformError> {
        Ok(Self {
            seconds: cur.read_u8()? & 0x3F,
            minutes: cur.read_u8()? & 0x3F,
            hours: cur.read_u8()? & 0x1F,
            days_lo: cur.read_u8()?,
            days_hi: cur.read_u8()? & 0xC1,
        })
    }

    fn advance_one_second(&mut self) {
        self.seconds = (self.seconds + 1) & 0x3F;
        if self.seconds < 60 {
            return;
        }
        self.seconds = 0;
        self.minutes = (self.minutes + 1) & 0x3F;
        if self.minutes < 60 {
            return;
        }
        self.minutes = 0;
        self.hours = (self.hours + 1) & 0x1F;
        if self.hours < 24 {
            return;
        }
        self.hours = 0;
        let days = (u16::from(self.days_hi & 0x01) << 8) | u16::from(self.days_lo);
        let next = days + 1;
        if next >= 512 {
            self.days_lo = 0;
            self.days_hi = (self.days_hi & 0x40) | 0x80;
        } else {
            self.days_lo = next as u8;
            self.days_hi = (self.days_hi & 0xC0) | ((next >> 8) as u8 & 0x01);
        }
    }
}

struct CartConfig {
    kind: MbcKind,
    has_ram: bool,
    has_rtc: bool,
    has_rumble: bool,
}

fn decode_cart_type(code: u8) -> Result<CartConfig, PlatformError> {
    match code {
        0x00 => Ok(CartConfig {
            kind: MbcKind::None,
            has_ram: false,
            has_rtc: false,
            has_rumble: false,
        }),
        0x08 | 0x09 => Ok(CartConfig {
            kind: MbcKind::None,
            has_ram: true,
            has_rtc: false,
            has_rumble: false,
        }),
        0x01 => Ok(CartConfig {
            kind: MbcKind::Mbc1,
            has_ram: false,
            has_rtc: false,
            has_rumble: false,
        }),
        0x02 | 0x03 => Ok(CartConfig {
            kind: MbcKind::Mbc1,
            has_ram: true,
            has_rtc: false,
            has_rumble: false,
        }),
        0x0F => Ok(CartConfig {
            kind: MbcKind::Mbc3,
            has_ram: false,
            has_rtc: true,
            has_rumble: false,
        }),
        0x10 => Ok(CartConfig {
            kind: MbcKind::Mbc3,
            has_ram: true,
            has_rtc: true,
            has_rumble: false,
        }),
        0x11 => Ok(CartConfig {
            kind: MbcKind::Mbc3,
            has_ram: false,
            has_rtc: false,
            has_rumble: false,
        }),
        0x12 | 0x13 => Ok(CartConfig {
            kind: MbcKind::Mbc3,
            has_ram: true,
            has_rtc: false,
            has_rumble: false,
        }),
        0x19 => Ok(CartConfig {
            kind: MbcKind::Mbc5,
            has_ram: false,
            has_rtc: false,
            has_rumble: false,
        }),
        0x1A | 0x1B => Ok(CartConfig {
            kind: MbcKind::Mbc5,
            has_ram: true,
            has_rtc: false,
            has_rumble: false,
        }),
        0x1C => Ok(CartConfig {
            kind: MbcKind::Mbc5,
            has_ram: false,
            has_rtc: false,
            has_rumble: true,
        }),
        0x1D | 0x1E => Ok(CartConfig {
            kind: MbcKind::Mbc5,
            has_ram: true,
            has_rtc: false,
            has_rumble: true,
        }),
        other => Err(PlatformError::UnsupportedMapper(u16::from(other))),
    }
}

fn decode_ram_size(code: u8, has_ram: bool) -> Result<usize, PlatformError> {
    let declared = match code {
        0x00 => 0,
        0x01 => 2 * 1024,
        0x02 => 8 * 1024,
        0x03 => 32 * 1024,
        0x04 => 128 * 1024,
        0x05 => 64 * 1024,
        other => {
            return Err(PlatformError::InvalidRom(format!(
                "unknown Game Boy cartridge RAM size code 0x{other:02X}"
            )));
        }
    };
    if declared > 0 {
        Ok(declared)
    } else if has_ram {
        Ok(RAM_BANK_SIZE)
    } else {
        Ok(0)
    }
}

/// Cartridge mutable state decoded from a snapshot (excluding ROM payload).
pub(crate) struct CartridgeState {
    cart_type: u8,
    ram: Vec<u8>,
    ram_enabled: bool,
    rom_bank_lo: u8,
    bank_hi: u8,
    banking_mode: u8,
    ram_or_rtc_sel: u8,
    rtc_latch_prev: u8,
    rtc_live: RtcRegs,
    rtc_latched: RtcRegs,
    rtc_cycle_acc: u32,
}

/// Loaded Game Boy / Game Boy Color cartridge and MBC banking state.
#[derive(Debug, Clone)]
pub(crate) struct Cartridge {
    rom: Vec<u8>,
    rom_hash: u64,
    rom_banks: usize,
    cart_type: u8,
    kind: MbcKind,
    has_rtc: bool,
    has_rumble: bool,
    ram: Vec<u8>,
    ram_enabled: bool,
    rom_bank_lo: u8,
    bank_hi: u8,
    banking_mode: u8,
    ram_or_rtc_sel: u8,
    rtc_latch_prev: u8,
    rtc_live: RtcRegs,
    rtc_latched: RtcRegs,
    rtc_cycle_acc: u32,
}

impl Cartridge {
    /// Creates an empty zero-filled 32 KiB ROM-only cartridge.
    pub(crate) fn empty() -> Self {
        let rom = vec![0u8; MIN_ROM_SIZE];
        let rom_hash = fnv1a_64(&rom);
        Self {
            rom,
            rom_hash,
            rom_banks: 2,
            cart_type: 0x00,
            kind: MbcKind::None,
            has_rtc: false,
            has_rumble: false,
            ram: Vec::new(),
            ram_enabled: false,
            rom_bank_lo: 1,
            bank_hi: 0,
            banking_mode: 0,
            ram_or_rtc_sel: 0,
            rtc_latch_prev: 0xFF,
            rtc_live: RtcRegs::default(),
            rtc_latched: RtcRegs::default(),
            rtc_cycle_acc: 0,
        }
    }

    /// Validates and loads a ROM slice (up to 8 MiB, zero-padded to at least 32 KiB).
    pub(crate) fn load(&mut self, rom: &[u8]) -> Result<(), PlatformError> {
        if rom.is_empty() {
            return Err(PlatformError::InvalidRom(String::from("DMG ROM is empty")));
        }
        if rom.len() > MAX_ROM_SIZE {
            return Err(PlatformError::InvalidRom(format!(
                "DMG ROM exceeds maximum size of {MAX_ROM_SIZE} bytes, got {}",
                rom.len()
            )));
        }
        let cart_type = if rom.len() > 0x0147 {
            rom[0x0147]
        } else {
            0x00
        };
        let cfg = decode_cart_type(cart_type)?;
        let ram_code = if rom.len() > 0x0149 {
            rom[0x0149]
        } else {
            0x00
        };
        let ram_size = decode_ram_size(ram_code, cfg.has_ram)?;

        let padded_len = if rom.len() <= MIN_ROM_SIZE {
            MIN_ROM_SIZE
        } else {
            rom.len().next_multiple_of(ROM_BANK_SIZE)
        };
        let mut buf = vec![0u8; padded_len];
        buf[..rom.len()].copy_from_slice(rom);
        let rom_hash = fnv1a_64(&buf);

        self.rom_banks = (padded_len / ROM_BANK_SIZE).max(2);
        self.rom = buf;
        self.rom_hash = rom_hash;
        self.cart_type = cart_type;
        self.kind = cfg.kind;
        self.has_rtc = cfg.has_rtc;
        self.has_rumble = cfg.has_rumble;
        self.ram = vec![0u8; ram_size];
        self.reset();
        Ok(())
    }

    /// Resets banking registers, external RAM, and RTC state.
    pub(crate) fn reset(&mut self) {
        self.ram.fill(0);
        self.ram_enabled = false;
        self.rom_bank_lo = 1;
        self.bank_hi = 0;
        self.banking_mode = 0;
        self.ram_or_rtc_sel = 0;
        self.rtc_latch_prev = 0xFF;
        self.rtc_live = RtcRegs::default();
        self.rtc_latched = RtcRegs::default();
        self.rtc_cycle_acc = 0;
    }

    /// Returns the FNV-1a digest of the loaded (padded) ROM.
    pub(crate) const fn rom_hash(&self) -> u64 {
        self.rom_hash
    }

    /// Advances the MBC3 RTC counter by `base_dots` ticks at 4,194,304 Hz.
    pub(crate) fn tick_rtc(&mut self, base_dots: u32) {
        if !self.has_rtc || (self.rtc_live.days_hi & 0x40) != 0 {
            return;
        }
        self.rtc_cycle_acc = self.rtc_cycle_acc.saturating_add(base_dots);
        while self.rtc_cycle_acc >= BASE_CLOCK_HZ {
            self.rtc_cycle_acc -= BASE_CLOCK_HZ;
            self.rtc_live.advance_one_second();
        }
    }

    /// Reads a byte from ROM space (`0x0000..=0x7FFF`).
    pub(crate) fn read_rom(&self, addr: u16) -> u8 {
        let in_bank = usize::from(addr & 0x3FFF);
        let bank = if addr < 0x4000 {
            match self.kind {
                MbcKind::Mbc1 if self.banking_mode == 1 => {
                    (usize::from(self.bank_hi) << 5) % self.rom_banks
                }
                MbcKind::None | MbcKind::Mbc1 | MbcKind::Mbc3 | MbcKind::Mbc5 => 0,
            }
        } else {
            let raw_bank = match self.kind {
                MbcKind::None => 1,
                MbcKind::Mbc1 => {
                    let lo = if self.rom_bank_lo == 0 {
                        1
                    } else {
                        self.rom_bank_lo
                    };
                    (usize::from(self.bank_hi) << 5) | usize::from(lo)
                }
                MbcKind::Mbc3 => {
                    let lo = self.rom_bank_lo & 0x7F;
                    usize::from(if lo == 0 { 1 } else { lo })
                }
                MbcKind::Mbc5 => (usize::from(self.bank_hi) << 8) | usize::from(self.rom_bank_lo),
            };
            raw_bank % self.rom_banks
        };
        self.rom[bank * ROM_BANK_SIZE + in_bank]
    }

    /// Handles a control write to ROM space (`0x0000..=0x7FFF`).
    pub(crate) fn write_rom(&mut self, addr: u16, val: u8) {
        match self.kind {
            MbcKind::None => {}
            MbcKind::Mbc1 => match addr {
                0x0000..=0x1FFF => self.ram_enabled = (val & 0x0F) == 0x0A,
                0x2000..=0x3FFF => self.rom_bank_lo = val & 0x1F,
                0x4000..=0x5FFF => self.bank_hi = val & 0x03,
                _ => self.banking_mode = val & 0x01,
            },
            MbcKind::Mbc3 => match addr {
                0x0000..=0x1FFF => self.ram_enabled = (val & 0x0F) == 0x0A,
                0x2000..=0x3FFF => {
                    let bank = val & 0x7F;
                    self.rom_bank_lo = if bank == 0 { 1 } else { bank };
                }
                0x4000..=0x5FFF => self.ram_or_rtc_sel = val,
                _ => {
                    if self.has_rtc && self.rtc_latch_prev == 0x00 && val == 0x01 {
                        self.rtc_latched = self.rtc_live;
                    }
                    self.rtc_latch_prev = val;
                }
            },
            MbcKind::Mbc5 => match addr {
                0x0000..=0x1FFF => self.ram_enabled = (val & 0x0F) == 0x0A,
                0x2000..=0x2FFF => self.rom_bank_lo = val,
                0x3000..=0x3FFF => self.bank_hi = val & 0x01,
                0x4000..=0x5FFF => {
                    let mask = if self.has_rumble { 0x07 } else { 0x0F };
                    self.ram_or_rtc_sel = val & mask;
                }
                _ => {}
            },
        }
    }

    /// Reads a byte from external RAM or RTC space (`0xA000..=0xBFFF`).
    pub(crate) fn read_ram(&self, addr: u16) -> u8 {
        let offset = usize::from(addr.wrapping_sub(0xA000));
        match self.kind {
            MbcKind::None => self.read_ram_bank(0, offset),
            MbcKind::Mbc1 => {
                if !self.ram_enabled {
                    return 0xFF;
                }
                let bank = if self.banking_mode == 1 {
                    usize::from(self.bank_hi)
                } else {
                    0
                };
                self.read_ram_bank(bank, offset)
            }
            MbcKind::Mbc3 => {
                if !self.ram_enabled {
                    return 0xFF;
                }
                match self.ram_or_rtc_sel {
                    0x00..=0x07 => self.read_ram_bank(usize::from(self.ram_or_rtc_sel), offset),
                    0x08 if self.has_rtc => self.rtc_latched.seconds,
                    0x09 if self.has_rtc => self.rtc_latched.minutes,
                    0x0A if self.has_rtc => self.rtc_latched.hours,
                    0x0B if self.has_rtc => self.rtc_latched.days_lo,
                    0x0C if self.has_rtc => self.rtc_latched.days_hi,
                    _ => 0xFF,
                }
            }
            MbcKind::Mbc5 => {
                if !self.ram_enabled {
                    return 0xFF;
                }
                self.read_ram_bank(usize::from(self.ram_or_rtc_sel), offset)
            }
        }
    }

    /// Writes a byte to external RAM or RTC space (`0xA000..=0xBFFF`).
    pub(crate) fn write_ram(&mut self, addr: u16, val: u8) {
        let offset = usize::from(addr.wrapping_sub(0xA000));
        match self.kind {
            MbcKind::None => self.write_ram_bank(0, offset, val),
            MbcKind::Mbc1 => {
                if !self.ram_enabled {
                    return;
                }
                let bank = if self.banking_mode == 1 {
                    usize::from(self.bank_hi)
                } else {
                    0
                };
                self.write_ram_bank(bank, offset, val);
            }
            MbcKind::Mbc3 => {
                if !self.ram_enabled {
                    return;
                }
                match self.ram_or_rtc_sel {
                    0x00..=0x07 => {
                        self.write_ram_bank(usize::from(self.ram_or_rtc_sel), offset, val);
                    }
                    0x08 if self.has_rtc => {
                        self.rtc_live.seconds = val & 0x3F;
                        self.rtc_cycle_acc = 0;
                    }
                    0x09 if self.has_rtc => self.rtc_live.minutes = val & 0x3F,
                    0x0A if self.has_rtc => self.rtc_live.hours = val & 0x1F,
                    0x0B if self.has_rtc => self.rtc_live.days_lo = val,
                    0x0C if self.has_rtc => self.rtc_live.days_hi = val & 0xC1,
                    _ => {}
                }
            }
            MbcKind::Mbc5 => {
                if !self.ram_enabled {
                    return;
                }
                self.write_ram_bank(usize::from(self.ram_or_rtc_sel), offset, val);
            }
        }
    }

    /// Appends mutable cartridge state (excluding ROM) to `out`.
    pub(crate) fn write_snapshot(&self, out: &mut Vec<u8>) {
        out.push(self.cart_type);
        out.extend_from_slice(&(self.ram.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.ram);
        out.push(u8::from(self.ram_enabled));
        out.push(self.rom_bank_lo);
        out.push(self.bank_hi);
        out.push(self.banking_mode);
        out.push(self.ram_or_rtc_sel);
        out.push(self.rtc_latch_prev);
        self.rtc_live.write_snapshot(out);
        self.rtc_latched.write_snapshot(out);
        out.extend_from_slice(&self.rtc_cycle_acc.to_le_bytes());
    }

    /// Decodes and validates mutable cartridge state against the currently loaded ROM.
    pub(crate) fn read_snapshot(
        &self,
        cur: &mut SnapCursor<'_>,
    ) -> Result<CartridgeState, PlatformError> {
        let cart_type = cur.read_u8()?;
        if cart_type != self.cart_type {
            return Err(PlatformError::InvalidSnapshot(
                "snapshot cartridge type mismatch",
            ));
        }
        let ram_len = cur.read_u32()? as usize;
        if ram_len != self.ram.len() {
            return Err(PlatformError::InvalidSnapshot(
                "snapshot cartridge RAM length mismatch",
            ));
        }
        let mut ram = vec![0u8; ram_len];
        cur.read_into(&mut ram)?;
        let ram_enabled = cur.read_bool()?;
        let rom_bank_lo = cur.read_u8()?;
        let bank_hi = cur.read_u8()?;
        let banking_mode = cur.read_u8()? & 0x01;
        let ram_or_rtc_sel = cur.read_u8()?;
        let rtc_latch_prev = cur.read_u8()?;
        let rtc_live = RtcRegs::read_snapshot(cur)?;
        let rtc_latched = RtcRegs::read_snapshot(cur)?;
        let rtc_cycle_acc = cur.read_u32()?;
        Ok(CartridgeState {
            cart_type,
            ram,
            ram_enabled,
            rom_bank_lo,
            bank_hi,
            banking_mode,
            ram_or_rtc_sel,
            rtc_latch_prev,
            rtc_live,
            rtc_latched,
            rtc_cycle_acc,
        })
    }

    /// Applies a previously validated [`CartridgeState`].
    pub(crate) fn apply_snapshot(&mut self, state: CartridgeState) {
        self.cart_type = state.cart_type;
        self.ram = state.ram;
        self.ram_enabled = state.ram_enabled;
        self.rom_bank_lo = state.rom_bank_lo;
        self.bank_hi = state.bank_hi;
        self.banking_mode = state.banking_mode;
        self.ram_or_rtc_sel = state.ram_or_rtc_sel;
        self.rtc_latch_prev = state.rtc_latch_prev;
        self.rtc_live = state.rtc_live;
        self.rtc_latched = state.rtc_latched;
        self.rtc_cycle_acc = state.rtc_cycle_acc;
    }

    fn read_ram_bank(&self, bank: usize, offset: usize) -> u8 {
        if self.ram.is_empty() {
            return 0xFF;
        }
        let idx = self.ram_index(bank, offset);
        self.ram[idx]
    }

    fn write_ram_bank(&mut self, bank: usize, offset: usize, val: u8) {
        if self.ram.is_empty() {
            return;
        }
        let idx = self.ram_index(bank, offset);
        self.ram[idx] = val;
    }

    fn ram_index(&self, bank: usize, offset: usize) -> usize {
        if self.ram.len() < RAM_BANK_SIZE {
            offset % self.ram.len()
        } else {
            let banks = self.ram.len() / RAM_BANK_SIZE;
            (bank % banks) * RAM_BANK_SIZE + offset
        }
    }
}
