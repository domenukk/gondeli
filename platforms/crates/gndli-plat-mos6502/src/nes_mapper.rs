// SPDX-License-Identifier: MIT OR Apache-2.0
//! NES cartridge mappers: NROM (0), MMC1 (1), UxROM (2), CNROM (3), and MMC3 (4).

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use gndli_plat_loaders::InesInfo;
use gndli_plat_sdk::PlatformError;

pub(crate) const PRG_RAM_SIZE: usize = 8_192;
const CHR_RAM_SIZE: usize = 8_192;

/// Nametable mirroring arrangement exposed by the cartridge mapper.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Mirroring {
    /// Horizontal arrangement (vertical mirroring of `$2000/$2400` and `$2800/$2C00`).
    Horizontal = 0,
    /// Vertical arrangement (horizontal mirroring of `$2000/$2800` and `$2400/$2C00`).
    Vertical = 1,
    /// Single-screen mirroring bound to the lower 1 KiB nametable.
    SingleLower = 2,
    /// Single-screen mirroring bound to the upper 1 KiB nametable.
    SingleUpper = 3,
    /// Four independent 1 KiB nametables.
    FourScreen = 4,
}

impl Mirroring {
    pub(crate) fn from_u8(v: u8) -> Result<Self, PlatformError> {
        match v {
            0 => Ok(Self::Horizontal),
            1 => Ok(Self::Vertical),
            2 => Ok(Self::SingleLower),
            3 => Ok(Self::SingleUpper),
            4 => Ok(Self::FourScreen),
            _ => Err(PlatformError::InvalidSnapshot("invalid NES mirroring mode")),
        }
    }

    /// Maps a PPU nametable address (`0x2000..=0x3EFF`) into a `0..4096` VRAM index.
    #[must_use]
    pub(crate) const fn map_nametable(self, addr: u16) -> usize {
        let off = (addr as usize) & 0x0FFF;
        let table = off >> 10;
        let inner = off & 0x03FF;
        let bank = match self {
            Self::Horizontal => table >> 1,
            Self::Vertical => table & 1,
            Self::SingleLower => 0,
            Self::SingleUpper => 1,
            Self::FourScreen => table,
        };
        (bank << 10) | inner
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum MapperKind {
    Nrom = 0,
    Mmc1 = 1,
    UxRom = 2,
    CnRom = 3,
    Mmc3 = 4,
}

impl MapperKind {
    fn from_ines(id: u16) -> Result<Self, PlatformError> {
        match id {
            0 => Ok(Self::Nrom),
            1 => Ok(Self::Mmc1),
            2 => Ok(Self::UxRom),
            3 => Ok(Self::CnRom),
            4 => Ok(Self::Mmc3),
            other => Err(PlatformError::UnsupportedMapper(other)),
        }
    }

    fn from_u8(v: u8) -> Result<Self, PlatformError> {
        Self::from_ines(u16::from(v))
            .map_err(|_| PlatformError::InvalidSnapshot("invalid NES mapper kind"))
    }
}

/// Cartridge mapper backing PRG-ROM, PRG-RAM, CHR-ROM/RAM, mirroring, and IRQ.
#[derive(Debug, Clone)]
pub(crate) struct NesMapper {
    kind: MapperKind,
    prg_rom: Vec<u8>,
    chr: Vec<u8>,
    chr_is_ram: bool,
    pub(crate) prg_ram: [u8; PRG_RAM_SIZE],
    base_mirroring: Mirroring,
    mirroring: Mirroring,
    prg_hash: u64,
    // MMC1 state
    mmc1_shift: u8,
    mmc1_count: u8,
    mmc1_ctrl: u8,
    mmc1_chr0: u8,
    mmc1_chr1: u8,
    mmc1_prg: u8,
    // UxROM / CNROM state
    ux_prg_bank: u8,
    cn_chr_bank: u8,
    // MMC3 state
    mmc3_select: u8,
    mmc3_regs: [u8; 8],
    mmc3_ram_enable: bool,
    mmc3_ram_write_protect: bool,
    mmc3_irq_latch: u8,
    mmc3_irq_counter: u8,
    mmc3_irq_reload: bool,
    mmc3_irq_enabled: bool,
    mmc3_irq_pending: bool,
}

impl NesMapper {
    pub(crate) fn new_default_nrom() -> Self {
        let mut prg_rom = vec![0xEAu8; 16_384];
        prg_rom[0] = 0x4C;
        prg_rom[1] = 0x00;
        prg_rom[2] = 0x80;
        prg_rom[0x3FFC] = 0x00;
        prg_rom[0x3FFD] = 0x80;
        let prg_hash = fnv1a_64(&prg_rom);
        Self::build(
            MapperKind::Nrom,
            prg_rom,
            vec![0u8; CHR_RAM_SIZE],
            true,
            Mirroring::Horizontal,
            prg_hash,
        )
    }

    pub(crate) fn from_raw_prg(prg: &[u8]) -> Result<Self, PlatformError> {
        if prg.len() != 16_384 && prg.len() != 32_768 {
            return Err(PlatformError::InvalidRom(format!(
                "NROM PRG-ROM must be 16384 or 32768 bytes, got {}",
                prg.len()
            )));
        }
        let prg_rom = prg.to_vec();
        let prg_hash = fnv1a_64(&prg_rom);
        Ok(Self::build(
            MapperKind::Nrom,
            prg_rom,
            vec![0u8; CHR_RAM_SIZE],
            true,
            Mirroring::Horizontal,
            prg_hash,
        ))
    }

    pub(crate) fn from_ines(
        info: &InesInfo,
        prg: &[u8],
        chr: &[u8],
    ) -> Result<Self, PlatformError> {
        let kind = MapperKind::from_ines(info.mapper)?;
        if prg.is_empty() {
            return Err(PlatformError::InvalidRom(String::from(
                "iNES PRG-ROM is empty",
            )));
        }
        if kind == MapperKind::Mmc3 && prg.len() < 16_384 {
            return Err(PlatformError::InvalidRom(format!(
                "MMC3 requires at least 16384 bytes of PRG-ROM, got {}",
                prg.len()
            )));
        }
        let chr_is_ram = chr.is_empty();
        let chr_buf = if chr_is_ram {
            vec![0u8; CHR_RAM_SIZE]
        } else {
            chr.to_vec()
        };
        let base_mirroring = if info.four_screen {
            Mirroring::FourScreen
        } else if info.vertical_mirroring {
            Mirroring::Vertical
        } else {
            Mirroring::Horizontal
        };
        let prg_rom = prg.to_vec();
        let prg_hash = if chr_is_ram {
            fnv1a_64(&prg_rom)
        } else {
            let mut hash = fnv1a_64(&prg_rom);
            for &b in &chr_buf {
                hash ^= u64::from(b);
                hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
            }
            hash
        };
        Ok(Self::build(
            kind,
            prg_rom,
            chr_buf,
            chr_is_ram,
            base_mirroring,
            prg_hash,
        ))
    }

    fn build(
        kind: MapperKind,
        prg_rom: Vec<u8>,
        chr: Vec<u8>,
        chr_is_ram: bool,
        base_mirroring: Mirroring,
        prg_hash: u64,
    ) -> Self {
        let mut m = Self {
            kind,
            prg_rom,
            chr,
            chr_is_ram,
            prg_ram: [0u8; PRG_RAM_SIZE],
            base_mirroring,
            mirroring: base_mirroring,
            prg_hash,
            mmc1_shift: 0,
            mmc1_count: 0,
            mmc1_ctrl: 0x0C,
            mmc1_chr0: 0,
            mmc1_chr1: 0,
            mmc1_prg: 0,
            ux_prg_bank: 0,
            cn_chr_bank: 0,
            mmc3_select: 0,
            mmc3_regs: [0; 8],
            mmc3_ram_enable: true,
            mmc3_ram_write_protect: false,
            mmc3_irq_latch: 0,
            mmc3_irq_counter: 0,
            mmc3_irq_reload: false,
            mmc3_irq_enabled: false,
            mmc3_irq_pending: false,
        };
        m.reset();
        m
    }

    pub(crate) fn reset(&mut self) {
        self.prg_ram.fill(0);
        if self.chr_is_ram {
            self.chr.fill(0);
        }
        self.mirroring = self.base_mirroring;
        self.mmc1_shift = 0;
        self.mmc1_count = 0;
        self.mmc1_ctrl = 0x0C;
        self.mmc1_chr0 = 0;
        self.mmc1_chr1 = 0;
        self.mmc1_prg = 0;
        self.ux_prg_bank = 0;
        self.cn_chr_bank = 0;
        self.mmc3_select = 0;
        self.mmc3_regs = [0; 8];
        self.mmc3_ram_enable = true;
        self.mmc3_ram_write_protect = false;
        self.mmc3_irq_latch = 0;
        self.mmc3_irq_counter = 0;
        self.mmc3_irq_reload = false;
        self.mmc3_irq_enabled = false;
        self.mmc3_irq_pending = false;
    }

    pub(crate) const fn mirroring(&self) -> Mirroring {
        self.mirroring
    }

    pub(crate) const fn prg_hash(&self) -> u64 {
        self.prg_hash
    }

    pub(crate) const fn irq_pending(&self) -> bool {
        self.mmc3_irq_pending
    }

    pub(crate) fn clock_scanline_irq(&mut self) {
        if self.kind != MapperKind::Mmc3 {
            return;
        }
        let prev = self.mmc3_irq_counter;
        if self.mmc3_irq_counter == 0 || self.mmc3_irq_reload {
            self.mmc3_irq_counter = self.mmc3_irq_latch;
            self.mmc3_irq_reload = false;
        } else {
            self.mmc3_irq_counter -= 1;
        }
        if (prev > 0 || self.mmc3_irq_latch == 0)
            && self.mmc3_irq_counter == 0
            && self.mmc3_irq_enabled
        {
            self.mmc3_irq_pending = true;
        }
    }

    fn read_prg_16k(&self, bank: usize, offset: usize) -> u8 {
        let bank_count = (self.prg_rom.len() / 16_384).max(1);
        let idx = (bank % bank_count) * 16_384 + (offset & 0x3FFF);
        self.prg_rom[idx % self.prg_rom.len()]
    }

    fn read_prg_8k(&self, bank: usize, offset: usize) -> u8 {
        let bank_count = (self.prg_rom.len() / 8_192).max(1);
        let idx = (bank % bank_count) * 8_192 + (offset & 0x1FFF);
        self.prg_rom[idx % self.prg_rom.len()]
    }

    pub(crate) fn cpu_read(&self, addr: u16) -> u8 {
        match addr {
            0x6000..=0x7FFF => {
                if self.kind == MapperKind::Mmc3 && !self.mmc3_ram_enable {
                    0
                } else {
                    self.prg_ram[(addr - 0x6000) as usize]
                }
            }
            0x8000..=0xFFFF => {
                let off = (addr - 0x8000) as usize;
                match self.kind {
                    MapperKind::Nrom | MapperKind::CnRom => self.prg_rom[off % self.prg_rom.len()],
                    MapperKind::UxRom => {
                        let last = (self.prg_rom.len() / 16_384).saturating_sub(1);
                        if addr < 0xC000 {
                            self.read_prg_16k(usize::from(self.ux_prg_bank), off)
                        } else {
                            self.read_prg_16k(last, off)
                        }
                    }
                    MapperKind::Mmc1 => {
                        let mode = (self.mmc1_ctrl >> 2) & 0x03;
                        let bank = usize::from(self.mmc1_prg & 0x0F);
                        let last = (self.prg_rom.len() / 16_384).saturating_sub(1);
                        match mode {
                            0 | 1 => {
                                let bank_32 = (bank & !1) * 16_384;
                                self.prg_rom[(bank_32 + off) % self.prg_rom.len()]
                            }
                            2 => {
                                if addr < 0xC000 {
                                    self.read_prg_16k(0, off)
                                } else {
                                    self.read_prg_16k(bank, off)
                                }
                            }
                            _ => {
                                if addr < 0xC000 {
                                    self.read_prg_16k(bank, off)
                                } else {
                                    self.read_prg_16k(last, off)
                                }
                            }
                        }
                    }
                    MapperKind::Mmc3 => {
                        let count = (self.prg_rom.len() / 8_192).max(2);
                        let second_last = count - 2;
                        let last = count - 1;
                        let r6 = usize::from(self.mmc3_regs[6] & 0x3F);
                        let r7 = usize::from(self.mmc3_regs[7] & 0x3F);
                        let prg_mode = (self.mmc3_select & 0x40) != 0;
                        let slot = off >> 13;
                        let bank = match (prg_mode, slot) {
                            (false, 0) => r6,
                            (false, 1) | (true, 1) => r7,
                            (false, 2) | (true, 0) => second_last,
                            (true, 2) => r6,
                            _ => last,
                        };
                        self.read_prg_8k(bank, off)
                    }
                }
            }
            _ => 0,
        }
    }

    pub(crate) fn cpu_write(&mut self, addr: u16, val: u8) {
        match addr {
            0x6000..=0x7FFF => {
                if self.kind == MapperKind::Mmc3
                    && (!self.mmc3_ram_enable || self.mmc3_ram_write_protect)
                {
                    return;
                }
                self.prg_ram[(addr - 0x6000) as usize] = val;
            }
            0x8000..=0xFFFF => match self.kind {
                MapperKind::Nrom => {}
                MapperKind::UxRom => self.ux_prg_bank = val,
                MapperKind::CnRom => self.cn_chr_bank = val,
                MapperKind::Mmc1 => self.write_mmc1(addr, val),
                MapperKind::Mmc3 => self.write_mmc3(addr, val),
            },
            _ => {}
        }
    }

    fn write_mmc1(&mut self, addr: u16, val: u8) {
        if (val & 0x80) != 0 {
            self.mmc1_shift = 0;
            self.mmc1_count = 0;
            self.mmc1_ctrl |= 0x0C;
            return;
        }
        self.mmc1_shift |= (val & 1) << self.mmc1_count;
        self.mmc1_count += 1;
        if self.mmc1_count < 5 {
            return;
        }
        let latched = self.mmc1_shift & 0x1F;
        self.mmc1_shift = 0;
        self.mmc1_count = 0;
        match addr {
            0x8000..=0x9FFF => {
                self.mmc1_ctrl = latched;
                self.mirroring = match latched & 0x03 {
                    0 => Mirroring::SingleLower,
                    1 => Mirroring::SingleUpper,
                    2 => Mirroring::Vertical,
                    _ => Mirroring::Horizontal,
                };
            }
            0xA000..=0xBFFF => self.mmc1_chr0 = latched,
            0xC000..=0xDFFF => self.mmc1_chr1 = latched,
            _ => self.mmc1_prg = latched,
        }
    }

    fn write_mmc3(&mut self, addr: u16, val: u8) {
        let even = (addr & 1) == 0;
        match addr {
            0x8000..=0x9FFF => {
                if even {
                    self.mmc3_select = val;
                } else {
                    let target = usize::from(self.mmc3_select & 0x07);
                    self.mmc3_regs[target] = val;
                }
            }
            0xA000..=0xBFFF => {
                if even {
                    if self.base_mirroring != Mirroring::FourScreen {
                        self.mirroring = if (val & 1) == 0 {
                            Mirroring::Vertical
                        } else {
                            Mirroring::Horizontal
                        };
                    }
                } else {
                    self.mmc3_ram_write_protect = (val & 0x40) != 0;
                    self.mmc3_ram_enable = (val & 0x80) != 0;
                }
            }
            0xC000..=0xDFFF => {
                if even {
                    self.mmc3_irq_latch = val;
                } else {
                    self.mmc3_irq_reload = true;
                }
            }
            _ => {
                if even {
                    self.mmc3_irq_enabled = false;
                    self.mmc3_irq_pending = false;
                } else {
                    self.mmc3_irq_enabled = true;
                }
            }
        }
    }

    fn map_chr(&self, addr: u16) -> usize {
        let a = (addr as usize) & 0x1FFF;
        let len = self.chr.len().max(1);
        match self.kind {
            MapperKind::Nrom | MapperKind::UxRom => a % len,
            MapperKind::CnRom => (usize::from(self.cn_chr_bank) * 8_192 + a) % len,
            MapperKind::Mmc1 => {
                if (self.mmc1_ctrl & 0x10) == 0 {
                    let bank = usize::from(self.mmc1_chr0 & 0x1E);
                    (bank * 4_096 + a) % len
                } else if a < 0x1000 {
                    (usize::from(self.mmc1_chr0) * 4_096 + a) % len
                } else {
                    (usize::from(self.mmc1_chr1) * 4_096 + (a & 0x0FFF)) % len
                }
            }
            MapperKind::Mmc3 => {
                let invert = (self.mmc3_select & 0x80) != 0;
                let eff = if invert { a ^ 0x1000 } else { a };
                let r0 = usize::from(self.mmc3_regs[0] & 0xFE);
                let r1 = usize::from(self.mmc3_regs[1] & 0xFE);
                let r2 = usize::from(self.mmc3_regs[2]);
                let r3 = usize::from(self.mmc3_regs[3]);
                let r4 = usize::from(self.mmc3_regs[4]);
                let r5 = usize::from(self.mmc3_regs[5]);
                let bank_1k = match eff >> 10 {
                    0 => r0,
                    1 => r0 + 1,
                    2 => r1,
                    3 => r1 + 1,
                    4 => r2,
                    5 => r3,
                    6 => r4,
                    _ => r5,
                };
                (bank_1k * 1_024 + (eff & 0x03FF)) % len
            }
        }
    }

    pub(crate) fn ppu_read(&self, addr: u16) -> u8 {
        let idx = self.map_chr(addr);
        self.chr[idx]
    }

    pub(crate) fn ppu_write(&mut self, addr: u16, val: u8) {
        if self.chr_is_ram {
            let idx = self.map_chr(addr);
            self.chr[idx] = val;
        }
    }

    pub(crate) fn encode_state(&self, out: &mut Vec<u8>) {
        out.push(self.kind as u8);
        out.push(self.mirroring as u8);
        out.extend_from_slice(&self.prg_ram);
        out.push(u8::from(self.chr_is_ram));
        if self.chr_is_ram {
            out.extend_from_slice(&(self.chr.len() as u32).to_le_bytes());
            out.extend_from_slice(&self.chr);
        }
        out.extend_from_slice(&[
            self.mmc1_shift,
            self.mmc1_count,
            self.mmc1_ctrl,
            self.mmc1_chr0,
            self.mmc1_chr1,
            self.mmc1_prg,
            self.ux_prg_bank,
            self.cn_chr_bank,
            self.mmc3_select,
        ]);
        out.extend_from_slice(&self.mmc3_regs);
        out.extend_from_slice(&[
            u8::from(self.mmc3_ram_enable),
            u8::from(self.mmc3_ram_write_protect),
            self.mmc3_irq_latch,
            self.mmc3_irq_counter,
            u8::from(self.mmc3_irq_reload),
            u8::from(self.mmc3_irq_enabled),
            u8::from(self.mmc3_irq_pending),
        ]);
    }

    pub(crate) fn decode_state(
        &mut self,
        data: &[u8],
        pos: &mut usize,
    ) -> Result<(), PlatformError> {
        let kind = MapperKind::from_u8(take_u8(data, pos)?)?;
        if kind != self.kind {
            return Err(PlatformError::InvalidSnapshot("NES mapper kind mismatch"));
        }
        self.mirroring = Mirroring::from_u8(take_u8(data, pos)?)?;
        let prg_ram = take_slice(data, pos, PRG_RAM_SIZE)?;
        self.prg_ram.copy_from_slice(prg_ram);
        let chr_is_ram = take_u8(data, pos)? != 0;
        if chr_is_ram != self.chr_is_ram {
            return Err(PlatformError::InvalidSnapshot("NES CHR-RAM flag mismatch"));
        }
        if chr_is_ram {
            let chr_len = usize::try_from(take_u32(data, pos)?)
                .map_err(|_| PlatformError::InvalidSnapshot("NES CHR-RAM size overflow"))?;
            if chr_len != self.chr.len() {
                return Err(PlatformError::InvalidSnapshot(
                    "NES CHR-RAM length mismatch",
                ));
            }
            let chr_bytes = take_slice(data, pos, chr_len)?;
            self.chr.copy_from_slice(chr_bytes);
        }
        let regs = take_slice(data, pos, 9)?;
        self.mmc1_shift = regs[0];
        self.mmc1_count = regs[1];
        self.mmc1_ctrl = regs[2];
        self.mmc1_chr0 = regs[3];
        self.mmc1_chr1 = regs[4];
        self.mmc1_prg = regs[5];
        self.ux_prg_bank = regs[6];
        self.cn_chr_bank = regs[7];
        self.mmc3_select = regs[8];
        let m3 = take_slice(data, pos, 8)?;
        self.mmc3_regs.copy_from_slice(m3);
        let tail = take_slice(data, pos, 7)?;
        self.mmc3_ram_enable = tail[0] != 0;
        self.mmc3_ram_write_protect = tail[1] != 0;
        self.mmc3_irq_latch = tail[2];
        self.mmc3_irq_counter = tail[3];
        self.mmc3_irq_reload = tail[4] != 0;
        self.mmc3_irq_enabled = tail[5] != 0;
        self.mmc3_irq_pending = tail[6] != 0;
        Ok(())
    }
}

pub(crate) fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
}

pub(crate) fn take_u8(data: &[u8], pos: &mut usize) -> Result<u8, PlatformError> {
    if *pos >= data.len() {
        return Err(PlatformError::InvalidSnapshot("truncated NES snapshot"));
    }
    let v = data[*pos];
    *pos += 1;
    Ok(v)
}

pub(crate) fn take_u16(data: &[u8], pos: &mut usize) -> Result<u16, PlatformError> {
    let s = take_slice(data, pos, 2)?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

pub(crate) fn take_u32(data: &[u8], pos: &mut usize) -> Result<u32, PlatformError> {
    let s = take_slice(data, pos, 4)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

pub(crate) fn take_u64(data: &[u8], pos: &mut usize) -> Result<u64, PlatformError> {
    let s = take_slice(data, pos, 8)?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

pub(crate) fn take_slice<'a>(
    data: &'a [u8],
    pos: &mut usize,
    len: usize,
) -> Result<&'a [u8], PlatformError> {
    let end = pos.checked_add(len).ok_or(PlatformError::InvalidSnapshot(
        "NES snapshot length overflow",
    ))?;
    if end > data.len() {
        return Err(PlatformError::InvalidSnapshot("truncated NES snapshot"));
    }
    let out = &data[*pos..end];
    *pos = end;
    Ok(out)
}
