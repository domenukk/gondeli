// SPDX-License-Identifier: MIT OR Apache-2.0
//! Full Nintendo Entertainment System (NES / Famicom) machine (`PlatformMaturity::Full`).
//!
//! Combines [`Mos6502::new_2a03`], the Ricoh 2C02 PPU (`256x240`, nametables,
//! CHR tiles, loopy scrolling, 8x8/8x16 sprites, sprite 0 hit, VBlank NMI,
//! OAM DMA `$4014`), the Ricoh 2A03 APU (pulse 1/2, triangle, noise at 48 kHz
//! mono `i16` PCM), mappers 0/1/2/3/4 (NROM/MMC1/UxROM/CNROM/MMC3), standard
//! player-1 joypad (`$4016`), and deterministic binary `snapshot`/`restore`.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use gndli_plat_loaders::{RomDetail, parse_ines};
use gndli_plat_sdk::{ButtonMask, PlatformError, PlatformId, PlatformMachine, PlatformSpec};

use crate::bus::Bus6502;
use crate::cpu::Mos6502;
use crate::nes_apu::NesApu;
use crate::nes_mapper::{Mirroring, NesMapper, take_slice, take_u8, take_u64};
use crate::nes_ppu::{NesPpu, PpuChrBus};

/// Snapshot format magic bytes for [`NesMachine`].
pub const NES_SNAPSHOT_MAGIC: [u8; 4] = *b"GD65";

const SNAPSHOT_VERSION: u8 = 2;
const WRAM_SIZE: usize = 2_048;

impl PpuChrBus for NesMapper {
    fn ppu_read(&self, addr: u16) -> u8 {
        self.ppu_read(addr)
    }

    fn ppu_write(&mut self, addr: u16, val: u8) {
        self.ppu_write(addr, val);
    }

    fn mirroring(&self) -> Mirroring {
        self.mirroring()
    }
}

#[derive(Debug, Clone)]
struct NesBus {
    wram: [u8; WRAM_SIZE],
    mapper: NesMapper,
    ppu: NesPpu,
    apu: NesApu,
    pending_dma_cycles: u16,
    odd_cpu_cycle: bool,
    controller_state: u8,
    controller_shift: u8,
    controller_strobe: bool,
}

impl NesBus {
    fn new() -> Self {
        Self {
            wram: [0u8; WRAM_SIZE],
            mapper: NesMapper::new_default_nrom(),
            ppu: NesPpu::new(),
            apu: NesApu::new(),
            pending_dma_cycles: 0,
            odd_cpu_cycle: false,
            controller_state: 0,
            controller_shift: 0,
            controller_strobe: false,
        }
    }

    fn reset(&mut self) {
        self.wram.fill(0);
        self.mapper.reset();
        self.ppu.reset();
        self.apu.reset();
        self.pending_dma_cycles = 0;
        self.odd_cpu_cycle = false;
        self.controller_shift = 0;
        self.controller_strobe = false;
    }

    fn dma_read(&self, addr: u16) -> u8 {
        match addr {
            0x0000..=0x1FFF => self.wram[(addr as usize) & (WRAM_SIZE - 1)],
            0x6000..=0xFFFF => self.mapper.cpu_read(addr),
            _ => 0,
        }
    }

    fn run_oam_dma(&mut self, page: u8) {
        let base = u16::from(page) << 8;
        let start = self.ppu.oam_addr;
        for i in 0..256u16 {
            let byte = self.dma_read(base | i);
            let dst = start.wrapping_add(i as u8);
            self.ppu.oam[usize::from(dst)] = byte;
        }
        let extra = if self.odd_cpu_cycle { 514 } else { 513 };
        self.pending_dma_cycles = self.pending_dma_cycles.saturating_add(extra);
    }
}

impl Bus6502 for NesBus {
    fn read(&mut self, addr: u16) -> u8 {
        match addr {
            0x0000..=0x1FFF => self.wram[(addr as usize) & (WRAM_SIZE - 1)],
            0x2000..=0x3FFF => self.ppu.cpu_read(addr, &self.mapper),
            0x4015 => self.apu.read_status(),
            0x4016 => {
                if self.controller_strobe {
                    self.controller_state & 1
                } else {
                    let bit = self.controller_shift & 1;
                    self.controller_shift = (self.controller_shift >> 1) | 0x80;
                    bit
                }
            }
            0x4017 => 0,
            0x4020..=0xFFFF => self.mapper.cpu_read(addr),
            _ => 0,
        }
    }

    fn write(&mut self, addr: u16, val: u8) {
        match addr {
            0x0000..=0x1FFF => self.wram[(addr as usize) & (WRAM_SIZE - 1)] = val,
            0x2000..=0x3FFF => self.ppu.cpu_write(addr, val, &mut self.mapper),
            0x4000..=0x4013 | 0x4015 | 0x4017 => self.apu.write_reg(addr, val),
            0x4014 => self.run_oam_dma(val),
            0x4016 => {
                self.controller_strobe = (val & 1) != 0;
                if self.controller_strobe {
                    self.controller_shift = self.controller_state;
                }
            }
            0x4020..=0xFFFF => self.mapper.cpu_write(addr, val),
            _ => {}
        }
    }
}

/// Full NES machine wrapping [`Mos6502::new_2a03`], 2C02 PPU, 2A03 APU, and mappers 0–4.
#[derive(Debug, Clone)]
pub struct NesMachine {
    cpu: Mos6502,
    bus: NesBus,
    cycle_debt: u16,
}

/// Backward-compatible alias for [`NesMachine`].
pub type NesNromMachine = NesMachine;

impl Default for NesMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl NesMachine {
    /// Creates a new NES machine loaded with a default 16 KiB NOP PRG image.
    #[must_use]
    pub fn new() -> Self {
        let mut machine = Self {
            cpu: Mos6502::new_2a03(),
            bus: NesBus::new(),
            cycle_debt: 0,
        };
        machine.reset();
        machine
    }

    /// Returns a read-only reference to the inner 2A03/6502 CPU core.
    #[must_use]
    pub const fn cpu(&self) -> &Mos6502 {
        &self.cpu
    }

    /// Reads a byte from the 2 KiB internal WRAM (masked to `0x000..0x800`).
    #[must_use]
    pub fn peek_wram(&self, addr: u16) -> u8 {
        self.bus.wram[(addr as usize) & (WRAM_SIZE - 1)]
    }

    /// Loads a raw 16 KiB or 32 KiB NROM PRG-ROM slice directly and resets the machine.
    pub fn load_raw_prg(&mut self, prg: &[u8]) -> Result<(), PlatformError> {
        self.bus.mapper = NesMapper::from_raw_prg(prg)?;
        self.reset();
        Ok(())
    }

    /// Latches an NMI pulse on the inner CPU core.
    pub fn trigger_nmi(&mut self) {
        self.cpu.trigger_nmi();
    }

    fn tick_peripherals(&mut self, cpu_cycles: u32) {
        if cpu_cycles == 0 {
            return;
        }
        if (cpu_cycles & 1) != 0 {
            self.bus.odd_cpu_cycle = !self.bus.odd_cpu_cycle;
        }
        let events = self.bus.ppu.tick_dots(cpu_cycles * 3, &self.bus.mapper);
        if events.nmi {
            self.cpu.trigger_nmi();
        }
        for _ in 0..events.scanline_irq_ticks {
            self.bus.mapper.clock_scanline_irq();
        }
        self.bus.apu.tick_cpu_cycles(cpu_cycles);
        let irq = self.bus.mapper.irq_pending() || self.bus.apu.irq_pending();
        self.cpu.set_irq_line(irq);
    }

    fn step_instruction(&mut self) -> Result<u32, PlatformError> {
        if self.bus.ppu.take_pending_nmi() {
            self.cpu.trigger_nmi();
        }
        let irq = self.bus.mapper.irq_pending() || self.bus.apu.irq_pending();
        self.cpu.set_irq_line(irq);
        let used = self.cpu.step(&mut self.bus)?;
        let dma = u32::from(self.bus.pending_dma_cycles);
        self.bus.pending_dma_cycles = 0;
        let total = used + dma;
        self.tick_peripherals(total);
        Ok(total)
    }
}

impl PlatformMachine for NesMachine {
    fn spec(&self) -> &PlatformSpec {
        PlatformId::Nes.spec()
    }

    fn reset(&mut self) {
        self.bus.reset();
        self.cycle_debt = 0;
        let _reset_cycles = self.cpu.reset(&mut self.bus);
    }

    fn load_rom(&mut self, rom: &[u8]) -> Result<(), PlatformError> {
        let meta = parse_ines(rom).map_err(|e| PlatformError::InvalidRom(format!("{e}")))?;
        let info = match meta.detail {
            RomDetail::Ines(info) => info,
            _ => {
                return Err(PlatformError::InvalidRom(format!(
                    "expected iNES header for NES, got {}",
                    meta.format_name
                )));
            }
        };
        let prg_offset: usize = 16 + if info.has_trainer { 512 } else { 0 };
        let prg_end = prg_offset
            .checked_add(info.prg_rom_bytes)
            .ok_or_else(|| PlatformError::InvalidRom(String::from("PRG size overflow")))?;
        if prg_end > rom.len() {
            return Err(PlatformError::InvalidRom(format!(
                "iNES PRG-ROM truncated: need {prg_end} bytes, got {}",
                rom.len()
            )));
        }
        let chr_end = prg_end
            .checked_add(info.chr_rom_bytes)
            .ok_or_else(|| PlatformError::InvalidRom(String::from("CHR size overflow")))?;
        if chr_end > rom.len() {
            return Err(PlatformError::InvalidRom(format!(
                "iNES CHR-ROM truncated: need {chr_end} bytes, got {}",
                rom.len()
            )));
        }
        self.bus.mapper =
            NesMapper::from_ines(&info, &rom[prg_offset..prg_end], &rom[prg_end..chr_end])?;
        self.reset();
        Ok(())
    }

    fn step_cycle(&mut self) -> Result<u32, PlatformError> {
        if self.cycle_debt > 0 {
            self.cycle_debt -= 1;
            return Ok(1);
        }
        let used = self.step_instruction()?;
        self.cycle_debt = used.saturating_sub(1) as u16;
        Ok(1)
    }

    fn step_frame(&mut self) -> Result<u64, PlatformError> {
        let budget = self.spec().cycles_per_frame();
        let mut remaining = budget;
        if u64::from(self.cycle_debt) >= remaining {
            self.cycle_debt -= remaining as u16;
            return Ok(budget);
        }
        remaining -= u64::from(self.cycle_debt);
        self.cycle_debt = 0;
        while remaining > 0 {
            let used = u64::from(self.step_instruction()?);
            if used >= remaining {
                self.cycle_debt = (used - remaining) as u16;
                break;
            }
            remaining -= used;
        }
        Ok(budget)
    }

    fn framebuffer_rgba(&self) -> &[u8] {
        self.bus.ppu.framebuffer_rgba()
    }

    fn drain_audio_i16(&mut self) -> Vec<i16> {
        self.bus.apu.drain_audio()
    }

    fn set_buttons(&mut self, mask: ButtonMask) {
        self.bus.controller_state = nes_button_byte(mask);
        if self.bus.controller_strobe {
            self.bus.controller_shift = self.bus.controller_state;
        }
    }

    fn snapshot(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(262_144);
        out.extend_from_slice(&NES_SNAPSHOT_MAGIC);
        out.push(SNAPSHOT_VERSION);
        out.extend_from_slice(&self.bus.mapper.prg_hash().to_le_bytes());
        out.extend_from_slice(&self.cpu.encode_state());
        out.extend_from_slice(&self.cycle_debt.to_le_bytes());
        out.extend_from_slice(&self.bus.pending_dma_cycles.to_le_bytes());
        out.push(u8::from(self.bus.odd_cpu_cycle));
        out.extend_from_slice(&self.bus.wram);
        out.push(self.bus.controller_state);
        out.push(self.bus.controller_shift);
        out.push(u8::from(self.bus.controller_strobe));
        self.bus.mapper.encode_state(&mut out);
        self.bus.ppu.encode_state(&mut out);
        self.bus.apu.encode_state(&mut out);
        out
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), PlatformError> {
        let mut pos = 0usize;
        let magic = take_slice(data, &mut pos, 4)?;
        if magic != NES_SNAPSHOT_MAGIC {
            return Err(PlatformError::InvalidSnapshot(
                "NES snapshot magic mismatch",
            ));
        }
        let version = take_u8(data, &mut pos)?;
        if version != SNAPSHOT_VERSION {
            return Err(PlatformError::InvalidSnapshot(
                "unsupported NES snapshot version",
            ));
        }
        let hash = take_u64(data, &mut pos)?;
        if hash != self.bus.mapper.prg_hash() {
            return Err(PlatformError::InvalidSnapshot(
                "snapshot PRG-ROM hash mismatch",
            ));
        }
        let mut next = self.clone();
        next.decode_payload(data, pos)?;
        *self = next;
        Ok(())
    }
}

impl NesMachine {
    fn decode_payload(&mut self, data: &[u8], mut pos: usize) -> Result<(), PlatformError> {
        let cpu_bytes = take_slice(data, &mut pos, Mos6502::STATE_LEN)?;
        self.cpu.decode_state(cpu_bytes)?;
        let debt_bytes = take_slice(data, &mut pos, 2)?;
        self.cycle_debt = u16::from_le_bytes([debt_bytes[0], debt_bytes[1]]);
        let dma_bytes = take_slice(data, &mut pos, 2)?;
        self.bus.pending_dma_cycles = u16::from_le_bytes([dma_bytes[0], dma_bytes[1]]);
        self.bus.odd_cpu_cycle = take_u8(data, &mut pos)? != 0;
        self.bus
            .wram
            .copy_from_slice(take_slice(data, &mut pos, WRAM_SIZE)?);
        self.bus.controller_state = take_u8(data, &mut pos)?;
        self.bus.controller_shift = take_u8(data, &mut pos)?;
        self.bus.controller_strobe = take_u8(data, &mut pos)? != 0;
        self.bus.mapper.decode_state(data, &mut pos)?;
        self.bus.ppu.decode_state(data, &mut pos)?;
        self.bus.apu.decode_state(data, &mut pos)?;
        if pos != data.len() {
            return Err(PlatformError::InvalidSnapshot(
                "trailing NES snapshot bytes",
            ));
        }
        Ok(())
    }
}

pub(crate) const fn nes_button_byte(mask: ButtonMask) -> u8 {
    let mut bits = 0u8;
    if mask.contains(ButtonMask::A) {
        bits |= 1 << 0;
    }
    if mask.contains(ButtonMask::B) {
        bits |= 1 << 1;
    }
    if mask.contains(ButtonMask::SELECT) {
        bits |= 1 << 2;
    }
    if mask.contains(ButtonMask::START) {
        bits |= 1 << 3;
    }
    if mask.contains(ButtonMask::UP) {
        bits |= 1 << 4;
    }
    if mask.contains(ButtonMask::DOWN) {
        bits |= 1 << 5;
    }
    if mask.contains(ButtonMask::LEFT) {
        bits |= 1 << 6;
    }
    if mask.contains(ButtonMask::RIGHT) {
        bits |= 1 << 7;
    }
    bits
}
