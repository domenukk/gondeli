// SPDX-License-Identifier: MIT OR Apache-2.0
//! Full Famicom Disk System (FDS) emulator (`PlatformMaturity::Full`).
//!
//! Reuses [`Mos6502::new_2a03`], the Ricoh 2C02 PPU (`256x240`), and the Ricoh
//! 2A03 APU (48 kHz mono `i16` PCM), paired with 32 KiB PRG-RAM (`$6000..=$DFFF`),
//! 8 KiB CHR-RAM, FDS IRQ timer (`$4020..=$4022`), mirroring control (`$4025`),
//! wavetable RAM (`$4040..=$407F`), a clean-room `.fds` disk block 1–4 loader
//! (boot files copied directly into PRG-RAM/CHR-RAM), and a clean-room vector
//! trampoline stub at `$E000..=$FFFF` (zero copyrighted BIOS bytes).

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use gndli_plat_loaders::parse_fds;
use gndli_plat_sdk::{ButtonMask, PlatformError, PlatformId, PlatformMachine, PlatformSpec};

use crate::bus::Bus6502;
use crate::cpu::Mos6502;
use crate::nes::nes_button_byte;
use crate::nes_apu::NesApu;
use crate::nes_mapper::{Mirroring, fnv1a_64, take_slice, take_u8, take_u16, take_u64};
use crate::nes_ppu::{NesPpu, PpuChrBus};

/// Snapshot format magic bytes for [`FdsMachine`].
pub const FDS_SNAPSHOT_MAGIC: [u8; 4] = *b"GDFD";

const SNAPSHOT_VERSION: u8 = 1;
const WRAM_SIZE: usize = 2_048;
const PRG_RAM_SIZE: usize = 32_768;
const CHR_RAM_SIZE: usize = 8_192;
const BIOS_SIZE: usize = 8_192;
const DISK_SIDE_BYTES: usize = 65_500;
const MAX_DISK_BYTES: usize = 16 + DISK_SIDE_BYTES * 8;

#[derive(Debug, Clone)]
struct FdsChr {
    chr_ram: [u8; CHR_RAM_SIZE],
    mirroring: Mirroring,
}

impl PpuChrBus for FdsChr {
    fn ppu_read(&self, addr: u16) -> u8 {
        self.chr_ram[(addr as usize) & (CHR_RAM_SIZE - 1)]
    }

    fn ppu_write(&mut self, addr: u16, val: u8) {
        self.chr_ram[(addr as usize) & (CHR_RAM_SIZE - 1)] = val;
    }

    fn mirroring(&self) -> Mirroring {
        self.mirroring
    }
}

fn build_clean_room_bios() -> [u8; BIOS_SIZE] {
    // Minimal clean-room 6502 reset/NMI/IRQ trampoline table at $E000..=$FFFF.
    // - RESET ($E000): SEI; CLD; LDX #$FF; TXS; JMP ($DFFC)
    // - NMI   ($E010): JMP ($DFF6)
    // - IRQ   ($E018): JMP ($DFFE)
    let mut rom = [0xEAu8; BIOS_SIZE];
    let reset_stub: &[u8] = &[0x78, 0xD8, 0xA2, 0xFF, 0x9A, 0x6C, 0xFC, 0xDF];
    rom[0x0000..reset_stub.len()].copy_from_slice(reset_stub);
    let nmi_stub: &[u8] = &[0x6C, 0xF6, 0xDF];
    rom[0x0010..0x0010 + nmi_stub.len()].copy_from_slice(nmi_stub);
    let irq_stub: &[u8] = &[0x6C, 0xFE, 0xDF];
    rom[0x0018..0x0018 + irq_stub.len()].copy_from_slice(irq_stub);
    // Hardware vectors ($FFFA NMI, $FFFC RESET, $FFFE IRQ).
    rom[0x1FFA] = 0x10;
    rom[0x1FFB] = 0xE0;
    rom[0x1FFC] = 0x00;
    rom[0x1FFD] = 0xE0;
    rom[0x1FFE] = 0x18;
    rom[0x1FFF] = 0xE0;
    rom
}

#[derive(Debug, Clone)]
struct FdsBus {
    wram: [u8; WRAM_SIZE],
    prg_ram: [u8; PRG_RAM_SIZE],
    bios: [u8; BIOS_SIZE],
    chr: FdsChr,
    ppu: NesPpu,
    apu: NesApu,
    disk_data: Vec<u8>,
    disk_hash: u64,
    wave_ram: [u8; 64],
    irq_latch: u16,
    irq_counter: u16,
    irq_repeat: bool,
    irq_enabled: bool,
    irq_pending: bool,
    fds_ctrl: u8,
    pending_dma_cycles: u16,
    controller_state: u8,
    controller_shift: u8,
    controller_strobe: bool,
}

impl FdsBus {
    fn new() -> Self {
        let mut prg_ram = [0xEAu8; PRG_RAM_SIZE];
        // Default reset vector $DFFC -> $6000 (JMP $6000), NMI/IRQ -> RTI.
        prg_ram[0] = 0x4C;
        prg_ram[1] = 0x00;
        prg_ram[2] = 0x60;
        prg_ram[3] = 0x40;
        prg_ram[0x7FF6] = 0x03;
        prg_ram[0x7FF7] = 0x60;
        prg_ram[0x7FFC] = 0x00;
        prg_ram[0x7FFD] = 0x60;
        prg_ram[0x7FFE] = 0x03;
        prg_ram[0x7FFF] = 0x60;
        Self {
            wram: [0u8; WRAM_SIZE],
            prg_ram,
            bios: build_clean_room_bios(),
            chr: FdsChr {
                chr_ram: [0u8; CHR_RAM_SIZE],
                mirroring: Mirroring::Vertical,
            },
            ppu: NesPpu::new(),
            apu: NesApu::new(),
            disk_data: Vec::new(),
            disk_hash: fnv1a_64(&[]),
            wave_ram: [0u8; 64],
            irq_latch: 0,
            irq_counter: 0,
            irq_repeat: false,
            irq_enabled: false,
            irq_pending: false,
            fds_ctrl: 0,
            pending_dma_cycles: 0,
            controller_state: 0,
            controller_shift: 0,
            controller_strobe: false,
        }
    }

    fn reset(&mut self) {
        self.wram.fill(0);
        self.prg_ram.fill(0);
        self.chr.chr_ram.fill(0);
        self.chr.mirroring = Mirroring::Vertical;
        self.ppu.reset();
        self.apu.reset();
        self.wave_ram.fill(0);
        self.irq_latch = 0;
        self.irq_counter = 0;
        self.irq_repeat = false;
        self.irq_enabled = false;
        self.irq_pending = false;
        self.fds_ctrl = 0;
        self.pending_dma_cycles = 0;
        self.controller_shift = 0;
        self.controller_strobe = false;

        // Safe default RTI trampoline for unpopulated vectors.
        self.prg_ram[0x7FF0] = 0x40;
        self.prg_ram[0x7FF6] = 0xF0;
        self.prg_ram[0x7FF7] = 0xDF;
        self.prg_ram[0x7FFC] = 0x00;
        self.prg_ram[0x7FFD] = 0x60;
        self.prg_ram[0x7FFE] = 0xF0;
        self.prg_ram[0x7FFF] = 0xDF;
        self.prg_ram[0] = 0x4C;
        self.prg_ram[1] = 0x00;
        self.prg_ram[2] = 0x60;

        self.load_boot_files();
    }

    fn load_boot_files(&mut self) {
        let side = &self.disk_data;
        if side.len() < 58 || side[0] != 0x01 || side[56] != 0x02 {
            return;
        }
        let boot_id = side[25];
        let file_count = usize::from(side[57]);
        let mut cursor = 58usize;
        let mut loaded_count = 0usize;
        while loaded_count < file_count && cursor + 16 <= side.len() {
            if side[cursor] != 0x03 {
                break;
            }
            let file_id = side[cursor + 2];
            let load_addr = u16::from_le_bytes([side[cursor + 11], side[cursor + 12]]);
            let file_size = usize::from(u16::from_le_bytes([side[cursor + 13], side[cursor + 14]]));
            let file_kind = side[cursor + 15];
            cursor += 16;
            if cursor >= side.len() || side[cursor] != 0x04 {
                break;
            }
            cursor += 1;
            let end = cursor.saturating_add(file_size).min(side.len());
            let payload = &side[cursor..end];
            cursor = end;
            loaded_count += 1;

            if file_id > boot_id {
                continue;
            }
            match file_kind {
                0 => {
                    // PRG-RAM file ($6000..=$DFFF).
                    for (i, &b) in payload.iter().enumerate() {
                        let addr = load_addr.wrapping_add(i as u16);
                        if (0x6000..=0xDFFF).contains(&addr) {
                            self.prg_ram[(addr - 0x6000) as usize] = b;
                        }
                    }
                }
                1 => {
                    // CHR-RAM file ($0000..=$1FFF).
                    for (i, &b) in payload.iter().enumerate() {
                        let idx = (usize::from(load_addr) + i) & (CHR_RAM_SIZE - 1);
                        self.chr.chr_ram[idx] = b;
                    }
                }
                _ => {}
            }
        }
    }

    fn dma_read(&self, addr: u16) -> u8 {
        match addr {
            0x0000..=0x1FFF => self.wram[(addr as usize) & (WRAM_SIZE - 1)],
            0x6000..=0xDFFF => self.prg_ram[(addr - 0x6000) as usize],
            0xE000..=0xFFFF => self.bios[(addr - 0xE000) as usize],
            _ => 0,
        }
    }

    fn tick_irq(&mut self, cycles: u32) {
        if !self.irq_enabled {
            return;
        }
        let mut rem = cycles;
        while rem > 0 {
            if self.irq_counter == 0 {
                self.irq_pending = true;
                if self.irq_repeat {
                    self.irq_counter = self.irq_latch;
                    if self.irq_counter == 0 {
                        break;
                    }
                } else {
                    self.irq_enabled = false;
                    break;
                }
            } else {
                let step = rem.min(u32::from(self.irq_counter));
                self.irq_counter -= step as u16;
                rem -= step;
            }
        }
    }
}

impl Bus6502 for FdsBus {
    fn read(&mut self, addr: u16) -> u8 {
        match addr {
            0x0000..=0x1FFF => self.wram[(addr as usize) & (WRAM_SIZE - 1)],
            0x2000..=0x3FFF => self.ppu.cpu_read(addr, &self.chr),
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
            0x4030 => {
                let mut status = if self.irq_pending { 0x01 } else { 0 };
                if self.chr.mirroring == Mirroring::Horizontal {
                    status |= 0x08;
                }
                self.irq_pending = false;
                status | 0x80
            }
            0x4032 => {
                if self.disk_data.is_empty() {
                    0x07
                } else {
                    0x00
                }
            }
            0x4040..=0x407F => self.wave_ram[(addr - 0x4040) as usize] & 0x3F,
            0x6000..=0xDFFF => self.prg_ram[(addr - 0x6000) as usize],
            0xE000..=0xFFFF => self.bios[(addr - 0xE000) as usize],
            _ => 0,
        }
    }

    fn write(&mut self, addr: u16, val: u8) {
        match addr {
            0x0000..=0x1FFF => self.wram[(addr as usize) & (WRAM_SIZE - 1)] = val,
            0x2000..=0x3FFF => self.ppu.cpu_write(addr, val, &mut self.chr),
            0x4000..=0x4013 | 0x4015 | 0x4017 => self.apu.write_reg(addr, val),
            0x4014 => {
                let base = u16::from(val) << 8;
                let start = self.ppu.oam_addr;
                for i in 0..256u16 {
                    let dst = start.wrapping_add(i as u8);
                    self.ppu.oam[usize::from(dst)] = self.dma_read(base | i);
                }
                self.pending_dma_cycles = self.pending_dma_cycles.saturating_add(513);
            }
            0x4016 => {
                self.controller_strobe = (val & 1) != 0;
                if self.controller_strobe {
                    self.controller_shift = self.controller_state;
                }
            }
            0x4020 => self.irq_latch = (self.irq_latch & 0xFF00) | u16::from(val),
            0x4021 => self.irq_latch = (self.irq_latch & 0x00FF) | (u16::from(val) << 8),
            0x4022 => {
                self.irq_repeat = (val & 0x01) != 0;
                self.irq_enabled = (val & 0x02) != 0;
                if self.irq_enabled {
                    self.irq_counter = self.irq_latch;
                } else {
                    self.irq_pending = false;
                }
            }
            0x4025 => {
                self.fds_ctrl = val;
                self.chr.mirroring = if (val & 0x08) != 0 {
                    Mirroring::Horizontal
                } else {
                    Mirroring::Vertical
                };
            }
            0x4040..=0x407F => self.wave_ram[(addr - 0x4040) as usize] = val & 0x3F,
            0x6000..=0xDFFF => self.prg_ram[(addr - 0x6000) as usize] = val,
            _ => {}
        }
    }
}

/// Full Famicom Disk System emulator (`PlatformId::Fds`, 256x240, 48 kHz audio).
#[derive(Debug, Clone)]
pub struct FdsMachine {
    cpu: Mos6502,
    bus: FdsBus,
    cycle_debt: u16,
}

impl Default for FdsMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl FdsMachine {
    /// Creates a new FDS machine with an empty drive and clean-room vector stub.
    #[must_use]
    pub fn new() -> Self {
        let mut m = Self {
            cpu: Mos6502::new_2a03(),
            bus: FdsBus::new(),
            cycle_debt: 0,
        };
        m.reset();
        m
    }

    /// Reads a byte from internal 2 KiB WRAM.
    #[must_use]
    pub fn peek_wram(&self, addr: u16) -> u8 {
        self.bus.wram[(addr as usize) & (WRAM_SIZE - 1)]
    }

    fn step_one(&mut self) -> Result<u32, PlatformError> {
        if self.bus.ppu.take_pending_nmi() {
            self.cpu.trigger_nmi();
        }
        self.cpu
            .set_irq_line(self.bus.irq_pending || self.bus.apu.irq_pending());
        let used = self.cpu.step(&mut self.bus)?;
        let dma = u32::from(self.bus.pending_dma_cycles);
        self.bus.pending_dma_cycles = 0;
        let total = used + dma;
        let events = self.bus.ppu.tick_dots(total * 3, &self.bus.chr);
        if events.nmi {
            self.cpu.trigger_nmi();
        }
        self.bus.apu.tick_cpu_cycles(total);
        self.bus.tick_irq(total);
        self.cpu
            .set_irq_line(self.bus.irq_pending || self.bus.apu.irq_pending());
        Ok(total)
    }
}

impl PlatformMachine for FdsMachine {
    fn spec(&self) -> &PlatformSpec {
        PlatformId::Fds.spec()
    }

    fn reset(&mut self) {
        self.bus.reset();
        self.cycle_debt = 0;
        let _reset_cycles = self.cpu.reset(&mut self.bus);
    }

    fn load_rom(&mut self, rom: &[u8]) -> Result<(), PlatformError> {
        if rom.len() > MAX_DISK_BYTES {
            return Err(PlatformError::InvalidRom(format!(
                "FDS disk image exceeds {MAX_DISK_BYTES} bytes, got {}",
                rom.len()
            )));
        }
        let meta = parse_fds(rom).map_err(|e| PlatformError::InvalidRom(format!("{e}")))?;
        let has_header = meta.format_name == "FDS";
        let start = if has_header { 16 } else { 0 };
        if start >= rom.len() {
            return Err(PlatformError::InvalidRom(String::from(
                "FDS image contains header only",
            )));
        }
        self.bus.disk_data = rom[start..].to_vec();
        self.bus.disk_hash = fnv1a_64(&self.bus.disk_data);
        self.reset();
        Ok(())
    }

    fn step_cycle(&mut self) -> Result<u32, PlatformError> {
        if self.cycle_debt > 0 {
            self.cycle_debt -= 1;
            return Ok(1);
        }
        let used = self.step_one()?;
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
            let used = u64::from(self.step_one()?);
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
        let mut out = Vec::with_capacity(300_000);
        out.extend_from_slice(&FDS_SNAPSHOT_MAGIC);
        out.push(SNAPSHOT_VERSION);
        out.extend_from_slice(&self.bus.disk_hash.to_le_bytes());
        out.extend_from_slice(&self.cpu.encode_state());
        out.extend_from_slice(&self.cycle_debt.to_le_bytes());
        out.extend_from_slice(&self.bus.pending_dma_cycles.to_le_bytes());
        out.extend_from_slice(&self.bus.wram);
        out.extend_from_slice(&self.bus.prg_ram);
        out.extend_from_slice(&self.bus.chr.chr_ram);
        out.push(self.bus.chr.mirroring as u8);
        out.extend_from_slice(&self.bus.wave_ram);
        out.extend_from_slice(&self.bus.irq_latch.to_le_bytes());
        out.extend_from_slice(&self.bus.irq_counter.to_le_bytes());
        out.extend_from_slice(&[
            u8::from(self.bus.irq_repeat),
            u8::from(self.bus.irq_enabled),
            u8::from(self.bus.irq_pending),
            self.bus.fds_ctrl,
            self.bus.controller_state,
            self.bus.controller_shift,
            u8::from(self.bus.controller_strobe),
        ]);
        self.bus.ppu.encode_state(&mut out);
        self.bus.apu.encode_state(&mut out);
        out
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), PlatformError> {
        let mut pos = 0usize;
        if take_slice(data, &mut pos, 4)? != FDS_SNAPSHOT_MAGIC {
            return Err(PlatformError::InvalidSnapshot(
                "FDS snapshot magic mismatch",
            ));
        }
        if take_u8(data, &mut pos)? != SNAPSHOT_VERSION {
            return Err(PlatformError::InvalidSnapshot(
                "unsupported FDS snapshot version",
            ));
        }
        if take_u64(data, &mut pos)? != self.bus.disk_hash {
            return Err(PlatformError::InvalidSnapshot("FDS disk hash mismatch"));
        }
        let mut next = self.clone();
        next.decode_payload(data, pos)?;
        *self = next;
        Ok(())
    }
}

impl FdsMachine {
    fn decode_payload(&mut self, data: &[u8], mut pos: usize) -> Result<(), PlatformError> {
        self.cpu
            .decode_state(take_slice(data, &mut pos, Mos6502::STATE_LEN)?)?;
        self.cycle_debt = take_u16(data, &mut pos)?;
        self.bus.pending_dma_cycles = take_u16(data, &mut pos)?;
        self.bus
            .wram
            .copy_from_slice(take_slice(data, &mut pos, WRAM_SIZE)?);
        self.bus
            .prg_ram
            .copy_from_slice(take_slice(data, &mut pos, PRG_RAM_SIZE)?);
        self.bus
            .chr
            .chr_ram
            .copy_from_slice(take_slice(data, &mut pos, CHR_RAM_SIZE)?);
        self.bus.chr.mirroring = Mirroring::from_u8(take_u8(data, &mut pos)?)?;
        self.bus
            .wave_ram
            .copy_from_slice(take_slice(data, &mut pos, 64)?);
        self.bus.irq_latch = take_u16(data, &mut pos)?;
        self.bus.irq_counter = take_u16(data, &mut pos)?;
        let flags = take_slice(data, &mut pos, 7)?;
        self.bus.irq_repeat = flags[0] != 0;
        self.bus.irq_enabled = flags[1] != 0;
        self.bus.irq_pending = flags[2] != 0;
        self.bus.fds_ctrl = flags[3];
        self.bus.controller_state = flags[4];
        self.bus.controller_shift = flags[5];
        self.bus.controller_strobe = flags[6] != 0;
        self.bus.ppu.decode_state(data, &mut pos)?;
        self.bus.apu.decode_state(data, &mut pos)?;
        if pos != data.len() {
            return Err(PlatformError::InvalidSnapshot(
                "trailing FDS snapshot bytes",
            ));
        }
        Ok(())
    }
}
