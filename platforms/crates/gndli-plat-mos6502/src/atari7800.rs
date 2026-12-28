// SPDX-License-Identifier: MIT OR Apache-2.0
//! Full Atari 7800 ProSystem emulator (`PlatformMaturity::Full`).
//!
//! Combines [`Mos6502`] (as MOS 6502C SALLY), the MARIA display-list rasterizer
//! (`320x240`, DLL/DL traversal, 160A/160B/320A modes, 8 three-color palettes +
//! background using the 128-color NTSC palette, DLI NMI, `WSYNC`), shared TIA
//! 2-channel audio at 48 kHz mono `i16` PCM, MOS 6532 RIOT (ports, timer, RAM),
//! 4 KiB system RAM (`$1800..=$27FF` with zero-page/stack mirrors), and `.a78`
//! cartridge loading (16/32/48 KiB flat or SuperGame 128 KiB banking).

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use gndli_plat_loaders::parse_atari7800;
use gndli_plat_sdk::{ButtonMask, PlatformError, PlatformId, PlatformMachine, PlatformSpec};

use crate::atari_shared::{Riot6532, TiaAudio, tia_ntsc_rgb};
use crate::bus::Bus6502;
use crate::cpu::Mos6502;
use crate::nes_mapper::{fnv1a_64, take_slice, take_u8, take_u16, take_u64};

/// Snapshot format magic bytes for [`Atari7800Machine`].
pub const ATARI7800_SNAPSHOT_MAGIC: [u8; 4] = *b"GD78";

const SNAPSHOT_VERSION: u8 = 1;
const SCREEN_W: usize = 320;
const SCREEN_H: usize = 240;
const TOTAL_LINES: u16 = 262;
const VBLANK_LINES: u16 = 16;
const CYCLES_PER_LINE: u16 = 114;
const CPU_CLOCK_HZ: u64 = 1_789_773;
const AUDIO_HZ: u64 = 48_000;
const RAM_SIZE: usize = 4_096;
const MAX_ROM_BYTES: usize = 512 * 1024;

#[derive(Debug, Clone)]
struct MariaState {
    backgrnd: u8,
    palettes: [[u8; 4]; 8],
    dpph: u8,
    dppl: u8,
    charbase: u8,
    offset: u8,
    ctrl: u8,
    wsync_halt: bool,
    scanline: u16,
    line_cycle: u16,
    in_vblank: bool,
    dll_addr: u16,
    zone_offset: u8,
    zone_dl: u16,
    zone_dli: bool,
    zone_h16: bool,
    zone_h8: bool,
    pending_nmi: bool,
    framebuffer: Vec<u8>,
}

impl MariaState {
    fn new() -> Self {
        Self {
            backgrnd: 0,
            palettes: [[0; 4]; 8],
            dpph: 0,
            dppl: 0,
            charbase: 0,
            offset: 0,
            ctrl: 0,
            wsync_halt: false,
            scanline: 0,
            line_cycle: 0,
            in_vblank: true,
            dll_addr: 0,
            zone_offset: 0,
            zone_dl: 0,
            zone_dli: false,
            zone_h16: false,
            zone_h8: false,
            pending_nmi: false,
            framebuffer: vec![0u8; SCREEN_W * SCREEN_H * 4],
        }
    }

    fn reset(&mut self) {
        *self = Self::new();
    }

    const fn dma_enabled(&self) -> bool {
        (self.ctrl & 0x60) == 0x40
    }

    fn read_reg(&self, reg: u8) -> u8 {
        match reg & 0x1F {
            0x08 if self.in_vblank => 0x80,
            _ => 0,
        }
    }

    fn write_reg(&mut self, reg: u8, val: u8) {
        let r = reg & 0x1F;
        match r {
            0x00 => self.backgrnd = val,
            0x04 => self.wsync_halt = true,
            0x0C => self.dpph = val,
            0x10 => self.dppl = val,
            0x14 => self.charbase = val,
            0x18 => self.offset = val,
            0x1C => self.ctrl = val,
            _ => {
                let pal = usize::from(r >> 2);
                let col = usize::from(r & 0x03);
                if pal < 8 && col > 0 {
                    self.palettes[pal][col] = val;
                }
            }
        }
    }

    fn load_next_dll<F: Fn(u16) -> u8>(&mut self, read: &F) {
        let b0 = read(self.dll_addr);
        let b1 = read(self.dll_addr.wrapping_add(1));
        let b2 = read(self.dll_addr.wrapping_add(2));
        self.dll_addr = self.dll_addr.wrapping_add(3);
        self.zone_dli = (b0 & 0x80) != 0;
        self.zone_h16 = (b0 & 0x40) != 0;
        self.zone_h8 = (b0 & 0x20) != 0;
        self.zone_offset = b0 & 0x0F;
        self.zone_dl = u16::from_be_bytes([b1, b2]);
    }

    fn render_scanline<F: Fn(u16) -> u8>(&mut self, y: usize, read: &F) {
        let bg_rgb = tia_ntsc_rgb(self.backgrnd);
        let row_base = y * SCREEN_W * 4;
        for x in 0..SCREEN_W {
            let dst = row_base + x * 4;
            self.framebuffer[dst] = bg_rgb[0];
            self.framebuffer[dst + 1] = bg_rgb[1];
            self.framebuffer[dst + 2] = bg_rgb[2];
            self.framebuffer[dst + 3] = 0xFF;
        }
        if !self.dma_enabled() || self.zone_dl == 0 {
            return;
        }
        let read_mode = self.ctrl & 0x03;
        let mut dl = self.zone_dl;
        for _ in 0..64 {
            let lo = read(dl);
            let b1 = read(dl.wrapping_add(1));
            let b2 = read(dl.wrapping_add(2));
            let b3 = read(dl.wrapping_add(3));
            if b1 == 0 {
                break;
            }
            struct DlHeader {
                palette: usize,
                width_bytes: usize,
                write_mode: bool,
                xpos: usize,
                data_hi: u8,
                advance: u16,
            }
            let extended = (b1 & 0x5F) == 0x40;
            let hdr = if extended {
                let b4 = read(dl.wrapping_add(4));
                let w = usize::from((!b3).wrapping_add(1) & 0x1F);
                DlHeader {
                    palette: usize::from(b3 >> 5),
                    width_bytes: if w == 0 { 32 } else { w },
                    write_mode: (b1 & 0x80) != 0,
                    xpos: usize::from(b4),
                    data_hi: b2,
                    advance: 5,
                }
            } else {
                let w = usize::from((!b1).wrapping_add(1) & 0x1F);
                if w == 0 {
                    break;
                }
                DlHeader {
                    palette: usize::from(b1 >> 5),
                    width_bytes: w,
                    write_mode: false,
                    xpos: usize::from(b3),
                    data_hi: b2,
                    advance: 4,
                }
            };
            let palette = hdr.palette;
            let width_bytes = hdr.width_bytes;
            let write_mode = hdr.write_mode;
            let xpos = hdr.xpos;
            let data_hi = hdr.data_hi;
            dl = dl.wrapping_add(hdr.advance);
            let row_hi = data_hi.wrapping_add(self.zone_offset);
            let holey_h16 = self.zone_h16 && (row_hi & 0x90) == 0x90;
            let holey_h8 = self.zone_h8 && (row_hi & 0x88) == 0x88;
            if holey_h16 || holey_h8 {
                continue;
            }
            let base_addr = u16::from_be_bytes([row_hi, lo]);
            for byte_idx in 0..width_bytes {
                let byte = read(base_addr.wrapping_add(byte_idx as u16));
                if read_mode == 0 && !write_mode {
                    // 160A: 4 pixels per byte (2 bpp), each doubled horizontally to 320 px.
                    for p in 0..4usize {
                        let c = usize::from((byte >> (6 - p * 2)) & 0x03);
                        if c == 0 {
                            continue;
                        }
                        let sx = (xpos + byte_idx * 4 + p) * 2;
                        if sx + 1 < SCREEN_W {
                            let rgb = tia_ntsc_rgb(self.palettes[palette][c]);
                            self.put_pixel(y, sx, rgb);
                            self.put_pixel(y, sx + 1, rgb);
                        }
                    }
                } else if read_mode == 0 && write_mode {
                    // 160B: 2 pixels per byte (4 bpp), palette high bit selects 0/4.
                    let pal_base = palette & 0x04;
                    for p in 0..2usize {
                        let shift = if p == 0 { 0 } else { 2 };
                        let hi = ((byte >> (6 - shift)) & 0x03) as usize;
                        let lo_c = ((byte >> (2 - shift)) & 0x03) as usize;
                        if lo_c == 0 {
                            continue;
                        }
                        let sx = (xpos + byte_idx * 2 + p) * 2;
                        if sx + 1 < SCREEN_W {
                            let rgb = tia_ntsc_rgb(self.palettes[pal_base | hi][lo_c]);
                            self.put_pixel(y, sx, rgb);
                            self.put_pixel(y, sx + 1, rgb);
                        }
                    }
                } else if read_mode == 3 {
                    // 320A: 8 pixels per byte (1 bpp).
                    for p in 0..8usize {
                        if ((byte >> (7 - p)) & 1) == 0 {
                            continue;
                        }
                        let sx = xpos * 2 + byte_idx * 8 + p;
                        if sx < SCREEN_W {
                            let rgb = tia_ntsc_rgb(self.palettes[palette][2]);
                            self.put_pixel(y, sx, rgb);
                        }
                    }
                }
            }
        }
    }

    fn put_pixel(&mut self, y: usize, x: usize, rgb: [u8; 3]) {
        let dst = (y * SCREEN_W + x) * 4;
        self.framebuffer[dst] = rgb[0];
        self.framebuffer[dst + 1] = rgb[1];
        self.framebuffer[dst + 2] = rgb[2];
        self.framebuffer[dst + 3] = 0xFF;
    }

    fn tick<F: Fn(u16) -> u8>(&mut self, cycles: u32, read: &F) -> bool {
        let mut nmi = self.pending_nmi;
        self.pending_nmi = false;
        for _ in 0..cycles {
            self.line_cycle += 1;
            if self.line_cycle >= CYCLES_PER_LINE {
                self.line_cycle = 0;
                self.wsync_halt = false;
                if self.scanline == VBLANK_LINES - 1 {
                    self.in_vblank = false;
                    self.dll_addr = u16::from_be_bytes([self.dpph, self.dppl]);
                    self.load_next_dll(read);
                } else if self.scanline >= VBLANK_LINES
                    && self.scanline < VBLANK_LINES + SCREEN_H as u16
                {
                    let y = (self.scanline - VBLANK_LINES) as usize;
                    self.render_scanline(y, read);
                    if self.zone_offset == 0 {
                        if self.zone_dli && self.dma_enabled() {
                            nmi = true;
                        }
                        self.load_next_dll(read);
                    } else {
                        self.zone_offset -= 1;
                    }
                } else if self.scanline == VBLANK_LINES + SCREEN_H as u16 {
                    self.in_vblank = true;
                }
                self.scanline += 1;
                if self.scanline >= TOTAL_LINES {
                    self.scanline = 0;
                    self.in_vblank = true;
                }
            }
        }
        nmi
    }

    fn encode_state(&self, out: &mut Vec<u8>) {
        out.push(self.backgrnd);
        for pal in &self.palettes {
            out.extend_from_slice(pal);
        }
        out.extend_from_slice(&[
            self.dpph,
            self.dppl,
            self.charbase,
            self.offset,
            self.ctrl,
            u8::from(self.wsync_halt),
            u8::from(self.in_vblank),
            self.zone_offset,
            u8::from(self.zone_dli),
            u8::from(self.zone_h16),
            u8::from(self.zone_h8),
            u8::from(self.pending_nmi),
        ]);
        out.extend_from_slice(&self.scanline.to_le_bytes());
        out.extend_from_slice(&self.line_cycle.to_le_bytes());
        out.extend_from_slice(&self.dll_addr.to_le_bytes());
        out.extend_from_slice(&self.zone_dl.to_le_bytes());
        out.extend_from_slice(&self.framebuffer);
    }

    fn decode_state(&mut self, data: &[u8], pos: &mut usize) -> Result<(), PlatformError> {
        self.backgrnd = take_u8(data, pos)?;
        for pal in &mut self.palettes {
            pal.copy_from_slice(take_slice(data, pos, 4)?);
        }
        let s = take_slice(data, pos, 12)?;
        self.dpph = s[0];
        self.dppl = s[1];
        self.charbase = s[2];
        self.offset = s[3];
        self.ctrl = s[4];
        self.wsync_halt = s[5] != 0;
        self.in_vblank = s[6] != 0;
        self.zone_offset = s[7];
        self.zone_dli = s[8] != 0;
        self.zone_h16 = s[9] != 0;
        self.zone_h8 = s[10] != 0;
        self.pending_nmi = s[11] != 0;
        let scanline = take_u16(data, pos)?;
        let line_cycle = take_u16(data, pos)?;
        if scanline >= TOTAL_LINES || line_cycle >= CYCLES_PER_LINE {
            return Err(PlatformError::InvalidSnapshot(
                "invalid MARIA beam position",
            ));
        }
        self.scanline = scanline;
        self.line_cycle = line_cycle;
        self.dll_addr = take_u16(data, pos)?;
        self.zone_dl = take_u16(data, pos)?;
        self.framebuffer
            .copy_from_slice(take_slice(data, pos, SCREEN_W * SCREEN_H * 4)?);
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct Atari7800Bus {
    ram: [u8; RAM_SIZE],
    maria: MariaState,
    audio: TiaAudio,
    riot: Riot6532,
    rom: Vec<u8>,
    rom_hash: u64,
    bank: usize,
    supergame: bool,
}

impl Atari7800Bus {
    fn new() -> Self {
        let mut rom = vec![0xEAu8; 16_384];
        rom[0] = 0x4C;
        rom[1] = 0x00;
        rom[2] = 0xC0;
        rom[0x3FFC] = 0x00;
        rom[0x3FFD] = 0xC0;
        let rom_hash = fnv1a_64(&rom);
        Self {
            ram: [0u8; RAM_SIZE],
            maria: MariaState::new(),
            audio: TiaAudio::new(CPU_CLOCK_HZ, AUDIO_HZ),
            riot: Riot6532::new(),
            rom,
            rom_hash,
            bank: 0,
            supergame: false,
        }
    }

    fn reset(&mut self) {
        self.ram.fill(0);
        self.maria.reset();
        self.audio.reset();
        self.riot.reset();
        self.bank = 0;
    }

    fn peek_mem_for_maria(
        ram: &[u8; RAM_SIZE],
        rom: &[u8],
        bank: usize,
        supergame: bool,
        addr: u16,
    ) -> u8 {
        match addr {
            0x0040..=0x00FF => ram[(0x0800 | (addr as usize & 0xFF)) & (RAM_SIZE - 1)],
            0x0140..=0x01FF => ram[(0x0900 | (addr as usize & 0xFF)) & (RAM_SIZE - 1)],
            0x1800..=0x27FF => ram[(addr - 0x1800) as usize],
            0x4000..=0xFFFF => read_cart(rom, bank, supergame, addr),
            _ => 0,
        }
    }
}

fn read_cart(rom: &[u8], bank: usize, supergame: bool, addr: u16) -> u8 {
    if rom.is_empty() {
        return 0;
    }
    if supergame {
        let bank_count = (rom.len() / 16_384).max(1);
        let b = match addr {
            0x8000..=0xBFFF => bank % bank_count,
            0xC000..=0xFFFF => bank_count - 1,
            _ => 0,
        };
        if addr < 0x8000 {
            return 0;
        }
        let off = (addr as usize) & 0x3FFF;
        rom[(b * 16_384 + off) % rom.len()]
    } else {
        let base = 0x1_0000usize.saturating_sub(rom.len());
        let a = usize::from(addr);
        if a < base {
            0
        } else {
            rom[(a - base) % rom.len()]
        }
    }
}

impl Bus6502 for Atari7800Bus {
    fn read(&mut self, addr: u16) -> u8 {
        match addr {
            0x0000..=0x001F => {
                let b = self.riot.buttons();
                match addr & 0x0F {
                    0x0C => {
                        if b.contains(ButtonMask::A) {
                            0x00
                        } else {
                            0x80
                        }
                    }
                    0x0D => {
                        if b.contains(ButtonMask::B) {
                            0x00
                        } else {
                            0x80
                        }
                    }
                    _ => 0,
                }
            }
            0x0020..=0x003F => self.maria.read_reg((addr & 0x1F) as u8),
            0x0040..=0x00FF => self.ram[0x0800 | (addr as usize & 0xFF)],
            0x0140..=0x01FF => self.ram[0x0900 | (addr as usize & 0xFF)],
            0x0280..=0x029F => self.riot.read_io(addr & 0x1F),
            0x0480..=0x04FF => self.riot.ram[(addr & 0x7F) as usize],
            0x1800..=0x27FF => self.ram[(addr - 0x1800) as usize],
            0x4000..=0xFFFF => read_cart(&self.rom, self.bank, self.supergame, addr),
            _ => 0,
        }
    }

    fn write(&mut self, addr: u16, val: u8) {
        match addr {
            0x0015 => self.audio.set_ctrl(0, val),
            0x0016 => self.audio.set_ctrl(1, val),
            0x0017 => self.audio.set_freq(0, val),
            0x0018 => self.audio.set_freq(1, val),
            0x0019 => self.audio.set_vol(0, val),
            0x001A => self.audio.set_vol(1, val),
            0x0020..=0x003F => self.maria.write_reg((addr & 0x1F) as u8, val),
            0x0040..=0x00FF => self.ram[0x0800 | (addr as usize & 0xFF)] = val,
            0x0140..=0x01FF => self.ram[0x0900 | (addr as usize & 0xFF)] = val,
            0x0280..=0x029F => self.riot.write_io(addr & 0x1F, val),
            0x0480..=0x04FF => self.riot.ram[(addr & 0x7F) as usize] = val,
            0x1800..=0x27FF => self.ram[(addr - 0x1800) as usize] = val,
            0x8000..=0xBFFF if self.supergame => {
                let count = (self.rom.len() / 16_384).max(1);
                self.bank = usize::from(val) % count;
            }
            _ => {}
        }
    }
}

/// Full Atari 7800 ProSystem emulator (`PlatformId::Atari7800`, 320x240, 48 kHz audio).
#[derive(Debug, Clone)]
pub struct Atari7800Machine {
    cpu: Mos6502,
    bus: Atari7800Bus,
    cycle_debt: u8,
}

impl Default for Atari7800Machine {
    fn default() -> Self {
        Self::new()
    }
}

impl Atari7800Machine {
    /// Creates a new Atari 7800 machine with a default 16 KiB NOP ROM.
    #[must_use]
    pub fn new() -> Self {
        let mut m = Self {
            cpu: Mos6502::new(),
            bus: Atari7800Bus::new(),
            cycle_debt: 0,
        };
        m.reset();
        m
    }

    /// Reads a byte from the 4 KiB system RAM (`$1800..=$27FF` indexed by `0..4096`).
    #[must_use]
    pub fn peek_ram(&self, offset: u16) -> u8 {
        self.bus.ram[(offset as usize) & (RAM_SIZE - 1)]
    }

    fn step_one(&mut self) -> Result<u32, PlatformError> {
        let used = if self.bus.maria.wsync_halt {
            1
        } else {
            self.cpu.step(&mut self.bus)?
        };
        let ram = &self.bus.ram;
        let rom = &self.bus.rom;
        let bank = self.bus.bank;
        let sg = self.bus.supergame;
        let nmi = self.bus.maria.tick(used, &|a| {
            Atari7800Bus::peek_mem_for_maria(ram, rom, bank, sg, a)
        });
        if nmi {
            self.cpu.trigger_nmi();
        }
        self.bus.riot.tick(used);
        self.bus.audio.tick_cpu_cycles(used);
        Ok(used)
    }
}

impl PlatformMachine for Atari7800Machine {
    fn spec(&self) -> &PlatformSpec {
        PlatformId::Atari7800.spec()
    }

    fn reset(&mut self) {
        self.bus.reset();
        self.cycle_debt = 0;
        let _reset_cycles = self.cpu.reset(&mut self.bus);
    }

    fn load_rom(&mut self, rom: &[u8]) -> Result<(), PlatformError> {
        if rom.is_empty() {
            return Err(PlatformError::InvalidRom(String::from(
                "Atari 7800 ROM is empty",
            )));
        }
        let payload = if rom.len() >= 128 && &rom[1..10] == b"ATARI7800" {
            let _meta =
                parse_atari7800(rom).map_err(|e| PlatformError::InvalidRom(format!("{e}")))?;
            &rom[128..]
        } else {
            rom
        };
        if payload.is_empty() || payload.len() > MAX_ROM_BYTES {
            return Err(PlatformError::InvalidRom(format!(
                "Atari 7800 payload size {} out of valid range",
                payload.len()
            )));
        }
        if !matches!(payload.len(), 16_384 | 32_768 | 49_152 | 65_536 | 131_072) {
            return Err(PlatformError::InvalidRom(format!(
                "Atari 7800 payload must be 16K/32K/48K/64K/128K, got {}",
                payload.len()
            )));
        }
        self.bus.supergame = payload.len() > 49_152;
        self.bus.rom = payload.to_vec();
        self.bus.rom_hash = fnv1a_64(&self.bus.rom);
        self.reset();
        Ok(())
    }

    fn step_cycle(&mut self) -> Result<u32, PlatformError> {
        if self.cycle_debt > 0 {
            self.cycle_debt -= 1;
            return Ok(1);
        }
        let used = self.step_one()?;
        self.cycle_debt = used.saturating_sub(1) as u8;
        Ok(1)
    }

    fn step_frame(&mut self) -> Result<u64, PlatformError> {
        let budget = self.spec().cycles_per_frame();
        let mut remaining = budget;
        if u64::from(self.cycle_debt) >= remaining {
            self.cycle_debt -= remaining as u8;
            return Ok(budget);
        }
        remaining -= u64::from(self.cycle_debt);
        self.cycle_debt = 0;
        while remaining > 0 {
            let used = u64::from(self.step_one()?);
            if used >= remaining {
                self.cycle_debt = (used - remaining) as u8;
                break;
            }
            remaining -= used;
        }
        Ok(budget)
    }

    fn framebuffer_rgba(&self) -> &[u8] {
        &self.bus.maria.framebuffer
    }

    fn drain_audio_i16(&mut self) -> Vec<i16> {
        self.bus.audio.drain()
    }

    fn set_buttons(&mut self, mask: ButtonMask) {
        self.bus.riot.set_buttons(mask);
    }

    fn snapshot(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(320_000);
        out.extend_from_slice(&ATARI7800_SNAPSHOT_MAGIC);
        out.push(SNAPSHOT_VERSION);
        out.extend_from_slice(&self.bus.rom_hash.to_le_bytes());
        out.extend_from_slice(&self.cpu.encode_state());
        out.push(self.cycle_debt);
        out.push(self.bus.bank as u8);
        out.extend_from_slice(&self.bus.ram);
        self.bus.maria.encode_state(&mut out);
        self.bus.riot.encode_state(&mut out);
        self.bus.audio.encode_state(&mut out);
        out
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), PlatformError> {
        let mut pos = 0usize;
        if take_slice(data, &mut pos, 4)? != ATARI7800_SNAPSHOT_MAGIC {
            return Err(PlatformError::InvalidSnapshot(
                "Atari 7800 snapshot magic mismatch",
            ));
        }
        if take_u8(data, &mut pos)? != SNAPSHOT_VERSION {
            return Err(PlatformError::InvalidSnapshot(
                "unsupported Atari 7800 snapshot version",
            ));
        }
        if take_u64(data, &mut pos)? != self.bus.rom_hash {
            return Err(PlatformError::InvalidSnapshot(
                "Atari 7800 ROM hash mismatch",
            ));
        }
        let mut next = self.clone();
        next.decode_payload(data, pos)?;
        *self = next;
        Ok(())
    }
}

impl Atari7800Machine {
    fn decode_payload(&mut self, data: &[u8], mut pos: usize) -> Result<(), PlatformError> {
        self.cpu
            .decode_state(take_slice(data, &mut pos, Mos6502::STATE_LEN)?)?;
        self.cycle_debt = take_u8(data, &mut pos)?;
        let bank = usize::from(take_u8(data, &mut pos)?);
        let bank_count = (self.bus.rom.len() / 16_384).max(1);
        if bank >= bank_count {
            return Err(PlatformError::InvalidSnapshot("invalid Atari 7800 bank"));
        }
        self.bus.bank = bank;
        self.bus
            .ram
            .copy_from_slice(take_slice(data, &mut pos, RAM_SIZE)?);
        self.bus.maria.decode_state(data, &mut pos)?;
        self.bus.riot.decode_state(data, &mut pos)?;
        self.bus.audio.decode_state(data, &mut pos)?;
        if pos != data.len() {
            return Err(PlatformError::InvalidSnapshot(
                "trailing Atari 7800 snapshot bytes",
            ));
        }
        Ok(())
    }
}
