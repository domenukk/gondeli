// SPDX-License-Identifier: MIT OR Apache-2.0
//! Full Atari 2600 (VCS) emulator (`PlatformMaturity::Full`).
//!
//! Combines [`Mos6502`] (as MOS 6507 on a 13-bit address bus), the TIA
//! (160x192 NTSC raster, playfield, players 0/1, missiles 0/1, ball, `WSYNC`,
//! `VSYNC`/`VBLANK`, `HMOVE`, hardware collision latches, and 2-channel
//! polynomial audio at 31,400 Hz), MOS 6532 RIOT (128 B RAM, ports, timer),
//! and 2 KiB / 4 KiB / 8 KiB (F8) / 16 KiB (F6) cartridge ROM banking.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use gndli_plat_sdk::{ButtonMask, PlatformError, PlatformId, PlatformMachine, PlatformSpec};

use crate::atari_shared::{Riot6532, TiaAudio, tia_ntsc_rgb};
use crate::bus::Bus6502;
use crate::cpu::Mos6502;
use crate::nes_mapper::{fnv1a_64, take_slice, take_u8, take_u16, take_u64};

/// Snapshot format magic bytes for [`Atari2600Machine`].
pub const ATARI2600_SNAPSHOT_MAGIC: [u8; 4] = *b"GD26";

const SNAPSHOT_VERSION: u8 = 1;
const SCREEN_W: usize = 160;
const SCREEN_H: usize = 192;
const HBLANK_CLOCKS: u16 = 68;
const CLOCKS_PER_LINE: u16 = 228;
const VBLANK_LINES: u16 = 40;
const TOTAL_LINES: u16 = 262;
const CPU_CLOCK_HZ: u64 = 1_193_182;
const AUDIO_HZ: u64 = 31_400;
// Exact 262-scanline NTSC TIA frame (262 * 76 = 19,912 CPU cycles, ~59.92 Hz);
// differs by 6 cycles from `spec().cycles_per_frame()` nominal 60000/1001 rounding (19,906)
// so each `step_frame` lands cleanly on a scanline boundary.
const CPU_CYCLES_PER_FRAME: u64 = (TOTAL_LINES as u64) * (CLOCKS_PER_LINE as u64 / 3);
const MAX_ROM_BYTES: usize = 16_384;

#[derive(Debug, Clone)]
struct TiaState {
    vsync: bool,
    vblank: bool,
    wsync_halt: bool,
    colup0: u8,
    colup1: u8,
    colupf: u8,
    colubk: u8,
    ctrlpf: u8,
    nusiz0: u8,
    nusiz1: u8,
    refp0: bool,
    refp1: bool,
    pf0: u8,
    pf1: u8,
    pf2: u8,
    grp0: u8,
    grp1: u8,
    grp0_old: u8,
    grp1_old: u8,
    vdelp0: bool,
    vdelp1: bool,
    vdelbl: bool,
    enam0: bool,
    enam1: bool,
    enabl: bool,
    enabl_old: bool,
    resmp0: bool,
    resmp1: bool,
    pos_p0: i16,
    pos_p1: i16,
    pos_m0: i16,
    pos_m1: i16,
    pos_bl: i16,
    hm_p0: i8,
    hm_p1: i8,
    hm_m0: i8,
    hm_m1: i8,
    hm_bl: i8,
    cx: [u8; 8],
    scanline: u16,
    clock: u16,
    framebuffer: Vec<u8>,
}

impl TiaState {
    fn new() -> Self {
        Self {
            vsync: false,
            vblank: false,
            wsync_halt: false,
            colup0: 0,
            colup1: 0,
            colupf: 0,
            colubk: 0,
            ctrlpf: 0,
            nusiz0: 0,
            nusiz1: 0,
            refp0: false,
            refp1: false,
            pf0: 0,
            pf1: 0,
            pf2: 0,
            grp0: 0,
            grp1: 0,
            grp0_old: 0,
            grp1_old: 0,
            vdelp0: false,
            vdelp1: false,
            vdelbl: false,
            enam0: false,
            enam1: false,
            enabl: false,
            enabl_old: false,
            resmp0: false,
            resmp1: false,
            pos_p0: 0,
            pos_p1: 0,
            pos_m0: 0,
            pos_m1: 0,
            pos_bl: 0,
            hm_p0: 0,
            hm_p1: 0,
            hm_m0: 0,
            hm_m1: 0,
            hm_bl: 0,
            cx: [0; 8],
            scanline: 0,
            clock: 0,
            framebuffer: vec![0u8; SCREEN_W * SCREEN_H * 4],
        }
    }

    fn reset(&mut self) {
        *self = Self::new();
    }

    const fn visible_x(&self) -> i16 {
        if self.clock >= HBLANK_CLOCKS {
            (self.clock - HBLANK_CLOCKS) as i16
        } else {
            0
        }
    }

    fn write_reg(&mut self, reg: u8, val: u8, audio: &mut TiaAudio) {
        match reg & 0x3F {
            0x00 => {
                let prev = self.vsync;
                self.vsync = (val & 0x02) != 0;
                if prev && !self.vsync {
                    self.scanline = 3;
                }
            }
            0x01 => self.vblank = (val & 0x02) != 0,
            0x02 => self.wsync_halt = true,
            0x03 => self.clock = 0,
            0x04 => self.nusiz0 = val,
            0x05 => self.nusiz1 = val,
            0x06 => self.colup0 = val,
            0x07 => self.colup1 = val,
            0x08 => self.colupf = val,
            0x09 => self.colubk = val,
            0x0A => self.ctrlpf = val,
            0x0B => self.refp0 = (val & 0x08) != 0,
            0x0C => self.refp1 = (val & 0x08) != 0,
            0x0D => self.pf0 = val,
            0x0E => self.pf1 = val,
            0x0F => self.pf2 = val,
            0x10 => self.pos_p0 = (self.visible_x() + 5) % 160,
            0x11 => self.pos_p1 = (self.visible_x() + 5) % 160,
            0x12 => self.pos_m0 = (self.visible_x() + 4) % 160,
            0x13 => self.pos_m1 = (self.visible_x() + 4) % 160,
            0x14 => self.pos_bl = (self.visible_x() + 4) % 160,
            0x15 => audio.set_ctrl(0, val),
            0x16 => audio.set_ctrl(1, val),
            0x17 => audio.set_freq(0, val),
            0x18 => audio.set_freq(1, val),
            0x19 => audio.set_vol(0, val),
            0x1A => audio.set_vol(1, val),
            0x1B => {
                self.grp1_old = self.grp1;
                self.grp0 = val;
            }
            0x1C => {
                self.grp0_old = self.grp0;
                self.enabl_old = self.enabl;
                self.grp1 = val;
            }
            0x1D => self.enam0 = (val & 0x02) != 0,
            0x1E => self.enam1 = (val & 0x02) != 0,
            0x1F => self.enabl = (val & 0x02) != 0,
            0x20 => self.hm_p0 = (val as i8) >> 4,
            0x21 => self.hm_p1 = (val as i8) >> 4,
            0x22 => self.hm_m0 = (val as i8) >> 4,
            0x23 => self.hm_m1 = (val as i8) >> 4,
            0x24 => self.hm_bl = (val as i8) >> 4,
            0x25 => self.vdelp0 = (val & 1) != 0,
            0x26 => self.vdelp1 = (val & 1) != 0,
            0x27 => self.vdelbl = (val & 1) != 0,
            0x28 => self.resmp0 = (val & 0x02) != 0,
            0x29 => self.resmp1 = (val & 0x02) != 0,
            0x2A => {
                self.pos_p0 = wrap_160(self.pos_p0 - i16::from(self.hm_p0));
                self.pos_p1 = wrap_160(self.pos_p1 - i16::from(self.hm_p1));
                self.pos_m0 = wrap_160(self.pos_m0 - i16::from(self.hm_m0));
                self.pos_m1 = wrap_160(self.pos_m1 - i16::from(self.hm_m1));
                self.pos_bl = wrap_160(self.pos_bl - i16::from(self.hm_bl));
            }
            0x2B => {
                self.hm_p0 = 0;
                self.hm_p1 = 0;
                self.hm_m0 = 0;
                self.hm_m1 = 0;
                self.hm_bl = 0;
            }
            0x2C => self.cx.fill(0),
            _ => {}
        }
    }

    const fn read_reg(&self, reg: u8, buttons: ButtonMask) -> u8 {
        match reg & 0x0F {
            0x00..=0x07 => self.cx[(reg & 0x07) as usize],
            0x0C => {
                if buttons.contains(ButtonMask::A) {
                    0x00
                } else {
                    0x80
                }
            }
            0x0D => 0x80,
            _ => 0,
        }
    }

    fn playfield_pixel(&self, x: usize) -> bool {
        let col = x >> 2; // 0..40
        let bit_idx = if col < 20 {
            col
        } else if (self.ctrlpf & 0x01) != 0 {
            39 - col
        } else {
            col - 20
        };
        if bit_idx < 4 {
            ((self.pf0 >> (bit_idx + 4)) & 1) != 0
        } else if bit_idx < 12 {
            ((self.pf1 >> (11 - bit_idx)) & 1) != 0
        } else {
            ((self.pf2 >> (bit_idx - 12)) & 1) != 0
        }
    }

    fn tick_color_clocks(&mut self, clocks: u32) {
        for _ in 0..clocks {
            if self.scanline >= VBLANK_LINES
                && self.scanline < VBLANK_LINES + SCREEN_H as u16
                && self.clock >= HBLANK_CLOCKS
            {
                let x = (self.clock - HBLANK_CLOCKS) as usize;
                let y = (self.scanline - VBLANK_LINES) as usize;
                let rgb = if self.vblank || self.vsync {
                    [0, 0, 0]
                } else {
                    tia_ntsc_rgb(self.sample_pixel(x))
                };
                let dst = (y * SCREEN_W + x) * 4;
                self.framebuffer[dst] = rgb[0];
                self.framebuffer[dst + 1] = rgb[1];
                self.framebuffer[dst + 2] = rgb[2];
                self.framebuffer[dst + 3] = 0xFF;
            }
            self.clock += 1;
            if self.clock >= CLOCKS_PER_LINE {
                self.clock = 0;
                self.wsync_halt = false;
                self.scanline += 1;
                if self.scanline >= TOTAL_LINES {
                    self.scanline = 0;
                }
            }
        }
    }

    fn sample_pixel(&mut self, x: usize) -> u8 {
        let xi = x as i16;
        let pf = self.playfield_pixel(x);
        let g0 = if self.vdelp0 {
            self.grp0_old
        } else {
            self.grp0
        };
        let g1 = if self.vdelp1 {
            self.grp1_old
        } else {
            self.grp1
        };
        let p0 = player_pixel(xi, self.pos_p0, g0, self.refp0, self.nusiz0);
        let p1 = player_pixel(xi, self.pos_p1, g1, self.refp1, self.nusiz1);
        let m0_w = 1i16 << ((self.nusiz0 >> 4) & 0x03);
        let m1_w = 1i16 << ((self.nusiz1 >> 4) & 0x03);
        let bl_w = 1i16 << ((self.ctrlpf >> 4) & 0x03);
        let m0 = self.enam0 && !self.resmp0 && rect_hit(xi, self.pos_m0, m0_w);
        let m1 = self.enam1 && !self.resmp1 && rect_hit(xi, self.pos_m1, m1_w);
        let bl_on = if self.vdelbl {
            self.enabl_old
        } else {
            self.enabl
        };
        let bl = bl_on && rect_hit(xi, self.pos_bl, bl_w);

        if m0 && p1 {
            self.cx[0] |= 0x80;
        }
        if m0 && p0 {
            self.cx[0] |= 0x40;
        }
        if m1 && p0 {
            self.cx[1] |= 0x80;
        }
        if m1 && p1 {
            self.cx[1] |= 0x40;
        }
        if p0 && pf {
            self.cx[2] |= 0x80;
        }
        if p0 && bl {
            self.cx[2] |= 0x40;
        }
        if p1 && pf {
            self.cx[3] |= 0x80;
        }
        if p1 && bl {
            self.cx[3] |= 0x40;
        }
        if m0 && pf {
            self.cx[4] |= 0x80;
        }
        if m0 && bl {
            self.cx[4] |= 0x40;
        }
        if m1 && pf {
            self.cx[5] |= 0x80;
        }
        if m1 && bl {
            self.cx[5] |= 0x40;
        }
        if bl && pf {
            self.cx[6] |= 0x80;
        }
        if p0 && p1 {
            self.cx[7] |= 0x80;
        }
        if m0 && m1 {
            self.cx[7] |= 0x40;
        }

        let pf_color = if (self.ctrlpf & 0x02) != 0 && (self.ctrlpf & 0x04) == 0 {
            if x < 80 { self.colup0 } else { self.colup1 }
        } else {
            self.colupf
        };
        let pf_priority = (self.ctrlpf & 0x04) != 0;
        if pf_priority && (pf || bl) {
            return pf_color;
        }
        if p0 || m0 {
            return self.colup0;
        }
        if p1 || m1 {
            return self.colup1;
        }
        if pf || bl {
            return pf_color;
        }
        self.colubk
    }

    fn encode_state(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&[
            u8::from(self.vsync),
            u8::from(self.vblank),
            u8::from(self.wsync_halt),
            self.colup0,
            self.colup1,
            self.colupf,
            self.colubk,
            self.ctrlpf,
            self.nusiz0,
            self.nusiz1,
            u8::from(self.refp0),
            u8::from(self.refp1),
            self.pf0,
            self.pf1,
            self.pf2,
            self.grp0,
            self.grp1,
            self.grp0_old,
            self.grp1_old,
            u8::from(self.vdelp0),
            u8::from(self.vdelp1),
            u8::from(self.vdelbl),
            u8::from(self.enam0),
            u8::from(self.enam1),
            u8::from(self.enabl),
            u8::from(self.enabl_old),
            u8::from(self.resmp0),
            u8::from(self.resmp1),
            self.hm_p0 as u8,
            self.hm_p1 as u8,
            self.hm_m0 as u8,
            self.hm_m1 as u8,
            self.hm_bl as u8,
        ]);
        for p in [
            self.pos_p0,
            self.pos_p1,
            self.pos_m0,
            self.pos_m1,
            self.pos_bl,
        ] {
            out.extend_from_slice(&(p as u16).to_le_bytes());
        }
        out.extend_from_slice(&self.cx);
        out.extend_from_slice(&self.scanline.to_le_bytes());
        out.extend_from_slice(&self.clock.to_le_bytes());
        out.extend_from_slice(&self.framebuffer);
    }

    fn decode_state(&mut self, data: &[u8], pos: &mut usize) -> Result<(), PlatformError> {
        let s = take_slice(data, pos, 33)?;
        self.vsync = s[0] != 0;
        self.vblank = s[1] != 0;
        self.wsync_halt = s[2] != 0;
        self.colup0 = s[3];
        self.colup1 = s[4];
        self.colupf = s[5];
        self.colubk = s[6];
        self.ctrlpf = s[7];
        self.nusiz0 = s[8];
        self.nusiz1 = s[9];
        self.refp0 = s[10] != 0;
        self.refp1 = s[11] != 0;
        self.pf0 = s[12];
        self.pf1 = s[13];
        self.pf2 = s[14];
        self.grp0 = s[15];
        self.grp1 = s[16];
        self.grp0_old = s[17];
        self.grp1_old = s[18];
        self.vdelp0 = s[19] != 0;
        self.vdelp1 = s[20] != 0;
        self.vdelbl = s[21] != 0;
        self.enam0 = s[22] != 0;
        self.enam1 = s[23] != 0;
        self.enabl = s[24] != 0;
        self.enabl_old = s[25] != 0;
        self.resmp0 = s[26] != 0;
        self.resmp1 = s[27] != 0;
        self.hm_p0 = s[28] as i8;
        self.hm_p1 = s[29] as i8;
        self.hm_m0 = s[30] as i8;
        self.hm_m1 = s[31] as i8;
        self.hm_bl = s[32] as i8;
        self.pos_p0 = (take_u16(data, pos)? as i16).clamp(0, 159);
        self.pos_p1 = (take_u16(data, pos)? as i16).clamp(0, 159);
        self.pos_m0 = (take_u16(data, pos)? as i16).clamp(0, 159);
        self.pos_m1 = (take_u16(data, pos)? as i16).clamp(0, 159);
        self.pos_bl = (take_u16(data, pos)? as i16).clamp(0, 159);
        self.cx.copy_from_slice(take_slice(data, pos, 8)?);
        let scanline = take_u16(data, pos)?;
        let clock = take_u16(data, pos)?;
        if scanline >= TOTAL_LINES || clock >= CLOCKS_PER_LINE {
            return Err(PlatformError::InvalidSnapshot("invalid TIA beam position"));
        }
        self.scanline = scanline;
        self.clock = clock;
        self.framebuffer
            .copy_from_slice(take_slice(data, pos, SCREEN_W * SCREEN_H * 4)?);
        Ok(())
    }
}

const fn wrap_160(v: i16) -> i16 {
    let mut r = v % 160;
    if r < 0 {
        r += 160;
    }
    r
}

const fn rect_hit(x: i16, start: i16, width: i16) -> bool {
    let dx = wrap_160(x - start);
    dx < width
}

fn player_pixel(x: i16, start: i16, gfx: u8, reflect: bool, nusiz: u8) -> bool {
    if gfx == 0 {
        return false;
    }
    let scale = match nusiz & 0x07 {
        5 => 2i16,
        7 => 4i16,
        _ => 1i16,
    };
    let offsets: [i16; 3] = match nusiz & 0x07 {
        1 => [0, 16, -1],
        2 => [0, 32, -1],
        3 => [0, 16, 32],
        4 => [0, 64, -1],
        6 => [0, 32, 64],
        _ => [0, -1, -1],
    };
    let width = 8 * scale;
    for off in offsets {
        if off < 0 {
            continue;
        }
        let dx = wrap_160(x - wrap_160(start + off));
        if dx < width {
            let bit = (dx / scale) as u8;
            let shift = if reflect { bit } else { 7 - bit };
            if ((gfx >> shift) & 1) != 0 {
                return true;
            }
        }
    }
    false
}

#[derive(Debug, Clone)]
struct Atari2600Bus {
    tia: TiaState,
    audio: TiaAudio,
    riot: Riot6532,
    rom: Vec<u8>,
    rom_hash: u64,
    bank: usize,
}

impl Atari2600Bus {
    fn new() -> Self {
        let mut rom = vec![0xEAu8; 4_096];
        rom[0] = 0x4C;
        rom[1] = 0x00;
        rom[2] = 0xF0;
        rom[0x0FFC] = 0x00;
        rom[0x0FFD] = 0xF0;
        let rom_hash = fnv1a_64(&rom);
        Self {
            tia: TiaState::new(),
            audio: TiaAudio::new(CPU_CLOCK_HZ, AUDIO_HZ),
            riot: Riot6532::new(),
            rom,
            rom_hash,
            bank: 0,
        }
    }

    fn reset(&mut self) {
        self.tia.reset();
        self.audio.reset();
        self.riot.reset();
        self.bank = 0;
    }

    fn check_bankswitch(&mut self, addr13: u16) {
        match self.rom.len() {
            8_192 => {
                if addr13 == 0x1FF8 {
                    self.bank = 0;
                } else if addr13 == 0x1FF9 {
                    self.bank = 1;
                }
            }
            16_384 if (0x1FF6..=0x1FF9).contains(&addr13) => {
                self.bank = (addr13 - 0x1FF6) as usize;
            }
            _ => {}
        }
    }
}

impl Bus6502 for Atari2600Bus {
    fn read(&mut self, addr: u16) -> u8 {
        let a = addr & 0x1FFF;
        if (a & 0x1000) != 0 {
            self.check_bankswitch(a);
            let off = (a & 0x0FFF) as usize;
            let idx = (self.bank * 4_096 + off) % self.rom.len();
            self.rom[idx]
        } else if (a & 0x0080) == 0 {
            self.tia.read_reg((a & 0x0F) as u8, self.riot.buttons())
        } else if (a & 0x0200) == 0 {
            self.riot.ram[(a & 0x7F) as usize]
        } else {
            self.riot.read_io(a & 0x1F)
        }
    }

    fn write(&mut self, addr: u16, val: u8) {
        let a = addr & 0x1FFF;
        if (a & 0x1000) != 0 {
            self.check_bankswitch(a);
        } else if (a & 0x0080) == 0 {
            self.tia.write_reg((a & 0x3F) as u8, val, &mut self.audio);
        } else if (a & 0x0200) == 0 {
            self.riot.ram[(a & 0x7F) as usize] = val;
        } else {
            self.riot.write_io(a & 0x1F, val);
        }
    }
}

/// Full Atari 2600 emulator (`PlatformId::Atari2600`, 160x192, 31,400 Hz audio).
#[derive(Debug, Clone)]
pub struct Atari2600Machine {
    cpu: Mos6502,
    bus: Atari2600Bus,
    cycle_debt: u8,
}

impl Default for Atari2600Machine {
    fn default() -> Self {
        Self::new()
    }
}

impl Atari2600Machine {
    /// Creates a new Atari 2600 machine loaded with a default 4 KiB NOP ROM.
    #[must_use]
    pub fn new() -> Self {
        let mut m = Self {
            cpu: Mos6502::new(),
            bus: Atari2600Bus::new(),
            cycle_debt: 0,
        };
        m.reset();
        m
    }

    /// Returns a read-only reference to the inner 6507/6502 CPU core.
    #[must_use]
    pub const fn cpu(&self) -> &Mos6502 {
        &self.cpu
    }

    /// Reads a byte from the 128-byte RIOT RAM (`0x00..0x80`).
    #[must_use]
    pub fn peek_ram(&self, offset: u8) -> u8 {
        self.bus.riot.ram[(offset & 0x7F) as usize]
    }

    fn step_one(&mut self) -> Result<u32, PlatformError> {
        let used = if self.bus.tia.wsync_halt {
            1
        } else {
            self.cpu.step(&mut self.bus)?
        };
        self.bus.tia.tick_color_clocks(used * 3);
        self.bus.riot.tick(used);
        self.bus.audio.tick_cpu_cycles(used);
        Ok(used)
    }
}

impl PlatformMachine for Atari2600Machine {
    fn spec(&self) -> &PlatformSpec {
        PlatformId::Atari2600.spec()
    }

    fn reset(&mut self) {
        self.bus.reset();
        self.cycle_debt = 0;
        let _reset_cycles = self.cpu.reset(&mut self.bus);
    }

    fn load_rom(&mut self, rom: &[u8]) -> Result<(), PlatformError> {
        if rom.is_empty() {
            return Err(PlatformError::InvalidRom(String::from(
                "Atari 2600 ROM is empty",
            )));
        }
        if rom.len() > MAX_ROM_BYTES {
            return Err(PlatformError::InvalidRom(format!(
                "Atari 2600 ROM exceeds {MAX_ROM_BYTES} bytes, got {}",
                rom.len()
            )));
        }
        if !matches!(rom.len(), 2_048 | 4_096 | 8_192 | 16_384) {
            return Err(PlatformError::InvalidRom(format!(
                "Atari 2600 ROM must be 2K, 4K, 8K (F8), or 16K (F6), got {} bytes",
                rom.len()
            )));
        }
        self.bus.rom = rom.to_vec();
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
        let budget = CPU_CYCLES_PER_FRAME;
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
        &self.bus.tia.framebuffer
    }

    fn drain_audio_i16(&mut self) -> Vec<i16> {
        self.bus.audio.drain()
    }

    fn set_buttons(&mut self, mask: ButtonMask) {
        self.bus.riot.set_buttons(mask);
    }

    fn snapshot(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(131_072);
        out.extend_from_slice(&ATARI2600_SNAPSHOT_MAGIC);
        out.push(SNAPSHOT_VERSION);
        out.extend_from_slice(&self.bus.rom_hash.to_le_bytes());
        out.extend_from_slice(&self.cpu.encode_state());
        out.push(self.cycle_debt);
        out.push(self.bus.bank as u8);
        self.bus.tia.encode_state(&mut out);
        self.bus.riot.encode_state(&mut out);
        self.bus.audio.encode_state(&mut out);
        out
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), PlatformError> {
        let mut pos = 0usize;
        if take_slice(data, &mut pos, 4)? != ATARI2600_SNAPSHOT_MAGIC {
            return Err(PlatformError::InvalidSnapshot(
                "Atari 2600 snapshot magic mismatch",
            ));
        }
        if take_u8(data, &mut pos)? != SNAPSHOT_VERSION {
            return Err(PlatformError::InvalidSnapshot(
                "unsupported Atari 2600 snapshot version",
            ));
        }
        if take_u64(data, &mut pos)? != self.bus.rom_hash {
            return Err(PlatformError::InvalidSnapshot(
                "Atari 2600 snapshot ROM hash mismatch",
            ));
        }
        let mut next = self.clone();
        next.decode_payload(data, pos)?;
        *self = next;
        Ok(())
    }
}

impl Atari2600Machine {
    fn decode_payload(&mut self, data: &[u8], mut pos: usize) -> Result<(), PlatformError> {
        let cpu_bytes = take_slice(data, &mut pos, Mos6502::STATE_LEN)?;
        self.cpu.decode_state(cpu_bytes)?;
        self.cycle_debt = take_u8(data, &mut pos)?;
        let bank = usize::from(take_u8(data, &mut pos)?);
        let bank_count = (self.bus.rom.len() / 4_096).max(1);
        if bank >= bank_count {
            return Err(PlatformError::InvalidSnapshot("invalid Atari 2600 bank"));
        }
        self.bus.bank = bank;
        self.bus.tia.decode_state(data, &mut pos)?;
        self.bus.riot.decode_state(data, &mut pos)?;
        self.bus.audio.decode_state(data, &mut pos)?;
        if pos != data.len() {
            return Err(PlatformError::InvalidSnapshot(
                "trailing Atari 2600 snapshot bytes",
            ));
        }
        Ok(())
    }
}
