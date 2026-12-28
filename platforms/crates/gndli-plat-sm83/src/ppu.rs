// SPDX-License-Identifier: MIT OR Apache-2.0
//! Game Boy / Game Boy Color Picture Processing Unit (PPU).
//!
//! Renders 160x144 RGBA8888 frames at the 4,194,304 Hz base dot clock (456 dots
//! per scanline, 154 scanlines per frame = 70,224 dots/frame). Supports modes
//! 0–3, BG/Window/OBJ (8x8 and 8x16, flips, priority, 10 sprites/line), VBlank
//! and edge-triggered STAT IRQs, plus CGB dual VRAM banks (`VBK`), BG tile
//! attributes, and 15-bit BGR555 palette RAM (`BGPI`/`BGPD`/`OBPI`/`OBPD`).

use alloc::vec;
use alloc::vec::Vec;
use gndli_plat_sdk::PlatformError;

use crate::snap::SnapCursor;

const SCREEN_WIDTH: usize = 160;
const SCREEN_HEIGHT: usize = 144;
const FB_SIZE: usize = SCREEN_WIDTH * SCREEN_HEIGHT * 4;
const DOTS_PER_LINE: u16 = 456;
const TOTAL_LINES: u8 = 154;
const MODE2_DOTS: u16 = 80;
const MODE3_END: u16 = 252;
const VRAM_BANK_SIZE: usize = 8 * 1024;
const VRAM_TOTAL_SIZE: usize = VRAM_BANK_SIZE * 2;
const OAM_SIZE: usize = 160;
const CRAM_SIZE: usize = 64;

const DMG_PALETTE: [[u8; 4]; 4] = [
    [0xE0, 0xF8, 0xD0, 0xFF],
    [0x88, 0xC0, 0x70, 0xFF],
    [0x34, 0x68, 0x56, 0xFF],
    [0x08, 0x18, 0x20, 0xFF],
];

const CGB_BLANK: [u8; 4] = [0xFF, 0xFF, 0xFF, 0xFF];

/// Interrupt and HBlank events produced while advancing the PPU.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PpuEvents {
    pub(crate) vblank_irq: bool,
    pub(crate) stat_irq: bool,
    pub(crate) hblank_count: u16,
}

#[derive(Clone, Copy, Default)]
struct BgPixel {
    color_id: u8,
    cgb_priority: bool,
}

#[derive(Clone, Copy, Default)]
struct SpriteEntry {
    oam_idx: u8,
    y: i32,
    x: i32,
    tile: u8,
    flags: u8,
}

/// Game Boy / Game Boy Color PPU state.
#[derive(Debug, Clone)]
pub(crate) struct Ppu {
    cgb_mode: bool,
    vram: Vec<u8>,
    oam: [u8; OAM_SIZE],
    framebuffer: Vec<u8>,
    vbk: u8,
    lcdc: u8,
    stat_enable: u8,
    mode: u8,
    stat_irq_line: bool,
    scy: u8,
    scx: u8,
    ly: u8,
    lyc: u8,
    bgp: u8,
    obp0: u8,
    obp1: u8,
    wy: u8,
    wx: u8,
    dot: u16,
    window_line: u8,
    window_wy_triggered: bool,
    bgpi: u8,
    obpi: u8,
    bg_cram: [u8; CRAM_SIZE],
    ob_cram: [u8; CRAM_SIZE],
}

impl Ppu {
    /// Creates a new PPU configured for DMG (`false`) or CGB (`true`).
    pub(crate) fn new(cgb_mode: bool) -> Self {
        let mut ppu = Self {
            cgb_mode,
            vram: vec![0u8; VRAM_TOTAL_SIZE],
            oam: [0u8; OAM_SIZE],
            framebuffer: vec![0u8; FB_SIZE],
            vbk: 0,
            lcdc: 0x91,
            stat_enable: 0,
            mode: 2,
            stat_irq_line: false,
            scy: 0,
            scx: 0,
            ly: 0,
            lyc: 0,
            bgp: 0xFC,
            obp0: 0xFF,
            obp1: 0xFF,
            wy: 0,
            wx: 0,
            dot: 0,
            window_line: 0,
            window_wy_triggered: false,
            bgpi: 0,
            obpi: 0,
            bg_cram: [0xFF; CRAM_SIZE],
            ob_cram: [0x00; CRAM_SIZE],
        };
        ppu.clear_framebuffer();
        ppu
    }

    /// Resets VRAM, OAM, palettes, registers, and framebuffer.
    pub(crate) fn reset(&mut self) {
        self.vram.fill(0);
        self.oam.fill(0);
        self.vbk = 0;
        self.lcdc = 0x91;
        self.stat_enable = 0;
        self.mode = 2;
        self.stat_irq_line = false;
        self.scy = 0;
        self.scx = 0;
        self.ly = 0;
        self.lyc = 0;
        self.bgp = 0xFC;
        self.obp0 = 0xFF;
        self.obp1 = 0xFF;
        self.wy = 0;
        self.wx = 0;
        self.dot = 0;
        self.window_line = 0;
        self.window_wy_triggered = false;
        self.bgpi = 0;
        self.obpi = 0;
        self.bg_cram.fill(0xFF);
        self.ob_cram.fill(0x00);
        self.clear_framebuffer();
    }

    /// Returns the packed 160x144 RGBA8888 framebuffer.
    pub(crate) fn framebuffer_rgba(&self) -> &[u8] {
        &self.framebuffer
    }

    /// Reads a byte from the currently selected VRAM bank (`0x8000..=0x9FFF`).
    pub(crate) fn read_vram(&self, addr: u16) -> u8 {
        let bank = if self.cgb_mode {
            usize::from(self.vbk & 0x01)
        } else {
            0
        };
        let off = usize::from(addr.wrapping_sub(0x8000)) & (VRAM_BANK_SIZE - 1);
        self.vram[bank * VRAM_BANK_SIZE + off]
    }

    /// Writes a byte to the currently selected VRAM bank (`0x8000..=0x9FFF`).
    pub(crate) fn write_vram(&mut self, addr: u16, val: u8) {
        let bank = if self.cgb_mode {
            usize::from(self.vbk & 0x01)
        } else {
            0
        };
        let off = usize::from(addr.wrapping_sub(0x8000)) & (VRAM_BANK_SIZE - 1);
        self.vram[bank * VRAM_BANK_SIZE + off] = val;
    }

    /// Writes a byte to the currently selected VRAM bank by 13-bit offset (for GDMA/HDMA).
    pub(crate) fn write_vram_offset(&mut self, offset: u16, val: u8) {
        let bank = if self.cgb_mode {
            usize::from(self.vbk & 0x01)
        } else {
            0
        };
        let off = usize::from(offset) & (VRAM_BANK_SIZE - 1);
        self.vram[bank * VRAM_BANK_SIZE + off] = val;
    }

    /// Reads a byte from OAM (`0xFE00..=0xFE9F`).
    pub(crate) fn read_oam(&self, addr: u16) -> u8 {
        let idx = usize::from(addr.wrapping_sub(0xFE00));
        if idx < OAM_SIZE { self.oam[idx] } else { 0xFF }
    }

    /// Writes a byte to OAM (`0xFE00..=0xFE9F`).
    pub(crate) fn write_oam(&mut self, addr: u16, val: u8) {
        let idx = usize::from(addr.wrapping_sub(0xFE00));
        if idx < OAM_SIZE {
            self.oam[idx] = val;
        }
    }

    /// Writes a single OAM byte during OAM DMA.
    pub(crate) fn write_oam_index(&mut self, idx: usize, val: u8) {
        if idx < OAM_SIZE {
            self.oam[idx] = val;
        }
    }

    /// Reads a PPU I/O register.
    pub(crate) fn read_reg(&self, addr: u16) -> u8 {
        match addr {
            0xFF40 => self.lcdc,
            0xFF41 => {
                let coinc = if self.ly == self.lyc { 0x04 } else { 0x00 };
                let mode_bits = if self.lcd_enabled() { self.mode } else { 0 };
                0x80 | (self.stat_enable & 0x78) | coinc | mode_bits
            }
            0xFF42 => self.scy,
            0xFF43 => self.scx,
            0xFF44 => self.ly,
            0xFF45 => self.lyc,
            0xFF47 => self.bgp,
            0xFF48 => self.obp0,
            0xFF49 => self.obp1,
            0xFF4A => self.wy,
            0xFF4B => self.wx,
            0xFF4F if self.cgb_mode => 0xFE | (self.vbk & 0x01),
            0xFF68 if self.cgb_mode => 0x40 | (self.bgpi & 0xBF),
            0xFF69 if self.cgb_mode => self.bg_cram[usize::from(self.bgpi & 0x3F)],
            0xFF6A if self.cgb_mode => 0x40 | (self.obpi & 0xBF),
            0xFF6B if self.cgb_mode => self.ob_cram[usize::from(self.obpi & 0x3F)],
            _ => 0xFF,
        }
    }

    /// Writes a PPU I/O register. Returns `true` if a STAT IRQ rising edge fired.
    pub(crate) fn write_reg(&mut self, addr: u16, val: u8) -> bool {
        match addr {
            0xFF40 => {
                let was_on = self.lcd_enabled();
                self.lcdc = val;
                let now_on = self.lcd_enabled();
                if was_on && !now_on {
                    self.ly = 0;
                    self.dot = 0;
                    self.mode = 0;
                    self.window_line = 0;
                    self.window_wy_triggered = false;
                    self.stat_irq_line = false;
                    self.clear_framebuffer();
                    false
                } else if !was_on && now_on {
                    self.ly = 0;
                    self.dot = 0;
                    self.mode = 2;
                    self.window_line = 0;
                    self.window_wy_triggered = false;
                    self.update_stat_irq()
                } else {
                    false
                }
            }
            0xFF41 => {
                self.stat_enable = val & 0x78;
                self.lcd_enabled() && self.update_stat_irq()
            }
            0xFF42 => {
                self.scy = val;
                false
            }
            0xFF43 => {
                self.scx = val;
                false
            }
            0xFF45 => {
                self.lyc = val;
                self.lcd_enabled() && self.update_stat_irq()
            }
            0xFF47 => {
                self.bgp = val;
                false
            }
            0xFF48 => {
                self.obp0 = val;
                false
            }
            0xFF49 => {
                self.obp1 = val;
                false
            }
            0xFF4A => {
                self.wy = val;
                false
            }
            0xFF4B => {
                self.wx = val;
                false
            }
            0xFF4F if self.cgb_mode => {
                self.vbk = val & 0x01;
                false
            }
            0xFF68 if self.cgb_mode => {
                self.bgpi = val & 0xBF;
                false
            }
            0xFF69 if self.cgb_mode => {
                let idx = usize::from(self.bgpi & 0x3F);
                self.bg_cram[idx] = val;
                if (self.bgpi & 0x80) != 0 {
                    let next = (self.bgpi.wrapping_add(1)) & 0x3F;
                    self.bgpi = 0x80 | next;
                }
                false
            }
            0xFF6A if self.cgb_mode => {
                self.obpi = val & 0xBF;
                false
            }
            0xFF6B if self.cgb_mode => {
                let idx = usize::from(self.obpi & 0x3F);
                self.ob_cram[idx] = val;
                if (self.obpi & 0x80) != 0 {
                    let next = (self.obpi.wrapping_add(1)) & 0x3F;
                    self.obpi = 0x80 | next;
                }
                false
            }
            _ => false,
        }
    }

    /// Advances the PPU by `dots` base dots (4,194,304 Hz).
    pub(crate) fn tick(&mut self, mut dots: u32) -> PpuEvents {
        let mut events = PpuEvents::default();
        if !self.lcd_enabled() {
            return events;
        }
        while dots > 0 {
            let next_boundary = if usize::from(self.ly) >= SCREEN_HEIGHT {
                DOTS_PER_LINE
            } else if self.dot < MODE2_DOTS {
                MODE2_DOTS
            } else if self.dot < MODE3_END {
                MODE3_END
            } else {
                DOTS_PER_LINE
            };
            let step = dots.min(u32::from(next_boundary - self.dot));
            self.dot += step as u16;
            dots -= step;

            if usize::from(self.ly) < SCREEN_HEIGHT {
                if self.dot == MODE2_DOTS {
                    self.mode = 3;
                    if self.update_stat_irq() {
                        events.stat_irq = true;
                    }
                } else if self.dot == MODE3_END {
                    self.mode = 0;
                    self.render_scanline();
                    events.hblank_count = events.hblank_count.saturating_add(1);
                    if self.update_stat_irq() {
                        events.stat_irq = true;
                    }
                } else if self.dot == DOTS_PER_LINE {
                    self.dot = 0;
                    self.ly += 1;
                    if usize::from(self.ly) == SCREEN_HEIGHT {
                        self.mode = 1;
                        events.vblank_irq = true;
                        self.window_line = 0;
                        self.window_wy_triggered = false;
                    } else {
                        self.mode = 2;
                    }
                    if self.update_stat_irq() {
                        events.stat_irq = true;
                    }
                }
            } else if self.dot == DOTS_PER_LINE {
                self.dot = 0;
                self.ly += 1;
                if self.ly >= TOTAL_LINES {
                    self.ly = 0;
                    self.mode = 2;
                }
                if self.update_stat_irq() {
                    events.stat_irq = true;
                }
            }
        }
        events
    }

    /// Appends full PPU state (including framebuffer) to `out`.
    pub(crate) fn write_snapshot(&self, out: &mut Vec<u8>) {
        out.push(u8::from(self.cgb_mode));
        out.extend_from_slice(&self.vram);
        out.extend_from_slice(&self.oam);
        out.extend_from_slice(&self.framebuffer);
        out.push(self.vbk);
        out.push(self.lcdc);
        out.push(self.stat_enable);
        out.push(self.mode);
        out.push(u8::from(self.stat_irq_line));
        out.push(self.scy);
        out.push(self.scx);
        out.push(self.ly);
        out.push(self.lyc);
        out.push(self.bgp);
        out.push(self.obp0);
        out.push(self.obp1);
        out.push(self.wy);
        out.push(self.wx);
        out.extend_from_slice(&self.dot.to_le_bytes());
        out.push(self.window_line);
        out.push(u8::from(self.window_wy_triggered));
        out.push(self.bgpi);
        out.push(self.obpi);
        out.extend_from_slice(&self.bg_cram);
        out.extend_from_slice(&self.ob_cram);
    }

    /// Reads full PPU state from `cur`, validating against `expected_cgb`.
    pub(crate) fn read_snapshot(
        cur: &mut SnapCursor<'_>,
        expected_cgb: bool,
    ) -> Result<Self, PlatformError> {
        let cgb_mode = cur.read_bool()?;
        if cgb_mode != expected_cgb {
            return Err(PlatformError::InvalidSnapshot("snapshot PPU mode mismatch"));
        }
        let mut vram = vec![0u8; VRAM_TOTAL_SIZE];
        cur.read_into(&mut vram)?;
        let mut oam = [0u8; OAM_SIZE];
        cur.read_into(&mut oam)?;
        let mut framebuffer = vec![0u8; FB_SIZE];
        cur.read_into(&mut framebuffer)?;
        let vbk = cur.read_u8()? & 0x01;
        let lcdc = cur.read_u8()?;
        let stat_enable = cur.read_u8()? & 0x78;
        let mode = cur.read_u8()? & 0x03;
        let stat_irq_line = cur.read_bool()?;
        let scy = cur.read_u8()?;
        let scx = cur.read_u8()?;
        let ly = cur.read_u8()?;
        if ly >= TOTAL_LINES {
            return Err(PlatformError::InvalidSnapshot(
                "snapshot PPU LY out of range",
            ));
        }
        let lyc = cur.read_u8()?;
        let bgp = cur.read_u8()?;
        let obp0 = cur.read_u8()?;
        let obp1 = cur.read_u8()?;
        let wy = cur.read_u8()?;
        let wx = cur.read_u8()?;
        let dot = cur.read_u16()?;
        if dot >= DOTS_PER_LINE {
            return Err(PlatformError::InvalidSnapshot(
                "snapshot PPU dot out of range",
            ));
        }
        let window_line = cur.read_u8()?;
        let window_wy_triggered = cur.read_bool()?;
        let bgpi = cur.read_u8()? & 0xBF;
        let obpi = cur.read_u8()? & 0xBF;
        let mut bg_cram = [0u8; CRAM_SIZE];
        cur.read_into(&mut bg_cram)?;
        let mut ob_cram = [0u8; CRAM_SIZE];
        cur.read_into(&mut ob_cram)?;
        Ok(Self {
            cgb_mode,
            vram,
            oam,
            framebuffer,
            vbk,
            lcdc,
            stat_enable,
            mode,
            stat_irq_line,
            scy,
            scx,
            ly,
            lyc,
            bgp,
            obp0,
            obp1,
            wy,
            wx,
            dot,
            window_line,
            window_wy_triggered,
            bgpi,
            obpi,
            bg_cram,
            ob_cram,
        })
    }

    const fn lcd_enabled(&self) -> bool {
        (self.lcdc & 0x80) != 0
    }

    fn clear_framebuffer(&mut self) {
        let blank = if self.cgb_mode {
            CGB_BLANK
        } else {
            DMG_PALETTE[0]
        };
        for idx in 0..(SCREEN_WIDTH * SCREEN_HEIGHT) {
            let off = idx * 4;
            self.framebuffer[off..off + 4].copy_from_slice(&blank);
        }
    }

    fn update_stat_irq(&mut self) -> bool {
        let lyc_match = self.ly == self.lyc;
        let level = ((self.stat_enable & 0x40) != 0 && lyc_match)
            || ((self.stat_enable & 0x08) != 0 && self.mode == 0)
            || ((self.stat_enable & 0x10) != 0 && self.mode == 1)
            || ((self.stat_enable & 0x20) != 0 && self.mode == 2);
        let rising = level && !self.stat_irq_line;
        self.stat_irq_line = level;
        rising
    }

    fn render_scanline(&mut self) {
        let ly = usize::from(self.ly);
        if ly >= SCREEN_HEIGHT {
            return;
        }
        if self.ly == self.wy {
            self.window_wy_triggered = true;
        }
        let bg_win_enable = (self.lcdc & 0x01) != 0;
        let unsigned_data = (self.lcdc & 0x10) != 0;
        let bg_map_base = if (self.lcdc & 0x08) != 0 {
            0x1C00usize
        } else {
            0x1800usize
        };
        let win_map_base = if (self.lcdc & 0x40) != 0 {
            0x1C00usize
        } else {
            0x1800usize
        };
        let win_active = (self.lcdc & 0x20) != 0
            && self.window_wy_triggered
            && self.wx <= 166
            && (self.cgb_mode || bg_win_enable);

        let mut bg_info = [BgPixel::default(); SCREEN_WIDTH];
        let mut drew_window = false;
        let row_base = ly * SCREEN_WIDTH * 4;

        for (x, bg_slot) in bg_info.iter_mut().enumerate() {
            let rgba = if !self.cgb_mode && !bg_win_enable {
                *bg_slot = BgPixel {
                    color_id: 0,
                    cgb_priority: false,
                };
                DMG_PALETTE[0]
            } else {
                let in_window = win_active && (x + 7) >= usize::from(self.wx);
                let map_base: usize;
                let map_x: usize;
                let map_y: usize;
                if in_window {
                    drew_window = true;
                    map_base = win_map_base;
                    map_x = (x + 7 - usize::from(self.wx)) & 0xFF;
                    map_y = usize::from(self.window_line);
                } else {
                    map_base = bg_map_base;
                    map_x = (x + usize::from(self.scx)) & 0xFF;
                    map_y = (ly + usize::from(self.scy)) & 0xFF;
                }
                let map_off = map_base + (map_y / 8) * 32 + (map_x / 8);
                let tile_id = self.vram[map_off];
                let attr = if self.cgb_mode {
                    self.vram[VRAM_BANK_SIZE + map_off]
                } else {
                    0
                };
                let pal_idx = attr & 0x07;
                let tile_bank = usize::from((attr >> 3) & 0x01);
                let h_flip = (attr & 0x20) != 0;
                let v_flip = (attr & 0x40) != 0;
                let cgb_priority = (attr & 0x80) != 0;
                let bit = if h_flip { map_x & 7 } else { 7 - (map_x & 7) } as u8;
                let fine_y = if v_flip { 7 - (map_y & 7) } else { map_y & 7 };
                let tile_addr = tile_bank * VRAM_BANK_SIZE
                    + tile_data_offset(tile_id, unsigned_data)
                    + fine_y * 2;
                let lo = self.vram[tile_addr];
                let hi = self.vram[tile_addr + 1];
                let color_id = ((lo >> bit) & 1) | (((hi >> bit) & 1) << 1);
                *bg_slot = BgPixel {
                    color_id,
                    cgb_priority,
                };
                if self.cgb_mode {
                    cgb_color(&self.bg_cram, pal_idx, color_id)
                } else {
                    dmg_color(self.bgp, color_id)
                }
            };
            let px_off = row_base + x * 4;
            self.framebuffer[px_off..px_off + 4].copy_from_slice(&rgba);
        }

        if drew_window {
            self.window_line = self.window_line.wrapping_add(1);
        }

        if (self.lcdc & 0x02) != 0 {
            self.render_sprites(ly, row_base, bg_win_enable, &bg_info);
        }
    }

    fn render_sprites(
        &mut self,
        ly: usize,
        row_base: usize,
        bg_win_enable: bool,
        bg_info: &[BgPixel; SCREEN_WIDTH],
    ) {
        let sprite_height: i32 = if (self.lcdc & 0x04) != 0 { 16 } else { 8 };
        let ly_i = ly as i32;
        let mut sprites = [SpriteEntry::default(); 10];
        let mut count = 0usize;

        for oam_idx in 0..40usize {
            let base = oam_idx * 4;
            let y = i32::from(self.oam[base]) - 16;
            if ly_i >= y && ly_i < y + sprite_height {
                sprites[count] = SpriteEntry {
                    oam_idx: oam_idx as u8,
                    y,
                    x: i32::from(self.oam[base + 1]) - 8,
                    tile: self.oam[base + 2],
                    flags: self.oam[base + 3],
                };
                count += 1;
                if count == 10 {
                    break;
                }
            }
        }

        if !self.cgb_mode && count > 1 {
            sprites[..count].sort_by(|a, b| a.x.cmp(&b.x).then_with(|| a.oam_idx.cmp(&b.oam_idx)));
        }

        let mut obj_claimed = [false; SCREEN_WIDTH];
        for sprite in &sprites[..count] {
            let y_flip = (sprite.flags & 0x40) != 0;
            let x_flip = (sprite.flags & 0x20) != 0;
            let behind_bg = (sprite.flags & 0x80) != 0;
            let mut row = ly_i - sprite.y;
            if y_flip {
                row = sprite_height - 1 - row;
            }
            let tile_num = if sprite_height == 16 {
                sprite.tile & 0xFE
            } else {
                sprite.tile
            };
            let tile_bank = if self.cgb_mode {
                usize::from((sprite.flags >> 3) & 0x01)
            } else {
                0
            };
            let tile_addr =
                tile_bank * VRAM_BANK_SIZE + usize::from(tile_num) * 16 + (row as usize) * 2;
            let lo = self.vram[tile_addr];
            let hi = self.vram[tile_addr + 1];

            for col in 0..8i32 {
                let px = sprite.x + col;
                if !(0..SCREEN_WIDTH as i32).contains(&px) {
                    continue;
                }
                let px_u = px as usize;
                let bit = if x_flip { col as u8 } else { (7 - col) as u8 };
                let color_id = ((lo >> bit) & 1) | (((hi >> bit) & 1) << 1);
                if color_id == 0 || obj_claimed[px_u] {
                    continue;
                }
                obj_claimed[px_u] = true;
                let bg = bg_info[px_u];
                let hidden = if self.cgb_mode {
                    bg_win_enable && bg.color_id != 0 && (bg.cgb_priority || behind_bg)
                } else {
                    behind_bg && bg.color_id != 0
                };
                if hidden {
                    continue;
                }
                let rgba = if self.cgb_mode {
                    cgb_color(&self.ob_cram, sprite.flags & 0x07, color_id)
                } else {
                    let pal = if (sprite.flags & 0x10) != 0 {
                        self.obp1
                    } else {
                        self.obp0
                    };
                    dmg_color(pal, color_id)
                };
                let px_off = row_base + px_u * 4;
                self.framebuffer[px_off..px_off + 4].copy_from_slice(&rgba);
            }
        }
    }
}

const fn tile_data_offset(tile_id: u8, unsigned_mode: bool) -> usize {
    if unsigned_mode {
        (tile_id as usize) * 16
    } else {
        (0x1000i32 + (tile_id as i8 as i32) * 16) as usize
    }
}

const fn dmg_color(palette: u8, color_id: u8) -> [u8; 4] {
    let shade = (palette >> ((color_id & 0x03) * 2)) & 0x03;
    DMG_PALETTE[shade as usize]
}

const fn cgb_color(cram: &[u8; CRAM_SIZE], pal_idx: u8, color_id: u8) -> [u8; 4] {
    let base = ((pal_idx & 0x07) as usize) * 8 + ((color_id & 0x03) as usize) * 2;
    let raw = u16::from_le_bytes([cram[base], cram[base + 1]]);
    let r5 = (raw & 0x1F) as u8;
    let g5 = ((raw >> 5) & 0x1F) as u8;
    let b5 = ((raw >> 10) & 0x1F) as u8;
    [
        (r5 << 3) | (r5 >> 2),
        (g5 << 3) | (g5 >> 2),
        (b5 << 3) | (b5 >> 2),
        0xFF,
    ]
}
