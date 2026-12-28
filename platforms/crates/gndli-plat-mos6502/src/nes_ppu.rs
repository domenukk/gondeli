// SPDX-License-Identifier: MIT OR Apache-2.0
//! Ricoh 2C02 PPU (256x240, nametables, CHR tiles, scrolling, sprites, VBlank NMI).

use alloc::vec;
use alloc::vec::Vec;
use gndli_plat_sdk::PlatformError;

use crate::nes_mapper::{Mirroring, take_slice, take_u16};

pub(crate) const SCREEN_W: usize = 256;
pub(crate) const SCREEN_H: usize = 240;
const DOTS_PER_LINE: u16 = 341;
const TOTAL_LINES: u16 = 262;
const NAMETABLE_BYTES: usize = 4_096;
const PALETTE_BYTES: usize = 32;
const OAM_BYTES: usize = 256;

/// Clean-room standard NTSC 2C02 64-color RGB palette.
pub(crate) const NTSC_PALETTE: [[u8; 3]; 64] = [
    [0x66, 0x66, 0x66],
    [0x00, 0x2A, 0x88],
    [0x14, 0x12, 0xA7],
    [0x3B, 0x00, 0xA4],
    [0x5C, 0x00, 0x7E],
    [0x6E, 0x00, 0x40],
    [0x6C, 0x06, 0x00],
    [0x56, 0x1D, 0x00],
    [0x33, 0x35, 0x00],
    [0x0B, 0x48, 0x00],
    [0x00, 0x52, 0x00],
    [0x00, 0x4F, 0x08],
    [0x00, 0x40, 0x4D],
    [0x00, 0x00, 0x00],
    [0x00, 0x00, 0x00],
    [0x00, 0x00, 0x00],
    [0xAD, 0xAD, 0xAD],
    [0x15, 0x5F, 0xD9],
    [0x42, 0x40, 0xFF],
    [0x75, 0x27, 0xFE],
    [0xA0, 0x1A, 0xCC],
    [0xB7, 0x1E, 0x7B],
    [0xB5, 0x31, 0x20],
    [0x99, 0x4E, 0x00],
    [0x6B, 0x6D, 0x00],
    [0x38, 0x87, 0x00],
    [0x0C, 0x93, 0x00],
    [0x00, 0x8F, 0x32],
    [0x00, 0x7C, 0x8D],
    [0x00, 0x00, 0x00],
    [0x00, 0x00, 0x00],
    [0x00, 0x00, 0x00],
    [0xFF, 0xFE, 0xFF],
    [0x64, 0xB0, 0xFF],
    [0x92, 0x90, 0xFF],
    [0xC6, 0x76, 0xFF],
    [0xF3, 0x6A, 0xFF],
    [0xFE, 0x6E, 0xCC],
    [0xFE, 0x81, 0x70],
    [0xEA, 0x9E, 0x22],
    [0xBC, 0xBE, 0x00],
    [0x88, 0xD8, 0x00],
    [0x5C, 0xE4, 0x30],
    [0x45, 0xE0, 0x82],
    [0x48, 0xCD, 0xDE],
    [0x4F, 0x4F, 0x4F],
    [0x00, 0x00, 0x00],
    [0x00, 0x00, 0x00],
    [0xFF, 0xFE, 0xFF],
    [0xC0, 0xDF, 0xFF],
    [0xD3, 0xD2, 0xFF],
    [0xE8, 0xC8, 0xFF],
    [0xFB, 0xC2, 0xFF],
    [0xFE, 0xC4, 0xEA],
    [0xFE, 0xCC, 0xC5],
    [0xF7, 0xD8, 0xA5],
    [0xE4, 0xE5, 0x94],
    [0xCF, 0xEF, 0x96],
    [0xBD, 0xF4, 0xAB],
    [0xB3, 0xF3, 0xCC],
    [0xB5, 0xEB, 0xF2],
    [0xB8, 0xB8, 0xB8],
    [0x00, 0x00, 0x00],
    [0x00, 0x00, 0x00],
];

/// Abstract CHR memory interface so the PPU can be shared by NES and FDS.
pub(crate) trait PpuChrBus {
    fn ppu_read(&self, addr: u16) -> u8;
    fn ppu_write(&mut self, addr: u16, val: u8);
    fn mirroring(&self) -> Mirroring;
}

/// Signals emitted by advancing the PPU by one or more dots.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct PpuStepEvents {
    pub(crate) nmi: bool,
    pub(crate) scanline_irq_ticks: u16,
    pub(crate) frame_done: bool,
}

#[derive(Debug, Clone, Copy, Default)]
struct SpriteSlot {
    oam_index: u8,
    x: u8,
    attr: u8,
    lo: u8,
    hi: u8,
}

/// Ricoh 2C02 PPU state.
#[derive(Debug, Clone)]
pub(crate) struct NesPpu {
    pub(crate) ctrl: u8,
    pub(crate) mask: u8,
    pub(crate) status: u8,
    pub(crate) oam_addr: u8,
    v: u16,
    t: u16,
    fine_x: u8,
    write_latch: bool,
    data_buf: u8,
    scanline: u16,
    dot: u16,
    odd_frame: bool,
    pending_nmi: bool,
    nametables: [u8; NAMETABLE_BYTES],
    palette: [u8; PALETTE_BYTES],
    pub(crate) oam: [u8; OAM_BYTES],
    framebuffer: Vec<u8>,
}

impl Default for NesPpu {
    fn default() -> Self {
        Self::new()
    }
}

impl NesPpu {
    pub(crate) fn new() -> Self {
        Self {
            ctrl: 0,
            mask: 0,
            status: 0,
            oam_addr: 0,
            v: 0,
            t: 0,
            fine_x: 0,
            write_latch: false,
            data_buf: 0,
            scanline: 0,
            dot: 0,
            odd_frame: false,
            pending_nmi: false,
            nametables: [0; NAMETABLE_BYTES],
            palette: [0; PALETTE_BYTES],
            oam: [0; OAM_BYTES],
            framebuffer: vec![0u8; SCREEN_W * SCREEN_H * 4],
        }
    }

    pub(crate) fn reset(&mut self) {
        self.ctrl = 0;
        self.mask = 0;
        self.status = 0;
        self.oam_addr = 0;
        self.v = 0;
        self.t = 0;
        self.fine_x = 0;
        self.write_latch = false;
        self.data_buf = 0;
        self.scanline = 0;
        self.dot = 0;
        self.odd_frame = false;
        self.pending_nmi = false;
        self.nametables.fill(0);
        self.palette.fill(0);
        self.oam.fill(0);
        self.framebuffer.fill(0);
    }

    pub(crate) fn framebuffer_rgba(&self) -> &[u8] {
        &self.framebuffer
    }

    pub(crate) fn take_pending_nmi(&mut self) -> bool {
        let v = self.pending_nmi;
        self.pending_nmi = false;
        v
    }

    const fn rendering_enabled(&self) -> bool {
        (self.mask & 0x18) != 0
    }

    const fn vram_increment(&self) -> u16 {
        if (self.ctrl & 0x04) != 0 { 32 } else { 1 }
    }

    pub(crate) fn cpu_read<C: PpuChrBus>(&mut self, reg: u16, chr: &C) -> u8 {
        match reg & 7 {
            2 => {
                let val = self.status & 0xE0;
                self.status &= !0x80;
                self.write_latch = false;
                val
            }
            4 => self.oam[usize::from(self.oam_addr)],
            7 => {
                let addr = self.v & 0x3FFF;
                let fetched = self.vram_read(addr, chr);
                let out = if addr >= 0x3F00 {
                    // Palette reads return immediately; buffer gets shadowed nametable byte.
                    self.data_buf = self.nametables[chr.mirroring().map_nametable(addr)];
                    if (self.mask & 0x01) != 0 {
                        fetched & 0x30
                    } else {
                        fetched
                    }
                } else {
                    let prev = self.data_buf;
                    self.data_buf = fetched;
                    prev
                };
                self.v = (self.v.wrapping_add(self.vram_increment())) & 0x7FFF;
                out
            }
            _ => 0,
        }
    }

    pub(crate) fn cpu_write<C: PpuChrBus>(&mut self, reg: u16, val: u8, chr: &mut C) {
        match reg & 7 {
            0 => {
                let prev_nmi = (self.ctrl & 0x80) != 0;
                self.ctrl = val;
                let next_nmi = (val & 0x80) != 0;
                if !prev_nmi && next_nmi && (self.status & 0x80) != 0 {
                    self.pending_nmi = true;
                }
                self.t = (self.t & !0x0C00) | (u16::from(val & 0x03) << 10);
            }
            1 => self.mask = val,
            3 => self.oam_addr = val,
            4 => {
                self.oam[usize::from(self.oam_addr)] = val;
                self.oam_addr = self.oam_addr.wrapping_add(1);
            }
            5 => {
                if !self.write_latch {
                    self.t = (self.t & !0x001F) | u16::from(val >> 3);
                    self.fine_x = val & 0x07;
                    self.write_latch = true;
                } else {
                    self.t = (self.t & !0x73E0)
                        | (u16::from(val & 0x07) << 12)
                        | (u16::from(val & 0xF8) << 2);
                    self.write_latch = false;
                }
            }
            6 => {
                if !self.write_latch {
                    self.t = (self.t & 0x00FF) | (u16::from(val & 0x3F) << 8);
                    self.write_latch = true;
                } else {
                    self.t = (self.t & 0xFF00) | u16::from(val);
                    self.v = self.t;
                    self.write_latch = false;
                }
            }
            7 => {
                let addr = self.v & 0x3FFF;
                self.vram_write(addr, val, chr);
                self.v = (self.v.wrapping_add(self.vram_increment())) & 0x7FFF;
            }
            _ => {}
        }
    }

    fn vram_read<C: PpuChrBus>(&self, addr: u16, chr: &C) -> u8 {
        match addr & 0x3FFF {
            0x0000..=0x1FFF => chr.ppu_read(addr),
            0x2000..=0x3EFF => self.nametables[chr.mirroring().map_nametable(addr)],
            a => self.palette[mirror_palette_addr(a)],
        }
    }

    fn vram_write<C: PpuChrBus>(&mut self, addr: u16, val: u8, chr: &mut C) {
        match addr & 0x3FFF {
            0x0000..=0x1FFF => chr.ppu_write(addr, val),
            0x2000..=0x3EFF => self.nametables[chr.mirroring().map_nametable(addr)] = val,
            a => self.palette[mirror_palette_addr(a)] = val & 0x3F,
        }
    }

    pub(crate) fn tick_dots<C: PpuChrBus>(&mut self, dots: u32, chr: &C) -> PpuStepEvents {
        let mut events = PpuStepEvents::default();
        if self.pending_nmi {
            events.nmi = true;
            self.pending_nmi = false;
        }
        for _ in 0..dots {
            if self.scanline < SCREEN_H as u16 {
                if self.dot == 1 {
                    self.render_scanline(self.scanline as usize, chr);
                } else if self.dot == 256 && self.rendering_enabled() {
                    self.increment_y();
                } else if self.dot == 257 && self.rendering_enabled() {
                    self.copy_horizontal();
                } else if self.dot == 260 && self.rendering_enabled() {
                    events.scanline_irq_ticks += 1;
                }
            } else if self.scanline == 241 && self.dot == 1 {
                self.status |= 0x80;
                if (self.ctrl & 0x80) != 0 {
                    events.nmi = true;
                }
                events.frame_done = true;
            } else if self.scanline == 261 {
                if self.dot == 1 {
                    self.status &= !0xE0;
                } else if self.dot == 257 && self.rendering_enabled() {
                    self.copy_horizontal();
                } else if self.dot == 280 && self.rendering_enabled() {
                    self.copy_vertical();
                }
            }

            self.dot += 1;
            let line_len = if self.scanline == 261 && self.odd_frame && self.rendering_enabled() {
                DOTS_PER_LINE - 1
            } else {
                DOTS_PER_LINE
            };
            if self.dot >= line_len {
                self.dot = 0;
                self.scanline += 1;
                if self.scanline >= TOTAL_LINES {
                    self.scanline = 0;
                    self.odd_frame = !self.odd_frame;
                }
            }
        }
        events
    }

    fn copy_horizontal(&mut self) {
        self.v = (self.v & !0x041F) | (self.t & 0x041F);
    }

    fn copy_vertical(&mut self) {
        self.v = (self.v & !0x7BE0) | (self.t & 0x7BE0);
    }

    fn increment_y(&mut self) {
        if (self.v & 0x7000) != 0x7000 {
            self.v += 0x1000;
        } else {
            self.v &= !0x7000;
            let mut y = (self.v & 0x03E0) >> 5;
            if y == 29 {
                y = 0;
                self.v ^= 0x0800;
            } else if y == 31 {
                y = 0;
            } else {
                y += 1;
            }
            self.v = (self.v & !0x03E0) | (y << 5);
        }
    }

    fn evaluate_sprites<C: PpuChrBus>(
        &mut self,
        y: usize,
        chr: &C,
        slots: &mut [SpriteSlot; 8],
    ) -> usize {
        let tall = (self.ctrl & 0x20) != 0;
        let height = if tall { 16usize } else { 8usize };
        let sprite_table: u16 = if (self.ctrl & 0x08) != 0 {
            0x1000
        } else {
            0x0000
        };
        let mut count = 0usize;
        for idx in 0..64usize {
            let sy = usize::from(self.oam[idx * 4]);
            if sy >= 0xEF {
                continue;
            }
            let top = sy + 1;
            if y < top || y >= top + height {
                continue;
            }
            if count == 8 {
                self.status |= 0x20;
                break;
            }
            let tile = self.oam[idx * 4 + 1];
            let attr = self.oam[idx * 4 + 2];
            let sx = self.oam[idx * 4 + 3];
            let mut row = y - top;
            if (attr & 0x80) != 0 {
                row = height - 1 - row;
            }
            let pattern_addr = if tall {
                let bank = u16::from(tile & 1) << 12;
                let base_tile = u16::from(tile & 0xFE) + u16::from(row >= 8);
                bank | (base_tile << 4) | (row as u16 & 7)
            } else {
                sprite_table | (u16::from(tile) << 4) | (row as u16)
            };
            slots[count] = SpriteSlot {
                oam_index: idx as u8,
                x: sx,
                attr,
                lo: chr.ppu_read(pattern_addr),
                hi: chr.ppu_read(pattern_addr + 8),
            };
            count += 1;
        }
        count
    }

    fn render_scanline<C: PpuChrBus>(&mut self, y: usize, chr: &C) {
        let show_bg = (self.mask & 0x08) != 0;
        let show_spr = (self.mask & 0x10) != 0;
        let show_bg_left = (self.mask & 0x02) != 0;
        let show_spr_left = (self.mask & 0x04) != 0;
        let grayscale = (self.mask & 0x01) != 0;
        let bg_table: u16 = if (self.ctrl & 0x10) != 0 {
            0x1000
        } else {
            0x0000
        };

        let mut sprites = [SpriteSlot::default(); 8];
        let sprite_count = if show_spr {
            self.evaluate_sprites(y, chr, &mut sprites)
        } else {
            0
        };

        let backdrop = self.palette[0] & if grayscale { 0x30 } else { 0x3F };
        let base_coarse_x = usize::from(self.v & 0x001F);
        let coarse_y = usize::from((self.v >> 5) & 0x001F);
        let fine_y = usize::from((self.v >> 12) & 0x0007);
        let base_nt = usize::from((self.v >> 10) & 0x0003);
        let mirroring = chr.mirroring();
        let row_offset = y * SCREEN_W * 4;

        for x in 0..SCREEN_W {
            let mut bg_color = 0u8;
            let mut bg_pal = 0usize;
            if show_bg && (x >= 8 || show_bg_left) {
                let total_x = base_coarse_x * 8 + usize::from(self.fine_x) + x;
                let tile_x = (total_x >> 3) & 31;
                let nt_flip = (total_x >> 8) & 1;
                let nt = base_nt ^ nt_flip;
                let fine_px = total_x & 7;
                let nt_addr =
                    0x2000 | ((nt as u16) << 10) | ((coarse_y as u16) << 5) | (tile_x as u16);
                let tile_id = self.nametables[mirroring.map_nametable(nt_addr)];
                let attr_addr = 0x23C0
                    | ((nt as u16) << 10)
                    | (((coarse_y as u16) >> 2) << 3)
                    | ((tile_x as u16) >> 2);
                let attr_byte = self.nametables[mirroring.map_nametable(attr_addr)];
                let shift = ((coarse_y & 2) << 1) | (tile_x & 2);
                bg_pal = usize::from((attr_byte >> shift) & 0x03);
                let pat_addr = bg_table | (u16::from(tile_id) << 4) | (fine_y as u16);
                let lo = chr.ppu_read(pat_addr);
                let hi = chr.ppu_read(pat_addr + 8);
                let bit = 7 - fine_px;
                bg_color = ((lo >> bit) & 1) | (((hi >> bit) & 1) << 1);
            }

            let mut spr_color = 0u8;
            let mut spr_pal = 0usize;
            let mut spr_behind = false;
            let mut spr_is_zero = false;
            if show_spr && (x >= 8 || show_spr_left) {
                for slot in &sprites[..sprite_count] {
                    let sx = usize::from(slot.x);
                    if x < sx || x >= sx + 8 {
                        continue;
                    }
                    let mut col = x - sx;
                    if (slot.attr & 0x40) == 0 {
                        col = 7 - col;
                    }
                    let c = ((slot.lo >> col) & 1) | (((slot.hi >> col) & 1) << 1);
                    if c != 0 {
                        spr_color = c;
                        spr_pal = usize::from(slot.attr & 0x03);
                        spr_behind = (slot.attr & 0x20) != 0;
                        spr_is_zero = slot.oam_index == 0;
                        break;
                    }
                }
            }

            let color_idx = match (bg_color == 0, spr_color == 0) {
                (true, true) => backdrop,
                (false, true) => {
                    self.palette
                        [mirror_palette_addr(0x3F00 + (bg_pal * 4 + usize::from(bg_color)) as u16)]
                }
                (true, false) => {
                    self.palette[mirror_palette_addr(
                        0x3F10 + (spr_pal * 4 + usize::from(spr_color)) as u16,
                    )]
                }
                (false, false) => {
                    if spr_is_zero && x < 255 {
                        self.status |= 0x40;
                    }
                    if spr_behind {
                        self.palette[mirror_palette_addr(
                            0x3F00 + (bg_pal * 4 + usize::from(bg_color)) as u16,
                        )]
                    } else {
                        self.palette[mirror_palette_addr(
                            0x3F10 + (spr_pal * 4 + usize::from(spr_color)) as u16,
                        )]
                    }
                }
            };
            let masked = usize::from(color_idx & if grayscale { 0x30 } else { 0x3F });
            let rgb = NTSC_PALETTE[masked];
            let dst = row_offset + x * 4;
            self.framebuffer[dst] = rgb[0];
            self.framebuffer[dst + 1] = rgb[1];
            self.framebuffer[dst + 2] = rgb[2];
            self.framebuffer[dst + 3] = 0xFF;
        }
    }

    pub(crate) fn encode_state(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&[
            self.ctrl,
            self.mask,
            self.status,
            self.oam_addr,
            self.fine_x,
            u8::from(self.write_latch),
            self.data_buf,
            u8::from(self.odd_frame),
            u8::from(self.pending_nmi),
        ]);
        out.extend_from_slice(&self.v.to_le_bytes());
        out.extend_from_slice(&self.t.to_le_bytes());
        out.extend_from_slice(&self.scanline.to_le_bytes());
        out.extend_from_slice(&self.dot.to_le_bytes());
        out.extend_from_slice(&self.nametables);
        out.extend_from_slice(&self.palette);
        out.extend_from_slice(&self.oam);
        out.extend_from_slice(&self.framebuffer);
    }

    pub(crate) fn decode_state(
        &mut self,
        data: &[u8],
        pos: &mut usize,
    ) -> Result<(), PlatformError> {
        let hdr = take_slice(data, pos, 9)?;
        self.ctrl = hdr[0];
        self.mask = hdr[1];
        self.status = hdr[2];
        self.oam_addr = hdr[3];
        self.fine_x = hdr[4] & 7;
        self.write_latch = hdr[5] != 0;
        self.data_buf = hdr[6];
        self.odd_frame = hdr[7] != 0;
        self.pending_nmi = hdr[8] != 0;
        self.v = take_u16(data, pos)?;
        self.t = take_u16(data, pos)?;
        let scanline = take_u16(data, pos)?;
        let dot = take_u16(data, pos)?;
        if scanline >= TOTAL_LINES || dot >= DOTS_PER_LINE {
            return Err(PlatformError::InvalidSnapshot(
                "invalid NES PPU beam position",
            ));
        }
        self.scanline = scanline;
        self.dot = dot;
        self.nametables
            .copy_from_slice(take_slice(data, pos, NAMETABLE_BYTES)?);
        self.palette
            .copy_from_slice(take_slice(data, pos, PALETTE_BYTES)?);
        self.oam.copy_from_slice(take_slice(data, pos, OAM_BYTES)?);
        self.framebuffer
            .copy_from_slice(take_slice(data, pos, SCREEN_W * SCREEN_H * 4)?);
        Ok(())
    }
}

const fn mirror_palette_addr(addr: u16) -> usize {
    let idx = (addr as usize) & 0x1F;
    if (idx & 0x13) == 0x10 {
        idx & !0x10
    } else {
        idx
    }
}
