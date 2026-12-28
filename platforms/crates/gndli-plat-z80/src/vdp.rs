// SPDX-License-Identifier: MIT OR Apache-2.0
//! Shared TMS9918A (SG-1000, ColecoVision, MSX1) and SMS/Game Gear VDP.
//!
//! Runs at 262 scanlines per frame and 228 Z80 T-cycles per scanline
//! (`59,736` cycles/frame). Renders `256x192` RGBA8888 for TMS9918A and SMS,
//! and a centered `160x144` crop (`x = 48..208`, `y = 24..168`) for Game Gear.

use alloc::vec;
use alloc::vec::Vec;
use gndli_plat_sdk::PlatformError;

use crate::codec::{SnapReader, push_bool, push_u16};

/// Full NTSC scanlines per frame.
pub(crate) const SCANLINES_PER_FRAME: u16 = 262;
/// Z80 CPU T-cycles per scanline (`3,579,545 Hz / ~15,700 Hz`).
pub(crate) const CYCLES_PER_SCANLINE: u16 = 228;
/// Total Z80 CPU T-cycles per video frame (`262 * 228`).
pub(crate) const CYCLES_PER_FRAME: u64 =
    (SCANLINES_PER_FRAME as u64) * (CYCLES_PER_SCANLINE as u64);

const VRAM_SIZE: usize = 16_384;
const CRAM_SIZE: usize = 64;
const FULL_WIDTH: usize = 256;
const FULL_HEIGHT: usize = 192;
const GG_WIDTH: usize = 160;
const GG_HEIGHT: usize = 144;
const GG_CROP_X: usize = 48;
const GG_CROP_Y: usize = 24;

/// RGB888 color triplet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Rgb {
    r: u8,
    g: u8,
    b: u8,
}

impl Rgb {
    const BLACK: Self = Self { r: 0, g: 0, b: 0 };

    const fn new(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b }
    }
}

/// Standard 16-color TMS9918A RGB palette.
const TMS_PALETTE: [Rgb; 16] = [
    Rgb::new(0, 0, 0),       // 0: Transparent (resolved to backdrop)
    Rgb::new(0, 0, 0),       // 1: Black
    Rgb::new(33, 200, 66),   // 2: Medium Green
    Rgb::new(94, 220, 120),  // 3: Light Green
    Rgb::new(84, 85, 237),   // 4: Dark Blue
    Rgb::new(125, 118, 252), // 5: Light Blue
    Rgb::new(212, 82, 77),   // 6: Dark Red
    Rgb::new(66, 235, 245),  // 7: Cyan
    Rgb::new(252, 85, 84),   // 8: Medium Red
    Rgb::new(255, 121, 120), // 9: Light Red
    Rgb::new(212, 193, 84),  // 10: Dark Yellow
    Rgb::new(230, 206, 128), // 11: Light Yellow
    Rgb::new(33, 176, 59),   // 12: Dark Green
    Rgb::new(201, 91, 186),  // 13: Magenta
    Rgb::new(204, 204, 204), // 14: Gray
    Rgb::new(255, 255, 255), // 15: White
];

/// Hardware VDP variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VdpVariant {
    /// Original TMS9918A (SG-1000, ColecoVision, MSX1).
    Tms9918a,
    /// Sega Master System 315-5124/315-5246 VDP (TMS modes + Mode 4, 6-bit CRAM).
    Sms,
    /// Sega Game Gear VDP (Mode 4, 12-bit CRAM, 160x144 centered LCD crop).
    GameGear,
}

/// Edge-triggered events reported by [`Vdp::tick_cycles`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VdpStep {
    /// `true` on the rising edge of the VBlank interrupt output (used for ColecoVision NMI).
    pub(crate) vblank_nmi_edge: bool,
}

/// Shared TMS9918A / SMS / Game Gear VDP state.
#[derive(Debug, Clone)]
pub(crate) struct Vdp {
    variant: VdpVariant,
    vram: Vec<u8>,
    cram: [u8; CRAM_SIZE],
    regs: [u8; 16],
    status: u8,
    addr: u16,
    code: u8,
    latch: bool,
    latch_byte: u8,
    cram_latch: u8,
    read_buffer: u8,
    line: u16,
    dot_cycle: u16,
    line_counter: u8,
    line_irq_pending: bool,
    vscroll_latch: u8,
    prev_vblank_irq: bool,
    framebuffer: Vec<u8>,
}

impl Vdp {
    pub(crate) fn new(variant: VdpVariant) -> Self {
        let fb_len = match variant {
            VdpVariant::GameGear => GG_WIDTH * GG_HEIGHT * 4,
            VdpVariant::Tms9918a | VdpVariant::Sms => FULL_WIDTH * FULL_HEIGHT * 4,
        };
        let mut vdp = Self {
            variant,
            vram: vec![0u8; VRAM_SIZE],
            cram: [0u8; CRAM_SIZE],
            regs: [0u8; 16],
            status: 0,
            addr: 0,
            code: 0,
            latch: false,
            latch_byte: 0,
            cram_latch: 0,
            read_buffer: 0,
            line: 0,
            dot_cycle: 0,
            line_counter: 0xFF,
            line_irq_pending: false,
            vscroll_latch: 0,
            prev_vblank_irq: false,
            framebuffer: vec![0u8; fb_len],
        };
        vdp.reset();
        vdp
    }

    pub(crate) fn reset(&mut self) {
        self.vram.fill(0);
        self.cram.fill(0);
        self.regs.fill(0);
        self.regs[10] = 0xFF;
        self.status = 0;
        self.addr = 0;
        self.code = 0;
        self.latch = false;
        self.latch_byte = 0;
        self.cram_latch = 0;
        self.read_buffer = 0;
        self.line = 0;
        self.dot_cycle = 0;
        self.line_counter = 0xFF;
        self.line_irq_pending = false;
        self.vscroll_latch = 0;
        self.prev_vblank_irq = false;
        self.framebuffer.fill(0);
        for px in self.framebuffer.as_chunks_mut::<4>().0 {
            px[3] = 0xFF;
        }
    }

    pub(crate) fn framebuffer_rgba(&self) -> &[u8] {
        &self.framebuffer
    }

    /// Reads the VDP data port (`0xBE` on Sega/Coleco, `0x98` on MSX1).
    pub(crate) fn read_data(&mut self) -> u8 {
        self.latch = false;
        let ret = self.read_buffer;
        self.read_buffer = self.vram[usize::from(self.addr & 0x3FFF)];
        self.addr = self.addr.wrapping_add(1) & 0x3FFF;
        ret
    }

    /// Writes the VDP data port (`0xBE` on Sega/Coleco, `0x98` on MSX1).
    pub(crate) fn write_data(&mut self, val: u8) {
        self.latch = false;
        self.read_buffer = val;
        let idx = usize::from(self.addr & 0x3FFF);
        if self.code == 3 {
            match self.variant {
                VdpVariant::Sms => {
                    self.cram[idx & 0x1F] = val & 0x3F;
                }
                VdpVariant::GameGear => {
                    if (idx & 1) == 0 {
                        self.cram_latch = val;
                    } else {
                        let pair = idx & 0x3E;
                        self.cram[pair] = self.cram_latch;
                        self.cram[pair + 1] = val & 0x0F;
                    }
                }
                VdpVariant::Tms9918a => {
                    self.vram[idx] = val;
                }
            }
        } else {
            self.vram[idx] = val;
        }
        self.addr = self.addr.wrapping_add(1) & 0x3FFF;
    }

    /// Reads the VDP control/status port (`0xBF` on Sega/Coleco, `0x99` on MSX1).
    pub(crate) fn read_control(&mut self) -> u8 {
        let ret = self.status;
        self.status = 0;
        self.line_irq_pending = false;
        self.latch = false;
        self.prev_vblank_irq = false;
        ret
    }

    /// Writes the VDP control port (`0xBF` on Sega/Coleco, `0x99` on MSX1).
    pub(crate) fn write_control(&mut self, val: u8) {
        if !self.latch {
            self.latch_byte = val;
            self.latch = true;
            if self.variant != VdpVariant::Tms9918a {
                self.addr = (self.addr & 0x3F00) | u16::from(val);
            }
            return;
        }
        self.latch = false;
        self.code = (val >> 6) & 3;
        self.addr = ((u16::from(val) << 8) | u16::from(self.latch_byte)) & 0x3FFF;
        match self.code {
            0 => {
                self.read_buffer = self.vram[usize::from(self.addr)];
                self.addr = self.addr.wrapping_add(1) & 0x3FFF;
            }
            2 => {
                let reg = match self.variant {
                    VdpVariant::Tms9918a => usize::from(val & 0x07),
                    VdpVariant::Sms | VdpVariant::GameGear => usize::from(val & 0x0F),
                };
                self.regs[reg] = self.latch_byte;
            }
            _ => {}
        }
    }

    /// Returns the NTSC VCounter port value (`0x7E` on SMS/GG).
    pub(crate) fn read_vcounter(&self) -> u8 {
        if self.line <= 0xDA {
            self.line as u8
        } else {
            self.line.wrapping_sub(6) as u8
        }
    }

    /// Returns the approximate HCounter port value (`0x7F` on SMS/GG).
    pub(crate) fn read_hcounter(&self) -> u8 {
        ((u32::from(self.dot_cycle) * 256) / u32::from(CYCLES_PER_SCANLINE)) as u8
    }

    /// Returns `true` when the level-triggered VDP IRQ output line is asserted.
    pub(crate) fn irq_pending(&self) -> bool {
        let vblank = (self.status & 0x80) != 0 && (self.regs[1] & 0x20) != 0;
        let line_irq = self.variant != VdpVariant::Tms9918a
            && self.line_irq_pending
            && (self.regs[0] & 0x10) != 0;
        vblank || line_irq
    }

    /// Advances the VDP by `cycles` Z80 T-cycles, rendering completed scanlines.
    pub(crate) fn tick_cycles(&mut self, cycles: u32) -> VdpStep {
        let mut remaining = cycles;
        let mut vblank_nmi_edge = false;
        while remaining > 0 {
            let to_eol = u32::from(CYCLES_PER_SCANLINE - self.dot_cycle);
            if remaining >= to_eol {
                remaining -= to_eol;
                self.dot_cycle = 0;
                self.finish_scanline();
            } else {
                self.dot_cycle += remaining as u16;
                remaining = 0;
            }
            let now_vblank_irq = (self.status & 0x80) != 0 && (self.regs[1] & 0x20) != 0;
            if !self.prev_vblank_irq && now_vblank_irq {
                vblank_nmi_edge = true;
            }
            self.prev_vblank_irq = now_vblank_irq;
        }
        VdpStep { vblank_nmi_edge }
    }

    fn finish_scanline(&mut self) {
        if self.line == 0 {
            self.vscroll_latch = self.regs[9];
        }
        if usize::from(self.line) < FULL_HEIGHT {
            self.render_scanline(usize::from(self.line));
        }
        if self.variant != VdpVariant::Tms9918a {
            if self.line <= FULL_HEIGHT as u16 {
                if self.line_counter == 0 {
                    self.line_counter = self.regs[10];
                    self.line_irq_pending = true;
                } else {
                    self.line_counter -= 1;
                }
            } else {
                self.line_counter = self.regs[10];
            }
        }
        self.line += 1;
        if self.line >= SCANLINES_PER_FRAME {
            self.line = 0;
        }
        if self.line == FULL_HEIGHT as u16 {
            self.status |= 0x80;
        }
    }

    fn cram_color(&self, index: usize) -> Rgb {
        match self.variant {
            VdpVariant::Sms => {
                let raw = self.cram[index & 0x1F];
                let r = (raw & 0x03) * 0x55;
                let g = ((raw >> 2) & 0x03) * 0x55;
                let b = ((raw >> 4) & 0x03) * 0x55;
                Rgb::new(r, g, b)
            }
            VdpVariant::GameGear => {
                let pair = (index & 0x1F) * 2;
                let lo = self.cram[pair];
                let hi = self.cram[pair + 1] & 0x0F;
                let r4 = lo & 0x0F;
                let g4 = lo >> 4;
                let b4 = hi;
                Rgb::new((r4 << 4) | r4, (g4 << 4) | g4, (b4 << 4) | b4)
            }
            VdpVariant::Tms9918a => TMS_PALETTE[index & 0x0F],
        }
    }

    fn tms_color(&self, index: u8, backdrop: Rgb) -> Rgb {
        let i = usize::from(index & 0x0F);
        if i == 0 { backdrop } else { TMS_PALETTE[i] }
    }

    fn render_scanline(&mut self, y: usize) {
        let mut line_rgb = [Rgb::BLACK; FULL_WIDTH];
        let mode4 = self.variant != VdpVariant::Tms9918a && (self.regs[0] & 0x04) != 0;
        let display_on = (self.regs[1] & 0x40) != 0;

        if mode4 {
            let backdrop = self.cram_color(16 + usize::from(self.regs[7] & 0x0F));
            line_rgb.fill(backdrop);
            if display_on {
                self.render_mode4_line(y, backdrop, &mut line_rgb);
            }
        } else {
            let backdrop = TMS_PALETTE[usize::from(self.regs[7] & 0x0F)];
            line_rgb.fill(backdrop);
            if display_on {
                let m1 = (self.regs[1] & 0x10) != 0;
                let m2 = (self.regs[1] & 0x08) != 0;
                let m3 = (self.regs[0] & 0x02) != 0;
                if m1 && !m2 && !m3 {
                    self.render_tms_text(y, &mut line_rgb);
                } else if !m1 && m2 && !m3 {
                    self.render_tms_multicolor(y, backdrop, &mut line_rgb);
                    self.render_tms_sprites(y, &mut line_rgb);
                } else if !m1 && !m2 && m3 {
                    self.render_tms_gfx2(y, backdrop, &mut line_rgb);
                    self.render_tms_sprites(y, &mut line_rgb);
                } else {
                    self.render_tms_gfx1(y, backdrop, &mut line_rgb);
                    self.render_tms_sprites(y, &mut line_rgb);
                }
            }
        }

        match self.variant {
            VdpVariant::GameGear => {
                if (GG_CROP_Y..GG_CROP_Y + GG_HEIGHT).contains(&y) {
                    let dst_y = y - GG_CROP_Y;
                    let row_start = dst_y * GG_WIDTH * 4;
                    for dx in 0..GG_WIDTH {
                        let c = line_rgb[GG_CROP_X + dx];
                        let off = row_start + dx * 4;
                        self.framebuffer[off] = c.r;
                        self.framebuffer[off + 1] = c.g;
                        self.framebuffer[off + 2] = c.b;
                        self.framebuffer[off + 3] = 0xFF;
                    }
                }
            }
            VdpVariant::Tms9918a | VdpVariant::Sms => {
                let row_start = y * FULL_WIDTH * 4;
                for (x, c) in line_rgb.iter().enumerate() {
                    let off = row_start + x * 4;
                    self.framebuffer[off] = c.r;
                    self.framebuffer[off + 1] = c.g;
                    self.framebuffer[off + 2] = c.b;
                    self.framebuffer[off + 3] = 0xFF;
                }
            }
        }
    }

    fn render_tms_gfx1(&self, y: usize, backdrop: Rgb, out: &mut [Rgb; FULL_WIDTH]) {
        let name_base = usize::from(self.regs[2] & 0x0F) << 10;
        let color_base = usize::from(self.regs[3]) << 6;
        let pat_base = usize::from(self.regs[4] & 0x07) << 11;
        let tile_row = y >> 3;
        let fine_y = y & 7;

        for col in 0..32usize {
            let name = usize::from(self.vram[(name_base + tile_row * 32 + col) & 0x3FFF]);
            let pat = self.vram[(pat_base + name * 8 + fine_y) & 0x3FFF];
            let colors = self.vram[(color_base + (name >> 3)) & 0x3FFF];
            let fg = self.tms_color(colors >> 4, backdrop);
            let bg = self.tms_color(colors & 0x0F, backdrop);
            let base_x = col * 8;
            for bit in 0..8usize {
                let on = ((pat >> (7 - bit)) & 1) != 0;
                out[base_x + bit] = if on { fg } else { bg };
            }
        }
    }

    fn render_tms_gfx2(&self, y: usize, backdrop: Rgb, out: &mut [Rgb; FULL_WIDTH]) {
        let name_base = usize::from(self.regs[2] & 0x0F) << 10;
        let color_base = usize::from(self.regs[3] & 0x80) << 6;
        let color_mask = (usize::from(self.regs[3] & 0x7F) << 3) | 0x07;
        let pat_base = usize::from(self.regs[4] & 0x04) << 11;
        let pat_mask = (usize::from(self.regs[4] & 0x03) << 8) | 0xFF;
        let tile_row = y >> 3;
        let fine_y = y & 7;
        let third = (tile_row >> 3) << 8;

        for col in 0..32usize {
            let name = third | usize::from(self.vram[(name_base + tile_row * 32 + col) & 0x3FFF]);
            let pat = self.vram[(pat_base + (name & pat_mask) * 8 + fine_y) & 0x3FFF];
            let colors = self.vram[(color_base + (name & color_mask) * 8 + fine_y) & 0x3FFF];
            let fg = self.tms_color(colors >> 4, backdrop);
            let bg = self.tms_color(colors & 0x0F, backdrop);
            let base_x = col * 8;
            for bit in 0..8usize {
                let on = ((pat >> (7 - bit)) & 1) != 0;
                out[base_x + bit] = if on { fg } else { bg };
            }
        }
    }

    fn render_tms_text(&self, y: usize, out: &mut [Rgb; FULL_WIDTH]) {
        let name_base = usize::from(self.regs[2] & 0x0F) << 10;
        let pat_base = usize::from(self.regs[4] & 0x07) << 11;
        let fg = TMS_PALETTE[usize::from(self.regs[7] >> 4)];
        let bg = TMS_PALETTE[usize::from(self.regs[7] & 0x0F)];
        let tile_row = y >> 3;
        let fine_y = y & 7;

        for col in 0..40usize {
            let name = usize::from(self.vram[(name_base + tile_row * 40 + col) & 0x3FFF]);
            let pat = self.vram[(pat_base + name * 8 + fine_y) & 0x3FFF];
            let base_x = 8 + col * 6;
            for bit in 0..6usize {
                let on = ((pat >> (7 - bit)) & 1) != 0;
                out[base_x + bit] = if on { fg } else { bg };
            }
        }
    }

    fn render_tms_multicolor(&self, y: usize, backdrop: Rgb, out: &mut [Rgb; FULL_WIDTH]) {
        let name_base = usize::from(self.regs[2] & 0x0F) << 10;
        let pat_base = usize::from(self.regs[4] & 0x07) << 11;
        let tile_row = y >> 3;
        let sub_row = (y >> 2) & 1;
        let pat_offset = (tile_row & 3) * 2 + sub_row;

        for col in 0..32usize {
            let name = usize::from(self.vram[(name_base + tile_row * 32 + col) & 0x3FFF]);
            let byte = self.vram[(pat_base + name * 8 + pat_offset) & 0x3FFF];
            let left = self.tms_color(byte >> 4, backdrop);
            let right = self.tms_color(byte & 0x0F, backdrop);
            let base_x = col * 8;
            out[base_x..base_x + 4].fill(left);
            out[base_x + 4..base_x + 8].fill(right);
        }
    }

    fn render_tms_sprites(&mut self, y: usize, out: &mut [Rgb; FULL_WIDTH]) {
        let sat_base = usize::from(self.regs[5] & 0x7F) << 7;
        let spg_base = usize::from(self.regs[6] & 0x07) << 11;
        let raw_size: i32 = if (self.regs[1] & 0x02) != 0 { 16 } else { 8 };
        let mag = (self.regs[1] & 0x01) != 0;
        let span = if mag { raw_size * 2 } else { raw_size };
        let mut occupied = [false; FULL_WIDTH];
        let mut count = 0usize;

        for i in 0..32usize {
            let base = (sat_base + i * 4) & 0x3FFF;
            let raw_y = self.vram[base];
            if raw_y == 0xD0 {
                break;
            }
            let sy = if raw_y >= 0xE0 {
                i32::from(raw_y) - 255
            } else {
                i32::from(raw_y) + 1
            };
            let dy = (y as i32) - sy;
            if dy < 0 || dy >= span {
                continue;
            }
            if count >= 4 {
                if (self.status & 0x40) == 0 {
                    self.status = (self.status & 0xE0) | 0x40 | (i as u8);
                }
                break;
            }
            count += 1;

            let raw_x = i32::from(self.vram[(base + 1) & 0x3FFF]);
            let mut pat = usize::from(self.vram[(base + 2) & 0x3FFF]);
            let attr = self.vram[(base + 3) & 0x3FFF];
            let sx = if (attr & 0x80) != 0 {
                raw_x - 32
            } else {
                raw_x
            };
            let color = attr & 0x0F;
            if raw_size == 16 {
                pat &= !3;
            }
            let py = if mag { dy / 2 } else { dy } as usize;
            let pat_left = self.vram[(spg_base + pat * 8 + py) & 0x3FFF];
            let pat_right = if raw_size == 16 {
                self.vram[(spg_base + (pat + 2) * 8 + py) & 0x3FFF]
            } else {
                0
            };

            for dx in 0..span {
                let screen_x = sx + dx;
                if !(0..FULL_WIDTH as i32).contains(&screen_x) {
                    continue;
                }
                let px = if mag { dx / 2 } else { dx } as usize;
                let pat_byte = if px < 8 { pat_left } else { pat_right };
                if ((pat_byte >> (7 - (px & 7))) & 1) == 0 {
                    continue;
                }
                let ux = screen_x as usize;
                if occupied[ux] {
                    self.status |= 0x20;
                } else {
                    occupied[ux] = true;
                    if color != 0 {
                        out[ux] = TMS_PALETTE[usize::from(color)];
                    }
                }
            }
        }
    }

    fn render_mode4_line(&mut self, y: usize, backdrop: Rgb, out: &mut [Rgb; FULL_WIDTH]) {
        let name_base = usize::from(self.regs[2] & 0x0E) << 10;
        let lock_top_h = (self.regs[0] & 0x40) != 0 && y < 16;
        let lock_right_v = (self.regs[0] & 0x80) != 0;
        let hscroll = if lock_top_h { 0 } else { self.regs[8] };
        let mut bg_priority = [false; FULL_WIDTH];

        for x in 0..FULL_WIDTH {
            let vscroll = if lock_right_v && x >= 192 {
                0
            } else {
                usize::from(self.vscroll_latch)
            };
            let map_x = usize::from((x as u8).wrapping_sub(hscroll));
            let map_y = (y + vscroll) % 224;
            let tile_x = map_x >> 3;
            let tile_y = map_y >> 3;
            let entry_addr = (name_base + (tile_y * 32 + tile_x) * 2) & 0x3FFF;
            let entry =
                u16::from_le_bytes([self.vram[entry_addr], self.vram[(entry_addr + 1) & 0x3FFF]]);
            let tile_idx = usize::from(entry & 0x01FF);
            let hflip = (entry & 0x0200) != 0;
            let vflip = (entry & 0x0400) != 0;
            let pal_bank = if (entry & 0x0800) != 0 { 16 } else { 0 };
            let prio = (entry & 0x1000) != 0;

            let fine_x = if hflip { 7 - (map_x & 7) } else { map_x & 7 };
            let fine_y = if vflip { 7 - (map_y & 7) } else { map_y & 7 };
            let color = self.read_planar_pixel(tile_idx * 32 + fine_y * 4, fine_x);
            if prio && color != 0 {
                bg_priority[x] = true;
            }
            out[x] = self.cram_color(pal_bank + usize::from(color));
        }

        // Mode 4 sprites (64-entry SAT, up to 8 sprites per scanline).
        let sat_base = usize::from(self.regs[5] & 0x7E) << 7;
        let spg_base = usize::from(self.regs[6] & 0x04) << 11;
        let height: i32 = if (self.regs[1] & 0x02) != 0 { 16 } else { 8 };
        let shift_x: i32 = if (self.regs[0] & 0x08) != 0 { 8 } else { 0 };
        let mut occupied = [false; FULL_WIDTH];
        let mut count = 0usize;

        for i in 0..64usize {
            let raw_y = self.vram[(sat_base + i) & 0x3FFF];
            if raw_y == 0xD0 {
                break;
            }
            let sy = if raw_y >= 0xD1 {
                i32::from(raw_y) - 255
            } else {
                i32::from(raw_y) + 1
            };
            let dy = (y as i32) - sy;
            if dy < 0 || dy >= height {
                continue;
            }
            if count >= 8 {
                self.status |= 0x40;
                break;
            }
            count += 1;

            let x_byte = self.vram[(sat_base + 128 + i * 2) & 0x3FFF];
            let mut pat = usize::from(self.vram[(sat_base + 128 + i * 2 + 1) & 0x3FFF]);
            if height == 16 {
                pat &= !1;
            }
            let sx = i32::from(x_byte) - shift_x;
            let row_addr = spg_base + pat * 32 + (dy as usize) * 4;

            for dx in 0..8usize {
                let screen_x = sx + dx as i32;
                if !(0..FULL_WIDTH as i32).contains(&screen_x) {
                    continue;
                }
                let color = self.read_planar_pixel(row_addr, dx);
                if color == 0 {
                    continue;
                }
                let ux = screen_x as usize;
                if occupied[ux] {
                    self.status |= 0x20;
                } else {
                    occupied[ux] = true;
                    if !bg_priority[ux] {
                        out[ux] = self.cram_color(16 + usize::from(color));
                    }
                }
            }
        }

        // Mask leftmost 8 pixels with backdrop color when reg 0 bit 5 is set.
        if (self.regs[0] & 0x20) != 0 {
            out[..8].fill(backdrop);
        }
    }

    fn read_planar_pixel(&self, row_addr: usize, fine_x: usize) -> u8 {
        let shift = 7 - (fine_x & 7);
        let b0 = (self.vram[row_addr & 0x3FFF] >> shift) & 1;
        let b1 = (self.vram[(row_addr + 1) & 0x3FFF] >> shift) & 1;
        let b2 = (self.vram[(row_addr + 2) & 0x3FFF] >> shift) & 1;
        let b3 = (self.vram[(row_addr + 3) & 0x3FFF] >> shift) & 1;
        b0 | (b1 << 1) | (b2 << 2) | (b3 << 3)
    }

    pub(crate) fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.vram);
        out.extend_from_slice(&self.cram);
        out.extend_from_slice(&self.regs);
        out.push(self.status);
        push_u16(out, self.addr);
        out.push(self.code);
        push_bool(out, self.latch);
        out.push(self.latch_byte);
        out.push(self.cram_latch);
        out.push(self.read_buffer);
        push_u16(out, self.line);
        push_u16(out, self.dot_cycle);
        out.push(self.line_counter);
        push_bool(out, self.line_irq_pending);
        out.push(self.vscroll_latch);
        push_bool(out, self.prev_vblank_irq);
        out.extend_from_slice(&self.framebuffer);
    }

    pub(crate) fn decode_from(&mut self, r: &mut SnapReader<'_>) -> Result<(), PlatformError> {
        let vram = r.take_slice(VRAM_SIZE)?;
        let cram = r.take_slice(CRAM_SIZE)?;
        let regs = r.take_slice(16)?;
        let status = r.take_u8()?;
        let addr = r.take_u16()? & 0x3FFF;
        let code = r.take_u8()?;
        if code > 3 {
            return Err(PlatformError::InvalidSnapshot("invalid VDP command code"));
        }
        let latch = r.take_bool()?;
        let latch_byte = r.take_u8()?;
        let cram_latch = r.take_u8()?;
        let read_buffer = r.take_u8()?;
        let line = r.take_u16()?;
        if line >= SCANLINES_PER_FRAME {
            return Err(PlatformError::InvalidSnapshot("invalid VDP scanline"));
        }
        let dot_cycle = r.take_u16()?;
        if dot_cycle >= CYCLES_PER_SCANLINE {
            return Err(PlatformError::InvalidSnapshot("invalid VDP dot cycle"));
        }
        let line_counter = r.take_u8()?;
        let line_irq_pending = r.take_bool()?;
        let vscroll_latch = r.take_u8()?;
        let prev_vblank_irq = r.take_bool()?;
        let fb = r.take_slice(self.framebuffer.len())?;

        self.vram.copy_from_slice(vram);
        self.cram.copy_from_slice(cram);
        self.regs.copy_from_slice(regs);
        self.status = status;
        self.addr = addr;
        self.code = code;
        self.latch = latch;
        self.latch_byte = latch_byte;
        self.cram_latch = cram_latch;
        self.read_buffer = read_buffer;
        self.line = line;
        self.dot_cycle = dot_cycle;
        self.line_counter = line_counter;
        self.line_irq_pending = line_irq_pending;
        self.vscroll_latch = vscroll_latch;
        self.prev_vblank_irq = prev_vblank_irq;
        self.framebuffer.copy_from_slice(fb);
        Ok(())
    }
}
