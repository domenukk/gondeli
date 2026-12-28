// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room Yamaha V9938 VDP for MSX2 (`512x212` RGBA8888, 128 KiB VRAM).
//!
//! Supports:
//! - 128 KiB VRAM accessed via 17-bit address (`R#14` bits 2..0 + 14-bit latch).
//! - Control registers `R#0..=R#46` and status registers `S#0..=S#9` via `R#15`.
//! - 16-entry RGB333 programmable palette via port `0x9A` and `R#16`.
//! - Indirect register writes via port `0x9B` and `R#17` (with auto-increment).
//! - SCREEN 0 (40/80-col), 1, 2, 3, 4, 5, 6, 7, and 8 rendering into `512x212`
//!   (256-pixel modes are horizontally doubled; 192-line modes are centered at
//!   rows `10..202` with backdrop borders on `0..10` and `202..212`).
//! - Sprite mode 1 (SCREEN 1..=3) and sprite mode 2 (SCREEN 4..=8).
//! - Core VDP commands (`R#46`): `STOP`, `LMMV`, `LMMM`, `HMMV`, `HMMM`, `HMMC`.
//! - VBlank (`S#0` bit 7) and horizontal line (`S#1` bit 0, `R#19`) IRQs.

use alloc::vec;
use alloc::vec::Vec;
use gndli_plat_sdk::PlatformError;

use crate::codec::{SnapReader, push_bool, push_u16, push_u32};
use crate::vdp::{CYCLES_PER_SCANLINE, SCANLINES_PER_FRAME};

const VRAM_SIZE: usize = 128 * 1024;
const VRAM_MASK: usize = VRAM_SIZE - 1;
const REG_COUNT: usize = 47;
/// Output framebuffer width in pixels.
pub(crate) const FB_WIDTH: usize = 512;
/// Output framebuffer height in pixels.
pub(crate) const FB_HEIGHT: usize = 212;
const MAX_CMD_STEPS: usize = VRAM_SIZE;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Rgb {
    r: u8,
    g: u8,
    b: u8,
}

impl Rgb {
    const fn from_rgb333(packed: u16) -> Self {
        let r3 = ((packed >> 6) & 0x07) as u8;
        let g3 = ((packed >> 3) & 0x07) as u8;
        let b3 = (packed & 0x07) as u8;
        Self {
            r: (r3 << 5) | (r3 << 2) | (r3 >> 1),
            g: (g3 << 5) | (g3 << 2) | (g3 >> 1),
            b: (b3 << 5) | (b3 << 2) | (b3 >> 1),
        }
    }

    const fn from_gggrrrbb(byte: u8) -> Self {
        let g3 = (byte >> 5) & 0x07;
        let r3 = (byte >> 2) & 0x07;
        let b2 = byte & 0x03;
        Self {
            r: (r3 << 5) | (r3 << 2) | (r3 >> 1),
            g: (g3 << 5) | (g3 << 2) | (g3 >> 1),
            b: (b2 << 6) | (b2 << 4) | (b2 << 2) | b2,
        }
    }
}

const fn pack_rgb333(r: u16, g: u16, b: u16) -> u16 {
    ((r & 7) << 6) | ((g & 7) << 3) | (b & 7)
}

/// Default MSX2 16-entry RGB333 palette (power-on values).
const DEFAULT_PALETTE: [u16; 16] = [
    pack_rgb333(0, 0, 0), // 0: Transparent
    pack_rgb333(0, 0, 0), // 1: Black
    pack_rgb333(1, 6, 1), // 2: Medium Green
    pack_rgb333(3, 7, 3), // 3: Light Green
    pack_rgb333(1, 1, 7), // 4: Dark Blue
    pack_rgb333(2, 3, 7), // 5: Light Blue
    pack_rgb333(5, 1, 1), // 6: Dark Red
    pack_rgb333(2, 6, 7), // 7: Cyan
    pack_rgb333(7, 1, 1), // 8: Medium Red
    pack_rgb333(7, 3, 3), // 9: Light Red
    pack_rgb333(6, 6, 1), // 10: Dark Yellow
    pack_rgb333(6, 6, 4), // 11: Light Yellow
    pack_rgb333(1, 4, 1), // 12: Dark Green
    pack_rgb333(6, 2, 5), // 13: Magenta
    pack_rgb333(5, 5, 5), // 14: Gray
    pack_rgb333(7, 7, 7), // 15: White
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScreenMode {
    Text40,
    Text80,
    Graphic1,
    Graphic2,
    Multicolor,
    Graphic3,
    Graphic4,
    Graphic5,
    Graphic6,
    Graphic7,
}

#[derive(Debug, Clone, Copy)]
struct BitmapGeom {
    width: u16,
    bpp: u8,
    px_per_byte: u16,
    bytes_per_row: usize,
}

#[derive(Debug, Clone, Default)]
struct HmmcState {
    active: bool,
    dx_start: u16,
    dx: u16,
    dy: u16,
    rem_x: u16,
    nx_bytes: u16,
    rem_y: u16,
    step_x: i16,
    step_y: i16,
}

/// Yamaha V9938 VDP state.
#[derive(Debug, Clone)]
pub(crate) struct V9938 {
    vram: Vec<u8>,
    regs: [u8; REG_COUNT],
    palette: [u16; 16],
    pal_latch: bool,
    pal_rb: u8,
    s0: u8,
    s1: u8,
    addr: u32,
    latch: bool,
    latch_byte: u8,
    read_buffer: u8,
    line: u16,
    dot_cycle: u16,
    hmmc: HmmcState,
    framebuffer: Vec<u8>,
}

impl V9938 {
    pub(crate) fn new() -> Self {
        let mut vdp = Self {
            vram: vec![0u8; VRAM_SIZE],
            regs: [0; REG_COUNT],
            palette: DEFAULT_PALETTE,
            pal_latch: false,
            pal_rb: 0,
            s0: 0,
            s1: 0,
            addr: 0,
            latch: false,
            latch_byte: 0,
            read_buffer: 0,
            line: 0,
            dot_cycle: 0,
            hmmc: HmmcState::default(),
            framebuffer: vec![0u8; FB_WIDTH * FB_HEIGHT * 4],
        };
        vdp.reset();
        vdp
    }

    pub(crate) fn reset(&mut self) {
        self.vram.fill(0);
        self.regs.fill(0);
        self.palette = DEFAULT_PALETTE;
        self.pal_latch = false;
        self.pal_rb = 0;
        self.s0 = 0;
        self.s1 = 0;
        self.addr = 0;
        self.latch = false;
        self.latch_byte = 0;
        self.read_buffer = 0;
        self.line = 0;
        self.dot_cycle = 0;
        self.hmmc = HmmcState::default();
        self.framebuffer.fill(0);
        for px in self.framebuffer.as_chunks_mut::<4>().0 {
            px[3] = 0xFF;
        }
    }

    pub(crate) fn framebuffer_rgba(&self) -> &[u8] {
        &self.framebuffer
    }

    /// Reads the VDP data port (`0x98`).
    pub(crate) fn read_data(&mut self) -> u8 {
        self.latch = false;
        let ret = self.read_buffer;
        self.read_buffer = self.vram[(self.addr as usize) & VRAM_MASK];
        self.addr = (self.addr + 1) & (VRAM_MASK as u32);
        ret
    }

    /// Writes the VDP data port (`0x98`).
    pub(crate) fn write_data(&mut self, val: u8) {
        self.latch = false;
        self.read_buffer = val;
        self.vram[(self.addr as usize) & VRAM_MASK] = val;
        self.addr = (self.addr + 1) & (VRAM_MASK as u32);
    }

    /// Reads the selected status register (`S#0..=S#9`) via port `0x99`.
    pub(crate) fn read_status(&mut self) -> u8 {
        self.latch = false;
        let sel = self.regs[15] & 0x0F;
        match sel {
            0 => {
                let v = self.s0;
                self.s0 &= 0x1F;
                v
            }
            1 => {
                let v = self.s1;
                self.s1 &= !0x01;
                v
            }
            2 => {
                let active_lines = self.active_lines();
                let mut v = 0x00u8;
                if self.hmmc.active {
                    v |= 0x81; // TR + CE
                }
                if self.line >= active_lines {
                    v |= 0x40; // VR
                }
                if self.dot_cycle >= 180 {
                    v |= 0x20; // HR
                }
                v
            }
            3..=6 => 0,
            7 => self.regs[44],
            8 => self.dot_cycle as u8,
            9 => 0xFE,
            _ => 0xFF,
        }
    }

    /// Writes the VDP control/register-address port (`0x99`).
    pub(crate) fn write_control(&mut self, val: u8) {
        if !self.latch {
            self.latch_byte = val;
            self.latch = true;
            return;
        }
        self.latch = false;
        if (val & 0x80) != 0 {
            let reg = usize::from(val & 0x3F);
            self.write_reg(reg, self.latch_byte);
        } else {
            let low14 = (u32::from(val & 0x3F) << 8) | u32::from(self.latch_byte);
            let high3 = u32::from(self.regs[14] & 0x07) << 14;
            self.addr = (high3 | low14) & (VRAM_MASK as u32);
            if (val & 0x40) == 0 {
                self.read_buffer = self.vram[(self.addr as usize) & VRAM_MASK];
                self.addr = (self.addr + 1) & (VRAM_MASK as u32);
            }
        }
    }

    /// Writes a 2-byte RGB333 palette entry via port `0x9A` starting at `R#16`.
    pub(crate) fn write_palette(&mut self, val: u8) {
        if !self.pal_latch {
            self.pal_rb = val;
            self.pal_latch = true;
        } else {
            self.pal_latch = false;
            let idx = usize::from(self.regs[16] & 0x0F);
            let r = u16::from((self.pal_rb >> 4) & 0x07);
            let b = u16::from(self.pal_rb & 0x07);
            let g = u16::from(val & 0x07);
            self.palette[idx] = pack_rgb333(r, g, b);
            self.regs[16] = (self.regs[16].wrapping_add(1)) & 0x0F;
        }
    }

    /// Writes a control register indirectly via port `0x9B` indexed by `R#17`.
    pub(crate) fn write_indirect(&mut self, val: u8) {
        let ctrl = self.regs[17];
        let target = usize::from(ctrl & 0x3F);
        if target != 17 {
            self.write_reg(target, val);
        }
        if (ctrl & 0x80) == 0 {
            let next = (ctrl.wrapping_add(1)) & 0x3F;
            self.regs[17] = next;
        }
    }

    fn write_reg(&mut self, reg: usize, val: u8) {
        if reg >= REG_COUNT {
            return;
        }
        self.regs[reg] = val;
        match reg {
            14 => {
                self.addr = (self.addr & 0x3FFF) | (u32::from(val & 0x07) << 14);
                self.latch = false;
            }
            16 => {
                self.regs[16] = val & 0x0F;
                self.pal_latch = false;
            }
            44 if self.hmmc.active => {
                self.step_hmmc_byte(val);
            }
            46 => self.execute_command(val),
            _ => {}
        }
    }

    pub(crate) fn irq_pending(&self) -> bool {
        let vblank = (self.s0 & 0x80) != 0 && (self.regs[1] & 0x20) != 0;
        let line_irq = (self.s1 & 0x01) != 0 && (self.regs[0] & 0x10) != 0;
        vblank || line_irq
    }

    const fn active_lines(&self) -> u16 {
        if (self.regs[9] & 0x80) != 0 { 212 } else { 192 }
    }

    const fn screen_mode(&self) -> ScreenMode {
        let m5 = (self.regs[0] >> 3) & 1;
        let m4 = (self.regs[0] >> 2) & 1;
        let m3 = (self.regs[0] >> 1) & 1;
        let m2 = (self.regs[1] >> 3) & 1;
        let m1 = (self.regs[1] >> 4) & 1;
        let code = (m5 << 4) | (m4 << 3) | (m3 << 2) | (m2 << 1) | m1;
        match code {
            0b00001 => ScreenMode::Text40,
            0b00101 => ScreenMode::Text80,
            0b00000 => ScreenMode::Graphic1,
            0b00100 => ScreenMode::Graphic2,
            0b00010 => ScreenMode::Multicolor,
            0b01000 => ScreenMode::Graphic3,
            0b01100 => ScreenMode::Graphic4,
            0b10000 => ScreenMode::Graphic5,
            0b10100 => ScreenMode::Graphic6,
            0b11100 => ScreenMode::Graphic7,
            _ => ScreenMode::Graphic1,
        }
    }

    const fn bitmap_geom(mode: ScreenMode) -> Option<BitmapGeom> {
        match mode {
            ScreenMode::Graphic4 => Some(BitmapGeom {
                width: 256,
                bpp: 4,
                px_per_byte: 2,
                bytes_per_row: 128,
            }),
            ScreenMode::Graphic5 => Some(BitmapGeom {
                width: 512,
                bpp: 2,
                px_per_byte: 4,
                bytes_per_row: 128,
            }),
            ScreenMode::Graphic6 => Some(BitmapGeom {
                width: 512,
                bpp: 4,
                px_per_byte: 2,
                bytes_per_row: 256,
            }),
            ScreenMode::Graphic7 => Some(BitmapGeom {
                width: 256,
                bpp: 8,
                px_per_byte: 1,
                bytes_per_row: 256,
            }),
            _ => None,
        }
    }

    fn reg_u16(&self, lo: usize, mask: u16) -> u16 {
        u16::from_le_bytes([self.regs[lo], self.regs[lo + 1]]) & mask
    }

    fn vram_byte_addr(geom: BitmapGeom, x: u16, y: u16) -> usize {
        let bx = usize::from((x % geom.width) / geom.px_per_byte);
        let row = usize::from(y) & 0x03FF;
        (row * geom.bytes_per_row + bx) & VRAM_MASK
    }

    fn read_pixel(&self, geom: BitmapGeom, x: u16, y: u16) -> u8 {
        let byte = self.vram[Self::vram_byte_addr(geom, x, y)];
        match geom.bpp {
            4 => {
                if (x & 1) == 0 {
                    byte >> 4
                } else {
                    byte & 0x0F
                }
            }
            2 => {
                let shift = (3 - (x & 3)) * 2;
                (byte >> shift) & 0x03
            }
            _ => byte,
        }
    }

    fn write_pixel(&mut self, geom: BitmapGeom, x: u16, y: u16, src: u8, lop: u8) {
        let mask: u8 = match geom.bpp {
            4 => 0x0F,
            2 => 0x03,
            _ => 0xFF,
        };
        let s = src & mask;
        if (lop & 0x08) != 0 && s == 0 {
            return;
        }
        let d = self.read_pixel(geom, x, y);
        let out = match lop & 0x07 {
            0 => s,
            1 => s & d,
            2 => s | d,
            3 => s ^ d,
            4 => (!s) & mask,
            _ => s,
        } & mask;
        let addr = Self::vram_byte_addr(geom, x, y);
        match geom.bpp {
            4 => {
                if (x & 1) == 0 {
                    self.vram[addr] = (self.vram[addr] & 0x0F) | (out << 4);
                } else {
                    self.vram[addr] = (self.vram[addr] & 0xF0) | out;
                }
            }
            2 => {
                let shift = (3 - (x & 3)) * 2;
                self.vram[addr] = (self.vram[addr] & !(0x03 << shift)) | (out << shift);
            }
            _ => self.vram[addr] = out,
        }
    }

    fn step_hmmc_byte(&mut self, val: u8) {
        let Some(geom) = Self::bitmap_geom(self.screen_mode()) else {
            self.hmmc.active = false;
            return;
        };
        let addr = Self::vram_byte_addr(geom, self.hmmc.dx, self.hmmc.dy);
        self.vram[addr] = val;
        self.hmmc.dx = self.hmmc.dx.wrapping_add_signed(self.hmmc.step_x);
        self.hmmc.rem_x = self.hmmc.rem_x.saturating_sub(1);
        if self.hmmc.rem_x == 0 {
            self.hmmc.rem_y = self.hmmc.rem_y.saturating_sub(1);
            if self.hmmc.rem_y == 0 {
                self.hmmc.active = false;
            } else {
                self.hmmc.dx = self.hmmc.dx_start;
                self.hmmc.dy = self.hmmc.dy.wrapping_add_signed(self.hmmc.step_y) & 0x03FF;
                self.hmmc.rem_x = self.hmmc.nx_bytes;
            }
        }
    }

    fn execute_command(&mut self, cmd_byte: u8) {
        let op = cmd_byte >> 4;
        let lop = cmd_byte & 0x0F;
        if op == 0x00 {
            self.hmmc.active = false;
            return;
        }
        let Some(geom) = Self::bitmap_geom(self.screen_mode()) else {
            self.hmmc.active = false;
            return;
        };
        let sx0 = self.reg_u16(32, 0x01FF);
        let sy0 = self.reg_u16(34, 0x03FF);
        let dx0 = self.reg_u16(36, 0x01FF);
        let dy0 = self.reg_u16(38, 0x03FF);
        let raw_nx = self.reg_u16(40, 0x01FF);
        let raw_ny = self.reg_u16(42, 0x03FF);
        let arg = self.regs[45];
        let dir_x: i16 = if (arg & 0x04) != 0 { -1 } else { 1 };
        let dir_y: i16 = if (arg & 0x08) != 0 { -1 } else { 1 };
        let nx = if raw_nx == 0 { geom.width } else { raw_nx };
        let ny = if raw_ny == 0 { 512 } else { raw_ny };
        let clr = self.regs[44];
        self.hmmc.active = false;

        match op {
            0x0C => {
                // HMMV: high-speed fill (byte granularity).
                let step_x = dir_x * (geom.px_per_byte as i16);
                let cols = nx.div_ceil(geom.px_per_byte).max(1);
                let mut steps = 0usize;
                let mut dy = dy0;
                for _ in 0..ny {
                    let mut dx = dx0;
                    for _ in 0..cols {
                        if steps >= MAX_CMD_STEPS {
                            return;
                        }
                        let addr = Self::vram_byte_addr(geom, dx, dy);
                        self.vram[addr] = clr;
                        dx = dx.wrapping_add_signed(step_x);
                        steps += 1;
                    }
                    dy = dy.wrapping_add_signed(dir_y) & 0x03FF;
                }
            }
            0x08 => {
                // LMMV: logical fill (pixel granularity).
                let mut steps = 0usize;
                let mut dy = dy0;
                for _ in 0..ny {
                    let mut dx = dx0;
                    for _ in 0..nx {
                        if steps >= MAX_CMD_STEPS {
                            return;
                        }
                        self.write_pixel(geom, dx, dy, clr, lop);
                        dx = dx.wrapping_add_signed(dir_x);
                        steps += 1;
                    }
                    dy = dy.wrapping_add_signed(dir_y) & 0x03FF;
                }
            }
            0x0D => {
                // HMMM: high-speed VRAM->VRAM copy (byte granularity).
                let step_x = dir_x * (geom.px_per_byte as i16);
                let cols = nx.div_ceil(geom.px_per_byte).max(1);
                let mut steps = 0usize;
                let mut sy = sy0;
                let mut dy = dy0;
                for _ in 0..ny {
                    let mut sx = sx0;
                    let mut dx = dx0;
                    for _ in 0..cols {
                        if steps >= MAX_CMD_STEPS {
                            return;
                        }
                        let b = self.vram[Self::vram_byte_addr(geom, sx, sy)];
                        let dst = Self::vram_byte_addr(geom, dx, dy);
                        self.vram[dst] = b;
                        sx = sx.wrapping_add_signed(step_x);
                        dx = dx.wrapping_add_signed(step_x);
                        steps += 1;
                    }
                    sy = sy.wrapping_add_signed(dir_y) & 0x03FF;
                    dy = dy.wrapping_add_signed(dir_y) & 0x03FF;
                }
            }
            0x09 => {
                // LMMM: logical VRAM->VRAM copy (pixel granularity).
                let mut steps = 0usize;
                let mut sy = sy0;
                let mut dy = dy0;
                for _ in 0..ny {
                    let mut sx = sx0;
                    let mut dx = dx0;
                    for _ in 0..nx {
                        if steps >= MAX_CMD_STEPS {
                            return;
                        }
                        let p = self.read_pixel(geom, sx, sy);
                        self.write_pixel(geom, dx, dy, p, lop);
                        sx = sx.wrapping_add_signed(dir_x);
                        dx = dx.wrapping_add_signed(dir_x);
                        steps += 1;
                    }
                    sy = sy.wrapping_add_signed(dir_y) & 0x03FF;
                    dy = dy.wrapping_add_signed(dir_y) & 0x03FF;
                }
            }
            0x0F => {
                // HMMC: CPU->VRAM streaming copy starting with current R#44 byte.
                let nx_bytes = nx.div_ceil(geom.px_per_byte).max(1);
                self.hmmc = HmmcState {
                    active: true,
                    dx_start: dx0,
                    dx: dx0,
                    dy: dy0,
                    rem_x: nx_bytes,
                    nx_bytes,
                    rem_y: ny,
                    step_x: dir_x * (geom.px_per_byte as i16),
                    step_y: dir_y,
                };
                self.step_hmmc_byte(clr);
            }
            _ => {}
        }
    }

    fn pal_rgb(&self, idx: u8) -> Rgb {
        Rgb::from_rgb333(self.palette[usize::from(idx & 0x0F)])
    }

    fn backdrop_rgb(&self, mode: ScreenMode) -> Rgb {
        if mode == ScreenMode::Graphic7 {
            Rgb::from_gggrrrbb(self.regs[7])
        } else {
            self.pal_rgb(self.regs[7] & 0x0F)
        }
    }

    fn put_px(&mut self, fb_y: usize, x: usize, rgb: Rgb) {
        if fb_y < FB_HEIGHT && x < FB_WIDTH {
            let dst = (fb_y * FB_WIDTH + x) * 4;
            self.framebuffer[dst] = rgb.r;
            self.framebuffer[dst + 1] = rgb.g;
            self.framebuffer[dst + 2] = rgb.b;
            self.framebuffer[dst + 3] = 0xFF;
        }
    }

    fn put_px2(&mut self, fb_y: usize, x256: usize, rgb: Rgb) {
        self.put_px(fb_y, x256 * 2, rgb);
        self.put_px(fb_y, x256 * 2 + 1, rgb);
    }

    fn fill_row(&mut self, fb_y: usize, rgb: Rgb) {
        if fb_y >= FB_HEIGHT {
            return;
        }
        let base = fb_y * FB_WIDTH * 4;
        for x in 0..FB_WIDTH {
            let dst = base + x * 4;
            self.framebuffer[dst] = rgb.r;
            self.framebuffer[dst + 1] = rgb.g;
            self.framebuffer[dst + 2] = rgb.b;
            self.framebuffer[dst + 3] = 0xFF;
        }
    }

    fn resolve_color(&self, idx: u8, bg: Rgb, tp_opaque: bool) -> Rgb {
        if idx == 0 && !tp_opaque {
            bg
        } else {
            self.pal_rgb(idx)
        }
    }

    fn render_scanline(&mut self, line: usize) {
        let mode = self.screen_mode();
        let bg = self.backdrop_rgb(mode);
        let active = usize::from(self.active_lines());
        let y_off = if active == FB_HEIGHT { 0 } else { 10 };
        if line == 0 && y_off > 0 {
            for by in 0..y_off {
                self.fill_row(by, bg);
                self.fill_row(y_off + active + by, bg);
            }
        }
        let fb_y = y_off + line;
        self.fill_row(fb_y, bg);
        if (self.regs[1] & 0x40) == 0 {
            return;
        }
        let sy = (line + usize::from(self.regs[23])) & 0xFF;
        let tp_opaque = (self.regs[8] & 0x20) != 0;

        match mode {
            ScreenMode::Text40 => {
                let name_base = usize::from(self.regs[2] & 0x7F) << 10;
                let pat_base = usize::from(self.regs[4] & 0x3F) << 11;
                let fg = self.pal_rgb(self.regs[7] >> 4);
                let row = line >> 3;
                let fine = line & 7;
                for col in 0..40usize {
                    let ch = usize::from(self.vram[(name_base + row * 40 + col) & VRAM_MASK]);
                    let bits = self.vram[(pat_base + ch * 8 + fine) & VRAM_MASK];
                    for bit in 0..6usize {
                        if ((bits >> (7 - bit)) & 1) != 0 {
                            self.put_px2(fb_y, 8 + col * 6 + bit, fg);
                        }
                    }
                }
            }
            ScreenMode::Text80 => {
                let name_base = usize::from(self.regs[2] & 0x7C) << 10;
                let pat_base = usize::from(self.regs[4] & 0x3F) << 11;
                let fg = self.pal_rgb(self.regs[7] >> 4);
                let row = line >> 3;
                let fine = line & 7;
                for col in 0..80usize {
                    let ch = usize::from(self.vram[(name_base + row * 80 + col) & VRAM_MASK]);
                    let bits = self.vram[(pat_base + ch * 8 + fine) & VRAM_MASK];
                    for bit in 0..6usize {
                        if ((bits >> (7 - bit)) & 1) != 0 {
                            self.put_px(fb_y, 16 + col * 6 + bit, fg);
                        }
                    }
                }
            }
            ScreenMode::Graphic1 => {
                let name_base = usize::from(self.regs[2] & 0x7F) << 10;
                let col_base =
                    (usize::from(self.regs[10] & 0x07) << 14) | (usize::from(self.regs[3]) << 6);
                let pat_base = usize::from(self.regs[4] & 0x3F) << 11;
                let row = line >> 3;
                let fine = line & 7;
                for col in 0..32usize {
                    let ch = usize::from(self.vram[(name_base + row * 32 + col) & VRAM_MASK]);
                    let bits = self.vram[(pat_base + ch * 8 + fine) & VRAM_MASK];
                    let cbyte = self.vram[(col_base + (ch >> 3)) & VRAM_MASK];
                    let fg = self.resolve_color(cbyte >> 4, bg, tp_opaque);
                    let cbg = self.resolve_color(cbyte & 0x0F, bg, tp_opaque);
                    for bit in 0..8usize {
                        let px = if ((bits >> (7 - bit)) & 1) != 0 {
                            fg
                        } else {
                            cbg
                        };
                        self.put_px2(fb_y, col * 8 + bit, px);
                    }
                }
                self.render_sprites_mode1(line, fb_y);
            }
            ScreenMode::Graphic2 | ScreenMode::Graphic3 => {
                let name_base = usize::from(self.regs[2] & 0x7F) << 10;
                let col_base = (usize::from(self.regs[10] & 0x07) << 14)
                    | (usize::from(self.regs[3] & 0x80) << 6);
                let pat_base = usize::from(self.regs[4] & 0x3C) << 11;
                let row = line >> 3;
                let fine = line & 7;
                let third = row >> 3;
                let col_mask = (usize::from(self.regs[3] & 0x7F) << 3) | 7;
                let pat_mask = (usize::from(self.regs[4] & 0x03) << 8) | 0xFF;
                for col in 0..32usize {
                    let ch = usize::from(self.vram[(name_base + row * 32 + col) & VRAM_MASK]);
                    let idx = (third << 8) | ch;
                    let bits = self.vram[(pat_base + (idx & pat_mask) * 8 + fine) & VRAM_MASK];
                    let cbyte = self.vram[(col_base + (idx & col_mask) * 8 + fine) & VRAM_MASK];
                    let fg = self.resolve_color(cbyte >> 4, bg, tp_opaque);
                    let cbg = self.resolve_color(cbyte & 0x0F, bg, tp_opaque);
                    for bit in 0..8usize {
                        let px = if ((bits >> (7 - bit)) & 1) != 0 {
                            fg
                        } else {
                            cbg
                        };
                        self.put_px2(fb_y, col * 8 + bit, px);
                    }
                }
                if mode == ScreenMode::Graphic2 {
                    self.render_sprites_mode1(line, fb_y);
                } else {
                    self.render_sprites_mode2(line, fb_y, false);
                }
            }
            ScreenMode::Multicolor => {
                let name_base = usize::from(self.regs[2] & 0x7F) << 10;
                let pat_base = usize::from(self.regs[4] & 0x3F) << 11;
                let row = line >> 3;
                let sub = (row & 3) * 2 + ((line >> 2) & 1);
                for col in 0..32usize {
                    let ch = usize::from(self.vram[(name_base + row * 32 + col) & VRAM_MASK]);
                    let cbyte = self.vram[(pat_base + ch * 8 + sub) & VRAM_MASK];
                    let left = self.resolve_color(cbyte >> 4, bg, tp_opaque);
                    let right = self.resolve_color(cbyte & 0x0F, bg, tp_opaque);
                    for dx in 0..4usize {
                        self.put_px2(fb_y, col * 8 + dx, left);
                        self.put_px2(fb_y, col * 8 + 4 + dx, right);
                    }
                }
                self.render_sprites_mode1(line, fb_y);
            }
            ScreenMode::Graphic4 => {
                let page = usize::from((self.regs[2] >> 5) & 0x03) * 0x8000;
                let row_addr = page + sy * 128;
                for bx in 0..128usize {
                    let byte = self.vram[(row_addr + bx) & VRAM_MASK];
                    let hi = self.resolve_color(byte >> 4, bg, tp_opaque);
                    let lo = self.resolve_color(byte & 0x0F, bg, tp_opaque);
                    self.put_px2(fb_y, bx * 2, hi);
                    self.put_px2(fb_y, bx * 2 + 1, lo);
                }
                self.render_sprites_mode2(line, fb_y, false);
            }
            ScreenMode::Graphic5 => {
                let page = usize::from((self.regs[2] >> 5) & 0x03) * 0x8000;
                let row_addr = page + sy * 128;
                for bx in 0..128usize {
                    let byte = self.vram[(row_addr + bx) & VRAM_MASK];
                    for p in 0..4usize {
                        let c = (byte >> (6 - p * 2)) & 0x03;
                        let rgb = self.resolve_color(c, bg, tp_opaque);
                        self.put_px(fb_y, bx * 4 + p, rgb);
                    }
                }
                self.render_sprites_mode2(line, fb_y, false);
            }
            ScreenMode::Graphic6 => {
                let page = usize::from((self.regs[2] >> 5) & 0x01) * 0x10000;
                let row_addr = page + sy * 256;
                for bx in 0..256usize {
                    let byte = self.vram[(row_addr + bx) & VRAM_MASK];
                    let hi = self.resolve_color(byte >> 4, bg, tp_opaque);
                    let lo = self.resolve_color(byte & 0x0F, bg, tp_opaque);
                    self.put_px(fb_y, bx * 2, hi);
                    self.put_px(fb_y, bx * 2 + 1, lo);
                }
                self.render_sprites_mode2(line, fb_y, false);
            }
            ScreenMode::Graphic7 => {
                let page = usize::from((self.regs[2] >> 5) & 0x01) * 0x10000;
                let row_addr = page + sy * 256;
                for x in 0..256usize {
                    let byte = self.vram[(row_addr + x) & VRAM_MASK];
                    let rgb = if byte == 0 && !tp_opaque {
                        bg
                    } else {
                        Rgb::from_gggrrrbb(byte)
                    };
                    self.put_px2(fb_y, x, rgb);
                }
                self.render_sprites_mode2(line, fb_y, true);
            }
        }
    }

    fn render_sprites_mode1(&mut self, line: usize, fb_y: usize) {
        if (self.regs[8] & 0x02) != 0 {
            return;
        }
        let sat = (usize::from(self.regs[11] & 0x03) << 15) | (usize::from(self.regs[5]) << 7);
        let sgt = usize::from(self.regs[6] & 0x3F) << 11;
        let large = (self.regs[1] & 0x02) != 0;
        let mag = (self.regs[1] & 0x01) != 0;
        let base_size: usize = if large { 16 } else { 8 };
        let draw_size = if mag { base_size * 2 } else { base_size };
        let mut shown = 0usize;
        for idx in 0..32usize {
            let raw_y = self.vram[(sat + idx * 4) & VRAM_MASK];
            if raw_y == 0xD0 {
                break;
            }
            let sy = (usize::from(raw_y) + 1) & 0xFF;
            let row = line.wrapping_sub(sy) & 0xFF;
            if row >= draw_size {
                continue;
            }
            shown += 1;
            if shown > 4 {
                self.s0 = (self.s0 & 0xC0) | 0x40 | (idx as u8);
                break;
            }
            let raw_x = self.vram[(sat + idx * 4 + 1) & VRAM_MASK];
            let mut pat = usize::from(self.vram[(sat + idx * 4 + 2) & VRAM_MASK]);
            if large {
                pat &= !3;
            }
            let attr = self.vram[(sat + idx * 4 + 3) & VRAM_MASK];
            let color = attr & 0x0F;
            if color == 0 {
                continue;
            }
            let x_start = isize::from(raw_x) - if (attr & 0x80) != 0 { 32 } else { 0 };
            let py = if mag { row >> 1 } else { row };
            let rgb = self.pal_rgb(color);
            for dx in 0..draw_size {
                let px = if mag { dx >> 1 } else { dx };
                let p_off = if px < 8 { py } else { 16 + py };
                let bits = self.vram[(sgt + pat * 8 + p_off) & VRAM_MASK];
                if ((bits >> (7 - (px & 7))) & 1) != 0 {
                    let sx = x_start + dx as isize;
                    if (0..256).contains(&sx) {
                        self.put_px2(fb_y, sx as usize, rgb);
                    }
                }
            }
        }
    }

    fn render_sprites_mode2(&mut self, line: usize, fb_y: usize, is_g7: bool) {
        if (self.regs[8] & 0x02) != 0 {
            return;
        }
        let sat =
            (usize::from(self.regs[11] & 0x03) << 15) | (usize::from(self.regs[5] & 0xFC) << 7);
        let sct = sat.saturating_sub(0x200);
        let sgt = usize::from(self.regs[6] & 0x3F) << 11;
        let large = (self.regs[1] & 0x02) != 0;
        let mag = (self.regs[1] & 0x01) != 0;
        let base_size: usize = if large { 16 } else { 8 };
        let draw_size = if mag { base_size * 2 } else { base_size };
        let mut shown = 0usize;
        for idx in 0..32usize {
            let raw_y = self.vram[(sat + idx * 4) & VRAM_MASK];
            if raw_y == 0xD8 {
                break;
            }
            let sy = (usize::from(raw_y) + 1) & 0xFF;
            let row = line.wrapping_sub(sy) & 0xFF;
            if row >= draw_size {
                continue;
            }
            shown += 1;
            if shown > 8 {
                self.s0 = (self.s0 & 0xC0) | 0x40 | (idx as u8);
                break;
            }
            let raw_x = self.vram[(sat + idx * 4 + 1) & VRAM_MASK];
            let mut pat = usize::from(self.vram[(sat + idx * 4 + 2) & VRAM_MASK]);
            if large {
                pat &= !3;
            }
            let py = if mag { row >> 1 } else { row };
            let attr = self.vram[(sct + idx * 16 + py) & VRAM_MASK];
            let color = attr & 0x0F;
            if color == 0 {
                continue;
            }
            let x_start = isize::from(raw_x) - if (attr & 0x80) != 0 { 32 } else { 0 };
            let rgb = if is_g7 {
                const G7_SPRITE_PAL: [u8; 16] = [
                    0x00, 0x02, 0x10, 0x12, 0x80, 0x82, 0x90, 0x92, 0x9E, 0x03, 0x1C, 0x1F, 0xE0,
                    0xE3, 0xFC, 0xFF,
                ];
                Rgb::from_gggrrrbb(G7_SPRITE_PAL[usize::from(color & 0x0F)])
            } else {
                self.pal_rgb(color)
            };
            for dx in 0..draw_size {
                let px = if mag { dx >> 1 } else { dx };
                let p_off = if px < 8 { py } else { 16 + py };
                let bits = self.vram[(sgt + pat * 8 + p_off) & VRAM_MASK];
                if ((bits >> (7 - (px & 7))) & 1) != 0 {
                    let sx = x_start + dx as isize;
                    if (0..256).contains(&sx) {
                        self.put_px2(fb_y, sx as usize, rgb);
                    }
                }
            }
        }
    }

    /// Advances the V9938 by `cycles` Z80 T-cycles, returning `true` when a frame completes.
    pub(crate) fn tick_cycles(&mut self, mut cycles: u32) -> bool {
        let mut frame_done = false;
        while cycles > 0 {
            let rem = u32::from(CYCLES_PER_SCANLINE - self.dot_cycle);
            let step = cycles.min(rem);
            self.dot_cycle += step as u16;
            cycles -= step;
            if self.dot_cycle < CYCLES_PER_SCANLINE {
                continue;
            }
            self.dot_cycle = 0;
            let active = self.active_lines();
            if self.line == u16::from(self.regs[19].wrapping_sub(self.regs[23])) {
                self.s1 |= 0x01;
            }
            if self.line < active {
                self.render_scanline(usize::from(self.line));
            } else if self.line == active {
                self.s0 |= 0x80;
            }
            self.line += 1;
            if self.line >= SCANLINES_PER_FRAME {
                self.line = 0;
                frame_done = true;
            }
        }
        frame_done
    }

    pub(crate) fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.regs);
        for &c in &self.palette {
            push_u16(out, c);
        }
        push_bool(out, self.pal_latch);
        out.extend_from_slice(&[self.pal_rb, self.s0, self.s1]);
        push_u32(out, self.addr);
        push_bool(out, self.latch);
        out.extend_from_slice(&[self.latch_byte, self.read_buffer]);
        push_u16(out, self.line);
        push_u16(out, self.dot_cycle);
        push_bool(out, self.hmmc.active);
        push_u16(out, self.hmmc.dx_start);
        push_u16(out, self.hmmc.dx);
        push_u16(out, self.hmmc.dy);
        push_u16(out, self.hmmc.rem_x);
        push_u16(out, self.hmmc.nx_bytes);
        push_u16(out, self.hmmc.rem_y);
        push_u16(out, self.hmmc.step_x as u16);
        push_u16(out, self.hmmc.step_y as u16);
        out.extend_from_slice(&self.vram);
        out.extend_from_slice(&self.framebuffer);
    }

    pub(crate) fn decode_from(&mut self, r: &mut SnapReader<'_>) -> Result<(), PlatformError> {
        let mut regs = [0u8; REG_COUNT];
        r.copy_into(&mut regs)?;
        let mut palette = [0u16; 16];
        for slot in &mut palette {
            *slot = r.take_u16()? & 0x01FF;
        }
        let pal_latch = r.take_bool()?;
        let pal_rb = r.take_u8()?;
        let s0 = r.take_u8()?;
        let s1 = r.take_u8()?;
        let addr = r.take_u32()? & (VRAM_MASK as u32);
        let latch = r.take_bool()?;
        let latch_byte = r.take_u8()?;
        let read_buffer = r.take_u8()?;
        let line = r.take_u16()?;
        let dot_cycle = r.take_u16()?;
        if line >= SCANLINES_PER_FRAME || dot_cycle >= CYCLES_PER_SCANLINE {
            return Err(PlatformError::InvalidSnapshot(
                "invalid V9938 raster position",
            ));
        }
        let hmmc = HmmcState {
            active: r.take_bool()?,
            dx_start: r.take_u16()?,
            dx: r.take_u16()?,
            dy: r.take_u16()?,
            rem_x: r.take_u16()?,
            nx_bytes: r.take_u16()?,
            rem_y: r.take_u16()?,
            step_x: r.take_u16()? as i16,
            step_y: r.take_u16()? as i16,
        };
        let vram = r.take_slice(VRAM_SIZE)?;
        let fb = r.take_slice(FB_WIDTH * FB_HEIGHT * 4)?;

        self.regs = regs;
        self.palette = palette;
        self.pal_latch = pal_latch;
        self.pal_rb = pal_rb;
        self.s0 = s0;
        self.s1 = s1;
        self.addr = addr;
        self.latch = latch;
        self.latch_byte = latch_byte;
        self.read_buffer = read_buffer;
        self.line = line;
        self.dot_cycle = dot_cycle;
        self.hmmc = hmmc;
        self.vram.copy_from_slice(vram);
        self.framebuffer.copy_from_slice(fb);
        Ok(())
    }
}
