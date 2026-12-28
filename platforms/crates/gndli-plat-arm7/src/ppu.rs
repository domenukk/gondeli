// SPDX-License-Identifier: MIT OR Apache-2.0
//! Game Boy Advance PPU (240x160 RGBA8888, 228 scanlines, Modes 0/3/4/5, OBJ).

use alloc::vec;
use alloc::vec::Vec;
use gndli_plat_sdk::PlatformError;

use crate::state::{StateReader, StateWriter};

/// Visible display width in pixels.
pub const SCREEN_WIDTH: usize = 240;
/// Visible display height in pixels.
pub const SCREEN_HEIGHT: usize = 160;
/// Total scanlines per frame (160 visible + 68 VBlank).
pub const TOTAL_LINES: u16 = 228;
/// CPU cycles per scanline.
pub const CYCLES_PER_LINE: u32 = 1_232;
/// CPU cycles spent in visible HDraw before HBlank begins.
pub const HDRAW_CYCLES: u32 = 960;
/// Palette RAM size in bytes (1 KiB).
pub const PRAM_SIZE: usize = 1_024;
/// Video RAM size in bytes (96 KiB).
pub const VRAM_SIZE: usize = 98_304;
/// Object Attribute Memory size in bytes (1 KiB, 128 sprites).
pub const OAM_SIZE: usize = 1_024;
/// Packed RGBA8888 framebuffer byte size (`240 * 160 * 4`).
pub const FRAMEBUFFER_SIZE: usize = SCREEN_WIDTH * SCREEN_HEIGHT * 4;

/// Events emitted while advancing the PPU.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PpuEvents {
    /// Interrupt flags to OR into `IF` (bit 0 = VBlank, bit 1 = HBlank, bit 2 = VCount).
    pub irq_flags: u16,
    /// `true` when HBlank began on a visible scanline (`0..160`).
    pub hblank_dma: bool,
    /// `true` when VBlank began (`vcount` transitioned to `160`).
    pub vblank_dma: bool,
}

#[derive(Debug, Clone, Copy)]
struct ObjDims {
    width: usize,
    height: usize,
}

#[derive(Debug, Clone, Copy)]
struct BgDims {
    width: usize,
    height: usize,
}

/// GBA Picture Processing Unit state and VRAM/PRAM/OAM backing buffers.
#[derive(Debug, Clone)]
pub struct Ppu {
    /// `DISPCNT` (`0x0400_0000`).
    pub dispcnt: u16,
    /// `DISPSTAT` writable control/LYC bits (`0x0400_0004`, bits 3..5 and 8..15).
    pub dispstat: u16,
    /// Current scanline `VCOUNT` (`0..=227`).
    pub vcount: u16,
    /// `BG0CNT..=BG3CNT` (`0x0400_0008..=0x0400_000E`).
    pub bgcnt: [u16; 4],
    /// `BG0HOFS..=BG3HOFS` (9-bit horizontal scroll offsets).
    pub bghofs: [u16; 4],
    /// `BG0VOFS..=BG3VOFS` (9-bit vertical scroll offsets).
    pub bgvofs: [u16; 4],
    /// Cycle offset within the current scanline (`0..CYCLES_PER_LINE`).
    pub line_cycle: u32,
    /// Palette RAM (`0x0500_0000`, 1 KiB).
    pub pram: [u8; PRAM_SIZE],
    /// Video RAM (`0x0600_0000`, 96 KiB, heap-allocated).
    pub vram: Vec<u8>,
    /// Object Attribute Memory (`0x0700_0000`, 1 KiB).
    pub oam: [u8; OAM_SIZE],
    /// Packed RGBA8888 output framebuffer (`240 * 160 * 4` bytes).
    pub framebuffer: Vec<u8>,
}

impl Default for Ppu {
    fn default() -> Self {
        Self::new()
    }
}

impl Ppu {
    /// Creates a zero-initialized GBA PPU.
    #[must_use]
    pub fn new() -> Self {
        Self {
            dispcnt: 0,
            dispstat: 0,
            vcount: 0,
            bgcnt: [0; 4],
            bghofs: [0; 4],
            bgvofs: [0; 4],
            line_cycle: 0,
            pram: [0; PRAM_SIZE],
            vram: vec![0; VRAM_SIZE],
            oam: [0; OAM_SIZE],
            framebuffer: vec![0; FRAMEBUFFER_SIZE],
        }
    }

    /// Resets PPU registers, RAM, and framebuffer to power-on state.
    pub fn reset(&mut self) {
        self.dispcnt = 0;
        self.dispstat = 0;
        self.vcount = 0;
        self.bgcnt = [0; 4];
        self.bghofs = [0; 4];
        self.bgvofs = [0; 4];
        self.line_cycle = 0;
        self.pram.fill(0);
        self.vram.fill(0);
        self.oam.fill(0);
        self.framebuffer.fill(0);
    }

    /// Reads `DISPSTAT` including dynamic VBlank, HBlank, and VCount match bits.
    #[must_use]
    pub fn read_dispstat(&self) -> u16 {
        let mut val = self.dispstat & 0xFF38;
        if (160..227).contains(&self.vcount) {
            val |= 1 << 0;
        }
        if self.line_cycle >= HDRAW_CYCLES {
            val |= 1 << 1;
        }
        if self.vcount == (self.dispstat >> 8) {
            val |= 1 << 2;
        }
        val
    }

    /// Writes the writable control and `LYC` bits of `DISPSTAT`.
    pub fn write_dispstat(&mut self, val: u16) {
        self.dispstat = val & 0xFF38;
    }

    /// Returns the number of CPU cycles until the next HBlank or scanline boundary.
    #[must_use]
    pub const fn cycles_until_next_event(&self) -> u32 {
        if self.line_cycle < HDRAW_CYCLES {
            HDRAW_CYCLES - self.line_cycle
        } else {
            CYCLES_PER_LINE - self.line_cycle
        }
    }

    /// Advances the PPU by `cycles` CPU cycles in a single batched pass.
    pub fn step(&mut self, cycles: u32) -> PpuEvents {
        let mut events = PpuEvents::default();
        let mut rem = cycles;
        while rem > 0 {
            if self.line_cycle < HDRAW_CYCLES {
                let to_hblank = HDRAW_CYCLES - self.line_cycle;
                if rem < to_hblank {
                    self.line_cycle += rem;
                    break;
                }
                rem -= to_hblank;
                self.line_cycle = HDRAW_CYCLES;
                if usize::from(self.vcount) < SCREEN_HEIGHT {
                    self.render_scanline(usize::from(self.vcount));
                    events.hblank_dma = true;
                }
                if (self.dispstat & (1 << 4)) != 0 {
                    events.irq_flags |= 1 << 1;
                }
            } else {
                let to_eol = CYCLES_PER_LINE - self.line_cycle;
                if rem < to_eol {
                    self.line_cycle += rem;
                    break;
                }
                rem -= to_eol;
                self.line_cycle = 0;
                self.vcount += 1;
                if self.vcount >= TOTAL_LINES {
                    self.vcount = 0;
                }
                if self.vcount == 160 {
                    events.vblank_dma = true;
                    if (self.dispstat & (1 << 3)) != 0 {
                        events.irq_flags |= 1 << 0;
                    }
                }
                if self.vcount == (self.dispstat >> 8) && (self.dispstat & (1 << 5)) != 0 {
                    events.irq_flags |= 1 << 2;
                }
            }
        }
        events
    }

    /// Reads an 8-bit value from PRAM (`addr` masked to 1 KiB).
    #[must_use]
    pub fn read_pram8(&self, addr: u32) -> u8 {
        self.pram[(addr as usize) & (PRAM_SIZE - 1)]
    }

    /// Reads a 16-bit aligned value from PRAM.
    #[must_use]
    pub fn read_pram16(&self, addr: u32) -> u16 {
        let off = (addr as usize) & (PRAM_SIZE - 2);
        u16::from_le_bytes([self.pram[off], self.pram[off + 1]])
    }

    /// Writes an 8-bit value to PRAM (GBA mirrors the byte across both halves of the halfword).
    pub fn write_pram8(&mut self, addr: u32, val: u8) {
        let off = (addr as usize) & (PRAM_SIZE - 2);
        self.pram[off] = val;
        self.pram[off + 1] = val;
    }

    /// Writes a 16-bit aligned value to PRAM.
    pub fn write_pram16(&mut self, addr: u32, val: u16) {
        let off = (addr as usize) & (PRAM_SIZE - 2);
        let bytes = val.to_le_bytes();
        self.pram[off] = bytes[0];
        self.pram[off + 1] = bytes[1];
    }

    /// Reads an 8-bit value from mirrored 96 KiB VRAM.
    #[must_use]
    pub fn read_vram8(&self, addr: u32) -> u8 {
        self.vram[vram_offset(addr)]
    }

    /// Reads a 16-bit aligned value from mirrored 96 KiB VRAM.
    #[must_use]
    pub fn read_vram16(&self, addr: u32) -> u16 {
        let off = vram_offset(addr) & !1;
        u16::from_le_bytes([self.vram[off], self.vram[off + 1]])
    }

    /// Writes an 8-bit value to VRAM (duplicates into halfword in BG region; ignored in OBJ).
    pub fn write_vram8(&mut self, addr: u32, val: u8) {
        let off = vram_offset(addr);
        let mode = self.dispcnt & 0x7;
        let bg_limit = if mode >= 3 { 0x14000 } else { 0x10000 };
        if off < bg_limit {
            let aligned = off & !1;
            self.vram[aligned] = val;
            self.vram[aligned + 1] = val;
        }
    }

    /// Writes a 16-bit aligned value to mirrored 96 KiB VRAM.
    pub fn write_vram16(&mut self, addr: u32, val: u16) {
        let off = vram_offset(addr) & !1;
        let bytes = val.to_le_bytes();
        self.vram[off] = bytes[0];
        self.vram[off + 1] = bytes[1];
    }

    /// Reads an 8-bit value from OAM (`addr` masked to 1 KiB).
    #[must_use]
    pub fn read_oam8(&self, addr: u32) -> u8 {
        self.oam[(addr as usize) & (OAM_SIZE - 1)]
    }

    /// Reads a 16-bit aligned value from OAM.
    #[must_use]
    pub fn read_oam16(&self, addr: u32) -> u16 {
        let off = (addr as usize) & (OAM_SIZE - 2);
        u16::from_le_bytes([self.oam[off], self.oam[off + 1]])
    }

    /// Writes a 16-bit aligned value to OAM. (8-bit OAM writes are ignored on GBA.)
    pub fn write_oam16(&mut self, addr: u32, val: u16) {
        let off = (addr as usize) & (OAM_SIZE - 2);
        let bytes = val.to_le_bytes();
        self.oam[off] = bytes[0];
        self.oam[off + 1] = bytes[1];
    }

    /// Writes an I/O register halfword (`offset` in `0x000..0x020`).
    pub fn write_io16(&mut self, offset: u32, val: u16) {
        match offset {
            0x000 => self.dispcnt = val,
            0x004 => self.write_dispstat(val),
            0x008 => self.bgcnt[0] = val,
            0x00A => self.bgcnt[1] = val,
            0x00C => self.bgcnt[2] = val,
            0x00E => self.bgcnt[3] = val,
            0x010 => self.bghofs[0] = val & 0x1FF,
            0x012 => self.bgvofs[0] = val & 0x1FF,
            0x014 => self.bghofs[1] = val & 0x1FF,
            0x016 => self.bgvofs[1] = val & 0x1FF,
            0x018 => self.bghofs[2] = val & 0x1FF,
            0x01A => self.bgvofs[2] = val & 0x1FF,
            0x01C => self.bghofs[3] = val & 0x1FF,
            0x01E => self.bgvofs[3] = val & 0x1FF,
            _ => {}
        }
    }

    /// Reads an I/O register halfword (`offset` in `0x000..0x020`).
    #[must_use]
    pub fn read_io16(&self, offset: u32) -> u16 {
        match offset {
            0x000 => self.dispcnt,
            0x004 => self.read_dispstat(),
            0x006 => self.vcount,
            0x008 => self.bgcnt[0],
            0x00A => self.bgcnt[1],
            0x00C => self.bgcnt[2],
            0x00E => self.bgcnt[3],
            _ => 0,
        }
    }

    /// Serializes PPU state including RAM and framebuffer.
    pub fn write_state(&self, w: &mut StateWriter) {
        w.push_u16(self.dispcnt);
        w.push_u16(self.dispstat);
        w.push_u16(self.vcount);
        for &v in &self.bgcnt {
            w.push_u16(v);
        }
        for &v in &self.bghofs {
            w.push_u16(v);
        }
        for &v in &self.bgvofs {
            w.push_u16(v);
        }
        w.push_u32(self.line_cycle);
        w.push_bytes(&self.pram);
        w.push_bytes(&self.vram);
        w.push_bytes(&self.oam);
        w.push_bytes(&self.framebuffer);
    }

    /// Restores PPU state from `r`.
    pub fn read_state(&mut self, r: &mut StateReader<'_>) -> Result<(), PlatformError> {
        let dispcnt = r.read_u16()?;
        let dispstat = r.read_u16()? & 0xFF38;
        let vcount = r.read_u16()?;
        if vcount >= TOTAL_LINES {
            return Err(PlatformError::InvalidSnapshot("invalid PPU vcount"));
        }
        let mut bgcnt = [0u16; 4];
        for slot in &mut bgcnt {
            *slot = r.read_u16()?;
        }
        let mut bghofs = [0u16; 4];
        for slot in &mut bghofs {
            *slot = r.read_u16()? & 0x1FF;
        }
        let mut bgvofs = [0u16; 4];
        for slot in &mut bgvofs {
            *slot = r.read_u16()? & 0x1FF;
        }
        let line_cycle = r.read_u32()?;
        if line_cycle >= CYCLES_PER_LINE {
            return Err(PlatformError::InvalidSnapshot("invalid PPU line_cycle"));
        }
        let mut pram = [0u8; PRAM_SIZE];
        r.read_into(&mut pram)?;
        let mut vram = vec![0u8; VRAM_SIZE];
        r.read_into(&mut vram)?;
        let mut oam = [0u8; OAM_SIZE];
        r.read_into(&mut oam)?;
        let mut framebuffer = vec![0u8; FRAMEBUFFER_SIZE];
        r.read_into(&mut framebuffer)?;

        self.dispcnt = dispcnt;
        self.dispstat = dispstat;
        self.vcount = vcount;
        self.bgcnt = bgcnt;
        self.bghofs = bghofs;
        self.bgvofs = bgvofs;
        self.line_cycle = line_cycle;
        self.pram = pram;
        self.vram = vram;
        self.oam = oam;
        self.framebuffer = framebuffer;
        Ok(())
    }

    fn render_scanline(&mut self, y: usize) {
        let row_start = y * SCREEN_WIDTH * 4;
        if (self.dispcnt & (1 << 7)) != 0 {
            self.framebuffer[row_start..row_start + SCREEN_WIDTH * 4].fill(0xFF);
            return;
        }

        let backdrop = self.bg_color(0);
        let mut line_color = [backdrop; SCREEN_WIDTH];
        let mut line_prio = [4u8; SCREEN_WIDTH];

        let mode = self.dispcnt & 0x7;
        match mode {
            0 => {
                // Render BG3 down to BG0 so lower BG index wins priority ties with `<=`.
                for bg in (0..4usize).rev() {
                    if (self.dispcnt & (1 << (8 + bg))) != 0 {
                        self.render_text_bg(bg, y, &mut line_color, &mut line_prio);
                    }
                }
            }
            3 => {
                if (self.dispcnt & (1 << 10)) != 0 {
                    let prio = (self.bgcnt[2] & 3) as u8;
                    let base = y * SCREEN_WIDTH * 2;
                    for x in 0..SCREEN_WIDTH {
                        let off = base + x * 2;
                        let c = u16::from_le_bytes([self.vram[off], self.vram[off + 1]]);
                        line_color[x] = bgr555_to_rgba(c);
                        line_prio[x] = prio;
                    }
                }
            }
            4 => {
                if (self.dispcnt & (1 << 10)) != 0 {
                    let prio = (self.bgcnt[2] & 3) as u8;
                    let frame_base = if (self.dispcnt & (1 << 4)) != 0 {
                        0xA000usize
                    } else {
                        0
                    };
                    let row = frame_base + y * SCREEN_WIDTH;
                    for x in 0..SCREEN_WIDTH {
                        let idx = usize::from(self.vram[row + x]);
                        if idx != 0 {
                            line_color[x] = self.bg_color(idx);
                            line_prio[x] = prio;
                        }
                    }
                }
            }
            5 if (self.dispcnt & (1 << 10)) != 0 && y < 128 => {
                let prio = (self.bgcnt[2] & 3) as u8;
                let frame_base = if (self.dispcnt & (1 << 4)) != 0 {
                    0xA000usize
                } else {
                    0
                };
                let row = frame_base + y * 160 * 2;
                for x in 0..160usize {
                    let off = row + x * 2;
                    let c = u16::from_le_bytes([self.vram[off], self.vram[off + 1]]);
                    line_color[x] = bgr555_to_rgba(c);
                    line_prio[x] = prio;
                }
            }
            _ => {}
        }

        if (self.dispcnt & (1 << 12)) != 0 {
            self.render_objs(y, mode, &mut line_color, &line_prio);
        }

        for (x, pixel) in line_color.iter().enumerate() {
            let dst = row_start + x * 4;
            self.framebuffer[dst..dst + 4].copy_from_slice(pixel);
        }
    }

    fn render_text_bg(
        &self,
        bg: usize,
        y: usize,
        line_color: &mut [[u8; 4]; SCREEN_WIDTH],
        line_prio: &mut [u8; SCREEN_WIDTH],
    ) {
        let cnt = self.bgcnt[bg];
        let prio = (cnt & 3) as u8;
        let char_base = usize::from((cnt >> 2) & 3) * 0x4000;
        let bpp8 = (cnt & (1 << 7)) != 0;
        let screen_base = usize::from((cnt >> 8) & 0x1F) * 0x0800;
        let dims = bg_text_dims((cnt >> 14) & 3);
        let hofs = usize::from(self.bghofs[bg]);
        let vofs = usize::from(self.bgvofs[bg]);

        let sy = (y + vofs) & (dims.height - 1);
        let ty = (sy >> 3) & 31;
        let py_base = sy & 7;
        let sb_y = (sy >> 8) * (if dims.width == 512 { 2 } else { 1 });

        for x in 0..SCREEN_WIDTH {
            if prio > line_prio[x] {
                continue;
            }
            let sx = (x + hofs) & (dims.width - 1);
            let tx = (sx >> 3) & 31;
            let px_base = sx & 7;
            let sb_x = sx >> 8;
            let entry_off = (screen_base + (sb_x + sb_y) * 0x0800 + (ty * 32 + tx) * 2) & 0xFFFF;
            let entry = u16::from_le_bytes([self.vram[entry_off], self.vram[entry_off + 1]]);
            let tile_id = usize::from(entry & 0x3FF);
            let hflip = (entry & (1 << 10)) != 0;
            let vflip = (entry & (1 << 11)) != 0;
            let pal = usize::from((entry >> 12) & 0xF);

            let px = if hflip { 7 - px_base } else { px_base };
            let py = if vflip { 7 - py_base } else { py_base };

            let color_idx = if bpp8 {
                let addr = char_base + tile_id * 64 + py * 8 + px;
                if addr >= 0x10000 {
                    continue;
                }
                usize::from(self.vram[addr])
            } else {
                let addr = char_base + tile_id * 32 + py * 4 + (px >> 1);
                if addr >= 0x10000 {
                    continue;
                }
                let byte = self.vram[addr];
                let nibble = usize::from(if (px & 1) != 0 { byte >> 4 } else { byte & 0xF });
                if nibble == 0 { 0 } else { pal * 16 + nibble }
            };

            if color_idx != 0 {
                line_color[x] = self.bg_color(color_idx);
                line_prio[x] = prio;
            }
        }
    }

    fn render_objs(
        &self,
        y: usize,
        mode: u16,
        line_color: &mut [[u8; 4]; SCREEN_WIDTH],
        bg_prio: &[u8; SCREEN_WIDTH],
    ) {
        let mut obj_color = [[0u8; 4]; SCREEN_WIDTH];
        let mut obj_prio = [4u8; SCREEN_WIDTH];
        let mut obj_present = [false; SCREEN_WIDTH];
        let one_dim = (self.dispcnt & (1 << 6)) != 0;
        let min_tile = if mode >= 3 { 512usize } else { 0usize };

        for idx in 0..128usize {
            let base = idx * 8;
            let attr0 = u16::from_le_bytes([self.oam[base], self.oam[base + 1]]);
            let obj_mode = (attr0 >> 8) & 3;
            if obj_mode == 2 {
                continue;
            }
            let gfx_mode = (attr0 >> 10) & 3;
            if gfx_mode == 2 {
                continue;
            }
            let attr1 = u16::from_le_bytes([self.oam[base + 2], self.oam[base + 3]]);
            let attr2 = u16::from_le_bytes([self.oam[base + 4], self.oam[base + 5]]);

            let shape = (attr0 >> 14) & 3;
            let size = (attr1 >> 14) & 3;
            let Some(dims) = obj_dims(shape, size) else {
                continue;
            };

            let y_pos = usize::from(attr0 & 0xFF);
            let dy = y.wrapping_sub(y_pos) & 0xFF;
            if dy >= dims.height {
                continue;
            }

            let raw_x = i32::from(attr1 & 0x1FF);
            let x_pos = if raw_x >= 256 { raw_x - 512 } else { raw_x };
            let bpp8 = (attr0 & (1 << 13)) != 0;
            let affine = (obj_mode & 1) != 0;
            let hflip = !affine && (attr1 & (1 << 12)) != 0;
            let vflip = !affine && (attr1 & (1 << 13)) != 0;
            let base_tile = usize::from(attr2 & 0x3FF);
            let prio = ((attr2 >> 10) & 3) as u8;
            let pal = usize::from((attr2 >> 12) & 0xF);
            let tiles_per_row = dims.width >> 3;

            let sy = if vflip { dims.height - 1 - dy } else { dy };
            let ty = sy >> 3;
            let py = sy & 7;

            for dx in 0..dims.width {
                let screen_x = x_pos + dx as i32;
                if !(0..SCREEN_WIDTH as i32).contains(&screen_x) {
                    continue;
                }
                let sx_idx = screen_x as usize;
                let sx = if hflip { dims.width - 1 - dx } else { dx };
                let tx = sx >> 3;
                let px = sx & 7;

                let tile = if one_dim {
                    if bpp8 {
                        (base_tile & !1) + (ty * tiles_per_row + tx) * 2
                    } else {
                        base_tile + ty * tiles_per_row + tx
                    }
                } else if bpp8 {
                    (base_tile & !1) + ty * 32 + tx * 2
                } else {
                    base_tile + ty * 32 + tx
                };
                if tile < min_tile {
                    continue;
                }

                let color_idx = if bpp8 {
                    let off = (tile * 32 + py * 8 + px) & 0x7FFF;
                    usize::from(self.vram[0x10000 + off])
                } else {
                    let off = (tile * 32 + py * 4 + (px >> 1)) & 0x7FFF;
                    let byte = self.vram[0x10000 + off];
                    let nibble = usize::from(if (px & 1) != 0 { byte >> 4 } else { byte & 0xF });
                    if nibble == 0 { 0 } else { pal * 16 + nibble }
                };

                if color_idx != 0 && !obj_present[sx_idx] {
                    obj_present[sx_idx] = true;
                    obj_color[sx_idx] = self.obj_color(color_idx);
                    obj_prio[sx_idx] = prio;
                }
            }
        }

        for x in 0..SCREEN_WIDTH {
            if obj_present[x] && obj_prio[x] <= bg_prio[x] {
                line_color[x] = obj_color[x];
            }
        }
    }

    fn bg_color(&self, idx: usize) -> [u8; 4] {
        let off = (idx & 0xFF) * 2;
        let c = u16::from_le_bytes([self.pram[off], self.pram[off + 1]]);
        bgr555_to_rgba(c)
    }

    fn obj_color(&self, idx: usize) -> [u8; 4] {
        let off = 0x200 + (idx & 0xFF) * 2;
        let c = u16::from_le_bytes([self.pram[off], self.pram[off + 1]]);
        bgr555_to_rgba(c)
    }
}

const fn vram_offset(addr: u32) -> usize {
    let masked = (addr as usize) & 0x1FFFF;
    if masked >= VRAM_SIZE {
        masked - 0x8000
    } else {
        masked
    }
}

const fn bg_text_dims(size: u16) -> BgDims {
    match size & 3 {
        0 => BgDims {
            width: 256,
            height: 256,
        },
        1 => BgDims {
            width: 512,
            height: 256,
        },
        2 => BgDims {
            width: 256,
            height: 512,
        },
        _ => BgDims {
            width: 512,
            height: 512,
        },
    }
}

const fn obj_dims(shape: u16, size: u16) -> Option<ObjDims> {
    match shape & 3 {
        0 => match size & 3 {
            0 => Some(ObjDims {
                width: 8,
                height: 8,
            }),
            1 => Some(ObjDims {
                width: 16,
                height: 16,
            }),
            2 => Some(ObjDims {
                width: 32,
                height: 32,
            }),
            _ => Some(ObjDims {
                width: 64,
                height: 64,
            }),
        },
        1 => match size & 3 {
            0 => Some(ObjDims {
                width: 16,
                height: 8,
            }),
            1 => Some(ObjDims {
                width: 32,
                height: 8,
            }),
            2 => Some(ObjDims {
                width: 32,
                height: 16,
            }),
            _ => Some(ObjDims {
                width: 64,
                height: 32,
            }),
        },
        2 => match size & 3 {
            0 => Some(ObjDims {
                width: 8,
                height: 16,
            }),
            1 => Some(ObjDims {
                width: 8,
                height: 32,
            }),
            2 => Some(ObjDims {
                width: 16,
                height: 32,
            }),
            _ => Some(ObjDims {
                width: 32,
                height: 64,
            }),
        },
        _ => None,
    }
}

/// Converts a 15-bit GBA BGR555 color to packed opaque RGBA8888.
#[must_use]
pub const fn bgr555_to_rgba(color: u16) -> [u8; 4] {
    let r = (color & 0x1F) as u8;
    let g = ((color >> 5) & 0x1F) as u8;
    let b = ((color >> 10) & 0x1F) as u8;
    [
        (r << 3) | (r >> 2),
        (g << 3) | (g >> 2),
        (b << 3) | (b >> 2),
        0xFF,
    ]
}
