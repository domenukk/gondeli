// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room Atari 5200 support chips: ANTIC, GTIA, and POKEY.
//!
//! - [`GtiaState`]: color registers (`COLBK`, `COLPF0..3`, `COLPM0..3`), player/missile
//!   graphics registers, `PRIOR`, `CONSOL`, `TRIG0..3`, and NTSC palette lookup via
//!   [`crate::atari_shared::tia_ntsc_rgb`].
//! - [`AnticState`]: display-list execution (`DLISTL/H`, `DMACTL`, `VCOUNT`, `WSYNC`,
//!   `NMIEN`/`NMIST` DLI + VBI, `CHBASE`, `PMBASE`), rendering core text and bitmap
//!   modes (`2`, `4`, `5`, `6`, `7`, `8..=F`) into a `320x192` RGBA8888 framebuffer.
//! - [`PokeyState`]: 4-channel audio (`AUDF1..4`, `AUDC1..4`, `AUDCTL`, `STIMER`),
//!   17-bit deterministic `RANDOM` LFSR, timer/key IRQs (`IRQEN`/`IRQST`), analog
//!   potentiometers (`POT0..7`), keypad (`KBCODE`), and `SKCTL`/`SKSTAT`, downsampled
//!   to 48 kHz mono `i16` PCM.

use alloc::vec;
use alloc::vec::Vec;
use gndli_plat_sdk::{ButtonMask, MAX_GDAU_SAMPLES, PlatformError};

use crate::atari_shared::tia_ntsc_rgb;
use crate::nes_mapper::{take_slice, take_u16, take_u32, take_u64};

/// Visible framebuffer width in pixels.
pub(crate) const SCREEN_W: usize = 320;
/// Visible framebuffer height in pixels.
pub(crate) const SCREEN_H: usize = 192;
/// Total NTSC scanlines per frame.
pub(crate) const TOTAL_LINES: u16 = 262;
/// Nominal CPU cycles per scanline.
pub(crate) const CYCLES_PER_LINE: u16 = 114;
/// Nominal MOS 6502C CPU clock rate in Hz.
pub(crate) const CPU_CLOCK_HZ: u64 = 1_789_773;
/// Nominal mono PCM output sample rate in Hz.
pub(crate) const AUDIO_HZ: u64 = 48_000;

const DL_START_LINE: u16 = 8;
const VISIBLE_START_LINE: u16 = 32;
const VISIBLE_END_LINE: u16 = VISIBLE_START_LINE + SCREEN_H as u16;
const VBI_LINE: u16 = 248;

const POT_MIN: u8 = 0x08;
const POT_CENTER: u8 = 0x72;
const POT_MAX: u8 = 0xE4;

/// GTIA video/color/trigger register block (`$C000..=$C0FF`, mirrored on `addr & 0x1F`).
#[derive(Debug, Clone)]
pub(crate) struct GtiaState {
    pub(crate) hposp: [u8; 4],
    pub(crate) hposm: [u8; 4],
    pub(crate) sizep: [u8; 4],
    pub(crate) sizem: u8,
    pub(crate) grafp: [u8; 4],
    pub(crate) grafm: u8,
    pub(crate) colpm: [u8; 4],
    pub(crate) colpf: [u8; 4],
    pub(crate) colbk: u8,
    pub(crate) prior: u8,
    pub(crate) vdelay: u8,
    pub(crate) gractl: u8,
    pub(crate) consol: u8,
    trig_latch: u8,
}

impl GtiaState {
    pub(crate) fn new() -> Self {
        Self {
            hposp: [0; 4],
            hposm: [0; 4],
            sizep: [0; 4],
            sizem: 0,
            grafp: [0; 4],
            grafm: 0,
            colpm: [0; 4],
            colpf: [0; 4],
            colbk: 0,
            prior: 0,
            vdelay: 0,
            gractl: 0,
            consol: 0,
            trig_latch: 1,
        }
    }

    pub(crate) fn reset(&mut self) {
        *self = Self::new();
    }

    pub(crate) fn read(&mut self, reg: u8, buttons: ButtonMask) -> u8 {
        match reg & 0x1F {
            0x00..=0x0F => 0,
            0x10 => {
                let live = u8::from(!buttons.contains(ButtonMask::A));
                if (self.gractl & 0x04) != 0 {
                    if live == 0 {
                        self.trig_latch = 0;
                    }
                    self.trig_latch
                } else {
                    self.trig_latch = 1;
                    live
                }
            }
            0x11..=0x13 => 1,
            0x14 => 0x0F, // NTSC
            _ => 0x0F,
        }
    }

    pub(crate) fn write(&mut self, reg: u8, val: u8) {
        let r = reg & 0x1F;
        match r {
            0x00..=0x03 => self.hposp[usize::from(r)] = val,
            0x04..=0x07 => self.hposm[usize::from(r - 0x04)] = val,
            0x08..=0x0B => self.sizep[usize::from(r - 0x08)] = val & 0x03,
            0x0C => self.sizem = val,
            0x0D..=0x10 => self.grafp[usize::from(r - 0x0D)] = val,
            0x11 => self.grafm = val,
            0x12..=0x15 => self.colpm[usize::from(r - 0x12)] = val,
            0x16..=0x19 => self.colpf[usize::from(r - 0x16)] = val,
            0x1A => self.colbk = val,
            0x1B => self.prior = val,
            0x1C => self.vdelay = val,
            0x1D => {
                if (val & 0x04) == 0 {
                    self.trig_latch = 1;
                }
                self.gractl = val & 0x07;
            }
            0x1E => {} // HITCLR
            0x1F => self.consol = val & 0x07,
            _ => {}
        }
    }

    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.hposp);
        out.extend_from_slice(&self.hposm);
        out.extend_from_slice(&self.sizep);
        out.push(self.sizem);
        out.extend_from_slice(&self.grafp);
        out.push(self.grafm);
        out.extend_from_slice(&self.colpm);
        out.extend_from_slice(&self.colpf);
        out.extend_from_slice(&[
            self.colbk,
            self.prior,
            self.vdelay,
            self.gractl,
            self.consol,
            self.trig_latch,
        ]);
    }

    pub(crate) fn decode(&mut self, data: &[u8], pos: &mut usize) -> Result<(), PlatformError> {
        let s = take_slice(data, pos, 32)?;
        self.hposp.copy_from_slice(&s[0..4]);
        self.hposm.copy_from_slice(&s[4..8]);
        self.sizep.copy_from_slice(&s[8..12]);
        self.sizem = s[12];
        self.grafp.copy_from_slice(&s[13..17]);
        self.grafm = s[17];
        self.colpm.copy_from_slice(&s[18..22]);
        self.colpf.copy_from_slice(&s[22..26]);
        self.colbk = s[26];
        self.prior = s[27];
        self.vdelay = s[28];
        self.gractl = s[29] & 0x07;
        self.consol = s[30] & 0x07;
        self.trig_latch = u8::from(s[31] != 0);
        Ok(())
    }
}

/// ANTIC display-list DMA controller (`$D400..=$D4FF`, mirrored on `addr & 0x0F`).
#[derive(Debug, Clone)]
pub(crate) struct AnticState {
    dmactl: u8,
    chactl: u8,
    dlist_ptr: u16,
    hscrol: u8,
    vscrol: u8,
    pmbase: u8,
    chbase: u8,
    pub(crate) wsync_halt: bool,
    nmien: u8,
    nmist: u8,
    scanline: u16,
    line_cycle: u16,
    ir: u8,
    mode_row: u8,
    mode_height: u8,
    mem_scan: u16,
    wait_vbl: bool,
    pub(crate) framebuffer: Vec<u8>,
}

impl AnticState {
    pub(crate) fn new() -> Self {
        let mut fb = vec![0u8; SCREEN_W * SCREEN_H * 4];
        for px in fb.as_chunks_mut::<4>().0 {
            px[3] = 0xFF;
        }
        Self {
            dmactl: 0,
            chactl: 0,
            dlist_ptr: 0,
            hscrol: 0,
            vscrol: 0,
            pmbase: 0,
            chbase: 0,
            wsync_halt: false,
            nmien: 0,
            nmist: 0x1F,
            scanline: 0,
            line_cycle: 0,
            ir: 0,
            mode_row: 0,
            mode_height: 0,
            mem_scan: 0,
            wait_vbl: false,
            framebuffer: fb,
        }
    }

    pub(crate) fn reset(&mut self) {
        *self = Self::new();
    }

    pub(crate) fn read(&self, reg: u8) -> u8 {
        match reg & 0x0F {
            0x0B => (self.scanline / 2) as u8,
            0x0C | 0x0D => 0,
            0x0F => (self.nmist & 0xE0) | 0x1F,
            _ => 0xFF,
        }
    }

    pub(crate) fn write(&mut self, reg: u8, val: u8) {
        match reg & 0x0F {
            0x00 => self.dmactl = val & 0x3F,
            0x01 => self.chactl = val & 0x07,
            0x02 => self.dlist_ptr = (self.dlist_ptr & 0xFF00) | u16::from(val),
            0x03 => self.dlist_ptr = (self.dlist_ptr & 0x00FF) | (u16::from(val) << 8),
            0x04 => self.hscrol = val & 0x0F,
            0x05 => self.vscrol = val & 0x0F,
            0x07 => self.pmbase = val,
            0x09 => self.chbase = val,
            0x0A => self.wsync_halt = true,
            0x0E => self.nmien = val & 0xE0,
            0x0F => self.nmist = 0x1F,
            _ => {}
        }
    }

    fn mode_scanlines(ir: u8) -> u8 {
        match ir & 0x0F {
            0x00 => ((ir >> 4) & 0x07) + 1,
            0x01 => 1,
            0x02 | 0x04 | 0x06 | 0x08 => 8,
            0x03 => 10,
            0x05 | 0x07 => 16,
            0x09 | 0x0A => 4,
            0x0B | 0x0D => 2,
            0x0C | 0x0E | 0x0F => 1,
            _ => 1,
        }
    }

    fn advance_dlist_ptr(addr: u16) -> u16 {
        // ANTIC display list wraps within its 1 KiB boundary on sequential fetch.
        (addr & 0xFC00) | (addr.wrapping_add(1) & 0x03FF)
    }

    fn advance_mem_scan(addr: u16) -> u16 {
        // ANTIC memory scan counter wraps within its 4 KiB boundary.
        (addr & 0xF000) | (addr.wrapping_add(1) & 0x0FFF)
    }

    fn fetch_dlist_insn<F: Fn(u16) -> u8>(&mut self, read: &F) {
        if self.wait_vbl || (self.dmactl & 0x20) == 0 {
            self.ir = 0;
            self.mode_height = 1;
            self.mode_row = 0;
            return;
        }
        // Bound JMP chains per scanline to avoid infinite loops on malformed lists.
        for _ in 0..8 {
            let ir = read(self.dlist_ptr);
            self.dlist_ptr = Self::advance_dlist_ptr(self.dlist_ptr);
            let mode = ir & 0x0F;
            if mode == 0x01 {
                let lo = read(self.dlist_ptr);
                self.dlist_ptr = Self::advance_dlist_ptr(self.dlist_ptr);
                let hi = read(self.dlist_ptr);
                self.dlist_ptr = u16::from_le_bytes([lo, hi]);
                if (ir & 0x40) != 0 {
                    // JVB: jump and wait for vertical blank.
                    self.wait_vbl = true;
                    self.ir = 0;
                    self.mode_height = 1;
                    self.mode_row = 0;
                    return;
                }
                continue;
            }
            if mode >= 0x02 && (ir & 0x40) != 0 {
                let lo = read(self.dlist_ptr);
                self.dlist_ptr = Self::advance_dlist_ptr(self.dlist_ptr);
                let hi = read(self.dlist_ptr);
                self.dlist_ptr = Self::advance_dlist_ptr(self.dlist_ptr);
                self.mem_scan = u16::from_le_bytes([lo, hi]);
            }
            self.ir = ir;
            self.mode_height = Self::mode_scanlines(ir);
            self.mode_row = 0;
            return;
        }
        self.ir = 0;
        self.mode_height = 1;
        self.mode_row = 0;
    }

    fn bytes_per_line(mode: u8, width_sel: u8) -> usize {
        let cols_40: usize = match width_sel {
            1 => 32,
            2 => 40,
            3 => 48,
            _ => 0,
        };
        match mode {
            0x02..=0x05 | 0x0E | 0x0F => cols_40,
            0x06 | 0x07 | 0x0A..=0x0D => cols_40 / 2,
            0x08 | 0x09 => cols_40 / 4,
            _ => 0,
        }
    }

    fn put_px(&mut self, y: usize, x: usize, color: u8) {
        if x < SCREEN_W {
            let rgb = tia_ntsc_rgb(color);
            let dst = (y * SCREEN_W + x) * 4;
            self.framebuffer[dst] = rgb[0];
            self.framebuffer[dst + 1] = rgb[1];
            self.framebuffer[dst + 2] = rgb[2];
            self.framebuffer[dst + 3] = 0xFF;
        }
    }

    fn put_span(&mut self, y: usize, x: usize, count: usize, color: u8) {
        for dx in 0..count {
            self.put_px(y, x + dx, color);
        }
    }

    fn render_line<F: Fn(u16) -> u8>(&mut self, y: usize, gtia: &mut GtiaState, read: &F) {
        let bg = tia_ntsc_rgb(gtia.colbk);
        let row_base = y * SCREEN_W * 4;
        for x in 0..SCREEN_W {
            let dst = row_base + x * 4;
            self.framebuffer[dst] = bg[0];
            self.framebuffer[dst + 1] = bg[1];
            self.framebuffer[dst + 2] = bg[2];
            self.framebuffer[dst + 3] = 0xFF;
        }

        let width_sel = self.dmactl & 0x03;
        let mode = self.ir & 0x0F;
        if width_sel != 0 && (self.dmactl & 0x20) != 0 && mode >= 0x02 {
            let nbytes = Self::bytes_per_line(mode, width_sel);
            let x_origin: isize = match width_sel {
                1 => 32,
                3 => -32,
                _ => 0,
            };
            let mut ptr = self.mem_scan;
            for col in 0..nbytes {
                let data = read(ptr);
                ptr = Self::advance_mem_scan(ptr);
                let bx = x_origin
                    + (col as isize)
                        * match mode {
                            0x02..=0x05 | 0x0E | 0x0F => 8,
                            0x06 | 0x07 | 0x0A | 0x0B | 0x0D => 16,
                            0x0C => 16,
                            0x08 | 0x09 => 32,
                            _ => 8,
                        };
                self.draw_mode_byte(y, bx, mode, data, gtia, read);
            }
        }

        self.render_pm(y, gtia, read);
    }

    fn draw_mode_byte<F: Fn(u16) -> u8>(
        &mut self,
        y: usize,
        bx: isize,
        mode: u8,
        data: u8,
        gtia: &GtiaState,
        read: &F,
    ) {
        let chactl = self.chactl;
        let chbase = self.chbase;
        let mode_row = self.mode_row;
        let mut draw_at = |offset: isize, span: usize, color: u8| {
            let sx = bx + offset;
            if sx >= 0 {
                self.put_span(y, sx as usize, span, color);
            }
        };
        let pf4 = |idx: u8| -> u8 {
            match idx & 0x03 {
                1 => gtia.colpf[0],
                2 => gtia.colpf[1],
                3 => gtia.colpf[2],
                _ => gtia.colbk,
            }
        };
        match mode {
            0x02 | 0x03 => {
                let inv = (data & 0x80) != 0 && (chactl & 0x02) != 0;
                let ch = u16::from(data & 0x7F);
                let row = if (chactl & 0x04) != 0 {
                    7u8.saturating_sub(mode_row)
                } else {
                    mode_row & 0x07
                };
                let base = u16::from(chbase & 0xFC) << 8;
                let glyph = if mode == 0x03 && mode_row >= 8 {
                    0
                } else {
                    read(base.wrapping_add(ch * 8 + u16::from(row)))
                };
                let bits = if inv { !glyph } else { glyph };
                let hi_col = (gtia.colpf[2] & 0xF0) | (gtia.colpf[1] & 0x0F);
                for bit in 0..8usize {
                    let c = if ((bits >> (7 - bit)) & 1) != 0 {
                        hi_col
                    } else {
                        gtia.colpf[2]
                    };
                    draw_at(bit as isize, 1, c);
                }
            }
            0x04 | 0x05 => {
                let alt = (data & 0x80) != 0;
                let ch = u16::from(data & 0x7F);
                let row = if mode == 0x05 {
                    mode_row >> 1
                } else {
                    mode_row
                } & 0x07;
                let base = u16::from(chbase & 0xFC) << 8;
                let glyph = read(base.wrapping_add(ch * 8 + u16::from(row)));
                for p in 0..4usize {
                    let idx = (glyph >> (6 - p * 2)) & 0x03;
                    let c = if idx == 3 && alt {
                        gtia.colpf[3]
                    } else {
                        pf4(idx)
                    };
                    draw_at((p * 2) as isize, 2, c);
                }
            }
            0x06 | 0x07 => {
                let fg = gtia.colpf[usize::from((data >> 6) & 0x03)];
                let ch = u16::from(data & 0x3F);
                let row = if mode == 0x07 {
                    mode_row >> 1
                } else {
                    mode_row
                } & 0x07;
                let base = u16::from(chbase & 0xFE) << 8;
                let glyph = read(base.wrapping_add(ch * 8 + u16::from(row)));
                for bit in 0..8usize {
                    if ((glyph >> (7 - bit)) & 1) != 0 {
                        draw_at((bit * 2) as isize, 2, fg);
                    }
                }
            }
            0x08 | 0x0A | 0x0D | 0x0E => {
                let span = match mode {
                    0x08 => 8,
                    0x0A => 4,
                    _ => 2,
                };
                for p in 0..4usize {
                    let idx = (data >> (6 - p * 2)) & 0x03;
                    if idx != 0 {
                        draw_at((p * span) as isize, span, pf4(idx));
                    }
                }
            }
            0x09 | 0x0B | 0x0C => {
                let span = if mode == 0x09 { 4 } else { 2 };
                for bit in 0..8usize {
                    if ((data >> (7 - bit)) & 1) != 0 {
                        draw_at((bit * span) as isize, span, gtia.colpf[0]);
                    }
                }
            }
            0x0F => {
                let hi_col = (gtia.colpf[2] & 0xF0) | (gtia.colpf[1] & 0x0F);
                for bit in 0..8usize {
                    let c = if ((data >> (7 - bit)) & 1) != 0 {
                        hi_col
                    } else {
                        gtia.colpf[2]
                    };
                    draw_at(bit as isize, 1, c);
                }
            }
            _ => {}
        }
    }

    fn render_pm<F: Fn(u16) -> u8>(&mut self, y: usize, gtia: &mut GtiaState, read: &F) {
        let one_line = (self.dmactl & 0x10) != 0;
        let pm_row = if one_line {
            self.scanline & 0xFF
        } else {
            (self.scanline >> 1) & 0x7F
        };
        if (self.dmactl & 0x08) != 0 && (gtia.gractl & 0x02) != 0 {
            let base = if one_line {
                u16::from(self.pmbase & 0xF8) << 8
            } else {
                u16::from(self.pmbase & 0xFC) << 8
            };
            let stride: u16 = if one_line { 0x100 } else { 0x80 };
            let first: u16 = if one_line { 0x400 } else { 0x200 };
            for (p, slot) in gtia.grafp.iter_mut().enumerate() {
                *slot = read(base.wrapping_add(first + (p as u16) * stride + pm_row));
            }
        }
        if (self.dmactl & 0x04) != 0 && (gtia.gractl & 0x01) != 0 {
            let base = if one_line {
                u16::from(self.pmbase & 0xF8) << 8
            } else {
                u16::from(self.pmbase & 0xFC) << 8
            };
            let m_off: u16 = if one_line { 0x300 } else { 0x180 };
            gtia.grafm = read(base.wrapping_add(m_off + pm_row));
        }
        // Color clock 0x30 aligns to the left edge of the 320-pixel normal playfield.
        for p in (0..4usize).rev() {
            let hpos = gtia.hposp[p];
            let bits = gtia.grafp[p];
            if hpos < 0x30 || bits == 0 {
                continue;
            }
            let scale: usize = match gtia.sizep[p] & 0x03 {
                1 => 4,
                3 => 8,
                _ => 2,
            };
            let start_x = usize::from(hpos - 0x30) * 2;
            for bit in 0..8usize {
                if ((bits >> (7 - bit)) & 1) != 0 {
                    self.put_span(y, start_x + bit * scale, scale, gtia.colpm[p]);
                }
            }
        }
    }

    pub(crate) fn tick<F: Fn(u16) -> u8>(
        &mut self,
        cycles: u32,
        gtia: &mut GtiaState,
        read: &F,
    ) -> bool {
        let mut trigger_nmi = false;
        for _ in 0..cycles {
            self.line_cycle += 1;
            if self.line_cycle < CYCLES_PER_LINE {
                continue;
            }
            self.line_cycle = 0;
            self.wsync_halt = false;

            if self.scanline == DL_START_LINE {
                self.wait_vbl = false;
                self.mode_row = 0;
                self.mode_height = 0;
            }
            if (DL_START_LINE..VBI_LINE).contains(&self.scanline) {
                if self.mode_row >= self.mode_height {
                    self.fetch_dlist_insn(read);
                }
                if (VISIBLE_START_LINE..VISIBLE_END_LINE).contains(&self.scanline) {
                    let y = (self.scanline - VISIBLE_START_LINE) as usize;
                    self.render_line(y, gtia, read);
                }
                let is_last_row = self.mode_row + 1 >= self.mode_height;
                if is_last_row && (self.ir & 0x80) != 0 && (self.dmactl & 0x20) != 0 {
                    self.nmist = (self.nmist & 0x1F) | 0x80;
                    if (self.nmien & 0x80) != 0 {
                        trigger_nmi = true;
                    }
                }
                self.mode_row = self.mode_row.saturating_add(1);
                if self.mode_row >= self.mode_height {
                    let mode = self.ir & 0x0F;
                    if mode >= 0x02 && (self.dmactl & 0x20) != 0 {
                        let advance = Self::bytes_per_line(mode, self.dmactl & 0x03);
                        for _ in 0..advance {
                            self.mem_scan = Self::advance_mem_scan(self.mem_scan);
                        }
                    }
                }
            } else if self.scanline == VBI_LINE {
                self.nmist = (self.nmist & 0x1F) | 0x40;
                self.wait_vbl = true;
                if (self.nmien & 0x40) != 0 {
                    trigger_nmi = true;
                }
            }

            self.scanline += 1;
            if self.scanline >= TOTAL_LINES {
                self.scanline = 0;
            }
        }
        trigger_nmi
    }

    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&[
            self.dmactl,
            self.chactl,
            self.hscrol,
            self.vscrol,
            self.pmbase,
            self.chbase,
            u8::from(self.wsync_halt),
            self.nmien,
            self.nmist,
            self.ir,
            self.mode_row,
            self.mode_height,
            u8::from(self.wait_vbl),
        ]);
        out.extend_from_slice(&self.dlist_ptr.to_le_bytes());
        out.extend_from_slice(&self.scanline.to_le_bytes());
        out.extend_from_slice(&self.line_cycle.to_le_bytes());
        out.extend_from_slice(&self.mem_scan.to_le_bytes());
        out.extend_from_slice(&self.framebuffer);
    }

    pub(crate) fn decode(&mut self, data: &[u8], pos: &mut usize) -> Result<(), PlatformError> {
        let s = take_slice(data, pos, 13)?;
        self.dmactl = s[0] & 0x3F;
        self.chactl = s[1] & 0x07;
        self.hscrol = s[2] & 0x0F;
        self.vscrol = s[3] & 0x0F;
        self.pmbase = s[4];
        self.chbase = s[5];
        self.wsync_halt = s[6] != 0;
        self.nmien = s[7] & 0xE0;
        self.nmist = (s[8] & 0xE0) | 0x1F;
        self.ir = s[9];
        self.mode_row = s[10];
        self.mode_height = s[11];
        self.wait_vbl = s[12] != 0;
        self.dlist_ptr = take_u16(data, pos)?;
        let scanline = take_u16(data, pos)?;
        let line_cycle = take_u16(data, pos)?;
        if scanline >= TOTAL_LINES || line_cycle >= CYCLES_PER_LINE {
            return Err(PlatformError::InvalidSnapshot(
                "invalid ANTIC beam position",
            ));
        }
        self.scanline = scanline;
        self.line_cycle = line_cycle;
        self.mem_scan = take_u16(data, pos)?;
        self.framebuffer
            .copy_from_slice(take_slice(data, pos, SCREEN_W * SCREEN_H * 4)?);
        Ok(())
    }
}

#[derive(Debug, Clone, Default)]
struct PokeyChannel {
    audf: u8,
    audc: u8,
    counter: u16,
    out_high: bool,
}

impl PokeyChannel {
    fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&[self.audf, self.audc, u8::from(self.out_high)]);
        out.extend_from_slice(&self.counter.to_le_bytes());
    }

    fn decode(&mut self, data: &[u8], pos: &mut usize) -> Result<(), PlatformError> {
        let s = take_slice(data, pos, 3)?;
        self.audf = s[0];
        self.audc = s[1];
        self.out_high = s[2] != 0;
        self.counter = take_u16(data, pos)?;
        Ok(())
    }
}

/// POKEY audio/timer/IRQ/potentiometer/keypad/RNG chip (`$E800..=$E8FF`).
#[derive(Debug, Clone)]
pub(crate) struct PokeyState {
    ch: [PokeyChannel; 4],
    audctl: u8,
    irqen: u8,
    irqst: u8,
    skctl: u8,
    kbcode: u8,
    base_div: u8,
    poly4: u8,
    poly5: u8,
    poly17: u32,
    sample_acc: u64,
    pub(crate) buttons: ButtonMask,
    buf: Vec<i16>,
}

impl PokeyState {
    pub(crate) fn new() -> Self {
        Self {
            ch: [
                PokeyChannel::default(),
                PokeyChannel::default(),
                PokeyChannel::default(),
                PokeyChannel::default(),
            ],
            audctl: 0,
            irqen: 0,
            irqst: 0xFF,
            skctl: 0x03,
            kbcode: 0,
            base_div: 0,
            poly4: 0x0F,
            poly5: 0x1F,
            poly17: 0x0001_FFFF,
            sample_acc: 0,
            buttons: ButtonMask::EMPTY,
            buf: Vec::new(),
        }
    }

    pub(crate) fn reset(&mut self) {
        let buttons = self.buttons;
        *self = Self::new();
        self.buttons = buttons;
    }

    pub(crate) fn set_buttons(&mut self, mask: ButtonMask) {
        let prev_key = Self::keypad_code(self.buttons);
        let next_key = Self::keypad_code(mask);
        if let Some(code) = next_key
            && prev_key != next_key
        {
            self.kbcode = code;
            if (self.irqen & 0x40) != 0 {
                self.irqst &= !0x40;
            }
        }
        if mask.contains(ButtonMask::B)
            && !self.buttons.contains(ButtonMask::B)
            && (self.irqen & 0x80) != 0
        {
            self.irqst &= !0x80;
        }
        self.buttons = mask;
    }

    fn keypad_code(mask: ButtonMask) -> Option<u8> {
        if mask.contains(ButtonMask::START) {
            Some(0x19) // Start
        } else if mask.contains(ButtonMask::SELECT) {
            Some(0x11) // Pause
        } else if mask.contains(ButtonMask::X) {
            Some(0x15) // Reset
        } else if mask.contains(ButtonMask::Y) {
            Some(0x0D) // '#'
        } else {
            None
        }
    }

    pub(crate) const fn irq_pending(&self) -> bool {
        (!self.irqst & self.irqen) != 0
    }

    pub(crate) fn read(&self, reg: u8) -> u8 {
        match reg & 0x0F {
            0x00 => {
                if self.buttons.contains(ButtonMask::LEFT) {
                    POT_MIN
                } else if self.buttons.contains(ButtonMask::RIGHT) {
                    POT_MAX
                } else {
                    POT_CENTER
                }
            }
            0x01 => {
                if self.buttons.contains(ButtonMask::UP) {
                    POT_MIN
                } else if self.buttons.contains(ButtonMask::DOWN) {
                    POT_MAX
                } else {
                    POT_CENTER
                }
            }
            0x02..=0x07 => POT_CENTER,
            0x08 => 0x00, // ALLPOT: scan complete
            0x09 => self.kbcode,
            0x0A => {
                if (self.skctl & 0x03) == 0 {
                    0xFF
                } else {
                    ((self.poly17 >> 9) & 0xFF) as u8
                }
            }
            0x0E => self.irqst,
            0x0F => {
                let mut st = 0xFFu8;
                if Self::keypad_code(self.buttons).is_some() {
                    st &= !0x04;
                }
                if self.buttons.contains(ButtonMask::B) {
                    st &= !0x08;
                }
                st
            }
            _ => 0xFF,
        }
    }

    pub(crate) fn write(&mut self, reg: u8, val: u8) {
        let r = reg & 0x0F;
        match r {
            0x00 | 0x02 | 0x04 | 0x06 => self.ch[usize::from(r >> 1)].audf = val,
            0x01 | 0x03 | 0x05 | 0x07 => self.ch[usize::from(r >> 1)].audc = val,
            0x08 => self.audctl = val,
            0x09 => {
                for ch in &mut self.ch {
                    ch.counter = u16::from(ch.audf) + 1;
                }
            }
            0x0A | 0x0B | 0x0D => {} // SKRES, POTGO, SEROUT
            0x0E => {
                self.irqen = val;
                // Clearing a bit in IRQEN clears (sets high) the corresponding IRQST latch.
                self.irqst |= !val;
            }
            0x0F => self.skctl = val,
            _ => {}
        }
    }

    fn step_polys(&mut self) {
        let b4 = (self.poly4 & 1) ^ ((self.poly4 >> 1) & 1);
        self.poly4 = ((self.poly4 >> 1) | (b4 << 3)) & 0x0F;
        if self.poly4 == 0 {
            self.poly4 = 0x0F;
        }
        let b5 = (self.poly5 & 1) ^ ((self.poly5 >> 2) & 1);
        self.poly5 = ((self.poly5 >> 1) | (b5 << 4)) & 0x1F;
        if self.poly5 == 0 {
            self.poly5 = 0x1F;
        }
        let b17 = (self.poly17 & 1) ^ ((self.poly17 >> 5) & 1);
        self.poly17 = ((self.poly17 >> 1) | (b17 << 16)) & 0x0001_FFFF;
        if self.poly17 == 0 {
            self.poly17 = 0x0001_FFFF;
        }
    }

    fn clock_channel(&mut self, idx: usize) {
        let ch = &mut self.ch[idx];
        if ch.counter <= 1 {
            ch.counter = u16::from(ch.audf) + 1;
            let dist = (ch.audc >> 5) & 0x07;
            let poly4_bit = (self.poly4 & 1) != 0;
            let poly5_bit = (self.poly5 & 1) != 0;
            let poly17_bit = (self.poly17 & 1) != 0;
            match dist {
                0 => {
                    if poly5_bit {
                        ch.out_high = poly17_bit;
                    }
                }
                1 | 3 => {
                    if poly5_bit {
                        ch.out_high = !ch.out_high;
                    }
                }
                2 => {
                    if poly5_bit {
                        ch.out_high = poly4_bit;
                    }
                }
                4 => ch.out_high = poly17_bit,
                6 => ch.out_high = poly4_bit,
                _ => ch.out_high = !ch.out_high,
            }
            let irq_bit: u8 = match idx {
                0 => 0x01,
                1 => 0x02,
                3 => 0x04,
                _ => 0,
            };
            if irq_bit != 0 && (self.irqen & irq_bit) != 0 {
                self.irqst &= !irq_bit;
            }
        } else {
            ch.counter -= 1;
        }
    }

    fn mix_sample(&self) -> i16 {
        let mut sum = 0i32;
        for ch in &self.ch {
            let vol = i32::from(ch.audc & 0x0F);
            if vol == 0 {
                continue;
            }
            if (ch.audc & 0x10) != 0 || ch.out_high {
                sum += vol * 400;
            } else {
                sum -= vol * 400;
            }
        }
        sum.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
    }

    pub(crate) fn tick(&mut self, cycles: u32) {
        let base_period = if (self.audctl & 0x01) != 0 { 114 } else { 28 };
        let ch0_fast = (self.audctl & 0x40) != 0;
        let ch2_fast = (self.audctl & 0x20) != 0;
        for _ in 0..cycles {
            if (self.skctl & 0x03) != 0 {
                self.step_polys();
            }
            if ch0_fast {
                self.clock_channel(0);
            }
            if ch2_fast {
                self.clock_channel(2);
            }
            self.base_div = self.base_div.wrapping_add(1);
            if self.base_div >= base_period {
                self.base_div = 0;
                if !ch0_fast {
                    self.clock_channel(0);
                }
                self.clock_channel(1);
                if !ch2_fast {
                    self.clock_channel(2);
                }
                self.clock_channel(3);
            }
            self.sample_acc += AUDIO_HZ;
            while self.sample_acc >= CPU_CLOCK_HZ {
                self.sample_acc -= CPU_CLOCK_HZ;
                if self.buf.len() < MAX_GDAU_SAMPLES {
                    self.buf.push(self.mix_sample());
                }
            }
        }
    }

    pub(crate) fn drain(&mut self) -> Vec<i16> {
        core::mem::take(&mut self.buf)
    }

    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        for ch in &self.ch {
            ch.encode(out);
        }
        out.extend_from_slice(&[
            self.audctl,
            self.irqen,
            self.irqst,
            self.skctl,
            self.kbcode,
            self.base_div,
            self.poly4,
            self.poly5,
        ]);
        out.extend_from_slice(&self.poly17.to_le_bytes());
        out.extend_from_slice(&self.sample_acc.to_le_bytes());
        out.extend_from_slice(&self.buttons.bits().to_le_bytes());
        out.extend_from_slice(&(self.buf.len() as u32).to_le_bytes());
        for &sample in &self.buf {
            out.extend_from_slice(&sample.to_le_bytes());
        }
    }

    pub(crate) fn decode(&mut self, data: &[u8], pos: &mut usize) -> Result<(), PlatformError> {
        for ch in &mut self.ch {
            ch.decode(data, pos)?;
        }
        let s = take_slice(data, pos, 8)?;
        self.audctl = s[0];
        self.irqen = s[1];
        self.irqst = s[2];
        self.skctl = s[3];
        self.kbcode = s[4];
        self.base_div = s[5];
        self.poly4 = (s[6] & 0x0F).max(1);
        self.poly5 = (s[7] & 0x1F).max(1);
        self.poly17 = (take_u32(data, pos)? & 0x0001_FFFF).max(1);
        let sample_acc = take_u64(data, pos)?;
        if sample_acc >= CPU_CLOCK_HZ {
            return Err(PlatformError::InvalidSnapshot(
                "invalid POKEY sample accumulator",
            ));
        }
        self.sample_acc = sample_acc;
        self.buttons = ButtonMask::from_bits(take_u32(data, pos)?);
        let count = take_u32(data, pos)? as usize;
        if count > MAX_GDAU_SAMPLES {
            return Err(PlatformError::InvalidSnapshot(
                "POKEY buffered sample count exceeds cap",
            ));
        }
        let byte_len = count.checked_mul(2).ok_or(PlatformError::InvalidSnapshot(
            "POKEY sample byte length overflow",
        ))?;
        let raw = take_slice(data, pos, byte_len)?;
        self.buf.clear();
        self.buf.reserve(count);
        for &pair in raw.as_chunks::<2>().0 {
            self.buf.push(i16::from_le_bytes(pair));
        }
        Ok(())
    }
}
