// SPDX-License-Identifier: MIT OR Apache-2.0
//! Shared Atari 2600 / 7800 NTSC TIA palette, TIA 2-channel audio, and 6532 RIOT.

use alloc::vec::Vec;
use gndli_plat_sdk::{ButtonMask, MAX_GDAU_SAMPLES, PlatformError};

use crate::nes_mapper::{take_slice, take_u16, take_u64};

const TIA_AUDIO_RATE: u64 = 31_400;

/// Base RGB chromaticity hues (16 hues, hue 0 is grayscale) for the 128-color NTSC TIA palette.
const HUE_BASE: [[i16; 3]; 16] = [
    [0, 0, 0],
    [48, 36, -64],
    [68, 12, -72],
    [72, -16, -56],
    [64, -40, -16],
    [40, -52, 40],
    [4, -48, 72],
    [-32, -28, 76],
    [-56, 0, 64],
    [-64, 28, 32],
    [-52, 48, -12],
    [-28, 56, -48],
    [8, 52, -68],
    [40, 36, -68],
    [64, 16, -60],
    [68, -8, -48],
];

/// Converts an 8-bit Atari NTSC color register value (`HHHH_LLL_x`) into RGB888.
#[must_use]
pub(crate) const fn tia_ntsc_rgb(color: u8) -> [u8; 3] {
    let hue = ((color >> 4) & 0x0F) as usize;
    let lum = ((color >> 1) & 0x07) as i16;
    let y = lum * 32 + 16;
    if hue == 0 {
        let g = (lum * 36) as u8;
        return [g, g, g];
    }
    let scale = 128 + lum * 12;
    let r = clamp_u8(y + (HUE_BASE[hue][0] * scale) / 160);
    let g = clamp_u8(y + (HUE_BASE[hue][1] * scale) / 160);
    let b = clamp_u8(y + (HUE_BASE[hue][2] * scale) / 160);
    [r, g, b]
}

const fn clamp_u8(v: i16) -> u8 {
    if v < 0 {
        0
    } else if v > 255 {
        255
    } else {
        v as u8
    }
}

#[derive(Debug, Clone)]
struct TiaChannel {
    ctrl: u8,
    freq: u8,
    vol: u8,
    div_counter: u8,
    poly4: u8,
    poly5: u8,
    poly9: u16,
    out_high: bool,
}

impl Default for TiaChannel {
    fn default() -> Self {
        Self {
            ctrl: 0,
            freq: 0,
            vol: 0,
            div_counter: 0,
            poly4: 0x0F,
            poly5: 0x1F,
            poly9: 0x01FF,
            out_high: false,
        }
    }
}

impl TiaChannel {
    fn clock(&mut self) {
        if self.div_counter == 0 {
            self.div_counter = self.freq & 0x1F;
            self.step_poly();
        } else {
            self.div_counter -= 1;
        }
    }

    fn step_poly4(&mut self) -> bool {
        let bit = (self.poly4 & 1) ^ ((self.poly4 >> 1) & 1);
        self.poly4 = ((self.poly4 >> 1) | (bit << 3)) & 0x0F;
        if self.poly4 == 0 {
            self.poly4 = 0x0F;
        }
        (self.poly4 & 1) != 0
    }

    fn step_poly5(&mut self) -> bool {
        let bit = (self.poly5 & 1) ^ ((self.poly5 >> 2) & 1);
        self.poly5 = ((self.poly5 >> 1) | (bit << 4)) & 0x1F;
        if self.poly5 == 0 {
            self.poly5 = 0x1F;
        }
        (self.poly5 & 1) != 0
    }

    fn step_poly9(&mut self) -> bool {
        let bit = (self.poly9 & 1) ^ ((self.poly9 >> 4) & 1);
        self.poly9 = ((self.poly9 >> 1) | (bit << 8)) & 0x01FF;
        if self.poly9 == 0 {
            self.poly9 = 0x01FF;
        }
        (self.poly9 & 1) != 0
    }

    fn step_poly(&mut self) {
        let mode = self.ctrl & 0x0F;
        match mode {
            0x00 | 0x0B => self.out_high = true,
            0x01 => self.out_high = self.step_poly4(),
            0x02 => {
                let _poly = self.step_poly5();
                if (self.poly5 & 0x03) == 0x03 {
                    self.out_high = self.step_poly4();
                }
            }
            0x03 => {
                if self.step_poly5() {
                    self.out_high = self.step_poly4();
                }
            }
            0x04 | 0x05 | 0x0C | 0x0D => self.out_high = !self.out_high,
            0x06 | 0x0A | 0x0E => {
                let _poly = self.step_poly5();
                if (self.poly5 & 0x0F) == 0x01 {
                    self.out_high = !self.out_high;
                }
            }
            0x07 | 0x09 | 0x0F => self.out_high = self.step_poly5(),
            0x08 => self.out_high = self.step_poly9(),
            _ => {}
        }
    }

    const fn sample(&self) -> i16 {
        let v = (self.vol & 0x0F) as i16;
        if self.out_high { v } else { 0 }
    }

    fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&[
            self.ctrl,
            self.freq,
            self.vol,
            self.div_counter,
            self.poly4,
            self.poly5,
            u8::from(self.out_high),
        ]);
        out.extend_from_slice(&self.poly9.to_le_bytes());
    }

    fn decode(&mut self, data: &[u8], pos: &mut usize) -> Result<(), PlatformError> {
        let s = take_slice(data, pos, 7)?;
        self.ctrl = s[0] & 0x0F;
        self.freq = s[1] & 0x1F;
        self.vol = s[2] & 0x0F;
        self.div_counter = s[3];
        self.poly4 = (s[4] & 0x0F).max(1);
        self.poly5 = (s[5] & 0x1F).max(1);
        self.out_high = s[6] != 0;
        self.poly9 = (take_u16(data, pos)? & 0x01FF).max(1);
        Ok(())
    }
}

/// Dual-channel Atari TIA polynomial audio synthesizer with configurable CPU clock & output rate.
#[derive(Debug, Clone)]
pub(crate) struct TiaAudio {
    ch: [TiaChannel; 2],
    cpu_clock_hz: u64,
    output_hz: u64,
    tick_acc: u64,
    sample_acc: u64,
    buf: Vec<i16>,
}

impl TiaAudio {
    pub(crate) fn new(cpu_clock_hz: u64, output_hz: u64) -> Self {
        Self {
            ch: [TiaChannel::default(), TiaChannel::default()],
            cpu_clock_hz,
            output_hz,
            tick_acc: 0,
            sample_acc: 0,
            buf: Vec::new(),
        }
    }

    pub(crate) fn reset(&mut self) {
        self.ch = [TiaChannel::default(), TiaChannel::default()];
        self.tick_acc = 0;
        self.sample_acc = 0;
        self.buf.clear();
    }

    pub(crate) fn set_ctrl(&mut self, idx: usize, val: u8) {
        self.ch[idx & 1].ctrl = val & 0x0F;
    }

    pub(crate) fn set_freq(&mut self, idx: usize, val: u8) {
        self.ch[idx & 1].freq = val & 0x1F;
    }

    pub(crate) fn set_vol(&mut self, idx: usize, val: u8) {
        self.ch[idx & 1].vol = val & 0x0F;
    }

    pub(crate) fn tick_cpu_cycles(&mut self, cycles: u32) {
        for _ in 0..cycles {
            self.tick_acc += TIA_AUDIO_RATE;
            while self.tick_acc >= self.cpu_clock_hz {
                self.tick_acc -= self.cpu_clock_hz;
                self.ch[0].clock();
                self.ch[1].clock();
            }
            self.sample_acc += self.output_hz;
            while self.sample_acc >= self.cpu_clock_hz {
                self.sample_acc -= self.cpu_clock_hz;
                if self.buf.len() < MAX_GDAU_SAMPLES {
                    let sum = self.ch[0].sample() + self.ch[1].sample();
                    self.buf.push(sum.saturating_mul(700));
                }
            }
        }
    }

    pub(crate) fn drain(&mut self) -> Vec<i16> {
        core::mem::take(&mut self.buf)
    }

    pub(crate) fn encode_state(&self, out: &mut Vec<u8>) {
        self.ch[0].encode(out);
        self.ch[1].encode(out);
        out.extend_from_slice(&self.tick_acc.to_le_bytes());
        out.extend_from_slice(&self.sample_acc.to_le_bytes());
    }

    pub(crate) fn decode_state(
        &mut self,
        data: &[u8],
        pos: &mut usize,
    ) -> Result<(), PlatformError> {
        self.ch[0].decode(data, pos)?;
        self.ch[1].decode(data, pos)?;
        let tick_acc = take_u64(data, pos)?;
        let sample_acc = take_u64(data, pos)?;
        if tick_acc >= self.cpu_clock_hz || sample_acc >= self.cpu_clock_hz {
            return Err(PlatformError::InvalidSnapshot(
                "invalid TIA audio accumulator",
            ));
        }
        self.tick_acc = tick_acc;
        self.sample_acc = sample_acc;
        self.buf.clear();
        Ok(())
    }
}

/// MOS 6532 RIOT (128-byte RAM, I/O ports `SWCHA`/`SWCHB`, and programmable interval timer).
#[derive(Debug, Clone)]
pub(crate) struct Riot6532 {
    pub(crate) ram: [u8; 128],
    swacnt: u8,
    swbcnt: u8,
    swcha_out: u8,
    swchb_out: u8,
    timer: u8,
    interval: u16,
    sub_tick: u16,
    underflowed: bool,
    timer_irq_flag: bool,
    timer_irq_enable: bool,
    buttons: ButtonMask,
}

impl Default for Riot6532 {
    fn default() -> Self {
        Self::new()
    }
}

impl Riot6532 {
    pub(crate) fn new() -> Self {
        Self {
            ram: [0u8; 128],
            swacnt: 0,
            swbcnt: 0,
            swcha_out: 0xFF,
            swchb_out: 0xFF,
            timer: 0,
            interval: 1,
            sub_tick: 1,
            underflowed: false,
            timer_irq_flag: false,
            timer_irq_enable: false,
            buttons: ButtonMask::EMPTY,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.ram.fill(0);
        self.swacnt = 0;
        self.swbcnt = 0;
        self.swcha_out = 0xFF;
        self.swchb_out = 0xFF;
        self.timer = 0;
        self.interval = 1;
        self.sub_tick = 1;
        self.underflowed = false;
        self.timer_irq_flag = false;
        self.timer_irq_enable = false;
    }

    pub(crate) fn set_buttons(&mut self, mask: ButtonMask) {
        self.buttons = mask;
    }

    pub(crate) const fn buttons(&self) -> ButtonMask {
        self.buttons
    }

    fn read_swcha(&self) -> u8 {
        let mut input = 0xFFu8;
        if self.buttons.contains(ButtonMask::UP) {
            input &= !(1 << 4);
        }
        if self.buttons.contains(ButtonMask::DOWN) {
            input &= !(1 << 5);
        }
        if self.buttons.contains(ButtonMask::LEFT) {
            input &= !(1 << 6);
        }
        if self.buttons.contains(ButtonMask::RIGHT) {
            input &= !(1 << 7);
        }
        (self.swcha_out & self.swacnt) | (input & !self.swacnt)
    }

    fn read_swchb(&self) -> u8 {
        let mut input = 0x3Fu8; // Color TV, difficulty B, switches released.
        if self.buttons.contains(ButtonMask::START) {
            input &= !(1 << 0); // Game Reset
        }
        if self.buttons.contains(ButtonMask::SELECT) {
            input &= !(1 << 1); // Game Select
        }
        (self.swchb_out & self.swbcnt) | (input & !self.swbcnt)
    }

    pub(crate) fn read_io(&mut self, reg: u16) -> u8 {
        match reg & 0x07 {
            0 => self.read_swcha(),
            1 => self.swacnt,
            2 => self.read_swchb(),
            3 => self.swbcnt,
            4 | 6 => {
                self.timer_irq_flag = false;
                self.timer_irq_enable = (reg & 0x08) != 0;
                self.timer
            }
            _ => {
                let flag = if self.timer_irq_flag { 0x80 } else { 0 };
                self.timer_irq_flag = false;
                flag
            }
        }
    }

    pub(crate) fn write_io(&mut self, reg: u16, val: u8) {
        if (reg & 0x10) != 0 {
            self.timer = val;
            self.interval = match reg & 0x03 {
                0 => 1,
                1 => 8,
                2 => 64,
                _ => 1_024,
            };
            self.sub_tick = self.interval;
            self.underflowed = false;
            self.timer_irq_flag = false;
            self.timer_irq_enable = (reg & 0x08) != 0;
        } else {
            match reg & 0x03 {
                0 => self.swcha_out = val,
                1 => self.swacnt = val,
                2 => self.swchb_out = val,
                _ => self.swbcnt = val,
            }
        }
    }

    pub(crate) fn tick(&mut self, cycles: u32) {
        for _ in 0..cycles {
            if self.underflowed {
                self.timer = self.timer.wrapping_sub(1);
            } else {
                self.sub_tick = self.sub_tick.saturating_sub(1);
                if self.sub_tick == 0 {
                    if self.timer == 0 {
                        self.timer = 0xFF;
                        self.underflowed = true;
                        self.timer_irq_flag = true;
                    } else {
                        self.timer -= 1;
                        self.sub_tick = self.interval;
                    }
                }
            }
        }
    }

    pub(crate) fn encode_state(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.ram);
        out.extend_from_slice(&[
            self.swacnt,
            self.swbcnt,
            self.swcha_out,
            self.swchb_out,
            self.timer,
            u8::from(self.underflowed),
            u8::from(self.timer_irq_flag),
            u8::from(self.timer_irq_enable),
        ]);
        out.extend_from_slice(&self.interval.to_le_bytes());
        out.extend_from_slice(&self.sub_tick.to_le_bytes());
        out.extend_from_slice(&self.buttons.bits().to_le_bytes());
    }

    pub(crate) fn decode_state(
        &mut self,
        data: &[u8],
        pos: &mut usize,
    ) -> Result<(), PlatformError> {
        self.ram.copy_from_slice(take_slice(data, pos, 128)?);
        let s = take_slice(data, pos, 8)?;
        self.swacnt = s[0];
        self.swbcnt = s[1];
        self.swcha_out = s[2];
        self.swchb_out = s[3];
        self.timer = s[4];
        self.underflowed = s[5] != 0;
        self.timer_irq_flag = s[6] != 0;
        self.timer_irq_enable = s[7] != 0;
        self.interval = take_u16(data, pos)?.max(1);
        self.sub_tick = take_u16(data, pos)?;
        let btn = take_slice(data, pos, 4)?;
        self.buttons = ButtonMask::from_bits(u32::from_le_bytes([btn[0], btn[1], btn[2], btn[3]]));
        Ok(())
    }
}
