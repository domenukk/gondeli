// SPDX-License-Identifier: MIT OR Apache-2.0
//! Programmable sound generators: SN76489, AY-3-8910, YM2413 latch stub, and 48 kHz resampler.

use alloc::vec::Vec;
use core::mem::take;
use gndli_plat_sdk::{MAX_GDAU_SAMPLES, PlatformError};

use crate::codec::{SnapReader, push_bool, push_u16, push_u32};

/// Nominal Z80A master clock rate (Hz) shared by all 5 NTSC Z80 platforms.
pub(crate) const CPU_CLOCK_HZ: u32 = 3_579_545;
/// Output mono PCM sample rate (Hz).
pub(crate) const AUDIO_RATE_HZ: u32 = 48_000;

/// SN76489 16-step 2 dB attenuation table (`0` = full, `15` = silent).
const SN_VOLUME: [i16; 16] = [
    4096, 3254, 2584, 2053, 1631, 1295, 1029, 817, 649, 516, 410, 325, 258, 205, 163, 0,
];

/// AY-3-8910 16-step logarithmic amplitude table (`0` = silent, `15` = full).
const AY_VOLUME: [i16; 16] = [
    0, 70, 104, 150, 218, 314, 454, 654, 944, 1360, 1960, 2826, 3410, 3890, 4420, 5000,
];

/// Integer-accumulator downsampler from `3,579,545 Hz` CPU clock to `48,000 Hz` mono `i16` PCM.
#[derive(Debug, Clone)]
pub(crate) struct AudioResampler {
    accum: u32,
    samples: Vec<i16>,
}

impl AudioResampler {
    pub(crate) fn new() -> Self {
        Self {
            accum: 0,
            samples: Vec::with_capacity(1024),
        }
    }

    pub(crate) fn reset(&mut self) {
        self.accum = 0;
        self.samples.clear();
    }

    pub(crate) fn push_cycles(&mut self, cycles: u32, sample: i16) {
        self.accum = self
            .accum
            .saturating_add(cycles.saturating_mul(AUDIO_RATE_HZ));
        while self.accum >= CPU_CLOCK_HZ {
            self.accum -= CPU_CLOCK_HZ;
            if self.samples.len() < MAX_GDAU_SAMPLES {
                self.samples.push(sample);
            }
        }
    }

    pub(crate) fn drain(&mut self) -> Vec<i16> {
        take(&mut self.samples)
    }

    pub(crate) fn encode_into(&self, out: &mut Vec<u8>) {
        push_u32(out, self.accum);
        push_u32(out, self.samples.len() as u32);
        for &s in &self.samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
    }

    pub(crate) fn decode_from(&mut self, r: &mut SnapReader<'_>) -> Result<(), PlatformError> {
        let accum = r.take_u32()?;
        if accum >= CPU_CLOCK_HZ {
            return Err(PlatformError::InvalidSnapshot(
                "invalid PSG audio accumulator",
            ));
        }
        let count = r.take_u32()? as usize;
        if count > MAX_GDAU_SAMPLES {
            return Err(PlatformError::InvalidSnapshot(
                "audio buffer exceeds MAX_GDAU_SAMPLES",
            ));
        }
        let raw = r.take_slice(count * 2)?;
        let mut samples = Vec::with_capacity(count);
        for &pair in raw.as_chunks::<2>().0 {
            samples.push(i16::from_le_bytes(pair));
        }
        self.accum = accum;
        self.samples = samples;
        Ok(())
    }
}

/// Texas Instruments SN76489 PSG (3 square-wave tone channels + 1 LFSR noise channel).
#[derive(Debug, Clone)]
pub(crate) struct Sn76489 {
    tone: [u16; 3],
    vol: [u8; 4],
    counter: [u16; 4],
    polarity: [bool; 4],
    noise_ctrl: u8,
    lfsr: u16,
    latched_ch: u8,
    latched_vol: bool,
    div16: u8,
    resampler: AudioResampler,
}

impl Sn76489 {
    pub(crate) fn new() -> Self {
        let mut psg = Self {
            tone: [0; 3],
            vol: [15; 4],
            counter: [0; 4],
            polarity: [true; 4],
            noise_ctrl: 0,
            lfsr: 0x8000,
            latched_ch: 0,
            latched_vol: false,
            div16: 0,
            resampler: AudioResampler::new(),
        };
        psg.reset();
        psg
    }

    pub(crate) fn reset(&mut self) {
        self.tone = [0; 3];
        self.vol = [15; 4];
        self.counter = [0; 4];
        self.polarity = [true; 4];
        self.noise_ctrl = 0;
        self.lfsr = 0x8000;
        self.latched_ch = 0;
        self.latched_vol = false;
        self.div16 = 0;
        self.resampler.reset();
    }

    pub(crate) fn write(&mut self, val: u8) {
        if (val & 0x80) != 0 {
            self.latched_ch = (val >> 5) & 3;
            self.latched_vol = (val & 0x10) != 0;
            let data = val & 0x0F;
            let ch = usize::from(self.latched_ch);
            if self.latched_vol {
                self.vol[ch] = data;
            } else if ch < 3 {
                self.tone[ch] = (self.tone[ch] & 0x3F0) | u16::from(data);
            } else {
                self.noise_ctrl = data & 0x07;
                self.lfsr = 0x8000;
            }
        } else {
            let data = val & 0x3F;
            let ch = usize::from(self.latched_ch);
            if self.latched_vol {
                self.vol[ch] = data & 0x0F;
            } else if ch < 3 {
                self.tone[ch] = (self.tone[ch] & 0x00F) | (u16::from(data) << 4);
            } else {
                self.noise_ctrl = data & 0x07;
                self.lfsr = 0x8000;
            }
        }
    }

    pub(crate) fn tick_cycles(&mut self, cycles: u32) {
        let mut remaining = cycles;
        while remaining > 0 {
            let to_tick = u32::from(16 - self.div16);
            let step = remaining.min(to_tick);
            let sample = self.mix_sample();
            self.resampler.push_cycles(step, sample);
            self.div16 += step as u8;
            remaining -= step;
            if self.div16 >= 16 {
                self.div16 = 0;
                self.clock_div16();
            }
        }
    }

    fn clock_div16(&mut self) {
        for ch in 0..3usize {
            if self.counter[ch] <= 1 {
                self.counter[ch] = self.tone[ch];
                if self.tone[ch] <= 1 {
                    self.polarity[ch] = true;
                } else {
                    self.polarity[ch] = !self.polarity[ch];
                }
            } else {
                self.counter[ch] -= 1;
            }
        }
        if self.counter[3] <= 1 {
            let reload = match self.noise_ctrl & 3 {
                0 => 0x10,
                1 => 0x20,
                2 => 0x40,
                _ => self.tone[2],
            };
            self.counter[3] = reload;
            self.polarity[3] = !self.polarity[3];
            if self.polarity[3] {
                let fb = if (self.noise_ctrl & 4) != 0 {
                    (self.lfsr & 1) ^ ((self.lfsr >> 3) & 1)
                } else {
                    self.lfsr & 1
                };
                self.lfsr = (self.lfsr >> 1) | (fb << 15);
                if self.lfsr == 0 {
                    self.lfsr = 0x8000;
                }
            }
        } else {
            self.counter[3] -= 1;
        }
    }

    fn mix_sample(&self) -> i16 {
        let mut acc = 0i32;
        for ch in 0..3usize {
            let amp = i32::from(SN_VOLUME[usize::from(self.vol[ch] & 0x0F)]);
            if self.polarity[ch] {
                acc += amp;
            } else {
                acc -= amp;
            }
        }
        let noise_amp = i32::from(SN_VOLUME[usize::from(self.vol[3] & 0x0F)]);
        if (self.lfsr & 1) != 0 {
            acc += noise_amp;
        } else {
            acc -= noise_amp;
        }
        acc.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
    }

    pub(crate) fn drain_audio(&mut self) -> Vec<i16> {
        self.resampler.drain()
    }

    pub(crate) fn encode_into(&self, out: &mut Vec<u8>) {
        for &t in &self.tone {
            push_u16(out, t);
        }
        out.extend_from_slice(&self.vol);
        for &c in &self.counter {
            push_u16(out, c);
        }
        for &p in &self.polarity {
            push_bool(out, p);
        }
        out.push(self.noise_ctrl);
        push_u16(out, self.lfsr);
        out.push(self.latched_ch);
        push_bool(out, self.latched_vol);
        out.push(self.div16);
        self.resampler.encode_into(out);
    }

    pub(crate) fn decode_from(&mut self, r: &mut SnapReader<'_>) -> Result<(), PlatformError> {
        let mut tone = [0u16; 3];
        for slot in &mut tone {
            *slot = r.take_u16()? & 0x03FF;
        }
        let mut vol = [0u8; 4];
        r.copy_into(&mut vol)?;
        let mut counter = [0u16; 4];
        for slot in &mut counter {
            *slot = r.take_u16()?;
        }
        let mut polarity = [false; 4];
        for slot in &mut polarity {
            *slot = r.take_bool()?;
        }
        let noise_ctrl = r.take_u8()? & 0x07;
        let lfsr = r.take_u16()?;
        let latched_ch = r.take_u8()? & 0x03;
        let latched_vol = r.take_bool()?;
        let div16 = r.take_u8()?;
        if div16 >= 16 {
            return Err(PlatformError::InvalidSnapshot("invalid SN76489 divider"));
        }
        self.resampler.decode_from(r)?;
        self.tone = tone;
        self.vol = vol;
        self.counter = counter;
        self.polarity = polarity;
        self.noise_ctrl = noise_ctrl;
        self.lfsr = if lfsr == 0 { 0x8000 } else { lfsr };
        self.latched_ch = latched_ch;
        self.latched_vol = latched_vol;
        self.div16 = div16;
        Ok(())
    }
}

/// General Instrument AY-3-8910 PSG (3 tone + noise + envelope + 2 I/O ports for MSX1).
#[derive(Debug, Clone)]
pub(crate) struct Ay38910 {
    regs: [u8; 16],
    addr_latch: u8,
    tone_cnt: [u16; 3],
    tone_out: [bool; 3],
    noise_cnt: u8,
    noise_toggle: bool,
    noise_lfsr: u32,
    env_cnt: u16,
    env_step: u8,
    env_attack: bool,
    env_holding: bool,
    env_hold: bool,
    env_alt: bool,
    env_cont: bool,
    div16: u8,
    port_a_input: u8,
    resampler: AudioResampler,
}

impl Ay38910 {
    pub(crate) fn new() -> Self {
        let mut ay = Self {
            regs: [0; 16],
            addr_latch: 0,
            tone_cnt: [0; 3],
            tone_out: [false; 3],
            noise_cnt: 0,
            noise_toggle: false,
            noise_lfsr: 1,
            env_cnt: 0,
            env_step: 0,
            env_attack: false,
            env_holding: false,
            env_hold: false,
            env_alt: false,
            env_cont: false,
            div16: 0,
            port_a_input: 0xFF,
            resampler: AudioResampler::new(),
        };
        ay.reset();
        ay
    }

    pub(crate) fn reset(&mut self) {
        self.regs = [0; 16];
        self.regs[7] = 0x3F;
        self.addr_latch = 0;
        self.tone_cnt = [0; 3];
        self.tone_out = [false; 3];
        self.noise_cnt = 0;
        self.noise_toggle = false;
        self.noise_lfsr = 1;
        self.env_cnt = 0;
        self.env_step = 0;
        self.env_attack = false;
        self.env_holding = true;
        self.env_hold = false;
        self.env_alt = false;
        self.env_cont = false;
        self.div16 = 0;
        self.resampler.reset();
    }

    /// Sets the active-low joystick 1 input presented on register 14 when port B selects it.
    pub(crate) fn set_port_a_input(&mut self, val: u8) {
        self.port_a_input = val;
    }

    pub(crate) fn write_addr(&mut self, val: u8) {
        self.addr_latch = val & 0x0F;
    }

    pub(crate) fn write_data(&mut self, val: u8) {
        let reg = usize::from(self.addr_latch & 0x0F);
        let mask = match reg {
            1 | 3 | 5 | 13 => 0x0F,
            6 | 8 | 9 | 10 => 0x1F,
            _ => 0xFF,
        };
        self.regs[reg] = val & mask;
        if reg == 13 {
            self.env_cnt = 0;
            self.env_step = 15;
            self.env_holding = false;
            self.env_cont = (val & 0x08) != 0;
            self.env_attack = (val & 0x04) != 0;
            self.env_alt = (val & 0x02) != 0;
            self.env_hold = (val & 0x01) != 0;
        }
    }

    pub(crate) fn read_data(&self) -> u8 {
        let reg = usize::from(self.addr_latch & 0x0F);
        if reg == 14 {
            // MSX1 port B bit 6 selects joystick port 0 (0) vs joystick port 1 (1).
            if (self.regs[7] & 0x40) == 0 && (self.regs[15] & 0x40) == 0 {
                self.port_a_input
            } else if (self.regs[7] & 0x40) == 0 {
                0xFF
            } else {
                self.regs[14]
            }
        } else {
            self.regs[reg]
        }
    }

    pub(crate) fn tick_cycles(&mut self, cycles: u32) {
        let mut remaining = cycles;
        while remaining > 0 {
            let to_tick = u32::from(16 - self.div16);
            let step = remaining.min(to_tick);
            let sample = self.mix_sample();
            self.resampler.push_cycles(step, sample);
            self.div16 += step as u8;
            remaining -= step;
            if self.div16 >= 16 {
                self.div16 = 0;
                self.clock_div16();
            }
        }
    }

    fn clock_div16(&mut self) {
        for ch in 0..3usize {
            let period =
                u16::from(self.regs[ch * 2]) | (u16::from(self.regs[ch * 2 + 1] & 0x0F) << 8);
            self.tone_cnt[ch] = self.tone_cnt[ch].wrapping_add(1);
            if self.tone_cnt[ch] >= period.max(1) {
                self.tone_cnt[ch] = 0;
                self.tone_out[ch] = !self.tone_out[ch];
            }
        }
        let noise_period = (self.regs[6] & 0x1F).max(1);
        self.noise_cnt = self.noise_cnt.wrapping_add(1);
        if self.noise_cnt >= noise_period {
            self.noise_cnt = 0;
            self.noise_toggle = !self.noise_toggle;
            if self.noise_toggle {
                let fb = (self.noise_lfsr & 1) ^ ((self.noise_lfsr >> 3) & 1);
                self.noise_lfsr = (self.noise_lfsr >> 1) | (fb << 16);
                if self.noise_lfsr == 0 {
                    self.noise_lfsr = 1;
                }
            }
        }
        if !self.env_holding {
            let env_period = u16::from_le_bytes([self.regs[11], self.regs[12]]).max(1);
            self.env_cnt = self.env_cnt.wrapping_add(1);
            if self.env_cnt >= env_period {
                self.env_cnt = 0;
                if self.env_step > 0 {
                    self.env_step -= 1;
                } else if !self.env_cont {
                    self.env_holding = true;
                    self.env_attack = false;
                } else {
                    if self.env_alt {
                        self.env_attack = !self.env_attack;
                    }
                    if self.env_hold {
                        self.env_holding = true;
                    } else {
                        self.env_step = 15;
                    }
                }
            }
        }
    }

    fn env_level(&self) -> usize {
        if self.env_attack {
            usize::from(15 - self.env_step)
        } else {
            usize::from(self.env_step)
        }
    }

    fn mix_sample(&self) -> i16 {
        let mixer = self.regs[7];
        let noise_high = (self.noise_lfsr & 1) != 0;
        let mut acc = 0i32;
        for ch in 0..3usize {
            let amp_reg = self.regs[8 + ch];
            let level = if (amp_reg & 0x10) != 0 {
                self.env_level()
            } else {
                usize::from(amp_reg & 0x0F)
            };
            let amp = i32::from(AY_VOLUME[level & 0x0F]);
            if amp == 0 {
                continue;
            }
            let tone_en = (mixer & (1 << ch)) == 0;
            let noise_en = (mixer & (1 << (ch + 3))) == 0;
            if !tone_en && !noise_en {
                acc += amp;
            } else {
                let high = (!tone_en || self.tone_out[ch]) && (!noise_en || noise_high);
                if high {
                    acc += amp;
                } else {
                    acc -= amp;
                }
            }
        }
        acc.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
    }

    pub(crate) fn drain_audio(&mut self) -> Vec<i16> {
        self.resampler.drain()
    }

    pub(crate) fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.regs);
        out.push(self.addr_latch);
        for &c in &self.tone_cnt {
            push_u16(out, c);
        }
        for &o in &self.tone_out {
            push_bool(out, o);
        }
        out.push(self.noise_cnt);
        push_bool(out, self.noise_toggle);
        push_u32(out, self.noise_lfsr);
        push_u16(out, self.env_cnt);
        out.push(self.env_step);
        push_bool(out, self.env_attack);
        push_bool(out, self.env_holding);
        push_bool(out, self.env_hold);
        push_bool(out, self.env_alt);
        push_bool(out, self.env_cont);
        out.push(self.div16);
        self.resampler.encode_into(out);
    }

    pub(crate) fn decode_from(&mut self, r: &mut SnapReader<'_>) -> Result<(), PlatformError> {
        let mut regs = [0u8; 16];
        r.copy_into(&mut regs)?;
        let addr_latch = r.take_u8()? & 0x0F;
        let mut tone_cnt = [0u16; 3];
        for slot in &mut tone_cnt {
            *slot = r.take_u16()?;
        }
        let mut tone_out = [false; 3];
        for slot in &mut tone_out {
            *slot = r.take_bool()?;
        }
        let noise_cnt = r.take_u8()?;
        let noise_toggle = r.take_bool()?;
        let noise_lfsr = r.take_u32()? & 0x1_FFFF;
        let env_cnt = r.take_u16()?;
        let env_step = r.take_u8()? & 0x0F;
        let env_attack = r.take_bool()?;
        let env_holding = r.take_bool()?;
        let env_hold = r.take_bool()?;
        let env_alt = r.take_bool()?;
        let env_cont = r.take_bool()?;
        let div16 = r.take_u8()?;
        if div16 >= 16 {
            return Err(PlatformError::InvalidSnapshot("invalid AY-3-8910 divider"));
        }
        self.resampler.decode_from(r)?;
        self.regs = regs;
        self.addr_latch = addr_latch;
        self.tone_cnt = tone_cnt;
        self.tone_out = tone_out;
        self.noise_cnt = noise_cnt;
        self.noise_toggle = noise_toggle;
        self.noise_lfsr = if noise_lfsr == 0 { 1 } else { noise_lfsr };
        self.env_cnt = env_cnt;
        self.env_step = env_step;
        self.env_attack = env_attack;
        self.env_holding = env_holding;
        self.env_hold = env_hold;
        self.env_alt = env_alt;
        self.env_cont = env_cont;
        self.div16 = div16;
        Ok(())
    }
}

/// Register write-latch stub for the optional SMS YM2413 (OPLL) FM sound unit.
#[derive(Debug, Clone)]
pub(crate) struct Ym2413Stub {
    addr_latch: u8,
    regs: [u8; 64],
    audio_ctrl: u8,
}

impl Ym2413Stub {
    pub(crate) const fn new() -> Self {
        Self {
            addr_latch: 0,
            regs: [0; 64],
            audio_ctrl: 0,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.addr_latch = 0;
        self.regs.fill(0);
        self.audio_ctrl = 0;
    }

    pub(crate) fn write_addr(&mut self, val: u8) {
        self.addr_latch = val & 0x3F;
    }

    pub(crate) fn write_data(&mut self, val: u8) {
        self.regs[usize::from(self.addr_latch & 0x3F)] = val;
    }

    pub(crate) fn write_ctrl(&mut self, val: u8) {
        self.audio_ctrl = val & 0x03;
    }

    pub(crate) fn encode_into(&self, out: &mut Vec<u8>) {
        out.push(self.addr_latch);
        out.extend_from_slice(&self.regs);
        out.push(self.audio_ctrl);
    }

    pub(crate) fn decode_from(&mut self, r: &mut SnapReader<'_>) -> Result<(), PlatformError> {
        let addr_latch = r.take_u8()? & 0x3F;
        let mut regs = [0u8; 64];
        r.copy_into(&mut regs)?;
        let audio_ctrl = r.take_u8()? & 0x03;
        self.addr_latch = addr_latch;
        self.regs = regs;
        self.audio_ctrl = audio_ctrl;
        Ok(())
    }
}

#[cfg(test)]
mod psg_tests {
    use super::*;

    #[test]
    fn resampler_rejects_unbounded_accumulator() {
        let mut raw = Vec::new();
        push_u32(&mut raw, CPU_CLOCK_HZ);
        push_u32(&mut raw, 0);
        let mut resampler = AudioResampler::new();
        let mut reader = SnapReader::new(&raw);
        assert!(matches!(
            resampler.decode_from(&mut reader),
            Err(PlatformError::InvalidSnapshot(_))
        ));
    }
}
