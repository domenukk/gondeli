// SPDX-License-Identifier: MIT OR Apache-2.0
//! Game Boy / Game Boy Color Audio Processing Unit (APU).
//!
//! Implements CH1 (sweep + pulse), CH2 (pulse), CH3 (wave RAM `0xFF30..=0xFF3F`),
//! CH4 (LFSR noise), `NR10`–`NR52`, the 512 Hz frame sequencer, and deterministic
//! integer-accumulator downsampling from 4,194,304 Hz to 48,000 Hz mono `i16`
//! PCM (capped at [`MAX_GDAU_SAMPLES`]).

use alloc::vec::Vec;
use gndli_plat_sdk::{MAX_GDAU_SAMPLES, PlatformError};

use crate::snap::SnapCursor;

const BASE_CLOCK_HZ: u64 = 4_194_304;
const AUDIO_HZ: u64 = 48_000;
const FRAME_SEQ_PERIOD: u32 = 8_192;

const DUTY_TABLE: [[u8; 8]; 4] = [
    [0, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 1, 1, 1],
    [0, 1, 1, 1, 1, 1, 1, 0],
];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Envelope {
    initial_volume: u8,
    add_mode: bool,
    period: u8,
    volume: u8,
    timer: u8,
}

impl Envelope {
    const fn dac_enabled(&self) -> bool {
        self.initial_volume != 0 || self.add_mode
    }

    const fn read_reg(&self) -> u8 {
        (self.initial_volume << 4) | (if self.add_mode { 0x08 } else { 0 }) | (self.period & 0x07)
    }

    fn write_reg(&mut self, val: u8) {
        self.initial_volume = (val >> 4) & 0x0F;
        self.add_mode = (val & 0x08) != 0;
        self.period = val & 0x07;
    }

    fn trigger(&mut self) {
        self.volume = self.initial_volume;
        self.timer = if self.period == 0 { 8 } else { self.period };
    }

    fn clock(&mut self) {
        if self.period == 0 {
            return;
        }
        if self.timer > 0 {
            self.timer -= 1;
        }
        if self.timer == 0 {
            self.timer = self.period;
            if self.add_mode && self.volume < 15 {
                self.volume += 1;
            } else if !self.add_mode && self.volume > 0 {
                self.volume -= 1;
            }
        }
    }

    fn write_snapshot(&self, out: &mut Vec<u8>) {
        out.push(self.initial_volume);
        out.push(u8::from(self.add_mode));
        out.push(self.period);
        out.push(self.volume);
        out.push(self.timer);
    }

    fn read_snapshot(cur: &mut SnapCursor<'_>) -> Result<Self, PlatformError> {
        Ok(Self {
            initial_volume: cur.read_u8()? & 0x0F,
            add_mode: cur.read_bool()?,
            period: cur.read_u8()? & 0x07,
            volume: cur.read_u8()? & 0x0F,
            timer: cur.read_u8()?,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PulseChannel {
    has_sweep: bool,
    enabled: bool,
    sweep_period: u8,
    sweep_negate: bool,
    sweep_shift: u8,
    sweep_timer: u8,
    sweep_enabled: bool,
    shadow_freq: u16,
    duty: u8,
    length_counter: u8,
    length_enable: bool,
    env: Envelope,
    freq: u16,
    timer: u32,
    duty_pos: u8,
}

impl PulseChannel {
    const fn new(has_sweep: bool) -> Self {
        Self {
            has_sweep,
            enabled: false,
            sweep_period: 0,
            sweep_negate: false,
            sweep_shift: 0,
            sweep_timer: 0,
            sweep_enabled: false,
            shadow_freq: 0,
            duty: 0,
            length_counter: 0,
            length_enable: false,
            env: Envelope {
                initial_volume: 0,
                add_mode: false,
                period: 0,
                volume: 0,
                timer: 0,
            },
            freq: 0,
            timer: 8_192,
            duty_pos: 0,
        }
    }

    fn clear(&mut self) {
        let has_sweep = self.has_sweep;
        *self = Self::new(has_sweep);
    }

    const fn period_dots(&self) -> u32 {
        (2_048 - (self.freq as u32 & 0x07FF)) * 4
    }

    fn write_nrx0(&mut self, val: u8) {
        if !self.has_sweep {
            return;
        }
        self.sweep_period = (val >> 4) & 0x07;
        self.sweep_negate = (val & 0x08) != 0;
        self.sweep_shift = val & 0x07;
    }

    const fn read_nrx0(&self) -> u8 {
        if !self.has_sweep {
            return 0xFF;
        }
        0x80 | (self.sweep_period << 4)
            | (if self.sweep_negate { 0x08 } else { 0 })
            | self.sweep_shift
    }

    fn write_nrx1(&mut self, val: u8) {
        self.duty = (val >> 6) & 0x03;
        self.length_counter = 64 - (val & 0x3F);
    }

    const fn read_nrx1(&self) -> u8 {
        (self.duty << 6) | 0x3F
    }

    fn write_nrx2(&mut self, val: u8) {
        self.env.write_reg(val);
        if !self.env.dac_enabled() {
            self.enabled = false;
        }
    }

    fn write_nrx3(&mut self, val: u8) {
        self.freq = (self.freq & 0x0700) | u16::from(val);
    }

    fn write_nrx4(&mut self, val: u8) {
        self.length_enable = (val & 0x40) != 0;
        self.freq = (self.freq & 0x00FF) | (u16::from(val & 0x07) << 8);
        if (val & 0x80) != 0 {
            self.trigger();
        }
    }

    const fn read_nrx4(&self) -> u8 {
        0xBF | (if self.length_enable { 0x40 } else { 0 })
    }

    fn trigger(&mut self) {
        self.enabled = self.env.dac_enabled();
        if self.length_counter == 0 {
            self.length_counter = 64;
        }
        self.timer = self.period_dots();
        self.env.trigger();
        if self.has_sweep {
            self.shadow_freq = self.freq;
            self.sweep_timer = if self.sweep_period == 0 {
                8
            } else {
                self.sweep_period
            };
            self.sweep_enabled = self.sweep_period != 0 || self.sweep_shift != 0;
            if self.sweep_shift != 0 && self.calc_sweep_freq() > 2_047 {
                self.enabled = false;
            }
        }
    }

    fn calc_sweep_freq(&self) -> u16 {
        let delta = self.shadow_freq >> self.sweep_shift;
        if self.sweep_negate {
            self.shadow_freq.wrapping_sub(delta)
        } else {
            self.shadow_freq.wrapping_add(delta)
        }
    }

    fn clock_sweep(&mut self) {
        if !self.has_sweep {
            return;
        }
        if self.sweep_timer > 0 {
            self.sweep_timer -= 1;
        }
        if self.sweep_timer == 0 {
            self.sweep_timer = if self.sweep_period == 0 {
                8
            } else {
                self.sweep_period
            };
            if self.sweep_enabled && self.sweep_period != 0 {
                let next = self.calc_sweep_freq();
                if next > 2_047 {
                    self.enabled = false;
                } else if self.sweep_shift != 0 {
                    self.shadow_freq = next;
                    self.freq = next;
                    if self.calc_sweep_freq() > 2_047 {
                        self.enabled = false;
                    }
                }
            }
        }
    }

    fn clock_length(&mut self) {
        if self.length_enable && self.length_counter > 0 {
            self.length_counter -= 1;
            if self.length_counter == 0 {
                self.enabled = false;
            }
        }
    }

    fn tick(&mut self, dots: u32) {
        if dots < self.timer {
            self.timer -= dots;
            return;
        }
        let period = self.period_dots().max(4);
        let rem = dots - self.timer;
        let advances = 1 + rem / period;
        self.timer = period - (rem % period);
        self.duty_pos = ((u32::from(self.duty_pos) + advances) & 7) as u8;
    }

    fn sample(&self) -> i32 {
        if !self.enabled || !self.env.dac_enabled() {
            return 0;
        }
        let high = DUTY_TABLE[usize::from(self.duty)][usize::from(self.duty_pos)] != 0;
        let out = if high { self.env.volume } else { 0 };
        i32::from(out) * 2 - 15
    }

    fn write_snapshot(&self, out: &mut Vec<u8>) {
        out.push(u8::from(self.enabled));
        out.push(self.sweep_period);
        out.push(u8::from(self.sweep_negate));
        out.push(self.sweep_shift);
        out.push(self.sweep_timer);
        out.push(u8::from(self.sweep_enabled));
        out.extend_from_slice(&self.shadow_freq.to_le_bytes());
        out.push(self.duty);
        out.push(self.length_counter);
        out.push(u8::from(self.length_enable));
        self.env.write_snapshot(out);
        out.extend_from_slice(&self.freq.to_le_bytes());
        out.extend_from_slice(&self.timer.to_le_bytes());
        out.push(self.duty_pos);
    }

    fn read_snapshot(cur: &mut SnapCursor<'_>, has_sweep: bool) -> Result<Self, PlatformError> {
        let enabled = cur.read_bool()?;
        let sweep_period = cur.read_u8()? & 0x07;
        let sweep_negate = cur.read_bool()?;
        let sweep_shift = cur.read_u8()? & 0x07;
        let sweep_timer = cur.read_u8()?;
        let sweep_enabled = cur.read_bool()?;
        let shadow_freq = cur.read_u16()? & 0x07FF;
        let duty = cur.read_u8()? & 0x03;
        let length_counter = cur.read_u8()?.min(64);
        let length_enable = cur.read_bool()?;
        let env = Envelope::read_snapshot(cur)?;
        let freq = cur.read_u16()? & 0x07FF;
        let timer = cur.read_u32()?.max(1);
        let duty_pos = cur.read_u8()? & 0x07;
        Ok(Self {
            has_sweep,
            enabled,
            sweep_period,
            sweep_negate,
            sweep_shift,
            sweep_timer,
            sweep_enabled,
            shadow_freq,
            duty,
            length_counter,
            length_enable,
            env,
            freq,
            timer,
            duty_pos,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WaveChannel {
    enabled: bool,
    dac_enabled: bool,
    length_counter: u16,
    length_enable: bool,
    output_level: u8,
    freq: u16,
    timer: u32,
    sample_pos: u8,
}

impl WaveChannel {
    const fn new() -> Self {
        Self {
            enabled: false,
            dac_enabled: false,
            length_counter: 0,
            length_enable: false,
            output_level: 0,
            freq: 0,
            timer: 4_096,
            sample_pos: 0,
        }
    }

    const fn period_dots(&self) -> u32 {
        (2_048 - (self.freq as u32 & 0x07FF)) * 2
    }

    fn write_nr30(&mut self, val: u8) {
        self.dac_enabled = (val & 0x80) != 0;
        if !self.dac_enabled {
            self.enabled = false;
        }
    }

    const fn read_nr30(&self) -> u8 {
        0x7F | (if self.dac_enabled { 0x80 } else { 0 })
    }

    fn write_nr31(&mut self, val: u8) {
        self.length_counter = 256 - u16::from(val);
    }

    fn write_nr32(&mut self, val: u8) {
        self.output_level = (val >> 5) & 0x03;
    }

    const fn read_nr32(&self) -> u8 {
        0x9F | (self.output_level << 5)
    }

    fn write_nr33(&mut self, val: u8) {
        self.freq = (self.freq & 0x0700) | u16::from(val);
    }

    fn write_nr34(&mut self, val: u8) {
        self.length_enable = (val & 0x40) != 0;
        self.freq = (self.freq & 0x00FF) | (u16::from(val & 0x07) << 8);
        if (val & 0x80) != 0 {
            self.enabled = self.dac_enabled;
            if self.length_counter == 0 {
                self.length_counter = 256;
            }
            self.timer = self.period_dots();
            self.sample_pos = 0;
        }
    }

    const fn read_nr34(&self) -> u8 {
        0xBF | (if self.length_enable { 0x40 } else { 0 })
    }

    fn clock_length(&mut self) {
        if self.length_enable && self.length_counter > 0 {
            self.length_counter -= 1;
            if self.length_counter == 0 {
                self.enabled = false;
            }
        }
    }

    fn tick(&mut self, dots: u32) {
        if dots < self.timer {
            self.timer -= dots;
            return;
        }
        let period = self.period_dots().max(2);
        let rem = dots - self.timer;
        let advances = 1 + rem / period;
        self.timer = period - (rem % period);
        self.sample_pos = ((u32::from(self.sample_pos) + advances) & 31) as u8;
    }

    fn sample(&self, wave_ram: &[u8; 16]) -> i32 {
        if !self.enabled || !self.dac_enabled || self.output_level == 0 {
            return 0;
        }
        let byte = wave_ram[usize::from(self.sample_pos >> 1)];
        let nibble = if (self.sample_pos & 1) == 0 {
            byte >> 4
        } else {
            byte & 0x0F
        };
        let shifted = match self.output_level {
            1 => nibble,
            2 => nibble >> 1,
            _ => nibble >> 2,
        };
        i32::from(shifted) * 2 - 15
    }

    fn write_snapshot(&self, out: &mut Vec<u8>) {
        out.push(u8::from(self.enabled));
        out.push(u8::from(self.dac_enabled));
        out.extend_from_slice(&self.length_counter.to_le_bytes());
        out.push(u8::from(self.length_enable));
        out.push(self.output_level);
        out.extend_from_slice(&self.freq.to_le_bytes());
        out.extend_from_slice(&self.timer.to_le_bytes());
        out.push(self.sample_pos);
    }

    fn read_snapshot(cur: &mut SnapCursor<'_>) -> Result<Self, PlatformError> {
        Ok(Self {
            enabled: cur.read_bool()?,
            dac_enabled: cur.read_bool()?,
            length_counter: cur.read_u16()?.min(256),
            length_enable: cur.read_bool()?,
            output_level: cur.read_u8()? & 0x03,
            freq: cur.read_u16()? & 0x07FF,
            timer: cur.read_u32()?.max(1),
            sample_pos: cur.read_u8()? & 31,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NoiseChannel {
    enabled: bool,
    length_counter: u8,
    length_enable: bool,
    env: Envelope,
    clock_shift: u8,
    width_mode_7: bool,
    divisor_code: u8,
    timer: u32,
    lfsr: u16,
}

impl NoiseChannel {
    const fn new() -> Self {
        Self {
            enabled: false,
            length_counter: 0,
            length_enable: false,
            env: Envelope {
                initial_volume: 0,
                add_mode: false,
                period: 0,
                volume: 0,
                timer: 0,
            },
            clock_shift: 0,
            width_mode_7: false,
            divisor_code: 0,
            timer: 8,
            lfsr: 0x7FFF,
        }
    }

    const fn period_dots(&self) -> u32 {
        let divisor = if self.divisor_code == 0 {
            8u32
        } else {
            (self.divisor_code as u32) * 16
        };
        divisor << (self.clock_shift & 0x0F)
    }

    fn write_nr41(&mut self, val: u8) {
        self.length_counter = 64 - (val & 0x3F);
    }

    fn write_nr42(&mut self, val: u8) {
        self.env.write_reg(val);
        if !self.env.dac_enabled() {
            self.enabled = false;
        }
    }

    fn write_nr43(&mut self, val: u8) {
        self.clock_shift = (val >> 4) & 0x0F;
        self.width_mode_7 = (val & 0x08) != 0;
        self.divisor_code = val & 0x07;
    }

    const fn read_nr43(&self) -> u8 {
        (self.clock_shift << 4) | (if self.width_mode_7 { 0x08 } else { 0 }) | self.divisor_code
    }

    fn write_nr44(&mut self, val: u8) {
        self.length_enable = (val & 0x40) != 0;
        if (val & 0x80) != 0 {
            self.enabled = self.env.dac_enabled();
            if self.length_counter == 0 {
                self.length_counter = 64;
            }
            self.timer = self.period_dots();
            self.lfsr = 0x7FFF;
            self.env.trigger();
        }
    }

    const fn read_nr44(&self) -> u8 {
        0xBF | (if self.length_enable { 0x40 } else { 0 })
    }

    fn clock_length(&mut self) {
        if self.length_enable && self.length_counter > 0 {
            self.length_counter -= 1;
            if self.length_counter == 0 {
                self.enabled = false;
            }
        }
    }

    fn tick(&mut self, mut dots: u32) {
        while dots >= self.timer {
            dots -= self.timer;
            self.timer = self.period_dots().max(8);
            if self.clock_shift >= 14 {
                continue;
            }
            let xor_bit = (self.lfsr & 1) ^ ((self.lfsr >> 1) & 1);
            self.lfsr = (self.lfsr >> 1) | (xor_bit << 14);
            if self.width_mode_7 {
                self.lfsr = (self.lfsr & !(1 << 6)) | (xor_bit << 6);
            }
        }
        self.timer -= dots;
    }

    fn sample(&self) -> i32 {
        if !self.enabled || !self.env.dac_enabled() {
            return 0;
        }
        let out = if (self.lfsr & 1) == 0 {
            self.env.volume
        } else {
            0
        };
        i32::from(out) * 2 - 15
    }

    fn write_snapshot(&self, out: &mut Vec<u8>) {
        out.push(u8::from(self.enabled));
        out.push(self.length_counter);
        out.push(u8::from(self.length_enable));
        self.env.write_snapshot(out);
        out.push(self.clock_shift);
        out.push(u8::from(self.width_mode_7));
        out.push(self.divisor_code);
        out.extend_from_slice(&self.timer.to_le_bytes());
        out.extend_from_slice(&self.lfsr.to_le_bytes());
    }

    fn read_snapshot(cur: &mut SnapCursor<'_>) -> Result<Self, PlatformError> {
        Ok(Self {
            enabled: cur.read_bool()?,
            length_counter: cur.read_u8()?.min(64),
            length_enable: cur.read_bool()?,
            env: Envelope::read_snapshot(cur)?,
            clock_shift: cur.read_u8()? & 0x0F,
            width_mode_7: cur.read_bool()?,
            divisor_code: cur.read_u8()? & 0x07,
            timer: cur.read_u32()?.max(1),
            lfsr: cur.read_u16()? & 0x7FFF,
        })
    }
}

/// Game Boy / Game Boy Color APU state.
#[derive(Debug, Clone)]
pub(crate) struct Apu {
    power_on: bool,
    nr50: u8,
    nr51: u8,
    ch1: PulseChannel,
    ch2: PulseChannel,
    ch3: WaveChannel,
    ch4: NoiseChannel,
    wave_ram: [u8; 16],
    frame_seq_timer: u32,
    frame_seq_step: u8,
    sample_acc: u64,
    audio_buf: Vec<i16>,
}

impl Apu {
    /// Creates an APU in its deterministic post-boot state (powered on, silent).
    pub(crate) fn new() -> Self {
        Self {
            power_on: true,
            nr50: 0x77,
            nr51: 0xF3,
            ch1: PulseChannel::new(true),
            ch2: PulseChannel::new(false),
            ch3: WaveChannel::new(),
            ch4: NoiseChannel::new(),
            wave_ram: [0u8; 16],
            frame_seq_timer: FRAME_SEQ_PERIOD,
            frame_seq_step: 0,
            sample_acc: 0,
            audio_buf: Vec::new(),
        }
    }

    /// Resets APU registers, wave RAM, downsampler accumulator, and output buffer.
    pub(crate) fn reset(&mut self) {
        self.power_on = true;
        self.nr50 = 0x77;
        self.nr51 = 0xF3;
        self.ch1.clear();
        self.ch2.clear();
        self.ch3 = WaveChannel::new();
        self.ch4 = NoiseChannel::new();
        self.wave_ram.fill(0);
        self.frame_seq_timer = FRAME_SEQ_PERIOD;
        self.frame_seq_step = 0;
        self.sample_acc = 0;
        self.audio_buf.clear();
    }

    /// Drains all buffered 48,000 Hz mono `i16` PCM samples.
    pub(crate) fn drain_audio(&mut self) -> Vec<i16> {
        core::mem::take(&mut self.audio_buf)
    }

    /// Reads an APU register (`0xFF10..=0xFF26`).
    pub(crate) fn read_reg(&self, addr: u16) -> u8 {
        match addr {
            0xFF10 => self.ch1.read_nrx0(),
            0xFF11 => self.ch1.read_nrx1(),
            0xFF12 => self.ch1.env.read_reg(),
            0xFF14 => self.ch1.read_nrx4(),
            0xFF16 => self.ch2.read_nrx1(),
            0xFF17 => self.ch2.env.read_reg(),
            0xFF19 => self.ch2.read_nrx4(),
            0xFF1A => self.ch3.read_nr30(),
            0xFF1C => self.ch3.read_nr32(),
            0xFF1E => self.ch3.read_nr34(),
            0xFF21 => self.ch4.env.read_reg(),
            0xFF22 => self.ch4.read_nr43(),
            0xFF23 => self.ch4.read_nr44(),
            0xFF24 => self.nr50,
            0xFF25 => self.nr51,
            0xFF26 => {
                (u8::from(self.power_on) << 7)
                    | 0x70
                    | (u8::from(self.ch4.enabled) << 3)
                    | (u8::from(self.ch3.enabled) << 2)
                    | (u8::from(self.ch2.enabled) << 1)
                    | u8::from(self.ch1.enabled)
            }
            _ => 0xFF,
        }
    }

    /// Writes an APU register (`0xFF10..=0xFF26`).
    pub(crate) fn write_reg(&mut self, addr: u16, val: u8) {
        if addr == 0xFF26 {
            let next_on = (val & 0x80) != 0;
            if self.power_on && !next_on {
                self.nr50 = 0;
                self.nr51 = 0;
                self.ch1.clear();
                self.ch2.clear();
                self.ch3 = WaveChannel::new();
                self.ch4 = NoiseChannel::new();
            } else if !self.power_on && next_on {
                self.frame_seq_step = 0;
                self.frame_seq_timer = FRAME_SEQ_PERIOD;
            }
            self.power_on = next_on;
            return;
        }
        if !self.power_on {
            return;
        }
        match addr {
            0xFF10 => self.ch1.write_nrx0(val),
            0xFF11 => self.ch1.write_nrx1(val),
            0xFF12 => self.ch1.write_nrx2(val),
            0xFF13 => self.ch1.write_nrx3(val),
            0xFF14 => self.ch1.write_nrx4(val),
            0xFF16 => self.ch2.write_nrx1(val),
            0xFF17 => self.ch2.write_nrx2(val),
            0xFF18 => self.ch2.write_nrx3(val),
            0xFF19 => self.ch2.write_nrx4(val),
            0xFF1A => self.ch3.write_nr30(val),
            0xFF1B => self.ch3.write_nr31(val),
            0xFF1C => self.ch3.write_nr32(val),
            0xFF1D => self.ch3.write_nr33(val),
            0xFF1E => self.ch3.write_nr34(val),
            0xFF20 => self.ch4.write_nr41(val),
            0xFF21 => self.ch4.write_nr42(val),
            0xFF22 => self.ch4.write_nr43(val),
            0xFF23 => self.ch4.write_nr44(val),
            0xFF24 => self.nr50 = val,
            0xFF25 => self.nr51 = val,
            _ => {}
        }
    }

    /// Reads a byte from wave pattern RAM (`0xFF30..=0xFF3F`).
    pub(crate) fn read_wave(&self, addr: u16) -> u8 {
        self.wave_ram[usize::from(addr & 0x0F)]
    }

    /// Writes a byte to wave pattern RAM (`0xFF30..=0xFF3F`).
    pub(crate) fn write_wave(&mut self, addr: u16, val: u8) {
        self.wave_ram[usize::from(addr & 0x0F)] = val;
    }

    /// Advances the APU by `dots` base dots (4,194,304 Hz).
    pub(crate) fn tick(&mut self, mut dots: u32) {
        if !self.power_on {
            self.sample_acc += u64::from(dots) * AUDIO_HZ;
            while self.sample_acc >= BASE_CLOCK_HZ {
                self.sample_acc -= BASE_CLOCK_HZ;
                if self.audio_buf.len() < MAX_GDAU_SAMPLES {
                    self.audio_buf.push(0);
                }
            }
            return;
        }
        while dots > 0 {
            let until_sample = (BASE_CLOCK_HZ - self.sample_acc).div_ceil(AUDIO_HZ) as u32;
            let step = dots.min(self.frame_seq_timer).min(until_sample.max(1));
            self.ch1.tick(step);
            self.ch2.tick(step);
            self.ch3.tick(step);
            self.ch4.tick(step);

            self.frame_seq_timer -= step;
            if self.frame_seq_timer == 0 {
                self.frame_seq_timer = FRAME_SEQ_PERIOD;
                self.clock_frame_sequencer();
            }

            self.sample_acc += u64::from(step) * AUDIO_HZ;
            while self.sample_acc >= BASE_CLOCK_HZ {
                self.sample_acc -= BASE_CLOCK_HZ;
                if self.audio_buf.len() < MAX_GDAU_SAMPLES {
                    self.audio_buf.push(self.mix_sample());
                }
            }
            dots -= step;
        }
    }

    /// Appends APU state and buffered samples to `out`.
    pub(crate) fn write_snapshot(&self, out: &mut Vec<u8>) {
        out.push(u8::from(self.power_on));
        out.push(self.nr50);
        out.push(self.nr51);
        self.ch1.write_snapshot(out);
        self.ch2.write_snapshot(out);
        self.ch3.write_snapshot(out);
        self.ch4.write_snapshot(out);
        out.extend_from_slice(&self.wave_ram);
        out.extend_from_slice(&self.frame_seq_timer.to_le_bytes());
        out.push(self.frame_seq_step);
        out.extend_from_slice(&self.sample_acc.to_le_bytes());
        out.extend_from_slice(&(self.audio_buf.len() as u32).to_le_bytes());
        for &sample in &self.audio_buf {
            out.extend_from_slice(&sample.to_le_bytes());
        }
    }

    /// Reads APU state from `cur`.
    pub(crate) fn read_snapshot(cur: &mut SnapCursor<'_>) -> Result<Self, PlatformError> {
        let power_on = cur.read_bool()?;
        let nr50 = cur.read_u8()?;
        let nr51 = cur.read_u8()?;
        let ch1 = PulseChannel::read_snapshot(cur, true)?;
        let ch2 = PulseChannel::read_snapshot(cur, false)?;
        let ch3 = WaveChannel::read_snapshot(cur)?;
        let ch4 = NoiseChannel::read_snapshot(cur)?;
        let mut wave_ram = [0u8; 16];
        cur.read_into(&mut wave_ram)?;
        let frame_seq_timer = cur.read_u32()?.clamp(1, FRAME_SEQ_PERIOD);
        let frame_seq_step = cur.read_u8()? & 0x07;
        let sample_acc = cur.read_u64()?;
        if sample_acc >= BASE_CLOCK_HZ {
            return Err(PlatformError::InvalidSnapshot(
                "snapshot APU accumulator out of range",
            ));
        }
        let sample_len = cur.read_u32()? as usize;
        if sample_len > MAX_GDAU_SAMPLES || cur.remaining() < sample_len.saturating_mul(2) {
            return Err(PlatformError::InvalidSnapshot(
                "snapshot APU buffer length invalid",
            ));
        }
        let mut audio_buf = Vec::with_capacity(sample_len);
        for _ in 0..sample_len {
            audio_buf.push(cur.read_i16()?);
        }
        Ok(Self {
            power_on,
            nr50,
            nr51,
            ch1,
            ch2,
            ch3,
            ch4,
            wave_ram,
            frame_seq_timer,
            frame_seq_step,
            sample_acc,
            audio_buf,
        })
    }

    fn clock_frame_sequencer(&mut self) {
        if (self.frame_seq_step & 1) == 0 {
            self.ch1.clock_length();
            self.ch2.clock_length();
            self.ch3.clock_length();
            self.ch4.clock_length();
        }
        if self.frame_seq_step == 2 || self.frame_seq_step == 6 {
            self.ch1.clock_sweep();
        }
        if self.frame_seq_step == 7 {
            self.ch1.env.clock();
            self.ch2.env.clock();
            self.ch4.env.clock();
        }
        self.frame_seq_step = (self.frame_seq_step + 1) & 7;
    }

    fn mix_sample(&self) -> i16 {
        if !self.power_on {
            return 0;
        }
        let samples = [
            self.ch1.sample(),
            self.ch2.sample(),
            self.ch3.sample(&self.wave_ram),
            self.ch4.sample(),
        ];
        let mut left = 0i32;
        let mut right = 0i32;
        for (idx, &val) in samples.iter().enumerate() {
            if (self.nr51 & (1 << (idx + 4))) != 0 {
                left += val;
            }
            if (self.nr51 & (1 << idx)) != 0 {
                right += val;
            }
        }
        left *= i32::from(((self.nr50 >> 4) & 0x07) + 1);
        right *= i32::from((self.nr50 & 0x07) + 1);
        let mono = (left + right) * 24;
        mono.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
    }
}
