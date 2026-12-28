// SPDX-License-Identifier: MIT OR Apache-2.0
//! Ricoh 2A03 APU (pulse 1/2, triangle, noise, frame counter) at 48 kHz PCM.

use alloc::vec::Vec;
use gndli_plat_sdk::{MAX_GDAU_SAMPLES, PlatformError};

use crate::nes_mapper::{take_slice, take_u8, take_u16, take_u32, take_u64};

const CPU_CLOCK_HZ: u64 = 1_789_773;
const AUDIO_HZ: u64 = 48_000;

const LENGTH_TABLE: [u8; 32] = [
    10, 254, 20, 2, 40, 4, 80, 6, 160, 8, 60, 10, 14, 12, 26, 14, 12, 16, 24, 18, 48, 20, 96, 22,
    192, 24, 72, 26, 16, 28, 32, 30,
];

const DUTY_TABLE: [[u8; 8]; 4] = [
    [0, 1, 0, 0, 0, 0, 0, 0],
    [0, 1, 1, 0, 0, 0, 0, 0],
    [0, 1, 1, 1, 1, 0, 0, 0],
    [1, 0, 0, 1, 1, 1, 1, 1],
];

const TRIANGLE_TABLE: [u8; 32] = [
    15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
    13, 14, 15,
];

const NOISE_PERIODS: [u16; 16] = [
    4, 8, 16, 32, 64, 96, 128, 160, 202, 254, 380, 508, 762, 1016, 2034, 4068,
];

#[derive(Debug, Clone, Default)]
struct Envelope {
    start: bool,
    loop_flag: bool,
    constant: bool,
    volume: u8,
    divider: u8,
    decay: u8,
}

impl Envelope {
    fn clock(&mut self) {
        if self.start {
            self.start = false;
            self.decay = 15;
            self.divider = self.volume;
        } else if self.divider == 0 {
            self.divider = self.volume;
            if self.decay > 0 {
                self.decay -= 1;
            } else if self.loop_flag {
                self.decay = 15;
            }
        } else {
            self.divider -= 1;
        }
    }

    const fn output(&self) -> u8 {
        if self.constant {
            self.volume
        } else {
            self.decay
        }
    }

    fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&[
            u8::from(self.start),
            u8::from(self.loop_flag),
            u8::from(self.constant),
            self.volume,
            self.divider,
            self.decay,
        ]);
    }

    fn decode(&mut self, data: &[u8], pos: &mut usize) -> Result<(), PlatformError> {
        let s = take_slice(data, pos, 6)?;
        self.start = s[0] != 0;
        self.loop_flag = s[1] != 0;
        self.constant = s[2] != 0;
        self.volume = s[3] & 0x0F;
        self.divider = s[4] & 0x0F;
        self.decay = s[5] & 0x0F;
        Ok(())
    }
}

#[derive(Debug, Clone, Default)]
struct PulseChannel {
    ones_complement_sweep: bool,
    enabled: bool,
    duty: u8,
    length_halt: bool,
    length: u8,
    timer_period: u16,
    timer: u16,
    seq_pos: u8,
    envelope: Envelope,
    sweep_enabled: bool,
    sweep_period: u8,
    sweep_negate: bool,
    sweep_shift: u8,
    sweep_reload: bool,
    sweep_divider: u8,
}

impl PulseChannel {
    const fn new(ones_complement_sweep: bool) -> Self {
        Self {
            ones_complement_sweep,
            enabled: false,
            duty: 0,
            length_halt: false,
            length: 0,
            timer_period: 0,
            timer: 0,
            seq_pos: 0,
            envelope: Envelope {
                start: false,
                loop_flag: false,
                constant: false,
                volume: 0,
                divider: 0,
                decay: 0,
            },
            sweep_enabled: false,
            sweep_period: 0,
            sweep_negate: false,
            sweep_shift: 0,
            sweep_reload: false,
            sweep_divider: 0,
        }
    }

    fn sweep_target(&self) -> u16 {
        let delta = self.timer_period >> self.sweep_shift;
        if self.sweep_negate {
            let sub = if self.ones_complement_sweep {
                delta + 1
            } else {
                delta
            };
            self.timer_period.saturating_sub(sub)
        } else {
            self.timer_period.saturating_add(delta)
        }
    }

    fn clock_timer(&mut self) {
        if self.timer == 0 {
            self.timer = self.timer_period;
            self.seq_pos = (self.seq_pos + 1) & 7;
        } else {
            self.timer -= 1;
        }
    }

    fn clock_length(&mut self) {
        if !self.length_halt && self.length > 0 {
            self.length -= 1;
        }
    }

    fn clock_sweep(&mut self) {
        let target = self.sweep_target();
        let muted = self.timer_period < 8 || target > 0x7FF;
        if self.sweep_divider == 0 && self.sweep_enabled && self.sweep_shift > 0 && !muted {
            self.timer_period = target;
        }
        if self.sweep_divider == 0 || self.sweep_reload {
            self.sweep_divider = self.sweep_period;
            self.sweep_reload = false;
        } else {
            self.sweep_divider -= 1;
        }
    }

    fn sample(&self) -> u8 {
        if !self.enabled || self.length == 0 || self.timer_period < 8 || self.sweep_target() > 0x7FF
        {
            return 0;
        }
        if DUTY_TABLE[usize::from(self.duty & 3)][usize::from(self.seq_pos & 7)] == 0 {
            0
        } else {
            self.envelope.output()
        }
    }

    fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&[
            u8::from(self.enabled),
            self.duty,
            u8::from(self.length_halt),
            self.length,
            self.seq_pos,
            u8::from(self.sweep_enabled),
            self.sweep_period,
            u8::from(self.sweep_negate),
            self.sweep_shift,
            u8::from(self.sweep_reload),
            self.sweep_divider,
        ]);
        out.extend_from_slice(&self.timer_period.to_le_bytes());
        out.extend_from_slice(&self.timer.to_le_bytes());
        self.envelope.encode(out);
    }

    fn decode(&mut self, data: &[u8], pos: &mut usize) -> Result<(), PlatformError> {
        let s = take_slice(data, pos, 11)?;
        self.enabled = s[0] != 0;
        self.duty = s[1] & 3;
        self.length_halt = s[2] != 0;
        self.length = s[3];
        self.seq_pos = s[4] & 7;
        self.sweep_enabled = s[5] != 0;
        if s[8] > 7 {
            return Err(PlatformError::InvalidSnapshot(
                "invalid NES pulse sweep shift",
            ));
        }
        self.sweep_period = s[6] & 7;
        self.sweep_negate = s[7] != 0;
        self.sweep_shift = s[8];
        self.sweep_reload = s[9] != 0;
        self.sweep_divider = s[10] & 7;
        self.timer_period = take_u16(data, pos)? & 0x7FF;
        self.timer = take_u16(data, pos)?;
        self.envelope.decode(data, pos)
    }
}

#[derive(Debug, Clone, Default)]
struct TriangleChannel {
    enabled: bool,
    control: bool,
    linear_reload_val: u8,
    linear_counter: u8,
    linear_reload_flag: bool,
    length: u8,
    timer_period: u16,
    timer: u16,
    seq_pos: u8,
}

impl TriangleChannel {
    fn clock_timer(&mut self) {
        if self.timer == 0 {
            self.timer = self.timer_period;
            if self.length > 0 && self.linear_counter > 0 && self.timer_period >= 2 {
                self.seq_pos = (self.seq_pos + 1) & 31;
            }
        } else {
            self.timer -= 1;
        }
    }

    fn clock_linear(&mut self) {
        if self.linear_reload_flag {
            self.linear_counter = self.linear_reload_val;
        } else if self.linear_counter > 0 {
            self.linear_counter -= 1;
        }
        if !self.control {
            self.linear_reload_flag = false;
        }
    }

    fn clock_length(&mut self) {
        if !self.control && self.length > 0 {
            self.length -= 1;
        }
    }

    const fn sample(&self) -> u8 {
        if !self.enabled || self.length == 0 || self.linear_counter == 0 {
            0
        } else {
            TRIANGLE_TABLE[(self.seq_pos & 31) as usize]
        }
    }

    fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&[
            u8::from(self.enabled),
            u8::from(self.control),
            self.linear_reload_val,
            self.linear_counter,
            u8::from(self.linear_reload_flag),
            self.length,
            self.seq_pos,
        ]);
        out.extend_from_slice(&self.timer_period.to_le_bytes());
        out.extend_from_slice(&self.timer.to_le_bytes());
    }

    fn decode(&mut self, data: &[u8], pos: &mut usize) -> Result<(), PlatformError> {
        let s = take_slice(data, pos, 7)?;
        self.enabled = s[0] != 0;
        self.control = s[1] != 0;
        self.linear_reload_val = s[2] & 0x7F;
        self.linear_counter = s[3] & 0x7F;
        self.linear_reload_flag = s[4] != 0;
        self.length = s[5];
        self.seq_pos = s[6] & 31;
        self.timer_period = take_u16(data, pos)? & 0x7FF;
        self.timer = take_u16(data, pos)?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct NoiseChannel {
    enabled: bool,
    length_halt: bool,
    length: u8,
    mode: bool,
    timer_period: u16,
    timer: u16,
    lfsr: u16,
    envelope: Envelope,
}

impl Default for NoiseChannel {
    fn default() -> Self {
        Self {
            enabled: false,
            length_halt: false,
            length: 0,
            mode: false,
            timer_period: NOISE_PERIODS[0],
            timer: 0,
            lfsr: 1,
            envelope: Envelope::default(),
        }
    }
}

impl NoiseChannel {
    fn clock_timer(&mut self) {
        if self.timer == 0 {
            self.timer = self.timer_period;
            let tap = if self.mode { 6 } else { 1 };
            let feedback = (self.lfsr & 1) ^ ((self.lfsr >> tap) & 1);
            self.lfsr = (self.lfsr >> 1) | (feedback << 14);
        } else {
            self.timer -= 1;
        }
    }

    fn clock_length(&mut self) {
        if !self.length_halt && self.length > 0 {
            self.length -= 1;
        }
    }

    const fn sample(&self) -> u8 {
        if !self.enabled || self.length == 0 || (self.lfsr & 1) != 0 {
            0
        } else {
            self.envelope.output()
        }
    }

    fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&[
            u8::from(self.enabled),
            u8::from(self.length_halt),
            self.length,
            u8::from(self.mode),
        ]);
        out.extend_from_slice(&self.timer_period.to_le_bytes());
        out.extend_from_slice(&self.timer.to_le_bytes());
        out.extend_from_slice(&self.lfsr.to_le_bytes());
        self.envelope.encode(out);
    }

    fn decode(&mut self, data: &[u8], pos: &mut usize) -> Result<(), PlatformError> {
        let s = take_slice(data, pos, 4)?;
        self.enabled = s[0] != 0;
        self.length_halt = s[1] != 0;
        self.length = s[2];
        self.mode = s[3] != 0;
        self.timer_period = take_u16(data, pos)?;
        self.timer = take_u16(data, pos)?;
        self.lfsr = take_u16(data, pos)?.max(1);
        self.envelope.decode(data, pos)
    }
}

/// Ricoh 2A03 APU synthesizer producing deterministic 48 kHz mono `i16` PCM.
#[derive(Debug, Clone)]
pub(crate) struct NesApu {
    pulse1: PulseChannel,
    pulse2: PulseChannel,
    triangle: TriangleChannel,
    noise: NoiseChannel,
    frame_mode_5: bool,
    irq_inhibit: bool,
    frame_irq: bool,
    frame_cycle: u32,
    odd_cycle: bool,
    sample_acc: u64,
    audio_buf: Vec<i16>,
}

impl Default for NesApu {
    fn default() -> Self {
        Self::new()
    }
}

impl NesApu {
    pub(crate) fn new() -> Self {
        Self {
            pulse1: PulseChannel::new(true),
            pulse2: PulseChannel::new(false),
            triangle: TriangleChannel::default(),
            noise: NoiseChannel::default(),
            frame_mode_5: false,
            irq_inhibit: false,
            frame_irq: false,
            frame_cycle: 0,
            odd_cycle: false,
            sample_acc: 0,
            audio_buf: Vec::new(),
        }
    }

    pub(crate) fn reset(&mut self) {
        self.pulse1 = PulseChannel::new(true);
        self.pulse2 = PulseChannel::new(false);
        self.triangle = TriangleChannel::default();
        self.noise = NoiseChannel::default();
        self.frame_mode_5 = false;
        self.irq_inhibit = false;
        self.frame_irq = false;
        self.frame_cycle = 0;
        self.odd_cycle = false;
        self.sample_acc = 0;
        self.audio_buf.clear();
    }

    pub(crate) const fn irq_pending(&self) -> bool {
        self.frame_irq && !self.irq_inhibit
    }

    pub(crate) fn read_status(&mut self) -> u8 {
        let mut status = 0u8;
        if self.pulse1.length > 0 {
            status |= 1 << 0;
        }
        if self.pulse2.length > 0 {
            status |= 1 << 1;
        }
        if self.triangle.length > 0 {
            status |= 1 << 2;
        }
        if self.noise.length > 0 {
            status |= 1 << 3;
        }
        if self.frame_irq {
            status |= 1 << 6;
        }
        self.frame_irq = false;
        status
    }

    pub(crate) fn write_reg(&mut self, addr: u16, val: u8) {
        match addr {
            0x4000..=0x4003 => write_pulse(&mut self.pulse1, addr - 0x4000, val),
            0x4004..=0x4007 => write_pulse(&mut self.pulse2, addr - 0x4004, val),
            0x4008 => {
                self.triangle.control = (val & 0x80) != 0;
                self.triangle.linear_reload_val = val & 0x7F;
            }
            0x400A => {
                self.triangle.timer_period = (self.triangle.timer_period & 0xFF00) | u16::from(val);
            }
            0x400B => {
                self.triangle.timer_period =
                    (self.triangle.timer_period & 0x00FF) | (u16::from(val & 0x07) << 8);
                if self.triangle.enabled {
                    self.triangle.length = LENGTH_TABLE[usize::from(val >> 3)];
                }
                self.triangle.linear_reload_flag = true;
            }
            0x400C => {
                self.noise.length_halt = (val & 0x20) != 0;
                self.noise.envelope.loop_flag = self.noise.length_halt;
                self.noise.envelope.constant = (val & 0x10) != 0;
                self.noise.envelope.volume = val & 0x0F;
            }
            0x400E => {
                self.noise.mode = (val & 0x80) != 0;
                self.noise.timer_period = NOISE_PERIODS[usize::from(val & 0x0F)];
            }
            0x400F => {
                if self.noise.enabled {
                    self.noise.length = LENGTH_TABLE[usize::from(val >> 3)];
                }
                self.noise.envelope.start = true;
            }
            0x4015 => {
                self.pulse1.enabled = (val & 1) != 0;
                if !self.pulse1.enabled {
                    self.pulse1.length = 0;
                }
                self.pulse2.enabled = (val & 2) != 0;
                if !self.pulse2.enabled {
                    self.pulse2.length = 0;
                }
                self.triangle.enabled = (val & 4) != 0;
                if !self.triangle.enabled {
                    self.triangle.length = 0;
                }
                self.noise.enabled = (val & 8) != 0;
                if !self.noise.enabled {
                    self.noise.length = 0;
                }
            }
            0x4017 => {
                self.frame_mode_5 = (val & 0x80) != 0;
                self.irq_inhibit = (val & 0x40) != 0;
                if self.irq_inhibit {
                    self.frame_irq = false;
                }
                self.frame_cycle = 0;
                if self.frame_mode_5 {
                    self.clock_quarter_frame();
                    self.clock_half_frame();
                }
            }
            _ => {}
        }
    }

    pub(crate) fn tick_cpu_cycles(&mut self, cycles: u32) {
        for _ in 0..cycles {
            self.triangle.clock_timer();
            self.odd_cycle = !self.odd_cycle;
            if !self.odd_cycle {
                self.pulse1.clock_timer();
                self.pulse2.clock_timer();
                self.noise.clock_timer();
            }
            self.frame_cycle += 1;
            if self.frame_mode_5 {
                match self.frame_cycle {
                    7_457 | 22_371 => self.clock_quarter_frame(),
                    14_913 => {
                        self.clock_quarter_frame();
                        self.clock_half_frame();
                    }
                    37_281 => {
                        self.clock_quarter_frame();
                        self.clock_half_frame();
                        self.frame_cycle = 0;
                    }
                    _ => {}
                }
            } else {
                match self.frame_cycle {
                    7_457 | 22_371 => self.clock_quarter_frame(),
                    14_913 => {
                        self.clock_quarter_frame();
                        self.clock_half_frame();
                    }
                    29_829 => {
                        self.clock_quarter_frame();
                        self.clock_half_frame();
                        if !self.irq_inhibit {
                            self.frame_irq = true;
                        }
                        self.frame_cycle = 0;
                    }
                    _ => {}
                }
            }

            self.sample_acc += AUDIO_HZ;
            while self.sample_acc >= CPU_CLOCK_HZ {
                self.sample_acc -= CPU_CLOCK_HZ;
                if self.audio_buf.len() < MAX_GDAU_SAMPLES {
                    self.audio_buf.push(self.mix_sample());
                }
            }
        }
    }

    fn clock_quarter_frame(&mut self) {
        self.pulse1.envelope.clock();
        self.pulse2.envelope.clock();
        self.triangle.clock_linear();
        self.noise.envelope.clock();
    }

    fn clock_half_frame(&mut self) {
        self.pulse1.clock_length();
        self.pulse1.clock_sweep();
        self.pulse2.clock_length();
        self.pulse2.clock_sweep();
        self.triangle.clock_length();
        self.noise.clock_length();
    }

    fn mix_sample(&self) -> i16 {
        let p = i32::from(self.pulse1.sample()) + i32::from(self.pulse2.sample());
        let t = i32::from(self.triangle.sample());
        let n = i32::from(self.noise.sample());
        // Integer approximation of the 2A03 mixer scaled into signed 16-bit PCM.
        let pulse_out = if p == 0 {
            0
        } else {
            (95_520 * p) / (8_128 + 100 * p)
        };
        let tnd_sum = 3 * t + 2 * n;
        let tnd_out = if tnd_sum == 0 {
            0
        } else {
            (163_670 * tnd_sum) / (24_329 + 100 * tnd_sum)
        };
        // Center pulse_out + tnd_out (0..~1600) cleanly into signed PCM.
        let combined = (pulse_out + tnd_out) * 18;
        combined.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
    }

    pub(crate) fn drain_audio(&mut self) -> Vec<i16> {
        core::mem::take(&mut self.audio_buf)
    }

    pub(crate) fn encode_state(&self, out: &mut Vec<u8>) {
        self.pulse1.encode(out);
        self.pulse2.encode(out);
        self.triangle.encode(out);
        self.noise.encode(out);
        out.extend_from_slice(&[
            u8::from(self.frame_mode_5),
            u8::from(self.irq_inhibit),
            u8::from(self.frame_irq),
            u8::from(self.odd_cycle),
        ]);
        out.extend_from_slice(&self.frame_cycle.to_le_bytes());
        out.extend_from_slice(&self.sample_acc.to_le_bytes());
    }

    pub(crate) fn decode_state(
        &mut self,
        data: &[u8],
        pos: &mut usize,
    ) -> Result<(), PlatformError> {
        self.pulse1.decode(data, pos)?;
        self.pulse2.decode(data, pos)?;
        self.triangle.decode(data, pos)?;
        self.noise.decode(data, pos)?;
        let frame_mode_5 = take_u8(data, pos)? != 0;
        let irq_inhibit = take_u8(data, pos)? != 0;
        let frame_irq = take_u8(data, pos)? != 0;
        let odd_cycle = take_u8(data, pos)? != 0;
        let frame_cycle = take_u32(data, pos)?;
        let sample_acc = take_u64(data, pos)?;
        let max_frame_cycle = if frame_mode_5 { 37_281 } else { 29_829 };
        if frame_cycle >= max_frame_cycle {
            return Err(PlatformError::InvalidSnapshot(
                "invalid NES APU frame cycle",
            ));
        }
        if sample_acc >= CPU_CLOCK_HZ {
            return Err(PlatformError::InvalidSnapshot(
                "invalid NES APU sample accumulator",
            ));
        }
        self.frame_mode_5 = frame_mode_5;
        self.irq_inhibit = irq_inhibit;
        self.frame_irq = frame_irq;
        self.odd_cycle = odd_cycle;
        self.frame_cycle = frame_cycle;
        self.sample_acc = sample_acc;
        self.audio_buf.clear();
        Ok(())
    }
}

fn write_pulse(ch: &mut PulseChannel, reg: u16, val: u8) {
    match reg {
        0 => {
            ch.duty = val >> 6;
            ch.length_halt = (val & 0x20) != 0;
            ch.envelope.loop_flag = ch.length_halt;
            ch.envelope.constant = (val & 0x10) != 0;
            ch.envelope.volume = val & 0x0F;
        }
        1 => {
            ch.sweep_enabled = (val & 0x80) != 0;
            ch.sweep_period = (val >> 4) & 0x07;
            ch.sweep_negate = (val & 0x08) != 0;
            ch.sweep_shift = val & 0x07;
            ch.sweep_reload = true;
        }
        2 => {
            ch.timer_period = (ch.timer_period & 0xFF00) | u16::from(val);
        }
        _ => {
            ch.timer_period = (ch.timer_period & 0x00FF) | (u16::from(val & 0x07) << 8);
            if ch.enabled {
                ch.length = LENGTH_TABLE[usize::from(val >> 3)];
            }
            ch.seq_pos = 0;
            ch.envelope.start = true;
        }
    }
}
