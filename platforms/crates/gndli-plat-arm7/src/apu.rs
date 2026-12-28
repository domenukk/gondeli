// SPDX-License-Identifier: MIT OR Apache-2.0
//! Game Boy Advance APU (PSG channels 1-4 + Direct Sound FIFO A/B, 32,768 Hz PCM).

use alloc::vec::Vec;
use gndli_plat_sdk::{MAX_GDAU_SAMPLES, PlatformError};

use crate::state::{StateReader, StateWriter};

/// Exact CPU cycles per 32,768 Hz output sample (`16_777_216 / 32_768`).
pub const CYCLES_PER_SAMPLE: u32 = 512;
const FIFO_CAPACITY: usize = 32;
const DUTY_TABLE: [[u8; 8]; 4] = [
    [0, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 0, 0, 0, 1, 1, 1],
    [0, 1, 1, 1, 1, 1, 1, 0],
];
const NOISE_DIVISORS: [u32; 8] = [8, 16, 32, 48, 64, 80, 96, 112];
const MAX_PULSE_PERIOD: u32 = 2048 * 16;
const MAX_WAVE_PERIOD: u32 = 2048 * 8;
const MAX_NOISE_PERIOD: u32 = (NOISE_DIVISORS[7] << 15) * 4;

/// Direct Sound FIFO refill requests raised on timer overflow.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FifoDmaRequests {
    /// `true` when FIFO A dropped to 16 or fewer bytes and wants a DMA1 refill.
    pub fifo_a: bool,
    /// `true` when FIFO B dropped to 16 or fewer bytes and wants a DMA2 refill.
    pub fifo_b: bool,
}

#[derive(Debug, Clone, Default)]
struct PulseChannel {
    enabled: bool,
    dac_on: bool,
    sweep_period: u8,
    sweep_neg: bool,
    sweep_shift: u8,
    sweep_timer: u8,
    sweep_shadow: u16,
    sweep_enabled: bool,
    duty: u8,
    duty_step: u8,
    length: u16,
    length_en: bool,
    init_vol: u8,
    env_inc: bool,
    env_period: u8,
    env_timer: u8,
    volume: u8,
    freq: u16,
    timer: u32,
}

impl PulseChannel {
    fn period_cycles(&self) -> u32 {
        (2048 - u32::from(self.freq & 0x7FF)).max(1) * 16
    }

    fn step_512(&mut self) {
        if !self.enabled {
            return;
        }
        let period = u64::from(self.period_cycles());
        let total = u64::from(self.timer) + u64::from(CYCLES_PER_SAMPLE);
        let adv = (total / period) as u32;
        self.timer = (total % period) as u32;
        self.duty_step = ((u32::from(self.duty_step) + adv) & 7) as u8;
    }

    fn clock_length(&mut self) {
        if self.length_en && self.length > 0 {
            self.length -= 1;
            if self.length == 0 {
                self.enabled = false;
            }
        }
    }

    fn clock_envelope(&mut self) {
        if !self.enabled || self.env_period == 0 {
            return;
        }
        if self.env_timer > 0 {
            self.env_timer -= 1;
        }
        if self.env_timer == 0 {
            self.env_timer = self.env_period;
            if self.env_inc && self.volume < 15 {
                self.volume += 1;
            } else if !self.env_inc && self.volume > 0 {
                self.volume -= 1;
            }
        }
    }

    fn clock_sweep(&mut self) {
        if !self.sweep_enabled {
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
            if self.sweep_period > 0 {
                let delta = self.sweep_shadow >> self.sweep_shift;
                let next = if self.sweep_neg {
                    self.sweep_shadow.wrapping_sub(delta)
                } else {
                    self.sweep_shadow.wrapping_add(delta)
                };
                if next > 2047 {
                    self.enabled = false;
                } else if self.sweep_shift > 0 {
                    self.sweep_shadow = next;
                    self.freq = next;
                }
            }
        }
    }

    fn trigger(&mut self, has_sweep: bool) {
        self.enabled = self.dac_on;
        if self.length == 0 {
            self.length = 64;
        }
        self.timer = 0;
        self.volume = self.init_vol;
        self.env_timer = self.env_period;
        if has_sweep {
            self.sweep_shadow = self.freq;
            self.sweep_timer = if self.sweep_period == 0 {
                8
            } else {
                self.sweep_period
            };
            self.sweep_enabled = self.sweep_period != 0 || self.sweep_shift != 0;
        }
    }

    fn output(&self) -> i32 {
        if !self.enabled || !self.dac_on {
            return 0;
        }
        let high = DUTY_TABLE[usize::from(self.duty & 3)][usize::from(self.duty_step & 7)] != 0;
        if high {
            i32::from(self.volume)
        } else {
            -i32::from(self.volume)
        }
    }
}

#[derive(Debug, Clone, Default)]
struct WaveChannel {
    enabled: bool,
    dac_on: bool,
    bank_mode_64: bool,
    bank_select: u8,
    length: u16,
    length_en: bool,
    vol_code: u8,
    force_vol: bool,
    freq: u16,
    pos: u8,
    timer: u32,
    ram: [[u8; 16]; 2],
}

impl WaveChannel {
    fn period_cycles(&self) -> u32 {
        (2048 - u32::from(self.freq & 0x7FF)).max(1) * 8
    }

    fn step_512(&mut self) {
        if !self.enabled || !self.dac_on {
            return;
        }
        let period = u64::from(self.period_cycles());
        let total = u64::from(self.timer) + u64::from(CYCLES_PER_SAMPLE);
        let adv = (total / period) as u32;
        self.timer = (total % period) as u32;
        let mask = if self.bank_mode_64 { 63 } else { 31 };
        self.pos = ((u32::from(self.pos) + adv) & mask) as u8;
    }

    fn clock_length(&mut self) {
        if self.length_en && self.length > 0 {
            self.length -= 1;
            if self.length == 0 {
                self.enabled = false;
            }
        }
    }

    fn trigger(&mut self) {
        self.enabled = self.dac_on;
        if self.length == 0 {
            self.length = 256;
        }
        self.pos = 0;
        self.timer = 0;
    }

    fn output(&self) -> i32 {
        if !self.enabled || !self.dac_on {
            return 0;
        }
        let bank = if self.bank_mode_64 {
            usize::from(self.pos >> 5) & 1
        } else {
            usize::from(self.bank_select & 1)
        };
        let byte = self.ram[bank][usize::from((self.pos >> 1) & 15)];
        let raw = if (self.pos & 1) == 0 {
            byte >> 4
        } else {
            byte & 0xF
        };
        let scaled = if self.force_vol {
            (i32::from(raw) * 3) / 4
        } else {
            match self.vol_code & 3 {
                1 => i32::from(raw),
                2 => i32::from(raw) >> 1,
                3 => i32::from(raw) >> 2,
                _ => 0,
            }
        };
        scaled * 2 - 15
    }
}

#[derive(Debug, Clone)]
struct NoiseChannel {
    enabled: bool,
    dac_on: bool,
    length: u16,
    length_en: bool,
    init_vol: u8,
    env_inc: bool,
    env_period: u8,
    env_timer: u8,
    volume: u8,
    div_code: u8,
    width_7: bool,
    shift_freq: u8,
    lfsr: u16,
    timer: u32,
}

impl Default for NoiseChannel {
    fn default() -> Self {
        Self {
            enabled: false,
            dac_on: false,
            length: 0,
            length_en: false,
            init_vol: 0,
            env_inc: false,
            env_period: 0,
            env_timer: 0,
            volume: 0,
            div_code: 0,
            width_7: false,
            shift_freq: 0,
            lfsr: 0x7FFF,
            timer: 0,
        }
    }
}

impl NoiseChannel {
    fn period_cycles(&self) -> u32 {
        let divisor = NOISE_DIVISORS[usize::from(self.div_code & 7)];
        let shift = u32::from(self.shift_freq & 0xF).min(15);
        (divisor << shift).saturating_mul(4).max(16)
    }

    fn step_512(&mut self) {
        if !self.enabled || !self.dac_on {
            return;
        }
        let period = u64::from(self.period_cycles());
        let total = u64::from(self.timer) + u64::from(CYCLES_PER_SAMPLE);
        let steps = (total / period).min(32);
        self.timer = (total % period) as u32;
        for _ in 0..steps {
            let xor = (self.lfsr & 1) ^ ((self.lfsr >> 1) & 1);
            self.lfsr = (self.lfsr >> 1) | (xor << 14);
            if self.width_7 {
                self.lfsr = (self.lfsr & !(1 << 6)) | (xor << 6);
            }
        }
    }

    fn clock_length(&mut self) {
        if self.length_en && self.length > 0 {
            self.length -= 1;
            if self.length == 0 {
                self.enabled = false;
            }
        }
    }

    fn clock_envelope(&mut self) {
        if !self.enabled || self.env_period == 0 {
            return;
        }
        if self.env_timer > 0 {
            self.env_timer -= 1;
        }
        if self.env_timer == 0 {
            self.env_timer = self.env_period;
            if self.env_inc && self.volume < 15 {
                self.volume += 1;
            } else if !self.env_inc && self.volume > 0 {
                self.volume -= 1;
            }
        }
    }

    fn trigger(&mut self) {
        self.enabled = self.dac_on;
        if self.length == 0 {
            self.length = 64;
        }
        self.timer = 0;
        self.volume = self.init_vol;
        self.env_timer = self.env_period;
        self.lfsr = 0x7FFF;
    }

    fn output(&self) -> i32 {
        if !self.enabled || !self.dac_on {
            return 0;
        }
        if (self.lfsr & 1) == 0 {
            i32::from(self.volume)
        } else {
            -i32::from(self.volume)
        }
    }
}

#[derive(Debug, Clone)]
struct SoundFifo {
    buf: [i8; FIFO_CAPACITY],
    read_pos: u8,
    write_pos: u8,
    len: u8,
    current: i8,
}

impl Default for SoundFifo {
    fn default() -> Self {
        Self {
            buf: [0; FIFO_CAPACITY],
            read_pos: 0,
            write_pos: 0,
            len: 0,
            current: 0,
        }
    }
}

impl SoundFifo {
    fn clear(&mut self) {
        self.read_pos = 0;
        self.write_pos = 0;
        self.len = 0;
        self.current = 0;
    }

    fn push(&mut self, byte: u8) {
        if usize::from(self.len) >= FIFO_CAPACITY {
            return;
        }
        self.buf[usize::from(self.write_pos)] = byte as i8;
        self.write_pos = (self.write_pos + 1) & 31;
        self.len += 1;
    }

    fn pop(&mut self) {
        if self.len > 0 {
            self.current = self.buf[usize::from(self.read_pos)];
            self.read_pos = (self.read_pos + 1) & 31;
            self.len -= 1;
        }
    }
}

/// GBA Audio Processing Unit state and 32,768 Hz mono `i16` sample buffer.
#[derive(Debug, Clone)]
pub struct Apu {
    ch1: PulseChannel,
    ch2: PulseChannel,
    ch3: WaveChannel,
    ch4: NoiseChannel,
    fifo_a: SoundFifo,
    fifo_b: SoundFifo,
    /// `SOUNDCNT_L` (`0x0400_0080`).
    pub soundcnt_l: u16,
    /// `SOUNDCNT_H` (`0x0400_0082`).
    pub soundcnt_h: u16,
    /// Master enable bit of `SOUNDCNT_X` (`0x0400_0084`, bit 7).
    pub master_enable: bool,
    /// `SOUNDBIAS` (`0x0400_0088`).
    pub soundbias: u16,
    regs: [u16; 0x20],
    sample_accum: u32,
    frame_seq_div: u8,
    frame_seq_step: u8,
    samples: Vec<i16>,
}

impl Default for Apu {
    fn default() -> Self {
        Self::new()
    }
}

impl Apu {
    /// Creates a new GBA APU with post-boot default `SOUNDBIAS = 0x0200`.
    #[must_use]
    pub fn new() -> Self {
        let mut apu = Self {
            ch1: PulseChannel::default(),
            ch2: PulseChannel::default(),
            ch3: WaveChannel::default(),
            ch4: NoiseChannel::default(),
            fifo_a: SoundFifo::default(),
            fifo_b: SoundFifo::default(),
            soundcnt_l: 0,
            soundcnt_h: 0,
            master_enable: false,
            soundbias: 0x0200,
            regs: [0; 0x20],
            sample_accum: 0,
            frame_seq_div: 0,
            frame_seq_step: 0,
            samples: Vec::new(),
        };
        apu.reset();
        apu
    }

    /// Resets the APU to initial post-boot state.
    pub fn reset(&mut self) {
        self.ch1 = PulseChannel::default();
        self.ch2 = PulseChannel::default();
        self.ch3 = WaveChannel::default();
        self.ch4 = NoiseChannel::default();
        self.fifo_a.clear();
        self.fifo_b.clear();
        self.soundcnt_l = 0;
        self.soundcnt_h = 0;
        self.master_enable = false;
        self.soundbias = 0x0200;
        self.regs = [0; 0x20];
        self.sample_accum = 0;
        self.frame_seq_div = 0;
        self.frame_seq_step = 0;
        self.samples.clear();
    }

    /// Drains all buffered 32,768 Hz mono `i16` PCM samples.
    pub fn drain_samples(&mut self) -> Vec<i16> {
        core::mem::take(&mut self.samples)
    }

    /// Advances the APU by `cycles` CPU cycles using an exact 512-cycle integer accumulator.
    pub fn step(&mut self, cycles: u32) {
        self.sample_accum = self.sample_accum.wrapping_add(cycles);
        while self.sample_accum >= CYCLES_PER_SAMPLE {
            self.sample_accum -= CYCLES_PER_SAMPLE;
            if self.master_enable {
                self.ch1.step_512();
                self.ch2.step_512();
                self.ch3.step_512();
                self.ch4.step_512();
                self.frame_seq_div += 1;
                if self.frame_seq_div >= 64 {
                    self.frame_seq_div = 0;
                    self.clock_frame_sequencer();
                }
            }
            if self.samples.len() < MAX_GDAU_SAMPLES {
                self.samples.push(self.mix_sample());
            }
        }
    }

    /// Handles timer `timer_idx` (`0` or `1`) overflowing `count` times.
    pub fn on_timer_overflow(&mut self, timer_idx: usize, count: u32) -> FifoDmaRequests {
        let mut req = FifoDmaRequests::default();
        if count == 0 || !self.master_enable || timer_idx > 1 {
            return req;
        }
        let fifo_a_timer = usize::from((self.soundcnt_h >> 10) & 1);
        let fifo_a_en = (self.soundcnt_h & 0x0300) != 0;
        if fifo_a_en && fifo_a_timer == timer_idx {
            let pops = count.min(FIFO_CAPACITY as u32);
            for _ in 0..pops {
                self.fifo_a.pop();
            }
            if self.fifo_a.len <= 16 {
                req.fifo_a = true;
            }
        }
        let fifo_b_timer = usize::from((self.soundcnt_h >> 14) & 1);
        let fifo_b_en = (self.soundcnt_h & 0x3000) != 0;
        if fifo_b_en && fifo_b_timer == timer_idx {
            let pops = count.min(FIFO_CAPACITY as u32);
            for _ in 0..pops {
                self.fifo_b.pop();
            }
            if self.fifo_b.len <= 16 {
                req.fifo_b = true;
            }
        }
        req
    }

    /// Pushes a byte into `FIFO_A` (`0x0400_00A0..=0x0400_00A3`).
    pub fn push_fifo_a(&mut self, byte: u8) {
        self.fifo_a.push(byte);
    }

    /// Pushes a byte into `FIFO_B` (`0x0400_00A4..=0x0400_00A7`).
    pub fn push_fifo_b(&mut self, byte: u8) {
        self.fifo_b.push(byte);
    }

    /// Reads an APU I/O register halfword (`offset` in `0x060..0x0A0`).
    #[must_use]
    pub fn read_io16(&self, offset: u32) -> u16 {
        match offset {
            0x080 => self.soundcnt_l,
            0x082 => self.soundcnt_h,
            0x084 => {
                let mut v = if self.master_enable { 0x80u16 } else { 0 };
                if self.ch1.enabled {
                    v |= 1 << 0;
                }
                if self.ch2.enabled {
                    v |= 1 << 1;
                }
                if self.ch3.enabled {
                    v |= 1 << 2;
                }
                if self.ch4.enabled {
                    v |= 1 << 3;
                }
                v
            }
            0x088 => self.soundbias,
            0x090..=0x09E => {
                let bank = usize::from((self.ch3.bank_select ^ 1) & 1);
                let idx = (offset - 0x090) as usize;
                u16::from_le_bytes([self.ch3.ram[bank][idx], self.ch3.ram[bank][idx + 1]])
            }
            0x060..=0x07E => self.regs[((offset - 0x060) >> 1) as usize],
            _ => 0,
        }
    }

    /// Writes an APU I/O register halfword (`offset` in `0x060..0x0A0`).
    pub fn write_io16(&mut self, offset: u32, val: u16) {
        if offset == 0x084 {
            let enable = (val & 0x80) != 0;
            if !enable && self.master_enable {
                self.ch1 = PulseChannel::default();
                self.ch2 = PulseChannel::default();
                self.ch3.enabled = false;
                self.ch4 = NoiseChannel::default();
                self.soundcnt_l = 0;
                self.regs = [0; 0x20];
            }
            self.master_enable = enable;
            return;
        }
        if offset == 0x088 {
            self.soundbias = val & 0xC3FE;
            return;
        }
        if offset == 0x082 {
            self.soundcnt_h = val & 0x770F;
            if (val & (1 << 11)) != 0 {
                self.fifo_a.clear();
            }
            if (val & (1 << 15)) != 0 {
                self.fifo_b.clear();
            }
            return;
        }
        if (0x090..=0x09E).contains(&offset) {
            let bank = usize::from((self.ch3.bank_select ^ 1) & 1);
            let idx = (offset - 0x090) as usize;
            let bytes = val.to_le_bytes();
            self.ch3.ram[bank][idx] = bytes[0];
            self.ch3.ram[bank][idx + 1] = bytes[1];
            return;
        }
        if !self.master_enable {
            return;
        }
        if (0x060..=0x07E).contains(&offset) {
            self.regs[((offset - 0x060) >> 1) as usize] = val;
        }
        match offset {
            0x060 => {
                self.ch1.sweep_shift = (val & 7) as u8;
                self.ch1.sweep_neg = (val & 8) != 0;
                self.ch1.sweep_period = ((val >> 4) & 7) as u8;
            }
            0x062 => write_pulse_len_env(&mut self.ch1, val),
            0x064 => write_pulse_freq(&mut self.ch1, val, true),
            0x068 => write_pulse_len_env(&mut self.ch2, val),
            0x06C => write_pulse_freq(&mut self.ch2, val, false),
            0x070 => {
                self.ch3.bank_mode_64 = (val & (1 << 5)) != 0;
                self.ch3.bank_select = ((val >> 6) & 1) as u8;
                self.ch3.dac_on = (val & (1 << 7)) != 0;
                if !self.ch3.dac_on {
                    self.ch3.enabled = false;
                }
            }
            0x072 => {
                self.ch3.length = 256 - (val & 0xFF);
                self.ch3.vol_code = ((val >> 13) & 3) as u8;
                self.ch3.force_vol = (val & (1 << 15)) != 0;
            }
            0x074 => {
                self.ch3.freq = val & 0x7FF;
                self.ch3.length_en = (val & (1 << 14)) != 0;
                if (val & (1 << 15)) != 0 {
                    self.ch3.trigger();
                }
            }
            0x078 => {
                self.ch4.length = 64 - (val & 0x3F);
                self.ch4.env_period = ((val >> 8) & 7) as u8;
                self.ch4.env_inc = (val & (1 << 11)) != 0;
                self.ch4.init_vol = ((val >> 12) & 0xF) as u8;
                self.ch4.dac_on = (val & 0xF800) != 0;
                if !self.ch4.dac_on {
                    self.ch4.enabled = false;
                }
            }
            0x07C => {
                self.ch4.div_code = (val & 7) as u8;
                self.ch4.width_7 = (val & 8) != 0;
                self.ch4.shift_freq = ((val >> 4) & 0xF) as u8;
                self.ch4.length_en = (val & (1 << 14)) != 0;
                if (val & (1 << 15)) != 0 {
                    self.ch4.trigger();
                }
            }
            0x080 => self.soundcnt_l = val & 0xFF77,
            _ => {}
        }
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
            self.ch1.clock_envelope();
            self.ch2.clock_envelope();
            self.ch4.clock_envelope();
        }
        self.frame_seq_step = (self.frame_seq_step + 1) & 7;
    }

    fn mix_sample(&self) -> i16 {
        if !self.master_enable {
            return 0;
        }
        let c1 = self.ch1.output();
        let c2 = self.ch2.output();
        let c3 = self.ch3.output();
        let c4 = self.ch4.output();
        let enables = self.soundcnt_l >> 8;
        let psg_r = (if (enables & 0x01) != 0 { c1 } else { 0 })
            + (if (enables & 0x02) != 0 { c2 } else { 0 })
            + (if (enables & 0x04) != 0 { c3 } else { 0 })
            + (if (enables & 0x08) != 0 { c4 } else { 0 });
        let psg_l = (if (enables & 0x10) != 0 { c1 } else { 0 })
            + (if (enables & 0x20) != 0 { c2 } else { 0 })
            + (if (enables & 0x40) != 0 { c3 } else { 0 })
            + (if (enables & 0x80) != 0 { c4 } else { 0 });
        let vol_r = i32::from((self.soundcnt_l & 7) + 1);
        let vol_l = i32::from(((self.soundcnt_l >> 4) & 7) + 1);
        let psg_shift = match self.soundcnt_h & 3 {
            0 => 2,
            1 => 1,
            _ => 0,
        };
        let mut right = (psg_r * vol_r) >> psg_shift;
        let mut left = (psg_l * vol_l) >> psg_shift;

        let fa = i32::from(self.fifo_a.current) << if (self.soundcnt_h & 4) != 0 { 2 } else { 1 };
        let fb = i32::from(self.fifo_b.current) << if (self.soundcnt_h & 8) != 0 { 2 } else { 1 };
        if (self.soundcnt_h & (1 << 8)) != 0 {
            right += fa;
        }
        if (self.soundcnt_h & (1 << 9)) != 0 {
            left += fa;
        }
        if (self.soundcnt_h & (1 << 12)) != 0 {
            right += fb;
        }
        if (self.soundcnt_h & (1 << 13)) != 0 {
            left += fb;
        }

        let mono = (left + right) * 12;
        mono.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
    }

    /// Serializes APU state and buffered samples into `w`.
    pub fn write_state(&self, w: &mut StateWriter) {
        write_pulse(&self.ch1, w);
        write_pulse(&self.ch2, w);
        w.push_bool(self.ch3.enabled);
        w.push_bool(self.ch3.dac_on);
        w.push_bool(self.ch3.bank_mode_64);
        w.push_u8(self.ch3.bank_select);
        w.push_u16(self.ch3.length);
        w.push_bool(self.ch3.length_en);
        w.push_u8(self.ch3.vol_code);
        w.push_bool(self.ch3.force_vol);
        w.push_u16(self.ch3.freq);
        w.push_u8(self.ch3.pos);
        w.push_u32(self.ch3.timer);
        w.push_bytes(&self.ch3.ram[0]);
        w.push_bytes(&self.ch3.ram[1]);

        w.push_bool(self.ch4.enabled);
        w.push_bool(self.ch4.dac_on);
        w.push_u16(self.ch4.length);
        w.push_bool(self.ch4.length_en);
        w.push_u8(self.ch4.init_vol);
        w.push_bool(self.ch4.env_inc);
        w.push_u8(self.ch4.env_period);
        w.push_u8(self.ch4.env_timer);
        w.push_u8(self.ch4.volume);
        w.push_u8(self.ch4.div_code);
        w.push_bool(self.ch4.width_7);
        w.push_u8(self.ch4.shift_freq);
        w.push_u16(self.ch4.lfsr);
        w.push_u32(self.ch4.timer);

        write_fifo(&self.fifo_a, w);
        write_fifo(&self.fifo_b, w);
        w.push_u16(self.soundcnt_l);
        w.push_u16(self.soundcnt_h);
        w.push_bool(self.master_enable);
        w.push_u16(self.soundbias);
        for &reg in &self.regs {
            w.push_u16(reg);
        }
        w.push_u32(self.sample_accum);
        w.push_u8(self.frame_seq_div);
        w.push_u8(self.frame_seq_step);
        w.push_u32(self.samples.len() as u32);
        for &s in &self.samples {
            w.push_u16(s as u16);
        }
    }

    /// Restores APU state from `r`.
    pub fn read_state(&mut self, r: &mut StateReader<'_>) -> Result<(), PlatformError> {
        let ch1 = read_pulse(r)?;
        let ch2 = read_pulse(r)?;
        let mut ch3 = WaveChannel {
            enabled: r.read_bool()?,
            dac_on: r.read_bool()?,
            bank_mode_64: r.read_bool()?,
            bank_select: r.read_u8()? & 1,
            length: r.read_u16()?,
            length_en: r.read_bool()?,
            vol_code: r.read_u8()? & 3,
            force_vol: r.read_bool()?,
            freq: r.read_u16()? & 0x7FF,
            pos: r.read_u8()? & 63,
            timer: r.read_u32()?,
            ram: [[0; 16]; 2],
        };
        r.read_into(&mut ch3.ram[0])?;
        r.read_into(&mut ch3.ram[1])?;
        if ch3.timer >= MAX_WAVE_PERIOD {
            return Err(PlatformError::InvalidSnapshot("invalid APU wave timer"));
        }

        let ch4 = NoiseChannel {
            enabled: r.read_bool()?,
            dac_on: r.read_bool()?,
            length: r.read_u16()?,
            length_en: r.read_bool()?,
            init_vol: r.read_u8()? & 0xF,
            env_inc: r.read_bool()?,
            env_period: r.read_u8()? & 7,
            env_timer: r.read_u8()?,
            volume: r.read_u8()? & 0xF,
            div_code: r.read_u8()? & 7,
            width_7: r.read_bool()?,
            shift_freq: r.read_u8()? & 0xF,
            lfsr: r.read_u16()?,
            timer: r.read_u32()?,
        };
        if ch4.timer >= MAX_NOISE_PERIOD {
            return Err(PlatformError::InvalidSnapshot("invalid APU noise timer"));
        }

        let fifo_a = read_fifo(r)?;
        let fifo_b = read_fifo(r)?;
        let soundcnt_l = r.read_u16()?;
        let soundcnt_h = r.read_u16()?;
        let master_enable = r.read_bool()?;
        let soundbias = r.read_u16()?;
        let mut regs = [0u16; 0x20];
        for slot in &mut regs {
            *slot = r.read_u16()?;
        }
        let sample_accum = r.read_u32()?;
        if sample_accum >= CYCLES_PER_SAMPLE {
            return Err(PlatformError::InvalidSnapshot(
                "invalid APU sample accumulator",
            ));
        }
        let frame_seq_div = r.read_u8()?;
        if frame_seq_div >= 64 {
            return Err(PlatformError::InvalidSnapshot(
                "invalid APU frame sequencer divider",
            ));
        }
        let frame_seq_step = r.read_u8()? & 7;
        let sample_count = r.read_u32()? as usize;
        if sample_count > MAX_GDAU_SAMPLES {
            return Err(PlatformError::InvalidSnapshot("APU sample count overflow"));
        }
        let mut samples = Vec::with_capacity(sample_count);
        for _ in 0..sample_count {
            samples.push(r.read_u16()? as i16);
        }

        self.ch1 = ch1;
        self.ch2 = ch2;
        self.ch3 = ch3;
        self.ch4 = ch4;
        self.fifo_a = fifo_a;
        self.fifo_b = fifo_b;
        self.soundcnt_l = soundcnt_l;
        self.soundcnt_h = soundcnt_h;
        self.master_enable = master_enable;
        self.soundbias = soundbias;
        self.regs = regs;
        self.sample_accum = sample_accum;
        self.frame_seq_div = frame_seq_div;
        self.frame_seq_step = frame_seq_step;
        self.samples = samples;
        Ok(())
    }
}

fn write_pulse_len_env(ch: &mut PulseChannel, val: u16) {
    ch.length = 64 - (val & 0x3F);
    ch.duty = ((val >> 6) & 3) as u8;
    ch.env_period = ((val >> 8) & 7) as u8;
    ch.env_inc = (val & (1 << 11)) != 0;
    ch.init_vol = ((val >> 12) & 0xF) as u8;
    ch.dac_on = (val & 0xF800) != 0;
    if !ch.dac_on {
        ch.enabled = false;
    }
}

fn write_pulse_freq(ch: &mut PulseChannel, val: u16, has_sweep: bool) {
    ch.freq = val & 0x7FF;
    ch.length_en = (val & (1 << 14)) != 0;
    if (val & (1 << 15)) != 0 {
        ch.trigger(has_sweep);
    }
}

fn write_pulse(ch: &PulseChannel, w: &mut StateWriter) {
    w.push_bool(ch.enabled);
    w.push_bool(ch.dac_on);
    w.push_u8(ch.sweep_period);
    w.push_bool(ch.sweep_neg);
    w.push_u8(ch.sweep_shift);
    w.push_u8(ch.sweep_timer);
    w.push_u16(ch.sweep_shadow);
    w.push_bool(ch.sweep_enabled);
    w.push_u8(ch.duty);
    w.push_u8(ch.duty_step);
    w.push_u16(ch.length);
    w.push_bool(ch.length_en);
    w.push_u8(ch.init_vol);
    w.push_bool(ch.env_inc);
    w.push_u8(ch.env_period);
    w.push_u8(ch.env_timer);
    w.push_u8(ch.volume);
    w.push_u16(ch.freq);
    w.push_u32(ch.timer);
}

fn read_pulse(r: &mut StateReader<'_>) -> Result<PulseChannel, PlatformError> {
    let ch = PulseChannel {
        enabled: r.read_bool()?,
        dac_on: r.read_bool()?,
        sweep_period: r.read_u8()? & 7,
        sweep_neg: r.read_bool()?,
        sweep_shift: r.read_u8()? & 7,
        sweep_timer: r.read_u8()?,
        sweep_shadow: r.read_u16()? & 0x7FF,
        sweep_enabled: r.read_bool()?,
        duty: r.read_u8()? & 3,
        duty_step: r.read_u8()? & 7,
        length: r.read_u16()?,
        length_en: r.read_bool()?,
        init_vol: r.read_u8()? & 0xF,
        env_inc: r.read_bool()?,
        env_period: r.read_u8()? & 7,
        env_timer: r.read_u8()?,
        volume: r.read_u8()? & 0xF,
        freq: r.read_u16()? & 0x7FF,
        timer: r.read_u32()?,
    };
    if ch.timer >= MAX_PULSE_PERIOD {
        return Err(PlatformError::InvalidSnapshot("invalid APU pulse timer"));
    }
    Ok(ch)
}

fn write_fifo(f: &SoundFifo, w: &mut StateWriter) {
    for &b in &f.buf {
        w.push_u8(b as u8);
    }
    w.push_u8(f.read_pos);
    w.push_u8(f.write_pos);
    w.push_u8(f.len);
    w.push_u8(f.current as u8);
}

fn read_fifo(r: &mut StateReader<'_>) -> Result<SoundFifo, PlatformError> {
    let mut raw = [0u8; FIFO_CAPACITY];
    r.read_into(&mut raw)?;
    let mut buf = [0i8; FIFO_CAPACITY];
    for (dst, &src) in buf.iter_mut().zip(raw.iter()) {
        *dst = src as i8;
    }
    let read_pos = r.read_u8()? & 31;
    let write_pos = r.read_u8()? & 31;
    let len = r.read_u8()?;
    if usize::from(len) > FIFO_CAPACITY {
        return Err(PlatformError::InvalidSnapshot("invalid FIFO length"));
    }
    let current = r.read_u8()? as i8;
    Ok(SoundFifo {
        buf,
        read_pos,
        write_pos,
        len,
        current,
    })
}
