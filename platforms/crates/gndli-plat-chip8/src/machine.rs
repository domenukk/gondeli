// SPDX-License-Identifier: MIT OR Apache-2.0
//! CHIP-8 and SUPER-CHIP 1.1 machine state, opcode execution, audio, and snapshots.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;
use gndli_plat_sdk::{
    ButtonMask, CycleTable, PlatformError, PlatformId, PlatformMachine, PlatformSpec,
};

use crate::font::{BIG_FONT, BIG_FONT_BASE, FONT_BASE, SMALL_FONT};

/// Total addressable RAM in bytes (4 KiB).
pub const RAM_SIZE: usize = 4096;
/// Standard program load address (`0x200`).
pub const PROGRAM_BASE: usize = 0x200;
/// Maximum ROM size in bytes (`3,584`).
pub const MAX_ROM_SIZE: usize = RAM_SIZE - PROGRAM_BASE;
/// Snapshot format magic bytes (`GDC8`).
pub const SNAPSHOT_MAGIC: [u8; 4] = *b"GDC8";

const SNAPSHOT_VERSION: u8 = 1;
const SNAPSHOT_LEN: usize =
    4 + 1 + 1 + 1 + RAM_SIZE + 16 + 2 + 2 + 1 + 32 + 1 + 1 + 2 + 1 + 1 + 1024 + 8 + 4 + 8 + 4;

const MAX_W: usize = 128;
const MAX_H: usize = 64;
const LORES_W: usize = 64;
const LORES_H: usize = 32;
const DEFAULT_RNG_SEED: u32 = 0x6D2B_79F5;
const AUDIO_RATE: u32 = 48_000;
const SAMPLES_PER_FRAME: usize = 800; // 48_000 / 60
const BEEP_HALF_PERIOD: u32 = AUDIO_RATE / (440 * 2);
const BEEP_AMPLITUDE: i16 = 6_000;
const ON_RGBA: [u8; 4] = [0xF2, 0xE8, 0xCF, 0xFF];
const OFF_RGBA: [u8; 4] = [0x14, 0x12, 0x10, 0xFF];

const fn build_cycle_table() -> CycleTable {
    let mut base = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        base[i] = match i >> 4 {
            0x0 => 12,
            0x1 => 3,
            0x2 => 4,
            0x3..=0x5 => 4,
            0x6..=0x7 => 2,
            0x8 => 3,
            0x9 => 4,
            0xA => 2,
            0xB => 4,
            0xC => 5,
            0xD => 16,
            0xE => 4,
            0xF => 8,
            _ => 2,
        };
        i += 1;
    }
    CycleTable::new(base, [0u8; 256])
}

/// Per-opcode-high-byte cycle cost table for CHIP-8 / SUPER-CHIP (non-flat).
pub const CYCLE_TABLE: CycleTable = build_cycle_table();

/// Configurable behavioral quirks distinguishing COSMAC VIP CHIP-8 and SUPER-CHIP 1.1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chip8Quirks {
    /// Reset `VF = 0` on `8XY1` (OR), `8XY2` (AND), and `8XY3` (XOR).
    pub vf_reset: bool,
    /// Increment `I` by `X + 1` on `FX55` and `FX65`.
    pub memory_inc_i: bool,
    /// Shift `VY` instead of `VX` on `8XY6` and `8XYE`.
    pub shift_uses_vy: bool,
    /// Use `V0` (`BNNN`) instead of `VX` (`BXNN`) on `0xB` jumps.
    pub jump_uses_v0: bool,
    /// Clip sprites at screen edges instead of wrapping around.
    pub clip_sprites: bool,
}

impl Chip8Quirks {
    /// Classic COSMAC VIP CHIP-8 quirk profile.
    #[must_use]
    pub const fn chip8() -> Self {
        Self {
            vf_reset: true,
            memory_inc_i: true,
            shift_uses_vy: true,
            jump_uses_v0: true,
            clip_sprites: true,
        }
    }

    /// Standard SUPER-CHIP 1.1 quirk profile.
    #[must_use]
    pub const fn superchip() -> Self {
        Self {
            vf_reset: false,
            memory_inc_i: false,
            shift_uses_vy: false,
            jump_uses_v0: false,
            clip_sprites: true,
        }
    }

    const fn to_byte(self) -> u8 {
        (self.vf_reset as u8)
            | ((self.memory_inc_i as u8) << 1)
            | ((self.shift_uses_vy as u8) << 2)
            | ((self.jump_uses_v0 as u8) << 3)
            | ((self.clip_sprites as u8) << 4)
    }

    const fn from_byte(b: u8) -> Self {
        Self {
            vf_reset: (b & 1) != 0,
            memory_inc_i: (b & 2) != 0,
            shift_uses_vy: (b & 4) != 0,
            jump_uses_v0: (b & 8) != 0,
            clip_sprites: (b & 16) != 0,
        }
    }
}

/// Deterministic CHIP-8 / SUPER-CHIP 1.1 emulator implementing [`PlatformMachine`].
#[derive(Debug, Clone)]
pub struct Chip8Machine {
    platform: PlatformId,
    superchip: bool,
    quirks: Chip8Quirks,
    rom: Vec<u8>,
    ram: [u8; RAM_SIZE],
    v: [u8; 16],
    i: u16,
    pc: u16,
    sp: u8,
    stack: [u16; 16],
    delay_timer: u8,
    sound_timer: u8,
    keypad: u16,
    waiting_key_reg: Option<u8>,
    halted: bool,
    hi_res: bool,
    pixels: [bool; MAX_W * MAX_H],
    rgba: Vec<u8>,
    rpl_flags: [u8; 8],
    rng_state: u32,
    total_cycles: u64,
    audio_phase: u32,
    audio_buf: Vec<i16>,
}

impl Chip8Machine {
    /// Creates a new CHIP-8 (64x32) machine with classic COSMAC VIP quirks.
    #[must_use]
    pub fn new_chip8() -> Self {
        Self::with_quirks(false, Chip8Quirks::chip8())
    }

    /// Creates a new SUPER-CHIP 1.1 (64x32 / 128x64) machine with SCHIP 1.1 quirks.
    #[must_use]
    pub fn new_superchip() -> Self {
        Self::with_quirks(true, Chip8Quirks::superchip())
    }

    /// Creates a new machine with explicit SUPER-CHIP support and quirk profile.
    #[must_use]
    pub fn with_quirks(superchip: bool, quirks: Chip8Quirks) -> Self {
        let platform = if superchip {
            PlatformId::SuperChip
        } else {
            PlatformId::Chip8
        };
        let spec = platform.spec();
        let mut machine = Self {
            platform,
            superchip,
            quirks,
            rom: Vec::new(),
            ram: [0u8; RAM_SIZE],
            v: [0u8; 16],
            i: 0,
            pc: PROGRAM_BASE as u16,
            sp: 0,
            stack: [0u16; 16],
            delay_timer: 0,
            sound_timer: 0,
            keypad: 0,
            waiting_key_reg: None,
            halted: false,
            hi_res: false,
            pixels: [false; MAX_W * MAX_H],
            rgba: vec![0u8; (spec.width * spec.height * 4) as usize],
            rpl_flags: [0u8; 8],
            rng_state: DEFAULT_RNG_SEED,
            total_cycles: 0,
            audio_phase: 0,
            audio_buf: Vec::new(),
        };
        machine.reset();
        machine
    }

    /// Returns a read-only slice of the 16 general-purpose registers `V0..=VF`.
    #[must_use]
    pub const fn regs(&self) -> &[u8; 16] {
        &self.v
    }

    /// Returns the index register `I`.
    #[must_use]
    pub const fn index_reg(&self) -> u16 {
        self.i
    }

    /// Returns the program counter `PC`.
    #[must_use]
    pub const fn pc(&self) -> u16 {
        self.pc
    }

    /// Returns the current delay timer value.
    #[must_use]
    pub const fn delay_timer(&self) -> u8 {
        self.delay_timer
    }

    /// Returns the current sound timer value.
    #[must_use]
    pub const fn sound_timer(&self) -> u8 {
        self.sound_timer
    }

    /// Returns `true` if halted via SUPER-CHIP `00FD`.
    #[must_use]
    pub const fn is_halted(&self) -> bool {
        self.halted
    }

    /// Returns `true` if SUPER-CHIP 128x64 extended display mode is currently active.
    #[must_use]
    pub const fn is_hi_res(&self) -> bool {
        self.hi_res
    }

    /// Returns a read-only view of the 4 KiB RAM.
    #[must_use]
    pub const fn ram(&self) -> &[u8; RAM_SIZE] {
        &self.ram
    }

    /// Returns the 8 SUPER-CHIP RPL user flag registers.
    #[must_use]
    pub const fn rpl_flags(&self) -> &[u8; 8] {
        &self.rpl_flags
    }

    /// Reads a pixel from the current logical display (`64x32` in lo-res, `128x64` in hi-res).
    #[must_use]
    pub fn pixel(&self, x: usize, y: usize) -> bool {
        let (lw, lh) = self.logical_size();
        if x >= lw || y >= lh {
            return false;
        }
        self.pixels[y * MAX_W + x]
    }

    /// Sets the deterministic xorshift32 RNG seed (replaces `0` with default non-zero seed).
    pub fn set_rng_seed(&mut self, seed: u32) {
        self.rng_state = if seed == 0 { DEFAULT_RNG_SEED } else { seed };
    }

    /// Returns cumulative cycles executed since reset.
    #[must_use]
    pub const fn total_cycles(&self) -> u64 {
        self.total_cycles
    }

    const fn logical_size(&self) -> (usize, usize) {
        if self.superchip && self.hi_res {
            (MAX_W, MAX_H)
        } else {
            (LORES_W, LORES_H)
        }
    }

    const fn instructions_per_frame(&self) -> usize {
        if self.superchip { 20 } else { 10 }
    }

    fn next_rand_byte(&mut self) -> u8 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng_state = if x == 0 { DEFAULT_RNG_SEED } else { x };
        (self.rng_state & 0xFF) as u8
    }

    fn clear_display(&mut self) {
        self.pixels.fill(false);
        self.rebuild_rgba();
    }

    fn rebuild_rgba(&mut self) {
        let out_w = self.platform.spec().width as usize;
        let out_h = self.platform.spec().height as usize;
        let scale = if self.superchip && !self.hi_res { 2 } else { 1 };
        for y in 0..out_h {
            let ly = y / scale;
            for x in 0..out_w {
                let lx = x / scale;
                let color = if self.pixels[ly * MAX_W + lx] {
                    ON_RGBA
                } else {
                    OFF_RGBA
                };
                let idx = (y * out_w + x) * 4;
                self.rgba[idx..idx + 4].copy_from_slice(&color);
            }
        }
    }

    fn draw_sprite(&mut self, vx: u8, vy: u8, n: usize) {
        let (lw, lh) = self.logical_size();
        let x0 = usize::from(vx) % lw;
        let y0 = usize::from(vy) % lh;
        let mut collided = false;

        if self.superchip && n == 0 {
            for row in 0..16 {
                let dy = y0 + row;
                if self.quirks.clip_sprites && dy >= lh {
                    break;
                }
                let py = dy % lh;
                let addr = usize::from(self.i) + row * 2;
                let hi = self.ram[addr & 0x0FFF];
                let lo = self.ram[(addr + 1) & 0x0FFF];
                let word = u16::from_be_bytes([hi, lo]);
                for col in 0..16 {
                    if (word & (0x8000 >> col)) == 0 {
                        continue;
                    }
                    let dx = x0 + col;
                    if self.quirks.clip_sprites && dx >= lw {
                        break;
                    }
                    let px = dx % lw;
                    let slot = &mut self.pixels[py * MAX_W + px];
                    if *slot {
                        collided = true;
                    }
                    *slot = !*slot;
                }
            }
        } else {
            for row in 0..n {
                let dy = y0 + row;
                if self.quirks.clip_sprites && dy >= lh {
                    break;
                }
                let py = dy % lh;
                let byte = self.ram[(usize::from(self.i) + row) & 0x0FFF];
                for col in 0..8 {
                    if (byte & (0x80 >> col)) == 0 {
                        continue;
                    }
                    let dx = x0 + col;
                    if self.quirks.clip_sprites && dx >= lw {
                        break;
                    }
                    let px = dx % lw;
                    let slot = &mut self.pixels[py * MAX_W + px];
                    if *slot {
                        collided = true;
                    }
                    *slot = !*slot;
                }
            }
        }

        self.v[0xF] = u8::from(collided);
        self.rebuild_rgba();
    }

    fn scroll_down(&mut self, n: usize) {
        let (lw, lh) = self.logical_size();
        if n >= lh {
            self.clear_display();
            return;
        }
        for y in (n..lh).rev() {
            for x in 0..lw {
                self.pixels[y * MAX_W + x] = self.pixels[(y - n) * MAX_W + x];
            }
        }
        for y in 0..n {
            for x in 0..lw {
                self.pixels[y * MAX_W + x] = false;
            }
        }
        self.rebuild_rgba();
    }

    fn scroll_right(&mut self) {
        let (lw, lh) = self.logical_size();
        for y in 0..lh {
            for x in (4..lw).rev() {
                self.pixels[y * MAX_W + x] = self.pixels[y * MAX_W + (x - 4)];
            }
            for x in 0..4 {
                self.pixels[y * MAX_W + x] = false;
            }
        }
        self.rebuild_rgba();
    }

    fn scroll_left(&mut self) {
        let (lw, lh) = self.logical_size();
        for y in 0..lh {
            for x in 0..(lw - 4) {
                self.pixels[y * MAX_W + x] = self.pixels[y * MAX_W + (x + 4)];
            }
            for x in (lw - 4)..lw {
                self.pixels[y * MAX_W + x] = false;
            }
        }
        self.rebuild_rgba();
    }

    fn exec_one(&mut self) -> Result<u32, PlatformError> {
        if self.halted {
            self.total_cycles += 1;
            return Ok(1);
        }
        if let Some(reg) = self.waiting_key_reg {
            for key in 0..16u8 {
                if ((self.keypad >> key) & 1) != 0 {
                    self.v[usize::from(reg)] = key;
                    self.waiting_key_reg = None;
                    break;
                }
            }
            self.total_cycles += 1;
            return Ok(1);
        }

        let pc = usize::from(self.pc);
        if pc + 1 >= RAM_SIZE {
            return Err(PlatformError::InvalidOpcode {
                pc: self.pc,
                opcode: 0,
            });
        }
        let hi = self.ram[pc];
        let lo = self.ram[pc + 1];
        let op = u16::from_be_bytes([hi, lo]);
        let fetch_pc = self.pc;
        self.pc = self.pc.wrapping_add(2);

        let x = usize::from((op >> 8) & 0x000F);
        let y = usize::from((op >> 4) & 0x000F);
        let n = usize::from(op & 0x000F);
        let nn = (op & 0x00FF) as u8;
        let nnn = op & 0x0FFF;

        match op & 0xF000 {
            0x0000 => match op {
                0x00E0 => self.clear_display(),
                0x00EE => {
                    if self.sp == 0 {
                        return Err(PlatformError::StackError("RET on empty call stack"));
                    }
                    self.sp -= 1;
                    self.pc = self.stack[usize::from(self.sp)];
                }
                0x00C0..=0x00CF if self.superchip => self.scroll_down(n),
                0x00FB if self.superchip => self.scroll_right(),
                0x00FC if self.superchip => self.scroll_left(),
                0x00FD if self.superchip => self.halted = true,
                0x00FE if self.superchip => {
                    self.hi_res = false;
                    self.clear_display();
                }
                0x00FF if self.superchip => {
                    self.hi_res = true;
                    self.clear_display();
                }
                0x0000..=0x0FFF => {
                    if matches!(op, 0x00C0..=0x00CF | 0x00FB..=0x00FF) {
                        return Err(PlatformError::InvalidOpcode {
                            pc: fetch_pc,
                            opcode: op,
                        });
                    }
                    // Classic 0NNN SYS call is intentionally a no-op on modern interpreters.
                }
                _ => {}
            },
            0x1000 => self.pc = nnn,
            0x2000 => {
                if usize::from(self.sp) >= self.stack.len() {
                    return Err(PlatformError::StackError("CALL stack overflow"));
                }
                self.stack[usize::from(self.sp)] = self.pc;
                self.sp += 1;
                self.pc = nnn;
            }
            0x3000 => {
                if self.v[x] == nn {
                    self.pc = self.pc.wrapping_add(2);
                }
            }
            0x4000 => {
                if self.v[x] != nn {
                    self.pc = self.pc.wrapping_add(2);
                }
            }
            0x5000 if n == 0 => {
                if self.v[x] == self.v[y] {
                    self.pc = self.pc.wrapping_add(2);
                }
            }
            0x6000 => self.v[x] = nn,
            0x7000 => self.v[x] = self.v[x].wrapping_add(nn),
            0x8000 => self.exec_alu(fetch_pc, op, x, y, n)?,
            0x9000 if n == 0 => {
                if self.v[x] != self.v[y] {
                    self.pc = self.pc.wrapping_add(2);
                }
            }
            0xA000 => self.i = nnn,
            0xB000 => {
                let offset = if self.quirks.jump_uses_v0 {
                    self.v[0]
                } else {
                    self.v[x]
                };
                self.pc = nnn.wrapping_add(u16::from(offset)) & 0x0FFF;
            }
            0xC000 => self.v[x] = self.next_rand_byte() & nn,
            0xD000 => self.draw_sprite(self.v[x], self.v[y], n),
            0xE000 => match nn {
                0x9E => {
                    let key = self.v[x] & 0x0F;
                    if ((self.keypad >> key) & 1) != 0 {
                        self.pc = self.pc.wrapping_add(2);
                    }
                }
                0xA1 => {
                    let key = self.v[x] & 0x0F;
                    if ((self.keypad >> key) & 1) == 0 {
                        self.pc = self.pc.wrapping_add(2);
                    }
                }
                _ => {
                    return Err(PlatformError::InvalidOpcode {
                        pc: fetch_pc,
                        opcode: op,
                    });
                }
            },
            0xF000 => self.exec_misc(fetch_pc, op, x, nn)?,
            _ => {
                return Err(PlatformError::InvalidOpcode {
                    pc: fetch_pc,
                    opcode: op,
                });
            }
        }

        let cost = u32::from(CYCLE_TABLE.base(hi));
        self.total_cycles += u64::from(cost);
        Ok(cost)
    }

    fn exec_alu(
        &mut self,
        pc: u16,
        op: u16,
        x: usize,
        y: usize,
        n: usize,
    ) -> Result<(), PlatformError> {
        match n {
            0x0 => self.v[x] = self.v[y],
            0x1 => {
                self.v[x] |= self.v[y];
                if self.quirks.vf_reset {
                    self.v[0xF] = 0;
                }
            }
            0x2 => {
                self.v[x] &= self.v[y];
                if self.quirks.vf_reset {
                    self.v[0xF] = 0;
                }
            }
            0x3 => {
                self.v[x] ^= self.v[y];
                if self.quirks.vf_reset {
                    self.v[0xF] = 0;
                }
            }
            0x4 => {
                let (res, carry) = self.v[x].overflowing_add(self.v[y]);
                self.v[x] = res;
                self.v[0xF] = u8::from(carry);
            }
            0x5 => {
                let (res, borrow) = self.v[x].overflowing_sub(self.v[y]);
                self.v[x] = res;
                self.v[0xF] = u8::from(!borrow);
            }
            0x6 => {
                let src = if self.quirks.shift_uses_vy {
                    self.v[y]
                } else {
                    self.v[x]
                };
                let lsb = src & 1;
                self.v[x] = src >> 1;
                self.v[0xF] = lsb;
            }
            0x7 => {
                let (res, borrow) = self.v[y].overflowing_sub(self.v[x]);
                self.v[x] = res;
                self.v[0xF] = u8::from(!borrow);
            }
            0xE => {
                let src = if self.quirks.shift_uses_vy {
                    self.v[y]
                } else {
                    self.v[x]
                };
                let msb = (src >> 7) & 1;
                self.v[x] = src << 1;
                self.v[0xF] = msb;
            }
            _ => return Err(PlatformError::InvalidOpcode { pc, opcode: op }),
        }
        Ok(())
    }

    fn exec_misc(&mut self, pc: u16, op: u16, x: usize, nn: u8) -> Result<(), PlatformError> {
        match nn {
            0x07 => self.v[x] = self.delay_timer,
            0x0A => self.waiting_key_reg = Some(x as u8),
            0x15 => self.delay_timer = self.v[x],
            0x18 => self.sound_timer = self.v[x],
            0x1E => self.i = self.i.wrapping_add(u16::from(self.v[x])),
            0x29 => self.i = (FONT_BASE + usize::from(self.v[x] & 0x0F) * 5) as u16,
            0x30 if self.superchip => {
                self.i = (BIG_FONT_BASE + usize::from(self.v[x] & 0x0F) * 10) as u16;
            }
            0x33 => {
                let val = self.v[x];
                let base = usize::from(self.i);
                self.ram[base & 0x0FFF] = val / 100;
                self.ram[(base + 1) & 0x0FFF] = (val / 10) % 10;
                self.ram[(base + 2) & 0x0FFF] = val % 10;
            }
            0x55 => {
                let base = usize::from(self.i);
                for idx in 0..=x {
                    self.ram[(base + idx) & 0x0FFF] = self.v[idx];
                }
                if self.quirks.memory_inc_i {
                    self.i = self.i.wrapping_add((x + 1) as u16);
                }
            }
            0x65 => {
                let base = usize::from(self.i);
                for idx in 0..=x {
                    self.v[idx] = self.ram[(base + idx) & 0x0FFF];
                }
                if self.quirks.memory_inc_i {
                    self.i = self.i.wrapping_add((x + 1) as u16);
                }
            }
            0x75 if self.superchip => {
                let max = x.min(7);
                self.rpl_flags[..=max].copy_from_slice(&self.v[..=max]);
            }
            0x85 if self.superchip => {
                let max = x.min(7);
                self.v[..=max].copy_from_slice(&self.rpl_flags[..=max]);
            }
            _ => return Err(PlatformError::InvalidOpcode { pc, opcode: op }),
        }
        Ok(())
    }

    fn synth_frame_audio(&mut self) {
        let tone_on = self.sound_timer > 0;
        self.audio_buf.reserve(SAMPLES_PER_FRAME);
        for _ in 0..SAMPLES_PER_FRAME {
            if tone_on {
                let sample = if self.audio_phase < BEEP_HALF_PERIOD {
                    BEEP_AMPLITUDE
                } else {
                    -BEEP_AMPLITUDE
                };
                self.audio_buf.push(sample);
                self.audio_phase += 1;
                if self.audio_phase >= BEEP_HALF_PERIOD * 2 {
                    self.audio_phase = 0;
                }
            } else {
                self.audio_buf.push(0);
            }
        }
    }
}

impl PlatformMachine for Chip8Machine {
    fn spec(&self) -> &PlatformSpec {
        self.platform.spec()
    }

    fn reset(&mut self) {
        self.ram.fill(0);
        self.ram[FONT_BASE..FONT_BASE + SMALL_FONT.len()].copy_from_slice(&SMALL_FONT);
        if self.superchip {
            self.ram[BIG_FONT_BASE..BIG_FONT_BASE + BIG_FONT.len()].copy_from_slice(&BIG_FONT);
        }
        let copy_len = self.rom.len().min(MAX_ROM_SIZE);
        self.ram[PROGRAM_BASE..PROGRAM_BASE + copy_len].copy_from_slice(&self.rom[..copy_len]);
        self.v.fill(0);
        self.i = 0;
        self.pc = PROGRAM_BASE as u16;
        self.sp = 0;
        self.stack.fill(0);
        self.delay_timer = 0;
        self.sound_timer = 0;
        self.waiting_key_reg = None;
        self.halted = false;
        self.hi_res = false;
        self.rng_state = DEFAULT_RNG_SEED;
        self.total_cycles = 0;
        self.audio_phase = 0;
        self.audio_buf.clear();
        self.clear_display();
    }

    fn load_rom(&mut self, rom: &[u8]) -> Result<(), PlatformError> {
        if rom.is_empty() {
            return Err(PlatformError::InvalidRom(format!(
                "{} ROM is empty",
                self.platform
            )));
        }
        if rom.len() > MAX_ROM_SIZE {
            return Err(PlatformError::InvalidRom(format!(
                "{} ROM length {} exceeds maximum {}",
                self.platform,
                rom.len(),
                MAX_ROM_SIZE
            )));
        }
        self.rom.clear();
        self.rom.extend_from_slice(rom);
        self.reset();
        Ok(())
    }

    fn step_cycle(&mut self) -> Result<u32, PlatformError> {
        self.exec_one()
    }

    fn step_frame(&mut self) -> Result<u64, PlatformError> {
        let mut frame_cycles = 0u64;
        for _ in 0..self.instructions_per_frame() {
            frame_cycles += u64::from(self.exec_one()?);
        }
        self.synth_frame_audio();
        if self.delay_timer > 0 {
            self.delay_timer -= 1;
        }
        if self.sound_timer > 0 {
            self.sound_timer -= 1;
        }
        Ok(frame_cycles)
    }

    fn framebuffer_rgba(&self) -> &[u8] {
        &self.rgba
    }

    fn drain_audio_i16(&mut self) -> Vec<i16> {
        core::mem::take(&mut self.audio_buf)
    }

    fn set_buttons(&mut self, mask: ButtonMask) {
        self.keypad = mask.hex_keypad_u16();
    }

    fn snapshot(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(SNAPSHOT_LEN);
        out.extend_from_slice(&SNAPSHOT_MAGIC);
        out.push(SNAPSHOT_VERSION);
        out.push(u8::from(self.superchip));
        out.push(self.quirks.to_byte());
        out.extend_from_slice(&self.ram);
        out.extend_from_slice(&self.v);
        out.extend_from_slice(&self.i.to_le_bytes());
        out.extend_from_slice(&self.pc.to_le_bytes());
        out.push(self.sp);
        for &entry in &self.stack {
            out.extend_from_slice(&entry.to_le_bytes());
        }
        out.push(self.delay_timer);
        out.push(self.sound_timer);
        out.extend_from_slice(&self.keypad.to_le_bytes());
        out.push(self.waiting_key_reg.unwrap_or(0xFF));
        let flags = u8::from(self.halted) | (u8::from(self.hi_res) << 1);
        out.push(flags);
        for chunk in self.pixels.as_chunks::<8>().0 {
            let mut byte = 0u8;
            for (bit, &on) in chunk.iter().enumerate() {
                if on {
                    byte |= 1 << bit;
                }
            }
            out.push(byte);
        }
        out.extend_from_slice(&self.rpl_flags);
        out.extend_from_slice(&self.rng_state.to_le_bytes());
        out.extend_from_slice(&self.total_cycles.to_le_bytes());
        out.extend_from_slice(&self.audio_phase.to_le_bytes());
        out
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), PlatformError> {
        if data.len() != SNAPSHOT_LEN {
            return Err(PlatformError::InvalidSnapshot("unexpected snapshot length"));
        }
        if data[0..4] != SNAPSHOT_MAGIC {
            return Err(PlatformError::InvalidSnapshot("snapshot magic mismatch"));
        }
        if data[4] != SNAPSHOT_VERSION {
            return Err(PlatformError::InvalidSnapshot(
                "unsupported snapshot version",
            ));
        }
        let is_schip = match data[5] {
            0 => false,
            1 => true,
            _ => return Err(PlatformError::InvalidSnapshot("invalid mode flag")),
        };
        if is_schip != self.superchip {
            return Err(PlatformError::InvalidSnapshot(
                "snapshot mode does not match machine",
            ));
        }
        let quirks = Chip8Quirks::from_byte(data[6]);
        let mut cursor = 7usize;
        let ram_end = cursor + RAM_SIZE;
        let v_end = ram_end + 16;
        let i = u16::from_le_bytes([data[v_end], data[v_end + 1]]);
        let pc = u16::from_le_bytes([data[v_end + 2], data[v_end + 3]]);
        let sp = data[v_end + 4];
        if usize::from(sp) > self.stack.len() || usize::from(pc) >= RAM_SIZE {
            return Err(PlatformError::InvalidSnapshot("invalid SP or PC"));
        }
        cursor = v_end + 5;
        let mut stack = [0u16; 16];
        for slot in &mut stack {
            *slot = u16::from_le_bytes([data[cursor], data[cursor + 1]]);
            cursor += 2;
        }
        let delay_timer = data[cursor];
        let sound_timer = data[cursor + 1];
        let keypad = u16::from_le_bytes([data[cursor + 2], data[cursor + 3]]);
        let waiting_key_reg = match data[cursor + 4] {
            0xFF => None,
            r @ 0..=15 => Some(r),
            _ => {
                return Err(PlatformError::InvalidSnapshot(
                    "invalid waiting key register",
                ));
            }
        };
        let flags = data[cursor + 5];
        let halted = (flags & 1) != 0;
        let hi_res = (flags & 2) != 0 && self.superchip;
        cursor += 6;
        for (byte_idx, &byte) in data[cursor..cursor + 1024].iter().enumerate() {
            for bit in 0..8 {
                self.pixels[byte_idx * 8 + bit] = ((byte >> bit) & 1) != 0;
            }
        }
        cursor += 1024;
        self.rpl_flags.copy_from_slice(&data[cursor..cursor + 8]);
        cursor += 8;
        let rng = u32::from_le_bytes([
            data[cursor],
            data[cursor + 1],
            data[cursor + 2],
            data[cursor + 3],
        ]);
        cursor += 4;
        self.total_cycles = u64::from_le_bytes([
            data[cursor],
            data[cursor + 1],
            data[cursor + 2],
            data[cursor + 3],
            data[cursor + 4],
            data[cursor + 5],
            data[cursor + 6],
            data[cursor + 7],
        ]);
        cursor += 8;
        self.audio_phase = u32::from_le_bytes([
            data[cursor],
            data[cursor + 1],
            data[cursor + 2],
            data[cursor + 3],
        ]);

        self.quirks = quirks;
        self.ram.copy_from_slice(&data[7..ram_end]);
        self.v.copy_from_slice(&data[ram_end..v_end]);
        self.i = i;
        self.pc = pc;
        self.sp = sp;
        self.stack = stack;
        self.delay_timer = delay_timer;
        self.sound_timer = sound_timer;
        self.keypad = keypad;
        self.waiting_key_reg = waiting_key_reg;
        self.halted = halted;
        self.hi_res = hi_res;
        self.set_rng_seed(rng);
        self.audio_buf.clear();
        self.rebuild_rgba();
        Ok(())
    }
}
