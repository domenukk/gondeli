// SPDX-License-Identifier: MIT OR Apache-2.0
//! Full Game Boy (DMG) and Game Boy Color (CGB) machine wrapping [`Sm83`].
//!
//! Wires the Sharp SM83 CPU to MBC0/1/3/5 cartridges (up to 8 MiB), the PPU
//! (160x144 RGBA8888, modes 0–3, BG/Window/OBJ, CGB VRAM banking & BGR555
//! palettes), 4-channel APU (48 kHz mono `i16` PCM), divider/timer, OAM DMA,
//! CGB GDMA/HDMA, CGB WRAM banking (`SVBK`), CGB double-speed switching
//! (`KEY1` + `STOP`), joypad matrix with IRQ, serial capture, and deterministic
//! binary `snapshot`/`restore` with ROM and payload integrity hashes.

use alloc::vec;
use alloc::vec::Vec;
use gndli_plat_sdk::{ButtonMask, PlatformError, PlatformId, PlatformMachine, PlatformSpec};

use crate::apu::Apu;
use crate::bus::BusSm83;
use crate::cpu::{Sm83, irq};
use crate::mbc::Cartridge;
use crate::ppu::Ppu;
use crate::snap::{SnapCursor, fnv1a_64};
use crate::timer::Timer;

/// Snapshot format magic bytes for [`GameBoyMachine`] / [`DmgCoreMachine`].
pub const DMG_SNAPSHOT_MAGIC: [u8; 4] = *b"GDSM";

/// Backwards-compatible alias for [`GameBoyMachine`].
pub type DmgCoreMachine = GameBoyMachine;

const SNAPSHOT_VERSION: u8 = 2;
const SNAPSHOT_MIN_LEN: usize = 4 + 1 + 1 + 8 + 8;
const BASE_DOTS_PER_FRAME: u64 = 70_224;
const WRAM_BANK_SIZE: usize = 4 * 1024;
const WRAM_TOTAL_SIZE: usize = WRAM_BANK_SIZE * 8;
const DMG_WRAM_MASK: usize = 8 * 1024 - 1;
const CGB_WRAM_MASK: usize = WRAM_TOTAL_SIZE - 1;
const HRAM_SIZE: usize = 127;
const MAX_SERIAL_LOG: usize = 65_536;
const OAM_DMA_BYTES: usize = 160;

#[derive(Debug, Clone)]
struct GbBus {
    cgb_mode: bool,
    cart: Cartridge,
    ppu: Ppu,
    apu: Apu,
    timer: Timer,
    wram: Vec<u8>,
    hram: [u8; HRAM_SIZE],
    joyp_select: u8,
    buttons: ButtonMask,
    sb: u8,
    sc: u8,
    if_reg: u8,
    ie_reg: u8,
    dma_reg: u8,
    svbk: u8,
    double_speed: bool,
    key1_prepare: bool,
    hdma_src: u16,
    hdma_dst: u16,
    hdma_remaining_blocks: u8,
    hdma_status: u8,
    hdma_active: bool,
    pending_dma_cpu_cycles: u16,
    serial_out: Vec<u8>,
}

impl GbBus {
    fn new(cgb_mode: bool) -> Self {
        Self {
            cgb_mode,
            cart: Cartridge::empty(),
            ppu: Ppu::new(cgb_mode),
            apu: Apu::new(),
            timer: Timer::new(),
            wram: vec![0u8; WRAM_TOTAL_SIZE],
            hram: [0u8; HRAM_SIZE],
            joyp_select: 0x30,
            buttons: ButtonMask::EMPTY,
            sb: 0,
            sc: 0,
            if_reg: 0,
            ie_reg: 0,
            dma_reg: 0xFF,
            svbk: 1,
            double_speed: false,
            key1_prepare: false,
            hdma_src: 0,
            hdma_dst: 0,
            hdma_remaining_blocks: 0,
            hdma_status: 0xFF,
            hdma_active: false,
            pending_dma_cpu_cycles: 0,
            serial_out: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.cart.reset();
        self.ppu.reset();
        self.apu.reset();
        self.timer.reset();
        self.wram.fill(0);
        self.hram.fill(0);
        self.joyp_select = 0x30;
        self.sb = 0;
        self.sc = 0;
        self.if_reg = 0;
        self.ie_reg = 0;
        self.dma_reg = 0xFF;
        self.svbk = 1;
        self.double_speed = false;
        self.key1_prepare = false;
        self.hdma_src = 0;
        self.hdma_dst = 0;
        self.hdma_remaining_blocks = 0;
        self.hdma_status = 0xFF;
        self.hdma_active = false;
        self.pending_dma_cpu_cycles = 0;
        self.serial_out.clear();
    }

    fn wram_bank(&self) -> usize {
        if self.cgb_mode {
            let b = self.svbk & 0x07;
            usize::from(if b == 0 { 1 } else { b })
        } else {
            1
        }
    }

    fn read_wram_addr(&self, addr: u16) -> u8 {
        if addr < 0xD000 {
            self.wram[usize::from(addr - 0xC000)]
        } else {
            self.wram[self.wram_bank() * WRAM_BANK_SIZE + usize::from(addr - 0xD000)]
        }
    }

    fn write_wram_addr(&mut self, addr: u16, val: u8) {
        if addr < 0xD000 {
            self.wram[usize::from(addr - 0xC000)] = val;
        } else {
            let bank = self.wram_bank();
            self.wram[bank * WRAM_BANK_SIZE + usize::from(addr - 0xD000)] = val;
        }
    }

    fn read_dma_byte(&self, addr: u16) -> u8 {
        match addr {
            0x0000..=0x7FFF => self.cart.read_rom(addr),
            0x8000..=0x9FFF => self.ppu.read_vram(addr),
            0xA000..=0xBFFF => self.cart.read_ram(addr),
            0xC000..=0xDFFF => self.read_wram_addr(addr),
            0xE000..=0xFFFF => self.read_wram_addr(addr - 0x2000),
        }
    }

    fn run_oam_dma(&mut self, page: u8) {
        let base = u16::from(page) << 8;
        for i in 0..OAM_DMA_BYTES {
            let byte = self.read_dma_byte(base.wrapping_add(i as u16));
            self.ppu.write_oam_index(i, byte);
        }
    }

    fn copy_hdma_bytes(&mut self, count: u16) {
        for _ in 0..count {
            let byte = self.read_dma_byte(self.hdma_src);
            self.ppu.write_vram_offset(self.hdma_dst, byte);
            self.hdma_src = self.hdma_src.wrapping_add(1);
            self.hdma_dst = self.hdma_dst.wrapping_add(1) & 0x1FFF;
        }
    }

    fn step_hblank_dma(&mut self, hblank_count: u16) {
        if !self.cgb_mode || !self.hdma_active {
            return;
        }
        for _ in 0..hblank_count {
            if !self.hdma_active {
                break;
            }
            self.copy_hdma_bytes(16);
            self.hdma_remaining_blocks = self.hdma_remaining_blocks.saturating_sub(1);
            if self.hdma_remaining_blocks == 0 {
                self.hdma_active = false;
                self.hdma_status = 0xFF;
            } else {
                self.hdma_status = self.hdma_remaining_blocks - 1;
            }
        }
    }

    fn joyp_low_nibble(&self) -> u8 {
        let mut low = 0x0Fu8;
        // Active-low matrix: bit 4 selects D-pad, bit 5 selects action buttons.
        if (self.joyp_select & 0x10) == 0 {
            if self.buttons.contains(ButtonMask::RIGHT) {
                low &= !0x01;
            }
            if self.buttons.contains(ButtonMask::LEFT) {
                low &= !0x02;
            }
            if self.buttons.contains(ButtonMask::UP) {
                low &= !0x04;
            }
            if self.buttons.contains(ButtonMask::DOWN) {
                low &= !0x08;
            }
        }
        if (self.joyp_select & 0x20) == 0 {
            if self.buttons.contains(ButtonMask::A) {
                low &= !0x01;
            }
            if self.buttons.contains(ButtonMask::B) {
                low &= !0x02;
            }
            if self.buttons.contains(ButtonMask::SELECT) {
                low &= !0x04;
            }
            if self.buttons.contains(ButtonMask::START) {
                low &= !0x08;
            }
        }
        low
    }

    fn read_joyp(&self) -> u8 {
        0xC0 | (self.joyp_select & 0x30) | self.joyp_low_nibble()
    }

    fn set_buttons(&mut self, mask: ButtonMask) {
        let prev = self.joyp_low_nibble();
        self.buttons = mask;
        let next = self.joyp_low_nibble();
        if (prev & !next) != 0 {
            self.if_reg |= irq::JOYPAD;
        }
    }

    fn try_speed_switch(&mut self) -> bool {
        if self.cgb_mode && self.key1_prepare {
            self.double_speed = !self.double_speed;
            self.key1_prepare = false;
            self.timer.reset_div();
            true
        } else {
            false
        }
    }

    fn read_hdma5(&self) -> u8 {
        if !self.cgb_mode {
            return 0xFF;
        }
        if self.hdma_active {
            self.hdma_remaining_blocks.saturating_sub(1) & 0x7F
        } else {
            self.hdma_status
        }
    }

    fn write_hdma5(&mut self, val: u8) {
        if !self.cgb_mode {
            return;
        }
        let blocks = (val & 0x7F) + 1;
        if (val & 0x80) == 0 {
            if self.hdma_active {
                self.hdma_active = false;
                self.hdma_status = 0x80 | (self.hdma_remaining_blocks.saturating_sub(1) & 0x7F);
            } else {
                self.copy_hdma_bytes(u16::from(blocks) * 16);
                self.hdma_active = false;
                self.hdma_remaining_blocks = 0;
                self.hdma_status = 0xFF;
                let per_block: u16 = if self.double_speed { 64 } else { 32 };
                self.pending_dma_cpu_cycles = self
                    .pending_dma_cpu_cycles
                    .saturating_add(u16::from(blocks).saturating_mul(per_block));
            }
        } else {
            self.hdma_active = true;
            self.hdma_remaining_blocks = blocks;
            self.hdma_status = blocks - 1;
        }
    }
}

impl BusSm83 for GbBus {
    fn read(&mut self, addr: u16) -> u8 {
        match addr {
            0x0000..=0x7FFF => self.cart.read_rom(addr),
            0x8000..=0x9FFF => self.ppu.read_vram(addr),
            0xA000..=0xBFFF => self.cart.read_ram(addr),
            0xC000..=0xDFFF => self.read_wram_addr(addr),
            0xE000..=0xFDFF => self.read_wram_addr(addr - 0x2000),
            0xFE00..=0xFE9F => self.ppu.read_oam(addr),
            0xFF00 => self.read_joyp(),
            0xFF01 => self.sb,
            0xFF02 => {
                if self.cgb_mode {
                    (self.sc & 0x83) | 0x7C
                } else {
                    (self.sc & 0x81) | 0x7E
                }
            }
            0xFF04 => self.timer.read_div(),
            0xFF05 => self.timer.read_tima(),
            0xFF06 => self.timer.read_tma(),
            0xFF07 => self.timer.read_tac(),
            0xFF0F => 0xE0 | (self.if_reg & 0x1F),
            0xFF10..=0xFF26 => self.apu.read_reg(addr),
            0xFF30..=0xFF3F => self.apu.read_wave(addr),
            0xFF46 => self.dma_reg,
            0xFF40..=0xFF45 | 0xFF47..=0xFF4B | 0xFF4F | 0xFF68..=0xFF6B => self.ppu.read_reg(addr),
            0xFF4D => {
                if self.cgb_mode {
                    (u8::from(self.double_speed) << 7) | 0x7E | u8::from(self.key1_prepare)
                } else {
                    0xFF
                }
            }
            0xFF55 => self.read_hdma5(),
            0xFF70 => {
                if self.cgb_mode {
                    0xF8 | (self.svbk & 0x07)
                } else {
                    0xFF
                }
            }
            0xFF80..=0xFFFE => self.hram[usize::from(addr - 0xFF80)],
            0xFFFF => self.ie_reg,
            _ => 0xFF,
        }
    }

    fn write(&mut self, addr: u16, val: u8) {
        match addr {
            0x0000..=0x7FFF => self.cart.write_rom(addr, val),
            0x8000..=0x9FFF => self.ppu.write_vram(addr, val),
            0xA000..=0xBFFF => self.cart.write_ram(addr, val),
            0xC000..=0xDFFF => self.write_wram_addr(addr, val),
            0xE000..=0xFDFF => self.write_wram_addr(addr - 0x2000, val),
            0xFE00..=0xFE9F => self.ppu.write_oam(addr, val),
            0xFF00 => {
                let prev = self.joyp_low_nibble();
                self.joyp_select = val & 0x30;
                let next = self.joyp_low_nibble();
                if (prev & !next) != 0 {
                    self.if_reg |= irq::JOYPAD;
                }
            }
            0xFF01 => self.sb = val,
            0xFF02 => {
                self.sc = val & 0x83;
                if (val & 0x81) == 0x81 {
                    if self.serial_out.len() < MAX_SERIAL_LOG {
                        self.serial_out.push(self.sb);
                    }
                    self.sb = 0xFF;
                    self.sc &= !0x80;
                    self.if_reg |= irq::SERIAL;
                }
            }
            0xFF04 => {
                if self.timer.write_div() {
                    self.if_reg |= irq::TIMER;
                }
            }
            0xFF05 => self.timer.write_tima(val),
            0xFF06 => self.timer.write_tma(val),
            0xFF07 => {
                if self.timer.write_tac(val) {
                    self.if_reg |= irq::TIMER;
                }
            }
            0xFF0F => self.if_reg = val & 0x1F,
            0xFF10..=0xFF26 => self.apu.write_reg(addr, val),
            0xFF30..=0xFF3F => self.apu.write_wave(addr, val),
            0xFF46 => {
                self.dma_reg = val;
                self.run_oam_dma(val);
            }
            0xFF40..=0xFF45 | 0xFF47..=0xFF4B | 0xFF4F | 0xFF68..=0xFF6B => {
                if self.ppu.write_reg(addr, val) {
                    self.if_reg |= irq::STAT;
                }
            }
            0xFF4D if self.cgb_mode => {
                self.key1_prepare = (val & 0x01) != 0;
            }
            0xFF51 if self.cgb_mode => {
                self.hdma_src = (self.hdma_src & 0x00F0) | (u16::from(val) << 8);
            }
            0xFF52 if self.cgb_mode => {
                self.hdma_src = (self.hdma_src & 0xFF00) | u16::from(val & 0xF0);
            }
            0xFF53 if self.cgb_mode => {
                self.hdma_dst = (self.hdma_dst & 0x00F0) | (u16::from(val & 0x1F) << 8);
            }
            0xFF54 if self.cgb_mode => {
                self.hdma_dst = (self.hdma_dst & 0x1F00) | u16::from(val & 0xF0);
            }
            0xFF55 if self.cgb_mode => self.write_hdma5(val),
            0xFF70 if self.cgb_mode => {
                self.svbk = val & 0x07;
            }
            0xFF80..=0xFFFE => self.hram[usize::from(addr - 0xFF80)] = val,
            0xFFFF => self.ie_reg = val,
            _ => {}
        }
    }
}

/// Full Game Boy (DMG) and Game Boy Color (CGB) machine wrapping [`Sm83`].
#[derive(Debug, Clone)]
pub struct GameBoyMachine {
    cpu: Sm83,
    bus: GbBus,
    cpu_debt: u16,
    double_speed_half_dot: bool,
}

impl Default for GameBoyMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl GameBoyMachine {
    /// Creates a new Game Boy (DMG) machine in post-boot state.
    #[must_use]
    pub fn new() -> Self {
        Self::with_mode(false)
    }

    /// Creates a new Game Boy Color (CGB) machine in post-boot state (`A = 0x11`).
    #[must_use]
    pub fn new_cgb() -> Self {
        Self::with_mode(true)
    }

    fn with_mode(cgb_mode: bool) -> Self {
        let mut machine = Self {
            cpu: Sm83::new(),
            bus: GbBus::new(cgb_mode),
            cpu_debt: 0,
            double_speed_half_dot: false,
        };
        machine.apply_post_boot_cpu();
        machine
    }

    fn apply_post_boot_cpu(&mut self) {
        self.cpu.reset();
        if self.bus.cgb_mode {
            self.cpu.a = 0x11;
            self.cpu.f = 0x80;
            self.cpu.b = 0x00;
            self.cpu.c = 0x00;
            self.cpu.d = 0xFF;
            self.cpu.e = 0x56;
            self.cpu.h = 0x00;
            self.cpu.l = 0x0D;
        }
    }

    /// Returns a read-only reference to the inner SM83 CPU core.
    #[must_use]
    pub const fn cpu(&self) -> &Sm83 {
        &self.cpu
    }

    /// Returns bytes transmitted over the serial port (`SB`/`SC`) since reset.
    #[must_use]
    pub fn serial_output(&self) -> &[u8] {
        &self.bus.serial_out
    }

    /// Reads a byte from WRAM (`0x0000..0x2000` on DMG, `0x0000..0x8000` on CGB).
    #[must_use]
    pub fn peek_wram(&self, offset: u16) -> u8 {
        let mask = if self.bus.cgb_mode {
            CGB_WRAM_MASK
        } else {
            DMG_WRAM_MASK
        };
        self.bus.wram[usize::from(offset) & mask]
    }

    /// Sets interrupt request bits in `IF` (`0xFF0F`).
    pub fn request_irq(&mut self, bits: u8) {
        self.bus.if_reg |= bits & 0x1F;
    }

    fn exec_one_instruction(&mut self) -> Result<(), PlatformError> {
        let was_stopped = self.cpu.stopped;
        let used = self.cpu.step(&mut self.bus)?;
        if !was_stopped && self.cpu.stopped && self.bus.try_speed_switch() {
            self.cpu.stopped = false;
            self.double_speed_half_dot = false;
        }
        let mut total = used;
        if self.bus.pending_dma_cpu_cycles > 0 {
            total = total.saturating_add(u32::from(self.bus.pending_dma_cpu_cycles));
            self.bus.pending_dma_cpu_cycles = 0;
        }
        self.cpu_debt = total.min(u32::from(u16::MAX)) as u16;
        Ok(())
    }

    fn tick_timer(&mut self, cpu_tcycles: u32) {
        if self.bus.timer.tick(cpu_tcycles) {
            self.bus.if_reg |= irq::TIMER;
        }
    }

    fn tick_base_peripherals(&mut self, base_dots: u32) {
        self.bus.cart.tick_rtc(base_dots);
        let events = self.bus.ppu.tick(base_dots);
        if events.vblank_irq {
            self.bus.if_reg |= irq::VBLANK;
        }
        if events.stat_irq {
            self.bus.if_reg |= irq::STAT;
        }
        if events.hblank_count > 0 {
            self.bus.step_hblank_dma(events.hblank_count);
        }
        self.bus.apu.tick(base_dots);
    }

    fn advance_one_cpu_after_fetch(&mut self) {
        self.cpu_debt -= 1;
        self.tick_timer(1);
        let advance_base = if self.bus.double_speed {
            self.double_speed_half_dot = !self.double_speed_half_dot;
            !self.double_speed_half_dot
        } else {
            true
        };
        if advance_base {
            self.tick_base_peripherals(1);
        }
    }
}

impl PlatformMachine for GameBoyMachine {
    fn spec(&self) -> &PlatformSpec {
        if self.bus.cgb_mode {
            PlatformId::GameBoyColor.spec()
        } else {
            PlatformId::GameBoy.spec()
        }
    }

    fn reset(&mut self) {
        self.bus.reset();
        self.apply_post_boot_cpu();
        self.cpu_debt = 0;
        self.double_speed_half_dot = false;
    }

    fn load_rom(&mut self, rom: &[u8]) -> Result<(), PlatformError> {
        self.bus.cart.load(rom)?;
        self.reset();
        Ok(())
    }

    fn step_cycle(&mut self) -> Result<u32, PlatformError> {
        if self.cpu_debt == 0 {
            self.exec_one_instruction()?;
        }
        self.advance_one_cpu_after_fetch();
        Ok(1)
    }

    fn step_frame(&mut self) -> Result<u64, PlatformError> {
        let mut dots_left = BASE_DOTS_PER_FRAME;
        let mut cpu_elapsed = 0u64;
        while dots_left > 0 {
            if self.cpu_debt == 0 {
                self.exec_one_instruction()?;
            }
            if self.bus.double_speed {
                if self.double_speed_half_dot {
                    self.advance_one_cpu_after_fetch();
                    cpu_elapsed += 1;
                    dots_left -= 1;
                } else if self.cpu_debt >= 2 {
                    let dot_chunk = u64::from(self.cpu_debt / 2).min(dots_left);
                    let cpu_chunk = dot_chunk * 2;
                    self.cpu_debt -= cpu_chunk as u16;
                    self.tick_timer(cpu_chunk as u32);
                    self.tick_base_peripherals(dot_chunk as u32);
                    cpu_elapsed += cpu_chunk;
                    dots_left -= dot_chunk;
                } else {
                    self.advance_one_cpu_after_fetch();
                    cpu_elapsed += 1;
                }
            } else {
                let chunk = u64::from(self.cpu_debt).min(dots_left);
                self.cpu_debt -= chunk as u16;
                self.tick_timer(chunk as u32);
                self.tick_base_peripherals(chunk as u32);
                cpu_elapsed += chunk;
                dots_left -= chunk;
            }
        }
        Ok(cpu_elapsed)
    }

    fn framebuffer_rgba(&self) -> &[u8] {
        self.bus.ppu.framebuffer_rgba()
    }

    fn drain_audio_i16(&mut self) -> Vec<i16> {
        self.bus.apu.drain_audio()
    }

    fn set_buttons(&mut self, mask: ButtonMask) {
        self.bus.set_buttons(mask);
    }

    fn snapshot(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(160 * 1024);
        out.extend_from_slice(&DMG_SNAPSHOT_MAGIC);
        out.push(SNAPSHOT_VERSION);
        out.push(u8::from(self.bus.cgb_mode));
        out.extend_from_slice(&self.bus.cart.rom_hash().to_le_bytes());
        out.extend_from_slice(&self.cpu.encode_state());
        out.extend_from_slice(&self.cpu_debt.to_le_bytes());
        out.push(u8::from(self.double_speed_half_dot));
        out.extend_from_slice(&self.bus.pending_dma_cpu_cycles.to_le_bytes());
        out.extend_from_slice(&self.bus.wram);
        out.extend_from_slice(&self.bus.hram);
        out.push(self.bus.joyp_select);
        out.extend_from_slice(&self.bus.buttons.bits().to_le_bytes());
        out.push(self.bus.sb);
        out.push(self.bus.sc);
        out.push(self.bus.if_reg);
        out.push(self.bus.ie_reg);
        out.push(self.bus.dma_reg);
        out.push(self.bus.svbk);
        out.push(u8::from(self.bus.double_speed));
        out.push(u8::from(self.bus.key1_prepare));
        out.extend_from_slice(&self.bus.hdma_src.to_le_bytes());
        out.extend_from_slice(&self.bus.hdma_dst.to_le_bytes());
        out.push(self.bus.hdma_remaining_blocks);
        out.push(self.bus.hdma_status);
        out.push(u8::from(self.bus.hdma_active));
        out.extend_from_slice(&(self.bus.serial_out.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.bus.serial_out);
        self.bus.cart.write_snapshot(&mut out);
        self.bus.timer.write_snapshot(&mut out);
        self.bus.ppu.write_snapshot(&mut out);
        self.bus.apu.write_snapshot(&mut out);
        let digest = fnv1a_64(&out);
        out.extend_from_slice(&digest.to_le_bytes());
        out
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), PlatformError> {
        if data.len() < SNAPSHOT_MIN_LEN {
            return Err(PlatformError::InvalidSnapshot(
                "unexpected DMG snapshot length",
            ));
        }
        let payload_len = data.len() - 8;
        let payload = &data[..payload_len];
        let trailer = &data[payload_len..];
        let expected_digest = u64::from_le_bytes([
            trailer[0], trailer[1], trailer[2], trailer[3], trailer[4], trailer[5], trailer[6],
            trailer[7],
        ]);
        if fnv1a_64(payload) != expected_digest {
            return Err(PlatformError::InvalidSnapshot(
                "snapshot integrity hash mismatch",
            ));
        }

        let mut cur = SnapCursor::new(payload);
        if cur.read_bytes(4)? != DMG_SNAPSHOT_MAGIC {
            return Err(PlatformError::InvalidSnapshot(
                "DMG snapshot magic mismatch",
            ));
        }
        if cur.read_u8()? != SNAPSHOT_VERSION {
            return Err(PlatformError::InvalidSnapshot(
                "unsupported DMG snapshot version",
            ));
        }
        let cgb_mode = cur.read_bool()?;
        if cgb_mode != self.bus.cgb_mode {
            return Err(PlatformError::InvalidSnapshot(
                "snapshot DMG/CGB mode mismatch",
            ));
        }
        let rom_hash = cur.read_u64()?;
        if rom_hash != self.bus.cart.rom_hash() {
            return Err(PlatformError::InvalidSnapshot("snapshot ROM hash mismatch"));
        }

        let mut cpu = Sm83::new();
        cpu.decode_state(cur.read_bytes(Sm83::STATE_LEN)?)?;
        let cpu_debt = cur.read_u16()?;
        let double_speed_half_dot = cur.read_bool()?;
        let pending_dma_cpu_cycles = cur.read_u16()?;
        let mut wram = vec![0u8; WRAM_TOTAL_SIZE];
        cur.read_into(&mut wram)?;
        let mut hram = [0u8; HRAM_SIZE];
        cur.read_into(&mut hram)?;
        let joyp_select = cur.read_u8()? & 0x30;
        let buttons = ButtonMask::from_bits(cur.read_u32()?);
        let sb = cur.read_u8()?;
        let sc = cur.read_u8()? & 0x83;
        let if_reg = cur.read_u8()? & 0x1F;
        let ie_reg = cur.read_u8()?;
        let dma_reg = cur.read_u8()?;
        let svbk = cur.read_u8()? & 0x07;
        let double_speed = cur.read_bool()?;
        if double_speed && !cgb_mode {
            return Err(PlatformError::InvalidSnapshot(
                "double-speed flag set in DMG snapshot",
            ));
        }
        let key1_prepare = cur.read_bool()?;
        let hdma_src = cur.read_u16()?;
        let hdma_dst = cur.read_u16()? & 0x1FFF;
        let hdma_remaining_blocks = cur.read_u8()?;
        let hdma_status = cur.read_u8()?;
        let hdma_active = cur.read_bool()?;
        let serial_len = cur.read_u32()? as usize;
        if serial_len > MAX_SERIAL_LOG || cur.remaining() < serial_len {
            return Err(PlatformError::InvalidSnapshot(
                "snapshot serial log length invalid",
            ));
        }
        let serial_out = cur.read_bytes(serial_len)?.to_vec();

        let cart_state = self.bus.cart.read_snapshot(&mut cur)?;
        let timer = Timer::read_snapshot(&mut cur)?;
        let ppu = Ppu::read_snapshot(&mut cur, cgb_mode)?;
        let apu = Apu::read_snapshot(&mut cur)?;

        if cur.remaining() != 0 {
            return Err(PlatformError::InvalidSnapshot(
                "unexpected trailing bytes in snapshot",
            ));
        }

        self.cpu = cpu;
        self.cpu_debt = cpu_debt;
        self.double_speed_half_dot = double_speed_half_dot;
        self.bus.pending_dma_cpu_cycles = pending_dma_cpu_cycles;
        self.bus.wram = wram;
        self.bus.hram = hram;
        self.bus.joyp_select = joyp_select;
        self.bus.buttons = buttons;
        self.bus.sb = sb;
        self.bus.sc = sc;
        self.bus.if_reg = if_reg;
        self.bus.ie_reg = ie_reg;
        self.bus.dma_reg = dma_reg;
        self.bus.svbk = svbk;
        self.bus.double_speed = double_speed;
        self.bus.key1_prepare = key1_prepare;
        self.bus.hdma_src = hdma_src;
        self.bus.hdma_dst = hdma_dst;
        self.bus.hdma_remaining_blocks = hdma_remaining_blocks;
        self.bus.hdma_status = hdma_status;
        self.bus.hdma_active = hdma_active;
        self.bus.serial_out = serial_out;
        self.bus.cart.apply_snapshot(cart_state);
        self.bus.timer = timer;
        self.bus.ppu = ppu;
        self.bus.apu = apu;
        Ok(())
    }
}
